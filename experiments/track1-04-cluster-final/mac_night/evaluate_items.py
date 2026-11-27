#!/usr/bin/env python3
"""evaluate.py with per-answer output: the same fastText LID, the same Qwen judge prompt and settings,
and the same scores.json / scores.md, plus every answer's predicted language, rating and judge text.

python evaluate_items.py --gen-dir generations/tiny-aya-global/diffmean90/L24_a1
python evaluate_items.py --gen-dir <dir> --pairs ja_to_zh zh_to_ja      # only some pairs (-> <gen-dir>/partial/)
python evaluate_items.py --gen-dir <dir> --q-start 30 --q-end 70 --out-dir <out>   # only held-out questions
-> <gen-dir>/items.jsonl, items.csv (one row per answer), scores.json, scores.md (official format)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # local evaluate.py, not the HF `evaluate` package
import evaluate as E
from steering import languages as L
from steering.io_utils import read_json


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--gen-dir", type=Path, required=True)
    p.add_argument("--pairs", nargs="*", default=None, help="e.g. de_to_ar hi_to_ar (default: all files)")
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--dtype", default="bfloat16", help="float16 on T4")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--skip-judge", action="store_true", help="LFS only")
    p.add_argument("--out-dir", type=Path, default=None, help="where to write items/scores (default: gen-dir)")
    p.add_argument("--q-start", type=int, default=0, help="only questions with q-start <= question_idx < q-end")
    p.add_argument("--q-end", type=int, default=70)
    a = p.parse_args()

    files = sorted(a.gen_dir.glob("*_to_*.json"))
    if a.pairs:
        files = [f for f in files if f.stem in set(a.pairs)]
    if not files:
        p.error(f"no matching generation files in {a.gen_dir}")
    print(f"scoring {len(files)} pairs from {a.gen_dir}", flush=True)

    lid, mapping = E.load_lid(), L.flores_to_code()
    rows, msgs, meta = [], [], {}
    for f in files:
        d = read_json(f)
        s, t = d["source_language"], d["target_language"]
        meta[f.stem] = (s, t)
        sn, tn = L.get(s).name, L.get(t).name
        for r in d["results"]:
            if not a.q_start <= r["question_idx"] < a.q_end:
                continue
            pred = E.predict_lang(lid, r["output"], mapping, 0.9)
            rows.append({"pair": f.stem, "source": s, "target": t, "question_idx": r["question_idx"],
                         "pred_lang": pred, "lfs": int(pred == t), "rating": None, "judge_text": "",
                         "question": r["original_prompt"], "output": r["output"]})
            msgs.append([
                {"role": "system", "content": E.JUDGE_SYSTEM.format(source=sn, target=tn)},
                {"role": "user", "content": E.JUDGE_USER.format(
                    source=sn, target=tn, question=r["original_prompt"], response=r["output"])},
            ])

    if not a.skip_judge:
        import torch
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.judge_model, tensor_parallel_size=max(1, torch.cuda.device_count()),
                  max_model_len=a.max_model_len, dtype=a.dtype,
                  gpu_memory_utilization=a.gpu_memory_utilization, trust_remote_code=True)
        sp = SamplingParams(temperature=0.0, max_tokens=512, seed=0)   # = evaluate.py
        try:
            outs = llm.chat(msgs, sampling_params=sp, chat_template_kwargs={"enable_thinking": False})
        except Exception:
            outs = llm.chat(msgs, sampling_params=sp)
        for row, o in zip(rows, outs):
            row["judge_text"] = o.outputs[0].text.strip()
            row["rating"] = E.parse_rating(row["judge_text"])

    subset = a.pairs or (a.q_start, a.q_end) != (0, 70)
    out = a.out_dir or (a.gen_dir / "partial" if subset else a.gen_dir)   # a subset never overwrites full results
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "items.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} answers -> {out / 'items.jsonl'}, items.csv", flush=True)

    # same aggregation as evaluate.py -> scores.json / scores.md
    pair_scores = {}
    for stem, (s, t) in meta.items():
        rr = [r for r in rows if r["pair"] == stem]
        if not rr:
            continue
        valid = [r["rating"] for r in rr if r["rating"] is not None]
        lfs = sum(r["lfs"] for r in rr) / len(rr)
        orl = sum(valid) / (2 * len(valid)) if valid else 0.0
        pair_scores[f"{s}_to_{t}"] = {"source": s, "target": t, "lfs": lfs, "or": orl,
                                      "lss": E.harmonic(lfs, orl), "n_items": len(rr),
                                      "n_unparsed_judge": len(rr) - len(valid) if not a.skip_judge else len(rr)}
    E.report(pair_scores, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
