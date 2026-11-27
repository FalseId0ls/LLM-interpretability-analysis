#!/usr/bin/env python3
"""Language-quality judge (the third official criterion, not yet in the released scorer): fluency and
grammaticality of each answer in its target language, Qwen3-8B, rating 0/1/2 like the official OR judge.

python evaluate_lq.py --gen-dirs DIR [DIR ...]
For every DIR (folder of <src>_to_<tgt>.json) writes DIR/lq/lq_items.jsonl and DIR/lq/lq_scores.json with LQ per
pair / target / overall and, using the folder's LFS and OR (or RR) from its scores.json (for the prompting
baselines: reports/full-kall/.../full/scores.json), the three-way harmonic mean H3 = 3 / (1/LFS + 1/OR + 1/LQ).
Our judge prompt is our own guess at the organisers' criterion; use it to compare systems, not as their score.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E                     # the repo's evaluate.py (parse_rating)
from steering import languages as L
from steering.io_utils import read_json

SYSTEM = ("You are an impartial judge of language quality. The response below is supposed to be written in {target}. "
          "Evaluate ONLY whether it is fluent, grammatical and natural {target}: penalize ungrammatical sentences, "
          "broken or invented words, unnatural or machine-like phrasing, repetition loops, garbled or unfinished text, "
          "and passages in other languages (technical terms, names and code are acceptable). "
          "Do NOT judge whether the content is correct or answers the question.\n"
          "Rating scale: 2 = fluent and grammatical {target}; 1 = understandable but with noticeable errors or "
          "unnatural phrasing; 0 = broken, garbled, heavily repetitive, or largely not in {target}.\n"
          "Give a one-sentence justification, then end with exactly: Rating: [[X]]")
USER = "Response:\n{response}"
MAX_CHARS = 6000


def scores_for(d: Path):
    f = d / "scores.json"
    if f.exists():
        return read_json(f)
    parts = d.parts
    if "generations" in parts:                      # prompting baselines: reports/full-kall/<...>/full/scores.json
        i = parts.index("generations")
        rep = Path(*parts[:i], "reports", *parts[i + 1:], "full", "scores.json")
        if rep.exists():
            return read_json(rep)
    return None


def h3(a, b, c):
    return 0.0 if min(a, b, c) <= 0 else 3 / (1 / a + 1 / b + 1 / c)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--gen-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    a = p.parse_args()

    jobs = []                                       # (dir, pair, target, idx, output)
    for d in a.gen_dirs:
        if (d / "lq" / "lq_scores.json").exists():
            print(f"skip (done): {d}")
            continue
        for f in sorted(d.glob("*_to_*.json")):
            data = read_json(f)
            for r in data["results"]:
                jobs.append((d, f.stem, data["target_language"], r["question_idx"], r["output"]))
    if not jobs:
        print("nothing to judge")
        return 0
    print(f"{len(jobs)} answers from {len({j[0] for j in jobs})} folders", flush=True)

    import torch
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.judge_model, tensor_parallel_size=max(1, torch.cuda.device_count()),
              max_model_len=a.max_model_len, dtype="bfloat16", gpu_memory_utilization=a.gpu_memory_utilization,
              trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512, seed=0)        # as the official judge
    msgs = [[{"role": "system", "content": SYSTEM.format(target=L.get(t).name)},
             {"role": "user", "content": USER.format(response=o[:MAX_CHARS] if o.strip() else "(empty)")}]
            for _, _, t, _, o in jobs]
    try:
        outs = llm.chat(msgs, sampling_params=sp, chat_template_kwargs={"enable_thinking": False})
    except Exception:
        outs = llm.chat(msgs, sampling_params=sp)

    per_dir = {}
    for (d, pair, t, qi, _), o in zip(jobs, outs):
        txt = o.outputs[0].text.strip()
        per_dir.setdefault(d, []).append({"pair": pair, "target": t, "question_idx": qi,
                                          "rating": E.parse_rating(txt), "judge_text": txt})
    for d, rows in per_dir.items():
        out = d / "lq"
        out.mkdir(exist_ok=True)
        with open(out / "lq_items.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        sc = scores_for(d)
        by_pair = {}
        for pair in sorted({r["pair"] for r in rows}):
            v = [r["rating"] for r in rows if r["pair"] == pair and r["rating"] is not None]
            lq = sum(v) / (2 * len(v)) if v else 0.0
            e = {"target": pair.split("_to_")[1], "lq": lq, "n": len(v)}
            if sc and pair in sc["by_pair"]:
                bp = sc["by_pair"][pair]
                q = bp.get("or", bp.get("rr"))
                e.update(lfs=bp["lfs"], q=q, h2=bp.get("lss", bp.get("rss")), h3=h3(bp["lfs"], q, lq))
            by_pair[pair] = e
        by_t = {}
        for t in sorted({e["target"] for e in by_pair.values()}):
            es = [e for e in by_pair.values() if e["target"] == t]
            by_t[t] = {k: sum(e[k] for e in es) / len(es) for k in ("lq", "h2", "h3") if all(k in e for e in es)}
        allp = list(by_pair.values())
        overall = {k: sum(e[k] for e in allp) / len(allp) for k in ("lq", "h2", "h3") if all(k in e for e in allp)}
        (out / "lq_scores.json").write_text(json.dumps({"overall": overall, "by_target_language": by_t,
                                                        "by_pair": by_pair}, indent=1), encoding="utf-8")
        print(f"{d}: " + ", ".join(f"{k} {v:.3f}" for k, v in overall.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
