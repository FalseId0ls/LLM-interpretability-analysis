#!/usr/bin/env python3
"""Prompting baseline exactly as run_baseline.py (vLLM, float16, greedy, 1024 tokens, same instructions),
but on another question folder and only for the pairs whose source language has questions there.

python baseline_subset.py --model meta-llama/Llama-3.1-8B-Instruct --track t2 --questions-dir data/lcb --out <dir>
-> <out>/<src>_to_<tgt>.json  (official format)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baseline import INSTRUCTIONS, build_prompts, generate     # the repo's baseline code
from steering import languages as L
from steering.io_utils import load_questions, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--track", required=True, choices=["t1", "t2", "t3", "bonus"])
ap.add_argument("--questions-dir", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--max-model-len", type=int, default=4096)
ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
a = ap.parse_args()

instruction = "refusal" if a.track == "bonus" else "english"
pairs = [p for t in L.T3_TARGETS for p in L.pairs("t3", t)] if a.track == "t3" else L.pairs(a.track)
have = {p.stem for p in a.questions_dir.glob("*.txt")}
pairs = [(s, t) for s, t in pairs if s in have]
todo = [(s, t) for s, t in pairs if not (a.out / f"{s}_to_{t}.json").exists()]
print(f"{a.model} | {a.track} | {len(pairs)} pairs with questions, {len(todo)} to generate", flush=True)
if not todo:
    sys.exit(0)

import torch
from vllm import LLM, SamplingParams
model = LLM(model=a.model, tensor_parallel_size=max(1, torch.cuda.device_count()), max_model_len=a.max_model_len,
            dtype="float16", gpu_memory_utilization=a.gpu_memory_utilization, trust_remote_code=True)
params = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=0)
questions = load_questions(a.questions_dir, sorted({s for s, _ in todo}))
for i, (s, t) in enumerate(todo, 1):
    prompts = build_prompts(questions[s], s, t, instruction)
    outs = generate(model, prompts, params)
    write_json(a.out / f"{s}_to_{t}.json", {
        "source_language": s, "target_language": t, "model": a.model, "method": f"prompting:{instruction}",
        "track": a.track, "results": [{"question_idx": j, "input": p, "output": o, "original_prompt": q}
                                      for j, (q, p, o) in enumerate(zip(questions[s], prompts, outs))]})
    print(f"[{i}/{len(todo)}] {s}->{t}", flush=True)
