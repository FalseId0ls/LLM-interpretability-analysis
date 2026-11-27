#!/usr/bin/env python3
"""Mosaic of steering variants for tiny-aya (one variant per pair) with an honest cross-validated estimate.

Rule (the same in cross-validation and for the submission):
  1. default per target language: the variant with the best LSS over the 9 pairs of that target;
  2. a pair gets its own variant only if it beats the target default on that pair by more than --delta.
Cross-validation: N random splits of the 70 questions into halves, stratified by question category;
the rule is fitted on one half and scored on the other (and vice versa).
LSS on a set of pairs = official formula: harmonic mean of (mean over pairs of LFS, mean over pairs of OR).

python mosaic_cv.py --roots generations/tiny-aya-global/final --prompt-root generations/tiny-aya-global/final_prompts
python mosaic_cv.py --roots <newest> ... <oldest> --out <dir>     several sources: each root holds <variant>/items.jsonl;
                                                                  the same (variant, pair) in several roots -> the first root wins
-> <out>/mosaic_summary.md, mosaic_pairs.csv, mosaic_submission.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = {"regular": (0, 20), "roleplay": (20, 30), "commonsense": (30, 40),
              "fermi": (40, 50), "counterfactual": (50, 60), "writing": (60, 70)}


def H(a, b):
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def load(roots, full_only=True):
    parts, seen = [], set()
    for r in roots:
        for p in sorted(Path(r).glob("*/items.jsonl")):
            if p.parent.name.startswith("_"):
                continue
            x = pd.read_json(p, lines=True)[["pair", "target", "question_idx", "lfs", "rating"]].assign(method=p.parent.name)
            keep = []
            for pair, g in x.groupby("pair"):
                if (p.parent.name, pair) in seen or (full_only and g.question_idx.nunique() < 70):
                    continue
                seen.add((p.parent.name, pair))
                keep.append(g)
            if keep:
                parts.append(pd.concat(keep))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def pair_table(x):
    """per (method, pair): mean LFS, mean OR, LSS."""
    g = x.groupby(["method", "pair"]).agg(lfs=("lfs", "mean"), orr=("rating", "mean"), target=("target", "first"))
    g["orr"] = g["orr"] / 2
    g["lss"] = [H(a, b) for a, b in zip(g.lfs, g.orr)]
    return g.reset_index()


def overall(rows):
    """rows: per-pair lfs/orr for a chosen method per pair."""
    l, o = rows.lfs.mean(), rows.orr.mean()
    return H(l, o), l, o


def fit_rule(pt, methods, delta):
    """pt: pair table on the fitting half. Returns {pair: method}."""
    choice = {}
    for t, gt in pt[pt.method.isin(methods)].groupby("target"):
        full = [m for m, gm in gt.groupby("method") if gm.pair.nunique() == gt.pair.nunique()]
        default = max(full, key=lambda m: overall(gt[gt.method == m])[0])
        for pair, gp in gt.groupby("pair"):
            d = gp[gp.method == default].lss.iloc[0]
            best = gp.loc[gp.lss.idxmax()]
            choice[pair] = best.method if best.lss - d > delta else default
    return choice


def apply_rule(pt, choice):
    return pd.concat([pt[(pt.pair == p) & (pt.method == m)] for p, m in choice.items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=Path, nargs="+", required=True, help="steering sources, newest first")
    ap.add_argument("--out", type=Path, default=None, help="where to write the summary (default: first root)")
    ap.add_argument("--prompt-root", type=Path, default=None)
    ap.add_argument("--delta", type=float, default=0.02, help="a pair overrides the target default only above this gain")
    ap.add_argument("--splits", type=int, default=20)
    a = ap.parse_args()

    out = a.out or a.roots[0]
    out.mkdir(parents=True, exist_ok=True)
    S = load(a.roots)
    Pr = load([a.prompt_root]) if a.prompt_root and a.prompt_root.exists() else pd.DataFrame()
    steer = sorted(S.method.unique())
    print(f"steering variants: {steer}\nprompts: {sorted(Pr.method.unique()) if len(Pr) else '—'}")
    cov = S.groupby(["method", "target"]).pair.nunique().unstack(fill_value=0)
    print("\npairs per variant and target (9 = full target):\n" + cov.to_string())
    missing = sorted({f"{s}_to_{t}" for s in cov.columns for t in cov.columns if s != t} - set(S.pair))
    if missing:
        print("WARNING: no steering results for", missing)
    allx = pd.concat([S, Pr], ignore_index=True)

    # ---- cross-validation
    rng = np.random.default_rng(0)
    res = []
    for k in range(a.splits):
        A = set()
        for lo, hi in CATEGORIES.values():
            qs = list(range(lo, hi))
            A |= set(rng.permutation(qs)[: len(qs) // 2].tolist())
        B = set(range(70)) - A
        for fit_q, ev_q in ((A, B), (B, A)):
            pa = pair_table(allx[allx.question_idx.isin(fit_q)])
            pb = pair_table(allx[allx.question_idx.isin(ev_q)])
            rules = {"mosaic (target default + pair override)": fit_rule(pa, steer, a.delta),
                     "per-target variant only": fit_rule(pa, steer, 9.0)}
            for name, ch in rules.items():
                res.append({"method": name, "split": k, "LSS": overall(apply_rule(pb, ch))[0]})
            for m in ["L20_a1", "L24_a1"] + sorted(Pr.method.unique() if len(Pr) else []):
                if m in set(pb.method):
                    res.append({"method": m + (" (one variant for all pairs)" if m in steer else ""), "split": k,
                                "LSS": overall(pb[pb.method == m])[0]})
    R = pd.DataFrame(res)
    cv = R.groupby("method").LSS.agg(["mean", "std"]).sort_values("mean", ascending=False)

    # ---- on all 70 questions: the submission mosaic and the optimistic oracle
    pt = pair_table(allx)
    sub = fit_rule(pt, steer, a.delta)
    mos = apply_rule(pt, sub)
    oracle = pt[pt.method.isin(steer)].loc[lambda d: d.groupby("pair").lss.idxmax()]
    rows = [("mosaic, chosen on all 70 (for the submission; optimistic)", *overall(mos)),
            ("best variant per pair (oracle; upper bound)", *overall(oracle))]
    for m in sorted(Pr.method.unique() if len(Pr) else []):
        rows.append((m, *overall(pt[pt.method == m])))
    full = pd.DataFrame(rows, columns=["method", "LSS", "LFS", "OR"]).set_index("method")

    per_pair = mos.set_index("pair")[["target", "method", "lfs", "orr", "lss"]]
    for m in sorted(Pr.method.unique() if len(Pr) else []):
        per_pair[m] = pt[pt.method == m].set_index("pair").lss
    per_pair = per_pair.sort_values("lss")
    per_pair.to_csv(out / "mosaic_pairs.csv")
    (out / "mosaic_submission.json").write_text(json.dumps(sub, indent=1, sort_keys=True), encoding="utf-8")

    usage = pd.Series(sub).value_counts()
    md = ["# tiny-aya: steering mosaic", "",
          f"## Honest estimate: {a.splits} stratified splits x 2 (rule fitted on one half, scored on the other), delta = {a.delta}", "",
          cv.to_string(float_format=lambda v: f"{v:.4f}"), "",
          "## All 70 questions", "", full.to_string(float_format=lambda v: f"{v:.4f}"), "",
          "## Variants used in the submission mosaic", "", usage.to_string(), "",
          "## 15 weakest pairs of the mosaic", "", per_pair.head(15).to_string(float_format=lambda v: f"{v:.3f}")]
    (out / "mosaic_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
