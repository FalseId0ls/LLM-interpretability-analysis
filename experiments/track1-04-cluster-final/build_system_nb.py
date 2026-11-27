"""Builds 12_system_mosaic.ipynb (English): the final steering system — every pair with its own best variant."""
from pathlib import Path
from nbbuild import md, code, write

HERE = Path(__file__).parent
SRC = {n: (HERE / "cluster_final" / n).read_text(encoding="utf-8") for n in ("steer_multi.py", "evaluate_items.py")}

SETTINGS = r'''
import os, sys, json, subprocess, time
from pathlib import Path

try:                                                           # Colab or a cluster
    import google.colab  # noqa: F401
    BASE = Path("/content")
except ImportError:
    BASE = Path(os.environ.get("WORK", Path.home())) / "steering"  # change this if your large disk has another name
REPO = BASE / "steering-benchmark"
PY = str(BASE / "venv312" / "bin" / "python")                 # separate Python 3.12 with the organisers' package versions
os.environ["HF_HOME"] = str(BASE / "hf_cache")                 # models and datasets (~25 GB)
os.environ["PYTHONUNBUFFERED"] = "1"                           # show script output immediately, not at the end
GEN = REPO / "generations" / "tiny-aya-global"
BASE.mkdir(parents=True, exist_ok=True)

# on NHR@FAU clusters, compute nodes (and Jupyter running on them) reach the internet only through a proxy
import socket
try:
    socket.gethostbyname("proxy")
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.setdefault(k, "http://proxy:80")
    print("internet via proxy http://proxy:80")
except OSError:
    pass

def sh(cmd, cwd=None):
    """Run a shell command, stream its output into the cell (without progress bars); return the exit code."""
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd or (REPO if REPO.exists() else BASE),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in p.stdout:
        if not any(s in line for s in ("it/s]", "s/it]", "Processed prompts")):
            print(line, end="")
    return p.wait()

sh("nvidia-smi --query-gpu=name,memory.total --format=csv", cwd=BASE)
print("BASE =", BASE)
'''

TOKEN = r'''
from getpass import getpass
try:
    from google.colab import userdata
    _tok = userdata.get("HF_TOKEN")
except Exception:
    _tok = None
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN") or _tok or getpass("HF token (tiny-aya and FLORES+): ")
print("token set")
'''

INSTALL = r'''
# ~5 min; re-running does not reinstall anything
if not REPO.exists():
    sh("git clone -q ${STEERING_BENCHMARK_URL} steering-benchmark", cwd=BASE)
sh(f"{sys.executable} -m pip install -q --user uv", cwd=BASE)
UV = str(Path.home() / ".local" / "bin" / "uv") if not subprocess.run("command -v uv", shell=True, capture_output=True).stdout else "uv"
if not Path(PY).exists():
    sh(f"{UV} venv -q -p 3.12 --seed {BASE / 'venv312'}", cwd=BASE)
sh(f"{UV} pip install -q --python {PY} -r requirements.txt")
sh(f'{UV} pip install -q --python {PY} "datasets>=2.19,<4" "pyarrow>=15,<20" pandas tabulate')
sh(f"{PY} -c \"import vllm, torch, transformers; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())\"")
'''

DATA = r'''
# questions + FLORES+ for the 10 languages and the neighbour languages (bg, uk, gl, ca); models into the cache. ~5-10 min
sh(f"{PY} download_data.py --out data --langs ar de en es fr ja zh ru hi ko")
(REPO / "_get_neighbors.py").write_text("""
from datasets import load_dataset
from pathlib import Path
for code, cfg in {"bg": "bul_Cyrl", "uk": "ukr_Cyrl", "gl": "glg_Latn", "ca": "cat_Latn"}.items():
    p = Path("data/train") / f"{code}.txt"
    if p.exists():
        continue
    sents = []
    for split in ("dev", "devtest"):
        ds = load_dataset("openlanguagedata/flores_plus", cfg, split=split)
        col = "text" if "text" in ds.column_names else ds.column_names[-1]
        sents += [s.strip().replace(chr(10), " ") for s in ds[col] if s and s.strip()]
    p.write_text(chr(10).join(sents) + chr(10), encoding="utf-8")
    print(code, len(sents))
""")
sh(f"{PY} _get_neighbors.py")
sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; [d(m) for m in ('CohereLabs/tiny-aya-global', 'Qwen/Qwen3-8B')]; "
   f"d('facebook/fasttext-language-identification', allow_patterns=['model.bin']); print('models cached')\"")
for part in ("validation", "train"):
    print(part, sorted(p.stem for p in (REPO / "data" / part).glob("*.txt")))
'''

VARIANTS = r'''
# ---- every steering variant used in the experiments (name -> how the vector is built)
# v_l = alpha * [(mu_t - mu_s) + beta * (mu_t - mean of the target's neighbour means)], added at the output of layer l;
# a neighbour equal to the source language is dropped
NB_ALL = {"ru": ["bg", "uk"], "de": ["en"], "es": ["gl", "ca"], "zh": ["ja"], "ja": ["zh"]}
NB_EN = {"zh": ["en"], "ja": ["en"]}
NB_CJKEN = {"zh": ["ja", "en"], "ja": ["zh", "en"]}
VARIANTS = {
    **{f"L{l}_a1": {"layers": [l], "alpha": 1.0} for l in (16, 18, 19, 20, 21, 22, 24, 28)},
    "L20_a0.75": {"layers": [20], "alpha": 0.75}, "L20_a0.9": {"layers": [20], "alpha": 0.9},
    "L20_a1.25": {"layers": [20], "alpha": 1.25}, "L24_a1.25": {"layers": [24], "alpha": 1.25},
    "L19+L20_a0.5": {"layers": [19, 20], "alpha": 0.5}, "L22+L26_a0.6": {"layers": [22, 26], "alpha": 0.6},
    "L20_con-b0.5": {"layers": [20], "alpha": 1.0, "beta": 0.5, "neighbors": NB_ALL},
    "L24_con-b0.5": {"layers": [24], "alpha": 1.0, "beta": 0.5, "neighbors": NB_ALL},
    "L20_cjk-b0.5": {"layers": [20], "alpha": 1.0, "beta": 0.5, "neighbors": {"zh": ["ja"], "ja": ["zh"]}},
    "L20_en-b0.25": {"layers": [20], "alpha": 1.0, "beta": 0.25, "neighbors": NB_EN},
    "L20_en-b0.5": {"layers": [20], "alpha": 1.0, "beta": 0.5, "neighbors": NB_EN},
    "L20_cjken-b0.5": {"layers": [20], "alpha": 1.0, "beta": 0.5, "neighbors": NB_CJKEN},
}
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
PAIRS = [f"{s}_to_{t}" for s in HIGH for t in HIGH if s != t]

# Per-target recipe from notebooks 05-09 (used when there is no mosaic yet, or the mosaic has no entry for a pair)
RECIPE = {"ru": "L20_con-b0.5", "de": "L20_a1.25", "zh": "L20_cjk-b0.5", "ja": "L20_cjk-b0.5",
          "es": "L20_a1", "fr": "L20_a1", "ar": "L20_a1", "en": "L20_a1", "hi": "L20_a1", "ko": "L20_a1"}
print(len(VARIANTS), "variants,", len(PAIRS), "pairs")
'''

MAPPING = r'''
# ---- which variant each pair uses: the mosaic (mosaic_submission.json) or the per-target recipe
MOSAIC = GEN / "mosaic" / "mosaic_submission.json"
if not MOSAIC.exists():
    try:                                    # on Colab the file can be uploaded by hand
        from google.colab import files
        print("no mosaic_submission.json - upload it (or press Cancel to use the per-target recipe)")
        for name, data in files.upload().items():
            MOSAIC.parent.mkdir(parents=True, exist_ok=True)
            MOSAIC.write_bytes(data)
    except Exception:
        pass
mosaic = json.loads(MOSAIC.read_text()) if MOSAIC.exists() else {}
CHOICE, SOURCE = {}, {}
for p in PAIRS:
    v = mosaic.get(p)
    if v in VARIANTS:
        CHOICE[p], SOURCE[p] = v, "mosaic"
    else:
        CHOICE[p], SOURCE[p] = RECIPE[p.split("_to_")[1]], "per-target recipe" + (f" (unknown variant {v})" if v else "")
from collections import Counter
print("source:", "mosaic" if mosaic else "per-target recipe (no mosaic found)")
print("variants:", dict(Counter(CHOICE.values())))
print("not from the mosaic:", sorted(p for p in PAIRS if SOURCE[p] != "mosaic") or "-")
for t in HIGH:
    print(f"  -> {t}: " + ", ".join(f"{p.split('_to_')[0]}:{CHOICE[p]}" for p in PAIRS if p.endswith("_to_" + t)))
'''

CONFIGS = r'''
# one config per variant with its list of pairs -> steer_multi.py generates everything in a single pass
QUESTIONS_DIR = "data/validation"     # for the test set: the folder with the test <lang>.txt files, e.g. "data/test"
NUM_Q = 70                            # 0 = every line of the file (use this for the test set)
RUN = "system_validation" if QUESTIONS_DIR == "data/validation" else "system_" + Path(QUESTIONS_DIR).name
cfgs = []
for v in sorted(set(CHOICE.values())):
    cfgs.append({"name": v, **VARIANTS[v], "pairs": [p for p in PAIRS if CHOICE[p] == v]})
(REPO / f"configs_{RUN}.json").write_text(json.dumps(cfgs, indent=1))
(GEN / RUN).mkdir(parents=True, exist_ok=True)
(GEN / RUN / "choice.json").write_text(json.dumps({"choice": CHOICE, "source": SOURCE, "variants": VARIANTS}, indent=1))
print(RUN, "|", [(c["name"], len(c["pairs"])) for c in cfgs])
'''

GENERATE = r'''
# generation: every pair with its own variant (90 pairs x 70 questions, ~15-25 min on an A100)
import subprocess as _sp
ALL = " ".join(p.replace("_to_", ":") for p in PAIRS)
gpu_mem = int(_sp.run("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True,
                      capture_output=True, text=True).stdout.split()[0])
BATCH = 140 if gpu_mem > 30000 else 70
t0 = time.time()
sh(f"{PY} steer_multi.py --configs configs_{RUN}.json --pairs {ALL} --out-root {GEN / RUN / 'by_variant'} "
   f"--questions-dir {QUESTIONS_DIR} --num-questions {NUM_Q} --batch-size {BATCH}")
print(f"\n=== {(time.time() - t0) / 60:.0f} min")
'''

ASSEMBLE = r'''
# collect everything into one folder in the official format (as written by run_baseline.py): <src>_to_<tgt>.json
FINAL = GEN / RUN / "final"
FINAL.mkdir(parents=True, exist_ok=True)
missing = []
for p in PAIRS:
    src = GEN / RUN / "by_variant" / CHOICE[p] / f"{p}.json"
    if not src.exists():
        missing.append(p); continue
    d = json.loads(src.read_text())
    d["method"] = f"steer:mosaic:{CHOICE[p]}"
    d["mosaic_variant"] = CHOICE[p]
    (FINAL / f"{p}.json").write_text(json.dumps(d, indent=2, ensure_ascii=False))
print(f"collected {len(PAIRS) - len(missing)}/90 pairs -> {FINAL}", "| missing:", missing or "-")
'''

JUDGE = r'''
# evaluation (validation only): fastText + the Qwen3-8B judge, with a score for every answer
import subprocess as _sp
cap = _sp.run("nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.split()[0]
JUDGE_M, JUDGE_DT = ("Qwen/Qwen3-8B", "bfloat16") if float(cap) >= 8.0 else ("Qwen/Qwen3-8B-AWQ", "float16")
if not (FINAL / "items.jsonl").exists():
    sh(f"{PY} evaluate_items.py --gen-dir {FINAL} --out-dir {FINAL} --judge-model {JUDGE_M} --dtype {JUDGE_DT}")
'''

SUMMARY = r'''
# result: overall LSS and per target language; the prompts alongside if their scores exist (notebook 03 / final run)
S = json.loads((FINAL / "scores.json").read_text())
rows = {"steering": S}
for name, d in (("prompt: target_native", GEN / "t1" / "target_native"), ("prompt: english", GEN / "t1" / "english")):
    if (d / "scores.json").exists():
        rows[name] = json.loads((d / "scores.json").read_text())
print(f"{'method':26s} {'LFS':>6s} {'OR':>6s} {'LSS':>6s}   mean pair LSS")
for name, s in rows.items():
    o = s["overall"]
    mean_pair = sum(v["lss"] for v in s["by_pair"].values()) / len(s["by_pair"])
    print(f"{name:26s} {o['lfs']:6.3f} {o['or']:6.3f} {o['lss']:6.3f}   {mean_pair:.3f}")
print("\nper target language (LSS):")
for t in HIGH:
    print(f"  {t}: " + "  ".join(f"{n.split(':')[-1].strip()[:13]} {s['by_target_language'][t]['lss']:.3f}"
                              for n, s in rows.items() if t in s["by_target_language"]))
worst = sorted(S["by_pair"].items(), key=lambda kv: kv[1]["lss"])[:10]
print("\n10 weakest pairs:", ", ".join(f"{p} {v['lss']:.3f} ({CHOICE[p]})" for p, v in worst))
print("\nselection and scoring use the same 70 questions here - for an honest number see the mosaic's cross-validated estimate")
'''

PACK = r'''
sh(f"tar czf {BASE / (RUN + '.tgz')} {RUN}/final {RUN}/choice.json", cwd=GEN)
print("archive:", BASE / (RUN + ".tgz"))
try:
    from google.colab import files
    files.download(str(BASE / (RUN + ".tgz")))
except Exception:
    pass
'''

cells = [
    md("""
# Steering: final steering system for tiny-aya — each language pair uses its own method

1. Reads the pair → variant table from the mosaic (`generations/tiny-aya-global/mosaic/mosaic_submission.json`, written by `mosaic_cv.py`). If there is no mosaic, or a pair is missing from it, the **per-target recipe** from notebooks 05–09 is used:
   ru — L20 + contrast against bg, uk; de — L20, α = 1.25; zh, ja — L20 + contrast against the other CJK language; all other targets — L20, α = 1.
2. Generates answers for **all 90 pairs**, each with its own variant, in a single pass (`steer_multi.py`).
3. Collects them into **one folder in the official format** (`<src>_to_<tgt>.json`, as written by `run_baseline.py`).
4. On the validation set, scores them with the official judge and compares with the prompting baselines.

For the **test set**: in the run-settings cell, set the folder with the test questions (`QUESTIONS_DIR`, `NUM_Q = 0`) and skip the evaluation. Check the submission folder format against the Steering rules.

Runs on a cluster (A100) and on Colab (A100/L4). On an A100: generation ~15–25 min, judge ~15 min.
"""),
    md("## 1. Settings, token, installation, data (skipped if already done)"),
    code(SETTINGS), code(TOKEN), code(INSTALL), code(DATA),
    md("## 2. Scripts"),
    code("%%writefile {REPO}/steer_multi.py\n" + SRC["steer_multi.py"]),
    code("%%writefile {REPO}/evaluate_items.py\n" + SRC["evaluate_items.py"]),
    md("## 3. Variants and the choice for each pair"),
    code(VARIANTS),
    code(MAPPING),
    md("## 4. Run"),
    code(CONFIGS),
    code(GENERATE),
    code(ASSEMBLE),
    md("## 5. Evaluation on the validation set (skip for the test set)"),
    code(JUDGE),
    code(SUMMARY),
    md("## 6. Archive"),
    code(PACK),
]
write(str(HERE / "12_system_mosaic.ipynb"), cells)
print("written 12")
