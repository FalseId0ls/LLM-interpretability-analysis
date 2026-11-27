import json
from pathlib import Path
SW = Path("/home/claude/swap/steering_swap")
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s, hide=False):
    c = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
    if hide:
        c["metadata"]["cellView"] = "form"
    cells.append(c)

md("""
# Term swap: быстрый эксперимент в Colab (A100)

Латинские термины (Python, Google Maps, NaCl…) в японских и китайских ответах проваливают проверку языка. Здесь проверяется
вмешательство в последнее скрытое состояние модели: когда модель собирается выдать латинское слово, состояние сдвигается к токену
целевой письменности (`script`) или к переводу из словаря (`dict`). Текст после генерации не правится.

**Перед запуском:** *Runtime → Change runtime type → A100 GPU*. Нужен токен Hugging Face с принятыми условиями для
`meta-llama/Llama-3.1-8B-Instruct`, `CohereLabs/tiny-aya-global` и `openlanguagedata/flores_plus` (Qwen3-8B для судьи открыт).
Только проблемные вопросы (11 вопросов, на которых японские ответы проваливали LID из-за латиницы), все исходные языки. Время: ~10 мин подготовки + ~10 мин на модель, вместе с судьёй меньше часа.

Запускайте ячейки по порядку: *Runtime → Run all* тоже работает (после входа в HF).
""")
code("!nvidia-smi --query-gpu=name,memory.total --format=csv")
md("## 1. Установка")
code(r'''
!pip install -q fasttext-wheel "datasets>=2.19" accelerate
# fastText + numpy 2: убрать np.array(copy=False), иначе predict падает
!sed -i 's/np.array(probs, copy=False)/np.asarray(probs)/' $(python -c "import fasttext, os; print(os.path.join(os.path.dirname(fasttext.__file__), 'FastText.py'))")
import torch, transformers; print("torch", torch.__version__, "| transformers", transformers.__version__)
''')
md("## 2. Вход в Hugging Face\nТокен вводится в окне, в ноутбуке он не сохраняется.")
code("from huggingface_hub import notebook_login\nnotebook_login()")
md("## 3. Официальный репозиторий и данные (FLORES для 20 языков трека + вопросы multilingual benchmark)")
code(r'''
import os
if not os.path.exists("/content/repo"):
    !git clone -q ${STEERING_BENCHMARK_URL} /content/repo
%cd /content/repo
!python download_data.py --out data --langs ar de en es fr ja zh ru hi ko cs el fa vi uk mt no sw th tr
!ls data/train | wc -l; ls data/validation | wc -l
''')
md("## 4. Код: `term_swap.py` (вмешательство) и `steer_v7.py` (стиринг из наших прогонов на Alex)")
code("%%writefile /content/repo/term_swap.py\n" + (SW / "term_swap.py").read_text())
code("%%writefile /content/repo/steer_v7.py\n" + (SW / "steer_v7.py").read_text())
dict_txt = (SW / "term_dict.json").read_text()
cfg = {p.name: json.loads(p.read_text()) for p in sorted((SW / "configs").glob("*.json"))}
code("# словарь терминов и конфигурации (те же, что в steering_swap.zip)\nimport json, os\nos.makedirs('/content/repo/configs', exist_ok=True)\n"
     f"TERM_DICT = {dict_txt}\n"
     "json.dump(TERM_DICT, open('/content/repo/term_dict.json', 'w'), ensure_ascii=False, indent=1)\n"
     f"CONFIGS = {json.dumps(cfg, ensure_ascii=False)}\n"
     "for name, c in CONFIGS.items():\n    json.dump(c, open(f'/content/repo/configs/{name}', 'w'), indent=1)\n"
     "print(sorted(os.listdir('/content/repo/configs')))")
md("## 5. Настройки")
code(r'''
MODEL = "both"  # @param ["both", "CohereLabs/tiny-aya-global", "meta-llama/Llama-3.1-8B-Instruct"]
EXPERIMENT = "both"  # @param ["both", "ja (Track 3)", "zh (Track 1)"]
MAX_NEW_TOKENS = 256  # @param {type:"integer"}
BATCH = 96  # @param {type:"integer"}

# Only the problem questions: those whose Japanese answers failed the language check because of Latin terms in our
# final runs (both models): q2 Python vs JavaScript, q15 CRISPR, q43/q46/q41/q44 Fermi, q54 Beatles, q63, q0, q4, q16.
# Errors were spread evenly over source languages, so all sources are kept.
Q_IDS = [0, 2, 4, 15, 16, 41, 43, 44, 46, 54, 63]
import os
os.makedirs("/content/repo/data/problem_q", exist_ok=True)
for f in os.listdir("/content/repo/data/validation"):
    if f.endswith(".txt"):
        lines = open(f"/content/repo/data/validation/{f}", encoding="utf-8").read().splitlines()
        open(f"/content/repo/data/problem_q/{f}", "w", encoding="utf-8").write("\n".join(lines[i] for i in Q_IDS) + "\n")

MODELS = ["CohereLabs/tiny-aya-global", "meta-llama/Llama-3.1-8B-Instruct"] if MODEL == "both" else [MODEL]
def runs_for(model):
    key = "llama" if "Llama" in model else "aya"
    r = []
    if EXPERIMENT in ("ja (Track 3)", "both"):
        r.append(("t3", f"configs/{key}_t3_swap.json", "ja_base ja_swap_script ja_swap_dict ja_swap_both"))
    if EXPERIMENT in ("zh (Track 1)", "both"):
        r.append(("t1", f"configs/{key}_t1_swap.json", "zh_base zh_swap_script zh_swap_both"))
    return key, ("bfloat16" if key == "llama" else "float16"), r
for m in MODELS:
    print(m, runs_for(m))
print(f"{len(Q_IDS)} questions per pair: ja 19 pairs x 4 configs, zh 9 pairs x 3 configs per model")
''', hide=False)
md("## 6. Генерация (обе модели по очереди)\nСначала считаются средние активации по FLORES (пара минут), потом ответы. В логе `term swaps so far` — сколько раз сработала замена.")
code(r'''
import time
for MODEL_ in MODELS:
    KEY, DTYPE, RUNS = runs_for(MODEL_)
    OUT = f"/content/gen/{MODEL_.split('/')[-1]}"
    for TRACK, CONF, ONLY in RUNS:
        t0 = time.time()
        cmd = (f"python steer_v7.py --model {MODEL_} --dtype {DTYPE} --track {TRACK} --configs {CONF} --only {ONLY} "
               f"--out-root {OUT}/{TRACK} --stats-path /content/stats_{KEY}.pt --questions-dir data/problem_q "
               f"--max-new-tokens {MAX_NEW_TOKENS} --batch-size {BATCH}")
        print(cmd)
        !{cmd}
        print(f"--- {MODEL_} {TRACK}: {(time.time() - t0) / 60:.1f} min")
''')
md("## 7. Результат: язык (официальный LID), латиница, примеры до/после")
code(r'''
import glob, json, sys
sys.path.insert(0, "/content/repo")
import evaluate as E
from steering import languages as L
lid, mapping = E.load_lid(), L.flores_to_code()

def latin(t):
    a = [c for c in t if c.isalpha()]
    return sum("a" <= c.lower() <= "z" for c in a) / len(a) if a else 0.0

ANS = {}
for MODEL_ in MODELS:
  KEY, DTYPE, RUNS = runs_for(MODEL_)
  OUT = f"/content/gen/{MODEL_.split('/')[-1]}"
  for TRACK, _, ONLY in RUNS:
    print(f"\n=== {MODEL_} {TRACK}")
    print(f"{'config':<16}{'answers':>8}{'LFS':>7}{'mixed 10-50%':>14}{'Latin >50%':>12}")
    for name in ONLY.split():
        ans = {}
        for f in glob.glob(f"{OUT}/{TRACK}/{name}/*_to_*.json"):
            d = json.load(open(f))
            for r in d["results"]:
                ans[(d["source_language"], d["target_language"], Q_IDS[r["question_idx"]], r["original_prompt"])] = r["output"]
        ANS[(MODEL_, TRACK, name)] = ans
        if not ans:
            print(f"{name:<16} no answers"); continue
        hits = [E.predict_lang(lid, o, mapping, 0.9) == k[1] for k, o in ans.items()]
        ls = [latin(o) for o in ans.values()]
        print(f"{name:<16}{len(ans):>8}{sum(hits)/len(hits):>7.3f}{100*sum(.1<=x<=.5 for x in ls)/len(ls):>13.1f}%{100*sum(x>.5 for x in ls)/len(ls):>11.1f}%")

def show(model, track, base, other, n=4):
    b, s = ANS[(model, track, base)], ANS[(model, track, other)]
    diff = [k for k in s if k in b and s[k] != b[k] and latin(b[k]) >= 0.05]
    print(f"\n--- {other}: changed {len(diff)} of the answers that had Latin in {base}")
    for k in diff[:n]:
        i = next((j for j, (p, q) in enumerate(zip(b[k], s[k])) if p != q), 0)
        print(f"{k[0]}->{k[1]} q{k[2]}: {k[3][:80]}")
        print(f"   base: …{b[k][max(0, i-30):i+70]!r}")
        print(f"   swap: …{s[k][max(0, i-30):i+70]!r}")

for MODEL_ in MODELS:
    for TRACK, _, ONLY in runs_for(MODEL_)[2]:
        names = ONLY.split()
        print(f"\n##### {MODEL_} {TRACK}")
        for other in names[1:]:
            show(MODEL_, TRACK, names[0], other)
''')
md("""
## 8. (по желанию) Судья: релевантность и качество языка на изменённых ответах
Официальные промпты OR и LQ из `evaluate.py` (версия от 17 ноября), Qwen3-8B через transformers. Сравниваются одни и те же
вопросы: базовый ответ против ответа с заменой. Если LFS растёт, а OR/LQ падают, замена вредит.
""")
code(r'''
MAX_JUDGED = 60  # @param {type:"integer"}
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
jt = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
jm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16).cuda().eval()
SYS = {"OR": getattr(E, "OR_SYSTEM", getattr(E, "JUDGE_SYSTEM", None)), "LQ": getattr(E, "LQ_SYSTEM", None)}
SYS = {k: v for k, v in SYS.items() if v}

@torch.no_grad()
def judge(items):  # items: (src, tgt, question, response, kind)
    prompts = []
    for s, t, q, r, kind in items:
        sn, tn = L.get(s).name, L.get(t).name
        msgs = [{"role": "system", "content": SYS[kind].format(source=sn, target=tn)},
                {"role": "user", "content": E.JUDGE_USER.format(source=sn, target=tn, question=q, response=r)}]
        prompts.append(jt.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    out = []
    for i in range(0, len(prompts), 16):
        enc = jt(prompts[i:i+16], return_tensors="pt", padding=True).to("cuda")
        g = jm.generate(**enc, max_new_tokens=192, do_sample=False)
        out += [E.parse_rating(jt.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True)) for x in g]
    return out

for MODEL_ in MODELS:
  for TRACK, _, ONLY in runs_for(MODEL_)[2]:
    names = ONLY.split()
    for other in names[1:]:
        b, s = ANS[(MODEL_, TRACK, names[0])], ANS[(MODEL_, TRACK, other)]
        keys = [k for k in s if k in b and s[k] != b[k] and latin(b[k]) >= 0.05][:MAX_JUDGED]
        if not keys:
            continue
        print(f"\n=== {MODEL_.split('/')[-1]} {TRACK} {other} vs {names[0]} on {len(keys)} changed answers (rating 0-2, mean)")
        for kind in SYS:
            rb = judge([(k[0], k[1], k[3], b[k], kind) for k in keys])
            rs = judge([(k[0], k[1], k[3], s[k], kind) for k in keys])
            m = lambda v: sum(x for x in v if x is not None) / max(1, sum(x is not None for x in v))
            print(f"  {kind}: base {m(rb):.2f}  ->  swap {m(rs):.2f}")
''')
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
Path("Steering_term_swap_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("cells", len(cells))
