"""Builds 11_cluster_slim.ipynb (and rebuilds 10 with the updated mosaic script)."""
from pathlib import Path
import build_cluster_nb as B          # rebuilds 10_cluster_final.ipynb as a side effect
from nbbuild import md, code, write

HERE = Path(__file__).parent / "cluster_final"
SRC = {n: (HERE / n).read_text(encoding="utf-8")
       for n in ("steer_multi.py", "evaluate_items.py", "mosaic_cv.py", "run_slim.sh")}
CONFIGS = (HERE / "configs_slim.json").read_text(encoding="utf-8")

UPLOAD = r'''
# Сохранённые архивы положите в папку uploads (в JupyterLab: открыть её слева и перетащить файлы, или scp):
#   steering_diffmean90_L24_a1.zip (04), steering_hard13.zip (07), steering_lagging2.zip (09), steer_mac_night.zip (Mac)
UP = BASE / "uploads"
UP.mkdir(exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
for z in sorted(UP.glob("*.zip")):
    first = subprocess.run(f"unzip -Z1 '{z}' | head -1", shell=True, capture_output=True, text=True).stdout
    dest = REPO if first.startswith("generations/") else GEN
    sh(f"unzip -q -n '{z}' -d '{dest}'", cwd=BASE)
    print("распакован", z.name, "->", dest.relative_to(BASE))
checks = {"04: diffmean90/L24_a1": (GEN / "diffmean90/L24_a1/items.jsonl").exists(),
          "07: steer_hard13": (GEN / "steer_hard13/L20_a1/items.jsonl").exists(),
          "09: steer_lagging2": (GEN / "steer_lagging2/L20_a1/items.jsonl").exists(),
          "Mac: steer_mac_night": any((GEN / "steer_mac_night/L20_a1").glob("*_to_*.json"))}
for k, ok in checks.items():
    print("✓" if ok else "✗ нет", k)
'''

GENERATE = r'''
# недостающее: L20-варианты для es/fr и 13 пар из потерянного 08 + 5 новых вариантов для zh/ja (~35 мин)
ALL = " ".join(f"{s}:{t}" for s in "ar de en es fr ja zh ru hi ko".split() for t in "ar de en es fr ja zh ru hi ko".split() if s != t)
t0 = time.time()
sh(f"{PY} steer_multi.py --configs configs_slim.json --pairs {ALL} --out-root {GEN / 'slim'} --batch-size 140")
print(f"\n=== {(time.time() - t0) / 60:.0f} мин")
'''

JUDGE = r'''
# судья: ночные ответы с Mac и новое (~20 тыс. ответов, ~50 мин)
for d in sorted(list((GEN / "steer_mac_night").glob("*/")) + list((GEN / "slim").glob("*/"))):
    if not d.is_dir() or d.name.startswith("_") or (d / "items.jsonl").exists():
        continue
    t0 = time.time()
    sh(f"{PY} evaluate_items.py --gen-dir {d} --out-dir {d} --judge-model Qwen/Qwen3-8B --dtype bfloat16")
    print(f"--- {d.parent.name}/{d.name}: {(time.time() - t0) / 60:.1f} мин\n")
'''

MOSAIC = r'''
roots = " ".join(str(GEN / r) for r in ("slim", "steer_mac_night", "steer_lagging2", "steer_hard13", "diffmean90"))
sh(f"{PY} mosaic_cv.py --roots {roots} --out {GEN / 'mosaic'}")
print("\nдля сравнения (ноутбук 03, все 70 вопросов, среднее LSS по парам): промпт на целевом языке 0.982, промпт на английском 0.974")
'''

PACK = r'''
sh(f"tar czf {BASE / 'steering_slim_results.tgz'} mosaic slim/*/items.jsonl steer_mac_night/*/items.jsonl", cwd=GEN)
print("архив:", BASE / "steering_slim_results.tgz")
'''

BACKGROUND = r'''
# ВАРИАНТ Б: шаги генерации, судьи и мозаики в фоне (переживает закрытие браузера, пока жива Jupyter-сессия)
sh(f"nohup bash run_slim.sh > {BASE / 'run_slim.log'} 2>&1 &")
'''

TAIL = r'''
sh(f"grep -E '^===|\\] [0-9]+ answers|overall|распак|WARNING' {BASE / 'run_slim.log'} | tail -n 25", cwd=BASE)
'''

cells = [
    md("""
# Steering: облегчённый финал tiny-aya (мозаика из сохранённых результатов)

Пересчитываем только недостающее:
- **судья** для ночных ответов с Mac (36 пар без L20 + слои 19/21 для 20 худших пар);
- **генерация + судья** L20-вариантов для 31 пары из потерянных ноутбуков 06 (es, fr) и 08;
- **5 новых вариантов для zh и ja** (контраст с en, L19 + L20, α = 0.9) против латиницы и зацикливания;
- **мозаика** из всех источников (04, 07, 09, Mac, новое): вариант на целевой язык + свой для пары, если лучше > 0.02; честная оценка на 20 стратифицированных разбиениях и выбор по всем 70 вопросам для сабмишена.

На A100 ~1.5 ч (генерация ~35 мин, судья ~50 мин). Всё возобновляемое.
"""),
    md("## 1. Настройки, токен, установка, данные (как в ноутбуке 10; при повторном запуске пропускаются)"),
    code(B.SETTINGS), code(B.TOKEN), code(B.INSTALL), code(B.DATA),
    md("## 2. Сохранённые результаты"),
    code(UPLOAD),
    md("## 3. Скрипты и варианты"),
    code("%%writefile {REPO}/steer_multi.py\n" + SRC["steer_multi.py"]),
    code("%%writefile {REPO}/evaluate_items.py\n" + SRC["evaluate_items.py"]),
    code("%%writefile {REPO}/mosaic_cv.py\n" + SRC["mosaic_cv.py"]),
    code("%%writefile {REPO}/run_slim.sh\n" + SRC["run_slim.sh"]),
    code("(REPO / 'configs_slim.json').write_text('''" + CONFIGS + "''')\n"
         "print([(c['name'], len(c['pairs'])) for c in json.loads((REPO / 'configs_slim.json').read_text())])"),
    md("## 4А. По шагам\n\n### Генерация недостающего (~35 мин)"),
    code(GENERATE),
    md("### Судья (~50 мин)"),
    code(JUDGE),
    md("### Мозаика и честная оценка"),
    code(MOSAIC),
    code(PACK),
    md("## 4Б. Или всё в фоне (вместо 4А)"),
    code(BACKGROUND),
    code(TAIL),
]
write(str(Path(__file__).parent / "11_cluster_slim.ipynb"), cells)
print("written 11")
