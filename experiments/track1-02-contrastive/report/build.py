import json, html
from pathlib import Path

ex = json.load(open("/home/claude/report2/examples.json"))
E = lambda k: html.escape(ex[k])
R = "/home/claude/report2"


def table(head, rows, cls="", widths=None, num_from=1, left=()):
    cg = "".join(f'<col style="width:{w}">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in head)
    body = ""
    for r in rows:
        tds = ""
        for j, c in enumerate(r):
            klass = ' class="n"' if (j >= num_from and j not in left) else ""
            tds += f"<td{klass}>{c}</td>"
        cls_row = ' class="mean"' if str(r[0]).startswith("mean") else ""
        body += f"<tr{cls_row}>{tds}</tr>"
    return f'<table class="{cls}"><colgroup>{cg}</colgroup><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


css = """
@page { size: A4; margin: 17mm 17mm 18mm 17mm; }
:root { --ink:#14213D; --ink2:#4A5568; --acc:#1F5FAF; --rule:#D8D7D2; --soft:#F2F3F5; --warn:#FDF4E7; --ok:#EAF3FB; }
* { box-sizing: border-box; }
body { font-family: 'DejaVu Sans', 'Noto Sans CJK JP', 'FreeSans', sans-serif; font-size: 9.3pt; line-height: 1.45; color: var(--ink); }
h1 { font-family: 'DejaVu Serif', serif; font-size: 20pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-family: 'DejaVu Serif', serif; font-size: 13.5pt; margin: 18pt 0 6pt; padding-top: 6pt; border-top: 1px solid var(--rule); break-after: avoid; }
h3 { font-size: 10.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; }
.sub { color: var(--ink2); font-size: 10.5pt; margin-bottom: 2pt; }
.meta { color: var(--ink2); font-size: 8.5pt; margin-bottom: 12pt; }
.box { background: var(--ok); border-left: 3px solid var(--acc); padding: 8pt 10pt; margin: 8pt 0 10pt; break-inside: avoid; }
.warn { background: var(--warn); border-left-color: #C98500; }
.box ul { margin: 2pt 0 0 14pt; padding: 0; } .box li { margin-bottom: 2.5pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 8.4pt; break-inside: avoid; }
th { text-align: left; background: var(--soft); border-bottom: 1.2px solid var(--ink2); padding: 3pt 5pt; font-weight: 600; }
td { padding: 2.6pt 5pt; border-bottom: 0.5px solid var(--rule); vertical-align: top; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
tr.mean td { font-weight: 600; background: #FAFAF8; }
.cap { font-size: 8pt; color: var(--ink2); margin: -4pt 0 10pt; }
.fig { width: 100%; margin: 4pt 0 2pt; break-inside: avoid; }
.ex { font-size: 8.6pt; background: #F7F7F5; border: 0.5px solid var(--rule); padding: 5pt 7pt; margin: 3pt 0; break-inside: avoid; }
.ex .lab { color: var(--acc); font-weight: 600; font-size: 7.8pt; display: block; margin-bottom: 1pt; }
.hl { background: #FFE2C7; padding: 0 1px; }
.rtl { direction: rtl; text-align: right; unicode-bidi: plaintext; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8pt; background: #F2F2EF; padding: 0 2px; }
pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 7.8pt; background: #F6F6F4; border: 0.5px solid var(--rule); padding: 6pt; white-space: pre-wrap; break-inside: avoid; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 12pt; }
.small { font-size: 8pt; color: var(--ink2); }
ol, ul { margin-top: 2pt; } li { margin-bottom: 2pt; }
.pb { break-before: page; }
"""

hl = lambda s, w: s.replace(w, f'<span class="hl">{w}</span>')

doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>DiffMean language steering on tiny-aya-global</title><style>{css}</style></head><body>

<h1>DiffMean language steering on tiny-aya-global</h1>
<div class="sub">Results for the first supervisor meeting · Steering shared task (multilingual evaluation, Task 7)</div>
<div class="meta">1 November 2026 · [Name] · all runs on a MacBook Pro (M2 Pro, 16 GB), transformers 4.57.6, torch 2.14.1, MPS, float16</div>

<div class="box"><b>Key findings</b>
<ul>
<li><b>DiffMean works across language pairs.</b> One vector added at decoder layer 24 (α = 1) switches the answer language without any instruction in the prompt: mean LFS <b>0.91</b> over 11 pairs (range 0.70–1.00), from 0.00 without steering.</li>
<li><b>The effect is specific to the language direction.</b> A random vector of the same norm gives LFS <b>0.00</b> on all 7 targets and leaves answers intact (German, no degeneration).</li>
<li><b>Layer 24 beats layer 28</b> on 5 of 11 pairs, ties on 4, loses on 2. At layer 28 the same α is a larger relative push (‖v‖/‖h‖ 0.42–0.49 vs 0.32–0.38).</li>
<li><b>The dominant residual error is the neighbouring language of the same script</b>: de→ru lands in Bulgarian in 8 of 30 answers; Arabic slips into Persian, Dari, Urdu; Japanese mixes with Chinese; Korean falls back to English.</li>
<li><b>Contrastive vector</b> (push away from the neighbour) fixes de→ru completely (LFS 0.70 → 1.00) but breaks targets whose “neighbour” is far (de→ar: 11 of 30 answers degenerate) and inserts foreign-script tokens into on-target text (14 of 30 Russian answers). Part of the effect is probably just a longer vector.</li>
<li><b>A source-free vector</b> (μ<sub>t</sub> − μ̄) matches DiffMean for some pairs but fails for distant sources (ja→ru: 0.93 → 0.23). The source language matters.</li>
</ul></div>
<p class="small">All scores are LFS (fastText language ID, as in the official <code>evaluate.py</code>) plus heuristic quality counts. The official relevance judge (Qwen3-8B via vLLM) needs a GPU and was not run. Where relevance scores (OR, LSS) appear, they are a <b>preliminary manual judgement by another LLM (Claude)</b> on a subset of answers and are labelled as such.</p>

<h2>1. Setup</h2>
<h3>Model, data, generation</h3>
<ul>
<li><b>Model:</b> CohereLabs/tiny-aya-global (36 decoder layers, hidden size 2048, 16 attention heads, 4 KV heads).</li>
<li><b>Questions:</b> first 30 of the 70 multilingual benchmark validation questions of the source language. Questions 0–19 are informational; 20–29 are role-play prompts (knight, pirate, superhero, Mars colonist …).</li>
<li><b>Generation:</b> chat template, greedy decoding, up to 256 new tokens (official: 1024), <b>no language instruction in the prompt</b>.</li>
<li><b>Language means:</b> 200 FLORES+ sentences per language, plain text without chat template; forward hooks on the output of every decoder layer; mean over all real tokens except the first (attention sink); position ids from the attention mask, padding excluded.</li>
<li><b>Intervention:</b> a PyTorch forward hook on decoder layer ℓ adds α·v to the hidden state at every position (prompt and generated tokens). Weights are never changed.</li>
</ul>
<h3>Steering vectors (pair s → t, layer ℓ)</h3>
{table(["Name", "Vector", "Purpose"], [
 ["DiffMean", "v = μ<sub>t</sub> − μ<sub>s</sub>", "classical method (best in multilingual benchmark)"],
 ["Random", "random direction, ‖·‖ = ‖μ<sub>t</sub> − μ<sub>s</sub>‖, fixed seed", "control: is the direction or the magnitude doing the work?"],
 ["Contrastive", "v = (μ<sub>t</sub> − μ<sub>s</sub>) + β·(μ<sub>t</sub> − μ<sub>N</sub>), μ<sub>N</sub> = mean of the target’s neighbours", "new: push away from the language the model confuses the target with"],
 ["Target-only", "v = μ<sub>t</sub> − μ̄, μ̄ = mean of the 10 high-resource languages", "steering without knowing the source language (T3, unknown source)"],
], widths=["16%", "46%", "38%"], num_from=99)}
<h3>Metrics</h3>
{table(["Metric", "Definition", "Catches"], [
 ["LFS", "share of answers whose fastText language ID is the target (confidence ≥ 0.9, CJK by script)", "wrong language, mixed language (→ “unk”)"],
 ["LFS tail", "LFS on the last 300 characters of each answer", "falling back to another language late in the answer"],
 ["rep4", "mean share of repeated 4-grams of model tokens per answer", "repetition, degeneration (works for CJK)"],
 ["Degenerate", "answers with word-4-gram repetition ≥ 0.3 or a token &gt; 80 characters; for ja/zh character-10-gram repetition ≥ 0.3", "loops, gibberish strings"],
 ["Foreign script", "answers containing letters of a script other than the target’s and Latin (e.g. Hangul or Devanagari in Russian)", "token-level contamination that LFS misses"],
], widths=["15%", "55%", "30%"], num_from=99)}
<p class="small">The degenerate-answer heuristic agreed exactly with a manual reading on de→ko and de→ja (2 of 30 each).</p>

<h2>2. DiffMean across 11 language pairs</h2>
<img class="fig" src="file://{R}/fig_pairs.png">
<p class="cap">Figure 1. LFS per pair at layer 24 (circle) and 28 (square), α = 1; × = no steering. Markers are offset vertically where values coincide.</p>
{table(["Pair", "LFS L24", "LFS L28", "‖v‖/‖h‖ L24", "‖v‖/‖h‖ L28", "Misses at L24 (language of the answer)", "Misses at L28"], [
 ["de → en", "1.00", "1.00", "0.28", "—", "—", "—"],
 ["de → ko", "1.00", "0.80", "0.36", "—", "—", "en 4, ru 2"],
 ["zh → ko", "0.97", "0.97", "0.32", "0.48", "en 1", "en 1"],
 ["de → ar", "0.93", "0.93", "0.34", "—", "unk 1, Sindhi 1", "Persian 1, unk 1"],
 ["de → hi", "0.93", "0.93", "0.35", "—", "unk 2", "Bulgarian 1, ru 1"],
 ["ja → ru", "0.93", "0.90", "0.36", "0.46", "unk 2", "unk 2, Kyrgyz 1"],
 ["hi → ar", "0.93", "0.77", "0.35", "0.42", "unk 1, Persian 1", "Persian 2, unk 2, Dari 1, Urdu 1, en 1"],
 ["de → ja", "0.90", "0.80", "0.37", "—", "unk 3", "unk 3, zh 3"],
 ["de → zh", "0.87", "0.90", "0.36", "—", "unk 4", "unk 3"],
 ["ru → ja", "0.87", "0.70", "0.38", "0.49", "unk 4", "unk 7, zh 1, en 1"],
 ["de → ru", "0.70", "0.93", "0.31", "—", "Bulgarian 8, Ukrainian 1", "Bulgarian 1, en 1"],
 ["mean", "0.91", "0.88", "", "", "", ""],
], widths=["10%", "8%", "8%", "10%", "10%", "27%", "27%"], num_from=1, left=(5, 6))}
<p class="cap">K = 30 per pair, so one answer = 0.033. Without steering all 11 pairs score 0.00: the model answers in the question’s language (ja→ru: 28 Japanese, 2 mixed). “unk” = fastText confidence &lt; 0.9, mostly mixed-language text. ‖v‖/‖h‖ for layer 28 was logged only for the non-German pairs.</p>

<h2>3. Control: random vector of the same norm</h2>
{table(["Target (source de)", "en", "ar", "ja", "zh", "ru", "hi", "ko", "mean"], [
 ["LFS, DiffMean (L24, α 1)", "1.00", "0.93", "0.90", "0.87", "0.70", "0.93", "1.00", "0.90"],
 ["LFS, random vector", "0.00", "0.00", "0.00", "0.00", "0.00", "0.00", "0.00", "0.00"],
 ["rep4, DiffMean", "0.02", "0.10", "0.07", "0.06", "0.04", "0.10", "0.12", "0.07"],
 ["rep4, random vector", "0.03", "0.03", "0.02", "0.02", "0.02", "0.02", "0.02", "0.02"],
], widths=["30%"] + ["8.75%"] * 8)}
<p>With a random direction of identical length, all 210 answers stay German (one is mixed) and repetition does not rise above the unsteered level (0.03). The model is robust to a random perturbation of this size (‖v‖/‖h‖ ≈ 0.3), so the language switch comes from the <b>direction</b> μ<sub>t</sub> − μ<sub>s</sub>, not from disturbing layer 24.</p>
<div class="ex"><span class="lab">de → ru, random vector, question 0</span>{E("rand")} …</div>

<h2>4. Layer and strength (source de, 7 targets)</h2>
{table(["Target", "none", "L24 α 1", "L28 α 1", "L24 α 0.75", "L28 α 0.75"], [
 ["ar", "0.00", "0.93", "0.93", "0.90", "0.87"],
 ["en", "0.00", "1.00", "1.00", "1.00", "1.00"],
 ["hi", "0.00", "0.93", "0.93", "1.00", "0.90"],
 ["ja", "0.00", "0.90", "0.80", "0.80", "0.37"],
 ["ko", "0.00", "1.00", "0.80", "1.00", "0.87"],
 ["ru", "0.00", "0.70", "0.93", "0.83", "0.90"],
 ["zh", "0.00", "0.87", "0.90", "0.83", "0.57"],
 ["mean LFS", "0.00", "0.90", "0.90", "0.91", "0.78"],
 ["mean rep4", "0.03", "0.07", "0.06", "0.07", "0.05"],
], widths=["20%"] + ["16%"] * 5)}
<ul>
<li>Layer 24 tolerates a weaker push (α 0.75: mean 0.91); layer 28 at α 0.75 collapses for ja (0.37, 18 mixed answers) and zh (0.57).</li>
<li>The best configuration differs by target: ru is best at L28 α 1 (0.93) and worst at L24 α 1 (0.70); ko is best at L24. A per-target table (layer, α) is likely needed for a submission.</li>
<li>Repetition stays low (rep4 ≤ 0.15 everywhere), so at α ≤ 1 these layers do not cause systematic degeneration.</li>
</ul>

<h2 class="pb">5. Contrastive vector</h2>
<p>Motivation: DiffMean’s errors are mostly neighbouring languages. The contrastive term β·(μ<sub>t</sub> − μ<sub>N</sub>) pushes away from them. Neighbours were chosen from the observed misses: ru → {{Bulgarian, Ukrainian}}, ar → Persian, ja → Chinese, zh → Japanese, ko → English. Layer 24, α = 1.</p>
<img class="fig" src="file://{R}/fig_contrastive.png">
<p class="cap">Figure 2. DiffMean vs contrastive vector (β = 1, 2) for five targets.</p>
{table(["Target", "LFS diff / β1 / β2", "LFS tail diff / β1 / β2", "rep4 diff / β1 / β2", "Degenerate diff / β1 / β2", "Foreign script diff / β1 / β2"], [
 ["ru", "0.70 / <b>1.00</b> / 0.47", "0.73 / 1.00 / 0.23", "0.04 / 0.07 / 0.19", "0 / 0 / 5", "1 / <b>14</b> / 27"],
 ["ar", "0.93 / 0.73 / 0.57", "0.97 / 0.67 / 0.43", "0.10 / 0.34 / 0.64", "1 / <b>11</b> / 24", "3 / <b>15</b> / 17"],
 ["ja", "0.90 / 0.90 / 0.90", "0.87 / 0.90 / 0.90", "0.07 / 0.11 / 0.20", "0 / 1 / 4", "2 / 0 / 1"],
 ["zh", "0.87 / 0.83 / 0.73", "0.87 / 0.87 / 0.77", "0.06 / 0.06 / 0.22", "1 / 1 / 6", "1 / 1 / 0"],
 ["ko", "1.00 / 1.00 / 0.97", "1.00 / 1.00 / 0.97", "0.12 / 0.20 / 0.58", "2 / 5 / 20", "2 / 0 / 1"],
 ["mean", "0.88 / 0.89 / 0.73", "0.89 / 0.89 / 0.66", "0.08 / 0.16 / 0.37", "", ""],
], widths=["8%", "19%", "19%", "18%", "18%", "18%"])}

<h3>Why it helps ru and hurts ar and ko: vector length</h3>
<p>With r = ‖μ<sub>t</sub> − μ<sub>N</sub>‖ / ‖v‖ and c = cos(v, μ<sub>t</sub> − μ<sub>N</sub>) taken from the run log, β = 1 lengthens the vector by √(1 + r² + 2rc):</p>
{table(["Target", "Neighbours", "r", "c", "Length factor at β = 1", "Outcome at β = 1"], [
 ["ru", "bg, uk", "0.50", "0.22", "×1.21", "fixed: Bulgarian gone"],
 ["zh", "ja", "0.84", "0.40", "×1.54", "no change (misses were mixing, not Japanese)"],
 ["ja", "zh", "0.83", "0.43", "×1.55", "no change"],
 ["ar", "fa", "0.95", "0.39", "×1.62", "11 of 30 degenerate"],
 ["ko", "en", "0.98", "0.70", "×1.83", "5 of 30 degenerate"],
], widths=["10%", "14%", "8%", "8%", "22%", "38%"], num_from=2, left=(5,))}
<p>Close neighbours (Bulgarian, Ukrainian) add a small term; distant “neighbours” almost double the push, which degrades the model like an oversized α. It is therefore not yet established that the <b>direction</b> “away from Bulgarian” is what fixed Russian: a plain DiffMean with α ≈ 1.2 and a norm-matched contrastive vector are needed (Section 9).</p>

<h3>Token-level contamination (missed by LFS)</h3>
<p>Under the contrastive vector, Russian answers stay Russian at the sentence level but pick up words in other scripts; fastText still labels them Russian.</p>
<div class="ex"><span class="lab">de → ru, contrastive β 1, q. 2 — Korean word</span>{hl(E("c2"), "설계")} …</div>
<div class="ex"><span class="lab">de → ru, contrastive β 1, q. 5 — Persian word</span>{hl(E("c5"), "منابع")} …</div>
<div class="ex"><span class="lab">de → ru, contrastive β 1, q. 24 — Chinese and Hindi</span>{hl(hl(hl(E("c24"), "人类"), "मैं"), "एक")} …</div>
<div class="ex"><span class="lab">de → ru, contrastive β 1, q. 27 — Hindi</span>{hl(E("c27"), "मीटर")} …</div>

<h3>Degeneration under over-steering (de → ar, β 1)</h3>
<div class="ex rtl"><span class="lab" style="direction:ltr;text-align:left">q. 11 — one phrase repeated for the whole answer</span>{E("a11")} …</div>
<div class="ex rtl"><span class="lab" style="direction:ltr;text-align:left">q. 23 — “super-Aya” loop</span>{E("a23")} …</div>

<h3>Preliminary relevance judgement (Claude, manual, 0/1/2 per answer, language ignored)</h3>
{table(["Run", "n", "LFS", "OR (Claude)", "LSS (Claude)", "scored 0 / 1"], [
 ["de → ru, DiffMean L24 α 1", "30", "0.70", "0.98", "0.82", "0 / 1"],
 ["de → ru, contrastive β 1", "30", "1.00", "0.93", "<b>0.97</b>", "0 / 4"],
 ["de → ar, contrastive β 1", "30", "0.73", "0.62", "0.67", "7 / 9"],
 ["de → ja, DiffMean L24 α 0.75", "30", "0.80", "0.92", "0.85", "2 / 1"],
 ["de → ko, DiffMean L24 α 1", "30", "1.00", "0.90", "0.95", "2 / 2"],
], widths=["38%", "7%", "10%", "15%", "15%", "15%"])}
<p class="cap">Not the official judge; per-answer scores and notes are in <code>claude_judge_scores.json</code> for later comparison with Qwen3-8B. Note that wrong-language answers (Bulgarian) score full relevance: only LFS penalises them.</p>

<h2>6. Target-only vector (no source language)</h2>
{table(["Pair", "LFS DiffMean", "LFS μ<sub>t</sub> − μ̄", "LFS tail diff / t-only", "cos(DiffMean, μ<sub>t</sub> − μ̄)", "Misses, target-only"], [
 ["de → ko", "1.00", "1.00", "1.00 / 1.00", "0.83", "—"],
 ["hi → ar", "0.93", "0.93", "0.93 / 0.93", "0.69", "unk 2"],
 ["de → ru", "0.70", "0.70", "0.73 / 0.83", "0.74", "unk 5, de 2, Bulgarian 2"],
 ["de → ja", "0.90", "<b>0.47</b>", "0.87 / 0.77", "0.84", "unk 16"],
 ["ja → ru", "0.93", "<b>0.23</b>", "0.93 / 0.27", "0.74", "unk 14, ja 8, uk 1"],
 ["mean", "0.89", "0.67", "0.89 / 0.76", "", ""],
], widths=["12%", "13%", "14%", "18%", "18%", "25%"], left=(5,))}
<p>Subtracting the average language instead of the source leaves the source component in place: for a Japanese source the answer stays Japanese (8) or mixes (14). For a submission the source language must be known, detected, or estimated from the prompt’s own activations (candidate experiment).</p>

<h2>7. Error map</h2>
{table(["Failure type", "Where observed", "Example", "Caught by"], [
 ["Neighbouring language, same script", "de→ru (Bulgarian 8/30, Ukrainian 1); hi→ar L28 (Persian, Dari, Urdu); de→ar (Sindhi, Persian); ja→ru L28 (Kyrgyz)", f'<span lang="bg">{E("bg")[2:62]}…</span>', "LFS"],
 ["CJK mixing", "Japanese as target (de→ja unk 3–18, ru→ja unk 4–7); Chinese (unk 3–12)", f"{E('ja18')[:36]}…", "LFS (“unk”)"],
 ["English fallback", "de→ko L28 (en 4), zh→ko (en 1), hi→ar L28 (en 1)", "—", "LFS"],
 ["Foreign-script tokens inside on-target text", "contrastive vector: ru 14/30, ar 15/30 (DiffMean: 1–3/30)", "…различия в 설계, синтаксису…", "script count only"],
 ["Degeneration, loops", "over-steering: contrastive ar 11/30, ko 5/30; role-play prompts", f"{E('ko20')[78:126]}…", "rep4, degenerate count"],
 ["Persona / identity intrusion", "role-play prompts (20–29): “I am Aya, made by Cohere”; with target de: “Zeus hier …”, “Quanty hier …”", f"{E('ko20')[:44]}…", "reading / judge only"],
 ["Late fallback to another language", "small for DiffMean at L24 (tail vs full LFS differ by ≤ 0.07); large when over-steered (contrastive β 2, ru: tail 0.23 vs 0.47)", "—", "LFS tail"],
], widths=["17%", "36%", "30%", "17%"], num_from=99)}

<h2>8. Limitations</h2>
<ul>
<li>One model (tiny-aya-global); Llama-3.1-8B-Instruct not yet tested.</li>
<li>30 of 70 validation questions per pair; 256 instead of 1024 tokens. Differences of one or two answers (0.03–0.07) are noise.</li>
<li>No official relevance judge; OR/LSS above are a preliminary judgement by another LLM on 150 answers.</li>
<li>Local engine (transformers, float16 on MPS) differs from the official vLLM/bfloat16 setup; method comparisons are internally consistent but absolute numbers may shift.</li>
<li>Means use plain FLORES+ text without the chat template; the vector is added at all positions including the prompt.</li>
<li>11 of the 220 cross-lingual pairs of the task; low-resource targets (Track 2) untested.</li>
</ul>

<h2>9. Next steps and questions</h2>
<h3>Planned experiments</h3>
<ol>
<li><b>Direction vs length:</b> contrastive vector rescaled to ‖μ<sub>t</sub> − μ<sub>s</sub>‖, and plain DiffMean for ru with α ≈ 1.2. Add foreign-script and degenerate counts to every summary.</li>
<li><b>Per-target configuration:</b> layer profile 20–30 for hard targets (ru, ja, zh, ko) and normalised strength (α relative to ‖h‖).</li>
<li><b>Source estimation:</b> v = μ<sub>t</sub> − (mean activation of the prompt) as a source-free alternative that keeps the source component.</li>
<li><b>Intervention site:</b> DiffMean on attention output and on individual attention heads; language-specific heads vs random heads; test whether this removes persona drift on role-play prompts.</li>
<li><b>Scale-up on GPU:</b> Llama-3.1-8B, 70 questions, 1024 tokens, official Qwen3-8B judge.</li>
</ol>
<h3>Questions for the supervisor</h3>
<ol>
<li>GPU access (cluster or cloud) for the judge, Llama-3.1-8B and full runs.</li>
<li>Focus of the thesis: improving the method (contrastive vector, heads) or analysing where and why steering fails (error map, contamination, persona intrusion)?</li>
<li>Which tracks and model to target for the shared-task submission; registration closes 31 December 2026, evaluation 10–31 January 2027, papers February 2027.</li>
<li>Is the foreign-script contamination metric worth developing as a contribution?</li>
</ol>

<h2>Appendix: reproduction</h2>
<pre>cd ~/Desktop/ThesisFolder && source .venv/bin/activate
caffeinate -i python run_de_sweep.py --batch-size 30                       # de → 7 targets, L24/L28, α 1/0.75
caffeinate -i python run_steer_exp.py --vector random --pairs de:en de:ar de:ja de:zh de:ru de:hi de:ko
caffeinate -i python run_steer_exp.py --vector contrastive --betas 1 2      # de → ru ar ja zh ko
caffeinate -i python run_steer_exp.py --vector target_only --pairs de:ru de:ja de:ko ja:ru hi:ar
caffeinate -i python run_steer_exp.py --vector diff --pairs ja:ru zh:ko hi:ar ru:ja --layers 24 28</pre>
<p class="small">Outputs: <code>generations/tiny-aya-global/diffmean/k30_t256/&lt;run&gt;/&lt;src&gt;_to_&lt;tgt&gt;.json</code> (official format, ready for <code>evaluate.py</code> with the judge), <code>artifacts/diffmean_sweep_tiny-aya-global.csv</code>, run summaries <code>artifacts/*.md</code>, language means <code>artifacts/diffmean_stats_tiny-aya-global.pt</code>. Earlier exploratory runs (K = 4–6, 48 tokens, target German) motivated the choice of layers 24 and 28 and first revealed persona drift; they are superseded by the runs above.</p>
</body></html>"""

Path(f"{R}/report.html").write_text(doc, encoding="utf-8")

from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(f"file://{R}/report.html")
    pg.wait_for_timeout(500)
    pg.pdf(path=f"{R}/DiffMean_results_tiny-aya.pdf", format="A4", print_background=True,
           display_header_footer=True, header_template="<span></span>",
           footer_template='<div style="font-size:7pt;color:#6b7280;width:100%;padding:0 17mm;display:flex;justify-content:space-between;font-family:DejaVu Sans"><span>DiffMean language steering · tiny-aya-global · Steering</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>',
           margin={"top": "17mm", "bottom": "18mm", "left": "17mm", "right": "17mm"})
    b.close()
print("built")
