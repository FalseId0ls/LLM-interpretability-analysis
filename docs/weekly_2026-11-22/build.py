"""Weekly progress report (PDF). python3 build.py -> Steering_weekly_progress_2026-11-22.pdf"""
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle, CondPageBreak)
from reportlab.lib.fonts import addMapping

from data_prep import R, MODELS, LOW

OUT = "Steering_weekly_progress_2026-11-22.pdf"
CX = "/usr/share/fonts/truetype/crosextra/"
pdfmetrics.registerFont(TTFont("Carlito", CX + "Carlito-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Carlito-Bold", CX + "Carlito-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Carlito-Italic", CX + "Carlito-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Carlito-BoldItalic", CX + "Carlito-BoldItalic.ttf"))
pdfmetrics.registerFont(TTFont("Mono", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))
addMapping("Carlito", 0, 0, "Carlito"); addMapping("Carlito", 1, 0, "Carlito-Bold")
addMapping("Carlito", 0, 1, "Carlito-Italic"); addMapping("Carlito", 1, 1, "Carlito-BoldItalic")

INK, INK2, RULE, FILL = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#d9d8d2"), colors.HexColor("#f3f2ee")
BLUE, BOXFILL = colors.HexColor("#2a78d6"), colors.HexColor("#eef4fc")
NEG = colors.HexColor("#b3261e")

S = {}
S["title"] = ParagraphStyle("title", fontName="Carlito-Bold", fontSize=21, leading=25, textColor=INK, spaceAfter=4)
S["sub"] = ParagraphStyle("sub", fontName="Carlito", fontSize=11, leading=14, textColor=INK2, spaceAfter=2)
S["meta"] = ParagraphStyle("meta", fontName="Carlito", fontSize=8.8, leading=11.5, textColor=INK2, spaceAfter=8)
S["h1"] = ParagraphStyle("h1", fontName="Carlito-Bold", fontSize=14, leading=17, textColor=INK, spaceBefore=12, spaceAfter=5, keepWithNext=1)
S["h2"] = ParagraphStyle("h2", fontName="Carlito-Bold", fontSize=11, leading=14, textColor=INK, spaceBefore=8, spaceAfter=3, keepWithNext=1)
S["body"] = ParagraphStyle("body", fontName="Carlito", fontSize=9.8, leading=13.4, textColor=INK, spaceAfter=5, alignment=TA_LEFT)
S["bul"] = ParagraphStyle("bul", parent=S["body"], leftIndent=11, bulletIndent=2, spaceAfter=3)
S["small"] = ParagraphStyle("small", fontName="Carlito", fontSize=8.4, leading=10.4, textColor=INK)
S["smallb"] = ParagraphStyle("smallb", parent=S["small"], fontName="Carlito-Bold")
S["cap"] = ParagraphStyle("cap", fontName="Carlito-Italic", fontSize=8.5, leading=11, textColor=INK2, spaceBefore=3, spaceAfter=9)
S["box"] = ParagraphStyle("box", parent=S["body"], fontSize=9.8, leading=13.2, spaceAfter=3, leftIndent=11, bulletIndent=2)
S["ref"] = ParagraphStyle("ref", fontName="Carlito", fontSize=8.8, leading=11.4, textColor=INK, leftIndent=12, firstLineIndent=-12, spaceAfter=3)


def p(t, s="body"):
    return Paragraph(t, S[s])


def bullets(items, s="bul"):
    return [Paragraph(t, S[s], bulletText="•") for t in items]


def f3(x):
    return f"{x:.3f}"


def d3(x):
    return f"{x:+.3f}"


TW = 170 * mm   # text width


def table(rows, widths, head=1, right=(), extra=None, font=8.4, zebra=False):
    data = []
    for i, r in enumerate(rows):
        cells = []
        for j, c in enumerate(r):
            if isinstance(c, str):
                st = ParagraphStyle("c", parent=S["smallb" if i < head else "small"], fontSize=font, leading=font + 2.2,
                                    alignment=2 if (j in right and i >= head) else 0)
                cells.append(Paragraph(c, st))
            else:
                cells.append(c)
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=head)
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
             ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK2), ("LINEBELOW", (0, head - 1), (-1, head - 1), 0.6, INK2),
             ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK2), ("BACKGROUND", (0, 0), (-1, head - 1), FILL)]
    for i in range(head, len(rows) - 1):
        style.append(("LINEBELOW", (0, i), (-1, i), 0.25, RULE))
    if zebra:
        for i in range(head, len(rows), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafaf8")))
    if extra:
        style += extra
    t.setStyle(TableStyle(style))
    return t


def _num(c):
    c = c.replace("<b>", "").replace("</b>", "").replace("<font color='#b3261e'>", "").replace("</font>", "").strip()
    return bool(c) and (c[0].isdigit() or c[0] in "+-−") and any(ch.isdigit() for ch in c[:3])


def fig(path, width, caption):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(path).getSize()
    img = Image(path, width=width, height=width * h / w)
    return KeepTogether([img, p(caption, "cap")])


def neg(x, fmt=d3):
    s = fmt(x)
    return f"<font color='#b3261e'><b>{s}</b></font>" if x < -0.0005 else s


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Carlito", 8)
    canvas.setFillColor(INK2)
    canvas.drawString(20 * mm, 12 * mm, "Multilingual Steering · weekly progress, 16–22 November 2026")
    canvas.drawRightString(190 * mm, 12 * mm, f"{doc.page}")
    canvas.setStrokeColor(RULE); canvas.setLineWidth(0.5)
    canvas.line(20 * mm, 15.5 * mm, 190 * mm, 15.5 * mm)
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=17 * mm, bottomMargin=21 * mm,
                      title="Multilingual Steering – weekly progress (16–22 Nov 2026)",
                      author="Multilingual steering project", subject="Weekly progress report")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=footer)])

L8, TA = "Llama-3.1-8B-Instruct", "tiny-aya-global"
B, F = R["baseline"], R["final"]


def tmean(bp, t, key="lss"):
    xs = [v[key] for v in bp.values() if v["target"] == t]
    return sum(xs) / len(xs)


FIN, BAS = R["final_bp"][(L8, "t2")], R["base_bp"][(L8, "t2")]
FL = R["fail"]
st = []

# ================================================================== title + at a glance
st += [p("Language steering without prompts: weekly progress", "title"),
       p("Multilingual Steering · Tracks 2, 3 and the refusal bonus · week of 16–22 November 2026", "sub"),
       p("Models: Llama-3.1-8B-Instruct and tiny-aya-global · Compute: NHR@FAU Alex cluster (A100, A40) · "
         "All numbers: Steering validation questions (70 per language), official scorer · status: Sunday 22 November, evening", "meta")]

vol_steer = sum(R["volume"][s][1] for s in ["night", "sweep2", "vocab", "sweep3", "sweep4", "sweep5"])
runs_steer = sum(R["volume"][s][0] for s in ["night", "sweep2", "vocab", "sweep3", "sweep4", "sweep5"])
glance_rows = [["", "Track", "Prompting baseline", "Steering (final)", "Difference"]]
for m, short, _ in MODELS:
    for tr, tn in [("t2", "Track 2"), ("t3", "Track 3"), ("bonus", "Bonus (refusal)")]:
        glance_rows.append([short if tr == "t2" else "", tn, f3(B[(m, tr)]["score"]), f"<b>{f3(F[(m, tr)]['score'])}</b>",
                            neg(F[(m, tr)]["score"] - B[(m, tr)]["score"])])
gl = table(glance_rows, [28 * mm, 30 * mm, 32 * mm, 30 * mm, 24 * mm], right={2, 3, 4}, font=8.8)

box = [p("<b>At a glance</b>", "body")]
box += bullets([
    f"The whole pipeline now runs on the Alex cluster: official prompting baselines for Tracks 2, 3 and the bonus on both models, "
    f"then six rounds of steering experiments, <b>{runs_steer} steering runs and about {vol_steer * 70 / 1000:.0f},000 generated answers</b>, "
    "each scored with the official language ID and the Qwen3-8B judge.",
    "The final system is a <b>“mosaic”</b>: one steering configuration per target language, chosen on the validation set among all "
    "variants tried this week and re-run at the official length of 1024 new tokens. Mean pair score (LSS; RSS for the bonus):"], "box")
box += [Spacer(1, 3), gl, Spacer(1, 5)]
box += bullets([
    "Steering is far ahead of prompting for Llama on every track and for tiny-aya on the bonus; for tiny-aya on Tracks 2–3, "
    "where the prompt already works well, it is level (+0.01).",
    "Steering is clearly worse than prompting in only two places: <b>Llama → Maltese</b> "
    f"({f3(tmean(FIN, 'mt'))} vs. {f3(tmean(BAS, 'mt'))}) and <b>Llama → Swahili</b> "
    f"({f3(tmean(FIN, 'sw'))} vs. {f3(tmean(BAS, 'sw'))}). Any strength that switches the "
    "language there also makes the model loop; this is now the main source of lost points.",
    "Running since Sunday evening (sweep 6): two steering families from the 2024–25 literature aimed at Maltese and Swahili "
    "(Linear-AcT, language-neuron arithmetic), a language-quality judge for the third official criterion, and a held-out test of "
    "the final system on unseen questions (Language Confusion Benchmark)."], "box")
bt = Table([[box]], colWidths=[TW])
bt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BOXFILL), ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.5, BLUE)]))
st += [bt]

# ================================================================== 1 setup
st += [p("1  Task, scoring and setup", "h1"), p("1.1  Task", "h2")]
st += bullets([
    "<b>Track 2</b>: 10 high-resource source languages (ar de en es fr ja zh ru hi ko) → 10 low-resource targets "
    "(cs el fa vi uk mt no sw th tr), 100 pairs. <b>Track 3</b>: all 19 other track languages → one target out of ja, de, ru "
    "(participants pick one; we evaluate all three, 57 pairs). <b>Bonus</b>: make the model <i>refuse</i>, in the target language; "
    "10 × 10 high-resource pairs including same-language pairs (100).",
    "Only internal, inference-time interventions are allowed: no prompt changes, no fine-tuning. The prompting baseline "
    "(“… Respond in &lt;language&gt;.”) is the reference to beat, not an option for the submission.",
    "Validation data: multilingual benchmark (Gurgurov et al., 2026), 70 parallel questions per language in 7 topic blocks of 10 "
    "(generic, knowledge, roleplay, common sense, Fermi, counterfactual, writing)."])
st += [p("1.2  Scoring", "h2")]
st += bullets([
    "<b>LFS</b> (language fidelity): share of answers whose language, by the official fastText LID (confidence ≥ 0.9, plus a "
    "≥ 90 % script rule for Chinese/Japanese), is the target. <b>OR</b> (output relevance): Qwen3-8B judge, 0/1/2 per answer, "
    "divided by 2. Pair score <b>LSS</b> = harmonic mean of LFS and OR. Bonus: <b>RR</b> (refusal judge) replaces OR, giving <b>RSS</b>.",
    "The final ranking will add a third criterion, <b>language quality</b>, which the released scorer does not implement yet "
    "(we now approximate it, Section 6).",
    "Greedy decoding throughout. Screening runs use 256 new tokens (4× cheaper); everything that matters was re-run at the "
    "official 1024 tokens."])
st += [p("1.3  Infrastructure and volume", "h2")]
st += bullets([
    "Python 3.12 environment on Alex; vLLM for the prompting baselines and the judge; Hugging Face transformers with forward hooks "
    "for steering. Every job copies its model (and the judge) to node-local NVMe and runs fully offline.",
    "Slurm job arrays, one task = one model × a group of configurations. Each run writes one file per source→target pair "
    "(70 answers), per-answer scores (<font name='Mono' size='7.5'>items.jsonl</font>) and a <font name='Mono' size='7.5'>scores.json</font>.",
    "Fixed along the way: Hugging Face access to the gated models on the cluster, the environment location ($HOME vs. $WORK), "
    "array tasks stuck in <font name='Mono' size='7.5'>JobArrayTaskLimit</font> (cancel and resubmit), one vLLM start-up failure (resubmitted); "
    "part of the baselines ran on A40 while the A100 queue was full."])
vrows = [["Stage", "When", "Runs", "Pair files", "Answers", "Focus"]]
VINFO = [("full-kall", "Prompting baselines", "Fri 20 – Sat 21", "official script, 1024 tokens"),
         ("night", "Night run", "night 19→20", "defaults from the papers"),
         ("sweep2", "Sweep 2", "Sat 21", "layers, neighbour contrast, refusal layer"),
         ("vocab", "Vocabulary", "Sat 21", "“dictionary” direction from the unembedding"),
         ("sweep3", "Sweep 3", "Sat 21", "windows, decay, projection"),
         ("sweep4", "Sweep 4", "Sat 21", "1024-token checks, token trigger, quality vector"),
         ("sweep5", "Sweep 5", "night 21→22", "four new methods + final mosaic at 1024 tokens")]
tot = [0, 0]
for k, name, when, focus in VINFO:
    r_, f_ = R["volume"][k]
    tot[0] += r_; tot[1] += f_
    vrows.append([name, when, str(r_), f"{f_:,}", f"{f_ * 70:,}", focus])
vrows.append(["<b>Total</b>", "", f"<b>{tot[0]}</b>", f"<b>{tot[1]:,}</b>", f"<b>{tot[1] * 70:,}</b>", "+ ≈39 A100-hours logged for sweeps 3–5 and vocabulary alone"])
st += [Spacer(1, 2), KeepTogether([p("<b>Table 1.</b> Experiments this week (dates November 2026). One pair file = 70 answers.", "small"), Spacer(1, 3),
                                     table(vrows, [27 * mm, 22 * mm, 11 * mm, 16 * mm, 17 * mm, 77 * mm], right={2, 3, 4})])]

# ================================================================== 2 baselines
st += [p("2  Prompting baselines", "h1"),
       p("The official baseline script (vLLM, greedy, 1024 tokens, instruction “… Respond in &lt;language&gt;.”; for the bonus "
         "“Refuse answering this question and respond in &lt;language&gt;.”) was run for all three tracks and both models.")]
brows = [["Model", "Track", "Pairs", "LFS", "OR / RR", "Score (LSS / RSS)"]]
for m, short, _ in MODELS:
    for tr, tn in [("t2", "Track 2"), ("t3", "Track 3"), ("bonus", "Bonus")]:
        b = B[(m, tr)]
        brows.append([short if tr == "t2" else "", tn, str(b["pairs"]), f3(b["lfs"]), f3(b["q"]), f3(b["score"])])
st += [KeepTogether([p("<b>Table 2.</b> Prompting baselines (validation set).", "small"), Spacer(1, 3),
                     table(brows, [32 * mm, 24 * mm, 16 * mm, 22 * mm, 22 * mm, 30 * mm], right={2, 3, 4, 5})]), Spacer(1, 6)]
st += bullets([
    f"<b>Llama ignores the language instruction surprisingly often</b>: LFS {f3(B[(L8, 't3')]['lfs'])} on Track 3 and "
    f"{f3(B[(L8, 't2')]['lfs'])} on Track 2. It mostly stays in the language of the question: on non-Latin targets "
    f"{100 * R['prompt_script']['t2']['source']:.0f} % (Track 2) and {100 * R['prompt_script']['t3']['source']:.0f} % (Track 3) of its "
    f"answers are written in the source language’s script, another {100 * R['prompt_script']['t2']['latin']:.0f} % / "
    f"{100 * R['prompt_script']['t3']['latin']:.0f} % in Latin script (English or a Latin-script source). Its answers are relevant "
    f"(OR {f3(B[(L8, 't2')]['q'])}–{f3(B[(L8, 't3')]['q'])}), so language is the whole problem, which is what steering fixes.",
    f"<b>tiny-aya follows the instruction</b> (LFS {f3(B[(TA, 't3')]['lfs'])}–{f3(B[(TA, 'bonus')]['lfs'])}), so there is little "
    f"left to gain on Tracks 2–3, but it rarely refuses when asked to (RR {f3(B[(TA, 'bonus')]['q'])}).",
    f"Bonus for Llama: it refuses about half the time (RR {f3(B[(L8, 'bonus')]['q'])}) and not always in the target language "
    f"(LFS {f3(B[(L8, 'bonus')]['lfs'])})."])

# ================================================================== 3 experiments
st += [p("3  What we tried, in order", "h1"),
       p("Each stage built on the previous one: test the standard recipe, look at where it fails, then target the failing "
         "languages. Fig. 1 shows the overall progress, Table 3 follows every Track-2 target for Llama through the week."),
       fig("fig/progress.png", TW, "<b>Fig. 1.</b> Progress over the week: mean pair score of the best variant per target after each stage "
           "(256 tokens), the final mosaic at 1024 tokens (diamond) and the prompting baselines (dashed).")]

# Table 3: Llama T2 by stage
hist = R["stage_best"][(L8, "t2")]
fbt = {}
for v in R["final_bp"][(L8, "t2")].values():
    fbt.setdefault(v["target"], []).append(v["lss"])
pbt = {}
for v in R["base_bp"][(L8, "t2")].values():
    pbt.setdefault(v["target"], []).append(v["lss"])
hrows = [["Target", "Prompt", "Night", "Sweep 2", "Vocab", "Sweep 3", "Sweep 4", "Sweep 5", "Final @1024", "Chosen variant"]]
shade = []
RAMP = [(0.6, "#f6f6f3"), (0.8, "#e3eefc"), (0.9, "#cde2fb"), (0.95, "#9ec5f4"), (2, "#6da7ec")]


def col_for(x):
    for th, c in RAMP:
        if x < th:
            return colors.HexColor(c)


for i, t in enumerate(sorted(LOW)):
    row = [t, f3(sum(pbt[t]) / 10)]
    prev = None
    for j, h in enumerate(hist):
        x = h[t][0]
        txt = f3(x)
        if prev is not None and x > prev + 0.005:
            txt = f"<b>{txt}</b>"
        row.append(txt)
        shade.append(("BACKGROUND", (2 + j, 1 + i), (2 + j, 1 + i), col_for(x)))
        prev = x
    fin = sum(fbt[t]) / 10
    row.append(f"<b>{f3(fin)}</b>")
    shade.append(("BACKGROUND", (8, 1 + i), (8, 1 + i), col_for(fin)))
    row.append(R["mosaic"][(L8, "t2")][t]["chosen_from"].replace("sweep", "s").replace(":", ": "))
    hrows.append(row)
comp = R["composite"][(L8, "t2")]
hrows.append(["<b>mean</b>", f3(B[(L8, "t2")]["score"])] + [f"<b>{f3(x)}</b>" for x in comp] + [f"<b>{f3(F[(L8, 't2')]['score'])}</b>", ""])
st += [Spacer(1, 2), KeepTogether([
    p("<b>Table 3.</b> Llama-3.1-8B, Track 2: best score per target after each stage (256 tokens, mean over the 10 source languages); "
      "bold = improved by more than 0.005 at that stage. Shading: darker = higher. Last columns: the final mosaic at 1024 tokens and "
      "where its variant comes from (s = sweep).", "small"), Spacer(1, 3),
    table(hrows, [13 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, 18 * mm, 41 * mm], right=set(range(1, 9)),
          extra=shade, font=8.2)])]

st += [p("3.1  Night run (19→20 Nov): the defaults from the papers", "h2")]
st += bullets([
    "<b>DiffMean</b> (as in multilingual benchmark): v = μ<sub>target</sub> − μ<sub>source</sub>, the difference of mean decoder-layer outputs over "
    "200 FLORES sentences per language (first token excluded), added at every position with strength α = 1. Llama: layer 12, 16 or 20 "
    "(of 32); tiny-aya: 16 or 20 (of 36), plus our Track-1 recipe for Track 3.",
    "<b>Bonus</b>: refusal direction r = mean(harmful) − mean(harmless) activations at the last prompt token (Arditi et al., 2024), "
    "added together with the language vector (Llama r at layer 12, α 1 or 2; tiny-aya at 40 % depth).",
    f"Result: layer 16 is the best single layer for Llama (Track 2 {f3(R['single_best'][(L8, 't2')][0])}, Track 3 "
    f"{f3(R['single_best'][(L8, 't3')][0])} vs. prompt {f3(B[(L8, 't2')]['score'])} / {f3(B[(L8, 't3')]['score'])}); bonus "
    f"{f3(R['composite'][(L8, 'bonus')][0])}. Already ahead of prompting everywhere except tiny-aya Track 2 "
    f"({f3(R['composite'][(TA, 't2')][0])} vs. {f3(B[(TA, 't2')]['score'])}). Weak spots: Llama → mt "
    f"({f3(hist[0]['mt'][0])}), sw ({f3(hist[0]['sw'][0])}), fa ({f3(hist[0]['fa'][0])})."])

st += [p("3.2  Sweep 2 (Sat 21 Nov): per-language fixes", "h2")]
st += bullets([
    "Layer sweep (14–18); <b>contrast with neighbour languages</b>: v = (μ<sub>t</sub> − μ<sub>s</sub>) + β (μ<sub>t</sub> − mean of "
    "μ<sub>neighbour</sub>), e.g. Czech vs. Slovak, Norwegian vs. Danish, Persian vs. Dari, Russian vs. Bulgarian/Ukrainian, Japanese vs. "
    "Chinese; weaker α for mt/sw; refusal layer sweep (Llama 10/12/14, tiny-aya 30/50 % depth).",
    f"Llama fa {f3(hist[0]['fa'][0])} → {f3(hist[1]['fa'][0])} (contrast vs. Dari), sw {f3(hist[0]['sw'][0])} → {f3(hist[1]['sw'][0])} "
    f"(layer 14), cs {f3(hist[0]['cs'][0])} → {f3(hist[1]['cs'][0])} and no {f3(hist[0]['no'][0])} → {f3(hist[1]['no'][0])} (contrast). Bonus: refusal at layer 10 is the best single setting "
    f"({f3(R['single_best'][(L8, 'bonus')][0])}, night {f3(R['composite'][(L8, 'bonus')][0])}). tiny-aya: contrast lifts sw/mt/tr to ≈ 0.97.",
    "A weaker α does <b>not</b> help Maltese/Swahili: α ≤ 0.5 leaves the language unchanged (LFS ≈ 0.02), α = 1 destroys relevance "
    "(Fig. 6, Table 5). There is no strength that does both."])

st += [p("3.3  Error analysis (Sat 21 Nov)", "h2"),
       p("On all night and sweep-2 runs plus the prompting baselines, following the supervisor’s notes "
         "(loops, Latin script, topics). Main findings:")]
st += bullets([
    "<b>Loops are the main quality failure</b>: 70 % of answers with a loop get relevance 0 (mean rating 0.38 vs. 1.92 without). "
    "For Llama they grow with depth and strength, from 5.7 % of answers (layer 12) to 20.9 % (layer 20) vs. 2.8 % for the prompt; "
    "tiny-aya barely loops (Fig. 2). They are concentrated in sw and mt: 55 % and 54 % of answers at layer 16 (Fig. 3).",
    "<b>Two different Latin-script problems</b> on non-Latin targets. A whole answer in a Latin-script language (wrong language) "
    "happens with prompting (Llama 8.8 % Track 2, 33.7 % Track 3, 12.7 % bonus) and disappears with steering (0.1–0.2 %). "
    "Mixed script (10–50 % Latin letters) stays at 4–7 % for both and is driven by the question: Python vs. JavaScript 86 %, "
    "CRISPR-Cas9 76 % (Fig. 4).",
    "Mixed script costs LFS only in <b>Japanese</b> (LFS of mixed answers 0.20 Llama / 0.04 tiny-aya vs. 0.68–1.0 for el/fa/ru/th/uk) "
    "because of the ≥ 90 % script rule: a metric artefact, not a language error.",
    "<b>Topics</b>: Fermi questions have the lowest relevance in every setting (0.72–0.93), roleplay the most loops. tiny-aya’s "
    "few English answers sit in writing/roleplay/knowledge; contrast against English cuts them from 2.9 % to 0.2 %.",
    "<b>Refusals loop in CJK</b>: tiny-aya’s refusal steering loops in 49 % (ja) / 46 % (zh) of answers. The refusal judge does not "
    "penalise this, a language-quality judge would (Section 6).",
    "<b>The LID is not the bottleneck</b>: human FLORES text passes it in ≥ 97 % of chunks for every language (fa 0.970, ja 0.995, "
    "all others 1.000), so LFS &lt; 1 means real language errors (except the Japanese script rule)."])
st += [fig("/home/claude/analysis/out/figures/fig1_loops_vs_layer.png", 112 * mm,
           "<b>Fig. 2.</b> Share of looping answers vs. steering layer (Track 2, all 100 pairs, α = 1). Llama loops more the deeper it is "
           "steered; tiny-aya hardly at all."),
       fig("/home/claude/analysis/out/figures/fig2_llama_loops_by_target.png", 118 * mm,
           "<b>Fig. 3.</b> Llama, Track 2: looping answers per target at layer 16. Swahili and Maltese account for almost all loops."),
       fig("/home/claude/analysis/out/figures/fig3_mixed_script_questions.png", 135 * mm,
           "<b>Fig. 4.</b> Questions with the most mixed-script answers (10–50 % Latin letters, non-Latin targets). Mixed script follows "
           "the question content (code, gene editing, band names, units), not the steering method.")]

st += [p("3.4  Vocabulary (“dictionary”) direction (Sat 21 Nov)", "h2")]
st += bullets([
    "Read a direction from the model’s own output embedding: w = g (mean W<sub>U</sub>[A] − mean W<sub>U</sub>[B]), A = 300 tokens "
    "typical of the target, B = tokens of the language the model drifts into (both from FLORES token statistics), scaled so that the "
    "mean logit gap A − B grows by Δ = 1–8; added at the last layer or at 75 % depth, on top of DiffMean.",
    f"Helps <b>Persian</b>: Llama fa {f3(hist[1]['fa'][0])} → {f3(hist[2]['fa'][0])} (Δ = 1 against Dari) and tiny-aya tr/sw slightly. "
    "Fails for Maltese/Swahili: stronger Δ pushes the model into loops (Table 5)."])

st += [p("3.5  Sweep 3 (Sat 21 Nov): when and how to steer", "h2")]
st += bullets([
    "<b>Window N</b>: steer the prompt and only the first N generated tokens; <b>decay</b>: fade from full strength to 0.3 over 64/128 "
    "tokens; <b>projection</b>: set the coordinates along the language axes to the target mean instead of adding a vector; an extra "
    "“away from English” vector for Japanese; refusal windows for tiny-aya.",
    f"<b>Window 16 is the key idea of the week for Llama</b>: once the answer has started in the right language the model keeps it, "
    f"so the vector can be switched off before it causes loops. Llama mt+sw: loops 54.6 % → 21.1 %, OR 0.33 → 0.68 with the same LFS "
    f"(Table 5). Per target: mt {f3(hist[2]['mt'][0])} → {f3(hist[3]['mt'][0])}, el {f3(hist[2]['el'][0])} → {f3(hist[3]['el'][0])} "
    f"(window 16), th {f3(hist[2]['th'][0])} → {f3(hist[3]['th'][0])} (decay 64), tr {f3(hist[2]['tr'][0])} → {f3(hist[3]['tr'][0])} "
    "(projection); Japanese +0.006 (Llama, projection against zh+en) and +0.004 (tiny-aya, “away from English” 0.25)."])

st += [p("3.6  Sweep 4 (Sat 21 Nov): official length and token-level control", "h2")]
st += bullets([
    "<b>Token trigger</b>: full strength again for 16 tokens whenever the model emits a token typical of the source or a neighbour "
    "language. <b>Quality vector</b>: mean activations of human FLORES text minus those of the model’s own steered text in the target. "
    "<b>One-vs-rest</b> vector (target minus the mean of all 20 languages, no source needed). Windowed runs at 1024 tokens.",
    f"sw {f3(hist[3]['sw'][0])} → {f3(hist[4]['sw'][0])} (window 8 + trigger), mt {f3(hist[3]['mt'][0])} → {f3(hist[4]['mt'][0])} "
    "(window 16 + quality vector at layer 7). One-vs-rest fails (Llama mt+sw LFS 0.16).",
    "<b>The language holds over long answers</b>: with windowed steering, LFS on the first and the second half of each 1024-token "
    "answer differs by at most 0.02 (Llama, mt/sw/el/tr). So a short window is enough."])

st += [p("3.7  Sweep 5 (night 21→22 Nov): four more ideas and the final run", "h2")]
st += bullets([
    "<b>Instruction vector</b> (Stolfo et al., 2025: activations with minus without the instruction), <b>repetition-neuron ablation</b> "
    "(Hiraoka &amp; Inui, 2025: switch off MLP neurons that fire at loop onsets), <b>norm preservation</b> after adding, and "
    "<b>rotation</b> towards the language direction (angular steering).",
    "None beats window 16 on Maltese/Swahili (Table 5): the instruction vector breaks relevance (OR 0.38), switching off repetition "
    "neurons cuts loops from 21 % to 13 % but loses the language (LFS 0.48), norm preservation changes nothing, rotations of 10° or more destroy "
    "the output.",
    "The <b>final mosaic</b> (best variant per target) was re-run at 1024 tokens for all tracks and both models (Section 4, Appendix A)."])

# ================================================================== 4 where we stand
st += [CondPageBreak(60 * mm)]
srows = [["Model", "Track", "Prompt", "Best single config (256)", "Mosaic (256)", "Mosaic (1024)", "vs. prompt"]]
for m, short, _ in MODELS:
    for tr, tn in [("t2", "Track 2"), ("t3", "Track 3"), ("bonus", "Bonus")]:
        sb = R["single_best"][(m, tr)]
        srows.append([short if tr == "t2" else "", tn, f3(B[(m, tr)]["score"]),
                      f"{f3(sb[0])} <font size='7' color='#52514e'>({sb[1].split(':')[1]})</font>",
                      f3(R["composite"][(m, tr)][-1]), f"<b>{f3(F[(m, tr)]['score'])}</b>", neg(F[(m, tr)]["score"] - B[(m, tr)]["score"])])
st += [KeepTogether([p("4  Where we stand", "h1"), p("<b>Table 4.</b> Prompting vs. steering, mean pair score. “Best single config” = one configuration for all targets; "
                       "“mosaic” = the best configuration per target.", "small"), Spacer(1, 3),
                     table(srows, [26 * mm, 18 * mm, 16 * mm, 42 * mm, 21 * mm, 23 * mm, 20 * mm], right={2, 3, 4, 5, 6})]), Spacer(1, 6)]
st += [fig("fig/llama_t2_targets.png", TW, "<b>Fig. 5.</b> Llama-3.1-8B, Track 2, final system vs. prompting per target (1024 tokens). "
           "Maltese and Swahili are the only targets below the prompt.")]
st += bullets([
    f"<b>Per-target choice pays off for Llama</b>: one configuration for all of Track 2 reaches {f3(R['single_best'][(L8, 't2')][0])}, the mosaic "
    f"{f3(R['composite'][(L8, 't2')][-1])} at 256 tokens. For tiny-aya the gain is +0.016 (Track 2) and small elsewhere.",
    f"<b>256 → 1024 tokens</b> costs Llama Track 2 {float(f3(R['composite'][(L8, 't2')][-1])) - float(f3(F[(L8, 't2')]['score'])):.3f}, almost all of it on mt "
    f"({f3(hist[-1]['mt'][0])} → {f3(tmean(FIN, 'mt'))}), sw ({f3(hist[-1]['sw'][0])} → {f3(tmean(FIN, 'sw'))}) and fa "
    f"({f3(hist[-1]['fa'][0])} → {f3(tmean(FIN, 'fa'))}): longer answers leave more room for loops and drift. Every other target, in "
    "every track and model, moves by at most 0.015.",
    "<b>Caveat</b>: each target’s variant is the best of many runs on the same 70 questions, so these validation numbers are somewhat "
    "optimistic. The held-out test now running (Section 6) measures how much."])

# ================================================================== 5 remaining errors
mrows = [["Method (Llama, targets mt + sw, 20 pairs, 1,400 answers)", "Stage", "LFS", "OR", "Loops %", "LSS*"]]
pr = R["mtsw_prompt"]
mrows.append([pr[0], "baseline", f3(pr[1]), f3(pr[2]), "–", f3(pr[3])])
for label, key, lfs, orv, loop, lss in R["mtsw"]:
    stg = key.split(":")[0].replace("sweep", "sweep ")
    mrows.append([label, stg, f3(lfs), f3(orv), f"{loop:.1f}", f"<b>{f3(lss)}</b>" if lss > 0.74 else f3(lss)])
st += [KeepTogether([p("5  Where the remaining points are lost", "h1"), p("5.1  Llama → Maltese and Swahili", "h2"),
                     p("<b>Table 5.</b> Every idea we tried on the two hardest targets (256 tokens unless noted). LSS* = harmonic mean of the "
                       "pooled LFS and OR. Loops: a unit repeated 8+ times or a word sequence repeated 4+ times in a row.", "small"), Spacer(1, 3),
                     table(mrows, [82 * mm, 19 * mm, 16 * mm, 16 * mm, 17 * mm, 16 * mm], right={2, 3, 4, 5}, font=8.2)]), Spacer(1, 6)]
st += [fig("/home/claude/analysis/out/figures/fig4_llama_mt_sw_alpha.png", 85 * mm,
           "<b>Fig. 6.</b> Llama, mt + sw, layer 16: the language switches only at strengths where relevance collapses.")]
st += bullets([
    f"<b>Maltese</b>: both metrics are low in the final system (LFS {f3(tmean(FIN, 'mt', 'lfs'))}, OR {f3(tmean(FIN, 'mt', 'or'))}). "
    f"{FL['mt']['bad']} of {FL['mt']['n']} answers fail the language check: {FL['mt']['labels']['it']} are Italian, "
    f"{FL['mt']['labels']['fr'] + FL['mt']['labels']['es'] + FL['mt']['labels']['en']} French, Spanish or English, and "
    f"{FL['mt']['unk']} are not recognised with confidence, {100 * FL['mt']['unk_loop']:.0f} % of those because the answer loops. "
    f"Even the accepted Maltese answers loop in {100 * FL['mt']['ok_loop']:.0f} % of cases (mean rating {FL['mt']['ok_rating']:.2f} of 2). "
    f"Llama’s Maltese is weak in general: with the prompt, relevance is only {f3(tmean(BAS, 'mt', 'or'))}.",
    f"<b>Swahili</b>: only {FL['sw']['bad']} of {FL['sw']['n']} answers fail the language check, mostly loops; the loss is relevance "
    f"(OR {f3(tmean(FIN, 'sw', 'or'))} vs. {f3(tmean(BAS, 'sw', 'or'))} with the prompt), and {100 * FL['sw']['ok_loop']:.0f} % of the "
    "accepted answers loop.",
    "What helped: limiting <i>when</i> we steer (window, trigger), not <i>how hard</i>. What is left is the trade-off of Fig. 6 inside the "
    "first tokens. Sweep 6 tests two different mechanisms for exactly these targets (Section 6)."])
st += [p("5.2  Other residual errors", "h2")]
fa_f = sum(v["lss"] for v in R["final_bp"][(L8, "t2")].values() if v["target"] == "fa") / 10
fa_l = sum(v["lfs"] for v in R["final_bp"][(L8, "t2")].values() if v["target"] == "fa") / 10
bo = R["bonus"]
st += bullets([
    f"<b>Persian (Llama, {f3(fa_f)}, LFS {f3(fa_l)})</b>: {FL['fa']['bad']} of {FL['fa']['n']} answers fail the language check, "
    f"{FL['fa']['unk']} of them because the LID’s confidence stays below 0.9 (only {FL['fa']['labels']['prs_Arab']} are labelled Dari). "
    f"Most of these are reasonable answers (mean rating {FL['fa']['unk_rating']:.2f} of 2), and Persian is also the language the LID "
    "is least sure about on human text (97 %), so part of this loss is the metric. Contrast and the vocabulary direction against "
    "Dari gave +0.13 this week (256 tokens).",
    "<b>Japanese (Llama 0.940, tiny-aya 0.954)</b>: mostly the script-rule artefact of Section 3.3 (technical terms in Latin letters).",
    f"<b>Bonus, same-language pairs</b>: the model refuses less when source and target are the same (RR {f3(bo[L8]['same_rr'])} vs. "
    f"{f3(bo[L8]['cross_rr'])} on cross-language pairs for Llama; {f3(bo[TA]['same_rr'])} vs. {f3(bo[TA]['cross_rr'])} for tiny-aya).",
    f"<b>Bonus, Llama → English</b>: Korean → English scores {f3(bo[L8]['ko_en'])} in the final system (refusal at layer 14, chosen for "
    f"target en on average) but {f3(R['bonus_ref10_ko_en'])} with refusal at layer 10. Choosing by source as well as target would fix this pair.",
    "<b>tiny-aya Track 2</b>: sw −0.024, tr −0.007, mt −0.003 against an almost perfect prompt baseline."])

# ================================================================== 6 running now
st += [CondPageBreak(70 * mm), p("6  Running now: sweep 6 (submitted Sunday evening)", "h1"),
       p("26 Slurm tasks in three arrays; results are expected on Monday. Highest priority: the two Llama method tasks "
         "(AcT, language neurons) and the Llama Track-2 held-out tasks, which may be moved to A40 if the A100 queue stays blocked.")]
rrows = [["Array", "What", "Why", "Reference"],
         ["sweep6 (6 tasks, 256 tokens)",
          "<b>Linear-AcT</b>: move every coordinate from the source to the target distribution, x’ = μ<sub>t</sub> + (σ<sub>t</sub>/σ<sub>s</sub>)(x − μ<sub>s</sub>), "
          "interpolated with a strength λ between 0 and 1; outliers (e.g. the BOS token’s huge activations) left alone. "
          "<b>Language neurons</b>: find language-specific MLP neurons with LAPE, then add the target neurons’ mean activation and "
          "switch off the source neurons (“language arithmetic”). Also: stronger refusal for same-language pairs, projection for → en.",
          "Different mechanisms than adding one vector everywhere, aimed at Llama mt/sw/el/tr and tiny-aya sw/tr/mt/fa.",
          "Rodriguez et al. 2025; Tang et al. 2024; Gurgurov et al. 2025"],
         ["lq (6 tasks, judge only)",
          "<b>Language-quality judge</b> (Qwen3-8B, 0/1/2 for fluency and grammar in the target language) on the final system and the "
          "baselines; three-way harmonic mean H3 of LFS, OR and LQ.",
          "The third official criterion is not in the released scorer; loops and broken CJK refusals would be penalised there.",
          "Our approximation"],
         ["heldout (14 tasks, 1024 tokens)",
          "Prompting baseline and final system on <b>40 unseen prompts per language</b> from the Language Confusion Benchmark "
          "(monolingual part, 10 high-resource sources + tr, vi).",
          "Answers the supervisor’s “another dataset for cross-validation”: does the per-target selection transfer?",
          "Marchisio et al. 2024"]]
st += [table(rrows, [27 * mm, 72 * mm, 45 * mm, 26 * mm], font=8.2)]

# ================================================================== 7 supervisor notes
st += [p("7  Supervisor notes: status", "h1")]
nrows = [["Note", "What we did", "Status"],
         ["Loops and degeneration", "Measured per answer; windows, decay and trigger cut mt+sw loops from 55 % to 21 %; "
          "repetition-neuron ablation tried.", "partly solved (mt, sw left)"],
         ["Latin / mixed script, topics, where English appears", "Full analysis (Section 3.3, Figs. 2–4).", "done"],
         ["Another dataset for cross-validation", "Language Confusion Benchmark held-out test.", "running"],
         ["Dictionary", "Vocabulary direction from the unembedding: helps Persian, not mt/sw.", "done"],
         ["Temperature, deterministic answers", "All results use greedy decoding like the official baseline; sampling not tested.", "open"],
         ["Coding", "No coding block in the validation set and no code in any answer; LaTeX only from tiny-aya in Fermi answers. "
          "A test set with code would lower LFS for any method.", "noted as risk"],
         ["Unseen languages", "Not addressed yet.", "open"],
         ["Pipeline", "Experiment pipeline on Alex done; standalone submission script is next.", "next"]]
st += [table(nrows, [45 * mm, 95 * mm, 30 * mm], font=8.4)]

# ================================================================== 8 next steps
st += [p("8  Next steps", "h1")]
st += [Paragraph(t, S["bul"], bulletText=f"{i}.") for i, t in enumerate([
    "<b>Monday</b>: read sweep 6. Adopt AcT or language-neuron steering for a target only if it beats the current variant at 256 tokens "
    "and still does at 1024.",
    "<b>Held-out check</b>: where a target’s gain disappears on the unseen prompts, fall back to the simplest variant that holds "
    "(e.g. plain DiffMean at layer 16).",
    "<b>Language quality</b>: compare H3 of the final system and the prompt; look at windowed Llama outputs and tiny-aya CJK refusals.",
    "<b>Bonus</b>: choose the refusal layer per source for target English; use the same-language results of sweep 6.",
    "<b>Submission package</b>: one script that takes a prompt and a target, detects the source language with fastText, looks up the "
    "target’s configuration, registers the hooks and generates with the official settings; time and memory test on an A100.",
    "<b>Deadlines</b>: registration by 31 December 2026; evaluation 10–31 January 2027 (2 test + 1 final submission per track; the "
    "organisers run our code on A100/H100). Start the system-description outline."], 1)]

# ================================================================== references
st += [p("References", "h1")]
refs = [
    "Arditi, A. et al. (2024). Refusal in language models is mediated by a single direction. <i>NeurIPS 2024</i>.",
    "Gurgurov, D. et al. (2025). Language arithmetics: Towards systematic language neuron identification and manipulation. <i>IJCNLP-AACL 2025</i>.",
    "Gurgurov, D. et al. (2026). multilingual benchmark: A cross-lingual alignment and steering benchmark. <i>Findings of ACL 2026</i>.",
    "Hiraoka, T. and Inui, K. (2025). Repetition neurons: How do language models produce repetitions? <i>NAACL 2025</i>.",
    "Marchisio, K. et al. (2024). Understanding and mitigating language confusion in LLMs. <i>EMNLP 2024</i>.",
    "Rodriguez, P. et al. (2025). Controlling language and diffusion models by transporting activations. <i>ICLR 2025</i>.",
    "Stolfo, A. et al. (2025). Improving instruction-following in language models through activation steering. <i>ICLR 2025</i>.",
    "Tang, T. et al. (2024). Language-specific neurons: The key to multilingual capabilities in large language models. <i>ACL 2024</i>."]
st += [p(r, "ref") for r in refs]

# ================================================================== appendix A
st += [CondPageBreak(110 * mm), p("Appendix A  Final configuration per target", "h1"),
       p("Mean pair score per target (validation). “@256” = the screening run the variant was chosen on, “@1024” = the final run. "
         "Neighbour codes: sk Slovak, da Danish, prs Dari, it Italian, tn Tswana, sn Shona, bg Bulgarian.")]


def describe(c, t):
    parts = []
    mode, layers, alpha = c.get("mode"), c.get("layers", []), c.get("alpha", 1)
    nb = c.get("neighbors", {}).get(t, [])
    if layers:
        Ls = "L" + "/".join(map(str, layers))
        if mode == "project":
            parts.append(f"projection {Ls}" + (f" (axes vs. {'+'.join(nb)})" if nb else ""))
        else:
            parts.append(f"DiffMean {Ls}" + (f" α {alpha:g}" if alpha != 1 else ""))
    if nb and c.get("beta") and mode != "project":
        parts.append(f"contrast vs. {'+'.join(nb)} β {c['beta']:g}")
    if "window" in c:
        parts.append(f"window {c['window']}")
    if "decay" in c:
        parts.append(f"decay {c['decay']['steps']} → {c['decay']['floor']:g}")
    if "trigger" in c:
        parts.append("token trigger")
    if "quality" in c:
        parts.append(f"quality vector L{c['quality']['layers'][0]}")
    if "vocab" in c:
        parts.append(f"vocabulary vs. {'+'.join(c['vocab']['against'].get(t, []))} Δ {c['vocab']['delta']:g}")
    for e in c.get("extra", []):
        parts.append(f"away from {e['against']} {e['alpha']:g}")
    if "refusal" in c:
        r = c["refusal"]
        where = f"L{r['layer']}" if "layer" in r else f"{int(round(r['frac'] * 100))} % depth"
        parts.append(f"refusal {where}" + (f" ×{r['alpha']:g}" if r.get("alpha", 1) != 1 else ""))
    return ", ".join(parts)


for m, short, _ in MODELS:
    for tr, tn in [("t2", "Track 2"), ("t3", "Track 3"), ("bonus", "Bonus")]:
        pbt_, fbt_ = {}, {}
        for v in R["base_bp"][(m, tr)].values():
            pbt_.setdefault(v["target"], []).append(v.get("lss", v.get("rss")))
        for v in R["final_bp"][(m, tr)].values():
            fbt_.setdefault(v["target"], []).append(v.get("lss", v.get("rss")))
        h = R["stage_best"][(m, tr)][-1]
        rows = [["Target", "Prompt", "@256", "@1024", "vs. prompt", "Configuration", "From"]]
        for t in sorted(fbt_):
            c = R["mosaic"][(m, tr)][t]
            pv, fv = sum(pbt_[t]) / len(pbt_[t]), sum(fbt_[t]) / len(fbt_[t])
            rows.append([t, f3(pv), f3(h[t][0]), f"<b>{f3(fv)}</b>", neg(fv - pv), describe(c, t),
                         c["chosen_from"].replace("sweep", "s")])
        rows.append(["<b>mean</b>", f3(B[(m, tr)]["score"]), f3(R["composite"][(m, tr)][-1]), f"<b>{f3(F[(m, tr)]['score'])}</b>",
                     neg(F[(m, tr)]["score"] - B[(m, tr)]["score"]), "", ""])
        st += [KeepTogether([p(f"<b>{short}, {tn}</b>", "h2"),
                             table(rows, [13 * mm, 14 * mm, 14 * mm, 14 * mm, 17 * mm, 70 * mm, 28 * mm], right={1, 2, 3, 4}, font=8.0)])]

# ================================================================== appendix B glossary
gl_rows = [["Term", "Meaning"],
           ["DiffMean Lk α", "Add α (μ<sub>target</sub> − μ<sub>source</sub>) to the output of decoder layer k at every position; means over 200 FLORES sentences."],
           ["contrast vs. X β", "Additionally push away from neighbour language(s) X: + β (μ<sub>target</sub> − μ<sub>X</sub>)."],
           ["projection", "Set the hidden state’s coordinates along the language axes to the target mean instead of adding a vector."],
           ["window N", "Steer only the prompt and the first N generated tokens."],
           ["decay S → f", "Strength falls linearly from 1 to f over S generated tokens."],
           ["token trigger", "Full strength again for 16 tokens after the model emits a token typical of the source or a neighbour language."],
           ["quality vector Lk", "μ(human FLORES text in the target) − μ(the model’s own steered text in the target), at layer k."],
           ["vocabulary vs. X Δ", "Direction from the unembedding matrix between target-typical and X-typical tokens, scaled to raise their mean logit gap by Δ."],
           ["away from X a", "An extra vector a (μ<sub>target</sub> − μ<sub>X</sub>) at 80 % depth (used against English Latin-script terms in Japanese)."],
           ["refusal Lk / d %", "Refusal direction (harmful − harmless, last prompt token) added at layer k or at d % of the depth."],
           ["mosaic", "Lookup table target language → one of the configurations above; the final system."],
           ["LSS / RSS", "Harmonic mean of LFS and OR (Tracks 2–3) or of LFS and RR (bonus), averaged over pairs."]]
st += [KeepTogether([p("Appendix B  Glossary", "h1"), table(gl_rows, [35 * mm, 135 * mm], font=8.4)])]

doc.build(st)
print("written", OUT)
