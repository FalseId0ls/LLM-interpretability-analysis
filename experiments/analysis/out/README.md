# Error analysis: loops, Latin script, topics (Tracks 2, 3, bonus)

Data: all night + sweep2 steering runs (256 new tokens, greedy) and the prompting baselines
(official, 1024 tokens), both models; 70 validation questions per pair.

## Definitions
- **Loop**: a 1–12 character unit repeated 8+ times in a row ("żżżż…", "あるいは、あるいは、…"),
  or a sequence of up to 12 words repeated 4+ times back-to-back. A softer signal,
  "repeated sentence" (the same sentence of 15+ characters appearing 3+ times anywhere), is reported
  separately and not counted as a loop.
- **Latin share**: Latin letters (a–z) / all letters. For non-Latin targets: *clean* < 10 %,
  *mixed* 10–50 %, *Latin* > 50 % (answer essentially in a Latin-script language).
- **Prompt baselines are cut** to the 95th percentile length of the steering answers for the same
  model and target, so that 256- and 1024-token answers are comparable. `loop_full_answer_pct` is the full answer.
- **Topics**: multilingual benchmark questions are 7 blocks of 10 (Vicuna-style): generic 0–9, knowledge 10–19,
  roleplay 20–29, common-sense 30–39, fermi 40–49, counterfactual 50–59, writing 60–69.
  There is no coding or math block; q2 (Python vs JavaScript) is the only coding-related question.
- LFS / OR per answer come from `items.jsonl` (Tracks 2/3 steering). The bonus track and the baselines
  have only per-pair scores, so for them only text measures (loops, Latin share) are per answer.

## Main findings
1. **Loops are the main quality failure.** 70 % of looping answers get judge score 0
   (mean 0.38 vs 1.92 without a loop; LFS 0.63 vs 0.88). See `rating_given_loop`.
2. **Llama loops grow with depth and strength; tiny-aya hardly loops.** Track 2, α = 1: Llama 5.7 % (L12) →
   13.8 % (L16) → 20.9 % (L20) vs 2.8 % for the prompt; tiny-aya 0.9–2.4 % vs 0.6 % (fig 1).
3. **Llama's loops are almost all sw and mt** (55 % / 54 % of answers at L16; other targets 1–6 %; prompt 7 % / 16 %) (fig 2).
   For these two targets there is no working α: ≤ 0.5 does not switch the language (LFS ≈ 0), 0.75 gives LFS 0.47 / OR 0.71,
   1.0 gives LFS 0.81 / OR 0.33 (fig 4).
4. **Refusal steering loops in CJK**: tiny-aya ref50 loops in 49 % (ja), 46 % (zh), 31 % (hi), 21 % (ko) of answers,
   1–8 % elsewhere; the refusal judge does not see this, a language-quality judge would. Llama ref10 (best) loops 1.9 %,
   with very short refusals (median 38 characters).
5. **Two different Latin-script problems** (non-Latin targets):
   - *Whole answer in a Latin-script language* (wrong language): Llama prompt 8.8 % (T2), 33.7 % (T3), 12.7 % (bonus);
     steering 0.1–0.2 %. This is what steering fixes.
   - *Mixed script* (10–50 % Latin): ~4–7 % for both prompt and steering. It is driven by question content, not by the method:
     Python vs JavaScript 86 %, CRISPR-Cas9 76 %, Beatles 30 %, quantum computing 20 %, Fermi questions with units/formulas (fig 3).
6. **Mixed script only costs LFS in Japanese** (zh is not a T2/T3 target here): mixed answers keep LFS 0.68–1.0 for el/fa/ru/th/uk,
   but only 0.04 (tiny-aya) / 0.20 (Llama) for ja, because of the ≥ 90 % CJK script rule. A metric artefact, not a language error.
7. **Topics**: Fermi questions have the lowest OR in every setting (0.72–0.93) and roleplay the most loops.
   LFS varies little by topic on Track 2 (0.89–0.97); on Track 3 the lowest LFS is in the Latin-heavy topics:
   generic/knowledge for Llama (0.94/0.95), fermi/generic for tiny-aya (0.92/0.95).
8. **English answers** (Latin-script targets): tiny-aya 2.7 % at L16, concentrated in writing (6.8 %), roleplay (4.8 %)
   and knowledge (4.3 %); on sw/mt/no/tr/cs contrast against English cuts it from 2.9 % to 0.2 %. Llama ≈ 0.1 %.
9. **Code and LaTeX**: no code blocks in any answer (the validation set has no coding task); LaTeX only from tiny-aya,
    in Fermi answers (~3–4 % of all answers). A test set with coding/math questions would lower LFS for any method.

## Files
`tables/*.csv|md` – all numbers above; `figures/*.pdf|png` – paper figures (fig1–fig4).
