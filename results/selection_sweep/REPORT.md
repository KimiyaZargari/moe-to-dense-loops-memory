# Expert-selection sweep on Granite 3.1 1B-A400M: Phase 1 (pre-distillation) + Phase 2 plan

Written for: you, for the presentation. Phase 2 (distillation) has NOT been run; it waits for your go-ahead (timing below).

## What was run
Seven scoring methods of Kim et al. (arXiv 2605.28207) at K = k = 8 (pure pruning, uniform 1/k), plus two random controls
(seeds 0, 1), implemented as in the paper and the authors' released code (`experiments/selection_sweep/`, assumptions and every
deviation in `ASSUMPTIONS.md`). E = 32, top-k = 8, 24 layers, expert width 512 (d_ff 4096) verified from the config.
**One** calibration pass (WikiText-103, first 512 paragraphs > 100 chars as in the released code, each truncated at 2048,
no padding) cached everything. Granite's tokenizer gives **101,339 tokens** (paper: 85,352), +18.7%, so the 85K variant
(443 sequences, 85,524 tokens) was run too. Both are in `phase1.csv`; the two calibrations select 95-99% the same experts per
method (`calibration_sensitivity_full_vs_cap85k.json`), and conclusions below are the same for both.

## Differences from the repo's scoring (the three you named) and their effect
New paper-faithful code: DO ridge lambda = mean(diag K)/K (repo: absolute 1e-3, 125x smaller in the same units), ACP norm over
ALL tokens (repo: routed tokens only), CP from the softmax over all 32 experts (repo: Granite's top-k-renormalised weights).
The paper and the released code agree on all three; the places where they disagree are in `ASSUMPTIONS.md`
(Gram subsampling, padding, PPL protocol; I followed the paper). Per-layer Jaccard, repo version vs paper-faithful (full calib):

| method | mean | min layer | max layer | identical layers (of 24) |
|---|---|---|---|---|
| CP | 0.72 | 0.45 | 1.00 | 3 |
| ACP | 0.53 | 0.23 | 0.78 | 0 |
| DO-CP | 0.87 | 0.78 | 1.00 | 10 |
| DO-ACP | 0.71 | 0.33 | 1.00 | 4 |

**Your existing distilled DO-ACP student (`models/distill_1B`) is not the paper-faithful DO-ACP.** It used the repo variant
(ridge 1e-3, routed-only RMS, renormalised CP) and a FineWeb-Edu 1M-token calibration; its selection shares on average 5.7 of
8 experts per layer with the paper-faithful DO-ACP (Jaccard 0.57, worst layer 4 of 8), 6.1 of 8 with `repo-DO-ACP` on WikiText.

## Checks
- (a) Regression: `repo-DO-ACP` from the existing stats file (`models/granite_calib_stats.pt`) reproduces `models/distill_1B/selection.json`
  exactly (ordered, 24/24 layers), the output of the unmodified `compress/moe_to_dense.py`, the dense weights bit for bit, and its PPL
  to the last digit (4217.91). `regression_check.json`. (No pre-distillation checkpoint was on disk; it was rebuilt with the CLI in a scratch dir.)
- (b) 9 CPU tests on a tiny random GraniteMoe (all pass; `tests/test_selection_sweep.py`): every cached statistic vs an independent
  per-token brute force; softmax over experts sums to 1 per token and Granite's weights are p renormalised over the top-k set;
  PS = SF x CP, PP >= PS; ACP = CP x sqrt(G_ee); the repo collector's cp/rms/freq/gram are reproduced by the same pass; the
  Schur-complement greedy = brute-force log-det greedy with the paper's lambda, and = `d_optimal_select(reg=1/K)`; DO picks one of
  four duplicate experts plus orthogonal ones while independent top-K takes all four duplicates.

## Phase 1 results: WikiText-2 PPL before any distillation
Teacher MoE **7.06**. Existing distilled student (distill_1B) 11.31. Non-overlapping 2048-token windows, 174 windows, 355,718 predicted tokens;
bf16. Calibration "full" (101K tokens) | "85K":

| method | PPL full | PPL 85K | share of teacher routing slots on kept experts |
|---|---|---|---|
| SF | 3,406 | 3,233 | 0.43 |
| PP | 3,649 | 3,754 | 0.42 |
| PS | 3,542 | 3,403 | 0.42 |
| CP | **6,509** | 6,688 | 0.28 |
| ACP | **1,539** | 1,470 | 0.30 |
| DO-CP | 2,566 | 2,538 | 0.29 |
| DO-ACP | 2,967 | 2,809 | 0.29 |
| random seed 0 | 4,863 | 4,863 | 0.24 |
| random seed 1 | 4,059 | 4,059 | 0.26 |
| *side comparison, repo versions* | | | |
| repo-CP | 8,868 | 9,103 | 0.30 |
| repo-ACP | 2,560 | 2,565 | 0.23 |
| repo-DO-CP | 2,588 | 2,735 | 0.30 |
| repo-DO-ACP | 3,080 | 3,273 | 0.24 |

Reading it (pre-distillation PPL is in the thousands, noisy, and the paper itself says the post-distillation spread collapses;
it says nothing yet about which selection ends best):
- The two random seeds differ by about 800 PPL (20%), the only noise estimate here. Only CP (6,509; worse than both random seeds)
  and ACP (1,539; below both) are clearly outside it. SF, PP, PS, DO-CP and DO-ACP lie between 2.6k and 3.6k, below both random seeds
  but without a gap that two random draws could not produce. Rankings among them are not conclusions.
- Unlike the paper (Qwen3-30B-A3B: DO-CP 3,837 < DO-ACP 5,134 < ACP 6,334 < CP 4,280-6,033 range), **ACP is best here and DO does not improve on it**
  (DO-ACP 2,967 vs ACP 1,539). Whether DO-ACP wins is a question for Phase 2, not for these numbers.
- The frequency methods (SF, PP, PS) overlap each other strongly (Jaccard 0.73-0.82), as in the paper, but less than there (0.97).
  DO-ACP overlaps them little (0.21-0.25, paper: <= 0.08 overlap fraction).
- Paper-faithful CP and repo-CP select similar sets (Jaccard 0.72) and are the two worst; renormalising does not rescue CP here.

Files: `phase1.csv`, `ppl_bars_*.png`, `jaccard_{full,cap85k}.{csv,png}`, `overlap_fraction_*.csv` (|A and B|/K, the paper's Fig. 2 measure),
`selections/{full,cap85k}/<method>.json`, `phase1.log`.

## Phase 2 plan and timing (waiting for your confirmation)
Nine runs: SF, PP, PS, CP, ACP, DO-CP, DO-ACP (paper-faithful, "full" calibration) + random seeds 0, 1. The `repo-*` versions are not distilled.
`compress/distill.py` unchanged, paper recipe through its flags: `--kl-weight 1 --ce-weight 0 --hidden-weight 0` (forward KL only; its default
is 0.9 KL + 0.1 CE + hidden MSE, which is what the existing student used), AdamW betas (0.9, 0.95) (hard-coded there), weight decay 0.01,
peak LR 1e-4 cosine to 1e-5 (`--min-lr-frac 0.1`), seq length 4096, T = 1, FineWeb-Edu, identical pre-tokenised data and `--seed 0` for all runs, `--resume`.

**Measured** (50 steps, DO-ACP student, this GPU, nothing else running): **~10,230 tokens/s**. Seq 4096 with micro-batch 1 runs out of
memory on the 16 GB card without `--grad-checkpoint`, so the timing includes it. 100M tokens = 9,775 s = **2.7 h per run, 24.5 h for the nine**.
Evaluation per run (held-out FineWeb-Edu loss/KL, WikiText-2, Winogrande 5-shot, HellaSwag 10-shot, ARC-E 25-shot, ARC-C 25-shot, MMLU 5-shot): not
measured yet, my estimate 0.5-1 h per run, i.e. **roughly 30-35 h wall clock in total**, plus about 1 h once to build the shared 100M-token file.
Proposed batch: 16 sequences x 4096 = 65,536 tokens/step (micro-batch 1, accumulation 16), 1,526 steps, warmup 20 steps as in the paper
(the paper has 200 steps at batch 384; this keeps the cosine shape but with 7.6x more, smaller steps). Weights are deleted after evaluation.

Caveats to carry into any conclusion: 100M tokens, not the paper's 0.3B; one seed per method (only the random controls have two); the
distillation here is on a 428M student from a 1.3B MoE, not Qwen3-30B-A3B; the 50-step timing run's loss (5.8 -> 1.8 in 3.3M tokens) is not a result.

## Not verified
- The paper's pre-distillation PPL protocol (per-paragraph) differs from the one asked for here; no number is comparable to its Tables 14-15.
- Paper Tables 14-15 give different K = 8 PPL for SF/PP/PS/CP under different grouping methods; unexplained, not investigated.
- Whether the paper's CP/PP use probabilities before or after any router bias or normalisation in Qwen3 (norm_topk_prob): I followed
  the text and the released collector (softmax over all experts, no renormalisation).
- Evaluation time per run in Phase 2; lm_eval task availability offline.
