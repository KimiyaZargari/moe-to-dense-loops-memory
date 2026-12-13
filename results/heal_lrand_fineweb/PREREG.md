# L-rand on general text (FineWeb-Edu healing of math_distill_100M): pre-registration

DRAFT, 2026-12-13. Nothing of this study has been trained or evaluated. `run_all.sh` commits and pushes this file
before the first training run. Runner: `run_all.sh`. Tables and verdicts: `scripts/collect_heal_lrand.py`.

## Question
Starting from math_distill_100M and distilling for 100M more tokens of general text (FineWeb-Edu), does the core loop
with sampled T (L-rand) **end better** than the same training without a loop (C1) on the six screened tasks?

"Healing" is the name of the step only: math_distill_100M is not a freshly converted model.

## What had been seen
- **`results/heal_loop_eval`** (finemath training; C1', L, L4 on these six tasks): the one primary "helps" was L4 on
  boolean_expressions (+14.0 pp); L and L4 were not better on babi_qa1 / babi_qa2.
- **`results/depth_transfer_eval`** (depth arms on these six tasks): no primary "helps". L-rand minus C1, balanced
  accuracy: babi_qa1 +6.16 pp (margin was 17.2), babi_qa2 -3.10, boolean_expressions -1.96, arc_challenge -0.21,
  piqa +0.41, babi_qa3 -5.81. Those models trained on chains and ProofWriter, not on FineWeb-Edu.
- **`results/selection_heal`** (healed dense models, **the same training file**, these six tasks, no loop). Its
  numbers give an idea of what healing on this data alone does to these tasks. Different start and loss settings.
- The screening of teacher and math_distill_100M, and `results/depth_loops` (chains, ProofWriter, KL).
- **No model of this study, and no L-rand model trained on FineWeb-Edu, has ever existed.**

## Arms
Both from `models/math_distill_100M`, two seeds each, four runs.

| name | loop | T in training | T at evaluation |
|---|---|---|---|
| heal_fw_C1_s0, heal_fw_C1_s1 | none | 1 | 1 |
| heal_fw_Lrand_s0, heal_fw_Lrand_s1 | layers 8-15 repeated, no new parameters, kv_mode fresh | 2, 3 or 4, drawn per optimizer step from (seed, step) | 3 |

## Training
`scripts/train_loop.py` with the settings of the core-loop arms (`scripts/run_core_loop.sh`), changing only the data
file: 99,975,168 tokens (3051 steps of 32,768), KL 0.9 + CE 0.1, **no hidden loss**, temperature 1, AdamW lr 3e-5
(min 0.1x, warm-up 100 steps), weight decay 0, clip 1.0, micro-batch 1 x accum 32, seq 1024, bf16 autocast, bf16
weights saved, snapshots every 20M tokens (kept, not evaluated). L-rand adds
`--mechanism core_loop --T 3 --T-sample 2,3,4 --core-start 8 --core-end 15`.

These are **not** the selection_heal settings (hidden weight 0.5, micro-batch 2 x 16), so the numbers of the two
studies are not comparable.

## Data
`results/selection_heal/data/train_fineweb_100M.pt` (FineWeb-Edu sample-10BT docs 1,100,000-1,181,837, GSM8K-test
13-gram filtered; sha256 in `results/selection_heal/data_meta.json`). The same file for every run.

- Seed 0: file order. Seed 1: `--seed 1` on the same file, which `train_loop.py` reads in the permutation
  `randperm(seed 1)`: the order of `train_fineweb_100M_perm1.pt`. (Passing the perm1 file with `--seed 1` would permute
  twice.) `--seed 1` also changes L-rand's T schedule. C1 has no new parameters and no dropout: its seed is the data
  order only.

## Tasks and protocol
Final models only. `scripts/run_lm_extra_task.py` (bf16, seed 0, full sets, no `--limit`), L-rand evaluated as looped
at T = 3. teacher and math_distill_100M: the screening runs, not rerun.

| task | role | items | shots | score | gold answers K | floor = 1/K (%) |
|---|---|---|---|---|---|---|
| babi_qa1 | primary | 1000 | 5 | exact match | 6 | 16.7 |
| babi_qa2 | primary | 1000 | 5 | exact match | 6 | 16.7 |
| leaderboard_bbh_boolean_expressions | primary | 250 | 3 | acc_norm | 2 | 50.0 |
| arc_challenge | secondary | 1172 | 5 | acc_norm | 4 | 25.0 |
| piqa | secondary | 1838 | 5 | acc_norm | 2 | 50.0 |
| babi_qa3 | secondary | 1000 | 5 | exact match | 6 | 16.7 |

## Primary measure and rule
As in `depth_transfer_eval`, with the arms of this study.

**B** = balanced accuracy: the mean, over the gold answers (multiple choice: gold choice position), of the accuracy on
the items with that gold answer. Plain accuracy is reported next to it and decides nothing.

gain = mean(B of the two L-rand seeds) - mean(B of the two C1 seeds)

On a primary task L-rand **helps** only if all of the following hold:
1. gain > 2 x |B(C1 s1) - B(C1 s0)|;
2. the paired bootstrap 95% CI of the gain lies above 0, **and** its p-value is <= 0.05 after Holm correction over the
   three primary tasks;
3. both L-rand seeds are strictly above both C1 seeds;
4. B of the arm (seed-averaged correctness) - 2 SE is above 1/K, with SE = sqrt(sum_k p_k (1 - p_k) / n_k) / K.

Otherwise: **no effect established**. With any of the four runs missing on a primary task there is no verdict.

Bootstrap: 10,000 resamples, items resampled within each gold answer; per item, the mean correctness of the two L-rand
seeds minus that of the two C1 seeds; percentile interval; numpy `default_rng(20261212)`. p = 2 x (1 + resamples on
the far side of 0) / 10,001, at most 1.

Secondary tasks: criteria 1, 3, 4 and the uncorrected CI. They cannot change a primary verdict. There is no overall
verdict across tasks. Teacher gap recovered is reported as in depth_transfer_eval.

## Held-out KL (descriptive, no verdict)
KL to teacher on the held-out finemath and FineWeb-Edu sets (`scripts/eval_kl.py`, final models): every model,
math_distill_100M as reference (`results/core_loop/stage1`, T = 1), L-rand minus C1 of the seed means with a paired
bootstrap 95% CI over sequences, and the C1 seed difference.

## Failures
A training run that aborts (`ABORTED.json`: loss or residual-norm rule of `train_loop.py`) is not evaluated and not
retrained; the study then has no verdict. A run that crashes is resumed from its `train_state.pt`. A failed evaluation
is rerun; finished parts are not.

## Reading limits
- Two seeds per arm. The margin of criterion 1 rests on two C1 seeds: it can be small by chance, or very large (17 pp
  on babi_qa1 for the depth C1 seeds), in which case only a large effect can pass.
- No FLOP-matched dense control (C4): T = 3 costs about 1.6x per token, in training and at evaluation.
- boolean_expressions has only 250 items.
- Not measured here: arithmetic A, chain V, asdiv_spaced (the project's main and secondary metrics). No statement
  about them follows from this study.
- No correction across this study, heal_loop_eval and depth_transfer_eval, which share tasks.

## Analysis code
`scripts/collect_heal_lrand.py` (calls `scripts/collect_depth_transfer.py`, left unchanged), CPU test
`tests/test_heal_lrand.py`, committed with this file.
