# Lrand-fw on general text (FineWeb-Edu healing of distill_1B): pre-registration

DRAFT, 2026-12-13. Nothing of this study has been trained or evaluated.
Replaces the withdrawn plan b6f7149; only training-loss lines of that run were seen.

`run_all.sh` first evaluates the start model distill_1B, then commits and pushes this file, then trains. So
**distill_1B's values on the six tasks (and its held-out KL) are seen before this rule is committed**; the text of the
rule was written before they existed. Runner: `run_all.sh`. Tables and verdicts: `scripts/collect_heal_lrand.py`.

## Question
Starting from distill_1B and distilling for 100M more tokens of general text (FineWeb-Edu), does the core loop with
sampled T (Lrand-fw) **end better** than the same training without a loop (C1-fw) on the six screened tasks?

## Start model
`models/distill_1B`: the output of stage 1 (dense k=8 student after 200M + 800M tokens of FineWeb-Edu distillation).
This study continues the standard healing from there. It is used instead of math_distill_100M because the math stage
added little: on the pre-registered main metric (`results/math_distill/RESULTS.md`), distill_1B -> math_distill_100M is
A 1.7 -> 3.4%, V 18.7 -> 11.7% (both under V's 25% floor), combined 10.2 -> 7.5%; asdiv_spaced 4.2 -> 4.9%. That
report has no held-out KL or GSM8K NLL for distill_1B, so the statement does not cover those.

Its FineWeb-Edu training consumed docs up to 1,009,252 (`models/distill_1B/train_log.jsonl`; started at 185,000, after
distill_200M's docs), below the 1,100,000 where the training file of this study starts. `run_all.sh` asserts this.

## What had been seen
- **`results/heal_loop_eval`** (finemath training; C1', L, L4 on these six tasks): the one primary "helps" was L4 on
  boolean_expressions (+14.0 pp); L and L4 were not better on babi_qa1 / babi_qa2.
- **`results/depth_transfer_eval`** (depth arms on these six tasks): no primary "helps". L-rand minus C1, balanced
  accuracy: babi_qa1 +6.16 pp (margin was 17.2), babi_qa2 -3.10, boolean_expressions -1.96, arc_challenge -0.21,
  piqa +0.41, babi_qa3 -5.81. Those models trained on chains and ProofWriter, not on FineWeb-Edu.
- **`results/selection_heal`** (healed dense models, **the same training file**, these six tasks, no loop). Its
  numbers give an idea of what healing on this data alone does to these tasks. Different start and loss settings.
- The screening of teacher and math_distill_100M, and `results/depth_loops` (chains, ProofWriter, KL).
- distill_1B on other benchmarks (arc_easy, hellaswag, winogrande, MMLU, TriviaQA, GSM8K, arithmetic, chains), but on
  **none of the six tasks** when this rule was written.
- **No trained model of this study, and no L-rand model trained on FineWeb-Edu, has ever existed.**

## Arms
Both from `models/distill_1B`, two seeds each, four runs.

| arm | runs (`models/`) | loop | T in training | T at evaluation |
|---|---|---|---|---|
| C1-fw | heal_fw_C1_s0, heal_fw_C1_s1 | none | 1 | 1 |
| Lrand-fw | heal_fw_Lrand_s0, heal_fw_Lrand_s1 | layers 8-15 repeated, no new parameters, kv_mode fresh | 2, 3 or 4, drawn per optimizer step from (seed, step) | 3 |

## Training
`scripts/train_loop.py` with the settings of the core-loop arms (`scripts/run_core_loop.sh`): 99,975,168 tokens (3051 steps of 32,768), KL 0.9 + CE 0.1, **no hidden loss**, temperature 1, AdamW lr 3e-5
(min 0.1x, warm-up 100 steps), weight decay 0, clip 1.0, micro-batch 1 x accum 32, seq 1024, bf16 autocast, bf16
weights saved, snapshots every 20M tokens (kept, not evaluated). Lrand-fw adds
`--mechanism core_loop --T 3 --T-sample 2,3,4 --core-start 8 --core-end 15`.

**What differs from the core-loop arms:** (1) the start model, distill_1B instead of math_distill_100M; (2) the data
file, FineWeb-Edu instead of finemath; (3) the snapshots are kept, not deleted after evaluation. No training setting
differs.

These are **not** the settings of stage 1 (which made distill_1B) or of selection_heal: both used hidden weight 0.5 and
micro-batch 2 x 16. "Standard healing continued" means the same teacher, data source and KL + CE loss, without the
hidden loss, on a new LR cycle (warm-up to 3e-5; stage 1 ended at 3e-6). The numbers are not comparable with those of
selection_heal.

## Data
`results/selection_heal/data/train_fineweb_100M.pt` (FineWeb-Edu sample-10BT docs 1,100,000-1,181,837, GSM8K-test
13-gram filtered; sha256 in `results/selection_heal/data_meta.json`). The same file for every run.

- Seed 0: file order. Seed 1: `--seed 1` on the same file, which `train_loop.py` reads in the permutation
  `randperm(seed 1)`: the order of `train_fineweb_100M_perm1.pt`. (Passing the perm1 file with `--seed 1` would permute
  twice.) `--seed 1` also changes Lrand-fw's T schedule. C1-fw has no new parameters and no dropout: its seed is the data
  order only.

## Tasks and protocol
The start model and the four final models, with the settings of the screening: `scripts/run_lm_extra_task.py` (bf16,
seed 0, full sets, no `--limit`), Lrand-fw evaluated as looped at T = 3. distill_1B is evaluated once, by the first step
of `run_all.sh`; these are the **start values**. teacher: the screening runs, not rerun.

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

gain = mean(B of the two Lrand-fw seeds) - mean(B of the two C1-fw seeds)

On a primary task Lrand-fw **helps** only if all of the following hold:
1. gain > 2 x |B(C1-fw s1) - B(C1-fw s0)|;
2. the paired bootstrap 95% CI of the gain lies above 0, **and** its p-value is <= 0.05 after Holm correction over the
   three primary tasks;
3. both Lrand-fw seeds are strictly above both C1-fw seeds;
4. B of the arm (seed-averaged correctness) - 2 SE is above 1/K, with SE = sqrt(sum_k p_k (1 - p_k) / n_k) / K.

Otherwise: **no effect established**. With any of the four runs missing on a primary task there is no verdict.

Bootstrap: 10,000 resamples, items resampled within each gold answer; per item, the mean correctness of the two Lrand-fw
seeds minus that of the two C1-fw seeds; percentile interval; numpy `default_rng(20261212)`. p = 2 x (1 + resamples on
the far side of 0) / 10,001, at most 1.

Secondary tasks: criteria 1, 3, 4 and the uncorrected CI. They cannot change a primary verdict. There is no overall
verdict across tasks. Teacher gap recovered is reported as in depth_transfer_eval, but **relative to the start model**:
(model - distill_1B) / (teacher - distill_1B), for each seed; and gain / gap. It is not computed where the gap is not
positive.

## Held-out KL (descriptive, no verdict)
KL to teacher on the held-out finemath and FineWeb-Edu sets (`scripts/eval_kl.py`, final models): every model,
distill_1B as reference (evaluated in the first step), Lrand-fw minus C1-fw of the seed means with a paired bootstrap
95% CI over sequences, and the C1-fw seed difference.

## Failures
A training run that aborts (`ABORTED.json`: loss or residual-norm rule of `train_loop.py`) is not evaluated and not
retrained; the study then has no verdict. A run that crashes is resumed from its `train_state.pt`. A failed evaluation
is rerun; finished parts are not.

## Reading limits
- Two seeds per arm. The margin of criterion 1 rests on two C1-fw seeds: it can be small by chance, or very large (17 pp
  on babi_qa1 for the depth C1 seeds), in which case only a large effect can pass.
- No FLOP-matched dense control (C4): T = 3 costs about 1.6x per token, in training and at evaluation.
- boolean_expressions has only 250 items.
- Not measured here: arithmetic A, chain V, asdiv_spaced (the project's main and secondary metrics). No statement
  about them follows from this study.
- No correction across this study, heal_loop_eval and depth_transfer_eval, which share tasks.

## Analysis code
`scripts/collect_heal_lrand.py` (calls `scripts/collect_depth_transfer.py`, left unchanged), CPU test
`tests/test_heal_lrand.py`, committed with this file.
