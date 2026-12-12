# Loop models on the screened tasks: pre-registration

Written 2026-12-12, before C1', L or L4 was evaluated on any of these tasks. Evaluation only, no training.

## What had been seen
Only the screening of **teacher** and **math_distill_100M** (`results/screening/SCREENING.md`, 12 tasks). The tasks
below were chosen after reading it; BBH tracking_shuffled_objects and logical_deduction were dropped, both models being
near the floor. C1', L and L4 have been evaluated on other metrics (KL, GSM8K gold NLL, arithmetic and others), not on
these tasks.

## Models
| name | path | |
|---|---|---|
| core_C1_s0 | `models/core_loop_C1` | control C1', seed 0 |
| core_C1_s1 | `models/core_loop_C1_s1` | control C1', seed 1 |
| core_L_T2 | `models/core_loop_L` | arm L, T = 2 |
| core_L4_T4 | `models/core_loop_L4` | arm L4, T = 4 |
| teacher | `ibm-granite/granite-3.1-1b-a400m-base` | reference |
| math_distill_100M | `models/math_distill_100M` | reference |

## Tasks and protocol
`scripts/run_lm_extra_task.py` (lm_eval 0.4.13, bf16, seed 0, full sets, no `--limit`), loop models evaluated as
looped. The two references are **not rerun**: their screening runs are the ones of record (same script and settings).

| task | role | items | shots | score | floor (%) |
|---|---|---|---|---|---|
| babi_qa1 | primary | 1000 | 5 | exact match | 18.7 |
| babi_qa2 | primary | 1000 | 5 | exact match | 18.7 |
| leaderboard_bbh_boolean_expressions | primary | 250 | 3 | acc_norm | 54.0 |
| arc_challenge | secondary | 1172 | 5 | acc_norm | 26.5 |
| piqa | secondary | 1838 | 5 | acc_norm | 50.5 |
| babi_qa3 | secondary | 1000 | 5 | exact match | 21.5 |

floor = share of the most frequent gold answer (multiple choice: gold choice position) on the evaluation items.

## Rule, per task and arm (L, L4)
gain = acc(arm) - mean(acc(C1' s0), acc(C1' s1))

On a primary task the arm **helps** only if all of the following hold:
1. gain > 2 x |acc(C1' s1) - acc(C1' s0)|;
2. the paired bootstrap 95% CI of the gain lies above 0, **and** its p-value is <= 0.05 after Holm correction over the
   three primary tasks;
3. the arm's accuracy is strictly above both C1' accuracies;
4. accuracy - 2 SE is above the floor (binomial SE).

Otherwise: **no effect established**. With a C1' run, or one of the arm's three primary runs, missing there is no
verdict.

Bootstrap: 10,000 resamples of items; per item, the arm's correctness minus the mean of the two C1' correctnesses;
percentile interval; numpy `default_rng(20261212)`. p = 2 x (1 + resamples on the far side of 0) / 10,001, at most 1.
Holm is applied per arm over its three primary tasks; there is no correction for testing two arms. There is no overall
verdict across tasks.

Secondary tasks: criteria 1, 3, 4 and the uncorrected CI, reported the same way. They cannot change a primary verdict.

## Teacher gap recovered
(acc(model) - acc(math_distill_100M)) / (acc(teacher) - acc(math_distill_100M)), for C1' s0, C1' s1, their mean, L and
L4; and gain / gap for L and L4, the part due to the loop rather than to the extra 100M tokens that C1' also had.

## Descriptive (cannot change a verdict)
Balanced accuracy (mean over gold answers), the most frequent prediction and its share, the raw-argmax accuracy of the
multiple-choice tasks, and bAbI accuracy ignoring a leading "the" (math_distill_100M writes "the kitchen" in 86 of
1000 babi_qa3 answers, 12 of which would then count; 1 such case on babi_qa2, none on babi_qa1). The score of record
stays exact match.

## Analysis code
`scripts/collect_heal_loop.py`, CPU test `tests/test_heal_loop.py`, committed with this file.

## Known limits
One training seed per arm, so loop seed variance is unmeasured. The margin of criterion 1 rests on two C1' seeds and
can be small by chance. boolean_expressions has only 250 items. No FLOP-matched dense control (C4): T = 2 costs about
1.3x and T = 4 about 1.9x per token.
