# Depth-experiment arms on the screened tasks: pre-registration

Written 2026-12-12. Evaluation only, no training. A second study that **follows `results/heal_loop_eval`**; it cannot
change any verdict there.

## What had been seen
- **No depth-arm result on any of these six tasks.** The depth arms have been evaluated on chains, ProofWriter,
  arithmetic, asdiv_spaced and finemath / FineWeb-Edu KL (`results/depth_loops/RESULTS.md`).
- The screening of teacher and math_distill_100M.
- **The finished results of heal_loop_eval** (C1', L, L4 on these tasks; `results/heal_loop_eval/RESULTS.md`). Its one
  primary "helps" was L4 on boolean_expressions. The choice of balanced accuracy as the primary measure here was made
  with those results available.

## Models
| name | path | |
|---|---|---|
| depth_C1_s0, depth_C1_s1 | `models/depth_C1_s{0,1}` | control, no loop, two seeds |
| depth_Lrand_s0, depth_Lrand_s1 | `models/depth_Lrand_s{0,1}` | arm L-rand, evaluated at T = 3, two seeds |
| teacher, math_distill_100M | | references; screening runs reused, not rerun |

## Tasks and protocol
As in heal_loop_eval: `scripts/run_lm_extra_task.py` (bf16, seed 0, full sets), looped models evaluated as looped.

| task | role | items | shots | score | gold answers K | floor = 1/K (%) |
|---|---|---|---|---|---|---|
| babi_qa1 | primary | 1000 | 5 | exact match | 6 | 16.7 |
| babi_qa2 | primary | 1000 | 5 | exact match | 6 | 16.7 |
| leaderboard_bbh_boolean_expressions | primary | 250 | 3 | acc_norm | 2 | 50.0 |
| arc_challenge | secondary | 1172 | 5 | acc_norm | 4 | 25.0 |
| piqa | secondary | 1838 | 5 | acc_norm | 2 | 50.0 |
| babi_qa3 | secondary | 1000 | 5 | exact match | 6 | 16.7 |

## Primary measure
**B** = balanced accuracy: the mean, over the gold answers (multiple choice: gold choice position), of the accuracy on
the items with that gold answer. A model that always gives one answer scores 1/K. Plain accuracy is reported next to
it and decides nothing.

## Rule, per task
gain = mean(B of the two L-rand seeds) - mean(B of the two C1 seeds)

On a primary task L-rand **helps** only if all of the following hold:
1. gain > 2 x |B(C1 s1) - B(C1 s0)|;
2. the paired bootstrap 95% CI of the gain lies above 0, **and** its p-value is <= 0.05 after Holm correction over the
   three primary tasks;
3. both L-rand seeds are strictly above both C1 seeds;
4. B of the arm (seed-averaged correctness) - 2 SE is above 1/K, with SE = sqrt(sum_k p_k (1 - p_k) / n_k) / K.

Otherwise: **no effect established**. With any of the four runs missing on a primary task there is no verdict.

Criteria 1 to 4 are those of heal_loop_eval with B in place of accuracy, extended to two arm seeds as in the depth
pre-registration. Criterion 4 differs in substance: the floor is 1/K, not the majority share, which makes it easier to
pass on boolean_expressions (50 instead of 54).

Bootstrap: 10,000 resamples, items resampled **within each gold answer**; per item, the mean correctness of the two
L-rand seeds minus that of the two C1 seeds; percentile interval; numpy `default_rng(20261212)`. p = 2 x (1 +
resamples on the far side of 0) / 10,001, at most 1.

Secondary tasks: criteria 1, 3, 4 and the uncorrected CI. They cannot change a primary verdict.

## Teacher gap recovered
(model - math_distill_100M) / (teacher - math_distill_100M), in B and in accuracy, for each seed; and gain / gap.

## Reading limits
- Both depth arms trained on ProofWriter with " True" / " False" answers, and on chains. boolean_expressions can
  therefore differ from math_distill_100M for format reasons; C1 and L-rand share this, so their comparison is not
  affected, but "gap recovered" is not due to the loop alone.
- The depth arms are compared with their own C1 seeds, never with C1', L or L4.
- Two seeds per arm. No FLOP-matched dense control (C4): T = 3 costs about 1.6x per token.
- No correction across this study and heal_loop_eval.

## Analysis code
`scripts/collect_depth_transfer.py` (reuses `scripts/collect_heal_loop.py`, which is left unchanged), CPU test
`tests/test_depth_transfer.py`, committed with this file.
