# Loop models on the screened tasks (rule: PREREG.md)

Accuracy in %: exact match (bAbI), acc_norm (multiple choice).

## Accuracy

| task | floor | teacher | math_distill_100M | core_C1_s0 | core_C1_s1 | core_L_T2 | core_L4_T4 |
|---|---|---|---|---|---|---|---|
| babi_qa1 | 18.7 | 63.9 +- 1.5 | 45.6 +- 1.6 | 45.6 +- 1.6 | 48.1 +- 1.6 | 44.4 +- 1.6 | 44.2 +- 1.6 |
| babi_qa2 | 18.7 | 32.2 +- 1.5 | 22.4 +- 1.3 | 24.0 +- 1.4 | 26.3 +- 1.4 | 25.6 +- 1.4 | 24.3 +- 1.4 |
| leaderboard_bbh_boolean_expressions | 54.0 | 70.8 +- 2.9 | 52.0 +- 3.2 | 48.4 +- 3.2 | 46.0 +- 3.2 | 52.0 +- 3.2 | 61.2 +- 3.1 |
| arc_challenge | 26.5 | 38.4 +- 1.4 | 29.2 +- 1.3 | 28.4 +- 1.3 | 28.6 +- 1.3 | 29.1 +- 1.3 | 29.2 +- 1.3 |
| piqa | 50.5 | 75.6 +- 1.0 | 65.8 +- 1.1 | 66.0 +- 1.1 | 65.2 +- 1.1 | 65.7 +- 1.1 | 65.2 +- 1.1 |
| babi_qa3 | 21.5 | 24.9 +- 1.4 | 16.8 +- 1.2 | 16.9 +- 1.2 | 15.4 +- 1.1 | 18.7 +- 1.2 | 18.6 +- 1.2 |

## Primary verdicts

| arm | task | gain (pp) | 2 x C1' seed diff | 95% CI | p | p (Holm) | > margin | beats both | above floor | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| core_L_T2 | babi_qa1 | -2.45 | 5.0 | [-4.30, -0.55] | 0.0124 | 0.0248 | no | no | yes | no effect established |
| core_L_T2 | babi_qa2 | +0.45 | 4.6 | [-1.35, +2.25] | 0.6351 | 0.6351 | no | no | yes | no effect established |
| core_L_T2 | leaderboard_bbh_boolean_expressions | +4.80 | 4.8 | [+2.40, +7.40] | 0.0002 | 0.0006 | no | yes | no | no effect established |
| core_L4_T4 | babi_qa1 | -2.65 | 5.0 | [-4.45, -0.80] | 0.0072 | 0.0168 | no | no | yes | no effect established |
| core_L4_T4 | babi_qa2 | -0.85 | 4.6 | [-2.75, +1.10] | 0.3890 | 0.3890 | no | no | yes | no effect established |
| core_L4_T4 | leaderboard_bbh_boolean_expressions | +14.00 | 4.8 | [+4.40, +23.40] | 0.0056 | 0.0168 | yes | yes | yes | helps |

## Secondary (cannot change a verdict)

| arm | task | gain (pp) | 2 x C1' seed diff | 95% CI | p | p (Holm) | > margin | beats both | above floor | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| core_L_T2 | arc_challenge | +0.60 | 0.3 | [-0.77, +1.96] | 0.4036 | - | yes | yes | no | no effect established |
| core_L_T2 | piqa | +0.08 | 1.6 | [-0.79, +0.98] | 0.8869 | - | no | no | yes | no effect established |
| core_L_T2 | babi_qa3 | +2.55 | 3.0 | [+0.85, +4.30] | 0.0034 | - | no | yes | no | no effect established |
| core_L4_T4 | arc_challenge | +0.68 | 0.3 | [-0.60, +1.96] | 0.3044 | - | yes | yes | no | no effect established |
| core_L4_T4 | piqa | -0.35 | 1.6 | [-1.33, +0.60] | 0.4788 | - | no | no | yes | no effect established |
| core_L4_T4 | babi_qa3 | +2.45 | 3.0 | [+0.85, +4.05] | 0.0046 | - | no | yes | no | no effect established |

## Teacher gap recovered

(model - math_distill_100M) / (teacher - math_distill_100M). gain/gap: the arm's gain over the C1' seed mean, as a part of the same gap.

| task | gap (pp) | core_C1_s0 | core_C1_s1 | C1' mean | core_L_T2 | core_L4_T4 | gain/gap core_L_T2 | gain/gap core_L4_T4 |
|---|---|---|---|---|---|---|---|---|
| babi_qa1 | 18.3 | 0.00 | 0.14 | 0.07 | -0.07 | -0.08 | -0.13 | -0.14 |
| babi_qa2 | 9.8 | 0.16 | 0.40 | 0.28 | 0.33 | 0.19 | 0.05 | -0.09 |
| leaderboard_bbh_boolean_expressions | 18.8 | -0.19 | -0.32 | -0.26 | 0.00 | 0.49 | 0.26 | 0.74 |
| arc_challenge | 9.2 | -0.08 | -0.06 | -0.07 | -0.01 | 0.00 | 0.06 | 0.07 |
| piqa | 9.8 | 0.02 | -0.06 | -0.02 | -0.01 | -0.06 | 0.01 | -0.04 |
| babi_qa3 | 8.1 | 0.01 | -0.17 | -0.08 | 0.23 | 0.22 | 0.31 | 0.30 |

## Descriptive

balanced: mean over gold answers of the accuracy on their items. top pred: the most frequent prediction and its share (multiple choice: choice position, raw log-likelihood). other: bAbI accuracy ignoring a leading "the"; multiple choice: accuracy of the raw argmax.

| task | model | balanced | top pred | other |
|---|---|---|---|---|
| babi_qa1 | teacher | 63.6 | bedroom (25.3) | 63.9 |
| babi_qa1 | math_distill_100M | 45.2 | office (27.8) | 45.6 |
| babi_qa1 | core_C1_s0 | 45.1 | office (32.9) | 45.6 |
| babi_qa1 | core_C1_s1 | 47.7 | kitchen (23.7) | 48.1 |
| babi_qa1 | core_L_T2 | 44.2 | office (34.9) | 44.4 |
| babi_qa1 | core_L4_T4 | 44.0 | office (33.7) | 44.2 |
| babi_qa2 | teacher | 32.9 | bedroom (37.9) | 32.2 |
| babi_qa2 | math_distill_100M | 22.9 | office (41.7) | 22.5 |
| babi_qa2 | core_C1_s0 | 24.2 | office (34.4) | 24.0 |
| babi_qa2 | core_C1_s1 | 26.6 | office (34.4) | 26.3 |
| babi_qa2 | core_L_T2 | 26.2 | office (39.9) | 25.6 |
| babi_qa2 | core_L4_T4 | 25.0 | office (45.8) | 24.3 |
| leaderboard_bbh_boolean_expressions | teacher | 71.0 | 1 (59.6) | 70.4 |
| leaderboard_bbh_boolean_expressions | math_distill_100M | 54.5 | 0 (62.0) | 51.2 |
| leaderboard_bbh_boolean_expressions | core_C1_s0 | 52.2 | 0 (96.8) | 49.2 |
| leaderboard_bbh_boolean_expressions | core_C1_s1 | 50.0 | 0 (99.6) | 46.4 |
| leaderboard_bbh_boolean_expressions | core_L_T2 | 55.6 | 0 (77.6) | 58.8 |
| leaderboard_bbh_boolean_expressions | core_L4_T4 | 60.3 | 1 (88.8) | 57.2 |
| arc_challenge | teacher | 38.4 | 0 (34.4) | 36.3 |
| arc_challenge | math_distill_100M | 29.2 | 0 (35.3) | 26.3 |
| arc_challenge | core_C1_s0 | 28.4 | 0 (34.5) | 26.2 |
| arc_challenge | core_C1_s1 | 28.6 | 0 (34.7) | 26.4 |
| arc_challenge | core_L_T2 | 29.1 | 0 (35.3) | 26.6 |
| arc_challenge | core_L4_T4 | 29.2 | 0 (35.6) | 26.5 |
| piqa | teacher | 75.6 | 0 (50.8) | 75.8 |
| piqa | math_distill_100M | 65.8 | 0 (50.2) | 66.0 |
| piqa | core_C1_s0 | 66.0 | 0 (51.2) | 66.4 |
| piqa | core_C1_s1 | 65.2 | 0 (51.4) | 64.7 |
| piqa | core_L_T2 | 65.7 | 0 (51.4) | 66.4 |
| piqa | core_L4_T4 | 65.2 | 0 (50.6) | 66.6 |
| babi_qa3 | teacher | 27.3 | bedroom (47.9) | 24.9 |
| babi_qa3 | math_distill_100M | 16.5 | bathroom (35.2) | 18.0 |
| babi_qa3 | core_C1_s0 | 15.6 | bathroom (37.7) | 17.7 |
| babi_qa3 | core_C1_s1 | 14.4 | bathroom (35.3) | 16.8 |
| babi_qa3 | core_L_T2 | 18.1 | bathroom (33.9) | 18.7 |
| babi_qa3 | core_L4_T4 | 17.8 | bathroom (34.9) | 18.7 |
