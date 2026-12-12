# Depth arms on the screened tasks (rule: PREREG.md)

## Balanced accuracy (primary)

| task | teacher | math_distill_100M | depth_C1_s0 | depth_C1_s1 | depth_Lrand_s0 | depth_Lrand_s1 |
|---|---|---|---|---|---|---|
| babi_qa1 | 63.6 | 45.2 | 51.2 | 59.8 | 62.7 | 60.6 |
| babi_qa2 | 32.9 | 22.9 | 28.9 | 32.8 | 24.5 | 31.0 |
| leaderboard_bbh_boolean_expressions | 71.0 | 54.5 | 48.4 | 47.9 | 44.1 | 48.3 |
| arc_challenge | 38.4 | 29.2 | 28.8 | 29.9 | 28.8 | 29.6 |
| piqa | 75.6 | 65.8 | 65.1 | 65.0 | 65.0 | 65.9 |
| babi_qa3 | 27.3 | 16.5 | 15.4 | 14.2 | 6.9 | 11.0 |

## Accuracy (reported only)

| task | teacher | math_distill_100M | depth_C1_s0 | depth_C1_s1 | depth_Lrand_s0 | depth_Lrand_s1 |
|---|---|---|---|---|---|---|
| babi_qa1 | 63.9 | 45.6 | 51.4 | 60.6 | 62.8 | 60.6 |
| babi_qa2 | 32.2 | 22.4 | 29.1 | 32.7 | 24.9 | 31.5 |
| leaderboard_bbh_boolean_expressions | 70.8 | 52.0 | 45.6 | 46.0 | 42.0 | 46.0 |
| arc_challenge | 38.4 | 29.2 | 28.8 | 29.9 | 28.8 | 29.5 |
| piqa | 75.6 | 65.8 | 65.1 | 65.0 | 65.0 | 65.9 |
| babi_qa3 | 24.9 | 16.8 | 16.8 | 14.6 | 7.6 | 12.4 |

## Primary verdicts

| task | gain (pp) | 2 x C1 seed diff | 95% CI | p | p (Holm) | > margin | both seeds beat both | above 1/K | verdict |
|---|---|---|---|---|---|---|---|---|---|
| babi_qa1 | +6.16 | 17.2 | [+3.92, +8.43] | 0.0002 | 0.0006 | no | yes | yes | no effect established |
| babi_qa2 | -3.10 | 7.9 | [-5.29, -0.97] | 0.0044 | 0.0088 | no | no | yes | no effect established |
| leaderboard_bbh_boolean_expressions | -1.96 | 0.9 | [-6.67, +2.57] | 0.3942 | 0.3942 | no | no | no | no effect established |

## Secondary (cannot change a verdict)

| task | gain (pp) | 2 x C1 seed diff | 95% CI | p | p (Holm) | > margin | both seeds beat both | above 1/K | verdict |
|---|---|---|---|---|---|---|---|---|---|
| arc_challenge | -0.21 | 2.2 | [-1.55, +1.11] | 0.7429 | - | no | no | yes | no effect established |
| piqa | +0.41 | 0.1 | [-0.51, +1.33] | 0.3634 | - | yes | no | yes | no effect established |
| babi_qa3 | -5.81 | 2.5 | [-7.10, -4.54] | 0.0002 | - | no | no | no | no effect established |

## Teacher gap recovered

(model - math_distill_100M) / (teacher - math_distill_100M); balanced / plain accuracy. gain/gap is in balanced accuracy.

| task | depth_C1_s0 | depth_C1_s1 | depth_Lrand_s0 | depth_Lrand_s1 | gain/gap |
|---|---|---|---|---|---|
| babi_qa1 | 0.33 / 0.32 | 0.79 / 0.82 | 0.95 / 0.94 | 0.84 / 0.82 | 0.33 |
| babi_qa2 | 0.60 / 0.68 | 1.00 / 1.05 | 0.16 / 0.26 | 0.81 / 0.93 | -0.31 |
| leaderboard_bbh_boolean_expressions | -0.37 / -0.34 | -0.40 / -0.32 | -0.63 / -0.53 | -0.38 / -0.32 | -0.12 |
| arc_challenge | -0.04 / -0.05 | 0.08 / 0.07 | -0.05 / -0.05 | 0.04 / 0.04 | -0.02 |
| piqa | -0.07 / -0.07 | -0.08 / -0.08 | -0.08 / -0.08 | 0.01 / 0.01 | 0.04 |
| babi_qa3 | -0.10 / 0.00 | -0.21 / -0.27 | -0.88 / -1.14 | -0.50 / -0.54 | -0.54 |
