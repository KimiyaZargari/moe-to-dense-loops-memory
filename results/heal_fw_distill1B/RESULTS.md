# C1-fw vs Lrand-fw healed on FineWeb-Edu from distill_1B (rule: PREREG.md)

## Balanced accuracy (primary)

| task | teacher | distill_1B | heal_fw_C1_s0 | heal_fw_C1_s1 | heal_fw_Lrand_s0 | heal_fw_Lrand_s1 |
|---|---|---|---|---|---|---|
| babi_qa1 | 63.6 | 43.5 | 44.8 | 42.8 | 43.7 | 44.9 |
| babi_qa2 | 32.9 | 22.1 | 24.5 | 23.1 | 26.9 | 27.1 |
| leaderboard_bbh_boolean_expressions | 71.0 | 49.6 | 52.8 | 50.5 | 51.1 | 53.0 |
| arc_challenge | 38.4 | 29.6 | 30.1 | 29.6 | 30.7 | 30.8 |
| piqa | 75.6 | 66.4 | 66.0 | 66.5 | 67.3 | 66.0 |
| babi_qa3 | 27.3 | 15.9 | 15.4 | 15.9 | 14.2 | 16.2 |

## Accuracy (reported only)

| task | teacher | distill_1B | heal_fw_C1_s0 | heal_fw_C1_s1 | heal_fw_Lrand_s0 | heal_fw_Lrand_s1 |
|---|---|---|---|---|---|---|
| babi_qa1 | 63.9 | 44.3 | 45.7 | 43.7 | 44.3 | 45.5 |
| babi_qa2 | 32.2 | 21.6 | 24.1 | 22.6 | 26.2 | 26.1 |
| leaderboard_bbh_boolean_expressions | 70.8 | 50.8 | 49.2 | 48.4 | 47.2 | 50.0 |
| arc_challenge | 38.4 | 29.6 | 30.1 | 29.5 | 30.7 | 30.8 |
| piqa | 75.6 | 66.4 | 66.1 | 66.5 | 67.3 | 66.1 |
| babi_qa3 | 24.9 | 16.3 | 15.9 | 16.1 | 14.2 | 16.2 |

## Primary verdicts

| task | gain (pp) | 2 x C1-fw seed diff | 95% CI | p | p (Holm) | > margin | both seeds beat both | above 1/K | verdict |
|---|---|---|---|---|---|---|---|---|---|
| babi_qa1 | +0.53 | 4.1 | [-1.34, +2.37] | 0.5949 | 1.0000 | no | no | yes | no effect established |
| babi_qa2 | +3.20 | 2.8 | [+1.43, +4.97] | 0.0004 | 0.0012 | yes | yes | yes | helps |
| leaderboard_bbh_boolean_expressions | +0.43 | 4.6 | [-2.75, +3.50] | 0.7703 | 1.0000 | no | no | no | no effect established |

## Secondary (cannot change a verdict)

| task | gain (pp) | 2 x C1-fw seed diff | 95% CI | p | p (Holm) | > margin | both seeds beat both | above 1/K | verdict |
|---|---|---|---|---|---|---|---|---|---|
| arc_challenge | +0.91 | 1.2 | [-0.32, +2.15] | 0.1514 | - | no | yes | yes | no effect established |
| piqa | +0.41 | 0.9 | [-0.41, +1.23] | 0.3178 | - | no | no | yes | no effect established |
| babi_qa3 | -0.42 | 1.0 | [-1.66, +0.82] | 0.4972 | - | no | no | no | no effect established |

## Teacher gap recovered

(model - distill_1B) / (teacher - distill_1B); balanced / plain accuracy. gain/gap is in balanced accuracy.

| task | heal_fw_C1_s0 | heal_fw_C1_s1 | heal_fw_Lrand_s0 | heal_fw_Lrand_s1 | gain/gap |
|---|---|---|---|---|---|
| babi_qa1 | 0.07 / 0.07 | -0.04 / -0.03 | 0.01 / 0.00 | 0.07 / 0.06 | 0.03 |
| babi_qa2 | 0.23 / 0.24 | 0.10 / 0.09 | 0.45 / 0.43 | 0.46 / 0.42 | 0.30 |
| leaderboard_bbh_boolean_expressions | 0.15 / -0.08 | 0.04 / -0.12 | 0.07 / -0.18 | 0.16 / -0.04 | 0.02 |
| arc_challenge | 0.06 / 0.06 | -0.00 / -0.01 | 0.13 / 0.13 | 0.14 / 0.14 | 0.10 |
| piqa | -0.04 / -0.04 | 0.01 / 0.01 | 0.10 / 0.10 | -0.04 / -0.04 | 0.04 |
| babi_qa3 | -0.04 / -0.05 | -0.00 / -0.02 | -0.15 / -0.24 | 0.03 / -0.01 | -0.04 |

## Held-out KL to teacher (nats; descriptive, lower is better)

| set | distill_1B | heal_fw_C1_s0 | heal_fw_C1_s1 | heal_fw_Lrand_s0 | heal_fw_Lrand_s1 | Lrand-fw - C1-fw | 95% CI | C1-fw seed diff |
|---|---|---|---|---|---|---|---|---|
| finemath | 0.7647 | 0.7716 | 0.7691 | 0.7703 | 0.7645 | -0.0030 | [-0.0035, -0.0023] | 0.0025 |
| fineweb | 0.3061 | 0.3108 | 0.3084 | 0.3075 | 0.3046 | -0.0036 | [-0.0038, -0.0034] | 0.0024 |
