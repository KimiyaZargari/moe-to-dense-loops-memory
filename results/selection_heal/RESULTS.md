# Matched healing: cp vs doacp (rule: PREREG.md)

Gap = mean(cp) - mean(doacp) over seeds. NLL / KL: lower is better (negative gap favours cp); accuracies (%): higher is better (positive gap favours cp).

**Seen before the rule was written:** at 0 tokens cp already had a 2.24-nat head start on the primary measure (GSM8K gold NLL 6.86 vs 9.10, selection comparison).

## Verdict (primary: GSM8K gold NLL at 100M)

**no difference established**

| measure | doacp s0 / s1 | cp s0 / s1 | gap | d (larger seed diff) |
|---|---|---|---|---|
| GSM8K gold NLL | 1.7637 / 1.8260 | 1.7029 / 1.6855 | -0.1006 | 0.0623 |
| FineWeb-Edu KL | 0.5470 / 0.5296 | 0.6122 / 0.5931 | +0.0644 | 0.0191 |

Margin on GSM8K = max(2d, 0.02) = 0.1247; FineWeb-Edu allowance = max(2d, 0.01) = 0.0382; paired bootstrap 95% CI of the GSM8K gap: [-0.1047, -0.0965].

| direction | margin | all seeds | 95% CI | FineWeb-Edu |
|---|---|---|---|---|
| doacp better | no | no | no | yes |
| cp better | no | yes | yes | no |

## Primary gap over healing (descriptive)

A gap that shrinks with tokens means the 100M verdict may not hold for longer healing. The 20M and 50M points are snapshots on the 100M LR schedule.

| tokens | doacp (s0 / s1) | cp (s0 / s1) | gap |
|---|---|---|---|
| 0M | 9.0866 | 6.8778 | -2.2087 |
| 20M | 2.1136 / 2.0813 | 2.0312 / 1.9063 | -0.1287 |
| 50M | 1.9292 / 1.8998 | 1.8517 / 1.8266 | -0.0753 |
| 100M | 1.7637 / 1.8260 | 1.7029 / 1.6855 | -0.1006 |

## Share of the starting gap retained (descriptive)

gap at 100M / gap at 0 tokens, seed means. 1 = healing did not change the gap, 0 = it closed, negative = the order flipped, above 1 = it grew. A small starting gap makes the ratio unstable: read the two gaps with it.

| measure | gap at 0 | gap at 100M | share retained |
|---|---|---|---|
| GSM8K gold NLL | -2.2087 | -0.1006 | +0.05 |
| finemath KL | -1.1605 | +0.0062 | -0.01 |
| FineWeb-Edu KL | +0.2220 | +0.0644 | +0.29 |
| arithmetic A % | +0.00 | +0.01 | n/a |
| arithmetic mean of 10 % | +0.00 | +0.08 | n/a |
| arithmetic gold NLL | -25.7948 | -0.1131 | +0.00 |
| asdiv_spaced % | +0.00 | +0.82 | n/a |
| asdiv_spaced gold NLL | -10.2023 | -0.2619 | +0.03 |
| V: chains depth 2-6 % | +0.20 | +3.24 | +16.20 |
| addition mean % | +0.00 | -0.02 | n/a |
| addition gold NLL | -27.9182 | -0.0314 | +0.00 |
| babi_qa1 balanced % | +0.00 | -7.40 | n/a |
| babi_qa1 accuracy % | +0.00 | -7.25 | n/a |
| babi_qa2 balanced % | +0.00 | -5.34 | n/a |
| babi_qa2 accuracy % | +0.00 | -5.65 | n/a |
| leaderboard_bbh_boolean_expressions balanced % | +0.00 | -1.88 | n/a |
| leaderboard_bbh_boolean_expressions accuracy % | +0.00 | -2.20 | n/a |
| arc_challenge balanced % | +1.97 | -1.97 | -1.00 |
| arc_challenge accuracy % | +1.96 | -2.05 | -1.04 |
| piqa balanced % | +0.31 | -0.96 | -3.08 |
| piqa accuracy % | +0.33 | -0.95 | -2.92 |
| babi_qa3 balanced % | +0.00 | +1.41 | n/a |
| babi_qa3 accuracy % | +0.00 | +1.40 | n/a |

## All measures (descriptive)

### 0M tokens

| measure | granite-1b-dense-doacp-k8 | granite-1b-dense-cp-k8 | gap |
|---|---|---|---|
| GSM8K gold NLL | 9.0866 | 6.8778 | -2.2087 |
| finemath KL | 7.3579 | 6.1974 | -1.1605 |
| FineWeb-Edu KL | 6.1037 | 6.3257 | +0.2220 |
| arithmetic A % | 0.00 | 0.00 | +0.00 |
| arithmetic mean of 10 % | 0.00 | 0.00 | +0.00 |
| arithmetic gold NLL | 46.9006 | 21.1058 | -25.7948 |
| asdiv_spaced % | 0.00 | 0.00 | +0.00 |
| asdiv_spaced gold NLL | 27.0848 | 16.8824 | -10.2023 |
| V: chains depth 2-6 % | 9.72 | 9.92 | +0.20 |
| addition mean % | 0.00 | 0.00 | +0.00 |
| addition gold NLL | 49.8401 | 21.9218 | -27.9182 |
| babi_qa1 balanced % | 0.00 | 0.00 | +0.00 |
| babi_qa1 accuracy % | 0.00 | 0.00 | +0.00 |
| babi_qa2 balanced % | 0.00 | 0.00 | +0.00 |
| babi_qa2 accuracy % | 0.00 | 0.00 | +0.00 |
| leaderboard_bbh_boolean_expressions balanced % | 50.00 | 50.00 | +0.00 |
| leaderboard_bbh_boolean_expressions accuracy % | 46.00 | 46.00 | +0.00 |
| arc_challenge balanced % | 25.83 | 27.80 | +1.97 |
| arc_challenge accuracy % | 25.77 | 27.73 | +1.96 |
| piqa balanced % | 50.98 | 51.30 | +0.31 |
| piqa accuracy % | 50.98 | 51.31 | +0.33 |
| babi_qa3 balanced % | 0.00 | 0.00 | +0.00 |
| babi_qa3 accuracy % | 0.00 | 0.00 | +0.00 |

### 20M tokens

| measure | heal_doacp_s0_ckpt_20M | heal_doacp_s1_ckpt_20M | heal_cp_s0_ckpt_20M | heal_cp_s1_ckpt_20M | gap |
|---|---|---|---|---|---|
| GSM8K gold NLL | 2.1136 | 2.0813 | 2.0312 | 1.9063 | -0.1287 |
| finemath KL | 1.2969 | 1.2657 | 1.3554 | 1.2931 | +0.0430 |
| FineWeb-Edu KL | 0.8455 | 0.7944 | 0.9381 | 0.8876 | +0.0929 |
| arithmetic A % | 1.52 | 1.11 | 1.30 | 1.44 | +0.05 |
| arithmetic mean of 10 % | 0.93 | 0.77 | 0.90 | 0.92 | +0.07 |
| arithmetic gold NLL | 8.9947 | 8.4932 | 9.1162 | 8.5307 | +0.0795 |
| asdiv_spaced % | 3.25 | 3.38 | 3.64 | 4.25 | +0.63 |
| asdiv_spaced gold NLL | 5.9437 | 5.3051 | 5.4496 | 5.1037 | -0.3478 |
| V: chains depth 2-6 % | 10.60 | 11.60 | 9.72 | 12.24 | -0.12 |
| addition mean % | 0.04 | 0.08 | 0.12 | 0.12 | +0.06 |
| addition gold NLL | 8.8128 | 8.4208 | 8.8769 | 8.3566 | -0.0000 |
| babi_qa1 balanced % | 33.92 | 34.63 | 40.84 | 22.78 | -2.47 |
| babi_qa1 accuracy % | 33.60 | 34.60 | 40.30 | 23.30 | -2.30 |
| babi_qa2 balanced % | 20.13 | 19.33 | 21.84 | 16.12 | -0.75 |
| babi_qa2 accuracy % | 20.30 | 19.00 | 22.00 | 16.00 | -0.65 |
| leaderboard_bbh_boolean_expressions balanced % | 51.59 | 50.00 | 50.00 | 50.00 | -0.80 |
| leaderboard_bbh_boolean_expressions accuracy % | 48.00 | 46.00 | 46.00 | 46.00 | -1.00 |
| arc_challenge balanced % | 24.84 | 24.11 | 22.71 | 22.84 | -1.70 |
| arc_challenge accuracy % | 24.74 | 23.98 | 22.61 | 22.70 | -1.71 |
| piqa balanced % | 58.42 | 58.75 | 57.22 | 56.36 | -1.79 |
| piqa accuracy % | 58.43 | 58.76 | 57.24 | 56.37 | -1.80 |
| babi_qa3 balanced % | 7.94 | 15.87 | 10.16 | 15.12 | +0.74 |
| babi_qa3 accuracy % | 8.20 | 15.50 | 10.20 | 14.70 | +0.60 |

### 50M tokens

| measure | heal_doacp_s0_ckpt_50M | heal_doacp_s1_ckpt_50M | heal_cp_s0_ckpt_50M | heal_cp_s1_ckpt_50M | gap |
|---|---|---|---|---|---|
| GSM8K gold NLL | 1.9292 | 1.8998 | 1.8517 | 1.8266 | -0.0753 |
| finemath KL | 1.1266 | 1.1054 | 1.1452 | 1.1148 | +0.0140 |
| FineWeb-Edu KL | 0.6512 | 0.6241 | 0.7219 | 0.6930 | +0.0698 |
| arithmetic A % | 1.28 | 1.46 | 1.25 | 1.50 | +0.01 |
| arithmetic mean of 10 % | 0.85 | 0.87 | 0.78 | 0.97 | +0.01 |
| arithmetic gold NLL | 8.3499 | 8.3676 | 8.4454 | 8.4614 | +0.0946 |
| asdiv_spaced % | 3.38 | 3.69 | 3.73 | 4.16 | +0.41 |
| asdiv_spaced gold NLL | 5.3351 | 5.2867 | 5.2665 | 5.0098 | -0.1727 |
| V: chains depth 2-6 % | 11.12 | 11.40 | 12.12 | 12.24 | +0.92 |
| addition mean % | 0.12 | 0.04 | 0.00 | 0.08 | -0.04 |
| addition gold NLL | 8.2606 | 8.3220 | 8.2280 | 8.5629 | +0.1041 |
| babi_qa1 balanced % | 37.69 | 46.83 | 39.52 | 35.28 | -4.86 |
| babi_qa1 accuracy % | 38.90 | 47.50 | 40.60 | 36.30 | -4.75 |
| babi_qa2 balanced % | 21.38 | 29.20 | 22.03 | 19.53 | -4.51 |
| babi_qa2 accuracy % | 21.00 | 28.60 | 21.90 | 18.90 | -4.40 |
| leaderboard_bbh_boolean_expressions balanced % | 50.00 | 50.00 | 50.00 | 50.00 | +0.00 |
| leaderboard_bbh_boolean_expressions accuracy % | 46.00 | 46.00 | 46.00 | 46.00 | +0.00 |
| arc_challenge balanced % | 26.02 | 26.05 | 24.12 | 22.98 | -2.48 |
| arc_challenge accuracy % | 25.94 | 25.94 | 24.06 | 22.78 | -2.52 |
| piqa balanced % | 61.79 | 60.77 | 59.73 | 59.78 | -1.52 |
| piqa accuracy % | 61.81 | 60.77 | 59.74 | 59.79 | -1.52 |
| babi_qa3 balanced % | 14.18 | 8.35 | 9.64 | 14.14 | +0.62 |
| babi_qa3 accuracy % | 13.00 | 7.30 | 9.70 | 12.80 | +1.10 |

### 100M tokens

| measure | heal_doacp_s0 | heal_doacp_s1 | heal_cp_s0 | heal_cp_s1 | gap | teacher | math_distill_100M |
|---|---|---|---|---|---|---|---|
| GSM8K gold NLL | 1.7637 | 1.8260 | 1.7029 | 1.6855 | -0.1006 | n/a | n/a |
| finemath KL | 1.0185 | 1.0016 | 1.0251 | 1.0075 | +0.0062 | n/a | n/a |
| FineWeb-Edu KL | 0.5470 | 0.5296 | 0.6122 | 0.5931 | +0.0644 | n/a | n/a |
| arithmetic A % | 1.71 | 1.59 | 1.61 | 1.70 | +0.01 | n/a | n/a |
| arithmetic mean of 10 % | 1.07 | 0.87 | 1.00 | 1.11 | +0.08 | n/a | n/a |
| arithmetic gold NLL | 8.3664 | 8.3617 | 8.2466 | 8.2553 | -0.1131 | n/a | n/a |
| asdiv_spaced % | 4.16 | 3.73 | 4.77 | 4.77 | +0.82 | n/a | n/a |
| asdiv_spaced gold NLL | 5.1459 | 5.2570 | 4.9812 | 4.8979 | -0.2619 | n/a | n/a |
| V: chains depth 2-6 % | 10.56 | 11.60 | 12.88 | 15.76 | +3.24 | n/a | n/a |
| addition mean % | 0.08 | 0.04 | 0.04 | 0.04 | -0.02 | n/a | n/a |
| addition gold NLL | 8.2525 | 8.3006 | 8.1766 | 8.3138 | -0.0314 | n/a | n/a |
| babi_qa1 balanced % | 40.52 | 49.01 | 37.61 | 37.11 | -7.40 | 63.60 | 45.21 |
| babi_qa1 accuracy % | 41.60 | 49.70 | 38.60 | 38.20 | -7.25 | 63.90 | 45.60 |
| babi_qa2 balanced % | 21.93 | 28.08 | 19.57 | 19.76 | -5.34 | 32.88 | 22.90 |
| babi_qa2 accuracy % | 21.50 | 27.90 | 19.10 | 19.00 | -5.65 | 32.20 | 22.40 |
| leaderboard_bbh_boolean_expressions balanced % | 51.29 | 52.46 | 50.00 | 50.00 | -1.88 | 71.03 | 54.52 |
| leaderboard_bbh_boolean_expressions accuracy % | 47.60 | 48.80 | 46.00 | 46.00 | -2.20 | 70.80 | 52.00 |
| arc_challenge balanced % | 26.43 | 25.77 | 24.65 | 23.61 | -1.97 | 38.40 | 29.21 |
| arc_challenge accuracy % | 26.37 | 25.68 | 24.49 | 23.46 | -2.05 | 38.40 | 29.18 |
| piqa balanced % | 62.35 | 62.56 | 61.52 | 61.47 | -0.96 | 75.63 | 65.77 |
| piqa accuracy % | 62.35 | 62.57 | 61.53 | 61.48 | -0.95 | 75.63 | 65.78 |
| babi_qa3 balanced % | 13.04 | 9.07 | 12.26 | 12.66 | +1.41 | 27.26 | 16.45 |
| babi_qa3 accuracy % | 12.30 | 8.60 | 11.90 | 11.80 | +1.40 | 24.90 | 16.80 |

