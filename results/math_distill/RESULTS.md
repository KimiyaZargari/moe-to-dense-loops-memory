# Math-distilled base (distill_1B -> ~100M finemath-4plus tokens): checkpoint evaluation

Tokens = math-distillation tokens (distill_1B itself = 0; the teacher is a reference). All lm_eval numbers 5-shot, bf16, full sets; synthetic sets bf16, 500 items per level, 5-shot with same-level examples. ± = standard error.

## Main metric (pre-registered 2026-11-29)

**A** = mean accuracy over arithmetic 1dc, 2dm, 4da, 5ds. **V** = mean variable-chain accuracy (digit-argmax protocol) over depths 2–6. **combined** = (A + V) / 2. A and V are reported separately and as the average. Note: V's effective floor (best heuristic) is 25%, uniform chance is 10%.

| model | tokens | A: arithmetic (%) | V: chains depth>=2 (%) | combined (%) |
|---|---|---|---|---|
| teacher | ref | 64.0 ± 0.5 | 13.2 ± 0.7 | 38.6 ± 0.4 |
| distill_1B | 0.0M | 1.7 ± 0.1 | 18.7 ± 0.8 | 10.2 ± 0.4 |
| math_distill_100M_ckpt_20M | 20.0M | 1.6 ± 0.1 | 13.1 ± 0.7 | 7.4 ± 0.3 |
| math_distill_100M_ckpt_40M | 40.0M | 2.7 ± 0.2 | 13.1 ± 0.7 | 7.9 ± 0.3 |
| math_distill_100M_ckpt_60M | 60.0M | 2.7 ± 0.2 | 11.2 ± 0.6 | 6.9 ± 0.3 |
| math_distill_100M_ckpt_80M | 80.0M | 3.3 ± 0.2 | 11.4 ± 0.6 | 7.4 ± 0.3 |
| math_distill_100M | 100.0M | 3.4 ± 0.2 | 11.7 ± 0.6 | 7.5 ± 0.3 |

Components of the main metric (accuracy %, ± SE):

| model | arith 1dc | arith 2dm | arith 4da | arith 5ds | chain d2 | chain d3 | chain d4 | chain d5 | chain d6 |
|---|---|---|---|---|---|---|---|---|---|
| teacher | 50.4 ± 1.1 | 45.0 ± 1.1 | 92.0 ± 0.6 | 68.6 ± 1.0 | 17.6 ± 1.7 | 14.8 ± 1.6 | 13.2 ± 1.5 | 10.0 ± 1.3 | 10.6 ± 1.4 |
| distill_1B | 4.3 ± 0.5 | 2.4 ± 0.3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 18.8 ± 1.7 | 21.2 ± 1.8 | 18.6 ± 1.7 | 19.2 ± 1.8 | 15.8 ± 1.6 |
| math_distill_100M_ckpt_20M | 4.7 ± 0.5 | 1.8 ± 0.3 | 0.1 ± 0.1 | 0.0 ± 0.0 | 15.2 ± 1.6 | 13.6 ± 1.5 | 11.8 ± 1.4 | 12.8 ± 1.5 | 12.2 ± 1.5 |
| math_distill_100M_ckpt_40M | 5.2 ± 0.5 | 5.5 ± 0.5 | 0.0 ± 0.0 | 0.0 ± 0.0 | 17.6 ± 1.7 | 11.8 ± 1.4 | 12.4 ± 1.5 | 12.4 ± 1.5 | 11.4 ± 1.4 |
| math_distill_100M_ckpt_60M | 4.9 ± 0.5 | 5.8 ± 0.5 | 0.1 ± 0.1 | 0.0 ± 0.0 | 13.0 ± 1.5 | 10.4 ± 1.4 | 10.6 ± 1.4 | 11.6 ± 1.4 | 10.2 ± 1.4 |
| math_distill_100M_ckpt_80M | 6.0 ± 0.5 | 7.0 ± 0.6 | 0.1 ± 0.1 | 0.0 ± 0.0 | 12.8 ± 1.5 | 9.6 ± 1.3 | 11.8 ± 1.4 | 11.4 ± 1.4 | 11.6 ± 1.4 |
| math_distill_100M | 6.0 ± 0.5 | 7.2 ± 0.6 | 0.2 ± 0.1 | 0.0 ± 0.0 | 13.6 ± 1.5 | 10.8 ± 1.4 | 11.0 ± 1.4 | 11.6 ± 1.4 | 11.6 ± 1.4 |

## Secondary metrics

**asdiv_spaced** (2305 items, greedy exact match on the whole answer string) and **multi-number addition** (3-digit operands, greedy exact match, accuracy %):

| model | tokens | asdiv_spaced acc | asdiv_spaced NLL | add n=2 | add n=3 | add n=4 | add n=6 | add n=8 |
|---|---|---|---|---|---|---|---|---|
| teacher | ref | 38.8 ± 1.0 | 2.933 ± 0.055 | 94.0 ± 1.1 | 83.2 ± 1.7 | 55.6 ± 2.2 | 9.2 ± 1.3 | 0.0 ± 0.0 |
| distill_1B | 0.0M | 4.2 ± 0.4 | 5.183 ± 0.056 | 0.0 ± 0.0 | 0.2 ± 0.2 | 0.2 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| math_distill_100M_ckpt_20M | 20.0M | 5.2 ± 0.5 | 4.842 ± 0.053 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.2 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| math_distill_100M_ckpt_40M | 40.0M | 4.6 ± 0.4 | 5.042 ± 0.054 | 0.2 ± 0.2 | 0.2 ± 0.2 | 0.0 ± 0.0 | 0.2 ± 0.2 | 0.0 ± 0.0 |
| math_distill_100M_ckpt_60M | 60.0M | 4.4 ± 0.4 | 4.767 ± 0.052 | 0.2 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| math_distill_100M_ckpt_80M | 80.0M | 4.7 ± 0.4 | 4.735 ± 0.052 | 0.2 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| math_distill_100M | 100.0M | 4.9 ± 0.4 | 4.709 ± 0.051 | 0.4 ± 0.3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Gold-answer NLL of multi-number addition (nats per answer, mean over 500 items):

| model | n=2 | n=3 | n=4 | n=6 | n=8 |
|---|---|---|---|---|---|
| teacher | 0.17 | 0.49 | 1.46 | 5.14 | 8.10 |
| distill_1B | 7.70 | 8.18 | 8.38 | 8.62 | 8.71 |
| math_distill_100M_ckpt_20M | 7.68 | 8.14 | 8.34 | 8.63 | 8.67 |
| math_distill_100M_ckpt_40M | 7.63 | 8.09 | 8.27 | 8.51 | 8.66 |
| math_distill_100M_ckpt_60M | 7.51 | 8.00 | 8.23 | 8.52 | 8.58 |
| math_distill_100M_ckpt_80M | 7.22 | 7.87 | 8.12 | 8.38 | 8.55 |
| math_distill_100M | 7.39 | 8.08 | 8.27 | 8.48 | 8.56 |

**GSM8K gold-solution NLL** (minor metric; token-weighted, nats/token) with the KL to the teacher; paired-bootstrap delta vs distill_1B (negative = better; 95% CI over questions):

| model | tokens | GSM8K gold NLL | GSM8K gold KL | delta NLL vs distill_1B |
|---|---|---|---|---|
| distill_1B | 0.0M | n/a | n/a | n/a |
| math_distill_100M_ckpt_20M | 20.0M | 1.4930 | 0.8665 | - |
| math_distill_100M_ckpt_40M | 40.0M | 1.4561 | 0.8289 | - |
| math_distill_100M_ckpt_60M | 60.0M | 1.4178 | 0.7850 | - |
| math_distill_100M_ckpt_80M | 80.0M | 1.3710 | 0.7425 | - |
| math_distill_100M | 100.0M | 1.3599 | 0.7304 | - |

## Sanity: held-out text (no forgetting, no domain overfit)

KL to the teacher at T=1 on fixed held-out token sets (finemath docs >= 5M; FineWeb-Edu docs >= 5M). Delta vs distill_1B: paired bootstrap over sequences.

| model | tokens | finemath KL | finemath ppl | fineweb KL | delta finemath KL | delta fineweb KL |
|---|---|---|---|---|---|---|
| distill_1B | 0.0M | n/a | n/a | n/a | - | - |
| math_distill_100M_ckpt_20M | 20.0M | 0.4632 | 6.823 | 0.4042 | n/a | n/a |
| math_distill_100M_ckpt_40M | 40.0M | 0.4036 | 6.392 | 0.4199 | n/a | n/a |
| math_distill_100M_ckpt_60M | 60.0M | 0.3647 | 6.118 | 0.4125 | n/a | n/a |
| math_distill_100M_ckpt_80M | 80.0M | 0.3380 | 5.940 | 0.4015 | n/a | n/a |
| math_distill_100M | 100.0M | 0.3268 | 5.870 | 0.3959 | n/a | n/a |

## Appendix

**All variable-chain depths** (digit-argmax accuracy %; depth 0 = retrieval sanity check, not a reasoning level; effective floor 25% at depths >= 1):

| model | d0 | d1 | d2 | d3 | d4 | d5 | d6 |
|---|---|---|---|---|---|---|---|
| teacher | 34.2 ± 2.1 | 23.2 ± 1.9 | 17.6 ± 1.7 | 14.8 ± 1.6 | 13.2 ± 1.5 | 10.0 ± 1.3 | 10.6 ± 1.4 |
| distill_1B | 39.6 ± 2.2 | 20.6 ± 1.8 | 18.8 ± 1.7 | 21.2 ± 1.8 | 18.6 ± 1.7 | 19.2 ± 1.8 | 15.8 ± 1.6 |
| math_distill_100M_ckpt_20M | 27.6 ± 2.0 | 15.4 ± 1.6 | 15.2 ± 1.6 | 13.6 ± 1.5 | 11.8 ± 1.4 | 12.8 ± 1.5 | 12.2 ± 1.5 |
| math_distill_100M_ckpt_40M | 31.6 ± 2.1 | 15.2 ± 1.6 | 17.6 ± 1.7 | 11.8 ± 1.4 | 12.4 ± 1.5 | 12.4 ± 1.5 | 11.4 ± 1.4 |
| math_distill_100M_ckpt_60M | 23.6 ± 1.9 | 16.2 ± 1.6 | 13.0 ± 1.5 | 10.4 ± 1.4 | 10.6 ± 1.4 | 11.6 ± 1.4 | 10.2 ± 1.4 |
| math_distill_100M_ckpt_80M | 29.8 ± 2.0 | 13.8 ± 1.5 | 12.8 ± 1.5 | 9.6 ± 1.3 | 11.8 ± 1.4 | 11.4 ± 1.4 | 11.6 ± 1.4 |
| math_distill_100M | 30.0 ± 2.0 | 16.6 ± 1.7 | 13.6 ± 1.5 | 10.8 ± 1.4 | 11.0 ± 1.4 | 11.6 ± 1.4 | 11.6 ± 1.4 |

**arithmetic, all 10 subtasks** (acc % ± SE | gold NLL):

| model | 1dc | 2da | 2dm | 2ds | 3da | 3ds | 4da | 4ds | 5da | 5ds |
|---|---|---|---|---|---|---|---|---|---|---|
| teacher | 50.4 ± 1.1 \| 1.68 | 99.0 ± 0.2 \| 0.04 | 45.0 ± 1.1 \| 1.77 | 86.1 ± 0.8 \| 0.35 | 97.7 ± 0.3 \| 0.07 | 88.7 ± 0.7 \| 0.37 | 92.0 ± 0.6 \| 0.23 | 81.5 ± 0.9 \| 0.90 | 80.8 ± 0.9 \| 0.79 | 68.6 ± 1.0 \| 1.64 |
| distill_1B | 4.3 ± 0.5 \| 4.42 | 0.9 ± 0.2 \| 5.19 | 2.4 ± 0.3 \| 8.09 | 1.9 ± 0.3 \| 5.30 | 0.1 ± 0.1 \| 7.51 | 0.4 ± 0.1 \| 7.46 | 0.0 ± 0.0 \| 9.84 | 0.1 ± 0.1 \| 9.78 | 0.0 ± 0.0 \| 12.18 | 0.0 ± 0.0 \| 12.04 |
| math_distill_100M_ckpt_20M | 4.7 ± 0.5 \| 4.04 | 1.1 ± 0.2 \| 5.14 | 1.8 ± 0.3 \| 7.92 | 1.8 ± 0.3 \| 5.16 | 0.1 ± 0.1 \| 7.59 | 0.4 ± 0.1 \| 7.50 | 0.1 ± 0.1 \| 9.91 | 0.1 ± 0.1 \| 9.84 | 0.0 ± 0.0 \| 12.25 | 0.0 ± 0.0 \| 12.05 |
| math_distill_100M_ckpt_40M | 5.2 ± 0.5 \| 3.86 | 1.3 ± 0.3 \| 5.06 | 5.5 ± 0.5 \| 7.66 | 1.8 ± 0.3 \| 5.09 | 0.0 ± 0.0 \| 7.49 | 0.3 ± 0.1 \| 7.42 | 0.0 ± 0.0 \| 9.84 | 0.1 ± 0.1 \| 9.79 | 0.0 ± 0.0 \| 12.19 | 0.0 ± 0.0 \| 12.12 |
| math_distill_100M_ckpt_60M | 4.9 ± 0.5 \| 3.91 | 2.1 ± 0.3 \| 4.97 | 5.8 ± 0.5 \| 7.45 | 1.6 ± 0.3 \| 5.05 | 0.2 ± 0.1 \| 7.41 | 0.5 ± 0.2 \| 7.32 | 0.1 ± 0.1 \| 9.75 | 0.1 ± 0.1 \| 9.65 | 0.0 ± 0.0 \| 12.09 | 0.0 ± 0.0 \| 11.97 |
| math_distill_100M_ckpt_80M | 6.0 ± 0.5 \| 3.73 | 3.0 ± 0.4 \| 4.85 | 7.0 ± 0.6 \| 7.19 | 2.5 ± 0.4 \| 4.87 | 0.4 ± 0.1 \| 7.28 | 0.5 ± 0.2 \| 7.17 | 0.1 ± 0.1 \| 9.67 | 0.1 ± 0.1 \| 9.54 | 0.0 ± 0.0 \| 12.01 | 0.0 ± 0.0 \| 11.81 |
| math_distill_100M | 6.0 ± 0.5 \| 3.73 | 3.1 ± 0.4 \| 4.79 | 7.2 ± 0.6 \| 7.10 | 2.8 ± 0.4 \| 4.89 | 0.4 ± 0.1 \| 7.24 | 0.6 ± 0.2 \| 7.21 | 0.2 ± 0.1 \| 9.62 | 0.1 ± 0.1 \| 9.55 | 0.0 ± 0.0 \| 11.97 | 0.0 ± 0.0 \| 11.81 |
