# Plain core loop (layers 8-15 repeated T times) on math_distill_100M

## Pre-registered decision rule (written 2026-11-30, before any Stage-2 checkpoint existed)

- **Arms:** C1' (no loop) is trained first, then L (plain core loop on layers 8-15, T = 2; T = 4 is a possible follow-up).
  Same 100M finemath-4plus tokens, same data order, same settings, snapshots every 20M tokens.
- **L counts as better than C1'** if, at 100M tokens, BOTH hold:
  1. **GSM8K gold-solution NLL:** L is lower than C1' by at least **0.02** nats/token (delta = L - C1' <= -0.02; token-weighted, same questions);
  2. **arithmetic gold-answer NLL** (items of the 10 subtasks pooled, paired by doc_id): the **paired bootstrap 95% CI of delta = L - C1' excludes 0**
     (upper bound < 0).
- Context, not part of the rule: finemath KL, fineweb KL (forgetting), A (arithmetic 1dc/2dm/4da/5ds), V, asdiv_spaced.
- **Early stop (manual, by the user):** if L's finemath KL at 40M tokens is still worse (higher) than C1''s at 40M tokens, L is stopped
  (`scripts/check_early_stop.py`).

## Pre-registered rule for arm L4 (core loop T = 4; written 2026-12-05, before any L4 checkpoint existed)

- **Arm L4:** plain core loop on layers 8-15 with T = 4, same data file and same data order as L and C1' seed 0 (seed 0), same settings,
  snapshots every 20M tokens (kept).
- **L4 counts as better than C1'** only if at 100M tokens it beats **BOTH** C1' seeds on GSM8K gold-solution NLL by >= **0.02** nats/token
  (L4 - C1'(s) <= -0.02 for s = 0 and s = 1) **AND** on arithmetic gold-answer NLL by >= **0.12** (L4 - C1'(s) <= -0.12 for both seeds;
  0.12 = the measured C1' seed difference).
- **"More passes help"** requires L4 to beat L (T = 2) by the same margins (L4 - L <= -0.02 on GSM8K gold NLL AND <= -0.12 on arithmetic gold-answer NLL).
- **Otherwise: no effect established.**
- **Early stop (manual, by the user):** at 40M tokens, if L4's finemath KL is worse (higher) than both C1' seeds' at 40M
  (C1' s0 0.3327, s1 0.3163), L4 is stopped (`scripts/check_early_stop.py --l-name L4`).
- Point estimates decide the margins (token-weighted GSM8K NLL; arithmetic NLL pooled over the items of the 10 subtasks).

## Stage 1: training-free (the loop applied to math_distill_100M, T = 1..4)

T=1 is the student itself (bit-equal, asserted by `core_loop_diagnostics.py`). KL = KL(teacher || model); GSM8K = gold-solution tokens; A = mean acc over arithmetic 1dc, 2dm, 4da, 5ds.

| T | finemath KL / ppl | fineweb KL | GSM8K gold NLL / KL | arithmetic A % | arithmetic mean acc % (10) | arithmetic gold NLL | asdiv_spaced acc % / NLL |
|---|---|---|---|---|---|---|---|
| 1 | 0.3268 / 5.870 | 0.3959 | 1.3599 / 0.7304 | 3.4 ± 0.2 | 2.04 | 7.7891 ± 0.0217 | 4.9 / 4.709 |
| 2 | 0.3847 / 6.270 | 0.4582 | 1.4587 / 0.8227 | 2.8 ± 0.2 | 1.76 | 7.9204 ± 0.0217 | 4.8 / 4.682 |
| 3 | 0.5432 / 7.407 | 0.6258 | 1.6550 / 1.0153 | 2.2 ± 0.2 | 1.44 | 8.0619 ± 0.0215 | 4.2 / 4.772 |
| 4 | 0.7847 / 9.493 | 0.8872 | 1.9208 / 1.2792 | 2.0 ± 0.2 | 1.33 | 8.1813 ± 0.0215 | 3.9 / 4.907 |

Residual stream after each pass of the repeated block (token-mean L2 norm; h_0 = block input; ratio_prev = ||h_t||/||h_(t-1)||; rel_update = mean ||h_t - h_(t-1)|| / ||h_(t-1)||). KL(student || looped) is the mean per-token KL of the looped model from the student.

**T=2, finemath**: KL(student||looped) 0.0675, ppl 5.232

| pass t | ||h_t|| | vs input | vs pass 1 | vs previous | rel_update |
|---|---|---|---|---|---|
| 1 | 14.00 | 1.623 | 1.000 | 1.623 | 1.361 |
| 2 | 18.31 | 2.122 | 1.307 | 1.307 | 0.490 |

**T=2, fineweb**: KL(student||looped) 0.0805, ppl 11.935

| pass t | ||h_t|| | vs input | vs pass 1 | vs previous | rel_update |
|---|---|---|---|---|---|
| 1 | 14.37 | 1.628 | 1.000 | 1.628 | 1.333 |
| 2 | 18.85 | 2.135 | 1.311 | 1.311 | 0.469 |

**T=3, finemath**: KL(student||looped) 0.2361, ppl 6.087

| pass t | ||h_t|| | vs input | vs pass 1 | vs previous | rel_update |
|---|---|---|---|---|---|
| 1 | 14.00 | 1.623 | 1.000 | 1.623 | 1.361 |
| 2 | 18.31 | 2.122 | 1.307 | 1.307 | 0.490 |
| 3 | 22.67 | 2.628 | 1.619 | 1.238 | 0.320 |

**T=3, fineweb**: KL(student||looped) 0.2526, ppl 14.178

| pass t | ||h_t|| | vs input | vs pass 1 | vs previous | rel_update |
|---|---|---|---|---|---|
| 1 | 14.37 | 1.628 | 1.000 | 1.628 | 1.333 |
| 2 | 18.85 | 2.135 | 1.311 | 1.311 | 0.469 |
| 3 | 23.45 | 2.656 | 1.632 | 1.244 | 0.317 |

**T=4, finemath**: KL(student||looped) 0.5182, ppl 7.936

| pass t | ||h_t|| | vs input | vs pass 1 | vs previous | rel_update |
|---|---|---|---|---|---|
| 1 | 14.00 | 1.623 | 1.000 | 1.623 | 1.361 |
| 2 | 18.31 | 2.122 | 1.307 | 1.307 | 0.490 |
| 3 | 22.67 | 2.628 | 1.619 | 1.238 | 0.320 |
| 4 | 27.02 | 3.132 | 1.930 | 1.192 | 0.241 |

**T=4, fineweb**: KL(student||looped) 0.5128, ppl 18.449

| pass t | ||h_t|| | vs input | vs pass 1 | vs previous | rel_update |
|---|---|---|---|---|---|
| 1 | 14.37 | 1.628 | 1.000 | 1.628 | 1.333 |
| 2 | 18.85 | 2.135 | 1.311 | 1.311 | 0.469 |
| 3 | 23.45 | 2.656 | 1.632 | 1.244 | 0.317 |
| 4 | 28.09 | 3.182 | 1.954 | 1.198 | 0.242 |

## Stage 2: arm L (core loop, T=2) vs arm C1' (no loop), same 100M tokens

Delta = L - C1' (negative = L better); [95% CI]; * = CI excludes 0.

| tokens | GSM8K gold NLL: L / C1' / delta | arithmetic gold NLL: L / C1' / delta | finemath KL: L / C1' / delta | fineweb KL (forgetting): L / C1' / delta |
|---|---|---|---|---|
| 20M | 1.3368 / 1.3404 / -0.0036 [-0.0051, -0.0021]* | 7.6726 / 7.6904 / -0.0177 [-0.0222, -0.0133]* | 0.3563 / 0.3578 / -0.0015 [-0.0019, -0.0012]* | 0.4502 / 0.4495 / +0.0007 [+0.0004, +0.0010]* |
| 40M | 1.3859 / 1.3964 / -0.0104 [-0.0120, -0.0089]* | 7.6846 / 7.6945 / -0.0099 [-0.0139, -0.0058]* | 0.3277 / 0.3327 / -0.0050 [-0.0053, -0.0047]* | 0.4471 / 0.4502 / -0.0031 [-0.0034, -0.0028]* |
| 60M | 1.3045 / 1.3236 / -0.0191 [-0.0204, -0.0179]* | 7.6255 / 7.6327 / -0.0071 [-0.0111, -0.0030]* | 0.3037 / 0.3089 / -0.0052 [-0.0055, -0.0049]* | 0.4365 / 0.4408 / -0.0043 [-0.0046, -0.0040]* |
| 80M | 1.2908 / 1.3119 / -0.0211 [-0.0223, -0.0199]* | 7.5040 / 7.6073 / -0.1033 [-0.1078, -0.0986]* | 0.2826 / 0.2888 / -0.0062 [-0.0065, -0.0059]* | 0.4229 / 0.4281 / -0.0052 [-0.0055, -0.0050]* |
| 100M | 1.2853 / 1.3001 / -0.0148 [-0.0160, -0.0137]* | 7.4364 / 7.5181 / -0.0817 [-0.0856, -0.0779]* | 0.2738 / 0.2803 / -0.0065 [-0.0067, -0.0062]* | 0.4170 / 0.4225 / -0.0055 [-0.0058, -0.0052]* |

**Verdict under the pre-registered rule (100M tokens):** 
- GSM8K gold NLL: delta = -0.0148 [-0.0160, -0.0137]; need delta <= -0.02 -> FAIL
- arithmetic gold-answer NLL: delta = -0.0817 [-0.0856, -0.0779]; need the 95% CI to exclude 0 on the L-better side -> PASS
- **L is NOT better than C1' under the rule.**


Pre-registered main metric and secondary metrics per checkpoint (accuracy %, ± SE): A = arithmetic 1dc/2dm/4da/5ds; V = chains depth 2-6 (if run); asdiv_spaced.

| tokens | A: L | A: C1' | V: L | V: C1' | asdiv_spaced: L | asdiv_spaced: C1' |
|---|---|---|---|---|---|---|
| 20M | 3.7 ± 0.2 | 3.5 ± 0.2 | 11.4 ± 0.6 | 11.4 ± 0.6 | 4.9 ± 0.4 | 4.9 ± 0.4 |
| 40M | 3.6 ± 0.2 | 3.3 ± 0.2 | 10.9 ± 0.6 | 12.4 ± 0.7 | 5.2 ± 0.5 | 5.2 ± 0.5 |
| 60M | 4.1 ± 0.2 | 4.1 ± 0.2 | 10.7 ± 0.6 | 10.8 ± 0.6 | 4.9 ± 0.4 | 4.9 ± 0.5 |
| 80M | 4.8 ± 0.2 | 4.3 ± 0.2 | 10.3 ± 0.6 | 10.8 ± 0.6 | 5.7 ± 0.5 | 5.5 ± 0.5 |
| 100M | 4.9 ± 0.2 | 4.3 ± 0.2 | 10.6 ± 0.6 | 11.1 ± 0.6 | 5.0 ± 0.5 | 4.9 ± 0.5 |
## Noise: C1' seed repeat vs the L - C1' gap

Descriptive; it does not change the pre-registered verdict above. The seed repeat trains C1' on the SAME sequences in a different data order (seed 1; C1' has no new parameters, so order is the only thing the seed changes). Seed difference = C1'(seed 1) - C1'(seed 0); gap = L - C1'(seed 0). With two seeds, the SD of one seed is estimated by |difference|/sqrt(2), which is itself very uncertain. The item-level bootstrap CIs in the table above do NOT include this training noise.

| metric | tokens | L | C1' seed 0 | C1' seed 1 | gap L - C1'(s0) | seed diff C1'(s1) - C1'(s0) | abs(gap) / abs(seed diff) |
|---|---|---|---|---|---|---|---|
| GSM8K gold NLL | 20M | 1.3368 | 1.3404 | 1.3860 | -0.0036 | +0.0456 | 0.08 |
| GSM8K gold NLL | 40M | 1.3859 | 1.3964 | 1.3824 | -0.0104 | -0.0140 | 0.75 |
| GSM8K gold NLL | 60M | 1.3045 | 1.3236 | 1.3296 | -0.0191 | +0.0060 | 3.19 |
| GSM8K gold NLL | 80M | 1.2908 | 1.3119 | 1.3086 | -0.0211 | -0.0033 | 6.34 |
| GSM8K gold NLL | 100M | 1.2853 | 1.3001 | 1.3003 | -0.0148 | +0.0002 | 92.22 |
| arithmetic gold NLL | 20M | 7.6726 | 7.6904 | 7.7611 | -0.0177 | +0.0708 | 0.25 |
| arithmetic gold NLL | 40M | 7.6846 | 7.6945 | 7.6883 | -0.0099 | -0.0062 | 1.60 |
| arithmetic gold NLL | 60M | 7.6255 | 7.6327 | 7.5617 | -0.0071 | -0.0710 | 0.10 |
| arithmetic gold NLL | 80M | 7.5040 | 7.6073 | 7.3780 | -0.1033 | -0.2293 | 0.45 |
| arithmetic gold NLL | 100M | 7.4364 | 7.5181 | 7.3997 | -0.0817 | -0.1183 | 0.69 |
| finemath KL | 20M | 0.3563 | 0.3578 | 0.3398 | -0.0015 | -0.0180 | 0.08 |
| finemath KL | 40M | 0.3277 | 0.3327 | 0.3163 | -0.0050 | -0.0164 | 0.30 |
| finemath KL | 60M | 0.3037 | 0.3089 | 0.2932 | -0.0052 | -0.0157 | 0.33 |
| finemath KL | 80M | 0.2826 | 0.2888 | 0.2778 | -0.0062 | -0.0110 | 0.56 |
| finemath KL | 100M | 0.2738 | 0.2803 | 0.2706 | -0.0065 | -0.0097 | 0.67 |
| fineweb KL | 20M | 0.4502 | 0.4495 | 0.4419 | +0.0007 | -0.0076 | 0.09 |
| fineweb KL | 40M | 0.4471 | 0.4502 | 0.4450 | -0.0031 | -0.0052 | 0.60 |
| fineweb KL | 60M | 0.4365 | 0.4408 | 0.4356 | -0.0043 | -0.0052 | 0.82 |
| fineweb KL | 80M | 0.4229 | 0.4281 | 0.4253 | -0.0052 | -0.0028 | 1.88 |
| fineweb KL | 100M | 0.4170 | 0.4225 | 0.4194 | -0.0055 | -0.0031 | 1.76 |
| A (%) | 20M | 3.7000 | 3.4625 | 3.3125 | +0.2375 | -0.1500 | 1.58 |
| A (%) | 40M | 3.6375 | 3.2625 | 3.9375 | +0.3750 | +0.6750 | 0.56 |
| A (%) | 60M | 4.1250 | 4.0875 | 4.1125 | +0.0375 | +0.0250 | 1.50 |
| A (%) | 80M | 4.8000 | 4.2875 | 4.8375 | +0.5125 | +0.5500 | 0.93 |
| A (%) | 100M | 4.8500 | 4.3375 | 4.9250 | +0.5125 | +0.5875 | 0.87 |

At 100M tokens: GSM8K gold NLL: |gap|/|seed diff| = 92.22; arithmetic gold NLL: |gap|/|seed diff| = 0.69; finemath KL: |gap|/|seed diff| = 0.67; fineweb KL: |gap|/|seed diff| = 1.76; A (%): |gap|/|seed diff| = 0.87. A ratio well above 1 (say > 2) means the L - C1' gap is larger than the seed-to-seed difference; near or below 1 means it is within noise. Caution: with only two seeds a single ratio can be huge by chance when the seed difference happens to be near zero (compare the seed differences across checkpoints before trusting it; note that before 100M the two seeds have seen different data subsets).

## All arms side by side: L (T=2), L4 (T=4), C1' seed 0, C1' seed 1

n/a = not evaluated (yet). NLL / KL: lower is better; accuracies: higher is better.

| metric | tokens | L (T=2) | L4 (T=4) | C1' seed 0 | C1' seed 1 |
|---|---|---|---|---|---|
| GSM8K gold NLL | 20M | 1.3368 | 1.3630 | 1.3404 | 1.3860 |
| GSM8K gold NLL | 40M | 1.3859 | 1.3904 | 1.3964 | 1.3824 |
| GSM8K gold NLL | 60M | 1.3045 | 1.3046 | 1.3236 | 1.3296 |
| GSM8K gold NLL | 80M | 1.2908 | 1.3017 | 1.3119 | 1.3086 |
| GSM8K gold NLL | 100M | 1.2853 | 1.2918 | 1.3001 | 1.3003 |
| arithmetic gold NLL | 20M | 7.6726 | 7.6574 | 7.6904 | 7.7611 |
| arithmetic gold NLL | 40M | 7.6846 | 7.7114 | 7.6945 | 7.6883 |
| arithmetic gold NLL | 60M | 7.6255 | 7.6653 | 7.6327 | 7.5617 |
| arithmetic gold NLL | 80M | 7.5040 | 7.5787 | 7.6073 | 7.3780 |
| arithmetic gold NLL | 100M | 7.4364 | 7.4988 | 7.5181 | 7.3997 |
| finemath KL | 20M | 0.3563 | 0.3650 | 0.3578 | 0.3398 |
| finemath KL | 40M | 0.3277 | 0.3335 | 0.3327 | 0.3163 |
| finemath KL | 60M | 0.3037 | 0.3076 | 0.3089 | 0.2932 |
| finemath KL | 80M | 0.2826 | 0.2856 | 0.2888 | 0.2778 |
| finemath KL | 100M | 0.2738 | 0.2766 | 0.2803 | 0.2706 |
| fineweb KL | 20M | 0.4502 | 0.4655 | 0.4495 | 0.4419 |
| fineweb KL | 40M | 0.4471 | 0.4562 | 0.4502 | 0.4450 |
| fineweb KL | 60M | 0.4365 | 0.4434 | 0.4408 | 0.4356 |
| fineweb KL | 80M | 0.4229 | 0.4281 | 0.4281 | 0.4253 |
| fineweb KL | 100M | 0.4170 | 0.4217 | 0.4225 | 0.4194 |
| A (%) | 20M | 3.70 | 3.64 | 3.46 | 3.31 |
| A (%) | 40M | 3.64 | 3.30 | 3.26 | 3.94 |
| A (%) | 60M | 4.12 | 3.94 | 4.09 | 4.11 |
| A (%) | 80M | 4.80 | 4.81 | 4.29 | 4.84 |
| A (%) | 100M | 4.85 | 4.76 | 4.34 | 4.92 |
| V (%) | 20M | 11.36 | 11.04 | 11.40 | 11.24 |
| V (%) | 40M | 10.92 | 10.88 | 12.40 | 10.72 |
| V (%) | 60M | 10.68 | 10.68 | 10.80 | 11.04 |
| V (%) | 80M | 10.32 | 10.00 | 10.84 | 10.96 |
| V (%) | 100M | 10.56 | 10.52 | 11.12 | 11.32 |
| asdiv_spaced (%) | 20M | 4.86 | 5.21 | 4.90 | 4.82 |
| asdiv_spaced (%) | 40M | 5.25 | 5.42 | 5.21 | 5.03 |
| asdiv_spaced (%) | 60M | 4.90 | 4.86 | 4.95 | 5.16 |
| asdiv_spaced (%) | 80M | 5.68 | 5.73 | 5.47 | 5.34 |
| asdiv_spaced (%) | 100M | 4.99 | 5.64 | 4.95 | 5.47 |

**Verdict for L4 under its pre-registered rule (100M tokens):**

- L4 - C1' seed 0, GSM8K gold NLL: -0.0083 (need <= -0.02) -> FAIL
- L4 - C1' seed 0, arithmetic gold NLL: -0.0193 (need <= -0.12) -> FAIL
- L4 - C1' seed 1, GSM8K gold NLL: -0.0084 (need <= -0.02) -> FAIL
- L4 - C1' seed 1, arithmetic gold NLL: +0.0990 (need <= -0.12) -> FAIL
- L4 - L (T=2), GSM8K gold NLL: +0.0065 (need <= -0.02) -> FAIL
- L4 - L (T=2), arithmetic gold NLL: +0.0624 (need <= -0.12) -> FAIL
- **L4 better than C1' (beats both seeds on both metrics): NO.**
- **More passes help (L4 beats L by the same margins): NO.**
- **No effect established.**

