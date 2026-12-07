# Loop LoRA pilot: 5M tokens of finemath-4plus, distill_1B, all 24 layers

Scopes in the pilot: **layer_block** (each full layer applied twice, in place) and **stack** (whole 24-layer stack applied twice). The layer_ffn scope was dropped. Pilot decides: (1) implementation correct, (2) nothing diverges, (3) gates open, (4) which scope gets a 100M-token run. **It does not decide whether looping works.**

Decision metrics: GSM8K gold-solution **NLL** (primary) and **KL** to the teacher (token-weighted over the 175,648 scored solution tokens; bootstrap over the 1,319 questions), then held-out finemath KL/ppl and FineWeb-Edu KL (forgetting). GSM8K accuracy is only a no-worse check and tie-breaker. Deltas: positive = better.

**Significance rule:** Δ must exceed 2 × max(paired question-SE, seed SD of the difference). Seed SDs come from seeds 0,1,2 (C1, C2-block, L-block); `~` = estimated as √2 × pooled single-run SD because that pair has no seed repeats.

## Table A: cost and absolute metrics (seed 0)

| run | new params | fwd GFLOP/tok | KV × | FLOP-matched k | final |gate| pass 2 | GSM8K NLL | GSM8K KL | GSM8K acc strict | GSM8K acc flex | finemath KL | finemath ppl | fineweb KL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| distill_1B (start) | 0 | 0.906 | 1.00 | 8.00 | – | 1.5954 | 0.9503 | 0.0053 | 0.0167 | – | – | – |
| C1 | 0 | 0.906 | 1.00 | 8.00 | – | 1.5114 | 0.8974 | 0.0091 | 0.0190 | – | – | – |
| C2-block | 49,176 | 1.711 | 2.00 | 18.67 | 0.099 | 1.5083 | 0.8930 | 0.0091 | 0.0205 | – | – | – |
| L-block | 5,947,416 | 1.723 | 2.00 | 18.82 | 0.095 | 1.5074 | 0.8923 | 0.0083 | 0.0190 | – | – | – |
| C2-stack | 1,049,601 | 1.713 | 2.00 | 18.69 | 0.017 | 1.5104 | 0.8964 | 0.0068 | 0.0144 | – | – | – |
| L-stack | 6,947,841 | 1.725 | 2.00 | 18.85 | 0.017 | 1.5109 | 0.8967 | 0.0091 | 0.0190 | – | – | – |
| C3-5.9M | 5,898,240 | 0.918 | 1.00 | 8.16 | – | 1.5145 | 0.9008 | 0.0061 | 0.0152 | – | – | – |
| C3-stack | 6,930,432 | 0.920 | 1.00 | 8.18 | – | 1.5095 | 0.8957 | 0.0106 | 0.0159 | – | – | – |

## Table S: seed repeats (mean ± SD over the available seeds; n = number of seeds)

| arm | n | GSM8K NLL | GSM8K KL | finemath KL | fineweb KL |
|---|---|---|---|---|---|
| C1 | 3 | 1.5161 ± 0.0049 | 0.8990 ± 0.0020 | – | – |
| C2-block | 3 | 1.5184 ± 0.0089 | 0.8998 ± 0.0059 | – | – |
| L-block | 3 | 1.5178 ± 0.0095 | 0.8992 ± 0.0062 | – | – |
| C3-5.9M | 1 | 1.5145 (n=1) | 0.9008 (n=1) | – | – |

## Noise analysis: seed-to-seed variation (GSM8K gold-solution metrics, token-weighted)

Within a seed every arm reads the identical sequence order (permutation depends only on the seed; seed 0 = the original file order); seeds differ only in order and in the init of new parameters (LoRA A, C3 rows). GPU non-determinism is included in the spread.

### NLL

**(a) per-seed values and per-seed paired differences** (positive = second arm better):

| quantity | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
|---|---|---|---|---|---|
| C1 value | 1.5114 | 1.5157 | 1.5212 | 1.5161 | 0.0049 |
| C2-block value | 1.5083 | 1.5219 | 1.5251 | 1.5184 | 0.0089 |
| L-block value | 1.5074 | 1.5201 | 1.5258 | 1.5178 | 0.0095 |
| C3-5.9M value | 1.5145 | – | – | 1.5145 | – |
| Δ C2-block vs C1  (C1 − C2-block) | +0.0031 | -0.0062 | -0.0039 | -0.0023 | 0.0049 |
| Δ L-block vs C1  (C1 − L-block) | +0.0040 | -0.0044 | -0.0046 | -0.0017 | 0.0049 |
| Δ L-block vs C2-block  (C2-block − L-block) | +0.0009 | +0.0018 | -0.0007 | +0.0007 | 0.0013 |
| Δ C3-5.9M vs C1  (C1 − C3-5.9M) | -0.0031 | – | – | -0.0031 | – |

**(b) pooled per-run SD across all arms:** 0.0080 (df = 6; arms with ≥2 seeds: C1, C2-block, L-block)

**(c) SD of the paired differences** (the noise that matters for a comparison; compare with √2 × pooled = 0.0114):

- C1 vs C2-block: 0.0049 (n = 3 seeds)
- C1 vs L-block: 0.0049 (n = 3 seeds)
- C2-block vs L-block: 0.0013 (n = 3 seeds)

### KL

**(a) per-seed values and per-seed paired differences** (positive = second arm better):

| quantity | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
|---|---|---|---|---|---|
| C1 value | 0.8974 | 0.8984 | 0.9013 | 0.8990 | 0.0020 |
| C2-block value | 0.8930 | 0.9028 | 0.9035 | 0.8998 | 0.0059 |
| L-block value | 0.8923 | 0.9009 | 0.9043 | 0.8992 | 0.0062 |
| C3-5.9M value | 0.9008 | – | – | 0.9008 | – |
| Δ C2-block vs C1  (C1 − C2-block) | +0.0044 | -0.0045 | -0.0022 | -0.0007 | 0.0046 |
| Δ L-block vs C1  (C1 − L-block) | +0.0050 | -0.0026 | -0.0030 | -0.0002 | 0.0045 |
| Δ L-block vs C2-block  (C2-block − L-block) | +0.0006 | +0.0019 | -0.0008 | +0.0005 | 0.0014 |
| Δ C3-5.9M vs C1  (C1 − C3-5.9M) | -0.0034 | – | – | -0.0034 | – |

**(b) pooled per-run SD across all arms:** 0.0051 (df = 6; arms with ≥2 seeds: C1, C2-block, L-block)

**(c) SD of the paired differences** (the noise that matters for a comparison; compare with √2 × pooled = 0.0072):

- C1 vs C2-block: 0.0046 (n = 3 seeds)
- C1 vs L-block: 0.0045 (n = 3 seeds)
- C2-block vs L-block: 0.0014 (n = 3 seeds)

The significance rule uses max(question SE, SD of this pair's differences, √2 × pooled per-run SD): no verdict rests on one SD from three runs. Also check that the per-seed differences above have the same sign in every seed.


## Table B: every arm vs C1 on GSM8K gold-solution NLL and KL

| arm | ΔNLL vs C1 | ΔKL vs C1 |
|---|---|---|
| C2-block | +0.0031 (q 0.0003, seed 0.0114) fail | +0.0044 (q 0.0003, seed 0.0072) fail |
| L-block | +0.0040 (q 0.0003, seed 0.0114) fail | +0.0050 (q 0.0003, seed 0.0072) fail |
| C2-stack | +0.0009 (q 0.0001, seed 0.0114~) fail | +0.0010 (q 0.0001, seed 0.0072~) fail |
| L-stack | +0.0005 (q 0.0002, seed 0.0114~) fail | +0.0007 (q 0.0001, seed 0.0072~) fail |
| C3-5.9M | -0.0031 (q 0.0002, seed 0.0114~) fail | -0.0034 (q 0.0001, seed 0.0072~) fail |
| C3-stack | +0.0019 (q 0.0002, seed 0.0114~) fail | +0.0017 (q 0.0002, seed 0.0072~) fail |

## Table R: the two questions per scope (GSM8K gold NLL and KL)

1. **Does the loop help?** C2 (loop, no LoRA) vs C1 (no loop). 2. **Does per-pass LoRA add anything?** L vs its C2 twin, and L vs the param-matched C3 (is it looping or just extra parameters?). An L arm **COUNTS** only if it also beats C1 and passes the accuracy no-worse check.

| scope | loop effect: C2 vs C1 (NLL) | (KL) | LoRA effect: L vs twin (NLL) | (KL) | L vs C3 (NLL) | (KL) | L vs C1 (NLL) | (KL) | accuracy check | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| block | +0.0031 (q 0.0003, seed 0.0114) fail | +0.0044 (q 0.0003, seed 0.0072) fail | +0.0009 (q 0.0000, seed 0.0114) fail | +0.0006 (q 0.0000, seed 0.0072) fail | +0.0071 (q 0.0003, seed 0.0114~) fail | +0.0084 (q 0.0003, seed 0.0072~) fail | +0.0040 (q 0.0003, seed 0.0114) fail | +0.0050 (q 0.0003, seed 0.0072) fail | ok | no gain over C1 beyond noise |
| stack | +0.0009 (q 0.0001, seed 0.0114~) fail | +0.0010 (q 0.0001, seed 0.0072~) fail | -0.0004 (q 0.0001, seed 0.0114~) fail | -0.0003 (q 0.0001, seed 0.0072~) fail | -0.0014 (q 0.0002, seed 0.0114~) fail | -0.0010 (q 0.0002, seed 0.0072~) fail | +0.0005 (q 0.0002, seed 0.0114~) fail | +0.0007 (q 0.0001, seed 0.0072~) fail | ok | no gain over C1 beyond noise |

The relevant result per scope is the loop effect (C2 vs C1). The LoRA's own contribution is small (per-pass LoRA output is about 1% of the base FFN output) and is judged against the noise floor above.

## Table C: secondary held-out sets vs C1 (finemath = domain gain, fineweb = forgetting; seed 0 only)

| arm | Δ finemath KL | Δ fineweb KL |
|---|---|---|
| C2-block | – | – |
| L-block | – | – |
| C2-stack | – | – |
| L-stack | – | – |
| C3-5.9M | – | – |
| C3-stack | – | – |

## C3-5.9M diagnostic: why is it worse than C1 on GSM8K gold although it starts identical?

C3-5.9M adds 80 untied FFN hidden units per layer (gate/up random with std matched to the layer's own gate_proj, down columns zero, so the function is identical at init) and trains them at lr 3e-4. On the TRAINING data it is not worse (final train loss 0.7548 vs C1 0.7569; C3-stack 0.7547); the gap is specific to the GSM8K gold set. Variants: the same run with new rows at the base lr 3e-5, with a different init (same data order), and with different seeds (data order + init).

| run | GSM8K NLL | GSM8K KL | ΔNLL vs C1 |
|---|---|---|---|
| C3-5.9M | 1.5145 | 0.9008 | -0.0031 (q 0.0002, seed 0.0114~) fail |

Measured facts: new down-projection columns end at rms 0.0021 (base down_proj rms 0.0041) in both C3 runs; the new rows carry only about 3-7% of the gradient norm, so global clipping does not distort the base update. Read the table above: if lr 3e-5 or other inits/seeds land back near C1, the C3 gap was run-to-run noise or the high lr on small-gradient rows (Adam amplifies noise there); if every variant stays worse, the widening itself hurts on this set.

## GSM8K accuracy: base rate and minimum detectable difference

- distill_1B strict: 0.0053 (7/1319); paired, n=1319, 95%: MDD ≤ 0.55 points (≤ 0.79 for 80% power), upper bound assuming independent errors.
- distill_1B flexible: 0.0167 (22/1319); paired, n=1319, 95%: MDD ≤ 0.98 points (≤ 1.40 for 80% power), upper bound assuming independent errors.
- Empirical (flexible, vs C1): C2-block: discordant 0.0212 → MDD 0.79 pts; L-block: discordant 0.0212 → MDD 0.79 pts; C2-stack: discordant 0.0076 → MDD 0.47 pts; L-stack: discordant 0.0106 → MDD 0.56 pts; C3-5.9M: discordant 0.0099 → MDD 0.54 pts; C3-stack: discordant 0.0091 → MDD 0.51 pts
- Δ accuracy vs C1 (points ± paired SE, positive = better): C2-block: flex +0.15 ± 0.40, strict +0.00 ± 0.30; L-block: flex +0.00 ± 0.40, strict -0.08 ± 0.31; C2-stack: flex -0.45 ± 0.24, strict -0.23 ± 0.17; L-stack: flex +0.00 ± 0.28, strict +0.00 ± 0.19; C3-5.9M: flex -0.38 ± 0.27, strict -0.30 ± 0.18; C3-stack: flex -0.30 ± 0.27, strict +0.15 ± 0.15

## FLOP-matched dense k (loops/counters.py, ctx 1024; the plan's C4 = k=16 is not in the pilot)

| run | k |
|---|---|
| C1 | 8.00 |
| C2-block | 18.67 |
| L-block | 18.82 |
| C2-stack | 18.69 |
| L-stack | 18.85 |
| C3-5.9M | 8.16 |
| C3-stack | 8.18 |

C3-5.9M = +80 FFN hidden units/layer = 5,898,240 params (L-block adds 5,947,416, so it has 0.8% fewer added params); C3-stack = +94 (matches L-stack). New C3 rows train at lr 3e-4. Parity note for later: a C4 k=16 control must have the same total distillation tokens as distill_1B (1B + 5M finemath tokens).

## Verdicts (one line per scope)

- **block**: no gain over C1 beyond noise; mean |gate| 0.095
- **stack**: gates stayed small (below the plan's 0.05 threshold); mean |gate| 0.017; no gain over C1 beyond noise

Recommendation for the 100M-token run: the scopes whose loop effect passes the rule above; if none pass, the pilot cannot rank them, which is not evidence that looping fails.

## Data and contamination

- training file: 4,980,736 tokens from HuggingFaceTB/finemath/finemath-4plus, docs 2,000,000-2,003,158 (earlier math pilots used 1,500,000-1,503,178), sha256 3cc04ff711b52963…
- GSM8K test 13-gram check (1319 questions): 1 of 3158 docs overlapped and were dropped (4 hits); hits in the packed training tokens after filtering: 0

## Plots

![loss](loss.png)

![gates](gates.png)
