# Matched healing of two expert selections (cp vs doacp): pre-registration

Written 2026-12-12, before any dense model of this study was built or anything was trained. Committed and pushed before
the first training run. Runner: `run_all.sh`. Tables and verdict: `scripts/collect_selection_heal.py`.

## Question
Does the dense k=8 model built from the `cp` selection **end better** after 100M tokens of healing than the one built
from `doacp` (the paper's choice, our current student)? Everything except the selection is the same.

## What had been seen
The selection comparison (`results/selection_compare_20261212T123027Z`), starting points only, one calibration each:
- KL to teacher, all kept experts at weight 1/k (= the dense model before healing), cp / doacp:
  GSM8K gold 6.22 / 8.46, finemath 6.16 / 7.44, FineWeb-Edu 6.30 / 6.07.
- The same runs recorded **NLL**, including the primary metric: GSM8K gold NLL cp 6.86, doacp 9.10
  (finemath 7.61 / 8.90, FineWeb-Edu 8.41 / 8.18). So **cp's head start of 2.24 nats on the primary metric was seen
  before this rule was written.**
- Routing slot shares and the pruned-teacher (router weights) KL / NLL.

For doacp only: earlier evaluations of its 0-token model (`results/reasoning_eval`, dense benchmarks) and of its healed
versions (distill_200M, distill_1B). No healed cp model has ever existed.

The noise floors below were chosen knowing the C1' seed differences of the core loop (GSM8K gold NLL 0.046, 0.014,
0.006, 0.003, 0.0002 at 20M to 100M; FineWeb-Edu KL about 0.008 to 0.003).

## Starting points
`compress/moe_to_dense.py`, stats `models/granite_calib_stats.pt`, k = 8, `--method do-acp` / `cp`. The written
selection must equal `selection_compare_*/{doacp,cp}/selection.json` (ordered), and the rebuilt doacp must equal
`models/granite-1b-dense-doacp-k8` tensor by tensor. If either fails, nothing is trained.

## Healing
- Data: FineWeb-Edu sample-10BT from doc 1,100,000, 97,632 x 1024 = 99,975,168 tokens (3051 optimizer steps), GSM8K-test
  13-gram filtered, one pre-tokenised file. Calibration used docs from 0 (about the first 1,000), stage 1 consumed docs
  up to 1,009,252, held-out sets start at doc 5,000,000.
- Settings: `models/distill_1B/train_args.json` (KL 0.9, CE 0.1, hidden 0.5 every 6, T 1, LR 3e-5 cosine to 0.1x,
  warmup 100, wd 0, clip 1, micro 2 x accum 16, seq 1024, bf16, save_every 200).
  Changed: student, out, tokens, data file (instead of streaming), snapshots.
- Runs: doacp s0, cp s0, doacp s1, cp s1. s0 reads the file in order. s1 reads a fixed permutation of the same
  sequences (permutation seed 1). `--seed 0` everywhere, so only the data order differs between s0 and s1
  (attention dropout 0.1 is active in training, as in stage 1).
- Snapshots every 10M; 20M, 50M and 100M are evaluated.

## Primary measure
GSM8K gold-solution NLL (nats/token, token-weighted, `eval_kl.py`) at 100M. Reasons: it is the maths-solution metric
closest to the project target; unlike A, V and the accuracy tasks it is not expected to sit at a floor for a healed
dense k=8 model (distill_1B: A = 1.7%); it is paired per question; the healing data is filtered against it.
This is not CLAUDE.md's project main metric (A, V), which is reported below as secondary.

## Rule
For each metric: mean = mean over a selection's two seeds; diff = |s1 - s0| of a selection; d = the larger of the two
selections' diffs. Delta = mean(cp) - mean(doacp) (negative = cp better).

**"cp ends better"** needs all of:
1. Delta(GSM8K NLL) < -max(2 d, 0.02);
2. both cp seeds below both doacp seeds;
3. the paired bootstrap 95% CI over GSM8K questions of Delta (seed-averaged per question) lies below 0;
4. FineWeb-Edu non-inferiority: Delta(FineWeb-Edu KL) <= max(2 d_web, 0.01).

**"doacp ends better"**: the mirror image of 1-4.
**"mixed"**: 1-3 hold in one direction but 4 fails for that selection.
**Otherwise: no difference established.**

The floors (0.02, 0.01) are there because two seeds can agree closely by chance. The bootstrap is item-level only and
does not contain training noise. If a cp s1 run is missing, cp s0 stands for the cp mean, d is the doacp diff, and
this is stated next to the verdict. If doacp s1 or either s0 run is missing, there is no verdict.

"Ends better" is not "heals faster": cp starts ahead.

## Descriptive additions (cannot change a verdict)
- **Primary gap over healing:** Delta(GSM8K gold NLL) at 0, 20M, 50M and 100M, both seeds shown. **A gap that shrinks
  with tokens means the 100M verdict may not hold for longer healing.** Snapshots are points on a 100M LR schedule, not
  finished shorter runs.
- **Share of the starting gap retained,** per measure, on seed means: (cp - doacp at 100M) / (cp - doacp at 0 tokens).
  1 = unchanged, 0 = closed, negative = order flipped, above 1 = grew; n/a without a starting gap. Both gaps are printed
  with it, because a small starting gap (measures at a floor) makes the ratio unstable.

## Secondary (reported, cannot change the verdict)
- finemath KL, FineWeb-Edu KL at 20M / 50M.
- lm_eval arithmetic: A (1dc, 2dm, 4da, 5ds), mean of the 10 subtasks, gold-answer NLL; asdiv_spaced.
- Variable chains (V) and multi-number addition (CLAUDE.md runs them on every checkpoint).
- babi_qa1, babi_qa2, boolean_expressions, arc_challenge, piqa, babi_qa3: balanced accuracy and accuracy, protocol of
  `results/depth_transfer_eval`; teacher and math_distill_100M reused from the screening runs.
No tests or verdicts on these: means per selection, both seeds shown.
