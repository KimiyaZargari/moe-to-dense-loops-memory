# Loops for reasoning depth: pre-registration

Written 2026-12-06, before any data of this experiment was built and before any run.

## Arms
From `models/math_distill_100M`, identical data and token count: **C1** (no loop), **L2** and **L4** (layers 8-15,
T = 2 / 4), **L-rand** (T uniform in {2, 3, 4} per optimizer step; evaluated at T = 3). Seeds 0 and 1 (data order only;
L-rand's T draws also depend on the seed). If time is short, L2 is dropped; L-rand stays.

Data: 80% finemath distillation, 20% supervised task sequences (chains depths 1-4; ProofWriter QDep 0-2), unless a
trained depth gets < 20,000 examples; then the task share is raised **before any training** and recorded below.

Evaluation of trained arms: zero-shot, in the training format.

## Decision rule
Per task (chains, ProofWriter) and per loop arm, at the final checkpoint, with the arm at its evaluation T:

- **D** = accuracy at the deepest trained depth (chains 4; ProofWriter 2)
- **O** = accuracy over all items of the out-of-distribution depths **pooled** (chains 5-8; ProofWriter 3-5), not the
  mean of the per-depth accuracies
- gain = mean over the arm's two seeds - mean over C1's two seeds

**The arm helps on that task only if ALL of the following hold:**
1. gain(D) > 2 x |C1 seed 1 - C1 seed 0| on D, **and** gain(O) > 2 x the same difference on O;
2. **both seeds of the arm beat both C1 seeds** on D **and** on O (strictly);
3. the paired bootstrap 95% CI of each gain (over items; seed-averaged correctness; O resampled over the pooled
   items) lies above 0;
4. the arm is above the floor by 2 SE on D and on O. Chains: 25%. ProofWriter, per depth: the higher of the best
   surface heuristic and a bag-of-words logistic regression (theory + statement, fitted on the train split), both
   computed on the evaluation items by `scripts/build_depth_data.py eval`. The floor of O is the item-weighted mean of
   the per-depth floors. If the bag-of-words accuracy exceeds 65% at a trained or OOD depth, the user is told before
   training.

Otherwise: **no effect established**. With a missing seed there is no verdict.

## Learnability gate
After C1 seed 0: if it is not above the floor by 2 SE at the deepest trained depth on **both** tasks, stop before the
other runs and revisit the budget or format.

## Descriptive only (cannot change a verdict)
Test-time T sweep (1-8), L-rand vs L4, snapshots, arithmetic A, asdiv_spaced, finemath / fineweb KL. Forgetting is
flagged if an arm's mean KL is worse than C1's by more than 2 x the C1 seed difference.

## Known limits
No FLOP-matched dense control (C4): T = 2 costs about 1.3x and T = 4 about 1.9x per token. Chains are trained on here,
so V of the project notes main metric is not a held-out measure for these runs.

## Changes after this date
2026-12-07, before any data file of record or any run: O pools items; the ProofWriter floor includes the bag-of-words
check. Found while checking the data code (2026-12-06, no model run); decisions:
- ProofWriter True/False balanced by label only has surface-heuristic floors of 93-98% at every depth, so criterion 4
  could hardly be met. Option `PW_BALANCE=strict` (balance within statement-negation x theory-negation) gives floors
  of 52-56% at depths 1-5 (depth 0 stays 98%: verbatim lookup), with only 86 test items at depth 4 and 274 at depth 5.
  Choice: strict (2026-12-07). Floor also includes bag-of-words: 55.8-62.0% at depths 1-5.
- At a 20% task share, 6 of 7 trained depths get < 20,000 examples. Share chosen: 0.5 within 39,976,960 tokens (2026-12-07): 19,520 task +
  19,520 finemath sequences. All trained depths >= 21,691 examples; ProofWriter depth 2 has 7,117 distinct questions
  (about 3 repeats).
2026-12-07: wording only — reference to the project notes file renamed; rules unchanged; pre-edit SHA-256 3c4e6fd9c32ae6d545dbbd3c09dfceefdd286142cb4366abf064ac38162e3737, modified 2026-12-07 11:14:02.

2026-12-07 13:06 CET: amendment after C1 seed 0 only (no loop-arm results seen). Reason: C1 s0 reaches 99.6% (chains, D) and 96.6% (ProofWriter, D), so a gain on D is not measurable. New rule per task and arm: (a) D non-inferiority — mean over the arm's seeds ≥ mean over C1's seeds − 1.0 pp; (b) O as originally specified: gain > 2× |C1 s1 − C1 s0|, paired bootstrap 95% CI excludes 0, both arm seeds beat both C1 seeds, above the floor by 2 SE.

2026-12-07 13:12 CET: second amendment, made after seeing C1 seed 0's out-of-distribution results (control data only; no loop-arm evaluation existed). Follows the first amendment, commit 4c94dc0. Primary verdict: **chains only**, with the D (non-inferiority) and O (gain) rules unchanged from 4c94dc0. ProofWriter: **descriptive only**, because C1 is saturated (96.7% pooled O, 28 errors / 860, no decline with depth); its verdicts under both the original and the amended rule are still computed and reported, labelled non-decisive. Secondary reporting (not decisive): chains per-depth accuracy curve, depths 5-8, for every arm.

2026-12-07 13:18 CET: disclosure, qualifying "no loop-arm results seen" above. L4 seed 0 training output was read once, at 12:51 CET, before commits 4c94dc0 and c415129: steps 160-190 of train_depth_L4_s0.log and the step-190 record of models/depth_L4_s0/train_log.jsonl. These hold training-batch statistics only (loss, KL, CE, task CE, gradient norm, learning rate, residual-norm diagnostics, throughput, memory): no validation loss or accuracy. No loop-arm evaluation existed. Later reads (13:07 to 13:18) extracted only the step counter. This covers reads made while preparing the amendments; the training terminal also prints these values as it runs.
