# MoE -> Dense -> Loop -> Memory

Compress a Mixture-of-Experts model into a small dense model, then try to win back arithmetic and multi-step
reasoning by spending extra *compute* (repeating layers) instead of extra parameters.

Teacher: `ibm-granite/granite-3.1-1b-a400m-base` (MoE, 32 experts, top-8).

| stage | what | status |
|---|---|---|
| 1. Compress | MoE -> dense (k=8 experts concatenated into one FFN), then forward-KL distillation from the frozen teacher | done |
| 1b. Math-distilled base | `distill_1B` -> `math_distill_100M`: ~100M finemath-4plus tokens, the starting point of the loop stage | done |
| 2. Loop | repeat the middle layers 8-15 T times, no new parameters (the *core loop*) | two experiments done, see below |
| 3. Memory | a memory mechanism, expected to help knowledge more than reasoning | not started (`memory/` is an empty package) |

**The code of the earlier loop mechanisms (gated FFN loop, per-pass LoRA, FFN widening control, whole-stack loop,
their pilot runner, analysis and tests) was removed in the cleanup of December 2026. It is preserved at the git tag
`loops-before-cleanup`:** `git checkout loops-before-cleanup`. Their result folders under `results/` are kept.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # makes compress/ loops/ memory/ importable (the scripts rely on it)
```

Large local files are git-ignored: `models/` (checkpoints), `data/` (token files: the 100M finemath training file and
the held-out sets `heldout_finemath_ids.pt`, `heldout_fineweb_ids.pt`), `CLAUDE.md`, and everything under `results/`
except configs, metrics, reports and plots.

## Experiments

Each runner is a shell script with named stages (`bash scripts/<runner>.sh <stage>`; the header of the script lists
them). Every run writes its resolved config, environment and metrics under `results/`.

### 1. Compression and distillation (stage 1)

- **Runner:** `compress/calibrate_experts.py` (expert statistics) -> `compress/moe_to_dense.py` (DO-ACP expert selection,
  pure pruning, concatenation into one FFN, down_proj x 1/k) -> `compress/distill.py` (forward-KL logit distillation on
  FineWeb-Edu). Method after Kim et al., arXiv:2605.28207.
- **Checkpoints:** `models/granite-1b-dense-doacp-k8` (before distillation), `models/distill_1B`. The name is the
  number of distillation *tokens* (200M / 1B), not parameters: the student has ~428M parameters (k=8, d_ff=4096).
- **Results:** `results/reasoning_eval/REPORT.md` (before/after compression), `results/distill_*_*`, `results/dense_doacp_k8_*`.
- **Headline:** the compressed student loses nearly all arithmetic. Teacher vs `distill_1B`: arithmetic subtasks
  1dc/2dm/4da/5ds mean 64.0% vs 1.7%; GSM8K (5-shot) 20.8% vs 0.5% strict. Variable-chain accuracy at depth >= 2 is 13.2%
  for the teacher, below the 25% floor of the task, so it cannot show a recovery of the teacher.

### 2. Math-distilled base (stage 1b)

- **Runner:** `bash scripts/run_math_distill.sh preflight|data|train|eval|collect|all`; data builder
  `scripts/build_finemath_data.py` (GSM8K-test 13-gram filtered).
- **Results:** `results/math_distill/RESULTS.md`; model `models/math_distill_100M` (snapshots every 20M tokens).
- **Headline:** 100M tokens of finemath distillation raise arithmetic A from 1.7% to 3.4% (teacher 64.0%); the
  variable-chain metric V does not improve (18.7% -> 11.7%).
- **Pre-registered main metric** (2026-11-29): A = mean accuracy over lm_eval `arithmetic` 1dc, 2dm, 4da, 5ds (5-shot);
  V = mean chain accuracy over depths 2-6; combined = (A+V)/2. Always read chains against their 25% floor.

### 3. Loop pilot: gated / LoRA / widen / stack mechanisms (removed)

- **Runner and code:** removed; see tag `loops-before-cleanup` (`scripts/run_loop_pilot.py`, `docs/loop_stage_plan.md`).
- **Results:** `results/loop_lora_pilot/REPORT.md` (plus the earlier GSM8K-evaluated runs `results/loop_pilot_*` and
  `results/loop_gated_*`).
- **Headline:** a 5M-token pilot from `distill_1B`; per-scope verdicts: block and stack scopes gave **no gain over C1
  beyond noise**; the stack scope's gates stayed below the plan's 0.05 threshold. The pilot's own report states that this cannot rank the mechanisms and is
  not evidence that looping fails.

### 4. Plain core loop on math_distill_100M

- **Mechanism:** layers 0-7 once, layers 8-15 repeated T times in sequence with a fresh KV slot per pass, layers
  16-23 once. No new parameters; T=1 is bit-identical to the student.
- **Runner:** `bash scripts/run_core_loop.sh <stage>` (diagnostics, s1-prep, s1-eval, data, smoke, train-C1, train-L,
  eval-*, collect); `scripts/make_core_loop_ckpts.py`, `scripts/core_loop_diagnostics.py`, `scripts/collect_core_loop.py`.
- **Results:** `results/core_loop/RESULTS.md` (rules pre-registered in the file).
- **Headline:** with no extra training the loop only hurts (every metric worsens as T grows). Trained for 100M tokens
  against a no-loop control with the same data, L (T=2) is better on every continuous metric, but **fails** its
  pre-registered threshold (GSM8K gold NLL -0.0148, need <= -0.02). L4 (T=4) fails its rule too: **no effect
  established**. Caveats: no FLOP-matched dense control (T=2 costs 1.30x FLOPs/token).

### 5. Reasoning-depth loops

- **Question:** with supervised depth-graded data, does a looped model reach deeper (and unseen) depths than the same
  model without a loop? Arms C1, L2, L4, L-rand (T sampled from {2,3,4} per step, evaluated at T=3), 2 seeds each, from
  `math_distill_100M`, 39,976,960 tokens (half finemath distillation, half supervised variable chains and ProofWriter).
- **Runner:** `bash scripts/run_depth.sh preflight|eval-data|calibrate|calib-report|train-data|smoke|train|eval|gate|tsweep|main-metric|collect`
  (`ARM=C1|L2|L4|Lrand SEED=0|1`); `scripts/build_depth_data.py`, `scripts/eval_depth.py`, `scripts/collect_depth.py`,
  shared code in `loops/depth.py` and `loops/reasoning.py`.
- **Results:** `results/depth_loops/RESULTS.md`; the rule is `results/depth_loops/PREREG.md` (with its two dated
  amendments); calibration in `results/depth_loops/CALIBRATION.md`.
- **Headline (chains, the decisive task):** **L4 helps, L-rand helps, L2 no effect established.** Accuracy gain over C1
  on the unseen depths 5-8 (pooled): L2 +5.83, L4 +11.62, L-rand +21.88 percentage points, with no loss at the deepest
  trained depth. ProofWriter is non-decisive (C1 already saturated). Arithmetic is unchanged (A = 3.2-3.6% in all runs).
- **Caveats:** no FLOP-matched dense control, so this is an advantage over the no-loop model, not over a dense model of
  equal compute (FLOPs/token vs C1: 1.30x for T=2, 1.59x for T=3, 1.89x for T=4); FineWeb-Edu KL is worse than C1 for
  L4 and L-rand (forgetting flag); chains are trained on, so V is not held out for these runs.

## Evaluation harness

```bash
# create a runnable config from a template (written to configs/generated/, git-ignored)
python scripts/make_config.py --list
python scripts/make_config.py reasoning --size quick --name baseline_reasoning_quick
python scripts/run_eval.py --config configs/generated/baseline_reasoning_quick.yaml --dry-run   # resolved config only
python scripts/run_eval.py --config configs/generated/baseline_reasoning_quick.yaml

python scripts/summarize_results.py results/            # compare runs side by side
python scripts/plot_results.py --help                   # bar charts of any runs
```

CLI flags (`--model`, `--tasks`, `--limit`, ...) override the YAML. Any run with `--limit > 0` is a debugging run; its
metrics are not comparable. Looped checkpoints are loaded as looped; `run_eval.py` asserts the class and runs
`loops.verify.verify_looped` (training-side rebuild, passes=1 equals the student, loop not dead) before evaluating.
Use the task `asdiv_spaced` (`configs/lm_eval_tasks/`), not upstream `asdiv`, whose answer scoring gives 0% for every model
with this tokenizer.

Templates in `configs/templates/` (`knowledge.yaml`, `reasoning.yaml`) hold the task lists and size presets
(`quick` / `medium` / `full`); `make_config.py` fills in name and overrides (`--model`, `--set key=value`).

## Layout

```
compress/   MoE -> dense: calibrate_experts, moe_to_dense (+ selection, convert), distill
loops/      core loop: config, modeling (LoopedGraniteModel, set_passes), convert, verify, counters
            (FLOP ratio), depth + reasoning (depth-experiment data formats, chain generator, scoring), data, evalkit
memory/     stage 3 (not started)
scripts/    runners (run_math_distill.sh, run_core_loop.sh, run_depth.sh), train_loop.py, evaluation CLIs
            (run_eval, eval_kl, eval_depth, run_reasoning_eval), data builders (build_finemath_data, build_depth_data,
            gen_reasoning_data), collectors, check_logits.py (refactoring safety net, see below)
configs/    templates/ (committed), generated/ (git-ignored), lm_eval_tasks/, math_distill/
tests/      CPU tests on tiny random models
models/     checkpoints (git-ignored)      data/   token files (git-ignored)
results/    one folder per run or experiment: config, metrics, reports, plots
```

## Tests and safety net

```bash
.venv/bin/python tests/test_core_loop.py
PYTHONPATH=scripts .venv/bin/python tests/test_depth.py          # also test_routing_diag.py; pytest works too
.venv/bin/python tests/test_distill_snapshot.py
```

`scripts/check_logits.py save|check` stores / compares the logits of every final depth model (T=1..4 for the loop
arms) at a fixed batch on CPU in fp32. Refactorings must keep it bit-identical.

## Conventions

- A loop only "helps" if it beats the no-loop control trained on the same tokens; thresholds are written down before
  any checkpoint is evaluated (`PREREG.md`, the pre-registration blocks in `results/*/RESULTS.md`).
- Never train on the GSM8K test split; any extra data goes to all arms, controls included.
- Every loop mechanism must reproduce the student's logits exactly at T=1, give the same output with and without the KV
  cache, and be evaluated as looped (class asserted).
- Compare runs with the paired bootstrap where per-item data exist, not per-model standard errors.
