# Reasoning diagnostic: before / after compression

Evaluation only, no training. Models are scored with bfloat16 weights, batched with left padding (explicit position_ids), greedy decoding. Data: `results/reasoning_eval/data/` (seed 20261129, sha256 in `MANIFEST.json`), 500 items per depth / n, 5-shot with same-depth examples drawn from a disjoint pool.

## Caveats up front

- **Models evaluated:** teacher (granite-3.1-1b-a400m), k8 dense, 0 tok, distill_1B. **distill_200M is dropped from all evaluations**: its weights no longer exist (`models/distill_200M/` is gone, only the training log remains) and it is not retrained. The distill_1B run directory has no intermediate checkpoints to use as a middle point: it contains only the final `model.safetensors`, `train_log.jsonl` and `train_args.json` (training keeps a single `train_state.pt` that is overwritten each save and deleted when training finishes). So the comparison is teacher vs k8 (0 tokens) vs distill_1B. Old distill_200M benchmark numbers are kept in a separate table below, from earlier runs.

- **svamp** is not a task in the installed lm_eval (0.4.13), so it is skipped. `arithmetic` (all 10 subtasks) and `asdiv` were run, **5-shot** (my choice, not specified; the lm_eval tasks otherwise default to 0-shot). Upstream `asdiv` has a target-space scoring bug (0.0% for every model); the corrected `asdiv_spaced` task is reported instead (see the lm_eval section).

- bfloat16 near-ties: when a model is close to indifferent, bf16 rounding makes the argmax depend on the batch composition (padding). In a 16-item check, float32 gave identical single/batched predictions, bf16 flipped a few. This adds noise of order a few points to near-floor cells; it does not bias them.

- The format puts `=?` into a single BPE token (the tokenizer merges them). This is inherent to the specified prompt format and is the same in shots and test items.

## Method (the three confirmations)

### 1. Data layout and heuristic floors

Layout (Saunshi-style): literal block (the 4 literal statements in uniformly random order), reference block (all reference statements in a uniformly random topological order), then the query. 1 main chain + 3 distractor chains, **all exactly depth+1 statements long**, distinct literals, names from a 52-letter pool. Same generator for test items and the few-shot pool; no rejection filter. Exact solver agrees with stored answers on 100% of items (all depths, all addition n, all shots).

Heuristics on **20,000 fresh samples per depth** (same generator, seed 777), accuracy %; the criterion was 25 ± 1 for depths 1–6:

```
FRESH samples (20000/depth, seed 777, same generator + filter): heuristic accuracy %, 25 +- 1 required for depth>=1
1 | random_li=25.00 first_lit=25.09 last_lite=25.25 nearest_t=25.25 most_freq=25.00  ok
2 | random_li=25.00 first_lit=25.31 last_lite=24.32 nearest_t=24.32 most_freq=25.00  ok
3 | random_li=25.00 first_lit=24.69 last_lite=25.57 nearest_t=25.57 most_freq=25.00  ok
4 | random_li=25.00 first_lit=24.98 last_lite=24.73 nearest_t=24.73 most_freq=25.00  ok
5 | random_li=25.00 first_lit=24.71 last_lite=25.14 nearest_t=25.14 most_freq=25.00  ok
6 | random_li=25.00 first_lit=24.52 last_lite=25.02 nearest_t=25.02 most_freq=25.00  ok
FRESH CHECK PASSED
```

**Floors recorded under the stopping rule:** none needed, all heuristics within 25 ± 1% at depths 1–6, so the effective floor is 25% at every depth 1–6.

The same heuristics on the 500-item test files (columns: solver, random, first, last, nearest, most-frequent, best); deviations from 25 here are sampling noise (SE ≈ 2 points):

```
0 | 500 | 100.0% | 25.0 | 25.8 | 28.6 | 100.0 | 25.0 | nearest_to_query_stmt 100.0%
1 | 500 | 100.0% | 25.0 | 24.6 | 25.0 | 25.0 | 25.0 | random_literal 25.0%
2 | 500 | 100.0% | 25.0 | 22.6 | 24.8 | 24.8 | 25.0 | random_literal 25.0%
3 | 500 | 100.0% | 25.0 | 26.8 | 21.8 | 21.8 | 25.0 | first_literal 26.8%
4 | 500 | 100.0% | 25.0 | 30.0 | 22.8 | 22.8 | 25.0 | first_literal 30.0%
5 | 500 | 100.0% | 25.0 | 23.8 | 27.0 | 27.0 | 25.0 | last_literal 27.0%
6 | 500 | 100.0% | 25.0 | 26.8 | 22.2 | 22.2 | 25.0 | first_literal 26.8%
```

Depth 0 is a retrieval sanity check (nearest-literal heuristic = 100%), not a reasoning level. Tokenisation: `' d'` = token 225 + digit ids 34–43; shot and gold answer tokens identical and prefix tokenisation-stable in 36,000/36,000 checks.

### 2. Kept logit positions for the gold-answer NLL

Forward passes use `logits_to_keep = max(len(gold_tokens)) + 1` over the batch, where gold tokens = [space token 225] + one token per answer digit, so the last `n_kept` positions contain the position that predicts every gold token (including the one before the space token). `run_reasoning_eval.py` asserts `n_kept >= max(len(gold_tokens)) + 1` for every batch. Teacher forcing over the full vocabulary softmax; NLL = sum over all gold tokens.

**Note (2026-12-07):** `scripts/verify_kept_positions.py` was not preserved. Its output (the table below and `verify_kept_positions.json`) is kept for reference only.

Verification (`scripts/verify_kept_positions.py`, ibm-granite/granite-3.1-1b-a400m-base, first items of every level): n_kept vs gold tokens, and max |NLL(kept) − NLL(full logits)|:

| level | max gold tokens | n_kept | max abs NLL diff |
|---|---|---|---|
| varassign_depth0 | 2 | 3 | 0 |
| varassign_depth1 | 2 | 3 | 0 |
| varassign_depth2 | 2 | 3 | 0 |
| varassign_depth3 | 2 | 3 | 0 |
| varassign_depth4 | 2 | 3 | 0 |
| varassign_depth5 | 2 | 3 | 0 |
| varassign_depth6 | 2 | 3 | 0 |
| addition_n2 | 5 | 6 | 0 |
| addition_n3 | 5 | 6 | 0 |
| addition_n4 | 5 | 6 | 0 |
| addition_n6 | 5 | 6 | 0 |
| addition_n8 | 5 | 6 | 0 |

### 3. lm_eval settings

Resolved config of the new arithmetic/asdiv runs (`results/reasoning_eval/lm_eval/*/config.yaml`), identical across models except `model`: tasks = [{'name': 'arithmetic', 'num_fewshot': 5, 'limit': None}, {'name': 'asdiv', 'num_fewshot': 5, 'limit': None}], limit = None (full sets), dtype = bfloat16, batch_size = 16, max_length = 4096, device = cuda, seed = 0, log_samples = True.

Differences from the earlier baseline / k8 / distill_1B configs (which produced the GSM8K numbers):

| setting | earlier GSM8K runs | new runs |
|---|---|---|
| dtype | float16 | bfloat16 |
| batch_size | 4 | 16 |
| device | cuda | cuda |
| max_length | 4096 | 4096 |
| seed | 0 | 0 |
| limit | None | None |
| tasks / few-shot | gsm8k 5-shot (+ hellaswag 10, winogrande 5) | arithmetic 5-shot, asdiv 5-shot |

**The GSM8K numbers below are the earlier fp16, batch-size-4 runs. GSM8K was not re-run, so there are no new GSM8K numbers, and they are not compared against anything from the bf16 runs.** (bf16 vs fp16 and batch size can change greedy generations slightly.)

## Variable assignment

Primary metric: argmax over digit ids 34–43 after appending token 225. Accuracy % ± SE. Uniform chance 10%; effective floor (best heuristic) 25% at depths 1–6.

| model | depth 0 (retrieval) | depth 1 | depth 2 | depth 3 | depth 4 | depth 5 | depth 6 |
|---|---|---|---|---|---|---|---|
| teacher (granite-3.1-1b-a400m) | 34.2 ± 2.1 | 23.2 ± 1.9 | 17.6 ± 1.7 | 14.8 ± 1.6 | 13.2 ± 1.5 | 10.0 ± 1.3 | 10.6 ± 1.4 |
| k8 dense, 0 tok | 8.6 ± 1.3 | 8.4 ± 1.2 | 9.6 ± 1.3 | 10.2 ± 1.4 | 10.0 ± 1.3 | 7.6 ± 1.2 | 11.2 ± 1.4 |
| distill_1B | 39.6 ± 2.2 | 20.6 ± 1.8 | 18.8 ± 1.7 | 21.2 ± 1.8 | 18.6 ± 1.7 | 19.2 ± 1.8 | 15.8 ± 1.6 |
| *uniform chance* | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 |
| *effective floor* | 25.0† | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 |

† at depth 0 the nearest-literal heuristic gets 100%; the 25% is the random-literal baseline.

**Secondary: greedy exact match**

| model | depth 0 (retrieval) | depth 1 | depth 2 | depth 3 | depth 4 | depth 5 | depth 6 |
|---|---|---|---|---|---|---|---|
| teacher (granite-3.1-1b-a400m) | 35.0 ± 2.1 | 23.6 ± 1.9 | 17.6 ± 1.7 | 14.4 ± 1.6 | 12.4 ± 1.5 | 10.0 ± 1.3 | 9.4 ± 1.3 |
| k8 dense, 0 tok | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| distill_1B | 39.6 ± 2.2 | 20.6 ± 1.8 | 19.4 ± 1.8 | 20.8 ± 1.8 | 18.0 ± 1.7 | 17.8 ± 1.7 | 14.4 ± 1.6 |

**Summed gold-answer NLL** (nats, mean ± SE over items; includes the space token; uniform over 10 digits ≈ 2.30 + the space-token cost)

| model | depth 0 (retrieval) | depth 1 | depth 2 | depth 3 | depth 4 | depth 5 | depth 6 |
|---|---|---|---|---|---|---|---|
| teacher (granite-3.1-1b-a400m) | 1.87 ± 0.04 | 2.12 ± 0.03 | 2.30 ± 0.03 | 2.38 ± 0.03 | 2.51 ± 0.04 | 2.51 ± 0.03 | 2.53 ± 0.04 |
| k8 dense, 0 tok | 18.07 ± 0.05 | 17.44 ± 0.06 | 16.77 ± 0.05 | 16.74 ± 0.05 | 16.43 ± 0.05 | 16.41 ± 0.04 | 16.21 ± 0.04 |
| distill_1B | 1.79 ± 0.03 | 2.25 ± 0.03 | 2.30 ± 0.03 | 2.30 ± 0.03 | 2.40 ± 0.04 | 2.44 ± 0.04 | 2.45 ± 0.03 |

![](varassign_acc_vs_depth.png)

## Multi-number addition

Greedy exact match, accuracy % ± SE. Chance ≈ 1/(999n+1) ≈ 0.

| model | n=2 | n=3 | n=4 | n=6 | n=8 |
|---|---|---|---|---|---|
| teacher (granite-3.1-1b-a400m) | 94.0 ± 1.1 | 83.2 ± 1.7 | 55.6 ± 2.2 | 9.2 ± 1.3 | 0.0 ± 0.0 |
| k8 dense, 0 tok | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| distill_1B | 0.0 ± 0.0 | 0.2 ± 0.2 | 0.2 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| *chance* | 0.05 | 0.03 | 0.03 | 0.02 | 0.01 |

**Summed gold-answer NLL** (nats)

| model | n=2 | n=3 | n=4 | n=6 | n=8 |
|---|---|---|---|---|---|
| teacher (granite-3.1-1b-a400m) | 0.17 ± 0.03 | 0.49 ± 0.04 | 1.46 ± 0.06 | 5.14 ± 0.07 | 8.10 ± 0.04 |
| k8 dense, 0 tok | 46.01 ± 0.21 | 49.27 ± 0.19 | 50.10 ± 0.16 | 51.59 ± 0.14 | 52.22 ± 0.15 |
| distill_1B | 7.70 ± 0.05 | 8.18 ± 0.06 | 8.38 ± 0.06 | 8.62 ± 0.05 | 8.71 ± 0.04 |

![](addition_acc_vs_n.png)

## lm_eval: arithmetic, asdiv (5-shot, full sets) and GSM8K (existing numbers)

| model | arithmetic_1dc | arithmetic_2da | arithmetic_2dm | arithmetic_2ds | arithmetic_3da | arithmetic_3ds | arithmetic_4da | arithmetic_4ds | arithmetic_5da | arithmetic_5ds | asdiv | asdiv_spaced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| teacher (granite-3.1-1b-a400m) | 50.4 ± 1.1 | 99.0 ± 0.2 | 45.0 ± 1.1 | 86.1 ± 0.8 | 97.7 ± 0.3 | 88.7 ± 0.7 | 92.0 ± 0.6 | 81.5 ± 0.9 | 80.8 ± 0.9 | 68.6 ± 1.0 | 0.0 ± 0.0‡ | 38.8 ± 1.0 |
| k8 dense, 0 tok | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0‡ | 0.0 ± 0.0 |
| distill_1B | 4.3 ± 0.5 | 0.9 ± 0.2 | 2.4 ± 0.3 | 1.9 ± 0.3 | 0.1 ± 0.1 | 0.4 ± 0.1 | 0.0 ± 0.0 | 0.1 ± 0.1 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0‡ | 4.2 ± 0.4 |

**‡ `asdiv` (upstream task): 0% by construction for Granite's tokenizer; the corrected `asdiv_spaced` task is reported instead.** Granite's tokenizer encodes a space before a number as its own token (`' 9'` → `['Ġ', '9']`, ids 225 + digit). In lm_eval 0.4.13 the upstream asdiv task scores the gold answer as a log-likelihood continuation *without* that leading space: the context ends in `Answer:` and the scored continuation is the bare `9` (`target_delimiter` is applied only between question and answer of the few-shot examples, not to the scored target; see `samples_asdiv.jsonl`). After `Answer:` the model's top-1 token is the space token (log-prob −0.04 … −0.2 on the five samples I inspected, vs −2.6 … −6.2 for the first digit), so the scored target can never be the greedy continuation and `acc` is 0 even for the teacher. **Fix** (`configs/lm_eval_tasks/asdiv_spaced.yaml`, run with `scripts/run_lm_extra_task.py`, 5-shot, bf16, full 2305 items): `target_delimiter: ""` and `doc_to_target: "{{' ' + answer.split(' (')[0]}}"`, i.e. the space is part of the target. Few-shot examples still read `Answer: 39`; everything else is identical to upstream. With the space the teacher's top-1 matches the gold tokens on the five inspected samples. The task is a greedy exact match on the whole answer string. svamp is skipped for now (not in this lm_eval version).


**asdiv_spaced breakdown.** 
Non-numeric answers (e.g. `Yes`, `Mrs. Hilt`, `3:30 p.m.`, `6th`; anything not matching a plain number once the ` (unit)` suffix is removed): **147 of 2305 items = 6.4%**. The dataset version used by lm_eval (`EleutherAI/asdiv`, columns ['body', 'question', 'solution_type', 'answer', 'formula']) has **no grade/difficulty field**, so accuracy per grade level cannot be reported. The only categorical field is `solution_type` (problem type); the table below uses that as a substitute.

| subset | n | teacher (granite-3.1-1b-a400m) | k8 dense, 0 tok | distill_1B |
|---|---|---|---|---|
| all | 2305 | 38.8 ± 1.0 | 0.0 ± 0.0 | 4.2 ± 0.4 |
| numeric answers | 2158 | 40.4 ± 1.1 | 0.0 ± 0.0 | 3.8 ± 0.4 |
| non-numeric answers | 147 | 15.6 ± 3.0 | 0.0 ± 0.0 | 10.2 ± 2.5 |
| solution_type = Subtraction | 452 | 51.5 ± 2.4 | 0.0 ± 0.0 | 4.4 ± 1.0 |
| solution_type = Addition | 351 | 60.7 ± 2.6 | 0.0 ± 0.0 | 2.0 ± 0.7 |
| solution_type = Multiplication | 260 | 46.5 ± 3.1 | 0.0 ± 0.0 | 1.9 ± 0.9 |
| solution_type = Common-Division | 224 | 42.0 ± 3.3 | 0.0 ± 0.0 | 5.4 ± 1.5 |
| solution_type = Sum | 95 | 41.1 ± 5.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| solution_type = Ratio | 94 | 10.6 ± 3.2 | 0.0 ± 0.0 | 1.1 ± 1.1 |
| solution_type = Geometry | 88 | 43.2 ± 5.3 | 0.0 ± 0.0 | 3.4 ± 1.9 |
| solution_type = Algebra-2 | 83 | 8.4 ± 3.1 | 0.0 ± 0.0 | 4.8 ± 2.4 |
| solution_type = TVQ-Final | 80 | 17.5 ± 4.2 | 0.0 ± 0.0 | 5.0 ± 2.4 |
| solution_type = GCD | 73 | 4.1 ± 2.3 | 0.0 ± 0.0 | 1.4 ± 1.4 |
| solution_type = Algebra-1 | 71 | 9.9 ± 3.5 | 0.0 ± 0.0 | 4.2 ± 2.4 |
| solution_type = Surplus | 70 | 18.6 ± 4.6 | 0.0 ± 0.0 | 20.0 ± 4.8 |
| solution_type = LCM | 65 | 13.8 ± 4.3 | 0.0 ± 0.0 | 4.6 ± 2.6 |
| solution_type = Difference | 59 | 61.0 ± 6.3 | 0.0 ± 0.0 | 5.1 ± 2.9 |
| solution_type = Comparison | 57 | 26.3 ± 5.8 | 0.0 ± 0.0 | 26.3 ± 5.8 |
| solution_type = Floor-Division | 52 | 51.9 ± 6.9 | 0.0 ± 0.0 | 1.9 ± 1.9 |

(solution_types with fewer than 40 items omitted; 131 items.)


**GSM8K** (5-shot, full test set, strict / flexible %, reused from earlier runs)

| model | GSM8K strict / flexible |
|---|---|
| teacher (granite-3.1-1b-a400m) | 20.8 ± 1.1 / 21.7 ± 1.1 |
| k8 dense, 0 tok | 0.0 ± 0.0 / 0.1 ± 0.1 |
| distill_1B | 0.5 ± 0.2 / 1.7 ± 0.4 |

## Earlier benchmark runs (NOT part of this evaluation)

Numbers copied from the earlier benchmark runs (`results/*_reasoning_medium_*`, `results/*_knowledge_medium_*`): float16, batch size 4, hellaswag / triviaqa / arc_easy on the first 1000 items, mmlu_continuation on 30 items per subject, GSM8K and winogrande on the full sets. The settings differ from the bf16 runs above, so these are shown for reference only and are not compared with the new numbers. distill_200M's rows come from git HEAD (the result files were deleted from the working tree).

| model | GSM8K strict | GSM8K flexible | winogrande | hellaswag acc_norm | triviaqa EM | arc_easy acc | mmlu_continuation |
|---|---|---|---|---|---|---|---|
| teacher | 20.8 ± 1.1 | 21.7 ± 1.1 | 62.1 ± 1.4 | 59.0 ± 1.6 | 24.6 ± 1.4 | 69.1 ± 1.5 | 36.5 ± 1.2 |
| k8 dense, 0 tok | 0.0 ± 0.0 | 0.1 ± 0.1 | 50.4 ± 1.4 | 26.6 ± 1.4 | 0.0 ± 0.0 | 24.6 ± 1.4 | 24.0 ± 1.0 |
| distill_200M (weights lost) | 0.9 ± 0.3 | 2.0 ± 0.4 | 52.3 ± 1.4 | 44.2 ± 1.6 | 5.1 ± 0.7 | 56.6 ± 1.6 | 26.8 ± 1.1 |
| distill_1B | 0.5 ± 0.2 | 1.7 ± 0.4 | 53.1 ± 1.4 | 47.1 ± 1.6 | 10.2 ± 1.0 | 60.5 ± 1.5 | 29.9 ± 1.1 |

## Where is the teacher above chance and a student between chance and the teacher?

Criteria: teacher accuracy − 2 SE > chance/floor; student accuracy − 2 SE > chance/floor; paired bootstrap (10,000 resamples over the same 500 items) 95% CI of teacher − student entirely > 0. Depth 0 excluded. Primary metrics (digit argmax; addition greedy exact match).

**None.** No task/level meets all three criteria.

**lm_eval arithmetic subtasks** (open-ended number answers, chance ≈ 0; upstream asdiv excluded, see ‡; asdiv_spaced included). Criteria: teacher − 2 SE > 0; student − 2 SE > 0; unpaired z = (teacher − student)/√(SE_t² + SE_s²) > 2 (per-item pairing not used here).

| subtask | student | teacher % | student % | z |
|---|---|---|---|---|
| arithmetic_1dc | distill_1B | 50.4 | 4.3 | 38.2 |
| arithmetic_2da | distill_1B | 99.0 | 0.9 | 324.1 |
| arithmetic_2dm | distill_1B | 45.0 | 2.4 | 36.6 |
| arithmetic_2ds | distill_1B | 86.1 | 1.9 | 101.0 |
| arithmetic_3ds | distill_1B | 88.7 | 0.4 | 121.9 |
| asdiv_spaced | distill_1B | 38.8 | 4.2 | 31.5 |

## Reading the results (written after the run; numbers from the tables above)
- **Variable assignment is not a usable reasoning probe for these models in this format.** The teacher's digit-argmax accuracy at depths 1–6 (23.2, 17.6, 14.8, 13.2, 10.0, 10.6%) is at or *below* the 25% effective floor, and falls to uniform chance (10%) by depth 5. It is above 10% only at depths 1–4. So the teacher never clears the floor, and the requested list is empty for this task. Depth 0 (retrieval) is only 34% for the teacher.
- distill_1B's point estimates at depths 3–6 (21.2, 18.6, 19.2, 15.8%) are above the teacher's, though still below the 25% floor; the difference was not tested for significance and should not be read as the student out-reasoning the teacher (both are near-floor, and bf16 near-tie noise applies).
- k8 dense at 0 tokens is at or below chance everywhere and its NLLs are huge (16–52 nats): the untrained compressed model is broken, as expected.
- **Addition** is where the teacher is clearly competent (94 / 83 / 56 / 9 / 0% for n = 2 / 3 / 4 / 6 / 8) and both students are at ≈0%. No student is clearly above chance there, so the 'student between chance and teacher' set is empty for addition. distill_1B's NLL (7.7–8.7 nats) is far above the teacher's at small n.
- **lm_eval arithmetic:** distill_1B is clearly above 0 but far below the teacher on five subtasks (table above) and on `asdiv_spaced` (teacher 38.8%, distill_1B 4.2%, k8 0%). These are the only places this diagnostic finds the pattern you asked about: arithmetic_1dc, 2da, 2dm, 2ds, 3ds and asdiv_spaced.
- The upstream `asdiv` column is a scoring bug (see ‡); do not use it.
- The fresh-sample log line says 'same generator + filter' only because of a label left in the check script; there is no filter any more.


## Files
- Run dirs (config, environment, metrics, per-item): `results/reasoning_eval/runs/`, `results/reasoning_eval/lm_eval/`
- Scripts: `scripts/gen_reasoning_data.py`, `scripts/check_reasoning_data.py`, `scripts/run_reasoning_eval.py`, `scripts/make_reasoning_report.py`
