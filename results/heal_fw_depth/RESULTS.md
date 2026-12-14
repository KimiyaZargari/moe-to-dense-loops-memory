# C1-fw and Lrand-fw on the depth files, and the bAbI T sweep (descriptive; no verdict)

Accuracy in %, +- binomial SE (items only; seed spread is the two seed columns). Depth files: 5-shot, the
items and prompts of `results/depth_loops/CALIBRATION.md`; `distill_1B` is its calibration run.
`*` = above chance by 2 SE; `**` = also above the floor by 2 SE. C1-fw has no loop (T=1); Lrand-fw was
trained with T sampled from {2,3,4}.

## chains

| depth | n | chance | floor | distill_1B | C1-fw s0 | C1-fw s1 | Lrand-fw s0 T=1 | Lrand-fw s0 T=3 | Lrand-fw s0 T=4 | Lrand-fw s1 T=1 | Lrand-fw s1 T=3 | Lrand-fw s1 T=4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 10.0 | 25.0 | 20.6 +- 1.8 * | 19.6 +- 1.8 * | 20.2 +- 1.8 * | 13.8 +- 1.5 * | 22.2 +- 1.9 * | 21.4 +- 1.8 * | 13.6 +- 1.5 * | 19.0 +- 1.8 * | 18.8 +- 1.7 * |
| 2 | 500 | 10.0 | 25.0 | 18.8 +- 1.7 * | 20.8 +- 1.8 * | 21.4 +- 1.8 * | 12.2 +- 1.5 | 14.0 +- 1.6 * | 13.6 +- 1.5 * | 10.8 +- 1.4 | 14.4 +- 1.6 * | 13.2 +- 1.5 * |
| 3 | 500 | 10.0 | 25.0 | 21.2 +- 1.8 * | 21.0 +- 1.8 * | 22.2 +- 1.9 * | 11.0 +- 1.4 | 11.0 +- 1.4 | 11.6 +- 1.4 | 11.2 +- 1.4 | 10.0 +- 1.3 | 9.6 +- 1.3 |
| 4 | 500 | 10.0 | 25.0 | 18.6 +- 1.7 * | 20.8 +- 1.8 * | 20.8 +- 1.8 * | 10.0 +- 1.3 | 11.6 +- 1.4 | 11.0 +- 1.4 | 8.6 +- 1.3 | 12.6 +- 1.5 | 12.2 +- 1.5 |
| 5 | 500 | 10.0 | 25.0 | 19.2 +- 1.8 * | 18.6 +- 1.7 * | 19.6 +- 1.8 * | 11.2 +- 1.4 | 10.6 +- 1.4 | 10.8 +- 1.4 | 11.8 +- 1.4 | 11.8 +- 1.4 | 11.0 +- 1.4 |
| 6 | 500 | 10.0 | 25.0 | 15.8 +- 1.6 * | 16.6 +- 1.7 * | 15.4 +- 1.6 * | 11.6 +- 1.4 | 12.4 +- 1.5 | 12.0 +- 1.5 | 10.4 +- 1.4 | 12.6 +- 1.5 | 13.4 +- 1.5 * |
| 7 | 500 | 10.0 | 25.0 | 13.2 +- 1.5 * | 15.2 +- 1.6 * | 12.4 +- 1.5 | 8.8 +- 1.3 | 9.6 +- 1.3 | 9.8 +- 1.3 | 8.2 +- 1.2 | 9.0 +- 1.3 | 9.4 +- 1.3 |
| 8 | 500 | 10.0 | 25.0 | 13.4 +- 1.5 * | 13.8 +- 1.5 * | 11.8 +- 1.4 | 10.8 +- 1.4 | 9.8 +- 1.3 | 9.2 +- 1.3 | 11.0 +- 1.4 | 8.4 +- 1.2 | 8.4 +- 1.2 |

## proofwriter

| depth | n | chance | floor | distill_1B | C1-fw s0 | C1-fw s1 | Lrand-fw s0 T=1 | Lrand-fw s0 T=3 | Lrand-fw s0 T=4 | Lrand-fw s1 T=1 | Lrand-fw s1 T=3 | Lrand-fw s1 T=4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 500 | 50.0 | 98.4 | 48.8 +- 2.2 | 49.8 +- 2.2 | 49.6 +- 2.2 | 48.2 +- 2.2 | 49.4 +- 2.2 | 51.4 +- 2.2 | 47.8 +- 2.2 | 51.6 +- 2.2 | 50.6 +- 2.2 |
| 1 | 500 | 50.0 | 60.0 | 49.0 +- 2.2 | 49.4 +- 2.2 | 48.8 +- 2.2 | 50.2 +- 2.2 | 51.6 +- 2.2 | 50.4 +- 2.2 | 50.0 +- 2.2 | 51.4 +- 2.2 | 51.6 +- 2.2 |
| 2 | 500 | 50.0 | 60.0 | 52.0 +- 2.2 | 51.8 +- 2.2 | 53.0 +- 2.2 | 52.8 +- 2.2 | 50.6 +- 2.2 | 50.6 +- 2.2 | 52.4 +- 2.2 | 54.0 +- 2.2 | 53.0 +- 2.2 |
| 3 | 500 | 50.0 | 57.6 | 51.8 +- 2.2 | 50.2 +- 2.2 | 51.2 +- 2.2 | 49.8 +- 2.2 | 51.4 +- 2.2 | 52.6 +- 2.2 | 49.4 +- 2.2 | 49.8 +- 2.2 | 50.2 +- 2.2 |
| 4 | 86 | 50.0 | 55.8 | 52.3 +- 5.4 | 47.7 +- 5.4 | 51.2 +- 5.4 | 50.0 +- 5.4 | 48.8 +- 5.4 | 52.3 +- 5.4 | 52.3 +- 5.4 | 51.2 +- 5.4 | 51.2 +- 5.4 |
| 5 | 274 | 50.0 | 62.0 | 53.3 +- 3.0 | 55.8 +- 3.0 | 52.9 +- 3.0 | 54.0 +- 3.0 | 56.2 +- 3.0 * | 55.8 +- 3.0 | 50.7 +- 3.0 | 52.6 +- 3.0 | 52.2 +- 3.0 |

## babi_qa2 T sweep (lm_eval, 5-shot): chance 16.7, majority floor 18.7

| model | T | balanced accuracy | accuracy |
|---|---|---|---|
| distill_1B | 1 | 22.1 +- 1.2 | 21.6 +- 1.3 |
| C1-fw s0 | 1 | 24.5 +- 1.3 | 24.1 +- 1.4 |
| C1-fw s1 | 1 | 23.1 +- 1.3 | 22.6 +- 1.3 |
| Lrand-fw s0 | 1 | 20.0 +- 1.2 | 20.1 +- 1.3 |
| Lrand-fw s0 | 2 | 25.6 +- 1.3 | 24.9 +- 1.4 |
| Lrand-fw s0 | 3 | 26.9 +- 1.3 | 26.2 +- 1.4 |
| Lrand-fw s0 | 4 | 28.2 +- 1.3 | 27.4 +- 1.4 |
| Lrand-fw s0 | 5 | 28.2 +- 1.3 | 27.5 +- 1.4 |
| Lrand-fw s0 | 6 | 27.5 +- 1.3 | 26.8 +- 1.4 |
| Lrand-fw s1 | 1 | 22.1 +- 1.2 | 22.2 +- 1.3 |
| Lrand-fw s1 | 2 | 25.9 +- 1.3 | 25.0 +- 1.4 |
| Lrand-fw s1 | 3 | 27.1 +- 1.3 | 26.1 +- 1.4 |
| Lrand-fw s1 | 4 | 27.6 +- 1.3 | 26.6 +- 1.4 |
| Lrand-fw s1 | 5 | 28.6 +- 1.3 | 27.5 +- 1.4 |
| Lrand-fw s1 | 6 | 29.1 +- 1.3 | 28.2 +- 1.4 |

Items scored differently from the study's T=3 run (expected 0): s0: 0, s1: 0.

## babi_qa1 T sweep (lm_eval, 5-shot): chance 16.7, majority floor 18.7

| model | T | balanced accuracy | accuracy |
|---|---|---|---|
| distill_1B | 1 | 43.5 +- 1.5 | 44.3 +- 1.6 |
| C1-fw s0 | 1 | 44.8 +- 1.5 | 45.7 +- 1.6 |
| C1-fw s1 | 1 | 42.8 +- 1.4 | 43.7 +- 1.6 |
| Lrand-fw s0 | 1 | 32.4 +- 1.2 | 33.4 +- 1.5 |
| Lrand-fw s0 | 2 | 44.5 +- 1.5 | 45.1 +- 1.6 |
| Lrand-fw s0 | 3 | 43.7 +- 1.4 | 44.3 +- 1.6 |
| Lrand-fw s0 | 4 | 43.3 +- 1.4 | 43.8 +- 1.6 |
| Lrand-fw s0 | 5 | 42.6 +- 1.4 | 43.1 +- 1.6 |
| Lrand-fw s0 | 6 | 41.1 +- 1.4 | 41.5 +- 1.6 |
| Lrand-fw s1 | 1 | 32.7 +- 1.2 | 33.2 +- 1.5 |
| Lrand-fw s1 | 2 | 43.3 +- 1.4 | 43.9 +- 1.6 |
| Lrand-fw s1 | 3 | 44.9 +- 1.4 | 45.5 +- 1.6 |
| Lrand-fw s1 | 4 | 44.9 +- 1.4 | 45.4 +- 1.6 |
| Lrand-fw s1 | 5 | 44.4 +- 1.4 | 44.9 +- 1.6 |
| Lrand-fw s1 | 6 | 44.3 +- 1.4 | 44.8 +- 1.6 |

Items scored differently from the study's T=3 run (expected 0): s0: 0, s1: 0.

## babi_qa2: most frequent prediction

For comparison, the most frequent gold answer is `garden` (18.7% of items).

| model | T | most frequent prediction | share of items |
|---|---|---|---|
| C1-fw s0 | 1 | `office` | 38.5 |
| C1-fw s1 | 1 | `office` | 35.3 |
| Lrand-fw s0 | 1 | `bedroom` | 30.6 |
| Lrand-fw s0 | 2 | `office` | 38.0 |
| Lrand-fw s0 | 3 | `office` | 37.7 |
| Lrand-fw s0 | 4 | `office` | 37.6 |
| Lrand-fw s0 | 5 | `office` | 38.1 |
| Lrand-fw s0 | 6 | `office` | 37.6 |
| Lrand-fw s1 | 1 | `bedroom` | 37.3 |
| Lrand-fw s1 | 2 | `office` | 42.2 |
| Lrand-fw s1 | 3 | `office` | 44.2 |
| Lrand-fw s1 | 4 | `office` | 46.2 |
| Lrand-fw s1 | 5 | `office` | 48.5 |
| Lrand-fw s1 | 6 | `office` | 48.4 |
