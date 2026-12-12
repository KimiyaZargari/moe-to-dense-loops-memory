# Loops for reasoning depth: results

Rule: PREREG.md. Zero-shot, training format.

**Code state:** git tag `depth-results` (commit ea9be54) is the code state that produced these results. The arm runs
record commit e54eea8 (no code difference to ea9be54 outside `results/`); some C1 seed-0 files record 2104eaa (only
`collect_depth.py` and `tests/test_depth.py` differ: the amended verdict rule); the calibration runs record 56e3fb0,
from before the depth code was committed, so their exact code cannot be checked from git. At that tag the token files
are read from their old paths (`results/core_loop/data/`, `results/loop_lora_pilot/`), not `data/`.
This note was added by hand: rerunning `collect_depth.py` overwrites this file and drops it.

## chains: accuracy % by depth, final checkpoints

| run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| floor | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 |
| C1 s0 | 100.0 | 100.0 | 100.0 | 99.6 | 98.4 | 85.2 | 62.0 | 47.2 |
| C1 s1 | 100.0 | 100.0 | 100.0 | 100.0 | 97.8 | 84.2 | 60.0 | 42.2 |
| L2 s0 | 100.0 | 100.0 | 100.0 | 100.0 | 98.6 | 97.2 | 80.0 | 62.2 |
| L2 s1 | 100.0 | 100.0 | 100.0 | 99.8 | 98.6 | 90.4 | 60.8 | 35.8 |
| L4 s0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 97.0 | 80.4 | 60.0 |
| L4 s1 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 95.6 | 82.8 | 54.6 |
| Lrand s0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 99.4 | 96.2 | 81.4 |
| Lrand s1 | 100.0 | 99.8 | 99.8 | 100.0 | 99.8 | 99.2 | 96.0 | 80.2 |

## proofwriter: accuracy % by depth, final checkpoints

| run | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| floor | 98.4 | 60.0 | 60.0 | 57.6 | 55.8 | 62.0 |
| C1 s0 | 98.8 | 98.0 | 96.6 | 96.0 | 95.3 | 98.5 |
| C1 s1 | 100.0 | 97.8 | 97.6 | 95.8 | 96.5 | 98.2 |
| L2 s0 | 99.8 | 98.8 | 97.4 | 96.0 | 100.0 | 98.2 |
| L2 s1 | 99.8 | 99.0 | 97.0 | 96.8 | 98.8 | 98.2 |
| L4 s0 | 100.0 | 98.6 | 98.8 | 97.2 | 100.0 | 98.5 |
| L4 s1 | 100.0 | 98.6 | 97.8 | 96.8 | 98.8 | 99.3 |
| Lrand s0 | 99.6 | 98.6 | 96.8 | 95.8 | 100.0 | 98.5 |
| Lrand s1 | 99.8 | 98.8 | 97.8 | 95.8 | 100.0 | 98.9 |

## Primary verdict (decisive): chains, amended rule

D gain >= -1.0 pp (non-inferiority) and all four checks on O.

| arm | verdict | D gain (pp) | D non-inferior | O passes |
|---|---|---|---|---|
| L2 | **no effect established** | +0.10 | yes | no |
| L4 | **HELPS** | +0.20 | yes | yes |
| Lrand | **HELPS** | +0.20 | yes | yes |

## All verdicts under both rules

Only the chains verdict under the amended rule is decisive. ProofWriter is non-decisive because C1 is saturated; the original rule is shown for the record.

| arm | task | original rule | amended rule |
|---|---|---|---|
| L2 | chains | no effect established (non-decisive) | no effect established (decisive) |
| L2 | proofwriter | no effect established (non-decisive) | no effect established (non-decisive) |
| L4 | chains | no effect established (non-decisive) | HELPS (decisive) |
| L4 | proofwriter | no effect established (non-decisive) | HELPS (non-decisive) |
| Lrand | chains | no effect established (non-decisive) | HELPS (decisive) |
| Lrand | proofwriter | no effect established (non-decisive) | no effect established (non-decisive) |

## Secondary (not decisive): chains accuracy % by depth 5-8

| arm | seeds | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| C1 | s0 | 98.4 | 85.2 | 62.0 | 47.2 |
| C1 | s1 | 97.8 | 84.2 | 60.0 | 42.2 |
| C1 | mean | 98.1 | 84.7 | 61.0 | 44.7 |
| L2 | s0 | 98.6 | 97.2 | 80.0 | 62.2 |
| L2 | s1 | 98.6 | 90.4 | 60.8 | 35.8 |
| L2 | mean | 98.6 | 93.8 | 70.4 | 49.0 |
| L4 | s0 | 99.8 | 97.0 | 80.4 | 60.0 |
| L4 | s1 | 99.8 | 95.6 | 82.8 | 54.6 |
| L4 | mean | 99.8 | 96.3 | 81.6 | 57.3 |
| Lrand | s0 | 99.8 | 99.4 | 96.2 | 81.4 |
| Lrand | s1 | 99.8 | 99.2 | 96.0 | 80.2 |
| Lrand | mean | 99.8 | 99.3 | 96.1 | 80.8 |

## Verdicts: checks per metric

The four checks on D and O are the original rule. The amended rule replaces the D checks by non-inferiority.

| arm | task | metric | arm s0 / s1 | C1 s0 / s1 | gain (pp) [95% CI] | 2 x seed diff | margin | both seeds | CI>0 | above floor |
|---|---|---|---|---|---|---|---|---|---|---|
| L2 | chains | D | 100.0 / 99.8 | 99.6 / 100.0 | +0.10 [-0.20, +0.50] | 0.80 | no | no | no | yes |
| L2 | chains | O | 84.5 / 71.4 | 73.2 / 71.0 | +5.83 [+4.17, +7.50] | 4.30 | yes | no | yes | yes |
| L2 | proofwriter | D | 97.4 / 97.0 | 96.6 / 97.6 | +0.10 [-1.10, +1.20] | 2.00 | no | no | no | yes |
| L2 | proofwriter | O | 97.1 / 97.4 | 96.7 / 96.6 | +0.58 [-0.35, +1.51] | 0.23 | yes | yes | no | yes |
| L4 | chains | D | 100.0 / 100.0 | 99.6 / 100.0 | +0.20 [+0.00, +0.50] | 0.80 | no | no | no | yes |
| L4 | chains | O | 84.3 / 83.2 | 73.2 / 71.0 | +11.62 [+10.03, +13.23] | 4.30 | yes | yes | yes | yes |
| L4 | proofwriter | D | 98.8 / 97.8 | 96.6 / 97.6 | +1.20 [+0.20, +2.30] | 2.00 | no | yes | yes | yes |
| L4 | proofwriter | O | 97.9 / 97.8 | 96.7 / 96.6 | +1.16 [+0.29, +2.09] | 0.23 | yes | yes | yes | yes |
| Lrand | chains | D | 100.0 / 100.0 | 99.6 / 100.0 | +0.20 [+0.00, +0.50] | 0.80 | no | no | no | yes |
| Lrand | chains | O | 94.2 / 93.8 | 73.2 / 71.0 | +21.88 [+20.32, +23.40] | 4.30 | yes | yes | yes | yes |
| Lrand | proofwriter | D | 96.8 / 97.8 | 96.6 / 97.6 | +0.20 [-1.00, +1.40] | 2.00 | no | no | no | yes |
| Lrand | proofwriter | O | 97.1 / 97.2 | 96.7 / 96.6 | +0.47 [-0.41, +1.40] | 0.23 | yes | yes | no | yes |

## Snapshots (descriptive): D and O accuracy %

| run | tokens | chains D | chains O | proofwriter D | proofwriter O |
|---|---|---|---|---|---|
| C1 s0 | 10M | 94.4 | 49.9 | 93.0 | 91.0 |
| C1 s0 | 20M | 98.0 | 58.8 | 94.4 | 94.1 |
| C1 s0 | 30M | 99.2 | 70.2 | 95.8 | 96.4 |
| C1 s0 | final | 99.6 | 73.2 | 96.6 | 96.7 |
| C1 s1 | 10M | 95.2 | 45.6 | 91.4 | 92.9 |
| C1 s1 | 20M | 97.6 | 58.5 | 94.2 | 95.1 |
| C1 s1 | 30M | 99.6 | 63.4 | 96.4 | 96.2 |
| C1 s1 | final | 100.0 | 71.0 | 97.6 | 96.6 |
| L2 s0 | 10M | 95.0 | 46.8 | 91.4 | 87.3 |
| L2 s0 | 20M | 99.2 | 73.9 | 94.8 | 95.1 |
| L2 s0 | 30M | 99.6 | 79.8 | 96.4 | 97.8 |
| L2 s0 | final | 100.0 | 84.5 | 97.4 | 97.1 |
| L2 s1 | 10M | 93.4 | 48.6 | 94.2 | 95.2 |
| L2 s1 | 20M | 100.0 | 70.7 | 95.0 | 95.9 |
| L2 s1 | 30M | 99.8 | 67.3 | 95.8 | 97.1 |
| L2 s1 | final | 99.8 | 71.4 | 97.0 | 97.4 |
| L4 s0 | 10M | 98.2 | 54.1 | 88.2 | 87.6 |
| L4 s0 | 20M | 99.6 | 75.9 | 96.0 | 95.7 |
| L4 s0 | 30M | 100.0 | 83.2 | 98.2 | 97.6 |
| L4 s0 | final | 100.0 | 84.3 | 98.8 | 97.9 |
| L4 s1 | 10M | 97.6 | 54.5 | 93.2 | 93.7 |
| L4 s1 | 20M | 99.4 | 70.3 | 94.6 | 95.6 |
| L4 s1 | 30M | 100.0 | 76.1 | 97.4 | 96.6 |
| L4 s1 | final | 100.0 | 83.2 | 97.8 | 97.8 |
| Lrand s0 | 10M | 96.6 | 54.6 | 94.2 | 95.9 |
| Lrand s0 | 20M | 98.8 | 79.7 | 94.2 | 96.7 |
| Lrand s0 | 30M | 100.0 | 93.5 | 97.4 | 96.6 |
| Lrand s0 | final | 100.0 | 94.2 | 96.8 | 97.1 |
| Lrand s1 | 10M | 96.0 | 57.6 | 93.8 | 94.2 |
| Lrand s1 | 20M | 100.0 | 80.0 | 94.4 | 96.4 |
| Lrand s1 | 30M | 100.0 | 87.7 | 96.6 | 96.2 |
| Lrand s1 | final | 100.0 | 93.8 | 97.8 | 97.2 |

## Forgetting (KL to teacher, lower is better)

| run | finemath KL | fineweb KL |
|---|---|---|
| C1 s0 | 0.3406 | 0.4310 |
| C1 s1 | 0.3357 | 0.4291 |
| L2 s0 | 0.3406 | 0.4348 |
| L2 s1 | 0.3342 | 0.4314 |
| L4 s0 | 0.3512 | 0.4609 |
| L4 s1 | 0.3444 | 0.4568 |
| Lrand s0 | 0.3476 | 0.4500 |
| Lrand s1 | 0.3415 | 0.4459 |

**Forgetting flag:** L4 fineweb KL is +0.0288 worse than C1.

**Forgetting flag:** Lrand fineweb KL is +0.0179 worse than C1.

## Arithmetic A and asdiv_spaced (5-shot lm_eval, final models; descriptive)

| run | A % | asdiv_spaced % |
|---|---|---|
| C1 s0 | 3.2 +- 0.2 | 4.7 |
| C1 s1 | 3.3 +- 0.2 | 5.0 |
| L2 s0 | 3.3 +- 0.2 | 5.4 |
| L2 s1 | 3.6 +- 0.2 | 5.3 |
| L4 s0 | 3.3 +- 0.2 | 5.2 |
| L4 s1 | 3.3 +- 0.2 | 5.2 |
| Lrand s0 | 3.4 +- 0.2 | 5.6 |
| Lrand s1 | 3.5 +- 0.2 | 5.3 |

## Test-time T sweep (descriptive): D / O accuracy %

### chains

| run | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=7 | T=8 |
|---|---|---|---|---|---|---|---|---|
| L2 s0 | 86.4 / 36.9 | 100.0 / 84.5 | 100.0 / 96.5 | 100.0 / 97.4 | 99.4 / 95.3 | 98.0 / 90.6 | 96.6 / 81.9 | 94.0 / 71.7 |
| L2 s1 | 90.0 / 33.5 | 99.8 / 71.4 | 100.0 / 85.9 | 100.0 / 86.1 | 99.8 / 78.8 | 98.2 / 65.8 | 89.6 / 51.3 | 79.2 / 37.6 |
| L4 s0 | 24.4 / 24.3 | 68.2 / 30.2 | 99.4 / 59.7 | 100.0 / 84.3 | 100.0 / 95.8 | 100.0 / 98.2 | 100.0 / 98.4 | 100.0 / 97.7 |
| L4 s1 | 28.2 / 14.8 | 72.2 / 25.2 | 99.8 / 55.8 | 100.0 / 83.2 | 100.0 / 95.5 | 100.0 / 98.7 | 100.0 / 99.2 | 99.8 / 99.1 |
| Lrand s0 | 79.2 / 35.0 | 99.6 / 75.0 | 100.0 / 94.2 | 100.0 / 99.0 | 100.0 / 99.4 | 100.0 / 99.4 | 100.0 / 99.4 | 99.8 / 98.9 |
| Lrand s1 | 86.0 / 34.8 | 99.8 / 74.9 | 100.0 / 93.8 | 100.0 / 97.9 | 100.0 / 98.6 | 100.0 / 97.9 | 99.4 / 97.5 | 99.2 / 96.7 |

### proofwriter

| run | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=7 | T=8 |
|---|---|---|---|---|---|---|---|---|
| L2 s0 | 90.8 / 90.9 | 97.4 / 97.1 | 97.6 / 97.1 | 97.2 / 97.1 | 97.2 / 97.1 | 97.2 / 97.0 | 97.0 / 96.6 | 96.8 / 96.6 |
| L2 s1 | 93.6 / 93.8 | 97.0 / 97.4 | 95.8 / 97.7 | 96.0 / 98.0 | 95.6 / 97.8 | 95.4 / 97.3 | 95.4 / 97.1 | 95.4 / 96.9 |
| L4 s0 | 69.6 / 67.4 | 95.8 / 95.1 | 98.0 / 97.2 | 98.8 / 97.9 | 98.8 / 97.9 | 98.8 / 97.6 | 99.0 / 97.3 | 98.8 / 97.2 |
| L4 s1 | 71.6 / 72.2 | 96.2 / 94.9 | 97.4 / 97.6 | 97.8 / 97.8 | 97.0 / 97.6 | 96.2 / 97.7 | 96.2 / 97.4 | 95.8 / 97.4 |
| Lrand s0 | 94.2 / 93.8 | 96.6 / 97.1 | 96.8 / 97.1 | 96.6 / 97.0 | 96.6 / 97.0 | 96.4 / 97.0 | 96.4 / 96.9 | 96.0 / 96.7 |
| Lrand s1 | 96.8 / 94.9 | 98.8 / 96.7 | 97.8 / 97.2 | 97.8 / 97.1 | 97.8 / 97.3 | 97.4 / 97.4 | 97.6 / 97.6 | 97.2 / 97.6 |

