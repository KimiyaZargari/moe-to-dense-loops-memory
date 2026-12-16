# Phase 2 of the selection sweep: how to run it

Six distillation runs of the paper-faithful selections, in this order: **DO-ACP, ACP, DO-CP, SF, RANDOM-S0, CP**
(selection files `results/selection_sweep/selections/full/<method>.json`, from the 101K-token WikiText-103 calibration).
Phase 1 only, **not distilled**: PP, PS, random seed 1, repo-CP, repo-ACP, repo-DO-CP, repo-DO-ACP.

Recipe (all runs identical except the selected experts): ~100M FineWeb-Edu tokens (1,526 steps x 16 sequences x 4096 =
100,007,936 tokens), forward KL only (`--kl-weight 1 --ce-weight 0 --hidden-weight 0`, T = 1), AdamW (0.9, 0.95) (hard-coded in
`compress/distill.py`), weight decay 0.01, peak LR 1e-4, linear warmup 20 steps, cosine to 1e-5, grad clip 1.0, micro-batch 1 x
accumulation 16, gradient checkpointing (without it 4096 tokens do not fit in 16 GB), seed 0, one pre-tokenised training file read in
order. `compress/distill.py` is unchanged. Weights start from the bf16 dense model built from the selection (as in Phase 1).

## 0. One-time: data (not yet built)
Run from the repo root, `PYTHONPATH=.`, inside tmux. Training file (24,416 sequences x 4096, int32, 400 MB; FineWeb-Edu docs from 20,000
on; the held-out set starts at doc 5,000,000 and calibration used WikiText, so nothing overlaps). Needs ~1 h, not measured (the build
command itself was tested on 10 sequences):
```bash
PYTHONPATH=. .venv/bin/python scripts/eval_kl.py build --skip-docs 20000 --tokens 100007936 --seq-len 4096 \
    --out data/phase2_train_fineweb_100M_s4096.pt
```
The held-out file `data/heldout_fineweb_ids.pt` already exists (1,953 sequences x 1024 tokens = 2.0M tokens, docs >= 5M).
lm_eval datasets (winogrande, hellaswag, arc, mmlu) are already in the local HF cache from the tests.

## 1. Pre-flight
```bash
cd /home/iailab71/zargarik1/moe-to-dense-loops-memory
nvidia-smi --query-gpu=memory.used,memory.total --format=csv      # used should be ~0 MiB
df -h /home/iailab71                                              # partition: 3.4 TB free
quota -s                                                          # the nvme line is the one that counts: 100G soft / 110G hard
ls -la data/phase2_train_fineweb_100M_s4096.pt data/heldout_fineweb_ids.pt results/selection_sweep/selections/full/
bash experiments/selection_sweep/run_phase2.sh --dry-run          # prints the checks and every command, changes nothing
```
At the last check `quota -s` showed 60.8 GB used of 100 GB on the nvme disk (not 50 GB; the 900 MB NFS home is almost full, keep nothing
big there: weights go to `models/selection_sweep/`, logs and results to `results/selection_sweep/`, the HF cache is a symlink to the nvme disk).
The script itself stops if less than 15 GB is free on the partition, the GPU already holds > 3 GB, or any input file is missing.

## 2. Smoke test with the real model (a few steps, deleted afterwards)
Uses separate output/weight dirs, so it cannot make the real run skip anything. About 15 min (3 steps, 5-GB checkpoint, shortened evaluation:
lm_eval limited to 20 items per task/subtask, 4 WikiText-2 windows; the held-out evaluation is the real one):
```bash
mkdir -p results/selection_sweep_smoke && cp results/selection_sweep/phase1.csv results/selection_sweep_smoke/
P2_OUT=results/selection_sweep_smoke P2_WORK=models/selection_sweep_smoke \
P2_SELDIR=results/selection_sweep/selections/full P2_STEPS=3 P2_SAVE_EVERY=2 P2_LIMIT=20 P2_WT2_WINDOWS=4 \
  bash experiments/selection_sweep/run_phase2.sh DO-ACP
cat results/selection_sweep_smoke/phase2_summary.csv | head -3
ls models/selection_sweep_smoke 2>&1            # should not exist: weights were deleted
rm -rf results/selection_sweep_smoke            # the smoke test's own results only
```
Tested on the tiny random model instead (`bash experiments/selection_sweep/smoke_tiny.sh`): fresh run, `kill -9` during training, re-run resumed
from step 220 of 250, evaluated, weights deleted, finished run skipped, failure in a stage stops the script. Not run with the real model or the real
training file.

## 3. Launch
```bash
tmux new -s phase2
cd /home/iailab71/zargarik1/moe-to-dense-loops-memory
mkdir -p results/selection_sweep/logs
bash experiments/selection_sweep/run_phase2.sh 2>&1 | tee -a results/selection_sweep/logs/phase2_all.log
#   (detach: Ctrl-b d)   subset / other order:  bash experiments/selection_sweep/run_phase2.sh DO-ACP ACP
```

## 4. Progress
```bash
tmux attach -t phase2
tail -f results/selection_sweep/logs/DO-ACP.log            # one log per method (appended across resumes)
tail -n 3 models/selection_sweep/DO-ACP/run/train_log.jsonl   # step, tokens, kl, tok/s
cat results/selection_sweep/phase2_summary.csv | cut -d, -f1-10   # updated after every finished run
ls results/selection_sweep/runs/*/results.json              # finished runs
cat results/selection_sweep/logs/failed.log                 # why it stopped, if it did
```
Expected training speed ~10,200 tokens/s (measured over 50 steps); the first logged `kl` is large and falls quickly.

## 5. Interrupted? (crash, reboot, Ctrl-C, shared GPU)
Run **the same command again**. A finished run is skipped, an unfinished one resumes from `train_state.pt` (saved every 100 steps, i.e. at most ~10 min
of work lost; restores weights, optimizer and data position; dropout RNG is not restored, so a resumed run differs from an uninterrupted one only in
dropout noise), a run that finished training but failed in evaluation is only evaluated. If a kill hit while the checkpoint was being written, the script
detects the unreadable file and restarts that run from step 0.
Training time of a stopped run is not lost beyond the last checkpoint; its log keeps the history.

## Disk, time
| item | size / time |
|---|---|
| peak disk of one run | **~6.9 GB**: initial dense model 0.86 GB (bf16) + `train_state.pt` 5.1 GB (12 bytes/param: fp32 weights + two Adam states, 428M params) + final bf16 model 0.86 GB at the moment it is written, just before the checkpoint is removed |
| after a run | weights deleted; kept: `results/selection_sweep/runs/<method>/` (results.json, train log, train args), per-sequence held-out arrays (~50 KB), logs |
| persistent | training file 0.4 GB. Peak on top of the current 60.8 GB: ~68 GB of the 100 GB quota |
| training | 100M tokens at ~10,230 tok/s = **2.7 h** per run (incl. gradient checkpointing) + ~4 min of checkpoint writes |
| evaluation | **~40 min** per run, measured on `distill_1B`: held-out set (teacher + student, 2.0M tokens) + WikiText-2 + model loading ~3 min; lm_eval extrapolated from 200-item timings: Winogrande ~1 min, HellaSwag ~13 min, ARC-E ~3 min, ARC-C ~2 min; MMLU ~20 min (58 s for 570 items) |
| one run | **~3.6 h** |
| six runs | **~21-22 h** (+ ~1 h one-time for the training file) |

## What the results contain / how to read them
`results/selection_sweep/runs/<method>/results.json`: held-out FineWeb-Edu NLL and KL(teacher||student) with 95% bootstrap CIs (10,000 resamples of
the 1,953 evaluation sequences; they are cut from ~1.8k documents, so resampling sequences is a slightly optimistic stand-in for resampling
documents), WikiText-2 PPL, and for each lm_eval task acc / acc_norm with stderr, chance level and a "within 2 SE of chance" flag.
`phase2_summary.csv` has one row per method (distilled rows and "Phase 1 only, not distilled" rows). After RANDOM-S0 has finished,
`python -m experiments.selection_sweep.collect_phase2` also prints the paired (same sequences) difference of every method to the random run.

**Noise:** Phase 2 has one random run, which is one random draw and not a noise estimate. Differences smaller than the bootstrap intervals / lm_eval
standard errors, and any method that only sits near the random run, are not conclusions. The only evidence of seed variation is the spread of the two
random selections in Phase 1 (PPL 4,863 vs 4,059 before distillation). Seed variation of the *training* is not measured at all. 100M tokens is
not the paper's 0.3B protocol. Models of this size can be near chance on ARC-Challenge and MMLU; the flag in results.json says so.
