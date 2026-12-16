#!/usr/bin/env bash
# End-to-end test of run_phase2.sh on a tiny random MoE (a few minutes, any GPU): fresh run, hard kill mid-training, resume,
# skip of finished runs, deletion of weights. Usage: experiments/selection_sweep/smoke_tiny.sh [TINY_DIR]
cd "$(dirname "$0")/../.." || exit 1
T=${1:-/tmp/tiny_phase2}
PY=.venv/bin/python
PYTHONPATH=. $PY -m experiments.selection_sweep.make_tiny "$T" 2>&1 | tail -1
export P2_TEACHER=$T/teacher P2_SELDIR=$T/sel P2_TRAIN=$T/train.pt P2_HELD=$T/held.pt P2_WORK=$T/work P2_OUT=$T/out \
       P2_SEQ=64 P2_ACCUM=2 P2_STEPS=250 P2_WARMUP=2 P2_SAVE_EVERY=20 P2_LIMIT=4 P2_WT2_WINDOWS=2 P2_MIN_FREE_GB=1
R=experiments/selection_sweep/run_phase2.sh
echo "### 1. dry run";            bash $R --dry-run DO-ACP | head -8
echo "### 2. start DO-ACP and kill -9 it as soon as a resumable checkpoint exists"
setsid bash $R DO-ACP > $T/first.log 2>&1 &
pid=$!
for i in $(seq 1 240); do [ -f $T/work/DO-ACP/run/train_state.pt ] && break; sleep 1; done
sleep 2; kill -9 -- -$pid 2>/dev/null; pkill -9 -f "compress.distill" ; sleep 2
ls -la $T/work/DO-ACP/run/ | head; [ -f $T/work/DO-ACP/run/train_state.pt ] || { echo "FAIL: no checkpoint to resume from"; exit 1; }
echo "### 3. re-run the same command: must resume, finish, evaluate, delete weights"
bash $R DO-ACP 2>&1 | grep -E "resum|checkpoint ok|step 250/250|saved|wikitext2|lm_eval|held-out|finished|STOPPED|Error|Traceback" 
[ -f $T/out/runs/DO-ACP/results.json ] && echo "OK results.json" || { echo "FAIL no results.json"; exit 1; }
[ -d $T/work/DO-ACP ] && { echo "FAIL weights not deleted"; exit 1; } || echo "OK weights deleted"
echo "### 4. second method + skip of the finished one"
bash $R DO-ACP RANDOM-S0 2>&1 | grep -E "skipping|=== |finished|STOPPED|Traceback|paired|NOTE"
echo "### 5. failure stops the script (bad selection path)"
cp $T/sel/acp.json $T/sel/acp.json.bak; echo '{"method":"acp","k":2,"selection":[[0,0],[1,2]]}' > $T/sel/acp.json
bash $R ACP 2>&1 | tail -3; echo "exit code $? (pipe)"; mv $T/sel/acp.json.bak $T/sel/acp.json
echo "### summary"; cat $T/out/phase2_summary.csv | cut -c1-200 | head -12; du -sh $T/work 2>/dev/null
