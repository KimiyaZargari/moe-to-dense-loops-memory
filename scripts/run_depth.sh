#!/usr/bin/env bash
# Loops for reasoning depth on models/math_distill_100M. Rule: results/depth_loops/PREREG.md
#   bash scripts/run_depth.sh <stage>
# preflight     : disk, GPU, inputs
# eval-data     : evaluation items (chains 1-8, ProofWriter QDep 0-5, CLUTRR) + floors     [PW_BALANCE=strict] (+ lexical check)
# calibrate     : 5-shot accuracy per depth: teacher, distill_1B, math_distill_100M
# calib-report  : table vs chance and floor (results/depth_loops/CALIBRATION.md)
# train-data    : mixed training file; prints examples per task and depth     [TASK_SHARE=0.5 N_SEQ=39040]
# smoke         : 5 steps of ARM (memory, tok/s, task_ce)
# train         : ARM=C1|L2|L4|Lrand SEED=0|1; resumes if interrupted; snapshots every 10M tokens
# eval          : ARM SEED: zero-shot depth accuracy + finemath/fineweb KL on every checkpoint
#                 snapshots are deleted once evaluated; KEEP_SNAPSHOTS=1 keeps them (0.82 GB each)
# gate          : learnability gate on C1 seed 0
# tsweep        : ARM SEED (loop arms): final checkpoint at test-time T = 1..8
# main-metric   : arithmetic (A) + asdiv_spaced on every finished final model
# collect       : tables, plots, pre-registered verdicts (results/depth_loops/RESULTS.md)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
BASE=models/math_distill_100M
TEACHER=ibm-granite/granite-3.1-1b-a400m-base
OUT=results/depth_loops
LOG=$OUT/logs
DATA=$OUT/data/train_mixed.pt
ARM=${ARM:-C1}
SEED=${SEED:-0}
TASK_SHARE=${TASK_SHARE:-0.5}
N_SEQ=${N_SEQ:-39040}                 # x1024 = 39,976,960 tokens = 1220 optimizer steps of 32,768 tokens
EXTRA_TRAIN=${EXTRA_TRAIN:-}          # e.g. EXTRA_TRAIN=--grad-checkpoint
NAME=depth_${ARM}_s${SEED}
MODEL=models/$NAME
ARMOUT=$OUT/arms/${ARM}_s${SEED}
mkdir -p "$LOG" "$OUT/data"
KLSETS=(--set finemath=results/loop_lora_pilot/heldout_finemath_ids.pt
        --set fineweb=results/loop_lora_pilot/heldout_fineweb_ids.pt)

case $ARM in
  C1)    MECH=(--mechanism none) ;;
  L2)    MECH=(--mechanism core_loop --T 2 --core-start 8 --core-end 15) ;;
  L4)    MECH=(--mechanism core_loop --T 4 --core-start 8 --core-end 15) ;;
  Lrand) MECH=(--mechanism core_loop --T 3 --T-sample 2,3,4 --core-start 8 --core-end 15) ;;
  *) echo "ARM must be C1, L2, L4 or Lrand"; exit 2 ;;
esac

retry() {   # lm_eval asks the Hub even for cached datasets: retry transient network errors
  local i
  for i in 1 2 3 4 5; do "$@" && return 0; echo "attempt $i of 5 failed; waiting 120 s"; sleep 120; done
  return 1
}

meta() { $PY -c "import json,sys; v=json.load(open('$DATA.json'))[sys.argv[1]]; print(' '.join(map(str,v)) if isinstance(v,list) else v)" "$1"; }

train_run() {   # $1 = output dir, rest = extra flags
  local out=$1; shift
  $PY scripts/train_loop.py --student $BASE --out "$out" "${MECH[@]}" --mixed-ids "$DATA" \
      --kl-weight 0.9 --ce-weight 0.1 --task-weight 1.0 --hidden-weight 0 --temperature 1.0 \
      --lr 3e-5 --min-lr-frac 0.1 --weight-decay 0 --grad-clip 1.0 \
      --micro-batch 1 --accum 32 --seq-len 1024 --seed "$SEED" --dtype bfloat16 --save-dtype bfloat16 "$@" $EXTRA_TRAIN
}

checkpoints() { ls -d "$MODEL"/ckpt_*M 2>/dev/null | sort -V || true; echo "$MODEL"; }
snapname() { local b; b=$(basename "$1"); if [[ $b == ckpt_* ]]; then echo "${NAME}_$b"; else echo "$b"; fi; }

require_final() {
  test -f "$MODEL/model.safetensors" || { echo "$MODEL has no final model (train it first)"; exit 1; }
  test ! -f "$MODEL/ABORTED.json" || { echo "$MODEL was ABORTED: $(cat "$MODEL/ABORTED.json")"; exit 1; }
}

case "${1:-}" in
  preflight)
    df -h . | tail -1; quota -s 2>/dev/null | sed -n 2,4p || true
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    test -f $BASE/model.safetensors && echo "base ok: $BASE"
    test -f models/distill_1B/model.safetensors && echo "distill_1B ok"
    test -f results/core_loop/data/train_finemath_100M_b.pt && echo "finemath token file ok"
    test -f results/loop_lora_pilot/heldout_finemath_ids.pt -a -f results/loop_lora_pilot/heldout_fineweb_ids.pt && echo "held-out sets ok"
    test -f $OUT/PREREG.md && echo "pre-registration present" ;;
  eval-data)
    $PY scripts/build_depth_data.py eval --pw-balance "${PW_BALANCE:-strict}" 2>&1 | tee -a "$LOG/eval_data.log" ;;
  calibrate)
    for m in "teacher=$TEACHER" distill_1B=models/distill_1B math_distill_100M=$BASE; do
      $PY scripts/eval_depth.py --model "${m#*=}" --name "${m%%=*}" --shots 5 --tasks chains proofwriter clutrr \
          --out-dir $OUT/calib 2>&1 | tee -a "$LOG/calib_${m%%=*}.log"
    done ;;
  calib-report)
    $PY scripts/collect_depth.py calib 2>&1 | tee -a "$LOG/collect.log" ;;
  train-data)
    $PY scripts/build_depth_data.py train --n-seq "$N_SEQ" --task-share "$TASK_SHARE" 2>&1 | tee -a "$LOG/train_data.log" ;;
  smoke)
    test -f "$DATA" || { echo "run train-data first"; exit 1; }
    rm -rf models/depth_smoke
    train_run models/depth_smoke --tokens 163_840 --warmup-steps 2 --log-every 1 2>&1 | tee "$LOG/smoke_$ARM.log"
    tail -n 1 models/depth_smoke/train_log.jsonl ;;
  train)
    test -f "$DATA" || { echo "run train-data first"; exit 1; }
    short=$(meta short_depths)
    if [[ -n $short && ${ACCEPT_SHORT:-0} != 1 ]]; then
      echo "trained depths under 20k examples: $short"
      echo "raise TASK_SHARE and rebuild (record it in $OUT/PREREG.md), or set ACCEPT_SHORT=1"; exit 1
    fi
    flags=$($PY -c "import json; print(' '.join(map(str, json.load(open('$OUT/data/eval/MANIFEST.json'))['lexical_flags'])))")
    if [[ -n $flags && ${ACCEPT_SHORTCUT:-0} != 1 ]]; then
      echo "bag-of-words accuracy > 65% at ProofWriter QDep: $flags (see $LOG/eval_data.log); or set ACCEPT_SHORTCUT=1"; exit 1
    fi
    if [[ -f $MODEL/model.safetensors && ! -f $MODEL/train_state.pt ]]; then echo "$MODEL is already trained"; exit 0; fi
    resume=""; [[ -f $MODEL/train_state.pt ]] && { resume="--resume"; echo "resuming $NAME"; }
    train_run "$MODEL" --tokens "$(meta n_tokens)" --warmup-steps 100 --save-every 305 --ckpt-every-tokens 10_000_000 \
        --log-every 10 $resume 2>&1 | tee -a "$LOG/train_$NAME.log"
    require_final ;;
  eval)
    require_final
    for p in $(checkpoints); do
      n=$(snapname "$p")
      $PY scripts/eval_depth.py --model "$p" --name "$n" --shots 0 --out-dir "$ARMOUT/depth" 2>&1 | tee -a "$LOG/eval_$NAME.log"
      $PY scripts/eval_kl.py eval --model "$p" "${KLSETS[@]}" --out-dir "$ARMOUT/heldout" 2>&1 | tee -a "$LOG/eval_$NAME.log"
      # delete a snapshot once both evaluations finished (set -e stops before this on failure); KEEP_SNAPSHOTS=1 keeps it
      if [[ ${KEEP_SNAPSHOTS:-0} != 1 && $(basename "$p") == ckpt_*M && -f $p/snapshot.json ]]; then
        echo "evaluated snapshot $p deleted (outputs under $ARMOUT are kept)"; rm -r -- "$p"
      fi
    done ;;
  gate)
    $PY scripts/collect_depth.py gate 2>&1 | tee -a "$LOG/collect.log" ;;
  tsweep)
    [[ $ARM != C1 ]] || { echo "tsweep is for loop arms"; exit 2; }
    require_final
    $PY scripts/eval_depth.py --model "$MODEL" --name "$NAME" --shots 0 --T 1 2 3 4 5 6 7 8 --out-dir "$ARMOUT/tsweep" \
        2>&1 | tee -a "$LOG/tsweep_$NAME.log" ;;
  main-metric)
    for d in models/depth_{C1,L2,L4,Lrand}_s{0,1}; do
      [[ -f $d/model.safetensors && ! -f $d/train_state.pt && ! -f $d/ABORTED.json ]] || continue
      n=$(basename "$d"); a=${n#depth_}; o=$OUT/arms/$a/lm_eval
      retry $PY scripts/run_eval.py --config configs/math_distill/arith_bf16.yaml --model "$d" --limit 0 \
          --run-name "${n}_arith" --output-dir "$o" 2>&1 | tee -a "$LOG/${n}_arith.log"
      retry $PY scripts/run_lm_extra_task.py --model "$d" --name "$n" --out-dir "$o" 2>&1 | tee -a "$LOG/${n}_asdiv.log"
    done ;;
  collect)
    $PY scripts/collect_depth.py all 2>&1 | tee -a "$LOG/collect.log" ;;
  *) echo "usage: $0 preflight|eval-data|calibrate|calib-report|train-data|smoke|train|eval|gate|tsweep|main-metric|collect"; exit 2 ;;
esac
