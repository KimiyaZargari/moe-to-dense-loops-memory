#!/usr/bin/env bash
# Plain core loop (layers 8-15 repeated T times, no new parameters) on models/math_distill_100M.
#   bash scripts/run_core_loop.sh <stage>
# diagnostics : routing analysis + pruned-teacher check on the frozen teacher           (GPU, ~15-25 min)
# s1-prep     : config-only T=1..4 checkpoints (symlinks to the weights)                (CPU, seconds)
# s1-eval     : Stage 1, training-free: identity assert + residual norms, held-out KL, GSM8K gold NLL,
#               arithmetic (acc + gold NLL), asdiv_spaced (acc + gold NLL) for T = 1,2,3,4
# data        : pre-tokenise 100M finemath-4plus tokens from a FRESH doc region (13-gram filter on)
# smoke       : 5-step training of arm L (measures peak GPU memory and tok/s) -> decide micro-batch / --grad-checkpoint
# Stage 2 order: train-C1 -> eval-C1 -> smoke -> train-L -> (eval-L40 + check40 when ckpt_40M appears) -> eval-L -> collect
# train-C1 / train-L : Stage 2 arms (no loop / core loop with T=$L_T, default 2), snapshots every 20M tokens
# eval-C1 / eval-L   : evaluate the 5 checkpoints of an arm with the Stage-1 metrics (+ chains/addition)
# eval-L40 / check40 : finemath KL of L's ckpt_40M only, then the early-stop rule (L worse than C1' at 40M -> stop L)
# collect     : tables + plots + pre-registered verdict (results/core_loop/RESULTS.md)
# Configurable: L_T (default 2), L_NAME (default L; use e.g. L_T=4 L_NAME=L4 for a follow-up arm).
# Seed repeat of C1' (noise estimate): C1_NAME=C1_s1 SEED=1 bash scripts/run_core_loop.sh train-C1   (then the same prefix for eval-C1).
#   SEED != 0 reads the SAME 97,632 sequences in a seeded permutation (train_loop.py FileStream); C1' has no new parameters, so the
#   seed changes the data order only (the student weights are the fixed math_distill_100M).
# Every stage logs via tee to results/core_loop/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
BASE=models/math_distill_100M
S1=models/core_loop_s1
OUT=results/core_loop
LOG=$OUT/logs
DATA=$OUT/data/train_finemath_100M_b.pt
N_SEQ=97632               # x1024 = 99,975,168 tokens = 3051 optimizer steps of 32,768 tokens
TOKENS=99_975_168
SKIP_DOCS=2_200_000       # math_distill_100M used finemath docs 2,100,000-2,160,589; held-out sets are docs >= 5M
L_T=${L_T:-2}             # core-loop passes of arm L (T=4 is a possible follow-up)
L_NAME=${L_NAME:-L}       # arm name: models/core_loop_<name>, results/core_loop/stage2/<name>
C1_NAME=${C1_NAME:-C1}   # arm name of the no-loop control (C1_s1 for the seed repeat)
SEED=${SEED:-0}           # data-order seed (0 = file order)
EXTRA_TRAIN=${EXTRA_TRAIN:-}   # extra train_loop.py flags for train/smoke, e.g. EXTRA_TRAIN=--grad-checkpoint
armname() { if [[ $1 == L ]]; then echo "$L_NAME"; elif [[ $1 == C1 ]]; then echo "$C1_NAME"; else echo "$1"; fi; }
mkdir -p "$LOG" "$OUT/data"
SETS=(--set gsm8k=results/loop_lora_pilot/gsm8k_gold_ids.pt
      --set finemath=results/loop_lora_pilot/heldout_finemath_ids.pt
      --set fineweb=results/loop_lora_pilot/heldout_fineweb_ids.pt)

runname() { local p=${1%/}; local b; b=$(basename "$p"); if [[ $b == ckpt_* ]]; then echo "$(basename "$(dirname "$p")")_$b"; else echo "$b"; fi; }

# delete a training snapshot (<run>/ckpt_<k>M with snapshot.json) once ALL of its evaluations have finished (the script runs with
# set -e/pipefail, so a failed evaluation aborts before this is reached). Only the weights go: results/ outputs (.npz, JSON, samples)
# stay. The final model dir, symlinked Stage-1 dirs and anything else are never touched. KEEP_SNAPSHOTS=1 disables deletion.
delete_snapshot() {
  local p=${1%/}
  [[ ${KEEP_SNAPSHOTS:-0} == 1 ]] && return 0
  if [[ $(basename "$p") == ckpt_*M && -f $p/snapshot.json && -f $p/model.safetensors ]]; then
    echo "evaluated snapshot $p deleted (outputs under $OUT are kept)"
    rm -r -- "$p"
  fi
}

# lm_eval asks the Hugging Face Hub even for cached datasets (offline mode fails for `arithmetic`), so retry transient network errors
retry() {
  local i
  for i in 1 2 3 4 5; do
    "$@" && return 0
    echo "attempt $i of 5 failed; waiting 120 s"; sleep 120
  done
  return 1
}
run_arith() { $PY scripts/run_eval.py --config configs/math_distill/arith_bf16.yaml --model "$1" --limit 0 \
    --run-name "$2_arith" --output-dir "$3/lm_eval" 2>&1 | tee -a "$LOG/$2_arith.log"; }
run_asdiv() { $PY scripts/run_lm_extra_task.py --model "$1" --name "$2" --out-dir "$3/lm_eval" 2>&1 | tee -a "$LOG/$2_asdiv.log"; }

# evaluate checkpoint dirs one at a time into $1 (an output root): held-out KL/NLL, arithmetic, asdiv_spaced [, chains/addition]
eval_ckpts() {
  local root=$1 synth=$2; shift 2
  for p in "$@"; do
    local n; n=$(runname "$p")
    $PY scripts/eval_kl.py eval --model "$p" "${SETS[@]}" --out-dir "$root/heldout" 2>&1 | tee -a "$LOG/$(basename "$root")_eval_kl.log"
    retry run_arith "$p" "$n" "$root"
    retry run_asdiv "$p" "$n" "$root"
    if [[ $synth == yes ]]; then
      $PY scripts/run_reasoning_eval.py --model "$p" --name "$n" --batch-size 16 --out-dir "$root/synthetic" 2>&1 | tee -a "$LOG/${n}_synth.log"
    fi
    delete_snapshot "$p"
  done
}

arm_ckpts() { local n; n=$(armname "$1"); echo "models/core_loop_$n/ckpt_20M models/core_loop_$n/ckpt_40M models/core_loop_$n/ckpt_60M models/core_loop_$n/ckpt_80M models/core_loop_$n"; }

train_arm() {   # $1 = L | C1 ; same data order, same settings; only the mechanism differs
  local arm=$1 out="models/core_loop_$(armname "$1")" mech=(--mechanism none) resume=""
  [[ $arm == L ]] && mech=(--mechanism core_loop --T "$L_T" --core-start 8 --core-end 15)
  [[ -f $out/train_state.pt ]] && { resume="--resume"; echo "resuming $arm from $out/train_state.pt"; }
  test -f "$DATA" || { echo "run the data stage first"; exit 1; }
  $PY scripts/train_loop.py --student $BASE --out "$out" "${mech[@]}" --train-ids "$DATA" --tokens $TOKENS \
      --kl-weight 0.9 --ce-weight 0.1 --hidden-weight 0 --temperature 1.0 \
      --lr 3e-5 --min-lr-frac 0.1 --warmup-steps 100 --weight-decay 0 --grad-clip 1.0 \
      --micro-batch 1 --accum 32 --seq-len 1024 --seed "$SEED" --dtype bfloat16 --save-dtype bfloat16 \
      --save-every 610 --ckpt-every-tokens 20_000_000 --log-every 10 $resume $EXTRA_TRAIN 2>&1 | tee -a "$LOG/train_$(armname "$arm").log"
}

case "${1:-}" in
  preflight)
    df -h . | tail -1; quota -s 2>/dev/null | sed -n 2,4p || true
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    test -f $BASE/model.safetensors && echo "base ok: $BASE" ;;
  diagnostics)
    $PY scripts/teacher_routing_diagnostics.py routing --selection $BASE/selection.json "${SETS[@]:2}" --out-dir $OUT/diag 2>&1 | tee -a "$LOG/diag_routing.log"
    $PY scripts/teacher_routing_diagnostics.py pruned --selection $BASE/selection.json "${SETS[@]}" --out-dir $OUT/diag 2>&1 | tee -a "$LOG/diag_pruned.log" ;;
  s1-prep)
    $PY scripts/make_core_loop_ckpts.py --base $BASE --T 1 2 3 4 --core-start 8 --core-end 15 --out-root $S1 2>&1 | tee -a "$LOG/s1_prep.log" ;;
  s1-eval)
    $PY scripts/core_loop_diagnostics.py --base $BASE --T 1 2 3 4 --core-start 8 --core-end 15 \
        --set finemath=results/loop_lora_pilot/heldout_finemath_ids.pt --set fineweb=results/loop_lora_pilot/heldout_fineweb_ids.pt \
        --out $OUT/stage1/resnorm.json 2>&1 | tee -a "$LOG/s1_resnorm.log"
    eval_ckpts $OUT/stage1 no $S1/core8-15_T1 $S1/core8-15_T2 $S1/core8-15_T3 $S1/core8-15_T4 ;;
  data)
    $PY scripts/build_pilot_data.py --out "$DATA" --skip-docs $SKIP_DOCS --n-seq $N_SEQ 2>&1 | tee -a "$LOG/build_data.log" ;;
  smoke)   # 5 steps of arm L (T=$L_T); look at gpu_peak_gb and tok_per_s in the last line, then delete models/core_loop_smoke
    test -f "$DATA" || { echo "run the data stage first"; exit 1; }
    $PY scripts/train_loop.py --student $BASE --out models/core_loop_smoke --mechanism core_loop --T "$L_T" --core-start 8 --core-end 15 \
        --train-ids "$DATA" --tokens 163_840 --hidden-weight 0 --micro-batch 1 --accum 32 --warmup-steps 2 --log-every 1 \
        --save-dtype bfloat16 $EXTRA_TRAIN 2>&1 | tee "$LOG/smoke.log"
    tail -n 1 models/core_loop_smoke/train_log.jsonl ;;
  train-L) train_arm L ;;
  train-C1) train_arm C1 ;;
  eval-L) eval_ckpts "$OUT/stage2/$L_NAME" yes $(arm_ckpts L) ;;
  eval-C1) eval_ckpts "$OUT/stage2/$C1_NAME" yes $(arm_ckpts C1) ;;
  eval-L40)   # only finemath KL of L's 40M snapshot (small GPU footprint; read the memory note before running it DURING training)
    $PY scripts/eval_kl.py eval --model "models/core_loop_$L_NAME/ckpt_40M" --set finemath=results/loop_lora_pilot/heldout_finemath_ids.pt \
        --out-dir "$OUT/stage2/$L_NAME/heldout" 2>&1 | tee -a "$LOG/${L_NAME}_eval40.log" ;;
  check40) $PY scripts/check_early_stop.py --l-name "$L_NAME" 2>&1 | tee -a "$LOG/check40.log" ;;
  collect) $PY scripts/collect_core_loop.py 2>&1 | tee -a "$LOG/collect.log" ;;   # always L (T=2) vs C1', plus L4 and the seed repeat; ignores L_NAME
  *) echo "usage: $0 preflight|diagnostics|s1-prep|s1-eval|data|smoke|train-C1|train-L|eval-C1|eval-L40|check40|eval-L|collect"; exit 2 ;;
esac
