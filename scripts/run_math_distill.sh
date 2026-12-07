#!/usr/bin/env bash
# Math-distilled base for the loop stage: distil distill_1B on ~100M finemath-4plus tokens, snapshot every 20M, evaluate.
#   bash scripts/run_math_distill.sh preflight|data|train|eval|collect|all
# Every stage logs via tee to results/math_distill/logs/. Run inside tmux (see docs in the chat message).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
STUDENT=models/distill_1B
RUN=models/math_distill_100M
DATA=results/math_distill/data/train_finemath_100M.pt
OUT=results/math_distill
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/data"
# 97,632 sequences x 1024 = 99,975,168 tokens = exactly 3051 optimizer steps of 32,768 tokens
N_SEQ=97632
TOKENS=99_975_168
# held-out sets built for the loop pilot (finemath/fineweb: docs >= 5M, never trained; GSM8K gold solutions)
SETS=(--set gsm8k=results/loop_lora_pilot/gsm8k_gold_ids.pt
      --set finemath=results/loop_lora_pilot/heldout_finemath_ids.pt
      --set fineweb=results/loop_lora_pilot/heldout_fineweb_ids.pt)

ckpts() { echo "$RUN/ckpt_20M $RUN/ckpt_40M $RUN/ckpt_60M $RUN/ckpt_80M $RUN"; }
runname() { local p=${1%/}; local b; b=$(basename "$p"); if [[ $b == ckpt_* ]]; then echo "$(basename "$(dirname "$p")")_$b"; else echo "$b"; fi; }

preflight() {
  echo "== free space"; df -h . | tail -1; quota -s 2>/dev/null | sed -n 2,4p || true
  echo "== GPU (shared: do not start if other jobs hold >3 GB)"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  for f in "$STUDENT/model.safetensors" results/loop_lora_pilot/gsm8k_gold_ids.pt results/loop_lora_pilot/heldout_finemath_ids.pt \
           results/loop_lora_pilot/heldout_fineweb_ids.pt; do test -e "$f" || { echo "MISSING $f"; exit 1; }; done
  echo "preflight ok"
}

stage_data() {
  $PY scripts/build_pilot_data.py --out "$DATA" --skip-docs 2_100_000 --n-seq $N_SEQ 2>&1 | tee -a "$LOG/build_data.log"
}

stage_train() {
  test -f "$DATA" || { echo "run the data stage first"; exit 1; }
  local resume=""
  if [[ -f $RUN/train_state.pt ]]; then resume="--resume"; echo "resuming from $RUN/train_state.pt"; fi
  $PY compress/distill.py --student $STUDENT --out $RUN --train-ids "$DATA" --tokens $TOKENS \
      --kl-weight 0.9 --ce-weight 0.1 --hidden-weight 0 --temperature 1.0 \
      --lr 3e-5 --min-lr-frac 0.1 --warmup-steps 100 --weight-decay 0 --grad-clip 1.0 \
      --micro-batch 2 --accum 16 --seq-len 1024 --seed 0 --dtype bfloat16 \
      --save-every 1000 --ckpt-every-tokens 20_000_000 --log-every 10 $resume 2>&1 | tee -a "$LOG/train.log"
}

stage_eval() {
  for p in $(ckpts); do
    if [[ $p == "$RUN" ]]; then need=$p/model.safetensors; else need=$p/snapshot.json; fi
    test -f "$need" || { echo "MISSING $need (training not finished?)"; exit 1; }
  done
  # held-out KL / NLL: GSM8K gold solutions, finemath, fineweb-edu (all checkpoints in one pass, teacher loaded once)
  $PY scripts/eval_kl.py eval --model $(ckpts) "${SETS[@]}" --out-dir $OUT/heldout 2>&1 | tee -a "$LOG/eval_kl.log"
  # arithmetic (all subtasks) + asdiv_spaced; per-sample logs give acc and the gold-answer NLL.
  # Also the synthetic sets (variable chains depth 0-6, multi-number addition n=2,3,4,6,8): digit-argmax after token 225
  # (primary for chains), greedy exact match (primary for addition), gold-answer NLL; bf16, left-padded batches.
  for p in $(ckpts); do
    n=$(runname "$p")
    $PY scripts/run_reasoning_eval.py --model "$p" --name "$n" --batch-size 16 \
        --out-dir $OUT/synthetic 2>&1 | tee -a "$LOG/eval_synth_$n.log"
    $PY scripts/run_eval.py --config configs/math_distill/arith_bf16.yaml --model "$p" --limit 0 \
        --run-name "${n}_arith" --output-dir $OUT/lm_eval 2>&1 | tee -a "$LOG/eval_arith_$n.log"
    $PY scripts/run_lm_extra_task.py --model "$p" --name "$n" --out-dir $OUT/lm_eval 2>&1 | tee -a "$LOG/eval_asdiv_$n.log"
  done
}

stage_collect() { $PY scripts/collect_math_distill.py 2>&1 | tee -a "$LOG/collect.log"; }

case "${1:-}" in
  preflight) preflight ;;
  data) stage_data ;;
  train) stage_train ;;
  eval) stage_eval ;;
  collect) stage_collect ;;
  all) preflight; stage_data; stage_train; stage_eval; stage_collect ;;
  *) echo "usage: $0 preflight|data|train|eval|collect|all"; exit 2 ;;
esac
