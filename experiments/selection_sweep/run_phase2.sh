#!/usr/bin/env bash
# Phase 2 of the selection sweep: distil the paper-faithful selections one after another, evaluate, delete the weights.
#
#   experiments/selection_sweep/run_phase2.sh                  # all six, in order
#   experiments/selection_sweep/run_phase2.sh DO-ACP ACP       # only these (run in the order given)
#   experiments/selection_sweep/run_phase2.sh --dry-run [...]  # show what would happen, change nothing
#
# Order: DO-ACP, ACP, DO-CP, SF, RANDOM-S0, CP. Re-run the same command after any interruption:
#   results.json exists            -> run skipped (leftover weights are deleted)
#   train_state.pt exists          -> training resumes from it (--resume; last save <= SAVE_EVERY steps ago)
#   final model exists, no ckpt    -> training skipped, evaluation (re)run
# Stops at the first failure. Logs: results/selection_sweep/logs/<method>.log (appended, also shown on screen).
# NOT distilled (Phase 1 only): PP, PS, random seed 1, all repo-* variants.
# Settings can be overridden with P2_* environment variables (used by the tiny-model test); defaults are the real configuration.

cd "$(dirname "$0")/../.." || exit 1
exec < /dev/null
export PYTHONUNBUFFERED=1 PYTHONPATH=. HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN

PY=${P2_PY:-.venv/bin/python}
OUT=${P2_OUT:-results/selection_sweep}
TEACHER=${P2_TEACHER:-ibm-granite/granite-3.1-1b-a400m-base}
SELDIR=${P2_SELDIR:-$OUT/selections/full}                     # selections from the 101K-token calibration
TRAIN=${P2_TRAIN:-data/phase2_train_fineweb_100M_s4096.pt}
HELD=${P2_HELD:-data/heldout_fineweb_ids.pt}
WORK=${P2_WORK:-models/selection_sweep}                       # weights live here, deleted per run
SEQ=${P2_SEQ:-4096}; MICRO=1; ACCUM=${P2_ACCUM:-16}; STEPS=${P2_STEPS:-1526}; WARMUP=${P2_WARMUP:-20}
SAVE_EVERY=${P2_SAVE_EVERY:-100}                              # optimizer steps between resumable checkpoints (~5 GB each write)
TOKENS=$((STEPS * MICRO * ACCUM * SEQ))
MIN_FREE_GB=${P2_MIN_FREE_GB:-15}
ORDER=(DO-ACP ACP DO-CP SF RANDOM-S0 CP)
declare -A SELFILE=([DO-ACP]=do-acp [ACP]=acp [DO-CP]=do-cp [SF]=sf [RANDOM-S0]=random_s0 [CP]=cp)

DRY=0; METHODS=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) [ -n "${SELFILE[$a]}" ] || { echo "unknown method '$a'. Choose from: ${ORDER[*]}"; exit 2; }; METHODS+=("$a") ;;
  esac
done
[ ${#METHODS[@]} -gt 0 ] || METHODS=("${ORDER[@]}")

ts() { date -u +%FT%TZ; }
die() { echo "$(ts) STOPPED: $*" | tee -a "$OUT/logs/failed.log" 2>/dev/null || echo "STOPPED: $*"; exit 1; }
say() { echo "[$(ts)] $*"; }

DISTILL=(-m compress.distill --teacher "$TEACHER" --train-ids "$TRAIN" --tokens "$TOKENS" --seq-len "$SEQ"
         --micro-batch "$MICRO" --accum "$ACCUM" --lr 1e-4 --min-lr-frac 0.1 --warmup-steps "$WARMUP" --weight-decay 0.01
         --kl-weight 1 --ce-weight 0 --hidden-weight 0 --temperature 1 --grad-clip 1.0 --grad-checkpoint
         --save-every "$SAVE_EVERY" --log-every 10 --seed 0 --dtype bfloat16 --resume)

# ---------------------------------------------------------------- pre-flight
say "Phase 2: methods ${METHODS[*]} | $STEPS steps x $((MICRO*ACCUM)) seq x $SEQ = $TOKENS tokens per run | dry-run=$DRY"
free_gb=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
say "free disk on the partition: ${free_gb} GB (need >= ${MIN_FREE_GB}). Your quota (check it yourself, see README_phase2.md): $(quota -s 2>/dev/null | tail -1 | xargs)"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
say "GPU memory in use: ${used:-n/a} MiB"
problems=()
[ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || problems+=("less than ${MIN_FREE_GB} GB free")
[ "${used:-0}" -lt 3000 ] || problems+=("GPU already holds ${used} MiB (another job?)")
[ -f "$TRAIN" ] || problems+=("training data missing: $TRAIN (build command in README_phase2.md)")
[ -f "$HELD" ] || problems+=("held-out data missing: $HELD")
[ -f "$OUT/phase1.csv" ] || problems+=("$OUT/phase1.csv missing")
for m in "${METHODS[@]}"; do [ -f "$SELDIR/${SELFILE[$m]}.json" ] || problems+=("selection file missing: $SELDIR/${SELFILE[$m]}.json"); done
if [ ${#problems[@]} -gt 0 ]; then
  for p in "${problems[@]}"; do echo "PRE-FLIGHT: $p"; done
  [ "$DRY" = 1 ] || die "pre-flight failed"
fi
[ "$DRY" = 1 ] || mkdir -p "$OUT/logs" "$OUT/runs" "$WORK"

run() {  # run <method> <stage> <command...>: output to screen and the method's log; stop everything on failure
  local m=$1 st=$2; shift 2
  if [ "$DRY" = 1 ]; then echo "    [$st] $*"; return 0; fi
  echo "[$(ts)] -- $m: $st" | tee -a "$OUT/logs/$m.log"
  "$@" 2>&1 | tee -a "$OUT/logs/$m.log"; local rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || die "$m failed in stage '$st' (exit $rc). Fix the cause, then re-run the same command; it resumes. Log: $OUT/logs/$m.log"
}

# ---------------------------------------------------------------- runs
for m in "${METHODS[@]}"; do
  sel="$SELDIR/${SELFILE[$m]}.json"; w="$WORK/$m"; init="$w/init"; rundir="$w/run"; res="$OUT/runs/$m/results.json"
  say "=== $m (selection ${SELFILE[$m]})"
  if [ -f "$res" ]; then
    say "$m: results.json exists, skipping"
    [ "$DRY" = 1 ] || { [ -d "$w" ] && [ -n "$WORK" ] && rm -rf -- "${w:?}"; }
    continue
  fi
  trained=0; [ -f "$rundir/model.safetensors" ] && [ ! -f "$rundir/train_state.pt" ] && trained=1
  if [ "$trained" = 1 ]; then say "$m: training already finished, evaluating"
  elif [ -f "$rundir/train_state.pt" ]; then say "$m: resuming from $rundir/train_state.pt"
  else say "$m: fresh start"; fi
  t_start=$(date +%s)
  if [ "$trained" = 0 ]; then
    if [ -f "$rundir/train_state.pt" ] && [ "$DRY" = 0 ]; then
      "$PY" -c "import torch,sys; s=torch.load(sys.argv[1],map_location='cpu'); print('checkpoint ok: step',s['step'])" "$rundir/train_state.pt" ||
        { say "$m: checkpoint unreadable (interrupted while writing); removing it, the run restarts from step 0";
          rm -f -- "$rundir/train_state.pt" "$rundir/train_log.jsonl"; }
    fi
    [ -f "$init/model.safetensors" ] || run "$m" build "$PY" -m experiments.selection_sweep.build_student --selection "$sel" --out "$init" --teacher "$TEACHER"
    run "$m" train "$PY" "${DISTILL[@]}" --student "$init" --out "$rundir"
  fi
  meta=$("$PY" - "$m" "$sel" "$TRAIN" "$STEPS" "$ACCUM" "$SEQ" <<'PYEOF'
import json, sys
m, sel, train, steps, accum, seq = sys.argv[1:]
print(json.dumps({"method": m, "selection_file": sel, "train_ids": train, "steps": int(steps), "seqs_per_step": int(accum), "seq_len": int(seq)}))
PYEOF
)
  run "$m" evaluate "$PY" -m experiments.selection_sweep.eval_phase2 --name "$m" --model "$rundir" --out "$OUT" --teacher "$TEACHER" --heldout "$HELD" --meta "$meta"
  if [ "$DRY" = 0 ]; then
    cp "$rundir/train_log.jsonl" "$rundir/train_args.json" "$OUT/runs/$m/" 2>/dev/null
    [ -d "$w" ] && rm -rf -- "${w:?}"   # weights, optimizer state and the initial dense model of this run
  fi
  run "$m" summary "$PY" -m experiments.selection_sweep.collect_phase2 --out "$OUT"
  [ "$DRY" = 1 ] || say "$m: finished in $(( ($(date +%s) - t_start) / 60 )) min (weights deleted)"
done
if [ "$DRY" = 1 ]; then say "DRY RUN ONLY: nothing was built, trained or evaluated"; else say "all requested runs finished"; fi
