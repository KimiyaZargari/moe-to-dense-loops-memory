#!/usr/bin/env bash
# C1-fw vs Lrand-fw healed on FineWeb-Edu from distill_1B, start to finish (rule: PREREG.md).
#   bash results/heal_fw_distill1B/run_all.sh        (inside tmux)
# Order: preflight, start values (distill_1B), commit and push the rule, training, evaluation, collect.
# Stops at once if the preflight, the start values or the pre-registration commit/push fails. After that, a failed
# training or evaluation step goes to logs/failed.log and the script carries on. Rerun to resume: finished parts are skipped.
# Nothing here asks for input. About 12-13 h.

cd "$(dirname "$0")/../.." || exit 1
exec < /dev/null                              # nothing can read from the keyboard
export GIT_TERMINAL_PROMPT=0                  # git fails instead of asking for a password
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
PY=.venv/bin/python
OUT=results/heal_fw_distill1B; LOG=$OUT/logs; mkdir -p $LOG
BASE=models/distill_1B
START=distill_1B
TRAIN=results/selection_heal/data/train_fineweb_100M.pt
RUNS="C1_s0 Lrand_s0 C1_s1 Lrand_s1"         # paired order: a seed is complete before the next one starts
TASKS="babi_qa1 babi_qa2 leaderboard_bbh_boolean_expressions arc_challenge piqa babi_qa3"
FAILS=0

note_fail() { FAILS=$((FAILS + 1)); echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG/failed.log"; }
run() {  # run <tag> <command...>: log to logs/<tag>.log, record a failure, return the command's status
  local tag=$1; shift
  echo "== $(date -u +%FT%TZ) $tag"
  "$@" 2>&1 | tee -a "$LOG/$tag.log"; local rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || note_fail "FAIL($rc) $tag: $*"
  return "$rc"
}
die() { note_fail "STOPPED: $*"; exit 1; }
have() { compgen -G "$1" > /dev/null; }

# ---------------------------------------------------------------- 0. preflight
# The limit is the user quota, not the free disk. Peak of the study: 4 runs x 4.0 GiB (4 snapshots + final) + one
# train_state.pt 3.6 GiB, plus results: 22 GiB. What models/heal_fw_* already hold (a rerun) is part of that peak.
PEAK_KIB=$((22 * 1024 * 1024))
read -r q_used q_soft < <(quota -w 2>/dev/null | awk -v d="$(df --output=source . | tail -1)" '$1 == d { sub(/\*/, "", $2); print $2, $3 }')
[[ $q_used =~ ^[0-9]+$ && $q_soft =~ ^[1-9][0-9]*$ ]] || die "cannot read the disk quota (quota -w)"
q_own=$(du -skc models/heal_fw_* 2>/dev/null | tail -1 | cut -f1)
q_peak=$((q_used - ${q_own:-0} + PEAK_KIB))
echo "quota: $((q_used / 1048576)) of $((q_soft / 1048576)) GiB used; expected peak $((q_peak / 1048576)) GiB"
[ "$q_peak" -le "$q_soft" ] || die "expected peak $((q_peak / 1048576)) GiB does not fit the $((q_soft / 1048576)) GiB quota"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[[ $used =~ ^[0-9]+$ ]] || die "nvidia-smi gave no memory figure"
[ "$used" -lt 2000 ] || die "${used} MiB of GPU memory already in use (Lrand-fw needs about 13.4 GB of 16)"
for f in $BASE/model.safetensors $BASE/train_log.jsonl $TRAIN results/selection_heal/data_meta.json results/loop_lora_pilot/gsm8k_gold_ids.pt \
         data/heldout_finemath_ids.pt data/heldout_fineweb_ids.pt; do
  [ -f "$f" ] || die "missing $f"
done
run preflight_data env PYTHONPATH=scripts $PY - <<'PYEOF' || die "the training file is not the selection_heal one"
import hashlib, json, torch
from train_loop import FileStream
want = json.load(open("results/selection_heal/data_meta.json"))
path = "results/selection_heal/data/train_fineweb_100M.pt"
dtype = torch.load(path)["ids"].dtype                       # the recorded sha256 is of the stored dtype
sha = lambda x: hashlib.sha256(x.to(dtype).numpy().tobytes()).hexdigest()
s0, s1 = FileStream(path, 1024, 0), FileStream(path, 1024, 1)
assert tuple(s0.ids.shape) == (97632, 1024) and s0.meta["sha256"] == want["sha256"] == sha(s0.ids), "not the data_meta file"
perm1 = torch.load(path.replace(".pt", "_perm1.pt"))["meta"]["sha256"]
assert sha(s1.ids) == perm1, "--seed 1 does not give the order of the perm1 file"
print("data ok; seed 0", sha(s0.ids)[:12], "seed 1", sha(s1.ids)[:12])
PYEOF
run preflight_start $PY - <<'PYEOF' || die "distill_1B's training docs reach the training file (or cannot be checked)"
import json
end = max(json.loads(l)["docs"] for l in open("models/distill_1B/train_log.jsonl"))
first = json.load(open("results/selection_heal/data_meta.json"))["docs_first"]
assert end < first == 1_100_000, (end, first)
print(f"distill_1B consumed FineWeb-Edu docs up to {end}; the training file starts at {first}")
PYEOF
run preflight_refs env PYTHONPATH=scripts $PY - <<'PYEOF' || die "reference screening runs missing"
import collect_heal_loop as H
for t in H.PRIMARY + H.SECONDARY:
    assert H.load("results/screening/runs", "teacher", t), f"no screening run teacher {t}"
from transformers import AutoConfig, AutoTokenizer
for f in (AutoConfig, AutoTokenizer):
    f.from_pretrained("ibm-granite/granite-3.1-1b-a400m-base", local_files_only=True)
print("references and teacher cache ok")
PYEOF
run test_core_loop $PY tests/test_core_loop.py || die "core loop test failed"
run test_collect env PYTHONPATH=scripts:tests $PY tests/test_heal_lrand.py || die "collect test failed"

# ---------------------------------------------------------------- 1. start values: distill_1B (about 6 min)
SETS="--set finemath=data/heldout_finemath_ids.pt --set fineweb=data/heldout_fineweb_ids.pt"
retry() { local i; for i in 1 2 3; do "$@" && return 0; [ $i = 3 ] || { echo "attempt $i failed; waiting 120 s"; sleep 120; }; done; return 1; }
measure() {  # measure <model dir> <name>: held-out KL and the six tasks (screening settings); finished parts are skipped
  local p=$1 n=$2 t shots
  [ -f $OUT/heldout/finemath/$n.json ] && [ -f $OUT/heldout/fineweb/$n.json ] ||
    run kl_$n $PY scripts/eval_kl.py eval --model $p $SETS --out-dir $OUT/heldout
  for t in $TASKS; do
    shots=5; [[ $t == leaderboard_bbh_* ]] && shots=3
    have "$OUT/runs/${n}_${t}_2*/results.json" ||
      run ${t}_$n retry $PY scripts/run_lm_extra_task.py --model $p --name $n --task $t --num-fewshot $shots --out-dir $OUT/runs
  done
}
measure $BASE $START
run start_values env PYTHONPATH=scripts $PY - <<'PYEOF' || die "start values of distill_1B are incomplete"
import collect_heal_loop as H
import numpy as np
for s in ("finemath", "fineweb"):
    np.load(f"results/heal_fw_distill1B/heldout/{s}/distill_1B.npz")
print("start values of distill_1B (%): balanced accuracy, accuracy")
for t in H.PRIMARY + H.SECONDARY:
    r = H.load("results/heal_fw_distill1B/runs", "distill_1B", t)
    assert r, f"no run for {t}"
    print(f"{t:40s} {100 * H.balanced(r):5.1f} {100 * H.acc_se(r['ok'])[0]:5.1f}")
PYEOF

# ---------------------------------------------------------------- 2. commit and push the rule
FILES="$OUT/PREREG.md $OUT/run_all.sh scripts/collect_heal_lrand.py tests/test_heal_lrand.py"
on_remote() {  # the files are committed, unchanged, and that commit is in the upstream branch
  git ls-files --error-unmatch $FILES > /dev/null 2>&1 && git diff --quiet HEAD -- $FILES &&
  git merge-base --is-ancestor "$(git log -1 --format=%H -- $FILES)" '@{u}'
}
if compgen -G "models/heal_fw_*" > /dev/null; then   # training has started: the rule is frozen
  git diff --quiet HEAD -- $FILES || die "the pre-registered files changed after training started"
fi
run commit git add -f $FILES || die "git add failed"   # -f: .gitignore drops *.sh under results/
if ! git diff --cached --quiet -- $FILES; then
  run commit git commit -m "Pre-register the FineWeb-Edu healing of Lrand-fw" -- $FILES || die "commit failed"
fi
if ! on_remote; then
  run push timeout 120 git push || die "push failed. Push this branch yourself, then rerun"
fi
on_remote || die "the pre-registration is not on the remote"

# ---------------------------------------------------------------- 3. training (C1-fw about 2.5 h, Lrand-fw about 3.3 h)
train() {  # train <C1|Lrand>_s<seed>
  local n=heal_fw_$1 arm=${1%_s*} seed=${1##*_s} m=models/heal_fw_$1 r="" mech=(--mechanism none)
  [ -f $m/ABORTED.json ] && { note_fail "$n ABORTED earlier, not retrained"; return; }
  [ -f $m/model.safetensors ] && [ ! -f $m/train_state.pt ] && { echo "$n already finished"; return; }
  [ $arm = Lrand ] && mech=(--mechanism core_loop --T 3 --T-sample 2,3,4 --core-start 8 --core-end 15)
  # an unfinished run without a readable train_state.pt (missing, or cut off by a full quota) starts from scratch
  if [ -d $m ] && ! $PY -c 'import sys, zipfile; sys.exit(not zipfile.is_zipfile(sys.argv[1]))' $m/train_state.pt; then
    echo "$n: no readable train_state.pt, removing $m and starting from scratch"; rm -rf -- $m
  fi
  [ -f $m/train_state.pt ] && r=--resume
  mkdir -p $OUT/train/$n
  run env_$n $PY - $OUT/train/$n <<'PYEOF'
import json, platform, subprocess, sys, torch, transformers
json.dump({"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0),
           "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
          open(sys.argv[1] + "/environment.json", "w"), indent=1)
PYEOF
  run train_$n $PY scripts/train_loop.py --student $BASE --out $m "${mech[@]}" --train-ids $TRAIN --tokens 99_975_168 \
      --kl-weight 0.9 --ce-weight 0.1 --hidden-weight 0 --temperature 1.0 \
      --lr 3e-5 --min-lr-frac 0.1 --warmup-steps 100 --weight-decay 0 --grad-clip 1.0 \
      --micro-batch 1 --accum 32 --seq-len 1024 --seed $seed --dtype bfloat16 --save-dtype bfloat16 \
      --save-every 610 --ckpt-every-tokens 20_000_000 --log-every 10 $r
  [ -f $m/ABORTED.json ] && note_fail "$n ABORTED (see $m/ABORTED.json)"
  cp -f $m/train_args.json $m/train_log.jsonl $OUT/train/$n/ 2>/dev/null
}
for r in $RUNS; do train $r; done

# ---------------------------------------------------------------- 4. evaluation (final models only, about 6 min each)
evalone() {  # evalone <C1|Lrand>_s<seed>
  local n=heal_fw_$1 p=models/heal_fw_$1
  if [ ! -f $p/model.safetensors ] || [ -f $p/train_state.pt ] || [ -f $p/ABORTED.json ]; then
    note_fail "SKIP evaluation, $n is not a finished run"; return
  fi
  if [[ $1 == Lrand_* ]]; then   # evaluated at T=3, after training on T in {2,3,4}
    run check_$n $PY -c "import json
assert json.load(open('$p/config.json'))['loop']['T'] == 3
seen = {json.loads(l)['T'] for l in open('$p/train_log.jsonl')}
assert seen == {2, 3, 4}, seen
print('T=3 saved; sampled', seen)" || return
  fi
  measure $p $n
}
for r in $RUNS; do evalone $r; done

# ---------------------------------------------------------------- 5. collect, then commit the results
if have "$OUT/runs/*/samples_*.jsonl"; then
  run per_item env PYTHONPATH=scripts $PY scripts/write_per_item.py $OUT/runs/*/
fi
run collect env PYTHONPATH=scripts $PY scripts/collect_heal_lrand.py
if [ $FAILS -ne 0 ]; then
  echo "DONE WITH $FAILS FAILURE(S): results are NOT committed. See $LOG/failed.log, then rerun this script."
  exit 1
fi
run results git add $OUT                                   # .gitignore keeps logs and jsonl out ...
run results git add -f $LOG/*.log $OUT/runs/*/per_item.jsonl $OUT/train/*/train_log.jsonl   # ... these go in
run results git status --short $OUT
if ! git diff --cached --quiet -- $OUT; then   # nothing new on a rerun of a finished study
  run results git commit -m "Report the FineWeb-Edu healing of Lrand-fw" -- $OUT
fi
run results timeout 120 git push
[ $FAILS -eq 0 ] || { echo "Results collected, but their commit or push failed. See $LOG/failed.log."; exit 1; }
echo "DONE: results committed and pushed."
