#!/usr/bin/env bash
# Matched healing of the cp and doacp selections, start to finish (rule: PREREG.md).
#   bash results/selection_heal/run_all.sh        (inside tmux)
# Stops at once if the pre-registration commit/push or the identity check fails. After that, a failed training or
# evaluation step goes to logs/failed.log and the script carries on. Rerun to resume: finished parts are skipped.
# Nothing here asks for input. About 13-14 h.

cd "$(dirname "$0")/../.." || exit 1
exec < /dev/null                              # nothing can read from the keyboard
export GIT_TERMINAL_PROMPT=0                  # git fails instead of asking for a password
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
PY=.venv/bin/python
OUT=results/selection_heal; LOG=$OUT/logs; DATA=$OUT/data; mkdir -p $LOG $DATA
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

# ---------------------------------------------------------------- 0. setup
df -h . | tail -1
echo "GPU memory (used, total): $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "${used:-0}" -lt 3000 ] || echo "WARNING: ${used} MiB of GPU memory already in use; training may run out of memory"

# ---------------------------------------------------------------- 1. commit and push the rule
FILES="$OUT/PREREG.md $OUT/COMMANDS.md $OUT/run_all.sh scripts/collect_selection_heal.py tests/test_selection_heal.py"
on_remote() {  # the files are committed, unchanged, and that commit is in the upstream branch
  git ls-files --error-unmatch $FILES > /dev/null 2>&1 && git diff --quiet HEAD -- $FILES &&
  git merge-base --is-ancestor "$(git log -1 --format=%H -- $FILES)" '@{u}'
}
run test env PYTHONPATH=scripts:tests $PY tests/test_selection_heal.py || die "collect test failed"
run commit git add -f $FILES || die "git add failed"   # -f: .gitignore drops *.sh under results/
if ! git diff --cached --quiet -- $FILES; then
  run commit git commit -m "Pre-register the matched healing comparison of cp and doacp" -- $FILES || die "commit failed"
fi
if ! on_remote; then
  run push timeout 120 git push || die "push failed. Push this branch yourself, then rerun"
fi
on_remote || die "the pre-registration is not on the remote"

# ---------------------------------------------------------------- 2. starting points and identity check
D=models/granite-1b-dense-doacp-k8
C=models/granite-1b-dense-cp-k8
rm -f $DATA/identity_ok
run build_doacp $PY compress/moe_to_dense.py --method do-acp --stats models/granite_calib_stats.pt --out $D-rebuild ||
  die "building doacp failed"
run build_cp $PY compress/moe_to_dense.py --method cp --stats models/granite_calib_stats.pt --out $C ||
  die "building cp failed"
run identity $PY - <<'PYEOF'
import glob, hashlib, json
from safetensors.torch import load_file
def sel(p): return json.load(open(p))["selection"]
def hashes(d): return {k: hashlib.sha256(v.contiguous().float().numpy().tobytes()).hexdigest() + str((v.dtype, tuple(v.shape)))
                       for k, v in load_file(d + "/model.safetensors").items()}
ref, new = "models/granite-1b-dense-doacp-k8", "models/granite-1b-dense-doacp-k8-rebuild"
cmpdir = sorted(glob.glob("results/selection_compare_*"))
assert len(cmpdir) == 1, cmpdir
assert sel(ref + "/selection.json") == sel(new + "/selection.json") == sel(cmpdir[0] + "/doacp/selection.json"), "doacp selection differs"
assert sel("models/granite-1b-dense-cp-k8/selection.json") == sel(cmpdir[0] + "/cp/selection.json"), "cp selection differs"
assert sel("models/distill_1B/selection.json") == sel(ref + "/selection.json"), "distill_1B selection differs"
a, b = hashes(ref), hashes(new)
bad = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
assert not bad, f"{len(bad)} tensors differ: {bad[:5]}"
open("results/selection_heal/data/identity_ok", "w").write("ok\n")
print(f"IDENTICAL: selections match, {len(a)} tensors equal")
PYEOF
[ -f $DATA/identity_ok ] || die "identity check did not print IDENTICAL (see $LOG/identity.log)"

# ---------------------------------------------------------------- 3. data
TRAIN=$DATA/train_fineweb_100M.pt
PERM=$DATA/train_fineweb_100M_perm1.pt
if [ ! -f $TRAIN.contamination.json ]; then   # written after the token file, so it marks a finished build
  run data $PY scripts/build_finemath_data.py --dataset HuggingFaceFW/fineweb-edu --dataset-config sample-10BT \
      --skip-docs 1_100_000 --n-seq 97632 --out $TRAIN
fi
run data_meta cp -f $TRAIN.contamination.json $OUT/data_meta.json   # data/ is git-ignored
run permute $PY - <<'PYEOF'
import hashlib, torch
d = "results/selection_heal/data/"
blob = torch.load(d + "train_fineweb_100M.pt")
m, ids = blob["meta"], blob["ids"]
assert m["docs_first"] == 1_100_000 and m["docs_end"] < 5_000_000 and tuple(ids.shape) == (97632, 1024), m
perm = torch.randperm(len(ids), generator=torch.Generator().manual_seed(1))
out = ids[perm].clone()
meta = dict(m, permutation_seed=1, parent_sha256=m["sha256"], sha256=hashlib.sha256(out.numpy().tobytes()).hexdigest())
torch.save({"ids": out, "meta": meta}, d + "train_fineweb_100M_perm1.pt")
print("docs", m["docs_first"], m["docs_end"], "sha", m["sha256"][:12], "->", meta["sha256"][:12])
PYEOF

# ---------------------------------------------------------------- 4. healing runs (about 2.3 h each)
heal() {  # heal <name> <dense start> <token file>
  local m=models/$1 r=""
  [ -f $m/model.safetensors ] && { echo "$1 already finished"; return; }
  [ -f $m/train_state.pt ] && r=--resume
  run train_$1 $PY compress/distill.py --student $2 --out $m --train-ids $3 --skip-docs 1_100_000 --tokens 99_975_168 \
      --kl-weight 0.9 --ce-weight 0.1 --hidden-weight 0.5 --hidden-every 6 --temperature 1.0 \
      --lr 3e-5 --min-lr-frac 0.1 --warmup-steps 100 --weight-decay 0 --grad-clip 1.0 \
      --micro-batch 2 --accum 16 --seq-len 1024 --seed 0 --dtype bfloat16 \
      --save-every 200 --ckpt-every-tokens 10_000_000 --log-every 10 $r
}
heal heal_doacp_s0 $D $TRAIN
heal heal_cp_s0    $C $TRAIN
heal heal_doacp_s1 $D $PERM
heal heal_cp_s1    $C $PERM

# ---------------------------------------------------------------- 5. evaluation (14 models, about 13 min each)
SETS="--set gsm8k=results/loop_lora_pilot/gsm8k_gold_ids.pt --set finemath=data/heldout_finemath_ids.pt --set fineweb=data/heldout_fineweb_ids.pt"
have() { compgen -G "$1" > /dev/null; }
evalone() {  # evalone <model dir> <name>
  local p=$1 n=$2 t shots
  [ -f $p/model.safetensors ] || { note_fail "SKIP evaluation, missing $p"; return; }
  [ -f $OUT/heldout/fineweb/$n.json ] || run kl_$n $PY scripts/eval_kl.py eval --model $p $SETS --out-dir $OUT/heldout
  have "$OUT/synthetic/${n}_2*/results.json" ||
    run synth_$n $PY scripts/run_reasoning_eval.py --model $p --name $n --batch-size 16 --out-dir $OUT/synthetic
  have "$OUT/lm_eval/${n}_arith_2*/results.json" ||
    run arith_$n $PY scripts/run_eval.py --config configs/math_distill/arith_bf16.yaml --model $p --limit 0 \
        --run-name ${n}_arith --output-dir $OUT/lm_eval
  have "$OUT/lm_eval/${n}_asdiv_spaced_2*/results.json" ||
    run asdiv_$n $PY scripts/run_lm_extra_task.py --model $p --name $n --out-dir $OUT/lm_eval
  for t in babi_qa1 babi_qa2 leaderboard_bbh_boolean_expressions arc_challenge piqa babi_qa3; do
    shots=5; [[ $t == leaderboard_bbh_* ]] && shots=3
    have "$OUT/runs/${n}_${t}_2*/results.json" ||
      run ${t}_$n $PY scripts/run_lm_extra_task.py --model $p --name $n --task $t --num-fewshot $shots --out-dir $OUT/runs
  done
}
# eval_kl.py names snapshots <run>_ckpt_<N>M, so the same names are passed to the other scripts
evalone $D granite-1b-dense-doacp-k8
evalone $C granite-1b-dense-cp-k8
for r in heal_doacp_s0 heal_cp_s0 heal_doacp_s1 heal_cp_s1; do
  evalone models/$r/ckpt_20M ${r}_ckpt_20M
  evalone models/$r/ckpt_50M ${r}_ckpt_50M
  evalone models/$r $r
done

# ---------------------------------------------------------------- 6. collect, then commit the results
run collect env PYTHONPATH=scripts $PY scripts/collect_selection_heal.py
if [ $FAILS -ne 0 ]; then
  echo "DONE WITH $FAILS FAILURE(S): results are NOT committed. See $LOG/failed.log, then rerun this script."
  exit 1
fi
run results git add $OUT
run results git status --short $OUT
if ! git diff --cached --quiet -- $OUT; then   # nothing new on a rerun of a finished study
  run results git commit -m "Report the matched healing comparison of cp and doacp" -- $OUT
fi
run results timeout 120 git push
[ $FAILS -eq 0 ] || { echo "Results collected, but their commit or push failed. See $LOG/failed.log."; exit 1; }
echo "DONE: results committed and pushed."
