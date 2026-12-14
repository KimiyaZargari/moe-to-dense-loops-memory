#!/usr/bin/env bash
# Descriptive evaluation of C1-fw / Lrand-fw (no verdict, no training):
#   1. depth files (chains 1-8, ProofWriter 0-5), 5-shot as in results/depth_loops/CALIBRATION.md; Lrand-fw at T=1,3,4
#   2. bAbI qa2 / qa1 with Lrand-fw at T = $BABI_T (lm_eval, the settings of results/heal_fw_distill1B)
#   bash results/heal_fw_depth/run_all.sh        (inside tmux; about 45 min)
# Stops at once if the preflight or the code commit fails. A failed evaluation goes to logs/failed.log and the script
# carries on. Rerun to resume: finished evaluations are skipped. Nothing here asks for input.

cd "$(dirname "$0")/../.." || exit 1
exec < /dev/null
export GIT_TERMINAL_PROMPT=0
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
PY=.venv/bin/python
OUT=results/heal_fw_depth; LOG=$OUT/logs; mkdir -p $LOG
DEPTH_T="1 3 4"                               # also DEPTH_T / BABI_T in scripts/collect_heal_depth.py
BABI_T="1 2 3 4 5 6"
BABI="babi_qa2 babi_qa1"
MODELS="heal_fw_C1_s0 heal_fw_C1_s1 heal_fw_Lrand_s0 heal_fw_Lrand_s1"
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
retry() { local i; for i in 1 2 3; do "$@" && return 0; [ $i = 3 ] || { echo "attempt $i failed; waiting 120 s"; sleep 120; }; done; return 1; }

# ---------------------------------------------------------------- 0. preflight
read -r q_used q_soft < <(quota -w 2>/dev/null | awk -v d="$(df --output=source . | tail -1)" '$1 == d { sub(/\*/, "", $2); print $2, $3 }')
[[ $q_used =~ ^[0-9]+$ && $q_soft =~ ^[1-9][0-9]*$ ]] || die "cannot read the disk quota (quota -w)"
[ $((q_used + 1048576)) -le "$q_soft" ] || die "less than 1 GiB left under the quota"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[[ $used =~ ^[0-9]+$ ]] || die "nvidia-smi gave no memory figure"
[ "$used" -lt 2000 ] || die "${used} MiB of GPU memory already in use"
for m in $MODELS; do
  [ -f models/$m/model.safetensors ] && [ ! -f models/$m/train_state.pt ] && [ ! -f models/$m/ABORTED.json ] ||
    die "models/$m is not a finished run"
done
run preflight_data env PYTHONPATH=scripts $PY - <<'PYEOF' || die "the depth files are not those of distill_1B's calibration"
import glob, hashlib, json, yaml
import collect_heal_loop as H
man = json.load(open("results/depth_loops/data/eval/MANIFEST.json"))["files"]
(cfg,) = glob.glob("results/depth_loops/calib/distill_1B_2*/config.yaml")
cfg = yaml.safe_load(open(cfg))
assert cfg["shots"] == 5 and cfg["limit"] is None and cfg["batch_size"] == 16, cfg
levels = [k for k in man if k.startswith(("chains_", "proofwriter_"))]
for k in levels:
    got = hashlib.sha256(open(f"results/depth_loops/data/eval/{k}.jsonl", "rb").read()).hexdigest()
    assert got == man[k]["sha256"] == cfg["data_manifest"]["files"][k]["sha256"], k
for t in ("babi_qa1", "babi_qa2"):
    for n in ["distill_1B"] + [f"heal_fw_{a}_s{s}" for a in ("C1", "Lrand") for s in (0, 1)]:
        assert H.load("results/heal_fw_distill1B/runs", n, t), f"no study run {n} {t}"
print(f"{len(levels)} depth files match the calibration; study runs present")
PYEOF
run test_collect env PYTHONPATH=scripts:tests $PY tests/test_heal_depth.py || die "collect test failed"
run test_core_loop $PY tests/test_core_loop.py || die "core loop test failed (covers T above the config's)"

# ---------------------------------------------------------------- 1. commit the code, so environment.json names it
FILES="$OUT/run_all.sh scripts/collect_heal_depth.py scripts/run_lm_extra_task.py tests/test_heal_depth.py"
run commit git add -f $FILES || die "git add failed"      # -f: .gitignore drops *.sh under results/
if ! git diff --cached --quiet -- $FILES; then
  run commit git commit -m "Add the depth-file and bAbI T-sweep evaluation of the FineWeb-healed models" -- $FILES ||
    die "commit failed"
fi

# ---------------------------------------------------------------- 2. depth files (C1-fw about 3 min, Lrand-fw about 10)
for m in $MODELS; do
  sweep=(); [[ $m == *_Lrand_* ]] && sweep=(--T $DEPTH_T)
  have "$OUT/depth/${m}_2*/results.json" ||
    run depth_$m retry $PY scripts/eval_depth.py --model models/$m --name $m --shots 5 --tasks chains proofwriter \
        "${sweep[@]}" --out-dir $OUT/depth
done

# ---------------------------------------------------------------- 3. bAbI T sweep (about 40 s per run, 24 runs)
for s in 0 1; do
  for T in $BABI_T; do
    for t in $BABI; do
      n=heal_fw_Lrand_s${s}_T$T
      have "$OUT/babi/${n}_${t}_2*/results.json" ||
        run ${t}_$n retry $PY scripts/run_lm_extra_task.py --model models/heal_fw_Lrand_s$s --name $n --task $t \
            --T $T --num-fewshot 5 --out-dir $OUT/babi
    done
  done
done

# ---------------------------------------------------------------- 4. collect, commit, push
have "$OUT/babi/*/samples_*.jsonl" && run per_item env PYTHONPATH=scripts $PY scripts/write_per_item.py $OUT/babi/*/
run collect env PYTHONPATH=scripts $PY scripts/collect_heal_depth.py
if [ $FAILS -ne 0 ]; then
  echo "DONE WITH $FAILS FAILURE(S): results are NOT committed. See $LOG/failed.log, then rerun this script."
  exit 1
fi
run results git add $OUT
run results git add -f $LOG/*.log $OUT/depth/*/per_item.jsonl $OUT/babi/*/per_item.jsonl
if ! git diff --cached --quiet -- $OUT; then
  run results git commit -m "Report the depth-file and bAbI T-sweep evaluation of the FineWeb-healed models" -- $OUT
fi
run push timeout 120 git push
[ $FAILS -eq 0 ] || { echo "Results collected, but their commit or push failed. If it was the push, run: git push"; exit 1; }
echo "DONE: results committed and pushed."
