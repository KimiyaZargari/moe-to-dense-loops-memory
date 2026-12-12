# Commands (run by hand, in tmux, in this order)

**Use `run_all.sh`**, the same steps as one script. These blocks are kept for reference.

Paste block 0 first: the others use its `run` function, which logs a failure to `logs/failed.log` and carries on.

## 0. Setup (paste first in every new shell)
```bash
cd /home/iailab71/zargarik1/moe-to-dense-loops-memory
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
PY=.venv/bin/python
OUT=results/selection_heal; LOG=$OUT/logs; DATA=$OUT/data; mkdir -p $LOG $DATA
run() {  # run <tag> <command...>: log, record failures, carry on
  local tag=$1; shift
  "$@" 2>&1 | tee -a "$LOG/$tag.log"; local rc=${PIPESTATUS[0]}
  [ $rc -eq 0 ] || echo "$(date -u +%FT%TZ) FAIL($rc) $tag: $*" | tee -a "$LOG/failed.log"
  return $rc
}
df -h . | tail -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader   # need < 3 GB used
```

## 1. Commit and push the rule (before any training)
Training (block 4) refuses to start until this commit is on the remote.
```bash
if run test env PYTHONPATH=scripts:tests $PY tests/test_selection_heal.py; then
  run commit git add $OUT/PREREG.md $OUT/COMMANDS.md scripts/collect_selection_heal.py tests/test_selection_heal.py
  run commit git commit -m "Pre-register the matched healing comparison of cp and doacp"
  run push git push
fi
git status -sb | head -1   # must not say "ahead"
```

## 2. Starting points and identity check
```bash
T=ibm-granite/granite-3.1-1b-a400m-base
run build_doacp $PY compress/moe_to_dense.py --method do-acp --stats models/granite_calib_stats.pt --out models/granite-1b-dense-doacp-k8-rebuild
run build_cp    $PY compress/moe_to_dense.py --method cp     --stats models/granite_calib_stats.pt --out models/granite-1b-dense-cp-k8
rm -f $DATA/identity_ok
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
```
**If this does not print IDENTICAL, stop here.**

## 3. Data (same file for every run, plus its permutation for seed 1)
```bash
run data $PY scripts/build_finemath_data.py --dataset HuggingFaceFW/fineweb-edu --dataset-config sample-10BT \
    --skip-docs 1_100_000 --n-seq 97632 --out $DATA/train_fineweb_100M.pt
run data_meta cp $DATA/train_fineweb_100M.pt.contamination.json $OUT/data_meta.json   # data/ is git-ignored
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
```

## 4. Healing runs (about 2.3 h each; rerun the block to resume a failed run)
```bash
pushed() {  # the rule and the collect script are committed, unchanged and on the remote
  local f="$OUT/PREREG.md scripts/collect_selection_heal.py" c
  git ls-files --error-unmatch $f > /dev/null 2>&1 && git diff --quiet HEAD -- $f && git fetch -q && \
  c=$(git log -1 --format=%H -- $f) && git merge-base --is-ancestor $c '@{u}'
}
refuse() { echo "$(date -u +%FT%TZ) SKIP train_$1: $2" | tee -a $LOG/failed.log; }
heal() {  # heal <name> <dense start> <token file>
  local m=models/$1
  [ -f $DATA/identity_ok ] || { refuse $1 "identity check not passed"; return; }
  pushed || { refuse $1 "PREREG not committed and pushed"; return; }
  [ -f $m/model.safetensors ] && { echo "$1 already finished"; return 0; }
  local r=""; [ -f $m/train_state.pt ] && r=--resume
  run train_$1 $PY compress/distill.py --student $2 --out $m --train-ids $3 --skip-docs 1_100_000 --tokens 99_975_168 \
      --kl-weight 0.9 --ce-weight 0.1 --hidden-weight 0.5 --hidden-every 6 --temperature 1.0 \
      --lr 3e-5 --min-lr-frac 0.1 --warmup-steps 100 --weight-decay 0 --grad-clip 1.0 \
      --micro-batch 2 --accum 16 --seq-len 1024 --seed 0 --dtype bfloat16 \
      --save-every 200 --ckpt-every-tokens 10_000_000 --log-every 10 $r
}
D=models/granite-1b-dense-doacp-k8; C=models/granite-1b-dense-cp-k8
heal heal_doacp_s0 $D $DATA/train_fineweb_100M.pt
heal heal_cp_s0    $C $DATA/train_fineweb_100M.pt
heal heal_doacp_s1 $D $DATA/train_fineweb_100M_perm1.pt
heal heal_cp_s1    $C $DATA/train_fineweb_100M_perm1.pt
```

## 5. Evaluation (14 models, about 13 min each; finished parts are skipped on rerun)
```bash
SETS="--set gsm8k=results/loop_lora_pilot/gsm8k_gold_ids.pt --set finemath=data/heldout_finemath_ids.pt --set fineweb=data/heldout_fineweb_ids.pt"
have() { compgen -G "$1" > /dev/null; }
evalone() {  # evalone <model dir> <name>
  local p=$1 n=$2 t shots
  [ -f $p/model.safetensors ] || { echo "$(date -u +%FT%TZ) SKIP missing $p" | tee -a $LOG/failed.log; return; }
  [ -f $OUT/heldout/fineweb/$n.json ] || run kl_$n $PY scripts/eval_kl.py eval --model $p $SETS --out-dir $OUT/heldout
  have "$OUT/synthetic/${n}_2*/results.json" || run synth_$n $PY scripts/run_reasoning_eval.py --model $p --name $n --batch-size 16 --out-dir $OUT/synthetic
  have "$OUT/lm_eval/${n}_arith_2*/results.json" || run arith_$n $PY scripts/run_eval.py --config configs/math_distill/arith_bf16.yaml \
      --model $p --limit 0 --run-name ${n}_arith --output-dir $OUT/lm_eval
  have "$OUT/lm_eval/${n}_asdiv_spaced_2*/results.json" || run asdiv_$n $PY scripts/run_lm_extra_task.py --model $p --name $n --out-dir $OUT/lm_eval
  for t in babi_qa1 babi_qa2 leaderboard_bbh_boolean_expressions arc_challenge piqa babi_qa3; do
    shots=5; [[ $t == leaderboard_bbh_* ]] && shots=3
    have "$OUT/runs/${n}_${t}_2*/results.json" || run ${t}_$n $PY scripts/run_lm_extra_task.py --model $p --name $n --task $t --num-fewshot $shots --out-dir $OUT/runs
  done
}
# eval_kl.py names snapshots <run>_ckpt_<N>M, so the same names are passed to the other scripts
evalone models/granite-1b-dense-doacp-k8 granite-1b-dense-doacp-k8
evalone models/granite-1b-dense-cp-k8    granite-1b-dense-cp-k8
for r in heal_doacp_s0 heal_cp_s0 heal_doacp_s1 heal_cp_s1; do
  evalone models/$r/ckpt_20M ${r}_ckpt_20M
  evalone models/$r/ckpt_50M ${r}_ckpt_50M
  evalone models/$r $r
done
```

## 6. Collect, then commit the results
```bash
run collect env PYTHONPATH=scripts $PY scripts/collect_selection_heal.py
cat $LOG/failed.log 2>/dev/null
git add $OUT && git status --short $OUT      # check the list, then:
run commit git commit -m "Report the matched healing comparison of cp and doacp"
run push git push
```
