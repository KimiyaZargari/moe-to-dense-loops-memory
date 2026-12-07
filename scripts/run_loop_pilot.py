#!/usr/bin/env python
"""Orchestrate the 5M-token per-pass-LoRA loop pilot (docs/loop_stage_plan.md, results/loop_lora_pilot/).

  python scripts/run_loop_pilot.py list                                      # runs + exact C3 widths from the counter
  python scripts/run_loop_pilot.py train  [--only C1 L-ffn ...] [--seed 0]   # sequential training runs
  python scripts/run_loop_pilot.py eval   [--only ...] [--seed 0]            # GSM8K-gold + finemath + fineweb KL, lm_eval

Data (prepare once, see the commands in the pilot README / REPORT): every arm trains on the SAME pre-tokenised file
results/loop_lora_pilot/data/train_finemath_5M.pt (finemath-4plus, GSM8K-13-gram-filtered), read in the same order.
Identical for every run: start models/distill_1B, --tokens 5_000_000 (152 steps), --warmup-steps 10, cosine,
--hidden-weight 0 (KL 0.9 + CE 0.1), --layers all, micro-batch 1 x accum 32 (stack/block T=2 over 24 layers OOM at 2;
same 32,768 tok/step), lr base 3e-5 / alpha,beta 1e-2 / gamma 1e-3 / LoRA, Bridge, C3-new 3e-4, grad clip 1.0.
Checkpoints: models/loop_lora_pilot/<run>[_s<seed>]; logs: results/loop_lora_pilot/<run>[_s<seed>]/.
--seed S != 0: same sequences in a seeded permutation + different init (seed-noise repeat).
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PY = os.path.join(ROOT, ".venv", "bin", "python")
STUDENT = "models/distill_1B"
RES = os.path.join(ROOT, "results", "loop_lora_pilot")
TRAIN_IDS = os.path.join("results", "loop_lora_pilot", "data", "train_finemath_5M.pt")
SETS = {  # eval_kl.py --set NAME=PATH, in order of importance
    "gsm8k": os.path.join("results", "loop_lora_pilot", "gsm8k_gold_ids.pt"),
    "finemath": os.path.join("results", "loop_lora_pilot", "heldout_finemath_ids.pt"),
    "fineweb": os.path.join("results", "loop_lora_pilot", "heldout_fineweb_ids.pt"),
}


class _Cfg:  # distill_1B dims, for the counter
    hidden_size, intermediate_size, num_attention_heads, num_key_value_heads = 1024, 4096, 16, 8
    num_hidden_layers, vocab_size = 24, 49152


def runs():
    from loops import counters as c
    L = _Cfg.num_hidden_layers
    w_ffn = c.widen_for_params(_Cfg, c.loop_params(_Cfg, L, "lora_loop", 2, 16, scope="layer_ffn"))
    w_stack = c.widen_for_params(_Cfg, c.loop_params(_Cfg, L, "lora_loop", 2, 16, scope="stack"))
    R = {"C1": dict(mech="none")}
    # layer_ffn scope dropped from the pilot (user decision 2026-11-23): its C2-ffn / L-ffn runs were trained and
    # evaluated once and are kept only as a record; they are no longer in the run list or the report.
    for sc, name in (("layer_block", "block"), ("stack", "stack")):
        R[f"C2-{name}"] = dict(mech="gated_loop", scope=sc, T=2)
        R[f"L-{name}"] = dict(mech="lora_loop", scope=sc, T=2, r=16)
    # C3-5.9M = the param-matched control for L-block (+80 hidden units/layer = 5.90M params; L-block adds 5.95M)
    R["C3-5.9M"] = dict(mech="widen", widen=w_ffn)
    R["C3-stack"] = dict(mech="widen", widen=w_stack)
    return R


def extra_runs():
    """Diagnostic variants of C3-5.9M (not part of the default queue; select with --only).
    lr: new rows at the base lr 3e-5 instead of 3e-4 (is the high lr the cause?)
    init1/init2: other random init of the new rows, SAME data order and seed 0 (is the init the cause?)"""
    base = runs()["C3-5.9M"]
    return {"C3-5.9M-lr3e-5": dict(base, lora_lr=3e-5),
            "C3-5.9M-init1": dict(base, init_seed=1), "C3-5.9M-init2": dict(base, init_seed=2)}


def all_runs():
    return {**runs(), **extra_runs()}


def out_name(run, seed):
    return run if seed == 0 else f"{run}_s{seed}"


def train_cmd(run, spec, seed):
    name = out_name(run, seed)
    cmd = [PY, "scripts/train_loop.py", "--student", STUDENT, "--out", f"models/loop_lora_pilot/{name}",
           "--mechanism", spec["mech"], "--tokens", "5000000", "--warmup-steps", "10", "--hidden-weight", "0",
           "--layers", "all", "--micro-batch", "1", "--accum", "32", "--seed", str(seed),
           "--train-ids", TRAIN_IDS, "--save-every", "100000"]
    if spec["mech"] in ("gated_loop", "lora_loop"):
        cmd += ["--scope", spec["scope"], "--T", str(spec["T"])]
    if spec["mech"] == "lora_loop":
        cmd += ["--lora-rank", str(spec["r"])]
    if spec["mech"] == "widen":
        cmd += ["--widen-by", str(spec["widen"])]
    if "lora_lr" in spec:
        cmd += ["--lora-lr", str(spec["lora_lr"])]
    if "init_seed" in spec:
        cmd += ["--init-seed", str(spec["init_seed"])]
    return cmd + (["--grad-checkpoint"] if spec.get("ckpt") else [])


def ckpt_dir(name):
    return os.path.join(ROOT, "models", "loop_lora_pilot", name)


def train_one(run, spec, seed, force=False):
    """Train one run unless its weights already exist. Returns True if the checkpoint is there afterwards."""
    name = out_name(run, seed)
    rd = os.path.join(RES, name)
    os.makedirs(rd, exist_ok=True)
    ck = ckpt_dir(name)
    if os.path.exists(os.path.join(ck, "model.safetensors")) and not force:  # weights written = done
        print("skip (done):", name, flush=True)
        return True
    cmd = train_cmd(run, spec, seed)
    print(">>", " ".join(cmd), flush=True)
    with open(os.path.join(rd, "train.log"), "w") as lf:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
    for f in ("train_log.jsonl", "train_args.json", "ABORTED.json"):
        if os.path.exists(os.path.join(ck, f)):
            shutil.copy(os.path.join(ck, f), rd)
    print(f"<< {name} rc={rc}", flush=True)
    return os.path.exists(os.path.join(ck, "model.safetensors"))


def cmd_train(a):
    R = all_runs()
    if not os.path.exists(os.path.join(ROOT, TRAIN_IDS)):
        sys.exit(f"missing {TRAIN_IDS}: run scripts/build_pilot_data.py first")
    for run in a.only or list(runs()):
        train_one(run, R[run], a.seed, a.force)


def kl_eval(models, sets):
    cmd = [PY, "scripts/eval_kl.py", "eval", "--model", *models, "--out-dir", os.path.join("results", "loop_lora_pilot", "heldout")]
    for s in sets:
        cmd += ["--set", f"{s}={SETS[s]}"]
    subprocess.check_call(cmd, cwd=ROOT)


def cmd_seeds(a):
    """For every (seed, run): train, evaluate with eval_kl on --sets (default gsm8k), then DELETE the checkpoint
    (the .npz/.json per-sequence files are kept). Restart-safe: finished (npz present) runs are skipped."""
    R = all_runs()
    sets = a.sets or ["gsm8k"]
    runs_ = a.only or ["C1", "C2-block", "L-block"]
    for seed in (a.seeds or [1, 2]):
        for run in runs_:
            name = out_name(run, seed)
            have = lambda: all(os.path.exists(os.path.join(RES, "heldout", s, f"{name}.npz")) for s in sets)
            if have():
                print("skip (evaluated):", name, flush=True)
                continue
            if not train_one(run, R[run], seed):
                print("!! training failed:", name, flush=True)
                continue
            kl_eval([os.path.join("models", "loop_lora_pilot", name)], sets)
            if have() and not a.keep_ckpt:
                shutil.rmtree(ckpt_dir(name))
                print("deleted checkpoint", name, flush=True)


def cmd_eval(a):
    R = runs()
    names = [out_name(r, a.seed) for r in (a.only or list(R))]
    paths = [os.path.join("models", "loop_lora_pilot", n) for n in names
             if os.path.exists(os.path.join(ROOT, "models", "loop_lora_pilot", n, "model.safetensors"))]
    todo = ([] if a.no_base else [STUDENT]) + paths
    if not a.skip_kl:
        sets = {s: SETS[s] for s in (a.sets or SETS)}
        for s, f in sets.items():
            if not os.path.exists(os.path.join(ROOT, f)):
                sys.exit(f"missing eval set {f} ({s}); build it with scripts/eval_kl.py first")
        cmd = [PY, "scripts/eval_kl.py", "eval", "--model", *todo, "--out-dir", os.path.join("results", "loop_lora_pilot", "heldout")]
        for s, f in sets.items():
            cmd += ["--set", f"{s}={f}"]
        subprocess.check_call(cmd, cwd=ROOT)
    if not a.skip_lm:
        tpl, cfg_name = ("loop_pilot_gsm8k", "loop_pilot_gsm8k_suite") if a.lm_tasks == "gsm8k" else \
            ("loop_pilot", "loop_pilot_suite")
        # gsm8k-only: the starting student's GSM8K is already in the Stage-1 eval (same 5-shot full-test settings)
        lm_models = paths if a.lm_tasks == "gsm8k" else todo
        subprocess.check_call([PY, "scripts/make_config.py", tpl, "--size", "full", "--name", cfg_name], cwd=ROOT)
        for m in lm_models:
            n = os.path.basename(m)
            subprocess.check_call([PY, "scripts/run_eval.py", "--config",
                                   f"configs/generated/{cfg_name}.yaml", "--model", m,
                                   "--run-name", f"loop_lora_pilot_{n}", "--output-dir",
                                   os.path.join("results", "loop_lora_pilot", "lm_eval")], cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n, f in (("train", cmd_train), ("eval", cmd_eval), ("seeds", cmd_seeds), ("list", None)):
        q = sub.add_parser(n)
        q.add_argument("--seeds", type=int, nargs="*", help="seeds: seeds to run (default 1 2)")
        q.add_argument("--keep-ckpt", action="store_true", help="seeds: do not delete checkpoints after eval")
        q.add_argument("--only", nargs="*")
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--force", action="store_true")
        q.add_argument("--no-base", action="store_true", help="eval: skip the starting student (distill_1B)")
        q.add_argument("--sets", nargs="*", choices=list(SETS), help="eval: only these KL/NLL sets (default all)")
        q.add_argument("--lm-tasks", choices=["all", "gsm8k"], default="all",
                       help="eval: lm_eval suite (all = gsm8k+hellaswag+arc_easy; gsm8k = GSM8K accuracy only)")
        q.add_argument("--skip-kl", action="store_true")
        q.add_argument("--skip-lm", action="store_true")
        q.set_defaults(f=f)
    a = p.parse_args()
    if a.cmd == "list":
        for k, v in all_runs().items():
            print(k, v)
        return
    a.f(a)


if __name__ == "__main__":
    main()
