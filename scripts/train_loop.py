#!/usr/bin/env python
"""Continue distilling a dense student with (optionally) a looping mechanism added.

Same data stream, teacher, loss and LR schedule as compress/distill.py (imported, not copied), so
the unlooped control (--mechanism none = C1) and every looped arm see identical tokens in
identical order.  Loss = kl_w*KL(teacher||student) + ce_w*CE + hid_w*hidden-MSE.

New parameters get their own optimizer groups (see loops/ for what they are):
  alpha (gates)   lr --alpha-lr, no wd      gamma (per-iteration norm gain)  lr --gamma-lr, no wd
  LoRA A/B        lr --lora-lr, no wd       everything else                   lr --lr (wd on matrices only)
All groups follow the same warmup+cosine shape (scaled by their own peak LR).

Examples:
  # C1 control (no loop), 5M-token pilot
  python scripts/train_loop.py --student models/distill_1B --mechanism none --tokens 5_000_000 --out models/loop_pilot_c1
  # gated tied FFN loop, T=4, all layers
  python scripts/train_loop.py --student models/distill_1B --mechanism gated_loop --T 4 --out models/gated_T4
  # per-iteration LoRA on 8 middle layers
  python scripts/train_loop.py --student models/distill_1B --mechanism lora_loop --T 4 --layers middle:8 --lora-rank 16 --out models/lora_T4
  # plain core loop (no parameters): layers 0-7 once, 8-15 four times in sequence, 16-23 once; snapshots every 20M tokens
  python scripts/train_loop.py --student models/math_distill_100M --mechanism core_loop --T 4 --core-start 8 --core-end 15 \
      --train-ids <file> --tokens 99_975_168 --hidden-weight 0 --micro-batch 1 --accum 32 --save-dtype bfloat16 \
      --ckpt-every-tokens 20_000_000 --out models/core_loop_L
  # resume: same args + --resume
  # reasoning-depth runs: mixed finemath-distillation / supervised-task file; --T-sample = L-rand
  python scripts/train_loop.py --student models/math_distill_100M --mechanism core_loop --T 3 --T-sample 2,3,4 \
      --mixed-ids results/depth_loops/data/train_mixed.pt --tokens 39_976_960 --hidden-weight 0 --micro-batch 1 --accum 32 ...

Outputs (in --out): HF checkpoint (fp32; loopable via `import loops`), tokenizer, selection.json,
train_args.json, train_log.jsonl.  The resumable train_state.pt is deleted when training finishes.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import loops  # noqa: F401  (registers the looped model class)
from compress.distill import PackedStream, hidden_loss, int_arg, lm_losses, lr_at, pick_device, save_snapshot
from loops import LoopConfig
from loops.convert import convert
from loops.depth import T_for_step


class FileStream:
    """Reads a pre-tokenised [N, seq_len] file in order, so every arm sees byte-identical data in identical order.
    seed != 0: a fixed seeded permutation of the same sequences (used for the seed-noise repeats).
    `docs_consumed` is the index of the next sequence (checkpoint/resume position)."""

    def __init__(self, path, seq_len, seed=0, start=0):
        blob = torch.load(path)
        self.meta, ids = blob["meta"], blob["ids"].long()
        assert ids.shape[1] == seq_len, (ids.shape, seq_len)
        if seed:
            ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))]
        self.ids, self.docs_consumed = ids, start

    def next_batch(self, n):
        if self.docs_consumed + n > len(self.ids):
            raise RuntimeError("train-ids file exhausted")
        b = self.ids[self.docs_consumed:self.docs_consumed + n]
        self.docs_consumed += n
        return b


class MixedStream:
    """scripts/build_depth_data.py file: {'ids', 'mask', 'is_task'}. Read in order; finemath sequences are distilled,
    task sequences are supervised on the masked answer tokens. seed != 0 permutes the order WITHIN each of the two
    kinds, so the positions of the task sequences (and the mix of every optimizer step) are the same for every seed.
    `docs_consumed` is the index of the next sequence (checkpoint/resume position)."""

    def __init__(self, path, seq_len, seed=0, start=0):
        blob = torch.load(path)
        self.meta, self.ids, self.mask, self.is_task = blob["meta"], blob["ids"].long(), blob["mask"], blob["is_task"]
        assert self.ids.shape[1] == seq_len, (self.ids.shape, seq_len)
        self.order = torch.arange(len(self.ids))
        if seed:
            g = torch.Generator().manual_seed(seed)
            for kind in (False, True):
                pos = (self.is_task == kind).nonzero().flatten()
                self.order[pos] = pos[torch.randperm(len(pos), generator=g)]
        self.docs_consumed = start

    def next(self):
        """(ids [1, S], mask [1, S], is_task) of the next sequence."""
        if self.docs_consumed >= len(self.ids):
            raise RuntimeError("mixed-ids file exhausted")
        i = int(self.order[self.docs_consumed])
        self.docs_consumed += 1
        return self.ids[i:i + 1], self.mask[i:i + 1], bool(self.is_task[i])


def answer_ce(logits, ids, mask):
    """Mean CE over the masked tokens (token t is predicted at position t-1)."""
    m = mask[:, 1:]
    return torch.nn.functional.cross_entropy(logits[:, :-1][m].float(), ids[:, 1:][m])


def build_model(args, device):
    """Load the student (dropout off) and wrap it with the chosen mechanism."""
    student = AutoModelForCausalLM.from_pretrained(
        args.student, dtype=torch.float32, attn_implementation="sdpa", attention_dropout=0.0)
    if args.mechanism != "none":
        lc = LoopConfig(mechanism=args.mechanism, scope=args.scope, T=1 if args.mechanism == "widen" else args.T,
                        layers=_layers(args.layers), lora_rank=args.lora_rank, ghost_eps=args.ghost_eps,
                        widen_by=args.widen_by, core_start=args.core_start, core_end=args.core_end,
                        init_seed=args.seed if args.init_seed is None else args.init_seed)
        student = convert(student, lc)
    student.to(device).train()
    student.config.use_cache = False
    return student


def _layers(s):
    return s if (s == "all" or s.startswith("middle:")) else [int(i) for i in s.split(",")]


def param_groups(model, args):
    """base-decay / base-no-decay / alpha (gates alpha, beta) / gamma (per-pass norm gains) / bridge / lora
    (LoRA A/B and the C3 widened FFN rows). Frozen parameters (stack bridge-norm weight) are left out."""
    g = {"decay": [], "no_decay": [], "alpha": [], "gamma": [], "bridge": [], "lora": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".loop." in n:
            leaf = n.rsplit(".", 1)[-1]
            key = ("alpha" if leaf in ("alpha", "beta") else "gamma" if leaf.startswith("gamma")
                   else "bridge" if ".bridge." in n else "lora")
            g[key].append(p)
        else:
            g["decay" if p.ndim >= 2 else "no_decay"].append(p)
    spec = [("decay", args.lr, args.weight_decay), ("no_decay", args.lr, 0.0),
            ("alpha", args.alpha_lr, 0.0), ("gamma", args.gamma_lr, 0.0),
            ("bridge", args.bridge_lr, 0.0), ("lora", args.lora_lr, 0.0)]
    return [{"params": g[k], "lr": lr, "base_lr": lr, "weight_decay": wd, "name": k}
            for k, lr, wd in spec if g[k]]


def loop_layers(model):
    return [(i, l) for i, l in enumerate(model.model.layers) if getattr(l, "looped", False)]


def update_ghost(model, eps):
    """Drop the backward-only surrogate gate once all its gates have left zero (per layer; model-level for stack)."""
    if not eps:
        return
    with torch.no_grad():
        for _, l in loop_layers(model):
            if l.ghost_eps > 0 and l.loop.alpha.abs().min().item() > eps:
                l.ghost_eps = 0.0
        if getattr(model.model, 'is_stack', False) and model.model.ghost_eps > 0 and model.model.loop.beta.abs().min().item() > eps:
            model.model.ghost_eps = 0.0


def loop_stats(model):
    """Gate values per pass (mean |alpha| over looped layers, or beta), gamma/LoRA/Bridge magnitudes."""
    ls = loop_layers(model)
    out = {}
    with torch.no_grad():
        if ls:
            a = torch.stack([l.loop.alpha.detach().float() for _, l in ls])  # [K, T-1]
            out.update({"alpha_mean": a.mean(0).tolist(), "alpha_absmean": a.abs().mean(0).tolist(),
                        "alpha_min": a.min().item(), "alpha_max": a.max().item(),
                        "ghost_active_layers": sum(l.ghost_eps > 0 for _, l in ls)})
            if ls[0][1].loop.gamma is not None:
                out["gamma_dev"] = torch.stack([(l.loop.gamma.float() - 1).abs().mean() for _, l in ls]).mean().item()
        if getattr(model.model, 'is_stack', False):
            sl = model.model.loop
            W = sl.bridge.weight.float()
            out["beta"] = sl.beta.detach().float().tolist()
            out["alpha_absmean"] = sl.beta.detach().abs().float().tolist()  # unified "gate" key for plots
            out["bridge_dev"] = ((W - torch.eye(W.shape[0], device=W.device)).norm() / W.shape[0] ** 0.5).item()
            out["ghost_active_layers"] = int(model.model.ghost_eps > 0)
        lora_layers = [l for l in model.model.layers if getattr(l, "loop", None) is not None
                       and getattr(l.loop, "rank", 0) > 0]
        if lora_layers:
            out["lora_B_norm"] = torch.stack(
                [torch.cat([getattr(l.loop, f"B_{p}").float().flatten() for p in ("gate", "up", "down")]).norm()
                 for l in lora_layers]).mean().item()
    return out


def set_recording(model, on):
    """Turn per-pass norm recording on (fresh dicts) / off on every module that supports it."""
    for m in [model.model] + list(model.model.layers):
        if hasattr(m, "rec"):
            m.rec = {} if on else None


def pass_norm_stats(model):
    """||h_t||/||h_1|| and LoRA-out/base-out norm ratio per pass t>=2 from the recorded forward."""
    out = {}
    if getattr(model.model, 'is_core', False):
        hn = (model.model.rec or {}).get("core_h", {})
        if 1 in hn:
            out["h_ratio"] = [hn[t] / hn[1] for t in sorted(hn) if t >= 2]          # ||h_t||/||h_1|| (abort rule)
            out["core_h"] = {str(t): v for t, v in hn.items()}
            out["core_update"] = {str(t): v for t, v in model.model.rec.get("core_update", {}).items()}
        return out
    if getattr(model.model, 'is_stack', False):
        hn = model.model.rec.get("h_norm", {})
        ratios = {t: v / hn[1] for t, v in hn.items() if t >= 2}
    else:
        per = {}
        for l in model.model.layers:
            hn = (l.rec or {}).get("h_norm", {})
            for t, v in hn.items():
                if t >= 2 and 1 in hn:
                    per.setdefault(t, []).append(v / hn[1])
        ratios = {t: sum(v) / len(v) for t, v in per.items()}
    if ratios:
        out["h_ratio"] = [ratios[t] for t in sorted(ratios)]  # index 0 = pass 2
    lr = {}
    for l in model.model.layers:
        for t, g, u, d in (l.rec or {}).get("lora_ratio", []):
            lr.setdefault(t, []).append((g + u + d) / 3)
    if lr:
        out["lora_ratio"] = [sum(lr[t]) / len(lr[t]) for t in sorted(lr)]
    return out


def group_gnorms(opt):
    return {g["name"]: torch.sqrt(sum((p.grad.float() ** 2).sum() for p in g["params"] if p.grad is not None)
                                  or torch.zeros(())).item() for g in opt.param_groups}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--student", default="models/distill_1B")
    p.add_argument("--out", required=True)
    # mechanism
    p.add_argument("--mechanism", default="none", choices=["none", "gated_loop", "lora_loop", "widen", "core_loop"],
                   help="none = C1; widen = C3 (param-matched untied FFN widening, --widen-by); core_loop = plain "
                        "repetition of layers [--core-start, --core-end] --T times (no new parameters)")
    p.add_argument("--core-start", type=int, default=8, help="core_loop: first repeated layer (inclusive)")
    p.add_argument("--core-end", type=int, default=15, help="core_loop: last repeated layer (inclusive)")
    p.add_argument("--scope", default="layer_ffn", choices=["layer_ffn", "layer_block", "stack"])
    p.add_argument("--widen-by", type=int, default=0, help="C3: extra FFN hidden units per layer")
    p.add_argument("--T", type=int, default=None,
                   help="total iterations (1 = student). Default 2; 4 for core_loop")
    p.add_argument("--layers", default="all", help="all | middle:K | comma-separated layer indices")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--ghost-eps", type=float, default=1e-2, help="backward-only surrogate gate; 0 disables")
    # data (identical across arms: same skip-docs, deterministic stream, no shuffle)
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--split", default="train")
    p.add_argument("--text-field", default="text")
    p.add_argument("--skip-docs", type=int_arg, default=1_500_000,
                   help="past the docs used by the 200M/1B distill runs (<=~1.1M); held-out eval uses >=5M")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--train-ids", default=None,
                   help="pre-tokenised token file ({'ids': [N, seq_len]}, scripts/build_pilot_data.py); overrides the "
                        "streaming dataset. --seed != 0 reads the SAME sequences in a seeded permutation.")
    p.add_argument("--mixed-ids", default=None,
                   help="mixed distillation + supervised-task file (scripts/build_depth_data.py train); needs "
                        "--micro-batch 1 and --hidden-weight 0")
    p.add_argument("--task-weight", type=float, default=1.0, help="weight of the answer CE on task sequences")
    p.add_argument("--T-sample", default=None,
                   help="core_loop only, e.g. 2,3,4: draw T per optimizer step (a function of seed and step). The saved "
                        "checkpoint keeps --T as its evaluation T")
    # optimisation
    p.add_argument("--tokens", type=int_arg, default=400_000_000)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5, help="base-weight LR (same as Stage-1 distill)")
    p.add_argument("--alpha-lr", type=float, default=1e-2)
    p.add_argument("--gamma-lr", type=float, default=1e-3)
    p.add_argument("--lora-lr", type=float, default=3e-4, help="LoRA A/B and C3 widened rows")
    p.add_argument("--bridge-lr", type=float, default=3e-4, help="stack Bridge matrix")
    p.add_argument("--abort-norm-ratio", type=float, default=3.0, help="abort if ||h_t||/||h_1|| exceeds this")
    p.add_argument("--abort-loss-factor", type=float, default=1.5, help="abort if loss > factor * step-1 loss")
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-checkpoint", action="store_true")
    # loss (defaults = Stage-1 distill)
    p.add_argument("--kl-weight", type=float, default=0.9)
    p.add_argument("--ce-weight", type=float, default=0.1)
    p.add_argument("--hidden-weight", type=float, default=0.5)
    p.add_argument("--hidden-every", type=int, default=6)
    p.add_argument("--temperature", type=float, default=1.0)
    # io
    p.add_argument("--save-every", type=int, default=500, help="optimizer steps between resumable train_state.pt writes")
    p.add_argument("--ckpt-every-tokens", type=int_arg, default=0,
                   help="also write a --save-dtype-independent bf16 snapshot <out>/ckpt_<k*N/1e6>M every N tokens (0 = off); "
                        "the final model goes to --out")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16", help="autocast dtype")
    p.add_argument("--save-dtype", default="float32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-seed", type=int, default=None,
                   help="seed for the NEW parameters only (LoRA A, C3 rows); default = --seed. Lets a run vary the init "
                        "while keeping data order fixed.")
    args = p.parse_args()
    if args.T is None:
        args.T = 4 if args.mechanism == "core_loop" else 2
    if args.mechanism == "core_loop" and args.hidden_weight > 0:
        p.error("core_loop does not return hidden states: use --hidden-weight 0")
    if args.mixed_ids and (args.train_ids or args.micro_batch != 1 or args.hidden_weight > 0):
        p.error("--mixed-ids excludes --train-ids and needs --micro-batch 1 --hidden-weight 0")
    T_choices = [int(x) for x in args.T_sample.split(",")] if args.T_sample else None
    if T_choices and (args.mechanism != "core_loop" or args.T < 2 or min(T_choices) < 1):
        p.error("--T-sample needs --mechanism core_loop and --T >= 2")

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)
    use_teacher = args.kl_weight > 0 or args.hidden_weight > 0
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "train_state.pt")

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    student = build_model(args, device)
    if args.grad_checkpoint:
        student.gradient_checkpointing_enable()

    teacher = None
    if use_teacher:
        teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=dtype, attn_implementation="sdpa")
        teacher.to(device).eval().requires_grad_(False)
        assert teacher.config.vocab_size == student.config.vocab_size
        assert teacher.config.num_hidden_layers == student.config.num_hidden_layers

    n_layers = student.config.num_hidden_layers
    h_layers = sorted(set(range(args.hidden_every, n_layers + 1, args.hidden_every)) | {n_layers})
    if args.hidden_weight <= 0:
        h_layers = []

    groups = param_groups(student, args)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=(device == "cuda"))

    toks_per_step = args.micro_batch * args.accum * args.seq_len
    total_steps = max(1, args.tokens // toks_per_step)

    snap_at = {}  # optimizer steps (< total_steps) after which a bf16 snapshot is written
    if args.ckpt_every_tokens:
        k = 1
        while k * args.ckpt_every_tokens // toks_per_step < total_steps:
            snap_at[k * args.ckpt_every_tokens // toks_per_step] = k * args.ckpt_every_tokens
            k += 1
    step, docs_consumed = 0, (0 if (args.train_ids or args.mixed_ids) else args.skip_docs)
    if args.resume and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location="cpu")
        student.load_state_dict(st["student"])
        opt.load_state_dict(st["opt"])
        step, docs_consumed = st["step"], st["docs_consumed"]
        print(f"resumed from step {step} (docs consumed {docs_consumed})")
    update_ghost(student, args.ghost_eps)

    if args.mixed_ids:
        stream = MixedStream(args.mixed_ids, args.seq_len, args.seed, docs_consumed)
        args.train_ids_sha256 = stream.meta["sha256"]
        assert len(stream.ids) >= total_steps * args.accum, "mixed-ids file too short"
    elif args.train_ids:  # pre-tokenised file shared by all arms (docs_consumed = next sequence index)
        stream = FileStream(args.train_ids, args.seq_len, args.seed, docs_consumed)
        args.train_ids_sha256 = stream.meta["sha256"]
        assert len(stream.ids) >= total_steps * args.micro_batch * args.accum, "train-ids file too short"
    else:
        stream = PackedStream(tokenizer, args.dataset, args.dataset_config, args.split,
                              args.text_field, args.seq_len, docs_consumed)

    n_params = sum(q.numel() for q in student.parameters())
    n_new = sum(q.numel() for n, q in student.named_parameters() if ".loop." in n)
    print(f"student {n_params/1e6:.1f}M params ({n_new/1e6:.3f}M new loop params) | mechanism {args.mechanism} "
          f"T={args.T if args.mechanism != 'none' else 1} | {toks_per_step:,} tok/step x {total_steps} steps = "
          f"{total_steps*toks_per_step/1e6:.1f}M tokens | groups {[g['name'] for g in groups]}", flush=True)

    with open(os.path.join(args.out, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log_f = open(os.path.join(args.out, "train_log.jsonl"), "a")

    def checkpoint():
        torch.save({"student": student.state_dict(), "opt": opt.state_dict(),
                    "step": step, "docs_consumed": stream.docs_consumed}, ckpt_path)

    t0 = time.time()
    meter = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "hid": 0.0}
    recent = []  # last logged losses, for the spike flag
    loss0, aborted = None, None
    task = {"ce": 0.0, "n": 0}  # mixed runs: answer CE of the task sequences since the last log line
    while step < total_steps:
        sched = lr_at(step, total_steps, args.warmup_steps, 1.0, args.min_lr_frac)  # shape in [0,1]
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * sched

        will_log = (step + 1) % args.log_every == 0 or step + 1 == total_steps
        if T_choices:
            student.model.T_override = T_for_step(args.seed, step, T_choices)
        for mb in range(args.accum):
            if will_log and mb == args.accum - 1 and args.mechanism not in ("none", "widen"):
                set_recording(student, True)  # per-pass norms from the last micro-batch of a logging step
            is_task = False
            if args.mixed_ids:
                ids, mask, is_task = stream.next()
                ids = ids.to(device)
            else:
                ids = stream.next_batch(args.micro_batch).to(device)
            if is_task:  # supervised: CE on the answer tokens only, no teacher forward
                with torch.autocast(device_type=device, dtype=dtype):
                    s_out = student(input_ids=ids)
                tce = answer_ce(s_out.logits, ids, mask.to(device))
                (args.task_weight * tce / args.accum).backward()
                meter["loss"] += args.task_weight * tce.item() / args.accum
                task["ce"] += tce.item()
                task["n"] += 1
                continue
            with torch.autocast(device_type=device, dtype=dtype):
                s_out = student(input_ids=ids, output_hidden_states=bool(h_layers))
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(input_ids=ids, output_hidden_states=bool(h_layers))
            want_kl = args.kl_weight > 0
            ce, kl = lm_losses(s_out.logits[:, :-1], t_out.logits[:, :-1] if want_kl else None,
                               ids[:, 1:], args.temperature, want_kl)
            loss = args.ce_weight * ce + args.kl_weight * kl
            hid = torch.zeros((), device=device)
            if h_layers:
                hid = hidden_loss(s_out.hidden_states, t_out.hidden_states, h_layers)
                loss = loss + args.hidden_weight * hid
            (loss / args.accum).backward()
            meter["loss"] += loss.item() / args.accum
            meter["kl"] += kl.item() / args.accum
            meter["ce"] += ce.item() / args.accum
            meter["hid"] += hid.item() / args.accum

        gn_groups = group_gnorms(opt) if will_log else None  # pre-clip, per group
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        update_ghost(student, args.ghost_eps)
        if loss0 is None:
            loss0 = meter["loss"]  # step-1 loss (identity start) = reference for the divergence abort

        if will_log:
            n = args.log_every if step % args.log_every == 0 else step % args.log_every
            rec = {"step": step, "tokens": step * toks_per_step, "lr": args.lr * sched, "gnorm": gnorm,
                   "gnorm_groups": gn_groups, **{k: v / n for k, v in meter.items()},
                   "tok_per_s": n * toks_per_step / (time.time() - t0), "docs": stream.docs_consumed,
                   "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
                   **loop_stats(student)}
            if args.mixed_ids:  # kl / ce above are per micro-batch of the whole step; rescale to the finemath ones
                n_mb = n * args.accum
                share = (n_mb - task["n"]) / n_mb
                rec["kl"], rec["ce"] = rec["kl"] / share if share else 0.0, rec["ce"] / share if share else 0.0
                rec["task_ce"], rec["task_seqs"] = (task["ce"] / task["n"] if task["n"] else None), task["n"]
                task = {"ce": 0.0, "n": 0}
            if T_choices:
                rec["T"] = student.model.T_override
            if getattr(student.model, 'rec', None) is not None or any(getattr(l, 'rec', None) is not None for l in student.model.layers):
                rec.update(pass_norm_stats(student))
                set_recording(student, False)
            med = sorted(recent)[len(recent) // 2] if recent else None
            rec["loss_spike"] = bool(med is not None and rec["loss"] > 3 * med)
            recent = (recent + [rec["loss"]])[-20:]
            if loss0 is not None:
                bad = []
                if rec["loss"] > args.abort_loss_factor * loss0:
                    bad.append(f"loss {rec['loss']:.4f} > {args.abort_loss_factor}x start {loss0:.4f}")
                if any(r > args.abort_norm_ratio for r in rec.get("h_ratio", [])):
                    bad.append(f"||h_t||/||h_1|| = {max(rec['h_ratio']):.2f} > {args.abort_norm_ratio}")
                if not math.isfinite(rec["loss"]):
                    bad.append("non-finite loss")
                if bad:
                    rec["aborted"] = bad
                    aborted = bad
            meter = {k: 0.0 for k in meter}
            t0 = time.time()
            extra = f" alpha|{rec['alpha_absmean'][0]:.3f}" if "alpha_absmean" in rec else ""
            if rec.get("task_ce") is not None:
                extra += f" task_ce {rec['task_ce']:.4f}"
            print(f"step {step}/{total_steps} loss {rec['loss']:.4f} kl {rec['kl']:.4f} ce {rec['ce']:.4f} "
                  f"hid {rec['hid']:.4f} |g| {gnorm:.2f}{extra} {rec['tok_per_s']:.0f} tok/s", flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if aborted:
                print("ABORT:", aborted, flush=True)
                with open(os.path.join(args.out, "ABORTED.json"), "w") as f:
                    json.dump({"step": step, "reasons": aborted}, f, indent=1)
                break

        if step in snap_at:
            nominal = snap_at[step]
            save_snapshot(student, tokenizer, os.path.join(args.out, f"ckpt_{nominal // 1_000_000}M"), args.student,
                          torch.bfloat16, {"step": step, "tokens": step * toks_per_step, "nominal_tokens": nominal,
                                           "sequences_consumed": stream.docs_consumed,
                                           "train_ids_sha256": getattr(args, "train_ids_sha256", None),
                                           "mechanism": args.mechanism, "T": args.T if args.mechanism != "none" else 1})
            print(f"snapshot ckpt_{nominal // 1_000_000}M at step {step} ({step * toks_per_step:,} tokens)", flush=True)

        if step % args.save_every == 0 and step < total_steps:
            checkpoint()

    student.to(dtype=getattr(torch, args.save_dtype)).save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    sel = os.path.join(args.student, "selection.json")
    if os.path.exists(sel):
        shutil.copy(sel, os.path.join(args.out, "selection.json"))
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print("saved", args.out, flush=True)
    log_f.close()
    os._exit(0)  # same streaming-dataset teardown workaround as distill.py


if __name__ == "__main__":
    main()
