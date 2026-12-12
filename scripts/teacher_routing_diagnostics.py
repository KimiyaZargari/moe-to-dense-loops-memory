#!/usr/bin/env python
"""Teacher routing analysis and pruned-teacher check (evaluation only; the frozen MoE teacher, no training).

!! The spec for these two checks ("as specified earlier") could not be found in the repo, docs, memory or earlier
!! session transcripts, so this is my READING of them. Please check it against what you meant.

  routing : does the teacher's router actually use the 8 experts the dense student kept (selection.json)?
            Per layer and text set, from the UNMODIFIED teacher router: share of the 8 routing slots that go to kept
            experts, share of the routing WEIGHT on kept experts, share of tokens whose whole top-8 lies inside the
            kept set, mean entropy of the top-8 weights, and each expert's load. Run on finemath AND FineWeb-Edu held-out
            text (is math text routed to dropped experts more?).
  pruned  : how much of the compression loss is already there before any distillation, and where it comes from.
            Variants of the teacher, each scored against the full teacher (KL, T=1) and by NLL/ppl on the same sets:
              full            the teacher (KL 0)
              pruned          router restricted to the kept experts (top-8 of the 8 kept => all kept experts, routing
                              softmax weights kept)  = "pure pruning" only
              pruned_uniform  the same 8 experts with EQUAL weights 1/8  = what the dense concatenation (down_proj x 1/k)
                              computes before distillation; should match models/granite-1b-dense-doacp-k8 (0 tokens)
              pruned_all      ALL kept experts active on every token, equal weights 1/n (n = experts kept in the layer) =
                              what a dense model of those n experts computes before distillation. Same as pruned_uniform
                              when n = top_k = 8; for n > 8 it runs n experts per token.

  python scripts/teacher_routing_diagnostics.py routing --selection models/distill_1B/selection.json \
      --set finemath=data/heldout_finemath_ids.pt --set fineweb=data/heldout_fineweb_ids.pt \
      --out-dir results/core_loop/diag
  python scripts/teacher_routing_diagnostics.py pruned --selection models/distill_1B/selection.json \
      --set gsm8k=results/loop_lora_pilot/gsm8k_gold_ids.pt --set finemath=... --set fineweb=... --out-dir results/core_loop/diag
"""
import argparse
import json
import os
import sys


import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from compress.distill import pick_device
from loops.evalkit import heldout_eval

TEACHER = "ibm-granite/granite-3.1-1b-a400m-base"


def load_sets(items, n_seq):
    sets = {}
    for it in items:
        name, path = it.split("=", 1)
        blob = torch.load(path)
        ids, mask = blob["ids"].long(), blob.get("mask")
        sets[name] = (ids[:n_seq] if n_seq else ids, mask[:n_seq] if (mask is not None and n_seq) else mask)
    return sets


def kept_masks(selection, n_experts, device):
    sel = json.load(open(selection))["selection"]
    m = torch.zeros(len(sel), n_experts, dtype=torch.bool)
    for l, ids in enumerate(sel):
        m[l, ids] = True
    return m.to(device)


def routers(model):
    return [l.block_sparse_moe.router for l in model.model.layers]


def patch_routers(model, kept, uniform, all_kept=False):
    """Restrict every router to its kept experts.

    uniform: replace the routing weights by 1/top_k. all_kept: select every kept expert of the layer (not top_k of them),
    each with weight 1/n; `uniform` is then implied.
    """
    for l, r in enumerate(routers(model)):
        n = int(kept[l].sum()) if all_kept else r.top_k
        def fwd(h, r=r, k=kept[l], n=n):
            logits = F.linear(h, r.weight).float()
            top, idx = logits.masked_fill(~k, float("-inf")).topk(n, dim=-1)
            w = torch.full_like(top, 1.0 / n) if uniform or all_kept else torch.softmax(top, dim=-1)
            return logits, w.type_as(h), idx
        r.forward = fwd


@torch.no_grad()
def cmd_routing(a, device):
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    E, K = teacher.config.num_local_experts, teacher.config.num_experts_per_tok
    kept = kept_masks(a.selection, E, device)
    L = len(kept)
    out = {}
    for name, (ids, _) in load_sets(a.set, a.n_seq).items():
        acc = [dict(slots=0.0, mass=0.0, covered=0.0, ent=0.0, n=0, load=torch.zeros(E, device=device)) for _ in range(L)]
        hooks = []
        for l, r in enumerate(routers(teacher)):
            def hook(m, inp, o, l=l):
                _, w, idx = o
                inside = kept[l][idx]                                 # [N, K] bool
                d = acc[l]
                d["slots"] += inside.float().sum().item()
                d["mass"] += (w.float() * inside).sum().item()
                d["covered"] += inside.all(-1).float().sum().item()
                d["ent"] += -(w.float() * w.float().clamp_min(1e-12).log()).sum().item()
                d["load"] += torch.bincount(idx.reshape(-1), minlength=E).float()
                d["n"] += idx.shape[0]
            hooks.append(r.register_forward_hook(hook))
        for i in range(0, len(ids), a.batch_size):
            teacher(input_ids=ids[i:i + a.batch_size].to(device))
        for h in hooks:
            h.remove()
        rows = []
        for l, d in enumerate(acc):
            n = d["n"]
            load = (d["load"] / (n * K)).cpu()
            rows.append({"layer": l, "kept_slot_share": d["slots"] / (n * K), "kept_weight_mass": d["mass"] / n,
                         "tokens_fully_inside": d["covered"] / n, "entropy_top8": d["ent"] / n,
                         "kept_load_share": float(load[kept[l].cpu()].sum()), "load_max": float(load.max()),
                         "load_min": float(load.min())})
        out[name] = rows
        mean = lambda k: float(np.mean([r[k] for r in rows]))
        print(f"[{name}] mean over layers: kept slot share {mean('kept_slot_share'):.3f} (uniform routing would give {kept[0].sum().item()/E:.3f}), "
              f"kept weight mass {mean('kept_weight_mass'):.3f}, tokens fully inside {mean('tokens_fully_inside'):.3f}, "
              f"entropy(top-8) {mean('entropy_top8'):.3f}", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, "routing.json"), "w"), indent=1)
    names = list(out)
    md = ["# Teacher routing vs the kept experts (selection: %s)\n" % a.selection,
          "slot = one of the 8 routing slots of a token; weight mass = sum of the routing softmax weight on kept experts.\n",
          "| layer | " + " | ".join(f"{n}: slot share / weight mass / tokens fully inside" for n in names) + " |",
          "|---|" + "---|" * len(names)]
    for l in range(L):
        md.append(f"| {l} | " + " | ".join("{:.2f} / {:.2f} / {:.2f}".format(out[n][l]["kept_slot_share"], out[n][l]["kept_weight_mass"],
                                                                         out[n][l]["tokens_fully_inside"]) for n in names) + " |")
    open(os.path.join(a.out_dir, "routing.md"), "w").write("\n".join(md) + "\n")


@torch.no_grad()
def cmd_pruned(a, device):
    full = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    E = full.config.num_local_experts
    kept = kept_masks(a.selection, E, device)
    sets = load_sets(a.set, a.n_seq)
    res = {}
    variants = {"full": None, "pruned": dict(uniform=False), "pruned_uniform": dict(uniform=True),
                "pruned_all": dict(uniform=True, all_kept=True)}
    for vname, patch in variants.items():
        if patch is None:
            model = full
        else:
            model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
            patch_routers(model, kept, **patch)
        res[vname] = {}
        for sname, (ids, mask) in sets.items():
            bs = a.batch_size * (4 if ids.shape[1] <= 512 else 1)
            r = heldout_eval(model, full, ids, device, bs, mask, progress=False)
            res[vname][sname] = {k: r[k] for k in ("kl", "nll", "ppl")}
            print(f"{vname:15s} {sname:9s} KL(full||variant) {r['kl']:.4f}  NLL {r['nll']:.4f}  ppl {r['ppl']:.3f}", flush=True)
        if model is not full:
            del model
            torch.cuda.empty_cache()
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir, "pruned_teacher.json"), "w"), indent=1)
    md = ["# Pruned-teacher check (bf16; KL is against the full teacher, T=1)\n", "| variant | " + " | ".join(f"{s} KL / NLL / ppl" for s in sets) + " |",
          "|---|" + "---|" * len(sets)]
    for v in res:
        md.append(f"| {v} | " + " | ".join("{:.4f} / {:.4f} / {:.3f}".format(res[v][s]["kl"], res[v][s]["nll"], res[v][s]["ppl"]) for s in sets) + " |")
    open(os.path.join(a.out_dir, "pruned_teacher.md"), "w").write("\n".join(md) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("routing", "pruned"):
        s = sub.add_parser(name)
        s.add_argument("--selection", default="models/distill_1B/selection.json")
        s.add_argument("--set", action="append", required=True, metavar="NAME=PATH")
        s.add_argument("--n-seq", type=int, default=256, help="sequences per set (0 = all)")
        s.add_argument("--batch-size", type=int, default=2)
        s.add_argument("--device", default="auto")
        s.add_argument("--out-dir", required=True)
    a = p.parse_args()
    device = pick_device(a.device)
    {"routing": cmd_routing, "pruned": cmd_pruned}[a.cmd](a, device)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
