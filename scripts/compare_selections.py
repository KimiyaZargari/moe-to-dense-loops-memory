#!/usr/bin/env python
"""Compare MoE expert selections without building dense models (helper for teacher_routing_diagnostics.py).

  ceiling STATS                        slot share of `sf` on the calibration data for k = 8, 12, 16 (CPU)
  merge   OUT IN1 IN2 ...              pool calibrate_experts.py stats by token count (as calibrating on the concatenation)
  select  OUT_DIR FINEWEB_STATS [MIX]  write OUT_DIR/<name>/selection.json; without MIX the *_mix selections are skipped
  table   OUT_DIR                      read <name>/routing.json and <name>/pruned_teacher.json -> OUT_DIR/table.md

slot share = fraction of the teacher's top-8 routing slots that go to kept experts.

KL columns (against the full teacher): `pruned` = top-8 within the kept set, router softmax weights; `uniform` = the same
with weights 1/8; `all-kept` = every kept expert active with weight 1/k = the dense k-expert model before distillation.
For k = 8 `uniform` and `all-kept` are the same model. For sf_k16 only `all-kept` is the dense k=16 model.
"""
import json
import os
import sys

import torch

from compress.selection import select_experts

# name, method, calibration stats ("web" = FineWeb-Edu, "mix" = 50/50 finemath + FineWeb-Edu), experts kept
SELECTIONS = [("acp", "acp", "web", 8), ("cp", "cp", "web", 8), ("sf", "sf", "web", 8), ("doacp", "do-acp", "web", 8),
              ("doacp_mix", "do-acp", "mix", 8), ("sf_mix", "sf", "mix", 8), ("sf_k16", "sf", "web", 16)]
REG = 1e-3
TOP_K = 8  # routing slots per token in the teacher


def slot_share(freq, selection):
    """Mean over layers of the share of routing slots going to the kept experts (freq [L, E] sums to TOP_K per layer)."""
    return sum(freq[l, e].sum().item() / TOP_K for l, e in enumerate(selection)) / len(selection)


def merge(stats):
    n = [float(s["meta"]["tokens"]) for s in stats]
    count = [s["freq"].double() * t for s, t in zip(stats, n)]          # tokens routed to each expert [L, E]
    den = sum(count).clamp_min(1)
    out = {"cp": sum(s["cp"].double() * c for s, c in zip(stats, count)) / den,
           "rms": (sum(s["rms"].double() ** 2 * c for s, c in zip(stats, count)) / den).sqrt(),
           "freq": sum(count) / sum(n),
           "gram": sum(s["gram"].double() * t for s, t in zip(stats, n)) / sum(n)}
    out = {k: v.float() for k, v in out.items()}
    out["meta"] = {"model": stats[0]["meta"]["model"], "tokens": int(sum(n)), "pooled": [s["meta"] for s in stats]}
    return out


def table(root):
    rs, ps = ("finemath", "fineweb"), ("gsm8k", "finemath", "fineweb")
    md = ["| selection | " + " | ".join(f"slot share {s}" for s in rs) + " | "
          + " | ".join(f"pruned KL {s} (uniform)" for s in ps) + " | " + " | ".join(f"all-kept KL {s}" for s in ps) + " |",
          "|---|" + "---|" * (len(rs) + 2 * len(ps))]
    for name, _, _, _ in SELECTIONS:
        r = json.load(open(os.path.join(root, name, "routing.json")))
        p = json.load(open(os.path.join(root, name, "pruned_teacher.json")))
        share = [sum(x["kept_slot_share"] for x in r[s]) / len(r[s]) for s in rs]
        md.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in share) + " | "
                  + " | ".join(f"{p['pruned'][s]['kl']:.2f} ({p['pruned_uniform'][s]['kl']:.2f})" for s in ps) + " | "
                  + " | ".join(f"{p['pruned_all'][s]['kl']:.2f}" for s in ps) + " |")
    text = "\n".join(md) + "\n"
    open(os.path.join(root, "table.md"), "w").write(text)
    print(text)


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "merge":
        torch.save(merge([torch.load(p) for p in args[1:]]), args[0])
    elif cmd == "select":
        root, paths = args[0], dict(zip(("web", "mix"), args[1:]))
        stats = {key: torch.load(path) for key, path in paths.items()}
        for name, method, src, k in SELECTIONS:
            if src not in stats:
                print(f"{name:10s} skipped (no {src} stats given)")
                continue
            sel = select_experts(stats[src], k, method, REG)
            os.makedirs(os.path.join(root, name), exist_ok=True)
            json.dump({"method": method, "k": k, "reg": REG, "stats": paths[src], "selection": sel},
                      open(os.path.join(root, name, "selection.json"), "w"))
            print(f"{name:10s} k={k:2d} slot share on its own calibration data: {slot_share(stats[src]['freq'], sel):.3f}")
    elif cmd == "ceiling":
        stats = torch.load(args[0])
        print(f"{args[0]}: {stats['meta']['tokens']} tokens of {stats['meta'].get('dataset', 'pooled sets')}")
        for k in (8, 12, 16):
            sel = select_experts(stats, k, "sf")
            per_layer = [stats["freq"][l, e].sum().item() / TOP_K for l, e in enumerate(sel)]
            print(f"sf k={k:2d}: slot share {slot_share(stats['freq'], sel):.3f} (layers {min(per_layer):.3f} to "
                  f"{max(per_layer):.3f}; random {k}-of-{stats['freq'].shape[1]}: {k / stats['freq'].shape[1]:.3f})")
    elif cmd == "table":
        table(args[0])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
