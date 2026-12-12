#!/usr/bin/env python
"""Safety net for refactoring: logits of every final depth model on a fixed batch, saved outside the repo and
compared bit for bit after each change.

  python scripts/check_logits.py save  --out ~/depth_logits_ref        # once, before the refactoring
  python scripts/check_logits.py check --ref ~/depth_logits_ref        # after every step: exit 1 on ANY difference

Models: models/depth_{C1,L2,L4,Lrand}_s{0,1} (final checkpoints). Loop arms are evaluated at T = 1..4 (T = 1 is the
stock student); C1 once. Two forwards per entry: a plain batch, and a left-padded batch with explicit position_ids
(the evaluation path). CPU, fp32 (the saved bf16 weights upcast exactly), fixed thread count: no GPU
nondeterminism. The loaded model class is recorded and compared as well.

The only model-specific call is the one that sets the number of passes of a core_loop model; it is looked up under
every name the code has had (`set_passes`, `T_override`), so the script works across the rename.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, whatever the machine offers
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM

import loops  # noqa: F401  (registers the looped Granite classes)

ARMS = [f"{a}_s{s}" for a in ("C1", "L2", "L4", "Lrand") for s in (0, 1)]
BATCH, SEQ, PAD, SEED, THREADS = 2, 48, 7, 20261212, 8


def batch(vocab):
    g = torch.Generator().manual_seed(SEED)
    ids = torch.randint(1, vocab, (BATCH, SEQ), generator=g)
    mask = torch.ones(BATCH, SEQ, dtype=torch.long)
    mask[1, :PAD] = 0  # row 1 left-padded
    ids = ids.masked_fill(mask == 0, 0)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids, mask, pos


def set_passes(model, T):
    inner = model.model
    if hasattr(inner, "set_passes"):
        inner.set_passes(T)
    else:
        inner.T_override = T   # reference was saved before the rename


def forward_all(arm):
    path = ROOT / "models" / f"depth_{arm}"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    model.config.use_cache = False
    looped = type(model).__name__ == "LoopedGraniteForCausalLM"
    ids, mask, pos = batch(model.config.vocab_size)
    out = {"class": type(model).__name__, "loop": dict(model.config.loop) if looped else None}
    with torch.no_grad():
        for T in ([1, 2, 3, 4] if looped else [None]):
            if looped:
                set_passes(model, T)
            out[f"T{T}"] = {"plain": model(input_ids=ids).logits.clone(),
                            "padded": model(input_ids=ids, attention_mask=mask, position_ids=pos).logits.clone()}
        if looped:
            set_passes(model, None)
    return out


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["save", "check"])
    p.add_argument("--out", help="save: directory outside the repo")
    p.add_argument("--ref", help="check: directory written by save")
    p.add_argument("--arms", nargs="+", default=ARMS)
    a = p.parse_args()
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    d = Path(os.path.expanduser(a.out if a.cmd == "save" else a.ref)).resolve()
    if a.cmd == "save":
        assert ROOT not in d.parents and d != ROOT, "the reference must live outside the repository"
        d.mkdir(parents=True, exist_ok=True)
    bad, summary = 0, {}
    for arm in a.arms:
        new = forward_all(arm)
        if a.cmd == "save":
            torch.save(new, d / f"{arm}.pt")
            summary[arm] = {k: ({n: digest(t) for n, t in v.items()} if k.startswith("T") or k == "TNone" else v)
                            for k, v in new.items() if k not in ("loop",)}
            print(f"saved {arm}: {new['class']}, entries {[k for k in new if k.startswith('T')]}", flush=True)
            continue
        ref = torch.load(d / f"{arm}.pt")
        status = []
        if ref["class"] != new["class"] or ref["loop"] != new["loop"]:
            status.append(f"class/config differs: {ref['class']} {ref['loop']} -> {new['class']} {new['loop']}")
        for k in (k for k in ref if k.startswith("T")):
            for n in ("plain", "padded"):
                if k not in new or not torch.equal(ref[k][n], new[k][n]):
                    diff = (ref[k][n] - new[k][n]).abs().max().item() if k in new else float("nan")
                    status.append(f"{k}/{n}: NOT bit-identical (max abs diff {diff:.3e})")
        bad += bool(status)
        print(f"{arm}: {'IDENTICAL' if not status else 'DIFFERENT'}" + "".join(f"\n    {s}" for s in status), flush=True)
    if a.cmd == "save":
        (d / "digests.json").write_text(json.dumps({"seed": SEED, "batch": [BATCH, SEQ], "pad": PAD,
                                                    "threads": THREADS, "arms": summary}, indent=1))
        print("reference written to", d)
    else:
        print("ALL BIT-IDENTICAL" if not bad else f"{bad} model(s) DIFFER")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
