#!/usr/bin/env python
"""Training-free core-loop diagnostics on a dense student: (1) the T=1 identity ASSERT, (2) residual-stream norms
after each pass of the repeated block, (3) how far each T moves the output distribution from the student.

  python scripts/core_loop_diagnostics.py --base models/math_distill_100M --T 1 2 3 4 \
      --set finemath=results/loop_lora_pilot/heldout_finemath_ids.pt --set fineweb=results/loop_lora_pilot/heldout_fineweb_ids.pt \
      --out results/core_loop/stage1/resnorm.json

(1) For T=1 the looped model's logits must be BIT-EQUAL to the student's (fp32 and bf16, eval and train mode); the
    script asserts this and exits non-zero otherwise.  It also asserts that T>1 changes the logits and that the
    looped model has exactly the student's parameter names (no new parameters).
(2) Per pass t=1..T, token-mean L2 norm of the residual stream after the core block: ||h_t||. Reported as
    ratio_vs_input = ||h_t||/||h_0||  (h_0 = block input), ratio_vs_pass1 = ||h_t||/||h_1||, ratio_prev = ||h_t||/||h_{t-1}||
    and rel_update = mean_token ||h_t - h_{t-1}|| / ||h_{t-1}||  (how much each extra pass still changes the stream).
(3) mean per-token KL(student || looped_T) and the NLL of the held-out tokens under the looped model.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

import loops  # noqa: F401
from compress.distill import pick_device
from loops import LoopConfig
from loops.convert import convert


def load_set(path, n):
    blob = torch.load(path)
    return blob["ids"][:n].long()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="models/math_distill_100M")
    p.add_argument("--T", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=15)
    p.add_argument("--set", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--n-seq", type=int, default=32, help="sequences (x1024 tokens) per set")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    device = pick_device(a.device)
    sets = {s.split("=", 1)[0]: load_set(s.split("=", 1)[1], a.n_seq) for s in a.set}

    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32, attn_implementation="sdpa", attention_dropout=0.0).to(device).eval()
    result = {"base": a.base, "core": [a.core_start, a.core_end], "n_seq": a.n_seq, "T": {}}

    # ---- (1) identity asserts in fp32 and bf16 (the two dtypes the evaluators use), eval and train mode
    for dtype in (torch.float32, torch.bfloat16):
        ref_m = AutoModelForCausalLM.from_pretrained(a.base, dtype=dtype, attn_implementation="sdpa", attention_dropout=0.0).to(device).eval()
        lm = convert(ref_m, LoopConfig(mechanism="core_loop", T=1, core_start=a.core_start, core_end=a.core_end)).eval()
        assert set(dict(lm.named_parameters())) == set(dict(ref_m.named_parameters())), "core_loop added parameters"
        x = next(iter(sets.values()))[:2].to(device)
        with torch.no_grad():
            want = ref_m(input_ids=x).logits
            assert torch.equal(want, lm(input_ids=x).logits), f"T=1 != student ({dtype})"
            lm.train()
            assert torch.equal(want, lm(input_ids=x).logits), f"T=1 != student in train mode ({dtype})"
            lm.eval()
            lm4 = convert(ref_m, LoopConfig(mechanism="core_loop", T=4, core_start=a.core_start, core_end=a.core_end)).eval()
            assert not torch.equal(want, lm4(input_ids=x).logits), "T=4 does not change the logits"
        del lm, lm4, ref_m
        torch.cuda.empty_cache()
        print(f"ASSERT OK ({dtype}): T=1 bit-equal to the student (eval + train); T=4 differs; no new parameters", flush=True)
    result["identity_assert"] = "passed: fp32+bf16, eval+train"

    # ---- (2)+(3) per T
    for T in a.T:
        lm = convert(base, LoopConfig(mechanism="core_loop", T=T, core_start=a.core_start, core_end=a.core_end)).eval()
        res = {}
        for name, ids in sets.items():
            kl, nll, n, recs = 0.0, 0.0, 0, []
            with torch.no_grad():
                for i in range(0, len(ids), a.batch_size):   # one batch at a time: full-vocab logits are large
                    x = ids[i:i + a.batch_size].to(device)
                    lm.model.rec = {} if T > 1 else None
                    lp = F.log_softmax(lm(input_ids=x).logits[:, :-1].float(), -1)
                    if T > 1:
                        recs.append(lm.model.rec)
                        lm.model.rec = None
                    bp = F.log_softmax(base(input_ids=x).logits[:, :-1].float(), -1)
                    kl += (bp.exp() * (bp - lp)).sum().item()
                    nll += -lp.gather(-1, x[:, 1:, None]).sum().item()
                    n += x[:, 1:].numel()
            r = {"kl_student_to_looped": kl / n, "nll": nll / n, "ppl": float(np.exp(nll / n))}
            if recs:
                h = {t: float(np.mean([rc["core_h"][t] for rc in recs])) for t in recs[0]["core_h"]}
                up = {t: float(np.mean([rc["core_update"][t] for rc in recs])) for t in recs[0]["core_update"]}
                r.update({"norm": h, "rel_update": up,
                          "ratio_vs_input": {t: h[t] / h[0] for t in h if t >= 1},
                          "ratio_vs_pass1": {t: h[t] / h[1] for t in h if t >= 1},
                          "ratio_prev": {t: h[t] / h[t - 1] for t in h if t >= 1}})
            res[name] = r
            print(f"T={T} {name}: " + json.dumps({k: (v if not isinstance(v, dict) else {t: round(x, 4) for t, x in v.items()})
                                                   for k, v in r.items() if k != "norm"}), flush=True)
        result["T"][str(T)] = res
        del lm
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)
    print("wrote", a.out)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
