#!/usr/bin/env python
"""Accuracy by reasoning depth (chains, ProofWriter, CLUTRR) on the files of scripts/build_depth_data.py.

  trained arms          : --shots 0   (zero-shot, the training format)
  untrained calibration : --shots 5   (teacher, distill_1B, math_distill_100M)
  test-time T sweep     : --T 1 2 3 4 5 6 7 8   (core_loop checkpoints only; no parameters are added by T)

Scoring: argmax over the candidates' log-probability. chains: the space token is appended and the candidates are the
digit ids 34-43; proofwriter: " True" / " False"; clutrr: " <relation>" for the 18 relations. NLL = -log p(gold) under
the full vocabulary. bf16, left padding, explicit position_ids. Looped checkpoints are loaded and asserted as looped.
"""
import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

import loops  # noqa: F401  (registers the looped Granite classes)
from loops import depth as D
from run_reasoning_eval import DIGITS, SPACE, logits_all


def candidates(tok, task):
    """(token ids appended to every prompt, [answer string], [candidate token ids])."""
    if task == "chains":
        return [SPACE], [str(i) for i in range(10)], [[i] for i in DIGITS]
    names = ["True", "False"] if task == "proofwriter" else list(D.CLUTRR_RELATIONS)
    return [], names, [D.encode(tok, " " + n) for n in names]


@torch.no_grad()
def score(model, prompts, cands, pad_id, dev, bs):
    """prompts: list of id lists; cands: list of id lists. Returns a [N, C] tensor of summed log-probs."""
    single = all(len(c) == 1 for c in cands)
    # one row per prompt if every candidate is one token, else one row per (prompt, candidate)
    rows = [(i, None, p) for i, p in enumerate(prompts)] if single else \
        [(i, j, p + c[:-1]) for i, p in enumerate(prompts) for j, c in enumerate(cands)]
    order = sorted(range(len(rows)), key=lambda k: len(rows[k][2]))  # similar lengths -> little padding
    out = torch.empty(len(prompts), len(cands))
    keep = 1 if single else max(map(len, cands))
    for b in range(0, len(order), bs):
        chunk = [rows[k] for k in order[b:b + bs]]
        lg, _, _ = logits_all(model, [r[2] for r in chunk], pad_id, dev, keep)
        lp = torch.log_softmax(lg, -1).cpu()
        for n, (i, j, _) in enumerate(chunk):
            if single:
                out[i] = lp[n, -1, [c[0] for c in cands]]
            else:
                c = cands[j]
                out[i, j] = sum(lp[n, lp.shape[1] - len(c) + t, c[t]].item() for t in range(len(c)))
    return out


def run_level(model, tok, items, task, shots, bs, dev):
    suffix, names, cands = candidates(tok, task)
    prompts = [D.encode(tok, D.prompt_text(it["question"], it["shots"][:shots])) + suffix for it in items]
    sc = score(model, prompts, cands, tok.pad_token_id, dev, bs)
    rows = []
    for it, s in zip(items, sc):
        g = names.index(it["answer"])
        pred = int(s.argmax())
        rows.append({"id": it["id"], "gold": it["answer"], "pred": names[pred], "ok": pred == g, "nll": -float(s[g])})
    return rows


def summarise(rows):
    n = len(rows)
    acc = sum(r["ok"] for r in rows) / n
    return {"n": n, "acc": acc, "se": math.sqrt(acc * (1 - acc) / n), "nll": sum(r["nll"] for r in rows) / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--shots", type=int, required=True, choices=range(6))
    ap.add_argument("--tasks", nargs="+", default=["chains", "proofwriter"], choices=["chains", "proofwriter", "clutrr"])
    ap.add_argument("--T", type=int, nargs="+", default=None, help="test-time T sweep (core_loop checkpoints only)")
    ap.add_argument("--data", default=str(ROOT / "results" / "depth_loops" / "data" / "eval"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="debug only")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfgj = Path(a.model) / "config.json"
    looped = cfgj.exists() and json.load(open(cfgj)).get("model_type") == "granite_loop"
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if "chains" in a.tasks:
        assert D.encode(tok, " ") == [SPACE] and [D.encode(tok, str(i))[0] for i in range(10)] == DIGITS
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    model.config.use_cache = False
    cls = type(model).__name__
    assert (cls == "LoopedGraniteForCausalLM") == looped, (cls, looped)  # evaluate looped checkpoints AS looped
    native_T, mech = 1, "none"
    if looped:
        lc = model.config.loop_cfg
        native_T, mech = lc.T, lc.mechanism
    if a.T:
        assert looped and mech == "core_loop" and native_T > 1, "--T needs a core_loop checkpoint"
    print(f"model class {cls}, mechanism {mech}, T={native_T}, shots={a.shots}", flush=True)

    man = json.load(open(Path(a.data) / "MANIFEST.json"))
    levels = {t: sorted(int(k.rsplit("_", 1)[1]) for k in man["files"] if k.startswith(t + "_")) for t in a.tasks}
    run = Path(a.out_dir) / f"{a.name}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(vars(a) | {
        "dtype": "bfloat16", "model_class": cls, "mechanism": mech, "native_T": native_T,
        "loop": dict(model.config.loop) if looped else None, "data_manifest": man}))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = None
    (run / "environment.json").write_text(json.dumps({
        "torch": torch.__version__, "python": platform.python_version(), "git_commit": commit,
        "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None}, indent=1))

    results = {}
    with open(run / "per_item.jsonl", "w") as fh:
        for T in (a.T or [native_T]):
            if a.T:
                model.model.T_override = T
            res = results.setdefault(str(T), {})
            for task, lvs in levels.items():
                for lv in lvs:
                    items = [json.loads(l) for l in open(Path(a.data) / f"{task}_{lv}.jsonl")][:a.limit]
                    rows = run_level(model, tok, items, task, a.shots, a.batch_size, a.device)
                    res[f"{task}_{lv}"] = summarise(rows)
                    for r in rows:
                        fh.write(json.dumps({"T": T, "level": f"{task}_{lv}", **r}) + "\n")
                    m = res[f"{task}_{lv}"]
                    print(f"{a.name} T={T} {task} {lv}: acc {m['acc']:.4f} +- {m['se']:.4f} nll {m['nll']:.3f}", flush=True)
    (run / "results.json").write_text(json.dumps({"native_T": native_T, "shots": a.shots, "limit": a.limit,
                                                  "by_T": results}, indent=1))
    print("wrote", run)


if __name__ == "__main__":
    main()
