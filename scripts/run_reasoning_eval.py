"""Evaluation-only diagnostic: variable-assignment chains + multi-number addition.

Protocol (fixed):
  varassign  primary  : append token id 225 (the 'Ġ' space token) to the prompt, read logits at the
                        last real position, argmax over the 10 digit ids 34..43.
             secondary: greedy generation, exact match of the first line of the continuation.
  addition   primary  : greedy generation, exact match of the first line of the continuation.
  both       NLL      : summed NLL of the gold answer tokens ['Ġ', digit, ...] (teacher forcing,
                        full-vocabulary softmax).
Batched, LEFT padded, explicit position_ids (cumsum of the attention mask) so padding never shifts
RoPE positions. bfloat16 weights. Looped checkpoints (granite_loop) are loaded as looped and the class is asserted.
"""
import argparse, json, math, platform, subprocess, time
from pathlib import Path

import torch, yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import loops  # noqa: F401  (registers the looped Granite classes)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "reasoning_eval" / "data"
SPACE, DIGITS = 225, list(range(34, 44))
TASKS = [("varassign", "depth", list(range(7))), ("addition", "n", [2, 3, 4, 6, 8])]


def prompt_of(it):
    return "\n\n".join(f"{s['question']} {s['answer']}" for s in it["shots"]) + "\n\n" + it["question"]


@torch.no_grad()
def logits_all(model, ids, pad_id, dev, keep=None):
    """ids: list[list[int]] -> (logits [B,L,V] float32, mask) left padded."""
    L = max(map(len, ids))
    x = torch.full((len(ids), L), pad_id, dtype=torch.long)
    m = torch.zeros((len(ids), L), dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, L - len(s):] = torch.tensor(s); m[i, L - len(s):] = 1
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=x.to(dev), attention_mask=m.to(dev), position_ids=pos.to(dev),
                **({"logits_to_keep": keep} if keep else {})).logits
    return out.float(), x, m


@torch.no_grad()
def greedy(model, tok, prompts, max_new, dev):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True) for o in out]


def first_line(t):
    return t.split("\n")[0].strip()


def run_level(model, tok, items, task, bs, dev):
    rows = []
    for b in range(0, len(items), bs):
        chunk = items[b:b + bs]
        prompts = [prompt_of(it) for it in chunk]
        p_ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
        gold = [[SPACE] + [tok.convert_tokens_to_ids(c) for c in it["answer"]] for it in chunk]
        full = [p + g for p, g in zip(p_ids, gold)]
        keep = max(len(g) for g in gold) + 1   # only the last positions are needed (saves memory)
        lg, _, _ = logits_all(model, full, tok.pad_token_id, dev, keep)
        assert lg.shape[1] >= max(len(g) for g in gold) + 1, "kept logit positions do not cover all gold answer tokens"
        lp = torch.log_softmax(lg, -1)
        L = lg.shape[1]   # = keep: logits cover the last `keep` positions only
        gens = greedy(model, tok, prompts, 4 if task == "varassign" else 8, dev)
        for i, it in enumerate(chunk):
            g = gold[i]; n = len(g)
            # token t is predicted from position (index of t) - 1; with left padding the last n tokens
            # of the row are the gold tokens.
            nll = -sum(lp[i, L - n + j - 1, g[j]].item() for j in range(n))
            r = {"id": it["id"], "gold": it["answer"], "gen": first_line(gens[i]), "nll": nll}
            r["greedy_ok"] = r["gen"] == it["answer"]
            if task == "varassign":
                at_space = lg[i, L - n]   # logits after the appended space token (position of 225)
                dl = at_space[DIGITS]
                r["pred_digit"] = str(int(dl.argmax()))
                r["argmax_ok"] = r["pred_digit"] == it["answer"]
                r["digit_mass"] = float(torch.softmax(at_space, -1)[DIGITS].sum())
            rows.append(r)
    return rows


def se(p, n):
    return math.sqrt(p * (1 - p) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="debug only")
    ap.add_argument("--out-dir", default=None, help="default: results/reasoning_eval/runs")
    a = ap.parse_args()
    dev = "cuda"
    cfgj = Path(a.model) / "config.json"
    looped = cfgj.exists() and json.load(open(cfgj)).get("model_type") == "granite_loop"
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    assert tok.encode(" ", add_special_tokens=False) == [SPACE]
    assert [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)] == DIGITS
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
    cls = type(model).__name__
    if looped:  # evaluate looped checkpoints AS looped
        assert cls == "LoopedGraniteForCausalLM", cls
    else:
        assert cls != "LoopedGraniteForCausalLM", cls
    print("model class:", cls, "dtype:", next(model.parameters()).dtype)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run = (Path(a.out_dir) if a.out_dir else ROOT / "results" / "reasoning_eval" / "runs") / f"{a.name}_{ts}"
    run.mkdir(parents=True)
    cfg = {"model": a.model, "name": a.name, "dtype": "bfloat16", "batch_size": a.batch_size,
           "limit": a.limit, "model_class": cls, "protocol": __doc__,
           "data_manifest": json.load(open(DATA / "MANIFEST.json"))}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = None
    (run / "environment.json").write_text(json.dumps({
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "python": platform.python_version(), "git_commit": commit}, indent=1))
    res = {}
    with open(run / "per_item.jsonl", "w") as fh:
        for task, tag, levels in TASKS:
            for lv in levels:
                items = [json.loads(l) for l in open(DATA / f"{task}_{tag}{lv}.jsonl")]
                if a.limit: items = items[:a.limit]
                rows = run_level(model, tok, items, task, a.batch_size, dev)
                n = len(rows)
                m = {"n": n, "greedy_acc": sum(r["greedy_ok"] for r in rows) / n,
                     "nll_mean": sum(r["nll"] for r in rows) / n}
                m["greedy_se"] = se(m["greedy_acc"], n)
                if task == "varassign":
                    m["argmax_acc"] = sum(r["argmax_ok"] for r in rows) / n
                    m["argmax_se"] = se(m["argmax_acc"], n)
                    m["digit_mass_mean"] = sum(r["digit_mass"] for r in rows) / n
                res[f"{task}_{tag}{lv}"] = m
                for r in rows:
                    fh.write(json.dumps({"level": f"{task}_{tag}{lv}", **r}) + "\n")
                print(f"{a.name} {task} {tag}={lv}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if k != "n"), flush=True)
    (run / "results.json").write_text(json.dumps(res, indent=1))
    print("wrote", run)


if __name__ == "__main__":
    main()
