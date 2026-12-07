"""Reasoning-depth experiment on CPU: formats and loss masks (real tokenizer), mixed training stream, the actual
train_loop.py / eval_depth.py on a tiny random Granite, per-step T sampling, and the pre-registered verdict code.
Run:  .venv/bin/python tests/test_depth.py   (pytest-compatible too)
"""
import json, os, random, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GraniteConfig, GraniteForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import loops  # noqa: F401,E402
from loops import LoopConfig  # noqa: E402
from loops import depth as D  # noqa: E402
from loops.convert import convert  # noqa: E402

import build_depth_data as B  # noqa: E402
import collect_depth as C  # noqa: E402
import eval_depth as E  # noqa: E402
import train_loop as TL  # noqa: E402

TOK_DIR = ROOT / "models" / "math_distill_100M"   # tokenizer files only


def tok():
    t = AutoTokenizer.from_pretrained(TOK_DIR)
    assert t.pad_token_id == 0
    return t


def tiny(seed=0, vocab=49152, layers=4):
    torch.manual_seed(seed)
    cfg = GraniteConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=layers,
                        num_attention_heads=2, num_key_value_heads=1, attention_dropout=0.0, residual_multiplier=0.22,
                        embedding_multiplier=12.0, logits_scaling=6.0, attention_multiplier=1 / 16,
                        max_position_embeddings=4096, tie_word_embeddings=True, pad_token_id=0, eos_token_id=0,
                        bos_token_id=0)
    return GraniteForCausalLM(cfg).eval()


def test_mask_is_exactly_the_answer():
    t = tok()
    for q, a in (("a=1, B=a, B=?", "1"), (D.pw_question("The cat is red.", "The cat is red."), "False")):
        ids, mask = D.encode_example(t, q, a)
        assert t.decode([i for i, m in zip(ids, mask) if m]).strip() == a, (ids, mask)
        assert sum(mask) == 1 and mask[-1]


def test_packing_matches_joined_text_and_never_splits():
    t = tok()
    sep = D.sep_ids(t)
    assert sep != D.encode(t, D.SEP)        # the trap: the stand-alone blank line is a different token
    src = B.chain_source(t, 4, random.Random(0), set())
    for _ in range(3):
        ids, mask, keys = B.build_task_sequence(t, src, 512, sep)   # asserts ids == tokenisation of the joined text
        assert len(ids) == len(mask) == 512 and len(keys) > 1 and sum(mask) == len(keys)
        assert [t.decode([ids[i]]) for i in range(512) if mask[i]] == [k[2] for k in keys]
    rows = [{"theory": f"The cat is {c}.", "statement": f"The cat is {c}.", "answer": a, "depth": 0}
            for c in ("red", "big", "kind", "cold") for a in ("True", "False")]
    ids, mask, keys = B.build_task_sequence(t, B.pw_source(t, rows, random.Random(0)), 64, sep)
    assert len(keys) >= 2 and len({k[1] for k in keys}) == len(keys)   # distinct theories within a sequence


def test_strict_balance_removes_surface_shortcuts():
    rows = []
    for i in range(400):
        neg, tneg, ans = i % 2 == 0, i % 3 == 0, "True" if (i % 7 < 5) == (i % 2 == 1) else "False"
        rows.append({"theory": f"The cat {i} is {'not ' if tneg else ''}red.",
                     "statement": f"The cat is {'not ' if neg else ''}red.", "answer": ans})
    assert D.pw_floor(B.balanced(rows, 100, random.Random(0)))[0] > 0.6           # label balance alone: shortcut left
    out = B.balanced(rows, 100, random.Random(0), "strict")
    floor, best, per = D.pw_floor(out)
    assert len(out) == 100 and floor == 0.5 and sum(r["answer"] == "True" for r in out) == 50, (floor, best, per)


def test_task_slots_and_T_sampling():
    s = D.task_slots(39040, 7808)
    assert sum(s) == 7808 and all(sum(s[i:i + 32]) in (6, 7) for i in range(0, 39040, 32))
    seq = [D.T_for_step(0, k, [2, 3, 4]) for k in range(600)]
    assert seq == [D.T_for_step(0, k, [2, 3, 4]) for k in range(600)]       # resume repeats it
    assert seq != [D.T_for_step(1, k, [2, 3, 4]) for k in range(600)]
    assert all(150 < seq.count(T) < 250 for T in (2, 3, 4))


def write_mixed(path, n=16, S=24, vocab=49152):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, vocab, (n, S), generator=g, dtype=torch.int32)
    is_task = torch.tensor(D.task_slots(n, n // 4))
    mask = torch.zeros(n, S, dtype=torch.bool)
    mask[is_task, 5] = mask[is_task, 11] = True
    torch.save({"ids": ids, "mask": mask, "is_task": is_task, "meta": {"sha256": "test"}}, path)
    return ids, mask, is_task


def test_mixed_stream_order():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pt")
        ids, _, is_task = write_mixed(p, n=64)
        read = lambda seed, start=0: _drain(TL.MixedStream(p, 24, seed, start))
        a, b, s1 = read(0), read(0), read(1)
        assert all(torch.equal(x[0], y[0]) for x, y in zip(a, b))                      # same for every arm
        assert [x[2] for x in a] == is_task.tolist() == [x[2] for x in s1]             # slot pattern fixed
        key = lambda rows: sorted(tuple(r[0][0].tolist()) for r in rows)
        assert key(a) == key(s1) and not all(torch.equal(x[0], y[0]) for x, y in zip(a, s1))
        assert torch.equal(read(1, 10)[0][0], s1[10][0])                               # resume position


def _drain(stream):
    out = []
    while stream.docs_consumed < len(stream.ids):
        out.append(stream.next())
    return out


def test_answer_ce():
    ids = torch.randint(0, 50, (1, 8))
    logits = torch.randn(1, 8, 50)
    mask = torch.zeros(1, 8, dtype=torch.bool)
    mask[0, 3] = mask[0, 6] = True
    lp = logits.log_softmax(-1)
    want = -(lp[0, 2, ids[0, 3]] + lp[0, 5, ids[0, 6]]) / 2
    assert torch.allclose(TL.answer_ce(logits, ids, mask), want)


def run_train(d, name, *flags):
    out = os.path.join(d, name)
    cmd = [sys.executable, str(ROOT / "scripts" / "train_loop.py"), "--student", os.path.join(d, "student"),
           "--teacher", os.path.join(d, "teacher"), "--out", out, "--device", "cpu", "--hidden-weight", "0",
           "--micro-batch", "1", "--accum", "4", "--seq-len", "24", "--tokens", str(4 * 24 * 4), "--log-every", "1",
           "--warmup-steps", "1", *flags]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0 and os.path.exists(os.path.join(out, "model.safetensors")), r.stdout + r.stderr
    return out, [json.loads(l) for l in open(os.path.join(out, "train_log.jsonl"))]


def test_train_and_eval_end_to_end():
    t = tok()
    with tempfile.TemporaryDirectory() as d:
        for name, seed in (("student", 0), ("teacher", 1)):
            tiny(seed).save_pretrained(os.path.join(d, name))
            t.save_pretrained(os.path.join(d, name))
        mixed = os.path.join(d, "m.pt")
        write_mixed(mixed)
        loop = ["--mechanism", "core_loop", "--core-start", "1", "--core-end", "2"]
        _, log = run_train(d, "c1", "--mixed-ids", mixed)
        assert len(log) == 4 and all(r["task_ce"] > 0 and r["task_seqs"] == 1 and r["kl"] > 0 for r in log)
        out, log = run_train(d, "lrand", "--mixed-ids", mixed, "--T", "3", "--T-sample", "2,3,4", *loop)
        assert [r["T"] for r in log] == [D.T_for_step(0, k, [2, 3, 4]) for k in range(4)]
        assert json.load(open(os.path.join(out, "config.json")))["loop"]["T"] == 3       # evaluation T
        # the pre-existing --train-ids path still runs
        old = os.path.join(d, "ids.pt")
        torch.save({"ids": torch.randint(1, 100, (16, 24), dtype=torch.int32), "meta": {"sha256": "t"}}, old)
        _, log = run_train(d, "old", "--train-ids", old)
        assert len(log) == 4 and "task_ce" not in log[0]

        # evaluation of the trained looped checkpoint: scoring and the T sweep
        m = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
        m.config.use_cache = False
        items = [{"id": i, "question": f"a={i}, b=a, b=?", "answer": str(i), "shots": []} for i in range(5)]
        native = E.run_level(m, t, items, "chains", 0, 2, "cpu")
        m.model.T_override = 3
        assert E.run_level(m, t, items, "chains", 0, 2, "cpu") == native
        m.model.T_override = 1
        one = E.run_level(m, t, items, "chains", 0, 2, "cpu")
        dense = GraniteForCausalLM.from_pretrained(out, dtype=torch.float32).eval()    # same weights, no loop
        dense_rows = E.run_level(dense, t, items, "chains", 0, 2, "cpu")
        assert all(abs(x["nll"] - y["nll"]) < 1e-4 for x, y in zip(one, dense_rows))
        assert any(abs(x["nll"] - y["nll"]) > 1e-4 for x, y in zip(one, native))


def test_score_matches_unbatched():
    """Left-padded batched candidate scoring (single- and multi-token candidates) == one sequence at a time."""
    m = tiny(vocab=100)
    prompts = [[5, 6, 7], [8, 9, 10, 11, 12, 13], [14]]
    for cands in ([[1], [2]], [[1, 2, 3], [4]]):
        got = E.score(m, prompts, cands, 0, "cpu", 4)
        for i, p in enumerate(prompts):
            for j, c in enumerate(cands):
                lp = m(input_ids=torch.tensor([p + c])).logits.log_softmax(-1)[0]
                want = sum(lp[len(p) + k - 1, c[k]].item() for k in range(len(c)))
                assert abs(got[i, j].item() - want) < 1e-4, (i, j, got[i, j].item(), want)


def test_O_pools_items():
    items = {"proofwriter_3": np.ones(500), "proofwriter_4": np.zeros(86)}
    acc, se = C.level_value(items, list(items))
    assert abs(acc - 500 / 586) < 1e-12 and abs(se - (acc * (1 - acc) / 586) ** 0.5) < 1e-12   # not (1 + 0) / 2


def test_lexical_check_finds_a_planted_word_only():
    def rows(n, seed, planted):
        rng, out = random.Random(seed), []
        for i in range(n):
            ans = rng.choice(["True", "False"])
            word = ("kind" if ans == "True" else "cold") if planted else rng.choice(["kind", "cold"])
            out.append({"theory": f"The cat is {word}.", "statement": f"The cat is {rng.choice(['red', 'big'])}.",
                        "answer": ans})
        return out
    for planted, lo, hi in ((True, 0.99, 1.0), (False, 0.44, 0.56)):
        acc, _ = B.lexical_shortcut(rows(2000, 0, planted), {"t": rows(1000, 1, planted)})
        assert lo <= acc["t"] <= hi, (planted, acc)


def seeds(rate0, rate1, levels, n=500):
    """Nested correctness: a higher rate is correct on a superset of the items."""
    u = np.random.default_rng(0).random(n)
    return [{k: (u < r).astype(float) for k in levels} for r in (rate0, rate1)]


def test_verdict_rule():
    man = {f"chains_{d}": {"floor": 0.25, "n": 500} for d in D.CHAIN_EVAL_DEPTHS}
    levels = [f"chains_{d}" for d in (4, 5, 6, 7, 8)]
    rng = np.random.default_rng(1)
    c1 = seeds(0.40, 0.42, levels)
    v = C.verdict(seeds(0.60, 0.62, levels), c1, "chains", man, rng)
    assert v["helps"] and v["D"]["gain"] > 0.15
    v = C.verdict(seeds(0.43, 0.44, levels), c1, "chains", man, rng)       # gain below 2 x seed difference
    assert not v["helps"] and not v["D"]["ok_margin"] and v["D"]["ok_both_seeds"]
    v = C.verdict(seeds(0.41, 0.80, levels), c1, "chains", man, rng)       # one arm seed does not beat both C1 seeds
    assert not v["helps"] and v["O"]["ok_margin"] and not v["O"]["ok_both_seeds"]
    v = C.verdict(seeds(0.22, 0.23, levels), seeds(0.10, 0.11, levels), "chains", man, rng)   # at the floor
    assert not v["helps"] and v["D"]["ok_margin"] and not v["D"]["ok_above_floor"]


def test_amended_verdict_rule():
    """Amended rule: D only non-inferior (-1.0 pp on the seed means), O as originally specified."""
    man = {f"chains_{d}": {"floor": 0.25, "n": 1000} for d in D.CHAIN_EVAL_DEPTHS}
    ood = [f"chains_{d}" for d in (5, 6, 7, 8)]
    rng = np.random.default_rng(1)

    def arm(d0, d1, o0, o1):
        exact = [(np.arange(1000) < round(1000 * r)).astype(float) for r in (d0, d1)]   # D needs exact counts
        return [{"chains_4": x, **o} for x, o in zip(exact, seeds(o0, o1, ood, 1000))]

    c1 = arm(0.996, 0.996, 0.40, 0.42)
    for d_rate, noninferior in ((0.996, True), (0.986, True), (0.985, False), (0.90, False)):   # 0.986 = exactly -1.0 pp
        v = C.verdict(arm(d_rate, d_rate, 0.60, 0.62), c1, "chains", man, rng)
        assert not v["helps"] and v["O"]["ok"], d_rate          # original rule: no gain on a saturated D
        assert v["D_noninferior"] == v["helps_amended"] == noninferior, d_rate
    v = C.verdict(arm(0.996, 0.996, 0.41, 0.43), c1, "chains", man, rng)       # D fine, O gain too small
    assert v["D_noninferior"] and not v["helps_amended"]


def test_D_noninferiority_boundary():
    """Seed-mean D 1.1 pp below C1 is blocked, 0.9 pp below is allowed (margin 1.0 pp); O passes in both."""
    man = {f"chains_{d}": {"floor": 0.25, "n": 1000} for d in D.CHAIN_EVAL_DEPTHS}
    ood = [f"chains_{d}" for d in (5, 6, 7, 8)]

    def arm(d_correct, o0, o1):
        x = (np.arange(1000) < d_correct).astype(float)
        return [{"chains_4": x, **o} for o in seeds(o0, o1, ood, 1000)]

    for drop_items, allowed in ((11, False), (9, True)):          # of 1000 items: -1.1 pp, -0.9 pp
        v = C.verdict(arm(996 - drop_items, 0.60, 0.62), arm(996, 0.40, 0.42), "chains", man, np.random.default_rng(1))
        assert abs(v["D"]["gain"] + drop_items / 1000) < 1e-9 and v["O"]["ok"]
        assert v["D_noninferior"] is allowed and v["helps_amended"] is allowed, drop_items


def test_reports_from_fake_runs():
    """collect_depth reads eval_depth's output layout and writes the verdict table."""
    with tempfile.TemporaryDirectory() as d:
        keys = [f"chains_{k}" for k in D.CHAIN_EVAL_DEPTHS] + [f"proofwriter_{k}" for k in D.PW_EVAL_DEPTHS]
        os.makedirs(os.path.join(d, "data", "eval"))
        json.dump({"files": {k: {"floor": 0.25, "chance": 0.1, "n": 20} for k in keys}},
                  open(os.path.join(d, "data", "eval", "MANIFEST.json"), "w"))
        for a in C.ARMS:
            for s in C.SEEDS:
                run = os.path.join(d, "arms", f"{a}_s{s}", "depth", f"depth_{a}_s{s}_20260101T000000Z")
                os.makedirs(run)
                ok = lambda i: i < (10 if a == "C1" else 18) + s
                with open(os.path.join(run, "per_item.jsonl"), "w") as f:
                    for k in keys:
                        for i in range(20):
                            f.write(json.dumps({"T": 1, "level": k, "id": i, "ok": ok(i)}) + "\n")
                acc = sum(map(ok, range(20))) / 20
                json.dump({"native_T": 1, "limit": None,
                           "by_T": {"1": {k: {"acc": acc, "se": 0.05, "n": 20} for k in keys}}},
                          open(os.path.join(run, "results.json"), "w"))
        old, C.R = C.R, d
        try:
            C.cmd_all()
            C.cmd_gate()
        finally:
            C.R = old
        text = open(os.path.join(d, "RESULTS.md")).read()
        assert "| L4 | **HELPS** | +40.00 | yes | yes |" in text
        assert "| L4 | chains | HELPS (non-decisive) | HELPS (decisive) |" in text
        assert os.path.exists(os.path.join(d, "depth.png")) and os.path.exists(os.path.join(d, "chains_ood.png"))


def fake_report(correct, runs):
    """RESULTS.md of fake runs; correct(arm, seed, task, depth) = number of correct items out of 20."""
    levels = [("chains", k) for k in D.CHAIN_EVAL_DEPTHS] + [("proofwriter", k) for k in D.PW_EVAL_DEPTHS]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "data", "eval"))
        json.dump({"files": {f"{t}_{k}": {"floor": 0.25, "chance": 0.1, "n": 20} for t, k in levels}},
                  open(os.path.join(d, "data", "eval", "MANIFEST.json"), "w"))
        for a, s in runs:
            run = os.path.join(d, "arms", f"{a}_s{s}", "depth", f"depth_{a}_s{s}_20260101T000000Z")
            os.makedirs(run)
            with open(os.path.join(run, "per_item.jsonl"), "w") as f:
                for t, k in levels:
                    for i in range(20):
                        f.write(json.dumps({"T": 1, "level": f"{t}_{k}", "id": i, "ok": i < correct(a, s, t, k)}) + "\n")
            by = {f"{t}_{k}": {"acc": correct(a, s, t, k) / 20, "se": 0.05, "n": 20} for t, k in levels}
            json.dump({"native_T": 1, "limit": None, "by_T": {"1": by}}, open(os.path.join(run, "results.json"), "w"))
        old, C.R = C.R, d
        try:
            C.cmd_all()
        finally:
            C.R = old
        return open(os.path.join(d, "RESULTS.md")).read()


def test_only_chains_is_decisive():
    every = [(a, s) for a in C.ARMS for s in C.SEEDS]

    def gain_on(task_with_gain, d_drop=0):
        def correct(a, s, task, depth):
            if depth == D.DEEPEST[task]:
                return 20 - (d_drop if a != "C1" and task == "chains" else 0)       # D saturated in C1
            return (15 if a != "C1" and task == task_with_gain else 8) + s
        return correct

    text = fake_report(gain_on("chains"), every)        # O gain on chains, D equal: original no, amended yes
    assert "| L2 | **HELPS** | +0.00 | yes | yes |" in text
    assert "| L2 | chains | no effect established (non-decisive) | HELPS (decisive) |" in text
    assert "| L2 | proofwriter | no effect established (non-decisive) | no effect established (non-decisive) |" in text

    text = fake_report(gain_on("proofwriter"), every)   # a ProofWriter gain cannot change the primary verdict
    assert "| L2 | **no effect established** | +0.00 | yes | no |" in text
    assert "| L2 | proofwriter | no effect established (non-decisive) | HELPS (non-decisive) |" in text
    assert "**HELPS**" not in text

    text = fake_report(gain_on("chains", d_drop=1), every)   # chains D 5 pp below C1: not non-inferior
    assert "| L2 | **no effect established** | -5.00 | no | yes |" in text

    text = fake_report(gain_on("chains"), [(a, s) for a, s in every if (a, s) != ("L4", 1)])   # missing seed
    assert "| L4 | no verdict (a seed of L4 or C1 is missing) | n/a | n/a | n/a |" in text
    assert "| L4 | chains |" not in text and "| L2 | **HELPS** |" in text

    # secondary table: depths 5-8 for every arm, also an arm without any run
    text = fake_report(gain_on("chains"), [(a, s) for a, s in every if a != "Lrand"])
    assert "## Secondary (not decisive): chains accuracy % by depth 5-8" in text
    assert "| C1 | mean | 42.5 | 42.5 | 42.5 | 42.5 |" in text and "| L4 | mean | 77.5 | 77.5 | 77.5 | 77.5 |" in text
    assert "| Lrand | none | n/a | n/a | n/a | n/a |" in text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
