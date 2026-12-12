"""CPU test of scripts/collect_selection_heal.py on synthetic evaluation outputs.
Run:  PYTHONPATH=scripts:tests .venv/bin/python tests/test_selection_heal.py   (pytest-compatible too)"""
import json
import os
import tempfile

import numpy as np

import collect_selection_heal as S
from test_heal_loop import write

N_Q, N_TOK, ITEMS = 200, 50, 40


def put(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(obj if isinstance(obj, str) else json.dumps(obj))


def write_heldout(root, name, nll, web, finemath=0.3, noise=0.0, seed=0):
    """Token-weighted GSM8K NLL = nll, KL = web / finemath. `noise`: per-question spread that averages to zero."""
    e = np.random.default_rng(seed).normal(0, noise, N_Q)
    n = np.full(N_Q, N_TOK)
    for s, nll_v, kl_v in (("gsm8k", nll + e - e.mean(), 1.0), ("fineweb", 2.0, web), ("finemath", 1.5, finemath)):
        os.makedirs(os.path.join(root, "heldout", s), exist_ok=True)
        np.savez(os.path.join(root, "heldout", s, name + ".npz"), nll_sum=nll_v * n * np.ones(N_Q),
                 kl_sum=kl_v * n * np.ones(N_Q), n_tok=n)


def write_lm(root, name, n_ok):
    """arithmetic + asdiv_spaced samples (first n_ok of ITEMS right, NLL 2) and the synthetic results (acc n_ok/ITEMS)."""
    rows = "".join(json.dumps({"resps": [[[-2.0, i < n_ok]]]}) + "\n" for i in range(ITEMS))
    for kind, tasks in (("arith", [f"arithmetic_{t}" for t in S.M.ARITH]), ("asdiv_spaced", ["asdiv_spaced"])):
        d = os.path.join(root, "lm_eval", f"{name}_{kind}_20260101T000000Z")
        for t in tasks:
            put(os.path.join(d, f"samples_{t}.jsonl"), rows)
        put(os.path.join(d, "results.json"), {})
    a = n_ok / ITEMS
    res = {f"varassign_depth{k}": {"argmax_acc": a} for k in range(7)}
    res |= {f"addition_n{k}": {"greedy_acc": a, "nll_mean": 3.0} for k in S.ADD_N}
    put(os.path.join(root, "synthetic", f"{name}_20260101T000000Z", "results.json"), res)


def make(root, nll, web=None, skip=(), noise=0.0):
    """nll / web: {(sel, point): (seed 0, seed 1)} overriding defaults. skip: model names with no outputs at all."""
    web = web or {}
    for point in S.POINTS:
        for sel in S.SELS:
            for seed in S.SEEDS:
                name = S.model_name(sel, seed, point)
                if name in skip or (point == 0 and seed == 1):
                    continue
                x = nll.get((sel, point), (1.5, 1.5))[seed]
                w = web.get((sel, point), (0.4, 0.4))[seed]
                write_heldout(root, name, x, w, noise=noise, seed=len(name) + seed)
                write_lm(root, name, 20 if sel == "cp" else 10)
                for t in S.TASKS:
                    write(os.path.join(root, "runs"), name, t, 30 if sel == "cp" else 20, n=ITEMS)
    for name in S.H.REFS:
        for t in S.TASKS:
            write(os.path.join(root, "refs"), name, t, 35, n=ITEMS)


def run(**kw):
    with tempfile.TemporaryDirectory() as d:
        make(d, **kw)
        vals, refs, j = S.collect(d, os.path.join(d, "runs"), os.path.join(d, "refs"))
        return vals, j, S.report(vals, refs, j)


CP_BETTER = {("doacp", 0): (9.0, 9.0), ("cp", 0): (7.0, 7.0), ("doacp", 100): (1.50, 1.51), ("cp", 100): (1.30, 1.31)}


def test_cp_ends_better_and_descriptives():
    vals, j, text = run(nll=CP_BETTER)
    assert j["verdict"] == "cp ends better" and all(j["cond"]["cp"].values()) and not j["one_cp_seed"]
    assert abs(j["delta"][S.PRIMARY] + 0.2) < 1e-9 and abs(j["margin"] - 0.02) < 1e-9
    g0, g1, share = S.retained(vals, S.PRIMARY)
    assert abs(g0 + 2.0) < 1e-9 and abs(g1 + 0.2) < 1e-9 and abs(share - 0.1) < 1e-9
    assert abs(S.retained(vals, "arithmetic A %")[2] - 1.0) < 1e-9  # same 25 pp gap at 0 and 100M
    assert S.retained(vals, S.WEB)[2] is None  # no starting gap
    assert "Incomplete" not in text and "2.24-nat head start" in text and "n/a |" in text
    for p in S.POINTS:
        assert f"| {p}M |" in text


def test_doacp_mirror_and_mixed():
    flipped = {(s, p): CP_BETTER[(o, p)] for s, o in (("cp", "doacp"), ("doacp", "cp")) for p in (0, 100)}
    assert run(nll=flipped)[1]["verdict"] == "doacp ends better"
    j = run(nll=CP_BETTER, web={("cp", 100): (0.45, 0.45)})[1]
    assert j["verdict"].startswith("mixed (cp") and not j["cond"]["cp"]["FineWeb-Edu"]
    # a FineWeb-Edu deficit inside the allowance does not change the verdict
    assert run(nll=CP_BETTER, web={("cp", 100): (0.409, 0.409)})[1]["verdict"] == "cp ends better"


def test_floor_when_seeds_agree_and_margin_from_seed_diff():
    # identical seeds: d = 0, a 0.01 gain stays under the 0.02 floor
    j = run(nll={("doacp", 100): (1.50, 1.50), ("cp", 100): (1.49, 1.49)})[1]
    assert j["verdict"] == "no difference established" and not j["cond"]["cp"]["margin"]
    # one noisy cp pair raises the margin to 2 x 0.08 even though doacp's seeds agree
    j = run(nll={("doacp", 100): (1.50, 1.50), ("cp", 100): (1.36, 1.44)})[1]
    assert abs(j["margin"] - 0.16) < 1e-9 and not j["cond"]["cp"]["margin"]


def test_bootstrap_ci_blocks_a_noisy_gain():
    j = run(nll={("doacp", 100): (1.50, 1.50), ("cp", 100): (1.45, 1.45)}, noise=3.0)[1]
    assert j["cond"]["cp"]["margin"] and not j["cond"]["cp"]["95% CI"] and j["verdict"] == "no difference established"


def test_missing_runs():
    _, j, text = run(nll=CP_BETTER, skip=("heal_cp_s1",))
    assert j["one_cp_seed"] and j["verdict"] == "cp ends better" and "cp s0 alone" in text and "Incomplete" in text
    for name in ("heal_doacp_s1", "heal_doacp_s0", "heal_cp_s0"):
        _, j, text = run(nll=CP_BETTER, skip=(name,))
        assert j is None and "No verdict" in text
    _, j, text = run(nll=CP_BETTER, skip=tuple(S.model_name(s, i, p) for s in S.SELS for i in S.SEEDS for p in (20, 50)))
    assert j["verdict"] == "cp ends better" and "| 20M | n/a" in text


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
