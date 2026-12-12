"""CPU test of scripts/collect_heal_loop.py on synthetic runs, and of batched left-padded generation with a tiny looped
model (the bAbI runs use it).
Run:  PYTHONPATH=scripts:tests .venv/bin/python tests/test_heal_loop.py   (pytest-compatible too)"""
import json
import os
import tempfile

import numpy as np
import torch

import collect_heal_loop as C
from test_core_loop import core, tiny

N = 1000


def write(root, name, task, n_ok, n=N, gold_shift=0):
    """A run with the first n_ok items correct; gold answers cycle over four values (floor 25%)."""
    d = os.path.join(root, f"{name}_{task}_20260101T000000Z")
    os.makedirs(d, exist_ok=True)
    babi = task.startswith("babi")
    with open(os.path.join(d, f"samples_{task}.jsonl"), "w") as fh:
        for i in reversed(range(n)):  # file order must not matter
            gold, ok = str((i + gold_shift) % 4), float(i < n_ok)
            row = {"doc_id": i, "target": gold}
            if babi:
                row |= {"exact_match": ok, "filtered_resps": [" " + gold if ok else " the x"]}
            else:
                row |= {"acc_norm": ok, "filtered_resps": [[-1.0, True], [-2.0, False]]}
            fh.write(json.dumps(row) + "\n")
    with open(os.path.join(d, "results.json"), "w") as fh:
        json.dump({"n-samples": {task: {"effective": n}}}, fh)


def make(root, counts):
    for task in C.PRIMARY + C.SECONDARY:
        for name, k in counts.items():
            write(root, name, task, k)


BASE = {"teacher": 800, "math_distill_100M": 400, "core_C1_s0": 500, "core_C1_s1": 510,
        "core_L_T2": 600, "core_L4_T4": 515}


def test_holm():
    assert np.allclose(C.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert C.holm([0.5, 0.6, 0.7]) == [1.0, 1.0, 1.0]


def test_verdicts():
    with tempfile.TemporaryDirectory() as d:
        make(d, BASE)
        data, out = C.collect(d, d)
        for t in C.PRIMARY + C.SECONDARY:
            good, weak = out["core_L_T2", t], out["core_L4_T4", t]
            assert good["helps"] and abs(good["gain"] - 0.095) < 1e-9 and abs(good["seed_diff"] - 0.01) < 1e-9
            # gain 1.0 pp is below 2 x 1.0 pp, although it beats both seeds and the CI is above 0
            assert not weak["helps"] and not weak["margin"] and weak["both"] and weak["ci_ok"]
        assert all("p_holm" in out["core_L_T2", t] for t in C.PRIMARY)
        assert "p_holm" not in out["core_L_T2", "piqa"]
        text = C.report(data, out)
        assert "helps" in text and "| 0.50 |" not in text.split("## Teacher")[0]


def test_floor_and_missing():
    with tempfile.TemporaryDirectory() as d:
        make(d, BASE | {"core_C1_s0": 100, "core_C1_s1": 100, "core_L_T2": 260})
        out = C.collect(d, d)[1]
        j = out["core_L_T2", "babi_qa1"]
        assert j["margin"] and j["both"] and j["ci_ok"] and not j["above_floor"] and not j["helps"]
    with tempfile.TemporaryDirectory() as d:
        make(d, {k: v for k, v in BASE.items() if k != "core_C1_s1"})
        data, out = C.collect(d, d)
        assert not out and "no verdict" in C.report(data, out)


def test_other_items_rejected():
    with tempfile.TemporaryDirectory() as d:
        make(d, BASE)
        write(d, "core_L_T2", "piqa", 600, gold_shift=1)
        try:
            C.collect(d, d)
        except AssertionError as e:
            assert "other items" in str(e)
        else:
            raise AssertionError("mismatched items were accepted")


def test_batched_left_padded_generation():
    """Each row of a left-padded batch generates what it generates alone."""
    torch.manual_seed(1)
    rows = [torch.randint(1, 128, (n,)) for n in (3, 9, 14)]
    width = max(map(len, rows))
    ids = torch.stack([torch.cat([torch.zeros(width - len(r), dtype=torch.long), r]) for r in rows])
    mask = torch.stack([torch.cat([torch.zeros(width - len(r)), torch.ones(len(r))]) for r in rows]).long()
    for T in (2, 4):
        lm = core(tiny(), T)
        kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=0)
        with torch.no_grad():
            batch = lm.generate(ids, attention_mask=mask, **kw)[:, width:]
            for i, r in enumerate(rows):
                alone = lm.generate(r[None], attention_mask=torch.ones(1, len(r), dtype=torch.long), **kw)[0, len(r):]
                assert torch.equal(batch[i], alone), (T, i, batch[i], alone)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
