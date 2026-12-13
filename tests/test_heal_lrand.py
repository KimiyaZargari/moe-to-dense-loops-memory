"""CPU test of scripts/collect_heal_lrand.py on synthetic runs.
Run:  PYTHONPATH=scripts:tests .venv/bin/python tests/test_heal_lrand.py   (pytest-compatible too)"""
import os
import tempfile

import numpy as np

import collect_heal_lrand as C
from test_heal_loop import write

COUNTS = {"teacher": 800, "math_distill_100M": 400, "heal_fw_C1_s0": 500, "heal_fw_C1_s1": 510,
          "heal_fw_Lrand_s0": 600, "heal_fw_Lrand_s1": 610}


def test_verdict_and_kl():
    with tempfile.TemporaryDirectory() as d:
        for task in C.T.TASKS:
            for name, k in COUNTS.items():
                write(d, name, task, k)
        for s in C.SETS:
            for sub, name, kl in [("ref", "core8-15_T1", 4.0), ("h", "heal_fw_C1_s0", 3.0), ("h", "heal_fw_C1_s1", 3.2),
                                  ("h", "heal_fw_Lrand_s0", 2.0), ("h", "heal_fw_Lrand_s1", 2.2)]:
                os.makedirs(os.path.join(d, sub, s), exist_ok=True)
                np.savez(os.path.join(d, sub, s, name + ".npz"), kl_sum=np.full(5, 10 * kl), nll_sum=np.full(5, 1.0),
                         n_tok=np.full(5, 10))
        text = C.report(d, d, os.path.join(d, "h"), os.path.join(d, "ref"))
        assert text.startswith("# C1 vs L-rand") and "Depth arms" not in text
        assert "| babi_qa1 | +10.00 |" in text and "| helps |" in text
        assert "| fineweb | 4.0000 | 3.0000 | 3.2000 | 2.0000 | 2.2000 | -1.0000 | [-1.0000, -1.0000] | 0.2000 |" in text


def test_missing_runs():
    with tempfile.TemporaryDirectory() as d:
        text = C.kl_table(d, d)
        assert "n/a" in text


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
