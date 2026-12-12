"""CPU test of scripts/collect_depth_transfer.py on synthetic runs.
Run:  PYTHONPATH=scripts:tests .venv/bin/python tests/test_depth_transfer.py   (pytest-compatible too)"""
import tempfile

import collect_depth_transfer as T
from test_heal_loop import write

BASE = {"teacher": 800, "math_distill_100M": 400, "depth_C1_s0": 500, "depth_C1_s1": 510,
        "depth_Lrand_s0": 600, "depth_Lrand_s1": 610}


def make(root, counts):
    for task in T.TASKS:
        for name, k in counts.items():
            write(root, name, task, k)


def test_helps_and_missing():
    with tempfile.TemporaryDirectory() as d:
        make(d, BASE)
        data, out = T.collect(d, d)
        for t in T.TASKS:
            assert out[t]["helps"] and abs(out[t]["gain"] - 0.1) < 1e-9 and out[t]["floor"] == 0.25
        assert "helps" in T.report(data, out)
    with tempfile.TemporaryDirectory() as d:
        make(d, {k: v for k, v in BASE.items() if k != "depth_Lrand_s1"})
        data, out = T.collect(d, d)
        assert not out and "no verdict" in T.report(data, out)


def test_one_seed_overlapping_is_not_enough():
    with tempfile.TemporaryDirectory() as d:
        make(d, BASE | {"depth_Lrand_s0": 505, "depth_Lrand_s1": 700})
        j = T.collect(d, d)[1]["babi_qa1"]
        assert j["margin"] and not j["both"] and not j["helps"]


def test_constant_answer_is_at_the_floor():
    """Only the items of one gold answer (of 4) are right: balanced accuracy 25% = 1/K, never above the floor."""
    run = {"gold": [str(i % 4) for i in range(400)]}
    run["ok"] = T.np.array([float(g == "0") for g in run["gold"]])
    j = T.judge([run, run], [run, run])
    assert abs(T.H.balanced(run) - 0.25) < 1e-9 and not j["above_floor"] and j["gain"] == 0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
