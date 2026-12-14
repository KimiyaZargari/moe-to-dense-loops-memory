"""scripts/collect_heal_depth.py on fake runs. Run: PYTHONPATH=scripts python tests/test_heal_depth.py"""
import json
import tempfile
from pathlib import Path

import collect_heal_depth as C

MAN = {"chains_1": {"n": 100, "floor": 0.25, "chance": 0.1}, "proofwriter_0": {"n": 100, "floor": 0.98, "chance": 0.5}}


def depth(root, name, acc_by_T):
    d = Path(root) / f"{name}_20260101T000000Z"
    d.mkdir(parents=True)
    by_T = {str(t): {k: {"n": 100, "acc": a, "se": 0.02} for k in MAN} for t, a in acc_by_T.items()}
    (d / "results.json").write_text(json.dumps({"shots": 5, "limit": None, "by_T": by_T}))


def lm(root, name, task, correct, preds=None):
    d = Path(root) / f"{name}_{task}_20260101T000000Z"
    d.mkdir(parents=True)
    rows = [{"doc_id": i, "gold": "a" if i < 8 else "b", "prediction": (preds or ["a"] * 10)[i], "correct": float(c)}
            for i, c in enumerate(correct)]
    (d / "per_item.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "results.json").write_text(json.dumps({"n-samples": {task: {"effective": len(rows)}}}))


def test_report():
    with tempfile.TemporaryDirectory() as tmp:
        calib, dep, study, sweep = (str(Path(tmp) / x) for x in ("calib", "depth", "study", "sweep"))
        depth(calib, "distill_1B", {1: 0.2})
        depth(dep, "heal_fw_Lrand_s0", {1: 0.11, 3: 0.33, 4: 0.44})
        ok = [1] * 8 + [0, 0]  # class a 100%, class b 0%: balanced 50, accuracy 80
        lm(study, "distill_1B", "babi_qa2", ok)
        lm(study, "heal_fw_Lrand_s0", "babi_qa2", ok)
        lm(sweep, "heal_fw_Lrand_s0_T3", "babi_qa2", [0] + ok[1:])
        lm(sweep, "heal_fw_Lrand_s1_T6", "babi_qa2", ok, preds=["b"] * 7 + ["a"] * 3)
        lm(study, "heal_fw_C1_s0", "babi_qa2", ok, preds=["b"] * 5 + ["a"] * 5)  # a tie
        text = C.report(MAN, calib, dep, study, sweep)
        row = next(l for l in text.splitlines() if l.startswith("| 1 | 100 | 10.0 | 25.0 |"))
        cells = [c.strip() for c in row.split("|")[5:-1]]
        assert cells[0] == "20.0 +- 2.0 *" and cells[1] == cells[2] == "n/a", cells
        assert cells[3:6] == ["11.0 +- 2.0", "33.0 +- 2.0 **", "44.0 +- 2.0 **"], cells
        assert "| distill_1B | 1 | 50.0 +- 0.0 | 80.0 +- 12.6 |" in text
        assert "| Lrand-fw s0 | 2 | n/a | n/a |" in text
        assert "expected 0): s0: 1." in text
        answers = text.split("## babi_qa2: most frequent prediction")[1]
        assert "gold answer is `a` (80.0% of items)" in answers
        assert "| C1-fw s0 | 1 | `a` | 50.0 |" in answers  # tie: alphabetically first
        assert "| C1-fw s1 | 1 | n/a | n/a |" in answers
        assert "| Lrand-fw s0 | 3 | `a` | 100.0 |" in answers
        assert "| Lrand-fw s1 | 6 | `b` | 70.0 |" in answers
        print("ok test_report")


if __name__ == "__main__":
    test_report()
