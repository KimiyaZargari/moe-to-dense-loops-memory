#!/usr/bin/env python
"""Write per_item.jsonl (the compact, committed form of samples_<task>.jsonl) into run_lm_extra_task.py run folders.

Usage: scripts/write_per_item.py RUN_DIR [RUN_DIR ...]
"""
import glob
import json
import os
import sys

from collect_heal_loop import items_from_samples


def main():
    for run in sys.argv[1:]:
        (path,) = glob.glob(os.path.join(run, "samples_*.jsonl"))
        task = os.path.basename(path)[len("samples_"):-len(".jsonl")]
        rows = items_from_samples(path, task)
        if not task.startswith("babi"):  # the prediction must be the one that was scored
            for r in rows:
                gold = {"False": "0", "True": "1"}.get(r["gold"], r["gold"])
                assert (r["prediction"] == gold) == bool(r["correct"]), f"{run}: doc {r['doc_id']}"
        with open(os.path.join(run, "per_item.jsonl"), "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
