#!/usr/bin/env python
"""Write metrics.json (final numbers only) next to every git-ignored lm_eval results*.json dump.

  python scripts/extract_metrics.py

The full dumps are 13-40 MB and stay out of git; the extracts are a few KB. Existing metrics.json files are rewritten.
Debug runs (dbg_*, *_limit100_*) are skipped.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def extract(path):
    d = json.loads(path.read_text())
    cfg = d.get("config", {})
    tasks = {}
    for name, r in d["results"].items():
        m = {k.replace(",none", ""): v for k, v in r.items() if k not in ("name", "alias", "samples")}
        ns = d.get("n-samples", {}).get(name)
        if ns:
            m["n"] = ns["effective"]
        if name in d.get("n-shot", {}):
            m["n_shot"] = d["n-shot"][name]
        tasks[name] = m
    out = {"source": path.name, "model": cfg.get("model"), "limit": cfg.get("limit"), "tasks": tasks}
    return json.dumps(out, separators=(",", ":")).replace('},"', '},\n"') + "\n"


def main():
    ignored = subprocess.check_output(["git", "ls-files", "-o", "-i", "--exclude-standard", "results"],
                                      cwd=ROOT, text=True).splitlines()
    n = 0
    for f in sorted(ignored):
        p = ROOT / f
        if not re.fullmatch(r"results.*\.json", p.name) or re.search(r"/dbg_|_limit100_", f):
            continue
        (p.parent / "metrics.json").write_text(extract(p))
        n += 1
    print(f"wrote {n} metrics.json files")


if __name__ == "__main__":
    main()
