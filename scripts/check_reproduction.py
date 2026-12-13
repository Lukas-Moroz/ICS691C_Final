"""Compare regenerated outputs with the frozen reference outputs (results/frozen), and exit non-zero on a mismatch.

- results/*.csv, results/CHECKS.md, paper/tables/*.tex, paper/numbers.{json,tex}: byte-identical.
- results/*.md: identical after removing the absolute path of the scored inputs from the title line.
- paper/figs/*.pdf: regenerated (PDF metadata differs between machines; the plotted values are the CSVs above).
- CHECKS.md: every check PASS.
- results/derived (hyperparameter-search and training-data tables made by scripts/hparam_table.py and
  scripts/dataset_stats.py): byte-identical to outputs/hparam and outputs/dataset.
- The configuration selected by the grid search is the one the deployed classifier was fitted with.
usage: python scripts/check_reproduction.py --out outputs --ref results/frozen
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=str(ROOT / "results/frozen"))
    ap.add_argument("--derived", default=str(ROOT / "results/derived"))
    a = ap.parse_args()
    out, ref = Path(a.out), Path(a.ref)
    bad, n = [], 0
    strip = re.compile(r"/\S*?/bestofk/final/scored/")
    for f in sorted(ref.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(ref)
        g = out / rel
        n += 1
        if not g.exists():
            bad.append(f"missing {rel}")
        elif f.suffix == ".pdf":
            continue
        elif f.suffix == ".md" and f.name != "CHECKS.md":
            if strip.sub("", f.read_text()) != strip.sub("", g.read_text()):
                bad.append(f"differs {rel}")
        elif f.read_bytes() != g.read_bytes():
            bad.append(f"differs {rel}")
    der = Path(a.derived)
    for f in sorted(der.rglob("*")):
        if f.is_file():
            n += 1
            g = out / f.relative_to(der)
            if not g.exists() or f.read_bytes() != g.read_bytes():
                bad.append(f"differs or missing {f.relative_to(der)} (derived)")
    checks = (out / "results/CHECKS.md").read_text().splitlines()
    n_pass = sum("[PASS]" in c for c in checks)
    if any("[FAIL]" in c for c in checks) or n_pass == 0:
        bad.append("CHECKS.md has a failing check")
    for enc in ("so400m", "base"):
        s = json.loads((ROOT / f"data/frozen/all_tasks_checkpoint_20261203/{enc}/loto/strict.json").read_text())
        c = json.loads((ROOT / f"data/frozen/bestofk/classifier_plus_{enc}/classifier.json").read_text())
        if s["selected"]["config_id"] != c["config"]["id"]:
            bad.append(f"{enc}: deployed config {c['config']['id']} != selected {s['selected']['config_id']}")
    print(f"compared {n} reference files; {n_pass} consistency checks PASS")
    if bad:
        print("MISMATCH:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("OK: every regenerated table, number and check matches the frozen results")


if __name__ == "__main__":
    main()
