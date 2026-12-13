"""Option-aware episode scores (goalopts.py) from a scored dir's atoms.parquet (score_bok.py / score_bok_det.py /
controls.py with --atoms). Writes a NEW dir with episodes.parquet: run, episode, task, n_atoms, q_true, success and
q_amended_<rule><suffix>, q_endonly_<rule><suffix> for every start<suffix>/end_<rule><suffix> column set present,
plus n_options and n_option_atoms_missing. Single-option tasks reproduce the input exactly (checked with --check).

usage: python rescore_options.py --scored <dir> --out <new dir> [--check]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from goalopts import expand_options, meta_for, q_options  # noqa: E402

V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    at = pd.read_parquet(a.scored / "atoms.parquet")
    ep0 = pd.read_parquet(a.scored / "episodes.parquet")
    sets = []
    for c in at.columns:
        m = re.fullmatch(r"end_(prereg|lastvis|proposed)(.*)", c)
        if m and f"start{m.group(2)}" in at.columns:
            sets.append((m.group(1), m.group(2)))
    recs = []
    for (run, ep), g in at.groupby(["run", "episode"], sort=False):
        g = g.set_index("atom")
        opts = expand_options(meta_for(V / "rollout/runs" / run / "shadow" / ep), g["task"].iloc[0], set(g.index))
        r = dict(run=run, episode=ep, n_options=len(opts), n_option_atoms=len(opts[0]) if opts else 0)
        miss = 0
        for rule, suf in sets:
            qa, qe, m_ = q_options(opts, g[f"start{suf}"].to_dict(), g[f"end_{rule}{suf}"].to_dict())
            r[f"q_amended_{rule}{suf}"], r[f"q_endonly_{rule}{suf}"] = qa, qe
            miss = max(miss, m_)
        r["n_option_atoms_missing"] = miss
        if "truth_end" in g.columns:  # evaluator-side check: best option's share of atoms true at the end (sim truth)
            te = g["truth_end"].astype(bool).to_dict()
            r["q_truth_endonly"] = max(sum(te.get(k, False) for k in o) / len(o) for o in opts)
        recs.append(r)
    new = pd.DataFrame(recs)
    base = ep0[[c for c in ("run", "episode", "task", "n_atoms", "q_true", "success") if c in ep0.columns]]
    out = base.merge(new, on=["run", "episode"], validate="one_to_one")
    if a.check:
        cols = [c for c in new.columns if c.startswith("q_") and c in ep0.columns]
        one = out.n_options == 1
        j = out[one].merge(ep0, on=["run", "episode"], suffixes=("", "_old"))
        bad = {c: int((~np.isclose(j[c], j[f"{c}_old"])).sum()) for c in cols}
        print("check single-option episodes", int(one.sum()), "mismatches", bad)
        assert not any(bad.values())
    a.out.mkdir(parents=True)
    out.to_parquet(a.out / "episodes.parquet", index=False)
    print(out.groupby("task")[["n_options", "n_option_atoms_missing", "q_true"] +
                              [c for c in out.columns if c.startswith("q_amended_proposed")]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
