"""Merge detector-variant scored dirs whose episode sets overlap (det_frames_20261207 was built after the oracle batch1
table, so it already holds some batch2 episodes). Keeps the FIRST dir's copy of a duplicated episode and reports how
far the duplicate copies differ. usage: python merge_det.py --scored A B --out NEW"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--scored", nargs="+", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
if a.out.exists():
    raise SystemExit(f"refusing to overwrite {a.out}")
parts = [pd.read_parquet(d / "episodes.parquet").assign(_src=i) for i, d in enumerate(a.scored)]
ep = pd.concat(parts, ignore_index=True)
dup = ep[ep.duplicated(["run", "episode"], keep=False)]
qcols = [c for c in ep.columns if c.startswith("q_")]
if len(dup):
    g = dup.groupby(["run", "episode"])[qcols].agg(lambda s: float(np.nanmax(s) - np.nanmin(s)))
    print("duplicated episodes:", len(g), "max |diff| per column (nonzero):", {c: v for c, v in g.max().items() if v > 1e-9})
ep = ep.drop_duplicates(["run", "episode"], keep="first").drop(columns="_src")
a.out.mkdir(parents=True)
ep.to_parquet(a.out / "episodes.parquet", index=False)
print("episodes", len(ep), ep.task.value_counts().to_dict())
