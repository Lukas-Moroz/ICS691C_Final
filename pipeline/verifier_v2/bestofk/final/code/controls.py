"""Classifier-free controls on exactly the frames and rules of score_bok.py (same rows.parquet), to separate what the
classifier reads from the image from what the oracle localization (simulator poses -> crops, visibility) gives away.
For inside atoms the per-row call is replaced by:
  vis   : satisfied iff the atom is visible on that frame (pure visibility; no image, no geometry beyond visibility)
  geom  : satisfied iff >= 50% of the item's projected 2D box lies inside the container's projected 2D box
          (simulator AABBs; an oracle-geometry heuristic, no image)
Non-inside atoms (fridge open, radio toggled_on) keep the classifier call. Output: <out>/episodes.parquet with the
same columns as score_bok.py, variants renamed q_*_<rule>__<control>, for bok_analysis.py.

usage: python controls.py --scored <score_bok out dir> --table <table dir> --out <new dir> [--atoms]
  --atoms also writes atoms.parquet (start__<ctrl>, end_<rule>__<ctrl> per atom, + task, truth_end) for
  rescore_options.py (multi-option goals). Added 2026-12-09; episode scores unchanged.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_bok import RULES, maj  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--atoms", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    rows = pd.read_parquet(a.scored / "rows.parquet")
    at0 = pd.read_parquet(a.scored / "atoms.parquet")
    ep0 = pd.read_parquet(a.scored / "episodes.parquet")
    ex = pd.read_parquet(a.table / "samples_extra.parquet")
    b = ex.set_index("sample_id")
    ix0, iy0, ix1, iy1 = (b[f"item_raw_{k}"] for k in ("x0", "y0", "x1", "y1"))
    cx0, cy0, cx1, cy1 = (b[f"cont_raw_{k}"] for k in ("x0", "y0", "x1", "y1"))
    w = (np.minimum(ix1, cx1) - np.maximum(ix0, cx0)).clip(lower=0)
    h = (np.minimum(iy1, cy1) - np.maximum(iy0, cy0)).clip(lower=0)
    frac = (w * h) / ((ix1 - ix0) * (iy1 - iy0))
    rows["geom"] = rows.sample_id.map(frac >= 0.5).fillna(False).astype(bool)
    pol = at0.set_index(["run", "episode", "atom"]).polarity
    out = []
    atoms_out = []
    for ctrl in ("vis", "geom"):
        eprec = []
        for (run, ep, key), g in rows.groupby(["run", "episode", "atom_key"], sort=False):
            pass
        recs = []
        for (run, ep, key), g in rows.groupby(["run", "episode", "atom_key"], sort=False):
            g = g.sort_values("frame_rank")
            v = g.visible
            if g.predicate.iloc[0] == "inside":
                call = v if ctrl == "vis" else (g.geom & v)
                sat = call
            else:
                p = pol[(run, ep, key)]
                sat = (g.call == bool(p)) & v
            fin = g.is_final
            r = dict(run=run, episode=ep, atom=key)
            r["start"] = maj(sat[g.window_first & v])
            r["end_prereg"] = maj(sat[g.window_last & v])
            r["end_lastvis"] = maj(sat[g.window_lastvis & v])
            r["end_proposed"] = r["end_lastvis"] or bool(v[fin].iloc[0] and sat[fin].iloc[0])
            recs.append(r)
        at = pd.DataFrame(recs)
        atoms_out.append(at.set_index(["run", "episode", "atom"]).add_suffix(f"__{ctrl}"))
        for (run, ep), g in at.groupby(["run", "episode"], sort=False):
            e = {}
            for rule in RULES:
                end, st = g[f"end_{rule}"].to_numpy(), g["start"].to_numpy()
                e[f"q_endonly_{rule}__{ctrl}"] = float(end.mean())
                e[f"q_amended_{rule}__{ctrl}"] = 1.0 if end.all() else float((~st & end).mean())
            eprec.append(dict(run=run, episode=ep, **e))
        out.append(pd.DataFrame(eprec).set_index(["run", "episode"]))
    res = ep0[["run", "episode", "task", "n_atoms", "q_true", "success"]].set_index(["run", "episode"]).join(out[0]).join(out[1])
    a.out.mkdir(parents=True)
    res.reset_index().to_parquet(a.out / "episodes.parquet", index=False)
    if a.atoms:
        keep = at0.set_index(["run", "episode", "atom"])[["task", "polarity", "truth_end"]]
        atoms_out[0].join(atoms_out[1]).join(keep).reset_index().to_parquet(a.out / "atoms.parquet", index=False)
    print("written", len(res))


if __name__ == "__main__":
    main()
