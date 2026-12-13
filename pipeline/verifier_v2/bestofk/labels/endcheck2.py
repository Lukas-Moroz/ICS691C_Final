"""Per-subject end-of-demo check (replaces the all-pairs check in build_latest.py, which was too strict).

goal_atoms.json lists every grounding of a goal, so "each bok_choy in SOME mixing bowl" appears as 3 pairs per
subject, and only one of them can be true. Here a subject passes if, at the demo's last frame:
  polarity +  : it is inside at least one of its listed containers
  polarity -  : it is inside none of them
Reads built/task<t>/samples*.parquet (read-only) and inspect_report.json; writes built/task<t>/end_check2.json.
usage: python endcheck2.py <task> [<task> ...]
"""
import json
import sys
from pathlib import Path

import pandas as pd

L = Path(__file__).resolve().parent
rep = json.loads((L / "inspect_report.json").read_text())
for t in sys.argv[1:]:
    d = L / f"built/task{t}"
    if not (d / "samples.parquet").exists():
        print(t, "NO_SAMPLES")
        continue
    pols = {p[2] for p in rep[t]["pairs"]}
    s = pd.read_parquet(d / "samples.parquet", columns=["sample_id", "episode_id", "frame", "args"])
    x = pd.read_parquet(d / "samples_extra.parquet", columns=["sample_id", "label_geometry"])
    df = s.merge(x, on="sample_id")
    last = df.sort_values("frame").groupby(["episode_id", "args"]).tail(1).copy()
    last["subj"] = last["args"].str.split(",").str[0]
    per = last.groupby(["episode_id", "subj"])["label_geometry"].max()
    pol = pols.pop() if len(pols) == 1 else "mixed"
    good = per == 1 if pol == "+" else per == 0
    res = {"task": int(t), "polarity": pol, "subjects_checked": int(len(per)), "subjects_ok": int(good.sum()),
           "rate": round(float(good.mean()), 3), "episodes": int(last.episode_id.nunique()),
           "failed": [f"{e}:{s}" for (e, s), ok in good.items() if not ok][:40]}
    (d / "end_check2.json").write_text(json.dumps(res, indent=1))
    print(t, pol, res["subjects_ok"], "/", res["subjects_checked"], res["rate"], flush=True)
