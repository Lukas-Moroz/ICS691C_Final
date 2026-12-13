"""Best-of-K curve: Random / Classifier / Perfect as a function of K, from scored episodes (score_bok.py,
score_bok_det.py or controls.py episodes.parquet; several dirs allowed, joined on (run, episode) per variant set).

Secondary analysis (the primary is bok_analysis.py: K = 3, first 3 attempts by start time). Here, for each scene with
n >= K attempts, every K-subset of its n attempts is an equally likely draw of K attempts; per scene the arms are
averaged over all C(n, K) subsets:
  Random     = mean true q of the subset, Classifier = true q of the subset's highest estimated q (ties split),
  Perfect    = max true q of the subset.
Scene means are averaged over scenes; 95% bootstrap CI over scenes (10,000 resamples, seed 0) for Classifier - Random.
Attempts = all episodes of the task/scene in the given dirs (any run tag). K = 1 is the single-attempt baseline.

usage: python bok_kcurve.py --scored DIR [DIR ...] --variants q_amended_proposed [...] --out <file.md> [--kmax 6]
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

V = Path(os.environ.get("BOK_ROOT", "/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2"))  # ICS691C repo: BOK_ROOT overrides the cluster root


def boot(x, rng, n=10000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def scene_arms(q, est, k):
    r = c = p = 0.0
    subs = list(itertools.combinations(range(len(q)), k))
    for s in subs:
        qs, es = q[list(s)], est[list(s)]
        r += qs.mean()
        c += qs[es == es.max()].mean()
        p += qs.max()
    n = len(subs)
    return r / n, c / n, p / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", nargs="+", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kmax", type=int, default=6)
    a = ap.parse_args()
    parts = [pd.read_parquet(d / "episodes.parquet") for d in a.scored]
    ep = pd.concat(parts, ignore_index=True)
    keep = ["run", "episode", "task", "q_true"] + [v for v in a.variants if v in ep.columns]
    ep = ep[keep]
    assert not ep.duplicated(["run", "episode"]).any(), "episode scored twice"
    ep["instance"] = [int(json.loads((V / "rollout/runs" / r / "shadow" / e / "meta.json").read_text())["instance_id"])
                      for r, e in zip(ep.run, ep.episode)]
    L = [f"# Best-of-K curve ({', '.join(str(d) for d in a.scored)})", "",
         "Arms averaged over all K-subsets of each scene's attempts; scenes with fewer than K attempts left out.", ""]
    rows = []
    for task, g in ep.groupby("task"):
        L.append(f"## {task}: attempts per scene {g.groupby('instance').size().value_counts().sort_index().to_dict()}")
        for v in [x for x in a.variants if x in g.columns]:
            L += ["", f"variant `{v}`", "", "| K | scenes | Random | Classifier | Perfect | Cl - Random [95% CI] | gap closed |",
                  "|---|---|---|---|---|---|---|"]
            rng = np.random.default_rng(0)
            for k in range(1, a.kmax + 1):
                sc = [(inst, scene_arms(s.q_true.to_numpy(float), s[v].to_numpy(float), k))
                      for inst, s in g.groupby("instance") if len(s) >= k]
                if not sc:
                    break
                R = np.array([x[1][0] for x in sc]); C = np.array([x[1][1] for x in sc]); P = np.array([x[1][2] for x in sc])
                lo, hi = boot(C - R, rng)
                gap = (C.mean() - R.mean()) / (P.mean() - R.mean()) if P.mean() > R.mean() else float("nan")
                L.append(f"| {k} | {len(sc)} | {R.mean():.3f} | {C.mean():.3f} | {P.mean():.3f} | "
                         f"{C.mean() - R.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {gap:.0%} |")
                rows.append(dict(task=task, variant=v, k=k, scenes=len(sc), random=R.mean(), classifier=C.mean(),
                                 perfect=P.mean(), diff=C.mean() - R.mean(), diff_lo=lo, diff_hi=hi))
        L.append("")
    a.out.write_text("\n".join(L) + "\n")
    pd.DataFrame(rows).to_csv(a.out.with_suffix(".csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
