"""Best-of-K arms from scored episodes (score_bok.py episodes.parquet; several batches allowed).

Attempts: per (task, scene instance), episodes ordered by meta.json start_utc; the first K = 3 are used (DESIGN.md:
radio has 3-4 per scene, first 3 used). Scenes with fewer than K attempts are reported and left out of the arms.
Arms per scene: Random = mean true q of the K attempts; Classifier = true q of the attempt with the highest estimated
q, ties split evenly (mean true q over the tied attempts); Perfect = max true q.
Reported per task and estimated-q variant: arm means over scenes, 95% bootstrap CI over scenes (10,000 resamples,
seed 0), paired Classifier - Random with CI, share of scenes where Classifier's expected pick is a max-q attempt,
Spearman correlation of estimated and true q over attempts, scenes where all attempts tie on true q.

usage: python bok_analysis.py --scored DIR [DIR ...] --out <file.md> [--k 3]
"""
import argparse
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


def spearman(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    ep = pd.concat([pd.read_parquet(d / "episodes.parquet") for d in a.scored], ignore_index=True)
    assert not ep.duplicated(["run", "episode"]).any(), "episode scored twice across batches"
    starts, inst = [], []
    for r in ep.itertuples():
        m = json.loads((V / "rollout/runs" / r.run / "shadow" / r.episode / "meta.json").read_text())
        starts.append(m["start_utc"]); inst.append(int(m["instance_id"]))
    ep["start_utc"], ep["instance"] = starts, inst
    assert ep.q_true.notna().all(), ep[ep.q_true.isna()][["run", "episode"]]
    variants = [c for c in ep.columns if c.startswith(("q_amended_", "q_endonly_"))]
    ep = ep.sort_values(["task", "instance", "start_utc"])
    ep["attempt"] = ep.groupby(["task", "instance"]).cumcount() + 1
    L = [f"# Best-of-K results ({', '.join(str(d) for d in a.scored)})", "",
         f"K = {a.k}; attempts = first {a.k} episodes per scene by start time. True q = evaluator q_score.final.", ""]
    rng = np.random.default_rng(0)
    rows = []
    for task, g in ep.groupby("task"):
        cnt = g.groupby("instance").size()
        full = cnt[cnt >= a.k].index
        short = cnt[cnt < a.k]
        g = g[g.instance.isin(full) & (g.attempt <= a.k)]
        L.append(f"## {task}: {len(full)} scenes with {a.k} attempts" +
                 (f"; left out (fewer attempts): {short.to_dict()}" if len(short) else ""))
        if not len(full):
            continue
        per = g.groupby("instance")
        rand = per.q_true.mean()
        perf = per.q_true.max()
        ties = int((per.q_true.nunique() == 1).sum())
        L.append(f"- scenes where all attempts have equal true q: {ties} of {len(full)}")
        L.append(f"- Random {rand.mean():.3f} [{boot(rand, rng)[0]:.3f}, {boot(rand, rng)[1]:.3f}]; "
                 f"Perfect {perf.mean():.3f} [{boot(perf, rng)[0]:.3f}, {boot(perf, rng)[1]:.3f}]")
        L.append("")
        L.append("| estimated-q variant | Classifier | 95% CI | Classifier - Random | 95% CI | picks a max-q attempt | Spearman(est, true) |")
        L.append("|---|---|---|---|---|---|---|")
        for v in variants:
            cl, hit = [], []
            for inst_, s in per:
                top = s[s[v] == s[v].max()]
                cl.append(top.q_true.mean())
                hit.append(float((top.q_true == s.q_true.max()).mean()))
            cl = pd.Series(cl, index=rand.index)
            d = cl - rand
            lo, hi = boot(cl, rng); dlo, dhi = boot(d, rng)
            L.append(f"| {v} | {cl.mean():.3f} | [{lo:.3f}, {hi:.3f}] | {d.mean():+.3f} | [{dlo:+.3f}, {dhi:+.3f}] | "
                     f"{np.mean(hit):.2f} | {spearman(g[v], g.q_true):.2f} |")
            rows.append(dict(task=task, variant=v, scenes=len(full), random=rand.mean(), classifier=cl.mean(),
                             perfect=perf.mean(), diff=d.mean(), diff_lo=dlo, diff_hi=dhi, max_pick=np.mean(hit)))
        L.append("")
    a.out.write_text("\n".join(L) + "\n")
    pd.DataFrame(rows).to_csv(a.out.with_suffix(".csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
