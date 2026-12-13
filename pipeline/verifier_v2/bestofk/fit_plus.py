"""Best-of-K, primary classifier (DESIGN.md note 2026-12-07 01:10 UTC): the 32-task pool PLUS the new INSIDE labels.

Same configuration as fit_all.py (strict.json selection of the 32-task LOTO run) and the same threshold RULE: one
threshold per predicate at max balanced accuracy on pooled out-of-task predictions of demonstration rows. The 32-task
LOTO has no predictions for the new rows, so out-of-task predictions are made here with K task-grouped folds
(default 10; tasks shuffled with seed 0, assigned round-robin): each fold is fitted on the usable pool rows of the other
tasks and predicts the usable pool rows of its own tasks. Then one final fit on every usable pool row.
Rollout data is never used.

usage: python fit_plus.py --source FEATURES::SAMPLES [--source ...] --loto <strict loto dir> --out <dir> [--folds 10]
Writes thresholds.json (+ per-predicate pooled OOF balanced accuracy), oof.parquet, classifier.pt, classifier.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

V = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V / "model" / "experiments" / "v3_joint"))
sys.path.insert(0, str(V / "model"))
import loto_v3 as L  # noqa: E402


def main():
    import torch

    from common import best_threshold, set_determinism, sha256_file, write_json

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True, help="FEATURES::SAMPLES; repeat")
    ap.add_argument("--loto", required=True, help="dir with strict.json of the 32-task run (config selection)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "classifier.pt").exists():
        raise SystemExit("classifier.pt exists; refusing to overwrite")
    torch.set_num_threads(a.threads)
    det = set_determinism(L.FIXED["seed"], "strict")
    cfg = json.loads((Path(a.loto) / "strict.json").read_text())["selected"]["config"]
    cid = cfg["id"]
    L.log(f"selected config {cid}; sources {a.source}")

    df, X, _zs, meta = L.load_data(L.parse_sources(a.source))
    assert df.sample_id.is_unique
    x = X[cfg["input"]]
    y = torch.tensor(df.label.clip(lower=0).to_numpy())
    fitm = (df.pool & df.usable).to_numpy()
    tasks = np.array(sorted(df.loc[fitm, "task_id"].unique()))
    rng = np.random.default_rng(0)
    order = tasks[rng.permutation(len(tasks))]
    fold_of = {int(t): i % a.folds for i, t in enumerate(order)}
    L.log(f"usable pool rows {int(fitm.sum())}; tasks {len(tasks)}; by predicate "
          f"{df[fitm].predicate.value_counts().to_dict()}")

    # 1. out-of-task predictions, K task-grouped folds
    oof = np.full(len(df), np.nan)
    task_all = df.task_id.to_numpy()
    folds_info = []
    for k in range(a.folds):
        held = [t for t, f in fold_of.items() if f == k]
        te_m = fitm & np.isin(task_all, held)
        tr_m = fitm & ~np.isin(task_all, held)
        t0 = time.time()
        logits, _m, info = L.fit_predict(cfg, x, y, torch.from_numpy(np.flatnonzero(tr_m)),
                                         torch.from_numpy(np.flatnonzero(te_m)))
        oof[te_m] = logits
        folds_info.append({"fold": k, "held_tasks": sorted(held), "train_rows": int(tr_m.sum()),
                           "pred_rows": int(te_m.sum()), "seconds": round(time.time() - t0, 1)})
        L.log(f"fold {k}: held {sorted(held)} train {int(tr_m.sum())} pred {int(te_m.sum())} "
              f"{time.time() - t0:.0f}s")
    pd.DataFrame({"sample_id": df.sample_id[fitm].to_numpy(), "task_id": task_all[fitm],
                  "predicate": df.predicate[fitm].to_numpy(), "label": df.label[fitm].to_numpy(),
                  "fold": [fold_of[int(t)] for t in task_all[fitm]], "oof_logit": oof[fitm]}
                 ).to_parquet(out / "oof.parquet", index=False)

    # 2. thresholds: per predicate, max balanced accuracy on pooled out-of-task predictions
    thr, thr_info = {}, {}
    for p in sorted(df.predicate.unique()):
        m = fitm & (df.predicate == p).to_numpy() & np.isfinite(oof)
        yv = df.label.to_numpy()[m]
        if len(np.unique(yv)) < 2:
            thr_info[p] = {"threshold_logit": None, "reason": "single class in usable demo rows", "rows": int(m.sum())}
            continue
        t_, b_ = best_threshold(yv, oof[m])
        thr[p] = float(t_)
        thr_info[p] = {"threshold_logit": float(t_), "pooled_oof_bacc": float(b_), "rows": int(m.sum()),
                       "positives": int((yv == 1).sum()), "tasks": int(df.loc[m, "task_id"].nunique())}
    write_json(out / "thresholds.json", {"config_id": cid, "folds": a.folds, "folds_info": folds_info,
                                         "rule": "pooled out-of-task demo predictions (task-grouped folds), "
                                                 "max balanced accuracy", "per_predicate": thr_info})
    L.log("thresholds: " + json.dumps(thr_info))

    # 3. final fit on every usable pool row
    tr = torch.from_numpy(np.flatnonzero(fitm))
    t0 = time.time()
    _, model, info = L.fit_predict(cfg, x, y, tr, tr[:1])
    info.pop("snapshots", None)
    torch.save({"config": cfg, "fixed": L.FIXED, "state_dict": model.state_dict(), "thresholds_logit": thr,
                "train_rows": "pool & usable: every demonstration row of the 32-task pool + new INSIDE tables",
                **info, "sources": meta["sources"]}, out / "classifier.pt")
    write_json(out / "classifier.json", {"config": cfg, "refit": info, "fit_seconds": time.time() - t0,
                                         "train_rows": int(len(tr)), "determinism": det, "sources": meta["sources"],
                                         "samples_sha256": [sha256_file(s.split("::")[1]) for s in a.source],
                                         "rows_by_predicate": df[fitm].predicate.value_counts().to_dict(),
                                         "tasks": sorted(int(t) for t in df[fitm].task_id.unique())})
    L.log(f"refit {cid} on {len(tr)} rows in {time.time() - t0:.1f}s -> {out}/classifier.pt")


if __name__ == "__main__":
    main()
