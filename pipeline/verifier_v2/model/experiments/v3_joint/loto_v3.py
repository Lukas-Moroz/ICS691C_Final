"""v3_joint: one head on OPEN + INSIDE + TOGGLED_ON, leave-one-task-out (LOTO) selection.

Binding: ../PROTOCOL_V3.md (experiment 1, 4; milestone M1) and ../v2_loto/PROTOCOL.md (grid, selection).
Implementation choices: DESIGN.md (written before any v3 result). Derived from ../v2_loto/loto.py (copy kept as
loto_v2_copy.py); model/*.py are imported, never edited.

Subcommands (run inside the encoder SIF; see run.sh). All outputs go to --out (default: this directory).
  run              fit grid x LOTO folds; resumable (one JSON line per (config, fold) in oof_results.jsonl; OOF
                   logits for every train/val row of the left-out task in oof_preds/).
  verify-snapshot  refit a few ep5 configs from scratch, compare with their epoch-5 snapshots.
  select           per-predicate pooled-OOF thresholds, macro-mean selection, per-predicate LOTO baselines,
                   "visually verified" rule -> selection.json, selection.md.
  tracker          experiment 4 on INSIDE LOTO OOF of the selected config -> tracker/.
  final            ONCE (milestone M1): refit selected config on the whole pool, evaluate test_episode and
                   test_heldout_task per predicate with v1's slices -> final_eval/. Guarded by --i-confirm-m1.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[1]
sys.path.insert(0, str(MODEL_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

V2 = MODEL_DIR.parent
FEAT = MODEL_DIR / "features"
SRC = {
    "open": f"{FEAT}/9fef69e4b599e892/features.pt::{V2}/train_sets/open_hard/samples.parquet",
    "inside_v1": f"{FEAT}/4c5b40e8eda69624/features.pt::{V2}/train_sets/inside_v1/samples.parquet",
    "inside_v2": f"{FEAT}/c35f132610185082/features.pt::{V2}/train_sets/inside_v2/samples.parquet",
    "toggled": f"{FEAT}/6ef453ca33781003/features.pt::{V2}/train_sets/toggled_v1/samples.parquet",
}
DEFAULT_SOURCES = [SRC["open"], SRC["inside_v2"], SRC["toggled"]]
V2_LOTO = HERE.parent / "v2_loto"
EXCLUDE_FLAGS = ["near_occluder"]      # v1 training filter (train.DEFAULT_EXCLUDE_FLAGS), asserted below
IMAGE_EXCLUDE_FLAGS = ["not_visible"]  # INSIDE: kept for the tracker, never used for image training/selection
FIXED = {"lr": 1e-3, "batch_size": 256, "seed": 0}
TIE_EPS = 0.005
MARGIN_GAP = 0.05                      # PROTOCOL_V3 "visually verified"
HEAD_RANK = {"linear": 0, "mlp64": 1, "mlp256": 2}
TRACK_K = (1, 2, 3, 5, 8, 12)
TRACK_DELTA = (0.0, 0.5, 1.0, 2.0, 3.0)


def log(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


class Out:
    def __init__(self, root):
        self.root = Path(root)
        self.oof_jsonl = self.root / "oof_results.jsonl"
        self.oof_dir = self.root / "oof_preds"
        self.pred_index = self.root / "pred_index.parquet"
        self.selection = self.root / "selection.json"
        self.final = self.root / "final_eval"
        self.tracker = self.root / "tracker"
        self.logs = self.root / "logs"


# ------------------------------------------------------------------------------------------------ configs
def all_configs():
    """Complete PROTOCOL.md grid: 3 inputs x (linear 2x2 + MLP 2x2x2x2) = 60 (validity filtered later)."""
    out = []
    for inp in ("A", "B", "C"):
        for wd in (1e-4, 1e-2):
            for ep in (5, 20):
                out.append({"input": inp, "head": "linear", "hidden": None, "dropout": None,
                            "weight_decay": wd, "epochs": ep})
        for h in (64, 256):
            for do in (0.2, 0.5):
                for wd in (1e-4, 1e-2):
                    for ep in (5, 20):
                        out.append({"input": inp, "head": f"mlp{h}", "hidden": h, "dropout": do,
                                    "weight_decay": wd, "epochs": ep})
    for c in out:
        c["id"] = (f"{c['input']}_{c['head']}" + (f"_do{c['dropout']}" if c["dropout"] is not None else "")
                   + f"_wd{c['weight_decay']:g}_ep{c['epochs']}")
    assert len(out) == 60 and len({c["id"] for c in out}) == 60
    return out


def valid_configs(meta, smoke=False):
    cfgs = [c for c in all_configs() if c["input"] in meta["valid_inputs"]]
    if smoke:   # pipeline proof only: two linear configs
        cfgs = [c for c in cfgs if c["head"] == "linear" and c["weight_decay"] == 1e-4]
    return cfgs


# --------------------------------------------------------------------------------------------------- data
def parse_sources(srcs):
    out = []
    for s in srcs:
        s = SRC.get(s, s)
        f, p = s.split("::")
        out.append((Path(f), Path(p)))
    return out


def flag_mask(flags, names):
    """has_any_flag over ','-separated flags (flags are normalised from '|' at load time)."""
    from train import has_any_flag

    return has_any_flag(flags, names)


def load_data(sources, need_inputs=True):
    """Concatenate sources. Returns (df, X dict by valid input variant, zero-shot arrays, meta)."""
    import torch
    from torch.nn import functional as F

    from common import load_samples, sha256_file
    from train import DEFAULT_EXCLUDE_FLAGS, build_inputs, zero_shot

    assert list(DEFAULT_EXCLUDE_FLAGS) == EXCLUDE_FLAGS
    dfs, XA, XC, zs_pair, zs_sig, meta = [], [], [], [], [], {"sources": []}
    enc_ident = None
    c_ok = True
    for k, (fp, sp) in enumerate(sources):
        feat = torch.load(fp, map_location="cpu", weights_only=False)
        df = load_samples(sp)
        s_sha = sha256_file(sp)
        if s_sha != feat["data_sha256"]:
            raise ValueError(f"{sp}: sha256 differs from the table {fp} was extracted from")
        df = df.set_index("sample_id").loc[feat["sample_id"]].reset_index()
        assert np.array_equal(df.label.to_numpy(), feat["label"].numpy())
        assert list(df.split) == list(feat["split"])
        df["label_table"] = df.label
        df["flags"] = df["flags"].str.replace("|", ",", regex=False)
        extra = sp.with_name("samples_extra.parquet")
        ex = pd.read_parquet(extra) if extra.exists() else pd.DataFrame({"sample_id": df.sample_id})
        keep = ["sample_id"] + [c for c in ("role", "cavity_margin_m", "label_geometry", "visible") if c in ex.columns]
        df = df.merge(ex[keep], on="sample_id", how="left", validate="one_to_one")
        if "role" not in df.columns:
            if df.groupby("task_id").args.nunique().max() != 1:
                raise ValueError(f"{sp}: no role column and several objects per task")
            df["role"] = "target"
        if df.role.isna().any():
            raise ValueError(f"{extra}: role missing for some rows")
        n_relabel = 0
        if "cavity_margin_m" in df.columns:
            assert df.cavity_margin_m.notna().all()
            assert ((df.cavity_margin_m > 0).astype(int) == df.label_geometry).all()
            bu = (flag_mask(df["flags"], ["boundary_uncertain"]) & ~flag_mask(df["flags"], IMAGE_EXCLUDE_FLAGS)
                  & (df.label == -1).to_numpy())
            df.loc[bu, "label"] = (df.cavity_margin_m[bu] > 0).astype(int)
            df.loc[bu, "flags"] = df.loc[bu, "flags"].map(lambda f: f + ",relabeled_hard" if f else "relabeled_hard")
            n_relabel = int(bu.sum())
            df["truth_sim"] = df.label_geometry.astype(int)
        else:
            df["truth_sim"] = df.label
        df["source"] = k
        ident = {kk: feat["encoder"].get(kk) for kk in ("model_id", "revision", "sha256")}
        if enc_ident is None:
            enc_ident = ident
        elif ident != enc_ident:
            raise ValueError(f"{fp}: encoder identity differs from the first source")
        dfs.append(df)
        pair, sig = zero_shot(feat)
        zs_pair.append(pair); zs_sig.append(sig)
        cp_finite = bool(torch.isfinite(feat["counterpart_emb"][feat["query_index"]]).all())
        c_ok &= cp_finite
        if need_inputs:
            a = build_inputs(feat)
            XA.append(a)
            if cp_finite:
                i = F.normalize(feat["img_emb"].float(), dim=-1)
                t = F.normalize(feat["txt_emb"].float(), dim=-1)[feat["query_index"]]
                c = F.normalize(feat["counterpart_emb"].float(), dim=-1)[feat["query_index"]]
                s_pos = feat["logit_scale_exp"] * (i * t).sum(1) + feat["logit_bias"]   # as train.zero_shot
                s_neg = feat["logit_scale_exp"] * (i * c).sum(1) + feat["logit_bias"]
                XC.append(torch.cat([a, s_pos[:, None], s_neg[:, None]], 1))
        meta["sources"].append({"features": str(fp), "features_sha256": sha256_file(fp), "samples": str(sp),
                                "samples_sha256": s_sha, "extra": str(extra) if extra.exists() else None,
                                "predicates": sorted(df.predicate.unique()), "rows": int(len(df)),
                                "counterpart_template_available": cp_finite,
                                "counterpart_texts": feat.get("counterpart_texts"),
                                "boundary_uncertain_relabeled_from_margin": n_relabel,
                                "logit_scale_exp": float(feat["logit_scale_exp"]),
                                "logit_bias": float(feat["logit_bias"])})
    df = pd.concat(dfs, ignore_index=True)
    meta["encoder"] = enc_ident
    df["usable"] = ((df.label >= 0).to_numpy() & ~flag_mask(df["flags"], EXCLUDE_FLAGS)
                    & ~flag_mask(df["flags"], IMAGE_EXCLUDE_FLAGS))
    heldout_tasks = set(df.loc[df.split == "test_heldout_task", "task_id"])
    df["pool"] = df.split.isin(["train", "val"]).to_numpy() & ~df.task_id.isin(heldout_tasks).to_numpy()
    meta["heldout_tasks"] = sorted(int(t) for t in heldout_tasks)
    meta["heldout_task_by_predicate"] = {p: sorted(int(t) for t in g.task_id.unique())
                                         for p, g in df[df.split == "test_heldout_task"].groupby("predicate")}
    meta["predicates"] = sorted(df.predicate.unique())
    meta["valid_inputs"] = ["A"] + (["B"] if len(meta["predicates"]) == 1 else []) + (["C"] if c_ok else [])
    meta["skipped_inputs"] = {}
    if len(meta["predicates"]) > 1:
        meta["skipped_inputs"]["B"] = "image only is invalid with several predicates (PROTOCOL_V3)"
    if not c_ok:
        meta["skipped_inputs"]["C"] = ("counterpart query undefined for some predicates (model/common."
                                       "counterpart_query has only 'open'; cached features have NaN counterparts): "
                                       + str({s['predicates'][0]: s['counterpart_template_available']
                                              for s in meta["sources"]}))
    ep_max = df.groupby(["source", "task_id", "episode_id"]).t_seconds.transform("max").replace(0, np.nan)
    df["t_norm"] = (df.t_seconds / ep_max).fillna(0.0)   # = evaluate.baselines, per source table
    zs = {"zeroshot_pair": np.concatenate(zs_pair), "zeroshot_sigmoid": np.concatenate(zs_sig)}
    X = {}
    if need_inputs:
        X["A"] = torch.cat(XA)
        if c_ok:
            X["C"] = torch.cat(XC)
            if not torch.isfinite(X["C"]).all():
                raise ValueError("input C has non-finite zero-shot logits")
    return df, X, zs, meta


def folds(df):
    return sorted(int(t) for t in df.loc[df.pool & df.usable, "task_id"].unique())


def pred_rows(df):
    """Rows that get OOF predictions: every train/val row of a non-held-out task (also -1 / not_visible)."""
    return df.pool.to_numpy()


# ------------------------------------------------------------------------------------------------ fitting
def fit_predict(cfg, x, y, train_idx, pred_idx, snapshot_epochs=()):
    """Identical to v2_loto/loto.py fit_predict (fixed epochs, class-weighted BCE, seed 0)."""
    import torch
    from torch.nn import functional as F

    from train import make_head, make_opt, predict

    hcfg = {"hidden": cfg["hidden"], "dropout": cfg["dropout"], "lr": FIXED["lr"],
            "weight_decay": cfg["weight_decay"]}
    torch.manual_seed(FIXED["seed"])
    gen = torch.Generator().manual_seed(FIXED["seed"])
    model = make_head("linear" if cfg["head"] == "linear" else "mlp", x.shape[1], hcfg)
    opt = make_opt(model, hcfg)
    ytr = y[train_idx].float()
    n_pos = float(ytr.sum()); n_neg = float(len(ytr) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training rows need both classes")
    pos_weight = torch.tensor(n_neg / n_pos)
    yf = y.float()
    losses, snaps = [], {}
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        perm = train_idx[torch.randperm(len(train_idx), generator=gen)]
        for b in perm.split(FIXED["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[b]).flatten(), yf[b], pos_weight=pos_weight)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        losses.append(total / len(train_idx))
        if epoch in snapshot_epochs:
            snaps[epoch] = (predict(model, x[pred_idx], "cpu").numpy(), list(losses))
    logits = predict(model, x[pred_idx], "cpu").numpy()
    return logits, model, {"pos_weight": float(pos_weight), "train_rows": int(len(train_idx)),
                           "train_pos": int(n_pos), "epoch_train_loss": losses, "snapshots": snaps}


_W = {}


def _worker_init(sources, threads):
    import torch

    from common import set_determinism

    torch.set_num_threads(threads)
    set_determinism(FIXED["seed"], "strict")
    df, X, _, _ = load_data(sources)
    _W.update(df=df, X=X, y=torch.tensor(df.label.clip(lower=0).to_numpy()))


def _job(args):
    import torch

    cfg, task, snap = args
    df, X, y = _W["df"], _W["X"], _W["y"]
    sel = (df.pool & df.usable).to_numpy()
    tr = torch.from_numpy(np.flatnonzero(sel & (df.task_id != task).to_numpy()))
    te = np.flatnonzero(pred_rows(df) & (df.task_id == task).to_numpy())
    t0 = time.time()
    logits, _, info = fit_predict(cfg, X[cfg["input"]], y, tr, torch.from_numpy(te), snapshot_epochs=snap)
    return cfg, task, te, logits, info, time.time() - t0, torch.get_num_threads()


def build_pred_index(df):
    p = df[pred_rows(df)]
    return pd.DataFrame({"row": p.index, "sample_id": p.sample_id, "source": p.source, "predicate": p.predicate,
                         "task_id": p.task_id, "episode_id": p.episode_id, "args": p.args, "frame": p.frame,
                         "t_seconds": p.t_seconds, "t_norm": p.t_norm, "label": p.label,
                         "label_table": p.label_table, "truth_sim": p.truth_sim, "flags": p["flags"],
                         "role": p.role, "split": p.split, "phase_name": p.phase_name, "usable": p.usable})


def cmd_run(a):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from common import auroc, runtime_info

    o = Out(a.out)
    o.root.mkdir(parents=True, exist_ok=True); o.oof_dir.mkdir(exist_ok=True); o.logs.mkdir(exist_ok=True)
    sources = parse_sources(a.sources)
    df, _, _, meta = load_data(sources, need_inputs=False)
    idx = build_pred_index(df)
    if o.pred_index.exists():
        old = pd.read_parquet(o.pred_index)
        if not old.reset_index(drop=True).equals(idx.reset_index(drop=True)):
            raise ValueError("pred_index.parquet differs from current data: refusing to resume")
    else:
        idx.to_parquet(o.pred_index, index=False)
    pool = df[df.pool & df.usable]
    task_folds = folds(df)
    log(f"sources={[str(s) for s in sources]} predicates={meta['predicates']} heldout_tasks={meta['heldout_tasks']}")
    log(f"pool usable rows={len(pool)} (pos {int(pool.label.sum())}); per predicate "
        f"{pool.groupby('predicate').size().to_dict()}; OOF-predicted rows={len(idx)}")
    log(f"folds (task_id)={task_folds}; per-fold usable rows by predicate="
        f"{pool.groupby(['task_id', 'predicate']).size().unstack(fill_value=0).to_dict('index')}")
    for k, v in meta["skipped_inputs"].items():
        log(f"SKIP input {k}: {v}")
    assert not set(meta["heldout_tasks"]) & set(task_folds)
    assert set(pool.split) <= {"train", "val"}
    cfgs = valid_configs(meta, a.smoke)
    done = set()
    if o.oof_jsonl.exists():
        for line in o.oof_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if (o.oof_dir / r["oof_file"]).exists():
                    done.add((r["config_id"], r["task_id"]))
    by_id = {c["id"]: c for c in cfgs}
    sib = lambda c: c["id"].replace("_ep20", "_ep5")  # noqa: E731
    jobs = []
    for c in cfgs:
        for t in task_folds:
            if c["epochs"] == 20 and (c["id"], t) not in done:
                jobs.append((c, t, (5,) if (sib(c), t) not in done else ()))
            elif c["epochs"] == 5 and (c["id"], t) not in done and \
                    (c["id"].replace("_ep5", "_ep20"), t) in done:
                jobs.append((c, t, ()))
    n_remaining = sum(1 for c in cfgs for t in task_folds if (c["id"], t) not in done)
    jobs.sort(key=lambda j: -(j[0]["epochs"] * (1 + (j[0]["hidden"] or 0) / 16)))
    log(f"configs={len(cfgs)} jobs total={len(cfgs) * len(task_folds)} done={len(done)} remaining={n_remaining} "
        f"(as {len(jobs)} fits) workers={a.workers} threads/worker={a.threads}")
    if a.limit:
        jobs = jobs[:a.limit]
    (o.logs / f"runtime_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(
        json.dumps({"runtime": runtime_info(), "meta": meta, "args": vars(a)}, indent=1, default=str))
    if not jobs:
        return
    ctx = mp.get_context("spawn")
    t0 = time.time()
    lab = df.label.to_numpy(); usable = df.usable.to_numpy()
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_worker_init,
                             initargs=(sources, a.threads)) as ex, open(o.oof_jsonl, "a") as fh:
        futs = [ex.submit(_job, j) for j in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            cfg, task, te, logits, info, secs, nthr = fut.result()
            snaps = info.pop("snapshots")
            outs = [(cfg, logits, info, None)]
            for ep, (lg, losses) in snaps.items():
                c5 = by_id[cfg["id"].replace("_ep20", f"_ep{ep}")]
                outs.append((c5, lg, {**info, "epoch_train_loss": losses},
                             f"epoch-{ep} snapshot of the {cfg['id']} fit (same seed/data order; constant lr)"))
            u = usable[te]; y = lab[te][u]
            for c, lg, inf, derived in outs:
                name = f"{c['id']}__task{task}.npy"
                np.save(o.oof_dir / name, lg.astype(np.float32))
                rec = {"config_id": c["id"], "config": c, "task_id": task, "oof_file": name,
                       "n_pred_rows": int(len(te)), "n": int(u.sum()), "n_pos": int(y.sum()),
                       "auroc_usable_all_predicates": auroc(y, lg[u]),
                       "seconds": round(secs, 2), "threads": nthr, **inf,
                       "derived_from": derived, "fixed": FIXED, "finished": time.strftime("%FT%T")}
                fh.write(json.dumps(rec) + "\n"); fh.flush(); os.fsync(fh.fileno())
                log(f"[{n}/{len(jobs)}] {c['id']} task{task}: auroc(all preds)={rec['auroc_usable_all_predicates']:.3f} "
                    f"{secs:.1f}s (elapsed {time.time() - t0:.0f}s)")


def cmd_verify_snapshot(a):
    import torch

    o = Out(a.out)
    _worker_init(parse_sources(a.sources), a.threads)
    recs = [json.loads(l) for l in o.oof_jsonl.read_text().splitlines() if l.strip()]
    derived = [r for r in recs if r.get("derived_from")]
    want = ["A_linear_wd0.0001_ep5", "A_mlp64_do0.5_wd0.01_ep5", "A_mlp256_do0.2_wd0.0001_ep5"]
    out = []
    for cid in want:
        r = next((r for r in derived if r["config_id"] == cid), None)
        if r is None:
            continue
        lg = _job((r["config"], r["task_id"], ()))[3]
        snap = np.load(o.oof_dir / r["oof_file"])
        out.append({"config_id": cid, "task_id": r["task_id"], "max_abs_diff": float(np.abs(lg - snap).max()),
                    "bitwise_equal": bool(np.array_equal(lg.astype(np.float32), snap)),
                    "threads": torch.get_num_threads()})
        log(out[-1])
    (o.logs / "verify_snapshot.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------- selection
def fold_eval(y, s, task, thr):
    from common import auroc, balanced_accuracy

    out = {}
    for t in sorted(np.unique(task)):
        m = task == t
        out[int(t)] = {"bacc": balanced_accuracy(y[m], s[m] >= thr), "auroc": auroc(y[m], s[m]),
                       "n": int(m.sum()), "n_pos": int(y[m].sum())}
    return out


def _mean(per, k):
    return float(np.mean([v[k] for v in per.values()]))


def load_oof(o, idx, cfg_ids, recs, task_folds):
    """Assemble OOF logits over pred_index rows for each config id."""
    out = {}
    task_all = idx.task_id.to_numpy()
    for cid in cfg_ids:
        s = np.full(len(idx), np.nan)
        for t in task_folds:
            sel = np.flatnonzero(task_all == t)
            arr = np.load(o.oof_dir / recs[cid][t]["oof_file"])
            assert len(arr) == len(sel)
            s[sel] = arr
        assert np.isfinite(s).all()
        out[cid] = s
    return out


def per_predicate_scores(idx_u, s_u, shared_thr=None):
    """Per predicate: pooled-OOF threshold (or a shared one), fold bacc/AUROC, means."""
    from common import best_threshold

    res = {}
    for p in sorted(idx_u.predicate.unique()):
        m = (idx_u.predicate == p).to_numpy()
        y, s, task = idx_u.label.to_numpy()[m], s_u[m], idx_u.task_id.to_numpy()[m]
        if shared_thr is None:
            thr, pooled = best_threshold(y, s)
        else:
            thr, pooled = shared_thr, float("nan")
        per = fold_eval(y, s, task, thr)
        res[p] = {"threshold_logit": thr, "pooled_oof_bacc": pooled, "mean_fold_bacc": _mean(per, "bacc"),
                  "mean_fold_auroc": _mean(per, "auroc"), "n_folds": len(per), "folds": per}
    return res


def loto_baselines(pool):
    """Per predicate, under the same LOTO folds and rows as the heads (pool & usable)."""
    from common import best_threshold
    from evaluate import fit_binned

    out = {}
    for p, g in pool.groupby("predicate"):
        y, task = g.label.to_numpy(), g.task_id.to_numpy()
        res = {}
        # majority: other-task prior; predicts one class -> balanced accuracy 0.5 by construction
        per = {}
        for t in sorted(np.unique(task)):
            prior = float(y[task != t].mean())
            pred = np.full((task == t).sum(), prior >= 0.5)
            from common import balanced_accuracy
            per[int(t)] = {"bacc": balanced_accuracy(y[task == t], pred), "auroc": 0.5, "n": int((task == t).sum()),
                           "n_pos": int(y[task == t].sum()), "train_prior": prior}
        res["majority"] = {"per_fold": per, "mean_fold_bacc": _mean(per, "bacc"), "mean_fold_auroc": 0.5}
        for name in ("zeroshot_pair", "zeroshot_sigmoid"):
            s = g[f"score_{name}"].to_numpy(float)
            if not np.isfinite(s).all():
                res[name] = {"undefined": "no counterpart template for this predicate" if name == "zeroshot_pair"
                             else "non-finite scores"}
                continue
            per = {}
            for t in sorted(np.unique(task)):   # threshold calibrated on the OTHER tasks of this predicate
                thr_t, _ = best_threshold(y[task != t], s[task != t])
                per[int(t)] = {**fold_eval(y[task == t], s[task == t], task[task == t], thr_t)[int(t)],
                               "threshold_from_other_tasks": thr_t}
            thr, pooled = best_threshold(y, s)
            at_pooled = fold_eval(y, s, task, thr)
            res[name] = {"per_fold_loto_threshold": per, "mean_fold_bacc": _mean(per, "bacc"),
                         "mean_fold_auroc": _mean(per, "auroc"), "pooled_threshold": thr,
                         "per_fold_pooled_threshold": at_pooled,
                         "mean_fold_bacc_pooled_threshold": _mean(at_pooled, "bacc")}
        tn = g.t_norm.to_numpy(); tgt = (g.role == "target").to_numpy()
        oof = np.full(len(g), np.nan)
        for t in sorted(np.unique(task)):
            fitm = (task != t) & tgt
            lookup, _ = fit_binned(tn[fitm], y[fitm])
            oof[task == t] = lookup(tn[task == t])
        thr, pooled = best_threshold(y, oof)
        per = fold_eval(y, oof, task, thr)
        res["elapsed_time_norm"] = {"score": "evaluate.fit_binned on t_seconds / episode max (20 quantile bins)",
                                    "fit_rows": "pool & usable & role==target of the other tasks, same predicate",
                                    "pooled_threshold": thr, "pooled_bacc": pooled, "per_fold": per,
                                    "mean_fold_bacc": _mean(per, "bacc"), "mean_fold_auroc": _mean(per, "auroc")}
        ph = g.phase_name.to_numpy()
        oof = np.full(len(g), np.nan)
        for t in sorted(np.unique(task)):
            fm = task != t
            rates = pd.Series(y[fm]).groupby(ph[fm]).mean()
            oof[task == t] = pd.Series(ph[task == t]).map(rates).fillna(float(y[fm].mean())).to_numpy()
        thr, pooled = best_threshold(y, oof)
        per = fold_eval(y, oof, task, thr)
        res["phase_lookup"] = {"fit_rows": "pool & usable rows of the other tasks, same predicate; unseen phase -> prior",
                               "pooled_threshold": thr, "per_fold": per, "mean_fold_bacc": _mean(per, "bacc"),
                               "mean_fold_auroc": _mean(per, "auroc")}
        out[p] = res
    return out


def complexity(c):
    return (HEAD_RANK[c["head"]], c["epochs"])


def choose(rows, key_b, key_a):
    rows = sorted(rows, key=lambda r: (-r[key_b], -r[key_a], complexity(r["config"]), r["config_id"]))
    best = rows[0][key_b]
    tied = [r for r in rows if r[key_b] >= best - TIE_EPS]
    best_auc = max(r[key_a] for r in tied)
    tied_auc = [r for r in tied if r[key_a] >= best_auc - TIE_EPS]
    chosen = sorted(tied_auc, key=lambda r: (complexity(r["config"]), -r[key_b], -r[key_a], r["config_id"]))[0]
    strict_auc = max(tied, key=lambda r: (r[key_a], -HEAD_RANK[r["config"]["head"]]))
    return rows, tied, tied_auc, chosen, strict_auc


def visually_verified(model_pp, elapsed):
    out = {}
    for p, m in model_pp.items():
        e = elapsed[p]["per_fold"]
        folds_ = sorted(m["folds"])
        ahead = [t for t in folds_ if m["folds"][t]["bacc"] > e[t]["bacc"]]
        need = math.ceil(0.8 * len(folds_))
        gap = m["mean_fold_bacc"] - elapsed[p]["mean_fold_bacc"]
        out[p] = {"model_mean_fold_bacc": m["mean_fold_bacc"], "elapsed_mean_fold_bacc": elapsed[p]["mean_fold_bacc"],
                  "gap": gap, "folds_ahead": len(ahead), "n_folds": len(folds_), "folds_needed": need,
                  "per_fold": {t: {"model": m["folds"][t]["bacc"], "elapsed": e[t]["bacc"]} for t in folds_},
                  "visually_verified": bool(gap >= MARGIN_GAP and len(ahead) >= need)}
    return out


def cmd_select(a):
    from common import best_threshold, write_json

    o = Out(a.out)
    sources = parse_sources(a.sources)
    df, _, zs, meta = load_data(sources, need_inputs=False)
    for k, v in zs.items():
        df[f"score_{k}"] = v
    idx = pd.read_parquet(o.pred_index)
    assert idx.reset_index(drop=True).equals(build_pred_index(df).reset_index(drop=True))
    recs = {}
    for line in o.oof_jsonl.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs.setdefault(r["config_id"], {})[r["task_id"]] = r
    task_folds = folds(df)
    expected = valid_configs(meta, a.smoke)
    missing = [(c["id"], t) for c in expected for t in task_folds if t not in recs.get(c["id"], {})]
    if missing:
        raise SystemExit(f"{len(missing)} (config, fold) results missing, e.g. {missing[:5]}: run first")
    oof = load_oof(o, idx, [c["id"] for c in expected], recs, task_folds)
    u = idx.usable.to_numpy()
    idx_u = idx[u].reset_index(drop=True)
    rows = []
    for c in expected:
        s_u = oof[c["id"]][u]
        pp = per_predicate_scores(idx_u, s_u)
        thr_g, _ = best_threshold(idx_u.label.to_numpy(), s_u)
        pp_g = per_predicate_scores(idx_u, s_u, shared_thr=thr_g)
        rows.append({"config_id": c["id"], "config": c,
                     "macro_bacc": float(np.mean([v["mean_fold_bacc"] for v in pp.values()])),
                     "macro_auroc": float(np.mean([v["mean_fold_auroc"] for v in pp.values()])),
                     "per_predicate": pp,
                     "shared_threshold_logit": thr_g,
                     "macro_bacc_shared_threshold": float(np.mean([v["mean_fold_bacc"] for v in pp_g.values()])),
                     "per_predicate_shared_threshold": {p: v["mean_fold_bacc"] for p, v in pp_g.items()}})
    rows, tied, tied_auc, chosen, strict_auc = choose(rows, "macro_bacc", "macro_auroc")
    _, _, _, chosen_g, _ = choose([dict(r) for r in rows], "macro_bacc_shared_threshold", "macro_auroc")
    for i, r in enumerate(rows, 1):
        r["rank_primary"] = i
    pool = df[df.pool & df.usable]
    base = loto_baselines(pool)
    vv = visually_verified(chosen["per_predicate"], {p: b["elapsed_time_norm"] for p, b in base.items()})
    out = {"protocol": [str(HERE.parent / "PROTOCOL_V3.md"), str(V2_LOTO / "PROTOCOL.md")],
           "design": str(HERE / "DESIGN.md"), "meta": meta, "smoke": a.smoke, "folds_task_ids": task_folds,
           "pool_rows": int(u.sum()), "pool_pos": int(idx_u.label.sum()),
           "pool_rows_by_predicate": idx_u.groupby("predicate").size().to_dict(),
           "folds_by_predicate": {p: sorted(int(t) for t in g.task_id.unique()) for p, g in idx_u.groupby("predicate")},
           "selection_rule": {
               "primary": "macro mean over predicates of (mean over that predicate's LOTO folds of balanced accuracy "
                          "at ONE threshold per predicate = argmax bal. acc on that predicate's pooled OOF logits)",
               "tie_break_as_implemented": f"primary >= best-{TIE_EPS} tied; keep macro mean fold AUROC >= "
                                           f"best-{TIE_EPS}; then simplest (linear < mlp64 < mlp256, fewer epochs)",
               "alternative_reading_exact_auroc": strict_auc["config_id"],
               "sensitivity_single_shared_threshold": chosen_g["config_id"]},
           "n_tied_primary": len(tied), "tied_primary_ids": [r["config_id"] for r in tied],
           "n_tied_after_auroc": len(tied_auc), "tied_after_auroc_ids": [r["config_id"] for r in tied_auc],
           "selected": {"config_id": chosen["config_id"], "config": chosen["config"],
                        "macro_bacc": chosen["macro_bacc"], "macro_auroc": chosen["macro_auroc"],
                        "thresholds_logit": {p: v["threshold_logit"] for p, v in chosen["per_predicate"].items()},
                        "per_predicate": chosen["per_predicate"]},
           "baselines_loto": base, "visually_verified": vv, "ranking": rows}
    if o.selection.exists() and not a.smoke:
        old = json.loads(o.selection.read_text())
        if old["selected"]["config_id"] != out["selected"]["config_id"]:
            raise SystemExit(f"selection.json exists with a different choice ({old['selected']['config_id']}); "
                             "refusing to overwrite")
        log("selection.json exists with the same selected config; rewriting identical selection")
    write_json(o.selection, out)
    write_selection_md(o, out)
    log(f"selected {chosen['config_id']}: macro bacc {chosen['macro_bacc']:.4f}, macro AUROC "
        f"{chosen['macro_auroc']:.4f}; tied {len(tied)}, after AUROC {len(tied_auc)}; exact-AUROC -> "
        f"{strict_auc['config_id']}; shared-threshold reading -> {chosen_g['config_id']}")
    print((o.root / "selection.md").read_text())


def write_selection_md(o, s):
    sel = s["selected"]
    L = [f"# v3_joint LOTO selection{' (SMOKE: pipeline proof only)' if s['smoke'] else ''}\n",
         f"Pool rows {s['pool_rows']} by predicate {s['pool_rows_by_predicate']}; folds (task_id) {s['folds_task_ids']}.",
         f"Skipped inputs: {s['meta']['skipped_inputs']}\n",
         f"Selected `{sel['config_id']}`: macro LOTO bal. acc {sel['macro_bacc']:.3f}, macro AUROC "
         f"{sel['macro_auroc']:.3f}. Tied on primary: {s['n_tied_primary']}, after AUROC: {s['n_tied_after_auroc']}. "
         f"Exact-AUROC reading -> `{s['selection_rule']['alternative_reading_exact_auroc']}`; single shared threshold "
         f"-> `{s['selection_rule']['sensitivity_single_shared_threshold']}`.\n",
         "## Per predicate (mean LOTO fold balanced accuracy / mean fold AUROC)\n",
         "| predicate | folds | model | elapsed (norm.) | zero-shot pair | zero-shot sigmoid | phase lookup | majority | gap vs elapsed | folds ahead | visually verified |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, m in sel["per_predicate"].items():
        b = s["baselines_loto"][p]; v = s["visually_verified"][p]
        f = lambda r: (f"{r['mean_fold_bacc']:.3f} / {r['mean_fold_auroc']:.3f}" if "mean_fold_bacc" in r  # noqa: E731
                       else "undefined")
        L.append(f"| {p} | {m['n_folds']} | {m['mean_fold_bacc']:.3f} / {m['mean_fold_auroc']:.3f} | "
                 f"{f(b['elapsed_time_norm'])} | {f(b['zeroshot_pair'])} | {f(b['zeroshot_sigmoid'])} | "
                 f"{f(b['phase_lookup'])} | {b['majority']['mean_fold_bacc']:.3f} | {v['gap']:+.3f} | "
                 f"{v['folds_ahead']}/{v['n_folds']} (need {v['folds_needed']}) | "
                 f"{'YES' if v['visually_verified'] else 'no'} |")
    L.append("\n## Per fold (balanced accuracy: model vs elapsed)\n")
    for p, v in s["visually_verified"].items():
        L.append(f"- {p}: " + ", ".join(f"task {t}: {x['model']:.3f} vs {x['elapsed']:.3f}" for t, x in v["per_fold"].items()))
    L.append("\n## Top 12 configs\n\n| rank | config | macro bacc | macro AUROC | " +
             " | ".join(sel["per_predicate"]) + " | macro bacc (shared thr.) |")
    L.append("|---|---|---|---|" + "---|" * len(sel["per_predicate"]) + "---|")
    for r in s["ranking"][:12]:
        L.append(f"| {r['rank_primary']} | {r['config_id']} | {r['macro_bacc']:.3f} | {r['macro_auroc']:.3f} | "
                 + " | ".join(f"{r['per_predicate'][p]['mean_fold_bacc']:.3f}" for p in sel["per_predicate"])
                 + f" | {r['macro_bacc_shared_threshold']:.3f} |")
    (o.root / "selection.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ tracker
def latch(logit_minus_thr, visible, k, delta):
    """Latch on one (episode, pair) sequence in time order. Returns state per frame (0/1)."""
    state, cp, cn = 0, 0, 0
    out = np.zeros(len(visible), np.int8)
    for i in range(len(visible)):
        if visible[i]:
            z = logit_minus_thr[i]
            cp = cp + 1 if z >= delta else 0
            cn = cn + 1 if z <= -delta else 0
            if delta == 0 and z == 0:   # z == 0 counts as positive (pred = logit >= thr)
                cn = 0
            if cp >= k:
                state = 1
            elif cn >= k:
                state = 0
        out[i] = state
    return out


def cmd_tracker(a):
    from common import balanced_accuracy, best_threshold, binary_metrics, write_json
    from evaluate import fit_binned

    o = Out(a.out)
    sel = json.loads(o.selection.read_text())
    cid = sel["selected"]["config_id"]
    idx = pd.read_parquet(o.pred_index)
    recs = {}
    for line in o.oof_jsonl.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs.setdefault(r["config_id"], {})[r["task_id"]] = r
    s = load_oof(o, idx, [cid], recs, sel["folds_task_ids"])[cid]
    idx["logit"] = s
    thr = sel["selected"]["thresholds_logit"]["inside"]
    g = idx[idx.predicate == "inside"].copy()
    g["visible"] = ~flag_mask(g["flags"], ["not_visible"])
    g = g.sort_values(["source", "task_id", "episode_id", "args", "frame"]).reset_index(drop=True)
    assert not g.duplicated(["source", "task_id", "episode_id", "args", "frame"]).any()
    seqs = [np.asarray(ix) for ix in g.groupby(["source", "task_id", "episode_id", "args"], sort=False).indices.values()]
    z = (g.logit - thr).to_numpy(); vis = g.visible.to_numpy(); y = g.truth_sim.to_numpy(); task = g.task_id.to_numpy()
    tasks = sorted(np.unique(task))

    def per_fold(pred, mask=None):
        m0 = np.ones(len(y), bool) if mask is None else mask
        return {int(t): balanced_accuracy(y[(task == t) & m0], pred[(task == t) & m0]) for t in tasks}

    grid = {}
    for k in TRACK_K:
        for d in TRACK_DELTA:
            st = np.zeros(len(g), np.int8)
            for ix in seqs:
                st[ix] = latch(z[ix], vis[ix], k, d)
            pf = per_fold(st)
            grid[(k, d)] = {"k": k, "delta": d, "per_fold": pf, "mean_fold_bacc": float(np.mean(list(pf.values()))),
                            "state": st}
    keyf = lambda kd: (grid[kd]["mean_fold_bacc"], -kd[0], -kd[1])  # noqa: E731  ties: smaller k, delta
    glob = max(grid, key=keyf)
    nested = {}
    for t in tasks:
        others = [u for u in tasks if u != t]
        kd = max(grid, key=lambda kd: (np.mean([grid[kd]["per_fold"][u] for u in others]), -kd[0], -kd[1]))
        nested[int(t)] = {"k": kd[0], "delta": kd[1], "bacc": grid[kd]["per_fold"][int(t)]}
    nested_pred = np.zeros(len(g), np.int8)
    for t in tasks:
        kd = (nested[int(t)]["k"], nested[int(t)]["delta"])
        nested_pred[task == t] = grid[kd]["state"][task == t]
    # per-frame model alone
    pf_pred = (z >= 0).astype(np.int8)
    wrong_nv = np.where(vis, pf_pred, 1 - y)            # not_visible frames forced wrong
    # elapsed time: binned P(truth | t_norm) on the other tasks' frames (target pairs, all frames), pooled-OOF thr
    tn = g.t_norm.to_numpy(); tgt = (g.role == "target").to_numpy()
    el = np.full(len(g), np.nan)
    for t in tasks:
        lookup, _ = fit_binned(tn[(task != t) & tgt], y[(task != t) & tgt])
        el[task == t] = lookup(tn[task == t])
    el_thr, _ = best_threshold(y, el)
    el_pred = (el >= el_thr).astype(np.int8)
    el_nested = np.zeros(len(g), np.int8)
    for t in tasks:
        th, _ = best_threshold(y[task != t], el[task != t])
        el_nested[task == t] = el[task == t] >= th

    def summ(pred, mask=None, note=""):
        pf = per_fold(pred, mask)
        m0 = np.ones(len(y), bool) if mask is None else mask
        bm = binary_metrics(y[m0], pred[m0])
        return {"mean_fold_bacc": float(np.mean(list(pf.values()))), "per_fold": pf, "pooled": bm,
                "coverage": float(m0.mean()), "note": note}

    methods = {
        "tracker_nested_loto": summ(nested_pred, note="(k, delta) chosen on the other folds, applied to the left-out fold"),
        "tracker_global": summ(grid[glob]["state"], note=f"(k, delta)={glob} chosen on all folds (optimistic; carried to M4)"),
        "per_frame_not_visible_wrong": summ(wrong_nv, note="model on visible frames; not_visible frames counted wrong"),
        "per_frame_abstain_not_visible": summ(pf_pred, vis, note="model on visible frames only; not_visible excluded"),
        "per_frame_predict_not_visible": summ(pf_pred, note="model applied to every crop, also not_visible"),
        "elapsed_time_norm": summ(el_pred, note="binned P(truth|t_norm) fit on other tasks' target-pair frames; pooled-OOF thr"),
        "elapsed_time_norm_nested_thr": summ(el_nested, note="same, threshold from the other folds"),
    }
    rows = []
    for (k, d), v in sorted(grid.items()):
        rows.append({"k": k, "delta": d, "mean_fold_bacc": v["mean_fold_bacc"], "per_fold": v["per_fold"]})
    # target-pair-only and visible/not_visible breakdown for the main methods
    tgt_m = tgt
    breakdown = {}
    for name, pred in (("tracker_nested_loto", nested_pred), ("per_frame_not_visible_wrong", wrong_nv),
                       ("per_frame_predict_not_visible", pf_pred), ("elapsed_time_norm", el_pred)):
        breakdown[name] = {"target_pairs_only": summ(pred, tgt_m)["mean_fold_bacc"],
                           "visible_frames_only": summ(pred, vis)["mean_fold_bacc"],
                           "not_visible_frames_only_accuracy": float((pred[~vis] == y[~vis]).mean())}
    starts = np.array([ix[0] for ix in seqs])
    res = {"config_id": cid, "threshold_logit_inside": thr, "n_frames": int(len(g)),
           "n_not_visible": int((~vis).sum()), "n_sequences": len(seqs), "folds": [int(t) for t in tasks],
           "frames_by_fold": {int(t): int((task == t).sum()) for t in tasks},
           "truth_positive_rate": float(y.mean()), "truth_positive_rate_not_visible": float(y[~vis].mean()),
           "sequences_starting_inside": int(y[starts].sum()),
           "frame_spacing_counts": g.groupby(["source", "task_id", "episode_id", "args"]).frame.diff().value_counts().head(6).to_dict(),
           "rule": "start 0; set after k consecutive visible frames with logit-thr >= delta; clear after k "
                   "consecutive visible frames with logit-thr <= -delta; not_visible frames skipped",
           "grid_k": TRACK_K, "grid_delta": TRACK_DELTA, "global_choice": {"k": glob[0], "delta": glob[1]},
           "nested_choice": nested, "methods": methods, "breakdown": breakdown, "grid": rows,
           "scoring": "per-frame balanced accuracy vs samples_extra.label_geometry on ALL INSIDE pool frames "
                      "(train/val of non-held-out tasks), mean over LOTO folds (task)"}
    o.tracker.mkdir(exist_ok=True)
    write_json(o.tracker / "tracker_results.json", res)
    g2 = g[["sample_id", "source", "task_id", "episode_id", "args", "frame", "role", "visible", "truth_sim", "logit"]].copy()
    g2["tracker_nested"] = nested_pred; g2["tracker_global"] = grid[glob]["state"]; g2["elapsed_score"] = el
    g2.to_parquet(o.tracker / "frame_predictions.parquet", index=False)
    L = [f"# Tracker (experiment 4) on INSIDE LOTO OOF of `{cid}`\n",
         f"Frames {len(g)} ({int((~vis).sum())} not_visible), {len(seqs)} (episode, pair) sequences, folds {res['folds']}. "
         f"Truth = simulator `label_geometry`. Global choice k={glob[0]}, delta={glob[1]}; nested choices "
         + ", ".join(f"task {t}: k={v['k']},d={v['delta']}" for t, v in nested.items()) + "\n",
         "| method | mean LOTO fold bal. acc (all frames) | per fold | coverage |", "|---|---|---|---|"]
    for n, m in methods.items():
        L.append(f"| {n} | {m['mean_fold_bacc']:.3f} | " + ", ".join(f"{t}: {v:.3f}" for t, v in m["per_fold"].items())
                 + f" | {m['coverage']:.3f} |")
    L.append("\n| method | target pairs only | visible frames only | accuracy on not_visible frames |\n|---|---|---|---|")
    for n, b in breakdown.items():
        L.append(f"| {n} | {b['target_pairs_only']:.3f} | {b['visible_frames_only']:.3f} | {b['not_visible_frames_only_accuracy']:.3f} |")
    (o.tracker / "tracker.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# -------------------------------------------------------------------------------------------------- final
def cmd_final(a):
    import torch

    from common import best_threshold, runtime_info, set_determinism, sha256_file, write_json
    from evaluate import (BOOTSTRAP_SLICES, SAME_MODEL_ARGS, bootstrap, fit_binned, fmt, metrics_for,
                          slice_masks)

    o = Out(a.out)
    if not a.i_confirm_m1:
        raise SystemExit("final = milestone M1 (held-out evaluated once). Pass --i-confirm-m1.")
    if (o.final / "metrics.json").exists() or (o.final / "STARTED").exists():
        raise SystemExit("final_eval already ran or started: the final evaluation runs once")
    sel = json.loads(o.selection.read_text())
    if sel.get("smoke"):
        raise SystemExit("selection.json is a smoke selection")
    cfg = sel["selected"]["config"]
    thr_sel = sel["selected"]["thresholds_logit"]
    o.final.mkdir(exist_ok=True)
    (o.final / "STARTED").write_text(time.strftime("%FT%T") + "\n")
    torch.set_num_threads(a.threads)
    det = set_determinism(FIXED["seed"], "strict")
    sources = parse_sources(a.sources)
    df, X, zs, meta = load_data(sources)
    for k, v in zs.items():
        df[f"score_{k}"] = v
    y = torch.tensor(df.label.clip(lower=0).to_numpy())
    fitm = (df.pool & df.usable).to_numpy()
    tr = torch.from_numpy(np.flatnonzero(fitm))
    t0 = time.time()
    logits, model, info = fit_predict(cfg, X[cfg["input"]], y, tr, torch.arange(len(df)))
    torch.save({"config": cfg, "fixed": FIXED, "state_dict": model.state_dict(), "thresholds_logit": thr_sel,
                "train_rows": "pool & usable (split in train/val, non-held-out tasks, all predicates)", **info,
                "sources": meta["sources"]}, o.final / "v3_selected.pt")
    df["score_v3_selected"] = logits
    log(f"refit {cfg['id']} on {len(tr)} pool rows in {time.time() - t0:.1f}s")
    # v2 OPEN head for side-by-side (read-only, its own threshold)
    v2p = pd.read_parquet(V2_LOTO / "final_eval" / "predictions.parquet")[["sample_id", "score_v2_selected"]]
    v2thr = json.loads((V2_LOTO / "selection.json").read_text())["selected"]["threshold_logit"]
    df = df.merge(v2p, on="sample_id", how="left")
    res = {"milestone": "M1 (v3_joint selected)", "selected": sel["selected"], "selection_sha256": sha256_file(o.selection),
           "seen_before_M1": {"open": "test_heldout_task (task 11) seen twice before (v1, v2); test_episode seen (v1, v2)",
                              "inside": "test_heldout_task (task 85) and test_episode unseen until now",
                              "toggled_on": "test_heldout_task (task 89) and test_episode unseen until now"},
           "elapsed_bins": {}, "refit": info, "determinism": det, "runtime": runtime_info(),
           "sources": meta["sources"], "bootstrap_B": a.bootstrap, "same_model_args": list(SAME_MODEL_ARGS),
           "train_exclude_flags": EXCLUDE_FLAGS + IMAGE_EXCLUDE_FLAGS, "thresholds": {}, "predicates": {}}
    pred_cols = []
    for p in meta["predicates"]:
        pm = (df.predicate == p).to_numpy()
        pool = df[fitm & pm]
        th = {"v3_selected": thr_sel[p]}
        sc = {"v3_selected": df.score_v3_selected.to_numpy()}
        base = sel["baselines_loto"][p]
        for name in ("zeroshot_pair", "zeroshot_sigmoid"):
            if "undefined" in base[name]:
                continue
            thr, _ = best_threshold(pool.label.to_numpy(), pool[f"score_{name}"].to_numpy(float))
            assert abs(thr - base[name]["pooled_threshold"]) < 1e-9
            th[f"{name}_loto"] = thr; sc[f"{name}_loto"] = df[f"score_{name}"].to_numpy()
        tg = pool[pool.role == "target"]
        lookup, binfo = fit_binned(tg.t_norm.to_numpy(), tg.label.to_numpy())
        res["elapsed_bins"][p] = binfo
        sc["elapsed_time_norm_loto"] = lookup(df.t_norm.to_numpy())
        th["elapsed_time_norm_loto"] = base["elapsed_time_norm"]["pooled_threshold"]
        rates = pool.groupby("phase_name").label.mean()
        prior = float(pool.label.mean())
        sc["phase_lookup"] = df.phase_name.map(rates).fillna(prior).to_numpy()
        th["phase_lookup"] = base["phase_lookup"]["pooled_threshold"]
        sc["majority"] = np.full(len(df), prior); th["majority"] = 0.5 if prior >= 0.5 else 1.0 + 1e-9
        if p == "open":
            sc["v2_selected_open_only"] = df.score_v2_selected.to_numpy(); th["v2_selected_open_only"] = v2thr
        res["thresholds"][p] = th
        methods = list(sc)
        for m in methods:
            col = f"score_{p}_{m}"
            df[col] = np.where(pm, sc[m], np.nan); pred_cols.append(col)
        pr = {}
        for split in ("test_episode", "test_heldout_task"):
            g = df[pm & (df.split == split).to_numpy() & (df.label >= 0).to_numpy()].reset_index(drop=True)
            units = (g.source.astype(str) + ":" + g.task_id.astype(str) + ":" + g.episode_id.astype(str)).to_numpy()
            sr = {"n_episodes": int(len(np.unique(units))), "tasks": sorted(g.task_name.unique()), "slices": {}}
            masks = slice_masks(g, SAME_MODEL_ARGS, EXCLUDE_FLAGS)
            masks["train_filter"] = masks["train_filter"] & ~flag_mask(g["flags"], IMAGE_EXCLUDE_FLAGS)
            for sname, mask in masks.items():
                if not mask.any():
                    continue
                gs = g[mask]
                yy = gs.label.to_numpy()
                sl = {"n": int(len(gs)), "n_pos": int(yy.sum()), "n_neg": int(len(yy) - yy.sum()),
                      "n_episodes": int(len(np.unique(units[mask]))), "methods": {}}
                for m in methods:
                    s = gs[f"score_{p}_{m}"].to_numpy(dtype=float)
                    r = metrics_for(yy, s, th[m])
                    if sname in BOOTSTRAP_SLICES:
                        r["bootstrap"] = bootstrap(units[mask], yy, s, th[m], a.bootstrap, 0)
                    r["per_task"] = {k: metrics_for(t.label.to_numpy(), t[f"score_{p}_{m}"].to_numpy(float), th[m])
                                     for k, t in gs.groupby("task_name")}
                    sl["methods"][m] = r
                sr["slices"][sname] = sl
            pr[split] = sr
            log(f"evaluated {p} {split}")
        res["predicates"][p] = pr
    keep = ["sample_id", "source", "predicate", "split", "task_id", "episode_id", "label", "role", "flags"] + pred_cols
    df[keep].to_parquet(o.final / "predictions.parquet", index=False)
    write_json(o.final / "metrics.json", res)
    L = ["# v3_joint final evaluation (milestone M1)\n",
         f"Selected `{cfg['id']}` (macro LOTO bal. acc {sel['selected']['macro_bacc']:.3f}); per-predicate thresholds "
         f"(logit) {json.dumps({k: round(v, 4) for k, v in thr_sel.items()})} from pooled LOTO OOF.\n",
         "Seen before M1: " + "; ".join(f"{k}: {v}" for k, v in res["seen_before_M1"].items()) + "\n",
         f"Slices/metrics: model/evaluate.py (slice_masks, metrics_for, bootstrap B={a.bootstrap}, episode-level).\n"]
    for p, pr in res["predicates"].items():
        for split, sr in pr.items():
            L.append(f"\n## {p} / {split}\n\nepisodes={sr['n_episodes']}, tasks={', '.join(sr['tasks'])}\n")
            for sname, sl in sr["slices"].items():
                L.append(f"\n### {p} / {split} / {sname}: n={sl['n']} (pos {sl['n_pos']} / neg {sl['n_neg']}), "
                         f"episodes={sl['n_episodes']}\n")
                L.append("| method | bal. acc | 95% CI | AUROC | 95% CI | precision | recall | TN/FP/FN/TP |")
                L.append("|---|---:|---|---:|---|---:|---:|---|")
                for m, r in sl["methods"].items():
                    b = r.get("bootstrap", {})
                    ci = lambda k: ("[" + ", ".join(fmt(x) for x in b[k]) + "]") if k in b else "–"  # noqa: E731
                    c = r["confusion"]
                    L.append(f"| {m} | {fmt(r['balanced_accuracy'])} | {ci('balanced_accuracy_ci95')} | "
                             f"{fmt(r.get('auroc'))} | {ci('auroc_ci95')} | {fmt(r['precision'])} | "
                             f"{fmt(r['recall'])} | {c['tn']}/{c['fp']}/{c['fn']}/{c['tp']} |")
    (o.final / "metrics.md").write_text("\n".join(L) + "\n")
    log("wrote final_eval/metrics.json, metrics.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "select", "final", "verify-snapshot", "tracker"])
    ap.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES,
                    help="features.pt::samples.parquet or a key of SRC (open, inside_v1, inside_v2, toggled)")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--smoke", action="store_true", help="pipeline proof: 2 linear configs only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3, help="torch threads per worker (final: total)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--i-confirm-m1", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "select": cmd_select, "final": cmd_final, "verify-snapshot": cmd_verify_snapshot,
     "tracker": cmd_tracker}[a.cmd](a)
