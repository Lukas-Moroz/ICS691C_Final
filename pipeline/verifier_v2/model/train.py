"""Shared predicate-conditioned heads on frozen SigLIP features + zero-shot SigLIP baseline.

Input x = [i, t, i*t] with i, t the L2-normalised image / query-text embeddings (dim 3*D).
  linear : Linear(3D, 1)
  mlp    : Linear(3D, H) -> ReLU -> Dropout(p) -> Linear(H, 1)
Class-weighted BCE (pos_weight = n_neg / n_pos on labelled train rows), AdamW (foreach=False, fused=False),
fixed seed, early stopping on val balanced accuracy at logit 0 (first best epoch wins).
Zero-shot (no training): s_q = exp(logit_scale) * cos(i, t_q) + logit_bias for q in {"the X is open",
"the X is closed"}; p = softmax over the pair (bias cancels); also sigmoid(s_open). Threshold calibrated on val.
Rows with label -1 are never used for fitting, selection, or calibration; their scores are still written.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from common import (MODEL_DIR, balanced_accuracy, best_threshold, load_samples, runtime_info, set_determinism,
                    sha256_file, write_json)

DEFAULTS = {"seed": 0, "hidden": 256, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256,
            "epochs": 60, "patience": 10}
# Rows used for fitting, early stopping and zero-shot calibration: label != -1 and none of these QC flags.
DEFAULT_EXCLUDE_FLAGS = ["near_occluder"]


def has_any_flag(flags, names):
    names = set(names)
    return np.array([bool(names & set(f.split(","))) for f in flags], dtype=bool)


def build_inputs(feat):
    i = F.normalize(feat["img_emb"].float(), dim=-1)
    t = F.normalize(feat["txt_emb"].float(), dim=-1)[feat["query_index"]]
    return torch.cat([i, t, i * t], dim=1)


def make_head(kind, d, cfg):
    if kind == "linear":
        return nn.Linear(d, 1)
    return nn.Sequential(nn.Linear(d, cfg["hidden"]), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], 1))


def make_opt(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                             foreach=False, fused=False)


@torch.no_grad()
def predict(model, x, device, chunk=4096):
    model.eval()
    return torch.cat([model(x[j:j + chunk].to(device)).flatten().float().cpu() for j in range(0, len(x), chunk)])


def zero_shot(feat):
    i = F.normalize(feat["img_emb"].float(), dim=-1)
    t = F.normalize(feat["txt_emb"].float(), dim=-1)[feat["query_index"]]
    c = F.normalize(feat["counterpart_emb"].float(), dim=-1)[feat["query_index"]]
    s_pos = feat["logit_scale_exp"] * (i * t).sum(1) + feat["logit_bias"]
    s_neg = feat["logit_scale_exp"] * (i * c).sum(1) + feat["logit_bias"]
    pair = torch.softmax(torch.stack([s_pos, s_neg], 1), 1)[:, 0]  # NaN where no counterpart template
    return pair.numpy(), torch.sigmoid(s_pos).numpy()


def fit(kind, x, y, train_idx, val_idx, cfg, device, out_dir, provenance):
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    model = make_head(kind, x.shape[1], cfg).to(device)
    opt = make_opt(model, cfg)
    ytr = y[train_idx].float()
    n_pos = float(ytr.sum()); n_neg = float(len(ytr) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("train split needs both classes")
    pos_weight = torch.tensor(n_neg / n_pos, device=device)
    xd, yd = x.to(device), y.float().to(device)
    yval = y[val_idx].numpy().astype(bool)
    if yval.all() or (~yval).all():
        raise ValueError("val split needs both classes for early stopping")
    best, best_epoch, stale, curves = -1.0, 0, 0, []
    ckpt = out_dir / f"{kind}.pt"
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        perm = train_idx[torch.randperm(len(train_idx), generator=gen)]
        for b in perm.split(cfg["batch_size"]):
            bd = b.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xd[bd]).flatten(), yd[bd], pos_weight=pos_weight)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        logits_val = predict(model, x[val_idx], device)
        bacc = balanced_accuracy(yval, (logits_val >= 0).numpy())
        curves.append({"epoch": epoch, "train_loss": total / len(train_idx), "val_balanced_accuracy": bacc})
        print(f"  {kind} epoch {epoch:3d} loss {curves[-1]['train_loss']:.4f} val_bacc {bacc:.4f}", flush=True)
        if bacc > best:
            best, best_epoch, stale = bacc, epoch, 0
            torch.save({"kind": kind, "input_dim": int(x.shape[1]), "epoch": epoch, "val_balanced_accuracy": bacc,
                        "state_dict": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg,
                        "pos_weight": float(pos_weight), **provenance}, ckpt)
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    pd.DataFrame(curves).to_csv(out_dir / f"{kind}_curves.csv", index=False)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    logits = predict(model, x, device)
    return logits, {"best_epoch": best_epoch, "best_val_balanced_accuracy": best, "epochs_run": len(curves),
                    "pos_weight": float(pos_weight), "checkpoint": str(ckpt), "checkpoint_sha256": sha256_file(ckpt)}


def main(a):
    t0 = time.time()
    cfg = dict(DEFAULTS)
    if a.config:
        cfg.update(json.loads(Path(a.config).read_text()))
    for k in DEFAULTS:
        v = getattr(a, k, None)
        if v is not None:
            cfg[k] = v
    det = set_determinism(cfg["seed"], a.determinism)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    feat = torch.load(a.features, map_location="cpu", weights_only=False)
    feat_sha = sha256_file(a.features)
    df = load_samples(a.samples)
    if sha256_file(a.samples) != feat["data_sha256"]:
        raise ValueError("samples parquet differs from the one the features were extracted from")
    df = df.set_index("sample_id").loc[feat["sample_id"]].reset_index()
    assert np.array_equal(df.label.to_numpy(), feat["label"].numpy())
    y = torch.tensor(df.label.to_numpy())
    known = y >= 0
    exclude = cfg.get("train_exclude_flags", DEFAULT_EXCLUDE_FLAGS)
    excluded = has_any_flag(df["flags"], exclude)
    usable = known.numpy() & ~excluded
    split = df.split.to_numpy()
    train_idx = torch.from_numpy(np.flatnonzero(usable & (split == "train")))
    val_idx = torch.from_numpy(np.flatnonzero(usable & (split == "val")))
    print(f"training filter: label != -1 and no flag in {exclude}: excluded by flag {int((known.numpy() & excluded).sum())} "
          f"labelled rows (all splits)", flush=True)
    print(f"train labelled={len(train_idx)} (pos {int(y[train_idx].sum())})  val labelled={len(val_idx)} "
          f"(pos {int(y[val_idx].sum())})  unknown(-1) rows kept for diagnostics={int((~known).sum())}", flush=True)
    x = build_inputs(feat)
    provenance = {"feature_file": str(Path(a.features).resolve()), "feature_file_sha256": feat_sha,
                  "data_path": feat["data_path"], "data_sha256": feat["data_sha256"],
                  "encoder": {k: feat["encoder"].get(k) for k in ("model_id", "revision", "sha256", "tiny_random")}}
    summary = {"config": cfg, "determinism": det, "runtime": runtime_info(), "device": a.device, **provenance}
    preds = pd.DataFrame({"sample_id": df.sample_id, "split": df.split, "label": df.label})
    yk = y.clamp(min=0)
    for kind in ("linear", "mlp"):
        logits, info = fit(kind, x, yk, train_idx, val_idx, cfg, a.device, out, provenance)
        preds[f"score_{kind}"] = torch.sigmoid(logits).numpy()
        summary[kind] = info
        summary[kind]["threshold"] = 0.5
    pair, sig = zero_shot(feat)
    preds["score_zeroshot_pair"] = pair
    preds["score_zeroshot_sigmoid"] = sig
    vmask = pd.Series(usable & (split == "val"), index=preds.index)
    summary["train_filter"] = {"exclude_flags": exclude, "train_rows": len(train_idx), "val_rows": len(val_idx),
                               "labelled_rows_excluded_by_flag": int((known.numpy() & excluded).sum())}
    for name in ("zeroshot_pair", "zeroshot_sigmoid"):
        s = preds.loc[vmask, f"score_{name}"].to_numpy()
        ok = np.isfinite(s)
        if ok.sum() and len(np.unique(preds.loc[vmask, "label"].to_numpy()[ok])) == 2:
            thr, vb = best_threshold(preds.loc[vmask, "label"].to_numpy()[ok], s[ok])
        else:
            thr, vb = float("nan"), float("nan")
        summary[name] = {"threshold": thr, "threshold_source": "val (max balanced accuracy)",
                         "val_balanced_accuracy_at_threshold": vb,
                         "rows_without_counterpart": int((~np.isfinite(preds[f'score_{name}'])).sum())}
    preds.to_parquet(out / "predictions.parquet", index=False)
    summary["predictions_sha256"] = sha256_file(out / "predictions.parquet")
    summary["seconds"] = time.time() - t0
    write_json(out / "train_summary.json", summary)
    write_json(out / "thresholds.json", {m: summary[m]["threshold"] for m in
                                         ("linear", "mlp", "zeroshot_pair", "zeroshot_sigmoid")})
    print(json.dumps({m: {k: summary[m][k] for k in summary[m] if k != "checkpoint"} for m in
                      ("linear", "mlp", "zeroshot_pair", "zeroshot_sigmoid")}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--config", type=Path, help="JSON overriding DEFAULTS")
    ap.add_argument("--determinism", choices=["strict", "warn"], default="strict")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, type=type(v), default=None)
    main(ap.parse_args())
