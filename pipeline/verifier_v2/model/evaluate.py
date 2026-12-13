"""Evaluate learned heads, zero-shot SigLIP, and non-visual baselines on val / test_episode / test_heldout_task.

Only rows with label in {0,1} are scored. Thresholds: heads 0.5 (class-weighted BCE); zero-shot calibrated on val
(train.py); baselines fit on train.

Slices (each reported for every method, per split):
  all_labeled         label != -1
  train_filter        label != -1 and no training-excluded flag (default near_occluder; same filter as train.py)
  clean               flags == ""
  target              role == "target" (sidecar samples_extra.parquet). MAIN NUMBER: every distractor is closed,
                      so "object being manipulated => open" is a shortcut that all_labeled would reward.
  same_model_heldout  test_heldout_task rows whose args are in --same-model-args (one target + same-model closed
                      distractors): cleanest perception test.
  crop_clipped        rows whose flags include crop_clipped
Each slice also has per_task and per_object_category breakdowns.

Non-visual baselines use ONLY t_seconds / phase_name (never model inputs), are fit on labelled train TARGET rows
(training filter applied) and applied to EVERY row. They cannot distinguish objects within a frame: all objects
in one frame get the same score, so on distractor rows they inherit the target's timing.
  majority          : constant train-target positive rate (predicts the majority class).
  elapsed_time      : P(label=1 | t_seconds bin), 20 train-quantile bins; threshold maximising train bal. acc.
  elapsed_time_norm : same on t_seconds / max t_seconds of the episode in the table (uses the evaluated
                      episode's own length -> mildly privileged).
  phase_lookup      : P(label=1 | phase_name) on train; phases unseen in train fall back to the train prior
                      (coverage reported: it cannot transfer to tasks whose phase names differ).
Episode-level bootstrap: resample (task_id, episode_id) units with replacement, B resamples, 95% percentile CI.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import auroc, best_threshold, binary_metrics, load_samples, read_json, sha256_file, write_json
from train import DEFAULT_EXCLUDE_FLAGS, has_any_flag

EVAL_SPLITS = ("val", "test_episode", "test_heldout_task")
LEARNED = ("mlp", "linear", "zeroshot_pair", "zeroshot_sigmoid")
BASELINES = ("majority", "elapsed_time", "elapsed_time_norm", "phase_lookup")
SAME_MODEL_ARGS = ("top_cabinet_lkxmne_0", "top_cabinet_lkxmne_1", "top_cabinet_lkxmne_2")
BOOTSTRAP_SLICES = ("all_labeled", "target", "same_model_heldout", "clean")


def fit_binned(train_vals, train_y, n_bins=20):
    edges = np.unique(np.quantile(train_vals, np.linspace(0, 1, n_bins + 1)))
    prior = float(train_y.mean())
    nb = max(1, len(edges) - 1)
    to_bin = lambda v: np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nb - 1)  # noqa: E731
    rates = pd.Series(train_y).groupby(to_bin(train_vals)).mean()

    def lookup(v):
        return rates.reindex(to_bin(v)).fillna(prior).to_numpy()

    return lookup, {"bin_edges": edges.tolist()}


def baselines(df, fit_mask):
    tr = df[fit_mask]
    ytr = tr.label.to_numpy()
    prior = float(ytr.mean())
    scores, info = pd.DataFrame(index=df.index), {}
    scores["majority"] = prior
    # score >= thr holds iff prior >= 0.5, i.e. it predicts the train majority class
    info["majority"] = {"train_positive_rate": prior, "predicts": int(prior >= 0.5),
                        "threshold": 0.5 if prior >= 0.5 else 1.0 + 1e-9}
    ep_max = df.groupby(["task_id", "episode_id"]).t_seconds.transform("max").replace(0, np.nan)
    norm = (df.t_seconds / ep_max).fillna(0.0).to_numpy()
    for name, col in (("elapsed_time", df.t_seconds.to_numpy()), ("elapsed_time_norm", norm)):
        lookup, meta = fit_binned(col[fit_mask], ytr)
        scores[name] = lookup(col)
        thr, tb = best_threshold(ytr, scores.loc[fit_mask, name].to_numpy())
        info[name] = {**meta, "threshold": thr, "train_balanced_accuracy": tb}
    rates = tr.groupby("phase_name").label.mean()
    scores["phase_lookup"] = df.phase_name.map(rates).fillna(prior).to_numpy()
    thr, tb = best_threshold(ytr, scores.loc[fit_mask, "phase_lookup"].to_numpy())
    info["phase_lookup"] = {"threshold": thr, "train_balanced_accuracy": tb, "train_phases": rates.to_dict(),
                            "unseen_phase_fallback": prior}
    info["fit_rows"] = {"n": int(len(tr)), "n_pos": int(ytr.sum()),
                        "definition": "split==train & label!=-1 & role==target & training filter"}
    return scores, info


def metrics_for(y, s, thr):
    ok = np.isfinite(s)
    m = binary_metrics(y[ok], s[ok] >= thr, s[ok])
    m["n_without_score"] = int((~ok).sum())
    m["threshold"] = thr
    return m


def bootstrap(units, y, s, thr, B, seed):
    """Episode-level bootstrap of balanced accuracy and AUROC."""
    ok = np.isfinite(s)
    units, y, s = units[ok], y[ok], s[ok]
    uniq = np.unique(units)
    if len(uniq) < 2:
        return {"n_episodes": int(len(uniq)), "note": "fewer than 2 episodes: CI undefined"}
    groups = [np.flatnonzero(units == u) for u in uniq]
    rng = np.random.default_rng(seed)
    bacc, auc = [], []
    for _ in range(B):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        bacc.append(binary_metrics(y[idx], s[idx] >= thr)["balanced_accuracy"])
        auc.append(auroc(y[idx], s[idx]))

    def q(v):
        v = np.asarray(v, float)
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if np.isfinite(v).any() else [None, None]

    return {"n_episodes": int(len(uniq)), "B": B, "balanced_accuracy_ci95": q(bacc), "auroc_ci95": q(auc),
            "undefined_resamples": int(np.isnan(np.asarray(bacc, float)).sum())}


def slice_masks(g, same_model_args, exclude_flags):
    fl = g["flags"]
    return {
        "all_labeled": np.ones(len(g), bool),
        "train_filter": ~has_any_flag(fl, exclude_flags),
        "clean": (fl == "").to_numpy(),
        "target": (g.role == "target").to_numpy(),
        "same_model_heldout": ((g.split == "test_heldout_task") & g.args.isin(same_model_args)).to_numpy(),
        "crop_clipped": has_any_flag(fl, ["crop_clipped"]),
        # hard near-threshold examples (flag added by train_sets/make_open_hard.py; empty slice otherwise)
        "hard_near_threshold": has_any_flag(fl, ["relabeled_hard"]),
    }


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    df = load_samples(a.samples)
    extra_path = a.extra or Path(a.samples).with_name("samples_extra.parquet")
    role_note = None
    if Path(extra_path).exists():
        ex = pd.read_parquet(extra_path, columns=["sample_id", "role"])
        df = df.merge(ex, on="sample_id", how="left", validate="one_to_one")
        if df.role.isna().any():
            raise ValueError(f"{extra_path}: role missing for {int(df.role.isna().sum())} samples")
    else:
        df["role"] = "target"
        role_note = f"no sidecar at {extra_path}: every row treated as role=target"
    preds = pd.read_parquet(Path(a.run) / "predictions.parquet")
    thresholds = read_json(Path(a.run) / "thresholds.json")
    tsum = read_json(Path(a.run) / "train_summary.json")
    exclude = tsum.get("train_filter", {}).get("exclude_flags", DEFAULT_EXCLUDE_FLAGS)
    df = df.merge(preds.drop(columns=["split", "label"]), on="sample_id", how="inner", validate="one_to_one")
    assert len(df) == len(preds), "predictions do not match samples"
    df = df.reset_index(drop=True)
    fit_mask = ((df.split == "train") & (df.label >= 0) & (df.role == "target")
                & ~has_any_flag(df["flags"], exclude)).to_numpy()
    bscores, binfo = baselines(df, fit_mask)
    for b in BASELINES:
        df[f"score_{b}"] = bscores[b].to_numpy()
        thresholds[b] = binfo[b]["threshold"]
    methods = [m for m in LEARNED + BASELINES if f"score_{m}" in df]
    train_phases = set(binfo["phase_lookup"]["train_phases"])
    res = {"samples": str(Path(a.samples).resolve()), "samples_sha256": sha256_file(a.samples),
           "extra": str(extra_path) if role_note is None else None, "role_note": role_note,
           "run": str(Path(a.run).resolve()), "predictions_sha256": sha256_file(Path(a.run) / "predictions.parquet"),
           "thresholds": thresholds, "baseline_fit": binfo, "bootstrap_B": a.bootstrap,
           "train_exclude_flags": exclude, "same_model_args": list(a.same_model_args), "splits": {}}
    for split in EVAL_SPLITS:
        g = df[(df.split == split) & (df.label >= 0)].reset_index(drop=True)
        if g.empty:
            res["splits"][split] = {"note": "no labelled rows in this split"}
            continue
        sr = {"n_episodes": int(g.groupby(["task_id", "episode_id"]).ngroups), "tasks": sorted(g.task_name.unique()),
              "phase_coverage_in_train": float(g.phase_name.isin(train_phases).mean()),
              "unknown_label_rows_excluded": int(((df.split == split) & (df.label < 0)).sum()), "slices": {}}
        units = (g.task_id.astype(str) + ":" + g.episode_id.astype(str)).to_numpy()
        for sname, mask in slice_masks(g, a.same_model_args, exclude).items():
            if not mask.any():
                continue
            gs = g[mask]
            y = gs.label.to_numpy()
            sl = {"n": int(len(gs)), "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()),
                  "n_episodes": int(len(np.unique(units[mask]))), "methods": {}}
            for m in methods:
                s = gs[f"score_{m}"].to_numpy(dtype=float)
                r = metrics_for(y, s, thresholds[m])
                if sname in BOOTSTRAP_SLICES:
                    r["bootstrap"] = bootstrap(units[mask], y, s, thresholds[m], a.bootstrap, a.seed)
                r["per_task"] = {k: metrics_for(t.label.to_numpy(), t[f"score_{m}"].to_numpy(float), thresholds[m])
                                 for k, t in gs.groupby("task_name")}
                r["per_object_category"] = {k: metrics_for(t.label.to_numpy(), t[f"score_{m}"].to_numpy(float),
                                                           thresholds[m]) for k, t in gs.groupby("object_category")}
                sl["methods"][m] = r
            sr["slices"][sname] = sl
        res["splits"][split] = sr
        print(f"evaluated {split}: slices {list(sr['slices'])}", flush=True)
    write_json(out / "metrics.json", res)
    (out / "metrics.md").write_text(markdown(res, methods))
    print((out / "metrics.md").read_text())


def fmt(v):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"


def breakdown(lines, sl, methods, key, title):
    keys = sorted(sl["methods"][methods[0]][key])
    lines.append(f"\n{title} (balanced accuracy / AUROC):\n")
    lines.append("| method | " + " | ".join(keys) + " |")
    lines.append("|---|" + "---|" * len(keys))
    for m in methods:
        pt = sl["methods"][m][key]
        lines.append(f"| {m} | " + " | ".join(f"{fmt(pt[k]['balanced_accuracy'])} / {fmt(pt[k].get('auroc'))}"
                                             for k in keys) + " |")


def markdown(res, methods):
    lines = ["# verifier_v2 evaluation\n",
             f"samples: `{res['samples']}` (sha256 `{res['samples_sha256'][:12]}`)  ", f"run: `{res['run']}`\n",
             "Thresholds: heads 0.5 (class-weighted BCE); zero-shot calibrated on val; baselines fit on train target "
             "rows and applied to all rows (they cannot tell objects in one frame apart). Baselines use only "
             "t_seconds / phase_name. CI = episode-level bootstrap 95% percentile. **Main number: slice `target`** "
             "(all distractors are closed); cleanest perception test: `same_model_heldout`.\n"]
    if res.get("role_note"):
        lines.append(f"Note: {res['role_note']}\n")
    for split, sr in res["splits"].items():
        lines.append(f"\n## {split}\n")
        if "slices" not in sr:
            lines.append(sr["note"] + "\n")
            continue
        lines.append(f"episodes={sr['n_episodes']}, tasks={', '.join(sr['tasks'])}; label -1 excluded: "
                     f"{sr['unknown_label_rows_excluded']}; phase names seen in train: {sr['phase_coverage_in_train']:.1%}\n")
        for sname, sl in sr["slices"].items():
            lines.append(f"\n### {split} / {sname}: n={sl['n']} (pos {sl['n_pos']} / neg {sl['n_neg']}), "
                         f"episodes={sl['n_episodes']}\n")
            lines.append("| method | bal. acc | 95% CI | AUROC | 95% CI | precision | recall | F1 | TN/FP/FN/TP |")
            lines.append("|---|---:|---|---:|---|---:|---:|---:|---|")
            for m in methods:
                r = sl["methods"][m]
                b = r.get("bootstrap", {})
                ci = lambda k: ("[" + ", ".join(fmt(x) for x in b[k]) + "]") if k in b else "–"  # noqa: E731
                c = r["confusion"]
                lines.append(f"| {m} | {fmt(r['balanced_accuracy'])} | {ci('balanced_accuracy_ci95')} | "
                             f"{fmt(r.get('auroc'))} | {ci('auroc_ci95')} | {fmt(r['precision'])} | "
                             f"{fmt(r['recall'])} | {fmt(r['f1'])} | {c['tn']}/{c['fp']}/{c['fn']}/{c['tp']} |")
            if sname in ("all_labeled", "target"):
                breakdown(lines, sl, methods, "per_task", "Per task")
                breakdown(lines, sl, methods, "per_object_category", "Per object category")
    lines.append("\nNotes: balanced accuracy is undefined (–) on single-class slices (e.g. distractor-only). "
                 "phase_lookup falls back to the train prior for phase names never seen in train, so on "
                 "test_heldout_task it degrades toward majority where the held-out task's phase names differ. "
                 "elapsed_time_norm divides by the evaluated episode's own maximum t_seconds.\n")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--extra", type=Path, help="sidecar with sample_id, role (default: samples_extra.parquet next to samples)")
    ap.add_argument("--run", type=Path, required=True, help="train.py output dir (predictions + thresholds)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--same-model-args", nargs="+", default=list(SAME_MODEL_ARGS))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
