"""Apply a best-of-K classifier to a rollout table and compute each attempt's estimated q under every frame rule.

Inputs: --table (build_bok_tables.py output), --features (dir with features.pt from extract_features_jpeg.py on that
table), --classifier (bestofk/classifier_plus_<enc>/ : classifier.pt with thresholds_logit), --out (new dir).
Per row: logit, call = logit >= threshold[predicate] (visible rows only; others have no call).
Per (episode, atom), with goal polarity from meta.json goal_conditions ("not open(fridge)" is satisfied when the
classifier calls the fridge NOT open):
  start   = satisfied by majority over the visible frames among the first 10 (no visible frame: not satisfied)
  end_prereg  = majority over the visible frames among the last 10 (none visible: not satisfied)      [pre-registered]
  end_lastvis = majority over the atom's last 10 visible frames in the episode (never visible: not satisfied)
  end_proposed = end_lastvis OR (final frame visible AND satisfied on it)                              [proposed]
Majority = strictly more than half; ties count as not satisfied.
Estimated q of an attempt, for each end rule E:
  q_amended_E = (# atoms with start False and E True) / (# atoms), or 1.0 if E is True for every atom
  q_endonly_E = fraction of atoms with E True                     (the pre-registered formula, with rule E)
True q = evaluator q_score.final from rollout/runs/<run>/json/<episode>.json; truth at end = simulator truth on the
final saved frame (label of the is_final row; recorded for every row, visible or not).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
sys.path.insert(0, str(V / "model"))
from train import build_inputs, make_head, predict  # noqa: E402

RULES = ("prereg", "lastvis", "proposed")


def negated_atoms(goal):
    """keys like 'open(electric_refrigerator.n.01_1)' that appear under a 'not' in meta goal_conditions."""
    out = set()

    def walk(x, neg=False):
        if isinstance(x, list):
            if x and x[0] == "not":
                for y in x[1:]:
                    walk(y, not neg)
            elif x and isinstance(x[0], str) and all(isinstance(v, str) for v in x):
                if neg:
                    out.add(f"{x[0]}({','.join(x[1:])})")
            else:
                for y in x:
                    walk(y, neg)
    for k, v in goal.items():
        if k.startswith("option"):
            walk(v)
    return out


def maj(b):
    return bool(len(b) and b.sum() * 2 > len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--classifier", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    df = pd.read_parquet(a.table / "samples.parquet")
    ex = pd.read_parquet(a.table / "samples_extra.parquet")
    eps = pd.read_parquet(a.table / "episodes.parquet")
    feat = torch.load(a.features / "features.pt", map_location="cpu", weights_only=False)
    ck = torch.load(a.classifier / "classifier.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    assert cfg["input"] == "A"
    # encoder of the rollout features must be the encoder of the classifier's training features
    src_feat = torch.load(ck["sources"][0].split("::")[0], map_location="cpu", weights_only=False)["encoder"] \
        if isinstance(ck["sources"][0], str) else None
    if src_feat is not None:
        keys = ("model_id", "revision")
        assert {k: feat["encoder"].get(k) for k in keys} == {k: src_feat.get(k) for k in keys}, "encoder mismatch"
    x = build_inputs(feat)
    model = make_head("linear" if cfg["head"] == "linear" else "mlp", x.shape[1],
                      {"hidden": cfg["hidden"], "dropout": cfg["dropout"]})
    model.load_state_dict(ck["state_dict"])
    lg = pd.Series(predict(model, x, "cpu").numpy().astype(float), index=list(feat["sample_id"]))
    thr = ck["thresholds_logit"]
    df = df.merge(ex[["sample_id", "atom_key", "run", "episode"]], on="sample_id", validate="one_to_one")
    df["visible"] = ~df["flags"].str.contains("not_visible")
    df["logit"] = df.sample_id.map(lg)
    assert df.loc[df.visible, "logit"].notna().all(), "visible rows without features"
    df["call"] = df.logit >= df.predicate.map(thr)

    neg = {}
    for r in eps.itertuples():
        meta = json.loads((Path(r.shadow_dir) / "meta.json").read_text())
        neg[(r.run, r.episode)] = negated_atoms(meta["goal_conditions"])

    atoms = []
    for (run, ep, key), g in df.groupby(["run", "episode", "atom_key"], sort=False):
        g = g.sort_values("frame_rank")
        polarity = 0 if key in neg[(run, ep)] else 1
        sat = (g.call == bool(polarity)) & g.visible     # satisfied call on a visible frame
        v = g.visible
        fin = g[g.is_final]
        rec = dict(run=run, episode=ep, task=g.task_name.iloc[0], atom=key, predicate=g.predicate.iloc[0],
                   polarity=polarity, truth_end_raw=int(fin.label.iloc[0]),
                   n_vis_first=int((v & g.window_first).sum()), n_vis_last=int((v & g.window_last).sum()),
                   n_vis_lastvis=int((v & g.window_lastvis).sum()), final_visible=bool(fin.visible.iloc[0]))
        rec["truth_end"] = int(rec["truth_end_raw"] == polarity)        # goal atom satisfied at the end (simulator)
        rec["start"] = maj(sat[g.window_first & v])
        rec["end_prereg"] = maj(sat[g.window_last & v])
        rec["end_lastvis"] = maj(sat[g.window_lastvis & v])
        rec["end_proposed"] = rec["end_lastvis"] or bool(fin.visible.iloc[0] and sat[g.is_final].iloc[0])
        atoms.append(rec)
    at = pd.DataFrame(atoms)

    eprec = []
    for (run, ep), g in at.groupby(["run", "episode"], sort=False):
        jf = V / "rollout" / "runs" / run / "json" / f"{ep}.json"
        j = json.loads(jf.read_text()) if jf.exists() else {}
        e = dict(run=run, episode=ep, task=g.task.iloc[0], n_atoms=len(g),
                 q_true=j.get("q_score", {}).get("final", np.nan), success=j.get("success"))
        for rule in RULES:
            end = g[f"end_{rule}"].to_numpy()
            st = g["start"].to_numpy()
            e[f"q_endonly_{rule}"] = float(end.mean())
            e[f"q_amended_{rule}"] = 1.0 if end.all() else float((~st & end).mean())
        eprec.append(e)
    ep_df = pd.DataFrame(eprec)

    a.out.mkdir(parents=True)
    df.to_parquet(a.out / "rows.parquet", index=False)
    at.to_parquet(a.out / "atoms.parquet", index=False)
    ep_df.to_parquet(a.out / "episodes.parquet", index=False)
    (a.out / "manifest.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()} | {
        "thresholds_logit": thr, "config_id": cfg["id"], "rows": len(df), "atoms": len(at), "episodes": len(ep_df)},
        indent=1) + "\n")
    # per-atom accuracy of each end rule vs simulator truth at the end
    pd.set_option("display.width", 220)
    for rule in RULES:
        c = at[f"end_{rule}"].astype(int) == at.truth_end
        print(rule, "end-call accuracy by task:", at.assign(ok=c).groupby("task").ok.mean().round(3).to_dict())
    print(ep_df.groupby("task")[["q_true"] + [f"q_amended_{r}" for r in RULES]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
