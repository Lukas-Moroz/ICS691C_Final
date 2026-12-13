"""DETECTOR variant of score_bok.py: no simulator poses in crops, visibility or frame choice.

Input: a detector table made by run_detector_bok.sh from a build_det_frames.py frame table (every 9th saved head frame,
first 10, last 30, final). Crops are OWLv2 detector crops; an atom is DETECTOR-VISIBLE on a frame when the detector
found every noun of its query (det_flags has no no_detection* / detector_missing). Simulator truth (label) and the
oracle flags are kept for EVALUATION only.

  select : per (episode, atom), windows chosen from detector visibility only
             w_first   = detector-visible frames among the first 10 saved frames
             w_last    = detector-visible frames among the last 10 saved frames           (pre-registered window)
             w_lastvis = the atom's last 10 detector-visible frames among the table frames (stride 9 + last 30)
             is_final  = final saved frame (kept for every atom; used only if detector-visible)
           writes a NEW table with only those rows; `flags` = detector flags (oracle flags -> `oracle_flags`), so
           rollout_eval/extract_features_jpeg.py (unchanged) embeds every kept row and never sees not_visible.
  score  : same rules and outputs as score_bok.py (rows/atoms/episodes parquet; q_amended_/q_endonly_<rule>) with
           visible := detector-visible, plus classifier-free controls on the same rows (columns suffixed __detvis,
           __detgeom): inside atoms satisfied iff detector-visible (detvis) or iff >= 50% of the detected item box lies
           inside the detected container box (detgeom); unary atoms keep the classifier call.
Known limit: identical instances (e.g. 2 apple halves, 3 cans) share one detector crop per frame, so their calls agree.

usage: python score_bok_det.py select --table <detector table> --out <new table dir> [--n 10]
       python score_bok_det.py score  --table <selected table> --features <dir> --classifier <dir> --out <new dir>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
RULES = ("prereg", "lastvis", "proposed")
NODET = r"no_detection|detector_missing"


def maj(b):
    return bool(len(b) and b.sum() * 2 > len(b))


def select(a):
    t = a.table
    df = pd.read_parquet(t / "samples.parquet")
    ex = pd.read_parquet(t / "samples_extra.parquet")
    de = pd.read_parquet(t / "detector_extra.parquet")
    assert df.sample_id.is_unique and set(df.sample_id) == set(de.sample_id) == set(ex.sample_id)
    df = df.merge(ex[["sample_id", "atom_key", "run", "episode"]], on="sample_id", validate="one_to_one")
    df = df.merge(de[["sample_id", "det_flags"]], on="sample_id", validate="one_to_one")
    df["det_flags"] = df.det_flags.fillna("").astype(str)
    df["detvis"] = ~df.det_flags.str.contains(NODET, regex=True)
    df = df.sort_values(["run", "episode", "atom_key", "frame_rank"]).reset_index(drop=True)
    n = a.n
    df["w_first"] = (df.frame_rank < n) & df.detvis
    df["w_last"] = (df.frame_rank >= df.n_frames_total - n) & df.detvis
    df["w_lastvis"] = False
    last = df[df.detvis].groupby(["run", "episode", "atom_key"], sort=False).tail(n).index
    df.loc[last, "w_lastvis"] = True
    keep = df.w_first | df.w_last | df.w_lastvis | df.is_final
    out = df[keep].copy()
    out["oracle_flags"] = out["flags"]
    out["flags"] = out["det_flags"]
    cols = [c for c in pd.read_parquet(t / "samples.parquet").columns] + ["oracle_flags", "detvis", "w_first", "w_last", "w_lastvis"]
    out_s = out[cols]
    a.out.mkdir(parents=True)
    out_s.to_parquet(a.out / "samples.parquet", index=False)
    ids = set(out_s.sample_id)
    ex[ex.sample_id.isin(ids)].to_parquet(a.out / "samples_extra.parquet", index=False)
    de[de.sample_id.isin(ids)].to_parquet(a.out / "detector_extra.parquet", index=False)
    (a.out / "episodes.parquet").write_bytes((t / "episodes.parquet").read_bytes())
    atoms = df.groupby(["run", "episode", "atom_key"]).agg(task=("task_name", "first"), predicate=("predicate", "first"),
                                                            n_rows=("detvis", "size"), n_detvis=("detvis", "sum"))
    man = {"source_table": str(t.resolve()), "n": n, "rows_in": len(df), "rows_out": len(out_s),
           "rows_out_detvis": int(out_s.detvis.sum()), "atoms": len(atoms),
           "atoms_never_detvis": int((atoms.n_detvis == 0).sum()),
           "detvis_rate_by_task": df.groupby("task_name").detvis.mean().round(3).to_dict(),
           "oracle_vis_rate_by_task": (~df["flags"].str.contains("not_visible")).groupby(df.task_name).mean().round(3).to_dict(),
           "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.out.glob("*.parquet"))}}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, indent=1))


def score(a):
    import torch
    sys.path.insert(0, str(V / "model"))
    from train import build_inputs, make_head, predict  # noqa: E402
    from score_bok import negated_atoms  # noqa: E402
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    df = pd.read_parquet(a.table / "samples.parquet")
    ex = pd.read_parquet(a.table / "samples_extra.parquet")
    de = pd.read_parquet(a.table / "detector_extra.parquet").set_index("sample_id")
    eps = pd.read_parquet(a.table / "episodes.parquet")
    feat = torch.load(a.features / "features.pt", map_location="cpu", weights_only=False)
    ck = torch.load(a.classifier / "classifier.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    assert cfg["input"] == "A"
    x = build_inputs(feat)
    model = make_head("linear" if cfg["head"] == "linear" else "mlp", x.shape[1],
                      {"hidden": cfg["hidden"], "dropout": cfg["dropout"]})
    model.load_state_dict(ck["state_dict"])
    lg = pd.Series(predict(model, x, "cpu").numpy().astype(float), index=list(feat["sample_id"]))
    thr = ck["thresholds_logit"]
    df = df.merge(ex[["sample_id", "atom_key", "run", "episode"]], on="sample_id", validate="one_to_one")
    df["visible"] = df.detvis.astype(bool)
    df["logit"] = df.sample_id.map(lg)
    assert df.loc[df.visible, "logit"].notna().all(), "detector-visible rows without features"
    df["call"] = df.logit >= df.predicate.map(thr)
    # detector-box geometry (inside atoms): share of the item box inside the container box
    ok = de.index.intersection(df.sample_id)
    b = de.loc[ok]
    if "cont_x0" in b:
        w = (np.minimum(b.obj_x1, b.cont_x1) - np.maximum(b.obj_x0, b.cont_x0)).clip(lower=0)
        h = (np.minimum(b.obj_y1, b.cont_y1) - np.maximum(b.obj_y0, b.cont_y0)).clip(lower=0)
        frac = (w * h) / ((b.obj_x1 - b.obj_x0) * (b.obj_y1 - b.obj_y0))
        df["detgeom"] = df.sample_id.map(frac >= 0.5).fillna(False).astype(bool)
    else:
        df["detgeom"] = False

    neg = {}
    for r in eps.itertuples():
        meta = json.loads((Path(r.shadow_dir) / "meta.json").read_text())
        neg[(r.run, r.episode)] = negated_atoms(meta["goal_conditions"])

    variants = {"": None, "__detvis": "detvis", "__detgeom": "detgeom"}
    atoms = []
    for (run, ep, key), g in df.groupby(["run", "episode", "atom_key"], sort=False):
        g = g.sort_values("frame_rank")
        polarity = 0 if key in neg[(run, ep)] else 1
        v = g.visible
        fin = g[g.is_final]
        assert len(fin) == 1, (run, ep, key)
        rec = dict(run=run, episode=ep, task=g.task_name.iloc[0], atom=key, predicate=g.predicate.iloc[0],
                   polarity=polarity, truth_end_raw=int(fin.label.iloc[0]),
                   n_detvis_first=int(g.w_first.sum()), n_detvis_last=int(g.w_last.sum()),
                   n_detvis_lastvis=int(g.w_lastvis.sum()), final_detvis=bool(fin.visible.iloc[0]),
                   oracle_vis_final=not ("not_visible" in str(fin.oracle_flags.iloc[0])))
        rec["truth_end"] = int(rec["truth_end_raw"] == polarity)
        for suf, ctrl in variants.items():
            if ctrl is None or rec["predicate"] != "inside":
                sat = (g.call == bool(polarity)) & v
            else:
                sat = g[ctrl].astype(bool) & v
            rec[f"start{suf}"] = maj(sat[g.w_first])
            rec[f"end_prereg{suf}"] = maj(sat[g.w_last])
            rec[f"end_lastvis{suf}"] = maj(sat[g.w_lastvis])
            rec[f"end_proposed{suf}"] = rec[f"end_lastvis{suf}"] or bool(fin.visible.iloc[0] and sat[g.is_final].iloc[0])
        atoms.append(rec)
    at = pd.DataFrame(atoms)

    eprec = []
    for (run, ep), g in at.groupby(["run", "episode"], sort=False):
        jf = V / "rollout" / "runs" / run / "json" / f"{ep}.json"
        j = json.loads(jf.read_text()) if jf.exists() else {}
        q = j.get("q_score", {})
        if isinstance(q, str):
            import ast
            q = ast.literal_eval(q)
        e = dict(run=run, episode=ep, task=g.task.iloc[0], n_atoms=len(g), q_true=q.get("final", np.nan),
                 success=j.get("success"))
        for suf in variants:
            for rule in RULES:
                end = g[f"end_{rule}{suf}"].to_numpy()
                st = g[f"start{suf}"].to_numpy()
                e[f"q_endonly_{rule}{suf}"] = float(end.mean())
                e[f"q_amended_{rule}{suf}"] = 1.0 if end.all() else float((~st & end).mean())
        eprec.append(e)
    ep_df = pd.DataFrame(eprec)

    a.out.mkdir(parents=True)
    df.to_parquet(a.out / "rows.parquet", index=False)
    at.to_parquet(a.out / "atoms.parquet", index=False)
    ep_df.to_parquet(a.out / "episodes.parquet", index=False)
    (a.out / "manifest.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items() if k != "func"} | {
        "thresholds_logit": thr, "config_id": cfg["id"], "rows": len(df), "atoms": len(at), "episodes": len(ep_df)},
        indent=1) + "\n")
    pd.set_option("display.width", 220)
    for rule in RULES:
        c = at[f"end_{rule}"].astype(int) == at.truth_end
        print(rule, "end-call accuracy by task:", at.assign(ok=c).groupby("task").ok.mean().round(3).to_dict())
    print("atoms detector-visible at the end (lastvis window non-empty):",
          at.assign(x=at.n_detvis_lastvis > 0).groupby("task").x.mean().round(3).to_dict())
    print(ep_df.groupby("task")[["q_true"] + [f"q_amended_{r}" for r in RULES]].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s1 = sp.add_parser("select"); s1.add_argument("--table", type=Path, required=True)
    s1.add_argument("--out", type=Path, required=True); s1.add_argument("--n", type=int, default=10)
    s2 = sp.add_parser("score")
    for k in ("table", "features", "classifier", "out"):
        s2.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "select":
        if a.out.exists():
            raise SystemExit(f"refusing to overwrite {a.out}")
        select(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
