"""Evaluate cached detections on the grounding dev sample against simulator-projected (oracle) boxes.

Reference boxes:
  open_hard  : the UNPADDED projected box raw_x0..raw_y1 (samples_extra), clipped to the frame  -> exact
  inside_v2  : no per-object raw boxes are stored; reference = deflate_crop(oracle crop) = the projected UNION box of
               item + container (exact up to rounding when no crop side touches the border, else approximate)
  toggled_v1 : no raw box stored; reference = deflate_crop(oracle crop)
The inversion is validated on open_hard, where both the crop and the raw box exist.

Usage: eval_dev.py DET_NAME [DET_NAME ...]   (reads dev_sample/det_<name>/<dataset>, writes dev_sample/eval/)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import gcommon
from gcommon import center_in, clip_box, deflate_crop, iou, model_common, query_nouns
from croprule import detector_crop
from detect_frames import load_cache

TAUS = [0.01, 0.05, 0.10, 0.20, 0.30]
PAIR_RULES = ["top1", "contain"]
DEV = gcommon.HERE / "dev_sample"
OUT = DEV / ("eval_partial_debug" if os.environ.get("EVAL_PARTIAL") == "1" else "eval")


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def coverage(ref, crop):
    ix = max(0.0, min(ref[2], crop[2]) - max(ref[0], crop[0]))
    iy = max(0.0, min(ref[3], crop[3]) - max(ref[1], crop[1]))
    return ix * iy / area(ref) if area(ref) > 0 else float("nan")


def load_rows(ds):
    d = gcommon.DATASETS[ds]
    df = model_common.load_samples(d / "samples.parquet")
    x = pd.read_parquet(d / "samples_extra.parquet")
    df = df.merge(x, on="sample_id", how="left", validate="one_to_one")
    if "role" not in df.columns:
        df["role"] = "target"
    ids = set(pd.read_parquet(DEV / f"rows_{ds}.parquet").sample_id)
    df = df[df.sample_id.isin(ids)].reset_index(drop=True)
    assert len(df) == len(ids)
    return df


PARTIAL = os.environ.get("EVAL_PARTIAL") == "1"   # debugging only: evaluate the frames processed so far


def det_lookup(cache_dir):
    if PARTIAL and not (Path(cache_dir) / "config.json").exists():
        return {"_processed": set()}, {}
    cfg, frames, dets = load_cache(cache_dir)
    if PARTIAL:
        cfg["_processed"] = set(zip(frames.loc[frames.processed, "video_path"], frames.loc[frames.processed, "decode_frame"]))
        if not len(dets):
            return cfg, {}
    else:
        assert frames.processed.all(), f"{cache_dir}: unprocessed chunks"
    lut = {}
    for (v, f, p), g in dets.sort_values("rank").groupby(["video_path", "decode_frame", "prompt"], sort=False):
        lut.setdefault((v, int(f)), {})[p] = list(g[["x0", "y0", "x1", "y1", "score"]].itertuples(index=False, name=None))
    return cfg, lut


def per_row(ds, df, lut, tau, pair_rule, processed=None):
    if processed is not None:
        df = df[[(v, int(f)) in processed for v, f in zip(df.video_path, df.decode_frame)]]
    recs = []
    for r in df.itertuples(index=False):
        nouns = query_nouns(r.predicate, r.query_text)
        dets = lut.get((r.video_path, int(r.decode_frame)), {})
        oracle_crop = (r.crop_x0, r.crop_y0, r.crop_x1, r.crop_y1)
        dc = detector_crop(nouns, dets, tau, pair_rule)
        if ds == "open_hard":
            ref, ref_exact = clip_box((r.raw_x0, r.raw_y0, r.raw_x1, r.raw_y1)), True
        else:
            ref, ref_exact = deflate_crop(oracle_crop)
        rec = dict(dataset=ds, sample_id=r.sample_id, frame_key=f"{r.video_path}#{r.decode_frame}",
                   category=r.object_category, role=r.role, split=r.split, label=int(r.label), flags=r.flags,
                   ref_exact=ref_exact, ref_x0=ref[0], ref_y0=ref[1], ref_x1=ref[2], ref_y1=ref[3],
                   no_detection="no_detection" in dc["flags"], det_flags="|".join(dc["flags"]),
                   crop_iou_oracle=iou(dc["crop"], oracle_crop), crop_cov_ref=coverage(ref, dc["crop"]),
                   oracle_crop_frac=area(oracle_crop) / (720 * 720),
                   dc_x0=dc["crop"][0], dc_y0=dc["crop"][1], dc_x1=dc["crop"][2], dc_y1=dc["crop"][3])
        if len(nouns) == 1:
            b = dc["boxes"][0]
            rec.update(score=dc["scores"][0], top1_iou=(iou(b, ref) if b else 0.0),
                       any_iou=max([iou(x, ref) for x in dets.get(nouns[0], [])] or [0.0]),
                       b_x0=b[0] if b else np.nan, b_y0=b[1] if b else np.nan,
                       b_x1=b[2] if b else np.nan, b_y1=b[3] if b else np.nan)
        else:
            bi, bc = dc["boxes"]
            found = [x for x in (bi, bc) if x]
            u = found[0] if found else None
            for x in found[1:]:
                u = gcommon.union_box(u, x)
            rec.update(score=min([s for s in dc["scores"] if s is not None] or [np.nan]),
                       item_found=bi is not None, cont_found=bc is not None,
                       item_score=dc["scores"][0], cont_score=dc["scores"][1],
                       item_center_in_ref=(center_in(bi, ref) if bi else False),
                       cont_iou_ref=(iou(bc, ref) if bc else 0.0),
                       top1_iou=(iou(u, ref) if u else 0.0))
        recs.append(rec)
    out = pd.DataFrame(recs)
    if ds == "open_hard":   # instance disambiguation among listed same-category instances in the same frame
        out["n_inst"] = out.groupby(["frame_key", "category"]).sample_id.transform("size")
        for c in ("top1_right_instance", "top1_other_instance", "top1_no_instance"):
            out[c] = False
        right, other, none_ = [], [], []
        for _, g in out.groupby(["frame_key", "category"]):
            refs = g[["ref_x0", "ref_y0", "ref_x1", "ref_y1"]].to_numpy()
            for i, (_, r) in enumerate(g.iterrows()):
                if np.isnan(r.b_x0):
                    right.append(False); other.append(False); none_.append(True); continue
                ious = [iou((r.b_x0, r.b_y0, r.b_x1, r.b_y1), tuple(x)) for x in refs]
                j = int(np.argmax(ious))
                right.append(ious[j] >= 0.1 and j == i)
                other.append(ious[j] >= 0.1 and j != i)
                none_.append(ious[j] < 0.1)
        idx = [i for _, g in out.groupby(["frame_key", "category"]) for i in g.index]
        out.loc[idx, "top1_right_instance"] = right
        out.loc[idx, "top1_other_instance"] = other
        out.loc[idx, "top1_no_instance"] = none_
    return out


def summarize(g):
    s = {"n": len(g), "frames": g.frame_key.nunique(),
         "detected": float((~g.no_detection).mean()),
         "recall_iou50": float((g.top1_iou >= 0.5).mean()), "recall_iou30": float((g.top1_iou >= 0.3).mean()),
         "mean_top1_iou": float(g.top1_iou.mean()),
         "crop_iou_oracle": float(g.crop_iou_oracle.mean()), "crop_cov_ref90": float((g.crop_cov_ref >= 0.9).mean())}
    if "any_iou" in g and g.any_iou.notna().any():
        s["any_top10_iou50"] = float((g.any_iou >= 0.5).mean())
    if "item_found" in g and g.item_found.notna().any():
        s.update(item_found=float(g.item_found.astype(bool).mean()), cont_found=float(g.cont_found.astype(bool).mean()),
                 both_found=float((g.item_found.astype(bool) & g.cont_found.astype(bool)).mean()),
                 item_center_in_union_ref=float(g.item_center_in_ref.astype(bool).mean()),
                 cont_iou_union_ref_mean=float(g.cont_iou_ref.mean()))
    if "n_inst" in g:
        m = g[g.n_inst >= 2]
        s.update(multi_inst_rows=len(m),
                 right_instance_multi=float(m.top1_right_instance.astype(bool).mean()) if len(m) else np.nan,
                 other_instance_multi=float(m.top1_other_instance.astype(bool).mean()) if len(m) else np.nan,
                 right_instance_single=float(g[g.n_inst == 1].top1_right_instance.astype(bool).mean()))
    return s


def bootstrap_frames(g, col_fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    keys = g.frame_key.unique()
    by = {k: x for k, x in g.groupby("frame_key")}
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        vals.append(col_fn(pd.concat([by[k] for k in pick])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or ["owlv2", "gdino"]
    rows = {ds: load_rows(ds) for ds in gcommon.DATASETS}
    # validation of deflate_crop on open_hard (exact raw boxes available)
    oh = rows["open_hard"]
    val = []
    for r in oh.itertuples(index=False):
        dbox, exact = deflate_crop((r.crop_x0, r.crop_y0, r.crop_x1, r.crop_y1))
        val.append((exact, iou(dbox, clip_box((r.raw_x0, r.raw_y0, r.raw_x1, r.raw_y1)))))
    val = pd.DataFrame(val, columns=["exact", "iou"])
    deflate_check = {str(k): {"n": len(g), "mean_iou": float(g.iou.mean()), "min_iou": float(g.iou.min()),
                              "frac_iou_ge_0.9": float((g.iou >= 0.9).mean())} for k, g in val.groupby("exact")}
    print("deflate_crop validation on open_hard dev rows:", json.dumps(deflate_check), flush=True)

    sel, results = [], {"deflate_validation_open_hard": deflate_check}
    best = None
    for name in names:
        luts = {ds: det_lookup(DEV / f"det_{name}" / ds) for ds in gcommon.DATASETS}
        for tau in TAUS:
            for pr in PAIR_RULES:
                per = {ds: per_row(ds, rows[ds], luts[ds][1], tau, pr, luts[ds][0].get("_processed"))
                       for ds in gcommon.DATASETS}
                per = {ds: p for ds, p in per.items() if len(p)}
                m = {ds: float(p.crop_iou_oracle.mean()) for ds, p in per.items()}
                nd = {ds: float(p.no_detection.mean()) for ds, p in per.items()}
                rec = dict(detector=name, tau=tau, pair_rule=pr, macro_crop_iou=float(np.mean(list(m.values()))),
                           **{f"crop_iou_{k}": v for k, v in m.items()}, **{f"no_det_{k}": v for k, v in nd.items()})
                sel.append(rec)
    sel = pd.DataFrame(sel)
    speed = {"gdino": 0, "owlv2": 1}   # tie-break: faster detector (CPU load check: gdino ~7-10 s, owlv2 ~13.5 s)
    sel["_spd"] = sel.detector.map(speed)
    sel["_pr"] = (sel.pair_rule != "top1").astype(int)
    top = sel.macro_crop_iou.max()
    cand = sel[sel.macro_crop_iou >= top - 0.005].sort_values(["_spd", "tau", "_pr"])
    best = cand.iloc[0]
    sel.drop(columns=["_spd", "_pr"]).to_csv(OUT / "selection.csv", index=False)
    results["selection_table"] = str(OUT / "selection.csv")
    results["selected"] = {"detector": best.detector, "tau": float(best.tau), "pair_rule": best.pair_rule,
                           "macro_crop_iou": float(best.macro_crop_iou)}
    print(sel.drop(columns=["_spd", "_pr"]).round(3).to_string(index=False), flush=True)
    print("SELECTED", results["selected"], flush=True)

    # detailed tables for each detector at the selected tau / pair rule (and selected detector at every tau)
    results["detail"] = {}
    for name in names:
        luts = {ds: det_lookup(DEV / f"det_{name}" / ds) for ds in gcommon.DATASETS}
        per = pd.concat([pd.DataFrame()] + [per_row(ds, rows[ds], luts[ds][1], float(best.tau), best.pair_rule,
                                 luts[ds][0].get("_processed"))
                         for ds in gcommon.DATASETS], ignore_index=True)
        per.to_parquet(OUT / f"per_row_{name}.parquet", index=False)
        det = {}
        for ds, g in per.groupby("dataset"):
            det[ds] = {"all": summarize(g)}
            det[ds]["all"]["ci95_recall_iou50"] = bootstrap_frames(g, lambda x: float((x.top1_iou >= 0.5).mean()))
            det[ds]["all"]["ci95_crop_iou_oracle"] = bootstrap_frames(g, lambda x: float(x.crop_iou_oracle.mean()))
            det[ds]["by_category"] = {c: summarize(x) for c, x in g.groupby("category")}
            det[ds]["by_role"] = {c: summarize(x) for c, x in g.groupby("role")}
            det[ds]["by_ref_exact"] = {str(c): summarize(x) for c, x in g.groupby("ref_exact")}
            det[ds]["by_label"] = {str(c): summarize(x) for c, x in g.groupby("label")}
        results["detail"][name] = det
    (OUT / "summary.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
