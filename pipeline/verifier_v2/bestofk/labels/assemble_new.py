"""Assemble the new INSIDE label tables (bestofk/labels/built/task*) into one model-input table.

Same row checks as jobs/phase2_merge.py, applied per task table:
  * reserved tasks and split == test_heldout_task removed
  * label must equal the sidecar truth column (label_geometry)
  * frames before 2 dropped; every kept row has raw_row == frame_in_episode - 2
  * one split per (task, episode), and episode splits agree with every existing dataset directory
Only tasks whose per-subject end-of-demo check passed (built/task<t>/end_check2.json rate == 1.0) are used.

Subsample (decided 2026-12-07 before any feature extraction or fit on these rows): keep a row iff
sha256(sample_id) mod STRIDE == 0 (STRIDE = 4). Deterministic and independent of label. Neighbouring frames of one
demo are near-duplicates; all tasks, demos and pairs stay represented. Reason: so400m extraction costs ~28 GPU-h per
million rows (all_tasks_checkpoint_20261203/README.md), so the full 0.93 M rows would need ~26 GPU-h.

usage: python assemble_new.py <out_dir> [--stride 4] [--sheet]
Writes <out>/samples.parquet, samples_extra.parquet, coverage.parquet, components.json, READY; --sheet adds
<out>/crop_sheet.png (random positive/negative crops per task, for a visual check).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
B = V / "bestofk/labels/built"
RESERVED = {11, 23, 52, 76, 79, 82, 83, 84, 85, 86, 87, 88, 89, 96}
KNOWN = ("train_sets/open_v2", "train_sets/inside_v2", "train_sets/toggled_v1", "data_relational/ontop_v2",
         "data_state", "data", "data_relational", "all_tasks_checkpoint_20261203/pool")


def keep(ids, stride):
    return np.array([int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big") % stride == 0 for s in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    assert not (a.out / "READY").exists(), "rebuild in a fresh directory"
    frames, sides, comps, skipped = [], [], [], {}
    for d in sorted(B.glob("task*"), key=lambda p: int(p.name[4:]) if p.name[4:].isdigit() else 10**9):
        if not d.is_dir() or not d.name[4:].isdigit() or not (d / "samples.parquet").exists():
            continue
        t = int(d.name[4:])
        ec = d / "end_check2.json"
        if not ec.exists() or json.loads(ec.read_text())["rate"] != 1.0:
            skipped[t] = "end_check2 missing or < 1.0"
            continue
        s = pd.read_parquet(d / "samples.parquet", filters=[("task_id", "not in", sorted(RESERVED)),
                                                            ("split", "!=", "test_heldout_task")])
        x = pd.read_parquet(d / "samples_extra.parquet")
        x = s[["sample_id"]].merge(x, how="left", on="sample_id", validate="one_to_one")
        assert len(s) and x.role.notna().all(), t
        # Truth-label rule of train_sets/make_truth_sets.py (user decision 2026-12-01), applied exactly as for
        # inside_v2 -> inside_v2_truth: -1 rows get the simulator value (label_geometry); flags stay, plus
        # `relabeled_truth` ('|'-joined). Visibility is a training FILTER (loto_v3 IMAGE_EXCLUDE_FLAGS), not a label.
        unk = s.label.eq(-1).to_numpy()
        raw = x.label_geometry
        lab = ~unk & raw.isin([0, 1]).to_numpy()
        agree = float((raw[lab].to_numpy() == s.label[lab].to_numpy()).mean())
        assert agree > 0.999, (t, agree)
        ok = unk & raw.isin([0, 1]).to_numpy()
        s.loc[ok, "label"] = raw[ok].astype(int).to_numpy()
        s.loc[ok, "flags"] = s.loc[ok, "flags"].map(lambda f: "relabeled_truth" if not f else f"{f}|relabeled_truth")
        assert s.label.eq(x.label_geometry.fillna(-1)).all(), t
        al = x.frame_in_episode.ge(2).to_numpy()
        s, x = s.loc[al].reset_index(drop=True), x.loc[al].reset_index(drop=True)
        assert x.raw_row.eq(x.frame_in_episode - 2).all(), t
        k = keep(s.sample_id, a.stride)
        n_all = len(s)
        s, x = s.loc[k].reset_index(drop=True), x.loc[k].reset_index(drop=True)
        frames.append(s)
        sides.append(x.rename(columns={"label_geometry": "label_raw"}))
        comps.append({"task": t, "dir": str(d), "rows_aligned": n_all, "rows_kept": len(s),
                      "relabeled_truth": int(ok.sum()), "label_agreement_on_labelled": agree,
                      "positives_kept": int((s.label == 1).sum()),
                      "samples_sha256": hashlib.file_digest((d / "samples.parquet").open("rb"), "sha256").hexdigest(),
                      "end_check2": json.loads(ec.read_text())["rate"],
                      "asset_fallback_models": len(json.loads((d / "asset_fallback.json").read_text()))
                      if (d / "asset_fallback.json").exists() else None})
        print(t, n_all, "->", len(s), "pos", comps[-1]["positives_kept"], flush=True)
    samples = pd.concat(frames, ignore_index=True)
    sidecar = pd.concat(sides, ignore_index=True)
    assert samples.sample_id.is_unique and samples.sample_id.equals(sidecar.sample_id)
    # Episode splits are immutable across predicates (phase2_merge rule). The builder takes splits from data/ or the
    # published defaults; the 2026-12-03 pool reassigned some episodes (OPEN v3). For an episode already in an existing
    # dataset, adopt that split (first match in KNOWN order, the pool first) and log every override.
    known_map = {}
    for directory in ("all_tasks_checkpoint_20261203/pool",) + KNOWN:
        p = V / directory / "samples.parquet"
        if not p.exists():
            continue
        k = pd.read_parquet(p, columns=["task_id", "episode_id", "split"],
                            filters=[("task_id", "not in", sorted(RESERVED))]).drop_duplicates()
        for r in k.itertuples(index=False):
            known_map.setdefault((r.task_id, r.episode_id), (r.split, directory))
    overrides = []
    for (t, e), g in samples.groupby(["task_id", "episode_id"]):
        if (t, e) in known_map and known_map[(t, e)][0] != g.split.iloc[0]:
            overrides.append({"task": int(t), "episode": int(e), "builder_split": g.split.iloc[0],
                              "adopted_split": known_map[(t, e)][0], "from": known_map[(t, e)][1]})
    for o in overrides:
        m = samples.task_id.eq(o["task"]) & samples.episode_id.eq(o["episode"])
        samples.loc[m, "split"] = o["adopted_split"]
    print(f"split overrides: {len(overrides)} episodes", flush=True)
    assert samples.groupby(["task_id", "episode_id"]).split.nunique().eq(1).all()
    for directory in KNOWN:
        p = V / directory / "samples.parquet"
        if not p.exists():
            continue
        known = pd.read_parquet(p, columns=["task_id", "episode_id", "split"],
                                filters=[("task_id", "not in", sorted(RESERVED))]).drop_duplicates()
        ov = samples[["task_id", "episode_id", "split"]].drop_duplicates().merge(
            known, on=["task_id", "episode_id"], validate="one_to_one", suffixes=("_new", "_known"))
        assert ov.split_new.eq(ov.split_known).all(), directory
        print(f"split check vs {directory}: {len(ov)} shared episodes, all agree", flush=True)
    # sample ids must not collide with the existing pool (the fit loads both)
    pool_ids = pd.read_parquet(V / "all_tasks_checkpoint_20261203/pool/samples.parquet", columns=["sample_id"]).sample_id
    clash = samples.sample_id.isin(set(pool_ids))
    assert not clash.any(), f"{int(clash.sum())} sample ids already in the pool"
    assert set(samples.predicate) == {"inside"}, set(samples.predicate)
    assert samples.label.isin([-1, 0, 1]).all()
    print("label counts", samples.label.value_counts().to_dict(), flush=True)  # -1 = no geometry value (unknown)
    counts = samples.groupby(["task_id", "predicate", "split"]).size().rename("rows").reset_index()
    a.out.mkdir(parents=True, exist_ok=True)
    # The model loader (loto_v3.load_data) treats sidecar columns as the merged pool does only if the sidecar has the
    # phase2_merge column set; the full sidecar is kept beside it for provenance.
    merge_cols = ["sample_id", "frame_in_episode", "raw_row", "label_raw", "role"]
    for target, df in (("samples.parquet", samples), ("samples_extra.parquet", sidecar[merge_cols]),
                       ("samples_extra_full.parquet", sidecar), ("coverage.parquet", counts)):
        tmp = a.out / (target + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(a.out / target)
    (a.out / "components.json").write_text(json.dumps({"stride": a.stride, "components": comps,
                                                       "skipped": skipped, "split_overrides": overrides},
                                                      indent=1) + "\n")
    (a.out / "READY").touch()
    print("TOTAL rows", len(samples), "pos", int((samples.label == 1).sum()), "tasks", samples.task_id.nunique(),
          "train/val rows", int(samples.split.isin(["train", "val"]).sum()), "skipped", skipped, flush=True)
    if a.sheet:
        sheet(samples, sidecar, a.out / "crop_sheet.png")


def sheet(s, x, out):
    sys.path.insert(0, str(V / "model"))
    from common import decode_frames
    from PIL import Image, ImageDraw, ImageOps
    s = s.join(x[["raw_row"]])
    rng = np.random.default_rng(0)
    picks = []
    for _, g in s.groupby("task_id"):
        for label in (1, 0):
            c = g[(g.label == label) & (g["flags"] == "")]
            if len(c):
                picks.append(c.iloc[int(rng.integers(len(c)))])
    chosen = pd.DataFrame(picks).reset_index(drop=True)
    tiles = {}
    for path, group in chosen.groupby("video_path"):
        for frame, rgb in decode_frames(path, sorted(set(group.frame.tolist()))):
            for idx, row in group[group.frame == frame].iterrows():
                box = [int(row[c]) for c in ["crop_x0", "crop_y0", "crop_x1", "crop_y1"]]
                tile = Image.new("RGB", (300, 250), "#191c20")
                prev = ImageOps.contain(Image.fromarray(rgb).crop(box), (300, 200))
                tile.paste(prev, ((300 - prev.width) // 2, 0))
                dr = ImageDraw.Draw(tile)
                dr.text((4, 202), f"task{row.task_id} ep{row.episode_id} f{frame} LABEL {row.label}",
                        fill="#7f7" if row.label == 1 else "#f99")
                dr.text((4, 216), str(row.query_text)[:48], fill="white")
                dr.text((4, 230), str(row.args)[:48], fill="#9ab")
                tiles[idx] = tile
    sh = Image.new("RGB", (1200, 250 * ((len(tiles) + 3) // 4)), "#191c20")
    for i, t in tiles.items():
        sh.paste(t, (300 * (i % 4), 250 * (i // 4)))
    sh.save(out)
    print(len(tiles), "tiles ->", out, flush=True)


if __name__ == "__main__":
    main()
