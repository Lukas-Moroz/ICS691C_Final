"""Turn logged shadow-mode rollouts into verifier tables (standard samples.parquet schema + sidecar).

  python build_tables.py --out tables/oracle_v1 [--runs-dir ...] [--include-partial] [--max-frames-per-episode N]

Per DONE episode, per logged head frame (t = 1, every 3rd step, last step), per atom of interest:
  toggled_on(X)                          (radio)                       query "the radio is turned on"
  open(X)                                (fridge, task 25)             query "the fridge is open"
  inside(item, container) with item category in {can_of_soda, tupperware}   query "the can of soda is inside the trash can"
(inside(food, tupperware) atoms are NOT emitted: no verifier training data for them.)

Row fields follow verifier_v2/README.md. Differences, all deliberate:
  * video_path = "" and frame = env step t; the pixels are JPEGs: `image_path` (also in the sidecar) -> use
    extract_features_jpeg.py, NOT model/extract_features.py (mp4 only; model/common.load_samples also rejects split='rollout').
  * split = 'rollout' (never a training/selection split).
  * label = logged simulator truth (null -> -1, never 0). Not-visible frames KEEP their truth label and are flagged.
  * episode_id = 1_000_000 + crc32(run/episode) % 1_000_000 (stable, unique per run+episode; asserted).
  * t_seconds = t / 30 (BASELINE ONLY, never a model input). phase_name = "".
Crops (crop_source = 'sim_projected'): oracle crop from the logged camera view matrix and object pose.
  single objects (radio, fridge): closed-state oriented metadata box (OFFSET_SIGN=+1) as data_state/crops.py + data/scripts.
  inside pairs: union of the two LOGGED WORLD AABBs (data_relational used USD mesh bounds, not available here) -> approximation.
Flags (`|`-separated, as INSIDE/TOGGLED tables): not_visible (box absent / outside the frame / too small; crop = full frame,
crop_source='full_frame'), crop_clipped (single object, box partly outside), container_closed_label1 (inside=1 with closed
articulated container, treated as not_visible as in build_inside.py), pose_unknown, state_unknown (label -1).
Visibility here is GEOMETRIC ONLY (no depth is logged): an object behind the robot's arm or inside a closed fridge is not
detected as occluded except via the container_closed rule above.
"""
import argparse
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rolllib as L  # noqa: E402

INSIDE_ITEMS = {"can_of_soda", "tupperware"}
CLOSED_Q = 0.2          # data_relational/build_inside.py open_clock: any |q| > 0.2 means opened
MIN_SIDE_SINGLE = 12    # data_state/crops.py
MIN_IN_FRAC, MIN_CLIP_AREA = 0.3, 0.25  # data/scripts/build_candidates.py visibility rule
FULL = (0, 0, L.W_HEAD, L.W_HEAD)


def disp(cat):
    return L.NAMES.get(cat, cat)


def atoms_of_interest(meta):
    """-> list of dicts for atoms we emit."""
    po = meta["pose_objects"]
    out = []
    for a in meta["atoms"]:
        if a.get("status") != "ok":
            continue
        pred, args = a["pred"], a["args"]
        if pred in ("toggled_on", "open"):
            obj = po[args[0]]
            q = {"toggled_on": "the {} is turned on", "open": "the {} is open"}[pred].format(disp(obj["category"]).replace("_", " "))
            out.append(dict(key=a["key"], pred=pred, args=args, objects=a["objects"], cats=[obj["category"]], query=q))
        elif pred == "inside":
            if args[0] not in po or args[1] not in po or po[args[0]]["category"] not in INSIDE_ITEMS:
                continue
            ia, ca = po[args[0]], po[args[1]]
            q = f"the {disp(ia['category']).replace('_', ' ')} is inside the {disp(ca['category']).replace('_', ' ')}"
            out.append(dict(key=a["key"], pred=pred, args=args, objects=a["objects"],
                            cats=[ia["category"], ca["category"]], query=q))
    return out


def single_box(rec, pose_meta, view, K):
    """oriented metadata box projection -> (raw box or None, depth_ctr, flags)."""
    pc = L.to_cam_optical(L.corners_world(rec, pose_meta["category"], pose_meta["model"], pose_meta["scale"]), view)
    return L.project_box(pc, K), float(pc.mean(0)[2])


def aabb_box(rec, view, K):
    pc = L.to_cam_optical(L.aabb_corners(rec["aabb"]), view)
    return L.project_box(pc, K), float(pc.mean(0)[2])


def sidecar_box(prefix, raw, depth):
    d = {f"{prefix}_depth": depth}
    for i, k in enumerate(("x0", "y0", "x1", "y1")):
        d[f"{prefix}_raw_{k}"] = float(raw[i]) if raw is not None else np.nan
    return d


def build_episode(run, ep_name, ep_dir, done, max_frames=0, last_frames=0):
    meta = json.loads((ep_dir / "meta.json").read_text())
    task = meta["task"]
    task_id, scene = L.TASK_INFO[task]
    K = L.kmat(meta["cameras"]["head"])
    atoms = atoms_of_interest(meta)
    if not atoms:
        return [], [], None
    po = meta["pose_objects"]
    summ = json.loads((ep_dir / "summary.json").read_text()) if (ep_dir / "summary.json").exists() else {}
    episode_id = 1_000_000 + zlib.crc32(f"{run}/{ep_name}".encode()) % 1_000_000
    rows, extras = [], []
    n_frames = 0
    t_last = 0
    steps = list(L.read_steps(ep_dir / "steps.jsonl"))
    if last_frames:
        steps = steps[-last_frames:]
    for r in steps:
        if "head" not in r.get("frames", {}) or "head" not in r.get("cam", {}):
            continue
        n_frames += 1
        t_last = r["t"]
        if max_frames and n_frames > max_frames:
            break
        view, img = r["cam"]["head"]["view"], str(ep_dir / r["frames"]["head"])
        for ai, a in enumerate(atoms):
            flags = []
            truth = r["pred"].get(a["key"])
            label = -1 if truth is None else int(truth)
            if truth is None:
                flags.append("state_unknown")
            recs = [r.get("obj_pose", {}).get(n) for n in a["args"]]
            ex = dict(depth_item=np.nan)
            visible, crop, flag_clip = False, FULL, False
            if any(x is None for x in recs):
                flags.append("pose_unknown")
            elif a["pred"] in ("toggled_on", "open"):
                raw, depth = single_box(recs[0], po[a["args"][0]], view, K)
                ex.update(sidecar_box("obj", raw, depth))
                if raw is not None:
                    inf, w, h, carea = L.box_stats(raw)
                    ex.update(in_frac=inf, clip_w=w, clip_h=h)
                    visible = bool(0.2 < depth < 8 and min(w, h) >= MIN_SIDE_SINGLE
                                   and (inf >= MIN_IN_FRAC or carea >= MIN_CLIP_AREA))
                    if visible:
                        crop = tuple(int(v) for v in L.crop_from_raw(raw))
                        flag_clip = inf < 0.999
            else:
                (ra, da), (rb, db) = (aabb_box(recs[0], view, K), aabb_box(recs[1], view, K))
                ex.update(sidecar_box("item", ra, da)); ex.update(sidecar_box("cont", rb, db))
                if ra is not None and rb is not None:
                    ca_, cb_ = np.clip(ra, 0, L.W_HEAD), np.clip(rb, 0, L.W_HEAD)
                    sa, sb = ca_[2:] - ca_[:2], cb_[2:] - cb_[:2]  # build_inside minimum: item 8 px, container 20 px
                    ex.update(item_clip_w=float(sa[0]), item_clip_h=float(sa[1]), cont_clip_w=float(sb[0]),
                              cont_clip_h=float(sb[1]))
                    visible = bool(min(sa) >= 8 and min(sb) >= 20 and 0.2 < da < 8 and 0.2 < db < 8)
                    if visible:
                        crop = tuple(int(v) for v in L.crop_from_raw(
                            np.r_[np.minimum(ra[:2], rb[:2]), np.maximum(ra[2:], rb[2:])]))
                joints = r.get("joints", {}).get(a["args"][1])
                if joints is not None and label == 1 and not (np.abs(joints) > CLOSED_Q).any():
                    flags.append("container_closed_label1")
                    visible = False
            if not visible:
                flags.append("not_visible")
                crop = FULL
            elif flag_clip:
                flags.append("crop_clipped")
            objn = ",".join(a["objects"])
            sid = f"roll|{run}|{ep_name}|{r['t']:06d}|{a['pred']}|{objn}"
            rows.append(dict(
                sample_id=sid, task_id=task_id, task_name=task, scene=scene, episode_id=episode_id, frame=int(r["t"]),
                camera="head", video_path="", crop_x0=crop[0], crop_y0=crop[1], crop_x1=crop[2], crop_y1=crop[3],
                crop_source="sim_projected" if visible else "full_frame", predicate=a["pred"], args=objn,
                object_category=",".join(disp(c) for c in a["cats"]), query_text=a["query"], label=label,
                flags="|".join(dict.fromkeys(flags)), t_seconds=r["t"] / 30.0, phase_name="", split="rollout",
                image_path=img))
            extras.append(dict(sample_id=sid, image_path=img, run=run, episode=ep_name, instance_id=int(meta["instance_id"]),
                               step=int(r["t"]), atom_key=a["key"], atom_index=ai, geometric_visible=visible,
                               truth_sim=label, episode_done=done, **ex))
    info = dict(run=run, episode=ep_name, task=task, task_id=task_id, instance_id=int(meta["instance_id"]),
                episode_id=episode_id, shadow_dir=str(ep_dir), done=done, head_frames=n_frames, last_step=t_last,
                success=summ.get("success"), end_reason=summ.get("end_reason"),
                transitions=json.dumps(summ.get("transitions", {})), atoms=json.dumps([a["key"] for a in atoms]))
    return rows, extras, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output dir (must not exist)")
    ap.add_argument("--runs-dir", default=str(L.RUNS))
    ap.add_argument("--include-partial", action="store_true", help="also episodes without DONE (e.g. still running)")
    ap.add_argument("--max-frames-per-episode", type=int, default=0, help="CPU tests: first N head frames only")
    ap.add_argument("--last-frames", type=int, default=0, help="CPU tests: only the LAST N logged frames (keeps the positives)")
    ap.add_argument("--only", nargs="*", default=None, help="substring filters on 'run/episode'")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    eps = L.find_episodes(a.runs_dir, a.include_partial)
    if a.only:
        eps = [e for e in eps if any(s in f"{e[0]}/{e[1]}" for s in a.only)]
    rows, extras, infos = [], [], []
    for run, name, d, done in eps:
        r, x, info = build_episode(run, name, d, done, a.max_frames_per_episode, a.last_frames)
        if info is None:
            print(f"skip {run}/{name}: no atoms of interest")
            continue
        rows += r; extras += x; infos.append(info)
        df = pd.DataFrame(r)
        print(f"{run}/{name} done={done}: {len(r)} rows, visible {(~df['flags'].str.contains('not_visible')).mean():.2f}, "
              f"labels {df.label.value_counts().to_dict()}", flush=True)
    df, ex, ep = pd.DataFrame(rows), pd.DataFrame(extras), pd.DataFrame(infos)
    assert df.sample_id.is_unique and ep.episode_id.is_unique, "id collision"
    out.mkdir(parents=True)
    df.to_parquet(out / "samples.parquet", index=False)
    ex.to_parquet(out / "samples_extra.parquet", index=False)
    ep.to_parquet(out / "episodes.parquet", index=False)
    man = {"args": vars(a), "n_rows": len(df), "n_episodes": len(ep),
           "sha256": {p: hashlib.sha256((out / p).read_bytes()).hexdigest()
                      for p in ("samples.parquet", "samples_extra.parquet", "episodes.parquet")},
           "partial_episodes_skipped": [f"{r}/{e}" for r, e, _, d in L.find_episodes(a.runs_dir, True) if not d]
           if not a.include_partial else []}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("n_rows", "n_episodes", "partial_episodes_skipped")}))


if __name__ == "__main__":
    main()
