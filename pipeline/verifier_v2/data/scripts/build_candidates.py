"""Stage A: per-(frame, object) candidate rows with simulator OPEN labels and simulator-projected crop boxes.
No video decoding here (see occlusion_depth.py and assemble.py).

Labels (OmniGibson 3.9.2 object_states/open_state.py, audited in predicate_training_pilot DESIGN_AUDIT §1):
  relevant joints = USD customData openable_joint_ids if present, else all joints; direction +1 (no direction
  annotations in these assets); joint open iff q > lower + 0.05*(upper-lower); object open iff ANY relevant joint open
  (no asset here has openable_both_sides). Prismatic limits are scaled by the object scale (EntityPrim._update_joint_limits).
  Limits: evidence/usd_open_meta_local3.9.0.json, cross-checked against archived 3.7.2rc1 builds.
Frame mapping: published frame f shows raw row r = max(f + STATE_OFFSET, 0) = f-2 (re-validated per task, evidence/offset_check_*).

Usage: build_candidates.py OUT.parquet
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, sys.path[0])
from common import (CATEGORY, DATA, F_OPEN, STATE_OFFSET, TASKS, W_HEAD, bbox_local_corners, crop_from_raw,  # noqa
                    episodes, load_state, obj_meta, project_box, to_camera)

BASE_STRIDE = 9       # 3.33 Hz in stable stretches
DENSE_STRIDE = 2      # 15 Hz within +-1.5 s of a transition
DENSE_HALF = 45       # frames (1.5 s)
MIN_SIDE = 40         # px, clipped raw box
MIN_IN_FRAC = 0.3     # fraction of the projected box inside the image ...
MIN_CLIP_AREA = 0.25  # ... OR the clipped box covers >= 25% of the image (close-up views, e.g. robot at an open fridge)
HELDOUT_TASK = 11
HELDOUT_MODEL = "lkxmne"  # target model of the held-out task: excluded from every other task's rows


def limits_table():
    loc = json.load(open(DATA / "evidence/usd_open_meta_local3.9.0.json"))
    old = json.load(open(DATA / "evidence/usd_open_meta_3.7.2rc1.json"))
    tab = {}
    for m, d in loc.items():
        js = d["joints"]
        rel = list(d["openable_joint_ids"].values()) if d.get("openable_joint_ids") else [j["name"] for j in js]
        assert not d.get("openable_both_sides"), m
        rec = []
        for j in js:
            lo, hi = j["physics:lowerLimit"], j["physics:upperLimit"]
            rev = j["type"] == "PhysicsRevoluteJoint"
            if rev:
                lo, hi = np.radians(lo), np.radians(hi)
            rec.append({"name": j["name"], "revolute": rev, "lo": float(lo), "hi": float(hi), "relevant": j["name"] in rel})
        if m in old:
            for a, b in zip(js, old[m]["joints"], strict=True):
                assert a["name"] == b["name"] and abs(a["physics:upperLimit"] - b["physics:upperLimit"]) < 1e-3, m
        tab[m] = {"joints": rec, "crosschecked_3.7.2rc1": m in old,
                  "md5": {"3.9.0": d["encrypted_md5"], "3.7.2rc1": old.get(m, {}).get("encrypted_md5")}}
    return tab


def open_eval(q, lim, scale, upper_mult=1.0):
    """q: (T, n) joint positions. Returns (open bool[T], max open-fraction over relevant joints [T])."""
    js = lim["joints"]
    assert q.shape[1] == len(js), (q.shape, len(js))
    rel = np.array([j["relevant"] for j in js])
    lo = np.array([j["lo"] for j in js])
    hi = np.array([j["hi"] for j in js])
    pr = ~np.array([j["revolute"] for j in js])
    if pr.any():
        assert np.allclose(scale, scale[0], atol=1e-3), "non-uniform scale with prismatic joint"
        lo, hi = np.where(pr, lo * scale[0], lo), np.where(pr, hi * scale[0], hi)
    hi = lo + upper_mult * (hi - lo)
    thr = lo + F_OPEN * (hi - lo)
    op = (q[:, rel] > thr[rel]).any(1)
    frac = ((q[:, rel] - lo[rel]) / (hi[rel] - lo[rel])).max(1)
    return op, frac


def resolve_targets(ann, meta):
    """Annotated open/close skill object strings -> scene instance names (must be in BDDL scope = inst_to_name)."""
    scope = set(meta["inst_to_name"].values()) & set(meta["objects"])
    cat = {n: meta["init_info"][n]["category"] for n in meta["objects"]}
    out = {}
    for s in ann["skill_annotation"]:
        d = "|".join(s["skill_description"])
        if not ("open" in d or "close" in d):
            continue
        name = s["object_id"][0][0]
        alias = {"electric_refrigerator": "fridge"}.get(name, name)
        cands = [n for n in scope if n == name or cat[n] == alias]
        if not cands:  # instance named explicitly but outside BDDL scope list
            cands = [n for n in meta["objects"] if n == name]
        out.setdefault(name, set()).update(cands)
    return out


def skill_at(L, ann):
    lab = np.array([""] * L, dtype=object)
    for s in ann["skill_annotation"]:
        fd = s["frame_duration"]
        for a, b in (fd if isinstance(fd[0], list) else [fd]):
            lab[a:min(b, L)] = "|".join(s["skill_description"])
    return lab


def main(out_path):
    lim = limits_table()
    json.dump(lim, open(DATA / "evidence/limits_table.json", "w"), indent=1)
    rows, ep_log = [], []
    for task, (tname, scene, _, _) in TASKS.items():
        eps = episodes(task, 10 if task == 8 else 8)
        for _, ep in eps.iterrows():
            z, meta = load_state(ep.state_path)
            T, L = int(z["T"]), int(ep.length)
            assert L + STATE_OFFSET < T, (L, T)
            ann = json.load(open(ep.ann_path))
            skills = skill_at(L, ann)
            tmap = resolve_targets(ann, meta)
            cam = pd.read_parquet(ep.data_path, columns=["episode_index", "frame_index", "observation.robot2cam_pose.zed_link_camera_0"])
            cam = cam[cam.episode_index == ep.episode_index].sort_values("frame_index")
            assert np.array_equal(cam.frame_index.values, np.arange(L))
            cam = np.stack(cam["observation.robot2cam_pose.zed_link_camera_0"].values).astype(np.float64)
            base = z["base_pose"].astype(np.float64)
            objs = [o for o in meta["objects"] if meta["init_info"][o]["model"] in lim]
            if task != HELDOUT_TASK:
                objs = [o for o in objs if meta["init_info"][o]["model"] != HELDOUT_MODEL]
            targets = set().union(*tmap.values()) if tmap else set()
            info = {}
            for o in objs:
                a = meta["init_info"][o]
                sc = np.array(a["scale"])
                q = z[f"joint_pos/{o}"].astype(np.float64)
                op, frac = open_eval(q, lim[a["model"]], sc)
                op_lo, _ = open_eval(q, lim[a["model"]], sc, 0.8)
                op_hi, _ = open_eval(q, lim[a["model"]], sc, 1.2)
                flips = np.nonzero(op[1:] != op[:-1])[0] + 1  # rows where the label changes
                info[o] = dict(op=op, frac=frac, sens=op_lo != op_hi, flips=flips, sc=sc,
                               corners=bbox_local_corners(obj_meta(a["category"], a["model"]), sc),
                               pose=z[f"pose/{o}"].astype(np.float64), present=z[f"present/{o}"])
            # target sanity: every resolved target must move; record flips
            tgt_flips = {o: (info[o]["flips"] - STATE_OFFSET).tolist() for o in targets if o in info}
            ep_log.append({"task": task, "episode_index": int(ep.episode_index), "raw_episode_id": int(ep.raw_episode_id),
                           "targets": {k: sorted(v) for k, v in tmap.items()}, "target_flip_frames": tgt_flips,
                           "open_at_start": {o: bool(info[o]["op"][0]) for o in info},
                           "open_at_end": {o: bool(info[o]["op"][T - 1]) for o in info},
                           "objects_with_flips": {o: len(info[o]["flips"]) for o in info if len(info[o]["flips"])}})
            frames = set(range(0, L, BASE_STRIDE))
            for o in targets:
                if o in info:
                    for r in info[o]["flips"]:
                        f0 = r - STATE_OFFSET
                        frames.update(range(max(f0 - DENSE_HALF, 0), min(f0 + DENSE_HALF + 1, L), DENSE_STRIDE))
            frames = np.array(sorted(frames))
            dense = np.zeros(len(frames), bool)
            for o in targets:
                for r in info.get(o, {}).get("flips", []):
                    dense |= np.abs(frames - (r - STATE_OFFSET)) <= DENSE_HALF
            for k, f in enumerate(frames):
                r = max(f + STATE_OFFSET, 0)
                for o, I in info.items():
                    pc = to_camera(I["corners"], I["pose"][r], base[r], cam[f])
                    raw = project_box(pc)
                    if raw is None:
                        continue
                    cx0, cy0 = np.clip(raw[:2], 0, W_HEAD)
                    cx1, cy1 = np.clip(raw[2:], 0, W_HEAD)
                    area = max(raw[2] - raw[0], 1e-6) * max(raw[3] - raw[1], 1e-6)
                    in_frac = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / area
                    ctr = pc.mean(0)
                    clip_area = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / W_HEAD**2
                    if (cx1 - cx0 < MIN_SIDE or cy1 - cy0 < MIN_SIDE or (in_frac < MIN_IN_FRAC and clip_area < MIN_CLIP_AREA)
                            or not (0.2 < ctr[2] < 8)):
                        continue
                    crop = crop_from_raw(raw)
                    op = I["op"]
                    nb = op[max(r - 1, 0):r + 2]
                    dfl = np.abs(I["flips"] - r).min() if len(I["flips"]) else 10**6
                    a = meta["init_info"][o]
                    rows.append({
                        "task_id": task, "task_name": tname, "scene": scene, "episode_id": int(ep.episode_index),
                        "raw_episode_id": int(ep.raw_episode_id), "frame_in_episode": int(f),
                        "frame": int(ep.video_start + f), "video_path": ep.video_path, "raw_row": int(r),
                        "obj": o, "registry_category": a["category"], "model": a["model"],
                        "role": "target" if o in targets else "distractor",
                        "label_raw": int(op[r]), "offset_ambiguous": bool(nb.min() != nb.max()),
                        "open_frac": float(I["frac"][r]), "limit_sensitive": bool(I["sens"][r]),
                        "rows_to_flip": int(dfl), "serialized_this_row": bool(I["present"][r]),
                        "raw_x0": float(raw[0]), "raw_y0": float(raw[1]), "raw_x1": float(raw[2]), "raw_y1": float(raw[3]),
                        "in_frac": float(in_frac), "depth_ctr": float(ctr[2]),
                        "crop_x0": int(crop[0]), "crop_y0": int(crop[1]), "crop_x1": int(crop[2]), "crop_y1": int(crop[3]),
                        "dense_window": bool(dense[k]), "phase_name": skills[f], "t_seconds": f / 30.0,
                    })
            print(task, ep.episode_index, ep.raw_episode_id, "targets", tgt_flips, "rows so far", len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path)
    with open(DATA / "evidence/episode_label_log.jsonl", "w") as fo:
        for e in ep_log:
            fo.write(json.dumps(e) + "\n")
    print("rows", len(df))
    print(df.groupby(["task_id", "role", "label_raw"]).size())


if __name__ == "__main__":
    main(sys.argv[1])
