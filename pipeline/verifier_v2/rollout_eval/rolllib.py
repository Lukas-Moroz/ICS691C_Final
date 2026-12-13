"""Shared helpers for rollout_eval: projection of logged objects with the logged camera matrices.

Conventions (verified here, see README.md):
  * logged `cam.<cam>.view` is the USD row-vector world->camera(OpenGL) 4x4: p_gl = [p_world,1] @ V (camera looks -z).
  * optical frame = diag(1,-1,-1) @ p_gl  (same RX_PI as data/scripts/common.py), K = meta cameras.<cam>.K (head 306/306/360/360).
  * object box: closed-state oriented local box from asset misc/metadata.json, centre = +scale*base_link_offset
    (OFFSET_SIGN=+1, depth-verified in data/evidence/bbox_offset_sign_check.txt), pad 2 cm, then the pilot near-plane clip,
    25 % crop pad (data/scripts/common.crop_from_raw). The pose is the logged obj_pose pos/quat (xyzw, world).
  * INSIDE crops use the union of the item and container boxes, as data_relational/build_inside.py. That builder uses mesh
    bounds read from USD; here the LOGGED WORLD AABB (axis aligned, current pose) of each object is used instead (no USD
    access) -> documented approximation.
"""
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parents[1]
import importlib.util  # noqa: E402

# data/scripts/common.py is loaded under a private name: model/common.py is also called `common` and the scorer needs both.
_spec = importlib.util.spec_from_file_location("data_scripts_common", V2 / "data" / "scripts" / "common.py")
dc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dc)  # read-only reuse: obj_meta, bbox_local_corners (OFFSET_SIGN=+1), quat2mat, RX_PI, EDGES

ASSETS = dc.ASSETS
RX = dc.RX_PI
EDGES = dc.EDGES
W_HEAD = 720
MIN_SIDE_OPEN = 12  # data_state.crops.projected_crop rule (toggled_on/open builders use 12-40 px)
MIN_SIDE_INSIDE = (8, 20)  # data_relational/build_inside.py: item >= 8 px, container >= 20 px


def kmat(cam_meta):
    return np.array(cam_meta["K"], np.float64).reshape(3, 3)


def corners_world(obj_pose, category, model, scale, pad=0.02):
    meta = dc.obj_meta(category, model)
    loc = dc.bbox_local_corners(meta, np.asarray(scale, np.float64), pad=pad)
    return np.asarray(obj_pose["pos"]) + loc @ dc.quat2mat(obj_pose["quat"]).T


def aabb_corners(aabb, pad=0.0):
    lo, hi = np.array(aabb[:3]) - pad, np.array(aabb[3:]) + pad
    s = np.array([[sx, sy, sz] for sx in (0, 1) for sy in (0, 1) for sz in (0, 1)])
    return lo + s * (hi - lo)


def to_cam_optical(world_pts, view):
    V = np.array(view, np.float64).reshape(4, 4)
    h = np.c_[world_pts, np.ones(len(world_pts))] @ V
    return h[:, :3] @ RX


def project_box(pc, K, near=0.05):
    front = pc[:, 2] >= near
    parts = list(pc[front])
    for i, j in EDGES:
        if front[i] != front[j]:
            a, b = pc[i], pc[j]
            parts.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
    if not parts:
        return None
    P = np.array(parts)
    uv = (P @ K.T)[:, :2] / P[:, 2:3]
    return np.r_[uv.min(0), uv.max(0)]


def crop_from_raw(raw, W=W_HEAD):
    low, high = raw[:2], raw[2:]
    pad = max(8, 0.25 * float((high - low).max()))
    return np.clip(np.r_[np.floor(low - pad), np.ceil(high + pad)], 0, W).astype(int)


def box_stats(raw, W=W_HEAD):
    """(in_frac, clip_w, clip_h, clip_area_frac) of a raw (unclipped) pixel box vs the WxW image."""
    c = np.clip(raw, 0, W)
    w, h = c[2] - c[0], c[3] - c[1]
    area = max(raw[2] - raw[0], 1e-6) * max(raw[3] - raw[1], 1e-6)
    return max(w, 0) * max(h, 0) / area, w, h, max(w, 0) * max(h, 0) / W**2


# ------------------------------------------------------------------------------------------------ episodes
import json  # noqa: E402

RUNS = V2 / "rollout" / "runs"
NAMES = {"bottom_cabinet": "cabinet", "bottom_cabinet_no_top": "cabinet", "top_cabinet": "cabinet",
         "commercial_kitchen_sink": "sink", "drop_in_sink": "sink"}  # data_relational/build_inside.py NAMES
TASK_INFO = {  # task_name -> (task_id, scene). Scene: house_double_floor_lower (scene_test/public/<scene>/json/*_task_<name>_*)
    "turning_on_radio": (0, "house_double_floor_lower"),
    "picking_up_trash": (1, "house_double_floor_lower"),
    "clearing_food_from_table_into_fridge": (25, "house_double_floor_lower"),
}


def read_steps(path, only_frames=True):
    """Yield parsed steps.jsonl rows (frame rows only by default). A truncated last line (running episode) is skipped."""
    with open(path) as f:
        for line in f:
            if only_frames and '"frames"' not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not only_frames or "frames" in r:
                yield r


def find_episodes(runs_dir=RUNS, include_partial=False):
    """[(run, episode, shadow_dir, done)] for every episode dir of every run (sorted)."""
    out = []
    for run in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        sh = run / "shadow"
        if not sh.is_dir():
            continue
        for ep in sorted(p for p in sh.iterdir() if p.is_dir() and (p / "meta.json").exists()):
            done = (ep / "DONE").exists()
            if done or include_partial:
                out.append((run.name, ep.name, ep, done))
    return out
