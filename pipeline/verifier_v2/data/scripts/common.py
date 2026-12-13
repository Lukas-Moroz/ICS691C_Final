"""Shared constants/helpers for the verifier_v2 OPEN dataset (logic copied/generalized from predicate_training_pilot)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1]           # verifier_v2/data
PILOT = DATA.parents[1] / "predicate_training_pilot"  # read-only
ASSETS = Path("/mnt/lustre/koa/scratch/lmoroz/og/data/behavior-1k-assets/objects")
CAMERA = "zed_link_camera_0"
VKEY = f"videos/observation.rgb.{CAMERA}"
K_HEAD = np.array([[306.0, 0.0, 360.0], [0.0, 306.0, 360.0], [0.0, 0.0, 1.0]])  # eval_utils.CAMERA_INTRINSICS (720x720)
W_HEAD = 720
RX_PI = np.diag([1.0, -1.0, -1.0])  # OpenGL camera -> optical (obs_utils.depth_to_pcd)
F_OPEN = 0.05
OFFSET_SIGN = float(os.environ.get("BBOX_OFFSET_SIGN", "1"))  # bbox centre = +scale*base_link_offset: depth-verified (evidence/bbox_offset_sign_check.txt); the pilot visibility proxy used -1
STATE_OFFSET = -2  # published RGB frame f shows raw state row f-2 (pilot; re-validated per task here)

# task chunk -> (task name, scene, demo root). 0008 is read from the pilot's local copy (no re-download).
TASKS = {
    8: ("rearranging_kitchen_furniture", "house_double_floor_lower", PILOT / "data/demos", PILOT / "data/raw"),
    2: ("putting_away_Halloween_decorations", "house_double_floor_lower", DATA / "raw/demos", DATA / "raw/rawdata/task-0002"),
    11: ("putting_dishes_away_after_cleaning", "house_single_floor", DATA / "raw/demos", DATA / "raw/rawdata/task-0011"),
    25: ("clearing_food_from_table_into_fridge", "house_double_floor_lower", DATA / "raw/demos", DATA / "raw/rawdata/task-0025"),
    67: ("boxing_food_after_dinner", "house_single_floor", DATA / "raw/demos", DATA / "raw/rawdata/task-0067"),
    70: ("thawing_frozen_food", "house_double_floor_lower", DATA / "raw/demos", DATA / "raw/rawdata/task-0070"),
}

# registry category -> (dataset object_category, query text). BDDL: top/bottom cabinets are cabinet.n.01,
# fridge = electric_refrigerator.n.01, microwave = microwave.n.02.
CATEGORY = {
    "top_cabinet": ("cabinet", "the cabinet is open"),
    "bottom_cabinet": ("cabinet", "the cabinet is open"),
    "bottom_cabinet_no_top": ("cabinet", "the cabinet is open"),
    "fridge": ("fridge", "the fridge is open"),
    "microwave": ("microwave", "the microwave is open"),
}


def quat2mat(q):  # xyzw
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def episodes(task, n=8):
    """First n episodes of the task in published order that we have raw state for."""
    _, _, demos, rawdir = TASKS[task]
    e = pd.read_parquet(demos / f"meta/episodes/chunk-{task:03d}/file-000.parquet").sort_values("episode_index")
    have = [os.path.exists(rawdir / f"episode_{int(r):08d}.hdf5") for r in e.raw_episode_id]
    e = e[have].head(n).copy()
    e["video_path"] = [str(demos / f"{VKEY}/chunk-{task:03d}/file-{int(i):03d}.mp4") for i in e[f"{VKEY}/file_index"]]
    e["video_start"] = np.round(e[f"{VKEY}/from_timestamp"].values * 30).astype(int)
    e["data_path"] = [str(demos / f"data/chunk-{task:03d}/file-{int(i):03d}.parquet") for i in e["data/file_index"]]
    e["ann_path"] = [str(demos / p) for p in e.annotation_path]
    e["state_path"] = [str(DATA / f"states/{int(r):08d}.npz") for r in e.raw_episode_id]
    return e.reset_index(drop=True)


def load_state(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    return z, meta


def obj_meta(category, model):
    return json.loads((ASSETS / category / model / "misc/metadata.json").read_text())


def bbox_local_corners(meta, scale, pad=0.02):
    """8 corners (object frame, scaled) of the closed-state object AABB from misc/metadata.json (pilot convention:
    centre = -scale*base_link_offset, extent = bbox_size*scale), padded by `pad` metres."""
    ext = np.array(meta["bbox_size"]) * scale + 2 * pad
    ctr = OFFSET_SIGN * scale * np.array(meta["base_link_offset"])
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return ctr + 0.5 * signs * ext


def to_camera(points_local, obj_pose, base_pose, extr):
    world = obj_pose[:3] + points_local @ quat2mat(obj_pose[3:]).T
    robot = (world - base_pose[:3]) @ quat2mat(base_pose[3:])
    return (robot - extr[:3]) @ (quat2mat(extr[3:]) @ RX_PI)


EDGES = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < i ^ b]


def project_box(pc, near=0.05):
    """Pilot crop rule (experiments/siglip_open_v1/dataset.py): near-plane clip of the 8 corners + clipped edges,
    project, raw box; returns (raw_uv_box or None)."""
    front = pc[:, 2] >= near
    parts = list(pc[front])
    for i, j in EDGES:
        if front[i] != front[j]:
            a, b = pc[i], pc[j]
            parts.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
    if not parts:
        return None
    P = np.array(parts)
    uv = (P @ K_HEAD.T)[:, :2] / P[:, 2:3]
    return np.r_[uv.min(0), uv.max(0)]


def crop_from_raw(raw):
    low, high = raw[:2], raw[2:]
    pad = max(8, 0.25 * float((high - low).max()))
    return np.clip(np.r_[np.floor(low - pad), np.ceil(high + pad)], 0, W_HEAD).astype(int)
