"""Build visibility-filtered inside examples for checksum-verified fixed cavities."""
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from multiprocessing import get_context
from types import SimpleNamespace
from functools import lru_cache
from pathlib import Path
import sys

import av
import av.logging
import h5py
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay

from probe_task67 import HERE, Usd, UsdGeom, UsdPhysics, evaluate, extract_poses, open_asset

sys.path.insert(0, str(HERE.parent / "data/scripts"))
from assemble import README_COLS
from build_candidates import skill_at
from common import (CAMERA, K_HEAD, RX_PI, crop_from_raw, episodes, load_state, project_box, quat2mat, to_camera)
from occlusion_depth import DKEY, dequant

DATA = HERE.parent / "data"
EVALUATOR = "OmniGibson 3.9.2 @ c26ec0574f82f38fe016d60fbcb9a72b68f0e3d3"
MARGIN_M = 0.005
ROW_OFFSET = -2
ALIGNMENT_BAND = 5
ITEMS = {
    67: ["tupperware.n.01_1"],
    70: ["plate.n.04_1", "plate.n.04_2"],
    85: ["plate.n.04_1", "plate.n.04_2", "bowl.n.01_1", "bowl.n.01_2"],
}
CONTAINERS = {
    67: ["electric_refrigerator.n.01_1", "cabinet.n.01_1"],
    70: ["microwave.n.02_1", "electric_refrigerator.n.01_1"],
    85: ["sink.n.01_1"],
}
# Only these cavity geometries have the verified mesh/fixed-joint layout below.
CONTAINER_MODELS = {"dszchb", "hjjxmi", "petcxr", "rkgjer", "xecfyh"}
ASSETS = Path("/mnt/lustre/koa/scratch/lmoroz/og/data")
TASK85 = "putting_dirty_dishes_in_sink"
D85 = HERE / "raw/demos"
CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
NAMES = {
    "bottom_cabinet": "cabinet", "bottom_cabinet_no_top": "cabinet", "top_cabinet": "cabinet",
    "commercial_kitchen_sink": "sink", "drop_in_sink": "sink",
}


@lru_cache
def geometry(category, model, expected, container=None):
    pattern = f"*__{model}.encrypted.usd"
    paths = list((HERE / "feasibility_assets").glob(pattern)) + list((DATA / "raw/asset_versions").glob(pattern))
    paths += sorted((HERE / "raw/asset_versions").glob(pattern))
    paths.append(ASSETS / f"behavior-1k-assets/objects/{category}/{model}/usd/{model}.encrypted.usd")
    for asset in paths:
        if not asset.is_file():
            continue
        with open_asset(asset) as (stage, md5):
            if md5 == expected:
                return read_geometry(stage, container)
    raise ValueError(f"No checksum-matched asset for {model} ({expected})")


def read_geometry(stage, container=None):
    root = stage.GetDefaultPrim()
    base = root.GetChild("base_link")
    cache = UsdGeom.XformCache()
    inverse_base = np.asarray(cache.GetLocalToWorldTransform(base).GetInverse())

    def relative(prim):
        return np.asarray(cache.GetLocalToWorldTransform(prim)) @ inverse_base

    def mesh_points(prim):
        if prim.GetTypeName() != "Mesh":
            raise ValueError(f"Unsupported mesh primitive {prim.GetPath()}")
        return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float32)

    all_collision, base_collision = [], []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            matrix = relative(prim)
            points = mesh_points(prim) @ matrix[:3, :3] + matrix[3, :3]
            all_collision.append(points)
            if prim.GetPath().HasPrefix(base.GetPath()):
                base_collision.append(points)
    points = np.concatenate(base_collision)
    all_points = np.concatenate(all_collision)
    cavities = []
    use_cavity = root.GetName() in CONTAINER_MODELS if container is None else container
    if use_cavity:
        links = [link for link in root.GetChildren()
                 if link.GetAttribute("ig:metaLinkType").Get() in ("fillable", "openfillable")]
        if not links:
            raise ValueError(f"{root.GetName()} has no cavity links")
        joints = [UsdPhysics.FixedJoint(prim) for prim in Usd.PrimRange(root) if prim.IsA(UsdPhysics.FixedJoint)]
        for link in links:
            if not any(j.GetBody0Rel().GetTargets() == [base.GetPath()]
                       and j.GetBody1Rel().GetTargets() == [link.GetPath()] for j in joints):
                raise ValueError(f"{link.GetPath()} cavity is articulated")
            np.testing.assert_allclose(relative(link), np.eye(4), atol=1e-6)
            for prim in Usd.PrimRange(link):
                if prim.IsA(UsdGeom.Gprim) and not prim.HasAPI(UsdPhysics.CollisionAPI):
                    pts = mesh_points(prim)
                    cavities.append((Delaunay(pts), relative(prim), pts))
        if not cavities:
            raise ValueError(f"{root.GetName()} has no cavity mesh")
    elif len(base_collision) != len(all_collision):
        raise ValueError(f"{root.GetName()} contains non-base collision geometry")
    return points[ConvexHull(points).vertices], cavities, np.stack((all_points.min(0), all_points.max(0)))


def depth_frames(path, start, frames):
    wanted = set(frames)
    first, last = frames[0], frames[-1]
    av.logging.restore_default_callback()
    av.logging.set_libav_level(av.logging.ERROR)
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        pts_start = stream.start_time or 0
        video.seek(pts_start + int(max(start + first - 15, 0) / 30 / stream.time_base), stream=stream, backward=True)
        for frame in video.decode(stream):
            file_frame = Fraction(frame.pts - pts_start) * stream.time_base * 30
            assert file_frame.denominator == 1
            f = int(file_frame) - start
            if f > last:
                break
            if f in wanted:
                depth = frame.to_ndarray()
                assert frame.format.name == "gray12le" and depth.shape == (720, 720)
                yield f, dequant(depth.astype(np.float32))
                wanted.remove(f)
    if wanted:
        raise ValueError(f"Missing {len(wanted)} depth frames in {path}")


def depth_evidence(depth, box, pose, base, camera, bounds, item):
    x0, y0, x1, y1 = np.rint(np.clip(box, 0, 720)).astype(int)
    step = 3 if item else 12
    uu, vv = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    directions = np.stack(((uu - K_HEAD[0, 2]) / K_HEAD[0, 0], (vv - K_HEAD[1, 2]) / K_HEAD[1, 1],
                           np.ones_like(uu)), axis=-1)
    base_rot = quat2mat(base[3:])
    object_rot = quat2mat(pose[3:])
    origin = (base[:3] + base_rot @ camera[:3] - pose[:3]) @ object_rot
    directions = directions @ (quat2mat(camera[3:]) @ RX_PI).T @ base_rot.T @ object_rot
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (bounds[:, None, None, :] - origin) / directions
        near = np.maximum(np.minimum(a, b).max(axis=-1), 0)
        far = np.maximum(a, b).min(axis=-1)
    hit = (far >= near) & (far > 0)
    measured = depth[vv[hit], uu[hit]]
    tolerance = (0.013 + 0.008 * near[hit]) if item else (0.03 + 0.02 * near[hit])
    good = (measured >= near[hit] - tolerance) & (measured <= far[hit] + tolerance)
    return int(hit.sum()), int(good.sum())


def build_episode(task, ep, split, depth_meta, pairs=None, raw_root=None):
    if raw_root is None:
        raw_root = HERE if task == 85 else DATA
    raw = raw_root / f"raw/rawdata/task-{task:04d}/episode_{int(ep.raw_episode_id):08d}.hdf5"
    with h5py.File(raw) as file:
        data = file["data"]
        scene = json.loads(data.attrs["scene_file"])
        scope = scene["metadata"]["task"]["inst_to_name"]
        registry = scene["state"]["registry"]["object_registry"]
        specs = scene["objects_info"]["init_info"]
        legacy = pairs is None
        if legacy:
            pairs = [(a, b, "target" if i == 0 else "distractor")
                     for a in ITEMS[task] for i, b in enumerate(CONTAINERS[task])]
        grounded = [(scope[a], scope[b], role) for a, b, role in pairs]
        containers = {b for _, b, _ in grounded}
        required = {name for a, b, role in grounded if role == "target" for name in (a, b)}
        names = list(dict.fromkeys(name for a, b, _ in grounded for name in (a, b)))
        args = {name: specs[name]["args"] for name in names}
        models = {}
        for name, a in args.items():
            try:
                is_container = None if legacy else name in containers
                models[name] = geometry(a["category"], a["model"], a["expected_file_hash"], is_container)
            except ValueError as error:
                if name not in required:
                    print(f"skip distractor {name}: {error}", file=sys.stderr)
                else:
                    raise
        names = list(models)
        containers.intersection_update(models)
        group = max((key for key in data if key.startswith("demo_")), key=lambda key: int(key.split("_")[1]))
        static_roots = {
            n: registry[n]["root_link"] for n in containers
            if not legacy and n in registry and args[n]["fixed_base"] and not registry[n].get("joint_pos")
        }
        moving = [n for n in names if n in registry and n not in static_roots]
        pose_rows, updates, rejects = extract_poses(data[group], moving, registry, scope["agent.n.01_1"])
    length = int(ep.length)
    assert length + ROW_OFFSET <= len(pose_rows)
    poses = dict(zip(moving, pose_rows.transpose(1, 0, 2)))
    pose_source = dict.fromkeys(moving, "recorded_root_pose")
    for name in set(names) - set(moving):
        if name not in containers or not args[name]["fixed_base"]:
            raise ValueError(f"Missing recording pose for {name}")
        if name in static_roots:
            root = static_roots[name]
            pose_source[name] = "recording_scene_fixed_root_pose"
        else:
            init = scene["init_info"]["args"]
            model, instance = init["scene_model"], init["scene_instance"]
            template = ASSETS / f"2026-challenge-task-instances/scenes/{model}/json/{instance}-partial_rooms.json"
            source = json.loads(template.read_text())
            assert source["versions"]["behavior-1k-assets"] == scene["versions"]["behavior-1k-assets"]
            template_args = source["objects_info"]["init_info"][name]["args"]
            assert template_args["expected_file_hash"] == args[name]["expected_file_hash"]
            np.testing.assert_allclose(template_args["scale"], args[name]["scale"], rtol=0, atol=1e-5)
            root = source["state"]["registry"]["object_registry"][name]["root_link"]
            pose_source[name] = str(template)
        poses[name] = np.broadcast_to(np.r_[root["pos"], root["ori"]], (len(pose_rows), 7))
        updates[name] = rejects[name] = 0
    scales = {n: np.asarray(a["scale"]) for n, a in args.items()}
    bounds = {n: models[n][2] * scales[n] for n in names}
    boxes = {n: np.where(CORNERS, bounds[n][1], bounds[n][0]) for n in names}

    camera_key = f"observation.robot2cam_pose.{CAMERA}"
    tab = pd.read_parquet(ep.data_path, columns=["episode_index", "frame_index", camera_key])
    tab = tab[tab.episode_index == ep.episode_index].sort_values("frame_index")
    np.testing.assert_array_equal(tab.frame_index, np.arange(length))
    camera = np.stack(tab[camera_key].values)
    state, _ = load_state(ep.state_path)
    base = state["base_pose"]
    open_clock = {}
    for n in containers:
        joint_key = f"joint_pos/{n}"
        if joint_key in state:
            # Visibility gate. Joint values near the authored closed pose leave the cavity unobservable.
            open_clock[n] = (np.abs(state[joint_key]) > 0.2).any(axis=1)

    annotation = json.loads(Path(ep.ann_path).read_text())
    skills = skill_at(length, annotation)
    candidates = {}
    for a, b, role in grounded:
        if a not in models or b not in models:
            continue
        if registry[a].get("joint_pos"):
            raise ValueError(f"Unsupported articulated item {a}")
        label, margin, base_margin = evaluate(np.stack((poses[a], poses[b]), axis=1),
                                              [scales[a], scales[b]], models[a][0], models[b][0], models[b][1])
        transition = np.flatnonzero(np.diff(label)) + 1
        if legacy and task == 70 and role == "target" and not np.any(label == 1):
            role = "distractor"
        print(json.dumps(dict(task=task, episode=int(ep.episode_index), args=[a, b], role=role,
                              first=int(label[0]), last=int(label[-1]), transitions=transition.tolist(),
                              updates=[updates[a], updates[b]], rejects=[rejects[a], rejects[b]])), flush=True)
        frames = set(range(15, length, 15))
        for flip in transition:
            frames.update(range(max(ALIGNMENT_BAND, flip - ROW_OFFSET - 30),
                                min(length, flip - ROW_OFFSET + 31), 3))
        for f in sorted(frames):
            r = f + ROW_OFFSET
            if role == "distractor" and label[r] != 0:
                continue
            projections = [project_box(to_camera(boxes[n], poses[n][r], base[r], camera[f])) for n in (a, b)]
            if any(p is None for p in projections):
                continue
            box_a, box_b = np.asarray(projections)
            clipped = np.clip(projections, 0, 720)
            minimum = np.array([[8, 8], [20, 20]])
            if np.any(clipped[:, 2:] - clipped[:, :2] < minimum):
                continue
            crop = crop_from_raw(np.r_[np.minimum(box_a[:2], box_b[:2]), np.maximum(box_a[2:], box_b[2:])])
            flags = []
            if abs(margin[r]) < MARGIN_M or label[r] < 0:
                flags.append("boundary_uncertain")
            neighborhood = label[max(0, r - ALIGNMENT_BAND):r + ALIGNMENT_BAND + 1]
            if np.any(neighborhood != label[r]):
                flags.append("offset_uncertain")
            if label[r] == 1 and b in open_clock and not open_clock[b][r]:
                flags.append("not_visible")
            candidates.setdefault(f, []).append((a, b, role, label[r], margin[r], base_margin[r], flags,
                                                 box_a, box_b, crop))
    if not candidates:
        return
    depth_path = raw_root / f"raw/demos/{DKEY}/chunk-{task:03d}/file-{int(depth_meta[f'{DKEY}/file_index']):03d}.mp4"
    dstart = int(round(depth_meta[f"{DKEY}/from_timestamp"] * 30))
    for f, depth in depth_frames(depth_path, dstart, sorted(candidates)):
        r = f + ROW_OFFSET
        for a, b, role, label, margin, base_margin, flags, box_a, box_b, crop in candidates[f]:
            n_a, hits_a = depth_evidence(depth, box_a, poses[a][r], base[r], camera[f], bounds[a], True)
            n_b, hits_b = depth_evidence(depth, box_b, poses[b][r], base[r], camera[f], bounds[b], False)
            if hits_a < max(4, 0.25 * n_a) or hits_b < max(5, 0.15 * n_b):
                if "not_visible" not in flags:
                    flags.append("not_visible")
            ca, cb = (NAMES.get(args[n]["category"], args[n]["category"]) for n in (a, b))
            sample_id = f"inside-{int(ep.episode_index)}-{f}-{a}-{b}"
            row = dict(sample_id=sample_id, task_id=task, task_name=ep.task_name, scene=ep.scene,
                       episode_id=int(ep.episode_index), frame=int(ep.video_start) + f, camera="head",
                       video_path=str(Path(ep.video_path).resolve()),
                       crop_x0=int(crop[0]), crop_y0=int(crop[1]), crop_x1=int(crop[2]), crop_y1=int(crop[3]),
                       crop_source="sim_projected", predicate="inside", args=f"{a},{b}", object_category=f"{ca},{cb}",
                       query_text=f"the {ca.replace('_', ' ')} is inside the {cb.replace('_', ' ')}",
                       label=-1 if flags else int(label), flags="|".join(flags), t_seconds=f / 30,
                       phase_name=str(skills[f]), split=split)
            extra = dict(sample_id=sample_id, role=role, raw_episode_id=int(ep.raw_episode_id), raw_group=group,
                         raw_row=r, frame_in_episode=f, label_geometry=int(label), cavity_margin_m=float(margin),
                         base_aabb_margin_m=float(base_margin), item_depth_hits=hits_a, item_depth_rays=n_a,
                         container_depth_hits=hits_b, container_depth_rays=n_b, visible="not_visible" not in flags,
                         asset_a_md5=args[a]["expected_file_hash"], asset_b_md5=args[b]["expected_file_hash"],
                         model_a=args[a]["model"], model_b=args[b]["model"], evaluator=EVALUATOR,
                         pose_source_a=pose_source[a], pose_source_b=pose_source[b],
                         recording_versions=json.dumps(scene["versions"], sort_keys=True))
            yield row, extra


def process_episode(job):
    task, ep, _, _ = job
    rows = list(build_episode(*job))
    print(json.dumps(dict(task_done=task, episode=int(ep.episode_index), samples=len(rows))), flush=True)
    return rows


def main():
    parser_out = Path(sys.argv[1])
    parser_out.mkdir(exist_ok=False)
    split_map = pd.read_parquet(DATA / "samples.parquet", columns=["task_id", "episode_id", "split"]).drop_duplicates()
    splits = split_map.set_index(["task_id", "episode_id"]).split
    jobs = []
    from common import TASKS

    vkey = f"videos/observation.rgb.{CAMERA}"
    for task in ITEMS:
        demos = D85 if task == 85 else DATA / "raw/demos"
        meta = pd.read_parquet(demos / f"meta/episodes/chunk-{task:03d}/file-000.parquet").set_index("episode_index")
        if task == 85:
            data = meta.reset_index().sort_values("episode_index").head(4).copy()
            data["video_path"] = [str(demos / f"{vkey}/chunk-085/file-{int(i):03d}.mp4") for i in data[f"{vkey}/file_index"]]
            data["video_start"] = np.rint(data[f"{vkey}/from_timestamp"] * 30).astype(int)
            data["data_path"] = [str(demos / f"data/chunk-085/file-{int(i):03d}.parquet") for i in data["data/file_index"]]
            data["ann_path"] = [str(demos / location) for location in data.annotation_path]
            data["state_path"] = [HERE / f"task85_states/{int(i):08d}.npz" for i in data.raw_episode_id]
            data["task_name"], data["scene"] = TASK85, "restaurant_diner"
        else:
            data = episodes(task)
            data["task_name"], data["scene"] = TASKS[task][:2]
        for ep in data.itertuples():
            split = "test_heldout_task" if task == 85 else splits.loc[(task, ep.episode_index)]
            jobs.append((task, SimpleNamespace(**ep._asdict()), split, meta.loc[ep.episode_index]))
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as executor:
        groups = list(executor.map(process_episode, jobs))
    rows, extras = zip(*(sample for batch in groups for sample in batch))
    samples, extra = pd.DataFrame(rows, columns=README_COLS), pd.DataFrame(extras)
    assert samples.sample_id.is_unique and samples.sample_id.equals(extra.sample_id)
    assert (samples.groupby(["task_id", "episode_id"]).split.nunique() == 1).all()
    assert all(Path(path).is_file() for path in samples.video_path.unique())
    samples.to_parquet(parser_out / "samples.parquet", index=False)
    extra.to_parquet(parser_out / "samples_extra.parquet", index=False)
    print(samples.groupby(["task_id", "split", "label"]).size())


if __name__ == "__main__":
    main()
