"""Build and validate additional INSIDE tasks before publishing a dataset version."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_inside import DATA, HERE, README_COLS, build_episode, geometry
from common import CAMERA
from extract_states import main as extract_states
from occlusion_depth import DKEY

VKEY = f"videos/observation.rgb.{CAMERA}"

# Each tuple names the queried BDDL subject and container. A sequence of
# subjects expands the typed variables in that task's goal.
TASKS = {
    50: ("freeze_fruit", [
        (("tupperware.n.01_1", "tupperware.n.01_2"), "cabinet.n.01_1"),
        (("tupperware.n.01_1", "tupperware.n.01_2"), "electric_refrigerator.n.01_1"),
    ]),
    54: ("putting_away_toys", [
        (tuple(f"toy_figure.n.01_{i}" for i in range(1, 9)), f"toy_box.n.01_{j}") for j in (1, 2)
    ]),
    62: ("halve_an_egg", [(("carving_knife.n.01_1",), "sink.n.01_1")]),
    91: ("store_produce", [
        (("mango.n.02_1", "mango.n.02_2", "pomegranate.n.02_1", "pomegranate.n.02_2"),
         f"electric_refrigerator.n.01_{j}") for j in (1, 2)
    ]),
}


def open_splits():
    df = pd.read_parquet(DATA / "samples.parquet", columns=["task_id", "episode_id", "split"])
    return df.drop_duplicates().set_index(["task_id", "episode_id"]).split


def task_inputs(task, root, selected, limit):
    raw_dir = root / f"raw/rawdata/task-{task:04d}"
    demos = root / "raw/demos"
    index = pd.read_parquet(demos / f"meta/episodes/chunk-{task:03d}/file-000.parquet")
    index = index.sort_values("episode_index")
    if selected:
        index = index[index.episode_index.isin(selected)]
        if set(index.episode_index) != set(selected):
            raise ValueError(f"Some selected episodes are missing from Task {task} metadata")
    else:
        index = index[index.raw_episode_id.map(lambda i: (raw_dir / f"episode_{int(i):08d}.hdf5").is_file())]
        index = index.head(limit)
    if index.empty:
        raise ValueError(f"No selected local recordings for Task {task}")
    name, groups = TASKS[task]
    pairs = [(a, b, "target") for subjects, b in groups for a in subjects]
    splits = open_splits()
    # Existing OPEN assignments take precedence for every shared episode.
    defaults = {int(ep): "train" for ep in index.episode_index}
    if len(defaults) >= 3:
        defaults[int(index.episode_index.iloc[-2])] = "val"
        defaults[int(index.episode_index.iloc[-1])] = "test_episode"

    for row in index.to_dict(orient="records"):
        episode = int(row["episode_index"])
        raw_id = int(row["raw_episode_id"])
        raw = raw_dir / f"episode_{raw_id:08d}.hdf5"
        with h5py.File(raw) as handle:
            scene = json.loads(handle["data"].attrs["scene_file"])
        args = scene["init_info"]["args"]
        manifest = {
            "task": task,
            "episode": episode,
            "raw_episode": raw_id,
            "scene": args["scene_model"],
            "scene_instance": args["scene_instance"],
            "versions": scene["versions"],
            "split": splits.get((task, episode), defaults[episode]),
            "raw": str(raw),
        }
        files = {
            "video_path": demos / f"{VKEY}/chunk-{task:03d}/file-{int(row[f'{VKEY}/file_index']):03d}.mp4",
            "data_path": demos / f"data/chunk-{task:03d}/file-{int(row['data/file_index']):03d}.parquet",
            "ann_path": demos / row["annotation_path"],
            "depth_path": demos / f"{DKEY}/chunk-{task:03d}/file-{int(row[f'{DKEY}/file_index']):03d}.mp4",
        }
        manifest["files"] = {key: str(path) for key, path in files.items()}
        state_path = HERE / "inside_v2_states" / f"{raw_id:08d}.npz"
        shared_state = DATA / f"states/{raw_id:08d}.npz"
        if root == DATA and shared_state.is_file():
            state_path = shared_state
        ep = SimpleNamespace(
            **{key: value for key, value in row.items() if key not in files},
            **files,
            video_start=int(np.rint(row[f"{VKEY}/from_timestamp"] * 30)),
            state_path=state_path, task_name=name, scene=args["scene_model"],
        )
        yield manifest, raw, ep, row, pairs, scene


def inspect_episode(manifest, pairs, scene):
    scope = scene["metadata"]["task"]["inst_to_name"]
    specs = scene["objects_info"]["init_info"]
    containers = {b for _, b, _ in pairs}
    manifest["assets"] = {}
    for synset in dict.fromkeys(i for a, b, _ in pairs for i in (a, b)):
        name = scope[synset]
        args = specs[name]["args"]
        asset = {"name": name, **{key: args[key] for key in ("model", "category", "expected_file_hash")}}
        try:
            geometry(args["category"], args["model"], args["expected_file_hash"], synset in containers)
            asset["geometry"] = "supported"
        except (ValueError, AssertionError) as error:
            asset["geometry"] = f"{type(error).__name__}: {error}"
        manifest["assets"][synset] = asset
    print(json.dumps(manifest, sort_keys=True), flush=True)


def build_job(job):
    task, ep, split, depth_meta, pairs, root = job
    rows = list(build_episode(task, ep, split, depth_meta, pairs, root))
    if not rows:
        raise ValueError(f"Task {task} episode {ep.episode_index} yielded no projected crops")
    print(json.dumps({"task_done": task, "episode": int(ep.episode_index), "samples": len(rows)}), flush=True)
    return rows


def write_tables(out, samples, extra):
    if not samples.sample_id.is_unique or not samples.sample_id.equals(extra.sample_id):
        raise ValueError("Samples and sidecar must have matching unique IDs")
    if samples.groupby("episode_id").split.nunique().max() != 1:
        raise ValueError("A published episode occurs in more than one split")
    out.mkdir(parents=True, exist_ok=False)
    samples.to_parquet(out / "samples.parquet", index=False)
    extra.to_parquet(out / "samples_extra.parquet", index=False)


def build(args):
    root = args.input_root.resolve()
    jobs = []
    for manifest, raw, ep, depth_meta, pairs, scene in task_inputs(args.task, root, args.episodes, args.limit):
        inspect_episode(manifest, pairs, scene)
        if args.inspect:
            continue
        for path in (ep.video_path, ep.data_path, ep.ann_path, ep.depth_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not ep.state_path.is_file():
            ep.state_path.parent.mkdir(exist_ok=True)
            temporary = ep.state_path.with_suffix(".part.npz")
            extract_states(str(raw), str(temporary))
            temporary.replace(ep.state_path)
        jobs.append((args.task, ep, manifest["split"], depth_meta, pairs, root))
    if args.inspect:
        return
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        results = list(executor.map(build_job, jobs))
    rows, extras = zip(*(sample for batch in results for sample in batch))
    write_tables(args.out, pd.DataFrame(rows, columns=README_COLS), pd.DataFrame(extras))


def assemble(args):
    old_samples = args.base / "samples_v1.parquet"
    old_extra = args.base / "samples_extra_v1.parquet"
    if not old_samples.is_file() and not old_extra.is_file():
        old_samples = args.base / "samples.parquet"
        old_extra = args.base / "samples_extra.parquet"
    samples = pd.concat(
        [pd.read_parquet(path) for path in [old_samples, *(p / "samples.parquet" for p in args.additions)]],
        ignore_index=True,
    )
    extra = pd.concat(
        [pd.read_parquet(path) for path in [old_extra, *(p / "samples_extra.parquet" for p in args.additions)]],
        ignore_index=True,
    )
    if not samples.sample_id.equals(extra.sample_id):
        raise ValueError("Sidecar rows do not match samples")
    if not samples.split.eq("test_heldout_task").equals(samples.task_id.eq(85)):
        raise ValueError("All held-out-task rows must be from Task 85")
    if not np.isfinite(extra.cavity_margin_m).all():
        raise ValueError("Missing signed cavity margins")
    hard = (samples["flags"].eq("boundary_uncertain") & extra.visible
            & samples.label.eq(-1) & extra.label_geometry.isin([0, 1]))
    samples.loc[hard, "label"] = extra.loc[hard, "label_geometry"]
    samples.loc[hard, "flags"] = "relabeled_hard"
    if samples.loc[~extra.visible, "label"].ne(-1).any():
        raise ValueError("Invisible rows must have unknown labels")
    split_check = samples[["task_id", "episode_id", "split"]].drop_duplicates().merge(
        open_splits().rename("open_split").reset_index(), on=["task_id", "episode_id"], validate="1:1",
    )
    if not split_check.split.eq(split_check.open_split).all():
        raise ValueError("INSIDE and OPEN disagree on an episode split")
    write_tables(args.out, samples, extra)
    if pq.read_schema(args.out / "samples.parquet").remove_metadata() != pq.read_schema(
        DATA / "samples.parquet"
    ).remove_metadata():
        raise ValueError("Samples do not match the shared schema")
    counts = samples.groupby(
        ["split", samples.object_category.str.rsplit(",", n=1).str[-1].rename("container"), "label"]
    ).size().unstack(fill_value=0)
    print(counts.to_string())
    print(f"Rows={len(samples)} episodes={samples.episode_id.nunique()} relabeled_hard={int(hard.sum())}")
    print(f"Training positives={int((samples.split.eq('train') & samples.label.eq(1)).sum())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("build")
    add.add_argument("task", type=int, choices=TASKS)
    add.add_argument("out", type=Path)
    add.add_argument("--input-root", type=Path, default=HERE)
    add.add_argument("--episodes", type=int, nargs="+")
    add.add_argument("--limit", type=int, default=8)
    add.add_argument("--workers", type=int, default=2)
    add.add_argument("--inspect", action="store_true")
    add.set_defaults(run=build)
    combined = commands.add_parser("assemble")
    combined.add_argument("out", type=Path)
    combined.add_argument("additions", type=Path, nargs="+")
    combined.add_argument("--base", type=Path, default=HERE)
    combined.set_defaults(run=assemble)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
