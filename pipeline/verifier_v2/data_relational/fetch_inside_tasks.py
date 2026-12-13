"""Fetch pinned recordings and published observations for selected INSIDE tasks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
REVISIONS = {
    "rawdata": "f9d2901112993d75684223820eec70722806c2c4",
    "demos": "4f50b44796641a4d526a19d9aeadc8aa51e2f2c2",
}
SOURCES = {
    "data": "parquet",
    "videos/observation.rgb.zed_link_camera_0": "mp4",
    "videos/observation.depth_linear.zed_link_camera_0": "mp4",
}


def fetch(group, member, headers):
    target = HERE / "raw" / group / member
    if target.is_file() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(target.suffix + ".part")
    url = f"https://huggingface.co/datasets/behavior-1k/2026-challenge-{group}/resolve/{REVISIONS[group]}/{member}"
    with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with pending.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=2**20):
                stream.write(chunk)
        expected_bytes = response.headers.get("content-length")
        if expected_bytes is not None and pending.stat().st_size != int(expected_bytes):
            raise OSError(f"Incomplete transfer for {member}")
    pending.rename(target)
    print(f"{group}/{member} {target.stat().st_size} bytes", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", type=int)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--skip-episodes", type=int, default=0)
    parser.add_argument("--stage", choices=("metadata", "raw", "all"), default="all")
    args = parser.parse_args()
    if args.episodes < 1 or args.skip_episodes < 0:
        parser.error("--episodes must be positive and --skip-episodes nonnegative")
    token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    headers = {"Authorization": f"Bearer {token}"}
    downloads = set()
    for task in sorted(set(args.tasks)):
        chunk = f"chunk-{task:03d}"
        index = fetch("demos", f"meta/episodes/{chunk}/file-000.parquet", headers)
        ordered = pd.read_parquet(index).sort_values("episode_index")
        episodes = ordered.iloc[args.skip_episodes:args.skip_episodes + args.episodes]
        if len(episodes) != args.episodes:
            raise ValueError(f"Task {task:04d} has only {len(episodes)} episodes in {index}")
        print(f"task {task:04d}: episode_index/raw_episode_id "
              f"{list(zip(episodes.episode_index, episodes.raw_episode_id))}", flush=True)
        if args.stage == "metadata":
            continue
        for episode in episodes.itertuples():
            downloads.add(("rawdata", f"task-{task:04d}/episode_{int(episode.raw_episode_id):08d}.hdf5"))
            downloads.add(("demos", episode.annotation_path))
        if args.stage == "all":
            for key, suffix in SOURCES.items():
                for index in sorted(set(episodes[f"{key}/file_index"])):
                    downloads.add(("demos", f"{key}/{chunk}/file-{int(index):03d}.{suffix}"))
    with ThreadPoolExecutor(max_workers=4) as workers:
        futures = [workers.submit(fetch, group, member, headers) for group, member in sorted(downloads)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
