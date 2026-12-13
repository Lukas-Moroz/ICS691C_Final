"""Prepare a checkpoint manifest from the pinned development label batches."""
import csv
from pathlib import Path
import sys

import pandas as pd

root = Path(__file__).resolve().parent
verifier = root.parent
out = root / "components.tsv"
state = verifier / "jobs/phase2_work/state"
task80 = verifier / "jobs/phase2_work/relational/proof/task80_ep00800010/build"
open_work = root / "open25/work"
state_batches = (
    ("frozen", 47), ("frozen", 70), ("toggled_on", 0), ("toggled_on", 30),
    ("toggled_on", 66), ("toggled_on", 70), ("toggled_on", 77), ("toggled_on", 92),
)


def prepare_sheet_input():
    """Choose one task-14 episode with both labels for an RGB spot check."""
    rows = pd.read_parquet(open_work / "samples_v3.parquet", filters=[("task_id", "=", 14)])
    rows = rows[~rows["flags"].str.contains(r"\b(?:not_visible|near_occluder)\b")]
    extra = pd.read_parquet(open_work / "samples_extra.parquet", columns=["sample_id", "role"])
    rows = rows.merge(extra, on="sample_id", validate="one_to_one")
    target = rows[rows.role.eq("target")]
    episodes = target.groupby("episode_id").label.nunique()
    episode = episodes[episodes.eq(2)].index.min()
    assert pd.notna(episode)
    target[target.episode_id.eq(episode)].to_parquet(root / "open25_sheet_input.parquet", index=False)


def write_manifest():
    entries = [
        ("open25", open_work / "samples_v3.parquet", root / "open25_contact.png", "label_raw"),
        ("inside_v2", verifier / "train_sets/inside_v2_truth/samples.parquet",
         verifier / "data_relational/inside_v2_sample_crops.png", "label_geometry"),
        ("ontop_v2", verifier / "data_relational/ontop_v2/samples.parquet",
         verifier / "data_relational/ontop_v2/crop_sheet.png", "label_replay"),
        ("replay80", task80 / "samples.parquet", task80 / "contact.png", "label_replay"),
    ]
    assert (task80 / "READY").is_file()
    for predicate, task in state_batches:
        batch = state / "batch" / predicate / str(task)
        proof_dir = state / "proof" / predicate / str(task)
        assert (batch / "READY").is_file() and (proof_dir / "READY").is_file()
        episodes = sorted(batch.glob("*/READY"))
        assert len(episodes) == 20, batch
        entries.extend(
            (f"{predicate}_{task}_{ready.parent.name}", ready.with_name("samples.parquet"),
             proof_dir / "contact.png", "label_state")
            for ready in episodes
        )
    assert all(
        path.is_file() and path.stat().st_size
        for _, samples, proof, _ in entries
        for path in (samples, samples.with_name("samples_extra.parquet"), proof)
    )
    with out.open("x", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("component", "samples", "sidecar", "proof", "truth_column"))
        writer.writerows(
            (name, samples, samples.with_name("samples_extra.parquet"), proof, truth)
            for name, samples, proof, truth in entries
        )


if __name__ == "__main__":
    assert (open_work / "READY").is_file()
    {"sheet": prepare_sheet_input, "manifest": write_manifest}[sys.argv[1]]()
