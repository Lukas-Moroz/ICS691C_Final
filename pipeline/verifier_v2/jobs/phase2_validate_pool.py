"""Reject reserved tasks and inconsistent episode splits at model ingress."""
import sys
from pathlib import Path

import pandas as pd

RESERVED = frozenset({11, 23, 52, 76, 79, 82, 83, 84, 85, 86, 87, 88, 89, 96})
path, kind = Path(sys.argv[1]), sys.argv[2]
columns = ["sample_id", "task_id", "episode_id", "split", "label", "predicate"]
samples = pd.read_parquet(path, columns=columns)
assert not samples.empty and samples.sample_id.is_unique, path
assert samples.task_id.between(0, 99).all(), path
assert not samples.task_id.isin(RESERVED).any(), (path, "reserved task in model input")
assert samples.split.isin(["train", "val", "test_episode"]).all(), path
assert samples.label.isin([-1, 0, 1]).all(), path
assert samples.groupby(["task_id", "episode_id"]).split.nunique().eq(1).all(), path
if kind == "open_repair":
    assert set(samples.task_id) == {2, 3, 8, 12, 14, 17, 24, 25, 33, 40, 41, 43, 45, 46, 47, 48,
                                   49, 50, 51, 62, 64, 67, 70, 72, 91, 95}, path
    assert set(samples.predicate) == {"open"} and samples.label.isin([0, 1]).all()
    extra = pd.read_parquet(path.with_name("samples_extra.parquet"),
                            columns=["sample_id", "raw_row", "frame_in_episode", "label_raw"])
    aligned = samples.merge(extra, on="sample_id", validate="one_to_one")
    assert len(aligned) == len(samples) == len(extra)
    assert aligned.raw_row.eq((aligned.frame_in_episode - 2).clip(lower=0)).all()
    assert aligned.label.eq(aligned.label_raw).all()
print(path, len(samples), "rows", samples.task_id.nunique(), "development tasks")
