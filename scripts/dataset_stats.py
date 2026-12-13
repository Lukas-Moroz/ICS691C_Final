"""Training-data statistics for the deployed classifier, recomputed from the frozen label tables.

Inputs (frozen copies of the two label tables the deployed classifier was fitted on; their sha256 must match the
`samples_sha256` recorded in classifier.json):
    data/frozen/all_tasks_checkpoint_20261203/pool/samples.parquet   32-task development pool
    data/frozen/bestofk/inside_new/pool/samples.parquet              `inside` labels for further development tasks
Applies the same row filter as the training code (pipeline/verifier_v2/model/experiments/v3_joint/loto_v3.py,
`load_data`): split in {train, val}, label >= 0, and neither `near_occluder` nor `not_visible` flagged. The result
must equal the training rows recorded in classifier.json (1,263,233 rows, 354,187 positives).

Writes <out>/training_data.md, <out>/training_data.csv, <out>/training_data.tex.
usage: python scripts/dataset_stats.py --out outputs/dataset
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ["all_tasks_checkpoint_20261203/pool/samples.parquet", "bestofk/inside_new/pool/samples.parquet"]
EXCLUDE = {"near_occluder", "not_visible"}
RESERVED = {11, 23, 52, 76, 79, 82, 83, 84, 85, 86, 87, 88, 89, 96}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/frozen"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cls = json.loads((root / "bestofk/classifier_plus_so400m/classifier.json").read_text())

    dfs = []
    for k, rel in enumerate(TABLES):
        p = root / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == cls["samples_sha256"][k], f"{rel}: sha256 mismatch"
        dfs.append(pd.read_parquet(p).assign(source=k))
    df = pd.concat(dfs, ignore_index=True)
    flags = df["flags"].fillna("").str.replace("|", ",", regex=False).str.split(",")
    excluded = flags.apply(lambda f: bool(EXCLUDE & set(f)))
    held = set(df.loc[df.split == "test_heldout_task", "task_id"])
    pool = df.split.isin(["train", "val"]) & ~df.task_id.isin(held)
    use = pool & (df.label >= 0) & ~excluded
    u = df[use]

    # must reproduce the training set recorded with the deployed classifier
    assert len(u) == cls["train_rows"] == cls["refit"]["train_rows"], (len(u), cls["train_rows"])
    assert int(u.label.sum()) == cls["refit"]["train_pos"]
    assert u.predicate.value_counts().to_dict() == cls["rows_by_predicate"]
    assert sorted(int(t) for t in u.task_id.unique()) == cls["tasks"]
    assert not set(cls["tasks"]) & RESERVED

    per = (u.groupby("predicate")
           .apply(lambda g: pd.Series({"tasks": g.task_id.nunique(),
                                       "demonstrations": g.groupby(["task_id", "episode_id"]).ngroups,
                                       "rows": len(g), "positives": int(g.label.sum())}), include_groups=False)
           .astype(int).reset_index())
    per["positive_share"] = (per.positives / per.rows).round(3)
    tot = {"tasks": u.task_id.nunique(), "demonstrations": u.groupby(["task_id", "episode_id"]).ngroups,
           "frames": u.groupby(["task_id", "episode_id", "frame"]).ngroups, "rows": len(u),
           "positives": int(u.label.sum()), "house_scenes": u.scene.nunique(),
           "excluded_occluded_or_not_visible": int((pool & excluded).sum()),
           "excluded_unlabelled": int((pool & (df.label < 0) & ~excluded).sum()),
           "not_in_training_split": int((~pool).sum())}
    per.to_csv(out / "training_data.csv", index=False)
    md = ["# Classifier training data (frozen; equals classifier.json)", "",
          f"- {tot['rows']:,} labelled (crop, atom) rows, {tot['positives']:,} positive "
          f"({tot['positives'] / tot['rows']:.1%}); class-weighted loss with pos_weight "
          f"{cls['refit']['pos_weight']:.3f}.",
          f"- {tot['demonstrations']:,} human teleoperated demonstrations of {tot['tasks']} BEHAVIOR-1K tasks in "
          f"{tot['house_scenes']} house scenes; {tot['frames']:,} distinct head-camera frames.",
          f"- Dropped before training: {tot['excluded_occluded_or_not_visible']:,} rows flagged occluded or not "
          f"visible, {tot['excluded_unlabelled']:,} unlabelled rows; {tot['not_in_training_split']:,} rows of "
          "held-out demonstration episodes (an earlier protocol's test split) are not used.",
          f"- The 14 reserved tasks {sorted(RESERVED)} are absent.", "",
          "| Predicate | Tasks | Demonstrations | Rows | Positives | Positive share |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r.predicate} | {r.tasks} | {r.demonstrations} | {r.rows:,} | {r.positives:,} | {r.positive_share:.3f} |"
           for r in per.itertuples()]
    md += [f"| **all** | {tot['tasks']} | {tot['demonstrations']} | {tot['rows']:,} | {tot['positives']:,} | "
           f"{tot['positives'] / tot['rows']:.3f} |"]
    (out / "training_data.md").write_text("\n".join(md) + "\n")
    tex = [r"\begin{tabular}{lrrrrr}", r"\toprule",
           r"Predicate & Tasks & Demos & Rows & Positives & Pos.\ share \\", r"\midrule"]
    tex += [f"\\texttt{{{r.predicate.replace('_', chr(92) + '_')}}} & {r.tasks} & {r.demonstrations} & "
            f"{r.rows:,} & {r.positives:,} & {r.positive_share:.2f} \\\\" for r in per.itertuples()]
    tex += [r"\midrule", f"All & {tot['tasks']} & {tot['demonstrations']} & {tot['rows']:,} & {tot['positives']:,} & "
            f"{tot['positives'] / tot['rows']:.2f} \\\\", r"\bottomrule", r"\end{tabular}"]
    (out / "training_data.tex").write_text("\n".join(tex) + "\n")
    (out / "training_data.json").write_text(json.dumps(tot, indent=1) + "\n")
    print(f"{tot['rows']:,} rows, {tot['positives']:,} positive, {tot['demonstrations']} demonstrations, "
          f"{tot['tasks']} tasks, {tot['frames']:,} frames (matches classifier.json)")


if __name__ == "__main__":
    main()
