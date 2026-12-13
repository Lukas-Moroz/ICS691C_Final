# Data

## Sources

- **Training data: BEHAVIOR-1K demonstrations.** Human teleoperated demonstrations from the 2025 BEHAVIOR
  Challenge dataset, with recorded simulator state for every step. Each frame is labelled by evaluating BDDL goal
  predicates on that recorded state, so no manual annotation is needed. The deployed classifier was trained on
  **1,263,233 labelled (crop, atom) rows from 795 demonstrations of 56 tasks** (735,780 distinct head-camera frames,
  28.0% positive). Of the 8 predicates, `open` has 893,351 rows, `inside` 165,817 and `toggled_on` 77,144.
  `python scripts/dataset_stats.py` recomputes these counts from the frozen label tables. 14 tasks are reserved and
  never used.
- **Test data: policy rollouts.** 344 episodes of the openpi-comet π0.5 policy (`pi05-b1kpt50-cs32`) on six of those
  tasks, run on the challenge's public test instances 301–320 (each instance is a new object arrangement in that
  task's house). There are 3 attempts per instance, plus a 4th for lunch box and trash and 4 extra radio episodes.
  The challenge evaluator's partial-progress score q of each episode is the ground truth. Rollouts are never used to
  train the classifier or set its thresholds.

The demonstrations, rollout videos, crops, SigLIP features and container images add up to hundreds of gigabytes, so
they stay on the cluster. This folder holds the small frozen files needed to regenerate every reported number.

## `frozen/` (inputs of `scripts/reproduce.sh`)

The layout mirrors the cluster's `verifier_v2/` folder, so the analysis code runs unchanged with `BOK_ROOT=data/frozen`.

| Path | What it is | Produced by (see `pipeline/README.md`) |
|---|---|---|
| `bestofk/final/scored/` | Per-episode estimated and true q (`episodes.parquet`) and per-atom start and end calls (`atoms.parquet`) for every selector and crop source: `oracle_*` = simulator-pose crops, `det*` = OWLv2 crops; `_opt` = option-aware rescoring | stage 7 |
| `rollout/runs/<run>/json/<episode>.json` | Challenge evaluator output per episode (q score, success, steps) | stage 4 |
| `rollout/runs/<run>/shadow/<episode>/meta.json` | Episode metadata: task, instance, start time, BDDL goal options and atoms | stage 4 |
| `bestofk/classifier_plus_so400m/` | Deployed classifier (primary): `classifier.pt` (weights + configuration), `classifier.json` (training rows, tasks, input checksums), `thresholds.json` (per-predicate thresholds), `oof.parquet` (out-of-task predictions on demonstration rows) | stage 3 |
| `bestofk/classifier_plus_base/` | The same for the secondary SigLIP base encoder (without `oof.parquet`) | stage 3 |
| `all_tasks_checkpoint_20261203/{so400m,base}/loto/strict.json` | Grid-search results: 20 configurations × 32 leave-one-task-out folds per encoder, with the selected configuration | stage 3 |
| `all_tasks_checkpoint_20261203/pool/samples.parquet` | Label table of the 32-task development pool (one row per frame × goal atom: task, episode, frame, crop box, predicate, query text, label, flags, split) | stage 1 |
| `bestofk/inside_new/pool/samples.parquet` | Label table adding `inside` labels for further development tasks | stage 1 |

The two label tables are byte-identical to the ones the classifier was fitted on. `dataset_stats.py` checks their
SHA-256 against `classifier.json`. They reference video files on the cluster, so the crops themselves are not
included.
