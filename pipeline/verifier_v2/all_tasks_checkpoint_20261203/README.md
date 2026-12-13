# All-task classifier expansion checkpoint

The checkpoint contains 1,366,965 aligned samples from 609 original demonstrations across 32 development tasks. It covers eight predicates. OPEN accounts for 1,077,861 samples. The pool combines 25 completed OPEN v3 tasks, the existing INSIDE and ONTOP dataset lineages, eight new state batches, and the first task-80 INSIDE replay. The full task inventory covers 100 tasks and 20,000 demonstrations. The checkpoint has zero rows from 54 additional development tasks, and 14 tasks are reserved for final evaluation. Most sampled tasks contribute at most 20 demonstrations per batch. [Per-task coverage](task_coverage.csv) · [Per-predicate coverage](predicate_coverage.csv) · [Component manifest](components.tsv)

From the predicate_classifier directory on the KOA login node, run:

```bash
bash verifier_v2/all_tasks_checkpoint_20261203/submit.sh
```

This queues frozen SigLIP base and so400m extraction and their respective leave-one-task-out comparison jobs. Both encoders see the same pool. The earlier smaller run measured about 5 GPU-h per million rows for base and 28 GPU-h for so400m. That implies about 7 and 38 GPU-h here, plus startup and scheduling. The CPU comparison is resumable and may take multiple days. The launcher passed a scheduler mock and its `--check` mode validates the input checksums without Slurm. There has been no live submission from this environment.

## Reproduction

- The untouched OPEN v3 assembler files are copied from `../overnight/open_v3/scripts/`. The input symlinks in `open25/work/` select the 25 complete candidate/depth pairs and the original task metadata. Run `scripts/assemble_v3.py` from `open25/` via `../jobs/behavior_cpu.sh` with the checkpoint directory as the writable root. [Assembly log](open25_assembly_retry.log) · [Input task IDs](open25_tasks.txt)
- From this directory, using the installed behavior environment, run `prepare_joint.py sheet`, then `../jobs/phase2_sheet.py open25_sheet_input.parquet open25_contact.png state`, and `prepare_joint.py manifest`. The existing merge command is `../jobs/phase2_merge.py "$PWD/pool" "$PWD/components.tsv"`. The original labels are checked against each source sidecar, with frames before 2 excluded so every retained row satisfies raw row = frame − 2. Existing episode splits are checked against the legacy data. Rebuild in a fresh directory. [Design](DESIGN.md) · [Merge log](joint_merge.log)
- The merged table passed the existing model loader and the development-pool validator. `audit_pool.py` checked the referenced 122 video files and generated coverage tables. [Input check](model_input_check.log) · [Pool audit](pool_audit.log) · [Checksums](pool.sha256) · [Git base](git_revision.txt) · [Code checksums](joint_code.sha256)

## Remaining data

The full OPEN v3 comparison awaits task 33's recording-matched cabinet USD. For immediate expansion into uncovered tasks, the existing first-episode hash preflight identifies tasks 81, 90, 94, 97 and 98 with concrete spatial pairs and matching installed assets. Each still needs media staging, live replay and crop validation. Tasks 90 and 94 have two and four pairs, respectively, and are suitable for the next one-episode checks. Use the existing replay proof workflow. Particle and other unsupported labels remain tracked in the 100-task inventory. [Task 33 asset check](../jobs/STATUS_2026-12-02.md#task-33-archive-check) · [Replay preflight](../coverage/replay_preflight.json) · [Replay workflow](../jobs/PHASE2_RUNBOOK.md)

The exact existing raw replay request and asset preflight also passed locally for task 90 episode 00900010 and task 94 episode 00940020. Published RGB/depth staging and live replay remain pending. [Raw replay checks](spatial_preflight/results.log)

## CPU smoke

The first 66-crop CPU attempt terminated during feature extraction. The separate six-crop retry extracted real base SigLIP embeddings on tasks 70 and 80. It uses one row per class for available OPEN and INSIDE queries. This is a pipeline test on original crops. [Row selection](smoke_small/select_rows.py) · [Feature extraction](smoke_small/extract.log)

Both CPU leave-one-task-out folds completed for the two smoke head configurations and wrote four out-of-fold prediction files. The 32-task model comparison still needs the KOA queue. [CPU fold log](smoke_small/loto.log)
