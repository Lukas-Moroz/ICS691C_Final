# Full pipeline (cluster tier)

This folder holds the code that produced every frozen input in `data/frozen/`. It ran on the University of Hawaiʻi
KOA cluster (Slurm) inside the BEHAVIOR-1K / OmniGibson Apptainer container. The files keep their original
`verifier_v2/` layout so their relative imports resolve. Most scripts set the project root with an absolute KOA path
(`V=/mnt/lustre/koa/scratch/...`); change that one variable to run them elsewhere.

Running this tier needs the BEHAVIOR-1K demonstration dataset, the OmniGibson simulator, the openpi-comet π0.5
checkpoint and GPUs that Isaac Sim supports. It took several hundred GPU-hours, mostly policy rollouts (one
long-horizon episode can take more than two hours). To check the reported numbers without that setup, use
`scripts/reproduce.sh`, which starts from the frozen per-episode outputs of stage 7.

`PROVENANCE.tsv` lists every file with its source path in the project's working repository and its SHA-256 at copy
time. Three analysis files differ from that checksum by one change only: an environment variable can override the
cluster root (`BOK_ROOT`) and output folders (`BOK_RESULTS`, `BOK_PAPER`). With the variables unset they behave
exactly as before. The files are `bestofk/final/code/bok_analysis.py`, `bestofk/final/code/bok_kcurve.py` and
`bestofk/final/final_report.py`.

## Stages

| # | Stage | Main entry points (under `verifier_v2/`) | Output |
|---|---|---|---|
| 1 | **Labels from demonstrations.** Replay each demonstration's recorded simulator state and evaluate BDDL predicates per frame. Align state row f−2 to camera frame f. Project the objects' 3D boxes into the head camera to get crops, and flag occluded or not-visible rows. | `bestofk/labels/fetch_build.sbatch` → `fetch_here.py`, `build_latest.py` (uses `data_relational/build_inside.py`, `expand_inside.py`, `data/scripts/common.py`), `assemble_new.py`, `endcheck2.py`; 32-task pool: `all_tasks_checkpoint_20261203/prepare_joint.py` | label tables `samples.parquet` (frozen copies in `data/frozen/`) |
| 2 | **SigLIP features.** Frozen image embedding of every crop, plus a text embedding per query sentence ("the apple is inside the lunch box"). | `overnight/so400m.sh`, `overnight/base.sh` → `model/extract_features.py`; checkpoint pins in `encoder/` | `features.pt` (not included: several GB) |
| 3 | **Classifier.** Grid search over 20 head configurations with leave-one-task-out CV on 32 tasks, then a refit of the selected configuration on all 56 training tasks, plus one decision threshold per predicate from 10 task-grouped folds. | `jobs/dataset_loto.sbatch` → `model/experiments/v3_joint/loto_v3.py run`, then `jobs/phase2_joint_report.py` (selection) (results in `data/frozen/all_tasks_checkpoint_20261203/*/loto/strict.json`); `bestofk/fit_plus.py` (`fit_plus.sbatch`); model code `model/train.py` | `classifier.pt`, `thresholds.json`, `oof.parquet` (in `data/frozen/bestofk/classifier_plus_*`) |
| 4 | **Policy rollouts.** Run the openpi-comet π0.5 checkpoint `pi05-b1kpt50-cs32` in the challenge evaluation harness on public test instances 301–320, logging head-camera frames, object poses and the evaluator score. | `rollout/shadow_multi.sbatch` → `run_shadow.sh`, `serve_shadow.sh`, `shadow_eval.py`, `shadow_logger.py` | per-episode `json/*.json` (evaluator q) and `shadow/*/meta.json` (in `data/frozen/rollout/runs/`), videos (not included) |
| 5 | **Rollout crop tables.** Build (frame, goal atom) rows with crops projected from logged simulator poses, then extract SigLIP features. | `bestofk/score/build_tables.sbatch` → `build_bok_tables.py` (uses `rollout_eval/build_tables.py`, `rolllib.py`); `bestofk/score/extract.sbatch` → `rollout_eval/extract_features_jpeg.py` | rollout tables and features (not included) |
| 6 | **Detector crops (challenge-legal).** OWLv2 proposes a box per object noun, and the crop and visibility come from those boxes, not from simulator poses. τ = 0.01 was chosen on demonstration frames before any rollout (`grounding/SELECTION_RULE.md`, `grounding/DETECTOR.json`). | `bestofk/score/detect_bok.sbatch` → `run_detector_bok.sh` (uses `grounding/detect_frames.py`, `detector.py`, `croprule.py`); `detsel.sbatch`, `detsweep.sbatch` | detector tables (not included) |
| 7 | **Selection, controls and analysis.** Per-frame atom calls → start and end calls per atom → estimated q per attempt → pick the best of K. Image-free controls, bootstrap CIs, the K-curve, and report tables and figures. | `bestofk/final/run_final.sh` with `STAGE=oracle`, then `det`, then `analysis` → `bestofk/final/code/*.py`, `bestofk/final/final_report.py` | `scored/` (in `data/frozen/bestofk/final/scored/`), result tables (in `results/frozen/`) |

`bestofk/DESIGN.md` is the decision log of the best-of-K study. It records what was fixed before the rollouts (score,
arms, primary encoder, pre-registered frame rule, τ = 0.01) and what was decided afterwards. `bestofk/ONE_PAGER.md`
is a summary of the study as of the results freeze.

## Software

The container ran Python 3.11 with PyTorch 2.7.0 (CUDA 12.8) and Transformers 4.53.2. `requirements-cluster.txt` lists
the versions of the packages these scripts import. Model checkpoints are pinned by Hugging Face revision:
`google/siglip-so400m-patch14-384` at `9fdffc58afc957d1a03a25b10dba0329ab15c2a3`, `google/siglip-base-patch16-384` at
`41aec1c83b32e0a6fca20ad88ba058aa5b5ea394`, and `google/owlv2-base-patch16-ensemble` at
`cfd3195ba4ea9592eec887ded089f4c08eff231d`.
