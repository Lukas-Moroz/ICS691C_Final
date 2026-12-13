#!/bin/bash
# OWLv2 detector pass (unchanged rollout_eval/detect_jpeg.py + make_detector_table.py via run_detector_bok.sh) over a
# best-of-K frame table. usage: TABLE=<dir> sbatch detect_bok.sbatch. Resumable (cache chunks); requeue-safe.
#SBATCH --job-name=bok_detect
#SBATCH --account=uh
#SBATCH --partition=gpu,kill-shared
#SBATCH --gres=gpu:1
#SBATCH --constraint=(ampere|turing)&no_mig
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/score/logs/detect_%j.out
unset APPTAINER_BIND SINGULARITY_BIND
set -euo pipefail
S=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/score
export RUN_DIR=$S/logs/runs/detect_${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0} DEVICE=cuda TABLE=${TABLE:?}
exec bash $S/run_detector_bok.sh
