#!/bin/bash
# score_bok_det.py select on a detector table (primary detector variant). usage: SRC=<tables/x> OUT=<tables/y> sbatch detsel.sbatch
#SBATCH --account=uh
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=bok_detsel
set -euo pipefail
unset APPTAINER_BIND SINGULARITY_BIND
V=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2; S=$V/bestofk/score
module load tools/Singularity/latest >/dev/null 2>&1 || true
source $V/encoder/env.sh; cd /tmp
apptainer exec --bind /mnt/lustre/koa/scratch/lmoroz:/mnt/lustre/koa/scratch/lmoroz "${ENCODER_APPTAINER_ARGS[@]}" "$ENCODER_SIF" \
    "$ENCODER_PYTHON" -B $S/score_bok_det.py select --table "$S/${SRC:?}" --out "$S/${OUT:?}"
