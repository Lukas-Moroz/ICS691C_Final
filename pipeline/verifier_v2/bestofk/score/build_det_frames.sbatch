#!/bin/bash
#SBATCH --account=uh
#SBATCH --partition=shared
#SBATCH --cpus-per-task=18
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --job-name=bok_detframes
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/score/logs/detframes_%j.out
unset APPTAINER_BIND SINGULARITY_BIND
V=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2
S=$V/bestofk/score
module load tools/Singularity/latest >/dev/null 2>&1
source $V/encoder/env.sh
cd /tmp
apptainer exec --bind /mnt/lustre/koa/scratch/lmoroz:/mnt/lustre/koa/scratch/lmoroz "${ENCODER_APPTAINER_ARGS[@]}" \
    --env OMP_NUM_THREADS=1 "$ENCODER_SIF" "$ENCODER_PYTHON" -B $S/build_det_frames.py --out $S/tables/${TABLE:?set TABLE} --procs 16 ${ONLY:+--only $ONLY}
