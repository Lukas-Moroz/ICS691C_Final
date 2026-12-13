#!/bin/bash
#SBATCH --partition=shared,kill-shared
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --job-name=bestofk_fitplus
# Primary best-of-K classifier (fit_plus.py): 32-task pool + new INSIDE tables (inside_new/pool), one encoder.
# Usage: sbatch fit_plus.sbatch <base|so400m>   (submit after inside_new/<enc> feature extraction)
set -euo pipefail
unset APPTAINER_BIND SINGULARITY_BIND
V=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2
C=$V/all_tasks_checkpoint_20261203
N=$V/bestofk/inside_new
enc=$1
out=$V/bestofk/classifier_plus_$enc
feats=( "$N/$enc"/features/*/features.pt )
[ ${#feats[@]} -eq 1 ] && [ -f "${feats[0]}" ] || { echo "need exactly one $N/$enc/features/*/features.pt"; exit 2; }
mkdir -p "$out"
source "$V/encoder/env.sh"
encoder_check
command -v apptainer >/dev/null || module load tools/Singularity/latest
apptainer exec --writable-tmpfs --bind "$V:$V:ro" --bind "$out:$out:rw" \
    "${ENCODER_APPTAINER_ARGS[@]}" --env PYTHONHASHSEED=0 --env OMP_NUM_THREADS=6 \
    "$ENCODER_SIF" "$ENCODER_PYTHON" -Bu "$V/bestofk/fit_plus.py" \
    --source "$C/$enc/features/739106871dbcc659/features.pt::$C/pool/samples.parquet" \
    --source "${feats[0]}::$N/pool/samples.parquet" \
    --loto "$C/$enc/loto" --out "$out" --folds 10 --threads 6
