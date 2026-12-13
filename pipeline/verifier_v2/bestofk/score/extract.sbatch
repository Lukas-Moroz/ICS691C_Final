#!/bin/bash
# SigLIP features for a best-of-K rollout table (JPEG head frames), visible rows only, with the UNCHANGED
# rollout_eval/extract_features_jpeg.py. usage: ENC=base|so400m DEVICE=cpu|cuda TABLE=<tables/x> sbatch [partition args] extract.sbatch
#SBATCH --job-name=bok_extract
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/score/logs/extract_%j.out
unset APPTAINER_BIND SINGULARITY_BIND
set -euo pipefail
V=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2
S=$V/bestofk/score
: "${ENC:?}" "${DEVICE:?}" "${TABLE:?}"
case $ENC in
  base) EJ=$V/encoder/ENCODER.json; BATCH=8 ;;
  so400m) EJ=$V/model/experiments/spatial/encoders/so400m/ENCODER.json; BATCH=8 ;;
esac
[ "$DEVICE" = cuda ] && BATCH=32
FR=$S/features/$ENC
mkdir -p "$FR"
module load tools/Singularity/latest >/dev/null 2>&1 || true
source $V/encoder/env.sh
JOBTMP=$(mktemp -d /tmp/bok_ext_XXXXXX); trap 'rm -rf "$JOBTMP"' EXIT
NV=(); [ "$DEVICE" = cuda ] && NV=(--nv)
echo "[$(date -u '+%F %T')] ENC=$ENC DEVICE=$DEVICE TABLE=$TABLE host=$(hostname) job=$SLURM_JOB_ID"
cd /tmp
apptainer exec "${NV[@]}" --bind /mnt/lustre/koa/scratch/lmoroz:/mnt/lustre/koa/scratch/lmoroz:ro --bind "$FR:$FR:rw" \
    --bind "$JOBTMP:$JOBTMP:rw" "${ENCODER_APPTAINER_ARGS[@]}" --env "TMPDIR=$JOBTMP" --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    --env PYTHONHASHSEED=0 --env OMP_NUM_THREADS=14 --env "HF_HOME=$JOBTMP/hf" \
    "$ENCODER_SIF" "$ENCODER_PYTHON" -Bu $V/rollout_eval/extract_features_jpeg.py --samples "$S/$TABLE/samples.parquet" \
    --encoder-json "$EJ" --feature-root "$FR" --device "$DEVICE" --batch-size $BATCH --workers 4 --num-threads 14
echo "[$(date -u '+%F %T')] done"
