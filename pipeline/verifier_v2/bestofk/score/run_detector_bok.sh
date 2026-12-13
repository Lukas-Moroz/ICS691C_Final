#!/bin/bash
# COPY of rollout_eval/run_detector.sh (2026-12-07): only CACHE/OUT_TABLE defaults and the rw bind point to bestofk/score; detector code unchanged.
# GPU (or CPU test) detector pass over a rollout table and construction of the detector-crop table.
#   DEVICE=cuda|cpu  TABLE=tables/oracle_v1  [LIMIT=N frames]  RUN_DIR=<new dir>  [OUT_TABLE=tables/detector_v1] bash run_detector.sh
# Output: detections/<table-name> (resumable cache), $OUT_TABLE (default tables/detector_<table-name suffix>), logs in $RUN_DIR.
set -euo pipefail
unset APPTAINER_BIND SINGULARITY_BIND
E_=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout_eval
G=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/grounding
SCRATCH_ROOT=/mnt/lustre/koa/scratch/lmoroz
: "${RUN_DIR:?set RUN_DIR}"; : "${TABLE:?set TABLE (dir with samples.parquet)}"
DEVICE=${DEVICE:-cuda}; LIMIT=${LIMIT:-0}
TABLE=$(realpath "$TABLE"); NAME=$(basename "$TABLE")
S_=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/score; CACHE=${CACHE:-$S_/detections/$NAME}; OUT_TABLE=${OUT_TABLE:-$S_/tables/detector_$NAME}
if [[ $DEVICE == cuda ]]; then BATCH=${BATCH:-8}; WORKERS=${WORKERS:-6}; THREADS=${THREADS:-2}; else BATCH=${BATCH:-2}; WORKERS=${WORKERS:-1}; THREADS=${THREADS:-6}; fi
[[ ! -e "$RUN_DIR" ]] || { echo "RUN_DIR exists: $RUN_DIR" >&2; exit 2; }
source "$G/env.sh"; grounding_check
command -v apptainer >/dev/null 2>&1 || module load tools/Singularity/latest
mkdir -p "$RUN_DIR"/{home,code,logs} "$CACHE"
cp "$E_"/run_detector.sh "$E_"/detect_jpeg.py "$E_"/make_detector_table.py "$RUN_DIR/code/" 2>/dev/null || true
cp "$G"/{gcommon,detector,detect_frames,croprule}.py "$G/dev_sample/eval/summary.json" "$RUN_DIR/code/" 2>/dev/null || true
( cd "$RUN_DIR/code" && sha256sum ./* ) > "$RUN_DIR/code.sha256"; sha256sum "$TABLE/samples.parquet" > "$RUN_DIR/table.sha256"
JOBTMP=$(mktemp -d /tmp/vroll_det_XXXXXX); trap 'rm -rf "$JOBTMP"' EXIT
CARGS=(--home "$RUN_DIR/home" --bind "$SCRATCH_ROOT:$SCRATCH_ROOT:ro" --bind "$S_:$S_:rw" --bind "$RUN_DIR:$RUN_DIR:rw"
       "${GROUNDING_APPTAINER_ARGS[@]}" --bind "$JOBTMP:$JOBTMP:rw" --env "TMPDIR=$JOBTMP" --env PYTHONHASHSEED=0 --env "OMP_NUM_THREADS=$THREADS" --pwd "$E_")
[[ $DEVICE == cuda ]] && { CARGS=(--nv "${CARGS[@]}"); [[ -n ${CUDA_VISIBLE_DEVICES:-} ]] && CARGS+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"); nvidia-smi > "$RUN_DIR/nvidia-smi.txt" 2>&1 || true; }
run_py() { apptainer exec "${CARGS[@]}" "$GROUNDING_SIF" "$GROUNDING_PYTHON" -Bu "$@"; }
echo "[$(date -u '+%F %T')] detect DEVICE=$DEVICE TABLE=$TABLE CACHE=$CACHE LIMIT=$LIMIT host=$(hostname) job=${SLURM_JOB_ID:-none}"
LIM=(); [[ $LIMIT -gt 0 ]] && LIM=(--limit-frames "$LIMIT")
run_py "$E_/detect_jpeg.py" --samples "$TABLE/samples.parquet" --out "$CACHE" --snapshot "$DETECTOR_SNAPSHOT" --device "$DEVICE" \
    --batch "$BATCH" --workers "$WORKERS" --threads "$THREADS" "${LIM[@]}" 2>&1 | { grep -v -i warn || true; } | tee -a "$RUN_DIR/logs/detect.log"
[[ -f "$CACHE/DONE.json" ]] || { echo "detection incomplete (partial cache kept; rerun to resume)" >&2; exit 4; }
ALLOW=(); [[ $LIMIT -gt 0 ]] && ALLOW=(--allow-missing)
run_py "$E_/make_detector_table.py" --samples "$TABLE" --cache "$CACHE" --out "$OUT_TABLE" "${ALLOW[@]}" 2>&1 | { grep -v -i warn || true; } | tee -a "$RUN_DIR/logs/make_table.log"
echo "[$(date -u '+%F %T')] done -> $OUT_TABLE"
