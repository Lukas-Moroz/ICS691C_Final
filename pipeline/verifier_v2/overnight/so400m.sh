#!/bin/bash
# open_v2_so400m: COPY of model/run_pipeline.sh, lines marked CHANGED differ (so400m ENCODER.json, own feature root,
# cuda batch 32 as spatial so400m). Use MODE=extract only. Everything else (decode, crops, extract_features.py, smoke) identical.
# verifier_v2/model/run_pipeline.sh MODE -- runs inside the SIF + encoder overlay. Used by train.sbatch (GPU) and
# directly on the CPU dev node (no sbatch needed for MODE=train).
#
#   MODE=extract : smoke (encoder + heads on DEVICE) -> extract_features (chunked, resumable) into the STABLE
#                  feature dir  model/features/<samples-sha16>[selection]/  (DONE.json when complete)
#   MODE=train   : heads-only smoke on DEVICE -> train -> evaluate, reading the cached features
#   MODE=all     : extract then train
#
# Env inputs (all optional except RUN_DIR):
#   RUN_DIR      per-invocation output dir (created; must not already exist)
#   SAMPLES      samples parquet (default ../data/samples.parquet)
#   DEVICE       cuda | cpu (default cuda)
#   SUBSET       stratified subset size for extraction (0 = all rows; default 0)
#   EXTRACT_ARGS extra extract_features args, e.g. "--stride 2" or "--max-per-split 20000" (safety valves)
#   FEATURE_DIR  override the feature dir (default: derived from SAMPLES sha + selection)
#   EPOCHS       override epochs in config.json
#   BATCH        image batch size (default 64 cuda / 8 cpu); WORKERS decode workers (default 6 cuda / 2 cpu)
#   THREADS      CPU budget (default ${SLURM_CPUS_PER_TASK:-8}); DETERMINISM strict|warn; BOOTSTRAP (default 1000)
#
# The python files + config are COPIED into $RUN_DIR/code at start and executed from there, so edits to the
# working tree between chained jobs cannot change a run (sha256s in $RUN_DIR/code.sha256).
set -euo pipefail

MODE=${1:-${MODE:-all}}
MODEL_DIR=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/model
REPO=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing
SCRATCH_ROOT=/mnt/lustre/koa/scratch/lmoroz
ENCODER_JSON=$MODEL_DIR/experiments/spatial/encoders/so400m/ENCODER.json   # CHANGED (open_v2_so400m): so400m encoder
FEATURE_ROOT=${MODEL_DIR%/model}/overnight/so400m/features
: "${RUN_DIR:?set RUN_DIR}"
case "$MODE" in extract|train|all) ;; *) echo "MODE must be extract|train|all, got '$MODE'" >&2; exit 2 ;; esac
SAMPLES=$(realpath "${SAMPLES:-$MODEL_DIR/../data/samples.parquet}")
DEVICE=${DEVICE:-cuda}
SUBSET=${SUBSET:-0}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-8}}
DETERMINISM=${DETERMINISM:-strict}
BOOTSTRAP=${BOOTSTRAP:-1000}
EXTRACT_ARGS=${EXTRACT_ARGS:-}
if [[ $DEVICE == cuda ]]; then BATCH=${BATCH:-32}; WORKERS=${WORKERS:-6}; else BATCH=${BATCH:-8}; WORKERS=${WORKERS:-2}; fi
MAIN_THREADS=$(( THREADS - WORKERS )); (( MAIN_THREADS >= 1 )) || MAIN_THREADS=1

[[ -r "$SAMPLES" ]] || { echo "samples parquet not found: $SAMPLES" >&2; exit 2; }
[[ ! -e "$RUN_DIR" ]] || { echo "RUN_DIR exists, refusing to overwrite: $RUN_DIR" >&2; exit 2; }
mkdir -p "$RUN_DIR"/{home,tmp,code,logs} "$FEATURE_ROOT"
RUN_DIR=$(realpath "$RUN_DIR")

# shellcheck source=../encoder/env.sh
source "$MODEL_DIR/../encoder/env.sh"
encoder_check
SO400M_SNAPSHOT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['snapshot_path'])" "$ENCODER_JSON")   # CHANGED
[[ -r "$SO400M_SNAPSHOT/model.safetensors" ]] || { echo "missing so400m snapshot $SO400M_SNAPSHOT" >&2; exit 2; }
if ! command -v apptainer >/dev/null 2>&1; then module load tools/Singularity/latest; fi

ts() { date '+%F %T'; }
echo "[$(ts)] run_pipeline MODE=$MODE DEVICE=$DEVICE SAMPLES=$SAMPLES SUBSET=$SUBSET WORKERS=$WORKERS" \
     "THREADS=$THREADS EXTRACT_ARGS='$EXTRACT_ARGS' RUN_DIR=$RUN_DIR host=$(hostname) job=${SLURM_JOB_ID:-none}"

# ---- provenance + frozen code copy (host side)
cp "$MODEL_DIR"/{common,smoke,extract_features,train,evaluate}.py "$MODEL_DIR"/config.json \
   "$MODEL_DIR"/run_pipeline.sh "$MODEL_DIR"/train.sbatch "$RUN_DIR/code/"
cp "$ENCODER_JSON" "$MODEL_DIR/../encoder/env.sh" "$RUN_DIR/code/"
cp "$MODEL_DIR/experiments/open_v2_so400m/pipeline_so400m.sh" "$RUN_DIR/code/"   # CHANGED: record this copy too
( cd "$RUN_DIR/code" && sha256sum ./* ) > "$RUN_DIR/code.sha256"
sha256sum "$SAMPLES" > "$RUN_DIR/samples.sha256"
{ git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --porcelain -- predicate_classifier/verifier_v2 | head -50; } \
    > "$RUN_DIR/git_rev.txt" 2>&1 || true
apptainer --version > "$RUN_DIR/apptainer_version.txt" 2>&1 || true
stat -c '%n %s %Y' "$ENCODER_SIF" > "$RUN_DIR/sif_stat.txt"
env | grep -E '^(SLURM_|CUDA_VISIBLE)' | sort > "$RUN_DIR/slurm_env.txt" || true
printf '%s\n' "MODE=$MODE" "DEVICE=$DEVICE" "SAMPLES=$SAMPLES" "SUBSET=$SUBSET" "EXTRACT_ARGS=$EXTRACT_ARGS" \
    "BATCH=$BATCH" "WORKERS=$WORKERS" "THREADS=$THREADS" "DETERMINISM=$DETERMINISM" "BOOTSTRAP=$BOOTSTRAP" \
    "EPOCHS=${EPOCHS:-config}" > "$RUN_DIR/run_args.txt"
# Short TMPDIR: DataLoader workers pass tensors over AF_UNIX sockets created in TMPDIR, whose path must be
# < 108 bytes ("AF_UNIX path too long" with TMPDIR under RUN_DIR; see runs/_aborted/*_AF_UNIX_tmpdir).
JOBTMP=$(mktemp -d /tmp/vv2_XXXXXX)
SMI_PID=
cleanup() { if [[ -n $SMI_PID ]]; then kill "$SMI_PID" 2>/dev/null || true; fi; rm -rf "$JOBTMP"; }
trap cleanup EXIT
if [[ $DEVICE == cuda ]]; then
    nvidia-smi > "$RUN_DIR/nvidia-smi.txt" 2>&1
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >> "$RUN_DIR/nvidia-smi.txt" 2>&1
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 30 \
        > "$RUN_DIR/logs/nvidia-smi-monitor.csv" 2>&1 &
    SMI_PID=$!
fi

# ---- container prefix: encoder env + offline + determinism; writable = this run dir + feature root only
CODE=$RUN_DIR/code
CARGS=(--home "$RUN_DIR/home"
       --bind "$SCRATCH_ROOT:$SCRATCH_ROOT:ro"
       --bind "$RUN_DIR:$RUN_DIR:rw"
       --bind "$FEATURE_ROOT:$FEATURE_ROOT:rw"
       "${ENCODER_APPTAINER_ARGS[@]}"
       --bind "$JOBTMP:$JOBTMP:rw"
       --env "TMPDIR=$JOBTMP" --env "MPLCONFIGDIR=$RUN_DIR/tmp/mpl"
       --env CUBLAS_WORKSPACE_CONFIG=:4096:8 --env PYTHONHASHSEED=0
       --env "OMP_NUM_THREADS=$MAIN_THREADS" --env "HF_HOME=$RUN_DIR/home/.cache/huggingface"
       --env "ENCODER_SNAPSHOT=$SO400M_SNAPSHOT"
       --pwd "$CODE")
if [[ $DEVICE == cuda ]]; then
    CARGS=(--nv "${CARGS[@]}")
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then CARGS+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"); fi
fi
run_py() { apptainer exec --writable-tmpfs "${CARGS[@]}" "$ENCODER_SIF" "$ENCODER_PYTHON" -Bu "$@"; }

run_py - > "$RUN_DIR/versions.txt" 2>&1 <<'EOF'
import json, os, subprocess, sys
from common import runtime_info
print(json.dumps(runtime_info(), indent=1))
print("HF_HUB_OFFLINE", os.environ.get("HF_HUB_OFFLINE"), "TRANSFORMERS_OFFLINE", os.environ.get("TRANSFORMERS_OFFLINE"),
      "CUBLAS_WORKSPACE_CONFIG", os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
print(subprocess.run([sys.executable, "-m", "pip", "list", "--disable-pip-version-check"], capture_output=True, text=True).stdout)
EOF
echo "[$(ts)] versions recorded ($RUN_DIR/versions.txt)"

SEL_ARGS=(--subset "$SUBSET")
# shellcheck disable=SC2206
SEL_ARGS+=($EXTRACT_ARGS)
if [[ -z ${FEATURE_DIR:-} ]]; then
    FEATURE_DIR=$(run_py extract_features.py --samples "$SAMPLES" --encoder-json "$ENCODER_JSON" \
                  --feature-root "$FEATURE_ROOT" "${SEL_ARGS[@]}" --print-dir | tail -1)
fi
echo "FEATURE_DIR=$FEATURE_DIR" | tee -a "$RUN_DIR/run_args.txt"

# Run a smoke test. If it fails ONLY because an op has no deterministic CUDA implementation (the failure of the
# earlier CNN job 15668818: adaptive_avg_pool2d_backward_cuda under use_deterministic_algorithms(True)), retry once
# with DETERMINISM=warn and keep warn for the rest of this run. The fallback is recorded in DETERMINISM_FALLBACK.txt.
smoke_with_fallback() {  # $1 out subdir, $2 log name, rest: smoke.py args without --out/--determinism
    local out=$1 logn=$2; shift 2
    run_py smoke.py "$@" --out "$RUN_DIR/$out" --determinism "$DETERMINISM" 2>&1 | tee "$RUN_DIR/logs/$logn.log" || true
    if [[ ! -s "$RUN_DIR/$out/smoke_passed.json" && $DETERMINISM == strict ]] \
       && grep -q "does not have a deterministic implementation" "$RUN_DIR/logs/$logn.log"; then
        echo "[$(ts)] DETERMINISM FALLBACK in $out: strict mode hit a non-deterministic CUDA op; retrying with warn" \
            | tee -a "$RUN_DIR/DETERMINISM_FALLBACK.txt"
        DETERMINISM=warn; echo "DETERMINISM=warn (fallback, see DETERMINISM_FALLBACK.txt)" >> "$RUN_DIR/run_args.txt"
        [[ -e "$RUN_DIR/$out" ]] && mv "$RUN_DIR/$out" "$RUN_DIR/${out}_strict_failed"
        run_py smoke.py "$@" --out "$RUN_DIR/$out" --determinism warn 2>&1 | tee "$RUN_DIR/logs/${logn}_warn.log" || true
    fi
}

if [[ $MODE == extract || $MODE == all ]]; then
    echo "[$(ts)] STAGE smoke (encoder + heads, $DEVICE)"
    smoke_with_fallback smoke smoke --samples "$SAMPLES" --encoder-json "$ENCODER_JSON" --device "$DEVICE"
    [[ -s "$RUN_DIR/smoke/smoke_passed.json" ]] || { echo "[$(ts)] smoke did not pass -- aborting" >&2; exit 3; }

    echo "[$(ts)] STAGE extract_features -> $FEATURE_DIR"
    run_py extract_features.py --samples "$SAMPLES" --encoder-json "$ENCODER_JSON" --feature-root "$FEATURE_ROOT" \
        --device "$DEVICE" --batch-size "$BATCH" --workers "$WORKERS" --num-threads "$MAIN_THREADS" \
        --determinism "$DETERMINISM" "${SEL_ARGS[@]}" 2>&1 | tee "$RUN_DIR/logs/extract_features.log"
    [[ -s "$FEATURE_DIR/DONE.json" ]] || { echo "[$(ts)] features incomplete: $FEATURE_DIR" >&2; exit 4; }
    cp "$FEATURE_DIR/DONE.json" "$RUN_DIR/features_DONE.json"
fi

if [[ $MODE == train || $MODE == all ]]; then
    [[ -s "$FEATURE_DIR/DONE.json" ]] || { echo "no complete features at $FEATURE_DIR (run MODE=extract first)" >&2; exit 4; }
    cp "$FEATURE_DIR/DONE.json" "$RUN_DIR/features_DONE.json"
    echo "[$(ts)] STAGE heads-only smoke ($DEVICE)"
    smoke_with_fallback smoke_heads smoke_heads --features "$FEATURE_DIR/features.pt" --device "$DEVICE"
    [[ -s "$RUN_DIR/smoke_heads/smoke_passed.json" ]] || { echo "[$(ts)] heads smoke failed -- aborting" >&2; exit 3; }

    EP_ARGS=(); if [[ -n ${EPOCHS:-} ]]; then EP_ARGS=(--epochs "$EPOCHS"); fi
    echo "[$(ts)] STAGE train"
    run_py train.py --features "$FEATURE_DIR/features.pt" --samples "$SAMPLES" --out "$RUN_DIR/train" \
        --device "$DEVICE" --config config.json --determinism "$DETERMINISM" "${EP_ARGS[@]}" \
        2>&1 | tee "$RUN_DIR/logs/train.log"

    echo "[$(ts)] STAGE evaluate"
    run_py evaluate.py --samples "$SAMPLES" --run "$RUN_DIR/train" --out "$RUN_DIR/eval" --bootstrap "$BOOTSTRAP" \
        2>&1 | tee "$RUN_DIR/logs/evaluate.log"
    echo "[$(ts)] metrics -> $RUN_DIR/eval/metrics.md"
fi
echo "[$(ts)] DONE MODE=$MODE"
