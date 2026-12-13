#!/bin/bash
# The team's pi0.5 server (og/pi05/serve.sh), same code / checkpoint / config / flags, with ONE difference: the working
# directory is rollout/serve_overlay, whose scripts/task_mapping.json = the team's 50 entries verbatim + prompts for
# untrained tasks (make_serve_overlay.py). Everything else is identical to serve.sh (diff them).
#   Usage: TASK=<task> bash serve_shadow.sh <GPU> <PORT>
# Ready when the log says "server listening". No camera ablation (CAM_ABLATE is forced empty).
set -eu
P=/mnt/lustre/koa/scratch/lmoroz/og/pi05
# PI05_LOCAL (set only by shadow_multi_local.sbatch): a byte-for-byte node-local copy of the server code/env, for a
# node with slow Lustre metadata. Unset = the original paths. Checkpoint and HF cache always come from $P.
PY=${PI05_LOCAL:-$P}
ROLL=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GPU=${1:-1}
PORT=${2:-8000}
TASK=${TASK:-boxing_food_after_dinner}
grep -q "\"$TASK\"" "$ROLL/serve_overlay/scripts/task_mapping.json" || { echo "task $TASK not in overlay mapping; run make_serve_overlay.py $TASK"; exit 1; }
cd "$ROLL/serve_overlay"   # B1KPolicyWrapper reads scripts/task_mapping.json relative to the working directory
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export PYTHONPATH="$PY/serve_shim:$PY/openpi-comet-b1k/src" OMNIGIBSON_DATA_PATH=/mnt/lustre/koa/scratch/lmoroz/og/data
# Read-only uses of the team's caches (tokenizer in openpi_cache, offline HF hub). The two WRITABLE dirs (XDG cache,
# TMPDIR) are moved into rollout/runtime so this job never writes into og/ (the only deviation from serve.sh).
mkdir -p "$ROLL/runtime/srv_cache" "$ROLL/runtime/srv_tmp"
export OPENPI_DATA_HOME="$PY/openpi_cache" HF_HOME="$P/cache/huggingface" XDG_CACHE_HOME="$ROLL/runtime/srv_cache" TMPDIR="$ROLL/runtime/srv_tmp"
export HF_HUB_OFFLINE=1
# With a node-local env (PI05_LOCAL), compiler temp files and caches go node-local as well: on slow-Lustre nodes the
# first-request XLA compile (ptxas temp files in TMPDIR) blocked the server past the client's websocket keepalive
# (job 15788279, 2026-12-07). Writable scratch only; no effect on the model or its outputs.
if [ -n "${PI05_LOCAL:-}" ]; then
    export TMPDIR="$PI05_LOCAL/srv_tmp_$$" XDG_CACHE_HOME="$PI05_LOCAL/srv_cache_$$"
    mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
fi
export CAM_ABLATE="" CAM_ABLATE_MODE=frozen
echo "pi0.5 server (shadow overlay): task $TASK, GPU $GPU, port $PORT, cwd $(pwd), code root $PY"
exec "$PY/openpi-comet-b1k/.venv/bin/python" "$PY/openpi-comet-b1k/scripts/serve_b1k.py" --task_name="$TASK" \
    --control_mode=receeding_horizon --max_len=32 --port="$PORT" \
    policy:checkpoint --policy.config=pi05_b1k-base --policy.dir="$P/ckpt/pi05-b1kpt50-cs32"
