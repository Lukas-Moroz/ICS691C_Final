#!/bin/bash
#SBATCH --account=ece605
#SBATCH --partition=ece605
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:NV-RTX-A4000:8
#SBATCH --cpus-per-task=40
#SBATCH --mem=200G
#SBATCH --time=20:00:00
#SBATCH --job-name=lunch_multi
# Same as shadow_multi.sbatch, plus ONE step: the pi0.5 server's Python environment (venv + interpreter + openpi
# source + shim + tokenizer cache, packed byte-for-byte by make_local_env.sbatch) is unpacked to node-local /tmp and
# used via PI05_LOCAL (read by serve_shadow.sh). Reason: on gn-15-35-00 Lustre metadata is ~10x slow (`import jax`
# > 60 s, server never started in 10 min; job 15784070). Checkpoint, simulator and outputs are unchanged (Lustre).
set -u
ROLL=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout
P=/mnt/lustre/koa/scratch/lmoroz/og/pi05
TAR=$ROLL/runtime/local_env/pi05_local.tar
unset APPTAINER_BIND SINGULARITY_BIND
export OMNI_KIT_ACCEPT_EULA=YES
module load tools/Singularity/latest 2>/dev/null || true
export TASK=${TASK:-preparing_lunch_box} EPISODE_TIMEOUT=${EPISODE_TIMEOUT:-2h}

LOC=/tmp/lm_pi05_${SLURM_JOB_ID}
trap 'rm -rf "$LOC"' EXIT
mkdir -p "$LOC"
echo "[$(date -u +%T)] unpacking $TAR -> $LOC"
tar -xf "$TAR" -C "$LOC" || { echo "unpack failed"; exit 3; }
# re-point the venv at the local copy (interpreter symlinks, pyvenv.cfg home, .pth source paths)
for l in "$LOC"/openpi-comet-b1k/.venv/bin/python*; do
    [ -L "$l" ] || continue
    t=$(readlink "$l"); ln -sfn "${t/#$P/$LOC}" "$l"
done
sed -i "s#$P#$LOC#g" "$LOC"/openpi-comet-b1k/.venv/pyvenv.cfg "$LOC"/openpi-comet-b1k/.venv/lib/python3.11/site-packages/*.pth
echo "[$(date -u +%T)] import check:"
( cd /tmp && time timeout 300 "$LOC/openpi-comet-b1k/.venv/bin/python" -c \
    "import jax, openpi, openpi_client, sys; print('ok', sys.prefix, openpi.__file__)" ) || { echo "local env broken"; exit 4; }
export PI05_LOCAL=$LOC

GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
NPAIRS=$(( ${#GPUS[@]} / 2 ))
THREADS=$(( ${SLURM_CPUS_PER_TASK:-40} / NPAIRS ))
CLAIM=$ROLL/logs/claims_${SLURM_JOB_ID}
mkdir -p "$CLAIM"
echo "=== $(hostname -s) job $SLURM_JOB_ID: GPUs [${CUDA_VISIBLE_DEVICES}] -> $NPAIRS pairs, $THREADS threads each; task $TASK; PI05_LOCAL=$PI05_LOCAL ==="
echo "items: $ITEMS"
nvidia-smi -L

worker() {
    local w=$1 sim=${GPUS[$((2 * $1))]} srv=${GPUS[$((2 * $1 + 1))]}
    local wlog=$ROLL/logs/slurm_lunch_multi_${SLURM_JOB_ID}_w$w.log
    for it in $ITEMS; do
        mkdir "$CLAIM/$it" 2>/dev/null || continue      # another worker has it
        local tag=${it%%:*} idx=${it##*:}
        echo "[$(date -u +%T)] worker $w (GPUs $sim,$srv): $tag scene index $idx" | tee -a "$wlog"
        RUN_TAG=$tag INDICES=$idx SIM_GPU=$sim SRV_GPU=$srv THREADS=$THREADS \
            PORT_BASE=$(( 30000 + (SLURM_JOB_ID % 400) * 50 + w * 10 )) \
            bash "$ROLL/run_shadow.sh" >> "$wlog" 2>&1
        echo "[$(date -u +%T)] worker $w: $tag:$idx exit $?" | tee -a "$wlog"
    done
}
for w in $(seq 0 $((NPAIRS - 1))); do worker "$w" & sleep 20; done
wait
echo "=== all workers done $(date -u) ==="
