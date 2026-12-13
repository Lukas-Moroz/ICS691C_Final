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
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout/logs/slurm_%x_%j.out
# Best-of-K rollouts on the ece605 node (QOS "singlejob": ONE job per user), so this one job runs NPAIRS
# sim+server pairs side by side. Each pair is a worker that claims the next (RUN_TAG, scene index) item from ITEMS
# (atomic mkdir claim) and runs it with the unchanged run_shadow.sh -- same code path as shadow_any.sbatch, one
# episode per call, finished episodes skipped. Leaves 2 of the node's 10 GPUs for other users.
# Env: TASK (preparing_lunch_box), ITEMS ("att1:10 att1:11 ..."), EPISODE_TIMEOUT (2h).
set -u
ROLL=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout
unset APPTAINER_BIND SINGULARITY_BIND
export OMNI_KIT_ACCEPT_EULA=YES
module load tools/Singularity/latest 2>/dev/null || true
export TASK=${TASK:-preparing_lunch_box} EPISODE_TIMEOUT=${EPISODE_TIMEOUT:-2h}
GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
NPAIRS=$(( ${#GPUS[@]} / 2 ))
THREADS=$(( ${SLURM_CPUS_PER_TASK:-40} / NPAIRS ))
CLAIM=$ROLL/logs/claims_${SLURM_JOB_ID}
mkdir -p "$CLAIM"
echo "=== $(hostname -s) job $SLURM_JOB_ID: GPUs [${CUDA_VISIBLE_DEVICES}] -> $NPAIRS pairs, $THREADS threads each; task $TASK ==="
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
