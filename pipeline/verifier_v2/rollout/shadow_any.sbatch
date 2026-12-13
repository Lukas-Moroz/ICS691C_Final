#!/bin/bash
#SBATCH --account=uh
#SBATCH --partition=kill-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=quadro|ada
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --exclude=gn-16-22-00
#SBATCH --requeue
#SBATCH --job-name=bestofk
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout/logs/slurm_%x_%A_%a.out
# Copy of shadow.sbatch (2026-12-06) for the best-of-K experiment, with ONE change in where it may run:
# any RTX-class node (quadro = RTX5000/A4000, ada = L40) in kill-shared (gpu partition est. start was 7 weeks out on 2026-12-06), so the job starts wherever a pair frees up.
# Isaac Sim cannot render on A30/V100/H100/H200 (og/HANDOFF.md), hence the constraint. kill-shared is preemptible:
# --requeue + run_shadow.sh resumability (finished episodes are skipped) make a preemption cost at most one episode.
# One array element = one episode: INDICES is the array index (0..19 = public_test ids 301..320).
# Required --export: TASK, RUN_TAG (att1/att2/att3), EPISODE_TIMEOUT.
set -u
ROLL=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout
unset APPTAINER_BIND SINGULARITY_BIND
export OMNI_KIT_ACCEPT_EULA=YES
module load tools/Singularity/latest 2>/dev/null || true
export INDICES=${INDICES:-${SLURM_ARRAY_TASK_ID}}
GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
echo "=== $(hostname -s) job ${SLURM_JOB_ID} (array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}): GPUs [${CUDA_VISIBLE_DEVICES:-none}] task $TASK tag $RUN_TAG indices [$INDICES] ==="
nvidia-smi -L
if [ "${#GPUS[@]}" -lt 2 ]; then echo "need 2 GPUs (sim + server), got ${#GPUS[@]}"; exit 5; fi
SIM_GPU=${GPUS[0]} SRV_GPU=${GPUS[1]} THREADS=${SLURM_CPUS_PER_TASK:-12} bash "$ROLL/run_shadow.sh"
rc=$?
echo "=== run_shadow.sh exit $rc ==="
exit $rc
