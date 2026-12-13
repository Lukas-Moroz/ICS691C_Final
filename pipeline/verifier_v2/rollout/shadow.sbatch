#!/bin/bash
#SBATCH --account=uh
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:NV-RTX5000:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=gn-16-22-00
#SBATCH --job-name=shadow_pi05
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout/logs/slurm_%x_%j.out
# Shadow-mode pi0.5 rollouts (verifier_v2/rollout/README.md). 2 GPUs = one pair: sim on the first, pi0.5 server on the
# second (a 16 GB RTX 5000 cannot hold both; og/REPORT.md). Account / partition / GPU type = the team's working
# og/run_pairs.sbatch. gn-16-22-00 is excluded: an Isaac Sim job there logged "Failed to create any GPU devices".
#
# Resumable: resubmit the SAME command; finished episodes are skipped (run_shadow.sh). Settings via --export:
#   TASK (boxing_food_after_dinner)  INDICES ("0 1 2" = public_test ids 301-303)  RUN_TAG (pilot -> runs/<TASK>_pilot)
#   MAX_STEPS (empty = benchmark limit, 10046 steps for task 67)  SHADOW_FRAME_EVERY (3)  SHADOW_NO_VIEWER (0)
# Submit from a KOA LOGIN node:
#   sbatch /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout/shadow.sbatch
set -u
ROLL=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout
unset APPTAINER_BIND SINGULARITY_BIND
export OMNI_KIT_ACCEPT_EULA=YES
module load tools/Singularity/latest 2>/dev/null || true
GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
echo "=== $(hostname -s) job $SLURM_JOB_ID: GPUs [${CUDA_VISIBLE_DEVICES:-none}] task ${TASK:-boxing_food_after_dinner} indices [${INDICES:-0 1 2}] ==="
nvidia-smi -L
if [ "${#GPUS[@]}" -lt 2 ]; then echo "need 2 GPUs (sim + server), got ${#GPUS[@]}"; exit 5; fi
SIM_GPU=${GPUS[0]} SRV_GPU=${GPUS[1]} THREADS=${SLURM_CPUS_PER_TASK:-12} bash "$ROLL/run_shadow.sh"
rc=$?
echo "=== run_shadow.sh exit $rc ==="
exit $rc
