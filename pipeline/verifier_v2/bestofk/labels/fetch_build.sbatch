#!/bin/bash
#SBATCH --partition=shared,kill-shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --job-name=inside_fb
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/labels/logs/%x_%A_%a.out
# One array element = one task (line N+1 of tasks_latest.txt): download 10 demos, then build INSIDE labels with
# build_latest.py (latest-model fallback + end-of-demo check). Downloads already present are skipped.
L=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/labels
t=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $L/tasks_latest.txt)
echo "task $t"
cd $L
bash $L/run_cpu.sh $L/fetch_here.py $t --episodes 10 || { echo "FETCH FAILED task $t"; exit 3; }
[ -s $L/built/task$t/samples.parquet ] && { echo "already built"; exit 0; }
rm -rf $L/built/task$t
bash $L/run_cpu.sh $L/build_latest.py $t $L/built/task$t --workers 4 --limit 10
