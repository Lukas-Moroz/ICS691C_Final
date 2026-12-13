#!/bin/bash
#SBATCH --partition=sandbox
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=inside_build
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/labels/logs/%x_%j.out
# Usage: sbatch build.sbatch <task> <out_name> [--limit N]
L=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/labels
t=$1; out=$2; shift 2
bash $L/run_cpu.sh $L/build_latest.py $t $L/built/$out --workers 4 "$@"
