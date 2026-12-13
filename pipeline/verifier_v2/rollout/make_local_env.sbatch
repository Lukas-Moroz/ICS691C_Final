#!/bin/bash
#SBATCH --job-name=pi05_tar
#SBATCH --account=uh
#SBATCH --partition=shared,kill-shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout/runtime/local_env/make_%j.out
# Packs the (read-only) pi0.5 server Python environment into ONE tar file so a node with slow Lustre metadata
# (ece605 gn-15-35-00: `import jax` > 60 s) can unpack it to node-local /tmp with one sequential read.
# Contents are copied byte-for-byte; the checkpoint is NOT packed (it stays on Lustre: few large files).
set -eu
P=/mnt/lustre/koa/scratch/lmoroz/og/pi05
OUT=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout/runtime/local_env
cd $P
time tar --exclude=.git -cf $OUT/pi05_local.tar.part cache/uv-python openpi-comet-b1k serve_shim openpi_cache
mv $OUT/pi05_local.tar.part $OUT/pi05_local.tar
ls -la $OUT/pi05_local.tar; tar -tf $OUT/pi05_local.tar | wc -l
echo DONE
