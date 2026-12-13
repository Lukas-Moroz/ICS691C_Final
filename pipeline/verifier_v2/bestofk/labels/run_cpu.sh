#!/usr/bin/env bash
# Same container + python as ../../jobs/behavior_cpu.sh, plus bestofk/labels bound WRITABLE (scratch is read-only inside).
set -euo pipefail
unset APPTAINER_BIND SINGULARITY_BIND
L=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/labels
image=/mnt/lustre/koa/scratch/lmoroz/og/behavior.sif
usd=/opt/conda/envs/behavior/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
command -v apptainer >/dev/null || module load tools/Singularity/latest
exec apptainer exec --writable-tmpfs --bind "$L:$L:rw" --env PYTHONNOUSERSITE=1 \
    --env "LD_LIBRARY_PATH=$usd/bin:/opt/conda/envs/behavior/lib" \
    "$image" /opt/conda/envs/behavior/bin/python -Bu "$@"
