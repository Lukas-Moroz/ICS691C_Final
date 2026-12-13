#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
source "$root/../jobs/submit_common.sh"
job_scripts=$jobs
# Keep checkpoint submissions and logs beside the immutable input pool.
jobs=$root
pool=$root/pool
[[ -f $pool/READY && -f $pool/MEDIA_READY ]]
(cd "$root" && sha256sum -c pool.sha256)
if [[ ${1:-} == --check && $# == 1 ]]; then
    exit 0
fi
[[ $# == 0 ]]
submission_start joint_checkpoint
previous=
for encoder in base so400m; do
    output=$root/$encoder
    extraction_time=16:00:00
    [[ $encoder == base ]] || extraction_time=2-00:00:00
    depends=()
    [[ -z $previous ]] || depends=(--dependency="afterok:$previous")
    features=$(submit "checkpoint-$encoder" gpu --time="$extraction_time" --cpus-per-task=8 --mem=48G \
        --chdir="$V" "${depends[@]}" "$job_scripts/dataset_features.sbatch" \
        "$V" "$encoder" "$pool/samples.parquet" "$output" joint)
    submit "checkpoint-loto-$encoder" cpu --time=2-00:00:00 --cpus-per-task=6 --mem=120G \
        --chdir="$V" --dependency="afterok:$features" "$job_scripts/dataset_loto.sbatch" \
        "$V" "$pool/samples.parquet" "$output" joint
    previous=$features
done
squeue -u "$USER"
