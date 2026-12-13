#!/usr/bin/env bash
set -euo pipefail
unset APPTAINER_BIND SINGULARITY_BIND
V=$1 samples=$2 encoder_root=$3 kind=$4
hash=$(sha256sum "$samples")
features=$encoder_root/features/${hash:0:16}
out=$encoder_root/loto
[[ -s $features/DONE.json && -s $features/features.pt ]]
mkdir -p "$out"
[[ ! -f $out/READY ]] || exit 0
source "$V/encoder/env.sh"
encoder_check
command -v apptainer >/dev/null || module load tools/Singularity/latest
cpu() {
    apptainer exec --writable-tmpfs --bind "$V:$V:ro" --bind "$out:$out:rw" \
        "${ENCODER_APPTAINER_ARGS[@]}" --env PYTHONHASHSEED=0 --env OMP_NUM_THREADS=1 \
        "$ENCODER_SIF" "$ENCODER_PYTHON" -Bu "$@"
}
cpu "$V/jobs/phase2_validate_pool.py" "$samples" "$kind"
case "$kind" in
    open_repair)
        cpu "$V/model/experiments/open_v2_loto/loto_open_v2.py" run \
            --sources "$features/features.pt::$samples" --out "$out" --workers 2 --threads 3
        cpu "$V/overnight/report.py" "$out" ;;
    joint)
        cpu "$V/model/experiments/v3_joint/loto_v3.py" run \
            --sources "$features/features.pt::$samples" --out "$out" --workers 2 --threads 3
        cpu "$V/jobs/phase2_joint_report.py" "$out" ;;
    *) exit 2 ;;
esac
touch "$out/READY"
