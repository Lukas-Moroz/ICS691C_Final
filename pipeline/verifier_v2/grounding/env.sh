# verifier_v2/grounding/env.sh -- source me (bash). Same container + overlay pattern as ../encoder/env.sh
# (copied logic, encoder/ is not modified), but with the DETECTOR hf_cache of this folder.
#
#   source .../verifier_v2/grounding/env.sh
#   grounding_check                              # read-only sanity check
#   grounding_exec script.py ARGS...             # CPU, fully offline, read-only binds
#   GPU: apptainer exec --nv --home ... --bind "$RUN:$RUN:rw" "${GROUNDING_APPTAINER_ARGS[@]}" "$GROUNDING_SIF" ...
#
# * --cleanenv + PYTHONNOUSERSITE=1; transformers 4.53.2 / huggingface_hub 0.34.4 / tokenizers 0.21.1 /
#   sentencepiece 0.2.0 from the openpi venv, layered via PYTHONPATH=$GROUNDING_OVERLAY (dir of symlinks ->
#   /siglip-deps/<pkg>; venv site-packages bound read-only at /siglip-deps). Torch/numpy/PIL/av come from the SIF.
# * HF cache bound read-only, HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1. Load from "$DETECTOR_SNAPSHOT" (local path).
# * This folder has its own overlay_site (same symlinks as ../encoder/overlay_site).

GROUNDING_DIR=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/grounding
GROUNDING_SIF=${GROUNDING_SIF:-/mnt/lustre/koa/scratch/lmoroz/og/behavior.sif}
GROUNDING_PYTHON=/opt/conda/envs/behavior/bin/python
GROUNDING_DEPS_SRC=/mnt/lustre/koa/scratch/lmoroz/og/pi05/openpi-comet-b1k/.venv/lib/python3.11/site-packages
GROUNDING_OVERLAY=$GROUNDING_DIR/overlay_site
GROUNDING_HF_CACHE=$GROUNDING_DIR/hf_cache
GROUNDING_HF_HUB_CACHE=$GROUNDING_HF_CACHE/hub
# Detector: DETECTOR_NAME selects one of the two pinned, sha256-checked snapshots (logs/LOAD_CHECK.json).
# The default is the one chosen by SELECTION_RULE.md on the dev sample (DETECTOR.json is authoritative).
DETECTOR_NAME=${DETECTOR_NAME:-owlv2}
case "$DETECTOR_NAME" in
    owlv2) DETECTOR_MODEL_ID=google/owlv2-base-patch16-ensemble
           DETECTOR_REVISION=cfd3195ba4ea9592eec887ded089f4c08eff231d ;;
    gdino) DETECTOR_MODEL_ID=IDEA-Research/grounding-dino-tiny
           DETECTOR_REVISION=a2bb814dd30d776dcf7e30523b00659f4f141c71 ;;
    *) echo "grounding env: unknown DETECTOR_NAME=$DETECTOR_NAME (owlv2|gdino)" >&2 ;;
esac
DETECTOR_SNAPSHOT=$GROUNDING_HF_HUB_CACHE/models--${DETECTOR_MODEL_ID//\//--}/snapshots/$DETECTOR_REVISION
GROUNDING_OVERLAY_PACKAGES=(transformers transformers-4.53.2.dist-info
    huggingface_hub huggingface_hub-0.34.4.dist-info
    tokenizers tokenizers-0.21.1.dist-info
    sentencepiece sentencepiece-0.2.0.dist-info)

GROUNDING_APPTAINER_ARGS=(--cleanenv
    --bind "$GROUNDING_DEPS_SRC:/siglip-deps:ro"
    --bind "$GROUNDING_OVERLAY:$GROUNDING_OVERLAY:ro"
    --bind "$GROUNDING_HF_CACHE:$GROUNDING_HF_CACHE:ro"
    --env PYTHONNOUSERSITE=1
    --env "PYTHONPATH=$GROUNDING_OVERLAY"
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_HUB_DISABLE_TELEMETRY=1 --env TOKENIZERS_PARALLELISM=false
    --env "HF_HUB_CACHE=$GROUNDING_HF_HUB_CACHE")

grounding_check() {
    local p
    for p in "${GROUNDING_OVERLAY_PACKAGES[@]}"; do
        [[ -L "$GROUNDING_OVERLAY/$p" && -e "$GROUNDING_DEPS_SRC/$p" ]] || { echo "grounding env: missing overlay $p" >&2; return 1; }
    done
    [[ -r "$DETECTOR_SNAPSHOT/config.json" && -r "$DETECTOR_SNAPSHOT/model.safetensors" ]] \
        || { echo "grounding env: missing snapshot $DETECTOR_SNAPSHOT" >&2; return 1; }
    [[ -r "$GROUNDING_SIF" ]] || { echo "grounding env: missing SIF $GROUNDING_SIF" >&2; return 1; }
}

grounding_exec() {
    apptainer exec "${GROUNDING_APPTAINER_ARGS[@]}" "$GROUNDING_SIF" "$GROUNDING_PYTHON" -Bu "$@"
}
