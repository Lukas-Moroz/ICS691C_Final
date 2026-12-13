# verifier_v2/encoder/env.sh -- source me (bash). Builds the exact apptainer prefix used by
# load_check.py (LOAD_CHECK.log) to load google/siglip-base-patch16-384 fully offline.
#
# Usage:
#   source /mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/encoder/env.sh
#   # CPU (as verified):
#   apptainer exec "${ENCODER_APPTAINER_ARGS[@]}" "$ENCODER_SIF" "$ENCODER_PYTHON" -Bu my_script.py "$ENCODER_SNAPSHOT"
#   # or the shorthand:  encoder_exec my_script.py "$ENCODER_SNAPSHOT"
#   # GPU job: add --nv and a writable home/scratch bind, e.g.
#   apptainer exec --nv --home "$JOB/home" --bind "$JOB:$JOB:rw" "${ENCODER_APPTAINER_ARGS[@]}" \
#       "$ENCODER_SIF" "$ENCODER_PYTHON" -Bu train.py ...
#   (with --cleanenv, CUDA_VISIBLE_DEVICES must be passed explicitly: --env CUDA_VISIBLE_DEVICES=...)
#
# What it does (nothing is written by sourcing this file):
#   * --cleanenv + PYTHONNOUSERSITE=1 (host ~/.local and host env never leak in).
#   * Layers ONLY transformers 4.53.2, huggingface_hub 0.34.4, tokenizers 0.21.1, sentencepiece 0.2.0
#     (+ their dist-info) from the openpi venv over the SIF via PYTHONPATH=$ENCODER_OVERLAY, a dir of
#     symlinks -> /siglip-deps/<pkg>; the venv site-packages is bound read-only at /siglip-deps.
#     The full venv site-packages is NOT put on the path (it conflicts with the SIF's torch stack).
#     sentencepiece is required by SiglipTokenizer (slow tokenizer; the SIF has no sentencepiece).
#   * Binds the HF cache read-only at its host path (snapshot symlinks -> ../../blobs resolve) and sets
#     HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$ENCODER_HF_HUB_CACHE.
#   * Callers should load from "$ENCODER_SNAPSHOT" (explicit local path), not by model id.

ENCODER_DIR=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/encoder
ENCODER_SIF=${ENCODER_SIF:-/mnt/lustre/koa/scratch/lmoroz/og/behavior.sif}
ENCODER_PYTHON=/opt/conda/envs/behavior/bin/python
ENCODER_DEPS_SRC=/mnt/lustre/koa/scratch/lmoroz/og/pi05/openpi-comet-b1k/.venv/lib/python3.11/site-packages
ENCODER_OVERLAY=$ENCODER_DIR/overlay_site
ENCODER_HF_CACHE=$ENCODER_DIR/hf_cache
ENCODER_HF_HUB_CACHE=$ENCODER_HF_CACHE/hub
ENCODER_MODEL_ID=google/siglip-base-patch16-384
ENCODER_REVISION=41aec1c83b32e0a6fca20ad88ba058aa5b5ea394
ENCODER_SNAPSHOT=$ENCODER_HF_HUB_CACHE/models--google--siglip-base-patch16-384/snapshots/$ENCODER_REVISION
ENCODER_OVERLAY_PACKAGES=(transformers transformers-4.53.2.dist-info
    huggingface_hub huggingface_hub-0.34.4.dist-info
    tokenizers tokenizers-0.21.1.dist-info
    sentencepiece sentencepiece-0.2.0.dist-info)

ENCODER_APPTAINER_ARGS=(--cleanenv
    --bind "$ENCODER_DEPS_SRC:/siglip-deps:ro"
    --bind "$ENCODER_OVERLAY:$ENCODER_OVERLAY:ro"
    --bind "$ENCODER_HF_CACHE:$ENCODER_HF_CACHE:ro"
    --env PYTHONNOUSERSITE=1
    --env "PYTHONPATH=$ENCODER_OVERLAY"
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_HUB_DISABLE_TELEMETRY=1
    --env "HF_HUB_CACHE=$ENCODER_HF_HUB_CACHE")

# Sanity check (read-only): overlay links and snapshot must exist. Returns non-zero on failure.
encoder_check() {
    local p
    for p in "${ENCODER_OVERLAY_PACKAGES[@]}"; do
        [[ -L "$ENCODER_OVERLAY/$p" && -e "$ENCODER_DEPS_SRC/$p" ]] || { echo "encoder env: missing overlay $p" >&2; return 1; }
    done
    [[ -r "$ENCODER_SNAPSHOT/config.json" && -r "$ENCODER_SNAPSHOT/model.safetensors" ]] \
        || { echo "encoder env: missing snapshot $ENCODER_SNAPSHOT" >&2; return 1; }
    [[ -r "$ENCODER_SIF" ]] || { echo "encoder env: missing SIF $ENCODER_SIF" >&2; return 1; }
}

# encoder_exec SCRIPT [ARGS...]: run python in the SIF with the verified offline encoder environment.
encoder_exec() {
    apptainer exec "${ENCODER_APPTAINER_ARGS[@]}" "$ENCODER_SIF" "$ENCODER_PYTHON" -Bu "$@"
}
