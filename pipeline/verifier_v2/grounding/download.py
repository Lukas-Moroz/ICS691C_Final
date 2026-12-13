"""One-time ONLINE download of an open-vocabulary detector at a pinned revision into grounding/hf_cache/hub.
Usage: download.py MODEL_ID REVISION CACHE_DIR  (REVISION may be 'resolve' to print the current main sha and exit)."""
import sys, huggingface_hub
from huggingface_hub import snapshot_download, HfApi
model_id, revision, cache = sys.argv[1], sys.argv[2], sys.argv[3]
print("huggingface_hub", huggingface_hub.__version__)
if revision == "resolve":
    print("main sha", HfApi().model_info(model_id).sha); sys.exit(0)
info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
print("resolved sha", info.sha); assert info.sha == revision, (info.sha, revision)
for s in info.siblings:
    lfs = s.lfs
    print("remote", s.rfilename, s.size, (lfs or {}).get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None))
# weights: safetensors only (no pickle); skip TF/flax/onnx duplicates
path = snapshot_download(model_id, revision=revision, cache_dir=cache,
                         ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "onnx/*", "*.ot", "pytorch_model.bin", "tf_model*", "flax_model*"])
print("snapshot", path)
