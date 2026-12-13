"""One-time online download of google/siglip-base-patch16-384 at a pinned revision into verifier_v2/encoder/hf_cache/hub."""
import sys, huggingface_hub
from huggingface_hub import snapshot_download, HfApi
model_id, revision, cache = sys.argv[1], sys.argv[2], sys.argv[3]
print("huggingface_hub", huggingface_hub.__version__, huggingface_hub.__file__)
info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
print("resolved sha", info.sha)
assert info.sha == revision, (info.sha, revision)
for s in info.siblings:
    print("remote", s.rfilename, s.size, (s.lfs or {}).get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None))
path = snapshot_download(model_id, revision=revision, cache_dir=cache)
print("snapshot", path)
