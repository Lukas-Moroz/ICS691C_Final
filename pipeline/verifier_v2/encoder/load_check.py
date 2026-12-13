"""Offline load check for the verifier_v2 SigLIP encoder (CPU, float32).

Run via env.sh:  source env.sh && encoder_exec load_check.py "$ENCODER_SNAPSHOT"
Loads SiglipModel (vision + text towers), AutoProcessor, AutoTokenizer from the local snapshot only,
embeds one deterministic dummy 384x384 image and two texts, and prints a final RESULT_JSON line.
"""
import json
import os
import sys
import time

snapshot = os.path.realpath(sys.argv[1])
result = {"snapshot_path": snapshot, "ok": False}

for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTHONNOUSERSITE", "PYTHONPATH", "HF_HUB_CACHE"):
    print(f"env {var}={os.environ.get(var)}")
assert os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1"

import numpy as np
import torch
import huggingface_hub
import huggingface_hub.constants as hfc
import tokenizers
import sentencepiece
import transformers
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, SiglipModel

versions = {}
for mod in (torch, np, transformers, huggingface_hub, tokenizers, sentencepiece):
    versions[mod.__name__] = mod.__version__
    print(f"module {mod.__name__} {mod.__version__} {mod.__file__}")
import PIL
versions["PIL"] = PIL.__version__
print("huggingface_hub.constants.HF_HUB_OFFLINE =", hfc.HF_HUB_OFFLINE)
assert hfc.HF_HUB_OFFLINE
result["versions"] = versions

torch.manual_seed(0)
print("torch threads", torch.get_num_threads(), "| cuda available", torch.cuda.is_available())

t0 = time.perf_counter()
model, info = SiglipModel.from_pretrained(
    snapshot, torch_dtype=torch.float32, local_files_only=True, output_loading_info=True
)
model.eval()
load_s = time.perf_counter() - t0
processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
print(f"model load {load_s:.2f}s | loading_info {info}")
assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info
n_params = sum(p.numel() for p in model.parameters())
n_vision = sum(p.numel() for p in model.vision_model.parameters())
n_text = sum(p.numel() for p in model.text_model.parameters())
dtypes = sorted({str(p.dtype) for p in model.parameters()})
print(f"params total {n_params} vision {n_vision} text {n_text} dtypes {dtypes}")
print("processor", type(processor).__name__, "| image_processor", type(processor.image_processor).__name__,
      "| tokenizer", type(tokenizer).__name__, "| processor.tokenizer", type(processor.tokenizer).__name__)
ip = processor.image_processor
print("image_processor size", ip.size, "mean", ip.image_mean, "std", ip.image_std, "resample", ip.resample)
print("tokenizer model_max_length", tokenizer.model_max_length, "| config text max_position_embeddings",
      model.config.text_config.max_position_embeddings)

# Deterministic dummy image (uint8 noise, seed 0) at the native 384x384 resolution.
rng = np.random.default_rng(0)
image = Image.fromarray(rng.integers(0, 256, size=(384, 384, 3), dtype=np.uint8), mode="RGB")
texts = ["the fridge is open", "the fridge is closed"]
# SigLIP was trained with padding="max_length" (64 tokens); use the same at train/inference time.
inputs = processor(text=texts, images=image, padding="max_length", return_tensors="pt")
print("pixel_values", tuple(inputs["pixel_values"].shape), inputs["pixel_values"].dtype,
      "| input_ids", tuple(inputs["input_ids"].shape))
tok_direct = tokenizer(texts, padding="max_length", return_tensors="pt")
assert torch.equal(tok_direct["input_ids"], inputs["input_ids"])
print("tokens[0]", tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][:8].tolist()))

with torch.inference_mode():
    img_emb = model.get_image_features(pixel_values=inputs["pixel_values"])
    txt_emb = model.get_text_features(input_ids=inputs["input_ids"])
    out = model(**inputs)
img_n = img_emb / img_emb.norm(dim=-1, keepdim=True)
txt_n = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
cos = (img_n @ txt_n.T)[0]
logit_scale_raw = float(model.logit_scale.detach())
logit_bias = float(model.logit_bias.detach())
logits = cos * np.exp(logit_scale_raw) + logit_bias
assert torch.allclose(logits, out.logits_per_image[0], atol=1e-4), (logits, out.logits_per_image)
finite = bool(torch.isfinite(img_emb).all() and torch.isfinite(txt_emb).all() and torch.isfinite(out.logits_per_image).all())
print(f"image_embeds {tuple(img_emb.shape)} {img_emb.dtype} norm {img_emb.norm(dim=-1).tolist()}")
print(f"text_embeds {tuple(txt_emb.shape)} {txt_emb.dtype} norms {txt_emb.norm(dim=-1).tolist()}")
print(f"finite {finite}")
print(f"logit_scale raw {logit_scale_raw:.6f} exp {np.exp(logit_scale_raw):.4f} | logit_bias {logit_bias:.6f}")
print(f"cos(image, texts) {cos.tolist()} | logits {out.logits_per_image[0].tolist()} "
      f"| sigmoid {torch.sigmoid(out.logits_per_image[0]).tolist()}")
print(f"cos('open','closed') text-text {float(txt_n[0] @ txt_n[1]):.4f}")
assert finite

# CPU timing: vision tower only, after one warmup.
pv1 = inputs["pixel_values"]
pv8 = pv1.repeat(8, 1, 1, 1)
with torch.inference_mode():
    model.get_image_features(pixel_values=pv1)
    times1 = []
    for _ in range(5):
        t = time.perf_counter(); model.get_image_features(pixel_values=pv1); times1.append(time.perf_counter() - t)
    t = time.perf_counter(); model.get_image_features(pixel_values=pv8); t8 = time.perf_counter() - t
    t = time.perf_counter(); model.get_text_features(input_ids=inputs["input_ids"]); tt = time.perf_counter() - t
print(f"cpu vision batch1 s/image: median {np.median(times1):.3f} all {[round(x, 3) for x in times1]}")
print(f"cpu vision batch8 s/image: {t8 / 8:.3f} (total {t8:.3f}s) | text batch2 total {tt:.3f}s")

result.update(
    ok=True,
    model_class=type(model).__name__,
    image_size=int(model.config.vision_config.image_size),
    patch_size=int(model.config.vision_config.patch_size),
    embed_dim=int(img_emb.shape[-1]),
    text_embed_dim=int(txt_emb.shape[-1]),
    text_max_length=int(inputs["input_ids"].shape[-1]),
    params={"total": n_params, "vision": n_vision, "text": n_text},
    dtype="float32",
    tokenizer_class=type(tokenizer).__name__,
    processor_class=type(processor).__name__,
    image_processor={"size": ip.size, "mean": list(ip.image_mean), "std": list(ip.image_std), "resample": int(ip.resample)},
    finite=finite,
    logit_scale_raw=logit_scale_raw,
    logit_scale_exp=float(np.exp(logit_scale_raw)),
    logit_bias=logit_bias,
    dummy_logits=out.logits_per_image[0].tolist(),
    cpu_threads=torch.get_num_threads(),
    cpu_s_per_image_batch1_median=float(np.median(times1)),
    cpu_s_per_image_batch8=t8 / 8,
    model_load_s=load_s,
)
print("RESULT_JSON " + json.dumps(result, sort_keys=True))
