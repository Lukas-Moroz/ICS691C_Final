"""Shared helpers for verifier_v2/model: schema checks, hashing, HEVC decoding, SigLIP loading, metrics.

Decoding follows ../../predicate_training_pilot/experiments/siglip_open_v1/dataset.py::decode (PyAV, native
resolution, every decoded frame's PTS checked against the exact expected frame index), extended with
keyframe seeks so sparse frames spread over long multi-episode files do not require decoding from frame 0.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
V2_DIR = MODEL_DIR.parent
DEFAULT_ENCODER_JSON = V2_DIR / "encoder" / "ENCODER.json"

REQUIRED_COLUMNS = {
    "sample_id": "str", "task_id": "int", "task_name": "str", "scene": "str", "episode_id": "int",
    "frame": "int", "camera": "str", "video_path": "str",
    "crop_x0": "int", "crop_y0": "int", "crop_x1": "int", "crop_y1": "int", "crop_source": "str",
    "predicate": "str", "args": "str", "object_category": "str", "query_text": "str", "label": "int",
    "flags": "str", "t_seconds": "float", "phase_name": "str", "split": "str",
}
SPLITS = ("train", "val", "test_episode", "test_heldout_task")
# Columns the model is allowed to see. t_seconds / phase_name / task / episode are BASELINE-ONLY.
MODEL_INPUT_COLUMNS = ("video_path", "frame", "crop_x0", "crop_y0", "crop_x1", "crop_y1", "query_text")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_samples(path):
    """Read samples.parquet and enforce the shared schema in ../README.md."""
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    if not df.sample_id.is_unique:
        raise ValueError(f"{path}: sample_id is not unique")
    bad = set(df.label.unique()) - {-1, 0, 1}
    if bad:
        raise ValueError(f"{path}: label values outside {{-1,0,1}}: {bad}")
    bad = set(df.split.unique()) - set(SPLITS)
    if bad:
        raise ValueError(f"{path}: unknown split values {bad}")
    for c in ("crop_x0", "crop_y0", "crop_x1", "crop_y1", "frame", "label", "episode_id", "task_id"):
        df[c] = df[c].astype(np.int64)
    if ((df.crop_x1 - df.crop_x0) < 1).any() or ((df.crop_y1 - df.crop_y0) < 1).any():
        raise ValueError(f"{path}: empty crop boxes present")
    if (df[["crop_x0", "crop_y0"]] < 0).any().any():
        raise ValueError(f"{path}: negative crop coordinates")
    df["flags"] = df["flags"].fillna("").astype(str)
    df["phase_name"] = df.phase_name.fillna("").astype(str)
    # Decode index into video_path. LeRobot-v3 chunk mp4s hold several episodes back to back, so the index must be
    # file-global. If the table carries an explicit `video_frame` column it is used; otherwise `frame` is taken as
    # the file-global decode index. Guard: episodes sharing one file must occupy disjoint frame ranges (overlap
    # means `frame` is episode-local and decoding would silently read the wrong episode).
    df["decode_frame"] = (df["video_frame"] if "video_frame" in df.columns else df["frame"]).astype(np.int64)
    if (df.decode_frame < 0).any():
        raise ValueError(f"{path}: negative decode frame index")
    rng = df.groupby(["video_path", "task_id", "episode_id"]).decode_frame.agg(["min", "max"]).sort_values("min")
    for video, r in rng.groupby(level=0):
        if len(r) > 1 and (r["min"].to_numpy()[1:] <= r["max"].to_numpy()[:-1]).any():
            raise ValueError(f"{path}: episodes in {video} have overlapping frame ranges -> `frame` looks "
                             "episode-local; add a file-global `video_frame` column")
    # Episodes must not straddle splits (whole-episode split unit).
    per_ep = df.groupby(["task_id", "episode_id"]).split.nunique()
    if (per_ep > 1).any():
        raise ValueError(f"{path}: episodes straddle splits: {per_ep[per_ep > 1].index.tolist()[:5]}")
    return df


def counterpart_query(query_text, predicate):
    """Negated text for the zero-shot pair baseline. Only templates we can rewrite exactly are supported."""
    pairs = {"open": (" is open", " is closed")}
    if predicate not in pairs:
        return None
    pos, neg = pairs[predicate]
    q = query_text.strip()
    if q.endswith(pos):
        return q[: -len(pos)] + neg
    if q.endswith(pos + "."):
        return q[: -len(pos) - 1] + neg + "."
    return None


# ----------------------------------------------------------------------------------------------- decoding
def frame_index_of(frame, stream, fps):
    """Exact 0-based frame index from PTS; raises if PTS is not on the constant-rate grid."""
    start = stream.start_time or 0
    idx = Fraction(frame.pts - start) * stream.time_base * fps
    if idx.denominator != 1:
        raise AssertionError(f"PTS {frame.pts} not on the {fps} fps grid (index {idx})")
    return int(idx)


def decode_frames(video_path, frames, seek_gap=64):
    """Yield (frame_index, HxWx3 uint8 RGB) for every requested frame index, in ascending order.

    * PTS of every decoded frame is converted to an exact frame index (constant-rate check).
    * Within a contiguous run (no seek), consecutive decoded indices must increase by exactly 1, as in the pilot.
    * When the next wanted frame is > seek_gap frames ahead, seek backward to the preceding keyframe.
    """
    import av
    import av.logging

    # PyAV's Python log callback must take the GIL from FFmpeg's frame-decoding threads; with threaded HEVC
    # decoding this deadlocked on the dev node (avcodec_free_context waiting on a thread blocked in
    # logging_log_callback; CPU_VERIFY_attempt1.log). Use FFmpeg's native stderr logger at ERROR level instead.
    av.logging.restore_default_callback()
    av.logging.set_libav_level(av.logging.ERROR)

    wanted = sorted(set(int(f) for f in frames))
    if not wanted:
        return
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        # Single-threaded decode. FFmpeg frame threading ("AUTO"/"FRAME") deadlocked twice on the dev node once
        # SigLIP/torch work was interleaved with decoding: once in avcodec_free_context (Python log callback, see
        # runs/cpu_verify_attempt1_pyav_deadlock) and once in seek -> flush_buffers (attempt2, py-spy-dump.txt).
        # GOP is 8 frames, so keyframe seeks keep single-threaded decode cheap.
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 1
        fps = Fraction(stream.average_rate)
        if stream.frames and wanted[-1] >= stream.frames:
            raise ValueError(f"{video_path}: frame {wanted[-1]} >= stream frame count {stream.frames}")
        pos = 0
        current = -1
        decoder = None
        while pos < len(wanted):
            target = wanted[pos]
            if decoder is None or target - current > seek_gap:
                if decoder is not None:
                    decoder.close()  # finalize the previous demux/decode generator before seeking
                ts = int(Fraction(target) / fps / stream.time_base) + (stream.start_time or 0)
                container.seek(ts, stream=stream, backward=True, any_frame=False)
                decoder = container.decode(stream)
                current = None
            for frame in decoder:
                idx = frame_index_of(frame, stream, fps)
                if current is not None and idx != current + 1:
                    raise AssertionError(f"{video_path}: non-consecutive decode {current} -> {idx}")
                current = idx
                if idx > target:
                    raise AssertionError(f"{video_path}: overshot frame {target} (seek landed at {idx})")
                if idx == target:
                    yield idx, frame.to_ndarray(format="rgb24")
                    pos += 1
                    if pos == len(wanted):
                        decoder.close()
                        return
                    target = wanted[pos]
                    if target - current > seek_gap:
                        break
            else:
                raise AssertionError(f"{video_path}: stream ended before frame {target}")


def iter_crops(rows):
    """Yield (row_position, PIL crop) for every row of a samples DataFrame (any order), grouped by video."""
    from PIL import Image

    for video, g in rows.groupby("video_path", sort=True):
        by_frame = {}
        for pos, r in zip(g.index, g.itertuples(index=False)):
            by_frame.setdefault(int(r.decode_frame), []).append((pos, r))
        for idx, rgb in decode_frames(video, list(by_frame)):
            h, w = rgb.shape[:2]
            for pos, r in by_frame.pop(idx):
                if r.crop_x1 > w or r.crop_y1 > h:
                    raise ValueError(f"crop {r.crop_x0, r.crop_y0, r.crop_x1, r.crop_y1} exceeds {w}x{h} in {video}")
                yield pos, Image.fromarray(rgb[r.crop_y0:r.crop_y1, r.crop_x0:r.crop_x1])
        if by_frame:
            raise AssertionError(f"{video}: frames never decoded: {sorted(by_frame)[:5]}")


# ------------------------------------------------------------------------------------------------ encoder
def load_encoder(encoder_json=None, tiny_random=False, device="cpu"):
    """Return (model, image_processor, tokenizer, identity).

    Real path: SiglipModel (vision + text towers + logit_scale/bias) from the pinned local snapshot named in
    ENCODER.json; file hashes are re-verified against ENCODER.json before loading. Eager attention, float32.
    tiny_random: plumbing-only randomly initialised SiglipConfig (never used for reported results).
    """
    import torch
    import transformers
    from transformers import AutoImageProcessor, AutoTokenizer, SiglipConfig, SiglipModel

    if tiny_random:
        torch.manual_seed(0)
        cfg = SiglipConfig(
            text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                             vocab_size=32000, max_position_embeddings=64),
            vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                               image_size=384, patch_size=16))
        model = SiglipModel(cfg)
        model.config._attn_implementation = "eager"
        snap = None
        ident = {"model_id": "TINY_RANDOM_PLUMBING_ONLY", "revision": None, "snapshot_path": None, "sha256": {}}
    else:
        enc = read_json(encoder_json or DEFAULT_ENCODER_JSON)
        snap = Path(enc["snapshot_path"])
        for name, digest in sorted(enc.get("sha256", {}).items()):
            got = sha256_file(snap / name)
            if got != digest:
                raise ValueError(f"encoder file {name}: sha256 {got} != ENCODER.json {digest}")
        cfg = read_json(snap / "config.json")
        if cfg.get("model_type") != "siglip":
            raise ValueError(f"need a full SigLIP (image+text) snapshot, got model_type={cfg.get('model_type')}")
        model, info = SiglipModel.from_pretrained(snap, local_files_only=True, use_safetensors=True,
                                                  attn_implementation="eager", torch_dtype=torch.float32,
                                                  output_loading_info=True)
        for key in ("missing_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"SigLIP load issue {key}: {info[key]}")
        ident = {k: enc.get(k) for k in ("model_id", "revision", "snapshot_path", "sha256")}
        ident["encoder_json_sha256"] = sha256_file(encoder_json or DEFAULT_ENCODER_JSON)
    # Processor/tokenizer: real snapshot if available, else the shared snapshot path from env (tiny mode).
    proc_src = snap or os.environ.get("ENCODER_SNAPSHOT")
    if proc_src is None:
        raise ValueError("tiny_random mode still needs ENCODER_SNAPSHOT for the processor/tokenizer files")
    processor = AutoImageProcessor.from_pretrained(proc_src, local_files_only=True, use_fast=False)
    tokenizer = AutoTokenizer.from_pretrained(proc_src, local_files_only=True)
    model = model.requires_grad_(False).eval().to(device)
    ident.update({
        "class": type(model).__name__, "attention": "eager", "precision": "float32",
        "image_embedding": "SiglipModel.get_image_features (attention-pooled, pre-normalisation)",
        "text_embedding": "SiglipModel.get_text_features (padding=max_length, max_length=64)",
        "processor": processor.to_dict(), "tokenizer_class": type(tokenizer).__name__,
        "logit_scale": float(model.logit_scale.detach().cpu()), "logit_bias": float(model.logit_bias.detach().cpu()),
        "transformers": transformers.__version__, "transformers_file": transformers.__file__,
        "tiny_random": bool(tiny_random),
    })
    return model, processor, tokenizer, ident


def encode_texts(model, tokenizer, texts, device, batch_size=64):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            tok = tokenizer(list(texts[i:i + batch_size]), padding="max_length", max_length=64,
                            truncation=True, return_tensors="pt")
            emb = model.get_text_features(input_ids=tok["input_ids"].to(device))
            out.append(emb.float().cpu())
    t = torch.cat(out) if out else torch.zeros(0, model.config.text_config.hidden_size)
    if not torch.isfinite(t).all():
        raise RuntimeError("non-finite text embeddings")
    return t


def encode_images(model, processor, images, device, autocast_fp16=False):
    import torch

    inputs = processor(images=images, return_tensors="pt")
    with torch.no_grad():
        pv = inputs["pixel_values"].to(device)
        if autocast_fp16 and device.startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.float16):
                emb = model.get_image_features(pixel_values=pv)
        else:
            emb = model.get_image_features(pixel_values=pv)
    emb = emb.float().cpu()
    if not torch.isfinite(emb).all():
        raise RuntimeError("non-finite image embeddings")
    return emb


# --------------------------------------------------------------------------------------------- determinism
def set_determinism(seed, mode="strict"):
    """mode: strict -> use_deterministic_algorithms(True); warn -> warn_only=True (logged)."""
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=(mode == "warn"))
    return {"seed": seed, "deterministic_algorithms": True, "warn_only": mode == "warn",
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "tf32": False}


def runtime_info():
    import torch

    info = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torch_cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "hostname": platform.node()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cudnn"] = torch.backends.cudnn.version()
    for name in ("transformers", "tokenizers", "huggingface_hub", "sentencepiece", "safetensors", "av",
                 "numpy", "pandas", "pyarrow", "PIL"):
        try:
            mod = __import__(name)
            info[name] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            info[name] = f"unavailable: {e}"
    return info


# ------------------------------------------------------------------------------------------------ metrics
def auroc(y, s):
    """Rank-based AUROC (ties averaged). NaN if a class is missing."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def binary_metrics(y, pred, score=None):
    y = np.asarray(y).astype(bool)
    p = np.asarray(pred).astype(bool)
    tp = int((y & p).sum()); tn = int((~y & ~p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum())
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((~y).sum()),
           # undefined (NaN) when one class is absent from the slice
           "balanced_accuracy": float((tpr + tnr) / 2),
           "accuracy": float((y == p).mean()) if len(y) else float("nan"),
           "precision": prec, "recall": tpr, "specificity": tnr, "f1": f1,
           "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}
    if score is not None:
        out["auroc"] = auroc(y, score)
    return out


def balanced_accuracy(y, pred):
    return binary_metrics(y, pred)["balanced_accuracy"]


def best_threshold(y, score):
    """Threshold maximising balanced accuracy (pred = score >= thr). First (lowest) best wins."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    cands = np.concatenate([np.unique(s), [np.inf]])
    pos, neg = np.sort(s[y]), np.sort(s[~y])
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return 0.5, float("nan")
    tpr = 1 - np.searchsorted(pos, cands, side="left") / n1   # P(score >= thr | y=1)
    tnr = np.searchsorted(neg, cands, side="left") / n0       # P(score <  thr | y=0)
    bacc = (tpr + tnr) / 2
    i = int(np.argmax(bacc))
    return float(cands[i]), float(bacc[i])


def git_rev(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"
