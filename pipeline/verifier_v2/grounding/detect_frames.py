"""Run the open-vocabulary detector over every unique (video, frame) of one or more samples tables -> detection cache.

Resumable and deterministic:
  OUT/config.json    detector snapshot + revision, prompt vocabulary, input sha256s, frames sha256 (checked on resume)
  OUT/frames.parquet (video_path, decode_frame, chunk) in sorted order
  OUT/chunks/chunk_XXXXX.parquet  rows (video_path, decode_frame, prompt, rank, x0, y0, x1, y1, score); written
                     atomically (tmp + rename); an existing chunk is skipped. Absent (frame, prompt) = no box >= floor.
  OUT/DONE.json      when every chunk exists.

Prompt vocabulary (default): every query noun in the FULL given tables (sorted), so a frame's detections do not
depend on which subset of rows is processed. For OWLv2 prompts are scored independently anyway.

Usage:
  detect_frames.py --samples A.parquet [B.parquet ...] --out DIR --snapshot SNAP [--rows ids.parquet]
                   [--device cpu|cuda] [--batch 8] [--workers 2] [--chunk-frames 500] [--limit-frames N]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gcommon  # noqa: E402
from gcommon import model_common  # noqa: E402
import detector as det  # noqa: E402


class FrameUnits:
    """torch Dataset over decode units: (video, up to `batch` frame indices of one video). Each item is decoded AND
    preprocessed (processor only, no model) inside the DataLoader worker, so the main process only runs the model."""

    def __init__(self, units, snapshot, prompts):
        self.units, self.snapshot, self.prompts = units, snapshot, prompts
        self._prep = None

    def __len__(self):
        return len(self.units)

    def __getitem__(self, i):
        if self._prep is None:
            self._prep = det.Detector(self.snapshot, device="cpu", load_model=False)
        video, frames = self.units[i]
        got = dict(model_common.decode_frames(video, frames))
        missing = [f for f in frames if f not in got]
        if missing:
            raise AssertionError(f"{video}: frames not decoded {missing[:5]}")
        return video, frames, self._prep.prepare([got[f] for f in frames], self.prompts)


def make_units(frames_df, batch):
    units = []
    for video, g in frames_df.groupby("video_path", sort=True):
        fr = g.decode_frame.astype(int).tolist()
        for i in range(0, len(fr), batch):
            units.append((video, fr[i:i + batch]))
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--rows", default=None, help="parquet with sample_id column: restrict to these rows' frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk-frames", type=int, default=500)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "8")))
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)

    tables, prompts = [], set()
    for p in a.samples:
        df = model_common.load_samples(p)
        prompts.update(gcommon.dataset_prompts(df))
        tables.append(df[["sample_id", "video_path", "decode_frame"]])
    allrows = pd.concat(tables, ignore_index=True)
    if a.rows:
        ids = set(pd.read_parquet(a.rows, columns=["sample_id"]).sample_id)
        allrows = allrows[allrows.sample_id.isin(ids)]
        assert len(allrows) == len(ids), "some --rows sample_ids not found in --samples"
    prompts = sorted(prompts)
    frames = (allrows[["video_path", "decode_frame"]].drop_duplicates()
              .sort_values(["video_path", "decode_frame"]).reset_index(drop=True))
    if a.limit_frames:
        frames = frames.iloc[:a.limit_frames].copy()
    frames["chunk"] = np.arange(len(frames)) // a.chunk_frames
    frames_sha = hashlib.sha256(pd.util.hash_pandas_object(frames, index=False).values.tobytes()).hexdigest()

    snap = Path(a.snapshot)
    cfg = {"snapshot": str(snap), "revision": snap.name, "prompts": prompts, "frames_sha256": frames_sha,
           "n_frames": int(len(frames)), "chunk_frames": a.chunk_frames, "score_floor": det.SCORE_FLOOR,
           "top_k": det.TOP_K, "nms_iou": det.NMS_IOU, "owl_template": det.OWL_TEMPLATE, "fp16": bool(a.fp16),
           "samples": {str(Path(p).resolve()): model_common.sha256_file(p) for p in a.samples},
           "rows": (str(Path(a.rows).resolve()) if a.rows else None)}
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"config differs from existing {cfg_path} (refusing to mix): {list(diff)}")
    else:
        cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
        frames.to_parquet(out / "frames.parquet", index=False)
    print(json.dumps({k: cfg[k] for k in ("revision", "prompts", "n_frames", "chunk_frames")}), flush=True)

    model = None
    n_chunks = int(frames.chunk.max()) + 1 if len(frames) else 0
    t_start = time.time()
    done_frames = 0
    for c in range(n_chunks):
        path = out / "chunks" / f"chunk_{c:05d}.parquet"
        if path.exists():
            continue
        if model is None:
            model = det.Detector(snap, device=a.device, fp16=a.fp16)
        sub = frames[frames.chunk == c]
        units = make_units(sub, a.batch)
        loader = torch.utils.data.DataLoader(FrameUnits(units, snap, prompts), batch_size=None, shuffle=False,
                                             num_workers=a.workers, persistent_workers=False,
                                             prefetch_factor=(4 if a.workers else None))
        recs = []
        t0 = time.time()
        for video, fr, prepared in loader:
            res = model.run(prepared, prompts)
            for f, r in zip(fr, res):
                for p, boxes in r.items():
                    for k, (x0, y0, x1, y1, s) in enumerate(boxes):
                        recs.append((video, int(f), p, k, x0, y0, x1, y1, s))
        df = pd.DataFrame(recs, columns=["video_path", "decode_frame", "prompt", "rank", "x0", "y0", "x1", "y1",
                                         "score"])
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        done_frames += len(sub)
        el = time.time() - t_start
        print(json.dumps({"chunk": c, "of": n_chunks, "frames": len(sub), "boxes": len(df),
                          "chunk_s": round(time.time() - t0, 1), "frames_per_s": round(done_frames / el, 3)}),
              flush=True)
    missing = [c for c in range(n_chunks) if not (out / "chunks" / f"chunk_{c:05d}.parquet").exists()]
    if not missing:
        (out / "DONE.json").write_text(json.dumps({"n_chunks": n_chunks, "n_frames": int(len(frames)),
                                                   "finished_utc": time.strftime("%FT%TZ", time.gmtime())}) + "\n")
        print("DONE", out, flush=True)


def load_cache(out):
    """-> (config, frames df, detections df) for a finished or partial cache."""
    out = Path(out)
    cfg = json.loads((out / "config.json").read_text())
    frames = pd.read_parquet(out / "frames.parquet")
    parts = sorted((out / "chunks").glob("chunk_*.parquet"))
    done = {int(p.stem.split("_")[1]) for p in parts}
    dets = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    frames["processed"] = frames.chunk.isin(done)
    return cfg, frames, dets


if __name__ == "__main__":
    main()
