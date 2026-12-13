"""Frozen SigLIP image/text embeddings for every selected row of a samples.parquet -- chunked and resumable.

Output (stable path, independent of the Slurm job): <feature-root>/<tag>/ with
  manifest.json        selection, data sha256, encoder identity, unit/chunk definition (resume refuses on mismatch)
  chunks/chunk_NNNN.pt image embeddings for the rows of chunk NNNN (written atomically when the chunk is complete)
  features.pt (+.json) assembled features (all rows, text embeddings, counterpart texts, logit scale/bias)
  DONE.json            written last; its presence means features.pt is complete
<tag> = first 16 hex of the samples sha256, plus selection suffixes (_sub, _stride, _cap, _seed) if any.
A preempted/timed-out run is resumed by re-running the same command: finished chunks are skipped.

* Decoding: rows are grouped by video_path; each video's sorted unique decode frames are split into contiguous
  work units (--unit-frames). A unit seeks once to the keyframe before its first frame and then decodes
  SEQUENTIALLY, re-seeking only across gaps > 64 frames (e.g. between episodes), so every needed frame is decoded
  once, at native resolution, with PTS checked against the exact frame index (common.decode_frames).
  Units run in --workers DataLoader worker processes, forked before the encoder loads (single-threaded FFmpeg);
  they crop by crop_x0..crop_y1 and apply the snapshot's SigLIP image processor; the main process runs the encoder.
  Chunks = --chunk-units consecutive units. Batch composition is deterministic for a given --workers on an
  uninterrupted run; after a resume it differs, which can change GPU embeddings in the last bits (recorded).
* Image embedding = SiglipModel.get_image_features (attention-pooled, same space as text). Text embedding =
  SiglipModel.get_text_features for each unique query_text (and its closed counterpart for the zero-shot pair).
* float32 by default; --fp16-autocast only on CUDA and recorded.
* ALL selected rows are embedded, including label -1 (kept for diagnostics; train.py excludes them from fitting).
* Safety valves: --subset (stratified, CPU tests), --stride K (keep every K-th sampled frame per episode),
  --max-per-split N (seeded cap per split).
* Model never sees t_seconds / phase_name / task / episode.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from common import (DEFAULT_ENCODER_JSON, MODEL_DIR, counterpart_query, decode_frames, encode_texts, load_encoder,
                    load_samples, read_json, runtime_info, set_determinism, sha256_file, write_json)


def subset_rows(df, n, seed):
    """Deterministic small subset for CPU plumbing runs: stratified over split x label, table order kept."""
    groups = list(df.groupby(["split", "label"]))
    per = max(1, n // max(1, len(groups)))
    idx = np.concatenate([g.sample(min(per, len(g)), random_state=seed).index.to_numpy() for _, g in groups])
    return df.loc[np.sort(idx)]


def stride_rows(df, k):
    """Keep rows whose frame is every k-th distinct sampled frame of its episode."""
    if k <= 1:
        return df
    rank = df.groupby(["task_id", "episode_id"]).decode_frame.rank(method="dense").astype(int) - 1
    return df[rank % k == 0]


def cap_per_split(df, n, seed):
    if n <= 0:
        return df
    parts = [g if len(g) <= n else g.sample(n, random_state=seed) for _, g in df.groupby("split")]
    return df.loc[np.sort(np.concatenate([p.index.to_numpy() for p in parts]))]


def select(df, a):
    if a.subset:
        df = subset_rows(df, a.subset, a.seed)
    return cap_per_split(stride_rows(df, a.stride), a.max_per_split, a.seed).reset_index(drop=True)


def feature_tag(data_sha, a):
    tag = data_sha[:16]
    if a.subset:
        tag += f"_sub{a.subset}"
    if a.stride > 1:
        tag += f"_stride{a.stride}"
    if a.max_per_split:
        tag += f"_cap{a.max_per_split}"
    if (a.subset or a.max_per_split) and a.seed:
        tag += f"_seed{a.seed}"
    if a.tiny_random:
        tag += "_TINYRANDOM"
    if a.fp16_autocast:
        tag += "_fp16"
    return tag


def make_units(df, unit_frames):
    """[(video, [frames...])] in a fixed order: per video, ascending frames, chunked."""
    units = []
    for video, g in df.groupby("video_path", sort=True):
        frames = np.unique(g.decode_frame.to_numpy())
        units.extend((video, frames[i:i + unit_frames].tolist()) for i in range(0, len(frames), unit_frames))
    return units


class CropStream(IterableDataset):
    def __init__(self, rows, units, processor):
        self.rows = rows[["video_path", "decode_frame", "crop_x0", "crop_y0", "crop_x1", "crop_y1"]]
        self.units, self.processor = units, processor

    def __iter__(self):
        from PIL import Image

        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        torch.set_num_threads(1)
        for video, frames in self.units[wid::nw]:
            g = self.rows[(self.rows.video_path == video) & self.rows.decode_frame.isin(frames)]
            by_frame = {}
            for pos, r in zip(g.index, g.itertuples(index=False)):
                by_frame.setdefault(int(r.decode_frame), []).append((pos, r))
            for idx, rgb in decode_frames(video, frames):
                h, w = rgb.shape[:2]
                for pos, r in by_frame.pop(idx):
                    if r.crop_x1 > w or r.crop_y1 > h:
                        raise ValueError(f"crop {r.crop_x0, r.crop_y0, r.crop_x1, r.crop_y1} exceeds {w}x{h}: {video}")
                    crop = Image.fromarray(rgb[r.crop_y0:r.crop_y1, r.crop_x0:r.crop_x1])
                    pv = self.processor(images=[crop], return_tensors="pt")["pixel_values"][0]
                    yield int(pos), pv
            if by_frame:
                raise AssertionError(f"{video}: frames never decoded: {sorted(by_frame)[:5]}")


def main(a):
    t0 = time.time()
    data_sha = sha256_file(a.samples)
    fdir = Path(a.feature_root) / feature_tag(data_sha, a)
    if a.print_dir:
        print(fdir)
        return
    if (fdir / "DONE.json").exists():
        print(f"features already complete: {fdir} (DONE.json present) -- nothing to do", flush=True)
        return
    det = set_determinism(a.seed, a.determinism)
    torch.set_num_threads(a.num_threads)
    df = load_samples(a.samples)
    n_all = len(df)
    df = select(df, a)
    units = make_units(df, a.unit_frames)
    unit_rows = []  # row positions per unit
    key = df.set_index(["video_path", "decode_frame"]).index
    for video, frames in units:
        unit_rows.append(np.flatnonzero(key.isin([(video, f) for f in frames])))
    chunks = [np.concatenate(unit_rows[i:i + a.chunk_units]) for i in range(0, len(units), a.chunk_units)]
    assert sum(map(len, chunks)) == len(df) and len(np.unique(np.concatenate(chunks))) == len(df)
    enc_json = read_json(a.encoder_json) if not a.tiny_random else {}
    definition = {"data_sha256": data_sha, "data_path": str(Path(a.samples).resolve()),
                  "selection": {"subset": a.subset, "stride": a.stride, "max_per_split": a.max_per_split,
                                "seed": a.seed, "rows_selected": len(df), "rows_in_table": n_all},
                  "sample_ids_sha256": hashlib.sha256("\n".join(df.sample_id).encode()).hexdigest(),
                  "unit_frames": a.unit_frames, "chunk_units": a.chunk_units, "n_units": len(units),
                  "n_chunks": len(chunks), "fp16_autocast": a.fp16_autocast, "tiny_random": a.tiny_random,
                  "encoder": {k: enc_json.get(k) for k in ("model_id", "revision", "sha256")}}
    cdir = fdir / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "manifest.json").exists():
        old = read_json(fdir / "manifest.json")
        if old != json.loads(json.dumps(definition, default=str)):
            raise ValueError(f"{fdir}/manifest.json differs from this run's definition; refusing to mix chunks")
    else:
        write_json(fdir / "manifest.json", definition)
    todo = [j for j in range(len(chunks)) if not (cdir / f"chunk_{j:04d}.pt").exists()]
    print(f"rows={len(df)}/{n_all} videos={df.video_path.nunique()} "
          f"unique_frames={df.groupby('video_path').decode_frame.nunique().sum()} units={len(units)} "
          f"chunks={len(chunks)} todo={len(todo)} workers={a.workers} dir={fdir} "
          f"labels={df.label.value_counts().to_dict()}", flush=True)

    # Fork decode workers BEFORE the encoder / CUDA is initialised (fork after CUDA init is unsafe; spawn
    # re-imports torch per worker, which took minutes per worker on the contended dev node).
    from transformers import AutoImageProcessor
    snap = os.environ.get("ENCODER_SNAPSHOT") if a.tiny_random else enc_json["snapshot_path"]
    processor = AutoImageProcessor.from_pretrained(snap, local_files_only=True, use_fast=False)
    batches = None
    if todo:
        todo_units = [units[u] for j in todo for u in range(j * a.chunk_units, min((j + 1) * a.chunk_units, len(units)))]
        loader = DataLoader(CropStream(df, todo_units, processor), batch_size=a.batch_size, num_workers=a.workers,
                            multiprocessing_context="fork" if a.workers > 0 else None,
                            prefetch_factor=4 if a.workers > 0 else None, pin_memory=a.device.startswith("cuda"))
        batches = iter(loader)  # workers start decoding while the encoder loads

    model, processor_check, tokenizer, ident = load_encoder(a.encoder_json, a.tiny_random, a.device)
    if processor_check.to_dict() != processor.to_dict():
        raise AssertionError("worker image processor differs from the encoder's")
    print("encoder", ident["model_id"], ident["revision"], "logit_scale", ident["logit_scale"],
          "logit_bias", ident["logit_bias"], flush=True)

    # ---- images, chunk by chunk (a chunk file is written as soon as all its rows are embedded)
    dim = None
    chunk_of = np.empty(len(df), np.int64)
    for j, rows in enumerate(chunks):
        chunk_of[rows] = j
    pending = {j: {} for j in todo}
    t_img, t_enc, n, next_log = time.time(), 0.0, 0, a.log_every
    n_todo = sum(len(chunks[j]) for j in todo)
    if batches is not None:
        with torch.no_grad():
            for pos, pv in batches:
                te = time.time()
                pv = pv.to(a.device, non_blocking=True)
                if a.fp16_autocast and a.device.startswith("cuda"):
                    with torch.autocast("cuda", dtype=torch.float16):
                        emb = model.get_image_features(pixel_values=pv)
                else:
                    emb = model.get_image_features(pixel_values=pv)
                emb = emb.float().cpu()
                t_enc += time.time() - te
                if not torch.isfinite(emb).all():
                    raise RuntimeError("non-finite image embeddings")
                dim = emb.shape[1]
                for p, e in zip(pos.tolist(), emb):
                    j = int(chunk_of[p])
                    if p in pending[j]:
                        raise AssertionError(f"row {p} embedded twice")
                    pending[j][p] = e
                    if len(pending[j]) == len(chunks[j]):
                        rows = np.sort(chunks[j])
                        tmp = cdir / f".chunk_{j:04d}.pt.tmp"
                        torch.save({"chunk": j, "sample_id": df.sample_id.iloc[rows].tolist(),
                                    "img_emb": torch.stack([pending[j][r] for r in rows])}, tmp)
                        os.replace(tmp, cdir / f"chunk_{j:04d}.pt")
                        del pending[j]
                        print(f"  chunk {j:04d} saved ({len(rows)} rows)", flush=True)
                n += len(pos)
                if n >= next_log:
                    el = time.time() - t_img
                    print(f"  images {n}/{n_todo}  {n / el:.1f} img/s  elapsed {el:.0f}s  encoder busy {t_enc / el:.0%}",
                          flush=True)
                    next_log += a.log_every
        if pending:
            raise RuntimeError(f"incomplete chunks after decoding: {sorted(pending)[:5]}")
    el = time.time() - t_img
    print(f"image embedding done: {n} new rows in {el:.1f}s ({n / max(el, 1e-9):.1f} img/s; "
          f"encoder busy {t_enc / max(el, 1e-9):.0%})", flush=True)

    # ---- assemble
    img = None
    for j in range(len(chunks)):
        c = torch.load(cdir / f"chunk_{j:04d}.pt", weights_only=False)
        rows = np.sort(chunks[j])
        if c["sample_id"] != df.sample_id.iloc[rows].tolist():
            raise AssertionError(f"chunk {j} sample_id mismatch")
        if img is None:
            img = torch.full((len(df), c["img_emb"].shape[1]), float("nan"))
        img[torch.from_numpy(rows)] = c["img_emb"]
    if not torch.isfinite(img).all():
        raise RuntimeError("missing image embeddings after assembly")

    queries = sorted(df.query_text.unique())
    pred_of = df.drop_duplicates("query_text").set_index("query_text").predicate
    counter = [counterpart_query(q, pred_of[q]) for q in queries]
    txt = encode_texts(model, tokenizer, queries, a.device)
    cp_full = torch.full_like(txt, float("nan"))
    have = [i for i, c in enumerate(counter) if c is not None]
    if have:
        cp_full[torch.tensor(have)] = encode_texts(model, tokenizer, [counter[i] for i in have], a.device)
    qindex = {q: i for i, q in enumerate(queries)}
    query_index = torch.tensor([qindex[q] for q in df.query_text], dtype=torch.long)

    resumed = len(todo) < len(chunks)
    out = {
        "sample_id": df.sample_id.tolist(), "label": torch.tensor(df.label.to_numpy()), "split": df.split.tolist(),
        "img_emb": img, "txt_emb": txt, "query_texts": queries, "query_index": query_index,
        "counterpart_texts": counter, "counterpart_emb": cp_full,
        "logit_scale_exp": float(np.exp(ident["logit_scale"])), "logit_bias": ident["logit_bias"],
        "encoder": ident, "data_path": str(Path(a.samples).resolve()), "data_sha256": data_sha,
        "selection": definition["selection"], "definition": definition,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "determinism": det, "runtime": runtime_info(), "resumed_from_existing_chunks": resumed,
        "timing_this_invocation": {"new_rows": n, "image_seconds": el, "encoder_seconds": t_enc},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    torch.save(out, fdir / "features.pt.tmp")
    os.replace(fdir / "features.pt.tmp", fdir / "features.pt")
    meta = {k: v for k, v in out.items() if k not in ("img_emb", "txt_emb", "counterpart_emb", "query_index",
                                                      "label", "split", "sample_id")}
    meta.update({"n_rows": len(df), "feature_file_sha256": sha256_file(fdir / "features.pt"),
                 "seconds_this_invocation": time.time() - t0})
    write_json(fdir / "features.json", meta)
    write_json(fdir / "DONE.json", {"features": str(fdir / "features.pt"), "sha256": meta["feature_file_sha256"],
                                    "n_rows": len(df), "resumed": resumed, "time": time.strftime("%F %T")})
    print(f"saved {fdir / 'features.pt'} sha256={meta['feature_file_sha256']} rows={len(df)} "
          f"in {meta['seconds_this_invocation']:.1f}s (resumed={resumed})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=Path, default=MODEL_DIR.parent / "data/samples.parquet")
    ap.add_argument("--encoder-json", type=Path, default=DEFAULT_ENCODER_JSON)
    ap.add_argument("--feature-root", type=Path, default=MODEL_DIR / "features")
    ap.add_argument("--print-dir", action="store_true", help="only print the feature directory for these args")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6, help="decode/preprocess worker processes (0 = in-process)")
    ap.add_argument("--unit-frames", type=int, default=512, help="distinct frames per decode work unit")
    ap.add_argument("--chunk-units", type=int, default=4, help="units per resumable chunk file")
    ap.add_argument("--num-threads", type=int, default=2, help="torch threads in the main process")
    ap.add_argument("--subset", type=int, default=0, help="stratified subset size (0 = all rows)")
    ap.add_argument("--stride", type=int, default=1, help="keep every k-th sampled frame per episode")
    ap.add_argument("--max-per-split", type=int, default=0, help="seeded row cap per split (0 = no cap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp16-autocast", action="store_true")
    ap.add_argument("--determinism", choices=["strict", "warn"], default="strict")
    ap.add_argument("--tiny-random", action="store_true", help="PLUMBING ONLY: random tiny SigLIP")
    ap.add_argument("--log-every", type=int, default=2000)
    main(ap.parse_args())
