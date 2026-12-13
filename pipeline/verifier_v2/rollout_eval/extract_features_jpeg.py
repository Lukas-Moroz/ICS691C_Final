"""Frozen SigLIP image/text embeddings for a rollout_eval table (JPEG frames) -- chunked, resumable.

JPEG counterpart of model/extract_features.py (which only reads mp4 via PyAV and whose common.load_samples rejects
split='rollout'). Same encoder (load_encoder from model/common.py, ENCODER.json, eager fp32), same preprocessing:
    crop = PIL.Image.fromarray(rgb[y0:y1, x0:x1]);  pixel_values = AutoImageProcessor(use_fast=False)(images=[crop])
(the processor is applied to ONE crop at a time, exactly as CropStream does), same get_image_features / get_text_features,
same query-text embeddings. Output `features.pt` has the same keys as model/extract_features.py output, so
train.build_inputs / zero_shot work on it unchanged.

Selection: by default only rows without the `not_visible` flag are embedded (the verifier is applied to visible frames; the
latch/tracker skips not_visible frames, as in v3_joint). --include-not-visible embeds those rows too (full-frame crops).

Output: <feature-root>/<table-sha16>[_vis|_all][_subN]/{manifest.json, chunks/, features.pt, features.json, DONE.json}
Usage: extract_features_jpeg.py --samples tables/oracle_v1/samples.parquet [--device cuda] [--workers 6] [--subset N]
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
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(V2 / "model"))
from common import (DEFAULT_ENCODER_JSON, counterpart_query, encode_texts, load_encoder, read_json,  # noqa: E402
                    runtime_info, set_determinism, sha256_file, write_json)

REQUIRED = ["sample_id", "label", "split", "image_path", "crop_x0", "crop_y0", "crop_x1", "crop_y1", "query_text", "predicate",
            "flags"]


def load_table(path):
    df = pd.read_parquet(path)
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"{path}: missing columns {miss}")
    if not df.sample_id.is_unique:
        raise ValueError("sample_id not unique")
    if set(df.label.unique()) - {-1, 0, 1}:
        raise ValueError("labels outside {-1,0,1}")
    for c in ("crop_x0", "crop_y0", "crop_x1", "crop_y1", "label"):
        df[c] = df[c].astype(np.int64)
    if ((df.crop_x1 - df.crop_x0) < 1).any() or ((df.crop_y1 - df.crop_y0) < 1).any() or (df[["crop_x0", "crop_y0"]] < 0).any().any():
        raise ValueError("bad crop boxes")
    df["flags"] = df["flags"].fillna("").astype(str)
    return df


def crop_pixel_values(rgb, box, processor):
    """rgb: HxWx3 uint8; box (x0, y0, x1, y1) -> (3,384,384) float tensor. Identical to extract_features.CropStream."""
    from PIL import Image

    x0, y0, x1, y1 = box
    h, w = rgb.shape[:2]
    if x1 > w or y1 > h:
        raise ValueError(f"crop {box} exceeds {w}x{h}")
    crop = Image.fromarray(rgb[y0:y1, x0:x1])
    return processor(images=[crop], return_tensors="pt")["pixel_values"][0]


class JpegCrops(Dataset):
    def __init__(self, rows, processor):
        self.rows = rows[["image_path", "crop_x0", "crop_y0", "crop_x1", "crop_y1"]].reset_index(drop=True)
        self.processor = processor
        self._cache = (None, None)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image

        r = self.rows.iloc[i]
        if self._cache[0] != r.image_path:
            self._cache = (r.image_path, np.asarray(Image.open(r.image_path).convert("RGB")))
        torch.set_num_threads(1)
        return i, crop_pixel_values(self._cache[1], (int(r.crop_x0), int(r.crop_y0), int(r.crop_x1), int(r.crop_y1)),
                                    self.processor)


def main(a):
    t0 = time.time()
    data_sha = sha256_file(a.samples)
    df_all = load_table(a.samples)
    df = df_all if a.include_not_visible else df_all[~df_all["flags"].str.contains("not_visible", regex=False)]
    if a.subset:
        df = df.sample(min(a.subset, len(df)), random_state=a.seed).sort_index()
    df = df.reset_index(drop=True)
    tag = data_sha[:16] + ("_all" if a.include_not_visible else "_vis") + (f"_sub{a.subset}" if a.subset else "")
    fdir = Path(a.feature_root) / tag
    if a.print_dir:
        print(fdir)
        return
    if (fdir / "DONE.json").exists():
        print(f"features already complete: {fdir}", flush=True)
        return
    det = set_determinism(a.seed, a.determinism)
    torch.set_num_threads(a.num_threads)
    chunks = [np.arange(i, min(i + a.chunk_rows, len(df))) for i in range(0, len(df), a.chunk_rows)]
    enc_json = read_json(a.encoder_json)
    definition = {"data_sha256": data_sha, "data_path": str(Path(a.samples).resolve()),
                  "selection": {"include_not_visible": a.include_not_visible, "subset": a.subset, "seed": a.seed,
                                "rows_selected": len(df), "rows_in_table": len(df_all)},
                  "sample_ids_sha256": hashlib.sha256("\n".join(df.sample_id).encode()).hexdigest(),
                  "chunk_rows": a.chunk_rows, "n_chunks": len(chunks), "fp16_autocast": False,
                  "encoder": {k: enc_json.get(k) for k in ("model_id", "revision", "sha256")}}
    cdir = fdir / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "manifest.json").exists():
        if read_json(fdir / "manifest.json") != json.loads(json.dumps(definition, default=str)):
            raise ValueError(f"{fdir}/manifest.json differs from this run's definition; refusing to mix chunks")
    else:
        write_json(fdir / "manifest.json", definition)
    todo = [j for j in range(len(chunks)) if not (cdir / f"chunk_{j:04d}.pt").exists()]
    print(f"rows={len(df)}/{len(df_all)} images={df.image_path.nunique()} chunks={len(chunks)} todo={len(todo)} "
          f"workers={a.workers} dir={fdir} labels={df.label.value_counts().to_dict()}", flush=True)

    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(enc_json["snapshot_path"], local_files_only=True, use_fast=False)
    batches = None
    if todo:
        todo_rows = np.concatenate([chunks[j] for j in todo])
        loader = DataLoader(JpegCrops(df.iloc[todo_rows], processor), batch_size=a.batch_size, shuffle=False,
                            num_workers=a.workers, multiprocessing_context="fork" if a.workers > 0 else None,
                            prefetch_factor=4 if a.workers > 0 else None, pin_memory=a.device.startswith("cuda"))
        batches = iter(loader)  # fork workers BEFORE the encoder / CUDA is initialised
        order = todo_rows
    model, processor_check, tokenizer, ident = load_encoder(a.encoder_json, False, a.device)
    if processor_check.to_dict() != processor.to_dict():
        raise AssertionError("worker image processor differs from the encoder's")
    print("encoder", ident["model_id"], ident["revision"], flush=True)
    chunk_of = np.empty(len(df), np.int64)
    for j, rows in enumerate(chunks):
        chunk_of[rows] = j
    pending = {j: {} for j in todo}
    n, t_img, t_enc = 0, time.time(), 0.0
    if batches is not None:
        with torch.no_grad():
            for pos, pv in batches:
                te = time.time()
                emb = model.get_image_features(pixel_values=pv.to(a.device)).float().cpu()
                t_enc += time.time() - te
                if not torch.isfinite(emb).all():
                    raise RuntimeError("non-finite image embeddings")
                for p, e in zip(pos.tolist(), emb):
                    gp = int(order[p])
                    j = int(chunk_of[gp])
                    pending[j][gp] = e
                    if len(pending[j]) == len(chunks[j]):
                        rows = np.sort(chunks[j])
                        tmp = cdir / f".chunk_{j:04d}.pt.tmp"
                        torch.save({"chunk": j, "sample_id": df.sample_id.iloc[rows].tolist(),
                                    "img_emb": torch.stack([pending[j][r] for r in rows])}, tmp)
                        os.replace(tmp, cdir / f"chunk_{j:04d}.pt")
                        del pending[j]
                        print(f"  chunk {j:04d} saved ({len(rows)} rows)", flush=True)
                n += len(pos)
                if n % (a.batch_size * 20) < a.batch_size:
                    el = time.time() - t_img
                    print(f"  images {n}  {n / el:.1f} img/s  elapsed {el:.0f}s", flush=True)
        if pending:
            raise RuntimeError(f"incomplete chunks: {sorted(pending)[:5]}")
    el = time.time() - t_img
    print(f"image embedding done: {n} new rows in {el:.1f}s", flush=True)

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
    resumed = len(todo) < len(chunks)
    out = {"sample_id": df.sample_id.tolist(), "label": torch.tensor(df.label.to_numpy()), "split": df.split.tolist(),
           "img_emb": img, "txt_emb": txt, "query_texts": queries,
           "query_index": torch.tensor([qindex[q] for q in df.query_text], dtype=torch.long),
           "counterpart_texts": counter, "counterpart_emb": cp_full,
           "logit_scale_exp": float(np.exp(ident["logit_scale"])), "logit_bias": ident["logit_bias"], "encoder": ident,
           "data_path": str(Path(a.samples).resolve()), "data_sha256": data_sha, "selection": definition["selection"],
           "definition": definition, "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           "determinism": det, "runtime": runtime_info(), "resumed_from_existing_chunks": resumed,
           "frame_source": "jpeg (rollout_eval/extract_features_jpeg.py)",
           "timing_this_invocation": {"new_rows": n, "image_seconds": el, "encoder_seconds": t_enc},
           "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    torch.save(out, fdir / "features.pt.tmp")
    os.replace(fdir / "features.pt.tmp", fdir / "features.pt")
    meta = {k: v for k, v in out.items() if k not in ("img_emb", "txt_emb", "counterpart_emb", "query_index", "label", "split",
                                                      "sample_id")}
    meta.update({"n_rows": len(df), "feature_file_sha256": sha256_file(fdir / "features.pt"),
                 "seconds_this_invocation": time.time() - t0})
    write_json(fdir / "features.json", meta)
    write_json(fdir / "DONE.json", {"features": str(fdir / "features.pt"), "sha256": meta["feature_file_sha256"],
                                    "n_rows": len(df), "resumed": resumed, "time": time.strftime("%F %T")})
    print(f"saved {fdir / 'features.pt'} rows={len(df)} in {meta['seconds_this_invocation']:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--encoder-json", type=Path, default=DEFAULT_ENCODER_JSON)
    ap.add_argument("--feature-root", type=Path, default=HERE / "features")
    ap.add_argument("--print-dir", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk-rows", type=int, default=2048)
    ap.add_argument("--num-threads", type=int, default=2)
    ap.add_argument("--include-not-visible", action="store_true")
    ap.add_argument("--subset", type=int, default=0, help="CPU tests: random subset of N rows (seeded)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--determinism", choices=["strict", "warn"], default="strict")
    main(ap.parse_args())
