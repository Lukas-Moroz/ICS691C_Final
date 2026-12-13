"""Frame table for the DETECTOR variant (no simulator poses in crops or frame choice).

Same rows/columns as build_bok_tables.py (oracle crops and flags are kept only as an evaluation reference), but the
frames are chosen WITHOUT simulator visibility: every STRIDE-th saved head frame, plus the first HEAD and the last TAIL
saved frames densely, plus the final frame. Columns: frame_rank, n_frames_total, is_final, in_first (first HEAD),
in_tail (last TAIL). rollout_eval/detect_jpeg.py runs OWLv2 on these frames; make_detector_table.py gives detector crops;
the scorer then picks each atom's windows from DETECTOR detections.

usage: python build_det_frames.py --out <new dir> [--stride 9] [--head 10] [--tail 30] [--procs 16] [--only ...]
"""
import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_bok_tables as B  # noqa: E402

BT, L = B.BT, B.L


def one(ep, stride, head, tail):
    run, name, d, done = ep
    rows, extras, info = BT.build_episode(run, name, d, done)
    if info is None:
        return None
    df, ex = pd.DataFrame(rows), pd.DataFrame(extras)
    frames = sorted(df.frame.unique())
    rank = {f: i for i, f in enumerate(frames)}
    df["frame_rank"] = df.frame.map(rank)
    nf = len(frames)
    df["n_frames_total"] = nf
    df["is_final"] = df.frame_rank == nf - 1
    df["in_first"] = df.frame_rank < head
    df["in_tail"] = df.frame_rank >= nf - tail
    keep = (df.frame_rank % stride == 0) | df.in_first | df.in_tail | df.is_final
    return df[keep], ex[keep.to_numpy()], info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=9)
    ap.add_argument("--head", type=int, default=10)
    ap.add_argument("--tail", type=int, default=30)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    eps = [e for e in L.find_episodes(L.RUNS, False) if e[0].startswith(B.TASKS)]
    if a.only:
        eps = [e for e in eps if any(s in f"{e[0]}/{e[1]}" for s in a.only)]
    with Pool(a.procs) as p:
        res = [r for r in p.starmap(one, [(e, a.stride, a.head, a.tail) for e in eps], chunksize=1) if r is not None]
    df = pd.concat([r[0] for r in res], ignore_index=True)
    ex = pd.concat([r[1] for r in res], ignore_index=True)
    ep = pd.DataFrame([r[2] for r in res])
    assert df.sample_id.is_unique and df.sample_id.equals(ex.sample_id)
    a.out.mkdir(parents=True)
    for p_, t in (("samples.parquet", df), ("samples_extra.parquet", ex), ("episodes.parquet", ep)):
        t.to_parquet(a.out / p_, index=False)
    man = {"args": {k: str(v) for k, v in vars(a).items()}, "n_rows": len(df), "n_frames": int(df.image_path.nunique()),
           "n_episodes": len(ep), "by_task": ep.task.value_counts().to_dict(),
           "sha256": {p_: hashlib.sha256((a.out / p_).read_bytes()).hexdigest()
                      for p_ in ("samples.parquet", "samples_extra.parquet", "episodes.parquet")}}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("n_rows", "n_frames", "n_episodes", "by_task")}))


if __name__ == "__main__":
    main()
