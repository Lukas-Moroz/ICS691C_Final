"""Offline load check for the candidate open-vocabulary detectors (run inside the SIF via grounding_exec).

Usage: load_check.py OUT_JSON SNAPSHOT [SNAPSHOT ...]
For every snapshot: sha256 of every file (compared with the upstream LFS sha256 parsed from logs/DOWNLOAD.log),
offline load with transformers (HF_HUB_OFFLINE=1), one real decoded head frame, CPU latency, top detections.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import detector as det  # noqa: E402
sys.path.insert(0, str(HERE.parent / "model"))
from common import decode_frames, runtime_info, sha256_file  # noqa: E402

out_json = Path(sys.argv[1])
snaps = [Path(p) for p in sys.argv[2:]]
assert os.environ.get("HF_HUB_OFFLINE") == "1", "must run offline"

upstream = {}
cur = None
for line in (HERE / "logs/DOWNLOAD.log").read_text().splitlines():
    m = re.match(r"resolved sha (\w+)", line)
    if m:
        cur = m.group(1)
    m = re.match(r"remote (\S+) (\d+) (\w+)$", line)
    if m and m.group(3) != "None":
        upstream[(cur, m.group(1))] = m.group(3)

import torch  # noqa: E402
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
import pandas as pd  # noqa: E402
d = pd.read_parquet(HERE.parent / "train_sets/open_hard/samples.parquet",
                    columns=["video_path", "frame", "object_category", "split"])
r = d[(d.split == "train") & (d.object_category == "fridge")].iloc[0]
frame = next(decode_frames(r.video_path, [int(r.frame)]))[1]
report = {"runtime": runtime_info(), "probe_frame": {"video_path": r.video_path, "frame": int(r.frame),
                                                     "shape": list(frame.shape)}, "models": []}
for snap in snaps:
    rev = snap.name
    files = {}
    for p in sorted(snap.iterdir()):
        files[p.name] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    lfs_ok = {n: files[n]["sha256"] == upstream[(rev, n)] for n in files if (rev, n) in upstream}
    assert lfs_ok and all(lfs_ok.values()), lfs_ok
    t0 = time.time()
    model = det.Detector(snap, device="cpu")
    load_s = time.time() - t0
    q = ["fridge", "cabinet", "microwave"]
    model.detect([frame], q)  # warm-up
    times = []
    for _ in range(2):
        t0 = time.time()
        dets = model.detect([frame], q)[0]
        times.append(time.time() - t0)
    top = {p: v[:3] for p, v in dets.items()}
    report["models"].append({"snapshot": str(snap), "revision": rev, "class": model.kind, "files": files,
                             "upstream_lfs_sha256_matched": sorted(k for k, v in lfs_ok.items() if v),
                             "load_s": load_s, "cpu_s_per_frame": times, "n_dets_kept": {p: len(v) for p, v in dets.items()},
                             "top5": top, "ok": True})
    print(json.dumps({"rev": rev, "kind": model.kind, "load_s": load_s, "cpu_s": times, "top": top}), flush=True)
out_json.write_text(json.dumps(report, indent=1, default=str) + "\n")
print("wrote", out_json)
