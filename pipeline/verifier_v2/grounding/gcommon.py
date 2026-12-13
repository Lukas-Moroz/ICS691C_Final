"""Shared helpers for verifier_v2/grounding (non-privileged, detector-based crops).

* query nouns are parsed from `query_text` only (the robot knows its query; no simulator information is used);
* the padding rule is the oracle rule of ../data/scripts/common.py::crop_from_raw (copied verbatim, W = 720):
      pad = max(8, 0.25 * longest side of the raw box); crop = clip(floor(lo - pad), ceil(hi + pad), 0, 720)
* `deflate_crop` inverts that rule to recover an approximate raw (unpadded) reference box from an oracle crop,
  for datasets whose sidecar does not store raw boxes (inside_v2, toggled_v1). It is exact up to +-1 px of rounding
  when no crop side touches the image border, and approximate otherwise (validated on open_hard, RESULTS.md).
"""
import re
import sys
from pathlib import Path

import numpy as np

# Absolute paths, so a frozen copy of this code (GPU job: RUN_DIR/code) resolves the same data/selection files.
V2 = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
HERE = V2 / "grounding"
# model/common.py is APPENDED to sys.path: a frozen copy next to the running script (RUN_DIR/code/common.py) wins.
sys.path.append(str(V2 / "model"))
import common as model_common  # noqa: E402  (decode_frames, load_samples, sha256_file, write_json, ...)

W_HEAD = 720
DATASETS = {
    "open_hard": V2 / "train_sets/open_hard",
    "inside_v2": V2 / "train_sets/inside_v2",
    "toggled_v1": V2 / "train_sets/toggled_v1",
}
QUERY_PATTERNS = [  # (predicate, regex) -> noun groups in argument order
    ("open", re.compile(r"^the (.+) is open\.?$")),
    ("inside", re.compile(r"^the (.+) is inside the (.+?)\.?$")),
    ("ontop", re.compile(r"^the (.+) is on top of the (.+?)\.?$")),
    ("toggled_on", re.compile(r"^the (.+) is turned on\.?$")),
]


def query_nouns(predicate, query_text):
    """Noun phrases for the objects in a query, in argument order (e.g. ['tupperware', 'fridge'])."""
    q = query_text.strip().lower()
    for pred, rx in QUERY_PATTERNS:
        if pred == predicate:
            m = rx.match(q)
            if not m:
                raise ValueError(f"query {query_text!r} does not match the {predicate} template")
            return list(m.groups())
    raise ValueError(f"no query template for predicate {predicate}")


def pad_box(raw, w=W_HEAD, h=W_HEAD):
    """Oracle padding rule (crop_from_raw) applied to a raw box -> int crop (x0, y0, x1, y1)."""
    raw = np.asarray(raw, dtype=np.float64)
    low, high = raw[:2], raw[2:]
    pad = max(8, 0.25 * float((high - low).max()))
    lo = np.floor(low - pad)
    hi = np.ceil(high + pad)
    return (int(np.clip(lo[0], 0, w)), int(np.clip(lo[1], 0, h)), int(np.clip(hi[0], 0, w)), int(np.clip(hi[1], 0, h)))


def deflate_crop(crop, w=W_HEAD, h=W_HEAD):
    """Approximate inverse of pad_box. Returns (box, exact) where exact=True if no side touches the border."""
    x0, y0, x1, y1 = (float(v) for v in crop)
    touch = [x0 <= 0, y0 <= 0, x1 >= w, y1 >= h]
    # unclipped extent E = M + 2 pad (+ <=2 px rounding); pad = max(8, M/4)  ->  M = (E - 1) / 1.5 if M >= 32
    ext = max(x1 - x0, y1 - y0) - 1.0
    m = ext / 1.5 if ext / 1.5 >= 32 else ext - 16
    pad = max(8.0, 0.25 * m)
    box = [x0 if touch[0] else x0 + pad, y0 if touch[1] else y0 + pad,
           x1 if touch[2] else x1 - pad, y1 if touch[3] else y1 - pad]
    if box[2] <= box[0]:
        box[0], box[2] = x0, x1
    if box[3] <= box[1]:
        box[1], box[3] = y0, y1
    return tuple(box), not any(touch)


def clip_box(b, w=W_HEAD, h=W_HEAD):
    return (min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_in(a, b):
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def union_box(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def dataset_prompts(frames_df):
    """Fixed, sorted prompt vocabulary = every query noun in the given samples table(s)."""
    nouns = set()
    for pred, q in frames_df[["predicate", "query_text"]].drop_duplicates().itertuples(index=False):
        nouns.update(query_nouns(pred, q))
    return sorted(nouns)
