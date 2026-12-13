"""INSIDE labels for tasks recorded with unpublished asset versions, using the LATEST installed 3D models.

Runs data_relational/expand_inside.py's build path with three changes and nothing else:
  1. geometry(): if no checksum-matched (recording-era) asset exists, fall back to the installed
     behavior-1k-assets 3.9.0 USD of the same model. Every fallback is written to <out>/asset_fallback.json.
  2. TASKS gains the task's (subjects, container) groups from inspect_report.json (goal atoms, wildcards expanded).
  3. Downloads/state caches live under bestofk/labels (writable), not data_relational.
Then the end-of-demo check: every demonstration completed its task, so every goal `inside` pair must be TRUE
(label_geometry == 1) on the episode's last frame. Result in <out>/end_check.json; a task passes only if all
checked pairs end TRUE.
usage: python build_latest.py <task> <out_dir> [--limit N] [--workers W]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
L = V / "bestofk/labels"


def _patch():
    sys.path[:0] = [str(V / "data_relational"), str(V / "data/scripts")]
    import build_inside as BI
    import expand_inside as EI
    if getattr(BI, "_latest_patched", False):
        return BI, EI
    orig = BI.geometry

    def geometry_latest(category, model, expected, container=None):
        try:
            return orig(category, model, expected, container)
        except ValueError:
            asset = BI.ASSETS / f"behavior-1k-assets/objects/{category}/{model}/usd/{model}.encrypted.usd"
            if not asset.is_file():
                raise
            with BI.open_asset(asset) as (stage, md5):
                rec = {"category": category, "model": model, "recording_md5": expected, "used_md5": md5,
                       "used_path": str(asset)}
                (L / "fallback_log.jsonl").open("a").write(json.dumps(rec) + "\n")
                return BI.read_geometry(stage, container)

    BI.geometry = geometry_latest
    EI.geometry = geometry_latest
    # Older recordings (1.2.0-alpha, and some 3.8.0) omit the `fixed_base` init arg. OmniGibson's DatasetObject
    # default is fixed_base=False, so read it with that default. build_episode is otherwise byte-identical: its
    # source is re-executed with only these two subscripts rewritten.
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(BI.build_episode))
    new = src.replace('args[n]["fixed_base"]', 'args[n].get("fixed_base", False)')
    new = new.replace('args[name]["fixed_base"]', 'args[name].get("fixed_base", False)')
    assert new != src and '["fixed_base"]' not in new
    exec(compile(new, BI.__file__, "exec"), BI.__dict__)
    EI.build_episode = BI.build_episode  # expand_inside imported the name; point it at the rewritten function
    EI.HERE = L                      # state cache -> bestofk/labels/inside_v2_states (writable)
    BI._latest_patched = True
    return BI, EI


def _worker_init():
    _patch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--drop-subject", action="append", default=[],
                    help="subject synset to drop (e.g. an articulated subject the builder cannot pose); logged")
    a = ap.parse_args()
    BI, EI = _patch()
    import pandas as pd

    rep = json.loads((L / "inspect_report.json").read_text())[str(a.task)]
    groups = {}
    for subj, cont, pol in rep["pairs"]:
        if subj not in groups.setdefault(cont, []):  # goal_atoms repeats a pair (wildcard + explicit atom)
            groups[cont].append(subj)
    EI.TASKS[a.task] = (rep["task_name"], [(tuple(s), c) for c, s in groups.items()])

    # The builder supports fixed cavities only (no drawers / articulated cavities / multi-link objects). Inspect the
    # first episode, drop pairs whose subject or container geometry is unsupported, and log what was dropped.
    m0, _, _, _, p0, s0 = next(EI.task_inputs(a.task, L, None, 1))
    EI.inspect_episode(m0, p0, s0)
    bad = {syn: i.get("geometry") for syn, i in m0["assets"].items() if i.get("geometry") != "supported"}
    for syn in a.drop_subject:
        bad.setdefault(syn, "dropped_as_subject: articulated item (builder supports rigid subjects only)")
    kept = {c: [x for x in s if x not in bad] for c, s in groups.items() if c not in bad or c in a.drop_subject}
    kept = {c: s for c, s in kept.items() if s}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    drop = {"unsupported_geometry": bad, "pairs_before": sum(len(s) for s in groups.values()),
            "pairs_kept": sum(len(s) for s in kept.values())}
    (a.out.parent / f"{a.out.name}.dropped.json").write_text(json.dumps(drop, indent=1))
    print(json.dumps(drop), flush=True)
    if not kept:
        print(f"SKIP task {a.task}: no supported pairs", flush=True)
        return
    EI.TASKS[a.task] = (rep["task_name"], [(tuple(s), c) for c, s in kept.items()])

    jobs = []
    for manifest, raw, ep, depth_meta, pairs, scene in EI.task_inputs(a.task, L, None, a.limit):
        EI.inspect_episode(manifest, pairs, scene)
        for path in (ep.video_path, ep.data_path, ep.ann_path, ep.depth_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not ep.state_path.is_file():
            ep.state_path.parent.mkdir(exist_ok=True)
            tmp = ep.state_path.with_suffix(".part.npz")
            EI.extract_states(str(raw), str(tmp))
            tmp.replace(ep.state_path)
        jobs.append((a.task, ep, manifest["split"], depth_meta, pairs, L))
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn"),
                             initializer=_worker_init) as ex:
        results = list(ex.map(EI.build_job, jobs))
    rows, extras = zip(*(s for batch in results for s in batch))
    samples, extra = pd.DataFrame(rows, columns=EI.README_COLS), pd.DataFrame(extras)
    EI.write_tables(a.out, samples, extra)

    # provenance: which models used the latest-version fallback
    fb = {}
    if (L / "fallback_log.jsonl").exists():
        for line in (L / "fallback_log.jsonl").read_text().splitlines():
            r = json.loads(line)
            fb[r["model"]] = r
    (a.out / "asset_fallback.json").write_text(json.dumps(fb, indent=1))

    # end-of-demo check on the last frame of every (episode, pair)
    df = samples[["sample_id", "episode_id", "frame", "args"]].merge(extra, on="sample_id")
    lab = "label_geometry" if "label_geometry" in df.columns else None
    checks = []
    for (ep, args), g in df.groupby(["episode_id", "args"]):
        last = g.sort_values("frame").iloc[-1]
        checks.append({"episode": int(ep), "pair": args, "last_frame": int(last.frame),
                       "label_last": None if lab is None else int(last[lab])})
    ok = [c for c in checks if c["label_last"] == 1]
    res = {"task": a.task, "pairs_checked": len(checks), "true_at_end": len(ok),
           "pass": bool(checks) and len(ok) == len(checks), "extra_columns": list(extra.columns), "checks": checks}
    (a.out / "end_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "checks"}), flush=True)


if __name__ == "__main__":
    main()
