"""Best-of-K rollout tables: the first N and last N logged head frames of every finished episode, every goal atom.

Reuses rollout_eval/build_tables.py (not edited; imported) with three changes, all set here:
  * every inside(item, container) goal atom is emitted (build_tables only emits can_of_soda / tupperware items);
    query text "the <item> is inside the <container>", categories with '_' -> ' ', exactly as the training tables
    (checked 2026-12-07 against bestofk/inside_new/pool for tasks 1, 7, 12).
  * task ids for preparing_lunch_box (12) and picking_up_toys (7) added to rolllib.TASK_INFO (as the label pool).
  * frames (superset, so either estimated-q rule of DESIGN.md can be computed): per atom the first N and last N
    saved head frames, the atom's last N VISIBLE frames anywhere in the episode, and the final saved frame
    (columns window_first, window_last, window_lastvis, is_final; N = 10). Changed 2026-12-07 after the visibility
    scan (DESIGN.md); v1 (first/last only) kept as build_bok_tables.py.v1.
Only runs of the four best-of-K tasks are read. Truth labels (simulator) are kept for per-atom accuracy only; they are
never an input to the estimated q.

usage: python build_bok_tables.py --out <new dir> [--n 10] [--procs 16] [--only SUBSTR ...]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

V = Path("/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2")
sys.path.insert(0, str(V / "rollout_eval"))
import build_tables as BT  # noqa: E402
import rolllib as L  # noqa: E402

TASKS = ("preparing_lunch_box", "picking_up_toys", "picking_up_trash", "turning_on_radio", "boxing_books_up_for_storage",
         "sorting_vegetables", "collecting_childrens_toys", "putting_dishes_away_after_cleaning")  # 2026-12-07 scale-up (pilot q > 0); task 11 RESERVED held-out
L.TASK_INFO.setdefault("preparing_lunch_box", (12, "house_double_floor_lower"))
L.TASK_INFO.setdefault("picking_up_toys", (7, "house_double_floor_lower"))
L.TASK_INFO.setdefault("boxing_books_up_for_storage", (23, "house_double_floor_upper"))  # RESERVED held-out task: rollouts are test-only; never in classifier training
L.TASK_INFO.setdefault("sorting_vegetables", (20, "house_single_floor"))
L.TASK_INFO.setdefault("collecting_childrens_toys", (21, "house_single_floor"))
L.TASK_INFO.setdefault("putting_dishes_away_after_cleaning", (11, "house_single_floor"))  # RESERVED held-out task: rollouts are test-only
assert L.TASK_INFO["picking_up_trash"][0] == 1 and L.TASK_INFO["turning_on_radio"][0] == 0


def all_goal_atoms(meta):
    po = meta["pose_objects"]
    out = []
    for a in meta["atoms"]:
        if a.get("status") != "ok":
            continue
        pred, args = a["pred"], a["args"]
        if pred in ("toggled_on", "open"):
            obj = po[args[0]]
            q = {"toggled_on": "the {} is turned on", "open": "the {} is open"}[pred].format(
                BT.disp(obj["category"]).replace("_", " "))
            out.append(dict(key=a["key"], pred=pred, args=args, objects=a["objects"], cats=[obj["category"]], query=q))
        elif pred == "inside" and args[0] in po and args[1] in po:
            ia, ca = po[args[0]], po[args[1]]
            q = f"the {BT.disp(ia['category']).replace('_', ' ')} is inside the {BT.disp(ca['category']).replace('_', ' ')}"
            out.append(dict(key=a["key"], pred=pred, args=args, objects=a["objects"],
                            cats=[ia["category"], ca["category"]], query=q))
        else:
            raise SystemExit(f"unhandled goal atom {a['key']} in {meta['episode']}")
    return out


BT.atoms_of_interest = all_goal_atoms


def one(ep, n=10):
    """All frames of one episode -> keep rows in any window: first n / last n frames (window_first, window_last),
    the atom's last n visible frames (window_lastvis), and the final saved frame (is_final)."""
    run, name, d, done = ep
    rows, extras, info = BT.build_episode(run, name, d, done)
    if info is None:
        return None
    df, ex = pd.DataFrame(rows), pd.DataFrame(extras)
    frames = sorted(df.frame.unique())
    rank = {f: i for i, f in enumerate(frames)}
    df["frame_rank"] = df.frame.map(rank)
    nf = len(frames)
    df["window_first"] = df.frame_rank < n
    df["window_last"] = df.frame_rank >= nf - n
    df["is_final"] = df.frame_rank == nf - 1
    vis = ~df["flags"].str.contains("not_visible")
    df["window_lastvis"] = False
    vrows = df[vis].sort_values("frame_rank").groupby("args", sort=False).tail(n).index
    df.loc[vrows, "window_lastvis"] = True
    keep = df.window_first | df.window_last | df.window_lastvis | df.is_final
    return df[keep], ex[keep.to_numpy()], info


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    eps = [e for e in L.find_episodes(L.RUNS, False) if e[0].startswith(TASKS)]
    if a.only:
        eps = [e for e in eps if any(s in f"{e[0]}/{e[1]}" for s in a.only)]
    with Pool(a.procs) as p:
        res = [r for r in p.starmap(one, [(e, a.n) for e in eps], chunksize=1) if r is not None]
    df = pd.concat([r[0] for r in res], ignore_index=True)
    ex = pd.concat([r[1] for r in res], ignore_index=True)
    ep = pd.DataFrame([r[2] for r in res])
    assert df.sample_id.is_unique and ep.episode_id.is_unique and df.sample_id.equals(ex.sample_id)
    a.out.mkdir(parents=True)
    for p_, t in (("samples.parquet", df), ("samples_extra.parquet", ex), ("episodes.parquet", ep)):
        t.to_parquet(a.out / p_, index=False)
    vis = ~df["flags"].str.contains("not_visible")
    man = {"args": {k: str(v) for k, v in vars(a).items()}, "n_rows": len(df), "n_visible_rows": int(vis.sum()),
           "n_episodes": len(ep), "by_task": ep.task.value_counts().to_dict(),
           "episodes": sorted(f"{r}/{e}" for r, e in zip(ep.run, ep.episode)),
           "sha256": {p_: hashlib.sha256((a.out / p_).read_bytes()).hexdigest()
                      for p_ in ("samples.parquet", "samples_extra.parquet", "episodes.parquet")}}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("n_rows", "n_visible_rows", "n_episodes", "by_task")}))


if __name__ == "__main__":
    main()
