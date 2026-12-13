"""Summarize a shadow run directory (stdlib only):  python3 summarize.py <OUT>
Reads <OUT>/shadow/<episode>/{meta,summary}.json and <OUT>/json/<episode>.json; writes <OUT>/SUMMARY.md + summary.json.
Partial / superseded attempts (<episode>.partial-*, .superseded-*) are counted, never mixed into the table.
"""

import glob
import json
import os
import sys


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main(out):
    rows, partial = [], []
    for d in sorted(glob.glob(os.path.join(out, "shadow", "*"))):
        if not os.path.isdir(d):
            continue
        base = os.path.basename(d)
        if ".partial-" in base or ".superseded-" in base:
            partial.append(base)
            continue
        meta, summ = load(os.path.join(d, "meta.json")) or {}, load(os.path.join(d, "summary.json"))
        res = load(os.path.join(out, "json", base + ".json")) or {}
        atoms = {}
        for a in meta.get("atoms", []):
            k = a["key"]
            tr = (summ or {}).get("transitions", {}).get(k, [])
            atoms[k] = {"status": a["status"], "objects": a["objects"],
                        "first_true": (summ or {}).get("first_true_step", {}).get(k),
                        "n_transitions": len(tr), "transitions": tr,
                        "final": (summ or {}).get("final", {}).get(k)}
        rows.append({"episode": base, "done": os.path.exists(os.path.join(d, "DONE")),
                     "render_suspect": os.path.exists(os.path.join(d, "RENDER_SUSPECT")),
                     "steps": (summ or {}).get("steps"), "frames": (summ or {}).get("frames"),
                     "wall_s": (summ or {}).get("wall_s"), "pred_ms_mean": (summ or {}).get("pred_ms_mean"),
                     "success": res.get("success"), "q_final": (res.get("q_score") or {}).get("final"),
                     "host": meta.get("host"), "atoms": atoms})
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"episodes": rows, "partial_attempts": partial}, f, indent=1)
    lines = [f"# Shadow run summary: {out}", "",
             "| episode | done | steps | frames | success | q | wall min | pred ms | render? |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['episode']} | {r['done']} | {r['steps']} | {r['frames']} | {r['success']} | {r['q_final']} | "
                     f"{round(r['wall_s'] / 60, 1) if r['wall_s'] else None} | {r['pred_ms_mean']} | "
                     f"{'SUSPECT' if r['render_suspect'] else 'ok'} |")
    lines += ["", "Per-atom simulator truth (first true step, number of value changes, final value; null = unknown):", ""]
    for r in rows:
        lines.append(f"**{r['episode']}**")
        for k, a in r["atoms"].items():
            lines.append(f"- `{k}` [{a['status']}] first_true={a['first_true']} changes={a['n_transitions']} "
                         f"final={a['final']} {a['transitions'][:6]}")
        lines.append("")
    lines.append(f"Partial/superseded attempts kept aside: {len(partial)} {partial}")
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
