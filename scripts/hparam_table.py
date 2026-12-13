"""Hyperparameter search table for the predicate classifier, from the frozen grid-search results.

Reads the leave-one-task-out (LOTO) selection files written by pipeline/verifier_v2/jobs logic
(`phase2_joint_report.py` over `loto_v3.py run`), one per SigLIP encoder:
    data/frozen/all_tasks_checkpoint_20261203/{so400m,base}/loto/strict.json
and the grid definition and fixed settings in pipeline/verifier_v2/model/experiments/v3_joint/loto_v3.py.

Writes <out>/hparam_search.md, <out>/hparam_space.tex, <out>/hparam_ranking.csv.
usage: python scripts/hparam_table.py --out outputs/hparam
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline/verifier_v2/model/experiments/v3_joint"))
from loto_v3 import FIXED, TIE_EPS, all_configs  # noqa: E402

ENCODERS = {"so400m": "google/siglip-so400m-patch14-384", "base": "google/siglip-base-patch16-384"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/frozen"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, sel, folds = [], {}, {}
    for enc in ENCODERS:
        s = json.loads((Path(a.root) / f"all_tasks_checkpoint_20261203/{enc}/loto/strict.json").read_text())
        folds[enc] = s["folds"]
        sel[enc] = s["selected"]
        for rank, r in enumerate(s["results"], 1):
            c = r["config"]
            rows.append({"encoder": enc, "rank": rank, "config_id": r["config_id"], "head": c["head"],
                         "hidden": c["hidden"], "dropout": c["dropout"], "weight_decay": c["weight_decay"],
                         "epochs": c["epochs"], "macro_bacc": round(r["macro_bacc"], 4),
                         "macro_auroc": round(r["macro_auroc"], 4),
                         "selected": r["config_id"] == s["selected"]["config_id"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "hparam_ranking.csv", index=False)

    # the grid that was searched = the declared grid restricted to the valid input (A)
    grid = [c for c in all_configs() if c["input"] == "A"]
    for enc in ENCODERS:
        searched = set(df[df.encoder == enc].config_id)
        assert searched == {c["id"] for c in grid}, f"{enc}: searched configs differ from the declared grid"
    assert folds["so400m"] == folds["base"]
    n_cfg, n_fold = len(grid), len(folds["so400m"])
    so, ba = sel["so400m"]["config"], sel["base"]["config"]

    def v(c, k, fmt="{}"):
        return "n/a" if c[k] is None else fmt.format(c[k])

    space = [
        ("Head", "linear; MLP (one hidden layer, ReLU)", "categorical", "MLP", "MLP"),
        ("Hidden units (MLP)", "{64, 256}", "discrete", v(so, "hidden"), v(ba, "hidden")),
        ("Dropout (MLP)", "{0.2, 0.5}", "linear", v(so, "dropout"), v(ba, "dropout")),
        ("Weight decay (AdamW)", "{1e-4, 1e-2}", "log", f"{so['weight_decay']:g}", f"{ba['weight_decay']:g}"),
        ("Epochs (no early stopping)", "{5, 20}", "discrete", v(so, "epochs"), v(ba, "epochs")),
        ("Learning rate", f"fixed {FIXED['lr']:g}", "-", f"{FIXED['lr']:g}", f"{FIXED['lr']:g}"),
        ("Batch size", f"fixed {FIXED['batch_size']}", "-", str(FIXED["batch_size"]), str(FIXED["batch_size"])),
        ("Image encoder", "SigLIP so400m (primary, fixed in advance); base (secondary)", "categorical",
         "so400m", "base"),
    ]
    md = ["# Classifier hyperparameter search (frozen)", "",
          f"Grid: {n_cfg} configurations per encoder (4 linear + 16 MLP), each fitted on {n_fold} leave-one-task-out "
          f"folds of the 32-task development pool = {n_cfg * n_fold} fits per encoder, {2 * n_cfg * n_fold} in total.",
          f"Fixed: AdamW, learning rate {FIXED['lr']:g}, batch size {FIXED['batch_size']}, seed {FIXED['seed']}, "
          "class-weighted binary cross-entropy (pos_weight = negatives/positives), constant learning rate.",
          "Objective: macro mean over predicates of the mean per-fold balanced accuracy, where each held-out task's "
          "threshold is chosen on the out-of-fold predictions of the other tasks only. Predicates with no held-out "
          "fold that has both classes in test and calibration rows (`frozen`, `under`) do not enter the mean. "
          f"Ties within {TIE_EPS} go to higher macro AUROC, then to the simpler model.", "",
          "| Hyperparameter | Values explored | Scale | Selected (so400m) | Selected (base) |",
          "|---|---|---|---|---|"]
    md += [f"| {a_} | {b} | {c} | {d} | {e} |" for a_, b, c, d, e in space]
    for enc in ENCODERS:
        d = df[df.encoder == enc]
        md += ["", f"## Ranking, SigLIP {enc} ({ENCODERS[enc]})", "",
               "| Rank | Configuration | Macro bal. acc. | Macro AUROC |", "|---:|---|---:|---:|"]
        md += [f"| {r.rank} | {'**' + r.config_id + '**' if r.selected else r.config_id} | {r.macro_bacc:.4f} | "
               f"{r.macro_auroc:.4f} |" for r in d.itertuples()]
    (out / "hparam_search.md").write_text("\n".join(md) + "\n")

    tex = [r"\begin{tabular}{llll}", r"\toprule",
           r"Hyperparameter & Values explored & Scale & Selected (so400m / base) \\", r"\midrule"]
    for a_, b, c, d, e in space:
        b = b.replace("{", r"\{").replace("}", r"\}").replace("1e-4", r"$10^{-4}$").replace("1e-2", r"$10^{-2}$")
        d = d.replace("0.0001", r"$10^{-4}$").replace("0.01", r"$10^{-2}$").replace("0.001", r"$10^{-3}$")
        e = e.replace("0.0001", r"$10^{-4}$").replace("0.01", r"$10^{-2}$").replace("0.001", r"$10^{-3}$")
        tex.append(f"{a_} & {b} & {c} & {d} / {e} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "hparam_space.tex").write_text("\n".join(tex) + "\n")
    for enc in ENCODERS:
        s = sel[enc]
        print(f"{enc}: selected {s['config_id']} macro bal. acc. {s['macro_bacc']:.3f}, macro AUROC "
              f"{s['macro_auroc']:.3f} ({n_cfg} configs x {n_fold} LOTO folds)")


if __name__ == "__main__":
    main()
