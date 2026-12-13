"""Select complete joint LOTO configurations using strictly cross-fold-calibrated thresholds."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
model = Path(__file__).resolve().parents[1] / "model"
sys.path[:0] = [str(model), str(model / "experiments/v3_joint")]
from common import auroc, balanced_accuracy, best_threshold
from loto_v3 import Out, choose, load_oof, valid_configs

index = pd.read_parquet(root / "pred_index.parquet")
reserved = {11, 23, 52, 76, 79, 82, 83, 84, 85, 86, 87, 88, 89, 96}
assert not index.task_id.isin(reserved).any() and index.split.isin(["train", "val"]).all()
assert index.label.equals(index.label_table) and index.label.equals(index.truth_sim)
records = {}
for line in (root / "oof_results.jsonl").read_text().splitlines():
    row = json.loads(line)
    records.setdefault(row["config_id"], {})[row["task_id"]] = row

folds = sorted(int(task) for task in index.task_id.unique())
configs = valid_configs({"valid_inputs": ["A"]}, False)
assert {config["id"] for config in configs} == set(records), "Unexpected or incomplete config grid"
logits = load_oof(Out(root), index, sorted(records), records, folds)
y = index.label.to_numpy()
task = index.task_id.to_numpy()
usable = index.usable.to_numpy()
predicates = sorted(index.predicate.unique())
results = []
for config in configs:
    cid = config["id"]
    per_predicate = {}
    for predicate in predicates:
        mask = usable & index.predicate.eq(predicate).to_numpy()
        per_fold = {}
        for left in sorted(set(task[mask])):
            test = mask & (task == left)
            calibration = mask & (task != left)
            metrics = {"rows": int(test.sum()), "positives": int(y[test].sum())}
            if len(np.unique(y[test])) < 2 or len(np.unique(y[calibration])) < 2:
                metrics.update({"bacc": None, "auroc": None, "reason": "single-class test or calibration"})
            else:
                threshold, _ = best_threshold(y[calibration], logits[cid][calibration])
                metrics.update({"threshold": float(threshold),
                                "bacc": float(balanced_accuracy(y[test], logits[cid][test] >= threshold)),
                                "auroc": float(auroc(y[test], logits[cid][test]))})
            per_fold[int(left)] = metrics
        scored = [row for row in per_fold.values() if row["bacc"] is not None]
        per_predicate[predicate] = {"folds": per_fold, "n_scored": len(scored),
                                    "bacc": float(np.mean([r["bacc"] for r in scored])) if scored else None,
                                    "auroc": float(np.mean([r["auroc"] for r in scored])) if scored else None}
    scored_predicates = [row for row in per_predicate.values() if row["n_scored"]]
    assert scored_predicates
    results.append({"config": config, "config_id": cid, "per_predicate": per_predicate,
                    "macro_bacc": float(np.mean([r["bacc"] for r in scored_predicates])),
                    "macro_auroc": float(np.mean([r["auroc"] for r in scored_predicates]))})

ranked, _, _, selected, _ = choose(results, "macro_bacc", "macro_auroc")
document = {"folds": folds, "selected": selected, "results": ranked}
lines = [
    "# Joint verifier · strict task LOTO", "", "Selected configuration " + selected["config_id"], "",
    "| Predicate | Task | Rows | Positive | Strict bacc | AUROC |",
    "|---|---:|---:|---:|---:|---:|",
]
for predicate, values in selected["per_predicate"].items():
    for left, fold in values["folds"].items():
        score = "— | —" if fold["bacc"] is None else f"{fold['bacc']:.3f} | {fold['auroc']:.3f}"
        lines.append(f"| {predicate} | {left} | {fold['rows']} | {fold['positives']} | {score} |")
lines += ["", "A dash marks a single-class test or calibration fold."]
for name, content in (("strict.json", json.dumps(document, indent=2)), ("STRICT.md", "\n".join(lines))):
    target = root / name
    if target.exists():
        assert target.read_text() == content + "\n", target
        continue
    pending = target.with_suffix(".tmp")
    pending.write_text(content + "\n")
    pending.replace(target)
