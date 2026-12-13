"""Estimated q over the evaluator's ground goal OPTIONS (OmniGibson metrics/task_metric.py):
  true q = 1 if success else max over options of (# atoms of the option false at reset and true at the end) / len(option)
Same form with classifier (or control) calls per atom:
  q_amended = max over options of [1.0 if every atom of the option is satisfied at the end,
                                   else (# atoms with start False and end True) / len(option)]
  q_endonly = max over options of (# atoms satisfied at the end) / len(option)
With one option (lunch, toys, trash, radio) this is exactly score_bok.py's per-episode formula over the goal atoms.
Atoms are keyed like 'inside(a,b)' / 'open(x)'; satisfied already includes goal polarity (score_bok.py). An option atom
missing from the scored atoms counts as not satisfied (and is reported).

2026-12-09: rollout/shadow_logger.py stores only option0 (+ n_options). For tasks whose goal is an AND of EXISTS
(container) over FORALL (items), the other options are rebuilt here from the BDDL structure (EXISTS_GROUPS, read from
bddl3/bddl/activity_definitions/<task>/problem0.bddl): every assignment of one container instance per exists-group;
the container instances are those in the scored atom universe. The count must equal the logged n_options.
"""
import itertools
import json
from pathlib import Path


def option_keys(meta):
    """list of options, each a list of atom keys (polarity is handled upstream)."""
    g = meta["goal_conditions"]
    opts = []

    def leaves(x, out):
        if isinstance(x, list):
            if x and all(isinstance(v, str) for v in x) and x[0] != "not":
                out.append(f"{x[0]}({','.join(x[1:])})")
            else:
                for y in x:
                    leaves(y, out)

    for k in sorted((k for k in g if k.startswith("option")), key=lambda s: int(s[6:])):
        out = []
        leaves(g[k], out)
        opts.append(out)
    return opts


# task -> (container category, [item categories of each exists-group]) from the BDDL :goal
EXISTS_GROUPS = {
    "sorting_vegetables": ("mixing_bowl.n.01", [["bok_choy.n.02", "vidalia_onion.n.01"], ["leek.n.02", "broccoli.n.02"],
                                                ["sweet_corn.n.02"]]),
    "collecting_childrens_toys": ("bookcase.n.01", [["die.n.01", "teddy.n.01", "board_game.n.01", "train_set.n.01"]]),
}


def _cat(inst):
    return inst.rsplit("_", 1)[0]


def expand_options(meta, task, universe):
    """All ground options. universe: atom keys present in the scored table (gives the container instances)."""
    opts = option_keys(meta)
    n = int(meta["goal_conditions"].get("n_options", len(opts)))
    if n == len(opts):
        return opts
    if task not in EXISTS_GROUPS:
        raise ValueError(f"{task}: {len(opts)} of {n} options logged and no EXISTS_GROUPS entry")
    ccat, groups = EXISTS_GROUPS[task]
    args = [a[len("inside("):-1].split(",") for a in opts[0]]
    assert all(a.startswith("inside(") for a in opts[0]), opts[0]
    items = {g: sorted(i for i, _ in args if _cat(i) in grp) for g, grp in enumerate(groups)}
    assert sum(map(len, items.values())) == len(opts[0]), (items, opts[0])
    conts = sorted({c for a in universe if a.startswith("inside(") for c in [a[:-1].split(",")[1]] if _cat(c) == ccat})
    out = []
    for choice in itertools.product(conts, repeat=len(groups)):
        out.append([f"inside({i},{choice[g]})" for g in range(len(groups)) for i in items[g]])
    assert len(out) == n, f"{task}: rebuilt {len(out)} options, logged n_options {n}"
    assert sorted(opts[0]) in [sorted(o) for o in out], "logged option0 not among rebuilt options"
    return out


def meta_for(shadow_dir):
    return json.loads((Path(shadow_dir) / "meta.json").read_text())


def q_options(opts, start, end):
    """start/end: dict atom key -> bool (satisfied). Returns (q_amended, q_endonly, n_missing)."""
    best_a = best_e = 0.0
    missing = 0
    for o in opts:
        st = [bool(start.get(k, False)) for k in o]
        en = [bool(end.get(k, False)) for k in o]
        missing += sum(k not in end for k in o)
        n = len(o)
        qa = 1.0 if all(en) else sum((not s) and e for s, e in zip(st, en)) / n
        qe = sum(en) / n
        best_a, best_e = max(best_a, qa), max(best_e, qe)
    return best_a, best_e, missing
