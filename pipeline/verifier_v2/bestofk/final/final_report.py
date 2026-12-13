"""Paper tables, figures, numbers and consistency checks for the best-of-K paper, from final/scored + final/results only.

Primary episode set = what bok_analysis.py uses: per (task, scene), the first K = 3 episodes by meta start_utc.
Primary variant = q_amended_proposed (option-aware), so400m. Everything else is labelled secondary in the outputs.
Writes final/paper/{tables/*.tex, figs/*.pdf, numbers.json} and final/results/CHECKS.md.
usage: python final_report.py
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

V = Path(os.environ.get("BOK_ROOT", "/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2"))  # ICS691C repo: BOK_ROOT overrides the cluster root
F = V / "bestofk/final"
# ICS691C repo: BOK_RESULTS / BOK_PAPER redirect the outputs; the defaults are the cluster layout.
O = F / "scored"
R = Path(os.environ.get("BOK_RESULTS", F / "results"))
P = Path(os.environ.get("BOK_PAPER", F / "paper"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from goalopts import option_keys  # noqa: E402
(P / "tables").mkdir(parents=True, exist_ok=True)
(P / "figs").mkdir(parents=True, exist_ok=True)
ORACLE = ["batch1_20261207", "batch2_20261207", "trash_att4_20261208", "lunch_att4_20261208", "toys_new_20261208",
          "sortcoll_20261209"]
RESERVED = {11, 23, 52, 76, 79, 82, 83, 84, 85, 86, 87, 88, 89, 96}
TASKS = ["preparing_lunch_box", "picking_up_toys", "picking_up_trash", "sorting_vegetables",
         "collecting_childrens_toys", "turning_on_radio"]
NAME = {"preparing_lunch_box": "Lunch box", "picking_up_toys": "Toys", "picking_up_trash": "Trash",
        "sorting_vegetables": "Sorting veg.", "collecting_childrens_toys": "Collecting toys",
        "turning_on_radio": "Radio"}
PRIMARY = "q_amended_proposed"
checks, numbers = [], {}


def chk(name, ok, detail=""):
    checks.append(f"- [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def load_eps(kind):
    return pd.concat([pd.read_parquet(O / f"oracle_{t}_{kind}_opt/episodes.parquet") for t in ORACLE], ignore_index=True)


def meta(run, ep):
    return json.loads((V / "rollout/runs" / run / "shadow" / ep / "meta.json").read_text())


def primary_set(ep, k=3):
    m = [meta(r, e) for r, e in zip(ep.run, ep.episode)]
    ep = ep.assign(start_utc=[x["start_utc"] for x in m], instance=[int(x["instance_id"]) for x in m])
    ep = ep.sort_values(["task", "instance", "start_utc"])
    ep["attempt"] = ep.groupby(["task", "instance"]).cumcount() + 1
    return ep


def res(name):
    return pd.read_csv(R / f"{name}.csv")


def row(df, task, variant):
    x = df[(df.task == task) & (df.variant == variant)]
    return x.iloc[0] if len(x) else None


def fmt_ci(r):
    return f"{r['diff']:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]".replace("-", "$-$")


def gap(r):
    d = r.perfect - r.random
    return r["diff"] / d if d > 1e-12 else float("nan")


# ---------------------------------------------------------------- data + checks
ep = primary_set(load_eps("so400m"))
chk("no episode scored twice (oracle so400m)", not ep.duplicated(["run", "episode"]).any())
qj = []
for r in ep.itertuples():
    qj.append(json.loads((V / "rollout/runs" / r.run / "json" / f"{r.episode}.json").read_text())["q_score"]["final"])
ep["q_json"] = qj
chk("q_true equals evaluator q_score.final on every episode", bool(np.allclose(ep.q_true, ep.q_json)),
    f"{len(ep)} episodes")
qc = ep.q_truth_endonly.where(~ep.success.astype(bool), 1.0)
multi = ep.n_options > 1
chk("multi-option tasks: max over rebuilt options of sim-truth end share (1 if success) equals evaluator q_true",
    bool(np.allclose(qc[multi], ep.q_true[multi])), f"{int(multi.sum())} episodes, mismatches "
    f"{int((abs(qc - ep.q_true)[multi] > 1e-9).sum())} (every goal atom of these tasks is false at reset)")
chk("all tasks: evaluator q_true <= sim-truth end share (atoms already true at reset earn no credit)",
    bool((ep.q_true <= qc + 1e-9).all()),
    "differences only on lunch box: " + str(sorted(set(ep[abs(qc - ep.q_true) > 1e-9].task))) +
    " (fridge closed at reset; `not open(fridge)` earns no q credit)")
opt_n = ep.groupby("task").n_options.agg(["min", "max"])
chk("option counts", True, opt_n.to_dict("index").__repr__())
cls = json.loads((V / "bestofk/classifier_plus_so400m/classifier.json").read_text())
tr = set(int(t) for t in cls["tasks"])
chk("no reserved held-out task in classifier training", not (tr & RESERVED), f"{len(tr)} training tasks")
prim = ep[ep.attempt <= 3]
cnt = prim.groupby("task").instance.nunique()
for t in TASKS:
    per = prim[prim.task == t].groupby("instance").size()
    chk(f"{t}: every scene has 3 primary attempts", bool((per == 3).all()), f"{len(per)} scenes")
numbers["episodes_total_scored"] = int(len(ep))
numbers["episodes_primary"] = int(len(prim))

# dataset table
tab = []
for t in TASKS:
    a, p = ep[ep.task == t], prim[prim.task == t]
    m = meta(a.run.iloc[0], a.episode.iloc[0])
    g = m["goal_conditions"]
    nopt = int(g.get("n_options", 1))
    olen = len(option_keys(m)[0])
    per = p.groupby("instance").q_true
    tab.append(dict(task=t, atoms=olen, options=nopt, scenes=int(p.instance.nunique()), episodes=int(len(a)),
                    extra=int(len(a) - len(p)), success=float(p.success.mean()), q=float(p.q_true.mean()),
                    ties=int((per.nunique() == 1).sum())))
data = pd.DataFrame(tab)
numbers["data"] = data.to_dict("records")
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r"Task & Goal atoms & Options & Scenes & Episodes & Success & Mean $q$ \\", r"\midrule"]
for r in data.itertuples():
    L.append(f"{NAME[r.task]} & {r.atoms} & {r.options} & {r.scenes} & {r.episodes} & {r.success:.2f} & {r.q:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(P / "tables/data.tex").write_text("\n".join(L) + "\n")

# ---------------------------------------------------------------- main result
so, ba, co = res("ORACLE_so400m"), res("ORACLE_base"), res("ORACLE_controls")
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r"Task & Random & Classifier & Perfect & Classifier $-$ Random [95\% CI] & Gap closed & Best pick \\", r"\midrule"]
numbers["main"] = {}
for t in TASKS:
    r = row(so, t, PRIMARY)
    numbers["main"][t] = dict(random=r.random, classifier=r.classifier, perfect=r.perfect, diff=r["diff"],
                              lo=r.diff_lo, hi=r.diff_hi, gap=gap(r), max_pick=r.max_pick, scenes=int(r.scenes))
    g = gap(r)
    gs = "--" if np.isnan(g) else "%.0f\\%%" % (100 * g)
    L.append(f"{NAME[t]} ({int(r.scenes)}) & {r.random:.3f} & {r.classifier:.3f} & {r.perfect:.3f} & {fmt_ci(r)} & "
             + gs + " & %.0f\\%% \\\\" % (100 * r.max_pick))
L += [r"\bottomrule", r"\end{tabular}"]
(P / "tables/main.tex").write_text("\n".join(L) + "\n")

# ablations / controls: same frames, classifier replaced; other encoder; pre-registered rule
cols = [("so400m, proposed rule (primary)", so, PRIMARY), ("base encoder", ba, PRIMARY),
        ("so400m, pre-registered rule", so, "q_amended_prereg"), ("visibility only (no image)", co, PRIMARY + "__vis"),
        ("2D box geometry (no image)", co, PRIMARY + "__geom")]
L = [r"\begin{tabular}{l" + "r" * len(TASKS[:-1]) + "}", r"\toprule",
     "Selector & " + " & ".join(NAME[t] for t in TASKS[:-1]) + r" \\", r"\midrule"]
numbers["controls"] = {}
for lab, df, v in cols:
    cells = []
    for t in TASKS[:-1]:
        r = row(df, t, v)
        numbers["controls"].setdefault(lab, {})[t] = dict(diff=r["diff"], lo=r.diff_lo, hi=r.diff_hi)
        star = "" if r.diff_lo > 0 else "$^\\dagger$"
        cells.append(f"{r['diff']:+.3f}{star}".replace("-", "$-$"))
    L.append(f"{lab} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
(P / "tables/controls.tex").write_text("\n".join(L) + "\n")

# K curve
kc = res("KCURVE_so400m")
kc = kc[kc.variant == PRIMARY]
numbers["kcurve"] = kc[["task", "k", "scenes", "random", "classifier", "perfect", "diff", "diff_lo", "diff_hi"]] \
    .to_dict("records")

# ---------------------------------------------------------------- detector
numbers["detector"] = {}
det = {}
for suf, lab in [("", "0.01"), ("_tau0.1", "0.1"), ("_tau0.2", "0.2"), ("_tau0.3", "0.3")]:
    f = R / f"DET{suf}_so400m.csv"
    if f.exists():
        det[lab] = pd.read_csv(f)
chk("detector results present for all thresholds", len(det) == 4, ", ".join(det))
if det:
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Task & Sim. crops & Det. $\tau{=}0.01$ (primary) & Det. $\tau{=}0.3$ & both-detected only & det. box geometry \\",
         r"\midrule"]
    for t in TASKS:
        r0, r1, r3 = row(so, t, PRIMARY), row(det.get("0.01", so), t, PRIMARY), row(det.get("0.3", so), t, PRIMARY)
        v3 = row(det.get("0.3", so), t, PRIMARY + "__detvis")
        g3 = row(det.get("0.3", so), t, PRIMARY + "__detgeom")
        numbers["detector"][t] = {lab: dict(diff=row(d, t, PRIMARY)["diff"], lo=row(d, t, PRIMARY).diff_lo,
                                            hi=row(d, t, PRIMARY).diff_hi) for lab, d in det.items() if row(d, t, PRIMARY) is not None}
        cell = lambda r: "--" if r is None else fmt_ci(r)  # noqa: E731
        sv = "--" if v3 is None else "%+.3f" % v3["diff"]
        sg = "--" if g3 is None else "%+.3f" % g3["diff"]
        L.append("%s & %+.3f & %s & %s & %s & %s \\\\" % (NAME[t], r0["diff"], cell(r1), cell(r3), sv, sg))
    L += [r"\bottomrule", r"\end{tabular}"]
    (P / "tables/detector.tex").write_text("\n".join(L).replace(" -0.", " $-$0.") + "\n")


# ---------------------------------------------------------------- end-of-episode atom calls vs simulator truth
def atom_metrics(kinds_dirs, rule="end_proposed"):
    at = pd.concat([pd.read_parquet(d / "atoms.parquet") for d in kinds_dirs], ignore_index=True)
    at = at.merge(prim[["run", "episode"]], on=["run", "episode"])  # primary episodes only
    at = at.drop_duplicates(["run", "episode", "atom"])
    out = {}
    for t, g in at.groupby("task"):
        y, p = g.truth_end.astype(bool), g[rule].astype(bool)
        tp, tn = (y & p).sum(), (~y & ~p).sum()
        out[t] = dict(n=int(len(g)), pos=int(y.sum()), acc=float((y == p).mean()),
                      recall=float(tp / y.sum()) if y.sum() else float("nan"),
                      spec=float(tn / (~y).sum()) if (~y).sum() else float("nan"))
    return out


am_or = atom_metrics([O / f"oracle_{t}_so400m" for t in ORACLE])
det_dirs = sorted(O.glob("det_detsel_*_so400m")) if det else []
det_dirs = [d for d in det_dirs if "_tau" not in d.name]
am_det = atom_metrics(det_dirs) if det_dirs else {}
numbers["atoms_oracle"], numbers["atoms_detector"] = am_or, am_det
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r" & \multicolumn{3}{c}{Simulator-pose crops} & \multicolumn{3}{c}{Detector crops ($\tau{=}0.01$)} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Task & Acc. & Recall & Spec. & Acc. & Recall & Spec. \\", r"\midrule"]
f3 = lambda x: "--" if x is None or np.isnan(x) else f"{x:.2f}"  # noqa: E731
for t in TASKS:
    a, d = am_or.get(t, {}), am_det.get(t, {})
    L.append(f"{NAME[t]} & {f3(a.get('acc'))} & {f3(a.get('recall'))} & {f3(a.get('spec'))} & "
             f"{f3(d.get('acc'))} & {f3(d.get('recall'))} & {f3(d.get('spec'))} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(P / "tables/atoms.tex").write_text("\n".join(L) + "\n")

# ---------------------------------------------------------------- classifier (demonstrations, out-of-task)
oof = pd.read_parquet(V / "bestofk/classifier_plus_so400m/oof.parquet")
thr = json.loads((V / "bestofk/classifier_plus_so400m/thresholds.json").read_text())["per_predicate"]


def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


cl = {}
for pr in ["open", "inside", "toggled_on"]:
    g = oof[(oof.predicate == pr) & (oof.label >= 0)]
    y, p = g.label.astype(bool).to_numpy(), (g.oof_logit >= thr[pr]["threshold_logit"]).to_numpy()
    bacc = 0.5 * ((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum())
    cl[pr] = dict(rows=int(len(g)), tasks=int(g.task_id.nunique()), pos=int(y.sum()), bacc=float(bacc),
                  auroc=auroc(y, g.oof_logit), thr_bacc=thr[pr]["pooled_oof_bacc"])
    chk(f"classifier {pr}: recomputed pooled OOF bacc matches thresholds.json", abs(bacc - thr[pr]["pooled_oof_bacc"]) < 1e-6,
        f"{bacc:.4f} vs {thr[pr]['pooled_oof_bacc']:.4f}")
numbers["classifier"] = cl
L = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"Predicate & Tasks & Frames & Positives & Bal. acc. & AUROC \\", r"\midrule"]
for pr, c in cl.items():
    L.append(f"\\texttt{{{pr.replace('_', chr(92) + '_')}}} & {c['tasks']} & {c['rows']:,} & {c['pos']:,} & {c['bacc']:.3f} & {c['auroc']:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(P / "tables/classifier.tex").write_text("\n".join(L).replace(",", "{,}") + "\n")

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C_R, C_C, C_P = "#9aa5b1", "#2f6db5", "#e0a030"
fig, ax = plt.subplots(figsize=(6.8, 2.4))
x = np.arange(len(TASKS)); w = 0.26
for i, (arm, c, lab) in enumerate([("random", C_R, "Random"), ("classifier", C_C, "Classifier (ours)"),
                                    ("perfect", C_P, "Perfect")]):
    ax.bar(x + (i - 1) * w, [numbers["main"][t][arm] for t in TASKS], w, color=c, label=lab)
ax.set_xticks(x, [NAME[t] for t in TASKS]); ax.set_ylabel("mean true $q$ of the\nsubmitted attempt")
ax.set_ylim(0, 0.72)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(P / "figs/arms.pdf"); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.1), sharey=False)
for ax, t in zip(axs, ["preparing_lunch_box", "picking_up_trash", "picking_up_toys"]):
    k = kc[kc.task == t]
    ax.plot(k.k, k.random, "o-", color=C_R, label="Random"); ax.plot(k.k, k.classifier, "o-", color=C_C, label="Classifier")
    ax.plot(k.k, k.perfect, "o-", color=C_P, label="Perfect"); ax.set_title(NAME[t]); ax.set_xlabel("K attempts")
    ax.set_xticks(k.k)
axs[0].set_ylabel("mean true $q$")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(P / "figs/kcurve.pdf"); plt.close(fig)

if det:
    fig, ax = plt.subplots(figsize=(6.8, 2.3))
    ins = TASKS[:-1]; x = np.arange(len(ins)); w = 0.2
    series = [("Simulator crops", so, PRIMARY, "#2f6db5"), (r"Detector $\tau$=0.01 (primary)", det["0.01"], PRIMARY, "#c0392b"),
              (r"Detector $\tau$=0.3 (post hoc)", det["0.3"], PRIMARY, "#e67e22"),
              (r"$\tau$=0.3, both-detected only", det["0.3"], PRIMARY + "__detvis", "#bdc3c7")]
    for i, (lab, df, v, c) in enumerate(series):
        rr = [row(df, t, v) for t in ins]
        y = [r["diff"] for r in rr]; lo = [r["diff"] - r.diff_lo for r in rr]; hi = [r.diff_hi - r["diff"] for r in rr]
        ax.bar(x + (i - 1.5) * w, y, w, yerr=[lo, hi], color=c, label=lab, capsize=1.5, error_kw=dict(lw=0.6))
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x, [NAME[t] for t in ins])
    ax.set_ylabel("Classifier $-$ Random"); ax.legend(frameon=False, ncol=4, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(P / "figs/detector.pdf"); plt.close(fig)

# ---------------------------------------------------------------- LaTeX macros: every number in the text comes from here
SH = {"preparing_lunch_box": "Lunch", "picking_up_toys": "Toys", "picking_up_trash": "Trash",
      "sorting_vegetables": "Sort", "collecting_childrens_toys": "Coll", "turning_on_radio": "Radio"}
M = []


def mac(name, val, f="%.3f", sign=False):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        txt = "--"
    else:
        txt = (("%+" + f[1:]) % val) if sign else (f % val)
        txt = txt.replace("-", "$-$") if txt.startswith("-") else txt
    M.append("\\newcommand{\\%s}{%s}" % (name, txt))


for t, k in SH.items():
    m = numbers["main"][t]
    mac(k + "Rand", m["random"]); mac(k + "Clf", m["classifier"]); mac(k + "Perf", m["perfect"])
    mac(k + "Diff", m["diff"], sign=True); mac(k + "Lo", m["lo"], sign=True); mac(k + "Hi", m["hi"], sign=True)
    mac(k + "Gap", 100 * m["gap"] if not np.isnan(m["gap"]) else None, "%.0f\\%%")
    mac(k + "Pick", 100 * m["max_pick"], "%.0f\\%%"); mac(k + "Scenes", m["scenes"], "%d")
    for lab, key in [("base encoder", "Base"), ("so400m, pre-registered rule", "Prereg"),
                     ("visibility only (no image)", "Vis"), ("2D box geometry (no image)", "Geom")]:
        c = numbers["controls"].get(lab, {}).get(t)
        if c:
            mac(k + key, c["diff"], sign=True); mac(k + key + "Lo", c["lo"], sign=True); mac(k + key + "Hi", c["hi"], sign=True)
    d = numbers["detector"].get(t, {})
    for lab, key in [("0.01", "DetP"), ("0.1", "DetA"), ("0.2", "DetB"), ("0.3", "DetC")]:
        if lab in d:
            mac(k + key, d[lab]["diff"], sign=True); mac(k + key + "Lo", d[lab]["lo"], sign=True)
            mac(k + key + "Hi", d[lab]["hi"], sign=True)
    for src, key in [(am_or, "AccSim"), (am_det, "AccDet")]:
        if t in src:
            mac(k + key, src[t]["acc"], "%.2f"); mac(k + key.replace("Acc", "Rec"), src[t]["recall"], "%.2f")
            mac(k + key.replace("Acc", "Spec"), src[t]["spec"], "%.2f")
    for r in numbers["kcurve"]:
        if r["task"] == t:
            mac(k + "K" + {1: "One", 2: "Two", 3: "Three", 4: "Four"}[int(r["k"])], r["diff"], sign=True)
    dd = data[data.task == t].iloc[0]
    mac(k + "Atoms", dd.atoms, "%d"); mac(k + "Options", dd.options, "%d"); mac(k + "Succ", dd.success, "%.2f")
    mac(k + "Q", dd.q, "%.3f"); mac(k + "Eps", dd.episodes, "%d"); mac(k + "Ties", dd.ties, "%d")
for pr, k in [("open", "Open"), ("inside", "Inside"), ("toggled_on", "Toggled")]:
    c = numbers["classifier"][pr]
    mac("Cls" + k + "Bacc", c["bacc"], "%.2f"); mac("Cls" + k + "Auroc", c["auroc"], "%.2f")
    mac("Cls" + k + "Tasks", c["tasks"], "%d")
mac("NEpisodes", numbers["episodes_total_scored"], "%d"); mac("NPrimary", numbers["episodes_primary"], "%d")
mac("NTrainTasks", len(tr), "%d")
(P / "numbers.tex").write_text("% generated by final_report.py -- do not edit\n" + "\n".join(M) + "\n")
(P / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
(R / "CHECKS.md").write_text("# Final pipeline checks\n\n" + "\n".join(checks) + "\n")
print("\n".join(checks))
print("wrote", sorted(str(p.relative_to(P)) for p in P.rglob("*") if p.is_file()))
