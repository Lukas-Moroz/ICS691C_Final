# Results

- `frozen/results/`: analysis outputs of the final pipeline, written by `pipeline/verifier_v2/bestofk/final/run_final.sh`
  (`STAGE=analysis`) on the cluster when results were frozen (2026-12-09/10).
  - `ORACLE_{so400m,base,controls}`: best-of-3 arms (Random, Classifier, Perfect) per task with 95% paired bootstrap
    intervals. Each file covers every selector variant: proposed or pre-registered end rule, visibility-only and 2D
    box-geometry controls. Crops come from simulator poses.
  - `KCURVE_*`: the same arms averaged over all K-subsets of each scene's attempts, K = 1–4.
  - `DET*_{so400m,base}`: detector (OWLv2) crops at τ = 0.01 (pre-selected), and post hoc at 0.1, 0.2 and 0.3.
  - `CHECKS.md`: 16 consistency checks, all PASS.
- `frozen/paper/`: the report's LaTeX tables, figures and `numbers.tex`/`numbers.json`, written by
  `final_report.py`. Every number the report quotes comes from here.
- `derived/`: the hyperparameter-search table (`hparam/`) and training-data statistics (`dataset/`), written by
  `scripts/hparam_table.py` and `scripts/dataset_stats.py` from `data/frozen/`.

`bash scripts/reproduce.sh` regenerates all of these and checks that they match.

**Status of each analysis.** The score, the arms, the primary encoder (so400m), the pre-registered end rule and the
detector threshold τ = 0.01 were fixed before the rollouts. The proposed end rule (the primary rows) and the
τ = 0.1/0.2/0.3 sweep were chosen after seeing preliminary results, so they are post hoc. Toys was extended from 10
to 20 scenes after a first result.
