# Best-of-K paper: final results (frozen 2026-12-09)

Everything the paper reports is regenerated here from frozen inputs by one code snapshot. Nothing outside `final/` is
written. Earlier per-batch outputs in `bestofk/score/scored` and `results` are kept unchanged for the record. The paper
quotes only numbers from this directory.

## Inputs (read-only)
- Rollout tables: `bestofk/score/tables/{batch1_20261207, batch2_20261207, trash_att4_20261208, lunch_att4_20261208, toys_new_20261208, sortcoll_20261209}`.
- Detector tables (primary tau 0.01 and post hoc 0.1/0.2/0.3): `detsel_{b1_20261207, b2_20261207b, toysnew_20261208, sorting_20261209, collecting_20261209}` and their `_tau*` versions (b1's sweep tables are named `detsel_20261207_tau*`).
- Features: `bestofk/score/features/{so400m,base}/<hash>_vis`, located by the table path recorded in each feature dir.
- Classifier: `bestofk/classifier_plus_{so400m,base}`. Evaluator scores: `rollout/runs/*/json/*.json`.

## Run
```
STAGE=oracle   bash run_final.sh   # score_bok + controls --atoms + option-aware rescoring
STAGE=det      bash run_final.sh   # score_bok_det + rescoring + merge (batch1 detector frames overlap batch2)
STAGE=analysis bash run_final.sh   # bok_analysis, bok_kcurve, final_report.py
```
`code/` holds the scripts that were run, with `code/SHA256SUMS`. score_bok.py also imports `verifier_v2/model/train.py`, whose checksum is listed there too.

## Outputs
- `scored/`: per-table scored episodes and atoms. `*_opt` is the option-aware version, which every analysis uses.
- `results/`: ORACLE_*, KCURVE_*, DET*_* (.md/.csv) and `CHECKS.md`. All checks must PASS before numbers are quoted.
- `paper/`: `main.tex`, `refs.bib`, generated `numbers.tex` (every number in the text), `tables/*.tex`, `figs/*.pdf`, `numbers.json`.

## Definitions
- Primary: K = 3, using the first 3 attempts per scene by start time. Variant `q_amended_proposed` (option-aware), so400m encoder, simulator-pose crops.
- Secondary: base encoder, the pre-registered end rule, the image-free controls (visibility, 2D box geometry), the K-curve over all attempts (lunch box and trash have 4), and detector crops. The detector's tau 0.01 was fixed in advance; 0.1, 0.2 and 0.3 were chosen post hoc.
