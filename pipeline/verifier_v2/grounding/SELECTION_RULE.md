# Grounding: selection rule (fixed 2026-11-30 ~20:30 UTC, BEFORE any detector result on the dev sample was seen)

Scope: PROTOCOL_V3 experiment 3 (grounding). This file fixes how the detector, score threshold and pair rule are
chosen, so that the later LOTO comparison (oracle crops vs detector crops) is not tuned on its own outcome.

- **Data used for choices:** `dev_sample/` only = 300 frames / 558 rows drawn from split ∈ {train, val},
  label ≠ −1 (the LOTO selection pool) of open_hard, inside_v2, toggled_v1 (`make_dev_sample.py`, seed 0).
  `test_episode` / `test_heldout_task` rows are never used for any grounding choice.
- **Candidates:** detector ∈ {OWLv2 base-patch16-ensemble @cfd3195, Grounding DINO tiny @a2bb814};
  score threshold τ ∈ {0.01, 0.05, 0.10, 0.20, 0.30}; pair rule ∈ {`top1` = best box per noun,
  `contain` = best container box, then the best item box whose centre lies inside it (fallback: best item box)}.
- **Criterion:** macro mean over the three datasets of the per-row IoU between the detector crop and the oracle
  (simulator-projected) crop. A row with no box ≥ τ gets the full-frame fallback crop and is scored with that crop.
  Ties within 0.005: the faster detector, then the lower τ, then `top1`.
- **Not a criterion:** the downstream verifier accuracy. That is the experiment-3 quantity (ΔLOTO balanced accuracy)
  and is measured only after this choice is frozen.
- Everything else (prompt template "a photo of a {noun}" for OWLv2, bare noun for Grounding DINO; nouns parsed from
  `query_text`; padding = the oracle rule; NMS 0.5; top-10 per noun; score floor 0.01) is fixed and not tuned.
