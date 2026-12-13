# v3_joint: implementation choices (written 2026-11-30 ~20:15 UTC, BEFORE any v3 result)

Binding: `../PROTOCOL_V3.md` (experiment 1, experiment 4 on LOTO OOF, milestone M1) and `../v2_loto/PROTOCOL.md`.
This file records only how ambiguous points are implemented. It does not change either protocol.

## Data (sources read-only; nothing is rewritten on disk)
- OPEN `features/9fef69e4b599e892` + `train_sets/open_hard`; INSIDE `features/c35f132610185082` + `train_sets/inside_v2`
  (pipeline smoke test only: `4c5b40e8eda69624` + `inside_v1`; v1 and v2 never combined); TOGGLED_ON
  `features/6ef453ca33781003` + `train_sets/toggled_v1`.
- Flags: INSIDE/TOGGLED tables separate flags with `|`, OPEN with `,`. `train.has_any_flag` splits on `,` only, so
  flags are normalised to `,` in memory before any filter or slice.
- Training/selection filter: `label != -1`, no `near_occluder`, and (all predicates) no `not_visible`.
- INSIDE `boundary_uncertain` rows: `samples_extra.cavity_margin_m` (signed) exists for every row, and
  `label_geometry == (cavity_margin_m > 0)` on all rows. Visible `boundary_uncertain` rows get label = (margin > 0) and the flag
  `relabeled_hard` (user decision: keep hard examples); `not_visible` ones stay -1 (never image-trained or in labelled
  test slices; the tracker scores them via `label_geometry`). `offset_uncertain`-only rows stay -1 (no instruction).
- `role`: from `samples_extra` when present; TOGGLED has no role column and one object per task -> all `target`.
- Simulator truth for the tracker: INSIDE `label_geometry` (defined on all frames, including `not_visible`).
- Normalised elapsed time: t_seconds / max t_seconds of the same (source, task, episode) (= v1/v2 definition per table).
- Held-out tasks (excluded from the pool for every predicate): union of `test_heldout_task` task ids (11, 85, 89).

## Grid
- Inputs: A always. B invalid (several predicates; PROTOCOL_V3). **C needs the zero-shot logit of a "closed"
  counterpart query. `model/common.counterpart_query` only has a template for `open`, and the cached INSIDE and
  TOGGLED features have `counterpart_texts = None` (NaN embeddings). C is therefore undefined for 2 of 3 predicates.**
  The code skips C and logs it (same mechanism v2 used for B). Whether to (i) accept an A-only grid or (ii) supply
  counterpart templates and add C is a decision for the owner: **M1 (held-out evaluation) is NOT run until that is
  decided**, because it can run only once.
- Otherwise identical to v2: linear / MLP-64 / MLP-256, dropout 0.2/0.5, wd 1e-4/1e-2, 5 or 20 epochs, AdamW lr 1e-3,
  batch 256, class-weighted BCE (one pos_weight over the joint pool), seed 0; ep5 read off the ep20 fit (v2-verified).

## Folds and metric
- Folds: leave one task_id out over the union of the pool tasks of all predicates (a task with several predicates
  is one fold). OOF logits are saved for **every** train/val row of the left-out task (also -1 / not_visible rows,
  needed by the tracker); selection uses only the usable pool rows.
- Per predicate P: threshold = argmax balanced accuracy on P's pooled OOF logits (`common.best_threshold`), i.e. one
  threshold per predicate that is global across folds (reading of "one global pooled-OOF threshold" in a
  per-predicate metric). Score(P) = mean over the folds that contain P of balanced accuracy at that threshold.
- **Primary selection metric:** macro mean over predicates of Score(P). Tie-break as v2 (0.005 tolerance), with the
  macro mean of per-predicate mean fold AUROC, then simplicity.
- Sensitivity (reported, never used for the choice): one single threshold shared by all predicates.

## Baselines (per predicate, same folds, same rows)
- Majority (train-fold prior; balanced accuracy 0.5 by construction), normalised elapsed time (`evaluate.fit_binned`
  on other-task pool target rows of the same predicate; pooled-OOF threshold per predicate, as v2), zero-shot SigLIP
  (pair score for OPEN, sigmoid score for all; threshold from the other tasks of that predicate = "LOTO-calibrated"),
  phase lookup (other-task pool rows of that predicate, prior fallback for unseen phases; pooled-OOF threshold).

## "Visually verified" (PROTOCOL_V3, per predicate)
Model Score(P) - elapsed-time Score(P) >= 0.05 AND model fold balanced accuracy > elapsed in >= ceil(0.8 * n_folds(P))
folds (5 folds -> 4; 6 -> 5; 3 -> 3).

## Tracker (experiment 4, INSIDE, LOTO OOF of the selected config only)
- Per (source, task, episode, args pair), frames in time order. Observation = visible frame (no `not_visible`).
  Confident positive: logit - thr_P >= delta; confident negative: logit - thr_P <= -delta.
  State starts at 0 (not inside). Set to 1 after k consecutive confident-positive visible frames; cleared after k
  consecutive confident-negative visible frames. A visible frame that is not confident in a direction resets that
  direction's counter; `not_visible` frames are skipped (do not reset). Output on every frame = current state.
- Grid: k in {1, 2, 3, 5, 8, 12}; delta in {0, 0.5, 1, 2, 3}. Score: per-frame balanced accuracy vs `label_geometry`
  on ALL frames (incl. `not_visible`, -1 rows), mean over INSIDE LOTO folds.
- Choice of (k, delta): (a) nested — for each fold, chosen on the other folds, applied to the left-out fold (honest
  LOTO estimate); (b) global — chosen on all folds (the setting carried to M4).
- Comparisons on the same frames: per-frame model alone with not_visible frames (i) counted wrong, (ii) abstained
  (excluded, coverage reported), (iii) predicted from the crop anyway; normalised elapsed time fit on other-task
  frames with simulator truth.
