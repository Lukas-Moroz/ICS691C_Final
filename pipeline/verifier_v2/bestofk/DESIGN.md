# Best-of-K: does a demonstration-trained predicate classifier pick better robot attempts?

Written 2026-12-06 (HST), before any new rollout or classifier output existed. Changes after this date get a dated
note at the bottom; nothing above that line is edited.

## Question
A robot policy gets K = 3 attempts at the same scene. The system must submit one. Can a classifier trained only on
human demonstrations judge the attempts well enough to submit a better one than chance?

## Pieces
- **Classifier** (`fit_all.py`, `classifier_<enc>/`): frozen SigLIP + MLP head, the configuration selected by the
  all-task strict leave-one-task-out run (`../all_tasks_checkpoint_20261203/<enc>/loto/strict.json`), refit on every
  usable demonstration row of the 32 development tasks (8 predicates). One threshold per predicate, chosen on pooled
  out-of-fold demonstration predictions. **Primary encoder: so400m.** base is reported as a secondary row.
  Rollout data is never used for training or thresholds.
- **Policy**: openpi-comet `pi05-b1kpt50-cs32`, unchanged, replan-32 (`../rollout/serve_shadow.sh`).
- **Rollouts**: public_test scenes 301-320; each attempt is an independent episode from the same reset scene
  (`../rollout/shadow_any.sbatch`; job ids in `ROLLOUT_SUBMISSIONS.log`).
  - `preparing_lunch_box` (main): 6 goal atoms: inside(item, packing_box) x5, not open(fridge). 20 scenes x 3 attempts.
  - `picking_up_toys`: 6 goal atoms, inside(toy, toy_box). 10 scenes x 3 attempts (lower priority; 2.4 h episodes).
  - `picking_up_trash`: 3 goal atoms, inside(can, ashcan). Existing 20 scenes x 3 attempts (+1 fill-in).
  - `turning_on_radio`: 1 goal atom (q = success). Existing 20 scenes x 3-4 attempts; the first 3 per scene are used.

## Arms (which attempt gets submitted)
| Arm | Rule |
|---|---|
| Random (no classifier) | any attempt, uniformly; scored as the mean true q of the 3 attempts |
| Classifier | the attempt with the highest estimated q; ties split evenly |
| Perfect | the attempt with the highest true q (simulator) |

**Estimated q of an attempt** = fraction of goal atoms the classifier calls satisfied on the final frames of that
attempt: majority vote over the last 10 saved head-camera frames (about 1 s). An atom whose object is not visible in
any of them counts as not satisfied. `not open(x)` is satisfied when P(open) is below threshold. Crops are projected
with the simulator's object poses (oracle localization; stated as a limitation).

## Metrics
- Primary: true q of the submitted attempt, per arm, averaged over scenes; 95% bootstrap CI over scenes; paired
  difference Classifier - Random.
- Secondary: per-atom accuracy of the classifier on final frames vs simulator truth; how often Classifier picks a
  maximum-q attempt; correlation of estimated and true q.
- Scenes where all 3 attempts have equal true q cannot separate the arms; they are reported and kept in the average.

## Expected result; failure is reportable
If the classifier's final-frame atom accuracy is low, Classifier ~ Random. That is a valid result, explained by the
gap between demonstrations and policy rollouts; the Perfect arm shows how much was available to gain.

## Notes after 2026-12-06
- **2026-12-07 01:10 UTC (before any rollout was scored or any classifier output on rollouts was looked at).**
  The user asked to label every development task that has an `inside` goal, since the experiment depends on
  `inside`. The classifier will be refit on the 32-task pool **plus** these new `inside` labels, with the same
  configuration and threshold rule. The 32-task fit (`classifier_<enc>/`) is kept and reported as a secondary row.
  - Labels: `labels/` (`build_latest.py` around the unchanged `data_relational/expand_inside.py` builder; 10 demos
    per task). Reserved tasks stay excluded.
  - 5 tasks (73, 81, 90, 94, 97) have checksum-matched 3D models (strict method). For 31 tasks, including the three
    rollout tasks (1, 7, 12), the recording-era models were never published, so the **latest installed models
    (assets 3.9.0)** are used, and every fallback is logged (`asset_fallback.json`).
  - Validity check for every task: all demos completed their task, so each goal object must be inside a goal
    container at the demo's last frame (`end_check.json`). Tasks that fail are dropped from training.
    Lunch-box proof (1 demo): 5/5 items start outside, enter once, and end inside.
  - Older recordings omit the `fixed_base` object flag; it is read with OmniGibson's default (False).
- **2026-12-07 ~02:30 UTC (no rollout scored by the classifier yet).** End-of-demo check corrected (`labels/endcheck2.py`,
  output `built/task<t>/end_check2.json`). The first version required *every listed pair* to be inside at the last
  frame, but goal_atoms.json lists every grounding of goals like "each item in SOME bowl", so it failed tasks whose
  labels were right (and it ignored negative goals, e.g. task 6 `not inside`). New rule per (demo, subject): polarity +
  -> inside at least one listed container; polarity - -> inside none. Result: all 27 built tasks 100%.
  Builder fixes: duplicate pairs removed (tasks 3, 8, 14, 21, 24 crashed on duplicate sample IDs); task 4 drops
  the articulated hinged_jar as a *subject* (`--drop-subject`, logged in task4.dropped.json); task 53 skipped
  (builder's scene-template version assertion fails for the fixed bookcases; not overridden; see built/task53.SKIPPED.txt).
- **2026-12-07 ~02:10 UTC (no classifier output on any rollout yet).** How the official evaluator scores q
  (`OmniGibson/omnigibson/metrics/task_metric.py`, `TaskMetric._compute_episode_metrics`): success -> 1.0; otherwise,
  for each grounded goal option, q = (# goal predicates that were FALSE at reset and are TRUE at the end) / (# predicates
  in the option), max over options. Progress only: a predicate already true at reset never earns credit but stays in
  the denominator.
  - Lunch box goal (`bddl3/.../preparing_lunch_box/problem0.bddl`) grounds to 6 predicates: inside x5 (the forall over
    half__apple gives 2) + not open(fridge). The fridge starts closed in 10/10 logged resets, so `not open` is true at
    reset and never earns credit: q without full success is at most 5/6, and scene 303 att1 = 2/6 = 0.333 (two apple
    halves) is correct. Trash (3 inside) and radio (toggled_on) atoms are false at reset in 75/75 and 70/70 logged
    episodes, so there q = fraction of atoms true at the end.
  - **Change to the estimated-q rule (made before any classifier output on rollouts was looked at).** The classifier's
    estimate now mirrors the evaluator: an atom earns credit only if the classifier calls it false on the first saved
    frames (majority over the first 10) and true on the last 10; if the classifier calls every atom true at the end the
    estimate is 1.0. The first-frame call uses the classifier only (no simulator truth). Reason: the pre-registered
    rule counted `not open(fridge)` at the end, which the evaluator never credits, so it would rank attempts on a
    quantity the metric ignores. The pre-registered rule (fraction of atoms true at the end) is still computed and
    reported as a secondary row. True q is always the evaluator's `q_score.final` (recomputed with the same formula
    from the logged atoms when an episode has no evaluator result).
- **2026-12-07 ~02:40 UTC (before any feature extraction or fit on the new rows; no classifier output on rollouts).**
  Assembly of the new INSIDE labels (`labels/assemble_new.py` -> `inside_new/pool/`, sha256 in `inside_new/pool.sha256`):
  - Inputs: the 33 built tasks, all with end_check2 = 1.0 (28 latest-model + 5 checksum-matched). Not used: task 2 and
    75 (only multi-link/articulated objects, nothing the builder supports), task 53 (builder's template assertion).
  - Same row checks as `jobs/phase2_merge.py`. Labels follow `train_sets/make_truth_sets.py` (user decision
    2026-12-01) exactly as for inside_v2_truth: occluded/uncertain rows get the simulator value plus flag
    `relabeled_truth`; whether they are trained on is the existing loader filter (not_visible excluded). 255 rows with
    no geometry value stay -1 (unusable).
  - 26 demos (tasks 3, 12, 14, 24, 25, 30, 47, 48) already exist in the 2026-12-03 pool with a different split; the
    pool's split is adopted for them (logged in components.json). Split checks against all existing datasets pass.
  - **Subsample:** a row is kept iff sha256(sample_id) mod 4 == 0 (label-independent; every task, demo and pair stays).
    233,463 rows (80,013 positive), 210,583 train/val. Reason: GPU cost (~28 GPU-h per million rows for so400m).
  - Visual check: `inside_new/pool/crop_sheet.png` (one random positive and negative unflagged crop per task); all
    judgeable crops look correct, incl. lunch box (tea in box = 1, tea being lowered = 0), trash and toys.
  - Thresholds for the new fit (`fit_plus.py`): same rule (max balanced accuracy on pooled out-of-task demo
    predictions), but the out-of-task predictions come from 10 task-grouped folds (tasks shuffled with seed 0), because
    the 32-task LOTO has no predictions for the new rows. Same strict.json configuration.
- **2026-12-07 ~02:20 UTC, rollout infrastructure (no effect on policy or scoring).**
  - The crash watchdog in `run_shadow.sh` also read Kit logs from the cache directory shared by every job, so one
    job's real GPU crash could kill another healthy job (lunch att2 302 on gn-16-30-00; ~5 earlier trash/radio runs).
    Fixed to read only the sim's own log. Killed runs were always re-run from reset; no result came from a killed run.
  - gn-16-26-00 has real Vulkan crashes in 18/95 sim runs (other nodes 0); excluded from all pending rollout jobs.
  - ece605 (gn-15-35-00) has very slow Lustre metadata; `shadow_multi_local.sbatch` unpacks a byte-for-byte copy of
    the server's Python environment to node-local /tmp (`PI05_LOCAL`, read by `serve_shadow.sh`). Same code,
    checkpoint (still read from Lustre) and flags.
  - 02:25 UTC: gn-16-34-00 showed the same slow Lustre (server never started). `run_shadow.sh` now sources
    `stage_local.sh` for every new run: one node-local copy of the same server environment per node (flock,
    reference-counted, removed by the last job). Tested on cn-03-33-01: staged in 69 s, imports from the copy, cleaned up.
  - Feature extraction for inside_new: the encoder container's torch has no V100 kernels (jobs 15788442/3 failed on
    gn-16-14-00); resubmitted on A30 (15788549 base, 15788551 so400m).
  - 03:00 UTC: on ece605 all 4 first tries lost the websocket (client keepalive timed out) at the first request, most
    likely the first XLA compile slowed by compiler temp files on Lustre; the second tries reused the same (compiled)
    servers and run normally. `serve_shadow.sh` now puts TMPDIR/XDG cache node-local whenever PI05_LOCAL is set.
  - 03:07 UTC: watchdog fix in `run_shadow.sh`: after a try has written a step it stays in the stall check. Before,
    a finished episode could be killed during simulator shutdown with reason no_first_step (seen twice, both done=yes,
    results saved, so no data lost).
- 2026-12-07 07:35 UTC: `inside_new/pool/samples_extra.parquet` reduced to the phase2_merge column set (sample_id,
  frame_in_episode, raw_row, label_raw, role) so the loader treats the new INSIDE rows exactly like the pooled INSIDE
  rows (truth = label); the full sidecar is `samples_extra_full.parquet`. samples.parquet (and so the features) unchanged.

## 2026-12-07 09:45 UTC: base refit (classifier_plus_base, job 15794106) finished
Verified (from classifier_plus_base/thresholds.json and oof.parquet; 10 task-grouped folds, max balanced accuracy):
| predicate | pooled OOF bacc | rows | tasks |
|---|---|---|---|
| inside | 0.762 | 165,817 | 40 |
| open | 0.889 | 893,351 | 25 |
| toggled_on | 0.576 | 77,144 | 6 |
| frozen / nextto / ontop / touching / under | 0.51 to 0.65 (chance level; 2 tasks each) | 18,142 to 54,353 | 2 |
- inside split by source: new labels (33 tasks) 0.756; old pool rows (7 tasks: 50, 54, 62, 67, 70, 80, 91) 0.752.
  Per-task inside bacc: median 0.731, min 0.498 (n = 40). The earlier 0.733 figure is for the old pool's own fit.
- Lunch, toys and trash goals use only inside (plus not open(fridge), which never earns credit), so these arms
  depend on the 0.76 inside classifier. The radio goal is toggled_on (0.576), so the classifier arm on radio is
  expected to be near random. Report that next to the radio result, and don't pool it into headline claims
  without saying so.

## 2026-12-07 ~12:30 UTC: which frames the estimated q reads (finding; rule change PROPOSED, awaiting user decision)
Evidence: `score/scan_visibility.py` (job 15798421) projected every goal atom on every logged head frame of all 191
finished best-of-K episodes (646 atom-episodes); `score/vis_summary.txt`, `score/vis_rules.txt`.
- Head-camera visibility of inside atoms in the last 10 saved frames: lunch 17.6%, toys 27.1%, trash 57.8%;
  radio toggled_on 92.2%. The robot often ends away from the container (lunch 311 att3 ends at the fridge, packing
  box 3.5 m away and out of view). Median time since the atom was last visible: lunch 102 s, toys 206 s.
- Ceiling of each rule = an ORACLE classifier (simulator truth on the frames the rule reads), recall on atoms true at
  the end: pre-registered rule (majority over the last 10 frames, unseen = not satisfied) lunch 0.41, toys 0.64,
  trash 0.90, radio 0.00. Majority over the last 10 VISIBLE frames: lunch 1.00, toys 1.00, trash 0.97, radio 0.00.
  Last frame only: 1.00 everywhere.
- Radio 0.00: success ends the episode at the step the radio turns on, so only the final saved frame shows it on;
  any majority over more than 1 frame calls every success a failure. Same effect, smaller, for the last can in trash.
- Proposed rule (not applied): per atom, majority vote over its last 10 visible frames anywhere in the episode, and
  the atom also counts as satisfied when the final saved frame shows it and the classifier calls it satisfied there.
  Never visible = not satisfied. Pre-registered rule kept as a secondary row. Oracle ceiling of the proposal: 1.00.
- Tables are being built as a superset (first 10, last 10, last 10 visible frames per atom, plus the final frame)
  so feature extraction need not wait for the decision.

## 2026-12-07 13:40 UTC: so400m refit (classifier_plus_so400m, job 15788552) finished; rollout scoring status
- so400m pooled OOF balanced accuracy: inside 0.741 (base 0.762), open 0.888 (0.889), toggled_on 0.594 (0.576,
  threshold logit 4.73 vs 9.83). inside by source: new labels 0.734, old pool rows 0.747; per-task median 0.699.
  so400m stays the PRIMARY encoder as pre-registered (line 14); base is the secondary row.
- Rollout pipeline (new dir score/): build_bok_tables.py (table), score/extract.sbatch (unchanged
  rollout_eval/extract_features_jpeg.py), score_bok.py (calls + estimated q under every frame rule), controls.py
  (classifier-free vis-only and geometry controls), bok_analysis.py (arms, bootstrap CIs). Preliminary base-only
  read in score/results/PRELIM_NOTES.md.
- so400m rollout features: GPU job 15798538 pending 2.5 h on the uh queue (fairshare 0); cancelled and moved to CPU
  (ics691g, job 15799843).

## 2026-12-07 ~20:00 UTC: USER DECISION: frame rule
The user chose the PROPOSED rule for the primary result: per atom, majority over its last 10 visible head frames
anywhere in the episode, OR satisfied on the final saved frame when visible there; never visible = not satisfied;
amended start rule unchanged (q_amended_proposed). The pre-registered rule (last 10 frames) is a secondary row.
Made after seeing the visibility scan AND the preliminary classifier results; the one-pager says so.
The user also asked to broaden the experiment where time allows (more applicable settings, more coverage).


## 2026-12-07 ~20:00 UTC: expansion (user: "get more applicable stuff going ... cover all the bases")
- ONE_PAGER.md written (proposed rule primary; pre-registered rule, base encoder and controls as secondary rows).
- Unseen task: boxing_books_up_for_storage (task 23, RESERVED held-out, never in classifier training; rollouts are
  test-only, which the reserved-task rule allows). 6 atoms inside(book_i, box). 20 scenes x 3 attempts on ece605
  (job 15804681, 200 min episode timeout). Atoms added to rollout/predicates.json (backup predicates.json.bak-20261207).
- Detector variant (no simulator poses): score/build_det_frames.py (every 9th saved head frame + first 10 + last 30
  + final; job 15804690) -> OWLv2 detector (unchanged rollout_eval/detect_jpeg.py + make_detector_table.py via
  score/run_detector_bok.sh; job 15804700, uh GPU) -> detector crops. Planned scoring: an atom is "visible" when
  the detector finds both nouns; windows (first 10 / last 10 visible / final) chosen from detector visibility only.
  Known limit: identical instances (2 apple halves, 3 cans, 6 books) get the same detector crop, so per-instance
  atoms cannot be told apart; reported as such.

## 2026-12-07 ~22:30 UTC: scale-up (user: "scale the project as much as you can")
- Task 23 (books) DROPPED: 8 episodes (4 at the 36,342-step limit), no book ever inside the box at any logged step,
  q = 0 for all -> every arm ties; uninformative for this policy. Job 15804681 cancelled.
- Policy-competence pilots (ece605 job 15807447, 1 episode, scene 301, TMO=4h): tasks with only inside/open goals that
  pi05-b1kpt50 was trained on (0-49): 11 putting_dishes_away_after_cleaning (RESERVED held-out for the classifier;
  also scene 302), 21 collecting_childrens_toys, 24 storing_food, 20 sorting_vegetables, 26 assembling_gift_baskets,
  14 carrying_in_groceries, 13 loading_the_car, 4 can_meat, 8 rearranging_kitchen_furniture. Atoms added to
  rollout/predicates.json (backup .bak-20261207b; patterns checked against each task's object scope). A task gets
  20 scenes x 3 attempts only if its pilot shows q > 0 (or partial atom progress). Task 11 is the only remaining
  held-out (unseen-task) candidate the policy was trained on.
- More attempts / scenes (same pipeline): picking_up_trash att4 and preparing_lunch_box att4 (scenes 301-320; in job
  15807447 after the pilots) -> K = 4; picking_up_toys scenes 311-320 x att1-3 (uh arrays 15807448/58/59) -> 20 scenes.
  The PRIMARY K = 3 analysis is unchanged (first 3 attempts by start time).
- New secondary analysis score/bok_kcurve.py: arms averaged over all K-subsets of each scene's attempts, K = 1..n.
  Check: K = 3 reproduces bok_analysis.py exactly (results/KCURVE_so400m_20261207.md).
- Detector variant: batch2 episodes (22 toys + 1 lunch) were missing from det_frames_20261207 -> det_frames_b2_20261207
  (job 15807479) + detection 15807480. Scorer score/score_bok_det.py: `select` picks windows from detector visibility
  only and writes a table whose flags are detector flags (so the unchanged extractor never sees oracle not_visible);
  `score` = score_bok.py rules with visible := detector-visible, plus classifier-free controls __detvis / __detgeom
  (detector boxes). Not a baseline: episode termination (success ends the episode) would identify radio successes,
  but it is the evaluator's privileged success signal, so it is not used as a selector.

## 2026-12-07 ~23:55 UTC: pilots -> two new tasks; option-aware estimated q
- Pilot results (scene 301): sorting_vegetables q = 0.385 (6 of 13 atoms 0->1); collecting_childrens_toys 5 of 7 option
  atoms 0->1; putting_dishes_away_after_cleaning (11, held-out) q = 0, no atom change (scene 302 pending);
  clearing_food (25, Dec 1) q = 0. Launched sorting_vegetables and collecting_childrens_toys, scenes 301-310 x att1-3
  (60 uh single jobs, gpu,kill-shared, RT-core GPUs). Pilot episodes are not attempts in the analysis.
- Goals with several ground options: the evaluator's q = max over options of (atoms false at reset, true at end) /
  len(option) (metrics/task_metric.py). sorting_vegetables has 27 options x 13 atoms (bowl assignment), collecting
  toys 2 x 7 (bookcase). The estimated q uses the same max over options (score/goalopts.py; score/rescore_options.py
  re-scores any scored dir's atoms.parquet into a new dir). Check: identical to score_bok.py on all 214 single-option
  episodes, every rule (0 mismatches).
- build_bok_tables.py: TASKS + TASK_INFO for tasks 20, 21, 11 (backup .bak-20261207c). Smoke table
  tables/smoke_newtasks_20261207 (3 pilot episodes) OK: queries e.g. "the leek is inside the mixing bowl".

## 2026-12-08 ~03:00 UTC: pilot outcome; unseen-task best-of-K not possible with this policy
- Pilots, q (steps): sorting_vegetables 0.385; collecting_childrens_toys 0.714; putting_dishes_away (11, held-out)
  0 on 301 and 302 (only open(cabinet_3) toggled; no plate ever inside); carrying_in_groceries 0; loading_the_car 0;
  can_meat 0 (jars inside at reset); rearranging_kitchen_furniture 0 (a cabinet opened); storing_food ~0.6 steps/s,
  no inside atom (timeout pending); assembling_gift_baskets 1.4 steps/s, 1 cookie inside (running).
- Both held-out tasks the policy was trained on (11, 23) give q = 0 on every episode, so a held-out-task best-of-K
  result cannot be produced with pi05-b1kpt50. Remaining unseen-task evidence: atom-level calls on task-11 rollout
  frames (open(cabinet) has true transitions; inside(plate, cabinet) negatives only). Reported as such, not as best-of-K.
- Throughput note: per-episode sim speed is unchanged or faster (5-7 steps/s); concurrency fell from 13-18 episodes
  (Dec 7 03-10 UTC) to 6-11 because the uh fairshare is 0; ece605 provides 4 concurrent episodes.

## 2026-12-08 ~03:30 UTC: DETECTOR variant, primary result (recorded before any tau-sweep result is seen)
- PRIMARY detector setting = the grounding dev selection (OWLv2, tau 0.01, top1), all 214 episodes (batch1 + batch2;
  23 episodes were in both detector frame tables with identical scores, first copy kept: scored/det_all_<enc>_opt).
  Results: results/DET_so400m.md, results/DET_base.md.
- so400m, proposed rule, Classifier - Random [95% CI]: toys -0.050 [-0.144, +0.036]; trash +0.025 [-0.008, +0.061];
  lunch +0.022 [-0.029, +0.078]; radio -0.017. base: toys -0.036, trash +0.031, lunch +0.024, radio 0 (all CIs incl. 0).
  End-call accuracy so400m: toys 0.56, trash 0.47, lunch 0.53, radio 0.69 (oracle crops: 0.86 / 0.93 / 0.81 / -).
- Reading: with oracle localization the classifier picks better attempts; with the pre-selected detector it does not.
  At tau 0.01 the detector "finds" both nouns on 79-100% of frames vs 21-87% truly visible, so most end-window crops
  show the wrong object or none, and the classifier's calls on them are near chance.
- Next (SECONDARY, post hoc): tau 0.1 / 0.2 / 0.3 (job 15808035 + extracts) to see whether a stricter detector restores
  any gain; any such result is exploratory, not a replacement for the primary detector result above.

## 2026-12-08 ~04:30 UTC: detector tau sweep (SECONDARY, post hoc; results/DET_<enc>_tau<t>.md)
- so400m, proposed rule, Classifier - Random: tau 0.1 toys +0.083, trash +0.025, lunch +0.103 [+0.044, +0.164];
  tau 0.2 toys +0.092, trash 0.000, lunch +0.131 [+0.082, +0.183]; tau 0.3 toys +0.158 [+0.050, +0.283], trash +0.006,
  lunch +0.115 [+0.064, +0.171]; radio 0 throughout. base similar (toys +0.12-0.15, lunch +0.09-0.12, trash ~0).
- Classifier-free controls on the same detector rows give about the same arm values: tau 0.3 lunch Classifier 0.385
  vs detvis 0.390 / detgeom 0.358; toys 0.414 vs 0.350 / 0.331; tau 0.2 toys 0.347 vs detvis 0.350. So with a stricter
  detector most of the selection signal comes from WHETHER both objects are detected near the end, not from the
  classifier's reading of the crop; only toys at tau 0.3 (10 scenes, post hoc tau) shows a classifier margin.
- Trash stays ~0 at every tau although end-call accuracy reaches 0.81: the 3 cans are identical instances, so per
  frame one detector crop serves all 3 can atoms and the calls cannot separate 1, 2 or 3 cans inside.

## 2026-12-08 ~08:30 UTC: trash att4 (K = 4), oracle crops
- picking_up_trash_att4: 20 episodes (ece605 15807447), tables/trash_att4_20261208, scored/trash_att4_{so400m,base}
  (+_opt, controls). End-call accuracy on these new episodes 0.90 (batch1: 0.93).
- K-curve (results/KCURVE_so400m_20261208.md; all K-subsets of the 4 attempts), so400m proposed rule, Cl - Random:
  K=2 +0.092 [+0.054, +0.132], K=3 +0.149 [+0.086, +0.217], K=4 +0.187 [+0.108, +0.275]; gap closed 92-94%.
  Pre-registered rule: +0.075 / +0.129 / +0.167. (Primary K=3 result, first 3 attempts, unchanged: +0.172.)

## 2026-12-08 ~17:40 UTC: lunch box att4 (K = 4), oracle crops
- preparing_lunch_box_att4: 20 episodes (ece605 15807447), tables/lunch_att4_20261208, scored/lunch_att4_{so400m,base}
  (+_opt, controls). Mean q_true of the new attempts 0.292. End-call accuracy on these new episodes, proposed rule:
  so400m 0.875, base 0.892 (batch1 so400m 0.81).
- K-curve (results/KCURVE_{so400m,base}_20261208b.md; all K-subsets of the 4 attempts; same inputs as 20261208 plus
  lunch_att4), proposed rule, Cl - Random:
  so400m K=2 +0.081 [+0.057, +0.105], K=3 +0.111 [+0.070, +0.153], K=4 +0.128 [+0.065, +0.192]; gap closed 69/63/59%.
  base   K=2 +0.097, K=3 +0.133, K=4 +0.154 [+0.098, +0.210].
  Pre-registered rule (so400m): +0.033 / +0.056 / +0.076 [+0.038, +0.119].
- K=3 averaged over the 4 attempts (+0.111) is close to the primary first-3-attempts result (+0.092), so the primary
  number is not an unlucky draw of attempts. Primary K=3 result unchanged.
- Compute note: from 2026-12-08 no ics691g for this project (user directive); CPU jobs on uh/shared.

## 2026-12-08 ~22:30 UTC: toys scenes 311-320 (toys now 20 scenes), oracle crops
- 30 new episodes (uh rollouts), tables/toys_new_20261208 (ONLY picking_up_toys_311_..320_; 301-310 already in
  batch1/batch2, no overlap), scored/toys_new_{so400m,base}(+_opt, controls). Mean q_true of the new episodes 0.328.
  End-call accuracy on the new episodes, proposed rule: so400m 0.80, base 0.80 (scenes 301-310: 0.86).
- Primary analysis over all 20 scenes (results/TOYS20_{so400m,base,controls}_20261208.md; first 3 attempts = all 3):
  so400m proposed: Random 0.292, Classifier 0.467, Perfect 0.500; Cl - Random +0.175 [+0.097, +0.258], picks a max-q
  attempt in 85% of scenes; pre-registered rule +0.089 [+0.019, +0.172]. base proposed +0.171 [+0.100, +0.250].
  Controls: visibility-only +0.094 [+0.026, +0.178]; geometry (oracle 2D boxes) +0.178 [+0.108, +0.258].
- 10-scene value was +0.194; implied value on the 10 new scenes alone is about +0.156, so the toys gain replicates on
  new scenes. K-curve (results/KCURVE_{so400m,base}_20261208c.md): K=2 +0.110, K=3 +0.175.

## 2026-12-09 ~02:00 UTC: detector variant, toys scenes 311-320 added (toys now 20 scenes)
- det_frames_toysnew_20261208 (30 eps, 32,550 frames) -> OWLv2 (15816514) -> select primary tau 0.01 + sweep 0.1/0.2/0.3
  -> CPU extracts -> score_det_toysnew.sh (15816525): scored/det_toysnew[_tau*]_{enc}[_opt], merged with det_all* into
  scored/det_all20[_tau*]_{enc}_opt (244 eps); results/DET20_{enc}[_tau*].md. Other tasks unchanged.
- Detector visibility on the new episodes: tau 0.01 95.5% of frames vs 20.2% truly visible; tau 0.3 23%.
- Toys, 20 scenes, so400m proposed, Cl - Random: PRIMARY tau 0.01 +0.040 [-0.042, +0.129] (10 scenes: -0.050);
  end-call accuracy on new eps 0.56. Pre-registered rule +0.015.
- SECONDARY sweep (post hoc tau): tau 0.1 +0.107 [+0.017, +0.203], 0.2 +0.090 [+0.003, +0.181], 0.3 +0.144 [+0.074,
  +0.222] (end-call acc. new eps 0.64). Classifier-free controls at tau 0.3: detvis +0.057 [+0.008, +0.124], detgeom
  +0.111 [+0.032, +0.201]. base tau 0.3 +0.128 [+0.063, +0.204].
- Reading: primary conclusion unchanged (no reliable gain at the pre-selected tau). At tau 0.3 on 20 scenes the
  classifier is above both controls (0.436 vs 0.349 / 0.403) but the intervals overlap and tau was chosen post hoc.

## 2026-12-09 ~03:30 UTC: sorting_vegetables + collecting_childrens_toys (multi-option goals), oracle crops
- Rollouts: 10 scenes (301-310) x 3 attempts each, ece605 15812603 (60/60 episodes). Scoring moved to one ece605 job
  15825156 (oracle_chain_ece605.sbatch) because the uh CPU queue estimate was 27 h (uh fairshare 0).
  tables/sortcoll_20261209, scored/sortcoll_{so400m,base}.
- BUG FOUND AND FIXED before reading results: rollout/shadow_logger.py logs only option0 (+ n_options: 27 sorting,
  2 collecting), so rescore_options.py had scored against one arbitrary option. Those dirs were renamed
  sortcoll_{enc}_opt_FAILED_option0_only (not used). goalopts.expand_options now rebuilds all ground options from the
  BDDL goal (AND of EXISTS container over FORALL items; container instances from the scored atom universe) and asserts
  the count equals n_options and that option0 is among them. Validation: max over rebuilt options of the sim-truth
  end share (1 if success) equals the evaluator q_true on 60/60 episodes. Outputs: scored/sortcoll_{enc}_optall.
- controls.py got --atoms (per-atom control calls) so controls can be option-rescored: sortcoll_controls_optall.
- Results (results/SORTCOLL_{so400m,base,controls}_20261209.md), proposed rule, option-aware, Cl - Random:
  collecting: Random 0.486, Perfect 0.643; so400m 0.621, +0.136 [+0.081, +0.190], picks max-q 85%; base +0.090
  [+0.019, +0.167]. prereg so400m +0.043 [-0.000, +0.095]. vis control +0.074; geom control +0.145.
  sorting: Random 0.190, Perfect 0.315; so400m 0.308, +0.118 [+0.059, +0.186], picks max-q 90%; base +0.122
  [+0.067, +0.187]. prereg +0.033 [-0.046, +0.126]. vis control +0.033; geom control +0.122.
  End-call accuracy (so400m, proposed): collecting 0.74, sorting 0.94.
- Reading: same pattern as the other inside tasks. Classifier clearly beats Random and visibility-only; the oracle 2D
  geometry heuristic matches it. Tasks were chosen from pilots for non-zero progress (DESIGN 2026-12-07), and both
  are in the classifier's training tasks (seen tasks, new rollouts/scenes).

## 2026-12-09 ~17:30 local: RESULTS FREEZE for the paper (bestofk/final/, README.md there)
- User: wrap up experiments, make everything coherent, finalize results, full conference paper (LaTeX).
- Last data: detector variant for sorting + collecting (ece605 15825501, det_chain_ece605.sbatch, same scripts and the
  same pre-fixed tau 0.01 + post hoc sweep). No further rollouts.
- All paper numbers come from final/: one code snapshot (final/code, SHA256SUMS) re-scores every frozen table
  (run_final.sh: oracle, det, analysis), final_report.py writes tables, figures, numbers.tex (LaTeX macros for every
  number in the text) and results/CHECKS.md (evaluator q match, multi-option reconstruction, reserved tasks absent from
  training, 3 primary attempts per scene, classifier OOF bacc recomputation).
- Final oracle numbers equal the earlier per-batch ones; only bootstrap CI endpoints move by <= 0.003 (one rng over more
  tasks). Atom accuracy is now defined over ALL goal atoms (never-visible atom = unsatisfied) for every task, so toys
  reads 0.79 (earlier per-batch printouts differed by definition).
- Check fixed: lunch box q differs from the sim-truth end share by exactly 1/6 on 47 episodes because `not open(fridge)`
  is already true at reset and earns no q credit; the equality check is now applied to the multi-option tasks (all atoms
  false at reset) and q <= end share is checked for all tasks.
