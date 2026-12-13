# verifier_v2/rollout — shadow-mode π0.5 rollouts for offline verifier scoring

Created 2026-11-30 by Claude Code at the user's request. Owner of this folder only; nothing outside it was modified,
nothing committed, no job submitted. Recipe details and the verified/unverified split: [SETUP_NOTES.md](SETUP_NOTES.md).

## What the experiment measures
π0.5 runs **unchanged** in OmniGibson on a BEHAVIOR task (team's KOA eval: same container, server, checkpoint, wrapper,
time limit, scoring). A read-only logger records, every step, the simulator's **true** values of the task's BDDL atoms
(e.g. `open(fridge)`, `inside(tupperware, fridge)`, `toggled_on(...)`), evaluated with OmniGibson's own object states,
plus proprio, action, held objects, BDDL goal status and the prompt; every 3rd step (10 Hz) it saves the head and
wrist RGB frames with the camera matrices and object poses needed to project the verifier's object crops.
**Nothing controls the robot.** The learned verifier is applied **offline** to the saved frames afterwards, so this
job contains no verifier code. Later questions:
1. Frame level: does the verifier trained on demos agree with simulator truth on *policy* rollouts (new instances,
   policy-induced viewpoints and failures)?
2. Event level: at each true transition (fridge opens/closes, tupperware enters fridge), how late is the verifier
   (or a k-frame latch, PROTOCOL_V3 M4)? Does it fire when nothing happened (false completion)?
3. Phase level: would a verifier-gated advance have been premature or missed? See "Phases" below; the KOA policy has
   no phases, so this is counterfactual.

Per `../model/experiments/PROTOCOL_V3.md`, only predicates that pass the "visually verified" LOTO rule go into
rollout experiments. The logs are predicate-agnostic, so collecting them now is fine; scoring waits for that verdict.

## Before you submit: two facts that shape the result
- **Task 67 is zero-shot for this policy [V].** The KOA checkpoint `pi05-b1kpt50-cs32` was trained on tasks 0–49;
  `boxing_food_after_dinner` (67) is not among them, so the stock server crashes on it. `serve_shadow.sh` runs the
  same server with a prompt overlay (team's 100-task prompt table). Expect π0.5 may never open the fridge; then the
  run yields mostly "closed / not inside" truth, which still tests verifier false alarms but not completions. The
  team's real task-67 follower (`c_gp1k_999` + shipped PhasePlanner) is not on KOA.
- **No phases [V].** The KOA policy conditions on one fixed whole-task prompt; there are no phase switches to be
  premature. Phase analysis must be counterfactual (see below).
- Task 67 is also one of the verifier's OPEN **training** tasks (demo episodes 13400–13407). Rollout instances 301–303
  are public-test instances never used for training, but the scene and objects are seen.

### Choosing the task
| TASK | π0.5 trained? | verifier role | atoms logged | benchmark step limit (~wall time) |
|---|---|---|---|---|
| `boxing_food_after_dinner` (67, default, requested) | **no** (prompt overlay) | OPEN train task | open(fridge), open(cabinet), inside(tupperware, fridge/cabinet), inside(taco_i, tupperware), ontop(plate_i, sink) | 10,046 (~55 min) |
| `clearing_food_from_table_into_fridge` (25) | yes | OPEN train task | open(fridge), inside(tupperware_i, fridge), inside(food, tupperware_i) | 19,602 (~1.7 h) |
| `putting_dishes_away_after_cleaning` (11) | yes | **OPEN held-out task** | open(cabinet_*), inside(plate_i, cabinet_*) | 16,430 (~1.4 h) |

Task 25 is the closest *trained* analog of task 67 (fridge + tupperware). Task 11 is the only one where both the
policy is trained and the verifier never saw the task. Wall times assume the team's measured ~3.3 steps/s.

## Tasks with evidence of real state changes (added 2026-12-01, after pilot job 15693029; see PILOT_RESULT.md)
All KOA eval records of pi05-b1kpt50-cs32 (og/out/**/json, og/src/challenge_experiments/pi05_eval*/json; og/pairs
holds only homes/caches) cover two tasks only:
| task | atom (BDDL goal) | all records | episodes with q>0 | verifier datasets |
|---|---|---|---|---|
| turning_on_radio (0) | toggled_on(radio) | 141 (og/out) + 52 (pi05_eval*) | successes on 305, 306, 308, 309, 310; nothing on 301-304, 307 or 311-320 | data_state toggled_on **train** task |
| picking_up_trash (1) | inside(can_i, ashcan) | 36 | success 308, 309; q=0.67 (2 of 3 cans in) on 301, 304, 306, 310, 312 | in **no** INSIDE dataset (data_relational: 50, 54, 62, 67, 70, 91, held-out 85) |
Per-instance radio success with all cameras: 308 3/6, 306 2/6, 310 2/6, 305 1/5. No OPEN task was ever evaluated on KOA
(task 25 pilot: 0). The other KOA result files (og/src/challenge_experiments/v*_outcomes.txt) are team fine-tuned
checkpoints, not this one.

Recommended runs (`picking_up_trash` atoms were added to predicates.json; radio terminates on success, so it gives
only about 1 positive step per success, which suits event timing but gives few positive frames):
```bash
R=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout
# 1. INSIDE on a task never in INSIDE training; ids 309 308 301 304 (7,901-step limit, ~45 min each)
sbatch --time=05:00:00 --export=ALL,TASK=picking_up_trash,INDICES="8 7 0 3",RUN_TAG=sel1 $R/shadow.sbatch
# 2. toggled_on transitions; ids 308 306 310 305 (3,224-step limit, ~20 min each)
sbatch --time=02:30:00 --export=ALL,TASK=turning_on_radio,INDICES="7 5 9 4",RUN_TAG=sel1 $R/shadow.sbatch
# 3. second radio sample of the same instances (success there is only ~30-50 %)
sbatch --time=02:30:00 --export=ALL,TASK=turning_on_radio,INDICES="7 5 9 4",RUN_TAG=sel2 $R/shadow.sbatch
```

## Exact commands (from a KOA login node)
```bash
R=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/rollout
# optional, CPU only, ~4 min: re-run the dry run (already done: dryrun/DRYRUN.log)
bash $R/dryrun/run_dryrun.sh
# pilot: task 67, public-test indices 0 1 2 (instance ids 301-303), 2x RTX 5000, 6 h
sbatch $R/shadow.sbatch
# resume after a crash / time-out: submit the SAME command again (finished episodes are skipped)
sbatch $R/shadow.sbatch
# alternatives (longer episodes -> more time)
sbatch --time=10:00:00 --export=ALL,TASK=clearing_food_from_table_into_fridge $R/shadow.sbatch
sbatch --time=10:00:00 --export=ALL,TASK=putting_dishes_away_after_cleaning $R/shadow.sbatch
# if the job exits 4 ("node cannot render"): resubmit excluding that node too
sbatch --exclude=gn-16-22-00,<node> $R/shadow.sbatch
```
Other `--export` knobs: `INDICES="0 1 2"`, `RUN_TAG=pilot` (output folder suffix), `MAX_STEPS=` (cap episode length),
`SHADOW_FRAME_EVERY=3`, `SHADOW_WRIST=1`, `SHADOW_NO_VIEWER=0` (1 = skip the unused viewer render; GPU-load mitigation,
untested). Tasks other than the four in `predicates.json` still get every Open/ToggledOn atom of their scope.
For a task outside π0.5's 50, first run `python3 $R/make_serve_overlay.py <task>` (adds its prompt).

Watch:
```bash
squeue -u $USER
tail -f $R/logs/slurm_shadow_pi05_<JOBID>.out
tail -f $R/runs/boxing_food_after_dinner_pilot/logs/runner.log
wc -l $R/runs/boxing_food_after_dinner_pilot/shadow/*/steps.jsonl      # grows ~3 lines/s while an episode runs
cat $R/runs/boxing_food_after_dinner_pilot/SUMMARY.md                  # written at the end (python3 $R/summarize.py <run dir> any time)
```
Runner exit codes: 0 done · 2 SAFETY STOP (`Error in action prediction` in the server log) · 4 node cannot render
(Vulkan device creation failed or uniform head frames) · 5 setup/static check failed.

## Outputs: `runs/<TASK>_<RUN_TAG>/`
```
json/<task>_<id>_0.json      team's result JSON (success, q_score + q trajectory every 300 steps, time, distance) + "shadow" key
videos/<task>_<id>_0.mp4     team's composite video
shadow/<task>_<id>_0/
  meta.json                  provenance (host, job, argv, prompt, knobs), resolved atoms -> object names + status,
                             cameras (K, cameraProjection, resolution, aperture), joint limits, goal conditions
  steps.jsonl / steps.parquet one row per env step t (1-based = eval.py's step counter; state AFTER the action at t)
  frames/{head,left_wrist,right_wrist}/<t:06d>.jpg   t = 1, every 3rd step, and the last step
  summary.json               per atom: transitions [[t, old, new], ...], first true step, final value
  DONE                       written last; missing = partial episode (crash), such dirs are renamed *.partial-<time>
logs/                        runner.log, serve_*.log, sim_<episode>_try<k>_<job>.log, manifest_<job>.txt (sha256 of all scripts)
SUMMARY.md, summary.json     table over episodes (summarize.py)
```
`steps.jsonl` row fields: `t, wall, action[23], proprio[61], base_pos, base_quat, pred{atom: 1/0/null}, joints{obj: q[]},
held{arm: object name}, goal_sat, goal_unsat, terminated, truncated`, and on frame steps `frames{cam: path}`,
`cam{cam: view[16], pos, quat}`, `obj_pose{inst: pos, quat, aabb[6]}`. `null` = could not evaluate, never false.
Estimated size: ~1 GB per 10k-step episode with wrists (unmeasured; set `SHADOW_WRIST=0` to cut ~half).

## Offline analysis (next step, not implemented here)
- Crops: project the verifier's closed-state AABB (as in `../data/scripts/build_candidates.py`, 25 % pad) with the
  logged `cam.head.view` + `cameras.head.cameraProjection` (USD row-vector convention; check K = 306/306/360/360),
  or project the logged world `aabb` directly. Write rows in the `../data/samples.parquet` schema with an image path
  instead of `video_path`/`frame`, then run the selected model's feature extraction + head.
- Truth labels are already per frame (`pred` at the frame's `t`). Frames where the object is not visible need the same
  visibility/occlusion QC as the demo set.
- Phases (counterfactual): (a) truth-defined phase boundaries (first `open(fridge)`, first `inside(tupperware, fridge)`,
  next close); (b) replay the shipped PhasePlanner rule (timer p90 + 1 s proprio quiet window; needs only proprio and
  time, both logged) on the 61-D proprio to get its would-be advance steps, then ask whether truth / the verifier
  agreed at each one. (b) needs `phase_planner_ref.py` from the team's remote branch (`origin/feat/phase-done-detector`)
  and its task-67 plan; not on disk here.

## Files
`shadow_eval.py` entry point (patches the team's Evaluator in-process; passes all args to the team's `eval.py`) ·
`shadow_logger.py` the logger · `predicates.json` atoms per task · `run_shadow.sh` one sim + one server, resumable,
watchdogs · `shadow.sbatch` Slurm wrapper · `serve_shadow.sh` + `serve_overlay/` + `make_serve_overlay.py` server with
prompt overlay · `summarize.py` run table · `dryrun/` CPU checks (`run_dryrun.sh`, `test_logger.py`, `DRYRUN.log`,
`server_prompt_check.log`) · `runtime/` private Isaac home/cache (created at run time) · `logs/` Slurm stdout.
