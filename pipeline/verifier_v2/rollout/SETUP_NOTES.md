# How the team runs π0.5 evaluation on KOA, and how the shadow run reuses it

Written 2026-11-30 by Claude Code from a read-only inspection of `/mnt/lustre/koa/scratch/lmoroz/og/` (`HANDOFF.md`,
`REPORT.md`, `run_pair.sh`, `run_pairs.sbatch`, `run_ablation.sh`, `pi05/`, `src/OmniGibson/omnigibson/eval/`) and the
team's run logs in `og/out/`. Nothing in `og/` was modified. Tags: **[V]** = verified (from source code, logs, or a CPU
check run here), **[U]** = unverified (needs the first GPU job).

## 1. The working recipe

| Item | Value | Source |
|---|---|---|
| Simulator container | `og/behavior.sif` = `docker://stanfordvl/behavior:3.9.3` (Ubuntu 24.04, Isaac Sim 5.1, conda env `behavior`) | HANDOFF [V] |
| Simulator code | private copy `og/src`, bound over `/behavior-src` in the image | HANDOFF, CPU import here [V] |
| Assets | `og/data` → `/data` (34 GB, incl. `2026-challenge-task-instances`) | REPORT [V] |
| Container flags | `apptainer run --nv --writable-tmpfs --home <fake home> -B og -B og/data:/data -B <cache>:/cache -B og/src:/behavior-src --env OMNIGIBSON_HEADLESS=1 --env OMNI_KIT_ACCEPT_EULA=YES --env TMPDIR=/cache/tmp --env SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt --env SSL_CERT_DIR=/etc/ssl/certs` | run_pair.sh [V] |
| Before apptainer | `unset APPTAINER_BIND SINGULARITY_BIND` (else `--nv` fails: "/libs/fakeroot already exists"); `APPTAINER_CACHEDIR=og/apptainer_cache` | HANDOFF [V] |
| Policy server | runs on the **host** (no container): `og/pi05/serve.sh <gpu> <port>` → `.venv/bin/python scripts/serve_b1k.py --task_name=<task> --control_mode=receeding_horizon --max_len=32 --port=<port> policy:checkpoint --policy.config=pi05_b1k-base --policy.dir=og/pi05/ckpt/pi05-b1kpt50-cs32`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.85`, `HF_HUB_OFFLINE=1`. Ready on "server listening" (~1–2 min, ~13.7 GB) | serve.sh, REPORT [V] |
| Checkpoint | public `sunshk/openpi_comet` `pi05-b1kpt50-cs32` (12.4 GB). Trained on the **50 tasks in `scripts/task_mapping.json` (task ids 0–49)** | ckpt dir, task_mapping.json [V] |
| Prompt | one fixed whole-task string per task, `task_mapping.json[task]["task"]`; no subtasks/phases (`fine_grained_level=0`); server sends no `policy_info` | eval_b1k_wrapper.py, serve shim [V] |
| Action cadence | client queries the server every env step; server runs inference every 32 steps (receding horizon, `max_len=32`) and replays its queue in between | wrapper code [V] |
| Sim client | `$OG python /behavior-src/OmniGibson/omnigibson/eval/eval.py --task-name <task> --mode public_test --policy websocket --host 127.0.0.1 --port <port> --env-wrapper omnigibson.eval.wrappers.RGBDFullResWrapper --robot-config /behavior-src/OmniGibson/omnigibson/eval/r1pro.yaml --instance-indices <i…> --write-video --output-dir <dir>` | run_pair.sh [V] |
| Mandatory wrapper | `RGBDFullResWrapper` (head 720×720, wrists 480×480, rgb + depth_linear); team measured the default wrapper roughly halves success | REPORT [V] |
| Instance selection | `--mode public_test --instance-indices i` → instance id `301+i` (20 public-test instances, ids 301–320). Team convention: indices 0–9 "reported", 10–19 "dev" (radio) | evaluator.py, HANDOFF [V] |
| GPUs | one GPU for the sim (`CUDA_VISIBLE_DEVICES=<even>`), one for the server (`<odd>`): a 16 GB card cannot hold both. RTX-class only (A4000/RTX 5000/L40); H100/A100/V100/A30 cannot render | REPORT, HANDOFF [V] |
| Slurm | `--account=uh --partition=gpu --gres=gpu:NV-RTX5000:4` (2 pairs), 24 CPUs, 96 GB, 12 h. Ran on gn-16-26-00 (job 14918018) and gn-16-30-00 (job 14918042) | run_pairs.sbatch, og/out/slurm_*.out [V] |
| Time limit | `max_steps = int(1.5 × mean human-demo length)` (task.jsonl). Task 67: 6697.7 → **10,046 steps** | evaluator.py, task.jsonl [V] |
| Time warp | **none** in the KOA recipe (sim and control at 30 Hz; physics 120 Hz). The "time warp 2" in STAGE1_REFRAME belongs to the shipped submission follower stack, which is not on KOA | macros.py, STAGE1_REFRAME [V] |
| Throughput | ~3.3–3.5 env steps/s wall: radio 3,225 steps in ~15 min; picking_up_trash 7,902 steps in 37–42 min. Load: ~2 min warm cache, ~8–10 min cold | REPORT, runner.log [V] |
| Outputs | `<out>/json/<task>_<id>_<rollout>.json` (success, q_score [+ trajectory if `B1K_Q_SAMPLE_INTERVAL`], time, agent distance), `<out>/videos/<task>_<id>_<rollout>.mp4` (wrists 224 + head 448 composite) | eval.py [V] |
| Safety checks | stop on any `Error in action prediction` in the server log (wrapper silently repeats last action); flag failed episodes with < 2 m total hand travel | run_pair.sh [V] |
| Vulkan health | 16 team sim logs in `og/out/`: 0 × "GPU crash is detected", 0 × "Failed to create any GPU devices" | grep of og/out [V] |

## 2. What the shadow run does differently (and why)

1. **Task 67 is not a π0.5 training task.** [V] `boxing_food_after_dinner` (id 67) is absent from the checkpoint's
   50-task `task_mapping.json`; the unchanged server raises `KeyError` for it. `serve_shadow.sh` runs the **same**
   server binary, checkpoint, config and flags from `rollout/serve_overlay/` as working directory, whose
   `scripts/task_mapping.json` = the team's 50 entries verbatim + a task-67 entry whose prompt is the team's 100-task
   prompt table entry (`og/src/challenge_experiments/quest_teleop/task_prompts.json`): *"After dinner, take the
   tupperware from the cabinet, put both tacos from the plates into it, put the tupperware in the refrigerator and
   close it, and put the two plates in the sink."* Verified on CPU that the server's wrapper loads this prompt
   (`dryrun/server_prompt_check.log`). **Consequence [U, but expected]:** π0.5-b1kpt50 is zero-shot on task 67; it may
   never reach the fridge. The team's real task-67 follower (`c_gp1k_999` + shipped PhasePlanner) is not on KOA
   (memory/STAGE1_REFRAME: GCS only). See README §"Choosing the task" for trained-task alternatives (25, 11).
2. **No team file is edited.** `shadow_eval.py` imports the team's `eval.py` and patches two `Evaluator` methods in
   its own process: `load_metrics` (appends `ShadowLogger` after the team's `AgentMetric`, `TaskMetric`) and
   `load_task_instance` (passes the instance id to the logger). Then it calls the team's `eval.main()` with the same
   arguments. The logger is called by the team's `Evaluator.step()` after the action is applied, reads
   `evaluator.obs` / object states, and writes files. Verified on CPU against the real classes (`dryrun/DRYRUN.log`).
3. Private runtime dirs: fake home and Isaac cache in `rollout/runtime/` (cold cache on the first episode, ~10 min);
   `og/` is bound **read-only** into the container; `PYTHONDONTWRITEBYTECODE=1`. The server's writable `TMPDIR` /
   `XDG_CACHE_HOME` also move to `rollout/runtime/` (diff in DRYRUN.log §3).
4. One sim launch **per episode** (team: one per block), so a Vulkan crash costs one episode; the server stays up
   across episodes and is restarted only if it dies.
5. Watchdog uses the shadow log itself (a `steps.jsonl` line every step) instead of "new result JSON", so a hang is
   caught in 15 min instead of waiting the full episode.
6. All logger file I/O runs in one background thread with a bounded queue. Reason [V, measured here]: creating
   100 KB files on KOA Lustre took median 8.3 ms, p99 75 ms, max 1.34 s (600 files, `dryrun/lustre_latency_probe/`);
   a synchronous first version of the logger had a 5.8 s worst step. With the thread, the logger costs the sim loop
   mean 7.5 ms / median 0.6 ms / max 68 ms per step on CPU (worst-case random-noise frames), vs ~290 ms per team
   sim step (≈ +3 %). Frames are copied before queueing; the queue applies back-pressure and never drops.

## 3. Isaac Sim / Vulkan failures seen on KOA, and mitigations

Evidence [V] (`../data_relational/`):
- Job 15683679 (relational replay, kill-shared, 1× RTX 5000): `[carb.graphics-vulkan.plugin] GPU crash is detected`
  after 3,290 s (~55 min), at raw row 3800/7196. The Kit log has the crash dump path; no earlier error.
- Job 15691821 on **gn-16-22-00**: at startup `carb::graphics::createInstance failed`, `Failed to create any GPU devices,
  including an attempt with compatibility mode`, `Graphics plugins not available`, and `omni.physx: CUDA libs are present,
  but no suitable CUDA GPU was found!` — yet `nvidia-smi` in the same job listed a Quadro RTX 5000. That replay
  continued because it does not render (cameras disabled, CPU physics). **A shadow run cannot continue in that state:
  it needs RGB.**
- That replay launched with `apptainer exec --cleanenv`. The team's eval (which never logged either error) uses
  `apptainer run` without `--cleanenv`. Hypothesis [U]: `--cleanenv` (or that node) broke Vulkan device creation.

Mitigations built in:
- Exactly the team's container invocation (`apptainer run --nv`, no `--cleanenv`), account/partition `uh`/`gpu`
  where the team's sims ran crash-free; `--exclude=gn-16-22-00` in `shadow.sbatch`.
- Fail fast: the runner greps the sim log and the newest Kit log every 30 s. "Failed to create any GPU devices" or the
  logger's own `RENDER_SUSPECT` (first 5 head frames uniform) → kill and **exit 4**: resubmit excluding that node.
  "GPU crash is detected" → kill and retry the episode (MAX_TRIES=2); the partial episode is moved aside, not deleted.
- Shorter GPU exposure per process: one episode per sim launch (task 67 ≈ 50–60 min, about the time the replay crashed).
- Optional lower render load, OFF by default to stay identical to the team: `SHADOW_NO_VIEWER=1` sets
  `gm.RENDER_VIEWER_CAMERA=False`, which stops rendering the unused 1280×720 viewer camera every step (robot cameras
  and the policy input are unaffected) [U: not tried on GPU]. Already minimal in the recipe: headless,
  `gm.ENABLE_HQ_RENDERING=False`, no GPU dynamics, render every sim step at 30 Hz. Rendering cannot be removed (the
  policy and the verifier both need RGB). Further options if crashes recur [U]: wrist-camera resolution cannot change
  (policy input), `--write-video` can be dropped (`--no-write-video`) since the logger stores frames, and an L40/A4000
  node type can be tried.

## 4. Unverified until the first GPU job
- Launch on a GPU node end to end (server ↔ sim through `shadow_eval.py`); real object-state values; real camera
  matrices; JPEG frame content; per-step logger overhead in the sim (CPU test: 7.5 ms mean, see DRYRUN.log);
  per-episode disk use (estimate ~1 GB per 10k steps with wrists).
- Slurm account `uh` / partition `gpu` are copied from the team's sbatch; confirm with
  `sacctmgr show assoc user=$USER format=account%20,partition%20`. Wall-time budget (6 h for 3 task-67 episodes) is
  derived from the team's steps/s, not measured for task 67.
- Whether π0.5 does anything task-relevant on task 67 (zero-shot prompt).
- Projection convention for crops: the log stores USD `cameraViewTransform` (world→camera, row-vector) and
  `cameraProjection` per camera plus the K matrix and object world poses/AABBs; expected fx = fy = 17/40·720 = 306 px,
  cx = cy = 360 (same as the demos the verifier was trained on) — confirm from `meta.json` → `cameras.head.K`.
- That the logger never changes behaviour: by construction it only reads (object-state reads are cached per step and
  are the same calls the BDDL goal check makes); OmniGibson rollouts are not bit-deterministic, so an A/B identity test
  is not possible.
