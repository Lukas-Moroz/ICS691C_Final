#!/bin/bash
# Shadow-mode pi0.5 rollouts: ONE sim (GPU SIM_GPU) + ONE pi0.5 server (GPU SRV_GPU), modelled on og/run_pair.sh.
# The policy runs exactly as in the team's eval; shadow_eval.py only adds a read-only logger (frames + simulator truth
# of BDDL atoms + proprio/actions) under $OUT/shadow/. Nothing controls the robot.
#
# Resumable: an episode is DONE when both $OUT/json/<task>_<id>_0.json and $OUT/shadow/<task>_<id>_0/DONE exist; those
# are skipped on re-run. A crashed/stalled episode is retried (MAX_TRIES); its partial files are moved aside, never
# deleted. One sim launch per episode, so a Vulkan crash costs at most one episode.
#
# Env (all optional): TASK (boxing_food_after_dinner), MODE (public_test), INDICES ("0 1 2" -> ids 301 302 303),
#   SIM_GPU (0), SRV_GPU (1), PORT_BASE, OUT ($ROLL/runs/<TASK>_<RUN_TAG>), RUN_TAG (pilot), MAX_TRIES (2),
#   LOAD_MIN (40), STALL_MIN (15), EPISODE_TIMEOUT (3h), MAX_STEPS (empty = benchmark limit), THREADS,
#   SHADOW_FRAME_EVERY (3), SHADOW_STATE_EVERY (1), SHADOW_WRIST (1), SHADOW_NO_VIEWER (0), DRY_RUN (0)
# Exit codes: 0 ok / all done, 2 SAFETY STOP (server action errors), 4 node cannot render (Vulkan/GPU device), 5 setup.
set -u
S=/mnt/lustre/koa/scratch/lmoroz/og
ROLL=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TASK=${TASK:-boxing_food_after_dinner}
MODE=${MODE:-public_test}
INDICES=${INDICES:-"0 1 2"}
SIM_GPU=${SIM_GPU:-0}
SRV_GPU=${SRV_GPU:-1}
PORT_BASE=${PORT_BASE:-$((20000 + (${SLURM_JOB_ID:-0} % 1000) * 20))}
RUN_TAG=${RUN_TAG:-pilot}
OUT=${OUT:-$ROLL/runs/${TASK}_${RUN_TAG}}
MAX_TRIES=${MAX_TRIES:-2}
LOAD_MIN=${LOAD_MIN:-40}          # sim start -> first logged step (cold shader cache ~10 min per og/HANDOFF.md)
STALL_MIN=${STALL_MIN:-15}        # no new shadow step line for this long -> kill the sim (normal: a line every ~0.3 s)
EPISODE_TIMEOUT=${EPISODE_TIMEOUT:-3h}
MAX_STEPS=${MAX_STEPS:-}
DRY_RUN=${DRY_RUN:-0}
export SHADOW_FRAME_EVERY=${SHADOW_FRAME_EVERY:-3} SHADOW_STATE_EVERY=${SHADOW_STATE_EVERY:-1}
export SHADOW_WRIST=${SHADOW_WRIST:-1} SHADOW_NO_VIEWER=${SHADOW_NO_VIEWER:-0}
export B1K_Q_SAMPLE_INTERVAL=${B1K_Q_SAMPLE_INTERVAL:-300}   # as og/run_pairs.sbatch: q every 300 steps in the result JSON
RT=$ROLL/runtime                  # private fake home + Isaac cache (never the team's og/home, og/cache)

unset APPTAINER_BIND SINGULARITY_BIND   # desktop-container leftovers break --nv (og/HANDOFF.md)
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$S/apptainer_cache}
APPT=$(command -v apptainer || command -v singularity)
mkdir -p "$OUT/logs" "$OUT/json" "$OUT/shadow" "$RT/home" "$RT/cache/tmp"
LOG=$OUT/logs/runner.log
log() { echo "[$(date -u +%F\ %T)] $*" | tee -a "$LOG"; }

case "$MODE" in public_test) ID0=301 ;; hidden_test) ID0=321 ;; train) ID0=0 ;; *) echo "bad MODE $MODE"; exit 5 ;; esac
PROMPT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]['task'])" \
    "$ROLL/serve_overlay/scripts/task_mapping.json" "$TASK" 2>/dev/null) || { echo "task $TASK missing from serve overlay (python3 $ROLL/make_serve_overlay.py $TASK)"; exit 5; }
export SHADOW_PROMPT="$PROMPT"
THREAD_ENV=""
[ -n "${THREADS:-}" ] && THREAD_ENV="--env OMP_NUM_THREADS=$THREADS --env TASKING_THREADS=$THREADS"
# Same container flags as og/run_pair.sh, except: private home/cache, og/ bound READ-ONLY, rollout/ bound, no .pyc writes.
OG="$APPT run --nv --writable-tmpfs --home $RT/home -B $S:$S:ro -B $ROLL -B $S/data:/data -B $RT/cache:/cache -B $S/src:/behavior-src --env OMNIGIBSON_HEADLESS=1 --env OMNI_KIT_ACCEPT_EULA=YES --env TMPDIR=/cache/tmp --env SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt --env SSL_CERT_DIR=/etc/ssl/certs --env PYTHONDONTWRITEBYTECODE=1 $THREAD_ENV $S/behavior.sif"
STEPS_ARG=""; [ -n "$MAX_STEPS" ] && STEPS_ARG="--max-steps $MAX_STEPS"
sim_cmd() {  # $1 = instance index, $2 = port
    echo "$OG python $ROLL/shadow_eval.py --task-name $TASK --mode $MODE --policy websocket --host 127.0.0.1 --port $2" \
         "--env-wrapper omnigibson.eval.wrappers.RGBDFullResWrapper --robot-config /behavior-src/OmniGibson/omnigibson/eval/r1pro.yaml" \
         "--instance-indices $1 --write-video --output-dir $OUT $STEPS_ARG"
}
ep_name() { echo "${TASK}_$((ID0 + $1))_0"; }
is_done() { [ -s "$OUT/json/$(ep_name "$1").json" ] && [ -f "$OUT/shadow/$(ep_name "$1")/DONE" ]; }

# ---------------------------------------------------------------- static checks (also the whole of DRY_RUN=1)
fail=0
for f in "$S/behavior.sif" "$S/src/OmniGibson/omnigibson/eval/eval.py" "$ROLL/shadow_eval.py" "$ROLL/shadow_logger.py" \
         "$ROLL/predicates.json" "$ROLL/serve_shadow.sh" "$S/pi05/ckpt/pi05-b1kpt50-cs32/params" \
         "$S/pi05/openpi-comet-b1k/.venv/bin/python"; do
    [ -e "$f" ] || { log "MISSING: $f"; fail=1; }
done
if [ "$MODE" != train ]; then
    sub=$([ "$MODE" = public_test ] && echo public || echo private)
    for i in $INDICES; do
        ls "$S"/data/2026-challenge-task-instances/scene_test/$sub/*/json/*_task_${TASK}_instances/*_${TASK}_0_$((ID0 + i))_template-tro_state.json >/dev/null 2>&1 \
            || { log "MISSING task instance file for $TASK id $((ID0 + i)) ($MODE)"; fail=1; }
    done
fi
[ "$fail" = 0 ] || { log "static checks failed"; exit 5; }
log "=== shadow run: task $TASK ($MODE, indices [$INDICES] -> ids $(for i in $INDICES; do printf '%s ' $((ID0 + i)); done)), sim GPU $SIM_GPU, server GPU $SRV_GPU, out $OUT ==="
log "prompt: $PROMPT"
log "knobs: frame_every=$SHADOW_FRAME_EVERY state_every=$SHADOW_STATE_EVERY wrist=$SHADOW_WRIST no_viewer=$SHADOW_NO_VIEWER max_steps=${MAX_STEPS:-benchmark} host=$(hostname -s) job=${SLURM_JOB_ID:-none}"
if [ "$DRY_RUN" = 1 ]; then
    for i in $INDICES; do
        is_done "$i" && log "  [dry] $(ep_name "$i"): DONE (would skip)" || log "  [dry] $(ep_name "$i"): would run"
    done
    log "  [dry] server: TASK=$TASK bash $ROLL/serve_shadow.sh $SRV_GPU <port>"
    log "  [dry] sim:    CUDA_VISIBLE_DEVICES=$SIM_GPU timeout -k 60 $EPISODE_TIMEOUT $(sim_cmd 0 '<port>')"
    exit 0
fi
{ echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  $(date -u)"; nvidia-smi -L 2>&1; sha256sum "$ROLL"/*.py "$ROLL"/*.sh "$ROLL"/*.json "$ROLL/serve_overlay/scripts/task_mapping.json"; } \
    > "$OUT/logs/manifest_${SLURM_JOB_ID:-$$}.txt" 2>&1

# ---------------------------------------------------------------- node-local server env (slow-Lustre nodes)
source "$ROLL/stage_local.sh"
trap 'stage_local_release' EXIT
# ---------------------------------------------------------------- server management
PORT=$PORT_BASE; SRV_PID=""; SIM_PID=""; SRV_LOG=""; NSRV=0
stop_server() { [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null && wait "$SRV_PID" 2>/dev/null; SRV_PID=""; }
stop_sim() {
    [ -n "$SIM_PID" ] && kill "$SIM_PID" 2>/dev/null && { sleep 30; kill -9 "$SIM_PID" 2>/dev/null; wait "$SIM_PID" 2>/dev/null; }
    SIM_PID=""
    pkill -9 -f "[s]hadow_eval.py .*--port $PORT " 2>/dev/null   # only our own leftover sim (matched by port)
}
trap 'log "interrupted"; stop_sim; stop_server; exit 130' INT TERM
start_server() {
    stop_server
    NSRV=$((NSRV + 1)); PORT=$((PORT_BASE + NSRV))   # fresh port per server: never talk to a leftover
    SRV_LOG=$OUT/logs/serve_${SLURM_JOB_ID:-local}_gpu${SRV_GPU}_$NSRV.log  # GPU in name: multi-pair jobs share a job id
    TASK=$TASK bash "$ROLL/serve_shadow.sh" "$SRV_GPU" "$PORT" > "$SRV_LOG" 2>&1 &
    SRV_PID=$!
    for _ in $(seq 1 300); do   # up to 10 min for the model to load
        grep -q "server listening" "$SRV_LOG" 2>/dev/null && { log "server up on port $PORT ($SRV_LOG)"; return 0; }
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 2
    done
    log "server did not start -- see $SRV_LOG"; stop_server; return 1
}
newest_kit_log() { find "$RT/home" "$RT/cache" -name 'kit_*.log' -newer "$1" 2>/dev/null | head -1; }

# ---------------------------------------------------------------- episode loop
for i in $INDICES; do
    name=$(ep_name "$i")
    for try in $(seq 1 "$MAX_TRIES"); do
        is_done "$i" && { log "$name: done"; break; }
        ts=$(date -u +%Y%m%dT%H%M%S)
        for f in "$OUT/json/$name.json" "$OUT/videos/$name.mp4"; do   # results of a broken earlier attempt: keep, move aside
            [ -e "$f" ] && mv "$f" "$f.superseded-$ts" && log "  moved aside $f"
        done
        if [ -z "$SRV_PID" ] || ! kill -0 "$SRV_PID" 2>/dev/null; then
            start_server || { sleep 30; continue; }
        fi
        simlog=$OUT/logs/sim_${name}_try${try}_${SLURM_JOB_ID:-local}.log
        log "$name | try $try | port $PORT | sim log $simlog"
        t0=$(date +%s)
        CUDA_VISIBLE_DEVICES=$SIM_GPU timeout -k 60 "$EPISODE_TIMEOUT" $(sim_cmd "$i" "$PORT") > "$simlog" 2>&1 &
        SIM_PID=$!
        steps=$OUT/shadow/$name/steps.jsonl; last=$(date +%s); size=-1; why=""; started=""
        while kill -0 "$SIM_PID" 2>/dev/null; do
            sleep 30
            now=$(date +%s)
            # Only this sim's own stdout: Kit logs live in the cache dir SHARED by all jobs, so another job's crash
            # matched here and killed healthy runs (2026-12-07, lunch att2 302 on gn-16-30-00). carb [Error] lines reach stdout.
            kit=""
            if grep -q "Failed to create any GPU devices" "$simlog" ${kit:+"$kit"} 2>/dev/null; then why=no_render_device; break; fi
            if grep -q "\[shadow\] RENDER_SUSPECT" "$simlog" 2>/dev/null; then why=render_suspect; break; fi
            if grep -q "GPU crash is detected" "$simlog" ${kit:+"$kit"} 2>/dev/null; then why=vulkan_gpu_crash; break; fi
            kill -0 "$SRV_PID" 2>/dev/null || { why=server_died; break; }
            # once this try has written a step, stay in the stall branch (the sim log is newer than steps.jsonl
            # during shutdown, which used to fall through to the no-first-step kill after a finished episode)
            if [ -f "$steps" ] && { [ -n "$started" ] || [ -n "$(find "$steps" -newer "$simlog" 2>/dev/null)" ]; }; then
                started=1
                s=$(stat -c %s "$steps"); [ "$s" != "$size" ] && { size=$s; last=$now; }
                [ $((now - last)) -gt $((STALL_MIN * 60)) ] && { why="stall_${STALL_MIN}min"; break; }
            elif [ $((now - t0)) -gt $((LOAD_MIN * 60)) ]; then
                why="no_first_step_${LOAD_MIN}min"; break
            fi
        done
        if kill -0 "$SIM_PID" 2>/dev/null; then stop_sim; rc="killed:$why"; else wait "$SIM_PID"; rc=$?; SIM_PID=""; fi
        nl=$( [ -f "$steps" ] && wc -l < "$steps" || echo 0)
        log "  sim exit $rc after $(( ($(date +%s) - t0) / 60 )) min; shadow lines $nl; done=$(is_done "$i" && echo yes || echo no)"
        n_err=$(grep -c "Error in action prediction" "$SRV_LOG" 2>/dev/null || true)
        if [ "${n_err:-0}" -gt 0 ]; then   # og/run_pair.sh SAFETY STOP 1: the wrapper hides model errors
            log "SAFETY STOP: 'Error in action prediction' in $SRV_LOG"; grep -m 3 "Error in action prediction" "$SRV_LOG" | tee -a "$LOG"
            stop_server; exit 2
        fi
        if [ "$why" = no_render_device ] || [ "$why" = render_suspect ]; then
            log "FATAL: this node cannot render RGB ($why). Resubmit excluding $(hostname -s) (sbatch --exclude=...)."
            stop_server; exit 4
        fi
        [ "$why" = server_died ] && stop_server
    done
    is_done "$i" || log "$name: STILL MISSING after $MAX_TRIES tries (missing != failure)"
done
stop_server
log "=== episodes finished; summary ==="
python3 "$ROLL/summarize.py" "$OUT" 2>&1 | tee -a "$LOG"
