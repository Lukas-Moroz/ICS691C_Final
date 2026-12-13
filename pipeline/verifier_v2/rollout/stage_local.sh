# Sourced by run_shadow.sh (bash). Node-local copy of the pi0.5 server's Python environment, for nodes whose Lustre
# metadata is slow (2026-12-07: gn-15-35-00 and gn-16-34-00, where `import jax` took > 60 s and the server never
# started in 10 min). The copy is the byte-for-byte tar made by make_local_env.sbatch; serve_shadow.sh uses it via
# PI05_LOCAL. Checkpoint, simulator and outputs stay on Lustre. One copy per node and user, shared by that node's
# jobs (flock), reference-counted and removed when the last job using it exits. Any failure -> original Lustre paths.
_stage_tar=$ROLL/runtime/local_env/pi05_local.tar
_stage_P=/mnt/lustre/koa/scratch/lmoroz/og/pi05
_stage_D=/tmp/lm_pi05_node_$(id -u)
_stage_me=${SLURM_JOB_ID:-local}.$$
stage_local_release() {
    [ -n "${_stage_held:-}" ] || return 0
    (
        flock -w 600 9 || exit 0
        rm -f "$_stage_D.users/$_stage_me"
        if [ -z "$(ls -A "$_stage_D.users" 2>/dev/null)" ]; then rm -rf "$_stage_D" "$_stage_D.users"; fi
    ) 9>"$_stage_D.lock"
    _stage_held=""
}
if [ -z "${PI05_LOCAL:-}" ] && [ -f "$_stage_tar" ]; then
    if (
        flock -w 1800 9 || exit 1
        mkdir -p "$_stage_D.users" && touch "$_stage_D.users/$_stage_me" || exit 1
        if [ ! -f "$_stage_D/READY" ]; then
            rm -rf "$_stage_D" "$_stage_D.part"
            mkdir -p "$_stage_D.part" && tar -xf "$_stage_tar" -C "$_stage_D.part" || exit 1
            for l in "$_stage_D.part"/openpi-comet-b1k/.venv/bin/python*; do
                [ -L "$l" ] || continue
                t=$(readlink "$l"); ln -sfn "${t/#$_stage_P/$_stage_D}" "$l"
            done
            sed -i "s#$_stage_P#$_stage_D#g" "$_stage_D.part"/openpi-comet-b1k/.venv/pyvenv.cfg \
                "$_stage_D.part"/openpi-comet-b1k/.venv/lib/python3.11/site-packages/*.pth
            mv "$_stage_D.part" "$_stage_D"
            (cd /tmp && timeout 300 "$_stage_D/openpi-comet-b1k/.venv/bin/python" -c "import jax, openpi, openpi_client") \
                || { rm -rf "$_stage_D"; exit 1; }
            touch "$_stage_D/READY"
        fi
    ) 9>"$_stage_D.lock"; then
        export PI05_LOCAL=$_stage_D; _stage_held=1
        echo "[$(date -u +%F\ %T)] node-local server env: PI05_LOCAL=$PI05_LOCAL ($(hostname -s))" | tee -a "$LOG"
    else
        rm -f "$_stage_D.users/$_stage_me" 2>/dev/null
        echo "[$(date -u +%F\ %T)] node-local staging failed on $(hostname -s); using Lustre paths" | tee -a "$LOG"
    fi
fi
