#!/bin/bash
# SECONDARY (post hoc, 2026-12-07): detector score-threshold sweep for the best-of-K detector variant.
# The primary detector variant uses the tau / pair rule SELECTED on grounding/dev_sample (tau 0.01, top1); on rollouts
# that tau "detects" both nouns on ~95% of frames while the objects are in view on 5-21%, so detector visibility is
# nearly uninformative. This job rebuilds the detector table from the SAME detection cache at higher tau (unchanged
# rollout_eval/make_detector_table.py --tau) and runs score_bok_det.py select on each.
# usage: NAME=det_frames_b2_20261207 TAUS="0.1 0.2 0.3" sbatch detsweep.sbatch
#SBATCH --account=uh
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=bok_detsweep
set -euo pipefail
unset APPTAINER_BIND SINGULARITY_BIND
V=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2
S=$V/bestofk/score; E_=$V/rollout_eval; G=$V/grounding; SCRATCH_ROOT=/mnt/lustre/koa/scratch/lmoroz
: "${NAME:?}"; TAUS=${TAUS:-"0.1 0.2 0.3"}
module load tools/Singularity/latest >/dev/null 2>&1 || true
source "$G/env.sh"; grounding_check
RUN_DIR=$S/logs/runs/detsweep_${SLURM_JOB_ID}; mkdir -p "$RUN_DIR/home"
JOBTMP=$(mktemp -d /tmp/bok_sweep_XXXXXX); trap 'rm -rf "$JOBTMP"' EXIT
for t in $TAUS; do
  OUT=$S/tables/detector_${NAME}_tau$t
  [[ -e $OUT ]] || apptainer exec --home "$RUN_DIR/home" --bind "$SCRATCH_ROOT:$SCRATCH_ROOT:ro" --bind "$S:$S:rw" \
      "${GROUNDING_APPTAINER_ARGS[@]}" --bind "$JOBTMP:$JOBTMP:rw" --env "TMPDIR=$JOBTMP" --pwd "$E_" \
      "$GROUNDING_SIF" "$GROUNDING_PYTHON" -Bu "$E_/make_detector_table.py" --samples "$S/tables/$NAME" \
      --cache "$S/detections/$NAME" --out "$OUT" --tau "$t" --pair-rule top1 2>&1 | grep -v -i warn | tail -2
  source $V/encoder/env.sh
  SEL=$S/tables/detsel_${NAME#det_frames_}_tau$t
  [[ -e $SEL ]] || apptainer exec --bind "$SCRATCH_ROOT:$SCRATCH_ROOT" "${ENCODER_APPTAINER_ARGS[@]}" "$ENCODER_SIF" \
      "$ENCODER_PYTHON" -B $S/score_bok_det.py select --table "$OUT" --out "$SEL" | tr -d '\n' | cut -c1-600; echo
done
echo "[$(date -u '+%F %T')] done"
