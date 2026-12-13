#!/bin/bash
# FINAL pipeline for the best-of-K paper (2026-12-09). Re-scores every frozen table with ONE code snapshot
# (final/code/, copied from bestofk/score/ at freeze time) into final/scored/, then the analyses into final/results/.
# Inputs (frozen, read-only): bestofk/score/tables/*, bestofk/score/features/*, bestofk/classifier_plus_{so400m,base},
# rollout/runs/*/{json,shadow/*/meta.json}. Never writes outside final/. Idempotent: existing outputs are kept.
# usage: STAGE=oracle|det|analysis bash run_final.sh
set -uo pipefail
V=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2
S=$V/bestofk/score; F=$V/bestofk/final; C=$F/code; O=$F/scored; R=$F/results
mkdir -p $O $R
module load tools/Singularity/latest >/dev/null 2>&1; source $V/encoder/env.sh; cd /tmp
P() { apptainer exec --bind /mnt/lustre/koa/scratch/lmoroz:/mnt/lustre/koa/scratch/lmoroz "${ENCODER_APPTAINER_ARGS[@]}" "$ENCODER_SIF" "$ENCODER_PYTHON" -B "$@"; }
feat() { local X; X=$(grep -l "$S/tables/$1/samples.parquet" $S/features/$2/*/*.json 2>/dev/null | head -1); [ -n "$X" ] && dirname "$X"; }
log() { echo "[$(date -u '+%F %T')] $*"; }
ORACLE="batch1_20261207 batch2_20261207 trash_att4_20261208 lunch_att4_20261208 toys_new_20261208 sortcoll_20261209"
DETP="detsel_b1_20261207 detsel_b2_20261207b detsel_toysnew_20261208 detsel_sorting_20261209 detsel_collecting_20261209"
dett() { echo "detsel_20261207_tau$1 detsel_b2_20261207_tau$1 detsel_toysnew_20261208_tau$1 detsel_sorting_20261209_tau$1 detsel_collecting_20261209_tau$1"; }
ENCS="so400m base"

case ${STAGE:?} in
oracle)
  for T in $ORACLE; do
    for e in $ENCS; do
      D=$O/oracle_${T}_$e; X=$(feat $T $e) || { log "NO FEATURES $T $e"; exit 3; }
      [ -e $D ] || { log "score $T $e ($X)"; P $C/score_bok.py --table $S/tables/$T --features $X --classifier $V/bestofk/classifier_plus_$e --out $D | tail -2; }
      [ -e ${D}_opt ] || P $C/rescore_options.py --scored $D --out ${D}_opt > /dev/null
    done
    D=$O/oracle_${T}_controls
    [ -e $D ] || P $C/controls.py --scored $O/oracle_${T}_so400m --table $S/tables/$T --out $D --atoms > /dev/null
    [ -e ${D}_opt ] || P $C/rescore_options.py --scored $D --out ${D}_opt > /dev/null
    log "oracle $T done"
  done ;;
det)
  for e in $ENCS; do
    for t in "" 0.1 0.2 0.3; do
      if [ -z "$t" ]; then TS=$DETP; suf=""; else TS=$(dett $t); suf=_tau$t; fi
      parts=()
      for T in $TS; do
        [ -e $S/tables/$T ] || { log "MISSING TABLE $T"; exit 3; }
        D=$O/det_${T}_$e; X=$(feat $T $e) || { log "NO FEATURES $T $e"; exit 3; }
        [ -e $D ] || { log "score $T $e"; P $C/score_bok_det.py score --table $S/tables/$T --features $X --classifier $V/bestofk/classifier_plus_$e --out $D | tail -1; }
        [ -e ${D}_opt ] || P $C/rescore_options.py --scored $D --out ${D}_opt > /dev/null
        parts+=(${D}_opt)
      done
      M=$O/detall${suf}_$e
      [ -e $M ] || P $C/merge_det.py --scored "${parts[@]}" --out $M
    done
  done ;;
analysis)
  for e in $ENCS controls; do
    dirs=(); for T in $ORACLE; do dirs+=($O/oracle_${T}_${e}_opt); done
    P $C/bok_analysis.py --scored "${dirs[@]}" --out $R/ORACLE_$e.md > /dev/null
    P $C/bok_kcurve.py --scored "${dirs[@]}" --variants q_amended_proposed q_amended_prereg q_amended_proposed__vis q_amended_proposed__geom --out $R/KCURVE_$e.md --kmax 4 > /dev/null
  done
  for e in $ENCS; do for suf in "" _tau0.1 _tau0.2 _tau0.3; do
    [ -e $O/detall${suf}_$e ] && P $C/bok_analysis.py --scored $O/detall${suf}_$e --out $R/DET${suf}_$e.md > /dev/null
  done; done
  P $F/final_report.py ;;
esac
log "stage $STAGE done"
