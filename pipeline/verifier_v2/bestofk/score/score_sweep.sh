#!/bin/bash
# score the detector tau sweep (batch2): find each table's feature dir via its data_path, score, option-rescore
S=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2/bestofk/score; V=/mnt/lustre/koa/scratch/lmoroz/BEHAVIOR-1K-lukas-testing/predicate_classifier/verifier_v2
module load tools/Singularity/latest >/dev/null 2>&1; source $V/encoder/env.sh; cd /tmp
P() { apptainer exec --bind /mnt/lustre/koa/scratch/lmoroz:/mnt/lustre/koa/scratch/lmoroz "${ENCODER_APPTAINER_ARGS[@]}" "$ENCODER_SIF" "$ENCODER_PYTHON" -B "$@"; }
for t in 0.1 0.2 0.3; do for e in so400m base; do
  T=$S/tables/detsel_b2_20261207_tau$t
  F=$(grep -l "$T/samples.parquet" $S/features/$e/*/*.json 2>/dev/null | head -1); F=$(dirname "$F")
  echo "== tau $t $e features $F"
  [ -e $S/scored/det_b2_tau${t}_$e ] || P $S/score_bok_det.py score --table $T --features $F --classifier $V/bestofk/classifier_plus_$e --out $S/scored/det_b2_tau${t}_$e | head -4
  [ -e $S/scored/det_b2_tau${t}_${e}_opt ] || P $S/rescore_options.py --scored $S/scored/det_b2_tau${t}_$e --out $S/scored/det_b2_tau${t}_${e}_opt --check | tail -3
done; done
