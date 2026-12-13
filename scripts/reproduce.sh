#!/usr/bin/env bash
# Regenerate every table, figure and number in the report from the frozen per-episode outputs in data/frozen,
# then compare them with the frozen reference copy in results/frozen. Runs on a laptop in about a minute;
# no GPU, simulator or BEHAVIOR-1K download is needed.
#
# usage: bash scripts/reproduce.sh            (writes outputs/)
#        OUT=/some/dir bash scripts/reproduce.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
OUT="${OUT:-$ROOT/outputs}"
export BOK_ROOT="$ROOT/data/frozen"          # cluster root, re-pointed at the frozen copy
export BOK_RESULTS="$OUT/results"            # analysis tables (.md/.csv) and CHECKS.md
export BOK_PAPER="$OUT/paper"                # LaTeX tables, figures, numbers.tex/json
export MPLBACKEND=Agg
FINAL="$ROOT/pipeline/verifier_v2/bestofk/final"
C="$FINAL/code"
O="$BOK_ROOT/bestofk/final/scored"
mkdir -p "$BOK_RESULTS" "$BOK_PAPER"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

# Same analysis stage as pipeline/verifier_v2/bestofk/final/run_final.sh (STAGE=analysis).
ORACLE=(batch1_20261207 batch2_20261207 trash_att4_20261208 lunch_att4_20261208 toys_new_20261208 sortcoll_20261209)
for e in so400m base controls; do
  dirs=()
  for T in "${ORACLE[@]}"; do dirs+=("$O/oracle_${T}_${e}_opt"); done
  log "best-of-K arms and bootstrap CIs, simulator-pose crops ($e)"
  "$PY" -B "$C/bok_analysis.py" --scored "${dirs[@]}" --out "$BOK_RESULTS/ORACLE_$e.md" > /dev/null
  log "K-curve ($e)"
  "$PY" -B "$C/bok_kcurve.py" --scored "${dirs[@]}" \
    --variants q_amended_proposed q_amended_prereg q_amended_proposed__vis q_amended_proposed__geom \
    --out "$BOK_RESULTS/KCURVE_$e.md" --kmax 4 > /dev/null
done
for e in so400m base; do
  for suf in "" _tau0.1 _tau0.2 _tau0.3; do
    if [ -e "$O/detall${suf}_$e" ]; then
      log "detector crops${suf:+ ($suf)} ($e)"
      "$PY" -B "$C/bok_analysis.py" --scored "$O/detall${suf}_$e" --out "$BOK_RESULTS/DET${suf}_$e.md" > /dev/null
    fi
  done
done
log "report tables, figures, numbers and consistency checks"
"$PY" -B "$FINAL/final_report.py" > "$OUT/final_report.log"

log "hyperparameter search table (leave-one-task-out grid search)"
"$PY" -B "$ROOT/scripts/hparam_table.py" --out "$OUT/hparam"
log "training-data statistics"
"$PY" -B "$ROOT/scripts/dataset_stats.py" --out "$OUT/dataset"
log "compare with the frozen reference outputs"
"$PY" -B "$ROOT/scripts/check_reproduction.py" --out "$OUT" --ref "$ROOT/results/frozen"
