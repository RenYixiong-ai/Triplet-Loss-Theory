#!/usr/bin/env bash
# e3_run.sh -- remote driver for R1-M2 / E3 (W1 W2 W3).
#
# Runs, in order: W1 M=0 stability sweep; W2 phase grids (alpha-Delta, alpha-dF,
# lambda section); W3 reachability.  Each stage launches NSHARD single-threaded
# OS processes (shards), waits, then merges into one CSV.  Nothing overwritten.
#
# Usage (on the GPU node):  bash scripts/e3_run.sh 48 2026-12-02
set -u
NSHARD="${1:-48}"
TAGBASE="${2:-2026-12-02}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(dirname "$HERE")"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$PKG/logs"

run_stage () {  # $1 = tag, $2... = python args (without --shard)
  local tag="$1"; shift
  echo "=== [$(date +%T)] stage $tag ($NSHARD shards): $*"
  for k in $(seq 0 $((NSHARD-1))); do
    python "$@" --shard "$k" "$NSHARD" \
      > "$PKG/logs/${tag}_shard${k}.log" 2>&1 &
  done
  wait
  echo "=== [$(date +%T)] merging $tag"
}

# ---- W1 ----
run_stage "${TAGBASE}_m0" "$HERE/e3_m0_stability.py" --mode sweep --grid m0_stability --tag "${TAGBASE}_m0"
python "$HERE/e3_m0_stability.py" --mode merge --tag "${TAGBASE}_m0"

# ---- W2 ----
run_stage "${TAGBASE}_phase_ad" "$HERE/e3_zeroT_phase.py" --mode grid --grid phase_alpha_Delta --tag "${TAGBASE}_phase_ad"
python "$HERE/e3_zeroT_phase.py" --mode merge --tag "${TAGBASE}_phase_ad"

run_stage "${TAGBASE}_phase_adf" "$HERE/e3_zeroT_phase.py" --mode grid --grid phase_alpha_dF --tag "${TAGBASE}_phase_adf"
python "$HERE/e3_zeroT_phase.py" --mode merge --tag "${TAGBASE}_phase_adf"

run_stage "${TAGBASE}_lambda" "$HERE/e3_zeroT_phase.py" --mode grid --grid lambda_section --tag "${TAGBASE}_lambda"
python "$HERE/e3_zeroT_phase.py" --mode merge --tag "${TAGBASE}_lambda"

# ---- W3 ----
run_stage "${TAGBASE}_reach" "$HERE/e3_reachability.py" --tag "${TAGBASE}_reach"
python "$HERE/e3_reachability.py" --merge --tag "${TAGBASE}_reach"

echo "=== [$(date +%T)] ALL DONE"
