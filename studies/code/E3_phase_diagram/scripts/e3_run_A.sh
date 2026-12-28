#!/usr/bin/env bash
# e3_run_A.sh -- A-plan full-grid re-run WITH line continuation.
#
# Phase grids are solved line-by-line (fixed alpha and one margin, sweeping the
# other coordinate) with warm starts from the previous point, which fixes the
# metastable aligned-branch detection.  Each line is one OS process; the two
# phase grids launch 24 + 16 = 40 processes in parallel on the 64-core node.
#
# Settings (config/phase_diagram_v1.json): Sobol N=16384, n_random=20,
# tol=1e-9, max_iter=200, fp_cap=60 + Newton fallback.
#
# Usage (on the GPU node):  bash scripts/e3_run_A.sh 2026-12-02
set -u
TAGBASE="${1:-2026-12-02}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(dirname "$HERE")"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$PKG/logs"

run_lines () {  # $1 tag, $2 grid, $3 nshard
  local tag="$1" grid="$2" n="$3"
  echo "=== [$(date +%T)] $grid: $n line-shards -> $tag"
  for k in $(seq 0 $((n-1))); do
    python "$HERE/e3_phase_continuation.py" \
      --mode lines --grid "$grid" --tag "$tag" --shard "$k" "$n" \
      > "$PKG/logs/${tag}_shard${k}.log" 2>&1 &
  done
  wait
  python "$HERE/e3_phase_continuation.py" \
    --mode merge --tag "$tag"
}

# ---- phase_alpha_Delta: 24 lines (8 alpha x 3 dF) ----
run_lines "${TAGBASE}_cont_ad" phase_alpha_Delta 24
# ---- phase_alpha_dF: 16 lines (8 alpha x 2 Delta) ----
run_lines "${TAGBASE}_cont_adf" phase_alpha_dF 16

# ---- lambda section (independent points, improved settings) ----
echo "=== [$(date +%T)] lambda section"
for k in $(seq 0 26); do
  python "$HERE/e3_zeroT_phase.py" \
    --mode grid --grid lambda_section --tag "${TAGBASE}_lambda" --shard "$k" 27 \
    > "$PKG/logs/${TAGBASE}_lambda_shard${k}.log" 2>&1 &
done
wait
python "$HERE/e3_zeroT_phase.py" \
  --mode merge --tag "${TAGBASE}_lambda"

echo "=== [$(date +%T)] A-PLAN DONE"
