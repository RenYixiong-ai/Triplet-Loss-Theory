#!/usr/bin/env bash
# e2_run.sh -- one-command driver for the R1-M1 / E2 experiment suite (Route C).
#
# Stages
#   zt      : zero-temperature scans (fig2 5th/4th/7th Delta sections, alpha=1.2 row,
#             full 46-point dF grid of Fig. 7, and quadrature certification)
#   fb      : small-dF finite-beta ladder (+ bridge point Delta=0.5, dF=2)
#   all     : zt then fb
#
# Every stage runs N parallel OS processes (shards), then merges them into one CSV.
# Nothing is overwritten: re-running with the same TAG aborts; use a new TAG.
#
# Usage:  ./scripts/e2_run.sh all 12 2026-11-18
set -u
STAGE="${1:-all}"
NSHARD="${2:-12}"
TAGBASE="${3:-$(date +%F)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(dirname "$HERE")"
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$PKG/logs"

run_grid () {  # $1 = mode, $2 = grid name (or "certify"), $3 = tag
  local mode="$1" grid="$2" tag="$3"
  echo "=== [$(date +%T)] $mode $grid -> $tag ($NSHARD shards)"
  for k in $(seq 0 $((NSHARD-1))); do
    if [ "$mode" = "certify" ]; then
      "$PY" "$HERE/e2_zeroT_scan.py" --mode certify --tag "$tag" \
            --shard "$k" "$NSHARD" > "$PKG/logs/${tag}_shard${k}.log" 2>&1 &
    else
      "$PY" "$HERE/e2_zeroT_scan.py" --mode grid --grid "$grid" --tag "$tag" \
            --shard "$k" "$NSHARD" > "$PKG/logs/${tag}_shard${k}.log" 2>&1 &
    fi
  done
  wait
  "$PY" "$HERE/e2_zeroT_scan.py" --mode merge --tag "$tag" || return 1
}

run_fb () {  # $1 = tag
  local tag="$1"
  echo "=== [$(date +%T)] finite-beta ladder -> $tag ($NSHARD shards)"
  for k in $(seq 0 $((NSHARD-1))); do
    "$PY" "$HERE/e2_finite_beta.py" --tag "$tag" --shard "$k" "$NSHARD" \
          > "$PKG/logs/${tag}_shard${k}.log" 2>&1 &
  done
  wait
  "$PY" "$HERE/e2_finite_beta.py" --mode merge --tag "$tag" || return 1
}

case "$STAGE" in
  zt)
    run_grid grid fig2    "${TAGBASE}_fig2"
    run_grid grid alpha12 "${TAGBASE}_alpha12"
    run_grid grid fig7    "${TAGBASE}_fig7grid"
    run_grid certify certify "${TAGBASE}_certify"
    ;;
  fb)
    run_fb "${TAGBASE}_ladder"
    ;;
  all)
    run_grid grid fig2    "${TAGBASE}_fig2"
    run_grid grid alpha12 "${TAGBASE}_alpha12"
    run_grid grid fig7    "${TAGBASE}_fig7grid"
    run_grid certify certify "${TAGBASE}_certify"
    run_fb "${TAGBASE}_ladder"
    ;;
  *)
    echo "unknown stage $STAGE" >&2; exit 2;;
esac
echo "=== [$(date +%T)] done"
