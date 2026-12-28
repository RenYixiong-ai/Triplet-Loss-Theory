#!/usr/bin/env bash
# E6 multiclass geometry — one-command reproduction entry point.
#
# Stages:
#   smoke  : H subsets (K2_H, K3_H, K5_H), repeat 0 — pipeline / timing check
#   main   : all 6 subsets x repeats 0-4, three shards (GPU serial per shard)
#   summary: aggregate run files and write summary.csv / predictions.csv
#   figure : build fig10 / fig11 / diagnostics figures from summary.csv
#
# Usage:
#   bash scripts/e6_run.sh smoke
#   bash scripts/e6_run.sh main 2026-11-18_main
#   bash scripts/e6_run.sh summary 2026-11-18_main
#   bash scripts/e6_run.sh figure 2026-11-18_main
#
# Environment: conda `normal`; CUDA visible (device auto-detected). TMPDIR and
# MPLCONFIGDIR are localised to code/E6_multiclass_geometry/tmp for isolation.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(dirname "$HERE")"
export TMPDIR="$PKG/tmp"
export MPLCONFIGDIR="$PKG/tmp"
mkdir -p "$TMPDIR"

STAGE="${1:-help}"
TAG="${2:-2026-11-18_main}"
RUN_DIR="$PKG/../../data/processed/E6_multiclass_geometry/$TAG"

case "$STAGE" in
  smoke)
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python3 "$HERE/e6_subset_experiment.py" \
      --stage smoke --run-tag "${TAG}" | tee "$PKG/logs/smoke.log"
    ;;
  main)
    # three shards in parallel; each shard runs its jobs serially (CUDA + fork unsafe)
    for i in 0 1 2; do
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python3 "$HERE/e6_subset_experiment.py" \
        --stage main --shard "$i/3" --run-tag "$TAG" > "$PKG/logs/main_shard$i.log" 2>&1 &
    done
    wait
    ;;
  summary)
    python3 "$HERE/e6_summarize.py" "$RUN_DIR" | tee "$PKG/logs/summary.log"
    ;;
  figure)
    E6_RUN_DIR="$RUN_DIR" python3 "$HERE/e6_make_figure.py"
    ;;
  *)
    echo "usage: bash scripts/e6_run.sh {smoke|main|summary|figure} [run-tag]"
    ;;
esac
