#!/usr/bin/env bash
# e5_run.sh -- launch E5 production runs as detached nohup shard processes.
#
# Usage:
#   ./scripts/e5_run.sh tau_scan 12 2026-11-19_main
#   ./scripts/e5_run.sh exact 6 2026-11-19_exact
#   ./scripts/e5_run.sh certify 6 2026-11-19_certify
#   ./scripts/e5_run.sh btsplit 6 2026-11-19_btsplit
#
# Shards are independent OS processes writing <tag>_shardKofN.csv into
# data/processed/E5_smoothing_hinge/; logs go to code/E5_smoothing_hinge/logs/.
# The launcher exits immediately; monitor via the logs and the data directory,
# and merge when all shards are done:
#   $PY scripts/e5_tau_scan.py --mode merge --tag <tag>
set -u
MODE=${1:?usage: e5_run.sh <tau_scan|exact|certify|btsplit> <n_shards> <tag>}
N=${2:?}
TAG=${3:?}
shift 3 2>/dev/null || shift 3

PKG="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python}"
mkdir -p "$PKG/../logs"

case "$MODE" in
  tau_scan|exact|certify)
    SCRIPT=e5_tau_scan.py
    DRIVER_MODE="$MODE"
    ;;
  btsplit)
    SCRIPT=e5_beta_tau_split.py
    DRIVER_MODE="scan"
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 1
    ;;
esac

for k in $(seq 0 $((N - 1))); do
  nohup "$PY" -u "$PKG/$SCRIPT" --mode "$DRIVER_MODE" --tag "$TAG" \
    --shard "$k" "$N" "$@" \
    >"$PKG/../logs/${TAG}_${MODE}_shard${k}of${N}.log" 2>&1 &
done
echo "launched $N detached shards for mode=$MODE tag=$TAG"
echo "logs: code/E5_smoothing_hinge/logs/${TAG}_${MODE}_shard*of${N}.log"
