#!/usr/bin/env bash
# e3_run_fill.sh -- R1-M2 W5-W10 gap-filling driver (runs on GPU node).
# Launches all independent fill jobs in parallel, waits, then merges.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LOG="$ROOT/logs"; mkdir -p "$LOG"
echo "=== $(date '+%F %T') fill driver start ==="

# ---- W6: re-run missing phase-diagram lines ----
for k in 0 1 2 3; do
  python scripts/e3_fill_missing.py \
    --grid phase_alpha_Delta --tag 2026-12-16_fill_ad --shard $k 4 \
    > "$LOG/fill_ad_shard$k.log" 2>&1 &
done
for k in 0 1 2 3 4; do
  python scripts/e3_fill_missing.py \
    --grid phase_alpha_dF --tag 2026-12-16_fill_adf --shard $k 5 \
    > "$LOG/fill_adf_shard$k.log" 2>&1 &
done

# ---- W7: lambda section at A-plan quality (27 points, N=16384 + Newton) ----
for k in 0 1 2 3 4 5; do
  python scripts/e3_zeroT_phase.py \
    --mode grid --grid lambda_section --tag 2026-12-16_lambda_A --shard $k 6 \
    > "$LOG/lambda_shard$k.log" 2>&1 &
done

# ---- W8: independent node-set certification ----
for k in 0 1 2 3; do
  python scripts/e3_certify.py \
    --tag 2026-12-16_certify --shard $k 4 \
    > "$LOG/certify_shard$k.log" 2>&1 &
done

# ---- W9: reachability at dF=2,4 (Fig.7 margin fill) ----
for k in 0 1 2 3; do
  python scripts/e3_reachability.py \
    --config phase_diagram_reach_fill.json --tag 2026-12-16_reach_fill --shard $k 4 \
    > "$LOG/reachfill_shard$k.log" 2>&1 &
done

# ---- W5/W10: aligned-branch stability + branch census (N=8192) ----
for k in 0 1 2 3; do
  python scripts/e3_branch_stability.py \
    --tag 2026-12-16_branch_stability --nodes 8192 --shard $k 4 \
    > "$LOG/stab_shard$k.log" 2>&1 &
done

wait
echo "=== $(date '+%F %T') all fill jobs done ==="

# ---- merge where the tool provides a merge mode ----
for tag in 2026-12-16_lambda_A; do
  python scripts/e3_zeroT_phase.py \
    --mode merge --tag "$tag" > "$LOG/merge_$tag.log" 2>&1 || true
done
for tag in 2026-12-16_reach_fill; do
  python scripts/e3_reachability.py \
    --merge --config phase_diagram_reach_fill.json --tag "$tag" > "$LOG/merge_$tag.log" 2>&1 || true
done
echo "=== $(date '+%F %T') fill driver finished ==="
