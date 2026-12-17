#!/usr/bin/env bash
# Profile naive vs flash attention with Nsight Compute.
#   Usage: N=4096 B=2 H=8 CAUSAL=0 bash scripts/profile.sh
# Needs GPU performance-counter access (run with sudo, or set the driver option
# NVreg_RestrictProfilingToAdminUsers=0). On Colab/Kaggle ncu usually works as-is.
set -euo pipefail
cd "$(dirname "$0")/.."

N=${N:-4096}; B=${B:-2}; H=${H:-8}; CAUSAL=${CAUSAL:-0}
EXTRA=""; [[ "$CAUSAL" == "1" ]] && EXTRA="--causal"
OUT=profiles; mkdir -p "$OUT"
TAG="N${N}_B${B}_H${H}_c${CAUSAL}"
APP=(./flash_attn --profile --n "$N" --b "$B" --h "$H" $EXTRA)

METRICS=$(paste -sd, <<'EOF'
gpu__time_duration.sum
dram__throughput.avg.pct_of_peak_sustained_elapsed
dram__bytes_read.sum
dram__bytes_write.sum
lts__t_bytes.sum
sm__throughput.avg.pct_of_peak_sustained_elapsed
sm__warps_active.avg.pct_of_peak_sustained_active
sm__maximum_warps_per_active_cycle_pct
launch__registers_per_thread
launch__shared_mem_per_block_static
launch__occupancy_limit_registers
launch__occupancy_limit_shared_mem
launch__occupancy_limit_warps
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
EOF
)

echo ">> collecting key metrics ($TAG)"
ncu --metrics "$METRICS" --csv --page raw --print-units base \
    --print-kernel-base function \
    --kernel-name regex:"flash|naive" \
    "${APP[@]}" > "$OUT/metrics_$TAG.csv"

echo ">> collecting full report (open in Nsight Compute GUI)"
ncu --set full --import-source yes \
    --kernel-name regex:"flash|naive" \
    -o "$OUT/full_$TAG" -f "${APP[@]}" > /dev/null

python3 scripts/ncu_report.py "$OUT/metrics_$TAG.csv" | tee "$OUT/summary_$TAG.md"
echo ">> wrote $OUT/summary_$TAG.md and $OUT/full_$TAG.ncu-rep"
