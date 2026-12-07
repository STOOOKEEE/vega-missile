#!/bin/bash
# Kernel profile of one missile run, under the GPU lock:
#   scripts/mi50/profile.sh NAME BINARY ARGS...   -> ~/prof/NAME/ (rocprofv3 CSV) and the top kernels
# Per-matrix GEMV times: python3 scripts/mi50/gemv_rows.py ~/prof/NAME/run_kernel_trace.csv
set -eu
here=$(cd "$(dirname "$0")" && pwd)
name=$1; shift
dir=~/prof/$name
rm -rf "$dir"; mkdir -p "$dir"
start=$(date +%s)
flock /tmp/gpu.lock /opt/rocm/bin/rocprofv3 --kernel-trace --stats -d "$dir" -o run --output-format csv -- "$@" > "$dir/stdout.log" 2>&1
echo "wall $(( $(date +%s) - start )) s (load included)"
grep -E "loaded|prompt:|decode:" "$dir/stdout.log" || true
python3 "$here/kstats.py" "$(find "$dir" -name "*kernel_stats.csv" | head -1)"
