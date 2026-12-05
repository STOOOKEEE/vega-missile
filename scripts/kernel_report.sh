#!/usr/bin/env bash
# Prints per-kernel register usage, scratch, LDS and occupancy of the gfx906 code object
# (from clang's -Rpass-analysis=kernel-resource-usage), building missile-kernels if needed.
# Usage: scripts/kernel_report.sh [cargo build args...]   e.g. --release
set -euo pipefail
cd "$(dirname "$0")/.."

out_dir=$(cargo build -p missile-kernels --message-format=json "$@" \
    | grep '"reason":"build-script-executed"' \
    | grep '#missile-kernels@' \
    | sed -E 's/.*"out_dir":"([^"]*)".*/\1/' \
    | tail -n 1)
report="$out_dir/kernel_resource_usage.txt"
if [[ -z "$out_dir" || ! -s "$report" ]]; then
    echo "no resource report: was a code object built? (see cargo warnings)" >&2
    exit 1
fi

# Keep only remark payloads: "Function Name: k" starts a kernel, other lines are metrics.
grep 'remark:' "$report" \
    | sed -E 's/.*remark: *//; s/ *\[-Rpass-analysis=kernel-resource-usage\]$//' \
    | awk '/^Function Name:/ { sub(/^Function Name: */, ""); printf "%s%s\n", (n++ ? "\n" : ""), $0; next }
           { printf "  %s\n", $0 }'
