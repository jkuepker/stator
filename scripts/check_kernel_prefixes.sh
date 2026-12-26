#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BAD=0

check_dir() {
    local dir="$1"
    local regex="$2"
    local label="$3"
    if [ ! -d "$dir" ]; then
        return 0
    fi
    while IFS= read -r line; do
        # Match __global__ void <name>(
        local fn
        fn="$(echo "$line" | sed -E 's/.*__global__[[:space:]]+void[[:space:]]+([A-Za-z0-9_]+).*/\1/')"
        if [[ ! "$fn" =~ $regex ]]; then
            echo "ERROR [$label]: kernel '$fn' does not match $regex ($line)"
            BAD=1
        fi
    done < <(grep -rnE "__global__[[:space:]]+void[[:space:]]+" "$dir" || true)
}

check_dir "$ROOT_DIR/src/kernels" "^st_" "common"
check_dir "$ROOT_DIR/src/models/qwen4/kernels" "^qw4_" "qwen4"
check_dir "$ROOT_DIR/src/models/inkling2/kernels" "^ink_" "inkling2"
check_dir "$ROOT_DIR/src/models/deepseek_v41/kernels" "^ds41_" "deepseek_v41"
check_dir "$ROOT_DIR/src/models/muse_glimmer/kernels" "^mg_" "muse_glimmer"
check_dir "$ROOT_DIR/src/models/nemochonk/kernels" "^nc_" "nemochonk"

if [ "$BAD" -ne 0 ]; then
    exit 1
fi
echo "Kernel prefix check OK."
