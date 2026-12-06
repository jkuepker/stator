#!/usr/bin/env bash
# Sync /opt/code/stator -> spark1:~/code/stator and build + run ctest safely via fleetq (-j4, OOM guard).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ARGS="${BUILD_ARGS:--DSTATOR_WERROR=ON}"
EXPECT_MIN="${EXPECT_MIN:-15}"

rsync -az --delete \
  --exclude='.git/' \
  --exclude='.worktrees/' \
  --exclude='build/' \
  --exclude='build-*/' \
  --exclude='*.stator' \
  --exclude='*.dynamo' \
  --exclude='logs/' \
  "$ROOT_DIR/" spark1:~/code/stator/

fleetq run --host spark1 --expect "$EXPECT_MIN" --load cpu --mem 40 --label "stator build+ctest" -- ssh spark1 "
set -euo pipefail
export PATH=/usr/local/cuda/bin:\$PATH
export MAX_JOBS=4
export CMAKE_BUILD_PARALLEL_LEVEL=4
cd ~/code/stator
echo '=== pre-build free -g ==='
free -g
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ${BUILD_ARGS}
cmake --build build -j4
echo '=== post-build free -g ==='
free -g
cd build && ctest --output-on-failure
"
