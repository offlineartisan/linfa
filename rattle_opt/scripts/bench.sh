#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RO="$ROOT/rattle_opt"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
ROUNDS="${1:-25}"

cd "$RO"
bazel build --disk_cache="$DISK_CACHE" //:linfa_bridge //:liblinfa_rattle.so
mkdir -p "$RO/build"
cp -f "$RO/bazel-bin/liblinfa_rattle.so" "$RO/build/"
chmod 755 "$RO/build/liblinfa_rattle.so"
bazel shutdown

cd "$RO/harness"
CARGO_TARGET_DIR="$RO/build/harness-target" cargo build --release
taskset -c 0 "$RO/build/harness-target/release/linfa-rattle-harness" bench "$ROUNDS"
