#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RO="$ROOT/rattle_opt"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
DUP_SCAN="${RATTLE_DSP:-$HOME/rattle}/docs/dsp/tools/dup_scan.py"

echo "=== 1. Rattle formal proofs & tests (dsp_core, math_f64, base, opt) ==="
cd "$RO"
bazel test --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --nocache_test_results --disk_cache="$DISK_CACHE" \
    @rattle_dsp_proofs//dsp_core:dsp_core_test \
    @rattle_dsp_proofs//math_f64:math_f64_test \
    //base/... //opt/...

echo "=== 2. Build proved bridge & shared library ==="
bazel build --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --disk_cache="$DISK_CACHE" //:linfa_bridge //:liblinfa_rattle.so
mkdir -p "$RO/build"
cp -f "$RO/bazel-bin/liblinfa_rattle.so" "$RO/build/"
chmod 755 "$RO/build/liblinfa_rattle.so"
bazel shutdown

echo "=== 3. Zero-axiom and zero-duplicate checks ==="
if grep -rnE '\b(axiom|postulate|admit|sorry)\b' "$RO/base" "$RO/opt" "$RO/src" "$RO/proofs"; then
    echo "ERROR: axiom found in rattle_opt/"
    exit 1
fi
echo "Axiom check: 0 axioms"

if [ -f "$DUP_SCAN" ]; then
    dups="$(python3 "$DUP_SCAN" --min 2 --extra "$RO" | grep -E "DUPLICATE|linfa" || true)"
    if [ -n "$dups" ]; then
        echo "ERROR: duplicate found:"
        echo "$dups"
        exit 1
    fi
    echo "Duplicate scan: 0 dsp_core duplicates"
fi

echo "=== 4. Direct Rust FFI parity check ==="
cd "$RO/harness"
CARGO_TARGET_DIR="$RO/build/harness-target" cargo build --release
taskset -c 0 "$RO/build/harness-target/release/linfa-rattle-harness" parity

echo "=== 5. Upstream linfa-kernel release test suite ==="
cd "$ROOT"
cargo test --release -p linfa-kernel

echo "ALL CHECKS PASSED"
