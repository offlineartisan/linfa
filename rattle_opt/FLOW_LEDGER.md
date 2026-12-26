# Flow Ledger: `rust-ml/linfa` (`linfa-kernel` Dense Gaussian RBF Kernel)

## 1. Session & Upstream Rules Record

- **Repo:** `rust-ml/linfa` (`/home/offlineartisan/code/rattle-scratchpad/linfa`)
- **Base commit:** `cb72789159eb1954ca8e715e80ef1e4de46f41d3` (`upstream/master`)
- **Topic branch:** `perf/linfa-kernel-gaussian-exp` (`12b62cf`, 1 commit, `algorithms/linfa-kernel/src/lib.rs` only, zero `rattle_opt/` files)
- **License (root & target files):** `MIT OR Apache-2.0` (permissive; `copyleft_flag: false`; `rattle-opt` stays local per implementer invariant)
- **AI policy:** None stated in `CONTRIBUTE.md` or `README.md`.
- **Issue-first rule:** None stated.
- **PR base branch / template:** `master`; no `.github/PULL_REQUEST_TEMPLATE.md`.
- **Required gates:** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --release -p linfa-kernel` (default + `serde`), consumer crates (`linfa-hierarchical`, `linfa-reduction`, `linfa-svm`).
- **Overlapping PRs:** `cb72789` (`#451`) recently merged symmetry optimization for Linear/Polynomial in `dense_from_fn`, leaving `dense_gaussian` untouched. No open PRs touch `algorithms/linfa-kernel/src/lib.rs`.
- **Host hardware & toolchain:**
  - OS: Linux x86-64
  - CPU: AMD Ryzen 9 7900X3D 12-Core Processor (AVX2, FMA, AVX-512)
  - Rust: `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1`
  - Bazel: `8.4.2`, disk cache `${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}`

## 2. Jev Proof Match & Reuse Record

- Scout Jev dossier (`scouts/linfa.json`): `jev_family = math_f64_transcendental` (1.00), `jev_coverage = 1.78`, `jev_headroom = 2.85`.
- Local `jev_proof_match.py` invocation failed to parse `load_f64x4` in `dsp_core/src/lib.rt` (non-blocking); inspected `@rattle_dsp_proofs//math_f64` and `@rattle_dsp_proofs//dsp_core` directly.
- Reused shared proofs (zero duplicates confirmed by `dup_scan.py --min 2 --extra rattle_opt`):
  - `@rattle_dsp_proofs//math_f64`: `exp_f64_scalar`, `exp_f64_batch_scalar`, `exp_core_single_f64x4`, `exp_f64_batch_floor`, specs `exp64_spec`, `FloorExp64Fast`
  - `@rattle_dsp_proofs//dsp_core`: `mul64`, `load_f64x4`, `store_f64x4`, specs `lane_f64`, `clane_f64`, `lane_z`, lemmas `Canon`, `SimdLanes`, `SimdLanes64`

## 3. Frozen Oracle (Unmodified `upstream/master` `cb72789`)

- Binary dump: `oracle_upstream.bin` (`27,547` `f64` values, SHA-256 `db7dadfa060b7322677ab79ba32e7b1ed5fda1f6021d2e565de84d92bc9d79fb`)
  - `n=61, d=1, eps=1/3`: `count=3721`, `fnv1a=0xe4787517fca82f34`
  - `n=61, d=7, eps=7/3`: `count=3721`, `fnv1a=0xe6e272ad5daacf34`
  - `n=61, d=33, eps=11`: `count=3721`, `fnv1a=0x147fcff4b1da5760`
  - `n=128, d=3, eps=0.5`: `count=16384`, `fnv1a=0x274d0fa1ae3bf6fd`

## 4. Proved Rattle Crates & Codegen Audit (`rattle_opt/`)

- Command: `bazel test --nocache_test_results --disk_cache="$RATTLE_BAZEL_DISK_CACHE" @rattle_dsp_proofs//dsp_core:dsp_core_test @rattle_dsp_proofs//math_f64:math_f64_test //base/... //opt/...` and `bazel build //:linfa_bridge //:liblinfa_rattle.so`
- Verdicts:
  - `@rattle_dsp_proofs//dsp_core:dsp_core_test`: **PASSED** (0 axioms)
  - `@rattle_dsp_proofs//math_f64:math_f64_test`: **PASSED** (0 axioms)
  - `//base:linfa_base` & `//base:linfa_base_test`: **PASSED** (`#![total]`, `proved = True`, 0 axioms)
  - `//opt:linfa_opt` & `//opt:linfa_opt_test`: **PASSED** (`#![total]`, `proved = True`, 0 axioms; proved 0-ULP lane-for-lane `gaussian_rbf_row_opt == gaussian_rbf_row_base` and `gaussian_exp_batch_opt == gaussian_exp_batch_base`)
  - `//:linfa_bridge` & `//:liblinfa_rattle.so`: **BUILT** (141 KB)
- `dup_scan.py --min 2 --extra rattle_opt`: **0 `dsp_core` duplicates**.
- `objdump -d bazel-bin/liblinfa_rattle.so`:
  - `linfa_rattle_gaussian_rbf_row_opt`: `ud2 = 0`, `vfmadd = 45`, `ymm_lines = 157`
  - Whole `.so`: `vfmadd = 300`, `ymm_lines = 1047`
- **Rattle planted-bug check:** Mutating `0x4085_e000_0000_0000_i64` to `0x4086_e000_0000_0000_i64` in `opt/src/lib.rt` was rejected immediately by Rattle (`//opt:linfa_opt_test FAILED TO BUILD`, type mismatch `4649368480934526976 != 4649649955911237632`), then restored and re-verified green.
- **Direct Rust FFI parity:**
  - `liblinfa_rattle.so` `base` vs `opt`: **0 ULP** across all edge/tail lengths (`0..=29`), 8 `inv_neg_eps` values, and 100,003 random points.
  - Native Rust `dense_gaussian` (`12b62cf`) vs `liblinfa_rattle.so` `linfa_rattle_gaussian_rbf_row_opt` (`61x7, eps=7/3`): **0 ULP (`max_ulp = 0`)**.

## 5. Optimization Triage (Bucket A vs Bucket B)

- **Bucket A (backported to pure Rust in `algorithms/linfa-kernel/src/lib.rs`):**
  1. Hoisted `inv_neg_eps = -1.0 / eps` (with safe fallback to `-d / eps` when `-1.0 / eps` is non-finite or underflows to `0.0` for finite `eps`), shared between `dense_gaussian` and `gaussian_exponent` (`KernelMethod::distance`).
  2. Cody-Waite 2-part `-ln(2)` + degree-13 Estrin FMA `exp_f64`: scalar path (`exp_f64_scalar`, fast single-scale for `|x| <= 700.0` + split-scale cold fallback, runtime FMA dispatch on `x86_64`) and fused 8-wide/4-wide AVX2+FMA `f64x4` batch path (`exp_f64_rbf_row_avx2`) — 0-ULP scalar == SIMD parity.
  3. Upper-triangle-only evaluation + 32×32 L1-tiled symmetry mirror into lower triangle (halving both distance accumulation and `exp` evaluations for both `f64` and `f32`).
  4. Runtime-dispatched 4-wide AVX2 (`accum_sq_diff_f64_avx2`, non-FMA `vmulpd` + `vaddpd` for 0-ULP bit-identity with `gaussian_exponent`) for `f64` squared-distance accumulation on default x86-64 builds.
- **Bucket B (Rattle-only):**
  - Machine-checked `#![total]` / AnTT proof verdicts and proof-discharged bounds checks in `rattle_opt/`.

## 6. Two-Reference Accuracy & Compatibility Audit

### A. Pure `exp_f64` vs independent 80-digit Python `Decimal.exp()` (`14,558` grid points in `[-746.0, 709.7]`, step `0.1`)
- Candidate max error vs 80-digit `Decimal`: **0.926935 ULP** (glibc `libm` max: `0.502554 ULP`)
- Monotonicity violations: **0**
- vs glibc `libm`: `13,196` equal, `3` closer to exact, `1,359` farther (by at most `1 ULP`)
- Worst candidate point: `x = -60.6`, `cand = 4.80567499815042107e-27`, `libm = 4.80567499815042179e-27`, `exact = 4.805674998150421738e-27`

### B. Full `dense_gaussian` matrix vs previous upstream & 80-digit `Decimal.exp(-d / eps)`
- Against frozen upstream oracle (`27,547` entries across `61x1`, `61x7`, `61x33`, `128x3`):
  - `diffs = 3,256 / 27,547`, `worst_ulp = 4`, `worst_abs = 1.110e-16`
  - Worst entry: `n=61, d=1, eps=1/3, (4,31)`: `ref = 1.19089240427856902e-1`, `cand = 1.19089240427856957e-1` (`4 ULP`, `abs = 5.551e-17`)
- Against independent 80-digit `Decimal.exp(-d / eps)` (`18,605` entries across `61x{1,2,7,33}` with `eps=d/3` and `61x8` with `eps=0.5`):
  - `diffs = 2,720 / 18,605`: `624` closer to exact, `2,096` farther (attributable to `d * (-1.0 / eps)` vs `-d / eps` rounding on non-power-of-two `eps` + `<= 1 ULP` Estrin `exp_f64`)
  - Max ULP vs exact 80-digit `Decimal`: upstream `2.2421 ULP`, candidate `3.1446 ULP` (`max_abs` diff `1.110e-16`)
  - For power-of-two `eps = 0.5` (`d=8`, exact reciprocal `-2.0`): upstream `0.501 ULP`, candidate `0.855 ULP` (`diffs = 348/3721`, max `1 ULP`)
  - Worst entry vs exact: `d=2, eps=2/3, dist=1.40218693353019`: `up = 1.22055380308120187e-1` (`0.855 ULP`), `cand = 1.22055380308120243e-1` (`3.145 ULP`), `exact = 1.220553803081201990e-1`
- Bit-identity between `dense_gaussian` and `KernelMethod::distance`: **0 ULP** (exact `==` for all `f64` and `f32` inputs, including subnormals, `0.0`, `±inf`, `NaN`).

## 7. Pinned CPU-0 Multi-Arm Benchmark (30 interleaved rounds, warmup 3–5)

Machine: Linux x86-64, AMD Ryzen 9 7900X3D (pinned `taskset -c 0`), `rustc 1.100.1`, `--release` (`opt-level = 3`), default configuration (`default = []`).

### Row-level Gaussian RBF microbenchmark (`n = 2000` `f64` elements, `eps = 0.5`, 200 inner reps/round)

| Arm | Median (µs) | ns / elem | Speedup vs upstream |
|---|---:|---:|---:|
| `upstream_libm_div` (`(-v / eps).exp()`) | 6.892 | 3.45 | 1.00x |
| `rattle_base_ffi` (scalar proved) | 2.317 | 1.16 | 2.97x |
| `rattle_opt_ffi_avx2` (AVX2+FMA proved ceiling) | 1.605 | 0.80 | 4.29x |

### Full `Kernel::params().kind(Dense).method(Gaussian(eps)).transform(x.view())` (interleaved A/B)

| Type | `n` | `d` | `eps` | Upstream (µs) | Native Backport (µs) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `f64` | 500 | 2 | 0.667 | 1,078.9 | 257.7 | **4.19x** |
| `f64` | 500 | 16 | 5.333 | 1,819.5 | 561.3 | **3.24x** |
| `f64` | 500 | 64 | 21.333 | 3,124.3 | 1,166.4 | **2.68x** |
| `f64` | 500 | 120 | 40.000 | 4,994.0 | 2,013.4 | **2.48x** |
| `f64` | 1,000 | 3 | 0.500 | 3,840.4 | 938.7 | **4.09x** |
| `f64` | 1,000 | 8 | 0.500 | 4,627.5 | 1,265.8 | **3.66x** |
| `f64` | 2,000 | 2 | 0.667 | 14,849.1 | 3,517.5 | **4.22x** |
| `f64` | 2,000 | 8 | 0.500 | 18,803.3 | 5,131.7 | **3.66x** |
| `f64` | 2,000 | 16 | 5.333 | 23,340.4 | 6,759.0 | **3.45x** |
| `f64` | 2,000 | 64 | 21.333 | 53,417.1 | 17,903.5 | **2.98x** |
| `f32` | 500 | 2 | 0.667 | 559.7 | 338.7 | **1.65x** |
| `f32` | 500 | 16 | 5.333 | 832.0 | 501.1 | **1.66x** |
| `f32` | 500 | 64 | 21.333 | 1,741.6 | 1,084.5 | **1.61x** |
| `f32` | 2,000 | 2 | 0.667 | 8,877.5 | 5,589.4 | **1.59x** |
| `f32` | 2,000 | 16 | 5.333 | 13,488.0 | 8,237.4 | **1.64x** |

### Scalar `KernelMethod::Gaussian(0.5).distance(a, b)` (`40,000` pairs, `d = 8`, `f64`)
- Upstream: `308.8 µs` -> Native backport: `291.4 µs` (**1.06x**; zero regression).

## 8. Native Planted-Bug Checks (9 / 9 Caught)

All 9 mutations applied to `algorithms/linfa-kernel/src/lib.rs` caused `cargo test --release -p linfa-kernel --lib` to fail (`rc = 101`) and passed (`19/19`) after restore:
1. Estrin `EXP64_C0` `+16 ULP` -> caught by `exp_f64_accuracy_monotonicity_and_edges`
2. Cody-Waite `EXP64_NEG_LN2_LO` sign flip -> caught by `exp_f64_accuracy_monotonicity_and_edges`, `dense_gaussian_edge_cases_match_distance`
3. AVX2 fast-path limit `700.0 -> 800.0` -> caught by `exp_f64_accuracy_monotonicity_and_edges`
4. `EXP64_HI` corrupted (`709.78 -> 700.0`) -> caught by `exp_f64_accuracy_monotonicity_and_edges`
5. `EXP64_LO` corrupted (`-746.0 -> -700.0`) -> caught by `exp_f64_accuracy_monotonicity_and_edges`
6. Scalar `x.is_nan()` guard removed -> caught by `exp_f64_accuracy_monotonicity_and_edges`
7. `inv_neg_eps_if_usable` subnormal guard removed -> caught by `dense_gaussian_edge_cases_match_distance`
8. Upper-to-lower symmetry tile mirror skipped -> caught by `dense_gaussian_edge_cases_match_distance`, `dense_gaussian_matches_distance`
9. AVX2 distance accumulator corrupted (`diff^2 -> 2*diff^2`) -> caught by `dense_gaussian_matches_distance`, `dense_gaussian_edge_cases_match_distance`

## 9. Multi-Target Verification & Complete Cost Audit

- **Verification status by target:**
  - Linux x86-64 default (`--release`): **run** (`19/19` `linfa-kernel`, `3/3` `linfa-hierarchical`, `14/14` `linfa-reduction`, `14/14` `linfa-svm`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`)
  - Linux x86-64 `--features serde`: **run** (`19/19` `linfa-kernel`)
  - Linux AArch64 (`aarch64-unknown-linux-musl` + `rust-lld` + `qemu-aarch64-static`): **run** (`19/19` `linfa-kernel`, correctness only, no ARM speed claim)
  - WebAssembly (`wasm32-unknown-unknown --features linfa/wasm-bindgen`): **compiled only** (`cargo check` exit 0)
  - Windows / macOS ARM64: **not tested** locally
- **Complete cost (`min-base` vs `min-cand` minimal linked `--release` binary):**
  - Linked `size`: `text` `432,589 B -> 444,619 B` (`+12,030 B`), `data` `17,624 B -> 17,672 B` (`+48 B`), `bss` `2,314 B -> 2,564 B` (`+250 B`), total `452,527 B -> 464,855 B` (`+12,328 B`)
  - `nm -u` external symbols: **0 added** (`U exp` removed from the `f64` dense Gaussian binary)
  - Stack usage: zero large stack buffers (< 512 B in registers/locals); zero additional heap allocations
  - Maintenance: 1 file modified (`algorithms/linfa-kernel/src/lib.rs`, `+618 / -16` lines total: `+392 / -16` production including doc/derivation comments, `+226` tests), zero new Cargo dependencies, zero new feature flags.
