# Target Sheet: `rust-ml/linfa` (`linfa-kernel`)

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/rust-ml/linfa`
- **Fork URL:** `https://github.com/offlineartisan/linfa`
- **Base commit:** `cb72789159eb1954ca8e715e80ef1e4de46f41d3` (`upstream/master`)
- **PR base branch:** `master`
- **Topic branch:** `perf/linfa-kernel-gaussian-exp` (zero `rattle_opt/` files)
- **Rattle proof branch:** `rattle-opt` (local scratchpad only, never merged into PR branch)
- **Root license:** `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE2`, `Cargo.toml`)
- **Per-file license (`algorithms/linfa-kernel/src/lib.rs`, `algorithms/linfa-kernel/Cargo.toml`):** `MIT OR Apache-2.0` (permissive; no copyleft files or optional GPL features; `copyleft_flag: false`)
- **AI policy:** None stated in `CONTRIBUTE.md` or `README.md`.
- **Issue-first requirement:** None stated in `CONTRIBUTE.md` or `README.md`.
- **MSRV & edition:** Rust `1.88` (`Cargo.toml`: `rust-version = "1.88"`, `edition = "2018"` for `linfa-kernel`).
- **Formatter & lints (`.github/workflows/codequality.yml`):**
  - `cargo fmt --all -- --check` (stable `rustfmt`)
  - `cargo clippy --workspace --all-targets -- -D warnings`
- **Test matrix (`.github/workflows/testing.yml`, `.github/workflows/checking.yml`):**
  - `cargo check --workspace --all-targets` (no features and with `serde` features)
  - `cargo test --release --workspace` on Linux & Windows (Rust 1.88 & stable)
  - `cargo test --release --workspace --features intel-mkl-static,...` (BLAS does not affect `linfa-kernel`)
  - WASM browser check (`wasm32-unknown-unknown`) for `linfa`, `linfa-linear`, `linfa-logistic`, `linfa-ftrl`
- **Coding conventions (from `algorithms/linfa-kernel/src/lib.rs` and `CONTRIBUTE.md`):**
  - Generic over `F: linfa::Float` (`f32` and `f64`, which both implement `NdFloat: 'static`).
  - `#[inline]` on hot scalar helpers; doc comments on helpers explaining invariants and bit-identity with `KernelMethod::distance`.
  - No new crate dependencies; keep `linfa-kernel` self-contained and compatible with Rust 1.88+ edition 2018.
  - Benchmarked with Criterion (`benches/gaussian.rs` and `benches/kernel.rs`) using seeded `Xoshiro256Plus::seed_from_u64(42)`.
- **Work in flight:**
  - Recently merged `cb72789` (`#451`): `perf(kernel): avoid per-element allocation and exploit kernel symmetry` — optimized `Linear` and `Polynomial` dense construction by mirroring upper triangle and replacing `a.mul(&b).sum()` with `a.dot(&b)`, and left `dense_gaussian` on its dedicated path.
  - No open PRs touch `algorithms/linfa-kernel/src/lib.rs`.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Linux x86-64 default (`--release`) | `dense_gaussian` + `KernelMethod::distance` (AVX2+FMA runtime dispatch for `f64` batch; scalar FMA fallback) | `rustc 1.100.1` (`opt-level=3`), AMD Ryzen 9 7900X3D | Off (Rust does not auto-contract `a*b+c`; explicit `mul_add` / `_mm256_fmadd_pd` is IEEE-754 FMA) | Standard OS thread stack (8 MiB); zero stack buffers > 1 KiB | **Native** (tests, benchmarks, FFI parity) |
| Linux x86-64 `serde` feature | Same | `rustc 1.100.1` (`--features linfa-kernel/serde`) | Off | Standard | **Native** (`cargo test --features serde`) |
| Linux AArch64 (`aarch64-unknown-linux-musl`) | Scalar `exp_f64_scalar` using hardware `fmadd` via `f64::mul_add` + upper-triangle mirroring | `rustc 1.100.1` + `zig cc` linker | Off (explicit `mul_add` = IEEE-754 `fmadd`, bit-identical to x86-64 AVX2+FMA!) | Standard | **Emulated** (`qemu-aarch64-static`, correctness only) |
| WebAssembly (`wasm32-unknown-unknown`) | Scalar `exp_f64_scalar` using IEEE-754 `f64::mul_add` + upper-triangle mirroring | `rustc 1.100.1 --target wasm32-unknown-unknown` | Off | 1 MiB default WASM stack | **Compiled only** (`cargo check --target wasm32-unknown-unknown`) |
| Windows x86-64 / macOS ARM64 | x86-64 AVX2+FMA dispatch / ARM64 scalar `fmadd` | Upstream CI (`windows-latest`) / Apple Silicon | Off | Standard | **Not tested** locally |

## 3. Configuration Options

| Option | Default | Effect on output | Effect on speed or memory | Upstream tests that build it |
|---|---|---|---|---|
| `default` (no features) | Enabled | Standard dense/sparse `f32`/`f64` kernels | Release `opt-level = 3` | `cargo test --release -p linfa-kernel` |
| `serde` | Disabled | Adds `Serialize`/`Deserialize` derives only | No runtime hot-path change | `cargo check --features linfa-kernel/serde` |
| `KernelType::Dense` vs `Sparse(k)` | `Dense` | Dense calls `dense_gaussian`; Sparse calls `KernelMethod::distance` | Dense is `O(N^2)` in time/memory; Sparse is `O(N*k)` | `dense_gaussian_matches_distance`, `sparse_from_fn_test`, etc. |
| `f64` vs `f32` (`F: Float`) | Both generic | `f64` uses proved Cody-Waite + Estrin13 `exp_f64` (scalar == AVX2 `f64x4` 0 ULP); `f32` uses hoisted `inv_neg_eps` + `f32::exp` | Both benefit from upper-triangle symmetry mirroring + hoisted `inv_neg_eps`; `f64` additionally gets 4-wide AVX2+FMA `exp` | `dense_gaussian_matches_distance` tests both `f32` and `f64`; `benches/gaussian.rs` benches both |

## 4. Shipped-Build Impact Truth Table

| Target / Consumer | Executes `dense_gaussian`? | Executes `KernelMethod::distance` (Gaussian)? | Notes |
|---|---|---|---|
| `linfa-kernel` (`Kernel::new` / `Transformer::transform` with `Dense` + `Gaussian`) | **Yes** | No (uses `dense_gaussian`) | Primary hot path; directly benchmarked by `benches/gaussian.rs` and `benches/kernel.rs` |
| `linfa-kernel` (`Sparse(k)` + `Gaussian`) | No | **Yes** | Calls `KernelMethod::distance` per k-NN edge; shares exact same `inv_neg_eps` + `exp_f64_scalar` |
| `linfa-svm` (RBF SVM training/prediction) | **Yes** (training dense Gram matrix) | **Yes** (prediction / sparse) | Depends on `linfa-kernel` |
| `linfa-reduction` (`DiffusionMap`) | **Yes** (dense kernel) | **Yes** (sparse kernel) | Depends on `linfa-kernel` |
| `linfa-hierarchical` | **Yes** (when using Gaussian kernel) | **Yes** | Depends on `linfa-kernel` |
| `Linear` / `Polynomial` kernels | No (bypasses `dense_gaussian`) | No (other match arms) | Untouched; zero change |

## 5. Numerical & Cross-Backend API Contract

- **Precision regime:** **Regime C** (≤ 1 ULP monotonic `exp_f64` against exact real `exp(x)` / independent 80-digit `decimal` reference; `0` monotonicity violations; exact special values `exp(0) = 1`, `exp(-inf) = 0`, `exp(+inf) = +inf`, `exp(NaN) = NaN`), **combined with Regime B (0 ULP bit-identity)** between:
  1. `dense_gaussian` and `KernelMethod::distance` (required by existing upstream test `dense_gaussian_matches_distance` asserting exact `k[(i, j)] == expected` for both `f32` and `f64`), and
  2. `exp_f64_scalar` (portable IEEE-754 FMA) and `exp_f64_batch_avx2` (4-wide AVX2+FMA) and `@rattle_dsp_proofs//math_f64` (`exp_f64_scalar`, `exp_f64_batch_floor`).
- **Two references (`BACKPORT.md` §3):**
  1. **Previous implementation (compatibility):** Unmodified upstream `(-distance / eps).exp()` (glibc `libm` `exp` on x86-64 Linux). Differences come from: (a) `distance * (-1.0 / eps)` vs `-distance / eps` (≤ 0.5 ULP in exponent when `eps` is not a power of 2), and (b) degree-13 Estrin `exp_f64` vs `libm::exp` (≤ 1 ULP). Both are measured output-by-output and reported with worst cases.
  2. **Independent reference (accuracy):** Python `decimal` with 80 digits of precision computing exact `exp(-d / eps)` and exact `exp(x)` directly from raw IEEE-754 `f64` values (independent of both glibc `libm` and our implementation).
- **Extreme `eps` edge cases:** When `inv_neg_eps = -1.0 / eps` is finite and `(inv_neg_eps != 0.0 || eps.is_infinite())`, both `gaussian_exponent` and `dense_gaussian` compute `distance * inv_neg_eps`. Otherwise (e.g., `eps == 0.0`, subnormal `eps`, huge `eps` whose reciprocal underflows to `0.0`, or `eps.is_nan()`), both fall back to `-distance / eps`. Thus bit-identity holds for ALL IEEE-754 inputs, including subnormals, `0.0`, `±inf`, and `NaN`.
- **Symmetry:** `(x_j - x_i) * (x_j - x_i)` is bit-identical to `(x_i - x_j) * (x_i - x_j)` for all non-NaN IEEE-754 floats, so computing the upper triangle `j >= i` and mirroring into `j < i` is bit-identical to evaluating both triangles.

## 6. Stack Frame Budget

- Baseline `dense_gaussian` allocates `features` and `similarity` on the heap (`Array2`), using minimal stack (< 1 KiB).
- Candidate adds zero heap allocations and zero large stack arrays (all SIMD vectors and constants live in registers / `.rodata`, < 512 B stack frame).

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle-opt` branch only):** Formally proved (`#![total]`, `proved = True`, 0 axioms) Rattle kernels `linfa_base` (scalar) and `linfa_opt` (4-lane `f64x4` AVX2+FMA) reusing `@rattle_dsp_proofs//math_f64` and `@rattle_dsp_proofs//dsp_core`, compiled to `liblinfa_rattle.so` and verified via direct Rust FFI parity and benchmark harness.
- **Upstream PR branch (`perf/linfa-kernel-gaussian-exp`):** Pure, idiomatic, zero-Rattle Rust implementation in `algorithms/linfa-kernel/src/lib.rs`. Rattle proofs cover only the x86-64 Linux Rattle kernels in `rattle_opt/`, never the native Rust backport.
