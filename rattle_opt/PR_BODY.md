> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

Dense Gaussian RBF kernel construction in `linfa-kernel` (used by `linfa-svm`, `linfa-reduction`, and `linfa-hierarchical`) is **2.48x to 4.22x faster** for `f64` and **1.59x to 1.66x faster** for `f32` in default `--release` builds. `dense_gaussian` stays bit-identical to `KernelMethod::distance`.

## What users get

Measured on Linux x86-64 (AMD Ryzen 9 7900X3D, pinned `taskset -c 0`, `rustc 1.100.1`, `--release` with `opt-level = 3`, default features `[]`, 30 interleaved rounds after warm-up). Baseline is `upstream/master` (`cb72789`), using the dataset shapes from `benches/gaussian.rs` and `benches/kernel.rs`:

| Type | Workload (`n` samples, `d` features, `eps`) | Upstream (µs) | This PR (µs) | Speedup |
|---|---|---:|---:|---:|
| `f64` | Dense Gaussian `n=500, d=2, eps=2/3` | 1,078.9 | 257.7 | 4.19x |
| `f64` | Dense Gaussian `n=500, d=16, eps=16/3` | 1,819.5 | 561.3 | 3.24x |
| `f64` | Dense Gaussian `n=500, d=64, eps=64/3` | 3,124.3 | 1,166.4 | 2.68x |
| `f64` | Dense Gaussian `n=500, d=120, eps=40` | 4,994.0 | 2,013.4 | 2.48x |
| `f64` | Dense Gaussian `n=1000, d=3, eps=0.5` | 3,840.4 | 938.7 | 4.09x |
| `f64` | Dense Gaussian `n=1000, d=8, eps=0.5` | 4,627.5 | 1,265.8 | 3.66x |
| `f64` | Dense Gaussian `n=2000, d=2, eps=2/3` | 14,849.1 | 3,517.5 | 4.22x |
| `f64` | Dense Gaussian `n=2000, d=8, eps=0.5` | 18,803.3 | 5,131.7 | 3.66x |
| `f64` | Dense Gaussian `n=2000, d=16, eps=16/3` | 23,340.4 | 6,759.0 | 3.45x |
| `f64` | Dense Gaussian `n=2000, d=64, eps=64/3` | 53,417.1 | 17,903.5 | 2.98x |
| `f32` | Dense Gaussian `n=500, d=2, eps=2/3` | 559.7 | 338.7 | 1.65x |
| `f32` | Dense Gaussian `n=500, d=16, eps=16/3` | 832.0 | 501.1 | 1.66x |
| `f32` | Dense Gaussian `n=2000, d=2, eps=2/3` | 8,877.5 | 5,589.4 | 1.59x |
| `f32` | Dense Gaussian `n=2000, d=16, eps=16/3` | 13,488.0 | 8,237.4 | 1.64x |
| `f64` | Scalar `KernelMethod::distance` (40k pairs, `d=8`, `eps=0.5`) | 308.8 | 291.4 | 1.06x |

Callers using `KernelMethod::Linear` or `KernelMethod::Polynomial` see no change. Those arms do not enter `dense_gaussian` or the Gaussian branch of `KernelMethod::distance`.

Cost on a minimal linked `--release` binary calling `Kernel::params().kind(Dense).method(Gaussian(0.5)).transform(...)`:
- Linked code size (`size`): `.text` grows from `432,589 B` to `444,619 B` (`+12,030 B`). Total grows from `452,527 B` to `464,855 B` (`+12,328 B`).
- External runtime symbols (`nm -u`): 0 added (`U exp` drops out of the `f64` dense Gaussian binary).
- Stack and heap: no new heap allocations and no large stack buffers.
- Added code: 1 file (`algorithms/linfa-kernel/src/lib.rs`, `+618 / -16` lines, including `+226` test lines) and 0 new dependencies.

## What changed

- `algorithms/linfa-kernel/src/lib.rs`:
  - `dense_gaussian` (called by `dense_from_fn` -> `Kernel::new` -> `Transformer::transform`):
    - Evaluates only the upper triangle (`j >= i`) and mirrors it into the lower triangle in 32x32 tiles. This matches the symmetry optimization already used for `Linear` and `Polynomial` in `dense_from_fn`.
    - Hoists `inv_neg_eps = -1.0 / eps` outside the loops (`inv_neg_eps_if_usable`). It falls back to `-distance / eps` when `-1.0 / eps` would overflow or underflow (zero, subnormal, NaN, or huge finite `eps`).
    - Adds a self-contained Cody-Waite and degree-13 Estrin FMA `exp_f64`. It provides a scalar path and a runtime-dispatched `x86_64` AVX2+FMA `f64x4` batch path, with a single-scale fast path on `|x| <= 700.0` and a split-scale fallback outside that range.
    - Adds runtime-dispatched `x86_64` AVX2 squared-distance accumulation (`accum_sq_diff_f64_avx2`). It uses separate `mul` and `add` (no FMA) to match `gaussian_exponent` bit-for-bit.
  - `gaussian_exponent` and `KernelMethod::distance` (called directly and by `sparse_from_fn`):
    - Share `inv_neg_eps_if_usable` and `exp_f64_scalar` for `f64`. `dense_gaussian` and `KernelMethod::distance` stay bit-identical (`dense_gaussian_matches_distance` passes for `f32` and `f64`).
  - Unit tests (`mod tests`):
    - Added `exp_f64_accuracy_monotonicity_and_edges` and `dense_gaussian_edge_cases_match_distance`. They cover special values, monotonicity, `<= 1 ULP` vs `f64::exp`, scalar-vs-AVX2 parity, subnormal and huge `eps`, empty inputs, and SIMD/tile boundaries.

## Testing

> **Parity scope:** "bit-exact", "0 ULP", "0 LSB" and similar wording here means our tests found no differences on Linux x86-64 (AMD Ryzen 9 7900X3D, `rustc 1.100.1`, `--release`) and Linux AArch64 under QEMU (`aarch64-unknown-linux-musl`). We have not tested other architectures.

Accuracy and compatibility against two references:
- **Pure `exp_f64` vs independent 80-digit Python `Decimal.exp()`** (`14,558` points in `[-746.0, 709.7]`, step `0.1`): max error is `0.927 ULP` (glibc `libm` is `0.503 ULP`) with `0` monotonicity violations. Against glibc `libm`, `13,196` outputs match, `3` are closer to exact, and `1,359` are farther by `1 ULP`. Worst point is `x = -60.6` (`4.80567499815042107e-27` vs exact `4.805674998150421738e-27`).
- **Full `dense_gaussian` vs previous upstream and 80-digit `Decimal.exp(-d / eps)`** (`18,605` entries across `n=61, d in {1, 2, 7, 33}, eps=d/3` and `n=61, d=8, eps=0.5`): `2,720` entries differ from previous upstream by up to `4 ULP` (`max_abs = 1.11e-16`), with `624` closer to the 80-digit reference and `2,096` farther. Max error vs exact is `3.145 ULP` (`2.242 ULP` upstream). Worst entry is at `d=2, eps=2/3, dist=1.40218693353019` (upstream `1.22055380308120187e-1`, this PR `1.22055380308120243e-1`, exact `1.220553803081201990e-1`). On power-of-two `eps = 0.5`, max error vs exact is `0.855 ULP` (`0.501 ULP` upstream).
- **`dense_gaussian` vs `KernelMethod::distance`:** 0 differences across all tested `f64` and `f32` inputs, including `n in {0..65}`, `d=0`, and extreme `eps` (`0.0`, subnormal, `f64::MAX`, `±inf`, `NaN`).

Targets and suites:
- Linux x86-64 default (`--release`), **run**:
  - `cargo test --release -p linfa-kernel` (19/19 passed)
  - `cargo test --release -p linfa-kernel --features serde` (19/19 passed)
  - `cargo test --release -p linfa-hierarchical -p linfa-reduction -p linfa-svm --lib` (31/31 passed)
  - `cargo fmt --all -- --check` and `cargo clippy -p linfa-kernel --all-targets -- -D warnings` (clean)
- Linux AArch64 (`aarch64-unknown-linux-musl` under `qemu-aarch64-static`, correctness only), **run**:
  - `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=qemu-aarch64-static cargo test --release -p linfa-kernel --lib --target aarch64-unknown-linux-musl` (19/19 passed)
- WebAssembly (`wasm32-unknown-unknown`), **compiled only**:
  - `cargo check -p linfa-kernel --lib --target wasm32-unknown-unknown --features linfa/wasm-bindgen`
- Windows and macOS ARM64: **not tested** locally.

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

We checked the scalar and 4-lane AVX2+FMA `f64x4` Gaussian RBF row kernels (`gaussian_rbf_row_base`, `gaussian_rbf_row_opt`, and `gaussian_exp_batch_opt`, reusing `@rattle_dsp_proofs//math_f64` and `@rattle_dsp_proofs//dsp_core`) in a separate local Rattle workspace (`rattle-opt` branch, kept local and not published). The theorem proves totality and lane-for-lane bit-identity (`0 ULP`) between the scalar and 4-lane `f64x4` kernels with **0 axioms**. Run:

```sh
bazel test --nocache_test_results @rattle_dsp_proofs//dsp_core:dsp_core_test @rattle_dsp_proofs//math_f64:math_f64_test //base/... //opt/...
```
