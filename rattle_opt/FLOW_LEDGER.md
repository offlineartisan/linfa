# Flow Ledger: `rust-ml/linfa` (`linfa-kernel` Dense Gaussian RBF Kernel)

## 1. Session & Upstream Rules Record

- **Repo:** `rust-ml/linfa` (`/home/offlineartisan/code/rattle-scratchpad/linfa`)
- **Base commit:** `cb72789159eb1954ca8e715e80ef1e4de46f41d3` (`upstream/master`)
- **License (root & target files):** `MIT OR Apache-2.0` (permissive; no copyleft constraints; `rattle-opt` may be kept local or published per user preference)
- **AI policy:** None stated in `CONTRIBUTE.md` or `README.md`.
- **Issue-first rule:** None stated.
- **PR base branch / template:** `master`; no `.github/PULL_REQUEST_TEMPLATE.md` present.
- **Required gates:** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --release -p linfa-kernel` (and workspace consumers `linfa-svm`, `linfa-reduction`, `linfa-hierarchical`).
- **Overlapping PRs:** `cb72789` (`#451`) recently merged symmetry optimization for Linear/Polynomial in `dense_from_fn`, leaving `dense_gaussian` untouched. No open PRs touch `algorithms/linfa-kernel/src/lib.rs`.
- **Host hardware & toolchain:**
  - OS: Linux x86-64
  - CPU: AMD Ryzen 9 7900X3D 12-Core Processor (AVX2, FMA, AVX-512)
  - Rust: `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1`
  - Bazel: `8.4.2`, disk cache `${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}`

## 2. Jev Proof Match & Reuse Plan

- Scout Jev dossier (`scouts/linfa.json`): `jev_family = math_f64_transcendental` (1.00), `jev_coverage = 1.78`, `jev_headroom = 2.85`.
- Local `jev_proof_match.py` invocation failed to parse `load_f64x4` in `dsp_core/src/lib.rt` (non-blocking per `rattlecage/SKILL.md`); inspected `@rattle_dsp_proofs//math_f64` and `@rattle_dsp_proofs//dsp_core` directly.
- Reused shared proofs (zero duplicates):
  - `@rattle_dsp_proofs//math_f64`: `exp_f64_scalar`, `exp_f64_batch_scalar`, `exp_core_single_f64x4`, `exp_f64_batch_floor`, specs `exp64_spec`, `FloorExp64Fast`
  - `@rattle_dsp_proofs//dsp_core`: `add64`, `sub64`, `mul64`, `div64`, `neg64`, `load_f64x4`, `store_f64x4`, `cw_reduce_fma64`, `cw_reduce_fma_f64x4`, specs `lane_f64`, `clane_f64`, `zero64`

## 3. Oracle & Baseline Measurements (Populated in Steps 1–4)

_Pending harness execution._

## 4. Rattle Proof Verdicts (`rattle_opt/base`, `rattle_opt/opt`, `linfa_bridge`)

_Pending Bazel proof run._

## 5. Optimization Triage (Bucket A vs Bucket B)

_Pending backport stage._

## 6. Multi-Target Verification, Planted-Bug Checks & Cost Audit

_Pending verification stage._
