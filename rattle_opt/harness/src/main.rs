use linfa::traits::Transformer;
use linfa::Float;
use linfa_kernel::{Kernel, KernelMethod, KernelType};
use ndarray::Array2;
use ndarray_rand::{rand::SeedableRng, rand_distr::Uniform, RandomExt};
use rand_xoshiro::Xoshiro256Plus;
use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

extern "C" {
    fn linfa_rattle_gaussian_rbf_row_base(
        dist_ptr: *const f64,
        dist_len: usize,
        inv_neg_eps: f64,
        out_ptr: *mut f64,
        out_len: usize,
    );
    fn linfa_rattle_gaussian_rbf_row_opt(
        dist_ptr: *const f64,
        dist_len: usize,
        inv_neg_eps: f64,
        out_ptr: *mut f64,
        out_len: usize,
    );
    fn linfa_rattle_gaussian_exp_batch_base(
        x_ptr: *const f64,
        x_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );
    fn linfa_rattle_gaussian_exp_batch_opt(
        x_ptr: *const f64,
        x_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    if a.is_sign_positive() != b.is_sign_positive() || a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    a.to_bits().abs_diff(b.to_bits())
}

fn fnv1a_f64_slice(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn gen_dataset<F: Float>(n: usize, d: usize, seed: u64, lo: f64, hi: f64) -> Array2<F> {
    let mut rng = Xoshiro256Plus::seed_from_u64(seed);
    Array2::random_using((n, d), Uniform::new(lo, hi), &mut rng).mapv(F::cast)
}

fn run_ffi_parity() {
    println!("=== FFI Parity: liblinfa_rattle.so (base vs opt) & vs std::f64::exp ===");
    let edges: Vec<f64> = vec![
        0.0, -0.0, 1e-300, 1e-16, 1e-8, 0.01, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 50.0, 200.0, 699.9,
        700.0, 700.1, 709.78, 709.782712893384, 710.0, 745.0, 745.13, 746.0, 1000.0, 1e10,
        f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
    ];
    let inv_neg_eps_cases = [-1.0_f64, -2.0, -0.5, -3.0 / 7.0, -1e5, -1e-5, 1.0, -0.0];

    for &inv_s in &inv_neg_eps_cases {
        for len in [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 25, edges.len()] {
            let inp = &edges[..len];
            let mut ob = vec![0.0_f64; len];
            let mut oo = vec![0.0_f64; len];
            unsafe {
                linfa_rattle_gaussian_rbf_row_base(inp.as_ptr(), len, inv_s, ob.as_mut_ptr(), len);
                linfa_rattle_gaussian_rbf_row_opt(inp.as_ptr(), len, inv_s, oo.as_mut_ptr(), len);
            }
            for i in 0..len {
                if ob[i].is_nan() {
                    assert!(oo[i].is_nan(), "NaN mismatch at len={len} i={i} inv_s={inv_s}");
                } else {
                    assert_eq!(
                        ob[i].to_bits(),
                        oo[i].to_bits(),
                        "0-ULP FFI mismatch at len={len} i={i} inv_s={inv_s}: base={} opt={}",
                        ob[i],
                        oo[i]
                    );
                }
            }
        }
    }

    // Dense random sweep across [-746, 0] (100_000 points) comparing base vs opt (0 ULP) and vs libm f64::exp (<= 1 ULP)
    let mut rng = Xoshiro256Plus::seed_from_u64(0x1234_5678);
    let n = 100_003usize;
    let dist: Vec<f64> = (0..n)
        .map(|k| {
            let u = Array2::random_using((1, 1), Uniform::new(0.0, 1.0), &mut rng)[(0, 0)];
            if k % 5 == 0 {
                u * 750.0
            } else {
                u * 25.0
            }
        })
        .collect();
    let inv_s = -1.0_f64 / 0.5_f64; // exact -2.0
    let mut ob = vec![0.0_f64; n];
    let mut oo = vec![0.0_f64; n];
    let mut eb = vec![0.0_f64; n];
    let mut eo = vec![0.0_f64; n];
    let scaled: Vec<f64> = dist.iter().map(|&d| d * inv_s).collect();
    unsafe {
        linfa_rattle_gaussian_rbf_row_base(dist.as_ptr(), n, inv_s, ob.as_mut_ptr(), n);
        linfa_rattle_gaussian_rbf_row_opt(dist.as_ptr(), n, inv_s, oo.as_mut_ptr(), n);
        linfa_rattle_gaussian_exp_batch_base(scaled.as_ptr(), n, eb.as_mut_ptr(), n);
        linfa_rattle_gaussian_exp_batch_opt(scaled.as_ptr(), n, eo.as_mut_ptr(), n);
    }

    let mut max_ulp_vs_libm = 0u64;
    let mut diffs_vs_libm = 0usize;
    for i in 0..n {
        assert_eq!(ob[i].to_bits(), oo[i].to_bits(), "rbf base!=opt at {i}");
        assert_eq!(eb[i].to_bits(), eo[i].to_bits(), "exp base!=opt at {i}");
        assert_eq!(ob[i].to_bits(), eo[i].to_bits(), "rbf!=exp at {i}");
        let libm_v = scaled[i].exp();
        let u = ulp_diff_f64(oo[i], libm_v);
        if u > 0 {
            diffs_vs_libm += 1;
        }
        if u > max_ulp_vs_libm {
            max_ulp_vs_libm = u;
        }
    }
    println!(
        "PASS: FFI base == opt 0-ULP on all edge/tail lengths and {} random points; vs libm exp: max_ulp={}, diffs={}/{}",
        n, max_ulp_vs_libm, diffs_vs_libm, n
    );
    assert!(max_ulp_vs_libm <= 1, "expected <= 1 ULP vs libm, got {max_ulp_vs_libm}");

    // Verify full dense Gaussian matrix built via Rattle FFI matches upstream KernelMethod::distance
    let x = gen_dataset::<f64>(61, 7, 42, 0.0, 1.0);
    let eps = 7.0 / 3.0;
    let inv_neg_eps = -1.0 / eps;
    let params = Kernel::params()
        .kind(KernelType::Dense)
        .method(KernelMethod::Gaussian(eps));
    let k = params.transform(x.view());
    let features = x.t().as_standard_layout().into_owned();
    let mut dist_row = vec![0.0_f64; 61];
    let mut out_row = vec![0.0_f64; 61];
    let mut max_ulp_vs_kernel = 0u64;
    for i in 0..61 {
        dist_row.fill(0.0);
        for (feat, &xi) in features.rows().into_iter().zip(x.row(i)) {
            let f = feat.as_slice().unwrap();
            for (s, &xj) in dist_row.iter_mut().zip(f) {
                let df = xj - xi;
                *s += df * df;
            }
        }
        unsafe {
            linfa_rattle_gaussian_rbf_row_opt(dist_row.as_ptr(), 61, inv_neg_eps, out_row.as_mut_ptr(), 61);
        }
        let col_i = k.column(i);
        for j in 0..61 {
            let u = ulp_diff_f64(out_row[j], col_i[j]);
            if u > max_ulp_vs_kernel {
                max_ulp_vs_kernel = u;
            }
        }
    }
    println!("FFI dense_gaussian (61x7, eps=7/3) vs linfa Kernel: max_ulp={}", max_ulp_vs_kernel);
}

fn oracle_dump(path: &str) {
    let f = File::create(path).expect("create oracle file");
    let mut w = BufWriter::new(f);
    for &(n, d, eps) in &[(61usize, 1usize, 1.0 / 3.0), (61, 7, 7.0 / 3.0), (61, 33, 11.0), (128, 3, 0.5)] {
        let x = gen_dataset::<f64>(n, d, 42 + d as u64, 0.0, 1.0);
        let params = Kernel::params()
            .kind(KernelType::Dense)
            .method(KernelMethod::Gaussian(eps));
        let k = params.transform(x.view());
        let mut vals = Vec::with_capacity(n * n);
        for i in 0..n {
            vals.extend_from_slice(&k.column(i));
        }
        let h = fnv1a_f64_slice(&vals);
        println!("ORACLE n={} d={} eps={:.6} count={} fnv1a={:#018x}", n, d, eps, vals.len(), h);
        for v in vals {
            w.write_all(&v.to_bits().to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

fn oracle_compare(path: &str) {
    let f = File::open(path).expect("open oracle file");
    let mut r = BufReader::new(f);
    let mut buf = [0u8; 8];
    let mut total = 0usize;
    let mut total_diffs = 0usize;
    let mut worst_ulp = 0u64;
    let mut worst_abs = 0.0_f64;
    let mut worst_desc = String::new();
    for &(n, d, eps) in &[(61usize, 1usize, 1.0 / 3.0), (61, 7, 7.0 / 3.0), (61, 33, 11.0), (128, 3, 0.5)] {
        let x = gen_dataset::<f64>(n, d, 42 + d as u64, 0.0, 1.0);
        let params = Kernel::params()
            .kind(KernelType::Dense)
            .method(KernelMethod::Gaussian(eps));
        let k = params.transform(x.view());
        let mut case_diffs = 0usize;
        let mut case_max_ulp = 0u64;
        let mut case_max_abs = 0.0_f64;
        for i in 0..n {
            let col = k.column(i);
            for j in 0..n {
                r.read_exact(&mut buf).unwrap();
                let ref_v = f64::from_bits(u64::from_le_bytes(buf));
                let cand_v = col[j];
                let u = ulp_diff_f64(cand_v, ref_v);
                let ad = (cand_v - ref_v).abs();
                total += 1;
                if u > 0 {
                    total_diffs += 1;
                    case_diffs += 1;
                }
                if u > case_max_ulp {
                    case_max_ulp = u;
                }
                if ad > case_max_abs {
                    case_max_abs = ad;
                }
                if u > worst_ulp {
                    worst_ulp = u;
                    worst_desc = format!("n={n} d={d} eps={eps} ({i},{j}) ref={ref_v:.17e} cand={cand_v:.17e} ulp={u} abs={ad:.3e}");
                }
                if ad > worst_abs {
                    worst_abs = ad;
                }
            }
        }
        println!(
            "COMPARE n={} d={} eps={:.6}: diffs={}/{} max_ulp={} max_abs={:.3e}",
            n, d, eps, case_diffs, n * n, case_max_ulp, case_max_abs
        );
    }
    println!(
        "TOTAL COMPARE: diffs={}/{} worst_ulp={} worst_abs={:.3e} | worst: {}",
        total_diffs, total, worst_ulp, worst_abs, worst_desc
    );
}

fn median_us(mut times_ns: Vec<u128>) -> f64 {
    times_ns.sort_unstable();
    let m = times_ns.len();
    let ns = if m % 2 == 1 {
        times_ns[m / 2] as f64
    } else {
        (times_ns[m / 2 - 1] + times_ns[m / 2]) as f64 / 2.0
    };
    ns / 1_000.0
}

fn run_bench(rounds: usize) {
    println!("=== Pinned Benchmark (rounds={}, warmup=5) ===", rounds);

    // 1. Row-level microbenchmark: libm scalar vs rattle-base FFI vs rattle-opt FFI (n=2000 elements)
    let row_n = 2000usize;
    let mut rng = Xoshiro256Plus::seed_from_u64(42);
    let dist: Vec<f64> = (0..row_n)
        .map(|_| Array2::random_using((1, 1), Uniform::new(0.0, 5.0), &mut rng)[(0, 0)])
        .collect();
    let eps = 0.5_f64;
    let inv_s = -1.0 / eps;
    let mut out = vec![0.0_f64; row_n];

    let mut bench_row = |name: &str, f: &mut dyn FnMut(&[f64], &mut [f64])| {
        for _ in 0..50 {
            f(&dist, &mut out);
            std::hint::black_box(&out);
        }
        let mut ts = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            for _ in 0..200 {
                f(&dist, &mut out);
                std::hint::black_box(&out);
            }
            ts.push(t0.elapsed().as_nanos() / 200);
        }
        let med_us = median_us(ts);
        println!(
            "ROW n={}: {:<24} median = {:8.3} us ({:.2} ns/elem)",
            row_n,
            name,
            med_us,
            med_us * 1000.0 / row_n as f64
        );
    };

    bench_row("upstream_libm_div", &mut |d, o| {
        for (dst, &v) in o.iter_mut().zip(d) {
            *dst = (-v / eps).exp();
        }
    });
    bench_row("rattle_base_ffi", &mut |d, o| unsafe {
        linfa_rattle_gaussian_rbf_row_base(d.as_ptr(), d.len(), inv_s, o.as_mut_ptr(), o.len());
    });
    bench_row("rattle_opt_ffi_avx2", &mut |d, o| unsafe {
        linfa_rattle_gaussian_rbf_row_opt(d.as_ptr(), d.len(), inv_s, o.as_mut_ptr(), o.len());
    });

    // 2. Full dense Gaussian matrix benchmark (matching benches/gaussian.rs and benches/kernel.rs)
    println!("--- Full Kernel::transform(Dense, Gaussian) f64 ---");
    for &(n, d, eps) in &[
        (500usize, 2usize, 2.0 / 3.0),
        (500, 16, 16.0 / 3.0),
        (500, 64, 64.0 / 3.0),
        (500, 120, 120.0 / 3.0),
        (1000, 3, 0.5),
        (1000, 8, 0.5),
        (2000, 2, 2.0 / 3.0),
        (2000, 8, 0.5),
        (2000, 16, 16.0 / 3.0),
        (2000, 64, 64.0 / 3.0),
    ] {
        let x = gen_dataset::<f64>(n, d, 42, 0.0, 1.0);
        let params = Kernel::params()
            .kind(KernelType::Dense)
            .method(KernelMethod::Gaussian(eps));
        for _ in 0..3 {
            let k = params.transform(x.view());
            std::hint::black_box(&k);
        }
        let mut ts = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            let k = params.transform(x.view());
            std::hint::black_box(&k);
            ts.push(t0.elapsed().as_nanos());
        }
        let med_us = median_us(ts);
        println!(
            "DENSE_F64 n={:<4} d={:<3} eps={:<6.3} median = {:10.1} us ({:.2} ns/elem)",
            n,
            d,
            eps,
            med_us,
            med_us * 1000.0 / (n * n) as f64
        );
    }

    println!("--- Full Kernel::transform(Dense, Gaussian) f32 ---");
    for &(n, d, eps) in &[
        (500usize, 2usize, 2.0 / 3.0),
        (500, 16, 16.0 / 3.0),
        (2000, 2, 2.0 / 3.0),
        (2000, 16, 16.0 / 3.0),
    ] {
        let x = gen_dataset::<f32>(n, d, 42, 0.0, 1.0);
        let params = Kernel::params()
            .kind(KernelType::Dense)
            .method(KernelMethod::Gaussian(eps as f32));
        for _ in 0..3 {
            let k = params.transform(x.view());
            std::hint::black_box(&k);
        }
        let mut ts = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            let k = params.transform(x.view());
            std::hint::black_box(&k);
            ts.push(t0.elapsed().as_nanos());
        }
        let med_us = median_us(ts);
        println!(
            "DENSE_F32 n={:<4} d={:<3} eps={:<6.3} median = {:10.1} us ({:.2} ns/elem)",
            n,
            d,
            eps,
            med_us,
            med_us * 1000.0 / (n * n) as f64
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("parity") => run_ffi_parity(),
        Some("dump") => oracle_dump(args.get(2).expect("dump <path>")),
        Some("compare") => oracle_compare(args.get(2).expect("compare <path>")),
        Some("bench") => {
            let rounds = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(25);
            run_bench(rounds);
        }
        _ => {
            run_ffi_parity();
            run_bench(25);
        }
    }
}
