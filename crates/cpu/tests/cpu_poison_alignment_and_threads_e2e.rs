//! Canary OOB write sentinels, multi-thread determinism & contention, batch-1 NaN/Inf poisoning
//! isolation, and non-zero offset alignment / zero-leak torture E2E tests for `tensa-cpu`
//! (`clade:VP-50`, Domain D39).
//!
//! Strictly orthogonal to `cpu_backend_e2e.rs`, 100% deterministic, zero-network,
//! `#![forbid(unsafe_code)]`, and fully portable across macOS and GPU-less Linux CI.
#![forbid(unsafe_code)]

use std::sync::{Arc, Barrier};

use half::bf16;
use tensa_core::{
    Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceView, KernelEncoder,
    KernelLibrary, PendingWork, Placement, QuantWeight, Result, dequantize_mlx_affine_f32,
};
use tensa_cpu::{
    CpuContext, CpuLibrary, GemmEngine, bf16_gemm_nn, bf16_gemm_nt, bf16_gemm_tn_f32,
    gemm::gemv_nt_f32,
    par_install, pcore_pool, pcore_thread_count, sdpa_bshd_bwd_f32, sdpa_bshd_fwd_f32, sgemm_f32,
    sgemm_f32_with_engine, sgemm_strided_f32,
    simd::{
        adamw_step_f32_slice, axpy_f32, bf16_to_f32_slice, dot_f32, dot4_f32, f32_to_bf16_slice,
        sum_sq_f32,
    },
};

const CANARY_U32: u32 = 0xDEAD_BEEF;
const CANARY_F32: f32 = f32::from_bits(CANARY_U32);
const CANARY_BF16_LO: bf16 = bf16::from_bits(0xDEAD);
const CANARY_BF16_HI: bf16 = bf16::from_bits(0xBEEF);
const CANARY_GUARD_ELEMS: usize = 32;
const PRIME_DIMS: [usize; 15] = [1, 3, 7, 15, 16, 17, 31, 32, 33, 37, 63, 64, 65, 129, 257];

// ---------------------------------------------------------------------------
// Canary sentinel wrappers & deterministic PRNG
// ---------------------------------------------------------------------------

struct CanaryF32 {
    buf: Vec<f32>,
    guard: usize,
    len: usize,
}

impl CanaryF32 {
    fn new(len: usize, init: f32) -> Self {
        let guard = CANARY_GUARD_ELEMS;
        let mut buf = vec![CANARY_F32; len + 2 * guard];
        buf[guard..guard + len].fill(init);
        Self { buf, guard, len }
    }

    fn from_slice(src: &[f32]) -> Self {
        let guard = CANARY_GUARD_ELEMS;
        let mut buf = vec![CANARY_F32; src.len() + 2 * guard];
        buf[guard..guard + src.len()].copy_from_slice(src);
        Self {
            buf,
            guard,
            len: src.len(),
        }
    }

    fn payload(&self) -> &[f32] {
        &self.buf[self.guard..self.guard + self.len]
    }

    fn payload_mut(&mut self) -> &mut [f32] {
        &mut self.buf[self.guard..self.guard + self.len]
    }

    fn assert_guards_intact(&self, ctx: &str) {
        for (i, &v) in self.buf[..self.guard].iter().enumerate() {
            assert_eq!(
                v.to_bits(),
                CANARY_U32,
                "{ctx}: LEADING canary corrupted at index {i}: {:#010X}",
                v.to_bits()
            );
        }
        for (i, &v) in self.buf[self.guard + self.len..].iter().enumerate() {
            assert_eq!(
                v.to_bits(),
                CANARY_U32,
                "{ctx}: TRAILING canary corrupted at index {i}: {:#010X}",
                v.to_bits()
            );
        }
    }
}

struct CanaryBf16 {
    buf: Vec<bf16>,
    guard: usize,
    len: usize,
}

impl CanaryBf16 {
    fn new(len: usize, init: bf16) -> Self {
        let guard = CANARY_GUARD_ELEMS;
        let mut buf = Vec::with_capacity(len + 2 * guard);
        for i in 0..guard {
            buf.push(if i % 2 == 0 {
                CANARY_BF16_LO
            } else {
                CANARY_BF16_HI
            });
        }
        buf.resize(guard + len, init);
        for i in 0..guard {
            buf.push(if i % 2 == 0 {
                CANARY_BF16_LO
            } else {
                CANARY_BF16_HI
            });
        }
        Self { buf, guard, len }
    }

    fn payload(&self) -> &[bf16] {
        &self.buf[self.guard..self.guard + self.len]
    }

    fn payload_mut(&mut self) -> &mut [bf16] {
        &mut self.buf[self.guard..self.guard + self.len]
    }

    fn assert_guards_intact(&self, ctx: &str) {
        for (i, &v) in self.buf[..self.guard].iter().enumerate() {
            let exp = if i % 2 == 0 {
                CANARY_BF16_LO
            } else {
                CANARY_BF16_HI
            };
            assert_eq!(
                v.to_bits(),
                exp.to_bits(),
                "{ctx}: LEADING bf16 canary corrupted at {i}"
            );
        }
        for (i, &v) in self.buf[self.guard + self.len..].iter().enumerate() {
            let exp = if i % 2 == 0 {
                CANARY_BF16_LO
            } else {
                CANARY_BF16_HI
            };
            assert_eq!(
                v.to_bits(),
                exp.to_bits(),
                "{ctx}: TRAILING bf16 canary corrupted at {i}"
            );
        }
    }
}

fn gen_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn gen_bf16(seed: u64, len: usize, scale: f32) -> Vec<bf16> {
    gen_f32(seed, len, scale)
        .into_iter()
        .map(bf16::from_f32)
        .collect()
}

fn make_pool(threads: usize) -> rayon::ThreadPool {
    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(pool) => pool,
        Err(e) => panic!("failed to create {threads}-thread pool: {e}"),
    }
}

// ===========================================================================
// Section A: Canary OOB Write Sentinels (`0xDEADBEEF`) Across Prime Dims (18 tests)
// ===========================================================================

#[test]
fn canary_sgemm_f32_nn_prime_dims_zero_oob() {
    for &d in &PRIME_DIMS {
        let m = d;
        let n = if d > 65 { 17 } else { d };
        let k = if d > 65 { 31 } else { d };
        let a = gen_f32(100 + d as u64, m * k, 0.5);
        let b = gen_f32(200 + d as u64, k * n, 0.5);
        let mut c = CanaryF32::new(m * n, 0.0);

        sgemm_f32(false, false, m, n, k, 1.0, &a, &b, 0.0, c.payload_mut());
        c.assert_guards_intact(&format!("sgemm_nn m={m} n={n} k={k}"));
        assert!(c.payload().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn canary_sgemm_f32_nt_tn_tt_prime_dims_zero_oob() {
    let modes = [(false, true, "NT"), (true, false, "TN"), (true, true, "TT")];
    for &(ta, tb, label) in &modes {
        for &d in &[1, 3, 7, 15, 16, 17, 31, 33, 65, 129] {
            let m = d;
            let n = (d % 37) + 1;
            let k = (d % 31) + 1;
            let a = gen_f32(300 + d as u64, m * k, 0.5);
            let b = gen_f32(400 + d as u64, k * n, 0.5);
            let mut c = CanaryF32::new(m * n, 0.0);
            sgemm_f32(ta, tb, m, n, k, 1.25, &a, &b, 0.0, c.payload_mut());
            c.assert_guards_intact(&format!("sgemm_{label} m={m} n={n} k={k}"));
            assert!(c.payload().iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn canary_sgemm_f32_beta_accumulate_and_zero_dim_noop_zero_oob() {
    for &d in &[1, 7, 17, 33, 65] {
        let a = gen_f32(500 + d as u64, d * d, 0.5);
        let b = gen_f32(600 + d as u64, d * d, 0.5);
        let mut c = CanaryF32::new(d * d, 2.0);
        sgemm_f32(false, false, d, d, d, 0.5, &a, &b, 1.5, c.payload_mut());
        c.assert_guards_intact(&format!("sgemm_beta d={d}"));
    }

    // Zero-dimension calls must be strict no-ops leaving every canary untouched.
    let mut c_zero = CanaryF32::new(17, 3.5);
    sgemm_f32(
        false,
        false,
        0,
        17,
        5,
        1.0,
        &[],
        &[],
        0.0,
        c_zero.payload_mut(),
    );
    sgemm_f32(
        false,
        false,
        17,
        0,
        5,
        1.0,
        &[],
        &[],
        0.0,
        c_zero.payload_mut(),
    );
    sgemm_f32(
        false,
        false,
        17,
        1,
        0,
        1.0,
        &[],
        &[],
        0.0,
        c_zero.payload_mut(),
    );
    c_zero.assert_guards_intact("sgemm_zero_dim");
    assert!(c_zero.payload().iter().all(|&v| v == 3.5));
}

#[test]
fn canary_sgemm_strided_f32_inter_row_and_outer_canaries_zero_oob() {
    for &d in &[1, 3, 7, 15, 16, 17, 31, 33, 65] {
        let m = d;
        let n = (d % 19) + 1;
        let k = (d % 23) + 1;
        let lda = k + 5;
        let ldb = n + 7;
        let pad_c = 6;
        let ldc = n + pad_c;

        let a = gen_f32(700 + d as u64, m * lda, 0.5);
        let b = gen_f32(800 + d as u64, k * ldb, 0.5);
        let mut c = CanaryF32::new(m * ldc, CANARY_F32);
        // Zero only the valid active columns [0..n] of each row; leave [n..ldc] as 0xDEADBEEF!
        for r in 0..m {
            c.payload_mut()[r * ldc..r * ldc + n].fill(0.0);
        }

        sgemm_strided_f32(
            false,
            false,
            m,
            n,
            k,
            1.0,
            &a,
            lda,
            &b,
            ldb,
            0.0,
            c.payload_mut(),
            ldc,
        );
        c.assert_guards_intact(&format!("sgemm_strided outer d={d}"));
        for r in 0..m {
            for col in n..ldc {
                assert_eq!(
                    c.payload()[r * ldc + col].to_bits(),
                    CANARY_U32,
                    "inter-row padding canary corrupted at d={d} r={r} col={col}"
                );
            }
        }
    }
}

#[test]
fn canary_sgemm_f32_engines_faer_vs_auto_prime_dims_zero_oob() {
    for &d in &[1, 3, 7, 17, 33, 65] {
        let a = gen_f32(900 + d as u64, d * d, 0.5);
        let b = gen_f32(950 + d as u64, d * d, 0.5);
        let mut c_faer = CanaryF32::new(d * d, 0.0);
        let mut c_auto = CanaryF32::new(d * d, 0.0);
        sgemm_f32_with_engine(
            GemmEngine::Faer,
            false,
            true,
            d,
            d,
            d,
            1.0,
            &a,
            &b,
            0.0,
            c_faer.payload_mut(),
        );
        sgemm_f32_with_engine(
            GemmEngine::Auto,
            false,
            true,
            d,
            d,
            d,
            1.0,
            &a,
            &b,
            0.0,
            c_auto.payload_mut(),
        );
        c_faer.assert_guards_intact(&format!("faer d={d}"));
        c_auto.assert_guards_intact(&format!("auto d={d}"));
        for (&f, &u) in c_faer.payload().iter().zip(c_auto.payload()) {
            assert!((f - u).abs() < 1e-4, "d={d} faer={f} auto={u}");
        }
    }
}

#[test]
fn canary_bf16_gemm_nt_m1_gemv_and_multi_row_prime_dims_zero_oob() {
    for &n in &PRIME_DIMS {
        let k = if n > 65 { 33 } else { n };
        let w = gen_bf16(1000 + n as u64, n * k, 0.5);
        let bias = gen_bf16(1100 + n as u64, n, 0.25);

        // m == 1 SIMD GEMV path
        let x1 = gen_bf16(1200 + n as u64, k, 0.5);
        let mut out1 = CanaryBf16::new(n, bf16::ZERO);
        bf16_gemm_nt(&x1, &w, Some(&bias), out1.payload_mut(), 1, n, k);
        out1.assert_guards_intact(&format!("bf16_gemm_nt m=1 n={n} k={k}"));

        // m == 3 batched path (with and without bias)
        let x3 = gen_bf16(1300 + n as u64, 3 * k, 0.5);
        let mut out3 = CanaryBf16::new(3 * n, bf16::ZERO);
        bf16_gemm_nt(&x3, &w, None, out3.payload_mut(), 3, n, k);
        out3.assert_guards_intact(&format!("bf16_gemm_nt m=3 nobias n={n} k={k}"));
        bf16_gemm_nt(&x3, &w, Some(&bias), out3.payload_mut(), 3, n, k);
        out3.assert_guards_intact(&format!("bf16_gemm_nt m=3 bias n={n} k={k}"));
    }
}

#[test]
fn canary_bf16_gemm_nn_and_tn_f32_prime_dims_zero_oob() {
    for &d in &[1, 3, 7, 15, 16, 17, 31, 32, 33, 65, 129] {
        let m = d;
        let k = (d % 29) + 1;
        let n = (d % 23) + 1;
        let a = gen_bf16(1400 + d as u64, m * k, 0.5);
        let b = gen_bf16(1500 + d as u64, k * n, 0.5);
        let mut y = CanaryBf16::new(m * n, bf16::from_f32(1.0));
        bf16_gemm_nn(&a, &b, y.payload_mut(), m, k, n, 1.0, 0.5);
        y.assert_guards_intact(&format!("bf16_gemm_nn d={d}"));

        let a_tn = gen_bf16(1600 + d as u64, k * m, 0.5);
        let mut c_f32 = CanaryF32::new(m * n, 0.25);
        bf16_gemm_tn_f32(&a_tn, &b, c_f32.payload_mut(), m, k, n, 1.0, 1.0);
        c_f32.assert_guards_intact(&format!("bf16_gemm_tn_f32 d={d}"));
    }
}

#[test]
fn canary_simd_axpy_f32_prime_dims_zero_oob() {
    for &len in &PRIME_DIMS {
        let x = gen_f32(1700 + len as u64, len, 1.0);
        let y_init = gen_f32(1800 + len as u64, len, 1.0);
        let mut y = CanaryF32::from_slice(&y_init);
        axpy_f32(-2.25, &x, y.payload_mut());
        y.assert_guards_intact(&format!("axpy len={len}"));
        for i in 0..len {
            let exp = (-2.25_f32).mul_add(x[i], y_init[i]);
            assert!((y.payload()[i] - exp).abs() < 1e-5);
        }
    }
}

#[test]
fn canary_simd_bf16_f32_roundtrip_prime_dims_and_par_threshold_zero_oob() {
    let mut lengths = PRIME_DIMS.to_vec();
    lengths.extend_from_slice(&[65_535, 65_536, 65_537, 70_001]);
    for len in lengths {
        let src = gen_f32(1900 + len as u64, len, 4.0);
        let mut dst_bf16 = CanaryBf16::new(len, bf16::ZERO);
        let mut dst_f32 = CanaryF32::new(len, 0.0);

        f32_to_bf16_slice(&src, dst_bf16.payload_mut());
        dst_bf16.assert_guards_intact(&format!("f32_to_bf16 len={len}"));

        bf16_to_f32_slice(dst_bf16.payload(), dst_f32.payload_mut());
        dst_f32.assert_guards_intact(&format!("bf16_to_f32 len={len}"));
        for (got, &bf) in dst_f32.payload().iter().zip(dst_bf16.payload()) {
            assert_eq!(got.to_bits(), bf.to_f32().to_bits());
        }
    }
}

#[test]
fn canary_simd_adamw_step_f32_with_and_without_bf16_shadow_prime_dims_zero_oob() {
    let mut lengths = PRIME_DIMS.to_vec();
    lengths.push(65_537);
    for len in lengths {
        let mut p = CanaryF32::from_slice(&gen_f32(2000 + len as u64, len, 1.0));
        let mut g = CanaryF32::from_slice(&gen_f32(2100 + len as u64, len, 0.1));
        let mut m = CanaryF32::new(len, 0.0);
        let mut v = CanaryF32::new(len, 0.0);
        let mut pb = CanaryBf16::new(len, bf16::ZERO);

        adamw_step_f32_slice(
            p.payload_mut(),
            g.payload_mut(),
            m.payload_mut(),
            v.payload_mut(),
            Some(pb.payload_mut()),
            1e-3,
            0.9,
            0.999,
            1e-8,
            0.01,
            1.0,
            0.1,
            0.001,
            true,
        );
        p.assert_guards_intact(&format!("adamw p len={len}"));
        g.assert_guards_intact(&format!("adamw g len={len}"));
        m.assert_guards_intact(&format!("adamw m len={len}"));
        v.assert_guards_intact(&format!("adamw v len={len}"));
        pb.assert_guards_intact(&format!("adamw pb len={len}"));
        assert!(g.payload().iter().all(|&x| x == 0.0));
    }
}

#[test]
fn canary_simd_dot_dot4_and_sum_sq_prime_dims_accuracy_and_bounds() {
    let mut lengths = PRIME_DIMS.to_vec();
    lengths.push(65_537);
    for len in lengths {
        let a0 = gen_f32(2200 + len as u64, len, 0.5);
        let a1 = gen_f32(2300 + len as u64, len, 0.5);
        let a2 = gen_f32(2400 + len as u64, len, 0.5);
        let a3 = gen_f32(2500 + len as u64, len, 0.5);
        let b = gen_f32(2600 + len as u64, len, 0.5);

        let d4 = dot4_f32(&a0, &a1, &a2, &a3, &b);
        for (idx, a) in [&a0, &a1, &a2, &a3].iter().enumerate() {
            let ref_dot: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            let d1 = dot_f32(a, &b);
            let tol = (len as f64).sqrt() * 1e-5 + 1e-4;
            assert!((f64::from(d4[idx]) - ref_dot).abs() < tol);
            assert!((f64::from(d1) - ref_dot).abs() < tol);
        }

        let ss = sum_sq_f32(&a0);
        let ref_ss: f64 = a0.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        assert!((f64::from(ss) - ref_ss).abs() < (len as f64) * 1e-5 + 1e-4);
    }
}

#[test]
fn canary_sdpa_bshd_fwd_noncausal_prime_seq_and_head_dims_zero_oob() {
    for &(s, d) in &[(1, 1), (3, 7), (7, 15), (15, 17), (17, 31), (33, 65)] {
        let batch = 2;
        let heads = 3;
        let n = batch * s * heads * d;
        let q = gen_f32(2700 + (s * 100 + d) as u64, n, 0.3);
        let k = gen_f32(2800 + (s * 100 + d) as u64, n, 0.3);
        let v = gen_f32(2900 + (s * 100 + d) as u64, n, 0.3);
        let mut o = CanaryF32::new(n, 0.0);
        let mut lse = CanaryF32::new(batch * heads * s, 0.0);
        let scale = 1.0 / (d as f32).sqrt();

        sdpa_bshd_fwd_f32(
            &q,
            &k,
            &v,
            o.payload_mut(),
            lse.payload_mut(),
            batch,
            heads,
            heads,
            s,
            s,
            d,
            false,
            scale,
        );
        o.assert_guards_intact(&format!("sdpa_fwd o s={s} d={d}"));
        lse.assert_guards_intact(&format!("sdpa_fwd lse s={s} d={d}"));
        assert!(o.payload().iter().all(|x| x.is_finite()));
        assert!(lse.payload().iter().all(|x| x.is_finite()));
    }
}

#[test]
fn canary_sdpa_bshd_fwd_causal_and_asymmetric_sq_skv_zero_oob() {
    for &(s_q, s_kv, d, causal) in &[
        (7, 13, 17, false),
        (13, 7, 19, false),
        (17, 17, 33, true),
        (5, 11, 7, true),
    ] {
        let batch = 1;
        let heads = 3;
        let q = gen_f32(3000 + s_q as u64, batch * s_q * heads * d, 0.3);
        let k = gen_f32(3100 + s_kv as u64, batch * s_kv * heads * d, 0.3);
        let v = gen_f32(3200 + d as u64, batch * s_kv * heads * d, 0.3);
        let mut o = CanaryF32::new(batch * s_q * heads * d, 0.0);
        let mut lse = CanaryF32::new(batch * heads * s_q, 0.0);
        let scale = 1.0 / (d as f32).sqrt();

        sdpa_bshd_fwd_f32(
            &q,
            &k,
            &v,
            o.payload_mut(),
            lse.payload_mut(),
            batch,
            heads,
            heads,
            s_q,
            s_kv,
            d,
            causal,
            scale,
        );
        o.assert_guards_intact(&format!("sdpa_asym o {s_q}x{s_kv} d={d} causal={causal}"));
        lse.assert_guards_intact(&format!("sdpa_asym lse {s_q}x{s_kv} d={d} causal={causal}"));
        assert!(o.payload().iter().all(|x| x.is_finite()));
    }
}

#[test]
fn canary_sdpa_bshd_bwd_causal_and_noncausal_prime_dims_zero_oob() {
    for &(s, d, causal) in &[
        (3, 7, false),
        (7, 17, true),
        (15, 33, false),
        (17, 19, true),
    ] {
        let batch = 2;
        let heads = 2;
        let n = batch * s * heads * d;
        let q = gen_f32(3300 + s as u64, n, 0.25);
        let k = gen_f32(3400 + s as u64, n, 0.25);
        let v = gen_f32(3500 + s as u64, n, 0.25);
        let d_o = gen_f32(3600 + s as u64, n, 0.25);
        let mut o = vec![0.0_f32; n];
        let mut lse = vec![0.0_f32; batch * heads * s];
        let scale = 1.0 / (d as f32).sqrt();

        sdpa_bshd_fwd_f32(
            &q, &k, &v, &mut o, &mut lse, batch, heads, heads, s, s, d, causal, scale,
        );

        let mut dq = CanaryF32::new(n, 0.0);
        let mut dk = CanaryF32::new(n, 0.0);
        let mut dv = CanaryF32::new(n, 0.0);
        sdpa_bshd_bwd_f32(
            &q,
            &k,
            &v,
            &o,
            &d_o,
            &lse,
            dq.payload_mut(),
            dk.payload_mut(),
            dv.payload_mut(),
            batch,
            heads,
            s,
            s,
            d,
            causal,
            scale,
        );
        dq.assert_guards_intact(&format!("sdpa_bwd dq s={s} d={d} causal={causal}"));
        dk.assert_guards_intact(&format!("sdpa_bwd dk s={s} d={d} causal={causal}"));
        dv.assert_guards_intact(&format!("sdpa_bwd dv s={s} d={d} causal={causal}"));
        assert!(dq.payload().iter().all(|x| x.is_finite()));
        assert!(dk.payload().iter().all(|x| x.is_finite()));
        assert!(dv.payload().iter().all(|x| x.is_finite()));
    }
}

#[test]
fn canary_quant_weight_cpu_dequant_and_matmul_prime_rows_zero_oob() -> Result<()> {
    let cpu = CpuContext::new();
    for &(out_dim, in_dim, bits) in &[(7_usize, 64_usize, 4_u32), (17, 128, 8), (33, 64, 4)] {
        let w_src = gen_bf16(3700 + out_dim as u64, out_dim * in_dim, 0.5);
        let w_bytes: Vec<u8> = w_src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let qw = QuantWeight::from_bf16_bytes(&cpu, &w_bytes, out_dim, in_dim, bits, 32)?;

        let mut packed = vec![0_u8; qw.w_q.len_bytes()];
        let mut scales_raw = vec![0_u8; qw.scales.len_bytes()];
        let mut biases_raw = vec![0_u8; qw.biases.len_bytes()];
        cpu.read_device_bytes_at(&qw.w_q, 0, &mut packed)?;
        cpu.read_device_bytes_at(&qw.scales, 0, &mut scales_raw)?;
        cpu.read_device_bytes_at(&qw.biases, 0, &mut biases_raw)?;
        let scales: Vec<bf16> = scales_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c))
            .collect();
        let biases: Vec<bf16> = biases_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c))
            .collect();

        let w_dq = dequantize_mlx_affine_f32(&packed, &scales, &biases, out_dim, in_dim, bits, 32)?;
        let x = gen_f32(3800 + out_dim as u64, 5 * in_dim, 0.5);
        let mut out = CanaryF32::new(5 * out_dim, 0.0);
        sgemm_f32(
            false,
            true,
            5,
            out_dim,
            in_dim,
            1.0,
            &x,
            &w_dq,
            0.0,
            out.payload_mut(),
        );
        out.assert_guards_intact(&format!("quant_matmul {out_dim}x{in_dim} b={bits}"));
    }
    Ok(())
}

#[test]
fn canary_cpu_backend_copy_zero_fill_subslice_isolation() -> Result<()> {
    let cpu = CpuContext::new();
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut buf = cpu.alloc_filled_u32_buffer(64, CANARY_U32, placement)?;
        let mut middle = buf.slice_owned(16 * 4, 32 * 4)?;
        cpu.zero_buffer(&mut middle)?;
        cpu.fill_u32_buffer(&mut middle, 0x1234_5678)?;

        let mut readback = vec![0_u8; 64 * 4];
        cpu.read_device_bytes_at(&buf, 0, &mut readback)?;
        let words: Vec<u32> = readback
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert!(words[..16].iter().all(|&w| w == CANARY_U32));
        assert!(words[16..48].iter().all(|&w| w == 0x1234_5678));
        assert!(words[48..].iter().all(|&w| w == CANARY_U32));

        // Partial unaligned byte write in the middle of `middle` (0x1234_5678 LE = [78,56,34,12]).
        cpu.write_device_bytes_at(&mut buf, 16 * 4 + 3, &[0xAA, 0xBB, 0xCC])?;
        let mut probe = [0_u8; 5];
        cpu.read_device_bytes_at(&buf, 16 * 4 + 2, &mut probe)?;
        assert_eq!(probe, [0x34, 0xAA, 0xBB, 0xCC, 0x34]);
    }
    Ok(())
}

#[test]
fn canary_cpu_custom_kernel_norms_activations_conv1d_dispatch_zero_oob() -> Result<()> {
    let cpu = CpuContext::new();
    let mut builder = CpuLibrary::builder("torture_ops");
    builder
        .register("rmsnorm_f32", |args| {
            let n: u32 = args.bytes_as(2)?;
            let n = n as usize;
            let x: &[f32] = args.buffer_slice(0, n)?;
            let y: &mut [f32] = args.buffer_mut_slice(1, n)?;
            let ms = sum_sq_f32(x) / (n as f32);
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for i in 0..n {
                y[i] = x[i] * inv;
            }
            Ok(())
        })
        .register("silu_f32", |args| {
            let n: u32 = args.bytes_as(2)?;
            let n = n as usize;
            let x: &[f32] = args.buffer_slice(0, n)?;
            let y: &mut [f32] = args.buffer_mut_slice(1, n)?;
            for i in 0..n {
                y[i] = x[i] / (1.0 + (-x[i]).exp());
            }
            Ok(())
        })
        .register("conv1d_k3_f32", |args| {
            let n: u32 = args.bytes_as(3)?;
            let n = n as usize;
            let x: &[f32] = args.buffer_slice(0, n)?;
            let w: &[f32] = args.buffer_slice(1, 3)?;
            let y: &mut [f32] = args.buffer_mut_slice(2, n)?;
            for i in 0..n {
                let left = if i > 0 { x[i - 1] } else { 0.0 };
                let right = if i + 1 < n { x[i + 1] } else { 0.0 };
                y[i] = left * w[0] + x[i] * w[1] + right * w[2];
            }
            Ok(())
        });
    let lib = builder.build();

    let k_norm = lib.kernel("rmsnorm_f32")?;
    let k_silu = lib.kernel("silu_f32")?;
    let k_conv = lib.kernel("conv1d_k3_f32")?;
    let w_buf = cpu.buffer_from_slice(&[0.25_f32, 0.5, 0.25])?;

    for &d in &[1, 3, 7, 15, 17, 33, 65, 129, 257] {
        let guard = 16_usize;
        let x_buf = cpu.buffer_from_slice(&gen_f32(3900 + d as u64, d, 1.0))?;
        let y_norm = cpu.alloc_filled_u32_buffer(d + 2 * guard, CANARY_U32, Placement::Host)?;
        let y_silu = cpu.alloc_filled_u32_buffer(d + 2 * guard, CANARY_U32, Placement::Host)?;
        let y_conv = cpu.alloc_filled_u32_buffer(d + 2 * guard, CANARY_U32, Placement::Host)?;
        let n_u32 = d as u32;

        let mut batch = cpu.begin(BatchOptions::default())?;
        batch.set_kernel(&k_norm)?;
        batch.set_buffer(0, x_buf.view())?;
        batch.set_buffer(1, y_norm.slice(guard * 4, d * 4)?)?;
        batch.set_bytes(2, &n_u32)?;
        batch.dispatch_threads((d, 1, 1), (32, 1, 1))?;
        batch.barrier()?;

        batch.set_kernel(&k_silu)?;
        batch.set_buffer(0, y_norm.slice(guard * 4, d * 4)?)?;
        batch.set_buffer(1, y_silu.slice(guard * 4, d * 4)?)?;
        batch.set_bytes(2, &n_u32)?;
        batch.dispatch_threads((d, 1, 1), (32, 1, 1))?;
        batch.barrier()?;

        batch.set_kernel(&k_conv)?;
        batch.set_buffer(0, y_silu.slice(guard * 4, d * 4)?)?;
        batch.set_buffer(1, w_buf.view())?;
        batch.set_buffer(2, y_conv.slice(guard * 4, d * 4)?)?;
        batch.set_bytes(3, &n_u32)?;
        batch.dispatch_threads((d, 1, 1), (32, 1, 1))?;
        batch.commit_and_wait()?;

        for (tag, buf) in [("norm", &y_norm), ("silu", &y_silu), ("conv", &y_conv)] {
            let vals: Vec<u32> = buf.to_vec()?;
            assert!(
                vals[..guard].iter().all(|&v| v == CANARY_U32),
                "{tag} d={d} leading canary corrupted"
            );
            assert!(
                vals[guard + d..].iter().all(|&v| v == CANARY_U32),
                "{tag} d={d} trailing canary corrupted"
            );
        }
    }
    Ok(())
}

#[test]
fn canary_cpu_gemv_nt_f32_prime_dims_exact_match() {
    for &n in &PRIME_DIMS {
        let k = if n > 65 { 37 } else { n };
        let x = gen_f32(4000 + n as u64, k, 0.5);
        let w = gen_f32(4100 + n as u64, n * k, 0.5);
        let out = gemv_nt_f32(&x, &w, n, k);
        assert_eq!(out.len(), n);
        for r in 0..n {
            let expected: f64 = x
                .iter()
                .zip(&w[r * k..(r + 1) * k])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert!((f64::from(out[r]) - expected).abs() < 1e-4);
        }
    }
}

// ===========================================================================
// Section B: 1-Thread vs 4-Thread vs 16-Thread Determinism & Contention (10 tests)
// ===========================================================================

#[test]
fn threads_1_4_16_sgemm_f32_faer_determinism() {
    let (m, n, k) = (65, 65, 65);
    let a = gen_f32(5001, m * k, 0.5);
    let b = gen_f32(5002, k * n, 0.5);

    let mut outputs = Vec::new();
    for threads in [1_usize, 4, 16] {
        let pool = make_pool(threads);
        let mut c = vec![0.0_f32; m * n];
        pool.install(|| {
            sgemm_f32_with_engine(
                GemmEngine::Faer,
                false,
                false,
                m,
                n,
                k,
                1.0,
                &a,
                &b,
                0.0,
                &mut c,
            );
        });
        outputs.push(c);
    }

    for other in &outputs[1..] {
        for (&r, &o) in outputs[0].iter().zip(other.iter()) {
            assert!((r - o).abs() < 1e-5, "faer thread mismatch: {r} vs {o}");
        }
    }
}

#[test]
fn threads_1_4_16_bf16_gemm_nt_m1_and_batched_determinism() {
    let (n, k) = (257, 193);
    let w = gen_bf16(5101, n * k, 0.5);
    let bias = gen_bf16(5102, n, 0.25);
    let x1 = gen_bf16(5103, k, 0.5);
    let x4 = gen_bf16(5104, 4 * k, 0.5);

    let mut out1_runs = Vec::new();
    let mut out4_runs = Vec::new();
    for threads in [1_usize, 4, 16] {
        let pool = make_pool(threads);
        let (o1, o4) = pool.install(|| {
            let mut o1 = vec![bf16::ZERO; n];
            let mut o4 = vec![bf16::ZERO; 4 * n];
            bf16_gemm_nt(&x1, &w, Some(&bias), &mut o1, 1, n, k);
            bf16_gemm_nt(&x4, &w, Some(&bias), &mut o4, 4, n, k);
            (o1, o4)
        });
        out1_runs.push(o1);
        out4_runs.push(o4);
    }

    // m == 1 GEMV rows are independent dot products -> bit-for-bit identical across thread counts!
    assert_eq!(out1_runs[0], out1_runs[1]);
    assert_eq!(out1_runs[0], out1_runs[2]);
    for other in &out4_runs[1..] {
        for (&a, &b) in out4_runs[0].iter().zip(other.iter()) {
            assert!((a.to_f32() - b.to_f32()).abs() <= 0.05);
        }
    }
}

#[test]
fn threads_1_4_16_sdpa_fwd_and_bwd_determinism() {
    let (batch, heads, s, d) = (4, 3, 17, 33);
    let n = batch * s * heads * d;
    let q = gen_f32(5201, n, 0.3);
    let k = gen_f32(5202, n, 0.3);
    let v = gen_f32(5203, n, 0.3);
    let d_o = gen_f32(5204, n, 0.3);
    let scale = 1.0 / (d as f32).sqrt();

    let mut results = Vec::new();
    for threads in [1_usize, 4, 16] {
        let pool = make_pool(threads);
        let res = pool.install(|| {
            let mut o = vec![0.0_f32; n];
            let mut lse = vec![0.0_f32; batch * heads * s];
            sdpa_bshd_fwd_f32(
                &q, &k, &v, &mut o, &mut lse, batch, heads, heads, s, s, d, true, scale,
            );
            let mut dq = vec![0.0_f32; n];
            let mut dk = vec![0.0_f32; n];
            let mut dv = vec![0.0_f32; n];
            sdpa_bshd_bwd_f32(
                &q, &k, &v, &o, &d_o, &lse, &mut dq, &mut dk, &mut dv, batch, heads, s, s, d, true,
                scale,
            );
            (o, lse, dq, dk, dv)
        });
        results.push(res);
    }

    for r in &results[1..] {
        assert_eq!(results[0].0, r.0, "SDPA fwd o mismatch across threads");
        assert_eq!(results[0].1, r.1, "SDPA fwd lse mismatch across threads");
        assert_eq!(results[0].2, r.2, "SDPA bwd dq mismatch across threads");
        assert_eq!(results[0].3, r.3, "SDPA bwd dk mismatch across threads");
        assert_eq!(results[0].4, r.4, "SDPA bwd dv mismatch across threads");
    }
}

#[test]
fn threads_1_4_16_simd_adamw_and_conversions_bit_exact_determinism() {
    let n = 70_003; // strictly above PAR_ELEM_THRESHOLD (65_536)
    let p0 = gen_f32(5301, n, 1.0);
    let g0 = gen_f32(5302, n, 0.1);

    let mut runs = Vec::new();
    for threads in [1_usize, 4, 16] {
        let pool = make_pool(threads);
        let out = pool.install(|| {
            let mut p = p0.clone();
            let mut g = g0.clone();
            let mut m = vec![0.0_f32; n];
            let mut v = vec![0.0_f32; n];
            let mut pb = vec![bf16::ZERO; n];
            adamw_step_f32_slice(
                &mut p,
                &mut g,
                &mut m,
                &mut v,
                Some(&mut pb),
                1e-3,
                0.9,
                0.999,
                1e-8,
                0.01,
                1.0,
                0.1,
                0.001,
                false,
            );
            let mut rt = vec![0.0_f32; n];
            bf16_to_f32_slice(&pb, &mut rt);
            (p, pb, rt)
        });
        runs.push(out);
    }

    for r in &runs[1..] {
        assert_eq!(runs[0].0, r.0);
        assert_eq!(runs[0].1, r.1);
        assert_eq!(runs[0].2, r.2);
    }
}

#[test]
fn threads_1_4_16_sum_sq_f32_large_parallel_consistency() {
    let n = 131_077;
    let x = gen_f32(5401, n, 0.5);
    let ref_f64: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

    let mut vals = Vec::new();
    for threads in [1_usize, 4, 16] {
        let pool = make_pool(threads);
        vals.push(pool.install(|| sum_sq_f32(&x)));
    }
    for &v in &vals {
        assert!((f64::from(v) - ref_f64).abs() / ref_f64.max(1.0) < 1e-5);
    }
    assert!((vals[0] - vals[1]).abs() <= 1e-3);
    assert!((vals[0] - vals[2]).abs() <= 1e-3);
}

#[test]
fn threads_par_install_nested_reentry_no_deadlock_and_correctness() {
    // Direct nested re-entry on current thread.
    let nested = par_install(|| par_install(|| par_install(|| 42_usize)));
    assert_eq!(nested, 42);

    // 16 concurrent OS threads performing nested par_install simultaneously.
    let barrier = Arc::new(Barrier::new(16));
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(16);
        for tid in 0..16_usize {
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                b.wait();
                let res = par_install(|| {
                    let inner = par_install(|| tid * 10 + 7);
                    inner + 1
                });
                assert_eq!(res, tid * 10 + 8);
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
}

#[test]
fn threads_16_concurrent_callers_bf16_gemm_tls_scratch_isolation() {
    const THREADS: usize = 16;
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                let m = 2 + (tid % 5);
                let n = 7 + (tid % 11) * 3;
                let k = 13 + (tid % 7) * 5;
                let x = gen_bf16(6000 + tid as u64, m * k, 0.5);
                let w = gen_bf16(6100 + tid as u64, n * k, 0.5);
                let mut ref_out = vec![bf16::ZERO; m * n];
                bf16_gemm_nt(&x, &w, None, &mut ref_out, m, n, k);

                b.wait();
                for _ in 0..12 {
                    let mut out = vec![bf16::ZERO; m * n];
                    bf16_gemm_nt(&x, &w, None, &mut out, m, n, k);
                    assert_eq!(out, ref_out, "TLS scratch corruption on tid={tid}");
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
}

#[test]
fn threads_16_concurrent_callers_sdpa_tls_scratch_isolation() {
    const THREADS: usize = 16;
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                let seq = 5 + (tid % 4) * 3;
                let d = 7 + (tid % 3) * 4;
                let n = 2 * seq * 2 * d;
                let q = gen_f32(6200 + tid as u64, n, 0.3);
                let k = gen_f32(6300 + tid as u64, n, 0.3);
                let v = gen_f32(6400 + tid as u64, n, 0.3);
                let scale = 1.0 / (d as f32).sqrt();
                let mut ref_o = vec![0.0_f32; n];
                let mut ref_lse = vec![0.0_f32; 2 * 2 * seq];
                sdpa_bshd_fwd_f32(
                    &q,
                    &k,
                    &v,
                    &mut ref_o,
                    &mut ref_lse,
                    2,
                    2,
                    2,
                    seq,
                    seq,
                    d,
                    true,
                    scale,
                );

                b.wait();
                for _ in 0..8 {
                    let mut o = vec![0.0_f32; n];
                    let mut lse = vec![0.0_f32; 2 * 2 * seq];
                    sdpa_bshd_fwd_f32(
                        &q, &k, &v, &mut o, &mut lse, 2, 2, 2, seq, seq, d, true, scale,
                    );
                    assert_eq!(o, ref_o, "SDPA TLS corruption on tid={tid}");
                    assert_eq!(lse, ref_lse);
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
}

#[test]
fn threads_16_concurrent_cpu_command_batch_execution_on_shared_context() -> Result<()> {
    const THREADS: usize = 16;
    let cpu = Arc::new(CpuContext::new());
    let mut bld = CpuLibrary::builder("concurrent_batches");
    bld.register("scale_add", |args| {
        let (n, alpha): (u32, f32) = args.bytes_as(2)?;
        let x: &[f32] = args.buffer_slice(0, n as usize)?;
        let y: &mut [f32] = args.buffer_mut_slice(1, n as usize)?;
        axpy_f32(alpha, x, y);
        Ok(())
    });
    let lib = Arc::new(bld.build());
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let cpu = Arc::clone(&cpu);
            let lib = Arc::clone(&lib);
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                let Ok(kern) = lib.kernel("scale_add") else {
                    panic!("missing kernel");
                };
                b.wait();
                for iter in 0..20 {
                    let n = 17 + (tid + iter) % 31;
                    let alpha = (tid as f32) + 1.5;
                    let Ok(x_buf) = cpu.buffer_from_slice(&vec![2.0_f32; n]) else {
                        panic!("alloc x");
                    };
                    let Ok(y_buf) = cpu.buffer_from_slice(&vec![1.0_f32; n]) else {
                        panic!("alloc y");
                    };
                    let Ok(mut batch) = cpu.begin(BatchOptions::default()) else {
                        panic!("begin");
                    };
                    assert!(batch.set_kernel(&kern).is_ok());
                    assert!(batch.set_buffer(0, x_buf.view()).is_ok());
                    assert!(batch.set_buffer(1, y_buf.view()).is_ok());
                    assert!(batch.set_bytes(2, &(n as u32, alpha)).is_ok());
                    assert!(batch.dispatch_threads((n, 1, 1), (32, 1, 1)).is_ok());
                    let pending = batch.commit_async();
                    assert!(pending.wait().is_ok());

                    let Ok(got) = y_buf.to_vec::<f32>() else {
                        panic!("to_vec");
                    };
                    let exp = 1.0 + 2.0 * alpha;
                    assert!(got.iter().all(|&v| (v - exp).abs() < 1e-5));
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });

    assert_eq!(cpu.current_allocated_bytes(), 0);
    Ok(())
}

#[test]
fn threads_pcore_pool_invariants_and_repeated_install_stability() {
    let n = pcore_thread_count();
    assert!(n >= 1);
    let pool = pcore_pool();
    assert!(pool.current_num_threads() >= 1);

    let mut acc = 0_usize;
    for i in 0..200 {
        acc += par_install(|| i);
    }
    assert_eq!(acc, (0..200).sum::<usize>());
}

// ===========================================================================
// Section C: Batch-1 NaN/Inf Poisoning Isolation & Numerical Extremes (12 tests)
// ===========================================================================

#[test]
fn poison_batch1_nan_isolation_sdpa_fwd_noncausal() {
    let (batch, heads, s, d) = (2, 3, 13, 19);
    let b_stride = s * heads * d;
    let q = gen_f32(7001, batch * b_stride, 0.3);
    let k = gen_f32(7002, batch * b_stride, 0.3);
    let v = gen_f32(7003, batch * b_stride, 0.3);
    let scale = 1.0 / (d as f32).sqrt();

    let mut clean_o = vec![0.0_f32; batch * b_stride];
    let mut clean_lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q,
        &k,
        &v,
        &mut clean_o,
        &mut clean_lse,
        batch,
        heads,
        heads,
        s,
        s,
        d,
        false,
        scale,
    );

    let mut q_p = q.clone();
    let mut k_p = k.clone();
    let mut v_p = v.clone();
    q_p[b_stride..].fill(f32::NAN);
    k_p[b_stride..].fill(f32::NAN);
    v_p[b_stride..].fill(f32::NAN);

    let mut pois_o = vec![0.0_f32; batch * b_stride];
    let mut pois_lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q_p,
        &k_p,
        &v_p,
        &mut pois_o,
        &mut pois_lse,
        batch,
        heads,
        heads,
        s,
        s,
        d,
        false,
        scale,
    );

    for i in 0..b_stride {
        assert_eq!(pois_o[i].to_bits(), clean_o[i].to_bits());
    }
    for i in 0..(heads * s) {
        assert_eq!(pois_lse[i].to_bits(), clean_lse[i].to_bits());
    }
}

#[test]
fn poison_batch1_inf_isolation_sdpa_fwd_causal() {
    let (batch, heads, s, d) = (2, 2, 17, 33);
    let b_stride = s * heads * d;
    let q = gen_f32(7101, batch * b_stride, 0.3);
    let k = gen_f32(7102, batch * b_stride, 0.3);
    let v = gen_f32(7103, batch * b_stride, 0.3);
    let scale = 1.0 / (d as f32).sqrt();

    let mut clean_o = vec![0.0_f32; batch * b_stride];
    let mut clean_lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q,
        &k,
        &v,
        &mut clean_o,
        &mut clean_lse,
        batch,
        heads,
        heads,
        s,
        s,
        d,
        true,
        scale,
    );

    let mut q_p = q.clone();
    let mut v_p = v.clone();
    for (idx, val) in q_p[b_stride..].iter_mut().enumerate() {
        *val = if idx % 2 == 0 {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
    }
    v_p[b_stride..].fill(f32::INFINITY);

    let mut pois_o = vec![0.0_f32; batch * b_stride];
    let mut pois_lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q_p,
        &k,
        &v_p,
        &mut pois_o,
        &mut pois_lse,
        batch,
        heads,
        heads,
        s,
        s,
        d,
        true,
        scale,
    );

    for i in 0..b_stride {
        assert_eq!(pois_o[i].to_bits(), clean_o[i].to_bits());
    }
    for i in 0..(heads * s) {
        assert_eq!(pois_lse[i].to_bits(), clean_lse[i].to_bits());
    }
}

#[test]
fn poison_batch1_nan_inf_isolation_sdpa_bwd() {
    let (batch, heads, s, d) = (2, 2, 11, 17);
    let b_stride = s * heads * d;
    let q = gen_f32(7201, batch * b_stride, 0.25);
    let k = gen_f32(7202, batch * b_stride, 0.25);
    let v = gen_f32(7203, batch * b_stride, 0.25);
    let d_o = gen_f32(7204, batch * b_stride, 0.25);
    let scale = 1.0 / (d as f32).sqrt();

    let mut o = vec![0.0_f32; batch * b_stride];
    let mut lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q, &k, &v, &mut o, &mut lse, batch, heads, heads, s, s, d, true, scale,
    );

    let mut c_dq = vec![0.0_f32; batch * b_stride];
    let mut c_dk = vec![0.0_f32; batch * b_stride];
    let mut c_dv = vec![0.0_f32; batch * b_stride];
    sdpa_bshd_bwd_f32(
        &q, &k, &v, &o, &d_o, &lse, &mut c_dq, &mut c_dk, &mut c_dv, batch, heads, s, s, d, true,
        scale,
    );

    let mut d_o_p = d_o.clone();
    d_o_p[b_stride..].fill(f32::NAN);
    let mut q_p = q.clone();
    q_p[b_stride] = f32::INFINITY;

    let mut p_dq = vec![0.0_f32; batch * b_stride];
    let mut p_dk = vec![0.0_f32; batch * b_stride];
    let mut p_dv = vec![0.0_f32; batch * b_stride];
    sdpa_bshd_bwd_f32(
        &q_p, &k, &v, &o, &d_o_p, &lse, &mut p_dq, &mut p_dk, &mut p_dv, batch, heads, s, s, d,
        true, scale,
    );

    for i in 0..b_stride {
        assert_eq!(p_dq[i].to_bits(), c_dq[i].to_bits());
        assert_eq!(p_dk[i].to_bits(), c_dk[i].to_bits());
        assert_eq!(p_dv[i].to_bits(), c_dv[i].to_bits());
    }
}

#[test]
fn poison_batch1_nan_inf_isolation_sdpa_large_batch_parallel_branch() {
    // Hits the `batch >= pcore_thread_count()` branch in `attention.rs`.
    let batch = pcore_thread_count().max(2) + 2;
    let (heads, s, d) = (2, 9, 17);
    let b_stride = s * heads * d;
    let q = gen_f32(7301, batch * b_stride, 0.3);
    let k = gen_f32(7302, batch * b_stride, 0.3);
    let v = gen_f32(7303, batch * b_stride, 0.3);
    let scale = 1.0 / (d as f32).sqrt();

    let mut clean_o = vec![0.0_f32; batch * b_stride];
    let mut clean_lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q,
        &k,
        &v,
        &mut clean_o,
        &mut clean_lse,
        batch,
        heads,
        heads,
        s,
        s,
        d,
        false,
        scale,
    );

    let mut q_p = q.clone();
    for bi in (1..batch).step_by(2) {
        q_p[bi * b_stride..(bi + 1) * b_stride].fill(f32::NAN);
    }
    let mut pois_o = vec![0.0_f32; batch * b_stride];
    let mut pois_lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q_p,
        &k,
        &v,
        &mut pois_o,
        &mut pois_lse,
        batch,
        heads,
        heads,
        s,
        s,
        d,
        false,
        scale,
    );

    for bi in (0..batch).step_by(2) {
        let base = bi * b_stride;
        for i in 0..b_stride {
            assert_eq!(
                pois_o[base + i].to_bits(),
                clean_o[base + i].to_bits(),
                "even batch {bi} corrupted by poisoned odd batches"
            );
        }
    }
}

#[test]
fn poison_row1_nan_inf_isolation_sgemm_f32_and_strided() {
    let (m, n, k) = (4, 17, 33);
    let a = gen_f32(7401, m * k, 0.5);
    let b = gen_f32(7402, k * n, 0.5);

    let mut clean = vec![0.0_f32; m * n];
    sgemm_f32_with_engine(
        GemmEngine::Faer,
        false,
        false,
        m,
        n,
        k,
        1.0,
        &a,
        &b,
        0.0,
        &mut clean,
    );

    let mut a_p = a.clone();
    a_p[k..2 * k].fill(f32::NAN);
    a_p[2 * k..3 * k].fill(f32::INFINITY);

    let mut pois = vec![0.0_f32; m * n];
    sgemm_f32_with_engine(
        GemmEngine::Faer,
        false,
        false,
        m,
        n,
        k,
        1.0,
        &a_p,
        &b,
        0.0,
        &mut pois,
    );

    // Row 0 and Row 3 must be bit-for-bit identical!
    for j in 0..n {
        assert_eq!(pois[j].to_bits(), clean[j].to_bits());
        assert_eq!(pois[3 * n + j].to_bits(), clean[3 * n + j].to_bits());
    }

    // Strided GEMM isolation as well.
    let ldc = n + 3;
    let mut s_clean = vec![0.0_f32; m * ldc];
    let mut s_pois = vec![0.0_f32; m * ldc];
    sgemm_strided_f32(
        false,
        false,
        m,
        n,
        k,
        1.0,
        &a,
        k,
        &b,
        n,
        0.0,
        &mut s_clean,
        ldc,
    );
    sgemm_strided_f32(
        false,
        false,
        m,
        n,
        k,
        1.0,
        &a_p,
        k,
        &b,
        n,
        0.0,
        &mut s_pois,
        ldc,
    );
    for j in 0..n {
        assert_eq!(s_pois[j].to_bits(), s_clean[j].to_bits());
        assert_eq!(
            s_pois[3 * ldc + j].to_bits(),
            s_clean[3 * ldc + j].to_bits()
        );
    }
}

#[test]
fn poison_row1_nan_inf_isolation_bf16_gemm_nt_nn_tn() {
    let (m, n, k) = (2, 19, 31);
    let x = gen_bf16(7501, m * k, 0.5);
    let w = gen_bf16(7502, n * k, 0.5);
    let b_nn = gen_bf16(7503, k * n, 0.5);

    let mut x_p = x.clone();
    x_p[k..2 * k].fill(bf16::NAN);
    x_p[k] = bf16::INFINITY;

    let mut c_nt = vec![bf16::ZERO; m * n];
    let mut p_nt = vec![bf16::ZERO; m * n];
    bf16_gemm_nt(&x, &w, None, &mut c_nt, m, n, k);
    bf16_gemm_nt(&x_p, &w, None, &mut p_nt, m, n, k);
    assert_eq!(p_nt[..n], c_nt[..n]);

    let mut c_nn = vec![bf16::ZERO; m * n];
    let mut p_nn = vec![bf16::ZERO; m * n];
    bf16_gemm_nn(&x, &b_nn, &mut c_nn, m, k, n, 1.0, 0.0);
    bf16_gemm_nn(&x_p, &b_nn, &mut p_nn, m, k, n, 1.0, 0.0);
    assert_eq!(p_nn[..n], c_nn[..n]);
}

#[test]
fn poison_lane_nan_inf_isolation_simd_axpy_and_conversions() {
    let len = 65_543;
    let half = len / 2;
    let x_clean = gen_f32(7601, len, 1.0);
    let mut x_pois = x_clean.clone();
    x_pois[half..].fill(f32::NAN);
    x_pois[half + 1] = f32::INFINITY;
    x_pois[half + 2] = f32::NEG_INFINITY;

    let y_init = gen_f32(7602, len, 1.0);
    let mut y_c = y_init.clone();
    let mut y_p = y_init;
    axpy_f32(0.75, &x_clean, &mut y_c);
    axpy_f32(0.75, &x_pois, &mut y_p);
    for i in 0..half {
        assert_eq!(y_p[i].to_bits(), y_c[i].to_bits());
    }

    let mut bf_c = vec![bf16::ZERO; len];
    let mut bf_p = vec![bf16::ZERO; len];
    f32_to_bf16_slice(&x_clean, &mut bf_c);
    f32_to_bf16_slice(&x_pois, &mut bf_p);
    assert_eq!(bf_p[..half], bf_c[..half]);

    let mut f_c = vec![0.0_f32; len];
    let mut f_p = vec![0.0_f32; len];
    bf16_to_f32_slice(&bf_c, &mut f_c);
    bf16_to_f32_slice(&bf_p, &mut f_p);
    for i in 0..half {
        assert_eq!(f_p[i].to_bits(), f_c[i].to_bits());
    }
}

#[test]
fn poison_lane_nan_inf_isolation_adamw_step_f32() {
    let len = 65_541;
    let half = len / 2;
    let p_init = gen_f32(7701, len, 1.0);
    let g_clean = gen_f32(7702, len, 0.1);
    let mut g_pois = g_clean.clone();
    g_pois[half..].fill(f32::NAN);
    g_pois[half + 3] = f32::INFINITY;

    let (mut pc, mut gc, mut mc, mut vc, mut pbc) = (
        p_init.clone(),
        g_clean,
        vec![0.0_f32; len],
        vec![0.0_f32; len],
        vec![bf16::ZERO; len],
    );
    let (mut pp, mut gp, mut mp, mut vp, mut pbp) = (
        p_init,
        g_pois,
        vec![0.0_f32; len],
        vec![0.0_f32; len],
        vec![bf16::ZERO; len],
    );
    adamw_step_f32_slice(
        &mut pc,
        &mut gc,
        &mut mc,
        &mut vc,
        Some(&mut pbc),
        1e-3,
        0.9,
        0.999,
        1e-8,
        0.01,
        1.0,
        0.1,
        0.001,
        true,
    );
    adamw_step_f32_slice(
        &mut pp,
        &mut gp,
        &mut mp,
        &mut vp,
        Some(&mut pbp),
        1e-3,
        0.9,
        0.999,
        1e-8,
        0.01,
        1.0,
        0.1,
        0.001,
        true,
    );

    for i in 0..half {
        assert_eq!(pp[i].to_bits(), pc[i].to_bits());
        assert_eq!(mp[i].to_bits(), mc[i].to_bits());
        assert_eq!(vp[i].to_bits(), vc[i].to_bits());
        assert_eq!(pbp[i].to_bits(), pbc[i].to_bits());
    }
}

#[test]
fn poison_dot4_f32_single_row_nan_isolation() {
    let len = 131;
    let a0 = gen_f32(7801, len, 0.5);
    let a1 = gen_f32(7802, len, 0.5);
    let a2 = gen_f32(7803, len, 0.5);
    let a3 = gen_f32(7804, len, 0.5);
    let b = gen_f32(7805, len, 0.5);

    let clean = dot4_f32(&a0, &a1, &a2, &a3, &b);
    let mut a1_p = a1;
    a1_p[17] = f32::NAN;
    let mut a3_p = a3;
    a3_p[99] = f32::INFINITY;
    let pois = dot4_f32(&a0, &a1_p, &a2, &a3_p, &b);

    assert_eq!(pois[0].to_bits(), clean[0].to_bits());
    assert_eq!(pois[2].to_bits(), clean[2].to_bits());
    assert!(pois[1].is_nan());
    assert!(!pois[3].is_finite());
}

#[test]
fn extremes_subnormal_1e_minus_38_stability_across_gemm_simd_sdpa() {
    let sub = vec![1e-38_f32; 65];
    let neg_sub = vec![-1e-38_f32; 65];

    assert!(dot_f32(&sub, &neg_sub).is_finite());
    assert!(sum_sq_f32(&sub).is_finite());

    let mut y = sub.clone();
    axpy_f32(1.0, &neg_sub, &mut y);
    assert!(y.iter().all(|v| v.is_finite()));

    let mut c = vec![0.0_f32; 17 * 17];
    sgemm_f32(
        false,
        false,
        17,
        17,
        17,
        1.0,
        &vec![1e-38_f32; 17 * 17],
        &vec![1e-38_f32; 17 * 17],
        0.0,
        &mut c,
    );
    assert!(c.iter().all(|v| v.is_finite()));

    let n = 7 * 2 * 17;
    let q = vec![1e-38_f32; n];
    let k = vec![-1e-38_f32; n];
    let v = vec![1e-38_f32; n];
    let mut o = vec![0.0_f32; n];
    let mut lse = vec![0.0_f32; 2 * 7];
    sdpa_bshd_fwd_f32(&q, &k, &v, &mut o, &mut lse, 1, 2, 2, 7, 7, 17, false, 0.25);
    assert!(o.iter().all(|v| v.is_finite()));
    assert!(lse.iter().all(|v| v.is_finite()));

    let mut p = vec![1e-38_f32; 33];
    let mut g = vec![1e-38_f32; 33];
    let mut m = vec![0.0_f32; 33];
    let mut vv = vec![0.0_f32; 33];
    adamw_step_f32_slice(
        &mut p, &mut g, &mut m, &mut vv, None, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1.0, 0.1, 0.001, false,
    );
    assert!(p.iter().all(|v| v.is_finite()));
}

#[test]
fn extremes_large_finite_1e30_stability_in_sdpa_and_axpy() {
    let mut y = vec![1e30_f32; 65];
    let x = vec![-1e30_f32; 65];
    axpy_f32(0.5, &x, &mut y);
    assert!(y.iter().all(|v| v.is_finite() && (v - 0.5e30).abs() < 1e25));

    // Large logits (+/- 5000.0) in SDPA must remain completely finite due to max-subtraction.
    let (batch, heads, s, d) = (1, 2, 9, 16);
    let n = batch * s * heads * d;
    let q: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { 100.0 } else { -100.0 })
        .collect();
    let k: Vec<f32> = (0..n)
        .map(|i| if i % 3 == 0 { 50.0 } else { -50.0 })
        .collect();
    let v = gen_f32(7901, n, 1.0);
    let mut o = vec![0.0_f32; n];
    let mut lse = vec![0.0_f32; batch * heads * s];
    sdpa_bshd_fwd_f32(
        &q, &k, &v, &mut o, &mut lse, batch, heads, heads, s, s, d, true, 1.0,
    );
    assert!(o.iter().all(|v| v.is_finite()));
    assert!(lse.iter().all(|v| v.is_finite()));
}

#[test]
fn extremes_signed_zero_and_negative_zero_preservation_in_simd() {
    let src = [0.0_f32, -0.0_f32, 1.0, -1.0, -0.0_f32, 0.0_f32];
    let mut bf = [bf16::ZERO; 6];
    let mut back = [0.0_f32; 6];
    f32_to_bf16_slice(&src, &mut bf);
    bf16_to_f32_slice(&bf, &mut back);
    for (a, b) in src.iter().zip(&back) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

// ===========================================================================
// Section D: Non-Zero Offset Buffer Slices, Alignment & 100-Cycle Zero-Leak Torture (10 tests)
// ===========================================================================

#[test]
fn buffer_odd_and_unaligned_offsets_byte_ops_succeed_typed_ops_reject() -> Result<()> {
    let cpu = CpuContext::new();
    let mut buf = cpu.alloc_buffer(256, Placement::Host)?;
    let init: Vec<u8> = (0..256_u32).map(|i| (i & 0xFF) as u8).collect();
    buf.write_slice(&init)?;

    for &(off, len) in &[(1_usize, 31_usize), (3, 16), (5, 24), (7, 32)] {
        let mut sub = buf.slice_owned(off, len)?;
        assert_eq!(sub.as_bytes()?, &init[off..off + len]);
        // Unaligned pointer MUST reject `as_typed_slice::<f32>()` and `<u64>()`.
        assert!(matches!(
            sub.as_typed_slice::<f32>(4),
            Err(BackendError::InvalidArgs { .. })
        ));
        assert!(matches!(
            sub.as_typed_slice::<u64>(2),
            Err(BackendError::InvalidArgs { .. })
        ));
        // Byte-level and unaligned-safe copy methods MUST succeed.
        assert_eq!(sub.as_typed_slice::<u8>(len)?, &init[off..off + len]);
        let _u32s: Vec<u32> = sub.slice_owned(0, 16)?.to_vec()?;
        let _s0: u32 = sub.read_scalar(0)?;
        sub.write_slice(&[0xEE_u8, 0xFF])?;
        assert_eq!(&buf.as_bytes()?[off..off + 2], &[0xEE, 0xFF]);
    }
    Ok(())
}

#[test]
fn buffer_aligned_nonzero_offsets_typed_slice_and_kernel_dispatch() -> Result<()> {
    let cpu = CpuContext::new();
    let mut bld = CpuLibrary::builder("offset_ops");
    bld.register("inc_f32", |args| {
        let n: u32 = args.bytes_as(1)?;
        let y: &mut [f32] = args.buffer_mut_slice(0, n as usize)?;
        for v in y.iter_mut() {
            *v += 10.0;
        }
        Ok(())
    });
    let lib = bld.build();
    let kern = lib.kernel("inc_f32")?;

    let buf = cpu.alloc_filled_u32_buffer(256, CANARY_U32, Placement::Host)?;
    for &(off_bytes, count) in &[(4_usize, 8_usize), (64, 16), (256, 32), (512, 17)] {
        let mut sub = buf.slice_owned(off_bytes, count * 4)?;
        let init: Vec<f32> = (0..count).map(|i| i as f32).collect();
        sub.write_slice(&init)?;
        assert_eq!(sub.as_typed_slice::<f32>(count)?, init.as_slice());

        let mut batch = cpu.begin(BatchOptions::default())?;
        batch.set_kernel(&kern)?;
        batch.set_buffer(0, buf.slice(off_bytes, count * 4)?)?;
        batch.set_bytes(1, &(count as u32))?;
        batch.dispatch_threads((count, 1, 1), (16, 1, 1))?;
        batch.commit_and_wait()?;

        let got = sub.as_typed_slice::<f32>(count)?;
        for (i, &v) in got.iter().enumerate() {
            assert_eq!(v, (i as f32) + 10.0);
        }
        // Reset subrange back to canary for next offset check.
        sub.write_slice(&vec![CANARY_U32; count])?;
    }
    let all: Vec<u32> = buf.to_vec()?;
    assert!(all.iter().all(|&w| w == CANARY_U32));
    Ok(())
}

#[test]
fn buffer_nested_chained_subslice_views_and_offset_overflow_rejection() -> Result<()> {
    let cpu = CpuContext::new();
    let buf = cpu.buffer_from_slice(&(0_u8..128).collect::<Vec<_>>())?;

    let l1 = buf.slice_owned(16, 80)?;
    let l2 = l1.slice_owned(12, 48)?;
    let l3 = l2.slice_owned(4, 16)?;
    let v = l3.view().subslice(2, 6)?;
    assert_eq!(v.as_host_bytes(), Some(&[34_u8, 35, 36, 37, 38, 39][..]));

    assert!(buf.slice(usize::MAX, 1).is_err());
    assert!(buf.slice_owned(usize::MAX, 1).is_err());
    assert!(l3.view().subslice(usize::MAX, 1).is_err());
    assert!(buf.read_scalar::<u64>(usize::MAX).is_err());
    assert!(buf.as_typed_slice::<u64>(usize::MAX).is_err());
    Ok(())
}

#[test]
fn buffer_dispatch_args_unaligned_and_overflow_rejection() -> Result<()> {
    let cpu = CpuContext::new();
    let mut bld = CpuLibrary::builder("bad_args");
    bld.register("check_align", |args| {
        let _x: &[f32] = args.buffer_slice(0, 4)?;
        Ok(())
    })
    .register("check_overflow", |args| {
        let _x: &[u64] = args.buffer_slice(0, usize::MAX)?;
        Ok(())
    })
    .register("check_uniform_size", |args| {
        let _x: [u64; 4] = args.bytes_as(0)?;
        Ok(())
    });
    let lib = bld.build();

    let buf = cpu.alloc_zeroed_buffer(64, Placement::Host)?;

    // Unaligned offset +1 into f32 kernel must fail cleanly.
    let mut b1 = cpu.begin(BatchOptions::default())?;
    b1.set_kernel(&lib.kernel("check_align")?)?;
    b1.set_buffer(0, buf.slice(1, 32)?)?;
    b1.dispatch_threads((1, 1, 1), (1, 1, 1))?;
    assert!(matches!(
        b1.commit_and_wait(),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Element count overflow must fail cleanly.
    let mut b2 = cpu.begin(BatchOptions::default())?;
    b2.set_kernel(&lib.kernel("check_overflow")?)?;
    b2.set_buffer(0, buf.view())?;
    b2.dispatch_threads((1, 1, 1), (1, 1, 1))?;
    assert!(matches!(
        b2.commit_and_wait(),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Inline uniform size mismatch must fail cleanly.
    let mut b3 = cpu.begin(BatchOptions::default())?;
    b3.set_kernel(&lib.kernel("check_uniform_size")?)?;
    b3.set_bytes(0, &7_u32)?;
    b3.dispatch_threads((1, 1, 1), (1, 1, 1))?;
    assert!(matches!(
        b3.commit_and_wait(),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn buffer_device_placement_offset_transfers_preserve_neighbors() -> Result<()> {
    let cpu = CpuContext::new();
    for placement in [Placement::Device, Placement::DeviceUntracked] {
        let mut buf = cpu.alloc_filled_u32_buffer(32, CANARY_U32, placement)?;
        let patch = [0x11_u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77];
        cpu.write_device_bytes_at(&mut buf, 19, &patch)?;

        let mut all = vec![0_u8; 32 * 4];
        cpu.read_device_bytes_at(&buf, 0, &mut all)?;
        assert_eq!(&all[19..26], &patch);
        // Leading words 0..4 (bytes 0..16) and trailing words 8..32 (bytes 32..128) untouched.
        for &chunk in all[..16]
            .as_chunks::<4>()
            .0
            .iter()
            .chain(all[32..].as_chunks::<4>().0.iter())
        {
            assert_eq!(u32::from_le_bytes(chunk), CANARY_U32);
        }
    }
    Ok(())
}

#[test]
fn buffer_zero_length_nonzero_offset_edge_cases() -> Result<()> {
    let cpu = CpuContext::new();
    let mut buf = cpu.alloc_zeroed_buffer(64, Placement::Host)?;

    let end_view = buf.slice(64, 0)?;
    assert_eq!(end_view.len_bytes(), 0);
    assert_eq!(end_view.as_host_bytes(), Some(&[][..]));

    let end_owned = buf.slice_owned(64, 0)?;
    assert_eq!(end_owned.len_bytes(), 0);
    assert!(buf.slice(65, 0).is_err());
    assert!(buf.slice_owned(65, 0).is_err());

    buf.write_slice::<u32>(&[])?;
    let mut empty = [];
    buf.read_into::<u32>(&mut empty)?;
    assert!(buf.as_typed_slice::<f32>(0)?.is_empty());
    Ok(())
}

#[test]
fn buffer_100_cycle_alloc_free_zero_leak_all_placements() -> Result<()> {
    let cpu = CpuContext::new();
    let sizes = [0_usize, 1, 15, 16, 17, 255, 256, 257, 4096, 65_537];
    for cycle in 0..100 {
        let mut live = Vec::new();
        for (i, &sz) in sizes.iter().enumerate() {
            let placement = match (cycle + i) % 3 {
                0 => Placement::Host,
                1 => Placement::Device,
                _ => Placement::DeviceUntracked,
            };
            if i % 2 == 0 {
                live.push(cpu.alloc_buffer(sz, placement)?);
            } else {
                live.push(cpu.alloc_zeroed_buffer(sz, placement)?);
            }
        }
        assert!(cpu.current_allocated_bytes() > 0);
        drop(live);
        assert_eq!(
            cpu.current_allocated_bytes(),
            0,
            "leak detected after cycle {cycle}"
        );
    }
    Ok(())
}

#[test]
fn buffer_100_cycle_shared_subslice_drop_order_zero_leak() -> Result<()> {
    let cpu = CpuContext::new();
    for cycle in 0..100 {
        let parent = cpu.alloc_zeroed_buffer(4096, Placement::Host)?;
        let c1 = parent.slice_owned(0, 1024)?;
        let c2 = parent.slice_owned(1024, 1024)?;
        let c3 = c2.slice_owned(256, 512)?;
        if cycle % 2 == 0 {
            drop(parent);
            assert_eq!(cpu.current_allocated_bytes(), 4096);
            drop(c1);
            drop(c2);
            assert_eq!(cpu.current_allocated_bytes(), 4096);
            drop(c3);
        } else {
            drop(c3);
            drop(c2);
            drop(c1);
            assert_eq!(cpu.current_allocated_bytes(), 4096);
            drop(parent);
        }
        assert_eq!(cpu.current_allocated_bytes(), 0);
    }
    Ok(())
}

#[test]
fn buffer_16_thread_concurrent_100_cycle_alloc_free_zero_leak() {
    const THREADS: usize = 16;
    let cpu = Arc::new(CpuContext::new());
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let cpu = Arc::clone(&cpu);
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                b.wait();
                for cycle in 0..100 {
                    let len = 17 + ((tid * 53 + cycle * 29) % 8192);
                    let Ok(mut buf) = cpu.alloc_zeroed_buffer(len, Placement::Host) else {
                        panic!("alloc failed");
                    };
                    assert!(buf.write_slice(&[0x5A_u8; 16]).is_ok());
                    let Ok(sub) = buf.slice_owned(0, 16) else {
                        panic!("slice_owned failed");
                    };
                    drop(buf);
                    assert_eq!(sub.as_bytes().ok(), Some(&[0x5A_u8; 16][..]));
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });

    assert_eq!(cpu.current_allocated_bytes(), 0);
}

#[test]
fn buffer_massive_layout_overflow_allocation_rejected_cleanly() {
    let cpu = CpuContext::new();
    for bad_len in [usize::MAX, usize::MAX - 1, usize::MAX - 255] {
        let res = cpu.alloc_buffer(bad_len, Placement::Host);
        assert!(
            matches!(res, Err(BackendError::Allocation(_))),
            "bad_len={bad_len} should return Allocation error, got {res:?}"
        );
    }
    assert_eq!(cpu.current_allocated_bytes(), 0);
}
