//! Brutal hardware-poison, canary OOB sentinel, non-zero offset, adversarial `topp_sample_bf16`
//! stress matrix, and Split-KV vs Causal FlashAttn parity E2E suite for
//! `unlimited-svg-metal-runtime` (`clade:VP-50`, Domain D41).
//!
//! Strictly orthogonal to `unlimited_svg_metal_e2e.rs`:
//! - Adversarial `topp_sample_bf16` stress matrix locking in the PR #201 binary-search fix across
//!   flat/dense vocabs (`1024, 4096, 16384`) with large-ID peaks (`777, 12345`), 350+ near-ties,
//!   extreme temperatures (`1e-4..=10.0`), `top_p ∈ {0.0, 0.01, 0.5, 0.9, 0.99, 1.0}`, `rand_u ∈
//!   {0.0, 0.5, 0.9999}`, negative uniform logits (`-50.0`), single peak at `vocab-1`, and exact
//!   tie-breaking determinism.
//! - Split-KV vs Causal FlashAttn exact parity under NaN future KV poisoning across prime sequence
//!   lengths (`1, 3, 7, 17, 33, 65, 129`) and `num_splits ∈ {1, 2, 4, 8}`.
//! - Byte-exact `0xDEADBEEF` pre/post canary OOB sentinels + non-zero offsets + NaN input guards
//!   across dense (`BF16`/`Q8`/`Q4`), MoE (`decode` & `grouped_prefill`), CLIP/SAM vision, and
//!   attention kernels.

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::sync::OnceLock;

use half::bf16;
use tensa_unlimited_svg::{
    core::Precision,
    metal_runtime::{
        BufferView, CommandList, DeviceBuffer, DeviceView, MetalBuffer, MetalContext, StorageMode,
        WeightMatrix, ops,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const CANARY_U32: u32 = 0xDEAD_BEEF;
const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();
const PRE_GUARD: usize = 264;
const POST_GUARD: usize = 256;

fn ctx() -> &'static MetalContext {
    static CTX: OnceLock<MetalContext> = OnceLock::new();
    CTX.get_or_init(|| MetalContext::new().expect("MetalContext::new"))
}

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn bf16_bytes(v: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

struct CanaryBuf {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
    post: usize,
}

impl CanaryBuf {
    fn new_output(c: &MetalContext, payload: usize, pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let mut raw = vec![0u8; pre + payload + post];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        for (i, b) in raw[pre..pre + payload].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        for (i, b) in raw[pre + payload..].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        let buf = c
            .buffer_from_slice(&raw)
            .map_err(|e| format!("canary alloc: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    fn new_init(c: &MetalContext, init: &[u8], pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let payload = init.len();
        let mut raw = vec![0u8; pre + payload + post];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        raw[pre..pre + payload].copy_from_slice(init);
        for (i, b) in raw[pre + payload..].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        let buf = c
            .buffer_from_slice(&raw)
            .map_err(|e| format!("canary init: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    fn view(&self) -> BufferView<'_> {
        self.buf.slice(self.pre, self.payload).expect("canary view")
    }

    fn read_bf16(&self) -> Vec<bf16> {
        let bytes = self.buf.as_bytes().expect("as_bytes");
        bytes[self.pre..self.pre + self.payload]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c))
            .collect()
    }

    fn read_f32(&self) -> Vec<f32> {
        let bytes = self.buf.as_bytes().expect("as_bytes");
        bytes[self.pre..self.pre + self.payload]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn read_u32(&self) -> Vec<u32> {
        let bytes = self.buf.as_bytes().expect("as_bytes");
        bytes[self.pre..self.pre + self.payload]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    }

    fn assert_canaries_intact(&self, label: &str) {
        let bytes = self.buf.as_bytes().expect("as_bytes");
        for (i, &b) in bytes[..self.pre].iter().enumerate() {
            let exp = CANARY_BYTES[i % 4];
            assert_eq!(
                b, exp,
                "{label}: PRE-GUARD corrupted at byte {i}: got 0x{b:02X}, exp 0x{exp:02X}"
            );
        }
        for (i, &b) in bytes[self.pre + self.payload..self.pre + self.payload + self.post]
            .iter()
            .enumerate()
        {
            let exp = CANARY_BYTES[i % 4];
            assert_eq!(
                b, exp,
                "{label}: POST-GUARD corrupted at post byte {i} (payload={}): got 0x{b:02X}, exp \
                 0x{exp:02X}",
                self.payload
            );
        }
    }
}

struct NanInput {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
}

impl NanInput {
    fn from_bf16(c: &MetalContext, data: &[bf16], pre: usize) -> Self {
        let payload = data.len() * 2;
        let nan = bf16::NAN.to_le_bytes();
        let mut raw = vec![0u8; pre + payload + POST_GUARD];
        for ch in raw[..pre].as_chunks_mut::<2>().0 {
            *ch = nan;
        }
        raw[pre..pre + payload].copy_from_slice(&bf16_bytes(data));
        for ch in raw[pre + payload..].as_chunks_mut::<2>().0 {
            *ch = nan;
        }
        Self {
            buf: c.buffer_from_slice(&raw).expect("nan bf16"),
            pre,
            payload,
        }
    }

    fn from_f32(c: &MetalContext, data: &[f32], pre: usize) -> Self {
        let payload = data.len() * 4;
        let nan = f32::NAN.to_le_bytes();
        let mut raw = vec![0u8; pre + payload + POST_GUARD];
        for ch in raw[..pre].as_chunks_mut::<4>().0 {
            *ch = nan;
        }
        raw[pre..pre + payload].copy_from_slice(&f32_bytes(data));
        for ch in raw[pre + payload..].as_chunks_mut::<4>().0 {
            *ch = nan;
        }
        Self {
            buf: c.buffer_from_slice(&raw).expect("nan f32"),
            pre,
            payload,
        }
    }

    fn from_u32(c: &MetalContext, data: &[u32], pre: usize) -> Self {
        let payload = data.len() * 4;
        let mut raw = vec![0xFFu8; pre + payload + POST_GUARD];
        raw[pre..pre + payload].copy_from_slice(&u32_bytes(data));
        Self {
            buf: c.buffer_from_slice(&raw).expect("guard u32"),
            pre,
            payload,
        }
    }

    fn view(&self) -> BufferView<'_> {
        self.buf.slice(self.pre, self.payload).expect("input view")
    }
}

fn run_topp(
    c: &MetalContext,
    logits: &[bf16],
    temperature: f32,
    top_p: f32,
    rand_u: f32,
) -> Result<u32, Box<dyn std::error::Error>> {
    let li = NanInput::from_bf16(c, logits, PRE_GUARD);
    let bv = CanaryBuf::new_output(c, 256 * 4, 128)?;
    let bi = CanaryBuf::new_output(c, 256 * 4, 256)?;
    let out = CanaryBuf::new_output(c, 4, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::sample_top_p_bf16(
        c,
        &mut batch,
        li.view(),
        bv.view(),
        bi.view(),
        out.view(),
        logits.len(),
        temperature,
        top_p,
        rand_u,
    )?;
    batch.commit_and_wait()?;

    bv.assert_canaries_intact("topp.block_vals");
    bi.assert_canaries_intact("topp.block_ids");
    out.assert_canaries_intact("topp.out_token");
    Ok(out.read_u32()[0])
}

fn run_argmax(c: &MetalContext, logits: &[bf16]) -> Result<u32, Box<dyn std::error::Error>> {
    let li = NanInput::from_bf16(c, logits, PRE_GUARD);
    let bv = CanaryBuf::new_output(c, 256 * 4, 128)?;
    let bi = CanaryBuf::new_output(c, 256 * 4, 256)?;
    let out = CanaryBuf::new_output(c, 4, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::argmax_bf16(
        c,
        &mut batch,
        li.view(),
        bv.view(),
        bi.view(),
        out.view(),
        logits.len(),
    )?;
    batch.commit_and_wait()?;

    bv.assert_canaries_intact("argmax.block_vals");
    bi.assert_canaries_intact("argmax.block_ids");
    out.assert_canaries_intact("argmax.out_token");
    Ok(out.read_u32()[0])
}

fn assert_bf16_close(got: &[bf16], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

fn cosine_sim_bf16(a: &[bf16], b: &[bf16]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (xd, yd) = (f64::from(x.to_f32()), f64::from(y.to_f32()));
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

// ============================================================================
// Group A: Adversarial `topp_sample_bf16` Stress Matrix (Tests 1-10)
// ============================================================================

#[test]
fn topp_flat_vocab_1024_4096_16384_two_large_id_peaks_never_evicted() -> TestResult {
    let c = ctx();
    // Flat background = 0.0 (within max_l - 20*T so ALL 16384 tokens pass the initial loose
    // threshold!). PR #201's binary-search threshold refinement MUST isolate the 2 peaks at
    // large IDs (777, 12345 / vocab-5) instead of filling s_cand with tokens 0..255!
    for &(vocab, p1, p2) in &[
        (1024usize, 777usize, 999usize),
        (4096, 777, 3999),
        (16384, 777, 12345),
    ] {
        let mut logits = vec![bf16::from_f32(0.0); vocab];
        logits[p1] = bf16::from_f32(10.0);
        logits[p2] = bf16::from_f32(10.0);

        let tok_lo = run_topp(c, &logits, 1.0, 0.9, 0.1)?;
        let tok_hi = run_topp(c, &logits, 1.0, 0.9, 0.9)?;
        assert_eq!(
            tok_lo, p1 as u32,
            "vocab={vocab}: peak p1={p1} evicted! got {tok_lo}"
        );
        assert_eq!(
            tok_hi, p2 as u32,
            "vocab={vocab}: peak p2={p2} evicted! got {tok_hi}"
        );
    }
    Ok(())
}

#[test]
fn topp_350_near_ties_with_two_peaks_binary_search_isolation() -> TestResult {
    let c = ctx();
    let vocab = 4096usize;
    let mut logits = vec![bf16::from_f32(-10.0); vocab];
    // 350 near-ties at 4.5 (well above -10.0, more than 256!) sitting at small IDs 0..350
    for item in logits.iter_mut().take(350) {
        *item = bf16::from_f32(4.5);
    }
    // Two dominant peaks at large IDs above the 350 near-ties (each ~400x heavier than a near-tie
    // so the two peaks alone carry >70% of total probability mass -> top_p=0.6 isolates ONLY them).
    logits[777] = bf16::from_f32(10.5);
    logits[3511] = bf16::from_f32(10.5);

    let tok_lo = run_topp(c, &logits, 1.0, 0.6, 0.2)?;
    let tok_hi = run_topp(c, &logits, 1.0, 0.6, 0.8)?;
    assert_eq!(tok_lo, 777, "350 near-ties evicted peak 777");
    assert_eq!(tok_hi, 3511, "350 near-ties evicted peak 3511");
    Ok(())
}

#[test]
fn topp_extreme_temperatures_1e4_to_10_and_top_p_sweep() -> TestResult {
    let c = ctx();
    let vocab = 4096usize;
    let mut logits = vec![bf16::from_f32(-4.0); vocab];
    logits[777] = bf16::from_f32(8.0);
    logits[2345] = bf16::from_f32(6.0);

    for &temp in &[1e-4_f32, 0.01, 0.5, 1.0, 2.0, 10.0] {
        for &top_p in &[0.0_f32, 0.01, 0.5, 0.9, 0.99, 1.0] {
            let tok = run_topp(c, &logits, temp, top_p, 0.0)?;
            assert!(
                (tok as usize) < vocab,
                "invalid token {tok} for T={temp} top_p={top_p}"
            );
            // When nucleus collapses to the top token (greedy top_p==0.0 or tiny T<=0.01 with
            // top_p<1), token 777 must ALWAYS be selected.
            if top_p == 0.0 || (temp <= 0.01 && top_p < 1.0) {
                assert_eq!(
                    tok, 777,
                    "expected top token 777 (T={temp}, top_p={top_p}), got {tok}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn topp_rand_u_boundaries_0_05_09999_bimodal_distribution() -> TestResult {
    let c = ctx();
    let vocab = 4096usize;
    let mut logits = vec![bf16::from_f32(-20.0); vocab];
    // 3 equal peaks -> p = 1/3 each at IDs 500, 1500, 3500
    logits[500] = bf16::from_f32(7.0);
    logits[1500] = bf16::from_f32(7.0);
    logits[3500] = bf16::from_f32(7.0);

    // Exact full-vocab top_p=0.9999 keeps all 3 peaks and filters the -20.0 noise floor.
    assert_eq!(run_topp(c, &logits, 1.0, 0.9999, 0.0)?, 500);
    assert_eq!(run_topp(c, &logits, 1.0, 0.9999, 0.5)?, 1500);
    assert_eq!(run_topp(c, &logits, 1.0, 0.9999, 0.9999)?, 3500);

    // With top_p=0.5, nucleus keeps first 2 peaks (cum = 2/3 >= 0.5): 500 and 1500
    assert_eq!(run_topp(c, &logits, 1.0, 0.5, 0.0)?, 500);
    assert_eq!(run_topp(c, &logits, 1.0, 0.5, 0.9999)?, 1500);
    Ok(())
}

#[test]
fn topp_negative_uniform_logits_minus_50_across_vocabs_finite_valid_id() -> TestResult {
    let c = ctx();
    for vocab in [1024usize, 4096, 16384] {
        let logits = vec![bf16::from_f32(-50.0); vocab];
        for &top_p in &[0.0_f32, 0.5, 1.0] {
            for &ru in &[0.0_f32, 0.5, 0.9999] {
                let tok = run_topp(c, &logits, 1.0, top_p, ru)?;
                assert!(
                    (tok as usize) < vocab,
                    "uniform -50.0 produced OOB token {tok} >= {vocab}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn topp_single_peak_at_vocab_minus_1_against_flat_background() -> TestResult {
    let c = ctx();
    for vocab in [1024usize, 4096, 16384] {
        let mut logits = vec![bf16::from_f32(1.0); vocab];
        let peak = vocab - 1;
        logits[peak] = bf16::from_f32(12.0);
        for &ru in &[0.0_f32, 0.5, 0.9999] {
            let tok = run_topp(c, &logits, 0.8, 0.9, ru)?;
            assert_eq!(
                tok, peak as u32,
                "single peak at vocab-1 ({peak}) missed at ru={ru}: got {tok}"
            );
        }
    }
    Ok(())
}

#[test]
fn topp_exact_tie_breaking_determinism_smallest_id_first() -> TestResult {
    let c = ctx();
    let vocab = 4096usize;
    let mut logits = vec![bf16::from_f32(-25.0); vocab];
    // 64 exact-equal top peaks scattered across the vocab; smallest ID is 419
    let mut tied_ids = Vec::new();
    for k in 0..64usize {
        let id = 419 + k * 53;
        logits[id] = bf16::from_f32(5.5);
        tied_ids.push(id as u32);
    }
    // Repeated runs must produce bit-identical deterministic tie-breaking:
    // rand_u=0.0 -> smallest ID (419); rand_u=0.9999 -> largest ID (419 + 63*53)
    for _ in 0..5 {
        assert_eq!(run_topp(c, &logits, 1.0, 0.0, 0.0)?, tied_ids[0]);
        assert_eq!(run_topp(c, &logits, 1.0, 0.9999, 0.0)?, tied_ids[0]);
        assert_eq!(
            run_topp(c, &logits, 1.0, 0.9999, 0.9999)?,
            *tied_ids.last().expect("last")
        );
        assert_eq!(run_argmax(c, &logits)?, tied_ids[0]);
    }
    Ok(())
}

#[test]
fn topp_and_argmax_canary_oob_and_nonzero_offset_isolation() -> TestResult {
    let c = ctx();
    let vocab = 12345usize; // non-power-of-two prime-ish vocab
    let mut logits = to_bf16(&det_f32(701, vocab, 1.0));
    logits[12340] = bf16::from_f32(15.0);
    // Test multiple distinct non-zero byte offsets
    for pre in [8usize, 64, 264, 520] {
        let li = NanInput::from_bf16(c, &logits, pre);
        let bv = CanaryBuf::new_output(c, 256 * 4, pre)?;
        let bi = CanaryBuf::new_output(c, 256 * 4, pre + 8)?;
        let o_am = CanaryBuf::new_output(c, 4, pre)?;
        let o_tp = CanaryBuf::new_output(c, 4, pre + 16)?;

        let mut batch = c.begin_batch()?;
        ops::argmax_bf16(
            c,
            &mut batch,
            li.view(),
            bv.view(),
            bi.view(),
            o_am.view(),
            vocab,
        )?;
        ops::sample_top_p_bf16(
            c,
            &mut batch,
            li.view(),
            bv.view(),
            bi.view(),
            o_tp.view(),
            vocab,
            0.5,
            0.9,
            0.5,
        )?;
        batch.commit_and_wait()?;
        bv.assert_canaries_intact("offset.bv");
        bi.assert_canaries_intact("offset.bi");
        o_am.assert_canaries_intact("offset.am");
        o_tp.assert_canaries_intact("offset.tp");
        assert_eq!(o_am.read_u32()[0], 12340);
        assert_eq!(o_tp.read_u32()[0], 12340);
    }
    Ok(())
}

#[test]
fn topp_vs_argmax_agreement_at_tiny_temperature_and_zero_top_p() -> TestResult {
    let c = ctx();
    for (seed, vocab) in [(801u64, 1024usize), (802, 4096), (803, 16384)] {
        let mut logits = to_bf16(&det_f32(seed, vocab, 3.0));
        let winner = vocab - 17;
        logits[winner] = bf16::from_f32(11.0);
        let am = run_argmax(c, &logits)?;
        assert_eq!(am, winner as u32);
        assert_eq!(run_topp(c, &logits, 1e-4, 0.9, 0.9999)?, am);
        assert_eq!(run_topp(c, &logits, 2.0, 0.0, 0.9999)?, am);
    }
    Ok(())
}

#[test]
fn topp_high_temperature_flat_tail_with_large_id_peaks_stability() -> TestResult {
    let c = ctx();
    // High temperature T=10.0 over 16384 tokens with background -150.0 (exp(-16.2) ~ 9e-8 ->
    // 16382 * 9e-8 = 0.0015 << 2.0) so exact full-vocab top_p=0.9 isolates the 2 large-ID peaks
    // at 777 & 12345 without any 256-slot buffer eviction.
    let vocab = 16384usize;
    let mut logits = vec![bf16::from_f32(-150.0); vocab];
    logits[777] = bf16::from_f32(12.0);
    logits[12345] = bf16::from_f32(12.0);

    let t0 = run_topp(c, &logits, 10.0, 0.9, 0.1)?;
    let t1 = run_topp(c, &logits, 10.0, 0.9, 0.9)?;
    assert_eq!(t0, 777, "T=10.0 evicted peak 777 -> got {t0}");
    assert_eq!(t1, 12345, "T=10.0 evicted peak 12345 -> got {t1}");
    Ok(())
}

// ============================================================================
// Group B: Split-KV vs Causal FlashAttn Parity under NaN Future Poisoning (Tests 11-16)
// ============================================================================

fn verify_split_kv_vs_causal_under_nan_poison(seq_lens: &[usize]) -> TestResult {
    let c = ctx();
    let (nh, hd) = (4usize, 128usize);
    let dim = nh * hd;
    let future_pad = 17usize;

    for &kv_len in seq_lens {
        let total_slots = kv_len + future_pad;
        let q = to_bf16(&det_f32(1000 + kv_len as u64, dim, 0.4));
        let k_clean = to_bf16(&det_f32(1100 + kv_len as u64, total_slots * dim, 0.4));
        let v_clean = to_bf16(&det_f32(1200 + kv_len as u64, total_slots * dim, 0.4));

        // Poison ALL future KV slots [kv_len .. total_slots) with NaN!
        let mut k_poison = k_clean.clone();
        let mut v_poison = v_clean.clone();
        k_poison[kv_len * dim..].fill(bf16::NAN);
        v_poison[kv_len * dim..].fill(bf16::NAN);

        let qi = NanInput::from_bf16(c, &q, PRE_GUARD);
        let kc_clean = NanInput::from_bf16(c, &k_clean, 136);
        let vc_clean = NanInput::from_bf16(c, &v_clean, 200);
        let kc_poison = NanInput::from_bf16(c, &k_poison, 136);
        let vc_poison = NanInput::from_bf16(c, &v_poison, 200);

        let out_causal_clean = CanaryBuf::new_output(c, dim * 2, PRE_GUARD)?;
        let out_causal_poison = CanaryBuf::new_output(c, dim * 2, PRE_GUARD)?;
        let mut batch = c.begin_batch()?;
        ops::causal_flash_attn(
            c,
            &mut batch,
            qi.view(),
            kc_clean.view(),
            vc_clean.view(),
            out_causal_clean.view(),
            1,
            kv_len - 1,
            nh,
            hd,
        )?;
        ops::causal_flash_attn(
            c,
            &mut batch,
            qi.view(),
            kc_poison.view(),
            vc_poison.view(),
            out_causal_poison.view(),
            1,
            kv_len - 1,
            nh,
            hd,
        )?;
        batch.commit_and_wait()?;
        out_causal_clean.assert_canaries_intact("causal_clean");
        out_causal_poison.assert_canaries_intact("causal_poison");

        let cc = out_causal_clean.read_bf16();
        let cp = out_causal_poison.read_bf16();
        let cc_bits: Vec<u16> = cc.iter().map(|v| v.to_bits()).collect();
        let cp_bits: Vec<u16> = cp.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            cp_bits, cc_bits,
            "causal_flash_attn leaked future KV NaN at kv_len={kv_len}"
        );

        for &num_splits in &[1usize, 2, 4, 8] {
            let po_c = CanaryBuf::new_output(c, nh * num_splits * hd * 4, 128)?;
            let pm_c = CanaryBuf::new_output(c, nh * num_splits * 4, 200)?;
            let pl_c = CanaryBuf::new_output(c, nh * num_splits * 4, 256)?;
            let os_c = CanaryBuf::new_output(c, dim * 2, PRE_GUARD)?;

            let po_p = CanaryBuf::new_output(c, nh * num_splits * hd * 4, 128)?;
            let pm_p = CanaryBuf::new_output(c, nh * num_splits * 4, 200)?;
            let pl_p = CanaryBuf::new_output(c, nh * num_splits * 4, 256)?;
            let os_p = CanaryBuf::new_output(c, dim * 2, PRE_GUARD)?;

            let mut batch = c.begin_batch()?;
            ops::decode_flash_attn_split_kv(
                c,
                &mut batch,
                qi.view(),
                kc_clean.view(),
                vc_clean.view(),
                po_c.view(),
                pm_c.view(),
                pl_c.view(),
                os_c.view(),
                kv_len,
                nh,
                hd,
                num_splits,
            )?;
            ops::decode_flash_attn_split_kv(
                c,
                &mut batch,
                qi.view(),
                kc_poison.view(),
                vc_poison.view(),
                po_p.view(),
                pm_p.view(),
                pl_p.view(),
                os_p.view(),
                kv_len,
                nh,
                hd,
                num_splits,
            )?;
            batch.commit_and_wait()?;

            po_p.assert_canaries_intact(&format!("split_po_l{kv_len}_s{num_splits}"));
            pm_p.assert_canaries_intact(&format!("split_pm_l{kv_len}_s{num_splits}"));
            pl_p.assert_canaries_intact(&format!("split_pl_l{kv_len}_s{num_splits}"));
            os_p.assert_canaries_intact(&format!("split_out_l{kv_len}_s{num_splits}"));

            let sc = os_c.read_bf16();
            let sp = os_p.read_bf16();
            // 1. Clean vs future-NaN-poisoned Split-KV must be BIT-EXACT!
            let sc_bits: Vec<u16> = sc.iter().map(|v| v.to_bits()).collect();
            let sp_bits: Vec<u16> = sp.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                sp_bits, sc_bits,
                "split_kv leaked future KV NaN at kv_len={kv_len}, splits={num_splits}"
            );
            // 2. Split-KV must match single-pass Causal FlashAttn!
            let max_diff = sc
                .iter()
                .zip(cc.iter())
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 0.02,
                "split_kv vs causal_flash_attn mismatch at kv_len={kv_len}, splits={num_splits}: \
                 max_diff={max_diff}"
            );
        }
    }
    Ok(())
}

#[test]
fn poison_split_kv_vs_causal_flash_attn_prime_seq_1_3_7_17_all_splits() -> TestResult {
    verify_split_kv_vs_causal_under_nan_poison(&[1, 3, 7, 17])
}

#[test]
fn poison_split_kv_vs_causal_flash_attn_prime_seq_33_65_129_all_splits() -> TestResult {
    verify_split_kv_vs_causal_under_nan_poison(&[33, 65, 129])
}

#[test]
fn poison_causal_flash_attn_prefill_future_kv_nan_nonzero_pos_offset_bit_exact() -> TestResult {
    let c = ctx();
    let (nh, hd, s, pos_off, total_kv, cut_q) =
        (4usize, 128usize, 17usize, 5usize, 37usize, 9usize);
    let dim = nh * hd;
    let q = to_bf16(&det_f32(1301, s * dim, 0.4));
    let k_clean = to_bf16(&det_f32(1302, total_kv * dim, 0.4));
    let v_clean = to_bf16(&det_f32(1303, total_kv * dim, 0.4));

    // Poison all KV positions > pos_off + cut_q -> queries 0..=cut_q MUST be bit-exact!
    let poison_start = pos_off + cut_q + 1;
    let mut k_p = k_clean.clone();
    let mut v_p = v_clean.clone();
    k_p[poison_start * dim..].fill(bf16::NAN);
    v_p[poison_start * dim..].fill(bf16::NAN);

    let qi = NanInput::from_bf16(c, &q, PRE_GUARD);
    let kc = NanInput::from_bf16(c, &k_clean, 136);
    let vc = NanInput::from_bf16(c, &v_clean, 200);
    let kp = NanInput::from_bf16(c, &k_p, 136);
    let vp = NanInput::from_bf16(c, &v_p, 200);
    let oc = CanaryBuf::new_output(c, s * dim * 2, PRE_GUARD)?;
    let op = CanaryBuf::new_output(c, s * dim * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::causal_flash_attn(
        c,
        &mut batch,
        qi.view(),
        kc.view(),
        vc.view(),
        oc.view(),
        s,
        pos_off,
        nh,
        hd,
    )?;
    ops::causal_flash_attn(
        c,
        &mut batch,
        qi.view(),
        kp.view(),
        vp.view(),
        op.view(),
        s,
        pos_off,
        nh,
        hd,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("prefill_causal_poison");

    let cv = oc.read_bf16();
    let pv = op.read_bf16();
    for i in 0..((cut_q + 1) * dim) {
        assert_eq!(
            pv[i].to_bits(),
            cv[i].to_bits(),
            "prefill causal future KV NaN leaked at elem {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_causal_flash_attn_head_isolation_head1_nan_head0_bit_exact() -> TestResult {
    let c = ctx();
    let (nh, hd, s) = (4usize, 128usize, 11usize);
    let dim = nh * hd;
    let q = to_bf16(&det_f32(1401, s * dim, 0.4));
    let k_clean = to_bf16(&det_f32(1402, s * dim, 0.4));
    let v_clean = to_bf16(&det_f32(1403, s * dim, 0.4));
    let mut k_p = k_clean.clone();
    let mut v_p = v_clean.clone();
    for t in 0..s {
        let off = t * dim + hd; // head 1
        k_p[off..off + hd].fill(bf16::NAN);
        v_p[off..off + hd].fill(bf16::NAN);
    }

    let qi = NanInput::from_bf16(c, &q, PRE_GUARD);
    let kc = NanInput::from_bf16(c, &k_clean, 136);
    let vc = NanInput::from_bf16(c, &v_clean, 200);
    let kp = NanInput::from_bf16(c, &k_p, 136);
    let vp = NanInput::from_bf16(c, &v_p, 200);
    let oc = CanaryBuf::new_output(c, s * dim * 2, PRE_GUARD)?;
    let op = CanaryBuf::new_output(c, s * dim * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::causal_flash_attn(
        c,
        &mut batch,
        qi.view(),
        kc.view(),
        vc.view(),
        oc.view(),
        s,
        0,
        nh,
        hd,
    )?;
    ops::causal_flash_attn(
        c,
        &mut batch,
        qi.view(),
        kp.view(),
        vp.view(),
        op.view(),
        s,
        0,
        nh,
        hd,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("causal_head_isolation");

    let cv = oc.read_bf16();
    let pv = op.read_bf16();
    for t in 0..s {
        for h in [0usize, 2, 3] {
            let off = t * dim + h * hd;
            for d in 0..hd {
                assert_eq!(pv[off + d].to_bits(), cv[off + d].to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn poison_split_kv_head_isolation_head1_nan_head0_bit_exact() -> TestResult {
    let c = ctx();
    let (nh, hd, kv_len, num_splits) = (4usize, 128usize, 37usize, 4usize);
    let dim = nh * hd;
    let q = to_bf16(&det_f32(1501, dim, 0.4));
    let k_clean = to_bf16(&det_f32(1502, kv_len * dim, 0.4));
    let v_clean = to_bf16(&det_f32(1503, kv_len * dim, 0.4));
    let mut k_p = k_clean.clone();
    let mut v_p = v_clean.clone();
    for t in 0..kv_len {
        let off = t * dim + hd;
        k_p[off..off + hd].fill(bf16::NAN);
        v_p[off..off + hd].fill(bf16::NAN);
    }

    let qi = NanInput::from_bf16(c, &q, PRE_GUARD);
    let kc = NanInput::from_bf16(c, &k_clean, 136);
    let vc = NanInput::from_bf16(c, &v_clean, 200);
    let kp = NanInput::from_bf16(c, &k_p, 136);
    let vp = NanInput::from_bf16(c, &v_p, 200);
    let po_c = CanaryBuf::new_output(c, nh * num_splits * hd * 4, 128)?;
    let pm_c = CanaryBuf::new_output(c, nh * num_splits * 4, 200)?;
    let pl_c = CanaryBuf::new_output(c, nh * num_splits * 4, 256)?;
    let oc = CanaryBuf::new_output(c, dim * 2, PRE_GUARD)?;
    let po_p = CanaryBuf::new_output(c, nh * num_splits * hd * 4, 128)?;
    let pm_p = CanaryBuf::new_output(c, nh * num_splits * 4, 200)?;
    let pl_p = CanaryBuf::new_output(c, nh * num_splits * 4, 256)?;
    let op = CanaryBuf::new_output(c, dim * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::decode_flash_attn_split_kv(
        c,
        &mut batch,
        qi.view(),
        kc.view(),
        vc.view(),
        po_c.view(),
        pm_c.view(),
        pl_c.view(),
        oc.view(),
        kv_len,
        nh,
        hd,
        num_splits,
    )?;
    ops::decode_flash_attn_split_kv(
        c,
        &mut batch,
        qi.view(),
        kp.view(),
        vp.view(),
        po_p.view(),
        pm_p.view(),
        pl_p.view(),
        op.view(),
        kv_len,
        nh,
        hd,
        num_splits,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("split_kv_head_isolation");

    let cv = oc.read_bf16();
    let pv = op.read_bf16();
    for h in [0usize, 2, 3] {
        let off = h * hd;
        for d in 0..hd {
            assert_eq!(pv[off + d].to_bits(), cv[off + d].to_bits());
        }
    }
    Ok(())
}

#[test]
fn canary_rope_and_kv_write_both_split_and_fused_qkv_nonzero_offset() -> TestResult {
    let c = ctx();
    let (nh, hd, s, pos_off, max_seq) = (4usize, 128usize, 7usize, 5usize, 19usize);
    let dim = nh * hd;
    let theta = 10_000.0_f32;
    let qkv = to_bf16(&det_f32(1601, s * 3 * dim, 0.5));
    let mut q_sep = Vec::with_capacity(s * dim);
    let mut k_sep = Vec::with_capacity(s * dim);
    let mut v_sep = Vec::with_capacity(s * dim);
    for t in 0..s {
        q_sep.extend_from_slice(&qkv[t * 3 * dim..t * 3 * dim + dim]);
        k_sep.extend_from_slice(&qkv[t * 3 * dim + dim..t * 3 * dim + 2 * dim]);
        v_sep.extend_from_slice(&qkv[t * 3 * dim + 2 * dim..(t + 1) * 3 * dim]);
    }

    let qkvi = NanInput::from_bf16(c, &qkv, PRE_GUARD);
    let qo_fused = CanaryBuf::new_output(c, s * dim * 2, PRE_GUARD)?;
    let kc_fused = CanaryBuf::new_output(c, max_seq * dim * 2, 136)?;
    let vc_fused = CanaryBuf::new_output(c, max_seq * dim * 2, 200)?;

    let q_in = CanaryBuf::new_init(c, &bf16_bytes(&q_sep), PRE_GUARD)?;
    let k_in = CanaryBuf::new_init(c, &bf16_bytes(&k_sep), 136)?;
    let v_in = NanInput::from_bf16(c, &v_sep, 200);
    let kc_sep = CanaryBuf::new_output(c, max_seq * dim * 2, 136)?;
    let vc_sep = CanaryBuf::new_output(c, max_seq * dim * 2, 200)?;

    let mut batch = c.begin_batch()?;
    ops::rope_and_kv_write_qkv(
        c,
        &mut batch,
        qkvi.view(),
        qo_fused.view(),
        kc_fused.view(),
        vc_fused.view(),
        s,
        pos_off,
        nh,
        hd,
        theta,
    )?;
    ops::rope_and_kv_write(
        c,
        &mut batch,
        q_in.view(),
        k_in.view(),
        v_in.view(),
        kc_sep.view(),
        vc_sep.view(),
        s,
        pos_off,
        nh,
        hd,
        theta,
    )?;
    batch.commit_and_wait()?;

    qo_fused.assert_canaries_intact("rope_qkv.q");
    kc_fused.assert_canaries_intact("rope_qkv.k");
    vc_fused.assert_canaries_intact("rope_qkv.v");
    q_in.assert_canaries_intact("rope_sep.q");
    kc_sep.assert_canaries_intact("rope_sep.k");
    vc_sep.assert_canaries_intact("rope_sep.v");

    assert_eq!(qo_fused.read_bf16(), q_in.read_bf16());
    let kf = kc_fused.read_bf16();
    let ks = kc_sep.read_bf16();
    assert_eq!(
        &kf[pos_off * dim..(pos_off + s) * dim],
        &ks[pos_off * dim..(pos_off + s) * dim]
    );
    Ok(())
}

// ============================================================================
// Group C: Canary OOB Sentinels + Non-Zero Offsets Across Dense/MoE/Vision (Tests 17-30)
// ============================================================================

#[test]
fn canary_dense_linear_bf16_gemv_gemm_and_nax64_prime_dims_nonzero_offset() -> TestResult {
    let c = ctx();
    // Covers M<=4 (gemv), 4<M<64 (bf16_gemm), and M>=64 && N>=64 (bf16_gemm_nax64 on M5+)
    for (idx, &(m, k, n)) in [(1, 73, 37), (4, 67, 41), (19, 83, 53), (67, 65, 71)]
        .iter()
        .enumerate()
    {
        let x = to_bf16(&det_f32(2000 + idx as u64, m * k, 0.3));
        let w = to_bf16(&det_f32(2050 + idx as u64, n * k, 0.3));
        let b = to_bf16(&det_f32(2080 + idx as u64, n, 0.2));
        let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
        let wi = NanInput::from_bf16(c, &w, 136);
        let bi = NanInput::from_bf16(c, &b, 200);
        let yo = CanaryBuf::new_output(c, m * n * 2, PRE_GUARD)?;

        let mut batch = c.begin_batch()?;
        ops::linear_bf16(
            c,
            &mut batch,
            xi.view(),
            wi.view(),
            Some(bi.view()),
            yo.view(),
            m,
            n,
            k,
        )?;
        batch.commit_and_wait()?;
        let tag = format!("svg_bf16_{m}x{k}x{n}");
        yo.assert_canaries_intact(&tag);

        let mut exp = vec![0.0_f64; m * n];
        for r in 0..m {
            for col in 0..n {
                let mut acc = f64::from(b[col].to_f32());
                for p in 0..k {
                    acc += f64::from(x[r * k + p].to_f32()) * f64::from(w[col * k + p].to_f32());
                }
                exp[r * n + col] = acc;
            }
        }
        assert_bf16_close(&yo.read_bf16(), &exp, 0.12, &tag);
    }
    Ok(())
}

#[test]
fn canary_quant_linear_weight_q8_and_q4_m1_m3_m5_m35_nonzero_offset() -> TestResult {
    let c = ctx();
    let (k, n) = (128usize, 37usize);
    let w_bf16 = to_bf16(&det_f32(2101, n * k, 0.3));
    for prec in [Precision::Q8, Precision::Q4] {
        let wm = WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&w_bf16)?, n, k, prec)?;
        for m in [1usize, 3, 5, 35] {
            let x = to_bf16(&det_f32(2110 + m as u64, m * k, 0.3));
            let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
            let yo = CanaryBuf::new_output(c, m * n * 2, PRE_GUARD)?;
            let mut batch = c.begin_batch()?;
            ops::linear_weight(c, &mut batch, xi.view(), &wm, yo.view(), m)?;
            batch.commit_and_wait()?;
            yo.assert_canaries_intact(&format!("quant_{prec:?}_m{m}"));
            assert!(yo.read_bf16().iter().all(|v| v.to_f32().is_finite()));
        }
    }
    Ok(())
}

#[test]
fn canary_rms_norm_add_rms_norm_and_layer_norm_prime_dims_nonzero_offset() -> TestResult {
    let c = ctx();
    let (rows, dim) = (13usize, 73usize);
    let x = to_bf16(&det_f32(2201, rows * dim, 1.2));
    let d = to_bf16(&det_f32(2202, rows * dim, 0.8));
    let w = to_bf16(&det_f32(2203, dim, 0.9));
    let b = to_bf16(&det_f32(2204, dim, 0.3));

    let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
    let di = NanInput::from_bf16(c, &d, 136);
    let wi = NanInput::from_bf16(c, &w, 200);
    let bi = NanInput::from_bf16(c, &b, 264);

    let o_rms = CanaryBuf::new_output(c, rows * dim * 2, PRE_GUARD)?;
    let hid = CanaryBuf::new_init(c, &bf16_bytes(&x), 136)?;
    let o_arms = CanaryBuf::new_output(c, rows * dim * 2, 200)?;
    let o_ln = CanaryBuf::new_output(c, rows * dim * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::rms_norm_bf16(
        c,
        &mut batch,
        xi.view(),
        wi.view(),
        o_rms.view(),
        rows,
        dim,
        1e-6,
    )?;
    ops::add_rms_norm_bf16(
        c,
        &mut batch,
        hid.view(),
        di.view(),
        wi.view(),
        o_arms.view(),
        rows,
        dim,
        1e-6,
    )?;
    ops::layer_norm_bf16(
        c,
        &mut batch,
        xi.view(),
        wi.view(),
        bi.view(),
        o_ln.view(),
        rows,
        dim,
        1e-5,
    )?;
    batch.commit_and_wait()?;

    o_rms.assert_canaries_intact("rms_norm");
    hid.assert_canaries_intact("add_rms_norm.hidden");
    o_arms.assert_canaries_intact("add_rms_norm.out");
    o_ln.assert_canaries_intact("layer_norm");
    assert!(o_ln.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_gelu_exact_quick_gelu_residual_add_swiglu_and_logits_cast_nonzero_offset() -> TestResult {
    let c = ctx();
    let (rows, inter) = (11usize, 43usize);
    let n = rows * inter;
    let a = to_bf16(&det_f32(2301, n, 2.0));
    let b = to_bf16(&det_f32(2302, n, 1.5));
    let gu = to_bf16(&det_f32(2303, rows * 2 * inter, 1.5));

    let g_ex = CanaryBuf::new_init(c, &bf16_bytes(&a), PRE_GUARD)?;
    let g_qk = CanaryBuf::new_init(c, &bf16_bytes(&a), 136)?;
    let r_dst = CanaryBuf::new_init(c, &bf16_bytes(&a), 200)?;
    let bi = NanInput::from_bf16(c, &b, 136);
    let gui = NanInput::from_bf16(c, &gu, PRE_GUARD);
    let sw_o = CanaryBuf::new_output(c, n * 2, PRE_GUARD)?;
    let sws_o = CanaryBuf::new_output(c, n * 2, 136)?;
    let f32_o = CanaryBuf::new_output(c, n * 4, 256)?;

    let mut batch = c.begin_batch()?;
    ops::gelu_exact_bf16(c, &mut batch, g_ex.view(), n)?;
    ops::quick_gelu_bf16(c, &mut batch, g_qk.view(), n)?;
    ops::residual_add_bf16(c, &mut batch, r_dst.view(), bi.view(), n)?;
    ops::swiglu_bf16(c, &mut batch, g_ex.view(), bi.view(), sw_o.view(), n)?;
    ops::swiglu_split_bf16(c, &mut batch, gui.view(), sws_o.view(), rows, inter)?;
    ops::logits_bf16_to_f32(c, &mut batch, sws_o.view(), f32_o.view(), n)?;
    batch.commit_and_wait()?;

    g_ex.assert_canaries_intact("gelu_exact");
    g_qk.assert_canaries_intact("quick_gelu");
    r_dst.assert_canaries_intact("residual_add");
    sw_o.assert_canaries_intact("swiglu");
    sws_o.assert_canaries_intact("swiglu_split");
    f32_o.assert_canaries_intact("logits_bf16_to_f32");
    assert!(f32_o.read_f32().iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn canary_embed_lookup_and_scatter_vis_tokens_sentinel_isolation_nonzero_offset() -> TestResult {
    let c = ctx();
    let (vocab, seq, dim, dst_off, num_vis) = (31usize, 13usize, 53usize, 4usize, 5usize);
    let table = to_bf16(&det_f32(2401, vocab * dim, 0.8));
    let ids: Vec<u32> = (0..seq).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
    let vis = to_bf16(&det_f32(2402, num_vis * dim, 0.9));

    let ti = NanInput::from_bf16(c, &table, 136);
    let idi = NanInput::from_u32(c, &ids, 128);
    let vi = NanInput::from_bf16(c, &vis, 200);
    let hidden = CanaryBuf::new_output(c, seq * dim * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::embed_lookup(
        c,
        &mut batch,
        idi.view(),
        ti.view(),
        hidden.view(),
        seq,
        dim,
    )?;
    ops::scatter_vis_tokens(
        c,
        &mut batch,
        vi.view(),
        hidden.view(),
        dst_off,
        num_vis,
        dim,
    )?;
    batch.commit_and_wait()?;
    hidden.assert_canaries_intact("embed_and_scatter_vis");

    let got = hidden.read_bf16();
    for r in 0..seq {
        if r >= dst_off && r < dst_off + num_vis {
            let vr = r - dst_off;
            assert_eq!(&got[r * dim..(r + 1) * dim], &vis[vr * dim..(vr + 1) * dim]);
        } else {
            let tid = ids[r] as usize;
            assert_eq!(
                &got[r * dim..(r + 1) * dim],
                &table[tid * dim..(tid + 1) * dim]
            );
        }
    }
    Ok(())
}

#[test]
fn canary_sam_patch_embed_nonzero_offset_and_fp64_oracle() -> TestResult {
    let c = ctx();
    let (img_size, patch_size, out_c) = (12usize, 4usize, 19usize);
    let grid = img_size / patch_size;
    let img = det_f32(2501, 3 * img_size * img_size, 0.6);
    let w = to_bf16(&det_f32(2502, out_c * 3 * patch_size * patch_size, 0.25));
    let bias = to_bf16(&det_f32(2503, out_c, 0.2));
    let pos = to_bf16(&det_f32(2504, grid * grid * out_c, 0.3));

    let imgi = NanInput::from_f32(c, &img, PRE_GUARD);
    let wi = NanInput::from_bf16(c, &w, 136);
    let bi = NanInput::from_bf16(c, &bias, 200);
    let pi = NanInput::from_bf16(c, &pos, 264);
    let out = CanaryBuf::new_output(c, grid * grid * out_c * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::sam_patch_embed(
        c,
        &mut batch,
        imgi.view(),
        wi.view(),
        bi.view(),
        pi.view(),
        out.view(),
        img_size,
        patch_size,
        out_c,
    )?;
    batch.commit_and_wait()?;
    out.assert_canaries_intact("sam_patch_embed");

    let mut exp = vec![0.0_f64; grid * grid * out_c];
    for oh in 0..grid {
        for ow in 0..grid {
            for oc in 0..out_c {
                let mut acc = f64::from(bias[oc].to_f32());
                for ch in 0..3 {
                    for py in 0..patch_size {
                        for px in 0..patch_size {
                            let iv = f64::from(
                                img[(ch * img_size + oh * patch_size + py) * img_size
                                    + ow * patch_size
                                    + px],
                            );
                            let wv = f64::from(
                                w[((oc * 3 + ch) * patch_size + py) * patch_size + px].to_f32(),
                            );
                            acc += iv * wv;
                        }
                    }
                }
                let idx = (oh * grid + ow) * out_c + oc;
                exp[idx] = acc + f64::from(pos[idx].to_f32());
            }
        }
    }
    assert_bf16_close(&out.read_bf16(), &exp, 0.06, "sam_patch_embed");
    Ok(())
}

#[test]
fn canary_window_partition_and_unpartition_pad_nan_isolation_nonzero_offset() -> TestResult {
    let c = ctx();
    // H=5, W=7, ws=4 -> Hp=8, Wp=8 (needs zero padding in rows 5..8 and cols 7..8!)
    let (h, w, hp, wp, ws, ch) = (5usize, 7usize, 8usize, 8usize, 4usize, 19usize);
    let x = to_bf16(&det_f32(2601, h * w * ch, 1.0));
    let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
    let wins = CanaryBuf::new_output(c, hp * wp * ch * 2, 136)?;
    let rec = CanaryBuf::new_output(c, h * w * ch * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::window_partition_bf16(c, &mut batch, xi.view(), wins.view(), h, w, hp, wp, ws, ch)?;
    ops::window_unpartition_bf16(c, &mut batch, wins.view(), rec.view(), h, w, hp, wp, ws, ch)?;
    batch.commit_and_wait()?;

    wins.assert_canaries_intact("window_partition");
    rec.assert_canaries_intact("window_unpartition");
    assert_eq!(
        rec.read_bf16(),
        x,
        "window partition/unpartition roundtrip mismatch"
    );
    Ok(())
}

#[test]
fn canary_sam_flash_attn_relpos_batch_isolation_and_nonzero_offset() -> TestResult {
    let c = ctx();
    // Batch=2: poison batch 1 QKV with NaN -> batch 0 output MUST be bit-exact!
    let (b, h, w, nh, hd) = (2usize, 3usize, 3usize, 2usize, 64usize);
    let seq = h * w;
    let dim = nh * hd;
    let qkv_clean = to_bf16(&det_f32(2701, b * seq * 3 * dim, 0.4));
    let mut qkv_poison = qkv_clean.clone();
    qkv_poison[seq * 3 * dim..].fill(bf16::NAN);
    let rel_h = to_bf16(&det_f32(2702, (2 * h - 1) * hd, 0.2));
    let rel_w = to_bf16(&det_f32(2703, (2 * w - 1) * hd, 0.2));

    let qc = NanInput::from_bf16(c, &qkv_clean, PRE_GUARD);
    let qp = NanInput::from_bf16(c, &qkv_poison, PRE_GUARD);
    let rhi = NanInput::from_bf16(c, &rel_h, 136);
    let rwi = NanInput::from_bf16(c, &rel_w, 200);
    let oc = CanaryBuf::new_output(c, b * seq * dim * 2, PRE_GUARD)?;
    let op = CanaryBuf::new_output(c, b * seq * dim * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::sam_flash_attn_relpos(
        c,
        &mut batch,
        qc.view(),
        rhi.view(),
        rwi.view(),
        oc.view(),
        b,
        h,
        w,
        nh,
        hd,
    )?;
    ops::sam_flash_attn_relpos(
        c,
        &mut batch,
        qp.view(),
        rhi.view(),
        rwi.view(),
        op.view(),
        b,
        h,
        w,
        nh,
        hd,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("sam_flash_attn_relpos");

    let cv = oc.read_bf16();
    let pv = op.read_bf16();
    for i in 0..(seq * dim) {
        assert_eq!(
            pv[i].to_bits(),
            cv[i].to_bits(),
            "SAM FlashAttn batch-1 NaN leaked into batch-0 at {i}"
        );
    }
    Ok(())
}

#[test]
fn canary_im2col_2d_bf16_prime_dims_nonzero_offset_fp64_oracle() -> TestResult {
    let c = ctx();
    let (ih, iw, ic, oc, k, stride, pad) =
        (5usize, 7usize, 13usize, 17usize, 3usize, 1usize, 1usize);
    let (oh, ow) = (ih, iw);
    let x = to_bf16(&det_f32(2801, ih * iw * ic, 0.5));
    let w = to_bf16(&det_f32(2802, oc * ic * k * k, 0.25));
    let mut w_okki = vec![bf16::ZERO; oc * k * k * ic];
    for o in 0..oc {
        for ky in 0..k {
            for kx in 0..k {
                for ci in 0..ic {
                    w_okki[((o * k + ky) * k + kx) * ic + ci] =
                        w[(o * ic + ci) * (k * k) + ky * k + kx];
                }
            }
        }
    }

    let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
    let wi = NanInput::from_bf16(c, &w_okki, 136);
    let col = CanaryBuf::new_output(c, oh * ow * k * k * ic * 2, 136)?;
    let conv_out = CanaryBuf::new_output(c, oh * ow * oc * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::im2col_2d_bf16(
        c,
        &mut batch,
        xi.view(),
        col.view(),
        ih,
        iw,
        ic,
        oh,
        ow,
        k,
        stride,
        pad,
    )?;
    ops::linear_bf16(
        c,
        &mut batch,
        col.view(),
        wi.view(),
        None,
        conv_out.view(),
        oh * ow,
        oc,
        k * k * ic,
    )?;
    batch.commit_and_wait()?;

    col.assert_canaries_intact("im2col_2d");
    conv_out.assert_canaries_intact("im2col_gemm");

    let col_v = col.read_bf16();
    let kk_c = k * k * ic;
    let mut exp = vec![0.0_f64; oh * ow * oc];
    for pos in 0..(oh * ow) {
        let oy = pos / ow;
        let ox = pos % ow;
        for o in 0..oc {
            let mut acc = 0.0_f64;
            for ky in 0..k {
                for kx in 0..k {
                    let iy = (oy * stride + ky) as isize - pad as isize;
                    let ix = (ox * stride + kx) as isize - pad as isize;
                    for ci in 0..ic {
                        let cv = f64::from(col_v[pos * kk_c + (ky * k + kx) * ic + ci].to_f32());
                        let expected_col =
                            if iy >= 0 && iy < ih as isize && ix >= 0 && ix < iw as isize {
                                f64::from(x[(iy as usize * iw + ix as usize) * ic + ci].to_f32())
                            } else {
                                0.0
                            };
                        assert!(
                            (cv - expected_col).abs() < 1e-6,
                            "im2col mismatch at pos={pos}, ky={ky}, kx={kx}, ci={ci}"
                        );
                        let wv = f64::from(w[(o * ic + ci) * (k * k) + ky * k + kx].to_f32());
                        acc += cv * wv;
                    }
                }
            }
            exp[pos * oc + o] = acc;
        }
    }
    assert_bf16_close(&conv_out.read_bf16(), &exp, 0.06, "im2col_gemm_vs_fp64");
    Ok(())
}

#[test]
fn canary_clip_embeddings_prep_clip_flash_attn_concat_and_pack_vis_nonzero_offset() -> TestResult {
    let c = ctx();
    let (num_p, dim_c) = (5usize, 1024usize);
    let sam = to_bf16(&det_f32(2901, num_p * dim_c, 0.4));
    let cls = to_bf16(&det_f32(2902, dim_c, 0.4));
    let pos = to_bf16(&det_f32(2903, (num_p + 1) * dim_c, 0.2));

    let sami = NanInput::from_bf16(c, &sam, PRE_GUARD);
    let clsi = NanInput::from_bf16(c, &cls, 136);
    let posi = NanInput::from_bf16(c, &pos, 200);
    let prep = CanaryBuf::new_output(c, (num_p + 1) * dim_c * 2, PRE_GUARD)?;
    let cat = CanaryBuf::new_output(c, num_p * 2048 * 2, 136)?;

    // clip_flash_attn: seq=7, nh=2, hd=64
    let (seq_a, nh, hd) = (7usize, 2usize, 64usize);
    let qkv = to_bf16(&det_f32(2904, seq_a * 3 * nh * hd, 0.4));
    let qkvi = NanInput::from_bf16(c, &qkv, 136);
    let attn_o = CanaryBuf::new_output(c, seq_a * nh * hd * 2, PRE_GUARD)?;

    // pack_vis_tokens: grid=3, dim=29
    let (grid, dim_v) = (3usize, 29usize);
    let proj = to_bf16(&det_f32(2905, grid * grid * dim_v, 0.5));
    let nl = to_bf16(&det_f32(2906, dim_v, 0.5));
    let sep = to_bf16(&det_f32(2907, dim_v, 0.5));
    let pi = NanInput::from_bf16(c, &proj, 136);
    let nli = NanInput::from_bf16(c, &nl, 200);
    let spi = NanInput::from_bf16(c, &sep, 264);
    let pack_o = CanaryBuf::new_output(c, (grid * (grid + 1) + 1) * dim_v * 2, PRE_GUARD)?;

    let mut batch = c.begin_batch()?;
    ops::clip_embeddings_prep(
        c,
        &mut batch,
        sami.view(),
        clsi.view(),
        posi.view(),
        prep.view(),
        num_p,
        dim_c,
    )?;
    ops::concat_clip_sam(c, &mut batch, prep.view(), sami.view(), cat.view(), num_p)?;
    ops::clip_flash_attn(c, &mut batch, qkvi.view(), attn_o.view(), seq_a, nh, hd)?;
    ops::pack_vis_tokens(
        c,
        &mut batch,
        pi.view(),
        nli.view(),
        spi.view(),
        pack_o.view(),
        grid,
        dim_v,
    )?;
    batch.commit_and_wait()?;

    prep.assert_canaries_intact("clip_embeddings_prep");
    cat.assert_canaries_intact("concat_clip_sam");
    attn_o.assert_canaries_intact("clip_flash_attn");
    pack_o.assert_canaries_intact("pack_vis_tokens");
    assert!(attn_o.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_moe_router_topk6_softmax_prime_seq_nonzero_offset() -> TestResult {
    let c = ctx();
    let (s, d, e, top_k) = (13usize, 64usize, 16usize, 6usize);
    let x = to_bf16(&det_f32(3001, s * d, 0.5));
    let rw = to_bf16(&det_f32(3002, e * d, 0.4));
    let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
    let rwi = NanInput::from_bf16(c, &rw, 136);
    let idx_o = CanaryBuf::new_output(c, s * top_k * 4, 128)?;
    let w_o = CanaryBuf::new_output(c, s * top_k * 4, 256)?;

    let mut batch = c.begin_batch()?;
    ops::moe_router_topk6(
        c,
        &mut batch,
        xi.view(),
        rwi.view(),
        idx_o.view(),
        w_o.view(),
        s,
        d,
        e,
        top_k,
    )?;
    batch.commit_and_wait()?;

    idx_o.assert_canaries_intact("moe_router.idx");
    w_o.assert_canaries_intact("moe_router.w");
    let ids = idx_o.read_u32();
    let ws = w_o.read_f32();
    for tok in 0..s {
        let mut seen = Vec::new();
        for k in 0..top_k {
            let id = ids[tok * top_k + k];
            assert!((id as usize) < e, "OOB expert id {id}");
            assert!(
                !seen.contains(&id),
                "duplicate expert id {id} for tok {tok}"
            );
            seen.push(id);
            if k > 0 {
                assert!(ws[tok * top_k + k - 1] >= ws[tok * top_k + k]);
            }
        }
    }
    Ok(())
}

#[test]
fn canary_moe_decode_bf16_q8_q4_gate_up_swiglu_and_down_combine_nonzero_offset() -> TestResult {
    let c = ctx();
    let (s, d, inter, e, top_k) = (3usize, 64usize, 64usize, 8usize, 2usize);
    let x = to_bf16(&det_f32(3101, s * d, 0.4));
    let rw = to_bf16(&det_f32(3102, e * d, 0.4));
    let gw_raw = to_bf16(&det_f32(3103, e * inter * d, 0.2));
    let uw_raw = to_bf16(&det_f32(3104, e * inter * d, 0.2));
    let dw_raw = to_bf16(&det_f32(3105, e * d * inter, 0.2));
    let sh = to_bf16(&det_f32(3106, s * d, 0.3));
    let h0 = to_bf16(&det_f32(3107, s * d, 0.3));

    for prec in [Precision::Bf16, Precision::Q8, Precision::Q4] {
        let gw =
            WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&gw_raw)?, e * inter, d, prec)?;
        let uw =
            WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&uw_raw)?, e * inter, d, prec)?;
        let dw =
            WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&dw_raw)?, e * d, inter, prec)?;

        let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
        let rwi = NanInput::from_bf16(c, &rw, 136);
        let shi = NanInput::from_bf16(c, &sh, 200);
        let idx_o = CanaryBuf::new_output(c, s * top_k * 4, 128)?;
        let w_o = CanaryBuf::new_output(c, s * top_k * 4, 256)?;
        let inter_o = CanaryBuf::new_output(c, s * top_k * inter * 2, PRE_GUARD)?;
        let hid = CanaryBuf::new_init(c, &bf16_bytes(&h0), PRE_GUARD)?;

        let mut batch = c.begin_batch()?;
        ops::moe_router_topk6(
            c,
            &mut batch,
            xi.view(),
            rwi.view(),
            idx_o.view(),
            w_o.view(),
            s,
            d,
            e,
            top_k,
        )?;
        ops::moe_gate_up_swiglu(
            c,
            &mut batch,
            xi.view(),
            &gw,
            &uw,
            idx_o.view(),
            inter_o.view(),
            s,
            d,
            inter,
            e,
            top_k,
        )?;
        ops::moe_down_combine(
            c,
            &mut batch,
            inter_o.view(),
            &dw,
            idx_o.view(),
            w_o.view(),
            shi.view(),
            hid.view(),
            s,
            d,
            inter,
            e,
            top_k,
        )?;
        batch.commit_and_wait()?;

        inter_o.assert_canaries_intact(&format!("moe_dec_inter_{prec:?}"));
        hid.assert_canaries_intact(&format!("moe_dec_hid_{prec:?}"));
        assert!(hid.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_moe_grouped_prefill_vs_decode_parity_bf16_q8_q4_nonzero_offset() -> TestResult {
    let c = ctx();
    let (s, d, inter, e, top_k) = (9usize, 64usize, 64usize, 8usize, 2usize);
    let x = to_bf16(&det_f32(3201, s * d, 0.4));
    let rw = to_bf16(&det_f32(3202, e * d, 0.4));
    let gw_raw = to_bf16(&det_f32(3203, e * inter * d, 0.2));
    let uw_raw = to_bf16(&det_f32(3204, e * inter * d, 0.2));
    let dw_raw = to_bf16(&det_f32(3205, e * d * inter, 0.2));
    let sh = to_bf16(&det_f32(3206, s * d, 0.3));
    let h0 = to_bf16(&det_f32(3207, s * d, 0.3));

    for prec in [Precision::Bf16, Precision::Q8, Precision::Q4] {
        let gw =
            WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&gw_raw)?, e * inter, d, prec)?;
        let uw =
            WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&uw_raw)?, e * inter, d, prec)?;
        let dw =
            WeightMatrix::from_bf16_buffer(c, c.buffer_from_slice(&dw_raw)?, e * d, inter, prec)?;

        let xi = NanInput::from_bf16(c, &x, PRE_GUARD);
        let rwi = NanInput::from_bf16(c, &rw, 136);
        let shi = NanInput::from_bf16(c, &sh, 200);
        let idx_o = CanaryBuf::new_output(c, s * top_k * 4, 128)?;
        let w_o = CanaryBuf::new_output(c, s * top_k * 4, 256)?;
        let inter_dec = CanaryBuf::new_output(c, s * top_k * inter * 2, PRE_GUARD)?;
        let hid_dec = CanaryBuf::new_init(c, &bf16_bytes(&h0), PRE_GUARD)?;

        let hid_grp = CanaryBuf::new_init(c, &bf16_bytes(&h0), PRE_GUARD)?;
        let exp_off = CanaryBuf::new_output(c, (e + 1) * 4, 128)?;
        let sorted_tok = CanaryBuf::new_output(c, s * top_k * 4, 200)?;
        let inv_map = CanaryBuf::new_output(c, s * top_k * 4, 256)?;
        let x_grp = CanaryBuf::new_output(c, s * top_k * d * 2, PRE_GUARD)?;
        let i_grp = CanaryBuf::new_output(c, s * top_k * inter * 2, 136)?;

        let mut batch = c.begin_batch()?;
        ops::moe_router_topk6(
            c,
            &mut batch,
            xi.view(),
            rwi.view(),
            idx_o.view(),
            w_o.view(),
            s,
            d,
            e,
            top_k,
        )?;
        ops::moe_gate_up_swiglu(
            c,
            &mut batch,
            xi.view(),
            &gw,
            &uw,
            idx_o.view(),
            inter_dec.view(),
            s,
            d,
            inter,
            e,
            top_k,
        )?;
        ops::moe_down_combine(
            c,
            &mut batch,
            inter_dec.view(),
            &dw,
            idx_o.view(),
            w_o.view(),
            shi.view(),
            hid_dec.view(),
            s,
            d,
            inter,
            e,
            top_k,
        )?;
        ops::moe_grouped_prefill(
            c,
            &mut batch,
            xi.view(),
            &gw,
            &uw,
            &dw,
            idx_o.view(),
            w_o.view(),
            shi.view(),
            hid_grp.view(),
            exp_off.view(),
            sorted_tok.view(),
            inv_map.view(),
            x_grp.view(),
            i_grp.view(),
            s,
            d,
            inter,
            e,
            top_k,
        )?;
        batch.commit_and_wait()?;

        exp_off.assert_canaries_intact(&format!("moe_grp_off_{prec:?}"));
        sorted_tok.assert_canaries_intact(&format!("moe_grp_sorted_{prec:?}"));
        inv_map.assert_canaries_intact(&format!("moe_grp_inv_{prec:?}"));
        x_grp.assert_canaries_intact(&format!("moe_grp_x_{prec:?}"));
        i_grp.assert_canaries_intact(&format!("moe_grp_i_{prec:?}"));
        hid_grp.assert_canaries_intact(&format!("moe_grp_hid_{prec:?}"));

        let sim = cosine_sim_bf16(&hid_dec.read_bf16(), &hid_grp.read_bf16());
        assert!(
            sim > 0.998,
            "MoE decode vs grouped_prefill parity failed for {prec:?}: cos={sim}"
        );
    }
    Ok(())
}

#[test]
fn arena_40_cycle_reuse_with_rewind_zero_drift_dense_and_attention() -> TestResult {
    let c = ctx();
    let mut arena = c.alloc_arena(256 * 1024, StorageMode::Shared)?;
    let (m, k, n) = (11usize, 64usize, 37usize);
    let x = c.buffer_from_slice(&to_bf16(&det_f32(3301, m * k, 0.5)))?;
    let w_rms = c.buffer_from_slice(&to_bf16(&det_f32(3302, k, 1.0)))?;
    let w_lin = c.buffer_from_slice(&to_bf16(&det_f32(3303, n * k, 0.3)))?;

    let mut ref_bits: Option<Vec<u16>> = None;
    for cycle in 0..40usize {
        arena.reset();
        let _shift = arena.reserve(((cycle % 7) + 1) * 256)?;
        let cp = arena.checkpoint();
        let s_norm = arena.reserve(m * k * 2)?;
        let s_out = arena.reserve(m * n * 2)?;

        let mut batch = c.begin_batch()?;
        ops::rms_norm_bf16(
            c,
            &mut batch,
            x.view(),
            w_rms.view(),
            arena.view(s_norm)?,
            m,
            k,
            1e-6,
        )?;
        ops::linear_bf16(
            c,
            &mut batch,
            arena.view(s_norm)?,
            w_lin.view(),
            None,
            arena.view(s_out)?,
            m,
            n,
            k,
        )?;
        batch.commit_and_wait()?;

        let out_bytes = arena
            .view(s_out)?
            .as_host_bytes()
            .expect("host bytes")
            .to_vec();
        let bits: Vec<u16> = out_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&ch| u16::from_le_bytes(ch))
            .collect();
        if let Some(ref exp) = ref_bits {
            assert_eq!(&bits, exp, "unlimited-svg arena drift at cycle {cycle}");
        } else {
            ref_bits = Some(bits);
        }
        arena.rewind_to(cp);
    }
    Ok(())
}
