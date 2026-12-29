//! FlashAttention-4 Blackwell SM100/SM120 Software-Emulated FMA `exp2` & Conditional Softmax
//! Rescaling reference implementation and parity contracts (`clade:DES-561` §2, `clade:PLAN-132`
//! Phase 4.1).
//!
//! Mirrors the exact endpoint-matched minimax degree-3 polynomial (`p(0) == 1.0`, `p(1) == 2.0`)
//! and rescaling threshold (`FA4_RESCALE_TAU = 4.0`) used in `crates/ops/cuda/train_bf16.cu`
//! (`train_fa2_exp2f` / `train_sdpa_fwd_causal_fa2_impl`).
#![forbid(unsafe_code)]

use tensa_core::{BackendError, Result};

/// Default FlashAttention-4 log2-domain drift threshold (`tau = 4.0`, so `2^tau = 16.0` stays
/// safely bounded in BF16/FP32 while eliminating ~70-90% of `o_acc` tile rescaling stalls).
pub const FA4_RESCALE_TAU: f32 = 4.0;

/// Blackwell SM100/SM120 software-emulated base-2 exponential using a continuous endpoint-matched
/// minimax degree-3 Horner FMA polynomial on `[0, 1]` + IEEE-754 exponent bit scaling
/// (`clade:DES-561` §2).
///
/// Mirrors `train_fa2_exp2f` (`__CUDA_ARCH__ >= 1000`) in `crates/ops/cuda/train_bf16.cu`
/// bit-for-bit:
/// - Exact `fa4_fast_exp2_f32(0.0) == 1.0` (zero cumulative LSE drift across long sequences).
/// - Exact `NaN -> NaN`, `+INFINITY -> +INFINITY`, `x <= -126.0 -> 0.0`.
/// - Max relative error `~1.03e-4` across `[-126.0, 127.0]` purely on FMA pipes (zero SFU).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn fa4_fast_exp2_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x <= -126.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return x;
    }
    let xc = x.min(127.0);
    let nf = xc.floor();
    let n = nf as i32;
    let f = xc - nf;
    let poly = (0.078_267_97_f32
        .mul_add(f, 0.226_307_68_f32)
        .mul_add(f, 0.695_424_3_f32))
    .mul_add(f, 1.0_f32);
    let scale = f32::from_bits(((n + 127) as u32) << 23);
    scale * poly
}

/// Rescaling telemetry reported by [`fa4_causal_sdpa_reference_f32`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Fa4SdpaStats {
    /// Total non-empty `(query, key_block)` iterations processed.
    pub total_blocks: usize,
    /// Number of key blocks that triggered `o_acc` rescaling (`m_blk > m_scale + tau`).
    pub rescales_executed: usize,
    /// Number of key blocks where `o_acc` rescaling was safely skipped (`m_blk <= m_scale + tau`).
    pub rescales_skipped: usize,
}

/// Reference single-head causal FlashAttention-4 forward pass using [`fa4_fast_exp2_f32`] and
/// conditional softmax rescaling with threshold `tau` (`clade:DES-561` §2).
///
/// Inputs `q` (`[seq_q, head_dim]`), `k` (`[seq_k, head_dim]`), `v` (`[seq_k, head_dim]`) are
/// row-major FP32. Returns `(out [seq_q, head_dim], lse [seq_q], stats)`.
///
/// # Errors
/// Returns [`BackendError::InvalidArgs`] if `head_dim == 0`, `tau` is non-finite or negative, or
/// any slice length is shorter than `seq * head_dim`.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn fa4_causal_sdpa_reference_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    block_k: usize,
    tau: f32,
) -> Result<(Vec<f32>, Vec<f32>, Fa4SdpaStats)> {
    if head_dim == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: "fa4_causal_sdpa_reference_f32",
            reason: "head_dim must be >= 1".to_owned(),
        });
    }
    if !tau.is_finite() || tau < 0.0 {
        return Err(BackendError::InvalidArgs {
            kernel: "fa4_causal_sdpa_reference_f32",
            reason: format!("tau must be finite and >= 0.0, got {tau}"),
        });
    }
    let q_need = seq_q
        .checked_mul(head_dim)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: "fa4_causal_sdpa_reference_f32",
            reason: "seq_q * head_dim overflow".to_owned(),
        })?;
    let kv_need = seq_k
        .checked_mul(head_dim)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: "fa4_causal_sdpa_reference_f32",
            reason: "seq_k * head_dim overflow".to_owned(),
        })?;
    if q.len() < q_need || k.len() < kv_need || v.len() < kv_need {
        return Err(BackendError::InvalidArgs {
            kernel: "fa4_causal_sdpa_reference_f32",
            reason: format!(
                "input slice length too small: q={} (need {q_need}), k={} / v={} (need {kv_need})",
                q.len(),
                k.len(),
                v.len()
            ),
        });
    }

    let bk = block_k.max(1);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let scale_log2e = scale * std::f32::consts::LOG2_E;
    let ln2 = std::f32::consts::LN_2;

    let mut out = vec![0.0_f32; q_need];
    let mut lse = vec![0.0_f32; seq_q];
    let mut stats = Fa4SdpaStats::default();
    let mut scores = vec![0.0_f32; bk];
    let mut o_acc = vec![0.0_f32; head_dim];

    for qi in 0..seq_q {
        let q_row = &q[qi * head_dim..(qi + 1) * head_dim];
        let k_lim = (qi + 1).min(seq_k);
        o_acc.fill(0.0);
        let mut m_scale = f32::NEG_INFINITY;
        let mut l = 0.0_f32;

        let mut k0 = 0_usize;
        while k0 < k_lim {
            let k_end = (k0 + bk).min(k_lim);
            let n_valid = k_end - k0;
            let mut m_blk = f32::NEG_INFINITY;
            for j in 0..n_valid {
                let k_row = &k[(k0 + j) * head_dim..(k0 + j + 1) * head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot = q_row[d].mul_add(k_row[d], dot);
                }
                let s = dot * scale_log2e;
                scores[j] = s;
                if s > m_blk {
                    m_blk = s;
                }
            }

            stats.total_blocks += 1;
            let need_rescale = m_blk.is_finite() && (!m_scale.is_finite() || m_blk > m_scale + tau);
            let m_new = if need_rescale {
                m_scale.max(m_blk)
            } else {
                m_scale
            };
            if need_rescale && m_scale.is_finite() {
                stats.rescales_executed += 1;
                let alpha = fa4_fast_exp2_f32(m_scale - m_new);
                for o in &mut o_acc {
                    *o *= alpha;
                }
                l *= alpha;
            } else if !need_rescale && m_scale.is_finite() {
                stats.rescales_skipped += 1;
            }

            for j in 0..n_valid {
                let p = fa4_fast_exp2_f32(scores[j] - m_new);
                l += p;
                let v_row = &v[(k0 + j) * head_dim..(k0 + j + 1) * head_dim];
                for d in 0..head_dim {
                    o_acc[d] = p.mul_add(v_row[d], o_acc[d]);
                }
            }
            m_scale = m_new;
            k0 = k_end;
        }

        if l > 0.0 {
            let inv_l = 1.0 / l;
            for d in 0..head_dim {
                out[qi * head_dim + d] = o_acc[d] * inv_l;
            }
            lse[qi] = m_scale * ln2 + l.max(1e-30).ln();
        }
    }

    Ok((out, lse, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_causal_sdpa_f64(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        let mut out = vec![0.0_f32; seq_q * head_dim];
        let mut lse = vec![0.0_f32; seq_q];
        for qi in 0..seq_q {
            let k_lim = (qi + 1).min(seq_k);
            let mut s = vec![0.0_f64; k_lim];
            let mut m = f64::NEG_INFINITY;
            for j in 0..k_lim {
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += f64::from(q[qi * head_dim + d]) * f64::from(k[j * head_dim + d]);
                }
                s[j] = dot * scale;
                if s[j] > m {
                    m = s[j];
                }
            }
            let mut sum_exp = 0.0_f64;
            let mut acc = vec![0.0_f64; head_dim];
            for j in 0..k_lim {
                let w = (s[j] - m).exp();
                sum_exp += w;
                for d in 0..head_dim {
                    acc[d] += w * f64::from(v[j * head_dim + d]);
                }
            }
            for d in 0..head_dim {
                out[qi * head_dim + d] = (acc[d] / sum_exp) as f32;
            }
            lse[qi] = (m + sum_exp.ln()) as f32;
        }
        (out, lse)
    }

    #[test]
    fn test_fa4_fast_exp2_accuracy_and_boundaries() {
        assert_eq!(fa4_fast_exp2_f32(0.0), 1.0);
        assert_eq!(fa4_fast_exp2_f32(f32::NEG_INFINITY), 0.0);
        assert_eq!(fa4_fast_exp2_f32(-126.0), 0.0);
        assert_eq!(fa4_fast_exp2_f32(-500.0), 0.0);
        assert!(fa4_fast_exp2_f32(127.0).is_finite());
        assert!(fa4_fast_exp2_f32(f32::INFINITY).is_infinite());
        assert!(fa4_fast_exp2_f32(f32::NAN).is_nan());

        let mut max_rel = 0.0_f64;
        for step in -1200..=160 {
            let x = (step as f32) * 0.1;
            let got = f64::from(fa4_fast_exp2_f32(x));
            let exact = f64::from(x).exp2();
            let rel = (got - exact).abs() / exact.max(1e-38);
            if rel > max_rel {
                max_rel = rel;
            }
        }
        assert!(
            max_rel < 2.0e-4,
            "FA4 fast exp2 max relative error too high: {max_rel:.3e}"
        );
    }

    #[test]
    fn test_fa4_conditional_rescaling_matches_exact_sdpa_and_skips_rescales() {
        let seq = 128;
        let hd = 32;
        let mut q = vec![0.0_f32; seq * hd];
        let mut k = vec![0.0_f32; seq * hd];
        let mut v = vec![0.0_f32; seq * hd];
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next_f = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let bits = (seed >> 40) as f32 / ((1_u32 << 24) as f32);
            (bits - 0.5) * 2.0
        };
        for x in &mut q {
            *x = next_f();
        }
        for x in &mut k {
            *x = next_f();
        }
        for x in &mut v {
            *x = next_f();
        }
        // Inject late-block high-magnitude outlier keys so BOTH rescaling AND skip paths execute!
        for pos in [40_usize, 88, 115] {
            for d in 0..hd {
                k[pos * hd + d] = q[(seq - 1) * hd + d] * 1.8;
            }
        }

        let (ref_out, ref_lse) = exact_causal_sdpa_f64(&q, &k, &v, seq, seq, hd);
        let (fa4_out, fa4_lse, stats) =
            fa4_causal_sdpa_reference_f32(&q, &k, &v, seq, seq, hd, 16, FA4_RESCALE_TAU)
                .expect("valid sdpa");

        let max_out_err = ref_out
            .iter()
            .zip(&fa4_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_lse_err = ref_lse
            .iter()
            .zip(&fa4_lse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            max_out_err < 1.5e-4,
            "FA4 conditional rescale output drift too large: {max_out_err:.3e}"
        );
        assert!(
            max_lse_err < 1.5e-4,
            "FA4 conditional rescale LSE drift too large: {max_lse_err:.3e}"
        );
        assert!(
            stats.rescales_executed > 0,
            "expected outlier keys to trigger rescaling path, got {stats:?}"
        );
        assert!(
            stats.rescales_skipped > stats.rescales_executed * 3,
            "expected conditional rescaling to skip >75% of rescales, got {stats:?}"
        );

        // Input validation guards reject invalid shapes / tau cleanly without panic.
        assert!(fa4_causal_sdpa_reference_f32(&q, &k, &v, seq, seq, 0, 16, 4.0).is_err());
        assert!(fa4_causal_sdpa_reference_f32(&q, &k, &v, seq, seq, hd, 16, f32::NAN).is_err());
        assert!(fa4_causal_sdpa_reference_f32(&q[..4], &k, &v, seq, seq, hd, 16, 4.0).is_err());
    }
}
