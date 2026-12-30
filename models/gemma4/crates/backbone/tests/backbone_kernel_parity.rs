//! GPU kernel parity tests for `gemma4-backbone` (`clade:DES-479` Phase 2):
//! - Zero-copy ring-buffered `causal_ring_sdpa` (prefill, single-pass decode, 2-pass Split-KV)
//!   across wrapped sliding windows (16 / 512 / 1024)
//! - Fused `rmsnorm_residual_add_rmsnorm` and `rmsnorm_residual_add_scaled`
//! - 3-pass GPU 65,536-bin BF16 histogram top-k / top-p + softcap sampling
#![forbid(unsafe_code)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_tests {
    use std::sync::Arc;

    use half::bf16;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
    use tensa_gemma4_backbone::{
        Gemma4Kernels, HISTOGRAM_BYTES,
        params::{CausalRingSdpaParams, GemmaSampleParams},
        sdpa_split_partial_bytes,
    };
    use tensa_metal::MetalContext;

    fn pseudo_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
                bf16::from_f32((u * 2.0 - 1.0) * scale)
            })
            .collect()
    }

    fn bf16_bytes(vals: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_bf16(bytes: &[u8]) -> Vec<bf16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_ring_sdpa(
        q: &[bf16],
        k_ring: &[bf16],
        v_ring: &[bf16],
        q_len: usize,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        query_start_pos: usize,
        sliding_window: usize,
        ring_capacity: usize,
        scale: f32,
    ) -> Vec<f32> {
        let gqa = n_heads / kv_heads;
        let mut out = vec![0.0_f32; q_len * n_heads * head_dim];
        for qi in 0..q_len {
            let k_end = query_start_pos + qi + 1;
            let k_start = if sliding_window > 0 && k_end > sliding_window {
                k_end - sliding_window
            } else {
                0
            };
            for h in 0..n_heads {
                let kvh = h / gqa;
                let q_off = (qi * n_heads + h) * head_dim;
                let mut scores = Vec::with_capacity(k_end - k_start);
                let mut max_s = f32::NEG_INFINITY;
                for ki in k_start..k_end {
                    let phys = if ring_capacity > 0 {
                        ki % ring_capacity
                    } else {
                        ki
                    };
                    let k_off = (phys * kv_heads + kvh) * head_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot += q[q_off + d].to_f32() * k_ring[k_off + d].to_f32();
                    }
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push((phys, s));
                }
                let mut denom = 0.0_f32;
                let mut acc = vec![0.0_f32; head_dim];
                for (phys, s) in scores {
                    let w = (s - max_s).exp();
                    denom += w;
                    let v_off = (phys * kv_heads + kvh) * head_dim;
                    for d in 0..head_dim {
                        acc[d] += w * v_ring[v_off + d].to_f32();
                    }
                }
                for d in 0..head_dim {
                    out[q_off + d] = acc[d] / denom;
                }
            }
        }
        out
    }

    #[test]
    fn test_should_match_cpu_for_wrapped_ring_sdpa_prefill_and_split_kv_decode() -> Result<()> {
        let dev = Arc::new(MetalContext::new()?);
        let kernels = Gemma4Kernels::load(dev.as_ref())?;

        // Test 1: Wrapped sliding ring prefill (window=16, query_start_pos=24, q_len=6, GQA 8:2)
        // Test 2: Wrapped sliding ring Split-KV decode (window=512, q_pos=700, q_len=1, GQA 8:1)
        // Test 3: Linear full-attention Split-KV decode (window=0, q_pos=300, q_len=1, D=512, GQA
        // 8:2)
        let cases = [
            (
                6_usize, 8_usize, 2_usize, 256_usize, 24_usize, 16_usize, 16_usize,
            ),
            (1, 8, 1, 256, 700, 512, 512),
            (1, 8, 2, 512, 300, 0, 0),
        ];

        for (q_len, n_heads, kv_heads, hd, q_start, sw, ring_cap) in cases {
            let kv_rows = if ring_cap > 0 {
                ring_cap
            } else {
                q_start + q_len
            };
            let q = pseudo_bf16(q_len * n_heads * hd, 101 + hd as u64, 0.25);
            let k_ring = pseudo_bf16(kv_rows * kv_heads * hd, 202 + q_start as u64, 0.25);
            let v_ring = pseudo_bf16(kv_rows * kv_heads * hd, 303 + sw as u64, 0.25);

            let q_buf = dev.device_buffer_from_slice(&bf16_bytes(&q))?;
            let k_buf = dev.device_buffer_from_slice(&bf16_bytes(&k_ring))?;
            let v_buf = dev.device_buffer_from_slice(&bf16_bytes(&v_ring))?;
            let out_buf = dev.alloc_buffer(q_len * n_heads * hd * 2, Placement::Host)?;
            let part_buf =
                dev.alloc_buffer(sdpa_split_partial_bytes(n_heads, hd), Placement::Device)?;

            let mut batch = dev.begin_batch()?;
            kernels.causal_ring_sdpa(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                out_buf.view(),
                Some(part_buf.view()),
                CausalRingSdpaParams {
                    q_len: q_len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_heads as u32,
                    head_dim: hd as u32,
                    query_start_pos: q_start as u32,
                    sliding_window: sw as u32,
                    ring_capacity: ring_cap as u32,
                    scale: 1.0,
                },
            )?;
            batch.commit_and_wait()?;

            let gpu = bytes_to_bf16(out_buf.as_bytes()?);
            let cpu = cpu_ring_sdpa(
                &q, &k_ring, &v_ring, q_len, n_heads, kv_heads, hd, q_start, sw, ring_cap, 1.0,
            );
            let mut max_diff = 0.0_f32;
            for (g, c) in gpu.iter().zip(cpu.iter()) {
                max_diff = max_diff.max((g.to_f32() - c).abs());
            }
            assert!(
                max_diff <= 2e-2,
                "ring SDPA mismatch (q_len={q_len}, hd={hd}, sw={sw}, q_start={q_start}): \
                 max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_should_match_unfused_fused_residual_norms() -> Result<()> {
        let dev = Arc::new(MetalContext::new()?);
        let kernels = Gemma4Kernels::load(dev.as_ref())?;
        let s = 5_usize;
        let d = 256_usize;
        let eps = 1e-6_f32;
        let scalar = 0.85_f32;

        let hidden = pseudo_bf16(s * d, 11, 0.5);
        let delta = pseudo_bf16(s * d, 22, 0.4);
        let post_w = pseudo_bf16(d, 33, 1.0);
        let pre_w = pseudo_bf16(d, 44, 1.0);

        let h_fused = dev.device_buffer_from_slice(&bf16_bytes(&hidden))?;
        let h_ref = dev.device_buffer_from_slice(&bf16_bytes(&hidden))?;
        let d_buf = dev.device_buffer_from_slice(&bf16_bytes(&delta))?;
        let pw_buf = dev.device_buffer_from_slice(&bf16_bytes(&post_w))?;
        let prw_buf = dev.device_buffer_from_slice(&bf16_bytes(&pre_w))?;
        let tmp_buf = dev.alloc_buffer(s * d * 2, Placement::Device)?;
        let out_fused = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let out_ref = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let h_fused_host = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let h_ref_host = dev.alloc_buffer(s * d * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        kernels.rmsnorm_residual_add_rmsnorm(
            &mut batch,
            h_fused.view(),
            d_buf.view(),
            pw_buf.view(),
            prw_buf.view(),
            out_fused.view(),
            s as u32,
            d as u32,
            eps,
            scalar,
        )?;
        // Reference unfused sequence
        kernels.rmsnorm(
            &mut batch,
            d_buf.view(),
            Some(pw_buf.view()),
            tmp_buf.view(),
            s as u32,
            d as u32,
            eps,
        )?;
        batch.barrier()?;
        kernels.residual_add_rmsnorm(
            &mut batch,
            h_ref.view(),
            tmp_buf.view(),
            prw_buf.view(),
            out_ref.view(),
            s as u32,
            d as u32,
            eps,
            scalar,
        )?;
        batch.barrier()?;
        kernels.scatter_rows(
            &mut batch,
            h_fused.view(),
            h_fused_host.view(),
            s as u32,
            d as u32,
            0,
        )?;
        kernels.scatter_rows(
            &mut batch,
            h_ref.view(),
            h_ref_host.view(),
            s as u32,
            d as u32,
            0,
        )?;
        batch.commit_and_wait()?;

        let f_out = bytes_to_bf16(out_fused.as_bytes()?);
        let r_out = bytes_to_bf16(out_ref.as_bytes()?);
        let f_h = bytes_to_bf16(h_fused_host.as_bytes()?);
        let r_h = bytes_to_bf16(h_ref_host.as_bytes()?);
        let max_out_diff = f_out
            .iter()
            .zip(r_out.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        let max_h_diff = f_h
            .iter()
            .zip(r_h.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_out_diff <= 2e-2 && max_h_diff <= 1e-2,
            "max_out_diff={max_out_diff} max_h_diff={max_h_diff}"
        );
        Ok(())
    }

    #[test]
    fn test_should_match_masked_cpu_greedy_and_nucleus_after_softcap() -> Result<()> {
        let dev = MetalContext::new()?;
        let kernels = Gemma4Kernels::load(&dev)?;
        let mut scores = vec![bf16::from_f32(100.0); 67];
        scores[31] = bf16::from_f32(-1.0);
        scores[66] = bf16::from_f32(-2.0);
        let mask = dev.device_buffer_from_slice(&[1u32 << 31, 0, 4])?;
        let hist = dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?;
        let out = dev.alloc_buffer(4, Placement::Host)?;
        // Without softcapping the first weight is 0.731. With cap=1 in f32 it is ~0.55.
        // Denied tokens hold 100.0 (and -inf in a second pass) and must be excluded via NaN.
        let capped = |i: usize| scores[i].to_f32().tanh();
        let first_weight = 1.0 / (1.0 + (capped(66) - capped(31)).exp());
        for (top_k, top_p, draw) in [(1, 1.0, 0.95), (2, 1.0, 0.2), (2, 1.0, 0.65), (2, 0.5, 0.9)] {
            let expected = if top_k == 1 || top_p <= first_weight || draw < first_weight {
                31_u32
            } else {
                66
            };
            let logits = dev.device_buffer_from_slice(&bf16_bytes(&scores))?;
            let mut params = GemmaSampleParams {
                vocab: 67,
                top_k,
                top_p,
                draw,
                softcap: 1.0,
                inv_temp: 1.0,
                _pad0: 0,
                _pad1: 0,
            };
            let mut batch = dev.begin_batch()?;
            kernels.mask_logits(&mut batch, logits.view(), mask.view(), params)?;
            batch.barrier()?;
            if top_k == 1 {
                params.softcap = 0.0;
            }
            kernels.sample_histogram(&mut batch, logits.view(), hist.view(), out.view(), params)?;
            batch.commit_and_wait()?;
            assert_eq!(out.read_scalar::<u32>(0)?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_should_preserve_bf16_logit_ordering_for_masked_greedy_with_softcap() -> Result<()> {
        let dev = MetalContext::new()?;
        let kernels = Gemma4Kernels::load(&dev)?;
        let hist = dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?;
        let out = dev.alloc_buffer(4, Placement::Host)?;

        // With softcap=30, BF16 logits 31.5 and 31.625 (and 80.0 vs 100.0) collapse into
        // identical BF16 bins if softcapped before histogramming. Skipping softcap on the
        // masked greedy path preserves exact BF16 ordering even when the higher score has a
        // larger token ID and denied tokens have larger logits (500.0).
        for (lo_id, lo_val, hi_id, hi_val) in [
            (10usize, 31.5_f32, 40usize, 31.625_f32),
            (5usize, 80.0_f32, 60usize, 100.0_f32),
        ] {
            let mut scores = vec![bf16::from_f32(500.0); 67];
            scores[lo_id] = bf16::from_f32(lo_val);
            scores[hi_id] = bf16::from_f32(hi_val);
            let mut mask_words = [0u32; 3];
            mask_words[lo_id / 32] |= 1u32 << (lo_id % 32);
            mask_words[hi_id / 32] |= 1u32 << (hi_id % 32);

            let logits = dev.device_buffer_from_slice(&bf16_bytes(&scores))?;
            let mask = dev.device_buffer_from_slice(&mask_words)?;
            let mut params = GemmaSampleParams {
                vocab: 67,
                top_k: 1,
                top_p: 1.0,
                draw: 0.0,
                softcap: 30.0,
                inv_temp: 1.0,
                _pad0: 0,
                _pad1: 0,
            };
            let mut batch = dev.begin_batch()?;
            kernels.mask_logits(&mut batch, logits.view(), mask.view(), params)?;
            batch.barrier()?;
            params.softcap = 0.0;
            kernels.sample_histogram(&mut batch, logits.view(), hist.view(), out.view(), params)?;
            batch.commit_and_wait()?;
            assert_eq!(
                out.read_scalar::<u32>(0)?,
                hi_id as u32,
                "expected higher BF16 logit token {hi_id} ({hi_val}) over {lo_id} ({lo_val})"
            );
        }
        Ok(())
    }

    #[test]
    fn test_should_match_cpu_nucleus_sampling_with_softcapping_and_ties() -> Result<()> {
        let dev = Arc::new(MetalContext::new()?);
        let kernels = Gemma4Kernels::load(dev.as_ref())?;
        let vocab = 1024_usize;
        let mut logits = vec![bf16::from_f32(-10.0); vocab];
        // Plant 3 top logits: token 700 = 8.0, token 200 = 8.0 (exact tie!), token 900 = 7.5
        logits[200] = bf16::from_f32(8.0);
        logits[700] = bf16::from_f32(8.0);
        logits[900] = bf16::from_f32(7.5);

        let logits_buf = dev.device_buffer_from_slice(&bf16_bytes(&logits))?;
        let hist_buf = dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?;
        let out_tok = dev.alloc_buffer(4, Placement::Host)?;

        // With top_k = 2 and softcap = 30.0, only tokens {200, 700} are eligible (equal weight).
        // draw = 0.1 -> rank 0 -> token 200; draw = 0.9 -> rank 1 -> token 700.
        for (draw, expected) in [(0.1_f32, 200_u32), (0.9_f32, 700_u32)] {
            let mut batch = dev.begin_batch()?;
            kernels.sample_histogram(
                &mut batch,
                logits_buf.view(),
                hist_buf.view(),
                out_tok.view(),
                GemmaSampleParams {
                    vocab: vocab as u32,
                    top_k: 2,
                    softcap: 30.0,
                    inv_temp: 1.0,
                    top_p: 1.0,
                    draw,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            batch.commit_and_wait()?;
            let got: u32 = out_tok.read_scalar(0)?;
            assert_eq!(got, expected, "draw={draw}");
        }

        // +Inf logit with softcap = 0.0 must not propagate NaN; must select the +Inf token.
        let mut inf_logits = vec![bf16::from_f32(-2.0); vocab];
        inf_logits[517] = bf16::from_f32(f32::INFINITY);
        let inf_buf = dev.device_buffer_from_slice(&bf16_bytes(&inf_logits))?;
        let mut batch = dev.begin_batch()?;
        kernels.sample_histogram(
            &mut batch,
            inf_buf.view(),
            hist_buf.view(),
            out_tok.view(),
            GemmaSampleParams {
                vocab: vocab as u32,
                top_k: 8,
                softcap: 0.0,
                inv_temp: 1.0,
                top_p: 0.95,
                draw: 0.5,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.commit_and_wait()?;
        let got_inf: u32 = out_tok.read_scalar(0)?;
        assert_eq!(got_inf, 517);
        Ok(())
    }

    #[test]
    fn test_should_match_token_by_token_when_chunked_write_crosses_sliding_window() -> Result<()> {
        use tensa_gemma4_backbone::params::QkvWriteKvParams;

        let dev = Arc::new(MetalContext::new()?);
        let kernels = Gemma4Kernels::load(dev.as_ref())?;

        let sw = 16_usize;
        let chunk = 12_usize;
        let ring_cap = sw + chunk;
        let total = 36_usize;
        let n_heads = 4_usize;
        let kv_heads = 2_usize;
        let hd = 256_usize;
        let qkv_stride = (n_heads + 2 * kv_heads) * hd;

        let qkv = pseudo_bf16(total * qkv_stride, 777, 0.25);
        let q_norm = vec![bf16::from_f32(1.0); hd];
        let k_norm = vec![bf16::from_f32(1.0); hd];
        let cos = vec![1.0_f32; total * (hd / 2)];
        let sin = vec![0.0_f32; total * (hd / 2)];

        let qkv_buf = dev.device_buffer_from_slice(&bf16_bytes(&qkv))?;
        let qn_buf = dev.device_buffer_from_slice(&bf16_bytes(&q_norm))?;
        let kn_buf = dev.device_buffer_from_slice(&bf16_bytes(&k_norm))?;
        let cos_buf = dev.device_buffer_from_slice(&cos)?;
        let sin_buf = dev.device_buffer_from_slice(&sin)?;

        let run_with_chunk = |step: usize| -> Result<Vec<bf16>> {
            let k_ring = dev.alloc_buffer(ring_cap * kv_heads * hd * 2, Placement::Device)?;
            let v_ring = dev.alloc_buffer(ring_cap * kv_heads * hd * 2, Placement::Device)?;
            let q_tmp = dev.alloc_buffer(step * n_heads * hd * 2, Placement::Device)?;
            let out_tmp = dev.alloc_buffer(step * n_heads * hd * 2, Placement::Host)?;
            let mut all_out = Vec::with_capacity(total * n_heads * hd);
            let mut pos = 0_usize;
            while pos < total {
                let len = step.min(total - pos);
                let mut batch = dev.begin_batch()?;
                kernels.qkv_norm_rope_write_kv(
                    &mut batch,
                    qkv_buf.slice(pos * qkv_stride * 2, len * qkv_stride * 2)?,
                    qn_buf.view(),
                    kn_buf.view(),
                    cos_buf.view(),
                    sin_buf.view(),
                    q_tmp.view(),
                    k_ring.view(),
                    v_ring.view(),
                    QkvWriteKvParams {
                        s: len as u32,
                        start_pos: pos as u32,
                        n_heads: n_heads as u32,
                        kv_heads: kv_heads as u32,
                        head_dim: hd as u32,
                        ring_capacity: ring_cap as u32,
                        k_eq_v: 0,
                        eps: 1e-6,
                    },
                )?;
                batch.barrier()?;
                kernels.causal_ring_sdpa(
                    &mut batch,
                    q_tmp.view(),
                    k_ring.view(),
                    v_ring.view(),
                    out_tmp.view(),
                    None,
                    CausalRingSdpaParams {
                        q_len: len as u32,
                        n_heads: n_heads as u32,
                        kv_heads: kv_heads as u32,
                        head_dim: hd as u32,
                        query_start_pos: pos as u32,
                        sliding_window: sw as u32,
                        ring_capacity: ring_cap as u32,
                        scale: 1.0,
                    },
                )?;
                batch.commit_and_wait()?;
                let chunk_out = bytes_to_bf16(&out_tmp.as_bytes()?[..len * n_heads * hd * 2]);
                all_out.extend_from_slice(&chunk_out);
                pos += len;
            }
            Ok(all_out)
        };

        let out_chunked = run_with_chunk(chunk)?;
        let out_step1 = run_with_chunk(1)?;
        let max_diff = out_chunked
            .iter()
            .zip(out_step1.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "chunked ring write+SDPA diverged from token-by-token across wrap: max_diff={max_diff}"
        );
        Ok(())
    }

    #[test]
    fn test_should_match_cpu_for_bidir_window_sdpa_and_ple_proj_only() -> Result<()> {
        use tensa_gemma4_backbone::params::BidirWindowSdpaParams;

        let dev = Arc::new(MetalContext::new()?);
        let kernels = Gemma4Kernels::load(dev.as_ref())?;

        // 1. Bidirectional sliding-window SDPA (`|q - k| <= sliding_window`, GQA 4:2, head_dim=256)
        let seq = 20_usize;
        let n_heads = 4_usize;
        let kv_heads = 2_usize;
        let hd = 256_usize;
        let window = 5_usize;
        let q_h = pseudo_bf16(seq * n_heads * hd, 101, 0.25);
        let k_h = pseudo_bf16(seq * kv_heads * hd, 202, 0.25);
        let v_h = pseudo_bf16(seq * kv_heads * hd, 303, 0.5);

        let q_buf = dev.device_buffer_from_slice(&bf16_bytes(&q_h))?;
        let k_buf = dev.device_buffer_from_slice(&bf16_bytes(&k_h))?;
        let v_buf = dev.device_buffer_from_slice(&bf16_bytes(&v_h))?;
        let out_buf = dev.alloc_buffer(seq * n_heads * hd * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        kernels.bidir_window_sdpa(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            out_buf.view(),
            BidirWindowSdpaParams {
                q_len: seq as u32,
                kv_len: seq as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: hd as u32,
                sliding_window: window as u32,
                scale: 1.0,
                _pad: 0,
            },
        )?;
        batch.commit_and_wait()?;
        let gpu_out = bytes_to_bf16(&out_buf.as_bytes()?[..seq * n_heads * hd * 2]);

        let gqa = n_heads / kv_heads;
        let mut max_sdpa_diff = 0.0_f32;
        for qi in 0..seq {
            let k_start = qi.saturating_sub(window);
            let k_end = (qi + window + 1).min(seq);
            for h in 0..n_heads {
                let kvh = h / gqa;
                let q_off = (qi * n_heads + h) * hd;
                let mut scores = Vec::with_capacity(k_end - k_start);
                let mut m = f32::NEG_INFINITY;
                for ki in k_start..k_end {
                    let k_off = (ki * kv_heads + kvh) * hd;
                    let mut dot = 0.0_f32;
                    for d in 0..hd {
                        dot += q_h[q_off + d].to_f32() * k_h[k_off + d].to_f32();
                    }
                    m = m.max(dot);
                    scores.push((ki, dot));
                }
                let mut l_sum = 0.0_f32;
                let mut acc = vec![0.0_f32; hd];
                for (ki, s) in scores {
                    let w = (s - m).exp();
                    l_sum += w;
                    let v_off = (ki * kv_heads + kvh) * hd;
                    for d in 0..hd {
                        acc[d] += w * v_h[v_off + d].to_f32();
                    }
                }
                for d in 0..hd {
                    let expected = acc[d] / l_sum;
                    let got = gpu_out[q_off + d].to_f32();
                    max_sdpa_diff = max_sdpa_diff.max((expected - got).abs());
                }
            }
        }
        assert!(
            max_sdpa_diff <= 1e-2,
            "bidir_window_sdpa max_diff={max_sdpa_diff}"
        );

        // 2. Projection-only PLE (`scale -> RMSNorm -> transpose [S, L, P] -> [L, S, P]`)
        let s = 7_usize;
        let layers = 4_usize;
        let p_dim = 512_usize;
        let ctx_scale = (512.0_f32).powf(-0.5);
        let eps = 1e-6_f32;
        let ctx_h = pseudo_bf16(s * layers * p_dim, 404, 1.5);
        let norm_w_h = pseudo_bf16(p_dim, 505, 1.0);
        let ctx_buf = dev.device_buffer_from_slice(&bf16_bytes(&ctx_h))?;
        let nw_buf = dev.device_buffer_from_slice(&bf16_bytes(&norm_w_h))?;
        let ple_out_buf = dev.alloc_buffer(layers * s * p_dim * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        kernels.ple_proj_only(
            &mut batch,
            ctx_buf.view(),
            nw_buf.view(),
            ple_out_buf.view(),
            s as u32,
            layers as u32,
            p_dim as u32,
            eps,
            ctx_scale,
        )?;
        batch.commit_and_wait()?;
        let gpu_ple = bytes_to_bf16(&ple_out_buf.as_bytes()?[..layers * s * p_dim * 2]);

        let mut max_ple_diff = 0.0_f32;
        for l in 0..layers {
            for si in 0..s {
                let in_base = (si * layers + l) * p_dim;
                let out_base = (l * s + si) * p_dim;
                let scaled: Vec<f32> = (0..p_dim)
                    .map(|i| bf16::from_f32(ctx_h[in_base + i].to_f32() * ctx_scale).to_f32())
                    .collect();
                let ms = scaled.iter().map(|v| v * v).sum::<f32>() / (p_dim as f32);
                let inv_rms = (ms + eps).powf(-0.5);
                for i in 0..p_dim {
                    let expected = scaled[i] * inv_rms * norm_w_h[i].to_f32();
                    let got = gpu_ple[out_base + i].to_f32();
                    max_ple_diff = max_ple_diff.max((expected - got).abs());
                }
            }
        }
        assert!(
            max_ple_diff <= 2e-2,
            "ple_proj_only max_diff={max_ple_diff}"
        );
        Ok(())
    }

    #[test]
    fn test_should_match_quant_and_bf16_for_gemma4_marlin_linear_weight_q4_and_q8() -> Result<()> {
        use tensa_gemma4_backbone::weights::LinearWeight;

        let dev = Arc::new(MetalContext::new()?);
        let kernels = Gemma4Kernels::load(dev.as_ref())?;

        for (out_dim, in_dim, bits, group_size) in [
            (128usize, 128usize, 4u32, 64u32),
            (70, 192, 4, 64),
            (128, 128, 8, 64),
            (70, 192, 8, 32),
        ] {
            let w_bf16 = pseudo_bf16(out_dim * in_dim, 900 + bits as u64 + out_dim as u64, 0.25);
            let w_bytes = bf16_bytes(&w_bf16);
            let w_quant = LinearWeight::Quant(tensa_core::QuantWeight::from_bf16_bytes(
                dev.as_ref(),
                &w_bytes,
                out_dim,
                in_dim,
                bits,
                group_size,
            )?);
            let w_marlin = LinearWeight::from_bf16_marlin(
                dev.as_ref(),
                &w_bytes,
                out_dim,
                in_dim,
                bits,
                group_size,
            )
            .expect("from_bf16_marlin");

            for m in [1usize, 16, 64] {
                let x = pseudo_bf16(m * in_dim, 1200 + m as u64, 0.3);
                let x_buf = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
                let y_q = dev.alloc_buffer(m * out_dim * 2, Placement::Host)?;
                let y_m = dev.alloc_buffer(m * out_dim * 2, Placement::Host)?;

                let mut batch = dev.begin_batch()?;
                kernels.linear_weight_fwd(
                    &mut batch,
                    x_buf.view(),
                    &w_quant,
                    y_q.view(),
                    m as u32,
                    out_dim as u32,
                    in_dim as u32,
                )?;
                kernels.linear_weight_fwd(
                    &mut batch,
                    x_buf.view(),
                    &w_marlin,
                    y_m.view(),
                    m as u32,
                    out_dim as u32,
                    in_dim as u32,
                )?;
                batch.commit_and_wait()?;

                let got_q = bytes_to_bf16(&y_q.as_bytes()?[..m * out_dim * 2]);
                let got_m = bytes_to_bf16(&y_m.as_bytes()?[..m * out_dim * 2]);
                let max_diff = got_q
                    .iter()
                    .zip(got_m.iter())
                    .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff <= 5e-2,
                    "Gemma4 Marlin vs Quant mismatch (M={m}, N={out_dim}, K={in_dim}, \
                     bits={bits}, gs={group_size}): max_diff={max_diff}"
                );
            }
        }
        Ok(())
    }
}
