//! Numerical parity tests for [`tensa_ops::SharedQuantOps`] (`clade:DES-479` Phase 1).
#![forbid(unsafe_code)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_parity {
    use std::sync::Arc;

    use half::bf16;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, QuantWeight, Result};
    use tensa_metal::MetalContext;
    use tensa_ops::{LM_HEAD_ARGMAX_MAX_TGS, SharedOpsLibrary, SharedQuantOps};

    fn load_ops() -> Result<(Arc<MetalContext>, SharedQuantOps<MetalContext>)> {
        let dev = Arc::new(MetalContext::new()?);
        let lib = SharedOpsLibrary::load(Arc::clone(&dev))?;
        let ops = SharedQuantOps::from_library(dev.as_ref(), lib.library())?;
        Ok((dev, ops))
    }

    fn bf16_to_bytes(vals: &[bf16]) -> Vec<u8> {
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
            .map(|&c| bf16::from_le_bytes(c))
            .collect()
    }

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

    fn gelu_tanh(g: f32) -> f32 {
        let inner = (0.044_715_f32 * g * g * g + g) * 0.797_884_6_f32;
        let clamped = inner.clamp(-15.0, 15.0);
        0.5 * g * (1.0 + clamped.tanh())
    }

    #[test]
    fn test_should_match_unfused_qmv_geglu_for_q8_and_q4() -> Result<()> {
        let (dev, ops) = load_ops()?;
        for bits in [8_u32, 4_u32] {
            for group_size in [32_u32, 64_u32, 128_u32] {
                let k = 256_usize;
                let inter = 131_usize; // deliberately non-multiple of 8
                let x = pseudo_bf16(k, 11 + u64::from(bits), 0.7);
                let w_bf16 = pseudo_bf16(2 * inter * k, 97 + u64::from(group_size), 0.5);
                let w_bytes = bf16_to_bytes(&w_bf16);
                let qw = QuantWeight::from_bf16_bytes(
                    dev.as_ref(),
                    &w_bytes,
                    2 * inter,
                    k,
                    bits,
                    group_size,
                )?;

                let x_buf = dev.device_buffer_from_slice(&bf16_to_bytes(&x))?;
                let unfused_buf = dev.alloc_buffer(2 * inter * 2, Placement::Host)?;
                let fused_buf = dev.alloc_buffer(inter * 2, Placement::Host)?;

                let mut batch = dev.begin_batch()?;
                ops.linear_affine_quantized(
                    &mut batch,
                    x_buf.view(),
                    qw.as_view(),
                    unfused_buf.view(),
                    1,
                )?;
                ops.qmv_geglu_quantized(&mut batch, x_buf.view(), qw.as_view(), fused_buf.view())?;
                batch.commit_and_wait()?;

                let unfused = bytes_to_bf16(unfused_buf.as_bytes()?);
                let fused = bytes_to_bf16(fused_buf.as_bytes()?);
                for i in 0..inter {
                    let g = unfused[i].to_f32();
                    let u = unfused[inter + i].to_f32();
                    let expected = bf16::from_f32(gelu_tanh(g) * u).to_f32();
                    let actual = fused[i].to_f32();
                    let diff = (expected - actual).abs();
                    assert!(
                        diff <= 1e-2 * expected.abs().max(1.0),
                        "bits={bits} gs={group_size} i={i}: expected={expected} actual={actual} \
                         diff={diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_match_exact_lm_head_argmax_for_bf16_q8_and_q4() -> Result<()> {
        let (dev, ops) = load_ops()?;
        let k = 256_usize;
        let vocab = 4099_usize; // non-power-of-two large vocab
        let x = pseudo_bf16(k, 42, 0.5);
        let mut w_bf16 = pseudo_bf16(vocab * k, 1337, 0.25);

        // Plant a clear unique winner at a high odd index so every TG reduction path is exercised.
        let target_idx = 3197_usize;
        for c in 0..k {
            w_bf16[target_idx * k + c] = bf16::from_f32(x[c].to_f32().signum() * 1.5);
        }

        let x_buf = dev.device_buffer_from_slice(&bf16_to_bytes(&x))?;
        let w_bytes = bf16_to_bytes(&w_bf16);
        let w_buf = dev.device_buffer_from_slice(&w_bytes)?;
        let p_vals = dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
        let p_idxs = dev.alloc_buffer(LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
        let out_idx = dev.alloc_buffer(4, Placement::Host)?;

        // 1. BF16
        let mut batch = dev.begin_batch()?;
        ops.lm_head_argmax_bf16(
            &mut batch,
            x_buf.view(),
            w_buf.view(),
            p_vals.view(),
            p_idxs.view(),
            out_idx.view(),
            vocab as u32,
            k as u32,
        )?;
        batch.commit_and_wait()?;
        let got_bf16: u32 = out_idx.read_scalar(0)?;
        assert_eq!(got_bf16 as usize, target_idx);

        // 2. Q8 and Q4
        for bits in [8_u32, 4_u32] {
            let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, vocab, k, bits, 64)?;
            let mut batch = dev.begin_batch()?;
            ops.lm_head_argmax_quantized(
                &mut batch,
                x_buf.view(),
                qw.as_view(),
                p_vals.view(),
                p_idxs.view(),
                out_idx.view(),
            )?;
            batch.commit_and_wait()?;
            let got: u32 = out_idx.read_scalar(0)?;
            assert_eq!(got as usize, target_idx, "bits={bits}");
        }
        Ok(())
    }

    #[test]
    fn test_should_reject_invalid_quant_ops_arguments() -> Result<()> {
        let (dev, ops) = load_ops()?;
        let w_bytes = bf16_to_bytes(&pseudo_bf16(3 * 64, 7, 0.2));
        let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, 3, 64, 8, 64)?;
        let x_buf = dev.alloc_buffer(64 * 2, Placement::Device)?;
        let out_buf = dev.alloc_buffer(64 * 2, Placement::Device)?;
        let mut batch = dev.begin_batch()?;
        // Odd out_dim (3) must be rejected by qmv_geglu_quantized.
        let err = ops.qmv_geglu_quantized(&mut batch, x_buf.view(), qw.as_view(), out_buf.view());
        assert!(err.is_err());
        Ok(())
    }
}
