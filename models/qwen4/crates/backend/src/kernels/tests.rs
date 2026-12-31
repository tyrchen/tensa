#[cfg(all(test, target_os = "macos"))]
mod metal3_moe_tests {
    use tensa_core::{Backend as _, CommandList as _, DeviceBuffer as _, Placement};
    use tensa_metal::MetalContext;

    use super::super::Qwen4Kernels;
    use crate::params::MoeParams;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    #[test]
    fn test_should_match_moe_split_and_clamp_extreme_bf16_on_metal3() {
        let Ok(ctx) = MetalContext::new_metal3() else {
            return;
        };
        let pipes = Qwen4Kernels::load(&ctx).expect("load Metal 3 Qwen4Kernels");

        // Exercise `S = 256` so `grouped_moe_m_tile_splits` dispatches `m_splits = 2` across
        // hot expert buckets on Metal 3 `simdgroup_half8x8`.
        const S: usize = 256;
        const D: usize = 64;
        const I: usize = 64;
        const E: usize = 4;
        const TOP_K: usize = 2;
        const G: usize = 64;

        let mut x_bf16 = vec![f32_to_bf16_bits(0.5); S * D];
        // Inject extreme BF16 activations exceeding FP16 max (65504.0) to verify clamping
        // prevents `inf * 0 = NaN` in Metal 3 `simdgroup_half8x8`.
        for (c, slot) in x_bf16.iter_mut().enumerate().take(D) {
            *slot = f32_to_bf16_bits(if c % 2 == 0 { 100_000.0 } else { -100_000.0 });
        }
        let mut top_idx = vec![0_u32; S * TOP_K];
        let mut top_w = vec![0.5_f32; S * TOP_K];
        for t in 0..S {
            // Skew heavily onto expert 0 so expert 0 gets `S = 256` tokens (`8` M-tiles) across
            // both `tgid.y` splits while experts 1..3 remain lighter.
            top_idx[t * TOP_K] = 0;
            top_idx[t * TOP_K + 1] = ((t % (E - 1)) + 1) as u32;
            top_w[t * TOP_K] = 0.6;
            top_w[t * TOP_K + 1] = 0.4;
        }

        let w_bytes_gu = vec![0x21_u8; E * I * (D / 2)];
        let s_bf16_gu = vec![f32_to_bf16_bits(0.0625); E * I * (D / G)];
        let b_bf16_gu = vec![f32_to_bf16_bits(-0.125); E * I * (D / G)];
        let w_bytes_dn = vec![0x12_u8; E * D * (I / 2)];
        let s_bf16_dn = vec![f32_to_bf16_bits(0.0625); E * D * (I / G)];
        let b_bf16_dn = vec![f32_to_bf16_bits(-0.125); E * D * (I / G)];
        let shared_out = vec![f32_to_bf16_bits(0.25); S * D];
        let shared_gate = vec![f32_to_bf16_bits(0.0); S];

        let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");
        let idx_buf = ctx.buffer_from_slice(&top_idx).expect("idx");
        let w_buf = ctx.buffer_from_slice(&top_w).expect("w");
        let gw = ctx.buffer_from_slice(&w_bytes_gu).expect("gw");
        let gs = ctx.buffer_from_slice(&s_bf16_gu).expect("gs");
        let gb = ctx.buffer_from_slice(&b_bf16_gu).expect("gb");
        let uw = ctx.buffer_from_slice(&w_bytes_gu).expect("uw");
        let us = ctx.buffer_from_slice(&s_bf16_gu).expect("us");
        let ub = ctx.buffer_from_slice(&b_bf16_gu).expect("ub");
        let dw = ctx.buffer_from_slice(&w_bytes_dn).expect("dw");
        let ds = ctx.buffer_from_slice(&s_bf16_dn).expect("ds");
        let db = ctx.buffer_from_slice(&b_bf16_dn).expect("db");
        let sh_out = ctx.buffer_from_slice(&shared_out).expect("sh_out");
        let sh_gate = ctx.buffer_from_slice(&shared_gate).expect("sh_gate");

        let offsets = ctx
            .alloc_buffer((E * 2 + 2) * 4, Placement::Device)
            .expect("offsets");
        let sorted = ctx
            .alloc_buffer(S * TOP_K * 4, Placement::Device)
            .expect("sorted");
        let inter = ctx
            .alloc_buffer(S * TOP_K * I * 2, Placement::Device)
            .expect("inter");
        let expert_out = ctx
            .alloc_buffer(S * TOP_K * D * 2, Placement::Device)
            .expect("expert_out");
        let out_combined = ctx.alloc_buffer(S * D * 2, Placement::Host).expect("out1");
        let out_split = ctx.alloc_buffer(S * D * 2, Placement::Host).expect("out2");

        let params = MoeParams {
            s: S as u32,
            d: D as u32,
            i: I as u32,
            e: E as u32,
            top_k: TOP_K as u32,
            g: G as u32,
        };

        let mut b1 = ctx.begin_concurrent_batch(true).expect("b1");
        pipes
            .moe_grouped_prefill_4b(
                &mut b1,
                x_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                gw.view(),
                gs.view(),
                gb.view(),
                uw.view(),
                us.view(),
                ub.view(),
                dw.view(),
                ds.view(),
                db.view(),
                sh_out.view(),
                sh_gate.view(),
                offsets.view(),
                sorted.view(),
                inter.view(),
                expert_out.view(),
                out_combined.view(),
                params,
            )
            .expect("moe_grouped_prefill_4b");
        b1.commit_and_wait().expect("commit b1");

        let mut b2 = ctx.begin_concurrent_batch(true).expect("b2");
        pipes
            .moe_grouped_routed_4b(
                &mut b2,
                x_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                gw.view(),
                gs.view(),
                gb.view(),
                uw.view(),
                us.view(),
                ub.view(),
                dw.view(),
                ds.view(),
                db.view(),
                offsets.view(),
                sorted.view(),
                inter.view(),
                expert_out.view(),
                params,
            )
            .expect("moe_grouped_routed_4b");
        pipes
            .moe_finish_shared(
                &mut b2,
                expert_out.view(),
                sh_out.view(),
                sh_gate.view(),
                out_split.view(),
                params,
            )
            .expect("moe_finish_shared");
        b2.commit_and_wait().expect("commit b2");

        let got1: Vec<u16> = out_combined.to_vec().expect("read out1");
        let got2: Vec<u16> = out_split.to_vec().expect("read out2");
        assert_eq!(
            got1, got2,
            "split routed + finish_shared must match prefill"
        );
        for (idx, &bits) in got1.iter().enumerate() {
            let v = bf16_bits_to_f32(bits);
            assert!(
                v.is_finite(),
                "non-finite MoE output at index {idx} (bits={bits:#06x})"
            );
        }
    }
}
