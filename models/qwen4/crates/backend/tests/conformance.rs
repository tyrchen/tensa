//! Runs the Qwen4 kernel conformance suite against `tensa-metal` (macOS) and `tensa-cuda`
//! (when the `cuda` feature is enabled).

#[cfg(target_os = "macos")]
mod metal {
    qwen4_rs_conformance::conformance_suite!(tensa_metal::MetalContext);

    #[test]
    fn test_should_match_fused_moe_topk8_bucket_sort() -> Result<(), Box<dyn std::error::Error>> {
        use qwen4_rs_backend::{
            Backend, CommandList, DeviceBuffer, KernelEncoder, MoeParams, Placement, Qwen4Kernels,
        };
        let ctx = tensa_metal::MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        assert!(
            pipes.moe_topk8_bucket_sort.is_some(),
            "Metal library must expose moe_topk8_bucket_sort_native"
        );
        for s in [1_u32, 2, 3, 4, 8] {
            let e = 256_u32;
            let top_k = 8_u32;
            let total = (s * top_k) as usize;
            let mut logits = vec![0.0_f32; (s * e) as usize];
            for (i, v) in logits.iter_mut().enumerate() {
                let h = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
                *v = ((h % 10_000) as f32) * 0.001 - 5.0;
            }
            let logits_buf = ctx.buffer_from_slice(&logits)?;

            // Reference: separate `moe_topk8` + `moe_bucket_sort`.
            let ref_idx = ctx.alloc_zeroed_buffer(total * 4, Placement::Host)?;
            let ref_w = ctx.alloc_zeroed_buffer(total * 4, Placement::Host)?;
            let ref_off = ctx.alloc_zeroed_buffer(((e * 2 + 2) * 4) as usize, Placement::Host)?;
            let ref_slots = ctx.alloc_zeroed_buffer(total * 4, Placement::Host)?;

            // Fused: single-TG `moe_topk8_bucket_sort`.
            let fus_idx = ctx.alloc_zeroed_buffer(total * 4, Placement::Host)?;
            let fus_w = ctx.alloc_zeroed_buffer(total * 4, Placement::Host)?;
            let fus_off = ctx.alloc_zeroed_buffer(((e * 2 + 2) * 4) as usize, Placement::Host)?;
            let fus_slots = ctx.alloc_zeroed_buffer(total * 4, Placement::Host)?;

            let params = MoeParams {
                s,
                d: 2048,
                i: 512,
                e,
                top_k,
                g: 64,
            };

            let mut b = ctx.begin_concurrent_batch(true)?;
            pipes.moe_topk8(&mut b, logits_buf.view(), ref_idx.view(), ref_w.view(), params)?;
            b.barrier()?;
            b.set_kernel(&pipes.moe_bucket_sort)?;
            b.set_buffer(0, ref_idx.view())?;
            b.set_buffer(1, ref_off.view())?;
            b.set_buffer(2, ref_slots.view())?;
            b.set_bytes(3, &params)?;
            b.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
            b.barrier()?;

            pipes.moe_topk8_bucket_sort(
                &mut b,
                logits_buf.view(),
                fus_idx.view(),
                fus_w.view(),
                fus_off.view(),
                fus_slots.view(),
                params,
            )?;
            b.commit_and_wait()?;

            let mut r_idx = vec![0_i32; total];
            let mut f_idx = vec![0_i32; total];
            let mut r_w = vec![0.0_f32; total];
            let mut f_w = vec![0.0_f32; total];
            let mut r_off = vec![0_u32; (e * 2 + 2) as usize];
            let mut f_off = vec![0_u32; (e * 2 + 2) as usize];
            let mut r_sl = vec![0_u32; total];
            let mut f_sl = vec![0_u32; total];
            ref_idx.read_into(&mut r_idx)?;
            fus_idx.read_into(&mut f_idx)?;
            ref_w.read_into(&mut r_w)?;
            fus_w.read_into(&mut f_w)?;
            ref_off.read_into(&mut r_off)?;
            fus_off.read_into(&mut f_off)?;
            ref_slots.read_into(&mut r_sl)?;
            fus_slots.read_into(&mut f_sl)?;

            assert_eq!(f_idx, r_idx, "S={s}: top_idx mismatch");
            for (k, (&fw, &rw)) in f_w.iter().zip(&r_w).enumerate() {
                assert!((fw - rw).abs() <= 1e-6, "S={s} k={k}: w {fw} != {rw}");
            }
            let num_active = r_off[e as usize + 1] as usize;
            assert_eq!(f_off[..=(e as usize + 1 + num_active)], r_off[..=(e as usize + 1 + num_active)], "S={s}: expert_offsets mismatch");
            // Within each expert bucket, slots form the exact same set (atomic scatter order may permute).
            for ex in 0..(e as usize) {
                let lo = r_off[ex] as usize;
                let hi = r_off[ex + 1] as usize;
                let mut rs = r_sl[lo..hi].to_vec();
                let mut fs = f_sl[lo..hi].to_vec();
                rs.sort_unstable();
                fs.sort_unstable();
                assert_eq!(fs, rs, "S={s} expert={ex}: bucket slots mismatch");
            }
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    qwen4_rs_conformance::conformance_suite!(
        #[ignore = "requires an NVIDIA GPU with CUDA driver"]
        tensa_cuda::CudaContext
    );
}
