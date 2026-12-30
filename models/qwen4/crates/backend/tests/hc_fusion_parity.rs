//! Numerical parity tests for M1 HC FP32/Marlin fusion and parallel DAG branching
//! (`clade:RFC-129` M1).

use half::bf16;
use tensa_qwen4_backend::{
    CommandList, DeviceBuffer, HcNormParams, Placement, Qwen4Backend, Qwen4Kernels,
};

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    (bits - 0.5) * 2.0
}

fn make_bf16(len: usize, seed: &mut u64, scale: f32) -> Vec<bf16> {
    (0..len)
        .map(|_| bf16::from_f32(lcg_f32(seed) * scale))
        .collect()
}

#[cfg(any(feature = "cuda", target_os = "macos"))]
fn max_abs_diff(a: &[bf16], b: &[bf16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        .fold(0.0_f32, f32::max)
}

fn run_parallel_branch_smoke<B: Qwen4Backend>(ctx: B) -> Result<(), Box<dyn std::error::Error>> {
    let pipes = Qwen4Kernels::load(&ctx)?;
    let s = 2_u32;
    let hc = 4_u32;
    let d = 256_u32;
    let mut seed = 0xfeed_face_1234_5678_u64;
    let h_host = make_bf16((s * hc * d) as usize, &mut seed, 0.5);
    let w_host = make_bf16((hc * d) as usize, &mut seed, 1.0);
    let h_buf = ctx.buffer_from_slice(&h_host)?;
    let w_buf = ctx.buffer_from_slice(&w_host)?;
    let out_a = ctx.alloc_zeroed_buffer(h_host.len() * 2, Placement::Host)?;
    let out_b = ctx.alloc_zeroed_buffer(h_host.len() * 2, Placement::Host)?;
    let p = HcNormParams {
        s,
        hc,
        d,
        eps: 1e-6,
    };

    // Execute 3 times so CUDA Graph captures and replays the dual-branch DAG.
    for _ in 0..3 {
        let mut batch = ctx.begin_concurrent_batch(false)?;
        batch.parallel_branch_begin()?;
        pipes.hc_norm(&mut batch, h_buf.view(), w_buf.view(), out_a.view(), p)?;
        batch.barrier()?;
        batch.parallel_branch_next()?;
        pipes.hc_norm(&mut batch, h_buf.view(), w_buf.view(), out_b.view(), p)?;
        batch.parallel_branch_join()?;
        batch.commit_and_wait()?;
    }

    let mut a = vec![bf16::ZERO; h_host.len()];
    let mut b = vec![bf16::ZERO; h_host.len()];
    out_a.read_into(&mut a)?;
    out_b.read_into(&mut b)?;
    assert_eq!(a, b, "parallel branch outputs must match exactly");
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_hc_marlin_fusion_cuda() -> Result<(), Box<dyn std::error::Error>> {
    use tensa_core::Backend;
    use tensa_qwen4_backend::QuantWeight;
    let ctx = tensa_cuda::CudaContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    if !pipes.has_marlin() {
        return Ok(());
    }

    let s = 2_u32;
    let hc = 4_u32;
    let d = 512_u32;
    let k = hc * d;
    let n = 64_u32;
    let g = 64_u32;
    let mut seed = 0x55aa_1234_9988_7766_u64;

    let h_host = make_bf16((s * k) as usize, &mut seed, 0.5);
    let x_f32_host: Vec<f32> = (0..(s * d) as usize)
        .map(|_| lcg_f32(&mut seed) * 0.4)
        .collect();
    let inj_host = make_bf16((s * hc) as usize, &mut seed, 0.8);
    let w_norm_host = make_bf16(k as usize, &mut seed, 1.0);

    let x_f32 = ctx.buffer_from_slice(&x_f32_host)?;
    let inj = ctx.buffer_from_slice(&inj_host)?;
    let w_norm = ctx.buffer_from_slice(&w_norm_host)?;

    for bits in [4_u32, 8_u32] {
        let w_bytes = (n as usize) * (k as usize) * (bits as usize) / 8;
        let sb_len = (n as usize) * ((k / g) as usize);
        let w_raw_host: Vec<u8> = (0..w_bytes)
            .map(|i| ((i.wrapping_mul(131) ^ 0x5a) & 0xff) as u8)
            .collect();
        let s_raw_host = make_bf16(sb_len, &mut seed, 0.05);
        let b_raw_host = make_bf16(sb_len, &mut seed, 0.02);

        let qw = QuantWeight {
            w_q: ctx.buffer_from_slice(&w_raw_host)?,
            scales: ctx.buffer_from_slice(&s_raw_host)?,
            biases: ctx.buffer_from_slice(&b_raw_host)?,
            out_dim: n,
            in_dim: k,
            group_size: g,
            bits,
        };
        let mut repack_b = ctx.begin_batch()?;
        let marlin = pipes.marlin_repack_linear(&ctx, &mut repack_b, &qw)?;
        repack_b.commit_and_wait()?;

        // Reference: `hc_inject_and_norm_f32` + `qmm_marlin`
        let h_ref = ctx.buffer_from_slice(&h_host)?;
        let normed_ref = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
        let down_ref = ctx.alloc_zeroed_buffer((s * n) as usize * 2, Placement::Host)?;

        // Fused: `hc_inject_norm_down_marlin` (`inject_mode = 2` for FP32 prev_x)
        let h_in = ctx.buffer_from_slice(&h_host)?;
        let h_fused = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
        let normed_fused = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
        let down_fused = ctx.alloc_zeroed_buffer((s * n) as usize * 2, Placement::Host)?;

        let p = HcNormParams {
            s,
            hc,
            d,
            eps: 1e-6,
        };

        let mut batch = ctx.begin_batch()?;
        pipes.hc_inject_and_norm_f32(
            &mut batch,
            h_ref.view(),
            x_f32.view(),
            inj.view(),
            w_norm.view(),
            normed_ref.view(),
            p,
        )?;
        batch.barrier()?;
        pipes.qmm_marlin(
            &mut batch,
            normed_ref.view(),
            marlin.as_view(),
            down_ref.view(),
            s,
        )?;
        batch.barrier()?;
        pipes.hc_inject_norm_down_marlin(
            &mut batch,
            h_in.view(),
            h_fused.view(),
            x_f32.view(),
            inj.view(),
            w_norm.view(),
            normed_fused.view(),
            marlin.as_view(),
            down_fused.view(),
            p,
            2,
        )?;
        batch.commit_and_wait()?;

        let mut hr = vec![bf16::ZERO; (s * k) as usize];
        let mut hf = vec![bf16::ZERO; (s * k) as usize];
        h_ref.read_into(&mut hr)?;
        h_fused.read_into(&mut hf)?;
        assert_eq!(hr, hf, "bits={bits} injected h_out mismatch");

        let mut nr = vec![bf16::ZERO; (s * k) as usize];
        let mut nf = vec![bf16::ZERO; (s * k) as usize];
        normed_ref.read_into(&mut nr)?;
        normed_fused.read_into(&mut nf)?;
        assert_eq!(nr, nf, "bits={bits} normed_out mismatch");

        let mut dr = vec![bf16::ZERO; (s * n) as usize];
        let mut df = vec![bf16::ZERO; (s * n) as usize];
        down_ref.read_into(&mut dr)?;
        down_fused.read_into(&mut df)?;
        let diff = max_abs_diff(&dr, &df);
        assert!(
            diff < 2e-2,
            "bits={bits} hc_inject_norm_down_marlin down_out max diff too large: {diff}"
        );
    }

    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_execute_parallel_branch_smoke_metal() -> Result<(), Box<dyn std::error::Error>> {
    use tensa_core::Backend;
    let ctx = tensa_metal::MetalContext::open()?;
    run_parallel_branch_smoke(ctx)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_metal_2launch_hc_and_fused_lm_head_argmax()
-> Result<(), Box<dyn std::error::Error>> {
    use tensa_core::Backend;
    use tensa_qwen4_backend::{HcMixParams, QuantWeight};

    let ctx = tensa_metal::MetalContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let mut seed = 0x1357_2468_abcd_ef01_u64;

    // 1. Verify 2-launch fused HC (`hc_inject_norm[_f32]_down` + `hc_up_post_mix_presilu_m`)
    //    against separate reference (`hc_inject_and_norm[_f32]` + `qmv_or_qmm` + `hc_scale_silu` +
    //    `qmv_or_qmm` + `hc_post_mix`) across S = 1..=4, bits in {4, 6, 8}, BF16 & FP32 prev_x!
    let hc = 4_u32;
    let d = 512_u32;
    let k = hc * d;
    let lowrank = 256_u32;
    let down_dim = lowrank + hc;
    let g = 64_u32;
    for bits in [4_u32, 6_u32, 8_u32] {
        let down_bytes = (down_dim as usize) * (k as usize) * (bits as usize) / 8;
        let down_sb = (down_dim as usize) * ((k / g) as usize);
        let down_w = QuantWeight {
            w_q: ctx.buffer_from_slice(
                &(0..down_bytes)
                    .map(|i| ((i.wrapping_mul(131) ^ 0x5a) & 0xff) as u8)
                    .collect::<Vec<_>>(),
            )?,
            scales: ctx.buffer_from_slice(&make_bf16(down_sb, &mut seed, 0.04))?,
            biases: ctx.buffer_from_slice(&make_bf16(down_sb, &mut seed, 0.01))?,
            out_dim: down_dim,
            in_dim: k,
            group_size: g,
            bits,
        };
        let up_bytes = (k as usize) * (lowrank as usize) * (bits as usize) / 8;
        let up_sb = (k as usize) * ((lowrank / g) as usize);
        let up_w = QuantWeight {
            w_q: ctx.buffer_from_slice(
                &(0..up_bytes)
                    .map(|i| ((i.wrapping_mul(97) ^ 0x3c) & 0xff) as u8)
                    .collect::<Vec<_>>(),
            )?,
            scales: ctx.buffer_from_slice(&make_bf16(up_sb, &mut seed, 0.04))?,
            biases: ctx.buffer_from_slice(&make_bf16(up_sb, &mut seed, 0.01))?,
            out_dim: k,
            in_dim: lowrank,
            group_size: g,
            bits,
        };
        let w_norm = ctx.buffer_from_slice(&make_bf16(k as usize, &mut seed, 1.0))?;

        for s in [1_u32, 2_u32, 3_u32, 4_u32] {
            assert!(pipes.can_fuse_hc_splitk4(s, hc, d, lowrank, bits, bits, g, g));
            let h_host = make_bf16((s * k) as usize, &mut seed, 0.4);
            let px_host = make_bf16((s * d) as usize, &mut seed, 0.3);
            let px_f32_host: Vec<f32> = px_host.iter().map(|v| v.to_f32()).collect();
            let pinj_host = make_bf16((s * hc) as usize, &mut seed, 0.8);

            let h_in = ctx.buffer_from_slice(&h_host)?;
            let px_bf16 = ctx.buffer_from_slice(&px_host)?;
            let px_f32 = ctx.buffer_from_slice(&px_f32_host)?;
            let pinj = ctx.buffer_from_slice(&pinj_host)?;

            for use_f32 in [false, true] {
                let h_ref = ctx.buffer_from_slice(&h_host)?;
                let h_fused = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
                let normed_ref = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
                let normed_fused =
                    ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Host)?;
                let down_ref =
                    ctx.alloc_zeroed_buffer((s * down_dim) as usize * 2, Placement::Device)?;
                let w_ref =
                    ctx.alloc_zeroed_buffer((s * lowrank) as usize * 2, Placement::Device)?;
                let up_ref = ctx.alloc_zeroed_buffer((s * k) as usize * 2, Placement::Device)?;
                let hc_parts =
                    ctx.alloc_zeroed_buffer((s * hc * down_dim) as usize * 4, Placement::Device)?;
                let mixed_ref = ctx.alloc_zeroed_buffer((s * d) as usize * 2, Placement::Host)?;
                let mixed_fused = ctx.alloc_zeroed_buffer((s * d) as usize * 2, Placement::Host)?;
                let inj_ref = ctx.alloc_zeroed_buffer((s * hc) as usize * 2, Placement::Host)?;
                let inj_fused = ctx.alloc_zeroed_buffer((s * hc) as usize * 2, Placement::Host)?;

                let norm_p = HcNormParams {
                    s,
                    hc,
                    d,
                    eps: 1e-6,
                };
                let mix_p = HcMixParams {
                    s,
                    hc,
                    d,
                    lowrank,
                    down_dim,
                    emit_inject: 1,
                };

                let mut batch = ctx.begin_concurrent_batch(true)?;
                // Reference separate path (`px_f32_host` holds exact BF16-rounded values, so
                // `hc_inject_and_norm` with `px_bf16` is the exact reference for both paths).
                pipes.hc_inject_and_norm(
                    &mut batch,
                    h_ref.view(),
                    px_bf16.view(),
                    pinj.view(),
                    w_norm.view(),
                    normed_ref.view(),
                    norm_p,
                )?;
                batch.barrier()?;
                pipes.qmv_or_qmm(
                    &mut batch,
                    normed_ref.view(),
                    down_w.as_view(),
                    down_ref.view(),
                    s,
                )?;
                batch.barrier()?;
                pipes.hc_scale_silu(&mut batch, down_ref.view(), w_ref.view(), mix_p)?;
                batch.barrier()?;
                pipes.qmv_or_qmm(&mut batch, w_ref.view(), up_w.as_view(), up_ref.view(), s)?;
                batch.barrier()?;
                pipes.hc_post_mix(
                    &mut batch,
                    up_ref.view(),
                    normed_ref.view(),
                    down_ref.view(),
                    mixed_ref.view(),
                    inj_ref.view(),
                    mix_p,
                )?;
                batch.barrier()?;

                // Fused Split-K=4 2-launch path
                pipes.hc_norm_down_splitk4(
                    &mut batch,
                    h_in.view(),
                    h_fused.view(),
                    if use_f32 {
                        px_f32.view()
                    } else {
                        px_bf16.view()
                    },
                    pinj.view(),
                    w_norm.view(),
                    normed_fused.view(),
                    down_w.as_view(),
                    hc_parts.view(),
                    norm_p,
                    lowrank,
                    true,
                    use_f32,
                    true,
                )?;
                batch.barrier()?;
                pipes.hc_up_mix_splitk4(
                    &mut batch,
                    hc_parts.view(),
                    normed_fused.view(),
                    up_w.as_view(),
                    mixed_fused.view(),
                    inj_fused.view(),
                    norm_p,
                    lowrank,
                    down_dim,
                    true,
                )?;
                batch.commit_and_wait()?;

                let mut hr = vec![bf16::ZERO; (s * k) as usize];
                let mut hf = vec![bf16::ZERO; (s * k) as usize];
                h_ref.read_into(&mut hr)?;
                h_fused.read_into(&mut hf)?;
                assert_eq!(hr, hf, "bits={bits} s={s} f32={use_f32} h_out mismatch");

                let mut nr = vec![bf16::ZERO; (s * k) as usize];
                let mut nf = vec![bf16::ZERO; (s * k) as usize];
                normed_ref.read_into(&mut nr)?;
                normed_fused.read_into(&mut nf)?;
                let ndiff = max_abs_diff(&nr, &nf);
                assert!(
                    ndiff <= 1e-2,
                    "bits={bits} s={s} f32={use_f32} normed max diff {ndiff}"
                );

                let mut ir = vec![bf16::ZERO; (s * hc) as usize];
                let mut ifu = vec![bf16::ZERO; (s * hc) as usize];
                inj_ref.read_into(&mut ir)?;
                inj_fused.read_into(&mut ifu)?;
                let idiff = max_abs_diff(&ir, &ifu);
                assert!(
                    idiff <= 2e-2,
                    "bits={bits} s={s} f32={use_f32} inject max diff {idiff}"
                );

                let mut mr = vec![bf16::ZERO; (s * d) as usize];
                let mut mf = vec![bf16::ZERO; (s * d) as usize];
                mixed_ref.read_into(&mut mr)?;
                mixed_fused.read_into(&mut mf)?;
                let mdiff = max_abs_diff(&mr, &mf);
                assert!(
                    mdiff <= 2e-2,
                    "bits={bits} s={s} f32={use_f32} mixed max diff {mdiff}"
                );
            }
        }
    }

    // 2. Verify fused `lm_head + Stage-1 Tile-Argmax` bit-exact parity vs `qmv_or_qmm + argmax`
    //    across S = 1..=8, bits in {4, 6, 8}, with and without compact-to-orig vocab_map!
    let vocab = 4608_u32;
    let hidden = 512_u32;
    let c2o_host: Vec<u32> = (0..vocab).map(|i| i * 3 + 7).collect();
    let c2o_buf = ctx.buffer_from_slice(&c2o_host)?;
    for bits in [4_u32, 6_u32, 8_u32] {
        let w_bytes = (vocab as usize) * (hidden as usize) * (bits as usize) / 8;
        let sb_len = (vocab as usize) * ((hidden / g) as usize);
        let lm_w = QuantWeight {
            w_q: ctx.buffer_from_slice(
                &(0..w_bytes)
                    .map(|i| ((i.wrapping_mul(173) ^ 0xa7) & 0xff) as u8)
                    .collect::<Vec<_>>(),
            )?,
            scales: ctx.buffer_from_slice(&make_bf16(sb_len, &mut seed, 0.08))?,
            biases: ctx.buffer_from_slice(&make_bf16(sb_len, &mut seed, 0.02))?,
            out_dim: vocab,
            in_dim: hidden,
            group_size: g,
            bits,
        };
        for s in [1_u32] {
            assert!(pipes.can_fuse_lm_head_argmax(s, bits, vocab));
            let x_buf = ctx.buffer_from_slice(&make_bf16((s * hidden) as usize, &mut seed, 0.5))?;
            let logits = ctx.alloc_zeroed_buffer((s * vocab) as usize * 2, Placement::Device)?;
            let ref_ids = ctx.alloc_zeroed_buffer((s as usize) * 4, Placement::Host)?;
            let fused_ids = ctx.alloc_zeroed_buffer((s as usize) * 4, Placement::Host)?;
            for use_map in [false, true] {
                let vm = use_map.then(|| c2o_buf.view());
                let mut batch = ctx.begin_concurrent_batch(true)?;
                pipes.qmv_or_qmm(&mut batch, x_buf.view(), lm_w.as_view(), logits.view(), s)?;
                batch.barrier()?;
                pipes.argmax_bf16_mapped(
                    &mut batch,
                    logits.view(),
                    ref_ids.view(),
                    vm,
                    s,
                    vocab,
                )?;
                batch.barrier()?;
                pipes.lm_head_argmax_affine(
                    &mut batch,
                    x_buf.view(),
                    lm_w.as_view(),
                    fused_ids.view(),
                    vm,
                    s,
                )?;
                batch.commit_and_wait()?;

                let mut r_out = vec![0_u32; s as usize];
                let mut f_out = vec![0_u32; s as usize];
                ref_ids.read_into(&mut r_out)?;
                fused_ids.read_into(&mut f_out)?;
                assert_eq!(
                    r_out, f_out,
                    "bits={bits} s={s} use_map={use_map} fused lm_head argmax mismatch"
                );
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_wide_gpu_moe_router_matvec_bit_exact_metal()
-> Result<(), Box<dyn std::error::Error>> {
    use tensa_qwen4_backend::{Backend, KernelEncoder, KernelLibrary, MoeParams};

    let ctx = tensa_metal::MetalContext::open()?;
    let lib = ctx.load_qwen4_library()?;
    let k_ref = lib.kernel("moe_router_matvec_bf16_native")?;
    let k_wide = lib.kernel("moe_router_matvec_bf16_wide_native")?;

    let mut seed = 0x51a7_cafe_babe_0261_u64;
    for &(e, d) in &[(256_u32, 2048_u32), (32_u32, 512_u32)] {
        let gate_w = ctx.buffer_from_slice(&make_bf16((e * d) as usize, &mut seed, 0.25))?;
        for s in 1_u32..=4 {
            let x = ctx.buffer_from_slice(&make_bf16((s * d) as usize, &mut seed, 0.75))?;
            let out_ref = ctx.alloc_zeroed_buffer((s * e) as usize * 4, Placement::Host)?;
            let out_wide = ctx.alloc_zeroed_buffer((s * e) as usize * 4, Placement::Host)?;
            let params = MoeParams {
                s,
                d,
                i: 512,
                e,
                top_k: 8,
                g: 64,
            };

            let mut batch = ctx.begin_concurrent_batch(true)?;
            batch.set_kernel(&k_ref)?;
            batch.set_buffer(0, x.view())?;
            batch.set_buffer(1, gate_w.view())?;
            batch.set_buffer(2, out_ref.view())?;
            batch.set_bytes(3, &params)?;
            let ref_grid_y = (e as usize).div_ceil(4).div_ceil(4) * 4;
            batch.dispatch_threads((32, ref_grid_y, s as usize), (32, 4, 1))?;

            batch.set_kernel(&k_wide)?;
            batch.set_buffer(0, x.view())?;
            batch.set_buffer(1, gate_w.view())?;
            batch.set_buffer(2, out_wide.view())?;
            batch.set_bytes(3, &params)?;
            let wide_grid_y = (e as usize).div_ceil(4) * 4;
            batch.dispatch_threads((32, wide_grid_y, s as usize), (32, 4, 1))?;
            batch.commit_and_wait()?;

            let mut r = vec![0.0_f32; (s * e) as usize];
            let mut w = vec![0.0_f32; (s * e) as usize];
            out_ref.read_into(&mut r)?;
            out_wide.read_into(&mut w)?;
            let r_bits: Vec<u32> = r.iter().map(|v| v.to_bits()).collect();
            let w_bits: Vec<u32> = w.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                r_bits, w_bits,
                "wide-GPU router matvec bit-exact mismatch for e={e} d={d} s={s}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn test_should_execute_parallel_branch_and_hc_fusion_cuda() -> Result<(), Box<dyn std::error::Error>>
{
    use tensa_core::Backend;
    let ctx = tensa_cuda::CudaContext::open()?;
    run_parallel_branch_smoke(ctx)?;
    run_hc_marlin_fusion_cuda()
}
