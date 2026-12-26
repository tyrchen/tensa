//! Numerical parity test for Mega-Fused 1-Write Optimistic GDN Verify (`STEPS in {2, 3, 4}`) and
//! Sparse Reject Replay (`replay_steps in {0, 1, 2, 3}`) across FP32, FP16, and INT8 state modes
//! (`clade:RFC-132` P1).

#![cfg(feature = "cuda")]

use half::bf16;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, DeviceView, GdnParams, GdnSlotDesc,
    GdnVarlenPrefillSlotDesc, GdnVerify2SlotDesc, Placement, Qwen4Kernels,
};

const GDN_VERIFY_1WRITE_SLOT_DESC_BYTES: usize = 64;
const GDN_REPLAY_HEAD_BYTES: usize = 784;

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

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn gpu_addr<B: Backend>(buf: &B::Buffer) -> Result<u64, Box<dyn std::error::Error>> {
    buf.view()
        .gpu_address()
        .ok_or_else(|| "backend does not expose gpu_address".into())
}

fn state_bytes_for_mode(mode: u8, hv: usize, d: usize) -> usize {
    match mode {
        0 => hv * d * d * 4,
        1 => hv * d * d * 2,
        _ => hv * d * (d + 2),
    }
}

#[test]
fn test_should_match_sequential_fused_gdn_across_1write_verify_and_sparse_replay()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = tensa_cuda::CudaContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    if !pipes.has_gdn_verify_1write() {
        return Ok(());
    }

    let b = 4_u32;
    let b_u = b as usize;
    let hk = 4_u32;
    let hv = 8_u32;
    let d = 128_u32;
    let conv_k = 4_u32;
    let conv_dim = (2 * hk + hv) * d;
    let hv_d = hv * d;
    let in_stride = conv_dim + hv_d + 2 * hv;
    let conv_bytes = ((conv_k - 1) * conv_dim * 2) as usize;
    let mut seed = 0x1320_0001_55aa_33cc_u64;

    let conv_w_host = make_bf16((conv_dim * conv_k) as usize, &mut seed, 0.25);
    let a_log_host: Vec<f32> = (0..hv as usize)
        .map(|_| -1.0 + 0.5 * lcg_f32(&mut seed))
        .collect();
    let dt_bias_host = make_bf16(hv as usize, &mut seed, 0.3);
    let norm_w_host = make_bf16(d as usize, &mut seed, 0.5);

    let conv_w_buf = ctx.buffer_from_slice(&conv_w_host)?;
    let a_log_buf = ctx.buffer_from_slice(&a_log_host)?;
    let dt_bias_buf = ctx.buffer_from_slice(&dt_bias_host)?;
    let norm_w_buf = ctx.buffer_from_slice(&norm_w_host)?;

    let params = GdnParams {
        s: b,
        hk,
        hv,
        d,
        conv_k,
        in_stride,
        z_off: conv_dim,
        b_off: conv_dim + hv_d,
        a_off: conv_dim + hv_d + hv,
        use_sigmoid: 0,
        eps: 1e-6,
    };

    for state_mode in [0_u8, 1_u8, 2_u8] {
        let st_bytes = state_bytes_for_mode(state_mode, hv as usize, d as usize);
        for steps in [2_u32, 3_u32, 4_u32] {
            let steps_u = steps as usize;
            let proj_all_host = make_bf16(steps_u * b_u * (in_stride as usize), &mut seed, 0.35);
            let proj_next_host = make_bf16(b_u * (in_stride as usize), &mut seed, 0.35);
            let init_conv_hosts: Vec<Vec<bf16>> = (0..b_u)
                .map(|_| make_bf16(((conv_k - 1) * conv_dim) as usize, &mut seed, 0.2))
                .collect();

            let proj_all_buf = ctx.buffer_from_slice(&proj_all_host)?;
            let proj_next_buf = ctx.buffer_from_slice(&proj_next_host)?;

            // Allocate initial states for reference and 1-write paths (both warmed up identically
            // with 1 step so `rec_state` is non-zero before verify!).
            let mut ref_rec = Vec::with_capacity(b_u);
            let mut ref_conv = Vec::with_capacity(b_u);
            let mut w1_rec = Vec::with_capacity(b_u);
            let mut w1_spec_rec = Vec::with_capacity(b_u);
            let mut w1_prev_conv = Vec::with_capacity(b_u);
            let mut w1_new_convs: Vec<Vec<_>> = Vec::with_capacity(b_u);
            for slot_i in 0..b_u {
                ref_rec.push(ctx.alloc_zeroed_buffer(st_bytes, Placement::Device)?);
                ref_conv.push(ctx.buffer_from_slice(&init_conv_hosts[slot_i])?);
                w1_rec.push(ctx.alloc_zeroed_buffer(st_bytes, Placement::Device)?);
                w1_spec_rec.push(ctx.alloc_zeroed_buffer(st_bytes, Placement::Device)?);
                w1_prev_conv.push(ctx.buffer_from_slice(&init_conv_hosts[slot_i])?);
                let mut ncs = Vec::with_capacity(steps_u);
                for _ in 0..steps_u {
                    ncs.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
                }
                w1_new_convs.push(ncs);
            }

            // Warm both `ref_rec` and `w1_rec` with one identical `gdn_fused_step_batched` step.
            let warm_out = ctx.alloc_zeroed_buffer(b_u * (hv_d as usize) * 2, Placement::Device)?;
            let mut warm_conv_dst = Vec::with_capacity(b_u);
            let mut warm_conv_dst_w1 = Vec::with_capacity(b_u);
            for _ in 0..b_u {
                warm_conv_dst.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
                warm_conv_dst_w1.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
            }
            {
                let ref_descs: Vec<GdnSlotDesc> = (0..b_u)
                    .map(|i| {
                        Ok::<_, Box<dyn std::error::Error>>(GdnSlotDesc {
                            prev_conv: gpu_addr::<tensa_cuda::CudaContext>(&ref_conv[i])?,
                            new_conv: gpu_addr::<tensa_cuda::CudaContext>(&warm_conv_dst[i])?,
                            rec_state: gpu_addr::<tensa_cuda::CudaContext>(&ref_rec[i])?,
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let w1_descs: Vec<GdnSlotDesc> = (0..b_u)
                    .map(|i| {
                        Ok::<_, Box<dyn std::error::Error>>(GdnSlotDesc {
                            prev_conv: gpu_addr::<tensa_cuda::CudaContext>(&w1_prev_conv[i])?,
                            new_conv: gpu_addr::<tensa_cuda::CudaContext>(&warm_conv_dst_w1[i])?,
                            rec_state: gpu_addr::<tensa_cuda::CudaContext>(&w1_rec[i])?,
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let ref_desc_buf = ctx.buffer_from_slice(&ref_descs)?;
                let w1_desc_buf = ctx.buffer_from_slice(&w1_descs)?;
                let mut batch = ctx.begin_concurrent_batch(false)?;
                pipes.gdn_fused_step_batched(
                    &mut batch,
                    proj_next_buf.view(),
                    ref_desc_buf.view(),
                    conv_w_buf.view(),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    norm_w_buf.view(),
                    warm_out.view(),
                    params,
                    state_mode,
                )?;
                pipes.gdn_fused_step_batched(
                    &mut batch,
                    proj_next_buf.view(),
                    w1_desc_buf.view(),
                    conv_w_buf.view(),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    norm_w_buf.view(),
                    warm_out.view(),
                    params,
                    state_mode,
                )?;
                batch.commit_and_wait()?;
                std::mem::swap(&mut ref_conv, &mut warm_conv_dst);
                std::mem::swap(&mut w1_prev_conv, &mut warm_conv_dst_w1);
            }

            // 1. Run 1-Write Optimistic Verify for `steps`!
            let out_1w =
                ctx.alloc_zeroed_buffer(steps_u * b_u * (hv_d as usize) * 2, Placement::Host)?;
            let replay_buf = ctx.alloc_zeroed_buffer(
                (steps_u - 1) * b_u * (hv as usize) * GDN_REPLAY_HEAD_BYTES,
                Placement::Device,
            )?;
            let mut slot_table =
                ctx.alloc_zeroed_buffer(b_u * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES, Placement::Host)?;
            {
                let bytes = slot_table.as_mut_bytes()?;
                for slot_i in 0..b_u {
                    let off = slot_i * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES;
                    let write_u64 = |buf: &mut [u8], o: usize, v: u64| {
                        buf[o..o + 8].copy_from_slice(&v.to_ne_bytes());
                    };
                    write_u64(
                        bytes,
                        off,
                        gpu_addr::<tensa_cuda::CudaContext>(&w1_prev_conv[slot_i])?,
                    );
                    for s_i in 0..4_usize {
                        let nc_addr = if s_i < steps_u {
                            gpu_addr::<tensa_cuda::CudaContext>(&w1_new_convs[slot_i][s_i])?
                        } else {
                            0
                        };
                        write_u64(bytes, off + 8 + s_i * 8, nc_addr);
                    }
                    write_u64(
                        bytes,
                        off + 40,
                        gpu_addr::<tensa_cuda::CudaContext>(&w1_rec[slot_i])?,
                    );
                    write_u64(
                        bytes,
                        off + 48,
                        gpu_addr::<tensa_cuda::CudaContext>(&w1_spec_rec[slot_i])?,
                    );
                    write_u64(bytes, off + 56, 0);
                }
            }
            {
                let mut batch = ctx.begin_concurrent_batch(false)?;
                pipes.gdn_fused_verify_1write_batched(
                    &mut batch,
                    proj_all_buf.view(),
                    slot_table.view(),
                    conv_w_buf.view(),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    norm_w_buf.view(),
                    out_1w.view(),
                    replay_buf.view(),
                    params,
                    steps,
                    state_mode,
                )?;
                batch.commit_and_wait()?;
            }

            // 2. Run sequential `steps` single-step reference and save per-slot state after each
            //    step `1..=steps` to compare BOTH verify outputs AND post-replay next-step outputs!
            //    Assign distinct commit depths per slot: slot 0 -> full accept (replay 0), slot 1
            //    -> 1 step (replay 1), slot 2 -> min(2, steps-1), slot 3 -> steps-1.
            let target_depth: [usize; 4] = [steps_u, 1, 2.min(steps_u - 1), steps_u - 1];
            let replay_steps_host: Vec<u32> = target_depth
                .iter()
                .map(|&d_i| if d_i == steps_u { 0 } else { d_i as u32 })
                .collect();

            let mut ref_outs = Vec::with_capacity(steps_u * b_u * (hv_d as usize));
            let mut ref_saved_next_out = vec![vec![0.0_f32; hv_d as usize]; b_u];
            let seg_proj_bytes = b_u * (in_stride as usize) * 2;
            let step_out_buf =
                ctx.alloc_zeroed_buffer(b_u * (hv_d as usize) * 2, Placement::Host)?;
            let probe_out_buf =
                ctx.alloc_zeroed_buffer(b_u * (hv_d as usize) * 2, Placement::Host)?;
            let mut ref_conv_alt: Vec<_> = (0..b_u)
                .map(|_| ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device))
                .collect::<Result<_, _>>()?;
            let probe_rec_copies: Vec<_> = (0..b_u)
                .map(|_| ctx.alloc_zeroed_buffer(st_bytes, Placement::Device))
                .collect::<Result<_, _>>()?;
            let probe_conv_dst: Vec<_> = (0..b_u)
                .map(|_| ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device))
                .collect::<Result<_, _>>()?;

            for s_i in 0..steps_u {
                let descs: Vec<GdnSlotDesc> = (0..b_u)
                    .map(|i| {
                        Ok::<_, Box<dyn std::error::Error>>(GdnSlotDesc {
                            prev_conv: gpu_addr::<tensa_cuda::CudaContext>(&ref_conv[i])?,
                            new_conv: gpu_addr::<tensa_cuda::CudaContext>(&ref_conv_alt[i])?,
                            rec_state: gpu_addr::<tensa_cuda::CudaContext>(&ref_rec[i])?,
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let desc_buf = ctx.buffer_from_slice(&descs)?;
                let mut batch = ctx.begin_concurrent_batch(false)?;
                pipes.gdn_fused_step_batched(
                    &mut batch,
                    proj_all_buf.slice(s_i * seg_proj_bytes, seg_proj_bytes)?,
                    desc_buf.view(),
                    conv_w_buf.view(),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    norm_w_buf.view(),
                    step_out_buf.view(),
                    params,
                    state_mode,
                )?;
                batch.commit_and_wait()?;
                std::mem::swap(&mut ref_conv, &mut ref_conv_alt);

                let mut step_bf16 = vec![bf16::ZERO; b_u * (hv_d as usize)];
                step_out_buf.read_into(&mut step_bf16)?;
                ref_outs.extend(step_bf16.iter().map(|x| x.to_f32()));

                // Probe next-step output for any slot whose target commit depth equals `s_i + 1`.
                if target_depth.iter().any(|&td| td == s_i + 1) {
                    let mut cpy = ctx.begin_batch()?;
                    for i in 0..b_u {
                        pipes.copy_bf16_slice(
                            &mut cpy,
                            ref_rec[i].view(),
                            probe_rec_copies[i].view(),
                            0,
                            0,
                            (st_bytes / 2) as u32,
                        )?;
                    }
                    cpy.commit_and_wait()?;
                    let pdescs: Vec<GdnSlotDesc> = (0..b_u)
                        .map(|i| {
                            Ok::<_, Box<dyn std::error::Error>>(GdnSlotDesc {
                                prev_conv: gpu_addr::<tensa_cuda::CudaContext>(&ref_conv[i])?,
                                new_conv: gpu_addr::<tensa_cuda::CudaContext>(&probe_conv_dst[i])?,
                                rec_state: gpu_addr::<tensa_cuda::CudaContext>(
                                    &probe_rec_copies[i],
                                )?,
                            })
                        })
                        .collect::<Result<_, _>>()?;
                    let pdesc_buf = ctx.buffer_from_slice(&pdescs)?;
                    let mut pbatch = ctx.begin_concurrent_batch(false)?;
                    pipes.gdn_fused_step_batched(
                        &mut pbatch,
                        proj_next_buf.view(),
                        pdesc_buf.view(),
                        conv_w_buf.view(),
                        a_log_buf.view(),
                        dt_bias_buf.view(),
                        norm_w_buf.view(),
                        probe_out_buf.view(),
                        params,
                        state_mode,
                    )?;
                    pbatch.commit_and_wait()?;
                    let mut p_bf16 = vec![bf16::ZERO; b_u * (hv_d as usize)];
                    probe_out_buf.read_into(&mut p_bf16)?;
                    for i in 0..b_u {
                        if target_depth[i] == s_i + 1 {
                            ref_saved_next_out[i] = p_bf16
                                [i * (hv_d as usize)..(i + 1) * (hv_d as usize)]
                                .iter()
                                .map(|x| x.to_f32())
                                .collect();
                        }
                    }
                }
            }

            // Compare all `steps * B` verify outputs!
            let mut w1_bf16 = vec![bf16::ZERO; steps_u * b_u * (hv_d as usize)];
            out_1w.read_into(&mut w1_bf16)?;
            let w1_f32: Vec<f32> = w1_bf16.iter().map(|x| x.to_f32()).collect();
            let verify_cos = cosine_sim(&w1_f32, &ref_outs);
            let min_cos = if state_mode == 2 { 0.999 } else { 0.99999 };
            assert!(
                verify_cos > min_cos,
                "1-write verify parity failed (mode={state_mode}, steps={steps}): \
                 cos={verify_cos:.6}"
            );

            // 3. Unconditionally swap `w1_rec <-> w1_spec_rec`, run Sparse Reject Replay, and probe
            //    the next step on every slot (`replay_steps` in {0, 1, 2, 3})!
            for i in 0..b_u {
                std::mem::swap(&mut w1_rec[i], &mut w1_spec_rec[i]);
            }
            let replay_steps_buf = ctx.buffer_from_slice(&replay_steps_host)?;
            let replay_descs: Vec<GdnVerify2SlotDesc> = (0..b_u)
                .map(|i| {
                    Ok::<_, Box<dyn std::error::Error>>(GdnVerify2SlotDesc {
                        rec_state: gpu_addr::<tensa_cuda::CudaContext>(&w1_spec_rec[i])?,
                        spec_state: gpu_addr::<tensa_cuda::CudaContext>(&w1_rec[i])?,
                    })
                })
                .collect::<Result<_, _>>()?;
            let replay_desc_buf = ctx.buffer_from_slice(&replay_descs)?;
            {
                let mut batch = ctx.begin_concurrent_batch(false)?;
                pipes.gdn_reject_replay_batched(
                    &mut batch,
                    replay_buf.view(),
                    replay_desc_buf.view(),
                    replay_steps_buf.view(),
                    params,
                    state_mode,
                )?;
                batch.commit_and_wait()?;
            }

            // Now run one follow-up step using committed `(w1_new_convs[i][depth-1], w1_rec[i])`!
            let next_descs: Vec<GdnSlotDesc> = (0..b_u)
                .map(|i| {
                    let conv_idx = target_depth[i] - 1;
                    Ok::<_, Box<dyn std::error::Error>>(GdnSlotDesc {
                        prev_conv: gpu_addr::<tensa_cuda::CudaContext>(&w1_new_convs[i][conv_idx])?,
                        new_conv: gpu_addr::<tensa_cuda::CudaContext>(&probe_conv_dst[i])?,
                        rec_state: gpu_addr::<tensa_cuda::CudaContext>(&w1_rec[i])?,
                    })
                })
                .collect::<Result<_, _>>()?;
            let next_desc_buf = ctx.buffer_from_slice(&next_descs)?;
            {
                let mut batch = ctx.begin_concurrent_batch(false)?;
                pipes.gdn_fused_step_batched(
                    &mut batch,
                    proj_next_buf.view(),
                    next_desc_buf.view(),
                    conv_w_buf.view(),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    norm_w_buf.view(),
                    probe_out_buf.view(),
                    params,
                    state_mode,
                )?;
                batch.commit_and_wait()?;
            }
            let mut got_next_bf16 = vec![bf16::ZERO; b_u * (hv_d as usize)];
            probe_out_buf.read_into(&mut got_next_bf16)?;
            for i in 0..b_u {
                let got_slot: Vec<f32> = got_next_bf16
                    [i * (hv_d as usize)..(i + 1) * (hv_d as usize)]
                    .iter()
                    .map(|x| x.to_f32())
                    .collect();
                let next_cos = cosine_sim(&got_slot, &ref_saved_next_out[i]);
                assert!(
                    next_cos > min_cos,
                    "post-replay next-step parity failed (mode={state_mode}, steps={steps}, \
                     slot={i}, replay={}): cos={next_cos:.6}",
                    replay_steps_host[i]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_should_match_sequential_gdn_prefill_across_varlen_batched_modes()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = tensa_cuda::CudaContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    if !pipes.has_gdn_varlen_prefill() {
        return Ok(());
    }

    let lens: [u32; 5] = [1, 2, 3, 17, 45];
    let b = lens.len() as u32;
    let b_u = lens.len();
    let mut offsets = Vec::with_capacity(b_u);
    let mut total_s = 0_usize;
    for &l in &lens {
        offsets.push(total_s);
        total_s += l as usize;
    }

    let hk = 4_u32;
    let hv = 8_u32;
    let d = 128_u32;
    let conv_k = 4_u32;
    let conv_dim = (2 * hk + hv) * d;
    let hv_d = hv * d;
    let in_stride = conv_dim + hv_d + 2 * hv;
    let conv_bytes = ((conv_k - 1) * conv_dim * 2) as usize;
    let mut seed = 0x1320_9999_a55a_1122_u64;

    let conv_w_host = make_bf16((conv_dim * conv_k) as usize, &mut seed, 0.25);
    let a_log_host: Vec<f32> = (0..hv as usize)
        .map(|_| -1.0 + 0.5 * lcg_f32(&mut seed))
        .collect();
    let dt_bias_host = make_bf16(hv as usize, &mut seed, 0.3);
    let norm_w_host = make_bf16(d as usize, &mut seed, 0.5);
    let proj_all_host = make_bf16(total_s * (in_stride as usize), &mut seed, 0.3);
    let proj_next_host = make_bf16(b_u * (in_stride as usize), &mut seed, 0.3);

    let conv_w_buf = ctx.buffer_from_slice(&conv_w_host)?;
    let a_log_buf = ctx.buffer_from_slice(&a_log_host)?;
    let dt_bias_buf = ctx.buffer_from_slice(&dt_bias_host)?;
    let norm_w_buf = ctx.buffer_from_slice(&norm_w_host)?;
    let proj_all_buf = ctx.buffer_from_slice(&proj_all_host)?;
    let proj_next_buf = ctx.buffer_from_slice(&proj_next_host)?;

    for state_mode in [0_u8, 1_u8, 2_u8] {
        let st_bytes = state_bytes_for_mode(state_mode, hv as usize, d as usize);
        let min_cos = if state_mode == 2 { 0.995 } else { 0.9995 };
        for zero_init in [true, false] {
            let mut ref_rec = Vec::with_capacity(b_u);
            let mut ref_conv_in = Vec::with_capacity(b_u);
            let mut ref_conv_out = Vec::with_capacity(b_u);
            let mut var_rec = Vec::with_capacity(b_u);
            let mut var_conv_in = Vec::with_capacity(b_u);
            let mut var_conv_out = Vec::with_capacity(b_u);

            for _ in 0..b_u {
                ref_rec.push(ctx.alloc_zeroed_buffer(st_bytes, Placement::Device)?);
                ref_conv_in.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
                ref_conv_out.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
                if zero_init {
                    // Deliberately poison initial buffers with non-zero bytes to prove
                    // `zero_init = 1` never reads initial `rec_state` or `conv_in`!
                    let mut dirty_rec = ctx.alloc_buffer(st_bytes, Placement::Device)?;
                    ctx.fill_u32_buffer(&mut dirty_rec, 0x3f80_3f80)?;
                    let mut dirty_conv = ctx.alloc_buffer(conv_bytes, Placement::Device)?;
                    ctx.fill_u32_buffer(&mut dirty_conv, 0x3f80_3f80)?;
                    var_rec.push(dirty_rec);
                    var_conv_in.push(dirty_conv);
                } else {
                    var_rec.push(ctx.alloc_zeroed_buffer(st_bytes, Placement::Device)?);
                    var_conv_in.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
                }
                var_conv_out.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
            }

            // When testing `zero_init == false` (continuation after prefix cache hit), warm both
            // sets identically with 1 step so `rec_state` & `conv_in` are non-zero.
            if !zero_init {
                let warm_proj = make_bf16(b_u * (in_stride as usize), &mut seed, 0.25);
                let warm_proj_buf = ctx.buffer_from_slice(&warm_proj)?;
                let warm_out =
                    ctx.alloc_zeroed_buffer(b_u * (hv_d as usize) * 2, Placement::Device)?;
                let mut ref_warm_in = Vec::with_capacity(b_u);
                let mut var_warm_in = Vec::with_capacity(b_u);
                for _ in 0..b_u {
                    let init_c = make_bf16(((conv_k - 1) * conv_dim) as usize, &mut seed, 0.2);
                    ref_warm_in.push(ctx.buffer_from_slice(&init_c)?);
                    var_warm_in.push(ctx.buffer_from_slice(&init_c)?);
                }
                let warm_p = GdnParams {
                    s: b,
                    hk,
                    hv,
                    d,
                    conv_k,
                    in_stride,
                    z_off: conv_dim,
                    b_off: conv_dim + hv_d,
                    a_off: conv_dim + hv_d + hv,
                    use_sigmoid: 0,
                    eps: 1e-6,
                };
                for (w_in, w_out, rec_set) in [
                    (&ref_warm_in, &ref_conv_in, &ref_rec),
                    (&var_warm_in, &var_conv_in, &var_rec),
                ] {
                    let descs: Vec<GdnSlotDesc> = (0..b_u)
                        .map(|i| {
                            Ok::<_, Box<dyn std::error::Error>>(GdnSlotDesc {
                                prev_conv: gpu_addr::<tensa_cuda::CudaContext>(&w_in[i])?,
                                new_conv: gpu_addr::<tensa_cuda::CudaContext>(&w_out[i])?,
                                rec_state: gpu_addr::<tensa_cuda::CudaContext>(&rec_set[i])?,
                            })
                        })
                        .collect::<Result<_, _>>()?;
                    let desc_buf = ctx.buffer_from_slice(&descs)?;
                    let mut batch = ctx.begin_concurrent_batch(false)?;
                    pipes.gdn_fused_step_batched(
                        &mut batch,
                        warm_proj_buf.view(),
                        desc_buf.view(),
                        conv_w_buf.view(),
                        a_log_buf.view(),
                        dt_bias_buf.view(),
                        norm_w_buf.view(),
                        warm_out.view(),
                        warm_p,
                        state_mode,
                    )?;
                    batch.commit_and_wait()?;
                }
            }

            // Reference path: per-prompt `gdn_pre_gbeta` + `gdn_step_only_typed` +
            // `gdn_norm_gated`.
            let q_buf =
                ctx.alloc_zeroed_buffer(total_s * (hk * d) as usize * 2, Placement::Device)?;
            let k_buf =
                ctx.alloc_zeroed_buffer(total_s * (hk * d) as usize * 2, Placement::Device)?;
            let v_buf =
                ctx.alloc_zeroed_buffer(total_s * (hv_d as usize) * 2, Placement::Device)?;
            let g_buf = ctx.alloc_zeroed_buffer(total_s * (hv as usize) * 4, Placement::Device)?;
            let beta_buf =
                ctx.alloc_zeroed_buffer(total_s * (hv as usize) * 4, Placement::Device)?;
            let y_buf =
                ctx.alloc_zeroed_buffer(total_s * (hv_d as usize) * 2, Placement::Device)?;
            let ref_out =
                ctx.alloc_zeroed_buffer(total_s * (hv_d as usize) * 2, Placement::Host)?;
            {
                let mut batch = ctx.begin_concurrent_batch(true)?;
                for pi in 0..b_u {
                    let off = offsets[pi];
                    let len = lens[pi];
                    let len_u = len as usize;
                    let gp = GdnParams {
                        s: len,
                        hk,
                        hv,
                        d,
                        conv_k,
                        in_stride,
                        z_off: conv_dim,
                        b_off: conv_dim + hv_d,
                        a_off: conv_dim + hv_d + hv,
                        use_sigmoid: 0,
                        eps: 1e-6,
                    };
                    pipes.gdn_pre_gbeta(
                        &mut batch,
                        proj_all_buf.slice(
                            off * (in_stride as usize) * 2,
                            len_u * (in_stride as usize) * 2,
                        )?,
                        ref_conv_in[pi].view(),
                        ref_conv_out[pi].view(),
                        conv_w_buf.view(),
                        a_log_buf.view(),
                        dt_bias_buf.view(),
                        q_buf.slice(off * (hk * d) as usize * 2, len_u * (hk * d) as usize * 2)?,
                        k_buf.slice(off * (hk * d) as usize * 2, len_u * (hk * d) as usize * 2)?,
                        v_buf.slice(off * (hv_d as usize) * 2, len_u * (hv_d as usize) * 2)?,
                        g_buf.slice(off * (hv as usize) * 4, len_u * (hv as usize) * 4)?,
                        beta_buf.slice(off * (hv as usize) * 4, len_u * (hv as usize) * 4)?,
                        gp,
                    )?;
                }
                batch.barrier()?;
                for pi in 0..b_u {
                    let off = offsets[pi];
                    let len = lens[pi];
                    let len_u = len as usize;
                    let gp = GdnParams {
                        s: len,
                        hk,
                        hv,
                        d,
                        conv_k,
                        in_stride,
                        z_off: conv_dim,
                        b_off: conv_dim + hv_d,
                        a_off: conv_dim + hv_d + hv,
                        use_sigmoid: 0,
                        eps: 1e-6,
                    };
                    pipes.gdn_step_only_typed(
                        &mut batch,
                        q_buf.slice(off * (hk * d) as usize * 2, len_u * (hk * d) as usize * 2)?,
                        k_buf.slice(off * (hk * d) as usize * 2, len_u * (hk * d) as usize * 2)?,
                        v_buf.slice(off * (hv_d as usize) * 2, len_u * (hv_d as usize) * 2)?,
                        g_buf.slice(off * (hv as usize) * 4, len_u * (hv as usize) * 4)?,
                        beta_buf.slice(off * (hv as usize) * 4, len_u * (hv as usize) * 4)?,
                        ref_rec[pi].view(),
                        y_buf.slice(off * (hv_d as usize) * 2, len_u * (hv_d as usize) * 2)?,
                        ref_rec[pi].view(),
                        gp,
                        state_mode,
                    )?;
                }
                batch.barrier()?;
                pipes.gdn_norm_gated(
                    &mut batch,
                    y_buf.view(),
                    proj_all_buf.view(),
                    norm_w_buf.view(),
                    ref_out.view(),
                    GdnParams {
                        s: total_s as u32,
                        hk,
                        hv,
                        d,
                        conv_k,
                        in_stride,
                        z_off: conv_dim,
                        b_off: conv_dim + hv_d,
                        a_off: conv_dim + hv_d + hv,
                        use_sigmoid: 0,
                        eps: 1e-6,
                    },
                )?;
                batch.commit_and_wait()?;
            }

            // Mega-fused varlen batched prefill path (ONE launch!).
            let var_out =
                ctx.alloc_zeroed_buffer(total_s * (hv_d as usize) * 2, Placement::Host)?;
            let var_descs: Vec<GdnVarlenPrefillSlotDesc> = (0..b_u)
                .map(|pi| {
                    Ok::<_, Box<dyn std::error::Error>>(GdnVarlenPrefillSlotDesc {
                        rec_state: gpu_addr::<tensa_cuda::CudaContext>(&var_rec[pi])?,
                        conv_in: gpu_addr::<tensa_cuda::CudaContext>(&var_conv_in[pi])?,
                        conv_out: gpu_addr::<tensa_cuda::CudaContext>(&var_conv_out[pi])?,
                        tok_off: offsets[pi] as u32,
                        tok_len: lens[pi],
                        zero_init: u32::from(zero_init),
                        _pad: 0,
                    })
                })
                .collect::<Result<_, _>>()?;
            let var_desc_buf = ctx.buffer_from_slice(&var_descs)?;
            {
                let mut batch = ctx.begin_concurrent_batch(false)?;
                pipes.gdn_varlen_prefill_batched(
                    &mut batch,
                    proj_all_buf.view(),
                    var_desc_buf.view(),
                    conv_w_buf.view(),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    norm_w_buf.view(),
                    var_out.view(),
                    GdnParams {
                        s: b,
                        hk,
                        hv,
                        d,
                        conv_k,
                        in_stride,
                        z_off: conv_dim,
                        b_off: conv_dim + hv_d,
                        a_off: conv_dim + hv_d + hv,
                        use_sigmoid: 0,
                        eps: 1e-6,
                    },
                    state_mode,
                )?;
                batch.commit_and_wait()?;
            }

            // 1. Verify prefill output parity across all tokens.
            let mut ref_out_bf16 = vec![bf16::ZERO; total_s * (hv_d as usize)];
            let mut var_out_bf16 = vec![bf16::ZERO; total_s * (hv_d as usize)];
            ref_out.read_into(&mut ref_out_bf16)?;
            var_out.read_into(&mut var_out_bf16)?;
            let ref_f32: Vec<f32> = ref_out_bf16.iter().map(|x| x.to_f32()).collect();
            let var_f32: Vec<f32> = var_out_bf16.iter().map(|x| x.to_f32()).collect();
            let out_cos = cosine_sim(&ref_f32, &var_f32);
            assert!(
                out_cos > min_cos,
                "varlen GDN prefill output mismatch (mode={state_mode}, zero_init={zero_init}): \
                 cos={out_cos:.6}"
            );

            // 2. Verify persisted `conv_out` + `rec_state` parity by running 1 follow-up decode
            //    step.
            let ref_next_out =
                ctx.alloc_zeroed_buffer(b_u * (hv_d as usize) * 2, Placement::Host)?;
            let var_next_out =
                ctx.alloc_zeroed_buffer(b_u * (hv_d as usize) * 2, Placement::Host)?;
            let mut tmp_conv_dst = Vec::with_capacity(b_u);
            for _ in 0..b_u {
                tmp_conv_dst.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
            }
            let step_p = GdnParams {
                s: b,
                hk,
                hv,
                d,
                conv_k,
                in_stride,
                z_off: conv_dim,
                b_off: conv_dim + hv_d,
                a_off: conv_dim + hv_d + hv,
                use_sigmoid: 0,
                eps: 1e-6,
            };
            for (c_in, r_st, out_b) in [
                (&ref_conv_out, &ref_rec, &ref_next_out),
                (&var_conv_out, &var_rec, &var_next_out),
            ] {
                let descs: Vec<GdnSlotDesc> = (0..b_u)
                    .map(|i| {
                        Ok::<_, Box<dyn std::error::Error>>(GdnSlotDesc {
                            prev_conv: gpu_addr::<tensa_cuda::CudaContext>(&c_in[i])?,
                            new_conv: gpu_addr::<tensa_cuda::CudaContext>(&tmp_conv_dst[i])?,
                            rec_state: gpu_addr::<tensa_cuda::CudaContext>(&r_st[i])?,
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let desc_buf = ctx.buffer_from_slice(&descs)?;
                let mut batch = ctx.begin_concurrent_batch(false)?;
                pipes.gdn_fused_step_batched(
                    &mut batch,
                    proj_next_buf.view(),
                    desc_buf.view(),
                    conv_w_buf.view(),
                    a_log_buf.view(),
                    dt_bias_buf.view(),
                    norm_w_buf.view(),
                    out_b.view(),
                    step_p,
                    state_mode,
                )?;
                batch.commit_and_wait()?;
            }
            let mut ref_next_bf16 = vec![bf16::ZERO; b_u * (hv_d as usize)];
            let mut var_next_bf16 = vec![bf16::ZERO; b_u * (hv_d as usize)];
            ref_next_out.read_into(&mut ref_next_bf16)?;
            var_next_out.read_into(&mut var_next_bf16)?;
            let ref_n_f32: Vec<f32> = ref_next_bf16.iter().map(|x| x.to_f32()).collect();
            let var_n_f32: Vec<f32> = var_next_bf16.iter().map(|x| x.to_f32()).collect();
            let next_cos = cosine_sim(&ref_n_f32, &var_n_f32);
            assert!(
                next_cos > min_cos,
                "varlen GDN post-prefill state/conv mismatch (mode={state_mode}, \
                 zero_init={zero_init}): cos={next_cos:.6}"
            );
        }
    }
    Ok(())
}
