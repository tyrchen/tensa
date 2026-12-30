//! Numerical parity tests for Per-Row INT8 Gated DeltaNet recurrent state (`clade:RFC-129` M0).
//!
//! Verifies that `Int8PerRow` (`state_mode = 2`) matches the FP32 reference (`state_mode = 0`)
//! with cosine similarity > 0.999 across:
//! 1. Multi-step packed recurrence (`gdn_step_only_typed`),
//! 2. Batched decode (`gdn_step_norm_gated_batched_typed` on Metal / `gdn_fused_step_batched` on
//!    CUDA),
//! 3. Batched K=1 MTP verify2 dual-path (`gdn_step_norm_gated_verify2_batched_typed`).

use half::bf16;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, DeviceView, GdnParams, GdnSlotDesc, GdnVerify2SlotDesc,
    Placement, Qwen4Backend, Qwen4Kernels,
};

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    (bits - 0.5) * 2.0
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

fn make_bf16_vec(len: usize, seed: &mut u64, scale: f32) -> Vec<bf16> {
    (0..len)
        .map(|_| bf16::from_f32(lcg_f32(seed) * scale))
        .collect()
}

fn gpu_addr<B: Backend>(buf: &B::Buffer) -> Result<u64, Box<dyn std::error::Error>> {
    buf.view()
        .gpu_address()
        .ok_or_else(|| "backend does not expose gpu_address".into())
}

fn run_gdn_int8_parity<B: Qwen4Backend>(
    ctx: B,
    require_fused_solo: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let pipes = Qwen4Kernels::load(&ctx)?;
    assert!(
        pipes.has_gdn_int8_state(),
        "INT8 GDN state must be available"
    );

    let hk = 4_u32;
    let hv = 8_u32;
    let d = 128_u32;
    let conv_k = 4_u32;
    let conv_dim = (2 * hk + hv) * d;
    let hv_d = hv * d;
    let in_stride = conv_dim + hv_d + 2 * hv;
    let fp32_state_bytes = (hv as usize) * (d as usize) * (d as usize) * 4;
    let int8_state_bytes = (hv as usize) * (d as usize) * ((d as usize) + 2);

    let mut seed = 0x1234_5678_9abc_def0_u64;

    // --- 1. Multi-step packed recurrence (`gdn_step_only_typed`, S = 8) ---
    {
        let s = 8_u32;
        let mut q_host = make_bf16_vec((s * hk * d) as usize, &mut seed, 0.25);
        let mut k_host = make_bf16_vec((s * hk * d) as usize, &mut seed, 0.25);
        for row in q_host.chunks_exact_mut(d as usize) {
            let norm = row
                .iter()
                .map(|x| x.to_f32() * x.to_f32())
                .sum::<f32>()
                .sqrt()
                .max(1e-6);
            for x in row {
                *x = bf16::from_f32(x.to_f32() / norm);
            }
        }
        for row in k_host.chunks_exact_mut(d as usize) {
            let norm = row
                .iter()
                .map(|x| x.to_f32() * x.to_f32())
                .sum::<f32>()
                .sqrt()
                .max(1e-6);
            for x in row {
                *x = bf16::from_f32(x.to_f32() / norm);
            }
        }
        let v_host = make_bf16_vec((s * hv_d) as usize, &mut seed, 1.0);
        let g_host: Vec<f32> = (0..(s * hv) as usize)
            .map(|_| -0.15 - 0.35 * lcg_f32(&mut seed).abs())
            .collect();
        let beta_host: Vec<f32> = (0..(s * hv) as usize)
            .map(|_| 0.1 + 0.5 * lcg_f32(&mut seed).abs())
            .collect();

        let q_buf = ctx.buffer_from_slice(&q_host)?;
        let k_buf = ctx.buffer_from_slice(&k_host)?;
        let v_buf = ctx.buffer_from_slice(&v_host)?;
        let g_buf = ctx.buffer_from_slice(&g_host)?;
        let beta_buf = ctx.buffer_from_slice(&beta_host)?;
        let state_fp32 = ctx.alloc_zeroed_buffer(fp32_state_bytes, Placement::Device)?;
        let state_int8 = ctx.alloc_zeroed_buffer(int8_state_bytes, Placement::Device)?;
        let y_fp32 = ctx.alloc_zeroed_buffer((s * hv_d) as usize * 2, Placement::Host)?;
        let y_int8 = ctx.alloc_zeroed_buffer((s * hv_d) as usize * 2, Placement::Host)?;

        let params = GdnParams {
            s,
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

        let mut batch = ctx.begin_batch()?;
        pipes.gdn_step_only_typed(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            g_buf.view(),
            beta_buf.view(),
            state_fp32.view(),
            y_fp32.view(),
            state_fp32.view(),
            params,
            0,
        )?;
        pipes.gdn_step_only_typed(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            g_buf.view(),
            beta_buf.view(),
            state_int8.view(),
            y_int8.view(),
            state_int8.view(),
            params,
            2,
        )?;
        batch.commit_and_wait()?;

        let mut y0_raw = vec![bf16::ZERO; (s * hv_d) as usize];
        let mut y2_raw = vec![bf16::ZERO; (s * hv_d) as usize];
        y_fp32.read_into(&mut y0_raw)?;
        y_int8.read_into(&mut y2_raw)?;
        let y0: Vec<f32> = y0_raw.iter().map(|x| x.to_f32()).collect();
        let y2: Vec<f32> = y2_raw.iter().map(|x| x.to_f32()).collect();
        let cos = cosine_sim(&y0, &y2);
        assert!(
            cos > 0.9995,
            "gdn_step_only_typed INT8 vs FP32 cosine too low: {cos:.6}"
        );
    }

    // --- 2. Batched decode (`B = 4`, 4 sequential steps) ---
    {
        let b = 4_usize;
        let conv_bytes = ((conv_k - 1) * conv_dim) as usize * 2;
        let norm_w_host = make_bf16_vec(d as usize, &mut seed, 1.0);
        let norm_w = ctx.buffer_from_slice(&norm_w_host)?;

        let mut st_fp32 = Vec::with_capacity(b);
        let mut st_int8 = Vec::with_capacity(b);
        let mut conv_a_fp32 = Vec::with_capacity(b);
        let mut conv_b_fp32 = Vec::with_capacity(b);
        let mut conv_a_int8 = Vec::with_capacity(b);
        let mut conv_b_int8 = Vec::with_capacity(b);
        for _ in 0..b {
            st_fp32.push(ctx.alloc_zeroed_buffer(fp32_state_bytes, Placement::Device)?);
            st_int8.push(ctx.alloc_zeroed_buffer(int8_state_bytes, Placement::Device)?);
            conv_a_fp32.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
            conv_b_fp32.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
            conv_a_int8.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
            conv_b_int8.push(ctx.alloc_zeroed_buffer(conv_bytes, Placement::Device)?);
        }

        let conv_w_host = make_bf16_vec((conv_k * conv_dim) as usize, &mut seed, 0.3);
        let a_log_host: Vec<f32> = (0..hv as usize)
            .map(|_| -1.0 + 0.5 * lcg_f32(&mut seed))
            .collect();
        let dt_bias_host: Vec<f32> = (0..hv as usize).map(|_| 0.2 * lcg_f32(&mut seed)).collect();
        let conv_w = ctx.buffer_from_slice(&conv_w_host)?;
        let a_log = ctx.buffer_from_slice(&a_log_host)?;
        let dt_bias = ctx.buffer_from_slice(&dt_bias_host)?;

        let out_fp32 = ctx.alloc_zeroed_buffer(b * (hv_d as usize) * 2, Placement::Host)?;
        let out_int8 = ctx.alloc_zeroed_buffer(b * (hv_d as usize) * 2, Placement::Host)?;
        let q_tmp = ctx.alloc_zeroed_buffer(b * (hk * d) as usize * 2, Placement::Device)?;
        let k_tmp = ctx.alloc_zeroed_buffer(b * (hk * d) as usize * 2, Placement::Device)?;
        let v_tmp = ctx.alloc_zeroed_buffer(b * (hv_d as usize) * 2, Placement::Device)?;
        let g_tmp = ctx.alloc_zeroed_buffer(b * (hv as usize) * 4, Placement::Device)?;
        let beta_tmp = ctx.alloc_zeroed_buffer(b * (hv as usize) * 4, Placement::Device)?;

        let params = GdnParams {
            s: b as u32,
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

        for step in 0..4_usize {
            let proj_host = make_bf16_vec(b * (in_stride as usize), &mut seed, 0.5);
            let proj_buf = ctx.buffer_from_slice(&proj_host)?;
            let mut slots_fp32 = Vec::with_capacity(b);
            let mut slots_int8 = Vec::with_capacity(b);
            for i in 0..b {
                let (pa0, pb0) = if step % 2 == 0 {
                    (&conv_a_fp32[i], &conv_b_fp32[i])
                } else {
                    (&conv_b_fp32[i], &conv_a_fp32[i])
                };
                let (pa2, pb2) = if step % 2 == 0 {
                    (&conv_a_int8[i], &conv_b_int8[i])
                } else {
                    (&conv_b_int8[i], &conv_a_int8[i])
                };
                slots_fp32.push(GdnSlotDesc {
                    prev_conv: gpu_addr::<B>(pa0)?,
                    new_conv: gpu_addr::<B>(pb0)?,
                    rec_state: gpu_addr::<B>(&st_fp32[i])?,
                });
                slots_int8.push(GdnSlotDesc {
                    prev_conv: gpu_addr::<B>(pa2)?,
                    new_conv: gpu_addr::<B>(pb2)?,
                    rec_state: gpu_addr::<B>(&st_int8[i])?,
                });
            }
            let slots0_buf = ctx.buffer_from_slice(&slots_fp32)?;
            let slots2_buf = ctx.buffer_from_slice(&slots_int8)?;

            let mut batch = ctx.begin_batch()?;
            if pipes.has_gdn_fused_step_batched() {
                pipes.gdn_fused_step_batched(
                    &mut batch,
                    proj_buf.view(),
                    slots0_buf.view(),
                    conv_w.view(),
                    a_log.view(),
                    dt_bias.view(),
                    norm_w.view(),
                    out_fp32.view(),
                    params,
                    0,
                )?;
                pipes.gdn_fused_step_batched(
                    &mut batch,
                    proj_buf.view(),
                    slots2_buf.view(),
                    conv_w.view(),
                    a_log.view(),
                    dt_bias.view(),
                    norm_w.view(),
                    out_int8.view(),
                    params,
                    2,
                )?;
            } else {
                pipes.gdn_pre_gbeta_batched(
                    &mut batch,
                    proj_buf.view(),
                    slots0_buf.view(),
                    conv_w.view(),
                    a_log.view(),
                    dt_bias.view(),
                    q_tmp.view(),
                    k_tmp.view(),
                    v_tmp.view(),
                    g_tmp.view(),
                    beta_tmp.view(),
                    params,
                )?;
                batch.barrier()?;
                pipes.gdn_step_norm_gated_batched_typed(
                    &mut batch,
                    q_tmp.view(),
                    k_tmp.view(),
                    v_tmp.view(),
                    g_tmp.view(),
                    beta_tmp.view(),
                    slots0_buf.view(),
                    proj_buf.view(),
                    norm_w.view(),
                    out_fp32.view(),
                    params,
                    0,
                )?;
                batch.barrier()?;
                pipes.gdn_pre_gbeta_batched(
                    &mut batch,
                    proj_buf.view(),
                    slots2_buf.view(),
                    conv_w.view(),
                    a_log.view(),
                    dt_bias.view(),
                    q_tmp.view(),
                    k_tmp.view(),
                    v_tmp.view(),
                    g_tmp.view(),
                    beta_tmp.view(),
                    params,
                )?;
                batch.barrier()?;
                pipes.gdn_step_norm_gated_batched_typed(
                    &mut batch,
                    q_tmp.view(),
                    k_tmp.view(),
                    v_tmp.view(),
                    g_tmp.view(),
                    beta_tmp.view(),
                    slots2_buf.view(),
                    proj_buf.view(),
                    norm_w.view(),
                    out_int8.view(),
                    params,
                    2,
                )?;
            }
            batch.commit_and_wait()?;

            let mut o0_raw = vec![bf16::ZERO; b * (hv_d as usize)];
            let mut o2_raw = vec![bf16::ZERO; b * (hv_d as usize)];
            out_fp32.read_into(&mut o0_raw)?;
            out_int8.read_into(&mut o2_raw)?;
            let o0: Vec<f32> = o0_raw.iter().map(|x| x.to_f32()).collect();
            let o2: Vec<f32> = o2_raw.iter().map(|x| x.to_f32()).collect();
            let cos = cosine_sim(&o0, &o2);
            assert!(
                cos > 0.999,
                "batched GDN step {step} INT8 vs FP32 cosine too low: {cos:.6}"
            );
        }

        // --- 3. Batched verify2 dual-path (`gdn_step_norm_gated_verify2_batched_typed`) ---
        let mut spec_fp32 = Vec::with_capacity(b);
        let mut spec_int8 = Vec::with_capacity(b);
        let mut ver2_fp32 = Vec::with_capacity(b);
        let mut ver2_int8 = Vec::with_capacity(b);
        for i in 0..b {
            let sf0 = ctx.alloc_zeroed_buffer(fp32_state_bytes, Placement::Device)?;
            let sf2 = ctx.alloc_zeroed_buffer(int8_state_bytes, Placement::Device)?;
            ver2_fp32.push(GdnVerify2SlotDesc {
                rec_state: gpu_addr::<B>(&st_fp32[i])?,
                spec_state: gpu_addr::<B>(&sf0)?,
            });
            ver2_int8.push(GdnVerify2SlotDesc {
                rec_state: gpu_addr::<B>(&st_int8[i])?,
                spec_state: gpu_addr::<B>(&sf2)?,
            });
            spec_fp32.push(sf0);
            spec_int8.push(sf2);
        }
        let ver2_0_buf = ctx.buffer_from_slice(&ver2_fp32)?;
        let ver2_2_buf = ctx.buffer_from_slice(&ver2_int8)?;

        let q2_host = make_bf16_vec(2 * b * (hk * d) as usize, &mut seed, 0.2);
        let k2_host = make_bf16_vec(2 * b * (hk * d) as usize, &mut seed, 0.2);
        let v2_host = make_bf16_vec(2 * b * (hv_d as usize), &mut seed, 0.8);
        let g2_host: Vec<f32> = (0..2 * b * (hv as usize))
            .map(|_| -0.2 - 0.3 * lcg_f32(&mut seed).abs())
            .collect();
        let beta2_host: Vec<f32> = (0..2 * b * (hv as usize))
            .map(|_| 0.15 + 0.4 * lcg_f32(&mut seed).abs())
            .collect();
        let proj2_host = make_bf16_vec(2 * b * (in_stride as usize), &mut seed, 0.5);

        let q2 = ctx.buffer_from_slice(&q2_host)?;
        let k2 = ctx.buffer_from_slice(&k2_host)?;
        let v2 = ctx.buffer_from_slice(&v2_host)?;
        let g2 = ctx.buffer_from_slice(&g2_host)?;
        let beta2 = ctx.buffer_from_slice(&beta2_host)?;
        let proj2 = ctx.buffer_from_slice(&proj2_host)?;
        let out2_fp32 = ctx.alloc_zeroed_buffer(2 * b * (hv_d as usize) * 2, Placement::Host)?;
        let out2_int8 = ctx.alloc_zeroed_buffer(2 * b * (hv_d as usize) * 2, Placement::Host)?;

        let mut batch = ctx.begin_batch()?;
        pipes.gdn_step_norm_gated_verify2_batched_typed(
            &mut batch,
            q2.view(),
            k2.view(),
            v2.view(),
            g2.view(),
            beta2.view(),
            ver2_0_buf.view(),
            proj2.view(),
            norm_w.view(),
            out2_fp32.view(),
            params,
            0,
        )?;
        pipes.gdn_step_norm_gated_verify2_batched_typed(
            &mut batch,
            q2.view(),
            k2.view(),
            v2.view(),
            g2.view(),
            beta2.view(),
            ver2_2_buf.view(),
            proj2.view(),
            norm_w.view(),
            out2_int8.view(),
            params,
            2,
        )?;
        batch.commit_and_wait()?;

        let mut v0_raw = vec![bf16::ZERO; 2 * b * (hv_d as usize)];
        let mut v2_raw = vec![bf16::ZERO; 2 * b * (hv_d as usize)];
        out2_fp32.read_into(&mut v0_raw)?;
        out2_int8.read_into(&mut v2_raw)?;
        let v0: Vec<f32> = v0_raw.iter().map(|x| x.to_f32()).collect();
        let v2: Vec<f32> = v2_raw.iter().map(|x| x.to_f32()).collect();
        let cos = cosine_sim(&v0, &v2);
        assert!(
            cos > 0.999,
            "verify2 batched GDN INT8 vs FP32 cosine too low: {cos:.6}"
        );
        drop((spec_fp32, spec_int8));
    }

    // --- 4. Bit-exact parity for fused solo/MTP `gdn_step_norm_gated_solo_typed` (S = 1..=4) ---
    for &state_mode in &[0_u8, 2_u8] {
        let state_bytes = if state_mode == 2 {
            int8_state_bytes
        } else {
            fp32_state_bytes
        };
        for s in 1_u32..=4 {
            for in_place in [false, true] {
                let mut q_host = make_bf16_vec((s * hk * d) as usize, &mut seed, 0.25);
                let mut k_host = make_bf16_vec((s * hk * d) as usize, &mut seed, 0.25);
                for row in q_host.chunks_exact_mut(d as usize) {
                    let norm = row
                        .iter()
                        .map(|x| x.to_f32() * x.to_f32())
                        .sum::<f32>()
                        .sqrt()
                        .max(1e-6);
                    for x in row {
                        *x = bf16::from_f32(x.to_f32() / norm);
                    }
                }
                for row in k_host.chunks_exact_mut(d as usize) {
                    let norm = row
                        .iter()
                        .map(|x| x.to_f32() * x.to_f32())
                        .sum::<f32>()
                        .sqrt()
                        .max(1e-6);
                    for x in row {
                        *x = bf16::from_f32(x.to_f32() / norm);
                    }
                }
                let v_host = make_bf16_vec((s * hv_d) as usize, &mut seed, 0.8);
                let g_host: Vec<f32> = (0..(s * hv) as usize)
                    .map(|_| (-0.2 - 0.3 * lcg_f32(&mut seed).abs()).exp())
                    .collect();
                let beta_host: Vec<f32> = (0..(s * hv) as usize)
                    .map(|_| 0.15 + 0.4 * lcg_f32(&mut seed).abs())
                    .collect();
                let proj_host = make_bf16_vec((s * in_stride) as usize, &mut seed, 0.6);
                let nw_host = make_bf16_vec(d as usize, &mut seed, 1.0);

                let q = ctx.buffer_from_slice(&q_host)?;
                let k = ctx.buffer_from_slice(&k_host)?;
                let v = ctx.buffer_from_slice(&v_host)?;
                let g = ctx.buffer_from_slice(&g_host)?;
                let beta = ctx.buffer_from_slice(&beta_host)?;
                let proj = ctx.buffer_from_slice(&proj_host)?;
                let norm_w = ctx.buffer_from_slice(&nw_host)?;

                // Seed non-zero initial recurrent state so both reads & updates are exercised.
                let init_bytes: Vec<u8> = if state_mode == 2 {
                    let mut raw = vec![0_u8; state_bytes];
                    let q_len = (hv * d * d) as usize;
                    for byte in &mut raw[..q_len] {
                        *byte = ((lcg_f32(&mut seed) * 100.0) as i8) as u8;
                    }
                    for r in 0..(hv * d) as usize {
                        let sc = half::f16::from_f32(0.01 + 0.02 * lcg_f32(&mut seed).abs())
                            .to_bits()
                            .to_le_bytes();
                        raw[q_len + r * 2] = sc[0];
                        raw[q_len + r * 2 + 1] = sc[1];
                    }
                    raw
                } else {
                    let floats: Vec<f32> = (0..(hv * d * d) as usize)
                        .map(|_| lcg_f32(&mut seed) * 0.25)
                        .collect();
                    floats
                        .iter()
                        .flat_map(|f| f.to_le_bytes())
                        .collect::<Vec<u8>>()
                };

                let st_ref_in = ctx.buffer_from_slice(&init_bytes)?;
                let st_ref_out = ctx.alloc_zeroed_buffer(state_bytes, Placement::Host)?;
                let st_fus_in = ctx.buffer_from_slice(&init_bytes)?;
                let st_fus_out = ctx.alloc_zeroed_buffer(state_bytes, Placement::Host)?;
                let y_ref = ctx.alloc_zeroed_buffer((s * hv_d) as usize * 2, Placement::Device)?;
                let out_ref = ctx.alloc_zeroed_buffer((s * hv_d) as usize * 2, Placement::Host)?;
                let out_fus = ctx.alloc_zeroed_buffer((s * hv_d) as usize * 2, Placement::Host)?;

                let params = GdnParams {
                    s,
                    hk,
                    hv,
                    d,
                    conv_k,
                    in_stride,
                    z_off: conv_dim,
                    b_off: conv_dim + hv_d,
                    a_off: conv_dim + hv_d + hv,
                    use_sigmoid: u32::from(s == 3),
                    eps: 1e-6,
                };

                let mut batch = ctx.begin_batch()?;
                let ref_dst = if in_place {
                    st_ref_in.view()
                } else {
                    st_ref_out.view()
                };
                pipes.gdn_step_only_typed(
                    &mut batch,
                    q.view(),
                    k.view(),
                    v.view(),
                    g.view(),
                    beta.view(),
                    st_ref_in.view(),
                    y_ref.view(),
                    ref_dst,
                    params,
                    state_mode,
                )?;
                batch.barrier()?;
                pipes.gdn_norm_gated(
                    &mut batch,
                    y_ref.view(),
                    proj.view(),
                    norm_w.view(),
                    out_ref.view(),
                    params,
                )?;

                let fus_dst = if in_place {
                    st_fus_in.view()
                } else {
                    st_fus_out.view()
                };
                let ran_fused = pipes.gdn_step_norm_gated_solo_typed(
                    &mut batch,
                    q.view(),
                    k.view(),
                    v.view(),
                    g.view(),
                    beta.view(),
                    st_fus_in.view(),
                    fus_dst,
                    proj.view(),
                    norm_w.view(),
                    out_fus.view(),
                    params,
                    state_mode,
                )?;
                batch.commit_and_wait()?;

                if require_fused_solo {
                    assert!(
                        ran_fused,
                        "expected fused solo GDN kernel to run on this backend \
                         (mode={state_mode}, s={s}, in_place={in_place})"
                    );
                }
                if ran_fused {
                    let mut o_ref = vec![bf16::ZERO; (s * hv_d) as usize];
                    let mut o_fus = vec![bf16::ZERO; (s * hv_d) as usize];
                    out_ref.read_into(&mut o_ref)?;
                    out_fus.read_into(&mut o_fus)?;
                    assert_eq!(
                        o_ref, o_fus,
                        "fused solo GDN output mismatch (mode={state_mode}, s={s}, \
                         in_place={in_place})"
                    );

                    let mut s_ref = vec![0_u8; state_bytes];
                    let mut s_fus = vec![0_u8; state_bytes];
                    if in_place {
                        st_ref_in.read_into(&mut s_ref)?;
                        st_fus_in.read_into(&mut s_fus)?;
                    } else {
                        st_ref_out.read_into(&mut s_ref)?;
                        st_fus_out.read_into(&mut s_fus)?;
                    }
                    assert_eq!(
                        s_ref, s_fus,
                        "fused solo GDN state mismatch (mode={state_mode}, s={s}, \
                         in_place={in_place})"
                    );
                }
            }
        }
    }

    // Verify unsupported storage modes / sequence lengths cleanly return `Ok(false)`.
    {
        let mut batch = ctx.begin_batch()?;
        let dummy = ctx.alloc_zeroed_buffer(4096, Placement::Device)?;
        let fp16_unsupported = pipes.gdn_step_norm_gated_solo_typed(
            &mut batch,
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            GdnParams {
                s: 1,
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
            1,
        )?;
        assert!(
            !fp16_unsupported,
            "FP16 state_mode=1 must fall back from fused solo GDN"
        );
        let long_s_unsupported = pipes.gdn_step_norm_gated_solo_typed(
            &mut batch,
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            dummy.view(),
            GdnParams {
                s: 5,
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
            0,
        )?;
        assert!(
            !long_s_unsupported,
            "S > 4 must fall back from fused solo GDN"
        );
    }

    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_fp32_gdn_int8_per_row_metal() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = tensa_metal::MetalContext::open()?;
    run_gdn_int8_parity(ctx, true)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn test_should_match_fp32_gdn_int8_per_row_cuda() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = tensa_cuda::CudaContext::open()?;
    run_gdn_int8_parity(ctx, false)
}
