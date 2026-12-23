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
            pipes.moe_topk8(
                &mut b,
                logits_buf.view(),
                ref_idx.view(),
                ref_w.view(),
                params,
            )?;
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
            assert_eq!(
                f_off[..=(e as usize + 1 + num_active)],
                r_off[..=(e as usize + 1 + num_active)],
                "S={s}: expert_offsets mismatch"
            );
            // Within each expert bucket, slots form the exact same set (atomic scatter order may
            // permute).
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

    #[test]
    fn test_should_match_mxfp4_mxfp8_w4a8_and_swiglu_across_metal41_and_metal3_tiers()
    -> Result<(), Box<dyn std::error::Error>> {
        use qwen4_rs_backend::{
            Backend, CommandList, DeviceBuffer, MetalTier, MxfpFormat, Placement, QuantWeight,
            Qwen4Kernels,
        };

        fn bf16_to_f32(v: u16) -> f32 {
            f32::from_bits(u32::from(v) << 16)
        }
        fn f32_to_bf16(v: f32) -> u16 {
            ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16
        }

        // Test both default (Metal 4.1 on M5+ macOS 27+) AND downgraded Metal 3 (M1-M4 fallback).
        let ctx_default = tensa_metal::MetalContext::open()?;
        let ctx_metal3 = tensa_metal::MetalContext::new_metal3()?;
        assert!(ctx_metal3.gpu_profile().tier <= MetalTier::Metal3);

        for (label, ctx) in [("default", &ctx_default), ("metal3_fallback", &ctx_metal3)] {
            let pipes = Qwen4Kernels::load(ctx)?;
            assert!(pipes.has_mxfp(), "{label}: portable MXFP kernels must load");
            if ctx.gpu_profile().tier == MetalTier::Metal41 {
                assert!(
                    pipes.has_metal41_mxfp_nax(),
                    "{label}: Metal 4.1 hardware multi-plane MXFP4/MXFP8/W4A8 NAX kernels must \
                     load"
                );
            } else {
                assert!(
                    !pipes.has_metal41_mxfp_nax(),
                    "{label}: Metal 3 fallback must NOT expose Metal 4.1 NAX kernels"
                );
            }

            let n = 128_usize;
            let k = 256_usize;
            let g = 64_usize;
            let groups = k / g;

            // Build deterministic 8-bit g64 affine source weights (high-precision reference).
            let mut w_f32 = vec![0.0_f32; n * k];
            let mut w_q = vec![0_u32; n * (k / 4)];
            let mut scales = vec![0_u16; n * groups];
            let mut biases = vec![0_u16; n * groups];
            for r in 0..n {
                for gr in 0..groups {
                    let mut lo = f32::INFINITY;
                    let mut hi = f32::NEG_INFINITY;
                    for j in 0..g {
                        let c = gr * g + j;
                        let v = ((((r * 37 + c * 13) % 199) as f32) / 99.5 - 1.0) * 1.5;
                        w_f32[r * k + c] = v;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    let sc = ((hi - lo) / 255.0).max(1e-6);
                    let sc_bf = f32_to_bf16(sc);
                    let bi_bf = f32_to_bf16(lo);
                    scales[r * groups + gr] = sc_bf;
                    biases[r * groups + gr] = bi_bf;
                    let sc_f = bf16_to_f32(sc_bf);
                    let bi_f = bf16_to_f32(bi_bf);
                    for j in 0..g {
                        let c = gr * g + j;
                        let q = ((w_f32[r * k + c] - bi_f) / sc_f).round().clamp(0.0, 255.0) as u32;
                        w_f32[r * k + c] = (q as f32) * sc_f + bi_f;
                        let word = r * (k / 4) + (c / 4);
                        w_q[word] |= q << ((c % 4) * 8);
                    }
                }
            }

            let affine = QuantWeight {
                w_q: ctx.buffer_from_slice(&w_q)?,
                scales: ctx.buffer_from_slice(&scales)?,
                biases: ctx.buffer_from_slice(&biases)?,
                out_dim: n as u32,
                in_dim: k as u32,
                bits: 8,
                group_size: g as u32,
            };

            let mut rb = ctx.begin_batch()?;
            let w_mx4 = pipes.requantize_to_mxfp(ctx, &mut rb, &affine, MxfpFormat::Mxfp4)?;
            let w_mx8 = pipes.requantize_to_mxfp(ctx, &mut rb, &affine, MxfpFormat::Mxfp8)?;
            let w_i4 = pipes.requantize_to_mxfp(ctx, &mut rb, &affine, MxfpFormat::Int4Row)?;
            rb.commit_and_wait()?;

            // Test M=1 (SIMT decode), M=16 (Metal 4.1 16x64 NAX / W4A8), and M=64 (64x64 NAX).
            for m in [1_usize, 16, 64] {
                let mut x_f32 = vec![0.0_f32; m * k];
                let mut x_bf16 = vec![0_u16; m * k];
                for r in 0..m {
                    for c in 0..k {
                        let v = (((r * 19 + c * 7) % 101) as f32) / 50.0 - 1.0;
                        let b = f32_to_bf16(v);
                        x_bf16[r * k + c] = b;
                        x_f32[r * k + c] = bf16_to_f32(b);
                    }
                }
                let x_buf = ctx.buffer_from_slice(&x_bf16)?;

                let mut ref_y = vec![0.0_f32; m * n];
                for r in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0_f32;
                        for c in 0..k {
                            acc += x_f32[r * k + c] * w_f32[col * k + c];
                        }
                        ref_y[r * n + col] = acc;
                    }
                }

                let y_mx4 = ctx.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let y_mx8 = ctx.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let y_i4 = ctx.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;
                let y_swiglu = ctx.alloc_zeroed_buffer(m * n * 2, Placement::Host)?;

                let mut b = ctx.begin_batch()?;
                pipes.mxfp_matmul(
                    &mut b,
                    x_buf.view(),
                    w_mx4.as_view(),
                    y_mx4.view(),
                    m as u32,
                )?;
                pipes.mxfp_matmul(
                    &mut b,
                    x_buf.view(),
                    w_mx8.as_view(),
                    y_mx8.view(),
                    m as u32,
                )?;
                pipes.mxfp_matmul(&mut b, x_buf.view(), w_i4.as_view(), y_i4.view(), m as u32)?;
                pipes.mxfp4_swiglu(
                    &mut b,
                    x_buf.view(),
                    w_mx4.as_view(),
                    w_mx4.as_view(),
                    y_swiglu.view(),
                    m as u32,
                )?;
                b.commit_and_wait()?;

                let check_cos = |name: &str,
                                 buf: &tensa_metal::MetalBuffer,
                                 expected: &[f32],
                                 min_cos: f64|
                 -> Result<f64, Box<dyn std::error::Error>> {
                    let mut raw = vec![0_u16; expected.len()];
                    buf.read_into(&mut raw)?;
                    let mut dot = 0.0_f64;
                    let mut nr = 0.0_f64;
                    let mut nt = 0.0_f64;
                    for (&r, &t_u16) in expected.iter().zip(&raw) {
                        let t = f64::from(bf16_to_f32(t_u16));
                        assert!(t.is_finite(), "{label} {name} M={m}: non-finite output");
                        dot += f64::from(r) * t;
                        nr += f64::from(r) * f64::from(r);
                        nt += t * t;
                    }
                    let cos = dot / (nr.sqrt() * nt.sqrt()).max(1e-12);
                    if cos < min_cos {
                        let sample: Vec<(f32, f32)> = expected
                            .iter()
                            .zip(&raw)
                            .take(8)
                            .map(|(&r, &t)| (r, bf16_to_f32(t)))
                            .collect();
                        eprintln!("MISMATCH {label} {name} M={m}: cos={cos:.6} first8={sample:?}");
                    }
                    assert!(
                        cos >= min_cos,
                        "{label} {name} M={m}: cosine similarity {cos:.6} < {min_cos}"
                    );
                    Ok(cos)
                };

                // Exact CPU MXFP4 reference verifies BOTH GPU requantizer AND matmul/SwiGLU
                // kernels!
                let (mx4_w_host, mx4_s_host) = qwen4_rs_backend::quantize_mxfp4_cpu(&w_f32, n, k)?;
                let mut exact_mx4_y = vec![0.0_f32; m * n];
                for r in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0_f32;
                        for c in 0..k {
                            let sc = qwen4_rs_backend::ue8m0_to_f32(
                                mx4_s_host[col * (k / 32) + (c / 32)],
                            );
                            let byte = mx4_w_host[col * (k / 2) + (c / 2)];
                            let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                            let wv = qwen4_rs_backend::FP4_E2M1_LUT[nib as usize] * sc;
                            acc += x_f32[r * k + c] * wv;
                        }
                        exact_mx4_y[r * n + col] = acc;
                    }
                }
                let exact_swiglu: Vec<f32> = exact_mx4_y
                    .iter()
                    .map(|&v| (v / (1.0 + (-v).exp())) * v)
                    .collect();

                let c_mx4_exact =
                    check_cos("mxfp4_vs_exact_dequant", &y_mx4, &exact_mx4_y, 0.9995)?;
                let c_mx4_orig = check_cos("mxfp4_vs_orig", &y_mx4, &ref_y, 0.96)?;
                let c_mx8_orig = check_cos("mxfp8_vs_orig", &y_mx8, &ref_y, 0.992)?;
                let c_i4_orig = check_cos("int4_row_w4a8_vs_orig", &y_i4, &ref_y, 0.98)?;
                let c_sw_exact =
                    check_cos("mxfp4_swiglu_vs_exact", &y_swiglu, &exact_swiglu, 0.999)?;
                eprintln!(
                    "[{label}] M={m:2}: mx4_exact={c_mx4_exact:.6} mx4_orig={c_mx4_orig:.6} \
                     mx8={c_mx8_orig:.6} w4a8={c_i4_orig:.6} swiglu_exact={c_sw_exact:.6}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_match_paged_gpu_pointer_moe_bit_for_bit_and_signal_miss()
    -> Result<(), Box<dyn std::error::Error>> {
        use qwen4_rs_backend::{
            Backend, CommandList, DeviceBuffer, DeviceView, ExpertPagedLayout, MoeParams,
            Placement, Qwen4Kernels,
        };

        let ctx = tensa_metal::MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        assert!(pipes.has_paged_moe(), "Metal must expose paged MoE kernels");

        let s = 2_u32;
        let d = 256_u32;
        let i_dim = 64_u32;
        let e_tot = 16_u32;
        let top_k = 4_u32;
        let g = 64_u32;

        let x_bf16: Vec<u16> = (0..(s * d) as usize)
            .map(|k| (((((k * 17) % 97) as f32) / 48.0 - 1.0).to_bits() >> 16) as u16)
            .collect();
        let top_idx: Vec<i32> = vec![1, 5, 9, 13, 2, 5, 11, 14];
        let top_w: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25];
        let sh_out_bf16: Vec<u16> = (0..(s * d) as usize)
            .map(|k| ((((k % 31) as f32) * 0.02 - 0.3).to_bits() >> 16) as u16)
            .collect();
        let sh_gate_bf16: Vec<u16> = vec![(0.5_f32.to_bits() >> 16) as u16; s as usize];

        let gu_w_per_e = (i_dim * (d / 2)) as usize;
        let gu_sb_per_e = (i_dim * (d / g) * 2) as usize;
        let dn_w_per_e = (d * (i_dim / 2)) as usize;
        let dn_sb_per_e = (d * (i_dim / g) * 2) as usize;

        let fill_bytes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len)
                .map(|k| ((k.wrapping_mul(31).wrapping_add(seed)) & 0xFF) as u8)
                .collect()
        };
        let fill_bf16_bytes = |count: usize, scale: f32, seed: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 2);
            for k in 0..count {
                let v = (((((k + seed) % 29) as f32) / 29.0) - 0.5) * scale;
                out.extend_from_slice(&(((v.to_bits() >> 16) as u16).to_le_bytes()));
            }
            out
        };

        let gate_w_all = fill_bytes((e_tot as usize) * gu_w_per_e, 1);
        let gate_s_all = fill_bf16_bytes((e_tot as usize) * (gu_sb_per_e / 2), 0.1, 2);
        let gate_b_all = fill_bf16_bytes((e_tot as usize) * (gu_sb_per_e / 2), 0.05, 3);
        let up_w_all = fill_bytes((e_tot as usize) * gu_w_per_e, 4);
        let up_s_all = fill_bf16_bytes((e_tot as usize) * (gu_sb_per_e / 2), 0.1, 5);
        let up_b_all = fill_bf16_bytes((e_tot as usize) * (gu_sb_per_e / 2), 0.05, 6);
        let down_w_all = fill_bytes((e_tot as usize) * dn_w_per_e, 7);
        let down_s_all = fill_bf16_bytes((e_tot as usize) * (dn_sb_per_e / 2), 0.1, 8);
        let down_b_all = fill_bf16_bytes((e_tot as usize) * (dn_sb_per_e / 2), 0.05, 9);

        let align256 = |v: usize| (v + 255) & !255;
        let off_gate_w = 0;
        let off_gate_s = align256(off_gate_w + gu_w_per_e);
        let off_gate_b = align256(off_gate_s + gu_sb_per_e);
        let off_up_w = align256(off_gate_b + gu_sb_per_e);
        let off_up_s = align256(off_up_w + gu_w_per_e);
        let off_up_b = align256(off_up_s + gu_sb_per_e);
        let off_down_w = align256(off_up_b + gu_sb_per_e);
        let off_down_s = align256(off_down_w + dn_w_per_e);
        let off_down_b = align256(off_down_s + dn_sb_per_e);
        let slot_bytes = align256(off_down_b + dn_sb_per_e);
        let layout = ExpertPagedLayout {
            off_gate_w: off_gate_w as u32,
            off_gate_s: off_gate_s as u32,
            off_gate_b: off_gate_b as u32,
            off_up_w: off_up_w as u32,
            off_up_s: off_up_s as u32,
            off_up_b: off_up_b as u32,
            off_down_w: off_down_w as u32,
            off_down_s: off_down_s as u32,
            off_down_b: off_down_b as u32,
            slot_bytes: slot_bytes as u32,
        };

        // Pack all experts into a single Host GPU slab and wire residency!
        let mut slab = ctx.alloc_zeroed_buffer((e_tot as usize) * slot_bytes, Placement::Host)?;
        let slab_base_addr = slab
            .view()
            .gpu_address()
            .expect("Metal exposes gpu_address");
        {
            let sb = slab.as_mut_bytes()?;
            for e in 0..(e_tot as usize) {
                let base = e * slot_bytes;
                sb[base + off_gate_w..base + off_gate_w + gu_w_per_e]
                    .copy_from_slice(&gate_w_all[e * gu_w_per_e..(e + 1) * gu_w_per_e]);
                sb[base + off_gate_s..base + off_gate_s + gu_sb_per_e]
                    .copy_from_slice(&gate_s_all[e * gu_sb_per_e..(e + 1) * gu_sb_per_e]);
                sb[base + off_gate_b..base + off_gate_b + gu_sb_per_e]
                    .copy_from_slice(&gate_b_all[e * gu_sb_per_e..(e + 1) * gu_sb_per_e]);
                sb[base + off_up_w..base + off_up_w + gu_w_per_e]
                    .copy_from_slice(&up_w_all[e * gu_w_per_e..(e + 1) * gu_w_per_e]);
                sb[base + off_up_s..base + off_up_s + gu_sb_per_e]
                    .copy_from_slice(&up_s_all[e * gu_sb_per_e..(e + 1) * gu_sb_per_e]);
                sb[base + off_up_b..base + off_up_b + gu_sb_per_e]
                    .copy_from_slice(&up_b_all[e * gu_sb_per_e..(e + 1) * gu_sb_per_e]);
                sb[base + off_down_w..base + off_down_w + dn_w_per_e]
                    .copy_from_slice(&down_w_all[e * dn_w_per_e..(e + 1) * dn_w_per_e]);
                sb[base + off_down_s..base + off_down_s + dn_sb_per_e]
                    .copy_from_slice(&down_s_all[e * dn_sb_per_e..(e + 1) * dn_sb_per_e]);
                sb[base + off_down_b..base + off_down_b + dn_sb_per_e]
                    .copy_from_slice(&down_b_all[e * dn_sb_per_e..(e + 1) * dn_sb_per_e]);
            }
        }
        let _res = ctx.wire_buffers(&[&slab])?;

        let x_buf = ctx.buffer_from_slice(&x_bf16)?;
        let idx_buf = ctx.buffer_from_slice(&top_idx)?;
        let w_buf = ctx.buffer_from_slice(&top_w)?;
        let sh_out_buf = ctx.buffer_from_slice(&sh_out_bf16)?;
        let sh_gate_buf = ctx.buffer_from_slice(&sh_gate_bf16)?;
        let gw_buf = ctx.buffer_from_slice(&gate_w_all)?;
        let gs_buf = ctx.buffer_from_slice(&gate_s_all)?;
        let gb_buf = ctx.buffer_from_slice(&gate_b_all)?;
        let uw_buf = ctx.buffer_from_slice(&up_w_all)?;
        let us_buf = ctx.buffer_from_slice(&up_s_all)?;
        let ub_buf = ctx.buffer_from_slice(&up_b_all)?;
        let dw_buf = ctx.buffer_from_slice(&down_w_all)?;
        let ds_buf = ctx.buffer_from_slice(&down_s_all)?;
        let db_buf = ctx.buffer_from_slice(&down_b_all)?;

        let inter_ref =
            ctx.alloc_zeroed_buffer((s * top_k * i_dim * 2) as usize, Placement::Host)?;
        let out_ref = ctx.alloc_zeroed_buffer((s * d * 2) as usize, Placement::Host)?;
        let inter_pg =
            ctx.alloc_zeroed_buffer((s * top_k * i_dim * 2) as usize, Placement::Host)?;
        let out_pg = ctx.alloc_zeroed_buffer((s * d * 2) as usize, Placement::Host)?;
        let mut miss_flag = ctx.alloc_zeroed_buffer(4, Placement::Host)?;

        let moe_p = MoeParams {
            s,
            d,
            i: i_dim,
            e: e_tot,
            top_k,
            g,
        };

        // 1. Cold miss test: leave expert 5 unmapped (0) -> miss_flag MUST become 1!
        let mut addrs_miss: Vec<u64> = (0..e_tot as u64)
            .map(|e| slab_base_addr + e * (slot_bytes as u64))
            .collect();
        addrs_miss[5] = 0;
        let addr_miss_buf = ctx.buffer_from_slice(&addrs_miss)?;
        let mut b = ctx.begin_batch()?;
        pipes.moe_gate_up_swiglu_4b_paged(
            &mut b,
            x_buf.view(),
            idx_buf.view(),
            addr_miss_buf.view(),
            miss_flag.view(),
            inter_pg.view(),
            moe_p,
            layout,
        )?;
        b.barrier()?;
        pipes.moe_down_combine_4b_paged(
            &mut b,
            inter_pg.view(),
            idx_buf.view(),
            w_buf.view(),
            addr_miss_buf.view(),
            miss_flag.view(),
            sh_out_buf.view(),
            sh_gate_buf.view(),
            out_pg.view(),
            moe_p,
            layout,
        )?;
        b.commit_and_wait()?;
        let mut mf = [0_u32; 1];
        miss_flag.read_into(&mut mf)?;
        assert_eq!(mf[0], 1, "unmapped expert 5 must trigger miss_flag == 1");

        // 2. Hit parity test: populate all experts -> miss_flag == 0 and BIT-EXACT vs Raw!
        miss_flag.as_mut_bytes()?[..4].copy_from_slice(&0_u32.to_le_bytes());
        let addrs_hit: Vec<u64> = (0..e_tot as u64)
            .map(|e| slab_base_addr + e * (slot_bytes as u64))
            .collect();
        let addr_hit_buf = ctx.buffer_from_slice(&addrs_hit)?;
        let mut b2 = ctx.begin_batch()?;
        pipes.moe_gate_up_swiglu_4b(
            &mut b2,
            x_buf.view(),
            idx_buf.view(),
            gw_buf.view(),
            gs_buf.view(),
            gb_buf.view(),
            uw_buf.view(),
            us_buf.view(),
            ub_buf.view(),
            inter_ref.view(),
            moe_p,
        )?;
        b2.barrier()?;
        pipes.moe_down_combine_4b(
            &mut b2,
            inter_ref.view(),
            idx_buf.view(),
            w_buf.view(),
            dw_buf.view(),
            ds_buf.view(),
            db_buf.view(),
            sh_out_buf.view(),
            sh_gate_buf.view(),
            out_ref.view(),
            moe_p,
        )?;
        b2.barrier()?;
        pipes.moe_gate_up_swiglu_4b_paged(
            &mut b2,
            x_buf.view(),
            idx_buf.view(),
            addr_hit_buf.view(),
            miss_flag.view(),
            inter_pg.view(),
            moe_p,
            layout,
        )?;
        b2.barrier()?;
        pipes.moe_down_combine_4b_paged(
            &mut b2,
            inter_pg.view(),
            idx_buf.view(),
            w_buf.view(),
            addr_hit_buf.view(),
            miss_flag.view(),
            sh_out_buf.view(),
            sh_gate_buf.view(),
            out_pg.view(),
            moe_p,
            layout,
        )?;
        b2.commit_and_wait()?;

        miss_flag.read_into(&mut mf)?;
        assert_eq!(mf[0], 0, "all-resident hit must keep miss_flag == 0");
        let mut ref_out = vec![0_u16; (s * d) as usize];
        let mut pg_out = vec![0_u16; (s * d) as usize];
        out_ref.read_into(&mut ref_out)?;
        out_pg.read_into(&mut pg_out)?;
        assert_eq!(
            pg_out, ref_out,
            "paged GPU-pointer MoE output must be BIT-FOR-BIT identical to full-resident Raw MoE"
        );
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
