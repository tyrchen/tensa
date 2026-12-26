//! Runs the Qwen4 kernel conformance suite against `tensa-metal` (macOS) and `tensa-cuda`
//! (when the `cuda` feature is enabled).

#[cfg(target_os = "macos")]
mod metal {
    qwen4_rs_conformance::conformance_suite!(tensa_metal::MetalContext);

    #[test]
    fn test_should_match_fused_moe_topk8_bucket_sort() -> Result<(), Box<dyn std::error::Error>> {
        use tensa_qwen4_backend::{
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
        use tensa_qwen4_backend::{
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
                let (mx4_w_host, mx4_s_host) =
                    tensa_qwen4_backend::quantize_mxfp4_cpu(&w_f32, n, k)?;
                let mut exact_mx4_y = vec![0.0_f32; m * n];
                for r in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0_f32;
                        for c in 0..k {
                            let sc = tensa_qwen4_backend::ue8m0_to_f32(
                                mx4_s_host[col * (k / 32) + (c / 32)],
                            );
                            let byte = mx4_w_host[col * (k / 2) + (c / 2)];
                            let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                            let wv = tensa_qwen4_backend::FP4_E2M1_LUT[nib as usize] * sc;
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
        use tensa_qwen4_backend::{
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

    #[test]
    fn test_should_match_dflash2_kernels_against_cpu_reference()
    -> Result<(), Box<dyn std::error::Error>> {
        use half::bf16;
        use tensa_qwen4_backend::{
            Backend, CommandList, DFlashAttnParams, DFlashCaptureParams, DFlashConvParams,
            DFlashGemmParams, DFlashNormParams, DFlashRopeParams, DFlashTopKEntry,
            DFlashTopKParams, DeviceBuffer, Placement, Qwen4Kernels,
        };

        let ctx = tensa_metal::MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&ctx)?;
        assert!(
            pipes.has_dflash2(),
            "Metal library must expose DFlash2 kernels on all Metal tiers"
        );

        let mut rng_state = 0xD1A5_2026_1234_5678_u64;
        let mut next_f32 = || -> f32 {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let u = ((rng_state >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.5
        };
        let to_bf16 =
            |xs: &[f32]| -> Vec<u16> { xs.iter().map(|&v| bf16::from_f32(v).to_bits()).collect() };
        let quant_bf16 = |v: f32| bf16::from_f32(v).to_f32();

        // 1. `dflash_capture_slice_f32`
        {
            let (s, d, num_cap, cap_idx) = (3_u32, 64_u32, 4_u32, 2_u32);
            let src_f32: Vec<f32> = (0..(s * d)).map(|_| quant_bf16(next_f32())).collect();
            let src_buf = ctx.buffer_from_slice(&to_bf16(&src_f32))?;
            let dst_buf =
                ctx.alloc_zeroed_buffer((s * num_cap * d * 4) as usize, Placement::Host)?;
            let mut b = ctx.begin_batch()?;
            pipes.dflash_capture_slice_f32(
                &mut b,
                src_buf.view(),
                dst_buf.view(),
                DFlashCaptureParams {
                    s,
                    d,
                    num_captures: num_cap,
                    cap_idx,
                },
            )?;
            b.commit_and_wait()?;
            let mut got = vec![0.0_f32; (s * num_cap * d) as usize];
            dst_buf.read_into(&mut got)?;
            for si in 0..s as usize {
                for di in 0..d as usize {
                    let off = (si * (num_cap as usize) + (cap_idx as usize)) * (d as usize) + di;
                    assert_eq!(got[off], src_f32[si * (d as usize) + di]);
                }
            }
        }

        // 2. `dflash_rms_norm`
        {
            let (m, dim, eps) = (4_u32, 128_u32, 1e-6_f32);
            let x: Vec<f32> = (0..(m * dim)).map(|_| next_f32()).collect();
            let w: Vec<f32> = (0..dim).map(|_| quant_bf16(0.8 + next_f32())).collect();
            let xb = ctx.buffer_from_slice(&x)?;
            let wb = ctx.buffer_from_slice(&to_bf16(&w))?;
            let y_f32 = ctx.alloc_zeroed_buffer((m * dim * 4) as usize, Placement::Host)?;
            let y_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;
            let mut b = ctx.begin_batch()?;
            pipes.dflash_rms_norm(
                &mut b,
                xb.view(),
                wb.view(),
                y_f32.view(),
                y_bf16.view(),
                DFlashNormParams {
                    m,
                    dim,
                    out_bf16: 1,
                    eps,
                },
            )?;
            b.commit_and_wait()?;
            let mut got = vec![0.0_f32; (m * dim) as usize];
            y_f32.read_into(&mut got)?;
            for row in 0..m as usize {
                let slice = &x[row * (dim as usize)..(row + 1) * (dim as usize)];
                let ss: f32 = slice.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / (dim as f32) + eps).sqrt();
                for c in 0..dim as usize {
                    let exp = slice[c] * inv * w[c];
                    assert!(
                        (got[row * (dim as usize) + c] - exp).abs() < 1e-5,
                        "rms_norm mismatch at ({row},{c})"
                    );
                }
            }
        }

        // 3. `dflash_conv_prepare` & `dflash_conv_res_norm`
        {
            let (hidden, length, ks, gs, eps) = (128_u32, 4_u32, 3_u32, 32_u32, 1e-6_f32);
            let groups = hidden / gs;
            let x: Vec<f32> = (0..(length * hidden)).map(|_| next_f32()).collect();
            let dyn_w: Vec<f32> = (0..(length * 2 * ks * groups))
                .map(|_| next_f32())
                .collect();
            let base_k: Vec<f32> = (0..(2 * ks * hidden))
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let h_init: Vec<f32> = (0..(length * hidden)).map(|_| next_f32()).collect();
            let norm_w: Vec<f32> = (0..hidden).map(|_| quant_bf16(1.0 + next_f32())).collect();

            let xb = ctx.buffer_from_slice(&x)?;
            let db = ctx.buffer_from_slice(&dyn_w)?;
            let kb = ctx.buffer_from_slice(&to_bf16(&base_k))?;
            let prep_f32 =
                ctx.alloc_zeroed_buffer((length * hidden * 4) as usize, Placement::Host)?;
            let prep_bf16 =
                ctx.alloc_zeroed_buffer((length * hidden * 2) as usize, Placement::Host)?;
            let h_buf = ctx.buffer_from_slice(&h_init)?;
            let nwb = ctx.buffer_from_slice(&to_bf16(&norm_w))?;
            let nf32 = ctx.alloc_zeroed_buffer((length * hidden * 4) as usize, Placement::Host)?;
            let nbf16 = ctx.alloc_zeroed_buffer((length * hidden * 2) as usize, Placement::Host)?;

            let mut b = ctx.begin_batch()?;
            pipes.dflash_conv_prepare(
                &mut b,
                xb.view(),
                db.view(),
                kb.view(),
                prep_f32.view(),
                prep_bf16.view(),
                DFlashConvParams {
                    hidden,
                    length,
                    ks,
                    group_size: gs,
                    set: 0,
                    skip_first: 0,
                    write_bf16: 1,
                    eps,
                },
            )?;
            b.barrier()?;
            pipes.dflash_conv_res_norm(
                &mut b,
                prep_f32.view(),
                db.view(),
                kb.view(),
                h_buf.view(),
                nwb.view(),
                nf32.view(),
                nbf16.view(),
                DFlashConvParams {
                    hidden,
                    length,
                    ks,
                    group_size: gs,
                    set: 1,
                    skip_first: 1,
                    write_bf16: 1,
                    eps,
                },
            )?;
            b.commit_and_wait()?;

            let mut got_prep = vec![0.0_f32; (length * hidden) as usize];
            prep_f32.read_into(&mut got_prep)?;
            let mut ref_prep = vec![0.0_f32; (length * hidden) as usize];
            for t in 0..length as usize {
                for c in 0..hidden as usize {
                    let g = c / (gs as usize);
                    let mut acc = 0.0_f32;
                    for o in 0..ks as usize {
                        if t >= o {
                            let bk = base_k[o * (hidden as usize) + c];
                            let dw = dyn_w[((t * 2) * (ks as usize) + o) * (groups as usize) + g];
                            acc += (bk + dw) * x[(t - o) * (hidden as usize) + c];
                        }
                    }
                    ref_prep[t * (hidden as usize) + c] = acc;
                    assert!((got_prep[t * (hidden as usize) + c] - acc).abs() < 1e-5);
                }
            }
            let mut got_norm = vec![0.0_f32; (length * hidden) as usize];
            nf32.read_into(&mut got_norm)?;
            for t in 1..length as usize {
                let mut h_row = vec![0.0_f32; hidden as usize];
                let mut ss = 0.0_f32;
                for c in 0..hidden as usize {
                    let g = c / (gs as usize);
                    let mut acc = 0.0_f32;
                    for o in 0..ks as usize {
                        if t >= o {
                            let bk = base_k[((ks as usize) + o) * (hidden as usize) + c];
                            let dw =
                                dyn_w[((t * 2 + 1) * (ks as usize) + o) * (groups as usize) + g];
                            acc += (bk + dw) * ref_prep[(t - o) * (hidden as usize) + c];
                        }
                    }
                    let val = h_init[t * (hidden as usize) + c] + acc;
                    h_row[c] = val;
                    ss += val * val;
                }
                let inv = 1.0 / (ss / (hidden as f32) + eps).sqrt();
                for c in 0..hidden as usize {
                    let exp = h_row[c] * inv * norm_w[c];
                    assert!(
                        (got_norm[(t - 1) * (hidden as usize) + c] - exp).abs() < 1e-4,
                        "conv_res_norm mismatch at ({t},{c})"
                    );
                }
            }
        }

        // 4. `dflash_ctx_kv_write` + `dflash_attn_gqa`
        {
            let (nq, nk, hd, ring_cap, window, total_ctx, block_len) =
                (4_u32, 2_u32, 64_u32, 16_u32, 8_u32, 10_u32, 4_u32);
            let (eps, theta) = (1e-6_f32, 10_000.0_f32);
            let kv_dim = (nk * hd) as usize;
            let q_dim = (nq * hd) as usize;
            let ck: Vec<f32> = (0..(total_ctx as usize) * kv_dim)
                .map(|_| next_f32())
                .collect();
            let cv: Vec<f32> = (0..(total_ctx as usize) * kv_dim)
                .map(|_| next_f32())
                .collect();
            let q_in: Vec<f32> = (0..(block_len as usize) * q_dim)
                .map(|_| next_f32())
                .collect();
            let pk_in: Vec<f32> = (0..(block_len as usize) * kv_dim)
                .map(|_| next_f32())
                .collect();
            let pv_in: Vec<f32> = (0..(block_len as usize) * kv_dim)
                .map(|_| next_f32())
                .collect();
            let q_norm: Vec<f32> = (0..hd).map(|_| quant_bf16(0.9 + next_f32())).collect();
            let k_norm: Vec<f32> = (0..hd).map(|_| quant_bf16(0.9 + next_f32())).collect();

            let kv_ring =
                ctx.alloc_zeroed_buffer(2 * (ring_cap as usize) * kv_dim * 4, Placement::Host)?;
            let ck_b = ctx.buffer_from_slice(&ck)?;
            let cv_b = ctx.buffer_from_slice(&cv)?;
            let q_b = ctx.buffer_from_slice(&q_in)?;
            let pk_b = ctx.buffer_from_slice(&pk_in)?;
            let pv_b = ctx.buffer_from_slice(&pv_in)?;
            let qn_b = ctx.buffer_from_slice(&to_bf16(&q_norm))?;
            let kn_b = ctx.buffer_from_slice(&to_bf16(&k_norm))?;
            let out_f32 =
                ctx.alloc_zeroed_buffer((block_len as usize) * q_dim * 4, Placement::Host)?;
            let out_bf16 =
                ctx.alloc_zeroed_buffer((block_len as usize) * q_dim * 2, Placement::Host)?;

            let mut b = ctx.begin_batch()?;
            pipes.dflash_ctx_kv_write(
                &mut b,
                ck_b.view(),
                cv_b.view(),
                kn_b.view(),
                kv_ring.view(),
                DFlashRopeParams {
                    count: total_ctx,
                    nq,
                    nk,
                    hd,
                    ring_cap,
                    pos_base: 0,
                    eps,
                    theta,
                },
            )?;
            b.barrier()?;
            pipes.dflash_attn_gqa(
                &mut b,
                q_b.view(),
                kv_ring.view(),
                pk_b.view(),
                pv_b.view(),
                out_f32.view(),
                out_bf16.view(),
                qn_b.view(),
                kn_b.view(),
                DFlashAttnParams {
                    block_len,
                    nq,
                    nk,
                    hd,
                    ring_cap,
                    window,
                    total_ctx,
                    causal: 0,
                    out_bf16: 1,
                    eps,
                    theta,
                    pad0: 0,
                },
            )?;
            b.commit_and_wait()?;

            let rms_rope = |src: &[f32], w: &[f32], pos: u32, extra: f32| -> Vec<f32> {
                let d = src.len();
                let ss: f32 = src.iter().map(|v| v * v).sum();
                let inv = (1.0 / (ss / (d as f32) + eps).sqrt()) * extra;
                let half = d / 2;
                let mut out = vec![0.0_f32; d];
                for i in 0..half {
                    let a = src[i] * inv * w[i];
                    let b_v = src[i + half] * inv * w[i + half];
                    let ang = (pos as f32) * theta.powf(-(i as f32) / (half as f32));
                    let (sn, cs) = ang.sin_cos();
                    out[i] = a * cs - b_v * sn;
                    out[i + half] = a * sn + b_v * cs;
                }
                out
            };

            let mut got_attn = vec![0.0_f32; (block_len as usize) * q_dim];
            out_f32.read_into(&mut got_attn)?;
            let scale = 1.0 / (hd as f32).sqrt();
            for bi in 0..block_len as usize {
                for h in 0..nq as usize {
                    let kv_h = h / ((nq / nk) as usize);
                    let q_pos = total_ctx + (bi as u32);
                    let q_vec = rms_rope(
                        &q_in[bi * q_dim + h * (hd as usize)..bi * q_dim + (h + 1) * (hd as usize)],
                        &q_norm,
                        q_pos,
                        scale,
                    );
                    let min_pos = (q_pos + 1).saturating_sub(window);
                    let ctx_lo = min_pos.min(total_ctx);
                    let mut scores = Vec::new();
                    let mut vals = Vec::new();
                    for cp in ctx_lo..total_ctx {
                        let cpi = cp as usize;
                        let k_vec = rms_rope(
                            &ck[cpi * kv_dim + kv_h * (hd as usize)
                                ..cpi * kv_dim + (kv_h + 1) * (hd as usize)],
                            &k_norm,
                            cp,
                            1.0,
                        );
                        let sc: f32 = q_vec.iter().zip(&k_vec).map(|(a, b)| a * b).sum();
                        scores.push(sc);
                        vals.push(
                            &cv[cpi * kv_dim + kv_h * (hd as usize)
                                ..cpi * kv_dim + (kv_h + 1) * (hd as usize)],
                        );
                    }
                    for bki in 0..block_len as usize {
                        let k_vec = rms_rope(
                            &pk_in[bki * kv_dim + kv_h * (hd as usize)
                                ..bki * kv_dim + (kv_h + 1) * (hd as usize)],
                            &k_norm,
                            total_ctx + (bki as u32),
                            1.0,
                        );
                        let sc: f32 = q_vec.iter().zip(&k_vec).map(|(a, b)| a * b).sum();
                        scores.push(sc);
                        vals.push(
                            &pv_in[bki * kv_dim + kv_h * (hd as usize)
                                ..bki * kv_dim + (kv_h + 1) * (hd as usize)],
                        );
                    }
                    let max_sc = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - max_sc).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for d_i in 0..hd as usize {
                        let ref_v: f32 = exps
                            .iter()
                            .zip(&vals)
                            .map(|(&w, v)| w * v[d_i])
                            .sum::<f32>()
                            / denom;
                        let g_v = got_attn[bi * q_dim + h * (hd as usize) + d_i];
                        assert!(
                            (g_v - ref_v).abs() < 1e-4,
                            "attn_gqa mismatch at b={bi} h={h} d={d_i}: got={g_v} ref={ref_v}"
                        );
                    }
                }
            }
        }

        // 5. `dflash_bf16_gemm` + `dflash_swiglu_elem`
        {
            let (m, n, k) = (5_u32, 37_u32, 64_u32);
            let x: Vec<f32> = (0..(m * k)).map(|_| next_f32()).collect();
            let w: Vec<f32> = (0..(n * k)).map(|_| quant_bf16(next_f32())).collect();
            let xb = ctx.buffer_from_slice(&x)?;
            let wb = ctx.buffer_from_slice(&to_bf16(&w))?;
            let yf = ctx.alloc_zeroed_buffer((m * n * 4) as usize, Placement::Host)?;
            let yb = ctx.alloc_zeroed_buffer((m * n * 2) as usize, Placement::Host)?;
            let swf = ctx.alloc_zeroed_buffer((m * n * 4) as usize, Placement::Host)?;
            let swb = ctx.alloc_zeroed_buffer((m * n * 2) as usize, Placement::Host)?;
            let mut b = ctx.begin_batch()?;
            pipes.dflash_bf16_gemm(
                &mut b,
                xb.view(),
                wb.view(),
                yf.view(),
                yb.view(),
                DFlashGemmParams {
                    m,
                    n,
                    k,
                    x_is_bf16: 0,
                    out_is_bf16: 1,
                    pad0: 0,
                },
            )?;
            b.barrier()?;
            pipes.dflash_swiglu_elem(
                &mut b,
                yf.view(),
                yf.view(),
                swf.view(),
                swb.view(),
                m * n,
            )?;
            b.commit_and_wait()?;
            let mut got_y = vec![0.0_f32; (m * n) as usize];
            let mut got_sw = vec![0.0_f32; (m * n) as usize];
            yf.read_into(&mut got_y)?;
            swf.read_into(&mut got_sw)?;
            for mi in 0..m as usize {
                for ni in 0..n as usize {
                    let mut ref_y = 0.0_f32;
                    for ki in 0..k as usize {
                        ref_y += x[mi * (k as usize) + ki] * w[ni * (k as usize) + ki];
                    }
                    let gy = got_y[mi * (n as usize) + ni];
                    assert!((gy - ref_y).abs() < 1e-4, "gemm mismatch ({mi},{ni})");
                    let ref_sw = (ref_y / (1.0 + (-ref_y).exp())) * ref_y;
                    assert!(
                        (got_sw[mi * (n as usize) + ni] - ref_sw).abs() < 1e-4,
                        "swiglu mismatch ({mi},{ni})"
                    );
                }
            }
        }

        // 6. `dflash_topk_bf16` (full-vocab AND prefix+tail with exact lowest-ID tie breaking!)
        {
            let (drafts, vocab, k_top) = (3_u32, 1024_u32, 8_u32);
            let mut logits = vec![0.0_f32; (drafts * vocab) as usize];
            for (i, v) in logits.iter_mut().enumerate() {
                *v = quant_bf16(next_f32() * 4.0);
                // Inject exact ties to verify lowest-ID tie-breaking!
                if i % (vocab as usize) == 17 || i % (vocab as usize) == 911 {
                    *v = 5.0;
                }
            }
            let lb = ctx.buffer_from_slice(&to_bf16(&logits))?;
            let tiles = 16_u32;
            let tiles_buf =
                ctx.alloc_zeroed_buffer((drafts * tiles * k_top * 8) as usize, Placement::Device)?;
            let out_buf =
                ctx.alloc_zeroed_buffer((drafts * k_top * 8) as usize, Placement::Host)?;
            let mut b = ctx.begin_batch()?;
            pipes.dflash_topk_bf16(
                &mut b,
                lb.view(),
                lb.view(),
                tiles_buf.view(),
                out_buf.view(),
                drafts,
                DFlashTopKParams {
                    vocab,
                    tiles,
                    k: k_top,
                    prefix: 0,
                    tail_start: 0,
                    pad0: 0,
                },
            )?;
            b.commit_and_wait()?;
            let mut got = vec![DFlashTopKEntry { val: 0.0, id: 0 }; (drafts * k_top) as usize];
            out_buf.read_into(&mut got)?;
            for d_row in 0..drafts as usize {
                let row = &logits[d_row * (vocab as usize)..(d_row + 1) * (vocab as usize)];
                let mut pairs: Vec<(f32, u32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (v, i as u32))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for ki in 0..k_top as usize {
                    let g = got[d_row * (k_top as usize) + ki];
                    assert_eq!(g.id, pairs[ki].1, "topk id mismatch row={d_row} k={ki}");
                    assert_eq!(g.val, pairs[ki].0, "topk val mismatch row={d_row} k={ki}");
                }
            }

            // Prefix + tail subset mode (prefix = 384, tail_start = 896..1024)
            let (prefix, tail_start) = (384_u32, 896_u32);
            let tail_len = (vocab - tail_start) as usize;
            let mut p_logits = Vec::with_capacity((drafts * prefix) as usize);
            let mut t_logits = Vec::with_capacity((drafts as usize) * tail_len);
            for d_row in 0..drafts as usize {
                let row = &logits[d_row * (vocab as usize)..(d_row + 1) * (vocab as usize)];
                p_logits.extend_from_slice(&row[..prefix as usize]);
                t_logits.extend_from_slice(&row[tail_start as usize..]);
            }
            let plb = ctx.buffer_from_slice(&to_bf16(&p_logits))?;
            let tlb = ctx.buffer_from_slice(&to_bf16(&t_logits))?;
            let mut b2 = ctx.begin_batch()?;
            pipes.dflash_topk_bf16(
                &mut b2,
                plb.view(),
                tlb.view(),
                tiles_buf.view(),
                out_buf.view(),
                drafts,
                DFlashTopKParams {
                    vocab,
                    tiles: 9,
                    k: k_top,
                    prefix,
                    tail_start,
                    pad0: 0,
                },
            )?;
            b2.commit_and_wait()?;
            out_buf.read_into(&mut got)?;
            for d_row in 0..drafts as usize {
                let row = &logits[d_row * (vocab as usize)..(d_row + 1) * (vocab as usize)];
                let mut pairs: Vec<(f32, u32)> = (0..prefix as usize)
                    .chain(tail_start as usize..vocab as usize)
                    .map(|i| (row[i], i as u32))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for ki in 0..k_top as usize {
                    let g = got[d_row * (k_top as usize) + ki];
                    assert_eq!(
                        g.id, pairs[ki].1,
                        "subset topk id mismatch row={d_row} k={ki}"
                    );
                    assert_eq!(
                        g.val, pairs[ki].0,
                        "subset topk val mismatch row={d_row} k={ki}"
                    );
                }
            }
        }

        // 7. Zero-conversion native BF16 pipeline (`clade:DES-474` Phase 1) vs FP32 reference!
        {
            let (m, dim, ks, gs, nq, nk, hd, ring_cap, window, total_ctx) = (
                4_u32, 128_u32, 2_u32, 32_u32, 4_u32, 2_u32, 64_u32, 16_u32, 8_u32, 10_u32,
            );
            let groups = dim / gs;
            let (eps, theta) = (1e-6_f32, 10_000.0_f32);
            let x_f32: Vec<f32> = (0..(m * dim)).map(|_| quant_bf16(next_f32())).collect();
            let w_f32: Vec<f32> = (0..dim).map(|_| quant_bf16(0.9 + next_f32())).collect();
            let dyn_f32: Vec<f32> = (0..(m * 2 * ks * groups))
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let base_f32: Vec<f32> = (0..(2 * ks * dim))
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let h_init: Vec<f32> = (0..(m * dim)).map(|_| next_f32()).collect();

            // 7a. capture_slice_bf16
            let cap_dst_bf16 =
                ctx.alloc_zeroed_buffer((m * 3 * dim * 2) as usize, Placement::Host)?;
            let x_bf16_b = ctx.buffer_from_slice(&to_bf16(&x_f32))?;
            let w_bf16_b = ctx.buffer_from_slice(&to_bf16(&w_f32))?;
            let dyn_bf16_b = ctx.buffer_from_slice(&to_bf16(&dyn_f32))?;
            let base_bf16_b = ctx.buffer_from_slice(&to_bf16(&base_f32))?;

            let norm_out_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;
            let prep_out_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;
            let sw_out_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;
            let h_f32_ref = ctx.buffer_from_slice(&h_init)?;
            let h_f32_bf16 = ctx.buffer_from_slice(&h_init)?;
            let crn_ref_f32 = ctx.alloc_zeroed_buffer((m * dim * 4) as usize, Placement::Host)?;
            let crn_ref_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;
            let crn_got_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;

            let x_f32_b = ctx.buffer_from_slice(&x_f32)?;
            let dyn_f32_b = ctx.buffer_from_slice(&dyn_f32)?;
            let norm_ref_f32 = ctx.alloc_zeroed_buffer((m * dim * 4) as usize, Placement::Host)?;
            let norm_ref_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;
            let prep_ref_f32 = ctx.alloc_zeroed_buffer((m * dim * 4) as usize, Placement::Host)?;
            let prep_ref_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;
            let sw_ref_f32 = ctx.alloc_zeroed_buffer((m * dim * 4) as usize, Placement::Host)?;
            let sw_ref_bf16 = ctx.alloc_zeroed_buffer((m * dim * 2) as usize, Placement::Host)?;

            let mut b = ctx.begin_batch()?;
            pipes.dflash_capture_slice_bf16(
                &mut b,
                x_bf16_b.view(),
                cap_dst_bf16.view(),
                DFlashCaptureParams {
                    s: m,
                    d: dim,
                    num_captures: 3,
                    cap_idx: 1,
                },
            )?;
            pipes.dflash_rms_norm(
                &mut b,
                x_f32_b.view(),
                w_bf16_b.view(),
                norm_ref_f32.view(),
                norm_ref_bf16.view(),
                DFlashNormParams {
                    m,
                    dim,
                    out_bf16: 1,
                    eps,
                },
            )?;
            pipes.dflash_rms_norm_bf16(
                &mut b,
                x_bf16_b.view(),
                w_bf16_b.view(),
                norm_out_bf16.view(),
                DFlashNormParams {
                    m,
                    dim,
                    out_bf16: 1,
                    eps,
                },
            )?;
            pipes.dflash_conv_prepare(
                &mut b,
                x_f32_b.view(),
                dyn_f32_b.view(),
                base_bf16_b.view(),
                prep_ref_f32.view(),
                prep_ref_bf16.view(),
                DFlashConvParams {
                    hidden: dim,
                    length: m,
                    ks,
                    group_size: gs,
                    set: 0,
                    skip_first: 0,
                    write_bf16: 1,
                    eps,
                },
            )?;
            pipes.dflash_conv_prepare_bf16(
                &mut b,
                x_bf16_b.view(),
                dyn_bf16_b.view(),
                base_bf16_b.view(),
                prep_out_bf16.view(),
                DFlashConvParams {
                    hidden: dim,
                    length: m,
                    ks,
                    group_size: gs,
                    set: 0,
                    skip_first: 0,
                    write_bf16: 1,
                    eps,
                },
            )?;
            pipes.dflash_conv_res_norm(
                &mut b,
                x_f32_b.view(),
                dyn_f32_b.view(),
                base_bf16_b.view(),
                h_f32_ref.view(),
                w_bf16_b.view(),
                crn_ref_f32.view(),
                crn_ref_bf16.view(),
                DFlashConvParams {
                    hidden: dim,
                    length: m,
                    ks,
                    group_size: gs,
                    set: 1,
                    skip_first: 1,
                    write_bf16: 1,
                    eps,
                },
            )?;
            pipes.dflash_conv_res_norm_bf16(
                &mut b,
                x_bf16_b.view(),
                dyn_bf16_b.view(),
                base_bf16_b.view(),
                h_f32_bf16.view(),
                w_bf16_b.view(),
                crn_got_bf16.view(),
                DFlashConvParams {
                    hidden: dim,
                    length: m,
                    ks,
                    group_size: gs,
                    set: 1,
                    skip_first: 1,
                    write_bf16: 1,
                    eps,
                },
            )?;
            pipes.dflash_swiglu_elem(
                &mut b,
                x_f32_b.view(),
                x_f32_b.view(),
                sw_ref_f32.view(),
                sw_ref_bf16.view(),
                m * dim,
            )?;
            pipes.dflash_swiglu_elem_bf16(
                &mut b,
                x_bf16_b.view(),
                x_bf16_b.view(),
                sw_out_bf16.view(),
                m * dim,
            )?;
            b.commit_and_wait()?;

            let mut cap_got = vec![0_u16; (m * 3 * dim) as usize];
            cap_dst_bf16.read_into(&mut cap_got)?;
            let x_bits = to_bf16(&x_f32);
            for si in 0..m as usize {
                for di in 0..dim as usize {
                    assert_eq!(
                        cap_got[(si * 3 + 1) * (dim as usize) + di],
                        x_bits[si * (dim as usize) + di]
                    );
                }
            }
            for (name, ref_b, got_b, len) in [
                (
                    "rms_norm_bf16",
                    &norm_ref_bf16,
                    &norm_out_bf16,
                    (m * dim) as usize,
                ),
                (
                    "conv_prepare_bf16",
                    &prep_ref_bf16,
                    &prep_out_bf16,
                    (m * dim) as usize,
                ),
                (
                    "conv_res_norm_bf16",
                    &crn_ref_bf16,
                    &crn_got_bf16,
                    ((m - 1) * dim) as usize,
                ),
                (
                    "swiglu_elem_bf16",
                    &sw_ref_bf16,
                    &sw_out_bf16,
                    (m * dim) as usize,
                ),
            ] {
                let mut rv = vec![0_u16; len];
                let mut gv = vec![0_u16; len];
                ref_b.read_into(&mut rv)?;
                got_b.read_into(&mut gv)?;
                assert_eq!(
                    gv, rv,
                    "{name} must be BIT-EXACT vs FP32 kernel on BF16 inputs"
                );
            }

            // 7b. ctx_kv_write_bf16 + attn_gqa_bf16 vs FP32 ring attention
            let kv_dim = (nk * hd) as usize;
            let q_dim = (nq * hd) as usize;
            let ck: Vec<f32> = (0..(total_ctx as usize) * kv_dim)
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let cv: Vec<f32> = (0..(total_ctx as usize) * kv_dim)
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let q_in: Vec<f32> = (0..(m as usize) * q_dim)
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let pk_in: Vec<f32> = (0..(m as usize) * kv_dim)
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let pv_in: Vec<f32> = (0..(m as usize) * kv_dim)
                .map(|_| quant_bf16(next_f32()))
                .collect();
            let qn: Vec<f32> = (0..hd).map(|_| quant_bf16(0.9 + next_f32())).collect();
            let kn: Vec<f32> = (0..hd).map(|_| quant_bf16(0.9 + next_f32())).collect();

            let kv_ring_f32 =
                ctx.alloc_zeroed_buffer(2 * (ring_cap as usize) * kv_dim * 4, Placement::Device)?;
            let kv_ring_bf16 =
                ctx.alloc_zeroed_buffer(2 * (ring_cap as usize) * kv_dim * 2, Placement::Device)?;
            let ck_f = ctx.buffer_from_slice(&ck)?;
            let cv_f = ctx.buffer_from_slice(&cv)?;
            let q_f = ctx.buffer_from_slice(&q_in)?;
            let pk_f = ctx.buffer_from_slice(&pk_in)?;
            let pv_f = ctx.buffer_from_slice(&pv_in)?;
            let ck_b = ctx.buffer_from_slice(&to_bf16(&ck))?;
            let cv_b = ctx.buffer_from_slice(&to_bf16(&cv))?;
            let q_b = ctx.buffer_from_slice(&to_bf16(&q_in))?;
            let pk_b = ctx.buffer_from_slice(&to_bf16(&pk_in))?;
            let pv_b = ctx.buffer_from_slice(&to_bf16(&pv_in))?;
            let qn_b = ctx.buffer_from_slice(&to_bf16(&qn))?;
            let kn_b = ctx.buffer_from_slice(&to_bf16(&kn))?;
            let out_ref_f32 = ctx.alloc_zeroed_buffer((m as usize) * q_dim * 4, Placement::Host)?;
            let out_ref_bf16 =
                ctx.alloc_zeroed_buffer((m as usize) * q_dim * 2, Placement::Host)?;
            let out_got_bf16 =
                ctx.alloc_zeroed_buffer((m as usize) * q_dim * 2, Placement::Host)?;

            let rope_p = DFlashRopeParams {
                count: total_ctx,
                nq,
                nk,
                hd,
                ring_cap,
                pos_base: 0,
                eps,
                theta,
            };
            let attn_p = DFlashAttnParams {
                block_len: m,
                nq,
                nk,
                hd,
                ring_cap,
                window,
                total_ctx,
                causal: 1,
                out_bf16: 1,
                eps,
                theta,
                pad0: 0,
            };
            let mut b2 = ctx.begin_batch()?;
            pipes.dflash_ctx_kv_write(
                &mut b2,
                ck_f.view(),
                cv_f.view(),
                kn_b.view(),
                kv_ring_f32.view(),
                rope_p,
            )?;
            pipes.dflash_ctx_kv_write_bf16(
                &mut b2,
                ck_b.view(),
                cv_b.view(),
                kn_b.view(),
                kv_ring_bf16.view(),
                rope_p,
            )?;
            b2.barrier()?;
            pipes.dflash_attn_gqa(
                &mut b2,
                q_f.view(),
                kv_ring_f32.view(),
                pk_f.view(),
                pv_f.view(),
                out_ref_f32.view(),
                out_ref_bf16.view(),
                qn_b.view(),
                kn_b.view(),
                attn_p,
            )?;
            pipes.dflash_attn_gqa_bf16(
                &mut b2,
                q_b.view(),
                kv_ring_bf16.view(),
                pk_b.view(),
                pv_b.view(),
                out_got_bf16.view(),
                qn_b.view(),
                kn_b.view(),
                attn_p,
            )?;
            b2.commit_and_wait()?;

            let mut ref_a = vec![0.0_f32; (m as usize) * q_dim];
            let mut got_a = vec![0_u16; (m as usize) * q_dim];
            out_ref_f32.read_into(&mut ref_a)?;
            out_got_bf16.read_into(&mut got_a)?;
            for (i, (&rv, &gb)) in ref_a.iter().zip(&got_a).enumerate() {
                let gv = bf16::from_bits(gb).to_f32();
                assert!(
                    (gv - rv).abs() < 2e-2,
                    "attn_gqa_bf16 mismatch at {i}: got={gv} ref={rv}"
                );
            }
        }

        Ok(())
    }

    #[test]
    fn test_should_match_mxfp4_routed_moe_decode_compact_and_nax()
    -> Result<(), Box<dyn std::error::Error>> {
        use tensa_qwen4_backend::{
            Backend, CommandList, DeviceBuffer, MoeParams, Placement, Qwen4Kernels,
        };
        #[inline]
        fn f32_to_bf16(x: f32) -> u16 {
            let bits = x.to_bits();
            let round = 0x7FFF_u32 + ((bits >> 16) & 1);
            ((bits.wrapping_add(round)) >> 16) as u16
        }
        #[inline]
        fn bf16_to_f32(b: u16) -> f32 {
            f32::from_bits(u32::from(b) << 16)
        }

        let dev = tensa_metal::MetalContext::open()?;
        let pipes = Qwen4Kernels::load(&dev)?;
        assert!(pipes.has_mxfp(), "MXFP kernels must be loaded on Metal");

        let e: u32 = 16;
        let top_k: u32 = 8;
        let d: u32 = 256;
        let inter: u32 = 512;
        let g: u32 = 64;

        type Buf = <tensa_metal::MetalContext as Backend>::Buffer;
        let make_affine_stack = |rows: u32,
                                 k: u32,
                                 seed: usize|
         -> Result<(Buf, Buf, Buf), Box<dyn std::error::Error>> {
            let n = (rows as usize) * (k as usize);
            let mut w_q = vec![0_u8; n / 2];
            for (i, b) in w_q.iter_mut().enumerate() {
                let lo = ((i.wrapping_mul(37).wrapping_add(seed * 13)) % 16) as u8;
                let hi = ((i.wrapping_mul(53).wrapping_add(seed * 19 + 5)) % 16) as u8;
                *b = lo | (hi << 4);
            }
            let ng = n / (g as usize);
            let scales: Vec<u16> = (0..ng)
                .map(|i| f32_to_bf16(0.02 + 0.005 * ((i + seed) % 5) as f32))
                .collect();
            let biases: Vec<u16> = (0..ng)
                .map(|i| f32_to_bf16(-0.15 - 0.03 * ((i + seed) % 4) as f32))
                .collect();
            Ok((
                dev.buffer_from_slice(&w_q)?,
                dev.buffer_from_slice(&scales)?,
                dev.buffer_from_slice(&biases)?,
            ))
        };

        let (gw_raw, gs_raw, gb_raw) = make_affine_stack(e * inter, d, 1)?;
        let (uw_raw, us_raw, ub_raw) = make_affine_stack(e * inter, d, 2)?;
        let (dw_raw, ds_raw, db_raw) = make_affine_stack(e * d, inter, 3)?;

        let mut rq = dev.begin_batch()?;
        let (gw_mx, gs_mx) = pipes.requantize_moe_raw_to_mxfp4(
            &dev,
            &mut rq,
            gw_raw.view(),
            gs_raw.view(),
            gb_raw.view(),
            e * inter,
            d,
            4,
            g,
        )?;
        let (uw_mx, us_mx) = pipes.requantize_moe_raw_to_mxfp4(
            &dev,
            &mut rq,
            uw_raw.view(),
            us_raw.view(),
            ub_raw.view(),
            e * inter,
            d,
            4,
            g,
        )?;
        let (dw_mx, ds_mx) = pipes.requantize_moe_raw_to_mxfp4(
            &dev,
            &mut rq,
            dw_raw.view(),
            ds_raw.view(),
            db_raw.view(),
            e * d,
            inter,
            4,
            g,
        )?;
        rq.commit_and_wait()?;

        // Reference token 0 input + routing shared across S=1, S=4, and S=32 to check exact
        // cross-kernel equivalence across `decode`, `compact_qmv`, and Metal 4.1 `grouped_nax`!
        let mut decode_row0_mx = Vec::new();
        for s in [1_u32, 4_u32, 32_u32] {
            let s_us = s as usize;
            let x_vals: Vec<u16> = (0..s_us * (d as usize))
                .map(|i| {
                    let row = i / (d as usize);
                    let col = i % (d as usize);
                    let base = if row == 0 {
                        (((col as f32) * 0.13).sin()) * 0.6
                    } else {
                        ((((row * 31 + col) as f32) * 0.11).cos()) * 0.6
                    };
                    f32_to_bf16(base)
                })
                .collect();
            let mut top_idx = Vec::with_capacity(s_us * (top_k as usize));
            let mut top_w = Vec::with_capacity(s_us * (top_k as usize));
            for t in 0..s_us {
                for k_i in 0..(top_k as usize) {
                    let eid = if t == 0 {
                        (k_i as u32) * 2 % e
                    } else {
                        ((t + k_i * 2) as u32) % e
                    };
                    top_idx.push(eid);
                    top_w.push(1.0 / (top_k as f32));
                }
            }
            let sh_out_vals: Vec<u16> = (0..s_us * (d as usize))
                .map(|i| f32_to_bf16(0.05 * (((i % d as usize) as f32) * 0.07).sin()))
                .collect();
            let sh_gate_vals: Vec<u16> = (0..s_us).map(|_| f32_to_bf16(0.25)).collect();

            let x_buf = dev.buffer_from_slice(&x_vals)?;
            let idx_buf = dev.buffer_from_slice(&top_idx)?;
            let w_buf = dev.buffer_from_slice(&top_w)?;
            let sh_out_buf = dev.buffer_from_slice(&sh_out_vals)?;
            let sh_gate_buf = dev.buffer_from_slice(&sh_gate_vals)?;
            let inter_ref = dev.alloc_buffer(
                s_us * (top_k as usize) * (inter as usize) * 2,
                Placement::Host,
            )?;
            let inter_mx = dev.alloc_buffer(
                s_us * (top_k as usize) * (inter as usize) * 2,
                Placement::Host,
            )?;
            let offsets_buf = dev.alloc_buffer(((e as usize) * 2 + 2) * 4, Placement::Host)?;
            let slots_buf = dev.alloc_buffer(s_us * (top_k as usize) * 4, Placement::Host)?;
            let exp_out_ref =
                dev.alloc_buffer(s_us * (top_k as usize) * (d as usize) * 2, Placement::Host)?;
            let exp_out_mx =
                dev.alloc_buffer(s_us * (top_k as usize) * (d as usize) * 2, Placement::Host)?;
            let out_ref = dev.alloc_buffer(s_us * (d as usize) * 2, Placement::Host)?;
            let out_mx = dev.alloc_buffer(s_us * (d as usize) * 2, Placement::Host)?;

            let params = MoeParams {
                s,
                d,
                i: inter,
                e,
                top_k,
                g,
            };

            let mut b = dev.begin_batch()?;
            if s == 1 {
                pipes.moe_gate_up_swiglu_4b(
                    &mut b,
                    x_buf.view(),
                    idx_buf.view(),
                    gw_raw.view(),
                    gs_raw.view(),
                    gb_raw.view(),
                    uw_raw.view(),
                    us_raw.view(),
                    ub_raw.view(),
                    inter_ref.view(),
                    params,
                )?;
                b.barrier()?;
                pipes.moe_down_combine_4b(
                    &mut b,
                    inter_ref.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    dw_raw.view(),
                    ds_raw.view(),
                    db_raw.view(),
                    sh_out_buf.view(),
                    sh_gate_buf.view(),
                    out_ref.view(),
                    params,
                )?;
                b.barrier()?;
                pipes.moe_decode_and_combine_mxfp4(
                    &mut b,
                    x_buf.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    gw_mx.view(),
                    gs_mx.view(),
                    uw_mx.view(),
                    us_mx.view(),
                    dw_mx.view(),
                    ds_mx.view(),
                    sh_out_buf.view(),
                    sh_gate_buf.view(),
                    inter_mx.view(),
                    out_mx.view(),
                    params,
                )?;
            } else {
                pipes.moe_grouped_prefill_4b(
                    &mut b,
                    x_buf.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    gw_raw.view(),
                    gs_raw.view(),
                    gb_raw.view(),
                    uw_raw.view(),
                    us_raw.view(),
                    ub_raw.view(),
                    dw_raw.view(),
                    ds_raw.view(),
                    db_raw.view(),
                    sh_out_buf.view(),
                    sh_gate_buf.view(),
                    offsets_buf.view(),
                    slots_buf.view(),
                    inter_ref.view(),
                    exp_out_ref.view(),
                    out_ref.view(),
                    params,
                )?;
                b.barrier()?;
                pipes.moe_grouped_mxfp4_and_combine(
                    &mut b,
                    x_buf.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    gw_mx.view(),
                    gs_mx.view(),
                    uw_mx.view(),
                    us_mx.view(),
                    dw_mx.view(),
                    ds_mx.view(),
                    sh_out_buf.view(),
                    sh_gate_buf.view(),
                    offsets_buf.view(),
                    slots_buf.view(),
                    inter_mx.view(),
                    exp_out_mx.view(),
                    out_mx.view(),
                    params,
                    true,
                )?;
            }
            b.commit_and_wait()?;

            let mut ref_u16 = vec![0_u16; s_us * (d as usize)];
            let mut mx_u16 = vec![0_u16; s_us * (d as usize)];
            out_ref.read_into(&mut ref_u16)?;
            out_mx.read_into(&mut mx_u16)?;
            let ref_f32: Vec<f32> = ref_u16.iter().map(|&u| bf16_to_f32(u)).collect();
            let mx_f32: Vec<f32> = mx_u16.iter().map(|&u| bf16_to_f32(u)).collect();

            let mut dot = 0.0_f64;
            let mut nr = 0.0_f64;
            let mut nm = 0.0_f64;
            for (&rv, &mv) in ref_f32.iter().zip(&mx_f32) {
                assert!(mv.is_finite(), "non-finite MXFP4 MoE output at s={s}");
                dot += f64::from(rv) * f64::from(mv);
                nr += f64::from(rv) * f64::from(rv);
                nm += f64::from(mv) * f64::from(mv);
            }
            let cos = dot / (nr.sqrt() * nm.sqrt()).max(1e-12);
            assert!(
                cos > 0.90,
                "MXFP4 MoE cosine vs affine 4b too low at s={s}: cos={cos:.4}"
            );

            if s == 1 {
                decode_row0_mx = mx_f32[..d as usize].to_vec();
            } else {
                for (i, (&base, &cur)) in
                    decode_row0_mx.iter().zip(&mx_f32[..d as usize]).enumerate()
                {
                    let diff = (base - cur).abs();
                    assert!(
                        diff < 5e-2,
                        "MXFP4 MoE cross-kernel drift at s={s} col={i}: decode={base} \
                         grouped={cur}"
                    );
                }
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
