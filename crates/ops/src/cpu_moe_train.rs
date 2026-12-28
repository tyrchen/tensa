//! CPU reference implementation of Zero-Sync GPU Grouped-MoE forward & backward kernels
//! (`clade:DES-545` §2.3 #3, `clade:PLAN-125` PR-5.1).
#![forbid(unsafe_code)]

use tensa_cpu::CpuLibraryBuilder;

use crate::moe_train::{
    MOE_TRAIN_TILE_M, MoeGroupedGemmParams, MoePermuteParams, MoeRouterTrainParams,
};

#[inline]
fn f32_order_key(v: f32) -> u32 {
    let bits = v.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn register_moe_train_kernels(b: &mut CpuLibraryBuilder) {
    b.register("moe_router_topk_softmax_fwd_f32", |args| {
        let p = args.bytes_as::<MoeRouterTrainParams>(8)?;
        let n = p.num_tokens as usize;
        let e_cnt = p.num_experts as usize;
        let k_cnt = p.top_k as usize;
        let logits = args.buffer_slice::<f32>(0, n * e_cnt)?;
        let probs = args.buffer_mut_slice::<f32>(1, n * e_cnt)?;
        let lse_out = args.buffer_mut_slice::<f32>(2, n)?;
        let topk_ids = args.buffer_mut_slice::<u32>(3, n * k_cnt)?;
        let topk_w = args.buffer_mut_slice::<f32>(4, n * k_cnt)?;
        let counts = args.buffer_mut_slice::<u32>(5, e_cnt)?;
        let prob_sum = args.buffer_mut_slice::<f32>(6, e_cnt)?;
        let z_acc = args.buffer_mut_slice::<f32>(7, 1)?;

        for (t, lse_dst) in lse_out.iter_mut().enumerate().take(n) {
            let rb = t * e_cnt;
            let mut mx = -1e38_f32;
            for e in 0..e_cnt {
                mx = mx.max(logits[rb + e]);
            }
            let mut sm = 0.0_f32;
            for e in 0..e_cnt {
                let ex = (logits[rb + e] - mx).exp();
                probs[rb + e] = ex;
                sm += ex;
            }
            let inv_sm = 1.0 / sm.max(1e-30);
            let lse = mx + sm.max(1e-30).ln();
            *lse_dst = lse;
            z_acc[0] += lse * lse;
            for e in 0..e_cnt {
                let pr = probs[rb + e] * inv_sm;
                probs[rb + e] = pr;
                prob_sum[e] += pr;
            }

            let mut prev_k = 0_u32;
            let mut prev_e = 0_usize;
            let mut has_prev = false;
            let mut w_sum = 0.0_f32;
            let tkb = t * k_cnt;
            for slot in 0..k_cnt {
                let mut best_k = 0_u32;
                let mut best_e = 0_usize;
                let mut best_p = 0.0_f32;
                let mut found = false;
                for e in 0..e_cnt {
                    let pr = probs[rb + e];
                    let key = f32_order_key(pr);
                    if has_prev && (key > prev_k || (key == prev_k && e <= prev_e)) {
                        continue;
                    }
                    if !found || key > best_k || (key == best_k && e < best_e) {
                        best_k = key;
                        best_e = e;
                        best_p = pr;
                        found = true;
                    }
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    topk_ids[tkb + slot] = best_e as u32;
                }
                topk_w[tkb + slot] = best_p;
                w_sum += best_p;
                counts[best_e] += 1;
                prev_k = best_k;
                prev_e = best_e;
                has_prev = true;
            }
            if p.norm_topk_prob != 0 && w_sum > 0.0 {
                let inv_w = 1.0 / w_sum;
                for slot in 0..k_cnt {
                    topk_w[tkb + slot] *= inv_w;
                }
            }
        }
        Ok(())
    });

    b.register("moe_expert_prefix_tiles_u32", |args| {
        let p = args.bytes_as::<MoeRouterTrainParams>(10)?;
        let e_cnt = p.num_experts as usize;
        let counts = args.buffer_slice::<u32>(0, e_cnt)?;
        let prob_sum = args.buffer_slice::<f32>(1, e_cnt)?;
        let z_acc = args.buffer_slice::<f32>(2, 1)?;
        let offsets = args.buffer_mut_slice::<u32>(3, e_cnt + 1)?;
        let cursor = args.buffer_mut_slice::<u32>(4, e_cnt)?;
        let max_t = args.buffer_bytes(5)?.len() / 4;
        let tile_e = args.buffer_mut_slice::<u32>(5, max_t)?;
        let tile_s = args.buffer_mut_slice::<u32>(6, max_t)?;
        let tile_r = args.buffer_mut_slice::<u32>(7, max_t)?;
        let tile_cnt = args.buffer_mut_slice::<u32>(8, 1)?;
        let losses = args.buffer_mut_slice::<f32>(9, 2)?;

        let n_f = (p.num_tokens.max(1)) as f32;
        let nk_f = ((p.num_tokens * p.top_k).max(1)) as f32;
        let mut off = 0_u32;
        let mut t_cnt = 0_usize;
        let mut aux_dot = 0.0_f32;
        for e in 0..e_cnt {
            let cnt = counts[e];
            offsets[e] = off;
            cursor[e] = 0;
            aux_dot += (cnt as f32 / nk_f) * (prob_sum[e] / n_f);
            let mut rem = cnt as usize;
            let mut cur = off;
            while rem > 0 {
                let chunk = rem.min(MOE_TRAIN_TILE_M);
                #[allow(clippy::cast_possible_truncation)]
                {
                    tile_e[t_cnt] = e as u32;
                    tile_s[t_cnt] = cur;
                    tile_r[t_cnt] = chunk as u32;
                    cur += chunk as u32;
                }
                t_cnt += 1;
                rem -= chunk;
            }
            off += cnt;
        }
        offsets[e_cnt] = off;
        #[allow(clippy::cast_possible_truncation)]
        {
            tile_cnt[0] = t_cnt as u32;
        }
        losses[0] = p.aux_loss_coef * (e_cnt as f32) * aux_dot;
        losses[1] = p.z_loss_coef * (z_acc[0] / n_f);
        Ok(())
    });

    b.register("moe_permute_tokens_f32", |args| {
        let p = args.bytes_as::<MoePermuteParams>(7)?;
        let n = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let k = p.top_k as usize;
        let e_cnt = p.num_experts as usize;
        let slots = p.total_slots as usize;
        let x = args.buffer_slice::<f32>(0, n * d)?;
        let topk_ids = args.buffer_slice::<u32>(1, slots)?;
        let offsets = args.buffer_slice::<u32>(2, e_cnt + 1)?;
        let cursor = args.buffer_mut_slice::<u32>(3, e_cnt)?;
        let perm_x = args.buffer_mut_slice::<f32>(4, slots * d)?;
        let tok_k_to_slot = args.buffer_mut_slice::<u32>(5, slots)?;
        let perm_to_tok = args.buffer_mut_slice::<u32>(6, slots)?;
        for gid in 0..slots {
            let t = gid / k;
            let e = topk_ids[gid] as usize;
            let local = cursor[e];
            cursor[e] += 1;
            let slot = (offsets[e] + local) as usize;
            #[allow(clippy::cast_possible_truncation)]
            {
                tok_k_to_slot[gid] = slot as u32;
                perm_to_tok[slot] = t as u32;
            }
            perm_x[slot * d..(slot + 1) * d].copy_from_slice(&x[t * d..(t + 1) * d]);
        }
        Ok(())
    });

    b.register("moe_grouped_gemm_fwd_f32", |args| {
        let p = args.bytes_as::<MoeGroupedGemmParams>(7)?;
        let slots = p.total_slots as usize;
        let in_d = p.in_dim as usize;
        let out_d = p.out_dim as usize;
        let e_cnt = p.num_experts as usize;
        let max_t = p.max_tiles as usize;
        let perm_x = args.buffer_slice::<f32>(0, slots * in_d)?;
        let w = args.buffer_slice::<f32>(1, e_cnt * out_d * in_d)?;
        let tile_e = args.buffer_slice::<u32>(2, max_t)?;
        let tile_s = args.buffer_slice::<u32>(3, max_t)?;
        let tile_r = args.buffer_slice::<u32>(4, max_t)?;
        let tile_cnt = args.buffer_slice::<u32>(5, 1)?[0] as usize;
        let out_y = args.buffer_mut_slice::<f32>(6, slots * out_d)?;
        for tid in 0..tile_cnt {
            let e = tile_e[tid] as usize;
            let s0 = tile_s[tid] as usize;
            let rows = tile_r[tid] as usize;
            let wb = e * out_d * in_d;
            for r in 0..rows {
                let xb = (s0 + r) * in_d;
                let yb = (s0 + r) * out_d;
                for o in 0..out_d {
                    let mut acc = 0.0_f32;
                    let wr = wb + o * in_d;
                    for i in 0..in_d {
                        acc = perm_x[xb + i].mul_add(w[wr + i], acc);
                    }
                    out_y[yb + o] = acc;
                }
            }
        }
        Ok(())
    });

    b.register("moe_grouped_gemm_bwd_dx_f32", |args| {
        let p = args.bytes_as::<MoeGroupedGemmParams>(7)?;
        let slots = p.total_slots as usize;
        let in_d = p.in_dim as usize;
        let out_d = p.out_dim as usize;
        let e_cnt = p.num_experts as usize;
        let max_t = p.max_tiles as usize;
        let dy = args.buffer_slice::<f32>(0, slots * out_d)?;
        let w = args.buffer_slice::<f32>(1, e_cnt * out_d * in_d)?;
        let tile_e = args.buffer_slice::<u32>(2, max_t)?;
        let tile_s = args.buffer_slice::<u32>(3, max_t)?;
        let tile_r = args.buffer_slice::<u32>(4, max_t)?;
        let tile_cnt = args.buffer_slice::<u32>(5, 1)?[0] as usize;
        let dx = args.buffer_mut_slice::<f32>(6, slots * in_d)?;
        for tid in 0..tile_cnt {
            let e = tile_e[tid] as usize;
            let s0 = tile_s[tid] as usize;
            let rows = tile_r[tid] as usize;
            let wb = e * out_d * in_d;
            for r in 0..rows {
                let dyb = (s0 + r) * out_d;
                let dxb = (s0 + r) * in_d;
                for i in 0..in_d {
                    let mut acc = 0.0_f32;
                    for o in 0..out_d {
                        acc = dy[dyb + o].mul_add(w[wb + o * in_d + i], acc);
                    }
                    if p.act_mode != 0 {
                        dx[dxb + i] += acc;
                    } else {
                        dx[dxb + i] = acc;
                    }
                }
            }
        }
        Ok(())
    });

    b.register("moe_grouped_gemm_bwd_dw_f32", |args| {
        let p = args.bytes_as::<MoeGroupedGemmParams>(7)?;
        let slots = p.total_slots as usize;
        let in_d = p.in_dim as usize;
        let out_d = p.out_dim as usize;
        let e_cnt = p.num_experts as usize;
        let max_t = p.max_tiles as usize;
        let dy = args.buffer_slice::<f32>(0, slots * out_d)?;
        let perm_x = args.buffer_slice::<f32>(1, slots * in_d)?;
        let tile_e = args.buffer_slice::<u32>(2, max_t)?;
        let tile_s = args.buffer_slice::<u32>(3, max_t)?;
        let tile_r = args.buffer_slice::<u32>(4, max_t)?;
        let tile_cnt = args.buffer_slice::<u32>(5, 1)?[0] as usize;
        let dw = args.buffer_mut_slice::<f32>(6, e_cnt * out_d * in_d)?;
        for tid in 0..tile_cnt {
            let e = tile_e[tid] as usize;
            let s0 = tile_s[tid] as usize;
            let rows = tile_r[tid] as usize;
            let wb = e * out_d * in_d;
            for r in 0..rows {
                let dyb = (s0 + r) * out_d;
                let xb = (s0 + r) * in_d;
                for o in 0..out_d {
                    let g = dy[dyb + o];
                    let wr = wb + o * in_d;
                    for i in 0..in_d {
                        dw[wr + i] = g.mul_add(perm_x[xb + i], dw[wr + i]);
                    }
                }
            }
        }
        Ok(())
    });

    b.register("moe_unpermute_combine_fwd_f32", |args| {
        let p = args.bytes_as::<MoePermuteParams>(4)?;
        let n = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let k = p.top_k as usize;
        let slots = p.total_slots as usize;
        let exp_out = args.buffer_slice::<f32>(0, slots * d)?;
        let map = args.buffer_slice::<u32>(1, slots)?;
        let weights = args.buffer_slice::<f32>(2, slots)?;
        let y = args.buffer_mut_slice::<f32>(3, n * d)?;
        for t in 0..n {
            for col in 0..d {
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    let slot = map[t * k + kk] as usize;
                    acc = weights[t * k + kk].mul_add(exp_out[slot * d + col], acc);
                }
                y[t * d + col] = acc;
            }
        }
        Ok(())
    });

    b.register("moe_unpermute_combine_bwd_f32", |args| {
        let p = args.bytes_as::<MoePermuteParams>(6)?;
        let n = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let k = p.top_k as usize;
        let slots = p.total_slots as usize;
        let dy = args.buffer_slice::<f32>(0, n * d)?;
        let exp_out = args.buffer_slice::<f32>(1, slots * d)?;
        let map = args.buffer_slice::<u32>(2, slots)?;
        let weights = args.buffer_slice::<f32>(3, slots)?;
        let d_exp = args.buffer_mut_slice::<f32>(4, slots * d)?;
        let d_w = args.buffer_mut_slice::<f32>(5, slots)?;
        for gid in 0..slots {
            let t = gid / k;
            let slot = map[gid] as usize;
            let w = weights[gid];
            let mut dw = 0.0_f32;
            for col in 0..d {
                let g = dy[t * d + col];
                d_exp[slot * d + col] = g * w;
                dw = g.mul_add(exp_out[slot * d + col], dw);
            }
            d_w[gid] = dw;
        }
        Ok(())
    });

    b.register("moe_unpermute_dx_f32", |args| {
        let p = args.bytes_as::<MoePermuteParams>(3)?;
        let n = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let k = p.top_k as usize;
        let slots = p.total_slots as usize;
        let d_perm = args.buffer_slice::<f32>(0, slots * d)?;
        let map = args.buffer_slice::<u32>(1, slots)?;
        let dx = args.buffer_mut_slice::<f32>(2, n * d)?;
        for t in 0..n {
            for col in 0..d {
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    let slot = map[t * k + kk] as usize;
                    acc += d_perm[slot * d + col];
                }
                dx[t * d + col] = acc;
            }
        }
        Ok(())
    });

    b.register("moe_router_bwd_f32", |args| {
        let p = args.bytes_as::<MoeRouterTrainParams>(7)?;
        let n = p.num_tokens as usize;
        let e_cnt = p.num_experts as usize;
        let k_cnt = p.top_k as usize;
        let probs = args.buffer_slice::<f32>(0, n * e_cnt)?;
        let lse = args.buffer_slice::<f32>(1, n)?;
        let topk_ids = args.buffer_slice::<u32>(2, n * k_cnt)?;
        let topk_w = args.buffer_slice::<f32>(3, n * k_cnt)?;
        let d_topk_w = args.buffer_slice::<f32>(4, n * k_cnt)?;
        let counts = args.buffer_slice::<u32>(5, e_cnt)?;
        let d_logits = args.buffer_mut_slice::<f32>(6, n * e_cnt)?;
        let n_f = (p.num_tokens.max(1)) as f32;
        let nk_f = ((p.num_tokens * p.top_k).max(1)) as f32;

        for (t, &lse_t) in lse.iter().enumerate().take(n) {
            let rb = t * e_cnt;
            let tkb = t * k_cnt;
            let mut sel_sum = 0.0_f32;
            let mut gw_dot_w = 0.0_f32;
            for k in 0..k_cnt {
                let id = topk_ids[tkb + k] as usize;
                sel_sum += probs[rb + id];
                gw_dot_w = d_topk_w[tkb + k].mul_add(topk_w[tkb + k], gw_dot_w);
            }
            let inv_sel = 1.0 / sel_sum.max(1e-30);
            let mut dp_vec = vec![0.0_f32; e_cnt];
            let mut dot_p = 0.0_f32;
            for e in 0..e_cnt {
                let f_e = (counts[e] as f32) / nk_f;
                let mut dp = p.aux_loss_coef * ((e_cnt as f32) / n_f) * f_e;
                for k in 0..k_cnt {
                    if topk_ids[tkb + k] as usize == e {
                        let gw = d_topk_w[tkb + k];
                        dp += if p.norm_topk_prob != 0 {
                            (gw - gw_dot_w) * inv_sel
                        } else {
                            gw
                        };
                    }
                }
                dp_vec[e] = dp;
                dot_p = probs[rb + e].mul_add(dp, dot_p);
            }
            let z_scale = 2.0 * p.z_loss_coef * lse_t / n_f;
            for e in 0..e_cnt {
                let pr = probs[rb + e];
                d_logits[rb + e] = pr * (dp_vec[e] - dot_p) + z_scale * pr;
            }
        }
        Ok(())
    });

    b.register("moe_relu2_act_fwd_f32", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let x = args.buffer_slice::<f32>(0, count)?;
        let y = args.buffer_mut_slice::<f32>(1, count)?;
        for i in 0..count {
            let v = x[i].max(0.0);
            y[i] = v * v;
        }
        Ok(())
    });

    b.register("moe_relu2_act_bwd_f32", |args| {
        let count = args.bytes_as::<u32>(3)? as usize;
        let x = args.buffer_slice::<f32>(0, count)?;
        let dy = args.buffer_slice::<f32>(1, count)?;
        let dx = args.buffer_mut_slice::<f32>(2, count)?;
        for i in 0..count {
            let v = x[i].max(0.0);
            dx[i] = 2.0 * v * dy[i];
        }
        Ok(())
    });

    b.register("moe_silu_act_fwd_f32", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let x = args.buffer_slice::<f32>(0, count)?;
        let y = args.buffer_mut_slice::<f32>(1, count)?;
        for i in 0..count {
            let v = x[i];
            let sig = 1.0 / (1.0 + (-v).exp());
            y[i] = v * sig;
        }
        Ok(())
    });

    b.register("moe_silu_act_bwd_f32", |args| {
        let count = args.bytes_as::<u32>(3)? as usize;
        let x = args.buffer_slice::<f32>(0, count)?;
        let dy = args.buffer_slice::<f32>(1, count)?;
        let dx = args.buffer_mut_slice::<f32>(2, count)?;
        for i in 0..count {
            let v = x[i];
            let sig = 1.0 / (1.0 + (-v).exp());
            dx[i] = dy[i] * sig * (1.0 + v * (1.0 - sig));
        }
        Ok(())
    });

    b.register("moe_swiglu_act_fwd_f32", |args| {
        let count = args.bytes_as::<u32>(3)? as usize;
        let gate = args.buffer_slice::<f32>(0, count)?;
        let up = args.buffer_slice::<f32>(1, count)?;
        let out = args.buffer_mut_slice::<f32>(2, count)?;
        for i in 0..count {
            let g = gate[i];
            let sig = 1.0 / (1.0 + (-g).exp());
            out[i] = (g * sig) * up[i];
        }
        Ok(())
    });

    b.register("moe_swiglu_act_bwd_f32", |args| {
        let count = args.bytes_as::<u32>(5)? as usize;
        let gate = args.buffer_slice::<f32>(0, count)?;
        let up = args.buffer_slice::<f32>(1, count)?;
        let dy = args.buffer_slice::<f32>(2, count)?;
        let d_gate = args.buffer_mut_slice::<f32>(3, count)?;
        let d_up = args.buffer_mut_slice::<f32>(4, count)?;
        for i in 0..count {
            let g = gate[i];
            let sig = 1.0 / (1.0 + (-g).exp());
            let silu_g = g * sig;
            let dsilu = sig * (1.0 + g * (1.0 - sig));
            d_gate[i] = dy[i] * up[i] * dsilu;
            d_up[i] = dy[i] * silu_g;
        }
        Ok(())
    });

    b.register("moe_router_loss_bwd_f32", |args| {
        let p = args.bytes_as::<MoeRouterTrainParams>(6)?;
        let n = p.num_tokens as usize;
        let e_cnt = p.num_experts as usize;
        let k_cnt = p.top_k as usize;
        let probs = args.buffer_slice::<f32>(0, n * e_cnt)?;
        let lse = args.buffer_slice::<f32>(1, n)?;
        let counts = args.buffer_slice::<u32>(2, e_cnt)?;
        let d_aux = args.buffer_slice::<f32>(3, 1)?[0] * p.aux_loss_coef;
        let d_z = args.buffer_slice::<f32>(4, 1)?[0] * p.z_loss_coef;
        let d_logits = args.buffer_mut_slice::<f32>(5, n * e_cnt)?;

        let n_f = (p.num_tokens.max(1)) as f32;
        let nk_f = ((p.num_tokens * k_cnt as u32).max(1)) as f32;
        for (t, &lse_t) in lse.iter().enumerate().take(n) {
            let rb = t * e_cnt;
            let mut dot_p = 0.0_f32;
            for e in 0..e_cnt {
                let pr = probs[rb + e];
                let f_e = (counts[e] as f32) / nk_f;
                let dp = d_aux * ((e_cnt as f32) / n_f) * f_e;
                dot_p = pr.mul_add(dp, dot_p);
            }
            let z_scale = 2.0 * d_z * lse_t / n_f;
            for e in 0..e_cnt {
                let pr = probs[rb + e];
                let f_e = (counts[e] as f32) / nk_f;
                let dp = d_aux * ((e_cnt as f32) / n_f) * f_e;
                d_logits[rb + e] = pr * (dp - dot_p) + z_scale * pr;
            }
        }
        Ok(())
    });
}
