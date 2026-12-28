// 2-Pass 1 MiB Chunked Online Top-K KL Distillation & Teacher Top-K Extraction Metal Shaders
// (`clade:DES-545` §2.3 #2, D3; `clade:PLAN-125` PR-4.1).
//
// Compiles cleanly across Metal 2.4 / 3.1 / 4.0 / 4.1 with 1:1 ABI parity against
// `crates/ops/cuda/distill_kl.cu` and `crates/ops/src/cpu_distill.rs`.

#include <metal_stdlib>
using namespace metal;

constant uint DISTILL_MAX_TOP_K_MTL = 128u;

struct DistillKlTileParams {
    uint rows;
    uint chunk_v;
    uint v_offset;
    uint top_k;
    float temperature;
    float softcap;
    uint is_first;
    uint has_subspace_weights;
    uint scale_by_t2;
    uint renormalize_topk;
    uint has_vocab_map;
    uint vocab_map_len;
};

static inline float distill_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline ushort distill_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint rounding = 0x7FFFu + ((u >> 16) & 1u);
    return ushort((u + rounding) >> 16);
}

static inline float distill_apply_softcap(float z, float softcap) {
    if (softcap <= 0.0f) return z;
    return softcap * tanh(z / softcap);
}

static inline float distill_softcap_deriv(float z, float softcap) {
    if (softcap <= 0.0f) return 1.0f;
    float t = tanh(z / softcap);
    return max(0.0f, 1.0f - t * t);
}

static inline uint distill_f32_order_key(float v) {
    uint bits = as_type<uint>(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

kernel void distill_kl_lse_update_bf16(
    device const ushort* z_tile [[buffer(0)]],
    device const uint* teacher_ids [[buffer(1)]],
    device const float* teacher_probs [[buffer(2)]],
    device const float* subspace_weights [[buffer(3)]],
    device const float* row_weights [[buffer(4)]],
    device float* row_max [[buffer(5)]],
    device float* row_sum [[buffer(6)]],
    device float* kl_acc [[buffer(7)]],
    device float* mass_acc [[buffer(8)]],
    constant DistillKlTileParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = tg_pos.y;
    if (r >= p.rows) return;
    float rw = row_weights[r];
    if (rw == 0.0f) {
        if (tid == 0u && p.is_first != 0u) {
            row_max[r] = 0.0f;
            row_sum[r] = 1.0f;
            kl_acc[r] = 0.0f;
            mass_acc[r] = 0.0f;
        }
        return;
    }

    float inv_t = 1.0f / p.temperature;
    ulong base = ulong(r) * p.chunk_v;

    float lmax = -1e30f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = distill_apply_softcap(distill_bf16_to_f32(z_tile[base + j]), p.softcap) * inv_t;
        lmax = max(lmax, s);
    }

    threadgroup float sg_buf[8];
    threadgroup float sg_buf2[8];
    threadgroup float tile_max_s;
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) tile_max_s = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tm = tile_max_s;

    float lsum = 0.0f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = distill_apply_softcap(distill_bf16_to_f32(z_tile[base + j]), p.softcap) * inv_t;
        lsum += exp(s - tm);
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_kl = 0.0f;
    float local_mass = 0.0f;
    ulong t_base = ulong(r) * p.top_k;
    for (uint m = tid; m < p.top_k; m += 256u) {
        uint id = teacher_ids[t_base + m];
        if (id != 0xFFFFFFFFu && id >= p.v_offset && id < p.v_offset + p.chunk_v) {
            float pt = teacher_probs[t_base + m];
            if (pt > 0.0f) {
                float sw = (p.has_subspace_weights != 0u) ? subspace_weights[id] : 1.0f;
                float wpt = sw * pt;
                float z_raw = distill_bf16_to_f32(z_tile[base + ulong(id - p.v_offset)]);
                float s = distill_apply_softcap(z_raw, p.softcap) * inv_t;
                local_kl += wpt * (log(max(pt, 1e-30f)) - s);
                local_mass += wpt;
            }
        }
    }
    float skl = simd_sum(local_kl);
    float smass = simd_sum(local_mass);
    if (lane == 0u) sg_buf2[sg] = skl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_kl = 0.0f;
    if (sg == 0u) {
        tot_kl = simd_sum((lane < 8u) ? sg_buf2[lane] : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sg_buf2[sg] = smass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot_s = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        float tot_mass = simd_sum((lane < 8u) ? sg_buf2[lane] : 0.0f);
        if (lane == 0u) {
            if (p.is_first != 0u) {
                row_max[r] = tm;
                row_sum[r] = tot_s;
                kl_acc[r] = tot_kl;
                mass_acc[r] = tot_mass;
            } else {
                float pm = row_max[r];
                float ps = row_sum[r];
                float nm = max(pm, tm);
                row_max[r] = nm;
                row_sum[r] = ps * exp(pm - nm) + tot_s * exp(tm - nm);
                kl_acc[r] += tot_kl;
                mass_acc[r] += tot_mass;
            }
        }
    }
}

kernel void distill_kl_loss_finalize_f32(
    device const float* row_max [[buffer(0)]],
    device const float* row_sum [[buffer(1)]],
    device const float* kl_acc [[buffer(2)]],
    device const float* mass_acc [[buffer(3)]],
    device const float* row_weights [[buffer(4)]],
    device float* lse_out [[buffer(5)]],
    device float* loss_out [[buffer(6)]],
    constant DistillKlTileParams& p [[buffer(7)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.rows) return;
    float rw = row_weights[r];
    float mass = mass_acc[r];
    if (rw == 0.0f || mass <= 0.0f) {
        lse_out[r] = 0.0f;
        loss_out[r] = 0.0f;
        return;
    }
    float lse = row_max[r] + log(max(row_sum[r], 1e-30f));
    float loss_t_mult = (p.scale_by_t2 != 0u) ? (p.temperature * p.temperature) : 1.0f;
    lse_out[r] = lse;
    loss_out[r] = rw * loss_t_mult * (mass * lse + kl_acc[r]);
}

kernel void distill_kl_dlogits_tile_bf16(
    device ushort* z_tile [[buffer(0)]],
    device const float* lse [[buffer(1)]],
    device const float* mass_acc [[buffer(2)]],
    device const uint* teacher_ids [[buffer(3)]],
    device const float* teacher_probs [[buffer(4)]],
    device const float* subspace_weights [[buffer(5)]],
    device const float* row_weights [[buffer(6)]],
    constant DistillKlTileParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = tg_pos.y;
    if (r >= p.rows) return;
    ulong base = ulong(r) * p.chunk_v;
    float rw = row_weights[r];
    float mass = mass_acc[r];
    if (rw == 0.0f || mass <= 0.0f) {
        for (uint j = tid; j < p.chunk_v; j += 256u) {
            z_tile[base + j] = 0u;
        }
        return;
    }

    threadgroup uint sh_col[DISTILL_MAX_TOP_K_MTL];
    threadgroup float sh_wpt[DISTILL_MAX_TOP_K_MTL];
    threadgroup uint sh_cnt;

    if (tid == 0u) {
        uint cnt = 0u;
        ulong t_base = ulong(r) * p.top_k;
        uint k_lim = min(p.top_k, DISTILL_MAX_TOP_K_MTL);
        for (uint m = 0u; m < k_lim; ++m) {
            uint id = teacher_ids[t_base + m];
            if (id != 0xFFFFFFFFu && id >= p.v_offset && id < p.v_offset + p.chunk_v) {
                float pt = teacher_probs[t_base + m];
                if (pt > 0.0f) {
                    float sw = (p.has_subspace_weights != 0u) ? subspace_weights[id] : 1.0f;
                    sh_col[cnt] = id - p.v_offset;
                    sh_wpt[cnt] = sw * pt;
                    cnt += 1u;
                }
            }
        }
        sh_cnt = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = sh_cnt;
    float inv_t = 1.0f / p.temperature;
    float grad_t_mult = (p.scale_by_t2 != 0u) ? p.temperature : inv_t;
    float lse_r = lse[r];
    float scale_rw = rw * grad_t_mult;

    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float z_raw = distill_bf16_to_f32(z_tile[base + j]);
        float s = distill_apply_softcap(z_raw, p.softcap) * inv_t;
        float p_s = exp(s - lse_r);
        float hit_wpt = 0.0f;
        for (uint h = 0u; h < cnt; ++h) {
            if (sh_col[h] == j) {
                hit_wpt += sh_wpt[h];
            }
        }
        float d_z = scale_rw * (mass * p_s - hit_wpt) * distill_softcap_deriv(z_raw, p.softcap);
        z_tile[base + j] = distill_f32_to_bf16(d_z);
    }
}

kernel void distill_teacher_topk_tile_bf16(
    device const ushort* z_tile [[buffer(0)]],
    device float* row_max [[buffer(1)]],
    device float* row_sum [[buffer(2)]],
    device float* topk_vals [[buffer(3)]],
    device uint* topk_ids [[buffer(4)]],
    constant DistillKlTileParams& p [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint r = tg_pos.y;
    if (r >= p.rows) return;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float inv_t = 1.0f / p.temperature;
    ulong base = ulong(r) * p.chunk_v;
    uint k_lim = min(p.top_k, DISTILL_MAX_TOP_K_MTL);

    threadgroup float sg_buf[8];
    threadgroup uint sg_key[8];
    threadgroup uint sg_col[8];
    threadgroup float sh_vals[DISTILL_MAX_TOP_K_MTL];
    threadgroup uint sh_ids[DISTILL_MAX_TOP_K_MTL];
    threadgroup float tile_max_s;
    threadgroup float min_val_s;
    threadgroup uint min_slot_s;
    threadgroup uint prev_key_s;
    threadgroup uint prev_col_s;
    threadgroup uint has_prev_s;
    threadgroup uint done_s;

    float lmax = -1e30f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = distill_apply_softcap(distill_bf16_to_f32(z_tile[base + j]), p.softcap) * inv_t;
        lmax = max(lmax, s);
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) tile_max_s = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tm = tile_max_s;

    float lsum = 0.0f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = distill_apply_softcap(distill_bf16_to_f32(z_tile[base + j]), p.softcap) * inv_t;
        lsum += exp(s - tm);
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot_s = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) {
            if (p.is_first != 0u) {
                row_max[r] = tm;
                row_sum[r] = tot_s;
            } else {
                float pm = row_max[r];
                float ps = row_sum[r];
                float nm = max(pm, tm);
                row_max[r] = nm;
                row_sum[r] = ps * exp(pm - nm) + tot_s * exp(tm - nm);
            }
        }
    }

    ulong tk_base = ulong(r) * p.top_k;
    if (tid < k_lim) {
        if (p.is_first != 0u) {
            sh_vals[tid] = -1e38f;
            sh_ids[tid] = 0xFFFFFFFFu;
        } else {
            sh_vals[tid] = topk_vals[tk_base + tid];
            sh_ids[tid] = topk_ids[tk_base + tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float mv = sh_vals[0];
        uint ms = 0u;
        for (uint m = 1u; m < k_lim; ++m) {
            if (sh_vals[m] < mv) {
                mv = sh_vals[m];
                ms = m;
            }
        }
        min_val_s = mv;
        min_slot_s = ms;
        prev_key_s = 0u;
        prev_col_s = 0u;
        has_prev_s = 0u;
        done_s = (tm <= mv) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (done_s != 0u) {
        if (p.is_first != 0u && tid < k_lim) {
            topk_vals[tk_base + tid] = sh_vals[tid];
            topk_ids[tk_base + tid] = sh_ids[tid];
        }
        return;
    }

    for (uint iter = 0u; iter < k_lim; ++iter) {
        if (done_s != 0u) break;
        float cur_min = min_val_s;
        uint has_prev = has_prev_s;
        uint p_key = prev_key_s;
        uint p_col = prev_col_s;

        uint best_k = 0u;
        uint best_c = 0xFFFFFFFFu;
        float best_v = -1e38f;
        for (uint j = tid; j < p.chunk_v; j += 256u) {
            float s = distill_apply_softcap(distill_bf16_to_f32(z_tile[base + j]), p.softcap) * inv_t;
            if (!isfinite(s) || s <= cur_min) continue;
            uint key = distill_f32_order_key(s);
            if (has_prev != 0u && (key > p_key || (key == p_key && j <= p_col))) continue;
            if (best_c == 0xFFFFFFFFu || key > best_k || (key == best_k && j < best_c)) {
                best_k = key;
                best_c = j;
                best_v = s;
            }
        }

        for (ushort off = 16; off > 0; off >>= 1) {
            uint ok = simd_shuffle_down(best_k, off);
            uint oc = simd_shuffle_down(best_c, off);
            float ov = simd_shuffle_down(best_v, off);
            if (oc != 0xFFFFFFFFu && (best_c == 0xFFFFFFFFu || ok > best_k || (ok == best_k && oc < best_c))) {
                best_k = ok;
                best_c = oc;
                best_v = ov;
            }
        }
        if (lane == 0u) {
            sg_key[sg] = best_k;
            sg_col[sg] = best_c;
            sg_buf[sg] = best_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint fk = 0u;
            uint fc = 0xFFFFFFFFu;
            float fv = -1e38f;
            for (uint w = 0u; w < 8u; ++w) {
                uint oc = sg_col[w];
                uint ok = sg_key[w];
                float ov = sg_buf[w];
                if (oc != 0xFFFFFFFFu && (fc == 0xFFFFFFFFu || ok > fk || (ok == fk && oc < fc))) {
                    fk = ok;
                    fc = oc;
                    fv = ov;
                }
            }
            if (fc == 0xFFFFFFFFu || fv <= min_val_s) {
                done_s = 1u;
            } else {
                sh_vals[min_slot_s] = fv;
                sh_ids[min_slot_s] = p.v_offset + fc;
                prev_key_s = fk;
                prev_col_s = fc;
                has_prev_s = 1u;
                float mv = sh_vals[0];
                uint ms = 0u;
                for (uint m = 1u; m < k_lim; ++m) {
                    if (sh_vals[m] < mv) {
                        mv = sh_vals[m];
                        ms = m;
                    }
                }
                min_val_s = mv;
                min_slot_s = ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < k_lim) {
        topk_vals[tk_base + tid] = sh_vals[tid];
        topk_ids[tk_base + tid] = sh_ids[tid];
    }
}

kernel void distill_teacher_topk_finalize_f32(
    device const float* row_max [[buffer(0)]],
    device const float* row_sum [[buffer(1)]],
    device float* topk_vals_to_probs [[buffer(2)]],
    device uint* topk_ids [[buffer(3)]],
    device const uint* vocab_map [[buffer(4)]],
    constant DistillKlTileParams& p [[buffer(5)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.rows) return;
    float lse = row_max[r] + log(max(row_sum[r], 1e-30f));
    ulong base = ulong(r) * p.top_k;
    float p_sum = 0.0f;
    for (uint m = 0u; m < p.top_k; ++m) {
        uint id = topk_ids[base + m];
        if (id == 0xFFFFFFFFu) {
            topk_vals_to_probs[base + m] = 0.0f;
            continue;
        }
        if (p.has_vocab_map != 0u) {
            id = (id < p.vocab_map_len) ? vocab_map[id] : 0xFFFFFFFFu;
            topk_ids[base + m] = id;
            if (id == 0xFFFFFFFFu) {
                topk_vals_to_probs[base + m] = 0.0f;
                continue;
            }
        }
        float prob = exp(topk_vals_to_probs[base + m] - lse);
        topk_vals_to_probs[base + m] = prob;
        p_sum += prob;
    }
    if (p.renormalize_topk != 0u && p_sum > 0.0f) {
        float inv_sum = 1.0f / p_sum;
        for (uint m = 0u; m < p.top_k; ++m) {
            topk_vals_to_probs[base + m] *= inv_sum;
        }
    }
}

struct AudioConvReorderBwdParams {
    uint b;
    uint f;
    uint t;
    uint c;
};

kernel void audio_conv_reorder_fwd_bf16(
    device const ushort* inp [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant AudioConvReorderBwdParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cf = gid.x;
    uint bt = gid.y;
    uint total_cf = p.c * p.f;
    uint total_bt = p.b * p.t;
    if (cf >= total_cf || bt >= total_bt) return;
    uint bi = bt / p.t;
    uint ti = bt - bi * p.t;
    uint ci = cf / p.f;
    uint fi = cf - ci * p.f;
    ulong src = (((ulong(bi) * p.f + fi) * p.t + ti) * p.c) + ci;
    out[ulong(bt) * total_cf + cf] = inp[src];
}

kernel void audio_conv_reorder_bwd_bf16(
    device const ushort* d_out [[buffer(0)]],
    device ushort* d_inp [[buffer(1)]],
    constant AudioConvReorderBwdParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint cf = gid.x;
    uint bt = gid.y;
    uint total_cf = p.c * p.f;
    uint total_bt = p.b * p.t;
    if (cf >= total_cf || bt >= total_bt) return;
    uint bi = bt / p.t;
    uint ti = bt - bi * p.t;
    uint ci = cf / p.f;
    uint fi = cf - ci * p.f;
    ulong dst = (((ulong(bi) * p.f + fi) * p.t + ti) * p.c) + ci;
    d_inp[dst] = d_out[ulong(bt) * total_cf + cf];
}
