// 2-Pass 1 MiB Chunked Online Top-K KL Distillation & Teacher Top-K Extraction CUDA Kernels
// (`clade:DES-545` §2.3 #2, D3; `clade:PLAN-125` PR-4.1).
//
// Peak logits workspace is fixed to `CceScratch` (~1.0 MiB, `128 x 4096` BF16 tile) regardless
// of sequence length or vocabulary size (e.g. `V = 151,936`). Supports arbitrary temperature `T`,
// optional Gemma logit softcapping, `T^2` Hinton scaling, generic `VocabIndexMap` remapping, and
// generic `SubspaceWeightTable` token weighting with zero host synchronization.

#include "common.cuh"

static constexpr uint DISTILL_MAX_TOP_K_CU = 128u;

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

static __device__ __forceinline__ float distill_apply_softcap(float z, float softcap) {
    if (softcap <= 0.0f) return z;
    return softcap * tanhf(z / softcap);
}

static __device__ __forceinline__ float distill_softcap_deriv(float z, float softcap) {
    if (softcap <= 0.0f) return 1.0f;
    float t = tanhf(z / softcap);
    return fmaxf(0.0f, 1.0f - t * t);
}

static __device__ __forceinline__ uint distill_f32_order_key(float v) {
    uint bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

TENSA_KERNEL_BOUNDS(256, 4) distill_kl_lse_update_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* z_tile,
    const uint* teacher_ids,
    const float* teacher_probs,
    const float* subspace_weights,
    const float* row_weights,
    float* row_max,
    float* row_sum,
    float* kl_acc,
    float* mass_acc,
    const DistillKlTileParams p
) {
    const uint r = threadgroup_position_in_grid().y;
    if (r >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const float rw = row_weights[r];
    if (rw == 0.0f) {
        if (tid == 0u && p.is_first != 0u) {
            row_max[r] = 0.0f;
            row_sum[r] = 1.0f;
            kl_acc[r] = 0.0f;
            mass_acc[r] = 0.0f;
        }
        return;
    }

    const float inv_t = 1.0f / p.temperature;
    const ulong base = static_cast<ulong>(r) * p.chunk_v;
    const bool vec4 = ((p.chunk_v & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(z_tile + base) & 7ull) == 0ull);

    float lmax = -1e30f;
    if (vec4 && p.softcap <= 0.0f) {
        const uint cv4 = p.chunk_v >> 2;
        const uint2* z4 = reinterpret_cast<const uint2*>(z_tile + base);
        for (uint j = tid; j < cv4; j += 256u) {
            uint2 pk = __ldg(z4 + j);
            float f0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu)) * inv_t;
            float f1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16)) * inv_t;
            float f2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu)) * inv_t;
            float f3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16)) * inv_t;
            lmax = fmaxf(lmax, fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)));
        }
    } else {
        for (uint j = tid; j < p.chunk_v; j += 256u) {
            float s = distill_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
            lmax = fmaxf(lmax, s);
        }
    }

    __shared__ float sg_buf[8];
    __shared__ float sg_buf2[8];
    __shared__ float tile_max_s;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    __syncthreads();
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) tile_max_s = m;
    }
    __syncthreads();
    const float tm = tile_max_s;

    float lsum = 0.0f;
    if (vec4 && p.softcap <= 0.0f) {
        const uint cv4 = p.chunk_v >> 2;
        const uint2* z4 = reinterpret_cast<const uint2*>(z_tile + base);
        for (uint j = tid; j < cv4; j += 256u) {
            uint2 pk = __ldg(z4 + j);
            lsum += __expf(bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu)) * inv_t - tm);
            lsum += __expf(bf16_to_f32(static_cast<ushort>(pk.x >> 16)) * inv_t - tm);
            lsum += __expf(bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu)) * inv_t - tm);
            lsum += __expf(bf16_to_f32(static_cast<ushort>(pk.y >> 16)) * inv_t - tm);
        }
    } else {
        for (uint j = tid; j < p.chunk_v; j += 256u) {
            float s = distill_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
            lsum += __expf(s - tm);
        }
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();

    // Parallel scan of this row's sparse Top-K teacher hits inside `[v_offset, v_offset + chunk_v)`
    float local_kl = 0.0f;
    float local_mass = 0.0f;
    const ulong t_base = static_cast<ulong>(r) * p.top_k;
    for (uint m = tid; m < p.top_k; m += 256u) {
        const uint id = __ldg(teacher_ids + t_base + m);
        if (id != 0xFFFFFFFFu && id >= p.v_offset && id < p.v_offset + p.chunk_v) {
            const float pt = __ldg(teacher_probs + t_base + m);
            if (pt > 0.0f) {
                const float sw = (p.has_subspace_weights != 0u) ? __ldg(subspace_weights + id) : 1.0f;
                const float wpt = sw * pt;
                const float z_raw = bf16_to_f32(__ldg(z_tile + base + static_cast<ulong>(id - p.v_offset)));
                const float s = distill_apply_softcap(z_raw, p.softcap) * inv_t;
                local_kl += wpt * (logf(fmaxf(pt, 1e-30f)) - s);
                local_mass += wpt;
            }
        }
    }
    float skl = simd_sum(local_kl);
    float smass = simd_sum(local_mass);
    if (lane == 0u) {
        sg_buf2[sg] = skl;
    }
    __syncthreads();
    float tot_kl = 0.0f;
    if (sg == 0u) {
        tot_kl = simd_sum((lane < 8u) ? sg_buf2[lane] : 0.0f);
    }
    __syncthreads();
    if (lane == 0u) {
        sg_buf2[sg] = smass;
    }
    __syncthreads();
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
                float nm = fmaxf(pm, tm);
                row_max[r] = nm;
                row_sum[r] = ps * expf(pm - nm) + tot_s * expf(tm - nm);
                kl_acc[r] += tot_kl;
                mass_acc[r] += tot_mass;
            }
        }
    }
}

TENSA_KERNEL distill_kl_loss_finalize_f32(
    TENSA_GRID_PARAM,
    const float* row_max,
    const float* row_sum,
    const float* kl_acc,
    const float* mass_acc,
    const float* row_weights,
    float* lse_out,
    float* loss_out,
    const DistillKlTileParams p
) {
    const uint r = thread_position_in_grid().x;
    if (r >= p.rows) return;
    const float rw = row_weights[r];
    const float mass = mass_acc[r];
    if (rw == 0.0f || mass <= 0.0f) {
        lse_out[r] = 0.0f;
        loss_out[r] = 0.0f;
        return;
    }
    const float lse = row_max[r] + logf(fmaxf(row_sum[r], 1e-30f));
    const float loss_t_mult = (p.scale_by_t2 != 0u) ? (p.temperature * p.temperature) : 1.0f;
    lse_out[r] = lse;
    loss_out[r] = rw * loss_t_mult * (mass * lse + kl_acc[r]);
}

TENSA_KERNEL_BOUNDS(256, 4) distill_kl_dlogits_tile_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ z_tile,
    const float* __restrict__ lse,
    const float* __restrict__ mass_acc,
    const uint* __restrict__ teacher_ids,
    const float* __restrict__ teacher_probs,
    const float* __restrict__ subspace_weights,
    const float* __restrict__ row_weights,
    const DistillKlTileParams p
) {
    const uint r = threadgroup_position_in_grid().y;
    if (r >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const ulong base = static_cast<ulong>(r) * p.chunk_v;
    const float rw = __ldg(row_weights + r);
    const float mass = __ldg(mass_acc + r);
    if (rw == 0.0f || mass <= 0.0f) {
        for (uint j = tid; j < p.chunk_v; j += 256u) {
            z_tile[base + j] = f32_to_bf16(0.0f);
        }
        return;
    }

    __shared__ uint sh_raw_col[DISTILL_MAX_TOP_K_CU];
    __shared__ float sh_raw_wpt[DISTILL_MAX_TOP_K_CU];
    __shared__ uint sh_warp_mask[4];
    __shared__ uint sh_col[DISTILL_MAX_TOP_K_CU];
    __shared__ float sh_wpt[DISTILL_MAX_TOP_K_CU];
    __shared__ float sh_zraw[DISTILL_MAX_TOP_K_CU];
    __shared__ uint sh_cnt;

    // Parallel ballot-filtered Top-K hit discovery: all `tid < k_lim` lanes check tile membership
    // concurrently, eliminating 64-128 serial global loads on `tid == 0` when 97%+ miss this tile.
    const uint k_lim = (p.top_k < DISTILL_MAX_TOP_K_CU) ? p.top_k : DISTILL_MAX_TOP_K_CU;
    const ulong t_base = static_cast<ulong>(r) * p.top_k;
    bool is_hit = false;
    uint hit_col = 0u;
    float hit_wpt = 0.0f;
    if (tid < k_lim) {
        const uint id = __ldg(teacher_ids + t_base + tid);
        if (id != 0xFFFFFFFFu && id >= p.v_offset && id < p.v_offset + p.chunk_v) {
            const float pt = __ldg(teacher_probs + t_base + tid);
            if (pt > 0.0f) {
                const float sw = (p.has_subspace_weights != 0u) ? __ldg(subspace_weights + id) : 1.0f;
                is_hit = true;
                hit_col = id - p.v_offset;
                hit_wpt = sw * pt;
            }
        }
    }
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint hit_mask = __ballot_sync(TENSA_FULL_MASK, is_hit);
    if (warp_id < 4u) {
        if (is_hit) {
            sh_raw_col[tid] = hit_col;
            sh_raw_wpt[tid] = hit_wpt;
        }
        if (lane == 0u) {
            sh_warp_mask[warp_id] = hit_mask;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const uint any_mask = sh_warp_mask[0] | sh_warp_mask[1] | sh_warp_mask[2] | sh_warp_mask[3];
        uint cnt = 0u;
        if (any_mask != 0u) {
            for (uint w = 0u; w < 4u; ++w) {
                uint m = sh_warp_mask[w];
                while (m != 0u) {
                    const uint b = static_cast<uint>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                    const uint idx = (w << 5) | b;
                    const uint col = sh_raw_col[idx];
                    const float wpt = sh_raw_wpt[idx];
                    bool merged = false;
                    for (uint prev = 0u; prev < cnt; ++prev) {
                        if (sh_col[prev] == col) {
                            sh_wpt[prev] += wpt;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        sh_col[cnt] = col;
                        sh_wpt[cnt] = wpt;
                        sh_zraw[cnt] = bf16_to_f32(z_tile[base + col]);
                        cnt += 1u;
                    }
                }
            }
        }
        sh_cnt = cnt;
    }
    __syncthreads();

    const uint cnt = sh_cnt;
    const float inv_t = 1.0f / p.temperature;
    const float grad_t_mult = (p.scale_by_t2 != 0u) ? p.temperature : inv_t;
    const float lse_r = __ldg(lse + r);
    const float scale_rw = rw * grad_t_mult;
    const float scale_mass = scale_rw * mass;

    // Full-bandwidth 128-bit `uint4` (8 BF16s/thread) or 64-bit `uint2` sweep across the tile,
    // then patch only the `cnt <= 128` sparse teacher hits using their cached exact `sh_zraw`.
    const bool vec8 = ((p.chunk_v & 7u) == 0u)
        && ((reinterpret_cast<unsigned long long>(z_tile + base) & 15ull) == 0ull);
    const bool vec4 = ((p.chunk_v & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(z_tile + base) & 7ull) == 0ull);
    if (vec8 && p.softcap <= 0.0f) {
        const uint cv8 = p.chunk_v >> 3;
        uint4* z8 = reinterpret_cast<uint4*>(z_tile + base);
        auto pack2 = [&](uint u) -> uint {
            float d0 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(u & 0xFFFFu)) * inv_t - lse_r);
            float d1 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(u >> 16)) * inv_t - lse_r);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return tensa_f32x2_to_bf16x2(d0, d1);
#else
            return tensa_pack_bf16x2(f32_to_bf16(d0), f32_to_bf16(d1));
#endif
        };
        for (uint j = tid; j < cv8; j += 256u) {
            uint4 pk = z8[j];
            uint4 out;
            out.x = pack2(pk.x);
            out.y = pack2(pk.y);
            out.z = pack2(pk.z);
            out.w = pack2(pk.w);
            z8[j] = out;
        }
    } else if (vec4 && p.softcap <= 0.0f) {
        const uint cv4 = p.chunk_v >> 2;
        uint2* z4 = reinterpret_cast<uint2*>(z_tile + base);
        for (uint j = tid; j < cv4; j += 256u) {
            uint2 pk = z4[j];
            float d0 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu)) * inv_t - lse_r);
            float d1 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(pk.x >> 16)) * inv_t - lse_r);
            float d2 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu)) * inv_t - lse_r);
            float d3 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(pk.y >> 16)) * inv_t - lse_r);
            uint2 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            out.x = tensa_f32x2_to_bf16x2(d0, d1);
            out.y = tensa_f32x2_to_bf16x2(d2, d3);
#else
            out.x = tensa_pack_bf16x2(f32_to_bf16(d0), f32_to_bf16(d1));
            out.y = tensa_pack_bf16x2(f32_to_bf16(d2), f32_to_bf16(d3));
#endif
            z4[j] = out;
        }
    } else {
        for (uint j = tid; j < p.chunk_v; j += 256u) {
            const float z_raw = bf16_to_f32(z_tile[base + j]);
            const float s = distill_apply_softcap(z_raw, p.softcap) * inv_t;
            const float d_z = scale_mass * __expf(s - lse_r) * distill_softcap_deriv(z_raw, p.softcap);
            z_tile[base + j] = f32_to_bf16(d_z);
        }
    }
    if (cnt > 0u) {
        __syncthreads();
        if (tid < cnt) {
            const uint col = sh_col[tid];
            const float z_raw = sh_zraw[tid];
            const float s = distill_apply_softcap(z_raw, p.softcap) * inv_t;
            const float p_s = __expf(s - lse_r);
            const float d_z = scale_rw * (mass * p_s - sh_wpt[tid]) * distill_softcap_deriv(z_raw, p.softcap);
            z_tile[base + col] = f32_to_bf16(d_z);
        }
    }
}

TENSA_KERNEL distill_teacher_topk_tile_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* z_tile,
    float* row_max,
    float* row_sum,
    float* topk_vals,
    uint* topk_ids,
    const DistillKlTileParams p
) {
    const uint r = threadgroup_position_in_grid().y;
    if (r >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const float inv_t = 1.0f / p.temperature;
    const ulong base = static_cast<ulong>(r) * p.chunk_v;
    const uint k_lim = (p.top_k < DISTILL_MAX_TOP_K_CU) ? p.top_k : DISTILL_MAX_TOP_K_CU;

    __shared__ float sg_buf[8];
    __shared__ uint sg_key[8];
    __shared__ uint sg_col[8];
    __shared__ float sh_vals[DISTILL_MAX_TOP_K_CU];
    __shared__ uint sh_ids[DISTILL_MAX_TOP_K_CU];
    __shared__ float tile_max_s;
    __shared__ float min_val_s;
    __shared__ uint min_slot_s;
    __shared__ uint prev_key_s;
    __shared__ uint prev_col_s;
    __shared__ uint has_prev_s;
    __shared__ uint done_s;

    // Step 1: exact online LSE over this vocabulary tile
    float lmax = -1e30f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = distill_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
        lmax = fmaxf(lmax, s);
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    __syncthreads();
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) tile_max_s = m;
    }
    __syncthreads();
    const float tm = tile_max_s;

    float lsum = 0.0f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = distill_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
        lsum += expf(s - tm);
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (sg == 0u) {
        float tot_s = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) {
            if (p.is_first != 0u) {
                row_max[r] = tm;
                row_sum[r] = tot_s;
            } else {
                float pm = row_max[r];
                float ps = row_sum[r];
                float nm = fmaxf(pm, tm);
                row_max[r] = nm;
                row_sum[r] = ps * expf(pm - nm) + tot_s * expf(tm - nm);
            }
        }
    }

    // Step 2: load running Top-K into shared memory
    const ulong tk_base = static_cast<ulong>(r) * p.top_k;
    if (tid < k_lim) {
        if (p.is_first != 0u) {
            sh_vals[tid] = -1e38f;
            sh_ids[tid] = 0xFFFFFFFFu;
        } else {
            sh_vals[tid] = topk_vals[tk_base + tid];
            sh_ids[tid] = topk_ids[tk_base + tid];
        }
    }
    __syncthreads();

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
    __syncthreads();

    // Step 3: early-exit if no element in this tile can beat the K-th running threshold
    if (done_s != 0u) {
        if (p.is_first != 0u && tid < k_lim) {
            topk_vals[tk_base + tid] = sh_vals[tid];
            topk_ids[tk_base + tid] = sh_ids[tid];
        }
        return;
    }

    for (uint iter = 0u; iter < k_lim; ++iter) {
        if (done_s != 0u) break;
        const float cur_min = min_val_s;
        const uint has_prev = has_prev_s;
        const uint p_key = prev_key_s;
        const uint p_col = prev_col_s;

        uint best_k = 0u;
        uint best_c = 0xFFFFFFFFu;
        float best_v = -1e38f;
        for (uint j = tid; j < p.chunk_v; j += 256u) {
            const float s = distill_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
            if (!isfinite(s) || s <= cur_min) continue;
            const uint key = distill_f32_order_key(s);
            if (has_prev != 0u && (key > p_key || (key == p_key && j <= p_col))) continue;
            if (best_c == 0xFFFFFFFFu || key > best_k || (key == best_k && j < best_c)) {
                best_k = key;
                best_c = j;
                best_v = s;
            }
        }

        // Warp-level argmax reduction
        for (int off = 16; off > 0; off >>= 1) {
            uint ok = __shfl_down_sync(0xFFFFFFFFu, best_k, off);
            uint oc = __shfl_down_sync(0xFFFFFFFFu, best_c, off);
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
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
        __syncthreads();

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
        __syncthreads();
    }

    if (tid < k_lim) {
        topk_vals[tk_base + tid] = sh_vals[tid];
        topk_ids[tk_base + tid] = sh_ids[tid];
    }
}

TENSA_KERNEL distill_teacher_topk_finalize_f32(
    TENSA_GRID_PARAM,
    const float* row_max,
    const float* row_sum,
    float* topk_vals_to_probs,
    uint* topk_ids,
    const uint* vocab_map,
    const DistillKlTileParams p
) {
    const uint r = thread_position_in_grid().x;
    if (r >= p.rows) return;
    const float lse = row_max[r] + logf(fmaxf(row_sum[r], 1e-30f));
    const ulong base = static_cast<ulong>(r) * p.top_k;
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
        const float prob = expf(topk_vals_to_probs[base + m] - lse);
        topk_vals_to_probs[base + m] = prob;
        p_sum += prob;
    }
    if (p.renormalize_topk != 0u && p_sum > 0.0f) {
        const float inv_sum = 1.0f / p_sum;
        for (uint m = 0u; m < p.top_k; ++m) {
            topk_vals_to_probs[base + m] *= inv_sum;
        }
    }
}

// ============================================================================
// AudioTower BF16 Conv-Reorder Forward & Exact Linear Adjoint Backward (PR-4.2)
// ============================================================================

struct AudioConvReorderBwdParams {
    uint b;
    uint f;
    uint t;
    uint c;
};

TENSA_KERNEL audio_conv_reorder_fwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* inp,
    bf16_t* out,
    const AudioConvReorderBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint cf = gid.x;
    const uint bt = gid.y;
    const uint total_cf = p.c * p.f;
    const uint total_bt = p.b * p.t;
    if (cf >= total_cf || bt >= total_bt) return;
    const uint bi = bt / p.t;
    const uint ti = bt - bi * p.t;
    const uint ci = cf / p.f;
    const uint fi = cf - ci * p.f;
    const ulong src = (((static_cast<ulong>(bi) * p.f + fi) * p.t + ti) * p.c) + ci;
    out[static_cast<ulong>(bt) * total_cf + cf] = __ldg(inp + src);
}

TENSA_KERNEL audio_conv_reorder_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* d_out,
    bf16_t* d_inp,
    const AudioConvReorderBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint cf = gid.x;
    const uint bt = gid.y;
    const uint total_cf = p.c * p.f;
    const uint total_bt = p.b * p.t;
    if (cf >= total_cf || bt >= total_bt) return;
    const uint bi = bt / p.t;
    const uint ti = bt - bi * p.t;
    const uint ci = cf / p.f;
    const uint fi = cf - ci * p.f;
    const ulong dst = (((static_cast<ulong>(bi) * p.f + fi) * p.t + ti) * p.c) + ci;
    d_inp[dst] = __ldg(d_out + static_cast<ulong>(bt) * total_cf + cf);
}

// Reduces `n_splits` parallel Pass-1 streams' `(split_max, split_sum, split_kl, split_mass)` into
// unified per-row `(row_max, row_sum, kl_acc, mass_acc)` in one launch.
TENSA_KERNEL_BOUNDS(256, 4) distill_kl_reduce_splits_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ split_max,
    const float* __restrict__ split_sum,
    const float* __restrict__ split_kl,
    const float* __restrict__ split_mass,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    float* __restrict__ kl_acc,
    float* __restrict__ mass_acc,
    uint rows,
    uint n_splits
) {
    const uint r = thread_position_in_grid().x;
    if (r >= rows) return;
    float mmax = -INFINITY;
    float tot_kl = 0.0f;
    float tot_mass = 0.0f;
    for (uint s = 0u; s < n_splits; ++s) {
        const ulong idx = static_cast<ulong>(s) * rows + r;
        mmax = fmaxf(mmax, __ldg(split_max + idx));
        tot_kl += __ldg(split_kl + idx);
        tot_mass += __ldg(split_mass + idx);
    }
    float total = 0.0f;
    if (mmax > -INFINITY) {
        for (uint s = 0u; s < n_splits; ++s) {
            const ulong idx = static_cast<ulong>(s) * rows + r;
            const float sm = __ldg(split_max + idx);
            const float ss = __ldg(split_sum + idx);
            if (ss > 0.0f && sm > -INFINITY) {
                total += ss * expf(sm - mmax);
            }
        }
    } else {
        mmax = 0.0f;
        total = 1.0f;
    }
    row_max[r] = mmax;
    row_sum[r] = total;
    kl_acc[r] = tot_kl;
    mass_acc[r] = tot_mass;
}

// 2D `uint4` (8 BF16/thread) zero-barrier dense probability gradient sweep for `softcap <= 0`:
// `z_tile[r, j] = rw * grad_t_mult * mass * exp(z_tile[r, j] * inv_t - lse[r])`.
// Paired with `distill_kl_dlogits_sparse_sub_bf16` to eliminate `O(K^2)` `tid == 0` serialization!
TENSA_KERNEL_BOUNDS(256, 4) distill_kl_dlogits_base_vec8_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ z_tile,
    const float* __restrict__ lse,
    const float* __restrict__ mass_acc,
    const float* __restrict__ row_weights,
    const DistillKlTileParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint j8 = gid.x;
    const uint r = gid.y;
    const uint j0 = j8 << 3;
    if (r >= p.rows || j0 >= p.chunk_v) return;

    const ulong base = static_cast<ulong>(r) * p.chunk_v;
    uint4* z8 = reinterpret_cast<uint4*>(z_tile + base);
    const float rw = __ldg(row_weights + r);
    const float mass = __ldg(mass_acc + r);
    if (rw == 0.0f || mass <= 0.0f) {
        z8[j8] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const float inv_t = 1.0f / p.temperature;
    const float grad_t_mult = (p.scale_by_t2 != 0u) ? p.temperature : inv_t;
    const float scale_mass = rw * grad_t_mult * mass;
    const float lse_r = __ldg(lse + r);
    const uint4 pk = z8[j8];
    auto proc2 = [&](uint u) -> uint {
        const float d0 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(u & 0xFFFFu)) * inv_t - lse_r);
        const float d1 = scale_mass * __expf(bf16_to_f32(static_cast<ushort>(u >> 16)) * inv_t - lse_r);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return tensa_f32x2_to_bf16x2(d0, d1);
#else
        return tensa_pack_bf16x2(f32_to_bf16(d0), f32_to_bf16(d1));
#endif
    };
    uint4 out;
    out.x = proc2(pk.x);
    out.y = proc2(pk.y);
    out.z = proc2(pk.z);
    out.w = proc2(pk.w);
    z8[j8] = out;
}

// Fully-parallel sparse teacher subtraction pass (`softcap <= 0`): subtracts `rw * grad_t_mult * sw * pt`
// at only the `K <= 128` teacher hits falling inside `[v_offset, v_offset + chunk_v)`, with
// parallel deduplication for duplicate mapped token IDs and zero `tid == 0` serial bottleneck.
TENSA_KERNEL_BOUNDS(128, 4) distill_kl_dlogits_sparse_sub_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ z_tile,
    const float* __restrict__ mass_acc,
    const uint* __restrict__ teacher_ids,
    const float* __restrict__ teacher_probs,
    const float* __restrict__ subspace_weights,
    const float* __restrict__ row_weights,
    const DistillKlTileParams p
) {
    const uint r = threadgroup_position_in_grid().y;
    if (r >= p.rows) return;
    const float rw = __ldg(row_weights + r);
    const float mass = __ldg(mass_acc + r);
    if (rw == 0.0f || mass <= 0.0f) return;

    const uint tid = thread_index_in_threadgroup();
    const uint k_lim = (p.top_k < DISTILL_MAX_TOP_K_CU) ? p.top_k : DISTILL_MAX_TOP_K_CU;
    const ulong t_base = static_cast<ulong>(r) * p.top_k;

    bool is_hit = false;
    uint my_col = 0xFFFFFFFFu;
    float my_wpt = 0.0f;
    if (tid < k_lim) {
        const uint id = __ldg(teacher_ids + t_base + tid);
        if (id != 0xFFFFFFFFu && id >= p.v_offset && id < p.v_offset + p.chunk_v) {
            const float pt = __ldg(teacher_probs + t_base + tid);
            if (pt > 0.0f) {
                const float sw = (p.has_subspace_weights != 0u) ? __ldg(subspace_weights + id) : 1.0f;
                is_hit = true;
                my_col = id - p.v_offset;
                my_wpt = sw * pt;
            }
        }
    }

    __shared__ uint sh_col[DISTILL_MAX_TOP_K_CU];
    __shared__ float sh_wpt[DISTILL_MAX_TOP_K_CU];
    __shared__ uint sh_any;
    if (tid == 0u) sh_any = 0u;
    const uint warp_mask = __ballot_sync(TENSA_FULL_MASK, is_hit);
    if (tid < DISTILL_MAX_TOP_K_CU) {
        sh_col[tid] = my_col;
        sh_wpt[tid] = my_wpt;
    }
    if ((tid & 31u) == 0u && warp_mask != 0u) {
        atomicOr(&sh_any, warp_mask);
    }
    __syncthreads();
    if (sh_any == 0u || !is_hit) return;

    // Parallel deduplication: only the smallest `tid` owning `my_col` performs the write.
    float total_wpt = my_wpt;
    for (uint j = 0u; j < k_lim; ++j) {
        if (j != tid && sh_col[j] == my_col) {
            if (j < tid) return;
            total_wpt += sh_wpt[j];
        }
    }
    const float inv_t = 1.0f / p.temperature;
    const float grad_t_mult = (p.scale_by_t2 != 0u) ? p.temperature : inv_t;
    const ulong idx = static_cast<ulong>(r) * p.chunk_v + my_col;
    const float cur = bf16_to_f32(z_tile[idx]);
    z_tile[idx] = f32_to_bf16(cur - rw * grad_t_mult * total_wpt);
}
