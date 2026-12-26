#include "common.cuh"

// ============================================================================
// Unlimited-SVG GPU-side Two-Pass Argmax & Logits Conversion Kernels
// ============================================================================

struct ArgmaxParams {
    uint vocab_size;
    uint num_blocks;
};

// Pass 1: Grid (blocks): (num_blocks = 256, 1, 1), Block: (256, 1, 1).
TENSA_KERNEL argmax_pass1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* logits,
    float* block_vals,
    uint* block_ids,
    ArgmaxParams p
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint stride = p.num_blocks * 256u;
    const uint start = tgid * 256u + tid;

    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint i = start; i < p.vocab_size; i += stride) {
        const float v = bf16_to_f32(__ldg(logits + i));
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

#pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_vals[8];
    __shared__ uint s_ids[8];
    if (lane == 0u) {
        s_vals[sgitg] = best_v;
        s_ids[sgitg] = best_i;
    }
    __syncthreads();

    if (sgitg == 0u) {
        float v = (lane < 8u) ? s_vals[lane] : -1e30f;
        uint id = (lane < 8u) ? s_ids[lane] : 0u;
#pragma unroll
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(v, offset);
            const uint oi = simd_shuffle_down(id, offset);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0u) {
            block_vals[tgid] = v;
            block_ids[tgid] = id;
        }
    }
}

// Pass 2: Grid (blocks): (1, 1, 1), Block: (256, 1, 1).
TENSA_KERNEL argmax_pass2_f32(
    TENSA_GRID_PARAM,
    const float* block_vals,
    const uint* block_ids,
    uint* out_token,
    ArgmaxParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    float v = (tid < p.num_blocks) ? block_vals[tid] : -1e30f;
    uint id = (tid < p.num_blocks) ? block_ids[tid] : 0u;

#pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(v, offset);
        const uint oi = simd_shuffle_down(id, offset);
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    }

    __shared__ float s_vals[8];
    __shared__ uint s_ids[8];
    if (lane == 0u) {
        s_vals[sgitg] = v;
        s_ids[sgitg] = id;
    }
    __syncthreads();

    if (sgitg == 0u) {
        float bv = (lane < 8u) ? s_vals[lane] : -1e30f;
        uint bid = (lane < 8u) ? s_ids[lane] : 0u;
#pragma unroll
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint oi = simd_shuffle_down(bid, offset);
            if (ov > bv || (ov == bv && oi < bid)) {
                bv = ov;
                bid = oi;
            }
        }
        if (lane == 0u) {
            out_token[0] = bid;
        }
    }
}

TENSA_KERNEL logits_bf16_to_f32(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    float* dst,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    dst[gid] = bf16_to_f32(src[gid]);
}

struct TopPParams {
    uint vocab_size;
    uint num_blocks;
    float temperature;
    float top_p;
    float rand_u;
};

TENSA_KERNEL topp_sample_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* logits,
    const float* block_vals,
    const uint* block_ids,
    uint* out_token,
    TopPParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    float v = (tid < p.num_blocks) ? block_vals[tid] : -1e30f;
    uint id = (tid < p.num_blocks) ? block_ids[tid] : 0u;
#pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(v, offset);
        const uint oi = simd_shuffle_down(id, offset);
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    }
    __shared__ float s_max_vals[8];
    __shared__ uint s_max_ids[8];
    if (lane == 0u) {
        s_max_vals[sgitg] = v;
        s_max_ids[sgitg] = id;
    }
    __syncthreads();
    if (sgitg == 0u) {
        float bv = (lane < 8u) ? s_max_vals[lane] : -1e30f;
        uint bid = (lane < 8u) ? s_max_ids[lane] : 0u;
#pragma unroll
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint oi = simd_shuffle_down(bid, offset);
            if (ov > bv || (ov == bv && oi < bid)) {
                bv = ov;
                bid = oi;
            }
        }
        if (lane == 0u) {
            s_max_vals[0] = bv;
            s_max_ids[0] = bid;
        }
    }
    __syncthreads();

    const float max_l = s_max_vals[0];
    const uint fallback_id = s_max_ids[0];
    const float temp = fmaxf(p.temperature, 1e-5f);
    const float inv_t = 1.0f / temp;
    const float threshold = max_l - 20.0f * temp;

    __shared__ uint s_count;
    __shared__ float s_cand_p[256];
    __shared__ uint s_cand_id[256];
    if (tid == 0u) s_count = 0u;
    __syncthreads();

    for (uint i = tid; i < p.vocab_size; i += 256u) {
        const float lv = bf16_to_f32(__ldg(logits + i));
        if (lv >= threshold) {
            const uint slot = atomicAdd(&s_count, 1u);
            if (slot < 256u) {
                s_cand_p[slot] = expf((lv - max_l) * inv_t);
                s_cand_id[slot] = i;
            }
        }
    }
    __syncthreads();

    const uint initial_count = s_count;
    __syncthreads();
    if (initial_count > 256u) {
        float lo = threshold;
        float hi = max_l;
        for (uint iter = 0u; iter < 10u; ++iter) {
            const float mid = 0.5f * (lo + hi);
            if (tid == 0u) s_count = 0u;
            __syncthreads();
            for (uint i = tid; i < p.vocab_size; i += 256u) {
                if (bf16_to_f32(__ldg(logits + i)) >= mid) {
                    atomicAdd(&s_count, 1u);
                }
            }
            __syncthreads();
            const uint cnt = s_count;
            __syncthreads();
            if (cnt > 256u) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (tid == 0u) s_count = 0u;
        __syncthreads();
        for (uint i = tid; i < p.vocab_size; i += 256u) {
            const float lv = bf16_to_f32(__ldg(logits + i));
            if (lv >= hi) {
                const uint slot = atomicAdd(&s_count, 1u);
                if (slot < 256u) {
                    s_cand_p[slot] = expf((lv - max_l) * inv_t);
                    s_cand_id[slot] = i;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const uint n = min(s_count, 256u);
        if (n == 0u) {
            out_token[0] = fallback_id;
            return;
        }
        for (uint i = 1u; i < n; ++i) {
            const float kp = s_cand_p[i];
            const uint ki = s_cand_id[i];
            int j = static_cast<int>(i) - 1;
            while (j >= 0 && (s_cand_p[j] < kp || (s_cand_p[j] == kp && s_cand_id[j] > ki))) {
                s_cand_p[j + 1] = s_cand_p[j];
                s_cand_id[j + 1] = s_cand_id[j];
                --j;
            }
            s_cand_p[j + 1] = kp;
            s_cand_id[j + 1] = ki;
        }
        float total = 0.0f;
        for (uint i = 0u; i < n; ++i) total += s_cand_p[i];
        const float cutoff = total * p.top_p;
        float cum = 0.0f;
        uint kept = 0u;
        for (uint i = 0u; i < n; ++i) {
            cum += s_cand_p[i];
            kept = i + 1u;
            if (cum >= cutoff) break;
        }
        float norm = 0.0f;
        for (uint i = 0u; i < kept; ++i) norm += s_cand_p[i];
        float r = p.rand_u * norm;
        uint chosen = s_cand_id[0];
        for (uint i = 0u; i < kept; ++i) {
            r -= s_cand_p[i];
            if (r <= 0.0f) {
                chosen = s_cand_id[i];
                break;
            }
        }
        out_token[0] = chosen;
    }
}
