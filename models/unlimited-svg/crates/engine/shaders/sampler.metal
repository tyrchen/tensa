// Native Metal 4 GPU-side argmax & logits helper kernels (`clade:DES-401`).
// Avoids copying 129,280 logits to CPU on greedy decode steps (copies only 4 bytes!).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct ArgmaxParams {
    uint vocab_size;
    uint num_blocks;
};

// Pass 1: Grid (threadgroups): (num_blocks = 256, 1, 1), TG: (256, 1, 1).
kernel void argmax_pass1_bf16(
    const device bfloat* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_ids [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint stride = p.num_blocks * 256;
    uint start = tgid * 256 + tid;

    float best_v = -1e30f;
    uint best_i = 0;
    for (uint i = start; i < p.vocab_size; i += stride) {
        float v = float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Intra-simdgroup reduction
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float s_vals[8];
    threadgroup uint s_ids[8];
    if (lane == 0) {
        s_vals[sgitg] = best_v;
        s_ids[sgitg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? s_vals[lane] : -1e30f;
        uint id = (lane < 8) ? s_ids[lane] : 0u;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(id, offset);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            block_vals[tgid] = v;
            block_ids[tgid] = id;
        }
    }
}

// Pass 2: Grid (threadgroups): (1, 1, 1), TG: (256, 1, 1).
kernel void argmax_pass2_f32(
    const device float* block_vals [[buffer(0)]],
    const device uint* block_ids [[buffer(1)]],
    device uint* out_token [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float v = (tid < p.num_blocks) ? block_vals[tid] : -1e30f;
    uint id = (tid < p.num_blocks) ? block_ids[tid] : 0u;

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(v, offset);
        uint oi = simd_shuffle_down(id, offset);
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    }

    threadgroup float s_vals[8];
    threadgroup uint s_ids[8];
    if (lane == 0) {
        s_vals[sgitg] = v;
        s_ids[sgitg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float bv = (lane < 8) ? s_vals[lane] : -1e30f;
        uint bid = (lane < 8) ? s_ids[lane] : 0u;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(bv, offset);
            uint oi = simd_shuffle_down(bid, offset);
            if (ov > bv || (ov == bv && oi < bid)) {
                bv = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            out_token[0] = bid;
        }
    }
}

kernel void logits_bf16_to_f32(
    const device bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    dst[gid] = float(src[gid]);
}

struct TopPParams {
    uint vocab_size;
    uint num_blocks;
    float temperature;
    float top_p;
    float rand_u;
};

/// GPU-side Top-P nucleus sampler (Pass 2 after `argmax_pass1_bf16` writes `block_vals[num_blocks]`).
/// Scans BF16 logits on GPU (zero 517 KB D2H download!), extracts up to 256 candidates within
/// `max_l - 20 * temperature`, sorts, and samples 4-byte `out_token[0]`.
/// Grid: `(1, 1, 1)`, TG: `(256, 1, 1)`.
kernel void topp_sample_bf16(
    const device bfloat* logits [[buffer(0)]],
    const device float* block_vals [[buffer(1)]],
    const device uint* block_ids [[buffer(2)]],
    device uint* out_token [[buffer(3)]],
    constant TopPParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 1. Reduce global max & fallback argmax id from argmax_pass1_bf16 output
    float v = (tid < p.num_blocks) ? block_vals[tid] : -1e30f;
    uint id = (tid < p.num_blocks) ? block_ids[tid] : 0u;
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(v, offset);
        uint oi = simd_shuffle_down(id, offset);
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    }
    threadgroup float s_max_vals[8];
    threadgroup uint s_max_ids[8];
    if (lane == 0) {
        s_max_vals[sgitg] = v;
        s_max_ids[sgitg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float bv = (lane < 8) ? s_max_vals[lane] : -1e30f;
        uint bid = (lane < 8) ? s_max_ids[lane] : 0u;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(bv, offset);
            uint oi = simd_shuffle_down(bid, offset);
            if (ov > bv || (ov == bv && oi < bid)) {
                bv = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            s_max_vals[0] = bv;
            s_max_ids[0] = bid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_l = s_max_vals[0];
    uint fallback_id = s_max_ids[0];
    float inv_t = 1.0f / max(p.temperature, 1e-5f);
    float threshold = max_l - 20.0f * max(p.temperature, 1e-5f);

    // 2. Collect candidates >= threshold into TG buffer (capped at 256)
    threadgroup atomic_uint s_count;
    threadgroup float s_cand_p[256];
    threadgroup uint s_cand_id[256];
    if (tid == 0) {
        atomic_store_explicit(&s_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.vocab_size; i += 256u) {
        float lv = float(logits[i]);
        if (lv >= threshold) {
            uint slot = atomic_fetch_add_explicit(&s_count, 1u, memory_order_relaxed);
            if (slot < 256u) {
                s_cand_p[slot] = exp((lv - max_l) * inv_t);
                s_cand_id[slot] = i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Refine threshold via binary search when > 256 tokens pass the loose cutoff so top-ranked
    // tokens at IDs >= 256 are never evicted by low-probability small-ID tokens.
    uint initial_count = atomic_load_explicit(&s_count, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (initial_count > 256u) {
        float lo = threshold;
        float hi = max_l;
        for (uint iter = 0u; iter < 10u; ++iter) {
            float mid = 0.5f * (lo + hi);
            if (tid == 0u) {
                atomic_store_explicit(&s_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < p.vocab_size; i += 256u) {
                if (float(logits[i]) >= mid) {
                    atomic_fetch_add_explicit(&s_count, 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint cnt = atomic_load_explicit(&s_count, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (cnt > 256u) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(&s_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.vocab_size; i += 256u) {
            float lv = float(logits[i]);
            if (lv >= hi) {
                uint slot = atomic_fetch_add_explicit(&s_count, 1u, memory_order_relaxed);
                if (slot < 256u) {
                    s_cand_p[slot] = exp((lv - max_l) * inv_t);
                    s_cand_id[slot] = i;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Thread 0 sorts <= 256 candidates descending, computes nucleus cutoff, and samples
    if (tid == 0) {
        uint n = min(atomic_load_explicit(&s_count, memory_order_relaxed), 256u);
        if (n == 0u) {
            out_token[0] = fallback_id;
            return;
        }
        for (uint i = 1u; i < n; ++i) {
            float kp = s_cand_p[i];
            uint ki = s_cand_id[i];
            int j = int(i) - 1;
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
        float cutoff = total * p.top_p;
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
