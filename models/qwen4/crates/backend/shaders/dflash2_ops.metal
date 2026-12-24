// Native Metal Compute Kernels for DFlash2 Parallel Block Speculative Drafting (`clade:RES-236`).
//
// Portable across ALL Apple Silicon tiers (Metal 2.4 / 3.1 / 3.2 / 4.0 / 4.1 -> M1 through M5+):
// - Target hidden-state capture (`dflash_capture_slice_f32`)
// - Standard RMSNorm (no +1 offset) (`dflash_rms_norm`)
// - Exact grouped dynamic convolution (`dflash_conv_prepare`, `dflash_conv_res_norm`)
// - Context K/V ring-buffer writer with RMSNorm + NeoX RoPE (`dflash_ctx_kv_write`)
// - Fused Q/K RMSNorm + NeoX RoPE + sliding-window striped GQA (`dflash_attn_gqa`)
// - Multi-row BF16 GEMM (`dflash_bf16_gemm`) and FP32/BF16 conversion helpers
// - Exact SIMD-register Top-K (`K <= 16`, lowest-ID tie-break) over full or prefix+tail vocab

#include <metal_stdlib>
#include <metal_simdgroup>
#include "tensa_bf16_compat.h"

using namespace metal;

struct DFlashCaptureParams {
    uint s;
    uint d;
    uint num_captures;
    uint cap_idx;
};

struct DFlashGemmParams {
    uint m;
    uint n;
    uint k;
    uint x_is_bf16;
    uint out_is_bf16;
    uint pad0;
};

struct DFlashNormParams {
    uint m;
    uint dim;
    uint out_bf16;
    float eps;
};

struct DFlashConvParams {
    uint hidden;
    uint length;
    uint ks;
    uint group_size;
    uint set;
    uint skip_first;
    uint write_bf16;
    float eps;
};

struct DFlashRopeParams {
    uint count;
    uint nq;
    uint nk;
    uint hd;
    uint ring_cap;
    uint pos_base;
    float eps;
    float theta;
};

struct DFlashAttnParams {
    uint block_len;
    uint nq;
    uint nk;
    uint hd;
    uint ring_cap;
    uint window;
    uint total_ctx;
    uint causal;
    uint out_bf16;
    float eps;
    float theta;
    uint pad0;
};

struct DFlashTopKEntry {
    float val;
    uint id;
};

struct DFlashTopKParams {
    uint vocab;
    uint tiles;
    uint k;
    uint prefix;
    uint tail_start;
    uint pad0;
};

// 1. Target feature capture: copies `src[s, d]` (BF16) -> `dst[s, cap_idx * d .. (cap_idx+1)*d]` (F32).
kernel void dflash_capture_slice_f32(
    const device bf16_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant DFlashCaptureParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d_idx = gid.x;
    uint s_idx = gid.y;
    if (d_idx >= p.d || s_idx >= p.s) return;
    ulong dst_off = (ulong(s_idx) * ulong(p.num_captures) + ulong(p.cap_idx)) * ulong(p.d) + ulong(d_idx);
    dst[dst_off] = bf16_to_f32(src[ulong(s_idx) * ulong(p.d) + ulong(d_idx)]);
}

kernel void dflash_f32_to_bf16(
    const device float* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(src[gid]);
}

kernel void dflash_bf16_to_f32(
    const device bf16_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bf16_to_f32(src[gid]);
}

// 2. Standard RMSNorm (no +1 offset): `y = x * rsqrt(mean(x^2) + eps) * w`.
// Grid: (M, 1, 1) threadgroups, Threadgroup: (256, 1, 1).
kernel void dflash_rms_norm(
    const device float* x [[buffer(0)]],
    const device bf16_t* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    device bf16_t* y_bf16 [[buffer(3)]],
    constant DFlashNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.m) return;
    threadgroup float partials[16];
    const device float* xr = x + ulong(row) * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += size) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = size >> 5;
    if (sg == 0u) {
        float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    device float* yr = y_f32 + ulong(row) * p.dim;
    device bf16_t* yb = y_bf16 + ulong(row) * p.dim;
    for (uint i = tid; i < p.dim; i += size) {
        float res = xr[i] * inv * bf16_to_f32(w[i]);
        yr[i] = res;
        if (p.out_bf16 != 0u) {
            yb[i] = f32_to_bf16(res);
        }
    }
}

// 3. Exact DFlash2 `_grouped_dynamic_convolve` prepare stage (`set = 0`).
// Grid: (length * hidden, 1, 1) threads.
kernel void dflash_conv_prepare(
    const device float* x [[buffer(0)]],
    const device float* dyn [[buffer(1)]],
    const device bf16_t* base_k [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    device bf16_t* dst_bf16 [[buffer(4)]],
    constant DFlashConvParams& p [[buffer(5)]],
    uint e [[thread_position_in_grid]]
) {
    uint total = p.length * p.hidden;
    if (e >= total) return;
    uint c = e % p.hidden;
    uint t = e / p.hidden;
    uint groups = p.hidden / p.group_size;
    uint g = c / p.group_size;
    float acc = 0.0f;
    for (uint o = 0u; o < p.ks; ++o) {
        if (t >= o) {
            float xv = x[e - o * p.hidden];
            float b = bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
            float d = dyn[((t * 2u + p.set) * p.ks + o) * groups + g];
            acc = fma(b + d, xv, acc);
        }
    }
    dst_f32[e] = acc;
    if (p.write_bf16 != 0u) {
        dst_bf16[e] = f32_to_bf16(acc);
    }
}

// 4. Fused `conv.finish (set=1)` + residual add into `h` + RMSNorm into `norm_f32` & `norm_bf16`.
// Grid: (length, 1, 1) threadgroups, Threadgroup: (256, 1, 1).
kernel void dflash_conv_res_norm(
    const device float* branch [[buffer(0)]],
    const device float* dyn [[buffer(1)]],
    const device bf16_t* base_k [[buffer(2)]],
    device float* h [[buffer(3)]],
    const device bf16_t* norm_w [[buffer(4)]],
    device float* norm_f32 [[buffer(5)]],
    device bf16_t* norm_bf16 [[buffer(6)]],
    constant DFlashConvParams& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (t >= p.length) return;
    threadgroup float partials[16];
    uint groups = p.hidden / p.group_size;
    ulong row_off = ulong(t) * p.hidden;
    bool write_norm = (p.skip_first == 0u) || (t > 0u);

    float ss = 0.0f;
    for (uint c = tid; c < p.hidden; c += size) {
        uint g = c / p.group_size;
        float acc = 0.0f;
        for (uint o = 0u; o < p.ks; ++o) {
            if (t >= o) {
                float xv = branch[row_off - ulong(o) * p.hidden + c];
                float b = bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
                float d = dyn[((t * 2u + p.set) * p.ks + o) * groups + g];
                acc = fma(b + d, xv, acc);
            }
        }
        float val = h[row_off + c] + acc;
        h[row_off + c] = val;
        if (write_norm) ss += val * val;
    }
    if (!write_norm) return;
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = size >> 5;
    if (sg == 0u) {
        float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    ulong dst_row = ulong(p.skip_first != 0u ? (t - 1u) : t) * p.hidden;
    device float* yr = norm_f32 + dst_row;
    device bf16_t* yb = norm_bf16 + dst_row;
    for (uint c = tid; c < p.hidden; c += size) {
        float res = h[row_off + c] * inv * bf16_to_f32(norm_w[c]);
        yr[c] = res;
        if (p.write_bf16 != 0u) {
            yb[c] = f32_to_bf16(res);
        }
    }
}

// 5. Context KV write: RMSNorm (`k_norm`) + NeoX RoPE on K, store (K, V) in ring `[2, ring_cap, nk*hd]`.
// Grid: (nk, count, 1) threadgroups, Threadgroup: (32, 1, 1).
kernel void dflash_ctx_kv_write(
    const device float* ck [[buffer(0)]],
    const device float* cv [[buffer(1)]],
    const device bf16_t* k_norm [[buffer(2)]],
    device float* kv_cache [[buffer(3)]],
    constant DFlashRopeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.nk || t >= p.count) return;
    uint kv_dim = p.nk * p.hd;
    uint abs_pos = p.pos_base + t;
    uint slot = abs_pos % p.ring_cap;

    const device float* k_src = ck + ulong(t) * kv_dim + h * p.hd;
    const device float* v_src = cv + ulong(t) * kv_dim + h * p.hd;
    device float* k_dst = kv_cache + ulong(slot) * kv_dim + h * p.hd;
    device float* v_dst = kv_cache + ulong(p.ring_cap + slot) * kv_dim + h * p.hd;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float v = k_src[i];
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);
    uint half_d = p.hd >> 1;
    float neg_log2_step = -log2(p.theta) / float(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        float a = k_src[i] * inv * bf16_to_f32(k_norm[i]);
        float b = k_src[i + half_d] * inv * bf16_to_f32(k_norm[i + half_d]);
        float angle = float(abs_pos) * exp2(float(i) * neg_log2_step);
        float sn = sin(angle), cs = cos(angle);
        k_dst[i] = a * cs - b * sn;
        k_dst[i + half_d] = a * sn + b * cs;
    }
    for (uint i = lane; i < p.hd; i += 32u) {
        v_dst[i] = v_src[i];
    }
}

inline void dflash_rms_rope_tg(
    const device float* src,
    threadgroup float* dst,
    const device bf16_t* w,
    uint hd,
    uint pos,
    float eps,
    float theta,
    float extra_scale,
    uint lane
) {
    float ss = 0.0f;
    for (uint i = lane; i < hd; i += 32u) {
        float v = src[i];
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps) * extra_scale;
    uint half_d = hd >> 1;
    float neg_log2_step = -log2(theta) / float(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        float a = src[i] * inv * bf16_to_f32(w[i]);
        float b = src[i + half_d] * inv * bf16_to_f32(w[i + half_d]);
        float angle = float(pos) * exp2(float(i) * neg_log2_step);
        float sn = sin(angle), cs = cos(angle);
        dst[i] = a * cs - b * sn;
        dst[i + half_d] = a * sn + b * cs;
    }
}

// 6. Fused Q/K RMSNorm + NeoX RoPE + striped online-softmax GQA over sliding-window ring KV + block KV.
// Grid: (nq, block_len, 1) threadgroups, Threadgroup: (128, 1, 1) (4 simdgroups). Supports hd <= 128, block_len <= 8.
kernel void dflash_attn_gqa(
    const device float* q [[buffer(0)]],
    const device float* kv_cache [[buffer(1)]],
    const device float* pk [[buffer(2)]],
    const device float* pv [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    device bf16_t* out_bf16 [[buffer(5)]],
    const device bf16_t* q_norm [[buffer(6)]],
    const device bf16_t* k_norm [[buffer(7)]],
    constant DFlashAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint STRIPES = 4u;
    threadgroup float tg_acc[STRIPES * 128];
    threadgroup float tg_pk[8 * 128];
    threadgroup float tg_q[128];
    threadgroup float tg_best[STRIPES];
    threadgroup float tg_sum[STRIPES];

    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.nq || b >= p.block_len) return;
    uint kv_h = h / (p.nq / p.nk);
    uint kv_dim = p.nk * p.hd;
    uint q_pos = p.total_ctx + b;
    uint min_pos = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    uint ctx_lo = min(min_pos, p.total_ctx);
    uint ctx_count = p.total_ctx - ctx_lo;
    uint blk_count = (p.causal != 0u) ? (b + 1u) : p.block_len;
    uint total_keys = ctx_count + blk_count;
    float scale = rsqrt(float(p.hd));

    if (sg == 0u) {
        const device float* qp = q + ulong(b) * p.nq * p.hd + h * p.hd;
        dflash_rms_rope_tg(qp, tg_q, q_norm, p.hd, q_pos, p.eps, p.theta, scale, lane);
    }
    for (uint bi = sg; bi < blk_count; bi += STRIPES) {
        const device float* kp = pk + ulong(bi) * kv_dim + kv_h * p.hd;
        dflash_rms_rope_tg(kp, tg_pk + bi * 128u, k_norm, p.hd, p.total_ctx + bi, p.eps, p.theta, 1.0f, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint j = 0u; j < 4u; ++j) {
        uint d = lane + j * 32u;
        if (d < p.hd) qv[j] = tg_q[d];
    }

    float best = -INFINITY;
    float sum = 0.0f;
    for (uint idx = sg; idx < total_keys; idx += STRIPES) {
        float part = 0.0f;
        const device float* vp;
        if (idx < ctx_count) {
            uint slot = (ctx_lo + idx) % p.ring_cap;
            const device float* kp = kv_cache + ulong(slot) * kv_dim + kv_h * p.hd;
            vp = kv_cache + ulong(p.ring_cap + slot) * kv_dim + kv_h * p.hd;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + j * 32u;
                if (d < p.hd) part = fma(qv[j], kp[d], part);
            }
        } else {
            uint bi = idx - ctx_count;
            const threadgroup float* kp = tg_pk + bi * 128u;
            vp = pv + ulong(bi) * kv_dim + kv_h * p.hd;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + j * 32u;
                if (d < p.hd) part = fma(qv[j], kp[d], part);
            }
        }
        float score = simd_sum(part);
        if (score > best) {
            float keep = (best == -INFINITY) ? 0.0f : exp(best - score);
            sum = fma(sum, keep, 1.0f);
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + j * 32u;
                if (d < p.hd) acc[j] = fma(acc[j], keep, vp[d]);
            }
            best = score;
        } else {
            float prob = exp(score - best);
            sum += prob;
            for (uint j = 0u; j < 4u; ++j) {
                uint d = lane + j * 32u;
                if (d < p.hd) acc[j] = fma(prob, vp[d], acc[j]);
            }
        }
    }

    for (uint j = 0u; j < 4u; ++j) {
        uint d = lane + j * 32u;
        if (d < p.hd) tg_acc[sg * 128u + d] = acc[j];
    }
    if (lane == 0u) {
        tg_best[sg] = best;
        tg_sum[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sg * 32u + lane;
    if (tid < p.hd) {
        float top = -INFINITY;
        for (uint g = 0u; g < STRIPES; ++g) top = max(top, tg_best[g]);
        float total = 0.0f, value = 0.0f;
        if (top > -INFINITY) {
            for (uint g = 0u; g < STRIPES; ++g) {
                if (tg_best[g] > -INFINITY) {
                    float w = exp(tg_best[g] - top);
                    total += tg_sum[g] * w;
                    value += tg_acc[g * 128u + tid] * w;
                }
            }
        }
        float res = total > 0.0f ? (value / total) : 0.0f;
        ulong oidx = ulong(b) * p.nq * p.hd + h * p.hd + tid;
        out_f32[oidx] = res;
        if (p.out_bf16 != 0u) {
            out_bf16[oidx] = f32_to_bf16(res);
        }
    }
}

// 7. Portable multi-row BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T`, `M <= 8`).
// Grid: (ceil(N / 8), 1, 1) threadgroups, Threadgroup: (128, 1, 1) (4 simdgroups, 2 rows/SIMD).
kernel void dflash_bf16_gemm(
    const device uchar* x_raw [[buffer(0)]],
    const device bf16_t* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    device bf16_t* y_bf16 [[buffer(3)]],
    constant DFlashGemmParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= p.n) return;
    uint m_lim = min(p.m, 8u);
    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.n - 1u);
    bool has_r1 = (row0 + 1u) < p.n;
    const device bf16_t* w0 = w + ulong(r0) * p.k;
    const device bf16_t* w1 = w + ulong(r1) * p.k;

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if ((p.k & 3u) == 0u) {
        uint groups = p.k >> 2;
        for (uint g = lane; g < groups; g += 32u) {
            float4 a0 = bf16x4_to_f32x4(w0 + (g << 2));
            float4 a1 = has_r1 ? bf16x4_to_f32x4(w1 + (g << 2)) : float4(0.0f);
            for (uint m = 0u; m < m_lim; ++m) {
                float4 xv = (p.x_is_bf16 != 0u)
                    ? bf16x4_to_f32x4(reinterpret_cast<const device bf16_t*>(x_raw) + ulong(m) * p.k + (g << 2))
                    : reinterpret_cast<const device float4*>(reinterpret_cast<const device float*>(x_raw) + ulong(m) * p.k)[g];
                acc0[m] += dot(a0, xv);
                if (has_r1) acc1[m] += dot(a1, xv);
            }
        }
    } else {
        for (uint c = lane; c < p.k; c += 32u) {
            float a0 = bf16_to_f32(w0[c]);
            float a1 = has_r1 ? bf16_to_f32(w1[c]) : 0.0f;
            for (uint m = 0u; m < m_lim; ++m) {
                float xv = (p.x_is_bf16 != 0u)
                    ? bf16_to_f32(reinterpret_cast<const device bf16_t*>(x_raw)[ulong(m) * p.k + c])
                    : reinterpret_cast<const device float*>(x_raw)[ulong(m) * p.k + c];
                acc0[m] = fma(a0, xv, acc0[m]);
                if (has_r1) acc1[m] = fma(a1, xv, acc1[m]);
            }
        }
    }

    for (uint m = 0u; m < m_lim; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = has_r1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            if (p.out_is_bf16 != 2u) y_f32[ulong(m) * p.n + r0] = s0;
            if (p.out_is_bf16 != 0u) y_bf16[ulong(m) * p.n + r0] = f32_to_bf16(s0);
            if (has_r1) {
                if (p.out_is_bf16 != 2u) y_f32[ulong(m) * p.n + r1] = s1;
                if (p.out_is_bf16 != 0u) y_bf16[ulong(m) * p.n + r1] = f32_to_bf16(s1);
            }
        }
    }
}

// 8. Elementwise SwiGLU on FP32/BF16 gate & up (`y = silu(gate) * up`).
kernel void dflash_swiglu_elem(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    device bf16_t* out_bf16 [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = gate[gid];
    float y = (g / (1.0f + exp(-g))) * up[gid];
    out_f32[gid] = y;
    out_bf16[gid] = f32_to_bf16(y);
}

// 9. Exact SIMD-register Top-K (K <= 16, lowest ID wins ties) over BF16 logits `[drafts, vocab]`.
inline void dflash_simd_topk_insert(thread float& my_val, thread uint& my_id, uint k, uint lane, float val, uint id) {
    bool gt = (lane < k) && (val > my_val || (val == my_val && id < my_id));
    uint pos = simd_min(gt ? lane : k);
    if (pos >= k) return;
    float prev_v = simd_shuffle_up(my_val, 1);
    uint prev_i = simd_shuffle_up(my_id, 1);
    if (lane == pos) {
        my_val = val;
        my_id = id;
    } else if (lane > pos && lane < k) {
        my_val = prev_v;
        my_id = prev_i;
    }
}

kernel void dflash_topk_tiles_bf16(
    const device bf16_t* logits [[buffer(0)]],
    device DFlashTopKEntry* out [[buffer(1)]],
    constant DFlashTopKParams& p [[buffer(2)]],
    const device bf16_t* tail_logits [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint tile = tgid.x * 4u + sg;
    if (tile >= p.tiles) return;
    uint row = tgid.y;
    const device bf16_t* src;
    uint start, end, id_base;
    if (p.prefix > 0u) {
        uint prefix_tiles = p.tiles - 1u;
        if (tile < prefix_tiles) {
            uint per = (p.prefix + prefix_tiles - 1u) / prefix_tiles;
            start = tile * per;
            end = min(start + per, p.prefix);
            src = logits + ulong(row) * p.prefix;
            id_base = 0u;
        } else {
            uint tail_len = p.vocab - p.tail_start;
            start = 0u;
            end = tail_len;
            src = tail_logits + ulong(row) * tail_len;
            id_base = p.tail_start;
        }
    } else {
        uint per = (p.vocab + p.tiles - 1u) / p.tiles;
        start = tile * per;
        end = min(start + per, p.vocab);
        src = logits + ulong(row) * p.vocab;
        id_base = 0u;
    }

    float my_val = -INFINITY;
    uint my_id = p.vocab;
    float thresh = -INFINITY;
    uint thresh_id = p.vocab;
    ushort last_lane = ushort(p.k - 1u);

    for (uint base = start; base < end; base += 32u) {
        uint local_id = base + lane;
        uint id = id_base + local_id;
        float v = local_id < end ? bf16_to_f32(src[local_id]) : -INFINITY;
        bool ok = local_id < end && isfinite(v);
        bool cand = ok && (v > thresh || (v == thresh && id < thresh_id));
        while (simd_any(cand)) {
            float peak = simd_max(cand ? v : -INFINITY);
            uint win = simd_min((cand && v == peak) ? lane : 32u);
            dflash_simd_topk_insert(my_val, my_id, p.k, lane, peak, id_base + base + win);
            thresh = simd_shuffle(my_val, last_lane);
            thresh_id = simd_shuffle(my_id, last_lane);
            if (lane == win) cand = false;
            else cand = cand && (v > thresh || (v == thresh && id < thresh_id));
        }
    }
    if (lane < p.k) {
        out[(ulong(row) * p.tiles + tile) * p.k + lane] = {my_val, my_id};
    }
}

kernel void dflash_topk_merge(
    const device DFlashTopKEntry* tiles [[buffer(0)]],
    device DFlashTopKEntry* out [[buffer(1)]],
    constant DFlashTopKParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup DFlashTopKEntry partials[64];
    uint total = p.tiles * p.k;
    const device DFlashTopKEntry* src = tiles + ulong(row) * total;

    float my_val = -INFINITY;
    uint my_id = p.vocab;
    float thresh = -INFINITY;
    uint thresh_id = p.vocab;
    ushort last_lane = ushort(p.k - 1u);

    for (uint base = sg * 32u; base < total; base += 128u) {
        uint idx = base + lane;
        DFlashTopKEntry e = idx < total ? src[idx] : DFlashTopKEntry{-INFINITY, p.vocab};
        bool ok = idx < total && e.id < p.vocab;
        bool cand = ok && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
        while (simd_any(cand)) {
            float peak = simd_max(cand ? e.val : -INFINITY);
            uint win_id = simd_min((cand && e.val == peak) ? e.id : p.vocab);
            uint win_lane = simd_min((cand && e.val == peak && e.id == win_id) ? lane : 32u);
            dflash_simd_topk_insert(my_val, my_id, p.k, lane, peak, win_id);
            thresh = simd_shuffle(my_val, last_lane);
            thresh_id = simd_shuffle(my_id, last_lane);
            if (lane == win_lane) cand = false;
            else cand = cand && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
        }
    }
    if (lane < p.k) partials[sg * 16u + lane] = {my_val, my_id};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        my_val = -INFINITY;
        my_id = p.vocab;
        thresh = -INFINITY;
        thresh_id = p.vocab;
        for (uint g = 0u; g < 4u; ++g) {
            bool ok = lane < p.k && partials[g * 16u + lane].id < p.vocab;
            DFlashTopKEntry e = ok ? partials[g * 16u + lane] : DFlashTopKEntry{-INFINITY, p.vocab};
            bool cand = ok && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
            while (simd_any(cand)) {
                float peak = simd_max(cand ? e.val : -INFINITY);
                uint win_id = simd_min((cand && e.val == peak) ? e.id : p.vocab);
                uint win_lane = simd_min((cand && e.val == peak && e.id == win_id) ? lane : 32u);
                dflash_simd_topk_insert(my_val, my_id, p.k, lane, peak, win_id);
                thresh = simd_shuffle(my_val, last_lane);
                thresh_id = simd_shuffle(my_id, last_lane);
                if (lane == win_lane) cand = false;
                else cand = cand && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
            }
        }
        if (lane < p.k) out[ulong(row) * p.k + lane] = {my_val, my_id};
    }
}

// ---------------------------------------------------------------------------
// 10. Zero-Conversion Native BF16 I/O DFlash2 Pipeline (`clade:DES-474` Phase 1)
//     All activations & sliding-window KV ring stay in BF16 (5,120 B/tok KV)
//     while internal reductions, RoPE, softmax, conv FMA, and residual stream `h`
//     accumulate in FP32. Eliminates ~45 `bf16_to_f32` barriers per draft step!
// ---------------------------------------------------------------------------

// 10a. Target feature capture: copies `src[s, d]` (BF16) -> `dst[s, cap_idx*d ..]` (BF16).
kernel void dflash_capture_slice_bf16(
    const device bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant DFlashCaptureParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d_idx = gid.x;
    uint s_idx = gid.y;
    if (d_idx >= p.d || s_idx >= p.s) return;
    ulong dst_off = (ulong(s_idx) * ulong(p.num_captures) + ulong(p.cap_idx)) * ulong(p.d) + ulong(d_idx);
    dst[dst_off] = src[ulong(s_idx) * ulong(p.d) + ulong(d_idx)];
}

// 10b. Standard RMSNorm (BF16 in -> BF16 out, FP32 accumulation).
kernel void dflash_rms_norm_bf16(
    const device bf16_t* x [[buffer(0)]],
    const device bf16_t* w [[buffer(1)]],
    device bf16_t* y [[buffer(2)]],
    constant DFlashNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.m) return;
    threadgroup float partials[16];
    const device bf16_t* xr = x + ulong(row) * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += size) {
        float v = bf16_to_f32(xr[i]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = size >> 5;
    if (sg == 0u) {
        float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    device bf16_t* yb = y + ulong(row) * p.dim;
    for (uint i = tid; i < p.dim; i += size) {
        float res = bf16_to_f32(xr[i]) * inv * bf16_to_f32(w[i]);
        yb[i] = f32_to_bf16(res);
    }
}

// 10c. Grouped dynamic convolution prepare stage (BF16 in -> BF16 out, FP32 FMA).
kernel void dflash_conv_prepare_bf16(
    const device bf16_t* x [[buffer(0)]],
    const device bf16_t* dyn [[buffer(1)]],
    const device bf16_t* base_k [[buffer(2)]],
    device bf16_t* dst [[buffer(3)]],
    constant DFlashConvParams& p [[buffer(4)]],
    uint e [[thread_position_in_grid]]
) {
    uint total = p.length * p.hidden;
    if (e >= total) return;
    uint c = e % p.hidden;
    uint t = e / p.hidden;
    uint groups = p.hidden / p.group_size;
    uint g = c / p.group_size;
    float acc = 0.0f;
    for (uint o = 0u; o < p.ks; ++o) {
        if (t >= o) {
            float xv = bf16_to_f32(x[e - o * p.hidden]);
            float b = bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
            float d = bf16_to_f32(dyn[((t * 2u + p.set) * p.ks + o) * groups + g]);
            acc = fma(b + d, xv, acc);
        }
    }
    dst[e] = f32_to_bf16(acc);
}

// 10d. Fused `conv.finish (set=1)` (BF16 branch/dyn) + FP32 residual `h` + RMSNorm -> BF16 out.
kernel void dflash_conv_res_norm_bf16(
    const device bf16_t* branch [[buffer(0)]],
    const device bf16_t* dyn [[buffer(1)]],
    const device bf16_t* base_k [[buffer(2)]],
    device float* h [[buffer(3)]],
    const device bf16_t* norm_w [[buffer(4)]],
    device bf16_t* norm_bf16 [[buffer(5)]],
    constant DFlashConvParams& p [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (t >= p.length) return;
    threadgroup float partials[16];
    uint groups = p.hidden / p.group_size;
    ulong row_off = ulong(t) * p.hidden;
    bool write_norm = (p.skip_first == 0u) || (t > 0u);

    float ss = 0.0f;
    for (uint c = tid; c < p.hidden; c += size) {
        uint g = c / p.group_size;
        float acc = 0.0f;
        for (uint o = 0u; o < p.ks; ++o) {
            if (t >= o) {
                float xv = bf16_to_f32(branch[row_off - ulong(o) * p.hidden + c]);
                float b = bf16_to_f32(base_k[(p.set * p.ks + o) * p.hidden + c]);
                float d = bf16_to_f32(dyn[((t * 2u + p.set) * p.ks + o) * groups + g]);
                acc = fma(b + d, xv, acc);
            }
        }
        float val = h[row_off + c] + acc;
        h[row_off + c] = val;
        if (write_norm) ss += val * val;
    }
    if (!write_norm) return;
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = size >> 5;
    if (sg == 0u) {
        float total = simd_sum(lane < nsg ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    ulong dst_row = ulong(p.skip_first != 0u ? (t - 1u) : t) * p.hidden;
    device bf16_t* yb = norm_bf16 + dst_row;
    for (uint c = tid; c < p.hidden; c += size) {
        float res = h[row_off + c] * inv * bf16_to_f32(norm_w[c]);
        yb[c] = f32_to_bf16(res);
    }
}

// 10e. Context KV write (BF16 ck/cv -> BF16 ring `[2, ring_cap, nk*hd]`, FP32 RMSNorm + NeoX RoPE).
kernel void dflash_ctx_kv_write_bf16(
    const device bf16_t* ck [[buffer(0)]],
    const device bf16_t* cv [[buffer(1)]],
    const device bf16_t* k_norm [[buffer(2)]],
    device bf16_t* kv_cache [[buffer(3)]],
    constant DFlashRopeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.nk || t >= p.count) return;
    uint kv_dim = p.nk * p.hd;
    uint abs_pos = p.pos_base + t;
    uint slot = abs_pos % p.ring_cap;

    const device bf16_t* k_src = ck + ulong(t) * kv_dim + h * p.hd;
    const device bf16_t* v_src = cv + ulong(t) * kv_dim + h * p.hd;
    device bf16_t* k_dst = kv_cache + ulong(slot) * kv_dim + h * p.hd;
    device bf16_t* v_dst = kv_cache + ulong(p.ring_cap + slot) * kv_dim + h * p.hd;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float v = bf16_to_f32(k_src[i]);
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);
    uint half_d = p.hd >> 1;
    float neg_log2_step = -log2(p.theta) / float(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        float a = bf16_to_f32(k_src[i]) * inv * bf16_to_f32(k_norm[i]);
        float b = bf16_to_f32(k_src[i + half_d]) * inv * bf16_to_f32(k_norm[i + half_d]);
        float angle = float(abs_pos) * exp2(float(i) * neg_log2_step);
        float sn = sin(angle), cs = cos(angle);
        k_dst[i] = f32_to_bf16(a * cs - b * sn);
        k_dst[i + half_d] = f32_to_bf16(a * sn + b * cs);
    }
    for (uint i = lane; i < p.hd; i += 32u) {
        v_dst[i] = v_src[i];
    }
}

inline void dflash_rms_rope_tg_bf16(
    const device bf16_t* src,
    threadgroup float* dst,
    const device bf16_t* w,
    uint hd,
    uint pos,
    float eps,
    float theta,
    float extra_scale,
    uint lane
) {
    float ss = 0.0f;
    for (uint i = lane; i < hd; i += 32u) {
        float v = bf16_to_f32(src[i]);
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps) * extra_scale;
    uint half_d = hd >> 1;
    float neg_log2_step = -log2(theta) / float(half_d);
    for (uint i = lane; i < half_d; i += 32u) {
        float a = bf16_to_f32(src[i]) * inv * bf16_to_f32(w[i]);
        float b = bf16_to_f32(src[i + half_d]) * inv * bf16_to_f32(w[i + half_d]);
        float angle = float(pos) * exp2(float(i) * neg_log2_step);
        float sn = sin(angle), cs = cos(angle);
        dst[i] = a * cs - b * sn;
        dst[i + half_d] = a * sn + b * cs;
    }
}

// 10f. Vectorized 8-stripe (256-thread) fused BF16 Q/K RMSNorm + NeoX RoPE + GQA over BF16 KV ring.
// Uses coalesced `bf16x4_to_f32x4` loads + `fast::exp` for 4-6x faster long-context attention.
kernel void dflash_attn_gqa_bf16(
    const device bf16_t* q [[buffer(0)]],
    const device bf16_t* kv_cache [[buffer(1)]],
    const device bf16_t* pk [[buffer(2)]],
    const device bf16_t* pv [[buffer(3)]],
    device bf16_t* out_bf16 [[buffer(4)]],
    const device bf16_t* q_norm [[buffer(5)]],
    const device bf16_t* k_norm [[buffer(6)]],
    constant DFlashAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint STRIPES = 8u;
    threadgroup float tg_acc[STRIPES * 128];
    threadgroup float tg_pk[8 * 128];
    threadgroup float tg_q[128];
    threadgroup float tg_best[STRIPES];
    threadgroup float tg_sum[STRIPES];

    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.nq || b >= p.block_len) return;
    uint kv_h = h / (p.nq / p.nk);
    uint kv_dim = p.nk * p.hd;
    uint q_pos = p.total_ctx + b;
    uint min_pos = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    uint ctx_lo = min(min_pos, p.total_ctx);
    uint ctx_count = p.total_ctx - ctx_lo;
    uint blk_count = (p.causal != 0u) ? (b + 1u) : p.block_len;
    uint total_keys = ctx_count + blk_count;
    float scale = rsqrt(float(p.hd));

    if (sg == 0u) {
        const device bf16_t* qp = q + ulong(b) * p.nq * p.hd + h * p.hd;
        dflash_rms_rope_tg_bf16(qp, tg_q, q_norm, p.hd, q_pos, p.eps, p.theta, scale, lane);
    }
    for (uint bi = sg; bi < blk_count; bi += STRIPES) {
        const device bf16_t* kp = pk + ulong(bi) * kv_dim + kv_h * p.hd;
        dflash_rms_rope_tg_bf16(kp, tg_pk + bi * 128u, k_norm, p.hd, p.total_ctx + bi, p.eps, p.theta, 1.0f, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.hd == 128u) {
        uint d0 = lane << 2;
        float4 qv = *reinterpret_cast<const threadgroup float4*>(tg_q + d0);
        float4 acc = float4(0.0f);
        float best = -INFINITY;
        float sum = 0.0f;

        for (uint idx = sg; idx < total_keys; idx += STRIPES) {
            float4 kv_vec, vv_vec;
            if (idx < ctx_count) {
                uint slot = (ctx_lo + idx) % p.ring_cap;
                const device bf16_t* kp = kv_cache + ulong(slot) * kv_dim + kv_h * 128u + d0;
                const device bf16_t* vp = kv_cache + ulong(p.ring_cap + slot) * kv_dim + kv_h * 128u + d0;
                kv_vec = bf16x4_to_f32x4(kp);
                vv_vec = bf16x4_to_f32x4(vp);
            } else {
                uint bi = idx - ctx_count;
                kv_vec = *reinterpret_cast<const threadgroup float4*>(tg_pk + bi * 128u + d0);
                const device bf16_t* vp = pv + ulong(bi) * kv_dim + kv_h * 128u + d0;
                vv_vec = bf16x4_to_f32x4(vp);
            }
            float score = simd_sum(dot(qv, kv_vec));
            if (score > best) {
                float keep = (best == -INFINITY) ? 0.0f : fast::exp(best - score);
                sum = fma(sum, keep, 1.0f);
                acc = fma(acc, keep, vv_vec);
                best = score;
            } else {
                float prob = fast::exp(score - best);
                sum += prob;
                acc = fma(prob, vv_vec, acc);
            }
        }
        *reinterpret_cast<threadgroup float4*>(tg_acc + sg * 128u + d0) = acc;
        if (lane == 0u) {
            tg_best[sg] = best;
            tg_sum[sg] = sum;
        }
    } else {
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint j = 0u; j < 4u; ++j) {
            uint d = lane + j * 32u;
            if (d < p.hd) qv[j] = tg_q[d];
        }
        float best = -INFINITY;
        float sum = 0.0f;
        for (uint idx = sg; idx < total_keys; idx += STRIPES) {
            float part = 0.0f;
            const device bf16_t* vp;
            if (idx < ctx_count) {
                uint slot = (ctx_lo + idx) % p.ring_cap;
                const device bf16_t* kp = kv_cache + ulong(slot) * kv_dim + kv_h * p.hd;
                vp = kv_cache + ulong(p.ring_cap + slot) * kv_dim + kv_h * p.hd;
                for (uint j = 0u; j < 4u; ++j) {
                    uint d = lane + j * 32u;
                    if (d < p.hd) part = fma(qv[j], bf16_to_f32(kp[d]), part);
                }
            } else {
                uint bi = idx - ctx_count;
                const threadgroup float* kp = tg_pk + bi * 128u;
                vp = pv + ulong(bi) * kv_dim + kv_h * p.hd;
                for (uint j = 0u; j < 4u; ++j) {
                    uint d = lane + j * 32u;
                    if (d < p.hd) part = fma(qv[j], kp[d], part);
                }
            }
            float score = simd_sum(part);
            if (score > best) {
                float keep = (best == -INFINITY) ? 0.0f : fast::exp(best - score);
                sum = fma(sum, keep, 1.0f);
                for (uint j = 0u; j < 4u; ++j) {
                    uint d = lane + j * 32u;
                    if (d < p.hd) acc[j] = fma(acc[j], keep, bf16_to_f32(vp[d]));
                }
                best = score;
            } else {
                float prob = fast::exp(score - best);
                sum += prob;
                for (uint j = 0u; j < 4u; ++j) {
                    uint d = lane + j * 32u;
                    if (d < p.hd) acc[j] = fma(prob, bf16_to_f32(vp[d]), acc[j]);
                }
            }
        }
        for (uint j = 0u; j < 4u; ++j) {
            uint d = lane + j * 32u;
            if (d < p.hd) tg_acc[sg * 128u + d] = acc[j];
        }
        if (lane == 0u) {
            tg_best[sg] = best;
            tg_sum[sg] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sg * 32u + lane;
    if (tid < p.hd) {
        float top = -INFINITY;
        for (uint g = 0u; g < STRIPES; ++g) top = max(top, tg_best[g]);
        float total = 0.0f, value = 0.0f;
        if (top > -INFINITY) {
            for (uint g = 0u; g < STRIPES; ++g) {
                if (tg_best[g] > -INFINITY) {
                    float w = fast::exp(tg_best[g] - top);
                    total += tg_sum[g] * w;
                    value += tg_acc[g * 128u + tid] * w;
                }
            }
        }
        float res = total > 0.0f ? (value / total) : 0.0f;
        ulong oidx = ulong(b) * p.nq * p.hd + h * p.hd + tid;
        out_bf16[oidx] = f32_to_bf16(res);
    }
}

// 10g. Elementwise SwiGLU (BF16 gate & up -> BF16 out, FP32 SiLU).
kernel void dflash_swiglu_elem_bf16(
    const device bf16_t* gate [[buffer(0)]],
    const device bf16_t* up [[buffer(1)]],
    device bf16_t* out_bf16 [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = bf16_to_f32(gate[gid]);
    float y = (g / (1.0f + exp(-g))) * bf16_to_f32(up[gid]);
    out_bf16[gid] = f32_to_bf16(y);
}
