// GPU-first ASR Sequence-Transduction Losses (CTC + Unified Unpruned/Pruned RNN-T & TDT)
// for NVIDIA CUDA SM80+ (A100 / H100 / L40S / Blackwell) (`tensa-ops`).
//
// Features:
// - Vectorized 128-bit `float4` `__ldg` loads/stores in online log-softmax & gradient writeback
// - Warp-shuffle reductions (`simd_max_f32` / `simd_sum`)
// - Threadblock-parallel 2-level checkpointed CTC forward-backward DP (`<= 31.1 KiB` SMEM)
// - Anti-diagonal wavefront-parallel (`k = t + u`) RNN-T / TDT alpha & beta DP
// - Zero external scratch allocations, zero atomics, 1:1 ABI parity with `seq_loss.metal` and
//   `crates/ops/src/cpu_seq_loss.rs`.

#include "common.cuh"

static constexpr float SEQ_NEG_INF = -1e30f;
static constexpr float SEQ_NEG_INF_THRESH = -1e29f;
static constexpr uint CTC_SH_MEM_FLOATS = 7424u;

struct CtcLossParams {
    uint batch;
    uint max_t;
    uint max_u;
    uint vocab;
    uint blank;
    uint zero_infinity;
    uint _pad0;
    uint _pad1;
};

struct TdtLossParams {
    uint batch;
    uint max_t;
    uint max_u;
    uint s_range;
    uint vocab;
    uint num_durations;
    uint blank;
    uint _pad0;
    float fastemit_lambda;
    float sigma;
    uint durations[8];
};

static __device__ __forceinline__ float seq_log_add_exp(float a, float b) {
    if (a <= SEQ_NEG_INF_THRESH) return b;
    if (b <= SEQ_NEG_INF_THRESH) return a;
    const float m = fmaxf(a, b);
    return m + log1pf(expf(-fabsf(a - b)));
}

static __device__ __forceinline__ float seq_block_max_256(
    float val,
    uint sg,
    uint lane,
    float* sh_warp
) {
    const float wm = simd_max_f32(val);
    if (lane == 0u) sh_warp[sg] = wm;
    __syncthreads();
    if (sg == 0u) {
        float m = (lane < 8u) ? sh_warp[lane] : -INFINITY;
        m = fmaxf(m, __shfl_xor_sync(TENSA_FULL_MASK, m, 4));
        m = fmaxf(m, __shfl_xor_sync(TENSA_FULL_MASK, m, 2));
        m = fmaxf(m, __shfl_xor_sync(TENSA_FULL_MASK, m, 1));
        if (lane == 0u) sh_warp[0] = m;
    }
    __syncthreads();
    return sh_warp[0];
}

static __device__ __forceinline__ float seq_block_sum_256(
    float val,
    uint sg,
    uint lane,
    float* sh_warp
) {
    const float ws = simd_sum(val);
    if (lane == 0u) sh_warp[sg] = ws;
    __syncthreads();
    if (sg == 0u) {
        float s = (lane < 8u) ? sh_warp[lane] : 0.0f;
        s += __shfl_xor_sync(TENSA_FULL_MASK, s, 4);
        s += __shfl_xor_sync(TENSA_FULL_MASK, s, 2);
        s += __shfl_xor_sync(TENSA_FULL_MASK, s, 1);
        if (lane == 0u) sh_warp[0] = s;
    }
    __syncthreads();
    return sh_warp[0];
}

// ===========================================================================
// CTC Pass 1: Vectorized online log-softmax into `grad_logits`, zeroing padded frames.
// ===========================================================================
TENSA_KERNEL_BOUNDS(256, 4) ctc_log_softmax_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ logits,
    const uint* __restrict__ input_lengths,
    float* __restrict__ grad_logits,
    const CtcLossParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint b = tg_id / p.max_t;
    const uint t = tg_id - b * p.max_t;
    if (b >= p.batch) return;

    const ulong row_base = (static_cast<ulong>(b) * p.max_t + t) * p.vocab;
    const float* __restrict__ row_in = logits + row_base;
    float* __restrict__ row_out = grad_logits + row_base;
    const uint t_len = min(__ldg(input_lengths + b), p.max_t);

    const bool vec4_ok = ((p.vocab & 3u) == 0u)
        && ((reinterpret_cast<ulong>(row_in) & 15ull) == 0ull)
        && ((reinterpret_cast<ulong>(row_out) & 15ull) == 0ull);
    const uint v4 = p.vocab >> 2;

    if (t >= t_len) {
        if (vec4_ok) {
            float4* out4 = reinterpret_cast<float4*>(row_out);
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint i = tid; i < v4; i += 256u) {
                out4[i] = z;
            }
        } else {
            for (uint v = tid; v < p.vocab; v += 256u) {
                row_out[v] = 0.0f;
            }
        }
        return;
    }

    __shared__ float sh_warp[8];
    float local_max = -INFINITY;
    if (vec4_ok) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint i = tid; i < v4; i += 256u) {
            const float4 x = __ldg(in4 + i);
            local_max = fmaxf(local_max, fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)));
        }
    } else {
        for (uint v = tid; v < p.vocab; v += 256u) {
            local_max = fmaxf(local_max, __ldg(row_in + v));
        }
    }
    const float row_max = seq_block_max_256(local_max, sg, lane, sh_warp);

    float local_sum = 0.0f;
    if (vec4_ok) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint i = tid; i < v4; i += 256u) {
            const float4 x = __ldg(in4 + i);
            local_sum += expf(x.x - row_max) + expf(x.y - row_max)
                       + expf(x.z - row_max) + expf(x.w - row_max);
        }
    } else {
        for (uint v = tid; v < p.vocab; v += 256u) {
            local_sum += expf(__ldg(row_in + v) - row_max);
        }
    }
    const float row_sum = seq_block_sum_256(local_sum, sg, lane, sh_warp);
    const float lse = row_max + logf(fmaxf(row_sum, 1e-38f));

    if (vec4_ok) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        for (uint i = tid; i < v4; i += 256u) {
            const float4 x = __ldg(in4 + i);
            out4[i] = make_float4(x.x - lse, x.y - lse, x.z - lse, x.w - lse);
        }
    } else {
        for (uint v = tid; v < p.vocab; v += 256u) {
            row_out[v] = __ldg(row_in + v) - lse;
        }
    }
}

static __device__ __forceinline__ void ctc_alpha_step(
    const float* src_alpha,
    float* dst_alpha,
    const float* row_logp,
    const uint* sh_targets,
    uint s_len,
    uint blank,
    uint tid
) {
    for (uint s = tid; s < s_len; s += 256u) {
        const uint ls = ((s & 1u) != 0u) ? sh_targets[s >> 1] : blank;
        float acc = src_alpha[s];
        if (s >= 1u) {
            acc = seq_log_add_exp(acc, src_alpha[s - 1u]);
        }
        if (s >= 2u && (s & 1u) != 0u && ls != sh_targets[(s - 2u) >> 1]) {
            acc = seq_log_add_exp(acc, src_alpha[s - 2u]);
        }
        dst_alpha[s] = (acc > SEQ_NEG_INF_THRESH) ? (acc + row_logp[ls]) : SEQ_NEG_INF;
    }
    __syncthreads();
}

// ===========================================================================
// CTC Pass 2: Checkpointed log-space forward-backward DP + exact `p - gamma` writeback.
// Shared memory: 512*4 + 7424*4 + 8*4 + 4 = 31,780 bytes (<= 32 KiB, 2+ blocks/SM on SM80+).
// ===========================================================================
TENSA_KERNEL_BOUNDS(256, 2) ctc_dp_and_grad_f32(
    TENSA_GRID_PARAM,
    const uint* __restrict__ targets,
    const uint* __restrict__ input_lengths,
    const uint* __restrict__ target_lengths,
    float* __restrict__ losses,
    float* __restrict__ grad_logits,
    const CtcLossParams p
) {
    const uint b = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (b >= p.batch) return;

    const uint t_len = min(__ldg(input_lengths + b), p.max_t);
    const uint u_len = min(__ldg(target_lengths + b), p.max_u);
    const bool zero_inf = (p.zero_infinity != 0u);
    const ulong b_base = static_cast<ulong>(b) * p.max_t * p.vocab;

    if (t_len == 0u) {
        if (tid == 0u) {
            losses[b] = (u_len == 0u || zero_inf) ? 0.0f : INFINITY;
        }
        return;
    }

    __shared__ uint sh_targets[512];
    __shared__ float sh_mem[CTC_SH_MEM_FLOATS];
    __shared__ float sh_warp[8];
    __shared__ uint sh_valid_flag;

    if (tid == 0u) sh_valid_flag = 1u;
    __syncthreads();

    for (uint i = tid; i < u_len; i += 256u) {
        const uint tok = __ldg(targets + static_cast<ulong>(b) * p.max_u + i);
        sh_targets[i] = tok;
        if (tok >= p.vocab) {
            sh_valid_flag = 0u;
        }
    }
    __syncthreads();

    if (sh_valid_flag == 0u) {
        if (tid == 0u) losses[b] = zero_inf ? 0.0f : INFINITY;
        const ulong total = static_cast<ulong>(t_len) * p.vocab;
        for (ulong idx = tid; idx < total; idx += 256u) {
            grad_logits[b_base + idx] = 0.0f;
        }
        return;
    }

    const uint s_len = 2u * u_len + 1u;
    float* alpha_a = sh_mem;
    float* alpha_b = sh_mem + s_len;
    float* beta_a = sh_mem + 2u * s_len;
    float* beta_b = sh_mem + 3u * s_len;
    float* logp_next = sh_mem + 4u * s_len;
    float* ckpt = sh_mem + 5u * s_len;
    const uint num_slots = (CTC_SH_MEM_FLOATS - 5u * s_len) / s_len;

    const bool full_cache = (t_len <= num_slots);
    const uint c1 = full_cache ? t_len : ((num_slots >= 4u) ? (num_slots >> 1) : num_slots);
    const uint c2 = full_cache ? 0u : ((num_slots >= 4u) ? (num_slots - c1) : 0u);
    const uint stride1 = full_cache ? 1u : ((t_len + c1 - 1u) / c1);

    for (uint s = tid; s < s_len; s += 256u) {
        if (s == 0u) {
            alpha_a[0] = grad_logits[b_base + p.blank];
        } else if (s == 1u) {
            alpha_a[1] = grad_logits[b_base + sh_targets[0]];
        } else {
            alpha_a[s] = SEQ_NEG_INF;
        }
    }
    __syncthreads();

    for (uint s = tid; s < s_len; s += 256u) {
        ckpt[s] = alpha_a[s];
    }
    __syncthreads();

    for (uint t = 1u; t < t_len; ++t) {
        const float* src = ((t & 1u) != 0u) ? alpha_a : alpha_b;
        float* dst = ((t & 1u) != 0u) ? alpha_b : alpha_a;
        ctc_alpha_step(
            src,
            dst,
            grad_logits + b_base + static_cast<ulong>(t) * p.vocab,
            sh_targets,
            s_len,
            p.blank,
            tid
        );
        if (full_cache) {
            for (uint s = tid; s < s_len; s += 256u) {
                ckpt[t * s_len + s] = dst[s];
            }
            __syncthreads();
        } else if ((t % stride1) == 0u) {
            const uint k_slot = t / stride1;
            if (k_slot < c1) {
                for (uint s = tid; s < s_len; s += 256u) {
                    ckpt[k_slot * s_len + s] = dst[s];
                }
                __syncthreads();
            }
        }
    }

    const float* alpha_last = (((t_len - 1u) & 1u) != 0u) ? alpha_b : alpha_a;
    const float log_z = (s_len == 1u)
        ? alpha_last[0]
        : seq_log_add_exp(alpha_last[s_len - 1u], alpha_last[s_len - 2u]);

    if (!isfinite(log_z) || log_z <= SEQ_NEG_INF_THRESH) {
        if (tid == 0u) losses[b] = zero_inf ? 0.0f : INFINITY;
        const ulong total = static_cast<ulong>(t_len) * p.vocab;
        for (ulong idx = tid; idx < total; idx += 256u) {
            grad_logits[b_base + idx] = 0.0f;
        }
        return;
    }
    if (tid == 0u) {
        losses[b] = -log_z;
    }

    for (uint s = tid; s < s_len; s += 256u) {
        beta_a[s] = (s + 2u >= s_len) ? 0.0f : SEQ_NEG_INF;
    }
    __syncthreads();

    uint cached_outer_k = 0xFFFFFFFFu;
    bool beta_in_a = true;

    for (uint rev = 0u; rev < t_len; ++rev) {
        const uint t = (t_len - 1u) - rev;
        float* beta_cur = beta_in_a ? beta_a : beta_b;
        const float* beta_prev = beta_in_a ? beta_b : beta_a;

        if (rev > 0u) {
            for (uint s = tid; s < s_len; s += 256u) {
                const uint ls = ((s & 1u) != 0u) ? sh_targets[s >> 1] : p.blank;
                float acc = (beta_prev[s] > SEQ_NEG_INF_THRESH)
                    ? (beta_prev[s] + logp_next[s])
                    : SEQ_NEG_INF;
                if (s + 1u < s_len && beta_prev[s + 1u] > SEQ_NEG_INF_THRESH) {
                    acc = seq_log_add_exp(acc, beta_prev[s + 1u] + logp_next[s + 1u]);
                }
                if (s + 2u < s_len && (s & 1u) != 0u && sh_targets[(s + 2u) >> 1] != ls
                    && beta_prev[s + 2u] > SEQ_NEG_INF_THRESH) {
                    acc = seq_log_add_exp(acc, beta_prev[s + 2u] + logp_next[s + 2u]);
                }
                beta_cur[s] = acc;
            }
            __syncthreads();
        }

        const float* alpha_t = nullptr;
        if (full_cache) {
            alpha_t = ckpt + t * s_len;
        } else {
            const uint outer_k = t / stride1;
            const uint seg_start = outer_k * stride1;
            const uint seg_end = min(seg_start + stride1, t_len);
            if (c2 == 0u) {
                for (uint s = tid; s < s_len; s += 256u) {
                    alpha_a[s] = ckpt[outer_k * s_len + s];
                }
                __syncthreads();
                const uint steps = t - seg_start;
                for (uint st = 1u; st <= steps; ++st) {
                    const float* src = ((st & 1u) != 0u) ? alpha_a : alpha_b;
                    float* dst = ((st & 1u) != 0u) ? alpha_b : alpha_a;
                    ctc_alpha_step(
                        src,
                        dst,
                        grad_logits + b_base + static_cast<ulong>(seg_start + st) * p.vocab,
                        sh_targets,
                        s_len,
                        p.blank,
                        tid
                    );
                }
                alpha_t = ((steps & 1u) != 0u) ? alpha_b : alpha_a;
            } else {
                const uint seg_len = seg_end - seg_start;
                const uint stride2 = (seg_len + c2 - 1u) / c2;
                if (outer_k != cached_outer_k) {
                    for (uint s = tid; s < s_len; s += 256u) {
                        const float v = ckpt[outer_k * s_len + s];
                        alpha_a[s] = v;
                        ckpt[c1 * s_len + s] = v;
                    }
                    __syncthreads();
                    for (uint st = 1u; st < seg_len; ++st) {
                        const float* src = ((st & 1u) != 0u) ? alpha_a : alpha_b;
                        float* dst = ((st & 1u) != 0u) ? alpha_b : alpha_a;
                        ctc_alpha_step(
                            src,
                            dst,
                            grad_logits + b_base + static_cast<ulong>(seg_start + st) * p.vocab,
                            sh_targets,
                            s_len,
                            p.blank,
                            tid
                        );
                        if ((st % stride2) == 0u) {
                            const uint j = st / stride2;
                            if (j < c2) {
                                for (uint s = tid; s < s_len; s += 256u) {
                                    ckpt[(c1 + j) * s_len + s] = dst[s];
                                }
                                __syncthreads();
                            }
                        }
                    }
                    cached_outer_k = outer_k;
                }
                const uint inner_j = (t - seg_start) / stride2;
                const uint in_start = seg_start + inner_j * stride2;
                for (uint s = tid; s < s_len; s += 256u) {
                    alpha_a[s] = ckpt[(c1 + inner_j) * s_len + s];
                }
                __syncthreads();
                const uint steps = t - in_start;
                for (uint st = 1u; st <= steps; ++st) {
                    const float* src = ((st & 1u) != 0u) ? alpha_a : alpha_b;
                    float* dst = ((st & 1u) != 0u) ? alpha_b : alpha_a;
                    ctc_alpha_step(
                        src,
                        dst,
                        grad_logits + b_base + static_cast<ulong>(in_start + st) * p.vocab,
                        sh_targets,
                        s_len,
                        p.blank,
                        tid
                    );
                }
                alpha_t = ((steps & 1u) != 0u) ? alpha_b : alpha_a;
            }
        }

        float* row = grad_logits + b_base + static_cast<ulong>(t) * p.vocab;

        for (uint s = tid; s < s_len; s += 256u) {
            const uint ls = ((s & 1u) != 0u) ? sh_targets[s >> 1] : p.blank;
            logp_next[s] = row[ls];
        }
        __syncthreads();

        for (uint v = tid; v < p.vocab; v += 256u) {
            row[v] = expf(row[v]);
        }

        float blank_partial = 0.0f;
        float* gamma_odd = beta_in_a ? beta_b : beta_a;
        for (uint s = tid; s < s_len; s += 256u) {
            const float a = alpha_t[s];
            const float bv = beta_cur[s];
            const float g = (a > SEQ_NEG_INF_THRESH && bv > SEQ_NEG_INF_THRESH)
                ? expf(a + bv - log_z)
                : 0.0f;
            if ((s & 1u) == 0u) {
                blank_partial += g;
            } else {
                gamma_odd[s >> 1] = g;
            }
        }
        const float blank_sum = seq_block_sum_256(blank_partial, sg, lane, sh_warp);

        if ((p.blank & 255u) == tid) {
            row[p.blank] -= blank_sum;
        }
        for (uint i = 0u; i < u_len; ++i) {
            const uint tok = sh_targets[i];
            if ((tok & 255u) == tid) {
                row[tok] -= gamma_odd[i];
            }
        }
        __syncthreads();

        beta_in_a = !beta_in_a;
    }
}

// ===========================================================================
// TDT / RNN-T Pass 1: Vectorized token LSE + duration log-softmax + zeroing out-of-range cells.
// ===========================================================================
TENSA_KERNEL_BOUNDS(256, 4) tdt_lse_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ token_logits,
    const float* __restrict__ dur_logits,
    const uint* __restrict__ input_lengths,
    const uint* __restrict__ target_lengths,
    const uint* __restrict__ offsets,
    float* __restrict__ grad_token_logits,
    float* __restrict__ grad_dur_logits,
    const TdtLossParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint ts = p.max_t * p.s_range;
    const uint b = tg_id / ts;
    const uint rem = tg_id - b * ts;
    const uint t = rem / p.s_range;
    const uint s = rem - t * p.s_range;
    if (b >= p.batch) return;

    const uint t_len = min(__ldg(input_lengths + b), p.max_t);
    const uint u_len = min(__ldg(target_lengths + b), p.max_u);
    const uint off_t = __ldg(offsets + static_cast<ulong>(b) * p.max_t + t);
    const ulong cell = static_cast<ulong>(tg_id);
    const ulong tok_base = cell * p.vocab;
    const ulong dur_base = cell * p.num_durations;
    const float* __restrict__ row_in = token_logits + tok_base;
    float* __restrict__ row_out = grad_token_logits + tok_base;

    const bool vec4_ok = ((p.vocab & 3u) == 0u)
        && ((reinterpret_cast<ulong>(row_in) & 15ull) == 0ull)
        && ((reinterpret_cast<ulong>(row_out) & 15ull) == 0ull);
    const uint v4 = p.vocab >> 2;

    if (t >= t_len || (off_t + s) > u_len) {
        if (vec4_ok) {
            float4* out4 = reinterpret_cast<float4*>(row_out);
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint i = tid; i < v4; i += 256u) {
                out4[i] = z;
            }
        } else {
            for (uint v = tid; v < p.vocab; v += 256u) {
                row_out[v] = 0.0f;
            }
        }
        if (p.num_durations > 0u && tid < p.num_durations) {
            grad_dur_logits[dur_base + tid] = 0.0f;
        }
        return;
    }

    __shared__ float sh_warp[8];
    float local_max = -INFINITY;
    if (vec4_ok) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint i = tid; i < v4; i += 256u) {
            const float4 x = __ldg(in4 + i);
            local_max = fmaxf(local_max, fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)));
        }
    } else {
        for (uint v = tid; v < p.vocab; v += 256u) {
            local_max = fmaxf(local_max, __ldg(row_in + v));
        }
    }
    const float row_max = seq_block_max_256(local_max, sg, lane, sh_warp);

    float local_sum = 0.0f;
    if (vec4_ok) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint i = tid; i < v4; i += 256u) {
            const float4 x = __ldg(in4 + i);
            local_sum += expf(x.x - row_max) + expf(x.y - row_max)
                       + expf(x.z - row_max) + expf(x.w - row_max);
        }
    } else {
        for (uint v = tid; v < p.vocab; v += 256u) {
            local_sum += expf(__ldg(row_in + v) - row_max);
        }
    }
    const float row_sum = seq_block_sum_256(local_sum, sg, lane, sh_warp);
    if (tid == 0u) {
        row_out[0] = row_max + logf(fmaxf(row_sum, 1e-38f));
        if (p.num_durations > 0u) {
            float dm = -INFINITY;
            for (uint d = 0u; d < p.num_durations; ++d) {
                dm = fmaxf(dm, __ldg(dur_logits + dur_base + d));
            }
            float ds = 0.0f;
            for (uint d = 0u; d < p.num_durations; ++d) {
                ds += expf(__ldg(dur_logits + dur_base + d) - dm);
            }
            const float dlse = dm + logf(fmaxf(ds, 1e-38f));
            for (uint d = 0u; d < p.num_durations; ++d) {
                grad_dur_logits[dur_base + d] = __ldg(dur_logits + dur_base + d) - dlse;
            }
        }
    }
}

// ===========================================================================
// TDT / RNN-T Pass 2: Anti-diagonal wavefront forward DP (`k = t + u`) + losses.
// ===========================================================================
TENSA_KERNEL_BOUNDS(256, 4) tdt_alpha_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ token_logits,
    const uint* __restrict__ targets,
    const uint* __restrict__ input_lengths,
    const uint* __restrict__ target_lengths,
    const uint* __restrict__ offsets,
    float* __restrict__ losses,
    float* __restrict__ grad_token_logits,
    const float* __restrict__ grad_dur_logits,
    const TdtLossParams p
) {
    const uint b = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (b >= p.batch) return;

    const uint t_len = min(__ldg(input_lengths + b), p.max_t);
    const uint u_len = min(__ldg(target_lengths + b), p.max_u);
    if (t_len == 0u) {
        if (tid == 0u) losses[b] = (u_len == 0u) ? 0.0f : INFINITY;
        return;
    }

    const ulong off_base = static_cast<ulong>(b) * p.max_t;
    const ulong tgt_base = static_cast<ulong>(b) * p.max_u;
    const ulong tok_b_base = static_cast<ulong>(b) * p.max_t * p.s_range * p.vocab;
    const ulong dur_b_base = static_cast<ulong>(b) * p.max_t * p.s_range * p.num_durations;
    const float emit_scale = 1.0f + p.fastemit_lambda;
    const float sigma = p.sigma;
    const uint sr = p.s_range;
    const uint nd = p.num_durations;
    const uint vocab = p.vocab;

    const uint max_k = t_len + u_len;
    for (uint k = 0u; k < max_k; ++k) {
        const uint t_min = (k > u_len) ? (k - u_len) : 0u;
        const uint t_max = min(t_len - 1u, k);
        const uint diag_len = (t_max >= t_min) ? (t_max - t_min + 1u) : 0u;

        for (uint idx = tid; idx < diag_len; idx += 256u) {
            const uint t = t_min + idx;
            const uint u = k - t;
            const uint off_t = __ldg(offsets + off_base + t);
            if (u < off_t || u >= off_t + sr) continue;
            const uint s = u - off_t;
            const ulong ci = tok_b_base + static_cast<ulong>(t * sr + s) * vocab;

            if (t == 0u && u == 0u) {
                grad_token_logits[ci + 1u] = 0.0f;
                continue;
            }

            float acc = SEQ_NEG_INF;
            if (nd == 0u) {
                if (t >= 1u) {
                    const uint po = __ldg(offsets + off_base + (t - 1u));
                    if (u >= po && u < po + sr) {
                        const uint ps = u - po;
                        const ulong pci = tok_b_base + static_cast<ulong>((t - 1u) * sr + ps) * vocab;
                        const float a = grad_token_logits[pci + 1u];
                        if (a > SEQ_NEG_INF_THRESH) {
                            const float lp = __ldg(token_logits + pci + p.blank) - grad_token_logits[pci] - sigma;
                            acc = seq_log_add_exp(acc, a + lp);
                        }
                    }
                }
                if (u >= 1u && s >= 1u) {
                    const uint y = __ldg(targets + tgt_base + (u - 1u));
                    if (y < vocab) {
                        const ulong pci = tok_b_base + static_cast<ulong>(t * sr + (s - 1u)) * vocab;
                        const float a = grad_token_logits[pci + 1u];
                        if (a > SEQ_NEG_INF_THRESH) {
                            const float lp = __ldg(token_logits + pci + y) - grad_token_logits[pci] - sigma;
                            acc = seq_log_add_exp(acc, a + emit_scale * lp);
                        }
                    }
                }
            } else {
                for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                    const uint d = p.durations[d_idx];
                    if (d >= 1u && t >= d) {
                        const uint pt = t - d;
                        const uint po = __ldg(offsets + off_base + pt);
                        if (u >= po && u < po + sr) {
                            const uint ps = u - po;
                            const ulong pci = tok_b_base + static_cast<ulong>(pt * sr + ps) * vocab;
                            const float a = grad_token_logits[pci + 1u];
                            if (a > SEQ_NEG_INF_THRESH) {
                                const float lp_tok = __ldg(token_logits + pci + p.blank) - grad_token_logits[pci] - sigma;
                                const float lp_dur = __ldg(grad_dur_logits + dur_b_base + static_cast<ulong>(pt * sr + ps) * nd + d_idx);
                                acc = seq_log_add_exp(acc, a + lp_tok + lp_dur);
                            }
                        }
                    }
                    if (u >= 1u && t >= d) {
                        const uint pt = t - d;
                        const uint pu = u - 1u;
                        const uint po = __ldg(offsets + off_base + pt);
                        if (pu >= po && pu < po + sr) {
                            const uint y = __ldg(targets + tgt_base + pu);
                            if (y < vocab) {
                                const uint ps = pu - po;
                                const ulong pci = tok_b_base + static_cast<ulong>(pt * sr + ps) * vocab;
                                const float a = grad_token_logits[pci + 1u];
                                if (a > SEQ_NEG_INF_THRESH) {
                                    const float lp_tok = __ldg(token_logits + pci + y) - grad_token_logits[pci] - sigma;
                                    const float lp_dur = __ldg(grad_dur_logits + dur_b_base + static_cast<ulong>(pt * sr + ps) * nd + d_idx);
                                    acc = seq_log_add_exp(acc, a + emit_scale * (lp_tok + lp_dur));
                                }
                            }
                        }
                    }
                }
            }
            grad_token_logits[ci + 1u] = acc;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float log_z = SEQ_NEG_INF;
        if (nd == 0u) {
            const uint pt = t_len - 1u;
            const uint po = __ldg(offsets + off_base + pt);
            if (u_len >= po && u_len < po + sr) {
                const uint ps = u_len - po;
                const ulong pci = tok_b_base + static_cast<ulong>(pt * sr + ps) * vocab;
                const float a = grad_token_logits[pci + 1u];
                if (a > SEQ_NEG_INF_THRESH) {
                    const float lp = __ldg(token_logits + pci + p.blank) - grad_token_logits[pci] - sigma;
                    log_z = a + lp;
                }
            }
        } else {
            for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                const uint d = p.durations[d_idx];
                if (d == 0u || t_len < d) continue;
                const uint pt = t_len - d;
                const uint po = __ldg(offsets + off_base + pt);
                if (u_len >= po && u_len < po + sr) {
                    const uint ps = u_len - po;
                    const ulong pci = tok_b_base + static_cast<ulong>(pt * sr + ps) * vocab;
                    const float a = grad_token_logits[pci + 1u];
                    if (a > SEQ_NEG_INF_THRESH) {
                        const float lp_tok = __ldg(token_logits + pci + p.blank) - grad_token_logits[pci] - sigma;
                        const float lp_dur = __ldg(grad_dur_logits + dur_b_base + static_cast<ulong>(pt * sr + ps) * nd + d_idx);
                        log_z = seq_log_add_exp(log_z, a + lp_tok + lp_dur);
                    }
                }
                if (u_len >= 1u) {
                    const uint pu = u_len - 1u;
                    if (pu >= po && pu < po + sr) {
                        const uint y = __ldg(targets + tgt_base + pu);
                        if (y < vocab) {
                            const uint ps = pu - po;
                            const ulong pci = tok_b_base + static_cast<ulong>(pt * sr + ps) * vocab;
                            const float a = grad_token_logits[pci + 1u];
                            if (a > SEQ_NEG_INF_THRESH) {
                                const float lp_tok = __ldg(token_logits + pci + y) - grad_token_logits[pci] - sigma;
                                const float lp_dur = __ldg(grad_dur_logits + dur_b_base + static_cast<ulong>(pt * sr + ps) * nd + d_idx);
                                log_z = seq_log_add_exp(log_z, a + emit_scale * (lp_tok + lp_dur));
                            }
                        }
                    }
                }
            }
        }
        losses[b] = (isfinite(log_z) && log_z > SEQ_NEG_INF_THRESH) ? (-log_z) : INFINITY;
    }
}

// ===========================================================================
// TDT / RNN-T Pass 3: Anti-diagonal wavefront backward DP + `grad_dur_logits`.
// ===========================================================================
TENSA_KERNEL_BOUNDS(256, 4) tdt_beta_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ token_logits,
    const uint* __restrict__ targets,
    const uint* __restrict__ input_lengths,
    const uint* __restrict__ target_lengths,
    const uint* __restrict__ offsets,
    const float* __restrict__ losses,
    float* __restrict__ grad_token_logits,
    float* __restrict__ grad_dur_logits,
    const TdtLossParams p
) {
    const uint b = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (b >= p.batch) return;

    const uint t_len = min(__ldg(input_lengths + b), p.max_t);
    const uint u_len = min(__ldg(target_lengths + b), p.max_u);
    const float loss_b = __ldg(losses + b);
    if (t_len == 0u || !isfinite(loss_b)) return;

    const float log_z = -loss_b;
    const ulong off_base = static_cast<ulong>(b) * p.max_t;
    const ulong tgt_base = static_cast<ulong>(b) * p.max_u;
    const ulong tok_b_base = static_cast<ulong>(b) * p.max_t * p.s_range * p.vocab;
    const ulong dur_b_base = static_cast<ulong>(b) * p.max_t * p.s_range * p.num_durations;
    const float emit_scale = 1.0f + p.fastemit_lambda;
    const float sigma = p.sigma;
    const uint sr = p.s_range;
    const uint nd = p.num_durations;
    const uint vocab = p.vocab;
    const uint beta_slot = (vocab == 2u) ? 1u : 2u;

    const uint max_k = t_len + u_len;
    for (uint rev = 0u; rev < max_k; ++rev) {
        const uint k = (max_k - 1u) - rev;
        const uint t_min = (k > u_len) ? (k - u_len) : 0u;
        const uint t_max = min(t_len - 1u, k);
        const uint diag_len = (t_max >= t_min) ? (t_max - t_min + 1u) : 0u;

        for (uint idx = tid; idx < diag_len; idx += 256u) {
            const uint t = t_min + idx;
            const uint u = k - t;
            const uint off_t = __ldg(offsets + off_base + t);
            if (u < off_t || u >= off_t + sr) continue;
            const uint s = u - off_t;
            const ulong ci = tok_b_base + static_cast<ulong>(t * sr + s) * vocab;

            const float lse_tok = grad_token_logits[ci];
            const float alpha_val = grad_token_logits[ci + 1u];
            const float lp_blank = __ldg(token_logits + ci + p.blank) - lse_tok - sigma;
            const uint y_raw = (u < u_len) ? __ldg(targets + tgt_base + u) : vocab;
            const bool has_emit = (u < u_len) && (y_raw < vocab);
            const float lp_emit = has_emit ? (__ldg(token_logits + ci + y_raw) - lse_tok - sigma) : SEQ_NEG_INF;

            float beta_val = SEQ_NEG_INF;
            float g_blank = 0.0f;
            float g_emit = 0.0f;

            if (nd == 0u) {
                float b_next_blank = SEQ_NEG_INF;
                if (t + 1u == t_len) {
                    if (u == u_len) b_next_blank = 0.0f;
                } else {
                    const uint no = __ldg(offsets + off_base + (t + 1u));
                    if (u >= no && u < no + sr) {
                        const ulong nci = tok_b_base + static_cast<ulong>((t + 1u) * sr + (u - no)) * vocab;
                        b_next_blank = grad_token_logits[nci + beta_slot];
                    }
                }
                if (b_next_blank > SEQ_NEG_INF_THRESH) {
                    const float w = lp_blank + b_next_blank;
                    beta_val = seq_log_add_exp(beta_val, w);
                    if (alpha_val > SEQ_NEG_INF_THRESH) {
                        g_blank += expf(alpha_val + w - log_z);
                    }
                }
                if (has_emit && (s + 1u) < sr) {
                    const ulong nci = tok_b_base + static_cast<ulong>(t * sr + (s + 1u)) * vocab;
                    const float b_next_emit = grad_token_logits[nci + beta_slot];
                    if (b_next_emit > SEQ_NEG_INF_THRESH) {
                        const float w = emit_scale * lp_emit + b_next_emit;
                        beta_val = seq_log_add_exp(beta_val, w);
                        if (alpha_val > SEQ_NEG_INF_THRESH) {
                            g_emit += emit_scale * expf(alpha_val + w - log_z);
                        }
                    }
                }
            } else {
                const ulong dci = dur_b_base + static_cast<ulong>(t * sr + s) * nd;
                float lp_durs[8];
                float g_dur[8];
                for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                    lp_durs[d_idx] = grad_dur_logits[dci + d_idx];
                    g_dur[d_idx] = 0.0f;
                }
                for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                    const uint d = p.durations[d_idx];
                    const float lpd = lp_durs[d_idx];

                    if (d >= 1u && t + d <= t_len) {
                        float b_next = SEQ_NEG_INF;
                        if (t + d == t_len) {
                            if (u == u_len) b_next = 0.0f;
                        } else {
                            const uint no = __ldg(offsets + off_base + (t + d));
                            if (u >= no && u < no + sr) {
                                const ulong nci = tok_b_base + static_cast<ulong>((t + d) * sr + (u - no)) * vocab;
                                b_next = grad_token_logits[nci + beta_slot];
                            }
                        }
                        if (b_next > SEQ_NEG_INF_THRESH) {
                            const float w = lp_blank + lpd + b_next;
                            beta_val = seq_log_add_exp(beta_val, w);
                            if (alpha_val > SEQ_NEG_INF_THRESH) {
                                const float post = expf(alpha_val + w - log_z);
                                g_blank += post;
                                g_dur[d_idx] += post;
                            }
                        }
                    }

                    if (has_emit && t + d <= t_len) {
                        float b_next = SEQ_NEG_INF;
                        if (t + d == t_len) {
                            if (u + 1u == u_len) b_next = 0.0f;
                        } else {
                            const uint no = __ldg(offsets + off_base + (t + d));
                            const uint nu = u + 1u;
                            if (nu >= no && nu < no + sr) {
                                const ulong nci = tok_b_base + static_cast<ulong>((t + d) * sr + (nu - no)) * vocab;
                                b_next = grad_token_logits[nci + beta_slot];
                            }
                        }
                        if (b_next > SEQ_NEG_INF_THRESH) {
                            const float w = emit_scale * (lp_emit + lpd) + b_next;
                            beta_val = seq_log_add_exp(beta_val, w);
                            if (alpha_val > SEQ_NEG_INF_THRESH) {
                                const float post = emit_scale * expf(alpha_val + w - log_z);
                                g_emit += post;
                                g_dur[d_idx] += post;
                            }
                        }
                    }
                }
                const float occ = g_blank + g_emit;
                for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                    grad_dur_logits[dci + d_idx] = occ * expf(lp_durs[d_idx]) - g_dur[d_idx];
                }
            }

            if (vocab >= 4u) {
                grad_token_logits[ci + 1u] = g_blank;
                grad_token_logits[ci + 2u] = beta_val;
                grad_token_logits[ci + 3u] = g_emit;
            } else if (vocab == 3u) {
                grad_token_logits[ci] = g_blank;
                grad_token_logits[ci + 1u] = g_emit;
                grad_token_logits[ci + 2u] = beta_val;
            } else {
                const float occ = g_blank + g_emit;
                const float p0 = expf(__ldg(token_logits + ci) - lse_tok);
                float g0 = occ * p0;
                if (p.blank == 0u) g0 -= g_blank;
                if (has_emit && y_raw == 0u) g0 -= g_emit;
                grad_token_logits[ci] = g0;
                grad_token_logits[ci + 1u] = beta_val;
            }
        }
        __syncthreads();
    }
}

// ===========================================================================
// TDT / RNN-T Pass 4: Vectorized coalesced token gradient writeback.
// ===========================================================================
TENSA_KERNEL_BOUNDS(256, 4) tdt_grad_token_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ token_logits,
    const uint* __restrict__ targets,
    const uint* __restrict__ input_lengths,
    const uint* __restrict__ target_lengths,
    const uint* __restrict__ offsets,
    const float* __restrict__ losses,
    float* __restrict__ grad_token_logits,
    float* __restrict__ grad_dur_logits,
    const TdtLossParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();

    const uint ts = p.max_t * p.s_range;
    const uint b = tg_id / ts;
    const uint rem = tg_id - b * ts;
    const uint t = rem / p.s_range;
    const uint s = rem - t * p.s_range;
    if (b >= p.batch) return;

    const uint t_len = min(__ldg(input_lengths + b), p.max_t);
    const uint u_len = min(__ldg(target_lengths + b), p.max_u);
    const uint off_t = __ldg(offsets + static_cast<ulong>(b) * p.max_t + t);
    const uint u = off_t + s;
    if (t >= t_len || u > u_len) return;

    const ulong cell = static_cast<ulong>(tg_id);
    const ulong tok_base = cell * p.vocab;
    const float* __restrict__ row_in = token_logits + tok_base;
    float* __restrict__ row_out = grad_token_logits + tok_base;

    if (!isfinite(__ldg(losses + b))) {
        for (uint v = tid; v < p.vocab; v += 256u) {
            row_out[v] = 0.0f;
        }
        if (p.num_durations > 0u && tid < p.num_durations) {
            grad_dur_logits[cell * p.num_durations + tid] = 0.0f;
        }
        return;
    }

    const uint y_raw = (u < u_len) ? __ldg(targets + static_cast<ulong>(b) * p.max_u + u) : p.vocab;
    const bool has_emit = (u < u_len) && (y_raw < p.vocab);

    if (p.vocab >= 4u) {
        const float lse_tok = row_out[0];
        const float g_blank = row_out[1];
        const float g_emit = row_out[3];
        __syncthreads();

        const float occ = g_blank + g_emit;
        const bool vec4_ok = ((p.vocab & 3u) == 0u)
            && ((reinterpret_cast<ulong>(row_in) & 15ull) == 0ull)
            && ((reinterpret_cast<ulong>(row_out) & 15ull) == 0ull);
        if (vec4_ok) {
            const float4* in4 = reinterpret_cast<const float4*>(row_in);
            float4* out4 = reinterpret_cast<float4*>(row_out);
            const uint v4 = p.vocab >> 2;
            for (uint i = tid; i < v4; i += 256u) {
                const float4 x = __ldg(in4 + i);
                const uint v0 = i << 2;
                float g0 = occ * expf(x.x - lse_tok);
                float g1 = occ * expf(x.y - lse_tok);
                float g2 = occ * expf(x.z - lse_tok);
                float g3 = occ * expf(x.w - lse_tok);
                if (v0 == p.blank) g0 -= g_blank;
                if (v0 + 1u == p.blank) g1 -= g_blank;
                if (v0 + 2u == p.blank) g2 -= g_blank;
                if (v0 + 3u == p.blank) g3 -= g_blank;
                if (has_emit) {
                    if (v0 == y_raw) g0 -= g_emit;
                    if (v0 + 1u == y_raw) g1 -= g_emit;
                    if (v0 + 2u == y_raw) g2 -= g_emit;
                    if (v0 + 3u == y_raw) g3 -= g_emit;
                }
                out4[i] = make_float4(g0, g1, g2, g3);
            }
        } else {
            for (uint v = tid; v < p.vocab; v += 256u) {
                float g = occ * expf(__ldg(row_in + v) - lse_tok);
                if (v == p.blank) g -= g_blank;
                if (has_emit && v == y_raw) g -= g_emit;
                row_out[v] = g;
            }
        }
    } else if (p.vocab == 3u) {
        if (tid == 0u) {
            const float g_blank = row_out[0];
            const float g_emit = row_out[1];
            const float occ = g_blank + g_emit;
            const float z0 = __ldg(row_in);
            const float z1 = __ldg(row_in + 1u);
            const float z2 = __ldg(row_in + 2u);
            const float m = fmaxf(fmaxf(z0, z1), z2);
            const float lse_tok = m + logf(expf(z0 - m) + expf(z1 - m) + expf(z2 - m));
            for (uint v = 0u; v < 3u; ++v) {
                float g = occ * expf(__ldg(row_in + v) - lse_tok);
                if (v == p.blank) g -= g_blank;
                if (has_emit && v == y_raw) g -= g_emit;
                row_out[v] = g;
            }
        }
    } else {
        if (tid == 0u) {
            row_out[1] = -row_out[0];
        }
    }
}
