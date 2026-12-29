// GPU-first ASR Sequence-Transduction Losses (CTC + Unified Unpruned/Pruned RNN-T & TDT)
// for Apple Metal 2.4 / 3.1 / 4.0 / 4.1 (`tensa-ops`).
//
// Zero external scratch buffers, zero atomics (Metal 2 compatible), and <= 31.1 KiB threadgroup
// memory even for long sequences (`T <= 1024+`, `U <= 512`).
// 1:1 ABI and mathematical parity with `crates/ops/src/cpu_seq_loss.rs` and
// `crates/ops/cuda/seq_loss.cu`.

#include <metal_stdlib>
using namespace metal;

constant float SEQ_NEG_INF = -1e30f;
constant float SEQ_NEG_INF_THRESH = -1e29f;
constant uint CTC_SH_MEM_FLOATS = 7424u;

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

static inline float seq_log_add_exp(float a, float b) {
    if (a <= SEQ_NEG_INF_THRESH) return b;
    if (b <= SEQ_NEG_INF_THRESH) return a;
    float m = fmax(a, b);
    return m + log(1.0f + exp(-fabs(a - b)));
}

static inline float seq_block_max_256(
    float val,
    uint sg,
    uint lane,
    threadgroup float* sh_warp
) {
    float wm = simd_max(val);
    if (lane == 0u) sh_warp[sg] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sh_warp[lane] : -INFINITY);
        if (lane == 0u) sh_warp[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh_warp[0];
}

static inline float seq_block_sum_256(
    float val,
    uint sg,
    uint lane,
    threadgroup float* sh_warp
) {
    float ws = simd_sum(val);
    if (lane == 0u) sh_warp[sg] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < 8u) ? sh_warp[lane] : 0.0f);
        if (lane == 0u) sh_warp[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh_warp[0];
}

// ===========================================================================
// CTC Pass 1: Fused online log-softmax into `grad_logits`, zeroing padded frames.
// ===========================================================================
kernel void ctc_log_softmax_f32(
    device const float* logits [[buffer(0)]],
    device const uint* input_lengths [[buffer(1)]],
    device float* grad_logits [[buffer(2)]],
    constant CtcLossParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint b = tg_id / p.max_t;
    const uint t = tg_id - b * p.max_t;
    if (b >= p.batch) return;

    const ulong row_base = (ulong(b) * p.max_t + t) * p.vocab;
    const uint t_len = min(input_lengths[b], p.max_t);
    if (t >= t_len) {
        for (uint v = tid; v < p.vocab; v += 256u) {
            grad_logits[row_base + v] = 0.0f;
        }
        return;
    }

    threadgroup float sh_warp[8];
    float local_max = -INFINITY;
    for (uint v = tid; v < p.vocab; v += 256u) {
        local_max = fmax(local_max, logits[row_base + v]);
    }
    const float row_max = seq_block_max_256(local_max, sg, lane, sh_warp);

    float local_sum = 0.0f;
    for (uint v = tid; v < p.vocab; v += 256u) {
        local_sum += exp(logits[row_base + v] - row_max);
    }
    const float row_sum = seq_block_sum_256(local_sum, sg, lane, sh_warp);
    const float lse = row_max + log(fmax(row_sum, 1e-38f));

    for (uint v = tid; v < p.vocab; v += 256u) {
        grad_logits[row_base + v] = logits[row_base + v] - lse;
    }
}

static inline void ctc_alpha_step(
    threadgroup const float* src_alpha,
    threadgroup float* dst_alpha,
    device const float* row_logp,
    threadgroup const uint* sh_targets,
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ===========================================================================
// CTC Pass 2: Checkpointed log-space forward-backward DP + exact `p - gamma` writeback.
// Threadgroup memory: 512*4 + 7424*4 + 8*4 + 4*4 = 31,792 bytes (<= 32 KiB).
// ===========================================================================
kernel void ctc_dp_and_grad_f32(
    device const uint* targets [[buffer(0)]],
    device const uint* input_lengths [[buffer(1)]],
    device const uint* target_lengths [[buffer(2)]],
    device float* losses [[buffer(3)]],
    device float* grad_logits [[buffer(4)]],
    constant CtcLossParams& p [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (b >= p.batch) return;

    const uint t_len = min(input_lengths[b], p.max_t);
    const uint u_len = min(target_lengths[b], p.max_u);
    const bool zero_inf = (p.zero_infinity != 0u);
    const ulong b_base = ulong(b) * p.max_t * p.vocab;

    if (t_len == 0u) {
        if (tid == 0u) {
            losses[b] = (u_len == 0u || zero_inf) ? 0.0f : INFINITY;
        }
        return;
    }

    threadgroup uint sh_targets[512];
    threadgroup float sh_mem[CTC_SH_MEM_FLOATS];
    threadgroup float sh_warp[8];
    threadgroup uint sh_valid_flag;

    if (tid == 0u) sh_valid_flag = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < u_len; i += 256u) {
        const uint tok = targets[ulong(b) * p.max_u + i];
        sh_targets[i] = tok;
        if (tok >= p.vocab) {
            sh_valid_flag = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sh_valid_flag == 0u) {
        if (tid == 0u) losses[b] = zero_inf ? 0.0f : INFINITY;
        const ulong total = ulong(t_len) * p.vocab;
        for (ulong idx = tid; idx < total; idx += 256u) {
            grad_logits[b_base + idx] = 0.0f;
        }
        return;
    }

    const uint s_len = 2u * u_len + 1u;
    threadgroup float* alpha_a = sh_mem;
    threadgroup float* alpha_b = sh_mem + s_len;
    threadgroup float* beta_a = sh_mem + 2u * s_len;
    threadgroup float* beta_b = sh_mem + 3u * s_len;
    threadgroup float* logp_next = sh_mem + 4u * s_len;
    threadgroup float* ckpt = sh_mem + 5u * s_len;
    const uint num_slots = (CTC_SH_MEM_FLOATS - 5u * s_len) / s_len;

    const bool full_cache = (t_len <= num_slots);
    const uint c1 = full_cache ? t_len : ((num_slots >= 4u) ? (num_slots >> 1) : num_slots);
    const uint c2 = full_cache ? 0u : ((num_slots >= 4u) ? (num_slots - c1) : 0u);
    const uint stride1 = full_cache ? 1u : ((t_len + c1 - 1u) / c1);

    // Initialize `alpha[0]` in `alpha_a`.
    for (uint s = tid; s < s_len; s += 256u) {
        if (s == 0u) {
            alpha_a[0] = grad_logits[b_base + p.blank];
        } else if (s == 1u) {
            alpha_a[1] = grad_logits[b_base + sh_targets[0]];
        } else {
            alpha_a[s] = SEQ_NEG_INF;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Save checkpoint at `t = 0`.
    for (uint s = tid; s < s_len; s += 256u) {
        ckpt[s] = alpha_a[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Forward pass across `t = 1..t_len`.
    for (uint t = 1u; t < t_len; ++t) {
        threadgroup const float* src = ((t & 1u) != 0u) ? alpha_a : alpha_b;
        threadgroup float* dst = ((t & 1u) != 0u) ? alpha_b : alpha_a;
        ctc_alpha_step(
            src,
            dst,
            grad_logits + b_base + ulong(t) * p.vocab,
            sh_targets,
            s_len,
            p.blank,
            tid
        );
        if (full_cache) {
            for (uint s = tid; s < s_len; s += 256u) {
                ckpt[t * s_len + s] = dst[s];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if ((t % stride1) == 0u) {
            const uint k_slot = t / stride1;
            if (k_slot < c1) {
                for (uint s = tid; s < s_len; s += 256u) {
                    ckpt[k_slot * s_len + s] = dst[s];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup const float* alpha_last = (((t_len - 1u) & 1u) != 0u) ? alpha_b : alpha_a;
    const float log_z = (s_len == 1u)
        ? alpha_last[0]
        : seq_log_add_exp(alpha_last[s_len - 1u], alpha_last[s_len - 2u]);

    if (!isfinite(log_z) || log_z <= SEQ_NEG_INF_THRESH) {
        if (tid == 0u) {
            losses[b] = zero_inf ? 0.0f : INFINITY;
        }
        const ulong total = ulong(t_len) * p.vocab;
        for (ulong idx = tid; idx < total; idx += 256u) {
            grad_logits[b_base + idx] = 0.0f;
        }
        return;
    }
    if (tid == 0u) {
        losses[b] = -log_z;
    }

    // Initialize `beta[t_len - 1]` in `beta_a`.
    for (uint s = tid; s < s_len; s += 256u) {
        beta_a[s] = (s + 2u >= s_len) ? 0.0f : SEQ_NEG_INF;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cached_outer_k = 0xFFFFFFFFu;
    bool beta_in_a = true;

    for (uint rev = 0u; rev < t_len; ++rev) {
        const uint t = (t_len - 1u) - rev;
        threadgroup float* beta_cur = beta_in_a ? beta_a : beta_b;
        threadgroup const float* beta_prev = beta_in_a ? beta_b : beta_a;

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
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Materialize `alpha[t]` from checkpoint cache into `alpha_t`.
        threadgroup const float* alpha_t = nullptr;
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
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint steps = t - seg_start;
                for (uint st = 1u; st <= steps; ++st) {
                    threadgroup const float* src = ((st & 1u) != 0u) ? alpha_a : alpha_b;
                    threadgroup float* dst = ((st & 1u) != 0u) ? alpha_b : alpha_a;
                    ctc_alpha_step(
                        src,
                        dst,
                        grad_logits + b_base + ulong(seg_start + st) * p.vocab,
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
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint st = 1u; st < seg_len; ++st) {
                        threadgroup const float* src = ((st & 1u) != 0u) ? alpha_a : alpha_b;
                        threadgroup float* dst = ((st & 1u) != 0u) ? alpha_b : alpha_a;
                        ctc_alpha_step(
                            src,
                            dst,
                            grad_logits + b_base + ulong(seg_start + st) * p.vocab,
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
                                threadgroup_barrier(mem_flags::mem_threadgroup);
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
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint steps = t - in_start;
                for (uint st = 1u; st <= steps; ++st) {
                    threadgroup const float* src = ((st & 1u) != 0u) ? alpha_a : alpha_b;
                    threadgroup float* dst = ((st & 1u) != 0u) ? alpha_b : alpha_a;
                    ctc_alpha_step(
                        src,
                        dst,
                        grad_logits + b_base + ulong(in_start + st) * p.vocab,
                        sh_targets,
                        s_len,
                        p.blank,
                        tid
                    );
                }
                alpha_t = ((steps & 1u) != 0u) ? alpha_b : alpha_a;
            }
        }

        device float* row = grad_logits + b_base + ulong(t) * p.vocab;

        // 1) Cache `log_p[t, l'[s]]` for the next backward iteration (`t - 1`).
        for (uint s = tid; s < s_len; s += 256u) {
            const uint ls = ((s & 1u) != 0u) ? sh_targets[s >> 1] : p.blank;
            logp_next[s] = row[ls];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Convert `row[v] = log_p[t, v]` -> `p[t, v] = exp(log_p[t, v])`.
        for (uint v = tid; v < p.vocab; v += 256u) {
            row[v] = exp(row[v]);
        }

        // 3) Compute `gamma[s] = exp(alpha[t, s] + beta[t, s] - log_z)` and sum even (blank) states.
        //    Store odd `gamma[2*i+1]` into `alpha_a[i]` (safe after we read `alpha_t`!).
        float blank_partial = 0.0f;
        for (uint s = tid; s < s_len; s += 256u) {
            const float a = alpha_t[s];
            const float bv = beta_cur[s];
            const float g = (a > SEQ_NEG_INF_THRESH && bv > SEQ_NEG_INF_THRESH)
                ? exp(a + bv - log_z)
                : 0.0f;
            if ((s & 1u) == 0u) {
                blank_partial += g;
            } else {
                // Store into `beta_prev` slot (unused until next iteration!).
                // Safe because `beta_cur` is active and `beta_prev` is overwritten at `rev + 1`.
                threadgroup float* gamma_odd = beta_in_a ? beta_b : beta_a;
                gamma_odd[s >> 1] = g;
            }
        }
        const float blank_sum = seq_block_sum_256(blank_partial, sg, lane, sh_warp);
        threadgroup const float* gamma_odd = beta_in_a ? beta_b : beta_a;

        // 4) Zero-atomic deterministic scatter-subtract partitioned by `v & 255u == tid`.
        if ((p.blank & 255u) == tid) {
            row[p.blank] -= blank_sum;
        }
        for (uint i = 0u; i < u_len; ++i) {
            const uint tok = sh_targets[i];
            if ((tok & 255u) == tid) {
                row[tok] -= gamma_odd[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        beta_in_a = !beta_in_a;
    }
}

// ===========================================================================
// TDT / RNN-T Pass 1: Token LSE + duration log-softmax + zeroing out-of-range cells.
// ===========================================================================
kernel void tdt_lse_f32(
    device const float* token_logits [[buffer(0)]],
    device const float* dur_logits [[buffer(1)]],
    device const uint* input_lengths [[buffer(2)]],
    device const uint* target_lengths [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device float* grad_token_logits [[buffer(5)]],
    device float* grad_dur_logits [[buffer(6)]],
    constant TdtLossParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint ts = p.max_t * p.s_range;
    const uint b = tg_id / ts;
    const uint rem = tg_id - b * ts;
    const uint t = rem / p.s_range;
    const uint s = rem - t * p.s_range;
    if (b >= p.batch) return;

    const uint t_len = min(input_lengths[b], p.max_t);
    const uint u_len = min(target_lengths[b], p.max_u);
    const uint off_t = offsets[ulong(b) * p.max_t + t];
    const ulong cell = ulong(tg_id);
    const ulong tok_base = cell * p.vocab;
    const ulong dur_base = cell * p.num_durations;

    if (t >= t_len || (off_t + s) > u_len) {
        for (uint v = tid; v < p.vocab; v += 256u) {
            grad_token_logits[tok_base + v] = 0.0f;
        }
        if (p.num_durations > 0u && tid < p.num_durations) {
            grad_dur_logits[dur_base + tid] = 0.0f;
        }
        return;
    }

    threadgroup float sh_warp[8];
    float local_max = -INFINITY;
    for (uint v = tid; v < p.vocab; v += 256u) {
        local_max = fmax(local_max, token_logits[tok_base + v]);
    }
    const float row_max = seq_block_max_256(local_max, sg, lane, sh_warp);

    float local_sum = 0.0f;
    for (uint v = tid; v < p.vocab; v += 256u) {
        local_sum += exp(token_logits[tok_base + v] - row_max);
    }
    const float row_sum = seq_block_sum_256(local_sum, sg, lane, sh_warp);
    if (tid == 0u) {
        grad_token_logits[tok_base] = row_max + log(fmax(row_sum, 1e-38f));
        if (p.num_durations > 0u) {
            float dm = -INFINITY;
            for (uint d = 0u; d < p.num_durations; ++d) {
                dm = fmax(dm, dur_logits[dur_base + d]);
            }
            float ds = 0.0f;
            for (uint d = 0u; d < p.num_durations; ++d) {
                ds += exp(dur_logits[dur_base + d] - dm);
            }
            const float dlse = dm + log(fmax(ds, 1e-38f));
            for (uint d = 0u; d < p.num_durations; ++d) {
                grad_dur_logits[dur_base + d] = dur_logits[dur_base + d] - dlse;
            }
        }
    }
}

// ===========================================================================
// TDT / RNN-T Pass 2: Anti-diagonal wavefront forward DP (`k = t + u`) + losses.
// ===========================================================================
kernel void tdt_alpha_f32(
    device const float* token_logits [[buffer(0)]],
    device const uint* targets [[buffer(1)]],
    device const uint* input_lengths [[buffer(2)]],
    device const uint* target_lengths [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device float* losses [[buffer(5)]],
    device float* grad_token_logits [[buffer(6)]],
    device const float* grad_dur_logits [[buffer(7)]],
    constant TdtLossParams& p [[buffer(8)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (b >= p.batch) return;

    const uint t_len = min(input_lengths[b], p.max_t);
    const uint u_len = min(target_lengths[b], p.max_u);
    if (t_len == 0u) {
        if (tid == 0u) losses[b] = (u_len == 0u) ? 0.0f : INFINITY;
        return;
    }

    const ulong off_base = ulong(b) * p.max_t;
    const ulong tgt_base = ulong(b) * p.max_u;
    const ulong tok_b_base = ulong(b) * p.max_t * p.s_range * p.vocab;
    const ulong dur_b_base = ulong(b) * p.max_t * p.s_range * p.num_durations;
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
            const uint off_t = offsets[off_base + t];
            if (u < off_t || u >= off_t + sr) continue;
            const uint s = u - off_t;
            const ulong ci = tok_b_base + ulong(t * sr + s) * vocab;

            if (t == 0u && u == 0u) {
                grad_token_logits[ci + 1u] = 0.0f;
                continue;
            }

            float acc = SEQ_NEG_INF;
            if (nd == 0u) {
                if (t >= 1u) {
                    const uint po = offsets[off_base + (t - 1u)];
                    if (u >= po && u < po + sr) {
                        const uint ps = u - po;
                        const ulong pci = tok_b_base + ulong((t - 1u) * sr + ps) * vocab;
                        const float a = grad_token_logits[pci + 1u];
                        if (a > SEQ_NEG_INF_THRESH) {
                            const float lp = token_logits[pci + p.blank] - grad_token_logits[pci] - sigma;
                            acc = seq_log_add_exp(acc, a + lp);
                        }
                    }
                }
                if (u >= 1u && s >= 1u) {
                    const uint y = targets[tgt_base + (u - 1u)];
                    if (y < vocab) {
                        const ulong pci = tok_b_base + ulong(t * sr + (s - 1u)) * vocab;
                        const float a = grad_token_logits[pci + 1u];
                        if (a > SEQ_NEG_INF_THRESH) {
                            const float lp = token_logits[pci + y] - grad_token_logits[pci] - sigma;
                            acc = seq_log_add_exp(acc, a + emit_scale * lp);
                        }
                    }
                }
            } else {
                for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                    const uint d = p.durations[d_idx];
                    if (d >= 1u && t >= d) {
                        const uint pt = t - d;
                        const uint po = offsets[off_base + pt];
                        if (u >= po && u < po + sr) {
                            const uint ps = u - po;
                            const ulong pci = tok_b_base + ulong(pt * sr + ps) * vocab;
                            const float a = grad_token_logits[pci + 1u];
                            if (a > SEQ_NEG_INF_THRESH) {
                                const float lp_tok = token_logits[pci + p.blank] - grad_token_logits[pci] - sigma;
                                const float lp_dur = grad_dur_logits[dur_b_base + ulong(pt * sr + ps) * nd + d_idx];
                                acc = seq_log_add_exp(acc, a + lp_tok + lp_dur);
                            }
                        }
                    }
                    if (u >= 1u && t >= d) {
                        const uint pt = t - d;
                        const uint pu = u - 1u;
                        const uint po = offsets[off_base + pt];
                        if (pu >= po && pu < po + sr) {
                            const uint y = targets[tgt_base + pu];
                            if (y < vocab) {
                                const uint ps = pu - po;
                                const ulong pci = tok_b_base + ulong(pt * sr + ps) * vocab;
                                const float a = grad_token_logits[pci + 1u];
                                if (a > SEQ_NEG_INF_THRESH) {
                                    const float lp_tok = token_logits[pci + y] - grad_token_logits[pci] - sigma;
                                    const float lp_dur = grad_dur_logits[dur_b_base + ulong(pt * sr + ps) * nd + d_idx];
                                    acc = seq_log_add_exp(acc, a + emit_scale * (lp_tok + lp_dur));
                                }
                            }
                        }
                    }
                }
            }
            grad_token_logits[ci + 1u] = acc;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    if (tid == 0u) {
        float log_z = SEQ_NEG_INF;
        if (nd == 0u) {
            const uint pt = t_len - 1u;
            const uint po = offsets[off_base + pt];
            if (u_len >= po && u_len < po + sr) {
                const uint ps = u_len - po;
                const ulong pci = tok_b_base + ulong(pt * sr + ps) * vocab;
                const float a = grad_token_logits[pci + 1u];
                if (a > SEQ_NEG_INF_THRESH) {
                    const float lp = token_logits[pci + p.blank] - grad_token_logits[pci] - sigma;
                    log_z = a + lp;
                }
            }
        } else {
            for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                const uint d = p.durations[d_idx];
                if (d == 0u || t_len < d) continue;
                const uint pt = t_len - d;
                const uint po = offsets[off_base + pt];
                if (u_len >= po && u_len < po + sr) {
                    const uint ps = u_len - po;
                    const ulong pci = tok_b_base + ulong(pt * sr + ps) * vocab;
                    const float a = grad_token_logits[pci + 1u];
                    if (a > SEQ_NEG_INF_THRESH) {
                        const float lp_tok = token_logits[pci + p.blank] - grad_token_logits[pci] - sigma;
                        const float lp_dur = grad_dur_logits[dur_b_base + ulong(pt * sr + ps) * nd + d_idx];
                        log_z = seq_log_add_exp(log_z, a + lp_tok + lp_dur);
                    }
                }
                if (u_len >= 1u) {
                    const uint pu = u_len - 1u;
                    if (pu >= po && pu < po + sr) {
                        const uint y = targets[tgt_base + pu];
                        if (y < vocab) {
                            const uint ps = pu - po;
                            const ulong pci = tok_b_base + ulong(pt * sr + ps) * vocab;
                            const float a = grad_token_logits[pci + 1u];
                            if (a > SEQ_NEG_INF_THRESH) {
                                const float lp_tok = token_logits[pci + y] - grad_token_logits[pci] - sigma;
                                const float lp_dur = grad_dur_logits[dur_b_base + ulong(pt * sr + ps) * nd + d_idx];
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
// TDT / RNN-T Pass 3: Anti-diagonal wavefront backward DP (`k = T + U - 1` down to `0`)
// + `grad_dur_logits` + per-cell token blank/emit posteriors.
// ===========================================================================
kernel void tdt_beta_f32(
    device const float* token_logits [[buffer(0)]],
    device const uint* targets [[buffer(1)]],
    device const uint* input_lengths [[buffer(2)]],
    device const uint* target_lengths [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device const float* losses [[buffer(5)]],
    device float* grad_token_logits [[buffer(6)]],
    device float* grad_dur_logits [[buffer(7)]],
    constant TdtLossParams& p [[buffer(8)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (b >= p.batch) return;

    const uint t_len = min(input_lengths[b], p.max_t);
    const uint u_len = min(target_lengths[b], p.max_u);
    const float loss_b = losses[b];
    if (t_len == 0u || !isfinite(loss_b)) return;

    const float log_z = -loss_b;
    const ulong off_base = ulong(b) * p.max_t;
    const ulong tgt_base = ulong(b) * p.max_u;
    const ulong tok_b_base = ulong(b) * p.max_t * p.s_range * p.vocab;
    const ulong dur_b_base = ulong(b) * p.max_t * p.s_range * p.num_durations;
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
            const uint off_t = offsets[off_base + t];
            if (u < off_t || u >= off_t + sr) continue;
            const uint s = u - off_t;
            const ulong ci = tok_b_base + ulong(t * sr + s) * vocab;

            const float lse_tok = grad_token_logits[ci];
            const float alpha_val = grad_token_logits[ci + 1u];
            const float lp_blank = token_logits[ci + p.blank] - lse_tok - sigma;
            const uint y_raw = (u < u_len) ? targets[tgt_base + u] : vocab;
            const bool has_emit = (u < u_len) && (y_raw < vocab);
            const float lp_emit = has_emit ? (token_logits[ci + y_raw] - lse_tok - sigma) : SEQ_NEG_INF;

            float beta_val = SEQ_NEG_INF;
            float g_blank = 0.0f;
            float g_emit = 0.0f;

            if (nd == 0u) {
                float b_next_blank = SEQ_NEG_INF;
                if (t + 1u == t_len) {
                    if (u == u_len) b_next_blank = 0.0f;
                } else {
                    const uint no = offsets[off_base + (t + 1u)];
                    if (u >= no && u < no + sr) {
                        const ulong nci = tok_b_base + ulong((t + 1u) * sr + (u - no)) * vocab;
                        b_next_blank = grad_token_logits[nci + beta_slot];
                    }
                }
                if (b_next_blank > SEQ_NEG_INF_THRESH) {
                    const float w = lp_blank + b_next_blank;
                    beta_val = seq_log_add_exp(beta_val, w);
                    if (alpha_val > SEQ_NEG_INF_THRESH) {
                        g_blank += exp(alpha_val + w - log_z);
                    }
                }
                if (has_emit && (s + 1u) < sr) {
                    const ulong nci = tok_b_base + ulong(t * sr + (s + 1u)) * vocab;
                    const float b_next_emit = grad_token_logits[nci + beta_slot];
                    if (b_next_emit > SEQ_NEG_INF_THRESH) {
                        const float w = emit_scale * lp_emit + b_next_emit;
                        beta_val = seq_log_add_exp(beta_val, w);
                        if (alpha_val > SEQ_NEG_INF_THRESH) {
                            g_emit += emit_scale * exp(alpha_val + w - log_z);
                        }
                    }
                }
            } else {
                const ulong dci = dur_b_base + ulong(t * sr + s) * nd;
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
                            const uint no = offsets[off_base + (t + d)];
                            if (u >= no && u < no + sr) {
                                const ulong nci = tok_b_base + ulong((t + d) * sr + (u - no)) * vocab;
                                b_next = grad_token_logits[nci + beta_slot];
                            }
                        }
                        if (b_next > SEQ_NEG_INF_THRESH) {
                            const float w = lp_blank + lpd + b_next;
                            beta_val = seq_log_add_exp(beta_val, w);
                            if (alpha_val > SEQ_NEG_INF_THRESH) {
                                const float post = exp(alpha_val + w - log_z);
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
                            const uint no = offsets[off_base + (t + d)];
                            const uint nu = u + 1u;
                            if (nu >= no && nu < no + sr) {
                                const ulong nci = tok_b_base + ulong((t + d) * sr + (nu - no)) * vocab;
                                b_next = grad_token_logits[nci + beta_slot];
                            }
                        }
                        if (b_next > SEQ_NEG_INF_THRESH) {
                            const float w = emit_scale * (lp_emit + lpd) + b_next;
                            beta_val = seq_log_add_exp(beta_val, w);
                            if (alpha_val > SEQ_NEG_INF_THRESH) {
                                const float post = emit_scale * exp(alpha_val + w - log_z);
                                g_emit += post;
                                g_dur[d_idx] += post;
                            }
                        }
                    }
                }
                const float occ = g_blank + g_emit;
                for (uint d_idx = 0u; d_idx < nd; ++d_idx) {
                    grad_dur_logits[dci + d_idx] = occ * exp(lp_durs[d_idx]) - g_dur[d_idx];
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
                const float p0 = exp(token_logits[ci] - lse_tok);
                float g0 = occ * p0;
                if (p.blank == 0u) g0 -= g_blank;
                if (has_emit && y_raw == 0u) g0 -= g_emit;
                grad_token_logits[ci] = g0;
                grad_token_logits[ci + 1u] = beta_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ===========================================================================
// TDT / RNN-T Pass 4: Massively parallel coalesced token gradient writeback.
// ===========================================================================
kernel void tdt_grad_token_f32(
    device const float* token_logits [[buffer(0)]],
    device const uint* targets [[buffer(1)]],
    device const uint* input_lengths [[buffer(2)]],
    device const uint* target_lengths [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device const float* losses [[buffer(5)]],
    device float* grad_token_logits [[buffer(6)]],
    device float* grad_dur_logits [[buffer(7)]],
    constant TdtLossParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ts = p.max_t * p.s_range;
    const uint b = tg_id / ts;
    const uint rem = tg_id - b * ts;
    const uint t = rem / p.s_range;
    const uint s = rem - t * p.s_range;
    if (b >= p.batch) return;

    const uint t_len = min(input_lengths[b], p.max_t);
    const uint u_len = min(target_lengths[b], p.max_u);
    const uint off_t = offsets[ulong(b) * p.max_t + t];
    const uint u = off_t + s;
    if (t >= t_len || u > u_len) return;

    const ulong cell = ulong(tg_id);
    const ulong tok_base = cell * p.vocab;
    if (!isfinite(losses[b])) {
        for (uint v = tid; v < p.vocab; v += 256u) {
            grad_token_logits[tok_base + v] = 0.0f;
        }
        if (p.num_durations > 0u && tid < p.num_durations) {
            grad_dur_logits[cell * p.num_durations + tid] = 0.0f;
        }
        return;
    }

    const uint y_raw = (u < u_len) ? targets[ulong(b) * p.max_u + u] : p.vocab;
    const bool has_emit = (u < u_len) && (y_raw < p.vocab);

    if (p.vocab >= 4u) {
        const float lse_tok = grad_token_logits[tok_base];
        const float g_blank = grad_token_logits[tok_base + 1u];
        const float g_emit = grad_token_logits[tok_base + 3u];
        threadgroup_barrier(mem_flags::mem_device);

        const float occ = g_blank + g_emit;
        for (uint v = tid; v < p.vocab; v += 256u) {
            float g = occ * exp(token_logits[tok_base + v] - lse_tok);
            if (v == p.blank) g -= g_blank;
            if (has_emit && v == y_raw) g -= g_emit;
            grad_token_logits[tok_base + v] = g;
        }
    } else if (p.vocab == 3u) {
        if (tid == 0u) {
            const float g_blank = grad_token_logits[tok_base];
            const float g_emit = grad_token_logits[tok_base + 1u];
            const float occ = g_blank + g_emit;
            const float z0 = token_logits[tok_base];
            const float z1 = token_logits[tok_base + 1u];
            const float z2 = token_logits[tok_base + 2u];
            const float m = fmax(fmax(z0, z1), z2);
            const float lse_tok = m + log(exp(z0 - m) + exp(z1 - m) + exp(z2 - m));
            for (uint v = 0u; v < 3u; ++v) {
                float g = occ * exp(token_logits[tok_base + v] - lse_tok);
                if (v == p.blank) g -= g_blank;
                if (has_emit && v == y_raw) g -= g_emit;
                grad_token_logits[tok_base + v] = g;
            }
        }
    } else {
        if (tid == 0u) {
            grad_token_logits[tok_base + 1u] = -grad_token_logits[tok_base];
        }
    }
}
