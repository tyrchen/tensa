// Shared backend-generic Kimi Delta Attention (KDA) & Bidirectional KDA (BiKDA) Metal kernels
// for `tensa-ops` (`clade:RFC-175`, `clade:DES-598`).
//
// Implements:
//   1. `kda_conv_qkv_bf16`       — causal (+ optional right) depthwise conv1d + SiLU + Q/K L2-norm
//                                   + conv history update / verify snapshots
//   2. `kda_recurrent_step_f32`  — register-resident FP32 channel-wise decay delta recurrence
//                                   with optional BiKDA reverse preview scan & verify snapshots
//   3. `kda_gated_rmsnorm_bf16`  — fused RMSNorm(head_dim) * sigmoid(g) * weight
//   4. `kda_commit_snapshot_f32` — GPU-side atomic state + conv-history commit for Self-Spec verify

#include "tensa_bf16_compat.h"

struct KdaConvParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint kernel_size;    // typically 4 (history_len = kernel_size - 1 = 3)
    uint preview_bidir;  // 1: add right conv1d (size = kernel_size - 1)
    uint update_history; // 1: overwrite ConvHistory with final window
    uint save_snapshots; // 1: write per-step conv history snapshots
    float eps;           // 1e-6 for Q/K L2-norm
};

struct KdaRecurrentParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint preview_bidir;  // 1: run forward scan (non-mutating) + strictly reverse read-before-write scan
    uint update_state;   // 1: write final FP32 state back to State
    uint save_snapshots; // 1: write post-step state snapshot [t, H, D, D]
    float lower_bound;   // -5.0 for LLaDA3 KDA
    uint pad0;
};

struct KdaGatedNormParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    float eps;
};

struct KdaCommitParams {
    uint state_elems;    // H * D * D
    uint hist_elems;     // 3 * (K - 1) * H * D
    uint commit_index;   // accepted token count (0..W-1)
    uint pad0;
};

struct KdaSplitQkvfgParams {
    uint num_tokens;
    uint width;
    uint pad0;
    uint pad1;
};

// ============================================================================
// 1. Fused Causal/Bidir Depthwise Conv1d + SiLU + Q/K L2-Norm
//    Grid: (n_heads, num_tokens, 3), TG: (32, 1, 1)  (stream 0=Q, 1=K, 2=V)
//    Supports head_dim <= 128 (up to 4 elements per lane).
// ============================================================================
kernel void kda_conv_qkv_bf16(
    const device bf16_t* RawQkv [[buffer(0)]],      // [3, T, H*D]
    const device bf16_t* ConvHistIn [[buffer(1)]],  // [3, K-1, H*D]
    const device float* ConvW [[buffer(2)]],        // [3, H*D, K]
    const device float* ConvRightW [[buffer(3)]],   // [3, H*D, K-1] (unused if preview_bidir==0)
    device float* QOut [[buffer(4)]],               // [T, H, D]
    device float* KOut [[buffer(5)]],               // [T, H, D]
    device float* VOut [[buffer(6)]],               // [T, H, D]
    device bf16_t* ConvHistOut [[buffer(7)]],       // [3, K-1, H*D]
    device bf16_t* HistSnaps [[buffer(8)]],         // [T, 3, K-1, H*D] (unused if save_snapshots==0)
    constant KdaConvParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint stream = tgid.z;
    if (h >= p.n_heads || t >= p.num_tokens || stream >= 3u || p.head_dim > 128u) return;

    uint width = p.n_heads * p.head_dim;
    uint k_sz = p.kernel_size;
    uint hist_len = k_sz - 1u;
    uint per_lane = (p.head_dim + 31u) >> 5u; // <= 4

    ulong raw_stream_off = ulong(stream) * p.num_tokens * width;
    ulong hist_stream_off = ulong(stream) * hist_len * width;
    ulong cw_stream_off = ulong(stream) * width * k_sz;
    ulong crw_stream_off = ulong(stream) * width * hist_len;

    float vals[4];
    float sq_sum = 0.0f;

    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) {
            uint ch = h * p.head_dim + d;
            float acc = 0.0f;
            // Causal window over [ConvHistIn, RawQkv]: index (t + j) in concatenated history
            for (uint j = 0u; j < k_sz; ++j) {
                uint hpos = t + j;
                float x;
                if (hpos < hist_len) {
                    x = bf16_to_f32(ConvHistIn[hist_stream_off + ulong(hpos) * width + ch]);
                } else {
                    uint rt = hpos - hist_len;
                    x = bf16_to_f32(RawQkv[raw_stream_off + ulong(rt) * width + ch]);
                }
                acc = fma(x, ConvW[cw_stream_off + ulong(ch) * k_sz + j], acc);
            }
            if (p.preview_bidir != 0u) {
                // Strictly future tokens: raw[t + 1 + j], zero-padded beyond T
                for (uint j = 0u; j < hist_len; ++j) {
                    uint rt = t + 1u + j;
                    if (rt < p.num_tokens) {
                        float x = bf16_to_f32(RawQkv[raw_stream_off + ulong(rt) * width + ch]);
                        acc = fma(x, ConvRightW[crw_stream_off + ulong(ch) * hist_len + j], acc);
                    }
                }
            }
            // SiLU + BF16 round-trip matching upstream `F.silu(values).to(x.dtype).float()`
            float s = (acc >= -80.0f) ? (acc / (1.0f + exp(-acc))) : 0.0f;
            float qval = bf16_to_f32(f32_to_bf16(s));
            vals[i] = qval;
            sq_sum = fma(qval, qval, sq_sum);

            // Save conv history snapshots or final history
            if (p.save_snapshots != 0u) {
                ulong snap_base = (ulong(t) * 3u + stream) * hist_len * width;
                for (uint j = 0u; j < hist_len; ++j) {
                    uint hpos = t + 1u + j;
                    bf16_t hv = (hpos < hist_len)
                        ? ConvHistIn[hist_stream_off + ulong(hpos) * width + ch]
                        : RawQkv[raw_stream_off + ulong(hpos - hist_len) * width + ch];
                    HistSnaps[snap_base + ulong(j) * width + ch] = hv;
                }
            }
            if (p.update_history != 0u && t == p.num_tokens - 1u) {
                for (uint j = 0u; j < hist_len; ++j) {
                    uint hpos = t + 1u + j;
                    bf16_t hv = (hpos < hist_len)
                        ? ConvHistIn[hist_stream_off + ulong(hpos) * width + ch]
                        : RawQkv[raw_stream_off + ulong(hpos - hist_len) * width + ch];
                    ConvHistOut[hist_stream_off + ulong(j) * width + ch] = hv;
                }
            }
        } else {
            vals[i] = 0.0f;
        }
    }

    float norm_scale = 1.0f;
    if (stream == 0u) {
        float tot = simd_sum(sq_sum);
        norm_scale = rsqrt(tot + p.eps) * rsqrt(float(p.head_dim));
    } else if (stream == 1u) {
        float tot = simd_sum(sq_sum);
        norm_scale = rsqrt(tot + p.eps);
    }

    device float* dst = (stream == 0u) ? QOut : ((stream == 1u) ? KOut : VOut);
    ulong out_off = (ulong(t) * p.n_heads + h) * p.head_dim;
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) {
            dst[out_off + d] = vals[i] * norm_scale;
        }
    }
}

// ============================================================================
// 2. Register-Resident FP32 Channel-Wise Decay KDA + Optional BiKDA Reverse Preview
//    Grid: (n_heads, ceil(head_dim / 4), 1), TG: (32, 1, 1)
//    Each warp owns (head h, 4 value columns dv0..dv3); each lane owns 4 key rows dk0..dk3.
//    State S[h, dk, dv] stays 100% in 16 FP32 registers across all T steps!
// ============================================================================
kernel void kda_recurrent_step_f32(
    const device float* Q [[buffer(0)]],         // [T, H, D]
    const device float* K [[buffer(1)]],         // [T, H, D]
    const device float* V [[buffer(2)]],         // [T, H, D]
    const device bf16_t* FLogits [[buffer(3)]],  // [T, H, D]
    const device bf16_t* BLogits [[buffer(4)]],  // [T, H]
    const device float* ALog [[buffer(5)]],      // [H]
    const device float* DtBias [[buffer(6)]],    // [H, D]
    device float* State [[buffer(7)]],           // [H, D, D] (row=dk, col=dv)
    device bf16_t* Out [[buffer(8)]],            // [T, H, D]
    device float* StateSnaps [[buffer(9)]],      // [T, H, D, D] (optional)
    constant KdaRecurrentParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint dv_base = tgid.y * 4u;
    if (h >= p.n_heads || dv_base >= p.head_dim || p.head_dim > 128u) return;

    uint hd = p.head_dim;
    uint per_lane = (hd + 31u) >> 5u; // <= 4
    ulong state_h_off = ulong(h) * hd * hd;

    float s[4][4];
    for (uint r = 0u; r < 4u; ++r) {
        uint dk = lane + r * 32u;
        for (uint c = 0u; c < 4u; ++c) {
            uint dv = dv_base + c;
            s[r][c] = (dk < hd && dv < hd) ? State[state_h_off + ulong(dk) * hd + dv] : 0.0f;
        }
    }

    float a_exp = exp(ALog[h]);
    float dt_b[4];
    for (uint r = 0u; r < per_lane; ++r) {
        uint dk = lane + r * 32u;
        dt_b[r] = (dk < hd) ? DtBias[ulong(h) * hd + dk] : 0.0f;
    }

    // Store forward outputs in threadgroup SRAM (512 B total, lane 0 only) to avoid 128-reg/lane spill.
    threadgroup float fwd_o[32][4];
    bool use_local_o = (p.preview_bidir != 0u && p.num_tokens <= 32u);

    for (uint t = 0u; t < p.num_tokens; ++t) {
        ulong th_off = (ulong(t) * p.n_heads + h) * hd;
        float beta = 1.0f / (1.0f + exp(-bf16_to_f32(BLogits[ulong(t) * p.n_heads + h])));

        float kv[4];
        float qv[4];
        float pred[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint r = 0u; r < per_lane; ++r) {
            uint dk = lane + r * 32u;
            if (dk < hd) {
                kv[r] = K[th_off + dk];
                qv[r] = Q[th_off + dk];
                float fl = bf16_to_f32(FLogits[th_off + dk]) + dt_b[r];
                float gate = 1.0f / (1.0f + exp(-(a_exp * fl)));
                float decay = exp(p.lower_bound * gate);
                for (uint c = 0u; c < 4u; ++c) {
                    s[r][c] *= decay;
                    pred[c] = fma(kv[r], s[r][c], pred[c]);
                }
            } else {
                kv[r] = 0.0f;
                qv[r] = 0.0f;
            }
        }

        float out_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = 0u; c < 4u; ++c) {
            uint dv = dv_base + c;
            float p_sum = simd_sum(pred[c]);
            float v_val = (dv < hd) ? V[th_off + dv] : 0.0f;
            float delta = (v_val - p_sum) * beta;
            float o_part = 0.0f;
            for (uint r = 0u; r < per_lane; ++r) {
                s[r][c] = fma(kv[r], delta, s[r][c]);
                o_part = fma(qv[r], s[r][c], o_part);
            }
            out_c[c] = simd_sum(o_part);
        }

        if (lane == 0u) {
            if (use_local_o) {
                for (uint c = 0u; c < 4u; ++c) fwd_o[t][c] = out_c[c];
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    uint dv = dv_base + c;
                    if (dv < hd) Out[th_off + dv] = f32_to_bf16(out_c[c]);
                }
            }
        }

        if (p.save_snapshots != 0u) {
            ulong snap_off = (ulong(t) * p.n_heads + h) * hd * hd;
            for (uint r = 0u; r < per_lane; ++r) {
                uint dk = lane + r * 32u;
                if (dk < hd) {
                    for (uint c = 0u; c < 4u; ++c) {
                        uint dv = dv_base + c;
                        if (dv < hd) StateSnaps[snap_off + ulong(dk) * hd + dv] = s[r][c];
                    }
                }
            }
        }
    }

    if (p.update_state != 0u) {
        for (uint r = 0u; r < per_lane; ++r) {
            uint dk = lane + r * 32u;
            if (dk < hd) {
                for (uint c = 0u; c < 4u; ++c) {
                    uint dv = dv_base + c;
                    if (dv < hd) State[state_h_off + ulong(dk) * hd + dv] = s[r][c];
                }
            }
        }
    }

    // BiKDA strictly-future reverse scan for Self-Spec preview (read BEFORE write!)
    if (p.preview_bidir != 0u) {
        for (uint r = 0u; r < 4u; ++r) {
            for (uint c = 0u; c < 4u; ++c) s[r][c] = 0.0f;
        }
        for (int ti = int(p.num_tokens) - 1; ti >= 0; --ti) {
            uint t = uint(ti);
            ulong th_off = (ulong(t) * p.n_heads + h) * hd;
            float beta = 1.0f / (1.0f + exp(-bf16_to_f32(BLogits[ulong(t) * p.n_heads + h])));

            float kv[4];
            float qv[4];
            float rev_read[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint r = 0u; r < per_lane; ++r) {
                uint dk = lane + r * 32u;
                if (dk < hd) {
                    kv[r] = K[th_off + dk];
                    qv[r] = Q[th_off + dk];
                    for (uint c = 0u; c < 4u; ++c) {
                        rev_read[c] = fma(qv[r], s[r][c], rev_read[c]);
                    }
                } else {
                    kv[r] = 0.0f;
                    qv[r] = 0.0f;
                }
            }

            float rev_o[4];
            for (uint c = 0u; c < 4u; ++c) rev_o[c] = simd_sum(rev_read[c]);

            if (lane == 0u) {
                for (uint c = 0u; c < 4u; ++c) {
                    uint dv = dv_base + c;
                    if (dv < hd) {
                        float base_val = use_local_o ? fwd_o[t][c] : bf16_to_f32(Out[th_off + dv]);
                        Out[th_off + dv] = f32_to_bf16(base_val + rev_o[c]);
                    }
                }
            }

            float pred[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint r = 0u; r < per_lane; ++r) {
                uint dk = lane + r * 32u;
                if (dk < hd) {
                    float fl = bf16_to_f32(FLogits[th_off + dk]) + dt_b[r];
                    float gate = 1.0f / (1.0f + exp(-(a_exp * fl)));
                    float decay = exp(p.lower_bound * gate);
                    for (uint c = 0u; c < 4u; ++c) {
                        s[r][c] *= decay;
                        pred[c] = fma(kv[r], s[r][c], pred[c]);
                    }
                }
            }
            for (uint c = 0u; c < 4u; ++c) {
                uint dv = dv_base + c;
                float p_sum = simd_sum(pred[c]);
                float v_val = (dv < hd) ? V[th_off + dv] : 0.0f;
                float delta = (v_val - p_sum) * beta;
                for (uint r = 0u; r < per_lane; ++r) {
                    s[r][c] = fma(kv[r], delta, s[r][c]);
                }
            }
        }
    }
}

// ============================================================================
// 3. Fused Gated RMSNorm: RMSNorm(X, eps) * sigmoid(G) * Weight
//    Grid: (n_heads, num_tokens, 1), TG: (32, 1, 1)
// ============================================================================
kernel void kda_gated_rmsnorm_bf16(
    const device bf16_t* X [[buffer(0)]],      // [T, H, D]
    const device bf16_t* Gate [[buffer(1)]],   // [T, H, D]
    const device bf16_t* Weight [[buffer(2)]], // [D]
    device bf16_t* Out [[buffer(3)]],          // [T, H, D]
    constant KdaGatedNormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens || p.head_dim > 128u) return;

    uint hd = p.head_dim;
    uint per_lane = (hd + 31u) >> 5u;
    ulong off = (ulong(t) * p.n_heads + h) * hd;

    float xv[4];
    float sq = 0.0f;
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) {
            float v = bf16_to_f32(X[off + d]);
            xv[i] = v;
            sq = fma(v, v, sq);
        } else {
            xv[i] = 0.0f;
        }
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(hd) + p.eps);
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) {
            float g = bf16_to_f32(Gate[off + d]);
            float sg = 1.0f / (1.0f + exp(-g));
            float w = bf16_to_f32(Weight[d]);
            Out[off + d] = f32_to_bf16(xv[i] * inv_rms * sg * w);
        }
    }
}

// ============================================================================
// 4. Atomic GPU Snapshot Commit for Self-Spec Verify
//    Grid: (ceil(max(state_elems, hist_elems) / 256), 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void kda_commit_snapshot_f32(
    const device float* StateSnaps [[buffer(0)]],
    const device bf16_t* HistSnaps [[buffer(1)]],
    device float* StateDst [[buffer(2)]],
    device bf16_t* HistDst [[buffer(3)]],
    constant KdaCommitParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.state_elems) {
        StateDst[gid] = StateSnaps[ulong(p.commit_index) * p.state_elems + gid];
    }
    if (gid < p.hist_elems) {
        HistDst[gid] = HistSnaps[ulong(p.commit_index) * p.hist_elems + gid];
    }
}

// ============================================================================
// 5. Fused 5-Way KDA QKVFG Split: [T, 5 * W] -> QKV[3, T, W], F[T, W], G[T, W]
//    Grid: (ceil(W / 64), T, 5), TG: (64, 1, 1)
// ============================================================================
kernel void kda_split_qkvfg_bf16(
    const device bf16_t* Src [[buffer(0)]],
    device bf16_t* QkvOut [[buffer(1)]],
    device bf16_t* FOut [[buffer(2)]],
    device bf16_t* GOut [[buffer(3)]],
    constant KdaSplitQkvfgParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    uint w = tgid.x * 64u + lid;
    uint t = tgid.y;
    uint s = tgid.z;
    if (w >= p.width || t >= p.num_tokens || s >= 5u) return;

    bf16_t val = Src[(ulong(t) * 5u + s) * p.width + w];
    if (s < 3u) {
        QkvOut[(ulong(s) * p.num_tokens + t) * p.width + w] = val;
    } else if (s == 3u) {
        FOut[ulong(t) * p.width + w] = val;
    } else {
        GOut[ulong(t) * p.width + w] = val;
    }
}
