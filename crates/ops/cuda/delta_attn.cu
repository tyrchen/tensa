// Shared backend-generic Kimi Delta Attention (KDA) & Bidirectional KDA (BiKDA) CUDA kernels
// for `tensa-ops` (`clade:RFC-175`, `clade:DES-598`).

struct KdaConvParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint kernel_size;
    uint preview_bidir;
    uint update_history;
    uint save_snapshots;
    float eps;
};

struct KdaRecurrentParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint preview_bidir;
    uint update_state;
    uint save_snapshots;
    float lower_bound;
    uint pad0;
};

struct KdaGatedNormParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    float eps;
};

struct KdaCommitParams {
    uint state_elems;
    uint hist_elems;
    uint commit_index;
    uint pad0;
};

struct KdaSplitQkvfgParams {
    uint num_tokens;
    uint width;
    uint pad0;
    uint pad1;
};

TENSA_KERNEL kda_conv_qkv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* RawQkv,
    const bf16_t* ConvHistIn,
    const float* ConvW,
    const float* ConvRightW,
    float* QOut,
    float* KOut,
    float* VOut,
    bf16_t* ConvHistOut,
    bf16_t* HistSnaps,
    KdaConvParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint t = tgid.y;
    uint stream = tgid.z;
    if (h >= p.n_heads || t >= p.num_tokens || stream >= 3u || p.head_dim > 128u) return;

    uint width = p.n_heads * p.head_dim;
    uint k_sz = p.kernel_size;
    uint hist_len = k_sz - 1u;
    uint per_lane = (p.head_dim + 31u) >> 5u;

    ulong raw_stream_off = static_cast<ulong>(stream) * p.num_tokens * width;
    ulong hist_stream_off = static_cast<ulong>(stream) * hist_len * width;
    ulong cw_stream_off = static_cast<ulong>(stream) * width * k_sz;
    ulong crw_stream_off = static_cast<ulong>(stream) * width * hist_len;

    float vals[4];
    float sq_sum = 0.0f;

    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) {
            uint ch = h * p.head_dim + d;
            float acc = 0.0f;
            for (uint j = 0u; j < k_sz; ++j) {
                uint hpos = t + j;
                float x;
                if (hpos < hist_len) {
                    x = bf16_to_f32(ConvHistIn[hist_stream_off + static_cast<ulong>(hpos) * width + ch]);
                } else {
                    uint rt = hpos - hist_len;
                    x = bf16_to_f32(RawQkv[raw_stream_off + static_cast<ulong>(rt) * width + ch]);
                }
                acc = fmaf(x, ConvW[cw_stream_off + static_cast<ulong>(ch) * k_sz + j], acc);
            }
            if (p.preview_bidir != 0u) {
                for (uint j = 0u; j < hist_len; ++j) {
                    uint rt = t + 1u + j;
                    if (rt < p.num_tokens) {
                        float x = bf16_to_f32(RawQkv[raw_stream_off + static_cast<ulong>(rt) * width + ch]);
                        acc = fmaf(x, ConvRightW[crw_stream_off + static_cast<ulong>(ch) * hist_len + j], acc);
                    }
                }
            }
            float s = tensa_silu_f32(acc);
            float qval = bf16_to_f32(f32_to_bf16(s));
            vals[i] = qval;
            sq_sum = fmaf(qval, qval, sq_sum);

            if (p.save_snapshots != 0u) {
                ulong snap_base = (static_cast<ulong>(t) * 3u + stream) * hist_len * width;
                for (uint j = 0u; j < hist_len; ++j) {
                    uint hpos = t + 1u + j;
                    bf16_t hv = (hpos < hist_len)
                        ? ConvHistIn[hist_stream_off + static_cast<ulong>(hpos) * width + ch]
                        : RawQkv[raw_stream_off + static_cast<ulong>(hpos - hist_len) * width + ch];
                    HistSnaps[snap_base + static_cast<ulong>(j) * width + ch] = hv;
                }
            }
            if (p.update_history != 0u && t == p.num_tokens - 1u) {
                for (uint j = 0u; j < hist_len; ++j) {
                    uint hpos = t + 1u + j;
                    bf16_t hv = (hpos < hist_len)
                        ? ConvHistIn[hist_stream_off + static_cast<ulong>(hpos) * width + ch]
                        : RawQkv[raw_stream_off + static_cast<ulong>(hpos - hist_len) * width + ch];
                    ConvHistOut[hist_stream_off + static_cast<ulong>(j) * width + ch] = hv;
                }
            }
        } else {
            vals[i] = 0.0f;
        }
    }

    float norm_scale = 1.0f;
    if (stream == 0u) {
        float tot = simd_sum(sq_sum);
        norm_scale = rsqrtf(tot + p.eps) * rsqrtf(static_cast<float>(p.head_dim));
    } else if (stream == 1u) {
        float tot = simd_sum(sq_sum);
        norm_scale = rsqrtf(tot + p.eps);
    }

    float* dst = (stream == 0u) ? QOut : ((stream == 1u) ? KOut : VOut);
    ulong out_off = (static_cast<ulong>(t) * p.n_heads + h) * p.head_dim;
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) dst[out_off + d] = vals[i] * norm_scale;
    }
}

TENSA_KERNEL kda_recurrent_step_f32(
    TENSA_GRID_PARAM,
    const float* Q,
    const float* K,
    const float* V,
    const bf16_t* FLogits,
    const bf16_t* BLogits,
    const float* ALog,
    const float* DtBias,
    float* State,
    bf16_t* Out,
    float* StateSnaps,
    KdaRecurrentParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint dv_base = tgid.y * 4u;
    if (h >= p.n_heads || dv_base >= p.head_dim || p.head_dim > 128u) return;

    uint hd = p.head_dim;
    uint per_lane = (hd + 31u) >> 5u;
    ulong state_h_off = static_cast<ulong>(h) * hd * hd;

    float s[4][4];
    for (uint r = 0u; r < 4u; ++r) {
        uint dk = lane + r * 32u;
        for (uint c = 0u; c < 4u; ++c) {
            uint dv = dv_base + c;
            s[r][c] = (dk < hd && dv < hd) ? State[state_h_off + static_cast<ulong>(dk) * hd + dv] : 0.0f;
        }
    }

    float a_exp = expf(ALog[h]);
    float dt_b[4];
    for (uint r = 0u; r < per_lane; ++r) {
        uint dk = lane + r * 32u;
        dt_b[r] = (dk < hd) ? DtBias[static_cast<ulong>(h) * hd + dk] : 0.0f;
    }

    __shared__ float fwd_o[32][4];
    bool use_local_o = (p.preview_bidir != 0u && p.num_tokens <= 32u);

    for (uint t = 0u; t < p.num_tokens; ++t) {
        ulong th_off = (static_cast<ulong>(t) * p.n_heads + h) * hd;
        float beta = tensa_sigmoid_f32(bf16_to_f32(BLogits[static_cast<ulong>(t) * p.n_heads + h]));

        float kv[4];
        float qv[4];
        float pred[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint r = 0u; r < per_lane; ++r) {
            uint dk = lane + r * 32u;
            if (dk < hd) {
                kv[r] = K[th_off + dk];
                qv[r] = Q[th_off + dk];
                float fl = bf16_to_f32(FLogits[th_off + dk]) + dt_b[r];
                float gate = tensa_sigmoid_f32(a_exp * fl);
                float decay = expf(p.lower_bound * gate);
                for (uint c = 0u; c < 4u; ++c) {
                    s[r][c] *= decay;
                    pred[c] = fmaf(kv[r], s[r][c], pred[c]);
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
                s[r][c] = fmaf(kv[r], delta, s[r][c]);
                o_part = fmaf(qv[r], s[r][c], o_part);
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
            ulong snap_off = (static_cast<ulong>(t) * p.n_heads + h) * hd * hd;
            for (uint r = 0u; r < per_lane; ++r) {
                uint dk = lane + r * 32u;
                if (dk < hd) {
                    for (uint c = 0u; c < 4u; ++c) {
                        uint dv = dv_base + c;
                        if (dv < hd) StateSnaps[snap_off + static_cast<ulong>(dk) * hd + dv] = s[r][c];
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
                    if (dv < hd) State[state_h_off + static_cast<ulong>(dk) * hd + dv] = s[r][c];
                }
            }
        }
    }

    if (p.preview_bidir != 0u) {
        for (uint r = 0u; r < 4u; ++r) {
            for (uint c = 0u; c < 4u; ++c) s[r][c] = 0.0f;
        }
        for (int ti = static_cast<int>(p.num_tokens) - 1; ti >= 0; --ti) {
            uint t = static_cast<uint>(ti);
            ulong th_off = (static_cast<ulong>(t) * p.n_heads + h) * hd;
            float beta = tensa_sigmoid_f32(bf16_to_f32(BLogits[static_cast<ulong>(t) * p.n_heads + h]));

            float kv[4];
            float qv[4];
            float rev_read[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint r = 0u; r < per_lane; ++r) {
                uint dk = lane + r * 32u;
                if (dk < hd) {
                    kv[r] = K[th_off + dk];
                    qv[r] = Q[th_off + dk];
                    for (uint c = 0u; c < 4u; ++c) rev_read[c] = fmaf(qv[r], s[r][c], rev_read[c]);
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
                    float gate = tensa_sigmoid_f32(a_exp * fl);
                    float decay = expf(p.lower_bound * gate);
                    for (uint c = 0u; c < 4u; ++c) {
                        s[r][c] *= decay;
                        pred[c] = fmaf(kv[r], s[r][c], pred[c]);
                    }
                }
            }
            for (uint c = 0u; c < 4u; ++c) {
                uint dv = dv_base + c;
                float p_sum = simd_sum(pred[c]);
                float v_val = (dv < hd) ? V[th_off + dv] : 0.0f;
                float delta = (v_val - p_sum) * beta;
                for (uint r = 0u; r < per_lane; ++r) {
                    s[r][c] = fmaf(kv[r], delta, s[r][c]);
                }
            }
        }
    }
}

TENSA_KERNEL kda_gated_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Gate,
    const bf16_t* Weight,
    bf16_t* Out,
    KdaGatedNormParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens || p.head_dim > 128u) return;

    uint hd = p.head_dim;
    uint per_lane = (hd + 31u) >> 5u;
    ulong off = (static_cast<ulong>(t) * p.n_heads + h) * hd;

    float xv[4];
    float sq = 0.0f;
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) {
            float v = bf16_to_f32(X[off + d]);
            xv[i] = v;
            sq = fmaf(v, v, sq);
        } else {
            xv[i] = 0.0f;
        }
    }
    float inv_rms = rsqrtf(simd_sum(sq) / static_cast<float>(hd) + p.eps);
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) {
            float sg = tensa_sigmoid_f32(bf16_to_f32(Gate[off + d]));
            float w = bf16_to_f32(Weight[d]);
            Out[off + d] = f32_to_bf16(xv[i] * inv_rms * sg * w);
        }
    }
}

TENSA_KERNEL kda_commit_snapshot_f32(
    TENSA_GRID_PARAM,
    const float* StateSnaps,
    const bf16_t* HistSnaps,
    float* StateDst,
    bf16_t* HistDst,
    KdaCommitParams p
) {
    uint3 gid = thread_position_in_grid();
    uint idx = gid.x;
    if (idx < p.state_elems) {
        StateDst[idx] = StateSnaps[static_cast<ulong>(p.commit_index) * p.state_elems + idx];
    }
    if (idx < p.hist_elems) {
        HistDst[idx] = HistSnaps[static_cast<ulong>(p.commit_index) * p.hist_elems + idx];
    }
}

TENSA_KERNEL kda_split_qkvfg_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Src,
    bf16_t* QkvOut,
    bf16_t* FOut,
    bf16_t* GOut,
    KdaSplitQkvfgParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint w = tgid.x * 64u + threadIdx.x;
    uint t = tgid.y;
    uint s = tgid.z;
    if (w >= p.width || t >= p.num_tokens || s >= 5u) return;

    bf16_t val = Src[(static_cast<ulong>(t) * 5u + s) * p.width + w];
    if (s < 3u) {
        QkvOut[(static_cast<ulong>(s) * p.num_tokens + t) * p.width + w] = val;
    } else if (s == 3u) {
        FOut[static_cast<ulong>(t) * p.width + w] = val;
    } else {
        GOut[static_cast<ulong>(t) * p.width + w] = val;
    }
}
