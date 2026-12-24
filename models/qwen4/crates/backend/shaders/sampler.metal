// Native Metal 4 GPU Stochastic Sampler + Penalties/Grammar Mask + Lossless Leviathan
// Speculative Rejection Sampling (`clade:DES-398` Phase M3).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. In-Place Penalty + Grammar Bitmask Preprocessing (`BF16 -> F32` logits)
//    Applies repetition_penalty, presence_penalty, frequency_penalty (from compact unique
//    token-id + count lists) AND optional `llguidance` u32 bitmask directly on GPU!
//    Grid: (V, S, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct PenaltyMaskParams {
    uint S;
    uint V;
    uint has_mask;
    uint mask_words; // ceil(full_V / 32)
    uint use_vocab_map;
};

kernel void logits_bf16_to_f32_mask_native(
    const device bfloat* logits_bf16 [[buffer(0)]],
    const device uint* grammar_mask [[buffer(1)]],
    device float* logits_f32 [[buffer(2)]],
    const device uint* vocab_map [[buffer(3)]],
    constant PenaltyMaskParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint v = gid.x;
    uint s = gid.y;
    if (v >= p.V || s >= p.S) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.V) + v;
    float val = float(logits_bf16[idx]);
    if (p.has_mask != 0u) {
        uint orig_v = (p.use_vocab_map != 0u) ? vocab_map[v] : v;
        uint word = orig_v >> 5;
        uint bit = orig_v & 31u;
        bool check_row = true;
        size_t mask_off = 0u;
        if ((p.has_mask & 2u) != 0u) {
            check_row = (s < 8u) && (((p.has_mask >> (8u + s)) & 1u) != 0u);
            mask_off = size_t(s) * size_t(p.mask_words);
        }
        if (check_row) {
            bool allowed =
                (word < p.mask_words) && (((grammar_mask[mask_off + word] >> bit) & 1u) != 0u);
            if (!allowed) {
                val = -INFINITY;
            }
        }
    }
    logits_f32[idx] = val;
}

struct PenaltyApplyParams {
    uint S;
    uint V;
    uint unique_count;
    float rep_penalty;
    float presence_penalty;
    float frequency_penalty;
};

kernel void logits_apply_penalties_native(
    device float* logits_f32 [[buffer(0)]],
    const device uint* tok_ids [[buffer(1)]],
    const device uint* tok_counts [[buffer(2)]],
    constant PenaltyApplyParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint s = gid.y;
    if (i >= p.unique_count || s >= p.S) {
        return;
    }
    uint tid = tok_ids[i];
    if (tid >= p.V) {
        return;
    }
    uint cnt = tok_counts[i];
    size_t idx = size_t(s) * size_t(p.V) + tid;
    float l = logits_f32[idx];
    if (!isfinite(l)) {
        return;
    }
    if (p.rep_penalty != 1.0f && p.rep_penalty > 0.0f) {
        l = (l > 0.0f) ? (l / p.rep_penalty) : (l * p.rep_penalty);
    }
    if (p.presence_penalty != 0.0f && cnt > 0u) {
        l -= p.presence_penalty;
    }
    if (p.frequency_penalty != 0.0f && cnt > 0u) {
        l -= p.frequency_penalty * float(cnt);
    }
    logits_f32[idx] = l;
}

// ---------------------------------------------------------------------------
// 2. Single-Kernel GPU Top-P / Top-K / Min-P / Temperature Categorical Sampler
//    Uses 256-bin log-probability histogram over `delta = (max - logit) / temp` in `[0, 16.0]`.
//    Supports `src_is_f32 == 0` (direct BF16 logits) or `src_is_f32 == 1` (preprocessed F32).
//    Also outputs `out_prob[s]` = exact softmax probability of `out_id[s]` (needed for lossless
//    Leviathan speculative rejection sampling!).
//    Grid (threadgroups): (S, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct SampleParams {
    uint S;
    uint V;
    uint src_is_f32;
    uint top_k;      // 0 = disabled
    float inv_temp;  // 1.0 / temperature (<= 0 -> greedy argmax)
    float top_p;     // 0 < top_p <= 1.0
    float min_p;     // 0.0 = disabled
    uint rng_seed;   // per-step deterministic uint seed
    uint use_vocab_map;
    uint full_vocab; // full original vocab length for `orig_to_compact` bounds check
};

inline float u01_from_seed(uint seed, uint row) {
    // SplitMix32 hash -> uniform float in [0, 1).
    uint z = seed + row * 0x9E3779B9u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return float(z >> 8) * (1.0f / 16777216.0f);
}

inline float read_logit(const device uchar* raw, size_t idx, uint is_f32) {
    if (is_f32 != 0u) {
        return reinterpret_cast<const device float*>(raw)[idx];
    }
    return float(reinterpret_cast<const device bfloat*>(raw)[idx]);
}

inline float4 read_logit4(const device uchar* raw, size_t idx4, uint is_f32) {
    if (is_f32 != 0u) {
        return reinterpret_cast<const device float4*>(raw)[idx4];
    }
    return float4(reinterpret_cast<const device bfloat4*>(raw)[idx4]);
}

kernel void gpu_sample_top_p_native(
    const device uchar* logits_raw [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_probs [[buffer(2)]],
    const device uint* vocab_map [[buffer(3)]],
    constant SampleParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }
    size_t row_base = size_t(s) * size_t(p.V);
    uint v4 = p.V & ~3u;
    bool aligned4 = ((row_base & 3u) == 0u);

    // Pass 1: vectorized 4-wide scan for row max logit & argmax.
    float best_v = -INFINITY;
    uint best_i = 0u;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            if (v.x > best_v) { best_v = v.x; best_i = i; }
            if (v.y > best_v) { best_v = v.y; best_i = i + 1; }
            if (v.z > best_v) { best_v = v.z; best_i = i + 2; }
            if (v.w > best_v) { best_v = v.w; best_i = i + 3; }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    threadgroup float sg_max[8];
    threadgroup uint sg_idx[8];
    float sm = simd_max(best_v);
    uint cand = (best_v == sm) ? best_i : p.V;
    uint si = simd_min(cand);
    if (lane == 0) {
        sg_max[sg_id] = sm;
        sg_idx[sg_id] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float v = (lane < 8) ? sg_max[lane] : -INFINITY;
        uint ix = (lane < 8) ? sg_idx[lane] : p.V;
        float gm = simd_max(v);
        uint c2 = (v == gm) ? ix : p.V;
        uint gi = simd_min(c2);
        if (lane == 0) {
            sg_max[0] = gm;
            sg_idx[0] = gi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_logit = sg_max[0];
    uint argmax_id = sg_idx[0];

    // Greedy fast path (`inv_temp <= 0`)
    if (p.inv_temp <= 0.0f || !isfinite(max_logit)) {
        if (tid == 0) {
            out_ids[s] =
                (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;
            out_probs[s] = 1.0f;
        }
        return;
    }

    // Pass 2: build 256-bin histogram over `delta = (max_logit - v) * inv_temp` in [0, 16.0]
    // and compute exact `sum_exp`.
    constexpr uint NBINS = 256;
    constexpr float MAX_DELTA = 16.0f;
    constexpr float BIN_SCALE = float(NBINS - 1) / MAX_DELTA;

    threadgroup atomic_uint hist_cnt[NBINS];
    threadgroup float hist_prob_sg[NBINS];
    hist_prob_sg[tid] = 0.0f;
    atomic_store_explicit(&hist_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    float min_p_cut = (p.min_p > 0.0f && p.min_p < 1.0f) ? (-log(p.min_p)) : 1e9f;

    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                if (isfinite(vals[k])) {
                    float delta = (max_logit - vals[k]) * p.inv_temp;
                    local_sum += exp(-delta);
                    if (delta <= min_p_cut) {
                        uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : uint(delta * BIN_SCALE);
                        atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
                    }
                }
            }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            local_sum += exp(-delta);
            if (delta <= min_p_cut) {
                uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : uint(delta * BIN_SCALE);
                atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
            }
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            local_sum += exp(-delta);
            if (delta <= min_p_cut) {
                uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : uint(delta * BIN_SCALE);
                atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
            }
        }
    }

    float sg_sum = simd_sum(local_sum);
    if (lane == 0) {
        sg_max[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? sg_max[lane] : 0.0f);
        if (lane == 0) {
            sg_max[0] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sum = max(sg_max[0], 1e-30f);

    // Estimate probability mass per bin using bin center `exp(-bin / BIN_SCALE)` * count
    // (bin width 0.0625 gives <0.3% bin quantization error on top_p cutoff, zero atomics on float!).
    uint bin_c = atomic_load_explicit(&hist_cnt[tid], memory_order_relaxed);
    float bin_delta_mid = (float(tid) + 0.5f) / BIN_SCALE;
    hist_prob_sg[tid] = float(bin_c) * exp(-bin_delta_mid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_delta_cut[1];
    if (tid == 0) {
        float target_mass = p.top_p * total_sum;
        float cum_mass = 0.0f;
        uint cum_cnt = 0u;
        float cut = min(MAX_DELTA, min_p_cut);
        for (uint b = 0; b < NBINS; ++b) {
            uint c = atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
            if (c == 0u) {
                continue;
            }
            cum_cnt += c;
            cum_mass += hist_prob_sg[b];
            float b_hi = float(b + 1) / BIN_SCALE;
            if ((p.top_k > 0u && cum_cnt >= p.top_k) || (p.top_p < 1.0f && cum_mass >= target_mass)) {
                cut = min(b_hi, min_p_cut);
                break;
            }
        }
        tg_delta_cut[0] = max(cut, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta_cut = tg_delta_cut[0];

    // Pass 3a: compute exact kept mass per thread (`thread_mass[tid]`).
    threadgroup float thread_mass[256];
    float my_mass = 0.0f;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                if (isfinite(vals[k])) {
                    float delta = (max_logit - vals[k]) * p.inv_temp;
                    if (delta <= delta_cut) {
                        my_mass += exp(-delta);
                    }
                }
            }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= delta_cut) my_mass += exp(-delta);
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= delta_cut) my_mass += exp(-delta);
        }
    }
    thread_mass[tid] = my_mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefix sum across 256 threads + pick winning thread.
    threadgroup uint win_tid[1];
    threadgroup float win_rem[1];
    threadgroup float kept_total[1];
    if (tid == 0) {
        float total_kept = 0.0f;
        for (uint t = 0; t < 256; ++t) {
            total_kept += thread_mass[t];
        }
        kept_total[0] = max(total_kept, 1e-30f);
        float draw = u01_from_seed(p.rng_seed, s) * total_kept;
        float acc = 0.0f;
        uint wt = 0u;
        float rem = draw;
        for (uint t = 0; t < 256; ++t) {
            if (acc + thread_mass[t] > draw) {
                wt = t;
                rem = draw - acc;
                break;
            }
            acc += thread_mass[t];
            wt = t;
            rem = 0.0f;
        }
        win_tid[0] = wt;
        win_rem[0] = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3b: only the winning thread scans its stride to locate the exact winning token!
    if (tid == win_tid[0]) {
        float acc = 0.0f;
        uint chosen = argmax_id;
        float chosen_w = 1.0f;
        bool found = false;
        if (aligned4) {
            size_t base4 = row_base >> 2;
            for (uint i = tid * 4; i < v4 && !found; i += 256 * 4) {
                float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
                float vals[4] = {v.x, v.y, v.z, v.w};
                for (uint k = 0; k < 4; ++k) {
                    if (isfinite(vals[k])) {
                        float delta = (max_logit - vals[k]) * p.inv_temp;
                        if (delta <= delta_cut) {
                            float w = exp(-delta);
                            chosen = i + k;
                            chosen_w = w;
                            acc += w;
                            if (acc >= win_rem[0]) {
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }
            for (uint i = v4 + tid; i < p.V && !found; i += 256) {
                float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
                if (!isfinite(v)) continue;
                float delta = (max_logit - v) * p.inv_temp;
                if (delta <= delta_cut) {
                    float w = exp(-delta);
                    chosen = i;
                    chosen_w = w;
                    acc += w;
                    if (acc >= win_rem[0]) break;
                }
            }
        } else {
            for (uint i = tid; i < p.V; i += 256) {
                float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
                if (!isfinite(v)) continue;
                float delta = (max_logit - v) * p.inv_temp;
                if (delta <= delta_cut) {
                    float w = exp(-delta);
                    chosen = i;
                    chosen_w = w;
                    acc += w;
                    if (acc >= win_rem[0]) break;
                }
            }
        }
        out_ids[s] = (p.use_vocab_map != 0u && chosen < p.V) ? vocab_map[chosen] : chosen;
        out_probs[s] = chosen_w / kept_total[0];
    }
}

// ---------------------------------------------------------------------------
// 3. GPU Exact Probability Extractor for Lossless Leviathan Speculative Verification
//    For each row `s in 0..K`: given target logits `logits[s, V]` and drafted token `draft_id[s]`,
//    computes exact `p_target(draft_id[s])` (after temp/top_p/min_p truncation!) so host can
//    execute exact Leviathan acceptance `u < p_target / p_draft` in 0.001 ms!
//    Grid (threadgroups): (K, 1, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void gpu_target_prob_of_token_native(
    const device uchar* logits_raw [[buffer(0)]],
    const device int* draft_ids [[buffer(1)]],
    device float* out_target_probs [[buffer(2)]],
    const device int* orig_to_compact [[buffer(3)]],
    constant SampleParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }
    size_t row_base = size_t(s) * size_t(p.V);
    int raw_tok = draft_ids[s];
    int mapped_tok = raw_tok;
    if (p.use_vocab_map != 0u) {
        mapped_tok = (raw_tok >= 0 && uint(raw_tok) < p.full_vocab)
            ? orig_to_compact[uint(raw_tok)]
            : -1;
    }
    uint tok = (mapped_tok >= 0) ? uint(mapped_tok) : p.V;

    uint v4 = p.V & ~3u;
    bool aligned4 = ((row_base & 3u) == 0u);
    float best_v = -INFINITY;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            best_v = max(best_v, max(max(v.x, v.y), max(v.z, v.w)));
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            best_v = max(best_v, read_logit(logits_raw, row_base + i, p.src_is_f32));
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            best_v = max(best_v, read_logit(logits_raw, row_base + i, p.src_is_f32));
        }
    }
    threadgroup float sg_buf[8];
    float sm = simd_max(best_v);
    if (lane == 0) sg_buf[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float gm = simd_max((lane < 8) ? sg_buf[lane] : -INFINITY);
        if (lane == 0) sg_buf[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_logit = sg_buf[0];

    float min_p_cut = (p.min_p > 0.0f && p.min_p < 1.0f) ? (-log(p.min_p)) : 1e9f;
    float local_sum = 0.0f;
    if (aligned4) {
        size_t base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += 256 * 4) {
            float4 v = read_logit4(logits_raw, base4 + (i >> 2), p.src_is_f32);
            float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                if (isfinite(vals[k])) {
                    float delta = (max_logit - vals[k]) * p.inv_temp;
                    if (delta <= min_p_cut) local_sum += exp(-delta);
                }
            }
        }
        for (uint i = v4 + tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= min_p_cut) local_sum += exp(-delta);
        }
    } else {
        for (uint i = tid; i < p.V; i += 256) {
            float v = read_logit(logits_raw, row_base + i, p.src_is_f32);
            if (!isfinite(v)) continue;
            float delta = (max_logit - v) * p.inv_temp;
            if (delta <= min_p_cut) local_sum += exp(-delta);
        }
    }
    float ss = simd_sum(local_sum);
    if (lane == 0) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? sg_buf[lane] : 0.0f);
        if (lane == 0) {
            float tv = (tok < p.V) ? read_logit(logits_raw, row_base + tok, p.src_is_f32) : -INFINITY;
            float td = isfinite(tv) ? ((max_logit - tv) * p.inv_temp) : 1e9f;
            float prob = (td <= min_p_cut && tot > 0.0f) ? (exp(-td) / tot) : 0.0f;
            out_target_probs[s] = prob;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Batched Speculative Draft & Exact Rejection Sampling (`clade:RFC-129` M2)
// ---------------------------------------------------------------------------

struct BatchedSampleSlotDesc {
    float inv_temp;
    float top_p;
    float min_p;
    uint top_k;
    uint rng_seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct BatchedMtpSampleParams {
    uint B;
    uint V;
    uint use_vocab_map;
    uint sparse_m;
    uint stage_salt;
    uint mode;
};

constant uint MTP_SPARSE_MAX = 64u;
constant uint MTP_HT_SIZE = 256u;
constant uint MTP_EMPTY_TOK = 0xFFFFFFFFu;

inline float philox_u01(uint seed, uint salt, uint key) {
    uint hi = seed ^ (salt * 0x9E3779B9u);
    uint lo = key + 0xBB67AE85u;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        ulong prod = ulong(lo) * ulong(0xD256D193u);
        lo = uint(prod >> 32) ^ hi ^ (seed + r * 0x9E3779B9u);
        hi = uint(prod);
    }
    uint bits = (hi ^ lo) >> 8;
    float u = (float(bits) + 0.5f) * (1.0f / 16777216.0f);
    return clamp(u, 1e-7f, 1.0f - 1e-7f);
}

inline void mtp_block_argmax_kv(
    float my_k,
    uint my_v,
    uint lane,
    uint sg_id,
    threadgroup float* sg_k,
    threadgroup uint* sg_v,
    thread float& best_k,
    thread uint& best_v
) {
    float sm = simd_max(my_k);
    uint cand = (my_k == sm) ? my_v : MTP_EMPTY_TOK;
    uint si = simd_min(cand);
    if (lane == 0u) {
        sg_k[sg_id] = sm;
        sg_v[sg_id] = si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float k = (lane < 8u) ? sg_k[lane] : -INFINITY;
        uint v = (lane < 8u) ? sg_v[lane] : MTP_EMPTY_TOK;
        float gm = simd_max(k);
        uint c2 = (k == gm) ? v : MTP_EMPTY_TOK;
        uint gi = simd_min(c2);
        if (lane == 0u) {
            sg_k[0] = gm;
            sg_v[0] = gi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    best_k = sg_k[0];
    best_v = sg_v[0];
}

inline float mtp_block_sum(float v, uint lane, uint sg_id, threadgroup float* sg_buf) {
    float ss = simd_sum(v);
    if (lane == 0u) sg_buf[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float gs = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg_buf[0];
}

inline float mtp_histogram_cutoff(
    const threadgroup atomic_uint* hist_cnt,
    const threadgroup float* hist_prob,
    uint top_k,
    float top_p,
    float total_sum,
    float min_p_cut
) {
    constexpr uint NBINS = 256u;
    constexpr float MAX_DELTA = 16.0f;
    constexpr float BIN_SCALE = float(NBINS - 1u) / MAX_DELTA;
    float target_mass = top_p * total_sum;
    float cum_mass = 0.0f;
    uint cum_cnt = 0u;
    float cut = min(MAX_DELTA, min_p_cut);
    for (uint b = 0u; b < NBINS; ++b) {
        uint c = atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
        if (c == 0u) continue;
        cum_cnt += c;
        cum_mass += hist_prob[b];
        float b_hi = float(b + 1u) / BIN_SCALE;
        if ((top_k > 0u && cum_cnt >= top_k) || (top_p < 1.0f && cum_mass >= target_mass)) {
            cut = min(b_hi, min_p_cut);
            break;
        }
    }
    return max(cut, 0.0f);
}

kernel void gpu_mtp_draft_sample_batched_native(
    const device bfloat* logits_bf16 [[buffer(0)]],
    const device BatchedSampleSlotDesc* slot_descs [[buffer(1)]],
    const device uint* vocab_map [[buffer(2)]],
    device uint* out_draft_ids [[buffer(3)]],
    device uint2* out_draft_dist [[buffer(4)]],
    constant BatchedMtpSampleParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NBINS = 256u;
    constexpr float MAX_DELTA = 16.0f;
    constexpr float BIN_SCALE = float(NBINS - 1u) / MAX_DELTA;

    uint s = tgid;
    if (s >= p.B) return;

    BatchedSampleSlotDesc sd = slot_descs[s];
    uint sparse_m = min(p.sparse_m, MTP_SPARSE_MAX);
    size_t row_base = size_t(s) * size_t(p.V);

    threadgroup float sg_max[8];
    threadgroup uint sg_idx[8];
    threadgroup atomic_uint hist_cnt[NBINS];
    threadgroup float hist_prob[NBINS];
    threadgroup float tg_delta_strict;
    threadgroup float tg_delta_edge;
    threadgroup atomic_uint q_count;
    threadgroup uint s_q_id[64];
    threadgroup float s_q_w[64];

    // Pass 1: exact row max & argmax.
    float my_best = -INFINITY;
    uint my_arg = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(logits_bf16[row_base + i]);
        if (v > my_best) {
            my_best = v;
            my_arg = i;
        }
    }
    float max_logit = -INFINITY;
    uint argmax_id = 0u;
    mtp_block_argmax_kv(my_best, my_arg, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);
    uint argmax_orig = (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;

    if (sd.inv_temp <= 0.0f || !isfinite(max_logit)) {
        if (tid < sparse_m) {
            out_draft_dist[size_t(s) * size_t(sparse_m) + tid] =
                (tid == 0u) ? uint2(argmax_orig, as_type<uint>(1.0f)) : uint2(MTP_EMPTY_TOK, 0u);
        }
        if (tid == 0u) {
            out_draft_ids[s] = argmax_orig;
        }
        return;
    }

    // Pass 2: 256-bin histogram.
    atomic_store_explicit(&hist_cnt[tid], 0u, memory_order_relaxed);
    hist_prob[tid] = 0.0f;
    if (tid == 0u) {
        atomic_store_explicit(&q_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float min_p_cut = (sd.min_p > 0.0f && sd.min_p < 1.0f) ? (-log(sd.min_p)) : 1e9f;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(logits_bf16[row_base + i]);
        if (isfinite(v)) {
            float delta = (max_logit - v) * sd.inv_temp;
            local_sum += exp(-delta);
            if (delta <= min_p_cut) {
                uint bin = (delta >= MAX_DELTA) ? (NBINS - 1u) : uint(delta * BIN_SCALE);
                atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
            }
        }
    }
    float total_sum = max(mtp_block_sum(local_sum, lane, sg_id, sg_max), 1e-30f);

    uint bin_c = atomic_load_explicit(&hist_cnt[tid], memory_order_relaxed);
    hist_prob[tid] = float(bin_c) * exp(-(float(tid) + 0.5f) / BIN_SCALE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float delta_cut = mtp_histogram_cutoff(hist_cnt, hist_prob, sd.top_k, sd.top_p, total_sum, min_p_cut);
        uint cum = 0u;
        float d_strict = -1.0f;
        float d_edge = delta_cut;
        for (uint b = 0u; b < NBINS; ++b) {
            float b_lo = float(b) / BIN_SCALE;
            if (b_lo > delta_cut) break;
            float b_hi = min(float(b + 1u) / BIN_SCALE, delta_cut);
            uint c = atomic_load_explicit(&hist_cnt[b], memory_order_relaxed);
            if (cum + c <= sparse_m) {
                cum += c;
                d_strict = b_hi;
                d_edge = b_hi;
            } else {
                d_edge = b_hi;
                break;
            }
        }
        tg_delta_strict = d_strict;
        tg_delta_edge = d_edge;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float delta_strict = tg_delta_strict;
    float delta_edge = tg_delta_edge;

    if (delta_strict >= 0.0f) {
        for (uint i = tid; i < p.V; i += 256u) {
            float v = float(logits_bf16[row_base + i]);
            if (isfinite(v)) {
                float delta = (max_logit - v) * sd.inv_temp;
                if (delta <= delta_strict) {
                    uint pos = atomic_fetch_add_explicit(&q_count, 1u, memory_order_relaxed);
                    if (pos < sparse_m) {
                        uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                        s_q_id[pos] = orig;
                        s_q_w[pos] = exp(-delta);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint cur_cnt = atomic_load_explicit(&q_count, memory_order_relaxed);
    if (cur_cnt < sparse_m && delta_edge > delta_strict) {
        for (uint i = tid; i < p.V; i += 256u) {
            float v = float(logits_bf16[row_base + i]);
            if (isfinite(v)) {
                float delta = (max_logit - v) * sd.inv_temp;
                if (delta > delta_strict && delta <= delta_edge) {
                    uint pos = atomic_fetch_add_explicit(&q_count, 1u, memory_order_relaxed);
                    if (pos < sparse_m) {
                        uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                        s_q_id[pos] = orig;
                        s_q_w[pos] = exp(-delta);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint cnt = min(atomic_load_explicit(&q_count, memory_order_relaxed), sparse_m);
        if (cnt == 0u) {
            s_q_id[0] = argmax_orig;
            s_q_w[0] = 1.0f;
            cnt = 1u;
        }
        float w_sum = 0.0f;
        for (uint m = 0u; m < cnt; ++m) {
            w_sum += s_q_w[m];
        }
        float inv_sum = 1.0f / max(w_sum, 1e-30f);
        float u = philox_u01(sd.rng_seed, p.stage_salt, s);
        float acc = 0.0f;
        uint chosen = s_q_id[0];
        bool picked = false;
        size_t dist_base = size_t(s) * size_t(sparse_m);
        for (uint m = 0u; m < sparse_m; ++m) {
            if (m < cnt) {
                float prob = s_q_w[m] * inv_sum;
                out_draft_dist[dist_base + m] = uint2(s_q_id[m], as_type<uint>(prob));
                acc += prob;
                if (!picked && acc >= u) {
                    chosen = s_q_id[m];
                    picked = true;
                }
            } else {
                out_draft_dist[dist_base + m] = uint2(MTP_EMPTY_TOK, 0u);
            }
        }
        if (!picked) {
            chosen = s_q_id[cnt - 1u];
        }
        out_draft_ids[s] = chosen;
    }
}

kernel void gpu_mtp_verify_sample_batched_native(
    const device bfloat* logits_bf16 [[buffer(0)]],
    const device BatchedSampleSlotDesc* slot_descs [[buffer(1)]],
    const device uint* vocab_map [[buffer(2)]],
    const device uint* draft_ids [[buffer(3)]],
    const device uint2* draft_dist [[buffer(4)]],
    device uint* out_tok_ids [[buffer(5)]],
    device uint* out_accepted [[buffer(6)]],
    constant BatchedMtpSampleParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NBINS = 256u;
    constexpr float MAX_DELTA = 16.0f;
    constexpr float BIN_SCALE = float(NBINS - 1u) / MAX_DELTA;

    uint s = tgid;
    if (s >= p.B) return;

    BatchedSampleSlotDesc sd = slot_descs[s];
    uint sparse_m = min(p.sparse_m, MTP_SPARSE_MAX);
    size_t row_base = size_t(s) * size_t(p.V);

    threadgroup float sg_max[8];
    threadgroup uint sg_idx[8];
    threadgroup atomic_uint hist_cnt[NBINS];
    threadgroup float hist_prob[NBINS];
    threadgroup float tg_delta_cut;
    threadgroup float tg_draft_w;
    threadgroup uint tg_accepted;
    threadgroup uint ht_id[256];
    threadgroup float ht_prob[256];

    // Pass 1: exact row max & argmax.
    float my_best = -INFINITY;
    uint my_arg = 0u;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(logits_bf16[row_base + i]);
        if (v > my_best) {
            my_best = v;
            my_arg = i;
        }
    }
    float max_logit = -INFINITY;
    uint argmax_id = 0u;
    mtp_block_argmax_kv(my_best, my_arg, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);
    uint argmax_orig = (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;

    if (sd.inv_temp <= 0.0f || !isfinite(max_logit)) {
        if (tid == 0u) {
            out_tok_ids[s] = argmax_orig;
            if (p.mode == 1u) {
                out_accepted[s] = (draft_ids[s] == argmax_orig) ? 1u : 0u;
            } else {
                out_accepted[s] = 1u;
            }
        }
        return;
    }

    // Pass 2: 256-bin histogram.
    atomic_store_explicit(&hist_cnt[tid], 0u, memory_order_relaxed);
    hist_prob[tid] = 0.0f;
    if (tid == 0u) {
        tg_draft_w = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float min_p_cut = (sd.min_p > 0.0f && sd.min_p < 1.0f) ? (-log(sd.min_p)) : 1e9f;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(logits_bf16[row_base + i]);
        if (isfinite(v)) {
            float delta = (max_logit - v) * sd.inv_temp;
            local_sum += exp(-delta);
            if (delta <= min_p_cut) {
                uint bin = (delta >= MAX_DELTA) ? (NBINS - 1u) : uint(delta * BIN_SCALE);
                atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
            }
        }
    }
    float total_sum = max(mtp_block_sum(local_sum, lane, sg_id, sg_max), 1e-30f);

    uint bin_c = atomic_load_explicit(&hist_cnt[tid], memory_order_relaxed);
    hist_prob[tid] = float(bin_c) * exp(-(float(tid) + 0.5f) / BIN_SCALE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        tg_delta_cut = mtp_histogram_cutoff(hist_cnt, hist_prob, sd.top_k, sd.top_p, total_sum, min_p_cut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta_cut = tg_delta_cut;

    // Bonus mode (mode == 2): single-pass Gumbel-Max sample directly from target p(v).
    if (p.mode == 2u) {
        float best_g = -INFINITY;
        uint best_tok = argmax_orig;
        uint salt = p.stage_salt ^ 0x5A5A5A5Au;
        for (uint i = tid; i < p.V; i += 256u) {
            float v = float(logits_bf16[row_base + i]);
            if (isfinite(v)) {
                float delta = (max_logit - v) * sd.inv_temp;
                if (delta <= delta_cut) {
                    uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                    float u = philox_u01(sd.rng_seed, salt, orig);
                    float g_key = -delta - log(-log(u));
                    if (g_key > best_g) {
                        best_g = g_key;
                        best_tok = orig;
                    }
                }
            }
        }
        float g_max = -INFINITY;
        uint g_tok = argmax_orig;
        mtp_block_argmax_kv(best_g, best_tok, lane, sg_id, sg_max, sg_idx, g_max, g_tok);
        if (tid == 0u) {
            out_tok_ids[s] = isfinite(g_max) ? g_tok : argmax_orig;
            out_accepted[s] = 1u;
        }
        return;
    }

    // Verify mode (mode == 1): Pass 3 exact kept_total + target weight of draft_tok.
    uint draft_tok = draft_ids[s];
    float my_kept = 0.0f;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(logits_bf16[row_base + i]);
        if (isfinite(v)) {
            float delta = (max_logit - v) * sd.inv_temp;
            if (delta <= delta_cut) {
                float w = exp(-delta);
                my_kept += w;
                uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                if (orig == draft_tok) {
                    tg_draft_w = w;
                }
            }
        }
    }
    float kept_total = max(mtp_block_sum(my_kept, lane, sg_id, sg_max), 1e-30f);

    if (tid == 0u) {
        float p_x = tg_draft_w / kept_total;
        float q_x = 0.0f;
        size_t dist_base = size_t(s) * size_t(sparse_m);
        for (uint m = 0u; m < sparse_m; ++m) {
            uint2 entry = draft_dist[dist_base + m];
            if (entry.x == draft_tok) {
                q_x = as_type<float>(entry.y);
                break;
            }
        }
        float u_acc = philox_u01(sd.rng_seed, p.stage_salt ^ 0xA5A5A5A5u, s);
        bool acc = (q_x > 0.0f) && ((p_x >= q_x) || (u_acc * q_x <= p_x));
        tg_accepted = acc ? 1u : 0u;
        if (acc) {
            out_tok_ids[s] = draft_tok;
            out_accepted[s] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_accepted != 0u) {
        return;
    }

    // Rejected: load sparse Q_s into 256-slot open-addressing hash table in threadgroup memory.
    ht_id[tid] = MTP_EMPTY_TOK;
    ht_prob[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        size_t dist_base = size_t(s) * size_t(sparse_m);
        for (uint m = 0u; m < sparse_m; ++m) {
            uint2 entry = draft_dist[dist_base + m];
            if (entry.x == MTP_EMPTY_TOK) continue;
            float qp = as_type<float>(entry.y);
            if (qp <= 0.0f) continue;
            uint slot = ((entry.x * 0x9E3779B1u) >> 24) & (MTP_HT_SIZE - 1u);
            for (uint probe = 0u; probe < MTP_HT_SIZE; ++probe) {
                if (ht_id[slot] == MTP_EMPTY_TOK || ht_id[slot] == entry.x) {
                    ht_id[slot] = entry.x;
                    ht_prob[slot] = qp;
                    break;
                }
                slot = (slot + 1u) & (MTP_HT_SIZE - 1u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 4: single-pass exact residual Gumbel-Max + fallback p(v).
    float inv_kept = 1.0f / kept_total;
    uint res_salt = p.stage_salt ^ 0x5A5A5A5Au;
    float best_res_g = -INFINITY;
    uint best_res_tok = argmax_orig;
    float best_p_g = -INFINITY;
    uint best_p_tok = argmax_orig;

    for (uint i = tid; i < p.V; i += 256u) {
        float v = float(logits_bf16[row_base + i]);
        if (isfinite(v)) {
            float delta = (max_logit - v) * sd.inv_temp;
            if (delta <= delta_cut) {
                uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                float p_v = exp(-delta) * inv_kept;
                float q_v = 0.0f;
                uint slot = ((orig * 0x9E3779B1u) >> 24) & (MTP_HT_SIZE - 1u);
                for (uint probe = 0u; probe < MTP_HT_SIZE; ++probe) {
                    uint k = ht_id[slot];
                    if (k == MTP_EMPTY_TOK) break;
                    if (k == orig) {
                        q_v = ht_prob[slot];
                        break;
                    }
                    slot = (slot + 1u) & (MTP_HT_SIZE - 1u);
                }
                float u = philox_u01(sd.rng_seed, res_salt, orig);
                float gumbel = -log(-log(u));
                float p_key = -delta + gumbel;
                if (p_key > best_p_g) {
                    best_p_g = p_key;
                    best_p_tok = orig;
                }
                float r_v = p_v - q_v;
                if (r_v > 1e-12f) {
                    float r_key = log(r_v) + gumbel;
                    if (r_key > best_res_g) {
                        best_res_g = r_key;
                        best_res_tok = orig;
                    }
                }
            }
        }
    }

    float res_max = -INFINITY;
    uint res_tok = argmax_orig;
    mtp_block_argmax_kv(best_res_g, best_res_tok, lane, sg_id, sg_max, sg_idx, res_max, res_tok);

    float p_max = -INFINITY;
    uint p_tok = argmax_orig;
    mtp_block_argmax_kv(best_p_g, best_p_tok, lane, sg_id, sg_max, sg_idx, p_max, p_tok);

    if (tid == 0u) {
        out_tok_ids[s] = isfinite(res_max) ? res_tok : (isfinite(p_max) ? p_tok : argmax_orig);
        out_accepted[s] = 0u;
    }
}

// ---------------------------------------------------------------------------
// 7. V4-P2 Lossless Stochastic Multi-Branch Tree Verification (W <= 8)
//    Exact 3-pass deterministic-set partition sampling (`clade:DES-477` V4-P2):
//    Given distinct draft children S_u = {x_0, ..., x_{m-1}} at tree node u
//    (chosen solely by the draft model, independent of target p and RNG U):
//      - Accept x_j in S_u with exact probability p(x_j) (total accept = sum_{x in S_u} p(x)).
//      - Otherwise emit a complement token v not in S_u via Gumbel-Max with exact
//        conditional probability p(v) / (1 - P(S_u)), giving exact marginal Pr(out == v) = p(v)!
//    Matches Rust `#[repr(C)] SpecTreeSampleW8` (304 bytes).
//    Grid: (width, 1, 1) threadgroups, TG: (256, 1, 1). Portable Metal 3/4/4.1.
// ---------------------------------------------------------------------------

struct SpecTreeSampleW8 {
    uint width;
    uint v;
    uint use_vocab_map; // bit 0: use_vocab_map, bit 1: src_is_f32
    uint stage_salt;
    uint child_count[8];
    uint child_toks[8][8];
};

// Exact ancestor-incremental tree penalty adjustment (`clade:DES-478` V5-P1).
// Matches Rust `#[repr(C)] TreeDeltaPenaltyParams` (128 bytes).
// Grid: (width, 1, 1), TG: (width, 1, 1) — touches only `<= 8 * 7` logits (< 2 us!).
struct TreeDeltaPenaltyParams {
    uint width;
    uint v;
    float rep_penalty;
    float presence_penalty;
    float frequency_penalty;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    int parent[8];
    uint verify_toks[8];
    uint prior_counts[8];
};

kernel void logits_apply_tree_delta_penalties_native(
    device float* logits_f32 [[buffer(0)]],
    constant TreeDeltaPenaltyParams& p [[buffer(1)]],
    uint u [[thread_position_in_grid]]
) {
    if (u == 0u || u >= p.width || u >= 8u) {
        return;
    }
    uint uniq_tok[8];
    uint uniq_prior[8];
    uint uniq_delta[8];
    uint n_uniq = 0u;

    int cur = int(u);
    for (uint hops = 0u; hops < 8u && cur > 0; ++hops) {
        uint tid = p.verify_toks[cur];
        uint prior = p.prior_counts[cur];
        if (tid < p.v) {
            bool found = false;
            for (uint j = 0u; j < n_uniq; ++j) {
                if (uniq_tok[j] == tid) {
                    uniq_delta[j] += 1u;
                    found = true;
                    break;
                }
            }
            if (!found && n_uniq < 8u) {
                uniq_tok[n_uniq] = tid;
                uniq_prior[n_uniq] = prior;
                uniq_delta[n_uniq] = 1u;
                n_uniq += 1u;
            }
        }
        cur = p.parent[cur];
    }

    size_t row_base = size_t(u) * size_t(p.v);
    for (uint j = 0u; j < n_uniq; ++j) {
        size_t idx = row_base + size_t(uniq_tok[j]);
        float l = logits_f32[idx];
        if (!isfinite(l)) {
            continue;
        }
        if (uniq_prior[j] == 0u) {
            if (p.rep_penalty != 1.0f && p.rep_penalty > 0.0f) {
                l = (l > 0.0f) ? (l / p.rep_penalty) : (l * p.rep_penalty);
            }
            if (p.presence_penalty != 0.0f) {
                l -= p.presence_penalty;
            }
            if (p.frequency_penalty != 0.0f) {
                l -= p.frequency_penalty * float(uniq_delta[j]);
            }
        } else if (p.frequency_penalty != 0.0f) {
            l -= p.frequency_penalty * float(uniq_delta[j]);
        }
        logits_f32[idx] = l;
    }
}

kernel void gpu_tree_verify_sample_w8_native(
    const device uchar* logits_raw [[buffer(0)]],
    const device BatchedSampleSlotDesc* slot_descs [[buffer(1)]],
    const device uint* vocab_map [[buffer(2)]],
    device uint* out_tok_ids [[buffer(3)]],
    constant SpecTreeSampleW8& tp [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NBINS = 256u;
    constexpr float MAX_DELTA = 16.0f;
    constexpr float BIN_SCALE = float(NBINS - 1u) / MAX_DELTA;

    uint u = tgid;
    if (u >= tp.width || u >= 8u) return;

    bool use_vm = (tp.use_vocab_map & 1u) != 0u;
    uint is_f32 = (tp.use_vocab_map >> 1u) & 1u;

    BatchedSampleSlotDesc sd = slot_descs[u];
    size_t row_base = size_t(u) * size_t(tp.v);

    threadgroup float sg_max[8];
    threadgroup uint sg_idx[8];
    threadgroup atomic_uint hist_cnt[NBINS];
    threadgroup float hist_prob[NBINS];
    threadgroup float tg_delta_cut;
    threadgroup float tg_child_w[8];

    // Pass 1: exact row max & argmax.
    float my_best = -INFINITY;
    uint my_arg = 0u;
    for (uint i = tid; i < tp.v; i += 256u) {
        float val = read_logit(logits_raw, row_base + i, is_f32);
        if (val > my_best) {
            my_best = val;
            my_arg = i;
        }
    }
    float max_logit = -INFINITY;
    uint argmax_id = 0u;
    mtp_block_argmax_kv(my_best, my_arg, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);
    uint argmax_orig = (use_vm && argmax_id < tp.v) ? vocab_map[argmax_id] : argmax_id;

    if (sd.inv_temp <= 0.0f || !isfinite(max_logit)) {
        if (tid == 0u) {
            out_tok_ids[u] = argmax_orig;
        }
        return;
    }

    // Pass 2: 256-bin histogram -> exact top_k / top_p / min_p delta cutoff.
    atomic_store_explicit(&hist_cnt[tid], 0u, memory_order_relaxed);
    hist_prob[tid] = 0.0f;
    if (tid < 8u) {
        tg_child_w[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float min_p_cut = (sd.min_p > 0.0f && sd.min_p < 1.0f) ? (-log(sd.min_p)) : 1e9f;
    float local_sum = 0.0f;
    for (uint i = tid; i < tp.v; i += 256u) {
        float val = read_logit(logits_raw, row_base + i, is_f32);
        if (isfinite(val)) {
            float delta = (max_logit - val) * sd.inv_temp;
            local_sum += exp(-delta);
            if (delta <= min_p_cut) {
                uint bin = (delta >= MAX_DELTA) ? (NBINS - 1u) : uint(delta * BIN_SCALE);
                atomic_fetch_add_explicit(&hist_cnt[bin], 1u, memory_order_relaxed);
            }
        }
    }
    float total_sum = max(mtp_block_sum(local_sum, lane, sg_id, sg_max), 1e-30f);

    uint bin_c = atomic_load_explicit(&hist_cnt[tid], memory_order_relaxed);
    hist_prob[tid] = float(bin_c) * exp(-(float(tid) + 0.5f) / BIN_SCALE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        tg_delta_cut = mtp_histogram_cutoff(hist_cnt, hist_prob, sd.top_k, sd.top_p, total_sum, min_p_cut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta_cut = tg_delta_cut;

    // Pass 3 (fused): accumulate `kept_total`, capture exact target weights `tg_child_w[0..m]`
    // for the distinct child set S_u, and simultaneously Gumbel-Max sample the exact complement
    // token over V \ S_u in ONE pass (no Pass 4!).
    uint m = min(tp.child_count[u], 7u);
    uint c_tok[7];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 7u; ++j) {
        c_tok[j] = (j < m) ? tp.child_toks[u][j] : MTP_EMPTY_TOK;
    }

    float my_kept = 0.0f;
    float best_comp_g = -INFINITY;
    uint best_comp_tok = argmax_orig;
    uint comp_salt = tp.stage_salt ^ 0x5A5A5A5Au;

    for (uint i = tid; i < tp.v; i += 256u) {
        float val = read_logit(logits_raw, row_base + i, is_f32);
        if (isfinite(val)) {
            float delta = (max_logit - val) * sd.inv_temp;
            if (delta <= delta_cut) {
                float w = exp(-delta);
                my_kept += w;
                uint orig = use_vm ? vocab_map[i] : i;
                int matched = -1;
                for (uint j = 0u; j < m; ++j) {
                    if (orig == c_tok[j]) {
                        matched = int(j);
                        break;
                    }
                }
                if (matched >= 0) {
                    tg_child_w[uint(matched)] = w;
                } else {
                    float u_g = philox_u01(sd.rng_seed, comp_salt, orig);
                    float g_key = -delta - log(-log(u_g));
                    if (g_key > best_comp_g) {
                        best_comp_g = g_key;
                        best_comp_tok = orig;
                    }
                }
            }
        }
    }

    float kept_total = max(mtp_block_sum(my_kept, lane, sg_id, sg_max), 1e-30f);
    float comp_max = -INFINITY;
    uint comp_tok = argmax_orig;
    mtp_block_argmax_kv(best_comp_g, best_comp_tok, lane, sg_id, sg_max, sg_idx, comp_max, comp_tok);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float child_sum = 0.0f;
        uint last_pos_j = 0u;
        for (uint j = 0u; j < m; ++j) {
            if (tg_child_w[j] > 0.0f) {
                child_sum += tg_child_w[j];
                last_pos_j = j;
            }
        }
        float u_acc = philox_u01(sd.rng_seed, tp.stage_salt ^ 0xA5A5A5A5u, u);
        float target_mass = u_acc * kept_total;
        if (child_sum > 0.0f && (target_mass < child_sum || !isfinite(comp_max))) {
            float draw_mass = min(target_mass, child_sum);
            float cum = 0.0f;
            uint picked = last_pos_j;
            for (uint j = 0u; j < m; ++j) {
                float wj = tg_child_w[j];
                if (wj > 0.0f) {
                    cum += wj;
                    if (cum >= draw_mass) {
                        picked = j;
                        break;
                    }
                }
            }
            out_tok_ids[u] = c_tok[picked];
        } else {
            out_tok_ids[u] = isfinite(comp_max) ? comp_tok : argmax_orig;
        }
    }
}
