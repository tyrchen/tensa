// CUDA port of crates/metal-runtime/shaders/sampler.metal.
//   1. logits_bf16_to_f32_mask_native / logits_apply_penalties_native: bf16 -> f32 logits with the
//      optional grammar bitmask, then repetition / presence / frequency penalties.
//   2. gpu_sample_top_p_native: single-kernel temperature / top-k / top-p / min-p categorical
//      sampler (256-bin histogram over delta = (max - logit) * inv_temp) that also returns the
//      softmax probability of the drawn token.
//   3. gpu_target_prob_of_token_native: exact truncated target probability of a drafted token.
// The RNG (SplitMix32-style integer hash) and the per-thread element partition are identical to
// Metal, so seeded sampling draws the same uniform number and walks the same candidates.
#include "common.cuh"

namespace sampler_detail {

typedef unsigned long long usize;

// Matches the launcher-local #[repr(C)] PenaltyMaskParams.
struct PenaltyMaskParams {
    uint S;
    uint V;
    uint has_mask;
    uint mask_words;
    uint use_vocab_map;
};

// Matches the launcher-local #[repr(C)] PenaltyApplyParams.
struct PenaltyApplyParams {
    uint S;
    uint V;
    uint unique_count;
    float rep_penalty;
    float presence_penalty;
    float frequency_penalty;
};

// Byte-identical to the Rust #[repr(C)] SampleParams (crates/backend/src/params.rs).
struct SampleParams {
    uint S;
    uint V;
    uint src_is_f32;
    uint top_k;
    float inv_temp;
    float top_p;
    float min_p;
    uint rng_seed;
    uint use_vocab_map;
    uint full_vocab;
};

constexpr uint THREADS = 256;
constexpr uint NSG = THREADS / 32;
constexpr uint NBINS = 256;
constexpr float MAX_DELTA = 16.0f;
constexpr float BIN_SCALE = float(NBINS - 1) / MAX_DELTA;

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }
__device__ __forceinline__ bool is_finite(float v) {
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

// SplitMix32 hash -> uniform float in [0, 1). Pure integer arithmetic: bit-identical to Metal.
__device__ __forceinline__ float u01_from_seed(uint seed, uint row) {
    uint z = seed + row * 0x9E3779B9u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return float(z >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float read_logit(const uchar* raw, usize idx, uint is_f32) {
    if (is_f32 != 0u) {
        return reinterpret_cast<const float*>(raw)[idx];
    }
    return reinterpret_cast<const bfloat*>(raw)[idx];
}

// Metal read_logit4 (float4 / bfloat4 load of group idx4). Falls back to scalar loads when the
// buffer view offset leaves the address under-aligned; the values are the same either way.
__device__ __forceinline__ void read_logit4(const uchar* raw, usize idx4, uint is_f32, float* f) {
    if (is_f32 != 0u) {
        const float* ptr = reinterpret_cast<const float*>(raw) + idx4 * 4u;
        if ((reinterpret_cast<usize>(ptr) & 15u) == 0u) {
            const float4 v = *reinterpret_cast<const float4*>(ptr);
            f[0] = v.x;
            f[1] = v.y;
            f[2] = v.z;
            f[3] = v.w;
        } else {
            f[0] = ptr[0];
            f[1] = ptr[1];
            f[2] = ptr[2];
            f[3] = ptr[3];
        }
        return;
    }
    const bfloat* ptr = reinterpret_cast<const bfloat*>(raw) + idx4 * 4u;
    if ((reinterpret_cast<usize>(ptr) & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(ptr);
        f[0] = __uint_as_float(u.x << 16);
        f[1] = __uint_as_float(u.x & 0xffff0000u);
        f[2] = __uint_as_float(u.y << 16);
        f[3] = __uint_as_float(u.y & 0xffff0000u);
    } else {
        f[0] = ptr[0];
        f[1] = ptr[1];
        f[2] = ptr[2];
        f[3] = ptr[3];
    }
}

// Visits this thread's logits of row s in exactly the Metal order: when the row starts on a
// 4-element boundary, 4-wide groups at i = tid * 4 (stride 1024) followed by the scalar tail at
// v4 + tid (stride 256); otherwise scalar elements at tid (stride 256). visit(i, v) returns true
// to stop the scan.
template <typename Visit>
__device__ __forceinline__ void scan_row(const uchar* raw, usize row_base, uint V, uint is_f32,
                                         uint tid, Visit visit) {
    const uint v4 = V & ~3u;
    const bool aligned4 = (row_base & 3u) == 0u;
    if (aligned4) {
        const usize base4 = row_base >> 2;
        for (uint i = tid * 4; i < v4; i += THREADS * 4) {
            float vals[4];
            read_logit4(raw, base4 + (i >> 2), is_f32, vals);
#pragma unroll
            for (uint k = 0; k < 4; ++k) {
                if (visit(i + k, vals[k])) {
                    return;
                }
            }
        }
        for (uint i = v4 + tid; i < V; i += THREADS) {
            if (visit(i, read_logit(raw, row_base + i, is_f32))) {
                return;
            }
        }
    } else {
        for (uint i = tid; i < V; i += THREADS) {
            if (visit(i, read_logit(raw, row_base + i, is_f32))) {
                return;
            }
        }
    }
}

__device__ __forceinline__ float min_p_cutoff(float min_p) {
    return (min_p > 0.0f && min_p < 1.0f) ? (-logf(min_p)) : 1e9f;
}

// Block-wide sum of one float per thread, broadcast to every thread.
__device__ __forceinline__ float block_sum(float v, float* sg_buf, uint lane, uint sg_id) {
    const float ss = simd_sum(v);
    if (lane == 0) {
        sg_buf[sg_id] = ss;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float tot = simd_sum((lane < NSG) ? sg_buf[lane] : 0.0f);
        if (lane == 0) {
            sg_buf[0] = tot;
        }
    }
    threadgroup_barrier_all();
    return sg_buf[0];
}

__device__ __forceinline__ void bf16_to_f32_mask(const bfloat* __restrict__ logits_bf16,
                                                 const uint* __restrict__ grammar_mask,
                                                 float* __restrict__ logits_f32,
                                                 const uint* __restrict__ vocab_map,
                                                 const PenaltyMaskParams& p, uint v, uint s) {
    const usize idx = usize(s) * usize(p.V) + v;
    float val = logits_bf16[idx];
    if (p.has_mask != 0u) {
        const uint orig_v = (p.use_vocab_map != 0u) ? vocab_map[v] : v;
        const uint word = orig_v >> 5;
        const uint bit = orig_v & 31u;
        bool check_row = true;
        usize mask_off = 0u;
        if ((p.has_mask & 2u) != 0u) {
            check_row = (s < 8u) && (((p.has_mask >> (8u + s)) & 1u) != 0u);
            mask_off = usize(s) * usize(p.mask_words);
        }
        if (check_row) {
            const bool allowed =
                (word < p.mask_words) && (((grammar_mask[mask_off + word] >> bit) & 1u) != 0u);
            if (!allowed) {
                val = neg_inf();
            }
        }
    }
    logits_f32[idx] = val;
}

__device__ __forceinline__ void apply_penalties(float* __restrict__ logits_f32,
                                                const uint* __restrict__ tok_ids,
                                                const uint* __restrict__ tok_counts,
                                                const PenaltyApplyParams& p, uint i, uint s) {
    const uint tok = tok_ids[i];
    if (tok >= p.V) {
        return;
    }
    const uint cnt = tok_counts[i];
    const usize idx = usize(s) * usize(p.V) + tok;
    float l = logits_f32[idx];
    if (!is_finite(l)) {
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

// Row max + argmax (lowest index among the maxima), broadcast to every thread.
__device__ __forceinline__ void row_argmax(const uchar* raw, usize row_base, const SampleParams& p,
                                           uint tid, uint lane, uint sg_id, float* sg_max,
                                           uint* sg_idx, float& max_logit, uint& argmax_id) {
    float best_v = neg_inf();
    uint best_i = 0u;
    scan_row(raw, row_base, p.V, p.src_is_f32, tid, [&](uint i, float v) {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
        return false;
    });

    const float sm = simd_max(best_v);
    const uint cand = (best_v == sm) ? best_i : p.V;
    const uint si = simd_min(cand);
    if (lane == 0) {
        sg_max[sg_id] = sm;
        sg_idx[sg_id] = si;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float v = (lane < NSG) ? sg_max[lane] : neg_inf();
        const uint ix = (lane < NSG) ? sg_idx[lane] : p.V;
        const float gm = simd_max(v);
        const uint c2 = (v == gm) ? ix : p.V;
        const uint gi = simd_min(c2);
        if (lane == 0) {
            sg_max[0] = gm;
            sg_idx[0] = gi;
        }
    }
    threadgroup_barrier_all();
    max_logit = sg_max[0];
    argmax_id = sg_idx[0];
}

// Thread 0: walks the histogram to the top-k / top-p cutoff delta.
__device__ __forceinline__ float histogram_cutoff(const uint* hist_cnt, const float* hist_prob,
                                                  const SampleParams& p, float total_sum,
                                                  float min_p_cut) {
    const float target_mass = p.top_p * total_sum;
    float cum_mass = 0.0f;
    uint cum_cnt = 0u;
    float cut = fminf(MAX_DELTA, min_p_cut);
    for (uint b = 0; b < NBINS; ++b) {
        const uint c = hist_cnt[b];
        if (c == 0u) {
            continue;
        }
        cum_cnt += c;
        cum_mass += hist_prob[b];
        const float b_hi = float(b + 1) / BIN_SCALE;
        if ((p.top_k > 0u && cum_cnt >= p.top_k) || (p.top_p < 1.0f && cum_mass >= target_mass)) {
            cut = fminf(b_hi, min_p_cut);
            break;
        }
    }
    return fmaxf(cut, 0.0f);
}

__device__ __forceinline__ void sample_top_p(const uchar* __restrict__ logits_raw,
                                             uint* __restrict__ out_ids,
                                             float* __restrict__ out_probs,
                                             const uint* __restrict__ vocab_map,
                                             const SampleParams& p, uint s) {
    __shared__ float sg_max[NSG];
    __shared__ uint sg_idx[NSG];
    __shared__ uint hist_cnt[NBINS];
    __shared__ float hist_prob_sg[NBINS];
    __shared__ float tg_delta_cut;
    __shared__ float thread_mass[THREADS];
    __shared__ uint win_tid;
    __shared__ float win_rem;
    __shared__ float kept_total;

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // uniform across the block
    }
    const usize row_base = usize(s) * usize(p.V);

    // Pass 1: row max logit and argmax.
    float max_logit;
    uint argmax_id;
    row_argmax(logits_raw, row_base, p, tid, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);

    // Greedy path (uniform across the block: every thread reads the same shared values).
    if (p.inv_temp <= 0.0f || !is_finite(max_logit)) {
        if (tid == 0) {
            out_ids[s] =
                (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;
            out_probs[s] = 1.0f;
        }
        return;
    }

    // Pass 2: 256-bin histogram over delta in [0, 16] plus the exact sum of exp(-delta).
    hist_prob_sg[tid] = 0.0f;
    hist_cnt[tid] = 0u;
    threadgroup_barrier_all();

    const float min_p_cut = min_p_cutoff(p.min_p);
    float local_sum = 0.0f;
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * p.inv_temp;
            local_sum += expf(-delta);
            if (delta <= min_p_cut) {
                const uint bin = (delta >= MAX_DELTA) ? (NBINS - 1) : static_cast<uint>(delta * BIN_SCALE);
                atomicAdd(&hist_cnt[bin], 1u);
            }
        }
        return false;
    });
    const float total_sum = fmaxf(block_sum(local_sum, sg_max, lane, sg_id), 1e-30f);

    // Per-bin mass estimate from the bin centre.
    const uint bin_c = hist_cnt[tid];
    const float bin_delta_mid = (float(tid) + 0.5f) / BIN_SCALE;
    hist_prob_sg[tid] = float(bin_c) * expf(-bin_delta_mid);
    threadgroup_barrier_all();

    if (tid == 0) {
        tg_delta_cut = histogram_cutoff(hist_cnt, hist_prob_sg, p, total_sum, min_p_cut);
    }
    threadgroup_barrier_all();
    const float delta_cut = tg_delta_cut;

    // Pass 3a: exact kept mass per thread.
    float my_mass = 0.0f;
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * p.inv_temp;
            if (delta <= delta_cut) {
                my_mass += expf(-delta);
            }
        }
        return false;
    });
    thread_mass[tid] = my_mass;
    threadgroup_barrier_all();

    // Sequential prefix over the 256 thread masses picks the winning thread (same order as Metal).
    if (tid == 0) {
        float total_kept = 0.0f;
        for (uint t = 0; t < THREADS; ++t) {
            total_kept += thread_mass[t];
        }
        kept_total = fmaxf(total_kept, 1e-30f);
        const float draw = u01_from_seed(p.rng_seed, s) * total_kept;
        float acc = 0.0f;
        uint wt = 0u;
        float rem = draw;
        for (uint t = 0; t < THREADS; ++t) {
            if (acc + thread_mass[t] > draw) {
                wt = t;
                rem = draw - acc;
                break;
            }
            acc += thread_mass[t];
            wt = t;
            rem = 0.0f;
        }
        win_tid = wt;
        win_rem = rem;
    }
    threadgroup_barrier_all();

    // Pass 3b: the winning thread rescans its own elements to locate the drawn token.
    if (tid == win_tid) {
        const float target = win_rem;
        float acc = 0.0f;
        uint chosen = argmax_id;
        float chosen_w = 1.0f;
        scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint i, float v) {
            if (!is_finite(v)) {
                return false;
            }
            const float delta = (max_logit - v) * p.inv_temp;
            if (delta > delta_cut) {
                return false;
            }
            const float w = expf(-delta);
            chosen = i;
            chosen_w = w;
            acc += w;
            return acc >= target;
        });
        out_ids[s] = (p.use_vocab_map != 0u && chosen < p.V) ? vocab_map[chosen] : chosen;
        out_probs[s] = chosen_w / kept_total;
    }
}

__device__ __forceinline__ void target_prob_of_token(const uchar* __restrict__ logits_raw,
                                                     const int* __restrict__ draft_ids,
                                                     float* __restrict__ out_target_probs,
                                                     const int* __restrict__ orig_to_compact,
                                                     const SampleParams& p, uint s) {
    __shared__ float sg_buf[NSG];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // uniform across the block
    }
    const usize row_base = usize(s) * usize(p.V);
    const int raw_tok = draft_ids[s];
    int mapped_tok = raw_tok;
    if (p.use_vocab_map != 0u) {
        mapped_tok = (raw_tok >= 0 && uint(raw_tok) < p.full_vocab)
            ? orig_to_compact[uint(raw_tok)]
            : -1;
    }
    const uint tok = (mapped_tok >= 0) ? uint(mapped_tok) : p.V;

    // Row max: Metal reduces each 4-wide group with max(max(x, y), max(z, w)); max is exact, so
    // the per-element visit below gives the same value.
    float best_v = neg_inf();
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        best_v = fmaxf(best_v, v);
        return false;
    });
    const float sm = simd_max(best_v);
    if (lane == 0) {
        sg_buf[sg_id] = sm;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float gm = simd_max((lane < NSG) ? sg_buf[lane] : neg_inf());
        if (lane == 0) {
            sg_buf[0] = gm;
        }
    }
    threadgroup_barrier_all();
    const float max_logit = sg_buf[0];
    // Every thread has read max_logit before sg_buf is reused by the sum below.
    threadgroup_barrier_all();

    const float min_p_cut = min_p_cutoff(p.min_p);
    float local_sum = 0.0f;
    scan_row(logits_raw, row_base, p.V, p.src_is_f32, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * p.inv_temp;
            if (delta <= min_p_cut) {
                local_sum += expf(-delta);
            }
        }
        return false;
    });
    const float ss = simd_sum(local_sum);
    if (lane == 0) {
        sg_buf[sg_id] = ss;
    }
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float tot = simd_sum((lane < NSG) ? sg_buf[lane] : 0.0f);
        if (lane == 0) {
            const float tv = (tok < p.V) ? read_logit(logits_raw, row_base + tok, p.src_is_f32)
                                         : neg_inf();
            const float td = is_finite(tv) ? ((max_logit - tv) * p.inv_temp) : 1e9f;
            const float prob = (td <= min_p_cut && tot > 0.0f) ? (expf(-td) / tot) : 0.0f;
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

constexpr uint MTP_SPARSE_MAX = 64u;
constexpr uint MTP_HT_SIZE = 256u;
constexpr uint MTP_EMPTY_TOK = 0xFFFFFFFFu;

// Stateless 4-round Philox2x32 uniform in [1e-7, 1 - 1e-7] (bit-identical to Metal).
__device__ __forceinline__ float philox_u01(uint seed, uint salt, uint key) {
    uint hi = seed ^ (salt * 0x9E3779B9u);
    uint lo = key + 0xBB67AE85u;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const unsigned long long prod =
            static_cast<unsigned long long>(lo) * static_cast<unsigned long long>(0xD256D193u);
        lo = static_cast<uint>(prod >> 32) ^ hi ^ (seed + r * 0x9E3779B9u);
        hi = static_cast<uint>(prod);
    }
    const uint bits = (hi ^ lo) >> 8;
    const float u = (float(bits) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ void block_argmax_kv(float my_k, uint my_v, uint lane, uint sg_id,
                                                float* sg_k, uint* sg_v, float& best_k,
                                                uint& best_v) {
    const float sm = simd_max(my_k);
    const uint cand = (my_k == sm) ? my_v : MTP_EMPTY_TOK;
    const uint si = simd_min(cand);
    if (lane == 0u) {
        sg_k[sg_id] = sm;
        sg_v[sg_id] = si;
    }
    threadgroup_barrier_all();
    if (sg_id == 0u) {
        const float k = (lane < NSG) ? sg_k[lane] : neg_inf();
        const uint v = (lane < NSG) ? sg_v[lane] : MTP_EMPTY_TOK;
        const float gm = simd_max(k);
        const uint c2 = (k == gm) ? v : MTP_EMPTY_TOK;
        const uint gi = simd_min(c2);
        if (lane == 0u) {
            sg_k[0] = gm;
            sg_v[0] = gi;
        }
    }
    threadgroup_barrier_all();
    best_k = sg_k[0];
    best_v = sg_v[0];
}

__device__ __forceinline__ void mtp_draft_sample_batched(
    const bfloat* __restrict__ logits_bf16,
    const BatchedSampleSlotDesc* __restrict__ slot_descs,
    const uint* __restrict__ vocab_map,
    uint* __restrict__ out_draft_ids,
    uint2* __restrict__ out_draft_dist,
    const BatchedMtpSampleParams& p,
    uint s) {
    __shared__ float sg_max[NSG];
    __shared__ uint sg_idx[NSG];
    __shared__ uint hist_cnt[NBINS];
    __shared__ float hist_prob[NBINS];
    __shared__ float tg_delta_strict;
    __shared__ float tg_delta_edge;
    __shared__ uint q_count;
    __shared__ uint s_q_id[MTP_SPARSE_MAX];
    __shared__ float s_q_w[MTP_SPARSE_MAX];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (s >= p.B) {
        return;
    }
    const BatchedSampleSlotDesc sd = slot_descs[s];
    const uint sparse_m = min(p.sparse_m, MTP_SPARSE_MAX);
    const uchar* raw = reinterpret_cast<const uchar*>(logits_bf16);
    const usize row_base = usize(s) * usize(p.V);

    // Pass 1: exact row max & argmax.
    float my_best = neg_inf();
    uint my_arg = 0u;
    scan_row(raw, row_base, p.V, 0u, tid, [&](uint i, float v) {
        if (v > my_best) {
            my_best = v;
            my_arg = i;
        }
        return false;
    });
    float max_logit = neg_inf();
    uint argmax_id = 0u;
    block_argmax_kv(my_best, my_arg, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);
    const uint argmax_orig =
        (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;

    // Greedy fast path (bit-identical to argmax_bf16_mapped).
    if (sd.inv_temp <= 0.0f || !is_finite(max_logit)) {
        if (tid < sparse_m) {
            out_draft_dist[usize(s) * usize(sparse_m) + tid] =
                (tid == 0u) ? make_uint2(argmax_orig, __float_as_uint(1.0f))
                            : make_uint2(MTP_EMPTY_TOK, 0u);
        }
        if (tid == 0u) {
            out_draft_ids[s] = argmax_orig;
        }
        return;
    }

    // Pass 2: 256-bin histogram over delta = (max - logit) * inv_temp.
    hist_cnt[tid] = 0u;
    hist_prob[tid] = 0.0f;
    if (tid == 0u) {
        q_count = 0u;
    }
    threadgroup_barrier_all();

    const float min_p_cut = min_p_cutoff(sd.min_p);
    float local_sum = 0.0f;
    scan_row(raw, row_base, p.V, 0u, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * sd.inv_temp;
            local_sum += expf(-delta);
            if (delta <= min_p_cut) {
                const uint bin =
                    (delta >= MAX_DELTA) ? (NBINS - 1u) : static_cast<uint>(delta * BIN_SCALE);
                atomicAdd(&hist_cnt[bin], 1u);
            }
        }
        return false;
    });
    const float total_sum = fmaxf(block_sum(local_sum, sg_max, lane, sg_id), 1e-30f);

    const uint bin_c = hist_cnt[tid];
    const float bin_delta_mid = (float(tid) + 0.5f) / BIN_SCALE;
    hist_prob[tid] = float(bin_c) * expf(-bin_delta_mid);
    threadgroup_barrier_all();

    if (tid == 0u) {
        SampleParams tmp{};
        tmp.top_k = sd.top_k;
        tmp.top_p = sd.top_p;
        const float delta_cut = histogram_cutoff(hist_cnt, hist_prob, tmp, total_sum, min_p_cut);

        // Find the largest bin boundary whose cumulative count <= sparse_m.
        uint cum = 0u;
        float d_strict = -1.0f;
        float d_edge = delta_cut;
        for (uint b = 0u; b < NBINS; ++b) {
            const float b_lo = float(b) / BIN_SCALE;
            if (b_lo > delta_cut) {
                break;
            }
            const float b_hi = fminf(float(b + 1u) / BIN_SCALE, delta_cut);
            if (cum + hist_cnt[b] <= sparse_m) {
                cum += hist_cnt[b];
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
    threadgroup_barrier_all();

    const float delta_strict = tg_delta_strict;
    const float delta_edge = tg_delta_edge;

    // Pass 3a: collect every token strictly within delta_strict (guaranteed <= sparse_m total).
    if (delta_strict >= 0.0f) {
        scan_row(raw, row_base, p.V, 0u, tid, [&](uint i, float v) {
            if (is_finite(v)) {
                const float delta = (max_logit - v) * sd.inv_temp;
                if (delta <= delta_strict) {
                    const uint pos = atomicAdd(&q_count, 1u);
                    if (pos < sparse_m) {
                        const uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                        s_q_id[pos] = orig;
                        s_q_w[pos] = expf(-delta);
                    }
                }
            }
            return false;
        });
        threadgroup_barrier_all();
    }

    // Pass 3b: top up remaining slots from the boundary bin (delta_strict < delta <= delta_edge).
    if (q_count < sparse_m && delta_edge > delta_strict) {
        scan_row(raw, row_base, p.V, 0u, tid, [&](uint i, float v) {
            if (is_finite(v)) {
                const float delta = (max_logit - v) * sd.inv_temp;
                if (delta > delta_strict && delta <= delta_edge) {
                    const uint pos = atomicAdd(&q_count, 1u);
                    if (pos < sparse_m) {
                        const uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                        s_q_id[pos] = orig;
                        s_q_w[pos] = expf(-delta);
                    }
                }
            }
            return false;
        });
        threadgroup_barrier_all();
    }

    // Normalize exact sparse Q_s, write out_draft_dist, and sample draft token x ~ Q_s.
    if (tid == 0u) {
        uint cnt = min(q_count, sparse_m);
        if (cnt == 0u) {
            s_q_id[0] = argmax_orig;
            s_q_w[0] = 1.0f;
            cnt = 1u;
        }
        float w_sum = 0.0f;
        for (uint m = 0u; m < cnt; ++m) {
            w_sum += s_q_w[m];
        }
        const float inv_sum = 1.0f / fmaxf(w_sum, 1e-30f);
        const float u = philox_u01(sd.rng_seed, p.stage_salt, s);
        float acc = 0.0f;
        uint chosen = s_q_id[0];
        bool picked = false;
        const usize dist_base = usize(s) * usize(sparse_m);
        for (uint m = 0u; m < sparse_m; ++m) {
            if (m < cnt) {
                const float prob = s_q_w[m] * inv_sum;
                out_draft_dist[dist_base + m] = make_uint2(s_q_id[m], __float_as_uint(prob));
                acc += prob;
                if (!picked && acc >= u) {
                    chosen = s_q_id[m];
                    picked = true;
                }
            } else {
                out_draft_dist[dist_base + m] = make_uint2(MTP_EMPTY_TOK, 0u);
            }
        }
        if (!picked) {
            chosen = s_q_id[cnt - 1u];
        }
        out_draft_ids[s] = chosen;
    }
}

__device__ __forceinline__ void mtp_verify_sample_batched(
    const bfloat* __restrict__ logits_bf16,
    const BatchedSampleSlotDesc* __restrict__ slot_descs,
    const uint* __restrict__ vocab_map,
    const uint* __restrict__ draft_ids,
    const uint2* __restrict__ draft_dist,
    uint* __restrict__ out_tok_ids,
    uint* __restrict__ out_accepted,
    const BatchedMtpSampleParams& p,
    uint s) {
    __shared__ float sg_max[NSG];
    __shared__ uint sg_idx[NSG];
    __shared__ uint hist_cnt[NBINS];
    __shared__ float hist_prob[NBINS];
    __shared__ float tg_delta_cut;
    __shared__ float tg_draft_w;
    __shared__ uint tg_accepted;
    __shared__ uint ht_id[MTP_HT_SIZE];
    __shared__ float ht_prob[MTP_HT_SIZE];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (s >= p.B) {
        return;
    }
    const BatchedSampleSlotDesc sd = slot_descs[s];
    const uint sparse_m = min(p.sparse_m, MTP_SPARSE_MAX);
    const uchar* raw = reinterpret_cast<const uchar*>(logits_bf16);
    const usize row_base = usize(s) * usize(p.V);

    // Pass 1: exact row max & argmax.
    float my_best = neg_inf();
    uint my_arg = 0u;
    scan_row(raw, row_base, p.V, 0u, tid, [&](uint i, float v) {
        if (v > my_best) {
            my_best = v;
            my_arg = i;
        }
        return false;
    });
    float max_logit = neg_inf();
    uint argmax_id = 0u;
    block_argmax_kv(my_best, my_arg, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);
    const uint argmax_orig =
        (p.use_vocab_map != 0u && argmax_id < p.V) ? vocab_map[argmax_id] : argmax_id;

    // Greedy fast path (exact match with argmax_bf16_mapped).
    if (sd.inv_temp <= 0.0f || !is_finite(max_logit)) {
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

    // Pass 2: 256-bin histogram to find target truncation delta_cut.
    hist_cnt[tid] = 0u;
    hist_prob[tid] = 0.0f;
    if (tid == 0u) {
        tg_draft_w = 0.0f;
    }
    threadgroup_barrier_all();

    const float min_p_cut = min_p_cutoff(sd.min_p);
    float local_sum = 0.0f;
    scan_row(raw, row_base, p.V, 0u, tid, [&](uint, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * sd.inv_temp;
            local_sum += expf(-delta);
            if (delta <= min_p_cut) {
                const uint bin =
                    (delta >= MAX_DELTA) ? (NBINS - 1u) : static_cast<uint>(delta * BIN_SCALE);
                atomicAdd(&hist_cnt[bin], 1u);
            }
        }
        return false;
    });
    const float total_sum = fmaxf(block_sum(local_sum, sg_max, lane, sg_id), 1e-30f);

    const uint bin_c = hist_cnt[tid];
    const float bin_delta_mid = (float(tid) + 0.5f) / BIN_SCALE;
    hist_prob[tid] = float(bin_c) * expf(-bin_delta_mid);
    threadgroup_barrier_all();

    if (tid == 0u) {
        SampleParams tmp{};
        tmp.top_k = sd.top_k;
        tmp.top_p = sd.top_p;
        tg_delta_cut = histogram_cutoff(hist_cnt, hist_prob, tmp, total_sum, min_p_cut);
    }
    threadgroup_barrier_all();
    const float delta_cut = tg_delta_cut;

    // Bonus mode (mode == 2): single-pass Gumbel-Max sample directly from target p(v)!
    if (p.mode == 2u) {
        float best_g = neg_inf();
        uint best_tok = argmax_orig;
        const uint salt = p.stage_salt ^ 0x5A5A5A5Au;
        scan_row(raw, row_base, p.V, 0u, tid, [&](uint i, float v) {
            if (is_finite(v)) {
                const float delta = (max_logit - v) * sd.inv_temp;
                if (delta <= delta_cut) {
                    const uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                    const float u = philox_u01(sd.rng_seed, salt, orig);
                    const float g_key = -delta - logf(-logf(u));
                    if (g_key > best_g) {
                        best_g = g_key;
                        best_tok = orig;
                    }
                }
            }
            return false;
        });
        float g_max = neg_inf();
        uint g_tok = argmax_orig;
        block_argmax_kv(best_g, best_tok, lane, sg_id, sg_max, sg_idx, g_max, g_tok);
        if (tid == 0u) {
            out_tok_ids[s] = is_finite(g_max) ? g_tok : argmax_orig;
            out_accepted[s] = 1u;
        }
        return;
    }

    // Verify mode (mode == 1): Pass 3 computes exact kept_total and target weight of draft_tok.
    const uint draft_tok = draft_ids[s];
    float my_kept = 0.0f;
    scan_row(raw, row_base, p.V, 0u, tid, [&](uint i, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * sd.inv_temp;
            if (delta <= delta_cut) {
                const float w = expf(-delta);
                my_kept += w;
                const uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                if (orig == draft_tok) {
                    tg_draft_w = w;
                }
            }
        }
        return false;
    });
    const float kept_total = fmaxf(block_sum(my_kept, sg_max, lane, sg_id), 1e-30f);

    // Exact Leviathan acceptance test: accept iff u <= min(1, p(x) / q(x)).
    if (tid == 0u) {
        const float p_x = tg_draft_w / kept_total;
        float q_x = 0.0f;
        const usize dist_base = usize(s) * usize(sparse_m);
        for (uint m = 0u; m < sparse_m; ++m) {
            const uint2 entry = draft_dist[dist_base + m];
            if (entry.x == draft_tok) {
                q_x = __uint_as_float(entry.y);
                break;
            }
        }
        const float u_acc = philox_u01(sd.rng_seed, p.stage_salt ^ 0xA5A5A5A5u, s);
        const bool acc = (q_x > 0.0f) && ((p_x >= q_x) || (u_acc * q_x <= p_x));
        tg_accepted = acc ? 1u : 0u;
        if (acc) {
            out_tok_ids[s] = draft_tok;
            out_accepted[s] = 1u;
        }
    }
    threadgroup_barrier_all();

    if (tg_accepted != 0u) {
        return;
    }

    // Rejected: load sparse Q_s (<= 64 entries) into 256-slot open-addressing SMEM hash table.
    ht_id[tid] = MTP_EMPTY_TOK;
    ht_prob[tid] = 0.0f;
    threadgroup_barrier_all();

    if (tid == 0u) {
        const usize dist_base = usize(s) * usize(sparse_m);
        for (uint m = 0u; m < sparse_m; ++m) {
            const uint2 entry = draft_dist[dist_base + m];
            if (entry.x == MTP_EMPTY_TOK) {
                continue;
            }
            const float qp = __uint_as_float(entry.y);
            if (qp <= 0.0f) {
                continue;
            }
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
    threadgroup_barrier_all();

    // Pass 4: single-pass exact residual Gumbel-Max from norm(max(0, p(v) - q(v))) + fallback p(v).
    const float inv_kept = 1.0f / kept_total;
    const uint res_salt = p.stage_salt ^ 0x5A5A5A5Au;
    float best_res_g = neg_inf();
    uint best_res_tok = argmax_orig;
    float best_p_g = neg_inf();
    uint best_p_tok = argmax_orig;

    scan_row(raw, row_base, p.V, 0u, tid, [&](uint i, float v) {
        if (is_finite(v)) {
            const float delta = (max_logit - v) * sd.inv_temp;
            if (delta <= delta_cut) {
                const uint orig = (p.use_vocab_map != 0u) ? vocab_map[i] : i;
                const float p_v = expf(-delta) * inv_kept;
                float q_v = 0.0f;
                uint slot = ((orig * 0x9E3779B1u) >> 24) & (MTP_HT_SIZE - 1u);
                for (uint probe = 0u; probe < MTP_HT_SIZE; ++probe) {
                    const uint k = ht_id[slot];
                    if (k == MTP_EMPTY_TOK) {
                        break;
                    }
                    if (k == orig) {
                        q_v = ht_prob[slot];
                        break;
                    }
                    slot = (slot + 1u) & (MTP_HT_SIZE - 1u);
                }
                const float u = philox_u01(sd.rng_seed, res_salt, orig);
                const float gumbel = -logf(-logf(u));
                const float p_key = -delta + gumbel;
                if (p_key > best_p_g) {
                    best_p_g = p_key;
                    best_p_tok = orig;
                }
                const float r_v = p_v - q_v;
                if (r_v > 1e-12f) {
                    const float r_key = logf(r_v) + gumbel;
                    if (r_key > best_res_g) {
                        best_res_g = r_key;
                        best_res_tok = orig;
                    }
                }
            }
        }
        return false;
    });

    float res_max = neg_inf();
    uint res_tok = argmax_orig;
    block_argmax_kv(best_res_g, best_res_tok, lane, sg_id, sg_max, sg_idx, res_max, res_tok);

    float p_max = neg_inf();
    uint p_tok = argmax_orig;
    block_argmax_kv(best_p_g, best_p_tok, lane, sg_id, sg_max, sg_idx, p_max, p_tok);

    if (tid == 0u) {
        out_tok_ids[s] = is_finite(res_max) ? res_tok : (is_finite(p_max) ? p_tok : argmax_orig);
        out_accepted[s] = 0u;
    }
}

}  // namespace sampler_detail

// Grid: (V, S, 1) threads, block (256, 1, 1).
Q4_KERNEL logits_bf16_to_f32_mask_native(Q4_GRID_PARAM, const bfloat* __restrict__ logits_bf16,
                                         const uint* __restrict__ grammar_mask,
                                         float* __restrict__ logits_f32,
                                         const uint* __restrict__ vocab_map,
                                         const sampler_detail::PenaltyMaskParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.V || gid.y >= p.S) {
        return;
    }
    sampler_detail::bf16_to_f32_mask(logits_bf16, grammar_mask, logits_f32, vocab_map, p, gid.x,
                                     gid.y);
}

// Grid: (unique_count, S, 1) threads, block (min(unique_count, 256), 1, 1).
Q4_KERNEL logits_apply_penalties_native(Q4_GRID_PARAM, float* __restrict__ logits_f32,
                                        const uint* __restrict__ tok_ids,
                                        const uint* __restrict__ tok_counts,
                                        const sampler_detail::PenaltyApplyParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.unique_count || gid.y >= p.S) {
        return;
    }
    sampler_detail::apply_penalties(logits_f32, tok_ids, tok_counts, p, gid.x, gid.y);
}

// Grid (threadgroups): (S, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_sample_top_p_native(Q4_GRID_PARAM, const uchar* __restrict__ logits_raw,
                                  uint* __restrict__ out_ids, float* __restrict__ out_probs,
                                  const uint* __restrict__ vocab_map,
                                  const sampler_detail::SampleParams p) {
    (void)q4_threads_per_grid;
    sampler_detail::sample_top_p(logits_raw, out_ids, out_probs, vocab_map, p,
                                 threadgroup_position_in_grid().x);
}

// Grid (threadgroups): (K, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_target_prob_of_token_native(Q4_GRID_PARAM, const uchar* __restrict__ logits_raw,
                                          const int* __restrict__ draft_ids,
                                          float* __restrict__ out_target_probs,
                                          const int* __restrict__ orig_to_compact,
                                          const sampler_detail::SampleParams p) {
    (void)q4_threads_per_grid;
    sampler_detail::target_prob_of_token(logits_raw, draft_ids, out_target_probs, orig_to_compact,
                                         p, threadgroup_position_in_grid().x);
}

// Grid (threadgroups): (B, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_mtp_draft_sample_batched_native(
    Q4_GRID_PARAM, const bfloat* __restrict__ logits_bf16,
    const sampler_detail::BatchedSampleSlotDesc* __restrict__ slot_descs,
    const uint* __restrict__ vocab_map, uint* __restrict__ out_draft_ids,
    uint2* __restrict__ out_draft_dist, const sampler_detail::BatchedMtpSampleParams p) {
    (void)q4_threads_per_grid;
    sampler_detail::mtp_draft_sample_batched(logits_bf16, slot_descs, vocab_map, out_draft_ids,
                                             out_draft_dist, p, threadgroup_position_in_grid().x);
}

// Grid (threadgroups): (B, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_mtp_verify_sample_batched_native(
    Q4_GRID_PARAM, const bfloat* __restrict__ logits_bf16,
    const sampler_detail::BatchedSampleSlotDesc* __restrict__ slot_descs,
    const uint* __restrict__ vocab_map, const uint* __restrict__ draft_ids,
    const uint2* __restrict__ draft_dist, uint* __restrict__ out_tok_ids,
    uint* __restrict__ out_accepted, const sampler_detail::BatchedMtpSampleParams p) {
    (void)q4_threads_per_grid;
    sampler_detail::mtp_verify_sample_batched(logits_bf16, slot_descs, vocab_map, draft_ids,
                                              draft_dist, out_tok_ids, out_accepted, p,
                                              threadgroup_position_in_grid().x);
}

namespace sampler_detail {

struct SpecTreeSampleW8 {
    uint width;
    uint v;
    uint use_vocab_map;  // bit 0: use_vocab_map, bit 1: src_is_f32
    uint stage_salt;
    uint child_count[8];
    uint child_toks[8][8];
};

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

__device__ __forceinline__ void apply_tree_delta_penalties(
    float* __restrict__ logits_f32,
    const TreeDeltaPenaltyParams& p,
    uint u) {
    if (u == 0u || u >= p.width || u >= 8u) {
        return;
    }
    uint uniq_tok[8];
    uint uniq_prior[8];
    uint uniq_delta[8];
    uint n_uniq = 0u;

    int cur = int(u);
    for (uint hops = 0u; hops < 8u && cur > 0; ++hops) {
        const uint tid = p.verify_toks[cur];
        const uint prior = p.prior_counts[cur];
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

    const usize row_base = usize(u) * usize(p.v);
    for (uint j = 0u; j < n_uniq; ++j) {
        const usize idx = row_base + usize(uniq_tok[j]);
        float l = logits_f32[idx];
        if (!is_finite(l)) {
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

__device__ __forceinline__ void tree_verify_sample_w8(
    const uchar* __restrict__ logits_raw,
    const BatchedSampleSlotDesc* __restrict__ slot_descs,
    const uint* __restrict__ vocab_map,
    uint* __restrict__ out_tok_ids,
    const SpecTreeSampleW8& tp,
    uint u) {
    __shared__ float sg_max[NSG];
    __shared__ uint sg_idx[NSG];
    __shared__ uint hist_cnt[NBINS];
    __shared__ float hist_prob[NBINS];
    __shared__ float tg_delta_cut;
    __shared__ float tg_child_w[8];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    if (u >= tp.width || u >= 8u) {
        return;
    }

    const bool use_vm = (tp.use_vocab_map & 1u) != 0u;
    const uint is_f32 = (tp.use_vocab_map >> 1u) & 1u;

    const BatchedSampleSlotDesc sd = slot_descs[u];
    const usize row_base = usize(u) * usize(tp.v);

    float my_best = neg_inf();
    uint my_arg = 0u;
    scan_row(logits_raw, row_base, tp.v, is_f32, tid, [&](uint i, float v) {
        if (v > my_best) {
            my_best = v;
            my_arg = i;
        }
        return false;
    });
    float max_logit = neg_inf();
    uint argmax_id = 0u;
    block_argmax_kv(my_best, my_arg, lane, sg_id, sg_max, sg_idx, max_logit, argmax_id);
    const uint argmax_orig = (use_vm && argmax_id < tp.v) ? vocab_map[argmax_id] : argmax_id;

    if (sd.inv_temp <= 0.0f || !is_finite(max_logit)) {
        if (tid == 0u) {
            out_tok_ids[u] = argmax_orig;
        }
        return;
    }

    hist_cnt[tid] = 0u;
    hist_prob[tid] = 0.0f;
    if (tid < 8u) {
        tg_child_w[tid] = 0.0f;
    }
    threadgroup_barrier_all();

    const float min_p_cut = (sd.min_p > 0.0f && sd.min_p < 1.0f) ? (-logf(sd.min_p)) : 1e9f;
    float local_sum = 0.0f;
    scan_row(logits_raw, row_base, tp.v, is_f32, tid, [&](uint, float val) {
        if (is_finite(val)) {
            const float delta = (max_logit - val) * sd.inv_temp;
            local_sum += expf(-delta);
            if (delta <= min_p_cut) {
                const uint bin = (delta >= MAX_DELTA) ? (NBINS - 1u) : uint(delta * BIN_SCALE);
                atomicAdd(&hist_cnt[bin], 1u);
            }
        }
        return false;
    });
    const float total_sum = fmaxf(block_sum(local_sum, sg_max, lane, sg_id), 1e-30f);

    const uint bin_c = hist_cnt[tid];
    hist_prob[tid] = float(bin_c) * expf(-(float(tid) + 0.5f) / BIN_SCALE);
    threadgroup_barrier_all();

    if (tid == 0u) {
        SampleParams tmp{};
        tmp.top_k = sd.top_k;
        tmp.top_p = sd.top_p;
        tg_delta_cut = histogram_cutoff(hist_cnt, hist_prob, tmp, total_sum, min_p_cut);
    }
    threadgroup_barrier_all();
    const float delta_cut = tg_delta_cut;

    const uint m = min(tp.child_count[u], 7u);
    uint c_tok[7];
#pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        c_tok[j] = (j < m) ? tp.child_toks[u][j] : MTP_EMPTY_TOK;
    }

    float my_kept = 0.0f;
    float best_comp_g = neg_inf();
    uint best_comp_tok = argmax_orig;
    const uint comp_salt = tp.stage_salt ^ 0x5A5A5A5Au;

    scan_row(logits_raw, row_base, tp.v, is_f32, tid, [&](uint i, float val) {
        if (is_finite(val)) {
            const float delta = (max_logit - val) * sd.inv_temp;
            if (delta <= delta_cut) {
                const float w = expf(-delta);
                my_kept += w;
                const uint orig = use_vm ? vocab_map[i] : i;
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
                    const float u_g = philox_u01(sd.rng_seed, comp_salt, orig);
                    const float g_key = -delta - logf(-logf(u_g));
                    if (g_key > best_comp_g) {
                        best_comp_g = g_key;
                        best_comp_tok = orig;
                    }
                }
            }
        }
        return false;
    });

    const float kept_total = fmaxf(block_sum(my_kept, sg_max, lane, sg_id), 1e-30f);
    float comp_max = neg_inf();
    uint comp_tok = argmax_orig;
    block_argmax_kv(best_comp_g, best_comp_tok, lane, sg_id, sg_max, sg_idx, comp_max, comp_tok);
    threadgroup_barrier_all();

    if (tid == 0u) {
        float child_sum = 0.0f;
        uint last_pos_j = 0u;
        for (uint j = 0u; j < m; ++j) {
            if (tg_child_w[j] > 0.0f) {
                child_sum += tg_child_w[j];
                last_pos_j = j;
            }
        }
        const float u_acc = philox_u01(sd.rng_seed, tp.stage_salt ^ 0xA5A5A5A5u, u);
        const float target_mass = u_acc * kept_total;
        if (child_sum > 0.0f && (target_mass < child_sum || !is_finite(comp_max))) {
            const float draw_mass = fminf(target_mass, child_sum);
            float cum = 0.0f;
            uint picked = last_pos_j;
            for (uint j = 0u; j < m; ++j) {
                const float wj = tg_child_w[j];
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
            out_tok_ids[u] = is_finite(comp_max) ? comp_tok : argmax_orig;
        }
    }
}

}  // namespace sampler_detail

Q4_KERNEL logits_apply_tree_delta_penalties_native(
    Q4_GRID_PARAM, float* __restrict__ logits_f32,
    const sampler_detail::TreeDeltaPenaltyParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    sampler_detail::apply_tree_delta_penalties(logits_f32, p, thread_position_in_grid().x);
}

// Grid (threadgroups): (width, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_tree_verify_sample_w8_native(
    Q4_GRID_PARAM, const uchar* __restrict__ logits_raw,
    const sampler_detail::BatchedSampleSlotDesc* __restrict__ slot_descs,
    const uint* __restrict__ vocab_map, uint* __restrict__ out_tok_ids,
    const sampler_detail::SpecTreeSampleW8 tp) {
    (void)q4_threads_per_grid;
    sampler_detail::tree_verify_sample_w8(logits_raw, slot_descs, vocab_map, out_tok_ids, tp,
                                          threadgroup_position_in_grid().x);
}
