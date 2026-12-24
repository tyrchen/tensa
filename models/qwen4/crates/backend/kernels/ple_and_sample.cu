// CUDA port of crates/metal-runtime/shaders/ple_and_sample.metal.
//   1. ple_ngram_hash_lookup_native: exact 64-bit n-gram hashes for every PLE head + affine
//      dequantized (3/4/8-bit) embedding lookup into emb_out[S, num_heads * head_dim], plus the
//      rolling token-tail update.
//   2. ple_gate_norm_native: key/query RMSNorm + signed-sqrt sigmoid gate + norm-conv input.
//   3. ple_short_conv_add_native: dilated causal conv1d + SiLU + residual add into hidden, plus
//      the conv state update.
//   4. gpu_argmax_bf16_native: per-row argmax over bf16 logits (lowest index wins ties).
#include "common.cuh"

namespace ple_and_sample_detail {

typedef unsigned long long usize;

// Byte-identical to the Rust #[repr(C)] PleHashParams (MSL long == 64-bit, 8-byte aligned).
struct PleHashParams {
    uint S;
    uint ngram_size;
    uint heads_per_ngram;
    uint num_heads;
    uint head_dim;
    uint bits;
    uint group_size;
    uint _pad0;
    long long eos_token_id;
    float weight_scale;
    uint _pad1;
};

// Byte-identical to the Rust #[repr(C)] PleGateParams.
struct PleGateParams {
    uint S;
    uint HC;
    uint D;
    uint conv_k;
    uint dilation;
    float eps;
};

// Matches the launcher-local #[repr(C)] ArgmaxParams.
struct ArgmaxParams {
    uint S;
    uint V;
    uint use_vocab_map;
};

constexpr uint ARGMAX_THREADS = 256;
// 16-byte logit loads each argmax thread keeps in flight.
constexpr uint ARGMAX_UNROLL = 8;
constexpr uint ARGMAX_MB_BLOCKS = 128;

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }

__device__ __forceinline__ void ngram_hash_lookup(
    const int* __restrict__ prev_tail, const int* __restrict__ token_ids,
    const long long* __restrict__ mults, const long long* __restrict__ head_sizes,
    const long long* __restrict__ head_row_offs, const uchar* __restrict__ table_w,
    const bfloat* __restrict__ table_s, const bfloat* __restrict__ table_b,
    bfloat* __restrict__ emb_out, int* __restrict__ new_tail, const PleHashParams& p, uint d,
    uint h, uint s) {
    const uint prev_len = p.ngram_size - 1;
    // Rolling tail update on the last sequence position (head 0, first prev_len threads).
    if (s == p.S - 1 && h == 0 && d < prev_len) {
        const int src_idx = int(p.S) - int(prev_len) + int(d);
        new_tail[d] = (src_idx < 0) ? prev_tail[src_idx + int(prev_len)] : token_ids[src_idx];
    }

    // Exact n-gram hash for head h (target order 1..ngram_size-1).
    const uint target_order = 1 + (h / p.heads_per_ngram);
    const long long t0 = static_cast<long long>(token_ids[s]);
    long long mixed = t0 * mults[0];
    long long prev_tok = t0;
    for (uint order = 1; order <= target_order; ++order) {
        const int src_idx = int(s) - int(order);
        const long long raw_older = (src_idx < 0)
            ? static_cast<long long>(prev_tail[src_idx + int(prev_len)])
            : static_cast<long long>(token_ids[src_idx]);
        const long long tok =
            (order >= 2 && prev_tok == p.eos_token_id) ? p.eos_token_id : raw_older;
        prev_tok = tok;
        mixed = mixed ^ (tok * mults[order]);
    }
    const long long sz = head_sizes[h];
    long long r = mixed % sz;
    if (r < 0) {
        r += sz;
    }

    const usize global_row = static_cast<usize>(head_row_offs[h] + r);
    const usize row_bytes = (usize(p.head_dim) * usize(p.bits)) >> 3;
    const uint n_groups = p.head_dim / p.group_size;
    const uint g_idx = d / p.group_size;

    const uchar* wp = table_w + global_row * row_bytes;
    uint q = 0;
    if (p.bits == 4) {
        const uint bv = wp[d >> 1];
        q = (d & 1) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
    } else if (p.bits == 3) {
        const uint grp = d >> 3;
        const uint rem = d & 7u;
        const uchar* ptr = wp + grp * 3u;
        const uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
        q = (bits24 >> (rem * 3u)) & 0x7u;
    } else if (p.bits == 8) {
        q = uint(wp[d]);
    }
    const float sc = table_s[global_row * usize(n_groups) + g_idx];
    const float bi = table_b[global_row * usize(n_groups) + g_idx];
    const float val = fmaf(float(q), sc, bi) * p.weight_scale;

    emb_out[usize(s) * usize(p.num_heads * p.head_dim) + usize(h) * usize(p.head_dim) + d] =
        bfloat(val);
}

// Eight bf16 values from one 16-byte load.
struct Bf16x8 {
    float v[8];
};

__device__ __forceinline__ Bf16x8 load_bf16x8(const bfloat* ptr) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    const uint w[4] = {raw.x, raw.y, raw.z, raw.w};
    Bf16x8 out;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        out.v[2 * i] = __uint_as_float(w[i] << 16);
        out.v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
    return out;
}

__device__ __forceinline__ void store_bf16x8(bfloat* ptr, const float (&v)[8]) {
    uint w[4];
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint lo = q4_f32_to_bf16(v[2 * i]);
        const uint hi = q4_f32_to_bf16(v[2 * i + 1]);
        w[i] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4*>(ptr) = make_uint4(w[0], w[1], w[2], w[3]);
}

// Signed-sqrt sigmoid gate from the raw key/query dot product.
__device__ __forceinline__ float signed_sqrt_sigmoid(float g_raw) {
    const float g_sign = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    const float g_signed = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * g_sign;
    return 1.0f / (1.0f + expf(-g_signed));
}

// One warp per (stream c, token s), scalar loads: any D and alignment.
__device__ __forceinline__ void gate_norm_scalar(const bfloat* __restrict__ key_raw,
                                                 const bfloat* __restrict__ val_raw,
                                                 const bfloat* __restrict__ hidden,
                                                 const bfloat* __restrict__ w_key,
                                                 const bfloat* __restrict__ w_query,
                                                 const bfloat* __restrict__ w_conv,
                                                 bfloat* __restrict__ gated_out,
                                                 bfloat* __restrict__ conv_in_out,
                                                 const PleGateParams& p, usize base, usize v_base,
                                                 usize w_base, uint lane) {
    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        const float kv = key_raw[base + d];
        const float qv = hidden[base + d];
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
    }
    const float inv_k = rsqrtf(simd_sum(k_sq) / float(p.D) + p.eps);
    const float inv_q = rsqrtf(simd_sum(q_sq) / float(p.D) + p.eps);

    float dot = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        const float kn = float(key_raw[base + d]) * inv_k * float(w_key[w_base + d]);
        const float qn = float(hidden[base + d]) * inv_q * float(w_query[w_base + d]);
        dot = fmaf(kn, qn, dot);
    }
    const float g_sig = signed_sqrt_sigmoid(simd_sum(dot) * rsqrtf(float(p.D)));

    float g_sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        const bfloat gv = bfloat(g_sig * float(val_raw[v_base + d]));
        gated_out[base + d] = gv;
        const float gvf = gv;
        g_sq = fmaf(gvf, gvf, g_sq);
    }
    const float inv_g = rsqrtf(simd_sum(g_sq) / float(p.D) + p.eps);
    for (uint d = lane; d < p.D; d += 32) {
        const float cv = float(gated_out[base + d]) * inv_g * float(w_conv[w_base + d]);
        conv_in_out[base + d] = bfloat(cv);
    }
}

// Same math with 16-byte loads (each lane owns 8 consecutive values per 256-wide step) and
// unrolled passes, so a single warp keeps many loads in flight: the launch has only HC * S warps,
// so the scalar version is bound by one memory round trip per element.
__device__ __forceinline__ void gate_norm_vec8(const bfloat* __restrict__ key_raw,
                                               const bfloat* __restrict__ val_raw,
                                               const bfloat* __restrict__ hidden,
                                               const bfloat* __restrict__ w_key,
                                               const bfloat* __restrict__ w_query,
                                               const bfloat* __restrict__ w_conv,
                                               bfloat* __restrict__ gated_out,
                                               bfloat* __restrict__ conv_in_out,
                                               const PleGateParams& p, usize base, usize v_base,
                                               usize w_base, uint lane) {
    constexpr uint STEP = 256;
    constexpr uint UNROLL = 4;
    float k_sq = 0.0f;
    float q_sq = 0.0f;
#pragma unroll UNROLL
    for (uint d = lane * 8; d < p.D; d += STEP) {
        const Bf16x8 k = load_bf16x8(key_raw + base + d);
        const Bf16x8 q = load_bf16x8(hidden + base + d);
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            k_sq = fmaf(k.v[i], k.v[i], k_sq);
            q_sq = fmaf(q.v[i], q.v[i], q_sq);
        }
    }
    const float inv_k = rsqrtf(simd_sum(k_sq) / float(p.D) + p.eps);
    const float inv_q = rsqrtf(simd_sum(q_sq) / float(p.D) + p.eps);

    // Normalized key/query products, element by element exactly as the scalar (and Metal) kernel.
    float dot = 0.0f;
#pragma unroll UNROLL
    for (uint d = lane * 8; d < p.D; d += STEP) {
        const Bf16x8 k = load_bf16x8(key_raw + base + d);
        const Bf16x8 q = load_bf16x8(hidden + base + d);
        const Bf16x8 wk = load_bf16x8(w_key + w_base + d);
        const Bf16x8 wq = load_bf16x8(w_query + w_base + d);
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float kn = k.v[i] * inv_k * wk.v[i];
            const float qn = q.v[i] * inv_q * wq.v[i];
            dot = fmaf(kn, qn, dot);
        }
    }
    const float g_sig = signed_sqrt_sigmoid(simd_sum(dot) * rsqrtf(float(p.D)));

    float g_sq = 0.0f;
#pragma unroll UNROLL
    for (uint d = lane * 8; d < p.D; d += STEP) {
        const Bf16x8 v = load_bf16x8(val_raw + v_base + d);
        float g[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            g[i] = float(bfloat(g_sig * v.v[i]));
            g_sq = fmaf(g[i], g[i], g_sq);
        }
        store_bf16x8(gated_out + base + d, g);
    }
    const float inv_g = rsqrtf(simd_sum(g_sq) / float(p.D) + p.eps);
#pragma unroll UNROLL
    for (uint d = lane * 8; d < p.D; d += STEP) {
        // Recompute the gated values (bit-identical to the stores above) instead of reading the
        // just-written global memory back.
        const Bf16x8 v = load_bf16x8(val_raw + v_base + d);
        const Bf16x8 wc = load_bf16x8(w_conv + w_base + d);
        float c[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            c[i] = float(bfloat(g_sig * v.v[i])) * inv_g * wc.v[i];
        }
        store_bf16x8(conv_in_out + base + d, c);
    }
}

// One warp per (stream c, token s).
__device__ __forceinline__ void gate_norm(const bfloat* __restrict__ key_raw,
                                          const bfloat* __restrict__ val_raw,
                                          const bfloat* __restrict__ hidden,
                                          const bfloat* __restrict__ w_key,
                                          const bfloat* __restrict__ w_query,
                                          const bfloat* __restrict__ w_conv,
                                          bfloat* __restrict__ gated_out,
                                          bfloat* __restrict__ conv_in_out,
                                          const PleGateParams& p, uint lane, uint c, uint s) {
    const usize base = (usize(s) * usize(p.HC) + usize(c)) * usize(p.D);
    const usize v_base = usize(s) * usize(p.D);
    const usize w_base = usize(c) * usize(p.D);
    const bool aligned =
        ((reinterpret_cast<usize>(key_raw) | reinterpret_cast<usize>(val_raw) |
          reinterpret_cast<usize>(hidden) | reinterpret_cast<usize>(w_key) |
          reinterpret_cast<usize>(w_query) | reinterpret_cast<usize>(w_conv) |
          reinterpret_cast<usize>(gated_out) | reinterpret_cast<usize>(conv_in_out)) &
         15u) == 0;
    if (aligned && p.D % 256 == 0) {
        gate_norm_vec8(key_raw, val_raw, hidden, w_key, w_query, w_conv, gated_out, conv_in_out,
                       p, base, v_base, w_base, lane);
    } else {
        gate_norm_scalar(key_raw, val_raw, hidden, w_key, w_query, w_conv, gated_out,
                         conv_in_out, p, base, v_base, w_base, lane);
    }
}

__device__ __forceinline__ void short_conv_add(const bfloat* __restrict__ conv_in,
                                               const bfloat* __restrict__ gated,
                                               const bfloat* __restrict__ prev_conv_state,
                                               const bfloat* __restrict__ conv_w,
                                               bfloat* __restrict__ new_conv_state,
                                               bfloat* __restrict__ hidden_inout,
                                               const PleGateParams& p, uint ch, uint s) {
    const uint dim = p.HC * p.D;
    const uint keep = (p.conv_k - 1) * p.dilation;
    const bfloat* cw = conv_w + usize(ch) * usize(p.conv_k);

    float acc = 0.0f;
    for (uint k = 0; k < p.conv_k; ++k) {
        const int t_in = int(s) - int((p.conv_k - 1 - k) * p.dilation);
        const float tap = (t_in < 0)
            ? float(prev_conv_state[usize(t_in + int(keep)) * usize(dim) + ch])
            : float(conv_in[usize(t_in) * usize(dim) + ch]);
        acc = fmaf(tap, float(cw[k]), acc);
    }
    const float sc_v = acc / (1.0f + expf(-acc));
    const usize idx = usize(s) * usize(dim) + ch;
    hidden_inout[idx] = bfloat(float(hidden_inout[idx]) + float(gated[idx]) + sc_v);

    if (s == p.S - 1) {
        for (uint j = 0; j < keep; ++j) {
            const int t_src = int(p.S) - int(keep) + int(j);
            new_conv_state[usize(j) * usize(dim) + ch] =
                (t_src < 0) ? prev_conv_state[usize(t_src + int(keep)) * usize(dim) + ch]
                            : conv_in[usize(t_src) * usize(dim) + ch];
        }
    }
}

__device__ __forceinline__ void argmax_bf16(const bfloat* __restrict__ logits,
                                            uint* __restrict__ out_ids,
                                            const uint* __restrict__ vocab_map,
                                            const ArgmaxParams& p, uint s) {
    __shared__ float tg_vals[ARGMAX_THREADS / 32];
    __shared__ uint tg_idxs[ARGMAX_THREADS / 32];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // uniform across the block
    }

    const bfloat* row = logits + usize(s) * usize(p.V);
    float best_v = neg_inf();
    uint best_i = 0;

    // Main body: 16-byte loads of 8 logits, ARGMAX_UNROLL of them in flight per thread, each
    // tracked by its own (value, index) slot; slots merge with the lowest index winning ties.
    const bool aligned = (reinterpret_cast<usize>(row) & 15u) == 0;
    const uint v8 = aligned ? (p.V & ~7u) : 0u;
    {
        float slot_v[ARGMAX_UNROLL];
        uint slot_i[ARGMAX_UNROLL];
#pragma unroll
        for (uint u = 0; u < ARGMAX_UNROLL; ++u) {
            slot_v[u] = neg_inf();
            slot_i[u] = 0;
        }
        constexpr uint STEP = ARGMAX_THREADS * 8;
        for (uint base = tid * 8; base < v8; base += STEP * ARGMAX_UNROLL) {
#pragma unroll
            for (uint u = 0; u < ARGMAX_UNROLL; ++u) {
                const uint i = base + u * STEP;
                const bool ok = i < v8;
                const uint4 q = __ldg(reinterpret_cast<const uint4*>(row + (ok ? i : 0u)));
                const uint w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    const ushort bits = static_cast<ushort>((j & 1u) ? (w[j >> 1] >> 16) : (w[j >> 1] & 0xFFFFu));
                    const float f = q4_bf16_to_f32(bits);
                    if (ok && f > slot_v[u]) {
                        slot_v[u] = f;
                        slot_i[u] = i + j;
                    }
                }
            }
        }
#pragma unroll
        for (uint u = 0; u < ARGMAX_UNROLL; ++u) {
            if (slot_v[u] > best_v || (slot_v[u] == best_v && slot_i[u] < best_i)) {
                best_v = slot_v[u];
                best_i = slot_i[u];
            }
        }
    }
    for (uint i = v8 + tid; i < p.V; i += ARGMAX_THREADS) {
        const float f = row[i];
        if (f > best_v) { best_v = f; best_i = i; }
    }

    const float sg_max = simd_max(best_v);
    const uint cand = (best_v == sg_max) ? best_i : p.V;
    const uint sg_win = simd_min(cand);
    if (lane == 0) {
        tg_vals[sg_idx] = sg_max;
        tg_idxs[sg_idx] = sg_win;
    }
    threadgroup_barrier_all();

    if (sg_idx == 0) {
        constexpr uint WARPS = ARGMAX_THREADS / 32;
        const float v = (lane < WARPS) ? tg_vals[lane] : neg_inf();
        const uint id = (lane < WARPS) ? tg_idxs[lane] : p.V;
        const float g_max = simd_max(v);
        const uint c2 = (v == g_max) ? id : p.V;
        const uint winner = simd_min(c2);
        if (lane == 0) {
            out_ids[s] = (p.use_vocab_map != 0u && winner < p.V) ? vocab_map[winner] : winner;
        }
    }
}

// Multi-block single-launch argmax over bf16 logits (lowest index wins ties, bit-identical to
// argmax_bf16). Grid (threadgroups): (128, S, 1), block (256, 1, 1). Each block scans a contiguous
// chunk of V, writes its (best_v, best_i) to scratch, and the last block (via atomicAdd on
// done[s], immediately reset to 0 for CUDA Graph replay) reduces all 128 partial winners.
__device__ __forceinline__ void argmax_bf16_multiblock(const bfloat* __restrict__ logits,
                                                       uint* __restrict__ out_ids,
                                                       const uint* __restrict__ vocab_map,
                                                       float* __restrict__ partial_vals,
                                                       uint* __restrict__ partial_idxs,
                                                       uint* __restrict__ done,
                                                       const ArgmaxParams& p, uint blk, uint s) {
    __shared__ float tg_vals[ARGMAX_THREADS / 32];
    __shared__ uint tg_idxs[ARGMAX_THREADS / 32];
    __shared__ bool is_last;

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();
    if (s >= p.S) {
        return;  // block-uniform
    }

    const bfloat* row = logits + usize(s) * usize(p.V);
    const uint chunk = ((p.V + ARGMAX_MB_BLOCKS - 1u) / ARGMAX_MB_BLOCKS + 7u) & ~7u;
    const uint start = min(blk * chunk, p.V);
    const uint end = min(start + chunk, p.V);

    float best_v = neg_inf();
    uint best_i = p.V;

    const bool aligned = (reinterpret_cast<usize>(row) & 15u) == 0;
    const uint vec_end = aligned ? (end & ~7u) : start;
    if (aligned && start < vec_end) {
        for (uint i = start + tid * 8u; i < vec_end; i += ARGMAX_THREADS * 8u) {
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(row + i));
            const uint w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (uint j = 0; j < 8; ++j) {
                const ushort bits =
                    static_cast<ushort>((j & 1u) ? (w[j >> 1] >> 16) : (w[j >> 1] & 0xFFFFu));
                const float f = q4_bf16_to_f32(bits);
                if (f > best_v || (f == best_v && (i + j) < best_i)) {
                    best_v = f;
                    best_i = i + j;
                }
            }
        }
    }
    for (uint i = vec_end + tid; i < end; i += ARGMAX_THREADS) {
        const float f = row[i];
        if (f > best_v || (f == best_v && i < best_i)) {
            best_v = f;
            best_i = i;
        }
    }

    const float sg_max = simd_max(best_v);
    const uint cand = (best_v == sg_max) ? best_i : p.V;
    const uint sg_win = simd_min(cand);
    if (lane == 0) {
        tg_vals[sg_idx] = sg_max;
        tg_idxs[sg_idx] = sg_win;
    }
    threadgroup_barrier_all();

    if (sg_idx == 0) {
        constexpr uint WARPS = ARGMAX_THREADS / 32;
        const float v = (lane < WARPS) ? tg_vals[lane] : neg_inf();
        const uint id = (lane < WARPS) ? tg_idxs[lane] : p.V;
        const float b_max = simd_max(v);
        const uint c2 = (v == b_max) ? id : p.V;
        const uint b_win = simd_min(c2);
        if (lane == 0) {
            const usize slot = usize(s) * usize(ARGMAX_MB_BLOCKS) + usize(blk);
            partial_vals[slot] = b_max;
            partial_idxs[slot] = b_win;
            __threadfence();
            const uint prev = atomicAdd(&done[s], 1u);
            is_last = (prev == ARGMAX_MB_BLOCKS - 1u);
            if (is_last) {
                atomicExch(&done[s], 0u);
            }
        }
    }
    threadgroup_barrier_all();

    if (!is_last) {
        return;
    }

    // Last block reduces the 128 partial winners using coherent L2 loads (bypass L1).
    float pv = neg_inf();
    uint pi = p.V;
    if (tid < ARGMAX_MB_BLOCKS) {
        const usize slot = usize(s) * usize(ARGMAX_MB_BLOCKS) + usize(tid);
        pv = q4q::q4_ldcg_f32(partial_vals + slot);
        pi = q4q::q4_ldcg_u32(partial_idxs + slot);
    }
    const float w_max = simd_max(pv);
    const uint w_cand = (pv == w_max) ? pi : p.V;
    const uint w_win = simd_min(w_cand);
    if (lane == 0) {
        tg_vals[sg_idx] = w_max;
        tg_idxs[sg_idx] = w_win;
    }
    threadgroup_barrier_all();

    if (sg_idx == 0) {
        constexpr uint WARPS = ARGMAX_THREADS / 32;
        const float v = (lane < WARPS) ? tg_vals[lane] : neg_inf();
        const uint id = (lane < WARPS) ? tg_idxs[lane] : p.V;
        const float g_max = simd_max(v);
        const uint c2 = (v == g_max) ? id : p.V;
        const uint winner = simd_min(c2);
        if (lane == 0) {
            out_ids[s] = (p.use_vocab_map != 0u && winner < p.V) ? vocab_map[winner] : winner;
        }
    }
}

}  // namespace ple_and_sample_detail

// Grid: (head_dim, num_heads, S) threads, block (min(head_dim, 128), 1, 1).
Q4_KERNEL ple_ngram_hash_lookup_native(Q4_GRID_PARAM, const int* __restrict__ prev_tail,
                                       const int* __restrict__ token_ids,
                                       const long long* __restrict__ mults,
                                       const long long* __restrict__ head_sizes,
                                       const long long* __restrict__ head_row_offs,
                                       const uchar* __restrict__ table_w,
                                       const bfloat* __restrict__ table_s,
                                       const bfloat* __restrict__ table_b,
                                       bfloat* __restrict__ emb_out, int* __restrict__ new_tail,
                                       const ple_and_sample_detail::PleHashParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.head_dim || gid.y >= p.num_heads || gid.z >= p.S) {
        return;
    }
    ple_and_sample_detail::ngram_hash_lookup(prev_tail, token_ids, mults, head_sizes,
                                             head_row_offs, table_w, table_s, table_b, emb_out,
                                             new_tail, p, gid.x, gid.y, gid.z);
}

// Grid: (32, HC, S) threads, block (32, HC, 1): one warp per (stream, token).
Q4_KERNEL ple_gate_norm_native(Q4_GRID_PARAM, const bfloat* __restrict__ key_raw,
                               const bfloat* __restrict__ val_raw,
                               const bfloat* __restrict__ hidden,
                               const bfloat* __restrict__ w_key,
                               const bfloat* __restrict__ w_query,
                               const bfloat* __restrict__ w_conv, bfloat* __restrict__ gated_out,
                               bfloat* __restrict__ conv_in_out,
                               const ple_and_sample_detail::PleGateParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;  // warp-uniform: blockDim.x == 32
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.y >= p.HC || gid.z >= p.S) {
        return;
    }
    ple_and_sample_detail::gate_norm(key_raw, val_raw, hidden, w_key, w_query, w_conv, gated_out,
                                     conv_in_out, p, thread_index_in_simdgroup(), gid.y, gid.z);
}

// Grid: (HC * D, S, 1) threads, block (min(HC * D, 256), 1, 1).
Q4_KERNEL ple_short_conv_add_native(Q4_GRID_PARAM, const bfloat* __restrict__ conv_in,
                                    const bfloat* __restrict__ gated,
                                    const bfloat* __restrict__ prev_conv_state,
                                    const bfloat* __restrict__ conv_w,
                                    bfloat* __restrict__ new_conv_state,
                                    bfloat* __restrict__ hidden_inout,
                                    const ple_and_sample_detail::PleGateParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= p.HC * p.D || gid.y >= p.S) {
        return;
    }
    ple_and_sample_detail::short_conv_add(conv_in, gated, prev_conv_state, conv_w, new_conv_state,
                                          hidden_inout, p, gid.x, gid.y);
}

// Grid (threadgroups): (S, 1, 1), block (256, 1, 1).
Q4_KERNEL gpu_argmax_bf16_native(Q4_GRID_PARAM, const bfloat* __restrict__ logits,
                                 uint* __restrict__ out_ids, const uint* __restrict__ vocab_map,
                                 const ple_and_sample_detail::ArgmaxParams p) {
    (void)q4_threads_per_grid;
    ple_and_sample_detail::argmax_bf16(logits, out_ids, vocab_map, p,
                                       threadgroup_position_in_grid().x);
}

// Grid (threadgroups): (128, S, 1), block (256, 1, 1).
Q4_KERNEL gpu_argmax_bf16_multiblock_native(Q4_GRID_PARAM, const bfloat* __restrict__ logits,
                                            uint* __restrict__ out_ids,
                                            const uint* __restrict__ vocab_map,
                                            float* __restrict__ partial_vals,
                                            uint* __restrict__ partial_idxs,
                                            uint* __restrict__ done,
                                            const ple_and_sample_detail::ArgmaxParams p) {
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    ple_and_sample_detail::argmax_bf16_multiblock(logits, out_ids, vocab_map, partial_vals,
                                                  partial_idxs, done, p, tgid.x, tgid.y);
}

namespace ple_and_sample_detail {

// Byte-identical to Rust `#[repr(C)] PleSlotDesc` (32 bytes, 8-byte aligned).
struct PleSlotDesc {
    unsigned long long prev_tail;
    unsigned long long new_tail;
    unsigned long long prev_conv;
    unsigned long long new_conv;
};

}  // namespace ple_and_sample_detail

// Batched pointer-table PLE n-gram hash lookup for B independent slots in ONE launch.
// Grid: (head_dim, num_heads, B) threads, block (min(head_dim, 128), 1, 1).
Q4_KERNEL ple_ngram_hash_lookup_batched_native(Q4_GRID_PARAM,
                                               const ple_and_sample_detail::PleSlotDesc* __restrict__ slots,
                                               const int* __restrict__ token_ids,
                                               const long long* __restrict__ mults,
                                               const long long* __restrict__ head_sizes,
                                               const long long* __restrict__ head_row_offs,
                                               const uchar* __restrict__ table_w,
                                               const bfloat* __restrict__ table_s,
                                               const bfloat* __restrict__ table_b,
                                               bfloat* __restrict__ emb_out,
                                               const ple_and_sample_detail::PleHashParams p) {
    using namespace ple_and_sample_detail;
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    const uint b = gid.z;
    if (gid.x >= p.head_dim || gid.y >= p.num_heads || b >= p.S) {
        return;
    }
    const PleSlotDesc desc = slots[b];
    PleHashParams lp = p;
    lp.S = 1u;
    ngram_hash_lookup(
        reinterpret_cast<const int*>(desc.prev_tail),
        token_ids + b,
        mults,
        head_sizes,
        head_row_offs,
        table_w,
        table_s,
        table_b,
        emb_out + usize(b) * usize(p.num_heads * p.head_dim),
        reinterpret_cast<int*>(desc.new_tail),
        lp,
        gid.x,
        gid.y,
        0u
    );
}

// Batched pointer-table PLE dilated short-conv1d + SiLU + residual add for B slots in ONE launch.
// Grid: (HC * D, B, 1) threads, block (min(HC * D, 256), 1, 1).
Q4_KERNEL ple_short_conv_add_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ conv_in,
                                            const bfloat* __restrict__ gated,
                                            const ple_and_sample_detail::PleSlotDesc* __restrict__ slots,
                                            const bfloat* __restrict__ conv_w,
                                            bfloat* __restrict__ hidden_inout,
                                            const ple_and_sample_detail::PleGateParams p) {
    using namespace ple_and_sample_detail;
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    const uint b = gid.y;
    if (gid.x >= p.HC * p.D || b >= p.S) {
        return;
    }
    const PleSlotDesc desc = slots[b];
    PleGateParams lp = p;
    lp.S = 1u;
    const usize row_elems = usize(p.HC) * usize(p.D);
    short_conv_add(
        conv_in + usize(b) * row_elems,
        gated + usize(b) * row_elems,
        reinterpret_cast<const bfloat*>(desc.prev_conv),
        conv_w,
        reinterpret_cast<bfloat*>(desc.new_conv),
        hidden_inout + usize(b) * row_elems,
        lp,
        gid.x,
        0u
    );
}

namespace ple_and_sample_detail {
struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};
}  // namespace ple_and_sample_detail

Q4_KERNEL ple_ngram_hash_lookup_tree_w8_native(
    Q4_GRID_PARAM,
    const int* __restrict__ prev_tail,
    const int* __restrict__ token_ids,
    const long long* __restrict__ mults,
    const long long* __restrict__ head_sizes,
    const long long* __restrict__ head_row_offs,
    const uchar* __restrict__ table_w,
    const bfloat* __restrict__ table_s,
    const bfloat* __restrict__ table_b,
    bfloat* __restrict__ emb_out,
    const ple_and_sample_detail::PleHashParams p,
    const ple_and_sample_detail::SpecTreeMetaW8 tree
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (d >= p.head_dim || h >= p.num_heads || s >= tree.width || s >= p.S) return;

    const uint prev_len = p.ngram_size - 1u;
    const uint target_order = 1u + (h / p.heads_per_ngram);
    const long long t0 = static_cast<long long>(token_ids[s]);
    long long mixed = t0 * mults[0];
    long long prev_tok = t0;
    int cur = int(s);
    uint underflow = 0u;
    for (uint order = 1u; order <= target_order; ++order) {
        if (cur >= 0) {
            cur = tree.parent[cur];
            if (cur < 0) underflow = 1u;
        } else {
            underflow += 1u;
        }
        const long long raw_older = (cur >= 0)
            ? static_cast<long long>(token_ids[cur])
            : static_cast<long long>(prev_tail[prev_len - underflow]);
        const long long tok = (order >= 2u && prev_tok == p.eos_token_id) ? p.eos_token_id : raw_older;
        prev_tok = tok;
        mixed ^= (tok * mults[order]);
    }
    const long long sz = head_sizes[h];
    long long r = mixed % sz;
    if (r < 0) r += sz;

    const size_t global_row = static_cast<size_t>(head_row_offs[h] + r);
    const size_t row_bytes = (size_t(p.head_dim) * size_t(p.bits)) >> 3;
    const uint n_groups = p.head_dim / p.group_size;
    const uint g_idx = d / p.group_size;

    const uchar* wp = table_w + global_row * row_bytes;
    uint q = 0u;
    if (p.bits == 4u) {
        const uchar bv = wp[d >> 1];
        q = (d & 1u) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
    } else if (p.bits == 3u) {
        const uint grp = d >> 3;
        const uint rem = d & 7u;
        const uchar* ptr = wp + grp * 3u;
        const uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
        q = (bits24 >> (rem * 3u)) & 0x7u;
    } else if (p.bits == 8u) {
        q = uint(wp[d]);
    }
    const float sc = float(table_s[global_row * size_t(n_groups) + g_idx]);
    const float bi = float(table_b[global_row * size_t(n_groups) + g_idx]);
    const float val = fmaf(float(q), sc, bi) * p.weight_scale;
    emb_out[size_t(s) * size_t(p.num_heads * p.head_dim) + size_t(h) * size_t(p.head_dim) + d] = bfloat(val);
}

Q4_KERNEL ple_short_conv_add_tree_w8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ conv_in,
    const bfloat* __restrict__ gated,
    const bfloat* __restrict__ prev_conv_state,
    const bfloat* __restrict__ conv_w,
    bfloat* __restrict__ hidden_inout,
    const ple_and_sample_detail::PleGateParams p,
    const ple_and_sample_detail::SpecTreeMetaW8 tree
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint ch = gid.x;
    const uint s = gid.y;
    const uint dim = p.HC * p.D;
    if (ch >= dim || s >= tree.width || s >= p.S) return;

    const uint keep = (p.conv_k - 1u) * p.dilation;
    const bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);
    float acc = 0.0f;
    for (uint k = 0u; k < p.conv_k; ++k) {
        int cur = int(s);
        const uint steps = (p.conv_k - 1u - k) * p.dilation;
        uint underflow = 0u;
        for (uint st = 0u; st < steps; ++st) {
            if (cur >= 0) {
                cur = tree.parent[cur];
                if (cur < 0) underflow = 1u;
            } else {
                underflow += 1u;
            }
        }
        const float tap = (cur >= 0)
            ? float(conv_in[size_t(cur) * size_t(dim) + ch])
            : float(prev_conv_state[size_t(keep - underflow) * size_t(dim) + ch]);
        acc = fmaf(tap, float(cw[k]), acc);
    }
    const float sc_v = acc / (1.0f + expf(-acc));
    const size_t idx = size_t(s) * size_t(dim) + ch;
    hidden_inout[idx] = bfloat(float(hidden_inout[idx]) + float(gated[idx]) + sc_v);
}
