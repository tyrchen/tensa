// Native Metal 4 Layer-2 PLE (Per-Layer Embedding) + GPU Argmax & Top-P Histogram Sampler
// (`clade:DES-398` Phase M1).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. Fused PLE N-gram Hash + 16-Head 4-bit g32 Embedding Lookup + History Update
//    Computes exact 64-bit XOR-multiply-mod hashes for all 16 heads and directly dequantizes
//    all 16 * head_dim (= 2048) BF16 features into `emb_out[S, 2048]` in ONE single launch!
//    Grid: (head_dim, num_heads, S), Threadgroup: (min(head_dim, 128), 1, 1).
// ---------------------------------------------------------------------------

struct PleHashParams {
    uint S;
    uint ngram_size;      // 3
    uint heads_per_ngram; // 8
    uint num_heads;       // 16
    uint head_dim;        // 128
    uint bits;            // 4
    uint group_size;      // 32
    uint _pad0;
    long eos_token_id;
    float weight_scale;
};

kernel void ple_ngram_hash_lookup_native(
    const device int* prev_tail [[buffer(0)]],      // [ngram_size - 1]
    const device int* token_ids [[buffer(1)]],      // [S]
    const device long* mults [[buffer(2)]],         // [ngram_size]
    const device long* head_sizes [[buffer(3)]],    // [num_heads]
    const device long* head_row_offs [[buffer(4)]], // [num_heads] row offset in concatenated table
    const device uchar* table_w [[buffer(5)]],      // packed 4-bit [total_rows, head_dim * bits / 8]
    const device bfloat* table_s [[buffer(6)]],     // [total_rows, head_dim / group_size]
    const device bfloat* table_b [[buffer(7)]],     // [total_rows, head_dim / group_size]
    device bfloat* emb_out [[buffer(8)]],           // [S, num_heads * head_dim]
    device int* new_tail [[buffer(9)]],             // [ngram_size - 1]
    constant PleHashParams& p [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    if (d >= p.head_dim || h >= p.num_heads || s >= p.S) {
        return;
    }

    uint prev_len = p.ngram_size - 1;
    // Update rolling tail on the last sequence position (first head & first prev_len threads).
    if (s == p.S - 1 && h == 0 && d < prev_len) {
        int src_idx = int(p.S) - int(prev_len) + int(d);
        new_tail[d] = (src_idx < 0) ? prev_tail[src_idx + int(prev_len)] : token_ids[src_idx];
    }

    // Compute exact n-gram hash for head `h` (target_order in 1..ngram_size-1).
    uint target_order = 1 + (h / p.heads_per_ngram);
    long t0 = long(token_ids[s]);
    long mixed = t0 * mults[0];
    long prev_tok = t0;
    for (uint order = 1; order <= target_order; ++order) {
        int src_idx = int(s) - int(order);
        long raw_older = (src_idx < 0)
            ? long(prev_tail[src_idx + int(prev_len)])
            : long(token_ids[src_idx]);
        long tok = (order >= 2 && prev_tok == p.eos_token_id) ? p.eos_token_id : raw_older;
        prev_tok = tok;
        mixed = mixed ^ (tok * mults[order]);
    }
    long sz = head_sizes[h];
    long r = mixed % sz;
    if (r < 0) {
        r += sz;
    }

    size_t global_row = size_t(head_row_offs[h] + r);
    size_t row_bytes = (size_t(p.head_dim) * size_t(p.bits)) >> 3;
    uint n_groups = p.head_dim / p.group_size;
    uint g_idx = d / p.group_size;

    const device uchar* wp = table_w + global_row * row_bytes;
    uint q = 0;
    if (p.bits == 4) {
        uchar bv = wp[d >> 1];
        q = (d & 1) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
    } else if (p.bits == 3) {
        uint grp = d >> 3;
        uint rem = d & 7u;
        const device uchar* ptr = wp + grp * 3u;
        uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
        q = (bits24 >> (rem * 3u)) & 0x7u;
    } else if (p.bits == 8) {
        q = uint(wp[d]);
    }
    float sc = float(table_s[global_row * size_t(n_groups) + g_idx]);
    float bi = float(table_b[global_row * size_t(n_groups) + g_idx]);
    float val = fma(float(q), sc, bi) * p.weight_scale;

    emb_out[size_t(s) * size_t(p.num_heads * p.head_dim) + size_t(h) * size_t(p.head_dim) + d] =
        bfloat(val);
}

// ---------------------------------------------------------------------------
// 2. Fused PLE Key/Query RMSNorm + Signed-Sqrt Sigmoid Gate + NormConv
//    Reads `key_proj_out[S, HC*D]`, `val_proj_out[S, D]`, `hidden[S, HC*D]` ->
//    computes gated[s, c, d] = sigmoid(signed_sqrt(dot(norm(key), norm(query)) / sqrt(D))) * val[s, d],
//    then applies `norm_conv` over each stream `c` -> writes both `gated_out[S, HC*D]` and `conv_in[S, HC*D]`.
//    Grid: (32, HC, S), Threadgroup: (32, HC, 1).
// ---------------------------------------------------------------------------

struct PleGateParams {
    uint S;
    uint HC;       // 4
    uint D;        // 2048
    uint conv_k;   // 4
    uint dilation; // 3
    float eps;     // 1e-6
};

kernel void ple_gate_norm_native(
    const device bfloat* key_raw [[buffer(0)]],   // [S, HC*D]
    const device bfloat* val_raw [[buffer(1)]],   // [S, D]
    const device bfloat* hidden [[buffer(2)]],    // [S, HC*D]
    const device bfloat* w_key [[buffer(3)]],     // [HC*D]
    const device bfloat* w_query [[buffer(4)]],   // [HC*D]
    const device bfloat* w_conv [[buffer(5)]],    // [HC*D]
    device bfloat* gated_out [[buffer(6)]],       // [S, HC*D]
    device bfloat* conv_in_out [[buffer(7)]],     // [S, HC*D]
    constant PleGateParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.y;
    uint s = gid.z;
    if (c >= p.HC || s >= p.S) {
        return;
    }

    size_t base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    size_t v_base = size_t(s) * size_t(p.D);
    size_t w_base = size_t(c) * size_t(p.D);

    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        float kv = float(key_raw[base + d]);
        float qv = float(hidden[base + d]);
        k_sq = fma(kv, kv, k_sq);
        q_sq = fma(qv, qv, q_sq);
    }
    float inv_k = rsqrt(simd_sum(k_sq) / float(p.D) + p.eps);
    float inv_q = rsqrt(simd_sum(q_sq) / float(p.D) + p.eps);

    float dot = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        float kn = float(key_raw[base + d]) * inv_k * float(w_key[w_base + d]);
        float qn = float(hidden[base + d]) * inv_q * float(w_query[w_base + d]);
        dot = fma(kn, qn, dot);
    }
    float g_raw = simd_sum(dot) * rsqrt(float(p.D));
    float g_sign = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    float g_signed = sqrt(max(abs(g_raw), 1e-6f)) * g_sign;
    float g_sig = 1.0f / (1.0f + exp(-g_signed));

    float g_sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        bfloat gv = bfloat(g_sig * float(val_raw[v_base + d]));
        gated_out[base + d] = gv;
        float gvf = float(gv);
        g_sq = fma(gvf, gvf, g_sq);
    }
    float inv_g = rsqrt(simd_sum(g_sq) / float(p.D) + p.eps);
    for (uint d = lane; d < p.D; d += 32) {
        float cv = float(gated_out[base + d]) * inv_g * float(w_conv[w_base + d]);
        conv_in_out[base + d] = bfloat(cv);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused PLE Dilated Causal Conv1d(K=4, dilation=3) + SiLU + Residual Add to `hidden`
//    Updates `ple_conv_state[9, HC*D]` and adds `gated + silu(short_conv)` straight into `hidden`!
//    Grid: (HC * D, S, 1), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void ple_short_conv_add_native(
    const device bfloat* conv_in [[buffer(0)]],        // [S, HC*D]
    const device bfloat* gated [[buffer(1)]],          // [S, HC*D]
    const device bfloat* prev_conv_state [[buffer(2)]],// [keep, HC*D] where keep=(K-1)*dilation=9
    const device bfloat* conv_w [[buffer(3)]],         // [HC*D, K]
    device bfloat* new_conv_state [[buffer(4)]],       // [keep, HC*D]
    device bfloat* hidden_inout [[buffer(5)]],         // [S, HC*D] (updated in-place!)
    constant PleGateParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint s = gid.y;
    uint dim = p.HC * p.D;
    if (ch >= dim || s >= p.S) {
        return;
    }

    uint keep = (p.conv_k - 1) * p.dilation; // 9
    const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);

    float acc = 0.0f;
    for (uint k = 0; k < p.conv_k; ++k) {
        int t_in = int(s) - int((p.conv_k - 1 - k) * p.dilation);
        float tap;
        if (t_in < 0) {
            tap = float(prev_conv_state[size_t(t_in + int(keep)) * size_t(dim) + ch]);
        } else {
            tap = float(conv_in[size_t(t_in) * size_t(dim) + ch]);
        }
        acc = fma(tap, float(cw[k]), acc);
    }
    float sc_v = acc / (1.0f + exp(-acc));
    size_t idx = size_t(s) * size_t(dim) + ch;
    hidden_inout[idx] = bfloat(float(hidden_inout[idx]) + float(gated[idx]) + sc_v);

    if (s == p.S - 1) {
        for (uint j = 0; j < keep; ++j) {
            int t_src = int(p.S) - int(keep) + int(j);
            bfloat sv = (t_src < 0)
                ? prev_conv_state[size_t(t_src + int(keep)) * size_t(dim) + ch]
                : conv_in[size_t(t_src) * size_t(dim) + ch];
            new_conv_state[size_t(j) * size_t(dim) + ch] = sv;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Ultra-Fast Single-Pass Parallel Argmax over BF16 Logits `[S, V]` -> `out_ids[S]` (u32)
//    Threadgroup: (256, 1, 1) per sequence row (8 simdgroups -> 256 threads scan V=248320
//    vectorized as `bfloat4`, ~12 us!).
//    Grid (threadgroups): (S, 1, 1).
// ---------------------------------------------------------------------------

struct ArgmaxParams {
    uint S;
    uint V;
    uint use_vocab_map;
};

kernel void gpu_argmax_bf16_native(
    const device bfloat* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    const device uint* vocab_map [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) {
        return;
    }

    const device bfloat* row = logits + size_t(s) * size_t(p.V);
    float best_v = -INFINITY;
    uint best_i = 0;

    uint v4 = p.V & ~3u;
    for (uint i = tid * 4; i < v4; i += 256 * 4) {
        bfloat4 v = *reinterpret_cast<const device bfloat4*>(row + i);
        float f0 = float(v.x), f1 = float(v.y), f2 = float(v.z), f3 = float(v.w);
        if (f0 > best_v) { best_v = f0; best_i = i; }
        if (f1 > best_v) { best_v = f1; best_i = i + 1; }
        if (f2 > best_v) { best_v = f2; best_i = i + 2; }
        if (f3 > best_v) { best_v = f3; best_i = i + 3; }
    }
    for (uint i = v4 + tid; i < p.V; i += 256) {
        float f = float(row[i]);
        if (f > best_v) { best_v = f; best_i = i; }
    }

    // Simdgroup reduction
    float sg_max = simd_max(best_v);
    uint cand = (best_v == sg_max) ? best_i : p.V;
    uint sg_win = simd_min(cand);

    threadgroup float tg_vals[8];
    threadgroup uint tg_idxs[8];
    if (lane == 0) {
        tg_vals[sg_idx] = sg_max;
        tg_idxs[sg_idx] = sg_win;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0) {
        float v = (lane < 8) ? tg_vals[lane] : -INFINITY;
        uint id = (lane < 8) ? tg_idxs[lane] : p.V;
        float g_max = simd_max(v);
        uint c2 = (v == g_max) ? id : p.V;
        uint winner = simd_min(c2);
        if (lane == 0) {
            out_ids[s] = (p.use_vocab_map != 0u && winner < p.V) ? vocab_map[winner] : winner;
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. Two-Stage Barrier-Synchronized Multi-Block BF16 Argmax (128 TGs/token, portable M1-M5+).
//     Stage 1: Grid (128, S, 1), TG (256, 1, 1) -> writes partial_vals/partial_idxs [S, 128].
//     (Host inserts hardware `batch.barrier()` guaranteeing L1->L2 visibility on all Apple GPUs!)
//     Stage 2: Grid (S, 1, 1), TG (256, 1, 1) -> reduces 128 partials -> out_ids [S].
// ---------------------------------------------------------------------------
kernel void gpu_argmax_bf16_stage1_native(
    const device bfloat* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint blk = tgid.x;
    uint s = tgid.y;
    uint nb = num_tgs.x;
    if (s >= p.S || blk >= nb) return;

    const device bfloat* row = logits + size_t(s) * size_t(p.V);
    uint chunk = (p.V + nb - 1u) / nb;
    chunk = (chunk + 3u) & ~3u;
    uint start = blk * chunk;
    uint end = min(start + chunk, p.V);

    float best_v = -INFINITY;
    uint best_i = p.V;
    if (start < end) {
        uint end4 = start + ((end - start) & ~3u);
        for (uint i = start + tid * 4u; i < end4; i += 256u * 4u) {
            bfloat4 v = *reinterpret_cast<const device bfloat4*>(row + i);
            float f0 = float(v.x), f1 = float(v.y), f2 = float(v.z), f3 = float(v.w);
            if (f0 > best_v) { best_v = f0; best_i = i; }
            if (f1 > best_v) { best_v = f1; best_i = i + 1u; }
            if (f2 > best_v) { best_v = f2; best_i = i + 2u; }
            if (f3 > best_v) { best_v = f3; best_i = i + 3u; }
        }
        for (uint i = end4 + tid; i < end; i += 256u) {
            float f = float(row[i]);
            if (f > best_v) { best_v = f; best_i = i; }
        }
    }

    float sg_max = simd_max(best_v);
    uint cand = (best_v == sg_max) ? best_i : p.V;
    uint sg_win = simd_min(cand);

    threadgroup float tg_vals[8];
    threadgroup uint tg_idxs[8];
    if (lane == 0u) {
        tg_vals[sg_idx] = sg_max;
        tg_idxs[sg_idx] = sg_win;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0u) {
        float v = (lane < 8u) ? tg_vals[lane] : -INFINITY;
        uint id = (lane < 8u) ? tg_idxs[lane] : p.V;
        float b_max = simd_max(v);
        uint c2 = (v == b_max) ? id : p.V;
        uint b_win = simd_min(c2);
        if (lane == 0u) {
            size_t po = size_t(s) * size_t(nb) + size_t(blk);
            partial_vals[po] = b_max;
            partial_idxs[po] = b_win;
        }
    }
}

kernel void gpu_argmax_bf16_stage2_native(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    const device uint* vocab_map [[buffer(3)]],
    constant ArgmaxParams& p [[buffer(4)]],
    constant uint& nb [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= p.S) return;

    size_t pbase = size_t(s) * size_t(nb);
    float lv = (tid < nb) ? partial_vals[pbase + tid] : -INFINITY;
    uint li = (tid < nb) ? partial_idxs[pbase + tid] : p.V;
    float sm = simd_max(lv);
    uint sc = (lv == sm) ? li : p.V;
    uint sw = simd_min(sc);

    threadgroup float tg_vals[8];
    threadgroup uint tg_idxs[8];
    if (lane == 0u) {
        tg_vals[sg_idx] = sm;
        tg_idxs[sg_idx] = sw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0u) {
        float v = (lane < 8u) ? tg_vals[lane] : -INFINITY;
        uint id = (lane < 8u) ? tg_idxs[lane] : p.V;
        float gm = simd_max(v);
        uint c2 = (v == gm) ? id : p.V;
        uint winner = simd_min(c2);
        if (lane == 0u) {
            out_ids[s] = (p.use_vocab_map != 0u && winner < p.V) ? vocab_map[winner] : winner;
        }
    }
}

// ---------------------------------------------------------------------------
// 5–6. Batched Pointer-Table PLE Kernels (Metal 3/4 `MTLBuffer.gpuAddress`)
//      Matches Rust `#[repr(C)] PleSlotDesc` (32 bytes, 8-byte aligned).
// ---------------------------------------------------------------------------

struct PleSlotDesc {
    const device int* prev_tail;
    device int* new_tail;
    const device bfloat* prev_conv;
    device bfloat* new_conv;
};

// 5. Batched PLE n-gram hash lookup across B slots in ONE launch.
//    Grid: (head_dim, num_heads, B), Threadgroup: (min(head_dim, 128), 1, 1).
kernel void ple_ngram_hash_lookup_batched_native(
    const device PleSlotDesc* slots [[buffer(0)]],
    const device int* token_ids [[buffer(1)]],
    const device long* mults [[buffer(2)]],
    const device long* head_sizes [[buffer(3)]],
    const device long* head_row_offs [[buffer(4)]],
    const device uchar* table_w [[buffer(5)]],
    const device bfloat* table_s [[buffer(6)]],
    const device bfloat* table_b [[buffer(7)]],
    device bfloat* emb_out [[buffer(8)]],
    constant PleHashParams& p [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint b = gid.z;
    if (d >= p.head_dim || h >= p.num_heads || b >= p.S) {
        return;
    }

    PleSlotDesc desc = slots[b];
    const device int* prev_tail = desc.prev_tail;
    device int* new_tail = desc.new_tail;
    uint prev_len = p.ngram_size - 1u;
    int tok_b = token_ids[b];

    if (h == 0u && d < prev_len) {
        int src_idx = 1 - int(prev_len) + int(d);
        new_tail[d] = (src_idx < 0) ? prev_tail[src_idx + int(prev_len)] : tok_b;
    }

    uint target_order = 1u + (h / p.heads_per_ngram);
    long t0 = long(tok_b);
    long mixed = t0 * mults[0];
    long prev_tok = t0;
    for (uint order = 1u; order <= target_order; ++order) {
        int src_idx = -int(order);
        long raw_older = long(prev_tail[src_idx + int(prev_len)]);
        long tok = (order >= 2u && prev_tok == p.eos_token_id) ? p.eos_token_id : raw_older;
        prev_tok = tok;
        mixed = mixed ^ (tok * mults[order]);
    }
    long sz = head_sizes[h];
    long r = mixed % sz;
    if (r < 0) {
        r += sz;
    }

    size_t global_row = size_t(head_row_offs[h] + r);
    size_t row_bytes = (size_t(p.head_dim) * size_t(p.bits)) >> 3;
    uint n_groups = p.head_dim / p.group_size;
    uint g_idx = d / p.group_size;

    const device uchar* wp = table_w + global_row * row_bytes;
    uint q = 0u;
    if (p.bits == 4u) {
        uchar bv = wp[d >> 1];
        q = (d & 1u) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
    } else if (p.bits == 3u) {
        uint grp = d >> 3;
        uint rem = d & 7u;
        const device uchar* ptr = wp + grp * 3u;
        uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
        q = (bits24 >> (rem * 3u)) & 0x7u;
    } else if (p.bits == 8u) {
        q = uint(wp[d]);
    }
    float sc = float(table_s[global_row * size_t(n_groups) + g_idx]);
    float bi = float(table_b[global_row * size_t(n_groups) + g_idx]);
    float val = fma(float(q), sc, bi) * p.weight_scale;

    emb_out[size_t(b) * size_t(p.num_heads * p.head_dim) + size_t(h) * size_t(p.head_dim) + d] =
        bfloat(val);
}

// 6. Batched PLE dilated short-conv1d + SiLU + residual add across B slots in ONE launch.
//    Grid: (HC * D, B, 1), Threadgroup: (min(HC * D, 256), 1, 1).
kernel void ple_short_conv_add_batched_native(
    const device bfloat* conv_in [[buffer(0)]],
    const device bfloat* gated [[buffer(1)]],
    const device PleSlotDesc* slots [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    device bfloat* hidden_inout [[buffer(4)]],
    constant PleGateParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint b = gid.y;
    uint dim = p.HC * p.D;
    if (ch >= dim || b >= p.S) {
        return;
    }

    PleSlotDesc desc = slots[b];
    const device bfloat* prev_conv = desc.prev_conv;
    device bfloat* new_conv = desc.new_conv;
    uint keep = (p.conv_k - 1u) * p.dilation;
    const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);
    size_t idx = size_t(b) * size_t(dim) + ch;
    bfloat cur_in = conv_in[idx];

    float acc = 0.0f;
    for (uint k = 0u; k < p.conv_k; ++k) {
        int t_in = -int((p.conv_k - 1u - k) * p.dilation);
        float tap = (t_in < 0)
            ? float(prev_conv[size_t(t_in + int(keep)) * size_t(dim) + ch])
            : float(cur_in);
        acc = fma(tap, float(cw[k]), acc);
    }
    float sc_v = acc / (1.0f + exp(-acc));
    hidden_inout[idx] = bfloat(float(hidden_inout[idx]) + float(gated[idx]) + sc_v);

    for (uint j = 0u; j < keep; ++j) {
        int t_src = 1 - int(keep) + int(j);
        new_conv[size_t(j) * size_t(dim) + ch] = (t_src < 0)
            ? prev_conv[size_t(t_src + int(keep)) * size_t(dim) + ch]
            : cur_in;
    }
}

// ---------------------------------------------------------------------------
// 7. Equal-Width `W <= 8` Tree-Aware PLE N-gram Hash Lookup & Dilated Short Conv
//    (`clade:DES-476` P3). Leaves `prev_tail` & `prev_conv_state` untouched; deferred
//    commit via `ple_state_rollback_rows_native` updates them from `accepted_rows`.
// ---------------------------------------------------------------------------

struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};

kernel void ple_ngram_hash_lookup_tree_w8_native(
    const device int* prev_tail [[buffer(0)]],
    const device int* token_ids [[buffer(1)]],
    const device long* mults [[buffer(2)]],
    const device long* head_sizes [[buffer(3)]],
    const device long* head_row_offs [[buffer(4)]],
    const device uchar* table_w [[buffer(5)]],
    const device bfloat* table_s [[buffer(6)]],
    const device bfloat* table_b [[buffer(7)]],
    device bfloat* emb_out [[buffer(8)]],
    constant PleHashParams& p [[buffer(9)]],
    constant SpecTreeMetaW8& tree [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    if (d >= p.head_dim || h >= p.num_heads || s >= tree.width || s >= p.S) {
        return;
    }

    uint prev_len = p.ngram_size - 1u;
    uint target_order = 1u + (h / p.heads_per_ngram);
    long t0 = long(token_ids[s]);
    long mixed = t0 * mults[0];
    long prev_tok = t0;
    int cur = int(s);
    uint underflow = 0u;
    for (uint order = 1u; order <= target_order; ++order) {
        if (cur >= 0) {
            cur = tree.parent[cur];
            if (cur < 0) {
                underflow = 1u;
            }
        } else {
            underflow += 1u;
        }
        long raw_older = (cur >= 0)
            ? long(token_ids[cur])
            : long(prev_tail[prev_len - underflow]);
        long tok = (order >= 2u && prev_tok == p.eos_token_id) ? p.eos_token_id : raw_older;
        prev_tok = tok;
        mixed = mixed ^ (tok * mults[order]);
    }
    long sz = head_sizes[h];
    long r = mixed % sz;
    if (r < 0) {
        r += sz;
    }

    size_t global_row = size_t(head_row_offs[h] + r);
    size_t row_bytes = (size_t(p.head_dim) * size_t(p.bits)) >> 3;
    uint n_groups = p.head_dim / p.group_size;
    uint g_idx = d / p.group_size;

    const device uchar* wp = table_w + global_row * row_bytes;
    uint q = 0u;
    if (p.bits == 4u) {
        uchar bv = wp[d >> 1];
        q = (d & 1u) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
    } else if (p.bits == 3u) {
        uint grp = d >> 3;
        uint rem = d & 7u;
        const device uchar* ptr = wp + grp * 3u;
        uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
        q = (bits24 >> (rem * 3u)) & 0x7u;
    } else if (p.bits == 8u) {
        q = uint(wp[d]);
    }
    float sc = float(table_s[global_row * size_t(n_groups) + g_idx]);
    float bi = float(table_b[global_row * size_t(n_groups) + g_idx]);
    float val = fma(float(q), sc, bi) * p.weight_scale;

    emb_out[size_t(s) * size_t(p.num_heads * p.head_dim) + size_t(h) * size_t(p.head_dim) + d] =
        bfloat(val);
}

kernel void ple_short_conv_add_tree_w8_native(
    const device bfloat* conv_in [[buffer(0)]],
    const device bfloat* gated [[buffer(1)]],
    const device bfloat* prev_conv_state [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    device bfloat* hidden_inout [[buffer(4)]],
    constant PleGateParams& p [[buffer(5)]],
    constant SpecTreeMetaW8& tree [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint s = gid.y;
    uint dim = p.HC * p.D;
    if (ch >= dim || s >= tree.width || s >= p.S) {
        return;
    }

    uint keep = (p.conv_k - 1u) * p.dilation;
    const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);

    float acc = 0.0f;
    for (uint k = 0u; k < p.conv_k; ++k) {
        int cur = int(s);
        uint steps = (p.conv_k - 1u - k) * p.dilation;
        uint underflow = 0u;
        for (uint st = 0u; st < steps; ++st) {
            if (cur >= 0) {
                cur = tree.parent[cur];
                if (cur < 0) {
                    underflow = 1u;
                }
            } else {
                underflow += 1u;
            }
        }
        float tap = (cur >= 0)
            ? float(conv_in[size_t(cur) * size_t(dim) + ch])
            : float(prev_conv_state[size_t(keep - underflow) * size_t(dim) + ch]);
        acc = fma(tap, float(cw[k]), acc);
    }
    float sc_v = acc / (1.0f + exp(-acc));
    size_t idx = size_t(s) * size_t(dim) + ch;
    hidden_inout[idx] = bfloat(float(hidden_inout[idx]) + float(gated[idx]) + sc_v);
}
