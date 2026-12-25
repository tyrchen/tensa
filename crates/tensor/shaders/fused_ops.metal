#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Phase 1B Fused Training Super-Ops for `tensa-tensor` (Metal 2.4 / 3 / 4)
// - prim_adamw_f32            : single-pass in-place fused AdamW
// - prim_rms_norm_fwd_f32     : single-pass SIMD RMSNorm forward (+ rstd)
// - prim_rms_norm_bwd_dx_f32  : single-pass SIMD RMSNorm backward dX
// - prim_rms_norm_bwd_dw_f32  : coalesced RMSNorm backward dW
// - prim_layer_norm_fwd_f32   : single-pass SIMD LayerNorm forward (+ mean, rstd)
// - prim_layer_norm_bwd_dx_f32: single-pass SIMD LayerNorm backward dX
// - prim_layer_norm_bwd_dw_db_f32: coalesced LayerNorm backward dW & dB
// - prim_swiglu_fwd_f32       : fused SiLU(gate) * up forward
// - prim_swiglu_bwd_f32       : fused SwiGLU backward (dgate, dup)
// - prim_sdpa_fwd_f32         : FlashAttention-2 forward (GQA + causal, zero S^2)
// - prim_sdpa_bwd_dq_f32      : FlashAttention-2 backward dQ (+ D = dot(dO, O))
// - prim_sdpa_bwd_dkv_f32     : FlashAttention-2 backward dK, dV (zero-atomic GQA)
// ============================================================================

struct AdamWParams {
    uint count;
    float beta1;
    float beta2;
    float one_minus_beta1;
    float one_minus_beta2;
    float inv_bc2;
    float step_size;
    float decay_factor;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct NormParams {
    uint rows;
    uint cols;
    float eps;
    uint flags; // bit 0: has_weight, bit 1: has_bias
};

struct SwiGluParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct SdpaParams {
    uint batch;
    uint h_q;
    uint h_kv;
    uint s_q;
    uint s_kv;
    uint d;
    uint is_causal;
    float scale;
};

struct CausalSoftmaxParams {
    uint batch_heads;
    uint s_q;
    uint s_kv;
    uint is_causal;
};

struct SoftmaxBwdParams {
    uint rows;
    uint cols;
    float scale;
    uint _pad;
};

struct AdaLnParams {
    uint batch;
    uint seq;
    uint dim;
    uint mod_stride; // e.g. 6 * dim
    uint shift_off;  // e.g. 0 * dim (or gate_off for gate_add)
    uint scale_off;  // e.g. 1 * dim
    uint _pad0;
    uint _pad1;
};

// ----------------------------------------------------------------------------
// 1. Fused In-Place AdamW
// ----------------------------------------------------------------------------

kernel void prim_adamw_f32(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant AdamWParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base >= p.count) return;
    if (base + 4u <= p.count) {
        float4 g4 = *(device const float4*)(grad + base);
        float4 m4 = fma(p.beta1, *(device float4*)(m + base), p.one_minus_beta1 * g4);
        float4 v4 = fma(p.beta2, *(device float4*)(v + base), p.one_minus_beta2 * g4 * g4);
        *(device float4*)(m + base) = m4;
        *(device float4*)(v + base) = v4;
        float4 denom = precise::sqrt(v4 * p.inv_bc2) + p.eps;
        float4 p4 = *(device float4*)(param + base);
        *(device float4*)(param + base) = fma(p4, p.decay_factor, -p.step_size * (m4 / denom));
        return;
    }
    for (uint i = base; i < p.count; ++i) {
        float gi = grad[i];
        float mi = fma(p.beta1, m[i], p.one_minus_beta1 * gi);
        float vi = fma(p.beta2, v[i], p.one_minus_beta2 * gi * gi);
        m[i] = mi;
        v[i] = vi;
        float denom = precise::sqrt(vi * p.inv_bc2) + p.eps;
        param[i] = fma(param[i], p.decay_factor, -p.step_size * (mi / denom));
    }
}

// ----------------------------------------------------------------------------
// 2. Fused RMSNorm Forward & Backward (1 simdgroup/row, 0 barriers, float4 reg cache)
// ----------------------------------------------------------------------------

/// Grid: `(ceil(rows / 4), 1, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups = 4 rows).
kernel void prim_rms_norm_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    bool has_w = (p.flags & 1u) != 0u;

    if (p.cols <= 1024u && (p.cols & 3u) == 0u) {
        uint vecs = p.cols >> 2;
        device const float4* x4 = (device const float4*)(x + base);
        device const float4* w4 = (device const float4*)w;
        device float4* y4 = (device float4*)(y + base);
        float4 xv[8];
        float ss = 0.0f;
        uint n_it = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            float4 v = x4[j];
            xv[n_it++] = v;
            ss = fma(v.x, v.x, ss);
            ss = fma(v.y, v.y, ss);
            ss = fma(v.z, v.z, ss);
            ss = fma(v.w, v.w, ss);
        }
        float tot = simd_sum(ss);
        float rstd = precise::rsqrt(tot / float(p.cols) + p.eps);
        if (lane == 0u) rstd_out[row] = rstd;
        uint idx = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            float4 val = xv[idx++] * rstd;
            if (has_w) val *= w4[j];
            y4[j] = val;
        }
        return;
    }

    float ss = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        float v = x[base + j];
        ss = fma(v, v, ss);
    }
    float tot = simd_sum(ss);
    float rstd = precise::rsqrt(tot / float(p.cols) + p.eps);
    if (lane == 0u) rstd_out[row] = rstd;
    for (uint j = lane; j < p.cols; j += 32u) {
        float val = x[base + j] * rstd;
        if (has_w) val *= w[j];
        y[base + j] = val;
    }
}

/// Grid: `(ceil(rows / 4), 1, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups = 4 rows).
kernel void prim_rms_norm_bwd_dx_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device float* dx [[buffer(4)]],
    constant NormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    float rstd = rstd_in[row];
    bool has_w = (p.flags & 1u) != 0u;

    if (p.cols <= 1024u && (p.cols & 3u) == 0u) {
        uint vecs = p.cols >> 2;
        device const float4* dy4 = (device const float4*)(dy + base);
        device const float4* x4 = (device const float4*)(x + base);
        device const float4* w4 = (device const float4*)w;
        device float4* dx4 = (device float4*)(dx + base);
        float4 gv[8];
        float4 xv[8];
        float acc = 0.0f;
        uint n_it = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            float4 g = dy4[j];
            if (has_w) g *= w4[j];
            float4 xi = x4[j];
            gv[n_it] = g;
            xv[n_it++] = xi;
            acc = fma(g.x, xi.x, acc);
            acc = fma(g.y, xi.y, acc);
            acc = fma(g.z, xi.z, acc);
            acc = fma(g.w, xi.w, acc);
        }
        float tot = simd_sum(acc);
        float c = (tot / float(p.cols)) * rstd * rstd;
        uint idx = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            dx4[j] = rstd * fma(-xv[idx], c, gv[idx]);
            ++idx;
        }
        return;
    }

    float acc = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        acc = fma(g, x[base + j], acc);
    }
    float tot = simd_sum(acc);
    float c = (tot / float(p.cols)) * rstd * rstd;
    for (uint j = lane; j < p.cols; j += 32u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        dx[base + j] = rstd * fma(-x[base + j], c, g);
    }
}

/// 2D coalesced column reduction: Grid `(ceil(cols / 16), 1, 1)`, TG `(128, 1, 1)` (8 row-workers x 16 cols).
kernel void prim_rms_norm_bwd_dw_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* rstd_in [[buffer(2)]],
    device float* dw [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint cl = tid & 15u;
    uint rw = tid >> 4;
    uint j = tgid * 16u + cl;
    float acc = 0.0f;
    if (j < p.cols) {
        for (uint r = rw; r < p.rows; r += 8u) {
            ulong off = ulong(r) * ulong(p.cols) + ulong(j);
            acc = fma(dy[off] * x[off], rstd_in[r], acc);
        }
    }
    threadgroup float smem[8][16];
    smem[rw][cl] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rw == 0u && j < p.cols) {
        float sum = smem[0][cl] + smem[1][cl] + smem[2][cl] + smem[3][cl]
                  + smem[4][cl] + smem[5][cl] + smem[6][cl] + smem[7][cl];
        dw[j] = sum;
    }
}

// ----------------------------------------------------------------------------
// 3. Fused LayerNorm Forward & Backward (1 simdgroup/row, 0 barriers, float4 reg cache)
// ----------------------------------------------------------------------------

/// Grid: `(ceil(rows / 4), 1, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups = 4 rows).
kernel void prim_layer_norm_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    bool has_w = (p.flags & 1u) != 0u;
    bool has_b = (p.flags & 2u) != 0u;
    float inv_cols = 1.0f / float(p.cols);

    if (p.cols <= 1024u && (p.cols & 3u) == 0u) {
        uint vecs = p.cols >> 2;
        device const float4* x4 = (device const float4*)(x + base);
        device const float4* w4 = (device const float4*)w;
        device const float4* b4 = (device const float4*)b;
        device float4* y4 = (device float4*)(y + base);
        float4 xv[8];
        float sum = 0.0f;
        uint n_it = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            float4 v = x4[j];
            xv[n_it++] = v;
            sum += v.x + v.y + v.z + v.w;
        }
        float mean = simd_sum(sum) * inv_cols;
        float var_acc = 0.0f;
        for (uint k = 0u; k < n_it; ++k) {
            float4 d = xv[k] - mean;
            var_acc = fma(d.x, d.x, var_acc);
            var_acc = fma(d.y, d.y, var_acc);
            var_acc = fma(d.z, d.z, var_acc);
            var_acc = fma(d.w, d.w, var_acc);
        }
        float rstd = precise::rsqrt(simd_sum(var_acc) * inv_cols + p.eps);
        if (lane == 0u) {
            mean_out[row] = mean;
            rstd_out[row] = rstd;
        }
        uint idx = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            float4 val = (xv[idx++] - mean) * rstd;
            if (has_w) val *= w4[j];
            if (has_b) val += b4[j];
            y4[j] = val;
        }
        return;
    }

    float sum = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) sum += x[base + j];
    float mean = simd_sum(sum) * inv_cols;

    float var_acc = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        float d = x[base + j] - mean;
        var_acc = fma(d, d, var_acc);
    }
    float rstd = precise::rsqrt(simd_sum(var_acc) * inv_cols + p.eps);
    if (lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    for (uint j = lane; j < p.cols; j += 32u) {
        float val = (x[base + j] - mean) * rstd;
        if (has_w) val *= w[j];
        if (has_b) val += b[j];
        y[base + j] = val;
    }
}

/// Grid: `(ceil(rows / 4), 1, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups = 4 rows).
kernel void prim_layer_norm_bwd_dx_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* mean_in [[buffer(3)]],
    device const float* rstd_in [[buffer(4)]],
    device float* dx [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    float mean = mean_in[row];
    float rstd = rstd_in[row];
    bool has_w = (p.flags & 1u) != 0u;
    float inv_cols = 1.0f / float(p.cols);

    if (p.cols <= 1024u && (p.cols & 3u) == 0u) {
        uint vecs = p.cols >> 2;
        device const float4* dy4 = (device const float4*)(dy + base);
        device const float4* x4 = (device const float4*)(x + base);
        device const float4* w4 = (device const float4*)w;
        device float4* dx4 = (device float4*)(dx + base);
        float4 gv[8];
        float4 xhv[8];
        float a1 = 0.0f;
        float a2 = 0.0f;
        uint n_it = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            float4 g = dy4[j];
            if (has_w) g *= w4[j];
            float4 xh = (x4[j] - mean) * rstd;
            gv[n_it] = g;
            xhv[n_it++] = xh;
            a1 += g.x + g.y + g.z + g.w;
            a2 = fma(g.x, xh.x, a2);
            a2 = fma(g.y, xh.y, a2);
            a2 = fma(g.z, xh.z, a2);
            a2 = fma(g.w, xh.w, a2);
        }
        float c1 = simd_sum(a1) * inv_cols;
        float c2 = simd_sum(a2) * inv_cols;
        uint idx = 0u;
        for (uint j = lane; j < vecs; j += 32u) {
            dx4[j] = rstd * (gv[idx] - c1 - xhv[idx] * c2);
            ++idx;
        }
        return;
    }

    float a1 = 0.0f;
    float a2 = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        float xh = (x[base + j] - mean) * rstd;
        a1 += g;
        a2 = fma(g, xh, a2);
    }
    float c1 = simd_sum(a1) * inv_cols;
    float c2 = simd_sum(a2) * inv_cols;
    for (uint j = lane; j < p.cols; j += 32u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        float xh = (x[base + j] - mean) * rstd;
        dx[base + j] = rstd * (g - c1 - xh * c2);
    }
}

/// 2D coalesced column reduction: Grid `(ceil(cols / 16), 1, 1)`, TG `(128, 1, 1)` (8 row-workers x 16 cols).
kernel void prim_layer_norm_bwd_dw_db_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device float* dw [[buffer(4)]],
    device float* db [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint cl = tid & 15u;
    uint rw = tid >> 4;
    uint j = tgid * 16u + cl;
    bool has_w = (p.flags & 1u) != 0u;
    bool has_b = (p.flags & 2u) != 0u;
    float aw = 0.0f;
    float ab = 0.0f;
    if (j < p.cols) {
        for (uint r = rw; r < p.rows; r += 8u) {
            ulong off = ulong(r) * ulong(p.cols) + ulong(j);
            float g = dy[off];
            if (has_w) aw = fma(g, (x[off] - mean_in[r]) * rstd_in[r], aw);
            if (has_b) ab += g;
        }
    }
    threadgroup float smem_w[8][16];
    threadgroup float smem_b[8][16];
    smem_w[rw][cl] = aw;
    smem_b[rw][cl] = ab;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rw == 0u && j < p.cols) {
        if (has_w) {
            dw[j] = smem_w[0][cl] + smem_w[1][cl] + smem_w[2][cl] + smem_w[3][cl]
                  + smem_w[4][cl] + smem_w[5][cl] + smem_w[6][cl] + smem_w[7][cl];
        }
        if (has_b) {
            db[j] = smem_b[0][cl] + smem_b[1][cl] + smem_b[2][cl] + smem_b[3][cl]
                  + smem_b[4][cl] + smem_b[5][cl] + smem_b[6][cl] + smem_b[7][cl];
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Fused SwiGLU Forward & Backward (float4 vectorized)
// ----------------------------------------------------------------------------

kernel void prim_swiglu_fwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base >= p.count) return;
    if (base + 4u <= p.count) {
        float4 g = *(device const float4*)(gate + base);
        float4 u = *(device const float4*)(up + base);
        float4 sig = select(float4(0.0f), 1.0f / (1.0f + precise::exp(-g)), g >= -80.0f);
        *(device float4*)(out + base) = (g * sig) * u;
        return;
    }
    for (uint i = base; i < p.count; ++i) {
        float g = gate[i];
        float sig = (g >= -80.0f) ? (1.0f / (1.0f + precise::exp(-g))) : 0.0f;
        out[i] = (g * sig) * up[i];
    }
}

kernel void prim_swiglu_bwd_f32(
    device const float* dy [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* up [[buffer(2)]],
    device float* dgate [[buffer(3)]],
    device float* dup [[buffer(4)]],
    constant SwiGluParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base >= p.count) return;
    if (base + 4u <= p.count) {
        float4 d = *(device const float4*)(dy + base);
        float4 g = *(device const float4*)(gate + base);
        float4 u = *(device const float4*)(up + base);
        float4 sig = select(float4(0.0f), 1.0f / (1.0f + precise::exp(-g)), g >= -80.0f);
        *(device float4*)(dup + base) = d * (g * sig);
        *(device float4*)(dgate + base) = d * u * sig * fma(g, 1.0f - sig, 1.0f);
        return;
    }
    for (uint i = base; i < p.count; ++i) {
        float d = dy[i];
        float g = gate[i];
        float u = up[i];
        float sig = (g >= -80.0f) ? (1.0f / (1.0f + precise::exp(-g))) : 0.0f;
        dup[i] = d * (g * sig);
        dgate[i] = d * u * sig * fma(g, 1.0f - sig, 1.0f);
    }
}

// ----------------------------------------------------------------------------
// 5. Fused FlashAttention-2 Forward & Backward (GQA + Causal, Zero O(S^2) VRAM)
// ----------------------------------------------------------------------------

/// Grid: `(ceil(s_q / 4), batch * h_q, 1)`, Threadgroup: `(128, 1, 1)` (4 simdgroups).
/// Supports `D <= 256` with register-resident Q/O and 16 KiB tiled K/V SRAM.
kernel void prim_sdpa_fwd_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* o [[buffer(3)]],
    device float* lse [[buffer(4)]],
    constant SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bh_q = tgid.y;
    uint total_bh = p.batch * p.h_q;
    if (bh_q >= total_bh) return;
    uint b = bh_q / p.h_q;
    uint hq = bh_q % p.h_q;
    uint rep = p.h_q / p.h_kv;
    uint hkv = hq / rep;
    uint bh_kv = b * p.h_kv + hkv;

    uint d = p.d;
    uint bc = (d <= 128u) ? 16u : 8u;
    uint n_e = (d + 31u) >> 5;
    uint q_row = tgid.x * 4u + sg;
    bool q_valid = (q_row < p.s_q);

    ulong q_head_base = ulong(bh_q) * ulong(p.s_q) * ulong(d);
    ulong kv_head_base = ulong(bh_kv) * ulong(p.s_kv) * ulong(d);

    float q_reg[8];
    float o_reg[8];
    for (uint e = 0u; e < n_e; ++e) {
        uint col = lane + (e << 5);
        q_reg[e] = (q_valid && col < d) ? (q[q_head_base + ulong(q_row) * ulong(d) + col] * p.scale) : 0.0f;
        o_reg[e] = 0.0f;
    }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    threadgroup float sK[2048];
    threadgroup float sV[2048];

    uint kv_end = (p.is_causal != 0u) ? min(p.s_kv, tgid.x * 4u + 4u) : p.s_kv;
    for (uint k0 = 0u; k0 < kv_end; k0 += bc) {
        uint tile_len = min(bc, kv_end - k0);
        uint tile_elems = tile_len * d;
        for (uint idx = tid; idx < tile_elems; idx += 128u) {
            uint j = idx / d;
            uint col = idx % d;
            ulong off = kv_head_base + ulong(k0 + j) * ulong(d) + ulong(col);
            sK[idx] = k[off];
            sV[idx] = v[off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            for (uint j = 0u; j < tile_len; ++j) {
                uint kj = k0 + j;
                if (p.is_causal != 0u && kj > q_row) break;
                uint row_off = j * d;
                float dot = 0.0f;
                for (uint e = 0u; e < n_e; ++e) {
                    uint col = lane + (e << 5);
                    if (col < d) dot = fma(q_reg[e], sK[row_off + col], dot);
                }
                float score = simd_sum(dot);
                float m_new = max(m_i, score);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
                float p_ij = exp(score - m_new);
                l_i = fma(l_i, alpha, p_ij);
                for (uint e = 0u; e < n_e; ++e) {
                    uint col = lane + (e << 5);
                    float vv = (col < d) ? sV[row_off + col] : 0.0f;
                    o_reg[e] = fma(o_reg[e], alpha, p_ij * vv);
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        ulong o_off = q_head_base + ulong(q_row) * ulong(d);
        for (uint e = 0u; e < n_e; ++e) {
            uint col = lane + (e << 5);
            if (col < d) o[o_off + col] = o_reg[e] * inv_l;
        }
        if (lane == 0u) {
            lse[ulong(bh_q) * ulong(p.s_q) + ulong(q_row)] = (l_i > 0.0f) ? (m_i + precise::log(l_i)) : -INFINITY;
        }
    }
}

/// Grid: `(ceil(s_q / 4), batch * h_q, 1)`, Threadgroup: `(128, 1, 1)`.
/// Computes `dQ` and precomputes `delta[bh, i] = dot(dO[bh, i], O[bh, i])` in one pass.
kernel void prim_sdpa_bwd_dq_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* o [[buffer(3)]],
    device const float* d_o [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device float* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bh_q = tgid.y;
    if (bh_q >= p.batch * p.h_q) return;
    uint b = bh_q / p.h_q;
    uint hq = bh_q % p.h_q;
    uint rep = p.h_q / p.h_kv;
    uint bh_kv = b * p.h_kv + (hq / rep);

    uint d = p.d;
    uint bc = (d <= 128u) ? 16u : 8u;
    uint n_e = (d + 31u) >> 5;
    uint q_row = tgid.x * 4u + sg;
    bool q_valid = (q_row < p.s_q);

    ulong q_head_base = ulong(bh_q) * ulong(p.s_q) * ulong(d);
    ulong kv_head_base = ulong(bh_kv) * ulong(p.s_kv) * ulong(d);

    float q_reg[8];
    float do_reg[8];
    float dq_reg[8];
    float delta_acc = 0.0f;
    for (uint e = 0u; e < n_e; ++e) {
        uint col = lane + (e << 5);
        ulong off = q_head_base + ulong(q_row) * ulong(d) + col;
        float qv = (q_valid && col < d) ? q[off] * p.scale : 0.0f;
        float dov = (q_valid && col < d) ? d_o[off] : 0.0f;
        float ov = (q_valid && col < d) ? o[off] : 0.0f;
        q_reg[e] = qv;
        do_reg[e] = dov;
        dq_reg[e] = 0.0f;
        delta_acc = fma(dov, ov, delta_acc);
    }
    float di = simd_sum(delta_acc);
    float lse_i = q_valid ? lse[ulong(bh_q) * ulong(p.s_q) + ulong(q_row)] : 0.0f;
    if (q_valid && lane == 0u) {
        delta_out[ulong(bh_q) * ulong(p.s_q) + ulong(q_row)] = di;
    }

    threadgroup float sK[2048];
    threadgroup float sV[2048];

    uint kv_end = (p.is_causal != 0u) ? min(p.s_kv, tgid.x * 4u + 4u) : p.s_kv;
    for (uint k0 = 0u; k0 < kv_end; k0 += bc) {
        uint tile_len = min(bc, kv_end - k0);
        uint tile_elems = tile_len * d;
        for (uint idx = tid; idx < tile_elems; idx += 128u) {
            uint j = idx / d;
            uint col = idx % d;
            ulong off = kv_head_base + ulong(k0 + j) * ulong(d) + ulong(col);
            sK[idx] = k[off];
            sV[idx] = v[off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            for (uint j = 0u; j < tile_len; ++j) {
                uint kj = k0 + j;
                if (p.is_causal != 0u && kj > q_row) break;
                uint row_off = j * d;
                float qk_dot = 0.0f;
                float dp_dot = 0.0f;
                for (uint e = 0u; e < n_e; ++e) {
                    uint col = lane + (e << 5);
                    if (col < d) {
                        qk_dot = fma(q_reg[e], sK[row_off + col], qk_dot);
                        dp_dot = fma(do_reg[e], sV[row_off + col], dp_dot);
                    }
                }
                float score = simd_sum(qk_dot);
                float dp_ij = simd_sum(dp_dot);
                float p_ij = exp(score - lse_i);
                float ds_ij = p_ij * (dp_ij - di);
                for (uint e = 0u; e < n_e; ++e) {
                    uint col = lane + (e << 5);
                    if (col < d) dq_reg[e] = fma(ds_ij, sK[row_off + col], dq_reg[e]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        ulong dq_off = q_head_base + ulong(q_row) * ulong(d);
        for (uint e = 0u; e < n_e; ++e) {
            uint col = lane + (e << 5);
            if (col < d) dq[dq_off + col] = dq_reg[e] * p.scale;
        }
    }
}

/// Grid: `(ceil(s_kv / 4), batch * h_kv, 1)`, Threadgroup: `(128, 1, 1)`.
/// Zero-atomic GQA-native `dK`, `dV` backward pass.
kernel void prim_sdpa_bwd_dkv_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* d_o [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dv [[buffer(7)]],
    constant SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bh_kv = tgid.y;
    if (bh_kv >= p.batch * p.h_kv) return;
    uint b = bh_kv / p.h_kv;
    uint hkv = bh_kv % p.h_kv;
    uint rep = p.h_q / p.h_kv;

    uint d = p.d;
    uint br = (d <= 128u) ? 16u : 8u;
    uint n_e = (d + 31u) >> 5;
    uint kv_row = tgid.x * 4u + sg;
    bool kv_valid = (kv_row < p.s_kv);

    ulong kv_head_base = ulong(bh_kv) * ulong(p.s_kv) * ulong(d);
    float k_reg[8];
    float v_reg[8];
    float dk_reg[8];
    float dv_reg[8];
    for (uint e = 0u; e < n_e; ++e) {
        uint col = lane + (e << 5);
        ulong off = kv_head_base + ulong(kv_row) * ulong(d) + col;
        k_reg[e] = (kv_valid && col < d) ? k[off] * p.scale : 0.0f;
        v_reg[e] = (kv_valid && col < d) ? v[off] : 0.0f;
        dk_reg[e] = 0.0f;
        dv_reg[e] = 0.0f;
    }

    threadgroup float sQ[2048];
    threadgroup float sdO[2048];
    threadgroup float sLse[16];
    threadgroup float sDelta[16];

    uint q_start = (p.is_causal != 0u) ? (tgid.x * 4u) : 0u;
    for (uint r = 0u; r < rep; ++r) {
        uint bh_q = b * p.h_q + hkv * rep + r;
        ulong q_head_base = ulong(bh_q) * ulong(p.s_q) * ulong(d);
        ulong stat_base = ulong(bh_q) * ulong(p.s_q);

        for (uint q0 = q_start; q0 < p.s_q; q0 += br) {
            uint tile_len = min(br, p.s_q - q0);
            uint tile_elems = tile_len * d;
            for (uint idx = tid; idx < tile_elems; idx += 128u) {
                uint i = idx / d;
                uint col = idx % d;
                ulong off = q_head_base + ulong(q0 + i) * ulong(d) + ulong(col);
                sQ[idx] = q[off];
                sdO[idx] = d_o[off];
            }
            if (tid < tile_len) {
                sLse[tid] = lse[stat_base + ulong(q0 + tid)];
                sDelta[tid] = delta[stat_base + ulong(q0 + tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kv_valid) {
                for (uint i = 0u; i < tile_len; ++i) {
                    uint qi = q0 + i;
                    if (p.is_causal != 0u && qi < kv_row) continue;
                    uint row_off = i * d;
                    float qk_dot = 0.0f;
                    float dp_dot = 0.0f;
                    for (uint e = 0u; e < n_e; ++e) {
                        uint col = lane + (e << 5);
                        if (col < d) {
                            qk_dot = fma(sQ[row_off + col], k_reg[e], qk_dot);
                            dp_dot = fma(sdO[row_off + col], v_reg[e], dp_dot);
                        }
                    }
                    float score = simd_sum(qk_dot);
                    float dp_ij = simd_sum(dp_dot);
                    float p_ij = exp(score - sLse[i]);
                    float ds_ij = p_ij * (dp_ij - sDelta[i]);
                    for (uint e = 0u; e < n_e; ++e) {
                        uint col = lane + (e << 5);
                        if (col < d) {
                            dv_reg[e] = fma(p_ij, sdO[row_off + col], dv_reg[e]);
                            dk_reg[e] = fma(ds_ij, sQ[row_off + col], dk_reg[e]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (kv_valid) {
        ulong kv_off = kv_head_base + ulong(kv_row) * ulong(d);
        for (uint e = 0u; e < n_e; ++e) {
            uint col = lane + (e << 5);
            if (col < d) {
                dk[kv_off + col] = dk_reg[e] * p.scale;
                dv[kv_off + col] = dv_reg[e];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Fused Causal-Mask Softmax & Softmax Backward (1 simdgroup/row, 0 barriers, single-read reg cache)
// ----------------------------------------------------------------------------

/// Grid: `(ceil(s_q / 4), batch_heads, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups = 4 rows).
kernel void prim_causal_softmax_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CausalSoftmaxParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x * 4u + sg;
    uint bh = tgid.y;
    if (qi >= p.s_q || bh >= p.batch_heads) return;
    ulong base = (ulong(bh) * ulong(p.s_q) + ulong(qi)) * ulong(p.s_kv);
    uint valid_len = (p.is_causal != 0u) ? min(p.s_kv, qi + 1u) : p.s_kv;

    if (p.s_kv <= 512u) {
        float vals[16];
        float lmax = -INFINITY;
        uint n_it = 0u;
        for (uint j = lane; j < valid_len; j += 32u) {
            float v = src[base + j];
            vals[n_it++] = v;
            lmax = max(lmax, v);
        }
        float rmax = simd_max(lmax);
        float lsum = 0.0f;
        for (uint k = 0u; k < n_it; ++k) {
            float e = exp(vals[k] - rmax);
            vals[k] = e;
            lsum += e;
        }
        float tot = simd_sum(lsum);
        float inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        uint idx = 0u;
        for (uint j = lane; j < valid_len; j += 32u) {
            dst[base + j] = vals[idx++] * inv_sum;
        }
        for (uint j = valid_len + lane; j < p.s_kv; j += 32u) {
            dst[base + j] = 0.0f;
        }
        return;
    }

    float lmax = -INFINITY;
    for (uint j = lane; j < valid_len; j += 32u) lmax = max(lmax, src[base + j]);
    float rmax = simd_max(lmax);

    float lsum = 0.0f;
    for (uint j = lane; j < valid_len; j += 32u) lsum += exp(src[base + j] - rmax);
    float tot = simd_sum(lsum);
    float inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;

    for (uint j = lane; j < valid_len; j += 32u) {
        dst[base + j] = exp(src[base + j] - rmax) * inv_sum;
    }
    for (uint j = valid_len + lane; j < p.s_kv; j += 32u) {
        dst[base + j] = 0.0f;
    }
}

/// Grid: `(ceil(rows / 4), 1, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups = 4 rows).
/// Computes `ds[r, j] = probs[r, j] * (dp[r, j] - sum_k(dp[r, k] * probs[r, k])) * scale`.
kernel void prim_softmax_bwd_f32(
    device const float* dp [[buffer(0)]],
    device const float* probs [[buffer(1)]],
    device float* ds [[buffer(2)]],
    constant SoftmaxBwdParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);

    if (p.cols <= 512u) {
        float dpv[16];
        float pv[16];
        float acc = 0.0f;
        uint n_it = 0u;
        for (uint j = lane; j < p.cols; j += 32u) {
            float d = dp[base + j];
            float pr = probs[base + j];
            dpv[n_it] = d;
            pv[n_it++] = pr;
            acc = fma(d, pr, acc);
        }
        float dot = simd_sum(acc);
        uint idx = 0u;
        for (uint j = lane; j < p.cols; j += 32u) {
            ds[base + j] = pv[idx] * (dpv[idx] - dot) * p.scale;
            ++idx;
        }
        return;
    }

    float acc = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        acc = fma(dp[base + j], probs[base + j], acc);
    }
    float dot = simd_sum(acc);
    for (uint j = lane; j < p.cols; j += 32u) {
        ds[base + j] = probs[base + j] * (dp[base + j] - dot) * p.scale;
    }
}

// ----------------------------------------------------------------------------
// 7. Fused DiT adaLN-Zero Modulation & Gate-Residual-Add (float4 + 2D Coalesced Reduce)
// ----------------------------------------------------------------------------

/// `y[b, s, d] = x[b, s, d] * (1.0 + mod_all[b, scale_off + d]) + mod_all[b, shift_off + d]`.
kernel void prim_adaln_mod_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* mod_all [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p._pad0 != 0u) {
        uint dim4 = p.dim >> 2;
        ulong total4 = ulong(p.batch) * ulong(p.seq) * ulong(dim4);
        if (ulong(gid) >= total4) return;
        uint d4 = gid % dim4;
        uint b = (gid / dim4) / p.seq;
        ulong mb = ulong(b) * ulong(p.mod_stride);
        float4 shift = *(device const float4*)(mod_all + mb + ulong(p.shift_off) + ulong(d4 << 2));
        float4 scale = *(device const float4*)(mod_all + mb + ulong(p.scale_off) + ulong(d4 << 2));
        float4 xv = ((device const float4*)x)[gid];
        ((device float4*)y)[gid] = fma(xv, 1.0f + scale, shift);
        return;
    }
    ulong total = ulong(p.batch) * ulong(p.seq) * ulong(p.dim);
    if (ulong(gid) >= total) return;
    uint d = gid % p.dim;
    uint b = (gid / p.dim) / p.seq;
    ulong mb = ulong(b) * ulong(p.mod_stride);
    float shift = mod_all[mb + ulong(p.shift_off) + ulong(d)];
    float scale = mod_all[mb + ulong(p.scale_off) + ulong(d)];
    y[gid] = fma(x[gid], 1.0f + scale, shift);
}

/// `dx[b, s, d] = dy[b, s, d] * (1.0 + mod_all[b, scale_off + d])`.
kernel void prim_adaln_mod_bwd_dx_f32(
    device const float* dy [[buffer(0)]],
    device const float* mod_all [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p._pad0 != 0u) {
        uint dim4 = p.dim >> 2;
        ulong total4 = ulong(p.batch) * ulong(p.seq) * ulong(dim4);
        if (ulong(gid) >= total4) return;
        uint d4 = gid % dim4;
        uint b = (gid / dim4) / p.seq;
        ulong mb = ulong(b) * ulong(p.mod_stride);
        float4 scale = *(device const float4*)(mod_all + mb + ulong(p.scale_off) + ulong(d4 << 2));
        ((device float4*)dx)[gid] = ((device const float4*)dy)[gid] * (1.0f + scale);
        return;
    }
    ulong total = ulong(p.batch) * ulong(p.seq) * ulong(p.dim);
    if (ulong(gid) >= total) return;
    uint d = gid % p.dim;
    uint b = (gid / p.dim) / p.seq;
    ulong mb = ulong(b) * ulong(p.mod_stride);
    float scale = mod_all[mb + ulong(p.scale_off) + ulong(d)];
    dx[gid] = dy[gid] * (1.0f + scale);
}

/// 2D coalesced seq reduction: Grid `(ceil(dim / 16), batch, 1)`, TG `(128, 1, 1)` (8 seq-workers x 16 cols).
kernel void prim_adaln_mod_bwd_dmod_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* d_mod_all [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint cl = tid & 15u;
    uint sw = tid >> 4;
    uint d = tgid.x * 16u + cl;
    uint b = tgid.y;
    float a_shift = 0.0f;
    float a_scale = 0.0f;
    if (b < p.batch && d < p.dim) {
        ulong base = ulong(b) * ulong(p.seq) * ulong(p.dim) + ulong(d);
        for (uint s = sw; s < p.seq; s += 8u) {
            ulong off = base + ulong(s) * ulong(p.dim);
            float g = dy[off];
            a_shift += g;
            a_scale = fma(g, x[off], a_scale);
        }
    }
    threadgroup float sm_sh[8][16];
    threadgroup float sm_sc[8][16];
    sm_sh[sw][cl] = a_shift;
    sm_sc[sw][cl] = a_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sw == 0u && b < p.batch && d < p.dim) {
        ulong mb = ulong(b) * ulong(p.mod_stride);
        d_mod_all[mb + ulong(p.shift_off) + ulong(d)] =
            sm_sh[0][cl] + sm_sh[1][cl] + sm_sh[2][cl] + sm_sh[3][cl]
          + sm_sh[4][cl] + sm_sh[5][cl] + sm_sh[6][cl] + sm_sh[7][cl];
        d_mod_all[mb + ulong(p.scale_off) + ulong(d)] =
            sm_sc[0][cl] + sm_sc[1][cl] + sm_sc[2][cl] + sm_sc[3][cl]
          + sm_sc[4][cl] + sm_sc[5][cl] + sm_sc[6][cl] + sm_sc[7][cl];
    }
}

/// `out[b, s, d] = res[b, s, d] + x[b, s, d] * mod_all[b, shift_off + d]` (`shift_off` holds `gate_off`).
kernel void prim_gate_add_fwd_f32(
    device const float* res [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* mod_all [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AdaLnParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p._pad0 != 0u) {
        uint dim4 = p.dim >> 2;
        ulong total4 = ulong(p.batch) * ulong(p.seq) * ulong(dim4);
        if (ulong(gid) >= total4) return;
        uint d4 = gid % dim4;
        uint b = (gid / dim4) / p.seq;
        float4 gate = *(device const float4*)(mod_all + ulong(b) * ulong(p.mod_stride) + ulong(p.shift_off) + ulong(d4 << 2));
        ((device float4*)out)[gid] = fma(((device const float4*)x)[gid], gate, ((device const float4*)res)[gid]);
        return;
    }
    ulong total = ulong(p.batch) * ulong(p.seq) * ulong(p.dim);
    if (ulong(gid) >= total) return;
    uint d = gid % p.dim;
    uint b = (gid / p.dim) / p.seq;
    float gate = mod_all[ulong(b) * ulong(p.mod_stride) + ulong(p.shift_off) + ulong(d)];
    out[gid] = fma(x[gid], gate, res[gid]);
}

/// `dx[b, s, d] = dy[b, s, d] * mod_all[b, shift_off + d]`.
kernel void prim_gate_add_bwd_dx_f32(
    device const float* dy [[buffer(0)]],
    device const float* mod_all [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p._pad0 != 0u) {
        uint dim4 = p.dim >> 2;
        ulong total4 = ulong(p.batch) * ulong(p.seq) * ulong(dim4);
        if (ulong(gid) >= total4) return;
        uint d4 = gid % dim4;
        uint b = (gid / dim4) / p.seq;
        float4 gate = *(device const float4*)(mod_all + ulong(b) * ulong(p.mod_stride) + ulong(p.shift_off) + ulong(d4 << 2));
        ((device float4*)dx)[gid] = ((device const float4*)dy)[gid] * gate;
        return;
    }
    ulong total = ulong(p.batch) * ulong(p.seq) * ulong(p.dim);
    if (ulong(gid) >= total) return;
    uint d = gid % p.dim;
    uint b = (gid / p.dim) / p.seq;
    float gate = mod_all[ulong(b) * ulong(p.mod_stride) + ulong(p.shift_off) + ulong(d)];
    dx[gid] = dy[gid] * gate;
}

/// 2D coalesced seq reduction: Grid `(ceil(dim / 16), batch, 1)`, TG `(128, 1, 1)` (8 seq-workers x 16 cols).
kernel void prim_gate_add_bwd_dmod_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* d_mod_all [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint cl = tid & 15u;
    uint sw = tid >> 4;
    uint d = tgid.x * 16u + cl;
    uint b = tgid.y;
    float acc = 0.0f;
    if (b < p.batch && d < p.dim) {
        ulong base = ulong(b) * ulong(p.seq) * ulong(p.dim) + ulong(d);
        for (uint s = sw; s < p.seq; s += 8u) {
            ulong off = base + ulong(s) * ulong(p.dim);
            acc = fma(dy[off], x[off], acc);
        }
    }
    threadgroup float sm[8][16];
    sm[sw][cl] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sw == 0u && b < p.batch && d < p.dim) {
        d_mod_all[ulong(b) * ulong(p.mod_stride) + ulong(p.shift_off) + ulong(d)] =
            sm[0][cl] + sm[1][cl] + sm[2][cl] + sm[3][cl]
          + sm[4][cl] + sm[5][cl] + sm[6][cl] + sm[7][cl];
    }
}
