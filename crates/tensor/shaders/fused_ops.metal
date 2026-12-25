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
// 2. Fused RMSNorm Forward & Backward
// ----------------------------------------------------------------------------

kernel void prim_rms_norm_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    threadgroup float sg_buf[4];
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float ss = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        float v = x[base + j];
        ss = fma(v, v, ss);
    }
    float s = simd_sum(ss);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = precise::rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = sg_buf[0];
    if (tid == 0u) rstd_out[row] = rstd;

    bool has_w = (p.flags & 1u) != 0u;
    for (uint j = tid; j < p.cols; j += 128u) {
        float val = x[base + j] * rstd;
        if (has_w) val *= w[j];
        y[base + j] = val;
    }
}

kernel void prim_rms_norm_bwd_dx_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device float* dx [[buffer(4)]],
    constant NormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    threadgroup float sg_buf[4];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float rstd = rstd_in[row];
    bool has_w = (p.flags & 1u) != 0u;

    float acc = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        acc = fma(g, x[base + j], acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = (tot / float(p.cols)) * rstd * rstd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c = sg_buf[0];

    for (uint j = tid; j < p.cols; j += 128u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        dx[base + j] = rstd * fma(-x[base + j], c, g);
    }
}

kernel void prim_rms_norm_bwd_dw_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* rstd_in [[buffer(2)]],
    device float* dw [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.cols) return;
    float acc = 0.0f;
    for (uint r = 0u; r < p.rows; ++r) {
        ulong off = ulong(r) * ulong(p.cols) + ulong(j);
        acc = fma(dy[off] * x[off], rstd_in[r], acc);
    }
    dw[j] = acc;
}

// ----------------------------------------------------------------------------
// 3. Fused LayerNorm Forward & Backward
// ----------------------------------------------------------------------------

kernel void prim_layer_norm_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    threadgroup float sg_buf[4];
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float sum = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) sum += x[base + j];
    float s = simd_sum(sum);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = tot / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sg_buf[0];

    float var_acc = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        float d = x[base + j] - mean;
        var_acc = fma(d, d, var_acc);
    }
    float vs = simd_sum(var_acc);
    if (lane == 0u) sg_buf[sg] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = precise::rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = sg_buf[0];

    if (tid == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    bool has_w = (p.flags & 1u) != 0u;
    bool has_b = (p.flags & 2u) != 0u;
    for (uint j = tid; j < p.cols; j += 128u) {
        float val = (x[base + j] - mean) * rstd;
        if (has_w) val *= w[j];
        if (has_b) val += b[j];
        y[base + j] = val;
    }
}

kernel void prim_layer_norm_bwd_dx_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* mean_in [[buffer(3)]],
    device const float* rstd_in [[buffer(4)]],
    device float* dx [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    threadgroup float sg1[4];
    threadgroup float sg2[4];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float mean = mean_in[row];
    float rstd = rstd_in[row];
    bool has_w = (p.flags & 1u) != 0u;

    float a1 = 0.0f;
    float a2 = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        float xh = (x[base + j] - mean) * rstd;
        a1 += g;
        a2 = fma(g, xh, a2);
    }
    float s1 = simd_sum(a1);
    float s2 = simd_sum(a2);
    if (lane == 0u) { sg1[sg] = s1; sg2[sg] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t1 = simd_sum((lane < 4u) ? sg1[lane] : 0.0f);
        float t2 = simd_sum((lane < 4u) ? sg2[lane] : 0.0f);
        if (lane == 0u) {
            float inv_n = 1.0f / float(p.cols);
            sg1[0] = t1 * inv_n;
            sg2[0] = t2 * inv_n;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c1 = sg1[0];
    float c2 = sg2[0];

    for (uint j = tid; j < p.cols; j += 128u) {
        float g = dy[base + j] * (has_w ? w[j] : 1.0f);
        float xh = (x[base + j] - mean) * rstd;
        dx[base + j] = rstd * (g - c1 - xh * c2);
    }
}

kernel void prim_layer_norm_bwd_dw_db_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device float* dw [[buffer(4)]],
    device float* db [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.cols) return;
    bool has_w = (p.flags & 1u) != 0u;
    bool has_b = (p.flags & 2u) != 0u;
    float aw = 0.0f;
    float ab = 0.0f;
    for (uint r = 0u; r < p.rows; ++r) {
        ulong off = ulong(r) * ulong(p.cols) + ulong(j);
        float g = dy[off];
        if (has_w) aw = fma(g, (x[off] - mean_in[r]) * rstd_in[r], aw);
        if (has_b) ab += g;
    }
    if (has_w) dw[j] = aw;
    if (has_b) db[j] = ab;
}

// ----------------------------------------------------------------------------
// 4. Fused SwiGLU Forward & Backward
// ----------------------------------------------------------------------------

kernel void prim_swiglu_fwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float g = gate[gid];
    float sig = (g >= -80.0f) ? (1.0f / (1.0f + precise::exp(-g))) : 0.0f;
    out[gid] = (g * sig) * up[gid];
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
    if (gid >= p.count) return;
    float d = dy[gid];
    float g = gate[gid];
    float u = up[gid];
    float sig = (g >= -80.0f) ? (1.0f / (1.0f + precise::exp(-g))) : 0.0f;
    float silu_g = g * sig;
    dup[gid] = d * silu_g;
    dgate[gid] = d * u * sig * fma(g, 1.0f - sig, 1.0f);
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
// 6. Fused Causal-Mask Softmax & Softmax Backward (for Hardware-GEMM Attention)
// ----------------------------------------------------------------------------

/// Grid: `(s_q, batch_heads, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups).
kernel void prim_causal_softmax_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CausalSoftmaxParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint bh = tgid.y;
    if (qi >= p.s_q || bh >= p.batch_heads) return;
    ulong base = (ulong(bh) * ulong(p.s_q) + ulong(qi)) * ulong(p.s_kv);
    uint valid_len = (p.is_causal != 0u) ? min(p.s_kv, qi + 1u) : p.s_kv;
    threadgroup float sg_buf[4];

    float lmax = -INFINITY;
    for (uint j = tid; j < valid_len; j += 128u) {
        lmax = max(lmax, src[base + j]);
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max((lane < 4u) ? sg_buf[lane] : -INFINITY);
        if (lane == 0u) sg_buf[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = sg_buf[0];

    float lsum = 0.0f;
    for (uint j = tid; j < valid_len; j += 128u) {
        lsum += exp(src[base + j] - rmax);
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = sg_buf[0];

    for (uint j = tid; j < valid_len; j += 128u) {
        dst[base + j] = exp(src[base + j] - rmax) * inv_sum;
    }
    for (uint j = valid_len + tid; j < p.s_kv; j += 128u) {
        dst[base + j] = 0.0f;
    }
}

/// Grid: `(rows, 1, 1)` threadgroups, TG: `(128, 1, 1)`.
/// Computes `ds[r, j] = probs[r, j] * (dp[r, j] - sum_k(dp[r, k] * probs[r, k])) * scale`.
kernel void prim_softmax_bwd_f32(
    device const float* dp [[buffer(0)]],
    device const float* probs [[buffer(1)]],
    device float* ds [[buffer(2)]],
    constant SoftmaxBwdParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    threadgroup float sg_buf[4];

    float acc = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        acc = fma(dp[base + j], probs[base + j], acc);
    }
    float ss = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = sg_buf[0];

    for (uint j = tid; j < p.cols; j += 128u) {
        ds[base + j] = probs[base + j] * (dp[base + j] - dot) * p.scale;
    }
}

// ----------------------------------------------------------------------------
// 7. Fused DiT adaLN-Zero Modulation & Gate-Residual-Add (Zero Narrow Copies)
// ----------------------------------------------------------------------------

/// `y[b, s, d] = x[b, s, d] * (1.0 + mod_all[b, scale_off + d]) + mod_all[b, shift_off + d]`.
kernel void prim_adaln_mod_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* mod_all [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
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
    ulong total = ulong(p.batch) * ulong(p.seq) * ulong(p.dim);
    if (ulong(gid) >= total) return;
    uint d = gid % p.dim;
    uint b = (gid / p.dim) / p.seq;
    ulong mb = ulong(b) * ulong(p.mod_stride);
    float scale = mod_all[mb + ulong(p.scale_off) + ulong(d)];
    dx[gid] = dy[gid] * (1.0f + scale);
}

/// Coalesced reduction over `seq`: writes `d_shift` and `d_scale` directly into zeroed `d_mod_all[B, mod_stride]`.
kernel void prim_adaln_mod_bwd_dmod_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* d_mod_all [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.dim;
    if (gid >= total) return;
    uint b = gid / p.dim;
    uint d = gid % p.dim;
    ulong base = ulong(b) * ulong(p.seq) * ulong(p.dim) + ulong(d);
    float a_shift = 0.0f;
    float a_scale = 0.0f;
    for (uint s = 0u; s < p.seq; ++s) {
        ulong off = base + ulong(s) * ulong(p.dim);
        float g = dy[off];
        a_shift += g;
        a_scale = fma(g, x[off], a_scale);
    }
    ulong mb = ulong(b) * ulong(p.mod_stride);
    d_mod_all[mb + ulong(p.shift_off) + ulong(d)] = a_shift;
    d_mod_all[mb + ulong(p.scale_off) + ulong(d)] = a_scale;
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
    ulong total = ulong(p.batch) * ulong(p.seq) * ulong(p.dim);
    if (ulong(gid) >= total) return;
    uint d = gid % p.dim;
    uint b = (gid / p.dim) / p.seq;
    float gate = mod_all[ulong(b) * ulong(p.mod_stride) + ulong(p.shift_off) + ulong(d)];
    dx[gid] = dy[gid] * gate;
}

/// Coalesced reduction over `seq`: writes `d_gate` into zeroed `d_mod_all[B, mod_stride]`.
kernel void prim_gate_add_bwd_dmod_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* d_mod_all [[buffer(2)]],
    constant AdaLnParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.dim;
    if (gid >= total) return;
    uint b = gid / p.dim;
    uint d = gid % p.dim;
    ulong base = ulong(b) * ulong(p.seq) * ulong(p.dim) + ulong(d);
    float acc = 0.0f;
    for (uint s = 0u; s < p.seq; ++s) {
        ulong off = base + ulong(s) * ulong(p.dim);
        acc = fma(dy[off], x[off], acc);
    }
    d_mod_all[ulong(b) * ulong(p.mod_stride) + ulong(p.shift_off) + ulong(d)] = acc;
}
