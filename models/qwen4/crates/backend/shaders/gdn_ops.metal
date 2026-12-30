// Native Metal 4 Gated DeltaNet kernels (`clade:DES-398` Phase M1).
// Complete 30-layer DeltaNet forward in 3 native dispatches (zero intermediate copies!):
//   1. `gdn_conv_silu_qknorm_gbeta_native` (conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta),
//      reading directly from fused `in_proj[S, stride]`)
//   2. `gdn_gated_delta_step_native` (in-place FP32 recurrent state update, zero 2MB/layer copy!)
//   3. `gdn_rms_norm_gated_native`   (reads gate `z` directly from fused `in_proj[S, stride]`)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct GdnParams {
    uint S;
    uint HK;        // 16
    uint HV;        // 32
    uint D;         // 128
    uint conv_k;    // 4
    uint in_stride; // 12352
    uint z_off;     // 8192
    uint b_off;     // 12288
    uint a_off;     // 12320
    uint use_sigmoid; // 0 = SiLU (Qwen4 default), 1 = sigmoid
    float eps;      // 1e-6
};

// ---------------------------------------------------------------------------
// 1. MEGA-FUSED Conv1d(K=4) + SiLU + Q/K L2-norm + conv_state + (g, beta) (`clade:RFC-69`)
//    Folds the (g, beta) computation into the conv dispatch (one extra simdgroup row).
//     Grid: (32, ceil((2*HK + HV + 1) / 4) * 4, S), Threadgroup: (32, 4, 1).
//       - `head < 2*HK + HV`: exact Conv1d + SiLU + Q/K L2-norm + conv_state update
//       - `head == 2*HK + HV`: computes `(g_out, beta_out)` for `hv = lane < p.HV`!
// ---------------------------------------------------------------------------

kernel void gdn_conv_silu_qknorm_gbeta_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* prev_conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]],
    const device float* a_log [[buffer(3)]],
    const device bfloat* dt_bias [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],
    device bfloat* v_out [[buffer(7)]],
    device bfloat* new_conv_state [[buffer(8)]],
    device float* g_out [[buffer(9)]],
    device float* beta_out [[buffer(10)]],
    constant GdnParams& p [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head = gid.y;
    uint s = gid.z;
    uint total_heads = 2 * p.HK + p.HV;
    if (head > total_heads || s >= p.S) {
        return;
    }

    if (head == total_heads) {
        if (lane < p.HV) {
            size_t row = size_t(s) * size_t(p.in_stride);
            size_t out_idx = size_t(s) * size_t(p.HV) + lane;
            float av = float(proj_all[row + p.a_off + lane]) + float(dt_bias[lane]);
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            float a_exp = exp(float(a_log[lane]));
            g_out[out_idx] = exp(-a_exp * sp);
            float bv = float(proj_all[row + p.b_off + lane]);
            beta_out[out_idx] = 1.0f / (1.0f + exp(-bv));
        }
        return;
    }

    uint conv_dim = total_heads * p.D;
    uint keep = p.conv_k - 1;
    uint elems = p.D >> 5; // 4 for D=128
    uint d_base = lane * elems; // contiguous bfloat4 per lane!

    float vals[8];
    float sum_sq = 0.0f;

    for (uint i = 0; i < elems; ++i) {
        uint d_idx = d_base + i;
        uint ch = head * p.D + d_idx;
        const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);

        float acc = 0.0f;
        for (uint k = 0; k < p.conv_k; ++k) {
            int t_in = int(s) + int(k) - int(keep);
            float x_tap;
            if (t_in < 0) {
                x_tap = float(prev_conv_state[size_t(t_in + int(keep)) * size_t(conv_dim) + ch]);
            } else {
                x_tap = float(proj_all[size_t(t_in) * size_t(p.in_stride) + ch]);
            }
            acc = fma(x_tap, float(cw[k]), acc);
        }
        float silu_v = acc / (1.0f + exp(-acc));
        vals[i] = silu_v;
        if (head < 2 * p.HK) {
            sum_sq = fma(silu_v, silu_v, sum_sq);
        }

        if (s == p.S - 1) {
            for (uint k = 0; k < keep; ++k) {
                int t_src = int(p.S) - int(keep) + int(k);
                bfloat v_st;
                if (t_src < 0) {
                    v_st = prev_conv_state[size_t(t_src + int(keep)) * size_t(conv_dim) + ch];
                } else {
                    v_st = proj_all[size_t(t_src) * size_t(p.in_stride) + ch];
                }
                new_conv_state[size_t(k) * size_t(conv_dim) + ch] = v_st;
            }
        }
    }

    if (head < p.HK) {
        float total_sq = simd_sum(sum_sq);
        float scale = rsqrt(total_sq + 1e-6f) * rsqrt(float(p.D));
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(head)) * size_t(p.D);
        if (elems == 4) {
            *reinterpret_cast<device bfloat4*>(q_out + out_base + d_base) = bfloat4(
                bfloat(vals[0] * scale), bfloat(vals[1] * scale),
                bfloat(vals[2] * scale), bfloat(vals[3] * scale)
            );
        } else {
            for (uint i = 0; i < elems; ++i) {
                q_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else if (head < 2 * p.HK) {
        uint kh = head - p.HK;
        float total_sq = simd_sum(sum_sq);
        float scale = rsqrt(total_sq + 1e-6f);
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(kh)) * size_t(p.D);
        if (elems == 4) {
            *reinterpret_cast<device bfloat4*>(k_out + out_base + d_base) = bfloat4(
                bfloat(vals[0] * scale), bfloat(vals[1] * scale),
                bfloat(vals[2] * scale), bfloat(vals[3] * scale)
            );
        } else {
            for (uint i = 0; i < elems; ++i) {
                k_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else {
        uint vh = head - 2 * p.HK;
        size_t out_base = (size_t(s) * size_t(p.HV) + size_t(vh)) * size_t(p.D);
        if (elems == 4) {
            *reinterpret_cast<device bfloat4*>(v_out + out_base + d_base) = bfloat4(
                bfloat(vals[0]), bfloat(vals[1]), bfloat(vals[2]), bfloat(vals[3])
            );
        } else {
            for (uint i = 0; i < elems; ++i) {
                v_out[out_base + d_base + i] = bfloat(vals[i]);
            }
        }
    }
}

// 7-shuffle transposed butterfly reducing 4 rows simultaneously in exact `simd_sum` pair order
// (`clade:DES-476` P2, inspired by `lithos-metal/kernels/common/gdn_mixer.metal:169-185`).
// Lane `GDN_TREE_LANE(j)` receives the exact 32-lane sum of `p_j` (`0->0, 1->2, 2->1, 3->3`).
inline float gdn_tree4(float p0, float p1, float p2, float p3, uint lane) {
    bool b0 = (lane & 1u) != 0u;
    bool b1 = (lane & 2u) != 0u;
    float k0 = b0 ? p2 : p0;
    float k1 = b0 ? p3 : p1;
    k0 += simd_shuffle_xor(b0 ? p0 : p2, ushort(1));
    k1 += simd_shuffle_xor(b0 ? p1 : p3, ushort(1));
    float m = b1 ? k1 : k0;
    m += simd_shuffle_xor(b1 ? k0 : k1, ushort(2));
    m += simd_shuffle_xor(m, ushort(4));
    m += simd_shuffle_xor(m, ushort(8));
    m += simd_shuffle_xor(m, ushort(16));
    return m;
}
#define GDN_TREE_LANE(j) ushort((((j) >> 1u) & 1u) | (((j) & 1u) << 1u))

// ---------------------------------------------------------------------------
// 2. Packed Gated DeltaNet Recurrence (`Hv=32, Hk=16, D=128`)
//    Reads `state_in` and writes `state_out` (can alias the exact same buffer for
//    zero-copy in-place update during S=1 decode and prefill!).
//    Grid: (32, D / 4, HV) -> Threadgroup: (32, 4, 1) (4 simdgroups each own 4 Dv rows = 16 rows/TG).
// ---------------------------------------------------------------------------

kernel void gdn_gated_delta_step_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* y_out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant GdnParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    // Each simdgroup handles 4 consecutive Dv rows (`dv0..dv0+3`) of one value head `hv`.
    constexpr uint NR = 4;
    uint dv0 = gid.y * NR;
    uint hv = gid.z;
    if (dv0 >= p.D || hv >= p.HV) {
        return;
    }

    uint ratio = p.HV / p.HK;
    uint hk = hv / ratio;
    uint dk = p.D; // 128
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;

    // Load 4 rows of recurrent state `[NR][4]` (128 cols across 32 lanes = 4 cols/lane).
    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        const device float4* sp = reinterpret_cast<const device float4*>(state_in + row_off);
        float4 sv = sp[0];
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint t = 0; t < p.S; ++t) {
        float gt = g[size_t(t) * size_t(p.HV) + hv];
        float bt = beta[size_t(t) * size_t(p.HV) + hv];

        size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4;
        bfloat4 q4 = *reinterpret_cast<const device bfloat4*>(q + qk_off);
        bfloat4 k4 = *reinterpret_cast<const device bfloat4*>(k + qk_off);
        float qv[4] = {float(q4.x), float(q4.y), float(q4.z), float(q4.w)};
        float kv[4] = {float(k4.x), float(k4.y), float(k4.z), float(k4.w)};

        size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

        // 4-row `tree4` transposed butterfly: 18 SIMD shuffles/token instead of 40!
        float kv_p[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            kv_p[r] = fma(st[r][0], kv[0],
                      fma(st[r][1], kv[1],
                      fma(st[r][2], kv[2], st[r][3] * kv[3])));
        }
        float kv_m = gdn_tree4(kv_p[0], kv_p[1], kv_p[2], kv_p[3], lane);

        float y_p[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            float kv_mem = simd_shuffle(kv_m, GDN_TREE_LANE(r));
            float delta = (float(v[v_base + r]) - kv_mem) * bt;
            st[r][0] = fma(kv[0], delta, st[r][0]);
            st[r][1] = fma(kv[1], delta, st[r][1]);
            st[r][2] = fma(kv[2], delta, st[r][2]);
            st[r][3] = fma(kv[3], delta, st[r][3]);
            y_p[r] = fma(st[r][0], qv[0],
                     fma(st[r][1], qv[1],
                     fma(st[r][2], qv[2], st[r][3] * qv[3])));
        }
        float y_m = gdn_tree4(y_p[0], y_p[1], y_p[2], y_p[3], lane);
        if (lane < 4u) {
            uint r_out = ((lane & 1u) << 1u) | ((lane >> 1u) & 1u);
            y_out[v_base + r_out] = bfloat(y_m);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        device float4* dp = reinterpret_cast<device float4*>(state_out + row_off);
        dp[0] = float4(st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}

// ---------------------------------------------------------------------------
// 3. Strided Gated RMSNorm reading gate `z` directly from fused `in_proj`
//    Grid: (32, HV, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void gdn_rms_norm_gated_native(
    const device bfloat* y_in [[buffer(0)]],
    const device bfloat* proj_all [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant GdnParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint hv = gid.y;
    uint s = gid.z;
    if (hv >= p.HV || s >= p.S) {
        return;
    }
    uint elems = p.D >> 5; // 4
    size_t y_base = (size_t(s) * size_t(p.HV) + size_t(hv)) * size_t(p.D);
    size_t z_base = size_t(s) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(p.D);

    if (elems == 4) {
        uint d_off = lane * 4;
        float4 xv = float4(*reinterpret_cast<const device bfloat4*>(y_in + y_base + d_off));
        float sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
        float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

        float4 gv = float4(*reinterpret_cast<const device bfloat4*>(proj_all + z_base + d_off));
        float4 nw = float4(*reinterpret_cast<const device bfloat4*>(norm_w + d_off));
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 act = (p.use_sigmoid != 0) ? sig : (gv * sig);
        float4 res = (xv * inv_rms * nw) * act;
        *reinterpret_cast<device bfloat4*>(out + y_base + d_off) =
            bfloat4(bfloat(res.x), bfloat(res.y), bfloat(res.z), bfloat(res.w));
        return;
    }

    float xv[8];
    float sq = 0.0f;
    for (uint i = 0; i < elems; ++i) {
        uint d = lane + i * 32;
        float v = float(y_in[y_base + d]);
        xv[i] = v;
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < elems; ++i) {
        uint d = lane + i * 32;
        float gv = float(proj_all[z_base + d]);
        float sig = 1.0f / (1.0f + exp(-gv));
        float act = (p.use_sigmoid != 0) ? sig : (gv * sig);
        float normed = xv[i] * inv_rms * float(norm_w[d]);
        out[y_base + d] = bfloat(normed * act);
    }
}

// ---------------------------------------------------------------------------
// 4–7. Batched Pointer-Table GDN Kernels (Metal 3/4 `MTLBuffer.gpuAddress`)
//      Matches Rust `#[repr(C)] GdnSlotDesc` (24B) & `GdnVerify2SlotDesc` (16B).
// ---------------------------------------------------------------------------

struct GdnSlotDesc {
    const device bfloat* prev_conv;
    device bfloat* new_conv;
    device float* rec_state;
};

struct GdnVerify2SlotDesc {
    device float* rec_state;
    device float* spec_state;
};

// 4. Batched Stage 1: Conv1d(K=4) + SiLU + Q/K L2-norm + conv_state + (g, beta) across B slots.
//    Grid: (32, ceil((2*HK + HV + 1) / 4) * 4, B), Threadgroup: (32, 4, 1).
kernel void gdn_pre_gbeta_batched_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device GdnSlotDesc* slots [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]],
    const device float* a_log [[buffer(3)]],
    const device bfloat* dt_bias [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],
    device bfloat* v_out [[buffer(7)]],
    device float* g_out [[buffer(8)]],
    device float* beta_out [[buffer(9)]],
    constant GdnParams& p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head = gid.y;
    uint b = gid.z;
    uint total_heads = 2 * p.HK + p.HV;
    if (head > total_heads || b >= p.S) {
        return;
    }

    const device bfloat* proj_b = proj_all + size_t(b) * size_t(p.in_stride);
    if (head == total_heads) {
        if (lane < p.HV) {
            size_t out_idx = size_t(b) * size_t(p.HV) + lane;
            float av = float(proj_b[p.a_off + lane]) + float(dt_bias[lane]);
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            float a_exp = exp(float(a_log[lane]));
            g_out[out_idx] = exp(-a_exp * sp);
            float bv = float(proj_b[p.b_off + lane]);
            beta_out[out_idx] = 1.0f / (1.0f + exp(-bv));
        }
        return;
    }

    GdnSlotDesc desc = slots[b];
    const device bfloat* prev_conv_state = desc.prev_conv;
    device bfloat* new_conv_state = desc.new_conv;
    uint conv_dim = total_heads * p.D;
    uint keep = p.conv_k - 1u;
    uint elems = p.D >> 5;
    uint d_base = lane * elems;

    float vals[8];
    float sum_sq = 0.0f;
    if (elems == 4u && p.conv_k == 4u) {
        uint ch0 = head * p.D + d_base;
        float4 w0 = float4(*reinterpret_cast<const device bfloat4*>(conv_w + size_t(ch0 + 0u) * 4u));
        float4 w1 = float4(*reinterpret_cast<const device bfloat4*>(conv_w + size_t(ch0 + 1u) * 4u));
        float4 w2 = float4(*reinterpret_cast<const device bfloat4*>(conv_w + size_t(ch0 + 2u) * 4u));
        float4 w3 = float4(*reinterpret_cast<const device bfloat4*>(conv_w + size_t(ch0 + 3u) * 4u));
        float4 cw0 = float4(w0.x, w1.x, w2.x, w3.x);
        float4 cw1 = float4(w0.y, w1.y, w2.y, w3.y);
        float4 cw2 = float4(w0.z, w1.z, w2.z, w3.z);
        float4 cw3 = float4(w0.w, w1.w, w2.w, w3.w);

        bfloat4 t0 = *reinterpret_cast<const device bfloat4*>(prev_conv_state + ch0);
        bfloat4 t1 = *reinterpret_cast<const device bfloat4*>(prev_conv_state + size_t(conv_dim) + ch0);
        bfloat4 t2 = *reinterpret_cast<const device bfloat4*>(prev_conv_state + size_t(2u * conv_dim) + ch0);
        bfloat4 t3 = *reinterpret_cast<const device bfloat4*>(proj_b + ch0);

        float4 acc = fma(float4(t0), cw0, fma(float4(t1), cw1, fma(float4(t2), cw2, float4(t3) * cw3)));
        *reinterpret_cast<device bfloat4*>(new_conv_state + ch0) = t1;
        *reinterpret_cast<device bfloat4*>(new_conv_state + size_t(conv_dim) + ch0) = t2;
        *reinterpret_cast<device bfloat4*>(new_conv_state + size_t(2u * conv_dim) + ch0) = t3;

        float4 silu_v = acc / (1.0f + exp(-acc));
        vals[0] = silu_v.x; vals[1] = silu_v.y; vals[2] = silu_v.z; vals[3] = silu_v.w;
        if (head < 2u * p.HK) {
            sum_sq = fma(vals[0], vals[0], fma(vals[1], vals[1], fma(vals[2], vals[2], vals[3] * vals[3])));
        }
    } else {
        for (uint i = 0u; i < elems; ++i) {
            uint ch = head * p.D + d_base + i;
            const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);
            float acc = 0.0f;
            for (uint k = 0u; k < p.conv_k; ++k) {
                float tap = (k < keep)
                    ? float(prev_conv_state[size_t(k) * size_t(conv_dim) + ch])
                    : float(proj_b[ch]);
                acc = fma(tap, float(cw[k]), acc);
            }
            for (uint k = 0u; k < keep; ++k) {
                new_conv_state[size_t(k) * size_t(conv_dim) + ch] = (k + 1u < keep)
                    ? prev_conv_state[size_t(k + 1u) * size_t(conv_dim) + ch]
                    : proj_b[ch];
            }
            float silu_v = acc / (1.0f + exp(-acc));
            vals[i] = silu_v;
            if (head < 2u * p.HK) {
                sum_sq = fma(silu_v, silu_v, sum_sq);
            }
        }
    }

    device bfloat* dst;
    float scale = 1.0f;
    if (head < p.HK) {
        scale = rsqrt(simd_sum(sum_sq) + 1e-6f) * rsqrt(float(p.D));
        dst = q_out + (size_t(b) * size_t(p.HK) + size_t(head)) * size_t(p.D) + d_base;
    } else if (head < 2u * p.HK) {
        scale = rsqrt(simd_sum(sum_sq) + 1e-6f);
        dst = k_out + (size_t(b) * size_t(p.HK) + size_t(head - p.HK)) * size_t(p.D) + d_base;
    } else {
        dst = v_out + (size_t(b) * size_t(p.HV) + size_t(head - 2u * p.HK)) * size_t(p.D) + d_base;
    }
    bool is_v = head >= 2u * p.HK;
    if (elems == 4u) {
        *reinterpret_cast<device bfloat4*>(dst) = bfloat4(
            bfloat(is_v ? vals[0] : vals[0] * scale),
            bfloat(is_v ? vals[1] : vals[1] * scale),
            bfloat(is_v ? vals[2] : vals[2] * scale),
            bfloat(is_v ? vals[3] : vals[3] * scale)
        );
    } else {
        for (uint i = 0u; i < elems; ++i) {
            dst[i] = bfloat(is_v ? vals[i] : vals[i] * scale);
        }
    }
}

// 5. Batched Stage 2 (general D fallback): in-place DeltaNet step across B slots.
//    Grid: (32, ceil(D / 4), B * HV), Threadgroup: (32, 4, 1).
kernel void gdn_step_batched_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device GdnSlotDesc* slots [[buffer(5)]],
    device bfloat* y_out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4u;
    uint dv0 = gid.y * NR;
    uint z = gid.z;
    if (dv0 >= p.D || z >= p.S * p.HV) {
        return;
    }
    uint b = z / p.HV;
    uint hv = z - b * p.HV;
    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D;
    device float* state = slots[b].rec_state;
    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);

    float4 st[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        st[r] = *reinterpret_cast<const device float4*>(state + row_off);
    }
    float gt = g[size_t(b) * size_t(p.HV) + hv];
    float bt = beta[size_t(b) * size_t(p.HV) + hv];
    size_t qk_off = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    float4 qv = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off));
    float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));
    size_t v_base = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk) + dv0;

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        st[r] *= gt;
        float kv_part = fma(st[r].x, kv.x, fma(st[r].y, kv.y, fma(st[r].z, kv.z, st[r].w * kv.w)));
        float delta = (float(v[v_base + r]) - simd_sum(kv_part)) * bt;
        st[r] = fma(kv, float4(delta), st[r]);
        float y_part = fma(st[r].x, qv.x, fma(st[r].y, qv.y, fma(st[r].z, qv.z, st[r].w * qv.w)));
        float y_val = simd_sum(y_part);
        if (lane == 0u) {
            y_out[v_base + r] = bfloat(y_val);
        }
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        *reinterpret_cast<device float4*>(state + row_off) = st[r];
    }
}

// 6. Fused Batched DeltaNet Step + Gated RMSNorm (`D == 128`) in ONE dispatch!
//    Eliminates 30 dispatches, 30 barriers, and `gdn_y` DRAM round-trips per step.
//    Grid (threadgroups): (1, HV, B), Threadgroup: (32, 8, 1).
kernel void gdn_step_norm_gated_batched_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device GdnSlotDesc* slots [[buffer(5)]],
    const device bfloat* proj_all [[buffer(6)]],
    const device bfloat* norm_w [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant GdnParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_y[128u];
    uint hv = tgid.y;
    uint b = tgid.z;
    if (hv >= p.HV || b >= p.S) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D; // 128
    device float* state = slots[b].rec_state;
    float gt = g[size_t(b) * size_t(p.HV) + hv];
    float bt = beta[size_t(b) * size_t(p.HV) + hv];
    size_t qk_off = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    float4 qv = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off));
    float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));

    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    size_t v_head_base = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    uint dv_warp_base = warp * 16u;

    for (uint ch = 0u; ch < 4u; ++ch) {
        uint dv0 = dv_warp_base + ch * 4u;
        float4 st[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            st[r] = *reinterpret_cast<const device float4*>(state + row_off);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            st[r] *= gt;
            float kv_part = fma(st[r].x, kv.x, fma(st[r].y, kv.y, fma(st[r].z, kv.z, st[r].w * kv.w)));
            float delta = (float(v[v_head_base + dv0 + r]) - simd_sum(kv_part)) * bt;
            st[r] = fma(kv, float4(delta), st[r]);
            float y_part = fma(st[r].x, qv.x, fma(st[r].y, qv.y, fma(st[r].z, qv.z, st[r].w * qv.w)));
            float y_val = simd_sum(y_part);
            if (lane == 0u) {
                s_y[dv0 + r] = float(bfloat(y_val));
            }
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            *reinterpret_cast<device float4*>(state + row_off) = st[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        uint d_off = lane * 4u;
        float4 xv = float4(s_y[d_off + 0u], s_y[d_off + 1u], s_y[d_off + 2u], s_y[d_off + 3u]);
        float sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
        float inv_rms = rsqrt(simd_sum(sq) / float(dk) + p.eps);

        size_t z_base = size_t(b) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        float4 gv = float4(*reinterpret_cast<const device bfloat4*>(proj_all + z_base + d_off));
        float4 nw = float4(*reinterpret_cast<const device bfloat4*>(norm_w + d_off));
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 act = (p.use_sigmoid != 0u) ? sig : (gv * sig);
        float4 res = (xv * inv_rms * nw) * act;
        *reinterpret_cast<device bfloat4*>(out + v_head_base + d_off) =
            bfloat4(bfloat(res.x), bfloat(res.y), bfloat(res.z), bfloat(res.w));
    }
}

// 7. Fused Batched K=1 MTP Verify DeltaNet Step + Gated RMSNorm (`D == 128`):
//    Reads `rec_state` ONCE, writes accepted state in-place to `rec_state` and speculative state
//    to `spec_state` for zero-copy O(1) pointer swap on accept / zero-cost no-op on reject!
//    Grid (threadgroups): (1, HV, B), Threadgroup: (32, 8, 1), `p.S = B`.
kernel void gdn_step_norm_gated_verify2_batched_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device GdnVerify2SlotDesc* slots [[buffer(5)]],
    const device bfloat* proj_all [[buffer(6)]],
    const device bfloat* norm_w [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant GdnParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_y0[128u];
    threadgroup float s_y1[128u];

    uint hv = tgid.y;
    uint b = tgid.z;
    uint B = p.S;
    if (hv >= p.HV || b >= B) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D; // 128
    GdnVerify2SlotDesc desc = slots[b];
    device float* state = desc.rec_state;
    device float* spec_state = desc.spec_state;

    uint b1 = B + b;
    float gt0 = g[size_t(b) * size_t(p.HV) + hv];
    float bt0 = beta[size_t(b) * size_t(p.HV) + hv];
    float gt1 = g[size_t(b1) * size_t(p.HV) + hv];
    float bt1 = beta[size_t(b1) * size_t(p.HV) + hv];

    size_t qk_off0 = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    size_t qk_off1 = (size_t(b1) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    float4 qv0 = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off0));
    float4 kv0 = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off0));
    float4 qv1 = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off1));
    float4 kv1 = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off1));

    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    size_t v_head_base0 = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    size_t v_head_base1 = (size_t(b1) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    uint dv_warp_base = warp * 16u;

    for (uint ch = 0u; ch < 4u; ++ch) {
        uint dv0 = dv_warp_base + ch * 4u;
        float4 st[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            st[r] = *reinterpret_cast<const device float4*>(state + row_off);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            // Token 0 (accepted)
            st[r] *= gt0;
            float kv0_part = fma(st[r].x, kv0.x, fma(st[r].y, kv0.y, fma(st[r].z, kv0.z, st[r].w * kv0.w)));
            float delta0 = (float(v[v_head_base0 + dv0 + r]) - simd_sum(kv0_part)) * bt0;
            st[r] = fma(kv0, float4(delta0), st[r]);
            float y0_part = fma(st[r].x, qv0.x, fma(st[r].y, qv0.y, fma(st[r].z, qv0.z, st[r].w * qv0.w)));
            float y0_val = simd_sum(y0_part);
            if (lane == 0u) {
                s_y0[dv0 + r] = float(bfloat(y0_val));
            }
            *reinterpret_cast<device float4*>(state + row_off) = st[r];

            // Token 1 (speculative draft — directly from registers, zero extra read!)
            st[r] *= gt1;
            float kv1_part = fma(st[r].x, kv1.x, fma(st[r].y, kv1.y, fma(st[r].z, kv1.z, st[r].w * kv1.w)));
            float delta1 = (float(v[v_head_base1 + dv0 + r]) - simd_sum(kv1_part)) * bt1;
            st[r] = fma(kv1, float4(delta1), st[r]);
            float y1_part = fma(st[r].x, qv1.x, fma(st[r].y, qv1.y, fma(st[r].z, qv1.z, st[r].w * qv1.w)));
            float y1_val = simd_sum(y1_part);
            if (lane == 0u) {
                s_y1[dv0 + r] = float(bfloat(y1_val));
            }
            *reinterpret_cast<device float4*>(spec_state + row_off) = st[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp < 2u) {
        uint tok_idx = (warp == 0u) ? b : b1;
        threadgroup float* sy = (warp == 0u) ? s_y0 : s_y1;
        size_t v_base = (warp == 0u) ? v_head_base0 : v_head_base1;
        uint d_off = lane * 4u;
        float4 xv = float4(sy[d_off + 0u], sy[d_off + 1u], sy[d_off + 2u], sy[d_off + 3u]);
        float sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
        float inv_rms = rsqrt(simd_sum(sq) / float(dk) + p.eps);

        size_t z_base = size_t(tok_idx) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        float4 gv = float4(*reinterpret_cast<const device bfloat4*>(proj_all + z_base + d_off));
        float4 nw = float4(*reinterpret_cast<const device bfloat4*>(norm_w + d_off));
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 act = (p.use_sigmoid != 0u) ? sig : (gv * sig);
        float4 res = (xv * inv_rms * nw) * act;
        *reinterpret_cast<device bfloat4*>(out + v_base + d_off) =
            bfloat4(bfloat(res.x), bfloat(res.y), bfloat(res.z), bfloat(res.w));
    }
}

// ===========================================================================
// 8. Per-Row INT8 GDN Recurrent State Storage (clade:RFC-129 M0)
//    Single contiguous buffer: `[Hv * Dv * Dk]` int8 followed inline by
//    `[Hv * Dv]` FP16 row scales (`15.23 MiB` vs `60 MiB` FP32 per session).
// ===========================================================================

inline float4 gdn_load_state4_int8(
    const device uchar* base,
    size_t row_off,
    uint hv,
    uint dv,
    uint hv_total,
    uint dk
) {
    size_t scale_byte_off = size_t(hv_total) * size_t(dk) * size_t(dk);
    float sc = float(reinterpret_cast<const device half*>(base + scale_byte_off)[size_t(hv) * size_t(dk) + dv]);
    char4 q4 = *reinterpret_cast<const device char4*>(reinterpret_cast<const device char*>(base) + row_off);
    return float4(float(q4.x) * sc, float(q4.y) * sc, float(q4.z) * sc, float(q4.w) * sc);
}

inline void gdn_store_state4_int8(
    device uchar* base,
    size_t row_off,
    uint hv,
    uint dv,
    uint hv_total,
    uint dk,
    uint lane,
    float4 v
) {
    float local_max = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    float amax = simd_max(local_max);
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float4 scaled = clamp(rint(v * inv_sc), float4(-127.0f), float4(127.0f));
    *reinterpret_cast<device char4*>(reinterpret_cast<device char*>(base) + row_off) =
        char4(char(int(scaled.x)), char(int(scaled.y)), char(int(scaled.z)), char(int(scaled.w)));
    if (lane == 0u) {
        size_t scale_byte_off = size_t(hv_total) * size_t(dk) * size_t(dk);
        reinterpret_cast<device half*>(base + scale_byte_off)[size_t(hv) * size_t(dk) + dv] = half(sc);
    }
}

kernel void gdn_gated_delta_step_int8_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device uchar* state_in [[buffer(5)]],
    device bfloat* y_out [[buffer(6)]],
    device uchar* state_out [[buffer(7)]],
    constant GdnParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint dv0 = gid.y * NR;
    uint hv = gid.z;
    if (dv0 >= p.D || hv >= p.HV) {
        return;
    }

    uint ratio = p.HV / p.HK;
    uint hk = hv / ratio;
    uint dk = p.D;
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;
    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);

    float4 st[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        st[r] = gdn_load_state4_int8(state_in, row_off, hv, dv0 + r, p.HV, dk);
    }

    for (uint t = 0; t < p.S; ++t) {
        float gt = g[size_t(t) * size_t(p.HV) + hv];
        float bt = beta[size_t(t) * size_t(p.HV) + hv];
        size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4u;
        float4 qv = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off));
        float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));
        size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

        float kv_p[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            st[r] *= gt;
            kv_p[r] = fma(st[r].x, kv.x, fma(st[r].y, kv.y, fma(st[r].z, kv.z, st[r].w * kv.w)));
        }
        float kv_m = gdn_tree4(kv_p[0], kv_p[1], kv_p[2], kv_p[3], lane);
        float y_p[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            float kv_mem = simd_shuffle(kv_m, GDN_TREE_LANE(r));
            float delta = (float(v[v_base + r]) - kv_mem) * bt;
            st[r] = fma(kv, float4(delta), st[r]);
            y_p[r] = fma(st[r].x, qv.x, fma(st[r].y, qv.y, fma(st[r].z, qv.z, st[r].w * qv.w)));
        }
        float y_m = gdn_tree4(y_p[0], y_p[1], y_p[2], y_p[3], lane);
        if (lane < 4u) {
            uint r_out = ((lane & 1u) << 1u) | ((lane >> 1u) & 1u);
            y_out[v_base + r_out] = bfloat(y_m);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        gdn_store_state4_int8(state_out, row_off, hv, dv0 + r, p.HV, dk, lane, st[r]);
    }
}

// 8b. Fused Solo / MTP (`S = 1..=4`, `D == 128`) DeltaNet Recurrence + Gated RMSNorm in ONE
//     dispatch! Eliminates 30 full-chip Metal barriers, 30 dispatches, and 30 `gdn_y` DRAM
//     write+read round-trips per decode / verify cycle while staying bit-identical to
//     `gdn_gated_delta_step[_int8]_native` + `gdn_rms_norm_gated_native`.
//     Supports both in-place (`state_in == state_out`) and out-of-place (`state_in != state_out`,
//     MTP speculative verify) cleanly because each warp owns disjoint Dv rows (`warp * 8 + 0..7`).
//     Grid (threadgroups): (1, HV, 1), Threadgroup: (32, 16, 1) (512 threads = 16 warps/head).
template <bool IS_INT8>
inline void gdn_step_norm_gated_solo_impl(
    const device bfloat* q,
    const device bfloat* k,
    const device bfloat* v,
    const device float* g,
    const device float* beta,
    const device uchar* state_in,
    device uchar* state_out,
    const device bfloat* proj_all,
    const device bfloat* norm_w,
    device bfloat* out,
    constant GdnParams& p,
    uint lane,
    uint warp,
    uint3 tgid,
    threadgroup float* s_y
) {
    uint hv = tgid.y;
    if (hv >= p.HV || p.S == 0u || p.S > 4u || p.D != 128u) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    constexpr uint dk = 128u;
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;
    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);

    uint dv_warp_base = warp * 8u;
    for (uint ch = 0u; ch < 2u; ++ch) {
        uint dv0 = dv_warp_base + ch * 4u;
        float4 st[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            if (IS_INT8) {
                st[r] = gdn_load_state4_int8(state_in, row_off, hv, dv0 + r, p.HV, dk);
            } else {
                st[r] = *reinterpret_cast<const device float4*>(
                    reinterpret_cast<const device float*>(state_in) + row_off
                );
            }
        }

        for (uint t = 0u; t < p.S; ++t) {
            float gt = g[size_t(t) * size_t(p.HV) + hv];
            float bt = beta[size_t(t) * size_t(p.HV) + hv];
            size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4u;
            float4 qv = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off));
            float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));
            size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

            float kv_p[4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                st[r] *= gt;
                kv_p[r] = fma(st[r].x, kv.x, fma(st[r].y, kv.y, fma(st[r].z, kv.z, st[r].w * kv.w)));
            }
            float kv_m = gdn_tree4(kv_p[0], kv_p[1], kv_p[2], kv_p[3], lane);
            float y_p[4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                float kv_mem = simd_shuffle(kv_m, GDN_TREE_LANE(r));
                float delta = (float(v[v_base + r]) - kv_mem) * bt;
                st[r] = fma(kv, float4(delta), st[r]);
                y_p[r] = fma(st[r].x, qv.x, fma(st[r].y, qv.y, fma(st[r].z, qv.z, st[r].w * qv.w)));
            }
            float y_m = gdn_tree4(y_p[0], y_p[1], y_p[2], y_p[3], lane);
            if (lane < 4u) {
                uint r_out = ((lane & 1u) << 1u) | ((lane >> 1u) & 1u);
                s_y[t * 128u + dv0 + r_out] = float(bfloat(y_m));
            }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            if (IS_INT8) {
                gdn_store_state4_int8(state_out, row_off, hv, dv0 + r, p.HV, dk, lane, st[r]);
            } else {
                *reinterpret_cast<device float4*>(
                    reinterpret_cast<device float*>(state_out) + row_off
                ) = st[r];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp < p.S) {
        uint t = warp;
        uint d_off = lane * 4u;
        const threadgroup float* sy = s_y + t * 128u;
        float4 xv = float4(
            sy[d_off + 0u], sy[d_off + 1u], sy[d_off + 2u], sy[d_off + 3u]
        );
        float sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
        float inv_rms = rsqrt(simd_sum(sq) / float(dk) + p.eps);

        size_t y_base = (size_t(t) * size_t(p.HV) + size_t(hv)) * size_t(dk);
        size_t z_base = size_t(t) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        float4 gv = float4(*reinterpret_cast<const device bfloat4*>(proj_all + z_base + d_off));
        float4 nw = float4(*reinterpret_cast<const device bfloat4*>(norm_w + d_off));
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 act = (p.use_sigmoid != 0u) ? sig : (gv * sig);
        float4 res = (xv * inv_rms * nw) * act;
        *reinterpret_cast<device bfloat4*>(out + y_base + d_off) =
            bfloat4(bfloat(res.x), bfloat(res.y), bfloat(res.z), bfloat(res.w));
    }
}

kernel void gdn_step_norm_gated_solo_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device uchar* state_in [[buffer(5)]],
    device uchar* state_out [[buffer(6)]],
    const device bfloat* proj_all [[buffer(7)]],
    const device bfloat* norm_w [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant GdnParams& p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_y[4u * 128u];
    gdn_step_norm_gated_solo_impl<false>(
        q, k, v, g, beta, state_in, state_out, proj_all, norm_w, out, p, lane, warp, tgid, s_y
    );
}

kernel void gdn_step_norm_gated_solo_int8_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device uchar* state_in [[buffer(5)]],
    device uchar* state_out [[buffer(6)]],
    const device bfloat* proj_all [[buffer(7)]],
    const device bfloat* norm_w [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    constant GdnParams& p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_y[4u * 128u];
    gdn_step_norm_gated_solo_impl<true>(
        q, k, v, g, beta, state_in, state_out, proj_all, norm_w, out, p, lane, warp, tgid, s_y
    );
}

kernel void gdn_step_norm_gated_batched_int8_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device GdnSlotDesc* slots [[buffer(5)]],
    const device bfloat* proj_all [[buffer(6)]],
    const device bfloat* norm_w [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant GdnParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_y[128u];
    uint hv = tgid.y;
    uint b = tgid.z;
    if (hv >= p.HV || b >= p.S) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D;
    device uchar* state = reinterpret_cast<device uchar*>(slots[b].rec_state);
    float gt = g[size_t(b) * size_t(p.HV) + hv];
    float bt = beta[size_t(b) * size_t(p.HV) + hv];
    size_t qk_off = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    float4 qv = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off));
    float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));

    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    size_t v_head_base = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    uint dv_warp_base = warp * 16u;

    for (uint ch = 0u; ch < 4u; ++ch) {
        uint dv0 = dv_warp_base + ch * 4u;
        float4 st[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            st[r] = gdn_load_state4_int8(state, row_off, hv, dv0 + r, p.HV, dk);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            st[r] *= gt;
            float kv_part = fma(st[r].x, kv.x, fma(st[r].y, kv.y, fma(st[r].z, kv.z, st[r].w * kv.w)));
            float delta = (float(v[v_head_base + dv0 + r]) - simd_sum(kv_part)) * bt;
            st[r] = fma(kv, float4(delta), st[r]);
            float y_part = fma(st[r].x, qv.x, fma(st[r].y, qv.y, fma(st[r].z, qv.z, st[r].w * qv.w)));
            float y_val = simd_sum(y_part);
            if (lane == 0u) {
                s_y[dv0 + r] = float(bfloat(y_val));
            }
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            gdn_store_state4_int8(state, row_off, hv, dv0 + r, p.HV, dk, lane, st[r]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        uint d_off = lane * 4u;
        float4 xv = float4(s_y[d_off + 0u], s_y[d_off + 1u], s_y[d_off + 2u], s_y[d_off + 3u]);
        float sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
        float inv_rms = rsqrt(simd_sum(sq) / float(dk) + p.eps);

        size_t z_base = size_t(b) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        float4 gv = float4(*reinterpret_cast<const device bfloat4*>(proj_all + z_base + d_off));
        float4 nw = float4(*reinterpret_cast<const device bfloat4*>(norm_w + d_off));
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 act = (p.use_sigmoid != 0u) ? sig : (gv * sig);
        float4 res = (xv * inv_rms * nw) * act;
        *reinterpret_cast<device bfloat4*>(out + v_head_base + d_off) =
            bfloat4(bfloat(res.x), bfloat(res.y), bfloat(res.z), bfloat(res.w));
    }
}

kernel void gdn_step_norm_gated_verify2_batched_int8_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device GdnVerify2SlotDesc* slots [[buffer(5)]],
    const device bfloat* proj_all [[buffer(6)]],
    const device bfloat* norm_w [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant GdnParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_y0[128u];
    threadgroup float s_y1[128u];

    uint hv = tgid.y;
    uint b = tgid.z;
    uint B = p.S;
    if (hv >= p.HV || b >= B) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D;
    GdnVerify2SlotDesc desc = slots[b];
    device uchar* state = reinterpret_cast<device uchar*>(desc.rec_state);
    device uchar* spec_state = reinterpret_cast<device uchar*>(desc.spec_state);

    uint b1 = B + b;
    float gt0 = g[size_t(b) * size_t(p.HV) + hv];
    float bt0 = beta[size_t(b) * size_t(p.HV) + hv];
    float gt1 = g[size_t(b1) * size_t(p.HV) + hv];
    float bt1 = beta[size_t(b1) * size_t(p.HV) + hv];

    size_t qk_off0 = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    size_t qk_off1 = (size_t(b1) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    float4 qv0 = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off0));
    float4 kv0 = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off0));
    float4 qv1 = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off1));
    float4 kv1 = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off1));

    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    size_t v_head_base0 = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    size_t v_head_base1 = (size_t(b1) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    uint dv_warp_base = warp * 16u;

    for (uint ch = 0u; ch < 4u; ++ch) {
        uint dv0 = dv_warp_base + ch * 4u;
        float4 st[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            st[r] = gdn_load_state4_int8(state, row_off, hv, dv0 + r, p.HV, dk);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            st[r] *= gt0;
            float kv0_part = fma(st[r].x, kv0.x, fma(st[r].y, kv0.y, fma(st[r].z, kv0.z, st[r].w * kv0.w)));
            float delta0 = (float(v[v_head_base0 + dv0 + r]) - simd_sum(kv0_part)) * bt0;
            st[r] = fma(kv0, float4(delta0), st[r]);
            float y0_part = fma(st[r].x, qv0.x, fma(st[r].y, qv0.y, fma(st[r].z, qv0.z, st[r].w * qv0.w)));
            float y0_val = simd_sum(y0_part);
            if (lane == 0u) {
                s_y0[dv0 + r] = float(bfloat(y0_val));
            }
            gdn_store_state4_int8(state, row_off, hv, dv0 + r, p.HV, dk, lane, st[r]);

            st[r] *= gt1;
            float kv1_part = fma(st[r].x, kv1.x, fma(st[r].y, kv1.y, fma(st[r].z, kv1.z, st[r].w * kv1.w)));
            float delta1 = (float(v[v_head_base1 + dv0 + r]) - simd_sum(kv1_part)) * bt1;
            st[r] = fma(kv1, float4(delta1), st[r]);
            float y1_part = fma(st[r].x, qv1.x, fma(st[r].y, qv1.y, fma(st[r].z, qv1.z, st[r].w * qv1.w)));
            float y1_val = simd_sum(y1_part);
            if (lane == 0u) {
                s_y1[dv0 + r] = float(bfloat(y1_val));
            }
            gdn_store_state4_int8(spec_state, row_off, hv, dv0 + r, p.HV, dk, lane, st[r]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp < 2u) {
        uint tok_idx = (warp == 0u) ? b : b1;
        threadgroup float* sy = (warp == 0u) ? s_y0 : s_y1;
        size_t v_base = (warp == 0u) ? v_head_base0 : v_head_base1;
        uint d_off = lane * 4u;
        float4 xv = float4(sy[d_off + 0u], sy[d_off + 1u], sy[d_off + 2u], sy[d_off + 3u]);
        float sq = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, xv.w * xv.w)));
        float inv_rms = rsqrt(simd_sum(sq) / float(dk) + p.eps);

        size_t z_base = size_t(tok_idx) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        float4 gv = float4(*reinterpret_cast<const device bfloat4*>(proj_all + z_base + d_off));
        float4 nw = float4(*reinterpret_cast<const device bfloat4*>(norm_w + d_off));
        float4 sig = 1.0f / (1.0f + exp(-gv));
        float4 act = (p.use_sigmoid != 0u) ? sig : (gv * sig);
        float4 res = (xv * inv_rms * nw) * act;
        *reinterpret_cast<device bfloat4*>(out + v_base + d_off) =
            bfloat4(bfloat(res.x), bfloat(res.y), bfloat(res.z), bfloat(res.w));
    }
}

// ---------------------------------------------------------------------------
// 9. Equal-Width `W <= 8` Speculative Tree-Verify & Indexed-Row Replay GDN Kernels
//    (`clade:DES-476` P3, inspired by `mlx-dspark/tree_gdn.py`).
//    - Zero state write during tree verify (60 MB/round saved!) — `state_in` & `prev_conv_state`
//      stay untouched until the accepted root-to-node path is replayed concurrently with the next
//      DFlash2 draft pass!
//    - Zero threadgroup barriers in `gdn_gated_delta_step_tree_w8_native` (each lane owns its own
//      4 columns `lane * 4..+4` in `threadgroup float st[4 * 8 * 128]` = 16 KiB).
// ---------------------------------------------------------------------------

struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};

// 9a. Tree-aware Conv1d(K=4) + SiLU + Q/K L2-norm + (g, beta) along each node's ancestor path.
//     Does NOT write `new_conv_state` (deferred to `gdn_conv_state_rollback_rows_native`).
//     Grid: (32, ceil((2*HK + HV + 1) / 4) * 4, W), Threadgroup: (32, 4, 1).
kernel void gdn_conv_silu_qknorm_gbeta_tree_w8_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* prev_conv_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]],
    const device float* a_log [[buffer(3)]],
    const device bfloat* dt_bias [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],
    device bfloat* v_out [[buffer(7)]],
    device float* g_out [[buffer(8)]],
    device float* beta_out [[buffer(9)]],
    constant GdnParams& p [[buffer(10)]],
    constant SpecTreeMetaW8& tree [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head = gid.y;
    uint s = gid.z;
    uint total_heads = 2u * p.HK + p.HV;
    if (head > total_heads || s >= tree.width || s >= p.S) {
        return;
    }

    if (head == total_heads) {
        if (lane < p.HV) {
            size_t row = size_t(s) * size_t(p.in_stride);
            size_t out_idx = size_t(s) * size_t(p.HV) + lane;
            float av = float(proj_all[row + p.a_off + lane]) + float(dt_bias[lane]);
            float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
            float a_exp = exp(float(a_log[lane]));
            g_out[out_idx] = exp(-a_exp * sp);
            float bv = float(proj_all[row + p.b_off + lane]);
            beta_out[out_idx] = 1.0f / (1.0f + exp(-bv));
        }
        return;
    }

    uint conv_dim = total_heads * p.D;
    uint keep = p.conv_k - 1u;
    uint elems = p.D >> 5;
    uint d_base = lane * elems;

    // Precompute the `conv_k` ancestor tap sources for node `s` once (<= 4 taps).
    int tap_node[8];
    uint tap_hist[8];
    for (uint k = 0u; k < p.conv_k; ++k) {
        int cur = int(s);
        uint steps = keep - k;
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
        tap_node[k] = cur;
        tap_hist[k] = keep - underflow;
    }

    float vals[8];
    float sum_sq = 0.0f;
    for (uint i = 0u; i < elems; ++i) {
        uint ch = head * p.D + d_base + i;
        const device bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);
        float acc = 0.0f;
        for (uint k = 0u; k < p.conv_k; ++k) {
            float x_tap = (tap_node[k] >= 0)
                ? float(proj_all[size_t(tap_node[k]) * size_t(p.in_stride) + ch])
                : float(prev_conv_state[size_t(tap_hist[k]) * size_t(conv_dim) + ch]);
            acc = fma(x_tap, float(cw[k]), acc);
        }
        float silu_v = acc / (1.0f + exp(-acc));
        vals[i] = silu_v;
        if (head < 2u * p.HK) {
            sum_sq = fma(silu_v, silu_v, sum_sq);
        }
    }

    if (head < p.HK) {
        float scale = rsqrt(simd_sum(sum_sq) + 1e-6f) * rsqrt(float(p.D));
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(head)) * size_t(p.D);
        if (elems == 4u) {
            *reinterpret_cast<device bfloat4*>(q_out + out_base + d_base) = bfloat4(
                bfloat(vals[0] * scale), bfloat(vals[1] * scale),
                bfloat(vals[2] * scale), bfloat(vals[3] * scale)
            );
        } else {
            for (uint i = 0u; i < elems; ++i) {
                q_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else if (head < 2u * p.HK) {
        uint kh = head - p.HK;
        float scale = rsqrt(simd_sum(sum_sq) + 1e-6f);
        size_t out_base = (size_t(s) * size_t(p.HK) + size_t(kh)) * size_t(p.D);
        if (elems == 4u) {
            *reinterpret_cast<device bfloat4*>(k_out + out_base + d_base) = bfloat4(
                bfloat(vals[0] * scale), bfloat(vals[1] * scale),
                bfloat(vals[2] * scale), bfloat(vals[3] * scale)
            );
        } else {
            for (uint i = 0u; i < elems; ++i) {
                k_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else {
        uint vh = head - 2u * p.HK;
        size_t out_base = (size_t(s) * size_t(p.HV) + size_t(vh)) * size_t(p.D);
        if (elems == 4u) {
            *reinterpret_cast<device bfloat4*>(v_out + out_base + d_base) = bfloat4(
                bfloat(vals[0]), bfloat(vals[1]), bfloat(vals[2]), bfloat(vals[3])
            );
        } else {
            for (uint i = 0u; i < elems; ++i) {
                v_out[out_base + d_base + i] = bfloat(vals[i]);
            }
        }
    }
}

// 9b. FP32 Topological Tree Gated-Delta Recurrence (`W <= 8`, `D = 128`, read-only state!).
//     Grid: (32, D, HV), Threadgroup: (32, 4, 1) -> 4 value rows/TG, 16 KiB SRAM, 0 barriers!
kernel void gdn_gated_delta_step_tree_w8_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* y_out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    constant SpecTreeMetaW8& tree [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    threadgroup float st_tg[4u * 8u * 128u]; // 16 KiB
    uint dv = gid.y;
    uint hv = gid.z;
    if (dv >= p.D || hv >= p.HV) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D; // 128
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;
    uint w_lim = min(tree.width, 8u);

    threadgroup float* my = st_tg + (size_t(tid.y) * 8u * 128u) + size_t(lane) * 4u;
    size_t row_off = (size_t(hv) * size_t(dk) + size_t(dv)) * size_t(dk) + size_t(lane) * 4u;
    float4 base = *reinterpret_cast<const device float4*>(state_in + row_off);

    for (uint t = 0u; t < w_lim; ++t) {
        int par = tree.parent[t];
        float4 state;
        if (par < 0) {
            state = base;
        } else {
            size_t po = size_t(par) * 128u;
            state = float4(my[po + 0u], my[po + 1u], my[po + 2u], my[po + 3u]);
        }

        float gt = g[size_t(t) * size_t(p.HV) + hv];
        float bt = beta[size_t(t) * size_t(p.HV) + hv];
        size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + size_t(lane) * 4u;
        float4 qv = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off));
        float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));

        state *= gt;
        float kv_part = fma(state.x, kv.x, fma(state.y, kv.y, fma(state.z, kv.z, state.w * kv.w)));
        float kv_mem = simd_sum(kv_part);
        size_t v_idx = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv;
        float delta = (float(v[v_idx]) - kv_mem) * bt;
        state = fma(kv, float4(delta), state);
        float y_part = fma(state.x, qv.x, fma(state.y, qv.y, fma(state.z, qv.z, state.w * qv.w)));
        float y_val = simd_sum(y_part);
        if (lane == 0u) {
            y_out[v_idx] = bfloat(y_val);
        }
        size_t co = size_t(t) * 128u;
        my[co + 0u] = state.x;
        my[co + 1u] = state.y;
        my[co + 2u] = state.z;
        my[co + 3u] = state.w;
    }
}

// 9c. INT8 Topological Tree Gated-Delta Recurrence (`W <= 8`, `D = 128`, read-only state!).
kernel void gdn_gated_delta_step_int8_tree_w8_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device uchar* state_in [[buffer(5)]],
    device bfloat* y_out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    constant SpecTreeMetaW8& tree [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    threadgroup float st_tg[4u * 8u * 128u];
    uint dv = gid.y;
    uint hv = gid.z;
    if (dv >= p.D || hv >= p.HV) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D;
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;
    uint w_lim = min(tree.width, 8u);

    threadgroup float* my = st_tg + (size_t(tid.y) * 8u * 128u) + size_t(lane) * 4u;
    size_t row_off = (size_t(hv) * size_t(dk) + size_t(dv)) * size_t(dk) + size_t(lane) * 4u;
    float4 base = gdn_load_state4_int8(state_in, row_off, hv, dv, p.HV, dk);

    for (uint t = 0u; t < w_lim; ++t) {
        int par = tree.parent[t];
        float4 state;
        if (par < 0) {
            state = base;
        } else {
            size_t po = size_t(par) * 128u;
            state = float4(my[po + 0u], my[po + 1u], my[po + 2u], my[po + 3u]);
        }

        float gt = g[size_t(t) * size_t(p.HV) + hv];
        float bt = beta[size_t(t) * size_t(p.HV) + hv];
        size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + size_t(lane) * 4u;
        float4 qv = float4(*reinterpret_cast<const device bfloat4*>(q + qk_off));
        float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));

        state *= gt;
        float kv_part = fma(state.x, kv.x, fma(state.y, kv.y, fma(state.z, kv.z, state.w * kv.w)));
        float kv_mem = simd_sum(kv_part);
        size_t v_idx = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv;
        float delta = (float(v[v_idx]) - kv_mem) * bt;
        state = fma(kv, float4(delta), state);
        float y_part = fma(state.x, qv.x, fma(state.y, qv.y, fma(state.z, qv.z, state.w * qv.w)));
        float y_val = simd_sum(y_part);
        if (lane == 0u) {
            y_out[v_idx] = bfloat(y_val);
        }
        size_t co = size_t(t) * 128u;
        my[co + 0u] = state.x;
        my[co + 1u] = state.y;
        my[co + 2u] = state.z;
        my[co + 3u] = state.w;
    }
}

// 9d. Indexed-Row GDN State Replay (FP32, state-only update skipping `y_out` write!).
//     Replays `tree.accepted_rows[0..tree.accepted_len]` in-place using `gdn_tree4` butterfly.
kernel void gdn_gated_delta_replay_rows_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device float* state_inout [[buffer(5)]],
    constant GdnParams& p [[buffer(6)]],
    constant SpecTreeMetaW8& tree [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4u;
    uint dv0 = gid.y * NR;
    uint hv = gid.z;
    if (dv0 >= p.D || hv >= p.HV) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D;
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;
    uint n_acc = min(tree.accepted_len, 8u);

    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float4 st[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        st[r] = *reinterpret_cast<const device float4*>(state_inout + row_off);
    }

    for (uint step = 0u; step < n_acc; ++step) {
        uint t = tree.accepted_rows[step];
        float gt = g[size_t(t) * size_t(p.HV) + hv];
        float bt = beta[size_t(t) * size_t(p.HV) + hv];
        size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4u;
        float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));
        size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

        float kv_p[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            st[r] *= gt;
            kv_p[r] = fma(st[r].x, kv.x, fma(st[r].y, kv.y, fma(st[r].z, kv.z, st[r].w * kv.w)));
        }
        float kv_m = gdn_tree4(kv_p[0], kv_p[1], kv_p[2], kv_p[3], lane);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            float kv_mem = simd_shuffle(kv_m, GDN_TREE_LANE(r));
            float delta = (float(v[v_base + r]) - kv_mem) * bt;
            st[r] = fma(kv, float4(delta), st[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        *reinterpret_cast<device float4*>(state_inout + row_off) = st[r];
    }
}

// 9e. Indexed-Row GDN State Replay (INT8, state-only update!).
kernel void gdn_gated_delta_replay_rows_int8_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device uchar* state_inout [[buffer(5)]],
    constant GdnParams& p [[buffer(6)]],
    constant SpecTreeMetaW8& tree [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4u;
    uint dv0 = gid.y * NR;
    uint hv = gid.z;
    if (dv0 >= p.D || hv >= p.HV) {
        return;
    }

    uint hk = hv / (p.HV / p.HK);
    uint dk = p.D;
    uint k_stride = p.HK * dk;
    uint v_stride = p.HV * dk;
    uint n_acc = min(tree.accepted_len, 8u);

    size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float4 st[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        st[r] = gdn_load_state4_int8(state_inout, row_off, hv, dv0 + r, p.HV, dk);
    }

    for (uint step = 0u; step < n_acc; ++step) {
        uint t = tree.accepted_rows[step];
        float gt = g[size_t(t) * size_t(p.HV) + hv];
        float bt = beta[size_t(t) * size_t(p.HV) + hv];
        size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4u;
        float4 kv = float4(*reinterpret_cast<const device bfloat4*>(k + qk_off));
        size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

        float kv_p[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            st[r] *= gt;
            kv_p[r] = fma(st[r].x, kv.x, fma(st[r].y, kv.y, fma(st[r].z, kv.z, st[r].w * kv.w)));
        }
        float kv_m = gdn_tree4(kv_p[0], kv_p[1], kv_p[2], kv_p[3], lane);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            float kv_mem = simd_shuffle(kv_m, GDN_TREE_LANE(r));
            float delta = (float(v[v_base + r]) - kv_mem) * bt;
            st[r] = fma(kv, float4(delta), st[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        gdn_store_state4_int8(state_inout, row_off, hv, dv0 + r, p.HV, dk, lane, st[r]);
    }
}

// ---------------------------------------------------------------------------
// 10. 16-Row WY Block-Matrix GDN Prefill (`clade:DES-476` P4, adapted from
//     `oxil/crates/oxil-metal/cpp/shaders/qwen4_gdn_prefill.hpp`).
//     Replaces sequential per-token scalar FMA recurrence with hardware `simdgroup_float8x8`
//     matrix ops across all 16 tokens per block (portable M1-M5+, 12.1 KiB SRAM!):
//       Pass 1 (`gdn_wy_solve_blk16_native`): exact lower-triangular WY solver per `(hk, blk)`
//       Pass 2 (`gdn_wy_scan_blk16_native`):  register-resident `S` block scan via 8x8 MMA!
// ---------------------------------------------------------------------------

constant constexpr uint kGdnWySolFloats = 544u; // 256 (C_end) + 256 (Y) + 16 (d) + 16 (meta)

// Pass 1: Grid (HK, ceil(S / 16), 1) threadgroups, TG (128, 1, 1). Requires D == 128.
kernel void gdn_wy_solve_blk16_native(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device float* g [[buffer(2)]],
    const device float* beta [[buffer(3)]],
    device float* sol_out [[buffer(4)]],
    constant GdnParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint DK = 128u;
    uint kh = tgp.x;
    uint blk = tgp.y;
    uint t0 = blk * 16u;
    if (kh >= p.HK || t0 >= p.S) {
        return;
    }
    uint B = min(16u, p.S - t0);
    uint tid = sg * 32u + lane;
    uint n_blks = (p.S + 15u) / 16u;

    alignas(16) threadgroup bfloat4 k_s[16u * 32u];
    alignas(16) threadgroup bfloat4 q_s[16u * 32u];
    threadgroup float kk_s[16u][16u];
    threadgroup float kq_s[16u][16u];

    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint r = idx >> 5u;
        uint l = idx & 31u;
        if (r < B) {
            size_t qk_off = (size_t(t0 + r) * size_t(p.HK) + size_t(kh)) * DK + size_t(l) * 4u;
            k_s[idx] = *reinterpret_cast<const device bfloat4*>(k + qk_off);
            q_s[idx] = *reinterpret_cast<const device bfloat4*>(q + qk_off);
        } else {
            k_s[idx] = bfloat4(bfloat(0.0f));
            q_s[idx] = bfloat4(bfloat(0.0f));
        }
    }
    for (uint idx = tid; idx < 256u; idx += 128u) {
        kk_s[idx >> 4u][idx & 15u] = 0.0f;
        kq_s[idx >> 4u][idx & 15u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = sg; t < B; t += 4u) {
        float4 kt = float4(k_s[t * 32u + lane]);
        float4 qt = float4(q_s[t * 32u + lane]);
        for (uint i = 0u; i <= t; ++i) {
            float4 ki = float4(k_s[i * 32u + lane]);
            float dq = simd_sum(dot(qt, ki));
            float dk = (i < t) ? simd_sum(dot(kt, ki)) : 0.0f;
            if (lane == 0u) {
                kq_s[t][i] = dq;
                if (i < t) {
                    kk_s[t][i] = dk;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hv_per_hk = p.HV / p.HK;
    for (uint vo = sg; vo < hv_per_hk; vo += 4u) {
        uint hv = kh * hv_per_hk + vo;
        float g_lane = (lane < B) ? g[size_t(t0 + lane) * size_t(p.HV) + size_t(hv)] : 1.0f;
        float b_lane = (lane < B) ? beta[size_t(t0 + lane) * size_t(p.HV) + size_t(hv)] : 0.0f;

        float d_arr[16];
        float d_run = 1.0f;
        for (uint t = 0u; t < 16u; ++t) {
            float gt = simd_shuffle(g_lane, ushort(t));
            d_run = (t < B) ? (d_run * gt) : 0.0f;
            d_arr[t] = d_run;
        }

        float c_row[16];
        float y_row[16];
        for (uint t = 0u; t < 16u; ++t) {
            c_row[t] = 0.0f;
            y_row[t] = 0.0f;
        }

        float gam_i = 1.0f;
        for (uint t = 0u; t < B; ++t) {
            float gt = simd_shuffle(g_lane, ushort(t));
            float bt = simd_shuffle(b_lane, ushort(t));
            if (lane < t) {
                gam_i *= gt;
            }
            float a_val = (lane < t) ? (bt * gam_i * kk_s[t][lane]) : 0.0f;
            float w_val = (lane <= t) ? (gam_i * kq_s[t][lane]) : 0.0f;

            float acc_c = 0.0f;
            for (uint i = 0u; i < t; ++i) {
                float a_ti = simd_shuffle(a_val, ushort(i));
                acc_c = fma(-a_ti, c_row[i], acc_c);
            }
            c_row[t] = (lane < t) ? acc_c : ((lane == t) ? bt : 0.0f);

            float acc_y = 0.0f;
            for (uint i = 0u; i <= t; ++i) {
                float w_ti = simd_shuffle(w_val, ushort(i));
                acc_y = fma(w_ti, c_row[i], acc_y);
            }
            y_row[t] = (lane <= t) ? acc_y : 0.0f;
        }

        device float* dst = sol_out + (size_t(hv) * size_t(n_blks) + size_t(blk)) * size_t(kGdnWySolFloats);
        device float* dst_c = dst;
        device float* dst_y = dst + 256u;
        device float* dst_d = dst + 512u;
        device float* dst_meta = dst + 528u;
        for (uint i = 0u; i < 16u; ++i) {
            float e_i = (i < B) ? simd_shuffle(gam_i, ushort(i)) : 0.0f;
            if (lane < 16u) {
                dst_c[i * 16u + lane] = (i < B && lane < B) ? (e_i * c_row[i]) : 0.0f;
                dst_y[i * 16u + lane] = (i < B && lane < B) ? y_row[i] : 0.0f;
            }
        }
        if (lane < 16u) {
            dst_d[lane] = (lane < B) ? d_arr[lane] : 0.0f;
            dst_meta[lane] = (lane == 0u) ? d_arr[B - 1u] : 0.0f;
        }
    }
}

#if __METAL_VERSION__ >= 400

// Pass 2 (Metal 4.1 / Apple10+ NAX): direct-device-BF16 + FP32-register-`acc_s` hardware
// `matmul2d` (`execution_simdgroups<4>`) block scan (`Grid: (4, HV, 1)`, `TG: (128, 1, 1)`).
// Reads `Q` and `K` directly from L1-cached `device bfloat` (zero K/Q SMEM staging, zero
// bfloat->half conversion!), keeps full FP32 state `S` in `acc_s` cooperative tensor across
// all blocks, and uses only 12.0 KiB SMEM + 3 barriers per 16-token block!
kernel void gdn_wy_scan_blk16_nax(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* sol_in [[buffer(3)]],
    const device float* state_in [[buffer(4)]],
    device bfloat* y_out [[buffer(5)]],
    device float* state_out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    constexpr uint DK = 128u;
    uint tile = tgp.x;
    uint hv = tgp.y;
    if (tile >= 4u || hv >= p.HV || p.S == 0u) {
        return;
    }
    uint tid = sg * 32u + lane;
    uint dv0 = tile * 32u;
    uint kh = hv / (p.HV / p.HK);
    uint n_blks = (p.S + 15u) / 16u;
    int qk_stride = int(p.HK * DK);

    // Total TG memory = 8,192 + 1,024 + 1,024 + 2,048 = 12,288 B (12.0 KiB -> 2 TGs/core!).
    alignas(16) threadgroup bfloat s_tg[32u * 128u]; // 8,192 B
    alignas(16) threadgroup bfloat cy_s[32u * 16u];  // 1,024 B (`C_end` [0..16], `Y` [16..32])
    alignas(16) threadgroup bfloat u_s[32u * 16u];   // 1,024 B (`R` then `U_dec`)
    alignas(16) threadgroup float op_s[32u * 16u];   // 2,048 B (`d * O_prev`)

    size_t s_head = size_t(hv) * DK * DK;
    const device float* st_in = state_in + s_head + size_t(dv0) * DK;

    using DevBf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    auto ts = TgBf16(s_tg, dextents<int, 2>{128, 32}, array<int, 2>{1, 128});
    auto tu = TgBf16(u_s, dextents<int, 2>{16, 32}, array<int, 2>{1, 16});
    auto tcy = TgBf16(cy_s, dextents<int, 2>{16, 32}, array<int, 2>{1, 16});

    constexpr auto desc_sk = matmul2d_descriptor(
        32, 16, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_sk, execution_simdgroups<4>> op_sk;
    constexpr auto desc_rcy = matmul2d_descriptor(
        32, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_rcy, execution_simdgroups<4>> op_rcy;
    constexpr auto desc_uk = matmul2d_descriptor(
        32, 128, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_uk, execution_simdgroups<4>> op_uk;

    auto tk_init = DevBf16(const_cast<device bfloat*>(k), dextents<int, 2>{128, 16}, array<int, 2>{1, qk_stride});
    auto acc_s = op_uk.template get_destination_cooperative_tensor<decltype(tu), decltype(tk_init), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_s.get_capacity(); ++i) {
        if (!acc_s.is_valid_element(i)) continue;
        auto idx = acc_s.get_multidimensional_index(i);
        uint off = uint(idx[1]) * 128u + uint(idx[0]);
        float sv = st_in[off];
        acc_s[i] = sv;
        s_tg[off] = bfloat(sv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint blk = 0u; blk < n_blks; ++blk) {
        uint t0 = blk * 16u;
        uint B = min(16u, p.S - t0);
        const device float* sol = sol_in + (size_t(hv) * size_t(n_blks) + size_t(blk)) * size_t(kGdnWySolFloats);

        // Load CY directly into cy_s (no conflict with K/Q!) and d_lane / d_blk into regs.
        for (uint idx = tid; idx < 128u; idx += 128u) {
            float4 c0 = *reinterpret_cast<const device float4*>(sol + idx * 4u);
            *reinterpret_cast<threadgroup bfloat4*>(&cy_s[idx * 4u]) = bfloat4(c0);
        }
        float d_lane = (lane < 16u) ? sol[512u + lane] : 0.0f;
        float d_blk = sol[528u];

        size_t qk_base = (size_t(t0) * size_t(p.HK) + size_t(kh)) * DK;
        auto tk = DevBf16(const_cast<device bfloat*>(k + qk_base), dextents<int, 2>{128, int(B)}, array<int, 2>{1, qk_stride});
        auto tq = DevBf16(const_cast<device bfloat*>(q + qk_base), dextents<int, 2>{128, int(B)}, array<int, 2>{1, qk_stride});

        // 1. O_prev = S * Q^T and M = S * K^T directly from L1-cached device bfloat!
        auto acc_o = op_sk.template get_destination_cooperative_tensor<decltype(ts), decltype(tq), float>();
        auto acc_m = op_sk.template get_destination_cooperative_tensor<decltype(ts), decltype(tk), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
            if (acc_o.is_valid_element(i)) acc_o[i] = 0.0f;
            if (acc_m.is_valid_element(i)) acc_m[i] = 0.0f;
        }
        op_sk.run(ts, tq, acc_o);
        op_sk.run(ts, tk, acc_m);

        // 2. Scatter R = V - d * M -> u_s and d * O_prev -> op_s.
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
            if (!acc_o.is_valid_element(i)) continue;
            auto idx = acc_o.get_multidimensional_index(i);
            uint t = uint(idx[0]);
            uint r = uint(idx[1]);
            float dt = simd_shuffle(d_lane, ushort(t));
            op_s[r * 16u + t] = (t < B) ? (dt * acc_o[i]) : 0.0f;
            float r_val = 0.0f;
            if (t < B) {
                float vv = float(v[(size_t(t0 + t) * size_t(p.HV) + size_t(hv)) * DK + size_t(dv0 + r)]);
                r_val = vv - dt * acc_m[i];
            }
            u_s[r * 16u + t] = bfloat(r_val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. [U_dec | O1] = R * [C_end | Y]^T (single 32x32x16 NAX call!)
        auto acc_uo = op_rcy.template get_destination_cooperative_tensor<decltype(tu), decltype(tcy), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc_uo.get_capacity(); ++i) {
            if (acc_uo.is_valid_element(i)) acc_uo[i] = 0.0f;
        }
        op_rcy.run(tu, tcy, acc_uo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Write y_out = d * O_prev + O1 and store U_dec into u_s.
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc_uo.get_capacity(); ++i) {
            if (!acc_uo.is_valid_element(i)) continue;
            auto idx = acc_uo.get_multidimensional_index(i);
            uint col = uint(idx[0]);
            uint r = uint(idx[1]);
            if (col < 16u) {
                u_s[r * 16u + col] = bfloat(acc_uo[i]);
            } else {
                uint t = col - 16u;
                if (t < B) {
                    y_out[(size_t(t0 + t) * size_t(p.HV) + size_t(hv)) * DK + size_t(dv0 + r)] =
                        bfloat(op_s[r * 16u + t] + acc_uo[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Update FP32 `acc_s = d_blk * acc_s + U_dec * K` directly from L1-cached device K!
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc_s.get_capacity(); ++i) {
            if (acc_s.is_valid_element(i)) acc_s[i] *= d_blk;
        }
        op_uk.run(tu, tk, acc_s);
        if (blk + 1u < n_blks) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                auto idx = acc_s.get_multidimensional_index(i);
                s_tg[uint(idx[1]) * 128u + uint(idx[0])] = bfloat(acc_s[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* st_out = state_out + s_head + size_t(dv0) * DK;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_s.get_capacity(); ++i) {
        if (!acc_s.is_valid_element(i)) continue;
        auto idx = acc_s.get_multidimensional_index(i);
        st_out[uint(idx[1]) * 128u + uint(idx[0])] = acc_s[i];
    }
}

#endif // __METAL_VERSION__ >= 400
