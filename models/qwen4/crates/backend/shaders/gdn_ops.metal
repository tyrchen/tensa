// Native Metal 4 Gated DeltaNet kernels (`clade:DES-398` Phase M1).
// Complete 30-layer DeltaNet forward in 3 native dispatches (zero intermediate copies!):
//   1. `gdn_conv_silu_qknorm_gbeta_native` (conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta),
//      reading directly from fused `in_proj[S, stride]`)
//   2. `gdn_gated_delta_step_native` (in-place FP32 recurrent state update, zero 2MB/layer copy!)
//   3. `gdn_rms_norm_gated_native`   (reads gate `z` directly from fused `in_proj[S, stride]`)

#include <metal_stdlib>
#include <metal_simdgroup>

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
