#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Audio, Conv1d, Conv2d, ConvTranspose1d, BigVGAN Fused Kaiser-Snake,
// CampPlus Pooling, and BWE Spectrum Head Kernels (Native FP32)
// ============================================================================

template <typename T, bool HAS_RES>
static inline void dw_conv1d_impl(
    device const T* x, device const T* w, device const float* bias, device T* y,
    uint batch, uint t_in, uint t_out, uint channels, uint kernel_size,
    uint stride, uint dilation, int pad_left, uint has_bias_or_res, uint3 gid
) {
    uint c = gid.x, to = gid.y, b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;
    device const T* xb = x + ulong(b) * ulong(t_in) * ulong(channels);
    device const T* w_c = w + ulong(c) * ulong(kernel_size);
    float acc = (!HAS_RES && has_bias_or_res != 0u) ? bias[c] : 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = int(to * stride + k * dilation) - pad_left;
        if (ti >= 0 && uint(ti) < t_in) {
            acc = fma(float(xb[ulong(ti) * ulong(channels) + ulong(c)]), float(w_c[k]), acc);
        }
    }
    ulong idx = (ulong(b) * ulong(t_out) + ulong(to)) * ulong(channels) + ulong(c);
    if (HAS_RES && has_bias_or_res != 0u) acc += float(x[idx]);
    y[idx] = T(acc);
}

/// Depthwise 1D convolution (`groups == channels`) with inline zero-padding. Grid: `(C, T_out, B)`.
kernel void dw_conv1d_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]], constant uint& t_in [[buffer(5)]],
    constant uint& t_out [[buffer(6)]], constant uint& channels [[buffer(7)]],
    constant uint& kernel_size [[buffer(8)]], constant uint& stride [[buffer(9)]],
    constant uint& dilation [[buffer(10)]], constant int& pad_left [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]], uint3 gid [[thread_position_in_grid]]
) {
    dw_conv1d_impl<float, false>(x, w, bias, y, batch, t_in, t_out, channels, kernel_size, stride, dilation, pad_left, has_bias, gid);
}

template <typename T>
static inline void im2col_1d_impl(
    device const T* x, device T* col, uint batch, uint t_in, uint t_out, uint c_in,
    uint kernel_size, uint stride, uint dilation, int pad_left, uint3 gid
) {
    uint kc = gid.x, to = gid.y, b = gid.z, total_kc = kernel_size * c_in;
    if (kc >= total_kc || to >= t_out || b >= batch) return;
    uint k = kc / c_in, c = kc - k * c_in;
    int ti = int(to * stride + k * dilation) - pad_left;
    T val = T(0);
    if (ti >= 0 && uint(ti) < t_in) {
        val = x[(ulong(b) * ulong(t_in) + ulong(ti)) * ulong(c_in) + ulong(c)];
    }
    col[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(total_kc) + ulong(kc)] = val;
}

/// General 1D im2col `[B, T_in, C_in]` -> `[B * T_out, K * C_in]`. Grid: `(K * C_in, T_out, B)`.
kernel void im2col_1d_f32(
    device const float* x [[buffer(0)]], device float* col [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& t_in [[buffer(3)]],
    constant uint& t_out [[buffer(4)]], constant uint& c_in [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]], constant uint& stride [[buffer(7)]],
    constant uint& dilation [[buffer(8)]], constant int& pad_left [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    im2col_1d_impl(x, col, batch, t_in, t_out, c_in, kernel_size, stride, dilation, pad_left, gid);
}

static inline float dot_row_f32_warp(device const float* x_ti, device const float* w_k, uint len, uint lane) {
    float acc = 0.0f;
    if (((len & 3u) == 0u) && ((((ulong)x_ti | (ulong)w_k) & 15ul) == 0ul)) {
        uint c4 = len >> 2;
        for (uint i = lane; i < c4; i += 32u) {
            uint base = i << 2;
            acc += dot(*reinterpret_cast<device const float4*>(x_ti + base),
                       *reinterpret_cast<device const float4*>(w_k + base));
        }
    } else {
        for (uint i = lane; i < len; i += 32u) acc = fma(x_ti[i], w_k[i], acc);
    }
    return acc;
}

/// General dense or grouped 1D convolution. Grid: `(ceil(C_out / 4), T_out, B)`, TG: `(128, 1, 1)`.
kernel void conv1d_general_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]], constant uint& t_in [[buffer(5)]],
    constant uint& t_out [[buffer(6)]], constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]], constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]], constant uint& dilation [[buffer(11)]],
    constant int& pad_left [[buffer(12)]], constant uint& groups [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4u + sgitg, to = tgid.y, b = tgid.z;
    if (co >= c_out || to >= t_out || b >= batch) return;
    uint c_in_g = c_in / groups, ci_base = (co / (c_out / groups)) * c_in_g;
    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(c_in);
    device const float* w_co = w + ulong(co) * ulong(kernel_size) * ulong(c_in_g);
    float acc = 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = int(to * stride + k * dilation) - pad_left;
        if (ti < 0 || uint(ti) >= t_in) continue;
        acc += dot_row_f32_warp(xb + ulong(ti) * ulong(c_in) + ulong(ci_base), w_co + ulong(k) * ulong(c_in_g), c_in_g, lane);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(c_out) + ulong(co)] = acc;
    }
}

template <bool IS_TRANSPOSE>
static inline void conv1d_tiled_f32_impl(
    device const float* x, device const float* w, device const float* bias, device float* y,
    uint batch, uint t_in, uint t_out, uint left_skip, uint c_in, uint c_out,
    uint kernel_size, uint stride, uint dilation, int pad_left, uint has_bias,
    uint3 tgid, uint sgitg, uint lane, threadgroup float* sA, threadgroup float* sB
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, BK_PAD = 36u;
    uint co0 = tgid.x * BN;
    uint b = IS_TRANSPOSE ? (tgid.z / stride) : tgid.z;
    uint phase = IS_TRANSPOSE ? (tgid.z % stride) : 0u;
    uint t0 = IS_TRANSPOSE ? ((left_skip / stride) + tgid.y * BM) : (tgid.y * BM);
    if (b >= batch || co0 >= c_out || (!IS_TRANSPOSE && t0 >= t_out)) return;

    uint tid = sgitg * 32u + lane, sg_m = sgitg >> 1, sg_n = sgitg & 1u;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(c_in);
    bool x_vec = ((c_in & 3u) == 0u) && ((((ulong)xb) & 15ul) == 0ul);
    bool w_vec = ((c_in & 3u) == 0u) && ((((ulong)w) & 15ul) == 0ul);

    uint k_start = IS_TRANSPOSE ? phase : 0u;
    uint k_step = IS_TRANSPOSE ? stride : 1u;
    for (uint k = k_start; k < kernel_size; k += k_step) {
        int k_off = int(k * dilation) - pad_left;
        uint j = IS_TRANSPOSE ? (k / stride) : 0u;
        for (uint ci0 = 0u; ci0 < c_in; ci0 += BK) {
            bool full_ci = (ci0 + BK <= c_in);
            for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                uint r = idx / BK, c = idx % BK, co = co0 + r;
                threadgroup float* dst_a = sA + r * BK_PAD + c;
                bool valid_a = false;
                uint ti_u = 0u;
                if (IS_TRANSPOSE) {
                    uint q = t0 + r, t_raw = q * stride + phase;
                    if (t_raw >= left_skip && (t_raw - left_skip) < t_out && q >= j && (q - j) < t_in) {
                        valid_a = true;
                        ti_u = q - j;
                    }
                } else {
                    uint to = t0 + r;
                    if (to < t_out) {
                        int ti = int(to * stride) + k_off;
                        if (ti >= 0 && uint(ti) < t_in) { valid_a = true; ti_u = uint(ti); }
                    }
                }
                if (valid_a) {
                    device const float* xp = xb + ulong(ti_u) * ulong(c_in) + ulong(ci0 + c);
                    if (full_ci && x_vec) {
                        *reinterpret_cast<threadgroup float4*>(dst_a) = *reinterpret_cast<device const float4*>(xp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 4u; ++i) dst_a[i] = (ci0 + c + i < c_in) ? xp[i] : 0.0f;
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
                }

                threadgroup float* dst_b = sB + r * BK_PAD + c;
                if (co < c_out) {
                    device const float* wp = w + (ulong(co) * ulong(kernel_size) + ulong(k)) * ulong(c_in) + ulong(ci0 + c);
                    if (full_ci && w_vec) {
                        *reinterpret_cast<threadgroup float4*>(dst_b) = *reinterpret_cast<device const float4*>(wp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 4u; ++i) dst_b[i] = (ci0 + c + i < c_in) ? wp[i] : 0.0f;
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sg_m * 16u + 0u) * BK_PAD + kk, BK_PAD);
                simdgroup_load(a1, sA + (sg_m * 16u + 8u) * BK_PAD + kk, BK_PAD);
                simdgroup_load(b0, sB + (sg_n * 16u + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sg_n * 16u + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* yb = y + ulong(b) * ulong(t_out) * ulong(c_out);
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN, c = idx % BN, co = co0 + c;
        if (co >= c_out) continue;
        bool valid_o = false;
        uint out_idx = 0u;
        if (IS_TRANSPOSE) {
            uint t_raw = (t0 + r) * stride + phase;
            if (t_raw >= left_skip && (t_raw - left_skip) < t_out) { valid_o = true; out_idx = t_raw - left_skip; }
        } else {
            out_idx = t0 + r;
            valid_o = (out_idx < t_out);
        }
        if (valid_o) {
            float v = sA[idx];
            if (has_bias != 0u) v += bias[co];
            yb[ulong(out_idx) * ulong(c_out) + ulong(co)] = v;
        }
    }
}

/// Tiled FP32 Conv1d (`groups == 1`) via 32x32x32 `simdgroup_float8x8`. Grid: `(ceil(C_out/32), ceil(T_out/32), B)`, TG: `(128, 1, 1)`.
kernel void conv1d_tiled_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]], constant uint& t_in [[buffer(5)]],
    constant uint& t_out [[buffer(6)]], constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]], constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]], constant uint& dilation [[buffer(11)]],
    constant int& pad_left [[buffer(12)]], constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sA[32u * 36u], sB[32u * 36u];
    conv1d_tiled_f32_impl<false>(x, w, bias, y, batch, t_in, t_out, 0u, c_in, c_out, kernel_size, stride, dilation, pad_left, has_bias, tgid, sgitg, lane, sA, sB);
}

/// Phase-grouped tiled FP32 ConvTranspose1d via 32x32x32 `simdgroup_float8x8`. Grid: `(ceil(C_out/32), ceil(num_q/32), B*stride)`, TG: `(128, 1, 1)`.
kernel void conv_transpose1d_tiled_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]], constant uint& t_in [[buffer(5)]],
    constant uint& t_out_len [[buffer(6)]], constant uint& left_skip [[buffer(7)]],
    constant uint& c_in [[buffer(8)]], constant uint& c_out [[buffer(9)]],
    constant uint& kernel_size [[buffer(10)]], constant uint& stride [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sA[32u * 36u], sB[32u * 36u];
    conv1d_tiled_f32_impl<true>(x, w, bias, y, batch, t_in, t_out_len, left_skip, c_in, c_out, kernel_size, stride, 1u, 0, has_bias, tgid, sgitg, lane, sA, sB);
}

/// 1D transposed convolution with integrated `[left_skip .. left_skip + t_out_len)` slicing.
kernel void conv_transpose1d_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]], constant uint& t_in [[buffer(5)]],
    constant uint& t_out_len [[buffer(6)]], constant uint& left_skip [[buffer(7)]],
    constant uint& c_in [[buffer(8)]], constant uint& c_out [[buffer(9)]],
    constant uint& kernel_size [[buffer(10)]], constant uint& stride [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4u + sgitg, out_idx = tgid.y, b = tgid.z;
    if (co >= c_out || out_idx >= t_out_len || b >= batch) return;
    uint t_raw = left_skip + out_idx;
    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(c_in);
    device const float* w_co = w + ulong(co) * ulong(kernel_size) * ulong(c_in);
    float acc = 0.0f;
    for (uint k = t_raw % stride; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        acc += dot_row_f32_warp(xb + ulong(ti) * ulong(c_in), w_co + ulong(k) * ulong(c_in), c_in, lane);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[(ulong(b) * ulong(t_out_len) + ulong(out_idx)) * ulong(c_out) + ulong(co)] = acc;
    }
}

/// Fused BigVGAN `Activation1d` first half:
/// `EdgePad(3, 3)` + 6-tap polyphase 2x Kaiser-Sinc upsample + `SnakeBeta` activation.
/// - `x`: `[B, T, C]`
/// - `w_up_even`, `w_up_odd`: `[6]` each (precomputed from `2 * rev(base_filter_12)`)
/// - `exp_alpha`, `inv_beta`: `[C]`
/// - `y`: `[B, 2 * T, C]`
/// Grid: `(C, 2 * T, B)`.
kernel void kaiser_upsample_2x_snake_f32(
    device const float* x [[buffer(0)]],
    device const float* w_up_even [[buffer(1)]],
    device const float* w_up_odd [[buffer(2)]],
    device const float* exp_alpha [[buffer(3)]],
    device const float* inv_beta [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& t_in [[buffer(7)]],
    constant uint& channels [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t_out = gid.y;
    uint b = gid.z;
    if (c >= channels || t_out >= 2 * t_in || b >= batch) return;

    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(channels);
    uint t_base = t_out >> 1;
    bool is_odd = (t_out & 1u) != 0u;
    device const float* filt = is_odd ? w_up_odd : w_up_even;
    // Matches BigVGAN: EdgePad(3,3); even uses xp[t_base + k], odd uses xp[t_base + 1 + k]
    // where xp[idx] = x[clamp(idx - 3, 0, t_in - 1)]
    int start = int(t_base) + (is_odd ? -2 : -3);
    int max_t = int(t_in) - 1;

    float v = 0.0f;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 6; ++k) {
        int ti = clamp(start + k, 0, max_t);
        v = fma(xb[ulong(ti) * ulong(channels) + ulong(c)], filt[k], v);
    }

    float s = precise::sin(v * exp_alpha[c]);
    float act = fma(inv_beta[c], s * s, v);
    y[(ulong(b) * ulong(2 * t_in) + ulong(t_out)) * ulong(channels) + ulong(c)] = act;
}

/// Fused BigVGAN `Activation1d` second half:
/// `EdgePad(5, 6)` + 12-tap stride-2 Kaiser-Sinc downsample.
/// - `x`: `[B, 2 * T, C]`
/// - `w_dn`: `[12]` (`base_filter_12`)
/// - `y`: `[B, T, C]`
/// Grid: `(C, T, B)`.
kernel void kaiser_downsample_2x_f32(
    device const float* x [[buffer(0)]],
    device const float* w_dn [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint to = gid.y;
    uint b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;

    uint t_in = t_out * 2;
    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(channels);
    int start = int(to * 2) - 5;
    int max_t = int(t_in) - 1;

    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 12; ++k) {
        int ti = clamp(start + k, 0, max_t);
        acc = fma(xb[ulong(ti) * ulong(channels) + ulong(c)], w_dn[k], acc);
    }
    y[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(channels) + ulong(c)] = acc;
}

/// Fully fused BigVGAN `Activation1d(SnakeBeta)`:
/// `EdgePad(3,3) + 6-tap 2x Kaiser-Sinc upsample + SnakeBeta + EdgePad(5,6) + 12-tap 2x downsample`
/// computed entirely in threadgroup memory with zero `2*T*C` intermediate DRAM traffic.
/// Grid: `(ceil(C / 32), ceil(T / 32), B)` threadgroups, Threadgroup: `(32, 8, 1)`.
kernel void kaiser_act1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w_up_even [[buffer(1)]],
    device const float* w_up_odd [[buffer(2)]],
    device const float* w_dn [[buffer(3)]],
    device const float* exp_alpha [[buffer(4)]],
    device const float* inv_beta [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant uint& t_len [[buffer(8)]],
    constant uint& channels [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint BT = 32u;
    constexpr uint BC = 32u;
    constexpr uint NX = BT + 12u;      // 44 input frames covering [t0 - 6 .. t0 + 37]
    constexpr uint NU = 2u * BT + 10u; // 74 upsampled frames covering [2*t0 - 5 .. 2*t0 + 68]

    uint b = tgid.z;
    uint c = tgid.x * BC + tid.x;
    uint t0 = tgid.y * BT;
    if (b >= batch || t0 >= t_len) return;

    bool valid_c = (c < channels);
    int max_x = int(t_len) - 1;
    int max_u = int(2u * t_len) - 1;
    int x_base = int(t0) - 6;
    int u_base = int(2u * t0) - 5;

    device const float* xb = x + ulong(b) * ulong(t_len) * ulong(channels);
    device float* yb = y + ulong(b) * ulong(t_len) * ulong(channels);

    threadgroup float sX[NX][BC];
    threadgroup float sU[NU][BC];

    // 1. Coalesced load of NX=44 input frames into sX
    for (uint xi = tid.y; xi < NX; xi += 8u) {
        if (valid_c) {
            int ti = clamp(x_base + int(xi), 0, max_x);
            sX[xi][tid.x] = xb[ulong(ti) * ulong(channels) + ulong(c)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Upsample 2x + SnakeBeta into sU (zero DRAM traffic)
    float ea = valid_c ? exp_alpha[c] : 0.0f;
    float ib = valid_c ? inv_beta[c] : 0.0f;
    float we[6];
    float wo[6];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 6; ++k) {
        we[k] = w_up_even[k];
        wo[k] = w_up_odd[k];
    }

    for (uint ui = tid.y; ui < NU; ui += 8u) {
        if (valid_c) {
            int u_clamped = clamp(u_base + int(ui), 0, max_u);
            int t_base = u_clamped >> 1;
            bool is_odd = (u_clamped & 1) != 0;
            int start = t_base + (is_odd ? -2 : -3);
            float v = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 6; ++k) {
                int ti = clamp(start + k, 0, max_x);
                int xi = ti - x_base;
                v = fma(sX[xi][tid.x], is_odd ? wo[k] : we[k], v);
            }
            float s = precise::sin(v * ea);
            sU[ui][tid.x] = fma(ib, s * s, v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Downsample 2x from sU directly to global y (coalesced write)
    float wd[12];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 12; ++k) {
        wd[k] = w_dn[k];
    }
    for (uint ti_local = tid.y; ti_local < BT; ti_local += 8u) {
        uint to = t0 + ti_local;
        if (valid_c && to < t_len) {
            uint u0 = 2u * ti_local;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 12u; ++k) {
                acc = fma(sU[u0 + k][tid.x], wd[k], acc);
            }
            yb[ulong(to) * ulong(channels) + ulong(c)] = acc;
        }
    }
}

/// General NHWC 2D convolution in native FP32:
/// - `x`: `[B, H_in, W_in, C_in]`
/// - `w`: `[C_out, Kh, Kw, C_in]`
/// - `y`: `[B, H_out, W_out, C_out]`
/// Grid: `(C_out, H_out * W_out, B)`.
kernel void conv2d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& h_in [[buffer(5)]],
    constant uint& w_in [[buffer(6)]],
    constant uint& h_out [[buffer(7)]],
    constant uint& w_out [[buffer(8)]],
    constant uint& c_in [[buffer(9)]],
    constant uint& c_out [[buffer(10)]],
    constant uint& kh [[buffer(11)]],
    constant uint& kw [[buffer(12)]],
    constant uint& stride_h [[buffer(13)]],
    constant uint& stride_w [[buffer(14)]],
    constant int& pad_h [[buffer(15)]],
    constant int& pad_w [[buffer(16)]],
    constant uint& has_bias [[buffer(17)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint hw = gid.y;
    uint b = gid.z;
    if (co >= c_out || hw >= h_out * w_out || b >= batch) return;

    uint ho = hw / w_out;
    uint wo = hw % w_out;

    device const float* xb = x + ulong(b) * ulong(h_in) * ulong(w_in) * ulong(c_in);
    device const float* w_co = w + ulong(co) * ulong(kh * kw * c_in);
    float acc = (has_bias != 0) ? bias[co] : 0.0f;

    for (uint ky = 0; ky < kh; ++ky) {
        int hi = int(ho * stride_h + ky) - pad_h;
        if (hi < 0 || uint(hi) >= h_in) continue;
        for (uint kx = 0; kx < kw; ++kx) {
            int wi = int(wo * stride_w + kx) - pad_w;
            if (wi < 0 || uint(wi) >= w_in) continue;
            device const float* x_px = xb + (ulong(hi) * ulong(w_in) + ulong(wi)) * ulong(c_in);
            device const float* w_px = w_co + (ulong(ky) * ulong(kw) + ulong(kx)) * ulong(c_in);
            for (uint ci = 0; ci < c_in; ++ci) {
                acc = fma(x_px[ci], w_px[ci], acc);
            }
        }
    }
    y[(ulong(b) * ulong(h_out * w_out) + ulong(hw)) * ulong(c_out) + ulong(co)] = acc;
}

/// Fused CampPlus `CamLayer` context pooling:
/// `out[b, t, c] = global_mean(x[b, :, c]) + seg_mean_100(x[b, seg_of(t), c])`.
/// Grid: `(C, B, 1)` threadgroups, Threadgroup: `(1, 1, 1)` (or `(C, T, B)` with 2-pass; here
/// `C <= 1024, T <= 3000`, so 1 thread per `(c, b)` computes exact `global_mean` and per-segment
/// mean in a single O(T) pass!).
kernel void campplus_context_pool_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& time [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& seg_len [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint b = gid.y;
    if (c >= channels || b >= batch || time == 0) return;

    device const float* xb = x + ulong(b) * ulong(time) * ulong(channels);
    device float* ob = out + ulong(b) * ulong(time) * ulong(channels);

    float global_sum = 0.0f;
    for (uint t = 0; t < time; ++t) {
        global_sum += xb[ulong(t) * ulong(channels) + ulong(c)];
    }
    float global_mean = global_sum / float(time);

    for (uint seg_start = 0; seg_start < time; seg_start += seg_len) {
        uint seg_end = min(seg_start + seg_len, time);
        float seg_sum = 0.0f;
        for (uint t = seg_start; t < seg_end; ++t) {
            seg_sum += xb[ulong(t) * ulong(channels) + ulong(c)];
        }
        float val = global_mean + seg_sum / float(seg_end - seg_start);
        for (uint t = seg_start; t < seg_end; ++t) {
            ob[ulong(t) * ulong(channels) + ulong(c)] = val;
        }
    }
}

/// CampPlus unbiased `StatsPool(ddof=1)` over `[B, T, C]` -> `[B, 2 * C]` (mean || std).
/// Grid: `(C, B, 1)`.
kernel void stats_pool_ddof1_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& time [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint b = gid.y;
    if (c >= channels || b >= batch || time == 0) return;

    device const float* xb = x + ulong(b) * ulong(time) * ulong(channels);
    float sum = 0.0f;
    for (uint t = 0; t < time; ++t) {
        sum += xb[ulong(t) * ulong(channels) + ulong(c)];
    }
    float mean = sum / float(time);

    float sq_sum = 0.0f;
    for (uint t = 0; t < time; ++t) {
        float d = xb[ulong(t) * ulong(channels) + ulong(c)] - mean;
        sq_sum = fma(d, d, sq_sum);
    }
    float denom = (time > 1) ? float(time - 1) : 1.0f;
    float std_val = sqrt(max(sq_sum / denom, 0.0f));

    ulong base = ulong(b) * ulong(2 * channels);
    out[base + ulong(c)] = mean;
    out[base + ulong(channels + c)] = std_val;
}

/// Fused BWE spectrum head: splits `in[T, 2 * bins]` into `log_mag` & `phase`,
/// computes `mag = min(exp(log_mag), mag_ceil)`, `real = mag * cos(phase)`, `imag = mag * sin(phase)`.
/// Grid: `(bins, T, 1)`.
kernel void bwe_spec_head_f32(
    device const float* inp [[buffer(0)]],
    device float* out_real [[buffer(1)]],
    device float* out_imag [[buffer(2)]],
    constant uint& frames [[buffer(3)]],
    constant uint& bins [[buffer(4)]],
    constant float& mag_ceil [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint bin = gid.x;
    uint t = gid.y;
    if (bin >= bins || t >= frames) return;
    ulong in_base = ulong(t) * ulong(2 * bins);
    float log_mag = inp[in_base + ulong(bin)];
    float phase = inp[in_base + ulong(bins + bin)];
    float mag = min(exp(min(log_mag, 20.0f)), mag_ceil);
    ulong out_idx = ulong(t) * ulong(bins) + ulong(bin);
    out_real[out_idx] = mag * precise::cos(phase);
    out_imag[out_idx] = mag * precise::sin(phase);
}

/// CampPlus FCM layout permute: `[B, H, T, C] -> [B, T, C * H]` (matching `transpose(0,3,1,2).reshape(B,C*H,T).transpose(0,2,1)`).
/// Grid: `(C * H, T, B)`.
kernel void fcm_flatten_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& h_dim [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    uint total_ch = c_dim * h_dim;
    if (ch >= total_ch || t >= t_dim || b >= batch) return;
    uint c = ch / h_dim;
    uint h = ch % h_dim;
    ulong src_idx = ((ulong(b) * ulong(h_dim) + ulong(h)) * ulong(t_dim) + ulong(t)) * ulong(c_dim) + ulong(c);
    ulong dst_idx = (ulong(b) * ulong(t_dim) + ulong(t)) * ulong(total_ch) + ulong(ch);
    dst[dst_idx] = src[src_idx];
}

// ============================================================================
// Consolidated IndexTTS-Unique Dense, Norm, Attention & ASR Kernels
// (Shared GEMM/GEMV/QMM, LayerNorm, RMSNorm, SwiGLU, GeGLU, GELU/SiLU/Mish/
//  ReLU/Sigmoid/Tanh, AddScaled, Copy, Concat, Split2/3, FP16<->FP32 Cast,
//  FP16 GEMM, FP16 Argmax, and FP32/BF16 FlashAttention-2 live in `tensa-ops`.)
// ============================================================================

typedef ushort itts_bf16_t;

inline float itts_bf16_to_f32(itts_bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

inline itts_bf16_t itts_f32_to_bf16(float f) {
    uint bits = as_type<uint>(f);
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return itts_bf16_t((bits + rounding) >> 16);
}

inline float mish_scalar(float x) {
    float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
    return x * precise::tanh(clamp(sp, -20.0f, 20.0f));
}

/// Model-unique unary FP32 activations not in `tensa-ops`:
/// mode 0 = gelu_approx (GPT-2 tanh), mode 1 = safe_log (`ln(max(x, 1e-5))`).
kernel void unary_act_special_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant uint& mode [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    if (mode == 0u) {
        float inner = 0.7978845608028654f * fma(0.044715f * v * v, v, v);
        y[gid] = 0.5f * v * (1.0f + precise::tanh(clamp(inner, -20.0f, 20.0f)));
    } else {
        y[gid] = log(max(v, 1e-5f));
    }
}

/// Elementwise FP32 multiply `dst[i] = a[i] * b[i]`.
kernel void mul_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = a[gid] * b[gid];
}

/// Gated split activation on `[rows, 2 * dim] -> [rows, dim]` (GeGLU routes to `tensa-ops`):
/// mode 0 = GLU (`a * sigmoid(b)`), mode 2 = WaveNet (`tanh(a) * sigmoid(b)`), mode 3 = SwiGLU (`silu(a) * b`).
kernel void gated_split_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& mode [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dim || gid.y >= rows) return;
    ulong base = ulong(gid.y) * ulong(dim * 2u);
    float a = x[base + gid.x];
    float b = x[base + dim + gid.x];
    float out = 0.0f;
    if (mode == 0u) {
        out = a / (1.0f + exp(-b));
    } else if (mode == 2u) {
        out = precise::tanh(clamp(a, -20.0f, 20.0f)) / (1.0f + exp(-b));
    } else if (mode == 3u) {
        out = (a / (1.0f + exp(-a))) * b;
    }
    y[ulong(gid.y) * ulong(dim) + ulong(gid.x)] = out;
}

/// Adds FP32 row bias `bias[n]` in-place to FP16 matrix `y[m, n]`.
kernel void add_bias_f32_to_f16(
    device half* y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& m_dim [[buffer(2)]],
    constant uint& n_dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= n_dim || gid.y >= m_dim) return;
    ulong idx = ulong(gid.y) * ulong(n_dim) + ulong(gid.x);
    y[idx] = half(float(y[idx]) + bias[gid.x]);
}

// MASK_MODE: 0 = causal (B=1, q_offset), 1 = float key_bias, 2 = uchar key_mask.
template <typename T, int MASK_MODE>
static inline void sdpa_1warp_impl(
    device const T* q, device const T* k, device const T* v,
    device const float* key_bias, device const uchar* key_mask, device T* out,
    uint batch, uint l_q, uint l_k, uint q_offset, uint num_heads, uint num_kv_heads,
    uint head_dim, float scale, uint has_mask_or_bias, uint3 tgid, uint lane
) {
    uint head = tgid.x, q_pos = tgid.y, b = (MASK_MODE == 0) ? 0u : tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;
    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_row_stride = num_heads * head_dim, kv_row_stride = num_kv_heads * head_dim;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(q_row_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(kv_row_stride);
    uint max_k = (MASK_MODE == 0) ? min(l_k, q_offset + q_pos + 1u) : l_k;
    device const T* q_ptr = q + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(head_dim);
    float q_reg[8], acc[8];
    uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }
    float running_max = 0.0f, running_sum = 0.0f;
    bool first = true;
    for (uint k_pos = 0u; k_pos < max_k; ++k_pos) {
        if (MASK_MODE == 2 && has_mask_or_bias != 0u && key_mask[ulong(b) * ulong(l_k) + k_pos] == 0u) continue;
        ulong kv_off = b_kv_base + ulong(k_pos) * ulong(kv_row_stride) + ulong(kv_head) * ulong(head_dim);
        device const T* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_val = fma(q_reg[j], float(k_ptr[d]), dot_val);
        }
        float score = simd_sum(dot_val) * scale;
        if (MASK_MODE == 1 && has_mask_or_bias != 0u) score += key_bias[ulong(b) * ulong(l_k) + k_pos];
        float new_max = first ? score : max(running_max, score);
        float alpha = first ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;
        first = false;
        device const T* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * float(v_ptr[d]));
        }
    }
    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device T* out_ptr = out + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) out_ptr[d] = T(acc[j] * inv_sum);
    }
}

kernel void sdpa_full_f16(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]], device const half* v [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]], device half* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]], constant uint& l_q [[buffer(6)]], constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]], constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]], constant uint& has_mask [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) { sdpa_1warp_impl<half, 2>(q, k, v, nullptr, key_mask, out, batch, l_q, l_k, 0u, num_heads, num_heads, head_dim, scale, has_mask, tgid, lane); }

kernel void asr_sdpa_full_f32(
    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]], device float* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]], constant uint& l_q [[buffer(6)]], constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]], constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]], constant uint& has_mask [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) { sdpa_1warp_impl<float, 2>(q, k, v, nullptr, key_mask, out, batch, l_q, l_k, 0u, num_heads, num_heads, head_dim, scale, has_mask, tgid, lane); }

template <typename T>
static inline void mask_frames_impl(
    device const T* x, device const uchar* mask, device T* dst, uint rows, uint cols, uint2 gid
) {
    if (gid.x >= cols || gid.y >= rows) return;
    ulong idx = ulong(gid.y) * ulong(cols) + ulong(gid.x);
    dst[idx] = (mask[gid.y] != 0u) ? x[idx] : T(0.0f);
}

kernel void mask_frames_f16(
    device const half* x [[buffer(0)]], device const uchar* mask [[buffer(1)]], device half* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]], constant uint& cols [[buffer(4)]], uint2 gid [[thread_position_in_grid]]
) { mask_frames_impl(x, mask, dst, rows, cols, gid); }

kernel void mask_frames_f32(
    device const float* x [[buffer(0)]], device const uchar* mask [[buffer(1)]], device float* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]], constant uint& cols [[buffer(4)]], uint2 gid [[thread_position_in_grid]]
) { mask_frames_impl(x, mask, dst, rows, cols, gid); }

template <typename T>
static inline void batched_bmm_nn_impl(
    device const T* a, device const T* b_mat, device T* c, uint batch, uint m_dim, uint k_dim, uint n_dim, uint3 gid
) {
    if (gid.x >= n_dim || gid.y >= m_dim || gid.z >= batch) return;
    device const T* a_row = a + (ulong(gid.z) * ulong(m_dim) + ulong(gid.y)) * ulong(k_dim);
    device const T* b_base = b_mat + ulong(gid.z) * ulong(k_dim) * ulong(n_dim) + ulong(gid.x);
    float acc = 0.0f;
    for (uint k = 0u; k < k_dim; ++k) acc = fma(float(a_row[k]), float(b_base[ulong(k) * ulong(n_dim)]), acc);
    c[(ulong(gid.z) * ulong(m_dim) + ulong(gid.y)) * ulong(n_dim) + ulong(gid.x)] = T(acc);
}

kernel void batched_bmm_nn_f16(
    device const half* a [[buffer(0)]], device const half* b_mat [[buffer(1)]], device half* c [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]], constant uint& n_dim [[buffer(6)]], uint3 gid [[thread_position_in_grid]]
) { batched_bmm_nn_impl(a, b_mat, c, batch, m_dim, k_dim, n_dim, gid); }

kernel void batched_bmm_nn_f32(
    device const float* a [[buffer(0)]], device const float* b_mat [[buffer(1)]], device float* c [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]], constant uint& n_dim [[buffer(6)]], uint3 gid [[thread_position_in_grid]]
) { batched_bmm_nn_impl(a, b_mat, c, batch, m_dim, k_dim, n_dim, gid); }

template <typename T>
static inline void sensevoice_ctc_emissions_impl(
    device const T* logits, device const uint* cols, device float* out_f32,
    uint batch, uint total_t, uint tag_frames, uint vocab, uint num_cols,
    uint2 tgid, uint tid, uint sgitg, uint lane,
    threadgroup float* shared_max, threadgroup float* shared_sum
) {
    uint t_text = tgid.x, b = tgid.y, text_t = total_t - tag_frames;
    if (t_text >= text_t || b >= batch) return;
    ulong row = ulong(b) * ulong(total_t) + ulong(tag_frames + t_text);
    device const T* xr = logits + row * ulong(vocab);
    float local_max = -INFINITY;
    for (uint v = tid; v < vocab; v += 128u) local_max = max(local_max, float(xr[v]));
    local_max = simd_max(local_max);
    if (lane == 0u) shared_max[sgitg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = max(max(shared_max[0], shared_max[1]), max(shared_max[2], shared_max[3]));
    float local_sum = 0.0f;
    for (uint v = tid; v < vocab; v += 128u) local_sum += exp(float(xr[v]) - row_max);
    local_sum = simd_sum(local_sum);
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lse = row_max + log(shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]);
    device float* dst = out_f32 + (ulong(b) * ulong(text_t) + ulong(t_text)) * ulong(num_cols);
    for (uint j = tid; j < num_cols; j += 128u) {
        uint col_id = cols[j];
        dst[j] = (col_id < vocab) ? (float(xr[col_id]) - lse) : -INFINITY;
    }
}

kernel void sensevoice_ctc_emissions_f16(
    device const half* logits [[buffer(0)]], device const uint* cols [[buffer(1)]], device float* out_f32 [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& total_t [[buffer(4)]],
    constant uint& tag_frames [[buffer(5)]], constant uint& vocab [[buffer(6)]], constant uint& num_cols [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[4], ss[4];
    sensevoice_ctc_emissions_impl(logits, cols, out_f32, batch, total_t, tag_frames, vocab, num_cols, tgid, tid, sgitg, lane, sm, ss);
}

kernel void sensevoice_ctc_emissions_f32(
    device const float* logits [[buffer(0)]], device const uint* cols [[buffer(1)]], device float* out_f32 [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& total_t [[buffer(4)]],
    constant uint& tag_frames [[buffer(5)]], constant uint& vocab [[buffer(6)]], constant uint& num_cols [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[4], ss[4];
    sensevoice_ctc_emissions_impl(logits, cols, out_f32, batch, total_t, tag_frames, vocab, num_cols, tgid, tid, sgitg, lane, sm, ss);
}

/// PyTorch `GroupNorm(num_groups=1, C, eps)` over `[B, T, C]`, with optional fused Mish activation.
/// Computes mean & variance over all `T * C` elements per batch item.
/// Grid: `(B, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void groupnorm1_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& time [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& apply_mish [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= batch) return;
    ulong total = ulong(time) * ulong(channels);
    device const float* xb = x + ulong(tgid) * total;
    device float* yb = y + ulong(tgid) * total;

    float local_sum = 0.0f;
    for (ulong i = tid; i < total; i += 256) {
        local_sum += xb[i];
    }
    local_sum = simd_sum(local_sum);
    threadgroup float shared_sum[8];
    threadgroup float shared_var[8];
    if (lane == 0) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.0f;
    for (uint s = 0; s < 8; ++s) mean += shared_sum[s];
    mean /= float(total);

    float local_var = 0.0f;
    for (ulong i = tid; i < total; i += 256) {
        float d = xb[i] - mean;
        local_var = fma(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0) shared_var[sgitg] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint s = 0; s < 8; ++s) var += shared_var[s];
    var /= float(total);
    float inv_std = precise::rsqrt(var + eps);

    for (ulong i = tid; i < total; i += 256) {
        uint c = uint(i % ulong(channels));
        float v = fma((xb[i] - mean) * inv_std, weight[c], bias[c]);
        yb[i] = (apply_mish != 0) ? mish_scalar(v) : v;
    }
}

/// Pre-folded Eval BatchNorm over `[rows, channels]`: `y = x * scale[c] + shift[c]` + optional ReLU.
kernel void eval_batchnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& apply_relu [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= channels || r >= rows) return;
    ulong idx = ulong(r) * ulong(channels) + ulong(c);
    float v = fma(x[idx], scale[c], shift[c]);
    y[idx] = (apply_relu != 0) ? max(v, 0.0f) : v;
}

/// Row-wise L2 normalization over `[rows, cols]`: `y = x / max(||x||_2, eps)`.
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void l2_norm_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const float* xr = x + ulong(tgid) * ulong(cols);
    device float* yr = y + ulong(tgid) * ulong(cols);

    float sq = 0.0f;
    for (uint c = tid; c < cols; c += 128) {
        float v = xr[c];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float shared[4];
    if (lane == 0) shared[sgitg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm = precise::sqrt(shared[0] + shared[1] + shared[2] + shared[3]);
    float inv = 1.0f / max(norm, eps);
    for (uint c = tid; c < cols; c += 128) {
        yr[c] = xr[c] * inv;
    }
}

/// Elementwise clip: `y[i] = clamp(x[i], lo, hi)`.
kernel void clip_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant float& lo [[buffer(3)]],
    constant float& hi [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    y[gid] = clamp(x[gid], lo, hi);
}

/// Scale & shift scalar: `dst[i] = x[i] * scale + bias`.
kernel void affine_scalar_f32(
    device const float* x [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant float& bias [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = fma(x[gid], scale, bias);
}

/// Row-broadcast add/mul: `dst[r, c] = (mode==0) ? x[r, c] + v[c] : x[r, c] * v[c]`.
kernel void broadcast_col_f32(
    device const float* x [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& mode [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    ulong idx = ulong(r) * ulong(cols) + ulong(c);
    dst[idx] = (mode == 0) ? (x[idx] + v[c]) : (x[idx] * v[c]);
}

/// Row-broadcast scalar mask multiply: `dst[r, c] = x[r, c] * mask[r]`.
kernel void broadcast_row_mul_f32(
    device const float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    ulong idx = ulong(r) * ulong(cols) + ulong(c);
    dst[idx] = x[idx] * mask[r];
}

/// AdaLN modulation for `[B, T, C]`: `y[b, t, c] = x[b, t, c] * (1.0 + scale[b, c]) + shift[b, c]`.
kernel void adaln_modulate_f32(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& time [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    ulong idx = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels) + ulong(c);
    ulong bc = ulong(b) * ulong(channels) + ulong(c);
    y[idx] = fma(x[idx], 1.0f + scale[bc], shift[bc]);
}

/// Gated residual for `[B, T, C]`: `y[b, t, c] = residual[b, t, c] + gate[b, c] * x[b, t, c]`.
kernel void gated_residual_f32(
    device const float* residual [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& time [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    ulong idx = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels) + ulong(c);
    ulong bc = ulong(b) * ulong(channels) + ulong(c);
    y[idx] = fma(gate[bc], x[idx], residual[idx]);
}

/// Embedding table gather: `out[i, d] = table[ids[i], d]`.
kernel void embedding_gather_f32(
    device const float* table [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint i = gid.y;
    if (d >= dim || i >= count) return;
    int raw_id = ids[i];
    uint uid = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    out[ulong(i) * ulong(dim) + ulong(d)] = table[ulong(uid) * ulong(dim) + ulong(d)];
}

/// Extracts a column range `[col_start .. col_start + c_out)` from `src[rows, c_in]`.
kernel void slice_last_dim_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& c_in [[buffer(3)]],
    constant uint& col_start [[buffer(4)]],
    constant uint& c_out [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= c_out || r >= rows) return;
    dst[ulong(r) * ulong(c_out) + ulong(c)] =
        src[ulong(r) * ulong(c_in) + ulong(col_start + c)];
}

/// Repeats `[T, C]` twice along time (`out[2*t, c] = out[2*t+1, c] = x[t, c]`) or
/// copies `[N]` twice sequentially when `interleave == 0`.
kernel void repeat_2x_f32(
    device const float* x [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant uint& interleave [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    float v = x[ulong(r) * ulong(cols) + ulong(c)];
    if (interleave != 0) {
        dst[ulong(2 * r) * ulong(cols) + ulong(c)] = v;
        dst[ulong(2 * r + 1) * ulong(cols) + ulong(c)] = v;
    } else {
        dst[ulong(r) * ulong(cols) + ulong(c)] = v;
        dst[ulong(rows + r) * ulong(cols) + ulong(c)] = v;
    }
}

/// 2D transpose `[rows, cols] -> [cols, rows]`.
kernel void transpose_2d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    dst[ulong(c) * ulong(rows) + ulong(r)] = src[ulong(r) * ulong(cols) + ulong(c)];
}

/// CFM CFG Euler step: `x[i] = x[i] + dt * ((1.0 + cfg_rate) * v_cond[i] - cfg_rate * v_uncond[i])`.
kernel void cfm_cfg_euler_step_f32(
    device float* x [[buffer(0)]],
    device const float* v_cond [[buffer(1)]],
    device const float* v_uncond [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant float& dt [[buffer(4)]],
    constant float& cfg_rate [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float vc = v_cond[gid];
    float vu = v_uncond[gid];
    float v = fma(1.0f + cfg_rate, vc, -cfg_rate * vu);
    x[gid] = fma(dt, v, x[gid]);
}

/// Row-wise argmax over `[rows, cols]` -> `out_idx[rows]` (u32).
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void argmax_f32(
    device const float* x [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const float* xr = x + ulong(tgid) * ulong(cols);

    float best_val = -INFINITY;
    uint best_i = 0;
    for (uint c = tid; c < cols; c += 128) {
        float v = xr[c];
        if (v > best_val) {
            best_val = v;
            best_i = c;
        }
    }

    threadgroup float s_val[128];
    threadgroup uint s_idx[128];
    s_val[tid] = best_val;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_idx[tgid] = s_idx[0];
    }
}

/// Fused CFM AdaLN: `dst[r, c] = bf16(w[c] * norm_w[c] * rmsnorm(x[r], eps) + b[c])`,
/// where `wb_f32[0..D]` is `w` and `wb_f32[D..2*D]` is `b`.
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_adaln_bf16(
    device const itts_bf16_t* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const float* wb_f32 [[buffer(2)]],
    device itts_bf16_t* dst [[buffer(3)]],
    constant uint& d_dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    ulong base = ulong(row) * ulong(d_dim);
    device const itts_bf16_t* xr = x + base;
    device itts_bf16_t* dr = dst + base;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = itts_bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) partial[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(d_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];

    device const float* w = wb_f32;
    device const float* b = wb_f32 + d_dim;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = itts_bf16_to_f32(xr[i]) * inv_rms * norm_w[i];
        dr[i] = itts_f32_to_bf16(fma(v, w[i], b[i]));
    }
}

/// Fused WaveNet conditioning add + gated activation in BF16:
/// `a = acts[r, c] + g_i_f32[c]`, `b = acts[r, half_dim + c] + g_i_f32[half_dim + c]`,
/// `dst[r, c] = bf16(tanh(a) * sigmoid(b))`.
kernel void wavenet_act_bf16(
    device const itts_bf16_t* acts [[buffer(0)]],
    device const float* g_i_f32 [[buffer(1)]],
    device itts_bf16_t* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& half_dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= half_dim || r >= rows) return;
    ulong base = ulong(r) * ulong(half_dim * 2u);
    float a = itts_bf16_to_f32(acts[base + ulong(c)]) + g_i_f32[c];
    float b = itts_bf16_to_f32(acts[base + ulong(half_dim + c)]) + g_i_f32[half_dim + c];
    float ta = (a >= 20.0f) ? 1.0f : ((a <= -20.0f) ? -1.0f : precise::tanh(a));
    float sb = (b >= -80.0f) ? (1.0f / (1.0f + precise::exp(-b))) : 0.0f;
    dst[ulong(r) * ulong(half_dim) + ulong(c)] = itts_f32_to_bf16(ta * sb);
}

/// Fused WaveNet residual + skip split-accumulate in BF16:
/// `h[r, c] += rs[r, c]`, `out_dst[r, c] = is_first ? rs[r, dim + c] : (out_dst[r, c] + rs[r, dim + c])`.
kernel void wavenet_rs_add_bf16(
    device const itts_bf16_t* rs [[buffer(0)]],
    device itts_bf16_t* h [[buffer(1)]],
    device itts_bf16_t* out_dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& is_first [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= dim || r >= rows) return;
    ulong idx = ulong(r) * ulong(dim) + ulong(c);
    ulong rs_base = ulong(r) * ulong(dim * 2u);
    float ra = itts_bf16_to_f32(rs[rs_base + ulong(c)]);
    itts_bf16_t rb_raw = rs[rs_base + ulong(dim + c)];
    h[idx] = itts_f32_to_bf16(itts_bf16_to_f32(h[idx]) + ra);
    if (is_first != 0u) {
        out_dst[idx] = rb_raw;
    } else {
        out_dst[idx] = itts_f32_to_bf16(itts_bf16_to_f32(out_dst[idx]) + itts_bf16_to_f32(rb_raw));
    }
}

/// BF16 1D im2col `[B, T_in, C_in] -> [B * T_out, K * C_in]` with inline zero-padding.
kernel void im2col_1d_bf16(
    device const itts_bf16_t* x [[buffer(0)]], device itts_bf16_t* col [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& t_in [[buffer(3)]],
    constant uint& t_out [[buffer(4)]], constant uint& c_in [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]], constant uint& stride [[buffer(7)]],
    constant uint& dilation [[buffer(8)]], constant int& pad_left [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    im2col_1d_impl(x, col, batch, t_in, t_out, c_in, kernel_size, stride, dilation, pad_left, gid);
}

/// Applies traditional interleaved-pair RoPE (`traditional=true`, pairs `(2i, 2i+1)`) in-place
/// to `x[B, L, H, D]` in FP32 using precomputed `cos_table[max_len, D/2]` & `sin_table[max_len, D/2]`.
/// Grid: `(D/2, H, B * L)`.
kernel void rope_traditional_f32(
    device float* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint pair = gid.x;
    uint h = gid.y;
    uint bl = gid.z;
    if (pair >= half_d || h >= num_heads) return;

    uint l = bl % seq_len;
    uint pos = pos_offset + l;

    ulong base = (ulong(bl) * ulong(num_heads) + ulong(h)) * ulong(head_dim) + ulong(pair * 2);
    ulong t_idx = ulong(pos) * ulong(half_d) + ulong(pair);

    float x0 = x[base];
    float x1 = x[base + 1];
    float c = cos_table[t_idx];
    float s = sin_table[t_idx];

    x[base]     = fma(x0, c, -x1 * s);
    x[base + 1] = fma(x0, s,  x1 * c);
}

/// Causal MHA/GQA SDPA in FP32 (`B == 1`). Grid: `(H_q, L_q, 1)`, TG: `(32, 1, 1)`.
kernel void sdpa_causal_kv_f32(
    device const float* q [[buffer(0)]], device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]], device float* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]], constant uint& total_kv_len [[buffer(5)]],
    constant uint& q_offset [[buffer(6)]], constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]], constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    sdpa_1warp_impl<float, 0>(q, k_cache, v_cache, nullptr, nullptr, out, 1u, l_q, total_kv_len, q_offset, num_heads, num_kv_heads, head_dim, scale, 0u, uint3(tgid.x, tgid.y, 0u), lane);
}

/// Extracts exact causal softmax attention weights `[L_q, total_kv_len]` for a single head
/// (`target_head`) from `q[L_q, H, D]` and `k_cache[total_kv_len, H, D]` (used by `itts align`
/// for GPT alignment heads `L4H10` and `L5H10`).
/// Grid: `(1, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void gpt_head_attn_weights_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device float* attn_out [[buffer(2)]],
    constant uint& l_q [[buffer(3)]],
    constant uint& total_kv_len [[buffer(4)]],
    constant uint& q_offset [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& target_head [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_pos = tgid.y;
    if (q_pos >= l_q) return;

    uint max_k = min(total_kv_len, q_offset + q_pos + 1);
    uint row_stride = num_heads * head_dim;
    device const float* q_ptr = q + ulong(q_pos) * ulong(row_stride) + ulong(target_head) * ulong(head_dim);
    device float* out_row = attn_out + ulong(q_pos) * ulong(total_kv_len);

    float q_reg[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
    }

    // Pass 1: scores & max
    float max_score = -INFINITY;
    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        device const float* k_ptr = k_cache + ulong(k_pos) * ulong(row_stride) + ulong(target_head) * ulong(head_dim);
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_val = fma(q_reg[j], k_ptr[d], dot_val);
        }
        float score = simd_sum(dot_val) * scale;
        if (lane == 0) {
            out_row[k_pos] = score;
            if (score > max_score) max_score = score;
        }
    }
    max_score = simd_broadcast_first(max_score);

    // Pass 2: exp & sum
    float sum_exp = 0.0f;
    for (uint k_pos = lane; k_pos < total_kv_len; k_pos += 32) {
        if (k_pos < max_k) {
            float e = exp(out_row[k_pos] - max_score);
            out_row[k_pos] = e;
            sum_exp += e;
        } else {
            out_row[k_pos] = 0.0f;
        }
    }
    sum_exp = simd_sum(sum_exp);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    // Pass 3: normalize
    for (uint k_pos = lane; k_pos < max_k; k_pos += 32) {
        out_row[k_pos] *= inv_sum;
    }
}

/// Non-causal bidirectional/cross MHA/GQA SDPA in FP32. Grid: `(H_q, L_q, B)`, TG: `(32, 1, 1)`.
kernel void sdpa_full_f32(
    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]], device const float* key_bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]], constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]], constant uint& num_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]], constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]], constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    sdpa_1warp_impl<float, 1>(q, k, v, key_bias, nullptr, out, batch, l_q, l_k, 0u, num_heads, num_kv_heads, head_dim, scale, has_bias, tgid, lane);
}

/// Fused online-softmax Relative-Key Self-Attention for `SemanticModel` (`w2v-bert-2.0`):
/// Eliminates the huge `[T, T, 64]` and `[B, 16, T, T]` intermediate tensors!
/// - `q`, `k`, `v`: `[B, T, H, D]` (row-major FP32, `H=16, D=64`)
/// - `dist_emb`: `[dist_table_size, D]` (`left_max + right_max + 1 = 73`)
/// - `key_bias`: optional `[B, T]` additive attention bias when `has_bias != 0`
/// - `out`: `[B, T, H, D]`
/// Grid: `(H, T, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void rel_key_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* dist_emb [[buffer(3)]],
    device const float* key_bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant int& left_max [[buffer(10)]],
    constant int& right_max [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_base = ulong(b) * ulong(seq_len) * ulong(row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(seq_len);
    device const float* q_ptr = q + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    // Precompute `q . dist_emb[idx]` for all 73 distance slots once in threadgroup memory!
    // This reduces relative-key dot products from O(T) to O(73) per query position.
    uint table_size = uint(left_max + right_max + 1);
    threadgroup float rel_lut[96];
    for (uint idx = 0; idx < table_size; ++idx) {
        device const float* r_ptr = dist_emb + ulong(idx) * ulong(head_dim);
        float rd = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) rd = fma(q_reg[j], r_ptr[d], rd);
        }
        float rsum = simd_sum(rd);
        if (lane == 0) rel_lut[idx] = rsum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        ulong kv_off = b_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        float dot_qk = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_qk = fma(q_reg[j], k_ptr[d], dot_qk);
        }
        int dist = clamp(int(k_pos) - int(q_pos), -left_max, right_max) + left_max;
        float score = (simd_sum(dot_qk) + rel_lut[dist]) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

/// Fused online-softmax Transformer-XL Relative-Position Attention for `EmoVec` Conformer:
/// - `q`, `k`, `v`: `[B, T, H, D]` (`H=4, D=128`)
/// - `p`: `[T, H, D]` (projected `pos_emb @ linear_pos^T`)
/// - `pos_bias_u`, `pos_bias_v`: `[H, D]`
/// - `key_bias`: optional `[B, T]` additive mask when `has_bias != 0`
/// - `out`: `[B, T, H, D]`
/// Grid: `(H, T, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void rel_pos_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* p [[buffer(3)]],
    device const float* pos_bias_u [[buffer(4)]],
    device const float* pos_bias_v [[buffer(5)]],
    device const float* key_bias [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint& batch [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    constant uint& num_heads [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_base = ulong(b) * ulong(seq_len) * ulong(row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(seq_len);
    device const float* q_ptr = q + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    device const float* u_ptr = pos_bias_u + ulong(head) * ulong(head_dim);
    device const float* v_bias_ptr = pos_bias_v + ulong(head) * ulong(head_dim);

    float qu_reg[8];
    float qv_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        float qval = (d < head_dim) ? q_ptr[d] : 0.0f;
        qu_reg[j] = (d < head_dim) ? (qval + u_ptr[d]) : 0.0f;
        qv_reg[j] = (d < head_dim) ? (qval + v_bias_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        ulong kv_off = b_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        ulong p_off = ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        device const float* p_ptr = p + p_off;
        float dot_ac = 0.0f;
        float dot_bd = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_ac = fma(qu_reg[j], k_ptr[d], dot_ac);
                dot_bd = fma(qv_reg[j], p_ptr[d], dot_bd);
            }
        }
        float score = (simd_sum(dot_ac) + simd_sum(dot_bd)) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

/// Fused split of `qkv[B * L, 3 * H * D]` (BF16) into `q`, `k`, `v` with traditional
/// interleaved-pair RoPE (`(2i, 2i+1)`) applied to `q` and `k` in one pass.
/// Grid: `(D/2, 3 * H, B * L)`.
kernel void split_qkv_rope_traditional_bf16(
    device const itts_bf16_t* qkv [[buffer(0)]],
    device itts_bf16_t* q_out [[buffer(1)]],
    device itts_bf16_t* k_out [[buffer(2)]],
    device itts_bf16_t* v_out [[buffer(3)]],
    device const float* cos_table [[buffer(4)]],
    device const float* sin_table [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 grid_sz [[threads_per_grid]]
) {
    uint half_d = head_dim >> 1;
    uint pair = gid.x;
    uint h_all = gid.y;
    uint bl = gid.z;
    if (pair >= half_d || h_all >= 3u * num_heads || bl >= grid_sz.z) return;

    ulong src_base = (ulong(bl) * ulong(3u * num_heads) + ulong(h_all)) * ulong(head_dim) + ulong(pair * 2u);
    itts_bf16_t b0 = qkv[src_base];
    itts_bf16_t b1 = qkv[src_base + 1u];

    if (h_all < 2u * num_heads) {
        uint h = (h_all < num_heads) ? h_all : (h_all - num_heads);
        uint l = bl % seq_len;
        ulong t_idx = ulong(l) * ulong(half_d) + ulong(pair);
        float c = cos_table[t_idx];
        float s = sin_table[t_idx];
        float x0 = itts_bf16_to_f32(b0);
        float x1 = itts_bf16_to_f32(b1);
        itts_bf16_t o0 = itts_f32_to_bf16(fma(x0, c, -x1 * s));
        itts_bf16_t o1 = itts_f32_to_bf16(fma(x0, s,  x1 * c));
        ulong dst_base = (ulong(bl) * ulong(num_heads) + ulong(h)) * ulong(head_dim) + ulong(pair * 2u);
        device itts_bf16_t* dst = (h_all < num_heads) ? q_out : k_out;
        dst[dst_base]      = o0;
        dst[dst_base + 1u] = o1;
    } else {
        uint h = h_all - 2u * num_heads;
        ulong dst_base = (ulong(bl) * ulong(num_heads) + ulong(h)) * ulong(head_dim) + ulong(pair * 2u);
        v_out[dst_base]      = b0;
        v_out[dst_base + 1u] = b1;
    }
}

/// FP16 LayerNorm with FP32 accumulation and FP32 `(weight, bias)`.
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void layernorm_f16(
    device const half* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const half* xr = x + ulong(tgid) * ulong(cols);
    device half* yr = y + ulong(tgid) * ulong(cols);

    float local_sum = 0.0f;
    for (uint c = tid; c < cols; c += 128) local_sum += float(xr[c]);
    local_sum = simd_sum(local_sum);
    threadgroup float shared_sum[4];
    threadgroup float shared_var[4];
    if (lane == 0) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]) / float(cols);

    float local_var = 0.0f;
    for (uint c = tid; c < cols; c += 128) {
        float d = float(xr[c]) - mean;
        local_var = fma(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0) shared_var[sgitg] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = precise::rsqrt((shared_var[0] + shared_var[1] + shared_var[2] + shared_var[3]) / float(cols) + eps);

    for (uint c = tid; c < cols; c += 128) {
        yr[c] = half(fma((float(xr[c]) - mean) * inv_std, weight[c], bias[c]));
    }
}

/// Depthwise 1D convolution in FP16 for SANM FSMN memory block. Grid: `(C, T, B)`.
kernel void dw_conv1d_fsmn_f16(
    device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
    device half* y [[buffer(2)]], constant uint& batch [[buffer(3)]],
    constant uint& time [[buffer(4)]], constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]], constant int& pad_left [[buffer(7)]],
    constant uint& add_residual [[buffer(8)]], uint3 gid [[thread_position_in_grid]]
) {
    dw_conv1d_impl<half, true>(x, w, nullptr, y, batch, time, time, channels, kernel_size, 1u, 1u, pad_left, add_residual, gid);
}

/// Elementwise FP16 ops: mode 0=relu, 1=add(a+b), 2=mul(a*b), 3=scale(a*alpha), 4=sigmoid.
kernel void elem_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& mode [[buffer(4)]],
    constant float& alpha [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float av = float(a[gid]);
    float out = av;
    switch (mode) {
        case 0: out = max(av, 0.0f); break;
        case 1: out = av + float(b[gid]); break;
        case 2: out = av * float(b[gid]); break;
        case 3: out = av * alpha; break;
        case 4: out = 1.0f / (1.0f + exp(-av)); break;
        default: break;
    }
    dst[gid] = half(out);
}

/// Splits `[rows, 2 * dim]` FP16 tensor along last axis into `a[rows, dim]` and `b[rows, dim]`.
kernel void split_2_f16(
    device const half* src [[buffer(0)]],
    device half* a [[buffer(1)]],
    device half* b [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= rows) return;
    ulong dst_idx = ulong(r) * ulong(dim) + ulong(d);
    ulong src_base = ulong(r) * ulong(dim * 2) + ulong(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
}

/// Splits `[rows, 3 * dim]` FP16 tensor along last axis into `a`, `b`, `c` (`[rows, dim]`).
kernel void split_3_f16(
    device const half* src [[buffer(0)]],
    device half* a [[buffer(1)]],
    device half* b [[buffer(2)]],
    device half* c [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= rows) return;
    ulong dst_idx = ulong(r) * ulong(dim) + ulong(d);
    ulong src_base = ulong(r) * ulong(dim * 3) + ulong(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
    c[dst_idx] = src[src_base + dim * 2];
}

/// 1D im2col (`k=3, stride=1, pad=1`) on `[B, T, C]` FP16 -> `[B, T, 3 * C]` FP16.
kernel void im2col_k3_f16(
    device const half* x [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& time [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    device const half* xb = x + ulong(b) * ulong(time) * ulong(channels);
    ulong row_base = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels * 3);
    dst[row_base + c] = (t > 0) ? xb[ulong(t - 1) * ulong(channels) + ulong(c)] : half(0.0f);
    dst[row_base + channels + c] = xb[ulong(t) * ulong(channels) + ulong(c)];
    dst[row_base + channels * 2 + c] =
        (t + 1 < time) ? xb[ulong(t + 1) * ulong(channels) + ulong(c)] : half(0.0f);
}
