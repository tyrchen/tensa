#include "common.cuh"

// ============================================================================
// Shared Native BF16 NHWC 2D Vision & Diffusion Training Kernels (CUDA)
//
// 100% generic vision/diffusion primitives:
// - NHWC BF16 activations `[B, H, W, C]` with coalesced `uint4` (8xBF16) vector I/O
// - FP32 accumulation in GroupNorm, LayerNorm, Softmax/LSE, Deformable bilinear, and Loss
// - Fused GroupNorm + SiLU (fwd & bwd) and Native BF16 FlashAttention-2 (`d32/d64/d128/d256`)
// ============================================================================

__device__ __forceinline__ float vbf16_apply_act(float v, uint act_mode) {
    if (act_mode == 1u) return tensa_silu_f32(v);
    if (act_mode == 2u) return fmaxf(v, 0.0f);
    if (act_mode == 3u) return tensa_sigmoid_f32(v);
    if (act_mode == 4u) return tanhf(v);
    return v;
}

__device__ __forceinline__ float vbf16_act_deriv(float x, uint act_mode) {
    if (act_mode == 1u) {
        const float s = tensa_sigmoid_f32(x);
        return s * (1.0f + x * (1.0f - s));
    }
    if (act_mode == 2u) return (x > 0.0f) ? 1.0f : 0.0f;
    if (act_mode == 3u) {
        const float s = tensa_sigmoid_f32(x);
        return s * (1.0f - s);
    }
    if (act_mode == 4u) {
        const float t = tanhf(x);
        return 1.0f - t * t;
    }
    return 1.0f;
}

__device__ __forceinline__ uint vbf16_pack2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return tensa_f32x2_to_bf16x2(a, b);
#else
    return tensa_pack_bf16x2(f32_to_bf16(a), f32_to_bf16(b));
#endif
}

struct Vbf16GemmParams {
    uint m;
    uint k;
    uint n;
    uint has_bias;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct Vbf16Im2ColParams {
    uint batch;
    uint c_in;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint kh;
    uint kw;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
};

struct Vbf16Col2ImParams {
    uint batch;
    uint c_in;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint kh;
    uint kw;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16DeformParams {
    uint batch;
    uint c_in;
    uint h;
    uint w;
    float l1_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16GroupNormParams {
    uint batch;
    uint channels;
    uint hw;
    uint num_groups;
    float eps;
    uint has_affine;
    uint act_mode;
    float beta;
};

struct Vbf16GroupNormAddBiasParams {
    uint batch;
    uint channels;
    uint hw;
    uint num_groups;
    float eps;
    uint has_affine;
    uint act_mode;
    float beta_x;
    float beta_p;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16MultiSplitParams {
    uint rows;
    uint dim;
    uint ways;
    uint _pad0;
};

struct Vbf16LayerNormParams {
    uint rows;
    uint cols;
    float eps;
    uint has_affine;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16ActParams {
    uint count;
    uint act_mode;
    float beta;
    float scale;
};

struct Vbf16GeGluParams {
    uint rows;
    uint half_dim;
};

struct Vbf16SdpaParams {
    uint batch;
    uint num_heads;
    uint q_len;
    uint k_len;
    uint head_dim;
    float scale;
};

struct Vbf16SpatialParams {
    uint batch;
    uint channels;
    uint h;
    uint w;
    uint scale_factor;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct Vbf16ModParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode;
    float beta_x;
    float beta_p;
    uint _pad0;
    uint _pad1;
};

struct Vbf16ConcatParams {
    uint batch;
    uint c_a;
    uint c_b;
    uint hw;
    float beta_a;
    float beta_b;
    uint _pad0;
    uint _pad1;
};

// ---------------------------------------------------------------------------
// 1. Portable BF16 GEMM Fallbacks (for small/odd shapes like c_in=3, c_out=3/18)
// ---------------------------------------------------------------------------

TENSA_KERNEL vbf16_gemm_nt_acc(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* bias,
    bf16_t* c,
    Vbf16GemmParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    const bf16_t* a_row = a + static_cast<ulong>(row) * p.k;
    const bf16_t* b_row = b + static_cast<ulong>(col) * p.k;
    float acc = 0.0f;
    if (((p.k & 7u) == 0u)
        && ((reinterpret_cast<size_t>(a_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(b_row) & 15u) == 0u)) {
        const uint k8 = p.k >> 3;
        const uint4* av = reinterpret_cast<const uint4*>(a_row);
        const uint4* bv = reinterpret_cast<const uint4*>(b_row);
        for (uint i = 0u; i < k8; ++i) {
            const uint4 va = __ldg(av + i);
            const uint4 vb = __ldg(bv + i);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.x & 0xffffu)), bf16_to_f32(static_cast<ushort>(vb.x & 0xffffu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.x >> 16)), bf16_to_f32(static_cast<ushort>(vb.x >> 16)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.y & 0xffffu)), bf16_to_f32(static_cast<ushort>(vb.y & 0xffffu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.y >> 16)), bf16_to_f32(static_cast<ushort>(vb.y >> 16)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.z & 0xffffu)), bf16_to_f32(static_cast<ushort>(vb.z & 0xffffu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.z >> 16)), bf16_to_f32(static_cast<ushort>(vb.z >> 16)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.w & 0xffffu)), bf16_to_f32(static_cast<ushort>(vb.w & 0xffffu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(va.w >> 16)), bf16_to_f32(static_cast<ushort>(vb.w >> 16)), acc);
        }
    } else {
        for (uint i = 0u; i < p.k; ++i) {
            acc = fmaf(bf16_to_f32(__ldg(a_row + i)), bf16_to_f32(__ldg(b_row + i)), acc);
        }
    }
    float out = p.alpha * acc;
    if (p.has_bias != 0u) {
        out += bf16_to_f32(__ldg(bias + col));
    }
    const ulong idx = static_cast<ulong>(row) * p.n + col;
    if (p.beta != 0.0f) {
        out += p.beta * bf16_to_f32(c[idx]);
    }
    c[idx] = f32_to_bf16(out);
}

TENSA_KERNEL vbf16_gemm_nn_acc(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* c,
    Vbf16GemmParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    const bf16_t* a_row = a + static_cast<ulong>(row) * p.k;
    float acc = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        acc = fmaf(
            bf16_to_f32(__ldg(a_row + i)),
            bf16_to_f32(__ldg(b + static_cast<ulong>(i) * p.n + col)),
            acc
        );
    }
    const ulong idx = static_cast<ulong>(row) * p.n + col;
    float out = p.alpha * acc;
    if (p.beta != 0.0f) {
        out += p.beta * bf16_to_f32(c[idx]);
    }
    c[idx] = f32_to_bf16(out);
}

TENSA_KERNEL vbf16_gemm_tn_f32_acc(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    float* c,
    Vbf16GemmParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    float acc = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        acc = fmaf(
            bf16_to_f32(__ldg(a + static_cast<ulong>(i) * p.m + row)),
            bf16_to_f32(__ldg(b + static_cast<ulong>(i) * p.n + col)),
            acc
        );
    }
    const ulong idx = static_cast<ulong>(row) * p.n + col;
    float out = p.alpha * acc;
    if (p.beta != 0.0f) {
        out += p.beta * c[idx];
    }
    c[idx] = out;
}

// ---------------------------------------------------------------------------
// 2. Coalesced NHWC BF16 im2col & col2im (`[B, H, W, C] <-> [B*Ho*Wo, kh*kw*C]`)
//    Vectorized `uint4` (8xBF16 = 128-bit) when `c_in % 8 == 0`.
// ---------------------------------------------------------------------------

TENSA_KERNEL vbf16_im2col_nhwc_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* col,
    Vbf16Im2ColParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c_vec = p.c_in >> 3;
    const uint taps = p.kh * p.kw;
    const uint k_vec = taps * c_vec;
    const uint kv_idx = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (kv_idx >= k_vec || ow >= p.w_out || boh >= p.batch * p.h_out) return;

    const uint tap = kv_idx / c_vec;
    const uint cv = kv_idx - tap * c_vec;
    const uint kh_i = tap / p.kw;
    const uint kw_i = tap - kh_i * p.kw;
    const uint b = boh / p.h_out;
    const uint oh = boh - b * p.h_out;

    const int ih = static_cast<int>(oh * p.sh + kh_i) - static_cast<int>(p.ph);
    const int iw = static_cast<int>(ow * p.sw + kw_i) - static_cast<int>(p.pw);

    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (ih >= 0 && ih < static_cast<int>(p.h_in) && iw >= 0 && iw < static_cast<int>(p.w_in)) {
        const ulong x_pix = (static_cast<ulong>(b) * p.h_in + static_cast<ulong>(ih)) * p.w_in
            + static_cast<ulong>(iw);
        const uint4* xp = reinterpret_cast<const uint4*>(x + x_pix * p.c_in);
        val = __ldg(xp + cv);
    }
    const ulong row = static_cast<ulong>(boh) * p.w_out + ow;
    uint4* dst = reinterpret_cast<uint4*>(col + row * (static_cast<ulong>(taps) * p.c_in));
    dst[kv_idx] = val;
}

TENSA_KERNEL vbf16_im2col_nhwc_scalar(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* col,
    Vbf16Im2ColParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint taps = p.kh * p.kw;
    const uint k_dim = taps * p.c_in;
    const uint k_idx = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (k_idx >= k_dim || ow >= p.w_out || boh >= p.batch * p.h_out) return;

    const uint tap = k_idx / p.c_in;
    const uint c = k_idx - tap * p.c_in;
    const uint kh_i = tap / p.kw;
    const uint kw_i = tap - kh_i * p.kw;
    const uint b = boh / p.h_out;
    const uint oh = boh - b * p.h_out;

    const int ih = static_cast<int>(oh * p.sh + kh_i) - static_cast<int>(p.ph);
    const int iw = static_cast<int>(ow * p.sw + kw_i) - static_cast<int>(p.pw);

    bf16_t val = 0u;
    if (ih >= 0 && ih < static_cast<int>(p.h_in) && iw >= 0 && iw < static_cast<int>(p.w_in)) {
        const ulong x_pix = (static_cast<ulong>(b) * p.h_in + static_cast<ulong>(ih)) * p.w_in
            + static_cast<ulong>(iw);
        val = __ldg(x + x_pix * p.c_in + c);
    }
    const ulong row = static_cast<ulong>(boh) * p.w_out + ow;
    col[row * k_dim + k_idx] = val;
}

// Gather-based zero-atomic NHWC col2im (FP32 accumulation across taps, vectorized uint4).
TENSA_KERNEL vbf16_col2im_nhwc_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* dcol,
    bf16_t* dx,
    Vbf16Col2ImParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c_vec = p.c_in >> 3;
    const uint cv = gid.x;
    const uint iw = gid.y;
    const uint bih = gid.z;
    if (cv >= c_vec || iw >= p.w_in || bih >= p.batch * p.h_in) return;

    const uint b = bih / p.h_in;
    const uint ih = bih - b * p.h_in;
    const ulong k_dim = static_cast<ulong>(p.kh * p.kw) * p.c_in;
    const ulong b_row_base = static_cast<ulong>(b) * p.h_out * p.w_out;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint kh_i = 0u; kh_i < p.kh; ++kh_i) {
        const int h_num = static_cast<int>(ih + p.ph) - static_cast<int>(kh_i);
        if (h_num < 0 || (h_num % static_cast<int>(p.sh)) != 0) continue;
        const uint oh = static_cast<uint>(h_num / static_cast<int>(p.sh));
        if (oh >= p.h_out) continue;
        for (uint kw_i = 0u; kw_i < p.kw; ++kw_i) {
            const int w_num = static_cast<int>(iw + p.pw) - static_cast<int>(kw_i);
            if (w_num < 0 || (w_num % static_cast<int>(p.sw)) != 0) continue;
            const uint ow = static_cast<uint>(w_num / static_cast<int>(p.sw));
            if (ow >= p.w_out) continue;
            const uint tap = kh_i * p.kw + kw_i;
            const ulong row = b_row_base + static_cast<ulong>(oh) * p.w_out + ow;
            const uint4* src = reinterpret_cast<const uint4*>(
                dcol + row * k_dim + static_cast<ulong>(tap) * p.c_in
            );
            const uint4 v = __ldg(src + cv);
            acc[0] += bf16_to_f32(static_cast<ushort>(v.x & 0xffffu));
            acc[1] += bf16_to_f32(static_cast<ushort>(v.x >> 16));
            acc[2] += bf16_to_f32(static_cast<ushort>(v.y & 0xffffu));
            acc[3] += bf16_to_f32(static_cast<ushort>(v.y >> 16));
            acc[4] += bf16_to_f32(static_cast<ushort>(v.z & 0xffffu));
            acc[5] += bf16_to_f32(static_cast<ushort>(v.z >> 16));
            acc[6] += bf16_to_f32(static_cast<ushort>(v.w & 0xffffu));
            acc[7] += bf16_to_f32(static_cast<ushort>(v.w >> 16));
        }
    }

    const ulong x_pix = static_cast<ulong>(bih) * p.w_in + iw;
    uint4* dst = reinterpret_cast<uint4*>(dx + x_pix * p.c_in);
    if (p.beta != 0.0f) {
        const uint4 old = dst[cv];
        acc[0] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.x & 0xffffu)), acc[0]);
        acc[1] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.x >> 16)), acc[1]);
        acc[2] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.y & 0xffffu)), acc[2]);
        acc[3] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.y >> 16)), acc[3]);
        acc[4] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.z & 0xffffu)), acc[4]);
        acc[5] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.z >> 16)), acc[5]);
        acc[6] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.w & 0xffffu)), acc[6]);
        acc[7] = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old.w >> 16)), acc[7]);
    }
    dst[cv] = make_uint4(
        vbf16_pack2(acc[0], acc[1]),
        vbf16_pack2(acc[2], acc[3]),
        vbf16_pack2(acc[4], acc[5]),
        vbf16_pack2(acc[6], acc[7])
    );
}

TENSA_KERNEL vbf16_col2im_nhwc_scalar(
    TENSA_GRID_PARAM,
    const bf16_t* dcol,
    bf16_t* dx,
    Vbf16Col2ImParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint iw = gid.y;
    const uint bih = gid.z;
    if (c >= p.c_in || iw >= p.w_in || bih >= p.batch * p.h_in) return;

    const uint b = bih / p.h_in;
    const uint ih = bih - b * p.h_in;
    const ulong k_dim = static_cast<ulong>(p.kh * p.kw) * p.c_in;
    const ulong b_row_base = static_cast<ulong>(b) * p.h_out * p.w_out;

    float acc = 0.0f;
    for (uint kh_i = 0u; kh_i < p.kh; ++kh_i) {
        const int h_num = static_cast<int>(ih + p.ph) - static_cast<int>(kh_i);
        if (h_num < 0 || (h_num % static_cast<int>(p.sh)) != 0) continue;
        const uint oh = static_cast<uint>(h_num / static_cast<int>(p.sh));
        if (oh >= p.h_out) continue;
        for (uint kw_i = 0u; kw_i < p.kw; ++kw_i) {
            const int w_num = static_cast<int>(iw + p.pw) - static_cast<int>(kw_i);
            if (w_num < 0 || (w_num % static_cast<int>(p.sw)) != 0) continue;
            const uint ow = static_cast<uint>(w_num / static_cast<int>(p.sw));
            if (ow >= p.w_out) continue;
            const uint tap = kh_i * p.kw + kw_i;
            const ulong row = b_row_base + static_cast<ulong>(oh) * p.w_out + ow;
            acc += bf16_to_f32(__ldg(dcol + row * k_dim + static_cast<ulong>(tap) * p.c_in + c));
        }
    }
    const ulong idx = (static_cast<ulong>(bih) * p.w_in + iw) * p.c_in + c;
    if (p.beta != 0.0f) {
        acc = fmaf(p.beta, bf16_to_f32(dx[idx]), acc);
    }
    dx[idx] = f32_to_bf16(acc);
}

// ---------------------------------------------------------------------------
// 3. Coalesced NHWC Deformable 3x3 Conv (offset `[B, H, W, 18]`)
// ---------------------------------------------------------------------------

TENSA_KERNEL vbf16_deform_im2col_nhwc_3x3(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* offset,
    bf16_t* col,
    Vbf16DeformParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (c >= p.c_in || ow >= p.w || boh >= p.batch * p.h) return;

    const uint b = boh / p.h;
    const uint oh = boh - b * p.h;
    const ulong pix = static_cast<ulong>(boh) * p.w + ow;
    const bf16_t* off_p = offset + pix * 18ull;
    const bf16_t* x_b = x + static_cast<ulong>(b) * p.h * p.w * p.c_in;
    bf16_t* col_row = col + pix * (9ull * p.c_in);
    const int ih_max = static_cast<int>(p.h);
    const int iw_max = static_cast<int>(p.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        const int kh_i = static_cast<int>(tap / 3u) - 1;
        const int kw_i = static_cast<int>(tap % 3u) - 1;
        const float dy = bf16_to_f32(__ldg(off_p + tap * 2u));
        const float dx_o = bf16_to_f32(__ldg(off_p + tap * 2u + 1u));
        const float py = static_cast<float>(static_cast<int>(oh) + kh_i) + dy;
        const float px = static_cast<float>(static_cast<int>(ow) + kw_i) + dx_o;
        float val = 0.0f;
        if (py > -1.0f && py < static_cast<float>(ih_max)
            && px > -1.0f && px < static_cast<float>(iw_max)) {
            const int y0 = static_cast<int>(floorf(py));
            const int x0 = static_cast<int>(floorf(px));
            const int y1 = y0 + 1;
            const int x1 = x0 + 1;
            const float ly = py - static_cast<float>(y0);
            const float lx = px - static_cast<float>(x0);
            const float hy = 1.0f - ly;
            const float hx = 1.0f - lx;
            if (y0 >= 0 && y0 < ih_max) {
                const ulong r0 = static_cast<ulong>(y0) * p.w;
                if (x0 >= 0 && x0 < iw_max) {
                    val = fmaf(hy * hx, bf16_to_f32(__ldg(x_b + (r0 + x0) * p.c_in + c)), val);
                }
                if (x1 >= 0 && x1 < iw_max) {
                    val = fmaf(hy * lx, bf16_to_f32(__ldg(x_b + (r0 + x1) * p.c_in + c)), val);
                }
            }
            if (y1 >= 0 && y1 < ih_max) {
                const ulong r1 = static_cast<ulong>(y1) * p.w;
                if (x0 >= 0 && x0 < iw_max) {
                    val = fmaf(ly * hx, bf16_to_f32(__ldg(x_b + (r1 + x0) * p.c_in + c)), val);
                }
                if (x1 >= 0 && x1 < iw_max) {
                    val = fmaf(ly * lx, bf16_to_f32(__ldg(x_b + (r1 + x1) * p.c_in + c)), val);
                }
            }
        }
        col_row[static_cast<ulong>(tap) * p.c_in + c] = f32_to_bf16(val);
    }
}

TENSA_KERNEL vbf16_deform_col2im_nhwc_3x3_dx(
    TENSA_GRID_PARAM,
    const bf16_t* dcol,
    const bf16_t* offset,
    float* dx_f32,
    Vbf16DeformParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (c >= p.c_in || ow >= p.w || boh >= p.batch * p.h) return;

    const uint b = boh / p.h;
    const uint oh = boh - b * p.h;
    const ulong pix = static_cast<ulong>(boh) * p.w + ow;
    const bf16_t* off_p = offset + pix * 18ull;
    const bf16_t* dcol_row = dcol + pix * (9ull * p.c_in);
    float* dx_b = dx_f32 + static_cast<ulong>(b) * p.h * p.w * p.c_in;
    const int ih_max = static_cast<int>(p.h);
    const int iw_max = static_cast<int>(p.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        const float g = bf16_to_f32(__ldg(dcol_row + static_cast<ulong>(tap) * p.c_in + c));
        if (g == 0.0f) continue;
        const int kh_i = static_cast<int>(tap / 3u) - 1;
        const int kw_i = static_cast<int>(tap % 3u) - 1;
        const float py = static_cast<float>(static_cast<int>(oh) + kh_i)
            + bf16_to_f32(__ldg(off_p + tap * 2u));
        const float px = static_cast<float>(static_cast<int>(ow) + kw_i)
            + bf16_to_f32(__ldg(off_p + tap * 2u + 1u));
        if (py <= -1.0f || py >= static_cast<float>(ih_max)
            || px <= -1.0f || px >= static_cast<float>(iw_max)) {
            continue;
        }
        const int y0 = static_cast<int>(floorf(py));
        const int x0 = static_cast<int>(floorf(px));
        const int y1 = y0 + 1;
        const int x1 = x0 + 1;
        const float ly = py - static_cast<float>(y0);
        const float lx = px - static_cast<float>(x0);
        const float hy = 1.0f - ly;
        const float hx = 1.0f - lx;
        if (y0 >= 0 && y0 < ih_max) {
            const ulong r0 = static_cast<ulong>(y0) * p.w;
            if (x0 >= 0 && x0 < iw_max) atomicAdd(dx_b + (r0 + x0) * p.c_in + c, g * hy * hx);
            if (x1 >= 0 && x1 < iw_max) atomicAdd(dx_b + (r0 + x1) * p.c_in + c, g * hy * lx);
        }
        if (y1 >= 0 && y1 < ih_max) {
            const ulong r1 = static_cast<ulong>(y1) * p.w;
            if (x0 >= 0 && x0 < iw_max) atomicAdd(dx_b + (r1 + x0) * p.c_in + c, g * ly * hx);
            if (x1 >= 0 && x1 < iw_max) atomicAdd(dx_b + (r1 + x1) * p.c_in + c, g * ly * lx);
        }
    }
}

// One warp per `(pix, tap)`: coalesced reduction across `c_in` -> writes `(d_dy, d_dx)`.
// Grid: `(9, w, batch * h)`, Block: `(32, 1, 1)`.
TENSA_KERNEL vbf16_deform_col2im_nhwc_3x3_offset(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* offset,
    const bf16_t* dcol,
    bf16_t* d_offset,
    Vbf16DeformParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tap = tgid.x;
    const uint ow = tgid.y;
    const uint boh = tgid.z;
    if (tap >= 9u || ow >= p.w || boh >= p.batch * p.h) return;

    const uint lane = thread_index_in_threadgroup();
    const uint b = boh / p.h;
    const uint oh = boh - b * p.h;
    const ulong pix = static_cast<ulong>(boh) * p.w + ow;
    const bf16_t* off_p = offset + pix * 18ull;
    const float off_y = bf16_to_f32(__ldg(off_p + tap * 2u));
    const float off_x = bf16_to_f32(__ldg(off_p + tap * 2u + 1u));
    const int kh_i = static_cast<int>(tap / 3u) - 1;
    const int kw_i = static_cast<int>(tap % 3u) - 1;
    const float py = static_cast<float>(static_cast<int>(oh) + kh_i) + off_y;
    const float px = static_cast<float>(static_cast<int>(ow) + kw_i) + off_x;
    const int ih_max = static_cast<int>(p.h);
    const int iw_max = static_cast<int>(p.w);

    float acc_y = 0.0f;
    float acc_x = 0.0f;
    if (py > -1.0f && py < static_cast<float>(ih_max)
        && px > -1.0f && px < static_cast<float>(iw_max)) {
        const int y0 = static_cast<int>(floorf(py));
        const int x0 = static_cast<int>(floorf(px));
        const int y1 = y0 + 1;
        const int x1 = x0 + 1;
        const float ly = py - static_cast<float>(y0);
        const float lx = px - static_cast<float>(x0);
        const float hy = 1.0f - ly;
        const float hx = 1.0f - lx;
        const bool y0_ok = (y0 >= 0 && y0 < ih_max);
        const bool y1_ok = (y1 >= 0 && y1 < ih_max);
        const bool x0_ok = (x0 >= 0 && x0 < iw_max);
        const bool x1_ok = (x1 >= 0 && x1 < iw_max);

        const bf16_t* x_b = x + static_cast<ulong>(b) * p.h * p.w * p.c_in;
        const bf16_t* dcol_t = dcol + pix * (9ull * p.c_in) + static_cast<ulong>(tap) * p.c_in;
        const ulong r00 = (static_cast<ulong>(max(y0, 0)) * p.w + static_cast<ulong>(max(x0, 0))) * p.c_in;
        const ulong r01 = (static_cast<ulong>(max(y0, 0)) * p.w + static_cast<ulong>(max(x1, 0))) * p.c_in;
        const ulong r10 = (static_cast<ulong>(max(y1, 0)) * p.w + static_cast<ulong>(max(x0, 0))) * p.c_in;
        const ulong r11 = (static_cast<ulong>(max(y1, 0)) * p.w + static_cast<ulong>(max(x1, 0))) * p.c_in;

        for (uint c = lane; c < p.c_in; c += 32u) {
            const float g = bf16_to_f32(__ldg(dcol_t + c));
            const float v00 = (y0_ok && x0_ok) ? bf16_to_f32(__ldg(x_b + r00 + c)) : 0.0f;
            const float v01 = (y0_ok && x1_ok) ? bf16_to_f32(__ldg(x_b + r01 + c)) : 0.0f;
            const float v10 = (y1_ok && x0_ok) ? bf16_to_f32(__ldg(x_b + r10 + c)) : 0.0f;
            const float v11 = (y1_ok && x1_ok) ? bf16_to_f32(__ldg(x_b + r11 + c)) : 0.0f;
            acc_y = fmaf(g, hx * (v10 - v00) + lx * (v11 - v01), acc_y);
            acc_x = fmaf(g, hy * (v01 - v00) + ly * (v11 - v10), acc_x);
        }
    }
    acc_y = simd_sum(acc_y);
    acc_x = simd_sum(acc_x);
    if (lane == 0u) {
        if (p.l1_scale != 0.0f) {
            acc_y += p.l1_scale * ((off_y > 0.0f) ? 1.0f : ((off_y < 0.0f) ? -1.0f : 0.0f));
            acc_x += p.l1_scale * ((off_x > 0.0f) ? 1.0f : ((off_x < 0.0f) ? -1.0f : 0.0f));
        }
        d_offset[pix * 18ull + tap * 2u] = f32_to_bf16(acc_y);
        d_offset[pix * 18ull + tap * 2u + 1u] = f32_to_bf16(acc_x);
    }
}

// ---------------------------------------------------------------------------
// 4. Vectorized Fused NHWC GroupNorm (+ Optional AddBias) + Activation (fwd & bwd, FP32 stats)
//    Coalesced `uint4` (8xBF16) / `uint2` (4xBF16) / `uint` (2xBF16) paths + SMEM affine cache!
//    Grid: `(num_groups, batch, 1)`, Block: `(256, 1, 1)`.
// ---------------------------------------------------------------------------

template <bool HAS_ADD_BIAS>
__device__ __forceinline__ void vbf16_group_norm_nhwc_fwd_impl(
    const bf16_t* x,
    const bf16_t* add_bias,
    const float* weight,
    const float* bias,
    bf16_t* y,
    float* mean_out,
    float* rstd_out,
    uint batch,
    uint channels,
    uint hw,
    uint num_groups,
    float eps,
    uint has_affine,
    uint act_mode,
    uint3 tgid
) {
    const uint g = tgid.x;
    const uint b = tgid.y;
    if (g >= num_groups || b >= batch) return;

    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint c_per_g = channels / num_groups;
    const uint c_base = g * c_per_g;
    const uint total = hw * c_per_g;
    const bf16_t* x_b = x + static_cast<ulong>(b) * hw * channels;
    bf16_t* y_b = y + static_cast<ulong>(b) * hw * channels;

    __shared__ float s_w[64];
    __shared__ float s_b[64];
    __shared__ float s_add[64];
    const bool use_smem_c = (c_per_g <= 64u);
    if (use_smem_c && tid < c_per_g) {
        const uint c = c_base + tid;
        s_w[tid] = (has_affine != 0u) ? __ldg(weight + c) : 1.0f;
        s_b[tid] = (has_affine != 0u) ? __ldg(bias + c) : 0.0f;
        if constexpr (HAS_ADD_BIAS) {
            s_add[tid] = bf16_to_f32(__ldg(add_bias + static_cast<ulong>(b) * channels + c));
        }
    }
    __syncthreads();

    const bool align16 = ((c_per_g & 7u) == 0u) && use_smem_c
        && ((reinterpret_cast<size_t>(x_b + c_base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(y_b + c_base) & 15u) == 0u);
    const bool align8 = !align16 && ((c_per_g & 3u) == 0u) && use_smem_c
        && ((reinterpret_cast<size_t>(x_b + c_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(y_b + c_base) & 7u) == 0u);
    const bool align4 = !align16 && !align8 && ((c_per_g & 1u) == 0u) && use_smem_c
        && ((reinterpret_cast<size_t>(x_b + c_base) & 3u) == 0u)
        && ((reinterpret_cast<size_t>(y_b + c_base) & 3u) == 0u);

    float sum = 0.0f;
    float sum_sq = 0.0f;
    if (align16) {
        const uint n_vec = c_per_g >> 3;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            const uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            const uint lc = vc << 3;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                x_b + static_cast<ulong>(pix) * channels + c_base + lc
            ));
            const uint words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                float v0 = bf16_to_f32(static_cast<ushort>(words[k] & 0xffffu));
                float v1 = bf16_to_f32(static_cast<ushort>(words[k] >> 16));
                if constexpr (HAS_ADD_BIAS) {
                    v0 += s_add[lc + k * 2u];
                    v1 += s_add[lc + k * 2u + 1u];
                }
                sum += v0 + v1;
                sum_sq = fmaf(v0, v0, fmaf(v1, v1, sum_sq));
            }
        }
    } else if (align8) {
        const uint n_vec = c_per_g >> 2;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 2;
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                x_b + static_cast<ulong>(pix) * channels + c_base + lc
            ));
            float v0 = bf16_to_f32(static_cast<ushort>(raw.x & 0xffffu));
            float v1 = bf16_to_f32(static_cast<ushort>(raw.x >> 16));
            float v2 = bf16_to_f32(static_cast<ushort>(raw.y & 0xffffu));
            float v3 = bf16_to_f32(static_cast<ushort>(raw.y >> 16));
            if constexpr (HAS_ADD_BIAS) {
                v0 += s_add[lc];
                v1 += s_add[lc + 1u];
                v2 += s_add[lc + 2u];
                v3 += s_add[lc + 3u];
            }
            sum += (v0 + v1) + (v2 + v3);
            sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sum_sq))));
        }
    } else if (align4) {
        const uint n_vec = c_per_g >> 1;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 1;
            const uint raw = __ldg(reinterpret_cast<const uint*>(
                x_b + static_cast<ulong>(pix) * channels + c_base + lc
            ));
            float v0 = bf16_to_f32(static_cast<ushort>(raw & 0xffffu));
            float v1 = bf16_to_f32(static_cast<ushort>(raw >> 16));
            if constexpr (HAS_ADD_BIAS) {
                v0 += s_add[lc];
                v1 += s_add[lc + 1u];
            }
            sum += v0 + v1;
            sum_sq = fmaf(v0, v0, fmaf(v1, v1, sum_sq));
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            const uint pix = idx / c_per_g;
            const uint lc = idx - pix * c_per_g;
            float v = bf16_to_f32(__ldg(x_b + static_cast<ulong>(pix) * channels + c_base + lc));
            if constexpr (HAS_ADD_BIAS) {
                v += bf16_to_f32(__ldg(add_bias + static_cast<ulong>(b) * channels + c_base + lc));
            }
            sum += v;
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if (lane == 0u) {
        s_sum[warp] = sum;
        s_sq[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0u) {
        float ws = (lane < 8u) ? s_sum[lane] : 0.0f;
        float wq = (lane < 8u) ? s_sq[lane] : 0.0f;
        ws = simd_sum(ws);
        wq = simd_sum(wq);
        if (lane == 0u) {
            const float inv = 1.0f / static_cast<float>(total);
            const float mean = ws * inv;
            const float var = fmaxf(wq * inv - mean * mean, 0.0f);
            const float rstd = rsqrtf(var + eps);
            s_sum[0] = mean;
            s_sq[0] = rstd;
            const ulong stat_idx = static_cast<ulong>(b) * num_groups + g;
            mean_out[stat_idx] = mean;
            rstd_out[stat_idx] = rstd;
        }
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float rstd = s_sq[0];

    if (align16) {
        const uint n_vec = c_per_g >> 3;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            const uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            const uint lc = vc << 3;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x_b + off));
            const uint words[4] = {raw.x, raw.y, raw.z, raw.w};
            uint out_w[4];
#pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint c0 = lc + k * 2u;
                const uint c1 = c0 + 1u;
                float v0 = bf16_to_f32(static_cast<ushort>(words[k] & 0xffffu));
                float v1 = bf16_to_f32(static_cast<ushort>(words[k] >> 16));
                if constexpr (HAS_ADD_BIAS) {
                    v0 += s_add[c0];
                    v1 += s_add[c1];
                }
                v0 = fmaf((v0 - mean) * rstd, s_w[c0], s_b[c0]);
                v1 = fmaf((v1 - mean) * rstd, s_w[c1], s_b[c1]);
                if (act_mode != 0u) {
                    v0 = vbf16_apply_act(v0, act_mode);
                    v1 = vbf16_apply_act(v1, act_mode);
                }
                out_w[k] = vbf16_pack2(v0, v1);
            }
            *reinterpret_cast<uint4*>(y_b + off) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    } else if (align8) {
        const uint n_vec = c_per_g >> 2;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 2;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_b + off));
            float v0 = bf16_to_f32(static_cast<ushort>(raw.x & 0xffffu));
            float v1 = bf16_to_f32(static_cast<ushort>(raw.x >> 16));
            float v2 = bf16_to_f32(static_cast<ushort>(raw.y & 0xffffu));
            float v3 = bf16_to_f32(static_cast<ushort>(raw.y >> 16));
            if constexpr (HAS_ADD_BIAS) {
                v0 += s_add[lc];
                v1 += s_add[lc + 1u];
                v2 += s_add[lc + 2u];
                v3 += s_add[lc + 3u];
            }
            v0 = fmaf((v0 - mean) * rstd, s_w[lc], s_b[lc]);
            v1 = fmaf((v1 - mean) * rstd, s_w[lc + 1u], s_b[lc + 1u]);
            v2 = fmaf((v2 - mean) * rstd, s_w[lc + 2u], s_b[lc + 2u]);
            v3 = fmaf((v3 - mean) * rstd, s_w[lc + 3u], s_b[lc + 3u]);
            if (act_mode != 0u) {
                v0 = vbf16_apply_act(v0, act_mode);
                v1 = vbf16_apply_act(v1, act_mode);
                v2 = vbf16_apply_act(v2, act_mode);
                v3 = vbf16_apply_act(v3, act_mode);
            }
            *reinterpret_cast<uint2*>(y_b + off) = make_uint2(vbf16_pack2(v0, v1), vbf16_pack2(v2, v3));
        }
    } else if (align4) {
        const uint n_vec = c_per_g >> 1;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 1;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint raw = __ldg(reinterpret_cast<const uint*>(x_b + off));
            float v0 = bf16_to_f32(static_cast<ushort>(raw & 0xffffu));
            float v1 = bf16_to_f32(static_cast<ushort>(raw >> 16));
            if constexpr (HAS_ADD_BIAS) {
                v0 += s_add[lc];
                v1 += s_add[lc + 1u];
            }
            v0 = fmaf((v0 - mean) * rstd, s_w[lc], s_b[lc]);
            v1 = fmaf((v1 - mean) * rstd, s_w[lc + 1u], s_b[lc + 1u]);
            if (act_mode != 0u) {
                v0 = vbf16_apply_act(v0, act_mode);
                v1 = vbf16_apply_act(v1, act_mode);
            }
            *reinterpret_cast<uint*>(y_b + off) = vbf16_pack2(v0, v1);
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            const uint pix = idx / c_per_g;
            const uint lc = idx - pix * c_per_g;
            const uint c = c_base + lc;
            const ulong off = static_cast<ulong>(pix) * channels + c;
            float xv = bf16_to_f32(__ldg(x_b + off));
            if constexpr (HAS_ADD_BIAS) {
                xv += bf16_to_f32(__ldg(add_bias + static_cast<ulong>(b) * channels + c));
            }
            float v = (xv - mean) * rstd;
            if (has_affine != 0u) {
                v = fmaf(v, __ldg(weight + c), __ldg(bias + c));
            }
            v = vbf16_apply_act(v, act_mode);
            y_b[off] = f32_to_bf16(v);
        }
    }
}

template <bool HAS_ADD_BIAS>
__device__ __forceinline__ void vbf16_group_norm_nhwc_bwd_impl(
    const bf16_t* x,
    const bf16_t* add_bias,
    const bf16_t* dy,
    const float* mean_in,
    const float* rstd_in,
    const float* weight,
    const float* bias,
    bf16_t* dx,
    bf16_t* d_add_bias,
    uint batch,
    uint channels,
    uint hw,
    uint num_groups,
    uint has_affine,
    uint act_mode,
    float beta_x,
    float beta_p,
    uint3 tgid
) {
    const uint g = tgid.x;
    const uint b = tgid.y;
    if (g >= num_groups || b >= batch) return;

    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint c_per_g = channels / num_groups;
    const uint c_base = g * c_per_g;
    const uint total = hw * c_per_g;
    const ulong stat_idx = static_cast<ulong>(b) * num_groups + g;
    const float mean = __ldg(mean_in + stat_idx);
    const float rstd = __ldg(rstd_in + stat_idx);
    const bf16_t* x_b = x + static_cast<ulong>(b) * hw * channels;
    const bf16_t* dy_b = dy + static_cast<ulong>(b) * hw * channels;
    bf16_t* dx_b = dx + static_cast<ulong>(b) * hw * channels;

    __shared__ float s_w[64];
    __shared__ float s_b[64];
    __shared__ float s_add[64];
    __shared__ float s_dadd[64];
    const bool use_smem_c = (c_per_g <= 64u);
    if (use_smem_c && tid < c_per_g) {
        const uint c = c_base + tid;
        s_w[tid] = (has_affine != 0u) ? __ldg(weight + c) : 1.0f;
        s_b[tid] = (has_affine != 0u) ? __ldg(bias + c) : 0.0f;
        if constexpr (HAS_ADD_BIAS) {
            s_add[tid] = bf16_to_f32(__ldg(add_bias + static_cast<ulong>(b) * channels + c));
            s_dadd[tid] = 0.0f;
        }
    }
    __syncthreads();

    const bool align16 = ((c_per_g & 7u) == 0u) && use_smem_c
        && ((reinterpret_cast<size_t>(x_b + c_base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dy_b + c_base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dx_b + c_base) & 15u) == 0u);
    const bool align8 = !align16 && ((c_per_g & 3u) == 0u) && use_smem_c
        && ((reinterpret_cast<size_t>(x_b + c_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dy_b + c_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dx_b + c_base) & 7u) == 0u);
    const bool align4 = !align16 && !align8 && ((c_per_g & 1u) == 0u) && use_smem_c
        && ((reinterpret_cast<size_t>(x_b + c_base) & 3u) == 0u)
        && ((reinterpret_cast<size_t>(dy_b + c_base) & 3u) == 0u)
        && ((reinterpret_cast<size_t>(dx_b + c_base) & 3u) == 0u);

    auto calc_gw = [&](float xv, float dyv, uint lc, float& x_hat_out) -> float {
        if constexpr (HAS_ADD_BIAS) {
            xv += s_add[lc];
        }
        const float xh = (xv - mean) * rstd;
        x_hat_out = xh;
        const float w = s_w[lc];
        float gv = dyv;
        if (act_mode != 0u) {
            gv *= vbf16_act_deriv(fmaf(xh, w, s_b[lc]), act_mode);
        }
        return gv * w;
    };

    float d1 = 0.0f;
    float d2 = 0.0f;
    if (align16) {
        const uint n_vec = c_per_g >> 3;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            const uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            const uint lc = vc << 3;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x_b + off));
            const uint4 dr = __ldg(reinterpret_cast<const uint4*>(dy_b + off));
            const uint xw[4] = {xr.x, xr.y, xr.z, xr.w};
            const uint dw[4] = {dr.x, dr.y, dr.z, dr.w};
#pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                float xh0, xh1;
                const float gw0 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] & 0xffffu)),
                    bf16_to_f32(static_cast<ushort>(dw[k] & 0xffffu)),
                    lc + k * 2u, xh0
                );
                const float gw1 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] >> 16)),
                    bf16_to_f32(static_cast<ushort>(dw[k] >> 16)),
                    lc + k * 2u + 1u, xh1
                );
                d1 += gw0 + gw1;
                d2 = fmaf(gw0, xh0, fmaf(gw1, xh1, d2));
            }
        }
    } else if (align8) {
        const uint n_vec = c_per_g >> 2;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 2;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint2 xr = __ldg(reinterpret_cast<const uint2*>(x_b + off));
            const uint2 dr = __ldg(reinterpret_cast<const uint2*>(dy_b + off));
            const uint xw[2] = {xr.x, xr.y};
            const uint dw[2] = {dr.x, dr.y};
#pragma unroll
            for (uint k = 0u; k < 2u; ++k) {
                float xh0, xh1;
                const float gw0 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] & 0xffffu)),
                    bf16_to_f32(static_cast<ushort>(dw[k] & 0xffffu)),
                    lc + k * 2u, xh0
                );
                const float gw1 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] >> 16)),
                    bf16_to_f32(static_cast<ushort>(dw[k] >> 16)),
                    lc + k * 2u + 1u, xh1
                );
                d1 += gw0 + gw1;
                d2 = fmaf(gw0, xh0, fmaf(gw1, xh1, d2));
            }
        }
    } else if (align4) {
        const uint n_vec = c_per_g >> 1;
        const uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 1;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint xr = __ldg(reinterpret_cast<const uint*>(x_b + off));
            const uint dr = __ldg(reinterpret_cast<const uint*>(dy_b + off));
            float xh0, xh1;
            const float gw0 = calc_gw(
                bf16_to_f32(static_cast<ushort>(xr & 0xffffu)),
                bf16_to_f32(static_cast<ushort>(dr & 0xffffu)),
                lc, xh0
            );
            const float gw1 = calc_gw(
                bf16_to_f32(static_cast<ushort>(xr >> 16)),
                bf16_to_f32(static_cast<ushort>(dr >> 16)),
                lc + 1u, xh1
            );
            d1 += gw0 + gw1;
            d2 = fmaf(gw0, xh0, fmaf(gw1, xh1, d2));
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            const uint pix = idx / c_per_g;
            const uint lc = idx - pix * c_per_g;
            const uint c = c_base + lc;
            const ulong off = static_cast<ulong>(pix) * channels + c;
            float xv = bf16_to_f32(__ldg(x_b + off));
            if constexpr (HAS_ADD_BIAS) {
                xv += bf16_to_f32(__ldg(add_bias + static_cast<ulong>(b) * channels + c));
            }
            const float x_hat = (xv - mean) * rstd;
            const float w = (has_affine != 0u) ? __ldg(weight + c) : 1.0f;
            float g_val = bf16_to_f32(__ldg(dy_b + off));
            if (act_mode != 0u) {
                const float bv = (has_affine != 0u) ? __ldg(bias + c) : 0.0f;
                g_val *= vbf16_act_deriv(fmaf(x_hat, w, bv), act_mode);
            }
            const float gw = g_val * w;
            d1 += gw;
            d2 = fmaf(gw, x_hat, d2);
        }
    }
    d1 = simd_sum(d1);
    d2 = simd_sum(d2);

    __shared__ float s1[8];
    __shared__ float s2[8];
    if (lane == 0u) {
        s1[warp] = d1;
        s2[warp] = d2;
    }
    __syncthreads();
    if (warp == 0u) {
        float w1 = (lane < 8u) ? s1[lane] : 0.0f;
        float w2 = (lane < 8u) ? s2[lane] : 0.0f;
        w1 = simd_sum(w1);
        w2 = simd_sum(w2);
        if (lane == 0u) {
            const float inv = 1.0f / static_cast<float>(total);
            s1[0] = w1 * inv;
            s2[0] = w2 * inv;
        }
    }
    __syncthreads();
    const float m_d1 = s1[0];
    const float m_d2 = s2[0];

    if (align16) {
        const uint n_vec = c_per_g >> 3;
        const uint tot_v = hw * n_vec;
        float dadd_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            const uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            const uint lc = vc << 3;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x_b + off));
            const uint4 dr = __ldg(reinterpret_cast<const uint4*>(dy_b + off));
            const uint4 old_dx = (beta_x != 0.0f) ? (*reinterpret_cast<const uint4*>(dx_b + off))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint xw[4] = {xr.x, xr.y, xr.z, xr.w};
            const uint dw[4] = {dr.x, dr.y, dr.z, dr.w};
            const uint ow[4] = {old_dx.x, old_dx.y, old_dx.z, old_dx.w};
            uint out_w[4];
#pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                float xh0, xh1;
                const float gw0 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] & 0xffffu)),
                    bf16_to_f32(static_cast<ushort>(dw[k] & 0xffffu)),
                    lc + k * 2u, xh0
                );
                const float gw1 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] >> 16)),
                    bf16_to_f32(static_cast<ushort>(dw[k] >> 16)),
                    lc + k * 2u + 1u, xh1
                );
                float g0 = rstd * (gw0 - m_d1 - xh0 * m_d2);
                float g1 = rstd * (gw1 - m_d1 - xh1 * m_d2);
                if constexpr (HAS_ADD_BIAS) {
                    if (n_vec <= 2u) {
                        dadd_reg[k * 2u] += g0;
                        dadd_reg[k * 2u + 1u] += g1;
                    } else {
                        atomicAdd(&s_dadd[lc + k * 2u], g0);
                        atomicAdd(&s_dadd[lc + k * 2u + 1u], g1);
                    }
                }
                if (beta_x != 0.0f) {
                    g0 = fmaf(beta_x, bf16_to_f32(static_cast<ushort>(ow[k] & 0xffffu)), g0);
                    g1 = fmaf(beta_x, bf16_to_f32(static_cast<ushort>(ow[k] >> 16)), g1);
                }
                out_w[k] = vbf16_pack2(g0, g1);
            }
            *reinterpret_cast<uint4*>(dx_b + off) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
        if constexpr (HAS_ADD_BIAS) {
            if (n_vec == 1u) {
#pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    const float ws = simd_sum(dadd_reg[k]);
                    if (lane == 0u) atomicAdd(&s_dadd[k], ws);
                }
            } else if (n_vec == 2u) {
                const uint vc = tid & 1u;
#pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    float ws = dadd_reg[k];
                    ws += __shfl_xor_sync(TENSA_FULL_MASK, ws, 2);
                    ws += __shfl_xor_sync(TENSA_FULL_MASK, ws, 4);
                    ws += __shfl_xor_sync(TENSA_FULL_MASK, ws, 8);
                    ws += __shfl_xor_sync(TENSA_FULL_MASK, ws, 16);
                    if (lane < 2u) atomicAdd(&s_dadd[vc * 8u + k], ws);
                }
            }
        }
    } else if (align8) {
        const uint n_vec = c_per_g >> 2;
        const uint tot_v = hw * n_vec;
        float dadd_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 2;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint2 xr = __ldg(reinterpret_cast<const uint2*>(x_b + off));
            const uint2 dr = __ldg(reinterpret_cast<const uint2*>(dy_b + off));
            const uint2 old_dx = (beta_x != 0.0f) ? (*reinterpret_cast<const uint2*>(dx_b + off))
                : make_uint2(0u, 0u);
            const uint xw[2] = {xr.x, xr.y};
            const uint dw[2] = {dr.x, dr.y};
            const uint ow[2] = {old_dx.x, old_dx.y};
            uint out_w[2];
#pragma unroll
            for (uint k = 0u; k < 2u; ++k) {
                float xh0, xh1;
                const float gw0 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] & 0xffffu)),
                    bf16_to_f32(static_cast<ushort>(dw[k] & 0xffffu)),
                    lc + k * 2u, xh0
                );
                const float gw1 = calc_gw(
                    bf16_to_f32(static_cast<ushort>(xw[k] >> 16)),
                    bf16_to_f32(static_cast<ushort>(dw[k] >> 16)),
                    lc + k * 2u + 1u, xh1
                );
                float g0 = rstd * (gw0 - m_d1 - xh0 * m_d2);
                float g1 = rstd * (gw1 - m_d1 - xh1 * m_d2);
                if constexpr (HAS_ADD_BIAS) {
                    if (n_vec == 1u) {
                        dadd_reg[k * 2u] += g0;
                        dadd_reg[k * 2u + 1u] += g1;
                    } else {
                        atomicAdd(&s_dadd[lc + k * 2u], g0);
                        atomicAdd(&s_dadd[lc + k * 2u + 1u], g1);
                    }
                }
                if (beta_x != 0.0f) {
                    g0 = fmaf(beta_x, bf16_to_f32(static_cast<ushort>(ow[k] & 0xffffu)), g0);
                    g1 = fmaf(beta_x, bf16_to_f32(static_cast<ushort>(ow[k] >> 16)), g1);
                }
                out_w[k] = vbf16_pack2(g0, g1);
            }
            *reinterpret_cast<uint2*>(dx_b + off) = make_uint2(out_w[0], out_w[1]);
        }
        if constexpr (HAS_ADD_BIAS) {
            if (n_vec == 1u) {
#pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const float ws = simd_sum(dadd_reg[k]);
                    if (lane == 0u) atomicAdd(&s_dadd[k], ws);
                }
            }
        }
    } else if (align4) {
        const uint n_vec = c_per_g >> 1;
        const uint tot_v = hw * n_vec;
        float dadd_reg[2] = {0.0f, 0.0f};
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            const uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            const uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            const uint lc = vc << 1;
            const ulong off = static_cast<ulong>(pix) * channels + c_base + lc;
            const uint xr = __ldg(reinterpret_cast<const uint*>(x_b + off));
            const uint dr = __ldg(reinterpret_cast<const uint*>(dy_b + off));
            const uint ow = (beta_x != 0.0f) ? (*reinterpret_cast<const uint*>(dx_b + off)) : 0u;
            float xh0, xh1;
            const float gw0 = calc_gw(
                bf16_to_f32(static_cast<ushort>(xr & 0xffffu)),
                bf16_to_f32(static_cast<ushort>(dr & 0xffffu)),
                lc, xh0
            );
            const float gw1 = calc_gw(
                bf16_to_f32(static_cast<ushort>(xr >> 16)),
                bf16_to_f32(static_cast<ushort>(dr >> 16)),
                lc + 1u, xh1
            );
            float g0 = rstd * (gw0 - m_d1 - xh0 * m_d2);
            float g1 = rstd * (gw1 - m_d1 - xh1 * m_d2);
            if constexpr (HAS_ADD_BIAS) {
                if (n_vec == 1u) {
                    dadd_reg[0] += g0;
                    dadd_reg[1] += g1;
                } else {
                    atomicAdd(&s_dadd[lc], g0);
                    atomicAdd(&s_dadd[lc + 1u], g1);
                }
            }
            if (beta_x != 0.0f) {
                g0 = fmaf(beta_x, bf16_to_f32(static_cast<ushort>(ow & 0xffffu)), g0);
                g1 = fmaf(beta_x, bf16_to_f32(static_cast<ushort>(ow >> 16)), g1);
            }
            *reinterpret_cast<uint*>(dx_b + off) = vbf16_pack2(g0, g1);
        }
        if constexpr (HAS_ADD_BIAS) {
            if (n_vec == 1u) {
                const float w0 = simd_sum(dadd_reg[0]);
                const float w1 = simd_sum(dadd_reg[1]);
                if (lane == 0u) {
                    atomicAdd(&s_dadd[0], w0);
                    atomicAdd(&s_dadd[1], w1);
                }
            }
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            const uint pix = idx / c_per_g;
            const uint lc = idx - pix * c_per_g;
            const uint c = c_base + lc;
            const ulong off = static_cast<ulong>(pix) * channels + c;
            float xv = bf16_to_f32(__ldg(x_b + off));
            if constexpr (HAS_ADD_BIAS) {
                xv += bf16_to_f32(__ldg(add_bias + static_cast<ulong>(b) * channels + c));
            }
            const float x_hat = (xv - mean) * rstd;
            const float w = (has_affine != 0u) ? __ldg(weight + c) : 1.0f;
            float g_val = bf16_to_f32(__ldg(dy_b + off));
            if (act_mode != 0u) {
                const float bv = (has_affine != 0u) ? __ldg(bias + c) : 0.0f;
                g_val *= vbf16_act_deriv(fmaf(x_hat, w, bv), act_mode);
            }
            float grad = rstd * (g_val * w - m_d1 - x_hat * m_d2);
            if constexpr (HAS_ADD_BIAS) {
                if (use_smem_c) {
                    atomicAdd(&s_dadd[lc], grad);
                }
            }
            if (beta_x != 0.0f) {
                grad = fmaf(beta_x, bf16_to_f32(dx_b[off]), grad);
            }
            dx_b[off] = f32_to_bf16(grad);
        }
    }

    if constexpr (HAS_ADD_BIAS) {
        __syncthreads();
        if (use_smem_c && tid < c_per_g) {
            const ulong po = static_cast<ulong>(b) * channels + c_base + tid;
            float val = s_dadd[tid];
            if (beta_p != 0.0f) {
                val = fmaf(beta_p, bf16_to_f32(d_add_bias[po]), val);
            }
            d_add_bias[po] = f32_to_bf16(val);
        }
    }
}

TENSA_KERNEL vbf16_group_norm_nhwc_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* weight,
    const float* bias,
    bf16_t* y,
    float* mean_out,
    float* rstd_out,
    Vbf16GroupNormParams p
) {
    vbf16_group_norm_nhwc_fwd_impl<false>(
        x, nullptr, weight, bias, y, mean_out, rstd_out,
        p.batch, p.channels, p.hw, p.num_groups, p.eps, p.has_affine, p.act_mode,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL vbf16_group_norm_nhwc_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* dy,
    const float* mean_in,
    const float* rstd_in,
    const float* weight,
    const float* bias,
    bf16_t* dx,
    Vbf16GroupNormParams p
) {
    vbf16_group_norm_nhwc_bwd_impl<false>(
        x, nullptr, dy, mean_in, rstd_in, weight, bias, dx, nullptr,
        p.batch, p.channels, p.hw, p.num_groups, p.has_affine, p.act_mode,
        p.beta, 0.0f, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL vbf16_group_norm_add_bias_nhwc_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* add_bias,
    const float* weight,
    const float* bias,
    bf16_t* y,
    float* mean_out,
    float* rstd_out,
    Vbf16GroupNormAddBiasParams p
) {
    vbf16_group_norm_nhwc_fwd_impl<true>(
        x, add_bias, weight, bias, y, mean_out, rstd_out,
        p.batch, p.channels, p.hw, p.num_groups, p.eps, p.has_affine, p.act_mode,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL vbf16_group_norm_add_bias_nhwc_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* add_bias,
    const bf16_t* dy,
    const float* mean_in,
    const float* rstd_in,
    const float* weight,
    const float* bias,
    bf16_t* dx,
    bf16_t* d_add_bias,
    Vbf16GroupNormAddBiasParams p
) {
    vbf16_group_norm_nhwc_bwd_impl<true>(
        x, add_bias, dy, mean_in, rstd_in, weight, bias, dx, d_add_bias,
        p.batch, p.channels, p.hw, p.num_groups, p.has_affine, p.act_mode,
        p.beta_x, p.beta_p, threadgroup_position_in_grid()
    );
}

// ---------------------------------------------------------------------------
// 5. Native BF16 LayerNorm (fwd & bwd, FP32 stats) + Single-Warp `uint4` Fast Path
// ---------------------------------------------------------------------------

// Single-warp (32-thread) register-cached `uint4` LayerNorm forward for `cols % 8 == 0 && cols <= 1024`.
// Reads `x` from HBM3 ONCE (zero SMEM, zero __syncthreads()!).
// Grid: `(rows, 1, 1)`, Block: `(32, 1, 1)`.
TENSA_KERNEL vbf16_layernorm_fwd_warp_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* weight,
    const float* bias,
    bf16_t* y,
    float* mean_out,
    float* rstd_out,
    Vbf16LayerNormParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    if (row >= p.rows) return;
    const uint lane = thread_index_in_threadgroup();
    const uint n_vec = p.cols >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<ulong>(row) * p.cols);
    uint4* yr = reinterpret_cast<uint4*>(y + static_cast<ulong>(row) * p.cols);

    // Up to 4 uint4 vectors per lane (= 4 * 32 * 8 = 1024 cols) cached in registers!
    float vals[4][8];
    uint n_iters = 0u;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint v = lane; v < n_vec; v += 32u) {
        const uint4 raw = __ldg(xr + v);
        const uint w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float a = bf16_to_f32(static_cast<ushort>(w[k] & 0xffffu));
            const float b = bf16_to_f32(static_cast<ushort>(w[k] >> 16));
            vals[n_iters][k * 2u] = a;
            vals[n_iters][k * 2u + 1u] = b;
            sum += a + b;
            sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
        }
        ++n_iters;
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);
    const float inv = 1.0f / static_cast<float>(p.cols);
    const float mean = sum * inv;
    const float var = fmaxf(sum_sq * inv - mean * mean, 0.0f);
    const float rstd = rsqrtf(var + p.eps);
    if (lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    uint it = 0u;
    for (uint v = lane; v < n_vec; v += 32u) {
        const uint c0 = v << 3;
        uint out_w[4];
#pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float a = (vals[it][k * 2u] - mean) * rstd;
            float b = (vals[it][k * 2u + 1u] - mean) * rstd;
            if (p.has_affine != 0u) {
                a = fmaf(a, __ldg(weight + c0 + k * 2u), __ldg(bias + c0 + k * 2u));
                b = fmaf(b, __ldg(weight + c0 + k * 2u + 1u), __ldg(bias + c0 + k * 2u + 1u));
            }
            out_w[k] = vbf16_pack2(a, b);
        }
        yr[v] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        ++it;
    }
}

// Single-warp (32-thread) register-cached `uint4` LayerNorm backward for `cols % 8 == 0 && cols <= 1024`.
// Reads `x` & `dy` from HBM3 ONCE (zero SMEM, zero __syncthreads()!).
// Grid: `(rows, 1, 1)`, Block: `(32, 1, 1)`.
TENSA_KERNEL vbf16_layernorm_bwd_warp_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* dy,
    const float* mean_in,
    const float* rstd_in,
    const float* weight,
    bf16_t* dx,
    Vbf16LayerNormParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    if (row >= p.rows) return;
    const uint lane = thread_index_in_threadgroup();
    const uint n_vec = p.cols >> 3;
    const float mean = __ldg(mean_in + row);
    const float rstd = __ldg(rstd_in + row);
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<ulong>(row) * p.cols);
    const uint4* dyr = reinterpret_cast<const uint4*>(dy + static_cast<ulong>(row) * p.cols);
    uint4* dxr = reinterpret_cast<uint4*>(dx + static_cast<ulong>(row) * p.cols);

    float xhat_r[4][8];
    float gw_r[4][8];
    uint n_iters = 0u;
    float d1 = 0.0f;
    float d2 = 0.0f;
    for (uint v = lane; v < n_vec; v += 32u) {
        const uint c0 = v << 3;
        const uint4 xv = __ldg(xr + v);
        const uint4 dv = __ldg(dyr + v);
        const uint xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint dw[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float xh0 = (bf16_to_f32(static_cast<ushort>(xw[k] & 0xffffu)) - mean) * rstd;
            const float xh1 = (bf16_to_f32(static_cast<ushort>(xw[k] >> 16)) - mean) * rstd;
            const float w0 = (p.has_affine != 0u) ? __ldg(weight + c0 + k * 2u) : 1.0f;
            const float w1 = (p.has_affine != 0u) ? __ldg(weight + c0 + k * 2u + 1u) : 1.0f;
            const float gw0 = bf16_to_f32(static_cast<ushort>(dw[k] & 0xffffu)) * w0;
            const float gw1 = bf16_to_f32(static_cast<ushort>(dw[k] >> 16)) * w1;
            xhat_r[n_iters][k * 2u] = xh0;
            xhat_r[n_iters][k * 2u + 1u] = xh1;
            gw_r[n_iters][k * 2u] = gw0;
            gw_r[n_iters][k * 2u + 1u] = gw1;
            d1 += gw0 + gw1;
            d2 = fmaf(gw0, xh0, fmaf(gw1, xh1, d2));
        }
        ++n_iters;
    }
    const float inv = 1.0f / static_cast<float>(p.cols);
    const float m1 = simd_sum(d1) * inv;
    const float m2 = simd_sum(d2) * inv;

    uint it = 0u;
    for (uint v = lane; v < n_vec; v += 32u) {
        const uint4 old_dx = (p.beta != 0.0f) ? dxr[v] : make_uint4(0u, 0u, 0u, 0u);
        const uint ow[4] = {old_dx.x, old_dx.y, old_dx.z, old_dx.w};
        uint out_w[4];
#pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float g0 = rstd * (gw_r[it][k * 2u] - m1 - xhat_r[it][k * 2u] * m2);
            float g1 = rstd * (gw_r[it][k * 2u + 1u] - m1 - xhat_r[it][k * 2u + 1u] * m2);
            if (p.beta != 0.0f) {
                g0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(ow[k] & 0xffffu)), g0);
                g1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(ow[k] >> 16)), g1);
            }
            out_w[k] = vbf16_pack2(g0, g1);
        }
        dxr[v] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        ++it;
    }
}

TENSA_KERNEL vbf16_layernorm_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* weight,
    const float* bias,
    bf16_t* y,
    float* mean_out,
    float* rstd_out,
    Vbf16LayerNormParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    if (row >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const bf16_t* xr = x + static_cast<ulong>(row) * p.cols;
    bf16_t* yr = y + static_cast<ulong>(row) * p.cols;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        const float v = bf16_to_f32(__ldg(xr + c));
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if (lane == 0u) {
        s_sum[warp] = sum;
        s_sq[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0u) {
        float ws = (lane < 8u) ? s_sum[lane] : 0.0f;
        float wq = (lane < 8u) ? s_sq[lane] : 0.0f;
        ws = simd_sum(ws);
        wq = simd_sum(wq);
        if (lane == 0u) {
            const float inv = 1.0f / static_cast<float>(p.cols);
            const float mean = ws * inv;
            const float var = fmaxf(wq * inv - mean * mean, 0.0f);
            const float rstd = rsqrtf(var + p.eps);
            s_sum[0] = mean;
            s_sq[0] = rstd;
            mean_out[row] = mean;
            rstd_out[row] = rstd;
        }
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float rstd = s_sq[0];
    for (uint c = tid; c < p.cols; c += 256u) {
        float v = (bf16_to_f32(__ldg(xr + c)) - mean) * rstd;
        if (p.has_affine != 0u) {
            v = fmaf(v, __ldg(weight + c), __ldg(bias + c));
        }
        yr[c] = f32_to_bf16(v);
    }
}

TENSA_KERNEL vbf16_layernorm_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* dy,
    const float* mean_in,
    const float* rstd_in,
    const float* weight,
    bf16_t* dx,
    Vbf16LayerNormParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    if (row >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const float mean = __ldg(mean_in + row);
    const float rstd = __ldg(rstd_in + row);
    const bf16_t* xr = x + static_cast<ulong>(row) * p.cols;
    const bf16_t* dyr = dy + static_cast<ulong>(row) * p.cols;
    bf16_t* dxr = dx + static_cast<ulong>(row) * p.cols;

    float d1 = 0.0f;
    float d2 = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        const float x_hat = (bf16_to_f32(__ldg(xr + c)) - mean) * rstd;
        const float w = (p.has_affine != 0u) ? __ldg(weight + c) : 1.0f;
        const float gw = bf16_to_f32(__ldg(dyr + c)) * w;
        d1 += gw;
        d2 = fmaf(gw, x_hat, d2);
    }
    d1 = simd_sum(d1);
    d2 = simd_sum(d2);
    __shared__ float s1[8];
    __shared__ float s2[8];
    if (lane == 0u) {
        s1[warp] = d1;
        s2[warp] = d2;
    }
    __syncthreads();
    if (warp == 0u) {
        float w1 = (lane < 8u) ? s1[lane] : 0.0f;
        float w2 = (lane < 8u) ? s2[lane] : 0.0f;
        w1 = simd_sum(w1);
        w2 = simd_sum(w2);
        if (lane == 0u) {
            const float inv = 1.0f / static_cast<float>(p.cols);
            s1[0] = w1 * inv;
            s2[0] = w2 * inv;
        }
    }
    __syncthreads();
    const float m1 = s1[0];
    const float m2 = s2[0];
    for (uint c = tid; c < p.cols; c += 256u) {
        const float x_hat = (bf16_to_f32(__ldg(xr + c)) - mean) * rstd;
        const float w = (p.has_affine != 0u) ? __ldg(weight + c) : 1.0f;
        float grad = rstd * (bf16_to_f32(__ldg(dyr + c)) * w - m1 - x_hat * m2);
        if (p.beta != 0.0f) {
            grad = fmaf(p.beta, bf16_to_f32(dxr[c]), grad);
        }
        dxr[c] = f32_to_bf16(grad);
    }
}

// ---------------------------------------------------------------------------
// 6. Native BF16 Elementwise, Spatial NHWC, Timestep & Loss Kernels
// ---------------------------------------------------------------------------

TENSA_KERNEL vbf16_act_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    Vbf16ActParams p
) {
    const uint idx = thread_position_in_grid().x;
    if (idx >= p.count) return;
    y[idx] = f32_to_bf16(vbf16_apply_act(bf16_to_f32(__ldg(x + idx)), p.act_mode));
}

TENSA_KERNEL vbf16_act_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* dy,
    bf16_t* dx,
    Vbf16ActParams p
) {
    const uint idx = thread_position_in_grid().x;
    if (idx >= p.count) return;
    float g = bf16_to_f32(__ldg(dy + idx)) * vbf16_act_deriv(bf16_to_f32(__ldg(x + idx)), p.act_mode);
    if (p.beta != 0.0f) {
        g = fmaf(p.beta, bf16_to_f32(dx[idx]), g);
    }
    dx[idx] = f32_to_bf16(g);
}

TENSA_KERNEL vbf16_geglu_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    Vbf16GeGluParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint row = gid.y;
    if (c >= p.half_dim || row >= p.rows) return;
    const ulong in_off = static_cast<ulong>(row) * (2u * p.half_dim);
    const float v = bf16_to_f32(__ldg(x + in_off + c));
    const float g = bf16_to_f32(__ldg(x + in_off + p.half_dim + c));
    y[static_cast<ulong>(row) * p.half_dim + c] = f32_to_bf16(v * tensa_gelu_exact_f32(g));
}

TENSA_KERNEL vbf16_geglu_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* dy,
    bf16_t* dx,
    Vbf16GeGluParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint row = gid.y;
    if (c >= p.half_dim || row >= p.rows) return;
    const ulong in_off = static_cast<ulong>(row) * (2u * p.half_dim);
    const float v = bf16_to_f32(__ldg(x + in_off + c));
    const float g = bf16_to_f32(__ldg(x + in_off + p.half_dim + c));
    const float dout = bf16_to_f32(__ldg(dy + static_cast<ulong>(row) * p.half_dim + c));
    constexpr float INV_SQRT_2 = 0.7071067811865475f;
    constexpr float INV_SQRT_2PI = 0.3989422804014327f;
    const float cdf = 0.5f * (1.0f + erff(g * INV_SQRT_2));
    const float pdf = INV_SQRT_2PI * expf(-0.5f * g * g);
    const float gelu = g * cdf;
    const float dgelu = cdf + g * pdf;
    dx[in_off + c] = f32_to_bf16(dout * gelu);
    dx[in_off + p.half_dim + c] = f32_to_bf16(dout * v * dgelu);
}

TENSA_KERNEL vbf16_geglu_fwd_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    Vbf16GeGluParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_v = p.half_dim >> 3;
    const uint cv = gid.x;
    const uint row = gid.y;
    if (cv >= half_v || row >= p.rows) return;
    const ulong in_off = static_cast<ulong>(row) * (2u * p.half_dim);
    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(x + in_off) + cv);
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(x + in_off + p.half_dim) + cv);
    const uint vw[4] = {vv.x, vv.y, vv.z, vv.w};
    const uint gw[4] = {gv.x, gv.y, gv.z, gv.w};
    uint ow[4];
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const float v0 = bf16_to_f32(static_cast<ushort>(vw[k] & 0xffffu));
        const float v1 = bf16_to_f32(static_cast<ushort>(vw[k] >> 16));
        const float g0 = bf16_to_f32(static_cast<ushort>(gw[k] & 0xffffu));
        const float g1 = bf16_to_f32(static_cast<ushort>(gw[k] >> 16));
        ow[k] = vbf16_pack2(v0 * tensa_gelu_exact_f32(g0), v1 * tensa_gelu_exact_f32(g1));
    }
    reinterpret_cast<uint4*>(y + static_cast<ulong>(row) * p.half_dim)[cv] =
        make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

TENSA_KERNEL vbf16_geglu_bwd_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* dy,
    bf16_t* dx,
    Vbf16GeGluParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_v = p.half_dim >> 3;
    const uint cv = gid.x;
    const uint row = gid.y;
    if (cv >= half_v || row >= p.rows) return;
    const ulong in_off = static_cast<ulong>(row) * (2u * p.half_dim);
    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(x + in_off) + cv);
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(x + in_off + p.half_dim) + cv);
    const uint4 dv = __ldg(reinterpret_cast<const uint4*>(dy + static_cast<ulong>(row) * p.half_dim) + cv);
    const uint vw[4] = {vv.x, vv.y, vv.z, vv.w};
    const uint gw[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint dw[4] = {dv.x, dv.y, dv.z, dv.w};
    uint dxv[4];
    uint dxg[4];
    constexpr float INV_SQRT_2 = 0.7071067811865475f;
    constexpr float INV_SQRT_2PI = 0.3989422804014327f;
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const float v0 = bf16_to_f32(static_cast<ushort>(vw[k] & 0xffffu));
        const float v1 = bf16_to_f32(static_cast<ushort>(vw[k] >> 16));
        const float g0 = bf16_to_f32(static_cast<ushort>(gw[k] & 0xffffu));
        const float g1 = bf16_to_f32(static_cast<ushort>(gw[k] >> 16));
        const float d0 = bf16_to_f32(static_cast<ushort>(dw[k] & 0xffffu));
        const float d1 = bf16_to_f32(static_cast<ushort>(dw[k] >> 16));
        const float cdf0 = 0.5f * (1.0f + erff(g0 * INV_SQRT_2));
        const float pdf0 = INV_SQRT_2PI * expf(-0.5f * g0 * g0);
        const float cdf1 = 0.5f * (1.0f + erff(g1 * INV_SQRT_2));
        const float pdf1 = INV_SQRT_2PI * expf(-0.5f * g1 * g1);
        dxv[k] = vbf16_pack2(d0 * (g0 * cdf0), d1 * (g1 * cdf1));
        dxg[k] = vbf16_pack2(d0 * v0 * (cdf0 + g0 * pdf0), d1 * v1 * (cdf1 + g1 * pdf1));
    }
    reinterpret_cast<uint4*>(dx + in_off)[cv] = make_uint4(dxv[0], dxv[1], dxv[2], dxv[3]);
    reinterpret_cast<uint4*>(dx + in_off + p.half_dim)[cv] = make_uint4(dxg[0], dxg[1], dxg[2], dxg[3]);
}

TENSA_KERNEL vbf16_add_scaled_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    Vbf16ActParams p
) {
    const uint idx = thread_position_in_grid().x;
    const uint n8 = p.count >> 3;
    if (idx >= n8) return;
    const uint4 sv = (p.scale != 0.0f)
        ? __ldg(reinterpret_cast<const uint4*>(src) + idx)
        : make_uint4(0u, 0u, 0u, 0u);
    const uint4 dv = (p.beta != 0.0f)
        ? reinterpret_cast<const uint4*>(dst)[idx]
        : make_uint4(0u, 0u, 0u, 0u);
    const uint sw[4] = {sv.x, sv.y, sv.z, sv.w};
    const uint dw[4] = {dv.x, dv.y, dv.z, dv.w};
    uint ow[4];
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        float o0 = (p.scale != 0.0f) ? (p.scale * bf16_to_f32(static_cast<ushort>(sw[k] & 0xffffu))) : 0.0f;
        float o1 = (p.scale != 0.0f) ? (p.scale * bf16_to_f32(static_cast<ushort>(sw[k] >> 16))) : 0.0f;
        if (p.beta != 0.0f) {
            o0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(dw[k] & 0xffffu)), o0);
            o1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(dw[k] >> 16)), o1);
        }
        ow[k] = vbf16_pack2(o0, o1);
    }
    reinterpret_cast<uint4*>(dst)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// Vectorized `uint4` split `[rows, ways * dim]` -> 2 or 3 contiguous `[rows, dim]` tensors
// (used for fused QKV / KV projections). `dim` MUST be a multiple of 8.
TENSA_KERNEL vbf16_split_qkv_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst0,
    bf16_t* dst1,
    bf16_t* dst2,
    Vbf16MultiSplitParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint dv = p.dim >> 3;
    const uint c = gid.x;
    const uint row = gid.y;
    if (c >= dv || row >= p.rows) return;
    const ulong sbase = static_cast<ulong>(row) * (static_cast<ulong>(p.ways) * dv);
    const ulong dbase = static_cast<ulong>(row) * dv;
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    reinterpret_cast<uint4*>(dst0)[dbase + c] = __ldg(sp + sbase + c);
    reinterpret_cast<uint4*>(dst1)[dbase + c] = __ldg(sp + sbase + dv + c);
    if (p.ways >= 3u) {
        reinterpret_cast<uint4*>(dst2)[dbase + c] = __ldg(sp + sbase + 2ull * dv + c);
    }
}

// Vectorized `uint4` concat 2 or 3 contiguous `[rows, dim]` tensors -> `[rows, ways * dim]`
// (backward partner of `vbf16_split_qkv_vec8`). `dim` MUST be a multiple of 8.
TENSA_KERNEL vbf16_concat_qkv_vec8(
    TENSA_GRID_PARAM,
    const bf16_t* src0,
    const bf16_t* src1,
    const bf16_t* src2,
    bf16_t* dst,
    Vbf16MultiSplitParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint dv = p.dim >> 3;
    const uint c = gid.x;
    const uint row = gid.y;
    if (c >= dv || row >= p.rows) return;
    const ulong dbase = static_cast<ulong>(row) * (static_cast<ulong>(p.ways) * dv);
    const ulong sbase = static_cast<ulong>(row) * dv;
    uint4* dp = reinterpret_cast<uint4*>(dst);
    dp[dbase + c] = __ldg(reinterpret_cast<const uint4*>(src0) + sbase + c);
    dp[dbase + dv + c] = __ldg(reinterpret_cast<const uint4*>(src1) + sbase + c);
    if (p.ways >= 3u) {
        dp[dbase + 2ull * dv + c] = __ldg(reinterpret_cast<const uint4*>(src2) + sbase + c);
    }
}

TENSA_KERNEL vbf16_add_scaled(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    Vbf16ActParams p
) {
    const uint idx = thread_position_in_grid().x;
    if (idx >= p.count) return;
    float out = (p.scale != 0.0f) ? (p.scale * bf16_to_f32(__ldg(src + idx))) : 0.0f;
    if (p.beta != 0.0f) {
        out = fmaf(p.beta, bf16_to_f32(dst[idx]), out);
    }
    dst[idx] = f32_to_bf16(out);
}

TENSA_KERNEL vbf16_add_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* src_f32,
    bf16_t* dst_bf16,
    Vbf16ActParams p
) {
    const uint idx = thread_position_in_grid().x;
    if (idx >= p.count) return;
    float out = p.scale * __ldg(src_f32 + idx);
    if (p.beta != 0.0f) {
        out = fmaf(p.beta, bf16_to_f32(dst_bf16[idx]), out);
    }
    dst_bf16[idx] = f32_to_bf16(out);
}

TENSA_KERNEL vbf16_channel_modulate_nhwc_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* param,
    bf16_t* y,
    Vbf16ModParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint pix = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || pix >= p.hw || b >= p.batch) return;
    const ulong off = (static_cast<ulong>(b) * p.hw + pix) * p.channels + c;
    const float xv = bf16_to_f32(__ldg(x + off));
    float out = xv;
    if (p.mode == 0u) {
        out = xv + bf16_to_f32(__ldg(param + static_cast<ulong>(b) * p.channels + c));
    } else if (p.mode == 1u) {
        out = xv * bf16_to_f32(__ldg(param + static_cast<ulong>(b) * p.channels + c));
    } else {
        const ulong pbase = static_cast<ulong>(b) * (2u * p.channels);
        const float sc = bf16_to_f32(__ldg(param + pbase + c));
        const float sh = bf16_to_f32(__ldg(param + pbase + p.channels + c));
        out = fmaf(xv, 1.0f + sc, sh);
    }
    y[off] = f32_to_bf16(out);
}

// Grid: `(channels, batch, 1)`, Block: `(256, 1, 1)`.
TENSA_KERNEL vbf16_channel_modulate_nhwc_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* param,
    const bf16_t* dy,
    bf16_t* dx,
    bf16_t* dparam,
    Vbf16ModParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint c = tgid.x;
    const uint b = tgid.y;
    if (c >= p.channels || b >= p.batch) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;

    const float pv0 = (p.mode == 0u) ? 1.0f
        : (p.mode == 1u)
            ? bf16_to_f32(__ldg(param + static_cast<ulong>(b) * p.channels + c))
            : (1.0f + bf16_to_f32(__ldg(param + static_cast<ulong>(b) * (2u * p.channels) + c)));
    const ulong b_base = static_cast<ulong>(b) * p.hw * p.channels;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint pix = tid; pix < p.hw; pix += 256u) {
        const ulong off = b_base + static_cast<ulong>(pix) * p.channels + c;
        const float g = bf16_to_f32(__ldg(dy + off));
        float gx = g * pv0;
        if (p.beta_x != 0.0f) {
            gx = fmaf(p.beta_x, bf16_to_f32(dx[off]), gx);
        }
        dx[off] = f32_to_bf16(gx);
        if (p.mode == 0u) {
            acc0 += g;
        } else if (p.mode == 1u) {
            acc0 = fmaf(g, bf16_to_f32(__ldg(x + off)), acc0);
        } else {
            acc0 = fmaf(g, bf16_to_f32(__ldg(x + off)), acc0);
            acc1 += g;
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    __shared__ float s0[8];
    __shared__ float s1[8];
    if (lane == 0u) {
        s0[warp] = acc0;
        s1[warp] = acc1;
    }
    __syncthreads();
    if (warp == 0u) {
        float w0 = (lane < 8u) ? s0[lane] : 0.0f;
        float w1 = (lane < 8u) ? s1[lane] : 0.0f;
        w0 = simd_sum(w0);
        w1 = simd_sum(w1);
        if (lane == 0u) {
            if (p.mode <= 1u) {
                const ulong po = static_cast<ulong>(b) * p.channels + c;
                if (p.beta_p != 0.0f) w0 = fmaf(p.beta_p, bf16_to_f32(dparam[po]), w0);
                dparam[po] = f32_to_bf16(w0);
            } else {
                const ulong pbase = static_cast<ulong>(b) * (2u * p.channels);
                if (p.beta_p != 0.0f) {
                    w0 = fmaf(p.beta_p, bf16_to_f32(dparam[pbase + c]), w0);
                    w1 = fmaf(p.beta_p, bf16_to_f32(dparam[pbase + p.channels + c]), w1);
                }
                dparam[pbase + c] = f32_to_bf16(w0);
                dparam[pbase + p.channels + c] = f32_to_bf16(w1);
            }
        }
    }
}

TENSA_KERNEL vbf16_concat_channels_nhwc(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b_in,
    bf16_t* out,
    Vbf16ConcatParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c_tot = p.c_a + p.c_b;
    const uint c = gid.x;
    const uint pix = gid.y;
    const uint b = gid.z;
    if (c >= c_tot || pix >= p.hw || b >= p.batch) return;
    const ulong bpix = static_cast<ulong>(b) * p.hw + pix;
    const bf16_t v = (c < p.c_a)
        ? __ldg(a + bpix * p.c_a + c)
        : __ldg(b_in + bpix * p.c_b + (c - p.c_a));
    out[bpix * c_tot + c] = v;
}

TENSA_KERNEL vbf16_split_channels_nhwc(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst_a,
    bf16_t* dst_b,
    Vbf16ConcatParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c_tot = p.c_a + p.c_b;
    const uint c = gid.x;
    const uint pix = gid.y;
    const uint b = gid.z;
    if (c >= c_tot || pix >= p.hw || b >= p.batch) return;
    const ulong bpix = static_cast<ulong>(b) * p.hw + pix;
    const float v = bf16_to_f32(__ldg(src + bpix * c_tot + c));
    if (c < p.c_a) {
        const ulong idx = bpix * p.c_a + c;
        dst_a[idx] = f32_to_bf16((p.beta_a != 0.0f) ? fmaf(p.beta_a, bf16_to_f32(dst_a[idx]), v) : v);
    } else {
        const ulong idx = bpix * p.c_b + (c - p.c_a);
        dst_b[idx] = f32_to_bf16((p.beta_b != 0.0f) ? fmaf(p.beta_b, bf16_to_f32(dst_b[idx]), v) : v);
    }
}

TENSA_KERNEL vbf16_upsample_nearest_nhwc_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    Vbf16SpatialParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint s = p.scale_factor;
    const uint ho = p.h * s;
    const uint wo = p.w * s;
    const uint c = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (c >= p.channels || ow >= wo || boh >= p.batch * ho) return;
    const uint b = boh / ho;
    const uint oh = boh - b * ho;
    const uint ih = oh / s;
    const uint iw = ow / s;
    const ulong src_off = ((static_cast<ulong>(b) * p.h + ih) * p.w + iw) * p.channels + c;
    const ulong dst_off = (static_cast<ulong>(boh) * wo + ow) * p.channels + c;
    y[dst_off] = __ldg(x + src_off);
}

TENSA_KERNEL vbf16_upsample_nearest_nhwc_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    bf16_t* dx,
    Vbf16SpatialParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint s = p.scale_factor;
    const uint c = gid.x;
    const uint iw = gid.y;
    const uint bih = gid.z;
    if (c >= p.channels || iw >= p.w || bih >= p.batch * p.h) return;
    const uint b = bih / p.h;
    const uint ih = bih - b * p.h;
    const uint ho = p.h * s;
    const uint wo = p.w * s;
    float sum = 0.0f;
    for (uint dh = 0u; dh < s; ++dh) {
        const ulong row_base = (static_cast<ulong>(b) * ho + ih * s + dh) * wo;
        for (uint dw = 0u; dw < s; ++dw) {
            sum += bf16_to_f32(__ldg(dy + (row_base + iw * s + dw) * p.channels + c));
        }
    }
    const ulong dst_off = (static_cast<ulong>(bih) * p.w + iw) * p.channels + c;
    if (p.beta != 0.0f) {
        sum = fmaf(p.beta, bf16_to_f32(dx[dst_off]), sum);
    }
    dx[dst_off] = f32_to_bf16(sum);
}

TENSA_KERNEL vbf16_avg_pool2d_2x2_nhwc_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    Vbf16SpatialParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint ho = p.h >> 1;
    const uint wo = p.w >> 1;
    const uint c = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (c >= p.channels || ow >= wo || boh >= p.batch * ho) return;
    const uint b = boh / ho;
    const uint oh = boh - b * ho;
    const ulong r0 = (static_cast<ulong>(b) * p.h + (oh << 1)) * p.w + (ow << 1);
    const ulong r1 = r0 + p.w;
    const float s = bf16_to_f32(__ldg(x + r0 * p.channels + c))
        + bf16_to_f32(__ldg(x + (r0 + 1ull) * p.channels + c))
        + bf16_to_f32(__ldg(x + r1 * p.channels + c))
        + bf16_to_f32(__ldg(x + (r1 + 1ull) * p.channels + c));
    y[(static_cast<ulong>(boh) * wo + ow) * p.channels + c] = f32_to_bf16(0.25f * s);
}

TENSA_KERNEL vbf16_avg_pool2d_2x2_nhwc_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    bf16_t* dx,
    Vbf16SpatialParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint iw = gid.y;
    const uint bih = gid.z;
    if (c >= p.channels || iw >= p.w || bih >= p.batch * p.h) return;
    const uint b = bih / p.h;
    const uint ih = bih - b * p.h;
    const uint ho = p.h >> 1;
    const uint wo = p.w >> 1;
    const uint oh = ih >> 1;
    const uint ow = iw >> 1;
    float g = 0.25f * bf16_to_f32(__ldg(dy + ((static_cast<ulong>(b) * ho + oh) * wo + ow) * p.channels + c));
    const ulong dst_off = (static_cast<ulong>(bih) * p.w + iw) * p.channels + c;
    if (p.beta != 0.0f) {
        g = fmaf(p.beta, bf16_to_f32(dx[dst_off]), g);
    }
    dx[dst_off] = f32_to_bf16(g);
}

// Grid: `(channels, batch, 1)`, Block: `(256, 1, 1)`.
TENSA_KERNEL vbf16_adaptive_avg_pool2d_1x1_nhwc_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    Vbf16SpatialParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint c = tgid.x;
    const uint b = tgid.y;
    if (c >= p.channels || b >= p.batch) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint hw = p.h * p.w;
    const bf16_t* xb = x + static_cast<ulong>(b) * hw * p.channels;
    float sum = 0.0f;
    for (uint pix = tid; pix < hw; pix += 256u) {
        sum += bf16_to_f32(__ldg(xb + static_cast<ulong>(pix) * p.channels + c));
    }
    sum = simd_sum(sum);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? sm[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) {
            y[static_cast<ulong>(b) * p.channels + c] = f32_to_bf16(w / static_cast<float>(hw));
        }
    }
}

TENSA_KERNEL vbf16_adaptive_avg_pool2d_1x1_nhwc_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    bf16_t* dx,
    Vbf16SpatialParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint hw = p.h * p.w;
    const uint c = gid.x;
    const uint pix = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || pix >= hw || b >= p.batch) return;
    float g = bf16_to_f32(__ldg(dy + static_cast<ulong>(b) * p.channels + c)) / static_cast<float>(hw);
    const ulong off = (static_cast<ulong>(b) * hw + pix) * p.channels + c;
    if (p.beta != 0.0f) {
        g = fmaf(p.beta, bf16_to_f32(dx[off]), g);
    }
    dx[off] = f32_to_bf16(g);
}

// Computes `[B, dim]` sinusoidal timestep embedding on GPU (matches `sinusoidal_temb_steps`).
TENSA_KERNEL vbf16_sinusoidal_temb(
    TENSA_GRID_PARAM,
    const float* timesteps,
    bf16_t* out,
    uint batch,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint half = dim >> 1;
    const uint i = gid.x;
    const uint b = gid.y;
    if (i >= half || b >= batch) return;
    const float t = __ldg(timesteps + b);
    const float exponent = -9.210340371976184f * static_cast<float>(i) / static_cast<float>(half);
    const float angle = t * expf(exponent);
    const ulong base = static_cast<ulong>(b) * dim;
    out[base + i] = f32_to_bf16(cosf(angle));
    out[base + half + i] = f32_to_bf16(sinf(angle));
}

// Weighted MSE loss + gradient on BF16 predictions/targets (`has_weights=0` for uniform MSE).
// Grid: `(blocks, 1, 1)`, Block: `(256, 1, 1)`.
TENSA_KERNEL vbf16_weighted_mse_loss_bwd(
    TENSA_GRID_PARAM,
    const bf16_t* pred,
    const bf16_t* target,
    const float* weights,
    bf16_t* d_pred,
    float* partial_sq,
    uint count,
    uint has_weights
) {
    const uint block_idx = threadgroup_position_in_grid().x;
    const uint num_blocks = (threads_per_grid().x + 255u) >> 8;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const float grad_scale = 2.0f / static_cast<float>(count);
    const uint stride = num_blocks * 256u;

    float acc = 0.0f;
    for (uint idx = block_idx * 256u + tid; idx < count; idx += stride) {
        const float diff = bf16_to_f32(__ldg(pred + idx)) - bf16_to_f32(__ldg(target + idx));
        const float w = (has_weights != 0u) ? __ldg(weights + idx) : 1.0f;
        acc = fmaf(w, diff * diff, acc);
        d_pred[idx] = f32_to_bf16(grad_scale * w * diff);
    }
    acc = simd_sum(acc);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? sm[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) {
            partial_sq[block_idx] = w;
        }
    }
}

// GPU partial `sum(|x_bf16|)` reduction into FP32 `partial_sum[blocks]`.
TENSA_KERNEL vbf16_abs_sum(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    float* partial_sum,
    uint count
) {
    const uint block_idx = threadgroup_position_in_grid().x;
    const uint num_blocks = (threads_per_grid().x + 255u) >> 8;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint stride = num_blocks * 256u;

    float acc = 0.0f;
    for (uint idx = block_idx * 256u + tid; idx < count; idx += stride) {
        acc += fabsf(bf16_to_f32(__ldg(x + idx)));
    }
    acc = simd_sum(acc);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? sm[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) {
            partial_sum[block_idx] = w;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Native BF16 FlashAttention-2 Forward & Backward (`d32/d64/d128/d256` + fallback `d512`)
//    Direct `uint4` (8xBF16) global loads -> zero f32->bf16 cvt in inner loops!
// ---------------------------------------------------------------------------

// Delta kernel: `delta[bh, qi] = dot(out[b, qi, h, :], dout[b, qi, h, :])` (FP32 output).
// Grid: `(q_len, batch * num_heads, 1)`, Block: `(32, 1, 1)`.
TENSA_KERNEL vbf16_mha_sdpa_bwd_delta(
    TENSA_GRID_PARAM,
    const bf16_t* out,
    const bf16_t* dout,
    float* delta_out,
    Vbf16SdpaParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qi = tgid.x;
    const uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;
    const uint lane = thread_index_in_threadgroup();
    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const ulong inner = static_cast<ulong>(p.num_heads) * p.head_dim;
    const ulong base = (static_cast<ulong>(b) * p.q_len + qi) * inner + static_cast<ulong>(h) * p.head_dim;
    float acc = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        acc = fmaf(bf16_to_f32(__ldg(out + base + d)), bf16_to_f32(__ldg(dout + base + d)), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        delta_out[static_cast<ulong>(bh) * p.q_len + qi] = acc;
    }
}

// Portable fallback forward+LSE for `head_dim > 256` (e.g. `d512` at 16x16 bottleneck).
// Grid: `(q_len, batch * num_heads, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL vbf16_mha_sdpa_fwd_fallback(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qi = tgid.x;
    const uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const ulong inner = static_cast<ulong>(p.num_heads) * p.head_dim;
    const bf16_t* q_row = q + (static_cast<ulong>(b) * p.q_len + qi) * inner + static_cast<ulong>(h) * p.head_dim;
    const bf16_t* k_base = k + static_cast<ulong>(b) * p.k_len * inner + static_cast<ulong>(h) * p.head_dim;
    const bf16_t* v_base = v + static_cast<ulong>(b) * p.k_len * inner + static_cast<ulong>(h) * p.head_dim;
    bf16_t* o_row = out + (static_cast<ulong>(b) * p.q_len + qi) * inner + static_cast<ulong>(h) * p.head_dim;

    __shared__ float s_q[512];
    __shared__ float s_o[512];
    __shared__ float s_red[4];
    for (uint d = tid; d < p.head_dim; d += 128u) {
        s_q[d] = bf16_to_f32(__ldg(q_row + d));
        s_o[d] = 0.0f;
    }
    __syncthreads();

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < p.k_len; ++ki) {
        const bf16_t* k_row = k_base + static_cast<ulong>(ki) * inner;
        float dot = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            dot = fmaf(s_q[d], bf16_to_f32(__ldg(k_row + d)), dot);
        }
        dot = simd_sum(dot);
        if (lane == 0u) s_red[warp] = dot;
        __syncthreads();
        if (warp == 0u) {
            float w = (lane < 4u) ? s_red[lane] : 0.0f;
            w = simd_sum(w);
            if (lane == 0u) s_red[0] = w * p.scale;
        }
        __syncthreads();
        const float sc = s_red[0];
        const float m_new = fmaxf(m_max, sc);
        const float alpha = (m_max > -INFINITY) ? expf(m_max - m_new) : 0.0f;
        const float w_k = expf(sc - m_new);
        l_sum = l_sum * alpha + w_k;
        m_max = m_new;
        const bf16_t* v_row = v_base + static_cast<ulong>(ki) * inner;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            s_o[d] = fmaf(w_k, bf16_to_f32(__ldg(v_row + d)), s_o[d] * alpha);
        }
        __syncthreads();
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (tid == 0u) {
        lse_out[static_cast<ulong>(bh) * p.q_len + qi] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -INFINITY;
    }
    for (uint d = tid; d < p.head_dim; d += 128u) {
        o_row[d] = f32_to_bf16(s_o[d] * inv_l);
    }
}

// Portable fallback backward dQ for `head_dim > 256` (`d512`).
// Grid: `(q_len, batch * num_heads, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL vbf16_mha_sdpa_bwd_dq_fallback(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    bf16_t* dq,
    Vbf16SdpaParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qi = tgid.x;
    const uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const ulong inner = static_cast<ulong>(p.num_heads) * p.head_dim;
    const ulong q_off = (static_cast<ulong>(b) * p.q_len + qi) * inner + static_cast<ulong>(h) * p.head_dim;
    const bf16_t* k_base = k + static_cast<ulong>(b) * p.k_len * inner + static_cast<ulong>(h) * p.head_dim;
    const bf16_t* v_base = v + static_cast<ulong>(b) * p.k_len * inner + static_cast<ulong>(h) * p.head_dim;
    const float lse_q = __ldg(lse + static_cast<ulong>(bh) * p.q_len + qi);
    const float del_q = __ldg(delta + static_cast<ulong>(bh) * p.q_len + qi);

    __shared__ float s_q[512];
    __shared__ float s_do[512];
    __shared__ float s_dq[512];
    __shared__ float s_red1[4];
    __shared__ float s_red2[4];
    for (uint d = tid; d < p.head_dim; d += 128u) {
        s_q[d] = bf16_to_f32(__ldg(q + q_off + d));
        s_do[d] = bf16_to_f32(__ldg(dout + q_off + d));
        s_dq[d] = 0.0f;
    }
    __syncthreads();

    for (uint ki = 0u; ki < p.k_len; ++ki) {
        const bf16_t* k_row = k_base + static_cast<ulong>(ki) * inner;
        const bf16_t* v_row = v_base + static_cast<ulong>(ki) * inner;
        float qk = 0.0f;
        float dp = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            qk = fmaf(s_q[d], bf16_to_f32(__ldg(k_row + d)), qk);
            dp = fmaf(s_do[d], bf16_to_f32(__ldg(v_row + d)), dp);
        }
        qk = simd_sum(qk);
        dp = simd_sum(dp);
        if (lane == 0u) {
            s_red1[warp] = qk;
            s_red2[warp] = dp;
        }
        __syncthreads();
        if (warp == 0u) {
            float w1 = (lane < 4u) ? s_red1[lane] : 0.0f;
            float w2 = (lane < 4u) ? s_red2[lane] : 0.0f;
            w1 = simd_sum(w1);
            w2 = simd_sum(w2);
            if (lane == 0u) {
                const float prob = expf(w1 * p.scale - lse_q);
                s_red1[0] = prob * (w2 - del_q) * p.scale;
            }
        }
        __syncthreads();
        const float ds = s_red1[0];
        for (uint d = tid; d < p.head_dim; d += 128u) {
            s_dq[d] = fmaf(ds, bf16_to_f32(__ldg(k_row + d)), s_dq[d]);
        }
        __syncthreads();
    }
    for (uint d = tid; d < p.head_dim; d += 128u) {
        dq[q_off + d] = f32_to_bf16(s_dq[d]);
    }
}

// Portable fallback backward dK/dV for `head_dim > 256` (`d512`).
// Grid: `(k_len, batch * num_heads, 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL vbf16_mha_sdpa_bwd_dkv_fallback(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    bf16_t* dk,
    bf16_t* dv,
    Vbf16SdpaParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ki = tgid.x;
    const uint bh = tgid.y;
    if (ki >= p.k_len || bh >= p.batch * p.num_heads) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const ulong inner = static_cast<ulong>(p.num_heads) * p.head_dim;
    const ulong kv_off = (static_cast<ulong>(b) * p.k_len + ki) * inner + static_cast<ulong>(h) * p.head_dim;
    const bf16_t* q_base = q + static_cast<ulong>(b) * p.q_len * inner + static_cast<ulong>(h) * p.head_dim;
    const bf16_t* do_base = dout + static_cast<ulong>(b) * p.q_len * inner + static_cast<ulong>(h) * p.head_dim;
    const float* lse_b = lse + static_cast<ulong>(bh) * p.q_len;
    const float* del_b = delta + static_cast<ulong>(bh) * p.q_len;

    __shared__ float s_k[512];
    __shared__ float s_v[512];
    __shared__ float s_dk[512];
    __shared__ float s_dv[512];
    __shared__ float s_red1[4];
    __shared__ float s_red2[4];
    for (uint d = tid; d < p.head_dim; d += 128u) {
        s_k[d] = bf16_to_f32(__ldg(k + kv_off + d));
        s_v[d] = bf16_to_f32(__ldg(v + kv_off + d));
        s_dk[d] = 0.0f;
        s_dv[d] = 0.0f;
    }
    __syncthreads();

    for (uint qi = 0u; qi < p.q_len; ++qi) {
        const bf16_t* q_row = q_base + static_cast<ulong>(qi) * inner;
        const bf16_t* do_row = do_base + static_cast<ulong>(qi) * inner;
        float qk = 0.0f;
        float dp = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            qk = fmaf(bf16_to_f32(__ldg(q_row + d)), s_k[d], qk);
            dp = fmaf(bf16_to_f32(__ldg(do_row + d)), s_v[d], dp);
        }
        qk = simd_sum(qk);
        dp = simd_sum(dp);
        if (lane == 0u) {
            s_red1[warp] = qk;
            s_red2[warp] = dp;
        }
        __syncthreads();
        if (warp == 0u) {
            float w1 = (lane < 4u) ? s_red1[lane] : 0.0f;
            float w2 = (lane < 4u) ? s_red2[lane] : 0.0f;
            w1 = simd_sum(w1);
            w2 = simd_sum(w2);
            if (lane == 0u) {
                const float prob = expf(w1 * p.scale - __ldg(lse_b + qi));
                s_red1[0] = prob;
                s_red2[0] = prob * (w2 - __ldg(del_b + qi)) * p.scale;
            }
        }
        __syncthreads();
        const float prob = s_red1[0];
        const float ds = s_red2[0];
        for (uint d = tid; d < p.head_dim; d += 128u) {
            s_dv[d] = fmaf(prob, bf16_to_f32(__ldg(do_row + d)), s_dv[d]);
            s_dk[d] = fmaf(ds, bf16_to_f32(__ldg(q_row + d)), s_dk[d]);
        }
        __syncthreads();
    }
    for (uint d = tid; d < p.head_dim; d += 128u) {
        dk[kv_off + d] = f32_to_bf16(s_dk[d]);
        dv[kv_off + d] = f32_to_bf16(s_dv[d]);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void vbf16_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    const uint smem_addr = static_cast<uint>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void vbf16_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" : :);
}

template <int N>
__device__ __forceinline__ void vbf16_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}

// Direct `uint4` (8xBF16) global-to-SMEM async copy (`cp.async.cg` when aligned & in-bounds).
template <uint ROWS, uint MAX_D, uint D_PAD, uint THREADS>
__device__ __forceinline__ void vbf16_load_tile_async(
    ushort* smem,
    const bf16_t* gmem_base,
    uint row_start,
    uint row_limit,
    uint hd,
    ulong inner_dim,
    uint tid,
    bool vec8_ok
) {
    if (vec8_ok) {
        const uint d8_max = MAX_D >> 3;
        const uint hd8 = hd >> 3;
        for (uint idx = tid; idx < ROWS * d8_max; idx += THREADS) {
            const uint lr = idx / d8_max;
            const uint ld8 = idx - lr * d8_max;
            const uint gr = row_start + lr;
            ushort* dst = smem + lr * D_PAD + (ld8 << 3);
            if (gr < row_limit && ld8 < hd8) {
                vbf16_cp_async_16(dst, gmem_base + static_cast<ulong>(gr) * inner_dim + (ld8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        for (uint idx = tid; idx < ROWS * MAX_D; idx += THREADS) {
            const uint lr = idx / MAX_D;
            const uint ld = idx - lr * MAX_D;
            const uint gr = row_start + lr;
            smem[lr * D_PAD + ld] = (gr < row_limit && ld < hd)
                ? __ldg(gmem_base + static_cast<ulong>(gr) * inner_dim + ld)
                : 0u;
        }
    }
}

// Direct `uint4` (8xBF16) synchronous global-to-SMEM helper.
template <uint ROWS, uint MAX_D, uint D_PAD, uint THREADS>
__device__ __forceinline__ void vbf16_load_tile(
    ushort* smem,
    const bf16_t* gmem_base,
    uint row_start,
    uint row_limit,
    uint hd,
    ulong inner_dim,
    uint tid,
    bool vec8_ok
) {
    if (vec8_ok) {
        const uint d8_max = MAX_D >> 3;
        const uint hd8 = hd >> 3;
        for (uint idx = tid; idx < ROWS * d8_max; idx += THREADS) {
            const uint lr = idx / d8_max;
            const uint ld8 = idx - lr * d8_max;
            const uint gr = row_start + lr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gr < row_limit && ld8 < hd8) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    gmem_base + static_cast<ulong>(gr) * inner_dim + (ld8 << 3)
                ));
            }
            *reinterpret_cast<uint4*>(smem + lr * D_PAD + (ld8 << 3)) = v;
        }
    } else {
        for (uint idx = tid; idx < ROWS * MAX_D; idx += THREADS) {
            const uint lr = idx / MAX_D;
            const uint ld = idx - lr * MAX_D;
            const uint gr = row_start + lr;
            smem[lr * D_PAD + ld] = (gr < row_limit && ld < hd)
                ? __ldg(gmem_base + static_cast<ulong>(gr) * inner_dim + ld)
                : 0u;
        }
    }
}

// Native BF16 FlashAttention-2 Forward + LSE (`BQ=64`, `BK in {32, 64}`, 4 warps = 128 threads).
template <uint MAX_D, uint BK>
__device__ __forceinline__ void vbf16_fa2_fwd_impl(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint q_start = tgid.y * BQ;
    const uint bh = tgid.z;
    if (q_start >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = q + q_batch + static_cast<ulong>(gr) * inner_dim;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((inner_dim & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_batch) & 15u) == 0u);

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        // Overlap V HBM3->SMEM DMA behind Q@K^T + softmax using two cp.async groups.
        vbf16_load_tile_async<BK, MAX_D, D_PAD, 128u>(sK, k + kv_batch, k0, p.k_len, hd, inner_dim, tid, vec8_kv);
        vbf16_cp_async_commit();
        vbf16_load_tile_async<BK, MAX_D, D_PAD, 128u>(sV, v + kv_batch, k0, p.k_len, hd, inner_dim, tid, vec8_kv);
        vbf16_cp_async_commit();
        vbf16_cp_async_wait<1>();
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
            }
        }

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            const uint c0 = ni * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            const bool ok0 = (k0 + c0 < p.k_len);
            const bool ok1 = (k0 + c1 < p.k_len);
            s_acc[ni][0] = ok0 ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
            s_acc[ni][1] = ok1 ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
            s_acc[ni][2] = ok0 ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
            s_acc[ni][3] = ok1 ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? tensa_exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? tensa_exp2f(m1 - m1_new) : 0.0f;
        if (k0 > 0u && (alpha0 < 1.0f || alpha1 < 1.0f)) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (m0_new > -INFINITY && s_acc[n0][0] > -INFINITY) ? tensa_exp2f(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (m0_new > -INFINITY && s_acc[n0][1] > -INFINITY) ? tensa_exp2f(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (m1_new > -INFINITY && s_acc[n0][2] > -INFINITY) ? tensa_exp2f(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (m1_new > -INFINITY && s_acc[n0][3] > -INFINITY) ? tensa_exp2f(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (m0_new > -INFINITY && s_acc[n1][0] > -INFINITY) ? tensa_exp2f(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (m0_new > -INFINITY && s_acc[n1][1] > -INFINITY) ? tensa_exp2f(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (m1_new > -INFINITY && s_acc[n1][2] > -INFINITY) ? tensa_exp2f(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (m1_new > -INFINITY && s_acc[n1][3] > -INFINITY) ? tensa_exp2f(s_acc[n1][3] - m1_new) : 0.0f;
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

        // Wait for pipelined sV DMA group before P@V Tensor Core MMA.
        vbf16_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sV + v_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], bf, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tid4 == 0u) {
        const ulong stat_b = static_cast<ulong>(bh) * p.q_len;
        if (gr0 < p.q_len) lse_out[stat_b + gr0] = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -INFINITY;
        if (gr1 < p.q_len) lse_out[stat_b + gr1] = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -INFINITY;
    }
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = out + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][0] * inv0);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][1] * inv0);
            }
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = out + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][2] * inv1);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][3] * inv1);
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) vbf16_mha_sdpa_fa2_d32_lse(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p
) {
    vbf16_fa2_fwd_impl<32u, 64u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) vbf16_mha_sdpa_fa2_d64_lse(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p
) {
    vbf16_fa2_fwd_impl<64u, 64u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) vbf16_mha_sdpa_fa2_d128_lse(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p
) {
    vbf16_fa2_fwd_impl<128u, 64u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) vbf16_mha_sdpa_fa2_d256_lse(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p
) {
    vbf16_fa2_fwd_impl<256u, 32u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

// Native BF16 FlashAttention-2 Backward dQ (`d32/d64/d128`: `BQ=64, BK=32`, 4 warps = 128 threads).
// Always uses saved forward `lse_in` -> single pass over K/V!
template <uint MAX_D>
__device__ __forceinline__ void vbf16_fa2_bwd_dq_impl(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* out,
    const bf16_t* dout,
    const float* lse_in,
    bf16_t* dq,
    float* delta_out,
    Vbf16SdpaParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint q_start = tgid.y * BQ;
    const uint bh = tgid.z;
    if (q_start >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    uint do_frag[K_D_STEPS][4];
    float del0 = 0.0f;
    float del1 = 0.0f;
    auto load_pair = [&](const bf16_t* base, uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = base + q_batch + static_cast<ulong>(gr) * inner_dim;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_pair(q, gr0, d0);
        q_frag[dk][1] = load_pair(q, gr1, d0);
        q_frag[dk][2] = load_pair(q, gr0, d1);
        q_frag[dk][3] = load_pair(q, gr1, d1);

        const uint do00 = load_pair(dout, gr0, d0);
        const uint do10 = load_pair(dout, gr1, d0);
        const uint do01 = load_pair(dout, gr0, d1);
        const uint do11 = load_pair(dout, gr1, d1);
        do_frag[dk][0] = do00;
        do_frag[dk][1] = do10;
        do_frag[dk][2] = do01;
        do_frag[dk][3] = do11;

        const uint o00 = load_pair(out, gr0, d0);
        const uint o10 = load_pair(out, gr1, d0);
        const uint o01 = load_pair(out, gr0, d1);
        const uint o11 = load_pair(out, gr1, d1);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o00 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do00 & 0xffffu)), del0);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o00 >> 16)), bf16_to_f32(static_cast<ushort>(do00 >> 16)), del0);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o01 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do01 & 0xffffu)), del0);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o01 >> 16)), bf16_to_f32(static_cast<ushort>(do01 >> 16)), del0);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o10 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do10 & 0xffffu)), del1);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o10 >> 16)), bf16_to_f32(static_cast<ushort>(do10 >> 16)), del1);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o11 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do11 & 0xffffu)), del1);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o11 >> 16)), bf16_to_f32(static_cast<ushort>(do11 >> 16)), del1);
    }
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 1);
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 2);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 1);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 2);
    if (tid4 == 0u) {
        if (gr0 < p.q_len) delta_out[stat_base + gr0] = del0;
        if (gr1 < p.q_len) delta_out[stat_base + gr1] = del1;
    }

    const float lse0_log2 = (gr0 < p.q_len) ? (__ldg(lse_in + stat_base + gr0) * LOG2E) : INFINITY;
    const float lse1_log2 = (gr1 < p.q_len) ? (__ldg(lse_in + stat_base + gr1) * LOG2E) : INFINITY;

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];
    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((inner_dim & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_batch) & 15u) == 0u);

    float dq_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dq_acc[nt][0] = 0.0f;
        dq_acc[nt][1] = 0.0f;
        dq_acc[nt][2] = 0.0f;
        dq_acc[nt][3] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        // Overlap V HBM3->SMEM DMA behind Q@K^T + softmax using two cp.async groups.
        vbf16_load_tile_async<BK, MAX_D, D_PAD, 128u>(sK, k + kv_batch, k0, p.k_len, hd, inner_dim, tid, vec8_kv);
        vbf16_cp_async_commit();
        vbf16_load_tile_async<BK, MAX_D, D_PAD, 128u>(sV, v + kv_batch, k0, p.k_len, hd, inner_dim, tid, vec8_kv);
        vbf16_cp_async_commit();
        vbf16_cp_async_wait<1>();
        __syncthreads();

        float s_acc[N_TILES][4];
        float dp_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint kb[2];
                tensa_ldmatrix_x2(kb, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], kb, s_acc[ni]);
            }
        }
        // Wait for pipelined sV DMA group before dO @ V^T Tensor Core MMA.
        vbf16_cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint vb[2];
                tensa_ldmatrix_x2(vb, sV + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(dp_acc[ni], do_frag[dk], vb, dp_acc[ni]);
            }
        }

        uint ds_frag[K_STEPS][4];
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const uint c00 = k0 + n0 * 8u + tid4 * 2u;
            const uint c01 = c00 + 1u;
            const uint c10 = k0 + n1 * 8u + tid4 * 2u;
            const uint c11 = c10 + 1u;
            const float p00 = (c00 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[n0][0] * scale_log2e - lse0_log2) : 0.0f;
            const float p01 = (c01 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[n0][1] * scale_log2e - lse0_log2) : 0.0f;
            const float p10 = (c00 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[n0][2] * scale_log2e - lse1_log2) : 0.0f;
            const float p11 = (c01 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[n0][3] * scale_log2e - lse1_log2) : 0.0f;
            const float q00 = (c10 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[n1][0] * scale_log2e - lse0_log2) : 0.0f;
            const float q01 = (c11 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[n1][1] * scale_log2e - lse0_log2) : 0.0f;
            const float q10 = (c10 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[n1][2] * scale_log2e - lse1_log2) : 0.0f;
            const float q11 = (c11 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[n1][3] * scale_log2e - lse1_log2) : 0.0f;
            ds_frag[kt][0] = tensa_f32x2_to_bf16x2(p00 * (dp_acc[n0][0] - del0), p01 * (dp_acc[n0][1] - del0));
            ds_frag[kt][1] = tensa_f32x2_to_bf16x2(p10 * (dp_acc[n0][2] - del1), p11 * (dp_acc[n0][3] - del1));
            ds_frag[kt][2] = tensa_f32x2_to_bf16x2(q00 * (dp_acc[n1][0] - del0), q01 * (dp_acc[n1][1] - del0));
            ds_frag[kt][3] = tensa_f32x2_to_bf16x2(q10 * (dp_acc[n1][2] - del1), q11 * (dp_acc[n1][3] - del1));
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint k_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sK + k_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(dq_acc[nt], ds_frag[kt], bf, dq_acc[nt]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = dq + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(dq_acc[nt][0] * p.scale, dq_acc[nt][1] * p.scale);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(dq_acc[nt][0] * p.scale);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(dq_acc[nt][1] * p.scale);
            }
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = dq + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(dq_acc[nt][2] * p.scale, dq_acc[nt][3] * p.scale);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(dq_acc[nt][2] * p.scale);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(dq_acc[nt][3] * p.scale);
            }
        }
    }
}

// Native BF16 FlashAttention-2 Backward dQ for `d256` (`BQ=32, BK=16`, 2 warps = 64 threads,
// SMEM-resident sQ/sdO -> zero register spills!).
TENSA_KERNEL_BOUNDS(64, 4) vbf16_mha_sdpa_bwd_dq_d256(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* out,
    const bf16_t* dout,
    const float* lse_in,
    bf16_t* dq,
    float* delta_out,
    Vbf16SdpaParams p
) {
    constexpr uint MAX_D = 256u;
    constexpr uint BQ = 32u;
    constexpr uint BK = 16u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint q_start = tgid.y * BQ;
    const uint bh = tgid.z;
    if (q_start >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;
    const float scale_log2e = p.scale * LOG2E;

    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sDO[BQ * D_PAD];
    // Reuse a single 8.4 KiB `sKV` staging tile for `V` then `K` so total static SMEM stays
    // 42,240 bytes (41.25 KiB <= 48 KiB default per-block limit).
    __shared__ __align__(16) ushort sKV[BK * D_PAD];

    const bool vec8_q = ((hd & 7u) == 0u) && ((inner_dim & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(q + q_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dout + q_batch) & 15u) == 0u);
    const bool vec8_kv = ((hd & 7u) == 0u) && ((inner_dim & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_batch) & 15u) == 0u);

    vbf16_load_tile<BQ, MAX_D, D_PAD, 64u>(sQ, q + q_batch, q_start, p.q_len, hd, inner_dim, tid, vec8_q);
    vbf16_load_tile<BQ, MAX_D, D_PAD, 64u>(sDO, dout + q_batch, q_start, p.q_len, hd, inner_dim, tid, vec8_q);
    __syncthreads();

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    float del0 = 0.0f;
    float del1 = 0.0f;
    for (uint d = tid4 * 2u; d < hd; d += 8u) {
        if (gr0 < p.q_len) {
            const ulong off = q_batch + static_cast<ulong>(gr0) * inner_dim + d;
            const ushort s0 = sDO[(warp_id * 16u + gid) * D_PAD + d];
            del0 = fmaf(bf16_to_f32(__ldg(out + off)), bf16_to_f32(s0), del0);
            if (d + 1u < hd) {
                const ushort s1 = sDO[(warp_id * 16u + gid) * D_PAD + d + 1u];
                del0 = fmaf(bf16_to_f32(__ldg(out + off + 1u)), bf16_to_f32(s1), del0);
            }
        }
        if (gr1 < p.q_len) {
            const ulong off = q_batch + static_cast<ulong>(gr1) * inner_dim + d;
            const ushort s0 = sDO[(warp_id * 16u + gid + 8u) * D_PAD + d];
            del1 = fmaf(bf16_to_f32(__ldg(out + off)), bf16_to_f32(s0), del1);
            if (d + 1u < hd) {
                const ushort s1 = sDO[(warp_id * 16u + gid + 8u) * D_PAD + d + 1u];
                del1 = fmaf(bf16_to_f32(__ldg(out + off + 1u)), bf16_to_f32(s1), del1);
            }
        }
    }
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 1);
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 2);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 1);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 2);
    if (tid4 == 0u) {
        if (gr0 < p.q_len) delta_out[stat_base + gr0] = del0;
        if (gr1 < p.q_len) delta_out[stat_base + gr1] = del1;
    }

    const float lse0_log2 = (gr0 < p.q_len) ? (__ldg(lse_in + stat_base + gr0) * LOG2E) : INFINITY;
    const float lse1_log2 = (gr1 < p.q_len) ? (__ldg(lse_in + stat_base + gr1) * LOG2E) : INFINITY;

    float dq_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
    }

    const uint ldm_q_row = warp_id * 16u + ldm_r16;
    const uint ldm_q_col_sub = (lane >> 4) * 8u;

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        // Sub-stage 1: load V tile into sKV and compute dP = dO @ V^T.
        vbf16_load_tile<BK, MAX_D, D_PAD, 64u>(sKV, v + kv_batch, k0, p.k_len, hd, inner_dim, tid, vec8_kv);
        __syncthreads();

        float dp_acc[N_TILES][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            uint dof[4];
            tensa_ldmatrix_x4(dof, sDO + ldm_q_row * D_PAD + dk * 16u + ldm_q_col_sub);
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint vb[2];
                tensa_ldmatrix_x2(vb, sKV + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(dp_acc[ni], dof, vb, dp_acc[ni]);
            }
        }
        __syncthreads();

        // Sub-stage 2: load K tile into sKV, compute S = Q @ K^T and dQ += dS @ K.
        vbf16_load_tile<BK, MAX_D, D_PAD, 64u>(sKV, k + kv_batch, k0, p.k_len, hd, inner_dim, tid, vec8_kv);
        __syncthreads();

        float s_acc[N_TILES][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            uint qf[4];
            tensa_ldmatrix_x4(qf, sQ + ldm_q_row * D_PAD + dk * 16u + ldm_q_col_sub);
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint kb[2];
                tensa_ldmatrix_x2(kb, sKV + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], qf, kb, s_acc[ni]);
            }
        }

        const uint c00 = k0 + tid4 * 2u;
        const uint c01 = c00 + 1u;
        const uint c10 = k0 + 8u + tid4 * 2u;
        const uint c11 = c10 + 1u;
        const float p00 = (c00 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[0][0] * scale_log2e - lse0_log2) : 0.0f;
        const float p01 = (c01 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[0][1] * scale_log2e - lse0_log2) : 0.0f;
        const float p10 = (c00 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[0][2] * scale_log2e - lse1_log2) : 0.0f;
        const float p11 = (c01 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[0][3] * scale_log2e - lse1_log2) : 0.0f;
        const float q00 = (c10 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[1][0] * scale_log2e - lse0_log2) : 0.0f;
        const float q01 = (c11 < p.k_len && gr0 < p.q_len) ? tensa_exp2f(s_acc[1][1] * scale_log2e - lse0_log2) : 0.0f;
        const float q10 = (c10 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[1][2] * scale_log2e - lse1_log2) : 0.0f;
        const float q11 = (c11 < p.k_len && gr1 < p.q_len) ? tensa_exp2f(s_acc[1][3] * scale_log2e - lse1_log2) : 0.0f;
        uint ds_frag[4];
        ds_frag[0] = tensa_f32x2_to_bf16x2(p00 * (dp_acc[0][0] - del0), p01 * (dp_acc[0][1] - del0));
        ds_frag[1] = tensa_f32x2_to_bf16x2(p10 * (dp_acc[0][2] - del1), p11 * (dp_acc[0][3] - del1));
        ds_frag[2] = tensa_f32x2_to_bf16x2(q00 * (dp_acc[1][0] - del0), q01 * (dp_acc[1][1] - del0));
        ds_frag[3] = tensa_f32x2_to_bf16x2(q10 * (dp_acc[1][2] - del1), q11 * (dp_acc[1][3] - del1));

#pragma unroll
        for (uint nt = 0u; nt < D_TILES; ++nt) {
            uint bf[2];
            tensa_ldmatrix_x2_trans(bf, sKV + ldm_r16 * D_PAD + nt * 8u);
            tensa_mma_m16n8k16_bf16(dq_acc[nt], ds_frag, bf, dq_acc[nt]);
        }
        __syncthreads();
    }

#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = dq + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(dq_acc[nt][0] * p.scale, dq_acc[nt][1] * p.scale);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(dq_acc[nt][0] * p.scale);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(dq_acc[nt][1] * p.scale);
            }
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = dq + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(dq_acc[nt][2] * p.scale, dq_acc[nt][3] * p.scale);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(dq_acc[nt][2] * p.scale);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(dq_acc[nt][3] * p.scale);
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) vbf16_mha_sdpa_bwd_dq_d32(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* out,
    const bf16_t* dout,
    const float* lse_in,
    bf16_t* dq,
    float* delta_out,
    Vbf16SdpaParams p
) {
    vbf16_fa2_bwd_dq_impl<32u>(q, k, v, out, dout, lse_in, dq, delta_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) vbf16_mha_sdpa_bwd_dq_d64(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* out,
    const bf16_t* dout,
    const float* lse_in,
    bf16_t* dq,
    float* delta_out,
    Vbf16SdpaParams p
) {
    vbf16_fa2_bwd_dq_impl<64u>(q, k, v, out, dout, lse_in, dq, delta_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) vbf16_mha_sdpa_bwd_dq_d128(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* out,
    const bf16_t* dout,
    const float* lse_in,
    bf16_t* dq,
    float* delta_out,
    Vbf16SdpaParams p
) {
    vbf16_fa2_bwd_dq_impl<128u>(q, k, v, out, dout, lse_in, dq, delta_out, p, threadgroup_position_in_grid());
}

// 8-warp split-role FlashAttention-2 Backward dK/dV (`d32/d64/d128/d256`) with optional Split-Q!
// `SPLIT_Q == false`: direct BF16 store into `dk_bf16, dv_bf16`.
// `SPLIT_Q == true`: `atomicAdd` into zeroed FP32 `dk_f32, dv_f32` (for low-head cross-attention).
// Grid: `(split_q, ceil(k_len / 64), batch * num_heads)`, Block: `(256, 1, 1)`.
template <uint MAX_D, uint BQ, bool SPLIT_Q>
__device__ __forceinline__ void vbf16_fa2_bwd_dkv_split_impl(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    bf16_t* dk_bf16,
    bf16_t* dv_bf16,
    float* dk_f32,
    float* dv_f32,
    Vbf16SdpaParams p,
    uint3 tgid,
    uint split_count
) {
    constexpr uint BK = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BQ / 8u;
    constexpr uint K_STEPS = BQ / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint split_id = SPLIT_Q ? tgid.x : 0u;
    const uint k_start = tgid.y * BK;
    const uint bh = tgid.z;
    if (k_start >= p.k_len || bh >= p.batch * p.num_heads) return;

    const uint q_chunk = SPLIT_Q ? (((p.q_len + split_count - 1u) / split_count + BQ - 1u) / BQ * BQ) : p.q_len;
    const uint q_begin = SPLIT_Q ? (split_id * q_chunk) : 0u;
    const uint q_end = SPLIT_Q ? min(q_begin + q_chunk, p.q_len) : p.q_len;
    if (q_begin >= q_end) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint group_id = warp_id >> 1;   // 0..3 -> 16 KV rows per pair
    const uint role = warp_id & 1u;       // 0 = K/dK, 1 = V/dV
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;
    const float scale_log2e = p.scale * LOG2E;

    const uint wk_base = k_start + group_id * 16u;
    const uint gk0 = wk_base + gid;
    const uint gk1 = gk0 + 8u;

    const bf16_t* kv_src = (role == 0u) ? (k + kv_batch) : (v + kv_batch);
    uint kv_frag[K_D_STEPS][4];
    auto load_kv2 = [&](uint gk, uint d) -> uint {
        if (gk >= p.k_len) return 0u;
        const bf16_t* row = kv_src + static_cast<ulong>(gk) * inner_dim;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        kv_frag[dk][0] = load_kv2(gk0, d0);
        kv_frag[dk][1] = load_kv2(gk1, d0);
        kv_frag[dk][2] = load_kv2(gk0, d1);
        kv_frag[dk][3] = load_kv2(gk1, d1);
    }

    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sDO[BQ * D_PAD];
    __shared__ __align__(16) float sLSE[BQ];
    __shared__ __align__(16) float sDEL[BQ];
    // Bank-conflict-free exchange between role 0 (K/dK) and role 1 (V/dV):
    __shared__ __align__(16) uint sPT[4][K_STEPS][4][32];

    const bool vec8_q = ((hd & 7u) == 0u) && ((inner_dim & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(q + q_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dout + q_batch) & 15u) == 0u);

    float out_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f; out_acc[nt][2] = 0.0f; out_acc[nt][3] = 0.0f;
    }

    for (uint q0 = q_begin; q0 < q_end; q0 += BQ) {
        vbf16_load_tile<BQ, MAX_D, D_PAD, 256u>(sQ, q + q_batch, q0, q_end, hd, inner_dim, tid, vec8_q);
        vbf16_load_tile<BQ, MAX_D, D_PAD, 256u>(sDO, dout + q_batch, q0, q_end, hd, inner_dim, tid, vec8_q);
        if (tid < BQ) {
            const uint gq = q0 + tid;
            sLSE[tid] = (gq < q_end) ? (__ldg(lse + stat_base + gq) * LOG2E) : INFINITY;
            sDEL[tid] = (gq < q_end) ? __ldg(delta + stat_base + gq) : 0.0f;
        }
        __syncthreads();

        float acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
        }
        const ushort* s_other = (role == 0u) ? sQ : sDO;
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, s_other + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(acc[ni], kv_frag[dk], bf, acc[ni]);
            }
        }

        // role 0 computes P_T and posts it to sPT; role 1 computes dP_T - delta and waits.
        float p_val[K_STEPS][8];
        if (role == 0u) {
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u;
                const uint n1 = n0 + 1u;
                const uint lq00 = n0 * 8u + tid4 * 2u;
                const uint lq01 = lq00 + 1u;
                const uint lq10 = n1 * 8u + tid4 * 2u;
                const uint lq11 = lq10 + 1u;
                const float l00 = sLSE[lq00];
                const float l01 = sLSE[lq01];
                const float l10 = sLSE[lq10];
                const float l11 = sLSE[lq11];
                const bool ok0 = (gk0 < p.k_len);
                const bool ok1 = (gk1 < p.k_len);
                const float p00 = (ok0 && q0 + lq00 < q_end) ? tensa_exp2f(acc[n0][0] * scale_log2e - l00) : 0.0f;
                const float p01 = (ok0 && q0 + lq01 < q_end) ? tensa_exp2f(acc[n0][1] * scale_log2e - l01) : 0.0f;
                const float p10 = (ok1 && q0 + lq00 < q_end) ? tensa_exp2f(acc[n0][2] * scale_log2e - l00) : 0.0f;
                const float p11 = (ok1 && q0 + lq01 < q_end) ? tensa_exp2f(acc[n0][3] * scale_log2e - l01) : 0.0f;
                const float q00 = (ok0 && q0 + lq10 < q_end) ? tensa_exp2f(acc[n1][0] * scale_log2e - l10) : 0.0f;
                const float q01 = (ok0 && q0 + lq11 < q_end) ? tensa_exp2f(acc[n1][1] * scale_log2e - l11) : 0.0f;
                const float q10 = (ok1 && q0 + lq10 < q_end) ? tensa_exp2f(acc[n1][2] * scale_log2e - l10) : 0.0f;
                const float q11 = (ok1 && q0 + lq11 < q_end) ? tensa_exp2f(acc[n1][3] * scale_log2e - l11) : 0.0f;
                p_val[kt][0] = p00; p_val[kt][1] = p01; p_val[kt][2] = p10; p_val[kt][3] = p11;
                p_val[kt][4] = q00; p_val[kt][5] = q01; p_val[kt][6] = q10; p_val[kt][7] = q11;
                sPT[group_id][kt][0][lane] = tensa_f32x2_to_bf16x2(p00, p01);
                sPT[group_id][kt][1][lane] = tensa_f32x2_to_bf16x2(p10, p11);
                sPT[group_id][kt][2][lane] = tensa_f32x2_to_bf16x2(q00, q01);
                sPT[group_id][kt][3][lane] = tensa_f32x2_to_bf16x2(q10, q11);
            }
        }
        __syncthreads();

        uint mat_a[K_STEPS][4];
        if (role == 1u) {
            // role 1 reads P_T for dV = P_T @ dO, and writes (dP_T - delta) back to sPT for role 0!
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                mat_a[kt][0] = sPT[group_id][kt][0][lane];
                mat_a[kt][1] = sPT[group_id][kt][1][lane];
                mat_a[kt][2] = sPT[group_id][kt][2][lane];
                mat_a[kt][3] = sPT[group_id][kt][3][lane];
            }
        }
        __syncthreads();

        if (role == 1u) {
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u;
                const uint n1 = n0 + 1u;
                const uint lq00 = n0 * 8u + tid4 * 2u;
                const uint lq01 = lq00 + 1u;
                const uint lq10 = n1 * 8u + tid4 * 2u;
                const uint lq11 = lq10 + 1u;
                const float d00 = sDEL[lq00];
                const float d01 = sDEL[lq01];
                const float d10 = sDEL[lq10];
                const float d11 = sDEL[lq11];
                sPT[group_id][kt][0][lane] = tensa_f32x2_to_bf16x2(acc[n0][0] - d00, acc[n0][1] - d01);
                sPT[group_id][kt][1][lane] = tensa_f32x2_to_bf16x2(acc[n0][2] - d00, acc[n0][3] - d01);
                sPT[group_id][kt][2][lane] = tensa_f32x2_to_bf16x2(acc[n1][0] - d10, acc[n1][1] - d11);
                sPT[group_id][kt][3][lane] = tensa_f32x2_to_bf16x2(acc[n1][2] - d10, acc[n1][3] - d11);
            }
        }
        __syncthreads();

        if (role == 0u) {
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint r0 = sPT[group_id][kt][0][lane];
                const uint r1 = sPT[group_id][kt][1][lane];
                const uint r2 = sPT[group_id][kt][2][lane];
                const uint r3 = sPT[group_id][kt][3][lane];
                mat_a[kt][0] = tensa_f32x2_to_bf16x2(
                    p_val[kt][0] * bf16_to_f32(static_cast<ushort>(r0 & 0xffffu)),
                    p_val[kt][1] * bf16_to_f32(static_cast<ushort>(r0 >> 16))
                );
                mat_a[kt][1] = tensa_f32x2_to_bf16x2(
                    p_val[kt][2] * bf16_to_f32(static_cast<ushort>(r1 & 0xffffu)),
                    p_val[kt][3] * bf16_to_f32(static_cast<ushort>(r1 >> 16))
                );
                mat_a[kt][2] = tensa_f32x2_to_bf16x2(
                    p_val[kt][4] * bf16_to_f32(static_cast<ushort>(r2 & 0xffffu)),
                    p_val[kt][5] * bf16_to_f32(static_cast<ushort>(r2 >> 16))
                );
                mat_a[kt][3] = tensa_f32x2_to_bf16x2(
                    p_val[kt][6] * bf16_to_f32(static_cast<ushort>(r3 & 0xffffu)),
                    p_val[kt][7] * bf16_to_f32(static_cast<ushort>(r3 >> 16))
                );
            }
        }

        // role 0: dK += dS_T @ Q; role 1: dV += P_T @ dO.
        const ushort* s_rhs = (role == 0u) ? sQ : sDO;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint row_idx = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, s_rhs + row_idx * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(out_acc[nt], mat_a[kt], bf, out_acc[nt]);
            }
        }
        __syncthreads();
    }

    const float mult = (role == 0u) ? p.scale : 1.0f;
    if constexpr (SPLIT_Q) {
        float* dst_base = (role == 0u) ? (dk_f32 + kv_batch) : (dv_f32 + kv_batch);
#pragma unroll
        for (uint nt = 0u; nt < D_TILES; ++nt) {
            const uint gd0 = nt * 8u + tid4 * 2u;
            const uint gd1 = gd0 + 1u;
            if (gk0 < p.k_len) {
                float* dst = dst_base + static_cast<ulong>(gk0) * inner_dim;
                if (gd0 < hd) atomicAdd(dst + gd0, out_acc[nt][0] * mult);
                if (gd1 < hd) atomicAdd(dst + gd1, out_acc[nt][1] * mult);
            }
            if (gk1 < p.k_len) {
                float* dst = dst_base + static_cast<ulong>(gk1) * inner_dim;
                if (gd0 < hd) atomicAdd(dst + gd0, out_acc[nt][2] * mult);
                if (gd1 < hd) atomicAdd(dst + gd1, out_acc[nt][3] * mult);
            }
        }
    } else {
        bf16_t* dst_base = (role == 0u) ? (dk_bf16 + kv_batch) : (dv_bf16 + kv_batch);
#pragma unroll
        for (uint nt = 0u; nt < D_TILES; ++nt) {
            const uint gd0 = nt * 8u + tid4 * 2u;
            const uint gd1 = gd0 + 1u;
            if (gk0 < p.k_len) {
                bf16_t* dst = dst_base + static_cast<ulong>(gk0) * inner_dim;
                if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                    *reinterpret_cast<uint*>(dst + gd0) =
                        tensa_f32x2_to_bf16x2(out_acc[nt][0] * mult, out_acc[nt][1] * mult);
                } else {
                    if (gd0 < hd) dst[gd0] = f32_to_bf16(out_acc[nt][0] * mult);
                    if (gd1 < hd) dst[gd1] = f32_to_bf16(out_acc[nt][1] * mult);
                }
            }
            if (gk1 < p.k_len) {
                bf16_t* dst = dst_base + static_cast<ulong>(gk1) * inner_dim;
                if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                    *reinterpret_cast<uint*>(dst + gd0) =
                        tensa_f32x2_to_bf16x2(out_acc[nt][2] * mult, out_acc[nt][3] * mult);
                } else {
                    if (gd0 < hd) dst[gd0] = f32_to_bf16(out_acc[nt][2] * mult);
                    if (gd1 < hd) dst[gd1] = f32_to_bf16(out_acc[nt][3] * mult);
                }
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 2) vbf16_mha_sdpa_bwd_dkv_d32(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    bf16_t* dk,
    bf16_t* dv,
    Vbf16SdpaParams p
) {
    vbf16_fa2_bwd_dkv_split_impl<32u, 64u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, threadgroup_position_in_grid(), 1u
    );
}

TENSA_KERNEL_BOUNDS(256, 2) vbf16_mha_sdpa_bwd_dkv_d64(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    bf16_t* dk,
    bf16_t* dv,
    Vbf16SdpaParams p
) {
    vbf16_fa2_bwd_dkv_split_impl<64u, 64u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, threadgroup_position_in_grid(), 1u
    );
}

TENSA_KERNEL_BOUNDS(256, 1) vbf16_mha_sdpa_bwd_dkv_d128(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    bf16_t* dk,
    bf16_t* dv,
    Vbf16SdpaParams p
) {
    vbf16_fa2_bwd_dkv_split_impl<128u, 64u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, threadgroup_position_in_grid(), 1u
    );
}

TENSA_KERNEL_BOUNDS(256, 1) vbf16_mha_sdpa_bwd_dkv_d128_splitq(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    float* dk_f32,
    float* dv_f32,
    Vbf16SdpaParams p,
    uint split_count
) {
    vbf16_fa2_bwd_dkv_split_impl<128u, 64u, true>(
        q, k, v, dout, lse, delta, nullptr, nullptr, dk_f32, dv_f32, p, threadgroup_position_in_grid(), split_count
    );
}

TENSA_KERNEL_BOUNDS(256, 1) vbf16_mha_sdpa_bwd_dkv_d256(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    bf16_t* dk,
    bf16_t* dv,
    Vbf16SdpaParams p
) {
    vbf16_fa2_bwd_dkv_split_impl<256u, 32u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, threadgroup_position_in_grid(), 1u
    );
}

TENSA_KERNEL_BOUNDS(256, 1) vbf16_mha_sdpa_bwd_dkv_d256_splitq(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* dout,
    const float* lse,
    const float* delta,
    float* dk_f32,
    float* dv_f32,
    Vbf16SdpaParams p,
    uint split_count
) {
    vbf16_fa2_bwd_dkv_split_impl<256u, 32u, true>(
        q, k, v, dout, lse, delta, nullptr, nullptr, dk_f32, dv_f32, p, threadgroup_position_in_grid(), split_count
    );
}

// ---------------------------------------------------------------------------
// 8. Wave 3: Zero-Materialization Implicit GEMM 3x3 s1 p1 NHWC BF16 Conv2d
//    - Forward (`Y = alpha * Conv3x3(X, W) + bias + beta * Y`, fused act)
//    - Backward dX (`dX = alpha * Conv3x3_BwdDx(dY, W) + beta * dX`)
//    - Backward dW (`dW_f32 += alpha * Conv3x3_BwdDw(dY, X)`)
//    Eliminates 9x HBM3 `im2col`/`col2im` scratch writes and reads!
// ---------------------------------------------------------------------------

struct Vbf16ImplicitConvParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint h;
    uint w;
    uint has_bias;
    uint act_mode;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid: `(ceil(c_out / 64), ceil(w / 8), batch * ceil(h / 8))`, Block: `(128, 1, 1)`.
// Requires `c_in % 16 == 0` and `c_out % 8 == 0` (every hidden/LoRA 3x3 conv).
TENSA_KERNEL_BOUNDS(128, 4) vbf16_conv2d_3x3_s1_nhwc_implicit_fwd(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w_nhwc,
    const bf16_t* bias,
    bf16_t* y,
    Vbf16ImplicitConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint n0 = tgid.x * 64u;
    const uint w0 = tgid.y * 8u;
    const uint th_blocks = (p.h + 7u) >> 3;
    const uint b = tgid.z / th_blocks;
    const uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (n0 >= p.c_out || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    // 10x10 spatial halo x 16 channels (stride 24 ushort for bank-conflict-free ldmatrix): 4.8 KiB.
    __shared__ __align__(16) ushort sX[100 * 24];
    // Double-buffered 64 output channels x 16 input channels (stride 24 ushort): 6.0 KiB.
    __shared__ __align__(16) ushort sW[2][64 * 24];

    const bf16_t* x_b = x + static_cast<ulong>(b) * p.h * p.w * p.c_in;
    const ulong w_row_stride = 9ull * p.c_in;
    const uint m_ldm = warp_id * 16u + ldm_r16;
    const uint ldm_lh = m_ldm >> 3;
    const uint ldm_lw = m_ldm & 7u;

    float acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint wn = tid >> 1;
    const uint w_half8 = tid & 1u;
    const uint w_oc = n0 + wn;
    auto prefetch_w = [&](uint stage, uint tap, uint ic0) {
        ushort* dst = sW[stage] + wn * 24u + (w_half8 << 3);
        if (w_oc < p.c_out) {
            const ulong w_off = static_cast<ulong>(w_oc) * w_row_stride
                + static_cast<ulong>(tap) * p.c_in + ic0 + (w_half8 << 3);
            vbf16_cp_async_16(dst, w_nhwc + w_off);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    for (uint ic0 = 0u; ic0 < p.c_in; ic0 += 16u) {
        // Async-load 10x10 halo x 16 channels + tap 0 weights together!
        for (uint idx = tid; idx < 200u; idx += 128u) {
            const uint pix = idx >> 1;
            const uint half8 = idx & 1u;
            const uint hh = pix / 10u;
            const uint hw = pix - hh * 10u;
            const int gh = static_cast<int>(h0 + hh) - 1;
            const int gw = static_cast<int>(w0 + hw) - 1;
            ushort* dst = sX + pix * 24u + (half8 << 3);
            if (gh >= 0 && gh < static_cast<int>(p.h) && gw >= 0 && gw < static_cast<int>(p.w)) {
                const ulong x_off = (static_cast<ulong>(gh) * p.w + static_cast<ulong>(gw)) * p.c_in
                    + ic0 + (half8 << 3);
                vbf16_cp_async_16(dst, x_b + x_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        prefetch_w(0u, 0u, ic0);
        vbf16_cp_async_commit();
        vbf16_cp_async_wait<0>();
        __syncthreads();

        // Stream 9 filter taps with 2-stage cp.async weight prefetching!
#pragma unroll
        for (uint tap = 0u; tap < 9u; ++tap) {
            const uint cur = tap & 1u;
            if (tap + 1u < 9u) {
                prefetch_w(cur ^ 1u, tap + 1u, ic0);
                vbf16_cp_async_commit();
            }
            const uint kh = tap / 3u;
            const uint kw = tap - kh * 3u;
            uint af[4];
            const uint halo_row = (ldm_lh + kh) * 10u + (ldm_lw + kw);
            tensa_ldmatrix_x4(af, sX + halo_row * 24u + ldm_c_sub);
#pragma unroll
            for (uint nt = 0u; nt < 8u; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, sW[cur] + (nt * 8u + ldm_r8) * 24u + ldm_sub * 8u);
                tensa_mma_m16n8k16_bf16(acc[nt], af, bf, acc[nt]);
            }
            if (tap + 1u < 9u) {
                vbf16_cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    const uint m0 = warp_id * 16u + gid;
    const uint m1 = m0 + 8u;
    const uint oh0 = h0 + (m0 >> 3);
    const uint ow0 = w0 + (m0 & 7u);
    const uint oh1 = h0 + (m1 >> 3);
    const uint ow1 = w0 + (m1 & 7u);
    const bool ok0 = (oh0 < p.h && ow0 < p.w);
    const bool ok1 = (oh1 < p.h && ow1 < p.w);
    bf16_t* y_b = y + static_cast<ulong>(b) * p.h * p.w * p.c_out;

#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint oc0 = n0 + nt * 8u + tid4 * 2u;
        const uint oc1 = oc0 + 1u;
        if (oc0 >= p.c_out) continue;
        const float b0 = (p.has_bias != 0u) ? bf16_to_f32(__ldg(bias + oc0)) : 0.0f;
        const float b1 = (p.has_bias != 0u && oc1 < p.c_out) ? bf16_to_f32(__ldg(bias + oc1)) : 0.0f;
        if (ok0) {
            bf16_t* dst = y_b + (static_cast<ulong>(oh0) * p.w + ow0) * p.c_out + oc0;
            float v0 = fmaf(p.alpha, acc[nt][0], b0);
            float v1 = fmaf(p.alpha, acc[nt][1], b1);
            if (p.beta != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            v0 = vbf16_apply_act(v0, p.act_mode);
            v1 = vbf16_apply_act(v1, p.act_mode);
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
        if (ok1) {
            bf16_t* dst = y_b + (static_cast<ulong>(oh1) * p.w + ow1) * p.c_out + oc0;
            float v0 = fmaf(p.alpha, acc[nt][2], b0);
            float v1 = fmaf(p.alpha, acc[nt][3], b1);
            if (p.beta != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            v0 = vbf16_apply_act(v0, p.act_mode);
            v1 = vbf16_apply_act(v1, p.act_mode);
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
    }
}

// Backward dX: `dX[b, ih, iw, ic] = beta * dX + alpha * sum_{fkh,fkw,oc} dY[b, ih+fkh-1, iw+fkw-1, oc] * W[oc, 8-ftap, ic]`.
// Grid: `(ceil(c_in / 64), ceil(w / 8), batch * ceil(h / 8))`, Block: `(128, 1, 1)`.
// Requires `c_out % 16 == 0` and `c_in % 8 == 0`.
TENSA_KERNEL_BOUNDS(128, 4) vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const bf16_t* w_nhwc,
    bf16_t* dx,
    Vbf16ImplicitConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ic_base = tgid.x * 64u;
    const uint w0 = tgid.y * 8u;
    const uint th_blocks = (p.h + 7u) >> 3;
    const uint b = tgid.z / th_blocks;
    const uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (ic_base >= p.c_in || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    // 10x10 spatial halo of dY x 16 oc channels (stride 24): 4.8 KiB.
    __shared__ __align__(16) ushort sdY[100 * 24];
    // Double-buffered 16 oc rows x 64 ic cols (stride 72): 4.6 KiB.
    __shared__ __align__(16) ushort sW[2][16 * 72];

    const bf16_t* dy_b = dy + static_cast<ulong>(b) * p.h * p.w * p.c_out;
    const ulong w_row_stride = 9ull * p.c_in;
    const uint m_ldm = warp_id * 16u + ldm_r16;
    const uint ldm_lh = m_ldm >> 3;
    const uint ldm_lw = m_ldm & 7u;

    float acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint loc = tid >> 3;
    const uint ic_v = tid & 7u;
    const uint gic = ic_base + (ic_v << 3);
    auto prefetch_w = [&](uint stage, uint ftap, uint oc0) {
        ushort* dst = sW[stage] + loc * 72u + (ic_v << 3);
        const uint w_tap = 8u - ftap;
        if (gic < p.c_in) {
            const ulong w_off = static_cast<ulong>(oc0 + loc) * w_row_stride
                + static_cast<ulong>(w_tap) * p.c_in + gic;
            vbf16_cp_async_16(dst, w_nhwc + w_off);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    for (uint oc0 = 0u; oc0 < p.c_out; oc0 += 16u) {
        for (uint idx = tid; idx < 200u; idx += 128u) {
            const uint pix = idx >> 1;
            const uint half8 = idx & 1u;
            const uint hh = pix / 10u;
            const uint hw = pix - hh * 10u;
            const int gh = static_cast<int>(h0 + hh) - 1;
            const int gw = static_cast<int>(w0 + hw) - 1;
            ushort* dst = sdY + pix * 24u + (half8 << 3);
            if (gh >= 0 && gh < static_cast<int>(p.h) && gw >= 0 && gw < static_cast<int>(p.w)) {
                const ulong dy_off = (static_cast<ulong>(gh) * p.w + static_cast<ulong>(gw)) * p.c_out
                    + oc0 + (half8 << 3);
                vbf16_cp_async_16(dst, dy_b + dy_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        prefetch_w(0u, 0u, oc0);
        vbf16_cp_async_commit();
        vbf16_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (uint ftap = 0u; ftap < 9u; ++ftap) {
            const uint cur = ftap & 1u;
            if (ftap + 1u < 9u) {
                prefetch_w(cur ^ 1u, ftap + 1u, oc0);
                vbf16_cp_async_commit();
            }
            const uint fkh = ftap / 3u;
            const uint fkw = ftap - fkh * 3u;
            uint af[4];
            const uint halo_row = (ldm_lh + fkh) * 10u + (ldm_lw + fkw);
            tensa_ldmatrix_x4(af, sdY + halo_row * 24u + ldm_c_sub);
#pragma unroll
            for (uint nt = 0u; nt < 8u; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sW[cur] + ldm_r16 * 72u + nt * 8u);
                tensa_mma_m16n8k16_bf16(acc[nt], af, bf, acc[nt]);
            }
            if (ftap + 1u < 9u) {
                vbf16_cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    const uint m0 = warp_id * 16u + gid;
    const uint m1 = m0 + 8u;
    const uint ih0 = h0 + (m0 >> 3);
    const uint iw0 = w0 + (m0 & 7u);
    const uint ih1 = h0 + (m1 >> 3);
    const uint iw1 = w0 + (m1 & 7u);
    const bool ok0 = (ih0 < p.h && iw0 < p.w);
    const bool ok1 = (ih1 < p.h && iw1 < p.w);
    bf16_t* dx_b = dx + static_cast<ulong>(b) * p.h * p.w * p.c_in;

#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint gic0 = ic_base + nt * 8u + tid4 * 2u;
        if (gic0 >= p.c_in) continue;
        if (ok0) {
            bf16_t* dst = dx_b + (static_cast<ulong>(ih0) * p.w + iw0) * p.c_in + gic0;
            float v0 = p.alpha * acc[nt][0];
            float v1 = p.alpha * acc[nt][1];
            if (p.beta != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
        if (ok1) {
            bf16_t* dst = dx_b + (static_cast<ulong>(ih1) * p.w + iw1) * p.c_in + gic0;
            float v0 = p.alpha * acc[nt][2];
            float v1 = p.alpha * acc[nt][3];
            if (p.beta != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
    }
}

// Backward dW (FP32 accumulation):
//   `dW_f32[oc, tap, ic] += alpha * sum_{b, oh, ow} dY[b, oh, ow, oc] * X[b, oh+kh-1, ow+kw-1, ic]`
// Streams `(oh, ow)` in chunks of 16 pixels per batch element (split across `batch`),
// accumulating into registers with BF16 Tensor Cores and doing 1 final `atomicAdd` per batch item!
// Grid: `(ceil(c_in / 64), 9 * ceil(c_out / 64), batch)`, Block: `(128, 1, 1)`.
// Requires `c_in % 8 == 0` and `c_out % 8 == 0` (used for LoRA `dA` with `c_out = rank = 64`!).
TENSA_KERNEL_BOUNDS(128, 4) vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dw(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const bf16_t* x,
    float* dw_f32,
    Vbf16ImplicitConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ic0 = tgid.x * 64u;
    const uint oc_blocks = (p.c_out + 63u) >> 6;
    const uint tap = tgid.y / oc_blocks;
    const uint oc0 = (tgid.y - tap * oc_blocks) * 64u;
    const uint b = tgid.z;
    if (ic0 >= p.c_in || tap >= 9u || oc0 >= p.c_out || b >= p.batch) return;

    const int kh_off = static_cast<int>(tap / 3u) - 1;
    const int kw_off = static_cast<int>(tap % 3u) - 1;
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    // 16 spatial pixels x 64 oc cols (stride 72) + 16 spatial pixels x 64 ic cols (stride 72) = 4.6 KiB.
    __shared__ __align__(16) ushort sdY[16 * 72];
    __shared__ __align__(16) ushort sX[16 * 72];

    const uint hw = p.h * p.w;
    const bf16_t* dy_b = dy + static_cast<ulong>(b) * hw * p.c_out;
    const bf16_t* x_b = x + static_cast<ulong>(b) * hw * p.c_in;

    float acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint lp = tid >> 3;    // 0..15 (pixel in 16-pixel K-slice)
    const uint cv = tid & 7u;    // 0..7  (uint4 vector across 64 channels)
    const uint goc = oc0 + (cv << 3);
    const uint gic = ic0 + (cv << 3);

    for (uint pix0 = 0u; pix0 < hw; pix0 += 16u) {
        const uint pix = pix0 + lp;
        uint4 dyv = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (pix < hw) {
            if (goc < p.c_out) {
                dyv = __ldg(reinterpret_cast<const uint4*>(dy_b + static_cast<ulong>(pix) * p.c_out + goc));
            }
            const uint oh = pix / p.w;
            const uint ow = pix - oh * p.w;
            const int ih = static_cast<int>(oh) + kh_off;
            const int iw = static_cast<int>(ow) + kw_off;
            if (ih >= 0 && ih < static_cast<int>(p.h) && iw >= 0 && iw < static_cast<int>(p.w) && gic < p.c_in) {
                const ulong x_pix = static_cast<ulong>(ih) * p.w + static_cast<ulong>(iw);
                xv = __ldg(reinterpret_cast<const uint4*>(x_b + x_pix * p.c_in + gic));
            }
        }
        *reinterpret_cast<uint4*>(sdY + lp * 72u + (cv << 3)) = dyv;
        *reinterpret_cast<uint4*>(sX + lp * 72u + (cv << 3)) = xv;
        __syncthreads();

        // Warp `warp_id` computes 16 rows of `oc` (`warp_id*16..+16`) x 64 cols of `ic`.
        // `A[oc=0..15, pix=0..15] = sdY[pix, oc]`: for `ldmatrix.m8n8.x4.trans`,
        // matrix 0 (lanes 0..7): pix=0..7, oc=+0; matrix 1 (lanes 8..15): pix=0..7, oc=+8;
        // matrix 2 (lanes 16..23): pix=8..15, oc=+0; matrix 3 (lanes 24..31): pix=8..15, oc=+8.
        const uint dy_pix = ((lane >> 4) * 8u) + (lane & 7u);
        const uint dy_oc = warp_id * 16u + (((lane >> 3) & 1u) * 8u);
        uint af[4];
        tensa_ldmatrix_x4_trans(af, sdY + dy_pix * 72u + dy_oc);
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            uint bf[2];
            tensa_ldmatrix_x2_trans(bf, sX + ldm_r16 * 72u + nt * 8u);
            tensa_mma_m16n8k16_bf16(acc[nt], af, bf, acc[nt]);
        }
        __syncthreads();
    }

    const uint oc_r0 = oc0 + warp_id * 16u + gid;
    const uint oc_r1 = oc_r0 + 8u;
    const ulong w_row_stride = 9ull * p.c_in;
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint ic_c0 = ic0 + nt * 8u + tid4 * 2u;
        const uint ic_c1 = ic_c0 + 1u;
        if (oc_r0 < p.c_out) {
            float* dst = dw_f32 + static_cast<ulong>(oc_r0) * w_row_stride + static_cast<ulong>(tap) * p.c_in;
            if (ic_c0 < p.c_in) atomicAdd(dst + ic_c0, p.alpha * acc[nt][0]);
            if (ic_c1 < p.c_in) atomicAdd(dst + ic_c1, p.alpha * acc[nt][1]);
        }
        if (oc_r1 < p.c_out) {
            float* dst = dw_f32 + static_cast<ulong>(oc_r1) * w_row_stride + static_cast<ulong>(tap) * p.c_in;
            if (ic_c0 < p.c_in) atomicAdd(dst + ic_c0, p.alpha * acc[nt][2]);
            if (ic_c1 < p.c_in) atomicAdd(dst + ic_c1, p.alpha * acc[nt][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Wave 4A: Full-Step Zero-Sync Device-Side Optimizer Control
//    `step_ctrl_f32` layout (10 floats):
//      [0]=lr, [1]=weight_decay, [2]=bc1, [3]=bc2, [4]=max_grad_norm,
//      [5]=inv_grad_accum, [6]=ema_decay, [7]=beta1(0.9), [8]=out_gnorm, [9]=out_eff_scale
// ---------------------------------------------------------------------------

// Single-block reducer: reads `partial_sq[0..blocks]`, writes `gnorm` & `eff_grad_scale` into
// `step_ctrl_f32[8..10]` directly on GPU (zero CPU-GPU sync inside CUDA Graph!).
TENSA_KERNEL vbf16_reduce_grad_norm_clip(
    TENSA_GRID_PARAM,
    const float* partial_sq,
    float* step_ctrl_f32,
    uint blocks
) {
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    float sum = 0.0f;
    for (uint i = tid; i < blocks; i += 256u) {
        sum += __ldg(partial_sq + i);
    }
    sum = simd_sum(sum);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? sm[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) {
            const float inv_acc = step_ctrl_f32[5];
            const float max_norm = step_ctrl_f32[4];
            const float raw_gnorm = sqrtf(fmaxf(w, 0.0f)) * inv_acc;
            const float clip = (max_norm > 0.0f && raw_gnorm > max_norm)
                ? (max_norm / (raw_gnorm + 1e-6f))
                : 1.0f;
            step_ctrl_f32[8] = raw_gnorm;
            step_ctrl_f32[9] = inv_acc * clip;
        }
    }
}

// Fused FP32 AdamW + EMA + zero_grad + BF16 shadow sync reading dynamic LR/clip from `step_ctrl_f32`.
// Enables capturing the ENTIRE training step (fwd + loss + bwd + grad_norm + optimizer) in 1 Graph!
TENSA_KERNEL vbf16_adamw_ema_sync_bf16_dev_ctrl(
    TENSA_GRID_PARAM,
    float* params_f32,
    float* grads_f32,
    float* m_f32,
    float* v_f32,
    float* ema_f32,
    bf16_t* params_bf16,
    const float* step_ctrl_f32,
    uint count
) {
    const uint idx = thread_position_in_grid().x;
    if (idx >= count) return;
    const float lr = __ldg(step_ctrl_f32 + 0);
    const float wd = __ldg(step_ctrl_f32 + 1);
    const float bc1 = __ldg(step_ctrl_f32 + 2);
    const float bc2 = __ldg(step_ctrl_f32 + 3);
    const float ema_decay = __ldg(step_ctrl_f32 + 6);
    const float eff_scale = __ldg(step_ctrl_f32 + 9);
    const float g = grads_f32[idx] * eff_scale;
    grads_f32[idx] = 0.0f;

    float w = params_f32[idx];
    const float m = fmaf(0.9f, m_f32[idx], 0.1f * g);
    const float v = fmaf(0.999f, v_f32[idx], 0.001f * g * g);
    m_f32[idx] = m;
    v_f32[idx] = v;
    const float m_hat = m / bc1;
    const float v_hat = v / bc2;
    w = w * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + 1e-8f));
    params_f32[idx] = w;
    params_bf16[idx] = f32_to_bf16(w);
    ema_f32[idx] = fmaf(ema_decay, ema_f32[idx], (1.0f - ema_decay) * w);
}

// ---------------------------------------------------------------------------
// 10. Wave 4B: Horizontal Dual-Branch LoRA Implicit GEMM 3x3 Conv2d
//     Reads `X` halo ONCE into SMEM to compute BOTH `Y_base = Conv(X, W) + bias`
//     AND `H_lora = Conv(X, A)` (rank <= 64, single launch -> 0 redundant X reads!).
//     Grid: `(ceil(c_out / 64), ceil(w / 8), batch * ceil(h / 8))`, Block: `(128, 1, 1)`.
// ---------------------------------------------------------------------------

struct Vbf16DualConvParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint rank;
    uint h;
    uint w;
    uint has_bias;
    float beta_dx;
};

TENSA_KERNEL_BOUNDS(128, 3) vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_dual(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w_nhwc,
    const bf16_t* bias,
    const bf16_t* lora_a_nhwc,
    bf16_t* y_out,
    bf16_t* h_out,
    Vbf16DualConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint bx = tgid.x;
    const uint n0 = bx * 64u;
    const uint w0 = tgid.y * 8u;
    const uint th_blocks = (p.h + 7u) >> 3;
    const uint b = tgid.z / th_blocks;
    const uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (n0 >= p.c_out || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    const bool do_lora = (bx == 0u && p.rank > 0u && p.rank <= 64u);
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    __shared__ __align__(16) ushort sX[100 * 24];
    __shared__ __align__(16) ushort sW[64 * 24];

    const bf16_t* x_b = x + static_cast<ulong>(b) * p.h * p.w * p.c_in;
    const ulong w_row_stride = 9ull * p.c_in;
    const uint m_ldm = warp_id * 16u + ldm_r16;
    const uint ldm_lh = m_ldm >> 3;
    const uint ldm_lw = m_ldm & 7u;

    float acc_y[8][4];
    float acc_h[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc_y[nt][0] = 0.0f; acc_y[nt][1] = 0.0f; acc_y[nt][2] = 0.0f; acc_y[nt][3] = 0.0f;
        acc_h[nt][0] = 0.0f; acc_h[nt][1] = 0.0f; acc_h[nt][2] = 0.0f; acc_h[nt][3] = 0.0f;
    }

    const uint wn = tid >> 1;
    const uint w_half8 = tid & 1u;

    for (uint ic0 = 0u; ic0 < p.c_in; ic0 += 16u) {
        // Load 10x10 halo of X ONCE for both W_base AND lora_A!
        for (uint idx = tid; idx < 200u; idx += 128u) {
            const uint pix = idx >> 1;
            const uint half8 = idx & 1u;
            const uint hh = pix / 10u;
            const uint hw = pix - hh * 10u;
            const int gh = static_cast<int>(h0 + hh) - 1;
            const int gw = static_cast<int>(w0 + hw) - 1;
            ushort* dst = sX + pix * 24u + (half8 << 3);
            if (gh >= 0 && gh < static_cast<int>(p.h) && gw >= 0 && gw < static_cast<int>(p.w)) {
                const ulong x_off = (static_cast<ulong>(gh) * p.w + static_cast<ulong>(gw)) * p.c_in
                    + ic0 + (half8 << 3);
                vbf16_cp_async_16(dst, x_b + x_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        vbf16_cp_async_commit();
        vbf16_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (uint tap = 0u; tap < 9u; ++tap) {
            const uint kh = tap / 3u;
            const uint kw = tap - kh * 3u;
            uint af[4];
            const uint halo_row = (ldm_lh + kh) * 10u + (ldm_lw + kw);
            tensa_ldmatrix_x4(af, sX + halo_row * 24u + ldm_c_sub);

            // Branch 1: W_base
            {
                const uint oc = n0 + wn;
                ushort* dst = sW + wn * 24u + (w_half8 << 3);
                if (oc < p.c_out) {
                    const ulong w_off = static_cast<ulong>(oc) * w_row_stride
                        + static_cast<ulong>(tap) * p.c_in + ic0 + (w_half8 << 3);
                    vbf16_cp_async_16(dst, w_nhwc + w_off);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
                vbf16_cp_async_commit();
                vbf16_cp_async_wait<0>();
                __syncthreads();
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    uint bf[2];
                    tensa_ldmatrix_x2(bf, sW + (nt * 8u + ldm_r8) * 24u + ldm_sub * 8u);
                    tensa_mma_m16n8k16_bf16(acc_y[nt], af, bf, acc_y[nt]);
                }
                __syncthreads();
            }

            // Branch 2: lora_A reusing the exact same `af` registers & SMEM halo (zero X reads!).
            if (do_lora) {
                ushort* dst = sW + wn * 24u + (w_half8 << 3);
                if (wn < p.rank) {
                    const ulong a_off = static_cast<ulong>(wn) * w_row_stride
                        + static_cast<ulong>(tap) * p.c_in + ic0 + (w_half8 << 3);
                    vbf16_cp_async_16(dst, lora_a_nhwc + a_off);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
                vbf16_cp_async_commit();
                vbf16_cp_async_wait<0>();
                __syncthreads();
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    uint bf[2];
                    tensa_ldmatrix_x2(bf, sW + (nt * 8u + ldm_r8) * 24u + ldm_sub * 8u);
                    tensa_mma_m16n8k16_bf16(acc_h[nt], af, bf, acc_h[nt]);
                }
                __syncthreads();
            }
        }
    }

    const uint m0 = warp_id * 16u + gid;
    const uint m1 = m0 + 8u;
    const uint oh0 = h0 + (m0 >> 3);
    const uint ow0 = w0 + (m0 & 7u);
    const uint oh1 = h0 + (m1 >> 3);
    const uint ow1 = w0 + (m1 & 7u);
    const bool ok0 = (oh0 < p.h && ow0 < p.w);
    const bool ok1 = (oh1 < p.h && ow1 < p.w);
    bf16_t* y_b = y_out + static_cast<ulong>(b) * p.h * p.w * p.c_out;

#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint oc0 = n0 + nt * 8u + tid4 * 2u;
        const uint oc1 = oc0 + 1u;
        if (oc0 >= p.c_out) continue;
        const float b0 = (p.has_bias != 0u) ? bf16_to_f32(__ldg(bias + oc0)) : 0.0f;
        const float b1 = (p.has_bias != 0u && oc1 < p.c_out) ? bf16_to_f32(__ldg(bias + oc1)) : 0.0f;
        if (ok0) {
            bf16_t* dst = y_b + (static_cast<ulong>(oh0) * p.w + ow0) * p.c_out + oc0;
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(acc_y[nt][0] + b0, acc_y[nt][1] + b1);
        }
        if (ok1) {
            bf16_t* dst = y_b + (static_cast<ulong>(oh1) * p.w + ow1) * p.c_out + oc0;
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(acc_y[nt][2] + b0, acc_y[nt][3] + b1);
        }
    }

    if (do_lora) {
        bf16_t* h_b = h_out + static_cast<ulong>(b) * p.h * p.w * p.rank;
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            const uint r0 = nt * 8u + tid4 * 2u;
            if (r0 >= p.rank) continue;
            if (ok0) {
                bf16_t* dst = h_b + (static_cast<ulong>(oh0) * p.w + ow0) * p.rank + r0;
                *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(acc_h[nt][0], acc_h[nt][1]);
            }
            if (ok1) {
                bf16_t* dst = h_b + (static_cast<ulong>(oh1) * p.w + ow1) * p.rank + r0;
                *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(acc_h[nt][2], acc_h[nt][3]);
            }
        }
    }
}

// Fused Dual-Branch Backward dX: `dX = beta_dx * dX + ConvBwdDx(dY, W) + ConvBwdDx(dh, A)`
// in ONE single launch (eliminates 70 launches + intermediate dX write/read roundtrip!).
TENSA_KERNEL_BOUNDS(128, 4) vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx_dual(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const bf16_t* w_nhwc,
    const bf16_t* dh,
    const bf16_t* lora_a_nhwc,
    bf16_t* dx,
    Vbf16DualConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ic_base = tgid.x * 64u;
    const uint w0 = tgid.y * 8u;
    const uint th_blocks = (p.h + 7u) >> 3;
    const uint b = tgid.z / th_blocks;
    const uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (ic_base >= p.c_in || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    __shared__ __align__(16) ushort sdY[100 * 24];
    __shared__ __align__(16) ushort sW[2][16 * 72];

    const ulong w_row_stride = 9ull * p.c_in;
    const uint m_ldm = warp_id * 16u + ldm_r16;
    const uint ldm_lh = m_ldm >> 3;
    const uint ldm_lw = m_ldm & 7u;
    const uint loc = tid >> 3;
    const uint ic_v = tid & 7u;
    const uint gic = ic_base + (ic_v << 3);

    float acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    auto accum_branch = [&](const bf16_t* grad_in, const bf16_t* filt, uint c_grad) {
        const bf16_t* gb = grad_in + static_cast<ulong>(b) * p.h * p.w * c_grad;
        auto prefetch_w = [&](uint stage, uint ftap, uint oc0) {
            ushort* dst = sW[stage] + loc * 72u + (ic_v << 3);
            const uint w_tap = 8u - ftap;
            if (gic < p.c_in) {
                const ulong w_off = static_cast<ulong>(oc0 + loc) * w_row_stride
                    + static_cast<ulong>(w_tap) * p.c_in + gic;
                vbf16_cp_async_16(dst, filt + w_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        };
        for (uint oc0 = 0u; oc0 < c_grad; oc0 += 16u) {
            for (uint idx = tid; idx < 200u; idx += 128u) {
                const uint pix = idx >> 1;
                const uint half8 = idx & 1u;
                const uint hh = pix / 10u;
                const uint hw = pix - hh * 10u;
                const int gh = static_cast<int>(h0 + hh) - 1;
                const int gw = static_cast<int>(w0 + hw) - 1;
                ushort* dst = sdY + pix * 24u + (half8 << 3);
                if (gh >= 0 && gh < static_cast<int>(p.h) && gw >= 0 && gw < static_cast<int>(p.w)) {
                    const ulong goff = (static_cast<ulong>(gh) * p.w + static_cast<ulong>(gw)) * c_grad
                        + oc0 + (half8 << 3);
                    vbf16_cp_async_16(dst, gb + goff);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            prefetch_w(0u, 0u, oc0);
            vbf16_cp_async_commit();
            vbf16_cp_async_wait<0>();
            __syncthreads();
#pragma unroll
            for (uint ftap = 0u; ftap < 9u; ++ftap) {
                const uint cur = ftap & 1u;
                if (ftap + 1u < 9u) {
                    prefetch_w(cur ^ 1u, ftap + 1u, oc0);
                    vbf16_cp_async_commit();
                }
                const uint fkh = ftap / 3u;
                const uint fkw = ftap - fkh * 3u;
                uint af[4];
                const uint halo_row = (ldm_lh + fkh) * 10u + (ldm_lw + fkw);
                tensa_ldmatrix_x4(af, sdY + halo_row * 24u + ldm_c_sub);
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    uint bf[2];
                    tensa_ldmatrix_x2_trans(bf, sW[cur] + ldm_r16 * 72u + nt * 8u);
                    tensa_mma_m16n8k16_bf16(acc[nt], af, bf, acc[nt]);
                }
                if (ftap + 1u < 9u) {
                    vbf16_cp_async_wait<0>();
                }
                __syncthreads();
            }
        }
    };

    accum_branch(dy, w_nhwc, p.c_out);
    if (p.rank > 0u) {
        accum_branch(dh, lora_a_nhwc, p.rank);
    }

    const uint m0 = warp_id * 16u + gid;
    const uint m1 = m0 + 8u;
    const uint ih0 = h0 + (m0 >> 3);
    const uint iw0 = w0 + (m0 & 7u);
    const uint ih1 = h0 + (m1 >> 3);
    const uint iw1 = w0 + (m1 & 7u);
    const bool ok0 = (ih0 < p.h && iw0 < p.w);
    const bool ok1 = (ih1 < p.h && iw1 < p.w);
    bf16_t* dx_b = dx + static_cast<ulong>(b) * p.h * p.w * p.c_in;

#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint gic0 = ic_base + nt * 8u + tid4 * 2u;
        if (gic0 >= p.c_in) continue;
        if (ok0) {
            bf16_t* dst = dx_b + (static_cast<ulong>(ih0) * p.w + iw0) * p.c_in + gic0;
            float v0 = acc[nt][0];
            float v1 = acc[nt][1];
            if (p.beta_dx != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
        if (ok1) {
            bf16_t* dst = dx_b + (static_cast<ulong>(ih1) * p.w + iw1) * p.c_in + gic0;
            float v0 = acc[nt][2];
            float v1 = acc[nt][3];
            if (p.beta_dx != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Wave 4C: Vectorized bf16x2 Deformable Conv Forward & Hopper SM90 Atomic Backward
// ---------------------------------------------------------------------------

// Vectorized 2xBF16 (`c_in % 2 == 0`): halves offset loads & bilinear coordinate math!
TENSA_KERNEL vbf16_deform_im2col_nhwc_3x3_vec2(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* offset,
    bf16_t* col,
    Vbf16DeformParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c2 = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    const uint c_pairs = p.c_in >> 1;
    if (c2 >= c_pairs || ow >= p.w || boh >= p.batch * p.h) return;

    const uint b = boh / p.h;
    const uint oh = boh - b * p.h;
    const ulong pix = static_cast<ulong>(boh) * p.w + ow;
    const bf16_t* off_p = offset + pix * 18ull;
    const uint* x_b = reinterpret_cast<const uint*>(x + static_cast<ulong>(b) * p.h * p.w * p.c_in);
    uint* col_row = reinterpret_cast<uint*>(col + pix * (9ull * p.c_in));
    const int ih_max = static_cast<int>(p.h);
    const int iw_max = static_cast<int>(p.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        const int kh_i = static_cast<int>(tap / 3u) - 1;
        const int kw_i = static_cast<int>(tap % 3u) - 1;
        const float py = static_cast<float>(static_cast<int>(oh) + kh_i)
            + bf16_to_f32(__ldg(off_p + tap * 2u));
        const float px = static_cast<float>(static_cast<int>(ow) + kw_i)
            + bf16_to_f32(__ldg(off_p + tap * 2u + 1u));
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (py > -1.0f && py < static_cast<float>(ih_max)
            && px > -1.0f && px < static_cast<float>(iw_max)) {
            const int y0 = static_cast<int>(floorf(py));
            const int x0 = static_cast<int>(floorf(px));
            const int y1 = y0 + 1;
            const int x1 = x0 + 1;
            const float ly = py - static_cast<float>(y0);
            const float lx = px - static_cast<float>(x0);
            const float hy = 1.0f - ly;
            const float hx = 1.0f - lx;
            auto acc_pix = [&](int yy, int xx, float w) {
                if (yy >= 0 && yy < ih_max && xx >= 0 && xx < iw_max) {
                    const uint raw = __ldg(
                        x_b + (static_cast<ulong>(yy) * p.w + static_cast<ulong>(xx)) * c_pairs + c2
                    );
                    v0 = fmaf(w, bf16_to_f32(static_cast<ushort>(raw & 0xffffu)), v0);
                    v1 = fmaf(w, bf16_to_f32(static_cast<ushort>(raw >> 16)), v1);
                }
            };
            acc_pix(y0, x0, hy * hx);
            acc_pix(y0, x1, hy * lx);
            acc_pix(y1, x0, ly * hx);
            acc_pix(y1, x1, ly * lx);
        }
        col_row[static_cast<ulong>(tap) * c_pairs + c2] = tensa_f32x2_to_bf16x2(v0, v1);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void vbf16_red_add_bf16x2(bf16_t* dst, uint packed_bf16x2) {
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" : : "l"(dst), "r"(packed_bf16x2));
}

// Hopper SM90 native hardware `red.global.add.noftz.bf16x2` directly into `dx_bf16`
// (zero FP32 scratch allocation/zeroing/cast, 4x higher L2 atomic throughput!).
TENSA_KERNEL vbf16_deform_col2im_nhwc_3x3_dx_sm90(
    TENSA_GRID_PARAM,
    const bf16_t* dcol,
    const bf16_t* offset,
    bf16_t* dx_bf16,
    Vbf16DeformParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c2 = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    const uint c_pairs = p.c_in >> 1;
    if (c2 >= c_pairs || ow >= p.w || boh >= p.batch * p.h) return;

    const uint b = boh / p.h;
    const uint oh = boh - b * p.h;
    const ulong pix = static_cast<ulong>(boh) * p.w + ow;
    const bf16_t* off_p = offset + pix * 18ull;
    const uint* dcol_row = reinterpret_cast<const uint*>(dcol + pix * (9ull * p.c_in));
    bf16_t* dx_b = dx_bf16 + static_cast<ulong>(b) * p.h * p.w * p.c_in;
    const int ih_max = static_cast<int>(p.h);
    const int iw_max = static_cast<int>(p.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        const uint graw = __ldg(dcol_row + static_cast<ulong>(tap) * c_pairs + c2);
        if (graw == 0u) continue;
        const float g0 = bf16_to_f32(static_cast<ushort>(graw & 0xffffu));
        const float g1 = bf16_to_f32(static_cast<ushort>(graw >> 16));
        const int kh_i = static_cast<int>(tap / 3u) - 1;
        const int kw_i = static_cast<int>(tap % 3u) - 1;
        const float py = static_cast<float>(static_cast<int>(oh) + kh_i)
            + bf16_to_f32(__ldg(off_p + tap * 2u));
        const float px = static_cast<float>(static_cast<int>(ow) + kw_i)
            + bf16_to_f32(__ldg(off_p + tap * 2u + 1u));
        if (py <= -1.0f || py >= static_cast<float>(ih_max)
            || px <= -1.0f || px >= static_cast<float>(iw_max)) {
            continue;
        }
        const int y0 = static_cast<int>(floorf(py));
        const int x0 = static_cast<int>(floorf(px));
        const int y1 = y0 + 1;
        const int x1 = x0 + 1;
        const float ly = py - static_cast<float>(y0);
        const float lx = px - static_cast<float>(x0);
        const float hy = 1.0f - ly;
        const float hx = 1.0f - lx;
        auto scatter = [&](int yy, int xx, float w) {
            if (yy >= 0 && yy < ih_max && xx >= 0 && xx < iw_max) {
                const uint v = tensa_f32x2_to_bf16x2(g0 * w, g1 * w);
                vbf16_red_add_bf16x2(
                    dx_b + (static_cast<ulong>(yy) * p.w + static_cast<ulong>(xx)) * p.c_in + (c2 << 1),
                    v
                );
            }
        };
        scatter(y0, x0, hy * hx);
        scatter(y0, x1, hy * lx);
        scatter(y1, x0, ly * hx);
        scatter(y1, x1, ly * lx);
    }
}
#endif

// ---------------------------------------------------------------------------
// 12. Wave 4D: Generic Hopper/Ada Native FP8 Dynamic Quantizer (`E4M3` / `E5M2`)
//     Computes per-tensor `scale = max(amax, 1e-6) / fp8_max` & casts BF16 -> FP8 on GPU!
// ---------------------------------------------------------------------------

// Fast `amax` reduction into `scale_out[0]` (must be pre-zeroed; stores `max_abs / fp8_max`).
// Grid: `(blocks, 1, 1)`, Block: `(256, 1, 1)`.
TENSA_KERNEL vbf16_amax_reduce(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    uint* amax_bits_out,
    uint count
) {
    const uint block_idx = threadgroup_position_in_grid().x;
    const uint num_blocks = (threads_per_grid().x + 255u) >> 8;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint stride = num_blocks * 256u;
    float mx = 0.0f;
    for (uint i = block_idx * 256u + tid; i < count; i += stride) {
        const float v = fabsf(bf16_to_f32(__ldg(x + i)));
        mx = fmaxf(mx, v);
    }
    mx = simd_max(mx);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = mx;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? sm[lane] : 0.0f;
        w = simd_max(w);
        if (lane == 0u) {
            atomicMax(amax_bits_out, __float_as_uint(w));
        }
    }
}

// Finalizes `scale_out = max(amax, 1e-6) / fp8_max` & quantizes BF16 -> FP8 (`E4M3` or `E5M2`).
TENSA_KERNEL vbf16_quantize_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* amax_bits_in,
    float* scale_out,
    uchar* y_fp8,
    uint count,
    uint is_e5m2
) {
    const uint idx2 = thread_position_in_grid().x;
    const float fp8_max = (is_e5m2 != 0u) ? 57344.0f : 448.0f;
    const float amax = fmaxf(__uint_as_float(__ldg(amax_bits_in)), 1e-6f);
    const float scale = amax / fp8_max;
    const float inv_scale = fp8_max / amax;
    if (idx2 == 0u) {
        scale_out[0] = scale;
    }
    const uint i0 = idx2 << 1;
    if (i0 >= count) return;
    const float v0 = bf16_to_f32(__ldg(x + i0)) * inv_scale;
    const float v1 = (i0 + 1u < count) ? (bf16_to_f32(__ldg(x + i0 + 1u)) * inv_scale) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    ushort packed;
    if (is_e5m2 != 0u) {
        asm("cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v0), "f"(v1));
    } else {
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v0), "f"(v1));
    }
    y_fp8[i0] = static_cast<uchar>(packed & 0xffu);
    if (i0 + 1u < count) {
        y_fp8[i0 + 1u] = static_cast<uchar>(packed >> 8);
    }
#else
    y_fp8[i0] = 0u;
    if (i0 + 1u < count) y_fp8[i0 + 1u] = 0u;
#endif
}

#endif
