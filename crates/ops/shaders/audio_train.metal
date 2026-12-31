// High-performance multimodal & audio training kernels for `tensa-ops`
// (`clade:RFC-146`, `clade:DES-481`).
//
// Portable across Metal 2.4, Metal 3.1/3.2 (simdgroup_matrix), and Metal 4.0 NAX:
// 1. FP32 GEMM (NT / NN / TN) with alpha/beta accumulation + bias backward
// 2. Channel-last Depthwise Conv1d (fwd / bwd_dx / bwd_dw) with zero-transpose layout
// 3. 1D & 2D im2col / col2im + WeightNorm (fwd / bwd)
// 4. LayerNorm / RMSNorm / GELU / SiLU / SwiGLU / LeakyReLU / ResidualScaleAdd (fwd / bwd)
// 5. RoPE & FullBidir SDPA (FP32 exact fwd / bwd for acoustic Transformer)
// 6. Shared-memory Batched Radix-2 STFT / iSTFT (fwd / bwd) + Vocos mag/phase synthesis
// 7. Embedding lookup/scatter + LengthRegulator (fwd / segment-sum bwd) + Loss kernels

#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ---------------------------------------------------------------------------
// Parameter structs (16-byte aligned, byte-identical to Rust & CUDA)
// ---------------------------------------------------------------------------

struct AudioGemmParams {
    uint m;
    uint k;
    uint n;
    uint has_bias;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct Conv1dDwParams {
    uint batch;
    uint t_len;
    uint channels;
    uint kernel_size;
    uint pad;
    uint has_bias;
    float beta;
    uint _pad0;
};

struct Im2Col1dParams {
    uint batch;
    uint t_in;
    uint c_in;
    uint kernel_size;
    uint stride;
    uint pad;
    uint dilation;
    uint t_out;
};

struct Im2Col2dParams {
    uint batch;
    uint c_in;
    uint h_in;
    uint w_in;
    uint kh;
    uint kw;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
    uint h_out;
    uint w_out;
};

struct WeightNormParams {
    uint out_c;
    uint fan_in;
    float eps;
    uint _pad0;
};

struct NormParams {
    uint rows;
    uint cols;
    float eps;
    float beta;
};

struct ElemParams {
    uint n;
    float param;
    float beta;
    uint _pad0;
};

struct ResScaleParams {
    uint rows;
    uint cols;
    uint _pad0;
    uint _pad1;
};

struct AudioRopeParams {
    uint batch;
    uint t_len;
    uint heads;
    uint head_dim;
};

struct AudioSdpaParams {
    uint batch;
    uint t_len;
    uint heads;
    uint head_dim;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct StftParams {
    uint batch;
    uint wav_len;
    uint n_fft;
    uint hop;
    uint n_frames;
    uint n_freq;
    uint log2_n;
    uint center;
};

struct VocosHeadParams {
    uint batch;
    uint t_len;
    uint n_freq;
    float min_log;
    float max_log;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct LengthRegParams {
    uint batch;
    uint p_len;
    uint t_len;
    uint dim;
};

// ---------------------------------------------------------------------------
// 1. FP32 GEMM (NT / NN / TN) with 32x32x32 threadgroup tiling
// ---------------------------------------------------------------------------

// C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T + bias[N]
// Grid: (ceil(N/32), ceil(M/32), 1), Threadgroup: (128, 1, 1)
kernel void audio_f32_gemm_nt(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant AudioGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint kk = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            sA[r * BK_PAD + kk] = (gr < p.m && gk < p.k) ? a[(ulong)gr * p.k + gk] : 0.0f;
            uint gc = col0 + r;
            sB[r * BK_PAD + kk] = (gc < p.n && gk < p.k) ? b[(ulong)gc * p.k + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.m && gc < p.n) {
            float val = p.alpha * sC[idx];
            if (p.has_bias != 0) val += bias[gc];
            ulong dst = (ulong)gr * p.n + gc;
            c[dst] = (p.beta != 0.0f) ? fma(p.beta, c[dst], val) : val;
        }
    }
}

// C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]
// Grid: (ceil(N/32), ceil(M/32), 1), Threadgroup: (128, 1, 1)
kernel void audio_f32_gemm_nn(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant AudioGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BK * PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint kk = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            sA[r * PAD + kk] = (gr < p.m && gk < p.k) ? a[(ulong)gr * p.k + gk] : 0.0f;
            uint gk2 = k0 + r;
            uint gc2 = col0 + kk;
            sB[r * PAD + kk] = (gk2 < p.k && gc2 < p.n) ? b[(ulong)gk2 * p.n + gc2] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PAD + kk, PAD);
            simdgroup_load(b0, sB + kk * PAD + (sg_n * 16 + 0), PAD);
            simdgroup_load(b1, sB + kk * PAD + (sg_n * 16 + 8), PAD);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.m && gc < p.n) {
            float val = p.alpha * sC[idx];
            ulong dst = (ulong)gr * p.n + gc;
            c[dst] = (p.beta != 0.0f) ? fma(p.beta, c[dst], val) : val;
        }
    }
}

// C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]
// Grid: (ceil(N/32), ceil(M/32), 1), Threadgroup: (128, 1, 1)
kernel void audio_f32_gemm_tn(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant AudioGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BK * PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BK * BM; idx += 128) {
            uint kk = idx / BM;
            uint r = idx % BM;
            uint gk = k0 + kk;
            uint gr = row0 + r;
            // Store A^T into sA[r, kk]
            sA[r * PAD + kk] = (gk < p.k && gr < p.m) ? a[(ulong)gk * p.m + gr] : 0.0f;
            uint gc = col0 + r;
            sB[kk * PAD + r] = (gk < p.k && gc < p.n) ? b[(ulong)gk * p.n + gc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PAD + kk, PAD);
            simdgroup_load(b0, sB + kk * PAD + (sg_n * 16 + 0), PAD);
            simdgroup_load(b1, sB + kk * PAD + (sg_n * 16 + 8), PAD);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.m && gc < p.n) {
            float val = p.alpha * sC[idx];
            ulong dst = (ulong)gr * p.n + gc;
            c[dst] = (p.beta != 0.0f) ? fma(p.beta, c[dst], val) : val;
        }
    }
}

// Column sum reduction: db[col] = beta * db[col] + sum_{r=0..rows-1} dy[r, col]
// Grid: (cols, 1, 1), Threadgroup: (256, 1, 1)
kernel void audio_bias_bwd_f32(
    device const float* dy [[buffer(0)]],
    device float* db [[buffer(1)]],
    constant NormParams& p [[buffer(2)]],
    uint col [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (col >= p.cols) return;
    float sum = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) {
        sum += dy[(ulong)r * p.cols + col];
    }
    sum = simd_sum(sum);
    threadgroup float s[8];
    if (lane == 0) s[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += s[i];
        db[col] = (p.beta != 0.0f) ? fma(p.beta, db[col], tot) : tot;
    }
}

// ---------------------------------------------------------------------------
// 2. Channel-Last Depthwise Conv1d (fwd / bwd_dx / bwd_dw)
// Layout: x[B, T, C], w[C, K], b[C] -> y[B, T, C]
// ---------------------------------------------------------------------------

// Grid: (ceil(C/32), ceil(T/8), B), Threadgroup: (32, 8, 1)
kernel void audio_conv1d_dw_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Conv1dDwParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= p.channels || t >= p.t_len || b >= p.batch) return;

    ulong base = (ulong)b * p.t_len * p.channels;
    device const float* wc = w + (ulong)c * p.kernel_size;
    uint dil = (p._pad0 > 0u) ? p._pad0 : 1u;
    float acc = (p.has_bias != 0) ? bias[c] : 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int ti = int(t) + int(k * dil) - int(p.pad);
        if (ti >= 0 && ti < int(p.t_len)) {
            acc = fma(x[base + (ulong)ti * p.channels + c], wc[k], acc);
        }
    }
    y[base + (ulong)t * p.channels + c] = acc;
}

kernel void audio_conv1d_dw_bwd_dx_f32(
    device const float* dy [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant Conv1dDwParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= p.channels || t >= p.t_len || b >= p.batch) return;

    ulong base = (ulong)b * p.t_len * p.channels;
    device const float* wc = w + (ulong)c * p.kernel_size;
    uint dil = (p._pad0 > 0u) ? p._pad0 : 1u;
    float acc = 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int to = int(t) + int(p.pad) - int(k * dil);
        if (to >= 0 && to < int(p.t_len)) {
            acc = fma(dy[base + (ulong)to * p.channels + c], wc[k], acc);
        }
    }
    ulong dst = base + (ulong)t * p.channels + c;
    dx[dst] = (p.beta != 0.0f) ? fma(p.beta, dx[dst], acc) : acc;
}

// Atomic-free threadgroup reduction for dw[C, K] and db[C]
// Grid: (channels, kernel_size, 1), Threadgroup: (256, 1, 1)
kernel void audio_conv1d_dw_bwd_dw_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dw [[buffer(2)]],
    device float* db [[buffer(3)]],
    constant Conv1dDwParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x;
    uint k = tgid.y;
    if (c >= p.channels || k >= p.kernel_size) return;

    uint total = p.batch * p.t_len;
    uint dil = (p._pad0 > 0u) ? p._pad0 : 1u;
    float acc_w = 0.0f;
    float acc_b = 0.0f;
    for (uint bt = tid; bt < total; bt += 256) {
        uint b = bt / p.t_len;
        uint t = bt % p.t_len;
        ulong base = (ulong)b * p.t_len * p.channels;
        float g = dy[base + (ulong)t * p.channels + c];
        if (k == 0 && p.has_bias != 0) acc_b += g;
        int ti = int(t) + int(k * dil) - int(p.pad);
        if (ti >= 0 && ti < int(p.t_len)) {
            acc_w = fma(x[base + (ulong)ti * p.channels + c], g, acc_w);
        }
    }
    acc_w = simd_sum(acc_w);
    acc_b = simd_sum(acc_b);
    threadgroup float sw[8];
    threadgroup float sb[8];
    if (lane == 0) { sw[sgitg] = acc_w; sb[sgitg] = acc_b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tw = 0.0f, tb = 0.0f;
        for (uint i = 0; i < 8; ++i) { tw += sw[i]; tb += sb[i]; }
        ulong wi = (ulong)c * p.kernel_size + k;
        dw[wi] = (p.beta != 0.0f) ? fma(p.beta, dw[wi], tw) : tw;
        if (k == 0 && p.has_bias != 0) {
            db[c] = (p.beta != 0.0f) ? fma(p.beta, db[c], tb) : tb;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 1D & 2D im2col / col2im + WeightNorm
// ---------------------------------------------------------------------------

// x[B, T_in, C_in] -> col[B * T_out, C_in * K] (ordering: c * K + k matching PyTorch OIK weight)
kernel void audio_im2col_1d_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant Im2Col1dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ck = gid.x;
    uint bt = gid.y;
    uint cols = p.c_in * p.kernel_size;
    uint rows = p.batch * p.t_out;
    if (ck >= cols || bt >= rows) return;

    uint c = ck / p.kernel_size;
    uint k = ck % p.kernel_size;
    uint b = bt / p.t_out;
    uint to = bt % p.t_out;
    int ti = int(to * p.stride + k * p.dilation) - int(p.pad);
    float val = (ti >= 0 && ti < int(p.t_in))
        ? x[((ulong)b * p.t_in + (ulong)ti) * p.c_in + c]
        : 0.0f;
    col[(ulong)bt * cols + ck] = val;
}

// col[B * T_out, C_in * K] -> dx[B, T_in, C_in] (gather-based, atomic-free!)
kernel void audio_col2im_1d_f32(
    device const float* col [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant Im2Col1dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint ti = gid.y;
    uint b = gid.z;
    if (c >= p.c_in || ti >= p.t_in || b >= p.batch) return;

    uint cols = p.c_in * p.kernel_size;
    float acc = 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int num = int(ti) + int(p.pad) - int(k * p.dilation);
        if (num >= 0 && (num % int(p.stride)) == 0) {
            uint to = uint(num / int(p.stride));
            if (to < p.t_out) {
                ulong row = (ulong)b * p.t_out + to;
                acc += col[row * cols + c * p.kernel_size + k];
            }
        }
    }
    dx[((ulong)b * p.t_in + ti) * p.c_in + c] = acc;
}

// x[B, C_in, H_in, W_in] -> col[B * H_out * W_out, C_in * KH * KW]
kernel void audio_im2col_2d_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant Im2Col2dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ckk = gid.x;
    uint row = gid.y;
    uint kk = p.kh * p.kw;
    uint cols = p.c_in * kk;
    uint hw_out = p.h_out * p.w_out;
    uint rows = p.batch * hw_out;
    if (ckk >= cols || row >= rows) return;

    uint c = ckk / kk;
    uint rem = ckk % kk;
    uint ky = rem / p.kw;
    uint kx = rem % p.kw;

    uint b = row / hw_out;
    uint hw = row % hw_out;
    uint hy = hw / p.w_out;
    uint hx = hw % p.w_out;

    int iy = int(hy * p.sh + ky) - int(p.ph);
    int ix = int(hx * p.sw + kx) - int(p.pw);
    float val = 0.0f;
    if (iy >= 0 && iy < int(p.h_in) && ix >= 0 && ix < int(p.w_in)) {
        ulong idx = (((ulong)b * p.c_in + c) * p.h_in + (ulong)iy) * p.w_in + (ulong)ix;
        val = x[idx];
    }
    col[(ulong)row * cols + ckk] = val;
}

// Atomic-free gather col2im_2d: col[B*H_out*W_out, C_in*KH*KW] -> dx[B, C_in, H_in, W_in]
kernel void audio_col2im_2d_f32(
    device const float* col [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant Im2Col2dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ix = gid.x;
    uint iy = gid.y;
    uint bc = gid.z;
    if (ix >= p.w_in || iy >= p.h_in || bc >= p.batch * p.c_in) return;

    uint b = bc / p.c_in;
    uint c = bc % p.c_in;
    uint kk = p.kh * p.kw;
    uint cols = p.c_in * kk;
    uint hw_out = p.h_out * p.w_out;

    float acc = 0.0f;
    for (uint ky = 0; ky < p.kh; ++ky) {
        int ny = int(iy) + int(p.ph) - int(ky);
        if (ny < 0 || (ny % int(p.sh)) != 0) continue;
        uint hy = uint(ny / int(p.sh));
        if (hy >= p.h_out) continue;
        for (uint kx = 0; kx < p.kw; ++kx) {
            int nx = int(ix) + int(p.pw) - int(kx);
            if (nx < 0 || (nx % int(p.sw)) != 0) continue;
            uint hx = uint(nx / int(p.sw));
            if (hx >= p.w_out) continue;
            ulong row = (ulong)b * hw_out + (ulong)hy * p.w_out + hx;
            acc += col[row * cols + c * kk + ky * p.kw + kx];
        }
    }
    dx[(((ulong)b * p.c_in + c) * p.h_in + iy) * p.w_in + ix] = acc;
}

// WeightNorm forward: w[o, i] = g[o] * v[o, i] / sqrt(sum_i v[o,i]^2 + eps)
// Grid: (out_c, 1, 1), Threadgroup: (256, 1, 1)
kernel void audio_weight_norm_fwd_f32(
    device const float* v [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* w [[buffer(2)]],
    constant WeightNormParams& p [[buffer(3)]],
    uint o [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (o >= p.out_c) return;
    ulong base = (ulong)o * p.fan_in;
    float sq = 0.0f;
    for (uint i = tid; i < p.fan_in; i += 256) {
        float val = v[base + i];
        sq = fma(val, val, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s[8];
    if (lane == 0) s[sgitg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_norm;
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += s[i];
        s[0] = rsqrt(tot + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    inv_norm = s[0];
    float scale = g[o] * inv_norm;
    for (uint i = tid; i < p.fan_in; i += 256) {
        w[base + i] = v[base + i] * scale;
    }
}

kernel void audio_weight_norm_bwd_f32(
    device const float* v [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* dw [[buffer(2)]],
    device float* dv [[buffer(3)]],
    device float* dg [[buffer(4)]],
    constant WeightNormParams& p [[buffer(5)]],
    uint o [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (o >= p.out_c) return;
    ulong base = (ulong)o * p.fan_in;
    float sq = 0.0f;
    float dot_v_dw = 0.0f;
    for (uint i = tid; i < p.fan_in; i += 256) {
        float vi = v[base + i];
        sq = fma(vi, vi, sq);
        dot_v_dw = fma(vi, dw[base + i], dot_v_dw);
    }
    sq = simd_sum(sq);
    dot_v_dw = simd_sum(dot_v_dw);
    threadgroup float s0[8];
    threadgroup float s1[8];
    if (lane == 0) { s0[sgitg] = sq; s1[sgitg] = dot_v_dw; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        for (uint i = 0; i < 8; ++i) { t0 += s0[i]; t1 += s1[i]; }
        float inv_n = rsqrt(t0 + p.eps);
        s0[0] = inv_n;
        s1[0] = t1;
        dg[o] = t1 * inv_n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_n = s0[0];
    float proj = s1[0] * inv_n * inv_n;
    float scale = g[o] * inv_n;
    for (uint i = tid; i < p.fan_in; i += 256) {
        dv[base + i] = scale * (dw[base + i] - v[base + i] * proj);
    }
}

// ---------------------------------------------------------------------------
// 4. LayerNorm / RMSNorm / Activations / ResidualScaleAdd (FP32 exact)
// ---------------------------------------------------------------------------

// Grid: (rows, 1, 1), Threadgroup: (256, 1, 1)
kernel void audio_layernorm_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= p.rows) return;
    ulong base = (ulong)r * p.cols;
    float s_sum = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) s_sum += x[base + c];
    s_sum = simd_sum(s_sum);
    threadgroup float sh1[8];
    threadgroup float sh2[8];
    if (lane == 0) sh1[sgitg] = s_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh1[i];
        sh1[0] = tot / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = sh1[0];

    float v_sum = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) {
        float d = x[base + c] - mu;
        v_sum = fma(d, d, v_sum);
    }
    v_sum = simd_sum(v_sum);
    if (lane == 0) sh2[sgitg] = v_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh2[i];
        float rstd = rsqrt(tot / float(p.cols) + p.eps);
        sh2[0] = rstd;
        mean_out[r] = mu;
        rstd_out[r] = rstd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = sh2[0];
    for (uint c = tid; c < p.cols; c += 256) {
        float xn = (x[base + c] - mu) * rstd;
        y[base + c] = fma(xn, w[c], b[c]);
    }
}

// LayerNorm backward dx: Grid (rows, 1, 1), TG (256, 1, 1)
kernel void audio_layernorm_bwd_dx_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device const float* dy [[buffer(4)]],
    device float* dx [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= p.rows) return;
    ulong base = (ulong)r * p.cols;
    float mu = mean_in[r];
    float rstd = rstd_in[r];

    float c1 = 0.0f, c2 = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) {
        float xn = (x[base + c] - mu) * rstd;
        float g = dy[base + c] * w[c];
        c1 += g;
        c2 = fma(g, xn, c2);
    }
    c1 = simd_sum(c1);
    c2 = simd_sum(c2);
    threadgroup float s1[8], s2[8];
    if (lane == 0) { s1[sgitg] = c1; s2[sgitg] = c2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (uint i = 0; i < 8; ++i) { t1 += s1[i]; t2 += s2[i]; }
        s1[0] = t1 / float(p.cols);
        s2[0] = t2 / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m1 = s1[0], m2 = s2[0];
    for (uint c = tid; c < p.cols; c += 256) {
        float xn = (x[base + c] - mu) * rstd;
        float g = dy[base + c] * w[c];
        float val = rstd * (g - m1 - xn * m2);
        ulong dst = base + c;
        dx[dst] = (p.beta != 0.0f) ? fma(p.beta, dx[dst], val) : val;
    }
}

// LayerNorm backward dw/db (atomic-free): Grid (cols, 1, 1), TG (256, 1, 1)
kernel void audio_layernorm_bwd_dw_f32(
    device const float* x [[buffer(0)]],
    device const float* mean_in [[buffer(1)]],
    device const float* rstd_in [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float* dw [[buffer(4)]],
    device float* db [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (c >= p.cols) return;
    float sw = 0.0f, sb = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) {
        ulong idx = (ulong)r * p.cols + c;
        float g = dy[idx];
        float xn = (x[idx] - mean_in[r]) * rstd_in[r];
        sw = fma(g, xn, sw);
        sb += g;
    }
    sw = simd_sum(sw);
    sb = simd_sum(sb);
    threadgroup float t_w[8], t_b[8];
    if (lane == 0) { t_w[sgitg] = sw; t_b[sgitg] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tw = 0.0f, tb = 0.0f;
        for (uint i = 0; i < 8; ++i) { tw += t_w[i]; tb += t_b[i]; }
        dw[c] = (p.beta != 0.0f) ? fma(p.beta, dw[c], tw) : tw;
        db[c] = (p.beta != 0.0f) ? fma(p.beta, db[c], tb) : tb;
    }
}

// RMSNorm forward & backward (FP32)
kernel void audio_rmsnorm_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= p.rows) return;
    ulong base = (ulong)r * p.cols;
    float sq = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) {
        float v = x[base + c];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        float rs = rsqrt(tot / float(p.cols) + p.eps);
        sh[0] = rs;
        rstd_out[r] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = sh[0];
    for (uint c = tid; c < p.cols; c += 256) {
        y[base + c] = x[base + c] * rs * w[c];
    }
}

kernel void audio_rmsnorm_bwd_dx_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* rstd_in [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float* dx [[buffer(4)]],
    constant NormParams& p [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= p.rows) return;
    ulong base = (ulong)r * p.cols;
    float rs = rstd_in[r];
    float dot_v = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) {
        dot_v = fma(dy[base + c] * w[c], x[base + c] * rs, dot_v);
    }
    dot_v = simd_sum(dot_v);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = dot_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        sh[0] = tot / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = sh[0];
    for (uint c = tid; c < p.cols; c += 256) {
        float xn = x[base + c] * rs;
        float val = rs * (dy[base + c] * w[c] - xn * m);
        ulong dst = base + c;
        dx[dst] = (p.beta != 0.0f) ? fma(p.beta, dx[dst], val) : val;
    }
}

kernel void audio_rmsnorm_bwd_dw_f32(
    device const float* x [[buffer(0)]],
    device const float* rstd_in [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dw [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (c >= p.cols) return;
    float sw = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) {
        ulong idx = (ulong)r * p.cols + c;
        sw = fma(dy[idx], x[idx] * rstd_in[r], sw);
    }
    sw = simd_sum(sw);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = sw;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        dw[c] = (p.beta != 0.0f) ? fma(p.beta, dw[c], tot) : tot;
    }
}

// Exact erf-based GELU (matches PyTorch F.gelu)
inline float erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * exp(-ax * ax));
}

kernel void audio_gelu_fwd_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float v = x[gid];
    y[gid] = 0.5f * v * (1.0f + erf_approx(v * 0.7071067811865475f));
}

kernel void audio_gelu_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float v = x[gid];
    float cdf = 0.5f * (1.0f + erf_approx(v * 0.7071067811865475f));
    float pdf = 0.3989422804014327f * exp(-0.5f * v * v);
    dx[gid] = dy[gid] * (cdf + v * pdf);
}

kernel void audio_silu_fwd_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float v = x[gid];
    y[gid] = v / (1.0f + exp(-v));
}

kernel void audio_silu_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float v = x[gid];
    float s = 1.0f / (1.0f + exp(-v));
    dx[gid] = dy[gid] * s * (1.0f + v * (1.0f - s));
}

kernel void audio_swiglu_fwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float g = gate[gid];
    float s = g / (1.0f + exp(-g));
    y[gid] = s * up[gid];
}

kernel void audio_swiglu_bwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dgate [[buffer(3)]],
    device float* dup [[buffer(4)]],
    constant ElemParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float g = gate[gid];
    float u = up[gid];
    float d = dy[gid];
    float sig = 1.0f / (1.0f + exp(-g));
    float silu = g * sig;
    dup[gid] = d * silu;
    dgate[gid] = d * u * sig * (1.0f + g * (1.0f - sig));
}

kernel void audio_leaky_relu_fwd_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float v = x[gid];
    y[gid] = (v >= 0.0f) ? v : (v * p.param);
}

kernel void audio_leaky_relu_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    dx[gid] = dy[gid] * ((x[gid] >= 0.0f) ? 1.0f : p.param);
}

// ConvNeXt fused residual scale add: out[r, c] = res[r, c] + y[r, c] * gamma[c]
kernel void audio_res_scale_add_fwd_f32(
    device const float* res [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant ResScaleParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    ulong idx = (ulong)r * p.cols + c;
    out[idx] = fma(y[idx], gamma[c], res[idx]);
}

// Backward: dy[r, c] = dout[r, c] * gamma[c] (res grad is dout directly)
kernel void audio_res_scale_add_bwd_dy_f32(
    device const float* dout [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* dy [[buffer(2)]],
    constant ResScaleParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    ulong idx = (ulong)r * p.cols + c;
    dy[idx] = dout[idx] * gamma[c];
}

// Backward d_gamma[c] = sum_r dout[r, c] * y[r, c]
kernel void audio_res_scale_add_bwd_dg_f32(
    device const float* dout [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* dgamma [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (c >= p.cols) return;
    float sum = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) {
        ulong idx = (ulong)r * p.cols + c;
        sum = fma(dout[idx], y[idx], sum);
    }
    sum = simd_sum(sum);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        dgamma[c] = (p.beta != 0.0f) ? fma(p.beta, dgamma[c], tot) : tot;
    }
}

// ---------------------------------------------------------------------------
// 5. RoPE & FullBidir SDPA (FP32 exact for AcousticMini)
// ---------------------------------------------------------------------------

// x[B, T, H, D] -> out[B, T, H, D], cos/sin[T, D/2]
kernel void audio_rope_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AudioRopeParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2;
    uint d = gid.x;
    uint h = gid.y;
    uint bt = gid.z;
    if (d >= half_d || h >= p.heads || bt >= p.batch * p.t_len) return;
    uint t = bt % p.t_len;
    float cs = cos_tbl[t * half_d + d];
    float sn = sin_tbl[t * half_d + d];
    ulong base = ((ulong)bt * p.heads + h) * p.head_dim;
    float x1 = x[base + d];
    float x2 = x[base + half_d + d];
    out[base + d] = x1 * cs - x2 * sn;
    out[base + half_d + d] = x1 * sn + x2 * cs;
}

kernel void audio_rope_bwd_f32(
    device const float* dy [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant AudioRopeParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2;
    uint d = gid.x;
    uint h = gid.y;
    uint bt = gid.z;
    if (d >= half_d || h >= p.heads || bt >= p.batch * p.t_len) return;
    uint t = bt % p.t_len;
    float cs = cos_tbl[t * half_d + d];
    float sn = sin_tbl[t * half_d + d];
    ulong base = ((ulong)bt * p.heads + h) * p.head_dim;
    float y1 = dy[base + d];
    float y2 = dy[base + half_d + d];
    dx[base + d] = y1 * cs + y2 * sn;
    dx[base + half_d + d] = -y1 * sn + y2 * cs;
}

// FullBidir SDPA forward (Zero-Barrier Register-Only, head_dim <= 64):
// 1 simdgroup (32 lanes) per query token, 4 simdgroups (128 threads) per threadgroup!
// Grid: (ceil(T/4), H, B), Threadgroup: (128, 1, 1)
kernel void audio_sdpa_fwd_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* lse [[buffer(5)]],
    constant AudioSdpaParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x * 4 + sgitg;
    uint h = tgid.y;
    uint b = tgid.z;
    if (qi >= p.t_len || h >= p.heads || b >= p.batch) return;

    uint d0 = lane;
    uint d1 = lane + 32;
    bool v0 = d0 < p.head_dim;
    bool v1 = d1 < p.head_dim;

    ulong q_base = (((ulong)b * p.t_len + qi) * p.heads + h) * p.head_dim;
    float q0 = v0 ? q[q_base + d0] : 0.0f;
    float q1 = v1 ? q[q_base + d1] : 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    device const float* mask_b = mask + (ulong)b * p.t_len;
    ulong kv_stride = (ulong)p.heads * p.head_dim;
    ulong kv_base = (((ulong)b * p.t_len) * p.heads + h) * p.head_dim;

    for (uint ki = 0; ki < p.t_len; ++ki) {
        if (mask_b[ki] <= 0.5f) continue;
        ulong kb = kv_base + (ulong)ki * kv_stride;
        float k0 = v0 ? k[kb + d0] : 0.0f;
        float k1 = v1 ? k[kb + d1] : 0.0f;
        float dot_qk = simd_sum(fma(q0, k0, q1 * k1)) * p.scale;

        float new_max = max(m_max, dot_qk);
        float exp_old = exp(m_max - new_max);
        float exp_cur = exp(dot_qk - new_max);
        l_sum = fma(l_sum, exp_old, exp_cur);
        if (v0) o0 = fma(o0, exp_old, exp_cur * v[kb + d0]);
        if (v1) o1 = fma(o1, exp_old, exp_cur * v[kb + d1]);
        m_max = new_max;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (v0) out[q_base + d0] = o0 * inv_l;
    if (v1) out[q_base + d1] = o1 * inv_l;
    if (lane == 0) {
        lse[((ulong)b * p.heads + h) * p.t_len + qi] = (l_sum > 0.0f) ? (m_max + log(l_sum)) : 0.0f;
    }
}

// FullBidir SDPA backward dQ + D_i (Zero-Barrier Register-Only):
// Grid: (ceil(T/4), H, B), Threadgroup: (128, 1, 1)
kernel void audio_sdpa_bwd_dq_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device const float* out [[buffer(4)]],
    device const float* dout [[buffer(5)]],
    device const float* lse [[buffer(6)]],
    device float* dq [[buffer(7)]],
    device float* d_buf [[buffer(8)]],
    constant AudioSdpaParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x * 4 + sgitg;
    uint h = tgid.y;
    uint b = tgid.z;
    if (qi >= p.t_len || h >= p.heads || b >= p.batch) return;

    uint d0 = lane;
    uint d1 = lane + 32;
    bool v0 = d0 < p.head_dim;
    bool v1 = d1 < p.head_dim;

    ulong q_base = (((ulong)b * p.t_len + qi) * p.heads + h) * p.head_dim;
    float q0 = v0 ? q[q_base + d0] : 0.0f;
    float q1 = v1 ? q[q_base + d1] : 0.0f;
    float do0 = v0 ? dout[q_base + d0] : 0.0f;
    float do1 = v1 ? dout[q_base + d1] : 0.0f;
    float out0 = v0 ? out[q_base + d0] : 0.0f;
    float out1 = v1 ? out[q_base + d1] : 0.0f;
    float d_i = simd_sum(fma(do0, out0, do1 * out1));
    if (lane == 0) d_buf[((ulong)b * p.heads + h) * p.t_len + qi] = d_i;

    float lse_i = lse[((ulong)b * p.heads + h) * p.t_len + qi];
    float dq0 = 0.0f;
    float dq1 = 0.0f;

    device const float* mask_b = mask + (ulong)b * p.t_len;
    ulong kv_stride = (ulong)p.heads * p.head_dim;
    ulong kv_base = (((ulong)b * p.t_len) * p.heads + h) * p.head_dim;

    for (uint ki = 0; ki < p.t_len; ++ki) {
        if (mask_b[ki] <= 0.5f) continue;
        ulong kb = kv_base + (ulong)ki * kv_stride;
        float k0 = v0 ? k[kb + d0] : 0.0f;
        float k1 = v1 ? k[kb + d1] : 0.0f;
        float vv0 = v0 ? v[kb + d0] : 0.0f;
        float vv1 = v1 ? v[kb + d1] : 0.0f;
        float sc = simd_sum(fma(q0, k0, q1 * k1)) * p.scale;
        float dp = simd_sum(fma(do0, vv0, do1 * vv1));
        float ds = exp(sc - lse_i) * (dp - d_i) * p.scale;
        dq0 = fma(ds, k0, dq0);
        dq1 = fma(ds, k1, dq1);
    }
    if (v0) dq[q_base + d0] = dq0;
    if (v1) dq[q_base + d1] = dq1;
}

// FullBidir SDPA backward dK, dV (Zero-Barrier Register-Only, atomic-free):
// Grid: (ceil(T/4), H, B), Threadgroup: (128, 1, 1)
kernel void audio_sdpa_bwd_dkv_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device const float* dout [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device const float* d_buf [[buffer(6)]],
    device float* dk [[buffer(7)]],
    device float* dv [[buffer(8)]],
    constant AudioSdpaParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ki = tgid.x * 4 + sgitg;
    uint h = tgid.y;
    uint b = tgid.z;
    if (ki >= p.t_len || h >= p.heads || b >= p.batch) return;

    uint d0 = lane;
    uint d1 = lane + 32;
    bool v0 = d0 < p.head_dim;
    bool v1 = d1 < p.head_dim;

    ulong k_base = (((ulong)b * p.t_len + ki) * p.heads + h) * p.head_dim;
    if (mask[(ulong)b * p.t_len + ki] <= 0.5f) {
        if (v0) { dk[k_base + d0] = 0.0f; dv[k_base + d0] = 0.0f; }
        if (v1) { dk[k_base + d1] = 0.0f; dv[k_base + d1] = 0.0f; }
        return;
    }

    float k0 = v0 ? k[k_base + d0] : 0.0f;
    float k1 = v1 ? k[k_base + d1] : 0.0f;
    float vv0 = v0 ? v[k_base + d0] : 0.0f;
    float vv1 = v1 ? v[k_base + d1] : 0.0f;
    float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;

    ulong q_stride = (ulong)p.heads * p.head_dim;
    ulong q_base0 = (((ulong)b * p.t_len) * p.heads + h) * p.head_dim;
    ulong lse_base = ((ulong)b * p.heads + h) * p.t_len;

    for (uint qi = 0; qi < p.t_len; ++qi) {
        ulong qb = q_base0 + (ulong)qi * q_stride;
        float q0 = v0 ? q[qb + d0] : 0.0f;
        float q1 = v1 ? q[qb + d1] : 0.0f;
        float do0 = v0 ? dout[qb + d0] : 0.0f;
        float do1 = v1 ? dout[qb + d1] : 0.0f;
        float sc = simd_sum(fma(q0, k0, q1 * k1)) * p.scale;
        float dp = simd_sum(fma(do0, vv0, do1 * vv1));
        float prob = exp(sc - lse[lse_base + qi]);
        float ds = prob * (dp - d_buf[lse_base + qi]) * p.scale;
        dv0 = fma(prob, do0, dv0);
        dv1 = fma(prob, do1, dv1);
        dk0 = fma(ds, q0, dk0);
        dk1 = fma(ds, q1, dk1);
    }
    if (v0) { dk[k_base + d0] = dk0; dv[k_base + d0] = dv0; }
    if (v1) { dk[k_base + d1] = dk1; dv[k_base + d1] = dv1; }
}

// ---------------------------------------------------------------------------
// 6. Shared-Memory Batched Radix-2 STFT / iSTFT (N in {256, 512, 1024, 2048})
// ---------------------------------------------------------------------------

inline uint bit_reverse(uint x, uint bits) {
    uint r = 0;
    for (uint i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

inline int reflect_index(int idx, int len) {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        if (idx < 0) idx = -idx;
        if (idx >= len) idx = 2 * len - 2 - idx;
    }
    return idx;
}

// In-place threadgroup complex FFT (sign = -1.0f for forward, +1.0f for inverse unscaled)
inline void tg_fft_inplace(
    threadgroup float* re,
    threadgroup float* im,
    uint n,
    uint log2_n,
    uint tid,
    uint tg_size,
    float sign
) {
    // Bit-reversal permutation
    for (uint i = tid; i < n; i += tg_size) {
        uint j = bit_reverse(i, log2_n);
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 1; s <= log2_n; ++s) {
        uint m = 1u << s;
        uint half_m = m >> 1;
        float theta = sign * (6.2831853071795864769f / float(m));
        for (uint k = tid; k < (n >> 1); k += tg_size) {
            uint blk = k / half_m;
            uint j = k % half_m;
            uint u = blk * m + j;
            uint v = u + half_m;
            float ang = theta * float(j);
            float wr = cos(ang);
            float wi = sin(ang);
            float vr = re[v] * wr - im[v] * wi;
            float vi = re[v] * wi + im[v] * wr;
            float ur = re[u];
            float ui = im[u];
            re[u] = ur + vr;
            im[u] = ui + vi;
            re[v] = ur - vr;
            im[v] = ui - vi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// STFT forward: wav[B, L] -> spec[B, n_frames, n_freq, 2]
// Grid: (n_frames, B, 1), Threadgroup: (256, 1, 1)
kernel void audio_stft_fwd_f32(
    device const float* wav [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device float* spec [[buffer(2)]],
    constant StftParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint f = tgid.x;
    uint b = tgid.y;
    if (f >= p.n_frames || b >= p.batch) return;

    threadgroup float re[2048];
    threadgroup float im[2048];
    int start = int(f * p.hop) - (p.center != 0 ? int(p.n_fft / 2) : 0);
    ulong w_base = (ulong)b * p.wav_len;

    for (uint i = tid; i < p.n_fft; i += 256) {
        int pos = start + int(i);
        float sample = 0.0f;
        if (p.center != 0) {
            sample = wav[w_base + uint(reflect_index(pos, int(p.wav_len)))];
        } else if (pos >= 0 && pos < int(p.wav_len)) {
            sample = wav[w_base + uint(pos)];
        }
        re[i] = sample * win[i];
        im[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fft_inplace(re, im, p.n_fft, p.log2_n, tid, 256, -1.0f);

    ulong s_base = ((ulong)b * p.n_frames + f) * p.n_freq * 2;
    for (uint k = tid; k < p.n_freq; k += 256) {
        spec[s_base + k * 2 + 0] = re[k];
        spec[s_base + k * 2 + 1] = im[k];
    }
}

// STFT backward Pass 1: d_spec[B, n_frames, n_freq, 2] -> windowed frames[B, n_frames, n_fft]
// Note: Conjugate-symmetric unscaled IFFT of d_spec gives exact adjoint of RFFT!
kernel void audio_stft_bwd_frames_f32(
    device const float* d_spec [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device float* frames [[buffer(2)]],
    constant StftParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint f = tgid.x;
    uint b = tgid.y;
    if (f >= p.n_frames || b >= p.batch) return;

    threadgroup float re[2048];
    threadgroup float im[2048];
    ulong s_base = ((ulong)b * p.n_frames + f) * p.n_freq * 2;
    uint half_n = p.n_fft / 2;

    for (uint k = tid; k < p.n_fft; k += 256) {
        if (k == 0 || k == half_n) {
            re[k] = d_spec[s_base + k * 2 + 0];
            im[k] = d_spec[s_base + k * 2 + 1];
        } else if (k < half_n) {
            re[k] = 0.5f * d_spec[s_base + k * 2 + 0];
            im[k] = 0.5f * d_spec[s_base + k * 2 + 1];
        } else {
            uint mk = p.n_fft - k;
            re[k] = 0.5f * d_spec[s_base + mk * 2 + 0];
            im[k] = -0.5f * d_spec[s_base + mk * 2 + 1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Adjoint of exp(-i 2pi k n / N) is exp(+i 2pi k n / N) WITHOUT 1/N scaling
    tg_fft_inplace(re, im, p.n_fft, p.log2_n, tid, 256, 1.0f);

    ulong f_base = ((ulong)b * p.n_frames + f) * p.n_fft;
    for (uint i = tid; i < p.n_fft; i += 256) {
        frames[f_base + i] = re[i] * win[i];
    }
}

// STFT backward Pass 2 (atomic-free gather OLA with reflect folding): frames -> d_wav[B, L]
// Grid: (ceil(L/256), B, 1), Threadgroup: (256, 1, 1)
kernel void audio_ola_reflect_gather_f32(
    device const float* frames [[buffer(0)]],
    device float* d_wav [[buffer(1)]],
    constant StftParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint b = gid.y;
    if (n >= p.wav_len || b >= p.batch) return;

    int pad = (p.center != 0) ? int(p.n_fft / 2) : 0;
    int L = int(p.wav_len);
    float acc = 0.0f;

    // A sample at padded position pos_p maps to n if reflect_index(pos_p - pad, L) == n.
    // For pad <= L - 1, at most 3 padded positions map to n: n, -n (left reflect), 2L-2-n (right reflect).
    int cands[3];
    int nc = 1;
    cands[0] = int(n);
    if (p.center != 0 && int(n) > 0 && int(n) <= pad) {
        cands[nc++] = -int(n);
    }
    if (p.center != 0 && int(n) < L - 1 && (L - 1 - int(n)) <= pad) {
        cands[nc++] = 2 * L - 2 - int(n);
    }

    ulong b_base = (ulong)b * p.n_frames * p.n_fft;
    for (int ci = 0; ci < nc; ++ci) {
        int pos = cands[ci];
        int p_shifted = pos + pad;
        int f_lo = (p_shifted >= int(p.n_fft)) ? ((p_shifted - int(p.n_fft)) / int(p.hop) + 1) : 0;
        int f_hi = min(int(p.n_frames) - 1, p_shifted / int(p.hop));
        for (int f = f_lo; f <= f_hi; ++f) {
            int offset = p_shifted - f * int(p.hop);
            if (offset >= 0 && offset < int(p.n_fft)) {
                acc += frames[b_base + (ulong)f * p.n_fft + uint(offset)];
            }
        }
    }
    d_wav[(ulong)b * p.wav_len + n] = acc;
}

// iSTFT forward Pass 1: spec[B, n_frames, n_freq, 2] -> windowed frames[B, n_frames, n_fft]
kernel void audio_istft_fwd_frames_f32(
    device const float* spec [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device float* frames [[buffer(2)]],
    constant StftParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint f = tgid.x;
    uint b = tgid.y;
    if (f >= p.n_frames || b >= p.batch) return;

    threadgroup float re[2048];
    threadgroup float im[2048];
    ulong s_base = ((ulong)b * p.n_frames + f) * p.n_freq * 2;
    uint half_n = p.n_fft / 2;

    for (uint k = tid; k < p.n_fft; k += 256) {
        if (k <= half_n) {
            re[k] = spec[s_base + k * 2 + 0];
            im[k] = spec[s_base + k * 2 + 1];
        } else {
            uint mk = p.n_fft - k;
            re[k] = spec[s_base + mk * 2 + 0];
            im[k] = -spec[s_base + mk * 2 + 1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fft_inplace(re, im, p.n_fft, p.log2_n, tid, 256, 1.0f);

    float inv_n = 1.0f / float(p.n_fft);
    ulong f_base = ((ulong)b * p.n_frames + f) * p.n_fft;
    for (uint i = tid; i < p.n_fft; i += 256) {
        frames[f_base + i] = re[i] * inv_n * win[i];
    }
}

// iSTFT forward Pass 2: gather OLA divided by COLA win_sq_sum -> wav[B, L]
kernel void audio_istft_ola_f32(
    device const float* frames [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device float* wav [[buffer(2)]],
    constant StftParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint b = gid.y;
    if (n >= p.wav_len || b >= p.batch) return;

    int pad = (p.center != 0) ? int(p.n_fft / 2) : 0;
    int p_shifted = int(n) + pad;
    int f_lo = max(0, (p_shifted - int(p.n_fft) + int(p.hop)) / int(p.hop));
    int f_hi = min(int(p.n_frames) - 1, p_shifted / int(p.hop));

    ulong b_base = (ulong)b * p.n_frames * p.n_fft;
    float num = 0.0f;
    float den = 0.0f;
    for (int f = f_lo; f <= f_hi; ++f) {
        int off = p_shifted - f * int(p.hop);
        if (off >= 0 && off < int(p.n_fft)) {
            num += frames[b_base + (ulong)f * p.n_fft + uint(off)];
            float w = win[uint(off)];
            den = fma(w, w, den);
        }
    }
    wav[(ulong)b * p.wav_len + n] = (den > 1e-11f) ? (num / den) : 0.0f;
}

// iSTFT backward: d_wav[B, L] -> d_spec[B, n_frames, n_freq, 2]
// Grid: (n_frames, B, 1), Threadgroup: (256, 1, 1)
kernel void audio_istft_bwd_f32(
    device const float* d_wav [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device float* d_spec [[buffer(2)]],
    constant StftParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint f = tgid.x;
    uint b = tgid.y;
    if (f >= p.n_frames || b >= p.batch) return;

    threadgroup float re[2048];
    threadgroup float im[2048];
    int pad = (p.center != 0) ? int(p.n_fft / 2) : 0;
    int start = int(f * p.hop) - pad;
    ulong w_base = (ulong)b * p.wav_len;

    for (uint i = tid; i < p.n_fft; i += 256) {
        int pos = start + int(i);
        float sample = 0.0f;
        if (pos >= 0 && pos < int(p.wav_len)) {
            // Divide d_wav[pos] by exact COLA denominator at pos
            int p_shifted = pos + pad;
            int f_lo = (p_shifted >= int(p.n_fft)) ? ((p_shifted - int(p.n_fft)) / int(p.hop) + 1) : 0;
            int f_hi = min(int(p.n_frames) - 1, p_shifted / int(p.hop));
            float den = 0.0f;
            for (int fk = f_lo; fk <= f_hi; ++fk) {
                int off = p_shifted - fk * int(p.hop);
                if (off >= 0 && off < int(p.n_fft)) {
                    float w = win[uint(off)];
                    den = fma(w, w, den);
                }
            }
            sample = (den > 1e-11f) ? (d_wav[w_base + uint(pos)] / den) : 0.0f;
        }
        re[i] = sample * win[i];
        im[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fft_inplace(re, im, p.n_fft, p.log2_n, tid, 256, -1.0f);

    float inv_n = 1.0f / float(p.n_fft);
    uint half_n = p.n_fft / 2;
    ulong s_base = ((ulong)b * p.n_frames + f) * p.n_freq * 2;
    for (uint k = tid; k < p.n_freq; k += 256) {
        // Conjugate-symmetric pair (k and N-k) contributes 2x to single-sided gradient for 0 < k < N/2
        float mult = (k == 0 || k == half_n) ? inv_n : (2.0f * inv_n);
        d_spec[s_base + k * 2 + 0] = re[k] * mult;
        d_spec[s_base + k * 2 + 1] = im[k] * mult;
    }
}

// Vocos head: raw[B, T, 2*F] -> spec[B, T, F, 2] where mag = exp(clamp(raw_m, min_log, max_log))
kernel void audio_vocos_head_fwd_f32(
    device const float* raw [[buffer(0)]],
    device float* spec [[buffer(1)]],
    constant VocosHeadParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k = gid.x;
    uint bt = gid.y;
    if (k >= p.n_freq || bt >= p.batch * p.t_len) return;
    ulong r_base = (ulong)bt * (p.n_freq * 2);
    float lm = clamp(raw[r_base + k], p.min_log, p.max_log);
    float ph = raw[r_base + p.n_freq + k];
    float mag = exp(lm);
    ulong s_base = ((ulong)bt * p.n_freq + k) * 2;
    spec[s_base + 0] = mag * cos(ph);
    spec[s_base + 1] = mag * sin(ph);
}

kernel void audio_vocos_head_bwd_f32(
    device const float* raw [[buffer(0)]],
    device const float* d_spec [[buffer(1)]],
    device float* d_raw [[buffer(2)]],
    constant VocosHeadParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k = gid.x;
    uint bt = gid.y;
    if (k >= p.n_freq || bt >= p.batch * p.t_len) return;
    ulong r_base = (ulong)bt * (p.n_freq * 2);
    float raw_m = raw[r_base + k];
    float lm = clamp(raw_m, p.min_log, p.max_log);
    float ph = raw[r_base + p.n_freq + k];
    float mag = exp(lm);
    float cs = cos(ph);
    float sn = sin(ph);
    ulong s_base = ((ulong)bt * p.n_freq + k) * 2;
    float dr = d_spec[s_base + 0];
    float di = d_spec[s_base + 1];
    float in_range = (raw_m >= p.min_log && raw_m <= p.max_log) ? 1.0f : 0.0f;
    d_raw[r_base + k] = in_range * mag * (dr * cs + di * sn);
    d_raw[r_base + p.n_freq + k] = mag * (-dr * sn + di * cs);
}

// ---------------------------------------------------------------------------
// 7. LengthRegulator (fwd / segment-sum bwd) + Losses
// ---------------------------------------------------------------------------

// h[B, P, D], idx[B, T] (int32 token index per frame) -> h_exp[B, T, D]
kernel void audio_len_reg_fwd_f32(
    device const float* h [[buffer(0)]],
    device const uint* idx [[buffer(1)]],
    device float* h_exp [[buffer(2)]],
    constant LengthRegParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (d >= p.dim || t >= p.t_len || b >= p.batch) return;
    uint tok = idx[(ulong)b * p.t_len + t];
    h_exp[((ulong)b * p.t_len + t) * p.dim + d] = h[((ulong)b * p.p_len + tok) * p.dim + d];
}

// Atomic-free segment sum backward: d_h[b, tok, d] = sum_{t: idx[b,t]==tok} d_h_exp[b, t, d]
// Using start[B, P], dur[B, P] exact span per token!
kernel void audio_len_reg_bwd_f32(
    device const float* d_h_exp [[buffer(0)]],
    device const uint* tok_start [[buffer(1)]],
    device const uint* tok_dur [[buffer(2)]],
    device float* d_h [[buffer(3)]],
    constant LengthRegParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint tok = gid.y;
    uint b = gid.z;
    if (d >= p.dim || tok >= p.p_len || b >= p.batch) return;
    uint st = tok_start[(ulong)b * p.p_len + tok];
    uint du = tok_dur[(ulong)b * p.p_len + tok];
    float acc = 0.0f;
    ulong base = (ulong)b * p.t_len;
    for (uint t = st; t < st + du && t < p.t_len; ++t) {
        acc += d_h_exp[(base + t) * p.dim + d];
    }
    d_h[((ulong)b * p.p_len + tok) * p.dim + d] = acc;
}

// L1 loss elementwise backward: grad = scale * sign(x - y), loss_elem = |x - y|
kernel void audio_l1_loss_f32(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* dx [[buffer(2)]],
    device float* elem_loss [[buffer(3)]],
    constant ElemParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float diff = x[gid] - y[gid];
    elem_loss[gid] = fabs(diff);
    dx[gid] = (diff > 0.0f) ? p.param : ((diff < 0.0f) ? -p.param : 0.0f);
}

// Smooth L1 (Huber) loss: beta in p.beta, grad scale in p.param
kernel void audio_smooth_l1_loss_f32(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* dx [[buffer(2)]],
    device float* elem_loss [[buffer(3)]],
    constant ElemParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float diff = x[gid] - y[gid];
    float ad = fabs(diff);
    if (ad < p.beta) {
        elem_loss[gid] = 0.5f * diff * diff / p.beta;
        dx[gid] = p.param * (diff / p.beta);
    } else {
        elem_loss[gid] = ad - 0.5f * p.beta;
        dx[gid] = p.param * ((diff > 0.0f) ? 1.0f : -1.0f);
    }
}

// Hinge discriminator loss on real (+1) or fake (-1): param = scale, beta = +1.0 (real) or -1.0 (fake)
kernel void audio_hinge_disc_f32(
    device const float* logits [[buffer(0)]],
    device float* dlogits [[buffer(1)]],
    device float* elem_loss [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float v = logits[gid];
    float margin = 1.0f - p.beta * v;
    if (margin > 0.0f) {
        elem_loss[gid] = margin;
        dlogits[gid] = -p.beta * p.param;
    } else {
        elem_loss[gid] = 0.0f;
        dlogits[gid] = 0.0f;
    }
}

// Complex spec magnitude & log-mag L1 backward helper:
// spec_pred[N, 2], mag_gt[N] -> mag_pred[N], d_spec[N, 2] from d_mag[N]
kernel void audio_spec_mag_fwd_f32(
    device const float* spec [[buffer(0)]],
    device float* mag [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float r = spec[gid * 2 + 0];
    float im = spec[gid * 2 + 1];
    mag[gid] = sqrt(fma(r, r, im * im) + p.param);
}

kernel void audio_spec_mag_bwd_f32(
    device const float* spec [[buffer(0)]],
    device const float* mag [[buffer(1)]],
    device const float* d_mag [[buffer(2)]],
    device float* d_spec [[buffer(3)]],
    constant ElemParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float dm = d_mag[gid] / max(mag[gid], 1e-7f);
    float r = spec[gid * 2 + 0];
    float im = spec[gid * 2 + 1];
    if (p.beta != 0.0f) {
        d_spec[gid * 2 + 0] = fma(p.beta, d_spec[gid * 2 + 0], dm * r);
        d_spec[gid * 2 + 1] = fma(p.beta, d_spec[gid * 2 + 1], dm * im);
    } else {
        d_spec[gid * 2 + 0] = dm * r;
        d_spec[gid * 2 + 1] = dm * im;
    }
}

// ============================================================================
// 8. Zero-Sync Fused Training, Layout & Discriminator Kernels
// ============================================================================

struct MelCropParams {
    uint batch;
    uint n_frames;
    uint t_out;
    uint n_mel;
    float min_val;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct SpecLossParams {
    uint mag_len;
    uint mel_len;
    float loss_weight;
    float n_res;
    float mel_min;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Layout4dParams {
    uint batch;
    uint c;
    uint h;
    uint w;
};

struct PowerSpecParams {
    uint batch;
    uint n_frames;
    uint n_freq;
    float eps;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Pad1dParams {
    uint batch;
    uint wav_len;
    uint out_len;
    uint _pad0;
};

// out[i] = alpha * a[i] + beta * b[i] (if beta == 0, b is not read; supports aliasing out == a)
kernel void audio_axpby_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float va = (p.param != 0.0f) ? (p.param * a[gid]) : 0.0f;
    float vb = (p.beta != 0.0f) ? (p.beta * b[gid]) : 0.0f;
    out[gid] = va + vb;
}

// QKV split [rows, 3*d] -> q, k, v [rows, d]
kernel void audio_qkv_split_f32(
    device const float* qkv [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* k [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    ulong dst = (ulong)r * p.cols + c;
    ulong src = (ulong)r * (p.cols * 3) + c;
    q[dst] = qkv[src];
    k[dst] = qkv[src + p.cols];
    v[dst] = qkv[src + p.cols * 2];
}

// QKV merge dq, dk, dv [rows, d] -> dqkv [rows, 3*d]
kernel void audio_qkv_merge_f32(
    device const float* dq [[buffer(0)]],
    device const float* dk [[buffer(1)]],
    device const float* dv [[buffer(2)]],
    device float* dqkv [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    ulong src = (ulong)r * p.cols + c;
    ulong dst = (ulong)r * (p.cols * 3) + c;
    dqkv[dst] = dq[src];
    dqkv[dst + p.cols] = dk[src];
    dqkv[dst + p.cols * 2] = dv[src];
}

// Log-clamp + crop raw_mel[B, n_frames, n_mel] -> out[B, t_out, n_mel]
kernel void audio_log_mel_crop_f32(
    device const float* raw_mel [[buffer(0)]],
    device float* out_mel [[buffer(1)]],
    constant MelCropParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint m = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (m >= p.n_mel || t >= p.t_out || b >= p.batch) return;
    ulong src = ((ulong)b * p.n_frames + t) * p.n_mel + m;
    ulong dst = ((ulong)b * p.t_out + t) * p.n_mel + m;
    out_mel[dst] = log(max(raw_mel[src], p.min_val));
}

// Single-TG reduction for one STFT resolution stats:
// stats[0] = total_res_loss_contribution, stats[1] = diff_norm, stats[2] = gt_norm, stats[3] = log_mel_l1
kernel void audio_spec_stats_f32(
    device const float* mg_p [[buffer(0)]],
    device const float* mg_g [[buffer(1)]],
    device const float* ml_p [[buffer(2)]],
    device const float* ml_g [[buffer(3)]],
    device float* stats_out [[buffer(4)]],
    constant SpecLossParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float lmag = 0.0f, lmag_c = 0.0f;
    float dsq = 0.0f, dsq_c = 0.0f;
    float gsq = 0.0f, gsq_c = 0.0f;
    for (uint i = tid; i < p.mag_len; i += 256) {
        float mp = mg_p[i];
        float mg = mg_g[i];
        float d = mp - mg;
        float y1 = d * d - dsq_c; float t1 = dsq + y1; dsq_c = (t1 - dsq) - y1; dsq = t1;
        float y2 = mg * mg - gsq_c; float t2 = gsq + y2; gsq_c = (t2 - gsq) - y2; gsq = t2;
        float la = fabs(log(max(mp, 1e-4f)) - log(max(mg, 1e-4f)));
        float y3 = la - lmag_c; float t3 = lmag + y3; lmag_c = (t3 - lmag) - y3; lmag = t3;
    }
    float mel_min = (p.mel_min > 0.0f) ? p.mel_min : 1e-5f;
    float lmel = 0.0f, lmel_c = 0.0f;
    for (uint i = tid; i < p.mel_len; i += 256) {
        float la = fabs(log(max(ml_p[i], mel_min)) - log(max(ml_g[i], mel_min)));
        float y4 = la - lmel_c; float t4 = lmel + y4; lmel_c = (t4 - lmel) - y4; lmel = t4;
    }
    lmag = simd_sum(lmag);
    dsq = simd_sum(dsq);
    gsq = simd_sum(gsq);
    lmel = simd_sum(lmel);
    threadgroup float s_lmag[8], s_dsq[8], s_gsq[8], s_lmel[8];
    if (lane == 0) {
        s_lmag[sgitg] = lmag;
        s_dsq[sgitg] = dsq;
        s_gsq[sgitg] = gsq;
        s_lmel[sgitg] = lmel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t_lmag = 0.0f, t_dsq = 0.0f, t_gsq = 0.0f, t_lmel = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            t_lmag += s_lmag[i];
            t_dsq += s_dsq[i];
            t_gsq += s_gsq[i];
            t_lmel += s_lmel[i];
        }
        float log_mag_l1 = t_lmag / float(p.mag_len);
        float diff_norm = sqrt(t_dsq + 1e-12f);
        float gt_norm = max(sqrt(t_gsq), 1.0f);
        float sc = diff_norm / gt_norm;
        float log_mel_l1 = t_lmel / float(p.mel_len);
        stats_out[0] = (0.5f * log_mag_l1 + log_mel_l1 + 0.5f * sc) / p.n_res;
        stats_out[1] = diff_norm;
        stats_out[2] = gt_norm;
        stats_out[3] = log_mel_l1;
    }
}


// Compute d_ml_p[mel_len] and d_mag[mag_len] directly on GPU from stats_out
kernel void audio_spec_grad_mag_f32(
    device const float* mg_p [[buffer(0)]],
    device const float* mg_g [[buffer(1)]],
    device const float* stats_in [[buffer(2)]],
    device float* d_mag [[buffer(3)]],
    constant SpecLossParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.mag_len) return;
    float mp = mg_p[gid];
    float mg = mg_g[gid];
    float diff_norm = stats_in[1];
    float gt_norm = stats_in[2];
    float sc_scale = (0.5f * p.loss_weight) / (p.n_res * diff_norm * gt_norm);
    float lmag_scale = (0.5f * p.loss_weight) / (p.n_res * float(p.mag_len));
    float g = sc_scale * (mp - mg);
    if (mp >= 1e-4f) {
        float diff = mp - max(mg, 1e-4f);
        float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
        g += lmag_scale * sgn / mp;
    }
    d_mag[gid] = g;
}

kernel void audio_spec_grad_mel_f32(
    device const float* ml_p [[buffer(0)]],
    device const float* ml_g [[buffer(1)]],
    device float* d_ml [[buffer(2)]],
    constant SpecLossParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.mel_len) return;
    float mel_min = (p.mel_min > 0.0f) ? p.mel_min : 1e-5f;
    float mp = ml_p[gid];
    if (mp >= mel_min) {
        float diff = mp - max(ml_g[gid], mel_min);
        float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
        d_ml[gid] = (p.loss_weight / (p.n_res * float(p.mel_len))) * sgn / mp;
    } else {
        d_ml[gid] = 0.0f;
    }
}

// NHWC [B, H, W, C] -> NCHW [B, C, H, W]
kernel void audio_nhwc_to_nchw_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Layout4dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint w = gid.x;
    uint h = gid.y;
    uint bc = gid.z;
    if (w >= p.w || h >= p.h || bc >= p.batch * p.c) return;
    uint b = bc / p.c;
    uint c = bc % p.c;
    ulong s_idx = (((ulong)b * p.h + h) * p.w + w) * p.c + c;
    ulong d_idx = (((ulong)b * p.c + c) * p.h + h) * p.w + w;
    dst[d_idx] = src[s_idx];
}

// NCHW [B, C, H, W] -> NHWC [B, H, W, C]
kernel void audio_nchw_to_nhwc_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Layout4dParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint w = gid.x;
    uint h = gid.y;
    uint bc = gid.z;
    if (w >= p.w || h >= p.h || bc >= p.batch * p.c) return;
    uint b = bc / p.c;
    uint c = bc % p.c;
    ulong s_idx = (((ulong)b * p.c + c) * p.h + h) * p.w + w;
    ulong d_idx = (((ulong)b * p.h + h) * p.w + w) * p.c + c;
    dst[d_idx] = src[s_idx];
}

// MRD input transform: spec[B, T, F, 2] -> out_nchw[B, 1, F, T] = log(re^2 + im^2 + eps) * scale
kernel void audio_power_log_spec_fwd_f32(
    device const float* spec [[buffer(0)]],
    device float* out_nchw [[buffer(1)]],
    constant PowerSpecParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint f = gid.y;
    uint b = gid.z;
    if (t >= p.n_frames || f >= p.n_freq || b >= p.batch) return;
    ulong sb = (((ulong)b * p.n_frames + t) * p.n_freq + f) * 2;
    float r = spec[sb];
    float im = spec[sb + 1];
    float pw = fma(r, r, im * im) + p.eps;
    ulong dst = ((ulong)b * p.n_freq + f) * p.n_frames + t;
    out_nchw[dst] = log(pw) * p.scale;
}

// MRD input backward: d_out_nchw[B, 1, F, T] -> d_spec[B, T, F, 2]
kernel void audio_power_log_spec_bwd_f32(
    device const float* spec [[buffer(0)]],
    device const float* d_out_nchw [[buffer(1)]],
    device float* d_spec [[buffer(2)]],
    constant PowerSpecParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint f = gid.y;
    uint b = gid.z;
    if (t >= p.n_frames || f >= p.n_freq || b >= p.batch) return;
    ulong sb = (((ulong)b * p.n_frames + t) * p.n_freq + f) * 2;
    float r = spec[sb];
    float im = spec[sb + 1];
    float pw = fma(r, r, im * im) + p.eps;
    float g = d_out_nchw[((ulong)b * p.n_freq + f) * p.n_frames + t] * (2.0f * p.scale / pw);
    d_spec[sb] = g * r;
    d_spec[sb + 1] = g * im;
}

// MPD 1D right reflect-pad: wav[B, L] -> out[B, out_len]
kernel void audio_reflect_pad_1d_fwd_f32(
    device const float* wav [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Pad1dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint b = gid.y;
    if (i >= p.out_len || b >= p.batch) return;
    uint src_i = (i < p.wav_len) ? i : (2 * p.wav_len - 2 - i);
    out[(ulong)b * p.out_len + i] = wav[(ulong)b * p.wav_len + src_i];
}

// MPD 1D right reflect-pad backward (atomic-free): d_out[B, out_len] -> d_wav[B, L]
kernel void audio_reflect_pad_1d_bwd_f32(
    device const float* d_out [[buffer(0)]],
    device float* d_wav [[buffer(1)]],
    constant Pad1dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint b = gid.y;
    if (i >= p.wav_len || b >= p.batch) return;
    ulong ob = (ulong)b * p.out_len;
    float acc = d_out[ob + i];
    uint pad = p.out_len - p.wav_len;
    if (pad > 0 && i < p.wav_len - 1 && (p.wav_len - 1 - i) <= pad) {
        uint mir = 2 * p.wav_len - 2 - i;
        if (mir < p.out_len) acc += d_out[ob + mir];
    }
    d_wav[(ulong)b * p.wav_len + i] = acc;
}

// Feature matching L1 backward accumulate: d_a[i] = beta * d_a[i] + param * sign(a[i] - b[i])
kernel void audio_l1_grad_acc_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* d_a [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float d = a[gid] - b[gid];
    float g = (d > 0.0f) ? p.param : ((d < 0.0f) ? -p.param : 0.0f);
    d_a[gid] = (p.beta != 0.0f) ? fma(p.beta, d_a[gid], g) : g;
}

// Single-TG reduction: out[0] = beta * out[0] + param * mean(x[0..n])
kernel void audio_mean_reduce_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float s = 0.0f;
    for (uint i = tid; i < p.n; i += 256) s += x[i];
    s = simd_sum(s);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        float val = p.param * (tot / float(max(p.n, 1u)));
        out[0] = (p.beta != 0.0f) ? fma(p.beta, out[0], val) : val;
    }
}

// Single-TG L1 mean reduction: out[0] = beta * out[0] + param * mean(|a - b|)
kernel void audio_l1_mean_reduce_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float s = 0.0f;
    for (uint i = tid; i < p.n; i += 256) s += fabs(a[i] - b[i]);
    s = simd_sum(s);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        float val = p.param * (tot / float(max(p.n, 1u)));
        out[0] = (p.beta != 0.0f) ? fma(p.beta, out[0], val) : val;
    }
}

// Fill constant value: out[i] = param (for adv_g d_logits = -weight / (n_discs * n))
kernel void audio_fill_f32(
    device float* out [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    out[gid] = p.param;
}

// ============================================================================
// 9. Split-K High-Occupancy GEMM TN, Bias Bwd & Parallel Spec Stats Reduction
// ============================================================================

struct SplitKGemmParams {
    uint m;
    uint k;
    uint n;
    uint splits;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

// Split-K Pass 1: partial[s, M, N] = sum_{k in slice(s)} A[k, M]^T @ B[k, N]
// Grid: (ceil(N/32), ceil(M/32), splits), Threadgroup: (128, 1, 1)
kernel void audio_f32_gemm_tn_splitk(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant SplitKGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    uint s = tgid.z;
    if (row0 >= p.m || col0 >= p.n || s >= p.splits) return;

    uint k_per = (p.k + p.splits - 1) / p.splits;
    uint k_start = s * k_per;
    uint k_end = min(p.k, k_start + k_per);

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BK * PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        for (uint idx = tid; idx < BK * BM; idx += 128) {
            uint kk = idx / BM;
            uint r = idx % BM;
            uint gk = k0 + kk;
            uint gr = row0 + r;
            sA[r * PAD + kk] = (gk < k_end && gr < p.m) ? a[(ulong)gk * p.m + gr] : 0.0f;
            uint gc = col0 + r;
            sB[kk * PAD + r] = (gk < k_end && gc < p.n) ? b[(ulong)gk * p.n + gc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PAD + kk, PAD);
            simdgroup_load(b0, sB + kk * PAD + (sg_n * 16 + 0), PAD);
            simdgroup_load(b1, sB + kk * PAD + (sg_n * 16 + 8), PAD);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong s_base = (ulong)s * p.m * p.n;
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.m && gc < p.n) {
            partial[s_base + (ulong)gr * p.n + gc] = sC[idx];
        }
    }
}

// Split-K Pass 2: c[i] = beta * c[i] + alpha * sum_{s=0..splits-1} partial[s * mn + i]
// Grid: (ceil(mn/256), 1, 1), TG: (256, 1, 1)
kernel void audio_splitk_reduce_f32(
    device const float* partial [[buffer(0)]],
    device float* c [[buffer(1)]],
    constant SplitKGemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong mn = (ulong)p.m * p.n;
    if ((ulong)gid >= mn) return;
    float sum = 0.0f;
    for (uint s = 0; s < p.splits; ++s) {
        sum += partial[(ulong)s * mn + gid];
    }
    float val = p.alpha * sum;
    c[gid] = (p.beta != 0.0f) ? fma(p.beta, c[gid], val) : val;
}

// Split-K Bias backward Pass 1: Grid (cols, splits, 1), TG (256, 1, 1)
kernel void audio_bias_bwd_splitk_f32(
    device const float* dy [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant SplitKGemmParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint col = tgid.x;
    uint s = tgid.y;
    if (col >= p.n || s >= p.splits) return;
    uint r_per = (p.k + p.splits - 1) / p.splits;
    uint r_start = s * r_per;
    uint r_end = min(p.k, r_start + r_per);
    float sum = 0.0f;
    for (uint r = r_start + tid; r < r_end; r += 256) {
        sum += dy[(ulong)r * p.n + col];
    }
    sum = simd_sum(sum);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        partial[(ulong)s * p.n + col] = tot;
    }
}

// 64-TG Parallel Multi-Res Spec Stats Pass 1: Grid (64, 1, 1), TG (256, 1, 1)
kernel void audio_spec_stats_p1_f32(
    device const float* mg_p [[buffer(0)]],
    device const float* mg_g [[buffer(1)]],
    device const float* ml_p [[buffer(2)]],
    device const float* ml_g [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant SpecLossParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint stride = 64 * 256;
    uint idx0 = bid * 256 + tid;
    float lmag = 0.0f, dsq = 0.0f, gsq = 0.0f, lmel = 0.0f;
    for (uint i = idx0; i < p.mag_len; i += stride) {
        float mp = mg_p[i];
        float mg = mg_g[i];
        float d = mp - mg;
        dsq = fma(d, d, dsq);
        gsq = fma(mg, mg, gsq);
        lmag += fabs(log(max(mp, 1e-4f)) - log(max(mg, 1e-4f)));
    }
    float mel_min = (p.mel_min > 0.0f) ? p.mel_min : 1e-5f;
    for (uint i = idx0; i < p.mel_len; i += stride) {
        lmel += fabs(log(max(ml_p[i], mel_min)) - log(max(ml_g[i], mel_min)));
    }
    lmag = simd_sum(lmag);
    dsq = simd_sum(dsq);
    gsq = simd_sum(gsq);
    lmel = simd_sum(lmel);
    threadgroup float s_lmag[8], s_dsq[8], s_gsq[8], s_lmel[8];
    if (lane == 0) {
        s_lmag[sgitg] = lmag; s_dsq[sgitg] = dsq; s_gsq[sgitg] = gsq; s_lmel[sgitg] = lmel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            t0 += s_lmag[i]; t1 += s_dsq[i]; t2 += s_gsq[i]; t3 += s_lmel[i];
        }
        partial[bid * 4 + 0] = t0;
        partial[bid * 4 + 1] = t1;
        partial[bid * 4 + 2] = t2;
        partial[bid * 4 + 3] = t3;
    }
}

// 64-TG Parallel Multi-Res Spec Stats Pass 2: Grid (1, 1, 1), TG (64, 1, 1)
kernel void audio_spec_stats_p2_f32(
    device const float* partial [[buffer(0)]],
    device float* stats_out [[buffer(1)]],
    constant SpecLossParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float v0 = partial[tid * 4 + 0];
    float v1 = partial[tid * 4 + 1];
    float v2 = partial[tid * 4 + 2];
    float v3 = partial[tid * 4 + 3];
    v0 = simd_sum(v0); v1 = simd_sum(v1); v2 = simd_sum(v2); v3 = simd_sum(v3);
    threadgroup float s0[2], s1[2], s2[2], s3[2];
    if (lane == 0) { s0[sgitg] = v0; s1[sgitg] = v1; s2[sgitg] = v2; s3[sgitg] = v3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t_lmag = s0[0] + s0[1];
        float t_dsq = s1[0] + s1[1];
        float t_gsq = s2[0] + s2[1];
        float t_lmel = s3[0] + s3[1];
        float log_mag_l1 = t_lmag / float(p.mag_len);
        float diff_norm = sqrt(t_dsq + 1e-12f);
        float gt_norm = max(sqrt(t_gsq), 1.0f);
        float sc = diff_norm / gt_norm;
        float log_mel_l1 = t_lmel / float(p.mel_len);
        stats_out[0] = (0.5f * log_mag_l1 + log_mel_l1 + 0.5f * sc) / p.n_res;
        stats_out[1] = diff_norm;
        stats_out[2] = gt_norm;
        stats_out[3] = log_mel_l1;
    }
}

// ============================================================================
// 10. Zero-Materialization Implicit-GEMM Conv2d (Fwd + Split-K Bwd DW + Bias)
// ============================================================================

struct ImplicitConv2dParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint h_in;
    uint w_in;
    uint kh;
    uint kw;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
    uint h_out;
    uint w_out;
    uint splits;
    uint has_act;
    float act_slope;
};

// Implicit-GEMM Conv2d Forward + fused NCHW write + optional fused LeakyReLU:
// Avoids materializing up to 528 MB im2col matrices!
// Grid: (ceil(C_out/32), ceil(B*H_out*W_out/32), 1), TG: (128, 1, 1)
kernel void audio_conv2d_implicit_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y_nchw [[buffer(3)]],
    device float* act_nchw [[buffer(4)]],
    constant ImplicitConv2dParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint hw_out = p.h_out * p.w_out;
    uint m_tot = p.batch * hw_out;
    uint k_area = p.kh * p.kw;
    uint k_tot = p.c_in * k_area;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_tot || col0 >= p.c_out) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BN * PAD];
    threadgroup uint s_b[BM], s_oh[BM], s_ow[BM];
    threadgroup uint s_ci[BK], s_ky[BK], s_kx[BK];

    // Precompute (b, oh, ow) once per output row (eliminates 97% of integer divisions)
    if (tid < BM) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_out;
            uint rem = gr - b * hw_out;
            uint oh = rem / p.w_out;
            s_b[tid] = b;
            s_oh[tid] = oh;
            s_ow[tid] = rem - oh * p.w_out;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < k_tot; k0 += BK) {
        if (tid < BK) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint ci = gk / k_area;
                uint rk = gk - ci * k_area;
                uint ky = rk / p.kw;
                s_ci[tid] = ci;
                s_ky[tid] = ky;
                s_kx[tid] = rk - ky * p.kw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BK; idx += 128) {
            // Coalesced load along spatial row r (32 contiguous ow pixels per simdgroup!)
            uint kk = idx / BM;
            uint r = idx % BM;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int iy = int(s_oh[r] * p.sh + s_ky[kk]) - int(p.ph);
                int ix = int(s_ow[r] * p.sw + s_kx[kk]) - int(p.pw);
                if (iy >= 0 && iy < int(p.h_in) && ix >= 0 && ix < int(p.w_in)) {
                    va = x[(((ulong)s_b[r] * p.c_in + s_ci[kk]) * p.h_in + uint(iy)) * p.w_in + uint(ix)];
                }
            }
            sA[r * PAD + kk] = va;
            // Coalesced load along contiguous weight dimension gk
            uint r_w = idx / BK;
            uint kk_w = idx % BK;
            uint gc = col0 + r_w;
            uint gkw = k0 + kk_w;
            sB[r_w * PAD + kk_w] = (gc < p.c_out && gkw < k_tot) ? w[(ulong)gc * k_tot + gkw] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PAD + kk, PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * PAD + kk, PAD, 0, true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * PAD + kk, PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        // Coalesced NCHW store along contiguous spatial pixels r
        uint col = idx / BM;
        uint r = idx % BM;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < m_tot && gc < p.c_out) {
            uint b = s_b[r];
            uint rem = gr - b * hw_out;
            float val = sC[r * BN + col] + bias[gc];
            ulong dst = ((ulong)b * p.c_out + gc) * hw_out + rem;
            y_nchw[dst] = val;
            if (p.has_act != 0) {
                act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
            }
        }
    }
}

// Implicit-GEMM Conv2d Backward DW Split-K Pass 1 (32x64x32 zero-spill high-reuse tile, 13.3 KiB smem!):
// Reads d_y_nchw[B, C_out, H_out, W_out] and x_nchw[B, C_in, H_in, W_in] directly (zero im2col!).
// Output: partial[splits, C_out, fan_in]
// Grid: (ceil(fan_in/64), ceil(C_out/32), splits), TG: (128, 1, 1)
kernel void audio_conv2d_implicit_bwd_dw_splitk_f32(
    device const float* dy_nchw [[buffer(0)]],
    device const float* x_nchw [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant ImplicitConv2dParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint PA = 36;
    constexpr uint PB = 68;

    uint hw_out = p.h_out * p.w_out;
    uint k_tot = p.batch * hw_out;
    uint k_area = p.kh * p.kw;
    uint fan_in = p.c_in * k_area;

    uint row0 = tgid.y * BM; // C_out tile (32)
    uint col0 = tgid.x * BN; // fan_in tile (64)
    uint s = tgid.z;
    if (row0 >= p.c_out || col0 >= fan_in || s >= p.splits) return;

    uint k_per = (k_tot + p.splits - 1) / p.splits;
    uint k_start = s * k_per;
    uint k_end = min(k_tot, k_start + k_per);

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    // Aliased threadgroup buffer: sA[32*36] + sB[32*68] = 3328 floats (13.3 KiB), reused as sC[32*64]!
    threadgroup float smem[BM * PA + BK * PB];
    threadgroup float* sA = smem;
    threadgroup float* sB = smem + BM * PA;
    threadgroup uint s_ci[BN], s_ky[BN], s_kx[BN];
    threadgroup uint s_b[BK], s_rem[BK], s_oh[BK], s_ow[BK];

    if (tid < BN) {
        uint gc = col0 + tid;
        if (gc < fan_in) {
            uint ci = gc / k_area;
            uint rk = gc - ci * k_area;
            uint ky = rk / p.kw;
            s_ci[tid] = ci;
            s_ky[tid] = ky;
            s_kx[tid] = rk - ky * p.kw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        if (tid < BK) {
            uint gk = k0 + tid;
            if (gk < k_end) {
                uint b = gk / hw_out;
                uint rem = gk - b * hw_out;
                uint oh = rem / p.w_out;
                s_b[tid] = b;
                s_rem[tid] = rem;
                s_oh[tid] = oh;
                s_ow[tid] = rem - oh * p.w_out;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced load sA[32, 32] along contiguous spatial kk
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint kk = idx % BK;
            uint gk = k0 + kk;
            float va = 0.0f;
            if (gk < k_end) {
                uint gr = row0 + r;
                if (gr < p.c_out) {
                    va = dy_nchw[((ulong)s_b[kk] * p.c_out + gr) * hw_out + s_rem[kk]];
                }
            }
            sA[r * PA + kk] = va;
        }
        // Coalesced load sB[32, 64] along contiguous spatial kk
        for (uint idx = tid; idx < BN * BK; idx += 128) {
            uint c = idx / BK;
            uint kk = idx % BK;
            uint gk = k0 + kk;
            float vb = 0.0f;
            if (gk < k_end) {
                uint gc = col0 + c;
                if (gc < fan_in) {
                    int iy = int(s_oh[kk] * p.sh + s_ky[c]) - int(p.ph);
                    int ix = int(s_ow[kk] * p.sw + s_kx[c]) - int(p.pw);
                    if (iy >= 0 && iy < int(p.h_in) && ix >= 0 && ix < int(p.w_in)) {
                        vb = x_nchw[(((ulong)s_b[kk] * p.c_in + s_ci[c]) * p.h_in + uint(iy)) * p.w_in + uint(ix)];
                    }
                }
            }
            sB[kk * PB + c] = vb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PA + kk, PA);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PA + kk, PA);
            simdgroup_load(b0, sB + kk * PB + (sg_n * 32 + 0), PB);
            simdgroup_load(b1, sB + kk * PB + (sg_n * 32 + 8), PB);
            simdgroup_load(b2, sB + kk * PB + (sg_n * 32 + 16), PB);
            simdgroup_load(b3, sB + kk * PB + (sg_n * 32 + 24), PB);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sC = smem; // 32 * 64 = 2048 floats fits inside 3328-float smem!
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], sC + (sg_m * 16 + i * 8) * BN + (sg_n * 32 + j * 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong s_base = (ulong)s * p.c_out * fan_in;
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.c_out && gc < fan_in) {
            partial[s_base + (ulong)gr * fan_in + gc] = sC[idx];
        }
    }
}

// Split-K Bias backward directly on NCHW dy[B, C_out, H_out, W_out]
// Grid: (C_out, splits, 1), TG: (256, 1, 1)
kernel void audio_bias_bwd_nchw_splitk_f32(
    device const float* dy_nchw [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant ImplicitConv2dParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x;
    uint s = tgid.y;
    if (c >= p.c_out || s >= p.splits) return;
    uint hw = p.h_out * p.w_out;
    uint tot = p.batch * hw;
    uint r_per = (tot + p.splits - 1) / p.splits;
    uint r_start = s * r_per;
    uint r_end = min(tot, r_start + r_per);
    float sum = 0.0f;
    for (uint r = r_start + tid; r < r_end; r += 256) {
        uint b = r / hw;
        uint rem = r - b * hw;
        sum += dy_nchw[((ulong)b * p.c_out + c) * hw + rem];
    }
    sum = simd_sum(sum);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint i = 0; i < 8; ++i) t += sh[i];
        partial[(ulong)s * p.c_out + c] = t;
    }
}

// ============================================================================
// 11. P0/P1/P2 Extreme Hardware Utilization Kernels:
//     - Zero-Materialization Implicit-GEMM Conv2d Bwd DX (FP32 & FP16-Acc)
//     - FP16-Input / FP32-Acc Mixed-Precision Implicit-GEMM Conv2d Fwd & Bwd DW
//     - FlashAttention-2 Tiled 32x32 Matrix SDPA (Fwd + Bwd dQ + Bwd dKV)
//     - Device-Side Zero-Sync Grad-Norm Clip + AdamW
//     - Epilogue-Fused GEMM+GELU, GEMM+ResScaleAdd, STFT+Mag, Embed+Domain
// ============================================================================

struct ParamNormParams {
    uint count;
    uint slot;
    uint _pad0;
    uint _pad1;
};

struct GradScaleParams {
    uint num_params;
    float max_grad_norm;
    uint _pad0;
    uint _pad1;
};

struct AudioAdamWParams {
    uint count;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float bc1;
    float bc2;
};

struct EmbedDomParams {
    uint batch;
    uint seq_len;
    uint dim;
    uint _pad0;
};

// 11.1 Device-Side Zero-Sync Grad-Norm & AdamW
// Single-TG reduction per parameter into out_norms[slot] (atomic-free, concurrent-safe!)
kernel void audio_param_norm_sq_f32(
    device const float* g [[buffer(0)]],
    device float* out_norms [[buffer(1)]],
    constant ParamNormParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float sq = 0.0f;
    for (uint i = tid; i < p.count; i += 256) {
        float v = g[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        out_norms[p.slot] = tot;
    }
}

// Computes scale_out[0] = grad_scale (0.0 if non-finite!), scale_out[1] = grad_norm
kernel void audio_grad_scale_compute_f32(
    device const float* in_norms [[buffer(0)]],
    device float* scale_out [[buffer(1)]],
    constant GradScaleParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float s = 0.0f;
    for (uint i = tid; i < p.num_params; i += 256) s += in_norms[i];
    s = simd_sum(s);
    threadgroup float sh[8];
    if (lane == 0) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += sh[i];
        float norm = sqrt(tot);
        float scale = 0.0f;
        if (isfinite(norm)) {
            scale = (p.max_grad_norm > 0.0f && norm > p.max_grad_norm)
                ? (p.max_grad_norm / (norm + 1e-6f))
                : 1.0f;
        }
        scale_out[0] = scale;
        scale_out[1] = norm;
    }
}

// Device-scaled fused AdamW + zero_grad (zero host sync!)
kernel void audio_adamw_devscale_f32(
    device float* w [[buffer(0)]],
    device float* g [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    device const float* scale_in [[buffer(4)]],
    constant AudioAdamWParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float gs = scale_in[0];
    float grad = g[gid];
    g[gid] = 0.0f;
    if (gs == 0.0f) return;
    grad *= gs;
    float mi = fma(p.beta1, m[gid], (1.0f - p.beta1) * grad);
    float vi = fma(p.beta2, v[gid], (1.0f - p.beta2) * grad * grad);
    m[gid] = mi;
    v[gid] = vi;
    float m_hat = mi / p.bc1;
    float v_hat = vi / p.bc2;
    float wi = w[gid];
    wi = wi * (1.0f - p.lr * p.weight_decay) - p.lr * m_hat / (sqrt(v_hat) + p.eps);
    w[gid] = wi;
}

// 11.2 Phase-Decomposed Zero-Division Implicit-GEMM Conv2d Bwd DX (FP32)
// Groups input rows by phase = (ih + ph) % sh in tgid.z, eliminating 50%-67% zero MACs & all sh divisions!
// Grid: (ceil(C_in/32), ceil(B * ceil(H_in/sh) * W_in / 32), sh), TG: (128, 1, 1)
kernel void audio_conv2d_implicit_bwd_dx_f32(
    device const float* dy_nchw [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* dx_nchw [[buffer(2)]],
    constant ImplicitConv2dParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint phase = tgid.z;
    if (phase >= p.sh) return;
    uint first_ih = (phase + p.sh - (p.ph % p.sh)) % p.sh;
    uint h_phase = (p.h_in > first_ih) ? ((p.h_in - 1 - first_ih) / p.sh + 1) : 0;
    uint hw_phase = h_phase * p.w_in;
    uint m_tot = p.batch * hw_phase;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_tot || col0 >= p.c_in) return;

    uint hw_in = p.h_in * p.w_in;
    uint k_area = p.kh * p.kw;
    uint fan_in = p.c_in * k_area;
    uint kh_sub = (p.kh > phase) ? ((p.kh - 1 - phase) / p.sh + 1) : 0;
    uint k_sub_area = kh_sub * p.kw;
    uint k_tot = p.c_out * k_sub_area;
    uint qh_base = (first_ih + p.ph) / p.sh;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BN * PAD];
    threadgroup uint s_b[BM], s_ih[BM], s_qh[BM], s_iw[BM];
    threadgroup uint s_co[BK], s_j[BK], s_ky[BK], s_kx[BK];

    if (tid < BM) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_phase;
            uint rem = gr - b * hw_phase;
            uint ih_idx = rem / p.w_in;
            s_b[tid] = b;
            s_ih[tid] = first_ih + ih_idx * p.sh;
            s_qh[tid] = qh_base + ih_idx;
            s_iw[tid] = rem - ih_idx * p.w_in;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < k_tot; k0 += BK) {
        if (tid < BK) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint co = gk / k_sub_area;
                uint rk = gk - co * k_sub_area;
                uint j = rk / p.kw;
                s_co[tid] = co;
                s_j[tid] = j;
                s_ky[tid] = phase + j * p.sh;
                s_kx[tid] = rk - j * p.kw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint kk = idx / BM;
            uint r = idx % BM;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int oh_i = int(s_qh[r]) - int(s_j[kk]);
                int nw = int(s_iw[r] + p.pw) - int(s_kx[kk]);
                if (oh_i >= 0 && uint(oh_i) < p.h_out && nw >= 0) {
                    if (p.sw == 1) {
                        uint ow = uint(nw);
                        if (ow < p.w_out) {
                            va = dy_nchw[(((ulong)s_b[r] * p.c_out + s_co[kk]) * p.h_out + uint(oh_i)) * p.w_out + ow];
                        }
                    } else {
                        uint ow = uint(nw) / p.sw;
                        if (ow * p.sw == uint(nw) && ow < p.w_out) {
                            va = dy_nchw[(((ulong)s_b[r] * p.c_out + s_co[kk]) * p.h_out + uint(oh_i)) * p.w_out + ow];
                        }
                    }
                }
            }
            sA[r * PAD + kk] = va;
            uint r_w = idx / BK;
            uint kk_w = idx % BK;
            uint ci = col0 + r_w;
            uint gkw = k0 + kk_w;
            float vb = 0.0f;
            if (ci < p.c_in && gkw < k_tot) {
                vb = w[(ulong)s_co[kk_w] * fan_in + (ulong)ci * k_area + (ulong)s_ky[kk_w] * p.kw + s_kx[kk_w]];
            }
            sB[r_w * PAD + kk_w] = vb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PAD + kk, PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * PAD + kk, PAD, 0, true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * PAD + kk, PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint col = idx / BM;
        uint r = idx % BM;
        uint gr = row0 + r;
        uint ci = col0 + col;
        if (gr < m_tot && ci < p.c_in) {
            ulong dst = (((ulong)s_b[r] * p.c_in + ci) * p.h_in + s_ih[r]) * p.w_in + s_iw[r];
            dx_nchw[dst] = sC[r * BN + col];
        }
    }
}

// 11.3 Hardware BF16 (Metal 3.1+) / FP16 (Metal 2.4) Input + FP32-Acc Mixed-Precision Conv2d
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
typedef bfloat audio_lp_t;
typedef simdgroup_bfloat8x8 audio_lp_mat_t;
#else
typedef half audio_lp_t;
typedef simdgroup_half8x8 audio_lp_mat_t;
#endif

kernel void audio_conv2d_implicit_fwd_f16acc(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y_nchw [[buffer(3)]],
    device float* act_nchw [[buffer(4)]],
    constant ImplicitConv2dParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 40;

    uint hw_out = p.h_out * p.w_out;
    uint m_tot = p.batch * hw_out;
    uint k_area = p.kh * p.kw;
    uint k_tot = p.c_in * k_area;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_tot || col0 >= p.c_out) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup audio_lp_t sA[BM * PAD];
    threadgroup audio_lp_t sB[BN * PAD];
    threadgroup uint s_b[BM], s_oh[BM], s_ow[BM];
    threadgroup uint s_ci[BK], s_ky[BK], s_kx[BK];

    if (tid < BM) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_out;
            uint rem = gr - b * hw_out;
            uint oh = rem / p.w_out;
            s_b[tid] = b; s_oh[tid] = oh; s_ow[tid] = rem - oh * p.w_out;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < k_tot; k0 += BK) {
        if (tid < BK) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint ci = gk / k_area;
                uint rk = gk - ci * k_area;
                uint ky = rk / p.kw;
                s_ci[tid] = ci; s_ky[tid] = ky; s_kx[tid] = rk - ky * p.kw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint kk = idx / BM;
            uint r = idx % BM;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int iy = int(s_oh[r] * p.sh + s_ky[kk]) - int(p.ph);
                int ix = int(s_ow[r] * p.sw + s_kx[kk]) - int(p.pw);
                if (iy >= 0 && iy < int(p.h_in) && ix >= 0 && ix < int(p.w_in)) {
                    va = x[(((ulong)s_b[r] * p.c_in + s_ci[kk]) * p.h_in + uint(iy)) * p.w_in + uint(ix)];
                }
            }
            sA[r * PAD + kk] = audio_lp_t(va);
            uint r_w = idx / BK;
            uint kk_w = idx % BK;
            uint gc = col0 + r_w;
            uint gkw = k0 + kk_w;
            sB[r_w * PAD + kk_w] = audio_lp_t((gc < p.c_out && gkw < k_tot) ? w[(ulong)gc * k_tot + gkw] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            audio_lp_mat_t a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PAD + kk, PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * PAD + kk, PAD, 0, true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * PAD + kk, PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint col = idx / BM;
        uint r = idx % BM;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < m_tot && gc < p.c_out) {
            uint b = s_b[r];
            uint rem = gr - b * hw_out;
            float val = sC[r * BN + col] + bias[gc];
            ulong dst = ((ulong)b * p.c_out + gc) * hw_out + rem;
            y_nchw[dst] = val;
            if (p.has_act != 0) {
                act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
            }
        }
    }
}

kernel void audio_conv2d_implicit_bwd_dw_splitk_f16acc(
    device const float* dy_nchw [[buffer(0)]],
    device const float* x_nchw [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant ImplicitConv2dParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint PA = 40;
    constexpr uint PB = 72;

    uint hw_out = p.h_out * p.w_out;
    uint k_tot = p.batch * hw_out;
    uint k_area = p.kh * p.kw;
    uint fan_in = p.c_in * k_area;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    uint s = tgid.z;
    if (row0 >= p.c_out || col0 >= fan_in || s >= p.splits) return;

    uint k_per = (k_tot + p.splits - 1) / p.splits;
    uint k_start = s * k_per;
    uint k_end = min(k_tot, k_start + k_per);

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float smem[BM * BN]; // 4096 floats (16 KiB) >= (64*40 + 32*72)/2 = 2432 floats!
    threadgroup audio_lp_t* sA = reinterpret_cast<threadgroup audio_lp_t*>(smem);
    threadgroup audio_lp_t* sB = sA + BM * PA;
    threadgroup uint s_ci[BN], s_ky[BN], s_kx[BN];
    threadgroup uint s_b[BK], s_rem[BK], s_oh[BK], s_ow[BK];

    if (tid < BN) {
        uint gc = col0 + tid;
        if (gc < fan_in) {
            uint ci = gc / k_area;
            uint rk = gc - ci * k_area;
            uint ky = rk / p.kw;
            s_ci[tid] = ci; s_ky[tid] = ky; s_kx[tid] = rk - ky * p.kw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        if (tid < BK) {
            uint gk = k0 + tid;
            if (gk < k_end) {
                uint b = gk / hw_out;
                uint rem = gk - b * hw_out;
                uint oh = rem / p.w_out;
                s_b[tid] = b; s_rem[tid] = rem; s_oh[tid] = oh; s_ow[tid] = rem - oh * p.w_out;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint kk = idx % BK;
            uint gk = k0 + kk;
            float va = 0.0f, vb = 0.0f;
            if (gk < k_end) {
                uint b = s_b[kk];
                uint gr = row0 + r;
                if (gr < p.c_out) va = dy_nchw[((ulong)b * p.c_out + gr) * hw_out + s_rem[kk]];
                uint gc = col0 + r;
                if (gc < fan_in) {
                    int iy = int(s_oh[kk] * p.sh + s_ky[r]) - int(p.ph);
                    int ix = int(s_ow[kk] * p.sw + s_kx[r]) - int(p.pw);
                    if (iy >= 0 && iy < int(p.h_in) && ix >= 0 && ix < int(p.w_in)) {
                        vb = x_nchw[(((ulong)b * p.c_in + s_ci[r]) * p.h_in + uint(iy)) * p.w_in + uint(ix)];
                    }
                }
            }
            sA[r * PA + kk] = audio_lp_t(va);
            sB[kk * PB + r] = audio_lp_t(vb);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            audio_lp_mat_t a[4], b[4];
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(a[i], sA + (sg_m * 32 + i * 8) * PA + kk, PA);
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(b[j], sB + kk * PB + (sg_n * 32 + j * 8), PB);
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], smem + (sg_m * 32 + i * 8) * BN + (sg_n * 32 + j * 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong s_base = (ulong)s * p.c_out * fan_in;
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.c_out && gc < fan_in) {
            partial[s_base + (ulong)gr * fan_in + gc] = smem[idx];
        }
    }
}

kernel void audio_conv2d_implicit_bwd_dx_f16acc(
    device const float* dy_nchw [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* dx_nchw [[buffer(2)]],
    constant ImplicitConv2dParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 40;

    uint phase = tgid.z;
    if (phase >= p.sh) return;
    uint first_ih = (phase + p.sh - (p.ph % p.sh)) % p.sh;
    uint h_phase = (p.h_in > first_ih) ? ((p.h_in - 1 - first_ih) / p.sh + 1) : 0;
    uint hw_phase = h_phase * p.w_in;
    uint m_tot = p.batch * hw_phase;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_tot || col0 >= p.c_in) return;

    uint k_area = p.kh * p.kw;
    uint fan_in = p.c_in * k_area;
    uint kh_sub = (p.kh > phase) ? ((p.kh - 1 - phase) / p.sh + 1) : 0;
    uint k_sub_area = kh_sub * p.kw;
    uint k_tot = p.c_out * k_sub_area;
    uint qh_base = (first_ih + p.ph) / p.sh;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup audio_lp_t sA[BM * PAD];
    threadgroup audio_lp_t sB[BN * PAD];
    threadgroup uint s_b[BM], s_ih[BM], s_qh[BM], s_iw[BM];
    threadgroup uint s_co[BK], s_j[BK], s_ky[BK], s_kx[BK];

    if (tid < BM) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_phase;
            uint rem = gr - b * hw_phase;
            uint ih_idx = rem / p.w_in;
            s_b[tid] = b;
            s_ih[tid] = first_ih + ih_idx * p.sh;
            s_qh[tid] = qh_base + ih_idx;
            s_iw[tid] = rem - ih_idx * p.w_in;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < k_tot; k0 += BK) {
        if (tid < BK) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint co = gk / k_sub_area;
                uint rk = gk - co * k_sub_area;
                uint j = rk / p.kw;
                s_co[tid] = co;
                s_j[tid] = j;
                s_ky[tid] = phase + j * p.sh;
                s_kx[tid] = rk - j * p.kw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint kk = idx / BM;
            uint r = idx % BM;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int oh_i = int(s_qh[r]) - int(s_j[kk]);
                int nw = int(s_iw[r] + p.pw) - int(s_kx[kk]);
                if (oh_i >= 0 && uint(oh_i) < p.h_out && nw >= 0) {
                    if (p.sw == 1) {
                        uint ow = uint(nw);
                        if (ow < p.w_out) {
                            va = dy_nchw[(((ulong)s_b[r] * p.c_out + s_co[kk]) * p.h_out + uint(oh_i)) * p.w_out + ow];
                        }
                    } else {
                        uint ow = uint(nw) / p.sw;
                        if (ow * p.sw == uint(nw) && ow < p.w_out) {
                            va = dy_nchw[(((ulong)s_b[r] * p.c_out + s_co[kk]) * p.h_out + uint(oh_i)) * p.w_out + ow];
                        }
                    }
                }
            }
            sA[r * PAD + kk] = audio_lp_t(va);
            uint r_w = idx / BK;
            uint kk_w = idx % BK;
            uint ci = col0 + r_w;
            uint gkw = k0 + kk_w;
            float vb = 0.0f;
            if (ci < p.c_in && gkw < k_tot) {
                vb = w[(ulong)s_co[kk_w] * fan_in + (ulong)ci * k_area + (ulong)s_ky[kk_w] * p.kw + s_kx[kk_w]];
            }
            sB[r_w * PAD + kk_w] = audio_lp_t(vb);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            audio_lp_mat_t a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * PAD + kk, PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * PAD + kk, PAD, 0, true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * PAD + kk, PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint col = idx / BM;
        uint r = idx % BM;
        uint gr = row0 + r;
        uint ci = col0 + col;
        if (gr < m_tot && ci < p.c_in) {
            ulong dst = (((ulong)s_b[r] * p.c_in + ci) * p.h_in + s_ih[r]) * p.w_in + s_iw[r];
            dx_nchw[dst] = sC[r * BN + col];
        }
    }
}

// 11.4 FlashAttention-2 Tiled 16x32 / 16x16 Matrix SDPA (head_dim <= 64, <= 28.2 KiB TG memory!)
// Grid: (ceil(T/16), H, B), TG: (64, 1, 1) — 2 simdgroups, each owns 8 rows x 64 dims.
kernel void audio_sdpa_flash_fwd_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* lse [[buffer(5)]],
    constant AudioSdpaParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 16;
    constexpr uint BC = 32;
    constexpr uint HD_PAD = 68;
    constexpr uint S_PAD = 36;

    uint q0 = tgid.x * BR;
    uint h = tgid.y;
    uint b = tgid.z;
    if (q0 >= p.t_len || h >= p.heads || b >= p.batch) return;

    uint tid = sgitg * 32 + lane;
    ulong stride_t = (ulong)p.heads * p.head_dim;
    ulong hb_base = ((ulong)b * p.t_len * p.heads + h) * p.head_dim;
    device const float* mask_b = mask + (ulong)b * p.t_len;

    // Total TG memory: (16+16+32)*68*4 + 16*36*4 + 256 = 19,968 bytes (19.5 KiB!)
    threadgroup float sQ[BR * HD_PAD];
    threadgroup float sKV[BC * HD_PAD]; // reused for K then V
    threadgroup float sO[BR * HD_PAD];
    threadgroup float sS[BR * S_PAD];
    threadgroup float sM[BC];
    threadgroup float s_max[BR];
    threadgroup float s_lsum[BR];

    for (uint idx = tid; idx < BR * 64; idx += 64) {
        uint r = idx >> 6;
        uint d = idx & 63u;
        uint qi = q0 + r;
        sQ[r * HD_PAD + d] = (qi < p.t_len && d < p.head_dim) ? q[hb_base + (ulong)qi * stride_t + d] : 0.0f;
        sO[r * HD_PAD + d] = 0.0f;
    }
    if (tid < BR) {
        s_max[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_sg = sgitg * 8;
    for (uint k0 = 0; k0 < p.t_len; k0 += BC) {
        if (tid < BC) {
            uint ki = k0 + tid;
            sM[tid] = (ki < p.t_len && mask_b[ki] > 0.5f) ? 1.0f : 0.0f;
        }
        // Load K tile into sKV
        for (uint idx = tid; idx < BC * 64; idx += 64) {
            uint r = idx >> 6;
            uint d = idx & 63u;
            uint ki = k0 + r;
            sKV[r * HD_PAD + d] = (ki < p.t_len && d < p.head_dim) ? k[hb_base + (ulong)ki * stride_t + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute S[16, 32] = Q[16, 64] @ K[32, 64]^T
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < p.head_dim; d0 += 8) {
            simdgroup_float8x8 qa, k0m, k1m, k2m, k3m;
            simdgroup_load(qa, sQ + row_sg * HD_PAD + d0, HD_PAD);
            simdgroup_load(k0m, sKV + 0 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(k1m, sKV + 8 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(k2m, sKV + 16 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(k3m, sKV + 24 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_multiply_accumulate(s0, qa, k0m, s0);
            simdgroup_multiply_accumulate(s1, qa, k1m, s1);
            simdgroup_multiply_accumulate(s2, qa, k2m, s2);
            simdgroup_multiply_accumulate(s3, qa, k3m, s3);
        }
        simdgroup_store(s0, sS + row_sg * S_PAD + 0, S_PAD);
        simdgroup_store(s1, sS + row_sg * S_PAD + 8, S_PAD);
        simdgroup_store(s2, sS + row_sg * S_PAD + 16, S_PAD);
        simdgroup_store(s3, sS + row_sg * S_PAD + 24, S_PAD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax per row + load V into sKV concurrently after barrier
        for (uint rr = 0; rr < 8; ++rr) {
            uint r = row_sg + rr;
            float valid = sM[lane];
            float sc = (valid > 0.5f) ? (sS[r * S_PAD + lane] * p.scale) : -1e30f;
            float blk_max = simd_max(sc);
            float m_old = s_max[r];
            float m_new = max(m_old, blk_max);
            float eo = (m_old > -1e29f) ? exp(m_old - m_new) : 0.0f;
            float pv = (valid > 0.5f && m_new > -1e29f) ? exp(sc - m_new) : 0.0f;
            float p_sum = simd_sum(pv);
            sS[r * S_PAD + lane] = pv;
            if (eo != 1.0f) {
                sO[r * HD_PAD + lane] *= eo;
                sO[r * HD_PAD + lane + 32] *= eo;
            }
            if (lane == 0) {
                s_max[r] = m_new;
                s_lsum[r] = fma(s_lsum[r], eo, p_sum);
            }
        }
        // Load V tile into sKV (all threads already finished reading K before the previous barrier!)
        for (uint idx = tid; idx < BC * 64; idx += 64) {
            uint r = idx >> 6;
            uint d = idx & 63u;
            uint ki = k0 + r;
            sKV[r * HD_PAD + d] = (ki < p.t_len && d < p.head_dim) ? v[hb_base + (ulong)ki * stride_t + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O[row_sg..+8, 0..64] += P[row_sg..+8, 0..32] @ V[0..32, 0..64]
        for (uint d_blk = 0; d_blk < 64; d_blk += 32) {
            if (d_blk >= p.head_dim) break;
            simdgroup_float8x8 o0, o1, o2, o3;
            simdgroup_load(o0, sO + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_load(o1, sO + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_load(o2, sO + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_load(o3, sO + row_sg * HD_PAD + d_blk + 24, HD_PAD);
            for (uint kk = 0; kk < BC; kk += 8) {
                simdgroup_float8x8 pm, v0, v1, v2, v3;
                simdgroup_load(pm, sS + row_sg * S_PAD + kk, S_PAD);
                simdgroup_load(v0, sKV + kk * HD_PAD + d_blk + 0, HD_PAD);
                simdgroup_load(v1, sKV + kk * HD_PAD + d_blk + 8, HD_PAD);
                simdgroup_load(v2, sKV + kk * HD_PAD + d_blk + 16, HD_PAD);
                simdgroup_load(v3, sKV + kk * HD_PAD + d_blk + 24, HD_PAD);
                simdgroup_multiply_accumulate(o0, pm, v0, o0);
                simdgroup_multiply_accumulate(o1, pm, v1, o1);
                simdgroup_multiply_accumulate(o2, pm, v2, o2);
                simdgroup_multiply_accumulate(o3, pm, v3, o3);
            }
            simdgroup_store(o0, sO + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_store(o1, sO + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_store(o2, sO + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_store(o3, sO + row_sg * HD_PAD + d_blk + 24, HD_PAD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < BR * 64; idx += 64) {
        uint r = idx >> 6;
        uint d = idx & 63u;
        uint qi = q0 + r;
        if (qi < p.t_len && d < p.head_dim) {
            float l = s_lsum[r];
            out[hb_base + (ulong)qi * stride_t + d] = (l > 0.0f) ? (sO[r * HD_PAD + d] / l) : 0.0f;
        }
    }
    if (tid < BR) {
        uint qi = q0 + tid;
        if (qi < p.t_len) {
            float l = s_lsum[tid];
            lse[((ulong)b * p.heads + h) * p.t_len + qi] = (l > 0.0f) ? (s_max[tid] + log(l)) : 0.0f;
        }
    }
}

// FlashAttention-2 Tiled 16x32 Backward dQ + D_i (26.0 KiB TG memory, zero K/V reload!)
// Grid: (ceil(T/16), H, B), TG: (64, 1, 1)
kernel void audio_sdpa_flash_bwd_dq_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device const float* out [[buffer(4)]],
    device const float* dout [[buffer(5)]],
    device const float* lse [[buffer(6)]],
    device float* dq [[buffer(7)]],
    device float* d_buf [[buffer(8)]],
    constant AudioSdpaParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 16;
    constexpr uint BC = 32;
    constexpr uint HD_PAD = 68;
    constexpr uint S_PAD = 36;

    uint q0 = tgid.x * BR;
    uint h = tgid.y;
    uint b = tgid.z;
    if (q0 >= p.t_len || h >= p.heads || b >= p.batch) return;

    uint tid = sgitg * 32 + lane;
    ulong stride_t = (ulong)p.heads * p.head_dim;
    ulong hb_base = ((ulong)b * p.t_len * p.heads + h) * p.head_dim;
    ulong lse_base = ((ulong)b * p.heads + h) * p.t_len;
    device const float* mask_b = mask + (ulong)b * p.t_len;

    // Total TG memory: (16*3 + 32)*68*4 + 16*36*2*4 + 256 = 26,624 bytes (26.0 KiB!)
    threadgroup float sQ[BR * HD_PAD];
    threadgroup float sdO[BR * HD_PAD];
    threadgroup float sdQ[BR * HD_PAD];
    threadgroup float sKV[BC * HD_PAD]; // Stage 1: V -> dP, Stage 2: K -> S, dS, dQ += dS @ K
    threadgroup float sS[BR * S_PAD];
    threadgroup float sDP[BR * S_PAD];
    threadgroup float sM[BC];
    threadgroup float s_lse[BR];
    threadgroup float s_di[BR];

    for (uint idx = tid; idx < BR * 64; idx += 64) {
        uint r = idx >> 6;
        uint d = idx & 63u;
        uint qi = q0 + r;
        bool ok = (qi < p.t_len && d < p.head_dim);
        sQ[r * HD_PAD + d] = ok ? q[hb_base + (ulong)qi * stride_t + d] : 0.0f;
        sdO[r * HD_PAD + d] = ok ? dout[hb_base + (ulong)qi * stride_t + d] : 0.0f;
        sdQ[r * HD_PAD + d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_sg = sgitg * 8;
    for (uint rr = 0; rr < 8; ++rr) {
        uint r = row_sg + rr;
        uint qi = q0 + r;
        float part = 0.0f;
        if (qi < p.t_len) {
            if (lane < p.head_dim) part += sdO[r * HD_PAD + lane] * out[hb_base + (ulong)qi * stride_t + lane];
            if (lane + 32 < p.head_dim) part += sdO[r * HD_PAD + lane + 32] * out[hb_base + (ulong)qi * stride_t + lane + 32];
        }
        float di = simd_sum(part);
        if (lane == 0) {
            s_di[r] = di;
            if (qi < p.t_len) {
                d_buf[lse_base + qi] = di;
                s_lse[r] = lse[lse_base + qi];
            } else {
                s_lse[r] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0; k0 < p.t_len; k0 += BC) {
        if (tid < BC) {
            uint ki = k0 + tid;
            sM[tid] = (ki < p.t_len && mask_b[ki] > 0.5f) ? 1.0f : 0.0f;
        }
        // Stage 1: Load V into sKV, compute dP = dO @ V^T
        for (uint idx = tid; idx < BC * 64; idx += 64) {
            uint r = idx >> 6;
            uint d = idx & 63u;
            uint ki = k0 + r;
            sKV[r * HD_PAD + d] = (ki < p.t_len && d < p.head_dim) ? v[hb_base + (ulong)ki * stride_t + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 p0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < p.head_dim; d0 += 8) {
            simdgroup_float8x8 doa, vm0, vm1, vm2, vm3;
            simdgroup_load(doa, sdO + row_sg * HD_PAD + d0, HD_PAD);
            simdgroup_load(vm0, sKV + 0 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(vm1, sKV + 8 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(vm2, sKV + 16 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(vm3, sKV + 24 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_multiply_accumulate(p0, doa, vm0, p0);
            simdgroup_multiply_accumulate(p1, doa, vm1, p1);
            simdgroup_multiply_accumulate(p2, doa, vm2, p2);
            simdgroup_multiply_accumulate(p3, doa, vm3, p3);
        }
        simdgroup_store(p0, sDP + row_sg * S_PAD + 0, S_PAD);
        simdgroup_store(p1, sDP + row_sg * S_PAD + 8, S_PAD);
        simdgroup_store(p2, sDP + row_sg * S_PAD + 16, S_PAD);
        simdgroup_store(p3, sDP + row_sg * S_PAD + 24, S_PAD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: Load K into sKV, compute S = Q @ K^T, dS, and dQ += dS @ K
        for (uint idx = tid; idx < BC * 64; idx += 64) {
            uint r = idx >> 6;
            uint d = idx & 63u;
            uint ki = k0 + r;
            sKV[r * HD_PAD + d] = (ki < p.t_len && d < p.head_dim) ? k[hb_base + (ulong)ki * stride_t + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < p.head_dim; d0 += 8) {
            simdgroup_float8x8 qa, km0, km1, km2, km3;
            simdgroup_load(qa, sQ + row_sg * HD_PAD + d0, HD_PAD);
            simdgroup_load(km0, sKV + 0 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(km1, sKV + 8 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(km2, sKV + 16 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(km3, sKV + 24 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_multiply_accumulate(s0, qa, km0, s0);
            simdgroup_multiply_accumulate(s1, qa, km1, s1);
            simdgroup_multiply_accumulate(s2, qa, km2, s2);
            simdgroup_multiply_accumulate(s3, qa, km3, s3);
        }
        simdgroup_store(s0, sS + row_sg * S_PAD + 0, S_PAD);
        simdgroup_store(s1, sS + row_sg * S_PAD + 8, S_PAD);
        simdgroup_store(s2, sS + row_sg * S_PAD + 16, S_PAD);
        simdgroup_store(s3, sS + row_sg * S_PAD + 24, S_PAD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = 0; rr < 8; ++rr) {
            uint r = row_sg + rr;
            float valid = sM[lane];
            float ds = 0.0f;
            if (valid > 0.5f && (q0 + r) < p.t_len) {
                float sc = sS[r * S_PAD + lane] * p.scale;
                float prob = exp(sc - s_lse[r]);
                ds = prob * (sDP[r * S_PAD + lane] - s_di[r]) * p.scale;
            }
            sS[r * S_PAD + lane] = ds;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d_blk = 0; d_blk < 64; d_blk += 32) {
            if (d_blk >= p.head_dim) break;
            simdgroup_float8x8 o0, o1, o2, o3;
            simdgroup_load(o0, sdQ + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_load(o1, sdQ + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_load(o2, sdQ + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_load(o3, sdQ + row_sg * HD_PAD + d_blk + 24, HD_PAD);
            for (uint kk = 0; kk < BC; kk += 8) {
                simdgroup_float8x8 dm, k0m, k1m, k2m, k3m;
                simdgroup_load(dm, sS + row_sg * S_PAD + kk, S_PAD);
                simdgroup_load(k0m, sKV + kk * HD_PAD + d_blk + 0, HD_PAD);
                simdgroup_load(k1m, sKV + kk * HD_PAD + d_blk + 8, HD_PAD);
                simdgroup_load(k2m, sKV + kk * HD_PAD + d_blk + 16, HD_PAD);
                simdgroup_load(k3m, sKV + kk * HD_PAD + d_blk + 24, HD_PAD);
                simdgroup_multiply_accumulate(o0, dm, k0m, o0);
                simdgroup_multiply_accumulate(o1, dm, k1m, o1);
                simdgroup_multiply_accumulate(o2, dm, k2m, o2);
                simdgroup_multiply_accumulate(o3, dm, k3m, o3);
            }
            simdgroup_store(o0, sdQ + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_store(o1, sdQ + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_store(o2, sdQ + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_store(o3, sdQ + row_sg * HD_PAD + d_blk + 24, HD_PAD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < BR * 64; idx += 64) {
        uint r = idx >> 6;
        uint d = idx & 63u;
        uint qi = q0 + r;
        if (qi < p.t_len && d < p.head_dim) {
            dq[hb_base + (ulong)qi * stride_t + d] = sdQ[r * HD_PAD + d];
        }
    }
}

// FlashAttention-2 Tiled 16x16 Backward dK, dV (28.2 KiB TG memory, zero Q/dO reload!)
// Grid: (ceil(T/16), H, B), TG: (64, 1, 1)
kernel void audio_sdpa_flash_bwd_dkv_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device const float* dout [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device const float* d_buf [[buffer(6)]],
    device float* dk [[buffer(7)]],
    device float* dv [[buffer(8)]],
    constant AudioSdpaParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BC = 16;
    constexpr uint BR = 16;
    constexpr uint HD_PAD = 68;
    constexpr uint S_PAD = 20;

    uint k0 = tgid.x * BC;
    uint h = tgid.y;
    uint b = tgid.z;
    if (k0 >= p.t_len || h >= p.heads || b >= p.batch) return;

    uint tid = sgitg * 32 + lane;
    ulong stride_t = (ulong)p.heads * p.head_dim;
    ulong hb_base = ((ulong)b * p.t_len * p.heads + h) * p.head_dim;
    ulong lse_base = ((ulong)b * p.heads + h) * p.t_len;
    device const float* mask_b = mask + (ulong)b * p.t_len;

    // Total TG memory: 6 * 16 * 68 * 4 + 2 * 16 * 20 * 4 + 192 = 28,864 bytes (28.2 KiB!)
    threadgroup float sK[BC * HD_PAD];
    threadgroup float sV[BC * HD_PAD];
    threadgroup float sQ[BR * HD_PAD];
    threadgroup float sdO[BR * HD_PAD];
    threadgroup float sdK[BC * HD_PAD];
    threadgroup float sdV[BC * HD_PAD];
    threadgroup float sP[BC * S_PAD];
    threadgroup float sdS[BC * S_PAD];
    threadgroup float sMK[BC];
    threadgroup float s_lse[BR];
    threadgroup float s_di[BR];

    if (tid < BC) {
        uint ki = k0 + tid;
        sMK[tid] = (ki < p.t_len && mask_b[ki] > 0.5f) ? 1.0f : 0.0f;
    }
    for (uint idx = tid; idx < BC * 64; idx += 64) {
        uint r = idx >> 6;
        uint d = idx & 63u;
        uint ki = k0 + r;
        bool ok = (ki < p.t_len && d < p.head_dim);
        sK[r * HD_PAD + d] = ok ? k[hb_base + (ulong)ki * stride_t + d] : 0.0f;
        sV[r * HD_PAD + d] = ok ? v[hb_base + (ulong)ki * stride_t + d] : 0.0f;
        sdK[r * HD_PAD + d] = 0.0f;
        sdV[r * HD_PAD + d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_sg = sgitg * 8;
    for (uint q0 = 0; q0 < p.t_len; q0 += BR) {
        if (tid < BR) {
            uint qi = q0 + tid;
            s_lse[tid] = (qi < p.t_len) ? lse[lse_base + qi] : 0.0f;
            s_di[tid] = (qi < p.t_len) ? d_buf[lse_base + qi] : 0.0f;
        }
        for (uint idx = tid; idx < BR * 64; idx += 64) {
            uint r = idx >> 6;
            uint d = idx & 63u;
            uint qi = q0 + r;
            bool ok = (qi < p.t_len && d < p.head_dim);
            sQ[r * HD_PAD + d] = ok ? q[hb_base + (ulong)qi * stride_t + d] : 0.0f;
            sdO[r * HD_PAD + d] = ok ? dout[hb_base + (ulong)qi * stride_t + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute S^T[8, 16] = K @ Q^T and dP^T[8, 16] = V @ dO^T
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < p.head_dim; d0 += 8) {
            simdgroup_float8x8 ka, va, qm0, qm1, om0, om1;
            simdgroup_load(ka, sK + row_sg * HD_PAD + d0, HD_PAD);
            simdgroup_load(va, sV + row_sg * HD_PAD + d0, HD_PAD);
            simdgroup_load(qm0, sQ + 0 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(qm1, sQ + 8 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(om0, sdO + 0 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_load(om1, sdO + 8 * HD_PAD + d0, HD_PAD, 0, true);
            simdgroup_multiply_accumulate(s0, ka, qm0, s0);
            simdgroup_multiply_accumulate(s1, ka, qm1, s1);
            simdgroup_multiply_accumulate(p0, va, om0, p0);
            simdgroup_multiply_accumulate(p1, va, om1, p1);
        }
        simdgroup_store(s0, sP + row_sg * S_PAD + 0, S_PAD);
        simdgroup_store(s1, sP + row_sg * S_PAD + 8, S_PAD);
        simdgroup_store(p0, sdS + row_sg * S_PAD + 0, S_PAD);
        simdgroup_store(p1, sdS + row_sg * S_PAD + 8, S_PAD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 32 lanes process 2 rows x 16 cols per iteration (4 iterations = 8 rows!)
        uint sub_r = lane >> 4;
        uint col = lane & 15u;
        uint qi = q0 + col;
        for (uint rr = 0; rr < 8; rr += 2) {
            uint r = row_sg + rr + sub_r;
            float prob = 0.0f;
            float ds = 0.0f;
            if (sMK[r] > 0.5f && qi < p.t_len) {
                float sc = sP[r * S_PAD + col] * p.scale;
                prob = exp(sc - s_lse[col]);
                ds = prob * (sdS[r * S_PAD + col] - s_di[col]) * p.scale;
            }
            sP[r * S_PAD + col] = prob;
            sdS[r * S_PAD + col] = ds;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // dV += P^T @ dO, dK += dS^T @ Q
        for (uint d_blk = 0; d_blk < 64; d_blk += 32) {
            if (d_blk >= p.head_dim) break;
            simdgroup_float8x8 v0, v1, v2, v3, k0a, k1a, k2a, k3a;
            simdgroup_load(v0, sdV + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_load(v1, sdV + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_load(v2, sdV + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_load(v3, sdV + row_sg * HD_PAD + d_blk + 24, HD_PAD);
            simdgroup_load(k0a, sdK + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_load(k1a, sdK + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_load(k2a, sdK + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_load(k3a, sdK + row_sg * HD_PAD + d_blk + 24, HD_PAD);
            for (uint kk = 0; kk < BR; kk += 8) {
                simdgroup_float8x8 pm, dm, om0, om1, om2, om3, qm0, qm1, qm2, qm3;
                simdgroup_load(pm, sP + row_sg * S_PAD + kk, S_PAD);
                simdgroup_load(dm, sdS + row_sg * S_PAD + kk, S_PAD);
                simdgroup_load(om0, sdO + kk * HD_PAD + d_blk + 0, HD_PAD);
                simdgroup_load(om1, sdO + kk * HD_PAD + d_blk + 8, HD_PAD);
                simdgroup_load(om2, sdO + kk * HD_PAD + d_blk + 16, HD_PAD);
                simdgroup_load(om3, sdO + kk * HD_PAD + d_blk + 24, HD_PAD);
                simdgroup_load(qm0, sQ + kk * HD_PAD + d_blk + 0, HD_PAD);
                simdgroup_load(qm1, sQ + kk * HD_PAD + d_blk + 8, HD_PAD);
                simdgroup_load(qm2, sQ + kk * HD_PAD + d_blk + 16, HD_PAD);
                simdgroup_load(qm3, sQ + kk * HD_PAD + d_blk + 24, HD_PAD);
                simdgroup_multiply_accumulate(v0, pm, om0, v0);
                simdgroup_multiply_accumulate(v1, pm, om1, v1);
                simdgroup_multiply_accumulate(v2, pm, om2, v2);
                simdgroup_multiply_accumulate(v3, pm, om3, v3);
                simdgroup_multiply_accumulate(k0a, dm, qm0, k0a);
                simdgroup_multiply_accumulate(k1a, dm, qm1, k1a);
                simdgroup_multiply_accumulate(k2a, dm, qm2, k2a);
                simdgroup_multiply_accumulate(k3a, dm, qm3, k3a);
            }
            simdgroup_store(v0, sdV + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_store(v1, sdV + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_store(v2, sdV + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_store(v3, sdV + row_sg * HD_PAD + d_blk + 24, HD_PAD);
            simdgroup_store(k0a, sdK + row_sg * HD_PAD + d_blk + 0, HD_PAD);
            simdgroup_store(k1a, sdK + row_sg * HD_PAD + d_blk + 8, HD_PAD);
            simdgroup_store(k2a, sdK + row_sg * HD_PAD + d_blk + 16, HD_PAD);
            simdgroup_store(k3a, sdK + row_sg * HD_PAD + d_blk + 24, HD_PAD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < BC * 64; idx += 64) {
        uint r = idx >> 6;
        uint d = idx & 63u;
        uint ki = k0 + r;
        if (ki < p.t_len && d < p.head_dim) {
            dk[hb_base + (ulong)ki * stride_t + d] = (sMK[r] > 0.5f) ? sdK[r * HD_PAD + d] : 0.0f;
            dv[hb_base + (ulong)ki * stride_t + d] = (sMK[r] > 0.5f) ? sdV[r * HD_PAD + d] : 0.0f;
        }
    }
}

// 11.5 Epilogue-Fused Kernels: GEMM+GELU, GEMM+ResScaleAdd, STFT+Mag, Embed+Domain
kernel void audio_f32_gemm_nt_gelu(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* pre_out [[buffer(3)]],
    device float* gelu_out [[buffer(4)]],
    constant AudioGemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint kk = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            sA[r * BK_PAD + kk] = (gr < p.m && gk < p.k) ? a[(ulong)gr * p.k + gk] : 0.0f;
            uint gc = col0 + r;
            sB[r * BK_PAD + kk] = (gc < p.n && gk < p.k) ? b[(ulong)gc * p.k + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.m && gc < p.n) {
            float v = p.alpha * sC[idx] + bias[gc];
            ulong dst = (ulong)gr * p.n + gc;
            pre_out[dst] = v;
            gelu_out[dst] = 0.5f * v * (1.0f + erf_approx(v * 0.7071067811865475f));
        }
    }
}

kernel void audio_f32_gemm_nt_res_scale(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* res [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device float* raw_out [[buffer(5)]],
    device float* fused_out [[buffer(6)]],
    constant AudioGemmParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint kk = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            sA[r * BK_PAD + kk] = (gr < p.m && gk < p.k) ? a[(ulong)gr * p.k + gk] : 0.0f;
            uint gc = col0 + r;
            sB[r * BK_PAD + kk] = (gc < p.n && gk < p.k) ? b[(ulong)gc * p.k + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    simdgroup_store(acc00, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sC + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sC + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < p.m && gc < p.n) {
            float v = p.alpha * sC[idx] + bias[gc];
            ulong dst = (ulong)gr * p.n + gc;
            raw_out[dst] = v;
            fused_out[dst] = fma(v, gamma[gc], res[dst]);
        }
    }
}

// Fused STFT forward + magnitude write (eliminates separate spec_mag_fwd pass!)
kernel void audio_stft_fwd_mag_f32(
    device const float* wav [[buffer(0)]],
    device const float* win [[buffer(1)]],
    device float* spec [[buffer(2)]],
    device float* mag [[buffer(3)]],
    constant StftParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint f = tgid.x;
    uint b = tgid.y;
    if (f >= p.n_frames || b >= p.batch) return;

    threadgroup float re[2048];
    threadgroup float im[2048];
    int start = int(f * p.hop) - (p.center != 0 ? int(p.n_fft / 2) : 0);
    ulong w_base = (ulong)b * p.wav_len;

    for (uint i = tid; i < p.n_fft; i += 256) {
        int pos = start + int(i);
        float sample = 0.0f;
        if (p.center != 0) {
            sample = wav[w_base + uint(reflect_index(pos, int(p.wav_len)))];
        } else if (pos >= 0 && pos < int(p.wav_len)) {
            sample = wav[w_base + uint(pos)];
        }
        re[i] = sample * win[i];
        im[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fft_inplace(re, im, p.n_fft, p.log2_n, tid, 256, -1.0f);

    ulong m_base = ((ulong)b * p.n_frames + f) * p.n_freq;
    ulong s_base = m_base * 2;
    for (uint k = tid; k < p.n_freq; k += 256) {
        float r = re[k];
        float ii = im[k];
        spec[s_base + k * 2 + 0] = r;
        spec[s_base + k * 2 + 1] = ii;
        mag[m_base + k] = sqrt(fma(r, r, ii * ii) + 1e-7f);
    }
}

// GPU Embedding + Domain broadcast add: out[b, s, d] = emb[ids[b, s], d] + dom[domains[b], d]
kernel void audio_embed_dom_fwd_f32(
    device const float* emb [[buffer(0)]],
    device const float* dom_emb [[buffer(1)]],
    device const uint* ids [[buffer(2)]],
    device const uint* domains [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant EmbedDomParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    uint b = gid.z;
    if (d >= p.dim || s >= p.seq_len || b >= p.batch) return;
    uint tok = ids[(ulong)b * p.seq_len + s];
    uint dm = domains[b];
    out[((ulong)b * p.seq_len + s) * p.dim + d] = emb[(ulong)tok * p.dim + d] + dom_emb[(ulong)dm * p.dim + d];
}

// GPU Domain broadcast add in-place: x[b, s, d] += dom[domains[b], d]
kernel void audio_add_dom_f32(
    device const float* dom_emb [[buffer(0)]],
    device const uint* domains [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant EmbedDomParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    uint b = gid.z;
    if (d >= p.dim || s >= p.seq_len || b >= p.batch) return;
    uint dm = domains[b];
    x[((ulong)b * p.seq_len + s) * p.dim + d] += dom_emb[(ulong)dm * p.dim + d];
}

// ---------------------------------------------------------------------------
// 9. Tier-C v2 Primitives: ConvTranspose1d (col2im+bias), Snake1d, LSGAN,
//    Last-Frame Replicate Pad, AdaLN Mod/GateRes, Masked BCE
// ---------------------------------------------------------------------------

// col[B * T_out, C_in * K] -> out[B, T_in, C_in] + bias[C_in] (exact ConvTranspose1d fwd)
kernel void audio_col2im_1d_bias_f32(
    device const float* col [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Im2Col1dParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint ti = gid.y;
    uint b = gid.z;
    if (c >= p.c_in || ti >= p.t_in || b >= p.batch) return;

    uint cols = p.c_in * p.kernel_size;
    float acc = bias[c];
    for (uint k = 0; k < p.kernel_size; ++k) {
        int num = int(ti) + int(p.pad) - int(k * p.dilation);
        if (num >= 0 && (num % int(p.stride)) == 0) {
            uint to = uint(num / int(p.stride));
            if (to < p.t_out) {
                ulong row = (ulong)b * p.t_out + to;
                acc += col[row * cols + c * p.kernel_size + k];
            }
        }
    }
    out[((ulong)b * p.t_in + ti) * p.c_in + c] = acc;
}

// BigVGAN Snake1d forward: y = x + sin^2(a * x) / a, a = exp(clamp(log_alpha, -eps, eps))
// x[rows, cols], log_alpha[cols], y[rows, cols]
kernel void audio_snake1d_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* log_alpha [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    float a = (p.eps > 0.0f) ? exp(clamp(log_alpha[c], -p.eps, p.eps)) : log_alpha[c];
    ulong idx = (ulong)r * p.cols + c;
    float xv = x[idx];
    float s = sin(a * xv);
    y[idx] = (fabs(a) > 1e-7f) ? (xv + (s * s) / a) : xv;
}

// Snake1d backward dx: dx = beta * dx + dy * (1 + sin(2 * a * x))
kernel void audio_snake1d_bwd_dx_f32(
    device const float* x [[buffer(0)]],
    device const float* log_alpha [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    float a = (p.eps > 0.0f) ? exp(clamp(log_alpha[c], -p.eps, p.eps)) : log_alpha[c];
    ulong idx = (ulong)r * p.cols + c;
    float xv = x[idx];
    float g = dy[idx] * (1.0f + sin(2.0f * a * xv));
    dx[idx] = (p.beta != 0.0f) ? fma(p.beta, dx[idx], g) : g;
}

// Snake1d backward d(log_alpha) per channel c (atomic-free 256-thread TG reduction)
// Grid: (cols, 1, 1), TG: (256, 1, 1)
kernel void audio_snake1d_bwd_dalpha_f32(
    device const float* x [[buffer(0)]],
    device const float* log_alpha [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dlog_alpha [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid;
    if (c >= p.cols) return;
    float raw_u = log_alpha[c];
    bool is_log = p.eps > 0.0f;
    bool clamped = is_log && ((raw_u <= -p.eps) || (raw_u >= p.eps));
    float a = is_log ? exp(clamp(raw_u, -p.eps, p.eps)) : raw_u;
    float inv_a = (fabs(a) > 1e-7f) ? (1.0f / a) : 0.0f;

    float acc = 0.0f;
    if (!clamped && fabs(a) > 1e-7f) {
        for (uint r = tid; r < p.rows; r += 256) {
            ulong idx = (ulong)r * p.cols + c;
            float xv = x[idx];
            float s = sin(a * xv);
            float deriv = xv * sin(2.0f * a * xv) - (s * s) * inv_a;
            if (!is_log) deriv *= inv_a;
            acc = fma(dy[idx], deriv, acc);
        }
    }
    threadgroup float sdata[256];
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        dlog_alpha[c] = (p.beta != 0.0f) ? fma(p.beta, dlog_alpha[c], sdata[0]) : sdata[0];
    }
}

// LSGAN loss & grad: elem_loss = (v - target)^2, dlogits = 2 * scale * (v - target)
// param = scale (e.g. w / n), beta = target (1.0 or 0.0)
kernel void audio_lsgan_f32(
    device const float* logits [[buffer(0)]],
    device float* dlogits [[buffer(1)]],
    device float* elem_loss [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float diff = logits[gid] - p.beta;
    elem_loss[gid] = diff * diff;
    dlogits[gid] = 2.0f * p.param * diff;
}

// Replicate-pad last frame: in[B, T, D] -> out[B, T + 1, D] (seq_len = T)
kernel void audio_pad_last_frame_f32(
    device const float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant EmbedDomParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (d >= p.dim || t > p.seq_len || b >= p.batch) return;
    uint src_t = (t < p.seq_len) ? t : (p.seq_len - 1);
    out[((ulong)b * (p.seq_len + 1) + t) * p.dim + d] =
        inp[((ulong)b * p.seq_len + src_t) * p.dim + d];
}

// Adjoint of pad_last_frame: dout[B, T + 1, D] -> dinp[B, T, D]
kernel void audio_pad_last_frame_bwd_f32(
    device const float* dout [[buffer(0)]],
    device float* dinp [[buffer(1)]],
    constant EmbedDomParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (d >= p.dim || t >= p.seq_len || b >= p.batch) return;
    ulong base_out = (ulong)b * (p.seq_len + 1);
    float v = dout[(base_out + t) * p.dim + d];
    if (t + 1 == p.seq_len) {
        v += dout[(base_out + p.seq_len) * p.dim + d];
    }
    dinp[((ulong)b * p.seq_len + t) * p.dim + d] = v;
}

// AdaLN modulation forward: out[b, t, c] = h[b, t, c] * (1 + scale[b, c]) + shift[b, c]
// ada[b, 3*c]: [shift (0..c), scale (c..2c), gate (2c..3c)]
kernel void audio_ada_mod_fwd_f32(
    device const float* h [[buffer(0)]],
    device const float* ada [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedDomParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= p.dim || t >= p.seq_len || b >= p.batch) return;
    ulong ab = (ulong)b * (p.dim * 3);
    float shift = ada[ab + c];
    float scale = ada[ab + p.dim + c];
    ulong idx = ((ulong)b * p.seq_len + t) * p.dim + c;
    out[idx] = fma(h[idx], 1.0f + scale, shift);
}

// AdaLN modulation backward dh + per-(b, c) reduction into dada[b, 3*c] (shift & scale slots)
// Grid: (dim, batch, 1), TG: (256, 1, 1)
kernel void audio_ada_mod_bwd_f32(
    device const float* h [[buffer(0)]],
    device const float* ada [[buffer(1)]],
    device const float* dout [[buffer(2)]],
    device float* dh [[buffer(3)]],
    device float* dada [[buffer(4)]],
    constant EmbedDomParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint b = tgid.y;
    if (c >= p.dim || b >= p.batch) return;
    ulong ab = (ulong)b * (p.dim * 3);
    float s1 = 1.0f + ada[ab + p.dim + c];
    float acc_shift = 0.0f;
    float acc_scale = 0.0f;
    for (uint t = tid; t < p.seq_len; t += 256) {
        ulong idx = ((ulong)b * p.seq_len + t) * p.dim + c;
        float dy = dout[idx];
        dh[idx] = dy * s1;
        acc_shift += dy;
        acc_scale = fma(dy, h[idx], acc_scale);
    }
    threadgroup float s_sh[256];
    threadgroup float s_sc[256];
    s_sh[tid] = acc_shift;
    s_sc[tid] = acc_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sh[tid] += s_sh[tid + s];
            s_sc[tid] += s_sc[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        dada[ab + c] = s_sh[0];
        dada[ab + p.dim + c] = s_sc[0];
    }
}

// AdaLN gated residual forward: out[b, t, c] = res[b, t, c] + h[b, t, c] * tanh(gate[b, c])
kernel void audio_ada_gate_res_fwd_f32(
    device const float* res [[buffer(0)]],
    device const float* h [[buffer(1)]],
    device const float* ada [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant EmbedDomParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= p.dim || t >= p.seq_len || b >= p.batch) return;
    float g = tanh(ada[(ulong)b * (p.dim * 3) + p.dim * 2 + c]);
    ulong idx = ((ulong)b * p.seq_len + t) * p.dim + c;
    out[idx] = fma(h[idx], g, res[idx]);
}

// AdaLN gated residual backward dh + gate slot of dada[b, 3*c] (dres == dout directly)
// Grid: (dim, batch, 1), TG: (256, 1, 1)
kernel void audio_ada_gate_res_bwd_f32(
    device const float* h [[buffer(0)]],
    device const float* ada [[buffer(1)]],
    device const float* dout [[buffer(2)]],
    device float* dh [[buffer(3)]],
    device float* dada [[buffer(4)]],
    constant EmbedDomParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint b = tgid.y;
    if (c >= p.dim || b >= p.batch) return;
    ulong ab = (ulong)b * (p.dim * 3);
    float th = tanh(ada[ab + p.dim * 2 + c]);
    float dth = 1.0f - th * th;
    float acc_g = 0.0f;
    for (uint t = tid; t < p.seq_len; t += 256) {
        ulong idx = ((ulong)b * p.seq_len + t) * p.dim + c;
        float dy = dout[idx];
        dh[idx] = dy * th;
        acc_g = fma(dy, h[idx], acc_g);
    }
    threadgroup float sg[256];
    sg[tid] = acc_g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sg[tid] += sg[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        dada[ab + p.dim * 2 + c] = sg[0] * dth;
    }
}

// Masked BCEWithLogits: loss = mask * (max(z,0) - z*y + log(1 + exp(-|z|))), dz = mask * scale * (sig(z) - y)
kernel void audio_bce_logits_f32(
    device const float* logits [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device const float* mask [[buffer(2)]],
    device float* dlogits [[buffer(3)]],
    device float* elem_loss [[buffer(4)]],
    constant ElemParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float m = mask[gid];
    float z = logits[gid];
    float y = target[gid];
    float abs_z = fabs(z);
    float loss = max(z, 0.0f) - z * y + log(1.0f + exp(-abs_z));
    float sig = (z >= 0.0f) ? (1.0f / (1.0f + exp(-z))) : (exp(z) / (1.0f + exp(z)));
    elem_loss[gid] = m * loss;
    dlogits[gid] = m * p.param * (sig - y);
}

// Per-channel InstanceNorm1d / AdaIN1d over time T on [B, T, C] (channel-last):
// y[b, t, c] = (add_one + gb[b, c]) * (x[b, t, c] - mean[b, c]) * rstd[b, c] + gb[b, C + c]
// Grid: (C, B, 1), TG: (256, 1, 1)
struct AdaIn1dParams {
    uint batch;
    uint t_len;
    uint channels;
    uint add_one;
    float eps;
    float _pad0;
    float _pad1;
    float _pad2;
};

// Coalesced 32-channel tiled InstanceNorm1d / AdaIN1d over time T on [B, T, C] (channel-last):
// Grid: (ceil(C/32), B, 1), TG: (32, 8, 1) -> 128B coalesced loads/stores along C!
kernel void audio_adain1d_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device float* y [[buffer(2)]],
    device float* mean_out [[buffer(3)]],
    device float* rstd_out [[buffer(4)]],
    constant AdaIn1dParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    uint lane = ltid.x;
    uint ty = ltid.y;
    uint c = tgid.x * 32u + lane;
    uint b = tgid.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);

    float s_sum = 0.0f;
    if (valid) {
        ulong base = (ulong)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            s_sum += x[base + (ulong)t * p.channels];
        }
    }
    threadgroup float sh[8][33];
    sh[ty][lane] = s_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u) sh[0][lane] += sh[1][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = sh[0][lane] / float(p.t_len);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v_sum = 0.0f;
    if (valid) {
        ulong base = (ulong)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            float d = x[base + (ulong)t * p.channels] - mu;
            v_sum = fma(d, d, v_sum);
        }
    }
    sh[ty][lane] = v_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u) sh[0][lane] += sh[1][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = rsqrt(sh[0][lane] / float(p.t_len) + p.eps);

    if (!valid) return;
    if (ty == 0u) {
        ulong bc = (ulong)b * p.channels + c;
        mean_out[bc] = mu;
        rstd_out[bc] = rstd;
    }

    ulong gb_base = (ulong)b * (p.channels * 2u);
    float scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
    float shift = gb[gb_base + p.channels + c];
    ulong base = (ulong)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        ulong idx = base + (ulong)t * p.channels;
        float xhat = (x[idx] - mu) * rstd;
        y[idx] = fma(xhat, scale, shift);
    }
}

// Coalesced atomic-free exact AdaIN1d / InstanceNorm1d backward: dx [B, T, C] and dgb [B, 2*C].
// Grid: (ceil(C/32), B, 1), TG: (32, 8, 1)
kernel void audio_adain1d_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device const float* dy [[buffer(4)]],
    device float* dx [[buffer(5)]],
    device float* dgb [[buffer(6)]],
    constant AdaIn1dParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    uint lane = ltid.x;
    uint ty = ltid.y;
    uint c = tgid.x * 32u + lane;
    uint b = tgid.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);

    float mu = 0.0f, rstd = 0.0f, scale = 0.0f;
    ulong gb_base = (ulong)b * (p.channels * 2u);
    float dg = 0.0f, db = 0.0f;
    if (valid) {
        ulong bc = (ulong)b * p.channels + c;
        mu = mean_in[bc];
        rstd = rstd_in[bc];
        scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
        ulong base = (ulong)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            ulong idx = base + (ulong)t * p.channels;
            float xhat = (x[idx] - mu) * rstd;
            float g = dy[idx];
            dg = fma(g, xhat, dg);
            db += g;
        }
    }
    threadgroup float sh_g[8][33];
    threadgroup float sh_b[8][33];
    sh_g[ty][lane] = dg;
    sh_b[ty][lane] = db;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 4u) { sh_g[ty][lane] += sh_g[ty + 4u][lane]; sh_b[ty][lane] += sh_b[ty + 4u][lane]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 2u) { sh_g[ty][lane] += sh_g[ty + 2u][lane]; sh_b[ty][lane] += sh_b[ty + 2u][lane]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u) { sh_g[0][lane] += sh_g[1][lane]; sh_b[0][lane] += sh_b[1][lane]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) return;
    float sum_dg = sh_g[0][lane];
    float sum_db = sh_b[0][lane];
    if (ty == 0u) {
        dgb[gb_base + c] = sum_dg;
        dgb[gb_base + p.channels + c] = sum_db;
    }
    float inv_t = 1.0f / float(p.t_len);
    float coeff = rstd * scale;
    ulong base = (ulong)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        ulong idx = base + (ulong)t * p.channels;
        float xhat = (x[idx] - mu) * rstd;
        dx[idx] = coeff * (dy[idx] - (sum_db + xhat * sum_dg) * inv_t);
    }
}

// ---------------------------------------------------------------------------
// Coalesced Fused AdaIN1d + LeakyReLU Forward & Backward (eliminates intermediate HBM trip)
// Reuses AdaIn1dParams with `_pad0` carrying `neg_slope`.
// Grid: (ceil(C/32), B, 1), TG: (32, 8, 1)
// ---------------------------------------------------------------------------

kernel void audio_adain1d_leaky_relu_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device float* y [[buffer(2)]],
    device float* mean_out [[buffer(3)]],
    device float* rstd_out [[buffer(4)]],
    constant AdaIn1dParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    uint lane = ltid.x;
    uint ty = ltid.y;
    uint c = tgid.x * 32u + lane;
    uint b = tgid.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);

    float sum = 0.0f;
    if (valid) {
        ulong base = (ulong)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            sum += x[base + (ulong)t * p.channels];
        }
    }
    threadgroup float sh[8][33];
    sh[ty][lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u) sh[0][lane] += sh[1][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = sh[0][lane] / float(p.t_len);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var_sum = 0.0f;
    if (valid) {
        ulong base = (ulong)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            float d = x[base + (ulong)t * p.channels] - mu;
            var_sum = fma(d, d, var_sum);
        }
    }
    sh[ty][lane] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u) sh[0][lane] += sh[1][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = rsqrt(sh[0][lane] / float(p.t_len) + p.eps);

    if (!valid) return;
    if (ty == 0u) {
        ulong bc = (ulong)b * p.channels + c;
        mean_out[bc] = mu;
        rstd_out[bc] = rstd;
    }

    ulong gb_base = (ulong)b * (p.channels * 2u);
    float scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
    float shift = gb[gb_base + p.channels + c];
    float slope = p._pad0;
    ulong base = (ulong)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        ulong idx = base + (ulong)t * p.channels;
        float pre = fma((x[idx] - mu) * rstd, scale, shift);
        y[idx] = (pre >= 0.0f) ? pre : (pre * slope);
    }
}

kernel void audio_adain1d_leaky_relu_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device const float* dy [[buffer(4)]],
    device float* dx [[buffer(5)]],
    device float* dgb [[buffer(6)]],
    constant AdaIn1dParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    uint lane = ltid.x;
    uint ty = ltid.y;
    uint c = tgid.x * 32u + lane;
    uint b = tgid.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);

    float mu = 0.0f, rstd = 0.0f, scale = 0.0f, shift = 0.0f;
    float slope = p._pad0;
    ulong gb_base = (ulong)b * (p.channels * 2u);
    float dg = 0.0f, db = 0.0f;
    if (valid) {
        ulong bc = (ulong)b * p.channels + c;
        mu = mean_in[bc];
        rstd = rstd_in[bc];
        scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
        shift = gb[gb_base + p.channels + c];
        ulong base = (ulong)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            ulong idx = base + (ulong)t * p.channels;
            float xhat = (x[idx] - mu) * rstd;
            float pre = fma(xhat, scale, shift);
            float g = dy[idx] * ((pre >= 0.0f) ? 1.0f : slope);
            dg = fma(g, xhat, dg);
            db += g;
        }
    }
    threadgroup float sh_g[8][33];
    threadgroup float sh_b[8][33];
    sh_g[ty][lane] = dg;
    sh_b[ty][lane] = db;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 4u) { sh_g[ty][lane] += sh_g[ty + 4u][lane]; sh_b[ty][lane] += sh_b[ty + 4u][lane]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty < 2u) { sh_g[ty][lane] += sh_g[ty + 2u][lane]; sh_b[ty][lane] += sh_b[ty + 2u][lane]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u) { sh_g[0][lane] += sh_g[1][lane]; sh_b[0][lane] += sh_b[1][lane]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) return;
    float sum_dg = sh_g[0][lane];
    float sum_db = sh_b[0][lane];
    if (ty == 0u) {
        dgb[gb_base + c] = sum_dg;
        dgb[gb_base + p.channels + c] = sum_db;
    }
    float inv_t = 1.0f / float(p.t_len);
    float coeff = rstd * scale;
    ulong base = (ulong)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        ulong idx = base + (ulong)t * p.channels;
        float xhat = (x[idx] - mu) * rstd;
        float pre = fma(xhat, scale, shift);
        float g = dy[idx] * ((pre >= 0.0f) ? 1.0f : slope);
        dx[idx] = coeff * (g - (sum_db + xhat * sum_dg) * inv_t);
    }
}

// ---------------------------------------------------------------------------
// Apple Silicon Metal 4.0 NAX Direct-Device FP32 Audio GEMMs (NT / NN / TN)
// Zero threadgroup memory, zero K-loop barriers, 2D L2 cache tile swizzle,
// BM=64, BN=64, dynamic-K, 4 simdgroups (128 threads).
// ---------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <bool TA, bool TB, bool WITH_BIAS>
static inline void audio_f32_gemm_nax_impl(
    device const float* a,
    device const float* b,
    device const float* bias,
    device float* c,
    constant AudioGemmParams& p,
    uint2 tgid
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint GROUP_M = 8u;

    uint num_m = (p.m + BM - 1u) / BM;
    uint num_n = (p.n + BN - 1u) / BN;
    uint tile_m = tgid.y;
    uint tile_n = tgid.x;
    if (num_m >= GROUP_M && num_n >= GROUP_M) {
        uint tile_id = tgid.y * num_n + tgid.x;
        uint tiles_in_group = GROUP_M * num_n;
        uint group_id = tile_id / tiles_in_group;
        uint first_m = group_id * GROUP_M;
        uint gm_size = min(GROUP_M, num_m - first_m);
        uint in_group = tile_id % tiles_in_group;
        tile_m = first_m + (in_group % gm_size);
        tile_n = in_group / gm_size;
    }

    uint row0 = tile_m * BM;
    uint col0 = tile_n * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(metal::dynamic_extent),
        TA, TB, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm;

    device float* a_base = const_cast<device float*>(a)
        + (TA ? size_t(row0) : size_t(row0) * size_t(p.k));
    device float* b_base = const_cast<device float*>(b)
        + (TB ? size_t(col0) * size_t(p.k) : size_t(col0));

    auto tA = TA
        ? DevF32Tensor(a_base, dextents<int, 2>(m_rem, int(p.k)), array<int, 2>{1, int(p.m)})
        : DevF32Tensor(a_base, dextents<int, 2>(int(p.k), m_rem), array<int, 2>{1, int(p.k)});
    auto tB = TB
        ? DevF32Tensor(b_base, dextents<int, 2>(int(p.k), n_rem), array<int, 2>{1, int(p.k)})
        : DevF32Tensor(b_base, dextents<int, 2>(n_rem, int(p.k)), array<int, 2>{1, int(p.n)});

    auto cT = mm.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
    mm.run(tA, tB, cT);

    bool fast_store = (p.alpha == 1.0f) && (p.beta == 0.0f) && (!WITH_BIAS || p.has_bias == 0u);
    if (fast_store && m_rem == int(BM) && n_rem == int(BN)) {
        using StaticCTensor = metal::tensor<device float, metal::extents<int, int(BN), int(BM)>, tensor_inline>;
        auto tC = StaticCTensor(
            c + size_t(row0) * size_t(p.n) + size_t(col0),
            metal::extents<int, int(BN), int(BM)>(),
            array<int, 2>{1, int(p.n)}
        );
        cT.store(tC);
        return;
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                float v = cT[i] * p.alpha;
                if constexpr (WITH_BIAS) {
                    if (p.has_bias != 0u) v += bias[gn];
                }
                ulong idx = (ulong)gm * p.n + gn;
                c[idx] = (p.beta != 0.0f) ? fma(p.beta, c[idx], v) : v;
            }
        }
    }
}

kernel void audio_f32_gemm_nt_nax(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant AudioGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { audio_f32_gemm_nax_impl<false, true, true>(a, b, bias, c, p, tgid); }

kernel void audio_f32_gemm_nn_nax(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant AudioGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { audio_f32_gemm_nax_impl<false, false, false>(a, b, a, c, p, tgid); }

kernel void audio_f32_gemm_tn_nax(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant AudioGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { audio_f32_gemm_nax_impl<true, false, false>(a, b, a, c, p, tgid); }
#endif
