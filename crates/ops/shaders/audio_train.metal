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
    float acc = (p.has_bias != 0) ? bias[c] : 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int ti = int(t) + int(k) - int(p.pad);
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
    float acc = 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int to = int(t) + int(p.pad) - int(k);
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
    float acc_w = 0.0f;
    float acc_b = 0.0f;
    for (uint bt = tid; bt < total; bt += 256) {
        uint b = bt / p.t_len;
        uint t = bt % p.t_len;
        ulong base = (ulong)b * p.t_len * p.channels;
        float g = dy[base + (ulong)t * p.channels + c];
        if (k == 0 && p.has_bias != 0) acc_b += g;
        int ti = int(t) + int(k) - int(p.pad);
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
    float lmel = 0.0f, lmel_c = 0.0f;
    for (uint i = tid; i < p.mel_len; i += 256) {
        float la = fabs(log(max(ml_p[i], 1e-5f)) - log(max(ml_g[i], 1e-5f)));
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
        float diff = log(mp) - log(max(mg, 1e-4f));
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
    float mp = ml_p[gid];
    if (mp >= 1e-5f) {
        float diff = log(mp) - log(max(ml_g[gid], 1e-5f));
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
    for (uint i = idx0; i < p.mel_len; i += stride) {
        lmel += fabs(log(max(ml_p[i], 1e-5f)) - log(max(ml_g[i], 1e-5f)));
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
            uint r = idx / BK;
            uint kk = idx % BK;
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
            uint gc = col0 + r;
            sB[r * PAD + kk] = (gc < p.c_out && gk < k_tot) ? w[(ulong)gc * k_tot + gk] : 0.0f;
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
        uint r = idx / BN;
        uint col = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < m_tot && gc < p.c_out) {
            uint b = gr / hw_out;
            uint rem = gr - b * hw_out;
            float val = sC[idx] + bias[gc];
            ulong dst = ((ulong)b * p.c_out + gc) * hw_out + rem;
            y_nchw[dst] = val;
            if (p.has_act != 0) {
                act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
            }
        }
    }
}

// Implicit-GEMM Conv2d Backward DW Split-K Pass 1:
// Reads d_y_nchw[B, C_out, H_out, W_out] and x_nchw[B, C_in, H_in, W_in] directly (zero im2col!).
// Output: partial[splits, C_out, fan_in]
// Grid: (ceil(fan_in/32), ceil(C_out/32), splits), TG: (128, 1, 1)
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
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint hw_out = p.h_out * p.w_out;
    uint k_tot = p.batch * hw_out;
    uint k_area = p.kh * p.kw;
    uint fan_in = p.c_in * k_area;

    uint row0 = tgid.y * BM; // C_out tile
    uint col0 = tgid.x * BN; // fan_in tile
    uint s = tgid.z;
    if (row0 >= p.c_out || col0 >= fan_in || s >= p.splits) return;

    uint k_per = (k_tot + p.splits - 1) / p.splits;
    uint k_start = s * k_per;
    uint k_end = min(k_tot, k_start + k_per);

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BK * PAD];
    threadgroup uint s_ci[BN], s_ky[BN], s_kx[BN];
    threadgroup uint s_b[BK], s_rem[BK], s_oh[BK], s_ow[BK];

    // Precompute (ci, ky, kx) once per fan_in column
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

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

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

        for (uint idx = tid; idx < BK * BM; idx += 128) {
            uint kk = idx / BM;
            uint r = idx % BM;
            uint gk = k0 + kk;
            float va = 0.0f;
            float vb = 0.0f;
            if (gk < k_end) {
                uint b = s_b[kk];
                uint gr = row0 + r;
                if (gr < p.c_out) {
                    va = dy_nchw[((ulong)b * p.c_out + gr) * hw_out + s_rem[kk]];
                }
                uint gc = col0 + r;
                if (gc < fan_in) {
                    int iy = int(s_oh[kk] * p.sh + s_ky[r]) - int(p.ph);
                    int ix = int(s_ow[kk] * p.sw + s_kx[r]) - int(p.pw);
                    if (iy >= 0 && iy < int(p.h_in) && ix >= 0 && ix < int(p.w_in)) {
                        vb = x_nchw[(((ulong)b * p.c_in + s_ci[r]) * p.h_in + uint(iy)) * p.w_in + uint(ix)];
                    }
                }
            }
            sA[r * PAD + kk] = va;
            sB[kk * PAD + r] = vb;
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
