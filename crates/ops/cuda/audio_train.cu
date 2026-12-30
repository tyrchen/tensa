// High-performance NVIDIA CUDA multimodal & audio training kernels for `tensa-ops`
// (`clade:RFC-146`, `clade:DES-481`).
//
// 1:1 ABI and mathematical parity with `crates/ops/shaders/audio_train.metal`.

#include "common.cuh"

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

__device__ __forceinline__ float audio_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint audio_bit_reverse(uint x, uint bits) {
    uint r = 0;
    for (uint i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

__device__ __forceinline__ int audio_reflect_index(int idx, int len) {
    if (len <= 1) return 0;
    while (idx < 0 || idx >= len) {
        if (idx < 0) idx = -idx;
        if (idx >= len) idx = 2 * len - 2 - idx;
    }
    return idx;
}

// Populates 16-entry shared-memory cos/sin LUT for 32-point warp-shuffle FFT stages 3..=5.
// Placing the LUT in SMEM avoids NVIDIA Constant Cache 16-way serialization when 32 lanes
// index `lane & 15` simultaneously: SMEM serves all 16 banks in 1 cycle with 0 bank conflicts!
__device__ __forceinline__ void audio_init_fft32_lut(
    float* s_cos32, float* s_sin32, uint tid
) {
    if (tid < 16u) {
        float si, co;
        __sincosf(0.1963495408493620774f * static_cast<float>(tid), &si, &co);
        s_cos32[tid] = co;
        s_sin32[tid] = si;
    }
}

__device__ __forceinline__ void audio_warp_fft_reg(
    float& xr, float& xi, uint lane, uint stages, float sign,
    const float* s_cos32, const float* s_sin32
) {
    // Stage 1: m = 2, half_m = 1, W_2^0 = 1 (0 multiplies, 0 SFU).
    {
        const bool is_hi = (lane & 1u) != 0u;
        const float or_ = __shfl_xor_sync(0xFFFFFFFFu, xr, 1);
        const float oi_ = __shfl_xor_sync(0xFFFFFFFFu, xi, 1);
        const float ur = is_hi ? or_ : xr;
        const float ui = is_hi ? oi_ : xi;
        const float vr = is_hi ? xr : or_;
        const float vi = is_hi ? xi : oi_;
        xr = is_hi ? (ur - vr) : (ur + vr);
        xi = is_hi ? (ui - vi) : (ui + vi);
    }
    if (stages < 2u) return;

    // Stage 2: m = 4, half_m = 2, W_4^0 = 1, W_4^1 = sign * i (0 SFU).
    {
        const bool is_hi = (lane & 2u) != 0u;
        const float or_ = __shfl_xor_sync(0xFFFFFFFFu, xr, 2);
        const float oi_ = __shfl_xor_sync(0xFFFFFFFFu, xi, 2);
        const float ur = is_hi ? or_ : xr;
        const float ui = is_hi ? oi_ : xi;
        float vr = is_hi ? xr : or_;
        float vi = is_hi ? xi : oi_;
        if ((lane & 1u) != 0u) {
            const float tr = -sign * vi;
            const float ti = sign * vr;
            vr = tr;
            vi = ti;
        }
        xr = is_hi ? (ur - vr) : (ur + vr);
        xi = is_hi ? (ui - vi) : (ui + vi);
    }
    if (stages < 3u) return;

    // Stage 3: m = 8, half_m = 4 (SMEM LUT, 0 SFU, 0 bank conflicts).
    {
        const uint idx = (lane & 3u) << 2;
        const bool is_hi = (lane & 4u) != 0u;
        const float or_ = __shfl_xor_sync(0xFFFFFFFFu, xr, 4);
        const float oi_ = __shfl_xor_sync(0xFFFFFFFFu, xi, 4);
        const float ur = is_hi ? or_ : xr;
        const float ui = is_hi ? oi_ : xi;
        const float r_v = is_hi ? xr : or_;
        const float i_v = is_hi ? xi : oi_;
        const float wr = s_cos32[idx];
        const float wi = sign * s_sin32[idx];
        const float vr = fmaf(r_v, wr, -i_v * wi);
        const float vi = fmaf(r_v, wi, i_v * wr);
        xr = is_hi ? (ur - vr) : (ur + vr);
        xi = is_hi ? (ui - vi) : (ui + vi);
    }
    if (stages < 4u) return;

    // Stage 4: m = 16, half_m = 8 (SMEM LUT, 0 SFU, 0 bank conflicts).
    {
        const uint idx = (lane & 7u) << 1;
        const bool is_hi = (lane & 8u) != 0u;
        const float or_ = __shfl_xor_sync(0xFFFFFFFFu, xr, 8);
        const float oi_ = __shfl_xor_sync(0xFFFFFFFFu, xi, 8);
        const float ur = is_hi ? or_ : xr;
        const float ui = is_hi ? oi_ : xi;
        const float r_v = is_hi ? xr : or_;
        const float i_v = is_hi ? xi : oi_;
        const float wr = s_cos32[idx];
        const float wi = sign * s_sin32[idx];
        const float vr = fmaf(r_v, wr, -i_v * wi);
        const float vi = fmaf(r_v, wi, i_v * wr);
        xr = is_hi ? (ur - vr) : (ur + vr);
        xi = is_hi ? (ui - vi) : (ui + vi);
    }
    if (stages < 5u) return;

    // Stage 5: m = 32, half_m = 16 (SMEM LUT, 0 SFU, 0 bank conflicts).
    {
        const uint idx = lane & 15u;
        const bool is_hi = (lane & 16u) != 0u;
        const float or_ = __shfl_xor_sync(0xFFFFFFFFu, xr, 16);
        const float oi_ = __shfl_xor_sync(0xFFFFFFFFu, xi, 16);
        const float ur = is_hi ? or_ : xr;
        const float ui = is_hi ? oi_ : xi;
        const float r_v = is_hi ? xr : or_;
        const float i_v = is_hi ? xi : oi_;
        const float wr = s_cos32[idx];
        const float wi = sign * s_sin32[idx];
        const float vr = fmaf(r_v, wr, -i_v * wi);
        const float vi = fmaf(r_v, wi, i_v * wr);
        xr = is_hi ? (ur - vr) : (ur + vr);
        xi = is_hi ? (ui - vi) : (ui + vi);
    }
}

// Four-Step 2D bank-conflict-free warp-shuffle FFT for M = 32 * R2 (M in {128, 256, 512, 1024}).
// Input z[n] must be stored at s[(n >> 5) * 33 + (n & 31)].
// Output Z[k] is left in-place at s[(k & (R2 - 1)) * 33 + (k >> log2(R2))] (2 barriers total,
// 0 SMEM bank conflicts, 0 bit-reversal swap pass, only 1 inter-stage `__sincosf` per element!).
__device__ __forceinline__ void audio_fourstep_fft_padded(
    float* s_re, float* s_im, const float* s_cos32, const float* s_sin32,
    uint m, uint log2_m, uint tid, uint tg_size, float sign
) {
    const uint r2 = m >> 5;            // 4, 8, 16, or 32
    const uint log2_r2 = log2_m - 5u;  // 2, 3, 4, or 5
    const uint r2_mask = r2 - 1u;
    const uint lane = tid & 31u;
    const uint warp_id = tid >> 5;
    const uint n_warps = tg_size >> 5;
    const uint pos = lane & r2_mask;
    const uint sub = lane >> log2_r2;
    const uint n2_src = __brev(pos) >> (32u - log2_r2);
    const float tw_step = sign * (6.2831853071795864769f / static_cast<float>(m));

    // Pass 1: 32 independent R2-point FFTs along n2; n1 = col_group + sub * R2 guarantees
    // (n2 * 33 + n1) % 32 is a bijection over 0..31 -> zero SMEM bank conflicts for all R2!
    for (uint col_group = warp_id; col_group < r2; col_group += n_warps) {
        const uint n1 = col_group + (sub << log2_r2);
        float xr = s_re[n2_src * 33u + n1];
        float xi = s_im[n2_src * 33u + n1];
        audio_warp_fft_reg(xr, xi, lane, log2_r2, sign, s_cos32, s_sin32);
        const uint prod = n1 * pos;
        if (prod != 0u) {
            float wi, wr;
            __sincosf(tw_step * static_cast<float>(prod), &wi, &wr);
            const float tr = fmaf(xr, wr, -xi * wi);
            const float ti = fmaf(xr, wi, xi * wr);
            xr = tr;
            xi = ti;
        }
        s_re[pos * 33u + n1] = xr;
        s_im[pos * 33u + n1] = xi;
    }
    __syncthreads();

    // Pass 2: R2 independent 32-point warp-shuffle FFTs along n1 (0 SFU ops, 0 bank conflicts).
    const uint n1_src = __brev(lane) >> 27u;
    for (uint k2 = warp_id; k2 < r2; k2 += n_warps) {
        float xr = s_re[k2 * 33u + n1_src];
        float xi = s_im[k2 * 33u + n1_src];
        audio_warp_fft_reg(xr, xi, lane, 5u, sign, s_cos32, s_sin32);
        s_re[k2 * 33u + lane] = xr;
        s_im[k2 * 33u + lane] = xi;
    }
    __syncthreads();
}

__device__ __forceinline__ void audio_tg_fft_inplace(
    float* re, float* im, uint n, uint log2_n, uint tid, uint tg_size, float sign
) {
    __shared__ float s_cos32[16], s_sin32[16];
    audio_init_fft32_lut(s_cos32, s_sin32, tid);

    // Hardware bit-reversal (`__brev`) replaces the scalar bit loop (`clade:DES-539` §5).
    const uint rshift = 32u - log2_n;
    for (uint i = tid; i < n; i += tg_size) {
        const uint j = __brev(i) >> rshift;
        if (i < j) {
            const float tr = re[i]; re[i] = re[j]; re[j] = tr;
            const float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    __syncthreads();

    // First 5 stages (`m = 2, 4, 8, 16, 32`) execute entirely in registers via zero-SFU warp shuffles.
    const uint lane = tid & 31u;
    const uint warp_id = tid >> 5;
    const uint n_warps = tg_size >> 5;
    if (n >= 32u) {
        const uint total_chunks = n >> 5;
        for (uint chunk = warp_id; chunk < total_chunks; chunk += n_warps) {
            const uint base = chunk << 5;
            float xr = re[base + lane];
            float xi = im[base + lane];
            audio_warp_fft_reg(xr, xi, lane, 5u, sign, s_cos32, s_sin32);
            re[base + lane] = xr;
            im[base + lane] = xi;
        }
        __syncthreads();
    }

    // Remaining stages (`s >= 6`): Radix-4 butterflies halve `__syncthreads()` count,
    // with a final Radix-2 pass when `(log2_n - 5)` is odd (`clade:DES-539` §5).
    uint s = (n >= 32u ? 6u : 1u);
    const uint qtr_n = n >> 2;
    while (s + 1u <= log2_n) {
        const uint shift = s - 1u;
        const uint quarter_m = 1u << shift;
        const uint mask = quarter_m - 1u;
        const float theta4 = sign * (6.2831853071795864769f / static_cast<float>(quarter_m << 2));
        for (uint k = tid; k < qtr_n; k += tg_size) {
            const uint blk = k >> shift;
            const uint j = k & mask;
            const uint i0 = (blk << (s + 1u)) + j;
            const uint i1 = i0 + quarter_m;
            const uint i2 = i1 + quarter_m;
            const uint i3 = i2 + quarter_m;
            const float a0r = re[i0], a0i = im[i0];
            const float a1r = re[i1], a1i = im[i1];
            const float a2r = re[i2], a2i = im[i2];
            const float a3r = re[i3], a3i = im[i3];
            float w1i, w1r;
            __sincosf(theta4 * static_cast<float>(j), &w1i, &w1r);
            const float w2r = fmaf(w1r, w1r, -w1i * w1i);
            const float w2i = 2.0f * w1r * w1i;
            // Stage `s` butterflies (twiddle w2 on odd lanes i1, i3):
            const float t1r = fmaf(a1r, w2r, -a1i * w2i);
            const float t1i = fmaf(a1r, w2i, a1i * w2r);
            const float t3r = fmaf(a3r, w2r, -a3i * w2i);
            const float t3i = fmaf(a3r, w2i, a3i * w2r);
            const float b0r = a0r + t1r, b0i = a0i + t1i;
            const float b1r = a0r - t1r, b1i = a0i - t1i;
            const float b2r = a2r + t3r, b2i = a2i + t3i;
            const float b3r = a2r - t3r, b3i = a2i - t3i;
            // Stage `s+1` butterflies: (b0, b2) with w1, (b1, b3) with w1 * (sign * i).
            const float u2r = fmaf(b2r, w1r, -b2i * w1i);
            const float u2i = fmaf(b2r, w1i, b2i * w1r);
            const float w1s_r = -sign * w1i;
            const float w1s_i = sign * w1r;
            const float u3r = fmaf(b3r, w1s_r, -b3i * w1s_i);
            const float u3i = fmaf(b3r, w1s_i, b3i * w1s_r);
            re[i0] = b0r + u2r; im[i0] = b0i + u2i;
            re[i2] = b0r - u2r; im[i2] = b0i - u2i;
            re[i1] = b1r + u3r; im[i1] = b1i + u3i;
            re[i3] = b1r - u3r; im[i3] = b1i - u3i;
        }
        __syncthreads();
        s += 2u;
    }
    const uint half_n = n >> 1;
    for (; s <= log2_n; ++s) {
        const uint shift = s - 1u;
        const uint half_m = 1u << shift;
        const uint mask = half_m - 1u;
        const float theta = sign * (6.2831853071795864769f / static_cast<float>(half_m << 1));
        for (uint k = tid; k < half_n; k += tg_size) {
            const uint blk = k >> shift;
            const uint j = k & mask;
            const uint u = (blk << s) + j;
            const uint v = u + half_m;
            float wi, wr;
            __sincosf(theta * static_cast<float>(j), &wi, &wr);
            const float r_v = re[v], i_v = im[v];
            const float vr = fmaf(r_v, wr, -i_v * wi);
            const float vi = fmaf(r_v, wi, i_v * wr);
            const float ur = re[u], ui = im[u];
            re[u] = ur + vr; im[u] = ui + vi;
            re[v] = ur - vr; im[v] = ui - vi;
        }
        __syncthreads();
    }
}

// 1. Tiled FP32 GEMM (32x32x32 shared memory, 128 threads -> 2x4 per thread)
extern "C" __global__ void audio_f32_gemm_nt(
    TENSA_GRID_PARAM,
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ bias,
    float* __restrict__ c, AudioGemmParams p
) {
    constexpr uint BM = 32, BN = 32, BK = 32, PAD = 33;
    uint row0 = blockIdx.y * BM;
    uint col0 = blockIdx.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;
    uint tid = threadIdx.x;
    uint tr = tid / 8;  // 0..15 (2 rows per thread)
    uint tc = tid % 8;  // 0..7  (4 cols per thread)
    __shared__ float sA[BM * PAD];
    __shared__ float sB[BN * PAD];
    float acc[2][4] = {{0}};
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK, kk = idx % BK;
            uint gr = row0 + r, gk = k0 + kk;
            sA[r * PAD + kk] = (gr < p.m && gk < p.k) ? a[(unsigned long long)gr * p.k + gk] : 0.0f;
            uint gc = col0 + r;
            sB[r * PAD + kk] = (gc < p.n && gk < p.k) ? b[(unsigned long long)gc * p.k + gk] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < BK; ++kk) {
            float av0 = sA[(tr * 2 + 0) * PAD + kk];
            float av1 = sA[(tr * 2 + 1) * PAD + kk];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                float bv = sB[(tc * 4 + j) * PAD + kk];
                acc[0][j] = fmaf(av0, bv, acc[0][j]);
                acc[1][j] = fmaf(av1, bv, acc[1][j]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 2; ++i) {
        uint gr = row0 + tr * 2 + i;
        if (gr >= p.m) continue;
        for (uint j = 0; j < 4; ++j) {
            uint gc = col0 + tc * 4 + j;
            if (gc >= p.n) continue;
            float val = p.alpha * acc[i][j] + ((p.has_bias != 0) ? bias[gc] : 0.0f);
            unsigned long long dst = (unsigned long long)gr * p.n + gc;
            c[dst] = (p.beta != 0.0f) ? fmaf(p.beta, c[dst], val) : val;
        }
    }
}

extern "C" __global__ void audio_f32_gemm_nn(
    TENSA_GRID_PARAM,
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, AudioGemmParams p
) {
    constexpr uint BM = 32, BN = 32, BK = 32, PAD = 33;
    uint row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;
    uint tid = threadIdx.x, tr = tid / 8, tc = tid % 8;
    __shared__ float sA[BM * PAD];
    __shared__ float sB[BK * PAD];
    float acc[2][4] = {{0}};
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK, kk = idx % BK;
            uint gr = row0 + r, gk = k0 + kk;
            sA[r * PAD + kk] = (gr < p.m && gk < p.k) ? a[(unsigned long long)gr * p.k + gk] : 0.0f;
            uint gk2 = k0 + r, gc2 = col0 + kk;
            sB[r * PAD + kk] = (gk2 < p.k && gc2 < p.n) ? b[(unsigned long long)gk2 * p.n + gc2] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < BK; ++kk) {
            float av0 = sA[(tr * 2 + 0) * PAD + kk];
            float av1 = sA[(tr * 2 + 1) * PAD + kk];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                float bv = sB[kk * PAD + (tc * 4 + j)];
                acc[0][j] = fmaf(av0, bv, acc[0][j]);
                acc[1][j] = fmaf(av1, bv, acc[1][j]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 2; ++i) {
        uint gr = row0 + tr * 2 + i;
        if (gr >= p.m) continue;
        for (uint j = 0; j < 4; ++j) {
            uint gc = col0 + tc * 4 + j;
            if (gc >= p.n) continue;
            float val = p.alpha * acc[i][j];
            unsigned long long dst = (unsigned long long)gr * p.n + gc;
            c[dst] = (p.beta != 0.0f) ? fmaf(p.beta, c[dst], val) : val;
        }
    }
}

extern "C" __global__ void audio_f32_gemm_tn(
    TENSA_GRID_PARAM,
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, AudioGemmParams p
) {
    constexpr uint BM = 32, BN = 32, BK = 32, PAD = 33;
    uint row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;
    uint tid = threadIdx.x, tr = tid / 8, tc = tid % 8;
    __shared__ float sA[BM * PAD];
    __shared__ float sB[BK * PAD];
    float acc[2][4] = {{0}};
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BK * BM; idx += 128) {
            uint kk = idx / BM, r = idx % BM;
            uint gk = k0 + kk, gr = row0 + r, gc = col0 + r;
            sA[r * PAD + kk] = (gk < p.k && gr < p.m) ? a[(unsigned long long)gk * p.m + gr] : 0.0f;
            sB[kk * PAD + r] = (gk < p.k && gc < p.n) ? b[(unsigned long long)gk * p.n + gc] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < BK; ++kk) {
            float av0 = sA[(tr * 2 + 0) * PAD + kk];
            float av1 = sA[(tr * 2 + 1) * PAD + kk];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                float bv = sB[kk * PAD + (tc * 4 + j)];
                acc[0][j] = fmaf(av0, bv, acc[0][j]);
                acc[1][j] = fmaf(av1, bv, acc[1][j]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 2; ++i) {
        uint gr = row0 + tr * 2 + i;
        if (gr >= p.m) continue;
        for (uint j = 0; j < 4; ++j) {
            uint gc = col0 + tc * 4 + j;
            if (gc >= p.n) continue;
            float val = p.alpha * acc[i][j];
            unsigned long long dst = (unsigned long long)gr * p.n + gc;
            c[dst] = (p.beta != 0.0f) ? fmaf(p.beta, c[dst], val) : val;
        }
    }
}

extern "C" __global__ void audio_bias_bwd_f32(TENSA_GRID_PARAM, const float* dy, float* db, NormParams p) {
    uint col = blockIdx.x;
    if (col >= p.cols) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sum = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) sum += dy[(unsigned long long)r * p.cols + col];
    sum = audio_warp_sum(sum);
    __shared__ float s[8];
    if (lane == 0) s[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += s[i];
        db[col] = (p.beta != 0.0f) ? fmaf(p.beta, db[col], tot) : tot;
    }
}

// 2. Depthwise Conv1d
extern "C" __global__ void audio_conv1d_dw_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* bias, float* y, Conv1dDwParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    uint t = blockIdx.y * blockDim.y + threadIdx.y;
    uint b = blockIdx.z;
    if (c >= p.channels || t >= p.t_len || b >= p.batch) return;
    unsigned long long base = (unsigned long long)b * p.t_len * p.channels;
    const float* wc = w + (unsigned long long)c * p.kernel_size;
    uint dil = (p._pad0 > 0u) ? p._pad0 : 1u;
    float acc = (p.has_bias != 0) ? bias[c] : 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int ti = (int)t + (int)(k * dil) - (int)p.pad;
        if (ti >= 0 && ti < (int)p.t_len) acc = fmaf(x[base + (unsigned long long)ti * p.channels + c], wc[k], acc);
    }
    y[base + (unsigned long long)t * p.channels + c] = acc;
}

extern "C" __global__ void audio_conv1d_dw_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* dy, const float* w, float* dx, Conv1dDwParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    uint t = blockIdx.y * blockDim.y + threadIdx.y;
    uint b = blockIdx.z;
    if (c >= p.channels || t >= p.t_len || b >= p.batch) return;
    unsigned long long base = (unsigned long long)b * p.t_len * p.channels;
    const float* wc = w + (unsigned long long)c * p.kernel_size;
    uint dil = (p._pad0 > 0u) ? p._pad0 : 1u;
    float acc = 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int to = (int)t + (int)p.pad - (int)(k * dil);
        if (to >= 0 && to < (int)p.t_len) acc = fmaf(dy[base + (unsigned long long)to * p.channels + c], wc[k], acc);
    }
    unsigned long long dst = base + (unsigned long long)t * p.channels + c;
    dx[dst] = (p.beta != 0.0f) ? fmaf(p.beta, dx[dst], acc) : acc;
}

extern "C" __global__ void audio_conv1d_dw_bwd_dw_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* dy, float* dw, float* db, Conv1dDwParams p
) {
    uint c = blockIdx.x, k = blockIdx.y;
    if (c >= p.channels || k >= p.kernel_size) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    uint total = p.batch * p.t_len;
    uint dil = (p._pad0 > 0u) ? p._pad0 : 1u;
    float acc_w = 0.0f, acc_b = 0.0f;
    for (uint bt = tid; bt < total; bt += 256) {
        uint b = bt / p.t_len, t = bt % p.t_len;
        unsigned long long base = (unsigned long long)b * p.t_len * p.channels;
        float g = dy[base + (unsigned long long)t * p.channels + c];
        if (k == 0 && p.has_bias != 0) acc_b += g;
        int ti = (int)t + (int)(k * dil) - (int)p.pad;
        if (ti >= 0 && ti < (int)p.t_len) acc_w = fmaf(x[base + (unsigned long long)ti * p.channels + c], g, acc_w);
    }
    acc_w = audio_warp_sum(acc_w); acc_b = audio_warp_sum(acc_b);
    __shared__ float sw[8], sb[8];
    if (lane == 0) { sw[warp] = acc_w; sb[warp] = acc_b; }
    __syncthreads();
    if (tid == 0) {
        float tw = 0.0f, tb = 0.0f;
        for (uint i = 0; i < 8; ++i) { tw += sw[i]; tb += sb[i]; }
        unsigned long long wi = (unsigned long long)c * p.kernel_size + k;
        dw[wi] = (p.beta != 0.0f) ? fmaf(p.beta, dw[wi], tw) : tw;
        if (k == 0 && p.has_bias != 0) db[c] = (p.beta != 0.0f) ? fmaf(p.beta, db[c], tb) : tb;
    }
}

// 3. im2col / col2im + WeightNorm
extern "C" __global__ void audio_im2col_1d_f32(TENSA_GRID_PARAM, const float* x, float* col, Im2Col1dParams p) {
    uint ck = blockIdx.x * blockDim.x + threadIdx.x;
    uint bt = blockIdx.y * blockDim.y + threadIdx.y;
    uint cols = p.c_in * p.kernel_size, rows = p.batch * p.t_out;
    if (ck >= cols || bt >= rows) return;
    uint c = ck / p.kernel_size, k = ck % p.kernel_size;
    uint b = bt / p.t_out, to = bt % p.t_out;
    int ti = (int)(to * p.stride + k * p.dilation) - (int)p.pad;
    col[(unsigned long long)bt * cols + ck] = (ti >= 0 && ti < (int)p.t_in)
        ? x[((unsigned long long)b * p.t_in + (unsigned long long)ti) * p.c_in + c] : 0.0f;
}

extern "C" __global__ void audio_col2im_1d_f32(TENSA_GRID_PARAM, const float* col, float* dx, Im2Col1dParams p) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    uint ti = blockIdx.y * blockDim.y + threadIdx.y;
    uint b = blockIdx.z;
    if (c >= p.c_in || ti >= p.t_in || b >= p.batch) return;
    uint cols = p.c_in * p.kernel_size;
    float acc = 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        int num = (int)ti + (int)p.pad - (int)(k * p.dilation);
        if (num >= 0 && (num % (int)p.stride) == 0) {
            uint to = (uint)(num / (int)p.stride);
            if (to < p.t_out) acc += col[((unsigned long long)b * p.t_out + to) * cols + c * p.kernel_size + k];
        }
    }
    dx[((unsigned long long)b * p.t_in + ti) * p.c_in + c] = acc;
}

extern "C" __global__ void audio_im2col_2d_f32(TENSA_GRID_PARAM, const float* x, float* col, Im2Col2dParams p) {
    uint ckk = blockIdx.x * blockDim.x + threadIdx.x;
    uint row = blockIdx.y * blockDim.y + threadIdx.y;
    uint kk = p.kh * p.kw, cols = p.c_in * kk, hw_out = p.h_out * p.w_out, rows = p.batch * hw_out;
    if (ckk >= cols || row >= rows) return;
    uint c = ckk / kk, rem = ckk % kk, ky = rem / p.kw, kx = rem % p.kw;
    uint b = row / hw_out, hw = row % hw_out, hy = hw / p.w_out, hx = hw % p.w_out;
    int iy = (int)(hy * p.sh + ky) - (int)p.ph;
    int ix = (int)(hx * p.sw + kx) - (int)p.pw;
    float val = (iy >= 0 && iy < (int)p.h_in && ix >= 0 && ix < (int)p.w_in)
        ? x[(((unsigned long long)b * p.c_in + c) * p.h_in + (unsigned long long)iy) * p.w_in + (unsigned long long)ix] : 0.0f;
    col[(unsigned long long)row * cols + ckk] = val;
}

extern "C" __global__ void audio_col2im_2d_f32(TENSA_GRID_PARAM, const float* col, float* dx, Im2Col2dParams p) {
    uint ix = blockIdx.x * blockDim.x + threadIdx.x;
    uint iy = blockIdx.y * blockDim.y + threadIdx.y;
    uint bc = blockIdx.z;
    if (ix >= p.w_in || iy >= p.h_in || bc >= p.batch * p.c_in) return;
    uint b = bc / p.c_in, c = bc % p.c_in, kk = p.kh * p.kw, cols = p.c_in * kk, hw_out = p.h_out * p.w_out;
    float acc = 0.0f;
    for (uint ky = 0; ky < p.kh; ++ky) {
        int ny = (int)iy + (int)p.ph - (int)ky;
        if (ny < 0 || (ny % (int)p.sh) != 0) continue;
        uint hy = (uint)(ny / (int)p.sh);
        if (hy >= p.h_out) continue;
        for (uint kx = 0; kx < p.kw; ++kx) {
            int nx = (int)ix + (int)p.pw - (int)kx;
            if (nx < 0 || (nx % (int)p.sw) != 0) continue;
            uint hx = (uint)(nx / (int)p.sw);
            if (hx >= p.w_out) continue;
            unsigned long long row = (unsigned long long)b * hw_out + (unsigned long long)hy * p.w_out + hx;
            acc += col[row * cols + c * kk + ky * p.kw + kx];
        }
    }
    dx[(((unsigned long long)b * p.c_in + c) * p.h_in + iy) * p.w_in + ix] = acc;
}

extern "C" __global__ void audio_weight_norm_fwd_f32(TENSA_GRID_PARAM, const float* v, const float* g, float* w, WeightNormParams p) {
    uint o = blockIdx.x;
    if (o >= p.out_c) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long base = (unsigned long long)o * p.fan_in;
    float sq = 0.0f;
    for (uint i = tid; i < p.fan_in; i += 256) sq = fmaf(v[base + i], v[base + i], sq);
    sq = audio_warp_sum(sq);
    __shared__ float s[8];
    if (lane == 0) s[warp] = sq;
    __syncthreads();
    if (tid == 0) { float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += s[i]; s[0] = rsqrtf(tot + p.eps); }
    __syncthreads();
    float sc = g[o] * s[0];
    for (uint i = tid; i < p.fan_in; i += 256) w[base + i] = v[base + i] * sc;
}

extern "C" __global__ void audio_weight_norm_bwd_f32(
    TENSA_GRID_PARAM,
    const float* v, const float* g, const float* dw, float* dv, float* dg, WeightNormParams p
) {
    uint o = blockIdx.x;
    if (o >= p.out_c) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long base = (unsigned long long)o * p.fan_in;
    float sq = 0.0f, dot_v = 0.0f;
    for (uint i = tid; i < p.fan_in; i += 256) {
        float vi = v[base + i]; sq = fmaf(vi, vi, sq); dot_v = fmaf(vi, dw[base + i], dot_v);
    }
    sq = audio_warp_sum(sq); dot_v = audio_warp_sum(dot_v);
    __shared__ float s0[8], s1[8];
    if (lane == 0) { s0[warp] = sq; s1[warp] = dot_v; }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f; for (uint i = 0; i < 8; ++i) { t0 += s0[i]; t1 += s1[i]; }
        float inv_n = rsqrtf(t0 + p.eps); s0[0] = inv_n; s1[0] = t1; dg[o] = t1 * inv_n;
    }
    __syncthreads();
    float inv_n = s0[0], proj = s1[0] * inv_n * inv_n, sc = g[o] * inv_n;
    for (uint i = tid; i < p.fan_in; i += 256) dv[base + i] = sc * (dw[base + i] - v[base + i] * proj);
}

// 4. LayerNorm / RMSNorm / Activations / ResidualScaleAdd
extern "C" __global__ void audio_layernorm_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* b, float* y, float* mean_out, float* rstd_out, NormParams p
) {
    uint r = blockIdx.x; if (r >= p.rows) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long base = (unsigned long long)r * p.cols;
    float s = 0.0f; for (uint c = tid; c < p.cols; c += 256) s += x[base + c];
    s = audio_warp_sum(s);
    __shared__ float sh1[8], sh2[8];
    if (lane == 0) sh1[warp] = s;
    __syncthreads();
    if (tid == 0) { float t = 0.0f; for (uint i = 0; i < 8; ++i) t += sh1[i]; sh1[0] = t / (float)p.cols; }
    __syncthreads();
    float mu = sh1[0], vs = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) { float d = x[base + c] - mu; vs = fmaf(d, d, vs); }
    vs = audio_warp_sum(vs);
    if (lane == 0) sh2[warp] = vs;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (uint i = 0; i < 8; ++i) t += sh2[i];
        float rs = rsqrtf(t / (float)p.cols + p.eps);
        sh2[0] = rs; mean_out[r] = mu; rstd_out[r] = rs;
    }
    __syncthreads();
    float rs = sh2[0];
    for (uint c = tid; c < p.cols; c += 256) y[base + c] = fmaf((x[base + c] - mu) * rs, w[c], b[c]);
}

extern "C" __global__ void audio_layernorm_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* mean_in, const float* rstd_in, const float* dy, float* dx, NormParams p
) {
    uint r = blockIdx.x; if (r >= p.rows) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long base = (unsigned long long)r * p.cols;
    float mu = mean_in[r], rs = rstd_in[r], c1 = 0.0f, c2 = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) {
        float xn = (x[base + c] - mu) * rs, g = dy[base + c] * w[c];
        c1 += g; c2 = fmaf(g, xn, c2);
    }
    c1 = audio_warp_sum(c1); c2 = audio_warp_sum(c2);
    __shared__ float s1[8], s2[8];
    if (lane == 0) { s1[warp] = c1; s2[warp] = c2; }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < 8; ++i) { t1 += s1[i]; t2 += s2[i]; }
        s1[0] = t1 / (float)p.cols; s2[0] = t2 / (float)p.cols;
    }
    __syncthreads();
    float m1 = s1[0], m2 = s2[0];
    for (uint c = tid; c < p.cols; c += 256) {
        float xn = (x[base + c] - mu) * rs, g = dy[base + c] * w[c];
        float val = rs * (g - m1 - xn * m2);
        unsigned long long dst = base + c;
        dx[dst] = (p.beta != 0.0f) ? fmaf(p.beta, dx[dst], val) : val;
    }
}

extern "C" __global__ void audio_layernorm_bwd_dw_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* mean_in, const float* rstd_in, const float* dy, float* dw, float* db, NormParams p
) {
    uint c = blockIdx.x; if (c >= p.cols) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sw = 0.0f, sb = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) {
        unsigned long long idx = (unsigned long long)r * p.cols + c;
        float g = dy[idx];
        sw = fmaf(g, (x[idx] - mean_in[r]) * rstd_in[r], sw); sb += g;
    }
    sw = audio_warp_sum(sw); sb = audio_warp_sum(sb);
    __shared__ float tw[8], tb[8];
    if (lane == 0) { tw[warp] = sw; tb[warp] = sb; }
    __syncthreads();
    if (tid == 0) {
        float aw = 0.0f, ab = 0.0f; for (uint i = 0; i < 8; ++i) { aw += tw[i]; ab += tb[i]; }
        dw[c] = (p.beta != 0.0f) ? fmaf(p.beta, dw[c], aw) : aw;
        db[c] = (p.beta != 0.0f) ? fmaf(p.beta, db[c], ab) : ab;
    }
}

extern "C" __global__ void audio_rmsnorm_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* w, float* y, float* rstd_out, NormParams p
) {
    uint r = blockIdx.x; if (r >= p.rows) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long base = (unsigned long long)r * p.cols;
    float sq = 0.0f; for (uint c = tid; c < p.cols; c += 256) sq = fmaf(x[base + c], x[base + c], sq);
    sq = audio_warp_sum(sq);
    __shared__ float sh[8];
    if (lane == 0) sh[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (uint i = 0; i < 8; ++i) t += sh[i];
        float rs = rsqrtf(t / (float)p.cols + p.eps); sh[0] = rs; rstd_out[r] = rs;
    }
    __syncthreads();
    float rs = sh[0];
    for (uint c = tid; c < p.cols; c += 256) y[base + c] = x[base + c] * rs * w[c];
}

extern "C" __global__ void audio_rmsnorm_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* rstd_in, const float* dy, float* dx, NormParams p
) {
    uint r = blockIdx.x; if (r >= p.rows) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long base = (unsigned long long)r * p.cols;
    float rs = rstd_in[r], dv = 0.0f;
    for (uint c = tid; c < p.cols; c += 256) dv = fmaf(dy[base + c] * w[c], x[base + c] * rs, dv);
    dv = audio_warp_sum(dv);
    __shared__ float sh[8];
    if (lane == 0) sh[warp] = dv;
    __syncthreads();
    if (tid == 0) { float t = 0.0f; for (uint i = 0; i < 8; ++i) t += sh[i]; sh[0] = t / (float)p.cols; }
    __syncthreads();
    float m = sh[0];
    for (uint c = tid; c < p.cols; c += 256) {
        float val = rs * (dy[base + c] * w[c] - x[base + c] * rs * m);
        unsigned long long dst = base + c;
        dx[dst] = (p.beta != 0.0f) ? fmaf(p.beta, dx[dst], val) : val;
    }
}

extern "C" __global__ void audio_rmsnorm_bwd_dw_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* rstd_in, const float* dy, float* dw, NormParams p
) {
    uint c = blockIdx.x; if (c >= p.cols) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sw = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) {
        unsigned long long idx = (unsigned long long)r * p.cols + c;
        sw = fmaf(dy[idx], x[idx] * rstd_in[r], sw);
    }
    sw = audio_warp_sum(sw);
    __shared__ float sh[8];
    if (lane == 0) sh[warp] = sw;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (uint i = 0; i < 8; ++i) t += sh[i];
        dw[c] = (p.beta != 0.0f) ? fmaf(p.beta, dw[c], t) : t;
    }
}

extern "C" __global__ void audio_gelu_fwd_f32(TENSA_GRID_PARAM, const float* x, float* y, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float v = x[i]; y[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}
extern "C" __global__ void audio_gelu_bwd_f32(TENSA_GRID_PARAM, const float* x, const float* dy, float* dx, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float v = x[i];
    float cdf = 0.5f * (1.0f + erff(v * 0.7071067811865475f));
    float pdf = 0.3989422804014327f * expf(-0.5f * v * v);
    dx[i] = dy[i] * (cdf + v * pdf);
}
extern "C" __global__ void audio_silu_fwd_f32(TENSA_GRID_PARAM, const float* x, float* y, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float v = x[i]; y[i] = v / (1.0f + expf(-v));
}
extern "C" __global__ void audio_silu_bwd_f32(TENSA_GRID_PARAM, const float* x, const float* dy, float* dx, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float v = x[i], s = 1.0f / (1.0f + expf(-v));
    dx[i] = dy[i] * s * (1.0f + v * (1.0f - s));
}
extern "C" __global__ void audio_swiglu_fwd_f32(TENSA_GRID_PARAM, const float* gate, const float* up, float* y, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float g = gate[i]; y[i] = (g / (1.0f + expf(-g))) * up[i];
}
extern "C" __global__ void audio_swiglu_bwd_f32(
    TENSA_GRID_PARAM,
    const float* gate, const float* up, const float* dy, float* dgate, float* dup, ElemParams p
) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float g = gate[i], u = up[i], d = dy[i], sig = 1.0f / (1.0f + expf(-g));
    dup[i] = d * g * sig; dgate[i] = d * u * sig * (1.0f + g * (1.0f - sig));
}
extern "C" __global__ void audio_leaky_relu_fwd_f32(TENSA_GRID_PARAM, const float* x, float* y, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float v = x[i]; y[i] = (v >= 0.0f) ? v : (v * p.param);
}
extern "C" __global__ void audio_leaky_relu_bwd_f32(TENSA_GRID_PARAM, const float* x, const float* dy, float* dx, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    dx[i] = dy[i] * ((x[i] >= 0.0f) ? 1.0f : p.param);
}
extern "C" __global__ void audio_res_scale_add_fwd_f32(
    TENSA_GRID_PARAM,
    const float* res, const float* y, const float* gamma, float* out, ResScaleParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.cols || r >= p.rows) return;
    unsigned long long idx = (unsigned long long)r * p.cols + c;
    out[idx] = fmaf(y[idx], gamma[c], res[idx]);
}
extern "C" __global__ void audio_res_scale_add_bwd_dy_f32(
    TENSA_GRID_PARAM,
    const float* dout, const float* gamma, float* dy, ResScaleParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.cols || r >= p.rows) return;
    unsigned long long idx = (unsigned long long)r * p.cols + c;
    dy[idx] = dout[idx] * gamma[c];
}
extern "C" __global__ void audio_res_scale_add_bwd_dg_f32(
    TENSA_GRID_PARAM,
    const float* dout, const float* y, float* dgamma, NormParams p
) {
    uint c = blockIdx.x; if (c >= p.cols) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sum = 0.0f;
    for (uint r = tid; r < p.rows; r += 256) {
        unsigned long long idx = (unsigned long long)r * p.cols + c;
        sum = fmaf(dout[idx], y[idx], sum);
    }
    sum = audio_warp_sum(sum);
    __shared__ float sh[8];
    if (lane == 0) sh[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (uint i = 0; i < 8; ++i) t += sh[i];
        dgamma[c] = (p.beta != 0.0f) ? fmaf(p.beta, dgamma[c], t) : t;
    }
}

// 5. RoPE & FullBidir SDPA
extern "C" __global__ void audio_rope_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* cos_tbl, const float* sin_tbl, float* out, AudioRopeParams p
) {
    uint half_d = p.head_dim / 2;
    uint d = blockIdx.x * blockDim.x + threadIdx.x;
    uint h = blockIdx.y * blockDim.y + threadIdx.y;
    uint bt = blockIdx.z;
    if (d >= half_d || h >= p.heads || bt >= p.batch * p.t_len) return;
    uint t = bt % p.t_len;
    float cs = cos_tbl[t * half_d + d], sn = sin_tbl[t * half_d + d];
    unsigned long long base = ((unsigned long long)bt * p.heads + h) * p.head_dim;
    float x1 = x[base + d], x2 = x[base + half_d + d];
    out[base + d] = x1 * cs - x2 * sn;
    out[base + half_d + d] = x1 * sn + x2 * cs;
}
extern "C" __global__ void audio_rope_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy, const float* cos_tbl, const float* sin_tbl, float* dx, AudioRopeParams p
) {
    uint half_d = p.head_dim / 2;
    uint d = blockIdx.x * blockDim.x + threadIdx.x;
    uint h = blockIdx.y * blockDim.y + threadIdx.y;
    uint bt = blockIdx.z;
    if (d >= half_d || h >= p.heads || bt >= p.batch * p.t_len) return;
    uint t = bt % p.t_len;
    float cs = cos_tbl[t * half_d + d], sn = sin_tbl[t * half_d + d];
    unsigned long long base = ((unsigned long long)bt * p.heads + h) * p.head_dim;
    float y1 = dy[base + d], y2 = dy[base + half_d + d];
    dx[base + d] = y1 * cs + y2 * sn;
    dx[base + half_d + d] = -y1 * sn + y2 * cs;
}

extern "C" __global__ void audio_sdpa_fwd_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* mask, float* out, float* lse, AudioSdpaParams p
) {
    uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint qi = blockIdx.x * 4 + warp, h = blockIdx.y, b = blockIdx.z;
    if (qi >= p.t_len || h >= p.heads || b >= p.batch) return;
    uint d0 = lane, d1 = lane + 32; bool v0 = d0 < p.head_dim, v1 = d1 < p.head_dim;
    unsigned long long q_base = (((unsigned long long)b * p.t_len + qi) * p.heads + h) * p.head_dim;
    float q0 = v0 ? q[q_base + d0] : 0.0f, q1 = v1 ? q[q_base + d1] : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, m_max = -1e30f, l_sum = 0.0f;
    const float* mask_b = mask + (unsigned long long)b * p.t_len;
    unsigned long long kv_stride = (unsigned long long)p.heads * p.head_dim;
    unsigned long long kv_base = (((unsigned long long)b * p.t_len) * p.heads + h) * p.head_dim;
    for (uint ki = 0; ki < p.t_len; ++ki) {
        if (mask_b[ki] <= 0.5f) continue;
        unsigned long long kb = kv_base + (unsigned long long)ki * kv_stride;
        float k0 = v0 ? k[kb + d0] : 0.0f, k1 = v1 ? k[kb + d1] : 0.0f;
        float dot_qk = audio_warp_sum(fmaf(q0, k0, q1 * k1)) * p.scale;
        float new_max = fmaxf(m_max, dot_qk);
        float eo = expf(m_max - new_max), ec = expf(dot_qk - new_max);
        l_sum = fmaf(l_sum, eo, ec);
        if (v0) o0 = fmaf(o0, eo, ec * v[kb + d0]);
        if (v1) o1 = fmaf(o1, eo, ec * v[kb + d1]);
        m_max = new_max;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (v0) out[q_base + d0] = o0 * inv_l;
    if (v1) out[q_base + d1] = o1 * inv_l;
    if (lane == 0) lse[((unsigned long long)b * p.heads + h) * p.t_len + qi] = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : 0.0f;
}

extern "C" __global__ void audio_sdpa_bwd_dq_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* mask, const float* out,
    const float* dout, const float* lse, float* dq, float* d_buf, AudioSdpaParams p
) {
    uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint qi = blockIdx.x * 4 + warp, h = blockIdx.y, b = blockIdx.z;
    if (qi >= p.t_len || h >= p.heads || b >= p.batch) return;
    uint d0 = lane, d1 = lane + 32; bool v0 = d0 < p.head_dim, v1 = d1 < p.head_dim;
    unsigned long long q_base = (((unsigned long long)b * p.t_len + qi) * p.heads + h) * p.head_dim;
    float q0 = v0 ? q[q_base + d0] : 0.0f, q1 = v1 ? q[q_base + d1] : 0.0f;
    float do0 = v0 ? dout[q_base + d0] : 0.0f, do1 = v1 ? dout[q_base + d1] : 0.0f;
    float out0 = v0 ? out[q_base + d0] : 0.0f, out1 = v1 ? out[q_base + d1] : 0.0f;
    float d_i = audio_warp_sum(fmaf(do0, out0, do1 * out1));
    if (lane == 0) d_buf[((unsigned long long)b * p.heads + h) * p.t_len + qi] = d_i;
    float lse_i = lse[((unsigned long long)b * p.heads + h) * p.t_len + qi];
    float dq0 = 0.0f, dq1 = 0.0f;
    const float* mask_b = mask + (unsigned long long)b * p.t_len;
    unsigned long long kv_stride = (unsigned long long)p.heads * p.head_dim;
    unsigned long long kv_base = (((unsigned long long)b * p.t_len) * p.heads + h) * p.head_dim;
    for (uint ki = 0; ki < p.t_len; ++ki) {
        if (mask_b[ki] <= 0.5f) continue;
        unsigned long long kb = kv_base + (unsigned long long)ki * kv_stride;
        float k0 = v0 ? k[kb + d0] : 0.0f, k1 = v1 ? k[kb + d1] : 0.0f;
        float vv0 = v0 ? v[kb + d0] : 0.0f, vv1 = v1 ? v[kb + d1] : 0.0f;
        float sc = audio_warp_sum(fmaf(q0, k0, q1 * k1)) * p.scale;
        float dp = audio_warp_sum(fmaf(do0, vv0, do1 * vv1));
        float ds = expf(sc - lse_i) * (dp - d_i) * p.scale;
        dq0 = fmaf(ds, k0, dq0); dq1 = fmaf(ds, k1, dq1);
    }
    if (v0) dq[q_base + d0] = dq0;
    if (v1) dq[q_base + d1] = dq1;
}

extern "C" __global__ void audio_sdpa_bwd_dkv_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* mask, const float* dout,
    const float* lse, const float* d_buf, float* dk, float* dv, AudioSdpaParams p
) {
    uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint ki = blockIdx.x * 4 + warp, h = blockIdx.y, b = blockIdx.z;
    if (ki >= p.t_len || h >= p.heads || b >= p.batch) return;
    uint d0 = lane, d1 = lane + 32; bool v0 = d0 < p.head_dim, v1 = d1 < p.head_dim;
    unsigned long long k_base = (((unsigned long long)b * p.t_len + ki) * p.heads + h) * p.head_dim;
    if (mask[(unsigned long long)b * p.t_len + ki] <= 0.5f) {
        if (v0) { dk[k_base + d0] = 0.0f; dv[k_base + d0] = 0.0f; }
        if (v1) { dk[k_base + d1] = 0.0f; dv[k_base + d1] = 0.0f; }
        return;
    }
    float k0 = v0 ? k[k_base + d0] : 0.0f, k1 = v1 ? k[k_base + d1] : 0.0f;
    float vv0 = v0 ? v[k_base + d0] : 0.0f, vv1 = v1 ? v[k_base + d1] : 0.0f;
    float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
    unsigned long long q_stride = (unsigned long long)p.heads * p.head_dim;
    unsigned long long q_base0 = (((unsigned long long)b * p.t_len) * p.heads + h) * p.head_dim;
    unsigned long long lse_base = ((unsigned long long)b * p.heads + h) * p.t_len;
    for (uint qi = 0; qi < p.t_len; ++qi) {
        unsigned long long qb = q_base0 + (unsigned long long)qi * q_stride;
        float q0 = v0 ? q[qb + d0] : 0.0f, q1 = v1 ? q[qb + d1] : 0.0f;
        float do0 = v0 ? dout[qb + d0] : 0.0f, do1 = v1 ? dout[qb + d1] : 0.0f;
        float sc = audio_warp_sum(fmaf(q0, k0, q1 * k1)) * p.scale;
        float dp = audio_warp_sum(fmaf(do0, vv0, do1 * vv1));
        float prob = expf(sc - lse[lse_base + qi]);
        float ds = prob * (dp - d_buf[lse_base + qi]) * p.scale;
        dv0 = fmaf(prob, do0, dv0); dv1 = fmaf(prob, do1, dv1);
        dk0 = fmaf(ds, q0, dk0); dk1 = fmaf(ds, q1, dk1);
    }
    if (v0) { dk[k_base + d0] = dk0; dv[k_base + d0] = dv0; }
    if (v1) { dk[k_base + d1] = dk1; dv[k_base + d1] = dv1; }
}

// 6. Shared-Memory Batched R2C / C2R Four-Step 2D Warp-Shuffle STFT / iSTFT.
// Uses N/2-point complex FFT via 2D 32xR2 bank-conflict-free zero-SFU warp shuffles (`half_n >= 128`).
extern "C" __global__ void audio_stft_fwd_f32(TENSA_GRID_PARAM, const float* wav, const float* win, float* spec, StftParams p) {
    uint f = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (f >= p.n_frames || b >= p.batch) return;
    __shared__ float re[1056], im[1056], s_cos32[16], s_sin32[16];
    audio_init_fft32_lut(s_cos32, s_sin32, tid);
    const uint tg_size = blockDim.x;
    const uint half_n = p.n_fft >> 1;
    const bool use_fourstep = (half_n >= 128u);
    const int start = (int)(f * p.hop) - (p.center != 0 ? (int)half_n : 0);
    const bool interior = (start >= 0 && start + (int)p.n_fft <= (int)p.wav_len);
    const unsigned long long w_base = (unsigned long long)b * p.wav_len;
    const float2* win2 = reinterpret_cast<const float2*>(win);
    for (uint j = tid; j < half_n; j += tg_size) {
        const uint i0 = j << 1;
        const float2 wv = __ldg(win2 + j);
        float s0, s1;
        if (interior) {
            const unsigned long long off = w_base + (uint)(start + (int)i0);
            s0 = __ldg(wav + off);
            s1 = __ldg(wav + off + 1u);
        } else {
            const int p0 = start + (int)i0;
            const int p1 = p0 + 1;
            s0 = (p.center != 0) ? __ldg(wav + w_base + (uint)audio_reflect_index(p0, (int)p.wav_len))
                : ((p0 >= 0 && p0 < (int)p.wav_len) ? __ldg(wav + w_base + (uint)p0) : 0.0f);
            s1 = (p.center != 0) ? __ldg(wav + w_base + (uint)audio_reflect_index(p1, (int)p.wav_len))
                : ((p1 >= 0 && p1 < (int)p.wav_len) ? __ldg(wav + w_base + (uint)p1) : 0.0f);
        }
        const uint dst = use_fourstep ? ((j >> 5) * 33u + (j & 31u)) : j;
        re[dst] = s0 * wv.x;
        im[dst] = s1 * wv.y;
    }
    __syncthreads();
    if (use_fourstep) {
        audio_fourstep_fft_padded(re, im, s_cos32, s_sin32, half_n, p.log2_n - 1u, tid, tg_size, -1.0f);
    } else {
        audio_tg_fft_inplace(re, im, half_n, p.log2_n - 1u, tid, tg_size, -1.0f);
    }
    const unsigned long long s_base = ((unsigned long long)b * p.n_frames + f) * p.n_freq;
    float2* spec2 = reinterpret_cast<float2*>(spec) + s_base;
    if (tid == 0u) {
        const float r0 = re[0], i0 = im[0];
        spec2[0] = make_float2(r0 + i0, 0.0f);
        spec2[half_n] = make_float2(r0 - i0, 0.0f);
    }
    const uint qtr_n = half_n >> 1;
    const uint r2_mask = use_fourstep ? ((half_n >> 5) - 1u) : 0u;
    const uint log2_r2 = use_fourstep ? (p.log2_n - 6u) : 0u;
    const float ang_step = -6.2831853071795864769f / (float)p.n_fft;
    for (uint k = tid + 1u; k <= qtr_n; k += tg_size) {
        const uint j = half_n - k;
        const uint pk = use_fourstep ? ((k & r2_mask) * 33u + (k >> log2_r2)) : k;
        const uint pj = use_fourstep ? ((j & r2_mask) * 33u + (j >> log2_r2)) : j;
        const float zk_r = re[pk], zk_i = im[pk];
        const float zj_r = re[pj], zj_i = im[pj];
        const float er = 0.5f * (zk_r + zj_r);
        const float ei = 0.5f * (zk_i - zj_i);
        const float or_ = 0.5f * (zk_i + zj_i);
        const float oi = -0.5f * (zk_r - zj_r);
        float wi, wr;
        __sincosf(ang_step * (float)k, &wi, &wr);
        const float wo_r = fmaf(or_, wr, -oi * wi);
        const float wo_i = fmaf(or_, wi, oi * wr);
        spec2[k] = make_float2(er + wo_r, ei + wo_i);
        if (j != k) {
            spec2[j] = make_float2(er - wo_r, wo_i - ei);
        }
    }
}

extern "C" __global__ void audio_stft_bwd_frames_f32(TENSA_GRID_PARAM, const float* d_spec, const float* win, float* frames, StftParams p) {
    uint f = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (f >= p.n_frames || b >= p.batch) return;
    __shared__ float re[1056], im[1056], s_cos32[16], s_sin32[16];
    audio_init_fft32_lut(s_cos32, s_sin32, tid);
    const uint tg_size = blockDim.x;
    const unsigned long long s_base = ((unsigned long long)b * p.n_frames + f) * p.n_freq;
    const float2* d_spec2 = reinterpret_cast<const float2*>(d_spec) + s_base;
    const uint half_n = p.n_fft >> 1;
    const uint qtr_n = half_n >> 1;
    const bool use_fourstep = (half_n >= 128u);
    const float ang_step = 6.2831853071795864769f / (float)p.n_fft;
    if (tid == 0u) {
        const float d0 = __ldg(d_spec + s_base * 2u);
        const float dm = __ldg(d_spec + (s_base + half_n) * 2u);
        re[0] = d0 + dm;
        im[0] = d0 - dm;
    }
    // Exploit conjugate symmetry between k and j = half_n - k: 2x fewer global loads & `__sincosf`!
    for (uint k = tid + 1u; k <= qtr_n; k += tg_size) {
        const uint j = half_n - k;
        const float2 vk = __ldg(d_spec2 + k);
        const float2 vj = __ldg(d_spec2 + j);
        const float xk_r = 0.5f * vk.x, xk_i = 0.5f * vk.y;
        const float xj_r = 0.5f * vj.x, xj_i = 0.5f * vj.y;
        const float ar = xk_r + xj_r;
        const float ai = xk_i - xj_i;
        const float dr = xk_r - xj_r;
        const float di = xk_i + xj_i;
        float wi, wr;
        __sincosf(ang_step * (float)k, &wi, &wr);
        const float br = fmaf(dr, wr, -di * wi);
        const float bi = fmaf(dr, wi, di * wr);
        const uint pk = use_fourstep ? ((k >> 5) * 33u + (k & 31u)) : k;
        re[pk] = ar - bi;
        im[pk] = ai + br;
        if (j != k) {
            const uint pj = use_fourstep ? ((j >> 5) * 33u + (j & 31u)) : j;
            re[pj] = ar + bi;
            im[pj] = br - ai;
        }
    }
    __syncthreads();
    if (use_fourstep) {
        audio_fourstep_fft_padded(re, im, s_cos32, s_sin32, half_n, p.log2_n - 1u, tid, tg_size, 1.0f);
    } else {
        audio_tg_fft_inplace(re, im, half_n, p.log2_n - 1u, tid, tg_size, 1.0f);
    }
    const uint r2_mask = use_fourstep ? ((half_n >> 5) - 1u) : 0u;
    const uint log2_r2 = use_fourstep ? (p.log2_n - 6u) : 0u;
    const unsigned long long f_base = ((unsigned long long)b * p.n_frames + f) * half_n;
    float2* frames2 = reinterpret_cast<float2*>(frames) + f_base;
    const float2* win2 = reinterpret_cast<const float2*>(win);
    for (uint j = tid; j < half_n; j += tg_size) {
        const uint pj = use_fourstep ? ((j & r2_mask) * 33u + (j >> log2_r2)) : j;
        const float2 wv = __ldg(win2 + j);
        frames2[j] = make_float2(re[pj] * wv.x, im[pj] * wv.y);
    }
}

extern "C" __global__ void audio_ola_reflect_gather_f32(TENSA_GRID_PARAM, const float* frames, float* d_wav, StftParams p) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (n >= p.wav_len || b >= p.batch) return;
    int pad = (p.center != 0) ? (int)(p.n_fft / 2) : 0, L = (int)p.wav_len;
    int cands[3]; int nc = 1; cands[0] = (int)n;
    if (p.center != 0 && (int)n > 0 && (int)n <= pad) cands[nc++] = -(int)n;
    if (p.center != 0 && (int)n < L - 1 && (L - 1 - (int)n) <= pad) cands[nc++] = 2 * L - 2 - (int)n;
    float acc = 0.0f;
    unsigned long long b_base = (unsigned long long)b * p.n_frames * p.n_fft;
    for (int ci = 0; ci < nc; ++ci) {
        int p_sh = cands[ci] + pad;
        int f_lo = (p_sh >= (int)p.n_fft) ? ((p_sh - (int)p.n_fft) / (int)p.hop + 1) : 0;
        int f_hi = min((int)p.n_frames - 1, p_sh / (int)p.hop);
        for (int f = f_lo; f <= f_hi; ++f) {
            int off = p_sh - f * (int)p.hop;
            if (off >= 0 && off < (int)p.n_fft) acc += frames[b_base + (unsigned long long)f * p.n_fft + (uint)off];
        }
    }
    d_wav[(unsigned long long)b * p.wav_len + n] = acc;
}

extern "C" __global__ void audio_istft_fwd_frames_f32(TENSA_GRID_PARAM, const float* spec, const float* win, float* frames, StftParams p) {
    uint f = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (f >= p.n_frames || b >= p.batch) return;
    __shared__ float re[1056], im[1056], s_cos32[16], s_sin32[16];
    audio_init_fft32_lut(s_cos32, s_sin32, tid);
    const uint tg_size = blockDim.x;
    const unsigned long long s_base = ((unsigned long long)b * p.n_frames + f) * p.n_freq;
    const float2* spec2 = reinterpret_cast<const float2*>(spec) + s_base;
    const uint half_n = p.n_fft >> 1;
    const uint qtr_n = half_n >> 1;
    const bool use_fourstep = (half_n >= 128u);
    const float ang_step = 6.2831853071795864769f / (float)p.n_fft;
    if (tid == 0u) {
        const float s0 = __ldg(spec + s_base * 2u);
        const float sm = __ldg(spec + (s_base + half_n) * 2u);
        re[0] = s0 + sm;
        im[0] = s0 - sm;
    }
    for (uint k = tid + 1u; k <= qtr_n; k += tg_size) {
        const uint j = half_n - k;
        const float2 vk = __ldg(spec2 + k);
        const float2 vj = __ldg(spec2 + j);
        const float ar = vk.x + vj.x;
        const float ai = vk.y - vj.y;
        const float dr = vk.x - vj.x;
        const float di = vk.y + vj.y;
        float wi, wr;
        __sincosf(ang_step * (float)k, &wi, &wr);
        const float br = fmaf(dr, wr, -di * wi);
        const float bi = fmaf(dr, wi, di * wr);
        const uint pk = use_fourstep ? ((k >> 5) * 33u + (k & 31u)) : k;
        re[pk] = ar - bi;
        im[pk] = ai + br;
        if (j != k) {
            const uint pj = use_fourstep ? ((j >> 5) * 33u + (j & 31u)) : j;
            re[pj] = ar + bi;
            im[pj] = br - ai;
        }
    }
    __syncthreads();
    if (use_fourstep) {
        audio_fourstep_fft_padded(re, im, s_cos32, s_sin32, half_n, p.log2_n - 1u, tid, tg_size, 1.0f);
    } else {
        audio_tg_fft_inplace(re, im, half_n, p.log2_n - 1u, tid, tg_size, 1.0f);
    }
    const uint r2_mask = use_fourstep ? ((half_n >> 5) - 1u) : 0u;
    const uint log2_r2 = use_fourstep ? (p.log2_n - 6u) : 0u;
    const float inv_n = 1.0f / (float)p.n_fft;
    const unsigned long long f_base = ((unsigned long long)b * p.n_frames + f) * half_n;
    float2* frames2 = reinterpret_cast<float2*>(frames) + f_base;
    const float2* win2 = reinterpret_cast<const float2*>(win);
    for (uint j = tid; j < half_n; j += tg_size) {
        const uint pj = use_fourstep ? ((j & r2_mask) * 33u + (j >> log2_r2)) : j;
        const float2 wv = __ldg(win2 + j);
        frames2[j] = make_float2(re[pj] * inv_n * wv.x, im[pj] * inv_n * wv.y);
    }
}

extern "C" __global__ void audio_istft_ola_f32(TENSA_GRID_PARAM, const float* frames, const float* win, float* wav, StftParams p) {
    uint n = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (n >= p.wav_len || b >= p.batch) return;
    int pad = (p.center != 0) ? (int)(p.n_fft / 2) : 0, p_sh = (int)n + pad;
    int f_lo = (p_sh >= (int)p.n_fft) ? ((p_sh - (int)p.n_fft) / (int)p.hop + 1) : 0;
    int f_hi = min((int)p.n_frames - 1, p_sh / (int)p.hop);
    unsigned long long b_base = (unsigned long long)b * p.n_frames * p.n_fft;
    float num = 0.0f, den = 0.0f;
    for (int f = f_lo; f <= f_hi; ++f) {
        int off = p_sh - f * (int)p.hop;
        if (off >= 0 && off < (int)p.n_fft) {
            num += frames[b_base + (unsigned long long)f * p.n_fft + (uint)off];
            float w = win[(uint)off]; den = fmaf(w, w, den);
        }
    }
    wav[(unsigned long long)b * p.wav_len + n] = (den > 1e-11f) ? (num / den) : 0.0f;
}

extern "C" __global__ void audio_istft_bwd_f32(TENSA_GRID_PARAM, const float* d_wav, const float* win, float* d_spec, StftParams p) {
    uint f = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (f >= p.n_frames || b >= p.batch) return;
    __shared__ float re[2048], im[2048];
    int pad = (p.center != 0) ? (int)(p.n_fft / 2) : 0, start = (int)(f * p.hop) - pad;
    unsigned long long w_base = (unsigned long long)b * p.wav_len;
    for (uint i = tid; i < p.n_fft; i += 256) {
        int pos = start + (int)i;
        float sample = 0.0f;
        if (pos >= 0 && pos < (int)p.wav_len) {
            int p_sh = pos + pad;
            int f_lo = (p_sh >= (int)p.n_fft) ? ((p_sh - (int)p.n_fft) / (int)p.hop + 1) : 0;
            int f_hi = min((int)p.n_frames - 1, p_sh / (int)p.hop);
            float den = 0.0f;
            for (int fk = f_lo; fk <= f_hi; ++fk) {
                int off = p_sh - fk * (int)p.hop;
                if (off >= 0 && off < (int)p.n_fft) { float w = win[(uint)off]; den = fmaf(w, w, den); }
            }
            sample = (den > 1e-11f) ? (d_wav[w_base + (uint)pos] / den) : 0.0f;
        }
        re[i] = sample * win[i]; im[i] = 0.0f;
    }
    __syncthreads();
    audio_tg_fft_inplace(re, im, p.n_fft, p.log2_n, tid, 256, -1.0f);
    float inv_n = 1.0f / (float)p.n_fft; uint half_n = p.n_fft / 2;
    unsigned long long s_base = ((unsigned long long)b * p.n_frames + f) * p.n_freq * 2;
    for (uint k = tid; k < p.n_freq; k += 256) {
        float mult = (k == 0 || k == half_n) ? inv_n : (2.0f * inv_n);
        d_spec[s_base + k * 2 + 0] = re[k] * mult;
        d_spec[s_base + k * 2 + 1] = im[k] * mult;
    }
}

extern "C" __global__ void audio_vocos_head_fwd_f32(TENSA_GRID_PARAM, const float* raw, float* spec, VocosHeadParams p) {
    uint k = blockIdx.x * blockDim.x + threadIdx.x, bt = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= p.n_freq || bt >= p.batch * p.t_len) return;
    unsigned long long rb = (unsigned long long)bt * (p.n_freq * 2);
    float lm = fminf(fmaxf(raw[rb + k], p.min_log), p.max_log), ph = raw[rb + p.n_freq + k], mag = expf(lm);
    unsigned long long sb = ((unsigned long long)bt * p.n_freq + k) * 2;
    spec[sb] = mag * cosf(ph); spec[sb + 1] = mag * sinf(ph);
}

extern "C" __global__ void audio_vocos_head_bwd_f32(
    TENSA_GRID_PARAM,
    const float* raw, const float* d_spec, float* d_raw, VocosHeadParams p
) {
    uint k = blockIdx.x * blockDim.x + threadIdx.x, bt = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= p.n_freq || bt >= p.batch * p.t_len) return;
    unsigned long long rb = (unsigned long long)bt * (p.n_freq * 2);
    float raw_m = raw[rb + k], lm = fminf(fmaxf(raw_m, p.min_log), p.max_log), ph = raw[rb + p.n_freq + k];
    float mag = expf(lm), cs = cosf(ph), sn = sinf(ph);
    unsigned long long sb = ((unsigned long long)bt * p.n_freq + k) * 2;
    float dr = d_spec[sb], di = d_spec[sb + 1];
    float in_r = (raw_m >= p.min_log && raw_m <= p.max_log) ? 1.0f : 0.0f;
    d_raw[rb + k] = in_r * mag * (dr * cs + di * sn);
    d_raw[rb + p.n_freq + k] = mag * (-dr * sn + di * cs);
}

// 7. LengthRegulator & Losses
extern "C" __global__ void audio_len_reg_fwd_f32(TENSA_GRID_PARAM, const float* h, const uint* idx, float* h_exp, LengthRegParams p) {
    uint d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (d >= p.dim || t >= p.t_len || b >= p.batch) return;
    uint tok = idx[(unsigned long long)b * p.t_len + t];
    h_exp[((unsigned long long)b * p.t_len + t) * p.dim + d] = h[((unsigned long long)b * p.p_len + tok) * p.dim + d];
}

extern "C" __global__ void audio_len_reg_bwd_f32(
    TENSA_GRID_PARAM,
    const float* d_h_exp, const uint* tok_start, const uint* tok_dur, float* d_h, LengthRegParams p
) {
    uint d = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (d >= p.dim || tok >= p.p_len || b >= p.batch) return;
    uint st = tok_start[(unsigned long long)b * p.p_len + tok];
    uint du = tok_dur[(unsigned long long)b * p.p_len + tok];
    float acc = 0.0f; unsigned long long base = (unsigned long long)b * p.t_len;
    for (uint t = st; t < st + du && t < p.t_len; ++t) acc += d_h_exp[(base + t) * p.dim + d];
    d_h[((unsigned long long)b * p.p_len + tok) * p.dim + d] = acc;
}

extern "C" __global__ void audio_l1_loss_f32(TENSA_GRID_PARAM, const float* x, const float* y, float* dx, float* elem_loss, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float d = x[i] - y[i]; elem_loss[i] = fabsf(d); dx[i] = (d > 0.0f) ? p.param : ((d < 0.0f) ? -p.param : 0.0f);
}

extern "C" __global__ void audio_smooth_l1_loss_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* y, float* dx, float* elem_loss, ElemParams p
) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float d = x[i] - y[i], ad = fabsf(d);
    if (ad < p.beta) { elem_loss[i] = 0.5f * d * d / p.beta; dx[i] = p.param * (d / p.beta); }
    else { elem_loss[i] = ad - 0.5f * p.beta; dx[i] = p.param * ((d > 0.0f) ? 1.0f : -1.0f); }
}

extern "C" __global__ void audio_hinge_disc_f32(TENSA_GRID_PARAM, const float* logits, float* dlogits, float* elem_loss, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float margin = 1.0f - p.beta * logits[i];
    if (margin > 0.0f) { elem_loss[i] = margin; dlogits[i] = -p.beta * p.param; }
    else { elem_loss[i] = 0.0f; dlogits[i] = 0.0f; }
}

extern "C" __global__ void audio_spec_mag_fwd_f32(TENSA_GRID_PARAM, const float* spec, float* mag, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float r = spec[i * 2], im = spec[i * 2 + 1];
    mag[i] = sqrtf(fmaf(r, r, im * im) + p.param);
}

extern "C" __global__ void audio_spec_mag_bwd_f32(
    TENSA_GRID_PARAM,
    const float* spec, const float* mag, const float* d_mag, float* d_spec, ElemParams p
) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float dm = d_mag[i] / fmaxf(mag[i], 1e-7f), r = spec[i * 2], im = spec[i * 2 + 1];
    if (p.beta != 0.0f) {
        d_spec[i * 2] = fmaf(p.beta, d_spec[i * 2], dm * r);
        d_spec[i * 2 + 1] = fmaf(p.beta, d_spec[i * 2 + 1], dm * im);
    } else {
        d_spec[i * 2] = dm * r; d_spec[i * 2 + 1] = dm * im;
    }
}

// 8. Zero-Sync Fused Training, Layout & Discriminator Kernels
struct MelCropParams { uint batch, n_frames, t_out, n_mel; float min_val; uint _p0, _p1, _p2; };
struct SpecLossParams { uint mag_len, mel_len; float loss_weight, n_res, mel_min; uint _pad0, _pad1, _pad2; };
struct Layout4dParams { uint batch, c, h, w; };
struct PowerSpecParams { uint batch, n_frames, n_freq; float eps, scale; uint _p0, _p1, _p2; };
struct Pad1dParams { uint batch, wav_len, out_len, _p0; };

extern "C" __global__ void audio_axpby_f32(TENSA_GRID_PARAM, const float* a, const float* b, float* out, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float va = (p.param != 0.0f) ? (p.param * a[i]) : 0.0f;
    float vb = (p.beta != 0.0f) ? (p.beta * b[i]) : 0.0f;
    out[i] = va + vb;
}

extern "C" __global__ void audio_qkv_split_f32(
    TENSA_GRID_PARAM,
    const float* qkv, float* q, float* k, float* v, NormParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.cols || r >= p.rows) return;
    unsigned long long dst = (unsigned long long)r * p.cols + c;
    unsigned long long src = (unsigned long long)r * (p.cols * 3) + c;
    q[dst] = qkv[src]; k[dst] = qkv[src + p.cols]; v[dst] = qkv[src + p.cols * 2];
}

extern "C" __global__ void audio_qkv_merge_f32(
    TENSA_GRID_PARAM,
    const float* dq, const float* dk, const float* dv, float* dqkv, NormParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.cols || r >= p.rows) return;
    unsigned long long src = (unsigned long long)r * p.cols + c;
    unsigned long long dst = (unsigned long long)r * (p.cols * 3) + c;
    dqkv[dst] = dq[src]; dqkv[dst + p.cols] = dk[src]; dqkv[dst + p.cols * 2] = dv[src];
}

extern "C" __global__ void audio_log_mel_crop_f32(TENSA_GRID_PARAM, const float* raw_mel, float* out_mel, MelCropParams p) {
    uint m = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (m >= p.n_mel || t >= p.t_out || b >= p.batch) return;
    unsigned long long src = ((unsigned long long)b * p.n_frames + t) * p.n_mel + m;
    unsigned long long dst = ((unsigned long long)b * p.t_out + t) * p.n_mel + m;
    out_mel[dst] = logf(fmaxf(raw_mel[src], p.min_val));
}

extern "C" __global__ void audio_spec_stats_f32(
    TENSA_GRID_PARAM,
    const float* mg_p, const float* mg_g, const float* ml_p, const float* ml_g,
    float* stats_out, SpecLossParams p
) {
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float lmag = 0.0f, lmag_c = 0.0f, dsq = 0.0f, dsq_c = 0.0f, gsq = 0.0f, gsq_c = 0.0f;
    for (uint i = tid; i < p.mag_len; i += 256) {
        float mp = mg_p[i], mg = mg_g[i], d = mp - mg;
        float y1 = d * d - dsq_c; float t1 = dsq + y1; dsq_c = (t1 - dsq) - y1; dsq = t1;
        float y2 = mg * mg - gsq_c; float t2 = gsq + y2; gsq_c = (t2 - gsq) - y2; gsq = t2;
        float la = fabsf(logf(fmaxf(mp, 1e-4f)) - logf(fmaxf(mg, 1e-4f)));
        float y3 = la - lmag_c; float t3 = lmag + y3; lmag_c = (t3 - lmag) - y3; lmag = t3;
    }
    float mel_min = (p.mel_min > 0.0f) ? p.mel_min : 1e-5f;
    float lmel = 0.0f, lmel_c = 0.0f;
    for (uint i = tid; i < p.mel_len; i += 256) {
        float la = fabsf(logf(fmaxf(ml_p[i], mel_min)) - logf(fmaxf(ml_g[i], mel_min)));
        float y4 = la - lmel_c; float t4 = lmel + y4; lmel_c = (t4 - lmel) - y4; lmel = t4;
    }
    lmag = audio_warp_sum(lmag); dsq = audio_warp_sum(dsq); gsq = audio_warp_sum(gsq); lmel = audio_warp_sum(lmel);
    __shared__ float s_lmag[8], s_dsq[8], s_gsq[8], s_lmel[8];
    if (lane == 0) { s_lmag[warp] = lmag; s_dsq[warp] = dsq; s_gsq[warp] = gsq; s_lmel[warp] = lmel; }
    __syncthreads();
    if (tid == 0) {
        float t_lmag = 0.0f, t_dsq = 0.0f, t_gsq = 0.0f, t_lmel = 0.0f;
        for (uint i = 0; i < 8; ++i) { t_lmag += s_lmag[i]; t_dsq += s_dsq[i]; t_gsq += s_gsq[i]; t_lmel += s_lmel[i]; }
        float log_mag_l1 = t_lmag / (float)p.mag_len;
        float diff_norm = sqrtf(t_dsq + 1e-12f);
        float gt_norm = fmaxf(sqrtf(t_gsq), 1.0f);
        float sc = diff_norm / gt_norm;
        float log_mel_l1 = t_lmel / (float)p.mel_len;
        stats_out[0] = (0.5f * log_mag_l1 + log_mel_l1 + 0.5f * sc) / p.n_res;
        stats_out[1] = diff_norm;
        stats_out[2] = gt_norm;
        stats_out[3] = log_mel_l1;
    }
}

extern "C" __global__ void audio_spec_grad_mag_f32(
    TENSA_GRID_PARAM,
    const float* mg_p, const float* mg_g, const float* stats_in, float* d_mag, SpecLossParams p
) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.mag_len) return;
    float mp = mg_p[i], mg = mg_g[i];
    float sc_scale = (0.5f * p.loss_weight) / (p.n_res * stats_in[1] * stats_in[2]);
    float lmag_scale = (0.5f * p.loss_weight) / (p.n_res * (float)p.mag_len);
    float g = sc_scale * (mp - mg);
    if (mp >= 1e-4f) {
        float diff = mp - fmaxf(mg, 1e-4f);
        float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
        g += lmag_scale * sgn / mp;
    }
    d_mag[i] = g;
}

extern "C" __global__ void audio_spec_grad_mel_f32(
    TENSA_GRID_PARAM,
    const float* ml_p, const float* ml_g, float* d_ml, SpecLossParams p
) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.mel_len) return;
    float mel_min = (p.mel_min > 0.0f) ? p.mel_min : 1e-5f;
    float mp = ml_p[i];
    if (mp >= mel_min) {
        float diff = mp - fmaxf(ml_g[i], mel_min);
        float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
        d_ml[i] = (p.loss_weight / (p.n_res * (float)p.mel_len)) * sgn / mp;
    } else {
        d_ml[i] = 0.0f;
    }
}

extern "C" __global__ void audio_nhwc_to_nchw_f32(TENSA_GRID_PARAM, const float* src, float* dst, Layout4dParams p) {
    uint w = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y * blockDim.y + threadIdx.y, bc = blockIdx.z;
    if (w >= p.w || h >= p.h || bc >= p.batch * p.c) return;
    uint b = bc / p.c, c = bc % p.c;
    dst[(((unsigned long long)b * p.c + c) * p.h + h) * p.w + w] = src[(((unsigned long long)b * p.h + h) * p.w + w) * p.c + c];
}

extern "C" __global__ void audio_nchw_to_nhwc_f32(TENSA_GRID_PARAM, const float* src, float* dst, Layout4dParams p) {
    uint w = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y * blockDim.y + threadIdx.y, bc = blockIdx.z;
    if (w >= p.w || h >= p.h || bc >= p.batch * p.c) return;
    uint b = bc / p.c, c = bc % p.c;
    dst[(((unsigned long long)b * p.h + h) * p.w + w) * p.c + c] = src[(((unsigned long long)b * p.c + c) * p.h + h) * p.w + w];
}

extern "C" __global__ void audio_power_log_spec_fwd_f32(TENSA_GRID_PARAM, const float* spec, float* out_nchw, PowerSpecParams p) {
    uint t = blockIdx.x * blockDim.x + threadIdx.x, f = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (t >= p.n_frames || f >= p.n_freq || b >= p.batch) return;
    unsigned long long sb = (((unsigned long long)b * p.n_frames + t) * p.n_freq + f) * 2;
    float r = spec[sb], im = spec[sb + 1];
    out_nchw[((unsigned long long)b * p.n_freq + f) * p.n_frames + t] = logf(fmaf(r, r, im * im) + p.eps) * p.scale;
}

extern "C" __global__ void audio_power_log_spec_bwd_f32(
    TENSA_GRID_PARAM,
    const float* spec, const float* d_out_nchw, float* d_spec, PowerSpecParams p
) {
    uint t = blockIdx.x * blockDim.x + threadIdx.x, f = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (t >= p.n_frames || f >= p.n_freq || b >= p.batch) return;
    unsigned long long sb = (((unsigned long long)b * p.n_frames + t) * p.n_freq + f) * 2;
    float r = spec[sb], im = spec[sb + 1], pw = fmaf(r, r, im * im) + p.eps;
    float g = d_out_nchw[((unsigned long long)b * p.n_freq + f) * p.n_frames + t] * (2.0f * p.scale / pw);
    d_spec[sb] = g * r; d_spec[sb + 1] = g * im;
}

extern "C" __global__ void audio_reflect_pad_1d_fwd_f32(TENSA_GRID_PARAM, const float* wav, float* out, Pad1dParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= p.out_len || b >= p.batch) return;
    uint src_i = (i < p.wav_len) ? i : (2 * p.wav_len - 2 - i);
    out[(unsigned long long)b * p.out_len + i] = wav[(unsigned long long)b * p.wav_len + src_i];
}

extern "C" __global__ void audio_reflect_pad_1d_bwd_f32(TENSA_GRID_PARAM, const float* d_out, float* d_wav, Pad1dParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= p.wav_len || b >= p.batch) return;
    unsigned long long ob = (unsigned long long)b * p.out_len;
    float acc = d_out[ob + i];
    uint pad = p.out_len - p.wav_len;
    if (pad > 0 && i < p.wav_len - 1 && (p.wav_len - 1 - i) <= pad) {
        uint mir = 2 * p.wav_len - 2 - i;
        if (mir < p.out_len) acc += d_out[ob + mir];
    }
    d_wav[(unsigned long long)b * p.wav_len + i] = acc;
}

extern "C" __global__ void audio_l1_grad_acc_f32(TENSA_GRID_PARAM, const float* a, const float* b, float* d_a, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float d = a[i] - b[i];
    float g = (d > 0.0f) ? p.param : ((d < 0.0f) ? -p.param : 0.0f);
    d_a[i] = (p.beta != 0.0f) ? fmaf(p.beta, d_a[i], g) : g;
}

extern "C" __global__ void audio_mean_reduce_f32(TENSA_GRID_PARAM, const float* x, float* out, ElemParams p) {
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float s = 0.0f; for (uint i = tid; i < p.n; i += 256) s += x[i];
    s = audio_warp_sum(s); __shared__ float sh[8];
    if (lane == 0) sh[warp] = s; __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += sh[i];
        float val = p.param * (tot / (float)(p.n > 0 ? p.n : 1u));
        out[0] = (p.beta != 0.0f) ? fmaf(p.beta, out[0], val) : val;
    }
}

extern "C" __global__ void audio_l1_mean_reduce_f32(TENSA_GRID_PARAM, const float* a, const float* b, float* out, ElemParams p) {
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float s = 0.0f; for (uint i = tid; i < p.n; i += 256) s += fabsf(a[i] - b[i]);
    s = audio_warp_sum(s); __shared__ float sh[8];
    if (lane == 0) sh[warp] = s; __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += sh[i];
        float val = p.param * (tot / (float)(p.n > 0 ? p.n : 1u));
        out[0] = (p.beta != 0.0f) ? fmaf(p.beta, out[0], val) : val;
    }
}

extern "C" __global__ void audio_fill_f32(TENSA_GRID_PARAM, float* out, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    out[i] = p.param;
}

// 9. Split-K High-Occupancy GEMM TN, Bias Bwd & Parallel Spec Stats Reduction
struct SplitKGemmParams { uint m, k, n, splits; float alpha, beta; uint _p0, _p1; };

extern "C" __global__ void audio_f32_gemm_tn_splitk(
    TENSA_GRID_PARAM,
    const float* a, const float* b, float* partial, SplitKGemmParams p
) {
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 32, s = blockIdx.z;
    if (row0 >= p.m || col0 >= p.n || s >= p.splits) return;
    uint k_per = (p.k + p.splits - 1) / p.splits;
    uint k_start = s * k_per, k_end = min(p.k, k_start + k_per);
    uint tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][33];
    float acc[4][2] = {{0.0f}};
    for (uint k0 = k_start; k0 < k_end; k0 += 32) {
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint kk = idx / 32, r = idx % 32, gk = k0 + kk;
            uint gr = row0 + r, gc = col0 + r;
            sA[r][kk] = (gk < k_end && gr < p.m) ? a[(unsigned long long)gk * p.m + gr] : 0.0f;
            sB[kk][r] = (gk < k_end && gc < p.n) ? b[(unsigned long long)gk * p.n + gc] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv0 = sB[kk][tx * 2], bv1 = sB[kk][tx * 2 + 1];
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                acc[i][0] = fmaf(av, bv0, acc[i][0]);
                acc[i][1] = fmaf(av, bv1, acc[i][1]);
            }
        }
        __syncthreads();
    }
    unsigned long long sb = (unsigned long long)s * p.m * p.n;
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < p.m) {
            for (uint j = 0; j < 2; ++j) {
                uint gc = col0 + tx * 2 + j;
                if (gc < p.n) partial[sb + (unsigned long long)gr * p.n + gc] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ void audio_splitk_reduce_f32(TENSA_GRID_PARAM, const float* partial, float* c, SplitKGemmParams p) {
    unsigned long long mn = (unsigned long long)p.m * p.n;
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mn) return;
    float sum = 0.0f;
    for (uint s = 0; s < p.splits; ++s) sum += partial[(unsigned long long)s * mn + i];
    float val = p.alpha * sum;
    c[i] = (p.beta != 0.0f) ? fmaf(p.beta, c[i], val) : val;
}

extern "C" __global__ void audio_bias_bwd_splitk_f32(TENSA_GRID_PARAM, const float* dy, float* partial, SplitKGemmParams p) {
    uint col = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (col >= p.n || s >= p.splits) return;
    uint r_per = (p.k + p.splits - 1) / p.splits;
    uint r_start = s * r_per, r_end = min(p.k, r_start + r_per);
    float sum = 0.0f;
    for (uint r = r_start + tid; r < r_end; r += 256) sum += dy[(unsigned long long)r * p.n + col];
    sum = audio_warp_sum(sum); __shared__ float sh[8];
    if (lane == 0) sh[warp] = sum; __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += sh[i];
        partial[(unsigned long long)s * p.n + col] = tot;
    }
}

extern "C" __global__ void audio_spec_stats_p1_f32(
    TENSA_GRID_PARAM,
    const float* mg_p, const float* mg_g, const float* ml_p, const float* ml_g,
    float* partial, SpecLossParams p
) {
    uint bid = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    uint stride = 64 * 256, idx0 = bid * 256 + tid;
    float lmag = 0.0f, dsq = 0.0f, gsq = 0.0f, lmel = 0.0f;
    for (uint i = idx0; i < p.mag_len; i += stride) {
        float mp = __ldg(mg_p + i), mg = __ldg(mg_g + i), d = mp - mg;
        dsq = fmaf(d, d, dsq); gsq = fmaf(mg, mg, gsq);
        lmag += fabsf(__logf(fmaxf(mp, 1e-4f)) - __logf(fmaxf(mg, 1e-4f)));
    }
    float mel_min = (p.mel_min > 0.0f) ? p.mel_min : 1e-5f;
    for (uint i = idx0; i < p.mel_len; i += stride) {
        lmel += fabsf(__logf(fmaxf(__ldg(ml_p + i), mel_min)) - __logf(fmaxf(__ldg(ml_g + i), mel_min)));
    }
    lmag = audio_warp_sum(lmag); dsq = audio_warp_sum(dsq); gsq = audio_warp_sum(gsq); lmel = audio_warp_sum(lmel);
    __shared__ float s0[8], s1[8], s2[8], s3[8];
    if (lane == 0) { s0[warp] = lmag; s1[warp] = dsq; s2[warp] = gsq; s3[warp] = lmel; }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint i = 0; i < 8; ++i) { t0 += s0[i]; t1 += s1[i]; t2 += s2[i]; t3 += s3[i]; }
        partial[bid * 4 + 0] = t0; partial[bid * 4 + 1] = t1;
        partial[bid * 4 + 2] = t2; partial[bid * 4 + 3] = t3;
    }
}

extern "C" __global__ void audio_spec_stats_p2_f32(TENSA_GRID_PARAM, const float* partial, float* stats_out, SpecLossParams p) {
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float v0 = audio_warp_sum(partial[tid * 4 + 0]), v1 = audio_warp_sum(partial[tid * 4 + 1]);
    float v2 = audio_warp_sum(partial[tid * 4 + 2]), v3 = audio_warp_sum(partial[tid * 4 + 3]);
    __shared__ float s0[2], s1[2], s2[2], s3[2];
    if (lane == 0) { s0[warp] = v0; s1[warp] = v1; s2[warp] = v2; s3[warp] = v3; }
    __syncthreads();
    if (tid == 0) {
        float log_mag_l1 = (s0[0] + s0[1]) / (float)p.mag_len;
        float diff_norm = sqrtf((s1[0] + s1[1]) + 1e-12f);
        float gt_norm = fmaxf(sqrtf(s2[0] + s2[1]), 1.0f);
        float sc = diff_norm / gt_norm;
        float log_mel_l1 = (s3[0] + s3[1]) / (float)p.mel_len;
        stats_out[0] = (0.5f * log_mag_l1 + log_mel_l1 + 0.5f * sc) / p.n_res;
        stats_out[1] = diff_norm; stats_out[2] = gt_norm; stats_out[3] = log_mel_l1;
    }
}

// 10. Zero-Materialization Implicit-GEMM Conv2d
struct ImplicitConv2dParams {
    uint batch, c_in, c_out, h_in, w_in, kh, kw, sh, sw, ph, pw, h_out, w_out, splits, has_act;
    float act_slope;
};

extern "C" __global__ void audio_conv2d_implicit_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* bias, float* y_nchw, float* act_nchw, ImplicitConv2dParams p
) {
    uint hw_out = p.h_out * p.w_out, m_tot = p.batch * hw_out, k_area = p.kh * p.kw, k_tot = p.c_in * k_area;
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    if (row0 >= m_tot || col0 >= p.c_out) return;
    uint tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][33];
    __shared__ uint s_b[32], s_oh[32], s_ow[32], s_ci[32], s_ky[32], s_kx[32];
    if (tid < 32) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_out, rem = gr - b * hw_out, oh = rem / p.w_out;
            s_b[tid] = b; s_oh[tid] = oh; s_ow[tid] = rem - oh * p.w_out;
        }
    }
    __syncthreads();
    float acc[4][2] = {{0.0f}};
    for (uint k0 = 0; k0 < k_tot; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint ci = gk / k_area, rk = gk - ci * k_area, ky = rk / p.kw;
                s_ci[tid] = ci; s_ky[tid] = ky; s_kx[tid] = rk - ky * p.kw;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gr = row0 + r, gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int iy = (int)(s_oh[r] * p.sh + s_ky[kk]) - (int)p.ph;
                int ix = (int)(s_ow[r] * p.sw + s_kx[kk]) - (int)p.pw;
                if (iy >= 0 && iy < (int)p.h_in && ix >= 0 && ix < (int)p.w_in)
                    va = x[(((unsigned long long)s_b[r] * p.c_in + s_ci[kk]) * p.h_in + (uint)iy) * p.w_in + (uint)ix];
            }
            sA[r][kk] = va;
            uint gc = col0 + r;
            sB[r][kk] = (gc < p.c_out && gk < k_tot) ? w[(unsigned long long)gc * k_tot + gk] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv0 = sB[tx * 2][kk], bv1 = sB[tx * 2 + 1][kk];
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                acc[i][0] = fmaf(av, bv0, acc[i][0]);
                acc[i][1] = fmaf(av, bv1, acc[i][1]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < m_tot) {
            uint b = gr / hw_out, rem = gr - b * hw_out;
            for (uint j = 0; j < 2; ++j) {
                uint gc = col0 + tx * 2 + j;
                if (gc < p.c_out) {
                    float val = acc[i][j] + bias[gc];
                    unsigned long long dst = ((unsigned long long)b * p.c_out + gc) * hw_out + rem;
                    y_nchw[dst] = val;
                    if (p.has_act != 0) act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
                }
            }
        }
    }
}

extern "C" __global__ void audio_conv2d_implicit_bwd_dw_splitk_f32(
    TENSA_GRID_PARAM,
    const float* dy_nchw, const float* x_nchw, float* partial, ImplicitConv2dParams p
) {
    uint hw_out = p.h_out * p.w_out, k_tot = p.batch * hw_out, k_area = p.kh * p.kw, fan_in = p.c_in * k_area;
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 64, s = blockIdx.z;
    if (row0 >= p.c_out || col0 >= fan_in || s >= p.splits) return;
    uint k_per = (k_tot + p.splits - 1) / p.splits, k_start = s * k_per, k_end = min(k_tot, k_start + k_per);
    uint tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][65];
    __shared__ uint s_ci[64], s_ky[64], s_kx[64], s_b[32], s_rem[32], s_oh[32], s_ow[32];
    if (tid < 64) {
        uint gc = col0 + tid;
        if (gc < fan_in) {
            uint ci = gc / k_area, rk = gc - ci * k_area, ky = rk / p.kw;
            s_ci[tid] = ci; s_ky[tid] = ky; s_kx[tid] = rk - ky * p.kw;
        }
    }
    __syncthreads();
    float acc[4][4] = {{0.0f}};
    for (uint k0 = k_start; k0 < k_end; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_end) {
                uint b = gk / hw_out, rem = gk - b * hw_out, oh = rem / p.w_out;
                s_b[tid] = b; s_rem[tid] = rem; s_oh[tid] = oh; s_ow[tid] = rem - oh * p.w_out;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gk = k0 + kk;
            float va = 0.0f;
            if (gk < k_end) {
                uint gr = row0 + r;
                if (gr < p.c_out) va = dy_nchw[((unsigned long long)s_b[kk] * p.c_out + gr) * hw_out + s_rem[kk]];
            }
            sA[r][kk] = va;
        }
        for (uint idx = tid; idx < 2048; idx += 128) {
            uint c = idx / 32, kk = idx % 32, gk = k0 + kk;
            float vb = 0.0f;
            if (gk < k_end) {
                uint gc = col0 + c;
                if (gc < fan_in) {
                    int iy = (int)(s_oh[kk] * p.sh + s_ky[c]) - (int)p.ph;
                    int ix = (int)(s_ow[kk] * p.sw + s_kx[c]) - (int)p.pw;
                    if (iy >= 0 && iy < (int)p.h_in && ix >= 0 && ix < (int)p.w_in)
                        vb = x_nchw[(((unsigned long long)s_b[kk] * p.c_in + s_ci[c]) * p.h_in + (uint)iy) * p.w_in + (uint)ix];
                }
            }
            sB[kk][c] = vb;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv[4] = { sB[kk][tx * 4], sB[kk][tx * 4 + 1], sB[kk][tx * 4 + 2], sB[kk][tx * 4 + 3] };
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                for (uint j = 0; j < 4; ++j) acc[i][j] = fmaf(av, bv[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
    unsigned long long sb = (unsigned long long)s * p.c_out * fan_in;
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < p.c_out) {
            for (uint j = 0; j < 4; ++j) {
                uint gc = col0 + tx * 4 + j;
                if (gc < fan_in) partial[sb + (unsigned long long)gr * fan_in + gc] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ void audio_bias_bwd_nchw_splitk_f32(
    TENSA_GRID_PARAM,
    const float* dy_nchw, float* partial, ImplicitConv2dParams p
) {
    uint c = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (c >= p.c_out || s >= p.splits) return;
    uint hw = p.h_out * p.w_out, tot = p.batch * hw;
    uint r_per = (tot + p.splits - 1) / p.splits, r_start = s * r_per, r_end = min(tot, r_start + r_per);
    float sum = 0.0f;
    for (uint r = r_start + tid; r < r_end; r += 256) {
        uint b = r / hw, rem = r - b * hw;
        sum += dy_nchw[((unsigned long long)b * p.c_out + c) * hw + rem];
    }
    sum = audio_warp_sum(sum); __shared__ float sh[8];
    if (lane == 0) sh[warp] = sum; __syncthreads();
    if (tid == 0) {
        float t = 0.0f; for (uint i = 0; i < 8; ++i) t += sh[i];
        partial[(unsigned long long)s * p.c_out + c] = t;
    }
}

// 11. P0/P1/P2 Extreme Hardware Utilization Kernels (1:1 ABI with Metal)
struct ParamNormParams { uint count, slot, _p0, _p1; };
struct GradScaleParams { uint num_params; float max_grad_norm; uint _p0, _p1; };
struct AudioAdamWParams { uint count; float lr, beta1, beta2, eps, weight_decay, bc1, bc2; };
struct EmbedDomParams { uint batch, seq_len, dim, _p0; };

extern "C" __global__ void audio_param_norm_sq_f32(TENSA_GRID_PARAM, const float* g, float* out_norms, ParamNormParams p) {
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sq = 0.0f; for (uint i = tid; i < p.count; i += 256) sq = fmaf(g[i], g[i], sq);
    sq = audio_warp_sum(sq); __shared__ float sh[8];
    if (lane == 0) sh[warp] = sq; __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += sh[i];
        out_norms[p.slot] = tot;
    }
}

extern "C" __global__ void audio_grad_scale_compute_f32(TENSA_GRID_PARAM, const float* in_norms, float* scale_out, GradScaleParams p) {
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float s = 0.0f; for (uint i = tid; i < p.num_params; i += 256) s += in_norms[i];
    s = audio_warp_sum(s); __shared__ float sh[8];
    if (lane == 0) sh[warp] = s; __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (uint i = 0; i < 8; ++i) tot += sh[i];
        float norm = sqrtf(tot), scale = 0.0f;
        if (isfinite(norm)) {
            scale = (p.max_grad_norm > 0.0f && norm > p.max_grad_norm) ? (p.max_grad_norm / (norm + 1e-6f)) : 1.0f;
        }
        scale_out[0] = scale; scale_out[1] = norm;
    }
}

extern "C" __global__ void audio_adamw_devscale_f32(
    TENSA_GRID_PARAM,
    float* w, float* g, float* m, float* v, const float* scale_in, AudioAdamWParams p
) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.count) return;
    float gs = scale_in[0], grad = g[i]; g[i] = 0.0f;
    if (gs == 0.0f) return;
    grad *= gs;
    float mi = fmaf(p.beta1, m[i], (1.0f - p.beta1) * grad);
    float vi = fmaf(p.beta2, v[i], (1.0f - p.beta2) * grad * grad);
    m[i] = mi; v[i] = vi;
    w[i] = w[i] * (1.0f - p.lr * p.weight_decay) - p.lr * (mi / p.bc1) / (sqrtf(vi / p.bc2) + p.eps);
}

extern "C" __global__ void audio_conv2d_implicit_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* dy_nchw, const float* w, float* dx_nchw, ImplicitConv2dParams p
) {
    uint phase = blockIdx.z;
    if (phase >= p.sh) return;
    uint first_ih = (phase + p.sh - (p.ph % p.sh)) % p.sh;
    uint h_phase = (p.h_in > first_ih) ? ((p.h_in - 1 - first_ih) / p.sh + 1) : 0;
    uint hw_phase = h_phase * p.w_in, m_tot = p.batch * hw_phase;
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    if (row0 >= m_tot || col0 >= p.c_in) return;
    uint k_area = p.kh * p.kw, fan_in = p.c_in * k_area;
    uint kh_sub = (p.kh > phase) ? ((p.kh - 1 - phase) / p.sh + 1) : 0;
    uint k_sub_area = kh_sub * p.kw, k_tot = p.c_out * k_sub_area;
    uint qh_base = (first_ih + p.ph) / p.sh;
    uint tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][33];
    __shared__ uint s_b[32], s_ih[32], s_qh[32], s_iw[32], s_co[32], s_j[32], s_ky[32], s_kx[32];
    if (tid < 32) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_phase, rem = gr - b * hw_phase, ih_idx = rem / p.w_in;
            s_b[tid] = b; s_ih[tid] = first_ih + ih_idx * p.sh;
            s_qh[tid] = qh_base + ih_idx; s_iw[tid] = rem - ih_idx * p.w_in;
        }
    }
    __syncthreads();
    float acc[4][2] = {{0.0f}};
    for (uint k0 = 0; k0 < k_tot; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint co = gk / k_sub_area, rk = gk - co * k_sub_area, j = rk / p.kw;
                s_co[tid] = co; s_j[tid] = j; s_ky[tid] = phase + j * p.sh; s_kx[tid] = rk - j * p.kw;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint kk = idx / 32, r = idx % 32, gr = row0 + r, gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int oh_i = (int)s_qh[r] - (int)s_j[kk];
                int nw = (int)(s_iw[r] + p.pw) - (int)s_kx[kk];
                if (oh_i >= 0 && (uint)oh_i < p.h_out && nw >= 0) {
                    uint ow = (p.sw == 1) ? (uint)nw : ((uint)nw / p.sw);
                    if (ow * p.sw == (uint)nw && ow < p.w_out)
                        va = dy_nchw[(((unsigned long long)s_b[r] * p.c_out + s_co[kk]) * p.h_out + (uint)oh_i) * p.w_out + ow];
                }
            }
            sA[r][kk] = va;
            uint r_w = idx / 32, kk_w = idx % 32, ci = col0 + r_w, gkw = k0 + kk_w;
            sB[r_w][kk_w] = (ci < p.c_in && gkw < k_tot)
                ? w[(unsigned long long)s_co[kk_w] * fan_in + (unsigned long long)ci * k_area + (unsigned long long)s_ky[kk_w] * p.kw + s_kx[kk_w]]
                : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv0 = sB[tx * 2][kk], bv1 = sB[tx * 2 + 1][kk];
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                acc[i][0] = fmaf(av, bv0, acc[i][0]); acc[i][1] = fmaf(av, bv1, acc[i][1]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < m_tot) {
            uint b = s_b[ty * 4 + i], ih = s_ih[ty * 4 + i], iw = s_iw[ty * 4 + i];
            for (uint j = 0; j < 2; ++j) {
                uint ci = col0 + tx * 2 + j;
                if (ci < p.c_in) dx_nchw[(((unsigned long long)b * p.c_in + ci) * p.h_in + ih) * p.w_in + iw] = acc[i][j];
            }
        }
    }
}

// SM75+ Tensor Core MMA (`tensa_mma_m16n8k16_tc`: BF16 on SM80+, clamped FP16 on SM75, FP32 acc)
// with exact FP32 fallback on pre-Turing architectures.
extern "C" __global__ void audio_conv2d_implicit_fwd_f16acc(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* bias, float* y_nchw, float* act_nchw, ImplicitConv2dParams p
) {
    uint hw_out = p.h_out * p.w_out, m_tot = p.batch * hw_out, k_area = p.kh * p.kw, k_tot = p.c_in * k_area;
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    if (row0 >= m_tot || col0 >= p.c_out) return;
    uint tid = threadIdx.x;
    __shared__ uint s_b[32], s_oh[32], s_ow[32], s_ci[32], s_ky[32], s_kx[32];
    if (tid < 32) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_out, rem = gr - b * hw_out, oh = rem / p.w_out;
            s_b[tid] = b; s_oh[tid] = oh; s_ow[tid] = rem - oh * p.w_out;
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr uint K_PAD = 36u;
    __shared__ ushort sA[32u * K_PAD];
    __shared__ ushort sB[32u * K_PAD];
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    float acc[2][4] = {{0.0f}};
    for (uint k0 = 0; k0 < k_tot; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint ci = gk / k_area, rk = gk - ci * k_area, ky = rk / p.kw;
                s_ci[tid] = ci; s_ky[tid] = ky; s_kx[tid] = rk - ky * p.kw;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gr = row0 + r, gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int iy = (int)(s_oh[r] * p.sh + s_ky[kk]) - (int)p.ph;
                int ix = (int)(s_ow[r] * p.sw + s_kx[kk]) - (int)p.pw;
                if (iy >= 0 && iy < (int)p.h_in && ix >= 0 && ix < (int)p.w_in)
                    va = x[(((unsigned long long)s_b[r] * p.c_in + s_ci[kk]) * p.h_in + (uint)iy) * p.w_in + (uint)ix];
            }
            sA[r * K_PAD + kk] = tensa_f32_to_tc_smem(va);
            uint gc = col0 + r;
            float vb = (gc < p.c_out && gk < k_tot) ? w[(unsigned long long)gc * k_tot + gk] : 0.0f;
            sB[r * K_PAD + kk] = tensa_f32_to_tc_smem(vb);
        }
        __syncthreads();
#pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 16u) {
            const uint c0 = kk + tid4 * 2u;
            const uint c1 = c0 + 8u;
            const ushort* ap0 = sA + (wm * 16u + gid) * K_PAD;
            const ushort* ap1 = sA + (wm * 16u + gid + 8u) * K_PAD;
            const uint af[4] = {
                tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
            };
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const ushort* bp = sB + (wn * 16u + static_cast<uint>(ni) * 8u + gid) * K_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(acc[ni], af, bf, acc[ni]);
            }
        }
        __syncthreads();
    }
    const uint r_lo = wm * 16u + gid;
    const uint r_hi = r_lo + 8u;
    const uint gr_lo = row0 + r_lo;
    const uint gr_hi = row0 + r_hi;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint gc0 = col0 + wn * 16u + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint gc1 = gc0 + 1u;
        const float bv0 = (gc0 < p.c_out) ? bias[gc0] : 0.0f;
        const float bv1 = (gc1 < p.c_out) ? bias[gc1] : 0.0f;
        if (gr_lo < m_tot) {
            uint b = s_b[r_lo], rem = gr_lo - b * hw_out;
            if (gc0 < p.c_out) {
                float val = acc[ni][0] + bv0;
                unsigned long long dst = ((unsigned long long)b * p.c_out + gc0) * hw_out + rem;
                y_nchw[dst] = val;
                if (p.has_act != 0) act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
            }
            if (gc1 < p.c_out) {
                float val = acc[ni][1] + bv1;
                unsigned long long dst = ((unsigned long long)b * p.c_out + gc1) * hw_out + rem;
                y_nchw[dst] = val;
                if (p.has_act != 0) act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
            }
        }
        if (gr_hi < m_tot) {
            uint b = s_b[r_hi], rem = gr_hi - b * hw_out;
            if (gc0 < p.c_out) {
                float val = acc[ni][2] + bv0;
                unsigned long long dst = ((unsigned long long)b * p.c_out + gc0) * hw_out + rem;
                y_nchw[dst] = val;
                if (p.has_act != 0) act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
            }
            if (gc1 < p.c_out) {
                float val = acc[ni][3] + bv1;
                unsigned long long dst = ((unsigned long long)b * p.c_out + gc1) * hw_out + rem;
                y_nchw[dst] = val;
                if (p.has_act != 0) act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
            }
        }
    }
#else
    uint ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][33];
    float acc[4][2] = {{0.0f}};
    for (uint k0 = 0; k0 < k_tot; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint ci = gk / k_area, rk = gk - ci * k_area, ky = rk / p.kw;
                s_ci[tid] = ci; s_ky[tid] = ky; s_kx[tid] = rk - ky * p.kw;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gr = row0 + r, gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int iy = (int)(s_oh[r] * p.sh + s_ky[kk]) - (int)p.ph;
                int ix = (int)(s_ow[r] * p.sw + s_kx[kk]) - (int)p.pw;
                if (iy >= 0 && iy < (int)p.h_in && ix >= 0 && ix < (int)p.w_in)
                    va = x[(((unsigned long long)s_b[r] * p.c_in + s_ci[kk]) * p.h_in + (uint)iy) * p.w_in + (uint)ix];
            }
            sA[r][kk] = va;
            uint gc = col0 + r;
            sB[r][kk] = (gc < p.c_out && gk < k_tot) ? w[(unsigned long long)gc * k_tot + gk] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv0 = sB[tx * 2][kk], bv1 = sB[tx * 2 + 1][kk];
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                acc[i][0] = fmaf(av, bv0, acc[i][0]); acc[i][1] = fmaf(av, bv1, acc[i][1]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < m_tot) {
            uint b = s_b[ty * 4 + i], rem = gr - b * hw_out;
            for (uint j = 0; j < 2; ++j) {
                uint gc = col0 + tx * 2 + j;
                if (gc < p.c_out) {
                    float val = acc[i][j] + bias[gc];
                    unsigned long long dst = ((unsigned long long)b * p.c_out + gc) * hw_out + rem;
                    y_nchw[dst] = val;
                    if (p.has_act != 0) act_nchw[dst] = (val >= 0.0f) ? val : (val * p.act_slope);
                }
            }
        }
    }
#endif
}

extern "C" __global__ void audio_conv2d_implicit_bwd_dw_splitk_f16acc(
    TENSA_GRID_PARAM,
    const float* dy_nchw, const float* x_nchw, float* partial, ImplicitConv2dParams p
) {
    uint hw_out = p.h_out * p.w_out, k_tot = p.batch * hw_out, k_area = p.kh * p.kw, fan_in = p.c_in * k_area;
    uint row0 = blockIdx.y * 64, col0 = blockIdx.x * 64, s = blockIdx.z;
    if (row0 >= p.c_out || col0 >= fan_in || s >= p.splits) return;
    uint k_per = (k_tot + p.splits - 1) / p.splits, k_start = s * k_per, k_end = min(k_tot, k_start + k_per);
    uint tid = threadIdx.x;
    __shared__ uint s_ci[64], s_ky[64], s_kx[64], s_b[32], s_rem[32], s_oh[32], s_ow[32];
    if (tid < 64) {
        uint gc = col0 + tid;
        if (gc < fan_in) {
            uint ci = gc / k_area, rk = gc - ci * k_area, ky = rk / p.kw;
            s_ci[tid] = ci; s_ky[tid] = ky; s_kx[tid] = rk - ky * p.kw;
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr uint K_PAD = 36u;
    __shared__ ushort sA[64u * K_PAD];
    __shared__ ushort sB[64u * K_PAD];
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;
    for (uint k0 = k_start; k0 < k_end; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_end) {
                uint b = gk / hw_out, rem = gk - b * hw_out, oh = rem / p.w_out;
                s_b[tid] = b; s_rem[tid] = rem; s_oh[tid] = oh; s_ow[tid] = rem - oh * p.w_out;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 2048; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gk = k0 + kk;
            float va = 0.0f, vb = 0.0f;
            if (gk < k_end) {
                uint b = s_b[kk], gr = row0 + r;
                if (gr < p.c_out) va = dy_nchw[((unsigned long long)b * p.c_out + gr) * hw_out + s_rem[kk]];
                uint gc = col0 + r;
                if (gc < fan_in) {
                    int iy = (int)(s_oh[kk] * p.sh + s_ky[r]) - (int)p.ph;
                    int ix = (int)(s_ow[kk] * p.sw + s_kx[r]) - (int)p.pw;
                    if (iy >= 0 && iy < (int)p.h_in && ix >= 0 && ix < (int)p.w_in)
                        vb = x_nchw[(((unsigned long long)b * p.c_in + s_ci[r]) * p.h_in + (uint)iy) * p.w_in + (uint)ix];
                }
            }
            sA[r * K_PAD + kk] = tensa_f32_to_tc_smem(va);
            sB[r * K_PAD + kk] = tensa_f32_to_tc_smem(vb);
        }
        __syncthreads();
#pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 16u) {
            const uint c0 = kk + tid4 * 2u;
            const uint c1 = c0 + 8u;
            uint af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const ushort* ap0 = sA + (wm * 32u + static_cast<uint>(mi) * 16u + gid) * K_PAD;
                const ushort* ap1 = sA + (wm * 32u + static_cast<uint>(mi) * 16u + gid + 8u) * K_PAD;
                af[mi][0] = tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]);
                af[mi][1] = tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]);
                af[mi][2] = tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]);
                af[mi][3] = tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const ushort* bp = sB + (wn * 32u + static_cast<uint>(ni) * 8u + gid) * K_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tensa_mma_m16n8k16_tc(acc[mi][ni], af[mi], bf, acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }
    unsigned long long sb = (unsigned long long)s * p.c_out * fan_in;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint gr_lo = row0 + wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint gr_hi = gr_lo + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0 = col0 + wn * 32u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint gc1 = gc0 + 1u;
            if (gr_lo < p.c_out) {
                if (gc0 < fan_in) partial[sb + (unsigned long long)gr_lo * fan_in + gc0] = acc[mi][ni][0];
                if (gc1 < fan_in) partial[sb + (unsigned long long)gr_lo * fan_in + gc1] = acc[mi][ni][1];
            }
            if (gr_hi < p.c_out) {
                if (gc0 < fan_in) partial[sb + (unsigned long long)gr_hi * fan_in + gc0] = acc[mi][ni][2];
                if (gc1 < fan_in) partial[sb + (unsigned long long)gr_hi * fan_in + gc1] = acc[mi][ni][3];
            }
        }
    }
#else
    uint ty = tid / 16, tx = tid % 16;
    __shared__ float sA[64][33], sB[32][65];
    float acc[8][4] = {{0.0f}};
    for (uint k0 = k_start; k0 < k_end; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_end) {
                uint b = gk / hw_out, rem = gk - b * hw_out, oh = rem / p.w_out;
                s_b[tid] = b; s_rem[tid] = rem; s_oh[tid] = oh; s_ow[tid] = rem - oh * p.w_out;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 2048; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gk = k0 + kk;
            float va = 0.0f, vb = 0.0f;
            if (gk < k_end) {
                uint b = s_b[kk], gr = row0 + r;
                if (gr < p.c_out) va = dy_nchw[((unsigned long long)b * p.c_out + gr) * hw_out + s_rem[kk]];
                uint gc = col0 + r;
                if (gc < fan_in) {
                    int iy = (int)(s_oh[kk] * p.sh + s_ky[r]) - (int)p.ph;
                    int ix = (int)(s_ow[kk] * p.sw + s_kx[r]) - (int)p.pw;
                    if (iy >= 0 && iy < (int)p.h_in && ix >= 0 && ix < (int)p.w_in)
                        vb = x_nchw[(((unsigned long long)b * p.c_in + s_ci[r]) * p.h_in + (uint)iy) * p.w_in + (uint)ix];
                }
            }
            sA[r][kk] = va; sB[kk][r] = vb;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv[4] = { sB[kk][tx * 4], sB[kk][tx * 4 + 1], sB[kk][tx * 4 + 2], sB[kk][tx * 4 + 3] };
            for (uint i = 0; i < 8; ++i) {
                float av = sA[ty * 8 + i][kk];
                for (uint j = 0; j < 4; ++j) acc[i][j] = fmaf(av, bv[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
    unsigned long long sb = (unsigned long long)s * p.c_out * fan_in;
    for (uint i = 0; i < 8; ++i) {
        uint gr = row0 + ty * 8 + i;
        if (gr < p.c_out) {
            for (uint j = 0; j < 4; ++j) {
                uint gc = col0 + tx * 4 + j;
                if (gc < fan_in) partial[sb + (unsigned long long)gr * fan_in + gc] = acc[i][j];
            }
        }
    }
#endif
}

extern "C" __global__ void audio_conv2d_implicit_bwd_dx_f16acc(
    TENSA_GRID_PARAM,
    const float* dy_nchw, const float* w, float* dx_nchw, ImplicitConv2dParams p
) {
    uint phase = blockIdx.z;
    if (phase >= p.sh) return;
    uint first_ih = (phase + p.sh - (p.ph % p.sh)) % p.sh;
    uint h_phase = (p.h_in > first_ih) ? ((p.h_in - 1 - first_ih) / p.sh + 1) : 0;
    uint hw_phase = h_phase * p.w_in, m_tot = p.batch * hw_phase;
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    if (row0 >= m_tot || col0 >= p.c_in) return;
    uint k_area = p.kh * p.kw, fan_in = p.c_in * k_area;
    uint kh_sub = (p.kh > phase) ? ((p.kh - 1 - phase) / p.sh + 1) : 0;
    uint k_sub_area = kh_sub * p.kw, k_tot = p.c_out * k_sub_area;
    uint qh_base = (first_ih + p.ph) / p.sh;
    uint tid = threadIdx.x;
    __shared__ uint s_b[32], s_ih[32], s_qh[32], s_iw[32], s_co[32], s_j[32], s_ky[32], s_kx[32];
    if (tid < 32) {
        uint gr = row0 + tid;
        if (gr < m_tot) {
            uint b = gr / hw_phase, rem = gr - b * hw_phase, ih_idx = rem / p.w_in;
            s_b[tid] = b; s_ih[tid] = first_ih + ih_idx * p.sh;
            s_qh[tid] = qh_base + ih_idx; s_iw[tid] = rem - ih_idx * p.w_in;
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr uint K_PAD = 36u;
    __shared__ ushort sA[32u * K_PAD];
    __shared__ ushort sB[32u * K_PAD];
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    float acc[2][4] = {{0.0f}};
    for (uint k0 = 0; k0 < k_tot; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint co = gk / k_sub_area, rk = gk - co * k_sub_area, j = rk / p.kw;
                s_co[tid] = co; s_j[tid] = j; s_ky[tid] = phase + j * p.sh; s_kx[tid] = rk - j * p.kw;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint kk = idx / 32, r = idx % 32, gr = row0 + r, gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int oh_i = (int)s_qh[r] - (int)s_j[kk];
                int nw = (int)(s_iw[r] + p.pw) - (int)s_kx[kk];
                if (oh_i >= 0 && (uint)oh_i < p.h_out && nw >= 0) {
                    uint ow = (p.sw == 1) ? (uint)nw : ((uint)nw / p.sw);
                    if (ow * p.sw == (uint)nw && ow < p.w_out)
                        va = dy_nchw[(((unsigned long long)s_b[r] * p.c_out + s_co[kk]) * p.h_out + (uint)oh_i) * p.w_out + ow];
                }
            }
            sA[r * K_PAD + kk] = tensa_f32_to_tc_smem(va);
            uint r_w = idx / 32, kk_w = idx % 32, ci = col0 + r_w, gkw = k0 + kk_w;
            float vb = (ci < p.c_in && gkw < k_tot)
                ? w[(unsigned long long)s_co[kk_w] * fan_in + (unsigned long long)ci * k_area + (unsigned long long)s_ky[kk_w] * p.kw + s_kx[kk_w]]
                : 0.0f;
            sB[r_w * K_PAD + kk_w] = tensa_f32_to_tc_smem(vb);
        }
        __syncthreads();
#pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 16u) {
            const uint c0 = kk + tid4 * 2u;
            const uint c1 = c0 + 8u;
            const ushort* ap0 = sA + (wm * 16u + gid) * K_PAD;
            const ushort* ap1 = sA + (wm * 16u + gid + 8u) * K_PAD;
            const uint af[4] = {
                tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
            };
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const ushort* bp = sB + (wn * 16u + static_cast<uint>(ni) * 8u + gid) * K_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(acc[ni], af, bf, acc[ni]);
            }
        }
        __syncthreads();
    }
    const uint r_lo = wm * 16u + gid;
    const uint r_hi = r_lo + 8u;
    const uint gr_lo = row0 + r_lo;
    const uint gr_hi = row0 + r_hi;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint ci0 = col0 + wn * 16u + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint ci1 = ci0 + 1u;
        if (gr_lo < m_tot) {
            uint b = s_b[r_lo], ih = s_ih[r_lo], iw = s_iw[r_lo];
            if (ci0 < p.c_in) dx_nchw[(((unsigned long long)b * p.c_in + ci0) * p.h_in + ih) * p.w_in + iw] = acc[ni][0];
            if (ci1 < p.c_in) dx_nchw[(((unsigned long long)b * p.c_in + ci1) * p.h_in + ih) * p.w_in + iw] = acc[ni][1];
        }
        if (gr_hi < m_tot) {
            uint b = s_b[r_hi], ih = s_ih[r_hi], iw = s_iw[r_hi];
            if (ci0 < p.c_in) dx_nchw[(((unsigned long long)b * p.c_in + ci0) * p.h_in + ih) * p.w_in + iw] = acc[ni][2];
            if (ci1 < p.c_in) dx_nchw[(((unsigned long long)b * p.c_in + ci1) * p.h_in + ih) * p.w_in + iw] = acc[ni][3];
        }
    }
#else
    uint ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][33];
    float acc[4][2] = {{0.0f}};
    for (uint k0 = 0; k0 < k_tot; k0 += 32) {
        if (tid < 32) {
            uint gk = k0 + tid;
            if (gk < k_tot) {
                uint co = gk / k_sub_area, rk = gk - co * k_sub_area, j = rk / p.kw;
                s_co[tid] = co; s_j[tid] = j; s_ky[tid] = phase + j * p.sh; s_kx[tid] = rk - j * p.kw;
            }
        }
        __syncthreads();
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint kk = idx / 32, r = idx % 32, gr = row0 + r, gk = k0 + kk;
            float va = 0.0f;
            if (gr < m_tot && gk < k_tot) {
                int oh_i = (int)s_qh[r] - (int)s_j[kk];
                int nw = (int)(s_iw[r] + p.pw) - (int)s_kx[kk];
                if (oh_i >= 0 && (uint)oh_i < p.h_out && nw >= 0) {
                    uint ow = (p.sw == 1) ? (uint)nw : ((uint)nw / p.sw);
                    if (ow * p.sw == (uint)nw && ow < p.w_out)
                        va = dy_nchw[(((unsigned long long)s_b[r] * p.c_out + s_co[kk]) * p.h_out + (uint)oh_i) * p.w_out + ow];
                }
            }
            sA[r][kk] = va;
            uint r_w = idx / 32, kk_w = idx % 32, ci = col0 + r_w, gkw = k0 + kk_w;
            sB[r_w][kk_w] = (ci < p.c_in && gkw < k_tot)
                ? w[(unsigned long long)s_co[kk_w] * fan_in + (unsigned long long)ci * k_area + (unsigned long long)s_ky[kk_w] * p.kw + s_kx[kk_w]]
                : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv0 = sB[tx * 2][kk], bv1 = sB[tx * 2 + 1][kk];
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                acc[i][0] = fmaf(av, bv0, acc[i][0]); acc[i][1] = fmaf(av, bv1, acc[i][1]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < m_tot) {
            uint b = s_b[ty * 4 + i], ih = s_ih[ty * 4 + i], iw = s_iw[ty * 4 + i];
            for (uint j = 0; j < 2; ++j) {
                uint ci = col0 + tx * 2 + j;
                if (ci < p.c_in) dx_nchw[(((unsigned long long)b * p.c_in + ci) * p.h_in + ih) * p.w_in + iw] = acc[i][j];
            }
        }
    }
#endif
}

// CUDA Flash SDPA entrypoints (shared-memory 16x32 tiled K/V/Q, TG = 64 = 2 warps)
extern "C" __global__ void audio_sdpa_flash_fwd_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* mask, float* out, float* lse, AudioSdpaParams p
) {
    uint q0 = blockIdx.x * 16, h = blockIdx.y, b = blockIdx.z;
    if (q0 >= p.t_len || h >= p.heads || b >= p.batch) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long st = (unsigned long long)p.heads * p.head_dim;
    unsigned long long hb = ((unsigned long long)b * p.t_len * p.heads + h) * p.head_dim;
    const float* mb = mask + (unsigned long long)b * p.t_len;
    __shared__ float sK[32][65], sV[32][65], sM[32];
    for (uint rr = warp; rr < 16; rr += 2) {
        uint qi = q0 + rr;
        uint d0 = lane, d1 = lane + 32; bool v0 = d0 < p.head_dim, v1 = d1 < p.head_dim;
        float q0v = (qi < p.t_len && v0) ? q[hb + (unsigned long long)qi * st + d0] : 0.0f;
        float q1v = (qi < p.t_len && v1) ? q[hb + (unsigned long long)qi * st + d1] : 0.0f;
        float o0 = 0.0f, o1 = 0.0f, mm = -1e30f, ls = 0.0f;
        for (uint k0 = 0; k0 < p.t_len; k0 += 32) {
            __syncthreads();
            if (tid < 32) sM[tid] = (k0 + tid < p.t_len && mb[k0 + tid] > 0.5f) ? 1.0f : 0.0f;
            for (uint idx = tid; idx < 2048; idx += 64) {
                uint r = idx >> 6, d = idx & 63, ki = k0 + r;
                bool ok = (ki < p.t_len && d < p.head_dim);
                sK[r][d] = ok ? k[hb + (unsigned long long)ki * st + d] : 0.0f;
                sV[r][d] = ok ? v[hb + (unsigned long long)ki * st + d] : 0.0f;
            }
            __syncthreads();
            if (qi < p.t_len) {
                for (uint j = 0; j < 32 && k0 + j < p.t_len; ++j) {
                    if (sM[j] <= 0.5f) continue;
                    float dot = audio_warp_sum(fmaf(q0v, sK[j][d0], q1v * sK[j][d1])) * p.scale;
                    float nm = fmaxf(mm, dot), eo = expf(mm - nm), ec = expf(dot - nm);
                    ls = fmaf(ls, eo, ec);
                    if (v0) o0 = fmaf(o0, eo, ec * sV[j][d0]);
                    if (v1) o1 = fmaf(o1, eo, ec * sV[j][d1]);
                    mm = nm;
                }
            }
        }
        if (qi < p.t_len) {
            float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
            if (v0) out[hb + (unsigned long long)qi * st + d0] = o0 * inv;
            if (v1) out[hb + (unsigned long long)qi * st + d1] = o1 * inv;
            if (lane == 0) lse[((unsigned long long)b * p.heads + h) * p.t_len + qi] = (ls > 0.0f) ? (mm + logf(ls)) : 0.0f;
        }
    }
}

extern "C" __global__ void audio_sdpa_flash_bwd_dq_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* mask, const float* out,
    const float* dout, const float* lse, float* dq, float* d_buf, AudioSdpaParams p
) {
    uint q0 = blockIdx.x * 16, h = blockIdx.y, b = blockIdx.z;
    if (q0 >= p.t_len || h >= p.heads || b >= p.batch) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long st = (unsigned long long)p.heads * p.head_dim;
    unsigned long long hb = ((unsigned long long)b * p.t_len * p.heads + h) * p.head_dim;
    unsigned long long lb = ((unsigned long long)b * p.heads + h) * p.t_len;
    const float* mb = mask + (unsigned long long)b * p.t_len;
    __shared__ float sK[32][65], sV[32][65], sM[32];
    for (uint rr = warp; rr < 16; rr += 2) {
        uint qi = q0 + rr;
        uint d0 = lane, d1 = lane + 32; bool v0 = d0 < p.head_dim, v1 = d1 < p.head_dim;
        float q0v = (qi < p.t_len && v0) ? q[hb + (unsigned long long)qi * st + d0] : 0.0f;
        float q1v = (qi < p.t_len && v1) ? q[hb + (unsigned long long)qi * st + d1] : 0.0f;
        float do0 = (qi < p.t_len && v0) ? dout[hb + (unsigned long long)qi * st + d0] : 0.0f;
        float do1 = (qi < p.t_len && v1) ? dout[hb + (unsigned long long)qi * st + d1] : 0.0f;
        float o0 = (qi < p.t_len && v0) ? out[hb + (unsigned long long)qi * st + d0] : 0.0f;
        float o1 = (qi < p.t_len && v1) ? out[hb + (unsigned long long)qi * st + d1] : 0.0f;
        float di = audio_warp_sum(fmaf(do0, o0, do1 * o1));
        if (qi < p.t_len && lane == 0) d_buf[lb + qi] = di;
        float li = (qi < p.t_len) ? lse[lb + qi] : 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f;
        for (uint k0 = 0; k0 < p.t_len; k0 += 32) {
            __syncthreads();
            if (tid < 32) sM[tid] = (k0 + tid < p.t_len && mb[k0 + tid] > 0.5f) ? 1.0f : 0.0f;
            for (uint idx = tid; idx < 2048; idx += 64) {
                uint r = idx >> 6, d = idx & 63, ki = k0 + r;
                bool ok = (ki < p.t_len && d < p.head_dim);
                sK[r][d] = ok ? k[hb + (unsigned long long)ki * st + d] : 0.0f;
                sV[r][d] = ok ? v[hb + (unsigned long long)ki * st + d] : 0.0f;
            }
            __syncthreads();
            if (qi < p.t_len) {
                for (uint j = 0; j < 32 && k0 + j < p.t_len; ++j) {
                    if (sM[j] <= 0.5f) continue;
                    float sc = audio_warp_sum(fmaf(q0v, sK[j][d0], q1v * sK[j][d1])) * p.scale;
                    float dp = audio_warp_sum(fmaf(do0, sV[j][d0], do1 * sV[j][d1]));
                    float ds = expf(sc - li) * (dp - di) * p.scale;
                    dq0 = fmaf(ds, sK[j][d0], dq0); dq1 = fmaf(ds, sK[j][d1], dq1);
                }
            }
        }
        if (qi < p.t_len) {
            if (v0) dq[hb + (unsigned long long)qi * st + d0] = dq0;
            if (v1) dq[hb + (unsigned long long)qi * st + d1] = dq1;
        }
    }
}

extern "C" __global__ void audio_sdpa_flash_bwd_dkv_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* mask, const float* dout,
    const float* lse, const float* d_buf, float* dk, float* dv, AudioSdpaParams p
) {
    uint k0 = blockIdx.x * 16, h = blockIdx.y, b = blockIdx.z;
    if (k0 >= p.t_len || h >= p.heads || b >= p.batch) return;
    uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned long long st = (unsigned long long)p.heads * p.head_dim;
    unsigned long long hb = ((unsigned long long)b * p.t_len * p.heads + h) * p.head_dim;
    unsigned long long lb = ((unsigned long long)b * p.heads + h) * p.t_len;
    const float* mb = mask + (unsigned long long)b * p.t_len;
    __shared__ float sQ[32][65], sdO[32][65], sL[32], sD[32];
    for (uint rr = warp; rr < 16; rr += 2) {
        uint ki = k0 + rr;
        uint d0 = lane, d1 = lane + 32; bool v0 = d0 < p.head_dim, v1 = d1 < p.head_dim;
        bool valid_k = (ki < p.t_len && mb[ki] > 0.5f);
        float k0v = (valid_k && v0) ? k[hb + (unsigned long long)ki * st + d0] : 0.0f;
        float k1v = (valid_k && v1) ? k[hb + (unsigned long long)ki * st + d1] : 0.0f;
        float vv0 = (valid_k && v0) ? v[hb + (unsigned long long)ki * st + d0] : 0.0f;
        float vv1 = (valid_k && v1) ? v[hb + (unsigned long long)ki * st + d1] : 0.0f;
        float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
        for (uint q0 = 0; q0 < p.t_len; q0 += 32) {
            __syncthreads();
            if (tid < 32) {
                uint qi = q0 + tid;
                sL[tid] = (qi < p.t_len) ? lse[lb + qi] : 0.0f;
                sD[tid] = (qi < p.t_len) ? d_buf[lb + qi] : 0.0f;
            }
            for (uint idx = tid; idx < 2048; idx += 64) {
                uint r = idx >> 6, d = idx & 63, qi = q0 + r;
                bool ok = (qi < p.t_len && d < p.head_dim);
                sQ[r][d] = ok ? q[hb + (unsigned long long)qi * st + d] : 0.0f;
                sdO[r][d] = ok ? dout[hb + (unsigned long long)qi * st + d] : 0.0f;
            }
            __syncthreads();
            if (valid_k) {
                for (uint j = 0; j < 32 && q0 + j < p.t_len; ++j) {
                    float sc = audio_warp_sum(fmaf(sQ[j][d0], k0v, sQ[j][d1] * k1v)) * p.scale;
                    float dp = audio_warp_sum(fmaf(sdO[j][d0], vv0, sdO[j][d1] * vv1));
                    float prob = expf(sc - sL[j]), ds = prob * (dp - sD[j]) * p.scale;
                    dv0 = fmaf(prob, sdO[j][d0], dv0); dv1 = fmaf(prob, sdO[j][d1], dv1);
                    dk0 = fmaf(ds, sQ[j][d0], dk0); dk1 = fmaf(ds, sQ[j][d1], dk1);
                }
            }
        }
        if (ki < p.t_len) {
            if (v0) { dk[hb + (unsigned long long)ki * st + d0] = valid_k ? dk0 : 0.0f; dv[hb + (unsigned long long)ki * st + d0] = valid_k ? dv0 : 0.0f; }
            if (v1) { dk[hb + (unsigned long long)ki * st + d1] = valid_k ? dk1 : 0.0f; dv[hb + (unsigned long long)ki * st + d1] = valid_k ? dv1 : 0.0f; }
        }
    }
}

// 11.5 Epilogue-Fused GEMM+GELU, GEMM+ResScaleAdd, STFT+Mag, Embed+Domain
extern "C" __global__ void audio_f32_gemm_nt_gelu(
    TENSA_GRID_PARAM,
    const float* a, const float* b, const float* bias, float* pre_out, float* gelu_out, AudioGemmParams p
) {
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    if (row0 >= p.m || col0 >= p.n) return;
    uint tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][33];
    float acc[4][2] = {{0.0f}};
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gr = row0 + r, gk = k0 + kk, gc = col0 + r;
            sA[r][kk] = (gr < p.m && gk < p.k) ? a[(unsigned long long)gr * p.k + gk] : 0.0f;
            sB[r][kk] = (gc < p.n && gk < p.k) ? b[(unsigned long long)gc * p.k + gk] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv0 = sB[tx * 2][kk], bv1 = sB[tx * 2 + 1][kk];
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                acc[i][0] = fmaf(av, bv0, acc[i][0]); acc[i][1] = fmaf(av, bv1, acc[i][1]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < p.m) {
            for (uint j = 0; j < 2; ++j) {
                uint gc = col0 + tx * 2 + j;
                if (gc < p.n) {
                    float v = p.alpha * acc[i][j] + bias[gc];
                    unsigned long long dst = (unsigned long long)gr * p.n + gc;
                    pre_out[dst] = v;
                    gelu_out[dst] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                }
            }
        }
    }
}

extern "C" __global__ void audio_f32_gemm_nt_res_scale(
    TENSA_GRID_PARAM,
    const float* a, const float* b, const float* bias, const float* res, const float* gamma,
    float* raw_out, float* fused_out, AudioGemmParams p
) {
    uint row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    if (row0 >= p.m || col0 >= p.n) return;
    uint tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    __shared__ float sA[32][33], sB[32][33];
    float acc[4][2] = {{0.0f}};
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint idx = tid; idx < 1024; idx += 128) {
            uint r = idx / 32, kk = idx % 32, gr = row0 + r, gk = k0 + kk, gc = col0 + r;
            sA[r][kk] = (gr < p.m && gk < p.k) ? a[(unsigned long long)gr * p.k + gk] : 0.0f;
            sB[r][kk] = (gc < p.n && gk < p.k) ? b[(unsigned long long)gc * p.k + gk] : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < 32; ++kk) {
            float bv0 = sB[tx * 2][kk], bv1 = sB[tx * 2 + 1][kk];
            for (uint i = 0; i < 4; ++i) {
                float av = sA[ty * 4 + i][kk];
                acc[i][0] = fmaf(av, bv0, acc[i][0]); acc[i][1] = fmaf(av, bv1, acc[i][1]);
            }
        }
        __syncthreads();
    }
    for (uint i = 0; i < 4; ++i) {
        uint gr = row0 + ty * 4 + i;
        if (gr < p.m) {
            for (uint j = 0; j < 2; ++j) {
                uint gc = col0 + tx * 2 + j;
                if (gc < p.n) {
                    float v = p.alpha * acc[i][j] + bias[gc];
                    unsigned long long dst = (unsigned long long)gr * p.n + gc;
                    raw_out[dst] = v;
                    fused_out[dst] = fmaf(v, gamma[gc], res[dst]);
                }
            }
        }
    }
}

extern "C" __global__ void audio_stft_fwd_mag_f32(
    TENSA_GRID_PARAM,
    const float* wav, const float* win, float* spec, float* mag, StftParams p
) {
    uint f = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (f >= p.n_frames || b >= p.batch) return;
    __shared__ float re[1056], im[1056], s_cos32[16], s_sin32[16];
    audio_init_fft32_lut(s_cos32, s_sin32, tid);
    const uint tg_size = blockDim.x;
    const uint half_n = p.n_fft >> 1;
    const bool use_fourstep = (half_n >= 128u);
    const int start = (int)(f * p.hop) - (p.center != 0 ? (int)half_n : 0);
    const bool interior = (start >= 0 && start + (int)p.n_fft <= (int)p.wav_len);
    const unsigned long long wb = (unsigned long long)b * p.wav_len;
    const float2* win2 = reinterpret_cast<const float2*>(win);
    for (uint j = tid; j < half_n; j += tg_size) {
        const uint i0 = j << 1;
        const float2 wv = __ldg(win2 + j);
        float s0, s1;
        if (interior) {
            const unsigned long long off = wb + (uint)(start + (int)i0);
            s0 = __ldg(wav + off);
            s1 = __ldg(wav + off + 1u);
        } else {
            const int p0 = start + (int)i0;
            const int p1 = p0 + 1;
            s0 = (p.center != 0) ? __ldg(wav + wb + (uint)audio_reflect_index(p0, (int)p.wav_len))
                : ((p0 >= 0 && p0 < (int)p.wav_len) ? __ldg(wav + wb + (uint)p0) : 0.0f);
            s1 = (p.center != 0) ? __ldg(wav + wb + (uint)audio_reflect_index(p1, (int)p.wav_len))
                : ((p1 >= 0 && p1 < (int)p.wav_len) ? __ldg(wav + wb + (uint)p1) : 0.0f);
        }
        const uint dst = use_fourstep ? ((j >> 5) * 33u + (j & 31u)) : j;
        re[dst] = s0 * wv.x;
        im[dst] = s1 * wv.y;
    }
    __syncthreads();
    if (use_fourstep) {
        audio_fourstep_fft_padded(re, im, s_cos32, s_sin32, half_n, p.log2_n - 1u, tid, tg_size, -1.0f);
    } else {
        audio_tg_fft_inplace(re, im, half_n, p.log2_n - 1u, tid, tg_size, -1.0f);
    }
    const unsigned long long mb = ((unsigned long long)b * p.n_frames + f) * p.n_freq;
    float2* spec2 = reinterpret_cast<float2*>(spec) + mb;
    if (tid == 0u) {
        const float r0 = re[0], i0 = im[0];
        const float x0 = r0 + i0;
        const float xm = r0 - i0;
        spec2[0] = make_float2(x0, 0.0f);
        mag[mb + 0] = sqrtf(fmaf(x0, x0, 1e-7f));
        spec2[half_n] = make_float2(xm, 0.0f);
        mag[mb + half_n] = sqrtf(fmaf(xm, xm, 1e-7f));
    }
    const uint qtr_n = half_n >> 1;
    const uint r2_mask = use_fourstep ? ((half_n >> 5) - 1u) : 0u;
    const uint log2_r2 = use_fourstep ? (p.log2_n - 6u) : 0u;
    const float ang_step = -6.2831853071795864769f / (float)p.n_fft;
    for (uint k = tid + 1u; k <= qtr_n; k += tg_size) {
        const uint j = half_n - k;
        const uint pk = use_fourstep ? ((k & r2_mask) * 33u + (k >> log2_r2)) : k;
        const uint pj = use_fourstep ? ((j & r2_mask) * 33u + (j >> log2_r2)) : j;
        const float zk_r = re[pk], zk_i = im[pk];
        const float zj_r = re[pj], zj_i = im[pj];
        const float er = 0.5f * (zk_r + zj_r);
        const float ei = 0.5f * (zk_i - zj_i);
        const float or_ = 0.5f * (zk_i + zj_i);
        const float oi = -0.5f * (zk_r - zj_r);
        float wi, wr;
        __sincosf(ang_step * (float)k, &wi, &wr);
        const float wo_r = fmaf(or_, wr, -oi * wi);
        const float wo_i = fmaf(or_, wi, oi * wr);
        const float rk = er + wo_r, ik = ei + wo_i;
        spec2[k] = make_float2(rk, ik);
        mag[mb + k] = sqrtf(fmaf(rk, rk, fmaf(ik, ik, 1e-7f)));
        if (j != k) {
            const float rj = er - wo_r, ij = wo_i - ei;
            spec2[j] = make_float2(rj, ij);
            mag[mb + j] = sqrtf(fmaf(rj, rj, fmaf(ij, ij, 1e-7f)));
        }
    }
}

extern "C" __global__ void audio_embed_dom_fwd_f32(
    TENSA_GRID_PARAM,
    const float* emb, const float* dom_emb, const uint* ids, const uint* domains, float* out, EmbedDomParams p
) {
    uint d = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (d >= p.dim || s >= p.seq_len || b >= p.batch) return;
    uint tok = ids[(unsigned long long)b * p.seq_len + s], dm = domains[b];
    out[((unsigned long long)b * p.seq_len + s) * p.dim + d] = emb[(unsigned long long)tok * p.dim + d] + dom_emb[(unsigned long long)dm * p.dim + d];
}

extern "C" __global__ void audio_add_dom_f32(
    TENSA_GRID_PARAM,
    const float* dom_emb, const uint* domains, float* x, EmbedDomParams p
) {
    uint d = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (d >= p.dim || s >= p.seq_len || b >= p.batch) return;
    x[((unsigned long long)b * p.seq_len + s) * p.dim + d] += dom_emb[(unsigned long long)domains[b] * p.dim + d];
}

// 9. Tier-C v2 Primitives: ConvTranspose1d (col2im+bias), Snake1d, LSGAN, PadLastFrame, AdaLN, Masked BCE
extern "C" __global__ void audio_col2im_1d_bias_f32(TENSA_GRID_PARAM, const float* col, const float* bias, float* out, Im2Col1dParams p) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    uint ti = blockIdx.y * blockDim.y + threadIdx.y;
    uint b = blockIdx.z;
    if (c >= p.c_in || ti >= p.t_in || b >= p.batch) return;
    uint cols = p.c_in * p.kernel_size;
    float acc = bias[c];
    for (uint k = 0; k < p.kernel_size; ++k) {
        int num = (int)ti + (int)p.pad - (int)(k * p.dilation);
        if (num >= 0 && (num % (int)p.stride) == 0) {
            uint to = (uint)(num / (int)p.stride);
            if (to < p.t_out) acc += col[((unsigned long long)b * p.t_out + to) * cols + c * p.kernel_size + k];
        }
    }
    out[((unsigned long long)b * p.t_in + ti) * p.c_in + c] = acc;
}

extern "C" __global__ void audio_snake1d_fwd_f32(TENSA_GRID_PARAM, const float* x, const float* log_alpha, float* y, NormParams p) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.cols || r >= p.rows) return;
    float a = (p.eps > 0.0f) ? expf(fminf(fmaxf(log_alpha[c], -p.eps), p.eps)) : log_alpha[c];
    unsigned long long idx = (unsigned long long)r * p.cols + c;
    float xv = x[idx], s = sinf(a * xv);
    y[idx] = (fabsf(a) > 1e-7f) ? (xv + (s * s) / a) : xv;
}

extern "C" __global__ void audio_snake1d_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* log_alpha, const float* dy, float* dx, NormParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.cols || r >= p.rows) return;
    float a = (p.eps > 0.0f) ? expf(fminf(fmaxf(log_alpha[c], -p.eps), p.eps)) : log_alpha[c];
    unsigned long long idx = (unsigned long long)r * p.cols + c;
    float g = dy[idx] * (1.0f + sinf(2.0f * a * x[idx]));
    dx[idx] = (p.beta != 0.0f) ? fmaf(p.beta, dx[idx], g) : g;
}

extern "C" __global__ void audio_snake1d_bwd_dalpha_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* log_alpha, const float* dy, float* dlog_alpha, NormParams p
) {
    uint c = blockIdx.x, tid = threadIdx.x;
    if (c >= p.cols) return;
    float raw_u = log_alpha[c];
    bool is_log = p.eps > 0.0f;
    bool clamped = is_log && ((raw_u <= -p.eps) || (raw_u >= p.eps));
    float a = is_log ? expf(fminf(fmaxf(raw_u, -p.eps), p.eps)) : raw_u;
    float inv_a = (fabsf(a) > 1e-7f) ? (1.0f / a) : 0.0f;
    float acc = 0.0f;
    if (!clamped && fabsf(a) > 1e-7f) {
        for (uint r = tid; r < p.rows; r += 256) {
            unsigned long long idx = (unsigned long long)r * p.cols + c;
            float xv = x[idx], s = sinf(a * xv);
            float deriv = xv * sinf(2.0f * a * xv) - (s * s) * inv_a;
            if (!is_log) deriv *= inv_a;
            acc = fmaf(dy[idx], deriv, acc);
        }
    }
    __shared__ float sdata[256];
    sdata[tid] = acc; __syncthreads();
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) sdata[tid] += sdata[tid + s]; __syncthreads(); }
    if (tid == 0) dlog_alpha[c] = (p.beta != 0.0f) ? fmaf(p.beta, dlog_alpha[c], sdata[0]) : sdata[0];
}

extern "C" __global__ void audio_lsgan_f32(TENSA_GRID_PARAM, const float* logits, float* dlogits, float* elem_loss, ElemParams p) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float diff = logits[i] - p.beta;
    elem_loss[i] = diff * diff;
    dlogits[i] = 2.0f * p.param * diff;
}

extern "C" __global__ void audio_pad_last_frame_f32(TENSA_GRID_PARAM, const float* inp, float* out, EmbedDomParams p) {
    uint d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (d >= p.dim || t > p.seq_len || b >= p.batch) return;
    uint src_t = (t < p.seq_len) ? t : (p.seq_len - 1);
    out[((unsigned long long)b * (p.seq_len + 1) + t) * p.dim + d] = inp[((unsigned long long)b * p.seq_len + src_t) * p.dim + d];
}

extern "C" __global__ void audio_pad_last_frame_bwd_f32(TENSA_GRID_PARAM, const float* dout, float* dinp, EmbedDomParams p) {
    uint d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (d >= p.dim || t >= p.seq_len || b >= p.batch) return;
    unsigned long long bo = (unsigned long long)b * (p.seq_len + 1);
    float v = dout[(bo + t) * p.dim + d];
    if (t + 1 == p.seq_len) v += dout[(bo + p.seq_len) * p.dim + d];
    dinp[((unsigned long long)b * p.seq_len + t) * p.dim + d] = v;
}

extern "C" __global__ void audio_ada_mod_fwd_f32(TENSA_GRID_PARAM, const float* h, const float* ada, float* out, EmbedDomParams p) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (c >= p.dim || t >= p.seq_len || b >= p.batch) return;
    unsigned long long ab = (unsigned long long)b * (p.dim * 3), idx = ((unsigned long long)b * p.seq_len + t) * p.dim + c;
    out[idx] = fmaf(h[idx], 1.0f + ada[ab + p.dim + c], ada[ab + c]);
}

extern "C" __global__ void audio_ada_mod_bwd_f32(
    TENSA_GRID_PARAM,
    const float* h, const float* ada, const float* dout, float* dh, float* dada, EmbedDomParams p
) {
    uint c = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (c >= p.dim || b >= p.batch) return;
    unsigned long long ab = (unsigned long long)b * (p.dim * 3);
    float s1 = 1.0f + ada[ab + p.dim + c], ash = 0.0f, asc = 0.0f;
    for (uint t = tid; t < p.seq_len; t += 256) {
        unsigned long long idx = ((unsigned long long)b * p.seq_len + t) * p.dim + c;
        float dy = dout[idx]; dh[idx] = dy * s1; ash += dy; asc = fmaf(dy, h[idx], asc);
    }
    __shared__ float ssh[256], ssc[256];
    ssh[tid] = ash; ssc[tid] = asc; __syncthreads();
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) { ssh[tid] += ssh[tid + s]; ssc[tid] += ssc[tid + s]; } __syncthreads(); }
    if (tid == 0) { dada[ab + c] = ssh[0]; dada[ab + p.dim + c] = ssc[0]; }
}

extern "C" __global__ void audio_ada_gate_res_fwd_f32(
    TENSA_GRID_PARAM,
    const float* res, const float* h, const float* ada, float* out, EmbedDomParams p
) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (c >= p.dim || t >= p.seq_len || b >= p.batch) return;
    float g = tanhf(ada[(unsigned long long)b * (p.dim * 3) + p.dim * 2 + c]);
    unsigned long long idx = ((unsigned long long)b * p.seq_len + t) * p.dim + c;
    out[idx] = fmaf(h[idx], g, res[idx]);
}

extern "C" __global__ void audio_ada_gate_res_bwd_f32(
    TENSA_GRID_PARAM,
    const float* h, const float* ada, const float* dout, float* dh, float* dada, EmbedDomParams p
) {
    uint c = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (c >= p.dim || b >= p.batch) return;
    unsigned long long ab = (unsigned long long)b * (p.dim * 3);
    float th = tanhf(ada[ab + p.dim * 2 + c]), dth = 1.0f - th * th, ag = 0.0f;
    for (uint t = tid; t < p.seq_len; t += 256) {
        unsigned long long idx = ((unsigned long long)b * p.seq_len + t) * p.dim + c;
        float dy = dout[idx]; dh[idx] = dy * th; ag = fmaf(dy, h[idx], ag);
    }
    __shared__ float sg[256];
    sg[tid] = ag; __syncthreads();
    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) sg[tid] += sg[tid + s]; __syncthreads(); }
    if (tid == 0) dada[ab + p.dim * 2 + c] = sg[0] * dth;
}

extern "C" __global__ void audio_bce_logits_f32(
    TENSA_GRID_PARAM,
    const float* logits, const float* target, const float* mask, float* dlogits, float* elem_loss, ElemParams p
) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= p.n) return;
    float m = mask[i], z = logits[i], y = target[i], az = fabsf(z);
    float loss = fmaxf(z, 0.0f) - z * y + logf(1.0f + expf(-az));
    float sig = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
    elem_loss[i] = m * loss;
    dlogits[i] = m * p.param * (sig - y);
}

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

extern "C" __global__ void audio_adain1d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* gb, float* y, float* mean_out, float* rstd_out, AdaIn1dParams p
) {
    uint lane = threadIdx.x, ty = threadIdx.y, c = blockIdx.x * 32u + lane, b = blockIdx.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);
    __shared__ float sh[8][33];
    float s_sum = 0.0f;
    if (valid) {
        unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) s_sum += x[base + (unsigned long long)t * p.channels];
    }
    sh[ty][lane] = s_sum; __syncthreads();
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane]; __syncthreads();
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane]; __syncthreads();
    if (ty == 0u) sh[0][lane] += sh[1][lane]; __syncthreads();
    float mu = sh[0][lane] / float(p.t_len);
    __syncthreads();
    float v_sum = 0.0f;
    if (valid) {
        unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            float d = x[base + (unsigned long long)t * p.channels] - mu;
            v_sum = fmaf(d, d, v_sum);
        }
    }
    sh[ty][lane] = v_sum; __syncthreads();
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane]; __syncthreads();
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane]; __syncthreads();
    if (ty == 0u) sh[0][lane] += sh[1][lane]; __syncthreads();
    float rstd = rsqrtf(sh[0][lane] / float(p.t_len) + p.eps);
    if (!valid) return;
    if (ty == 0u) {
        unsigned long long bc = (unsigned long long)b * p.channels + c;
        mean_out[bc] = mu; rstd_out[bc] = rstd;
    }
    unsigned long long gb_base = (unsigned long long)b * (p.channels * 2u);
    float scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
    float shift = gb[gb_base + p.channels + c];
    unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        unsigned long long idx = base + (unsigned long long)t * p.channels;
        y[idx] = fmaf((x[idx] - mu) * rstd, scale, shift);
    }
}

extern "C" __global__ void audio_adain1d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* gb, const float* mean_in, const float* rstd_in,
    const float* dy, float* dx, float* dgb, AdaIn1dParams p
) {
    uint lane = threadIdx.x, ty = threadIdx.y, c = blockIdx.x * 32u + lane, b = blockIdx.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);
    float mu = 0.0f, rstd = 0.0f, scale = 0.0f, dg = 0.0f, db = 0.0f;
    unsigned long long gb_base = (unsigned long long)b * (p.channels * 2u);
    if (valid) {
        unsigned long long bc = (unsigned long long)b * p.channels + c;
        mu = mean_in[bc]; rstd = rstd_in[bc];
        scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
        unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            unsigned long long idx = base + (unsigned long long)t * p.channels;
            float xhat = (x[idx] - mu) * rstd, g = dy[idx];
            dg = fmaf(g, xhat, dg); db += g;
        }
    }
    __shared__ float sh_g[8][33], sh_b[8][33];
    sh_g[ty][lane] = dg; sh_b[ty][lane] = db; __syncthreads();
    if (ty < 4u) { sh_g[ty][lane] += sh_g[ty + 4u][lane]; sh_b[ty][lane] += sh_b[ty + 4u][lane]; } __syncthreads();
    if (ty < 2u) { sh_g[ty][lane] += sh_g[ty + 2u][lane]; sh_b[ty][lane] += sh_b[ty + 2u][lane]; } __syncthreads();
    if (ty == 0u) { sh_g[0][lane] += sh_g[1][lane]; sh_b[0][lane] += sh_b[1][lane]; } __syncthreads();
    if (!valid) return;
    float sum_dg = sh_g[0][lane], sum_db = sh_b[0][lane];
    if (ty == 0u) { dgb[gb_base + c] = sum_dg; dgb[gb_base + p.channels + c] = sum_db; }
    float inv_t = 1.0f / float(p.t_len), coeff = rstd * scale;
    unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        unsigned long long idx = base + (unsigned long long)t * p.channels;
        float xhat = (x[idx] - mu) * rstd;
        dx[idx] = coeff * (dy[idx] - (sum_db + xhat * sum_dg) * inv_t);
    }
}

extern "C" __global__ void audio_adain1d_leaky_relu_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* gb, float* y, float* mean_out, float* rstd_out, AdaIn1dParams p
) {
    uint lane = threadIdx.x, ty = threadIdx.y, c = blockIdx.x * 32u + lane, b = blockIdx.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);
    __shared__ float sh[8][33];
    float s_sum = 0.0f;
    if (valid) {
        unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) s_sum += x[base + (unsigned long long)t * p.channels];
    }
    sh[ty][lane] = s_sum; __syncthreads();
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane]; __syncthreads();
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane]; __syncthreads();
    if (ty == 0u) sh[0][lane] += sh[1][lane]; __syncthreads();
    float mu = sh[0][lane] / float(p.t_len);
    __syncthreads();
    float v_sum = 0.0f;
    if (valid) {
        unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            float d = x[base + (unsigned long long)t * p.channels] - mu;
            v_sum = fmaf(d, d, v_sum);
        }
    }
    sh[ty][lane] = v_sum; __syncthreads();
    if (ty < 4u) sh[ty][lane] += sh[ty + 4u][lane]; __syncthreads();
    if (ty < 2u) sh[ty][lane] += sh[ty + 2u][lane]; __syncthreads();
    if (ty == 0u) sh[0][lane] += sh[1][lane]; __syncthreads();
    float rstd = rsqrtf(sh[0][lane] / float(p.t_len) + p.eps);
    if (!valid) return;
    if (ty == 0u) {
        unsigned long long bc = (unsigned long long)b * p.channels + c;
        mean_out[bc] = mu; rstd_out[bc] = rstd;
    }
    unsigned long long gb_base = (unsigned long long)b * (p.channels * 2u);
    float scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
    float shift = gb[gb_base + p.channels + c];
    float slope = p._pad0;
    unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        unsigned long long idx = base + (unsigned long long)t * p.channels;
        float pre = fmaf((x[idx] - mu) * rstd, scale, shift);
        y[idx] = (pre >= 0.0f) ? pre : (pre * slope);
    }
}

extern "C" __global__ void audio_adain1d_leaky_relu_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x, const float* gb, const float* mean_in, const float* rstd_in,
    const float* dy, float* dx, float* dgb, AdaIn1dParams p
) {
    uint lane = threadIdx.x, ty = threadIdx.y, c = blockIdx.x * 32u + lane, b = blockIdx.y;
    if (b >= p.batch || p.t_len == 0u) return;
    bool valid = (c < p.channels);
    float mu = 0.0f, rstd = 0.0f, scale = 0.0f, shift = 0.0f, dg = 0.0f, db = 0.0f;
    float slope = p._pad0;
    unsigned long long gb_base = (unsigned long long)b * (p.channels * 2u);
    if (valid) {
        unsigned long long bc = (unsigned long long)b * p.channels + c;
        mu = mean_in[bc]; rstd = rstd_in[bc];
        scale = (p.add_one ? 1.0f : 0.0f) + gb[gb_base + c];
        shift = gb[gb_base + p.channels + c];
        unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
        for (uint t = ty; t < p.t_len; t += 8u) {
            unsigned long long idx = base + (unsigned long long)t * p.channels;
            float xhat = (x[idx] - mu) * rstd;
            float pre = fmaf(xhat, scale, shift);
            float g = dy[idx] * ((pre >= 0.0f) ? 1.0f : slope);
            dg = fmaf(g, xhat, dg); db += g;
        }
    }
    __shared__ float sh_g[8][33], sh_b[8][33];
    sh_g[ty][lane] = dg; sh_b[ty][lane] = db; __syncthreads();
    if (ty < 4u) { sh_g[ty][lane] += sh_g[ty + 4u][lane]; sh_b[ty][lane] += sh_b[ty + 4u][lane]; } __syncthreads();
    if (ty < 2u) { sh_g[ty][lane] += sh_g[ty + 2u][lane]; sh_b[ty][lane] += sh_b[ty + 2u][lane]; } __syncthreads();
    if (ty == 0u) { sh_g[0][lane] += sh_g[1][lane]; sh_b[0][lane] += sh_b[1][lane]; } __syncthreads();
    if (!valid) return;
    float sum_dg = sh_g[0][lane], sum_db = sh_b[0][lane];
    if (ty == 0u) { dgb[gb_base + c] = sum_dg; dgb[gb_base + p.channels + c] = sum_db; }
    float inv_t = 1.0f / float(p.t_len), coeff = rstd * scale;
    unsigned long long base = (unsigned long long)b * p.t_len * p.channels + c;
    for (uint t = ty; t < p.t_len; t += 8u) {
        unsigned long long idx = base + (unsigned long long)t * p.channels;
        float xhat = (x[idx] - mu) * rstd;
        float pre = fmaf(xhat, scale, shift);
        float g = dy[idx] * ((pre >= 0.0f) ? 1.0f : slope);
        dx[idx] = coeff * (g - (sum_db + xhat * sum_dg) * inv_t);
    }
}

// 12. Coalesced NCHW Chunked im2col / col2im / Bias+LeakyReLU for cuBLASLt Tensor-Core Conv2d.
// Zero NCHW<->NHWC transposes: outputs `col[batch, C_in*kh*kw, H_out*W_out]` so cuBLASLt strided
// BMM directly produces `y_nchw[batch, C_out, H_out*W_out]`.

// Grid: (ceil(H_out*W_out / 256), C_in*kh*kw, batch), Block: (256, 1, 1).
extern "C" __global__ void audio_im2col_nchw_chunk_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x_nchw,
    float* __restrict__ col,
    ImplicitConv2dParams p
) {
    const uint hw = blockIdx.x * 256u + threadIdx.x;
    const uint k = blockIdx.y + tensa_block_offset.y;
    const uint b = blockIdx.z + tensa_block_offset.z;
    const uint hw_out = p.h_out * p.w_out;
    const uint k_area = p.kh * p.kw;
    const uint k_tot = p.c_in * k_area;
    if (hw >= hw_out || k >= k_tot || b >= p.batch) return;

    // `k` is uniform across the entire threadblock -> zero per-thread `k` divisions.
    const uint ci = k / k_area;
    const uint rk = k - ci * k_area;
    const uint ky = rk / p.kw;
    const uint kx = rk - ky * p.kw;

    const uint oh = hw / p.w_out;
    const uint ow = hw - oh * p.w_out;
    const int iy = static_cast<int>(oh * p.sh + ky) - static_cast<int>(p.ph);
    const int ix = static_cast<int>(ow * p.sw + kx) - static_cast<int>(p.pw);

    float val = 0.0f;
    if (iy >= 0 && iy < static_cast<int>(p.h_in) && ix >= 0 && ix < static_cast<int>(p.w_in)) {
        const unsigned long long src =
            (((unsigned long long)b * p.c_in + ci) * p.h_in + static_cast<uint>(iy)) * p.w_in
            + static_cast<uint>(ix);
        val = __ldg(x_nchw + src);
    }
    const unsigned long long dst = ((unsigned long long)b * k_tot + k) * hw_out + hw;
    col[dst] = val;
}

// Atomic-free gather col2im: `d_col[batch, C_in*kh*kw, H_out*W_out] -> dx_nchw[batch, C_in, H_in, W_in]`.
// Grid: (ceil(H_in*W_in / 256), C_in, batch), Block: (256, 1, 1).
extern "C" __global__ void audio_col2im_nchw_chunk_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ d_col,
    float* __restrict__ dx_nchw,
    ImplicitConv2dParams p
) {
    const uint hw = blockIdx.x * 256u + threadIdx.x;
    const uint ci = blockIdx.y + tensa_block_offset.y;
    const uint b = blockIdx.z + tensa_block_offset.z;
    const uint hw_in = p.h_in * p.w_in;
    if (hw >= hw_in || ci >= p.c_in || b >= p.batch || p.sh == 0u || p.sw == 0u) return;

    const uint ih = hw / p.w_in;
    const uint iw = hw - ih * p.w_in;
    const uint hw_out = p.h_out * p.w_out;
    const uint k_area = p.kh * p.kw;
    const uint k_tot = p.c_in * k_area;
    const unsigned long long col_base =
        ((unsigned long long)b * k_tot + (unsigned long long)ci * k_area) * hw_out;

    const uint ky_start = (p.sh == 1u) ? 0u : ((ih + p.ph) % p.sh);
    int hy = (p.sh == 1u) ? static_cast<int>(ih + p.ph) : static_cast<int>((ih + p.ph) / p.sh);
    const uint kx_start = (p.sw == 1u) ? 0u : ((iw + p.pw) % p.sw);
    const int hx_init =
        (p.sw == 1u) ? static_cast<int>(iw + p.pw) : static_cast<int>((iw + p.pw) / p.sw);

    float acc = 0.0f;
    for (uint ky = ky_start; ky < p.kh; ky += p.sh, --hy) {
        if (hy < 0) break;
        if (hy >= static_cast<int>(p.h_out)) continue;
        const unsigned long long row_off = static_cast<unsigned long long>(hy) * p.w_out;
        int hx = hx_init;
        for (uint kx = kx_start; kx < p.kw; kx += p.sw, --hx) {
            if (hx < 0) break;
            if (hx >= static_cast<int>(p.w_out)) continue;
            const unsigned long long k_off =
                static_cast<unsigned long long>(ky * p.kw + kx) * hw_out;
            acc += __ldg(d_col + col_base + k_off + row_off + static_cast<uint>(hx));
        }
    }
    const unsigned long long dst = ((unsigned long long)b * p.c_in + ci) * hw_in + hw;
    dx_nchw[dst] = acc;
}

// Coalesced NCHW bias add + optional LeakyReLU activation epilogue.
// Grid: (ceil(H_out*W_out / 256), C_out, batch), Block: (256, 1, 1).
extern "C" __global__ void audio_bias_leaky_relu_nchw_chunk_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ bias,
    float* __restrict__ y_nchw,
    float* __restrict__ act_nchw,
    ImplicitConv2dParams p
) {
    const uint hw = blockIdx.x * 256u + threadIdx.x;
    const uint c = blockIdx.y + tensa_block_offset.y;
    const uint b = blockIdx.z + tensa_block_offset.z;
    const uint hw_out = p.h_out * p.w_out;
    if (hw >= hw_out || c >= p.c_out || b >= p.batch) return;

    const unsigned long long idx = ((unsigned long long)b * p.c_out + c) * hw_out + hw;
    const float val = y_nchw[idx] + __ldg(bias + c);
    y_nchw[idx] = val;
    if (p.has_act != 0u) {
        act_nchw[idx] = (val >= 0.0f) ? val : (val * p.act_slope);
    }
}

// ============================================================================
// Blackwell SM120 Audio Training Accelerators (`clade:DES-539` #4 & #5)
// 1. Multi-frame packed R2C STFT + Fused SpecMag-Bwd+STFT-Bwd + OLA Accumulate
// 2. NHWC-resident WeightNorm + float4 im2col/col2im for cuBLASLt TF32 Conv2d
// ============================================================================

struct WeightNormNhwcParams {
    uint out_c;
    uint c_in;
    uint kh;
    uint kw;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

template <uint HALF_N, uint LOG2_HALF, uint FRAMES_PER_CTA, uint THREADS_PER_FRAME>
__device__ __forceinline__ void audio_stft_fwd_mag_packed_impl(
    const float* wav, const float* win, float* spec, float* mag, StftParams p
) {
    const uint local_f = threadIdx.x / THREADS_PER_FRAME;
    const uint ltid = threadIdx.x - local_f * THREADS_PER_FRAME;
    const uint f = blockIdx.x * FRAMES_PER_CTA + local_f;
    const uint b = blockIdx.y;
    const bool active = (f < p.n_frames && b < p.batch);

    __shared__ float re_all[FRAMES_PER_CTA][HALF_N];
    __shared__ float im_all[FRAMES_PER_CTA][HALF_N];
    float* re = re_all[local_f];
    float* im = im_all[local_f];

    if (active) {
        const int start = (int)(f * p.hop) - (p.center != 0 ? (int)HALF_N : 0);
        const unsigned long long wb = (unsigned long long)b * p.wav_len;
        for (uint j = ltid; j < HALF_N; j += THREADS_PER_FRAME) {
            const uint i0 = j << 1;
            const uint i1 = i0 + 1u;
            const int p0 = start + (int)i0;
            const int p1 = start + (int)i1;
            const float s0 = (p.center != 0) ? __ldg(wav + wb + (uint)audio_reflect_index(p0, (int)p.wav_len))
                : ((p0 >= 0 && p0 < (int)p.wav_len) ? __ldg(wav + wb + (uint)p0) : 0.0f);
            const float s1 = (p.center != 0) ? __ldg(wav + wb + (uint)audio_reflect_index(p1, (int)p.wav_len))
                : ((p1 >= 0 && p1 < (int)p.wav_len) ? __ldg(wav + wb + (uint)p1) : 0.0f);
            re[j] = s0 * __ldg(win + i0);
            im[j] = s1 * __ldg(win + i1);
        }
    }
    __syncthreads();

    if (active) {
        const uint rshift = 32u - LOG2_HALF;
        for (uint i = ltid; i < HALF_N; i += THREADS_PER_FRAME) {
            const uint j = __brev(i) >> rshift;
            if (i < j) {
                const float tr = re[i]; re[i] = re[j]; re[j] = tr;
                const float ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
    }
    __syncthreads();

    if (active) {
        const uint lane = ltid & 31u;
        const uint lwarp = ltid >> 5;
        constexpr uint N_LWARPS = THREADS_PER_FRAME >> 5;
        constexpr uint TOTAL_CHUNKS = HALF_N >> 5;
        for (uint chunk = lwarp; chunk < TOTAL_CHUNKS; chunk += N_LWARPS) {
            const uint base = chunk << 5;
            float xr = re[base + lane];
            float xi = im[base + lane];
#pragma unroll
            for (uint s = 1u; s <= 5u; ++s) {
                const uint half_m = 1u << (s - 1u);
                const uint j = lane & (half_m - 1u);
                const bool is_hi = (lane & half_m) != 0u;
                const float or_ = __shfl_xor_sync(0xFFFFFFFFu, xr, half_m);
                const float oi_ = __shfl_xor_sync(0xFFFFFFFFu, xi, half_m);
                float ur = is_hi ? or_ : xr;
                float ui = is_hi ? oi_ : xi;
                float vr = is_hi ? xr : or_;
                float vi = is_hi ? xi : oi_;
                if (j != 0u) {
                    const float ang = -(6.2831853071795864769f / static_cast<float>(half_m << 1)) * static_cast<float>(j);
                    float wi, wr;
                    __sincosf(ang, &wi, &wr);
                    const float tr = fmaf(vr, wr, -vi * wi);
                    const float ti = fmaf(vr, wi, vi * wr);
                    vr = tr;
                    vi = ti;
                }
                xr = is_hi ? (ur - vr) : (ur + vr);
                xi = is_hi ? (ui - vi) : (ui + vi);
            }
            re[base + lane] = xr;
            im[base + lane] = xi;
        }
    }
    __syncthreads();

    constexpr uint HALF_HALF = HALF_N >> 1;
    for (uint s = 6u; s <= LOG2_HALF; ++s) {
        if (active) {
            const uint shift = s - 1u;
            const uint half_m = 1u << shift;
            const uint mask = half_m - 1u;
            const float theta = -(6.2831853071795864769f / static_cast<float>(half_m << 1));
            for (uint k = ltid; k < HALF_HALF; k += THREADS_PER_FRAME) {
                const uint blk = k >> shift;
                const uint j = k & mask;
                const uint u = (blk << s) + j;
                const uint v = u + half_m;
                float wi, wr;
                __sincosf(theta * static_cast<float>(j), &wi, &wr);
                const float r_v = re[v], i_v = im[v];
                const float vr = fmaf(r_v, wr, -i_v * wi);
                const float vi = fmaf(r_v, wi, i_v * wr);
                const float ur = re[u], ui = im[u];
                re[u] = ur + vr; im[u] = ui + vi;
                re[v] = ur - vr; im[v] = ui - vi;
            }
        }
        __syncthreads();
    }

    if (!active) return;
    const unsigned long long mb = ((unsigned long long)b * p.n_frames + f) * p.n_freq, sb = mb * 2;
    if (ltid == 0u) {
        const float r0 = re[0], i0 = im[0];
        const float x0 = r0 + i0;
        const float xm = r0 - i0;
        spec[sb + 0] = x0; spec[sb + 1] = 0.0f;
        mag[mb + 0] = sqrtf(fmaf(x0, x0, 1e-7f));
        spec[sb + HALF_N * 2] = xm; spec[sb + HALF_N * 2 + 1] = 0.0f;
        mag[mb + HALF_N] = sqrtf(fmaf(xm, xm, 1e-7f));
    }
    constexpr uint QTR_N = HALF_N >> 1;
    const float ang_step = -6.2831853071795864769f / static_cast<float>(HALF_N << 1);
    for (uint k = ltid + 1u; k <= QTR_N; k += THREADS_PER_FRAME) {
        const uint j = HALF_N - k;
        const float zk_r = re[k], zk_i = im[k];
        const float zj_r = re[j], zj_i = im[j];
        const float er = 0.5f * (zk_r + zj_r);
        const float ei = 0.5f * (zk_i - zj_i);
        const float or_ = 0.5f * (zk_i + zj_i);
        const float oi = -0.5f * (zk_r - zj_r);
        float wi, wr;
        __sincosf(ang_step * static_cast<float>(k), &wi, &wr);
        const float wo_r = fmaf(or_, wr, -oi * wi);
        const float wo_i = fmaf(or_, wi, oi * wr);
        const float rk = er + wo_r, ik = ei + wo_i;
        spec[sb + k * 2] = rk; spec[sb + k * 2 + 1] = ik;
        mag[mb + k] = sqrtf(fmaf(rk, rk, fmaf(ik, ik, 1e-7f)));
        if (j != k) {
            const float rj = er - wo_r, ij = wo_i - ei;
            spec[sb + j * 2] = rj; spec[sb + j * 2 + 1] = ij;
            mag[mb + j] = sqrtf(fmaf(rj, rj, fmaf(ij, ij, 1e-7f)));
        }
    }
}

extern "C" __global__ void audio_stft_fwd_mag_256_f32(
    TENSA_GRID_PARAM, const float* wav, const float* win, float* spec, float* mag, StftParams p
) { audio_stft_fwd_mag_packed_impl<128u, 7u, 4u, 64u>(wav, win, spec, mag, p); }

extern "C" __global__ void audio_stft_fwd_mag_512_f32(
    TENSA_GRID_PARAM, const float* wav, const float* win, float* spec, float* mag, StftParams p
) { audio_stft_fwd_mag_packed_impl<256u, 8u, 2u, 128u>(wav, win, spec, mag, p); }

template <uint HALF_N, uint LOG2_HALF, uint FRAMES_PER_CTA, uint THREADS_PER_FRAME>
__device__ __forceinline__ void audio_spec_mag_stft_bwd_packed_impl(
    const float* spec, const float* mag, const float* d_mag, const float* win, float* frames, StftParams p
) {
    const uint local_f = threadIdx.x / THREADS_PER_FRAME;
    const uint ltid = threadIdx.x - local_f * THREADS_PER_FRAME;
    const uint f = blockIdx.x * FRAMES_PER_CTA + local_f;
    const uint b = blockIdx.y;
    const bool active = (f < p.n_frames && b < p.batch);

    __shared__ float re_all[FRAMES_PER_CTA][HALF_N];
    __shared__ float im_all[FRAMES_PER_CTA][HALF_N];
    float* re = re_all[local_f];
    float* im = im_all[local_f];

    const unsigned long long m_base = ((unsigned long long)b * p.n_frames + f) * p.n_freq;
    const unsigned long long s_base = m_base * 2;
    const float ang_step = 6.2831853071795864769f / static_cast<float>(HALF_N << 1);
    if (active) {
        if (ltid == 0u) {
            const float sc0 = __ldg(d_mag + m_base) / fmaxf(__ldg(mag + m_base), 1e-7f);
            const float scm = __ldg(d_mag + m_base + HALF_N) / fmaxf(__ldg(mag + m_base + HALF_N), 1e-7f);
            const float d0 = __ldg(spec + s_base) * sc0;
            const float dm = __ldg(spec + s_base + HALF_N * 2) * scm;
            re[0] = d0 + dm;
            im[0] = d0 - dm;
        }
        for (uint k = ltid + 1u; k < HALF_N; k += THREADS_PER_FRAME) {
            const uint j = HALF_N - k;
            const float sck = 0.5f * __ldg(d_mag + m_base + k) / fmaxf(__ldg(mag + m_base + k), 1e-7f);
            const float scj = 0.5f * __ldg(d_mag + m_base + j) / fmaxf(__ldg(mag + m_base + j), 1e-7f);
            const float xk_r = __ldg(spec + s_base + k * 2) * sck;
            const float xk_i = __ldg(spec + s_base + k * 2 + 1) * sck;
            const float xj_r = __ldg(spec + s_base + j * 2) * scj;
            const float xj_i = __ldg(spec + s_base + j * 2 + 1) * scj;
            const float ar = xk_r + xj_r;
            const float ai = xk_i - xj_i;
            const float dr = xk_r - xj_r;
            const float di = xk_i + xj_i;
            float wi, wr;
            __sincosf(ang_step * static_cast<float>(k), &wi, &wr);
            const float br = fmaf(dr, wr, -di * wi);
            const float bi = fmaf(dr, wi, di * wr);
            re[k] = ar - bi;
            im[k] = ai + br;
        }
    }
    __syncthreads();

    if (active) {
        const uint rshift = 32u - LOG2_HALF;
        for (uint i = ltid; i < HALF_N; i += THREADS_PER_FRAME) {
            const uint j = __brev(i) >> rshift;
            if (i < j) {
                const float tr = re[i]; re[i] = re[j]; re[j] = tr;
                const float ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
    }
    __syncthreads();

    if (active) {
        const uint lane = ltid & 31u;
        const uint lwarp = ltid >> 5;
        constexpr uint N_LWARPS = THREADS_PER_FRAME >> 5;
        constexpr uint TOTAL_CHUNKS = HALF_N >> 5;
        for (uint chunk = lwarp; chunk < TOTAL_CHUNKS; chunk += N_LWARPS) {
            const uint base = chunk << 5;
            float xr = re[base + lane];
            float xi = im[base + lane];
#pragma unroll
            for (uint s = 1u; s <= 5u; ++s) {
                const uint half_m = 1u << (s - 1u);
                const uint j = lane & (half_m - 1u);
                const bool is_hi = (lane & half_m) != 0u;
                const float or_ = __shfl_xor_sync(0xFFFFFFFFu, xr, half_m);
                const float oi_ = __shfl_xor_sync(0xFFFFFFFFu, xi, half_m);
                float ur = is_hi ? or_ : xr;
                float ui = is_hi ? oi_ : xi;
                float vr = is_hi ? xr : or_;
                float vi = is_hi ? xi : oi_;
                if (j != 0u) {
                    const float ang = (6.2831853071795864769f / static_cast<float>(half_m << 1)) * static_cast<float>(j);
                    float wi, wr;
                    __sincosf(ang, &wi, &wr);
                    const float tr = fmaf(vr, wr, -vi * wi);
                    const float ti = fmaf(vr, wi, vi * wr);
                    vr = tr;
                    vi = ti;
                }
                xr = is_hi ? (ur - vr) : (ur + vr);
                xi = is_hi ? (ui - vi) : (ui + vi);
            }
            re[base + lane] = xr;
            im[base + lane] = xi;
        }
    }
    __syncthreads();

    constexpr uint HALF_HALF = HALF_N >> 1;
    for (uint s = 6u; s <= LOG2_HALF; ++s) {
        if (active) {
            const uint shift = s - 1u;
            const uint half_m = 1u << shift;
            const uint mask = half_m - 1u;
            const float theta = (6.2831853071795864769f / static_cast<float>(half_m << 1));
            for (uint k = ltid; k < HALF_HALF; k += THREADS_PER_FRAME) {
                const uint blk = k >> shift;
                const uint j = k & mask;
                const uint u = (blk << s) + j;
                const uint v = u + half_m;
                float wi, wr;
                __sincosf(theta * static_cast<float>(j), &wi, &wr);
                const float r_v = re[v], i_v = im[v];
                const float vr = fmaf(r_v, wr, -i_v * wi);
                const float vi = fmaf(r_v, wi, i_v * wr);
                const float ur = re[u], ui = im[u];
                re[u] = ur + vr; im[u] = ui + vi;
                re[v] = ur - vr; im[v] = ui - vi;
            }
        }
        __syncthreads();
    }

    if (!active) return;
    const unsigned long long f_base = ((unsigned long long)b * p.n_frames + f) * p.n_fft;
    for (uint j = ltid; j < HALF_N; j += THREADS_PER_FRAME) {
        const uint i0 = j << 1;
        frames[f_base + i0] = re[j] * __ldg(win + i0);
        frames[f_base + i0 + 1u] = im[j] * __ldg(win + i0 + 1u);
    }
}

extern "C" __global__ void audio_spec_mag_stft_bwd_frames_256_f32(
    TENSA_GRID_PARAM,
    const float* spec, const float* mag, const float* d_mag, const float* win, float* frames, StftParams p
) { audio_spec_mag_stft_bwd_packed_impl<128u, 7u, 4u, 64u>(spec, mag, d_mag, win, frames, p); }

extern "C" __global__ void audio_spec_mag_stft_bwd_frames_512_f32(
    TENSA_GRID_PARAM,
    const float* spec, const float* mag, const float* d_mag, const float* win, float* frames, StftParams p
) { audio_spec_mag_stft_bwd_packed_impl<256u, 8u, 2u, 128u>(spec, mag, d_mag, win, frames, p); }

extern "C" __global__ void audio_spec_mag_stft_bwd_frames_f32(
    TENSA_GRID_PARAM,
    const float* spec, const float* mag, const float* d_mag, const float* win, float* frames, StftParams p
) {
    const uint f = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    if (f >= p.n_frames || b >= p.batch) return;
    __shared__ float re[1024], im[1024];
    const unsigned long long m_base = ((unsigned long long)b * p.n_frames + f) * p.n_freq;
    const unsigned long long s_base = m_base * 2;
    const uint half_n = p.n_fft >> 1;
    const float ang_step = 6.2831853071795864769f / (float)p.n_fft;
    if (tid == 0u) {
        const float sc0 = __ldg(d_mag + m_base) / fmaxf(__ldg(mag + m_base), 1e-7f);
        const float scm = __ldg(d_mag + m_base + half_n) / fmaxf(__ldg(mag + m_base + half_n), 1e-7f);
        const float d0 = __ldg(spec + s_base) * sc0;
        const float dm = __ldg(spec + s_base + half_n * 2) * scm;
        re[0] = d0 + dm;
        im[0] = d0 - dm;
    }
    for (uint k = tid + 1u; k < half_n; k += 256) {
        const uint j = half_n - k;
        const float sck = 0.5f * __ldg(d_mag + m_base + k) / fmaxf(__ldg(mag + m_base + k), 1e-7f);
        const float scj = 0.5f * __ldg(d_mag + m_base + j) / fmaxf(__ldg(mag + m_base + j), 1e-7f);
        const float xk_r = __ldg(spec + s_base + k * 2) * sck;
        const float xk_i = __ldg(spec + s_base + k * 2 + 1) * sck;
        const float xj_r = __ldg(spec + s_base + j * 2) * scj;
        const float xj_i = __ldg(spec + s_base + j * 2 + 1) * scj;
        const float ar = xk_r + xj_r;
        const float ai = xk_i - xj_i;
        const float dr = xk_r - xj_r;
        const float di = xk_i + xj_i;
        float wi, wr;
        __sincosf(ang_step * (float)k, &wi, &wr);
        const float br = fmaf(dr, wr, -di * wi);
        const float bi = fmaf(dr, wi, di * wr);
        re[k] = ar - bi;
        im[k] = ai + br;
    }
    __syncthreads();
    audio_tg_fft_inplace(re, im, half_n, p.log2_n - 1u, tid, 256, 1.0f);
    const unsigned long long f_base = ((unsigned long long)b * p.n_frames + f) * p.n_fft;
    for (uint j = tid; j < half_n; j += 256) {
        const uint i0 = j << 1;
        frames[f_base + i0] = re[j] * __ldg(win + i0);
        frames[f_base + i0 + 1u] = im[j] * __ldg(win + i0 + 1u);
    }
}

extern "C" __global__ void audio_ola_reflect_gather_add_f32(
    TENSA_GRID_PARAM, const float* frames, float* d_wav, StftParams p
) {
    const uint n = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (n >= p.wav_len || b >= p.batch) return;
    const int pad = (p.center != 0) ? (int)(p.n_fft / 2) : 0, L = (int)p.wav_len;
    int cands[3]; int nc = 1; cands[0] = (int)n;
    if (p.center != 0 && (int)n > 0 && (int)n <= pad) cands[nc++] = -(int)n;
    if (p.center != 0 && (int)n < L - 1 && (L - 1 - (int)n) <= pad) cands[nc++] = 2 * L - 2 - (int)n;
    float acc = 0.0f;
    const unsigned long long b_base = (unsigned long long)b * p.n_frames * p.n_fft;
    for (int ci = 0; ci < nc; ++ci) {
        const int p_sh = cands[ci] + pad;
        const int f_lo = (p_sh >= (int)p.n_fft) ? ((p_sh - (int)p.n_fft) / (int)p.hop + 1) : 0;
        const int f_hi = min((int)p.n_frames - 1, p_sh / (int)p.hop);
        for (int f = f_lo; f <= f_hi; ++f) {
            const int off = p_sh - f * (int)p.hop;
            if (off >= 0 && off < (int)p.n_fft) acc += __ldg(frames + b_base + (unsigned long long)f * p.n_fft + (uint)off);
        }
    }
    d_wav[(unsigned long long)b * p.wav_len + n] += acc;
}

extern "C" __global__ void audio_weight_norm_fwd_nhwc_f32(
    TENSA_GRID_PARAM, const float* v, const float* g, float* w_nhwc, WeightNormNhwcParams p
) {
    const uint o = blockIdx.x;
    if (o >= p.out_c) return;
    const uint tid = threadIdx.x;
    const uint khw = p.kh * p.kw;
    const uint fan_in = p.c_in * khw;
    const unsigned long long base = (unsigned long long)o * fan_in;
    float acc = 0.0f;
    for (uint i = tid; i < fan_in; i += 128) {
        const float x = __ldg(v + base + i);
        acc = fmaf(x, x, acc);
    }
    acc = audio_warp_sum(acc);
    __shared__ float s_w[4];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = acc;
    __syncthreads();
    const float norm = sqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3] + p.eps);
    const float scale = __ldg(g + o) / norm;
    for (uint i = tid; i < fan_in; i += 128) {
        const uint c = i / khw;
        const uint ks = i - c * khw;
        w_nhwc[base + ks * p.c_in + c] = __ldg(v + base + i) * scale;
    }
}

extern "C" __global__ void audio_weight_norm_bwd_nhwc_f32(
    TENSA_GRID_PARAM,
    const float* v, const float* g, const float* dw_nhwc, float* dv, float* dg, WeightNormNhwcParams p
) {
    const uint o = blockIdx.x;
    if (o >= p.out_c) return;
    const uint tid = threadIdx.x;
    const uint khw = p.kh * p.kw;
    const uint fan_in = p.c_in * khw;
    const unsigned long long base = (unsigned long long)o * fan_in;
    float n2 = 0.0f, dot_vdw = 0.0f;
    for (uint i = tid; i < fan_in; i += 128) {
        const uint c = i / khw;
        const uint ks = i - c * khw;
        const float xv = __ldg(v + base + i);
        const float dw = __ldg(dw_nhwc + base + ks * p.c_in + c);
        n2 = fmaf(xv, xv, n2);
        dot_vdw = fmaf(xv, dw, dot_vdw);
    }
    n2 = audio_warp_sum(n2);
    dot_vdw = audio_warp_sum(dot_vdw);
    __shared__ float sn[4], sd[4];
    if ((tid & 31u) == 0u) { sn[tid >> 5] = n2; sd[tid >> 5] = dot_vdw; }
    __syncthreads();
    const float norm_sq = sn[0] + sn[1] + sn[2] + sn[3] + p.eps;
    const float dot_tot = sd[0] + sd[1] + sd[2] + sd[3];
    const float inv_norm = rsqrtf(norm_sq);
    const float go = __ldg(g + o);
    const float coef_v = (go * dot_tot) * (inv_norm / norm_sq);
    const float coef_dw = go * inv_norm;
    if (tid == 0u) dg[o] = dot_tot * inv_norm;
    for (uint i = tid; i < fan_in; i += 128) {
        const uint c = i / khw;
        const uint ks = i - c * khw;
        const float xv = __ldg(v + base + i);
        const float dw = __ldg(dw_nhwc + base + ks * p.c_in + c);
        dv[base + i] = fmaf(dw, coef_dw, -xv * coef_v);
    }
}

extern "C" __global__ void audio_im2col_2d_nhwc_f32(
    TENSA_GRID_PARAM, const float* x_nhwc, float* col, Im2Col2dParams p
) {
    const uint khw = p.kh * p.kw;
    const uint fan_in = khw * p.c_in;
    const uint m_tot = p.batch * p.h_out * p.w_out;
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((p.c_in & 3u) == 0u) {
        const uint fan4 = fan_in >> 2;
        const uint c4 = p.c_in >> 2;
        const unsigned long long total4 = (unsigned long long)m_tot * fan4;
        if ((unsigned long long)idx >= total4) return;
        const uint m = idx / fan4;
        const uint k4 = idx - m * fan4;
        const uint ks = k4 / c4;
        const uint ch4 = k4 - ks * c4;
        const uint r = ks / p.kw;
        const uint s = ks - r * p.kw;
        const uint hw_out = p.h_out * p.w_out;
        const uint b = m / hw_out;
        const uint rem = m - b * hw_out;
        const uint ho = rem / p.w_out;
        const uint wo = rem - ho * p.w_out;
        const int hi = (int)(ho * p.sh + r) - (int)p.ph;
        const int wi = (int)(wo * p.sw + s) - (int)p.pw;
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (hi >= 0 && hi < (int)p.h_in && wi >= 0 && wi < (int)p.w_in) {
            const unsigned long long x_off = ((((unsigned long long)b * p.h_in + (uint)hi) * p.w_in + (uint)wi) * c4 + ch4);
            val = __ldg(reinterpret_cast<const float4*>(x_nhwc) + x_off);
        }
        reinterpret_cast<float4*>(col)[idx] = val;
        return;
    }
    const unsigned long long total = (unsigned long long)m_tot * fan_in;
    if ((unsigned long long)idx >= total) return;
    const uint m = idx / fan_in;
    const uint k = idx - m * fan_in;
    const uint ks = k / p.c_in;
    const uint c = k - ks * p.c_in;
    const uint r = ks / p.kw;
    const uint s = ks - r * p.kw;
    const uint hw_out = p.h_out * p.w_out;
    const uint b = m / hw_out;
    const uint rem = m - b * hw_out;
    const uint ho = rem / p.w_out;
    const uint wo = rem - ho * p.w_out;
    const int hi = (int)(ho * p.sh + r) - (int)p.ph;
    const int wi = (int)(wo * p.sw + s) - (int)p.pw;
    float val = 0.0f;
    if (hi >= 0 && hi < (int)p.h_in && wi >= 0 && wi < (int)p.w_in) {
        const unsigned long long x_off = ((((unsigned long long)b * p.h_in + (uint)hi) * p.w_in + (uint)wi) * p.c_in + c);
        val = __ldg(x_nhwc + x_off);
    }
    col[idx] = val;
}

extern "C" __global__ void audio_col2im_2d_nhwc_f32(
    TENSA_GRID_PARAM, const float* d_col, float* dx_nhwc, Im2Col2dParams p
) {
    const uint khw = p.kh * p.kw;
    const uint fan_in = khw * p.c_in;
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint hw_in = p.h_in * p.w_in;
    const uint hw_out = p.h_out * p.w_out;
    if ((p.c_in & 3u) == 0u) {
        const uint c4 = p.c_in >> 2;
        const uint fan4 = fan_in >> 2;
        const unsigned long long total4 = (unsigned long long)p.batch * hw_in * c4;
        if ((unsigned long long)idx >= total4) return;
        const uint pix = idx / c4;
        const uint ch4 = idx - pix * c4;
        const uint b = pix / hw_in;
        const uint rem = pix - b * hw_in;
        const uint hi = rem / p.w_in;
        const uint wi = rem - hi * p.w_in;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* col4 = reinterpret_cast<const float4*>(d_col);
        for (uint r = 0u; r < p.kh; ++r) {
            const int num_h = (int)(hi + p.ph) - (int)r;
            if (num_h < 0 || (num_h % (int)p.sh) != 0) continue;
            const uint ho = (uint)(num_h / (int)p.sh);
            if (ho >= p.h_out) continue;
            for (uint s = 0u; s < p.kw; ++s) {
                const int num_w = (int)(wi + p.pw) - (int)s;
                if (num_w < 0 || (num_w % (int)p.sw) != 0) continue;
                const uint wo = (uint)(num_w / (int)p.sw);
                if (wo >= p.w_out) continue;
                const unsigned long long m = ((unsigned long long)b * hw_out + ho * p.w_out + wo);
                const unsigned long long k4 = (unsigned long long)(r * p.kw + s) * c4 + ch4;
                const float4 v = __ldg(col4 + m * fan4 + k4);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
        }
        reinterpret_cast<float4*>(dx_nhwc)[idx] = acc;
        return;
    }
    const unsigned long long total = (unsigned long long)p.batch * hw_in * p.c_in;
    if ((unsigned long long)idx >= total) return;
    const uint pix = idx / p.c_in;
    const uint c = idx - pix * p.c_in;
    const uint b = pix / hw_in;
    const uint rem = pix - b * hw_in;
    const uint hi = rem / p.w_in;
    const uint wi = rem - hi * p.w_in;
    float acc = 0.0f;
    for (uint r = 0u; r < p.kh; ++r) {
        const int num_h = (int)(hi + p.ph) - (int)r;
        if (num_h < 0 || (num_h % (int)p.sh) != 0) continue;
        const uint ho = (uint)(num_h / (int)p.sh);
        if (ho >= p.h_out) continue;
        for (uint s = 0u; s < p.kw; ++s) {
            const int num_w = (int)(wi + p.pw) - (int)s;
            if (num_w < 0 || (num_w % (int)p.sw) != 0) continue;
            const uint wo = (uint)(num_w / (int)p.sw);
            if (wo >= p.w_out) continue;
            const unsigned long long m = ((unsigned long long)b * hw_out + ho * p.w_out + wo);
            const unsigned long long k = (unsigned long long)(r * p.kw + s) * p.c_in + c;
            acc += __ldg(d_col + m * fan_in + k);
        }
    }
    dx_nhwc[idx] = acc;
}
