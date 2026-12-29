// Shared NVIDIA CUDA prelude for all Tensa model kernels (`clade:RFC-109`).
//
// Matches the exact `tensa-cuda::CommandBatch` launch ABI: every kernel starts with
// `TENSA_GRID_PARAM` (two `uint3` parameters: `tensa_threads_per_grid` and
// `tensa_block_offset`), followed by `[[buffer(i)]]` pointers and inline `set_bytes` scalars in
// exact index order.
//
// Provides:
// - IEEE-faithful BF16/FP16 storage & conversion helpers (`bf16_t`, `bfloat`, `half`)
// - Warp-level collectives (`simd_sum`, `simd_max`, `simd_min`, `simd_shuffle*`)
// - Grid/block position helpers compatible with `tensa-cuda` grid splitting (>65535 y/z)
// - Ampere/Hopper/Blackwell (SM80+) BF16 Tensor Core PTX `mma.sync.aligned.m16n8k16`
#ifndef TENSA_COMMON_CUH
#define TENSA_COMMON_CUH

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef unsigned long long ulong;
typedef ushort bf16_t;

#define TENSA_GRID_PARAM const uint3 tensa_threads_per_grid, const uint3 tensa_block_offset
#define TENSA_KERNEL extern "C" __global__ void
#define TENSA_KERNEL_BOUNDS(MAX_THREADS, MIN_BLOCKS) \
    extern "C" __global__ __launch_bounds__(MAX_THREADS, MIN_BLOCKS) void

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// ---------------------------------------------------------------------------
// BF16 / FP16 storage & conversion helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32(ushort bits) {
    return __uint_as_float(static_cast<uint>(bits) << 16);
}

// Round-to-nearest-even, NaN-preserving (matches Metal bfloat conversion).
__device__ __forceinline__ ushort f32_to_bf16(float f) {
    uint u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<ushort>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<ushort>(u >> 16);
}

__device__ __forceinline__ float f16_to_f32(ushort bits) {
    float f;
    asm("{ .reg .b16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "h"(bits));
    return f;
}

__device__ __forceinline__ ushort f32_to_f16(float f) {
    ushort bits;
    asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(bits) : "f"(f));
    return bits;
}

struct bfloat {
    ushort bits;
    bfloat() = default;
    __device__ __forceinline__ bfloat(float f) : bits(f32_to_bf16(f)) {}
    __device__ __forceinline__ operator float() const { return bf16_to_f32(bits); }
};

struct half {
    ushort bits;
    half() = default;
    __device__ __forceinline__ half(float f) : bits(f32_to_f16(f)) {}
    __device__ __forceinline__ operator float() const { return f16_to_f32(bits); }
};

__device__ __forceinline__ float4 bf16x4_to_f32x4(const ushort* p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        bf16_to_f32(static_cast<ushort>(raw.x & 0xffffu)),
        bf16_to_f32(static_cast<ushort>(raw.x >> 16)),
        bf16_to_f32(static_cast<ushort>(raw.y & 0xffffu)),
        bf16_to_f32(static_cast<ushort>(raw.y >> 16))
    );
}

__device__ __forceinline__ float tensa_dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float tensa_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float tensa_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + expf(-x))) : 0.0f;
}

__device__ __forceinline__ float tensa_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float tensa_gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ float tensa_gelu_tanh_f32(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float tensa_quick_gelu_f32(float x) {
    return x * tensa_sigmoid_f32(1.702f * x);
}

// ---------------------------------------------------------------------------
// Thread / block position helpers matching tensa-cuda::CommandBatch ABI
// ---------------------------------------------------------------------------

namespace tensa_detail {
__device__ __forceinline__ uint3 block_position(const uint3 offset) {
    return make_uint3(offset.x + blockIdx.x, offset.y + blockIdx.y, offset.z + blockIdx.z);
}
__device__ __forceinline__ uint3 grid_position(const uint3 offset) {
    const uint3 b = block_position(offset);
    return make_uint3(
        b.x * blockDim.x + threadIdx.x,
        b.y * blockDim.y + threadIdx.y,
        b.z * blockDim.z + threadIdx.z
    );
}
__device__ __forceinline__ bool in_grid(const uint3 offset, const uint3 threads) {
    const uint3 p = grid_position(offset);
    return p.x < threads.x && p.y < threads.y && p.z < threads.z;
}
}  // namespace tensa_detail

#define thread_position_in_grid() tensa_detail::grid_position(tensa_block_offset)
#define threadgroup_position_in_grid() tensa_detail::block_position(tensa_block_offset)
#define threads_per_grid() (tensa_threads_per_grid)
#define tensa_in_grid() tensa_detail::in_grid(tensa_block_offset, tensa_threads_per_grid)

__device__ __forceinline__ uint3 thread_position_in_threadgroup() {
    return make_uint3(threadIdx.x, threadIdx.y, threadIdx.z);
}
__device__ __forceinline__ uint3 threads_per_threadgroup() {
    return make_uint3(blockDim.x, blockDim.y, blockDim.z);
}
__device__ __forceinline__ uint thread_index_in_threadgroup() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}
__device__ __forceinline__ uint thread_index_in_simdgroup() {
    return thread_index_in_threadgroup() & 31u;
}
__device__ __forceinline__ uint simdgroup_index_in_threadgroup() {
    return thread_index_in_threadgroup() >> 5;
}
__device__ __forceinline__ uint simdgroups_per_threadgroup() {
    return (blockDim.x * blockDim.y * blockDim.z + 31u) >> 5;
}

#define threadgroup_barrier_all() __syncthreads()
#define simdgroup_barrier_all() __syncwarp()

// ---------------------------------------------------------------------------
// Warp-level collectives (Metal simd_* equivalents)
// ---------------------------------------------------------------------------

#define TENSA_FULL_MASK 0xffffffffu

template <typename T>
__device__ __forceinline__ T simd_shuffle(T v, uint lane) {
    return __shfl_sync(TENSA_FULL_MASK, v, static_cast<int>(lane));
}
template <typename T>
__device__ __forceinline__ T simd_broadcast(T v, uint lane) {
    return __shfl_sync(TENSA_FULL_MASK, v, static_cast<int>(lane));
}
template <typename T>
__device__ __forceinline__ T simd_broadcast_first(T v) {
    return __shfl_sync(TENSA_FULL_MASK, v, 0);
}
template <typename T>
__device__ __forceinline__ T simd_shuffle_xor(T v, uint mask) {
    return __shfl_xor_sync(TENSA_FULL_MASK, v, static_cast<int>(mask));
}
template <typename T>
__device__ __forceinline__ T simd_shuffle_down(T v, uint delta) {
    return __shfl_down_sync(TENSA_FULL_MASK, v, delta);
}
template <typename T>
__device__ __forceinline__ T simd_shuffle_up(T v, uint delta) {
    return __shfl_up_sync(TENSA_FULL_MASK, v, delta);
}
template <typename T>
__device__ __forceinline__ T simd_sum(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(TENSA_FULL_MASK, v, o);
    }
    return v;
}
template <typename T>
__device__ __forceinline__ T simd_max(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const T other = __shfl_xor_sync(TENSA_FULL_MASK, v, o);
        v = other > v ? other : v;
    }
    return v;
}
__device__ __forceinline__ float simd_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(TENSA_FULL_MASK, v, o);
        v = fmaxf(v, other);
    }
    return v;
}
template <typename T>
__device__ __forceinline__ T simd_min(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const T other = __shfl_xor_sync(TENSA_FULL_MASK, v, o);
        v = other < v ? other : v;
    }
    return v;
}
__device__ __forceinline__ float simd_min_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(TENSA_FULL_MASK, v, o);
        v = fminf(v, other);
    }
    return v;
}

// ---------------------------------------------------------------------------
// SM75+ Tensor Core MMA helpers:
// - SM80+ (Ampere/Ada/Hopper/Blackwell): native BF16 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
// - SM75 (Turing T4): clamped FP16 in SMEM + 2x native `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`
//   (65 TFLOPS FP16 Tensor Core, exact 10-bit mantissa >= BF16's 7-bit mantissa, FP32 accumulation).
// Computes D[16, 8] = A[16, 16] @ B[8, 16]^T + C[16, 8] where A is row-major and B is row-major
// [8, 16] (i.e. col-major [16, 8]).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint tensa_pack_bf16x2(ushort lo, ushort hi) {
    return static_cast<uint>(lo) | (static_cast<uint>(hi) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ ushort tensa_bf16_to_tc_smem(bf16_t bits) {
#if __CUDA_ARCH__ >= 800
    return bits;
#else
    float f = bf16_to_f32(bits);
    f = fminf(fmaxf(f, -65504.0f), 65504.0f);
    return f32_to_f16(f);
#endif
}

__device__ __forceinline__ ushort tensa_f32_to_tc_smem(float f) {
#if __CUDA_ARCH__ >= 800
    return f32_to_bf16(f);
#else
    f = fminf(fmaxf(f, -65504.0f), 65504.0f);
    return f32_to_f16(f);
#endif
}

#if __CUDA_ARCH__ < 800
// Block-level exact power-of-2 exponent scaler for SM75 FP16 Tensor Core GEMMs/attention:
// shifts small gradients into FP16 normal range (~[2^0, 2^10]) with zero mantissa rounding error.
__device__ __forceinline__ void tensa_sm75_pow2_scale(
    float tile_max,
    float& scale,
    float& inv_scale
) {
    if (tile_max <= 0.0f || !isfinite(tile_max)) {
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    int exp_v = static_cast<int>((__float_as_uint(tile_max) >> 23) & 0xffu) - 127;
    int shift = 6 - exp_v;
    shift = max(-60, min(60, shift));
    scale = __uint_as_float(static_cast<uint>(shift + 127) << 23);
    inv_scale = __uint_as_float(static_cast<uint>((-shift) + 127) << 23);
}

// 4-warp (128-thread) CTA max reduction using a 4-float shared scratch array.
__device__ __forceinline__ float tensa_sm75_block_max4(
    float local_max,
    uint warp_id,
    uint lane,
    float* s_wmax
) {
    float wm = simd_max(local_max);
    if (lane == 0u) s_wmax[warp_id] = wm;
    __syncthreads();
    return fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
}
#endif

__device__ __forceinline__ void tensa_mma_m16n8k16_tc(
    float (&d)[4],
    const uint (&a)[4],
    const uint (&b)[2],
    const float (&c)[4]
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#else
    float tmp[4];
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%7, %8, %9, %10};\n"
        : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[2]), "r"(a[3]),
          "r"(b[1]),
          "f"(tmp[0]), "f"(tmp[1]), "f"(tmp[2]), "f"(tmp[3])
    );
#endif
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Hardware round-to-nearest-even float -> TF32 and TF32 Tensor Core MMA (SM80+).
__device__ __forceinline__ unsigned int tensa_f32_to_tf32(float x) {
    unsigned int r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void tensa_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Hardware round-to-nearest-even float2 -> packed bf16x2 (SM80+ single instruction).
__device__ __forceinline__ uint tensa_f32x2_to_bf16x2(float lo, float hi) {
    uint out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ void tensa_mma_m16n8k16_bf16(
    float (&d)[4],
    const uint (&a)[4],
    const uint (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void tensa_mma_m16n8k16_f16(
    float (&d)[4],
    const uint (&a)[4],
    const uint (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ uint tensa_smem_addr(const void* ptr) {
    return static_cast<uint>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void tensa_ldmatrix_x4(
    uint (&r)[4],
    const void* smem_ptr
) {
    uint addr = tensa_smem_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void tensa_ldmatrix_x2(
    uint (&r)[2],
    const void* smem_ptr
) {
    uint addr = tensa_smem_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(addr)
    );
}

__device__ __forceinline__ void tensa_ldmatrix_x2_trans(
    uint (&r)[2],
    const void* smem_ptr
) {
    uint addr = tensa_smem_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(addr)
    );
}

__device__ __forceinline__ void tensa_ldmatrix_x4_trans(
    uint (&r)[4],
    const void* smem_ptr
) {
    uint addr = tensa_smem_addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void tensa_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint addr = tensa_smem_addr(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void tensa_cp_async_16_z(
    void* smem_ptr,
    const void* gmem_ptr,
    bool pred
) {
    uint addr = tensa_smem_addr(smem_ptr);
    uint src_size = pred ? 16u : 0u;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(addr), "l"(gmem_ptr), "r"(src_size)
        : "memory"
    );
}

__device__ __forceinline__ void tensa_cp_async_8_z(
    void* smem_ptr,
    const void* gmem_ptr,
    bool pred
) {
    uint addr = tensa_smem_addr(smem_ptr);
    uint src_size = pred ? 8u : 0u;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :
        : "r"(addr), "l"(gmem_ptr), "r"(src_size)
        : "memory"
    );
}

__device__ __forceinline__ void tensa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tensa_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void tensa_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(TENSA_CUDA_SM90A)
// ---------------------------------------------------------------------------
// Hopper SM90a Warpgroup Asynchronous Tensor Core MMA (`wgmma.mma_async`).
// ---------------------------------------------------------------------------

// Encodes a 64-bit Hopper GMMA shared-memory matrix descriptor:
//   swizzle_mode: 0 = NONE, 1 = SWIZZLE_128B, 2 = SWIZZLE_64B, 3 = SWIZZLE_32B.
__device__ __forceinline__ ulong tensa_wgmma_desc(
    const void* smem_ptr,
    uint lbo_bytes,
    uint sbo_bytes,
    uint swizzle_mode
) {
    const ulong addr = static_cast<ulong>((tensa_smem_addr(smem_ptr) & 0x3ffffu) >> 4);
    const ulong lbo = static_cast<ulong>((lbo_bytes & 0x3ffffu) >> 4);
    const ulong sbo = static_cast<ulong>((sbo_bytes & 0x3ffffu) >> 4);
    return addr | (lbo << 16) | (sbo << 32) | (static_cast<ulong>(swizzle_mode & 3u) << 62);
}

__device__ __forceinline__ void tensa_wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tensa_wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tensa_wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// Warpgroup (128-thread) RS-mode BF16 WGMMA: D[64, 64] += A_reg[64, 16] @ B_smem(desc_b).
// TRANS_B = 0 for K-major B[64, 16], TRANS_B = 1 for MN-major B[16, 64].
// Accumulator layout `d[nt][0..3]` matches `mma.sync.m16n8k16` identically across the 4 warps.
template <int TRANS_B>
__device__ __forceinline__ void tensa_wgmma_m64n64k16_rs_bf16(
    float (&d)[8][4],
    const uint (&a)[4],
    ulong desc_b
) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, 1, 1, 1, %37;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b), "n"(TRANS_B)
        : "memory"
    );
}

// Warpgroup (128-thread) RS-mode BF16 WGMMA: D[64, 32] += A_reg[64, 16] @ B_smem(desc_b).
template <int TRANS_B>
__device__ __forceinline__ void tensa_wgmma_m64n32k16_rs_bf16(
    float (&d)[4][4],
    const uint (&a)[4],
    ulong desc_b
) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15}, "
        "{%16, %17, %18, %19}, %20, 1, 1, 1, %21;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b), "n"(TRANS_B)
        : "memory"
    );
}
#endif

__device__ __forceinline__ void tensa_red_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// ---------------------------------------------------------------------------
// Blackwell SM120a Native Hardware Block-Scaled FP4 (NVFP4 [1, 16]) Tensor Core
// MMA (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`)
// and hardware E2M1 / UE4M3 quantization primitives.
// ---------------------------------------------------------------------------

// Packs 8 FP32 values into 1 uint32_t (8 E2M1 nibbles: f0 in bits 0..3 .. f7 in bits 28..31)
// using 4 single-cycle Blackwell `cvt.rn.satfinite.e2m1x2.f32` instructions.
__device__ __forceinline__ uint tensa_f32x8_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    uint bits;
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(bits)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3),
          "f"(f4), "f"(f5), "f"(f6), "f"(f7)
    );
    return bits;
}

// Converts non-negative FP32 scalar to unsigned E4M3 (`UE4M3`, saturating at 448.0).
__device__ __forceinline__ uchar tensa_f32_to_ue4m3(float s) {
    ushort tmp;
    float zero = 0.0f;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(tmp) : "f"(zero), "f"(s));
    return static_cast<uchar>(tmp & 0xFFu);
}

// Decodes a single UE4M3 scale byte back to FP32 via SM89+/SM120 hardware `cvt.rn.f16x2.e4m3x2`.
__device__ __forceinline__ float tensa_ue4m3_to_f32(uchar b) {
    uint h01;
    ushort in_u16 = static_cast<ushort>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(in_u16));
    float out;
    ushort h0 = static_cast<ushort>(h01 & 0xFFFFu);
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h0));
    return out;
}

__device__ __forceinline__ void tensa_quant_f32x16_to_nvfp4(
    const float x[16],
    float inv_input_scale,
    uint& out_pk0,
    uint& out_pk1,
    uchar& out_sf
) {
    const float amax0 = fmaxf(
        fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
        fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7])))
    );
    const float amax1 = fmaxf(
        fmaxf(fmaxf(fabsf(x[8]), fabsf(x[9])), fmaxf(fabsf(x[10]), fabsf(x[11]))),
        fmaxf(fmaxf(fabsf(x[12]), fabsf(x[13])), fmaxf(fabsf(x[14]), fabsf(x[15])))
    );
    const float raw_sf = fminf(fmaxf(amax0, amax1) * (1.0f / 6.0f) * inv_input_scale, 448.0f);
    const uchar sf_byte = tensa_f32_to_ue4m3(raw_sf);
    const float sf_q = tensa_ue4m3_to_f32(sf_byte);
    const float inv_q = (sf_q > 0.0f) ? (inv_input_scale / sf_q) : 0.0f;
    out_pk0 = tensa_f32x8_to_e2m1x8(
        x[0] * inv_q, x[1] * inv_q, x[2] * inv_q, x[3] * inv_q,
        x[4] * inv_q, x[5] * inv_q, x[6] * inv_q, x[7] * inv_q
    );
    out_pk1 = tensa_f32x8_to_e2m1x8(
        x[8] * inv_q, x[9] * inv_q, x[10] * inv_q, x[11] * inv_q,
        x[12] * inv_q, x[13] * inv_q, x[14] * inv_q, x[15] * inv_q
    );
    out_sf = sf_byte;
}

// Quantizes 16 contiguous global-memory BF16 activations into 8 bytes (2 x uint32_t) of packed
// E2M1 + 1 UE4M3 block scale using `inv_input_scale = 1.0f / input_scale`.
__device__ __forceinline__ void tensa_quant_bf16x16_to_nvfp4(
    const bf16_t* src,
    float inv_input_scale,
    uint& out_pk0,
    uint& out_pk1,
    uchar& out_sf
) {
    float x[16];
    if ((reinterpret_cast<size_t>(src) & 15u) == 0u) {
        const uint4* p4 = reinterpret_cast<const uint4*>(src);
        const uint4 v0 = __ldg(p4);
        const uint4 v1 = __ldg(p4 + 1u);
        x[ 0] = bf16_to_f32(v0.x & 0xFFFFu); x[ 1] = bf16_to_f32(v0.x >> 16);
        x[ 2] = bf16_to_f32(v0.y & 0xFFFFu); x[ 3] = bf16_to_f32(v0.y >> 16);
        x[ 4] = bf16_to_f32(v0.z & 0xFFFFu); x[ 5] = bf16_to_f32(v0.z >> 16);
        x[ 6] = bf16_to_f32(v0.w & 0xFFFFu); x[ 7] = bf16_to_f32(v0.w >> 16);
        x[ 8] = bf16_to_f32(v1.x & 0xFFFFu); x[ 9] = bf16_to_f32(v1.x >> 16);
        x[10] = bf16_to_f32(v1.y & 0xFFFFu); x[11] = bf16_to_f32(v1.y >> 16);
        x[12] = bf16_to_f32(v1.z & 0xFFFFu); x[13] = bf16_to_f32(v1.z >> 16);
        x[14] = bf16_to_f32(v1.w & 0xFFFFu); x[15] = bf16_to_f32(v1.w >> 16);
    } else {
        const float4 a0 = bf16x4_to_f32x4(src);
        const float4 a1 = bf16x4_to_f32x4(src + 4u);
        const float4 a2 = bf16x4_to_f32x4(src + 8u);
        const float4 a3 = bf16x4_to_f32x4(src + 12u);
        x[ 0] = a0.x; x[ 1] = a0.y; x[ 2] = a0.z; x[ 3] = a0.w;
        x[ 4] = a1.x; x[ 5] = a1.y; x[ 6] = a1.z; x[ 7] = a1.w;
        x[ 8] = a2.x; x[ 9] = a2.y; x[10] = a2.z; x[11] = a2.w;
        x[12] = a3.x; x[13] = a3.y; x[14] = a3.z; x[15] = a3.w;
    }
    tensa_quant_f32x16_to_nvfp4(x, inv_input_scale, out_pk0, out_pk1, out_sf);
}

// Quantizes 16 contiguous shared-memory BF16 activations (16B-aligned) directly via `ld.shared.v4`
// with zero global memory re-reads (for fused RMSNorm/GatedNorm -> NVFP4 epilogues).
__device__ __forceinline__ void tensa_quant_smem_bf16x16_to_nvfp4(
    const bf16_t* src,
    float inv_input_scale,
    uint& out_pk0,
    uint& out_pk1,
    uchar& out_sf
) {
    float x[16];
    const uint4* p4 = reinterpret_cast<const uint4*>(src);
    const uint4 v0 = p4[0];
    const uint4 v1 = p4[1];
    x[ 0] = bf16_to_f32(v0.x & 0xFFFFu); x[ 1] = bf16_to_f32(v0.x >> 16);
    x[ 2] = bf16_to_f32(v0.y & 0xFFFFu); x[ 3] = bf16_to_f32(v0.y >> 16);
    x[ 4] = bf16_to_f32(v0.z & 0xFFFFu); x[ 5] = bf16_to_f32(v0.z >> 16);
    x[ 6] = bf16_to_f32(v0.w & 0xFFFFu); x[ 7] = bf16_to_f32(v0.w >> 16);
    x[ 8] = bf16_to_f32(v1.x & 0xFFFFu); x[ 9] = bf16_to_f32(v1.x >> 16);
    x[10] = bf16_to_f32(v1.y & 0xFFFFu); x[11] = bf16_to_f32(v1.y >> 16);
    x[12] = bf16_to_f32(v1.z & 0xFFFFu); x[13] = bf16_to_f32(v1.z >> 16);
    x[14] = bf16_to_f32(v1.w & 0xFFFFu); x[15] = bf16_to_f32(v1.w >> 16);
    tensa_quant_f32x16_to_nvfp4(x, inv_input_scale, out_pk0, out_pk1, out_sf);
}

// Warp-4-lane register-only NVFP4 block-16 quantizer for Tensor Core MMA epilogues:
// 4 consecutive lanes (`tid4 = lane & 3`) hold 16 contiguous output columns across two adjacent
// `m16n8` N-tiles (`a0, a1` = cols `2*tid4, 2*tid4+1`; `b0, b1` = cols `8+2*tid4, 8+2*tid4+1`).
// All 4 lanes must call unconditionally; lane `tid4 == 0` receives packed `out_pk0` (cols 0..7),
// `out_pk1` (cols 8..15), and `out_sf` (UE4M3 block scale) with zero SMEM and zero `__syncthreads()`.
__device__ __forceinline__ void tensa_warp4_quant_16_to_nvfp4(
    float a0, float a1, float b0, float b1,
    float inv_input_scale,
    uint& out_pk0,
    uint& out_pk1,
    uchar& out_sf
) {
    float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1)));
    amax = fmaxf(amax, __shfl_xor_sync(TENSA_FULL_MASK, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(TENSA_FULL_MASK, amax, 2));
    const float raw_sf = fminf(amax * (1.0f / 6.0f) * inv_input_scale, 448.0f);
    const uchar sf_byte = tensa_f32_to_ue4m3(raw_sf);
    const float sf_q = tensa_ue4m3_to_f32(sf_byte);
    const float inv_q = (sf_q > 0.0f) ? (inv_input_scale / sf_q) : 0.0f;
    ushort pair_u16;
    asm(
        "{\n\t"
        ".reg .b8 ba, bb;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 ba, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 bb, %4, %3;\n\t"
        "mov.b16 %0, {ba, bb};\n\t"
        "}"
        : "=h"(pair_u16)
        : "f"(a0 * inv_q), "f"(a1 * inv_q), "f"(b0 * inv_q), "f"(b1 * inv_q)
    );
    const uint base_lane = threadIdx.x & 28u;
    const uint p0 = static_cast<uint>(__shfl_sync(TENSA_FULL_MASK, pair_u16, base_lane | 0u));
    const uint p1 = static_cast<uint>(__shfl_sync(TENSA_FULL_MASK, pair_u16, base_lane | 1u));
    const uint p2 = static_cast<uint>(__shfl_sync(TENSA_FULL_MASK, pair_u16, base_lane | 2u));
    const uint p3 = static_cast<uint>(__shfl_sync(TENSA_FULL_MASK, pair_u16, base_lane | 3u));
    out_pk0 = (p0 & 0xFFu) | ((p1 & 0xFFu) << 8) | ((p2 & 0xFFu) << 16) | ((p3 & 0xFFu) << 24);
    out_pk1 = ((p0 >> 8) & 0xFFu) | (((p1 >> 8) & 0xFFu) << 8) | (((p2 >> 8) & 0xFFu) << 16) | (((p3 >> 8) & 0xFFu) << 24);
    out_sf = sf_byte;
}

// Blackwell SM120a native block-scaled NVFP4 [1, 16] Tensor Core MMA:
//   D[16, 8] = (A_e2m1[16, 64] * SFA_ue4m3[16, 4]) @ (B_e2m1[8, 64] * SFB_ue4m3[8, 4])^T + C[16, 8]
// Accumulator layout `d[0..3]` matches `mma.sync.aligned.m16n8k16`.
// Scale ownership (`bid=0, tid=0`):
//   sfa: lane `(4*g + 0)` holds row `g`, lane `(4*g + 1)` holds row `g + 8` (4 packed UE4M3 bytes).
//   sfb: lane `(4*g + 0)` holds col `g` (4 packed UE4M3 bytes).
__device__ __forceinline__ void tensa_mma_m16n8k64_nvfp4(
    float (&d)[4],
    const uint (&a)[4],
    const uint (&b)[2],
    const float (&c)[4],
    uint sfa,
    uint sfb
) {
    const ushort zero_id = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(zero_id), "h"(zero_id),
          "r"(sfb), "h"(zero_id), "h"(zero_id)
    );
}
#endif

// ---------------------------------------------------------------------------
// Shared branchless FP4 (E2M1) & FP8 (E4M3FN) vector decoders (Marlin-style
// IEEE-754 exponent-re-bias via non-FTZ `mul.rn.f16x2`, zero constant-cache
// serialization, zero warp divergence, 100% bit-exact across normal & subnormal).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint tensa_mul_f16x2(uint a, uint b) {
    uint out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ void tensa_e2m1_u16_to_f16x2_x2(
    ushort pk,
    uint& h01,
    uint& h23
) {
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm(
        "{\n\t"
        " .reg .b8 b0, b1;\n\t"
        " mov.b16 {b0, b1}, %2;\n\t"
        " cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        " cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "}"
        : "=r"(h01), "=r"(h23)
        : "h"(pk)
    );
#else
    // Exact E2M1 -> FP16x2: place sign at [15,31] and [e1,e0,m] at [11:9,27:25]
    // (raw = val * 2^-14, subnormal 0x0200 = 2^-15 for mag=1), then non-FTZ
    // mul.rn.f16x2 by 2^14 (0x74007400) -> exact {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}.
    constexpr uint F16X2_2P14 = 0x74007400u;
    const uint p = static_cast<uint>(pk);
    const uint t01 = (p & 0x000Fu) | ((p & 0x00F0u) << 12);
    const uint t23 = ((p >> 8) & 0x000Fu) | ((p & 0xF000u) << 4);
    const uint r01 = ((t01 & 0x00080008u) << 12) | ((t01 & 0x00070007u) << 9);
    const uint r23 = ((t23 & 0x00080008u) << 12) | ((t23 & 0x00070007u) << 9);
    h01 = tensa_mul_f16x2(r01, F16X2_2P14);
    h23 = tensa_mul_f16x2(r23, F16X2_2P14);
#endif
}

// Marlin-style 15-instruction 8-nibble E2M1 -> 4x FP16x2 unpack (1.875 inst/weight):
//   h04 = (n0, n4), h15 = (n1, n5), h26 = (n2, n6), h37 = (n3, n7).
__device__ __forceinline__ void tensa_e2m1_u32_to_f16x2_x4(
    uint w32,
    uint& h04,
    uint& h15,
    uint& h26,
    uint& h37
) {
    constexpr uint SIGN_MASK  = 0x80008000u;
    constexpr uint MAG_MASK   = 0x70007000u;
    constexpr uint F16X2_2P14 = 0x74007400u;
    uint q = w32;
    const uint r37 = (q & SIGN_MASK) | ((q & MAG_MASK) >> 3); q <<= 4;
    const uint r26 = (q & SIGN_MASK) | ((q & MAG_MASK) >> 3); q <<= 4;
    const uint r15 = (q & SIGN_MASK) | ((q & MAG_MASK) >> 3); q <<= 4;
    const uint r04 = (q & SIGN_MASK) | ((q & MAG_MASK) >> 3);
    h37 = tensa_mul_f16x2(r37, F16X2_2P14);
    h26 = tensa_mul_f16x2(r26, F16X2_2P14);
    h15 = tensa_mul_f16x2(r15, F16X2_2P14);
    h04 = tensa_mul_f16x2(r04, F16X2_2P14);
}

__device__ __forceinline__ float4 tensa_e2m1_u16_to_f32x4(ushort pk) {
    uint h01, h23;
    tensa_e2m1_u16_to_f16x2_x2(pk, h01, h23);
    return make_float4(
        f16_to_f32(static_cast<ushort>(h01 & 0xFFFFu)),
        f16_to_f32(static_cast<ushort>(h01 >> 16)),
        f16_to_f32(static_cast<ushort>(h23 & 0xFFFFu)),
        f16_to_f32(static_cast<ushort>(h23 >> 16))
    );
}

// Branchless OCP FP8 E4M3FN pair -> FP16x2 (`cvt.rn.f16x2.e4m3x2` on SM89+,
// exact `mul.rn.f16x2(..., 2^8)` on SM80 across normals and subnormals `m * 2^-9`).
template <bool CHECK_NAN>
__device__ __forceinline__ uint tensa_e4m3x2_to_f16x2(ushort b2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint h01;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(b2));
    return h01;
#else
    constexpr uint F16X2_2P8 = 0x5C005C00u;
    const uint p = static_cast<uint>(b2);
    const uint t = (p & 0x00FFu) | ((p & 0xFF00u) << 8);
    const uint r = ((t & 0x00800080u) << 8) | ((t & 0x007F007Fu) << 7);
    uint h01 = tensa_mul_f16x2(r, F16X2_2P8);
    if constexpr (CHECK_NAN) {
        if ((b2 & 0x7Fu) == 0x7Fu) h01 = (h01 & 0xFFFF0000u) | 0x00007E00u;
        if (((b2 >> 8) & 0x7Fu) == 0x7Fu) h01 = (h01 & 0x0000FFFFu) | 0x7E000000u;
    }
    return h01;
#endif
}

template <bool CHECK_NAN = false>
__device__ __forceinline__ float tensa_e4m3_to_f32(uchar b) {
    const uint h01 = tensa_e4m3x2_to_f16x2<CHECK_NAN>(static_cast<ushort>(b));
    return f16_to_f32(static_cast<ushort>(h01 & 0xFFFFu));
}

template <bool CHECK_NAN = false>
__device__ __forceinline__ float2 tensa_e4m3x2_to_f32(ushort b2) {
    const uint h01 = tensa_e4m3x2_to_f16x2<CHECK_NAN>(b2);
    return make_float2(
        f16_to_f32(static_cast<ushort>(h01 & 0xFFFFu)),
        f16_to_f32(static_cast<ushort>(h01 >> 16))
    );
}

__device__ __forceinline__ float4 tensa_e4m3x4_to_f32x4(uint pk) {
    const uint h01 = tensa_e4m3x2_to_f16x2<true>(static_cast<ushort>(pk & 0xFFFFu));
    const uint h23 = tensa_e4m3x2_to_f16x2<true>(static_cast<ushort>(pk >> 16));
    return make_float4(
        f16_to_f32(static_cast<ushort>(h01 & 0xFFFFu)),
        f16_to_f32(static_cast<ushort>(h01 >> 16)),
        f16_to_f32(static_cast<ushort>(h23 & 0xFFFFu)),
        f16_to_f32(static_cast<ushort>(h23 >> 16))
    );
}

__device__ __forceinline__ float tensa_nvfp4_dot_u32_u4(uint w32, uint4 av) {
    const float a0 = bf16_to_f32(av.x & 0xFFFFu), a1 = bf16_to_f32(av.x >> 16);
    const float a2 = bf16_to_f32(av.y & 0xFFFFu), a3 = bf16_to_f32(av.y >> 16);
    const float a4 = bf16_to_f32(av.z & 0xFFFFu), a5 = bf16_to_f32(av.z >> 16);
    const float a6 = bf16_to_f32(av.w & 0xFFFFu), a7 = bf16_to_f32(av.w >> 16);
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const float4 w0 = tensa_e2m1_u16_to_f32x4(static_cast<ushort>(w32 & 0xFFFFu));
    const float4 w1 = tensa_e2m1_u16_to_f32x4(static_cast<ushort>(w32 >> 16));
    return tensa_dot4(make_float4(a0, a1, a2, a3), w0)
         + tensa_dot4(make_float4(a4, a5, a6, a7), w1);
#else
    uint h04, h15, h26, h37;
    tensa_e2m1_u32_to_f16x2_x4(w32, h04, h15, h26, h37);
    const float d0 = fmaf(a0, f16_to_f32(static_cast<ushort>(h04 & 0xFFFFu)),
                     fmaf(a1, f16_to_f32(static_cast<ushort>(h15 & 0xFFFFu)),
                     fmaf(a2, f16_to_f32(static_cast<ushort>(h26 & 0xFFFFu)),
                          a3 * f16_to_f32(static_cast<ushort>(h37 & 0xFFFFu)))));
    const float d1 = fmaf(a4, f16_to_f32(static_cast<ushort>(h04 >> 16)),
                     fmaf(a5, f16_to_f32(static_cast<ushort>(h15 >> 16)),
                     fmaf(a6, f16_to_f32(static_cast<ushort>(h26 >> 16)),
                          a7 * f16_to_f32(static_cast<ushort>(h37 >> 16)))));
    return d0 + d1;
#endif
}

__device__ __forceinline__ float tensa_nvfp4_dot_blk16_u2_u4(uint2 pk, uint4 av0, uint4 av1) {
    return tensa_nvfp4_dot_u32_u4(pk.x, av0) + tensa_nvfp4_dot_u32_u4(pk.y, av1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Bit-exact NVFP4 8-weight dequantization into 8 packed BF16 values (`uint4`):
// Product `E2M1 * UE4M3` lies in `{0} U [2^-10, 2688]` with at most 6 significant bits
// (vs FP16's 11-bit significand and [2^-14, 65504] normal range), so `mul.rn.f16x2`
// is 100% bit-exact before `cvt.rn.bf16x2.f32`.
__device__ __forceinline__ uint4 tensa_nvfp4_dequant_8_to_bf16_u4(uint pk32, uchar sc_byte) {
    const ushort s2 = static_cast<ushort>(sc_byte) | (static_cast<ushort>(sc_byte) << 8);
    const uint sc_h2 = tensa_e4m3x2_to_f16x2<false>(s2);
#if defined(TENSA_CUDA_SM120A) && __CUDA_ARCH__ >= 1200
    uint h01, h23, h45, h67;
    tensa_e2m1_u16_to_f16x2_x2(static_cast<ushort>(pk32 & 0xFFFFu), h01, h23);
    tensa_e2m1_u16_to_f16x2_x2(static_cast<ushort>(pk32 >> 16), h45, h67);
    h01 = tensa_mul_f16x2(h01, sc_h2);
    h23 = tensa_mul_f16x2(h23, sc_h2);
    h45 = tensa_mul_f16x2(h45, sc_h2);
    h67 = tensa_mul_f16x2(h67, sc_h2);
    return make_uint4(
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h01 & 0xFFFFu)), f16_to_f32(static_cast<ushort>(h01 >> 16))),
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h23 & 0xFFFFu)), f16_to_f32(static_cast<ushort>(h23 >> 16))),
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h45 & 0xFFFFu)), f16_to_f32(static_cast<ushort>(h45 >> 16))),
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h67 & 0xFFFFu)), f16_to_f32(static_cast<ushort>(h67 >> 16)))
    );
#else
    uint h04, h15, h26, h37;
    tensa_e2m1_u32_to_f16x2_x4(pk32, h04, h15, h26, h37);
    h04 = tensa_mul_f16x2(h04, sc_h2);
    h15 = tensa_mul_f16x2(h15, sc_h2);
    h26 = tensa_mul_f16x2(h26, sc_h2);
    h37 = tensa_mul_f16x2(h37, sc_h2);
    return make_uint4(
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h04 & 0xFFFFu)), f16_to_f32(static_cast<ushort>(h15 & 0xFFFFu))),
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h26 & 0xFFFFu)), f16_to_f32(static_cast<ushort>(h37 & 0xFFFFu))),
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h04 >> 16)),      f16_to_f32(static_cast<ushort>(h15 >> 16))),
        tensa_f32x2_to_bf16x2(f16_to_f32(static_cast<ushort>(h26 >> 16)),      f16_to_f32(static_cast<ushort>(h37 >> 16)))
    );
#endif
}

__device__ __forceinline__ void tensa_nvfp4_dequant_16_to_bf16_u4x2(
    uint2 pk,
    uchar sc_byte,
    uint4& b0,
    uint4& b1
) {
    b0 = tensa_nvfp4_dequant_8_to_bf16_u4(pk.x, sc_byte);
    b1 = tensa_nvfp4_dequant_8_to_bf16_u4(pk.y, sc_byte);
}

// Converts 2 packed BF16 values to 2 packed FP16 values clamped to FP16 finite range.
__device__ __forceinline__ uint tensa_bf16x2_to_f16x2_clamped(uint bf2) {
    const float f0 = fminf(fmaxf(__uint_as_float(bf2 << 16), -65504.0f), 65504.0f);
    const float f1 = fminf(fmaxf(__uint_as_float(bf2 & 0xFFFF0000u), -65504.0f), 65504.0f);
    uint out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
}

__device__ __forceinline__ uint4 tensa_bf16_u4_to_f16_u4_clamped(uint4 v) {
    return make_uint4(
        tensa_bf16x2_to_f16x2_clamped(v.x),
        tensa_bf16x2_to_f16x2_clamped(v.y),
        tensa_bf16x2_to_f16x2_clamped(v.z),
        tensa_bf16x2_to_f16x2_clamped(v.w)
    );
}

// Zero-XU/F2F Marlin-style NVFP4 -> FP16x2 B-fragment dequantizer feeding
// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` directly: eliminates all 96
// `cvt.f32.f16` + `cvt.rn.bf16x2.f32` XU instructions per K64 tile per thread!
__device__ __forceinline__ void tensa_nvfp4_dequant_mma_b_k16_f16(
    uint wx,
    uint wy,
    uint sc_h2,
    uint b_shift,
    uint (&bf)[2]
) {
    const ushort pk = static_cast<ushort>(
        ((wx >> b_shift) & 0xFFu) | (((wy >> b_shift) & 0xFFu) << 8)
    );
    uint h01, h23;
    tensa_e2m1_u16_to_f16x2_x2(pk, h01, h23);
    bf[0] = tensa_mul_f16x2(h01, sc_h2);
    bf[1] = tensa_mul_f16x2(h23, sc_h2);
}

// In-register Marlin-style NVFP4 -> BF16x2 B-fragment dequantizer feeding
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` when `sA` stays pure `cp.async` BF16.
__device__ __forceinline__ void tensa_nvfp4_dequant_mma_b_k16(
    uint wx,
    uint wy,
    uint sc_h2,
    uint b_shift,
    uint (&bf)[2]
) {
    tensa_nvfp4_dequant_mma_b_k16_f16(wx, wy, sc_h2, b_shift, bf);
    const uint h01 = bf[0];
    const uint h23 = bf[1];
    bf[0] = tensa_f32x2_to_bf16x2(
        f16_to_f32(static_cast<ushort>(h01 & 0xFFFFu)),
        f16_to_f32(static_cast<ushort>(h01 >> 16))
    );
    bf[1] = tensa_f32x2_to_bf16x2(
        f16_to_f32(static_cast<ushort>(h23 & 0xFFFFu)),
        f16_to_f32(static_cast<ushort>(h23 >> 16))
    );
}

// XOR-swizzled 128-byte-row index for `uint4` (8x BF16) SMEM tiles (`BK = 32`, 4 `uint4`/row).
__device__ __forceinline__ uint tensa_swizzle_c4(uint r, uint c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

// Register-slim 64x32x32 BF16 Tensor Core warp MMA (4x4 m16n8k16 tiles across 2 K16 steps).
// Streams `a[4]` per M-slice instead of holding 32 regs of `a_cur[4][4] + a_nxt[4][4]`,
// freeing ~28 registers/thread to unlock 2 CTAs/SM occupancy on A100 SM80 & Blackwell SM120a.
__device__ __forceinline__ void tensa_mma_warp_k32_4x4_bf16(
    const uint4* sA,
    const uint4* sB,
    uint warp_m_row,
    uint warp_n_row,
    uint lane,
    float (&c)[4][4][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off  = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off  = mat & 1u;

    uint b0_0[4], b1_0[4], b0_1[4], b1_1[4];
    tensa_ldmatrix_x4(b0_0, sB + tensa_swizzle_c4(warp_n_row + 0u  + b_row_off, b_c4_off));
    tensa_ldmatrix_x4(b1_0, sB + tensa_swizzle_c4(warp_n_row + 16u + b_row_off, b_c4_off));
    tensa_ldmatrix_x4(b0_1, sB + tensa_swizzle_c4(warp_n_row + 0u  + b_row_off, 2u + b_c4_off));
    tensa_ldmatrix_x4(b1_1, sB + tensa_swizzle_c4(warp_n_row + 16u + b_row_off, 2u + b_c4_off));

    {
        const uint b0[2] = {b0_0[0], b0_0[1]};
        const uint b1[2] = {b0_0[2], b0_0[3]};
        const uint b2[2] = {b1_0[0], b1_0[1]};
        const uint b3[2] = {b1_0[2], b1_0[3]};
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint a[4];
            tensa_ldmatrix_x4(a, sA + tensa_swizzle_c4(warp_m_row + static_cast<uint>(mi) * 16u + a_row_off, a_c4_off));
            tensa_mma_m16n8k16_bf16(c[mi][0], a, b0, c[mi][0]);
            tensa_mma_m16n8k16_bf16(c[mi][1], a, b1, c[mi][1]);
            tensa_mma_m16n8k16_bf16(c[mi][2], a, b2, c[mi][2]);
            tensa_mma_m16n8k16_bf16(c[mi][3], a, b3, c[mi][3]);
        }
    }
    {
        const uint b0[2] = {b0_1[0], b0_1[1]};
        const uint b1[2] = {b0_1[2], b0_1[3]};
        const uint b2[2] = {b1_1[0], b1_1[1]};
        const uint b3[2] = {b1_1[2], b1_1[3]};
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint a[4];
            tensa_ldmatrix_x4(a, sA + tensa_swizzle_c4(warp_m_row + static_cast<uint>(mi) * 16u + a_row_off, 2u + a_c4_off));
            tensa_mma_m16n8k16_bf16(c[mi][0], a, b0, c[mi][0]);
            tensa_mma_m16n8k16_bf16(c[mi][1], a, b1, c[mi][1]);
            tensa_mma_m16n8k16_bf16(c[mi][2], a, b2, c[mi][2]);
            tensa_mma_m16n8k16_bf16(c[mi][3], a, b3, c[mi][3]);
        }
    }
}

// Epilogue multipliers compensating Marlin shift-dequant x fast 1-byte scale:
//   - BF16 path (`E2M1 * 2^-126` x `UE4M3 * 2^104` = `2^-22`): `2^22 = 4194304.0f`
//   - SM80 FP16 path (`E2M1 * 2^-14` x `UE4M3 * 2^7` = `2^-7`): `2^7 = 128.0f`
static constexpr float TENSA_NVFP4_MARLIN_BIAS_SCALE = 4194304.0f;
static constexpr float TENSA_NVFP4_MARLIN_FP16_BIAS_SCALE = 128.0f;

// Decodes two 1-byte Marlin fast-scales placed in high bytes `[15:8]` and `[31:24]` into
// two packed BF16 values equal to `ue4m3 * 2^104` in 3 single-cycle INT instructions.
__device__ __forceinline__ uint tensa_marlin_sc2_to_bf16x2(uint s_hi_bytes) {
    const uint m = s_hi_bytes & 0x80008000u;
    return (m - (m >> 3)) | ((s_hi_bytes & 0x7F007F00u) >> 4);
}

// Decodes the exact same two 1-byte Marlin fast-scales into packed FP16x2 equal to `ue4m3 * 2^7`
// (`e5 = e4 + 15 in 15..30`, `m10 = m3 << 7`, zero inter-lane borrow/carry, 5 INT ops).
__device__ __forceinline__ uint tensa_marlin_sc2_to_f16x2(uint s_hi_bytes) {
    const uint m = s_hi_bytes & 0x80008000u;
    return ((m >> 1) - (m >> 5)) + ((s_hi_bytes & 0x7F007F00u) >> 1);
}

// SM80 zero-XU Marlin FP16 shift-dequant: 8 E2M1 weights -> 4x FP16x2 scaled by `ue4m3 * 2^7`
// (`E2M1 * UE4M3 * 2^-7`, 100% bit-exact, 15 INT+FP16x2 ops total, ZERO FP32, ZERO XU!).
__device__ __forceinline__ void tensa_marlin_dequant8_f16(
    uint q,
    uint sc_f16x2,
    uint (&b_k0)[2],
    uint (&b_k1)[2]
) {
    const uint sc0 = __byte_perm(sc_f16x2, sc_f16x2, 0x1010);
    const uint sc1 = __byte_perm(sc_f16x2, sc_f16x2, 0x3232);
    const uint r0 = (q & 0x80008000u) | ((q & 0x70007000u) >> 3); q <<= 4;
    const uint r1 = (q & 0x80008000u) | ((q & 0x70007000u) >> 3); q <<= 4;
    const uint r2 = (q & 0x80008000u) | ((q & 0x70007000u) >> 3); q <<= 4;
    const uint r3 = (q & 0x80008000u) | ((q & 0x70007000u) >> 3);
    b_k0[0] = tensa_mul_f16x2(r0, sc0);
    b_k0[1] = tensa_mul_f16x2(r1, sc0);
    b_k1[0] = tensa_mul_f16x2(r2, sc1);
    b_k1[1] = tensa_mul_f16x2(r3, sc1);
}

// Dequantizes 8 Marlin-packed E2M1 weights (`q`: 4 pairs at `[31:28,15:12]` shifting `<< 4`)
// scaled by `sc_bf01` (`bf16x2(s0*2^104, s1*2^104)`) directly into `b_k0[2]` & `b_k1[2]` (`bf16x2`):
//   - SM90+: native `mul.rn.bf16x2` (17 single-cycle ops total / 8 weights)
//   - SM80:  parallel INT + FP32 FMUL + XU `cvt.rn.bf16x2.f32`.
__device__ __forceinline__ void tensa_marlin_dequant8_bf16(
    uint q,
    uint sc_bf01,
    uint (&b_k0)[2],
    uint (&b_k1)[2]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint sc0 = __byte_perm(sc_bf01, sc_bf01, 0x1010);
    const uint sc1 = __byte_perm(sc_bf01, sc_bf01, 0x3232);
    const uint r0 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6); q <<= 4;
    const uint r1 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6); q <<= 4;
    const uint r2 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6); q <<= 4;
    const uint r3 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b_k0[0]) : "r"(r0), "r"(sc0));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b_k0[1]) : "r"(r1), "r"(sc0));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b_k1[0]) : "r"(r2), "r"(sc1));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b_k1[1]) : "r"(r3), "r"(sc1));
#else
    const float s0 = __uint_as_float(sc_bf01 << 16);
    const float s1 = __uint_as_float(sc_bf01 & 0xFFFF0000u);
    const uint r0 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6); q <<= 4;
    const uint r1 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6); q <<= 4;
    const uint r2 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6); q <<= 4;
    const uint r3 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
    b_k0[0] = tensa_f32x2_to_bf16x2(__uint_as_float(r0 << 16) * s0, __uint_as_float(r0 & 0xFFFF0000u) * s0);
    b_k0[1] = tensa_f32x2_to_bf16x2(__uint_as_float(r1 << 16) * s0, __uint_as_float(r1 & 0xFFFF0000u) * s0);
    b_k1[0] = tensa_f32x2_to_bf16x2(__uint_as_float(r2 << 16) * s1, __uint_as_float(r2 & 0xFFFF0000u) * s1);
    b_k1[1] = tensa_f32x2_to_bf16x2(__uint_as_float(r3 << 16) * s1, __uint_as_float(r3 & 0xFFFF0000u) * s1);
#endif
}

// Marlin tile-repacked NVFP4 (`[N/16, K/64, 32] x uint4` + `[N/16, K/64, 8] x uint2`)
// direct shift-dequant TC warp MMA for `MI*16 x 16 x 64` (BF16 or SM80 zero-XU FP16).
template <uint MI, bool USE_FP16 = false>
__device__ __forceinline__ void tensa_nvfp4_marlin_mma_k64_n16_bf16(
    const uint4* sA_k0,
    const uint4* sA_k1,
    uint4 q,
    uint2 sc,
    uint warp_m_base,
    uint lane,
    float (&c)[MI][2][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off  = mat >> 1;

    auto mma_op = [](float (&d)[4], const uint (&a)[4], const uint (&b)[2]) {
        if constexpr (USE_FP16) tensa_mma_m16n8k16_f16(d, a, b, d);
        else tensa_mma_m16n8k16_bf16(d, a, b, d);
    };
    auto deq_op = [](uint qq, uint s_hi, uint (&bk0)[2], uint (&bk1)[2]) {
        if constexpr (USE_FP16) tensa_marlin_dequant8_f16(qq, tensa_marlin_sc2_to_f16x2(s_hi), bk0, bk1);
        else tensa_marlin_dequant8_bf16(qq, tensa_marlin_sc2_to_bf16x2(s_hi), bk0, bk1);
    };

    {
        uint b0_k0[2], b0_k1[2], b1_k0[2], b1_k1[2];
        deq_op(q.x, __byte_perm(sc.x, 0u, 0x1404), b0_k0, b0_k1);
        deq_op(q.z, __byte_perm(sc.y, 0u, 0x1404), b1_k0, b1_k1);
#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
            uint a0[4], a1[4];
            tensa_ldmatrix_x4(a0, sA_k0 + tensa_swizzle_c4(warp_m_base + mi * 16u + a_row_off, a_c4_off));
            tensa_ldmatrix_x4(a1, sA_k0 + tensa_swizzle_c4(warp_m_base + mi * 16u + a_row_off, 2u + a_c4_off));
            mma_op(c[mi][0], a0, b0_k0);
            mma_op(c[mi][1], a0, b1_k0);
            mma_op(c[mi][0], a1, b0_k1);
            mma_op(c[mi][1], a1, b1_k1);
        }
    }
    {
        uint b0_k2[2], b0_k3[2], b1_k2[2], b1_k3[2];
        deq_op(q.y, __byte_perm(sc.x, 0u, 0x3424), b0_k2, b0_k3);
        deq_op(q.w, __byte_perm(sc.y, 0u, 0x3424), b1_k2, b1_k3);
#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
            uint a0[4], a1[4];
            tensa_ldmatrix_x4(a0, sA_k1 + tensa_swizzle_c4(warp_m_base + mi * 16u + a_row_off, a_c4_off));
            tensa_ldmatrix_x4(a1, sA_k1 + tensa_swizzle_c4(warp_m_base + mi * 16u + a_row_off, 2u + a_c4_off));
            mma_op(c[mi][0], a0, b0_k2);
            mma_op(c[mi][1], a0, b1_k2);
            mma_op(c[mi][0], a1, b0_k3);
            mma_op(c[mi][1], a1, b1_k3);
        }
    }
}

// Wide `MI*16 x 32 x 64` (2 Marlin N16 tiles/warp) TC warp MMA: reuses each `ldmatrix.x4`
// across 4 MMAs (2x SMEM/A reuse; SM80 zero-XU FP16 or SM90+ native BF16).
template <uint MI, bool USE_FP16 = false>
__device__ __forceinline__ void tensa_nvfp4_marlin_mma_k64_n32_t(
    const uint4* sA_k0,
    const uint4* sA_k1,
    uint4 q0,
    uint2 sc0,
    uint4 q1,
    uint2 sc1,
    uint warp_m_base,
    uint lane,
    float (&c)[MI][4][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off  = mat >> 1;

    auto mma_op = [](float (&d)[4], const uint (&a)[4], const uint (&b)[2]) {
        if constexpr (USE_FP16) tensa_mma_m16n8k16_f16(d, a, b, d);
        else tensa_mma_m16n8k16_bf16(d, a, b, d);
    };
    auto deq_op = [](uint qq, uint s_hi, uint (&bk0)[2], uint (&bk1)[2]) {
        if constexpr (USE_FP16) tensa_marlin_dequant8_f16(qq, tensa_marlin_sc2_to_f16x2(s_hi), bk0, bk1);
        else tensa_marlin_dequant8_bf16(qq, tensa_marlin_sc2_to_bf16x2(s_hi), bk0, bk1);
    };
    auto mma_k32 = [&](
        const uint4* sA_k,
        uint q0a, uint q0b, uint s0a_hi, uint s0b_hi,
        uint q1a, uint q1b, uint s1a_hi, uint s1b_hi
    ) {
        uint b0_0[2], b0_1[2], b1_0[2], b1_1[2], b2_0[2], b2_1[2], b3_0[2], b3_1[2];
        deq_op(q0a, s0a_hi, b0_0, b0_1);
        deq_op(q0b, s0b_hi, b1_0, b1_1);
        deq_op(q1a, s1a_hi, b2_0, b2_1);
        deq_op(q1b, s1b_hi, b3_0, b3_1);
#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
            uint a[4];
            tensa_ldmatrix_x4(a, sA_k + tensa_swizzle_c4(warp_m_base + mi * 16u + a_row_off, a_c4_off));
            mma_op(c[mi][0], a, b0_0); mma_op(c[mi][1], a, b1_0);
            mma_op(c[mi][2], a, b2_0); mma_op(c[mi][3], a, b3_0);
            tensa_ldmatrix_x4(a, sA_k + tensa_swizzle_c4(warp_m_base + mi * 16u + a_row_off, 2u + a_c4_off));
            mma_op(c[mi][0], a, b0_1); mma_op(c[mi][1], a, b1_1);
            mma_op(c[mi][2], a, b2_1); mma_op(c[mi][3], a, b3_1);
        }
    };

    mma_k32(
        sA_k0,
        q0.x, q0.z, __byte_perm(sc0.x, 0u, 0x1404), __byte_perm(sc0.y, 0u, 0x1404),
        q1.x, q1.z, __byte_perm(sc1.x, 0u, 0x1404), __byte_perm(sc1.y, 0u, 0x1404)
    );
    mma_k32(
        sA_k1,
        q0.y, q0.w, __byte_perm(sc0.x, 0u, 0x3424), __byte_perm(sc0.y, 0u, 0x3424),
        q1.y, q1.w, __byte_perm(sc1.x, 0u, 0x3424), __byte_perm(sc1.y, 0u, 0x3424)
    );
}

// Single-token (B=1) exact FP32 dot product for Marlin-repacked NVFP4 `N=16 x K=64` tile with
// zero-XU BF16 shift-dequant (`E2M1 * 2^-126` x `UE4M3 * 2^104`; caller scales by `2^22`).
__device__ __forceinline__ void tensa_nvfp4_marlin_dot_k64_n16(
    const uint* a_u32,
    uint4 q,
    uint2 sc,
    uint tid4,
    float& acc0,
    float& acc1
) {
    const uint a0 = __ldg(a_u32 + tid4);
    const uint a1 = __ldg(a_u32 + 4u + tid4);
    const uint a2 = __ldg(a_u32 + 8u + tid4);
    const uint a3 = __ldg(a_u32 + 12u + tid4);
    const uint a4 = __ldg(a_u32 + 16u + tid4);
    const uint a5 = __ldg(a_u32 + 20u + tid4);
    const uint a6 = __ldg(a_u32 + 24u + tid4);
    const uint a7 = __ldg(a_u32 + 28u + tid4);

    auto dot8 = [](uint qq, uint sc_bf01, uint x0, uint x1, uint x2, uint x3, float& acc) {
        const float s0 = __uint_as_float(sc_bf01 << 16);
        const float s1 = __uint_as_float(sc_bf01 & 0xFFFF0000u);
        const uint r0 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6); qq <<= 4;
        const uint r1 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6); qq <<= 4;
        const uint r2 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6); qq <<= 4;
        const uint r3 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6);
        acc = fmaf(__uint_as_float(x0 << 16), __uint_as_float(r0 << 16) * s0, acc);
        acc = fmaf(__uint_as_float(x0 & 0xFFFF0000u), __uint_as_float(r0 & 0xFFFF0000u) * s0, acc);
        acc = fmaf(__uint_as_float(x1 << 16), __uint_as_float(r1 << 16) * s0, acc);
        acc = fmaf(__uint_as_float(x1 & 0xFFFF0000u), __uint_as_float(r1 & 0xFFFF0000u) * s0, acc);
        acc = fmaf(__uint_as_float(x2 << 16), __uint_as_float(r2 << 16) * s1, acc);
        acc = fmaf(__uint_as_float(x2 & 0xFFFF0000u), __uint_as_float(r2 & 0xFFFF0000u) * s1, acc);
        acc = fmaf(__uint_as_float(x3 << 16), __uint_as_float(r3 << 16) * s1, acc);
        acc = fmaf(__uint_as_float(x3 & 0xFFFF0000u), __uint_as_float(r3 & 0xFFFF0000u) * s1, acc);
    };

    dot8(q.x, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.x, 0u, 0x1404)), a0, a1, a2, a3, acc0);
    dot8(q.y, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.x, 0u, 0x3424)), a4, a5, a6, a7, acc0);
    dot8(q.z, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.y, 0u, 0x1404)), a0, a1, a2, a3, acc1);
    dot8(q.w, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.y, 0u, 0x3424)), a4, a5, a6, a7, acc1);
}

// Two-token (cnt=2) pure-register FP32 dot product for Marlin-repacked NVFP4 `N=16 x K=64`:
// dequantizes weights ONCE and dots against both activation rows (zero SMEM, zero XU, 2x reuse).
__device__ __forceinline__ void tensa_nvfp4_marlin_dot2_k64_n16(
    const uint* a0_u32,
    const uint* a1_u32,
    uint4 q,
    uint2 sc,
    uint tid4,
    float& acc0_0,
    float& acc1_0,
    float& acc0_1,
    float& acc1_1
) {
    const uint x0 = __ldg(a0_u32 + tid4),       y0 = __ldg(a1_u32 + tid4);
    const uint x1 = __ldg(a0_u32 + 4u + tid4),  y1 = __ldg(a1_u32 + 4u + tid4);
    const uint x2 = __ldg(a0_u32 + 8u + tid4),  y2 = __ldg(a1_u32 + 8u + tid4);
    const uint x3 = __ldg(a0_u32 + 12u + tid4), y3 = __ldg(a1_u32 + 12u + tid4);
    const uint x4 = __ldg(a0_u32 + 16u + tid4), y4 = __ldg(a1_u32 + 16u + tid4);
    const uint x5 = __ldg(a0_u32 + 20u + tid4), y5 = __ldg(a1_u32 + 20u + tid4);
    const uint x6 = __ldg(a0_u32 + 24u + tid4), y6 = __ldg(a1_u32 + 24u + tid4);
    const uint x7 = __ldg(a0_u32 + 28u + tid4), y7 = __ldg(a1_u32 + 28u + tid4);

    auto dot8_2 = [](
        uint qq, uint sc_bf01,
        uint ax0, uint ax1, uint ax2, uint ax3,
        uint ay0, uint ay1, uint ay2, uint ay3,
        float& accx, float& accy
    ) {
        const float s0 = __uint_as_float(sc_bf01 << 16);
        const float s1 = __uint_as_float(sc_bf01 & 0xFFFF0000u);
        const uint r0 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6); qq <<= 4;
        const uint r1 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6); qq <<= 4;
        const uint r2 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6); qq <<= 4;
        const uint r3 = (qq & 0x80008000u) | ((qq & 0x70007000u) >> 6);
        float w0 = __uint_as_float(r0 << 16) * s0, w1 = __uint_as_float(r0 & 0xFFFF0000u) * s0;
        accx = fmaf(__uint_as_float(ax0 << 16), w0, fmaf(__uint_as_float(ax0 & 0xFFFF0000u), w1, accx));
        accy = fmaf(__uint_as_float(ay0 << 16), w0, fmaf(__uint_as_float(ay0 & 0xFFFF0000u), w1, accy));
        w0 = __uint_as_float(r1 << 16) * s0; w1 = __uint_as_float(r1 & 0xFFFF0000u) * s0;
        accx = fmaf(__uint_as_float(ax1 << 16), w0, fmaf(__uint_as_float(ax1 & 0xFFFF0000u), w1, accx));
        accy = fmaf(__uint_as_float(ay1 << 16), w0, fmaf(__uint_as_float(ay1 & 0xFFFF0000u), w1, accy));
        w0 = __uint_as_float(r2 << 16) * s1; w1 = __uint_as_float(r2 & 0xFFFF0000u) * s1;
        accx = fmaf(__uint_as_float(ax2 << 16), w0, fmaf(__uint_as_float(ax2 & 0xFFFF0000u), w1, accx));
        accy = fmaf(__uint_as_float(ay2 << 16), w0, fmaf(__uint_as_float(ay2 & 0xFFFF0000u), w1, accy));
        w0 = __uint_as_float(r3 << 16) * s1; w1 = __uint_as_float(r3 & 0xFFFF0000u) * s1;
        accx = fmaf(__uint_as_float(ax3 << 16), w0, fmaf(__uint_as_float(ax3 & 0xFFFF0000u), w1, accx));
        accy = fmaf(__uint_as_float(ay3 << 16), w0, fmaf(__uint_as_float(ay3 & 0xFFFF0000u), w1, accy));
    };

    dot8_2(q.x, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.x, 0u, 0x1404)), x0, x1, x2, x3, y0, y1, y2, y3, acc0_0, acc0_1);
    dot8_2(q.y, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.x, 0u, 0x3424)), x4, x5, x6, x7, y4, y5, y6, y7, acc0_0, acc0_1);
    dot8_2(q.z, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.y, 0u, 0x1404)), x0, x1, x2, x3, y0, y1, y2, y3, acc1_0, acc1_1);
    dot8_2(q.w, tensa_marlin_sc2_to_bf16x2(__byte_perm(sc.y, 0u, 0x3424)), x4, x5, x6, x7, y4, y5, y6, y7, acc1_0, acc1_1);
}
#endif

// ---------------------------------------------------------------------------
// Constant-offset `.param` table selectors (prevents NVRTC `.local` spills
// when indexing by-value 16-entry pointer/scalar tables with runtime slot id).
// ---------------------------------------------------------------------------
__device__ __forceinline__ ulong tensa_select_u64_16(const ulong (&a)[16], uint i) {
    switch (i) {
        case  0u: return a[ 0]; case  1u: return a[ 1]; case  2u: return a[ 2]; case  3u: return a[ 3];
        case  4u: return a[ 4]; case  5u: return a[ 5]; case  6u: return a[ 6]; case  7u: return a[ 7];
        case  8u: return a[ 8]; case  9u: return a[ 9]; case 10u: return a[10]; case 11u: return a[11];
        case 12u: return a[12]; case 13u: return a[13]; case 14u: return a[14]; default:  return a[15];
    }
}

__device__ __forceinline__ uint tensa_select_u32_16(const uint (&a)[16], uint i) {
    switch (i) {
        case  0u: return a[ 0]; case  1u: return a[ 1]; case  2u: return a[ 2]; case  3u: return a[ 3];
        case  4u: return a[ 4]; case  5u: return a[ 5]; case  6u: return a[ 6]; case  7u: return a[ 7];
        case  8u: return a[ 8]; case  9u: return a[ 9]; case 10u: return a[10]; case 11u: return a[11];
        case 12u: return a[12]; case 13u: return a[13]; case 14u: return a[14]; default:  return a[15];
    }
}

#endif  // TENSA_COMMON_CUH
