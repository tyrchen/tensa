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

#endif  // TENSA_COMMON_CUH
