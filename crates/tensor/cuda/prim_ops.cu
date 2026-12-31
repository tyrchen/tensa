// CUDA PrimOps kernel bundle for `tensa-tensor` (`clade:DES-497`, M1-PR1).
// ABI-identical to `shaders/prim_ops.metal`.

struct StridedCopyParams {
    uint numel;
    uint rank;
    uint offset;
    uint _pad;
    uint shape[8];
    uint strides[8];
};

struct UnaryParams {
    uint count;
    uint op;
    float alpha;
    float beta;
};

struct BinaryBroadcastParams {
    uint numel;
    uint rank;
    uint op;
    uint is_contig_same;
    uint a_offset;
    uint b_offset;
    uint _pad0;
    uint _pad1;
    uint shape[8];
    uint a_strides[8];
    uint b_strides[8];
};

struct ReduceParams {
    uint outer;
    uint reduce_len;
    uint inner;
    uint op;
};

struct SoftmaxParams {
    uint rows;
    uint cols;
    uint log_mode;
    uint _pad;
};

struct WhereParams {
    uint numel;
    uint rank;
    uint c_offset;
    uint a_offset;
    uint b_offset;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint shape[8];
    uint c_strides[8];
    uint a_strides[8];
    uint b_strides[8];
};

struct PhiloxParams {
    uint count;
    uint mode;
    uint seed_lo;
    uint seed_hi;
    uint off_lo;
    uint off_hi;
    float p0;
    float p1;
};

struct IndexSelectParams {
    uint outer;
    uint src_dim;
    uint idx_len;
    uint inner;
};

struct GatherParams {
    uint outer;
    uint src_dim;
    uint idx_dim;
    uint inner;
};

struct BmmParams {
    uint batch;
    uint m;
    uint n;
    uint k;
    uint trans_a;
    uint trans_b;
    float alpha;
    float beta;
};

struct Im2Col2dParams {
    uint batch;
    uint c_in;
    uint h_in;
    uint w_in;
    uint kh;
    uint kw;
    uint h_out;
    uint w_out;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
    uint dh;
    uint dw;
    uint _pad0;
    uint _pad1;
};

struct StridedBmmParams {
    uint batch;
    uint heads;
    uint m;
    uint n;
    uint k;
    uint trans_a;
    uint trans_b;
    uint _pad0;
    uint a_batch_stride;
    uint a_head_stride;
    uint a_row_stride;
    uint b_batch_stride;
    uint b_head_stride;
    uint b_row_stride;
    uint c_batch_stride;
    uint c_head_stride;
    uint c_row_stride;
    float alpha;
    float beta;
    uint _pad1;
};

TENSA_KERNEL prim_strided_copy_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const StridedCopyParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.numel) return;
    const uint inner = p._pad;
    if (inner > 1u) {
        const uint inner_i = gid % inner;
        uint rem = gid / inner;
        ulong off = static_cast<ulong>(p.offset) + inner_i;
        for (int d = static_cast<int>(p.rank) - 1; d >= 0; --d) {
            const uint dim = p.shape[d];
            const uint coord = rem % dim;
            rem /= dim;
            off += static_cast<ulong>(coord) * p.strides[d];
        }
        dst[gid] = __ldg(src + off);
        return;
    }
    uint rem = gid;
    ulong off = p.offset;
    for (int d = static_cast<int>(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        off += static_cast<ulong>(coord) * p.strides[d];
    }
    dst[gid] = __ldg(src + off);
}

__device__ static inline float prim_eval_unary(float x, uint op, float alpha, float beta) {
    switch (op) {
        case 0u:  return -x;
        case 1u:  return fabsf(x);
        case 2u:  return expf(x);
        case 3u:  return logf(x);
        case 4u:  return sqrtf(x);
        case 5u:  return rsqrtf(x);
        case 6u:  return sinf(x);
        case 7u:  return cosf(x);
        case 8u:  return tanhf(fminf(fmaxf(x, -20.0f), 20.0f));
        case 9u:  return (x >= -80.0f) ? (1.0f / (1.0f + expf(-x))) : 0.0f;
        case 10u: {
            float sig = (x >= -80.0f) ? (1.0f / (1.0f + expf(-x))) : 0.0f;
            return x * sig;
        }
        case 11u: {
            const float c = 0.7978845608f;
            float inner = fminf(fmaxf(c * fmaf(0.044715f, x * x * x, x), -15.0f), 15.0f);
            return 0.5f * x * (1.0f + tanhf(inner));
        }
        case 12u: return fmaxf(x, 0.0f);
        case 13u: return (x > 20.0f) ? x : logf(1.0f + expf(x));
        case 14u: return 1.0f / x;
        case 15u: return x * x;
        case 16u: return floorf(x);
        case 17u: return ceilf(x);
        case 18u: return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
        case 19u: return fminf(fmaxf(x, alpha), beta);
        case 20u: return fmaf(x, alpha, beta);
        case 21u: return alpha;
        default:  return x;
    }
}

TENSA_KERNEL prim_unary_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const UnaryParams p
) {
    const uint base = thread_position_in_grid().x * 4u;
    if (base >= p.count) return;
    for (uint i = base; i < min(base + 4u, p.count); ++i) {
        dst[i] = prim_eval_unary(__ldg(src + i), p.op, p.alpha, p.beta);
    }
}

__device__ static inline float prim_eval_binary(float a, float b, uint op) {
    switch (op) {
        case 0u:  return a + b;
        case 1u:  return a - b;
        case 2u:  return a * b;
        case 3u:  return a / b;
        case 4u:  return powf(a, b);
        case 5u:  return fmaxf(a, b);
        case 6u:  return fminf(a, b);
        case 7u:  return (a == b) ? 1.0f : 0.0f;
        case 8u:  return (a != b) ? 1.0f : 0.0f;
        case 9u:  return (a < b) ? 1.0f : 0.0f;
        case 10u: return (a <= b) ? 1.0f : 0.0f;
        case 11u: return (a > b) ? 1.0f : 0.0f;
        case 12u: return (a >= b) ? 1.0f : 0.0f;
        case 13u: {
            const float sig = (b >= -80.0f) ? (1.0f / (1.0f + expf(-b))) : 0.0f;
            return a * sig * fmaf(b, 1.0f - sig, 1.0f);
        }
        case 14u: {
            const float c = 0.7978845608f;
            const float k = 0.044715f;
            const float x2 = b * b;
            const float inner = fminf(fmaxf(c * fmaf(k * x2, b, b), -15.0f), 15.0f);
            const float t = tanhf(inner);
            const float sech2 = fmaf(-t, t, 1.0f);
            const float d_inner = fmaf(3.0f * k * c, x2, c);
            return a * (0.5f * (1.0f + t) + 0.5f * b * sech2 * d_inner);
        }
        default:  return a + b;
    }
}

TENSA_KERNEL prim_binary_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* dst,
    const BinaryBroadcastParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (p.is_contig_same == 5u) {
        const uint base = gid * 4u;
        if (base >= p.numel) return;
        for (uint i = base; i < min(base + 4u, p.numel); ++i) {
            dst[i] = prim_eval_binary(__ldg(a + p.a_offset + i), __ldg(b + p.b_offset + i), p.op);
        }
        return;
    }
    if (gid >= p.numel) return;
    if (p.is_contig_same == 1u) {
        dst[gid] = prim_eval_binary(__ldg(a + p.a_offset + gid), __ldg(b + p.b_offset + gid), p.op);
        return;
    }
    if (p.is_contig_same == 2u) {
        const uint inner = p._pad0;
        dst[gid] = prim_eval_binary(
            __ldg(a + p.a_offset + gid),
            __ldg(b + p.b_offset + (gid % inner)),
            p.op
        );
        return;
    }
    if (p.is_contig_same == 3u) {
        const uint inner = p._pad0;
        dst[gid] = prim_eval_binary(
            __ldg(a + p.a_offset + gid),
            __ldg(b + p.b_offset + (gid / inner)),
            p.op
        );
        return;
    }
    if (p.is_contig_same == 4u) {
        const uint inner = p._pad0;
        const uint mid_s = p._pad1;
        const uint d = gid % inner;
        const uint o = (gid / inner) / mid_s;
        const ulong ob = static_cast<ulong>(p.b_offset) + static_cast<ulong>(o) * p.b_strides[0] + d;
        dst[gid] = prim_eval_binary(__ldg(a + p.a_offset + gid), __ldg(b + ob), p.op);
        return;
    }
    uint rem = gid;
    ulong oa = p.a_offset;
    ulong ob = p.b_offset;
    for (int d = static_cast<int>(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        oa += static_cast<ulong>(coord) * p.a_strides[d];
        ob += static_cast<ulong>(coord) * p.b_strides[d];
    }
    dst[gid] = prim_eval_binary(__ldg(a + oa), __ldg(b + ob), p.op);
}

TENSA_KERNEL prim_reduce_col_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ReduceParams p
) {
    const uint cl = threadIdx.x & 15u;
    const uint rw = threadIdx.x >> 4;
    const uint col = blockIdx.x * 16u + cl;
    float acc = 0.0f;
    if (col < p.inner) {
        for (uint r = rw; r < p.reduce_len; r += 8u) {
            acc += __ldg(src + static_cast<ulong>(r) * p.inner + col);
        }
    }
    __shared__ float smem[8][16];
    smem[rw][cl] = acc;
    __syncthreads();
    if (rw == 0u && col < p.inner) {
        const float sum = smem[0][cl] + smem[1][cl] + smem[2][cl] + smem[3][cl]
                        + smem[4][cl] + smem[5][cl] + smem[6][cl] + smem[7][cl];
        dst[col] = (p.op == 1u) ? (sum / static_cast<float>(p.reduce_len)) : sum;
    }
}

TENSA_KERNEL prim_reduce_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ReduceParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint total = p.outer * p.inner;
    if (gid >= total) return;
    const uint o = gid / p.inner;
    const uint i = gid % p.inner;
    const ulong base = static_cast<ulong>(o) * p.reduce_len * p.inner + i;
    const ulong stride = p.inner;

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint r = 0u; r < p.reduce_len; ++r) {
            acc += __ldg(src + base + static_cast<ulong>(r) * stride);
        }
        dst[gid] = (p.op == 1u) ? (acc / static_cast<float>(p.reduce_len)) : acc;
    } else if (p.op == 2u || p.op == 5u) {
        float best = __ldg(src + base);
        uint best_idx = 0u;
        for (uint r = 1u; r < p.reduce_len; ++r) {
            float v = __ldg(src + base + static_cast<ulong>(r) * stride);
            if (v > best) { best = v; best_idx = r; }
        }
        dst[gid] = (p.op == 5u) ? static_cast<float>(best_idx) : best;
    } else if (p.op == 3u || p.op == 6u) {
        float best = __ldg(src + base);
        uint best_idx = 0u;
        for (uint r = 1u; r < p.reduce_len; ++r) {
            float v = __ldg(src + base + static_cast<ulong>(r) * stride);
            if (v < best) { best = v; best_idx = r; }
        }
        dst[gid] = (p.op == 6u) ? static_cast<float>(best_idx) : best;
    } else if (p.op == 4u) {
        float m = __ldg(src + base);
        for (uint r = 1u; r < p.reduce_len; ++r) {
            m = fmaxf(m, __ldg(src + base + static_cast<ulong>(r) * stride));
        }
        float s = 0.0f;
        for (uint r = 0u; r < p.reduce_len; ++r) {
            s += expf(__ldg(src + base + static_cast<ulong>(r) * stride) - m);
        }
        dst[gid] = m + logf(s);
    }
}

TENSA_KERNEL prim_softmax_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const SoftmaxParams p
) {
    const uint r = threadgroup_position_in_grid().x;
    if (r >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const ulong base = static_cast<ulong>(r) * p.cols;
    __shared__ float sg_buf[8];
    __shared__ float row_max_s;
    __shared__ float row_sum_s;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    float lmax = -INFINITY;
    for (uint j = tid; j < p.cols; j += 256u) {
        lmax = fmaxf(lmax, __ldg(src + base + j));
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    __syncthreads();
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -INFINITY);
        if (lane == 0u) row_max_s = m;
    }
    __syncthreads();
    const float rmax = row_max_s;

    float lsum = 0.0f;
    for (uint j = tid; j < p.cols; j += 256u) {
        lsum += expf(__ldg(src + base + j) - rmax);
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) row_sum_s = tot;
    }
    __syncthreads();
    const float rsum = row_sum_s;
    const float lse = rmax + logf(rsum);
    const float inv_sum = 1.0f / rsum;

    for (uint j = tid; j < p.cols; j += 256u) {
        float v = __ldg(src + base + j);
        dst[base + j] = (p.log_mode != 0u) ? (v - lse) : (expf(v - rmax) * inv_sum);
    }
}

TENSA_KERNEL prim_where_f32(
    TENSA_GRID_PARAM,
    const float* cond,
    const float* a,
    const float* b,
    float* dst,
    const WhereParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.numel) return;
    uint rem = gid;
    ulong oc = p.c_offset;
    ulong oa = p.a_offset;
    ulong ob = p.b_offset;
    for (int d = static_cast<int>(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        oc += static_cast<ulong>(coord) * p.c_strides[d];
        oa += static_cast<ulong>(coord) * p.a_strides[d];
        ob += static_cast<ulong>(coord) * p.b_strides[d];
    }
    dst[gid] = (__ldg(cond + oc) != 0.0f) ? __ldg(a + oa) : __ldg(b + ob);
}

TENSA_KERNEL prim_cast_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* src,
    bf16_t* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(__ldg(src + gid));
}

TENSA_KERNEL prim_cast_bf16_to_f32(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = bf16_to_f32(__ldg(src + gid));
}

__device__ static inline ushort f32_to_f16_bits(float f) {
    uint x = __float_as_uint(f);
    uint sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<ushort>(sign);
    if (exp >= 31) return static_cast<ushort>(sign | 0x7C00u);
    return static_cast<ushort>(sign | (static_cast<uint>(exp) << 10) | (mant >> 13));
}

__device__ static inline float f16_bits_to_f32(ushort h) {
    uint sign = static_cast<uint>(h & 0x8000u) << 16;
    uint exp = (h >> 10) & 0x1Fu;
    uint mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) return __uint_as_float(sign | 0x7F800000u | (mant << 13));
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

TENSA_KERNEL prim_cast_f32_to_f16(
    TENSA_GRID_PARAM,
    const float* src,
    ushort* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_f16_bits(__ldg(src + gid));
}

TENSA_KERNEL prim_cast_f16_to_f32(
    TENSA_GRID_PARAM,
    const ushort* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f16_bits_to_f32(__ldg(src + gid));
}

__device__ static inline void philox4x32_10_cu(uint k0, uint k1, ulong counter, uint out[4]) {
    uint c0 = static_cast<uint>(counter & 0xFFFFFFFFul);
    uint c1 = static_cast<uint>(counter >> 32);
    uint c2 = 0u;
    uint c3 = 0u;
    for (uint r = 0u; r < 10u; ++r) {
        ulong p0 = static_cast<ulong>(0xD2511F53u) * c0;
        ulong p1 = static_cast<ulong>(0xCD9E8D57u) * c2;
        uint n0 = static_cast<uint>(p1 >> 32) ^ c1 ^ k0;
        uint n1 = static_cast<uint>(p1 & 0xFFFFFFFFul);
        uint n2 = static_cast<uint>(p0 >> 32) ^ c3 ^ k1;
        uint n3 = static_cast<uint>(p0 & 0xFFFFFFFFul);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

__device__ static inline float prim_u32_to_u01(uint x) {
    return (static_cast<float>(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

TENSA_KERNEL prim_philox_rng_f32(
    TENSA_GRID_PARAM,
    float* dst,
    const PhiloxParams p
) {
    const uint block_id = thread_position_in_grid().x;
    const uint base = block_id * 4u;
    if (base >= p.count) return;
    const ulong off = (static_cast<ulong>(p.off_hi) << 32) | p.off_lo;
    uint w[4];
    philox4x32_10_cu(p.seed_lo, p.seed_hi, off + block_id, w);
    float vals[4];
    if (p.mode == 0u) {
        float span = p.p1 - p.p0;
        vals[0] = p.p0 + prim_u32_to_u01(w[0]) * span;
        vals[1] = p.p0 + prim_u32_to_u01(w[1]) * span;
        vals[2] = p.p0 + prim_u32_to_u01(w[2]) * span;
        vals[3] = p.p0 + prim_u32_to_u01(w[3]) * span;
    } else if (p.mode == 1u) {
        float u0 = prim_u32_to_u01(w[0]);
        float u1 = prim_u32_to_u01(w[1]);
        float u2 = prim_u32_to_u01(w[2]);
        float u3 = prim_u32_to_u01(w[3]);
        float r0 = sqrtf(-2.0f * logf(u0));
        float t0 = 6.28318530718f * u1;
        float r1 = sqrtf(-2.0f * logf(u2));
        float t1 = 6.28318530718f * u3;
        vals[0] = p.p0 + p.p1 * (r0 * cosf(t0));
        vals[1] = p.p0 + p.p1 * (r0 * sinf(t0));
        vals[2] = p.p0 + p.p1 * (r1 * cosf(t1));
        vals[3] = p.p0 + p.p1 * (r1 * sinf(t1));
    } else {
        vals[0] = (prim_u32_to_u01(w[0]) < p.p0) ? p.p1 : 0.0f;
        vals[1] = (prim_u32_to_u01(w[1]) < p.p0) ? p.p1 : 0.0f;
        vals[2] = (prim_u32_to_u01(w[2]) < p.p0) ? p.p1 : 0.0f;
        vals[3] = (prim_u32_to_u01(w[3]) < p.p0) ? p.p1 : 0.0f;
    }
    for (uint i = 0u; i < 4u; ++i) {
        if (base + i < p.count) dst[base + i] = vals[i];
    }
}

TENSA_KERNEL prim_index_select_f32(
    TENSA_GRID_PARAM,
    const float* src,
    const int* indices,
    float* dst,
    const IndexSelectParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.outer) * p.idx_len * p.inner;
    if (static_cast<ulong>(gid) >= total) return;
    const uint inner_i = gid % p.inner;
    const uint tmp = gid / p.inner;
    const uint idx_pos = tmp % p.idx_len;
    const uint o = tmp / p.idx_len;
    const int s_idx = __ldg(indices + idx_pos);
    if (s_idx >= 0 && static_cast<uint>(s_idx) < p.src_dim) {
        const ulong src_off = (static_cast<ulong>(o) * p.src_dim + static_cast<uint>(s_idx)) * p.inner + inner_i;
        dst[gid] = __ldg(src + src_off);
    } else {
        dst[gid] = 0.0f;
    }
}

TENSA_KERNEL prim_scatter_add_f32(
    TENSA_GRID_PARAM,
    const float* src,
    const int* indices,
    float* dst,
    const IndexSelectParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint total = p.outer * p.inner;
    if (gid >= total) return;
    const uint o = gid / p.inner;
    const uint inner_i = gid % p.inner;
    for (uint k = 0u; k < p.idx_len; ++k) {
        const int d_idx = __ldg(indices + k);
        if (d_idx >= 0 && static_cast<uint>(d_idx) < p.src_dim) {
            const ulong s_off = (static_cast<ulong>(o) * p.idx_len + k) * p.inner + inner_i;
            const ulong d_off = (static_cast<ulong>(o) * p.src_dim + static_cast<uint>(d_idx)) * p.inner + inner_i;
            dst[d_off] += __ldg(src + s_off);
        }
    }
}

TENSA_KERNEL prim_scatter_add_atomic_f32(
    TENSA_GRID_PARAM,
    const float* src,
    const int* indices,
    float* dst,
    const IndexSelectParams p
) {
    const ulong total = static_cast<ulong>(p.outer) * p.idx_len * p.inner;
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    if (gid >= total) return;
    const uint inner_i = static_cast<uint>(gid % p.inner);
    const ulong tmp = gid / p.inner;
    const uint k = static_cast<uint>(tmp % p.idx_len);
    const uint o = static_cast<uint>(tmp / p.idx_len);
    const int d_idx = __ldg(indices + k);
    if (d_idx >= 0 && static_cast<uint>(d_idx) < p.src_dim) {
        const ulong d_off =
            (static_cast<ulong>(o) * p.src_dim + static_cast<uint>(d_idx)) * p.inner + inner_i;
        atomicAdd(dst + d_off, __ldg(src + gid));
    }
}

TENSA_KERNEL prim_gather_f32(
    TENSA_GRID_PARAM,
    const float* src,
    const int* indices,
    float* dst,
    const GatherParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.outer) * p.idx_dim * p.inner;
    if (static_cast<ulong>(gid) >= total) return;
    const uint inner_i = gid % p.inner;
    const uint tmp = gid / p.inner;
    const uint o = tmp / p.idx_dim;
    const int s_idx = __ldg(indices + gid);
    if (s_idx >= 0 && static_cast<uint>(s_idx) < p.src_dim) {
        const ulong s_off = (static_cast<ulong>(o) * p.src_dim + static_cast<uint>(s_idx)) * p.inner + inner_i;
        dst[gid] = __ldg(src + s_off);
    } else {
        dst[gid] = 0.0f;
    }
}

TENSA_KERNEL prim_bmm_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    const BmmParams p
) {
    const uint batch = blockIdx.z;
    if (batch >= p.batch) return;
    const uint row = blockIdx.y * 16u + threadIdx.y;
    const uint col = blockIdx.x * 16u + threadIdx.x;

    const ulong a_batch = static_cast<ulong>(batch) * p.m * p.k;
    const ulong b_batch = static_cast<ulong>(batch) * p.k * p.n;
    const ulong c_batch = static_cast<ulong>(batch) * p.m * p.n;

    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    float acc = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        const uint ka = k0 + threadIdx.x;
        if (row < p.m && ka < p.k) {
            const ulong a_idx = (p.trans_a != 0u)
                ? (a_batch + static_cast<ulong>(ka) * p.m + row)
                : (a_batch + static_cast<ulong>(row) * p.k + ka);
            sA[threadIdx.y][threadIdx.x] = __ldg(a + a_idx);
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        const uint kb = k0 + threadIdx.y;
        if (kb < p.k && col < p.n) {
            const ulong b_idx = (p.trans_b != 0u)
                ? (b_batch + static_cast<ulong>(col) * p.k + kb)
                : (b_batch + static_cast<ulong>(kb) * p.n + col);
            sB[threadIdx.y][threadIdx.x] = __ldg(b + b_idx);
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) {
            acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < p.m && col < p.n) {
        const ulong c_idx = c_batch + static_cast<ulong>(row) * p.n + col;
        float val = p.alpha * acc;
        if (p.beta != 0.0f) val = fmaf(p.beta, c[c_idx], val);
        c[c_idx] = val;
    }
}

TENSA_KERNEL prim_reduce_inner1_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const ReduceParams p
) {
    const uint o = blockIdx.x;
    if (o >= p.outer) return;
    const uint tid = threadIdx.x;
    const ulong base = static_cast<ulong>(o) * p.reduce_len;
    __shared__ float s_val[128];
    __shared__ uint s_idx[128];

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint r = tid; r < p.reduce_len; r += 128u) acc += __ldg(src + base + r);
        s_val[tid] = acc;
        __syncthreads();
        for (uint stride = 64u; stride > 0u; stride >>= 1) {
            if (tid < stride) s_val[tid] += s_val[tid + stride];
            __syncthreads();
        }
        if (tid == 0u) dst[o] = (p.op == 1u) ? (s_val[0] / static_cast<float>(p.reduce_len)) : s_val[0];
    } else if (p.op == 2u || p.op == 5u) {
        float best = -INFINITY;
        uint bidx = 0u;
        for (uint r = tid; r < p.reduce_len; r += 128u) {
            const float v = __ldg(src + base + r);
            if (v > best) { best = v; bidx = r; }
        }
        s_val[tid] = best;
        s_idx[tid] = bidx;
        __syncthreads();
        for (uint stride = 64u; stride > 0u; stride >>= 1) {
            if (tid < stride) {
                const float ov = s_val[tid + stride];
                const uint oi = s_idx[tid + stride];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) dst[o] = (p.op == 5u) ? static_cast<float>(s_idx[0]) : s_val[0];
    } else if (p.op == 3u || p.op == 6u) {
        float best = INFINITY;
        uint bidx = 0u;
        for (uint r = tid; r < p.reduce_len; r += 128u) {
            const float v = __ldg(src + base + r);
            if (v < best) { best = v; bidx = r; }
        }
        s_val[tid] = best;
        s_idx[tid] = bidx;
        __syncthreads();
        for (uint stride = 64u; stride > 0u; stride >>= 1) {
            if (tid < stride) {
                const float ov = s_val[tid + stride];
                const uint oi = s_idx[tid + stride];
                if (ov < s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) dst[o] = (p.op == 6u) ? static_cast<float>(s_idx[0]) : s_val[0];
    } else if (p.op == 4u) {
        float lmax = -INFINITY;
        for (uint r = tid; r < p.reduce_len; r += 128u) lmax = fmaxf(lmax, __ldg(src + base + r));
        s_val[tid] = lmax;
        __syncthreads();
        for (uint stride = 64u; stride > 0u; stride >>= 1) {
            if (tid < stride) s_val[tid] = fmaxf(s_val[tid], s_val[tid + stride]);
            __syncthreads();
        }
        const float rmax = s_val[0];
        float lsum = 0.0f;
        for (uint r = tid; r < p.reduce_len; r += 128u) lsum += expf(__ldg(src + base + r) - rmax);
        s_val[tid] = lsum;
        __syncthreads();
        for (uint stride = 64u; stride > 0u; stride >>= 1) {
            if (tid < stride) s_val[tid] += s_val[tid + stride];
            __syncthreads();
        }
        if (tid == 0u) dst[o] = rmax + logf(s_val[0]);
    }
}

// Deterministic two-stage multi-SM inner==1 reduction (`clade:DES-539` §3).
// Eliminates the 1-block 0.5%-occupancy bottleneck on wide GPUs (e.g. 188-SM Blackwell) for
// global/low-outer reductions (`outer <= 64, reduce_len >= 8192`) across all 7 ReduceOp variants
// with zero `atomicAdd` non-determinism.
// `p.inner` carries `num_chunks` (2..=256).
TENSA_KERNEL prim_reduce_inner1_stage1_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* partial,
    const ReduceParams p
) {
    const uint c = blockIdx.x;
    const uint o = blockIdx.y;
    const uint num_chunks = p.inner;
    if (c >= num_chunks || o >= p.outer) return;
    const uint tid = threadIdx.x;
    const ulong base = static_cast<ulong>(o) * p.reduce_len;
    const uint chunk_len = (p.reduce_len + num_chunks - 1u) / num_chunks;
    const uint r_start = c * chunk_len;
    const uint r_end = min(r_start + chunk_len, p.reduce_len);
    const ulong out_slot = (static_cast<ulong>(o) * num_chunks + c) * 2ull;

    __shared__ float s_v0[256];
    __shared__ float s_v1[256];
    __shared__ uint s_idx[256];

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint r = r_start + tid; r < r_end; r += 256u) acc += __ldg(src + base + r);
        s_v0[tid] = acc;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) s_v0[tid] += s_v0[tid + s];
            __syncthreads();
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ull] = 0.0f;
        }
    } else if (p.op == 2u || p.op == 5u) {
        float best = -INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint r = r_start + tid; r < r_end; r += 256u) {
            const float v = __ldg(src + base + r);
            if (v > best || (v == best && r < bidx)) { best = v; bidx = r; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                const float ov = s_v0[tid + s];
                const uint oi = s_idx[tid + s];
                if (ov > s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ull] = __uint_as_float(s_idx[0]);
        }
    } else if (p.op == 3u || p.op == 6u) {
        float best = INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint r = r_start + tid; r < r_end; r += 256u) {
            const float v = __ldg(src + base + r);
            if (v < best || (v == best && r < bidx)) { best = v; bidx = r; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                const float ov = s_v0[tid + s];
                const uint oi = s_idx[tid + s];
                if (ov < s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ull] = __uint_as_float(s_idx[0]);
        }
    } else if (p.op == 4u) {
        // Single-pass online (m, s) reduction for LogSumExp.
        float lm = -INFINITY;
        float ls = 0.0f;
        for (uint r = r_start + tid; r < r_end; r += 256u) {
            const float v = __ldg(src + base + r);
            if (v > lm) {
                ls = (lm == -INFINITY) ? 1.0f : (ls * expf(lm - v) + 1.0f);
                lm = v;
            } else if (lm != -INFINITY) {
                ls += expf(v - lm);
            }
        }
        s_v0[tid] = lm;
        s_v1[tid] = ls;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                const float m0 = s_v0[tid], e0 = s_v1[tid];
                const float m1 = s_v0[tid + s], e1 = s_v1[tid + s];
                if (m1 > m0) {
                    s_v0[tid] = m1;
                    s_v1[tid] = (m0 == -INFINITY) ? e1 : (e1 + e0 * expf(m0 - m1));
                } else if (m0 != -INFINITY) {
                    s_v1[tid] = (m1 == -INFINITY) ? e0 : (e0 + e1 * expf(m1 - m0));
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ull] = s_v1[0];
        }
    }
}

TENSA_KERNEL prim_reduce_inner1_stage2_f32(
    TENSA_GRID_PARAM,
    const float* partial,
    float* dst,
    const ReduceParams p
) {
    const uint o = blockIdx.x;
    const uint num_chunks = p.inner;
    if (o >= p.outer) return;
    const uint tid = threadIdx.x;
    const ulong base = static_cast<ulong>(o) * num_chunks * 2ull;

    __shared__ float s_v0[256];
    __shared__ float s_v1[256];
    __shared__ uint s_idx[256];

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint c = tid; c < num_chunks; c += 256u) acc += partial[base + c * 2u];
        s_v0[tid] = acc;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) s_v0[tid] += s_v0[tid + s];
            __syncthreads();
        }
        if (tid == 0u) {
            dst[o] = (p.op == 1u) ? (s_v0[0] / static_cast<float>(p.reduce_len)) : s_v0[0];
        }
    } else if (p.op == 2u || p.op == 5u) {
        float best = -INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint c = tid; c < num_chunks; c += 256u) {
            const float v = partial[base + c * 2u];
            const uint idx = __float_as_uint(partial[base + c * 2u + 1u]);
            if (v > best || (v == best && idx < bidx)) { best = v; bidx = idx; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                const float ov = s_v0[tid + s];
                const uint oi = s_idx[tid + s];
                if (ov > s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) dst[o] = (p.op == 5u) ? static_cast<float>(s_idx[0]) : s_v0[0];
    } else if (p.op == 3u || p.op == 6u) {
        float best = INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint c = tid; c < num_chunks; c += 256u) {
            const float v = partial[base + c * 2u];
            const uint idx = __float_as_uint(partial[base + c * 2u + 1u]);
            if (v < best || (v == best && idx < bidx)) { best = v; bidx = idx; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                const float ov = s_v0[tid + s];
                const uint oi = s_idx[tid + s];
                if (ov < s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) dst[o] = (p.op == 6u) ? static_cast<float>(s_idx[0]) : s_v0[0];
    } else if (p.op == 4u) {
        float lm = -INFINITY;
        float ls = 0.0f;
        for (uint c = tid; c < num_chunks; c += 256u) {
            const float m1 = partial[base + c * 2u];
            const float e1 = partial[base + c * 2u + 1u];
            if (m1 > lm) {
                ls = (lm == -INFINITY) ? e1 : (e1 + ls * expf(lm - m1));
                lm = m1;
            } else if (lm != -INFINITY && m1 != -INFINITY) {
                ls += e1 * expf(m1 - lm);
            }
        }
        s_v0[tid] = lm;
        s_v1[tid] = ls;
        __syncthreads();
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                const float m0 = s_v0[tid], e0 = s_v1[tid];
                const float m1 = s_v0[tid + s], e1 = s_v1[tid + s];
                if (m1 > m0) {
                    s_v0[tid] = m1;
                    s_v1[tid] = (m0 == -INFINITY) ? e1 : (e1 + e0 * expf(m0 - m1));
                } else if (m0 != -INFINITY && m1 != -INFINITY) {
                    s_v1[tid] = e0 + e1 * expf(m1 - m0);
                }
            }
            __syncthreads();
        }
        if (tid == 0u) dst[o] = s_v0[0] + logf(s_v1[0]);
    }
}

TENSA_KERNEL prim_im2col_2d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* col,
    const Im2Col2dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint col_rows = p.c_in * p.kh * p.kw;
    const uint out_hw = p.h_out * p.w_out;
    const uint col_cols = p.batch * out_hw;
    const ulong total = static_cast<ulong>(col_rows) * col_cols;
    if (static_cast<ulong>(gid) >= total) return;

    const uint col_c = gid % col_cols;
    const uint col_r = gid / col_cols;

    const uint n = col_c / out_hw;
    const uint rem_hw = col_c % out_hw;
    const uint oh = rem_hw / p.w_out;
    const uint ow = rem_hw % p.w_out;

    const uint kw_i = col_r % p.kw;
    const uint rem_ck = col_r / p.kw;
    const uint kh_i = rem_ck % p.kh;
    const uint c = rem_ck / p.kh;

    const int ih = static_cast<int>(oh * p.sh + kh_i * p.dh) - static_cast<int>(p.ph);
    const int iw = static_cast<int>(ow * p.sw + kw_i * p.dw) - static_cast<int>(p.pw);
    if (ih >= 0 && ih < static_cast<int>(p.h_in) && iw >= 0 && iw < static_cast<int>(p.w_in)) {
        const ulong x_idx = ((static_cast<ulong>(n) * p.c_in + c) * p.h_in + ih) * p.w_in + iw;
        col[gid] = __ldg(x + x_idx);
    } else {
        col[gid] = 0.0f;
    }
}

TENSA_KERNEL prim_col2im_2d_f32(
    TENSA_GRID_PARAM,
    const float* col,
    float* dx,
    const Im2Col2dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.c_in * p.h_in * p.w_in;
    if (static_cast<ulong>(gid) >= total) return;

    const uint iw = gid % p.w_in;
    uint tmp = gid / p.w_in;
    const uint ih = tmp % p.h_in;
    tmp /= p.h_in;
    const uint c = tmp % p.c_in;
    const uint n = tmp / p.c_in;

    const uint out_hw = p.h_out * p.w_out;
    const uint col_cols = p.batch * out_hw;
    const uint n_base = n * out_hw;
    const uint c_k_base = c * p.kh * p.kw;

    float acc = 0.0f;
    for (uint kh_i = 0u; kh_i < p.kh; ++kh_i) {
        const int h_num = static_cast<int>(ih + p.ph) - static_cast<int>(kh_i * p.dh);
        if (h_num < 0 || (static_cast<uint>(h_num) % p.sh) != 0u) continue;
        const uint oh = static_cast<uint>(h_num) / p.sh;
        if (oh >= p.h_out) continue;
        for (uint kw_i = 0u; kw_i < p.kw; ++kw_i) {
            const int w_num = static_cast<int>(iw + p.pw) - static_cast<int>(kw_i * p.dw);
            if (w_num < 0 || (static_cast<uint>(w_num) % p.sw) != 0u) continue;
            const uint ow = static_cast<uint>(w_num) / p.sw;
            if (ow >= p.w_out) continue;
            const uint col_r = c_k_base + kh_i * p.kw + kw_i;
            const uint col_c = n_base + oh * p.w_out + ow;
            acc += __ldg(col + static_cast<ulong>(col_r) * col_cols + col_c);
        }
    }
    dx[gid] = acc;
}

TENSA_KERNEL prim_bmm_strided_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    const StridedBmmParams p
) {
    const uint bh = blockIdx.z;
    if (bh >= p.batch * p.heads) return;
    const uint bi = bh / p.heads;
    const uint hi = bh % p.heads;
    const uint row = blockIdx.y * 16u + threadIdx.y;
    const uint col = blockIdx.x * 16u + threadIdx.x;

    const ulong a_base = static_cast<ulong>(bi) * p.a_batch_stride + static_cast<ulong>(hi) * p.a_head_stride;
    const ulong b_base = static_cast<ulong>(bi) * p.b_batch_stride + static_cast<ulong>(hi) * p.b_head_stride;
    const ulong c_base = static_cast<ulong>(bi) * p.c_batch_stride + static_cast<ulong>(hi) * p.c_head_stride;

    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    float acc = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        const uint ka = k0 + threadIdx.x;
        if (row < p.m && ka < p.k) {
            const ulong a_idx = (p.trans_a != 0u)
                ? (a_base + static_cast<ulong>(ka) * p.a_row_stride + row)
                : (a_base + static_cast<ulong>(row) * p.a_row_stride + ka);
            sA[threadIdx.y][threadIdx.x] = __ldg(a + a_idx);
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        const uint kb = k0 + threadIdx.y;
        if (kb < p.k && col < p.n) {
            const ulong b_idx = (p.trans_b != 0u)
                ? (b_base + static_cast<ulong>(col) * p.b_row_stride + kb)
                : (b_base + static_cast<ulong>(kb) * p.b_row_stride + col);
            sB[threadIdx.y][threadIdx.x] = __ldg(b + b_idx);
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        __syncthreads();
    }

    if (row < p.m && col < p.n) {
        const ulong c_idx = c_base + static_cast<ulong>(row) * p.c_row_stride + col;
        float val = p.alpha * acc;
        if (p.beta != 0.0f) val = fmaf(p.beta, c[c_idx], val);
        c[c_idx] = val;
    }
}

TENSA_KERNEL prim_bmm_nt_bias_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    const float* bias,
    float* c,
    const BmmParams p
) {
    const uint row = blockIdx.y * 16u + threadIdx.y;
    const uint col = blockIdx.x * 16u + threadIdx.x;
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        const uint ka = k0 + threadIdx.x;
        sA[threadIdx.y][threadIdx.x] = (row < p.m && ka < p.k)
            ? __ldg(a + static_cast<ulong>(row) * p.k + ka) : 0.0f;
        const uint kb = k0 + threadIdx.y;
        sB[threadIdx.y][threadIdx.x] = (kb < p.k && col < p.n)
            ? __ldg(b + static_cast<ulong>(col) * p.k + kb) : 0.0f;
        __syncthreads();
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        __syncthreads();
    }
    if (row < p.m && col < p.n) {
        c[static_cast<ulong>(row) * p.n + col] = p.alpha * acc + __ldg(bias + col);
    }
}

// ============================================================================
// Native BF16 Batched GEMM / Linear+Bias / Strided-BMM Fallback Kernels
// (FP32 accumulation; SM80+ large shapes dispatch directly to cuBLASLt BF16 TC)
// ============================================================================

template <bool OUT_BF16>
__device__ __forceinline__ void prim_bmm_bf16_impl(
    const bf16_t* a,
    const bf16_t* b,
    void* c_void,
    const BmmParams p
) {
    const uint bi = blockIdx.z;
    if (bi >= p.batch) return;
    const uint row = blockIdx.y * 16u + threadIdx.y;
    const uint col = blockIdx.x * 16u + threadIdx.x;

    const ulong a_batch = static_cast<ulong>(bi) * p.m * p.k;
    const ulong b_batch = static_cast<ulong>(bi) * p.k * p.n;
    const ulong c_batch = static_cast<ulong>(bi) * p.m * p.n;

    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    float acc = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        const uint ka = k0 + threadIdx.x;
        if (row < p.m && ka < p.k) {
            const ulong a_idx = (p.trans_a != 0u)
                ? (a_batch + static_cast<ulong>(ka) * p.m + row)
                : (a_batch + static_cast<ulong>(row) * p.k + ka);
            sA[threadIdx.y][threadIdx.x] = bf16_to_f32(__ldg(a + a_idx));
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        const uint kb = k0 + threadIdx.y;
        if (kb < p.k && col < p.n) {
            const ulong b_idx = (p.trans_b != 0u)
                ? (b_batch + static_cast<ulong>(col) * p.k + kb)
                : (b_batch + static_cast<ulong>(kb) * p.n + col);
            sB[threadIdx.y][threadIdx.x] = bf16_to_f32(__ldg(b + b_idx));
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) {
            acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < p.m && col < p.n) {
        const ulong c_idx = c_batch + static_cast<ulong>(row) * p.n + col;
        float val = p.alpha * acc;
        if constexpr (OUT_BF16) {
            bf16_t* c = reinterpret_cast<bf16_t*>(c_void);
            if (p.beta != 0.0f) val = fmaf(p.beta, bf16_to_f32(c[c_idx]), val);
            c[c_idx] = f32_to_bf16(val);
        } else {
            float* c = reinterpret_cast<float*>(c_void);
            if (p.beta != 0.0f) val = fmaf(p.beta, c[c_idx], val);
            c[c_idx] = val;
        }
    }
}

TENSA_KERNEL prim_bmm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* c,
    const BmmParams p
) {
    prim_bmm_bf16_impl<true>(a, b, c, p);
}

TENSA_KERNEL prim_bmm_bf16_f32(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    float* c,
    const BmmParams p
) {
    prim_bmm_bf16_impl<false>(a, b, c, p);
}

template <bool OUT_BF16>
__device__ __forceinline__ void prim_bmm_nt_bias_bf16_impl(
    const bf16_t* a,
    const bf16_t* b,
    const void* bias_void,
    void* c_void,
    const BmmParams p
) {
    const uint row = blockIdx.y * 16u + threadIdx.y;
    const uint col = blockIdx.x * 16u + threadIdx.x;
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        const uint ka = k0 + threadIdx.x;
        sA[threadIdx.y][threadIdx.x] = (row < p.m && ka < p.k)
            ? bf16_to_f32(__ldg(a + static_cast<ulong>(row) * p.k + ka)) : 0.0f;
        const uint kb = k0 + threadIdx.y;
        sB[threadIdx.y][threadIdx.x] = (kb < p.k && col < p.n)
            ? bf16_to_f32(__ldg(b + static_cast<ulong>(col) * p.k + kb)) : 0.0f;
        __syncthreads();
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        __syncthreads();
    }
    if (row < p.m && col < p.n) {
        const ulong c_idx = static_cast<ulong>(row) * p.n + col;
        if constexpr (OUT_BF16) {
            const float bv = bf16_to_f32(__ldg(reinterpret_cast<const bf16_t*>(bias_void) + col));
            reinterpret_cast<bf16_t*>(c_void)[c_idx] = f32_to_bf16(p.alpha * acc + bv);
        } else {
            const float bv = __ldg(reinterpret_cast<const float*>(bias_void) + col);
            reinterpret_cast<float*>(c_void)[c_idx] = p.alpha * acc + bv;
        }
    }
}

TENSA_KERNEL prim_bmm_nt_bias_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* bias,
    bf16_t* c,
    const BmmParams p
) {
    prim_bmm_nt_bias_bf16_impl<true>(a, b, bias, c, p);
}

TENSA_KERNEL prim_bmm_nt_bias_bf16_f32(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const float* bias,
    float* c,
    const BmmParams p
) {
    prim_bmm_nt_bias_bf16_impl<false>(a, b, bias, c, p);
}

template <bool OUT_BF16>
__device__ __forceinline__ void prim_bmm_strided_bf16_impl(
    const bf16_t* a,
    const bf16_t* b,
    void* c_void,
    const StridedBmmParams p
) {
    const uint bh = blockIdx.z;
    if (bh >= p.batch * p.heads) return;
    const uint bi = bh / p.heads;
    const uint hi = bh % p.heads;
    const uint row = blockIdx.y * 16u + threadIdx.y;
    const uint col = blockIdx.x * 16u + threadIdx.x;

    const ulong a_base = static_cast<ulong>(bi) * p.a_batch_stride + static_cast<ulong>(hi) * p.a_head_stride;
    const ulong b_base = static_cast<ulong>(bi) * p.b_batch_stride + static_cast<ulong>(hi) * p.b_head_stride;
    const ulong c_base = static_cast<ulong>(bi) * p.c_batch_stride + static_cast<ulong>(hi) * p.c_head_stride;

    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    float acc = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        const uint ka = k0 + threadIdx.x;
        if (row < p.m && ka < p.k) {
            const ulong a_idx = (p.trans_a != 0u)
                ? (a_base + static_cast<ulong>(ka) * p.a_row_stride + row)
                : (a_base + static_cast<ulong>(row) * p.a_row_stride + ka);
            sA[threadIdx.y][threadIdx.x] = bf16_to_f32(__ldg(a + a_idx));
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        const uint kb = k0 + threadIdx.y;
        if (kb < p.k && col < p.n) {
            const ulong b_idx = (p.trans_b != 0u)
                ? (b_base + static_cast<ulong>(col) * p.b_row_stride + kb)
                : (b_base + static_cast<ulong>(kb) * p.b_row_stride + col);
            sB[threadIdx.y][threadIdx.x] = bf16_to_f32(__ldg(b + b_idx));
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        __syncthreads();
    }

    if (row < p.m && col < p.n) {
        const ulong c_idx = c_base + static_cast<ulong>(row) * p.c_row_stride + col;
        float val = p.alpha * acc;
        if constexpr (OUT_BF16) {
            bf16_t* c = reinterpret_cast<bf16_t*>(c_void);
            if (p.beta != 0.0f) val = fmaf(p.beta, bf16_to_f32(c[c_idx]), val);
            c[c_idx] = f32_to_bf16(val);
        } else {
            float* c = reinterpret_cast<float*>(c_void);
            if (p.beta != 0.0f) val = fmaf(p.beta, c[c_idx], val);
            c[c_idx] = val;
        }
    }
}

TENSA_KERNEL prim_bmm_strided_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* c,
    const StridedBmmParams p
) {
    prim_bmm_strided_bf16_impl<true>(a, b, c, p);
}

TENSA_KERNEL prim_bmm_strided_bf16_f32(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    float* c,
    const StridedBmmParams p
) {
    prim_bmm_strided_bf16_impl<false>(a, b, c, p);
}
