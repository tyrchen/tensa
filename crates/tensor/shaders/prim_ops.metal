#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

typedef ushort bf16_t;

static inline float bf16_to_f32(bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

static inline bf16_t f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return bf16_t((u >> 16) | 0x0040u);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return bf16_t(u >> 16);
}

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

kernel void prim_strided_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant StridedCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.numel) return;
    uint rem = gid;
    ulong off = ulong(p.offset);
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        off += ulong(coord) * ulong(p.strides[d]);
    }
    dst[gid] = src[off];
}

static inline float eval_unary(float x, uint op, float alpha, float beta) {
    switch (op) {
        case 0u:  return -x;
        case 1u:  return fabs(x);
        case 2u:  return precise::exp(x);
        case 3u:  return precise::log(x);
        case 4u:  return precise::sqrt(x);
        case 5u:  return precise::rsqrt(x);
        case 6u:  return precise::sin(x);
        case 7u:  return precise::cos(x);
        case 8u:  return precise::tanh(clamp(x, -20.0f, 20.0f));
        case 9u:  return (x >= -80.0f) ? (1.0f / (1.0f + precise::exp(-x))) : 0.0f;
        case 10u: {
            float sig = (x >= -80.0f) ? (1.0f / (1.0f + precise::exp(-x))) : 0.0f;
            return x * sig;
        }
        case 11u: {
            const float c = 0.7978845608f;
            float inner = clamp(c * fma(0.044715f, x * x * x, x), -15.0f, 15.0f);
            return 0.5f * x * (1.0f + precise::tanh(inner));
        }
        case 12u: return max(x, 0.0f);
        case 13u: return (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
        case 14u: return 1.0f / x;
        case 15u: return x * x;
        case 16u: return floor(x);
        case 17u: return ceil(x);
        case 18u: return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
        case 19u: return clamp(x, alpha, beta);
        case 20u: return fma(x, alpha, beta);
        case 21u: return alpha;
        default:  return x;
    }
}

kernel void prim_unary_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant UnaryParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    dst[gid] = eval_unary(src[gid], p.op, p.alpha, p.beta);
}

static inline float eval_binary(float a, float b, uint op) {
    switch (op) {
        case 0u:  return a + b;
        case 1u:  return a - b;
        case 2u:  return a * b;
        case 3u:  return a / b;
        case 4u:  return pow(a, b);
        case 5u:  return max(a, b);
        case 6u:  return min(a, b);
        case 7u:  return (a == b) ? 1.0f : 0.0f;
        case 8u:  return (a != b) ? 1.0f : 0.0f;
        case 9u:  return (a < b) ? 1.0f : 0.0f;
        case 10u: return (a <= b) ? 1.0f : 0.0f;
        case 11u: return (a > b) ? 1.0f : 0.0f;
        case 12u: return (a >= b) ? 1.0f : 0.0f;
        default:  return a + b;
    }
}

kernel void prim_binary_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant BinaryBroadcastParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.numel) return;
    if (p.is_contig_same != 0u) {
        dst[gid] = eval_binary(a[ulong(p.a_offset) + gid], b[ulong(p.b_offset) + gid], p.op);
        return;
    }
    uint rem = gid;
    ulong oa = ulong(p.a_offset);
    ulong ob = ulong(p.b_offset);
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        oa += ulong(coord) * ulong(p.a_strides[d]);
        ob += ulong(coord) * ulong(p.b_strides[d]);
    }
    dst[gid] = eval_binary(a[oa], b[ob], p.op);
}

/// Op: 0=Sum, 1=Mean, 2=Max, 3=Min, 4=LogSumExp, 5=ArgMax (as f32), 6=ArgMin (as f32)
kernel void prim_reduce_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.outer * p.inner;
    if (gid >= total) return;
    uint o = gid / p.inner;
    uint i = gid % p.inner;
    ulong base = ulong(o) * ulong(p.reduce_len) * ulong(p.inner) + ulong(i);
    ulong stride = ulong(p.inner);

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint r = 0u; r < p.reduce_len; ++r) {
            acc += src[base + ulong(r) * stride];
        }
        dst[gid] = (p.op == 1u) ? (acc / float(p.reduce_len)) : acc;
    } else if (p.op == 2u || p.op == 5u) {
        float best = src[base];
        uint best_idx = 0u;
        for (uint r = 1u; r < p.reduce_len; ++r) {
            float v = src[base + ulong(r) * stride];
            if (v > best) { best = v; best_idx = r; }
        }
        dst[gid] = (p.op == 5u) ? float(best_idx) : best;
    } else if (p.op == 3u || p.op == 6u) {
        float best = src[base];
        uint best_idx = 0u;
        for (uint r = 1u; r < p.reduce_len; ++r) {
            float v = src[base + ulong(r) * stride];
            if (v < best) { best = v; best_idx = r; }
        }
        dst[gid] = (p.op == 6u) ? float(best_idx) : best;
    } else if (p.op == 4u) {
        float m = src[base];
        for (uint r = 1u; r < p.reduce_len; ++r) {
            m = max(m, src[base + ulong(r) * stride]);
        }
        float s = 0.0f;
        for (uint r = 0u; r < p.reduce_len; ++r) {
            s += precise::exp(src[base + ulong(r) * stride] - m);
        }
        dst[gid] = m + precise::log(s);
    }
}

kernel void prim_softmax_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant SoftmaxParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint r [[threadgroup_position_in_grid]]
) {
    if (r >= p.rows) return;
    ulong base = ulong(r) * ulong(p.cols);
    threadgroup float sg_buf[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float lmax = -INFINITY;
    for (uint j = tid; j < p.cols; j += 256u) {
        lmax = max(lmax, src[base + j]);
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -INFINITY);
        if (lane == 0u) sg_buf[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = sg_buf[0];

    float lsum = 0.0f;
    for (uint j = tid; j < p.cols; j += 256u) {
        lsum += precise::exp(src[base + j] - rmax);
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rsum = sg_buf[0];
    float lse = rmax + precise::log(rsum);
    float inv_sum = 1.0f / rsum;

    for (uint j = tid; j < p.cols; j += 256u) {
        float v = src[base + j];
        dst[base + j] = (p.log_mode != 0u) ? (v - lse) : (precise::exp(v - rmax) * inv_sum);
    }
}

kernel void prim_where_f32(
    device const float* cond [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant WhereParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.numel) return;
    uint rem = gid;
    ulong oc = ulong(p.c_offset);
    ulong oa = ulong(p.a_offset);
    ulong ob = ulong(p.b_offset);
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        uint dim = p.shape[d];
        uint coord = rem % dim;
        rem /= dim;
        oc += ulong(coord) * ulong(p.c_strides[d]);
        oa += ulong(coord) * ulong(p.a_strides[d]);
        ob += ulong(coord) * ulong(p.b_strides[d]);
    }
    dst[gid] = (cond[oc] != 0.0f) ? a[oa] : b[ob];
}

kernel void prim_cast_f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(src[gid]);
}

kernel void prim_cast_bf16_to_f32(
    device const bf16_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bf16_to_f32(src[gid]);
}

kernel void prim_cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = half(src[gid]);
}

kernel void prim_cast_f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}

static inline uint4 philox4x32_10_gpu(uint k0, uint k1, ulong counter) {
    uint c0 = uint(counter & 0xFFFFFFFFul);
    uint c1 = uint(counter >> 32);
    uint c2 = 0u;
    uint c3 = 0u;
    for (uint r = 0u; r < 10u; ++r) {
        ulong p0 = ulong(0xD2511F53u) * ulong(c0);
        ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);
        uint n0 = uint(p1 >> 32) ^ c1 ^ k0;
        uint n1 = uint(p1 & 0xFFFFFFFFul);
        uint n2 = uint(p0 >> 32) ^ c3 ^ k1;
        uint n3 = uint(p0 & 0xFFFFFFFFul);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return uint4(c0, c1, c2, c3);
}

static inline float u32_to_u01(uint x) {
    return (float(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

kernel void prim_philox_rng_f32(
    device float* dst [[buffer(0)]],
    constant PhiloxParams& p [[buffer(1)]],
    uint block_id [[thread_position_in_grid]]
) {
    uint base = block_id * 4u;
    if (base >= p.count) return;
    ulong off = (ulong(p.off_hi) << 32) | ulong(p.off_lo);
    uint4 w = philox4x32_10_gpu(p.seed_lo, p.seed_hi, off + ulong(block_id));
    float vals[4];
    if (p.mode == 0u) {
        float span = p.p1 - p.p0;
        vals[0] = p.p0 + u32_to_u01(w.x) * span;
        vals[1] = p.p0 + u32_to_u01(w.y) * span;
        vals[2] = p.p0 + u32_to_u01(w.z) * span;
        vals[3] = p.p0 + u32_to_u01(w.w) * span;
    } else if (p.mode == 1u) {
        float u0 = u32_to_u01(w.x);
        float u1 = u32_to_u01(w.y);
        float u2 = u32_to_u01(w.z);
        float u3 = u32_to_u01(w.w);
        float r0 = precise::sqrt(-2.0f * precise::log(u0));
        float t0 = 6.28318530718f * u1;
        float r1 = precise::sqrt(-2.0f * precise::log(u2));
        float t1 = 6.28318530718f * u3;
        vals[0] = p.p0 + p.p1 * (r0 * precise::cos(t0));
        vals[1] = p.p0 + p.p1 * (r0 * precise::sin(t0));
        vals[2] = p.p0 + p.p1 * (r1 * precise::cos(t1));
        vals[3] = p.p0 + p.p1 * (r1 * precise::sin(t1));
    } else {
        vals[0] = (u32_to_u01(w.x) < p.p0) ? p.p1 : 0.0f;
        vals[1] = (u32_to_u01(w.y) < p.p0) ? p.p1 : 0.0f;
        vals[2] = (u32_to_u01(w.z) < p.p0) ? p.p1 : 0.0f;
        vals[3] = (u32_to_u01(w.w) < p.p0) ? p.p1 : 0.0f;
    }
    for (uint i = 0u; i < 4u; ++i) {
        if (base + i < p.count) dst[base + i] = vals[i];
    }
}

kernel void prim_index_select_f32(
    device const float* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant IndexSelectParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.outer) * ulong(p.idx_len) * ulong(p.inner);
    if (ulong(gid) >= total) return;
    uint inner_i = gid % p.inner;
    uint tmp = gid / p.inner;
    uint idx_pos = tmp % p.idx_len;
    uint o = tmp / p.idx_len;
    int s_idx = indices[idx_pos];
    if (s_idx >= 0 && uint(s_idx) < p.src_dim) {
        ulong src_off = (ulong(o) * ulong(p.src_dim) + ulong(uint(s_idx))) * ulong(p.inner) + ulong(inner_i);
        dst[gid] = src[src_off];
    } else {
        dst[gid] = 0.0f;
    }
}

/// Zero-atomic deterministic scatter-add along axis: parallel over `(outer, inner)`.
kernel void prim_scatter_add_f32(
    device const float* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant IndexSelectParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.outer * p.inner;
    if (gid >= total) return;
    uint o = gid / p.inner;
    uint inner_i = gid % p.inner;
    for (uint k = 0u; k < p.idx_len; ++k) {
        int d_idx = indices[k];
        if (d_idx >= 0 && uint(d_idx) < p.src_dim) {
            ulong s_off = (ulong(o) * ulong(p.idx_len) + ulong(k)) * ulong(p.inner) + ulong(inner_i);
            ulong d_off = (ulong(o) * ulong(p.src_dim) + ulong(uint(d_idx))) * ulong(p.inner) + ulong(inner_i);
            dst[d_off] += src[s_off];
        }
    }
}

kernel void prim_gather_f32(
    device const float* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GatherParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.outer) * ulong(p.idx_dim) * ulong(p.inner);
    if (ulong(gid) >= total) return;
    uint inner_i = gid % p.inner;
    uint tmp = gid / p.inner;
    uint o = tmp / p.idx_dim;
    int s_idx = indices[gid];
    if (s_idx >= 0 && uint(s_idx) < p.src_dim) {
        ulong s_off = (ulong(o) * ulong(p.src_dim) + ulong(uint(s_idx))) * ulong(p.inner) + ulong(inner_i);
        dst[gid] = src[s_off];
    } else {
        dst[gid] = 0.0f;
    }
}

/// Apple Silicon hardware `simdgroup_float8x8` 32x32x16 Batched FP32 GEMM:
/// `C[b, m, n] = beta * C + alpha * op(A[b]) @ op(B[b])`.
/// Grid (threadgroups): (ceil(n/32), ceil(m/32), batch), TG: (128, 1, 1) (4 simdgroups).
kernel void prim_bmm_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    uint batch = tgid.z;
    if (batch >= p.batch) return;

    uint bm = tgid.y * 32u;
    uint bn = tgid.x * 32u;
    uint sg_row = (sgid >> 1) * 16u;
    uint sg_col = (sgid & 1u) * 16u;

    ulong a_batch = ulong(batch) * ulong(p.m) * ulong(p.k);
    ulong b_batch = ulong(batch) * ulong(p.k) * ulong(p.n);
    ulong c_batch = ulong(batch) * ulong(p.m) * ulong(p.n);

    threadgroup float sA[32][20];
    threadgroup float sB[16][36];
    threadgroup float sC[32][36];

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        for (uint e = tid; e < 32u * 16u; e += 128u) {
            uint r = e >> 4;
            uint ck = e & 15u;
            uint gr = bm + r;
            uint gk = k0 + ck;
            float v = 0.0f;
            if (gr < p.m && gk < p.k) {
                ulong a_idx = (p.trans_a != 0u)
                    ? (a_batch + ulong(gk) * ulong(p.m) + ulong(gr))
                    : (a_batch + ulong(gr) * ulong(p.k) + ulong(gk));
                v = a[a_idx];
            }
            sA[r][ck] = v;
        }
        for (uint e = tid; e < 16u * 32u; e += 128u) {
            uint rk = e >> 5;
            uint cl = e & 31u;
            uint gk = k0 + rk;
            uint gc = bn + cl;
            float v = 0.0f;
            if (gk < p.k && gc < p.n) {
                ulong b_idx = (p.trans_b != 0u)
                    ? (b_batch + ulong(gc) * ulong(p.k) + ulong(gk))
                    : (b_batch + ulong(gk) * ulong(p.n) + ulong(gc));
                v = b[b_idx];
            }
            sB[rk][cl] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_row][kk], 20);
            simdgroup_load(a1, &sA[sg_row + 8u][kk], 20);
            simdgroup_load(b0, &sB[kk][sg_col], 36);
            simdgroup_load(b1, &sB[kk][sg_col + 8u], 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sC[sg_row][sg_col], 36);
    simdgroup_store(c01, &sC[sg_row][sg_col + 8u], 36);
    simdgroup_store(c10, &sC[sg_row + 8u][sg_col], 36);
    simdgroup_store(c11, &sC[sg_row + 8u][sg_col + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 32u * 32u; e += 128u) {
        uint r = e >> 5;
        uint cl = e & 31u;
        uint gr = bm + r;
        uint gc = bn + cl;
        if (gr < p.m && gc < p.n) {
            ulong c_idx = c_batch + ulong(gr) * ulong(p.n) + ulong(gc);
            float val = p.alpha * sC[r][cl];
            if (p.beta != 0.0f) val = fma(p.beta, c[c_idx], val);
            c[c_idx] = val;
        }
    }
}
