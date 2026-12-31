#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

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

kernel void prim_strided_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant StridedCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.numel) return;
    uint inner = p._pad;
    if (inner > 1u) {
        uint inner_i = gid % inner;
        uint rem = gid / inner;
        ulong off = ulong(p.offset) + ulong(inner_i);
        for (int d = int(p.rank) - 1; d >= 0; --d) {
            uint dim = p.shape[d];
            uint coord = rem % dim;
            rem /= dim;
            off += ulong(coord) * ulong(p.strides[d]);
        }
        dst[gid] = src[off];
        return;
    }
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
    uint base = gid * 4u;
    if (base >= p.count) return;
    if (base + 4u <= p.count) {
        float4 v = *(device const float4*)(src + base);
        float4 o;
        switch (p.op) {
            case 0u:  o = -v; break;
            case 1u:  o = fabs(v); break;
            case 12u: o = max(v, float4(0.0f)); break;
            case 15u: o = v * v; break;
            case 20u: o = fma(v, p.alpha, p.beta); break;
            case 21u: o = float4(p.alpha); break;
            default:
                o = float4(
                    eval_unary(v.x, p.op, p.alpha, p.beta),
                    eval_unary(v.y, p.op, p.alpha, p.beta),
                    eval_unary(v.z, p.op, p.alpha, p.beta),
                    eval_unary(v.w, p.op, p.alpha, p.beta)
                );
                break;
        }
        *(device float4*)(dst + base) = o;
        return;
    }
    for (uint i = base; i < p.count; ++i) {
        dst[i] = eval_unary(src[i], p.op, p.alpha, p.beta);
    }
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
        case 13u: { // SiluBwd: a = dy, b = x
            float sig = (b >= -80.0f) ? (1.0f / (1.0f + precise::exp(-b))) : 0.0f;
            return a * sig * fma(b, 1.0f - sig, 1.0f);
        }
        case 14u: { // GeluBwd: a = dy, b = x
            const float c = 0.7978845608f;
            const float k = 0.044715f;
            float x2 = b * b;
            float inner = clamp(c * fma(k * x2, b, b), -15.0f, 15.0f);
            float t = precise::tanh(inner);
            float sech2 = fma(-t, t, 1.0f);
            float d_inner = fma(3.0f * k * c, x2, c);
            return a * (0.5f * (1.0f + t) + 0.5f * b * sech2 * d_inner);
        }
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
    if (p.is_contig_same == 5u) {
        uint base = gid * 4u;
        if (base >= p.numel) return;
        if (base + 4u <= p.numel) {
            float4 av = *(device const float4*)(a + ulong(p.a_offset) + base);
            float4 bv = *(device const float4*)(b + ulong(p.b_offset) + base);
            float4 ov;
            switch (p.op) {
                case 0u: ov = av + bv; break;
                case 1u: ov = av - bv; break;
                case 2u: ov = av * bv; break;
                case 3u: ov = av / bv; break;
                case 5u: ov = max(av, bv); break;
                case 6u: ov = min(av, bv); break;
                default:
                    ov = float4(
                        eval_binary(av.x, bv.x, p.op),
                        eval_binary(av.y, bv.y, p.op),
                        eval_binary(av.z, bv.z, p.op),
                        eval_binary(av.w, bv.w, p.op)
                    );
                    break;
            }
            *(device float4*)(dst + base) = ov;
            return;
        }
        for (uint i = base; i < p.numel; ++i) {
            dst[i] = eval_binary(a[ulong(p.a_offset) + i], b[ulong(p.b_offset) + i], p.op);
        }
        return;
    }
    if (gid >= p.numel) return;
    if (p.is_contig_same == 1u) {
        dst[gid] = eval_binary(a[ulong(p.a_offset) + gid], b[ulong(p.b_offset) + gid], p.op);
        return;
    }
    if (p.is_contig_same == 2u) {
        // Trailing-dim contiguous broadcast: a[outer, inner] op b[inner]
        uint inner = p._pad0;
        dst[gid] = eval_binary(a[ulong(p.a_offset) + gid], b[ulong(p.b_offset) + (gid % inner)], p.op);
        return;
    }
    if (p.is_contig_same == 3u) {
        // Row-scalar broadcast: a[outer, inner] op b[outer, 1]
        uint inner = p._pad0;
        dst[gid] = eval_binary(a[ulong(p.a_offset) + gid], b[ulong(p.b_offset) + (gid / inner)], p.op);
        return;
    }
    if (p.is_contig_same == 4u) {
        // Middle-axis broadcast (incl. strided narrow rows): a[B, S, D] op b[B, 1, D]
        uint inner = p._pad0;
        uint mid_s = p._pad1;
        uint d = gid % inner;
        uint o = (gid / inner) / mid_s;
        ulong ob = ulong(p.b_offset) + ulong(o) * ulong(p.b_strides[0]) + ulong(d);
        dst[gid] = eval_binary(a[ulong(p.a_offset) + gid], b[ob], p.op);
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

/// 2D coalesced column Sum/Mean reduction for `outer == 1, inner > 1` (e.g. Linear `d_bias`):
/// Grid `(ceil(inner / 16), 1, 1)`, TG `(128, 1, 1)` (8 row-workers x 16 cols).
kernel void prim_reduce_col_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint cl = tid & 15u;
    uint rw = tid >> 4;
    uint col = tgid * 16u + cl;
    float acc = 0.0f;
    if (col < p.inner) {
        for (uint r = rw; r < p.reduce_len; r += 8u) {
            acc += src[ulong(r) * ulong(p.inner) + ulong(col)];
        }
    }
    threadgroup float smem[8][16];
    smem[rw][cl] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rw == 0u && col < p.inner) {
        float sum = smem[0][cl] + smem[1][cl] + smem[2][cl] + smem[3][cl]
                  + smem[4][cl] + smem[5][cl] + smem[6][cl] + smem[7][cl];
        dst[col] = (p.op == 1u) ? (sum / float(p.reduce_len)) : sum;
    }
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

/// Coalesced threadgroup SIMD reduction for `inner == 1` (`[outer, reduce_len] -> [outer]`).
/// Grid: `(outer, 1, 1)` threadgroups, TG: `(128, 1, 1)` (4 simdgroups).
kernel void prim_reduce_inner1_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint o [[threadgroup_position_in_grid]]
) {
    if (o >= p.outer) return;
    ulong base = ulong(o) * ulong(p.reduce_len);
    threadgroup float sg_val[4];
    threadgroup uint sg_idx[4];
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint r = tid; r < p.reduce_len; r += 128u) {
            acc += src[base + r];
        }
        float s = simd_sum(acc);
        if (lane == 0u) sg_val[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sg_val[lane] : 0.0f);
            if (lane == 0u) dst[o] = (p.op == 1u) ? (tot / float(p.reduce_len)) : tot;
        }
    } else if (p.op == 2u || p.op == 5u) {
        float best = -INFINITY;
        uint bidx = 0u;
        for (uint r = tid; r < p.reduce_len; r += 128u) {
            float v = src[base + r];
            if (v > best) { best = v; bidx = r; }
        }
        float sm = simd_max(best);
        uint cand = (best == sm) ? bidx : 0xFFFFFFFFu;
        uint sidx = simd_min(cand);
        if (lane == 0u) { sg_val[sg] = sm; sg_idx[sg] = sidx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 4u) ? sg_val[lane] : -INFINITY;
            uint ix = (lane < 4u) ? sg_idx[lane] : 0xFFFFFFFFu;
            float gm = simd_max(v);
            uint gi = simd_min((v == gm) ? ix : 0xFFFFFFFFu);
            if (lane == 0u) dst[o] = (p.op == 5u) ? float(gi) : gm;
        }
    } else if (p.op == 3u || p.op == 6u) {
        float best = INFINITY;
        uint bidx = 0u;
        for (uint r = tid; r < p.reduce_len; r += 128u) {
            float v = src[base + r];
            if (v < best) { best = v; bidx = r; }
        }
        float sm = simd_min(best);
        uint cand = (best == sm) ? bidx : 0xFFFFFFFFu;
        uint sidx = simd_min(cand);
        if (lane == 0u) { sg_val[sg] = sm; sg_idx[sg] = sidx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 4u) ? sg_val[lane] : INFINITY;
            uint ix = (lane < 4u) ? sg_idx[lane] : 0xFFFFFFFFu;
            float gm = simd_min(v);
            uint gi = simd_min((v == gm) ? ix : 0xFFFFFFFFu);
            if (lane == 0u) dst[o] = (p.op == 6u) ? float(gi) : gm;
        }
    } else if (p.op == 4u) {
        float lmax = -INFINITY;
        for (uint r = tid; r < p.reduce_len; r += 128u) {
            lmax = max(lmax, src[base + r]);
        }
        float sm = simd_max(lmax);
        if (lane == 0u) sg_val[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = simd_max((lane < 4u) ? sg_val[lane] : -INFINITY);
            if (lane == 0u) sg_val[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = sg_val[0];
        float lsum = 0.0f;
        for (uint r = tid; r < p.reduce_len; r += 128u) {
            lsum += precise::exp(src[base + r] - rmax);
        }
        float ss = simd_sum(lsum);
        threadgroup float sg_sum[4];
        if (lane == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 4u) ? sg_sum[lane] : 0.0f);
            if (lane == 0u) dst[o] = rmax + precise::log(tot);
        }
    }
}

// Deterministic two-stage multi-TG inner==1 reduction (`clade:DES-539` §3).
// `p.inner` carries `num_chunks` (2..=256).
kernel void prim_reduce_inner1_stage1_f32(
    device const float* src [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint c = tgid.x;
    uint o = tgid.y;
    uint num_chunks = p.inner;
    if (c >= num_chunks || o >= p.outer) return;
    ulong base = ulong(o) * ulong(p.reduce_len);
    uint chunk_len = (p.reduce_len + num_chunks - 1u) / num_chunks;
    uint r_start = c * chunk_len;
    uint r_end = min(r_start + chunk_len, p.reduce_len);
    ulong out_slot = (ulong(o) * ulong(num_chunks) + ulong(c)) * 2ul;

    threadgroup float s_v0[256];
    threadgroup float s_v1[256];
    threadgroup uint s_idx[256];

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint r = r_start + tid; r < r_end; r += 256u) acc += src[base + r];
        s_v0[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) s_v0[tid] += s_v0[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ul] = 0.0f;
        }
    } else if (p.op == 2u || p.op == 5u) {
        float best = -INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint r = r_start + tid; r < r_end; r += 256u) {
            float v = src[base + r];
            if (v > best || (v == best && r < bidx)) { best = v; bidx = r; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = s_v0[tid + s];
                uint oi = s_idx[tid + s];
                if (ov > s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ul] = as_type<float>(s_idx[0]);
        }
    } else if (p.op == 3u || p.op == 6u) {
        float best = INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint r = r_start + tid; r < r_end; r += 256u) {
            float v = src[base + r];
            if (v < best || (v == best && r < bidx)) { best = v; bidx = r; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = s_v0[tid + s];
                uint oi = s_idx[tid + s];
                if (ov < s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ul] = as_type<float>(s_idx[0]);
        }
    } else if (p.op == 4u) {
        float lm = -INFINITY;
        float ls = 0.0f;
        for (uint r = r_start + tid; r < r_end; r += 256u) {
            float v = src[base + r];
            if (v > lm) {
                ls = (lm == -INFINITY) ? 1.0f : (ls * precise::exp(lm - v) + 1.0f);
                lm = v;
            } else if (lm != -INFINITY) {
                ls += precise::exp(v - lm);
            }
        }
        s_v0[tid] = lm;
        s_v1[tid] = ls;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float m0 = s_v0[tid], e0 = s_v1[tid];
                float m1 = s_v0[tid + s], e1 = s_v1[tid + s];
                if (m1 > m0) {
                    s_v0[tid] = m1;
                    s_v1[tid] = (m0 == -INFINITY) ? e1 : (e1 + e0 * precise::exp(m0 - m1));
                } else if (m0 != -INFINITY) {
                    s_v1[tid] = (m1 == -INFINITY) ? e0 : (e0 + e1 * precise::exp(m1 - m0));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            partial[out_slot] = s_v0[0];
            partial[out_slot + 1ul] = s_v1[0];
        }
    }
}

kernel void prim_reduce_inner1_stage2_f32(
    device const float* partial [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint o [[threadgroup_position_in_grid]]
) {
    uint num_chunks = p.inner;
    if (o >= p.outer) return;
    ulong base = ulong(o) * ulong(num_chunks) * 2ul;

    threadgroup float s_v0[256];
    threadgroup float s_v1[256];
    threadgroup uint s_idx[256];

    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint c = tid; c < num_chunks; c += 256u) acc += partial[base + c * 2u];
        s_v0[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) s_v0[tid] += s_v0[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) dst[o] = (p.op == 1u) ? (s_v0[0] / float(p.reduce_len)) : s_v0[0];
    } else if (p.op == 2u || p.op == 5u) {
        float best = -INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint c = tid; c < num_chunks; c += 256u) {
            float v = partial[base + c * 2u];
            uint idx = as_type<uint>(partial[base + c * 2u + 1u]);
            if (v > best || (v == best && idx < bidx)) { best = v; bidx = idx; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = s_v0[tid + s];
                uint oi = s_idx[tid + s];
                if (ov > s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) dst[o] = (p.op == 5u) ? float(s_idx[0]) : s_v0[0];
    } else if (p.op == 3u || p.op == 6u) {
        float best = INFINITY;
        uint bidx = 0xFFFFFFFFu;
        for (uint c = tid; c < num_chunks; c += 256u) {
            float v = partial[base + c * 2u];
            uint idx = as_type<uint>(partial[base + c * 2u + 1u]);
            if (v < best || (v == best && idx < bidx)) { best = v; bidx = idx; }
        }
        s_v0[tid] = best;
        s_idx[tid] = bidx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = s_v0[tid + s];
                uint oi = s_idx[tid + s];
                if (ov < s_v0[tid] || (ov == s_v0[tid] && oi < s_idx[tid])) {
                    s_v0[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) dst[o] = (p.op == 6u) ? float(s_idx[0]) : s_v0[0];
    } else if (p.op == 4u) {
        float lm = -INFINITY;
        float ls = 0.0f;
        for (uint c = tid; c < num_chunks; c += 256u) {
            float m1 = partial[base + c * 2u];
            float e1 = partial[base + c * 2u + 1u];
            if (m1 > lm) {
                ls = (lm == -INFINITY) ? e1 : (e1 + ls * precise::exp(lm - m1));
                lm = m1;
            } else if (lm != -INFINITY && m1 != -INFINITY) {
                ls += e1 * precise::exp(m1 - lm);
            }
        }
        s_v0[tid] = lm;
        s_v1[tid] = ls;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float m0 = s_v0[tid], e0 = s_v1[tid];
                float m1 = s_v0[tid + s], e1 = s_v1[tid + s];
                if (m1 > m0) {
                    s_v0[tid] = m1;
                    s_v1[tid] = (m0 == -INFINITY) ? e1 : (e1 + e0 * precise::exp(m0 - m1));
                } else if (m0 != -INFINITY && m1 != -INFINITY) {
                    s_v1[tid] = e0 + e1 * precise::exp(m1 - m0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) dst[o] = s_v0[0] + precise::log(s_v1[0]);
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
    threadgroup float sg_max[8];
    threadgroup float sg_sum[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float lmax = -INFINITY;
    for (uint j = tid; j < p.cols; j += 256u) {
        lmax = max(lmax, src[base + j]);
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_max[lane] : -INFINITY);
        if (lane == 0u) sg_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = sg_max[0];

    float lsum = 0.0f;
    for (uint j = tid; j < p.cols; j += 256u) {
        lsum += precise::exp(src[base + j] - rmax);
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0u) sg_sum[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rsum = sg_sum[0];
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

static inline void prim_atomic_add_f32(device atomic_uint* addr, float val) {
    uint old_bits = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        uint new_bits = as_type<uint>(as_type<float>(old_bits) + val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &old_bits, new_bits, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

/// Full-grid parallel scatter-add along axis: parallel over `(outer, idx_len, inner)` so narrow
/// `(outer * inner)` reductions such as Embedding / pruned-joiner backward saturate all GPU cores.
kernel void prim_scatter_add_atomic_f32(
    device const float* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device atomic_uint* dst [[buffer(2)]],
    constant IndexSelectParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.outer) * ulong(p.idx_len) * ulong(p.inner);
    if (ulong(gid) >= total) return;
    uint inner_i = gid % p.inner;
    uint tmp = gid / p.inner;
    uint k = tmp % p.idx_len;
    uint o = tmp / p.idx_len;
    int d_idx = indices[k];
    if (d_idx >= 0 && uint(d_idx) < p.src_dim) {
        ulong d_off = (ulong(o) * ulong(p.src_dim) + ulong(uint(d_idx))) * ulong(p.inner) + ulong(inner_i);
        prim_atomic_add_f32(dst + d_off, src[gid]);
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

/// Device-native 2D/1D im2col: `x[N, C, H, W]` -> `col[C * Kh * Kw, N * H_out * W_out]`.
kernel void prim_im2col_2d_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant Im2Col2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint col_rows = p.c_in * p.kh * p.kw;
    uint out_hw = p.h_out * p.w_out;
    uint col_cols = p.batch * out_hw;
    ulong total = ulong(col_rows) * ulong(col_cols);
    if (ulong(gid) >= total) return;

    uint col_c = gid % col_cols;
    uint col_r = gid / col_cols;

    uint n = col_c / out_hw;
    uint rem_hw = col_c % out_hw;
    uint oh = rem_hw / p.w_out;
    uint ow = rem_hw % p.w_out;

    uint kw_i = col_r % p.kw;
    uint rem_ck = col_r / p.kw;
    uint kh_i = rem_ck % p.kh;
    uint c = rem_ck / p.kh;

    int ih = int(oh * p.sh + kh_i * p.dh) - int(p.ph);
    int iw = int(ow * p.sw + kw_i * p.dw) - int(p.pw);
    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {
        ulong x_idx = ((ulong(n) * ulong(p.c_in) + ulong(c)) * ulong(p.h_in) + ulong(ih)) * ulong(p.w_in) + ulong(iw);
        col[gid] = x[x_idx];
    } else {
        col[gid] = 0.0f;
    }
}

/// Zero-atomic deterministic gather-based col2im: `col[C * Kh * Kw, N * H_out * W_out]` -> `dx[N, C, H, W]`.
kernel void prim_col2im_2d_f32(
    device const float* col [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant Im2Col2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.c_in) * ulong(p.h_in) * ulong(p.w_in);
    if (ulong(gid) >= total) return;

    uint iw = gid % p.w_in;
    uint tmp = gid / p.w_in;
    uint ih = tmp % p.h_in;
    tmp /= p.h_in;
    uint c = tmp % p.c_in;
    uint n = tmp / p.c_in;

    uint out_hw = p.h_out * p.w_out;
    uint col_cols = p.batch * out_hw;
    uint n_base = n * out_hw;
    uint c_k_base = c * p.kh * p.kw;

    float acc = 0.0f;
    for (uint kh_i = 0u; kh_i < p.kh; ++kh_i) {
        int h_num = int(ih + p.ph) - int(kh_i * p.dh);
        if (h_num < 0) continue;
        if (uint(h_num) % p.sh != 0u) continue;
        uint oh = uint(h_num) / p.sh;
        if (oh >= p.h_out) continue;
        for (uint kw_i = 0u; kw_i < p.kw; ++kw_i) {
            int w_num = int(iw + p.pw) - int(kw_i * p.dw);
            if (w_num < 0) continue;
            if (uint(w_num) % p.sw != 0u) continue;
            uint ow = uint(w_num) / p.sw;
            if (ow >= p.w_out) continue;
            uint col_r = c_k_base + kh_i * p.kw + kw_i;
            uint col_c = n_base + oh * p.w_out + ow;
            acc += col[ulong(col_r) * ulong(col_cols) + ulong(col_c)];
        }
    }
    dx[gid] = acc;
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Apple Silicon Metal 4 NAX Batched FP32 GEMM (`zero SMEM, zero K-loop barriers`).
/// Uses 2D L2 cache tile swizzling, zero-predication interior `BK` loop, and hardware cooperative
/// `cT.store(tC)` (including register-fused bias & alpha scaling).
template <uint BM, uint BN, uint BK, bool TA, bool TB, bool HAS_BIAS, bool HAS_GELU = false, uint NSG = 4u>
static inline void prim_bmm_nax_impl(
    device const float* a,
    device const float* b,
    device const float* bias,
    device float* c,
    device float* act_out,
    constant BmmParams& p,
    uint3 tgid
) {
    uint batch = tgid.z;
    if (batch >= p.batch) return;
    uint num_m = (p.m + BM - 1u) / BM;
    uint num_n = (p.n + BN - 1u) / BN;
    uint tile_m = tgid.y;
    uint tile_n = tgid.x;
    // 2D L2 Cache Tile Swizzling (GROUP_M = 8) on large matrices to maximize A/B L2 reuse.
    if (num_m >= 8u && num_n >= 8u) {
        constexpr uint GROUP_M = 8u;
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

    bool full_mn = (row0 + BM <= p.m) && (col0 + BN <= p.n);
    int m_rem = full_mn ? int(BM) : int(min(BM, p.m - row0));
    int n_rem = full_mn ? int(BN) : int(min(BN, p.n - col0));

    device float* a_b = const_cast<device float*>(a) + size_t(batch) * size_t(p.m) * size_t(p.k);
    device float* b_b = const_cast<device float*>(b) + size_t(batch) * size_t(p.k) * size_t(p.n);
    device float* c_b = c + size_t(batch) * size_t(p.m) * size_t(p.n);

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    using StaticATensor = metal::tensor<device float, metal::extents<int, TA ? int(BM) : int(BK), TA ? int(BK) : int(BM)>, tensor_inline>;
    using StaticBTensor = metal::tensor<device float, metal::extents<int, TB ? int(BK) : int(BN), TB ? int(BN) : int(BK)>, tensor_inline>;
    using StaticCTensor = metal::tensor<device float, metal::extents<int, int(BN), int(BM)>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        TA, TB, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
    bool coop_accum = full_mn && !HAS_BIAS && !HAS_GELU && (p.alpha == 1.0f) && (p.beta == 1.0f);
    if (coop_accum) {
        auto tC = StaticCTensor(
            c_b + size_t(row0) * size_t(p.n) + size_t(col0),
            metal::extents<int, int(BN), int(BM)>(),
            array<int, 2>{1, int(p.n)}
        );
        cT.load(tC);
    } else {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
    }

    device float* a_base = TA ? (a_b + size_t(row0)) : (a_b + size_t(row0) * size_t(p.k));
    device float* b_base = TB ? (b_b + size_t(col0) * size_t(p.k)) : (b_b + size_t(col0));

    uint k_full = p.k & ~(BK - 1u);
    if (full_mn) {
        #pragma clang loop unroll_count(2)
        for (uint k0 = 0u; k0 < k_full; k0 += BK) {
            auto tA = TA
                ? DevF32Tensor(a_base + size_t(k0) * size_t(p.m), dextents<int, 2>(int(BM), int(BK)), array<int, 2>{1, int(p.m)})
                : DevF32Tensor(a_base + k0, dextents<int, 2>(int(BK), int(BM)), array<int, 2>{1, int(p.k)});
            auto tB = TB
                ? DevF32Tensor(b_base + k0, dextents<int, 2>(int(BK), int(BN)), array<int, 2>{1, int(p.k)})
                : DevF32Tensor(b_base + size_t(k0) * size_t(p.n), dextents<int, 2>(int(BN), int(BK)), array<int, 2>{1, int(p.n)});
            mm.run(tA, tB, cT);
        }
        if (k_full < p.k) {
            int k_rem = int(p.k - k_full);
            auto tA = TA
                ? DevF32Tensor(a_base + size_t(k_full) * size_t(p.m), dextents<int, 2>(int(BM), k_rem), array<int, 2>{1, int(p.m)})
                : DevF32Tensor(a_base + k_full, dextents<int, 2>(k_rem, int(BM)), array<int, 2>{1, int(p.k)});
            auto tB = TB
                ? DevF32Tensor(b_base + k_full, dextents<int, 2>(k_rem, int(BN)), array<int, 2>{1, int(p.k)})
                : DevF32Tensor(b_base + size_t(k_full) * size_t(p.n), dextents<int, 2>(int(BN), k_rem), array<int, 2>{1, int(p.n)});
            mm.run(tA, tB, cT);
        }
        if (p.beta == 0.0f || coop_accum) {
            if (HAS_BIAS || (!coop_accum && p.alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        float v = p.alpha * cT[i];
                        if (HAS_BIAS) {
                            uint gn = col0 + uint(cT.get_multidimensional_index(i)[0]);
                            v += bias[gn];
                        }
                        cT[i] = v;
                    }
                }
            }
            auto tC = StaticCTensor(
                c_b + size_t(row0) * size_t(p.n) + size_t(col0),
                metal::extents<int, int(BN), int(BM)>(),
                array<int, 2>{1, int(p.n)}
            );
            cT.store(tC);
            if constexpr (HAS_GELU) {
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        float v = cT[i];
                        float inner = clamp(0.7978845608f * fma(0.044715f * v * v, v, v), -15.0f, 15.0f);
                        cT[i] = 0.5f * v * (1.0f + tanh(inner));
                    }
                }
                auto tAct = StaticCTensor(
                    act_out + size_t(row0) * size_t(p.n) + size_t(col0),
                    metal::extents<int, int(BN), int(BM)>(),
                    array<int, 2>{1, int(p.n)}
                );
                cT.store(tAct);
            }
            return;
        }
    } else {
        for (uint k0 = 0u; k0 < p.k; k0 += BK) {
            int k_rem = int(min(BK, p.k - k0));
            auto tA = TA
                ? DevF32Tensor(a_base + size_t(k0) * size_t(p.m), dextents<int, 2>(m_rem, k_rem), array<int, 2>{1, int(p.m)})
                : DevF32Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
            auto tB = TB
                ? DevF32Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.k)})
                : DevF32Tensor(b_base + size_t(k0) * size_t(p.n), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.n)});
            mm.run(tA, tB, cT);
        }
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t off = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                if (HAS_BIAS) v += bias[gn];
                float res = (p.beta == 0.0f) ? v : fma(p.beta, c_b[off], v);
                c_b[off] = res;
                if constexpr (HAS_GELU) {
                    float inner = clamp(0.7978845608f * fma(0.044715f * res * res, res, res), -15.0f, 15.0f);
                    act_out[off] = 0.5f * res * (1.0f + tanh(inner));
                }
            }
        }
    }
}

kernel void prim_bmm_nax_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 64u, 32u, false, false, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax_nt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 64u, 32u, false, true, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax_tn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 64u, 32u, true, false, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax_tt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 64u, 32u, true, true, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax32_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<32u, 32u, 32u, false, false, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax32_nt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<32u, 32u, 32u, false, true, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax32_tn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<32u, 32u, 32u, true, false, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax32_tt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<32u, 32u, 32u, true, true, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax_64x128_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 128u, 32u, false, false, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax_64x128_nt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 128u, 32u, false, true, false>(a, b, a, c, c, p, tgid); }

kernel void prim_bmm_nax_64x128_tn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 128u, 32u, true, false, false>(a, b, a, c, c, p, tgid); }

template <uint BM, uint BN, bool TA, bool TB, uint NSG = 2u, uint GROUP_M = 8u, bool ACCUM = false>
static inline void prim_bmm_nax_dynk_pure_impl(
    device const float* a,
    device const float* b,
    device float* c,
    constant BmmParams& p,
    uint3 tgid
) {
    uint batch = tgid.z;
    if (batch >= p.batch) return;
    uint num_m = (p.m + BM - 1u) / BM;
    uint num_n = (p.n + BN - 1u) / BN;
    uint tile_m = tgid.y;
    uint tile_n = tgid.x;
    if constexpr (GROUP_M > 1u) {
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
    }
    uint row0 = tile_m * BM;
    uint col0 = tile_n * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    device float* a_b = const_cast<device float*>(a) + size_t(batch) * size_t(p.m) * size_t(p.k);
    device float* b_b = const_cast<device float*>(b) + size_t(batch) * size_t(p.k) * size_t(p.n);
    device float* c_b = c + size_t(batch) * size_t(p.m) * size_t(p.n);
    device float* a_base = TA ? (a_b + size_t(row0)) : (a_b + size_t(row0) * size_t(p.k));
    device float* b_base = TB ? (b_b + size_t(col0) * size_t(p.k)) : (b_b + size_t(col0));

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(metal::dynamic_extent),
        TA, TB, false,
        ACCUM ? matmul2d_descriptor::mode::multiply_accumulate
              : matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;

    if (row0 + BM <= p.m && col0 + BN <= p.n) {
        using StaticCT = metal::tensor<device float, metal::extents<int, int(BN), int(BM)>, tensor_inline>;
        auto tC = StaticCT(
            c_b + size_t(row0) * size_t(p.n) + size_t(col0),
            metal::extents<int, int(BN), int(BM)>(),
            array<int, 2>{1, int(p.n)}
        );
        if constexpr (TA && TB) {
            using AT = metal::tensor<device float, metal::extents<int, int(BM), metal::dynamic_extent>, tensor_inline>;
            using BT = metal::tensor<device float, metal::extents<int, metal::dynamic_extent, int(BN)>, tensor_inline>;
            auto tA = AT(a_base, metal::extents<int, int(BM), metal::dynamic_extent>(int(p.k)), array<int, 2>{1, int(p.m)});
            auto tB = BT(b_base, metal::extents<int, metal::dynamic_extent, int(BN)>(int(p.k)), array<int, 2>{1, int(p.k)});
            mm.run(tA, tB, tC);
        } else if constexpr (TA && !TB) {
            using AT = metal::tensor<device float, metal::extents<int, int(BM), metal::dynamic_extent>, tensor_inline>;
            using BT = metal::tensor<device float, metal::extents<int, int(BN), metal::dynamic_extent>, tensor_inline>;
            auto tA = AT(a_base, metal::extents<int, int(BM), metal::dynamic_extent>(int(p.k)), array<int, 2>{1, int(p.m)});
            auto tB = BT(b_base, metal::extents<int, int(BN), metal::dynamic_extent>(int(p.k)), array<int, 2>{1, int(p.n)});
            mm.run(tA, tB, tC);
        } else if constexpr (!TA && TB) {
            using AT = metal::tensor<device float, metal::extents<int, metal::dynamic_extent, int(BM)>, tensor_inline>;
            using BT = metal::tensor<device float, metal::extents<int, metal::dynamic_extent, int(BN)>, tensor_inline>;
            auto tA = AT(a_base, metal::extents<int, metal::dynamic_extent, int(BM)>(int(p.k)), array<int, 2>{1, int(p.k)});
            auto tB = BT(b_base, metal::extents<int, metal::dynamic_extent, int(BN)>(int(p.k)), array<int, 2>{1, int(p.k)});
            mm.run(tA, tB, tC);
        } else {
            using AT = metal::tensor<device float, metal::extents<int, metal::dynamic_extent, int(BM)>, tensor_inline>;
            using BT = metal::tensor<device float, metal::extents<int, int(BN), metal::dynamic_extent>, tensor_inline>;
            auto tA = AT(a_base, metal::extents<int, metal::dynamic_extent, int(BM)>(int(p.k)), array<int, 2>{1, int(p.k)});
            auto tB = BT(b_base, metal::extents<int, int(BN), metal::dynamic_extent>(int(p.k)), array<int, 2>{1, int(p.n)});
            mm.run(tA, tB, tC);
        }
        return;
    }

    auto tA = TA
        ? DevF32Tensor(a_base, dextents<int, 2>(m_rem, int(p.k)), array<int, 2>{1, int(p.m)})
        : DevF32Tensor(a_base, dextents<int, 2>(int(p.k), m_rem), array<int, 2>{1, int(p.k)});
    auto tB = TB
        ? DevF32Tensor(b_base, dextents<int, 2>(int(p.k), n_rem), array<int, 2>{1, int(p.k)})
        : DevF32Tensor(b_base, dextents<int, 2>(n_rem, int(p.k)), array<int, 2>{1, int(p.n)});
    auto tC = DevF32Tensor(
        c_b + size_t(row0) * size_t(p.n) + size_t(col0),
        dextents<int, 2>(n_rem, m_rem),
        array<int, 2>{1, int(p.n)}
    );
    mm.run(tA, tB, tC);
}

kernel void prim_bmm_nax_fast_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_dynk_pure_impl<32u, 64u, false, false, 2u, 8u, false>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_fast_nt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_dynk_pure_impl<32u, 64u, false, true, 2u, 8u, false>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_fast_tn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_dynk_pure_impl<32u, 64u, true, false, 2u, 8u, false>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_fast_acc_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_dynk_pure_impl<32u, 64u, false, false, 2u, 8u, true>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_fast_acc_nt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_dynk_pure_impl<32u, 64u, false, true, 2u, 8u, true>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_fast_acc_tn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_dynk_pure_impl<32u, 64u, true, false, 2u, 8u, true>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_nt_bias_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 64u, 32u, false, true, true>(a, b, bias, c, c, p, tgid); }

kernel void prim_bmm_nax32_nt_bias_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<32u, 32u, 32u, false, true, true>(a, b, bias, c, c, p, tgid); }

kernel void prim_bmm_nax_nt_bias_gelu_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant BmmParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<64u, 64u, 32u, false, true, true, true>(a, b, bias, pre, act, p, tgid); }

kernel void prim_bmm_nax32_nt_bias_gelu_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant BmmParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_impl<32u, 32u, 32u, false, true, true, true>(a, b, bias, pre, act, p, tgid); }

/// Native Metal 4 NAX BF16 GEMM (`a[M,K]: bfloat`, `b[N,K]: bfloat`, `bias[N]: float` -> `c[M,N]: float`,
/// optional fused tanh-GeLU `act[M,N]: float`) with FP32 hardware accumulation and zero barriers.
template <uint BM, uint BN, uint BK, bool HAS_GELU = false, uint NSG = 4u>
static inline void prim_bmm_nax_nt_bf16_impl(
    device const bfloat* a,
    device const bfloat* b,
    device const float* bias,
    device float* c,
    device float* act_out,
    constant BmmParams& p,
    uint3 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));
    bool full_mn = (row0 + BM <= p.m) && (col0 + BN <= p.n);

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using StaticCTensor = metal::tensor<device float, metal::extents<int, int(BN), int(BM)>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* a_base = const_cast<device bfloat*>(a) + size_t(row0) * size_t(p.k);
    device bfloat* b_base = const_cast<device bfloat*>(b) + size_t(col0) * size_t(p.k);

    uint k_full = p.k & ~(BK - 1u);
    if (full_mn) {
        #pragma clang loop unroll_count(2)
        for (uint k0 = 0u; k0 < k_full; k0 += BK) {
            auto tA = DevBf16Tensor(a_base + k0, dextents<int, 2>(int(BK), int(BM)), array<int, 2>{1, int(p.k)});
            auto tB = DevBf16Tensor(b_base + k0, dextents<int, 2>(int(BK), int(BN)), array<int, 2>{1, int(p.k)});
            mm.run(tA, tB, cT);
        }
        if (k_full < p.k) {
            int k_rem = int(p.k - k_full);
            auto tA = DevBf16Tensor(a_base + k_full, dextents<int, 2>(k_rem, int(BM)), array<int, 2>{1, int(p.k)});
            auto tB = DevBf16Tensor(b_base + k_full, dextents<int, 2>(k_rem, int(BN)), array<int, 2>{1, int(p.k)});
            mm.run(tA, tB, cT);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                uint gn = col0 + uint(cT.get_multidimensional_index(i)[0]);
                cT[i] += bias[gn];
            }
        }
        auto tC = StaticCTensor(
            c + size_t(row0) * size_t(p.n) + size_t(col0),
            metal::extents<int, int(BN), int(BM)>(),
            array<int, 2>{1, int(p.n)}
        );
        cT.store(tC);
        if constexpr (HAS_GELU) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    float v = cT[i];
                    float inner = clamp(0.7978845608f * fma(0.044715f * v * v, v, v), -15.0f, 15.0f);
                    cT[i] = 0.5f * v * (1.0f + tanh(inner));
                }
            }
            auto tAct = StaticCTensor(
                act_out + size_t(row0) * size_t(p.n) + size_t(col0),
                metal::extents<int, int(BN), int(BM)>(),
                array<int, 2>{1, int(p.n)}
            );
            cT.store(tAct);
        }
        return;
    }

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevBf16Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
        auto tB = DevBf16Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.k)});
        mm.run(tA, tB, cT);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t off = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = cT[i] + bias[gn];
                c[off] = v;
                if constexpr (HAS_GELU) {
                    float inner = clamp(0.7978845608f * fma(0.044715f * v * v, v, v), -15.0f, 15.0f);
                    act_out[off] = 0.5f * v * (1.0f + tanh(inner));
                }
            }
        }
    }
}

kernel void prim_bmm_nax_nt_bias_bf16_f32(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_nt_bf16_impl<64u, 64u, 64u, false, 4u>(a, b, bias, c, c, p, tgid); }

kernel void prim_bmm_nax32_nt_bias_bf16_f32(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_nt_bf16_impl<32u, 32u, 64u, false, 4u>(a, b, bias, c, c, p, tgid); }

kernel void prim_bmm_nax_nt_bias_gelu_bf16_f32(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant BmmParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_nt_bf16_impl<64u, 64u, 64u, true, 4u>(a, b, bias, pre, act, p, tgid); }

kernel void prim_bmm_nax32_nt_bias_gelu_bf16_f32(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant BmmParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_nt_bf16_impl<32u, 32u, 64u, true, 4u>(a, b, bias, pre, act, p, tgid); }

/// Direct `[B, S, H, D]` strided-head Metal 4 NAX GEMM (zero transpose copies!).
template <uint BM, uint BN, uint BK, bool TA, bool TB>
static inline void prim_bmm_strided_nax_impl(
    device const float* a,
    device const float* b,
    device float* c,
    constant StridedBmmParams& p,
    uint3 tgid
) {
    uint bh = tgid.z;
    if (bh >= p.batch * p.heads) return;
    uint bi = bh / p.heads;
    uint hi = bh % p.heads;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        TA, TB, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device float* a_h = const_cast<device float*>(a)
        + size_t(bi) * size_t(p.a_batch_stride) + size_t(hi) * size_t(p.a_head_stride);
    device float* b_h = const_cast<device float*>(b)
        + size_t(bi) * size_t(p.b_batch_stride) + size_t(hi) * size_t(p.b_head_stride);
    device float* c_h = c
        + size_t(bi) * size_t(p.c_batch_stride) + size_t(hi) * size_t(p.c_head_stride);

    device float* a_base = TA ? (a_h + size_t(row0)) : (a_h + size_t(row0) * size_t(p.a_row_stride));
    device float* b_base = TB ? (b_h + size_t(col0) * size_t(p.b_row_stride)) : (b_h + size_t(col0));

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = TA
            ? DevF32Tensor(a_base + size_t(k0) * size_t(p.a_row_stride), dextents<int, 2>(m_rem, k_rem), array<int, 2>{1, int(p.a_row_stride)})
            : DevF32Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.a_row_stride)});
        auto tB = TB
            ? DevF32Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.b_row_stride)})
            : DevF32Tensor(b_base + size_t(k0) * size_t(p.b_row_stride), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.b_row_stride)});
        mm.run(tA, tB, cT);
    }

    if (row0 + BM <= p.m && col0 + BN <= p.n && p.beta == 0.0f) {
        if (p.alpha != 1.0f) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] *= p.alpha;
            }
        }
        auto tC = DevF32Tensor(
            c_h + size_t(row0) * size_t(p.c_row_stride) + size_t(col0),
            dextents<int, 2>(int(BN), int(BM)),
            array<int, 2>{1, int(p.c_row_stride)}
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
                size_t off = size_t(gm) * size_t(p.c_row_stride) + size_t(gn);
                float v = p.alpha * cT[i];
                c_h[off] = (p.beta == 0.0f) ? v : fma(p.beta, c_h[off], v);
            }
        }
    }
}

kernel void prim_bmm_strided_nax_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_impl<32u, 32u, 32u, false, false>(a, b, c, p, tgid); }

kernel void prim_bmm_strided_nax_nt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_impl<32u, 32u, 32u, false, true>(a, b, c, p, tgid); }

kernel void prim_bmm_strided_nax_tn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_impl<32u, 32u, 32u, true, false>(a, b, c, p, tgid); }

kernel void prim_bmm_strided_nax64_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_impl<64u, 64u, 32u, false, false>(a, b, c, p, tgid); }

kernel void prim_bmm_strided_nax64_nt_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_impl<64u, 64u, 32u, false, true>(a, b, c, p, tgid); }

kernel void prim_bmm_strided_nax64_tn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_impl<64u, 64u, 32u, true, false>(a, b, c, p, tgid); }

/// Native Metal 4 NAX BF16 batched GEMM (`a: bfloat`, `b: bfloat` -> `c: bfloat`, FP32 accum).
template <uint BM, uint BN, uint BK, bool TA, bool TB>
static inline void prim_bmm_nax_bf16_impl(
    device const bfloat* a,
    device const bfloat* b,
    device bfloat* c,
    constant BmmParams& p,
    uint3 tgid
) {
    uint bi = tgid.z;
    if (bi >= p.batch) return;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        TA, TB, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    size_t a_stride = size_t(p.m) * size_t(p.k);
    size_t b_stride = size_t(p.k) * size_t(p.n);
    size_t c_stride = size_t(p.m) * size_t(p.n);
    device bfloat* a_h = const_cast<device bfloat*>(a) + size_t(bi) * a_stride;
    device bfloat* b_h = const_cast<device bfloat*>(b) + size_t(bi) * b_stride;
    device bfloat* c_h = c + size_t(bi) * c_stride;

    int a_ld = TA ? int(p.m) : int(p.k);
    int b_ld = TB ? int(p.k) : int(p.n);
    device bfloat* a_base = TA ? (a_h + size_t(row0)) : (a_h + size_t(row0) * size_t(p.k));
    device bfloat* b_base = TB ? (b_h + size_t(col0) * size_t(p.k)) : (b_h + size_t(col0));

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = TA
            ? DevBf16Tensor(a_base + size_t(k0) * size_t(a_ld), dextents<int, 2>(m_rem, k_rem), array<int, 2>{1, a_ld})
            : DevBf16Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, a_ld});
        auto tB = TB
            ? DevBf16Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, b_ld})
            : DevBf16Tensor(b_base + size_t(k0) * size_t(b_ld), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, b_ld});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t off = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, float(c_h[off]), v);
                c_h[off] = bfloat(v);
            }
        }
    }
}

kernel void prim_bmm_nax_nn_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_bf16_impl<64u, 64u, 64u, false, false>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_nt_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_bf16_impl<64u, 64u, 64u, false, true>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_tn_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_nax_bf16_impl<64u, 64u, 64u, true, false>(a, b, c, p, tgid); }

kernel void prim_bmm_nax_nt_bias_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint row0 = tgid.y * 64u;
    uint col0 = tgid.x * 64u;
    if (row0 >= p.m || col0 >= p.n) return;
    int m_rem = int(min(64u, p.m - row0));
    int n_rem = int(min(64u, p.n - col0));
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    device bfloat* a_base = const_cast<device bfloat*>(a) + size_t(row0) * size_t(p.k);
    device bfloat* b_base = const_cast<device bfloat*>(b) + size_t(col0) * size_t(p.k);
    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        int k_rem = int(min(64u, p.k - k0));
        auto tA = DevBf16Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
        auto tB = DevBf16Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.k)});
        mm.run(tA, tB, cT);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                c[size_t(gm) * size_t(p.n) + size_t(gn)] = bfloat(p.alpha * cT[i] + float(bias[gn]));
            }
        }
    }
}

/// Native Metal 4 NAX BF16 strided-head GEMM (`a, b: bfloat` -> `c: bfloat`, FP32 accum).
template <uint BM, uint BN, uint BK, bool TA, bool TB>
static inline void prim_bmm_strided_nax_bf16_impl(
    device const bfloat* a,
    device const bfloat* b,
    device bfloat* c,
    constant StridedBmmParams& p,
    uint3 tgid
) {
    uint bh = tgid.z;
    if (bh >= p.batch * p.heads) return;
    uint bi = bh / p.heads;
    uint hi = bh % p.heads;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        TA, TB, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* a_h = const_cast<device bfloat*>(a)
        + size_t(bi) * size_t(p.a_batch_stride) + size_t(hi) * size_t(p.a_head_stride);
    device bfloat* b_h = const_cast<device bfloat*>(b)
        + size_t(bi) * size_t(p.b_batch_stride) + size_t(hi) * size_t(p.b_head_stride);
    device bfloat* c_h = c
        + size_t(bi) * size_t(p.c_batch_stride) + size_t(hi) * size_t(p.c_head_stride);

    device bfloat* a_base = TA ? (a_h + size_t(row0)) : (a_h + size_t(row0) * size_t(p.a_row_stride));
    device bfloat* b_base = TB ? (b_h + size_t(col0) * size_t(p.b_row_stride)) : (b_h + size_t(col0));

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = TA
            ? DevBf16Tensor(a_base + size_t(k0) * size_t(p.a_row_stride), dextents<int, 2>(m_rem, k_rem), array<int, 2>{1, int(p.a_row_stride)})
            : DevBf16Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.a_row_stride)});
        auto tB = TB
            ? DevBf16Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.b_row_stride)})
            : DevBf16Tensor(b_base + size_t(k0) * size_t(p.b_row_stride), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.b_row_stride)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t off = size_t(gm) * size_t(p.c_row_stride) + size_t(gn);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, float(c_h[off]), v);
                c_h[off] = bfloat(v);
            }
        }
    }
}

kernel void prim_bmm_strided_nax_nn_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_bf16_impl<32u, 32u, 64u, false, false>(a, b, c, p, tgid); }

kernel void prim_bmm_strided_nax_nt_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_bf16_impl<32u, 32u, 64u, false, true>(a, b, c, p, tgid); }

kernel void prim_bmm_strided_nax_tn_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) { prim_bmm_strided_nax_bf16_impl<32u, 32u, 64u, true, false>(a, b, c, p, tgid); }
#endif

/// Portable Metal 2/3 strided-head Batched GEMM (`simdgroup_float8x8` 32x32x16).
kernel void prim_bmm_strided_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    uint bh = tgid.z;
    if (bh >= p.batch * p.heads) return;
    uint bi = bh / p.heads;
    uint hi = bh % p.heads;

    uint bm = tgid.y * 32u;
    uint bn = tgid.x * 32u;
    uint sg_row = (sgid >> 1) * 16u;
    uint sg_col = (sgid & 1u) * 16u;

    ulong a_base = ulong(bi) * ulong(p.a_batch_stride) + ulong(hi) * ulong(p.a_head_stride);
    ulong b_base = ulong(bi) * ulong(p.b_batch_stride) + ulong(hi) * ulong(p.b_head_stride);
    ulong c_base = ulong(bi) * ulong(p.c_batch_stride) + ulong(hi) * ulong(p.c_head_stride);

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
                    ? (a_base + ulong(gk) * ulong(p.a_row_stride) + ulong(gr))
                    : (a_base + ulong(gr) * ulong(p.a_row_stride) + ulong(gk));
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
                    ? (b_base + ulong(gc) * ulong(p.b_row_stride) + ulong(gk))
                    : (b_base + ulong(gk) * ulong(p.b_row_stride) + ulong(gc));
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
            ulong c_idx = c_base + ulong(gr) * ulong(p.c_row_stride) + ulong(gc);
            float val = p.alpha * sC[r][cl];
            if (p.beta != 0.0f) val = fma(p.beta, c[c_idx], val);
            c[c_idx] = val;
        }
    }
}

/// Portable Metal 2/3 fused NT GEMM + Bias (`C[m, n] = A[m, k] @ B[n, k]^T + bias[n]`).
kernel void prim_bmm_nt_bias_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    uint bm = tgid.y * 32u;
    uint bn = tgid.x * 32u;
    uint sg_row = (sgid >> 1) * 16u;
    uint sg_col = (sgid & 1u) * 16u;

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
            sA[r][ck] = (gr < p.m && gk < p.k) ? a[ulong(gr) * ulong(p.k) + ulong(gk)] : 0.0f;
        }
        for (uint e = tid; e < 16u * 32u; e += 128u) {
            uint rk = e >> 5;
            uint cl = e & 31u;
            uint gk = k0 + rk;
            uint gc = bn + cl;
            sB[rk][cl] = (gk < p.k && gc < p.n) ? b[ulong(gc) * ulong(p.k) + ulong(gk)] : 0.0f;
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
            c[ulong(gr) * ulong(p.n) + ulong(gc)] = p.alpha * sC[r][cl] + bias[gc];
        }
    }
}

// ============================================================================
// Portable Metal 2.4 / 3 / 4 BF16 Batched GEMM / Linear+Bias / Strided-BMM
// (`simdgroup_float8x8` 32x32x16 hardware matrix multiply with FP32 accum)
// ============================================================================

static inline void prim_bmm_bf16_simd_impl(
    device const bf16_t* a,
    device const bf16_t* b,
    device void* c_void,
    bool out_bf16,
    constant BmmParams& p,
    threadgroup float (*sA)[20],
    threadgroup float (*sB)[36],
    threadgroup float (*sC)[36],
    uint3 tgid,
    uint tid,
    uint sgid
) {
    uint bi = tgid.z;
    if (bi >= p.batch) return;
    uint bm = tgid.y * 32u;
    uint bn = tgid.x * 32u;
    uint sg_row = (sgid >> 1) * 16u;
    uint sg_col = (sgid & 1u) * 16u;

    ulong a_batch = ulong(bi) * ulong(p.m) * ulong(p.k);
    ulong b_batch = ulong(bi) * ulong(p.k) * ulong(p.n);
    ulong c_batch = ulong(bi) * ulong(p.m) * ulong(p.n);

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
                v = bf16_to_f32(a[a_idx]);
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
                v = bf16_to_f32(b[b_idx]);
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
            if (out_bf16) {
                device bf16_t* c = (device bf16_t*)c_void;
                if (p.beta != 0.0f) val = fma(p.beta, bf16_to_f32(c[c_idx]), val);
                c[c_idx] = f32_to_bf16(val);
            } else {
                device float* c = (device float*)c_void;
                if (p.beta != 0.0f) val = fma(p.beta, c[c_idx], val);
                c[c_idx] = val;
            }
        }
    }
}

kernel void prim_bmm_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sA[32][20];
    threadgroup float sB[16][36];
    threadgroup float sC[32][36];
    prim_bmm_bf16_simd_impl(a, b, c, true, p, sA, sB, sC, tgid, tid, sgid);
}

kernel void prim_bmm_bf16_f32(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant BmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sA[32][20];
    threadgroup float sB[16][36];
    threadgroup float sC[32][36];
    prim_bmm_bf16_simd_impl(a, b, c, false, p, sA, sB, sC, tgid, tid, sgid);
}

static inline void prim_bmm_nt_bias_bf16_simd_impl(
    device const bf16_t* a,
    device const bf16_t* b,
    device const void* bias_void,
    device void* c_void,
    bool out_bf16,
    constant BmmParams& p,
    threadgroup float (*sA)[20],
    threadgroup float (*sB)[36],
    threadgroup float (*sC)[36],
    uint3 tgid,
    uint tid,
    uint sgid
) {
    uint bm = tgid.y * 32u;
    uint bn = tgid.x * 32u;
    uint sg_row = (sgid >> 1) * 16u;
    uint sg_col = (sgid & 1u) * 16u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        for (uint e = tid; e < 32u * 16u; e += 128u) {
            uint r = e >> 4;
            uint ck = e & 15u;
            uint gr = bm + r;
            uint gk = k0 + ck;
            sA[r][ck] = (gr < p.m && gk < p.k) ? bf16_to_f32(a[ulong(gr) * ulong(p.k) + ulong(gk)]) : 0.0f;
        }
        for (uint e = tid; e < 16u * 32u; e += 128u) {
            uint rk = e >> 5;
            uint cl = e & 31u;
            uint gk = k0 + rk;
            uint gc = bn + cl;
            sB[rk][cl] = (gk < p.k && gc < p.n) ? bf16_to_f32(b[ulong(gc) * ulong(p.k) + ulong(gk)]) : 0.0f;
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
            ulong c_idx = ulong(gr) * ulong(p.n) + ulong(gc);
            if (out_bf16) {
                float bv = bf16_to_f32(((device const bf16_t*)bias_void)[gc]);
                ((device bf16_t*)c_void)[c_idx] = f32_to_bf16(p.alpha * sC[r][cl] + bv);
            } else {
                float bv = ((device const float*)bias_void)[gc];
                ((device float*)c_void)[c_idx] = p.alpha * sC[r][cl] + bv;
            }
        }
    }
}

kernel void prim_bmm_nt_bias_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sA[32][20];
    threadgroup float sB[16][36];
    threadgroup float sC[32][36];
    prim_bmm_nt_bias_bf16_simd_impl(a, b, bias, c, true, p, sA, sB, sC, tgid, tid, sgid);
}

kernel void prim_bmm_nt_bias_bf16_f32(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant BmmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sA[32][20];
    threadgroup float sB[16][36];
    threadgroup float sC[32][36];
    prim_bmm_nt_bias_bf16_simd_impl(a, b, bias, c, false, p, sA, sB, sC, tgid, tid, sgid);
}

static inline void prim_bmm_strided_bf16_simd_impl(
    device const bf16_t* a,
    device const bf16_t* b,
    device void* c_void,
    bool out_bf16,
    constant StridedBmmParams& p,
    threadgroup float (*sA)[20],
    threadgroup float (*sB)[36],
    threadgroup float (*sC)[36],
    uint3 tgid,
    uint tid,
    uint sgid
) {
    uint bh = tgid.z;
    if (bh >= p.batch * p.heads) return;
    uint bi = bh / p.heads;
    uint hi = bh % p.heads;

    uint bm = tgid.y * 32u;
    uint bn = tgid.x * 32u;
    uint sg_row = (sgid >> 1) * 16u;
    uint sg_col = (sgid & 1u) * 16u;

    ulong a_base = ulong(bi) * ulong(p.a_batch_stride) + ulong(hi) * ulong(p.a_head_stride);
    ulong b_base = ulong(bi) * ulong(p.b_batch_stride) + ulong(hi) * ulong(p.b_head_stride);
    ulong c_base = ulong(bi) * ulong(p.c_batch_stride) + ulong(hi) * ulong(p.c_head_stride);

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
                    ? (a_base + ulong(gk) * ulong(p.a_row_stride) + ulong(gr))
                    : (a_base + ulong(gr) * ulong(p.a_row_stride) + ulong(gk));
                v = bf16_to_f32(a[a_idx]);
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
                    ? (b_base + ulong(gc) * ulong(p.b_row_stride) + ulong(gk))
                    : (b_base + ulong(gk) * ulong(p.b_row_stride) + ulong(gc));
                v = bf16_to_f32(b[b_idx]);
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
            ulong c_idx = c_base + ulong(gr) * ulong(p.c_row_stride) + ulong(gc);
            float val = p.alpha * sC[r][cl];
            if (out_bf16) {
                device bf16_t* c = (device bf16_t*)c_void;
                if (p.beta != 0.0f) val = fma(p.beta, bf16_to_f32(c[c_idx]), val);
                c[c_idx] = f32_to_bf16(val);
            } else {
                device float* c = (device float*)c_void;
                if (p.beta != 0.0f) val = fma(p.beta, c[c_idx], val);
                c[c_idx] = val;
            }
        }
    }
}

kernel void prim_bmm_strided_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sA[32][20];
    threadgroup float sB[16][36];
    threadgroup float sC[32][36];
    prim_bmm_strided_bf16_simd_impl(a, b, c, true, p, sA, sB, sC, tgid, tid, sgid);
}

kernel void prim_bmm_strided_bf16_f32(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant StridedBmmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sA[32][20];
    threadgroup float sB[16][36];
    threadgroup float sC[32][36];
    prim_bmm_strided_bf16_simd_impl(a, b, c, false, p, sA, sB, sC, tgid, tid, sgid);
}
