#include "common.cuh"

// Qwen4 Training Forward & Backward CUDA Kernels (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2)
// Roofline-optimized for NVIDIA Ampere / Hopper / Blackwell (SM80+):
// - gdn_chunked_fwd_f32: 1 warp (32 lanes) per `(b, hv, dv_i)` -> 4 regs/lane (ZERO local-memory
//   spill), 100% coalesced `q`/`k`/`chunk_states`, warp-shuffle dot products.
// - gdn_chunked_bwd_f32: 8 warps/CTA sharing `(b, hv)` -> 8 regs/lane (ZERO local-memory spill),
//   100% coalesced `chunk_scratch`, 8x CTA-reduced `dq`/`dk`/`dg`/`dbeta` atomics.
// - hc_mix_fwd_f32: `float4` coalesced multi-stream broadcast (4x less HBM read traffic).
// - hc_mix_bwd_f32: 1 CTA (256 threads) per token with `float4` streaming & shared reduction
//   -> ZERO global atomics on `dalpha` and `dbeta`.
// - qsa_sparse_attn_{fwd,bwd}_f32: 1 warp per query, single-pass online FlashAttention softmax.

#define GDN_MAX_DK 128u

struct GdnTrainParams {
    uint batch;
    uint seq_len;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint chunk_size;
    uint num_chunks;
};

struct HcMixTrainParams {
    uint num_tokens;
    uint hc;
    uint hidden_dim;
    uint _pad0;
};

struct QsaSparseAttnParams {
    uint batch;
    uint hq;
    uint hkv;
    uint seq_len;
    uint head_dim;
    uint block_size;
    uint top_b;
    float scale;
};

// 8 warps (256 threads) per CTA, 1 warp per `(b, hv, dv_i)`.
TENSA_KERNEL_BOUNDS(256, 4) gdn_chunked_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ chunk_states,
    float* __restrict__ out,
    const GdnTrainParams p
) {
    const uint total = p.batch * p.hv * p.dv;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint warp_global = (threadgroup_position_in_grid().x << 3) + (tid >> 5);
    if (warp_global >= total) return;

    const uint dv_i = warp_global % p.dv;
    const uint tmp0 = warp_global / p.dv;
    const uint hv_i = tmp0 % p.hv;
    const uint b = tmp0 / p.hv;
    const uint hpg = p.hv / p.hk;
    const uint hk_i = hv_i / hpg;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const uint j0 = lane;
    const uint j1 = lane + 32u;
    const uint j2 = lane + 64u;
    const uint j3 = lane + 96u;
    const bool v0 = (j0 < p.dk);
    const bool v1 = (j1 < p.dk);
    const bool v2 = (j2 < p.dk);
    const bool v3 = (j3 < p.dk);

    for (uint t = 0u; t < p.seq_len; ++t) {
        if ((t % p.chunk_size) == 0u) {
            const uint ci = t / p.chunk_size;
            const long long cs_base =
                (((static_cast<long long>(b) * p.num_chunks + ci) * p.hv + hv_i) * p.dv + dv_i) * p.dk;
            if (v0) chunk_states[cs_base + j0] = s0;
            if (v1) chunk_states[cs_base + j1] = s1;
            if (v2) chunk_states[cs_base + j2] = s2;
            if (v3) chunk_states[cs_base + j3] = s3;
        }
        const long long qk_base = ((static_cast<long long>(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
        const long long hv_idx = (static_cast<long long>(b) * p.seq_len + t) * p.hv + hv_i;
        const long long v_idx = hv_idx * p.dv + dv_i;

        const float gv = __ldg(g + hv_idx);
        const float bv = __ldg(beta + hv_idx);
        const float vv = __ldg(v + v_idx);

        const float k0 = v0 ? __ldg(k + qk_base + j0) : 0.0f;
        const float k1 = v1 ? __ldg(k + qk_base + j1) : 0.0f;
        const float k2 = v2 ? __ldg(k + qk_base + j2) : 0.0f;
        const float k3 = v3 ? __ldg(k + qk_base + j3) : 0.0f;

        s0 *= gv;
        s1 *= gv;
        s2 *= gv;
        s3 *= gv;
        float pred_part = fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3)));
        const float pred = simd_sum(pred_part);
        const float delta = bv * (vv - pred);

        const float q0 = v0 ? __ldg(q + qk_base + j0) : 0.0f;
        const float q1 = v1 ? __ldg(q + qk_base + j1) : 0.0f;
        const float q2 = v2 ? __ldg(q + qk_base + j2) : 0.0f;
        const float q3 = v3 ? __ldg(q + qk_base + j3) : 0.0f;

        s0 = fmaf(delta, k0, s0);
        s1 = fmaf(delta, k1, s1);
        s2 = fmaf(delta, k2, s2);
        s3 = fmaf(delta, k3, s3);

        float ov_part = fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3)));
        const float ov = simd_sum(ov_part);
        if (lane == 0u) {
            out[v_idx] = ov;
        }
    }
}

// 8 warps (256 threads) per CTA sharing `(b, hv)` across 8 `dv_i` rows:
// grid = (batch * hv, ceil(dv / 8), 1), block = (256, 1, 1).
TENSA_KERNEL_BOUNDS(256, 2) gdn_chunked_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ chunk_states,
    const float* __restrict__ dout,
    float* __restrict__ chunk_scratch,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv_out,
    float* __restrict__ dg,
    float* __restrict__ dbeta,
    const GdnTrainParams p
) {
    const uint bhv = threadgroup_position_in_grid().x;
    if (bhv >= p.batch * p.hv) return;
    const uint hv_i = bhv % p.hv;
    const uint b = bhv / p.hv;
    const uint hpg = p.hv / p.hk;
    const uint hk_i = hv_i / hpg;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint dv_i = threadgroup_position_in_grid().y * 8u + warp_id;
    const bool active = (dv_i < p.dv);

    const uint gid = bhv * p.dv + (active ? dv_i : 0u);
    const long long scratch_thread_base =
        static_cast<long long>(gid) * static_cast<long long>(p.chunk_size) * p.dk;

    const uint j0 = lane;
    const uint j1 = lane + 32u;
    const uint j2 = lane + 64u;
    const uint j3 = lane + 96u;
    const bool v0 = (j0 < p.dk);
    const bool v1 = (j1 < p.dk);
    const bool v2 = (j2 < p.dk);
    const bool v3 = (j3 < p.dk);

    __shared__ float s_dq[8][GDN_MAX_DK];
    __shared__ float s_dk[8][GDN_MAX_DK];
    __shared__ float s_dg[8];
    __shared__ float s_db[8];

    float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;

    for (int ci = static_cast<int>(p.num_chunks) - 1; ci >= 0; --ci) {
        const uint c_idx = static_cast<uint>(ci);
        const uint t_start = c_idx * p.chunk_size;
        if (t_start >= p.seq_len) continue;
        const uint t_end = min(t_start + p.chunk_size, p.seq_len);
        const uint c_len = t_end - t_start;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (active) {
            const long long cs_base =
                (((static_cast<long long>(b) * p.num_chunks + c_idx) * p.hv + hv_i) * p.dv + dv_i) * p.dk;
            if (v0) s0 = __ldg(chunk_states + cs_base + j0);
            if (v1) s1 = __ldg(chunk_states + cs_base + j1);
            if (v2) s2 = __ldg(chunk_states + cs_base + j2);
            if (v3) s3 = __ldg(chunk_states + cs_base + j3);

            for (uint l = 0u; l < c_len; ++l) {
                const long long sl_base = scratch_thread_base + static_cast<long long>(l) * p.dk;
                if (v0) chunk_scratch[sl_base + j0] = s0;
                if (v1) chunk_scratch[sl_base + j1] = s1;
                if (v2) chunk_scratch[sl_base + j2] = s2;
                if (v3) chunk_scratch[sl_base + j3] = s3;

                const uint t = t_start + l;
                const long long qk_base = ((static_cast<long long>(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
                const long long hv_idx = (static_cast<long long>(b) * p.seq_len + t) * p.hv + hv_i;
                const long long v_idx = hv_idx * p.dv + dv_i;
                const float gv = __ldg(g + hv_idx);
                const float bv = __ldg(beta + hv_idx);
                const float vv = __ldg(v + v_idx);
                const float k0 = v0 ? __ldg(k + qk_base + j0) : 0.0f;
                const float k1 = v1 ? __ldg(k + qk_base + j1) : 0.0f;
                const float k2 = v2 ? __ldg(k + qk_base + j2) : 0.0f;
                const float k3 = v3 ? __ldg(k + qk_base + j3) : 0.0f;

                s0 *= gv; s1 *= gv; s2 *= gv; s3 *= gv;
                const float pred = simd_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
                const float delta = bv * (vv - pred);
                s0 = fmaf(delta, k0, s0);
                s1 = fmaf(delta, k1, s1);
                s2 = fmaf(delta, k2, s2);
                s3 = fmaf(delta, k3, s3);
            }
        }

        for (int li = static_cast<int>(c_len) - 1; li >= 0; --li) {
            const uint l = static_cast<uint>(li);
            const uint t = t_start + l;
            const long long qk_base = ((static_cast<long long>(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
            const long long hv_idx = (static_cast<long long>(b) * p.seq_len + t) * p.hv + hv_i;

            float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
            float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
            float db_w = 0.0f;
            float dg_w = 0.0f;

            if (active) {
                const long long sl_base = scratch_thread_base + static_cast<long long>(l) * p.dk;
                const long long v_idx = hv_idx * p.dv + dv_i;
                const float gv = __ldg(g + hv_idx);
                const float bv = __ldg(beta + hv_idx);
                const float vv = __ldg(v + v_idx);
                const float dov = __ldg(dout + v_idx);

                const float sp0 = v0 ? chunk_scratch[sl_base + j0] : 0.0f;
                const float sp1 = v1 ? chunk_scratch[sl_base + j1] : 0.0f;
                const float sp2 = v2 ? chunk_scratch[sl_base + j2] : 0.0f;
                const float sp3 = v3 ? chunk_scratch[sl_base + j3] : 0.0f;
                const float k0 = v0 ? __ldg(k + qk_base + j0) : 0.0f;
                const float k1 = v1 ? __ldg(k + qk_base + j1) : 0.0f;
                const float k2 = v2 ? __ldg(k + qk_base + j2) : 0.0f;
                const float k3 = v3 ? __ldg(k + qk_base + j3) : 0.0f;
                const float q0 = v0 ? __ldg(q + qk_base + j0) : 0.0f;
                const float q1 = v1 ? __ldg(q + qk_base + j1) : 0.0f;
                const float q2 = v2 ? __ldg(q + qk_base + j2) : 0.0f;
                const float q3 = v3 ? __ldg(q + qk_base + j3) : 0.0f;

                const float sd0 = gv * sp0;
                const float sd1 = gv * sp1;
                const float sd2 = gv * sp2;
                const float sd3 = gv * sp3;
                const float pred = simd_sum(fmaf(sd0, k0, fmaf(sd1, k1, fmaf(sd2, k2, sd3 * k3))));
                const float delta = bv * (vv - pred);

                ds0 = fmaf(dov, q0, ds0);
                ds1 = fmaf(dov, q1, ds1);
                ds2 = fmaf(dov, q2, ds2);
                ds3 = fmaf(dov, q3, ds3);

                dq0 = dov * fmaf(delta, k0, sd0);
                dq1 = dov * fmaf(delta, k1, sd1);
                dq2 = dov * fmaf(delta, k2, sd2);
                dq3 = dov * fmaf(delta, k3, sd3);

                const float d_delta = simd_sum(fmaf(ds0, k0, fmaf(ds1, k1, fmaf(ds2, k2, ds3 * k3))));
                db_w = d_delta * (vv - pred);
                if (lane == 0u) {
                    dv_out[v_idx] = d_delta * bv;
                }

                const float d_pred = -d_delta * bv;
                const float dsd0 = fmaf(d_pred, k0, ds0);
                const float dsd1 = fmaf(d_pred, k1, ds1);
                const float dsd2 = fmaf(d_pred, k2, ds2);
                const float dsd3 = fmaf(d_pred, k3, ds3);

                dg_w = simd_sum(fmaf(dsd0, sp0, fmaf(dsd1, sp1, fmaf(dsd2, sp2, dsd3 * sp3))));
                dk0 = fmaf(ds0, delta, d_pred * sd0);
                dk1 = fmaf(ds1, delta, d_pred * sd1);
                dk2 = fmaf(ds2, delta, d_pred * sd2);
                dk3 = fmaf(ds3, delta, d_pred * sd3);

                ds0 = gv * dsd0;
                ds1 = gv * dsd1;
                ds2 = gv * dsd2;
                ds3 = gv * dsd3;
            }

            if (v0) { s_dq[warp_id][j0] = dq0; s_dk[warp_id][j0] = dk0; }
            if (v1) { s_dq[warp_id][j1] = dq1; s_dk[warp_id][j1] = dk1; }
            if (v2) { s_dq[warp_id][j2] = dq2; s_dk[warp_id][j2] = dk2; }
            if (v3) { s_dq[warp_id][j3] = dq3; s_dk[warp_id][j3] = dk3; }
            if (lane == 0u) {
                s_db[warp_id] = db_w;
                s_dg[warp_id] = dg_w;
            }
            __syncthreads();

            if (tid < p.dk) {
                float sq_v = s_dq[0][tid] + s_dq[1][tid] + s_dq[2][tid] + s_dq[3][tid]
                           + s_dq[4][tid] + s_dq[5][tid] + s_dq[6][tid] + s_dq[7][tid];
                float sk_v = s_dk[0][tid] + s_dk[1][tid] + s_dk[2][tid] + s_dk[3][tid]
                           + s_dk[4][tid] + s_dk[5][tid] + s_dk[6][tid] + s_dk[7][tid];
                atomicAdd(dq + qk_base + tid, sq_v);
                atomicAdd(dk + qk_base + tid, sk_v);
            }
            if (tid == 0u) {
                float tot_b = s_db[0] + s_db[1] + s_db[2] + s_db[3]
                            + s_db[4] + s_db[5] + s_db[6] + s_db[7];
                float tot_g = s_dg[0] + s_dg[1] + s_dg[2] + s_dg[3]
                            + s_dg[4] + s_dg[5] + s_dg[6] + s_dg[7];
                atomicAdd(dbeta + hv_idx, tot_b);
                atomicAdd(dg + hv_idx, tot_g);
            }
            __syncthreads();
        }
    }
}

// 1 thread per `(n, d_vec4)`: loads `branch[n, d]` and `x[n, 0..hc, d]` once, writes all `hc`
// output streams -> `hc`x less HBM read traffic.
TENSA_KERNEL_BOUNDS(256, 4) hc_mix_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out,
    const HcMixTrainParams p
) {
    const uint d_vec = (p.hidden_dim + 3u) >> 2;
    const uint total = p.num_tokens * d_vec;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint dv = gid % d_vec;
    const uint n = gid / d_vec;
    const uint d0 = dv << 2;
    const long long x_base = static_cast<long long>(n) * p.hc * p.hidden_dim;
    const long long br_base = static_cast<long long>(n) * p.hidden_dim;
    const long long b_base = static_cast<long long>(n) * p.hc;
    const long long a_n_base = static_cast<long long>(n) * p.hc * p.hc;

    const bool vec_ok = (d0 + 4u <= p.hidden_dim)
        && ((p.hidden_dim & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(branch) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(out) & 15ull) == 0ull);

    if (vec_ok && p.hc == 4u) {
        const float4 br = __ldg(reinterpret_cast<const float4*>(branch + br_base + d0));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + x_base + 0ll * p.hidden_dim + d0));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + x_base + 1ll * p.hidden_dim + d0));
        const float4 x2 = __ldg(reinterpret_cast<const float4*>(x + x_base + 2ll * p.hidden_dim + d0));
        const float4 x3 = __ldg(reinterpret_cast<const float4*>(x + x_base + 3ll * p.hidden_dim + d0));
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float bi = __ldg(beta + b_base + i);
            const long long ai = a_n_base + static_cast<long long>(i) * 4ll;
            const float a0 = __ldg(alpha + ai + 0);
            const float a1 = __ldg(alpha + ai + 1);
            const float a2 = __ldg(alpha + ai + 2);
            const float a3 = __ldg(alpha + ai + 3);
            float4 acc;
            acc.x = fmaf(a3, x3.x, fmaf(a2, x2.x, fmaf(a1, x1.x, fmaf(a0, x0.x, bi * br.x))));
            acc.y = fmaf(a3, x3.y, fmaf(a2, x2.y, fmaf(a1, x1.y, fmaf(a0, x0.y, bi * br.y))));
            acc.z = fmaf(a3, x3.z, fmaf(a2, x2.z, fmaf(a1, x1.z, fmaf(a0, x0.z, bi * br.z))));
            acc.w = fmaf(a3, x3.w, fmaf(a2, x2.w, fmaf(a1, x1.w, fmaf(a0, x0.w, bi * br.w))));
            *reinterpret_cast<float4*>(
                out + x_base + static_cast<long long>(i) * p.hidden_dim + d0) = acc;
        }
    } else {
        const uint lim = min(d0 + 4u, p.hidden_dim);
        for (uint d = d0; d < lim; ++d) {
            const float br = __ldg(branch + br_base + d);
            for (uint i = 0u; i < p.hc; ++i) {
                float acc = __ldg(beta + b_base + i) * br;
                const long long ai_base = a_n_base + static_cast<long long>(i) * p.hc;
                for (uint j = 0u; j < p.hc; ++j) {
                    acc = fmaf(__ldg(alpha + ai_base + j),
                               __ldg(x + x_base + static_cast<long long>(j) * p.hidden_dim + d),
                               acc);
                }
                out[x_base + static_cast<long long>(i) * p.hidden_dim + d] = acc;
            }
        }
    }
}

// 1 CTA (256 threads) per token `n`: `float4` coalesced streaming + CTA shared reduction
// -> ZERO global atomics on `dalpha` and `dbeta`.
TENSA_KERNEL_BOUNDS(256, 2) hc_mix_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ dbranch,
    float* __restrict__ dalpha,
    float* __restrict__ dbeta,
    const HcMixTrainParams p
) {
    const uint n = threadgroup_position_in_grid().x;
    if (n >= p.num_tokens) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint hc = p.hc;
    const uint hd = p.hidden_dim;

    const long long x_base = static_cast<long long>(n) * hc * hd;
    const long long br_base = static_cast<long long>(n) * hd;
    const long long b_base = static_cast<long long>(n) * hc;
    const long long a_base = static_cast<long long>(n) * hc * hc;

    if (hc == 4u) {
        __shared__ float s_alpha[16];
        __shared__ float s_beta[4];
        __shared__ float s_red[8];

        if (tid < 16u) s_alpha[tid] = __ldg(alpha + a_base + tid);
        if (tid < 4u) s_beta[tid] = __ldg(beta + b_base + tid);
        __syncthreads();

        float db0 = 0.f, db1 = 0.f, db2 = 0.f, db3 = 0.f;
        float da[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) da[k] = 0.f;

        const bool vec_ok = ((hd & 3u) == 0u)
            && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
            && ((reinterpret_cast<unsigned long long>(branch) & 15ull) == 0ull)
            && ((reinterpret_cast<unsigned long long>(dy) & 15ull) == 0ull)
            && ((reinterpret_cast<unsigned long long>(dx) & 15ull) == 0ull)
            && ((reinterpret_cast<unsigned long long>(dbranch) & 15ull) == 0ull);

        const float b0 = s_beta[0], b1 = s_beta[1], b2 = s_beta[2], b3 = s_beta[3];
        if (vec_ok) {
            const uint hd4 = hd >> 2;
            const float4* br4 = reinterpret_cast<const float4*>(branch + br_base);
            float4* dbr4 = reinterpret_cast<float4*>(dbranch + br_base);
            const float4* dy0_p = reinterpret_cast<const float4*>(dy + x_base + 0ll * hd);
            const float4* dy1_p = reinterpret_cast<const float4*>(dy + x_base + 1ll * hd);
            const float4* dy2_p = reinterpret_cast<const float4*>(dy + x_base + 2ll * hd);
            const float4* dy3_p = reinterpret_cast<const float4*>(dy + x_base + 3ll * hd);
            const float4* x0_p = reinterpret_cast<const float4*>(x + x_base + 0ll * hd);
            const float4* x1_p = reinterpret_cast<const float4*>(x + x_base + 1ll * hd);
            const float4* x2_p = reinterpret_cast<const float4*>(x + x_base + 2ll * hd);
            const float4* x3_p = reinterpret_cast<const float4*>(x + x_base + 3ll * hd);
            float4* dx0_p = reinterpret_cast<float4*>(dx + x_base + 0ll * hd);
            float4* dx1_p = reinterpret_cast<float4*>(dx + x_base + 1ll * hd);
            float4* dx2_p = reinterpret_cast<float4*>(dx + x_base + 2ll * hd);
            float4* dx3_p = reinterpret_cast<float4*>(dx + x_base + 3ll * hd);

            for (uint d4 = tid; d4 < hd4; d4 += 256u) {
                const float4 br = __ldg(br4 + d4);
                const float4 g0 = __ldg(dy0_p + d4);
                const float4 g1 = __ldg(dy1_p + d4);
                const float4 g2 = __ldg(dy2_p + d4);
                const float4 g3 = __ldg(dy3_p + d4);

                dbr4[d4] = make_float4(
                    fmaf(g3.x, b3, fmaf(g2.x, b2, fmaf(g1.x, b1, g0.x * b0))),
                    fmaf(g3.y, b3, fmaf(g2.y, b2, fmaf(g1.y, b1, g0.y * b0))),
                    fmaf(g3.z, b3, fmaf(g2.z, b2, fmaf(g1.z, b1, g0.z * b0))),
                    fmaf(g3.w, b3, fmaf(g2.w, b2, fmaf(g1.w, b1, g0.w * b0)))
                );
                db0 = fmaf(g0.x, br.x, fmaf(g0.y, br.y, fmaf(g0.z, br.z, fmaf(g0.w, br.w, db0))));
                db1 = fmaf(g1.x, br.x, fmaf(g1.y, br.y, fmaf(g1.z, br.z, fmaf(g1.w, br.w, db1))));
                db2 = fmaf(g2.x, br.x, fmaf(g2.y, br.y, fmaf(g2.z, br.z, fmaf(g2.w, br.w, db2))));
                db3 = fmaf(g3.x, br.x, fmaf(g3.y, br.y, fmaf(g3.z, br.z, fmaf(g3.w, br.w, db3))));

                const float4 xs[4] = {__ldg(x0_p + d4), __ldg(x1_p + d4), __ldg(x2_p + d4), __ldg(x3_p + d4)};
                float4* dxp[4] = {dx0_p, dx1_p, dx2_p, dx3_p};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float a0j = s_alpha[0 * 4 + j];
                    const float a1j = s_alpha[1 * 4 + j];
                    const float a2j = s_alpha[2 * 4 + j];
                    const float a3j = s_alpha[3 * 4 + j];
                    dxp[j][d4] = make_float4(
                        fmaf(g3.x, a3j, fmaf(g2.x, a2j, fmaf(g1.x, a1j, g0.x * a0j))),
                        fmaf(g3.y, a3j, fmaf(g2.y, a2j, fmaf(g1.y, a1j, g0.y * a0j))),
                        fmaf(g3.z, a3j, fmaf(g2.z, a2j, fmaf(g1.z, a1j, g0.z * a0j))),
                        fmaf(g3.w, a3j, fmaf(g2.w, a2j, fmaf(g1.w, a1j, g0.w * a0j)))
                    );
                    const float4 xj = xs[j];
                    da[0 * 4 + j] = fmaf(g0.x, xj.x, fmaf(g0.y, xj.y, fmaf(g0.z, xj.z, fmaf(g0.w, xj.w, da[0 * 4 + j]))));
                    da[1 * 4 + j] = fmaf(g1.x, xj.x, fmaf(g1.y, xj.y, fmaf(g1.z, xj.z, fmaf(g1.w, xj.w, da[1 * 4 + j]))));
                    da[2 * 4 + j] = fmaf(g2.x, xj.x, fmaf(g2.y, xj.y, fmaf(g2.z, xj.z, fmaf(g2.w, xj.w, da[2 * 4 + j]))));
                    da[3 * 4 + j] = fmaf(g3.x, xj.x, fmaf(g3.y, xj.y, fmaf(g3.z, xj.z, fmaf(g3.w, xj.w, da[3 * 4 + j]))));
                }
            }
        } else {
            for (uint d = tid; d < hd; d += 256u) {
                const float br = __ldg(branch + br_base + d);
                const float g0 = __ldg(dy + x_base + 0ll * hd + d);
                const float g1 = __ldg(dy + x_base + 1ll * hd + d);
                const float g2 = __ldg(dy + x_base + 2ll * hd + d);
                const float g3 = __ldg(dy + x_base + 3ll * hd + d);
                dbranch[br_base + d] = fmaf(g3, b3, fmaf(g2, b2, fmaf(g1, b1, g0 * b0)));
                db0 = fmaf(g0, br, db0);
                db1 = fmaf(g1, br, db1);
                db2 = fmaf(g2, br, db2);
                db3 = fmaf(g3, br, db3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float xj = __ldg(x + x_base + static_cast<long long>(j) * hd + d);
                    dx[x_base + static_cast<long long>(j) * hd + d] = fmaf(
                        g3, s_alpha[12 + j],
                        fmaf(g2, s_alpha[8 + j], fmaf(g1, s_alpha[4 + j], g0 * s_alpha[j]))
                    );
                    da[0 * 4 + j] = fmaf(g0, xj, da[0 * 4 + j]);
                    da[1 * 4 + j] = fmaf(g1, xj, da[1 * 4 + j]);
                    da[2 * 4 + j] = fmaf(g2, xj, da[2 * 4 + j]);
                    da[3 * 4 + j] = fmaf(g3, xj, da[3 * 4 + j]);
                }
            }
        }

        auto reduce_write = [&](float val, float* dst_ptr) {
            float ws = simd_sum(val);
            if (lane == 0u) s_red[sg] = ws;
            __syncthreads();
            if (sg == 0u) {
                float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
                if (lane == 0u) *dst_ptr += tot;
            }
            __syncthreads();
        };
        reduce_write(db0, dbeta + b_base + 0);
        reduce_write(db1, dbeta + b_base + 1);
        reduce_write(db2, dbeta + b_base + 2);
        reduce_write(db3, dbeta + b_base + 3);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            reduce_write(da[k], dalpha + a_base + k);
        }
        return;
    }

    // Fallback for `hc != 4`.
    for (uint d = tid; d < hd; d += 256u) {
        const float br = __ldg(branch + br_base + d);
        float g_br = 0.0f;
        for (uint i = 0u; i < hc; ++i) {
            const float g = __ldg(dy + x_base + static_cast<long long>(i) * hd + d);
            g_br = fmaf(g, __ldg(beta + b_base + i), g_br);
            atomicAdd(dbeta + b_base + i, g * br);
        }
        dbranch[br_base + d] = g_br;
        for (uint j = 0u; j < hc; ++j) {
            const float xj = __ldg(x + x_base + static_cast<long long>(j) * hd + d);
            float gx = 0.0f;
            for (uint i = 0u; i < hc; ++i) {
                const float g = __ldg(dy + x_base + static_cast<long long>(i) * hd + d);
                const long long a_idx = a_base + static_cast<long long>(i) * hc + j;
                gx = fmaf(g, __ldg(alpha + a_idx), gx);
                atomicAdd(dalpha + a_idx, g * xj);
            }
            dx[x_base + static_cast<long long>(j) * hd + d] = gx;
        }
    }
}

// 8 warps (256 threads) per CTA covering 8 consecutive queries `(q_base_i..q_base_i+8)` of one
// `(b, hq)`: grid = `(ceil(seq_len / 8), batch * hq, 1)`, block = `(256, 1, 1)`.
// When the 8 queries share `block_indices` (standard block-sparse QSA), stages 16-row K/V chunks
// into SMEM once across all 8 warps (8x less KV HBM traffic, zero spills).
TENSA_KERNEL_BOUNDS(256, 2) qsa_sparse_attn_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint* __restrict__ block_indices,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    const QsaSparseAttnParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint q_base_i = threadgroup_position_in_grid().x * 8u;
    const uint bhq = threadgroup_position_in_grid().y;
    if (q_base_i >= p.seq_len || bhq >= p.batch * p.hq) return;

    const uint hq_i = bhq % p.hq;
    const uint b = bhq / p.hq;
    const uint hkv_i = hq_i / (p.hq / p.hkv);
    const uint qi = q_base_i + warp_id;
    const bool q_active = (qi < p.seq_len);
    const uint q_max_blk = min(q_base_i + 8u, p.seq_len) - 1u;

    const long long q_base = (static_cast<long long>(bhq) * p.seq_len + (q_active ? qi : 0u)) * p.head_dim;
    const long long kv_head_base = (static_cast<long long>(b) * p.hkv + hkv_i) * p.seq_len * p.head_dim;

    __shared__ float sK[16][128];
    __shared__ float sV[16][128];
    __shared__ uint s_same_blks;

    if (p.head_dim <= 128u) {
        if (tid == 0u) {
            uint same = 1u;
            const long long b0_base = (static_cast<long long>(b) * p.seq_len + q_base_i) * p.top_b;
            const uint q_lim = min(q_base_i + 8u, p.seq_len);
            for (uint qj = q_base_i + 1u; qj < q_lim && same; ++qj) {
                const long long bj_base = (static_cast<long long>(b) * p.seq_len + qj) * p.top_b;
                for (uint bi = 0u; bi < p.top_b; ++bi) {
                    if (__ldg(block_indices + b0_base + bi) != __ldg(block_indices + bj_base + bi)) {
                        same = 0u;
                        break;
                    }
                }
            }
            s_same_blks = same;
        }
        __syncthreads();

        const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
        const bool v0 = (d0 < p.head_dim), v1 = (d1 < p.head_dim), v2 = (d2 < p.head_dim), v3 = (d3 < p.head_dim);
        const float q0 = (q_active && v0) ? __ldg(q + q_base + d0) : 0.0f;
        const float q1 = (q_active && v1) ? __ldg(q + q_base + d1) : 0.0f;
        const float q2 = (q_active && v2) ? __ldg(q + q_base + d2) : 0.0f;
        const float q3 = (q_active && v3) ? __ldg(q + q_base + d3) : 0.0f;

        float m_i = -1e38f;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        if (s_same_blks != 0u) {
            const long long b0_base = (static_cast<long long>(b) * p.seq_len + q_base_i) * p.top_b;
            for (uint bi = 0u; bi < p.top_b; ++bi) {
                const uint blk = __ldg(block_indices + b0_base + bi);
                bool dup = false;
                for (uint prev = 0u; prev < bi; ++prev) {
                    if (__ldg(block_indices + b0_base + prev) == blk) { dup = true; break; }
                }
                if (dup) continue;
                const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
                if (k_start > q_max_blk || k_start >= p.seq_len) continue;
                const unsigned long long k_end = min(
                    k_start + p.block_size,
                    static_cast<unsigned long long>(min(q_max_blk + 1u, p.seq_len))
                );
                for (unsigned long long k_sub = k_start; k_sub < k_end; k_sub += 16ull) {
                    const uint chunk = static_cast<uint>(min(16ull, k_end - k_sub));
                    // 256 threads cooperatively load `chunk x head_dim` K and V into SMEM.
                    for (uint idx = tid; idx < chunk * p.head_dim; idx += 256u) {
                        const uint lr = idx / p.head_dim;
                        const uint ld = idx - lr * p.head_dim;
                        const long long kb = kv_head_base + static_cast<long long>(k_sub + lr) * p.head_dim + ld;
                        sK[lr][ld] = __ldg(k + kb);
                        sV[lr][ld] = __ldg(v + kb);
                    }
                    __syncthreads();

                    if (q_active && k_sub <= qi) {
                        const uint lim = static_cast<uint>(min(
                            static_cast<unsigned long long>(chunk),
                            static_cast<unsigned long long>(qi) + 1ull - k_sub
                        ));
                        for (uint lr = 0u; lr < lim; ++lr) {
                            float dot = 0.0f;
                            if (v0) dot = fmaf(q0, sK[lr][d0], dot);
                            if (v1) dot = fmaf(q1, sK[lr][d1], dot);
                            if (v2) dot = fmaf(q2, sK[lr][d2], dot);
                            if (v3) dot = fmaf(q3, sK[lr][d3], dot);
                            const float s = simd_sum(dot) * p.scale;
                            const float m_new = fmaxf(m_i, s);
                            const float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
                            const float pk = __expf(s - m_new);
                            l_i = l_i * alpha + pk;
                            m_i = m_new;
                            if (v0) o0 = fmaf(pk, sV[lr][d0], o0 * alpha);
                            if (v1) o1 = fmaf(pk, sV[lr][d1], o1 * alpha);
                            if (v2) o2 = fmaf(pk, sV[lr][d2], o2 * alpha);
                            if (v3) o3 = fmaf(pk, sV[lr][d3], o3 * alpha);
                        }
                    }
                    __syncthreads();
                }
            }
        } else if (q_active) {
            const long long blk_base = (static_cast<long long>(b) * p.seq_len + qi) * p.top_b;
            for (uint bi = 0u; bi < p.top_b; ++bi) {
                const uint blk = __ldg(block_indices + blk_base + bi);
                bool dup = false;
                for (uint prev = 0u; prev < bi; ++prev) {
                    if (__ldg(block_indices + blk_base + prev) == blk) { dup = true; break; }
                }
                if (dup) continue;
                const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
                if (k_start > qi || k_start >= p.seq_len) continue;
                const unsigned long long k_end = min(
                    k_start + p.block_size,
                    static_cast<unsigned long long>(min(qi + 1u, p.seq_len))
                );
                for (unsigned long long ki = k_start; ki < k_end; ++ki) {
                    const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
                    float dot = 0.0f;
                    if (v0) dot = fmaf(q0, __ldg(k + k_base + d0), dot);
                    if (v1) dot = fmaf(q1, __ldg(k + k_base + d1), dot);
                    if (v2) dot = fmaf(q2, __ldg(k + k_base + d2), dot);
                    if (v3) dot = fmaf(q3, __ldg(k + k_base + d3), dot);
                    const float s = simd_sum(dot) * p.scale;
                    const float m_new = fmaxf(m_i, s);
                    const float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
                    const float pk = __expf(s - m_new);
                    l_i = l_i * alpha + pk;
                    m_i = m_new;
                    if (v0) o0 = fmaf(pk, __ldg(v + k_base + d0), o0 * alpha);
                    if (v1) o1 = fmaf(pk, __ldg(v + k_base + d1), o1 * alpha);
                    if (v2) o2 = fmaf(pk, __ldg(v + k_base + d2), o2 * alpha);
                    if (v3) o3 = fmaf(pk, __ldg(v + k_base + d3), o3 * alpha);
                }
            }
        }

        if (q_active) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            if (v0) out[q_base + d0] = o0 * inv_l;
            if (v1) out[q_base + d1] = o1 * inv_l;
            if (v2) out[q_base + d2] = o2 * inv_l;
            if (v3) out[q_base + d3] = o3 * inv_l;
            if (lane == 0u) {
                lse_out[static_cast<long long>(bhq) * p.seq_len + qi] = m_i + logf(fmaxf(l_i, 1e-30f));
            }
        }
        return;
    }

    // General head_dim > 128 path (warp-cooperative).
    if (!q_active) return;
    const long long blk_base = (static_cast<long long>(b) * p.seq_len + qi) * p.top_b;
    float max_s = -1e38f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        const uint blk = __ldg(block_indices + blk_base + bi);
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (__ldg(block_indices + blk_base + prev) == blk) { dup = true; break; }
        }
        if (dup) continue;
        const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
        if (k_start > qi || k_start >= p.seq_len) continue;
        const unsigned long long k_end = min(
            k_start + p.block_size,
            static_cast<unsigned long long>(min(qi + 1u, p.seq_len))
        );
        for (unsigned long long ki = k_start; ki < k_end; ++ki) {
            const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
            float dot = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                dot = fmaf(__ldg(q + q_base + d), __ldg(k + k_base + d), dot);
            }
            max_s = fmaxf(max_s, simd_sum(dot) * p.scale);
        }
    }
    float sum_e = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) out[q_base + d] = 0.0f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        const uint blk = __ldg(block_indices + blk_base + bi);
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (__ldg(block_indices + blk_base + prev) == blk) { dup = true; break; }
        }
        if (dup) continue;
        const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
        if (k_start > qi || k_start >= p.seq_len) continue;
        const unsigned long long k_end = min(
            k_start + p.block_size,
            static_cast<unsigned long long>(min(qi + 1u, p.seq_len))
        );
        for (unsigned long long ki = k_start; ki < k_end; ++ki) {
            const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
            float dot = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                dot = fmaf(__ldg(q + q_base + d), __ldg(k + k_base + d), dot);
            }
            const float ex = __expf(simd_sum(dot) * p.scale - max_s);
            sum_e += ex;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                out[q_base + d] = fmaf(ex, __ldg(v + k_base + d), out[q_base + d]);
            }
        }
    }
    const float inv_e = 1.0f / fmaxf(sum_e, 1e-30f);
    for (uint d = lane; d < p.head_dim; d += 32u) out[q_base + d] *= inv_e;
    if (lane == 0u) {
        lse_out[static_cast<long long>(bhq) * p.seq_len + qi] = max_s + logf(fmaxf(sum_e, 1e-30f));
    }
}

// 8 warps (256 threads) per CTA covering 8 consecutive queries x all `gqa` query heads of one
// `(b, hkv)`: grid = `(ceil(seq_len / 8), batch * hkv, 1)`, block = `(256, 1, 1)`.
// Accumulates `dK` and `dV` in SMEM (`sDK[16][128]`, `sDV[16][128]`) across all `8 * gqa` queries
// before flushing once per KV block -> `8 * gqa`x (32x for GQA=4) fewer global atomics and KV reads!
TENSA_KERNEL_BOUNDS(256, 2) qsa_sparse_attn_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint* __restrict__ block_indices,
    const float* __restrict__ out,
    const float* __restrict__ lse_in,
    const float* __restrict__ dout,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    const QsaSparseAttnParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint q_base_i = threadgroup_position_in_grid().x * 8u;
    const uint bhkv = threadgroup_position_in_grid().y;
    if (q_base_i >= p.seq_len || bhkv >= p.batch * p.hkv) return;

    const uint hkv_i = bhkv % p.hkv;
    const uint b = bhkv / p.hkv;
    const uint gqa = p.hq / p.hkv;
    const uint hq_start = hkv_i * gqa;
    const uint qi = q_base_i + warp_id;
    const bool q_active = (qi < p.seq_len);
    const uint q_max_blk = min(q_base_i + 8u, p.seq_len) - 1u;

    const long long kv_head_base = static_cast<long long>(bhkv) * p.seq_len * p.head_dim;

    __shared__ float sK[16][128];
    __shared__ float sV[16][128];
    __shared__ float sDK[16][128];
    __shared__ float sDV[16][128];
    __shared__ uint s_same_blks;

    if (p.head_dim <= 128u) {
        if (tid == 0u) {
            uint same = 1u;
            const long long b0_base = (static_cast<long long>(b) * p.seq_len + q_base_i) * p.top_b;
            const uint q_lim = min(q_base_i + 8u, p.seq_len);
            for (uint qj = q_base_i + 1u; qj < q_lim && same; ++qj) {
                const long long bj_base = (static_cast<long long>(b) * p.seq_len + qj) * p.top_b;
                for (uint bi = 0u; bi < p.top_b; ++bi) {
                    if (__ldg(block_indices + b0_base + bi) != __ldg(block_indices + bj_base + bi)) {
                        same = 0u;
                        break;
                    }
                }
            }
            s_same_blks = same;
        }
        __syncthreads();

        const uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
        const bool v0 = (d0 < p.head_dim), v1 = (d1 < p.head_dim), v2 = (d2 < p.head_dim), v3 = (d3 < p.head_dim);

        if (s_same_blks != 0u) {
            // Zero `dq` for all `8 * gqa` queries owned by this CTA once.
            if (q_active) {
                for (uint ho = 0u; ho < gqa; ++ho) {
                    const long long gid = (static_cast<long long>(b) * p.hq + (hq_start + ho)) * p.seq_len + qi;
                    const long long qb = gid * p.head_dim;
                    if (v0) dq[qb + d0] = 0.0f;
                    if (v1) dq[qb + d1] = 0.0f;
                    if (v2) dq[qb + d2] = 0.0f;
                    if (v3) dq[qb + d3] = 0.0f;
                }
            }
            const long long b0_base = (static_cast<long long>(b) * p.seq_len + q_base_i) * p.top_b;
            for (uint bi = 0u; bi < p.top_b; ++bi) {
                const uint blk = __ldg(block_indices + b0_base + bi);
                bool dup = false;
                for (uint prev = 0u; prev < bi; ++prev) {
                    if (__ldg(block_indices + b0_base + prev) == blk) { dup = true; break; }
                }
                if (dup) continue;
                const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
                if (k_start > q_max_blk || k_start >= p.seq_len) continue;
                const unsigned long long k_end = min(
                    k_start + p.block_size,
                    static_cast<unsigned long long>(min(q_max_blk + 1u, p.seq_len))
                );

                for (unsigned long long k_sub = k_start; k_sub < k_end; k_sub += 16ull) {
                    const uint chunk = static_cast<uint>(min(16ull, k_end - k_sub));
                    const uint elems = chunk * p.head_dim;
                    for (uint idx = tid; idx < elems; idx += 256u) {
                        const uint lr = idx / p.head_dim;
                        const uint ld = idx - lr * p.head_dim;
                        const long long kb = kv_head_base + static_cast<long long>(k_sub + lr) * p.head_dim + ld;
                        sK[lr][ld] = __ldg(k + kb);
                        sV[lr][ld] = __ldg(v + kb);
                        sDK[lr][ld] = 0.0f;
                        sDV[lr][ld] = 0.0f;
                    }
                    __syncthreads();

                    if (q_active && k_sub <= qi) {
                        const uint lim = static_cast<uint>(min(
                            static_cast<unsigned long long>(chunk),
                            static_cast<unsigned long long>(qi) + 1ull - k_sub
                        ));
                        for (uint ho = 0u; ho < gqa; ++ho) {
                            const long long gid = (static_cast<long long>(b) * p.hq + (hq_start + ho)) * p.seq_len + qi;
                            const long long qb = gid * p.head_dim;
                            const float lse = __ldg(lse_in + gid);
                            const float q0 = v0 ? __ldg(q + qb + d0) : 0.0f;
                            const float q1 = v1 ? __ldg(q + qb + d1) : 0.0f;
                            const float q2 = v2 ? __ldg(q + qb + d2) : 0.0f;
                            const float q3 = v3 ? __ldg(q + qb + d3) : 0.0f;
                            const float do0 = v0 ? __ldg(dout + qb + d0) : 0.0f;
                            const float do1 = v1 ? __ldg(dout + qb + d1) : 0.0f;
                            const float do2 = v2 ? __ldg(dout + qb + d2) : 0.0f;
                            const float do3 = v3 ? __ldg(dout + qb + d3) : 0.0f;
                            const float o0 = v0 ? __ldg(out + qb + d0) : 0.0f;
                            const float o1 = v1 ? __ldg(out + qb + d1) : 0.0f;
                            const float o2 = v2 ? __ldg(out + qb + d2) : 0.0f;
                            const float o3 = v3 ? __ldg(out + qb + d3) : 0.0f;
                            const float delta = simd_sum(fmaf(do0, o0, fmaf(do1, o1, fmaf(do2, o2, do3 * o3))));
                            float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;

                            for (uint lr = 0u; lr < lim; ++lr) {
                                const float k0 = v0 ? sK[lr][d0] : 0.0f;
                                const float k1 = v1 ? sK[lr][d1] : 0.0f;
                                const float k2 = v2 ? sK[lr][d2] : 0.0f;
                                const float k3 = v3 ? sK[lr][d3] : 0.0f;
                                const float vv0 = v0 ? sV[lr][d0] : 0.0f;
                                const float vv1 = v1 ? sV[lr][d1] : 0.0f;
                                const float vv2 = v2 ? sV[lr][d2] : 0.0f;
                                const float vv3 = v3 ? sV[lr][d3] : 0.0f;
                                const float dot = simd_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
                                const float dp = simd_sum(fmaf(do0, vv0, fmaf(do1, vv1, fmaf(do2, vv2, do3 * vv3))));
                                const float prob = __expf(dot * p.scale - lse);
                                const float ds = prob * (dp - delta) * p.scale;

                                if (v0) { dq0 = fmaf(ds, k0, dq0); atomicAdd(&sDK[lr][d0], ds * q0); atomicAdd(&sDV[lr][d0], prob * do0); }
                                if (v1) { dq1 = fmaf(ds, k1, dq1); atomicAdd(&sDK[lr][d1], ds * q1); atomicAdd(&sDV[lr][d1], prob * do1); }
                                if (v2) { dq2 = fmaf(ds, k2, dq2); atomicAdd(&sDK[lr][d2], ds * q2); atomicAdd(&sDV[lr][d2], prob * do2); }
                                if (v3) { dq3 = fmaf(ds, k3, dq3); atomicAdd(&sDK[lr][d3], ds * q3); atomicAdd(&sDV[lr][d3], prob * do3); }
                            }
                            if (v0) dq[qb + d0] += dq0;
                            if (v1) dq[qb + d1] += dq1;
                            if (v2) dq[qb + d2] += dq2;
                            if (v3) dq[qb + d3] += dq3;
                        }
                    }
                    __syncthreads();

                    // Coalesced single flush per CTA (`8 * gqa`x fewer global atomics!).
                    for (uint idx = tid; idx < elems; idx += 256u) {
                        const uint lr = idx / p.head_dim;
                        const uint ld = idx - lr * p.head_dim;
                        const long long kb = kv_head_base + static_cast<long long>(k_sub + lr) * p.head_dim + ld;
                        const float gdk = sDK[lr][ld];
                        const float gdv = sDV[lr][ld];
                        if (gdk != 0.0f) atomicAdd(dk + kb, gdk);
                        if (gdv != 0.0f) atomicAdd(dv + kb, gdv);
                    }
                    __syncthreads();
                }
            }
            return;
        }

        // General per-token varying `block_indices` fallback (still head_dim <= 128 register-resident).
        if (!q_active) return;
        const long long blk_base = (static_cast<long long>(b) * p.seq_len + qi) * p.top_b;
        for (uint ho = 0u; ho < gqa; ++ho) {
            const long long gid = (static_cast<long long>(b) * p.hq + (hq_start + ho)) * p.seq_len + qi;
            const long long qb = gid * p.head_dim;
            const float lse = __ldg(lse_in + gid);
            const float q0 = v0 ? __ldg(q + qb + d0) : 0.0f;
            const float q1 = v1 ? __ldg(q + qb + d1) : 0.0f;
            const float q2 = v2 ? __ldg(q + qb + d2) : 0.0f;
            const float q3 = v3 ? __ldg(q + qb + d3) : 0.0f;
            const float do0 = v0 ? __ldg(dout + qb + d0) : 0.0f;
            const float do1 = v1 ? __ldg(dout + qb + d1) : 0.0f;
            const float do2 = v2 ? __ldg(dout + qb + d2) : 0.0f;
            const float do3 = v3 ? __ldg(dout + qb + d3) : 0.0f;
            const float o0 = v0 ? __ldg(out + qb + d0) : 0.0f;
            const float o1 = v1 ? __ldg(out + qb + d1) : 0.0f;
            const float o2 = v2 ? __ldg(out + qb + d2) : 0.0f;
            const float o3 = v3 ? __ldg(out + qb + d3) : 0.0f;
            const float delta = simd_sum(fmaf(do0, o0, fmaf(do1, o1, fmaf(do2, o2, do3 * o3))));
            float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;

            for (uint bi = 0u; bi < p.top_b; ++bi) {
                const uint blk = __ldg(block_indices + blk_base + bi);
                bool dup = false;
                for (uint prev = 0u; prev < bi; ++prev) {
                    if (__ldg(block_indices + blk_base + prev) == blk) { dup = true; break; }
                }
                if (dup) continue;
                const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
                if (k_start > qi || k_start >= p.seq_len) continue;
                const unsigned long long k_end = min(
                    k_start + p.block_size,
                    static_cast<unsigned long long>(min(qi + 1u, p.seq_len))
                );
                for (unsigned long long ki = k_start; ki < k_end; ++ki) {
                    const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
                    const float k0 = v0 ? __ldg(k + k_base + d0) : 0.0f;
                    const float k1 = v1 ? __ldg(k + k_base + d1) : 0.0f;
                    const float k2 = v2 ? __ldg(k + k_base + d2) : 0.0f;
                    const float k3 = v3 ? __ldg(k + k_base + d3) : 0.0f;
                    const float vv0 = v0 ? __ldg(v + k_base + d0) : 0.0f;
                    const float vv1 = v1 ? __ldg(v + k_base + d1) : 0.0f;
                    const float vv2 = v2 ? __ldg(v + k_base + d2) : 0.0f;
                    const float vv3 = v3 ? __ldg(v + k_base + d3) : 0.0f;
                    const float dot = simd_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
                    const float dp = simd_sum(fmaf(do0, vv0, fmaf(do1, vv1, fmaf(do2, vv2, do3 * vv3))));
                    const float prob = __expf(dot * p.scale - lse);
                    const float ds = prob * (dp - delta) * p.scale;
                    if (v0) { dq0 = fmaf(ds, k0, dq0); atomicAdd(dk + k_base + d0, ds * q0); atomicAdd(dv + k_base + d0, prob * do0); }
                    if (v1) { dq1 = fmaf(ds, k1, dq1); atomicAdd(dk + k_base + d1, ds * q1); atomicAdd(dv + k_base + d1, prob * do1); }
                    if (v2) { dq2 = fmaf(ds, k2, dq2); atomicAdd(dk + k_base + d2, ds * q2); atomicAdd(dv + k_base + d2, prob * do2); }
                    if (v3) { dq3 = fmaf(ds, k3, dq3); atomicAdd(dk + k_base + d3, ds * q3); atomicAdd(dv + k_base + d3, prob * do3); }
                }
            }
            if (v0) dq[qb + d0] = dq0;
            if (v1) dq[qb + d1] = dq1;
            if (v2) dq[qb + d2] = dq2;
            if (v3) dq[qb + d3] = dq3;
        }
        return;
    }

    // General head_dim > 128 path.
    if (!q_active) return;
    const long long blk_base = (static_cast<long long>(b) * p.seq_len + qi) * p.top_b;
    for (uint ho = 0u; ho < gqa; ++ho) {
        const long long gid = (static_cast<long long>(b) * p.hq + (hq_start + ho)) * p.seq_len + qi;
        const long long qb = gid * p.head_dim;
        const float lse = __ldg(lse_in + gid);
        float delta_part = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            delta_part = fmaf(__ldg(dout + qb + d), __ldg(out + qb + d), delta_part);
            dq[qb + d] = 0.0f;
        }
        const float delta = simd_sum(delta_part);
        for (uint bi = 0u; bi < p.top_b; ++bi) {
            const uint blk = __ldg(block_indices + blk_base + bi);
            bool dup = false;
            for (uint prev = 0u; prev < bi; ++prev) {
                if (__ldg(block_indices + blk_base + prev) == blk) { dup = true; break; }
            }
            if (dup) continue;
            const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
            if (k_start > qi || k_start >= p.seq_len) continue;
            const unsigned long long k_end = min(
                k_start + p.block_size,
                static_cast<unsigned long long>(min(qi + 1u, p.seq_len))
            );
            for (unsigned long long ki = k_start; ki < k_end; ++ki) {
                const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
                float dot_p = 0.0f;
                float dp_p = 0.0f;
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    dot_p = fmaf(__ldg(q + qb + d), __ldg(k + k_base + d), dot_p);
                    dp_p = fmaf(__ldg(dout + qb + d), __ldg(v + k_base + d), dp_p);
                }
                const float prob = __expf(simd_sum(dot_p) * p.scale - lse);
                const float ds = prob * (simd_sum(dp_p) - delta) * p.scale;
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    dq[qb + d] = fmaf(ds, __ldg(k + k_base + d), dq[qb + d]);
                    atomicAdd(dk + k_base + d, ds * __ldg(q + qb + d));
                    atomicAdd(dv + k_base + d, prob * __ldg(dout + qb + d));
                }
            }
        }
    }
}
