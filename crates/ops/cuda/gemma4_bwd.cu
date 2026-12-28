#include "common.cuh"

// Gemma 4 Training Backward & Forward CUDA Kernels (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.1)
// Roofline-optimized with single-SFU `__sincosf`, fast `exp2f(exp * log2f(theta))`, and
// 128-bit `float4` vectorized clamp activation.

struct PartialRopeParams {
    uint num_seqs;
    uint num_heads;
    uint seq_len;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float rope_theta;
    uint _pad0;
};

struct AxialRope2dParams {
    uint batch;
    uint num_heads;
    uint num_patches;
    uint head_dim;
    float rope_theta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ClampActParams {
    uint count;
    float min_val;
    float max_val;
    uint _pad0;
};

TENSA_KERNEL_BOUNDS(256, 4) gemma4_partial_rope_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    float* __restrict__ y,
    const PartialRopeParams p
) {
    const uint half_d = p.head_dim >> 1;
    const uint total_pairs = p.num_seqs * p.num_heads * p.seq_len * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;

    const uint pair_idx = gid % half_d;
    const uint tmp0 = gid / half_d;
    const uint s = tmp0 % p.seq_len;
    const uint bh = tmp0 / p.seq_len;
    const long long base = (static_cast<long long>(bh) * p.seq_len + s) * p.head_dim;

    const uint half_rot = p.rotary_dim >> 1;
    const float x0 = __ldg(x + base + pair_idx);
    const float x1 = __ldg(x + base + pair_idx + half_d);
    if (pair_idx >= half_rot) {
        y[base + pair_idx] = x0;
        y[base + pair_idx + half_d] = x1;
        return;
    }

    const float pos = static_cast<float>(s + p.pos_offset);
    const float exponent = -2.0f * static_cast<float>(pair_idx) / static_cast<float>(p.head_dim);
    const float angle = pos * exp2f(exponent * log2f(p.rope_theta));
    float sn, c;
    __sincosf(angle, &sn, &c);

    y[base + pair_idx] = fmaf(x0, c, -x1 * sn);
    y[base + pair_idx + half_d] = fmaf(x1, c, x0 * sn);
}

TENSA_KERNEL_BOUNDS(256, 4) gemma4_partial_rope_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    const PartialRopeParams p
) {
    const uint half_d = p.head_dim >> 1;
    const uint total_pairs = p.num_seqs * p.num_heads * p.seq_len * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;

    const uint pair_idx = gid % half_d;
    const uint tmp0 = gid / half_d;
    const uint s = tmp0 % p.seq_len;
    const uint bh = tmp0 / p.seq_len;
    const long long base = (static_cast<long long>(bh) * p.seq_len + s) * p.head_dim;

    const uint half_rot = p.rotary_dim >> 1;
    const float g0 = __ldg(dy + base + pair_idx);
    const float g1 = __ldg(dy + base + pair_idx + half_d);
    if (pair_idx >= half_rot) {
        dx[base + pair_idx] = g0;
        dx[base + pair_idx + half_d] = g1;
        return;
    }

    const float pos = static_cast<float>(s + p.pos_offset);
    const float exponent = -2.0f * static_cast<float>(pair_idx) / static_cast<float>(p.head_dim);
    const float angle = pos * exp2f(exponent * log2f(p.rope_theta));
    float sn, c;
    __sincosf(angle, &sn, &c);

    dx[base + pair_idx] = fmaf(g0, c, g1 * sn);
    dx[base + pair_idx + half_d] = fmaf(g1, c, -g0 * sn);
}

TENSA_KERNEL_BOUNDS(256, 4) gemma4_axial_rope_2d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ pos_x,
    const float* __restrict__ pos_y,
    float* __restrict__ y,
    const AxialRope2dParams p
) {
    const uint half_d = p.head_dim >> 1;
    const uint quarter_d = p.head_dim >> 2;
    const uint total_pairs = p.batch * p.num_heads * p.num_patches * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;

    const uint pair_idx = gid % half_d;
    const uint tmp0 = gid / half_d;
    const uint patch = tmp0 % p.num_patches;
    const uint bh = tmp0 / p.num_patches;
    const long long base = (static_cast<long long>(bh) * p.num_patches + patch) * p.head_dim;

    const bool is_y_axis = (pair_idx >= quarter_d);
    const uint local_p = is_y_axis ? (pair_idx - quarter_d) : pair_idx;
    const uint axis_off = is_y_axis ? half_d : 0u;
    const float pos = is_y_axis ? __ldg(pos_y + patch) : __ldg(pos_x + patch);
    const float exponent = -2.0f * static_cast<float>(local_p) / static_cast<float>(half_d);
    const float angle = pos * exp2f(exponent * log2f(p.rope_theta));
    float sn, c;
    __sincosf(angle, &sn, &c);

    const float x0 = __ldg(x + base + axis_off + local_p);
    const float x1 = __ldg(x + base + axis_off + local_p + quarter_d);
    y[base + axis_off + local_p] = fmaf(x0, c, -x1 * sn);
    y[base + axis_off + local_p + quarter_d] = fmaf(x1, c, x0 * sn);
}

TENSA_KERNEL_BOUNDS(256, 4) gemma4_axial_rope_2d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ dy,
    const float* __restrict__ pos_x,
    const float* __restrict__ pos_y,
    float* __restrict__ dx,
    const AxialRope2dParams p
) {
    const uint half_d = p.head_dim >> 1;
    const uint quarter_d = p.head_dim >> 2;
    const uint total_pairs = p.batch * p.num_heads * p.num_patches * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;

    const uint pair_idx = gid % half_d;
    const uint tmp0 = gid / half_d;
    const uint patch = tmp0 % p.num_patches;
    const uint bh = tmp0 / p.num_patches;
    const long long base = (static_cast<long long>(bh) * p.num_patches + patch) * p.head_dim;

    const bool is_y_axis = (pair_idx >= quarter_d);
    const uint local_p = is_y_axis ? (pair_idx - quarter_d) : pair_idx;
    const uint axis_off = is_y_axis ? half_d : 0u;
    const float pos = is_y_axis ? __ldg(pos_y + patch) : __ldg(pos_x + patch);
    const float exponent = -2.0f * static_cast<float>(local_p) / static_cast<float>(half_d);
    const float angle = pos * exp2f(exponent * log2f(p.rope_theta));
    float sn, c;
    __sincosf(angle, &sn, &c);

    const float g0 = __ldg(dy + base + axis_off + local_p);
    const float g1 = __ldg(dy + base + axis_off + local_p + quarter_d);
    dx[base + axis_off + local_p] = fmaf(g0, c, g1 * sn);
    dx[base + axis_off + local_p + quarter_d] = fmaf(g1, c, -g0 * sn);
}

TENSA_KERNEL_BOUNDS(256, 4) gemma4_clamp_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    float* __restrict__ y,
    const ClampActParams p
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= p.count) return;
    if (base + 4u <= p.count
        && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(y) & 15ull) == 0ull)) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x + base));
        v.x = fminf(fmaxf(v.x, p.min_val), p.max_val);
        v.y = fminf(fmaxf(v.y, p.min_val), p.max_val);
        v.z = fminf(fmaxf(v.z, p.min_val), p.max_val);
        v.w = fminf(fmaxf(v.w, p.min_val), p.max_val);
        *reinterpret_cast<float4*>(y + base) = v;
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            y[i] = fminf(fmaxf(__ldg(x + i), p.min_val), p.max_val);
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) gemma4_clamp_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    const ClampActParams p
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= p.count) return;
    if (base + 4u <= p.count
        && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dy) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dx) & 15ull) == 0ull)) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x + base));
        float4 g = __ldg(reinterpret_cast<const float4*>(dy + base));
        *reinterpret_cast<float4*>(dx + base) = make_float4(
            (v.x >= p.min_val && v.x <= p.max_val) ? g.x : 0.0f,
            (v.y >= p.min_val && v.y <= p.max_val) ? g.y : 0.0f,
            (v.z >= p.min_val && v.z <= p.max_val) ? g.z : 0.0f,
            (v.w >= p.min_val && v.w <= p.max_val) ? g.w : 0.0f
        );
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            const float v = __ldg(x + i);
            dx[i] = (v >= p.min_val && v <= p.max_val) ? __ldg(dy + i) : 0.0f;
        }
    }
}
