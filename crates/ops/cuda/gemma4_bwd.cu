#include "common.cuh"

// Gemma 4 Training Backward & Forward Operators:
// - Proportional Partial RoPE (head_dim <= 512, inv_freq denominator = head_dim, rotate-half
//   pairing (i, i + head_dim/2) for i < rotary_dim/2, matching HF Gemma4TextRotaryEmbedding &
//   models/gemma4)
// - 2D Axial RoPE for Gemma 4 VisionTower
// - Clipped activation (for Clipped Linear forward/backward)
// (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.1)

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

TENSA_KERNEL gemma4_partial_rope_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    const PartialRopeParams p
) {
    const uint half_d = p.head_dim / 2u;
    const uint total_pairs = p.num_seqs * p.num_heads * p.seq_len * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;

    const uint pair_idx = gid % half_d;
    const uint tmp0 = gid / half_d;
    const uint s = tmp0 % p.seq_len;
    const uint bh = tmp0 / p.seq_len;
    const long long base = (static_cast<long long>(bh) * p.seq_len + s) * p.head_dim;

    const uint half_rot = p.rotary_dim / 2u;
    const float x0 = __ldg(x + base + pair_idx);
    const float x1 = __ldg(x + base + pair_idx + half_d);
    if (pair_idx >= half_rot) {
        y[base + pair_idx] = x0;
        y[base + pair_idx + half_d] = x1;
        return;
    }

    const float pos = static_cast<float>(s + p.pos_offset);
    const float exponent = -2.0f * static_cast<float>(pair_idx) / static_cast<float>(p.head_dim);
    const float angle = pos * powf(p.rope_theta, exponent);
    const float c = cosf(angle);
    const float sn = sinf(angle);

    y[base + pair_idx] = x0 * c - x1 * sn;
    y[base + pair_idx + half_d] = x1 * c + x0 * sn;
}

TENSA_KERNEL gemma4_partial_rope_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    float* dx,
    const PartialRopeParams p
) {
    const uint half_d = p.head_dim / 2u;
    const uint total_pairs = p.num_seqs * p.num_heads * p.seq_len * half_d;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_pairs) return;

    const uint pair_idx = gid % half_d;
    const uint tmp0 = gid / half_d;
    const uint s = tmp0 % p.seq_len;
    const uint bh = tmp0 / p.seq_len;
    const long long base = (static_cast<long long>(bh) * p.seq_len + s) * p.head_dim;

    const uint half_rot = p.rotary_dim / 2u;
    const float g0 = __ldg(dy + base + pair_idx);
    const float g1 = __ldg(dy + base + pair_idx + half_d);
    if (pair_idx >= half_rot) {
        dx[base + pair_idx] = g0;
        dx[base + pair_idx + half_d] = g1;
        return;
    }

    const float pos = static_cast<float>(s + p.pos_offset);
    const float exponent = -2.0f * static_cast<float>(pair_idx) / static_cast<float>(p.head_dim);
    const float angle = pos * powf(p.rope_theta, exponent);
    const float c = cosf(angle);
    const float sn = sinf(angle);

    dx[base + pair_idx] = g0 * c + g1 * sn;
    dx[base + pair_idx + half_d] = g1 * c - g0 * sn;
}

TENSA_KERNEL gemma4_axial_rope_2d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* pos_x,
    const float* pos_y,
    float* y,
    const AxialRope2dParams p
) {
    const uint half_d = p.head_dim / 2u;
    const uint quarter_d = p.head_dim / 4u;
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
    const float angle = pos * powf(p.rope_theta, exponent);
    const float c = cosf(angle);
    const float sn = sinf(angle);

    const float x0 = __ldg(x + base + axis_off + local_p);
    const float x1 = __ldg(x + base + axis_off + local_p + quarter_d);
    y[base + axis_off + local_p] = x0 * c - x1 * sn;
    y[base + axis_off + local_p + quarter_d] = x1 * c + x0 * sn;
}

TENSA_KERNEL gemma4_axial_rope_2d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* pos_x,
    const float* pos_y,
    float* dx,
    const AxialRope2dParams p
) {
    const uint half_d = p.head_dim / 2u;
    const uint quarter_d = p.head_dim / 4u;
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
    const float angle = pos * powf(p.rope_theta, exponent);
    const float c = cosf(angle);
    const float sn = sinf(angle);

    const float g0 = __ldg(dy + base + axis_off + local_p);
    const float g1 = __ldg(dy + base + axis_off + local_p + quarter_d);
    dx[base + axis_off + local_p] = g0 * c + g1 * sn;
    dx[base + axis_off + local_p + quarter_d] = g1 * c - g0 * sn;
}

TENSA_KERNEL gemma4_clamp_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    const ClampActParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float v = __ldg(x + gid);
    y[gid] = fminf(fmaxf(v, p.min_val), p.max_val);
}

TENSA_KERNEL gemma4_clamp_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* dy,
    float* dx,
    const ClampActParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float v = __ldg(x + gid);
    dx[gid] = (v >= p.min_val && v <= p.max_val) ? __ldg(dy + gid) : 0.0f;
}
