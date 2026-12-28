#include <metal_stdlib>
using namespace metal;

// Gemma 4 Training Forward & Backward Operators (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.1)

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

kernel void gemma4_partial_rope_fwd_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant PartialRopeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2u;
    uint total_pairs = p.num_seqs * p.num_heads * p.seq_len * half_d;
    if (gid >= total_pairs) return;

    uint pair_idx = gid % half_d;
    uint tmp0 = gid / half_d;
    uint s = tmp0 % p.seq_len;
    uint bh = tmp0 / p.seq_len;
    ulong base = (ulong(bh) * p.seq_len + s) * p.head_dim;

    uint half_rot = p.rotary_dim / 2u;
    float x0 = x[base + pair_idx];
    float x1 = x[base + pair_idx + half_d];
    if (pair_idx >= half_rot) {
        y[base + pair_idx] = x0;
        y[base + pair_idx + half_d] = x1;
        return;
    }

    float pos = float(s + p.pos_offset);
    float exponent = -2.0f * float(pair_idx) / float(p.head_dim);
    float angle = pos * pow(p.rope_theta, exponent);
    float c = cos(angle);
    float sn = sin(angle);

    y[base + pair_idx] = x0 * c - x1 * sn;
    y[base + pair_idx + half_d] = x1 * c + x0 * sn;
}

kernel void gemma4_partial_rope_bwd_f32(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant PartialRopeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2u;
    uint total_pairs = p.num_seqs * p.num_heads * p.seq_len * half_d;
    if (gid >= total_pairs) return;

    uint pair_idx = gid % half_d;
    uint tmp0 = gid / half_d;
    uint s = tmp0 % p.seq_len;
    uint bh = tmp0 / p.seq_len;
    ulong base = (ulong(bh) * p.seq_len + s) * p.head_dim;

    uint half_rot = p.rotary_dim / 2u;
    float g0 = dy[base + pair_idx];
    float g1 = dy[base + pair_idx + half_d];
    if (pair_idx >= half_rot) {
        dx[base + pair_idx] = g0;
        dx[base + pair_idx + half_d] = g1;
        return;
    }

    float pos = float(s + p.pos_offset);
    float exponent = -2.0f * float(pair_idx) / float(p.head_dim);
    float angle = pos * pow(p.rope_theta, exponent);
    float c = cos(angle);
    float sn = sin(angle);

    dx[base + pair_idx] = g0 * c + g1 * sn;
    dx[base + pair_idx + half_d] = g1 * c - g0 * sn;
}

kernel void gemma4_axial_rope_2d_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* pos_x [[buffer(1)]],
    device const float* pos_y [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant AxialRope2dParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2u;
    uint quarter_d = p.head_dim / 4u;
    uint total_pairs = p.batch * p.num_heads * p.num_patches * half_d;
    if (gid >= total_pairs) return;

    uint pair_idx = gid % half_d;
    uint tmp0 = gid / half_d;
    uint patch = tmp0 % p.num_patches;
    uint bh = tmp0 / p.num_patches;
    ulong base = (ulong(bh) * p.num_patches + patch) * p.head_dim;

    bool is_y_axis = (pair_idx >= quarter_d);
    uint local_p = is_y_axis ? (pair_idx - quarter_d) : pair_idx;
    uint axis_off = is_y_axis ? half_d : 0u;
    float pos = is_y_axis ? pos_y[patch] : pos_x[patch];
    float exponent = -2.0f * float(local_p) / float(half_d);
    float angle = pos * pow(p.rope_theta, exponent);
    float c = cos(angle);
    float sn = sin(angle);

    float x0 = x[base + axis_off + local_p];
    float x1 = x[base + axis_off + local_p + quarter_d];
    y[base + axis_off + local_p] = x0 * c - x1 * sn;
    y[base + axis_off + local_p + quarter_d] = x1 * c + x0 * sn;
}

kernel void gemma4_axial_rope_2d_bwd_f32(
    device const float* dy [[buffer(0)]],
    device const float* pos_x [[buffer(1)]],
    device const float* pos_y [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant AxialRope2dParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2u;
    uint quarter_d = p.head_dim / 4u;
    uint total_pairs = p.batch * p.num_heads * p.num_patches * half_d;
    if (gid >= total_pairs) return;

    uint pair_idx = gid % half_d;
    uint tmp0 = gid / half_d;
    uint patch = tmp0 % p.num_patches;
    uint bh = tmp0 / p.num_patches;
    ulong base = (ulong(bh) * p.num_patches + patch) * p.head_dim;

    bool is_y_axis = (pair_idx >= quarter_d);
    uint local_p = is_y_axis ? (pair_idx - quarter_d) : pair_idx;
    uint axis_off = is_y_axis ? half_d : 0u;
    float pos = is_y_axis ? pos_y[patch] : pos_x[patch];
    float exponent = -2.0f * float(local_p) / float(half_d);
    float angle = pos * pow(p.rope_theta, exponent);
    float c = cos(angle);
    float sn = sin(angle);

    float g0 = dy[base + axis_off + local_p];
    float g1 = dy[base + axis_off + local_p + quarter_d];
    dx[base + axis_off + local_p] = g0 * c + g1 * sn;
    dx[base + axis_off + local_p + quarter_d] = g1 * c - g0 * sn;
}

kernel void gemma4_clamp_act_fwd_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant ClampActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    y[gid] = clamp(x[gid], p.min_val, p.max_val);
}

kernel void gemma4_clamp_act_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant ClampActParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = x[gid];
    dx[gid] = (v >= p.min_val && v <= p.max_val) ? dy[gid] : 0.0f;
}
