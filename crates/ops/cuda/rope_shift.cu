// Shared backend-generic RoPE Delta KV Reindex CUDA kernels (half-split & interleaved)
// for infinite-horizon sliding-window / anchor+recent KV caches (`clade:RFC-175`, `clade:DES-598`).

struct RopeShiftParams {
    uint count;
    uint n_kv_heads;
    uint head_dim;
    uint src_start;
    uint dst_start;
    int delta_pos;
    uint interleaved;
    float rope_theta;
};

TENSA_KERNEL rope_shift_kv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* KSrc,
    const bf16_t* VSrc,
    bf16_t* KDst,
    bf16_t* VDst,
    RopeShiftParams p
) {
    uint3 gid = thread_position_in_grid();
    uint half_d = p.head_dim >> 1u;
    uint total_pairs = p.n_kv_heads * half_d;
    uint pair_idx = gid.x;
    uint row = gid.y;
    if (pair_idx >= total_pairs || row >= p.count) return;

    uint h = pair_idx / half_d;
    uint i = pair_idx - h * half_d;

    ulong src_base = (static_cast<ulong>(p.src_start + row) * p.n_kv_heads + h) * p.head_dim;
    ulong dst_base = (static_cast<ulong>(p.dst_start + row) * p.n_kv_heads + h) * p.head_dim;

    float inv_freq = powf(p.rope_theta, -static_cast<float>(2u * i) / static_cast<float>(p.head_dim));
    float ang = static_cast<float>(p.delta_pos) * inv_freq;
    float c = cosf(ang);
    float s = sinf(ang);

    if (p.interleaved != 0u) {
        ulong p0 = 2u * i;
        ulong p1 = p0 + 1u;
        float k0 = bf16_to_f32(KSrc[src_base + p0]);
        float k1 = bf16_to_f32(KSrc[src_base + p1]);
        KDst[dst_base + p0] = f32_to_bf16(k0 * c - k1 * s);
        KDst[dst_base + p1] = f32_to_bf16(k1 * c + k0 * s);
        VDst[dst_base + p0] = VSrc[src_base + p0];
        VDst[dst_base + p1] = VSrc[src_base + p1];
    } else {
        ulong p0 = i;
        ulong p1 = half_d + i;
        float k0 = bf16_to_f32(KSrc[src_base + p0]);
        float k1 = bf16_to_f32(KSrc[src_base + p1]);
        KDst[dst_base + p0] = f32_to_bf16(k0 * c - k1 * s);
        KDst[dst_base + p1] = f32_to_bf16(k1 * c + k0 * s);
        VDst[dst_base + p0] = VSrc[src_base + p0];
        VDst[dst_base + p1] = VSrc[src_base + p1];
    }
}
