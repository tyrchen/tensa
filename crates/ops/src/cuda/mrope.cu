// Universal 2D/3D Multimodal Rotary Position Embedding (mRoPE) CUDA kernel (`mrope_bf16`).
// Supports Qwen2.5-VL Contiguous3d, Qwen3-VL Interleaved3d, Qwen-NaViT Vit2dLocalFreq, and
// Pixtral-ViT Vit2dPixtral with global NeoX half-split `(pair, pair + half_rot)` pairing.

struct MRoPeParams {
    uint num_tokens;
    uint num_heads;
    uint head_dim;
    uint section_t;
    uint section_h;
    uint section_w;
    uint mode;
    float theta;
};

// Grid: (ceil(H * (D / 2) / 64), T, 1), Block: (64, 1, 1). Safe for in-place `y == x`.
TENSA_KERNEL mrope_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const int* pos_ids,
    bf16_t* y,
    MRoPeParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = p.head_dim >> 1u;
    const uint total_pairs = p.num_heads * half_d;
    const uint pair_idx = gid.x;
    const uint tok = gid.y;
    if (pair_idx >= total_pairs || tok >= p.num_tokens) return;

    const uint h = pair_idx / half_d;
    const uint pair = pair_idx - h * half_d;
    const ulong base =
        (static_cast<ulong>(tok) * static_cast<ulong>(p.num_heads) + static_cast<ulong>(h))
        * static_cast<ulong>(p.head_dim);

    const uint s0 = p.section_t;
    const uint s1 = p.section_h;
    const uint s2 = p.section_w;
    const uint half_rot = s0 + s1 + s2;

    if (pair >= half_rot) {
        const ulong c0 = base + static_cast<ulong>(2u * pair);
        const ulong c1 = c0 + 1ull;
        y[c0] = x[c0];
        y[c1] = x[c1];
        return;
    }

    uint axis = 0u;
    float inv_freq = 1.0f;
    if (p.mode == 0u) {
        axis = (pair < s0) ? 0u : ((pair < s0 + s1) ? 1u : 2u);
        inv_freq = powf(p.theta, -static_cast<float>(pair) / static_cast<float>(half_rot));
    } else if (p.mode == 1u) {
        const uint r = pair % 3u;
        if (r == 1u && pair < s1 * 3u) {
            axis = 1u;
        } else if (r == 2u && pair < s2 * 3u) {
            axis = 2u;
        } else {
            axis = 0u;
        }
        inv_freq = powf(p.theta, -static_cast<float>(pair) / static_cast<float>(half_rot));
    } else if (p.mode == 2u) {
        if (pair < s1) {
            axis = 1u;
            const uint denom = (s1 > 0u) ? s1 : 1u;
            inv_freq = powf(p.theta, -static_cast<float>(pair) / static_cast<float>(denom));
        } else {
            axis = 2u;
            const uint denom = (s2 > 0u) ? s2 : 1u;
            inv_freq = powf(p.theta, -static_cast<float>(pair - s1) / static_cast<float>(denom));
        }
    } else {
        uint freq_idx;
        if (pair < s1) {
            axis = 1u;
            freq_idx = 2u * pair;
        } else {
            axis = 2u;
            freq_idx = 2u * (pair - s1) + 1u;
        }
        inv_freq = powf(p.theta, -static_cast<float>(freq_idx) / static_cast<float>(half_rot));
    }

    const int pos = __ldg(pos_ids + static_cast<ulong>(tok) * 3ull + static_cast<ulong>(axis));
    const float ang = static_cast<float>(pos) * inv_freq;
    float s = 0.0f;
    float c = 0.0f;
    sincosf(ang, &s, &c);

    const ulong p0 = base + static_cast<ulong>(pair);
    const ulong p1 = base + static_cast<ulong>(half_rot + pair);
    const float x0 = bf16_to_f32(x[p0]);
    const float x1 = bf16_to_f32(x[p1]);
    y[p0] = f32_to_bf16(x0 * c - x1 * s);
    y[p1] = f32_to_bf16(x0 * s + x1 * c);
}
