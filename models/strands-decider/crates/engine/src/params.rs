//! `#[repr(C)]` parameter structs shared identically across Rust, Metal (`gemma4_decider.metal`),
//! and CUDA (`gemma4_decider.cu`) (`clade:RFC-135`).

/// Parameters for Gemma 4 RMSNorm (`with_weight = 1` or parameter-free `0` for `v_norm`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// `1` if multiplying by weight `w`, `0` for parameter-free `v_norm`.
    pub has_weight: u32,
    /// Epsilon (`1e-6`).
    pub eps: f32,
}

/// Parameters for fused `hidden = (hidden + delta) * scalar` followed by
/// `out = clamp(RMSNorm(hidden, w, eps), out_lo, out_hi)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResidualAddRmsNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// Epsilon (`1e-6`).
    pub eps: f32,
    /// Optional scalar applied to `hidden + delta` before writing back (`1.0` normally).
    pub scalar: f32,
    /// Optional post-norm clamp lower bound (`-1e30` when unused).
    pub out_lo: f32,
    /// Optional post-norm clamp upper bound (`1e30` when unused).
    pub out_hi: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for scaled BF16 embedding gather (`out[s, d] = table[ids[s], d] * scale`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedGatherParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Row width `D` (`hidden_size` or `num_layers * ple_dim`).
    pub d: u32,
    /// Vocabulary size `V`.
    pub vocab: u32,
    /// Scaling factor (`sqrt(hidden_size)` or `sqrt(ple_dim)`).
    pub scale: f32,
}

/// Parameters for fused PLE projection scale + RMSNorm + token PLE combine + layer-major transpose:
/// `out[l, s, p] = (RMSNorm(ctx[s, l*P + p] * ctx_scale, norm_w) + tok[s, l*P + p]) * inv_sqrt2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleCombineParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Number of layers `L`.
    pub num_layers: u32,
    /// Per-layer embedding width `P` (`256`).
    pub ple_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Pre-norm scale applied to `ctx_ple` (`D^-0.5`).
    pub ctx_scale: f32,
    /// Padding for 8-byte / 16-byte struct alignment.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
    /// Padding.
    pub _pad2: u32,
}

/// Parameters for in-place half-rotated RoPE (`rotate_half`) on `[S, H, D]` using `pos_ids[s]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RopeParamsGpu {
    /// Number of token rows `S`.
    pub s: u32,
    /// Number of heads `H`.
    pub heads: u32,
    /// Head dimension `D` (`256` or `512`).
    pub head_dim: u32,
    /// Unused padding for 16-byte alignment.
    pub _pad: u32,
}

/// Parameters for fused QKV split + per-head `q_norm` / `k_norm` / `v_norm` + RoPE on Q & K.
///
/// Reads contiguous `qkv[S, (n_heads + (k_eq_v ? 1 : 2) * kv_heads) * head_dim]` and writes
/// normalized/rotated `q[S, n_heads, head_dim]`, `k[S, kv_heads, head_dim]`, and
/// `v[S, kv_heads, head_dim]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QkvNormRopeSplitParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Query heads `H_q`.
    pub n_heads: u32,
    /// KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension `D` (`256` or `512`).
    pub head_dim: u32,
    /// `1` if `attention_k_eq_v` (`v` shares `k`'s pre-norm projection), `0` otherwise.
    pub k_eq_v: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for single-pass `prefix_bidir` SDPA (`scale = 1.0`, no causal mask, no window):
/// - If `split == 0`: every query `[0..q_len)` attends to every key `[0..kv_len)` (used for
///   state-only pass AND sliced single-question KV-shared layers where `q_len = 1`).
/// - If `split > 0`: queries `< split` attend to keys `[0..split)`; queries `>= split` attend to
///   keys `[0..kv_len)` (`StateSplit`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrefixBidirSdpaParams {
    /// Number of query positions `q_len`.
    pub q_len: u32,
    /// Number of key/value positions `kv_len`.
    pub kv_len: u32,
    /// Number of query heads `H_q`.
    pub n_heads: u32,
    /// Number of KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension (`256` or `512`).
    pub head_dim: u32,
    /// `StateSplit` boundary (`0` = full bidirectional over `[0..kv_len)`).
    pub split: u32,
    /// Softmax attention scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Unused padding for 16-byte alignment.
    pub _pad: u32,
}

/// Parameters for zero-copy multi-question shared-prefix bidirectional SDPA:
/// Each query `t in 0..total_q_tokens` belongs to question `r = q_owner[t]` whose question tokens
/// occupy `[q_start[r] .. q_start[r] + q_len[r])` in `(k_q, v_q)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SharedPrefixSdpaParams {
    /// Total query tokens (`sum(q_len)` before KV-shared slice, or `Q` after slice).
    pub total_q_tokens: u32,
    /// Shared state prefix length `S_state`.
    pub state_len: u32,
    /// Number of query heads `H_q`.
    pub n_heads: u32,
    /// Number of KV heads `H_kv`.
    pub kv_heads: u32,
    /// Head dimension (`256` or `512`).
    pub head_dim: u32,
    /// Softmax attention scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Padding for 16-byte alignment.
    pub _pad0: u32,
    /// Padding for 16-byte alignment.
    pub _pad1: u32,
}

/// Parameters for elementwise kernels (`geglu_mul`, `residual_add`, `scale_inplace`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ElemParams {
    /// Total element count.
    pub count: u32,
    /// Optional scalar factor (e.g., `layer_scalar`).
    pub scalar: f32,
    /// Padding for 16-byte alignment.
    pub _pad0: u32,
    /// Padding for 16-byte alignment.
    pub _pad1: u32,
}

/// Parameters for fused split GeGLU (`gate_up[m, 0..inter]` & `gate_up[m, inter..2*inter]` ->
/// `out[m, inter]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GegluSplitParams {
    /// Number of token rows `M`.
    pub m: u32,
    /// Intermediate width `I` (half of `gate_up` row width).
    pub inter: u32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for elementwise BF16 clamp (`out[i] = clamp(x[i], lo, hi)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ClampParams {
    /// Total element count.
    pub count: u32,
    /// Lower bound.
    pub lo: f32,
    /// Upper bound.
    pub hi: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for row gather (`out[i, d] = src[row_indices[i], d]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GatherRowsParams {
    /// Number of rows to extract (`Q`).
    pub num_rows: u32,
    /// Row width `D`.
    pub width: u32,
    /// Layer stride in elements when gathering `[L, S, P]` -> `[L, Q, P]` (`src_s * width`).
    pub src_layer_stride: u32,
    /// Destination layer stride (`num_rows * width`).
    pub dst_layer_stride: u32,
}

/// Parameters for GPU row scatter (`dst[dst_offset + r, d] = src[r, d]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ScatterRowsParams {
    /// Number of rows to copy (`num_soft_tokens`).
    pub num_rows: u32,
    /// Row width `D` (`text_hidden_size`).
    pub width: u32,
    /// Destination starting row index in `hidden` (`span_start`).
    pub dst_row_offset: u32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for Gemma 4 ViT 2D learned position embedding addition:
/// `hidden[py * patch_w + px, d] += table[0, px, d] + table[1, py, d]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionPosAddParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Vision hidden width `D_v` (`768` or `1152`).
    pub hidden_size: u32,
    /// `position_embedding_size` per axis (`10240`).
    pub pos_table_len: u32,
}

/// Parameters for Gemma 4 ViT 2D axial RoPE on `[N, H, D_h]` (`dims 0..D_h/2` by `px`,
/// `dims D_h/2..D_h` by `py`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionRope2dParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Number of heads `H` (`12` or `16`).
    pub heads: u32,
    /// Per-head dimension `D_h` (`64` or `72`).
    pub head_dim: u32,
}

/// Parameters for tiled full-bidirectional ViT SDPA (`N <= 2520`, `head_dim = 64` or `72`,
/// `scale = 1.0`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionSdpaParams {
    /// Number of valid patches `N = patch_w * patch_h`.
    pub seq_len: u32,
    /// Number of heads `H` (`12` or `16`).
    pub n_heads: u32,
    /// Per-head dimension `D_h` (`64` or `72`).
    pub head_dim: u32,
    /// Attention scale (`1.0`).
    pub scale: f32,
}

/// Parameters for Gemma 4 RMSNorm with optional pre-clamp and post-clamp (`ClippableLinear`
/// fusion in Vision Tower).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormClampedParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Pre-norm input clamp lower bound (`-inf` to disable).
    pub in_lo: f32,
    /// Pre-norm input clamp upper bound (`+inf` to disable).
    pub in_hi: f32,
    /// Post-norm output clamp lower bound (`-inf` to disable).
    pub out_lo: f32,
    /// Post-norm output clamp upper bound (`+inf` to disable).
    pub out_hi: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for fused Vision Tower QKV output-clamp + per-head norm + 2D axial RoPE + split.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionQkvSplitParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Query / KV heads `H` (`12` or `16`).
    pub heads: u32,
    /// Per-head dimension `D_h` (`64` or `72`).
    pub head_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// `q_proj` output clamp lower bound.
    pub q_lo: f32,
    /// `q_proj` output clamp upper bound.
    pub q_hi: f32,
    /// `k_proj` output clamp lower bound.
    pub k_lo: f32,
    /// `k_proj` output clamp upper bound.
    pub k_hi: f32,
    /// `v_proj` output clamp lower bound.
    pub v_lo: f32,
    /// `v_proj` output clamp upper bound.
    pub v_hi: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for fused Vision Tower split GeGLU with gate/up output clamps + down_proj input
/// clamp (`out = clamp(gelu_tanh(clamp(gate)) * clamp(up), down_in_lo, down_in_hi)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionGegluSplitParams {
    /// Number of patch rows `M`.
    pub m: u32,
    /// Intermediate width `I` (`3072` or `4304`).
    pub inter: u32,
    /// `gate_proj` output clamp lower bound.
    pub gate_lo: f32,
    /// `gate_proj` output clamp upper bound.
    pub gate_hi: f32,
    /// `up_proj` output clamp lower bound.
    pub up_lo: f32,
    /// `up_proj` output clamp upper bound.
    pub up_hi: f32,
    /// `down_proj` input clamp lower bound.
    pub out_lo: f32,
    /// `down_proj` input clamp upper bound.
    pub out_hi: f32,
}

/// Parameters for Gemma 4 ViT `k x k` spatial average pooling + `sqrt(D_v)` scaling (+ optional
/// standardization `(x - std_bias) * std_scale`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionPoolParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Pooling kernel edge `k` (`3`).
    pub kernel: u32,
    /// Vision hidden width `D_v` (`768` or `1152`).
    pub hidden_size: u32,
    /// `sqrt(hidden_size)` multiplier.
    pub root_hidden: f32,
    /// `1` if `std_bias` / `std_scale` standardization is enabled, `0` otherwise.
    pub standardize: u32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for column-slice add (`add_cols_bf16`) and extract (`extract_cols_bf16`) on
/// `[rows, full_cols]` <-> `[rows, sub_cols]` at column offset `col_offset` (LoRA on fused QKV /
/// Gate+Up projections).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ColSliceParams {
    /// Number of token rows `M`.
    pub rows: u32,
    /// Row width of the full matrix (`qkv_dim` or `2 * inter`).
    pub full_cols: u32,
    /// Row width of the slice (`q_dim`, `kv_dim`, or `inter`).
    pub sub_cols: u32,
    /// Starting column offset within each full row.
    pub col_offset: u32,
    /// Multiplicative scale for `add_cols_bf16` (`alpha / rank`).
    pub alpha: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
    /// Padding.
    pub _pad2: u32,
}

/// Parameters for `scatter_single_row_zero_bf16`: places `src_row[d]` into `dst[target_row, d]`
/// and zeros all other rows of `dst[s, d]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ScatterSingleRowParams {
    /// Total rows `S` in destination matrix.
    pub s: u32,
    /// Row width `D`.
    pub d: u32,
    /// Destination row index receiving `src_row`.
    pub target_row: u32,
    /// Padding.
    pub _pad: u32,
}
