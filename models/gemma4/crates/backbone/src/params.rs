//! `#[repr(C)]` parameter structs shared identically between Rust, Metal (`shaders/gemma4.metal`),
//! and CUDA (`kernels/gemma4.cu`) (`clade:DES-479`, `clade:RFC-135`).

/// Parameters for Gemma 4 RMSNorm (`weight` optional: `has_weight = 0` implements parameter-free
/// `v_norm`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// `1` when weighted, `0` for parameter-free `v_norm`.
    pub has_weight: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Parameters for fused `hidden = (hidden + delta) * scalar` followed by
/// `out = clamp(RMSNorm(hidden, w, eps), out_lo, out_hi)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResidualAddRmsNormParams {
    /// Number of token rows `S`.
    pub s: u32,
    /// Hidden width `D`.
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Multiplicative residual scalar (`1.0` inside sub-blocks, `layer_scalar` at layer end).
    pub scalar: f32,
    /// Lower clamp bound on normalized output (`-1e30` to disable).
    pub out_lo: f32,
    /// Upper clamp bound on normalized output (`+1e30` to disable).
    pub out_hi: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for fused `delta_norm = RMSNorm(delta, post_w)`,
/// `hidden = (hidden + delta_norm) * scalar`, `out = RMSNorm(hidden, pre_w)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormResidualAddRmsNormParams {
    /// Number of token rows `S`.
    pub s: u32,
    /// Hidden width `D`.
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Multiplicative residual scalar.
    pub scalar: f32,
}

/// Parameters for fused `delta_norm = RMSNorm(delta, post_w)`,
/// `hidden = (hidden + delta_norm) * scalar`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormResidualAddScaledParams {
    /// Number of token rows `S`.
    pub s: u32,
    /// Hidden width `D`.
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Multiplicative residual scalar.
    pub scalar: f32,
}

/// Parameters for scaled BF16 embedding gather `out[s, d] = table[ids[s], d] * scale`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedGatherParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Embedding width `D`.
    pub d: u32,
    /// Vocabulary size (bounds guard).
    pub vocab: u32,
    /// Multiplicative scale (`sqrt(D)`).
    pub scale: f32,
}

/// Parameters for Gemma 4 Per-Layer Embedding (PLE) combine + transpose from token-major
/// `[S, L, P]` into layer-major `[L, S, P]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleCombineParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Number of decoder layers `L`.
    pub num_layers: u32,
    /// Per-layer input width `P` (`256`).
    pub ple_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Model projection scale (`hidden_size^(-0.5)`).
    pub ctx_scale: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
    /// Padding.
    pub _pad2: u32,
}

/// Parameters for Gemma 4 half-split RoPE on `[S, H, D_h]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RopeParamsGpu {
    /// Sequence length `S`.
    pub s: u32,
    /// Number of heads `H`.
    pub heads: u32,
    /// Per-head dimension `D_h`.
    pub head_dim: u32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for fused per-head Q-norm + RoPE on KV-shared layers (`pos = start_pos + s`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QNormRopeParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Query head count `H`.
    pub n_heads: u32,
    /// Per-head dimension `D_h`.
    pub head_dim: u32,
    /// Starting absolute position of row 0.
    pub start_pos: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
    /// Padding.
    pub _pad2: u32,
}

/// Parameters for fused QKV split + per-head RMSNorm (`q_norm` / `k_norm` / `v_norm`) + RoPE.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QkvNormRopeSplitParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Query head count `H_q`.
    pub n_heads: u32,
    /// KV head count `H_kv`.
    pub kv_heads: u32,
    /// Per-head dimension `D_h` (`256` or `512`).
    pub head_dim: u32,
    /// `1` if `k_eq_v = true`, `0` otherwise.
    pub k_eq_v: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for fused QKV split + per-head norm + RoPE + direct scatter into ring/linear KV
/// cache (`phys_row = ring_capacity > 0 ? (start_pos + s) % ring_capacity : start_pos + s`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QkvWriteKvParams {
    /// Sequence length `S` (`1` for decode, up to `512` for chunked prefill).
    pub s: u32,
    /// Query head count `H_q`.
    pub n_heads: u32,
    /// KV head count `H_kv`.
    pub kv_heads: u32,
    /// Per-head dimension `D_h` (`256` or `512`).
    pub head_dim: u32,
    /// `1` if `k_eq_v = true`, `0` otherwise.
    pub k_eq_v: u32,
    /// Starting absolute position of row 0.
    pub start_pos: u32,
    /// Ring capacity (`sliding_window` for sliding layers; `0` for linear full layers).
    pub ring_capacity: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Parameters for Gemma 4 `prefix_bidir` SDPA (`split == 0`: full bidir; `split > 0`: state
/// tokens `i < split` attend `[0..split)`, suffix tokens `i >= split` attend `[0..kv_len)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrefixBidirSdpaParams {
    /// Number of query rows `S_q`.
    pub q_len: u32,
    /// Number of KV rows `S_kv`.
    pub kv_len: u32,
    /// Query head count `H_q`.
    pub n_heads: u32,
    /// KV head count `H_kv`.
    pub kv_heads: u32,
    /// Per-head dimension `D_h`.
    pub head_dim: u32,
    /// Prefix boundary `split` (`0` for pure bidirectional).
    pub split: u32,
    /// Attention logit scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for bidirectional sliding-window or full SDPA (`clade:DES-512`, EmbeddingGemma 2).
///
/// When `sliding_window == 0`, query `q_idx` attends to `[0..kv_len)` (full bidirectional).
/// When `sliding_window > 0`, query `q_idx` attends to all `ki` with
/// `|q_idx - ki| <= sliding_window` (inclusive bidirectional window).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BidirWindowSdpaParams {
    /// Number of query rows `S_q`.
    pub q_len: u32,
    /// Number of KV rows `S_kv`.
    pub kv_len: u32,
    /// Query head count `H_q`.
    pub n_heads: u32,
    /// KV head count `H_kv`.
    pub kv_heads: u32,
    /// Per-head dimension `D_h` (`256` or `512`).
    pub head_dim: u32,
    /// Inclusive bidirectional window radius (`0` = full bidirectional, `512` = sliding).
    pub sliding_window: u32,
    /// Attention logit scale (`1.0` for Gemma 4 / EmbeddingGemma 2).
    pub scale: f32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for zero-copy multi-question shared-prefix bidirectional SDPA.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SharedPrefixSdpaParams {
    /// Total query tokens across all batched questions.
    pub total_q_tokens: u32,
    /// Number of cached state tokens `S_state`.
    pub state_len: u32,
    /// Query head count `H_q`.
    pub n_heads: u32,
    /// KV head count `H_kv`.
    pub kv_heads: u32,
    /// Per-head dimension `D_h`.
    pub head_dim: u32,
    /// Attention logit scale (`1.0` for Gemma 4).
    pub scale: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for zero-copy causal ring-buffered SDPA (`clade:DES-479`).
///
/// Query row `q_idx` sits at absolute position `q_pos = query_start_pos + q_idx` and attends to
/// keys `ki in [k_start ..= q_pos]` where `k_start = (sliding_window > 0 && q_pos + 1 >
/// sliding_window) ? (q_pos + 1 - sliding_window) : 0`. Each key is fetched directly from
/// `phys = (ring_capacity > 0) ? (ki % ring_capacity) : ki` with zero ring copy.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CausalRingSdpaParams {
    /// Number of query rows `q_len` (`1` for decode, up to `512` for chunked prefill).
    pub q_len: u32,
    /// Query head count `H_q`.
    pub n_heads: u32,
    /// KV head count `H_kv`.
    pub kv_heads: u32,
    /// Per-head dimension `D_h` (`256` or `512`).
    pub head_dim: u32,
    /// Absolute position of query row 0.
    pub query_start_pos: u32,
    /// Sliding window size (`512`/`1024` for sliding layers; `0` for full layers).
    pub sliding_window: u32,
    /// Ring buffer row capacity (`sliding_window` for sliding layers; `0` for linear full layers).
    pub ring_capacity: u32,
    /// Attention logit scale (`1.0` for Gemma 4).
    pub scale: f32,
}

/// Parameters for 2-pass Split-KV FlashDecoding (`q_len == 1`) over ring/linear KV cache.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CausalRingSdpaSplitParams {
    /// Query head count `H_q`.
    pub n_heads: u32,
    /// KV head count `H_kv`.
    pub kv_heads: u32,
    /// Per-head dimension `D_h` (`256` or `512`).
    pub head_dim: u32,
    /// Absolute position of the single decode query (`k_end = q_pos + 1`).
    pub q_pos: u32,
    /// Sliding window size (`0` for full attention).
    pub sliding_window: u32,
    /// Ring buffer row capacity (`0` for linear full attention).
    pub ring_capacity: u32,
    /// Number of KV splits (`2..=64`).
    pub num_splits: u32,
    /// Attention logit scale (`1.0` for Gemma 4).
    pub scale: f32,
}

/// Parameters for GPU 65,536-bin BF16 histogram top-k / top-p sampling with logit softcapping.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GemmaSampleParams {
    /// Vocabulary size `V`.
    pub vocab: u32,
    /// Top-k cutoff (`1..=vocab`).
    pub top_k: u32,
    /// Final logit softcapping (`30.0`, `<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Inverse temperature `1.0 / temperature`.
    pub inv_temp: f32,
    /// Nucleus probability threshold `top_p` in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Uniform random draw in `[0.0, 1.0)`.
    pub draw: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for elementwise BF16 ops (GeGLU, scaled residual add, in-place scale, zero_u32).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ElemParams {
    /// Total element count.
    pub count: u32,
    /// Optional scalar factor.
    pub scalar: f32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for fused split-GeGLU on `[M, 2 * inter]` -> `[M, inter]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GegluSplitParams {
    /// Row count `M`.
    pub m: u32,
    /// Output half width `inter`.
    pub inter: u32,
    /// Padding.
    pub _pad0: u32,
    /// Padding.
    pub _pad1: u32,
}

/// Parameters for elementwise finite clamp `clamp(x, lo, hi)`.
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

/// Parameters for row gather across contiguous slices.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GatherRowsParams {
    /// Number of rows to gather `K`.
    pub num_rows: u32,
    /// Width of each row `D`.
    pub width: u32,
    /// Element stride between consecutive source slices.
    pub src_layer_stride: u32,
    /// Element stride between consecutive destination slices.
    pub dst_layer_stride: u32,
}

/// Parameters for contiguous row scatter `dst[dst_row_offset + r, :] = src[r, :]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ScatterRowsParams {
    /// Number of rows to copy.
    pub num_rows: u32,
    /// Elements per row.
    pub width: u32,
    /// Starting destination row offset.
    pub dst_row_offset: u32,
    /// Padding.
    pub _pad: u32,
}

/// Parameters for Gemma 4 ViT 2D learnable position embedding addition.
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

/// Parameters for Gemma 4 ViT 2D axial RoPE on `[N, H, D_h]`.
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

/// Parameters for tiled full-bidirectional ViT SDPA.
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

/// Parameters for Gemma 4 RMSNorm with optional pre-clamp and post-clamp (`ClippableLinear`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormClampedParams {
    /// Number of vectors `S`.
    pub s: u32,
    /// Vector width `D`.
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Pre-norm input clamp lower bound.
    pub in_lo: f32,
    /// Pre-norm input clamp upper bound.
    pub in_hi: f32,
    /// Post-norm output clamp lower bound.
    pub out_lo: f32,
    /// Post-norm output clamp upper bound.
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
    /// Query / KV heads `H`.
    pub heads: u32,
    /// Per-head dimension `D_h`.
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
/// clamp.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionGegluSplitParams {
    /// Number of patch rows `M`.
    pub m: u32,
    /// Intermediate width `I`.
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

/// Parameters for Gemma 4 ViT `k x k` spatial average pooling + `sqrt(D_v)` scaling.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionPoolParams {
    /// Patch grid width `patch_w`.
    pub patch_w: u32,
    /// Patch grid height `patch_h`.
    pub patch_h: u32,
    /// Pooling kernel edge `k` (`3`).
    pub kernel: u32,
    /// Vision hidden width `D_v`.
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

/// Parameters for column-slice add (`add_cols_bf16`) and extract (`extract_cols_bf16`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ColSliceParams {
    /// Number of token rows `M`.
    pub rows: u32,
    /// Row width of the full matrix.
    pub full_cols: u32,
    /// Row width of the slice.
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

/// Parameters for `scatter_single_row_zero_bf16`.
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
