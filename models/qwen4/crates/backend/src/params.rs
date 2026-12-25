//! `#[repr(C)]` uniform parameter blocks shared by every backend's Qwen4 kernels
//! (`clade:DES-439` §4.3). Field order and widths are the kernel ABI on all backends.

/// Uniform parameters for [`crate::Qwen4Kernels::embedding_tile`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Hidden dimension `D` (`2048`).
    pub d: u32,
    /// Hyper-Connections stream count `HC` (`4`).
    pub hc: u32,
    /// Quantization bit width (`0` = BF16, `4`/`6`/`8` = affine quantized).
    pub bits: u32,
    /// Quantization group size (`64` or `128`).
    pub g: u32,
}

/// Uniform parameters for Hyper-Connections grouped RMSNorm kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcNormParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Hyper-Connections stream count `HC` (`4`).
    pub hc: u32,
    /// Per-stream hidden dimension `D` (`2048`).
    pub d: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Uniform parameters for Hyper-Connections scale/SiLU/post-mix/inject kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcMixParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Stream count `HC` (`4`).
    pub hc: u32,
    /// Per-stream hidden dimension `D` (`2048`).
    pub d: u32,
    /// Low-rank dimension (`256`).
    pub lowrank: u32,
    /// Down-projection total width (`260` when combining inject, `256` otherwise).
    pub down_dim: u32,
    /// Non-zero to emit `inject[S, HC] = 2 * sigmoid(down[lowrank..] / HC)`.
    pub emit_inject: u32,
}

/// Uniform parameters for the Gated DeltaNet kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdnParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Key head count (`16`).
    pub hk: u32,
    /// Value head count (`32`).
    pub hv: u32,
    /// Head dimension (`128`).
    pub d: u32,
    /// Causal conv kernel size (`4`).
    pub conv_k: u32,
    /// Stride of fused `in_proj` output (`12352`).
    pub in_stride: u32,
    /// Offset of gate `z` inside `in_proj` (`8192`).
    pub z_off: u32,
    /// Offset of `b` inside `in_proj` (`12288`).
    pub b_off: u32,
    /// Offset of `a` inside `in_proj` (`12320`).
    pub a_off: u32,
    /// `0` = SiLU output gate (Qwen4), `1` = sigmoid output gate.
    pub use_sigmoid: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Per-slot device pointer descriptor for batched Gated DeltaNet decode (`24` bytes, 8-byte
/// aligned; matches CUDA `gdn_detail::GdnSlotDesc`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GdnSlotDesc {
    /// Device pointer to `prev_conv_state`.
    pub prev_conv: u64,
    /// Device pointer to `new_conv_state`.
    pub new_conv: u64,
    /// Device pointer to in-place `recurrent_state`.
    pub rec_state: u64,
}

/// Per-slot device pointer descriptor for fused K=1 Batched MTP verify Gated DeltaNet (`16` bytes,
/// 8-byte aligned; matches CUDA `gdn_detail::GdnVerify2SlotDesc`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GdnVerify2SlotDesc {
    /// Device pointer to in-place accepted post-token-0 `recurrent_state`.
    pub rec_state: u64,
    /// Device pointer to speculative post-token-1 `recurrent_state` (pointer-swapped on accept).
    pub spec_state: u64,
}

/// Per-slot device pointer descriptor for fused K=2 Batched MTP verify Gated DeltaNet (`24` bytes,
/// 8-byte aligned; matches CUDA `gdn_detail::GdnVerify3SlotDesc`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GdnVerify3SlotDesc {
    /// Device pointer to in-place accepted post-token-0 `recurrent_state`.
    pub rec_state: u64,
    /// Device pointer to speculative post-token-1 `recurrent_state` (swapped on accept >= 1).
    pub spec1_state: u64,
    /// Device pointer to speculative post-token-2 `recurrent_state` (swapped on accept == 2).
    pub spec2_state: u64,
}

/// Per-slot device pointer and position descriptor for batched QSA decode (`48` bytes, 8-byte
/// aligned; matches CUDA `qsa_ops_detail::QsaSlotDesc`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QsaSlotDesc {
    /// Device pointer to `k_cache`.
    pub k_cache: u64,
    /// Device pointer to `v_cache`.
    pub v_cache: u64,
    /// Device pointer to `pending_k`.
    pub pending_k: u64,
    /// Device pointer to `block_keys`.
    pub block_keys: u64,
    /// Current KV cache offset before appending this token.
    pub offset: u32,
    /// Pre-allocated KV cache time capacity for this slot.
    pub max_ctx: u32,
    /// Total completed indexer blocks after appending this token (`(offset + 1) / r`).
    pub n_blocks: u32,
    /// Explicit struct tail padding.
    pub _pad: u32,
}

/// Per-slot device pointer descriptor for batched Layer-1 PLE decode (`32` bytes, 8-byte aligned;
/// matches CUDA `ple_and_sample_detail::PleSlotDesc`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PleSlotDesc {
    /// Device pointer to `prev_tail`.
    pub prev_tail: u64,
    /// Device pointer to `new_tail`.
    pub new_tail: u64,
    /// Device pointer to `prev_conv_state`.
    pub prev_conv: u64,
    /// Device pointer to `new_conv_state`.
    pub new_conv: u64,
}

/// Uniform parameters for End-to-End Fused MoE kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Model hidden dimension `D` (`2048`).
    pub d: u32,
    /// Routed expert intermediate dimension `I` (`512`).
    pub i: u32,
    /// Total routed experts `E` (`256`).
    pub e: u32,
    /// Active experts per token (`8`).
    pub top_k: u32,
    /// Quantization group size (`64`).
    pub g: u32,
}

/// Byte offsets of the 9 tensors for a single routed expert packed inside one contiguous 256-byte
/// aligned GPU slab slot (`clade:RES-236` P0-2 bounded SLRU expert cache).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertPagedLayout {
    /// Byte offset to `gate_proj.weight` (`[I, D/2]`).
    pub off_gate_w: u32,
    /// Byte offset to `gate_proj.scales` (`[I, D/G]` bf16).
    pub off_gate_s: u32,
    /// Byte offset to `gate_proj.biases` (`[I, D/G]` bf16).
    pub off_gate_b: u32,
    /// Byte offset to `up_proj.weight` (`[I, D/2]`).
    pub off_up_w: u32,
    /// Byte offset to `up_proj.scales` (`[I, D/G]` bf16).
    pub off_up_s: u32,
    /// Byte offset to `up_proj.biases` (`[I, D/G]` bf16).
    pub off_up_b: u32,
    /// Byte offset to `down_proj.weight` (`[D, I/2]`).
    pub off_down_w: u32,
    /// Byte offset to `down_proj.scales` (`[D, I/G]` bf16).
    pub off_down_s: u32,
    /// Byte offset to `down_proj.biases` (`[D, I/G]` bf16).
    pub off_down_b: u32,
    /// Total 256-byte-aligned slot stride in bytes.
    pub slot_bytes: u32,
}

/// Uniform parameters for DFlash2 target hidden-state capture (`dflash_capture_slice_f32`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashCaptureParams {
    /// Number of tokens `S`.
    pub s: u32,
    /// Model hidden width `D`.
    pub d: u32,
    /// Total captured target layers.
    pub num_captures: u32,
    /// Capture slot index (`0..num_captures`).
    pub cap_idx: u32,
}

/// Uniform parameters for DFlash2 BF16 GEMM (`dflash_bf16_gemm`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashGemmParams {
    /// Batch rows (`1..=8`).
    pub m: u32,
    /// Output features (`N`).
    pub n: u32,
    /// Input features (`K`).
    pub k: u32,
    /// Non-zero when `x` is BF16 instead of FP32.
    pub x_is_bf16: u32,
    /// Non-zero to also emit BF16 output alongside FP32.
    pub out_is_bf16: u32,
    /// Explicit padding.
    pub pad0: u32,
}

/// Uniform parameters for DFlash2 standard RMSNorm (`dflash_rms_norm`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashNormParams {
    /// Number of rows `M`.
    pub m: u32,
    /// Feature width `D`.
    pub dim: u32,
    /// Non-zero to also emit BF16 output.
    pub out_bf16: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Uniform parameters for DFlash2 grouped dynamic convolution (`dflash_conv_prepare` &
/// `dflash_conv_res_norm`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashConvParams {
    /// Model hidden width.
    pub hidden: u32,
    /// Block sequence length (`2..=8`).
    pub length: u32,
    /// Convolution kernel size (`ks`).
    pub ks: u32,
    /// Channels per dynamic convolution group.
    pub group_size: u32,
    /// Sub-kernel set (`0` = prepare, `1` = finish).
    pub set: u32,
    /// Non-zero on final layer to skip position 0 (anchor) when writing norm output.
    pub skip_first: u32,
    /// Non-zero to also emit BF16 output.
    pub write_bf16: u32,
    /// RMSNorm epsilon (used by `dflash_conv_res_norm`).
    pub eps: f32,
}

/// Uniform parameters for DFlash2 context KV ring writer (`dflash_ctx_kv_write`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashRopeParams {
    /// Number of context rows to ingest (`1..=8`).
    pub count: u32,
    /// Query head count.
    pub nq: u32,
    /// KV head count.
    pub nk: u32,
    /// Head dimension (`<= 128`).
    pub hd: u32,
    /// Sliding-window ring buffer capacity.
    pub ring_cap: u32,
    /// Starting absolute token position.
    pub pos_base: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base theta.
    pub theta: f32,
}

/// Uniform parameters for DFlash2 fused sliding-window GQA (`dflash_attn_gqa`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashAttnParams {
    /// Draft block length (`2..=8`).
    pub block_len: u32,
    /// Query head count.
    pub nq: u32,
    /// KV head count.
    pub nk: u32,
    /// Head dimension (`<= 128`).
    pub hd: u32,
    /// Sliding-window ring buffer capacity.
    pub ring_cap: u32,
    /// Sliding window length.
    pub window: u32,
    /// Total ingested context tokens before this block.
    pub total_ctx: u32,
    /// Non-zero for causal block mask, `0` for bidirectional block attention.
    pub causal: u32,
    /// Non-zero to also emit BF16 output.
    pub out_bf16: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base theta.
    pub theta: f32,
    /// Explicit padding.
    pub pad0: u32,
}

/// Single Top-K `(val, id)` output entry emitted by `dflash_topk_merge`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlashTopKEntry {
    /// Logit value.
    pub val: f32,
    /// Vocabulary token ID.
    pub id: u32,
}

/// Uniform parameters for DFlash2 exact GPU Top-K (`dflash_topk_tiles_bf16` + `dflash_topk_merge`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashTopKParams {
    /// Full vocabulary size.
    pub vocab: u32,
    /// Number of tiles (`<= 256`).
    pub tiles: u32,
    /// Top-K count (`1..=16`).
    pub k: u32,
    /// Optional BPE prefix length (`0` = full vocabulary).
    pub prefix: u32,
    /// Optional special-token tail start (`0` = full vocabulary).
    pub tail_start: u32,
    /// Explicit padding.
    pub pad0: u32,
}

/// Uniform parameters for single-sync GPU DFlash2 `CandidateSelector`
/// (`dflash_selector_walk_i8`). Byte-identical to `DFlashSelectorParams` in
/// `dflash2_ops.metal` and `dflash2_ops.cu` (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DFlashSelectorParams {
    /// Anchor token ID written to `out_verify_ids[0]` and used as initial predecessor.
    pub anchor_tok: u32,
    /// Number of draft positions to walk (`1..=7`).
    pub drafts: u32,
    /// Candidate pool width per position (`1..=16`).
    pub k: u32,
    /// Codebook rank (`<= 256`).
    pub rank: u32,
    /// Full vocabulary size.
    pub vocab_size: u32,
    /// Non-zero when `vocab_map` remaps compact Top-K indices to original vocab IDs.
    pub use_vocab_map: u32,
    /// Non-zero to score bilinear predecessor/successor codebooks; `0` for unary Top-K only.
    pub use_selector: u32,
    /// Sparse draft distribution width per position (`<= 64`, typically `16`).
    pub sparse_m: u32,
    /// `1.0 / temperature` (`<= 0.0` runs exact greedy `walk_greedy`).
    pub inv_temp: f32,
    /// Nucleus Top-P cutoff (`0 < top_p <= 1.0`).
    pub top_p: f32,
    /// Relative Min-P cutoff (`0.0` = disabled).
    pub min_p: f32,
    /// Top-K cutoff (`0` = disabled).
    pub top_k: u32,
    /// Deterministic Philox2x32 RNG seed for `walk_sampled`.
    pub rng_seed: u32,
    /// Explicit padding.
    pub pad0: u32,
    /// Explicit padding.
    pub pad1: u32,
    /// Explicit padding.
    pub pad2: u32,
}

const _: () = assert!(std::mem::size_of::<DFlashSelectorParams>() == 64);

/// Uniform parameters for the QSA attention kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Query heads (`16`).
    pub hq: u32,
    /// KV heads (`2`).
    pub hk: u32,
    /// Head dimension (`256`).
    pub d: u32,
    /// Stride of fused `in_proj` (`10880`).
    pub in_stride: u32,
    /// Offset of `k` inside `in_proj` (`8192`).
    pub k_off: u32,
    /// Offset of `v` inside `in_proj` (`8704`).
    pub v_off: u32,
    /// Partial rotary dimension (`64`).
    pub rotary_dim: u32,
    /// Current KV cache offset before appending `s` tokens.
    pub offset: u32,
    /// Pre-allocated KV cache time capacity.
    pub max_ctx: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// `-2.0 * log2(rope_theta) / rotary_dim`.
    pub log_theta_inv: f32,
    /// Attention scale `1.0 / sqrt(D)`.
    pub scale: f32,
}

/// Uniform parameters for in-place virtual -> physical QSA token index remapping via page table.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaRemapParams {
    /// Total number of `i32` elements in `tok_indices`.
    pub n_elems: u32,
    /// Number of entries in `logical_to_phys_page`.
    pub num_logical_pages: u32,
    /// `log2(PAGE_TOKENS)` (`6` for `PAGE_TOKENS = 64`).
    pub page_shift: u32,
    /// `PAGE_TOKENS - 1` (`63` for `PAGE_TOKENS = 64`).
    pub page_mask: u32,
}

/// Uniform parameters for filling causal dense paged token indices `[s, sel_k]` on GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaDenseIdxParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Number of columns per query row (`new_offset = offset + s`).
    pub sel_k: u32,
    /// Starting KV logical offset BEFORE appending `s` tokens.
    pub offset: u32,
    /// Number of entries in `logical_to_phys_page`.
    pub num_logical_pages: u32,
    /// `log2(PAGE_TOKENS)` (`6` for `PAGE_TOKENS = 64`).
    pub page_shift: u32,
    /// `PAGE_TOKENS - 1` (`63` for `PAGE_TOKENS = 64`).
    pub page_mask: u32,
}

/// Uniform parameters for PLE n-gram hash + 16-head lookup.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleHashParams {
    /// Sequence length `S`.
    pub s: u32,
    /// N-gram order (`3`).
    pub ngram_size: u32,
    /// Heads per n-gram order (`8`).
    pub heads_per_ngram: u32,
    /// Total n-gram heads (`16`).
    pub num_heads: u32,
    /// Per-head embedding dim (`128`).
    pub head_dim: u32,
    /// Quantization bits (`4`).
    pub bits: u32,
    /// Quantization group size (`32`).
    pub group_size: u32,
    /// Explicit padding matching MSL `long` 8-byte alignment.
    pub _pad0: u32,
    /// EOS token ID used for n-gram boundary clamping.
    pub eos_token_id: i64,
    /// Scalar weight scale multiplier.
    pub weight_scale: f32,
    /// Trailing struct alignment padding to 8 bytes.
    pub _pad1: u32,
}

/// Uniform parameters for PLE gate + dilated short convolution.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleGateParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Stream count `HC` (`4`).
    pub hc: u32,
    /// Per-stream hidden dimension `D` (`2048`).
    pub d: u32,
    /// Short conv kernel size (`4`).
    pub conv_k: u32,
    /// Short conv dilation (`3`).
    pub dilation: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Uniform parameters for [`crate::Qwen4Kernels::sample_top_p`] and
/// [`crate::Qwen4Kernels::target_prob_of_token`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    /// Batch/sequence rows `S`.
    pub s: u32,
    /// Active (possibly compacted) vocabulary size `V`.
    pub v: u32,
    /// `0` = BF16 logits, `1` = F32 preprocessed logits.
    pub src_is_f32: u32,
    /// Top-K limit (`0` = disabled).
    pub top_k: u32,
    /// `1.0 / temperature` (`<= 0.0` triggers greedy argmax).
    pub inv_temp: f32,
    /// Top-P nucleus probability threshold (`0 < top_p <= 1.0`).
    pub top_p: f32,
    /// Min-P relative threshold (`0.0` = disabled).
    pub min_p: f32,
    /// Per-step deterministic RNG seed.
    pub rng_seed: u32,
    /// Non-zero when a compact vocabulary map is bound at buffer(3).
    pub use_vocab_map: u32,
    /// Full original vocabulary size (bounds-check for `orig_to_compact`).
    pub full_vocab: u32,
}

/// Uniform parameters for long-context QSA sparse indexer kernels (`kv_len > 2048`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IndexerParams {
    /// Sequence length `S`.
    pub s: u32,
    /// Fused QSA `in_proj` output stride (`10880`).
    pub in_stride: u32,
    /// Offset of `index_qk` inside `in_proj` (`9216`).
    pub idx_off: u32,
    /// Indexer query heads (`4`).
    pub n_heads: u32,
    /// Indexer head dimension (`128`).
    pub head_dim: u32,
    /// Partial rotary dim (`64`).
    pub rotary_dim: u32,
    /// Block compression ratio (`4`).
    pub r: u32,
    /// KV offset BEFORE appending `s` tokens.
    pub prev_offset: u32,
    /// Total completed blocks AFTER appending `s` tokens.
    pub n_blocks: u32,
    /// Number of top blocks selected (`512` -> `2048` tokens).
    pub block_topk: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// `-2.0 * log2(rope_theta) / rotary_dim`.
    pub log_theta_inv: f32,
    /// `1.0 / sqrt(head_dim)`.
    pub scale: f32,
}

/// Uniform parameters for [`crate::Qwen4Kernels::requantize_affine_g64`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RequantParams {
    /// Rows to re-quantize.
    pub n: u32,
    /// Input features `K` (multiple of `64`).
    pub k: u32,
    /// Source bit width.
    pub src_bits: u32,
    /// Source group size.
    pub src_g: u32,
    /// Destination bit width (`3`, `4`, or `6`; destination group size is always `64`).
    pub dst_bits: u32,
}

/// Number of sparse `(token_id, prob)` entries stored per slot in the batched speculative draft
/// distribution (`clade:RFC-129` M2; `64 * 8 = 512` bytes/slot).
pub const MTP_SPARSE_DIST_M: u32 = 64;

/// Per-slot sampling parameters for batched speculative draft/verify (`clade:RFC-129` M2).
///
/// 32 bytes, 8-byte aligned. Updated in host-visible memory per step without mutating kernel
/// parameters so CUDA Graph stays 100% constant across heterogeneous sampling sessions.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchedSampleSlotDesc {
    /// `1.0 / temperature` (`<= 0.0` triggers exact greedy argmax).
    pub inv_temp: f32,
    /// Top-P nucleus probability threshold (`0 < top_p <= 1.0`).
    pub top_p: f32,
    /// Min-P relative threshold (`0.0` = disabled).
    pub min_p: f32,
    /// Top-K limit (`0` = disabled).
    pub top_k: u32,
    /// Per-slot deterministic RNG seed for Philox2x32.
    pub rng_seed: u32,
    /// Reserved alignment padding.
    pub _pad0: u32,
    /// Reserved alignment padding.
    pub _pad1: u32,
    /// Reserved alignment padding.
    pub _pad2: u32,
}

/// Uniform parameters for batched speculative draft and verify sampling kernels
/// (`clade:RFC-129` M2).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BatchedMtpSampleParams {
    /// Batch size `B` (number of slots).
    pub b: u32,
    /// Active vocabulary size `V`.
    pub v: u32,
    /// Non-zero when a compact-to-original vocabulary map is bound.
    pub use_vocab_map: u32,
    /// Number of sparse draft distribution entries per slot ([`MTP_SPARSE_DIST_M`] = 64).
    pub sparse_m: u32,
    /// RNG domain separation salt (distinct across draft1/draft2/ver0/ver1/bonus).
    pub stage_salt: u32,
    /// Execution mode: `0` = draft sample, `1` = verify + rejection resample, `2` = bonus sample.
    pub mode: u32,
}

/// 40-byte slot descriptor for Mega-Fused Variable-Length Batched GDN Prefill (`clade:RFC-132`).
///
/// Byte-identical to `gdn_detail::GdnVarlenPrefillSlotDesc` in `gdn_ops.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GdnVarlenPrefillSlotDesc {
    /// Device pointer to `recurrent_state` (read if `zero_init == 0`, written once at end).
    pub rec_state: u64,
    /// Device pointer to input `conv_state[cur_c]` (read if `zero_init == 0`).
    pub conv_in: u64,
    /// Device pointer to output `conv_state[1 - cur_c]` (written once at end).
    pub conv_out: u64,
    /// Starting token row in the packed `proj_all` / `out` tensors.
    pub tok_off: u32,
    /// Number of tokens in this prompt slice.
    pub tok_len: u32,
    /// Non-zero when starting from a fresh or lazily reset cache (skips reading `rec_state` and
    /// `conv_in`, initializing them to zero in registers).
    pub zero_init: u32,
    /// Reserved alignment padding.
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<GdnVarlenPrefillSlotDesc>() == 40);

/// Equal-width `W <= 8` speculative draft-tree metadata (`clade:DES-476` P3).
///
/// 136 bytes, 4-byte aligned, shared verbatim by Metal tree-verify kernels (GDN, PLE, QSA) and
/// indexed accepted-path commit/compaction kernels.
///
/// Row `0` is always the verified anchor (`parent[0] = -1, depth[0] = 0, anc_mask[0] = 1`).
/// Rows `1..width` are in topological order (`0 <= parent[r] < r`) laid out main-path-first so
/// main-chain accepts commit with O(1) zero-copy QSA KV trim.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpecTreeMetaW8 {
    /// Active tree width `W` (`1..=8`, anchor + drafted nodes).
    pub width: u32,
    /// Number of accepted rows during indexed commit/replay (`1..=8`).
    pub accepted_len: u32,
    /// Parent row index per tree row (`parent[0] = -1`, `0 <= parent[r] < r`).
    pub parent: [i32; 8],
    /// Distance from anchor (`depth[0] = 0`, `depth[r] = depth[parent[r]] + 1`).
    pub depth: [u32; 8],
    /// Ancestor-or-self bitmask (`bit c` set iff `c` lies on root-to-`r` path).
    pub anc_mask: [u32; 8],
    /// Accepted tree row indices in ascending topological order (`accepted_rows[0] = 0`).
    pub accepted_rows: [u32; 8],
}

impl Default for SpecTreeMetaW8 {
    fn default() -> Self {
        Self {
            width: 1,
            accepted_len: 1,
            parent: [-1, 0, 1, 2, 3, 4, 5, 6],
            depth: [0, 1, 2, 3, 4, 5, 6, 7],
            anc_mask: [1, 3, 7, 15, 31, 63, 127, 255],
            accepted_rows: [0, 1, 2, 3, 4, 5, 6, 7],
        }
    }
}

const _: () = assert!(std::mem::size_of::<SpecTreeMetaW8>() == 136);

/// Uniform descriptor for V4-P2 lossless stochastic multi-branch tree verification (`W <= 8`,
/// `gpu_tree_verify_sample_w8_native`, `clade:DES-477`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpecTreeSampleW8 {
    /// Active tree width `W` (`1..=8`, anchor + drafted nodes).
    pub width: u32,
    /// Active vocabulary row width `V`.
    pub v: u32,
    /// Non-zero when `vocab_map` translates compact indices to original token IDs.
    pub use_vocab_map: u32,
    /// Philox RNG stage salt.
    pub stage_salt: u32,
    /// Number of distinct drafted children (`0..=7`) attached to each tree node `u`.
    pub child_count: [u32; 8],
    /// Distinct child token IDs for each tree node `u` (`child_toks[u][0..child_count[u]]`).
    pub child_toks: [[u32; 8]; 8],
}

impl Default for SpecTreeSampleW8 {
    fn default() -> Self {
        Self {
            width: 1,
            v: 0,
            use_vocab_map: 0,
            stage_salt: 0x42,
            child_count: [0; 8],
            child_toks: [[u32::MAX; 8]; 8],
        }
    }
}

const _: () = assert!(std::mem::size_of::<SpecTreeSampleW8>() == 304);

/// Uniform parameters for V4-P3 `PrefixCache` Q8 QSA KV compression/decompression
/// (`qsa_kv_quantize_q8_native` / `qsa_kv_dequantize_q8_native`, `clade:DES-477`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QsaKvQ8Params {
    /// Number of KV heads (`HK`, e.g. 2).
    pub hk: u32,
    /// Active token length to quantize or dequantize.
    pub len: u32,
    /// Source time-axis stride (`src_max_ctx`).
    pub src_max_ctx: u32,
    /// Destination time-axis stride (`dst_max_ctx`).
    pub dst_max_ctx: u32,
    /// Head dimension (`D`, e.g. 256).
    pub d: u32,
    /// Padding to 8-byte alignment.
    pub pad0: u32,
}

const _: () = assert!(std::mem::size_of::<QsaKvQ8Params>() == 24);

/// Uniform parameters for exact ancestor-incremental tree penalty adjustment
/// (`logits_apply_tree_delta_penalties_native`, `clade:DES-478` V5-P1).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TreeDeltaPenaltyParams {
    /// Active tree width `W <= 8`.
    pub width: u32,
    /// Active vocabulary size `V`.
    pub v: u32,
    /// Repetition penalty (`1.0` = disabled).
    pub rep_penalty: f32,
    /// Presence penalty (`0.0` = disabled).
    pub presence_penalty: f32,
    /// Frequency penalty (`0.0` = disabled).
    pub frequency_penalty: f32,
    /// Padding to 32-byte alignment.
    pub _pad0: u32,
    /// Padding to 32-byte alignment.
    pub _pad1: u32,
    /// Padding to 32-byte alignment.
    pub _pad2: u32,
    /// Parent index for each tree node (`-1` for root node 0).
    pub parent: [i32; 8],
    /// Compact vocabulary token ID for each tree node (`u32::MAX` if unmapped).
    pub verify_toks: [u32; 8],
    /// History frequency of `verify_toks[i]` BEFORE the current verify round.
    pub prior_counts: [u32; 8],
}

const _: () = assert!(std::mem::size_of::<TreeDeltaPenaltyParams>() == 128);

/// Uniform parameters for dynamic LoRA hot-mount inference (`lora_project_a_bf16_native` +
/// `lora_add_b_bf16_native`, `clade:DES-478` V5-P4).
///
/// Supports both standalone projections (`col_offset = 0`, `out_dim = out_stride`) and sub-slices
/// of fused projections (`q_proj`/`k_proj`/`v_proj` inside `qsa.in_proj`, or `gate_proj`/`up_proj`
/// inside `shared_gate_up`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LoraParams {
    /// Sequence / batch row count `S`.
    pub s: u32,
    /// Input width `K`.
    pub in_dim: u32,
    /// Low-rank bottleneck `R` (`>= 1`).
    pub rank: u32,
    /// Adapter output width `N` (`col_offset + out_dim <= out_stride`).
    pub out_dim: u32,
    /// Row stride of destination tensor `y` (`[S, out_stride]`).
    pub out_stride: u32,
    /// Column offset inside each destination row of `y`.
    pub col_offset: u32,
    /// Scaling factor (`lora_alpha / rank`).
    pub scale: f32,
    /// Alignment padding to 32 bytes.
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<LoraParams>() == 32);

/// Uniform parameters for V5-P5 2-Pass Split-KV FlashDecoding QSA decode kernels
/// (`qsa_dense_sdpa_splitkv_s1_native`, `qsa_indexed_sdpa_splitkv_s1_native`,
/// `qsa_sdpa_splitkv_reduce_gated_native`, `clade:DES-478` V5-P5).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaSplitKvParams {
    /// Core QSA attention parameters (`52` bytes).
    pub base: QsaParams,
    /// Selected token count `sel_k` for sparse indexed split-KV (`0` for dense).
    pub sel_k: u32,
    /// Number of KV-time splits dispatched along `grid.x` (`2..=8`).
    pub num_splits: u32,
    /// Stride in `f32` elements per `(s, hq, split)` partial record (`D + 2`, e.g. `258`).
    pub split_stride: u32,
}

const _: () = assert!(std::mem::size_of::<QsaSplitKvParams>() == 64);

/// Epilogue mode fused into [`VisionGemmParams`] (`vision_bf16_gemm_bias_native`, `clade:DES-508`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionGemmEpilogue {
    /// Store `X @ W^T + bias` directly as BF16.
    None = 0,
    /// Apply `gelu_pytorch_tanh` (ViT MLP `linear_fc1`).
    GeluTanh = 1,
    /// Apply exact `erf` GELU (Spatial Merger `linear_fc1`).
    GeluErf = 2,
    /// Add `residual[m, n]` in-place (`X @ W^T + bias + residual`, ViT `attn.proj` & `mlp.fc2`).
    ResidualAdd = 3,
}

/// Uniform parameters for `vision_bf16_gemm_bias_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionGemmParams {
    /// Input rows `M` (patch count or merged token count).
    pub m: u32,
    /// Output columns `N`.
    pub n: u32,
    /// Inner contraction width `K`.
    pub k: u32,
    /// Fused epilogue mode (`VisionGemmEpilogue as u32`).
    pub epilogue: u32,
}

const _: () = assert!(std::mem::size_of::<VisionGemmParams>() == 16);

/// Uniform parameters for `vision_pos_interp_add_bf16_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionPosInterpParams {
    /// Total patches `N`.
    pub n: u32,
    /// ViT hidden size `D` (`1152`).
    pub d: u32,
    /// Number of entries in `pos_table` (`2304`).
    pub table_len: u32,
    /// Alignment padding.
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<VisionPosInterpParams>() == 16);

/// Uniform parameters for `vision_layernorm_bf16_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionNormParams {
    /// Number of rows `N`.
    pub n: u32,
    /// Row width `D` (`1152`).
    pub d: u32,
    /// LayerNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<VisionNormParams>() == 16);

/// Uniform parameters for `vision_qkv_rope2d_split_bf16_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionRope2dParams {
    /// Total patches `N`.
    pub n: u32,
    /// Attention head count `H` (`16`).
    pub num_heads: u32,
    /// Head dimension `HD` (`72`, divisible by 4).
    pub head_dim: u32,
    /// Alignment padding.
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<VisionRope2dParams>() == 16);

/// Uniform parameters for `vision_bidir_flash_attn_bf16_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionAttnParams {
    /// Total packed patches `N`.
    pub n: u32,
    /// Number of packed image segments (`cu_seqlens.len() - 1`).
    pub num_imgs: u32,
    /// Attention head count `H` (`16`).
    pub num_heads: u32,
    /// Head dimension `HD` (`72`).
    pub head_dim: u32,
    /// Attention softmax scale (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<VisionAttnParams>() == 24);

/// Uniform parameters for `vision_scatter_hc_tile_bf16_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionScatterParams {
    /// Number of visual tokens to scatter into this chunk (`M <= S`).
    pub num_vis: u32,
    /// LLM hidden size `D` (`2048`).
    pub d: u32,
    /// Hyper-Connections stream count `HC` (`4`).
    pub hc: u32,
    /// Chunk sequence length `S` (bounds check).
    pub s: u32,
}

const _: () = assert!(std::mem::size_of::<VisionScatterParams>() == 16);

/// Uniform parameters for `qsa_qk_norm_mrope_kv_write_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaMropeParams {
    /// Base QSA attention & KV-write parameters (`52` bytes).
    pub base: QsaParams,
    /// Interleaved MRoPE T section length (`11`).
    pub mrope_t: u32,
    /// Interleaved MRoPE H section length (`11`).
    pub mrope_h: u32,
    /// Interleaved MRoPE W section length (`10`).
    pub mrope_w: u32,
}

const _: () = assert!(std::mem::size_of::<QsaMropeParams>() == 64);

/// Uniform parameters for `qsa_qk_norm_rope_offset_kv_write_native` (`clade:DES-508`).
///
/// Decouples the 1D RoPE logical position (`rope_pos_base + s`) from the physical KV write slot
/// (`base.offset + s`) so decode and post-image text chunks with `rope_delta != 0` stay bit-exact
/// without modifying existing text-only kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaRopeOffsetParams {
    /// Base QSA attention & KV-write parameters (`52` bytes).
    pub base: QsaParams,
    /// Starting 1D RoPE position (`(base.offset as i32) + rope_delta`).
    pub rope_pos_base: i32,
    /// Alignment padding to 64 bytes.
    pub _pad0: u32,
    /// Alignment padding to 64 bytes.
    pub _pad1: u32,
}

const _: () = assert!(std::mem::size_of::<QsaRopeOffsetParams>() == 64);

/// Uniform parameters for `qsa_indexer_update_blocks_mrope_native` &
/// `qsa_indexer_prep_q_mrope_native` (`clade:DES-508`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IndexerMropeParams {
    /// Base QSA sparse indexer parameters (`52` bytes).
    pub base: IndexerParams,
    /// Interleaved MRoPE T section length (`11`).
    pub mrope_t: u32,
    /// Interleaved MRoPE H section length (`11`).
    pub mrope_h: u32,
    /// Interleaved MRoPE W section length (`10`).
    pub mrope_w: u32,
}

const _: () = assert!(std::mem::size_of::<IndexerMropeParams>() == 64);

/// Uniform parameters for `qsa_indexer_update_blocks_rope_offset_native` &
/// `qsa_indexer_prep_q_rope_offset_native` (`clade:DES-508`).
///
/// Keeps post-image sparse indexer block keys and decode queries in the exact logical MRoPE
/// coordinate space (`(idx) + rope_delta`) while preserving the 3D `(T, H, W)` coordinates of a
/// trailing partial prefill block (`straddle_block`) that completes during decode.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IndexerRopeOffsetParams {
    /// Base QSA sparse indexer parameters (`52` bytes).
    pub base: IndexerParams,
    /// Interleaved MRoPE position delta (`max_pos + 1 - seq_len`).
    pub rope_delta: i32,
    /// Block index (`prev_offset / r`) whose 0th token carries a 3D prefill coordinate, or
    /// `u32::MAX` when no straddling prefill block is active.
    pub straddle_block: u32,
    /// 3D `T` coordinate of token 0 in `straddle_block`.
    pub straddle_pos_t: i32,
    /// 3D `H` coordinate of token 0 in `straddle_block`.
    pub straddle_pos_h: i32,
    /// 3D `W` coordinate of token 0 in `straddle_block`.
    pub straddle_pos_w: i32,
    /// Interleaved MRoPE H section length (`11`).
    pub mrope_h: u32,
    /// Interleaved MRoPE W section length (`10`).
    pub mrope_w: u32,
}

const _: () = assert!(std::mem::size_of::<IndexerRopeOffsetParams>() == 80);
