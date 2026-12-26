//! `#![forbid(unsafe_code)]` Native GPU DFlash2 Parallel Block Speculative Draft Model
//! (`clade:RES-236`).
//!
//! Loads a local HuggingFace / MLX SafeTensors DFlash2 checkpoint (`config.json` +
//! `model.safetensors`), uploads the 5-layer draft transformer in BF16 or on-load quantized
//! `MXFP4` / `Q4Affine` / `Q8Affine` weights into GPU memory, keeps the large predecessor /
//! successor candidate-selector codebooks file-backed via `SafetensorsRepo::read_slice_at`
//! (`pread` of only `1 + top_k <= 17` tiny rows per draft position), and shares the target
//! `Qwen4Model`'s `embed_tokens` and `lm_head`.
//!
//! All proposed tokens are non-authoritative hints verified losslessly by the target model.

use std::{
    cmp::Ordering as CmpOrdering,
    collections::BinaryHeap,
    path::Path,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::Instant,
};

use serde_json::Value;
use tensa_qwen4_backend::{
    Backend, BatchOptions, CommandList, DFlashAttnParams, DFlashConvParams, DFlashGemmParams,
    DFlashNormParams, DFlashRopeParams, DFlashSelectorParams, DFlashTopKEntry, DFlashTopKParams,
    DeviceBuffer, MxfpFormat, MxfpWeight, Placement, QuantWeight, Qwen4Kernels, SafetensorsRepo,
    SpecTreeMetaW8, SpecTreeSampleW8, quantize_mxfp4_cpu,
};

use crate::engine::{
    config::TextConfig,
    error::{EngineError, Result},
    model::LinearWeight,
    mtp::SamplingConfig,
    vocab::VocabProjectionMap,
};

/// Maximum block size supported by DFlash2 GPU kernels (`1` anchor + up to `7` drafted tokens).
pub const DFLASH2_MAX_BLOCK: usize = 8;
/// Sparse draft distribution width emitted by `dflash_selector_walk_i8` (`<= 64`, matches
/// `selector_top_k <= 16`).
pub const DFLASH2_SPARSE_M: usize = 16;
/// Maximum number of GPU Top-K tiles used by `dflash_topk_tiles_bf16`.
const DFLASH2_TOPK_TILES: u32 = 256;

/// On-load weight storage format for DFlash2 draft linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DFlash2WeightFormat {
    /// Native BF16 draft projections (exact reference precision).
    Bf16,
    /// OCP MXFP4 (`FP4 E2M1 + UE8M0` group-32 scales, Metal 4.1 hardware NAX + portable `q512`).
    #[default]
    Mxfp4,
    /// 4-bit group-64 MLX affine quantized draft projections (`qmv_or_qmm`).
    Q4Affine,
    /// 8-bit group-64 MLX affine quantized draft projections (`qmv_or_qmm`).
    Q8Affine,
}

impl DFlash2WeightFormat {
    /// Parses a user/env string (`bf16` | `mxfp4` | `q4` | `q8`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "native" => Some(Self::Bf16),
            "mxfp4" | "fp4" => Some(Self::Mxfp4),
            "q4" | "int4" | "4" | "q4-affine" => Some(Self::Q4Affine),
            "q8" | "int8" | "8" | "q8-affine" => Some(Self::Q8Affine),
            _ => None,
        }
    }

    /// Reads optional `TENSA_DFLASH2_FORMAT` override (defaults to [`Self::Mxfp4`]).
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var("TENSA_DFLASH2_FORMAT")
            .ok()
            .and_then(|s| Self::parse(&s))
            .unwrap_or(Self::Mxfp4)
    }
}

/// Parsed DFlash2 `config.json` hyperparameters validated against the target [`TextConfig`].
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    /// Hidden width (`2048` for Qwen4-35B-A3B).
    pub hidden_size: u32,
    /// Draft MLP intermediate width.
    pub intermediate_size: u32,
    /// Number of DFlash2 transformer layers (typically `5`).
    pub num_layers: u32,
    /// Query attention head count.
    pub num_attention_heads: u32,
    /// Key/value attention head count.
    pub num_key_value_heads: u32,
    /// Per-head dimension (`<= 128`).
    pub head_dim: u32,
    /// Shared target vocabulary size.
    pub vocab_size: usize,
    /// Draft block length (`2..=8`; proposes up to `block_size - 1` tokens per step).
    pub block_size: u32,
    /// Sliding-window KV length (`ring_cap = window.max(16)`).
    pub sliding_window: u32,
    /// Grouped dynamic convolution kernel width (`ks`).
    pub conv_kernel_size: u32,
    /// Channels per dynamic convolution group.
    pub conv_group_size: u32,
    /// Candidate selector bilinear codebook rank.
    pub selector_rank: u32,
    /// Candidate selector Top-K pool per position (`1..=16`).
    pub selector_top_k: u32,
    /// Mask token ID filling positions `1..block_size`.
    pub mask_token_id: u32,
    /// Whether intra-block attention is causal (`false` = bidirectional DFlash2 default).
    pub is_causal: bool,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// NeoX RoPE base theta.
    pub rope_theta: f32,
    /// Target model layer indices whose post-layer mixed hidden states feed DFlash2 `fc`.
    pub target_layer_ids: Vec<usize>,
}

impl DFlash2Config {
    /// Loads and validates `draft_dir/config.json` against `target`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] on missing/invalid fields or target mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(draft_dir: &Path, target: &TextConfig) -> Result<Self> {
        let path = draft_dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| {
            EngineError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
        })?;
        let cfg: Value = serde_json::from_str(&text)
            .map_err(|e| EngineError::InvalidConfig(format!("invalid DFlash2 config.json: {e}")))?;
        let dflash = cfg
            .get("dflash_config")
            .filter(|v| v.is_object())
            .ok_or_else(|| {
                EngineError::InvalidConfig("DFlash2 config.json missing dflash_config".to_owned())
            })?;

        let req_u32 = |v: &Value, key: &str| -> Result<u32> {
            v.get(key)
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    EngineError::InvalidConfig(format!("DFlash2 missing or invalid {key}"))
                })
        };

        let hidden_size = req_u32(&cfg, "hidden_size")?;
        let intermediate_size = req_u32(&cfg, "intermediate_size")?;
        let num_layers = req_u32(&cfg, "num_hidden_layers")?;
        let num_attention_heads = req_u32(&cfg, "num_attention_heads")?;
        let num_key_value_heads = req_u32(&cfg, "num_key_value_heads")?;
        let head_dim = req_u32(&cfg, "head_dim")?;
        let vocab_size = req_u32(&cfg, "vocab_size")? as usize;
        let block_size = dflash
            .get("block_size")
            .or_else(|| cfg.get("block_size"))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| (2..=(DFLASH2_MAX_BLOCK as u32)).contains(&n))
            .ok_or_else(|| {
                EngineError::InvalidConfig("DFlash2 block_size must be in 2..=8".to_owned())
            })?;
        let sliding_window = cfg
            .get("sliding_window")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(2048)
            .max(16);
        let conv_kernel_size = req_u32(dflash, "conv_kernel_size")?;
        let conv_group_size = req_u32(dflash, "conv_group_size")?;
        let selector_rank = req_u32(dflash, "selector_rank")?;
        let selector_top_k = req_u32(dflash, "selector_top_k")?;
        let mask_token_id = dflash
            .get("mask_token_id")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&id| (id as usize) < vocab_size)
            .ok_or_else(|| {
                EngineError::InvalidConfig("invalid DFlash2 mask_token_id".to_owned())
            })?;
        let is_causal = cfg
            .get("is_causal")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let rms_norm_eps = cfg
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_theta = cfg
            .get("rope_theta")
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0) as f32;

        let target_layer_ids: Vec<usize> = dflash
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                EngineError::InvalidConfig("DFlash2 missing target_layer_ids".to_owned())
            })?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        EngineError::InvalidConfig("invalid DFlash2 target_layer_id".to_owned())
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        if target_layer_ids.is_empty() {
            return Err(EngineError::InvalidConfig(
                "DFlash2 target_layer_ids cannot be empty".to_owned(),
            ));
        }
        if hidden_size != target.hidden_size || vocab_size != target.vocab_size as usize {
            return Err(EngineError::InvalidConfig(format!(
                "DFlash2 mismatch with target: hidden {hidden_size} vs {}, vocab {vocab_size} vs \
                 {}",
                target.hidden_size, target.vocab_size
            )));
        }
        if target_layer_ids
            .iter()
            .any(|&id| id >= target.num_hidden_layers)
        {
            return Err(EngineError::InvalidConfig(
                "DFlash2 target_layer_ids exceed target num_hidden_layers".to_owned(),
            ));
        }
        if head_dim > 128
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
            || !hidden_size.is_multiple_of(conv_group_size)
            || selector_top_k > 16
        {
            return Err(EngineError::InvalidConfig(
                "unsupported DFlash2 head/conv/selector dimensions".to_owned(),
            ));
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            block_size,
            sliding_window,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            mask_token_id,
            is_causal,
            rms_norm_eps,
            rope_theta,
            target_layer_ids,
        })
    }

    /// Concatenated target feature width (`target_layer_ids.len() * hidden_size`).
    #[must_use]
    pub fn concat_dim(&self) -> u32 {
        (self.target_layer_ids.len() as u32).saturating_mul(self.hidden_size)
    }

    /// Dynamic convolution kernel projection output rows (`2 * ks * (hidden / group)`).
    #[must_use]
    pub const fn dyn_dim(&self) -> u32 {
        2 * self.conv_kernel_size * (self.hidden_size / self.conv_group_size)
    }

    /// Maximum draft tokens proposed per step (`block_size - 1`).
    #[must_use]
    pub const fn max_drafts(&self) -> usize {
        self.block_size.saturating_sub(1) as usize
    }
}

/// Cumulative runtime telemetry for [`DFlash2Model`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DFlash2Stats {
    /// Total draft proposals executed.
    pub calls: usize,
    /// Total target feature rows ingested into DFlash2 KV rings.
    pub ingest_tokens: usize,
    /// Total draft tokens proposed across all calls.
    pub drafted_tokens: usize,
    /// Total wall time spent inside `propose` in milliseconds.
    pub total_ms: f64,
    /// Total GPU weight bytes resident for the draft transformer.
    pub weight_bytes: usize,
}

/// Draft linear weight stored in native BF16, OCP MXFP4, or affine Q4/Q8.
#[derive(Debug)]
enum DraftLinear<B: Backend> {
    Bf16 { w: B::Buffer, rows: u32, cols: u32 },
    Mxfp(MxfpWeight<B>),
    Affine(QuantWeight<B>),
}

impl<B: Backend> DraftLinear<B> {
    fn len_bytes(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.len_bytes(),
            Self::Mxfp(m) => m.total_bytes(),
            Self::Affine(q) => q.w_q.len_bytes() + q.scales.len_bytes() + q.biases.len_bytes(),
        }
    }

    fn push_buffers<'a>(&'a self, v: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Bf16 { w, .. } => v.push(w),
            Self::Mxfp(m) => {
                v.push(&m.w_q);
                v.push(&m.scales);
            }
            Self::Affine(q) => {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
        }
    }

    /// Encodes `y_bf16 [m, rows] = x_bf16 [m, cols] @ W^T` directly in BF16 (`clade:DES-474`
    /// Phase 1), eliminating all intermediate `bf16_to_f32` conversions and barriers.
    fn encode_bf16(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        match self {
            Self::Bf16 { w, rows, cols } => pipes.dflash_bf16_gemm(
                batch,
                x_bf16,
                w.view(),
                y_bf16,
                y_bf16,
                DFlashGemmParams {
                    m,
                    n: *rows,
                    k: *cols,
                    x_is_bf16: 1,
                    out_is_bf16: 2,
                    pad0: 0,
                },
            )?,
            Self::Mxfp(mx) => pipes.mxfp_matmul(batch, x_bf16, mx.as_view(), y_bf16, m)?,
            Self::Affine(q) => pipes.qmv_or_qmm(batch, x_bf16, q.as_view(), y_bf16, m)?,
        }
        Ok(())
    }
}

#[derive(Debug)]
struct DFlash2Layer<B: Backend> {
    input_norm: B::Buffer,
    post_norm: B::Buffer,
    attn_base: B::Buffer,
    attn_kproj: DraftLinear<B>,
    mlp_base: B::Buffer,
    mlp_kproj: DraftLinear<B>,
    q_proj: DraftLinear<B>,
    k_proj: DraftLinear<B>,
    v_proj: DraftLinear<B>,
    o_proj: DraftLinear<B>,
    q_norm: B::Buffer,
    k_norm: B::Buffer,
    gate_proj: DraftLinear<B>,
    up_proj: DraftLinear<B>,
    down_proj: DraftLinear<B>,
}

#[derive(Debug)]
enum CodebookStorage<B: Backend> {
    /// Symmetric per-row INT8 GPU codebook (`~2x` smaller than host BF16 RAM) enabling zero-sync
    /// GPU `dflash_selector_walk_i8` fused directly into the target verification command list.
    GpuInt8 { q: B::Buffer, scales: B::Buffer },
    /// Host RAM BF16 codebook (`TENSA_DFLASH2_CODEBOOK_RAM_BF16=1`, reference precision).
    Ram { bytes: Vec<u8>, row_bytes: usize },
    /// Disk-backed `pread` codebook (enabled via `TENSA_DFLASH2_CODEBOOK_DISK=1`).
    Disk(DiskCodebook),
}

impl<B: Backend> CodebookStorage<B> {
    fn len_bytes(&self) -> usize {
        match self {
            Self::GpuInt8 { q, scales } => q.len_bytes() + scales.len_bytes(),
            Self::Ram { .. } | Self::Disk(_) => 0,
        }
    }

    fn push_buffers<'a>(&'a self, v: &mut Vec<&'a B::Buffer>) {
        if let Self::GpuInt8 { q, scales } = self {
            v.push(q);
            v.push(scales);
        }
    }
}

#[derive(Debug)]
enum DFlash2KvRing<B: Backend> {
    /// Default RING8 symmetric INT8 KV ring + per-(pos, head) FP32 scales (50% KV bandwidth).
    Ring8 {
        kv_i8: Vec<B::Buffer>,
        scales: Vec<B::Buffer>,
    },
    /// Legacy BF16 KV ring (opt-in via `TENSA_DFLASH2_RING=bf16`).
    Bf16(Vec<B::Buffer>),
}

#[derive(Debug, Clone, Copy)]
struct DiskCodebook {
    shard_idx: usize,
    file_offset: u64,
    row_bytes: usize,
}

/// Equal-width (`W <= 8`) best-first speculative draft tree laid out main-path-first
/// (`clade:DES-476` P3, inspired by `mlx-dspark/tree.py`).
///
/// Row `0` is always the verified anchor token (`parent[0] = -1, depth[0] = 0`); rows `1..W`
/// are drafted nodes in DFS preorder with highest-probability children visited first.
#[derive(Debug, Clone)]
pub struct DraftTreeW8 {
    /// Token IDs for each row (`tokens[0] == anchor_tok`, `tokens.len() <= 8`).
    pub tokens: Vec<u32>,
    /// Parent row index per row (`parent[0] = -1`, `0 <= parent[r] < r`).
    pub parent: Vec<i32>,
    /// Depth from root (`depth[0] = 0`, `depth[r] = depth[parent[r]] + 1`).
    pub depth: Vec<u32>,
    /// Ancestor-or-self bitmask (`bit c` set iff `c` lies on root-to-`r` path).
    pub anc_mask: Vec<u32>,
    /// Cumulative path log-probability for each row (`path_logprobs[0] = 0.0`, `<= 0.0`).
    pub path_logprobs: Vec<f32>,
}

impl DraftTreeW8 {
    /// Total verify width (`1` anchor + drafted nodes, `<= 8`).
    #[must_use]
    pub fn width(&self) -> usize {
        self.tokens.len()
    }

    /// Number of drafted nodes (`width() - 1`).
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    /// Builds a linear chain [`DraftTreeW8`] from `root_tok` followed by `chain[0..k]` (`k <= 7`,
    /// `clade:DES-478` V5-P1 — used for Jump-Forward fast-forward drafts and unified
    /// grammar/penalty tree verification).
    #[must_use]
    pub fn from_chain(root_tok: u32, chain: &[u32]) -> Self {
        let take = chain.len().min(DFLASH2_MAX_BLOCK - 1);
        let width = 1 + take;
        let mut tokens = Vec::with_capacity(width);
        let mut parent = Vec::with_capacity(width);
        let mut depth = Vec::with_capacity(width);
        let mut anc_mask = Vec::with_capacity(width);
        let mut path_logprobs = Vec::with_capacity(width);
        tokens.push(root_tok);
        parent.push(-1);
        depth.push(0);
        anc_mask.push(1);
        path_logprobs.push(0.0);
        for (i, &tok) in chain.iter().take(take).enumerate() {
            let idx = i + 1;
            tokens.push(tok);
            parent.push(i as i32);
            depth.push(idx as u32);
            anc_mask.push(anc_mask[i] | (1u32 << idx));
            path_logprobs.push(0.0);
        }
        Self {
            tokens,
            parent,
            depth,
            anc_mask,
            path_logprobs,
        }
    }

    /// Compacts the tree keeping only nodes where `keep[r]` is `true` and their ancestors are kept
    /// (root `0` is always kept). Returns `(pruned_tree, old_to_new_index)` where removed nodes
    /// map to `None`.
    #[must_use]
    pub fn prune_with_keep(&self, keep: &[bool]) -> (Self, Vec<Option<usize>>) {
        let n = self.tokens.len();
        let mut old_to_new: Vec<Option<usize>> = vec![None; n];
        let mut tokens = Vec::with_capacity(n);
        let mut parent = Vec::with_capacity(n);
        let mut depth = Vec::with_capacity(n);
        let mut anc_mask = Vec::with_capacity(n);
        let mut path_logprobs = Vec::with_capacity(n);

        if n == 0 {
            return (
                Self {
                    tokens,
                    parent,
                    depth,
                    anc_mask,
                    path_logprobs,
                },
                old_to_new,
            );
        }
        old_to_new[0] = Some(0);
        tokens.push(self.tokens[0]);
        parent.push(-1);
        depth.push(0);
        anc_mask.push(1);
        path_logprobs.push(self.path_logprobs.first().copied().unwrap_or(0.0));

        for r in 1..n {
            if !keep.get(r).copied().unwrap_or(false) {
                continue;
            }
            let old_p = self.parent[r];
            let Some(new_p) = usize::try_from(old_p)
                .ok()
                .and_then(|p| old_to_new.get(p).copied().flatten())
            else {
                continue;
            };
            let new_idx = tokens.len();
            old_to_new[r] = Some(new_idx);
            tokens.push(self.tokens[r]);
            parent.push(new_p as i32);
            depth.push(depth[new_p] + 1);
            anc_mask.push(anc_mask[new_p] | (1u32 << new_idx));
            path_logprobs.push(self.path_logprobs.get(r).copied().unwrap_or(0.0));
        }

        (
            Self {
                tokens,
                parent,
                depth,
                anc_mask,
                path_logprobs,
            },
            old_to_new,
        )
    }

    /// Returns `true` when the tree is a single linear chain in row order (`parent[r] == r - 1`),
    /// allowing the caller to execute the zero-overhead chain verify path!
    #[must_use]
    pub fn is_chain(&self) -> bool {
        (1..self.tokens.len()).all(|r| self.parent[r] == (r as i32) - 1)
    }

    /// Converts tree geometry into GPU uniform metadata [`SpecTreeMetaW8`].
    #[must_use]
    pub fn to_meta(&self) -> SpecTreeMetaW8 {
        let mut meta = SpecTreeMetaW8 {
            width: self.tokens.len() as u32,
            accepted_len: 1,
            parent: [-1; 8],
            depth: [0; 8],
            anc_mask: [0; 8],
            accepted_rows: [0, 1, 2, 3, 4, 5, 6, 7],
        };
        for r in 0..self.tokens.len().min(8) {
            meta.parent[r] = self.parent[r];
            meta.depth[r] = self.depth[r];
            meta.anc_mask[r] = self.anc_mask[r];
        }
        meta
    }

    /// Converts tree parent-child structure into GPU uniform [`SpecTreeSampleW8`] for lossless
    /// stochastic multi-branch set verification (`clade:DES-477` V4-P2).
    #[must_use]
    pub fn to_sample_w8(&self, v: u32, use_vocab_map: bool, stage_salt: u32) -> SpecTreeSampleW8 {
        let width = self.tokens.len().min(8);
        let mut s = SpecTreeSampleW8 {
            width: width as u32,
            v,
            use_vocab_map: u32::from(use_vocab_map),
            stage_salt,
            child_count: [0; 8],
            child_toks: [[u32::MAX; 8]; 8],
        };
        for r in 1..width {
            let p = self.parent[r];
            if p >= 0 && (p as usize) < width {
                let pu = p as usize;
                let idx = s.child_count[pu] as usize;
                if idx < 7 {
                    s.child_toks[pu][idx] = self.tokens[r];
                    s.child_count[pu] = (idx + 1) as u32;
                }
            }
        }
        s
    }

    /// Returns a commit [`SpecTreeMetaW8`] populated with `accepted_rows` (plus whether side-branch
    /// QSA KV compaction is required).
    #[must_use]
    pub fn commit_meta(&self, accepted_rows: &[u32]) -> (SpecTreeMetaW8, bool) {
        let mut meta = self.to_meta();
        let len = accepted_rows.len().min(8);
        meta.accepted_len = len as u32;
        let mut needs_compact = false;
        for (i, &r) in accepted_rows.iter().take(len).enumerate() {
            meta.accepted_rows[i] = r;
            if r != (i as u32) {
                needs_compact = true;
            }
        }
        (meta, needs_compact)
    }

    /// Lossless greedy tree walk: starting from root `0`, follows the child matching
    /// `target_preds[cur]` until none matches; returns `(accepted_rows, bonus_tok)`.
    #[must_use]
    pub fn walk(&self, target_preds: &[u32]) -> (Vec<u32>, u32) {
        let mut cur = 0_usize;
        let mut path = Vec::with_capacity(self.tokens.len());
        path.push(0_u32);
        loop {
            let want = target_preds[cur];
            let next_child = (cur + 1..self.tokens.len())
                .find(|&c| self.parent[c] == (cur as i32) && self.tokens[c] == want);
            match next_child {
                Some(c) => {
                    path.push(c as u32);
                    cur = c;
                }
                None => return (path, want),
            }
        }
    }
}

/// Result of one DFlash2 draft proposal step: either a zero-overhead linear chain or a branching
/// equal-width `W <= 8` best-first tree.
#[derive(Debug, Clone)]
pub enum DraftProposal {
    /// Linear draft chain (`proposed[0..k]` following `anchor_tok`).
    Chain(Vec<u32>),
    /// Branching equal-width `W <= 8` best-first tree (`!tree.is_chain()`).
    Tree(DraftTreeW8),
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    score: f32,
    seq: u32,
    parent_row: usize,
    cand_idx: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.seq == other.seq
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Builds a best-first top-`n_nodes` tree over the `[slots, 16, 16]` log-probability lattice
/// (`cand_ids[slots * 16]`, `logprobs[(slot * 16 + parent_cand) * 16 + cand]`), then re-lays rows
/// in main-path-first DFS preorder so main-chain accepts commit with O(1) zero-copy KV trim!
#[must_use]
pub fn build_best_first_tree_w8(
    anchor: u32,
    cand_ids: &[u32],
    logprobs: &[f32],
    slots: usize,
    k: usize,
    n_nodes: usize,
) -> DraftTreeW8 {
    let k_lim = k.min(16);
    let cap_nodes = n_nodes.min(DFLASH2_MAX_BLOCK - 1);
    let mut raw_tokens = Vec::with_capacity(cap_nodes + 1);
    let mut raw_parent = Vec::with_capacity(cap_nodes + 1);
    let mut raw_depth = Vec::with_capacity(cap_nodes + 1);
    let mut raw_lp = Vec::with_capacity(cap_nodes + 1);

    raw_tokens.push(anchor);
    raw_parent.push(-1_i32);
    raw_depth.push(0_u32);
    raw_lp.push(0.0_f32);

    let mut heap = BinaryHeap::new();
    let mut seq = 0_u32;
    if slots > 0 {
        for (c, &lp) in logprobs.iter().enumerate().take(k_lim) {
            if lp > -1e20 {
                heap.push(HeapEntry {
                    score: lp,
                    seq,
                    parent_row: 0,
                    cand_idx: c,
                });
                seq += 1;
            }
        }
    }

    while let Some(top) = heap.pop() {
        if raw_tokens.len() > cap_nodes {
            break;
        }
        let d = (raw_depth[top.parent_row] as usize) + 1;
        let tok = cand_ids[(d - 1) * 16 + top.cand_idx];
        // Guarantee sibling token distinctness so `walk()` is unambiguous.
        let dup_sibling = (1..raw_tokens.len())
            .any(|r| raw_parent[r] == (top.parent_row as i32) && raw_tokens[r] == tok);
        if dup_sibling {
            continue;
        }
        let row = raw_tokens.len();
        raw_tokens.push(tok);
        raw_parent.push(top.parent_row as i32);
        raw_depth.push(d as u32);
        raw_lp.push(top.score);

        if d < slots {
            let row_base = (d * 16 + top.cand_idx) * 16;
            for c2 in 0..k_lim {
                let edge_lp = logprobs[row_base + c2];
                if edge_lp > -1e20 {
                    heap.push(HeapEntry {
                        score: top.score + edge_lp,
                        seq,
                        parent_row: row,
                        cand_idx: c2,
                    });
                    seq += 1;
                }
            }
        }
    }

    main_path_first_relayout(&raw_tokens, &raw_parent, &raw_lp)
}

fn main_path_first_relayout(tokens: &[u32], parent: &[i32], path_lps: &[f32]) -> DraftTreeW8 {
    let n = tokens.len();
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in 1..n {
        kids[parent[r] as usize].push(r); // already pushed in descending best-first score order!
    }
    let mut order = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    stack.push(0_usize);
    while let Some(r) = stack.pop() {
        order.push(r);
        for &ch in kids[r].iter().rev() {
            stack.push(ch);
        }
    }
    let mut new_of = vec![0_usize; n];
    for (new_r, &old_r) in order.iter().enumerate() {
        new_of[old_r] = new_r;
    }

    let mut out_tokens = Vec::with_capacity(n);
    let mut out_parent = Vec::with_capacity(n);
    let mut out_depth = Vec::with_capacity(n);
    let mut out_anc = Vec::with_capacity(n);
    let mut out_lps = Vec::with_capacity(n);
    for (new_r, &old_r) in order.iter().enumerate() {
        out_tokens.push(tokens[old_r]);
        out_lps.push(path_lps[old_r]);
        if new_r == 0 {
            out_parent.push(-1_i32);
            out_depth.push(0_u32);
            out_anc.push(1_u32);
        } else {
            let p_new = new_of[parent[old_r] as usize];
            out_parent.push(p_new as i32);
            out_depth.push(out_depth[p_new] + 1);
            out_anc.push(out_anc[p_new] | (1_u32 << new_r));
        }
    }
    DraftTreeW8 {
        tokens: out_tokens,
        parent: out_parent,
        depth: out_depth,
        anc_mask: out_anc,
        path_logprobs: out_lps,
    }
}

/// Online renewal-reward estimator (`Dinkelbach`) for DFlash2 draft verify depth (`0..=7`),
/// learning per-depth empirical target verification costs `v(j)` and acceptance calibration.
#[derive(Debug, Clone, Copy)]
pub struct DFlash2DepthModel {
    v0_ms: f32,
    v1_ms: f32,
    s_w: f32,
    s_j: f32,
    s_j2: f32,
    s_y: f32,
    s_jy: f32,
    ema_v: [f32; DFLASH2_MAX_BLOCK],
    seen_v: [f32; DFLASH2_MAX_BLOCK],
    ema_toks: f32,
    ema_ms: f32,
    last_draft_ms: f32,
    total_obs: u32,
}

impl DFlash2DepthModel {
    /// Initializes a hardware-agnostic estimator bootstrapped from the first real verify latency.
    #[must_use]
    pub fn new(format: DFlash2WeightFormat) -> Self {
        let init_draft = match format {
            DFlash2WeightFormat::Mxfp4 | DFlash2WeightFormat::Q4Affine => 1.05,
            DFlash2WeightFormat::Q8Affine => 1.25,
            DFlash2WeightFormat::Bf16 => 1.75,
        };
        Self {
            v0_ms: 8.5,
            v1_ms: 1.8,
            s_w: 0.0,
            s_j: 0.0,
            s_j2: 0.0,
            s_y: 0.0,
            s_jy: 0.0,
            ema_v: [0.0; DFLASH2_MAX_BLOCK],
            seen_v: [0.0; DFLASH2_MAX_BLOCK],
            ema_toks: 3.5,
            ema_ms: init_draft + 15.0,
            last_draft_ms: init_draft,
            total_obs: 0,
        }
    }

    #[must_use]
    fn verify_cost_ms(&self, j: usize) -> f32 {
        let lin = self.v0_ms + self.v1_ms * (j as f32);
        if j < self.ema_v.len() && self.seen_v[j] > 0.0 {
            let alpha = self.seen_v[j] / (self.seen_v[j] + 1.5);
            alpha * self.ema_v[j] + (1.0 - alpha) * lin
        } else {
            lin
        }
    }

    /// Updates target verification cost & throughput rate after a verified cycle.
    pub fn observe_verify(&mut self, verified: usize, accepted: usize, verify_ms: f32) {
        if !verify_ms.is_finite() || verify_ms <= 0.1 || verify_ms > 200.0 {
            return;
        }
        let j = verified as f32;
        if self.total_obs == 0 {
            self.v0_ms = (verify_ms * 0.72).clamp(1.0, 120.0);
            self.v1_ms = ((verify_ms - self.v0_ms) / j.max(1.0)).clamp(0.1, 20.0);
            self.ema_ms = self.last_draft_ms + verify_ms;
        }
        let lin = self.v0_ms + self.v1_ms * j;
        if self.total_obs < 4 || verify_ms <= (lin * 1.75).max(15.0) {
            let decay = 0.92_f32;
            self.s_w = self.s_w * decay + 1.0;
            self.s_j = self.s_j * decay + j;
            self.s_j2 = self.s_j2 * decay + j * j;
            self.s_y = self.s_y * decay + verify_ms;
            self.s_jy = self.s_jy * decay + j * verify_ms;
            let det = self.s_w * self.s_j2 - self.s_j * self.s_j;
            if det > 0.25 {
                let v0 = (self.s_j2 * self.s_y - self.s_j * self.s_jy) / det;
                let v1 = (self.s_w * self.s_jy - self.s_j * self.s_y) / det;
                if v0.is_finite() && v1.is_finite() {
                    self.v0_ms = v0.clamp(0.5, 120.0);
                    self.v1_ms = v1.clamp(0.02, 20.0);
                }
            }
            if verified < self.ema_v.len() {
                let prev = self.seen_v[verified];
                let w_new = prev * 0.85 + 1.0;
                self.ema_v[verified] = if prev == 0.0 {
                    verify_ms
                } else {
                    (self.ema_v[verified] * prev * 0.85 + verify_ms) / w_new
                };
                self.seen_v[verified] = w_new.min(12.0);
            }
            let toks = 1.0 + (accepted as f32);
            let round_ms = self.last_draft_ms + verify_ms;
            self.ema_toks = 0.88 * self.ema_toks + 0.12 * toks;
            self.ema_ms = 0.88 * self.ema_ms + 0.12 * round_ms;
            self.total_obs = self.total_obs.saturating_add(1);
        }
    }

    /// Selects `j in min_drafts..=probs.len()` maximizing Dinkelbach renewal reward
    /// `E[tokens(j)] - R * (draft_ms + v(j))`.
    #[must_use]
    pub fn choose_depth(
        &self,
        probs: &[f32],
        min_drafts: usize,
        sharp: f32,
        draft_ms: f32,
    ) -> usize {
        let rate = (self.ema_toks / self.ema_ms.max(0.5)).clamp(0.02, 2.5);
        let min_step = 0.25 * self.v1_ms;
        let mut best_j = min_drafts.min(probs.len());
        let mut best_val = f32::NEG_INFINITY;
        let mut cum = 1.0_f32;
        let mut expected = 1.0_f32;
        let mut cur_v = 0.0_f32;
        for j in 0..=probs.len() {
            let base = self.verify_cost_ms(j);
            cur_v = if j == 0 {
                base
            } else {
                base.max(cur_v + min_step)
            };
            if j > 0 {
                cum *= probs[j - 1].clamp(1e-6, 1.0).powf(sharp);
                expected += cum;
            }
            if j >= min_drafts {
                let val = expected - rate * (draft_ms + cur_v);
                if val > best_val {
                    best_val = val;
                    best_j = j;
                }
            }
        }
        best_j
    }

    /// Selects tree node count `n in min_drafts..=path_logprobs.len()` maximizing Dinkelbach
    /// renewal reward `E_tree[tokens(n)] - R * (draft_ms + v(n))` where each tree node `r`
    /// contributes exact acceptance probability `exp(path_logprobs[r] * sharp)` (linearity of
    /// expectation over mutually exclusive branches!).
    #[must_use]
    pub fn choose_tree_nodes(
        &self,
        path_logprobs: &[f32],
        min_drafts: usize,
        sharp: f32,
        draft_ms: f32,
    ) -> usize {
        let rate = (self.ema_toks / self.ema_ms.max(0.5)).clamp(0.02, 2.5);
        let min_step = 0.25 * self.v1_ms;
        let mut best_n = min_drafts.min(path_logprobs.len());
        let mut best_val = f32::NEG_INFINITY;
        let mut expected = 1.0_f32;
        let mut cur_v = 0.0_f32;
        for n in 0..=path_logprobs.len() {
            let base = self.verify_cost_ms(n);
            cur_v = if n == 0 {
                base
            } else {
                base.max(cur_v + min_step)
            };
            if n > 0 {
                expected += (path_logprobs[n - 1] * sharp).exp().clamp(0.0, 1.0);
            }
            if n >= min_drafts {
                let val = expected - rate * (draft_ms + cur_v);
                if val > best_val {
                    best_val = val;
                    best_n = n;
                }
            }
        }
        best_n
    }
}

/// Online adaptive controller for Batched Continuous-Batching DFlash2 (`B = 2..=8`,
/// `clade:DES-478` V5-P4).
///
/// Tracks per-batch-bucket EWMA draft acceptance and steady-state `tok/s`:
/// - Suspends Batched DFlash2 (falling back to Batched MTP / non-speculative) when acceptance stays
///   below the break-even floor (`< 0.25` for `MIN_HOLD_STEPS` consecutive steps at `B in 2..=4`,
///   or `< 0.32` at `B in 5..=8`), preventing wasted `3*B` verify bandwidth on high-entropy
///   workloads.
/// - Periodically probes DFlash2 every `PROBE_INTERVAL` steps while suspended so low-entropy phases
///   recover full speculative speedups automatically.
/// - Respects optional `TENSA_BATCHED_DFLASH2_K` override (`0` disables, `2` forces enabled).
#[derive(Debug, Clone)]
pub struct AdaptiveDFlash2Controller {
    override_k: Option<usize>,
    ewma_accept: [f32; 3],
    ewma_tps: [Option<f32>; 3],
    active: [bool; 3],
    low_streak: [usize; 3],
    suspended_steps: [usize; 3],
    probing: [bool; 3],
}

impl AdaptiveDFlash2Controller {
    const EWMA_ALPHA: f32 = 0.18;
    const MIN_HOLD_STEPS: usize = 6;
    const PROBE_INTERVAL: usize = 32;

    const fn bucket(batch_size: usize) -> usize {
        match batch_size {
            0..=1 => 0,
            2..=4 => 1,
            _ => 2,
        }
    }

    const fn breakeven_accept(bucket: usize) -> f32 {
        match bucket {
            0 => 0.18,
            1 => 0.25,
            _ => 0.32,
        }
    }

    /// Creates a new controller with optional fixed depth override (`None` = adaptive).
    #[must_use]
    pub const fn new(override_k: Option<usize>) -> Self {
        Self {
            override_k,
            ewma_accept: [0.60; 3],
            ewma_tps: [None; 3],
            active: [true; 3],
            low_streak: [0; 3],
            suspended_steps: [0; 3],
            probing: [false; 3],
        }
    }

    /// Builds a controller honoring `TENSA_BATCHED_DFLASH2_K` (`0` disables, `2` forces on).
    #[must_use]
    pub fn from_env() -> Self {
        let override_k = std::env::var("TENSA_BATCHED_DFLASH2_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        Self::new(override_k)
    }

    /// Returns the recommended batched DFlash2 depth (`0` = fall back to MTP/non-spec, `2` = use
    /// Batched DFlash2 K=2) for `batch_size`.
    pub fn choose_k(&mut self, batch_size: usize, max_k: usize) -> usize {
        let cap = max_k.min(2);
        if cap == 0 || !(2..=8).contains(&batch_size) {
            return 0;
        }
        if let Some(k) = self.override_k {
            return k.min(cap);
        }
        let b = Self::bucket(batch_size);
        if self.active[b] {
            return cap;
        }
        self.suspended_steps[b] = self.suspended_steps[b].saturating_add(1);
        if self.suspended_steps[b] >= Self::PROBE_INTERVAL {
            self.suspended_steps[b] = 0;
            self.probing[b] = true;
            return cap;
        }
        0
    }

    /// Records one completed steady-state Batched DFlash2 step.
    pub fn observe(
        &mut self,
        accepted_drafts: usize,
        total_drafted: usize,
        batch_size: usize,
        cycle_ms: f32,
    ) {
        if self.override_k.is_some() || total_drafted == 0 || batch_size < 2 {
            return;
        }
        let b = Self::bucket(batch_size);
        let rate = (accepted_drafts as f32 / total_drafted as f32).clamp(0.0, 1.0);
        let thresh = Self::breakeven_accept(b);

        if cycle_ms > 0.05 {
            let tps = (batch_size.saturating_add(accepted_drafts) as f32) * 1000.0 / cycle_ms;
            self.ewma_tps[b] = Some(match self.ewma_tps[b] {
                Some(prev) => (1.0 - Self::EWMA_ALPHA) * prev + Self::EWMA_ALPHA * tps,
                None => tps,
            });
        }

        if self.probing[b] {
            self.probing[b] = false;
            self.ewma_accept[b] = rate;
            if rate >= thresh + 0.05 {
                self.active[b] = true;
                self.low_streak[b] = 0;
            }
            return;
        }

        self.ewma_accept[b] =
            (1.0 - Self::EWMA_ALPHA) * self.ewma_accept[b] + Self::EWMA_ALPHA * rate;
        if self.ewma_accept[b] < thresh {
            self.low_streak[b] = self.low_streak[b].saturating_add(1);
            if self.low_streak[b] >= Self::MIN_HOLD_STEPS {
                self.active[b] = false;
                self.low_streak[b] = 0;
                self.suspended_steps[b] = 0;
            }
        } else {
            self.low_streak[b] = 0;
        }
    }

    /// Current EWMA draft acceptance ratio for `batch_size`'s bucket.
    #[must_use]
    pub const fn ewma_accept(&self, batch_size: usize) -> f32 {
        self.ewma_accept[Self::bucket(batch_size)]
    }

    /// Current EWMA sustained throughput (`tok/s`) for `batch_size`'s bucket, if observed.
    #[must_use]
    pub const fn ewma_tps(&self, batch_size: usize) -> Option<f32> {
        self.ewma_tps[Self::bucket(batch_size)]
    }
}

/// Reusable per-request DFlash2 KV ring buffers, scratch buffers, and adaptive depth state.
#[derive(Debug)]
pub struct DFlash2Session<B: Backend> {
    /// Per-layer sliding-window KV ring (RING8 INT8 default or BF16 via
    /// `TENSA_DFLASH2_RING=bf16`).
    kv_ring: DFlash2KvRing<B>,
    /// Reusable GPU scratch buffers for one DFlash2 step (`<= 8` tokens).
    /// All intermediate activations stay in BF16 while residual `s_h` stays in FP32.
    s_ctx_bf16: B::Buffer,
    s_h_ctx_bf16: B::Buffer,
    s_h: B::Buffer,
    s_h_bf16: B::Buffer,
    s_x_bf16: B::Buffer,
    s_dyn_bf16: B::Buffer,
    s_x_prep_bf16: B::Buffer,
    s_q_bf16: B::Buffer,
    s_pk_bf16: B::Buffer,
    s_pv_bf16: B::Buffer,
    s_attn_bf16: B::Buffer,
    s_branch_bf16: B::Buffer,
    s_gate_bf16: B::Buffer,
    s_up_bf16: B::Buffer,
    s_mlp_bf16: B::Buffer,
    s_norm_bf16: B::Buffer,
    s_proj_bf16: B::Buffer,
    s_logits_bf16: B::Buffer,
    s_tail_logits_bf16: B::Buffer,
    s_topk_tiles: B::Buffer,
    s_topk_out: B::Buffer,
    /// Single-sync GPU selector outputs (`out_verify_ids` scratch for standalone `propose`,
    /// `draft_ids`, sparse `q` distribution `draft_dist[drafts * DFLASH2_SPARSE_M]`, and `probs`).
    s_verify_ids: B::Buffer,
    pub(crate) s_draft_ids: B::Buffer,
    pub(crate) s_draft_dist: B::Buffer,
    pub(crate) s_probs: B::Buffer,
    /// Full selector lattice outputs (`cand_ids[8 * 16]` + `logprobs[8 * 16 * 16]`) for best-first
    /// equal-width `W <= 8` draft trees (`clade:DES-476` P3).
    s_lattice_ids: B::Buffer,
    s_lattice_lps: B::Buffer,
    /// Pre-filled reusable host staging buffers (`rows 1..8` pre-populated with `mask_embedding`)
    /// eliminating per-cycle 96 KiB allocations & BF16 conversions (`clade:DES-477` V4-P2).
    host_h_f32: Vec<f32>,
    host_h_bf16: Vec<u16>,
    host_cand_ids: Vec<u32>,
    host_logprobs: Vec<f32>,
    /// Number of target context tokens already ingested into `kv_ring`.
    fed: usize,
    /// Pending captured target feature rows (`[n_pending * concat_dim]` raw BF16 bits).
    pending: Vec<u16>,
    concat_dim: usize,
    window: usize,
    /// Adaptive BPE vocabulary subset tracker.
    seen_max_regular: u32,
    tail_start: u32,
    /// Online renewal-reward depth estimator.
    pub depth_model: DFlash2DepthModel,
    sharp: f32,
    est_draft_ms: f32,
    ema_chosen: f32,
    full_accept_streak: u8,
    last_probs: [f32; DFLASH2_MAX_BLOCK],
    last_tree_lps: [f32; DFLASH2_MAX_BLOCK],
    last_was_tree: bool,
    last_proposed: usize,
}

impl<B: Backend> DFlash2Session<B> {
    /// Resets session state for a fresh request while reusing all allocated GPU buffers.
    pub fn reset(&mut self) {
        self.fed = 0;
        self.pending.clear();
        self.seen_max_regular = 0;
        self.full_accept_streak = 0;
        self.last_proposed = 0;
    }

    /// Number of target tokens already ingested plus buffered pending rows.
    #[must_use]
    pub fn fed_and_pending(&self) -> usize {
        self.fed + self.pending.len() / self.concat_dim.max(1)
    }

    /// Appends committed target captured feature rows (`[rows * concat_dim]` raw BF16 bits).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `flat_bf16.len()` is not a multiple of
    /// `concat_dim`.
    pub fn push_captured_bf16(&mut self, flat_bf16: &[u16]) -> Result<()> {
        if self.concat_dim == 0 || !flat_bf16.len().is_multiple_of(self.concat_dim) {
            return Err(EngineError::InvalidInput(format!(
                "DFlash2 captured bf16 len {} not divisible by concat_dim {}",
                flat_bf16.len(),
                self.concat_dim
            )));
        }
        self.pending.extend_from_slice(flat_bf16);
        let keep_ctx = self.window.saturating_sub(1);
        let pending_rows = self.pending.len() / self.concat_dim;
        if pending_rows > keep_ctx {
            let drop_rows = pending_rows - keep_ctx;
            self.pending.drain(..drop_rows * self.concat_dim);
            self.fed += drop_rows;
        }
        Ok(())
    }

    /// Appends committed target captured feature rows (`[rows * concat_dim]` FP32), converting
    /// to BF16 bits on ingest.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `flat_rows.len()` is not a multiple of
    /// `concat_dim`.
    pub fn push_captured_flat(&mut self, flat_rows: &[f32]) -> Result<()> {
        let bf16_bits: Vec<u16> = flat_rows.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        self.push_captured_bf16(&bf16_bits)
    }

    /// Advances the logical position counter for prompt prefix tokens dropped outside DFlash2's
    /// sliding window during long-context prefill.
    pub fn skip_context(&mut self, rows: usize) {
        self.fed += rows;
    }

    /// Observes prompt tokens using the 92nd-percentile regular token ID so an isolated chat
    /// template marker does not widen the BPE prefix tier on Latin/code prompts, while non-Latin
    /// prompts widen immediately.
    pub fn observe_prompt_tokens(&mut self, tokens: &[u32]) {
        let mut regs: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&id| id < self.tail_start)
            .collect();
        if regs.is_empty() {
            return;
        }
        regs.sort_unstable();
        let idx = (regs.len().saturating_sub(1) * 92) / 100;
        let p92 = regs[idx];
        if p92 > self.seen_max_regular {
            self.seen_max_regular = p92;
        }
    }

    /// Updates observed token IDs for lossless self-adapting BPE vocabulary subsetting.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            if tok < self.tail_start && tok > self.seen_max_regular {
                self.seen_max_regular = tok;
            }
        }
    }

    /// Feeds target verification telemetry into the online depth model & sharpness calibrator.
    pub fn observe_verify(&mut self, verified: usize, accepted: usize, verify_ms: f32) {
        self.depth_model
            .observe_verify(verified, accepted, verify_ms);
        let m = verified.min(self.last_proposed).min(DFLASH2_MAX_BLOCK);
        if m == 0 {
            return;
        }
        // Online cumulative acceptance sharpness calibration (matching Dinkelbach E[accepted]
        // for both chains and branching trees!).
        let mut pred = 0.0_f32;
        if self.last_was_tree {
            for &lp in &self.last_tree_lps[..m] {
                pred += (lp * self.sharp).exp().clamp(0.0, 1.0);
            }
        } else {
            let mut cum = 1.0_f32;
            for &p in &self.last_probs[..m] {
                cum *= p.clamp(1e-6, 1.0).powf(self.sharp);
                pred += cum;
            }
        }
        let err = (pred - (accepted as f32)) / ((m as f32) + 1.0);
        self.sharp = (self.sharp * (0.35 * err).exp()).clamp(0.5, 2.5);
        if verified > 0 && accepted == verified {
            self.ema_chosen = self.ema_chosen.max((verified + 2) as f32);
            self.full_accept_streak = 2;
        }
    }
}

/// Shared, immutable DFlash2 draft model loaded on GPU backend `B`.
#[derive(Debug)]
pub struct DFlash2Model<B: Backend> {
    config: DFlash2Config,
    format: DFlash2WeightFormat,
    repo: SafetensorsRepo,
    fc: DraftLinear<B>,
    hidden_norm: B::Buffer,
    final_norm: B::Buffer,
    selector_proj: DraftLinear<B>,
    layers: Vec<DFlash2Layer<B>>,
    pred_cb: CodebookStorage<B>,
    succ_cb: CodebookStorage<B>,
    mask_embedding: Vec<f32>,
    mask_embedding_bf16: Vec<u16>,
    use_selector: bool,
    use_tree: bool,
    use_stoch_tree: bool,
    use_ring8: bool,
    vocab_subset: bool,
    throughput_sizing: bool,
    weight_bytes: usize,
    calls: AtomicUsize,
    ingest_tokens: AtomicUsize,
    drafted_tokens: AtomicUsize,
    total_us: AtomicU64,
    _residency: Option<B::Residency>,
}

impl<B: Backend> DFlash2Model<B> {
    /// Loads a local DFlash2 checkpoint (`config.json` + `model.safetensors`), validating it
    /// against `target_cfg` and using `mask_embedding` extracted from the target's `embed_tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files, shape mismatch, or GPU allocation failure.
    pub fn load(
        ctx: &B,
        draft_dir: &Path,
        target_cfg: &TextConfig,
        mask_embedding: Vec<f32>,
        format: DFlash2WeightFormat,
    ) -> Result<Self> {
        let config = DFlash2Config::from_dir(draft_dir, target_cfg)?;
        if mask_embedding.len() != config.hidden_size as usize {
            return Err(EngineError::InvalidConfig(format!(
                "DFlash2 mask_embedding len {} != hidden_size {}",
                mask_embedding.len(),
                config.hidden_size
            )));
        }
        let repo = SafetensorsRepo::open(draft_dir)?;
        let h = config.hidden_size as usize;
        let inter = config.intermediate_size as usize;
        let q_dim = (config.num_attention_heads * config.head_dim) as usize;
        let kv_dim = (config.num_key_value_heads * config.head_dim) as usize;
        let concat_dim = config.concat_dim() as usize;
        let dyn_dim = config.dyn_dim() as usize;
        let rank = config.selector_rank as usize;

        let resolve_name = |name: &str| -> Result<String> {
            if repo.meta(name).is_some() {
                Ok(name.to_owned())
            } else {
                let prefixed = format!("model.{name}");
                if repo.meta(&prefixed).is_some() {
                    Ok(prefixed)
                } else {
                    Err(EngineError::InvalidConfig(format!(
                        "DFlash2 missing tensor '{name}'"
                    )))
                }
            }
        };

        let load_bf16_vec = |name: &str, expected: &[usize]| -> Result<Vec<u8>> {
            let key = resolve_name(name)?;
            let (meta, bytes) = repo.read_vec(&key)?;
            if meta.dtype_str() != "BF16" {
                return Err(EngineError::InvalidConfig(format!(
                    "DFlash2 tensor '{key}' must be BF16, got {}",
                    meta.dtype_str()
                )));
            }
            if meta.shape != expected {
                return Err(EngineError::InvalidConfig(format!(
                    "DFlash2 tensor '{key}' shape {:?} != expected {expected:?}",
                    meta.shape
                )));
            }
            Ok(bytes)
        };

        let load_bf16_buf = |name: &str, expected: &[usize]| -> Result<B::Buffer> {
            let bytes = load_bf16_vec(name, expected)?;
            Ok(ctx.buffer_from_slice(&bytes)?)
        };

        let load_linear = |name: &str, rows: usize, cols: usize| -> Result<DraftLinear<B>> {
            let bytes = load_bf16_vec(name, &[rows, cols])?;
            build_draft_linear(ctx, &bytes, rows, cols, format)
        };

        let codebook_disk_only = std::env::var("TENSA_DFLASH2_CODEBOOK_DISK")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let codebook_ram_bf16 = std::env::var("TENSA_DFLASH2_CODEBOOK_RAM_BF16")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let load_codebook = |name: &str| -> Result<CodebookStorage<B>> {
            let key = resolve_name(name)?;
            let meta = repo.meta(&key).ok_or_else(|| {
                EngineError::InvalidConfig(format!("DFlash2 missing codebook '{key}'"))
            })?;
            if meta.dtype_str() != "BF16" || meta.shape != [config.vocab_size, rank] {
                return Err(EngineError::InvalidConfig(format!(
                    "DFlash2 codebook '{key}' shape {:?} / dtype {} mismatch",
                    meta.shape,
                    meta.dtype_str()
                )));
            }
            let row_bytes = rank * 2;
            if codebook_disk_only {
                Ok(CodebookStorage::Disk(DiskCodebook {
                    shard_idx: meta.shard_idx,
                    file_offset: meta.file_offset as u64,
                    row_bytes,
                }))
            } else {
                let (_, bytes) = repo.read_vec(&key)?;
                if codebook_ram_bf16 {
                    Ok(CodebookStorage::Ram { bytes, row_bytes })
                } else {
                    let (q, scales) =
                        quantize_codebook_sym_i8(ctx, &bytes, config.vocab_size, rank)?;
                    Ok(CodebookStorage::GpuInt8 { q, scales })
                }
            }
        };

        let pred_cb = load_codebook("candidate_selector.predecessor_codebook")?;
        let succ_cb = load_codebook("candidate_selector.successor_codebook")?;

        let fc = load_linear("fc.weight", h, concat_dim)?;
        let hidden_norm = load_bf16_buf("hidden_norm.weight", &[h])?;
        let final_norm = load_bf16_buf("norm.weight", &[h])?;
        let selector_proj = load_linear("candidate_selector.hidden_projection.weight", rank, h)?;

        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for l in 0..config.num_layers as usize {
            let p = |s: &str| format!("layers.{l}.{s}");
            layers.push(DFlash2Layer {
                input_norm: load_bf16_buf(&p("input_layernorm.weight"), &[h])?,
                post_norm: load_bf16_buf(&p("post_attention_layernorm.weight"), &[h])?,
                attn_base: load_bf16_buf(
                    &p("attention_conv.base_kernel"),
                    &[2, config.conv_kernel_size as usize, h],
                )?,
                attn_kproj: load_linear(&p("attention_conv.kernel_projection.weight"), dyn_dim, h)?,
                mlp_base: load_bf16_buf(
                    &p("mlp_conv.base_kernel"),
                    &[2, config.conv_kernel_size as usize, h],
                )?,
                mlp_kproj: load_linear(&p("mlp_conv.kernel_projection.weight"), dyn_dim, h)?,
                q_proj: load_linear(&p("self_attn.q_proj.weight"), q_dim, h)?,
                k_proj: load_linear(&p("self_attn.k_proj.weight"), kv_dim, h)?,
                v_proj: load_linear(&p("self_attn.v_proj.weight"), kv_dim, h)?,
                o_proj: load_linear(&p("self_attn.o_proj.weight"), h, q_dim)?,
                q_norm: load_bf16_buf(&p("self_attn.q_norm.weight"), &[config.head_dim as usize])?,
                k_norm: load_bf16_buf(&p("self_attn.k_norm.weight"), &[config.head_dim as usize])?,
                gate_proj: load_linear(&p("mlp.gate_proj.weight"), inter, h)?,
                up_proj: load_linear(&p("mlp.up_proj.weight"), inter, h)?,
                down_proj: load_linear(&p("mlp.down_proj.weight"), h, inter)?,
            });
        }

        let mut weight_bytes = fc.len_bytes()
            + hidden_norm.len_bytes()
            + final_norm.len_bytes()
            + selector_proj.len_bytes()
            + pred_cb.len_bytes()
            + succ_cb.len_bytes();
        let mut res_bufs: Vec<&B::Buffer> = Vec::with_capacity(20 + layers.len() * 24);
        fc.push_buffers(&mut res_bufs);
        res_bufs.push(&hidden_norm);
        res_bufs.push(&final_norm);
        selector_proj.push_buffers(&mut res_bufs);
        pred_cb.push_buffers(&mut res_bufs);
        succ_cb.push_buffers(&mut res_bufs);
        for l in &layers {
            weight_bytes += l.input_norm.len_bytes()
                + l.post_norm.len_bytes()
                + l.attn_base.len_bytes()
                + l.attn_kproj.len_bytes()
                + l.mlp_base.len_bytes()
                + l.mlp_kproj.len_bytes()
                + l.q_proj.len_bytes()
                + l.k_proj.len_bytes()
                + l.v_proj.len_bytes()
                + l.o_proj.len_bytes()
                + l.q_norm.len_bytes()
                + l.k_norm.len_bytes()
                + l.gate_proj.len_bytes()
                + l.up_proj.len_bytes()
                + l.down_proj.len_bytes();
            res_bufs.push(&l.input_norm);
            res_bufs.push(&l.post_norm);
            res_bufs.push(&l.attn_base);
            l.attn_kproj.push_buffers(&mut res_bufs);
            res_bufs.push(&l.mlp_base);
            l.mlp_kproj.push_buffers(&mut res_bufs);
            l.q_proj.push_buffers(&mut res_bufs);
            l.k_proj.push_buffers(&mut res_bufs);
            l.v_proj.push_buffers(&mut res_bufs);
            l.o_proj.push_buffers(&mut res_bufs);
            res_bufs.push(&l.q_norm);
            res_bufs.push(&l.k_norm);
            l.gate_proj.push_buffers(&mut res_bufs);
            l.up_proj.push_buffers(&mut res_bufs);
            l.down_proj.push_buffers(&mut res_bufs);
        }
        let residency = ctx.wire_buffers(&res_bufs).ok();

        let use_ring8 = !std::env::var("TENSA_DFLASH2_RING")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("bf16"));

        tracing::info!(
            dir = %draft_dir.display(),
            format = ?format,
            layers = config.num_layers,
            block_size = config.block_size,
            is_causal = config.is_causal,
            ring8 = use_ring8,
            gpu_selector = matches!(
                (&pred_cb, &succ_cb),
                (CodebookStorage::GpuInt8 { .. }, CodebookStorage::GpuInt8 { .. })
            ),
            captures = ?config.target_layer_ids,
            weight_mib = weight_bytes / (1024 * 1024),
            "loaded native GPU DFlash2 speculative draft model"
        );

        let throughput_sizing = !std::env::var("TENSA_DFLASH2_FULL_BLOCK")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let use_tree = !std::env::var("TENSA_DFLASH2_TREE")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        let use_stoch_tree = use_tree
            && !std::env::var("TENSA_DFLASH2_STOCH_TREE")
                .ok()
                .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        let mask_embedding_bf16: Vec<u16> = mask_embedding
            .iter()
            .map(|&v| f32_to_bf16_bits(v))
            .collect();

        Ok(Self {
            config,
            format,
            repo,
            fc,
            hidden_norm,
            final_norm,
            selector_proj,
            layers,
            pred_cb,
            succ_cb,
            mask_embedding,
            mask_embedding_bf16,
            use_selector: true,
            use_tree,
            use_stoch_tree,
            use_ring8,
            vocab_subset: true,
            throughput_sizing,
            weight_bytes,
            calls: AtomicUsize::new(0),
            ingest_tokens: AtomicUsize::new(0),
            drafted_tokens: AtomicUsize::new(0),
            total_us: AtomicU64::new(0),
            _residency: residency,
        })
    }

    /// Returns parsed DFlash2 config.
    #[must_use]
    pub const fn config(&self) -> &DFlash2Config {
        &self.config
    }

    /// Target model layer indices whose post-layer mixed hidden states feed DFlash2.
    #[must_use]
    pub fn target_layer_ids(&self) -> &[usize] {
        &self.config.target_layer_ids
    }

    /// Maximum tokens drafted per step (`block_size - 1`).
    #[must_use]
    pub const fn max_drafts(&self) -> usize {
        self.config.max_drafts()
    }

    /// Backbone sequence width for the 5 DFlash2 layers. Bidirectional models (`!is_causal`)
    /// MUST run the full `block_size` so right-side `<|MASK|>` positions remain visible during
    /// self-attention; causal models run exact `1 + drafts`.
    #[must_use]
    pub const fn backbone_len(&self, drafts: usize) -> u32 {
        if self.config.is_causal {
            (1 + drafts) as u32
        } else {
            self.config.block_size
        }
    }

    /// Whether GPU INT8 codebooks are loaded for GPU `dflash_selector_walk_i8` + lossless
    /// Leviathan rejection sampling.
    #[must_use]
    pub const fn has_gpu_selector(&self) -> bool {
        matches!(
            (&self.pred_cb, &self.succ_cb),
            (
                CodebookStorage::GpuInt8 { .. },
                CodebookStorage::GpuInt8 { .. }
            )
        )
    }

    /// Whether lossless stochastic `W <= 8` best-first tree verification is enabled
    /// (`clade:DES-477` V4-P2; opt-out via `TENSA_DFLASH2_STOCH_TREE=0`).
    #[must_use]
    pub const fn use_stoch_tree(&self) -> bool {
        self.use_stoch_tree && self.has_gpu_selector()
    }

    /// Cumulative telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> DFlash2Stats {
        DFlash2Stats {
            calls: self.calls.load(Ordering::Relaxed),
            ingest_tokens: self.ingest_tokens.load(Ordering::Relaxed),
            drafted_tokens: self.drafted_tokens.load(Ordering::Relaxed),
            total_ms: (self.total_us.load(Ordering::Relaxed) as f64) * 1e-3,
            weight_bytes: self.weight_bytes,
        }
    }

    /// Allocates an isolated per-request [`DFlash2Session`] with sliding-window KV ring buffers.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on GPU buffer allocation failure.
    pub fn new_session(&self, ctx: &B, active_vocab: u32) -> Result<DFlash2Session<B>> {
        let c = &self.config;
        let max_m = DFLASH2_MAX_BLOCK;
        let h = c.hidden_size as usize;
        let inter = c.intermediate_size as usize;
        let q_dim = (c.num_attention_heads * c.head_dim) as usize;
        let kv_dim = (c.num_key_value_heads * c.head_dim) as usize;
        let concat_dim = c.concat_dim() as usize;
        let dyn_dim = c.dyn_dim() as usize;
        let rank = c.selector_rank as usize;
        let ring_cap = c.sliding_window as usize;
        let kv_ring = if self.use_ring8 {
            let kv_bytes = 2 * ring_cap * kv_dim;
            let sc_bytes = 2 * ring_cap * (c.num_key_value_heads as usize) * 4;
            let mut kv_i8 = Vec::with_capacity(c.num_layers as usize);
            let mut scales = Vec::with_capacity(c.num_layers as usize);
            for _ in 0..c.num_layers {
                kv_i8.push(ctx.alloc_zeroed_buffer(kv_bytes, Placement::Device)?);
                scales.push(ctx.alloc_zeroed_buffer(sc_bytes, Placement::Device)?);
            }
            DFlash2KvRing::Ring8 { kv_i8, scales }
        } else {
            let kv_bytes = 2 * ring_cap * kv_dim * 2;
            let mut kv_rings = Vec::with_capacity(c.num_layers as usize);
            for _ in 0..c.num_layers {
                kv_rings.push(ctx.alloc_zeroed_buffer(kv_bytes, Placement::Device)?);
            }
            DFlash2KvRing::Bf16(kv_rings)
        };

        let alloc = |n: usize, elem_bytes: usize, pl: Placement| -> Result<B::Buffer> {
            Ok(ctx.alloc_zeroed_buffer((n * elem_bytes).max(16), pl)?)
        };

        let tail_start = if (active_vocab as usize) >= 163_840 {
            (active_vocab - 512) & !63
        } else {
            active_vocab
        };
        let depth_model = DFlash2DepthModel::new(self.format);
        let tail_len = (active_vocab.saturating_sub(tail_start) as usize).max(16);
        let mut host_h_f32 = vec![0.0_f32; max_m * h];
        let mut host_h_bf16 = vec![0_u16; max_m * h];
        for r in 1..max_m {
            host_h_f32[r * h..(r + 1) * h].copy_from_slice(&self.mask_embedding);
            host_h_bf16[r * h..(r + 1) * h].copy_from_slice(&self.mask_embedding_bf16);
        }

        Ok(DFlash2Session {
            kv_ring,
            s_ctx_bf16: alloc(max_m * concat_dim, 2, Placement::Host)?,
            s_h_ctx_bf16: alloc(max_m * h, 2, Placement::Device)?,
            s_h: alloc(max_m * h, 4, Placement::Host)?,
            s_h_bf16: alloc(max_m * h, 2, Placement::Host)?,
            s_x_bf16: alloc(max_m * h, 2, Placement::Device)?,
            s_dyn_bf16: alloc(max_m * dyn_dim, 2, Placement::Device)?,
            s_x_prep_bf16: alloc(max_m * h, 2, Placement::Device)?,
            s_q_bf16: alloc(max_m * q_dim, 2, Placement::Device)?,
            s_pk_bf16: alloc(max_m * kv_dim, 2, Placement::Device)?,
            s_pv_bf16: alloc(max_m * kv_dim, 2, Placement::Device)?,
            s_attn_bf16: alloc(max_m * q_dim, 2, Placement::Device)?,
            s_branch_bf16: alloc(max_m * h, 2, Placement::Device)?,
            s_gate_bf16: alloc(max_m * inter, 2, Placement::Device)?,
            s_up_bf16: alloc(max_m * inter, 2, Placement::Device)?,
            s_mlp_bf16: alloc(max_m * inter, 2, Placement::Device)?,
            s_norm_bf16: alloc(max_m * h, 2, Placement::Device)?,
            s_proj_bf16: alloc(max_m * rank, 2, Placement::Host)?,
            s_logits_bf16: alloc(max_m * (active_vocab as usize), 2, Placement::Device)?,
            s_tail_logits_bf16: alloc(max_m * tail_len, 2, Placement::Device)?,
            s_topk_tiles: alloc(
                max_m * (DFLASH2_TOPK_TILES as usize) * 16,
                8,
                Placement::Device,
            )?,
            s_topk_out: alloc(max_m * 16, 8, Placement::Host)?,
            s_verify_ids: alloc(max_m, 4, Placement::Host)?,
            s_draft_ids: alloc(max_m, 4, Placement::Host)?,
            s_draft_dist: alloc(max_m * DFLASH2_SPARSE_M, 8, Placement::Host)?,
            s_probs: alloc(max_m, 4, Placement::Host)?,
            s_lattice_ids: alloc(max_m * 16, 4, Placement::Host)?,
            s_lattice_lps: alloc(max_m * 16 * 16, 4, Placement::Host)?,
            host_h_f32,
            host_h_bf16,
            host_cand_ids: vec![0_u32; max_m * 16],
            host_logprobs: vec![-1e30_f32; max_m * 16 * 16],
            fed: 0,
            pending: Vec::new(),
            concat_dim,
            window: ring_cap,
            seen_max_regular: 0,
            tail_start,
            est_draft_ms: depth_model.last_draft_ms,
            depth_model,
            sharp: 1.0,
            ema_chosen: c.max_drafts() as f32,
            full_accept_streak: 0,
            last_probs: [0.0; DFLASH2_MAX_BLOCK],
            last_tree_lps: [0.0; DFLASH2_MAX_BLOCK],
            last_was_tree: false,
            last_proposed: 0,
        })
    }

    fn encode_ctx_ingest_slice(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        sess: &DFlash2Session<B>,
        ctx_bf16_view: B::View<'_>,
        ctx_base: u32,
        chunk: u32,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;

        self.fc
            .encode_bf16(pipes, batch, ctx_bf16_view, sess.s_h_ctx_bf16.view(), chunk)?;
        batch.barrier()?;
        pipes.dflash_rms_norm_bf16(
            batch,
            sess.s_h_ctx_bf16.view(),
            self.hidden_norm.view(),
            sess.s_h_ctx_bf16.view(),
            DFlashNormParams {
                m: chunk,
                dim: h,
                out_bf16: 1,
                eps: c.rms_norm_eps,
            },
        )?;
        batch.barrier()?;

        for (li, layer) in self.layers.iter().enumerate() {
            layer.k_proj.encode_bf16(
                pipes,
                batch,
                sess.s_h_ctx_bf16.view(),
                sess.s_pk_bf16.view(),
                chunk,
            )?;
            layer.v_proj.encode_bf16(
                pipes,
                batch,
                sess.s_h_ctx_bf16.view(),
                sess.s_pv_bf16.view(),
                chunk,
            )?;
            batch.barrier()?;
            let rope_p = DFlashRopeParams {
                count: chunk,
                nq: c.num_attention_heads,
                nk: c.num_key_value_heads,
                hd: c.head_dim,
                ring_cap: c.sliding_window,
                pos_base: ctx_base,
                eps: c.rms_norm_eps,
                theta: c.rope_theta,
            };
            match &sess.kv_ring {
                DFlash2KvRing::Ring8 { kv_i8, scales } => pipes.dflash_ctx_kv_write_i8(
                    batch,
                    sess.s_pk_bf16.view(),
                    sess.s_pv_bf16.view(),
                    layer.k_norm.view(),
                    kv_i8[li].view(),
                    scales[li].view(),
                    rope_p,
                )?,
                DFlash2KvRing::Bf16(rings) => pipes.dflash_ctx_kv_write_bf16(
                    batch,
                    sess.s_pk_bf16.view(),
                    sess.s_pv_bf16.view(),
                    layer.k_norm.view(),
                    rings[li].view(),
                    rope_p,
                )?,
            }
            batch.barrier()?;
        }
        Ok(())
    }

    /// Flushes all buffered prefill context rows into `sess.kv_rings` in ONE single GPU command
    /// buffer (avoiding `ceil(window / 8)` synchronous round-trips during the first decode step).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or execution errors.
    pub(crate) fn flush_prefill_context(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        sess: &mut DFlash2Session<B>,
    ) -> Result<()> {
        self.ingest_pending_up_to(ctx, pipes, sess, 0)
    }

    /// Ingests all buffered pending target context rows into `sess.kv_rings`, leaving up to
    /// `leave_tail` rows to be fused into the next `propose` command list. Batches all chunks into
    /// ONE GPU command buffer submission.
    fn ingest_pending_up_to(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        sess: &mut DFlash2Session<B>,
        leave_tail: usize,
    ) -> Result<()> {
        let concat_dim = sess.concat_dim;
        let pending_rows = sess.pending.len() / concat_dim;
        let keep_ctx = sess.window.saturating_sub(1);
        if pending_rows > keep_ctx {
            let drop_rows = pending_rows - keep_ctx;
            sess.pending.drain(..drop_rows * concat_dim);
            sess.fed += drop_rows;
        }
        let avail = sess.pending.len() / concat_dim;
        if avail <= leave_tail {
            return Ok(());
        }
        let to_ingest = avail - leave_tail;
        let row_bytes = concat_dim * 2;
        let bulk_buf = ctx.buffer_from_slice(&sess.pending[..to_ingest * concat_dim])?;
        let mut batch = ctx.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })?;
        let mut done = 0_usize;
        while done < to_ingest {
            let chunk = (to_ingest - done).min(DFLASH2_MAX_BLOCK);
            let chunk_view = bulk_buf.slice(done * row_bytes, chunk * row_bytes)?;
            self.encode_ctx_ingest_slice(
                pipes,
                &mut batch,
                sess,
                chunk_view,
                (sess.fed + done) as u32,
                chunk as u32,
            )?;
            done += chunk;
        }
        batch.commit_and_wait()?;
        sess.pending.drain(..to_ingest * concat_dim);
        sess.fed += to_ingest;
        self.ingest_tokens.fetch_add(to_ingest, Ordering::Relaxed);
        Ok(())
    }

    /// Shared DRY encoder for `[optional tail ctx ingest -> 5-layer DFlash2 backbone at
    /// `backbone_len` -> `selector_proj` + `lm_head` + `topk` on `drafts` rows -> optional GPU
    /// `dflash_selector_walk_i8`]`.
    #[allow(clippy::too_many_arguments)]
    fn encode_draft_graph(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        sess: &DFlash2Session<B>,
        anchor_tok: u32,
        tail_rows: usize,
        drafts: usize,
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        head_prefix: u32,
        head_tail_start: u32,
        out_verify_ids: Option<B::View<'_>>,
        emit_lattice: bool,
        sampling: SamplingConfig,
        selector_seed: u32,
    ) -> Result<()> {
        let c = &self.config;
        let block_len = self.backbone_len(drafts);
        let active_vocab = lm_head.out_dim();

        if tail_rows > 0 {
            self.encode_ctx_ingest_slice(
                pipes,
                batch,
                sess,
                sess.s_ctx_bf16.view(),
                sess.fed as u32,
                tail_rows as u32,
            )?;
        }
        let total_ctx = (sess.fed + tail_rows) as u32;

        // Layer 0 input RMSNorm (BF16 in -> BF16 out, FP32 reduction)
        pipes.dflash_rms_norm_bf16(
            batch,
            sess.s_h_bf16.view(),
            self.layers[0].input_norm.view(),
            sess.s_x_bf16.view(),
            DFlashNormParams {
                m: block_len,
                dim: c.hidden_size,
                out_bf16: 1,
                eps: c.rms_norm_eps,
            },
        )?;
        batch.barrier()?;

        // All 5 DFlash2 Transformer layers in ONE zero-conversion BF16 command list!
        for (li, layer) in self.layers.iter().enumerate() {
            layer.attn_kproj.encode_bf16(
                pipes,
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;
            pipes.dflash_conv_prepare_bf16(
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.attn_base.view(),
                sess.s_x_prep_bf16.view(),
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 0,
                    skip_first: 0,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;

            // Concurrent Q / K / V projections -> single barrier
            layer.q_proj.encode_bf16(
                pipes,
                batch,
                sess.s_x_prep_bf16.view(),
                sess.s_q_bf16.view(),
                block_len,
            )?;
            layer.k_proj.encode_bf16(
                pipes,
                batch,
                sess.s_x_prep_bf16.view(),
                sess.s_pk_bf16.view(),
                block_len,
            )?;
            layer.v_proj.encode_bf16(
                pipes,
                batch,
                sess.s_x_prep_bf16.view(),
                sess.s_pv_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;

            let attn_p = DFlashAttnParams {
                block_len,
                nq: c.num_attention_heads,
                nk: c.num_key_value_heads,
                hd: c.head_dim,
                ring_cap: c.sliding_window,
                window: c.sliding_window,
                total_ctx,
                causal: u32::from(c.is_causal),
                out_bf16: 1,
                eps: c.rms_norm_eps,
                theta: c.rope_theta,
                pad0: 0,
            };
            match &sess.kv_ring {
                DFlash2KvRing::Ring8 { kv_i8, scales } => pipes.dflash_attn_gqa_i8(
                    batch,
                    sess.s_q_bf16.view(),
                    kv_i8[li].view(),
                    scales[li].view(),
                    sess.s_pk_bf16.view(),
                    sess.s_pv_bf16.view(),
                    sess.s_attn_bf16.view(),
                    layer.q_norm.view(),
                    layer.k_norm.view(),
                    attn_p,
                )?,
                DFlash2KvRing::Bf16(rings) => pipes.dflash_attn_gqa_bf16(
                    batch,
                    sess.s_q_bf16.view(),
                    rings[li].view(),
                    sess.s_pk_bf16.view(),
                    sess.s_pv_bf16.view(),
                    sess.s_attn_bf16.view(),
                    layer.q_norm.view(),
                    layer.k_norm.view(),
                    attn_p,
                )?,
            }
            batch.barrier()?;

            layer.o_proj.encode_bf16(
                pipes,
                batch,
                sess.s_attn_bf16.view(),
                sess.s_branch_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;
            pipes.dflash_conv_res_norm_bf16(
                batch,
                sess.s_branch_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.attn_base.view(),
                sess.s_h.view(),
                layer.post_norm.view(),
                sess.s_x_bf16.view(),
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 1,
                    skip_first: 0,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;

            layer.mlp_kproj.encode_bf16(
                pipes,
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;
            pipes.dflash_conv_prepare_bf16(
                batch,
                sess.s_x_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.mlp_base.view(),
                sess.s_x_prep_bf16.view(),
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 0,
                    skip_first: 0,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;

            if let (DraftLinear::Mxfp(gm), DraftLinear::Mxfp(um)) =
                (&layer.gate_proj, &layer.up_proj)
                && pipes.has_metal41_mxfp_nax()
            {
                pipes.mxfp4_swiglu(
                    batch,
                    sess.s_x_prep_bf16.view(),
                    gm.as_view(),
                    um.as_view(),
                    sess.s_mlp_bf16.view(),
                    block_len,
                )?;
                batch.barrier()?;
            } else {
                layer.gate_proj.encode_bf16(
                    pipes,
                    batch,
                    sess.s_x_prep_bf16.view(),
                    sess.s_gate_bf16.view(),
                    block_len,
                )?;
                layer.up_proj.encode_bf16(
                    pipes,
                    batch,
                    sess.s_x_prep_bf16.view(),
                    sess.s_up_bf16.view(),
                    block_len,
                )?;
                batch.barrier()?;
                pipes.dflash_swiglu_elem_bf16(
                    batch,
                    sess.s_gate_bf16.view(),
                    sess.s_up_bf16.view(),
                    sess.s_mlp_bf16.view(),
                    block_len * c.intermediate_size,
                )?;
                batch.barrier()?;
            }
            layer.down_proj.encode_bf16(
                pipes,
                batch,
                sess.s_mlp_bf16.view(),
                sess.s_branch_bf16.view(),
                block_len,
            )?;
            batch.barrier()?;

            let is_last = li + 1 == self.layers.len();
            let (norm_w, dst_bf16, skip_first) = if is_last {
                (self.final_norm.view(), sess.s_norm_bf16.view(), 1_u32)
            } else {
                (
                    self.layers[li + 1].input_norm.view(),
                    sess.s_x_bf16.view(),
                    0_u32,
                )
            };
            pipes.dflash_conv_res_norm_bf16(
                batch,
                sess.s_branch_bf16.view(),
                sess.s_dyn_bf16.view(),
                layer.mlp_base.view(),
                sess.s_h.view(),
                norm_w,
                dst_bf16,
                DFlashConvParams {
                    hidden: c.hidden_size,
                    length: block_len,
                    ks: c.conv_kernel_size,
                    group_size: c.conv_group_size,
                    set: 1,
                    skip_first,
                    write_bf16: 1,
                    eps: c.rms_norm_eps,
                },
            )?;
            batch.barrier()?;
        }

        // Concurrent CandidateSelector hidden_projection + shared `lm_head` -> GPU Top-K
        // sliced to ONLY the `drafts` rows (even when bidirectional backbone ran full
        // `block_size`).
        let drafts_u32 = drafts as u32;
        self.selector_proj.encode_bf16(
            pipes,
            batch,
            sess.s_norm_bf16.view(),
            sess.s_proj_bf16.view(),
            drafts_u32,
        )?;

        let use_subrange = head_prefix > 0
            && head_tail_start > head_prefix
            && head_tail_start < active_vocab
            && matches!(lm_head, LinearWeight::Raw(_));
        let topk_params = if use_subrange && let LinearWeight::Raw(q) = lm_head {
            let pfx_w = q.slice_rows_view(head_prefix)?;
            pipes.qmv_or_qmm(
                batch,
                sess.s_norm_bf16.view(),
                pfx_w,
                sess.s_logits_bf16.view(),
                drafts_u32,
            )?;
            let tail_rows_v = active_vocab - head_tail_start;
            let tail_w = slice_quant_rows_range(q, head_tail_start, tail_rows_v)?;
            pipes.qmv_or_qmm(
                batch,
                sess.s_norm_bf16.view(),
                tail_w,
                sess.s_tail_logits_bf16.view(),
                drafts_u32,
            )?;
            let ptiles = head_prefix.div_ceil(512).clamp(1, DFLASH2_TOPK_TILES - 1);
            DFlashTopKParams {
                vocab: active_vocab,
                tiles: ptiles + 1,
                k: c.selector_top_k,
                prefix: head_prefix,
                tail_start: head_tail_start,
                pad0: 0,
            }
        } else {
            lm_head.encode_matmul(
                pipes,
                batch,
                sess.s_norm_bf16.view(),
                sess.s_logits_bf16.view(),
                drafts_u32,
            )?;
            let tiles = active_vocab.div_ceil(32).clamp(1, DFLASH2_TOPK_TILES);
            DFlashTopKParams {
                vocab: active_vocab,
                tiles,
                k: c.selector_top_k,
                prefix: 0,
                tail_start: 0,
                pad0: 0,
            }
        };
        batch.barrier()?;
        pipes.dflash_topk_bf16(
            batch,
            sess.s_logits_bf16.view(),
            sess.s_tail_logits_bf16.view(),
            sess.s_topk_tiles.view(),
            sess.s_topk_out.view(),
            drafts_u32,
            topk_params,
        )?;

        if let (
            CodebookStorage::GpuInt8 {
                q: pred_q,
                scales: pred_sc,
            },
            CodebookStorage::GpuInt8 {
                q: succ_q,
                scales: succ_sc,
            },
        ) = (&self.pred_cb, &self.succ_cb)
        {
            let vm_view = vocab_map.map(|vm| vm.compact_to_orig.view());
            let use_vm = u32::from(vm_view.is_some());
            let inv_temp = if sampling.is_greedy() {
                0.0
            } else {
                1.0 / sampling.temperature
            };
            let sel_params = DFlashSelectorParams {
                anchor_tok,
                drafts: drafts_u32,
                k: c.selector_top_k,
                rank: c.selector_rank,
                vocab_size: c.vocab_size as u32,
                use_vocab_map: use_vm,
                use_selector: u32::from(self.use_selector),
                sparse_m: DFLASH2_SPARSE_M as u32,
                inv_temp,
                top_p: sampling.top_p,
                min_p: sampling.min_p,
                top_k: sampling.top_k,
                rng_seed: selector_seed,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            if emit_lattice {
                batch.barrier()?;
                pipes.dflash_selector_lattice_i8(
                    batch,
                    sess.s_proj_bf16.view(),
                    sess.s_topk_out.view(),
                    pred_q.view(),
                    pred_sc.view(),
                    succ_q.view(),
                    succ_sc.view(),
                    vm_view,
                    sess.s_lattice_ids.view(),
                    sess.s_lattice_lps.view(),
                    sel_params,
                )?;
            } else if let Some(verify_ids_dst) = out_verify_ids {
                batch.barrier()?;
                pipes.dflash_selector_walk_i8(
                    batch,
                    sess.s_proj_bf16.view(),
                    sess.s_topk_out.view(),
                    pred_q.view(),
                    pred_sc.view(),
                    succ_q.view(),
                    succ_sc.view(),
                    vm_view,
                    verify_ids_dst,
                    sess.s_draft_ids.view(),
                    sess.s_draft_dist.view(),
                    sess.s_probs.view(),
                    sel_params,
                )?;
            }
        }
        Ok(())
    }

    /// Single-sync fused DFlash2 encoder (`clade:DES-476` P1): encodes `[ctx_ingest -> 5-layer
    /// backbone -> lm_head -> topk -> dflash_selector_walk_i8]` directly into the caller's
    /// target-verification `batch`, writing `[anchor_tok, draft_0..draft_{k-1}]` straight into
    /// `out_verify_ids` (and sparse `q` distribution into `sess.s_draft_dist` for exact Leviathan
    /// rejection sampling) with ZERO intermediate GPU synchronization!
    ///
    /// Returns the number of drafted tokens `k` (`1..=cap_drafts`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_propose_into(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        sess: &mut DFlash2Session<B>,
        anchor_tok: u32,
        anchor_emb: &[f32],
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        out_verify_ids: Option<B::View<'_>>,
        drafts: usize,
        sampling: SamplingConfig,
        selector_seed: u32,
    ) -> Result<usize> {
        let drafts = drafts.min(self.max_drafts());
        if drafts == 0 {
            return Ok(0);
        }
        let c = &self.config;
        let h = c.hidden_size as usize;
        if anchor_emb.len() != h {
            return Err(EngineError::InvalidInput(format!(
                "DFlash2 anchor_emb len {} != hidden_size {h}",
                anchor_emb.len()
            )));
        }

        // Flush bulk pending rows if > DFLASH2_MAX_BLOCK; steady-state decode always has <= 8.
        self.ingest_pending_up_to(ctx, pipes, sess, DFLASH2_MAX_BLOCK)?;
        let tail_rows = sess.pending.len() / sess.concat_dim;
        if tail_rows > 0 {
            sess.s_ctx_bf16.write_slice(&sess.pending)?;
        }

        let block_len = self.backbone_len(drafts) as usize;
        sess.host_h_f32[..h].copy_from_slice(anchor_emb);
        for (dst, &v) in sess.host_h_bf16[..h].iter_mut().zip(anchor_emb.iter()) {
            *dst = f32_to_bf16_bits(v);
        }
        sess.s_h.write_slice(&sess.host_h_f32[..block_len * h])?;
        sess.s_h_bf16
            .write_slice(&sess.host_h_bf16[..block_len * h])?;

        sess.observe_tokens(&[anchor_tok]);
        let active_vocab = lm_head.out_dim();
        let (head_prefix, head_tail_start) =
            if self.vocab_subset && vocab_map.is_none() && (active_vocab as usize) >= 163_840 {
                select_bpe_prefix_tier(sess.seen_max_regular, sess.tail_start, active_vocab)
            } else {
                (0_u32, 0_u32)
            };

        let verify_ids_v = match out_verify_ids {
            Some(v) => B::reborrow(v),
            None => sess.s_verify_ids.view(),
        };
        self.encode_draft_graph(
            pipes,
            batch,
            sess,
            anchor_tok,
            tail_rows,
            drafts,
            lm_head,
            vocab_map,
            head_prefix,
            head_tail_start,
            Some(verify_ids_v),
            false,
            sampling,
            selector_seed,
        )?;

        sess.fed += tail_rows;
        sess.pending.clear();
        self.ingest_tokens.fetch_add(tail_rows, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.drafted_tokens.fetch_add(drafts, Ordering::Relaxed);
        Ok(drafts)
    }

    /// Runs one full DFlash2 draft proposal anchored at `anchor_tok`, optionally overlapping a
    /// caller-supplied GPU pre-pass (e.g. deferred target GDN/PLE partial rollback touching only
    /// target `cache`) inside the SAME concurrent Metal 4.1 command buffer!
    ///
    /// When GPU INT8 codebooks are active, runs `dflash_selector_walk_i8` on GPU (emitting both
    /// `sess.s_draft_ids` and exact sparse `q` distributions in `sess.s_draft_dist` for lossless
    /// Leviathan rejection sampling), reads back only 56 bytes (`ids` + `probs`), and applies exact
    /// per-step Dinkelbach depth truncation BEFORE launching expensive 256-expert MoE target
    /// verification.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_with_sampling<F>(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        sess: &mut DFlash2Session<B>,
        anchor_tok: u32,
        anchor_emb: &[f32],
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        max_drafts: usize,
        sampling: SamplingConfig,
        selector_seed: u32,
        overlap_fn: F,
    ) -> Result<Vec<u32>>
    where
        F: FnOnce(&mut B::Batch) -> Result<()>,
    {
        let cap_drafts = max_drafts.min(self.max_drafts());
        if cap_drafts == 0 {
            let mut batch = ctx.begin(BatchOptions {
                concurrent: true,
                caller_keeps_alive: true,
            })?;
            overlap_fn(&mut batch)?;
            if batch.dispatch_count() > 0 {
                batch.commit_and_wait()?;
            }
            return Ok(Vec::new());
        }
        let c = &self.config;
        let drafts = if self.throughput_sizing && cap_drafts > 5 {
            if sess.full_accept_streak > 0 {
                sess.full_accept_streak -= 1;
                cap_drafts
            } else {
                ((sess.ema_chosen + 2.5).ceil() as usize).clamp(4, cap_drafts)
            }
        } else {
            cap_drafts
        };
        let started = Instant::now();
        let t0 = Instant::now();
        let mut batch = ctx.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })?;
        // Overlap disjoint target work (e.g. deferred GDN/PLE partial rollback) concurrently with
        // the 2.5 ms DFlash2 draft pass!
        overlap_fn(&mut batch)?;
        let use_gpu_sel = self.has_gpu_selector();
        let _ = self.encode_propose_into(
            ctx,
            pipes,
            &mut batch,
            sess,
            anchor_tok,
            anchor_emb,
            lm_head,
            vocab_map,
            None,
            drafts,
            sampling,
            selector_seed,
        )?;
        let t_enc = t0.elapsed().as_micros();
        batch.commit_and_wait()?;
        let t_gpu = t0.elapsed().as_micros();

        let t_sel0 = Instant::now();
        let mut probs = [0.0_f32; DFLASH2_MAX_BLOCK];
        let mut tokens = if use_gpu_sel {
            let mut ids = vec![0_u32; drafts];
            sess.s_draft_ids.read_into(&mut ids)?;
            let mut p_host = vec![0.0_f32; drafts];
            sess.s_probs.read_into(&mut p_host)?;
            probs[..drafts].copy_from_slice(&p_host);
            ids
        } else {
            let k = c.selector_top_k as usize;
            let rank = c.selector_rank as usize;
            let mut proj_raw = vec![0_u16; drafts * rank];
            sess.s_proj_bf16.read_into(&mut proj_raw)?;
            let proj_host: Vec<f32> = proj_raw
                .into_iter()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect();
            let mut topk_host = vec![DFlashTopKEntry::default(); drafts * k];
            sess.s_topk_out.read_into(&mut topk_host)?;

            if let Some(vm) = vocab_map {
                let mut c2o = vec![0_u32; vm.active_vocab as usize];
                vm.compact_to_orig.read_into(&mut c2o)?;
                for entry in &mut topk_host {
                    if let Some(&orig) = c2o.get(entry.id as usize) {
                        entry.id = orig;
                    }
                }
            }
            if self.use_selector {
                self.select_candidates(anchor_tok, drafts, &proj_host, &topk_host, &mut probs)?
            } else {
                select_unary(drafts, k, &topk_host, &mut probs)
            }
        };
        let t_sel = t_sel0.elapsed().as_micros();
        let call_n = self.calls.load(Ordering::Relaxed);
        if call_n.is_multiple_of(40) {
            tracing::debug!(
                call = call_n,
                drafts,
                total_ctx = sess.fed,
                enc_us = t_enc,
                gpu_us = t_gpu.saturating_sub(t_enc),
                sel_us = t_sel,
                total_us = started.elapsed().as_micros(),
                "DFlash2 step breakdown"
            );
        }

        let elapsed_us = started.elapsed().as_micros() as u64;
        let elapsed_ms = (elapsed_us as f32) * 1e-3;
        sess.est_draft_ms = 0.8 * sess.est_draft_ms + 0.2 * elapsed_ms.clamp(0.3, 12.0);
        sess.depth_model.last_draft_ms = elapsed_ms.clamp(0.3, 12.0);

        if self.throughput_sizing && !tokens.is_empty() {
            let best_j = sess.depth_model.choose_depth(
                &probs[..tokens.len()],
                1,
                sess.sharp,
                sess.est_draft_ms,
            );
            sess.ema_chosen = 0.72 * sess.ema_chosen + 0.28 * (best_j as f32);
            if best_j == drafts && drafts < cap_drafts {
                sess.full_accept_streak = sess.full_accept_streak.max(1);
            }
            tokens.truncate(best_j);
        }
        sess.last_was_tree = false;
        sess.last_proposed = tokens.len();
        sess.last_probs[..tokens.len()].copy_from_slice(&probs[..tokens.len()]);
        self.total_us.fetch_add(elapsed_us, Ordering::Relaxed);
        Ok(tokens)
    }

    /// Runs one DFlash2 draft proposal returning either a zero-overhead linear chain or a
    /// branching equal-width `W <= 8` best-first tree (`clade:DES-476` P3).
    ///
    /// Automatically falls back to [`Self::propose_with_sampling`] when `allow_tree` is `false`,
    /// `TENSA_DFLASH2_TREE=0`, stochastic sampling is active, or GPU INT8 codebooks are disabled.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_tree_or_chain<F>(
        &self,
        ctx: &B,
        pipes: &Qwen4Kernels<B>,
        sess: &mut DFlash2Session<B>,
        anchor_tok: u32,
        anchor_emb: &[f32],
        lm_head: &LinearWeight<B>,
        vocab_map: Option<&VocabProjectionMap<B>>,
        max_drafts: usize,
        sampling: SamplingConfig,
        selector_seed: u32,
        allow_tree: bool,
        overlap_fn: F,
    ) -> Result<DraftProposal>
    where
        F: FnOnce(&mut B::Batch) -> Result<()>,
    {
        let stoch_tree_ok = !sampling.is_greedy() && self.use_stoch_tree;
        if !allow_tree
            || !self.use_tree
            || (!sampling.is_greedy() && !stoch_tree_ok)
            || !self.has_gpu_selector()
            || max_drafts <= 1
        {
            return self
                .propose_with_sampling(
                    ctx,
                    pipes,
                    sess,
                    anchor_tok,
                    anchor_emb,
                    lm_head,
                    vocab_map,
                    max_drafts,
                    sampling,
                    selector_seed,
                    overlap_fn,
                )
                .map(DraftProposal::Chain);
        }

        let cap_drafts = max_drafts.min(self.max_drafts());
        let c = &self.config;
        let h = c.hidden_size as usize;
        if anchor_emb.len() != h {
            return Err(EngineError::InvalidInput(format!(
                "DFlash2 anchor_emb len {} != hidden_size {h}",
                anchor_emb.len()
            )));
        }
        let drafts = if self.throughput_sizing && cap_drafts > 5 {
            if sess.full_accept_streak > 0 {
                sess.full_accept_streak -= 1;
                cap_drafts
            } else {
                ((sess.ema_chosen + 2.5).ceil() as usize).clamp(4, cap_drafts)
            }
        } else {
            cap_drafts
        };

        let started = Instant::now();
        self.ingest_pending_up_to(ctx, pipes, sess, DFLASH2_MAX_BLOCK)?;
        let tail_rows = sess.pending.len() / sess.concat_dim;
        if tail_rows > 0 {
            sess.s_ctx_bf16.write_slice(&sess.pending)?;
        }

        let block_len = self.backbone_len(drafts) as usize;
        sess.host_h_f32[..h].copy_from_slice(anchor_emb);
        for (dst, &v) in sess.host_h_bf16[..h].iter_mut().zip(anchor_emb.iter()) {
            *dst = f32_to_bf16_bits(v);
        }
        sess.s_h.write_slice(&sess.host_h_f32[..block_len * h])?;
        sess.s_h_bf16
            .write_slice(&sess.host_h_bf16[..block_len * h])?;

        sess.observe_tokens(&[anchor_tok]);
        let active_vocab = lm_head.out_dim();
        let (head_prefix, head_tail_start) =
            if self.vocab_subset && vocab_map.is_none() && (active_vocab as usize) >= 163_840 {
                select_bpe_prefix_tier(sess.seen_max_regular, sess.tail_start, active_vocab)
            } else {
                (0_u32, 0_u32)
            };

        let mut batch = ctx.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })?;
        overlap_fn(&mut batch)?;
        self.encode_draft_graph(
            pipes,
            &mut batch,
            sess,
            anchor_tok,
            tail_rows,
            drafts,
            lm_head,
            vocab_map,
            head_prefix,
            head_tail_start,
            None,
            true,
            sampling,
            selector_seed,
        )?;
        batch.commit_and_wait()?;

        sess.fed += tail_rows;
        sess.pending.clear();
        self.ingest_tokens.fetch_add(tail_rows, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);

        let cid_len = drafts * 16;
        let lp_len = drafts * 16 * 16;
        sess.s_lattice_ids
            .read_into(&mut sess.host_cand_ids[..cid_len])?;
        sess.s_lattice_lps
            .read_into(&mut sess.host_logprobs[..lp_len])?;

        // First expand the full `drafts`-node best-first frontier to obtain exact per-node
        // path log-probabilities in best-first order, then size via Dinkelbach renewal reward!
        let k_lim = c.selector_top_k as usize;
        let full_tree = build_best_first_tree_w8(
            anchor_tok,
            &sess.host_cand_ids[..cid_len],
            &sess.host_logprobs[..lp_len],
            drafts,
            k_lim,
            drafts,
        );
        let mut sorted_lps: Vec<f32> = full_tree.path_logprobs[1..].to_vec();
        sorted_lps.sort_by(|a, b| b.total_cmp(a));

        let elapsed_us = started.elapsed().as_micros() as u64;
        let elapsed_ms = (elapsed_us as f32) * 1e-3;
        sess.est_draft_ms = 0.8 * sess.est_draft_ms + 0.2 * elapsed_ms.clamp(0.3, 12.0);
        sess.depth_model.last_draft_ms = elapsed_ms.clamp(0.3, 12.0);

        let chosen_n = if self.throughput_sizing && !sorted_lps.is_empty() {
            let best_n =
                sess.depth_model
                    .choose_tree_nodes(&sorted_lps, 1, sess.sharp, sess.est_draft_ms);
            sess.ema_chosen = 0.72 * sess.ema_chosen + 0.28 * (best_n as f32);
            if best_n == drafts && drafts < cap_drafts {
                sess.full_accept_streak = sess.full_accept_streak.max(1);
            }
            best_n
        } else {
            full_tree.n_nodes()
        };

        let tree = if chosen_n == full_tree.n_nodes() {
            full_tree
        } else {
            build_best_first_tree_w8(
                anchor_tok,
                &sess.host_cand_ids[..cid_len],
                &sess.host_logprobs[..lp_len],
                drafts,
                k_lim,
                chosen_n,
            )
        };
        let n_nodes = tree.n_nodes();
        sess.last_was_tree = true;
        sess.last_proposed = n_nodes;
        for (i, &lp) in tree.path_logprobs[1..]
            .iter()
            .take(DFLASH2_MAX_BLOCK)
            .enumerate()
        {
            sess.last_tree_lps[i] = lp;
        }
        self.drafted_tokens.fetch_add(n_nodes, Ordering::Relaxed);
        self.total_us.fetch_add(elapsed_us, Ordering::Relaxed);

        // Greedy chains use the zero-overhead chain verify path (`lm_head_argmax_affine`);
        // stochastic trees (even single-chain shapes) return `DraftProposal::Tree` so the
        // 3-pass exact deterministic-set kernel `gpu_tree_verify_sample_w8_native` handles them
        // uniformly with zero extra passes!
        if sampling.is_greedy() && tree.is_chain() {
            Ok(DraftProposal::Chain(tree.tokens[1..].to_vec()))
        } else {
            Ok(DraftProposal::Tree(tree))
        }
    }

    fn read_codebook_row(
        &self,
        cb: &CodebookStorage<B>,
        tok_id: u32,
        rank: usize,
        raw_scratch: &mut Vec<u8>,
        dst: &mut [f32],
    ) -> Result<()> {
        match cb {
            CodebookStorage::GpuInt8 { .. } => {
                return Err(EngineError::InvalidConfig(
                    "CPU read_codebook_row called with GPU INT8 codebook".to_owned(),
                ));
            }
            CodebookStorage::Ram { bytes, row_bytes } => {
                let off = (tok_id as usize).saturating_mul(*row_bytes);
                let row = bytes.get(off..off + *row_bytes).ok_or_else(|| {
                    EngineError::InvalidInput(format!("codebook tok_id {tok_id} out of bounds"))
                })?;
                for r in 0..rank {
                    dst[r] = bf16_le_to_f32(row[2 * r], row[2 * r + 1]);
                }
            }
            CodebookStorage::Disk(disk) => {
                raw_scratch.resize(disk.row_bytes, 0);
                let off = disk
                    .file_offset
                    .saturating_add((tok_id as u64).saturating_mul(disk.row_bytes as u64));
                self.repo.read_slice_at(disk.shard_idx, off, raw_scratch)?;
                for r in 0..rank {
                    dst[r] = bf16_le_to_f32(raw_scratch[2 * r], raw_scratch[2 * r + 1]);
                }
            }
        }
        Ok(())
    }

    fn select_candidates(
        &self,
        anchor: u32,
        drafts: usize,
        proj: &[f32],
        topk: &[DFlashTopKEntry],
        probs: &mut [f32; DFLASH2_MAX_BLOCK],
    ) -> Result<Vec<u32>> {
        let k = self.config.selector_top_k as usize;
        let rank = self.config.selector_rank as usize;
        let mut raw_scratch = Vec::new();
        let mut pred_row = vec![0.0_f32; rank];
        let mut succ_row = vec![0.0_f32; rank];
        let mut ph = vec![0.0_f32; rank];
        let mut scores = [0.0_f32; 16];
        let mut pred = anchor;
        let mut out = Vec::with_capacity(drafts);

        for p in 0..drafts {
            self.read_codebook_row(&self.pred_cb, pred, rank, &mut raw_scratch, &mut pred_row)?;
            let proj_row = &proj[p * rank..(p + 1) * rank];
            for r in 0..rank {
                ph[r] = proj_row[r] * pred_row[r];
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id = 0_u32;
            for c in 0..k {
                let entry = topk[p * k + c];
                let cid = entry.id as usize;
                if cid >= self.config.vocab_size || !entry.val.is_finite() {
                    scores[c] = f32::NEG_INFINITY;
                    continue;
                }
                self.read_codebook_row(
                    &self.succ_cb,
                    entry.id,
                    rank,
                    &mut raw_scratch,
                    &mut succ_row,
                )?;
                let mut edge = 0.0_f32;
                for r in 0..rank {
                    edge += ph[r] * succ_row[r];
                }
                let score = entry.val + edge;
                scores[c] = score;
                if score > best_score {
                    best_score = score;
                    best_id = entry.id;
                }
            }
            let mut denom = 0.0_f32;
            for &sc in &scores[..k] {
                if sc.is_finite() {
                    denom += (sc - best_score).exp();
                }
            }
            probs[p] = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            pred = best_id;
            out.push(best_id);
        }
        Ok(out)
    }
}

fn select_unary(
    drafts: usize,
    k: usize,
    topk: &[DFlashTopKEntry],
    probs: &mut [f32; DFLASH2_MAX_BLOCK],
) -> Vec<u32> {
    let mut out = Vec::with_capacity(drafts);
    for p in 0..drafts {
        let best = topk[p * k];
        let mut denom = 0.0_f32;
        for c in 0..k {
            let v = topk[p * k + c].val;
            if v.is_finite() {
                denom += (v - best.val).exp();
            }
        }
        probs[p] = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        out.push(best.id);
    }
    out
}

fn select_bpe_prefix_tier(seen_max_regular: u32, tail_start: u32, vocab: u32) -> (u32, u32) {
    let tail_len = vocab.saturating_sub(tail_start);
    for tier in [32_768_u32, 49_152, 65_536, 81_920, 98_304, 147_456, 151_680] {
        if seen_max_regular < tier && tier.saturating_add(tail_len).saturating_add(256) <= vocab {
            return (tier, tail_start);
        }
    }
    (0, 0)
}

fn slice_quant_rows_range<B: Backend>(
    q: &QuantWeight<B>,
    start_row: u32,
    num_rows: u32,
) -> Result<tensa_qwen4_backend::QuantView<'_, B>> {
    let w_row_bytes = (q.in_dim as usize) * (q.bits as usize) / 8;
    let sb_row_bytes = ((q.in_dim / q.group_size) as usize) * 2;
    let w_off = (start_row as usize) * w_row_bytes;
    let sb_off = (start_row as usize) * sb_row_bytes;
    Ok(tensa_qwen4_backend::QuantView {
        w_q: q.w_q.slice(w_off, (num_rows as usize) * w_row_bytes)?,
        scales: q.scales.slice(sb_off, (num_rows as usize) * sb_row_bytes)?,
        biases: q.biases.slice(sb_off, (num_rows as usize) * sb_row_bytes)?,
        out_dim: num_rows,
        in_dim: q.in_dim,
        bits: q.bits,
        group_size: q.group_size,
    })
}

#[inline]
fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

fn quantize_codebook_sym_i8<B: Backend>(
    ctx: &B,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(B::Buffer, B::Buffer)> {
    let mut q_vals = vec![0_i8; rows * cols];
    let mut scales = vec![0.0_f32; rows];
    let row_bytes = cols * 2;
    for r in 0..rows {
        let src_row = &bf16_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut amax = 0.0_f32;
        for c in 0..cols {
            let v = bf16_le_to_f32(src_row[2 * c], src_row[2 * c + 1]).abs();
            if v > amax {
                amax = v;
            }
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        scales[r] = sc;
        let dst_row = &mut q_vals[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let v = bf16_le_to_f32(src_row[2 * c], src_row[2 * c + 1]);
            dst_row[c] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok((
        ctx.buffer_from_slice(&q_vals)?,
        ctx.buffer_from_slice(&scales)?,
    ))
}

fn build_draft_linear<B: Backend>(
    ctx: &B,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    format: DFlash2WeightFormat,
) -> Result<DraftLinear<B>> {
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| EngineError::InvalidConfig("DFlash2 matrix rows exceed u32".to_owned()))?;
    let cols_u32 = u32::try_from(cols)
        .map_err(|_| EngineError::InvalidConfig("DFlash2 matrix cols exceed u32".to_owned()))?;

    match format {
        DFlash2WeightFormat::Bf16 => Ok(DraftLinear::Bf16 {
            w: ctx.buffer_from_slice(bf16_bytes)?,
            rows: rows_u32,
            cols: cols_u32,
        }),
        DFlash2WeightFormat::Mxfp4 if cols.is_multiple_of(64) && rows >= 8 => {
            let mut f32_vals = Vec::with_capacity(rows * cols);
            let (chunks, _) = bf16_bytes.as_chunks::<2>();
            for &[lo, hi] in chunks {
                f32_vals.push(bf16_le_to_f32(lo, hi));
            }
            let (packed, scales) = quantize_mxfp4_cpu(&f32_vals, rows, cols)?;
            Ok(DraftLinear::Mxfp(MxfpWeight {
                w_q: ctx.buffer_from_slice(&packed)?,
                scales: ctx.buffer_from_slice(&scales)?,
                out_dim: rows_u32,
                in_dim: cols_u32,
                format: MxfpFormat::Mxfp4,
            }))
        }
        DFlash2WeightFormat::Q4Affine | DFlash2WeightFormat::Q8Affine
            if cols.is_multiple_of(64) && rows >= 8 =>
        {
            let bits: u32 = if format == DFlash2WeightFormat::Q4Affine {
                4
            } else {
                8
            };
            let q = quantize_bf16_affine_g64(ctx, bf16_bytes, rows, cols, bits)?;
            Ok(DraftLinear::Affine(q))
        }
        _ => Ok(DraftLinear::Bf16 {
            w: ctx.buffer_from_slice(bf16_bytes)?,
            rows: rows_u32,
            cols: cols_u32,
        }),
    }
}

fn quantize_bf16_affine_g64<B: Backend>(
    ctx: &B,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    bits: u32,
) -> Result<QuantWeight<B>> {
    let g = 64_usize;
    let groups = cols / g;
    let words_per_row = (cols * (bits as usize)) / 32;
    let max_q = ((1_u32 << bits) - 1) as f32;
    let mut w_q = vec![0_u32; rows * words_per_row];
    let mut scales = vec![0_u16; rows * groups];
    let mut biases = vec![0_u16; rows * groups];
    let mut vals = [0.0_f32; 64];

    for r in 0..rows {
        let src_row = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        for gr in 0..groups {
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (i, slot) in vals.iter_mut().enumerate().take(g) {
                let b = (gr * g + i) * 2;
                let v = bf16_le_to_f32(src_row[b], src_row[b + 1]);
                *slot = v;
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let b_u16 = f32_to_bf16_bits(min_v);
            let b_f = f32::from_bits(u32::from(b_u16) << 16);
            let span = (max_v - b_f).max(0.0);
            let s_u16 = if span == 0.0 {
                0_u16
            } else {
                f32_to_bf16_bits(span / max_q)
            };
            let s_f = f32::from_bits(u32::from(s_u16) << 16);
            let inv = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
            scales[r * groups + gr] = s_u16;
            biases[r * groups + gr] = b_u16;
            for (i, &v) in vals.iter().enumerate() {
                let c = gr * g + i;
                let qv = ((v - b_f) * inv).round().clamp(0.0, max_q) as u32;
                if bits == 4 {
                    w_q[r * words_per_row + (c / 8)] |= qv << ((c % 8) * 4);
                } else {
                    w_q[r * words_per_row + (c / 4)] |= qv << ((c % 4) * 8);
                }
            }
        }
    }

    Ok(QuantWeight {
        w_q: ctx.buffer_from_slice(&w_q)?,
        scales: ctx.buffer_from_slice(&scales)?,
        biases: ctx.buffer_from_slice(&biases)?,
        out_dim: rows as u32,
        in_dim: cols as u32,
        bits,
        group_size: g as u32,
    })
}

/// Reads optional `TENSA_DFLASH2_DIR` env var pointing to a local DFlash2 checkpoint directory.
#[must_use]
pub fn dflash2_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var_os("TENSA_DFLASH2_DIR")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::expect_used)]
mod tests {
    use std::path::{Path, PathBuf};

    use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, QuantWeight, Qwen4Kernels};

    use super::{DFlash2Config, DFlash2DepthModel, DFlash2Model, DFlash2WeightFormat};
    use crate::engine::{DefaultBackend, config::TextConfig, model::LinearWeight};

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn quant_bf16_vec(vals: &[f32]) -> Vec<f32> {
        vals.iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect()
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0_usize;
        for (name, shape, data) in tensors {
            let end = offset + data.len();
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes =
            serde_json::to_vec(&serde_json::Value::Object(header)).unwrap_or_default();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + offset);
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        for (_, _, data) in tensors {
            file.extend_from_slice(data);
        }
        std::fs::write(path, file).expect("write model.safetensors");
    }

    #[test]
    fn test_should_select_dflash2_depth_via_dinkelbach_renewal_reward() {
        let mut dm = DFlash2DepthModel::new(DFlash2WeightFormat::Mxfp4);
        // Simulate M5 Pro verify cost curve: v(j) = 11.0 + 1.5*j
        for _ in 0..8 {
            dm.observe_verify(1, 1, 12.5);
            dm.observe_verify(4, 3, 17.0);
            dm.observe_verify(7, 5, 21.5);
        }
        // High-confidence coding sequence should choose deep block (>= 5)
        let hi_probs = [0.96, 0.94, 0.92, 0.90, 0.88, 0.85, 0.80];
        let j_hi = dm.choose_depth(&hi_probs, 1, 1.0, 1.2);
        assert!(
            j_hi >= 5,
            "high-confidence code should pick j>=5, got {j_hi}"
        );

        // Low-confidence sequence should clip early (<= 2)
        let lo_probs = [0.35, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10];
        let j_lo = dm.choose_depth(&lo_probs, 1, 1.0, 1.2);
        assert!(
            j_lo <= 2,
            "low-confidence text should clip to j<=2, got {j_lo}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::expect_used)]
    fn test_should_load_and_propose_dflash2_across_bf16_q8_q4_and_mxfp4() {
        let h = 128_usize;
        let inter = 256_usize;
        let num_layers = 2_usize;
        let nq = 4_usize;
        let nk = 2_usize;
        let hd = 32_usize;
        let q_dim = nq * hd;
        let kv_dim = nk * hd;
        let vocab = 256_usize;
        let block_size = 4_usize;
        let window = 16_usize;
        let ks = 2_usize;
        let gs = 32_usize;
        let groups = h / gs;
        let dyn_dim = 2 * ks * groups;
        let rank = 64_usize;
        let top_k = 8_usize;
        let target_layers = [1_usize, 5_usize];
        let concat_dim = target_layers.len() * h;

        let dir = std::env::temp_dir().join(format!(
            "tensa-dflash2-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": nq,
            "num_key_value_heads": nk,
            "head_dim": hd,
            "vocab_size": vocab,
            "block_size": block_size,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "dflash_config": {
                "target_layer_ids": target_layers,
                "mask_token_id": 7,
                "sliding_window": window,
                "conv_kernel_size": ks,
                "conv_group_size": gs,
                "selector_rank": rank,
                "selector_top_k": top_k,
                "is_causal": false
            }
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg_json).expect("serialize config"),
        )
        .expect("write config.json");

        let mut rng = 0x5EED_DF1A_5402_0001_u64;
        let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let u = ((rng >> 40) as f32) / ((1_u32 << 24) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_t = |name: &str, shape: Vec<usize>, vals: &[f32]| {
            tensors.push((name.to_owned(), shape, bf16_bytes(vals)));
        };

        push_t(
            "fc.weight",
            vec![h, concat_dim],
            &rand_vec(h * concat_dim, 0.15),
        );
        push_t("hidden_norm.weight", vec![h], &vec![1.0_f32; h]);
        push_t("norm.weight", vec![h], &vec![1.0_f32; h]);
        push_t(
            "candidate_selector.hidden_projection.weight",
            vec![rank, h],
            &rand_vec(rank * h, 0.15),
        );
        push_t(
            "candidate_selector.predecessor_codebook",
            vec![vocab, rank],
            &rand_vec(vocab * rank, 0.2),
        );
        push_t(
            "candidate_selector.successor_codebook",
            vec![vocab, rank],
            &rand_vec(vocab * rank, 0.2),
        );

        for l in 0..num_layers {
            let p = |s: &str| format!("layers.{l}.{s}");
            push_t(&p("input_layernorm.weight"), vec![h], &vec![1.0_f32; h]);
            push_t(
                &p("post_attention_layernorm.weight"),
                vec![h],
                &vec![1.0_f32; h],
            );
            push_t(
                &p("attention_conv.base_kernel"),
                vec![2, ks, h],
                &rand_vec(2 * ks * h, 0.1),
            );
            push_t(
                &p("attention_conv.kernel_projection.weight"),
                vec![dyn_dim, h],
                &rand_vec(dyn_dim * h, 0.1),
            );
            push_t(
                &p("mlp_conv.base_kernel"),
                vec![2, ks, h],
                &rand_vec(2 * ks * h, 0.1),
            );
            push_t(
                &p("mlp_conv.kernel_projection.weight"),
                vec![dyn_dim, h],
                &rand_vec(dyn_dim * h, 0.1),
            );
            push_t(
                &p("self_attn.q_proj.weight"),
                vec![q_dim, h],
                &rand_vec(q_dim * h, 0.15),
            );
            push_t(
                &p("self_attn.k_proj.weight"),
                vec![kv_dim, h],
                &rand_vec(kv_dim * h, 0.15),
            );
            push_t(
                &p("self_attn.v_proj.weight"),
                vec![kv_dim, h],
                &rand_vec(kv_dim * h, 0.15),
            );
            push_t(
                &p("self_attn.o_proj.weight"),
                vec![h, q_dim],
                &rand_vec(h * q_dim, 0.15),
            );
            push_t(&p("self_attn.q_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
            push_t(&p("self_attn.k_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
            push_t(
                &p("mlp.gate_proj.weight"),
                vec![inter, h],
                &rand_vec(inter * h, 0.15),
            );
            push_t(
                &p("mlp.up_proj.weight"),
                vec![inter, h],
                &rand_vec(inter * h, 0.15),
            );
            push_t(
                &p("mlp.down_proj.weight"),
                vec![h, inter],
                &rand_vec(h * inter, 0.15),
            );
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), s.clone(), b.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed);

        // Build matching synthetic target TextConfig + mismatch validation test
        let mut tc: TextConfig = serde_json::from_value(serde_json::json!({
            "hidden_size": h,
            "num_hidden_layers": 10,
            "vocab_size": vocab,
            "num_attention_heads": nq,
            "num_key_value_heads": nk,
            "head_dim": hd,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "rms_norm_eps": 1e-6,
            "hc_count": 4,
            "hc_lowrank_dim": 64
        }))
        .expect("parse synthetic TextConfig");
        let parsed = DFlash2Config::from_dir(&dir, &tc).expect("valid DFlash2Config");
        assert_eq!(parsed.target_layer_ids, target_layers);

        // Verify mismatched hidden_size is rejected cleanly
        let mut bad_tc = tc.clone();
        bad_tc.hidden_size = 256;
        assert!(
            DFlash2Config::from_dir(&dir, &bad_tc).is_err(),
            "mismatched hidden_size must fail DFlash2Config::from_dir"
        );
        tc.hidden_size = h as u32;

        // Open real GPU backend + kernels (skip cleanly on GPU-less Linux CI runners)
        let Ok(ctx) = DefaultBackend::open() else {
            return;
        };
        let pipes = Qwen4Kernels::load(&ctx).expect("load Qwen4Kernels");
        assert!(pipes.has_dflash2(), "DFlash2 kernels must be loaded");

        // Build strong-signal lm_head (row `t` strongly aligned with distinct directions so
        // quantized formats preserve top-1 determinism cleanly).
        let lm_w_f32 = quant_bf16_vec(&rand_vec(vocab * h, 0.4));
        let lm_w_bytes = bf16_bytes(&lm_w_f32);
        let lm_qw = QuantWeight::from_bf16_bytes(&ctx, &lm_w_bytes, vocab, h, 8, 64)
            .expect("quantize lm_head");
        let lm_head = LinearWeight::Raw(lm_qw);

        let mask_emb = rand_vec(h, 0.3);
        let anchor_emb = rand_vec(h, 0.3);
        let ctx_rows_step1 = rand_vec(6 * concat_dim, 0.25);
        let ctx_rows_step2 = rand_vec(3 * concat_dim, 0.25);

        let mut proposals_by_fmt = Vec::new();
        for fmt in [
            DFlash2WeightFormat::Bf16,
            DFlash2WeightFormat::Q8Affine,
            DFlash2WeightFormat::Q4Affine,
            DFlash2WeightFormat::Mxfp4,
        ] {
            let model = DFlash2Model::load(&ctx, &dir, &tc, mask_emb.clone(), fmt)
                .expect("load DFlash2Model");
            assert!(model.weight_bytes > 0);
            let mut sess = model.new_session(&ctx, vocab as u32).expect("new_session");
            sess.push_captured_flat(&ctx_rows_step1)
                .expect("push step 1");
            let p1 = model
                .propose_with_sampling(
                    &ctx,
                    &pipes,
                    &mut sess,
                    11,
                    &anchor_emb,
                    &lm_head,
                    None,
                    3,
                    crate::engine::mtp::SamplingConfig::default(),
                    0,
                    |_| Ok(()),
                )
                .expect("propose step 1");
            assert!(!p1.is_empty() && p1.len() <= 3);
            assert!(p1.iter().all(|&t| (t as usize) < vocab));

            sess.observe_verify(p1.len(), p1.len(), 12.0);
            sess.push_captured_flat(&ctx_rows_step2)
                .expect("push step 2");
            let p2 = model
                .propose_with_sampling(
                    &ctx,
                    &pipes,
                    &mut sess,
                    p1[0],
                    &anchor_emb,
                    &lm_head,
                    None,
                    3,
                    crate::engine::mtp::SamplingConfig::default(),
                    0,
                    |_| Ok(()),
                )
                .expect("propose step 2");
            assert!(!p2.is_empty() && p2.len() <= 3);
            assert!(p2.iter().all(|&t| (t as usize) < vocab));
            assert_eq!(model.stats().calls, 2);
            assert_eq!(model.stats().ingest_tokens, 9);
            proposals_by_fmt.push((fmt, p1, p2));
        }

        // Q8Affine must match BF16 proposals identically on both steps!
        assert_eq!(
            proposals_by_fmt[0].1, proposals_by_fmt[1].1,
            "Q8Affine step 1 must match BF16 reference"
        );
        assert_eq!(
            proposals_by_fmt[0].2, proposals_by_fmt[1].2,
            "Q8Affine step 2 must match BF16 reference"
        );

        // Verify bidirectional full-width backbone + single-sync `encode_propose_into` (greedy &
        // stochastic sparse `q` distribution normalization).
        let bf16_model = DFlash2Model::load(&ctx, &dir, &tc, mask_emb, DFlash2WeightFormat::Bf16)
            .expect("load BF16 DFlash2Model");
        assert!(!bf16_model.config().is_causal);
        assert_eq!(bf16_model.backbone_len(1), block_size as u32);
        assert_eq!(bf16_model.backbone_len(2), block_size as u32);
        assert_eq!(bf16_model.backbone_len(3), block_size as u32);
        if !bf16_model.has_gpu_selector() {
            return;
        }

        // Proposing drafts=2 vs drafts=3 on bidirectional block_size=4 must produce identical
        // prefix tokens because the 5-layer backbone runs at full `block_size=4`.
        let mut s_full = bf16_model
            .new_session(&ctx, vocab as u32)
            .expect("session full");
        s_full
            .push_captured_flat(&ctx_rows_step1)
            .expect("push full");
        let ids_full = ctx
            .alloc_zeroed_buffer(block_size * 4, tensa_qwen4_backend::Placement::Host)
            .expect("ids full");
        let mut b_full = ctx
            .begin(tensa_qwen4_backend::BatchOptions {
                concurrent: true,
                caller_keeps_alive: true,
            })
            .expect("batch full");
        bf16_model
            .encode_propose_into(
                &ctx,
                &pipes,
                &mut b_full,
                &mut s_full,
                11,
                &anchor_emb,
                &lm_head,
                None,
                Some(ids_full.view()),
                3,
                crate::engine::mtp::SamplingConfig::default(),
                0,
            )
            .expect("encode full");
        b_full.commit_and_wait().expect("wait full");
        let mut v_full = vec![0_i32; 4];
        ids_full.read_into(&mut v_full).expect("read full");
        assert_eq!(v_full[0], 11);

        let mut s_sub = bf16_model
            .new_session(&ctx, vocab as u32)
            .expect("session sub");
        s_sub.push_captured_flat(&ctx_rows_step1).expect("push sub");
        let ids_sub = ctx
            .alloc_zeroed_buffer(block_size * 4, tensa_qwen4_backend::Placement::Host)
            .expect("ids sub");
        let mut b_sub = ctx
            .begin(tensa_qwen4_backend::BatchOptions {
                concurrent: true,
                caller_keeps_alive: true,
            })
            .expect("batch sub");
        bf16_model
            .encode_propose_into(
                &ctx,
                &pipes,
                &mut b_sub,
                &mut s_sub,
                11,
                &anchor_emb,
                &lm_head,
                None,
                Some(ids_sub.view()),
                2,
                crate::engine::mtp::SamplingConfig::default(),
                0,
            )
            .expect("encode sub");
        b_sub.commit_and_wait().expect("wait sub");
        let mut v_sub = vec![0_i32; 3];
        ids_sub.read_into(&mut v_sub).expect("read sub");
        assert_eq!(
            &v_sub[..3],
            &v_full[..3],
            "bidirectional DFlash2 must produce identical prefix tokens regardless of drafts slice"
        );

        // Verify stochastic `walk_sampled` emits valid normalized sparse `q` distributions matching
        // `s_draft_ids` and `s_probs`!
        let mut s_stoch = bf16_model
            .new_session(&ctx, vocab as u32)
            .expect("session stoch");
        s_stoch
            .push_captured_flat(&ctx_rows_step1)
            .expect("push stoch");
        let ids_stoch = ctx
            .alloc_zeroed_buffer(block_size * 4, tensa_qwen4_backend::Placement::Host)
            .expect("ids stoch");
        let mut b_stoch = ctx
            .begin(tensa_qwen4_backend::BatchOptions {
                concurrent: true,
                caller_keeps_alive: true,
            })
            .expect("batch stoch");
        let stoch_cfg = crate::engine::mtp::SamplingConfig {
            temperature: 0.7,
            top_p: 0.9,
            min_p: 0.05,
            top_k: 12,
            ..crate::engine::mtp::SamplingConfig::default()
        };
        bf16_model
            .encode_propose_into(
                &ctx,
                &pipes,
                &mut b_stoch,
                &mut s_stoch,
                11,
                &anchor_emb,
                &lm_head,
                None,
                Some(ids_stoch.view()),
                3,
                stoch_cfg,
                0x1234_5678,
            )
            .expect("encode stoch");
        b_stoch.commit_and_wait().expect("wait stoch");
        let mut v_stoch = vec![0_i32; 4];
        ids_stoch.read_into(&mut v_stoch).expect("read v_stoch");
        let mut d_ids = vec![0_u32; 3];
        s_stoch
            .s_draft_ids
            .read_into(&mut d_ids)
            .expect("read d_ids");
        let mut probs = vec![0.0_f32; 3];
        s_stoch.s_probs.read_into(&mut probs).expect("read probs");
        let mut dist_raw = vec![[0_u32; 2]; 3 * super::DFLASH2_SPARSE_M];
        s_stoch
            .s_draft_dist
            .read_into(&mut dist_raw)
            .expect("read dist");
        assert_eq!(v_stoch[0], 11);
        for p in 0..3 {
            assert_eq!(v_stoch[1 + p].cast_unsigned(), d_ids[p]);
            let mut sum_q = 0.0_f32;
            let mut found_q = 0.0_f32;
            for m in 0..super::DFLASH2_SPARSE_M {
                let [tok, bits] = dist_raw[p * super::DFLASH2_SPARSE_M + m];
                if tok != u32::MAX {
                    let qp = f32::from_bits(bits);
                    assert!(qp > 0.0 && qp <= 1.0 + 1e-5);
                    sum_q += qp;
                    if tok == d_ids[p] {
                        found_q = qp;
                    }
                }
            }
            assert!(
                (sum_q - 1.0).abs() < 1e-4,
                "sparse q sum at pos {p} must be 1.0, got {sum_q}"
            );
            assert!(
                found_q > 0.0 && found_q <= 1.0 + 1e-5,
                "chosen token {} missing from sparse q at pos {p}",
                d_ids[p]
            );
            assert!(
                probs[p] > 0.0 && probs[p] <= 1.0 + 1e-5,
                "intrinsic confidence prob out of bounds at pos {p}: {}",
                probs[p]
            );
        }
    }

    #[test]
    fn test_should_build_best_first_tree_w8_and_walk_branches() {
        // 1. Confident lattice must degenerate to a zero-overhead linear chain!
        let mut cands = vec![0_u32; 4 * 16];
        let mut lps = vec![-1e30_f32; 4 * 16 * 16];
        for s in 0..4 {
            cands[s * 16] = (100 + s) as u32;
            cands[s * 16 + 1] = (200 + s) as u32;
            for p in 0..16 {
                lps[(s * 16 + p) * 16] = (0.95_f32).ln();
                lps[(s * 16 + p) * 16 + 1] = (0.05_f32).ln();
            }
        }
        let chain = super::build_best_first_tree_w8(42, &cands, &lps, 4, 2, 4);
        assert!(chain.is_chain());
        assert_eq!(chain.tokens, vec![42, 100, 101, 102, 103]);

        // 2. Ambiguous root (0.55 vs 0.45) must fork and lay out main path first!
        let mut lps2 = vec![-1e30_f32; 4 * 16 * 16];
        lps2[0] = (0.55_f32).ln();
        lps2[1] = (0.45_f32).ln();
        // Both root children have confident single continuations (0.90)
        lps2[16 * 16] = (0.90_f32).ln();
        lps2[(16 + 1) * 16 + 1] = (0.90_f32).ln();
        lps2[32 * 16] = (0.90_f32).ln();
        let tree = super::build_best_first_tree_w8(42, &cands, &lps2, 3, 2, 4);
        assert!(!tree.is_chain());
        assert_eq!(tree.width(), 5);
        // Main path 42 -> 100 -> 101 -> 102 occupies rows 0, 1, 2, 3 contiguously;
        // side branch 42 -> 200 occupies row 4 (parent == 0)!
        assert_eq!(tree.tokens[0], 42);
        assert_eq!(tree.tokens[1], 100);
        assert_eq!(tree.parent[1], 0);
        assert_eq!(tree.parent[2], 1);
        assert_eq!(tree.tokens[4], 200);
        assert_eq!(tree.parent[4], 0);
        assert_eq!(tree.depth[4], 1);
        assert_eq!(tree.anc_mask[4], (1 << 0) | (1 << 4));

        // Main-chain accept requires NO KV compaction!
        let preds_main = [100_u32, 101, 999, 0, 0];
        let (rows_m, bonus_m) = tree.walk(&preds_main);
        assert_eq!(rows_m, vec![0, 1, 2]);
        assert_eq!(bonus_m, 999);
        assert!(!tree.commit_meta(&rows_m).1);

        // Side-branch accept (42 -> 200, then bonus 777) flags KV compaction!
        let preds_side = [200_u32, 0, 0, 0, 777];
        let (rows_s, bonus_s) = tree.walk(&preds_side);
        assert_eq!(rows_s, vec![0, 4]);
        assert_eq!(bonus_s, 777);
        let (meta_s, needs_compact) = tree.commit_meta(&rows_s);
        assert!(needs_compact);
        assert_eq!(meta_s.accepted_len, 2);
        assert_eq!(&meta_s.accepted_rows[..2], &[0, 4]);
    }

    #[test]
    fn test_should_run_concurrent_multi_slot_dflash2_proposals_without_cross_contamination() {
        let h = 128_usize;
        let inter = 256_usize;
        let num_layers = 2_usize;
        let nq = 4_usize;
        let nk = 2_usize;
        let hd = 32_usize;
        let q_dim = nq * hd;
        let kv_dim = nk * hd;
        let vocab = 256_usize;
        let block_size = 4_usize;
        let window = 16_usize;
        let ks = 2_usize;
        let gs = 32_usize;
        let dyn_dim = 2 * ks * (h / gs);
        let rank = 64_usize;
        let top_k = 8_usize;
        let target_layers = [1_usize, 5_usize];
        let concat_dim = target_layers.len() * h;

        let dir = std::env::temp_dir().join(format!(
            "tensa-dflash2-batched-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let _guard = TempDirGuard(dir.clone());

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": nq,
            "num_key_value_heads": nk,
            "head_dim": hd,
            "vocab_size": vocab,
            "block_size": block_size,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "dflash_config": {
                "target_layer_ids": target_layers,
                "mask_token_id": 7,
                "sliding_window": window,
                "conv_kernel_size": ks,
                "conv_group_size": gs,
                "selector_rank": rank,
                "selector_top_k": top_k,
                "is_causal": true
            }
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg_json).expect("serialize"),
        )
        .expect("write config");

        let mut rng = 0xB47C_4ED0_0001_u64;
        let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let u = ((rng >> 40) as f32) / ((1_u32 << 24) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_t = |name: &str, shape: Vec<usize>, vals: &[f32]| {
            tensors.push((name.to_owned(), shape, bf16_bytes(vals)));
        };
        push_t(
            "fc.weight",
            vec![h, concat_dim],
            &rand_vec(h * concat_dim, 0.15),
        );
        push_t("hidden_norm.weight", vec![h], &vec![1.0_f32; h]);
        push_t("norm.weight", vec![h], &vec![1.0_f32; h]);
        push_t(
            "candidate_selector.hidden_projection.weight",
            vec![rank, h],
            &rand_vec(rank * h, 0.15),
        );
        push_t(
            "candidate_selector.predecessor_codebook",
            vec![vocab, rank],
            &rand_vec(vocab * rank, 0.2),
        );
        push_t(
            "candidate_selector.successor_codebook",
            vec![vocab, rank],
            &rand_vec(vocab * rank, 0.2),
        );
        for l in 0..num_layers {
            let p = |s: &str| format!("layers.{l}.{s}");
            push_t(&p("input_layernorm.weight"), vec![h], &vec![1.0_f32; h]);
            push_t(
                &p("post_attention_layernorm.weight"),
                vec![h],
                &vec![1.0_f32; h],
            );
            push_t(
                &p("attention_conv.base_kernel"),
                vec![2, ks, h],
                &rand_vec(2 * ks * h, 0.1),
            );
            push_t(
                &p("attention_conv.kernel_projection.weight"),
                vec![dyn_dim, h],
                &rand_vec(dyn_dim * h, 0.1),
            );
            push_t(
                &p("mlp_conv.base_kernel"),
                vec![2, ks, h],
                &rand_vec(2 * ks * h, 0.1),
            );
            push_t(
                &p("mlp_conv.kernel_projection.weight"),
                vec![dyn_dim, h],
                &rand_vec(dyn_dim * h, 0.1),
            );
            push_t(
                &p("self_attn.q_proj.weight"),
                vec![q_dim, h],
                &rand_vec(q_dim * h, 0.15),
            );
            push_t(
                &p("self_attn.k_proj.weight"),
                vec![kv_dim, h],
                &rand_vec(kv_dim * h, 0.15),
            );
            push_t(
                &p("self_attn.v_proj.weight"),
                vec![kv_dim, h],
                &rand_vec(kv_dim * h, 0.15),
            );
            push_t(
                &p("self_attn.o_proj.weight"),
                vec![h, q_dim],
                &rand_vec(h * q_dim, 0.15),
            );
            push_t(&p("self_attn.q_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
            push_t(&p("self_attn.k_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
            push_t(
                &p("mlp.gate_proj.weight"),
                vec![inter, h],
                &rand_vec(inter * h, 0.15),
            );
            push_t(
                &p("mlp.up_proj.weight"),
                vec![inter, h],
                &rand_vec(inter * h, 0.15),
            );
            push_t(
                &p("mlp.down_proj.weight"),
                vec![h, inter],
                &rand_vec(h * inter, 0.15),
            );
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), s.clone(), b.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed);

        let tc: TextConfig = serde_json::from_value(serde_json::json!({
            "hidden_size": h,
            "num_hidden_layers": 10,
            "vocab_size": vocab,
            "num_attention_heads": nq,
            "num_key_value_heads": nk,
            "head_dim": hd,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "rms_norm_eps": 1e-6,
            "hc_count": 4,
            "hc_lowrank_dim": 64
        }))
        .expect("parse TextConfig");

        let Ok(ctx) = DefaultBackend::open() else {
            return;
        };
        let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
        let lm_w = bf16_bytes(&quant_bf16_vec(&rand_vec(vocab * h, 0.4)));
        let lm_head = LinearWeight::Raw(
            QuantWeight::from_bf16_bytes(&ctx, &lm_w, vocab, h, 8, 64).expect("lm_head"),
        );
        let model = DFlash2Model::load(
            &ctx,
            &dir,
            &tc,
            rand_vec(h, 0.3),
            DFlash2WeightFormat::Mxfp4,
        )
        .expect("load DFlash2");

        // Create 4 distinct slots with distinct prompt features, anchors, and sampling configs.
        let slot_ctxs: Vec<Vec<f32>> = (0..4)
            .map(|i| rand_vec((3 + i) * concat_dim, 0.25))
            .collect();
        let slot_embs: Vec<Vec<f32>> = (0..4).map(|_| rand_vec(h, 0.3)).collect();
        let slot_anchors = [11_u32, 37, 89, 145];
        let slot_samps = [
            crate::engine::mtp::SamplingConfig::default(),
            crate::engine::mtp::SamplingConfig {
                temperature: 0.7,
                top_p: 0.9,
                ..crate::engine::mtp::SamplingConfig::default()
            },
            crate::engine::mtp::SamplingConfig::default(),
            crate::engine::mtp::SamplingConfig {
                temperature: 1.0,
                top_p: 0.95,
                ..crate::engine::mtp::SamplingConfig::default()
            },
        ];

        // 1. Solo reference runs (independent per slot)
        let mut solo_ids = Vec::new();
        for i in 0..4 {
            let mut s = model.new_session(&ctx, vocab as u32).expect("solo sess");
            s.push_captured_flat(&slot_ctxs[i]).expect("push");
            let mut b = ctx.begin_concurrent_batch(true).expect("batch");
            model
                .encode_propose_into(
                    &ctx,
                    &pipes,
                    &mut b,
                    &mut s,
                    slot_anchors[i],
                    &slot_embs[i],
                    &lm_head,
                    None,
                    None,
                    2,
                    slot_samps[i],
                    0x5000 + (i as u32),
                )
                .expect("solo encode");
            b.commit_and_wait().expect("wait");
            let mut ids = [0_u32; 2];
            s.s_draft_ids.read_into(&mut ids).expect("read");
            solo_ids.push(ids);
        }

        // 2. Concurrent B=4 batched run inside ONE shared GPU command buffer!
        let mut batched_sessions: Vec<_> = (0..4)
            .map(|i| {
                let mut s = model.new_session(&ctx, vocab as u32).expect("batch sess");
                s.push_captured_flat(&slot_ctxs[i]).expect("push");
                s
            })
            .collect();
        let mut b_all = ctx.begin_concurrent_batch(true).expect("shared batch");
        for (i, s) in batched_sessions.iter_mut().enumerate() {
            model
                .encode_propose_into(
                    &ctx,
                    &pipes,
                    &mut b_all,
                    s,
                    slot_anchors[i],
                    &slot_embs[i],
                    &lm_head,
                    None,
                    None,
                    2,
                    slot_samps[i],
                    0x5000 + (i as u32),
                )
                .expect("batched encode");
        }
        b_all.commit_and_wait().expect("wait shared");
        for (i, s) in batched_sessions.iter().enumerate() {
            let mut ids = [0_u32; 2];
            s.s_draft_ids.read_into(&mut ids).expect("read");
            assert_eq!(
                ids, solo_ids[i],
                "batched DFlash2 slot {i} diverged from solo reference (cross-slot contamination!)"
            );
        }
    }

    #[test]
    fn test_should_adaptively_suspend_and_recover_batched_dflash2() {
        let mut ctrl = super::AdaptiveDFlash2Controller::new(None);
        assert_eq!(ctrl.choose_k(4, 2), 2);
        assert_eq!(ctrl.choose_k(1, 2), 0);
        assert_eq!(ctrl.choose_k(9, 2), 0);

        // Sustained high-entropy burst (0% acceptance at B=4) suspends Batched DFlash2.
        for _ in 0..20 {
            ctrl.observe(0, 8, 4, 25.0);
        }
        assert_eq!(ctrl.choose_k(4, 2), 0);
        assert!(ctrl.ewma_tps(4).is_some());
        // Independent bucket B=8 stays active until observed directly.
        assert_eq!(ctrl.choose_k(8, 2), 2);

        // After 31 more suspended calls (32 total), controller probes DFlash2 again.
        for _ in 0..30 {
            assert_eq!(ctrl.choose_k(4, 2), 0);
        }
        assert_eq!(ctrl.choose_k(4, 2), 2);
        // Strong probe acceptance re-enables Batched DFlash2 immediately.
        ctrl.observe(6, 8, 4, 22.0);
        assert_eq!(ctrl.choose_k(4, 2), 2);
        assert!(ctrl.ewma_accept(4) > 0.7);
    }
}
