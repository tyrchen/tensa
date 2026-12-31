use tensa_qwen4_backend::Backend;

use crate::engine::{nvme_store::NvmeColdStore, paged_kv::PageTable};

/// Per-layer native GPU state slot.
#[derive(Debug)]
pub enum LayerCache<B: Backend> {
    /// Gated DeltaNet single-copy FP32 recurrent state (halved from 120 -> 60 MiB/session via
    /// [`VerifyTrace::gdn`] staging!) + ping-pong conv1d state (+ optional Layer-1 PLE state).
    DeltaNet {
        /// Ping-pong causal conv1d state `[2]` of `[conv_k - 1, conv_dim]` (BF16).
        conv_state: [B::Buffer; 2],
        /// Active index (`0` or `1`) in `conv_state`.
        conv_active: usize,
        /// Single-copy FP32 recurrent matrix `[Hv, Dv, Dk]` (updated in-place during
        /// decode/prefill and swapped O(1) with `VerifyTrace::rec_next` on full MTP accept!).
        recurrent_state: B::Buffer,
        /// Optional PLE dilated conv state ping-pong `[2]` of `[(ple_k - 1) * ngram_size, HC*D]`.
        ple_conv_state: Option<[B::Buffer; 2]>,
        /// Optional PLE rolling n-gram token tail ping-pong `[2]` of `[ngram_size - 1]` (I32).
        ple_ngram_tail: Option<[B::Buffer; 2]>,
        /// Active ping-pong index (`0` or `1`) for PLE states.
        ple_active: usize,
    },
    /// QSA pre-allocated KV cache (`[HK, max_ctx, D]` BF16) + compact sparse `IndexerCache`.
    Qsa {
        /// Key cache `[HK, max_ctx, D]` (BF16).
        k_cache: B::Buffer,
        /// Value cache `[HK, max_ctx, D]` (BF16).
        v_cache: B::Buffer,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer compressed block keys `[max_blocks, idx_head_dim]` (BF16).
        block_keys: B::Buffer,
        /// Maximum token capacity along time axis.
        max_ctx: u32,
        /// Number of valid KV tokens currently stored.
        offset: u32,
    },
    /// Frozen symmetric-INT8 compressed QSA KV snapshot stored inside `PrefixCache`
    /// (`clade:DES-477` V4-P3). Cuts KV RAM by `>= 2x` (plus trims `max_ctx - offset` slack);
    /// transparently GPU-dequantized into live BF16 `LayerCache::Qsa` on `clone_on_gpu`!
    QsaFrozenQ8 {
        /// Quantized key cache `[HK, offset, D]` (`i8`).
        k_i8: B::Buffer,
        /// Quantized value cache `[HK, offset, D]` (`i8`).
        v_i8: B::Buffer,
        /// Per-(head, token) symmetric FP32 key scales `[HK, offset]`.
        k_scales: B::Buffer,
        /// Per-(head, token) symmetric FP32 value scales `[HK, offset]`.
        v_scales: B::Buffer,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer compressed block keys `[max_blocks, idx_head_dim]` (BF16).
        block_keys: B::Buffer,
        /// Original live `max_ctx` capacity before compression.
        orig_max_ctx: u32,
        /// Exact number of valid compressed KV tokens stored.
        offset: u32,
    },
    /// Paged QSA KV hot pool (`[HK, hot_tokens, D]` BF16) + compact sparse `IndexerCache` +
    /// host/GPU logical->physical page table (`clade:DES-458`, Phase 1).
    QsaPaged {
        /// Key hot-pool cache `[HK, hot_tokens, D]` (BF16).
        k_pool: B::Buffer,
        /// Value hot-pool cache `[HK, hot_tokens, D]` (BF16).
        v_pool: B::Buffer,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer compressed block keys `[max_blocks, idx_head_dim]` (BF16).
        block_keys: B::Buffer,
        /// Reusable host-visible write-slot buffer `[MAX_PAGED_WRITE_SLOTS]` (`u32`).
        dst_slots_buf: B::Buffer,
        /// Reusable host-visible logical->physical page map `[num_logical_pages]` (`i32`).
        page_table_buf: B::Buffer,
        /// Host-side page table, clock-LRU eviction, dirty tracking, and per-step pinning.
        page_table: PageTable,
        /// Number of valid logical KV tokens currently stored.
        offset: u32,
    },
    /// Paged Group-32 Q4 QSA KV hot pool (`40 KiB/page` for `HK=2, D=256`) + INT8 split
    /// `IndexerCache` (`block_keys_i8` + `block_scales`) (`clade:DES-458`,
    /// Phase 2).
    QsaPagedQ4 {
        /// Contiguous Q4 physical page pool (`[hot_pages, page_bytes]`).
        kv_pool: B::Buffer,
        /// Exact byte size of one physical 64-token Q4 page (`40,960` for `HK=2, D=256`).
        page_bytes: usize,
        /// Sparse indexer trailing partial keys `[r, idx_head_dim]` (BF16).
        pending_k: B::Buffer,
        /// Sparse indexer INT8 compressed block keys `[max_blocks, idx_head_dim]` (`i8`).
        block_keys_i8: B::Buffer,
        /// Sparse indexer per-block symmetric scales `[max_blocks]` (`bf16`).
        block_scales: B::Buffer,
        /// Reusable host-visible write-slot buffer `[MAX_PAGED_WRITE_SLOTS]` (`u32`).
        dst_slots_buf: B::Buffer,
        /// Reusable host-visible logical->physical page map `[num_logical_pages]` (`i32`).
        page_table_buf: B::Buffer,
        /// Host-side page table, clock-LRU eviction, dirty tracking, and per-step pinning.
        page_table: PageTable,
        /// Optional NVMe cold page store for [`QsaKvMode::PagedQ4Nvme`] (`< 1 GiB` at 1M tokens).
        cold_store: Option<NvmeColdStore>,
        /// Number of valid logical KV tokens currently stored.
        offset: u32,
    },
}

impl<B: Backend> LayerCache<B> {
    /// Returns the valid logical KV token count if this is a QSA layer (`Qsa`, `QsaPaged`, or
    /// `QsaPagedQ4`).
    #[must_use]
    pub const fn qsa_offset(&self) -> Option<u32> {
        match self {
            Self::Qsa { offset, .. }
            | Self::QsaFrozenQ8 { offset, .. }
            | Self::QsaPaged { offset, .. }
            | Self::QsaPagedQ4 { offset, .. } => Some(*offset),
            Self::DeltaNet { .. } => None,
        }
    }

    /// Returns a mutable reference to the valid logical KV token count if this is a QSA layer.
    #[must_use]
    pub const fn qsa_offset_mut(&mut self) -> Option<&mut u32> {
        match self {
            Self::Qsa { offset, .. }
            | Self::QsaFrozenQ8 { offset, .. }
            | Self::QsaPaged { offset, .. }
            | Self::QsaPagedQ4 { offset, .. } => Some(offset),
            Self::DeltaNet { .. } => None,
        }
    }
}

/// Rolling host-side tail of committed target captured features (`<= sliding_window - 1` tokens)
/// attached to [`ModelCache`] so `PrefixCache` hits and `/v1/state/*` forks resume DFlash2
/// parallel speculative decoding immediately without re-prefilling (`clade:DES-474` Phase 5).
#[derive(Debug, Clone)]
pub struct DFlash2TailContext {
    /// Width of one concatenated multi-layer captured feature vector (`C * D`, e.g. `10,240`).
    pub concat_dim: usize,
    /// Flattened BF16 captured features for the last `len <= sliding_window - 1` committed tokens.
    pub bf16_features: Vec<u16>,
    /// Most recent committed token IDs for DFlash2 candidate-selector n-gram history.
    pub recent_tokens: Vec<u32>,
    /// `ModelCache::processed_tokens` value this tail context is aligned to.
    pub aligned_processed: u32,
}

impl DFlash2TailContext {
    /// Creates an empty tail context for a DFlash2 model with concatenated feature width
    /// `concat_dim`.
    #[must_use]
    pub const fn new(concat_dim: usize) -> Self {
        Self {
            concat_dim,
            bf16_features: Vec::new(),
            recent_tokens: Vec::new(),
            aligned_processed: 0,
        }
    }

    /// Appends committed BF16 feature rows (`[rows * concat_dim]`) and trims to the last
    /// `max_rows`.
    pub fn push_features(&mut self, rows_bf16: &[u16], max_rows: usize) {
        if self.concat_dim == 0 || max_rows == 0 || rows_bf16.is_empty() {
            return;
        }
        self.bf16_features.extend_from_slice(rows_bf16);
        let max_elems = max_rows.saturating_mul(self.concat_dim);
        if self.bf16_features.len() > max_elems {
            let drop_elems = self.bf16_features.len() - max_elems;
            self.bf16_features.drain(..drop_elems);
        }
    }

    /// Appends committed token IDs and trims to the last `max_tokens`.
    pub fn push_tokens(&mut self, toks: &[u32], max_tokens: usize) {
        if max_tokens == 0 || toks.is_empty() {
            return;
        }
        self.recent_tokens.extend_from_slice(toks);
        if self.recent_tokens.len() > max_tokens {
            let drop_n = self.recent_tokens.len() - max_tokens;
            self.recent_tokens.drain(..drop_n);
        }
    }
}
