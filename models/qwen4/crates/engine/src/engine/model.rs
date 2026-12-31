//! Complete `#![forbid(unsafe_code)]` 40-layer `Qwen4Model`, generic over the GPU backend
//! (`clade:DES-398` Phase M2, `clade:DES-439`).
//!
//! Encodes all 40 decoder layers (30 Gated DeltaNet, 10 QSA, Layer-1 PLE, 81 Hyper-Connections,
//! 40 End-to-End Fused 256-Expert MoE, 6-bit `lm_head`, and GPU Argmax) into **ONE single
//! command list** (one `MTLComputeCommandEncoder` on Metal) over pre-allocated static
//! [`crate::engine::Scratch`] slots, achieving `< 0.2 ms` host CPU encoding per token and zero
//! per-step GPU allocations.

use std::{
    collections::HashMap,
    ops::ControlFlow,
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use half::bf16;
use tensa_qwen4_backend::{
    Backend, BackendError, BatchOptions, BatchedMtpSampleParams, BatchedSampleSlotDesc,
    CommandList, DFlashCaptureParams, DeviceBuffer, DeviceCaps, DeviceView, EmbedParams, GdnParams,
    GdnVarlenPrefillSlotDesc, GgufMoeWeight, HcMixParams, HcNormParams, IndexerMropeParams,
    IndexerParams, IndexerRopeOffsetParams, KernelEncoder, MTP_SPARSE_DIST_M, MarlinWeight,
    MoeParams, MxfpFormat, MxfpWeight, PendingWork, Placement, PleGateParams, PleHashParams,
    QsaDenseIdxParams, QsaMropeParams, QsaParams, QsaRemapParams, QsaRopeOffsetParams, QuantWeight,
    Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, Qwen4WeightsExt, RequantParams, ResidencySet,
    SafetensorsRepo, SpecTreeMetaW8, SpecTreeSampleW8, TreeDeltaPenaltyParams, VisionScatterParams,
    should_requantize_shared_tensor,
};

use crate::{
    core::{DenseBits, PagedKvPolicy, PleBits, SamplingParams, VocabFilter},
    engine::accelerator::{
        DEFAULT_SOLO_PREFILL_WINDOW_CHUNKS, PrefillAccelerator, PrefillAcceleratorFactory,
        Qwen4PrefillContext, cache_allows_prefill_accelerator, finalize_pending_accelerator,
    },
};

/// Views for exact GPU Leviathan rejection sampling + bonus draw inside `encode_forward_core`
/// (`clade:DES-476` P1).
pub(crate) struct DFlashLeviathanViews<'a, B: Backend> {
    pub(crate) slot_descs: B::View<'a>,
    pub(crate) draft_ids: B::View<'a>,
    pub(crate) draft_dist: B::View<'a>,
    pub(crate) out_accepted: B::View<'a>,
    pub(crate) sparse_m: u32,
}

/// Views for exact GPU lossless multi-branch tree verification (`W <= 8`,
/// `clade:DES-477` V4-P2, `clade:DES-478` V5-P1 with optional per-node grammar bitmasks and
/// exact ancestor-incremental history penalties).
pub(crate) struct DFlashTreeSampleViews<'a, B: Backend> {
    pub(crate) slot_descs: B::View<'a>,
    pub(crate) params: SpecTreeSampleW8,
    /// Optional per-node grammar masks `(flattened [W, mask_words], mask_words, row_mask_bits)`.
    pub(crate) tree_masks: Option<(B::View<'a>, u32, u8)>,
    /// Optional exact ancestor-incremental penalty descriptor for nodes `1..W`.
    pub(crate) tree_delta_penalties: Option<TreeDeltaPenaltyParams>,
}

/// Deferred target-cache commit/rollback carried between consecutive DFlash2 verify rounds
/// (overlapped concurrently with the next round's DFlash2 draft pass for 0.00 ms net latency!).
#[derive(Debug, Clone)]
pub(crate) enum PendingDFlashCommit {
    /// Partial chain verify accept (`committed_len = accepted + 1`).
    Chain(u32),
    /// Equal-width `W <= 8` tree verify commit (`clade:DES-476` P3): replays GDN/PLE along
    /// `meta.accepted_rows`, compacts QSA KV in-place when `needs_kv_compact`, and updates QSA
    /// indexer `pending_k`/`block_keys`.
    Tree {
        meta: SpecTreeMetaW8,
        prev_qsa_offsets: Vec<u32>,
        needs_kv_compact: bool,
    },
}

use crate::engine::{
    cache::{GdnStateDtype, LayerCache, MAX_PAGED_WRITE_SLOTS, ModelCache, Scratch, VerifyTrace},
    config::{NgramLayout, Qwen4Config, TextConfig},
    dflash2::{
        DFLASH2_MAX_BLOCK, DFLASH2_SPARSE_M, DFlash2Config, DFlash2Model, DFlash2Session,
        DraftProposal, dflash2_dir_from_env,
    },
    disk_ple::{DiskPleTable, ple_disk_from_env},
    error::{EngineError, Result},
    expert_cache::{
        ExpertCacheStats, ExpertSlabCache, LayerExpertDiskLayout, expert_cache_mib_from_env,
    },
    lora::{LoraAdapter, LoraBoundSlice, LoraProjectionHook, LoraTargetModule, lora_dir_from_env},
    mtp::{
        GrammarDriver, MtpHead, MtpReport, PromptLookupDrafter, SamplingConfig,
        StreamGenerationStats, matched_draft_len,
    },
    paged_kv::{PAGE_MASK, PAGE_SHIFT, PAGE_TOKENS, PagePartitionPlan, PagedKvConfig, QsaKvMode},
    session::{StreamSession, StreamStepOutcome},
    snapshot::{
        LoadedSnapshot, ModelFingerprint, SavedSnapshotInfo, default_snapshot_dir,
        delete_cache_snapshot, list_cache_snapshots, load_cache_snapshot, save_cache_snapshot,
    },
    vision::{LazyVisionTower, MultimodalChunkInput, MultimodalQsaView},
    vocab::{ModelLoadOptions, VocabProjectionMap, build_zh_en_vocab_keep_ids},
};

/// Device-side repetition-penalty inputs: unique token IDs, their occurrence counts, and the
/// number of unique tokens.
pub(crate) type PenaltyBuffers<B> = (<B as Backend>::Buffer, <B as Backend>::Buffer, u32);

/// Generation telemetry.
#[derive(Debug, Clone)]
pub struct GenReport {
    /// Generated token IDs (excluding prompt).
    pub token_ids: Vec<u32>,
    /// Prompt length processed.
    pub prompt_tokens: usize,
    /// Time to first token (seconds).
    pub ttft_secs: f64,
    /// Steady-state decode elapsed seconds (after token 0).
    pub decode_secs: f64,
    /// Mean CPU command-encoding time per decode step in microseconds.
    pub mean_encode_us: f64,
}

impl GenReport {
    /// Steady-state decode throughput in tokens/sec.
    #[must_use]
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n = self.token_ids.len().saturating_sub(1);
        if n == 0 || self.decode_secs <= 0.0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            (n as f64) / self.decode_secs
        }
    }
}

/// Linear projection weight stored in MLX raw affine format, SM80+ Marlin Zero-SMEM MMA format
/// (`marlin_ops.cu`), or OCP MXFP4/MXFP8/Int4Row micro-scaling format (`mxfp_nax.metal`).
#[derive(Debug)]
pub(crate) enum LinearWeight<B: Backend> {
    Raw(QuantWeight<B>),
    Marlin(MarlinWeight<B>),
    Mxfp(MxfpWeight<B>),
}

impl<B: Backend> LinearWeight<B> {
    #[inline]
    pub(crate) const fn bits(&self) -> u32 {
        match self {
            Self::Raw(q) => q.bits,
            Self::Marlin(m) => m.bits,
            Self::Mxfp(m) => match m.format {
                MxfpFormat::Mxfp8 => 8,
                MxfpFormat::Native | MxfpFormat::Mxfp4 | MxfpFormat::Int4Row => 4,
            },
        }
    }

    #[inline]
    pub(crate) fn len_bytes(&self) -> usize {
        match self {
            Self::Raw(q) => q.w_q.len_bytes() + q.scales.len_bytes() + q.biases.len_bytes(),
            Self::Marlin(m) => m.w_marlin.len_bytes() + m.sb_marlin.len_bytes(),
            Self::Mxfp(m) => m.total_bytes(),
        }
    }

    #[inline]
    pub(crate) const fn out_dim(&self) -> u32 {
        match self {
            Self::Raw(q) => q.out_dim,
            Self::Marlin(m) => m.out_dim,
            Self::Mxfp(m) => m.out_dim,
        }
    }

    #[inline]
    pub(crate) fn as_raw_mut(&mut self) -> Option<&mut QuantWeight<B>> {
        match self {
            Self::Raw(q) => Some(q),
            Self::Marlin(_) | Self::Mxfp(_) => None,
        }
    }

    #[inline]
    pub(crate) fn push_buffers<'a>(&'a self, v: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Raw(q) => {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
            Self::Marlin(m) => {
                v.push(&m.w_marlin);
                v.push(&m.sb_marlin);
            }
            Self::Mxfp(m) => {
                v.push(&m.w_q);
                v.push(&m.scales);
            }
        }
    }

    #[inline]
    pub(crate) fn encode_matmul(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        match self {
            Self::Raw(q) => Ok(pipes.qmv_or_qmm(batch, x, q.as_view(), y, m)?),
            Self::Marlin(mw) => Ok(pipes.qmm_marlin(batch, x, mw.as_view(), y, m)?),
            Self::Mxfp(mx) => Ok(pipes.mxfp_matmul(batch, x, mx.as_view(), y, m)?),
        }
    }
}

/// Routed 256-expert MoE weights stored either as 3 separate MLX stacks (`gate`/`up`/`down`) or
/// GPU-repacked SM80+ Marlin paired `gate_up` + `down` stacks (zero extra VRAM).
#[derive(Debug)]
pub(crate) enum MoeRoutedWeights<B: Backend> {
    Raw {
        switch_gate_w: B::Buffer,
        switch_gate_s: B::Buffer,
        switch_gate_b: B::Buffer,
        switch_up_w: B::Buffer,
        switch_up_s: B::Buffer,
        switch_up_b: B::Buffer,
        switch_down_w: B::Buffer,
        switch_down_s: B::Buffer,
        switch_down_b: B::Buffer,
    },
    Marlin {
        gu: MarlinWeight<B>,
        down: MarlinWeight<B>,
    },
    /// OCP MXFP4 (`E2M1` + `UE8M0` per 32 elements) routed 256-expert stacks for Metal 4.1
    /// hardware multi-plane NAX (`S >= 17`) and compact active-expert QMV (`S = 2..16`)
    /// (`clade:DES-474` Phase 2).
    Mxfp4 {
        switch_gate_w: B::Buffer,
        switch_gate_s: B::Buffer,
        switch_up_w: B::Buffer,
        switch_up_s: B::Buffer,
        switch_down_w: B::Buffer,
        switch_down_s: B::Buffer,
    },
    /// Opt-in 3-bit g64 affine routed 256-expert MoE stacks (`TENSA_MOE_BITS=3`,
    /// `clade:DES-477` V4-P5), cutting routed MoE bandwidth by ~22% and wired memory by ~3.6 GiB
    /// while keeping shared experts, attention, GDN, PLE, and `lm_head` at full precision.
    Raw3b {
        switch_gate_w: B::Buffer,
        switch_gate_s: B::Buffer,
        switch_gate_b: B::Buffer,
        switch_up_w: B::Buffer,
        switch_up_s: B::Buffer,
        switch_up_b: B::Buffer,
        switch_down_w: B::Buffer,
        switch_down_s: B::Buffer,
        switch_down_b: B::Buffer,
    },
    /// Bounded SLRU GPU Slab Expert Cache (`clade:RES-236` P0-2): routed expert weights live in
    /// the model's shared [`ExpertSlabCache`] and are paged on demand via 64-bit GPU pointers.
    Paged { layer_idx: usize },
    /// Native packed 3D GGUF expert stacks (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
    /// `IQ4_NL`, `IQ4_XS`) executed directly via `tensa-ops`
    /// [`tensa_qwen4_backend::SharedGgufMoeOps`] with zero load-time re-quantization
    /// (`clade:RFC-176`).
    Gguf {
        gate: GgufMoeWeight<B>,
        up: GgufMoeWeight<B>,
        down: GgufMoeWeight<B>,
    },
}

impl<B: Backend> MoeRoutedWeights<B> {
    pub(crate) fn push_buffers<'a>(&'a self, v: &mut Vec<&'a B::Buffer>) {
        match self {
            Self::Raw {
                switch_gate_w,
                switch_gate_s,
                switch_gate_b,
                switch_up_w,
                switch_up_s,
                switch_up_b,
                switch_down_w,
                switch_down_s,
                switch_down_b,
            }
            | Self::Raw3b {
                switch_gate_w,
                switch_gate_s,
                switch_gate_b,
                switch_up_w,
                switch_up_s,
                switch_up_b,
                switch_down_w,
                switch_down_s,
                switch_down_b,
            } => {
                v.push(switch_gate_w);
                v.push(switch_gate_s);
                v.push(switch_gate_b);
                v.push(switch_up_w);
                v.push(switch_up_s);
                v.push(switch_up_b);
                v.push(switch_down_w);
                v.push(switch_down_s);
                v.push(switch_down_b);
            }
            Self::Marlin { gu, down } => {
                v.push(&gu.w_marlin);
                v.push(&gu.sb_marlin);
                v.push(&down.w_marlin);
                v.push(&down.sb_marlin);
            }
            Self::Mxfp4 {
                switch_gate_w,
                switch_gate_s,
                switch_up_w,
                switch_up_s,
                switch_down_w,
                switch_down_s,
            } => {
                v.push(switch_gate_w);
                v.push(switch_gate_s);
                v.push(switch_up_w);
                v.push(switch_up_s);
                v.push(switch_down_w);
                v.push(switch_down_s);
            }
            Self::Paged { .. } => {}
            Self::Gguf { gate, up, down } => {
                v.push(&gate.data);
                v.push(&up.data);
                v.push(&down.data);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct GatedResidual<B: Backend> {
    pub(crate) hc_norm: B::Buffer,
    pub(crate) down: LinearWeight<B>,
    pub(crate) up: LinearWeight<B>,
    pub(crate) emit_inject: bool,
}

#[derive(Debug)]
pub(crate) struct Gdn<B: Backend> {
    pub(crate) in_proj: LinearWeight<B>,
    pub(crate) splits: [u32; 3],
    pub(crate) conv_w: B::Buffer,
    pub(crate) a_log: B::Buffer,
    pub(crate) dt_bias: B::Buffer,
    pub(crate) norm_w: B::Buffer,
    pub(crate) out_proj: LinearWeight<B>,
    pub(crate) lora_in: Option<Arc<LoraProjectionHook<B>>>,
    pub(crate) lora_out: Option<Arc<LoraProjectionHook<B>>>,
}

impl<B: Backend> Gdn<B> {
    #[inline]
    pub(crate) fn encode_in_proj(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        s: u32,
    ) -> Result<()> {
        self.in_proj.encode_matmul(pipes, batch, x, y, s)?;
        if let Some(hook) = &self.lora_in {
            batch.barrier()?;
            hook.encode_apply(pipes, batch, x, y, s, self.in_proj.out_dim())?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn encode_out_proj(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        s: u32,
    ) -> Result<()> {
        self.out_proj.encode_matmul(pipes, batch, x, y, s)?;
        if let Some(hook) = &self.lora_out {
            batch.barrier()?;
            hook.encode_apply(pipes, batch, x, y, s, self.out_proj.out_dim())?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct Qsa<B: Backend> {
    pub(crate) in_proj: LinearWeight<B>,
    pub(crate) splits: [u32; 3],
    pub(crate) q_norm: B::Buffer,
    pub(crate) k_norm: B::Buffer,
    pub(crate) idx_q_norm: B::Buffer,
    pub(crate) idx_k_norm: B::Buffer,
    pub(crate) o_proj: LinearWeight<B>,
    pub(crate) lora_in: Option<Arc<LoraProjectionHook<B>>>,
    pub(crate) lora_o: Option<Arc<LoraProjectionHook<B>>>,
}

impl<B: Backend> Qsa<B> {
    #[inline]
    pub(crate) fn encode_in_proj(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        s: u32,
    ) -> Result<()> {
        self.in_proj.encode_matmul(pipes, batch, x, y, s)?;
        if let Some(hook) = &self.lora_in {
            batch.barrier()?;
            hook.encode_apply(pipes, batch, x, y, s, self.in_proj.out_dim())?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn encode_o_proj(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        s: u32,
    ) -> Result<()> {
        self.o_proj.encode_matmul(pipes, batch, x, y, s)?;
        if let Some(hook) = &self.lora_o {
            batch.barrier()?;
            hook.encode_apply(pipes, batch, x, y, s, self.o_proj.out_dim())?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) enum Mixer<B: Backend> {
    Gdn(Gdn<B>),
    Qsa(Qsa<B>),
}

#[derive(Debug)]
pub(crate) struct ResidentPleBuffers<B: Backend> {
    pub(crate) mults: B::Buffer,
    pub(crate) head_sizes: B::Buffer,
    pub(crate) head_row_offs: B::Buffer,
    pub(crate) table_w: B::Buffer,
    pub(crate) table_s: B::Buffer,
    pub(crate) table_b: B::Buffer,
    pub(crate) _residency: Option<B::Residency>,
}

pub(crate) enum PleTableRef<'a, B: Backend> {
    Resident(&'a ResidentPleBuffers<B>),
    Disk(&'a DiskPleTable<B>),
}

#[derive(Debug)]
pub(crate) enum PleTable<B: Backend> {
    /// Full GPU-resident concatenated Layer-1 PLE n-gram table (default; ~12.23 GiB at 4-bit).
    Resident(ResidentPleBuffers<B>),
    /// Zero-GPU-resident on-disk `pread` PLE table (`TENSA_PLE_DISK=1` / `--ple-disk`).
    Disk(DiskPleTable<B>),
    /// Fast cold-start progressive PLE (`TENSA_PLE_PROGRESSIVE=1`, `clade:DES-478` V5-P3):
    /// serves immediately via `DiskPleTable + HotPleRowCache` (<10 ms load) while a background
    /// thread streams the full 12.2 GiB PLE table into GPU memory and swaps atomically via
    /// `OnceLock` once ready!
    Progressive {
        disk: DiskPleTable<B>,
        resident: Arc<OnceLock<ResidentPleBuffers<B>>>,
        _loader: Mutex<Option<std::thread::JoinHandle<()>>>,
    },
}

impl<B: Backend> PleTable<B> {
    #[inline]
    pub(crate) fn active_ref(&self) -> PleTableRef<'_, B> {
        match self {
            Self::Resident(r) => PleTableRef::Resident(r),
            Self::Disk(d) => PleTableRef::Disk(d),
            Self::Progressive { disk, resident, .. } => match resident.get() {
                Some(r) => PleTableRef::Resident(r),
                None => PleTableRef::Disk(disk),
            },
        }
    }
}

fn ple_progressive_from_env() -> bool {
    std::env::var("TENSA_PLE_PROGRESSIVE").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

#[derive(Debug)]
pub(crate) struct Ple<B: Backend> {
    pub(crate) table: PleTable<B>,
    pub(crate) head_dim: u32,
    pub(crate) bits: u32,
    pub(crate) group_size: u32,
    pub(crate) num_heads: u32,
    pub(crate) key_proj: QuantWeight<B>,
    pub(crate) value_proj: QuantWeight<B>,
    pub(crate) norm_key: B::Buffer,
    pub(crate) norm_query: B::Buffer,
    pub(crate) norm_conv: B::Buffer,
    pub(crate) conv_w: B::Buffer,
}

#[derive(Debug)]
pub(crate) struct Moe<B: Backend> {
    pub(crate) gate_w: B::Buffer,
    pub(crate) routed: MoeRoutedWeights<B>,
    pub(crate) shared_gate_up: LinearWeight<B>,
    pub(crate) shared_down: LinearWeight<B>,
    pub(crate) shared_gate: QuantWeight<B>,
    pub(crate) lora_shared_gate_up: Option<Arc<LoraProjectionHook<B>>>,
    pub(crate) lora_shared_down: Option<Arc<LoraProjectionHook<B>>>,
}

impl<B: Backend> Moe<B> {
    #[inline]
    pub(crate) fn encode_shared_gate_up(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        s: u32,
    ) -> Result<()> {
        self.shared_gate_up.encode_matmul(pipes, batch, x, y, s)?;
        if let Some(hook) = &self.lora_shared_gate_up {
            batch.barrier()?;
            hook.encode_apply(pipes, batch, x, y, s, self.shared_gate_up.out_dim())?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn encode_shared_down(
        &self,
        pipes: &Qwen4Kernels<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        s: u32,
    ) -> Result<()> {
        self.shared_down.encode_matmul(pipes, batch, x, y, s)?;
        if let Some(hook) = &self.lora_shared_down {
            batch.barrier()?;
            hook.encode_apply(pipes, batch, x, y, s, self.shared_down.out_dim())?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct Layer<B: Backend> {
    pub(crate) ple: Option<Ple<B>>,
    pub(crate) attn_hc: GatedResidual<B>,
    pub(crate) mixer: Mixer<B>,
    pub(crate) mlp_hc: GatedResidual<B>,
    pub(crate) mlp: Moe<B>,
}

/// Per-slot sampling configuration and optional penalty/grammar GPU views for one sequence inside
/// [`Qwen4Model::encode_batched_decode_step`].
pub struct BatchedSlotSampling<'a, B: Backend> {
    /// Sampling hyperparameters (`temperature`, `top_p`, `top_k`, `min_p`, penalties).
    pub sampling: SamplingConfig,
    /// Deterministic Philox RNG seed for this sequence's current decode step.
    pub step_seed: u32,
    /// Optional `(token_ids, token_counts, unique_count)` penalty views on GPU.
    pub penalty_bufs: Option<(B::View<'a>, B::View<'a>, u32)>,
    /// Optional `(bitmask, mask_words)` `llguidance` grammar mask view on GPU.
    pub grammar_mask: Option<(B::View<'a>, u32)>,
}

impl<B: Backend> std::fmt::Debug for BatchedSlotSampling<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedSlotSampling")
            .field("sampling", &self.sampling)
            .field("step_seed", &self.step_seed)
            .field(
                "penalty_unique",
                &self.penalty_bufs.as_ref().map(|(_, _, n)| *n),
            )
            .field(
                "grammar_words",
                &self.grammar_mask.as_ref().map(|(_, w)| *w),
            )
            .finish()
    }
}

impl<B: Backend> Default for BatchedSlotSampling<'_, B> {
    fn default() -> Self {
        Self {
            sampling: SamplingConfig::default(),
            step_seed: 0,
            penalty_bufs: None,
            grammar_mask: None,
        }
    }
}

/// Byte size of one `GdnSlotDesc` entry (`prev_conv`, `new_conv`, `rec_state`).
const GDN_SLOT_DESC_BYTES: usize = 24;
/// Byte size of one `GdnVerify2SlotDesc` entry (`rec_state`, `spec_state`).
const GDN_VERIFY2_SLOT_DESC_BYTES: usize = 16;
/// Byte size of one `GdnVerify3SlotDesc` entry (`rec_state`, `spec1_state`, `spec2_state`).
const GDN_VERIFY3_SLOT_DESC_BYTES: usize = 24;
/// Byte size of one `GdnVerify1WriteSlotDesc` entry (`prev_conv`, `new_conv[4]`, `rec_state`,
/// `spec_state`, `_pad`).
const GDN_VERIFY_1WRITE_SLOT_DESC_BYTES: usize = 64;
/// Byte size of one `GdnReplayHead` entry (`q[128]`, `k[128]`, `v[128]`, `g`, `beta`, `_pad[2]`).
const GDN_REPLAY_HEAD_BYTES: usize = 784;
/// Byte size of one `QsaSlotDesc` entry (`k_cache`, `v_cache`, `pending_k`, `block_keys`,
/// `offset`, `max_ctx`, `n_blocks`, `_pad`).
const QSA_SLOT_DESC_BYTES: usize = 48;
/// Byte size of one `PleSlotDesc` entry (`prev_tail`, `new_tail`, `prev_conv`, `new_conv`).
const PLE_SLOT_DESC_BYTES: usize = 32;

/// Deferred block output waiting to be injected into the next Hyper-Connection norm (or
/// standalone `hc_inject_add`): either standard BF16 (`block_out`) or L2-hot FP32 (`moe_accum_f32`)
/// emitted directly by split-queue Marlin MoE `atomicAdd`.
pub(crate) enum PendingInject<'a, B: Backend> {
    Bf16(B::View<'a>, B::View<'a>),
    F32(B::View<'a>, B::View<'a>),
}

impl<B: Backend> Clone for PendingInject<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for PendingInject<'_, B> {}

/// Per-slot outcome of one K=1, K=2, or K=3 Batched MTP speculative decode cycle (`1..=4` emitted
/// tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedMtpSlotOutcome {
    /// Emitted tokens in order (`emitted[..count as usize]`).
    pub emitted: [u32; 4],
    /// Number of emitted tokens (`1` on reject / stop boundary, `2` on 1 accept, `3` on 2 accepts,
    /// `4` on 3 accepts).
    pub count: u8,
    /// Number of draft tokens proposed in this cycle (`1` for K=1, `2` for K=2, `3` for K=3).
    pub drafted: u8,
    /// Number of draft tokens accepted in this cycle (`0`, `1`, `2`, or `3`).
    pub accepted_drafts: u8,
}

impl BatchedMtpSlotOutcome {
    /// Slice of emitted tokens (`len` in `1..=4`).
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.emitted[..usize::from(self.count).min(4)]
    }
}

/// Lazily allocated GPU workspace for zero-copy pointer-swap `K = 1` Batched MTP (`B >= 2`):
/// owns speculative per-slot GDN/PLE state buffers (swapped in O(1) on accept, zero-cost no-op on
/// reject), `2 * max_batch` verify scratch, and mapped host pointer tables for 100% CUDA Graph
/// execution.
struct BatchedMtpWorkspace<B: Backend> {
    verify_scratch: Scratch<B>,
    draft_h_in: B::Buffer,
    prime_ids_buf: B::Buffer,
    /// Shared `[2 * max_batch]` token-ID buffer: `[0..B]` holds current input tokens for Draft &
    /// Verify, and Draft's `argmax_bf16_mapped` writes candidate draft tokens directly into
    /// `[B..2B]` on GPU so Draft + 40-layer Verify execute as ONE fused CUDA Graph with zero
    /// intermediate host-device synchronization!
    verify_ids_buf: B::Buffer,
    verify_out_buf: B::Buffer,
    verify_accepted_buf: B::Buffer,
    sample_slot_descs: B::Buffer,
    draft_dist_buf: B::Buffer,
    verify_h_out: B::Buffer,
    spec_gdn_rec: Vec<Vec<B::Buffer>>,
    spec_gdn_conv: Vec<Vec<B::Buffer>>,
    spec_ple_conv: Vec<Vec<B::Buffer>>,
    spec_ple_tail: Vec<Vec<B::Buffer>>,
    dummy_mtp_qsa: LayerCache<B>,
    slot_table: B::Buffer,
    /// Dedicated host-visible slot table for Prime + `last_h` scatter so async Prime
    /// (`commit_async`) never aliases with Cycle `t+1` Draft+Verify `slot_table` writes
    /// (`clade:RFC-129` M3).
    prime_slot_table: B::Buffer,
    last_h_gather_off: usize,
    last_h_scatter_off: usize,
    mtp_prime_qsa_off: usize,
    mtp_draft_qsa_off: usize,
    gdn_pre0_offs: Vec<usize>,
    gdn_pre1_offs: Vec<usize>,
    gdn_ver2_offs: Vec<usize>,
    /// True when Mega-Fused 1-Write Optimistic GDN Verify + Sparse Reject Replay is active
    /// (`clade:RFC-132` P1).
    use_gdn_1write: bool,
    /// Per-layer replay records `[1, cap, HV]` (`GdnReplayHead`) written by 1-Write Verify and
    /// consumed by Sparse Reject Replay in Prime.
    replay_gdn_qkvgb: Vec<Option<B::Buffer>>,
    /// Host-visible per-slot replay step counts `[cap]` (`0` = accepted, `1` = rejected).
    replay_steps_buf: Option<B::Buffer>,
    /// Per-layer byte offset inside `slot_table` for `GdnVerify1WriteSlotDesc`.
    gdn_ver1w_offs: Vec<usize>,
    /// Per-layer byte offset inside `prime_slot_table` for `GdnVerify2SlotDesc` `(src, dst)`.
    gdn_replay_offs: Vec<usize>,
    qsa_ver2_offs: Vec<usize>,
    ple_ver0_offs: Vec<usize>,
    ple_ver1_offs: Vec<usize>,
}

/// Token input source for [`Qwen4Model::submit_batched_decode_async`] (`clade:RFC-129` M3).
#[derive(Debug, Clone, Copy)]
pub enum BatchedTokenInput<'a> {
    /// Upload fresh host token IDs `[B]` into `ws.ids_buf` (used on step 0 of a quantum).
    Host(&'a [i32]),
    /// Read token IDs directly on GPU from `ws.out_tok_ring[ring_idx]` emitted by the previous
    /// in-flight step — zero CPU↔GPU roundtrip!
    DeviceRing(usize),
}

/// Handle to an asynchronously submitted batched decode step (`clade:RFC-129` M3).
#[derive(Debug)]
pub struct PendingBatchedDecode<B: Backend> {
    pending: <B::Batch as CommandList>::Pending,
    ring_idx: usize,
    batch_size: usize,
}

impl<B: Backend> PendingBatchedDecode<B> {
    /// Returns the ping-pong ring index (`0` or `1`) where this step writes its sampled token IDs.
    #[must_use]
    pub const fn ring_idx(&self) -> usize {
        self.ring_idx
    }

    /// Waits for the GPU step to complete and reads its `B` sampled token IDs into `out` without
    /// heap reallocation.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or readback errors.
    pub fn wait_and_read(self, ws: &BatchedDecodeWorkspace<B>, out: &mut Vec<u32>) -> Result<()> {
        self.pending.wait()?;
        out.clear();
        let buf = ws.out_tok_ring_buf(self.ring_idx);
        for i in 0..self.batch_size {
            out.push(buf.read_scalar::<u32>(i)?);
        }
        Ok(())
    }
}

/// Reusable GPU scratch and host-visible I/O buffers for iteration-level continuous-batching
/// decode steps (`B` concurrent sequences stepped together in one GPU command list).
pub struct BatchedDecodeWorkspace<B: Backend> {
    /// Overlaid activation + full `[max_batch, active_vocab]` logits arena.
    pub scratch: Scratch<B>,
    /// Host-visible input token IDs `[max_batch]` (`i32`).
    pub ids_buf: B::Buffer,
    /// Host-visible sampled output token IDs `[max_batch]` (`u32`, ping-pong slot 0).
    pub out_tok_buf: B::Buffer,
    /// Ping-pong slot 1 for 1-step-ahead async overlap (`clade:RFC-129` M3).
    out_tok_alt: B::Buffer,
    /// Host-visible sampled output probabilities `[max_batch]` (`f32`, ping-pong slot 0).
    pub out_prob_buf: B::Buffer,
    /// Ping-pong slot 1 output probabilities (`clade:RFC-129` M3).
    out_prob_alt: B::Buffer,
    /// Optional host-visible indirect slot pointer table for batched GDN/QSA/PLE kernels
    /// (`<= 64 KiB` on CUDA -> zero-migration mapped host buffer, zero graph parameter updates;
    /// ping-pong slot 0).
    slot_table: Option<B::Buffer>,
    /// Ping-pong slot 1 indirect slot pointer table (`clade:RFC-129` M3).
    slot_table_alt: Option<B::Buffer>,
    /// Per-layer byte offset inside `slot_table` for GDN (`GdnSlotDesc`) or QSA (`QsaSlotDesc`).
    layer_slot_offs: Vec<usize>,
    /// Per-layer byte offset inside `slot_table` for PLE (`PleSlotDesc`, `usize::MAX` if none).
    ple_slot_offs: Vec<usize>,
    /// Optional lazily allocated K=1 Batched MTP workspace (`max_s = 2 * max_batch`).
    mtp: Option<BatchedMtpWorkspace<B>>,
    /// Optional lazily allocated K=2 Batched MTP workspace (`max_s = 3 * max_batch`).
    mtp_k2: Option<BatchedMtpK2Workspace<B>>,
    /// Optional lazily allocated K=3 Batched MTP workspace (`max_s = 4 * max_batch`, backed by
    /// 1-Write Optimistic GDN Verify + Sparse Reject Replay, `clade:RFC-132` P3).
    mtp_k3: Option<BatchedMtpK3Workspace<B>>,
    /// In-flight asynchronous MTP Prime batch overlapping with CPU SSE emission & next-step prep
    /// (`clade:RFC-129` M3).
    pending_prime: Option<<B::Batch as CommandList>::Pending>,
    /// Enables async MTP Prime submission when the caller guarantees [`Self::drain_pending`]
    /// before retiring/cloning caches.
    async_prime: bool,
    /// Lazily cached reusable prefill scratch arena `(cap_total_s, cap_max_ctx, scratch)` so
    /// burst `prefill_batched_sampled` avoids allocating a ~250 MiB arena per burst
    /// (`clade:RFC-131` M0).
    prefill_scratch: Option<(u32, u32, Scratch<B>)>,
    /// Lazily cached device buffer for MTP prefill hidden-state capture `(cap_bytes, buf)`.
    prefill_h_save: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible flat token-ID buffer for packed prefill `(cap_tokens, buf)`.
    prefill_ids_buf: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible flat shifted token-ID buffer for packed MTP prefill priming
    /// `(cap_tokens, buf)` (`clade:RFC-132`).
    prefill_mtp_ids_buf: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible per-layer descriptor table for Mega-Fused Varlen Batched GDN
    /// Prefill `(cap_bytes, buf)` (`clade:RFC-132`).
    prefill_gdn_descs: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible per-slot sampling descriptors for 1-launch batched prefill
    /// sampling `(cap_slots, buf)` (`clade:RFC-132`).
    prefill_sample_descs: Option<(usize, B::Buffer)>,
    /// Lazily cached host-visible feature capture buffer for Batched Continuous-Batching DFlash2
    /// (`[3 * B, concat_dim]` BF16, `clade:DES-477` V4-P4).
    dflash2_cap_buf: Option<(usize, B::Buffer)>,
    /// Provisioned maximum batch size (`scratch.max_s`).
    pub max_batch: u32,
    /// Provisioned maximum context length for sparse indexer scratch.
    pub max_ctx: u32,
}

impl<B: Backend> BatchedDecodeWorkspace<B> {
    /// Enables or disables asynchronous MTP Prime submission (`clade:RFC-129` M3).
    pub const fn set_async_prime(&mut self, enabled: bool) {
        self.async_prime = enabled;
    }

    /// Waits for any in-flight asynchronous MTP Prime work to finish on GPU.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors from the pending Prime batch.
    pub fn drain_pending(&mut self) -> Result<()> {
        if let Some(pending) = self.pending_prime.take() {
            pending.wait()?;
        }
        Ok(())
    }

    pub(crate) fn out_tok_ring_buf(&self, ring_idx: usize) -> &B::Buffer {
        if ring_idx & 1 == 0 {
            &self.out_tok_buf
        } else {
            &self.out_tok_alt
        }
    }

    pub(crate) fn out_prob_ring_buf(&self, ring_idx: usize) -> &B::Buffer {
        if ring_idx & 1 == 0 {
            &self.out_prob_buf
        } else {
            &self.out_prob_alt
        }
    }
}

impl<B: Backend> Drop for BatchedDecodeWorkspace<B> {
    fn drop(&mut self) {
        if let Some(pending) = self.pending_prime.take() {
            let _ = pending.wait();
        }
    }
}

/// Lazily allocated GPU workspace for Single-Graph `K = 2` Batched MTP (`Draft1(B) -> Draft2(B) ->
/// Verify(3B)` with 3-way O(1) pointer swap on CUDA SM80+).
struct BatchedMtpK2Workspace<B: Backend> {
    cap: u32,
    verify_scratch: Scratch<B>,
    draft_h_in: B::Buffer,
    draft_h1_out: B::Buffer,
    prime_ids_buf: B::Buffer,
    verify_ids_buf: B::Buffer,
    verify_out_buf: B::Buffer,
    verify_accepted_buf: B::Buffer,
    sample_slot_descs: B::Buffer,
    draft_dist_buf: B::Buffer,
    verify_h_out: B::Buffer,
    spec1_gdn_rec: Vec<Vec<B::Buffer>>,
    spec2_gdn_rec: Vec<Vec<B::Buffer>>,
    spec1_gdn_conv: Vec<Vec<B::Buffer>>,
    spec2_gdn_conv: Vec<Vec<B::Buffer>>,
    spec1_ple_conv: Vec<Vec<B::Buffer>>,
    spec2_ple_conv: Vec<Vec<B::Buffer>>,
    spec1_ple_tail: Vec<Vec<B::Buffer>>,
    spec2_ple_tail: Vec<Vec<B::Buffer>>,
    dummy_mtp_qsa: LayerCache<B>,
    slot_table: B::Buffer,
    /// Dedicated host-visible slot table for K=2 Prime1/Prime2 + `last_h` scatter (`clade:RFC-129`
    /// M3).
    prime_slot_table: B::Buffer,
    last_h_gather_off: usize,
    last_h_scatter_off: usize,
    mtp_draft1_qsa_off: usize,
    mtp_draft2_qsa_off: usize,
    mtp_prime1_qsa_off: usize,
    mtp_prime2_qsa_off: usize,
    gdn_pre0_offs: Vec<usize>,
    gdn_pre1_offs: Vec<usize>,
    gdn_pre2_offs: Vec<usize>,
    gdn_ver3_offs: Vec<usize>,
    /// True when Mega-Fused 1-Write Optimistic GDN Verify + Sparse Reject Replay is active
    /// (`clade:RFC-132` P1, also eliminating `spec2_gdn_rec` = saving ~487 MiB VRAM!).
    use_gdn_1write: bool,
    /// Per-layer replay records `[2, cap, HV]` (`GdnReplayHead`) for steps `0..2`.
    replay_gdn_qkvgb: Vec<Option<B::Buffer>>,
    /// Host-visible per-slot replay step counts `[cap]` (`0` = acc2, `2` = acc1, `1` = acc0).
    replay_steps_buf: Option<B::Buffer>,
    /// Per-layer byte offset inside `slot_table` for `GdnVerify1WriteSlotDesc`.
    gdn_ver1w_offs: Vec<usize>,
    /// Per-layer byte offset inside `prime_slot_table` for `GdnVerify2SlotDesc` `(src, dst)`.
    gdn_replay_offs: Vec<usize>,
    qsa_ver3_offs: Vec<usize>,
    ple_ver0_offs: Vec<usize>,
    ple_ver1_offs: Vec<usize>,
    ple_ver2_offs: Vec<usize>,
}

/// Lazily allocated GPU workspace for Single-Graph `K = 3` Batched MTP (`Draft1(B) -> Draft2(B)
/// -> Draft3(B) -> Verify(4B)` backed by 1-Write Optimistic GDN Verify + Sparse Reject Replay,
/// `clade:RFC-132` P3). Requires ONLY ONE speculative GDN recurrent buffer per slot (`487 MiB`
/// at `B=32`) instead of 3!
struct BatchedMtpK3Workspace<B: Backend> {
    cap: u32,
    verify_scratch: Scratch<B>,
    draft_h_in: B::Buffer,
    draft_h1_out: B::Buffer,
    draft_h2_out: B::Buffer,
    prime_ids_buf: B::Buffer,
    verify_ids_buf: B::Buffer,
    verify_out_buf: B::Buffer,
    verify_accepted_buf: B::Buffer,
    sample_slot_descs: B::Buffer,
    draft_dist_buf: B::Buffer,
    verify_h_out: B::Buffer,
    spec_gdn_rec: Vec<Vec<B::Buffer>>,
    spec1_gdn_conv: Vec<Vec<B::Buffer>>,
    spec2_gdn_conv: Vec<Vec<B::Buffer>>,
    spec3_gdn_conv: Vec<Vec<B::Buffer>>,
    spec1_ple_conv: Vec<Vec<B::Buffer>>,
    spec2_ple_conv: Vec<Vec<B::Buffer>>,
    spec3_ple_conv: Vec<Vec<B::Buffer>>,
    spec1_ple_tail: Vec<Vec<B::Buffer>>,
    spec2_ple_tail: Vec<Vec<B::Buffer>>,
    spec3_ple_tail: Vec<Vec<B::Buffer>>,
    replay_gdn_qkvgb: Vec<Option<B::Buffer>>,
    replay_steps_buf: B::Buffer,
    dummy_mtp_qsa: LayerCache<B>,
    slot_table: B::Buffer,
    prime_slot_table: B::Buffer,
    last_h_gather_off: usize,
    last_h_scatter_off: usize,
    mtp_draft1_qsa_off: usize,
    mtp_draft2_qsa_off: usize,
    mtp_draft3_qsa_off: usize,
    mtp_prime1_qsa_off: usize,
    mtp_prime2_qsa_off: usize,
    mtp_prime3_qsa_off: usize,
    gdn_ver1w_offs: Vec<usize>,
    gdn_replay_offs: Vec<usize>,
    qsa_ver4_offs: Vec<usize>,
    ple_ver0_offs: Vec<usize>,
    ple_ver1_offs: Vec<usize>,
    ple_ver2_offs: Vec<usize>,
    ple_ver3_offs: Vec<usize>,
}

impl<B: Backend> std::fmt::Debug for BatchedDecodeWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchedDecodeWorkspace")
            .field("max_batch", &self.max_batch)
            .field("max_ctx", &self.max_ctx)
            .finish_non_exhaustive()
    }
}

/// Complete 40-layer Qwen4-35B-A3B model on GPU backend `B` (+ optional embedded Lightning
/// MTP speculative draft head).
#[derive(Debug)]
pub struct Qwen4Model<B: Backend> {
    pub(crate) ctx: Arc<B>,
    pub(crate) pipes: Qwen4Kernels<B>,
    pub(crate) config: Qwen4Config,
    pub(crate) embed: QuantWeight<B>,
    layers: Vec<Layer<B>>,
    final_hc: GatedResidual<B>,
    pub(crate) lm_head: LinearWeight<B>,
    pub(crate) vocab_map: Option<Arc<VocabProjectionMap<B>>>,
    pub(crate) mtp: Option<MtpHead<B>>,
    pub(crate) dflash2: Option<Arc<DFlash2Model<B>>>,
    pub(crate) vision: LazyVisionTower<B>,
    eos_token_id: i32,
    gdn_state_dtype: GdnStateDtype,
    paged_kv_policy: PagedKvPolicy,
    paged_kv_threshold: u32,
    paged_kv_mode: QsaKvMode,
    paged_kv_hot_tokens: u32,
    paged_kv_spill_dir: Option<std::path::PathBuf>,
    kv_snapshot_dir: std::path::PathBuf,
    snapshot_fingerprint: ModelFingerprint,
    expert_cache: Option<Arc<ExpertSlabCache<B>>>,
    lora_adapter: Option<Arc<LoraAdapter<B>>>,
    prefill_accelerator: Option<Box<dyn PrefillAccelerator<B>>>,
    prefill_accelerated_chunks: AtomicUsize,
    _residency: Option<B::Residency>,
}

fn startup_page_in_from_env() -> bool {
    !matches!(
        std::env::var("TENSA_STARTUP_PAGE_IN")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

impl<B: Qwen4Backend> Qwen4Model<B> {
    /// Loads a Qwen4-35B-A3B safetensors checkpoint directly into the GPU memory of backend
    /// `B` and optional load-time GPU dense compression (`native` | `6` | `4`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors or GPU allocation errors.
    pub fn from_dir(model_dir: &Path, dense_bits: DenseBits) -> Result<Self> {
        Self::from_dir_with_load_options(
            model_dir,
            &ModelLoadOptions {
                dense_bits,
                ..ModelLoadOptions::default()
            },
        )
    }

    /// Loads a Qwen4-35B-A3B safetensors checkpoint directly into the GPU memory of backend
    /// `B`, optional GPU dense compression (`native` | `6` | `4`), and optional
    /// embedded Lightning MTP draft head loading.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors or GPU allocation errors.
    pub fn from_dir_with_options(
        model_dir: &Path,
        dense_bits: DenseBits,
        include_mtp: bool,
    ) -> Result<Self> {
        Self::from_dir_with_load_options(
            model_dir,
            &ModelLoadOptions {
                dense_bits,
                include_mtp,
                ..ModelLoadOptions::default()
            },
        )
    }

    /// Loads a Qwen4-35B-A3B checkpoint with full [`ModelLoadOptions`] (`--dense-bits`,
    /// `--vocab-filter`, `--lm-head-bits`, `--ple-bits`, `--ple-resident`, `clade:DES-399`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors, invalid tokenizer path, or GPU
    /// allocation errors.
    pub fn from_dir_with_load_options(model_dir: &Path, opts: &ModelLoadOptions) -> Result<Self> {
        let ctx = Arc::new(B::open()?);
        Self::from_dir_on(ctx, model_dir, opts)
    }

    /// Loads a Qwen4-35B-A3B checkpoint onto a shared GPU context `ctx` (used by `tensa-runtime`
    /// so multiple models share one Metal/CUDA context and memory budget).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors, invalid tokenizer path, or GPU
    /// allocation errors.
    pub fn from_dir_on(ctx: Arc<B>, model_dir: &Path, opts: &ModelLoadOptions) -> Result<Self> {
        Self::from_dir_on_with_accelerator(ctx, model_dir, opts, None)
    }

    /// Loads a Qwen4-35B-A3B checkpoint onto a shared GPU context `ctx` with an optional
    /// out-of-tree [`PrefillAcceleratorFactory`] (`clade:DES-566`).
    ///
    /// When `accel_factory` is provided, its background initialization runs concurrently with GPU
    /// weight loading; any load error, panic, or model-validation rejection logs a warning and
    /// falls back cleanly to standard GPU prefill.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on missing files/tensors, invalid tokenizer path, or GPU
    /// allocation errors.
    pub fn from_dir_on_with_accelerator(
        ctx: Arc<B>,
        model_dir: &Path,
        opts: &ModelLoadOptions,
        accel_factory: Option<Arc<dyn PrefillAcceleratorFactory<B>>>,
    ) -> Result<Self> {
        if crate::engine::gguf_loader::is_gguf_model_path(model_dir) {
            return crate::engine::gguf_loader::load_qwen4_from_gguf(
                ctx,
                model_dir,
                opts,
                accel_factory,
            );
        }
        let dense_bits = opts.dense_bits;
        let include_mtp = opts.include_mtp;
        let t0 = Instant::now();
        let pipes = Qwen4Kernels::load(ctx.as_ref())?;
        let config = Qwen4Config::from_dir(model_dir)?;
        let pending_accel = accel_factory.as_deref().map(|factory| {
            (
                factory.name().to_owned(),
                factory.spawn_load(model_dir, &config, opts),
            )
        });
        let repo = Arc::new(SafetensorsRepo::open(model_dir)?);
        let tc = &config.text_config;
        let ple_disk = opts.ple_disk || ple_disk_from_env();
        let estimated_weight_bytes = {
            let total = repo.total_payload_bytes();
            if ple_disk {
                // Layer-1 PLE n-gram hash table (~12.23 GiB) is streamed from disk when `ple_disk`.
                let ple_bytes = repo
                    .tensor_names()
                    .filter(|n| n.contains("ple") || n.contains("ngram"))
                    .filter_map(|n| repo.meta(n).map(|m| m.len_bytes as u64))
                    .fold(0_u64, u64::saturating_add);
                total.saturating_sub(ple_bytes)
            } else {
                total
            }
        };
        let _load_reservation =
            SafetensorsRepo::preflight_bytes(ctx.as_ref(), estimated_weight_bytes, "qwen4")?;

        // Detect weight prefix & HF/mlx-vlm offset-norm (`1 + w`) convention.
        let (root_pfx, lm_head_key, fold_one) = detect_prefix_and_fold(&repo)?;
        let eos_ids = config.all_eos_token_ids();
        let eos_token_id =
            i32::try_from(eos_ids.first().copied().unwrap_or(248_046)).unwrap_or(248_046);

        let embed = load_quant_linear(
            &*ctx,
            &repo,
            &format!("{root_pfx}embed_tokens"),
            tc.hidden_size,
        )?;
        let mut lm_head = load_quant_linear(&*ctx, &repo, &lm_head_key, tc.hidden_size)?;

        // Optional output-head language pruning (`--vocab-filter zh-en`, `clade:DES-399`):
        // compacts ONLY `lm_head` (and downstream 3-bit `draft_lm_head`) while leaving
        // `embed_tokens` and the 12.23 GiB Layer-1 PLE n-gram hash table 100% untouched!
        let vocab_map: Option<Arc<VocabProjectionMap<B>>> = match opts.vocab_filter {
            VocabFilter::All => None,
            VocabFilter::ZhEn => {
                let tok_path = opts
                    .tokenizer_path
                    .clone()
                    .unwrap_or_else(|| model_dir.join("tokenizer.json"));
                let keep_ids = build_zh_en_vocab_keep_ids(&tok_path, tc.vocab_size, &eos_ids)?;
                let vm = VocabProjectionMap::from_keep_ids(&*ctx, &keep_ids, tc.vocab_size)?;
                lm_head = lm_head.compact_rows(&*ctx, &keep_ids)?;
                Some(Arc::new(vm))
            }
        };

        let expert_cache_budget_mib = opts
            .expert_cache_mib
            .or_else(expert_cache_mib_from_env)
            .filter(|_| pipes.has_paged_moe());
        let mut paged_disk_layouts: Vec<LayerExpertDiskLayout> = Vec::new();
        let mut paged_slot_layout = None;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);

        for i in 0..tc.num_hidden_layers {
            let lp = format!("{root_pfx}layers.{i}");
            let ple = if let Some(ple_idx) = tc.ple_index_for_layer(i) {
                Some(load_ple(
                    &ctx,
                    &pipes,
                    &repo,
                    &format!("{lp}.ple"),
                    tc,
                    ple_idx,
                    fold_one,
                    opts.ple_bits,
                    ple_disk,
                )?)
            } else {
                None
            };

            let attn_hc = load_hc(
                &*ctx,
                &repo,
                &format!("{lp}.attn_hyper_connection"),
                tc,
                fold_one,
                true,
            )?;

            let mixer = if tc.is_full_attention(i) {
                Mixer::Qsa(load_qsa(
                    &*ctx,
                    &repo,
                    &format!("{lp}.self_attn"),
                    tc,
                    fold_one,
                )?)
            } else {
                Mixer::Gdn(load_gdn(&*ctx, &repo, &format!("{lp}.linear_attn"), tc)?)
            };

            let mlp_hc = load_hc(
                &*ctx,
                &repo,
                &format!("{lp}.mlp_hyper_connection"),
                tc,
                fold_one,
                true,
            )?;

            let mlp = if expert_cache_budget_mib.is_some() {
                let (disk, layout) = LayerExpertDiskLayout::from_repo(
                    &repo,
                    &format!("{lp}.mlp"),
                    tc.num_experts as usize,
                )?;
                if let Some(prev) = paged_slot_layout {
                    if prev != layout {
                        return Err(EngineError::InvalidConfig(format!(
                            "layer {i} switch_mlp expert layout differs from layer 0"
                        )));
                    }
                } else {
                    paged_slot_layout = Some(layout);
                }
                paged_disk_layouts.push(disk);
                load_moe_paged(&*ctx, &repo, &format!("{lp}.mlp"), tc, i)?
            } else {
                load_moe(&*ctx, &repo, &format!("{lp}.mlp"), tc)?
            };

            layers.push(Layer {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                mlp,
            });
        }

        let mut final_hc = load_hc(
            &*ctx,
            &repo,
            &format!("{root_pfx}hyper_connection_mixer"),
            tc,
            fold_one,
            false,
        )?;

        // Batch ALL ~360 dense-weight requantizations into ONE concurrent B::Batch
        // (`clade:RFC-69`, eliminating 360 synchronous GPU round-trips during cold load!).
        let compressed_count = if let Some(dense_target) = dense_bits.target_bits() {
            let mut to_compress: Vec<&mut QuantWeight<B>> =
                Vec::with_capacity(layers.len() * 9 + 2);
            for l in &mut layers {
                for lw in [&mut l.attn_hc.down, &mut l.attn_hc.up] {
                    if let Some(raw) = lw.as_raw_mut() {
                        to_compress.push(raw);
                    }
                }
                match &mut l.mixer {
                    Mixer::Qsa(q) => {
                        if let Some(raw) = q.in_proj.as_raw_mut() {
                            to_compress.push(raw);
                        }
                        if let Some(raw) = q.o_proj.as_raw_mut() {
                            to_compress.push(raw);
                        }
                    }
                    Mixer::Gdn(g) => {
                        if let Some(raw) = g.in_proj.as_raw_mut() {
                            to_compress.push(raw);
                        }
                        if let Some(raw) = g.out_proj.as_raw_mut() {
                            to_compress.push(raw);
                        }
                    }
                }
                for lw in [
                    &mut l.mlp_hc.down,
                    &mut l.mlp_hc.up,
                    &mut l.mlp.shared_gate_up,
                    &mut l.mlp.shared_down,
                ] {
                    if let Some(raw) = lw.as_raw_mut() {
                        to_compress.push(raw);
                    }
                }
                to_compress.push(&mut l.mlp.shared_gate);
            }
            for lw in [&mut final_hc.down, &mut final_hc.up] {
                if let Some(raw) = lw.as_raw_mut() {
                    to_compress.push(raw);
                }
            }
            QuantWeight::compress_batch_in_place(&*ctx, &pipes, &mut to_compress, dense_target)?
        } else {
            0
        };

        // SM80+ CUDA GPU-side Marlin weight repacking (layer-by-layer so raw weights drop
        // immediately after each layer's GPU repack finishes -> ~50 ms total, 0 extra VRAM!).
        let marlin_repack_ms = if pipes.has_marlin() {
            let t_repack = Instant::now();
            let can_marlin_linear = |q: &QuantWeight<B>| {
                matches!(q.bits, 4 | 8)
                    && matches!(q.group_size, 64 | 128)
                    && q.in_dim.is_multiple_of(64)
            };
            let repack_hc_pair = |hc: &mut GatedResidual<B>| -> Result<()> {
                let mut batch = ctx.begin_batch()?;
                let new_down = match &hc.down {
                    LinearWeight::Raw(q) if can_marlin_linear(q) => {
                        Some(pipes.marlin_repack_linear(&*ctx, &mut batch, q)?)
                    }
                    _ => None,
                };
                let new_up = match &hc.up {
                    LinearWeight::Raw(q)
                        if can_marlin_linear(q)
                            && tc.hc_count == 4
                            && tc.hidden_size.is_multiple_of(16)
                            && tc.hc_lowrank_dim.is_multiple_of(64) =>
                    {
                        Some(pipes.marlin_repack_linear(&*ctx, &mut batch, q)?)
                    }
                    _ => None,
                };
                batch.commit_and_wait()?;
                if let Some(m) = new_down {
                    hc.down = LinearWeight::Marlin(m);
                }
                if let Some(m) = new_up {
                    hc.up = LinearWeight::Marlin(m);
                }
                Ok(())
            };
            for l in &mut layers {
                repack_hc_pair(&mut l.attn_hc)?;
                repack_hc_pair(&mut l.mlp_hc)?;
                let mut batch = ctx.begin_batch()?;
                let (new_in, new_out) = match &l.mixer {
                    Mixer::Gdn(g) => (
                        match &g.in_proj {
                            LinearWeight::Raw(q) if can_marlin_linear(q) => {
                                Some(pipes.marlin_repack_linear(&*ctx, &mut batch, q)?)
                            }
                            _ => None,
                        },
                        match &g.out_proj {
                            LinearWeight::Raw(q) if can_marlin_linear(q) => {
                                Some(pipes.marlin_repack_linear(&*ctx, &mut batch, q)?)
                            }
                            _ => None,
                        },
                    ),
                    Mixer::Qsa(qsa) => (
                        match &qsa.in_proj {
                            LinearWeight::Raw(q) if can_marlin_linear(q) => {
                                Some(pipes.marlin_repack_linear(&*ctx, &mut batch, q)?)
                            }
                            _ => None,
                        },
                        match &qsa.o_proj {
                            LinearWeight::Raw(q) if can_marlin_linear(q) => {
                                Some(pipes.marlin_repack_linear(&*ctx, &mut batch, q)?)
                            }
                            _ => None,
                        },
                    ),
                };
                let new_sh_gu = match &l.mlp.shared_gate_up {
                    LinearWeight::Raw(q)
                        if can_marlin_linear(q)
                            && q.out_dim == tc.shared_expert_intermediate_size * 2
                            && tc.shared_expert_intermediate_size.is_multiple_of(8) =>
                    {
                        let half_i = tc.shared_expert_intermediate_size;
                        let w_half =
                            (half_i as usize) * (q.in_dim as usize) * (q.bits as usize) / 8;
                        let sb_half = (half_i as usize) * ((q.in_dim / q.group_size) as usize) * 2;
                        Some(pipes.marlin_repack_gate_up(
                            &*ctx,
                            &mut batch,
                            q.w_q.slice(0, w_half)?,
                            q.scales.slice(0, sb_half)?,
                            q.biases.slice(0, sb_half)?,
                            q.w_q.slice(w_half, w_half)?,
                            q.scales.slice(sb_half, sb_half)?,
                            q.biases.slice(sb_half, sb_half)?,
                            1,
                            half_i,
                            q.in_dim,
                            q.bits,
                            q.group_size,
                        )?)
                    }
                    _ => None,
                };
                let new_sh_down = match &l.mlp.shared_down {
                    LinearWeight::Raw(q) if can_marlin_linear(q) => {
                        Some(pipes.marlin_repack_linear(&*ctx, &mut batch, q)?)
                    }
                    _ => None,
                };
                let new_routed = match &l.mlp.routed {
                    MoeRoutedWeights::Raw {
                        switch_gate_w,
                        switch_gate_s,
                        switch_gate_b,
                        switch_up_w,
                        switch_up_s,
                        switch_up_b,
                        switch_down_w,
                        switch_down_s,
                        switch_down_b,
                    } if tc.hidden_size.is_multiple_of(64)
                        && tc.moe_intermediate_size.is_multiple_of(64) =>
                    {
                        let gu = pipes.marlin_repack_gate_up(
                            &*ctx,
                            &mut batch,
                            switch_gate_w.view(),
                            switch_gate_s.view(),
                            switch_gate_b.view(),
                            switch_up_w.view(),
                            switch_up_s.view(),
                            switch_up_b.view(),
                            tc.num_experts,
                            tc.moe_intermediate_size,
                            tc.hidden_size,
                            4,
                            64,
                        )?;
                        let down = pipes.marlin_repack_3d(
                            &*ctx,
                            &mut batch,
                            switch_down_w.view(),
                            switch_down_s.view(),
                            switch_down_b.view(),
                            tc.num_experts,
                            tc.hidden_size,
                            tc.moe_intermediate_size,
                            4,
                            64,
                        )?;
                        Some((gu, down))
                    }
                    _ => None,
                };
                batch.commit_and_wait()?;
                match &mut l.mixer {
                    Mixer::Gdn(g) => {
                        if let Some(m) = new_in {
                            g.in_proj = LinearWeight::Marlin(m);
                        }
                        if let Some(m) = new_out {
                            g.out_proj = LinearWeight::Marlin(m);
                        }
                    }
                    Mixer::Qsa(qsa) => {
                        if let Some(m) = new_in {
                            qsa.in_proj = LinearWeight::Marlin(m);
                        }
                        if let Some(m) = new_out {
                            qsa.o_proj = LinearWeight::Marlin(m);
                        }
                    }
                }
                if let Some(m) = new_sh_gu {
                    l.mlp.shared_gate_up = LinearWeight::Marlin(m);
                }
                if let Some(m) = new_sh_down {
                    l.mlp.shared_down = LinearWeight::Marlin(m);
                }
                if let Some((gu, down)) = new_routed {
                    l.mlp.routed = MoeRoutedWeights::Marlin { gu, down };
                }
            }
            repack_hc_pair(&mut final_hc)?;
            t_repack.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        // Optional on-load GPU requantization of eligible shared dense projections to OCP
        // MXFP4 / MXFP8 / Int4Row (W4A8) via `TENSA_DENSE_FORMAT=mxfp4|mxfp8|int4-row`
        // (`clade:RES-236` P0-3). Layer-by-layer so raw source buffers drop immediately with
        // zero peak-memory blowup; defaults to `MxfpFormat::Native` (lossless no-op).
        let mxfp_fmt = MxfpFormat::from_env();
        if mxfp_fmt != MxfpFormat::Native && pipes.has_mxfp() {
            let t_mx = Instant::now();
            let mut converted = 0_usize;
            for (li, l) in layers.iter_mut().enumerate() {
                let mut batch = ctx.begin_batch()?;
                let (new_in, new_out) = match &l.mixer {
                    Mixer::Gdn(g) => (
                        match &g.in_proj {
                            LinearWeight::Raw(q)
                                if should_requantize_shared_tensor(
                                    &format!("model.layers.{li}.linear_attn.in_proj"),
                                    q.out_dim,
                                    q.in_dim,
                                    mxfp_fmt,
                                    false,
                                ) =>
                            {
                                Some(pipes.requantize_to_mxfp(&*ctx, &mut batch, q, mxfp_fmt)?)
                            }
                            _ => None,
                        },
                        match &g.out_proj {
                            LinearWeight::Raw(q)
                                if should_requantize_shared_tensor(
                                    &format!("model.layers.{li}.linear_attn.out_proj"),
                                    q.out_dim,
                                    q.in_dim,
                                    mxfp_fmt,
                                    false,
                                ) =>
                            {
                                Some(pipes.requantize_to_mxfp(&*ctx, &mut batch, q, mxfp_fmt)?)
                            }
                            _ => None,
                        },
                    ),
                    Mixer::Qsa(qsa) => (
                        match &qsa.in_proj {
                            LinearWeight::Raw(q)
                                if should_requantize_shared_tensor(
                                    &format!("model.layers.{li}.self_attn.in_proj"),
                                    q.out_dim,
                                    q.in_dim,
                                    mxfp_fmt,
                                    false,
                                ) =>
                            {
                                Some(pipes.requantize_to_mxfp(&*ctx, &mut batch, q, mxfp_fmt)?)
                            }
                            _ => None,
                        },
                        match &qsa.o_proj {
                            LinearWeight::Raw(q)
                                if should_requantize_shared_tensor(
                                    &format!("model.layers.{li}.self_attn.o_proj"),
                                    q.out_dim,
                                    q.in_dim,
                                    mxfp_fmt,
                                    false,
                                ) =>
                            {
                                Some(pipes.requantize_to_mxfp(&*ctx, &mut batch, q, mxfp_fmt)?)
                            }
                            _ => None,
                        },
                    ),
                };
                let new_sh_gu = match &l.mlp.shared_gate_up {
                    LinearWeight::Raw(q)
                        if should_requantize_shared_tensor(
                            &format!("model.layers.{li}.mlp.shared_expert.gate_up_proj"),
                            q.out_dim,
                            q.in_dim,
                            mxfp_fmt,
                            false,
                        ) =>
                    {
                        Some(pipes.requantize_to_mxfp(&*ctx, &mut batch, q, mxfp_fmt)?)
                    }
                    _ => None,
                };
                let new_sh_down = match &l.mlp.shared_down {
                    LinearWeight::Raw(q)
                        if should_requantize_shared_tensor(
                            &format!("model.layers.{li}.mlp.shared_expert.down_proj"),
                            q.out_dim,
                            q.in_dim,
                            mxfp_fmt,
                            false,
                        ) =>
                    {
                        Some(pipes.requantize_to_mxfp(&*ctx, &mut batch, q, mxfp_fmt)?)
                    }
                    _ => None,
                };
                batch.commit_and_wait()?;
                match &mut l.mixer {
                    Mixer::Gdn(g) => {
                        if let Some(m) = new_in {
                            g.in_proj = LinearWeight::Mxfp(m);
                            converted += 1;
                        }
                        if let Some(m) = new_out {
                            g.out_proj = LinearWeight::Mxfp(m);
                            converted += 1;
                        }
                    }
                    Mixer::Qsa(qsa) => {
                        if let Some(m) = new_in {
                            qsa.in_proj = LinearWeight::Mxfp(m);
                            converted += 1;
                        }
                        if let Some(m) = new_out {
                            qsa.o_proj = LinearWeight::Mxfp(m);
                            converted += 1;
                        }
                    }
                }
                if let Some(m) = new_sh_gu {
                    l.mlp.shared_gate_up = LinearWeight::Mxfp(m);
                    converted += 1;
                }
                if let Some(m) = new_sh_down {
                    l.mlp.shared_down = LinearWeight::Mxfp(m);
                    converted += 1;
                }
            }
            tracing::info!(
                format = ?mxfp_fmt,
                metal41_nax = pipes.has_metal41_mxfp_nax(),
                converted_tensors = converted,
                elapsed_ms = t_mx.elapsed().as_secs_f64() * 1e3,
                "selective on-load MXFP/Int4Row shared projection requantization complete"
            );
        }

        // Optional on-load GPU requantization of routed 256-expert MoE stacks to OCP MXFP4
        // via `TENSA_MOE_FORMAT=mxfp4` (`clade:DES-474` Phase 2). Converts layer-by-layer so
        // affine source stacks drop immediately with negligible peak-RAM overhead (~380 MiB).
        let moe_mxfp4 = std::env::var("TENSA_MOE_FORMAT")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("mxfp4"));
        if moe_mxfp4 && pipes.has_mxfp() {
            let t_moe_mx = Instant::now();
            let mut moe_converted = 0_usize;
            let gu_rows = tc.num_experts * tc.moe_intermediate_size;
            let dn_rows = tc.num_experts * tc.hidden_size;
            for l in &mut layers {
                let new_routed = match &l.mlp.routed {
                    MoeRoutedWeights::Raw {
                        switch_gate_w,
                        switch_gate_s,
                        switch_gate_b,
                        switch_up_w,
                        switch_up_s,
                        switch_up_b,
                        switch_down_w,
                        switch_down_s,
                        switch_down_b,
                    } => {
                        let mut batch = ctx.begin_batch()?;
                        let (gw, gs) = pipes.requantize_moe_raw_to_mxfp4(
                            &*ctx,
                            &mut batch,
                            switch_gate_w.view(),
                            switch_gate_s.view(),
                            switch_gate_b.view(),
                            gu_rows,
                            tc.hidden_size,
                            4,
                            64,
                        )?;
                        let (uw, us) = pipes.requantize_moe_raw_to_mxfp4(
                            &*ctx,
                            &mut batch,
                            switch_up_w.view(),
                            switch_up_s.view(),
                            switch_up_b.view(),
                            gu_rows,
                            tc.hidden_size,
                            4,
                            64,
                        )?;
                        let (dw, ds) = pipes.requantize_moe_raw_to_mxfp4(
                            &*ctx,
                            &mut batch,
                            switch_down_w.view(),
                            switch_down_s.view(),
                            switch_down_b.view(),
                            dn_rows,
                            tc.moe_intermediate_size,
                            4,
                            64,
                        )?;
                        batch.commit_and_wait()?;
                        Some(MoeRoutedWeights::Mxfp4 {
                            switch_gate_w: gw,
                            switch_gate_s: gs,
                            switch_up_w: uw,
                            switch_up_s: us,
                            switch_down_w: dw,
                            switch_down_s: ds,
                        })
                    }
                    MoeRoutedWeights::Marlin { .. }
                    | MoeRoutedWeights::Mxfp4 { .. }
                    | MoeRoutedWeights::Raw3b { .. }
                    | MoeRoutedWeights::Paged { .. }
                    | MoeRoutedWeights::Gguf { .. } => None,
                };
                if let Some(m) = new_routed {
                    l.mlp.routed = m;
                    moe_converted += 1;
                }
            }
            tracing::info!(
                metal41_nax = pipes.has_metal41_mxfp_nax(),
                converted_layers = moe_converted,
                elapsed_ms = t_moe_mx.elapsed().as_secs_f64() * 1e3,
                "on-load OCP MXFP4 routed MoE requantization complete"
            );
        }

        // Optional on-load GPU requantization of routed 256-expert MoE stacks to 3-bit g64 via
        // `TENSA_MOE_BITS=3` (`clade:DES-477` V4-P5). Keeps shared experts, attention, GDN, PLE,
        // and `lm_head` at full precision while cutting wired GPU memory by ~3.6 GiB and active
        // routed MoE weight traffic by ~22%!
        let moe_3b = std::env::var("TENSA_MOE_BITS")
            .ok()
            .is_some_and(|v| v.trim() == "3");
        if moe_3b && !moe_mxfp4 && pipes.has_moe_3b() {
            let t_moe_3b = Instant::now();
            let mut moe_3b_converted = 0_usize;
            let gu_rows = tc.num_experts * tc.moe_intermediate_size;
            let dn_rows = tc.num_experts * tc.hidden_size;
            let gu_w_bytes = (gu_rows as usize) * (tc.hidden_size as usize) * 3 / 8;
            let gu_sb_bytes = (gu_rows as usize) * ((tc.hidden_size / 64) as usize) * 2;
            let dn_w_bytes = (dn_rows as usize) * (tc.moe_intermediate_size as usize) * 3 / 8;
            let dn_sb_bytes = (dn_rows as usize) * ((tc.moe_intermediate_size / 64) as usize) * 2;
            for l in &mut layers {
                let new_routed = match &l.mlp.routed {
                    MoeRoutedWeights::Raw {
                        switch_gate_w,
                        switch_gate_s,
                        switch_gate_b,
                        switch_up_w,
                        switch_up_s,
                        switch_up_b,
                        switch_down_w,
                        switch_down_s,
                        switch_down_b,
                    } => {
                        let gw = ctx.alloc_buffer(gu_w_bytes, Placement::Device)?;
                        let gs = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                        let gb = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                        let uw = ctx.alloc_buffer(gu_w_bytes, Placement::Device)?;
                        let us = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                        let ub = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                        let dw = ctx.alloc_buffer(dn_w_bytes, Placement::Device)?;
                        let ds = ctx.alloc_buffer(dn_sb_bytes, Placement::Device)?;
                        let db = ctx.alloc_buffer(dn_sb_bytes, Placement::Device)?;
                        let gu_p = RequantParams {
                            n: gu_rows,
                            k: tc.hidden_size,
                            src_bits: 4,
                            src_g: 64,
                            dst_bits: 3,
                        };
                        let dn_p = RequantParams {
                            n: dn_rows,
                            k: tc.moe_intermediate_size,
                            src_bits: 4,
                            src_g: 64,
                            dst_bits: 3,
                        };
                        let mut batch = ctx.begin_concurrent_batch(true)?;
                        pipes.requantize_affine_g64(
                            &mut batch,
                            switch_gate_w.view(),
                            switch_gate_s.view(),
                            switch_gate_b.view(),
                            gw.view(),
                            gs.view(),
                            gb.view(),
                            gu_p,
                        )?;
                        pipes.requantize_affine_g64(
                            &mut batch,
                            switch_up_w.view(),
                            switch_up_s.view(),
                            switch_up_b.view(),
                            uw.view(),
                            us.view(),
                            ub.view(),
                            gu_p,
                        )?;
                        pipes.requantize_affine_g64(
                            &mut batch,
                            switch_down_w.view(),
                            switch_down_s.view(),
                            switch_down_b.view(),
                            dw.view(),
                            ds.view(),
                            db.view(),
                            dn_p,
                        )?;
                        batch.commit_and_wait()?;
                        Some(MoeRoutedWeights::Raw3b {
                            switch_gate_w: gw,
                            switch_gate_s: gs,
                            switch_gate_b: gb,
                            switch_up_w: uw,
                            switch_up_s: us,
                            switch_up_b: ub,
                            switch_down_w: dw,
                            switch_down_s: ds,
                            switch_down_b: db,
                        })
                    }
                    MoeRoutedWeights::Marlin { .. }
                    | MoeRoutedWeights::Mxfp4 { .. }
                    | MoeRoutedWeights::Raw3b { .. }
                    | MoeRoutedWeights::Paged { .. }
                    | MoeRoutedWeights::Gguf { .. } => None,
                };
                if let Some(m) = new_routed {
                    l.mlp.routed = m;
                    moe_3b_converted += 1;
                }
            }
            tracing::info!(
                converted_layers = moe_3b_converted,
                elapsed_ms = t_moe_3b.elapsed().as_secs_f64() * 1e3,
                "on-load 3-bit g64 routed MoE requantization complete (TENSA_MOE_BITS=3)"
            );
        }

        // Detect and load embedded 1-layer Lightning MTP draft head + 3-bit shortlist
        // `draft_lm_head` BEFORE optional 4-bit `lm_head` requantization so 3-bit drafting
        // quantizes straight from the higher-precision 6-bit source (`clade:DES-399`).
        let mtp = if include_mtp {
            MtpHead::try_load(
                &*ctx,
                &pipes,
                &repo,
                tc,
                &lm_head,
                fold_one,
                dense_bits,
                vocab_map.clone(),
            )?
        } else {
            None
        };

        // Optional load-time 6-bit -> 4-bit GPU compression on `lm_head` (`clade:DES-399`,
        // `clade:RFC-132` P2: `--dense-bits 4` also compresses `lm_head` to 4-bit Marlin after
        // `MtpHead` is loaded from the full-precision source, halving `lm_head` HBM traffic).
        let lm_head_target = opts
            .lm_head_bits
            .target_bits()
            .or_else(|| (dense_bits == DenseBits::Bits4).then_some(4));
        if let Some(target_bits) = lm_head_target
            && lm_head.bits > target_bits
        {
            lm_head = lm_head.requantize(&*ctx, &pipes, target_bits)?;
        }

        // Repack `lm_head` to SM80+ Marlin (lossless 6-bit -> 8-bit Marlin or 4-bit Marlin)
        // when Marlin is enabled, dropping the raw `lm_head` buffers immediately.
        let lm_head = if pipes.has_marlin()
            && matches!(lm_head.bits, 4 | 6 | 8)
            && matches!(lm_head.group_size, 64 | 128)
            && lm_head.in_dim.is_multiple_of(64)
        {
            let mut batch = ctx.begin_batch()?;
            let m = pipes.marlin_repack_linear(&*ctx, &mut batch, &lm_head)?;
            batch.commit_and_wait()?;
            LinearWeight::Marlin(m)
        } else {
            LinearWeight::Raw(lm_head)
        };

        let (dflash2_dir_eff, dflash2_fmt_eff) = if let Some(dir) = opts.dflash2_dir.clone() {
            (Some(dir), opts.dflash2_format)
        } else {
            (
                dflash2_dir_from_env(),
                crate::engine::dflash2::DFlash2WeightFormat::from_env(),
            )
        };
        let dflash2 = if let Some(df_dir) = dflash2_dir_eff
            && pipes.has_dflash2()
        {
            let df_cfg = DFlash2Config::from_dir(&df_dir, tc)?;
            let mask_emb =
                extract_quant_embed_row(&*ctx, &pipes, &embed, tc, df_cfg.mask_token_id)?;
            Some(Arc::new(DFlash2Model::load(
                &*ctx,
                &df_dir,
                tc,
                mask_emb,
                dflash2_fmt_eff,
            )?))
        } else {
            None
        };

        let expert_cache = if let (Some(budget_mib), Some(layout)) =
            (expert_cache_budget_mib, paged_slot_layout)
        {
            let min_experts = (tc.num_experts_per_tok as usize).max(8);
            Some(Arc::new(ExpertSlabCache::new(
                &*ctx,
                Arc::clone(&repo),
                paged_disk_layouts,
                layout,
                tc.num_experts as usize,
                budget_mib,
                min_experts,
            )?))
        } else {
            None
        };

        // Keep all active model weight buffers resident through the backend residency set (a
        // queue-attached `MTLResidencySet` on Metal, eliminating per-token IOAccelerator
        // wire/unwire overhead across ~1,800+ model buffers!).
        let residency = {
            let mut bufs: Vec<&B::Buffer> = Vec::with_capacity(1900);
            fn push_qw<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, q: &'a QuantWeight<B>) {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
            fn push_hc<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, h: &'a GatedResidual<B>) {
                v.push(&h.hc_norm);
                h.down.push_buffers(v);
                h.up.push_buffers(v);
            }
            push_qw(&mut bufs, &embed);
            lm_head.push_buffers(&mut bufs);
            if let Some(vm) = &vocab_map {
                bufs.push(&vm.compact_to_orig);
                bufs.push(&vm.orig_to_compact);
            }
            push_hc(&mut bufs, &final_hc);
            if let Some(m) = &mtp {
                m.collect_buffers(&mut bufs);
            }
            for l in &layers {
                if let Some(p) = &l.ple {
                    if let PleTable::Resident(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        ..
                    }) = &p.table
                    {
                        bufs.push(mults);
                        bufs.push(head_sizes);
                        bufs.push(head_row_offs);
                        if opts.ple_resident {
                            bufs.push(table_w);
                            bufs.push(table_s);
                            bufs.push(table_b);
                        }
                    }
                    push_qw(&mut bufs, &p.key_proj);
                    push_qw(&mut bufs, &p.value_proj);
                    bufs.push(&p.norm_key);
                    bufs.push(&p.norm_query);
                    bufs.push(&p.norm_conv);
                    bufs.push(&p.conv_w);
                }
                push_hc(&mut bufs, &l.attn_hc);
                push_hc(&mut bufs, &l.mlp_hc);
                match &l.mixer {
                    Mixer::Gdn(g) => {
                        g.in_proj.push_buffers(&mut bufs);
                        bufs.push(&g.conv_w);
                        bufs.push(&g.a_log);
                        bufs.push(&g.dt_bias);
                        bufs.push(&g.norm_w);
                        g.out_proj.push_buffers(&mut bufs);
                    }
                    Mixer::Qsa(q) => {
                        q.in_proj.push_buffers(&mut bufs);
                        bufs.push(&q.q_norm);
                        bufs.push(&q.k_norm);
                        bufs.push(&q.idx_q_norm);
                        bufs.push(&q.idx_k_norm);
                        q.o_proj.push_buffers(&mut bufs);
                    }
                }
                bufs.push(&l.mlp.gate_w);
                l.mlp.routed.push_buffers(&mut bufs);
                l.mlp.shared_gate_up.push_buffers(&mut bufs);
                l.mlp.shared_down.push_buffers(&mut bufs);
                push_qw(&mut bufs, &l.mlp.shared_gate);
            }
            if let Some(ec) = &expert_cache {
                ec.with_residency_buffers(|ec_bufs| {
                    let mut all: Vec<&B::Buffer> = Vec::with_capacity(bufs.len() + ec_bufs.len());
                    all.extend_from_slice(&bufs);
                    all.extend_from_slice(ec_bufs);
                    ctx.wire_buffers(&all).ok()
                })
            } else {
                ctx.wire_buffers(&bufs).ok()
            }
        };

        let lm_head_mib = lm_head.len_bytes() / (1024 * 1024);
        let (ple_bits_actual, ple_mib) =
            layers
                .iter()
                .find_map(|l| l.ple.as_ref())
                .map_or((0, 0), |p| {
                    let bytes = match &p.table {
                        PleTable::Resident(ResidentPleBuffers {
                            table_w,
                            table_s,
                            table_b,
                            ..
                        }) => table_w.len_bytes() + table_s.len_bytes() + table_b.len_bytes(),
                        PleTable::Disk(_) | PleTable::Progressive { .. } => 0,
                    };
                    (p.bits, bytes / (1024 * 1024))
                });

        const GIB: u64 = 1024 * 1024 * 1024;
        let requested_gdn_dtype = if opts.gdn_state_dtype.is_compact() {
            opts.gdn_state_dtype
        } else if let Ok(v) = std::env::var("TENSA_GDN_STATE_DTYPE") {
            GdnStateDtype::from_env_str(&v).unwrap_or(GdnStateDtype::Fp32)
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 36 * GIB
            && pipes.has_gdn_int8_state()
        {
            // Bank-conflict-free INT8 GDN (`clade:RFC-132` R3) is both faster than FP16 on A100
            // (22.95 vs 23.99 ms/cyc at B=32 K=2) and halves GDN state VRAM.
            GdnStateDtype::Int8PerRow
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 60 * GIB
            && pipes.has_gdn_fp16_state()
        {
            GdnStateDtype::Fp16
        } else {
            GdnStateDtype::Fp32
        };
        let gdn_state_dtype = match requested_gdn_dtype {
            GdnStateDtype::Int8PerRow if pipes.has_gdn_int8_state() => GdnStateDtype::Int8PerRow,
            GdnStateDtype::Int8PerRow if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            GdnStateDtype::Fp16 if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            _ => GdnStateDtype::Fp32,
        };

        let (paged_kv_policy, paged_kv_mode) = if let Ok(v) = std::env::var("TENSA_QWEN4_PAGED_KV")
        {
            let low = v.trim().to_ascii_lowercase();
            match low.as_str() {
                "off" | "0" | "false" | "no" | "disabled" => {
                    (PagedKvPolicy::Off, QsaKvMode::ContiguousBf16)
                }
                "auto" => (PagedKvPolicy::Auto, QsaKvMode::PagedQ4Nvme),
                "bf16" | "paged_bf16" => (PagedKvPolicy::On, QsaKvMode::PagedBf16),
                "q4" | "paged_q4" => (PagedKvPolicy::On, QsaKvMode::PagedQ4),
                "1" | "true" | "yes" | "on" | "enabled" | "nvme" | "paged_q4_nvme" => {
                    (PagedKvPolicy::On, QsaKvMode::PagedQ4Nvme)
                }
                _ => (opts.paged_kv_policy, opts.paged_kv_mode),
            }
        } else {
            let mode = if opts.paged_kv_mode == QsaKvMode::ContiguousBf16 {
                QsaKvMode::PagedQ4Nvme
            } else {
                opts.paged_kv_mode
            };
            (opts.paged_kv_policy, mode)
        };
        let paged_kv_threshold = std::env::var("TENSA_QWEN4_PAGED_KV_THRESHOLD")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(opts.paged_kv_threshold);
        let paged_kv_hot_tokens = std::env::var("TENSA_QWEN4_KV_HOT_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v >= PAGE_TOKENS)
            .unwrap_or_else(|| opts.paged_kv_hot_tokens.max(PAGE_TOKENS));
        let paged_kv_spill_dir = opts
            .paged_kv_spill_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_QWEN4_KV_SPILL_DIR").map(std::path::PathBuf::from));
        let kv_snapshot_dir = opts
            .kv_snapshot_dir
            .clone()
            .unwrap_or_else(default_snapshot_dir);
        let quant_tag = format!(
            "dense={}|ple={}|lm={}|vocab={}",
            dense_bits, opts.ple_bits, opts.lm_head_bits, opts.vocab_filter
        );
        let snapshot_fingerprint =
            ModelFingerprint::compute(&config.text_config, model_dir, &quant_tag);

        tracing::info!(
            device = ctx.device_name(),
            load_secs = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            marlin_repack_ms = format_args!("{marlin_repack_ms:.1}"),
            dense_bits = %dense_bits,
            gdn_state_dtype = ?gdn_state_dtype,
            paged_kv_policy = %paged_kv_policy,
            paged_kv_threshold,
            paged_kv_mode = ?paged_kv_mode,
            paged_kv_hot_tokens,
            vocab_filter = %opts.vocab_filter,
            active_vocab = lm_head.out_dim(),
            lm_head_bits = lm_head.bits(),
            lm_head_mib,
            ple_bits = ple_bits_actual,
            ple_mib,
            ple_resident = opts.ple_resident && !ple_disk,
            ple_disk,
            compressed_count,
            fold_one,
            has_mtp = mtp.is_some(),
            wired_mib = residency.as_ref().map_or(0, |r| r.allocated_bytes() / (1024 * 1024)),
            "loaded 40-layer Qwen4Model"
        );

        let vision = LazyVisionTower::init(
            &*ctx,
            model_dir,
            &repo,
            config.vision_config.as_ref(),
            opts.vision_policy,
        )?;
        let mut model = Self {
            ctx,
            pipes,
            config,
            embed,
            layers,
            final_hc,
            lm_head,
            vocab_map,
            mtp,
            dflash2,
            vision,
            eos_token_id,
            gdn_state_dtype,
            paged_kv_policy,
            paged_kv_threshold,
            paged_kv_mode,
            paged_kv_hot_tokens,
            paged_kv_spill_dir,
            kv_snapshot_dir,
            snapshot_fingerprint,
            expert_cache,
            lora_adapter: None,
            prefill_accelerator: None,
            prefill_accelerated_chunks: AtomicUsize::new(0),
            _residency: residency,
        };
        if let Some((accel_name, pending)) = pending_accel {
            let accel = finalize_pending_accelerator(&accel_name, pending, |a| {
                a.validate_model(&model.prefill_context())
            });
            model.prefill_accelerator = accel;
        }
        // Eager startup GPU residency page-in (opt-out via `TENSA_STARTUP_PAGE_IN=0` or
        // `ModelLoadOptions::startup_page_in = false`, `clade:DES-566`) so the first inference
        // request avoids cold `IOAccelerator` page-table wiring stalls.
        if opts.startup_page_in && startup_page_in_from_env() && model._residency.is_some() {
            let handled_by_accel = model
                .prefill_accelerator
                .as_deref()
                .and_then(|accel| match accel.warmup_page_in(&model.prefill_context()) {
                    Ok(handled) => Some(handled),
                    Err(err) => {
                        tracing::warn!(
                            accelerator = accel.name(),
                            error = %err,
                            "prefill accelerator startup page-in failed; falling back to generic GPU page-in"
                        );
                        None
                    }
                })
                .unwrap_or(false);
            if !handled_by_accel {
                model.run_generic_startup_page_in();
            }
        }
        if let Some(lora_dir) = opts.lora_dir.clone().or_else(lora_dir_from_env) {
            let mounted = model.load_lora_dir(&lora_dir)?;
            tracing::info!(
                lora_dir = %lora_dir.display(),
                mounted_slices = mounted,
                "hot-mounted LoRA adapter at load time"
            );
        }
        Ok(model)
    }

    /// Assembles a [`Qwen4Model`] from already-loaded layers and weights (used by the GGUF loader
    /// to share GPU residency wiring, GDN state dtype selection, Paged KV setup, startup page-in,
    /// and LoRA mounting with the SafeTensors loader).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_from_gguf_parts(
        ctx: Arc<B>,
        pipes: Qwen4Kernels<B>,
        config: Qwen4Config,
        embed: QuantWeight<B>,
        layers: Vec<Layer<B>>,
        final_hc: GatedResidual<B>,
        lm_head: LinearWeight<B>,
        vocab_map: Option<Arc<VocabProjectionMap<B>>>,
        dflash2: Option<Arc<DFlash2Model<B>>>,
        eos_token_id: i32,
        model_path: &Path,
        opts: &ModelLoadOptions,
        pending_accel: Option<(String, crate::engine::PendingPrefillAccelerator<B>)>,
        load_started: Instant,
        quant_summary: &str,
    ) -> Result<Self> {
        let residency = {
            let mut bufs: Vec<&B::Buffer> = Vec::with_capacity(1900);
            fn push_qw<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, q: &'a QuantWeight<B>) {
                v.push(&q.w_q);
                v.push(&q.scales);
                v.push(&q.biases);
            }
            fn push_hc<'a, B: Backend>(v: &mut Vec<&'a B::Buffer>, h: &'a GatedResidual<B>) {
                v.push(&h.hc_norm);
                h.down.push_buffers(v);
                h.up.push_buffers(v);
            }
            push_qw(&mut bufs, &embed);
            lm_head.push_buffers(&mut bufs);
            if let Some(vm) = &vocab_map {
                bufs.push(&vm.compact_to_orig);
                bufs.push(&vm.orig_to_compact);
            }
            push_hc(&mut bufs, &final_hc);
            for l in &layers {
                if let Some(p) = &l.ple {
                    push_qw(&mut bufs, &p.key_proj);
                    push_qw(&mut bufs, &p.value_proj);
                    bufs.push(&p.norm_key);
                    bufs.push(&p.norm_query);
                    bufs.push(&p.norm_conv);
                    bufs.push(&p.conv_w);
                }
                push_hc(&mut bufs, &l.attn_hc);
                push_hc(&mut bufs, &l.mlp_hc);
                match &l.mixer {
                    Mixer::Gdn(g) => {
                        g.in_proj.push_buffers(&mut bufs);
                        bufs.push(&g.conv_w);
                        bufs.push(&g.a_log);
                        bufs.push(&g.dt_bias);
                        bufs.push(&g.norm_w);
                        g.out_proj.push_buffers(&mut bufs);
                    }
                    Mixer::Qsa(q) => {
                        q.in_proj.push_buffers(&mut bufs);
                        bufs.push(&q.q_norm);
                        bufs.push(&q.k_norm);
                        bufs.push(&q.idx_q_norm);
                        bufs.push(&q.idx_k_norm);
                        q.o_proj.push_buffers(&mut bufs);
                    }
                }
                bufs.push(&l.mlp.gate_w);
                l.mlp.routed.push_buffers(&mut bufs);
                l.mlp.shared_gate_up.push_buffers(&mut bufs);
                l.mlp.shared_down.push_buffers(&mut bufs);
                push_qw(&mut bufs, &l.mlp.shared_gate);
            }
            ctx.wire_buffers(&bufs).ok()
        };

        const GIB: u64 = 1024 * 1024 * 1024;
        let requested_gdn_dtype = if opts.gdn_state_dtype.is_compact() {
            opts.gdn_state_dtype
        } else if let Ok(v) = std::env::var("TENSA_GDN_STATE_DTYPE") {
            GdnStateDtype::from_env_str(&v).unwrap_or(GdnStateDtype::Fp32)
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 36 * GIB
            && pipes.has_gdn_int8_state()
        {
            GdnStateDtype::Int8PerRow
        } else if ctx.caps().is_wide_gpu
            && ctx.recommended_max_working_set_bytes() >= 60 * GIB
            && pipes.has_gdn_fp16_state()
        {
            GdnStateDtype::Fp16
        } else {
            GdnStateDtype::Fp32
        };
        let gdn_state_dtype = match requested_gdn_dtype {
            GdnStateDtype::Int8PerRow if pipes.has_gdn_int8_state() => GdnStateDtype::Int8PerRow,
            GdnStateDtype::Int8PerRow if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            GdnStateDtype::Fp16 if pipes.has_gdn_fp16_state() => GdnStateDtype::Fp16,
            _ => GdnStateDtype::Fp32,
        };

        let (paged_kv_policy, paged_kv_mode) = if let Ok(v) = std::env::var("TENSA_QWEN4_PAGED_KV")
        {
            let low = v.trim().to_ascii_lowercase();
            match low.as_str() {
                "off" | "0" | "false" | "no" | "disabled" => {
                    (PagedKvPolicy::Off, QsaKvMode::ContiguousBf16)
                }
                "auto" => (PagedKvPolicy::Auto, QsaKvMode::PagedQ4Nvme),
                "bf16" | "paged_bf16" => (PagedKvPolicy::On, QsaKvMode::PagedBf16),
                "q4" | "paged_q4" => (PagedKvPolicy::On, QsaKvMode::PagedQ4),
                "1" | "true" | "yes" | "on" | "enabled" | "nvme" | "paged_q4_nvme" => {
                    (PagedKvPolicy::On, QsaKvMode::PagedQ4Nvme)
                }
                _ => (opts.paged_kv_policy, opts.paged_kv_mode),
            }
        } else {
            let mode = if opts.paged_kv_mode == QsaKvMode::ContiguousBf16 {
                QsaKvMode::PagedQ4Nvme
            } else {
                opts.paged_kv_mode
            };
            (opts.paged_kv_policy, mode)
        };
        let paged_kv_threshold = std::env::var("TENSA_QWEN4_PAGED_KV_THRESHOLD")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(opts.paged_kv_threshold);
        let paged_kv_hot_tokens = std::env::var("TENSA_QWEN4_KV_HOT_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v >= PAGE_TOKENS)
            .unwrap_or_else(|| opts.paged_kv_hot_tokens.max(PAGE_TOKENS));
        let paged_kv_spill_dir = opts
            .paged_kv_spill_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_QWEN4_KV_SPILL_DIR").map(std::path::PathBuf::from));
        let kv_snapshot_dir = opts
            .kv_snapshot_dir
            .clone()
            .unwrap_or_else(default_snapshot_dir);
        let quant_tag = format!(
            "gguf={quant_summary}|dense={}|lm={}|vocab={}",
            opts.dense_bits, opts.lm_head_bits, opts.vocab_filter
        );
        let fp_dir = if model_path.is_file() {
            model_path.parent().unwrap_or(model_path)
        } else {
            model_path
        };
        let snapshot_fingerprint =
            ModelFingerprint::compute(&config.text_config, fp_dir, &quant_tag);

        tracing::info!(
            device = ctx.device_name(),
            load_secs = format_args!("{:.2}", load_started.elapsed().as_secs_f64()),
            layers = layers.len(),
            gguf_quant = quant_summary,
            dense_bits = %opts.dense_bits,
            gdn_state_dtype = ?gdn_state_dtype,
            active_vocab = lm_head.out_dim(),
            lm_head_bits = lm_head.bits(),
            ple_disk = true,
            wired_mib = residency.as_ref().map_or(0, |r| r.allocated_bytes() / (1024 * 1024)),
            "loaded GGUF Qwen4Model (native 3D GGUF MoE + on-disk GGUF PLE)"
        );

        let mut model = Self {
            ctx,
            pipes,
            config,
            embed,
            layers,
            final_hc,
            lm_head,
            vocab_map,
            mtp: None,
            dflash2,
            vision: LazyVisionTower::Disabled,
            eos_token_id,
            gdn_state_dtype,
            paged_kv_policy,
            paged_kv_threshold,
            paged_kv_mode,
            paged_kv_hot_tokens,
            paged_kv_spill_dir,
            kv_snapshot_dir,
            snapshot_fingerprint,
            expert_cache: None,
            lora_adapter: None,
            prefill_accelerator: None,
            prefill_accelerated_chunks: AtomicUsize::new(0),
            _residency: residency,
        };
        if let Some((accel_name, pending)) = pending_accel {
            let accel = finalize_pending_accelerator(&accel_name, pending, |a| {
                a.validate_model(&model.prefill_context())
            });
            model.prefill_accelerator = accel;
        }
        if opts.startup_page_in && startup_page_in_from_env() && model._residency.is_some() {
            let handled_by_accel = model
                .prefill_accelerator
                .as_deref()
                .and_then(|accel| match accel.warmup_page_in(&model.prefill_context()) {
                    Ok(handled) => Some(handled),
                    Err(err) => {
                        tracing::warn!(
                            accelerator = accel.name(),
                            error = %err,
                            "prefill accelerator startup page-in failed; falling back to generic GPU page-in"
                        );
                        None
                    }
                })
                .unwrap_or(false);
            if !handled_by_accel {
                model.run_generic_startup_page_in();
            }
        }
        if let Some(lora_dir) = opts.lora_dir.clone().or_else(lora_dir_from_env) {
            let mounted = model.load_lora_dir(&lora_dir)?;
            tracing::info!(
                lora_dir = %lora_dir.display(),
                mounted_slices = mounted,
                "hot-mounted LoRA adapter at load time"
            );
        }
        Ok(model)
    }
}

impl<B: Backend> Qwen4Model<B> {
    pub(crate) fn run_generic_startup_page_in(&self) {
        let t_pi = Instant::now();
        let h_bytes = (self.config.text_config.hc_count as usize)
            .saturating_mul(self.config.text_config.hidden_size as usize)
            .saturating_mul(2);
        if let (Ok(mut id_buf), Ok(tmp_h)) = (
            self.ctx.alloc_buffer(4, Placement::Host),
            self.ctx.alloc_buffer(h_bytes, Placement::DeviceUntracked),
        ) && id_buf.write_slice(&[0_i32]).is_ok()
            && let Ok(mut b) = self.ctx.begin_concurrent_batch(true)
            && self
                .pipes
                .embedding_tile(
                    &mut b,
                    id_buf.view(),
                    self.embed.w_q.view(),
                    self.embed.scales.view(),
                    self.embed.biases.view(),
                    tmp_h.view(),
                    EmbedParams {
                        s: 1,
                        d: self.config.text_config.hidden_size,
                        hc: self.config.text_config.hc_count,
                        bits: self.embed.bits,
                        g: self.embed.group_size,
                    },
                )
                .is_ok()
            && b.commit_and_wait().is_ok()
        {
            tracing::info!(
                gpu_page_in_ms = format_args!("{:.1}", t_pi.elapsed().as_secs_f64() * 1e3),
                "completed startup GPU residency page-in"
            );
        }
    }

    /// Returns the active external prefill accelerator name, if one is attached (`clade:DES-566`).
    #[must_use]
    pub fn prefill_accelerator_name(&self) -> Option<&str> {
        self.prefill_accelerator
            .as_deref()
            .map(PrefillAccelerator::name)
    }

    /// Returns the cumulative number of 512-token chunks processed by the attached external
    /// prefill accelerator.
    #[must_use]
    pub fn prefill_accelerated_chunks(&self) -> usize {
        self.prefill_accelerated_chunks.load(Ordering::Relaxed)
    }

    /// Returns the preferred solo cooperative prefill window budget (in 512-token chunks) for the
    /// attached external prefill accelerator, defaulting to `4` when none is attached.
    #[must_use]
    pub fn prefill_accelerator_solo_window_chunks(&self) -> usize {
        self.prefill_accelerator
            .as_deref()
            .map_or(DEFAULT_SOLO_PREFILL_WINDOW_CHUNKS, |a| {
                a.preferred_solo_window_chunks().max(1)
            })
    }

    pub(crate) fn prefill_context(&self) -> Qwen4PrefillContext<'_, B> {
        Qwen4PrefillContext::new(self)
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn layer_ref(&self, idx: usize) -> Option<&Layer<B>> {
        self.layers.get(idx)
    }

    pub(crate) fn eos_token_id(&self) -> i32 {
        self.eos_token_id
    }

    pub(crate) fn has_accelerator_runtime_blocker(&self) -> bool {
        self.lora_adapter.is_some() || self.expert_cache.is_some()
    }

    pub(crate) fn all_raw_routed_moe(&self) -> bool {
        self.layers
            .iter()
            .all(|l| matches!(l.mlp.routed, MoeRoutedWeights::Raw { .. }))
    }

    pub(crate) fn ple_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.ple.is_some().then_some(i))
            .collect()
    }

    pub(crate) fn for_each_routed_weight_buffer(&self, f: &mut dyn FnMut(&B::Buffer)) {
        for layer in &self.layers {
            f(&layer.mlp.gate_w);
            if let MoeRoutedWeights::Raw {
                switch_gate_w,
                switch_gate_s,
                switch_gate_b,
                switch_up_w,
                switch_up_s,
                switch_up_b,
                switch_down_w,
                switch_down_s,
                switch_down_b,
            } = &layer.mlp.routed
            {
                f(switch_gate_w);
                f(switch_gate_s);
                f(switch_gate_b);
                f(switch_up_w);
                f(switch_up_s);
                f(switch_up_b);
                f(switch_down_w);
                f(switch_down_s);
                f(switch_down_b);
            }
        }
    }

    pub(crate) fn can_use_prefill_accelerator(
        &self,
        cache: &ModelCache<B>,
        prefill_chunk: usize,
    ) -> bool {
        self.prefill_accelerator.is_some()
            && !self.has_accelerator_runtime_blocker()
            && cache_allows_prefill_accelerator(cache, prefill_chunk)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_prefill_accelerator_window(
        &self,
        token_ids: &[i32],
        max_chunks: usize,
        prefill_chunk: usize,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        ids_buf: &mut B::Buffer,
        prefill_h_buf: Option<&B::Buffer>,
        prev_chunk_last_h: Option<&B::Buffer>,
        had_prev_chunk_h: &mut bool,
        cancel: &AtomicBool,
    ) -> Result<usize> {
        let Some(accel) = self.prefill_accelerator.as_deref() else {
            return Ok(0);
        };
        if !self.can_use_prefill_accelerator(cache, prefill_chunk) || max_chunks == 0 {
            return Ok(0);
        }
        let available_chunks = (token_ids.len() / 512).min(max_chunks);
        let min_chunks = accel.min_window_chunks().max(1);
        if available_chunks < min_chunks {
            return Ok(0);
        }
        let window_tokens = &token_ids[..available_chunks * 512];
        let ctx = self.prefill_context();
        let consumed = accel.prefill_window(
            &ctx,
            window_tokens,
            cache,
            scratch,
            ids_buf,
            prefill_h_buf,
            prev_chunk_last_h,
            had_prev_chunk_h,
            cancel,
        )?;
        if consumed > window_tokens.len() || !consumed.is_multiple_of(512) {
            return Err(EngineError::InvalidInput(format!(
                "prefill accelerator `{}` returned invalid consumed token count {consumed} \
                 (window={})",
                accel.name(),
                window_tokens.len()
            )));
        }
        if consumed > 0 {
            self.prefill_accelerated_chunks
                .fetch_add(consumed / 512, Ordering::Relaxed);
        }
        Ok(consumed)
    }

    /// Returns the attached DFlash2 parallel block draft model, if loaded.
    #[must_use]
    pub fn dflash2(&self) -> Option<&DFlash2Model<B>> {
        self.dflash2.as_deref()
    }

    /// Returns the active hot-mounted LoRA adapter name, if any (`clade:DES-478` V5-P4).
    #[must_use]
    pub fn active_lora_name(&self) -> Option<&str> {
        self.lora_adapter.as_deref().map(|a| a.name.as_str())
    }

    /// Loads a PEFT / `tensa train` LoRA directory (`adapter_config.json` +
    /// `adapter_model.safetensors`) onto GPU and hot-mounts it onto this model without touching
    /// the 4-bit base weights or rebuilding `MTLResidencySet`.
    ///
    /// Returns the number of mounted LoRA projection slices.
    ///
    /// # Errors
    ///
    /// Propagates file/safetensors errors or dimension mismatches against the target model.
    pub fn load_lora_dir(&mut self, dir: &Path) -> Result<usize> {
        let adapter = Arc::new(LoraAdapter::from_dir(self.ctx.as_ref(), dir)?);
        self.attach_lora_adapter(adapter)
    }

    /// Hot-mounts a preloaded [`LoraAdapter`] onto matching QSA/GDN/Shared-MLP projections.
    /// Replaces any previously mounted adapter atomically; base 4-bit weights are untouched.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if backend LoRA kernels are unavailable or if any
    /// adapter slice exceeds the target projection's input/output dimensions.
    pub fn attach_lora_adapter(&mut self, adapter: Arc<LoraAdapter<B>>) -> Result<usize> {
        if !self.pipes.has_lora() {
            return Err(EngineError::InvalidConfig(
                "LoRA GPU kernels are unavailable on this backend".to_owned(),
            ));
        }
        self.detach_lora_adapter();
        let d = self.config.text_config.hidden_size;
        let shared_inter = self.config.text_config.shared_expert_intermediate_size;
        let mut mounted = 0_usize;

        for (li, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.mixer {
                Mixer::Qsa(qsa) => {
                    let mut in_slices = Vec::new();
                    let in_stride = qsa.in_proj.out_dim();
                    for (target, col_off) in [
                        (LoraTargetModule::QsaInProj, 0_u32),
                        (LoraTargetModule::QsaQ, 0_u32),
                        (LoraTargetModule::QsaK, qsa.splits[0]),
                        (LoraTargetModule::QsaV, qsa.splits[1]),
                    ] {
                        if let Some(pair) = adapter.pairs.get(&(li, target)) {
                            if pair.in_dim != d || col_off.saturating_add(pair.out_dim) > in_stride
                            {
                                return Err(EngineError::InvalidConfig(format!(
                                    "layer {li} {target:?} LoRA shape ({}, {}) incompatible with \
                                     qsa.in_proj ({d}, {in_stride}) at offset {col_off}",
                                    pair.in_dim, pair.out_dim
                                )));
                            }
                            in_slices.push(LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: col_off,
                            });
                            mounted += 1;
                        }
                    }
                    if !in_slices.is_empty() {
                        qsa.lora_in = Some(Arc::new(LoraProjectionHook {
                            slices: in_slices,
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                    }
                    if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::QsaO)) {
                        let o_in = self.config.text_config.num_attention_heads
                            * self.config.text_config.head_dim;
                        if pair.in_dim != o_in || pair.out_dim > qsa.o_proj.out_dim() {
                            return Err(EngineError::InvalidConfig(format!(
                                "layer {li} QsaO LoRA shape ({}, {}) incompatible with qsa.o_proj \
                                 ({o_in}, {})",
                                pair.in_dim,
                                pair.out_dim,
                                qsa.o_proj.out_dim()
                            )));
                        }
                        qsa.lora_o = Some(Arc::new(LoraProjectionHook {
                            slices: vec![LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: 0,
                            }],
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                        mounted += 1;
                    }
                }
                Mixer::Gdn(gdn) => {
                    if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::GdnInProj)) {
                        if pair.in_dim != d || pair.out_dim > gdn.in_proj.out_dim() {
                            return Err(EngineError::InvalidConfig(format!(
                                "layer {li} GdnInProj LoRA shape ({}, {}) incompatible with \
                                 gdn.in_proj ({d}, {})",
                                pair.in_dim,
                                pair.out_dim,
                                gdn.in_proj.out_dim()
                            )));
                        }
                        gdn.lora_in = Some(Arc::new(LoraProjectionHook {
                            slices: vec![LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: 0,
                            }],
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                        mounted += 1;
                    }
                    if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::GdnOutProj)) {
                        let gdn_o_in = self.config.text_config.linear_num_value_heads
                            * self.config.text_config.linear_value_head_dim;
                        if pair.in_dim != gdn_o_in || pair.out_dim > gdn.out_proj.out_dim() {
                            return Err(EngineError::InvalidConfig(format!(
                                "layer {li} GdnOutProj LoRA shape ({}, {}) incompatible with \
                                 gdn.out_proj ({gdn_o_in}, {})",
                                pair.in_dim,
                                pair.out_dim,
                                gdn.out_proj.out_dim()
                            )));
                        }
                        gdn.lora_out = Some(Arc::new(LoraProjectionHook {
                            slices: vec![LoraBoundSlice {
                                pair: pair.clone(),
                                col_offset: 0,
                            }],
                            mid_buf: adapter.mid_buf.clone(),
                        }));
                        mounted += 1;
                    }
                }
            }

            let mut sh_gu_slices = Vec::new();
            let sh_gu_stride = layer.mlp.shared_gate_up.out_dim();
            for (target, col_off) in [
                (LoraTargetModule::SharedGate, 0_u32),
                (LoraTargetModule::SharedUp, shared_inter),
            ] {
                if let Some(pair) = adapter.pairs.get(&(li, target)) {
                    if pair.in_dim != d || col_off.saturating_add(pair.out_dim) > sh_gu_stride {
                        return Err(EngineError::InvalidConfig(format!(
                            "layer {li} {target:?} LoRA shape ({}, {}) incompatible with \
                             shared_gate_up ({d}, {sh_gu_stride}) at offset {col_off}",
                            pair.in_dim, pair.out_dim
                        )));
                    }
                    sh_gu_slices.push(LoraBoundSlice {
                        pair: pair.clone(),
                        col_offset: col_off,
                    });
                    mounted += 1;
                }
            }
            if !sh_gu_slices.is_empty() {
                layer.mlp.lora_shared_gate_up = Some(Arc::new(LoraProjectionHook {
                    slices: sh_gu_slices,
                    mid_buf: adapter.mid_buf.clone(),
                }));
            }
            if let Some(pair) = adapter.pairs.get(&(li, LoraTargetModule::SharedDown)) {
                if pair.in_dim != shared_inter || pair.out_dim > layer.mlp.shared_down.out_dim() {
                    return Err(EngineError::InvalidConfig(format!(
                        "layer {li} SharedDown LoRA shape ({}, {}) incompatible with shared_down \
                         ({shared_inter}, {})",
                        pair.in_dim,
                        pair.out_dim,
                        layer.mlp.shared_down.out_dim()
                    )));
                }
                layer.mlp.lora_shared_down = Some(Arc::new(LoraProjectionHook {
                    slices: vec![LoraBoundSlice {
                        pair: pair.clone(),
                        col_offset: 0,
                    }],
                    mid_buf: adapter.mid_buf.clone(),
                }));
                mounted += 1;
            }
        }

        self.lora_adapter = Some(adapter);
        Ok(mounted)
    }

    /// Detaches any mounted LoRA adapter, restoring bit-identical base model forward execution
    /// with zero GPU launches or barriers.
    pub fn detach_lora_adapter(&mut self) {
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Qsa(qsa) => {
                    qsa.lora_in = None;
                    qsa.lora_o = None;
                }
                Mixer::Gdn(gdn) => {
                    gdn.lora_in = None;
                    gdn.lora_out = None;
                }
            }
            layer.mlp.lora_shared_gate_up = None;
            layer.mlp.lora_shared_down = None;
        }
        self.lora_adapter = None;
    }

    /// Extracts one dequantized FP32 embedding vector `[hidden_size]` for `token_id`.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or out-of-range errors.
    pub fn embed_row_f32(&self, token_id: u32) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; self.config.text_config.hidden_size as usize];
        self.embed_row_f32_into(token_id, &mut out)?;
        Ok(out)
    }

    /// Extracts one target `embed_tokens` row directly into `out` (`len == hidden_size`) with
    /// zero heap allocation on unified-memory backends (`clade:DES-477` V4-P2).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `token_id` or `out.len()` is out of range.
    pub fn embed_row_f32_into(&self, token_id: u32, out: &mut [f32]) -> Result<()> {
        extract_quant_embed_row_into(
            &*self.ctx,
            &self.pipes,
            &self.embed,
            &self.config.text_config,
            token_id,
            out,
        )
    }

    /// Returns live statistics of the optional bounded SLRU GPU Slab Expert Cache (`None` when
    /// running in full-resident mode).
    #[must_use]
    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_deref().map(ExpertSlabCache::stats)
    }

    /// Returns the active output vocabulary size (`<= config.text_config.vocab_size`).
    #[must_use]
    pub const fn active_vocab(&self) -> u32 {
        self.lm_head.out_dim()
    }

    /// Returns the configured paged KV activation policy (`Auto` by default: `> 32K` -> paged Q4 +
    /// NVMe, `<= 32K` -> lossless contiguous BF16).
    #[must_use]
    pub const fn paged_kv_policy(&self) -> PagedKvPolicy {
        self.paged_kv_policy
    }

    /// Returns `true` when Layer-1 PLE n-gram rows are streamed on demand via `pread`
    /// (`TENSA_PLE_DISK=1` / `--ple-disk`) instead of resident in GPU memory.
    #[must_use]
    pub fn has_disk_ple(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(
                l.ple.as_ref().map(|p| p.table.active_ref()),
                Some(PleTableRef::Disk(_))
            )
        })
    }

    /// Returns `true` when routed MoE experts are served through the bounded SLRU slab cache.
    #[must_use]
    pub const fn has_expert_cache(&self) -> bool {
        self.expert_cache.is_some()
    }

    /// Returns `true` when paged KV is forced on for all context lengths (`PagedKvPolicy::On`).
    #[must_use]
    pub const fn always_uses_paged_kv(&self) -> bool {
        matches!(self.paged_kv_policy, PagedKvPolicy::On)
    }

    /// Returns `true` when a session sized for `max_ctx` tokens should use paged Q4 + NVMe KV.
    #[must_use]
    pub const fn should_use_paged_kv(&self, max_ctx: u32) -> bool {
        match self.paged_kv_policy {
            PagedKvPolicy::Off => false,
            PagedKvPolicy::On => true,
            PagedKvPolicy::Auto => max_ctx > self.paged_kv_threshold,
        }
    }

    /// Returns the configured QSA KV storage mode used when paged KV is active.
    #[must_use]
    pub const fn paged_kv_mode(&self) -> QsaKvMode {
        self.paged_kv_mode
    }

    /// Returns the configured storage precision for Gated DeltaNet recurrent states.
    #[must_use]
    pub const fn gdn_state_dtype(&self) -> GdnStateDtype {
        self.gdn_state_dtype
    }

    /// Returns this model's deterministic KV snapshot compatibility fingerprint.
    #[must_use]
    pub const fn snapshot_fingerprint(&self) -> &ModelFingerprint {
        &self.snapshot_fingerprint
    }

    /// Returns the root directory used for persisted KV snapshots.
    #[must_use]
    pub fn kv_snapshot_dir(&self) -> &Path {
        &self.kv_snapshot_dir
    }

    /// Atomically persists `cache` (and optional prefix `token_ids`) as named snapshot `name`
    /// under `self.kv_snapshot_dir()`.
    ///
    /// # Errors
    ///
    /// Propagates validation, overwrite-conflict, GPU sync, or filesystem errors.
    pub fn save_cache_snapshot(
        &self,
        cache: &mut ModelCache<B>,
        token_ids: &[u32],
        name: &str,
        overwrite: bool,
    ) -> Result<SavedSnapshotInfo> {
        save_cache_snapshot(
            &*self.ctx,
            &self.config.text_config,
            &self.snapshot_fingerprint,
            cache,
            self.eos_token_id,
            token_ids,
            &self.kv_snapshot_dir,
            name,
            overwrite,
        )
    }

    /// Loads persisted snapshot `name` from `self.kv_snapshot_dir()` into a ready GPU
    /// [`ModelCache`] (mounting `kv_pages.spill` read-only with a lazy CoW overlay for
    /// `PagedQ4Nvme` snapshots).
    ///
    /// # Errors
    ///
    /// Propagates validation, missing-snapshot, fingerprint-mismatch, checksum, or IO errors.
    pub fn load_cache_snapshot(&self, name: &str) -> Result<LoadedSnapshot<B>> {
        load_cache_snapshot(
            &*self.ctx,
            &self.config.text_config,
            &self.snapshot_fingerprint,
            &self.kv_snapshot_dir,
            name,
            self.paged_kv_spill_dir.as_deref(),
            Some(self.paged_kv_hot_tokens),
        )
    }

    /// Lists all persisted KV snapshots under `self.kv_snapshot_dir()`.
    ///
    /// # Errors
    ///
    /// Propagates directory read errors.
    pub fn list_cache_snapshots(&self) -> Result<Vec<SavedSnapshotInfo>> {
        list_cache_snapshots(&self.kv_snapshot_dir, Some(&self.snapshot_fingerprint))
    }

    /// Deletes persisted KV snapshot `name` from `self.kv_snapshot_dir()`.
    ///
    /// # Errors
    ///
    /// Propagates validation or filesystem errors.
    pub fn delete_cache_snapshot(&self, name: &str) -> Result<bool> {
        delete_cache_snapshot(&self.kv_snapshot_dir, name)
    }

    /// Whether single-graph `K = 2` Batched MTP (`verify3`) is supported on this backend.
    #[must_use]
    pub fn supports_batched_mtp_k2(&self) -> bool {
        self.mtp.is_some()
            && self.pipes.has_gdn_verify3_batched()
            && self.config.text_config.linear_key_head_dim == 128
    }

    /// Returns the loaded `lm_head` quantization bit-width (`8`, `6`, or `4`).
    #[must_use]
    pub const fn lm_head_bits(&self) -> u32 {
        self.lm_head.bits()
    }

    #[inline]
    fn vocab_c2o(&self) -> Option<B::View<'_>> {
        self.vocab_map.as_ref().map(|m| m.compact_to_orig.view())
    }

    /// Maps an original full-vocabulary token ID to its compact active-vocabulary index (or
    /// returns `Some(orig)` when no vocabulary filter is active).
    #[must_use]
    pub(crate) fn orig_to_compact_id(&self, orig: u32) -> Option<u32> {
        match &self.vocab_map {
            Some(vm) => vm.orig_to_compact(orig),
            None => (orig < self.active_vocab()).then_some(orig),
        }
    }

    /// Builds GPU penalty `(tok_ids, tok_counts, unique_n)` buffers, automatically remapping
    /// original token IDs to compact indices when `--vocab-filter` is active.
    pub(crate) fn build_penalty_bufs(
        &self,
        freq_map: &HashMap<u32, u32>,
    ) -> Result<Option<PenaltyBuffers<B>>> {
        if freq_map.is_empty() {
            return Ok(None);
        }
        let mut ids = Vec::with_capacity(freq_map.len());
        let mut cnts = Vec::with_capacity(freq_map.len());
        for (&orig_id, &cnt) in freq_map {
            let mapped = match &self.vocab_map {
                Some(vm) => match vm.orig_to_compact(orig_id) {
                    Some(c) => c,
                    None => continue,
                },
                None => orig_id,
            };
            ids.push(mapped);
            cnts.push(cnt);
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let n = u32::try_from(ids.len()).unwrap_or(0);
        Ok(Some((
            self.ctx.buffer_from_slice(&ids)?,
            self.ctx.buffer_from_slice(&cnts)?,
            n,
        )))
    }

    /// Opens an unretained batch for decode / MTP steps, enabling concurrent DAG execution when
    /// the backend's [`tensa_qwen4_backend::LaunchTuning::concurrent_decode`] opts into it.
    pub(crate) fn begin_decode_batch(&self) -> Result<B::Batch> {
        Ok(self.ctx.begin(BatchOptions {
            concurrent: self.pipes.tuning().concurrent_decode,
            caller_keeps_alive: true,
        })?)
    }

    /// Reference to the underlying backend `B`.
    #[must_use]
    pub fn ctx(&self) -> &B {
        self.ctx.as_ref()
    }

    /// Shared handle to the underlying backend `B`.
    #[must_use]
    pub fn shared_ctx(&self) -> Arc<B> {
        Arc::clone(&self.ctx)
    }

    /// Reference to the preloaded kernel set.
    #[must_use]
    pub const fn pipes(&self) -> &Qwen4Kernels<B> {
        &self.pipes
    }

    /// Whether this checkpoint includes an embedded Lightning MTP draft head.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Primary EOS token ID (`i32`) used for PLE n-gram boundary clamping.
    #[must_use]
    pub const fn primary_eos_id(&self) -> i32 {
        self.eos_token_id
    }

    /// Parsed [`Qwen4Config`].
    #[must_use]
    pub const fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Host Apple Silicon GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Backend-neutral hardware capabilities of the GPU running this model.
    #[must_use]
    pub fn device_caps(&self) -> DeviceCaps {
        self.ctx.caps()
    }

    /// Device-recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.ctx.recommended_max_working_set_bytes()
    }

    /// Total weight bytes kept resident by the backend residency set.
    #[must_use]
    pub fn wired_bytes(&self) -> u64 {
        self._residency
            .as_ref()
            .map_or(0, ResidencySet::allocated_bytes)
    }

    /// Current total GPU bytes allocated on the device.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.ctx.current_allocated_bytes()
    }

    /// Size in bytes of the loaded Qwen4 kernel library.
    #[must_use]
    pub fn kernel_library_bytes(&self) -> usize {
        self.pipes.library_bytes()
    }

    /// Deep-clones an existing [`ModelCache`] on GPU (for `/v1/state/fork` and `PrefixCache`).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or command-buffer errors.
    pub fn clone_cache(&self, cache: &ModelCache<B>) -> Result<ModelCache<B>> {
        cache.clone_on_gpu(
            &*self.ctx,
            &self.pipes,
            &self.config.text_config,
            self.eos_token_id,
        )
    }

    /// Compresses dense BF16 QSA layers inside a frozen `PrefixCache` snapshot into compact
    /// symmetric INT8 (`LayerCache::QsaFrozenQ8`, `clade:DES-477` V4-P3), cutting KV memory by
    /// `>= 2x` (plus trimming `max_ctx - offset` slack). Enabled by default; opt-out via
    /// `TENSA_PREFIX_CACHE_Q8=0`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or kernel dispatch errors.
    pub fn compress_cache_for_prefix(&self, cache: &mut ModelCache<B>) -> Result<usize> {
        let disabled = std::env::var("TENSA_PREFIX_CACHE_Q8")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        if disabled || !self.pipes.has_qsa_kv_q8() {
            return Ok(0);
        }
        cache.compress_qsa_to_q8(&*self.ctx, &self.pipes, &self.config.text_config)
    }

    /// Resets a recycled [`ModelCache`] in place for a new request without reallocating its
    /// underlying GPU buffers (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_cache(&self, cache: &mut ModelCache<B>, required_ctx: u32) -> Result<()> {
        if self.should_use_paged_kv(required_ctx) != cache.is_paged() {
            *cache = self.new_cache(required_ctx)?;
            return Ok(());
        }
        cache.reset_in_place(
            &*self.ctx,
            &self.pipes,
            &self.config.text_config,
            required_ctx,
            self.eos_token_id,
        )
    }

    /// Resets a recycled [`ModelCache`] into a contiguous (non-paged) QSA layout for multimodal
    /// sessions (`clade:DES-508`), reallocating if the recycled cache was paged.
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or allocation errors.
    pub fn reset_contiguous_cache(
        &self,
        cache: &mut ModelCache<B>,
        required_ctx: u32,
    ) -> Result<()> {
        if cache.is_paged() {
            *cache = self.new_contiguous_cache(required_ctx)?;
            return Ok(());
        }
        cache.reset_in_place(
            &*self.ctx,
            &self.pipes,
            &self.config.text_config,
            required_ctx,
            self.eos_token_id,
        )
    }

    /// Resets a recycled [`ModelCache`] in place for [`Self::prefill_batched_sampled`], skipping
    /// all 60 GDN `cuMemsetD8Async` calls when varlen batched GDN prefill (`zero_init = 1`) is
    /// available (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU memset or capacity-growth errors.
    pub fn reset_cache_for_batched_prefill(
        &self,
        cache: &mut ModelCache<B>,
        required_ctx: u32,
    ) -> Result<()> {
        if self.pipes.has_gdn_varlen_prefill()
            && self.config.text_config.linear_key_head_dim == 128
            && self.config.text_config.linear_conv_kernel_dim == 4
        {
            cache.reset_in_place_lazy(
                &*self.ctx,
                &self.pipes,
                &self.config.text_config,
                required_ctx,
                self.eos_token_id,
            )
        } else {
            self.reset_cache(cache, required_ctx)
        }
    }

    /// Allocates a fresh 40-layer GPU cache for [`Self::prefill_batched_sampled`], deferring GDN
    /// zero-initialization to `gdn_varlen_prefill_batched(zero_init=1)` when available
    /// (`clade:RFC-132`).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_cache_for_batched_prefill(&self, max_ctx: u32) -> Result<ModelCache<B>> {
        let lazy = self.pipes.has_gdn_varlen_prefill()
            && self.config.text_config.linear_key_head_dim == 128
            && self.config.text_config.linear_conv_kernel_dim == 4;
        ModelCache::new_for_batched_prefill(
            &*self.ctx,
            &self.config.text_config,
            max_ctx,
            self.eos_token_id,
            self.gdn_state_dtype,
            lazy,
        )
    }

    /// Runs a tiny 4-token prefill + 1-token decode warmup pass so GPU shader pipelines and
    /// residency page tables are hot before the server serves Request #1.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn warmup(&self) -> Result<()> {
        let mut cache = self.new_cache(64)?;
        let prompt = [1_u32, 2, 3, 4];
        let eos = self.config.all_eos_token_ids();
        let depth = usize::from(self.has_mtp()) * 2;
        let _ = self.generate_streaming_with_cache(
            &mut cache,
            &prompt,
            4,
            &eos,
            depth,
            SamplingConfig::default(),
            None,
            |_| ControlFlow::Continue(()),
        )?;
        Ok(())
    }

    /// Runs a lightweight single-dispatch GPU residency heartbeat (`clade:DES-476` P5) during idle
    /// server pauses so unified-memory `MTLResidencySet` page tables and GPU clocks remain warm
    /// across multi-agent tool-use gaps without allocating any KV cache.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn keepwarm_tick(&self) -> Result<()> {
        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let id_buf = self.ctx.buffer_from_slice(&[0_i32])?;
        let out_buf = self
            .ctx
            .alloc_buffer((hc as usize) * (d as usize) * 2, Placement::Device)?;
        let mut batch = self.ctx.begin_concurrent_batch(true)?;
        self.pipes.embedding_tile(
            &mut batch,
            id_buf.view(),
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            out_buf.view(),
            EmbedParams {
                s: 1,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Prefills `token_ids` into `cache` (advancing both 40-layer hybrid state and the 1-layer
    /// MTP cache when available) without generating output tokens.
    ///
    /// Returns `Ok(true)` if completed, or `Ok(false)` if `cancel` was tripped mid-prefill.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn prefill_only(
        &self,
        token_ids: &[u32],
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        if token_ids.is_empty() {
            return Ok(true);
        }
        let tc = &self.config.text_config;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let needed = cache
            .processed_tokens
            .saturating_add(u32::try_from(token_ids.len()).unwrap_or(0))
            .saturating_add(16);
        cache.ensure_capacity(&*self.ctx, &self.pipes, tc, needed)?;

        let use_mtp = self.mtp.is_some();
        if use_mtp && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(cache.new_mtp_layer(&*self.ctx, tc)?);
        }

        let prefill_chunk = cache.max_prefill_chunk(512);
        let max_s = u32::try_from(token_ids.len().clamp(1, prefill_chunk)).unwrap_or(1);
        let scratch = self.new_scratch_for_ctx(max_s, cache.max_ctx)?;
        let tok_out = self.ctx.alloc_buffer(4, Placement::Host)?;
        let prefill_h = if use_mtp {
            Some(
                self.ctx
                    .alloc_buffer((max_s as usize) * (hc_d as usize) * 2, Placement::Device)?,
            )
        } else {
            None
        };
        let mut prev_h = if use_mtp {
            Some(
                cache.last_h.take().unwrap_or(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::Device)?,
                ),
            )
        } else {
            None
        };
        let mut had_prev = cache.processed_tokens > 0;

        let mut ids_buf = self
            .ctx
            .alloc_buffer((max_s as usize) * 4, Placement::Host)?;
        let ids_i32: Vec<i32> = token_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let accel_consumed = self.try_run_prefill_accelerator_window(
            &ids_i32,
            usize::MAX,
            prefill_chunk,
            cache,
            &scratch,
            &mut ids_buf,
            prefill_h.as_ref(),
            prev_h.as_ref(),
            &mut had_prev,
            cancel,
        )?;
        for chunk in ids_i32[accel_consumed..].chunks(prefill_chunk) {
            if cancel.load(Ordering::Relaxed) {
                cache.last_h = prev_h;
                return Ok(false);
            }
            let cs = u32::try_from(chunk.len()).unwrap_or(1);
            ids_buf.write_slice(chunk)?;
            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                cs,
                cache,
                &scratch,
                None,
                prefill_h.as_ref().map(B::Buffer::view),
                tok_out.view(),
                None,
                SamplingConfig::default(),
                0,
                None,
                None,
                true,
                false, // `prefill_only` skips final_hc + lm_head + argmax completely!
                None,
            )?;
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(ph_prev)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h.as_ref(),
                prev_h.as_ref(),
            ) {
                if had_prev {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        ph_prev.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                if cs > 1 {
                    let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs - 1,
                        mtp_c,
                        &scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    ph.view(),
                    ph_prev.view(),
                    (cs - 1) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev = true;
            }
            batch.commit_and_wait()?;
        }
        cache.last_h = prev_h.take();
        Ok(true)
    }

    /// Allocates a fresh 40-layer GPU cache for up to `max_ctx` tokens.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_cache(&self, max_ctx: u32) -> Result<ModelCache<B>> {
        if self.should_use_paged_kv(max_ctx) {
            let hot_pages = self.paged_kv_hot_tokens.div_ceil(PAGE_TOKENS).max(1);
            let mut pcfg =
                PagedKvConfig::new(max_ctx.max(PAGE_TOKENS), hot_pages, self.paged_kv_mode)?;
            if let Some(ref dir) = self.paged_kv_spill_dir {
                pcfg = pcfg.with_spill_dir(dir.clone());
            }
            return ModelCache::new_paged(
                &*self.ctx,
                &self.config.text_config,
                &pcfg,
                self.eos_token_id,
                self.gdn_state_dtype,
            );
        }
        ModelCache::new_with_gdn_dtype(
            &*self.ctx,
            &self.config.text_config,
            max_ctx,
            self.eos_token_id,
            self.gdn_state_dtype,
        )
    }

    /// Allocates a fresh contiguous (non-paged) 40-layer GPU cache for up to `max_ctx` tokens,
    /// bypassing [`Self::should_use_paged_kv`] for multimodal MRoPE sessions (`clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_contiguous_cache(&self, max_ctx: u32) -> Result<ModelCache<B>> {
        ModelCache::new_with_gdn_dtype(
            &*self.ctx,
            &self.config.text_config,
            max_ctx,
            self.eos_token_id,
            self.gdn_state_dtype,
        )
    }

    /// Allocates a static GPU [`Scratch`] arena for sequences up to `max_s`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_scratch(&self, max_s: u32) -> Result<Scratch<B>> {
        Scratch::with_max_ctx_and_vocab(
            &*self.ctx,
            &self.config.text_config,
            max_s,
            16_384,
            self.active_vocab(),
        )
    }

    /// Allocates a static GPU [`Scratch`] arena for sequences up to `max_s` and context
    /// up to `max_ctx`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_scratch_for_ctx(&self, max_s: u32, max_ctx: u32) -> Result<Scratch<B>> {
        Scratch::with_max_ctx_and_vocab(
            &*self.ctx,
            &self.config.text_config,
            max_s,
            max_ctx,
            self.active_vocab(),
        )
    }

    /// Allocates reusable activation scratch + host-visible I/O buffers for iteration-level
    /// continuous-batching decode up to `max_batch` concurrent sequences and `max_ctx` context.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_batched_decode_workspace(
        &self,
        max_batch: u32,
        max_ctx: u32,
    ) -> Result<BatchedDecodeWorkspace<B>> {
        let cap = max_batch.max(1);
        let scratch = Scratch::for_batched_decode(
            &*self.ctx,
            &self.config.text_config,
            cap,
            max_ctx,
            self.active_vocab(),
        )?;
        let io_bytes = (cap as usize).saturating_mul(4).max(16);
        let ids_buf = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_tok_buf = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_tok_alt = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_prob_buf = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let out_prob_alt = self.ctx.alloc_buffer(io_bytes, Placement::Host)?;
        let (slot_table, slot_table_alt, layer_slot_offs, ple_slot_offs) =
            if self.pipes.has_batched_slot_tables() {
                let align64 = |n: usize| (n + 63) & !63;
                let cap_usize = cap as usize;
                let mut cursor = 0_usize;
                let mut layer_offs = Vec::with_capacity(self.layers.len());
                let mut ple_offs = Vec::with_capacity(self.layers.len());
                for layer in &self.layers {
                    if layer.ple.is_some() {
                        ple_offs.push(cursor);
                        cursor += align64(cap_usize.saturating_mul(PLE_SLOT_DESC_BYTES));
                    } else {
                        ple_offs.push(usize::MAX);
                    }
                    layer_offs.push(cursor);
                    let desc_bytes = match layer.mixer {
                        Mixer::Gdn(_) => GDN_SLOT_DESC_BYTES,
                        Mixer::Qsa(_) => QSA_SLOT_DESC_BYTES,
                    };
                    cursor += align64(cap_usize.saturating_mul(desc_bytes));
                }
                let buf0 = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
                let buf1 = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
                (Some(buf0), Some(buf1), layer_offs, ple_offs)
            } else {
                (None, None, Vec::new(), Vec::new())
            };
        Ok(BatchedDecodeWorkspace {
            scratch,
            ids_buf,
            out_tok_buf,
            out_tok_alt,
            out_prob_buf,
            out_prob_alt,
            slot_table,
            slot_table_alt,
            layer_slot_offs,
            ple_slot_offs,
            mtp: None,
            mtp_k2: None,
            mtp_k3: None,
            pending_prime: None,
            async_prime: false,
            prefill_scratch: None,
            prefill_h_save: None,
            prefill_ids_buf: None,
            prefill_mtp_ids_buf: None,
            prefill_gdn_descs: None,
            prefill_sample_descs: None,
            dflash2_cap_buf: None,
            max_batch: cap,
            max_ctx,
        })
    }

    /// Ensures `ws` has sufficient batch capacity and sparse-indexer context headroom for
    /// `(batch_size, max_ctx)`, reallocating only when needed.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn ensure_batched_workspace(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        batch_size: u32,
        max_ctx: u32,
    ) -> Result<()> {
        if batch_size <= ws.max_batch && max_ctx <= ws.max_ctx {
            return Ok(());
        }
        ws.drain_pending()?;
        let async_prime = ws.async_prime;
        let next_batch = batch_size.max(ws.max_batch).next_power_of_two().min(64);
        let next_ctx = max_ctx
            .max(ws.max_ctx)
            .next_power_of_two()
            .clamp(4096, 131_072);
        *ws = self.new_batched_decode_workspace(next_batch, next_ctx)?;
        ws.set_async_prime(async_prime);
        Ok(())
    }

    /// Asynchronously submits ONE batched decode step (`clade:RFC-129` M3 1-step overlap).
    ///
    /// When `input` is [`BatchedTokenInput::DeviceRing(prev_ring)`], the GPU directly reads the
    /// previous step's sampled tokens from `ws.out_tok_ring[prev_ring]` on the same FIFO stream
    /// (zero CPU↔GPU roundtrip!) and writes this step's outputs into `prev_ring ^ 1`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on length/capacity mismatch or propagates GPU errors.
    pub fn submit_batched_decode_async(
        &self,
        input: BatchedTokenInput<'_>,
        caches: &mut [&mut ModelCache<B>],
        slots: &[BatchedSlotSampling<'_, B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<PendingBatchedDecode<B>> {
        let b = caches.len();
        if b == 0 || slots.len() != b {
            return Err(EngineError::InvalidInput(format!(
                "batched decode length mismatch: caches={b}, slots={}",
                slots.len()
            )));
        }
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;
        let tc = &self.config.text_config;

        let ring_idx = match input {
            BatchedTokenInput::Host(token_ids) => {
                if token_ids.len() != b {
                    return Err(EngineError::InvalidInput(format!(
                        "batched decode token_ids mismatch: caches={b}, token_ids={}",
                        token_ids.len()
                    )));
                }
                ws.drain_pending()?;
                let mut max_ctx_needed = ws.max_ctx;
                for cache in caches.iter_mut() {
                    let need = cache.processed_tokens.saturating_add(2);
                    cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
                    max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
                }
                self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
                ws.ids_buf.write_slice(token_ids)?;
                0
            }
            BatchedTokenInput::DeviceRing(prev_ring) => {
                // Must NEVER reallocate live GPU cache/workspace buffers while `prev_ring` is
                // still executing on GPU.
                if b_u32 > ws.max_batch {
                    return Err(EngineError::InvalidInput(format!(
                        "overlapped batch size {b} exceeds workspace capacity {}",
                        ws.max_batch
                    )));
                }
                for cache in caches.iter() {
                    if cache.processed_tokens.saturating_add(2) > cache.max_ctx
                        || cache.max_ctx > ws.max_ctx
                    {
                        return Err(EngineError::InvalidInput(
                            "insufficient KV/workspace headroom for overlapped step".to_owned(),
                        ));
                    }
                }
                prev_ring ^ 1
            }
        };

        let use_slot_table = b >= 2 && self.fill_batched_slot_table_ring(ws, ring_idx, caches)?;
        let mut batch = self.ctx.begin_concurrent_batch(false)?;
        if use_slot_table {
            Self::register_indirect_caches(&mut batch, caches, None)?;
        }
        let slot_table_arg = if use_slot_table {
            let tbl = if ring_idx & 1 == 0 {
                ws.slot_table.as_ref()
            } else {
                ws.slot_table_alt.as_ref()
            };
            tbl.map(|buf| {
                (
                    buf.view(),
                    ws.layer_slot_offs.as_slice(),
                    ws.ple_slot_offs.as_slice(),
                )
            })
        } else {
            None
        };
        let ids_view = match input {
            BatchedTokenInput::Host(_) => ws.ids_buf.view(),
            BatchedTokenInput::DeviceRing(prev_ring) => ws.out_tok_ring_buf(prev_ring).view(),
        };
        let out_tok_view = ws.out_tok_ring_buf(ring_idx).view();
        let out_prob_view = ws.out_prob_ring_buf(ring_idx).view();
        self.encode_batched_decode_step_inner(
            &mut batch,
            ids_view,
            caches,
            &ws.scratch,
            out_tok_view,
            Some(out_prob_view),
            slots,
            slot_table_arg,
        )?;
        let pending = batch.commit_async();
        Ok(PendingBatchedDecode {
            pending,
            ring_idx,
            batch_size: b,
        })
    }

    /// Runs ONE synchronous iteration-level continuous-batching decode step across `B` independent
    /// active sequences (`caches.len() == token_ids.len() == slots.len()`), amortizing all dense
    /// projection, Hyper-Connection, MoE, and `lm_head` weight reads across all `B` sequences in
    /// ONE GPU command list while updating each sequence's independent PLE/GDN/QSA cache state in
    /// parallel!
    ///
    /// Returns the `B` newly sampled token IDs in slot order.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on length mismatch or propagates GPU errors.
    pub fn step_batched_decode(
        &self,
        token_ids: &[i32],
        caches: &mut [&mut ModelCache<B>],
        slots: &[BatchedSlotSampling<'_, B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<u32>> {
        let pending = self.submit_batched_decode_async(
            BatchedTokenInput::Host(token_ids),
            caches,
            slots,
            ws,
        )?;
        let mut sampled = Vec::with_capacity(caches.len());
        pending.wait_and_read(ws, &mut sampled)?;
        Ok(sampled)
    }

    /// Returns `true` when zero-copy pointer-swap `K = 1` Batched MTP speculative decoding can run
    /// on all `caches` (requires embedded MTP head, Metal/CUDA pointer-table batched kernels, `D ==
    /// 128`, `B >= 2`, aligned `mtp_layer` + `last_h` on every cache, and dense QSA context `<=
    /// indexer_budget`).
    #[must_use]
    pub fn can_batched_mtp(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let tc = &self.config.text_config;
        if self.mtp.is_none()
            || !self.pipes.has_batched_slot_tables()
            || tc.linear_key_head_dim != 128
            || caches.len() < 2
        {
            return false;
        }
        caches.iter().all(|c| {
            let aligned_mtp = match c.mtp_layer.as_ref() {
                Some(LayerCache::Qsa { offset, .. }) => {
                    c.processed_tokens > 0 && *offset == c.processed_tokens - 1
                }
                _ => false,
            };
            aligned_mtp
                && c.last_h.is_some()
                && c.processed_tokens.saturating_add(2) <= tc.indexer_budget
        })
    }

    /// Lazily allocates `ws.mtp` sized for `ws.max_batch` concurrent K=1 MTP slots.
    fn ensure_batched_mtp_workspace(&self, ws: &mut BatchedDecodeWorkspace<B>) -> Result<()> {
        if ws.mtp.is_some() {
            return Ok(());
        }
        let tc = &self.config.text_config;
        let cap = ws.max_batch;
        let cap_usize = cap as usize;
        let two_cap = cap.saturating_mul(2);
        let two_cap_usize = two_cap as usize;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize).saturating_mul(2);

        let verify_scratch =
            Scratch::for_batched_decode(&*self.ctx, tc, two_cap, ws.max_ctx, self.active_vocab())?;
        let io_b = cap_usize.saturating_mul(4).max(16);
        let io_2b = two_cap_usize.saturating_mul(4).max(16);
        let draft_h_in = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let prime_ids_buf = self.ctx.alloc_buffer(io_b, Placement::Host)?;
        let verify_ids_buf = self.ctx.alloc_buffer(io_2b, Placement::Host)?;
        let verify_out_buf = self.ctx.alloc_buffer(io_2b, Placement::Host)?;
        let verify_accepted_buf = self.ctx.alloc_zeroed_buffer(io_2b, Placement::Host)?;
        let sample_slot_descs = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(std::mem::size_of::<BatchedSampleSlotDesc>())
                .max(64),
            Placement::Host,
        )?;
        let draft_dist_buf = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(MTP_SPARSE_DIST_M as usize)
                .saturating_mul(8)
                .max(64),
            Placement::Device,
        )?;
        let verify_h_out = self
            .ctx
            .alloc_buffer(two_cap_usize * hc_d_bytes, Placement::Device)?;

        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let gdn_conv_bytes =
            ((tc.linear_conv_kernel_dim.saturating_sub(1)) as usize) * (conv_dim as usize) * 2;
        let gdn_rec_bytes = self
            .gdn_state_dtype
            .state_bytes(
                tc.linear_num_value_heads as usize,
                tc.linear_value_head_dim as usize,
                tc.linear_key_head_dim as usize,
            )
            .ok_or_else(|| {
                EngineError::InvalidInput("GDN recurrent state size overflow".to_owned())
            })?;
        let ple_conv_slots =
            ((tc.ple_conv_kernel_size.saturating_sub(1)) as usize).saturating_mul(tc.ngram_size);
        let ple_conv_bytes = ple_conv_slots.saturating_mul(hc_d_bytes).max(64);
        let ple_tail_bytes = tc.ngram_size.saturating_sub(1).saturating_mul(4).max(16);

        let align64 = |n: usize| (n + 63) & !63;
        let mut cursor = 0_usize;
        let last_h_gather_off = cursor;
        cursor += align64(cap_usize * 16);
        let mtp_draft_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);

        let use_gdn_1write = self.pipes.has_gdn_verify_1write() && tc.linear_conv_kernel_dim == 4;
        let replay_layer_bytes = cap_usize
            .saturating_mul(tc.linear_num_value_heads as usize)
            .saturating_mul(GDN_REPLAY_HEAD_BYTES);
        let mut prime_cursor = align64(cap_usize * 16) + align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mut spec_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec_ple_tail = Vec::with_capacity(self.layers.len());
        let mut gdn_pre0_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_pre1_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_ver2_offs = Vec::with_capacity(self.layers.len());
        let mut replay_gdn_qkvgb = Vec::with_capacity(self.layers.len());
        let mut gdn_ver1w_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_replay_offs = Vec::with_capacity(self.layers.len());
        let mut qsa_ver2_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver0_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver1_offs = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            if layer.ple.is_some() {
                let mut pc = Vec::with_capacity(cap_usize);
                let mut pt = Vec::with_capacity(cap_usize);
                for _ in 0..cap_usize {
                    pc.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pt.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                }
                spec_ple_conv.push(pc);
                spec_ple_tail.push(pt);
                ple_ver0_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver1_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
            } else {
                spec_ple_conv.push(Vec::new());
                spec_ple_tail.push(Vec::new());
                ple_ver0_offs.push(usize::MAX);
                ple_ver1_offs.push(usize::MAX);
            }
            match layer.mixer {
                Mixer::Gdn(_) => {
                    let mut recs = Vec::with_capacity(cap_usize);
                    let mut convs = Vec::with_capacity(cap_usize);
                    for _ in 0..cap_usize {
                        recs.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                        );
                        convs.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                    }
                    spec_gdn_rec.push(recs);
                    spec_gdn_conv.push(convs);
                    if use_gdn_1write {
                        gdn_pre0_offs.push(usize::MAX);
                        gdn_pre1_offs.push(usize::MAX);
                        gdn_ver2_offs.push(usize::MAX);
                        gdn_ver1w_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES);
                        gdn_replay_offs.push(prime_cursor);
                        prime_cursor += align64(cap_usize * GDN_VERIFY2_SLOT_DESC_BYTES);
                        replay_gdn_qkvgb.push(Some(
                            self.ctx
                                .alloc_buffer(replay_layer_bytes.max(64), Placement::Device)?,
                        ));
                    } else {
                        gdn_pre0_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_pre1_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_ver2_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_VERIFY2_SLOT_DESC_BYTES);
                        gdn_ver1w_offs.push(usize::MAX);
                        gdn_replay_offs.push(usize::MAX);
                        replay_gdn_qkvgb.push(None);
                    }
                    qsa_ver2_offs.push(usize::MAX);
                }
                Mixer::Qsa(_) => {
                    spec_gdn_rec.push(Vec::new());
                    spec_gdn_conv.push(Vec::new());
                    gdn_pre0_offs.push(usize::MAX);
                    gdn_pre1_offs.push(usize::MAX);
                    gdn_ver2_offs.push(usize::MAX);
                    gdn_ver1w_offs.push(usize::MAX);
                    gdn_replay_offs.push(usize::MAX);
                    replay_gdn_qkvgb.push(None);
                    qsa_ver2_offs.push(cursor);
                    cursor += align64(two_cap_usize * QSA_SLOT_DESC_BYTES);
                }
            }
        }

        let dummy_mtp_qsa = ModelCache::new_qsa_layer(&*self.ctx, tc, 4)?;
        let slot_table = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
        let prime_slot_table = self
            .ctx
            .alloc_buffer(prime_cursor.max(64), Placement::Host)?;
        let replay_steps_buf = if use_gdn_1write {
            Some(self.ctx.alloc_zeroed_buffer(io_b, Placement::Host)?)
        } else {
            None
        };
        ws.mtp = Some(BatchedMtpWorkspace {
            verify_scratch,
            draft_h_in,
            prime_ids_buf,
            verify_ids_buf,
            verify_out_buf,
            verify_accepted_buf,
            sample_slot_descs,
            draft_dist_buf,
            verify_h_out,
            spec_gdn_rec,
            spec_gdn_conv,
            spec_ple_conv,
            spec_ple_tail,
            dummy_mtp_qsa,
            slot_table,
            prime_slot_table,
            last_h_gather_off,
            last_h_scatter_off: 0,
            mtp_prime_qsa_off: align64(cap_usize * 16),
            mtp_draft_qsa_off,
            gdn_pre0_offs,
            gdn_pre1_offs,
            gdn_ver2_offs,
            use_gdn_1write,
            replay_gdn_qkvgb,
            replay_steps_buf,
            gdn_ver1w_offs,
            gdn_replay_offs,
            qsa_ver2_offs,
            ple_ver0_offs,
            ple_ver1_offs,
        });
        Ok(())
    }

    /// Runs ONE lossless zero-copy pointer-swap `K = 1` Batched MTP speculative decode cycle
    /// across `B` concurrent greedy sequences (`B >= 2`):
    /// 1. **Batched 1-layer MTP Draft** (`S = B`, `~0.45 ms`): drafts 1 candidate token per slot.
    /// 2. **Batched 40-layer Main Model Verify** (`S = 2 * B`, `[B accepted | B draft]` layout):
    ///    reads each GDN `rec_state` ONCE, writes accepted state in-place and speculative state to
    ///    `spec_gdn_rec` (100% CUDA Graph captured!).
    /// 3. **Zero-Copy Commit**:
    ///    - Accepted slots (`draft == pred_0`, not EOS, `max_accept >= 2`): O(1) pointer swap of
    ///      `rec_state` / `conv_state` / `ple`, QSA `offset += 2`, emits `[draft, pred_1]`, primes
    ///      `(h_0, draft)` into `cache.mtp_layer` (`< 0.08 ms`).
    ///    - Rejected slots (or EOS / 1-token cap): zero rollback (accepted state already
    ///      in-place!), QSA `offset += 1`, emits `[pred_0]`.
    ///
    /// Leaves every `cache` in exact aligned state (`mtp_layer.offset == processed_tokens - 1`,
    /// `last_h` updated) so sessions can join, leave, or finish on any step with zero drift.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_mtp_decode_sampled(cur_toks, eos_ids, max_accept, None, caches, ws)
    }

    /// Runs ONE lossless zero-copy pointer-swap `K = 1` Batched MTP speculative decode cycle
    /// supporting both greedy (`slots = None` or all greedy) and per-slot stochastic
    /// temperature/top-p/top-k/min-p sampling (`clade:RFC-129` M2) inside ONE constant CUDA Graph!
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_decode_sampled(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        let b = caches.len();
        if b < 2
            || cur_toks.len() != b
            || max_accept.len() != b
            || slots.is_some_and(|s| s.len() != b)
        {
            return Err(EngineError::InvalidInput(format!(
                "batched MTP decode length mismatch: b={b}, cur_toks={}, max_accept={}",
                cur_toks.len(),
                max_accept.len()
            )));
        }
        let use_stochastic = slots.is_some_and(|sl| sl.iter().any(|s| !s.sampling.is_greedy()));
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(EngineError::InvalidInput(
                "batched MTP requested on model without MTP head".to_owned(),
            ));
        };
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;
        let s2_u32 = b_u32.saturating_mul(2);
        let tc = &self.config.text_config;
        let hc = tc.hc_count;
        let d = tc.hidden_size;
        let hc_d = hc.checked_mul(d).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc_d as usize) * 2;
        let r_idx = tc.indexer_compress_ratio.max(1);

        let mut max_ctx_needed = ws.max_ctx;
        for cache in caches.iter_mut() {
            let need = cache.processed_tokens.saturating_add(4);
            if need > cache.max_ctx {
                ws.drain_pending()?;
            }
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
        }
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
        self.ensure_batched_mtp_workspace(ws)?;
        let async_prime = ws.async_prime;
        let mut prev_prime = ws.pending_prime.take();

        let Some(mtp_ws) = ws.mtp.as_mut() else {
            return Err(EngineError::InvalidInput(
                "failed to initialize batched MTP workspace".to_owned(),
            ));
        };

        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        // -------------------------------------------------------------------
        // 1. Populate Unified Draft (`S = B`) + Verify (`S = 2 * B`) Slot Table & Input Tokens
        //    Token layout in `verify_ids_buf`: `[cur_tok[0..B], draft_tok[0..B]]`. Draft's
        //    `argmax_bf16_mapped` writes `draft_tok[0..B]` directly into `verify_ids_buf[B..2B]` on
        //    GPU so Draft + 40-layer Verify execute as ONE fused CUDA Graph with ZERO intermediate
        //    host-device synchronization!
        // -------------------------------------------------------------------
        mtp_ws.verify_ids_buf.write_slice(cur_toks)?;
        if use_stochastic && let Some(sl) = slots {
            let descs: Vec<BatchedSampleSlotDesc> = sl
                .iter()
                .map(|s| BatchedSampleSlotDesc {
                    inv_temp: if s.sampling.is_greedy() {
                        0.0
                    } else {
                        1.0 / s.sampling.temperature
                    },
                    top_p: s.sampling.top_p,
                    min_p: s.sampling.min_p,
                    top_k: s.sampling.top_k,
                    rng_seed: s.step_seed,
                    ..BatchedSampleSlotDesc::default()
                })
                .collect();
            mtp_ws.sample_slot_descs.write_slice(&descs)?;
        }
        {
            let bytes = mtp_ws.slot_table.as_mut_bytes()?;
            for (slot_i, cache) in caches.iter().enumerate() {
                let Some(LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    offset,
                    max_ctx,
                }) = cache.mtp_layer.as_ref()
                else {
                    return Err(EngineError::InvalidInput(
                        "missing mtp_layer QSA cache on batched MTP slot".to_owned(),
                    ));
                };
                let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                    k_cache.view().gpu_address(),
                    v_cache.view().gpu_address(),
                    pending_k.view().gpu_address(),
                    block_keys.view().gpu_address(),
                ) else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU addresses for batched MTP QSA cache".to_owned(),
                    ));
                };
                let Some(last_h) = cache.last_h.as_ref() else {
                    return Err(EngineError::InvalidInput(
                        "missing last_h on batched MTP slot".to_owned(),
                    ));
                };
                let Some(lh_addr) = last_h.view().gpu_address() else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP last_h".to_owned(),
                    ));
                };
                let lh_off = mtp_ws.last_h_gather_off + slot_i * 16;
                write_u64(bytes, lh_off, lh_addr);
                write_u32(bytes, lh_off + 8, u32::try_from(slot_i).unwrap_or(0));
                write_u32(bytes, lh_off + 12, 0);
                let off = mtp_ws.mtp_draft_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                write_u64(bytes, off, kc);
                write_u64(bytes, off + 8, vc);
                write_u64(bytes, off + 16, pk);
                write_u64(bytes, off + 24, bk);
                write_u32(bytes, off + 32, *offset);
                write_u32(bytes, off + 36, *max_ctx);
                write_u32(bytes, off + 40, (*offset + 1) / r_idx);
                write_u32(bytes, off + 44, 0);
            }
            for (li, layer) in self.layers.iter().enumerate() {
                if layer.ple.is_some() && mtp_ws.ple_ver0_offs[li] != usize::MAX {
                    for (slot_i, cache) in caches.iter().enumerate() {
                        let LayerCache::DeltaNet {
                            ple_ngram_tail: Some(ple_nt),
                            ple_conv_state: Some(ple_cs),
                            ple_active,
                            ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing PLE cache on batched MTP verify".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        let (
                            Some(p_nt),
                            Some(n_nt),
                            Some(s_nt),
                            Some(p_cs),
                            Some(n_cs),
                            Some(s_cs),
                        ) = (
                            ple_nt[cur_p].view().gpu_address(),
                            ple_nt[nxt_p].view().gpu_address(),
                            mtp_ws.spec_ple_tail[li][slot_i].view().gpu_address(),
                            ple_cs[cur_p].view().gpu_address(),
                            ple_cs[nxt_p].view().gpu_address(),
                            mtp_ws.spec_ple_conv[li][slot_i].view().gpu_address(),
                        )
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched MTP PLE".to_owned(),
                            ));
                        };
                        let off0 = mtp_ws.ple_ver0_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off0, p_nt);
                        write_u64(bytes, off0 + 8, n_nt);
                        write_u64(bytes, off0 + 16, p_cs);
                        write_u64(bytes, off0 + 24, n_cs);
                        let off1 = mtp_ws.ple_ver1_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off1, n_nt);
                        write_u64(bytes, off1 + 8, s_nt);
                        write_u64(bytes, off1 + 16, n_cs);
                        write_u64(bytes, off1 + 24, s_cs);
                    }
                }
                match &layer.mixer {
                    Mixer::Gdn(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                recurrent_state,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on batched MTP verify".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            let (Some(p_c), Some(n_c), Some(s_c), Some(rec), Some(spec_rec)) = (
                                conv_state[cur_c].view().gpu_address(),
                                conv_state[nxt_c].view().gpu_address(),
                                mtp_ws.spec_gdn_conv[li][slot_i].view().gpu_address(),
                                recurrent_state.view().gpu_address(),
                                mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP GDN".to_owned(),
                                ));
                            };
                            if mtp_ws.use_gdn_1write {
                                let off1w = mtp_ws.gdn_ver1w_offs[li]
                                    + slot_i * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES;
                                write_u64(bytes, off1w, p_c);
                                write_u64(bytes, off1w + 8, n_c);
                                write_u64(bytes, off1w + 16, s_c);
                                write_u64(bytes, off1w + 24, 0);
                                write_u64(bytes, off1w + 32, 0);
                                write_u64(bytes, off1w + 40, rec);
                                write_u64(bytes, off1w + 48, spec_rec);
                                write_u64(bytes, off1w + 56, 0);
                            } else {
                                let off0 = mtp_ws.gdn_pre0_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off0, p_c);
                                write_u64(bytes, off0 + 8, n_c);
                                write_u64(bytes, off0 + 16, rec);
                                let off1 = mtp_ws.gdn_pre1_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off1, n_c);
                                write_u64(bytes, off1 + 8, s_c);
                                write_u64(bytes, off1 + 16, spec_rec);
                                let off2 =
                                    mtp_ws.gdn_ver2_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                                write_u64(bytes, off2, rec);
                                write_u64(bytes, off2 + 8, spec_rec);
                            }
                        }
                    }
                    Mixer::Qsa(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                pending_k,
                                block_keys,
                                offset,
                                max_ctx,
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA cache on batched MTP verify".to_owned(),
                                ));
                            };
                            let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                                k_cache.view().gpu_address(),
                                v_cache.view().gpu_address(),
                                pending_k.view().gpu_address(),
                                block_keys.view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP QSA".to_owned(),
                                ));
                            };
                            // Token 0 at `[slot_i]` (`offset`), Token 1 at `[b + slot_i]` (`offset
                            // + 1`)
                            for (tok_j, pos_off) in [(slot_i, *offset), (b + slot_i, *offset + 1)] {
                                let off = mtp_ws.qsa_ver2_offs[li] + tok_j * QSA_SLOT_DESC_BYTES;
                                write_u64(bytes, off, kc);
                                write_u64(bytes, off + 8, vc);
                                write_u64(bytes, off + 16, pk);
                                write_u64(bytes, off + 24, bk);
                                write_u32(bytes, off + 32, pos_off);
                                write_u32(bytes, off + 36, *max_ctx);
                                write_u32(bytes, off + 40, (pos_off + 1) / r_idx);
                                write_u32(bytes, off + 44, 0);
                            }
                        }
                    }
                }
            }
        }

        // -------------------------------------------------------------------
        // 2. Fused 1-Layer MTP Draft (`S = B`) + 40-Layer Verify (`S = 2 * B`) in ONE GPU Graph!
        // -------------------------------------------------------------------
        {
            let scratch = &mtp_ws.verify_scratch;
            let a = &scratch.arena;
            let mut h_view = a.view(scratch.h_stream)?;
            let mut h_alt_view = a.view(scratch.h_stream_alt)?;
            let normed_v = a.view(scratch.normed)?;
            let hc_down_v = a.view(scratch.hc_down)?;
            let hc_w_v = a.view(scratch.hc_w)?;
            let hc_up_v = a.view(scratch.hc_up)?;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let k_v = a.view(scratch.k_buf)?;
            let v_v = a.view(scratch.v_buf)?;
            let g_v = a.view(scratch.g_buf)?;
            let beta_v = a.view(scratch.beta_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;
            let moe_accum_v = a.view(scratch.moe_accum_f32)?;
            let inj_a_v = a.view(scratch.inject_a)?;
            let inj_b_v = a.view(scratch.inject_b)?;
            let logits_v = a.view(scratch.logits)?;
            let ple_emb_v = a.view(scratch.ple_emb)?;
            let ple_key_v = a.view(scratch.ple_key)?;
            let ple_val_v = a.view(scratch.ple_val)?;
            let ple_gated_v = a.view(scratch.ple_gated)?;
            let ple_cin_v = a.view(scratch.ple_conv_in)?;

            let lr = tc.hc_lowrank_dim;
            let norm_p = HcNormParams {
                s: s2_u32,
                hc,
                d,
                eps: tc.rms_norm_eps,
            };
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_scale = (tc.head_dim as f32).sqrt().recip();
            let gdn_qk_row_bytes =
                (tc.linear_num_key_heads as usize) * (tc.linear_key_head_dim as usize) * 2;
            let gdn_v_row_bytes =
                (tc.linear_num_value_heads as usize) * (tc.linear_value_head_dim as usize) * 2;
            let gdn_hv_f32_bytes = (tc.linear_num_value_heads as usize) * 4;
            let st_v = mtp_ws.slot_table.view();

            let mut batch = self.ctx.begin_concurrent_batch(false)?;
            Self::register_indirect_caches(&mut batch, caches, Some(mtp_ws))?;
            let gather_slots_v = mtp_ws.slot_table.slice(mtp_ws.last_h_gather_off, b * 16)?;
            self.pipes.mtp_gather_bf16_rows_batched(
                &mut batch,
                gather_slots_v,
                mtp_ws.draft_h_in.view(),
                b_u32,
                hc_d,
            )?;
            batch.barrier()?;
            let mtp_slots_v = mtp_ws
                .slot_table
                .slice(mtp_ws.mtp_draft_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
            let draft_in_v = mtp_ws.verify_ids_buf.slice(0, b * 4)?;
            let draft_out_v = mtp_ws.verify_ids_buf.slice(b * 4, b * 4)?;
            let draft_stochastic = if use_stochastic {
                Some((
                    mtp_ws
                        .sample_slot_descs
                        .slice(0, b * std::mem::size_of::<BatchedSampleSlotDesc>())?,
                    mtp_ws
                        .draft_dist_buf
                        .slice(0, b * (MTP_SPARSE_DIST_M as usize) * 8)?,
                    0x11_u32,
                ))
            } else {
                None
            };
            mtp.encode_batched_step_sampled(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                mtp_ws.draft_h_in.view(),
                draft_in_v,
                b_u32,
                mtp_slots_v,
                &ws.scratch,
                Some(draft_out_v),
                None,
                draft_stochastic,
            )?;
            batch.barrier()?;
            self.pipes.embedding_tile(
                &mut batch,
                mtp_ws.verify_ids_buf.view(),
                self.embed.w_q.view(),
                self.embed.scales.view(),
                self.embed.biases.view(),
                h_view,
                EmbedParams {
                    s: s2_u32,
                    d,
                    hc,
                    bits: self.embed.bits,
                    g: self.embed.group_size,
                },
            )?;
            batch.barrier()?;

            let mut pending_inj = inj_a_v;
            let mut has_pending = false;
            let mut pending_is_f32 = false;

            for (li, layer) in self.layers.iter().enumerate() {
                // Layer-1 PLE: flush pending layer-0 MLP residual into `h_view`, then run tok0
                // (`0..B`) and tok1 (`B..2B`) sequentially on pointer tables.
                if let Some(ple) = &layer.ple {
                    if has_pending {
                        let mix_p = HcMixParams {
                            s: s2_u32,
                            hc,
                            d,
                            lowrank: lr,
                            down_dim: lr + hc,
                            emit_inject: 0,
                        };
                        if pending_is_f32 {
                            self.pipes.hc_inject_add_f32(
                                &mut batch,
                                h_view,
                                moe_accum_v,
                                pending_inj,
                                mix_p,
                            )?;
                        } else {
                            self.pipes.hc_inject_add(
                                &mut batch,
                                h_view,
                                block_out_v,
                                pending_inj,
                                mix_p,
                            )?;
                        }
                        batch.barrier()?;
                        has_pending = false;
                        pending_is_f32 = false;
                    }
                    let ple_hash_p = PleHashParams {
                        s: b_u32,
                        ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                        heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                        num_heads: ple.num_heads,
                        head_dim: ple.head_dim,
                        bits: ple.bits,
                        group_size: ple.group_size,
                        _pad0: 0,
                        eos_token_id: i64::from(self.eos_token_id),
                        weight_scale: 1.0,
                        _pad1: 0,
                    };
                    let ple0_v =
                        st_v.subslice(mtp_ws.ple_ver0_offs[li], b * PLE_SLOT_DESC_BYTES)?;
                    let ple1_v =
                        st_v.subslice(mtp_ws.ple_ver1_offs[li], b * PLE_SLOT_DESC_BYTES)?;
                    match ple.table.active_ref() {
                        PleTableRef::Resident(ResidentPleBuffers {
                            mults,
                            head_sizes,
                            head_row_offs,
                            table_w,
                            table_s,
                            table_b,
                            ..
                        }) => {
                            self.pipes.ple_hash_lookup_batched(
                                &mut batch,
                                ple0_v,
                                mtp_ws.verify_ids_buf.slice(0, b * 4)?,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v.subslice(0, b * d_bytes)?,
                                ple_hash_p,
                            )?;
                            batch.barrier()?;
                            self.pipes.ple_hash_lookup_batched(
                                &mut batch,
                                ple1_v,
                                mtp_ws.verify_ids_buf.slice(b * 4, b * 4)?,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v.subslice(b * d_bytes, b * d_bytes)?,
                                ple_hash_p,
                            )?;
                        }
                        PleTableRef::Disk(disk) => {
                            let d_elems = d as usize;
                            disk.encode_lookup_segments(
                                &*self.ctx,
                                &mut batch,
                                &self.pipes,
                                2 * b,
                                i64::from(self.eos_token_id),
                                ple_emb_v,
                                true,
                                |dp, out, eos| {
                                    for (slot_i, cache) in caches.iter_mut().enumerate() {
                                        let LayerCache::DeltaNet {
                                            ple_ngram_tail: Some(ple_nt),
                                            ple_active,
                                            ..
                                        } = &mut cache.layers[li]
                                        else {
                                            return Err(EngineError::InvalidInput(
                                                "missing PLE cache on batched MTP verify"
                                                    .to_owned(),
                                            ));
                                        };
                                        let cur_p = *ple_active;
                                        let [p0, p1] = ple_nt;
                                        let (nt_cur, nt_nxt) =
                                            if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                        dp.lookup_one_slot_into(
                                            nt_cur,
                                            nt_nxt,
                                            mtp_ws.verify_ids_buf.slice(slot_i * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[slot_i * d_elems..(slot_i + 1) * d_elems],
                                        )?;
                                        dp.lookup_one_slot_into(
                                            nt_nxt,
                                            &mut mtp_ws.spec_ple_tail[li][slot_i],
                                            mtp_ws.verify_ids_buf.slice((b + slot_i) * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[(b + slot_i) * d_elems
                                                ..(b + slot_i + 1) * d_elems],
                                        )?;
                                    }
                                    Ok(())
                                },
                            )?;
                        }
                    }
                    batch.barrier()?;
                    self.pipes.qmv_or_qmm(
                        &mut batch,
                        ple_emb_v,
                        ple.key_proj.as_view(),
                        ple_key_v,
                        s2_u32,
                    )?;
                    self.pipes.qmv_or_qmm(
                        &mut batch,
                        ple_emb_v,
                        ple.value_proj.as_view(),
                        ple_val_v,
                        s2_u32,
                    )?;
                    batch.barrier()?;
                    let ple_gate_p2 = PleGateParams {
                        s: s2_u32,
                        hc,
                        d,
                        conv_k: tc.ple_conv_kernel_size,
                        dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                        eps: tc.rms_norm_eps,
                    };
                    self.pipes.ple_gate_norm(
                        &mut batch,
                        ple_key_v,
                        ple_val_v,
                        h_view,
                        ple.norm_key.view(),
                        ple.norm_query.view(),
                        ple.norm_conv.view(),
                        ple_gated_v,
                        ple_cin_v,
                        ple_gate_p2,
                    )?;
                    batch.barrier()?;
                    let ple_gate_p1 = PleGateParams {
                        s: b_u32,
                        ..ple_gate_p2
                    };
                    self.pipes.ple_short_conv_add_batched(
                        &mut batch,
                        ple_cin_v.subslice(0, b * hc_d_bytes)?,
                        ple_gated_v.subslice(0, b * hc_d_bytes)?,
                        ple0_v,
                        ple.conv_w.view(),
                        h_view.subslice(0, b * hc_d_bytes)?,
                        ple_gate_p1,
                    )?;
                    batch.barrier()?;
                    self.pipes.ple_short_conv_add_batched(
                        &mut batch,
                        ple_cin_v.subslice(b * hc_d_bytes, b * hc_d_bytes)?,
                        ple_gated_v.subslice(b * hc_d_bytes, b * hc_d_bytes)?,
                        ple1_v,
                        ple.conv_w.view(),
                        h_view.subslice(b * hc_d_bytes, b * hc_d_bytes)?,
                        ple_gate_p1,
                    )?;
                    batch.barrier()?;
                }

                // Attention HC (`S = 2 * B`)
                let next_inj = if pending_inj == inj_a_v {
                    inj_b_v
                } else {
                    inj_a_v
                };
                let next_h = encode_hc_block(
                    &mut batch,
                    &self.pipes,
                    &layer.attn_hc,
                    h_view,
                    h_alt_view,
                    if has_pending {
                        Some(if pending_is_f32 {
                            PendingInject::F32(moe_accum_v, pending_inj)
                        } else {
                            PendingInject::Bf16(block_out_v, pending_inj)
                        })
                    } else {
                        None
                    },
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    next_inj,
                    norm_p,
                    lr,
                )?;
                if next_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                pending_inj = next_inj;

                match &layer.mixer {
                    Mixer::Gdn(gdn) => {
                        let in_stride_bytes = (gdn.in_proj.out_dim() as usize) * 2;
                        gdn.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s2_u32)?;
                        batch.barrier()?;
                        let gdn_p = GdnParams {
                            s: b_u32,
                            hk: tc.linear_num_key_heads,
                            hv: tc.linear_num_value_heads,
                            d: tc.linear_key_head_dim,
                            conv_k: tc.linear_conv_kernel_dim,
                            in_stride: gdn.in_proj.out_dim(),
                            z_off: gdn.splits[0],
                            b_off: gdn.splits[1],
                            a_off: gdn.splits[2],
                            use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                            eps: tc.rms_norm_eps,
                        };
                        if mtp_ws.use_gdn_1write {
                            let ver1w_v = st_v.subslice(
                                mtp_ws.gdn_ver1w_offs[li],
                                b * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES,
                            )?;
                            let replay_v = mtp_ws.replay_gdn_qkvgb[li]
                                .as_ref()
                                .ok_or_else(|| {
                                    EngineError::InvalidInput(
                                        "missing K=1 GDN replay buffer".to_owned(),
                                    )
                                })?
                                .view();
                            self.pipes.gdn_fused_verify_1write_batched(
                                &mut batch,
                                in_proj_v,
                                ver1w_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                gdn.norm_w.view(),
                                attn_gated_v,
                                replay_v,
                                gdn_p,
                                2,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            batch.barrier()?;
                        } else {
                            let pre0_v =
                                st_v.subslice(mtp_ws.gdn_pre0_offs[li], b * GDN_SLOT_DESC_BYTES)?;
                            let pre1_v =
                                st_v.subslice(mtp_ws.gdn_pre1_offs[li], b * GDN_SLOT_DESC_BYTES)?;
                            let ver2_v = st_v.subslice(
                                mtp_ws.gdn_ver2_offs[li],
                                b * GDN_VERIFY2_SLOT_DESC_BYTES,
                            )?;
                            self.pipes.gdn_pre_gbeta_batched(
                                &mut batch,
                                in_proj_v.subslice(0, b * in_stride_bytes)?,
                                pre0_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v.subslice(0, b * gdn_qk_row_bytes)?,
                                k_v.subslice(0, b * gdn_qk_row_bytes)?,
                                v_v.subslice(0, b * gdn_v_row_bytes)?,
                                g_v.subslice(0, b * gdn_hv_f32_bytes)?,
                                beta_v.subslice(0, b * gdn_hv_f32_bytes)?,
                                gdn_p,
                            )?;
                            batch.barrier()?;
                            self.pipes.gdn_pre_gbeta_batched(
                                &mut batch,
                                in_proj_v.subslice(b * in_stride_bytes, b * in_stride_bytes)?,
                                pre1_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v.subslice(b * gdn_qk_row_bytes, b * gdn_qk_row_bytes)?,
                                k_v.subslice(b * gdn_qk_row_bytes, b * gdn_qk_row_bytes)?,
                                v_v.subslice(b * gdn_v_row_bytes, b * gdn_v_row_bytes)?,
                                g_v.subslice(b * gdn_hv_f32_bytes, b * gdn_hv_f32_bytes)?,
                                beta_v.subslice(b * gdn_hv_f32_bytes, b * gdn_hv_f32_bytes)?,
                                gdn_p,
                            )?;
                            batch.barrier()?;
                            self.pipes.gdn_step_norm_gated_verify2_batched_typed(
                                &mut batch,
                                q_v,
                                k_v,
                                v_v,
                                g_v,
                                beta_v,
                                ver2_v,
                                in_proj_v,
                                gdn.norm_w.view(),
                                attn_gated_v,
                                gdn_p,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            batch.barrier()?;
                        }
                        gdn.encode_out_proj(
                            &self.pipes,
                            &mut batch,
                            attn_gated_v,
                            block_out_v,
                            s2_u32,
                        )?;
                        batch.barrier()?;
                    }
                    Mixer::Qsa(qsa) => {
                        qsa.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s2_u32)?;
                        batch.barrier()?;
                        let qsa_slots_v =
                            st_v.subslice(mtp_ws.qsa_ver2_offs[li], 2 * b * QSA_SLOT_DESC_BYTES)?;
                        let qsa_p = QsaParams {
                            s: s2_u32,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: 0,
                            max_ctx: 0,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        self.pipes.qsa_qk_rope_kv_batched(
                            &mut batch,
                            in_proj_v,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v,
                            qsa_slots_v,
                            qsa_p,
                        )?;
                        batch.barrier()?;
                        self.pipes.qsa_dense_sdpa_gated_batched(
                            &mut batch,
                            q_v,
                            in_proj_v,
                            qsa_slots_v,
                            attn_gated_v,
                            qsa_p,
                        )?;
                        batch.barrier()?;
                        qsa.encode_o_proj(
                            &self.pipes,
                            &mut batch,
                            attn_gated_v,
                            block_out_v,
                            s2_u32,
                        )?;
                        batch.barrier()?;
                    }
                }

                // MLP HC + MoE (`S = 2 * B`)
                let next_inj_mlp = if pending_inj == inj_a_v {
                    inj_b_v
                } else {
                    inj_a_v
                };
                let next_h = encode_hc_block(
                    &mut batch,
                    &self.pipes,
                    &layer.mlp_hc,
                    h_view,
                    h_alt_view,
                    Some(PendingInject::Bf16(block_out_v, pending_inj)),
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    next_inj_mlp,
                    norm_p,
                    lr,
                )?;
                if next_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                pending_inj = next_inj_mlp;
                has_pending = true;
                pending_is_f32 =
                    encode_moe_block(&mut batch, &self.pipes, tc, &layer.mlp, scratch, s2_u32)?;
            }

            // Final HC + save `verify_h_out` + `lm_head` + `argmax` (`S = 2 * B`)
            let final_h = encode_hc_block(
                &mut batch,
                &self.pipes,
                &self.final_hc,
                h_view,
                h_alt_view,
                Some(if pending_is_f32 {
                    PendingInject::F32(moe_accum_v, pending_inj)
                } else {
                    PendingInject::Bf16(block_out_v, pending_inj)
                }),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                inj_a_v,
                norm_p,
                lr,
            )?;
            if final_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            self.pipes.copy_bf16_slice(
                &mut batch,
                h_view,
                mtp_ws.verify_h_out.view(),
                0,
                0,
                s2_u32 * hc_d,
            )?;
            self.lm_head
                .encode_matmul(&self.pipes, &mut batch, mixed_v, logits_v, s2_u32)?;
            batch.barrier()?;
            if use_stochastic {
                let row_bytes = (self.active_vocab() as usize) * 2;
                let sd_v = mtp_ws
                    .sample_slot_descs
                    .slice(0, b * std::mem::size_of::<BatchedSampleSlotDesc>())?;
                let dist_v = mtp_ws
                    .draft_dist_buf
                    .slice(0, b * (MTP_SPARSE_DIST_M as usize) * 8)?;
                let draft_v = mtp_ws.verify_ids_buf.slice(b * 4, b * 4)?;
                // Concurrent: [verify+reject tok0 || bonus sample tok1] inside the same graph!
                self.pipes.mtp_verify_sample_batched(
                    &mut batch,
                    logits_v.subslice(0, b * row_bytes)?,
                    sd_v,
                    self.vocab_c2o(),
                    draft_v,
                    dist_v,
                    mtp_ws.verify_out_buf.slice(0, b * 4)?,
                    mtp_ws.verify_accepted_buf.slice(0, b * 4)?,
                    BatchedMtpSampleParams {
                        b: b_u32,
                        v: self.active_vocab(),
                        use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                        sparse_m: MTP_SPARSE_DIST_M,
                        stage_salt: 0x33,
                        mode: 1,
                    },
                )?;
                self.pipes.mtp_verify_sample_batched(
                    &mut batch,
                    logits_v.subslice(b * row_bytes, b * row_bytes)?,
                    sd_v,
                    self.vocab_c2o(),
                    draft_v,
                    dist_v,
                    mtp_ws.verify_out_buf.slice(b * 4, b * 4)?,
                    mtp_ws.verify_accepted_buf.slice(b * 4, b * 4)?,
                    BatchedMtpSampleParams {
                        b: b_u32,
                        v: self.active_vocab(),
                        use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                        sparse_m: MTP_SPARSE_DIST_M,
                        stage_salt: 0x55,
                        mode: 2,
                    },
                )?;
            } else {
                self.pipes.argmax_bf16_mapped(
                    &mut batch,
                    logits_v,
                    mtp_ws.verify_out_buf.view(),
                    self.vocab_c2o(),
                    s2_u32,
                    self.active_vocab(),
                )?;
            }
            batch.barrier()?;
            batch.commit_and_wait()?;
        }

        // Every slot's `mtp_layer` just consumed `(last_h, cur_tok)` during Draft inside the fused
        // graph. The previous cycle's async Prime completed before this Draft+Verify ran on the
        // same FIFO stream, so draining its handle here is instantaneous (~0 us) and guarantees
        // `prime_slot_table` / `prime_ids_buf` are safe to overwrite.
        if let Some(p) = prev_prime.take() {
            p.wait()?;
        }
        for cache in caches.iter_mut() {
            if let Some(LayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        // -------------------------------------------------------------------
        // 3. Zero-Copy O(1) Pointer-Swap Commit + Lightweight MTP Prime
        // -------------------------------------------------------------------
        let mut outcomes = Vec::with_capacity(b);
        let mut accepted_indices: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut last_h_src_rows: Vec<u32> = Vec::with_capacity(b);
        let mut gdn_replay_steps: Vec<u32> = vec![0_u32; b];

        for slot_i in 0..b {
            let pred0 = mtp_ws.verify_out_buf.read_scalar::<u32>(slot_i)?;
            let pred1 = mtp_ws.verify_out_buf.read_scalar::<u32>(b + slot_i)?;
            let draft = mtp_ws.verify_ids_buf.read_scalar::<u32>(b + slot_i)?;
            let can_emit_two = max_accept[slot_i] >= 2 && !eos_ids.contains(&pred0);
            let draft_accepted = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(slot_i)? != 0
            } else {
                draft == pred0
            };
            let accepted = draft_accepted && can_emit_two;

            if accepted {
                // O(1) zero-copy pointer swap of speculative states into `caches[slot_i]`!
                for (li, layer) in self.layers.iter().enumerate() {
                    match &mut caches[slot_i].layers[li] {
                        LayerCache::DeltaNet {
                            conv_state,
                            conv_active,
                            recurrent_state,
                            ple_ngram_tail,
                            ple_conv_state,
                            ple_active,
                        } => {
                            let nxt_c = 1 - *conv_active;
                            std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec_gdn_conv[li][slot_i],
                            );
                            *conv_active = nxt_c;
                            std::mem::swap(recurrent_state, &mut mtp_ws.spec_gdn_rec[li][slot_i]);
                            if layer.ple.is_some()
                                && let (Some(ple_nt), Some(ple_cs)) =
                                    (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                            {
                                let nxt_p = 1 - *ple_active;
                                std::mem::swap(
                                    &mut ple_nt[nxt_p],
                                    &mut mtp_ws.spec_ple_tail[li][slot_i],
                                );
                                std::mem::swap(
                                    &mut ple_cs[nxt_p],
                                    &mut mtp_ws.spec_ple_conv[li][slot_i],
                                );
                                *ple_active = nxt_p;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 2;
                        }
                    }
                }
                caches[slot_i].processed_tokens += 2;
                accepted_indices.push((slot_i, i32::try_from(draft).unwrap_or(0)));
                last_h_src_rows.push(u32::try_from(b + slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [draft, pred1, 0, 0],
                    count: 2,
                    drafted: 1,
                    accepted_drafts: 1,
                });
            } else {
                // Rejected (or EOS / 1-token cap): conv/PLE post-tok0 state is ALREADY in-place;
                // under 1-Write Optimistic GDN (`clade:RFC-132` P1), swap untouched S_t into
                // `spec_gdn_rec` and replay 1 step into `recurrent_state` inside Prime!
                for (li, layer) in self.layers.iter().enumerate() {
                    match &mut caches[slot_i].layers[li] {
                        LayerCache::DeltaNet {
                            conv_active,
                            recurrent_state,
                            ple_active,
                            ..
                        } => {
                            *conv_active = 1 - *conv_active;
                            if mtp_ws.use_gdn_1write {
                                std::mem::swap(
                                    recurrent_state,
                                    &mut mtp_ws.spec_gdn_rec[li][slot_i],
                                );
                            }
                            if layer.ple.is_some() {
                                *ple_active = 1 - *ple_active;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 1;
                        }
                    }
                }
                if mtp_ws.use_gdn_1write {
                    gdn_replay_steps[slot_i] = 1;
                }
                caches[slot_i].processed_tokens += 1;
                last_h_src_rows.push(u32::try_from(slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [pred0, 0, 0, 0],
                    count: 1,
                    drafted: 1,
                    accepted_drafts: 0,
                });
            }
        }

        // Update every slot's `cache.last_h` + prime `(h_0, draft)` into `mtp_layer` at FIXED
        // `s = B` (routing rejected slots to `dummy_mtp_qsa` so the Prime batch stays 100%
        // CUDA Graph captured instead of busting the graph cache on variable `n_acc`!).
        let n_acc = accepted_indices.len();
        if n_acc > 0 {
            let mut prime_ids = vec![0_i32; b];
            let mut is_accepted = vec![false; b];
            for &(slot_i, id) in &accepted_indices {
                prime_ids[slot_i] = id;
                is_accepted[slot_i] = true;
            }
            mtp_ws.prime_ids_buf.write_slice(&prime_ids)?;
            let LayerCache::Qsa {
                k_cache: dk,
                v_cache: dv,
                pending_k: dpk,
                block_keys: dbk,
                max_ctx: dmax,
                ..
            } = &mtp_ws.dummy_mtp_qsa
            else {
                return Err(EngineError::InvalidInput(
                    "invalid dummy_mtp_qsa cache".to_owned(),
                ));
            };
            let (Some(dk_a), Some(dv_a), Some(dpk_a), Some(dbk_a)) = (
                dk.view().gpu_address(),
                dv.view().gpu_address(),
                dpk.view().gpu_address(),
                dbk.view().gpu_address(),
            ) else {
                return Err(EngineError::InvalidInput(
                    "missing dummy_mtp_qsa GPU addresses".to_owned(),
                ));
            };
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for slot_i in 0..b {
                let off = mtp_ws.mtp_prime_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                if is_accepted[slot_i] {
                    let Some(LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        offset,
                        max_ctx,
                    }) = caches[slot_i].mtp_layer.as_ref()
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing mtp_layer QSA cache on prime".to_owned(),
                        ));
                    };
                    let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                        k_cache.view().gpu_address(),
                        v_cache.view().gpu_address(),
                        pending_k.view().gpu_address(),
                        block_keys.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses on prime".to_owned(),
                        ));
                    };
                    write_u64(bytes, off, kc);
                    write_u64(bytes, off + 8, vc);
                    write_u64(bytes, off + 16, pk);
                    write_u64(bytes, off + 24, bk);
                    write_u32(bytes, off + 32, *offset);
                    write_u32(bytes, off + 36, *max_ctx);
                    write_u32(bytes, off + 40, (*offset + 1) / r_idx);
                    write_u32(bytes, off + 44, 0);
                } else {
                    write_u64(bytes, off, dk_a);
                    write_u64(bytes, off + 8, dv_a);
                    write_u64(bytes, off + 16, dpk_a);
                    write_u64(bytes, off + 24, dbk_a);
                    write_u32(bytes, off + 32, 0);
                    write_u32(bytes, off + 36, *dmax);
                    write_u32(bytes, off + 40, 0);
                    write_u32(bytes, off + 44, 0);
                }
            }
        }
        if mtp_ws.use_gdn_1write {
            if let Some(ref mut rs_buf) = mtp_ws.replay_steps_buf {
                rs_buf.write_slice(&gdn_replay_steps)?;
            }
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for (li, layer) in self.layers.iter().enumerate() {
                if !matches!(layer.mixer, Mixer::Gdn(_)) {
                    continue;
                }
                for (slot_i, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "mismatched GDN cache on K=1 replay".to_owned(),
                        ));
                    };
                    let (Some(src_rec), Some(dst_rec)) = (
                        mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                        recurrent_state.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for K=1 GDN replay".to_owned(),
                        ));
                    };
                    let off = mtp_ws.gdn_replay_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                    write_u64(bytes, off, src_rec);
                    write_u64(bytes, off + 8, dst_rec);
                }
            }
        }
        {
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for (slot_i, cache) in caches.iter().enumerate() {
                let Some(lh_addr) = cache.last_h.as_ref().and_then(|b| b.view().gpu_address())
                else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP last_h scatter".to_owned(),
                    ));
                };
                let sc_off = mtp_ws.last_h_scatter_off + slot_i * 16;
                write_u64(bytes, sc_off, lh_addr);
                write_u32(bytes, sc_off + 8, last_h_src_rows[slot_i]);
                write_u32(bytes, sc_off + 12, 0);
            }
        }
        let new_pending = {
            let mut batch = self.ctx.begin_concurrent_batch(false)?;
            Self::register_indirect_mtp_qsa(&mut batch, caches, mtp_ws)?;
            let scatter_slots_v = mtp_ws
                .prime_slot_table
                .slice(mtp_ws.last_h_scatter_off, b * 16)?;
            self.pipes.mtp_scatter_bf16_rows_batched(
                &mut batch,
                mtp_ws.verify_h_out.view(),
                scatter_slots_v,
                b_u32,
                hc_d,
            )?;
            if mtp_ws.use_gdn_1write
                && let Some(ref rs_buf) = mtp_ws.replay_steps_buf
            {
                let gdn_replay_p = GdnParams {
                    s: b_u32,
                    hk: tc.linear_num_key_heads,
                    hv: tc.linear_num_value_heads,
                    d: tc.linear_key_head_dim,
                    conv_k: tc.linear_conv_kernel_dim,
                    in_stride: 0,
                    z_off: 0,
                    b_off: 0,
                    a_off: 0,
                    use_sigmoid: 0,
                    eps: tc.rms_norm_eps,
                };
                for (li, layer) in self.layers.iter().enumerate() {
                    if !matches!(layer.mixer, Mixer::Gdn(_)) {
                        continue;
                    }
                    let rep_slots = mtp_ws
                        .prime_slot_table
                        .slice(mtp_ws.gdn_replay_offs[li], b * GDN_VERIFY2_SLOT_DESC_BYTES)?;
                    let rep_in = mtp_ws.replay_gdn_qkvgb[li]
                        .as_ref()
                        .ok_or_else(|| {
                            EngineError::InvalidInput("missing K=1 GDN replay buffer".to_owned())
                        })?
                        .view();
                    self.pipes.gdn_reject_replay_batched(
                        &mut batch,
                        rep_in,
                        rep_slots,
                        rs_buf.view(),
                        gdn_replay_p,
                        self.gdn_state_dtype.storage_mode(),
                    )?;
                }
            }
            if n_acc > 0 {
                // `verify_h_out[0..B]` already holds `[h_0[0], h_0[1], ..., h_0[B-1]]`
                // contiguously! Zero extra copies needed for `prime_h_in` — pass
                // `verify_h_out[0..B]` directly!
                let prime_slots_v = mtp_ws
                    .prime_slot_table
                    .slice(mtp_ws.mtp_prime_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                mtp.encode_batched_step(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    mtp_ws.verify_h_out.slice(0, b * hc_d_bytes)?,
                    mtp_ws.prime_ids_buf.view(),
                    b_u32,
                    prime_slots_v,
                    &ws.scratch,
                    None,
                    None,
                )?;
            }
            if async_prime {
                Some(batch.commit_async())
            } else {
                batch.commit_and_wait()?;
                None
            }
        };
        ws.pending_prime = new_pending;
        for &(slot_i, _) in &accepted_indices {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        Ok(outcomes)
    }

    /// Returns `true` when Single-Graph `K = 2` Batched MTP (`Draft1(B) -> Draft2(B) ->
    /// Verify(3B)` with 3-way O(1) pointer swap) can run on all `caches` within the device VRAM
    /// budget (`clade:RFC-131` M3).
    #[must_use]
    pub fn can_batched_mtp_k2(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let tc = &self.config.text_config;
        if !self.supports_batched_mtp_k2()
            || !self.pipes.has_batched_slot_tables()
            || caches.len() < 2
            || caches.len() > 32
        {
            return false;
        }
        // VRAM safety guard so 40 GB GPUs never OOM when allocating `2 * B` speculative GDN states
        // plus `3 * B` verify scratch.
        let working_set = self.ctx.recommended_max_working_set_bytes();
        if working_set > 0 {
            let gdn_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, Mixer::Gdn(_)))
                .count();
            let gdn_rec_bytes = self
                .gdn_state_dtype
                .state_bytes(
                    tc.linear_num_value_heads as usize,
                    tc.linear_value_head_dim as usize,
                    tc.linear_key_head_dim as usize,
                )
                .unwrap_or(0);
            let spec_copies = usize::from(
                !(self.pipes.has_gdn_verify_1write() && tc.linear_conv_kernel_dim == 4),
            ) + 1;
            let est_k2_bytes = gdn_layers
                .saturating_mul(caches.len())
                .saturating_mul(spec_copies)
                .saturating_mul(gdn_rec_bytes)
                .saturating_add(320 * 1024 * 1024);
            if u64::try_from(est_k2_bytes).unwrap_or(u64::MAX) > working_set / 4 {
                return false;
            }
        }
        caches.iter().all(|c| {
            let aligned_mtp = match c.mtp_layer.as_ref() {
                Some(LayerCache::Qsa { offset, .. }) => {
                    c.processed_tokens > 0 && *offset == c.processed_tokens - 1
                }
                _ => false,
            };
            aligned_mtp
                && c.last_h.is_some()
                && c.processed_tokens.saturating_add(3) <= tc.indexer_budget
        })
    }

    /// Lazily allocates `ws.mtp_k2` sized for `min_b.max(8).min(ws.max_batch)` concurrent K=2 MTP
    /// slots (`B <= 32`, `clade:RFC-131` M3).
    fn ensure_batched_mtp_k2_workspace(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        min_b: u32,
    ) -> Result<()> {
        if ws.mtp_k2.as_ref().is_some_and(|m| m.cap >= min_b) {
            return Ok(());
        }
        ws.drain_pending()?;
        let tc = &self.config.text_config;
        let cap = min_b.max(8).min(ws.max_batch);
        let cap_usize = cap as usize;
        let two_cap_usize = cap_usize.saturating_mul(2);
        let three_cap = cap.saturating_mul(3);
        let three_cap_usize = three_cap as usize;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize).saturating_mul(2);

        let verify_scratch = Scratch::for_batched_decode(
            &*self.ctx,
            tc,
            three_cap,
            ws.max_ctx,
            self.active_vocab(),
        )?;
        let io_2b = two_cap_usize.saturating_mul(4).max(16);
        let io_3b = three_cap_usize.saturating_mul(4).max(16);
        let draft_h_in = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let draft_h1_out = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let prime_ids_buf = self.ctx.alloc_buffer(io_2b, Placement::Host)?;
        let verify_ids_buf = self.ctx.alloc_buffer(io_3b, Placement::Host)?;
        let verify_out_buf = self.ctx.alloc_buffer(io_3b, Placement::Host)?;
        let verify_accepted_buf = self.ctx.alloc_zeroed_buffer(io_3b, Placement::Host)?;
        let sample_slot_descs = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(std::mem::size_of::<BatchedSampleSlotDesc>())
                .max(64),
            Placement::Host,
        )?;
        let draft_dist_buf = self.ctx.alloc_zeroed_buffer(
            two_cap_usize
                .saturating_mul(MTP_SPARSE_DIST_M as usize)
                .saturating_mul(8)
                .max(64),
            Placement::Device,
        )?;
        let verify_h_out = self
            .ctx
            .alloc_buffer(three_cap_usize * hc_d_bytes, Placement::Device)?;

        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let gdn_conv_bytes =
            ((tc.linear_conv_kernel_dim.saturating_sub(1)) as usize) * (conv_dim as usize) * 2;
        let gdn_rec_bytes = self
            .gdn_state_dtype
            .state_bytes(
                tc.linear_num_value_heads as usize,
                tc.linear_value_head_dim as usize,
                tc.linear_key_head_dim as usize,
            )
            .ok_or_else(|| {
                EngineError::InvalidInput("GDN recurrent state size overflow".to_owned())
            })?;
        let ple_conv_slots =
            ((tc.ple_conv_kernel_size.saturating_sub(1)) as usize).saturating_mul(tc.ngram_size);
        let ple_conv_bytes = ple_conv_slots.saturating_mul(hc_d_bytes).max(64);
        let ple_tail_bytes = tc.ngram_size.saturating_sub(1).saturating_mul(4).max(16);

        let align64 = |n: usize| (n + 63) & !63;
        let mut cursor = 0_usize;
        let last_h_gather_off = cursor;
        cursor += align64(cap_usize * 16);
        let mtp_draft1_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mtp_draft2_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);

        let use_gdn_1write = self.pipes.has_gdn_verify_1write() && tc.linear_conv_kernel_dim == 4;
        let replay_layer_bytes = two_cap_usize
            .saturating_mul(tc.linear_num_value_heads as usize)
            .saturating_mul(GDN_REPLAY_HEAD_BYTES);
        let mut prime_cursor =
            align64(cap_usize * 16) + 2 * align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mut spec1_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec2_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec1_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_tail = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_tail = Vec::with_capacity(self.layers.len());
        let mut gdn_pre0_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_pre1_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_pre2_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_ver3_offs = Vec::with_capacity(self.layers.len());
        let mut replay_gdn_qkvgb = Vec::with_capacity(self.layers.len());
        let mut gdn_ver1w_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_replay_offs = Vec::with_capacity(self.layers.len());
        let mut qsa_ver3_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver0_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver1_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver2_offs = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            if layer.ple.is_some() {
                let mut pc1 = Vec::with_capacity(cap_usize);
                let mut pc2 = Vec::with_capacity(cap_usize);
                let mut pt1 = Vec::with_capacity(cap_usize);
                let mut pt2 = Vec::with_capacity(cap_usize);
                for _ in 0..cap_usize {
                    pc1.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pc2.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pt1.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                    pt2.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                }
                spec1_ple_conv.push(pc1);
                spec2_ple_conv.push(pc2);
                spec1_ple_tail.push(pt1);
                spec2_ple_tail.push(pt2);
                ple_ver0_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver1_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver2_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
            } else {
                spec1_ple_conv.push(Vec::new());
                spec2_ple_conv.push(Vec::new());
                spec1_ple_tail.push(Vec::new());
                spec2_ple_tail.push(Vec::new());
                ple_ver0_offs.push(usize::MAX);
                ple_ver1_offs.push(usize::MAX);
                ple_ver2_offs.push(usize::MAX);
            }
            match layer.mixer {
                Mixer::Gdn(_) => {
                    let mut r1 = Vec::with_capacity(cap_usize);
                    let mut r2 = Vec::with_capacity(if use_gdn_1write { 0 } else { cap_usize });
                    let mut c1 = Vec::with_capacity(cap_usize);
                    let mut c2 = Vec::with_capacity(cap_usize);
                    for _ in 0..cap_usize {
                        r1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                        );
                        if !use_gdn_1write {
                            r2.push(
                                self.ctx
                                    .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                            );
                        }
                        c1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                        c2.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                    }
                    spec1_gdn_rec.push(r1);
                    spec2_gdn_rec.push(r2);
                    spec1_gdn_conv.push(c1);
                    spec2_gdn_conv.push(c2);
                    if use_gdn_1write {
                        gdn_pre0_offs.push(usize::MAX);
                        gdn_pre1_offs.push(usize::MAX);
                        gdn_pre2_offs.push(usize::MAX);
                        gdn_ver3_offs.push(usize::MAX);
                        gdn_ver1w_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES);
                        gdn_replay_offs.push(prime_cursor);
                        prime_cursor += align64(cap_usize * GDN_VERIFY2_SLOT_DESC_BYTES);
                        replay_gdn_qkvgb.push(Some(
                            self.ctx
                                .alloc_buffer(replay_layer_bytes.max(64), Placement::Device)?,
                        ));
                    } else {
                        gdn_pre0_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_pre1_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_pre2_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_SLOT_DESC_BYTES);
                        gdn_ver3_offs.push(cursor);
                        cursor += align64(cap_usize * GDN_VERIFY3_SLOT_DESC_BYTES);
                        gdn_ver1w_offs.push(usize::MAX);
                        gdn_replay_offs.push(usize::MAX);
                        replay_gdn_qkvgb.push(None);
                    }
                    qsa_ver3_offs.push(usize::MAX);
                }
                Mixer::Qsa(_) => {
                    spec1_gdn_rec.push(Vec::new());
                    spec2_gdn_rec.push(Vec::new());
                    spec1_gdn_conv.push(Vec::new());
                    spec2_gdn_conv.push(Vec::new());
                    gdn_pre0_offs.push(usize::MAX);
                    gdn_pre1_offs.push(usize::MAX);
                    gdn_pre2_offs.push(usize::MAX);
                    gdn_ver3_offs.push(usize::MAX);
                    gdn_ver1w_offs.push(usize::MAX);
                    gdn_replay_offs.push(usize::MAX);
                    replay_gdn_qkvgb.push(None);
                    qsa_ver3_offs.push(cursor);
                    cursor += align64(three_cap_usize * QSA_SLOT_DESC_BYTES);
                }
            }
        }

        let dummy_mtp_qsa = ModelCache::new_qsa_layer(&*self.ctx, tc, 4)?;
        let slot_table = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
        let prime_slot_table = self
            .ctx
            .alloc_buffer(prime_cursor.max(64), Placement::Host)?;
        let replay_steps_buf = if use_gdn_1write {
            Some(
                self.ctx
                    .alloc_zeroed_buffer(cap_usize.saturating_mul(4).max(16), Placement::Host)?,
            )
        } else {
            None
        };
        ws.mtp_k2 = Some(BatchedMtpK2Workspace {
            cap,
            verify_scratch,
            draft_h_in,
            draft_h1_out,
            prime_ids_buf,
            verify_ids_buf,
            verify_out_buf,
            verify_accepted_buf,
            sample_slot_descs,
            draft_dist_buf,
            verify_h_out,
            spec1_gdn_rec,
            spec2_gdn_rec,
            spec1_gdn_conv,
            spec2_gdn_conv,
            spec1_ple_conv,
            spec2_ple_conv,
            spec1_ple_tail,
            spec2_ple_tail,
            dummy_mtp_qsa,
            slot_table,
            prime_slot_table,
            last_h_gather_off,
            last_h_scatter_off: 0,
            mtp_draft1_qsa_off,
            mtp_draft2_qsa_off,
            mtp_prime1_qsa_off: align64(cap_usize * 16),
            mtp_prime2_qsa_off: align64(cap_usize * 16) + align64(cap_usize * QSA_SLOT_DESC_BYTES),
            gdn_pre0_offs,
            gdn_pre1_offs,
            gdn_pre2_offs,
            gdn_ver3_offs,
            use_gdn_1write,
            replay_gdn_qkvgb,
            replay_steps_buf,
            gdn_ver1w_offs,
            gdn_replay_offs,
            qsa_ver3_offs,
            ple_ver0_offs,
            ple_ver1_offs,
            ple_ver2_offs,
        });
        Ok(())
    }

    /// Runs ONE lossless Single-Graph `K = 2` Batched MTP speculative decode cycle across `B`
    /// concurrent greedy sequences (`B >= 2`, up to `3` tokens emitted per slot):
    /// 1. **Unified Graph (`Draft1(B) -> Draft2(B) -> Verify(3B)`)**: zero intermediate sync; reads
    ///    each GDN `rec_state` ONCE via `gdn_step_norm_gated_verify3_batched` and writes post-tok0
    ///    in-place, post-draft1 to `spec1`, post-draft2 to `spec2`.
    /// 2. **3-Way O(1) Pointer-Swap Commit**: swaps `spec2` (2 accepts), `spec1` (1 accept), or
    ///    keeps in-place (0 accepts), then runs fixed-shape MTP `Prime1`/`Prime2` + `last_h` copy.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_k2_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_mtp_k2_decode_sampled(cur_toks, eos_ids, max_accept, None, caches, ws)
    }

    /// Runs ONE lossless zero-copy 3-way pointer-swap `K = 2` Batched MTP speculative decode cycle
    /// supporting both greedy and per-slot stochastic temperature/top-p/top-k/min-p sampling
    /// (`clade:RFC-129` M2) inside ONE constant CUDA Graph!
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    /// Returns `true` when an official DFlash2 parallel block draft model is attached.
    #[must_use]
    pub const fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Returns `true` when Batched Continuous-Batching DFlash2 (`B = 2..=8`, `K = 2`,
    /// `clade:DES-477` V4-P4) can run across all `caches` sharing the single 259 MiB MXFP4
    /// DFlash2 draft model while keeping per-slot RING8 state isolated.
    ///
    /// Opt-out via `TENSA_BATCHED_DFLASH2=0`.
    #[must_use]
    pub fn can_batched_dflash2(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let disabled = std::env::var("TENSA_BATCHED_DFLASH2")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        if disabled
            || !self.pipes.has_batched_slot_tables()
            || !self.pipes.has_dflash2()
            || caches.len() < 2
            || caches.len() > 8
        {
            return false;
        }
        let Some(df) = self.dflash2.as_deref() else {
            return false;
        };
        if !df.has_gpu_selector() || df.max_drafts() < 2 {
            return false;
        }
        let sparse_thresh = self.config.text_config.indexer_budget;
        caches.iter().all(|c| {
            c.layers.iter().all(|l| match l {
                LayerCache::DeltaNet { .. } => true,
                LayerCache::Qsa { offset, .. } => offset.saturating_add(4) <= sparse_thresh,
                LayerCache::QsaFrozenQ8 { .. }
                | LayerCache::QsaPaged { .. }
                | LayerCache::QsaPagedQ4 { .. } => false,
            })
        })
    }

    /// Executes one Batched Continuous-Batching DFlash2 (`B = 2..=8`, `K = 2`) speculative decode
    /// step (`clade:DES-477` V4-P4):
    /// 1. Encodes all `B` slots' isolated RING8 DFlash2 draft proposals (`K = 2` tokens each) in
    ///    ONE shared concurrent GPU command buffer sharing the immutable 259 MiB MXFP4 weights.
    /// 2. Runs ONE fused 40-layer batched `3 * B` target verify pass (`gdn_verify_1write` + batched
    ///    QSA/PLE/MoE + DFlash2 feature capture + greedy argmax or exact Leviathan verify).
    /// 3. Commits each slot via O(1) swap / sparse GDN reject replay and feeds ONLY each slot's
    ///    committed captured feature rows into its isolated [`DFlash2Session`].
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU backend errors.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batched_dflash2_k2_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        df_sessions: &mut [&mut DFlash2Session<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_k2_impl(
            cur_toks,
            eos_ids,
            max_accept,
            slots,
            caches,
            Some(df_sessions),
            ws,
        )
    }

    /// Executes one Single-Graph `K = 2` Batched MTP speculative decode step across `B` slots
    /// (`Draft1(B) -> Draft2(B) -> Verify(3B)`) with optional per-slot stochastic Leviathan
    /// verification.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU backend errors.
    pub fn step_batched_mtp_k2_decode_sampled(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_k2_impl(cur_toks, eos_ids, max_accept, slots, caches, None, ws)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_batched_k2_impl(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        mut df_sessions: Option<&mut [&mut DFlash2Session<B>]>,
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        let b = caches.len();
        if b < 2
            || cur_toks.len() != b
            || max_accept.len() != b
            || slots.is_some_and(|s| s.len() != b)
            || df_sessions.as_ref().is_some_and(|d| d.len() != b)
        {
            return Err(EngineError::InvalidInput(format!(
                "batched K=2 decode length mismatch: b={b}, cur_toks={}, max_accept={}",
                cur_toks.len(),
                max_accept.len()
            )));
        }
        let is_dflash2 = df_sessions.is_some();
        let use_stochastic = slots.is_some_and(|sl| sl.iter().any(|s| !s.sampling.is_greedy()));
        if !is_dflash2 && self.mtp.is_none() {
            return Err(EngineError::InvalidInput(
                "batched MTP K=2 requested on model without MTP head".to_owned(),
            ));
        }
        let df_model = if is_dflash2 {
            Some(self.dflash2.as_deref().ok_or_else(|| {
                EngineError::InvalidInput(
                    "batched DFlash2 K=2 requested without loaded DFlash2 model".to_owned(),
                )
            })?)
        } else {
            None
        };
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;
        let s3_u32 = b_u32.saturating_mul(3);
        let tc = &self.config.text_config;
        let hc = tc.hc_count;
        let d = tc.hidden_size;
        let hc_d = hc.checked_mul(d).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc_d as usize) * 2;
        let r_idx = tc.indexer_compress_ratio.max(1);

        let mut max_ctx_needed = ws.max_ctx;
        for cache in caches.iter_mut() {
            let need = cache.processed_tokens.saturating_add(6);
            if need > cache.max_ctx {
                ws.drain_pending()?;
            }
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
        }
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
        self.ensure_batched_mtp_k2_workspace(ws, b_u32)?;
        if let Some(df) = df_model {
            let cap_bytes = (3 * b) * (df.config().concat_dim() as usize) * 2;
            let need_realloc = ws
                .dflash2_cap_buf
                .as_ref()
                .is_none_or(|(cap, _)| *cap < cap_bytes);
            if need_realloc {
                let buf = self.ctx.alloc_zeroed_buffer(cap_bytes, Placement::Host)?;
                ws.dflash2_cap_buf = Some((cap_bytes, buf));
            }
        }
        let async_prime = ws.async_prime && !is_dflash2;
        let mut prev_prime = ws.pending_prime.take();

        // Phase 0 (Batched DFlash2): run all `B` isolated RING8 draft passes in ONE shared
        // concurrent GPU command buffer sharing the 259 MiB MXFP4 DFlash2 weights!
        let mut df_verify_ids = Vec::new();
        let mut df_dist_packed = Vec::new();
        if let (Some(df), Some(df_list)) = (df_model, df_sessions.as_deref_mut()) {
            let mut anchor_emb = vec![0.0_f32; tc.hidden_size as usize];
            let mut draft_batch = self.ctx.begin_concurrent_batch(true)?;
            for (slot_i, df_sess) in df_list.iter_mut().enumerate() {
                let anchor_tok = cur_toks[slot_i].cast_unsigned();
                self.embed_row_f32_into(anchor_tok, &mut anchor_emb)?;
                let (samp, seed) = slots.and_then(|sl| sl.get(slot_i)).map_or_else(
                    || {
                        (
                            SamplingConfig::default(),
                            0xD1F2_u32.wrapping_add(slot_i as u32),
                        )
                    },
                    |s| (s.sampling, s.step_seed ^ 0xD1F2_u32),
                );
                let _ = df.encode_propose_into(
                    &*self.ctx,
                    &self.pipes,
                    &mut draft_batch,
                    df_sess,
                    anchor_tok,
                    &anchor_emb,
                    &self.lm_head,
                    self.vocab_map.as_deref(),
                    None,
                    2,
                    samp,
                    seed,
                )?;
            }
            draft_batch.commit_and_wait()?;
            df_verify_ids.resize(3 * b, 0_i32);
            df_verify_ids[..b].copy_from_slice(&cur_toks[..b]);
            if use_stochastic {
                df_dist_packed.resize(2 * b * DFLASH2_SPARSE_M, [u32::MAX, 0_u32]);
            }
            let mut slot_drafts = [0_u32; 2];
            let mut slot_dist = [[u32::MAX, 0_u32]; 2 * DFLASH2_SPARSE_M];
            for (slot_i, df_sess) in df_list.iter().enumerate() {
                df_sess.s_draft_ids.read_into(&mut slot_drafts)?;
                df_verify_ids[b + slot_i] = i32::try_from(slot_drafts[0]).unwrap_or(0);
                df_verify_ids[2 * b + slot_i] = i32::try_from(slot_drafts[1]).unwrap_or(0);
                if use_stochastic {
                    df_sess.s_draft_dist.read_into(&mut slot_dist)?;
                    let dst0 = slot_i * DFLASH2_SPARSE_M;
                    let dst1 = (b + slot_i) * DFLASH2_SPARSE_M;
                    df_dist_packed[dst0..dst0 + DFLASH2_SPARSE_M]
                        .copy_from_slice(&slot_dist[..DFLASH2_SPARSE_M]);
                    df_dist_packed[dst1..dst1 + DFLASH2_SPARSE_M]
                        .copy_from_slice(&slot_dist[DFLASH2_SPARSE_M..2 * DFLASH2_SPARSE_M]);
                }
            }
        }

        let Some(mtp_ws) = ws.mtp_k2.as_mut() else {
            return Err(EngineError::InvalidInput(
                "failed to initialize batched MTP K=2 workspace".to_owned(),
            ));
        };

        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        // 1. Populate unified Draft1(B) + Draft2(B) + Verify(3B) slot table & initial tokens.
        if is_dflash2 {
            mtp_ws.verify_ids_buf.write_slice(&df_verify_ids)?;
            if use_stochastic {
                mtp_ws.draft_dist_buf.write_slice(&df_dist_packed)?;
            }
        } else {
            mtp_ws.verify_ids_buf.write_slice(cur_toks)?;
        }
        if use_stochastic && let Some(sl) = slots {
            let descs: Vec<BatchedSampleSlotDesc> = sl
                .iter()
                .map(|s| BatchedSampleSlotDesc {
                    inv_temp: if s.sampling.is_greedy() {
                        0.0
                    } else {
                        1.0 / s.sampling.temperature
                    },
                    top_p: s.sampling.top_p,
                    min_p: s.sampling.min_p,
                    top_k: s.sampling.top_k,
                    rng_seed: s.step_seed,
                    ..BatchedSampleSlotDesc::default()
                })
                .collect();
            mtp_ws.sample_slot_descs.write_slice(&descs)?;
        }
        {
            let bytes = mtp_ws.slot_table.as_mut_bytes()?;
            if !is_dflash2 {
                for (slot_i, cache) in caches.iter().enumerate() {
                    let Some(LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        offset,
                        max_ctx,
                    }) = cache.mtp_layer.as_ref()
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing mtp_layer QSA cache on batched MTP K=2 slot".to_owned(),
                        ));
                    };
                    let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                        k_cache.view().gpu_address(),
                        v_cache.view().gpu_address(),
                        pending_k.view().gpu_address(),
                        block_keys.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for batched MTP K=2 QSA cache".to_owned(),
                        ));
                    };
                    let Some(last_h) = cache.last_h.as_ref() else {
                        return Err(EngineError::InvalidInput(
                            "missing last_h on batched MTP K=2 slot".to_owned(),
                        ));
                    };
                    let Some(lh_addr) = last_h.view().gpu_address() else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU address for batched MTP K=2 last_h".to_owned(),
                        ));
                    };
                    let lh_off = mtp_ws.last_h_gather_off + slot_i * 16;
                    write_u64(bytes, lh_off, lh_addr);
                    write_u32(bytes, lh_off + 8, u32::try_from(slot_i).unwrap_or(0));
                    write_u32(bytes, lh_off + 12, 0);
                    for (base_off, pos_off) in [
                        (mtp_ws.mtp_draft1_qsa_off, *offset),
                        (mtp_ws.mtp_draft2_qsa_off, *offset + 1),
                    ] {
                        let off = base_off + slot_i * QSA_SLOT_DESC_BYTES;
                        write_u64(bytes, off, kc);
                        write_u64(bytes, off + 8, vc);
                        write_u64(bytes, off + 16, pk);
                        write_u64(bytes, off + 24, bk);
                        write_u32(bytes, off + 32, pos_off);
                        write_u32(bytes, off + 36, *max_ctx);
                        write_u32(bytes, off + 40, (pos_off + 1) / r_idx);
                        write_u32(bytes, off + 44, 0);
                    }
                }
            }
            for (li, layer) in self.layers.iter().enumerate() {
                if layer.ple.is_some() && mtp_ws.ple_ver0_offs[li] != usize::MAX {
                    for (slot_i, cache) in caches.iter().enumerate() {
                        let LayerCache::DeltaNet {
                            ple_ngram_tail: Some(ple_nt),
                            ple_conv_state: Some(ple_cs),
                            ple_active,
                            ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing PLE cache on batched MTP K=2 verify".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        let (
                            Some(p_nt),
                            Some(n_nt),
                            Some(s1_nt),
                            Some(s2_nt),
                            Some(p_cs),
                            Some(n_cs),
                            Some(s1_cs),
                            Some(s2_cs),
                        ) = (
                            ple_nt[cur_p].view().gpu_address(),
                            ple_nt[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_tail[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_tail[li][slot_i].view().gpu_address(),
                            ple_cs[cur_p].view().gpu_address(),
                            ple_cs[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_conv[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_conv[li][slot_i].view().gpu_address(),
                        )
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched MTP K=2 PLE".to_owned(),
                            ));
                        };
                        let off0 = mtp_ws.ple_ver0_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off0, p_nt);
                        write_u64(bytes, off0 + 8, n_nt);
                        write_u64(bytes, off0 + 16, p_cs);
                        write_u64(bytes, off0 + 24, n_cs);
                        let off1 = mtp_ws.ple_ver1_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off1, n_nt);
                        write_u64(bytes, off1 + 8, s1_nt);
                        write_u64(bytes, off1 + 16, n_cs);
                        write_u64(bytes, off1 + 24, s1_cs);
                        let off2 = mtp_ws.ple_ver2_offs[li] + slot_i * PLE_SLOT_DESC_BYTES;
                        write_u64(bytes, off2, s1_nt);
                        write_u64(bytes, off2 + 8, s2_nt);
                        write_u64(bytes, off2 + 16, s1_cs);
                        write_u64(bytes, off2 + 24, s2_cs);
                    }
                }
                match &layer.mixer {
                    Mixer::Gdn(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                recurrent_state,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on batched MTP K=2 verify".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            if mtp_ws.use_gdn_1write {
                                let (
                                    Some(p_c),
                                    Some(n_c),
                                    Some(s1_c),
                                    Some(s2_c),
                                    Some(rec),
                                    Some(s1_rec),
                                ) = (
                                    conv_state[cur_c].view().gpu_address(),
                                    conv_state[nxt_c].view().gpu_address(),
                                    mtp_ws.spec1_gdn_conv[li][slot_i].view().gpu_address(),
                                    mtp_ws.spec2_gdn_conv[li][slot_i].view().gpu_address(),
                                    recurrent_state.view().gpu_address(),
                                    mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                                )
                                else {
                                    return Err(EngineError::InvalidInput(
                                        "missing GPU addresses for batched MTP K=2 1-write GDN"
                                            .to_owned(),
                                    ));
                                };
                                let off1w = mtp_ws.gdn_ver1w_offs[li]
                                    + slot_i * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES;
                                write_u64(bytes, off1w, p_c);
                                write_u64(bytes, off1w + 8, n_c);
                                write_u64(bytes, off1w + 16, s1_c);
                                write_u64(bytes, off1w + 24, s2_c);
                                write_u64(bytes, off1w + 32, 0);
                                write_u64(bytes, off1w + 40, rec);
                                write_u64(bytes, off1w + 48, s1_rec);
                                write_u64(bytes, off1w + 56, 0);
                            } else {
                                let (
                                    Some(p_c),
                                    Some(n_c),
                                    Some(s1_c),
                                    Some(s2_c),
                                    Some(rec),
                                    Some(s1_rec),
                                    Some(s2_rec),
                                ) = (
                                    conv_state[cur_c].view().gpu_address(),
                                    conv_state[nxt_c].view().gpu_address(),
                                    mtp_ws.spec1_gdn_conv[li][slot_i].view().gpu_address(),
                                    mtp_ws.spec2_gdn_conv[li][slot_i].view().gpu_address(),
                                    recurrent_state.view().gpu_address(),
                                    mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                                    mtp_ws.spec2_gdn_rec[li][slot_i].view().gpu_address(),
                                )
                                else {
                                    return Err(EngineError::InvalidInput(
                                        "missing GPU addresses for batched MTP K=2 GDN".to_owned(),
                                    ));
                                };
                                let off0 = mtp_ws.gdn_pre0_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off0, p_c);
                                write_u64(bytes, off0 + 8, n_c);
                                write_u64(bytes, off0 + 16, rec);
                                let off1 = mtp_ws.gdn_pre1_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off1, n_c);
                                write_u64(bytes, off1 + 8, s1_c);
                                write_u64(bytes, off1 + 16, s1_rec);
                                let off2 = mtp_ws.gdn_pre2_offs[li] + slot_i * GDN_SLOT_DESC_BYTES;
                                write_u64(bytes, off2, s1_c);
                                write_u64(bytes, off2 + 8, s2_c);
                                write_u64(bytes, off2 + 16, s2_rec);
                                let off3 =
                                    mtp_ws.gdn_ver3_offs[li] + slot_i * GDN_VERIFY3_SLOT_DESC_BYTES;
                                write_u64(bytes, off3, rec);
                                write_u64(bytes, off3 + 8, s1_rec);
                                write_u64(bytes, off3 + 16, s2_rec);
                            }
                        }
                    }
                    Mixer::Qsa(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                pending_k,
                                block_keys,
                                offset,
                                max_ctx,
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA cache on batched MTP K=2 verify".to_owned(),
                                ));
                            };
                            let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                                k_cache.view().gpu_address(),
                                v_cache.view().gpu_address(),
                                pending_k.view().gpu_address(),
                                block_keys.view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP K=2 QSA".to_owned(),
                                ));
                            };
                            for (tok_j, pos_off) in [
                                (slot_i, *offset),
                                (b + slot_i, *offset + 1),
                                (2 * b + slot_i, *offset + 2),
                            ] {
                                let off = mtp_ws.qsa_ver3_offs[li] + tok_j * QSA_SLOT_DESC_BYTES;
                                write_u64(bytes, off, kc);
                                write_u64(bytes, off + 8, vc);
                                write_u64(bytes, off + 16, pk);
                                write_u64(bytes, off + 24, bk);
                                write_u32(bytes, off + 32, pos_off);
                                write_u32(bytes, off + 36, *max_ctx);
                                write_u32(bytes, off + 40, (pos_off + 1) / r_idx);
                                write_u32(bytes, off + 44, 0);
                            }
                        }
                    }
                }
            }
        }

        // 2. Single Fused GPU Graph: Draft1(B) -> Draft2(B) -> 40-Layer Verify(3B) -> Argmax(3B)
        {
            let scratch = &mtp_ws.verify_scratch;
            let a = &scratch.arena;
            let mut h_view = a.view(scratch.h_stream)?;
            let mut h_alt_view = a.view(scratch.h_stream_alt)?;
            let normed_v = a.view(scratch.normed)?;
            let hc_down_v = a.view(scratch.hc_down)?;
            let hc_w_v = a.view(scratch.hc_w)?;
            let hc_up_v = a.view(scratch.hc_up)?;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let k_v = a.view(scratch.k_buf)?;
            let v_v = a.view(scratch.v_buf)?;
            let g_v = a.view(scratch.g_buf)?;
            let beta_v = a.view(scratch.beta_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;
            let moe_accum_v = a.view(scratch.moe_accum_f32)?;
            let inj_a_v = a.view(scratch.inject_a)?;
            let inj_b_v = a.view(scratch.inject_b)?;
            let logits_v = a.view(scratch.logits)?;
            let ple_emb_v = a.view(scratch.ple_emb)?;
            let ple_key_v = a.view(scratch.ple_key)?;
            let ple_val_v = a.view(scratch.ple_val)?;
            let ple_gated_v = a.view(scratch.ple_gated)?;
            let ple_cin_v = a.view(scratch.ple_conv_in)?;

            let lr = tc.hc_lowrank_dim;
            let norm_p = HcNormParams {
                s: s3_u32,
                hc,
                d,
                eps: tc.rms_norm_eps,
            };
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_scale = (tc.head_dim as f32).sqrt().recip();
            let gdn_qk_row_bytes =
                (tc.linear_num_key_heads as usize) * (tc.linear_key_head_dim as usize) * 2;
            let gdn_v_row_bytes =
                (tc.linear_num_value_heads as usize) * (tc.linear_value_head_dim as usize) * 2;
            let gdn_hv_f32_bytes = (tc.linear_num_value_heads as usize) * 4;
            let st_v = mtp_ws.slot_table.view();

            let mut batch = self.ctx.begin_concurrent_batch(false)?;
            Self::register_indirect_caches_k2(&mut batch, caches, mtp_ws)?;
            let draft1_v = mtp_ws.verify_ids_buf.slice(b * 4, b * 4)?;
            let draft2_v = mtp_ws.verify_ids_buf.slice(2 * b * 4, b * 4)?;
            let sparse_m_active = if is_dflash2 {
                DFLASH2_SPARSE_M as u32
            } else {
                MTP_SPARSE_DIST_M
            };
            let dist_seg_bytes = b * (sparse_m_active as usize) * 8;
            let sd_bytes = b * std::mem::size_of::<BatchedSampleSlotDesc>();
            if !is_dflash2 && let Some(mtp) = self.mtp.as_ref() {
                let gather_slots_v = mtp_ws.slot_table.slice(mtp_ws.last_h_gather_off, b * 16)?;
                self.pipes.mtp_gather_bf16_rows_batched(
                    &mut batch,
                    gather_slots_v,
                    mtp_ws.draft_h_in.view(),
                    b_u32,
                    hc_d,
                )?;
                batch.barrier()?;
                // Draft 1: `(last_h, tok0) -> (draft_h1_out, draft1 into verify_ids[B..2B])`
                let mtp_d1_slots = mtp_ws
                    .slot_table
                    .slice(mtp_ws.mtp_draft1_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                let tok0_v = mtp_ws.verify_ids_buf.slice(0, b * 4)?;
                let d1_stoch = if use_stochastic {
                    Some((
                        mtp_ws.sample_slot_descs.slice(0, sd_bytes)?,
                        mtp_ws.draft_dist_buf.slice(0, dist_seg_bytes)?,
                        0x11_u32,
                    ))
                } else {
                    None
                };
                mtp.encode_batched_step_sampled(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    mtp_ws.draft_h_in.view(),
                    tok0_v,
                    b_u32,
                    mtp_d1_slots,
                    &ws.scratch,
                    Some(draft1_v),
                    Some(mtp_ws.draft_h1_out.view()),
                    d1_stoch,
                )?;
                batch.barrier()?;
                // Draft 2: `(draft_h1_out, draft1) -> draft2 into verify_ids[2B..3B]`
                let mtp_d2_slots = mtp_ws
                    .slot_table
                    .slice(mtp_ws.mtp_draft2_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                let d2_stoch = if use_stochastic {
                    Some((
                        mtp_ws.sample_slot_descs.slice(0, sd_bytes)?,
                        mtp_ws
                            .draft_dist_buf
                            .slice(dist_seg_bytes, dist_seg_bytes)?,
                        0x22_u32,
                    ))
                } else {
                    None
                };
                mtp.encode_batched_step_sampled(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    mtp_ws.draft_h1_out.view(),
                    draft1_v,
                    b_u32,
                    mtp_d2_slots,
                    &ws.scratch,
                    Some(draft2_v),
                    None,
                    d2_stoch,
                )?;
                batch.barrier()?;
            }
            let df_cap_view = match (df_model, ws.dflash2_cap_buf.as_ref()) {
                (Some(df), Some((_, buf))) => Some((df.target_layer_ids(), buf.view())),
                _ => None,
            };

            // 40-Layer Verify (`S = 3 * B`)
            self.pipes.embedding_tile(
                &mut batch,
                mtp_ws.verify_ids_buf.view(),
                self.embed.w_q.view(),
                self.embed.scales.view(),
                self.embed.biases.view(),
                h_view,
                EmbedParams {
                    s: s3_u32,
                    d,
                    hc,
                    bits: self.embed.bits,
                    g: self.embed.group_size,
                },
            )?;
            batch.barrier()?;

            let mut pending_inj = inj_a_v;
            let mut has_pending = false;
            let mut pending_is_f32 = false;

            for (li, layer) in self.layers.iter().enumerate() {
                if let Some(ple) = &layer.ple {
                    if has_pending {
                        let mix_p = HcMixParams {
                            s: s3_u32,
                            hc,
                            d,
                            lowrank: lr,
                            down_dim: lr + hc,
                            emit_inject: 0,
                        };
                        if pending_is_f32 {
                            self.pipes.hc_inject_add_f32(
                                &mut batch,
                                h_view,
                                moe_accum_v,
                                pending_inj,
                                mix_p,
                            )?;
                        } else {
                            self.pipes.hc_inject_add(
                                &mut batch,
                                h_view,
                                block_out_v,
                                pending_inj,
                                mix_p,
                            )?;
                        }
                        batch.barrier()?;
                        has_pending = false;
                        pending_is_f32 = false;
                    }
                    let ple_hash_p = PleHashParams {
                        s: b_u32,
                        ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                        heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                        num_heads: ple.num_heads,
                        head_dim: ple.head_dim,
                        bits: ple.bits,
                        group_size: ple.group_size,
                        _pad0: 0,
                        eos_token_id: i64::from(self.eos_token_id),
                        weight_scale: 1.0,
                        _pad1: 0,
                    };
                    let ple_offs = [
                        mtp_ws.ple_ver0_offs[li],
                        mtp_ws.ple_ver1_offs[li],
                        mtp_ws.ple_ver2_offs[li],
                    ];
                    match ple.table.active_ref() {
                        PleTableRef::Resident(ResidentPleBuffers {
                            mults,
                            head_sizes,
                            head_row_offs,
                            table_w,
                            table_s,
                            table_b,
                            ..
                        }) => {
                            for (seg, &poff) in ple_offs.iter().enumerate() {
                                let pv = st_v.subslice(poff, b * PLE_SLOT_DESC_BYTES)?;
                                self.pipes.ple_hash_lookup_batched(
                                    &mut batch,
                                    pv,
                                    mtp_ws.verify_ids_buf.slice(seg * b * 4, b * 4)?,
                                    mults.view(),
                                    head_sizes.view(),
                                    head_row_offs.view(),
                                    table_w.view(),
                                    table_s.view(),
                                    table_b.view(),
                                    ple_emb_v.subslice(seg * b * d_bytes, b * d_bytes)?,
                                    ple_hash_p,
                                )?;
                                batch.barrier()?;
                            }
                        }
                        PleTableRef::Disk(disk) => {
                            let d_elems = d as usize;
                            disk.encode_lookup_segments(
                                &*self.ctx,
                                &mut batch,
                                &self.pipes,
                                3 * b,
                                i64::from(self.eos_token_id),
                                ple_emb_v,
                                true,
                                |dp, out, eos| {
                                    for (slot_i, cache) in caches.iter_mut().enumerate() {
                                        let LayerCache::DeltaNet {
                                            ple_ngram_tail: Some(ple_nt),
                                            ple_active,
                                            ..
                                        } = &mut cache.layers[li]
                                        else {
                                            return Err(EngineError::InvalidInput(
                                                "missing PLE cache on batched MTP-K2 verify"
                                                    .to_owned(),
                                            ));
                                        };
                                        let cur_p = *ple_active;
                                        let [p0, p1] = ple_nt;
                                        let (nt_cur, nt_nxt) =
                                            if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                        dp.lookup_one_slot_into(
                                            nt_cur,
                                            nt_nxt,
                                            mtp_ws.verify_ids_buf.slice(slot_i * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[slot_i * d_elems..(slot_i + 1) * d_elems],
                                        )?;
                                        dp.lookup_one_slot_into(
                                            nt_nxt,
                                            &mut mtp_ws.spec1_ple_tail[li][slot_i],
                                            mtp_ws.verify_ids_buf.slice((b + slot_i) * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[(b + slot_i) * d_elems
                                                ..(b + slot_i + 1) * d_elems],
                                        )?;
                                        dp.lookup_one_slot_into(
                                            &mtp_ws.spec1_ple_tail[li][slot_i],
                                            &mut mtp_ws.spec2_ple_tail[li][slot_i],
                                            mtp_ws.verify_ids_buf.slice((2 * b + slot_i) * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[(2 * b + slot_i) * d_elems
                                                ..(2 * b + slot_i + 1) * d_elems],
                                        )?;
                                    }
                                    Ok(())
                                },
                            )?;
                            batch.barrier()?;
                        }
                    }
                    self.pipes.qmv_or_qmm(
                        &mut batch,
                        ple_emb_v,
                        ple.key_proj.as_view(),
                        ple_key_v,
                        s3_u32,
                    )?;
                    self.pipes.qmv_or_qmm(
                        &mut batch,
                        ple_emb_v,
                        ple.value_proj.as_view(),
                        ple_val_v,
                        s3_u32,
                    )?;
                    batch.barrier()?;
                    let ple_gate_p3 = PleGateParams {
                        s: s3_u32,
                        hc,
                        d,
                        conv_k: tc.ple_conv_kernel_size,
                        dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                        eps: tc.rms_norm_eps,
                    };
                    self.pipes.ple_gate_norm(
                        &mut batch,
                        ple_key_v,
                        ple_val_v,
                        h_view,
                        ple.norm_key.view(),
                        ple.norm_query.view(),
                        ple.norm_conv.view(),
                        ple_gated_v,
                        ple_cin_v,
                        ple_gate_p3,
                    )?;
                    batch.barrier()?;
                    let ple_gate_p1 = PleGateParams {
                        s: b_u32,
                        ..ple_gate_p3
                    };
                    for (seg, &poff) in ple_offs.iter().enumerate() {
                        let pv = st_v.subslice(poff, b * PLE_SLOT_DESC_BYTES)?;
                        self.pipes.ple_short_conv_add_batched(
                            &mut batch,
                            ple_cin_v.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                            ple_gated_v.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                            pv,
                            ple.conv_w.view(),
                            h_view.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                            ple_gate_p1,
                        )?;
                        batch.barrier()?;
                    }
                }

                let next_inj = if pending_inj == inj_a_v {
                    inj_b_v
                } else {
                    inj_a_v
                };
                let next_h = encode_hc_block(
                    &mut batch,
                    &self.pipes,
                    &layer.attn_hc,
                    h_view,
                    h_alt_view,
                    if has_pending {
                        Some(if pending_is_f32 {
                            PendingInject::F32(moe_accum_v, pending_inj)
                        } else {
                            PendingInject::Bf16(block_out_v, pending_inj)
                        })
                    } else {
                        None
                    },
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    next_inj,
                    norm_p,
                    lr,
                )?;
                if next_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                pending_inj = next_inj;

                if li > 0
                    && let Some((cap_ids, cap_dst)) = df_cap_view
                    && let Some(cap_idx) = cap_ids.iter().position(|&id| id + 1 == li)
                {
                    self.pipes.dflash_capture_slice_bf16(
                        &mut batch,
                        mixed_v,
                        cap_dst,
                        DFlashCaptureParams {
                            s: s3_u32,
                            d,
                            num_captures: cap_ids.len() as u32,
                            cap_idx: cap_idx as u32,
                        },
                    )?;
                }

                match &layer.mixer {
                    Mixer::Gdn(gdn) => {
                        let in_stride_bytes = (gdn.in_proj.out_dim() as usize) * 2;
                        gdn.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s3_u32)?;
                        batch.barrier()?;
                        let gdn_p = GdnParams {
                            s: b_u32,
                            hk: tc.linear_num_key_heads,
                            hv: tc.linear_num_value_heads,
                            d: tc.linear_key_head_dim,
                            conv_k: tc.linear_conv_kernel_dim,
                            in_stride: gdn.in_proj.out_dim(),
                            z_off: gdn.splits[0],
                            b_off: gdn.splits[1],
                            a_off: gdn.splits[2],
                            use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                            eps: tc.rms_norm_eps,
                        };
                        if mtp_ws.use_gdn_1write {
                            let ver1w_v = st_v.subslice(
                                mtp_ws.gdn_ver1w_offs[li],
                                b * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES,
                            )?;
                            let replay_v = mtp_ws.replay_gdn_qkvgb[li]
                                .as_ref()
                                .ok_or_else(|| {
                                    EngineError::InvalidInput(
                                        "missing K=2 GDN replay buffer".to_owned(),
                                    )
                                })?
                                .view();
                            self.pipes.gdn_fused_verify_1write_batched(
                                &mut batch,
                                in_proj_v,
                                ver1w_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                gdn.norm_w.view(),
                                attn_gated_v,
                                replay_v,
                                gdn_p,
                                3,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            batch.barrier()?;
                        } else {
                            let pre_offs = [
                                mtp_ws.gdn_pre0_offs[li],
                                mtp_ws.gdn_pre1_offs[li],
                                mtp_ws.gdn_pre2_offs[li],
                            ];
                            for (seg, &goff) in pre_offs.iter().enumerate() {
                                let pv = st_v.subslice(goff, b * GDN_SLOT_DESC_BYTES)?;
                                self.pipes.gdn_pre_gbeta_batched(
                                    &mut batch,
                                    in_proj_v
                                        .subslice(seg * b * in_stride_bytes, b * in_stride_bytes)?,
                                    pv,
                                    gdn.conv_w.view(),
                                    gdn.a_log.view(),
                                    gdn.dt_bias.view(),
                                    q_v.subslice(seg * b * gdn_qk_row_bytes, b * gdn_qk_row_bytes)?,
                                    k_v.subslice(seg * b * gdn_qk_row_bytes, b * gdn_qk_row_bytes)?,
                                    v_v.subslice(seg * b * gdn_v_row_bytes, b * gdn_v_row_bytes)?,
                                    g_v.subslice(seg * b * gdn_hv_f32_bytes, b * gdn_hv_f32_bytes)?,
                                    beta_v.subslice(
                                        seg * b * gdn_hv_f32_bytes,
                                        b * gdn_hv_f32_bytes,
                                    )?,
                                    gdn_p,
                                )?;
                                batch.barrier()?;
                            }
                            let ver3_v = st_v.subslice(
                                mtp_ws.gdn_ver3_offs[li],
                                b * GDN_VERIFY3_SLOT_DESC_BYTES,
                            )?;
                            self.pipes.gdn_step_norm_gated_verify3_batched(
                                &mut batch,
                                q_v,
                                k_v,
                                v_v,
                                g_v,
                                beta_v,
                                ver3_v,
                                in_proj_v,
                                gdn.norm_w.view(),
                                attn_gated_v,
                                gdn_p,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            batch.barrier()?;
                        }
                        gdn.encode_out_proj(
                            &self.pipes,
                            &mut batch,
                            attn_gated_v,
                            block_out_v,
                            s3_u32,
                        )?;
                        batch.barrier()?;
                    }
                    Mixer::Qsa(qsa) => {
                        qsa.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s3_u32)?;
                        batch.barrier()?;
                        let qsa_slots_v =
                            st_v.subslice(mtp_ws.qsa_ver3_offs[li], 3 * b * QSA_SLOT_DESC_BYTES)?;
                        let qsa_p = QsaParams {
                            s: s3_u32,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: 0,
                            max_ctx: 0,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        self.pipes.qsa_qk_rope_kv_batched(
                            &mut batch,
                            in_proj_v,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v,
                            qsa_slots_v,
                            qsa_p,
                        )?;
                        batch.barrier()?;
                        self.pipes.qsa_dense_sdpa_gated_batched(
                            &mut batch,
                            q_v,
                            in_proj_v,
                            qsa_slots_v,
                            attn_gated_v,
                            qsa_p,
                        )?;
                        batch.barrier()?;
                        qsa.encode_o_proj(
                            &self.pipes,
                            &mut batch,
                            attn_gated_v,
                            block_out_v,
                            s3_u32,
                        )?;
                        batch.barrier()?;
                    }
                }

                let next_inj_mlp = if pending_inj == inj_a_v {
                    inj_b_v
                } else {
                    inj_a_v
                };
                let next_h = encode_hc_block(
                    &mut batch,
                    &self.pipes,
                    &layer.mlp_hc,
                    h_view,
                    h_alt_view,
                    Some(PendingInject::Bf16(block_out_v, pending_inj)),
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    next_inj_mlp,
                    norm_p,
                    lr,
                )?;
                if next_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                pending_inj = next_inj_mlp;
                has_pending = true;
                pending_is_f32 =
                    encode_moe_block(&mut batch, &self.pipes, tc, &layer.mlp, scratch, s3_u32)?;
            }

            let final_h = encode_hc_block(
                &mut batch,
                &self.pipes,
                &self.final_hc,
                h_view,
                h_alt_view,
                Some(if pending_is_f32 {
                    PendingInject::F32(moe_accum_v, pending_inj)
                } else {
                    PendingInject::Bf16(block_out_v, pending_inj)
                }),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                inj_a_v,
                norm_p,
                lr,
            )?;
            if final_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            if let Some((cap_ids, cap_dst)) = df_cap_view
                && let Some(cap_idx) = cap_ids.iter().position(|&id| id + 1 == self.layers.len())
            {
                self.pipes.dflash_capture_slice_bf16(
                    &mut batch,
                    mixed_v,
                    cap_dst,
                    DFlashCaptureParams {
                        s: s3_u32,
                        d,
                        num_captures: cap_ids.len() as u32,
                        cap_idx: cap_idx as u32,
                    },
                )?;
            }
            if !is_dflash2 {
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    h_view,
                    mtp_ws.verify_h_out.view(),
                    0,
                    0,
                    s3_u32 * hc_d,
                )?;
            }
            self.lm_head
                .encode_matmul(&self.pipes, &mut batch, mixed_v, logits_v, s3_u32)?;
            batch.barrier()?;
            if use_stochastic {
                let row_bytes = (self.active_vocab() as usize) * 2;
                let sd_v = mtp_ws.sample_slot_descs.slice(0, sd_bytes)?;
                let dist0_v = mtp_ws.draft_dist_buf.slice(0, dist_seg_bytes)?;
                let dist1_v = mtp_ws
                    .draft_dist_buf
                    .slice(dist_seg_bytes, dist_seg_bytes)?;
                // Concurrent: [verify+reject draft1 || verify+reject draft2 || bonus sample tok2]!
                self.pipes.mtp_verify_sample_batched(
                    &mut batch,
                    logits_v.subslice(0, b * row_bytes)?,
                    sd_v,
                    self.vocab_c2o(),
                    draft1_v,
                    dist0_v,
                    mtp_ws.verify_out_buf.slice(0, b * 4)?,
                    mtp_ws.verify_accepted_buf.slice(0, b * 4)?,
                    BatchedMtpSampleParams {
                        b: b_u32,
                        v: self.active_vocab(),
                        use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                        sparse_m: sparse_m_active,
                        stage_salt: 0x33,
                        mode: 1,
                    },
                )?;
                self.pipes.mtp_verify_sample_batched(
                    &mut batch,
                    logits_v.subslice(b * row_bytes, b * row_bytes)?,
                    sd_v,
                    self.vocab_c2o(),
                    draft2_v,
                    dist1_v,
                    mtp_ws.verify_out_buf.slice(b * 4, b * 4)?,
                    mtp_ws.verify_accepted_buf.slice(b * 4, b * 4)?,
                    BatchedMtpSampleParams {
                        b: b_u32,
                        v: self.active_vocab(),
                        use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                        sparse_m: sparse_m_active,
                        stage_salt: 0x44,
                        mode: 1,
                    },
                )?;
                self.pipes.mtp_verify_sample_batched(
                    &mut batch,
                    logits_v.subslice(2 * b * row_bytes, b * row_bytes)?,
                    sd_v,
                    self.vocab_c2o(),
                    draft2_v,
                    dist1_v,
                    mtp_ws.verify_out_buf.slice(2 * b * 4, b * 4)?,
                    mtp_ws.verify_accepted_buf.slice(2 * b * 4, b * 4)?,
                    BatchedMtpSampleParams {
                        b: b_u32,
                        v: self.active_vocab(),
                        use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                        sparse_m: sparse_m_active,
                        stage_salt: 0x55,
                        mode: 2,
                    },
                )?;
            } else {
                self.pipes.argmax_bf16_mapped(
                    &mut batch,
                    logits_v,
                    mtp_ws.verify_out_buf.view(),
                    self.vocab_c2o(),
                    s3_u32,
                    self.active_vocab(),
                )?;
            }
            batch.barrier()?;
            batch.commit_and_wait()?;
        }

        // Draft1 accurately wrote `(last_h, cur_tok)` into every slot's `mtp_layer` at `prev_off`.
        // (Draft2 speculatively wrote at `prev_off + 1` using approximate `h_d1`, which Prime1 will
        // overwrite with true `h_0` if accepted >= 1, or ignore if accepted == 0!)
        if let Some(p) = prev_prime.take() {
            p.wait()?;
        }
        if !is_dflash2 {
            for cache in caches.iter_mut() {
                if let Some(LayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                    *offset += 1;
                }
            }
        }

        // 3. 3-Way Zero-Copy O(1) Pointer-Swap Commit + Fixed-Shape Prime1/Prime2
        let mut outcomes = Vec::with_capacity(b);
        let mut prime1_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut prime2_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut last_h_src_rows: Vec<u32> = Vec::with_capacity(b);
        let mut gdn_replay_steps: Vec<u32> = vec![0_u32; b];

        for slot_i in 0..b {
            let pred0 = mtp_ws.verify_out_buf.read_scalar::<u32>(slot_i)?;
            let pred1 = mtp_ws.verify_out_buf.read_scalar::<u32>(b + slot_i)?;
            let pred2 = mtp_ws.verify_out_buf.read_scalar::<u32>(2 * b + slot_i)?;
            let draft1 = mtp_ws.verify_ids_buf.read_scalar::<u32>(b + slot_i)?;
            let draft2 = mtp_ws.verify_ids_buf.read_scalar::<u32>(2 * b + slot_i)?;

            let acc1_gpu = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(slot_i)? != 0
            } else {
                draft1 == pred0
            };
            let acc2_gpu = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(b + slot_i)? != 0
            } else {
                draft2 == pred1
            };
            let acc1 = acc1_gpu && max_accept[slot_i] >= 2 && !eos_ids.contains(&pred0);
            let acc2 = acc1 && acc2_gpu && max_accept[slot_i] >= 3 && !eos_ids.contains(&pred1);

            if acc2 {
                for (li, layer) in self.layers.iter().enumerate() {
                    match &mut caches[slot_i].layers[li] {
                        LayerCache::DeltaNet {
                            conv_state,
                            conv_active,
                            recurrent_state,
                            ple_ngram_tail,
                            ple_conv_state,
                            ple_active,
                        } => {
                            let nxt_c = 1 - *conv_active;
                            std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec2_gdn_conv[li][slot_i],
                            );
                            *conv_active = nxt_c;
                            if mtp_ws.use_gdn_1write {
                                std::mem::swap(
                                    recurrent_state,
                                    &mut mtp_ws.spec1_gdn_rec[li][slot_i],
                                );
                            } else {
                                std::mem::swap(
                                    recurrent_state,
                                    &mut mtp_ws.spec2_gdn_rec[li][slot_i],
                                );
                            }
                            if layer.ple.is_some()
                                && let (Some(ple_nt), Some(ple_cs)) =
                                    (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                            {
                                let nxt_p = 1 - *ple_active;
                                std::mem::swap(
                                    &mut ple_nt[nxt_p],
                                    &mut mtp_ws.spec2_ple_tail[li][slot_i],
                                );
                                std::mem::swap(
                                    &mut ple_cs[nxt_p],
                                    &mut mtp_ws.spec2_ple_conv[li][slot_i],
                                );
                                *ple_active = nxt_p;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 3;
                        }
                    }
                }
                caches[slot_i].processed_tokens += 3;
                prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                prime2_slots.push((slot_i, i32::try_from(draft2).unwrap_or(0)));
                last_h_src_rows.push(u32::try_from(2 * b + slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [draft1, draft2, pred2, 0],
                    count: 3,
                    drafted: 2,
                    accepted_drafts: 2,
                });
            } else if acc1 {
                for (li, layer) in self.layers.iter().enumerate() {
                    match &mut caches[slot_i].layers[li] {
                        LayerCache::DeltaNet {
                            conv_state,
                            conv_active,
                            recurrent_state,
                            ple_ngram_tail,
                            ple_conv_state,
                            ple_active,
                        } => {
                            let nxt_c = 1 - *conv_active;
                            std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec1_gdn_conv[li][slot_i],
                            );
                            *conv_active = nxt_c;
                            // Under 1-write, `spec1_gdn_rec` receives untouched S_t and Prime
                            // replays 2 steps into `recurrent_state` (`S_{t+2}`).
                            std::mem::swap(recurrent_state, &mut mtp_ws.spec1_gdn_rec[li][slot_i]);
                            if layer.ple.is_some()
                                && let (Some(ple_nt), Some(ple_cs)) =
                                    (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                            {
                                let nxt_p = 1 - *ple_active;
                                std::mem::swap(
                                    &mut ple_nt[nxt_p],
                                    &mut mtp_ws.spec1_ple_tail[li][slot_i],
                                );
                                std::mem::swap(
                                    &mut ple_cs[nxt_p],
                                    &mut mtp_ws.spec1_ple_conv[li][slot_i],
                                );
                                *ple_active = nxt_p;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 2;
                        }
                    }
                }
                if mtp_ws.use_gdn_1write {
                    gdn_replay_steps[slot_i] = 2;
                }
                caches[slot_i].processed_tokens += 2;
                prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                last_h_src_rows.push(u32::try_from(b + slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [draft1, pred1, 0, 0],
                    count: 2,
                    drafted: 2,
                    accepted_drafts: 1,
                });
            } else {
                for (li, layer) in self.layers.iter().enumerate() {
                    match &mut caches[slot_i].layers[li] {
                        LayerCache::DeltaNet {
                            conv_active,
                            recurrent_state,
                            ple_active,
                            ..
                        } => {
                            *conv_active = 1 - *conv_active;
                            if mtp_ws.use_gdn_1write {
                                std::mem::swap(
                                    recurrent_state,
                                    &mut mtp_ws.spec1_gdn_rec[li][slot_i],
                                );
                            }
                            if layer.ple.is_some() {
                                *ple_active = 1 - *ple_active;
                            }
                        }
                        LayerCache::Qsa { offset, .. }
                        | LayerCache::QsaFrozenQ8 { offset, .. }
                        | LayerCache::QsaPaged { offset, .. }
                        | LayerCache::QsaPagedQ4 { offset, .. } => {
                            *offset += 1;
                        }
                    }
                }
                if mtp_ws.use_gdn_1write {
                    gdn_replay_steps[slot_i] = 1;
                }
                caches[slot_i].processed_tokens += 1;
                last_h_src_rows.push(u32::try_from(slot_i).unwrap_or(0));
                outcomes.push(BatchedMtpSlotOutcome {
                    emitted: [pred0, 0, 0, 0],
                    count: 1,
                    drafted: 2,
                    accepted_drafts: 0,
                });
            }
        }

        // Batched DFlash2 finish path: run ONLY sparse GDN reject replay (if any slot rejected
        // under 1-write) and feed each slot's committed rows of `dflash2_cap_buf` into its
        // isolated `DFlash2Session`!
        if let (Some(df), Some(df_list)) = (df_model, df_sessions) {
            let needs_replay = mtp_ws.use_gdn_1write && gdn_replay_steps.iter().any(|&s| s > 0);
            if needs_replay {
                if let Some(ref mut rs_buf) = mtp_ws.replay_steps_buf {
                    rs_buf.write_slice(&gdn_replay_steps)?;
                }
                let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
                for (li, layer) in self.layers.iter().enumerate() {
                    if !matches!(layer.mixer, Mixer::Gdn(_)) {
                        continue;
                    }
                    for (slot_i, cache) in caches.iter().enumerate() {
                        let LayerCache::DeltaNet {
                            recurrent_state, ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched GDN cache on batched DFlash2 replay".to_owned(),
                            ));
                        };
                        let (Some(src_rec), Some(dst_rec)) = (
                            mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                            recurrent_state.view().gpu_address(),
                        ) else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched DFlash2 GDN replay".to_owned(),
                            ));
                        };
                        let off = mtp_ws.gdn_replay_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                        write_u64(bytes, off, src_rec);
                        write_u64(bytes, off + 8, dst_rec);
                    }
                }
                let mut batch = self.ctx.begin_concurrent_batch(false)?;
                Self::register_indirect_caches_k2(&mut batch, caches, mtp_ws)?;
                if let Some(ref rs_buf) = mtp_ws.replay_steps_buf {
                    let gdn_replay_p = GdnParams {
                        s: b_u32,
                        hk: tc.linear_num_key_heads,
                        hv: tc.linear_num_value_heads,
                        d: tc.linear_key_head_dim,
                        conv_k: tc.linear_conv_kernel_dim,
                        in_stride: 0,
                        z_off: 0,
                        b_off: 0,
                        a_off: 0,
                        use_sigmoid: 0,
                        eps: tc.rms_norm_eps,
                    };
                    for (li, layer) in self.layers.iter().enumerate() {
                        if !matches!(layer.mixer, Mixer::Gdn(_)) {
                            continue;
                        }
                        let rep_slots = mtp_ws
                            .prime_slot_table
                            .slice(mtp_ws.gdn_replay_offs[li], b * GDN_VERIFY2_SLOT_DESC_BYTES)?;
                        let rep_in = mtp_ws.replay_gdn_qkvgb[li]
                            .as_ref()
                            .ok_or_else(|| {
                                EngineError::InvalidInput(
                                    "missing K=2 GDN replay buffer".to_owned(),
                                )
                            })?
                            .view();
                        self.pipes.gdn_reject_replay_batched(
                            &mut batch,
                            rep_in,
                            rep_slots,
                            rs_buf.view(),
                            gdn_replay_p,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                    }
                }
                batch.commit_and_wait()?;
            }
            if let Some((_, ref cap_buf)) = ws.dflash2_cap_buf {
                let concat_dim = df.config().concat_dim() as usize;
                let mut cap_all = vec![0_u16; 3 * b * concat_dim];
                cap_buf.read_into(&mut cap_all)?;
                let mut slot_rows = Vec::with_capacity(3 * concat_dim);
                for (slot_i, (df_sess, outcome)) in
                    df_list.iter_mut().zip(outcomes.iter()).enumerate()
                {
                    let committed = usize::from(outcome.accepted_drafts) + 1;
                    slot_rows.clear();
                    for seg in 0..committed {
                        let off = (seg * b + slot_i) * concat_dim;
                        slot_rows.extend_from_slice(&cap_all[off..off + concat_dim]);
                    }
                    df_sess.push_captured_bf16(&slot_rows)?;
                }
            }
            return Ok(outcomes);
        }

        let Some(mtp) = self.mtp.as_ref() else {
            return Err(EngineError::InvalidInput(
                "batched MTP K=2 requested on model without MTP head".to_owned(),
            ));
        };
        let has_p1 = !prime1_slots.is_empty();
        let has_p2 = !prime2_slots.is_empty();
        if has_p1 {
            let mut prime_ids = vec![0_i32; 2 * b];
            let mut is_p1 = vec![false; b];
            let mut is_p2 = vec![false; b];
            for &(slot_i, id) in &prime1_slots {
                prime_ids[slot_i] = id;
                is_p1[slot_i] = true;
            }
            for &(slot_i, id) in &prime2_slots {
                prime_ids[b + slot_i] = id;
                is_p2[slot_i] = true;
            }
            mtp_ws.prime_ids_buf.write_slice(&prime_ids)?;
            let LayerCache::Qsa {
                k_cache: dk,
                v_cache: dv,
                pending_k: dpk,
                block_keys: dbk,
                max_ctx: dmax,
                ..
            } = &mtp_ws.dummy_mtp_qsa
            else {
                return Err(EngineError::InvalidInput(
                    "invalid dummy_mtp_qsa cache".to_owned(),
                ));
            };
            let (Some(dk_a), Some(dv_a), Some(dpk_a), Some(dbk_a)) = (
                dk.view().gpu_address(),
                dv.view().gpu_address(),
                dpk.view().gpu_address(),
                dbk.view().gpu_address(),
            ) else {
                return Err(EngineError::InvalidInput(
                    "missing dummy_mtp_qsa GPU addresses".to_owned(),
                ));
            };
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for slot_i in 0..b {
                let off1 = mtp_ws.mtp_prime1_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                let off2 = mtp_ws.mtp_prime2_qsa_off + slot_i * QSA_SLOT_DESC_BYTES;
                if is_p1[slot_i] {
                    let Some(LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        offset,
                        max_ctx,
                    }) = caches[slot_i].mtp_layer.as_ref()
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing mtp_layer QSA cache on prime".to_owned(),
                        ));
                    };
                    let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                        k_cache.view().gpu_address(),
                        v_cache.view().gpu_address(),
                        pending_k.view().gpu_address(),
                        block_keys.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses on prime".to_owned(),
                        ));
                    };
                    write_u64(bytes, off1, kc);
                    write_u64(bytes, off1 + 8, vc);
                    write_u64(bytes, off1 + 16, pk);
                    write_u64(bytes, off1 + 24, bk);
                    write_u32(bytes, off1 + 32, *offset);
                    write_u32(bytes, off1 + 36, *max_ctx);
                    write_u32(bytes, off1 + 40, (*offset + 1) / r_idx);
                    write_u32(bytes, off1 + 44, 0);
                    if is_p2[slot_i] {
                        let off_next = *offset + 1;
                        write_u64(bytes, off2, kc);
                        write_u64(bytes, off2 + 8, vc);
                        write_u64(bytes, off2 + 16, pk);
                        write_u64(bytes, off2 + 24, bk);
                        write_u32(bytes, off2 + 32, off_next);
                        write_u32(bytes, off2 + 36, *max_ctx);
                        write_u32(bytes, off2 + 40, (off_next + 1) / r_idx);
                        write_u32(bytes, off2 + 44, 0);
                    } else {
                        write_u64(bytes, off2, dk_a);
                        write_u64(bytes, off2 + 8, dv_a);
                        write_u64(bytes, off2 + 16, dpk_a);
                        write_u64(bytes, off2 + 24, dbk_a);
                        write_u32(bytes, off2 + 32, 0);
                        write_u32(bytes, off2 + 36, *dmax);
                        write_u32(bytes, off2 + 40, 0);
                        write_u32(bytes, off2 + 44, 0);
                    }
                } else {
                    for off in [off1, off2] {
                        write_u64(bytes, off, dk_a);
                        write_u64(bytes, off + 8, dv_a);
                        write_u64(bytes, off + 16, dpk_a);
                        write_u64(bytes, off + 24, dbk_a);
                        write_u32(bytes, off + 32, 0);
                        write_u32(bytes, off + 36, *dmax);
                        write_u32(bytes, off + 40, 0);
                        write_u32(bytes, off + 44, 0);
                    }
                }
            }
        }
        if mtp_ws.use_gdn_1write {
            if let Some(ref mut rs_buf) = mtp_ws.replay_steps_buf {
                rs_buf.write_slice(&gdn_replay_steps)?;
            }
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for (li, layer) in self.layers.iter().enumerate() {
                if !matches!(layer.mixer, Mixer::Gdn(_)) {
                    continue;
                }
                for (slot_i, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "mismatched GDN cache on K=2 replay".to_owned(),
                        ));
                    };
                    let (Some(src_rec), Some(dst_rec)) = (
                        mtp_ws.spec1_gdn_rec[li][slot_i].view().gpu_address(),
                        recurrent_state.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for K=2 GDN replay".to_owned(),
                        ));
                    };
                    let off = mtp_ws.gdn_replay_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                    write_u64(bytes, off, src_rec);
                    write_u64(bytes, off + 8, dst_rec);
                }
            }
        }
        {
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for (slot_i, cache) in caches.iter().enumerate() {
                let Some(lh_addr) = cache.last_h.as_ref().and_then(|b| b.view().gpu_address())
                else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP K=2 last_h scatter".to_owned(),
                    ));
                };
                let sc_off = mtp_ws.last_h_scatter_off + slot_i * 16;
                write_u64(bytes, sc_off, lh_addr);
                write_u32(bytes, sc_off + 8, last_h_src_rows[slot_i]);
                write_u32(bytes, sc_off + 12, 0);
            }
        }
        let new_pending = {
            let mut batch = self.ctx.begin_concurrent_batch(false)?;
            Self::register_indirect_mtp_qsa_k2(&mut batch, caches, mtp_ws)?;
            let scatter_slots_v = mtp_ws
                .prime_slot_table
                .slice(mtp_ws.last_h_scatter_off, b * 16)?;
            self.pipes.mtp_scatter_bf16_rows_batched(
                &mut batch,
                mtp_ws.verify_h_out.view(),
                scatter_slots_v,
                b_u32,
                hc_d,
            )?;
            if mtp_ws.use_gdn_1write
                && let Some(ref rs_buf) = mtp_ws.replay_steps_buf
            {
                let gdn_replay_p = GdnParams {
                    s: b_u32,
                    hk: tc.linear_num_key_heads,
                    hv: tc.linear_num_value_heads,
                    d: tc.linear_key_head_dim,
                    conv_k: tc.linear_conv_kernel_dim,
                    in_stride: 0,
                    z_off: 0,
                    b_off: 0,
                    a_off: 0,
                    use_sigmoid: 0,
                    eps: tc.rms_norm_eps,
                };
                for (li, layer) in self.layers.iter().enumerate() {
                    if !matches!(layer.mixer, Mixer::Gdn(_)) {
                        continue;
                    }
                    let rep_slots = mtp_ws
                        .prime_slot_table
                        .slice(mtp_ws.gdn_replay_offs[li], b * GDN_VERIFY2_SLOT_DESC_BYTES)?;
                    let rep_in = mtp_ws.replay_gdn_qkvgb[li]
                        .as_ref()
                        .ok_or_else(|| {
                            EngineError::InvalidInput("missing K=2 GDN replay buffer".to_owned())
                        })?
                        .view();
                    self.pipes.gdn_reject_replay_batched(
                        &mut batch,
                        rep_in,
                        rep_slots,
                        rs_buf.view(),
                        gdn_replay_p,
                        self.gdn_state_dtype.storage_mode(),
                    )?;
                }
            }
            if has_p1 {
                let p1_slots = mtp_ws
                    .prime_slot_table
                    .slice(mtp_ws.mtp_prime1_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                mtp.encode_batched_step(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    mtp_ws.verify_h_out.slice(0, b * hc_d_bytes)?,
                    mtp_ws.prime_ids_buf.slice(0, b * 4)?,
                    b_u32,
                    p1_slots,
                    &ws.scratch,
                    None,
                    None,
                )?;
                if has_p2 {
                    batch.barrier()?;
                    let p2_slots = mtp_ws
                        .prime_slot_table
                        .slice(mtp_ws.mtp_prime2_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                    mtp.encode_batched_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        mtp_ws.verify_h_out.slice(b * hc_d_bytes, b * hc_d_bytes)?,
                        mtp_ws.prime_ids_buf.slice(b * 4, b * 4)?,
                        b_u32,
                        p2_slots,
                        &ws.scratch,
                        None,
                        None,
                    )?;
                }
            }
            if async_prime {
                Some(batch.commit_async())
            } else {
                batch.commit_and_wait()?;
                None
            }
        };
        ws.pending_prime = new_pending;
        for &(slot_i, _) in &prime1_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }
        for &(slot_i, _) in &prime2_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        Ok(outcomes)
    }

    /// Returns `true` when Single-Graph `K = 3` Batched MTP (`Draft1(B) -> Draft2(B) ->
    /// Draft3(B) -> Verify(4B)` backed by 1-Write Optimistic GDN Verify + Sparse Reject Replay,
    /// `clade:RFC-132` P3) can run on all `caches` within the device VRAM budget.
    #[must_use]
    pub fn can_batched_mtp_k3(&self, caches: &[&mut ModelCache<B>]) -> bool {
        let tc = &self.config.text_config;
        if !self.supports_batched_mtp_k2()
            || !self.pipes.has_batched_slot_tables()
            || !self.pipes.has_gdn_verify_1write()
            || tc.linear_conv_kernel_dim != 4
            || caches.len() < 2
            || caches.len() > 32
        {
            return false;
        }
        let working_set = self.ctx.recommended_max_working_set_bytes();
        if working_set > 0 {
            let gdn_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, Mixer::Gdn(_)))
                .count();
            let gdn_rec_bytes = self
                .gdn_state_dtype
                .state_bytes(
                    tc.linear_num_value_heads as usize,
                    tc.linear_value_head_dim as usize,
                    tc.linear_key_head_dim as usize,
                )
                .unwrap_or(0);
            // 1-Write GDN only allocates ONE speculative recurrent state copy + 4*B scratch.
            let est_k3_bytes = gdn_layers
                .saturating_mul(caches.len())
                .saturating_mul(gdn_rec_bytes)
                .saturating_add(512 * 1024 * 1024);
            if u64::try_from(est_k3_bytes).unwrap_or(u64::MAX) > working_set / 4 {
                return false;
            }
        }
        caches.iter().all(|c| {
            let aligned_mtp = match c.mtp_layer.as_ref() {
                Some(LayerCache::Qsa { offset, .. }) => {
                    c.processed_tokens > 0 && *offset == c.processed_tokens - 1
                }
                _ => false,
            };
            aligned_mtp
                && c.last_h.is_some()
                && c.processed_tokens.saturating_add(4) <= tc.indexer_budget
        })
    }

    /// Lazily allocates `ws.mtp_k3` sized for `min_b.max(8).min(ws.max_batch)` concurrent K=3 MTP
    /// slots (`B <= 32`, `clade:RFC-132` P3).
    #[allow(clippy::too_many_lines)]
    fn ensure_batched_mtp_k3_workspace(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        min_b: u32,
    ) -> Result<()> {
        if ws.mtp_k3.as_ref().is_some_and(|m| m.cap >= min_b) {
            return Ok(());
        }
        ws.drain_pending()?;
        let tc = &self.config.text_config;
        let cap = min_b.max(8).min(ws.max_batch);
        let cap_usize = cap as usize;
        let three_cap_usize = cap_usize.saturating_mul(3);
        let four_cap = cap.saturating_mul(4);
        let four_cap_usize = four_cap as usize;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize).saturating_mul(2);

        let verify_scratch =
            Scratch::for_batched_decode(&*self.ctx, tc, four_cap, ws.max_ctx, self.active_vocab())?;
        let io_3b = three_cap_usize.saturating_mul(4).max(16);
        let io_4b = four_cap_usize.saturating_mul(4).max(16);
        let draft_h_in = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let draft_h1_out = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let draft_h2_out = self
            .ctx
            .alloc_buffer(cap_usize * hc_d_bytes, Placement::Device)?;
        let prime_ids_buf = self.ctx.alloc_buffer(io_3b, Placement::Host)?;
        let verify_ids_buf = self.ctx.alloc_buffer(io_4b, Placement::Host)?;
        let verify_out_buf = self.ctx.alloc_buffer(io_4b, Placement::Host)?;
        let verify_accepted_buf = self.ctx.alloc_zeroed_buffer(io_4b, Placement::Host)?;
        let sample_slot_descs = self.ctx.alloc_zeroed_buffer(
            cap_usize
                .saturating_mul(std::mem::size_of::<BatchedSampleSlotDesc>())
                .max(64),
            Placement::Host,
        )?;
        let draft_dist_buf = self.ctx.alloc_zeroed_buffer(
            three_cap_usize
                .saturating_mul(MTP_SPARSE_DIST_M as usize)
                .saturating_mul(8)
                .max(64),
            Placement::Device,
        )?;
        let verify_h_out = self
            .ctx
            .alloc_buffer(four_cap_usize * hc_d_bytes, Placement::Device)?;

        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let gdn_conv_bytes =
            ((tc.linear_conv_kernel_dim.saturating_sub(1)) as usize) * (conv_dim as usize) * 2;
        let gdn_rec_bytes = self
            .gdn_state_dtype
            .state_bytes(
                tc.linear_num_value_heads as usize,
                tc.linear_value_head_dim as usize,
                tc.linear_key_head_dim as usize,
            )
            .ok_or_else(|| {
                EngineError::InvalidInput("GDN recurrent state size overflow".to_owned())
            })?;
        let ple_conv_slots =
            ((tc.ple_conv_kernel_size.saturating_sub(1)) as usize).saturating_mul(tc.ngram_size);
        let ple_conv_bytes = ple_conv_slots.saturating_mul(hc_d_bytes).max(64);
        let ple_tail_bytes = tc.ngram_size.saturating_sub(1).saturating_mul(4).max(16);
        let replay_layer_bytes = three_cap_usize
            .saturating_mul(tc.linear_num_value_heads as usize)
            .saturating_mul(GDN_REPLAY_HEAD_BYTES);

        let align64 = |n: usize| (n + 63) & !63;
        let mut cursor = 0_usize;
        let last_h_gather_off = cursor;
        cursor += align64(cap_usize * 16);
        let mtp_draft1_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mtp_draft2_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mtp_draft3_qsa_off = cursor;
        cursor += align64(cap_usize * QSA_SLOT_DESC_BYTES);

        let mut prime_cursor =
            align64(cap_usize * 16) + 3 * align64(cap_usize * QSA_SLOT_DESC_BYTES);
        let mut spec_gdn_rec = Vec::with_capacity(self.layers.len());
        let mut spec1_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec3_gdn_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec3_ple_conv = Vec::with_capacity(self.layers.len());
        let mut spec1_ple_tail = Vec::with_capacity(self.layers.len());
        let mut spec2_ple_tail = Vec::with_capacity(self.layers.len());
        let mut spec3_ple_tail = Vec::with_capacity(self.layers.len());
        let mut replay_gdn_qkvgb = Vec::with_capacity(self.layers.len());
        let mut gdn_ver1w_offs = Vec::with_capacity(self.layers.len());
        let mut gdn_replay_offs = Vec::with_capacity(self.layers.len());
        let mut qsa_ver4_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver0_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver1_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver2_offs = Vec::with_capacity(self.layers.len());
        let mut ple_ver3_offs = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            if layer.ple.is_some() {
                let mut pc1 = Vec::with_capacity(cap_usize);
                let mut pc2 = Vec::with_capacity(cap_usize);
                let mut pc3 = Vec::with_capacity(cap_usize);
                let mut pt1 = Vec::with_capacity(cap_usize);
                let mut pt2 = Vec::with_capacity(cap_usize);
                let mut pt3 = Vec::with_capacity(cap_usize);
                for _ in 0..cap_usize {
                    pc1.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pc2.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pc3.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_conv_bytes, Placement::Device)?,
                    );
                    pt1.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                    pt2.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                    pt3.push(
                        self.ctx
                            .alloc_zeroed_buffer(ple_tail_bytes, Placement::Host)?,
                    );
                }
                spec1_ple_conv.push(pc1);
                spec2_ple_conv.push(pc2);
                spec3_ple_conv.push(pc3);
                spec1_ple_tail.push(pt1);
                spec2_ple_tail.push(pt2);
                spec3_ple_tail.push(pt3);
                ple_ver0_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver1_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver2_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
                ple_ver3_offs.push(cursor);
                cursor += align64(cap_usize * PLE_SLOT_DESC_BYTES);
            } else {
                spec1_ple_conv.push(Vec::new());
                spec2_ple_conv.push(Vec::new());
                spec3_ple_conv.push(Vec::new());
                spec1_ple_tail.push(Vec::new());
                spec2_ple_tail.push(Vec::new());
                spec3_ple_tail.push(Vec::new());
                ple_ver0_offs.push(usize::MAX);
                ple_ver1_offs.push(usize::MAX);
                ple_ver2_offs.push(usize::MAX);
                ple_ver3_offs.push(usize::MAX);
            }
            match layer.mixer {
                Mixer::Gdn(_) => {
                    let mut r1 = Vec::with_capacity(cap_usize);
                    let mut c1 = Vec::with_capacity(cap_usize);
                    let mut c2 = Vec::with_capacity(cap_usize);
                    let mut c3 = Vec::with_capacity(cap_usize);
                    for _ in 0..cap_usize {
                        r1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_rec_bytes, Placement::Device)?,
                        );
                        c1.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                        c2.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                        c3.push(
                            self.ctx
                                .alloc_zeroed_buffer(gdn_conv_bytes.max(64), Placement::Device)?,
                        );
                    }
                    spec_gdn_rec.push(r1);
                    spec1_gdn_conv.push(c1);
                    spec2_gdn_conv.push(c2);
                    spec3_gdn_conv.push(c3);
                    gdn_ver1w_offs.push(cursor);
                    cursor += align64(cap_usize * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES);
                    gdn_replay_offs.push(prime_cursor);
                    prime_cursor += align64(cap_usize * GDN_VERIFY2_SLOT_DESC_BYTES);
                    replay_gdn_qkvgb.push(Some(
                        self.ctx
                            .alloc_buffer(replay_layer_bytes.max(64), Placement::Device)?,
                    ));
                    qsa_ver4_offs.push(usize::MAX);
                }
                Mixer::Qsa(_) => {
                    spec_gdn_rec.push(Vec::new());
                    spec1_gdn_conv.push(Vec::new());
                    spec2_gdn_conv.push(Vec::new());
                    spec3_gdn_conv.push(Vec::new());
                    gdn_ver1w_offs.push(usize::MAX);
                    gdn_replay_offs.push(usize::MAX);
                    replay_gdn_qkvgb.push(None);
                    qsa_ver4_offs.push(cursor);
                    cursor += align64(four_cap_usize * QSA_SLOT_DESC_BYTES);
                }
            }
        }

        let dummy_mtp_qsa = ModelCache::new_qsa_layer(&*self.ctx, tc, 4)?;
        let slot_table = self.ctx.alloc_buffer(cursor.max(64), Placement::Host)?;
        let prime_slot_table = self
            .ctx
            .alloc_buffer(prime_cursor.max(64), Placement::Host)?;
        let replay_steps_buf = self
            .ctx
            .alloc_zeroed_buffer(cap_usize.saturating_mul(4).max(16), Placement::Host)?;
        let p_qsa_stride = align64(cap_usize * QSA_SLOT_DESC_BYTES);
        ws.mtp_k3 = Some(BatchedMtpK3Workspace {
            cap,
            verify_scratch,
            draft_h_in,
            draft_h1_out,
            draft_h2_out,
            prime_ids_buf,
            verify_ids_buf,
            verify_out_buf,
            verify_accepted_buf,
            sample_slot_descs,
            draft_dist_buf,
            verify_h_out,
            spec_gdn_rec,
            spec1_gdn_conv,
            spec2_gdn_conv,
            spec3_gdn_conv,
            spec1_ple_conv,
            spec2_ple_conv,
            spec3_ple_conv,
            spec1_ple_tail,
            spec2_ple_tail,
            spec3_ple_tail,
            replay_gdn_qkvgb,
            replay_steps_buf,
            dummy_mtp_qsa,
            slot_table,
            prime_slot_table,
            last_h_gather_off,
            last_h_scatter_off: 0,
            mtp_draft1_qsa_off,
            mtp_draft2_qsa_off,
            mtp_draft3_qsa_off,
            mtp_prime1_qsa_off: align64(cap_usize * 16),
            mtp_prime2_qsa_off: align64(cap_usize * 16) + p_qsa_stride,
            mtp_prime3_qsa_off: align64(cap_usize * 16) + 2 * p_qsa_stride,
            gdn_ver1w_offs,
            gdn_replay_offs,
            qsa_ver4_offs,
            ple_ver0_offs,
            ple_ver1_offs,
            ple_ver2_offs,
            ple_ver3_offs,
        });
        Ok(())
    }

    /// Runs ONE lossless Single-Graph `K = 3` Batched MTP speculative decode cycle across `B`
    /// concurrent greedy sequences (`B >= 2`, up to `4` tokens emitted per slot, `clade:RFC-132`
    /// P3).
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    pub fn step_batched_mtp_k3_decode(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        self.step_batched_mtp_k3_decode_sampled(cur_toks, eos_ids, max_accept, None, caches, ws)
    }

    /// Runs ONE lossless Single-Graph `K = 3` Batched MTP speculative decode cycle (`Draft1(B) ->
    /// Draft2(B) -> Draft3(B) -> Verify(4B)` backed by 1-Write Optimistic GDN Verify + Sparse
    /// Reject Replay, `clade:RFC-132` P3) supporting both greedy and per-slot stochastic sampling.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn step_batched_mtp_k3_decode_sampled(
        &self,
        cur_toks: &[i32],
        eos_ids: &[u32],
        max_accept: &[usize],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<BatchedMtpSlotOutcome>> {
        let b = caches.len();
        if b < 2
            || cur_toks.len() != b
            || max_accept.len() != b
            || slots.is_some_and(|s| s.len() != b)
        {
            return Err(EngineError::InvalidInput(format!(
                "batched MTP K=3 decode length mismatch: b={b}, cur_toks={}, max_accept={}",
                cur_toks.len(),
                max_accept.len()
            )));
        }
        let use_stochastic = slots.is_some_and(|sl| sl.iter().any(|s| !s.sampling.is_greedy()));
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(EngineError::InvalidInput(
                "batched MTP K=3 requested on model without MTP head".to_owned(),
            ));
        };
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;
        let s4_u32 = b_u32.saturating_mul(4);
        let tc = &self.config.text_config;
        let hc = tc.hc_count;
        let d = tc.hidden_size;
        let hc_d = hc.checked_mul(d).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc_d as usize) * 2;
        let r_idx = tc.indexer_compress_ratio.max(1);

        let mut max_ctx_needed = ws.max_ctx;
        for cache in caches.iter_mut() {
            let need = cache.processed_tokens.saturating_add(8);
            if need > cache.max_ctx {
                ws.drain_pending()?;
            }
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
        }
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;
        self.ensure_batched_mtp_k3_workspace(ws, b_u32)?;
        let async_prime = ws.async_prime;
        let mut prev_prime = ws.pending_prime.take();

        let Some(mtp_ws) = ws.mtp_k3.as_mut() else {
            return Err(EngineError::InvalidInput(
                "failed to initialize batched MTP K=3 workspace".to_owned(),
            ));
        };

        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        // 1. Populate unified Draft1(B) + Draft2(B) + Draft3(B) + Verify(4B) slot table.
        mtp_ws.verify_ids_buf.write_slice(cur_toks)?;
        if use_stochastic && let Some(sl) = slots {
            let descs: Vec<BatchedSampleSlotDesc> = sl
                .iter()
                .map(|s| BatchedSampleSlotDesc {
                    inv_temp: if s.sampling.is_greedy() {
                        0.0
                    } else {
                        1.0 / s.sampling.temperature
                    },
                    top_p: s.sampling.top_p,
                    min_p: s.sampling.min_p,
                    top_k: s.sampling.top_k,
                    rng_seed: s.step_seed,
                    ..BatchedSampleSlotDesc::default()
                })
                .collect();
            mtp_ws.sample_slot_descs.write_slice(&descs)?;
        }
        {
            let bytes = mtp_ws.slot_table.as_mut_bytes()?;
            for (slot_i, cache) in caches.iter().enumerate() {
                let Some(LayerCache::Qsa {
                    k_cache,
                    v_cache,
                    pending_k,
                    block_keys,
                    offset,
                    max_ctx,
                }) = cache.mtp_layer.as_ref()
                else {
                    return Err(EngineError::InvalidInput(
                        "missing mtp_layer QSA cache on batched MTP K=3 slot".to_owned(),
                    ));
                };
                let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                    k_cache.view().gpu_address(),
                    v_cache.view().gpu_address(),
                    pending_k.view().gpu_address(),
                    block_keys.view().gpu_address(),
                ) else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU addresses for batched MTP K=3 QSA cache".to_owned(),
                    ));
                };
                let Some(lh_addr) = cache.last_h.as_ref().and_then(|b| b.view().gpu_address())
                else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP K=3 last_h".to_owned(),
                    ));
                };
                let lh_off = mtp_ws.last_h_gather_off + slot_i * 16;
                write_u64(bytes, lh_off, lh_addr);
                write_u32(bytes, lh_off + 8, u32::try_from(slot_i).unwrap_or(0));
                write_u32(bytes, lh_off + 12, 0);
                for (base_off, pos_off) in [
                    (mtp_ws.mtp_draft1_qsa_off, *offset),
                    (mtp_ws.mtp_draft2_qsa_off, *offset + 1),
                    (mtp_ws.mtp_draft3_qsa_off, *offset + 2),
                ] {
                    let off = base_off + slot_i * QSA_SLOT_DESC_BYTES;
                    write_u64(bytes, off, kc);
                    write_u64(bytes, off + 8, vc);
                    write_u64(bytes, off + 16, pk);
                    write_u64(bytes, off + 24, bk);
                    write_u32(bytes, off + 32, pos_off);
                    write_u32(bytes, off + 36, *max_ctx);
                    write_u32(bytes, off + 40, (pos_off + 1) / r_idx);
                    write_u32(bytes, off + 44, 0);
                }
            }
            for (li, layer) in self.layers.iter().enumerate() {
                if layer.ple.is_some() && mtp_ws.ple_ver0_offs[li] != usize::MAX {
                    for (slot_i, cache) in caches.iter().enumerate() {
                        let LayerCache::DeltaNet {
                            ple_ngram_tail: Some(ple_nt),
                            ple_conv_state: Some(ple_cs),
                            ple_active,
                            ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing PLE cache on batched MTP K=3 verify".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        let (
                            Some(p_nt),
                            Some(n_nt),
                            Some(s1_nt),
                            Some(s2_nt),
                            Some(s3_nt),
                            Some(p_cs),
                            Some(n_cs),
                            Some(s1_cs),
                            Some(s2_cs),
                            Some(s3_cs),
                        ) = (
                            ple_nt[cur_p].view().gpu_address(),
                            ple_nt[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_tail[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_tail[li][slot_i].view().gpu_address(),
                            mtp_ws.spec3_ple_tail[li][slot_i].view().gpu_address(),
                            ple_cs[cur_p].view().gpu_address(),
                            ple_cs[nxt_p].view().gpu_address(),
                            mtp_ws.spec1_ple_conv[li][slot_i].view().gpu_address(),
                            mtp_ws.spec2_ple_conv[li][slot_i].view().gpu_address(),
                            mtp_ws.spec3_ple_conv[li][slot_i].view().gpu_address(),
                        )
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing GPU addresses for batched MTP K=3 PLE".to_owned(),
                            ));
                        };
                        for (base, nt_in, nt_out, cs_in, cs_out) in [
                            (mtp_ws.ple_ver0_offs[li], p_nt, n_nt, p_cs, n_cs),
                            (mtp_ws.ple_ver1_offs[li], n_nt, s1_nt, n_cs, s1_cs),
                            (mtp_ws.ple_ver2_offs[li], s1_nt, s2_nt, s1_cs, s2_cs),
                            (mtp_ws.ple_ver3_offs[li], s2_nt, s3_nt, s2_cs, s3_cs),
                        ] {
                            let off = base + slot_i * PLE_SLOT_DESC_BYTES;
                            write_u64(bytes, off, nt_in);
                            write_u64(bytes, off + 8, nt_out);
                            write_u64(bytes, off + 16, cs_in);
                            write_u64(bytes, off + 24, cs_out);
                        }
                    }
                }
                match &layer.mixer {
                    Mixer::Gdn(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                recurrent_state,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on batched MTP K=3 verify".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            let (
                                Some(p_c),
                                Some(n_c),
                                Some(s1_c),
                                Some(s2_c),
                                Some(s3_c),
                                Some(rec),
                                Some(s_rec),
                            ) = (
                                conv_state[cur_c].view().gpu_address(),
                                conv_state[nxt_c].view().gpu_address(),
                                mtp_ws.spec1_gdn_conv[li][slot_i].view().gpu_address(),
                                mtp_ws.spec2_gdn_conv[li][slot_i].view().gpu_address(),
                                mtp_ws.spec3_gdn_conv[li][slot_i].view().gpu_address(),
                                recurrent_state.view().gpu_address(),
                                mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                            )
                            else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP K=3 GDN".to_owned(),
                                ));
                            };
                            let off1w = mtp_ws.gdn_ver1w_offs[li]
                                + slot_i * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES;
                            write_u64(bytes, off1w, p_c);
                            write_u64(bytes, off1w + 8, n_c);
                            write_u64(bytes, off1w + 16, s1_c);
                            write_u64(bytes, off1w + 24, s2_c);
                            write_u64(bytes, off1w + 32, s3_c);
                            write_u64(bytes, off1w + 40, rec);
                            write_u64(bytes, off1w + 48, s_rec);
                            write_u64(bytes, off1w + 56, 0);
                        }
                    }
                    Mixer::Qsa(_) => {
                        for (slot_i, cache) in caches.iter().enumerate() {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                pending_k,
                                block_keys,
                                offset,
                                max_ctx,
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA cache on batched MTP K=3 verify".to_owned(),
                                ));
                            };
                            let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                                k_cache.view().gpu_address(),
                                v_cache.view().gpu_address(),
                                pending_k.view().gpu_address(),
                                block_keys.view().gpu_address(),
                            ) else {
                                return Err(EngineError::InvalidInput(
                                    "missing GPU addresses for batched MTP K=3 QSA".to_owned(),
                                ));
                            };
                            for (tok_j, pos_off) in [
                                (slot_i, *offset),
                                (b + slot_i, *offset + 1),
                                (2 * b + slot_i, *offset + 2),
                                (3 * b + slot_i, *offset + 3),
                            ] {
                                let off = mtp_ws.qsa_ver4_offs[li] + tok_j * QSA_SLOT_DESC_BYTES;
                                write_u64(bytes, off, kc);
                                write_u64(bytes, off + 8, vc);
                                write_u64(bytes, off + 16, pk);
                                write_u64(bytes, off + 24, bk);
                                write_u32(bytes, off + 32, pos_off);
                                write_u32(bytes, off + 36, *max_ctx);
                                write_u32(bytes, off + 40, (pos_off + 1) / r_idx);
                                write_u32(bytes, off + 44, 0);
                            }
                        }
                    }
                }
            }
        }

        // 2. Single Fused GPU Graph: Draft1(B) -> Draft2(B) -> Draft3(B) -> 40-Layer Verify(4B)
        {
            let scratch = &mtp_ws.verify_scratch;
            let a = &scratch.arena;
            let mut h_view = a.view(scratch.h_stream)?;
            let mut h_alt_view = a.view(scratch.h_stream_alt)?;
            let normed_v = a.view(scratch.normed)?;
            let hc_down_v = a.view(scratch.hc_down)?;
            let hc_w_v = a.view(scratch.hc_w)?;
            let hc_up_v = a.view(scratch.hc_up)?;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;
            let moe_accum_v = a.view(scratch.moe_accum_f32)?;
            let inj_a_v = a.view(scratch.inject_a)?;
            let inj_b_v = a.view(scratch.inject_b)?;
            let logits_v = a.view(scratch.logits)?;
            let ple_emb_v = a.view(scratch.ple_emb)?;
            let ple_key_v = a.view(scratch.ple_key)?;
            let ple_val_v = a.view(scratch.ple_val)?;
            let ple_gated_v = a.view(scratch.ple_gated)?;
            let ple_cin_v = a.view(scratch.ple_conv_in)?;

            let lr = tc.hc_lowrank_dim;
            let norm_p = HcNormParams {
                s: s4_u32,
                hc,
                d,
                eps: tc.rms_norm_eps,
            };
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_scale = (tc.head_dim as f32).sqrt().recip();
            let st_v = mtp_ws.slot_table.view();

            let mut batch = self.ctx.begin_concurrent_batch(false)?;
            Self::register_indirect_caches_k3(&mut batch, caches, mtp_ws)?;
            let gather_slots_v = mtp_ws.slot_table.slice(mtp_ws.last_h_gather_off, b * 16)?;
            self.pipes.mtp_gather_bf16_rows_batched(
                &mut batch,
                gather_slots_v,
                mtp_ws.draft_h_in.view(),
                b_u32,
                hc_d,
            )?;
            batch.barrier()?;

            let tok0_v = mtp_ws.verify_ids_buf.slice(0, b * 4)?;
            let draft1_v = mtp_ws.verify_ids_buf.slice(b * 4, b * 4)?;
            let draft2_v = mtp_ws.verify_ids_buf.slice(2 * b * 4, b * 4)?;
            let draft3_v = mtp_ws.verify_ids_buf.slice(3 * b * 4, b * 4)?;
            let dist_seg_bytes = b * (MTP_SPARSE_DIST_M as usize) * 8;
            let sd_bytes = b * std::mem::size_of::<BatchedSampleSlotDesc>();

            // Draft 1: `(last_h, tok0) -> (draft_h1_out, draft1)`
            let d1_slots = mtp_ws
                .slot_table
                .slice(mtp_ws.mtp_draft1_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
            let d1_stoch = if use_stochastic {
                Some((
                    mtp_ws.sample_slot_descs.slice(0, sd_bytes)?,
                    mtp_ws.draft_dist_buf.slice(0, dist_seg_bytes)?,
                    0x11_u32,
                ))
            } else {
                None
            };
            mtp.encode_batched_step_sampled(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                mtp_ws.draft_h_in.view(),
                tok0_v,
                b_u32,
                d1_slots,
                &ws.scratch,
                Some(draft1_v),
                Some(mtp_ws.draft_h1_out.view()),
                d1_stoch,
            )?;
            batch.barrier()?;

            // Draft 2: `(draft_h1_out, draft1) -> (draft_h2_out, draft2)`
            let d2_slots = mtp_ws
                .slot_table
                .slice(mtp_ws.mtp_draft2_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
            let d2_stoch = if use_stochastic {
                Some((
                    mtp_ws.sample_slot_descs.slice(0, sd_bytes)?,
                    mtp_ws
                        .draft_dist_buf
                        .slice(dist_seg_bytes, dist_seg_bytes)?,
                    0x22_u32,
                ))
            } else {
                None
            };
            mtp.encode_batched_step_sampled(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                mtp_ws.draft_h1_out.view(),
                draft1_v,
                b_u32,
                d2_slots,
                &ws.scratch,
                Some(draft2_v),
                Some(mtp_ws.draft_h2_out.view()),
                d2_stoch,
            )?;
            batch.barrier()?;

            // Draft 3: `(draft_h2_out, draft2) -> draft3`
            let d3_slots = mtp_ws
                .slot_table
                .slice(mtp_ws.mtp_draft3_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
            let d3_stoch = if use_stochastic {
                Some((
                    mtp_ws.sample_slot_descs.slice(0, sd_bytes)?,
                    mtp_ws
                        .draft_dist_buf
                        .slice(2 * dist_seg_bytes, dist_seg_bytes)?,
                    0x2B_u32,
                ))
            } else {
                None
            };
            mtp.encode_batched_step_sampled(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                mtp_ws.draft_h2_out.view(),
                draft2_v,
                b_u32,
                d3_slots,
                &ws.scratch,
                Some(draft3_v),
                None,
                d3_stoch,
            )?;
            batch.barrier()?;

            // 40-Layer Verify (`S = 4 * B`)
            self.pipes.embedding_tile(
                &mut batch,
                mtp_ws.verify_ids_buf.view(),
                self.embed.w_q.view(),
                self.embed.scales.view(),
                self.embed.biases.view(),
                h_view,
                EmbedParams {
                    s: s4_u32,
                    d,
                    hc,
                    bits: self.embed.bits,
                    g: self.embed.group_size,
                },
            )?;
            batch.barrier()?;

            let mut pending_inj = inj_a_v;
            let mut has_pending = false;
            let mut pending_is_f32 = false;

            for (li, layer) in self.layers.iter().enumerate() {
                if let Some(ple) = &layer.ple {
                    if has_pending {
                        let mix_p = HcMixParams {
                            s: s4_u32,
                            hc,
                            d,
                            lowrank: lr,
                            down_dim: lr + hc,
                            emit_inject: 0,
                        };
                        if pending_is_f32 {
                            self.pipes.hc_inject_add_f32(
                                &mut batch,
                                h_view,
                                moe_accum_v,
                                pending_inj,
                                mix_p,
                            )?;
                        } else {
                            self.pipes.hc_inject_add(
                                &mut batch,
                                h_view,
                                block_out_v,
                                pending_inj,
                                mix_p,
                            )?;
                        }
                        batch.barrier()?;
                        has_pending = false;
                        pending_is_f32 = false;
                    }
                    let ple_hash_p = PleHashParams {
                        s: b_u32,
                        ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                        heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                        num_heads: ple.num_heads,
                        head_dim: ple.head_dim,
                        bits: ple.bits,
                        group_size: ple.group_size,
                        _pad0: 0,
                        eos_token_id: i64::from(self.eos_token_id),
                        weight_scale: 1.0,
                        _pad1: 0,
                    };
                    let ple_offs = [
                        mtp_ws.ple_ver0_offs[li],
                        mtp_ws.ple_ver1_offs[li],
                        mtp_ws.ple_ver2_offs[li],
                        mtp_ws.ple_ver3_offs[li],
                    ];
                    match ple.table.active_ref() {
                        PleTableRef::Resident(ResidentPleBuffers {
                            mults,
                            head_sizes,
                            head_row_offs,
                            table_w,
                            table_s,
                            table_b,
                            ..
                        }) => {
                            for (seg, &poff) in ple_offs.iter().enumerate() {
                                let pv = st_v.subslice(poff, b * PLE_SLOT_DESC_BYTES)?;
                                self.pipes.ple_hash_lookup_batched(
                                    &mut batch,
                                    pv,
                                    mtp_ws.verify_ids_buf.slice(seg * b * 4, b * 4)?,
                                    mults.view(),
                                    head_sizes.view(),
                                    head_row_offs.view(),
                                    table_w.view(),
                                    table_s.view(),
                                    table_b.view(),
                                    ple_emb_v.subslice(seg * b * d_bytes, b * d_bytes)?,
                                    ple_hash_p,
                                )?;
                                batch.barrier()?;
                            }
                        }
                        PleTableRef::Disk(disk) => {
                            let d_elems = d as usize;
                            disk.encode_lookup_segments(
                                &*self.ctx,
                                &mut batch,
                                &self.pipes,
                                4 * b,
                                i64::from(self.eos_token_id),
                                ple_emb_v,
                                true,
                                |dp, out, eos| {
                                    for (slot_i, cache) in caches.iter_mut().enumerate() {
                                        let LayerCache::DeltaNet {
                                            ple_ngram_tail: Some(ple_nt),
                                            ple_active,
                                            ..
                                        } = &mut cache.layers[li]
                                        else {
                                            return Err(EngineError::InvalidInput(
                                                "missing PLE cache on batched MTP-K3 verify"
                                                    .to_owned(),
                                            ));
                                        };
                                        let cur_p = *ple_active;
                                        let [p0, p1] = ple_nt;
                                        let (nt_cur, nt_nxt) =
                                            if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                        dp.lookup_one_slot_into(
                                            nt_cur,
                                            nt_nxt,
                                            mtp_ws.verify_ids_buf.slice(slot_i * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[slot_i * d_elems..(slot_i + 1) * d_elems],
                                        )?;
                                        dp.lookup_one_slot_into(
                                            nt_nxt,
                                            &mut mtp_ws.spec1_ple_tail[li][slot_i],
                                            mtp_ws.verify_ids_buf.slice((b + slot_i) * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[(b + slot_i) * d_elems
                                                ..(b + slot_i + 1) * d_elems],
                                        )?;
                                        dp.lookup_one_slot_into(
                                            &mtp_ws.spec1_ple_tail[li][slot_i],
                                            &mut mtp_ws.spec2_ple_tail[li][slot_i],
                                            mtp_ws.verify_ids_buf.slice((2 * b + slot_i) * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[(2 * b + slot_i) * d_elems
                                                ..(2 * b + slot_i + 1) * d_elems],
                                        )?;
                                        dp.lookup_one_slot_into(
                                            &mtp_ws.spec2_ple_tail[li][slot_i],
                                            &mut mtp_ws.spec3_ple_tail[li][slot_i],
                                            mtp_ws.verify_ids_buf.slice((3 * b + slot_i) * 4, 4)?,
                                            1,
                                            eos,
                                            &mut out[(3 * b + slot_i) * d_elems
                                                ..(3 * b + slot_i + 1) * d_elems],
                                        )?;
                                    }
                                    Ok(())
                                },
                            )?;
                            batch.barrier()?;
                        }
                    }
                    self.pipes.qmv_or_qmm(
                        &mut batch,
                        ple_emb_v,
                        ple.key_proj.as_view(),
                        ple_key_v,
                        s4_u32,
                    )?;
                    self.pipes.qmv_or_qmm(
                        &mut batch,
                        ple_emb_v,
                        ple.value_proj.as_view(),
                        ple_val_v,
                        s4_u32,
                    )?;
                    batch.barrier()?;
                    let ple_gate_p4 = PleGateParams {
                        s: s4_u32,
                        hc,
                        d,
                        conv_k: tc.ple_conv_kernel_size,
                        dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                        eps: tc.rms_norm_eps,
                    };
                    self.pipes.ple_gate_norm(
                        &mut batch,
                        ple_key_v,
                        ple_val_v,
                        h_view,
                        ple.norm_key.view(),
                        ple.norm_query.view(),
                        ple.norm_conv.view(),
                        ple_gated_v,
                        ple_cin_v,
                        ple_gate_p4,
                    )?;
                    batch.barrier()?;
                    let ple_gate_p1 = PleGateParams {
                        s: b_u32,
                        ..ple_gate_p4
                    };
                    for (seg, &poff) in ple_offs.iter().enumerate() {
                        let pv = st_v.subslice(poff, b * PLE_SLOT_DESC_BYTES)?;
                        self.pipes.ple_short_conv_add_batched(
                            &mut batch,
                            ple_cin_v.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                            ple_gated_v.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                            pv,
                            ple.conv_w.view(),
                            h_view.subslice(seg * b * hc_d_bytes, b * hc_d_bytes)?,
                            ple_gate_p1,
                        )?;
                        batch.barrier()?;
                    }
                }

                let next_inj = if pending_inj == inj_a_v {
                    inj_b_v
                } else {
                    inj_a_v
                };
                let next_h = encode_hc_block(
                    &mut batch,
                    &self.pipes,
                    &layer.attn_hc,
                    h_view,
                    h_alt_view,
                    if has_pending {
                        Some(if pending_is_f32 {
                            PendingInject::F32(moe_accum_v, pending_inj)
                        } else {
                            PendingInject::Bf16(block_out_v, pending_inj)
                        })
                    } else {
                        None
                    },
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    next_inj,
                    norm_p,
                    lr,
                )?;
                if next_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                pending_inj = next_inj;

                match &layer.mixer {
                    Mixer::Gdn(gdn) => {
                        gdn.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s4_u32)?;
                        batch.barrier()?;
                        let gdn_p = GdnParams {
                            s: b_u32,
                            hk: tc.linear_num_key_heads,
                            hv: tc.linear_num_value_heads,
                            d: tc.linear_key_head_dim,
                            conv_k: tc.linear_conv_kernel_dim,
                            in_stride: gdn.in_proj.out_dim(),
                            z_off: gdn.splits[0],
                            b_off: gdn.splits[1],
                            a_off: gdn.splits[2],
                            use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                            eps: tc.rms_norm_eps,
                        };
                        let ver1w_v = st_v.subslice(
                            mtp_ws.gdn_ver1w_offs[li],
                            b * GDN_VERIFY_1WRITE_SLOT_DESC_BYTES,
                        )?;
                        let replay_v = mtp_ws.replay_gdn_qkvgb[li]
                            .as_ref()
                            .ok_or_else(|| {
                                EngineError::InvalidInput(
                                    "missing K=3 GDN replay buffer".to_owned(),
                                )
                            })?
                            .view();
                        self.pipes.gdn_fused_verify_1write_batched(
                            &mut batch,
                            in_proj_v,
                            ver1w_v,
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            attn_gated_v,
                            replay_v,
                            gdn_p,
                            4,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        batch.barrier()?;
                        gdn.encode_out_proj(
                            &self.pipes,
                            &mut batch,
                            attn_gated_v,
                            block_out_v,
                            s4_u32,
                        )?;
                        batch.barrier()?;
                    }
                    Mixer::Qsa(qsa) => {
                        qsa.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, s4_u32)?;
                        batch.barrier()?;
                        let qsa_slots_v =
                            st_v.subslice(mtp_ws.qsa_ver4_offs[li], 4 * b * QSA_SLOT_DESC_BYTES)?;
                        let qsa_p = QsaParams {
                            s: s4_u32,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: 0,
                            max_ctx: 0,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        self.pipes.qsa_qk_rope_kv_batched(
                            &mut batch,
                            in_proj_v,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v,
                            qsa_slots_v,
                            qsa_p,
                        )?;
                        batch.barrier()?;
                        self.pipes.qsa_dense_sdpa_gated_batched(
                            &mut batch,
                            q_v,
                            in_proj_v,
                            qsa_slots_v,
                            attn_gated_v,
                            qsa_p,
                        )?;
                        batch.barrier()?;
                        qsa.encode_o_proj(
                            &self.pipes,
                            &mut batch,
                            attn_gated_v,
                            block_out_v,
                            s4_u32,
                        )?;
                        batch.barrier()?;
                    }
                }

                let next_inj_mlp = if pending_inj == inj_a_v {
                    inj_b_v
                } else {
                    inj_a_v
                };
                let next_h = encode_hc_block(
                    &mut batch,
                    &self.pipes,
                    &layer.mlp_hc,
                    h_view,
                    h_alt_view,
                    Some(PendingInject::Bf16(block_out_v, pending_inj)),
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    next_inj_mlp,
                    norm_p,
                    lr,
                )?;
                if next_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                pending_inj = next_inj_mlp;
                has_pending = true;
                pending_is_f32 =
                    encode_moe_block(&mut batch, &self.pipes, tc, &layer.mlp, scratch, s4_u32)?;
            }

            let final_h = encode_hc_block(
                &mut batch,
                &self.pipes,
                &self.final_hc,
                h_view,
                h_alt_view,
                Some(if pending_is_f32 {
                    PendingInject::F32(moe_accum_v, pending_inj)
                } else {
                    PendingInject::Bf16(block_out_v, pending_inj)
                }),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                inj_a_v,
                norm_p,
                lr,
            )?;
            if final_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            self.pipes.copy_bf16_slice(
                &mut batch,
                h_view,
                mtp_ws.verify_h_out.view(),
                0,
                0,
                s4_u32 * hc_d,
            )?;
            self.lm_head
                .encode_matmul(&self.pipes, &mut batch, mixed_v, logits_v, s4_u32)?;
            batch.barrier()?;
            if use_stochastic {
                let row_bytes = (self.active_vocab() as usize) * 2;
                let sd_v = mtp_ws.sample_slot_descs.slice(0, sd_bytes)?;
                let dist0_v = mtp_ws.draft_dist_buf.slice(0, dist_seg_bytes)?;
                let dist1_v = mtp_ws
                    .draft_dist_buf
                    .slice(dist_seg_bytes, dist_seg_bytes)?;
                let dist2_v = mtp_ws
                    .draft_dist_buf
                    .slice(2 * dist_seg_bytes, dist_seg_bytes)?;
                for (seg, draft_v, dist_v, salt, mode) in [
                    (0_usize, draft1_v, dist0_v, 0x33_u32, 1_u32),
                    (1_usize, draft2_v, dist1_v, 0x44_u32, 1_u32),
                    (2_usize, draft3_v, dist2_v, 0x4B_u32, 1_u32),
                    (3_usize, draft3_v, dist2_v, 0x55_u32, 2_u32),
                ] {
                    self.pipes.mtp_verify_sample_batched(
                        &mut batch,
                        logits_v.subslice(seg * b * row_bytes, b * row_bytes)?,
                        sd_v,
                        self.vocab_c2o(),
                        draft_v,
                        dist_v,
                        mtp_ws.verify_out_buf.slice(seg * b * 4, b * 4)?,
                        mtp_ws.verify_accepted_buf.slice(seg * b * 4, b * 4)?,
                        BatchedMtpSampleParams {
                            b: b_u32,
                            v: self.active_vocab(),
                            use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                            sparse_m: MTP_SPARSE_DIST_M,
                            stage_salt: salt,
                            mode,
                        },
                    )?;
                }
            } else {
                self.pipes.argmax_bf16_mapped(
                    &mut batch,
                    logits_v,
                    mtp_ws.verify_out_buf.view(),
                    self.vocab_c2o(),
                    s4_u32,
                    self.active_vocab(),
                )?;
            }
            batch.barrier()?;
            batch.commit_and_wait()?;
        }

        if let Some(p) = prev_prime.take() {
            p.wait()?;
        }
        for cache in caches.iter_mut() {
            if let Some(LayerCache::Qsa { offset, .. }) = cache.mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        // 3. 4-Way O(1) Pointer-Swap Commit + Sparse Reject Replay + Fixed-Shape Prime1/2/3
        let mut outcomes = Vec::with_capacity(b);
        let mut prime1_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut prime2_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut prime3_slots: Vec<(usize, i32)> = Vec::with_capacity(b);
        let mut last_h_src_rows: Vec<u32> = Vec::with_capacity(b);
        let mut gdn_replay_steps: Vec<u32> = vec![0_u32; b];

        for slot_i in 0..b {
            let pred0 = mtp_ws.verify_out_buf.read_scalar::<u32>(slot_i)?;
            let pred1 = mtp_ws.verify_out_buf.read_scalar::<u32>(b + slot_i)?;
            let pred2 = mtp_ws.verify_out_buf.read_scalar::<u32>(2 * b + slot_i)?;
            let pred3 = mtp_ws.verify_out_buf.read_scalar::<u32>(3 * b + slot_i)?;
            let draft1 = mtp_ws.verify_ids_buf.read_scalar::<u32>(b + slot_i)?;
            let draft2 = mtp_ws.verify_ids_buf.read_scalar::<u32>(2 * b + slot_i)?;
            let draft3 = mtp_ws.verify_ids_buf.read_scalar::<u32>(3 * b + slot_i)?;

            let acc1_gpu = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(slot_i)? != 0
            } else {
                draft1 == pred0
            };
            let acc2_gpu = if use_stochastic {
                mtp_ws.verify_accepted_buf.read_scalar::<u32>(b + slot_i)? != 0
            } else {
                draft2 == pred1
            };
            let acc3_gpu = if use_stochastic {
                mtp_ws
                    .verify_accepted_buf
                    .read_scalar::<u32>(2 * b + slot_i)?
                    != 0
            } else {
                draft3 == pred2
            };
            let acc1 = acc1_gpu && max_accept[slot_i] >= 2 && !eos_ids.contains(&pred0);
            let acc2 = acc1 && acc2_gpu && max_accept[slot_i] >= 3 && !eos_ids.contains(&pred1);
            let acc3 = acc2 && acc3_gpu && max_accept[slot_i] >= 4 && !eos_ids.contains(&pred2);

            let accept_level: u32 = if acc3 {
                3
            } else if acc2 {
                2
            } else if acc1 {
                1
            } else {
                0
            };
            for (li, layer) in self.layers.iter().enumerate() {
                match &mut caches[slot_i].layers[li] {
                    LayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        ple_ngram_tail,
                        ple_conv_state,
                        ple_active,
                    } => {
                        let nxt_c = 1 - *conv_active;
                        match accept_level {
                            3 => std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec3_gdn_conv[li][slot_i],
                            ),
                            2 => std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec2_gdn_conv[li][slot_i],
                            ),
                            1 => std::mem::swap(
                                &mut conv_state[nxt_c],
                                &mut mtp_ws.spec1_gdn_conv[li][slot_i],
                            ),
                            _ => {}
                        }
                        *conv_active = nxt_c;
                        // Unconditional 1-write swap: `acc3` commits `S_{t+4}` directly;
                        // `acc2`/`acc1`/`acc0` place untouched `S_t` in `spec_gdn_rec` for Prime
                        // replay of 3/2/1 steps into `recurrent_state`!
                        std::mem::swap(recurrent_state, &mut mtp_ws.spec_gdn_rec[li][slot_i]);
                        if layer.ple.is_some()
                            && let (Some(ple_nt), Some(ple_cs)) =
                                (ple_ngram_tail.as_mut(), ple_conv_state.as_mut())
                        {
                            let nxt_p = 1 - *ple_active;
                            match accept_level {
                                3 => {
                                    std::mem::swap(
                                        &mut ple_nt[nxt_p],
                                        &mut mtp_ws.spec3_ple_tail[li][slot_i],
                                    );
                                    std::mem::swap(
                                        &mut ple_cs[nxt_p],
                                        &mut mtp_ws.spec3_ple_conv[li][slot_i],
                                    );
                                }
                                2 => {
                                    std::mem::swap(
                                        &mut ple_nt[nxt_p],
                                        &mut mtp_ws.spec2_ple_tail[li][slot_i],
                                    );
                                    std::mem::swap(
                                        &mut ple_cs[nxt_p],
                                        &mut mtp_ws.spec2_ple_conv[li][slot_i],
                                    );
                                }
                                1 => {
                                    std::mem::swap(
                                        &mut ple_nt[nxt_p],
                                        &mut mtp_ws.spec1_ple_tail[li][slot_i],
                                    );
                                    std::mem::swap(
                                        &mut ple_cs[nxt_p],
                                        &mut mtp_ws.spec1_ple_conv[li][slot_i],
                                    );
                                }
                                _ => {}
                            }
                            *ple_active = nxt_p;
                        }
                    }
                    LayerCache::Qsa { offset, .. }
                    | LayerCache::QsaFrozenQ8 { offset, .. }
                    | LayerCache::QsaPaged { offset, .. }
                    | LayerCache::QsaPagedQ4 { offset, .. } => {
                        *offset += accept_level + 1;
                    }
                }
            }
            caches[slot_i].processed_tokens += accept_level + 1;
            match accept_level {
                3 => {
                    gdn_replay_steps[slot_i] = 0;
                    prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                    prime2_slots.push((slot_i, i32::try_from(draft2).unwrap_or(0)));
                    prime3_slots.push((slot_i, i32::try_from(draft3).unwrap_or(0)));
                    last_h_src_rows.push(u32::try_from(3 * b + slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [draft1, draft2, draft3, pred3],
                        count: 4,
                        drafted: 3,
                        accepted_drafts: 3,
                    });
                }
                2 => {
                    gdn_replay_steps[slot_i] = 3;
                    prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                    prime2_slots.push((slot_i, i32::try_from(draft2).unwrap_or(0)));
                    last_h_src_rows.push(u32::try_from(2 * b + slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [draft1, draft2, pred2, 0],
                        count: 3,
                        drafted: 3,
                        accepted_drafts: 2,
                    });
                }
                1 => {
                    gdn_replay_steps[slot_i] = 2;
                    prime1_slots.push((slot_i, i32::try_from(draft1).unwrap_or(0)));
                    last_h_src_rows.push(u32::try_from(b + slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [draft1, pred1, 0, 0],
                        count: 2,
                        drafted: 3,
                        accepted_drafts: 1,
                    });
                }
                _ => {
                    gdn_replay_steps[slot_i] = 1;
                    last_h_src_rows.push(u32::try_from(slot_i).unwrap_or(0));
                    outcomes.push(BatchedMtpSlotOutcome {
                        emitted: [pred0, 0, 0, 0],
                        count: 1,
                        drafted: 3,
                        accepted_drafts: 0,
                    });
                }
            }
        }

        let has_p1 = !prime1_slots.is_empty();
        let has_p2 = !prime2_slots.is_empty();
        let has_p3 = !prime3_slots.is_empty();
        if has_p1 {
            let mut prime_ids = vec![0_i32; 3 * b];
            let mut is_p1 = vec![false; b];
            let mut is_p2 = vec![false; b];
            let mut is_p3 = vec![false; b];
            for &(slot_i, id) in &prime1_slots {
                prime_ids[slot_i] = id;
                is_p1[slot_i] = true;
            }
            for &(slot_i, id) in &prime2_slots {
                prime_ids[b + slot_i] = id;
                is_p2[slot_i] = true;
            }
            for &(slot_i, id) in &prime3_slots {
                prime_ids[2 * b + slot_i] = id;
                is_p3[slot_i] = true;
            }
            mtp_ws.prime_ids_buf.write_slice(&prime_ids)?;
            let LayerCache::Qsa {
                k_cache: dk,
                v_cache: dv,
                pending_k: dpk,
                block_keys: dbk,
                max_ctx: dmax,
                ..
            } = &mtp_ws.dummy_mtp_qsa
            else {
                return Err(EngineError::InvalidInput(
                    "invalid dummy_mtp_qsa cache".to_owned(),
                ));
            };
            let (Some(dk_a), Some(dv_a), Some(dpk_a), Some(dbk_a)) = (
                dk.view().gpu_address(),
                dv.view().gpu_address(),
                dpk.view().gpu_address(),
                dbk.view().gpu_address(),
            ) else {
                return Err(EngineError::InvalidInput(
                    "missing dummy_mtp_qsa GPU addresses".to_owned(),
                ));
            };
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for slot_i in 0..b {
                let offs = [
                    (
                        mtp_ws.mtp_prime1_qsa_off + slot_i * QSA_SLOT_DESC_BYTES,
                        is_p1[slot_i],
                        0_u32,
                    ),
                    (
                        mtp_ws.mtp_prime2_qsa_off + slot_i * QSA_SLOT_DESC_BYTES,
                        is_p2[slot_i],
                        1_u32,
                    ),
                    (
                        mtp_ws.mtp_prime3_qsa_off + slot_i * QSA_SLOT_DESC_BYTES,
                        is_p3[slot_i],
                        2_u32,
                    ),
                ];
                if is_p1[slot_i] {
                    let Some(LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        offset,
                        max_ctx,
                    }) = caches[slot_i].mtp_layer.as_ref()
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing mtp_layer QSA cache on K=3 prime".to_owned(),
                        ));
                    };
                    let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                        k_cache.view().gpu_address(),
                        v_cache.view().gpu_address(),
                        pending_k.view().gpu_address(),
                        block_keys.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses on K=3 prime".to_owned(),
                        ));
                    };
                    for (off, active, delta) in offs {
                        if active {
                            let pos = *offset + delta;
                            write_u64(bytes, off, kc);
                            write_u64(bytes, off + 8, vc);
                            write_u64(bytes, off + 16, pk);
                            write_u64(bytes, off + 24, bk);
                            write_u32(bytes, off + 32, pos);
                            write_u32(bytes, off + 36, *max_ctx);
                            write_u32(bytes, off + 40, (pos + 1) / r_idx);
                            write_u32(bytes, off + 44, 0);
                        } else {
                            write_u64(bytes, off, dk_a);
                            write_u64(bytes, off + 8, dv_a);
                            write_u64(bytes, off + 16, dpk_a);
                            write_u64(bytes, off + 24, dbk_a);
                            write_u32(bytes, off + 32, 0);
                            write_u32(bytes, off + 36, *dmax);
                            write_u32(bytes, off + 40, 0);
                            write_u32(bytes, off + 44, 0);
                        }
                    }
                } else {
                    for (off, _, _) in offs {
                        write_u64(bytes, off, dk_a);
                        write_u64(bytes, off + 8, dv_a);
                        write_u64(bytes, off + 16, dpk_a);
                        write_u64(bytes, off + 24, dbk_a);
                        write_u32(bytes, off + 32, 0);
                        write_u32(bytes, off + 36, *dmax);
                        write_u32(bytes, off + 40, 0);
                        write_u32(bytes, off + 44, 0);
                    }
                }
            }
        }
        mtp_ws.replay_steps_buf.write_slice(&gdn_replay_steps)?;
        {
            let bytes = mtp_ws.prime_slot_table.as_mut_bytes()?;
            for (li, layer) in self.layers.iter().enumerate() {
                if !matches!(layer.mixer, Mixer::Gdn(_)) {
                    continue;
                }
                for (slot_i, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "mismatched GDN cache on K=3 replay".to_owned(),
                        ));
                    };
                    let (Some(src_rec), Some(dst_rec)) = (
                        mtp_ws.spec_gdn_rec[li][slot_i].view().gpu_address(),
                        recurrent_state.view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for K=3 GDN replay".to_owned(),
                        ));
                    };
                    let off = mtp_ws.gdn_replay_offs[li] + slot_i * GDN_VERIFY2_SLOT_DESC_BYTES;
                    write_u64(bytes, off, src_rec);
                    write_u64(bytes, off + 8, dst_rec);
                }
            }
            for (slot_i, cache) in caches.iter().enumerate() {
                let Some(lh_addr) = cache.last_h.as_ref().and_then(|b| b.view().gpu_address())
                else {
                    return Err(EngineError::InvalidInput(
                        "missing GPU address for batched MTP K=3 last_h scatter".to_owned(),
                    ));
                };
                let sc_off = mtp_ws.last_h_scatter_off + slot_i * 16;
                write_u64(bytes, sc_off, lh_addr);
                write_u32(bytes, sc_off + 8, last_h_src_rows[slot_i]);
                write_u32(bytes, sc_off + 12, 0);
            }
        }

        let new_pending = {
            let mut batch = self.ctx.begin_concurrent_batch(false)?;
            Self::register_indirect_mtp_qsa_k3(&mut batch, caches, mtp_ws)?;
            let scatter_slots_v = mtp_ws
                .prime_slot_table
                .slice(mtp_ws.last_h_scatter_off, b * 16)?;
            self.pipes.mtp_scatter_bf16_rows_batched(
                &mut batch,
                mtp_ws.verify_h_out.view(),
                scatter_slots_v,
                b_u32,
                hc_d,
            )?;
            let gdn_replay_p = GdnParams {
                s: b_u32,
                hk: tc.linear_num_key_heads,
                hv: tc.linear_num_value_heads,
                d: tc.linear_key_head_dim,
                conv_k: tc.linear_conv_kernel_dim,
                in_stride: 0,
                z_off: 0,
                b_off: 0,
                a_off: 0,
                use_sigmoid: 0,
                eps: tc.rms_norm_eps,
            };
            for (li, layer) in self.layers.iter().enumerate() {
                if !matches!(layer.mixer, Mixer::Gdn(_)) {
                    continue;
                }
                let rep_slots = mtp_ws
                    .prime_slot_table
                    .slice(mtp_ws.gdn_replay_offs[li], b * GDN_VERIFY2_SLOT_DESC_BYTES)?;
                let rep_in = mtp_ws.replay_gdn_qkvgb[li]
                    .as_ref()
                    .ok_or_else(|| {
                        EngineError::InvalidInput("missing K=3 GDN replay buffer".to_owned())
                    })?
                    .view();
                self.pipes.gdn_reject_replay_batched(
                    &mut batch,
                    rep_in,
                    rep_slots,
                    mtp_ws.replay_steps_buf.view(),
                    gdn_replay_p,
                    self.gdn_state_dtype.storage_mode(),
                )?;
            }
            if has_p1 {
                let p1_slots = mtp_ws
                    .prime_slot_table
                    .slice(mtp_ws.mtp_prime1_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                mtp.encode_batched_step(
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    mtp_ws.verify_h_out.slice(0, b * hc_d_bytes)?,
                    mtp_ws.prime_ids_buf.slice(0, b * 4)?,
                    b_u32,
                    p1_slots,
                    &ws.scratch,
                    None,
                    None,
                )?;
                if has_p2 {
                    batch.barrier()?;
                    let p2_slots = mtp_ws
                        .prime_slot_table
                        .slice(mtp_ws.mtp_prime2_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                    mtp.encode_batched_step(
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        mtp_ws.verify_h_out.slice(b * hc_d_bytes, b * hc_d_bytes)?,
                        mtp_ws.prime_ids_buf.slice(b * 4, b * 4)?,
                        b_u32,
                        p2_slots,
                        &ws.scratch,
                        None,
                        None,
                    )?;
                    if has_p3 {
                        batch.barrier()?;
                        let p3_slots = mtp_ws
                            .prime_slot_table
                            .slice(mtp_ws.mtp_prime3_qsa_off, b * QSA_SLOT_DESC_BYTES)?;
                        mtp.encode_batched_step(
                            &mut batch,
                            &self.pipes,
                            tc,
                            &self.embed,
                            mtp_ws
                                .verify_h_out
                                .slice(2 * b * hc_d_bytes, b * hc_d_bytes)?,
                            mtp_ws.prime_ids_buf.slice(2 * b * 4, b * 4)?,
                            b_u32,
                            p3_slots,
                            &ws.scratch,
                            None,
                            None,
                        )?;
                    }
                }
            }
            if async_prime {
                Some(batch.commit_async())
            } else {
                batch.commit_and_wait()?;
                None
            }
        };
        ws.pending_prime = new_pending;
        for &(slot_i, _) in &prime1_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }
        for &(slot_i, _) in &prime2_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }
        for &(slot_i, _) in &prime3_slots {
            if let Some(LayerCache::Qsa { offset, .. }) = caches[slot_i].mtp_layer.as_mut() {
                *offset += 1;
            }
        }

        Ok(outcomes)
    }

    /// True **Packed Multi-Prompt Batch Prefill**: processes `B` independent fresh prompts
    /// (`caches[i].processed_tokens == 0`) in ONE packed forward pass (`S = sum(len_i)`),
    /// amortizing all 40 layers of weight reads across the entire burst while keeping each
    /// prompt's PLE / GDN / QSA / MTP cache states 100% isolated and bit-exact!
    ///
    /// Returns the greedy first generated token for each prompt, and populates `cache.last_h` +
    /// `cache.mtp_layer` when the model has an embedded MTP head so every session immediately
    /// enters Batched MTP (`K = 1` or `K = 2`) on its very first decode step!
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn prefill_batched_greedy(
        &self,
        prompts: &[&[i32]],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<u32>> {
        self.prefill_batched_sampled(prompts, caches, None, ws)
    }

    /// Packed multi-prompt batch prefill with full per-slot greedy or stochastic sampling
    /// (`clade:RFC-131` M0).
    ///
    /// Runs ONE 40-layer forward pass across all `prompts` concatenated along the sequence axis
    /// (amortizing weight reads across the entire burst), reuses `ws.prefill_scratch` across
    /// bursts (zero per-burst arena churn), samples each prompt's first token via `slots` (or
    /// greedy argmax when `slots` is `None`), and primes each slot's MTP QSA cache when MTP is
    /// active.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on empty/mismatched prompts or propagates GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn prefill_batched_sampled(
        &self,
        prompts: &[&[i32]],
        caches: &mut [&mut ModelCache<B>],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<u32>> {
        let b = prompts.len();
        if b == 0 || caches.len() != b || slots.is_some_and(|sl| sl.len() != b) {
            return Err(EngineError::InvalidInput(format!(
                "prefill_batched_sampled mismatch: prompts={b}, caches={}",
                caches.len()
            )));
        }
        let tc = &self.config.text_config;
        let hc = tc.hc_count;
        let d = tc.hidden_size;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr + hc;
        let hc_d = hc.checked_mul(d).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc_d as usize) * 2;
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;

        let mut offsets: Vec<usize> = Vec::with_capacity(b);
        let mut lens: Vec<u32> = Vec::with_capacity(b);
        let mut flat_ids: Vec<i32> = Vec::new();
        let mut max_ctx_needed = ws.max_ctx;
        for (p, cache) in prompts.iter().zip(caches.iter_mut()) {
            if p.is_empty() {
                return Err(EngineError::InvalidInput(
                    "empty prompt in prefill_batched_sampled".to_owned(),
                ));
            }
            let p_len = u32::try_from(p.len()).map_err(|_| {
                EngineError::InvalidInput("prompt length exceeds u32::MAX".to_owned())
            })?;
            let need = cache
                .processed_tokens
                .saturating_add(p_len)
                .saturating_add(8);
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
            if self.mtp.is_some() && cache.mtp_layer.is_none() {
                cache.mtp_layer = Some(ModelCache::new_qsa_layer(&*self.ctx, tc, cache.max_ctx)?);
            }
            offsets.push(flat_ids.len());
            lens.push(p_len);
            flat_ids.extend_from_slice(p);
        }

        let total_s = u32::try_from(flat_ids.len()).map_err(|_| {
            EngineError::InvalidInput("packed prefill token count exceeds u32::MAX".to_owned())
        })?;
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;

        let need_scratch_realloc = match &ws.prefill_scratch {
            Some((cap_s, cap_ctx, _)) => total_s > *cap_s || max_ctx_needed > *cap_ctx,
            None => true,
        };
        if need_scratch_realloc {
            let cap_s = total_s.next_power_of_two().max(512);
            let cap_ctx = max_ctx_needed.next_power_of_two().clamp(4096, 131_072);
            let sc = Scratch::with_max_ctx_and_vocab(
                &*self.ctx,
                tc,
                cap_s,
                cap_ctx,
                self.active_vocab(),
            )?;
            ws.prefill_scratch = Some((cap_s, cap_ctx, sc));
        }
        let ids_need = flat_ids.len();
        if ws
            .prefill_ids_buf
            .as_ref()
            .is_none_or(|(cap, _)| ids_need > *cap)
        {
            let cap_ids = ids_need.next_power_of_two().max(512);
            let buf = self.ctx.alloc_buffer(cap_ids * 4, Placement::Host)?;
            ws.prefill_ids_buf = Some((cap_ids, buf));
        }
        let h_save_bytes = (total_s as usize) * hc_d_bytes;
        if self.mtp.is_some()
            && ws
                .prefill_h_save
                .as_ref()
                .is_none_or(|(cap, _)| h_save_bytes > *cap)
        {
            let cap_bytes = h_save_bytes.next_power_of_two().max(512 * hc_d_bytes);
            let buf = self.ctx.alloc_buffer(cap_bytes, Placement::Device)?;
            ws.prefill_h_save = Some((cap_bytes, buf));
        }
        if self.mtp.is_some()
            && ws
                .prefill_mtp_ids_buf
                .as_ref()
                .is_none_or(|(cap, _)| ids_need > *cap)
        {
            let cap_ids = ids_need.next_power_of_two().max(512);
            let buf = self.ctx.alloc_buffer(cap_ids * 4, Placement::Host)?;
            ws.prefill_mtp_ids_buf = Some((cap_ids, buf));
        }

        let use_varlen_gdn = self.pipes.has_gdn_varlen_prefill()
            && tc.linear_key_head_dim == 128
            && tc.linear_conv_kernel_dim == 4;
        let gdn_desc_bytes = std::mem::size_of::<GdnVarlenPrefillSlotDesc>();
        let gdn_table_bytes = self.layers.len() * b * gdn_desc_bytes;
        if use_varlen_gdn {
            if ws
                .prefill_gdn_descs
                .as_ref()
                .is_none_or(|(cap, _)| gdn_table_bytes > *cap)
            {
                let cap_bytes = gdn_table_bytes.next_power_of_two().max(4096);
                let buf = self.ctx.alloc_buffer(cap_bytes, Placement::Host)?;
                ws.prefill_gdn_descs = Some((cap_bytes, buf));
            }
            let mut descs = vec![GdnVarlenPrefillSlotDesc::default(); self.layers.len() * b];
            for (li, layer) in self.layers.iter().enumerate() {
                if !matches!(layer.mixer, Mixer::Gdn(_)) {
                    continue;
                }
                for (pi, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "mismatched GDN cache on packed prefill".to_owned(),
                        ));
                    };
                    let cur_c = *conv_active;
                    let nxt_c = 1 - cur_c;
                    let (Some(rec_addr), Some(cin_addr), Some(cout_addr)) = (
                        recurrent_state.view().gpu_address(),
                        conv_state[cur_c].view().gpu_address(),
                        conv_state[nxt_c].view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for varlen GDN prefill".to_owned(),
                        ));
                    };
                    descs[li * b + pi] = GdnVarlenPrefillSlotDesc {
                        rec_state: rec_addr,
                        conv_in: cin_addr,
                        conv_out: cout_addr,
                        tok_off: u32::try_from(offsets[pi]).unwrap_or(0),
                        tok_len: lens[pi],
                        zero_init: u32::from(cache.processed_tokens == 0 || cache.gdn_state_dirty),
                        _pad: 0,
                    };
                }
            }
            if let Some((_, ref mut gdn_descs_buf)) = ws.prefill_gdn_descs {
                gdn_descs_buf.write_slice(&descs)?;
            }
        } else {
            for cache in caches.iter_mut() {
                cache.flush_dirty_gdn(&self.ctx)?;
            }
        }

        let use_batched_stochastic_sample = slots.is_some_and(|sl| {
            sl.iter().any(|s| !s.sampling.is_greedy())
                && sl.iter().all(|s| {
                    s.grammar_mask.is_none()
                        && !(s.sampling.has_penalties()
                            && s.penalty_bufs.as_ref().is_some_and(|(_, _, n)| *n > 0))
                })
        });
        if use_batched_stochastic_sample && let Some(sl) = slots {
            if ws
                .prefill_sample_descs
                .as_ref()
                .is_none_or(|(cap, _)| b > *cap)
            {
                let cap_slots = b.next_power_of_two().max(32);
                let buf = self.ctx.alloc_buffer(
                    cap_slots * std::mem::size_of::<BatchedSampleSlotDesc>(),
                    Placement::Host,
                )?;
                ws.prefill_sample_descs = Some((cap_slots, buf));
            }
            let sample_descs: Vec<BatchedSampleSlotDesc> = sl
                .iter()
                .map(|s| BatchedSampleSlotDesc {
                    inv_temp: if s.sampling.is_greedy() {
                        0.0
                    } else {
                        1.0 / s.sampling.temperature
                    },
                    top_p: s.sampling.top_p,
                    min_p: s.sampling.min_p,
                    top_k: s.sampling.top_k,
                    rng_seed: s.step_seed,
                    ..BatchedSampleSlotDesc::default()
                })
                .collect();
            if let Some((_, ref mut sbuf)) = ws.prefill_sample_descs {
                sbuf.write_slice(&sample_descs)?;
            }
        }

        if let Some((_, ref mut ids_buf)) = ws.prefill_ids_buf {
            ids_buf.write_slice(&flat_ids)?;
        }
        if self.mtp.is_some()
            && let Some((_, ref mut mtp_ids_buf)) = ws.prefill_mtp_ids_buf
        {
            let mut shifted_ids = Vec::with_capacity(ids_need);
            for p in prompts {
                if p.len() > 1 {
                    shifted_ids.extend_from_slice(&p[1..]);
                }
                shifted_ids.push(0);
            }
            mtp_ids_buf.write_slice(&shifted_ids)?;
        }
        let Some((_, _, ref prefill_scratch)) = ws.prefill_scratch else {
            return Err(EngineError::InvalidInput(
                "missing cached prefill scratch".to_owned(),
            ));
        };
        let Some((_, ref ids_buf)) = ws.prefill_ids_buf else {
            return Err(EngineError::InvalidInput(
                "missing cached prefill ids buffer".to_owned(),
            ));
        };
        let h_save = if self.mtp.is_some() {
            ws.prefill_h_save.as_ref().map(|(_, b)| b)
        } else {
            None
        };
        let mtp_ids_buf = if self.mtp.is_some() {
            ws.prefill_mtp_ids_buf.as_ref().map(|(_, b)| b)
        } else {
            None
        };
        let gdn_descs_buf = if use_varlen_gdn {
            ws.prefill_gdn_descs.as_ref().map(|(_, b)| b)
        } else {
            None
        };
        let sample_descs_buf = if use_batched_stochastic_sample {
            ws.prefill_sample_descs.as_ref().map(|(_, b)| b)
        } else {
            None
        };

        let a = &prefill_scratch.arena;
        let mut h_view = a.view(prefill_scratch.h_stream)?;
        let mut h_alt_view = a.view(prefill_scratch.h_stream_alt)?;
        let normed_v = a.view(prefill_scratch.normed)?;
        let hc_down_v = a.view(prefill_scratch.hc_down)?;
        let hc_w_v = a.view(prefill_scratch.hc_w)?;
        let hc_up_v = a.view(prefill_scratch.hc_up)?;
        let mixed_v = a.view(prefill_scratch.mixed_in)?;
        let block_out_v = a.view(prefill_scratch.block_out)?;
        let moe_accum_v = a.view(prefill_scratch.moe_accum_f32)?;
        let inj_a_v = a.view(prefill_scratch.inject_a)?;
        let inj_b_v = a.view(prefill_scratch.inject_b)?;
        let in_proj_v = a.view(prefill_scratch.in_proj_all)?;
        let q_v = a.view(prefill_scratch.q_buf)?;
        let k_v = a.view(prefill_scratch.k_buf)?;
        let v_v = a.view(prefill_scratch.v_buf)?;
        let g_v = a.view(prefill_scratch.g_buf)?;
        let beta_v = a.view(prefill_scratch.beta_buf)?;
        let gdn_y_v = a.view(prefill_scratch.gdn_y)?;
        let attn_gated_v = a.view(prefill_scratch.attn_gated)?;

        let gdn_qk_row_bytes =
            (tc.linear_num_key_heads as usize) * (tc.linear_key_head_dim as usize) * 2;
        let gdn_v_row_bytes =
            (tc.linear_num_value_heads as usize) * (tc.linear_value_head_dim as usize) * 2;
        let gdn_hv_f32_bytes = (tc.linear_num_value_heads as usize) * 4;
        let qsa_q_row_bytes = (tc.num_attention_heads as usize) * (tc.head_dim as usize) * 2;
        let rotary_dim = tc.rotary_dim();
        let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
        let qsa_scale = (tc.head_dim as f32).sqrt().recip();
        let idx_scale = (tc.indexer_head_dim as f32).sqrt().recip();
        let r_idx = tc.indexer_compress_ratio.max(1);

        let norm_p = HcNormParams {
            s: total_s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };

        let mut batch = self.ctx.begin_concurrent_batch(true)?;
        self.pipes.embedding_tile(
            &mut batch,
            ids_buf.view(),
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            h_view,
            EmbedParams {
                s: total_s,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.barrier()?;

        let mut has_pending = false;
        let mut pending_is_f32 = false;
        let mut pending_inj = inj_a_v;

        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(ref ple) = layer.ple {
                if has_pending {
                    let mix_p = HcMixParams {
                        s: total_s,
                        hc,
                        d,
                        lowrank: lr,
                        down_dim,
                        emit_inject: 0,
                    };
                    if pending_is_f32 {
                        self.pipes.hc_inject_add_f32(
                            &mut batch,
                            h_view,
                            moe_accum_v,
                            pending_inj,
                            mix_p,
                        )?;
                    } else {
                        self.pipes.hc_inject_add(
                            &mut batch,
                            h_view,
                            block_out_v,
                            pending_inj,
                            mix_p,
                        )?;
                    }
                    has_pending = false;
                    pending_is_f32 = false;
                }
                let ple_emb_v = a.view(prefill_scratch.ple_emb)?;
                let ple_key_v = a.view(prefill_scratch.ple_key)?;
                let ple_val_v = a.view(prefill_scratch.ple_val)?;
                let ple_gated_v = a.view(prefill_scratch.ple_gated)?;
                let ple_cin_v = a.view(prefill_scratch.ple_conv_in)?;
                match ple.table.active_ref() {
                    PleTableRef::Resident(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        ..
                    }) => {
                        for (pi, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                ple_ngram_tail: Some(ple_nt),
                                ple_active,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "missing PLE cache on packed prefill".to_owned(),
                                ));
                            };
                            let cur_p = *ple_active;
                            let nxt_p = 1 - cur_p;
                            let off = offsets[pi];
                            let len = lens[pi];
                            self.pipes.ple_hash_lookup(
                                &mut batch,
                                ple_nt[cur_p].view(),
                                ids_buf.slice(off * 4, (len as usize) * 4)?,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v.subslice(off * d_bytes, (len as usize) * d_bytes)?,
                                ple_nt[nxt_p].view(),
                                PleHashParams {
                                    s: len,
                                    ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                                    heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                                    num_heads: ple.num_heads,
                                    head_dim: ple.head_dim,
                                    bits: ple.bits,
                                    group_size: ple.group_size,
                                    _pad0: 0,
                                    eos_token_id: i64::from(self.eos_token_id),
                                    weight_scale: 1.0,
                                    _pad1: 0,
                                },
                            )?;
                        }
                    }
                    PleTableRef::Disk(disk) => {
                        let d_elems = d as usize;
                        disk.encode_lookup_segments(
                            &*self.ctx,
                            &mut batch,
                            &self.pipes,
                            total_s as usize,
                            i64::from(self.eos_token_id),
                            ple_emb_v,
                            false,
                            |dp, out, eos| {
                                for (pi, cache) in caches.iter_mut().enumerate() {
                                    let LayerCache::DeltaNet {
                                        ple_ngram_tail: Some(ple_nt),
                                        ple_active,
                                        ..
                                    } = &mut cache.layers[li]
                                    else {
                                        return Err(EngineError::InvalidInput(
                                            "missing PLE cache on packed prefill".to_owned(),
                                        ));
                                    };
                                    let cur_p = *ple_active;
                                    let [p0, p1] = ple_nt;
                                    let (nt_cur, nt_nxt) =
                                        if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                    let off = offsets[pi];
                                    let len = lens[pi] as usize;
                                    dp.lookup_one_slot_into(
                                        nt_cur,
                                        nt_nxt,
                                        ids_buf.slice(off * 4, len * 4)?,
                                        len,
                                        eos,
                                        &mut out[off * d_elems..(off + len) * d_elems],
                                    )?;
                                }
                                Ok(())
                            },
                        )?;
                    }
                }
                batch.barrier()?;
                self.pipes.qmv_or_qmm(
                    &mut batch,
                    ple_emb_v,
                    ple.key_proj.as_view(),
                    ple_key_v,
                    total_s,
                )?;
                self.pipes.qmv_or_qmm(
                    &mut batch,
                    ple_emb_v,
                    ple.value_proj.as_view(),
                    ple_val_v,
                    total_s,
                )?;
                batch.barrier()?;
                self.pipes.ple_gate_norm(
                    &mut batch,
                    ple_key_v,
                    ple_val_v,
                    h_view,
                    ple.norm_key.view(),
                    ple.norm_query.view(),
                    ple.norm_conv.view(),
                    ple_gated_v,
                    ple_cin_v,
                    PleGateParams {
                        s: total_s,
                        hc,
                        d,
                        conv_k: tc.ple_conv_kernel_size,
                        dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                        eps: tc.rms_norm_eps,
                    },
                )?;
                batch.barrier()?;
                for (pi, cache) in caches.iter_mut().enumerate() {
                    let LayerCache::DeltaNet {
                        ple_conv_state: Some(ple_cs),
                        ple_active,
                        ..
                    } = &mut cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing PLE conv state on packed prefill".to_owned(),
                        ));
                    };
                    let cur_p = *ple_active;
                    let nxt_p = 1 - cur_p;
                    let off = offsets[pi];
                    let len = lens[pi];
                    self.pipes.ple_short_conv_add(
                        &mut batch,
                        ple_cin_v.subslice(off * hc_d_bytes, (len as usize) * hc_d_bytes)?,
                        ple_gated_v.subslice(off * hc_d_bytes, (len as usize) * hc_d_bytes)?,
                        ple_cs[cur_p].view(),
                        ple.conv_w.view(),
                        ple_cs[nxt_p].view(),
                        h_view.subslice(off * hc_d_bytes, (len as usize) * hc_d_bytes)?,
                        PleGateParams {
                            s: len,
                            hc,
                            d,
                            conv_k: tc.ple_conv_kernel_size,
                            dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                            eps: tc.rms_norm_eps,
                        },
                    )?;
                    *ple_active = nxt_p;
                }
                batch.barrier()?;
            }

            let next_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                &mut batch,
                &self.pipes,
                &layer.attn_hc,
                h_view,
                h_alt_view,
                if has_pending {
                    Some(if pending_is_f32 {
                        PendingInject::F32(moe_accum_v, pending_inj)
                    } else {
                        PendingInject::Bf16(block_out_v, pending_inj)
                    })
                } else {
                    None
                },
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                next_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = next_inj;

            match &layer.mixer {
                Mixer::Gdn(gdn) => {
                    let in_stride_bytes = (gdn.in_proj.out_dim() as usize) * 2;
                    gdn.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, total_s)?;
                    batch.barrier()?;
                    if let Some(gdn_descs) = gdn_descs_buf {
                        // Mega-Fused Varlen Batched GDN Prefill (`clade:RFC-132`): replaces 2*B
                        // per-prompt launches + gdn_norm_gated with ONE launch (`grid=(1, HV, B)`),
                        // keeping 128x128 head state in registers across all prompt tokens and
                        // skipping initial state reads when `zero_init = 1`!
                        self.pipes.gdn_varlen_prefill_batched(
                            &mut batch,
                            in_proj_v,
                            gdn_descs.slice(li * b * gdn_desc_bytes, b * gdn_desc_bytes)?,
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            attn_gated_v,
                            GdnParams {
                                s: b_u32,
                                hk: tc.linear_num_key_heads,
                                hv: tc.linear_num_value_heads,
                                d: tc.linear_key_head_dim,
                                conv_k: tc.linear_conv_kernel_dim,
                                in_stride: gdn.in_proj.out_dim(),
                                z_off: gdn.splits[0],
                                b_off: gdn.splits[1],
                                a_off: gdn.splits[2],
                                use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                eps: tc.rms_norm_eps,
                            },
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        for cache in caches.iter_mut() {
                            if let LayerCache::DeltaNet { conv_active, .. } = &mut cache.layers[li]
                            {
                                *conv_active = 1 - *conv_active;
                            }
                        }
                        batch.barrier()?;
                    } else {
                        // Stage 1: concurrent per-prompt `gdn_pre_gbeta`
                        for (pi, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on packed prefill".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            let off = offsets[pi];
                            let len = lens[pi];
                            let len_u = len as usize;
                            self.pipes.gdn_pre_gbeta(
                                &mut batch,
                                in_proj_v
                                    .subslice(off * in_stride_bytes, len_u * in_stride_bytes)?,
                                conv_state[cur_c].view(),
                                conv_state[nxt_c].view(),
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                k_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                v_v.subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                g_v.subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                beta_v
                                    .subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                GdnParams {
                                    s: len,
                                    hk: tc.linear_num_key_heads,
                                    hv: tc.linear_num_value_heads,
                                    d: tc.linear_key_head_dim,
                                    conv_k: tc.linear_conv_kernel_dim,
                                    in_stride: gdn.in_proj.out_dim(),
                                    z_off: gdn.splits[0],
                                    b_off: gdn.splits[1],
                                    a_off: gdn.splits[2],
                                    use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                    eps: tc.rms_norm_eps,
                                },
                            )?;
                        }
                        batch.barrier()?;
                        // Stage 2: concurrent per-prompt `gdn_step_only`
                        let multi_prompt = caches.len() > 1;
                        for (pi, cache) in caches.iter_mut().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_active,
                                recurrent_state,
                                ..
                            } = &mut cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN cache on packed prefill".to_owned(),
                                ));
                            };
                            *conv_active = 1 - *conv_active;
                            let off = offsets[pi];
                            let len = lens[pi];
                            let len_u = len as usize;
                            let gp = GdnParams {
                                s: len,
                                hk: tc.linear_num_key_heads,
                                hv: tc.linear_num_value_heads,
                                d: tc.linear_key_head_dim,
                                conv_k: tc.linear_conv_kernel_dim,
                                in_stride: gdn.in_proj.out_dim(),
                                z_off: gdn.splits[0],
                                b_off: gdn.splits[1],
                                a_off: gdn.splits[2],
                                use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                eps: tc.rms_norm_eps,
                            };
                            if multi_prompt {
                                self.pipes.gdn_step_baseline_typed(
                                    &mut batch,
                                    q_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    k_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    v_v.subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    g_v.subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                    beta_v.subslice(
                                        off * gdn_hv_f32_bytes,
                                        len_u * gdn_hv_f32_bytes,
                                    )?,
                                    recurrent_state.view(),
                                    gdn_y_v
                                        .subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    recurrent_state.view(),
                                    gp,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                            } else {
                                self.pipes.gdn_step_only_typed(
                                    &mut batch,
                                    q_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    k_v.subslice(off * gdn_qk_row_bytes, len_u * gdn_qk_row_bytes)?,
                                    v_v.subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    g_v.subslice(off * gdn_hv_f32_bytes, len_u * gdn_hv_f32_bytes)?,
                                    beta_v.subslice(
                                        off * gdn_hv_f32_bytes,
                                        len_u * gdn_hv_f32_bytes,
                                    )?,
                                    recurrent_state.view(),
                                    gdn_y_v
                                        .subslice(off * gdn_v_row_bytes, len_u * gdn_v_row_bytes)?,
                                    recurrent_state.view(),
                                    gp,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                            }
                        }
                        batch.barrier()?;
                        // Stage 3: packed stateless `gdn_norm_gated` (`S = total_s`)
                        self.pipes.gdn_norm_gated(
                            &mut batch,
                            gdn_y_v,
                            in_proj_v,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            GdnParams {
                                s: total_s,
                                hk: tc.linear_num_key_heads,
                                hv: tc.linear_num_value_heads,
                                d: tc.linear_key_head_dim,
                                conv_k: tc.linear_conv_kernel_dim,
                                in_stride: gdn.in_proj.out_dim(),
                                z_off: gdn.splits[0],
                                b_off: gdn.splits[1],
                                a_off: gdn.splits[2],
                                use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                                eps: tc.rms_norm_eps,
                            },
                        )?;
                        batch.barrier()?;
                    }
                    gdn.encode_out_proj(
                        &self.pipes,
                        &mut batch,
                        attn_gated_v,
                        block_out_v,
                        total_s,
                    )?;
                    batch.barrier()?;
                }
                Mixer::Qsa(qsa) => {
                    let in_stride_bytes = (qsa.in_proj.out_dim() as usize) * 2;
                    qsa.encode_in_proj(&self.pipes, &mut batch, mixed_v, in_proj_v, total_s)?;
                    batch.barrier()?;
                    // Concurrent per-prompt QSA indexer update + QK RoPE KV write + dense SDPA
                    for (pi, cache) in caches.iter_mut().enumerate() {
                        let LayerCache::Qsa {
                            k_cache,
                            v_cache,
                            pending_k,
                            block_keys,
                            max_ctx,
                            offset,
                        } = &mut cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched QSA cache on packed prefill".to_owned(),
                            ));
                        };
                        let off = offsets[pi];
                        let len = lens[pi];
                        let len_u = len as usize;
                        let new_off = *offset + len;
                        let idx_p = IndexerParams {
                            s: len,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r: r_idx,
                            prev_offset: *offset,
                            n_blocks: new_off / r_idx,
                            block_topk: tc.indexer_budget / r_idx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: idx_scale,
                        };
                        self.pipes.qsa_indexer_update(
                            &mut batch,
                            in_proj_v.subslice(off * in_stride_bytes, len_u * in_stride_bytes)?,
                            qsa.idx_k_norm.view(),
                            pending_k.view(),
                            block_keys.view(),
                            idx_p,
                        )?;
                        self.pipes.qsa_dense_gated(
                            &mut batch,
                            in_proj_v.subslice(off * in_stride_bytes, len_u * in_stride_bytes)?,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v.subslice(off * qsa_q_row_bytes, len_u * qsa_q_row_bytes)?,
                            k_cache.view(),
                            v_cache.view(),
                            attn_gated_v
                                .subslice(off * qsa_q_row_bytes, len_u * qsa_q_row_bytes)?,
                            QsaParams {
                                s: len,
                                hq: tc.num_attention_heads,
                                hk: tc.num_key_value_heads,
                                d: tc.head_dim,
                                in_stride: qsa.in_proj.out_dim(),
                                k_off: qsa.splits[0],
                                v_off: qsa.splits[1],
                                rotary_dim,
                                offset: *offset,
                                max_ctx: *max_ctx,
                                eps: tc.rms_norm_eps,
                                log_theta_inv,
                                scale: qsa_scale,
                            },
                        )?;
                        *offset = new_off;
                    }
                    batch.barrier()?;
                    qsa.encode_o_proj(&self.pipes, &mut batch, attn_gated_v, block_out_v, total_s)?;
                    batch.barrier()?;
                }
            }

            let mlp_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                &mut batch,
                &self.pipes,
                &layer.mlp_hc,
                h_view,
                h_alt_view,
                Some(PendingInject::Bf16(block_out_v, pending_inj)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                mlp_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = mlp_inj;
            has_pending = true;
            pending_is_f32 = encode_moe_block(
                &mut batch,
                &self.pipes,
                tc,
                &layer.mlp,
                prefill_scratch,
                total_s,
            )?;
        }

        // Flush final layer's deferred MLP residual into `h_view` (`[total_s, HC*D]`).
        let final_mix_p = HcMixParams {
            s: total_s,
            hc,
            d,
            lowrank: lr,
            down_dim,
            emit_inject: 0,
        };
        if pending_is_f32 {
            self.pipes.hc_inject_add_f32(
                &mut batch,
                h_view,
                moe_accum_v,
                pending_inj,
                final_mix_p,
            )?;
        } else {
            self.pipes
                .hc_inject_add(&mut batch, h_view, block_out_v, pending_inj, final_mix_p)?;
        }
        batch.barrier()?;

        // Gather the `B` last-token hidden states into `ws.scratch.h_stream` for ONE batched
        // `final_hc(B) -> lm_head(B) -> argmax(B)` (skipping `lm_head` on non-last prompt tokens!),
        // AND save full `h_view` for MTP priming when MTP is enabled.
        let wa = &ws.scratch.arena;
        let ws_h_v = wa.view(ws.scratch.h_stream)?;
        let ws_h_alt_v = wa.view(ws.scratch.h_stream_alt)?;
        let ws_normed_v = wa.view(ws.scratch.normed)?;
        let ws_hc_down_v = wa.view(ws.scratch.hc_down)?;
        let ws_hc_w_v = wa.view(ws.scratch.hc_w)?;
        let ws_hc_up_v = wa.view(ws.scratch.hc_up)?;
        let ws_mixed_v = wa.view(ws.scratch.mixed_in)?;
        let ws_inj_a_v = wa.view(ws.scratch.inject_a)?;
        let ws_logits_v = wa.view(ws.scratch.logits)?;

        if let Some(hs) = h_save {
            self.pipes
                .copy_bf16_slice(&mut batch, h_view, hs.view(), 0, 0, total_s * hc_d)?;
        }
        for (pi, cache) in caches.iter_mut().enumerate() {
            let last_row = u32::try_from(offsets[pi]).unwrap_or(0) + lens[pi] - 1;
            self.pipes.copy_bf16_slice(
                &mut batch,
                h_view,
                ws_h_v,
                last_row * hc_d,
                u32::try_from(pi).unwrap_or(0) * hc_d,
                hc_d,
            )?;
            if self.mtp.is_some() {
                let lh = match cache.last_h.take() {
                    Some(existing) if existing.len_bytes() >= hc_d_bytes => existing,
                    _ => self
                        .ctx
                        .alloc_buffer(hc_d_bytes, Placement::DeviceUntracked)?,
                };
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    h_view,
                    lh.view(),
                    last_row * hc_d,
                    0,
                    hc_d,
                )?;
                cache.last_h = Some(lh);
            }
            cache.processed_tokens = cache.processed_tokens.saturating_add(lens[pi]);
            cache.gdn_state_dirty = false;
        }
        batch.barrier()?;

        let _ = encode_hc_block(
            &mut batch,
            &self.pipes,
            &self.final_hc,
            ws_h_v,
            ws_h_alt_v,
            None,
            ws_normed_v,
            ws_hc_down_v,
            ws_hc_w_v,
            ws_hc_up_v,
            ws_mixed_v,
            ws_inj_a_v,
            HcNormParams {
                s: b_u32,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        self.lm_head
            .encode_matmul(&self.pipes, &mut batch, ws_mixed_v, ws_logits_v, b_u32)?;
        batch.barrier()?;
        if let Some(sbuf) = sample_descs_buf {
            // 1-launch batched stochastic/mixed Top-P/Top-K/Min-P sampling (`mode = 2`,
            // `clade:RFC-132`): replaces B serial `sample_top_p_mapped` launches!
            let sd_bytes = b * std::mem::size_of::<BatchedSampleSlotDesc>();
            let dummy_acc = wa.view(ws.scratch.sample_probs_dummy)?;
            self.pipes.mtp_verify_sample_batched(
                &mut batch,
                ws_logits_v,
                sbuf.slice(0, sd_bytes)?,
                self.vocab_c2o(),
                ws.out_tok_buf.view(),
                dummy_acc,
                ws.out_tok_buf.view(),
                dummy_acc,
                BatchedMtpSampleParams {
                    b: b_u32,
                    v: self.active_vocab(),
                    use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                    sparse_m: MTP_SPARSE_DIST_M,
                    stage_salt: 0x01,
                    mode: 2,
                },
            )?;
            batch.barrier()?;
        } else if let Some(slot_views) = slots {
            self.encode_batched_logits_sampling(
                &mut batch,
                &ws.scratch,
                ws_logits_v,
                ws.out_tok_buf.view(),
                None,
                slot_views,
            )?;
        } else {
            self.pipes.argmax_bf16_mapped(
                &mut batch,
                ws_logits_v,
                ws.out_tok_buf.view(),
                self.vocab_c2o(),
                b_u32,
                self.active_vocab(),
            )?;
            batch.barrier()?;
        }

        // Packed multi-prompt MTP prefill prime (`clade:RFC-132`): runs all dense MTP projections
        // ONCE across `total_s` packed tokens and skips thrown-away `qsa_dense_gated` + `o_proj`!
        if let (Some(mtp), Some(hs), Some(m_ids)) =
            (self.mtp.as_ref(), h_save.as_ref(), mtp_ids_buf.as_ref())
        {
            let mut mtp_caches: Vec<Option<&mut LayerCache<B>>> =
                caches.iter_mut().map(|c| c.mtp_layer.as_mut()).collect();
            mtp.encode_batched_prefill_prime(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                hs.view(),
                m_ids.view(),
                total_s,
                &offsets,
                &lens,
                &mut mtp_caches,
                prefill_scratch,
            )?;
        }
        batch.commit_and_wait()?;

        let mut first_toks = Vec::with_capacity(b);
        for i in 0..b {
            first_toks.push(ws.out_tok_buf.read_scalar::<u32>(i)?);
        }
        Ok(first_toks)
    }

    /// Declares all K=3 cache and speculative scratch buffers resident on `batch`.
    fn register_indirect_caches_k3(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK3Workspace<B>,
    ) -> Result<()> {
        Self::register_indirect_caches(batch, caches, None)?;
        for bufs_2d in [
            &mtp_ws.spec_gdn_rec,
            &mtp_ws.spec1_gdn_conv,
            &mtp_ws.spec2_gdn_conv,
            &mtp_ws.spec3_gdn_conv,
            &mtp_ws.spec1_ple_conv,
            &mtp_ws.spec2_ple_conv,
            &mtp_ws.spec3_ple_conv,
            &mtp_ws.spec1_ple_tail,
            &mtp_ws.spec2_ple_tail,
            &mtp_ws.spec3_ple_tail,
        ] {
            for layer_bufs in bufs_2d {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares active `mtp_layer`, `dummy_mtp_qsa`, and GDN replay buffers resident for the K=3
    /// Prime batch.
    fn register_indirect_mtp_qsa_k3(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK3Workspace<B>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
            for layer in &cache.layers {
                if let LayerCache::DeltaNet {
                    recurrent_state, ..
                } = layer
                {
                    batch.use_buffer_rw(recurrent_state.view())?;
                }
            }
        }
        if let LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            ..
        } = &mtp_ws.dummy_mtp_qsa
        {
            batch.use_buffer_rw(k_cache.view())?;
            batch.use_buffer_rw(v_cache.view())?;
            batch.use_buffer_rw(pending_k.view())?;
            batch.use_buffer_rw(block_keys.view())?;
        }
        for layer_bufs in &mtp_ws.spec_gdn_rec {
            for buf in layer_bufs.iter().take(caches.len()) {
                batch.use_buffer_rw(buf.view())?;
            }
        }
        Ok(())
    }

    /// Declares all K=2 cache and speculative scratch buffers resident on `batch`.
    fn register_indirect_caches_k2(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK2Workspace<B>,
    ) -> Result<()> {
        Self::register_indirect_caches(batch, caches, None)?;
        for bufs_2d in [
            &mtp_ws.spec1_gdn_rec,
            &mtp_ws.spec2_gdn_rec,
            &mtp_ws.spec1_gdn_conv,
            &mtp_ws.spec2_gdn_conv,
            &mtp_ws.spec1_ple_conv,
            &mtp_ws.spec2_ple_conv,
            &mtp_ws.spec1_ple_tail,
            &mtp_ws.spec2_ple_tail,
        ] {
            for layer_bufs in bufs_2d {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares active `mtp_layer` + `dummy_mtp_qsa` buffers resident for the K=2 Prime batch.
    fn register_indirect_mtp_qsa_k2(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpK2Workspace<B>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
        }
        if let LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            ..
        } = &mtp_ws.dummy_mtp_qsa
        {
            batch.use_buffer_rw(k_cache.view())?;
            batch.use_buffer_rw(v_cache.view())?;
            batch.use_buffer_rw(pending_k.view())?;
            batch.use_buffer_rw(block_keys.view())?;
        }
        if mtp_ws.use_gdn_1write {
            for cache in caches {
                for layer in &cache.layers {
                    if let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = layer
                    {
                        batch.use_buffer_rw(recurrent_state.view())?;
                    }
                }
            }
            for layer_bufs in &mtp_ws.spec1_gdn_rec {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares all cache and speculative scratch buffers referenced indirectly through
    /// `slot_table` GPU virtual addresses as resident on `batch` (required by Metal compute
    /// encoders; zero-cost no-op on CUDA).
    fn register_indirect_caches(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: Option<&BatchedMtpWorkspace<B>>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            for layer in &cache.layers {
                match layer {
                    LayerCache::DeltaNet {
                        conv_state,
                        recurrent_state,
                        ple_conv_state,
                        ple_ngram_tail,
                        ..
                    } => {
                        batch.use_buffer_rw(conv_state[0].view())?;
                        batch.use_buffer_rw(conv_state[1].view())?;
                        batch.use_buffer_rw(recurrent_state.view())?;
                        if let Some(pcs) = ple_conv_state {
                            batch.use_buffer_rw(pcs[0].view())?;
                            batch.use_buffer_rw(pcs[1].view())?;
                        }
                        if let Some(pnt) = ple_ngram_tail {
                            batch.use_buffer_rw(pnt[0].view())?;
                            batch.use_buffer_rw(pnt[1].view())?;
                        }
                    }
                    LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        ..
                    } => {
                        batch.use_buffer_rw(k_cache.view())?;
                        batch.use_buffer_rw(v_cache.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys.view())?;
                    }
                    LayerCache::QsaPaged {
                        k_pool,
                        v_pool,
                        pending_k,
                        block_keys,
                        dst_slots_buf,
                        page_table_buf,
                        ..
                    } => {
                        batch.use_buffer_rw(k_pool.view())?;
                        batch.use_buffer_rw(v_pool.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys.view())?;
                        batch.use_buffer_rw(dst_slots_buf.view())?;
                        batch.use_buffer_rw(page_table_buf.view())?;
                    }
                    LayerCache::QsaPagedQ4 {
                        kv_pool,
                        pending_k,
                        block_keys_i8,
                        block_scales,
                        dst_slots_buf,
                        page_table_buf,
                        ..
                    } => {
                        batch.use_buffer_rw(kv_pool.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys_i8.view())?;
                        batch.use_buffer_rw(block_scales.view())?;
                        batch.use_buffer_rw(dst_slots_buf.view())?;
                        batch.use_buffer_rw(page_table_buf.view())?;
                    }
                    LayerCache::QsaFrozenQ8 {
                        k_i8,
                        v_i8,
                        k_scales,
                        v_scales,
                        pending_k,
                        block_keys,
                        ..
                    } => {
                        batch.use_buffer_rw(k_i8.view())?;
                        batch.use_buffer_rw(v_i8.view())?;
                        batch.use_buffer_rw(k_scales.view())?;
                        batch.use_buffer_rw(v_scales.view())?;
                        batch.use_buffer_rw(pending_k.view())?;
                        batch.use_buffer_rw(block_keys.view())?;
                    }
                }
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
        }
        if let Some(ws) = mtp_ws {
            for layer_bufs in &ws.spec_gdn_rec {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
            for layer_bufs in &ws.spec_gdn_conv {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
            for layer_bufs in &ws.spec_ple_conv {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
            for layer_bufs in &ws.spec_ple_tail {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Declares active `mtp_layer` + `dummy_mtp_qsa` buffers resident for the Prime batch.
    fn register_indirect_mtp_qsa(
        batch: &mut B::Batch,
        caches: &[&mut ModelCache<B>],
        mtp_ws: &BatchedMtpWorkspace<B>,
    ) -> Result<()> {
        for cache in caches {
            if let Some(last_h) = cache.last_h.as_ref() {
                batch.use_buffer_rw(last_h.view())?;
            }
            if let Some(LayerCache::Qsa {
                k_cache,
                v_cache,
                pending_k,
                block_keys,
                ..
            }) = cache.mtp_layer.as_ref()
            {
                batch.use_buffer_rw(k_cache.view())?;
                batch.use_buffer_rw(v_cache.view())?;
                batch.use_buffer_rw(pending_k.view())?;
                batch.use_buffer_rw(block_keys.view())?;
            }
        }
        if let LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            ..
        } = &mtp_ws.dummy_mtp_qsa
        {
            batch.use_buffer_rw(k_cache.view())?;
            batch.use_buffer_rw(v_cache.view())?;
            batch.use_buffer_rw(pending_k.view())?;
            batch.use_buffer_rw(block_keys.view())?;
        }
        if mtp_ws.use_gdn_1write {
            for cache in caches {
                for layer in &cache.layers {
                    if let LayerCache::DeltaNet {
                        recurrent_state, ..
                    } = layer
                    {
                        batch.use_buffer_rw(recurrent_state.view())?;
                    }
                }
            }
            for layer_bufs in &mtp_ws.spec_gdn_rec {
                for buf in layer_bufs.iter().take(caches.len()) {
                    batch.use_buffer_rw(buf.view())?;
                }
            }
        }
        Ok(())
    }

    /// Populates `ws.slot_table` with every active slot's device pointers and QSA positions for
    /// all 40 layers in one direct host-memory write (`< 5 us`), returning `true` if indirect
    /// pointer-table batched kernels can be used for this step.
    fn fill_batched_slot_table_ring(
        &self,
        ws: &mut BatchedDecodeWorkspace<B>,
        ring_idx: usize,
        caches: &[&mut ModelCache<B>],
    ) -> Result<bool> {
        let table_opt = if ring_idx & 1 == 0 {
            &mut ws.slot_table
        } else {
            &mut ws.slot_table_alt
        };
        let Some(ref mut table_buf) = *table_opt else {
            return Ok(false);
        };
        if ws.layer_slot_offs.len() != self.layers.len()
            || ws.ple_slot_offs.len() != self.layers.len()
        {
            return Ok(false);
        }
        let r = self.config.text_config.indexer_compress_ratio.max(1);
        let bytes = table_buf.as_mut_bytes()?;
        let write_u64 = |dst: &mut [u8], off: usize, v: u64| {
            dst[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        };
        let write_u32 = |dst: &mut [u8], off: usize, v: u32| {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        };

        for (li, layer) in self.layers.iter().enumerate() {
            let ple_off = ws.ple_slot_offs[li];
            if layer.ple.is_some() && ple_off != usize::MAX {
                for (b, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        ple_ngram_tail: Some(ple_nt),
                        ple_conv_state: Some(ple_cs),
                        ple_active,
                        ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "missing PLE cache state on PLE layer".to_owned(),
                        ));
                    };
                    let cur_p = *ple_active;
                    let nxt_p = 1 - cur_p;
                    let (Some(p_nt), Some(n_nt), Some(p_cs), Some(n_cs)) = (
                        ple_nt[cur_p].view().gpu_address(),
                        ple_nt[nxt_p].view().gpu_address(),
                        ple_cs[cur_p].view().gpu_address(),
                        ple_cs[nxt_p].view().gpu_address(),
                    ) else {
                        return Ok(false);
                    };
                    let off = ple_off + b * PLE_SLOT_DESC_BYTES;
                    write_u64(bytes, off, p_nt);
                    write_u64(bytes, off + 8, n_nt);
                    write_u64(bytes, off + 16, p_cs);
                    write_u64(bytes, off + 24, n_cs);
                }
            }
            let base_off = ws.layer_slot_offs[li];
            match &layer.mixer {
                Mixer::Gdn(_) => {
                    for (b, cache) in caches.iter().enumerate() {
                        let LayerCache::DeltaNet {
                            conv_state,
                            conv_active,
                            recurrent_state,
                            ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched GDN layer cache slot".to_owned(),
                            ));
                        };
                        let cur_c = *conv_active;
                        let nxt_c = 1 - cur_c;
                        let (Some(p_c), Some(n_c), Some(rec)) = (
                            conv_state[cur_c].view().gpu_address(),
                            conv_state[nxt_c].view().gpu_address(),
                            recurrent_state.view().gpu_address(),
                        ) else {
                            return Ok(false);
                        };
                        let off = base_off + b * GDN_SLOT_DESC_BYTES;
                        write_u64(bytes, off, p_c);
                        write_u64(bytes, off + 8, n_c);
                        write_u64(bytes, off + 16, rec);
                    }
                }
                Mixer::Qsa(_) => {
                    for (b, cache) in caches.iter().enumerate() {
                        let LayerCache::Qsa {
                            k_cache,
                            v_cache,
                            pending_k,
                            block_keys,
                            offset,
                            max_ctx,
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched QSA layer cache slot".to_owned(),
                            ));
                        };
                        let (Some(kc), Some(vc), Some(pk), Some(bk)) = (
                            k_cache.view().gpu_address(),
                            v_cache.view().gpu_address(),
                            pending_k.view().gpu_address(),
                            block_keys.view().gpu_address(),
                        ) else {
                            return Ok(false);
                        };
                        let n_blocks = (*offset + 1) / r;
                        let off = base_off + b * QSA_SLOT_DESC_BYTES;
                        write_u64(bytes, off, kc);
                        write_u64(bytes, off + 8, vc);
                        write_u64(bytes, off + 16, pk);
                        write_u64(bytes, off + 24, bk);
                        write_u32(bytes, off + 32, *offset);
                        write_u32(bytes, off + 36, *max_ctx);
                        write_u32(bytes, off + 40, n_blocks);
                        write_u32(bytes, off + 44, 0);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Encodes ONE iteration-level continuous-batching decode step for `B = caches.len()`
    /// independent active sequences into `batch` with ZERO extra barriers compared to `B = 1`.
    ///
    /// - Shared weight projections (`embedding_tile`, 81× `encode_hc_block`, 30× GDN `in_proj` /
    ///   `out_proj`, 10× QSA `in_proj` / `o_proj`, 40× `encode_moe_block`, `final_hc`, `lm_head`)
    ///   execute ONCE across `[B, ...]` so model weights are read once for all `B` sequences.
    /// - Stateful per-sequence kernels (Layer-1 PLE, 30× GDN recurrence, 10× QSA KV-append & SDPA)
    ///   are dispatched concurrently across `0..B` disjoint subslices inside each stage with a
    ///   single barrier per stage.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on mismatched batch sizes or propagates GPU errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn encode_batched_decode_step(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        caches: &mut [&mut ModelCache<B>],
        scratch: &Scratch<B>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        slots: &[BatchedSlotSampling<'_, B>],
    ) -> Result<()> {
        self.encode_batched_decode_step_inner(
            batch,
            token_ids,
            caches,
            scratch,
            out_tok_ids,
            out_probs,
            slots,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn encode_batched_decode_step_inner(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        caches: &mut [&mut ModelCache<B>],
        scratch: &Scratch<B>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        slots: &[BatchedSlotSampling<'_, B>],
        slot_table: Option<(B::View<'_>, &[usize], &[usize])>,
    ) -> Result<()> {
        let b_usize = caches.len();
        if b_usize == 0 || slots.len() != b_usize {
            return Err(EngineError::InvalidInput(format!(
                "invalid batched decode count: caches={b_usize}, slots={}",
                slots.len()
            )));
        }
        let s = u32::try_from(b_usize).map_err(|_| {
            EngineError::InvalidInput(format!("batch size {b_usize} overflows u32"))
        })?;
        if s > scratch.max_s || s > scratch.logits_rows {
            return Err(EngineError::InvalidInput(format!(
                "batch size s={s} exceeds scratch capacity (max_s={}, logits_rows={})",
                scratch.max_s, scratch.logits_rows
            )));
        }

        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr
            .checked_add(hc)
            .ok_or_else(|| EngineError::InvalidConfig("hc lowrank + hc overflow".to_owned()))?;
        let hc_d = hc
            .checked_mul(d)
            .ok_or_else(|| EngineError::InvalidConfig("hc * hidden_size overflow".to_owned()))?;
        let a = &scratch.arena;

        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let gdn_y_v = a.view(scratch.gdn_y)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let logits_v = a.view(scratch.logits)?;

        // Precompute exact per-row byte strides for disjoint per-slot subslices.
        let d_bytes = (d as usize) * 2;
        let hc_d_bytes = (hc_d as usize) * 2;
        let gdn_qk_row_bytes =
            (tc.linear_num_key_heads as usize) * (tc.linear_key_head_dim as usize) * 2;
        let gdn_v_row_bytes =
            (tc.linear_num_value_heads as usize) * (tc.linear_value_head_dim as usize) * 2;
        let gdn_hv_f32_bytes = (tc.linear_num_value_heads as usize) * 4;
        let qsa_q_row_bytes = (tc.num_attention_heads as usize) * (tc.head_dim as usize) * 2;
        let idx_q_row_bytes = (tc.indexer_n_heads as usize) * (tc.indexer_head_dim as usize) * 2;
        let idx_scores_row_bytes = (scratch.max_idx_blocks as usize) * 4;
        let r = tc.indexer_compress_ratio.max(1);
        let idx_tok_cols = ((tc.indexer_budget / r) + 1) * r;
        let idx_tok_row_bytes = (idx_tok_cols as usize) * 4;
        let rotary_dim = tc.rotary_dim();
        let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
        let qsa_scale = (tc.head_dim as f32).sqrt().recip();
        let idx_scale = (tc.indexer_head_dim as f32).sqrt().recip();

        // 1. Batched Embedding Lookup + 4-Stream HC Tile -> h_stream[B, HC*D]
        let entered_with_prior_dispatches = batch.dispatch_count() > 0;
        self.pipes.embedding_tile(
            batch,
            token_ids,
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            h_view,
            EmbedParams {
                s,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.barrier()?;

        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let mut has_pending = false;
        let mut pending_is_f32 = false;
        let mut pending_inj = inj_a_v;

        // 2. All 40 Decoder Layers inside ONE concurrent command list!
        for (li, layer) in self.layers.iter().enumerate() {
            // Optional Layer-1 PLE block
            if let Some(ref ple) = layer.ple {
                if has_pending {
                    let mix_p = HcMixParams {
                        s,
                        hc,
                        d,
                        lowrank: lr,
                        down_dim,
                        emit_inject: 0,
                    };
                    if pending_is_f32 {
                        self.pipes.hc_inject_add_f32(
                            batch,
                            h_view,
                            moe_accum_v,
                            pending_inj,
                            mix_p,
                        )?;
                    } else {
                        self.pipes
                            .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
                    }
                    has_pending = false;
                    pending_is_f32 = false;
                }
                let ple_emb_v = a.view(scratch.ple_emb)?;
                let ple_key_v = a.view(scratch.ple_key)?;
                let ple_val_v = a.view(scratch.ple_val)?;
                let ple_gated_v = a.view(scratch.ple_gated)?;
                let ple_cin_v = a.view(scratch.ple_conv_in)?;
                let ple_hash_p = PleHashParams {
                    s: 1,
                    ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                    heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                    num_heads: ple.num_heads,
                    head_dim: ple.head_dim,
                    bits: ple.bits,
                    group_size: ple.group_size,
                    _pad0: 0,
                    eos_token_id: i64::from(self.eos_token_id),
                    weight_scale: 1.0,
                    _pad1: 0,
                };
                // Batched or concurrent per-slot `ple_hash_lookup` (or zero-VRAM on-disk `pread`)
                match ple.table.active_ref() {
                    PleTableRef::Resident(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        ..
                    }) => {
                        if let Some((st_v, _, ple_offs)) = slot_table {
                            let ple_slots_v =
                                st_v.subslice(ple_offs[li], b_usize * PLE_SLOT_DESC_BYTES)?;
                            self.pipes.ple_hash_lookup_batched(
                                batch,
                                ple_slots_v,
                                token_ids,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v,
                                PleHashParams { s, ..ple_hash_p },
                            )?;
                        } else {
                            for (b, cache) in caches.iter().enumerate() {
                                let LayerCache::DeltaNet {
                                    ple_ngram_tail: Some(ple_nt),
                                    ple_active,
                                    ..
                                } = &cache.layers[li]
                                else {
                                    return Err(EngineError::InvalidInput(
                                        "missing PLE cache state on PLE layer".to_owned(),
                                    ));
                                };
                                let cur_p = *ple_active;
                                let nxt_p = 1 - cur_p;
                                self.pipes.ple_hash_lookup(
                                    batch,
                                    ple_nt[cur_p].view(),
                                    token_ids.subslice(b * 4, 4)?,
                                    mults.view(),
                                    head_sizes.view(),
                                    head_row_offs.view(),
                                    table_w.view(),
                                    table_s.view(),
                                    table_b.view(),
                                    ple_emb_v.subslice(b * d_bytes, d_bytes)?,
                                    ple_nt[nxt_p].view(),
                                    ple_hash_p,
                                )?;
                            }
                        }
                    }
                    PleTableRef::Disk(disk) => {
                        let d_elems = d as usize;
                        disk.encode_lookup_segments(
                            &*self.ctx,
                            batch,
                            &self.pipes,
                            b_usize,
                            i64::from(self.eos_token_id),
                            ple_emb_v,
                            entered_with_prior_dispatches,
                            |dp, out, eos| {
                                for (b, cache) in caches.iter_mut().enumerate() {
                                    let LayerCache::DeltaNet {
                                        ple_ngram_tail: Some(ple_nt),
                                        ple_active,
                                        ..
                                    } = &mut cache.layers[li]
                                    else {
                                        return Err(EngineError::InvalidInput(
                                            "missing PLE cache state on PLE layer".to_owned(),
                                        ));
                                    };
                                    let cur_p = *ple_active;
                                    let [p0, p1] = ple_nt;
                                    let (nt_cur, nt_nxt) =
                                        if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                                    dp.lookup_one_slot_into(
                                        nt_cur,
                                        nt_nxt,
                                        token_ids.subslice(b * 4, 4)?,
                                        1,
                                        eos,
                                        &mut out[b * d_elems..(b + 1) * d_elems],
                                    )?;
                                }
                                Ok(())
                            },
                        )?;
                    }
                }
                batch.barrier()?;
                // Batched `ple.key_proj` & `ple.value_proj` (`s = B`)
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.key_proj.as_view(), ple_key_v, s)?;
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.value_proj.as_view(), ple_val_v, s)?;
                batch.barrier()?;
                // Batched `ple_gate_norm` (`s = B`, stateless across slots!)
                let ple_gate_p_batched = PleGateParams {
                    s,
                    hc,
                    d,
                    conv_k: tc.ple_conv_kernel_size,
                    dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                    eps: tc.rms_norm_eps,
                };
                self.pipes.ple_gate_norm(
                    batch,
                    ple_key_v,
                    ple_val_v,
                    h_view,
                    ple.norm_key.view(),
                    ple.norm_query.view(),
                    ple.norm_conv.view(),
                    ple_gated_v,
                    ple_cin_v,
                    ple_gate_p_batched,
                )?;
                batch.barrier()?;
                // Batched or concurrent per-slot `ple_short_conv_add`
                if let Some((st_v, _, ple_offs)) = slot_table {
                    let ple_slots_v = st_v.subslice(ple_offs[li], b_usize * PLE_SLOT_DESC_BYTES)?;
                    self.pipes.ple_short_conv_add_batched(
                        batch,
                        ple_cin_v,
                        ple_gated_v,
                        ple_slots_v,
                        ple.conv_w.view(),
                        h_view,
                        ple_gate_p_batched,
                    )?;
                    for cache in caches.iter_mut() {
                        if let LayerCache::DeltaNet { ple_active, .. } = &mut cache.layers[li] {
                            *ple_active = 1 - *ple_active;
                        }
                    }
                } else {
                    let ple_gate_p_single = PleGateParams {
                        s: 1,
                        ..ple_gate_p_batched
                    };
                    for (b, cache) in caches.iter_mut().enumerate() {
                        let LayerCache::DeltaNet {
                            ple_conv_state: Some(ple_cs),
                            ple_active,
                            ..
                        } = &mut cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "missing PLE conv cache state on PLE layer".to_owned(),
                            ));
                        };
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        self.pipes.ple_short_conv_add(
                            batch,
                            ple_cin_v.subslice(b * hc_d_bytes, hc_d_bytes)?,
                            ple_gated_v.subslice(b * hc_d_bytes, hc_d_bytes)?,
                            ple_cs[cur_p].view(),
                            ple.conv_w.view(),
                            ple_cs[nxt_p].view(),
                            h_view.subslice(b * hc_d_bytes, hc_d_bytes)?,
                            ple_gate_p_single,
                        )?;
                        *ple_active = nxt_p;
                    }
                }
                batch.barrier()?;
            }

            // Attention Hyper-Connection (`s = B`)
            let next_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
                &self.pipes,
                &layer.attn_hc,
                h_view,
                h_alt_view,
                if has_pending {
                    Some(if pending_is_f32 {
                        PendingInject::F32(moe_accum_v, pending_inj)
                    } else {
                        PendingInject::Bf16(block_out_v, pending_inj)
                    })
                } else {
                    None
                },
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                next_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = next_inj;

            // Sequence Mixer (GDN or QSA): shared `in_proj`/`out_proj` (`s = B`), concurrent
            // per-slot stateful kernels (`s = 1` × `B`)!
            match &layer.mixer {
                Mixer::Gdn(gdn) => {
                    let in_stride_bytes = (gdn.in_proj.out_dim() as usize) * 2;
                    let gdn_p_single = GdnParams {
                        s: 1,
                        hk: tc.linear_num_key_heads,
                        hv: tc.linear_num_value_heads,
                        d: tc.linear_key_head_dim,
                        conv_k: tc.linear_conv_kernel_dim,
                        in_stride: gdn.in_proj.out_dim(),
                        z_off: gdn.splits[0],
                        b_off: gdn.splits[1],
                        a_off: gdn.splits[2],
                        use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                        eps: tc.rms_norm_eps,
                    };
                    // Batched `gdn.in_proj` (`s = B`)
                    gdn.encode_in_proj(&self.pipes, batch, mixed_v, in_proj_v, s)?;
                    batch.barrier()?;

                    // Stage 1 & 2(+3): mega-fused single-launch `gdn_fused_step_batched` on SM80+
                    // (eliminates `gdn_pre_gbeta_batched`, 30 barriers/step, and all intermediate
                    // `q/k/v/g/beta` HBM round-trips!), or two-stage pointer-table GDN on Metal.
                    let mut fused_norm = false;
                    if let Some((st_v, layer_offs, _)) = slot_table {
                        let gdn_slots_v =
                            st_v.subslice(layer_offs[li], b_usize * GDN_SLOT_DESC_BYTES)?;
                        let gdn_p_batched = GdnParams { s, ..gdn_p_single };
                        if self.pipes.has_gdn_fused_step_batched()
                            && gdn_p_batched.d == 128
                            && gdn_p_batched.conv_k == 4
                        {
                            self.pipes.gdn_fused_step_batched(
                                batch,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                gdn.norm_w.view(),
                                attn_gated_v,
                                gdn_p_batched,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            fused_norm = true;
                        } else {
                            self.pipes.gdn_pre_gbeta_batched(
                                batch,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v,
                                k_v,
                                v_v,
                                g_v,
                                beta_v,
                                gdn_p_batched,
                            )?;
                            batch.barrier()?;
                            if gdn_p_batched.d == 128 {
                                self.pipes.gdn_step_norm_gated_batched_typed(
                                    batch,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    in_proj_v,
                                    gdn.norm_w.view(),
                                    attn_gated_v,
                                    gdn_p_batched,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                                fused_norm = true;
                            } else {
                                self.pipes.gdn_step_batched(
                                    batch,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    gdn_y_v,
                                    gdn_p_batched,
                                )?;
                            }
                        }
                        batch.barrier()?;
                        for cache in caches.iter_mut() {
                            if let LayerCache::DeltaNet { conv_active, .. } = &mut cache.layers[li]
                            {
                                *conv_active = 1 - *conv_active;
                            }
                        }
                    } else {
                        // Stage 1: concurrent per-slot `gdn_pre_gbeta` (`s = 1` × `B`)
                        for (b, cache) in caches.iter().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_state,
                                conv_active,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN layer cache slot".to_owned(),
                                ));
                            };
                            let cur_c = *conv_active;
                            let nxt_c = 1 - cur_c;
                            self.pipes.gdn_pre_gbeta(
                                batch,
                                in_proj_v.subslice(b * in_stride_bytes, in_stride_bytes)?,
                                conv_state[cur_c].view(),
                                conv_state[nxt_c].view(),
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                k_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                v_v.subslice(b * gdn_v_row_bytes, gdn_v_row_bytes)?,
                                g_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                beta_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                gdn_p_single,
                            )?;
                        }
                        batch.barrier()?;

                        // Stage 2: concurrent per-slot in-place `gdn_step_only` (`s = 1` × `B`)
                        for (b, cache) in caches.iter_mut().enumerate() {
                            let LayerCache::DeltaNet {
                                conv_active,
                                recurrent_state,
                                ..
                            } = &mut cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched GDN layer cache slot".to_owned(),
                                ));
                            };
                            *conv_active = 1 - *conv_active;
                            self.pipes.gdn_step_only_typed(
                                batch,
                                q_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                k_v.subslice(b * gdn_qk_row_bytes, gdn_qk_row_bytes)?,
                                v_v.subslice(b * gdn_v_row_bytes, gdn_v_row_bytes)?,
                                g_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                beta_v.subslice(b * gdn_hv_f32_bytes, gdn_hv_f32_bytes)?,
                                recurrent_state.view(),
                                gdn_y_v.subslice(b * gdn_v_row_bytes, gdn_v_row_bytes)?,
                                recurrent_state.view(),
                                gdn_p_single,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                        }
                        batch.barrier()?;
                    }

                    // Stage 3: batched stateless `gdn_norm_gated` (`s = B`) when not fused above.
                    if !fused_norm {
                        self.pipes.gdn_norm_gated(
                            batch,
                            gdn_y_v,
                            in_proj_v,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            GdnParams { s, ..gdn_p_single },
                        )?;
                        batch.barrier()?;
                    }

                    // Batched `gdn.out_proj` (`s = B`)
                    gdn.encode_out_proj(&self.pipes, batch, attn_gated_v, block_out_v, s)?;
                    batch.barrier()?;
                }
                Mixer::Qsa(qsa) => {
                    let in_stride_bytes = (qsa.in_proj.out_dim() as usize) * 2;
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;

                    // Batched `qsa.in_proj` (`s = B`)
                    qsa.encode_in_proj(&self.pipes, batch, mixed_v, in_proj_v, s)?;
                    batch.barrier()?;

                    // Collect per-slot QSA params and determine which slots use sparse indexing.
                    let mut slot_qsa_params: Vec<(QsaParams, IndexerParams, bool)> =
                        Vec::with_capacity(b_usize);
                    let mut any_indexed = false;
                    for cache in caches.iter() {
                        let LayerCache::Qsa {
                            offset, max_ctx, ..
                        } = &cache.layers[li]
                        else {
                            return Err(EngineError::InvalidInput(
                                "mismatched QSA layer cache slot".to_owned(),
                            ));
                        };
                        let new_offset = *offset + 1;
                        let n_blocks = new_offset / r;
                        let use_indexed =
                            new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks;
                        any_indexed |= use_indexed;
                        let qsa_p = QsaParams {
                            s: 1,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: *offset,
                            max_ctx: *max_ctx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        let idx_p = IndexerParams {
                            s: 1,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r,
                            prev_offset: *offset,
                            n_blocks,
                            block_topk: tc.indexer_budget / r,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: idx_scale,
                        };
                        slot_qsa_params.push((qsa_p, idx_p, use_indexed));
                    }

                    // Fast pointer-table dense QSA path (`!any_indexed`): 3 launches total with
                    // invariant uniforms (zero per-step CUDA Graph node mutations!).
                    if !any_indexed && let Some((st_v, layer_offs, _)) = slot_table {
                        let qsa_slots_v =
                            st_v.subslice(layer_offs[li], b_usize * QSA_SLOT_DESC_BYTES)?;
                        let qsa_p_batched = QsaParams {
                            s,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: 0,
                            max_ctx: 0,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        let idx_p_batched = IndexerParams {
                            s,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r,
                            prev_offset: 0,
                            n_blocks: 0,
                            block_topk: tc.indexer_budget / r,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: idx_scale,
                        };
                        self.pipes.qsa_indexer_update_batched(
                            batch,
                            in_proj_v,
                            qsa.idx_k_norm.view(),
                            qsa_slots_v,
                            idx_p_batched,
                        )?;
                        self.pipes.qsa_qk_rope_kv_batched(
                            batch,
                            in_proj_v,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v,
                            qsa_slots_v,
                            qsa_p_batched,
                        )?;
                        batch.barrier()?;
                        self.pipes.qsa_dense_sdpa_gated_batched(
                            batch,
                            q_v,
                            in_proj_v,
                            qsa_slots_v,
                            attn_gated_v,
                            qsa_p_batched,
                        )?;
                        batch.barrier()?;
                        for cache in caches.iter_mut() {
                            if let LayerCache::Qsa { offset, .. } = &mut cache.layers[li] {
                                *offset = offset.saturating_add(1);
                            }
                        }
                    } else {
                        // Stage 1: concurrent `qsa_indexer_update` + `qsa_qk_rope_kv` (+ `prep_q`
                        // for indexed slots) across all `0..B`!
                        for (b, (cache, &(qsa_p, idx_p, use_indexed))) in
                            caches.iter().zip(slot_qsa_params.iter()).enumerate()
                        {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                pending_k,
                                block_keys,
                                ..
                            } = &cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA layer cache slot".to_owned(),
                                ));
                            };
                            let ip_b = in_proj_v.subslice(b * in_stride_bytes, in_stride_bytes)?;
                            self.pipes.qsa_indexer_update(
                                batch,
                                ip_b,
                                qsa.idx_k_norm.view(),
                                pending_k.view(),
                                block_keys.view(),
                                idx_p,
                            )?;
                            self.pipes.qsa_qk_rope_kv(
                                batch,
                                ip_b,
                                qsa.q_norm.view(),
                                qsa.k_norm.view(),
                                q_v.subslice(b * qsa_q_row_bytes, qsa_q_row_bytes)?,
                                k_cache.view(),
                                v_cache.view(),
                                qsa_p,
                            )?;
                            if use_indexed {
                                self.pipes.qsa_indexer_prep_q(
                                    batch,
                                    ip_b,
                                    qsa.idx_q_norm.view(),
                                    q_idx_v.subslice(b * idx_q_row_bytes, idx_q_row_bytes)?,
                                    idx_p,
                                )?;
                            }
                        }
                        batch.barrier()?;

                        // Optional Stage 2a/2b for long-context sparse-indexed slots
                        if any_indexed {
                            for (b, (cache, &(_, idx_p, use_indexed))) in
                                caches.iter().zip(slot_qsa_params.iter()).enumerate()
                            {
                                if !use_indexed {
                                    continue;
                                }
                                let LayerCache::Qsa { block_keys, .. } = &cache.layers[li] else {
                                    continue;
                                };
                                self.pipes.qsa_indexer_score(
                                    batch,
                                    q_idx_v.subslice(b * idx_q_row_bytes, idx_q_row_bytes)?,
                                    block_keys.view(),
                                    scores_v
                                        .subslice(b * idx_scores_row_bytes, idx_scores_row_bytes)?,
                                    idx_p,
                                )?;
                            }
                            batch.barrier()?;
                            for (b, &(_, idx_p, use_indexed)) in slot_qsa_params.iter().enumerate()
                            {
                                if !use_indexed {
                                    continue;
                                }
                                self.pipes.qsa_indexer_topk(
                                    batch,
                                    scores_v
                                        .subslice(b * idx_scores_row_bytes, idx_scores_row_bytes)?,
                                    tok_idx_v.subslice(b * idx_tok_row_bytes, idx_tok_row_bytes)?,
                                    idx_p,
                                )?;
                            }
                            batch.barrier()?;
                        }

                        // Stage 3: concurrent per-slot SDPA (`dense` or `indexed`) + advance offset
                        for (b, (cache, &(qsa_p, idx_p, use_indexed))) in
                            caches.iter_mut().zip(slot_qsa_params.iter()).enumerate()
                        {
                            let LayerCache::Qsa {
                                k_cache,
                                v_cache,
                                offset,
                                ..
                            } = &mut cache.layers[li]
                            else {
                                return Err(EngineError::InvalidInput(
                                    "mismatched QSA layer cache slot".to_owned(),
                                ));
                            };
                            let ip_b = in_proj_v.subslice(b * in_stride_bytes, in_stride_bytes)?;
                            let q_b = q_v.subslice(b * qsa_q_row_bytes, qsa_q_row_bytes)?;
                            let ag_b =
                                attn_gated_v.subslice(b * qsa_q_row_bytes, qsa_q_row_bytes)?;
                            if use_indexed {
                                self.pipes.qsa_indexed_sdpa_only(
                                    batch,
                                    q_b,
                                    k_cache.view(),
                                    v_cache.view(),
                                    ip_b,
                                    tok_idx_v.subslice(b * idx_tok_row_bytes, idx_tok_row_bytes)?,
                                    ag_b,
                                    qsa_p,
                                    idx_p,
                                )?;
                            } else {
                                self.pipes.qsa_dense_sdpa_gated_only(
                                    batch,
                                    q_b,
                                    k_cache.view(),
                                    v_cache.view(),
                                    ip_b,
                                    ag_b,
                                    qsa_p,
                                )?;
                            }
                            *offset = offset.saturating_add(1);
                        }
                        batch.barrier()?;
                    }

                    // Batched `qsa.o_proj` (`s = B`)
                    qsa.encode_o_proj(&self.pipes, batch, attn_gated_v, block_out_v, s)?;
                    batch.barrier()?;
                }
            }

            // MLP Hyper-Connection (`s = B`)
            let mlp_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
                &self.pipes,
                &layer.mlp_hc,
                h_view,
                h_alt_view,
                Some(PendingInject::Bf16(block_out_v, pending_inj)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                mlp_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = mlp_inj;
            has_pending = true;

            // End-to-End Fused 256-Expert MoE + Shared Expert (`s = B`, grouped MoE when `B >= 8`)
            pending_is_f32 = encode_moe_block(batch, &self.pipes, tc, &layer.mlp, scratch, s)?;
        }

        for cache in caches.iter_mut() {
            cache.processed_tokens = cache.processed_tokens.saturating_add(1);
        }

        // 3. Batched Final Hyper-Connection + `lm_head` (`s = B`)
        let final_h = encode_hc_block(
            batch,
            &self.pipes,
            &self.final_hc,
            h_view,
            h_alt_view,
            Some(if pending_is_f32 {
                PendingInject::F32(moe_accum_v, pending_inj)
            } else {
                PendingInject::Bf16(block_out_v, pending_inj)
            }),
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            HcNormParams {
                s,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        let _ = final_h;

        self.lm_head
            .encode_matmul(&self.pipes, batch, mixed_v, logits_v, s)?;
        batch.barrier()?;

        self.encode_batched_logits_sampling(batch, scratch, logits_v, out_tok_ids, out_probs, slots)
    }

    /// Encodes batched GPU sampling over `logits_v [B, active_vocab]` (shared by
    /// `encode_batched_decode_step_inner` and `prefill_batched_sampled`).
    fn encode_batched_logits_sampling(
        &self,
        batch: &mut B::Batch,
        scratch: &Scratch<B>,
        logits_v: B::View<'_>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        slots: &[BatchedSlotSampling<'_, B>],
    ) -> Result<()> {
        let b_usize = slots.len();
        let s = u32::try_from(b_usize).map_err(|_| {
            EngineError::InvalidInput(format!("batch size {b_usize} overflows u32"))
        })?;
        let tc = &self.config.text_config;
        let a = &scratch.arena;

        // 4. Batched GPU Sampling:
        //    - Fast path: all slots greedy with no penalties/grammar -> ONE `argmax_bf16_mapped`!
        //    - General path: concurrent per-slot BF16->F32/grammar/penalties + per-slot argmax or
        //      Top-P on disjoint logit rows.
        let active_v = self.active_vocab();
        let c2o = self.vocab_c2o();
        let all_pure_greedy = slots.iter().all(|slot| {
            slot.sampling.is_greedy()
                && slot.grammar_mask.is_none()
                && !(slot.sampling.has_penalties()
                    && slot.penalty_bufs.as_ref().is_some_and(|(_, _, n)| *n > 0))
        });
        if all_pure_greedy {
            self.pipes
                .argmax_bf16_mapped(batch, logits_v, out_tok_ids, c2o, s, active_v)?;
            batch.barrier()?;
            return Ok(());
        }

        let logits_bf16_row_bytes = (active_v as usize) * 2;
        let logits_f32_row_bytes = (active_v as usize) * 4;
        let logits_f32_v = a.view(scratch.logits_f32)?;
        let prob_base = match out_probs {
            Some(v) => B::reborrow(v),
            None => a.view(scratch.sample_probs_dummy)?,
        };

        let mut slot_needs_f32 = vec![false; b_usize];
        let mut any_f32 = false;
        let mut any_penalties = false;
        for (b, slot) in slots.iter().enumerate() {
            let has_pen = slot.sampling.has_penalties()
                && slot.penalty_bufs.as_ref().is_some_and(|(_, _, n)| *n > 0);
            let need_f32 = slot.grammar_mask.is_some() || has_pen;
            slot_needs_f32[b] = need_f32;
            any_f32 |= need_f32;
            any_penalties |= has_pen;
        }

        if any_f32 {
            for (b, slot) in slots.iter().enumerate() {
                if !slot_needs_f32[b] {
                    continue;
                }
                let lb = logits_v.subslice(b * logits_bf16_row_bytes, logits_bf16_row_bytes)?;
                let lf = logits_f32_v.subslice(b * logits_f32_row_bytes, logits_f32_row_bytes)?;
                let (mask_v, has_mask, mask_words) = match slot.grammar_mask.as_ref() {
                    Some((mv, mw)) => (B::reborrow(*mv), true, *mw),
                    None => (B::reborrow(lb), false, 0),
                };
                self.pipes.logits_bf16_to_f32_mask_mapped(
                    batch, lb, mask_v, lf, c2o, 1, active_v, has_mask, mask_words,
                )?;
            }
            batch.barrier()?;
        }

        if any_penalties {
            for (b, slot) in slots.iter().enumerate() {
                if let Some((ids_v, cnts_v, unique_n)) = slot.penalty_bufs.as_ref()
                    && *unique_n > 0
                    && slot.sampling.has_penalties()
                {
                    let lf =
                        logits_f32_v.subslice(b * logits_f32_row_bytes, logits_f32_row_bytes)?;
                    self.pipes.logits_apply_penalties(
                        batch,
                        lf,
                        B::reborrow(*ids_v),
                        B::reborrow(*cnts_v),
                        1,
                        active_v,
                        *unique_n,
                        slot.sampling.repetition_penalty,
                        slot.sampling.presence_penalty,
                        slot.sampling.frequency_penalty,
                    )?;
                }
            }
            batch.barrier()?;
        }

        for (b, slot) in slots.iter().enumerate() {
            let out_id_b = out_tok_ids.subslice(b * 4, 4)?;
            let prob_b = prob_base.subslice(b * 4, 4)?;
            if slot_needs_f32[b] {
                let lf = logits_f32_v.subslice(b * logits_f32_row_bytes, logits_f32_row_bytes)?;
                self.pipes.sample_top_p_mapped(
                    batch,
                    lf,
                    out_id_b,
                    prob_b,
                    c2o,
                    slot.sampling.to_gpu_params_full(
                        1,
                        active_v,
                        tc.vocab_size,
                        true,
                        slot.step_seed,
                    ),
                )?;
            } else if slot.sampling.is_greedy() {
                let lb = logits_v.subslice(b * logits_bf16_row_bytes, logits_bf16_row_bytes)?;
                self.pipes
                    .argmax_bf16_single_block_mapped(batch, lb, out_id_b, c2o, 1, active_v)?;
            } else {
                let lb = logits_v.subslice(b * logits_bf16_row_bytes, logits_bf16_row_bytes)?;
                self.pipes.sample_top_p_mapped(
                    batch,
                    lb,
                    out_id_b,
                    prob_b,
                    c2o,
                    slot.sampling.to_gpu_params_full(
                        1,
                        active_v,
                        tc.vocab_size,
                        false,
                        slot.step_seed,
                    ),
                )?;
            }
        }
        batch.barrier()?;
        Ok(())
    }

    /// Allocates reusable GPU verify-trace rollback buffers for speculative depth `max_m = K + 1`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_verify_trace(&self, max_m: u32) -> Result<VerifyTrace<B>> {
        VerifyTrace::new_with_gdn_dtype(
            &*self.ctx,
            &self.config.text_config,
            max_m,
            self.gdn_state_dtype,
        )
    }

    /// Encodes a complete 40-layer forward pass + final HC mixer + `lm_head` + `gpu_argmax_bf16`
    /// into ONE single `B::Batch` (`MTLComputeCommandEncoder`) with ZERO heap allocations!
    ///
    /// # Errors
    ///
    /// Propagates encoder or buffer view errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_and_argmax(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        out_tok_ids: B::View<'_>,
        last_only: bool,
    ) -> Result<()> {
        self.encode_forward_core(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            None,
            None,
            out_tok_ids,
            None,
            SamplingConfig::default(),
            0,
            None,
            None,
            last_only,
        )
    }

    /// Full-featured 40-layer forward + sampling pass supporting:
    /// - Optional [`VerifyTrace`] (for zero-copy MTP verify & `~0.35 ms` partial rollback)
    /// - Optional `save_h_out` (captures post-layer-39 4-stream hidden state `[S, 8192]` for MTP)
    /// - Greedy argmax OR GPU Top-P/Top-K/Min-P/Temperature sampling + penalties + `llguidance`
    ///   grammar bitmask!
    ///
    /// # Errors
    ///
    /// Propagates GPU encoder or cache-overflow errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_core(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
    ) -> Result<()> {
        self.encode_forward_impl(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_impl(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
    ) -> Result<()> {
        self.encode_forward_with_verify(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_with_verify(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        dflash_leviathan: Option<DFlashLeviathanViews<'_, B>>,
    ) -> Result<()> {
        if cache.gdn_state_dtype != self.gdn_state_dtype {
            return Err(EngineError::InvalidInput(format!(
                "ModelCache gdn_state_dtype ({:?}) does not match Qwen4Model gdn_state_dtype \
                 ({:?})",
                cache.gdn_state_dtype, self.gdn_state_dtype
            )));
        }
        self.encode_forward_with_verify_tree(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            dflash_leviathan,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn encode_forward_with_verify_tree(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        dflash_leviathan: Option<DFlashLeviathanViews<'_, B>>,
        dflash_tree_sample: Option<DFlashTreeSampleViews<'_, B>>,
        spec_tree: Option<SpecTreeMetaW8>,
    ) -> Result<()> {
        self.encode_forward_with_verify_tree_mm(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            trace,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            dflash_leviathan,
            dflash_tree_sample,
            spec_tree,
            None,
        )
    }

    /// Multimodal chunk prefill forward pass (`clade:DES-508`): injects visual embeddings into
    /// `h_stream` and drives QSA attention & sparse indexer with exact 3D Interleaved MRoPE.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_multimodal_chunk(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        mm: MultimodalChunkInput<'_, B>,
    ) -> Result<()> {
        self.encode_forward_with_verify_tree_mm(
            batch,
            token_ids,
            s,
            cache,
            scratch,
            None,
            save_h_out,
            out_tok_ids,
            out_probs,
            sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
            last_only,
            compute_logits,
            dflash_capture,
            None,
            None,
            None,
            Some(mm),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn encode_forward_with_verify_tree_mm(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        trace: Option<&VerifyTrace<B>>,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        dflash_leviathan: Option<DFlashLeviathanViews<'_, B>>,
        dflash_tree_sample: Option<DFlashTreeSampleViews<'_, B>>,
        spec_tree: Option<SpecTreeMetaW8>,
        mm: Option<MultimodalChunkInput<'_, B>>,
    ) -> Result<()> {
        if s == 0 || s > scratch.max_s {
            return Err(EngineError::InvalidInput(format!(
                "sequence length s={s} exceeds scratch.max_s={}",
                scratch.max_s
            )));
        }
        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr
            .checked_add(hc)
            .ok_or_else(|| EngineError::InvalidConfig("hc lowrank + hc overflow".to_owned()))?;
        let hc_d = hc
            .checked_mul(d)
            .ok_or_else(|| EngineError::InvalidConfig("hc * hidden_size overflow".to_owned()))?;
        let s_hc_d = s.checked_mul(hc_d).ok_or_else(|| {
            EngineError::InvalidInput(format!("s * hc * d overflow: s={s}, hc_d={hc_d}"))
        })?;
        let a = &scratch.arena;

        let mut h_view = a.view(scratch.h_stream)?;
        let mut h_alt_view = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let gdn_y_v = a.view(scratch.gdn_y)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let logits_v = a.view(scratch.logits)?;

        struct PendingBatchGuard<P: PendingWork>(Option<P>);
        impl<P: PendingWork> PendingBatchGuard<P> {
            fn wait(mut self) -> Result<()> {
                if let Some(p) = self.0.take() {
                    p.wait()?;
                }
                Ok(())
            }
        }
        impl<P: PendingWork> Drop for PendingBatchGuard<P> {
            fn drop(&mut self) {
                if let Some(p) = self.0.take() {
                    let _ = p.wait();
                }
            }
        }

        // 1. Quantized Embedding Lookup + 4-Stream HC Tile -> h_stream[S, HC*D]
        let entered_with_prior_dispatches = batch.dispatch_count() > 0;
        // Overlap Layer-0 GPU execution with CPU Layer-1 Disk PLE `pread` lookup on standalone
        // solo/short passes (`!entered_with_prior_dispatches && s <= 4`): commit Layer 0
        // asynchronously right before `disk.encode_lookup_solo` so GPU runs Layer 0 concurrently
        // while CPU hashes/reads Layer-1 PLE and encodes Layers 1..39. Skip for:
        // - prior GPU dispatches (e.g. MTP draft+verify) to avoid extra sync round-trips,
        // - prefill chunks (`s > 4`) where Layer-0 GPU time >> CPU encode time (waiting on
        //   `pending_l0` before returning `batch` would introduce a GPU idle bubble),
        // - paged MoE / paged KV sessions where mid-pass flushes would contend for the 2 Metal 4
        //   command slots while `pending_l0` holds one slot.
        let overlap_disk_ple_l1 = !entered_with_prior_dispatches
            && s <= 4
            && spec_tree.is_none()
            && !self.has_expert_cache()
            && !cache.is_paged()
            && self.layers.first().is_some_and(|l| l.ple.is_none())
            && self
                .layers
                .get(1)
                .and_then(|l| l.ple.as_ref())
                .is_some_and(|p| matches!(p.table.active_ref(), PleTableRef::Disk(_)));
        let mut pending_l0: PendingBatchGuard<<B::Batch as CommandList>::Pending> =
            PendingBatchGuard(None);
        self.pipes.embedding_tile(
            batch,
            token_ids,
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            h_view,
            EmbedParams {
                s,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.barrier()?;
        if let Some(mm_in) = mm
            && let Some((vis_embeds, vis_slots, num_vis)) = mm_in.vis_scatter
            && num_vis > 0
        {
            self.pipes.vision_scatter_hc_tile(
                batch,
                vis_embeds,
                vis_slots,
                h_view,
                VisionScatterParams { num_vis, d, hc, s },
            )?;
            batch.barrier()?;
        }

        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let mut has_pending = false;
        let mut pending_is_f32 = false;
        let mut pending_inj = inj_a_v;

        // 2. All 40 Decoder Layers inside ONE concurrent command list (splitting only when a
        //    `PagedQ4Nvme` layer has spilled cold pages to NVMe)!
        let rope_delta = cache.rope_delta;
        let straddle_anchor = (cache.pending_pos_0_block, cache.pending_pos_0);
        let mm_qsa = mm.map(|m| m.qsa);
        if (mm_qsa.is_some() || rope_delta != 0) && cache.is_paged() {
            return Err(EngineError::InvalidInput(
                "multimodal MRoPE / rope_delta requires contiguous LayerCache::Qsa; paged KV \
                 caches are not supported for vision sessions"
                    .to_owned(),
            ));
        }
        let host_tok_idx_buf = &mut cache.host_tok_idx_buf;
        let q4_accum_buf = &mut cache.q4_accum_buf;
        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            // Optional Layer-1 PLE block
            if let Some(ref ple) = layer.ple {
                // Concurrent: `[hc_inject_add || ple_hash_lookup]`!
                if has_pending {
                    let mix_p = HcMixParams {
                        s,
                        hc,
                        d,
                        lowrank: lr,
                        down_dim,
                        emit_inject: 0,
                    };
                    if pending_is_f32 {
                        self.pipes.hc_inject_add_f32(
                            batch,
                            h_view,
                            moe_accum_v,
                            pending_inj,
                            mix_p,
                        )?;
                    } else {
                        self.pipes
                            .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
                    }
                    has_pending = false;
                    pending_is_f32 = false;
                }
                let LayerCache::DeltaNet {
                    ple_conv_state: Some(ple_cs),
                    ple_ngram_tail: Some(ple_nt),
                    ple_active,
                    ..
                } = lcache
                else {
                    return Err(EngineError::InvalidInput(
                        "missing PLE cache state on PLE layer".to_owned(),
                    ));
                };
                let cur_p = *ple_active;
                let nxt_p = 1 - cur_p;
                let ple_emb_v = a.view(scratch.ple_emb)?;
                let ple_key_v = a.view(scratch.ple_key)?;
                let ple_val_v = a.view(scratch.ple_val)?;
                let ple_gated_v = a.view(scratch.ple_gated)?;
                let ple_cin_v = trace
                    .map(|tr| tr.ple_conv_in.view())
                    .unwrap_or(a.view(scratch.ple_conv_in)?);

                match ple.table.active_ref() {
                    PleTableRef::Resident(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        ..
                    }) => {
                        let ple_hash_p = PleHashParams {
                            s,
                            ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                            heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                            num_heads: ple.num_heads,
                            head_dim: ple.head_dim,
                            bits: ple.bits,
                            group_size: ple.group_size,
                            _pad0: 0,
                            eos_token_id: i64::from(self.eos_token_id),
                            weight_scale: 1.0,
                            _pad1: 0,
                        };
                        if let Some(tree) = spec_tree {
                            self.pipes.ple_hash_lookup_tree_w8(
                                batch,
                                ple_nt[cur_p].view(),
                                token_ids,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v,
                                ple_hash_p,
                                tree,
                            )?;
                        } else {
                            self.pipes.ple_hash_lookup(
                                batch,
                                ple_nt[cur_p].view(),
                                token_ids,
                                mults.view(),
                                head_sizes.view(),
                                head_row_offs.view(),
                                table_w.view(),
                                table_s.view(),
                                table_b.view(),
                                ple_emb_v,
                                ple_nt[nxt_p].view(),
                                ple_hash_p,
                            )?;
                        }
                    }
                    PleTableRef::Disk(disk) => {
                        let [p0, p1] = ple_nt;
                        let (nt_cur, nt_nxt) = if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                        if let Some(tree) = spec_tree {
                            disk.encode_lookup_solo_tree_w8(
                                &*self.ctx,
                                batch,
                                &self.pipes,
                                nt_cur,
                                token_ids,
                                i64::from(self.eos_token_id),
                                ple_emb_v,
                                tree,
                                entered_with_prior_dispatches,
                            )?;
                        } else {
                            let flush_here = if overlap_disk_ple_l1 && li == 1 {
                                pending_l0.0 = Some(
                                    std::mem::replace(batch, self.begin_decode_batch()?)
                                        .commit_async(),
                                );
                                false
                            } else {
                                entered_with_prior_dispatches
                            };
                            disk.encode_lookup_solo(
                                &*self.ctx,
                                batch,
                                &self.pipes,
                                nt_cur,
                                nt_nxt,
                                token_ids,
                                s,
                                i64::from(self.eos_token_id),
                                ple_emb_v,
                                flush_here,
                            )?;
                        }
                    }
                }
                batch.barrier()?;
                // Concurrent: `[ple.key_proj || ple.value_proj]`!
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.key_proj.as_view(), ple_key_v, s)?;
                self.pipes
                    .qmv_or_qmm(batch, ple_emb_v, ple.value_proj.as_view(), ple_val_v, s)?;
                batch.barrier()?;
                let ple_gate_p = PleGateParams {
                    s,
                    hc,
                    d,
                    conv_k: tc.ple_conv_kernel_size,
                    dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                    eps: tc.rms_norm_eps,
                };
                if let Some(tree) = spec_tree {
                    self.pipes.ple_gate_and_conv_tree_w8(
                        batch,
                        ple_key_v,
                        ple_val_v,
                        h_view,
                        ple.norm_key.view(),
                        ple.norm_query.view(),
                        ple.norm_conv.view(),
                        ple.conv_w.view(),
                        ple_cs[cur_p].view(),
                        ple_gated_v,
                        ple_cin_v,
                        ple_gate_p,
                        tree,
                    )?;
                } else {
                    self.pipes.ple_gate_and_conv(
                        batch,
                        ple_key_v,
                        ple_val_v,
                        h_view,
                        ple.norm_key.view(),
                        ple.norm_query.view(),
                        ple.norm_conv.view(),
                        ple.conv_w.view(),
                        ple_cs[cur_p].view(),
                        ple_cs[nxt_p].view(),
                        ple_gated_v,
                        ple_cin_v,
                        ple_gate_p,
                    )?;
                    *ple_active = nxt_p;
                }
                batch.barrier()?;
            }

            // Attention Hyper-Connection (fusing previous MLP's deferred inject into norm!)
            let next_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
                &self.pipes,
                &layer.attn_hc,
                h_view,
                h_alt_view,
                if has_pending {
                    Some(if pending_is_f32 {
                        PendingInject::F32(moe_accum_v, pending_inj)
                    } else {
                        PendingInject::Bf16(block_out_v, pending_inj)
                    })
                } else {
                    None
                },
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                next_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = next_inj;

            // Optional DFlash2 target feature capture: layer `li`'s `attn_hc` mixed output is
            // the post-layer hidden feature for target layer `li - 1` (`clade:RES-236`).
            if li > 0
                && let Some((cap_ids, cap_dst)) = dflash_capture
                && let Some(cap_idx) = cap_ids.iter().position(|&id| id + 1 == li)
            {
                self.pipes.dflash_capture_slice_bf16(
                    batch,
                    mixed_v,
                    cap_dst,
                    DFlashCaptureParams {
                        s,
                        d,
                        num_captures: cap_ids.len() as u32,
                        cap_idx: cap_idx as u32,
                    },
                )?;
            }

            // Sequence Mixer (Gated DeltaNet or QSA) -> block_out[S, D]
            match (&layer.mixer, lcache) {
                (
                    Mixer::Gdn(gdn),
                    LayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        ..
                    },
                ) => {
                    let gtr = trace.and_then(|tr| tr.gdn.get(li).and_then(Option::as_ref));
                    let ip_dst = gtr.map_or(in_proj_v, |t| t.in_proj.view());
                    let q_dst = gtr.map_or(q_v, |t| t.q.view());
                    let k_dst = gtr.map_or(k_v, |t| t.k.view());
                    let v_dst = gtr.map_or(v_v, |t| t.v.view());
                    let g_dst = gtr.map_or(g_v, |t| t.g.view());
                    let b_dst = gtr.map_or(beta_v, |t| t.beta.view());

                    gdn.encode_in_proj(&self.pipes, batch, mixed_v, ip_dst, s)?;
                    batch.barrier()?;
                    let cur_c = *conv_active;
                    let nxt_c = 1 - cur_c;
                    // Single-copy `recurrent_state`: in-place during non-verify, staged into
                    // `gtr.rec_next` during speculative verify (`clade:RFC-69`)!
                    let rec_out = gtr.map_or_else(|| recurrent_state.view(), |t| t.rec_next.view());
                    let gdn_p = GdnParams {
                        s,
                        hk: tc.linear_num_key_heads,
                        hv: tc.linear_num_value_heads,
                        d: tc.linear_key_head_dim,
                        conv_k: tc.linear_conv_kernel_dim,
                        in_stride: gdn.in_proj.out_dim(),
                        z_off: gdn.splits[0],
                        b_off: gdn.splits[1],
                        a_off: gdn.splits[2],
                        use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                        eps: tc.rms_norm_eps,
                    };
                    if let Some(tree) = spec_tree {
                        self.pipes.gdn_pre_gbeta_tree_w8(
                            batch,
                            ip_dst,
                            conv_state[cur_c].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            gdn_p,
                            tree,
                        )?;
                        batch.barrier()?;
                        self.pipes.gdn_step_tree_w8(
                            batch,
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            recurrent_state.view(),
                            gdn_y_v,
                            gdn_p,
                            tree,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        batch.barrier()?;
                        self.pipes.gdn_norm_gated(
                            batch,
                            gdn_y_v,
                            ip_dst,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            gdn_p,
                        )?;
                    } else if self.gdn_state_dtype.is_compact() {
                        self.pipes.gdn_pre_gbeta(
                            batch,
                            ip_dst,
                            conv_state[cur_c].view(),
                            conv_state[nxt_c].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            gdn_p,
                        )?;
                        batch.barrier()?;
                        self.pipes.gdn_step_and_norm_gated_typed(
                            batch,
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            recurrent_state.view(),
                            gdn_y_v,
                            rec_out,
                            ip_dst,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            gdn_p,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                        *conv_active = nxt_c;
                    } else {
                        self.pipes.gdn_core(
                            batch,
                            ip_dst,
                            conv_state[cur_c].view(),
                            conv_state[nxt_c].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            recurrent_state.view(),
                            rec_out,
                            q_dst,
                            k_dst,
                            v_dst,
                            g_dst,
                            b_dst,
                            gdn_y_v,
                            attn_gated_v,
                            gdn_p,
                        )?;
                        *conv_active = nxt_c;
                    }
                    batch.barrier()?;
                    gdn.encode_out_proj(&self.pipes, batch, attn_gated_v, block_out_v, s)?;
                    batch.barrier()?;
                }
                (Mixer::Qsa(qsa), qcache) => {
                    if let (Some(tree), Some(saved_idx_k)) = (
                        spec_tree,
                        trace.and_then(|tr| tr.qsa_idx_k.get(li).and_then(Option::as_ref)),
                    ) {
                        encode_qsa_block_tree_w8(
                            batch,
                            &self.pipes,
                            tc,
                            qsa,
                            qcache,
                            scratch,
                            saved_idx_k.view(),
                            s,
                            tree,
                        )?;
                    } else if matches!(
                        qcache,
                        LayerCache::QsaPagedQ4 {
                            cold_store: Some(_),
                            ..
                        }
                    ) {
                        encode_qsa_block_nvme(
                            &*self.ctx,
                            batch,
                            &self.pipes,
                            tc,
                            qsa,
                            qcache,
                            scratch,
                            host_tok_idx_buf,
                            q4_accum_buf,
                            s,
                        )?;
                    } else {
                        encode_qsa_block_with_mrope(
                            batch,
                            &self.pipes,
                            tc,
                            qsa,
                            qcache,
                            scratch,
                            s,
                            rope_delta,
                            straddle_anchor,
                            mm_qsa,
                        )?;
                    }
                }
                _ => {
                    return Err(EngineError::InvalidInput(
                        "mismatched layer mixer and cache slot".to_owned(),
                    ));
                }
            }

            // MLP Hyper-Connection (fusing attention's deferred inject into norm!)
            let mlp_inj = if pending_inj == inj_a_v {
                inj_b_v
            } else {
                inj_a_v
            };
            let next_h = encode_hc_block(
                batch,
                &self.pipes,
                &layer.mlp_hc,
                h_view,
                h_alt_view,
                Some(PendingInject::Bf16(block_out_v, pending_inj)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                mlp_inj,
                norm_p,
                lr,
            )?;
            if next_h == h_alt_view {
                std::mem::swap(&mut h_view, &mut h_alt_view);
            }
            pending_inj = mlp_inj;
            has_pending = true;

            // End-to-End Fused 256-Expert MoE + Shared Expert -> block_out[S, D] / moe_accum_f32
            pending_is_f32 = if let (MoeRoutedWeights::Paged { layer_idx }, Some(ec)) =
                (&layer.mlp.routed, &self.expert_cache)
            {
                encode_moe_block_paged(
                    &*self.ctx,
                    batch,
                    &self.pipes,
                    tc,
                    &layer.mlp,
                    scratch,
                    s,
                    *layer_idx,
                    ec,
                )?;
                false
            } else {
                encode_moe_block(batch, &self.pipes, tc, &layer.mlp, scratch, s)?
            };
        }
        cache.processed_tokens = cache.processed_tokens.saturating_add(s);

        let final_cap_slot = dflash_capture.and_then(|(cap_ids, cap_dst)| {
            cap_ids
                .iter()
                .position(|&id| id + 1 == self.layers.len())
                .map(|slot| (cap_ids.len() as u32, slot as u32, cap_dst))
        });

        // Fast exit for non-last prefill chunks & `prefill_only` (`clade:RFC-69`):
        // skip `final_hc + lm_head + argmax` completely (unless DFlash2 captures the final layer)!
        if !compute_logits {
            if let Some((num_captures, cap_idx, cap_dst)) = final_cap_slot {
                let pend = if pending_is_f32 {
                    PendingInject::F32(moe_accum_v, pending_inj)
                } else {
                    PendingInject::Bf16(block_out_v, pending_inj)
                };
                let final_h = encode_hc_block(
                    batch,
                    &self.pipes,
                    &self.final_hc,
                    h_view,
                    h_alt_view,
                    Some(pend),
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    inj_a_v,
                    HcNormParams {
                        s,
                        hc,
                        d,
                        eps: tc.rms_norm_eps,
                    },
                    lr,
                )?;
                if final_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                self.pipes.dflash_capture_slice_bf16(
                    batch,
                    mixed_v,
                    cap_dst,
                    DFlashCaptureParams {
                        s,
                        d,
                        num_captures,
                        cap_idx,
                    },
                )?;
                if let Some(h_dst) = save_h_out {
                    self.pipes
                        .copy_bf16_slice(batch, h_view, h_dst, 0, 0, s_hc_d)?;
                }
                pending_l0.wait()?;
                return Ok(());
            }
            if let Some(h_dst) = save_h_out {
                let mix_p = HcMixParams {
                    s,
                    hc,
                    d,
                    lowrank: lr,
                    down_dim,
                    emit_inject: 0,
                };
                if pending_is_f32 {
                    self.pipes
                        .hc_inject_add_f32(batch, h_view, moe_accum_v, pending_inj, mix_p)?;
                } else {
                    self.pipes
                        .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
                }
                batch.barrier()?;
                self.pipes
                    .copy_bf16_slice(batch, h_view, h_dst, 0, 0, s_hc_d)?;
                batch.barrier()?;
            }
            pending_l0.wait()?;
            return Ok(());
        }

        // 3. Final Hyper-Connection Mixer + Optional 4-Stream Hidden Capture + lm_head
        let pending_for_final = if save_h_out.is_some() && last_only && s > 1 {
            let mix_p = HcMixParams {
                s,
                hc,
                d,
                lowrank: lr,
                down_dim,
                emit_inject: 0,
            };
            if pending_is_f32 {
                self.pipes
                    .hc_inject_add_f32(batch, h_view, moe_accum_v, pending_inj, mix_p)?;
            } else {
                self.pipes
                    .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
            }
            batch.barrier()?;
            false
        } else {
            true
        };

        let effective_last_only = last_only && final_cap_slot.is_none();
        let (proj_s, h_tail, h_alt_tail, pending_tail) = if effective_last_only && s > 1 {
            let tail_err =
                || EngineError::InvalidInput("final tail subslice byte offset overflow".to_owned());
            let last = s.saturating_sub(1) as usize;
            let hc_d_bytes = (hc_d as usize).checked_mul(2).ok_or_else(tail_err)?;
            let d_bytes = (d as usize).checked_mul(2).ok_or_else(tail_err)?;
            let d_f32_bytes = (d as usize).checked_mul(4).ok_or_else(tail_err)?;
            let hc_bytes = (hc as usize).checked_mul(2).ok_or_else(tail_err)?;
            let inj_tail =
                pending_inj.subslice(last.checked_mul(hc_bytes).ok_or_else(tail_err)?, hc_bytes)?;
            let pend = if pending_is_f32 {
                PendingInject::F32(
                    moe_accum_v.subslice(
                        last.checked_mul(d_f32_bytes).ok_or_else(tail_err)?,
                        d_f32_bytes,
                    )?,
                    inj_tail,
                )
            } else {
                PendingInject::Bf16(
                    block_out_v
                        .subslice(last.checked_mul(d_bytes).ok_or_else(tail_err)?, d_bytes)?,
                    inj_tail,
                )
            };
            (
                1_u32,
                h_view.subslice(
                    last.checked_mul(hc_d_bytes).ok_or_else(tail_err)?,
                    hc_d_bytes,
                )?,
                h_alt_view.subslice(
                    last.checked_mul(hc_d_bytes).ok_or_else(tail_err)?,
                    hc_d_bytes,
                )?,
                pend,
            )
        } else {
            let pend = if pending_is_f32 {
                PendingInject::F32(moe_accum_v, pending_inj)
            } else {
                PendingInject::Bf16(block_out_v, pending_inj)
            };
            (s, h_view, h_alt_view, pend)
        };

        let final_h = encode_hc_block(
            batch,
            &self.pipes,
            &self.final_hc,
            h_tail,
            h_alt_tail,
            if pending_for_final {
                Some(pending_tail)
            } else {
                None
            },
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            HcNormParams {
                s: proj_s,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        if !(effective_last_only && s > 1) && final_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        if let Some((num_captures, cap_idx, cap_dst)) = final_cap_slot {
            self.pipes.dflash_capture_slice_bf16(
                batch,
                mixed_v,
                cap_dst,
                DFlashCaptureParams {
                    s: proj_s,
                    d,
                    num_captures,
                    cap_idx,
                },
            )?;
        }

        // Concurrent: `[copy h_view -> save_h_out || lm_head]`!
        if let Some(h_dst) = save_h_out {
            self.pipes
                .copy_bf16_slice(batch, h_view, h_dst, 0, 0, s_hc_d)?;
        }

        let (lm_in, lm_s) = if last_only && !effective_last_only && proj_s > 1 {
            let last_off = ((proj_s - 1) as usize) * (d as usize) * 2;
            (mixed_v.subslice(last_off, (d as usize) * 2)?, 1_u32)
        } else {
            (mixed_v, proj_s)
        };
        let proj_s = lm_s;

        // 4. GPU Sampling (Fused lm_head + Tile-Argmax for greedy S=1..=8, or full logits +
        //    Leviathan / Top-P / Penalties / Grammar Mask)
        let active_v = self.active_vocab();
        let c2o = self.vocab_c2o();
        let need_f32_preproc = grammar_mask.is_some()
            || (sampling.has_penalties() && penalty_bufs.is_some_and(|(_, _, n)| n > 0))
            || dflash_tree_sample.as_ref().is_some_and(|ts| {
                ts.tree_masks.is_some_and(|(_, _, bits)| bits != 0)
                    || ts.tree_delta_penalties.is_some()
            });
        if !need_f32_preproc
            && sampling.is_greedy()
            && dflash_leviathan.is_none()
            && dflash_tree_sample.is_none()
            && let LinearWeight::Raw(q) = &self.lm_head
            && self
                .pipes
                .prefer_fused_lm_head_argmax(proj_s, q.bits, active_v)
        {
            self.pipes.lm_head_argmax_affine(
                batch,
                lm_in,
                q.as_view(),
                out_tok_ids,
                c2o,
                proj_s,
            )?;
            batch.barrier()?;
            pending_l0.wait()?;
            return Ok(());
        }

        self.lm_head
            .encode_matmul(&self.pipes, batch, lm_in, logits_v, proj_s)?;
        batch.barrier()?;

        if let Some(mut ts) = dflash_tree_sample
            && proj_s >= 1
        {
            // V4-P2 / V5-P1 unified 3-pass exact tree verification (`W <= 8`):
            // - Plain BF16 fast path when no grammar mask and no penalties are active.
            // - F32 preprocessed path applying per-node `llguidance` bitmasks + base history
            //   penalties + exact ancestor-incremental tree penalties (works for both greedy
            //   `inv_temp == 0` and stochastic `inv_temp > 0`!).
            if need_f32_preproc {
                let logits_f32_v = a.view(scratch.logits_f32)?;
                if let Some((tm_v, mw, row_bits)) = ts.tree_masks {
                    self.pipes.logits_bf16_to_f32_tree_masks_mapped(
                        batch,
                        logits_v,
                        tm_v,
                        logits_f32_v,
                        c2o,
                        proj_s,
                        active_v,
                        row_bits,
                        mw,
                    )?;
                } else {
                    let (mask_v, has_mask, mask_words) = match grammar_mask {
                        Some((mv, mw)) => (B::reborrow(mv), true, mw),
                        None => (logits_v, false, 0),
                    };
                    self.pipes.logits_bf16_to_f32_mask_mapped(
                        batch,
                        logits_v,
                        mask_v,
                        logits_f32_v,
                        c2o,
                        proj_s,
                        active_v,
                        has_mask,
                        mask_words,
                    )?;
                }
                batch.barrier()?;
                if let Some((ids_v, cnts_v, unique_n)) = penalty_bufs
                    && unique_n > 0
                    && sampling.has_penalties()
                {
                    self.pipes.logits_apply_penalties(
                        batch,
                        logits_f32_v,
                        ids_v,
                        cnts_v,
                        proj_s,
                        active_v,
                        unique_n,
                        sampling.repetition_penalty,
                        sampling.presence_penalty,
                        sampling.frequency_penalty,
                    )?;
                    batch.barrier()?;
                }
                if let Some(delta_p) = ts.tree_delta_penalties {
                    self.pipes
                        .logits_apply_tree_delta_penalties(batch, logits_f32_v, delta_p)?;
                    batch.barrier()?;
                }
                ts.params.use_vocab_map |= 2;
                self.pipes.tree_verify_sample_w8(
                    batch,
                    logits_f32_v,
                    ts.slot_descs,
                    c2o,
                    out_tok_ids,
                    ts.params,
                )?;
            } else {
                self.pipes.tree_verify_sample_w8(
                    batch,
                    logits_v,
                    ts.slot_descs,
                    c2o,
                    out_tok_ids,
                    ts.params,
                )?;
            }
        } else if need_f32_preproc {
            let logits_f32_v = a.view(scratch.logits_f32)?;
            let (mask_v, has_mask, mask_words) = match grammar_mask {
                Some((mv, mw)) => (B::reborrow(mv), true, mw),
                None => (logits_v, false, 0),
            };
            self.pipes.logits_bf16_to_f32_mask_mapped(
                batch,
                logits_v,
                mask_v,
                logits_f32_v,
                c2o,
                proj_s,
                active_v,
                has_mask,
                mask_words,
            )?;
            batch.barrier()?;
            if let Some((ids_v, cnts_v, unique_n)) = penalty_bufs
                && unique_n > 0
                && sampling.has_penalties()
            {
                self.pipes.logits_apply_penalties(
                    batch,
                    logits_f32_v,
                    ids_v,
                    cnts_v,
                    proj_s,
                    active_v,
                    unique_n,
                    sampling.repetition_penalty,
                    sampling.presence_penalty,
                    sampling.frequency_penalty,
                )?;
                batch.barrier()?;
            }
            let prob_dst = match out_probs {
                Some(v) => B::reborrow(v),
                None => a.view(scratch.sample_probs_dummy)?,
            };
            self.pipes.sample_top_p_mapped(
                batch,
                logits_f32_v,
                out_tok_ids,
                prob_dst,
                c2o,
                sampling.to_gpu_params_full(proj_s, active_v, tc.vocab_size, true, step_seed),
            )?;
        } else if let Some(lev) = dflash_leviathan
            && !sampling.is_greedy()
            && proj_s >= 2
        {
            // True lossless Leviathan rejection sampling (`mode = 1` over 0..k) + concurrent
            // bonus draw (`mode = 2` on row k) directly from BF16 logits (`clade:DES-476` P1).
            let k_u32 = proj_s - 1;
            let k = k_u32 as usize;
            let row_bytes = (active_v as usize) * 2;
            let sd_bytes = std::mem::size_of::<BatchedSampleSlotDesc>();
            self.pipes.mtp_verify_sample_batched(
                batch,
                logits_v.subslice(0, k * row_bytes)?,
                lev.slot_descs.subslice(0, k * sd_bytes)?,
                c2o,
                lev.draft_ids,
                lev.draft_dist,
                out_tok_ids.subslice(0, k * 4)?,
                lev.out_accepted.subslice(0, k * 4)?,
                BatchedMtpSampleParams {
                    b: k_u32,
                    v: active_v,
                    use_vocab_map: u32::from(c2o.is_some()),
                    sparse_m: lev.sparse_m,
                    stage_salt: 0x33,
                    mode: 1,
                },
            )?;
            self.pipes.mtp_verify_sample_batched(
                batch,
                logits_v.subslice(k * row_bytes, row_bytes)?,
                lev.slot_descs.subslice(k * sd_bytes, sd_bytes)?,
                c2o,
                lev.draft_ids,
                lev.draft_dist,
                out_tok_ids.subslice(k * 4, 4)?,
                lev.out_accepted.subslice(k * 4, 4)?,
                BatchedMtpSampleParams {
                    b: 1,
                    v: active_v,
                    use_vocab_map: u32::from(c2o.is_some()),
                    sparse_m: lev.sparse_m,
                    stage_salt: 0x55,
                    mode: 2,
                },
            )?;
        } else if sampling.is_greedy() {
            self.pipes
                .argmax_bf16_mapped(batch, logits_v, out_tok_ids, c2o, proj_s, active_v)?;
        } else {
            let prob_dst = match out_probs {
                Some(v) => B::reborrow(v),
                None => a.view(scratch.sample_probs_dummy)?,
            };
            self.pipes.sample_top_p_mapped(
                batch,
                logits_v,
                out_tok_ids,
                prob_dst,
                c2o,
                sampling.to_gpu_params_full(proj_s, active_v, tc.vocab_size, false, step_seed),
            )?;
        }
        batch.barrier()?;
        pending_l0.wait()?;
        Ok(())
    }

    /// Prefills `prompt` in 512-token chunks and writes the greedy next token after the last
    /// prompt position to `out_tok`.
    fn prefill_greedy(
        &self,
        prompt: &[i32],
        cache: &mut ModelCache<B>,
        out_tok: B::View<'_>,
    ) -> Result<()> {
        const PREFILL_CHUNK: usize = 512;
        let prefill_max_s = u32::try_from(prompt.len().clamp(1, PREFILL_CHUNK)).unwrap_or(1);
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let mut ids_buf = self
            .ctx
            .alloc_buffer((prefill_max_s as usize).saturating_mul(4), Placement::Host)?;
        let total_chunks = prompt.chunks(PREFILL_CHUNK).len();
        for (ci, chunk) in prompt.chunks(PREFILL_CHUNK).enumerate() {
            let is_last_chunk = ci.saturating_add(1) == total_chunks;
            ids_buf.write_slice(chunk)?;
            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                u32::try_from(chunk.len()).unwrap_or(1),
                cache,
                &prefill_scratch,
                None,
                None,
                B::reborrow(out_tok),
                None,
                SamplingConfig::default(),
                0,
                None,
                None,
                true,
                is_last_chunk,
                None,
            )?;
            batch.commit_and_wait()?;
        }
        Ok(())
    }

    /// Teacher-forced greedy predictions: prefills `prompt_ids`, then feeds `forced_ids` one
    /// token at a time through the same `S = 1` decode path as [`Self::generate_greedy`] and
    /// returns the greedy prediction made before each forced token (`forced_ids.len()` entries).
    ///
    /// Comparing these predictions with `forced_ids` measures how often a backend picks the same
    /// top-1 token as the run that produced `forced_ids`, without letting one early divergence
    /// change every later context.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] for an empty prompt; propagates GPU errors.
    pub fn teacher_forced_greedy(
        &self,
        prompt_ids: &[u32],
        forced_ids: &[u32],
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }
        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(forced_ids.len())
                .saturating_add(16),
        )
        .unwrap_or(4096);
        let mut cache = self.new_cache(max_ctx)?;
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let mut tok_in = self.ctx.alloc_buffer(4, Placement::Host)?;
        let tok_out = self.ctx.alloc_buffer(4, Placement::Host)?;
        let mut predictions = Vec::with_capacity(forced_ids.len());
        if forced_ids.is_empty() {
            return Ok(predictions);
        }
        self.prefill_greedy(&prompt_i32, &mut cache, tok_out.view())?;
        predictions.push(tok_out.read_scalar::<u32>(0)?);
        let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
        for &forced in forced_ids.iter().take(forced_ids.len().saturating_sub(1)) {
            tok_in.write_slice(&[i32::try_from(forced).unwrap_or(0)])?;
            let mut batch = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut batch,
                tok_in.view(),
                1,
                &mut cache,
                &decode_scratch,
                tok_out.view(),
                true,
            )?;
            batch.commit_and_wait()?;
            predictions.push(tok_out.read_scalar::<u32>(0)?);
        }
        Ok(predictions)
    }

    /// Returns the full output vocabulary size from `config.json`.
    #[must_use]
    pub const fn vocab_size(&self) -> u32 {
        self.config.text_config.vocab_size
    }

    /// Allocates a [`Scratch`] workspace configured to retain full `[max_s, active_vocab]` BF16
    /// logits across every token position in a prefill chunk (for teacher Top-K extraction).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_logits_scratch(&self, max_s: u32, max_ctx: u32) -> Result<Scratch<B>> {
        Scratch::for_batched_decode(
            &self.ctx,
            &self.config.text_config,
            max_s.max(1),
            max_ctx,
            self.active_vocab(),
        )
    }

    /// Runs causal prefill over `token_ids` in chunks of at most `max_chunk` tokens using
    /// pre-allocated `cache` and `scratch` (from [`Self::new_logits_scratch`]), returning exact
    /// temperature-scaled Top-K `(ids, logprobs)` flattened row-major `[S * top_k]` for every
    /// token position `0..token_ids.len()`.
    ///
    /// `topk_logprobs` are exact `log_softmax(logits / temperature)` values (`<= 0.0`) so
    /// `sum_k exp(logprob_k) <= 1.0`. Handles compacted output vocabularies (`c2o`) transparently.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on empty input or invalid `top_k`/`temperature`, or
    /// propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prefill_topk_logprobs_with_cache(
        &self,
        token_ids: &[u32],
        top_k: usize,
        temperature: f32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        max_chunk: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if token_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prefill_topk_logprobs requires non-empty token_ids".to_owned(),
            ));
        }
        if top_k == 0 {
            return Err(EngineError::InvalidInput(
                "prefill_topk_logprobs requires top_k >= 1".to_owned(),
            ));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "prefill_topk_logprobs requires finite temperature > 0, got {temperature}"
            )));
        }

        let required_ctx = u32::try_from(token_ids.len().saturating_add(16))
            .map_err(|_| EngineError::InvalidInput("sequence length exceeds u32".to_owned()))?;
        self.reset_cache(cache, required_ctx)?;

        let active_v = self.active_vocab() as usize;
        if active_v == 0 {
            return Err(EngineError::InvalidInput(
                "model active_vocab must be >= 1".to_owned(),
            ));
        }
        let max_s_scratch = (scratch.logits.len_bytes / (active_v * 2)).max(1);
        let chunk_cap = max_chunk.max(1).min(max_s_scratch);

        let c2o_host: Option<Vec<u32>> = if let Some(vm) = self.vocab_map.as_ref() {
            let mut raw = vec![0_u8; active_v * 4];
            self.ctx
                .read_device_bytes_at(&vm.compact_to_orig, 0, &mut raw)?;
            Some(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| u32::from_le_bytes(b))
                    .collect(),
            )
        } else {
            None
        };

        let mut ids_buf = self
            .ctx
            .alloc_buffer(chunk_cap.saturating_mul(4).max(16), Placement::Host)?;
        let out_tok_dummy = self
            .ctx
            .alloc_buffer(chunk_cap.saturating_mul(4).max(16), Placement::Host)?;
        let mut raw_logits = vec![0_u8; chunk_cap * active_v * 2];
        let mut all_ids = Vec::with_capacity(token_ids.len().saturating_mul(top_k));
        let mut all_lps = Vec::with_capacity(token_ids.len().saturating_mul(top_k));

        // Non-greedy SamplingConfig ensures `encode_forward_core` always runs the full
        // `lm_head` matmul into `scratch.logits` for all `s` chunk rows instead of taking the
        // fused greedy-argmax shortcut.
        let logits_sampling = SamplingConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            ..SamplingConfig::default()
        };

        for chunk in token_ids.chunks(chunk_cap) {
            let chunk_i32: Vec<i32> = chunk
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0))
                .collect();
            ids_buf.write_slice(&chunk_i32)?;

            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                chunk.len() as u32,
                cache,
                scratch,
                None,
                None,
                out_tok_dummy.view(),
                None,
                logits_sampling,
                0,
                None,
                None,
                false,
                true,
                None,
            )?;
            batch.commit_and_wait()?;

            let n_bytes = chunk.len() * active_v * 2;
            self.ctx.read_device_bytes_at(
                scratch.arena.buffer(),
                scratch.logits.offset,
                &mut raw_logits[..n_bytes],
            )?;

            for r in 0..chunk.len() {
                let row_bytes = &raw_logits[r * active_v * 2..(r + 1) * active_v * 2];
                qwen4_extract_bf16_row_topk_logprobs(
                    row_bytes,
                    top_k,
                    temperature,
                    c2o_host.as_deref(),
                    &mut all_ids,
                    &mut all_lps,
                );
            }
        }

        Ok((all_ids, all_lps))
    }

    /// Convenience wrapper around [`Self::prefill_topk_logprobs_with_cache`] that allocates a
    /// temporary KV cache and 16-token logits scratchpad for a single sequence.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn prefill_topk_logprobs(
        &self,
        token_ids: &[u32],
        top_k: usize,
        temperature: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        const DEFAULT_LOGITS_CHUNK: usize = 16;
        let max_ctx = u32::try_from(token_ids.len().saturating_add(16)).unwrap_or(4096);
        let chunk_s = u32::try_from(token_ids.len().clamp(1, DEFAULT_LOGITS_CHUNK)).unwrap_or(1);
        let mut cache = self.new_cache(max_ctx)?;
        let scratch = self.new_logits_scratch(chunk_s, max_ctx)?;
        self.prefill_topk_logprobs_with_cache(
            token_ids,
            top_k,
            temperature,
            &mut cache,
            &scratch,
            DEFAULT_LOGITS_CHUNK,
        )
    }

    /// Runs greedy decoding with chunked prompt prefill and **true double-buffered asynchronous
    /// command lists**: `step t+1` is encoded and committed to the GPU (reading
    /// `tok_slot[t % 2]` directly on GPU) *before* waiting on `step t`!
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    pub fn generate_greedy(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
    ) -> Result<GenReport> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }

        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(max_new_tokens)
                .saturating_add(16),
        )
        .unwrap_or(4096);
        let mut cache = self.new_cache(max_ctx)?;

        let prefill_start = Instant::now();
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();

        // Ping-pong GPU-resident scalar token buffers for zero-copy double-buffered decode.
        let tok_slots = [
            self.ctx.alloc_buffer(4, Placement::Host)?,
            self.ctx.alloc_buffer(4, Placement::Host)?,
        ];

        self.prefill_greedy(&prompt_i32, &mut cache, tok_slots[0].view())?;
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        let first_tok = tok_slots[0].read_scalar::<u32>(0)?;
        generated.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        // Static S=1 decode arena (SLC-resident `PrivateUntracked`, ZERO allocations in loop!).
        let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
        let decode_start = Instant::now();
        let mut encode_secs_sum = 0.0_f64;
        let mut encode_steps = 0_usize;

        if self.has_disk_ple() || self.has_expert_cache() {
            let mut cur_in_slot = 0_usize;
            for _step in 1..max_new_tokens {
                let next_out_slot = 1 - cur_in_slot;
                let t_enc = Instant::now();
                let mut bn = self.begin_decode_batch()?;
                self.encode_forward_and_argmax(
                    &mut bn,
                    tok_slots[cur_in_slot].view(),
                    1,
                    &mut cache,
                    &decode_scratch,
                    tok_slots[next_out_slot].view(),
                    true,
                )?;
                encode_secs_sum += t_enc.elapsed().as_secs_f64();
                encode_steps += 1;
                bn.commit_and_wait()?;
                let emitted = tok_slots[next_out_slot].read_scalar::<u32>(0)?;
                generated.push(emitted);
                if eos_ids.contains(&emitted) {
                    break;
                }
                cur_in_slot = next_out_slot;
            }
        } else {
            // Kick off step 1 asynchronously reading `tok_slots[0]` -> writing `tok_slots[1]`.
            let t_enc0 = Instant::now();
            let mut b1 = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut b1,
                tok_slots[0].view(),
                1,
                &mut cache,
                &decode_scratch,
                tok_slots[1].view(),
                true,
            )?;
            let mut inflight = Some(b1.commit_async());
            encode_secs_sum += t_enc0.elapsed().as_secs_f64();
            encode_steps += 1;
            let mut cur_out_slot = 1_usize;

            for step in 1..max_new_tokens {
                let has_next = step + 1 < max_new_tokens;
                let next_out_slot = 1 - cur_out_slot;
                let next_inflight = if has_next {
                    let t_enc = Instant::now();
                    let mut bn = self.begin_decode_batch()?;
                    self.encode_forward_and_argmax(
                        &mut bn,
                        tok_slots[cur_out_slot].view(),
                        1,
                        &mut cache,
                        &decode_scratch,
                        tok_slots[next_out_slot].view(),
                        true,
                    )?;
                    let h = bn.commit_async();
                    encode_secs_sum += t_enc.elapsed().as_secs_f64();
                    encode_steps += 1;
                    Some(h)
                } else {
                    None
                };

                if let Some(h) = inflight.take() {
                    h.wait()?;
                }
                let emitted = tok_slots[cur_out_slot].read_scalar::<u32>(0)?;
                generated.push(emitted);
                if eos_ids.contains(&emitted) {
                    if let Some(h) = next_inflight {
                        let _ = h.wait();
                    }
                    break;
                }
                inflight = next_inflight;
                cur_out_slot = next_out_slot;
            }
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        #[allow(clippy::cast_precision_loss)]
        let mean_encode_us = if encode_steps > 0 {
            (encode_secs_sum * 1e6) / (encode_steps as f64)
        } else {
            0.0
        };

        Ok(GenReport {
            token_ids: generated,
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs,
            mean_encode_us,
        })
    }

    /// Runs **Single-Command-List Lightning MTP Speculative Decoding**
    /// (`clade:DES-398` Phase M3):
    /// - Encodes ALL `K` draft steps + `M = K + 1` 40-layer main-model verify + sampling in **ONE
    ///   SINGLE command list** (zero CPU sync between draft steps or between draft & verify!).
    /// - Zero-cost 6-gram Prompt Lookup hybrid drafter (0.00 ms drafting on code refactoring &
    ///   repetition!), in greedy and sampled decoding alike.
    /// - `0.00 ms` commit on full accept (`accepted == K`) and `~0.35 ms` GPU-only partial replay
    ///   on partial accept (`accepted < K`) — zero re-forward!
    /// - Supports both greedy (`temperature == 0`) AND stochastic (`temperature > 0`, Top-P/Min-P/
    ///   Top-K) decoding through sample-and-match verification (`clade:RFC-136`): the verify pass
    ///   draws every position from the main model itself and keeps a draft only when it matches.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    pub fn generate_mtp(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        draft_depth: usize,
        sampling: SamplingConfig,
    ) -> Result<MtpReport> {
        if self.dflash2.is_some() && draft_depth > 0 {
            if !sampling.has_penalties() {
                return self.generate_dflash2(prompt_ids, max_new_tokens, eos_ids, sampling);
            }
            // V5-P1 exact ancestor-incremental tree penalties + DFlash2 via StreamSession!
            let max_ctx = u32::try_from(
                prompt_ids
                    .len()
                    .saturating_add(max_new_tokens)
                    .saturating_add(64),
            )
            .unwrap_or(8192);
            let mut cache = self.new_cache(max_ctx)?;
            let params = SamplingParams {
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                top_k: sampling.top_k as usize,
                min_p: sampling.min_p,
                repetition_penalty: sampling.repetition_penalty,
                presence_penalty: sampling.presence_penalty,
                frequency_penalty: sampling.frequency_penalty,
                max_tokens: max_new_tokens,
                seed: Some(sampling.seed),
                ..Default::default()
            };
            let mut sess = StreamSession::start(
                self,
                prompt_ids,
                0,
                &mut cache,
                &params,
                eos_ids,
                true,
                draft_depth,
                false,
                &[],
            )?;
            let cancel = AtomicBool::new(false);
            let mut tokens = Vec::with_capacity(max_new_tokens);
            loop {
                match sess.step(
                    self,
                    &mut cache,
                    &cancel,
                    64,
                    None::<&mut ()>,
                    |_, _| {},
                    |tok| {
                        tokens.push(tok);
                        true
                    },
                )? {
                    StreamStepOutcome::Continue => {}
                    StreamStepOutcome::Finished(stats) => {
                        return Ok(MtpReport {
                            token_ids: tokens,
                            prompt_tokens: prompt_ids.len(),
                            ttft_secs: stats.ttft_secs,
                            decode_secs: stats.decode_secs,
                            total_drafted: stats.mtp_total_drafts,
                            total_accepted: stats.mtp_accepted_drafts,
                            verify_cycles: stats.mtp_verify_steps,
                            prompt_lookup_cycles: 0,
                            mean_encode_us: 0.0,
                        });
                    }
                }
            }
        }
        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(max_new_tokens)
                .saturating_add(64),
        )
        .unwrap_or(8192);
        let mut cache = self.new_cache(max_ctx)?;
        let mut tokens = Vec::with_capacity(max_new_tokens);
        self.generate_streaming_with_cache(
            &mut cache,
            prompt_ids,
            max_new_tokens,
            eos_ids,
            draft_depth,
            sampling,
            None,
            |tok| {
                tokens.push(tok);
                ControlFlow::Continue(())
            },
        )
        .map(|mut rep| {
            rep.token_ids = tokens;
            rep
        })
    }

    /// Parallel block speculative generation using an attached external [`DFlash2Model`]
    /// (`clade:RES-236`), proposing `1..=7` tokens per step with lossless full-vocabulary target
    /// verification and exact `VerifyTrace` O(1) swap / partial rollback.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if no DFlash2 model is loaded or on GPU execution errors.
    #[allow(clippy::too_many_lines)]
    pub fn generate_dflash2(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        sampling: SamplingConfig,
    ) -> Result<MtpReport> {
        let Some(df) = &self.dflash2 else {
            return Err(EngineError::InvalidConfig(
                "generate_dflash2 called without an attached DFlash2 model".to_owned(),
            ));
        };
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput("empty prompt".to_owned()));
        }
        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(max_new_tokens)
                .saturating_add(64),
        )
        .unwrap_or(8192);
        let mut cache = self.new_cache(max_ctx)?;
        let tc = &self.config.text_config;
        let max_chunk: usize = cache.max_prefill_chunk(512);
        let max_block = df.config().block_size as usize;
        let prefill_max_s = prompt_ids.len().clamp(1, max_chunk) as u32;
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, max_ctx)?;
        let verify_scratch = self.new_scratch_for_ctx(max_block as u32, max_ctx)?;
        let mut trace = self.new_verify_trace(max_block as u32)?;
        let mut df_sess = df.new_session(&*self.ctx, self.active_vocab())?;
        df_sess.observe_prompt_tokens(prompt_ids);

        let concat_dim = df.config().concat_dim() as usize;
        let cap_ids = df.target_layer_ids();
        let buf_max_s = (prefill_max_s as usize).max(max_block);
        let cap_buf = self
            .ctx
            .alloc_zeroed_buffer(buf_max_s * concat_dim * 2, Placement::Host)?;
        let mut ids_buf = self
            .ctx
            .alloc_zeroed_buffer(buf_max_s * 4, Placement::Host)?;
        let mut rollback_ids_buf = self
            .ctx
            .alloc_zeroed_buffer(max_block * 4, Placement::Host)?;
        let out_tok_buf = self
            .ctx
            .alloc_zeroed_buffer(DFLASH2_MAX_BLOCK * 4, Placement::Host)?;
        let mut slot_descs_buf = self.ctx.alloc_zeroed_buffer(
            DFLASH2_MAX_BLOCK * std::mem::size_of::<BatchedSampleSlotDesc>(),
            Placement::Host,
        )?;
        let accepted_buf = self
            .ctx
            .alloc_zeroed_buffer(DFLASH2_MAX_BLOCK * 4, Placement::Host)?;

        let t_start = Instant::now();
        let mut out_tokens = Vec::with_capacity(max_new_tokens);
        let mut first_tok = 0_u32;
        let mut rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        let mut next_seed = || -> u32 {
            rng_counter = rng_counter
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng_counter >> 32) as u32
        };

        // 1. Chunked prefill capturing ONLY prompt tokens inside DFlash2's sliding window.
        let keep_ctx = (df.config().sliding_window as usize).saturating_sub(1);
        let cap_start_pos = prompt_ids.len().saturating_sub(keep_ctx);
        let mut pos = 0_usize;
        while pos < prompt_ids.len() {
            let chunk = (prompt_ids.len() - pos).min(max_chunk);
            let is_last = pos + chunk == prompt_ids.len();
            let need_cap = pos + chunk > cap_start_pos;
            let chunk_i32: Vec<i32> = prompt_ids[pos..pos + chunk]
                .iter()
                .map(|&t| i32::try_from(t).unwrap_or(0))
                .collect();
            ids_buf.write_slice(&chunk_i32)?;
            let step_seed = if is_last { next_seed() } else { 0 };
            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                chunk as u32,
                &mut cache,
                &prefill_scratch,
                None,
                None,
                out_tok_buf.view(),
                None,
                if is_last {
                    sampling
                } else {
                    SamplingConfig::default()
                },
                step_seed,
                None,
                None,
                true,
                is_last,
                need_cap.then_some((cap_ids, cap_buf.view())),
            )?;
            batch.commit_and_wait()?;
            if need_cap {
                let mut cap_host = vec![0_u16; chunk * concat_dim];
                cap_buf.read_into(&mut cap_host)?;
                let drop_prefix = cap_start_pos.saturating_sub(pos);
                if drop_prefix > 0 {
                    df_sess.skip_context(drop_prefix);
                }
                df_sess.push_captured_bf16(&cap_host[drop_prefix * concat_dim..])?;
            } else {
                df_sess.skip_context(chunk);
            }
            if is_last {
                let mut t0 = [0_u32; 1];
                out_tok_buf.read_into(&mut t0)?;
                first_tok = t0[0];
            }
            pos += chunk;
        }
        // Flush prompt context into DFlash2's sliding-window KV ring in ONE GPU submit before
        // steady-state decode begins!
        df.flush_prefill_context(&*self.ctx, &self.pipes, &mut df_sess)?;
        drop(prefill_scratch);
        let ttft_secs = t_start.elapsed().as_secs_f64();
        let t_decode = Instant::now();

        if max_new_tokens == 0 {
            return Ok(MtpReport {
                token_ids: out_tokens,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                verify_cycles: 0,
                total_drafted: 0,
                total_accepted: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }
        out_tokens.push(first_tok);
        df_sess.observe_tokens(&[first_tok]);
        if eos_ids.contains(&first_tok) || out_tokens.len() >= max_new_tokens {
            return Ok(MtpReport {
                token_ids: out_tokens,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: t_decode.elapsed().as_secs_f64(),
                verify_cycles: 0,
                total_drafted: 0,
                total_accepted: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        // 2. DFlash2 Propose -> Multi-Token / Equal-Width W<=8 Tree Verify -> O(1) Swap / Deferred
        //    Commit!
        let mut last_tok = first_tok;
        let mut cycles = 0_usize;
        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        let mut tree_cycles = 0_usize;
        let mut side_branch_accepts = 0_usize;
        let mut total_enc_us = 0.0_f64;
        let mut pending_commit: Option<PendingDFlashCommit> = None;

        let mut total_draft_ms = 0.0_f64;
        let mut total_verify_ms = 0.0_f64;
        // Reusable per-cycle host scratch eliminating heap churn (`clade:DES-477` V4-P2).
        let mut anchor_emb = vec![0.0_f32; tc.hidden_size as usize];
        let mut verify_ids_arr = [0_i32; DFLASH2_MAX_BLOCK];
        let mut slot_descs_arr = [BatchedSampleSlotDesc::default(); DFLASH2_MAX_BLOCK];
        let mut target_preds_arr = [0_u32; DFLASH2_MAX_BLOCK];
        let mut acc_flags_arr = [0_u32; DFLASH2_MAX_BLOCK];
        let mut prev_qsa_offsets = vec![0_u32; cache.layers.len()];
        let mut cap_host_scratch = vec![0_u16; max_block * concat_dim];
        let mut cap_gathered_scratch = Vec::with_capacity(max_block * concat_dim);

        while out_tokens.len() < max_new_tokens {
            let rem = max_new_tokens - out_tokens.len();
            let max_d = rem.saturating_sub(1).min(df.max_drafts());
            let use_stoch_tree = max_d > 1
                && !sampling.is_greedy()
                && !sampling.has_penalties()
                && df.use_stoch_tree()
                && self.pipes.has_tree_verify_sample()
                && self.can_use_spec_tree(&cache, max_d);
            let use_leviathan = max_d > 0
                && !use_stoch_tree
                && df.has_gpu_selector()
                && !sampling.is_greedy()
                && !sampling.has_penalties();
            let allow_tree =
                (sampling.is_greedy() && self.can_use_spec_tree(&cache, max_d)) || use_stoch_tree;

            // 1. Draft batch overlapping deferred GDN/PLE/QSA commit (touches ONLY target `cache`)
            //    concurrently with DFlash2 RING8 + GPU selector/lattice (touches ONLY `df_sess`),
            //    followed by exact per-step Dinkelbach depth/tree sizing!
            let t_d = Instant::now();
            let selector_seed = next_seed();
            let commit_for_draft = pending_commit.take();
            let proposal = if max_d > 0 {
                self.embed_row_f32_into(last_tok, &mut anchor_emb)?;
                df.propose_tree_or_chain(
                    &*self.ctx,
                    &self.pipes,
                    &mut df_sess,
                    last_tok,
                    &anchor_emb,
                    &self.lm_head,
                    self.vocab_map.as_deref(),
                    max_d,
                    if use_leviathan || use_stoch_tree {
                        sampling
                    } else {
                        SamplingConfig::default()
                    },
                    selector_seed,
                    allow_tree,
                    |batch| {
                        if let Some(pending) = commit_for_draft {
                            self.encode_pending_dflash_commit(
                                batch,
                                &mut cache,
                                &trace,
                                rollback_ids_buf.view(),
                                pending,
                            )?;
                        }
                        Ok(())
                    },
                )?
            } else {
                pending_commit = commit_for_draft;
                DraftProposal::Chain(Vec::new())
            };
            total_draft_ms += t_d.elapsed().as_secs_f64() * 1e3;

            let (k, verify_len, spec_tree_opt, tree_sample_params) = match &proposal {
                DraftProposal::Chain(proposed) => {
                    verify_ids_arr[0] = i32::try_from(last_tok).unwrap_or(0);
                    for (j, &t) in proposed.iter().enumerate() {
                        verify_ids_arr[j + 1] = i32::try_from(t).unwrap_or(0);
                    }
                    (proposed.len(), 1 + proposed.len(), None, None)
                }
                DraftProposal::Tree(tree) => {
                    let w = tree.width();
                    for (j, &t) in tree.tokens.iter().enumerate() {
                        verify_ids_arr[j] = i32::try_from(t).unwrap_or(0);
                    }
                    let meta_opt = (!tree.is_chain()).then(|| tree.to_meta());
                    let samp_opt = (!sampling.is_greedy()).then(|| {
                        tree.to_sample_w8(self.active_vocab(), self.vocab_c2o().is_some(), 0x42)
                    });
                    (tree.n_nodes(), w, meta_opt, samp_opt)
                }
            };
            let verify_ids = &verify_ids_arr[..verify_len];
            ids_buf.write_slice(verify_ids)?;
            if (use_leviathan && k > 0 && spec_tree_opt.is_none()) || tree_sample_params.is_some() {
                for desc in &mut slot_descs_arr[..verify_len] {
                    *desc = BatchedSampleSlotDesc {
                        inv_temp: 1.0 / sampling.temperature,
                        top_p: sampling.top_p,
                        min_p: sampling.min_p,
                        top_k: sampling.top_k,
                        rng_seed: next_seed(),
                        ..BatchedSampleSlotDesc::default()
                    };
                }
                slot_descs_buf.write_slice(&slot_descs_arr[..verify_len])?;
            }

            // Snapshot pre-verify offsets for exact partial-accept / tree-branch rewind.
            let prev_processed = cache.processed_tokens;
            for (dst, lc) in prev_qsa_offsets.iter_mut().zip(cache.layers.iter()) {
                *dst = lc.qsa_offset().unwrap_or(0);
            }

            let t_v = Instant::now();
            let mut batch = self.begin_decode_batch()?;
            if let Some(pending) = pending_commit.take() {
                self.encode_pending_dflash_commit(
                    &mut batch,
                    &mut cache,
                    &trace,
                    rollback_ids_buf.view(),
                    pending,
                )?;
                batch.barrier()?;
            }
            let verify_seed = next_seed();
            let tree_sample = tree_sample_params.map(|params| DFlashTreeSampleViews {
                slot_descs: slot_descs_buf.view(),
                params,
                tree_masks: None,
                tree_delta_penalties: None,
            });
            let leviathan =
                (use_leviathan && k > 0 && tree_sample.is_none()).then(|| DFlashLeviathanViews {
                    slot_descs: slot_descs_buf.view(),
                    draft_ids: df_sess.s_draft_ids.view(),
                    draft_dist: df_sess.s_draft_dist.view(),
                    out_accepted: accepted_buf.view(),
                    sparse_m: DFLASH2_SPARSE_M as u32,
                });
            self.encode_forward_with_verify_tree(
                &mut batch,
                ids_buf.view(),
                verify_len as u32,
                &mut cache,
                &verify_scratch,
                (k > 0).then_some(&trace),
                None,
                out_tok_buf.view(),
                None,
                sampling,
                verify_seed,
                None,
                None,
                false,
                true,
                Some((cap_ids, cap_buf.view())),
                leviathan,
                tree_sample,
                spec_tree_opt,
            )?;
            total_enc_us += t_v.elapsed().as_secs_f64() * 1e6;
            batch.commit_and_wait()?;
            let verify_ms = (t_v.elapsed().as_secs_f64() * 1e3) as f32;
            total_verify_ms += f64::from(verify_ms);

            let target_preds = &mut target_preds_arr[..verify_len];
            out_tok_buf.read_into(target_preds)?;

            let accepted_rows: Vec<u32> = match &proposal {
                DraftProposal::Chain(proposed) => {
                    let mut accepted = 0_usize;
                    if use_leviathan && k > 0 {
                        let acc_flags = &mut acc_flags_arr[..k];
                        accepted_buf.read_into(acc_flags)?;
                        while accepted < k && acc_flags[accepted] != 0 {
                            accepted += 1;
                        }
                    } else {
                        while accepted < k && target_preds[accepted] == proposed[accepted] {
                            accepted += 1;
                        }
                    }
                    (0..=(accepted as u32)).collect()
                }
                DraftProposal::Tree(tree) => {
                    if !tree.is_chain() {
                        tree_cycles += 1;
                    }
                    let (rows, _bonus) = tree.walk(target_preds);
                    rows
                }
            };
            let committed_len = accepted_rows.len();
            let accepted = committed_len - 1;

            if k > 0 {
                match &proposal {
                    DraftProposal::Chain(_) => {
                        if accepted == k {
                            Self::swap_commit_verify_state(&mut cache, &mut trace);
                        } else {
                            Self::apply_partial_qsa_rollback(
                                &mut cache,
                                &prev_qsa_offsets,
                                prev_processed,
                                committed_len as u32,
                            );
                            rollback_ids_buf.write_slice(verify_ids)?;
                            pending_commit = Some(PendingDFlashCommit::Chain(committed_len as u32));
                        }
                    }
                    DraftProposal::Tree(tree) => {
                        if tree.is_chain() {
                            if accepted == k {
                                Self::swap_commit_verify_state(&mut cache, &mut trace);
                            } else {
                                Self::apply_partial_qsa_rollback(
                                    &mut cache,
                                    &prev_qsa_offsets,
                                    prev_processed,
                                    committed_len as u32,
                                );
                                rollback_ids_buf.write_slice(verify_ids)?;
                                pending_commit =
                                    Some(PendingDFlashCommit::Chain(committed_len as u32));
                            }
                        } else {
                            let (commit_meta, needs_kv_compact) = tree.commit_meta(&accepted_rows);
                            if needs_kv_compact {
                                side_branch_accepts += 1;
                            }
                            Self::apply_partial_qsa_rollback(
                                &mut cache,
                                &prev_qsa_offsets,
                                prev_processed,
                                committed_len as u32,
                            );
                            rollback_ids_buf.write_slice(verify_ids)?;
                            pending_commit = Some(PendingDFlashCommit::Tree {
                                meta: commit_meta,
                                prev_qsa_offsets: prev_qsa_offsets.clone(),
                                needs_kv_compact,
                            });
                        }
                    }
                }
                df_sess.observe_verify(k, accepted, verify_ms);
            }

            // Feed ONLY the `committed_len` accepted+bonus positions' target features into DFlash2!
            let is_contiguous_prefix = accepted_rows
                .iter()
                .enumerate()
                .all(|(i, &r)| r == (i as u32));
            if is_contiguous_prefix {
                let n = committed_len * concat_dim;
                cap_buf.read_into(&mut cap_host_scratch[..n])?;
                df_sess.push_captured_bf16(&cap_host_scratch[..n])?;
            } else {
                let n_all = verify_len * concat_dim;
                cap_buf.read_into(&mut cap_host_scratch[..n_all])?;
                cap_gathered_scratch.clear();
                for &r in &accepted_rows {
                    let off = (r as usize) * concat_dim;
                    cap_gathered_scratch
                        .extend_from_slice(&cap_host_scratch[off..off + concat_dim]);
                }
                df_sess.push_captured_bf16(&cap_gathered_scratch)?;
            }

            cycles += 1;
            total_drafted += k;
            total_accepted += accepted;

            let mut hit_eos = false;
            for &r in &accepted_rows {
                let tok = target_preds[r as usize];
                out_tokens.push(tok);
                df_sess.observe_tokens(&[tok]);
                last_tok = tok;
                if eos_ids.contains(&tok) || out_tokens.len() >= max_new_tokens {
                    hit_eos = true;
                    break;
                }
            }
            if hit_eos {
                break;
            }
        }

        if let Some(pending) = pending_commit.take() {
            let mut b_end = self.begin_decode_batch()?;
            self.encode_pending_dflash_commit(
                &mut b_end,
                &mut cache,
                &trace,
                rollback_ids_buf.view(),
                pending,
            )?;
            b_end.commit_and_wait()?;
        }

        if cycles > 0 {
            tracing::debug!(
                cycles,
                tree_cycles,
                side_branch_accepts,
                avg_draft_ms = format_args!("{:.2}", total_draft_ms / (cycles as f64)),
                avg_verify_ms = format_args!("{:.2}", total_verify_ms / (cycles as f64)),
                mean_k = format_args!("{:.2}", (total_drafted as f64) / (cycles as f64)),
                mean_al = format_args!(
                    "{:.2}",
                    ((total_accepted + cycles) as f64) / (cycles as f64)
                ),
                "DFlash2 generation telemetry"
            );
        }
        let _ = tc;
        Ok(MtpReport {
            token_ids: out_tokens,
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs: t_decode.elapsed().as_secs_f64(),
            verify_cycles: cycles,
            total_drafted,
            total_accepted,
            prompt_lookup_cycles: 0,
            mean_encode_us: if cycles > 0 {
                total_enc_us / (cycles as f64)
            } else {
                0.0
            },
        })
    }

    /// Full streaming generation engine over a reusable [`ModelCache`] (powers both
    /// `generate_mtp` and Phase M4 `apps/server` SSE / `/v1/state/*` / `PrefixCache` /
    /// `llguidance` structured output!).
    ///
    /// When `cache.processed_tokens == 0`, prefills `prompt_ids`; when continuing an existing
    /// cached session, prefills only the suffix `prompt_ids` tokens.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_cache<F>(
        &self,
        cache: &mut ModelCache<B>,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        draft_depth: usize,
        sampling: SamplingConfig,
        mut grammar_mask_fn: Option<&mut dyn FnMut(Option<u32>) -> Option<Vec<u32>>>,
        mut on_token: F,
    ) -> Result<MtpReport>
    where
        F: FnMut(u32) -> ControlFlow<()>,
    {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }

        let tc = &self.config.text_config;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let use_mtp = self.mtp.is_some()
            && draft_depth > 0
            && grammar_mask_fn.is_none()
            && !sampling.has_penalties();
        let k_depth = draft_depth.clamp(1, 4);
        let m_verify = u32::try_from(k_depth + 1).unwrap_or(3);

        if use_mtp && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(cache.new_mtp_layer(&*self.ctx, tc)?);
        }

        // Track history frequencies for repetition/presence/frequency penalties if enabled.
        let mut freq_map: HashMap<u32, u32> = HashMap::new();
        if sampling.has_penalties() {
            for &id in prompt_ids {
                *freq_map.entry(id).or_insert(0) += 1;
            }
        }
        let mut rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        let mut next_seed = || -> u32 {
            rng_counter = rng_counter
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng_counter >> 32) as u32
        };

        let prefill_start = Instant::now();
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();

        let prefill_chunk = cache.max_prefill_chunk(512);
        let prefill_max_s = u32::try_from(prompt_i32.len().clamp(1, prefill_chunk)).unwrap_or(1);
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let mut ids_buf = self
            .ctx
            .alloc_buffer((prefill_max_s as usize) * 4, Placement::Host)?;
        let tok_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), Placement::Host)?;
        let prob_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), Placement::Host)?;

        let prefill_h_buf = if use_mtp {
            Some(self.ctx.alloc_buffer(
                (prefill_max_s as usize) * (hc_d as usize) * 2,
                Placement::DeviceUntracked,
            )?)
        } else {
            None
        };
        let prev_chunk_last_h = if use_mtp {
            Some(
                cache.last_h.take().unwrap_or(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
                ),
            )
        } else {
            None
        };
        let mut had_prev_chunk_h = cache.processed_tokens > 0;

        // Offload leading full 512-token non-final chunks to an attached external prefill
        // accelerator while reserving the final chunk for GPU `lm_head` + sampling + grammar.
        let non_final_len = prompt_i32.len().saturating_sub(1);
        let no_cancel = AtomicBool::new(false);
        let accel_consumed = self.try_run_prefill_accelerator_window(
            &prompt_i32[..non_final_len],
            usize::MAX,
            prefill_chunk,
            cache,
            &prefill_scratch,
            &mut ids_buf,
            prefill_h_buf.as_ref(),
            prev_chunk_last_h.as_ref(),
            &mut had_prev_chunk_h,
            &no_cancel,
        )?;
        let remaining_prompt = &prompt_i32[accel_consumed..];
        let total_chunks = remaining_prompt.chunks(prefill_chunk).len();
        for (ci, chunk) in remaining_prompt.chunks(prefill_chunk).enumerate() {
            let is_last_chunk = ci + 1 == total_chunks;
            let cs = u32::try_from(chunk.len()).unwrap_or(1);
            ids_buf.write_slice(chunk)?;

            let gmask_buf = if is_last_chunk {
                grammar_mask_fn
                    .as_mut()
                    .and_then(|f| f(None))
                    .map(|words| {
                        let n = u32::try_from(words.len()).unwrap_or(0);
                        self.ctx.buffer_from_slice(&words).map(|b| (b, n))
                    })
                    .transpose()?
            } else {
                None
            };
            let pen_bufs = if is_last_chunk && sampling.has_penalties() {
                self.build_penalty_bufs(&freq_map)?
            } else {
                None
            };

            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                cs,
                cache,
                &prefill_scratch,
                None,
                prefill_h_buf.as_ref().map(B::Buffer::view),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                if is_last_chunk {
                    sampling
                } else {
                    SamplingConfig::default()
                },
                next_seed(),
                pen_bufs
                    .as_ref()
                    .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                true,
                is_last_chunk, // Skip final_hc + lm_head + argmax on non-last chunks!
                None,
            )?;

            // Prime the 1-layer MTP QSA cache on this prompt chunk!
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(prev_h)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h_buf.as_ref(),
                prev_chunk_last_h.as_ref(),
            ) {
                if had_prev_chunk_h {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        prev_h.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                if cs > 1 {
                    let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs - 1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    ph.view(),
                    prev_h.view(),
                    (cs - 1) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev_chunk_h = true;
            }
            batch.commit_and_wait()?;
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        if max_new_tokens == 0 {
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        let first_tok = tok_out_buf.read_scalar::<u32>(0)?;
        if sampling.has_penalties() {
            *freq_map.entry(first_tok).or_insert(0) += 1;
        }
        if let ControlFlow::Break(()) = on_token(first_tok) {
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        let decode_start = Instant::now();
        let mut emitted_count = 1_usize;
        let mut encode_secs_sum = 0.0_f64;
        let mut encode_steps = 0_usize;

        // -------------------------------------------------------------------
        // PATH A: Single-Token Decode (no MTP, or active grammar/penalties)
        // -------------------------------------------------------------------
        if !use_mtp {
            let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
            let mut last_tok = first_tok;
            let tok_slots = [
                self.ctx
                    .buffer_from_slice(&[i32::try_from(first_tok).unwrap_or(0)])?,
                self.ctx.alloc_buffer(4, Placement::Host)?,
            ];
            let can_double_buf = grammar_mask_fn.is_none()
                && !sampling.has_penalties()
                && !self.has_disk_ple()
                && !self.has_expert_cache();

            if can_double_buf {
                let t_e0 = Instant::now();
                let mut b1 = self.begin_decode_batch()?;
                self.encode_forward_core(
                    &mut b1,
                    tok_slots[0].view(),
                    1,
                    cache,
                    &decode_scratch,
                    None,
                    None,
                    tok_slots[1].view(),
                    None,
                    sampling,
                    next_seed(),
                    None,
                    None,
                    true,
                )?;
                let mut inflight = Some(b1.commit_async());
                encode_secs_sum += t_e0.elapsed().as_secs_f64();
                encode_steps += 1;
                let mut cur_out = 1_usize;

                while emitted_count < max_new_tokens {
                    let has_next = emitted_count + 1 < max_new_tokens;
                    let next_out = 1 - cur_out;
                    let next_h = if has_next {
                        let t_e = Instant::now();
                        let mut bn = self.begin_decode_batch()?;
                        self.encode_forward_core(
                            &mut bn,
                            tok_slots[cur_out].view(),
                            1,
                            cache,
                            &decode_scratch,
                            None,
                            None,
                            tok_slots[next_out].view(),
                            None,
                            sampling,
                            next_seed(),
                            None,
                            None,
                            true,
                        )?;
                        let h = bn.commit_async();
                        encode_secs_sum += t_e.elapsed().as_secs_f64();
                        encode_steps += 1;
                        Some(h)
                    } else {
                        None
                    };

                    if let Some(h) = inflight.take() {
                        h.wait()?;
                    }
                    let tok = tok_slots[cur_out].read_scalar::<u32>(0)?;
                    emitted_count += 1;
                    let stop =
                        matches!(on_token(tok), ControlFlow::Break(())) || eos_ids.contains(&tok);
                    if stop {
                        if let Some(h) = next_h {
                            let _ = h.wait();
                        }
                        break;
                    }
                    inflight = next_h;
                    cur_out = next_out;
                }
            } else {
                let mut in_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
                while emitted_count < max_new_tokens {
                    let gmask_buf = grammar_mask_fn
                        .as_mut()
                        .and_then(|f| f(Some(last_tok)))
                        .map(|words| {
                            let n = u32::try_from(words.len()).unwrap_or(0);
                            self.ctx.buffer_from_slice(&words).map(|b| (b, n))
                        })
                        .transpose()?;
                    let pen_bufs = if sampling.has_penalties() {
                        self.build_penalty_bufs(&freq_map)?
                    } else {
                        None
                    };
                    in_buf.write_slice(&[i32::try_from(last_tok).unwrap_or(0)])?;
                    let t_e = Instant::now();
                    let mut b = self.begin_decode_batch()?;
                    self.encode_forward_core(
                        &mut b,
                        in_buf.view(),
                        1,
                        cache,
                        &decode_scratch,
                        None,
                        None,
                        tok_out_buf.view(),
                        None,
                        sampling,
                        next_seed(),
                        pen_bufs
                            .as_ref()
                            .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                        gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                        true,
                    )?;
                    let h = b.commit_async();
                    encode_secs_sum += t_e.elapsed().as_secs_f64();
                    encode_steps += 1;
                    h.wait()?;

                    let tok = tok_out_buf.read_scalar::<u32>(0)?;
                    if sampling.has_penalties() {
                        *freq_map.entry(tok).or_insert(0) += 1;
                    }
                    last_tok = tok;
                    emitted_count += 1;
                    if matches!(on_token(tok), ControlFlow::Break(())) || eos_ids.contains(&tok) {
                        break;
                    }
                }
            }

            let decode_secs = decode_start.elapsed().as_secs_f64();
            #[allow(clippy::cast_precision_loss)]
            let mean_encode_us = if encode_steps > 0 {
                (encode_secs_sum * 1e6) / (encode_steps as f64)
            } else {
                0.0
            };
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us,
            });
        }

        // -------------------------------------------------------------------
        // PATH B: Single-Command-List Lightning MTP (K = draft_depth)
        //         Zero per-cycle buffer allocs + 0.00 ms deferred concurrent rollback!
        // -------------------------------------------------------------------
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            EngineError::InvalidInput("MTP requested without loaded MTP head".to_owned())
        })?;
        let verify_scratch = self.new_scratch_for_ctx(m_verify, cache.max_ctx)?;
        let mut verify_trace = self.new_verify_trace(m_verify)?;

        // Pre-allocated reusable GPU buffers (ZERO allocations inside decode loop!).
        let mut verify_ids_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, Placement::Host)?;
        let mut pending_toks_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, Placement::Host)?;
        let mut rollback_ids_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, Placement::Host)?;
        let draft_tok_bufs: Vec<B::Buffer> = (0..k_depth)
            .map(|_| self.ctx.alloc_buffer(4, Placement::Host))
            .collect::<std::result::Result<Vec<_>, BackendError>>()?;
        let mtp_chain_h = [
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
        ];
        let saved_verify_h = self.ctx.alloc_buffer(
            (m_verify as usize) * (hc_d as usize) * 2,
            Placement::DeviceUntracked,
        )?;
        if let Some(ref lh) = prev_chunk_last_h {
            let mut b0 = self.ctx.begin_concurrent_batch(true)?;
            self.pipes
                .copy_bf16_slice(&mut b0, lh.view(), saved_verify_h.view(), 0, 0, hc_d)?;
            b0.commit_and_wait()?;
        }

        let mut pending_sync_toks: Vec<i32> = Vec::with_capacity(m_verify as usize);
        pending_sync_toks.push(i32::try_from(first_tok).unwrap_or(0));
        let mut last_committed_tok = first_tok;
        let mut lookup = PromptLookupDrafter::new(prompt_ids);
        lookup.extend(&[first_tok]);
        let mut depth_model = crate::engine::mtp::DinkelbachDepthModel::new(k_depth);
        let mut draft_vocab = crate::engine::mtp::AdaptiveDraftVocab::new();
        draft_vocab.observe_tokens(prompt_ids, mtp.shortlist_vocab);
        draft_vocab.observe_tokens(&[first_tok], mtp.shortlist_vocab);

        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        let mut verify_cycles = 0_usize;
        let mut prompt_lookup_cycles = 0_usize;
        let mut mtp_synced_offset: u32 = cache
            .mtp_layer
            .as_ref()
            .and_then(LayerCache::qsa_offset)
            .unwrap_or(0);
        let mut prev_qsa_offsets = vec![0_u32; cache.layers.len()];
        let mut pending_rollback: Option<u32> = None;
        let mut verify_ids_arr = [0_i32; 8];
        let mut target_ids_arr = [0_u32; 8];

        while emitted_count < max_new_tokens {
            let rem = max_new_tokens - emitted_count;
            let cap_k = k_depth.min(rem.saturating_sub(1));
            let cur_k = if cap_k == 0 {
                0
            } else {
                depth_model.choose_k(cap_k)
            };
            if cur_k == 0 {
                let t_cycle = Instant::now();
                let sync_len = u32::try_from(pending_sync_toks.len()).unwrap_or(1);
                pending_toks_buf.write_slice(&pending_sync_toks)?;
                verify_ids_buf.write_slice(&[i32::try_from(last_committed_tok).unwrap_or(0)])?;
                let mut b = self.begin_decode_batch()?;
                if let Some(rb_len) = pending_rollback.take() {
                    self.encode_rollback_partial_verify(
                        &mut b,
                        cache,
                        &verify_trace,
                        rollback_ids_buf.view(),
                        rb_len,
                    )?;
                    b.barrier()?;
                }
                if cap_k > 0 {
                    if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                        let h_slice =
                            saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                        mtp.encode_step_nvme(
                            &*self.ctx,
                            &mut b,
                            &self.pipes,
                            tc,
                            &self.embed,
                            h_slice,
                            pending_toks_buf.view(),
                            sync_len,
                            mtp_c,
                            &verify_scratch,
                            &mut cache.host_tok_idx_buf,
                            &mut cache.q4_accum_buf,
                            None,
                            None,
                        )?;
                        mtp_synced_offset += sync_len;
                    }
                    if let Some(offset) = cache
                        .mtp_layer
                        .as_mut()
                        .and_then(LayerCache::qsa_offset_mut)
                    {
                        *offset = mtp_synced_offset;
                    }
                    b.barrier()?;
                }
                self.encode_forward_core(
                    &mut b,
                    verify_ids_buf.view(),
                    1,
                    cache,
                    &verify_scratch,
                    None,
                    (cap_k > 0).then(|| saved_verify_h.view()),
                    tok_out_buf.view(),
                    None,
                    sampling,
                    next_seed(),
                    None,
                    None,
                    true,
                )?;
                b.commit_and_wait()?;
                if cap_k > 0 {
                    depth_model.observe(0, 0, t_cycle.elapsed().as_secs_f32() * 1000.0);
                }
                let tok = tok_out_buf.read_scalar::<u32>(0)?;
                emitted_count += 1;
                draft_vocab.observe_tokens(&[tok], mtp.shortlist_vocab);
                pending_sync_toks.clear();
                pending_sync_toks.push(i32::try_from(tok).unwrap_or(0));
                last_committed_tok = tok;
                lookup.extend(&[tok]);
                if matches!(on_token(tok), ControlFlow::Break(()))
                    || eos_ids.contains(&tok)
                    || emitted_count >= max_new_tokens
                {
                    break;
                }
                continue;
            }
            let cur_m = u32::try_from(cur_k + 1).unwrap_or(3);
            let cur_m_usize = cur_m as usize;

            for (dst, l) in prev_qsa_offsets.iter_mut().zip(cache.layers.iter()) {
                *dst = l.qsa_offset().unwrap_or(0);
            }
            let prev_processed = cache.processed_tokens;

            // Check 6-gram Prompt Lookup (0.00 ms GPU draft!).
            let lookup_draft = lookup.try_draft(cur_k);

            let sync_len = u32::try_from(pending_sync_toks.len()).unwrap_or(1);
            pending_toks_buf.write_slice(&pending_sync_toks)?;
            if let Some(ref pl_toks) = lookup_draft {
                verify_ids_arr[0] = i32::try_from(last_committed_tok).unwrap_or(0);
                for (j, &d_tok) in pl_toks.iter().enumerate() {
                    verify_ids_arr[j + 1] = i32::try_from(d_tok).unwrap_or(0);
                }
                verify_ids_buf.write_slice(&verify_ids_arr[..cur_m_usize])?;
            } else {
                verify_ids_buf.write_slice(&[i32::try_from(last_committed_tok).unwrap_or(0)])?;
            }

            let t_enc = Instant::now();
            let active_draft_vocab = draft_vocab.active_vocab(mtp.shortlist_vocab);
            let mut batch = self.begin_decode_batch()?;

            // 0.00 ms Deferred Partial Rollback: runs 100% CONCURRENTLY with MTP drafting!
            if let Some(rb_len) = pending_rollback.take() {
                self.encode_rollback_partial_verify(
                    &mut batch,
                    cache,
                    &verify_trace,
                    rollback_ids_buf.view(),
                    rb_len,
                )?;
            }

            if lookup_draft.is_some() {
                if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                    let h_slice =
                        saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_slice,
                        pending_toks_buf.view(),
                        sync_len,
                        mtp_c,
                        &verify_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                    mtp_synced_offset += sync_len;
                }
                prompt_lookup_cycles += 1;
            } else {
                let mtp_c = cache.mtp_layer.as_mut().ok_or_else(|| {
                    EngineError::InvalidInput("missing MTP layer cache".to_owned())
                })?;

                let h_slice = saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                mtp.encode_step_nvme_with_vocab(
                    &*self.ctx,
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    h_slice,
                    pending_toks_buf.view(),
                    sync_len,
                    mtp_c,
                    &verify_scratch,
                    &mut cache.host_tok_idx_buf,
                    &mut cache.q4_accum_buf,
                    Some(mtp_chain_h[0].view()),
                    Some(draft_tok_bufs[0].view()),
                    Some(active_draft_vocab),
                )?;
                mtp_synced_offset += sync_len;
                self.pipes.mtp_pack_token(
                    &mut batch,
                    draft_tok_bufs[0].view(),
                    verify_ids_buf.view(),
                    0,
                    1,
                )?;

                for j in 1..cur_k {
                    let prev_h_slot = (j - 1) & 1;
                    let next_h_slot = j & 1;
                    mtp.encode_step_nvme_with_vocab(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        mtp_chain_h[prev_h_slot].view(),
                        draft_tok_bufs[j - 1].view(),
                        1,
                        mtp_c,
                        &verify_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        Some(mtp_chain_h[next_h_slot].view()),
                        Some(draft_tok_bufs[j].view()),
                        Some(active_draft_vocab),
                    )?;
                    self.pipes.mtp_pack_token(
                        &mut batch,
                        draft_tok_bufs[j].view(),
                        verify_ids_buf.view(),
                        0,
                        u32::try_from(j + 1).unwrap_or(1),
                    )?;
                }
            }

            // Rewind MTP QSA cache back to `mtp_synced_offset`.
            if let Some(offset) = cache
                .mtp_layer
                .as_mut()
                .and_then(LayerCache::qsa_offset_mut)
            {
                *offset = mtp_synced_offset;
            }

            // Single barrier synchronizes BOTH deferred partial rollback AND `verify_ids_buf`!
            batch.barrier()?;

            // Main-Model 40-Layer Verify (`M = cur_k + 1`) IN THE EXACT SAME COMMAND BUFFER!
            let verify_seed = next_seed();
            self.encode_forward_core(
                &mut batch,
                verify_ids_buf.view(),
                cur_m,
                cache,
                &verify_scratch,
                Some(&verify_trace),
                Some(saved_verify_h.view()),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                sampling,
                verify_seed,
                None,
                None,
                false, // verify ALL `cur_m` positions!
            )?;

            let committed = batch.commit_async();
            encode_secs_sum += t_enc.elapsed().as_secs_f64();
            encode_steps += 1;
            committed.wait()?;
            let cycle_ms = t_enc.elapsed().as_secs_f32() * 1000.0;

            verify_ids_buf.read_into(&mut verify_ids_arr[..cur_m_usize])?;
            tok_out_buf.read_into(&mut target_ids_arr[..cur_m_usize])?;
            let accepted = matched_draft_len(
                &verify_ids_arr[..cur_m_usize],
                &target_ids_arr[..cur_m_usize],
            );

            if lookup_draft.is_none() {
                depth_model.observe(cur_k, accepted, cycle_ms);
            }
            total_drafted += cur_k;
            total_accepted += accepted;
            verify_cycles += 1;

            let mut newly_emitted: Vec<u32> = Vec::with_capacity(accepted + 1);
            for j in 0..accepted {
                newly_emitted.push(u32::try_from(verify_ids_arr[j + 1]).unwrap_or(0));
            }
            let bonus_tok = target_ids_arr[accepted];
            newly_emitted.push(bonus_tok);

            let committed_len = u32::try_from(accepted + 1).unwrap_or(1);

            // O(1) zero-copy handle swap on full accept, OR 0.00 ms deferred concurrent rollback!
            if accepted == cur_k {
                Self::swap_commit_verify_state(cache, &mut verify_trace);
            } else {
                Self::apply_partial_qsa_rollback(
                    cache,
                    &prev_qsa_offsets,
                    prev_processed,
                    committed_len,
                );
                rollback_ids_buf.write_slice(&verify_ids_arr[..cur_m_usize])?;
                pending_rollback = Some(committed_len);
            }

            pending_sync_toks.clear();
            for &t in &newly_emitted {
                pending_sync_toks.push(i32::try_from(t).unwrap_or(0));
            }
            last_committed_tok = bonus_tok;
            lookup.extend(&newly_emitted);
            draft_vocab.observe_tokens(&newly_emitted, mtp.shortlist_vocab);

            let mut should_stop = false;
            for tok in newly_emitted {
                emitted_count += 1;
                if matches!(on_token(tok), ControlFlow::Break(()))
                    || eos_ids.contains(&tok)
                    || emitted_count >= max_new_tokens
                {
                    should_stop = true;
                    break;
                }
            }
            if should_stop {
                break;
            }
        }

        // Flush any deferred partial rollback + save final `last_h` on `cache` in ONE batch!
        let final_h = self
            .ctx
            .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?;
        let last_row_idx = u32::try_from(pending_sync_toks.len().saturating_sub(1)).unwrap_or(0);
        let mut b_end = self.ctx.begin_concurrent_batch(true)?;
        if let Some(rb_len) = pending_rollback.take() {
            self.encode_rollback_partial_verify(
                &mut b_end,
                cache,
                &verify_trace,
                rollback_ids_buf.view(),
                rb_len,
            )?;
        }
        self.pipes.copy_bf16_slice(
            &mut b_end,
            saved_verify_h.view(),
            final_h.view(),
            last_row_idx * hc_d,
            0,
            hc_d,
        )?;
        b_end.commit_and_wait()?;
        cache.last_h = Some(final_h);

        let decode_secs = decode_start.elapsed().as_secs_f64();
        #[allow(clippy::cast_precision_loss)]
        let mean_encode_us = if encode_steps > 0 {
            (encode_secs_sum * 1e6) / (encode_steps as f64)
        } else {
            0.0
        };

        Ok(MtpReport {
            token_ids: Vec::new(),
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs,
            total_drafted,
            total_accepted,
            verify_cycles,
            prompt_lookup_cycles,
            mean_encode_us,
        })
    }

    /// Production streaming generation entry point for `qwen4-rs-server` (Phase M4):
    /// supports dynamic KV capacity growth, mid-prefill prefix-cache checkpoints, cooperative
    /// cancellation (`AtomicBool`), `llguidance` structured-output grammar masking, exact
    /// `cached_generated_ids` state accounting, and single-CommandBuffer Lightning MTP!
    ///
    /// # Errors
    ///
    /// Propagates GPU backend, invalid-input, or grammar driver errors.
    /// Creates a cooperatively preemptible [`StreamSession`] over `cache` so the server
    /// actor can interleave prefill chunks and decode quanta across concurrent agents without
    /// head-of-line blocking.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn start_stream_session(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut ModelCache<B>,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        has_grammar: bool,
        checkpoints: &[usize],
    ) -> Result<StreamSession<B>> {
        StreamSession::start(
            self,
            new_prompt_ids,
            cached_prefix_tokens,
            cache,
            params,
            eos_ids,
            mtp_enabled,
            mtp_draft_depth,
            has_grammar,
            checkpoints,
        )
    }

    /// Production streaming generation entry point for `qwen4-rs-server` (runs a
    /// [`StreamSession`] to completion in one call).
    ///
    /// # Errors
    ///
    /// Propagates GPU backend, invalid-input, or grammar driver errors.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_server_stream<G, F, C>(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut ModelCache<B>,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        cancel: &AtomicBool,
        checkpoints: &[usize],
        mut on_checkpoint: C,
        mut grammar: Option<&mut G>,
        mut on_token: F,
    ) -> Result<StreamGenerationStats>
    where
        G: GrammarDriver,
        F: FnMut(u32) -> bool,
        C: FnMut(&ModelCache<B>, usize),
    {
        let mut session = self.start_stream_session(
            new_prompt_ids,
            cached_prefix_tokens,
            cache,
            params,
            eos_ids,
            mtp_enabled,
            mtp_draft_depth,
            grammar.is_some(),
            checkpoints,
        )?;
        loop {
            match session.step(
                self,
                cache,
                cancel,
                usize::MAX,
                grammar.as_deref_mut(),
                &mut on_checkpoint,
                &mut on_token,
            )? {
                StreamStepOutcome::Continue => {}
                StreamStepOutcome::Finished(stats) => return Ok(stats),
            }
        }
    }

    /// O(1) zero-copy commit after full speculative acceptance (`accepted == cur_k`): swaps the 30
    /// DeltaNet `recurrent_state` GPU buffer handles with `trace.gdn[li].rec_next` in nanoseconds!
    pub(crate) fn swap_commit_verify_state(cache: &mut ModelCache<B>, trace: &mut VerifyTrace<B>) {
        for (lcache, gtr_opt) in cache.layers.iter_mut().zip(trace.gdn.iter_mut()) {
            if let (
                LayerCache::DeltaNet {
                    recurrent_state, ..
                },
                Some(gtr),
            ) = (lcache, gtr_opt.as_mut())
            {
                std::mem::swap(recurrent_state, &mut gtr.rec_next);
            }
        }
    }

    /// O(1) CPU metadata rollback for QSA KV offsets and `processed_tokens` right after partial
    /// speculative acceptance (`committed_len = accepted + 1 <= K`).
    pub(crate) fn apply_partial_qsa_rollback(
        cache: &mut ModelCache<B>,
        prev_qsa_offsets: &[u32],
        prev_processed: u32,
        committed_len: u32,
    ) {
        for (li, lcache) in cache.layers.iter_mut().enumerate() {
            if let (Some(offset), Some(&prev_off)) =
                (lcache.qsa_offset_mut(), prev_qsa_offsets.get(li))
            {
                *offset = prev_off.saturating_add(committed_len);
            }
        }
        cache.processed_tokens = prev_processed.saturating_add(committed_len);
    }

    /// Encodes all 30 DeltaNet + 1 PLE partial-accept rollbacks directly into `batch` (0.00 ms
    /// deferred rollback running CONCURRENTLY with the next cycle's MTP draft, `clade:RFC-69`!).
    /// Uses `trace.y_scratch` so it is 100% disjoint from `Scratch` and `cache.mtp_layer`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rollback_partial_verify(
        &self,
        batch: &mut B::Batch,
        cache: &mut ModelCache<B>,
        trace: &VerifyTrace<B>,
        verify_ids: B::View<'_>,
        committed_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let conv_keep = tc.linear_conv_kernel_dim - 1;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let ple_keep = (tc.ple_conv_kernel_size - 1) * u32::try_from(tc.ngram_size).unwrap_or(3);
        let tail_len = u32::try_from(tc.ngram_size.saturating_sub(1)).unwrap_or(2);
        let y_scratch = trace.y_scratch.view();

        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            if let (
                Mixer::Gdn(gdn),
                LayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ple_conv_state,
                    ple_ngram_tail,
                    ple_active,
                },
            ) = (&layer.mixer, lcache)
            {
                let Some(gtr) = trace.gdn.get(li).and_then(Option::as_ref) else {
                    continue;
                };
                // `recurrent_state` still holds the untouched pre-verify matrix (verify wrote
                // `gtr.rec_next`!). Replay `committed_len` steps in-place!
                let rb_gdn_p = GdnParams {
                    s: committed_len,
                    hk: tc.linear_num_key_heads,
                    hv: tc.linear_num_value_heads,
                    d: tc.linear_key_head_dim,
                    conv_k: tc.linear_conv_kernel_dim,
                    in_stride: gdn.in_proj.out_dim(),
                    z_off: gdn.splits[0],
                    b_off: gdn.splits[1],
                    a_off: gdn.splits[2],
                    use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                    eps: tc.rms_norm_eps,
                };
                self.pipes.gdn_step_only_typed(
                    batch,
                    gtr.q.view(),
                    gtr.k.view(),
                    gtr.v.view(),
                    gtr.g.view(),
                    gtr.beta.view(),
                    recurrent_state.view(),
                    y_scratch,
                    recurrent_state.view(),
                    rb_gdn_p,
                    self.gdn_state_dtype.storage_mode(),
                )?;

                let cur_c = *conv_active;
                let prev_c = 1 - cur_c;
                self.pipes.gdn_conv_rollback(
                    batch,
                    conv_state[prev_c].view(),
                    gtr.in_proj.view(),
                    conv_state[cur_c].view(),
                    conv_dim,
                    gdn.in_proj.out_dim(),
                    conv_keep,
                    committed_len,
                )?;

                if let (Some(ple_cs), Some(ple_nt)) = (ple_conv_state, ple_ngram_tail) {
                    let cur_p = *ple_active;
                    let prev_p = 1 - cur_p;
                    self.pipes.ple_rollback(
                        batch,
                        ple_cs[prev_p].view(),
                        trace.ple_conv_in.view(),
                        ple_cs[cur_p].view(),
                        ple_nt[prev_p].view(),
                        verify_ids,
                        ple_nt[cur_p].view(),
                        hc_d,
                        ple_keep,
                        tail_len,
                        committed_len,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Returns `true` when equal-width `W <= 8` speculative tree verification can run on `cache`.
    #[must_use]
    pub(crate) fn can_use_spec_tree(&self, cache: &ModelCache<B>, max_d: usize) -> bool {
        let tc = &self.config.text_config;
        max_d > 1
            && self.pipes.has_spec_tree_w8()
            && !cache.is_paged()
            && self.gdn_state_dtype != GdnStateDtype::Fp16
            && tc.linear_key_head_dim == 128
            && cache
                .processed_tokens
                .saturating_add(max_d as u32)
                .saturating_add(1)
                <= tc.indexer_budget
    }

    /// Dispatches a deferred chain partial rollback or equal-width tree commit into `batch`.
    pub(crate) fn encode_pending_dflash_commit(
        &self,
        batch: &mut B::Batch,
        cache: &mut ModelCache<B>,
        trace: &VerifyTrace<B>,
        verify_ids: B::View<'_>,
        pending: PendingDFlashCommit,
    ) -> Result<()> {
        match pending {
            PendingDFlashCommit::Chain(rb_len) => {
                self.encode_rollback_partial_verify(batch, cache, trace, verify_ids, rb_len)
            }
            PendingDFlashCommit::Tree {
                meta,
                prev_qsa_offsets,
                needs_kv_compact,
            } => self.encode_commit_tree_verify(
                batch,
                cache,
                trace,
                verify_ids,
                meta,
                &prev_qsa_offsets,
                needs_kv_compact,
            ),
        }
    }

    /// Commits an equal-width `W <= 8` tree verification accept along `tree.accepted_rows`
    /// (`clade:DES-476` P3): replays GDN recurrent & conv states, PLE conv & n-gram tail,
    /// compacts QSA KV in-place when a side branch was accepted, and updates QSA indexer keys!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_commit_tree_verify(
        &self,
        batch: &mut B::Batch,
        cache: &mut ModelCache<B>,
        trace: &VerifyTrace<B>,
        verify_ids: B::View<'_>,
        tree: SpecTreeMetaW8,
        prev_qsa_offsets: &[u32],
        needs_kv_compact: bool,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let conv_dim =
            (2 * tc.linear_num_key_heads + tc.linear_num_value_heads) * tc.linear_key_head_dim;
        let conv_keep = tc.linear_conv_kernel_dim - 1;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let ple_keep = (tc.ple_conv_kernel_size - 1) * u32::try_from(tc.ngram_size).unwrap_or(3);
        let tail_len = u32::try_from(tc.ngram_size.saturating_sub(1)).unwrap_or(2);
        let rotary_dim = tc.rotary_dim();
        let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
        let r = tc.indexer_compress_ratio.max(1);

        for (li, (layer, lcache)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            match (&layer.mixer, lcache) {
                (
                    Mixer::Gdn(gdn),
                    LayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        ple_conv_state,
                        ple_ngram_tail,
                        ple_active,
                    },
                ) => {
                    let Some(gtr) = trace.gdn.get(li).and_then(Option::as_ref) else {
                        continue;
                    };
                    let rb_gdn_p = GdnParams {
                        s: tree.accepted_len,
                        hk: tc.linear_num_key_heads,
                        hv: tc.linear_num_value_heads,
                        d: tc.linear_key_head_dim,
                        conv_k: tc.linear_conv_kernel_dim,
                        in_stride: gdn.in_proj.out_dim(),
                        z_off: gdn.splits[0],
                        b_off: gdn.splits[1],
                        a_off: gdn.splits[2],
                        use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                        eps: tc.rms_norm_eps,
                    };
                    self.pipes.gdn_replay_rows_typed(
                        batch,
                        gtr.q.view(),
                        gtr.k.view(),
                        gtr.v.view(),
                        gtr.g.view(),
                        gtr.beta.view(),
                        recurrent_state.view(),
                        rb_gdn_p,
                        tree,
                        self.gdn_state_dtype.storage_mode(),
                    )?;

                    let cur_c = *conv_active;
                    let nxt_c = 1 - cur_c;
                    self.pipes.gdn_conv_rollback_rows(
                        batch,
                        conv_state[cur_c].view(),
                        gtr.in_proj.view(),
                        conv_state[nxt_c].view(),
                        conv_dim,
                        gdn.in_proj.out_dim(),
                        conv_keep,
                        tree,
                    )?;
                    *conv_active = nxt_c;

                    if let (Some(ple_cs), Some(ple_nt)) = (ple_conv_state, ple_ngram_tail) {
                        let cur_p = *ple_active;
                        let nxt_p = 1 - cur_p;
                        self.pipes.ple_rollback_rows(
                            batch,
                            ple_cs[cur_p].view(),
                            trace.ple_conv_in.view(),
                            ple_cs[nxt_p].view(),
                            ple_nt[cur_p].view(),
                            verify_ids,
                            ple_nt[nxt_p].view(),
                            hc_d,
                            ple_keep,
                            tail_len,
                            tree,
                        )?;
                        *ple_active = nxt_p;
                    }
                }
                (
                    Mixer::Qsa(qsa),
                    LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        pending_k,
                        block_keys,
                        max_ctx,
                        ..
                    },
                ) => {
                    let prev_off = prev_qsa_offsets.get(li).copied().unwrap_or(0);
                    if needs_kv_compact {
                        let qsa_p = QsaParams {
                            s: tree.width,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: prev_off,
                            max_ctx: *max_ctx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: (tc.head_dim as f32).sqrt().recip(),
                        };
                        self.pipes.qsa_compact_tree_kv(
                            batch,
                            k_cache.view(),
                            v_cache.view(),
                            qsa_p,
                            tree,
                        )?;
                    }
                    if let Some(saved_idx_k) = trace.qsa_idx_k.get(li).and_then(Option::as_ref) {
                        let new_off = prev_off.saturating_add(tree.accepted_len);
                        let idx_p = IndexerParams {
                            s: tree.accepted_len,
                            in_stride: qsa.in_proj.out_dim(),
                            idx_off: qsa.splits[2],
                            n_heads: tc.indexer_n_heads,
                            head_dim: tc.indexer_head_dim,
                            rotary_dim,
                            r,
                            prev_offset: prev_off,
                            n_blocks: new_off / r,
                            block_topk: tc.indexer_budget / r,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: (tc.indexer_head_dim as f32).sqrt().recip(),
                        };
                        self.pipes.qsa_indexer_update_rows(
                            batch,
                            saved_idx_k.view(),
                            qsa.idx_k_norm.view(),
                            pending_k.view(),
                            block_keys.view(),
                            idx_p,
                            tree,
                        )?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Profiles one `S = 1` decode step broken down by operator family (ms) to pinpoint any
    /// remaining hardware bottleneck (`clade:DES-398`).
    ///
    /// # Errors
    ///
    /// Propagates GPU backend errors.
    pub fn profile_decode_breakdown(&self) -> Result<Vec<(&'static str, f64)>> {
        let tc = &self.config.text_config;
        let mut cache = self.new_cache(512)?;
        let scratch = self.new_scratch(1)?;
        let tok = self.ctx.buffer_from_slice(&[42_i32])?;
        let out_tok = self.ctx.alloc_buffer(4, Placement::Host)?;

        // Warm up 5 steps so all weights are resident in GPU page tables.
        for _ in 0..5 {
            let mut b = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut b,
                tok.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )?;
            b.commit_and_wait()?;
        }

        let a = &scratch.arena;
        let h_v = a.view(scratch.h_stream)?;
        let h_alt_v = a.view(scratch.h_stream_alt)?;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let inj_b_v = a.view(scratch.inject_b)?;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let q_v = a.view(scratch.q_buf)?;
        let k_v = a.view(scratch.k_buf)?;
        let v_v = a.view(scratch.v_buf)?;
        let g_v = a.view(scratch.g_buf)?;
        let beta_v = a.view(scratch.beta_buf)?;
        let gdn_y_v = a.view(scratch.gdn_y)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;
        let block_out_v = a.view(scratch.block_out)?;
        let logits_v = a.view(scratch.logits)?;

        let (d, hc, lr) = (tc.hidden_size, tc.hc_count, tc.hc_lowrank_dim);
        let norm_p = HcNormParams {
            s: 1,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let iters = 10_usize;

        let bench = |f: &mut dyn FnMut(&mut B::Batch) -> Result<()>| -> Result<f64> {
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut b = self.begin_decode_batch()?;
                f(&mut b)?;
                b.commit_and_wait()?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / (iters as f64))
        };

        let ms_hc = bench(&mut |b| {
            let mut hc_cur = h_v;
            let mut hc_alt = h_alt_v;
            for layer in &self.layers {
                let n1 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.attn_hc,
                    hc_cur,
                    hc_alt,
                    None,
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    inj_a_v,
                    norm_p,
                    lr,
                )?;
                if n1 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
                let n2 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.mlp_hc,
                    hc_cur,
                    hc_alt,
                    Some(PendingInject::Bf16(block_out_v, inj_a_v)),
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    inj_b_v,
                    norm_p,
                    lr,
                )?;
                if n2 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
            }
            let _ = encode_hc_block(
                b,
                &self.pipes,
                &self.final_hc,
                hc_cur,
                hc_alt,
                Some(PendingInject::Bf16(block_out_v, inj_b_v)),
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                inj_a_v,
                norm_p,
                lr,
            )?;
            Ok(())
        })?;

        let ms_gdn_proj = bench(&mut |b| {
            for layer in &self.layers {
                if let Mixer::Gdn(gdn) = &layer.mixer {
                    gdn.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, 1)?;
                    b.barrier()?;
                    gdn.encode_out_proj(&self.pipes, b, attn_gated_v, block_out_v, 1)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let ms_gdn_core = bench(&mut |b| {
            for (li, layer) in self.layers.iter().enumerate() {
                if let (
                    Mixer::Gdn(gdn),
                    LayerCache::DeltaNet {
                        conv_state,
                        recurrent_state,
                        ..
                    },
                ) = (&layer.mixer, &cache.layers[li])
                {
                    let prof_gdn_p = GdnParams {
                        s: 1,
                        hk: tc.linear_num_key_heads,
                        hv: tc.linear_num_value_heads,
                        d: tc.linear_key_head_dim,
                        conv_k: tc.linear_conv_kernel_dim,
                        in_stride: gdn.in_proj.out_dim(),
                        z_off: gdn.splits[0],
                        b_off: gdn.splits[1],
                        a_off: gdn.splits[2],
                        use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                        eps: tc.rms_norm_eps,
                    };
                    if self.gdn_state_dtype.is_compact() {
                        self.pipes.gdn_pre_gbeta(
                            b,
                            in_proj_v,
                            conv_state[0].view(),
                            conv_state[1].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            q_v,
                            k_v,
                            v_v,
                            g_v,
                            beta_v,
                            prof_gdn_p,
                        )?;
                        b.barrier()?;
                        self.pipes.gdn_step_and_norm_gated_typed(
                            b,
                            q_v,
                            k_v,
                            v_v,
                            g_v,
                            beta_v,
                            recurrent_state.view(),
                            gdn_y_v,
                            recurrent_state.view(),
                            in_proj_v,
                            gdn.norm_w.view(),
                            attn_gated_v,
                            prof_gdn_p,
                            self.gdn_state_dtype.storage_mode(),
                        )?;
                    } else {
                        self.pipes.gdn_core(
                            b,
                            in_proj_v,
                            conv_state[0].view(),
                            conv_state[1].view(),
                            gdn.conv_w.view(),
                            gdn.a_log.view(),
                            gdn.dt_bias.view(),
                            gdn.norm_w.view(),
                            recurrent_state.view(),
                            recurrent_state.view(),
                            q_v,
                            k_v,
                            v_v,
                            g_v,
                            beta_v,
                            gdn_y_v,
                            attn_gated_v,
                            prof_gdn_p,
                        )?;
                    }
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let ms_qsa = bench(&mut |b| {
            for (li, layer) in self.layers.iter().enumerate() {
                if let (
                    Mixer::Qsa(qsa),
                    LayerCache::Qsa {
                        k_cache,
                        v_cache,
                        max_ctx,
                        offset,
                        ..
                    },
                ) = (&layer.mixer, &cache.layers[li])
                {
                    qsa.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, 1)?;
                    b.barrier()?;
                    let rotary_dim = tc.rotary_dim();
                    self.pipes.qsa_dense_gated(
                        b,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        attn_gated_v,
                        QsaParams {
                            s: 1,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: *offset,
                            max_ctx: *max_ctx,
                            eps: tc.rms_norm_eps,
                            log_theta_inv: -2.0_f32 * tc.rope_parameters.rope_theta.log2()
                                / (rotary_dim as f32),
                            scale: (tc.head_dim as f32).sqrt().recip(),
                        },
                    )?;
                    b.barrier()?;
                    qsa.encode_o_proj(&self.pipes, b, attn_gated_v, block_out_v, 1)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let ms_moe = bench(&mut |b| {
            for layer in &self.layers {
                encode_moe_block(b, &self.pipes, tc, &layer.mlp, &scratch, 1)?;
            }
            Ok(())
        })?;

        let ms_lm = bench(&mut |b| {
            self.lm_head
                .encode_matmul(&self.pipes, b, mixed_v, logits_v, 1)?;
            b.barrier()?;
            self.pipes.argmax_bf16_mapped(
                b,
                logits_v,
                out_tok.view(),
                self.vocab_c2o(),
                1,
                self.active_vocab(),
            )?;
            b.barrier()?;
            Ok(())
        })?;

        let ms_full = bench(&mut |b| {
            self.encode_forward_and_argmax(
                b,
                tok.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )
        })?;

        // Measure 20 consecutive steps with distinct token IDs (realistic PLE random-row access).
        let mut tbuf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let t_rand = Instant::now();
        for step in 0..20_i32 {
            tbuf.write_slice(&[1000 + step * 997])?;
            let mut b = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut b,
                tbuf.view(),
                1,
                &mut cache,
                &scratch,
                out_tok.view(),
                true,
            )?;
            b.commit_and_wait()?;
        }
        let ms_full_rand = t_rand.elapsed().as_secs_f64() * 1e3 / 20.0;

        Ok(vec![
            ("81x HC", ms_hc),
            ("30x GDN proj", ms_gdn_proj),
            ("30x GDN core", ms_gdn_core),
            ("10x QSA", ms_qsa),
            ("40x MoE+shared", ms_moe),
            ("lm_head+argmax", ms_lm),
            ("FULL 1-step", ms_full),
            ("FULL rand-tok", ms_full_rand),
        ])
    }

    /// Profiles per-stage latency (`ms/step`) of a continuous-batching decode step at `B =
    /// caches.len()` using the live `caches` and `ws` right after real decode steps (so `mixed_in`
    /// carries genuine distinct or same-prompt activations and realistic MoE expert routing).
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    #[allow(clippy::too_many_lines)]
    pub fn profile_batched_decode_breakdown(
        &self,
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<(&'static str, f64)>> {
        let b_usize = caches.len();
        let s = u32::try_from(b_usize).map_err(|_| {
            EngineError::InvalidInput(format!("batch size {b_usize} overflows u32"))
        })?;
        let tc = &self.config.text_config;
        let max_ctx_needed = caches.iter().map(|c| c.max_ctx).max().unwrap_or(ws.max_ctx);
        self.ensure_batched_workspace(ws, s, max_ctx_needed)?;
        let _ = self.fill_batched_slot_table_ring(ws, 0, caches)?;

        let a = &ws.scratch.arena;
        let h_v = a.view(ws.scratch.h_stream)?;
        let h_alt_v = a.view(ws.scratch.h_stream_alt)?;
        let normed_v = a.view(ws.scratch.normed)?;
        let hc_down_v = a.view(ws.scratch.hc_down)?;
        let hc_w_v = a.view(ws.scratch.hc_w)?;
        let hc_up_v = a.view(ws.scratch.hc_up)?;
        let mixed_v = a.view(ws.scratch.mixed_in)?;
        let inj_a_v = a.view(ws.scratch.inject_a)?;
        let in_proj_v = a.view(ws.scratch.in_proj_all)?;
        let q_v = a.view(ws.scratch.q_buf)?;
        let k_v = a.view(ws.scratch.k_buf)?;
        let v_v = a.view(ws.scratch.v_buf)?;
        let g_v = a.view(ws.scratch.g_buf)?;
        let beta_v = a.view(ws.scratch.beta_buf)?;
        let gdn_y_v = a.view(ws.scratch.gdn_y)?;
        let attn_gated_v = a.view(ws.scratch.attn_gated)?;
        let block_out_v = a.view(ws.scratch.block_out)?;
        let logits_v = a.view(ws.scratch.logits)?;
        let out_tok_v = ws.out_tok_buf.view();

        let (d, hc, lr) = (tc.hidden_size, tc.hc_count, tc.hc_lowrank_dim);
        let norm_p = HcNormParams {
            s,
            hc,
            d,
            eps: tc.rms_norm_eps,
        };
        let iters = 10_usize;

        let bench = |f: &mut dyn FnMut(&mut B::Batch) -> Result<()>| -> Result<f64> {
            // 1 warmup + `iters` measured
            {
                let mut b = self.ctx.begin_concurrent_batch(false)?;
                f(&mut b)?;
                b.commit_and_wait()?;
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut b = self.ctx.begin_concurrent_batch(false)?;
                f(&mut b)?;
                b.commit_and_wait()?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / (iters as f64))
        };

        let ms_hc = bench(&mut |b| {
            let mut hc_cur = h_v;
            let mut hc_alt = h_alt_v;
            for layer in &self.layers {
                let n1 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.attn_hc,
                    hc_cur,
                    hc_alt,
                    None,
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    inj_a_v,
                    norm_p,
                    lr,
                )?;
                if n1 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
                let n2 = encode_hc_block(
                    b,
                    &self.pipes,
                    &layer.mlp_hc,
                    hc_cur,
                    hc_alt,
                    None,
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    inj_a_v,
                    norm_p,
                    lr,
                )?;
                if n2 == hc_alt {
                    std::mem::swap(&mut hc_cur, &mut hc_alt);
                }
            }
            let _ = encode_hc_block(
                b,
                &self.pipes,
                &self.final_hc,
                hc_cur,
                hc_alt,
                None,
                normed_v,
                hc_down_v,
                hc_w_v,
                hc_up_v,
                mixed_v,
                inj_a_v,
                norm_p,
                lr,
            )?;
            Ok(())
        })?;

        let ms_gdn_proj = bench(&mut |b| {
            for layer in &self.layers {
                if let Mixer::Gdn(gdn) = &layer.mixer {
                    gdn.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, s)?;
                    b.barrier()?;
                    gdn.encode_out_proj(&self.pipes, b, gdn_y_v, block_out_v, s)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        let slot_table_v = ws.slot_table.as_ref().map(B::Buffer::view);
        let ms_gdn_core = bench(&mut |b| {
            if let Some(st_v) = slot_table_v {
                for (li, layer) in self.layers.iter().enumerate() {
                    if let Mixer::Gdn(gdn) = &layer.mixer {
                        let gdn_slots_v =
                            st_v.subslice(ws.layer_slot_offs[li], b_usize * GDN_SLOT_DESC_BYTES)?;
                        let gdn_p = GdnParams {
                            s,
                            hk: tc.linear_num_key_heads,
                            hv: tc.linear_num_value_heads,
                            d: tc.linear_key_head_dim,
                            conv_k: tc.linear_conv_kernel_dim,
                            in_stride: gdn.in_proj.out_dim(),
                            z_off: gdn.splits[0],
                            b_off: gdn.splits[1],
                            a_off: gdn.splits[2],
                            use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                            eps: tc.rms_norm_eps,
                        };
                        if self.pipes.has_gdn_fused_step_batched()
                            && gdn_p.d == 128
                            && gdn_p.conv_k == 4
                        {
                            self.pipes.gdn_fused_step_batched(
                                b,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                gdn.norm_w.view(),
                                attn_gated_v,
                                gdn_p,
                                self.gdn_state_dtype.storage_mode(),
                            )?;
                            b.barrier()?;
                        } else {
                            self.pipes.gdn_pre_gbeta_batched(
                                b,
                                in_proj_v,
                                gdn_slots_v,
                                gdn.conv_w.view(),
                                gdn.a_log.view(),
                                gdn.dt_bias.view(),
                                q_v,
                                k_v,
                                v_v,
                                g_v,
                                beta_v,
                                gdn_p,
                            )?;
                            b.barrier()?;
                            if gdn_p.d == 128 {
                                self.pipes.gdn_step_norm_gated_batched_typed(
                                    b,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    in_proj_v,
                                    gdn.norm_w.view(),
                                    attn_gated_v,
                                    gdn_p,
                                    self.gdn_state_dtype.storage_mode(),
                                )?;
                                b.barrier()?;
                            } else {
                                self.pipes.gdn_step_batched(
                                    b,
                                    q_v,
                                    k_v,
                                    v_v,
                                    g_v,
                                    beta_v,
                                    gdn_slots_v,
                                    gdn_y_v,
                                    gdn_p,
                                )?;
                                b.barrier()?;
                                self.pipes.gdn_norm_gated(
                                    b,
                                    gdn_y_v,
                                    in_proj_v,
                                    gdn.norm_w.view(),
                                    attn_gated_v,
                                    gdn_p,
                                )?;
                                b.barrier()?;
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;

        let ms_qsa = bench(&mut |b| {
            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_scale = (tc.head_dim as f32).sqrt().recip();
            for (li, layer) in self.layers.iter().enumerate() {
                if let Mixer::Qsa(qsa) = &layer.mixer {
                    qsa.encode_in_proj(&self.pipes, b, mixed_v, in_proj_v, s)?;
                    b.barrier()?;
                    if let Some(st_v) = slot_table_v {
                        let qsa_slots_v =
                            st_v.subslice(ws.layer_slot_offs[li], b_usize * QSA_SLOT_DESC_BYTES)?;
                        let qsa_p = QsaParams {
                            s,
                            hq: tc.num_attention_heads,
                            hk: tc.num_key_value_heads,
                            d: tc.head_dim,
                            in_stride: qsa.in_proj.out_dim(),
                            k_off: qsa.splits[0],
                            v_off: qsa.splits[1],
                            rotary_dim,
                            offset: 0,
                            max_ctx: 0,
                            eps: tc.rms_norm_eps,
                            log_theta_inv,
                            scale: qsa_scale,
                        };
                        self.pipes.qsa_qk_rope_kv_batched(
                            b,
                            in_proj_v,
                            qsa.q_norm.view(),
                            qsa.k_norm.view(),
                            q_v,
                            qsa_slots_v,
                            qsa_p,
                        )?;
                        b.barrier()?;
                        self.pipes.qsa_dense_sdpa_gated_batched(
                            b,
                            q_v,
                            in_proj_v,
                            qsa_slots_v,
                            attn_gated_v,
                            qsa_p,
                        )?;
                        b.barrier()?;
                    }
                    qsa.encode_o_proj(&self.pipes, b, attn_gated_v, block_out_v, s)?;
                    b.barrier()?;
                }
            }
            Ok(())
        })?;

        // Re-populate `mixed_v` with realistic layer-0 activations from `h_v` before MoE profiling.
        let ms_moe_all = bench(&mut |b| {
            for layer in &self.layers {
                encode_moe_block(b, &self.pipes, tc, &layer.mlp, &ws.scratch, s)?;
            }
            Ok(())
        })?;

        let ms_moe_shared_router = bench(&mut |b| {
            let moe_logits_v = a.view(ws.scratch.moe_logits)?;
            let moe_idx_v = a.view(ws.scratch.moe_top_idx)?;
            let moe_w_v = a.view(ws.scratch.moe_top_w)?;
            let sh_gu_v = a.view(ws.scratch.shared_gu)?;
            let sh_act_v = a.view(ws.scratch.shared_act)?;
            let sh_out_v = a.view(ws.scratch.shared_out)?;
            let sh_gate_v = a.view(ws.scratch.shared_gate)?;
            let moe_p = MoeParams {
                s,
                d,
                i: tc.moe_intermediate_size,
                e: tc.num_experts,
                top_k: tc.num_experts_per_tok,
                g: 64,
            };
            for layer in &self.layers {
                let mlp = &layer.mlp;
                self.pipes.moe_router_topk(
                    b,
                    mixed_v,
                    mlp.gate_w.view(),
                    moe_logits_v,
                    moe_idx_v,
                    moe_w_v,
                    moe_p,
                )?;
                match &mlp.shared_gate_up {
                    LinearWeight::Marlin(mw) => {
                        self.pipes
                            .qmm_marlin_swiglu(b, mixed_v, mw.as_view(), sh_act_v, s)?;
                    }
                    LinearWeight::Raw(q) => {
                        self.pipes.qmv_or_qmm(b, mixed_v, q.as_view(), sh_gu_v, s)?;
                    }
                    LinearWeight::Mxfp(mx) => {
                        self.pipes
                            .mxfp_matmul(b, mixed_v, mx.as_view(), sh_gu_v, s)?;
                    }
                }
                self.pipes
                    .qmv_or_qmm(b, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
                b.barrier()?;
                if !matches!(mlp.shared_gate_up, LinearWeight::Marlin(_)) {
                    self.pipes.swiglu_split_last(
                        b,
                        sh_gu_v,
                        sh_act_v,
                        s,
                        tc.shared_expert_intermediate_size,
                    )?;
                    b.barrier()?;
                }
                mlp.encode_shared_down(&self.pipes, b, sh_act_v, sh_out_v, s)?;
                b.barrier()?;
            }
            Ok(())
        })?;

        let ms_lm = bench(&mut |b| {
            self.lm_head
                .encode_matmul(&self.pipes, b, mixed_v, logits_v, s)?;
            b.barrier()?;
            self.pipes.argmax_bf16_mapped(
                b,
                logits_v,
                out_tok_v,
                self.vocab_c2o(),
                s,
                self.active_vocab(),
            )?;
            b.barrier()?;
            Ok(())
        })?;

        Ok(vec![
            ("81x HC", ms_hc),
            ("30x GDN proj", ms_gdn_proj),
            ("30x GDN core", ms_gdn_core),
            ("10x QSA", ms_qsa),
            ("40x MoE total", ms_moe_all),
            ("  of which router+shared", ms_moe_shared_router),
            (
                "  of which routed MoE",
                (ms_moe_all - ms_moe_shared_router).max(0.0),
            ),
            ("lm_head+argmax", ms_lm),
        ])
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_hc_block<'a, B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    hc: &GatedResidual<B>,
    h_view: B::View<'a>,
    h_alt_view: B::View<'a>,
    pending: Option<PendingInject<'_, B>>,
    normed_v: B::View<'_>,
    hc_down_v: B::View<'_>,
    hc_w_v: B::View<'_>,
    hc_up_v: B::View<'_>,
    mixed_v: B::View<'_>,
    inject_out_v: B::View<'_>,
    norm_p: HcNormParams,
    lowrank: u32,
) -> Result<B::View<'a>> {
    // Apple Silicon Split-K=4 2-launch fused HC (`clade:DES-476` P2): 36 TGs Launch 1 + 256 TGs
    // Launch 2, reusing unused `hc_up_v` as `hc_parts[S, 4, down_dim]` (f32).
    if let (LinearWeight::Raw(down_q), LinearWeight::Raw(up_q)) = (&hc.down, &hc.up)
        && pipes.can_fuse_hc_splitk4(
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            down_q.bits,
            up_q.bits,
            down_q.group_size,
            up_q.group_size,
        )
        && hc_up_v.len_bytes() >= (norm_p.s * norm_p.hc * down_q.out_dim) as usize * 4
    {
        let next_h = match pending {
            Some(PendingInject::F32(px_f32, pinj)) => {
                pipes.hc_norm_down_splitk4(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px_f32),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    norm_p,
                    lowrank,
                    true,
                    true,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            Some(PendingInject::Bf16(px, pinj)) => {
                pipes.hc_norm_down_splitk4(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    norm_p,
                    lowrank,
                    true,
                    false,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            None => {
                pipes.hc_norm_down_splitk4(
                    batch,
                    h_view,
                    h_view,
                    B::reborrow(mixed_v),
                    B::reborrow(inject_out_v),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    norm_p,
                    lowrank,
                    false,
                    false,
                    hc.emit_inject,
                )?;
                h_view
            }
        };
        batch.barrier()?;
        pipes.hc_up_mix_splitk4(
            batch,
            hc_up_v,
            normed_v,
            up_q.as_view(),
            mixed_v,
            inject_out_v,
            norm_p,
            lowrank,
            down_q.out_dim,
            hc.emit_inject,
        )?;
        batch.barrier()?;
        return Ok(next_h);
    }

    if let (LinearWeight::Raw(down_q), LinearWeight::Raw(up_q)) = (&hc.down, &hc.up)
        && pipes.can_fuse_hc_inject_norm_down(
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            down_q.bits,
            down_q.group_size,
        )
        && matches!(up_q.bits, 8 | 6 | 4)
        && hc_up_v.len_bytes() >= (norm_p.s as usize) * (lowrank as usize) * 4
    {
        // Reuse `hc_up_v` (`S * HC * D * 2` bytes, unused on the fused path) as f32 `w_silu`
        // (`S * lowrank * 4` bytes).
        let next_h = match pending {
            Some(PendingInject::F32(px_f32, pinj)) => {
                pipes.hc_inject_norm_f32_down(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px_f32),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    B::reborrow(inject_out_v),
                    norm_p,
                    lowrank,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            Some(PendingInject::Bf16(px, pinj)) => {
                pipes.hc_inject_norm_down(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    B::reborrow(inject_out_v),
                    norm_p,
                    lowrank,
                    true,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            None => {
                pipes.hc_inject_norm_down(
                    batch,
                    h_view,
                    h_view,
                    B::reborrow(mixed_v),
                    B::reborrow(inject_out_v),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    B::reborrow(inject_out_v),
                    norm_p,
                    lowrank,
                    false,
                    hc.emit_inject,
                )?;
                h_view
            }
        };
        batch.barrier()?;
        pipes.hc_up_post_mix_presilu_m(
            batch,
            hc_up_v,
            normed_v,
            up_q.as_view(),
            mixed_v,
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            down_q.out_dim,
        )?;
        batch.barrier()?;
        return Ok(next_h);
    }
    let next_h = if let LinearWeight::Marlin(down_m) = &hc.down
        && norm_p.s >= 3
        && pipes.can_fuse_hc_inject_norm_down_marlin(norm_p.s, norm_p.hc, norm_p.d, down_m.bits)
    {
        let (inject_mode, px, pinj, out_h) = match pending {
            Some(PendingInject::Bf16(px, pinj)) => {
                (1_u32, B::reborrow(px), B::reborrow(pinj), h_alt_view)
            }
            Some(PendingInject::F32(px_f32, pinj)) => {
                (2_u32, B::reborrow(px_f32), B::reborrow(pinj), h_alt_view)
            }
            None => (
                0_u32,
                B::reborrow(mixed_v),
                B::reborrow(inject_out_v),
                h_view,
            ),
        };
        pipes.hc_inject_norm_down_marlin(
            batch,
            h_view,
            out_h,
            px,
            pinj,
            hc.hc_norm.view(),
            normed_v,
            down_m.as_view(),
            hc_down_v,
            norm_p,
            inject_mode,
        )?;
        batch.barrier()?;
        out_h
    } else {
        match pending {
            Some(PendingInject::Bf16(px, pinj)) => {
                pipes.hc_inject_and_norm(
                    batch,
                    h_view,
                    px,
                    pinj,
                    hc.hc_norm.view(),
                    normed_v,
                    norm_p,
                )?;
            }
            Some(PendingInject::F32(px_f32, pinj)) => {
                pipes.hc_inject_and_norm_f32(
                    batch,
                    h_view,
                    px_f32,
                    pinj,
                    hc.hc_norm.view(),
                    normed_v,
                    norm_p,
                )?;
            }
            None => {
                pipes.hc_norm(batch, h_view, hc.hc_norm.view(), normed_v, norm_p)?;
            }
        }
        batch.barrier()?;
        hc.down
            .encode_matmul(pipes, batch, normed_v, hc_down_v, norm_p.s)?;
        batch.barrier()?;
        h_view
    };
    if let LinearWeight::Marlin(up_m) = &hc.up {
        pipes.hc_up_post_mix_marlin(
            batch,
            hc_down_v,
            normed_v,
            up_m.as_view(),
            mixed_v,
            inject_out_v,
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            hc.down.out_dim(),
            hc.emit_inject,
        )?;
        batch.barrier()?;
        return Ok(next_h);
    }
    if let LinearWeight::Raw(up_q) = &hc.up {
        if pipes.can_fuse_hc_up_post_mix_m(norm_p.s, up_q.bits) {
            pipes.hc_up_post_mix_fused_m(
                batch,
                hc_down_v,
                normed_v,
                up_q.as_view(),
                mixed_v,
                inject_out_v,
                norm_p.s,
                norm_p.hc,
                norm_p.d,
                lowrank,
                hc.down.out_dim(),
                hc.emit_inject,
            )?;
            batch.barrier()?;
            return Ok(next_h);
        }
        if pipes.can_fuse_hc_up_post_mix_tc(
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            up_q.bits,
            up_q.group_size,
        ) {
            pipes.hc_up_post_mix_tc(
                batch,
                hc_down_v,
                normed_v,
                up_q.as_view(),
                mixed_v,
                inject_out_v,
                norm_p.s,
                norm_p.hc,
                norm_p.d,
                lowrank,
                hc.down.out_dim(),
                hc.emit_inject,
            )?;
            batch.barrier()?;
            return Ok(next_h);
        }
    }
    let mix_p = HcMixParams {
        s: norm_p.s,
        hc: norm_p.hc,
        d: norm_p.d,
        lowrank,
        down_dim: hc.down.out_dim(),
        emit_inject: u32::from(hc.emit_inject),
    };
    pipes.hc_scale_silu(batch, hc_down_v, hc_w_v, mix_p)?;
    batch.barrier()?;
    hc.up
        .encode_matmul(pipes, batch, hc_w_v, hc_up_v, norm_p.s)?;
    batch.barrier()?;
    pipes.hc_post_mix(
        batch,
        hc_up_v,
        normed_v,
        hc_down_v,
        mixed_v,
        inject_out_v,
        mix_p,
    )?;
    batch.barrier()?;
    Ok(next_h)
}

/// Encodes one tree-aware dense QSA block (`clade:DES-476` P3): applies depth-indexed RoPE,
/// tree ancestor-mask attention, and captures raw indexer keys into `saved_idx_k`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_block_tree_w8<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    saved_idx_k: B::View<'_>,
    s: u32,
    tree: SpecTreeMetaW8,
) -> Result<()> {
    let LayerCache::Qsa {
        k_cache,
        v_cache,
        max_ctx,
        offset,
        ..
    } = qcache
    else {
        return Err(EngineError::InvalidInput(
            "encode_qsa_block_tree_w8 requires dense LayerCache::Qsa".to_owned(),
        ));
    };
    if *offset + s > *max_ctx {
        return Err(EngineError::InvalidInput(format!(
            "QSA KV cache overflow: offset={} + s={s} > max_ctx={}",
            *offset, *max_ctx
        )));
    }
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let in_proj_v = a.view(scratch.in_proj_all)?;
    let q_v = a.view(scratch.q_buf)?;
    let attn_gated_v = a.view(scratch.attn_gated)?;
    let block_out_v = a.view(scratch.block_out)?;

    qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
    batch.barrier()?;

    let rotary_dim = tc.rotary_dim();
    let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
    let qsa_p = QsaParams {
        s,
        hq: tc.num_attention_heads,
        hk: tc.num_key_value_heads,
        d: tc.head_dim,
        in_stride: qsa.in_proj.out_dim(),
        k_off: qsa.splits[0],
        v_off: qsa.splits[1],
        rotary_dim,
        offset: *offset,
        max_ctx: *max_ctx,
        eps: tc.rms_norm_eps,
        log_theta_inv,
        scale: (tc.head_dim as f32).sqrt().recip(),
    };
    let idx_k_off = qsa.splits[2] + tc.indexer_n_heads * tc.indexer_head_dim;
    pipes.qsa_dense_gated_tree_w8(
        batch,
        in_proj_v,
        qsa.q_norm.view(),
        qsa.k_norm.view(),
        q_v,
        k_cache.view(),
        v_cache.view(),
        saved_idx_k,
        attn_gated_v,
        qsa_p,
        tree,
        idx_k_off,
        tc.indexer_head_dim,
    )?;
    *offset += s;
    batch.barrier()?;
    qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
    batch.barrier()?;
    Ok(())
}

/// Encodes one QSA attention block (used by both the 10 main QSA layers AND the 1-layer MTP head):
/// updates compact `IndexerCache` (`r=4` block keys) and automatically switches from dense
/// Flash-Decoding (`kv_len <= 2048`) to zero-copy sparse Top-512 Flash-Decoding (`kv_len > 2048`)!
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_block<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
) -> Result<()> {
    encode_qsa_block_with_mrope(
        batch,
        pipes,
        tc,
        qsa,
        qcache,
        scratch,
        s,
        0,
        (None, [0, 0, 0]),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qsa_block_with_mrope<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
    rope_delta: i32,
    straddle_anchor: (Option<u32>, [i32; 3]),
    mm_qsa: Option<MultimodalQsaView<'_, B>>,
) -> Result<()> {
    encode_qsa_block_inner(
        batch,
        pipes,
        tc,
        qsa,
        qcache,
        scratch,
        s,
        rope_delta,
        straddle_anchor,
        mm_qsa,
        true,
        true,
    )
}

/// Encodes QSA attention core reading pre-computed `in_proj` activations from `scratch.in_proj_all`
/// and writing gated attention outputs into `scratch.attn_gated` (skipping `in_proj` and `o_proj`).
pub(crate) fn encode_qsa_core_from_in_proj<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
) -> Result<()> {
    encode_qsa_block_inner(
        batch,
        pipes,
        tc,
        qsa,
        qcache,
        scratch,
        s,
        0,
        (None, [0, 0, 0]),
        None,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_qsa_block_inner<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    s: u32,
    rope_delta: i32,
    straddle_anchor: (Option<u32>, [i32; 3]),
    mm_qsa: Option<MultimodalQsaView<'_, B>>,
    run_in_proj: bool,
    run_o_proj: bool,
) -> Result<()> {
    match qcache {
        LayerCache::Qsa {
            k_cache,
            v_cache,
            pending_k,
            block_keys,
            max_ctx,
            offset,
        } => {
            if *offset + s > *max_ctx {
                return Err(EngineError::InvalidInput(format!(
                    "QSA KV cache overflow: offset={} + s={s} > max_ctx={}",
                    *offset, *max_ctx
                )));
            }
            let a = &scratch.arena;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;

            if run_in_proj {
                qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
                batch.barrier()?;
            }

            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_p = QsaParams {
                s,
                hq: tc.num_attention_heads,
                hk: tc.num_key_value_heads,
                d: tc.head_dim,
                in_stride: qsa.in_proj.out_dim(),
                k_off: qsa.splits[0],
                v_off: qsa.splits[1],
                rotary_dim,
                offset: *offset,
                max_ctx: *max_ctx,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };

            let r = tc.indexer_compress_ratio.max(1);
            let new_offset = *offset + s;
            let n_blocks = new_offset / r;
            let idx_p = IndexerParams {
                s,
                in_stride: qsa.in_proj.out_dim(),
                idx_off: qsa.splits[2],
                n_heads: tc.indexer_n_heads,
                head_dim: tc.indexer_head_dim,
                rotary_dim,
                r,
                prev_offset: *offset,
                n_blocks,
                block_topk: tc.indexer_budget / r,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.indexer_head_dim as f32).sqrt().recip(),
            };

            // Multimodal 3D Interleaved MRoPE or decoupled `rope_delta != 0` path
            // (`clade:DES-508`). Text-only sessions (`mm_qsa.is_none() && rope_delta == 0`) bypass
            // this branch completely with zero overhead!
            if let Some(mm) = mm_qsa {
                let sec = tc.rope_parameters.mrope_section;
                let idx_mp = IndexerMropeParams {
                    base: idx_p,
                    mrope_t: sec[0],
                    mrope_h: sec[1],
                    mrope_w: sec[2],
                };
                let qsa_mp = QsaMropeParams {
                    base: qsa_p,
                    mrope_t: sec[0],
                    mrope_h: sec[1],
                    mrope_w: sec[2],
                };
                pipes.qsa_indexer_update_blocks_mrope(
                    batch,
                    in_proj_v,
                    qsa.idx_k_norm.view(),
                    mm.block_pos0,
                    pending_k.view(),
                    block_keys.view(),
                    idx_mp,
                )?;
                pipes.qsa_qk_mrope_kv(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    mm.pos_ids_3d,
                    q_v,
                    k_cache.view(),
                    v_cache.view(),
                    qsa_mp,
                )?;
                if new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks {
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;
                    pipes.qsa_indexer_prep_q_mrope(
                        batch,
                        in_proj_v,
                        qsa.idx_q_norm.view(),
                        mm.pos_ids_3d,
                        q_idx_v,
                        idx_mp,
                    )?;
                    batch.barrier()?;
                    pipes.qsa_indexer_score(batch, q_idx_v, block_keys.view(), scores_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexed_sdpa_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        tok_idx_v,
                        attn_gated_v,
                        qsa_p,
                        idx_p,
                    )?;
                } else {
                    batch.barrier()?;
                    pipes.qsa_dense_sdpa_gated_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        attn_gated_v,
                        qsa_p,
                    )?;
                }
            } else if rope_delta != 0 {
                // 1D decode or post-image text continuation with shifted MRoPE position
                // (`rope_pos_base = *offset as i32 + rope_delta`) and logical-coordinate sparse
                // indexer (preserving the exact 3D `(T, H, W)` anchor of a straddling prefill
                // block, `clade:DES-508`).
                let rope_pos_base = i32::try_from(*offset)
                    .unwrap_or(0)
                    .saturating_add(rope_delta);
                let sec = tc.rope_parameters.mrope_section;
                let idx_op = IndexerRopeOffsetParams {
                    base: idx_p,
                    rope_delta,
                    straddle_block: straddle_anchor.0.unwrap_or(u32::MAX),
                    straddle_pos_t: straddle_anchor.1[0],
                    straddle_pos_h: straddle_anchor.1[1],
                    straddle_pos_w: straddle_anchor.1[2],
                    mrope_h: sec[1],
                    mrope_w: sec[2],
                };
                pipes.qsa_indexer_update_blocks_rope_offset(
                    batch,
                    in_proj_v,
                    qsa.idx_k_norm.view(),
                    pending_k.view(),
                    block_keys.view(),
                    idx_op,
                )?;
                pipes.qsa_qk_rope_offset_kv(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    k_cache.view(),
                    v_cache.view(),
                    QsaRopeOffsetParams {
                        base: qsa_p,
                        rope_pos_base,
                        _pad0: 0,
                        _pad1: 0,
                    },
                )?;
                if new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks {
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;
                    pipes.qsa_indexer_prep_q_rope_offset(
                        batch,
                        in_proj_v,
                        qsa.idx_q_norm.view(),
                        q_idx_v,
                        idx_op,
                    )?;
                    batch.barrier()?;
                    pipes.qsa_indexer_score(batch, q_idx_v, block_keys.view(), scores_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                    batch.barrier()?;
                    pipes.qsa_indexed_sdpa_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        tok_idx_v,
                        attn_gated_v,
                        qsa_p,
                        idx_p,
                    )?;
                } else {
                    batch.barrier()?;
                    pipes.qsa_dense_sdpa_gated_only(
                        batch,
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        in_proj_v,
                        attn_gated_v,
                        qsa_p,
                    )?;
                }
            } else {
                // Always maintain compact block keys (`~2 us`), so long contexts (> 2048) are
                // ready immediately.
                pipes.qsa_indexer_update(
                    batch,
                    in_proj_v,
                    qsa.idx_k_norm.view(),
                    pending_k.view(),
                    block_keys.view(),
                    idx_p,
                )?;

                if new_offset > tc.indexer_budget && n_blocks <= scratch.max_idx_blocks {
                    let q_idx_v = a.view(scratch.k_buf)?;
                    let scores_v = a.view(scratch.idx_scores)?;
                    let tok_idx_v = a.view(scratch.idx_tok_ids)?;
                    pipes.qsa_indexed_gated(
                        batch,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        qsa.idx_q_norm.view(),
                        q_v,
                        q_idx_v,
                        k_cache.view(),
                        v_cache.view(),
                        block_keys.view(),
                        scores_v,
                        tok_idx_v,
                        attn_gated_v,
                        qsa_p,
                        idx_p,
                    )?;
                } else {
                    pipes.qsa_dense_gated(
                        batch,
                        in_proj_v,
                        qsa.q_norm.view(),
                        qsa.k_norm.view(),
                        q_v,
                        k_cache.view(),
                        v_cache.view(),
                        attn_gated_v,
                        qsa_p,
                    )?;
                }
            }

            *offset = new_offset;
            if run_o_proj {
                batch.barrier()?;
                qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
                batch.barrier()?;
            }
            Ok(())
        }
        LayerCache::QsaPaged {
            k_pool,
            v_pool,
            pending_k,
            block_keys,
            dst_slots_buf,
            page_table_buf,
            page_table,
            offset,
        } => {
            if mm_qsa.is_some() || rope_delta != 0 {
                return Err(EngineError::InvalidInput(
                    "multimodal MRoPE / rope_delta requires contiguous LayerCache::Qsa; paged \
                     BF16 KV is not supported for vision sessions"
                        .to_owned(),
                ));
            }
            if (s as usize) > MAX_PAGED_WRITE_SLOTS {
                return Err(EngineError::InvalidInput(format!(
                    "paged QSA step width s={s} exceeds \
                     MAX_PAGED_WRITE_SLOTS={MAX_PAGED_WRITE_SLOTS}"
                )));
            }
            let new_offset = offset.checked_add(s).ok_or_else(|| {
                EngineError::InvalidInput("paged QSA KV offset + s overflow".to_owned())
            })?;
            if new_offset > page_table.max_ctx() {
                return Err(EngineError::InvalidInput(format!(
                    "paged QSA KV overflow: offset={} + s={s} > max_ctx={}",
                    *offset,
                    page_table.max_ctx()
                )));
            }

            page_table.unpin_all();
            let (dst_slots, evicted) = page_table.prepare_write_slots(*offset, s)?;
            if !evicted.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "paged BF16 hot pool exhausted ({} pages) without cold store; increase \
                     hot_pages or enable NVMe spill",
                    page_table.hot_pages()
                )));
            }
            dst_slots_buf.write_slice(&dst_slots)?;
            page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

            let a = &scratch.arena;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;
            let tok_idx_v = a.view(scratch.idx_tok_ids)?;

            if run_in_proj {
                qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
                batch.barrier()?;
            }

            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_p = QsaParams {
                s,
                hq: tc.num_attention_heads,
                hk: tc.num_key_value_heads,
                d: tc.head_dim,
                in_stride: qsa.in_proj.out_dim(),
                k_off: qsa.splits[0],
                v_off: qsa.splits[1],
                rotary_dim,
                offset: *offset,
                max_ctx: page_table.hot_tokens(),
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };

            let r = tc.indexer_compress_ratio.max(1);
            let n_blocks = new_offset / r;
            let idx_p = IndexerParams {
                s,
                in_stride: qsa.in_proj.out_dim(),
                idx_off: qsa.splits[2],
                n_heads: tc.indexer_n_heads,
                head_dim: tc.indexer_head_dim,
                rotary_dim,
                r,
                prev_offset: *offset,
                n_blocks,
                block_topk: tc.indexer_budget / r,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.indexer_head_dim as f32).sqrt().recip(),
            };

            pipes.qsa_indexer_update(
                batch,
                in_proj_v,
                qsa.idx_k_norm.view(),
                pending_k.view(),
                block_keys.view(),
                idx_p,
            )?;

            if new_offset > tc.indexer_budget {
                if n_blocks > scratch.max_idx_blocks {
                    return Err(EngineError::InvalidInput(format!(
                        "paged QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
                        scratch.max_idx_blocks
                    )));
                }
                let q_idx_v = a.view(scratch.k_buf)?;
                let scores_v = a.view(scratch.idx_scores)?;
                pipes.qsa_qk_rope_kv_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_indexer_prep_q(
                    batch,
                    in_proj_v,
                    qsa.idx_q_norm.view(),
                    q_idx_v,
                    idx_p,
                )?;
                batch.barrier()?;
                pipes.qsa_indexer_score(batch, q_idx_v, block_keys.view(), scores_v, idx_p)?;
                batch.barrier()?;
                pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                batch.barrier()?;
                let sel_k = idx_p
                    .block_topk
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(idx_p.r))
                    .ok_or_else(|| {
                        EngineError::InvalidInput("paged QSA sel_k overflow".to_owned())
                    })?;
                let n_elems = s.checked_mul(sel_k).ok_or_else(|| {
                    EngineError::InvalidInput("paged QSA remap n_elems overflow".to_owned())
                })?;
                pipes.qsa_remap_tok_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaRemapParams {
                        n_elems,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_only(
                    batch,
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    idx_p,
                )?;
            } else {
                pipes.qsa_qk_rope_kv_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_fill_dense_paged_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaDenseIdxParams {
                        s,
                        sel_k: new_offset,
                        offset: *offset,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_with_sel_k(
                    batch,
                    q_v,
                    k_pool.view(),
                    v_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    new_offset,
                )?;
            }

            *offset = new_offset;
            if run_o_proj {
                batch.barrier()?;
                qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
                batch.barrier()?;
            }
            Ok(())
        }
        LayerCache::QsaPagedQ4 {
            kv_pool,
            pending_k,
            block_keys_i8,
            block_scales,
            dst_slots_buf,
            page_table_buf,
            page_table,
            offset,
            ..
        } => {
            if mm_qsa.is_some() || rope_delta != 0 {
                return Err(EngineError::InvalidInput(
                    "multimodal MRoPE / rope_delta requires contiguous LayerCache::Qsa; paged Q4 \
                     KV is not supported for vision sessions"
                        .to_owned(),
                ));
            }
            if (s as usize) > MAX_PAGED_WRITE_SLOTS {
                return Err(EngineError::InvalidInput(format!(
                    "paged Q4 QSA step width s={s} exceeds \
                     MAX_PAGED_WRITE_SLOTS={MAX_PAGED_WRITE_SLOTS}"
                )));
            }
            let new_offset = offset.checked_add(s).ok_or_else(|| {
                EngineError::InvalidInput("paged Q4 QSA KV offset + s overflow".to_owned())
            })?;
            if new_offset > page_table.max_ctx() {
                return Err(EngineError::InvalidInput(format!(
                    "paged Q4 QSA KV overflow: offset={} + s={s} > max_ctx={}",
                    *offset,
                    page_table.max_ctx()
                )));
            }

            page_table.unpin_all();
            let (dst_slots, evicted) = page_table.prepare_write_slots(*offset, s)?;
            if !evicted.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "paged Q4 hot pool exhausted ({} pages) without cold store; increase \
                     hot_pages or enable NVMe spill",
                    page_table.hot_pages()
                )));
            }
            dst_slots_buf.write_slice(&dst_slots)?;
            page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

            let a = &scratch.arena;
            let mixed_v = a.view(scratch.mixed_in)?;
            let in_proj_v = a.view(scratch.in_proj_all)?;
            let q_v = a.view(scratch.q_buf)?;
            let attn_gated_v = a.view(scratch.attn_gated)?;
            let block_out_v = a.view(scratch.block_out)?;
            let tok_idx_v = a.view(scratch.idx_tok_ids)?;

            if run_in_proj {
                qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
                batch.barrier()?;
            }

            let rotary_dim = tc.rotary_dim();
            let log_theta_inv =
                -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
            let qsa_p = QsaParams {
                s,
                hq: tc.num_attention_heads,
                hk: tc.num_key_value_heads,
                d: tc.head_dim,
                in_stride: qsa.in_proj.out_dim(),
                k_off: qsa.splits[0],
                v_off: qsa.splits[1],
                rotary_dim,
                offset: *offset,
                max_ctx: page_table.hot_tokens(),
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.head_dim as f32).sqrt().recip(),
            };

            let r = tc.indexer_compress_ratio.max(1);
            let n_blocks = new_offset / r;
            let idx_p = IndexerParams {
                s,
                in_stride: qsa.in_proj.out_dim(),
                idx_off: qsa.splits[2],
                n_heads: tc.indexer_n_heads,
                head_dim: tc.indexer_head_dim,
                rotary_dim,
                r,
                prev_offset: *offset,
                n_blocks,
                block_topk: tc.indexer_budget / r,
                eps: tc.rms_norm_eps,
                log_theta_inv,
                scale: (tc.indexer_head_dim as f32).sqrt().recip(),
            };

            pipes.qsa_indexer_update_q8(
                batch,
                in_proj_v,
                qsa.idx_k_norm.view(),
                pending_k.view(),
                block_keys_i8.view(),
                block_scales.view(),
                idx_p,
            )?;

            if new_offset > tc.indexer_budget {
                if n_blocks > scratch.max_idx_blocks {
                    return Err(EngineError::InvalidInput(format!(
                        "paged Q4 QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
                        scratch.max_idx_blocks
                    )));
                }
                let q_idx_v = a.view(scratch.k_buf)?;
                let scores_v = a.view(scratch.idx_scores)?;
                pipes.qsa_qk_rope_kv_q4_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    kv_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_indexer_prep_q(
                    batch,
                    in_proj_v,
                    qsa.idx_q_norm.view(),
                    q_idx_v,
                    idx_p,
                )?;
                batch.barrier()?;
                pipes.qsa_indexer_score_q8(
                    batch,
                    q_idx_v,
                    block_keys_i8.view(),
                    block_scales.view(),
                    scores_v,
                    idx_p,
                )?;
                batch.barrier()?;
                pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
                batch.barrier()?;
                let sel_k = idx_p
                    .block_topk
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(idx_p.r))
                    .ok_or_else(|| {
                        EngineError::InvalidInput("paged Q4 QSA sel_k overflow".to_owned())
                    })?;
                let n_elems = s.checked_mul(sel_k).ok_or_else(|| {
                    EngineError::InvalidInput("paged Q4 QSA remap n_elems overflow".to_owned())
                })?;
                pipes.qsa_remap_tok_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaRemapParams {
                        n_elems,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_q4_only(
                    batch,
                    q_v,
                    kv_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    idx_p,
                )?;
            } else {
                pipes.qsa_qk_rope_kv_q4_paged(
                    batch,
                    in_proj_v,
                    qsa.q_norm.view(),
                    qsa.k_norm.view(),
                    q_v,
                    kv_pool.view(),
                    dst_slots_buf.view(),
                    qsa_p,
                )?;
                pipes.qsa_fill_dense_paged_indices(
                    batch,
                    tok_idx_v,
                    page_table_buf.view(),
                    QsaDenseIdxParams {
                        s,
                        sel_k: new_offset,
                        offset: *offset,
                        num_logical_pages: page_table.num_logical_pages(),
                        page_shift: PAGE_SHIFT,
                        page_mask: PAGE_MASK,
                    },
                )?;
                batch.barrier()?;
                pipes.qsa_indexed_sdpa_q4_with_sel_k(
                    batch,
                    q_v,
                    kv_pool.view(),
                    in_proj_v,
                    tok_idx_v,
                    attn_gated_v,
                    qsa_p,
                    new_offset,
                )?;
            }

            *offset = new_offset;
            if run_o_proj {
                batch.barrier()?;
                qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
                batch.barrier()?;
            }
            Ok(())
        }
        LayerCache::DeltaNet { .. } | LayerCache::QsaFrozenQ8 { .. } => Err(
            EngineError::InvalidInput("expected live QSA cache slot for QSA layer".to_owned()),
        ),
    }
}

/// Encodes one QSA attention block backed by `LayerCache::QsaPagedQ4` with an attached
/// [`crate::engine::NvmeColdStore`] (`clade:DES-458`, Phase 3).
///
/// - **Zero-sync fast path**: while `!page_table.has_spilled()` (all written tokens fit in the GPU
///   hot pool), runs in the existing single `batch` with zero `commit_and_wait()` and zero disk IO.
/// - **On-demand NVMe paging path**: once cold pages have spilled to NVMe, commits after
///   `qsa_indexer_topk`, reads back `tok_indices`, flushes any dirty evicted pages to NVMe, faults
///   missing cold pages directly into `kv_pool`, and runs either 1-pass
///   `qsa_indexed_sdpa_q4_with_sel_k` (when all selected pages fit in `hot_pages`) or exact FP32
///   multi-pass online-softmax `qsa_indexed_sdpa_q4_accum` (when `distinct_pages > hot_pages`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn encode_qsa_block_nvme<B: Backend>(
    ctx: &B,
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    qsa: &Qsa<B>,
    qcache: &mut LayerCache<B>,
    scratch: &Scratch<B>,
    host_tok_idx_buf: &mut Option<B::Buffer>,
    q4_accum_buf: &mut Option<B::Buffer>,
    s: u32,
) -> Result<()> {
    let LayerCache::QsaPagedQ4 {
        kv_pool,
        page_bytes,
        pending_k,
        block_keys_i8,
        block_scales,
        dst_slots_buf,
        page_table_buf,
        page_table,
        cold_store: Some(cold_store),
        offset,
    } = qcache
    else {
        return encode_qsa_block(batch, pipes, tc, qsa, qcache, scratch, s);
    };

    if (s as usize) > MAX_PAGED_WRITE_SLOTS {
        return Err(EngineError::InvalidInput(format!(
            "paged NVMe QSA step width s={s} exceeds MAX_PAGED_WRITE_SLOTS={MAX_PAGED_WRITE_SLOTS}"
        )));
    }
    let new_offset = offset.checked_add(s).ok_or_else(|| {
        EngineError::InvalidInput("paged NVMe QSA KV offset + s overflow".to_owned())
    })?;
    if new_offset > page_table.max_ctx() {
        return Err(EngineError::InvalidInput(format!(
            "paged NVMe QSA KV overflow: offset={} + s={s} > max_ctx={}",
            *offset,
            page_table.max_ctx()
        )));
    }

    let page_bytes = *page_bytes;
    let flush_evicted = |evicted: &[crate::engine::paged_kv::EvictedPage],
                         pool: &B::Buffer,
                         cs: &mut crate::engine::nvme_store::NvmeColdStore|
     -> Result<()> {
        if !evicted.iter().any(|e| e.dirty) {
            return Ok(());
        }
        if pool.placement() == Placement::Host {
            // Apple Metal unified memory: zero-copy direct (parallel) `pwrite` from GPU buffer!
            let bytes = pool.as_bytes()?;
            let mut batch_pages: Vec<(u32, &[u8])> = Vec::with_capacity(evicted.len());
            for ev in evicted {
                if ev.dirty {
                    let off = (ev.phys_page as usize)
                        .checked_mul(page_bytes)
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "kv_pool page byte offset overflow".to_owned(),
                            )
                        })?;
                    let end = off.checked_add(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page byte end overflow".to_owned())
                    })?;
                    let slice = bytes.get(off..end).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page slice out of bounds".to_owned())
                    })?;
                    batch_pages.push((ev.logical_page, slice));
                }
            }
            cs.write_pages_batch(&batch_pages)?;
        } else {
            // NVIDIA CUDA discrete VRAM: 40 KiB D2H DMA via reusable host staging buffer.
            let mut stage = vec![0_u8; page_bytes];
            for ev in evicted {
                if ev.dirty {
                    let off = (ev.phys_page as usize)
                        .checked_mul(page_bytes)
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "kv_pool page byte offset overflow".to_owned(),
                            )
                        })?;
                    ctx.read_device_bytes_at(pool, off, &mut stage)?;
                    cs.write_page(ev.logical_page, &stage)?;
                }
            }
        }
        Ok(())
    };
    let load_faulted = |faulted: &[crate::engine::paged_kv::PageFault],
                        pool: &mut B::Buffer,
                        cs: &crate::engine::nvme_store::NvmeColdStore|
     -> Result<()> {
        if faulted.is_empty() {
            return Ok(());
        }
        if pool.placement() == Placement::Host {
            // Apple Metal unified memory: zero-copy direct (parallel) `pread` into GPU buffer!
            let bytes = pool.as_mut_bytes()?;
            if faulted.len() < 8 {
                for flt in faulted {
                    let off = (flt.phys_page as usize)
                        .checked_mul(page_bytes)
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "kv_pool page byte offset overflow".to_owned(),
                            )
                        })?;
                    let end = off.checked_add(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page byte end overflow".to_owned())
                    })?;
                    let slice = bytes.get_mut(off..end).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page slice out of bounds".to_owned())
                    })?;
                    cs.read_page(flt.logical_page, slice)?;
                }
            } else {
                let mut pp_to_lp: Vec<Option<u32>> = vec![None; bytes.len() / page_bytes];
                for flt in faulted {
                    let slot = pp_to_lp.get_mut(flt.phys_page as usize).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool phys_page out of bounds".to_owned())
                    })?;
                    *slot = Some(flt.logical_page);
                }
                let mut jobs: Vec<(u32, &mut [u8])> = Vec::with_capacity(faulted.len());
                for (pp, slice) in bytes.chunks_exact_mut(page_bytes).enumerate() {
                    if let Some(lp) = pp_to_lp.get(pp).copied().flatten() {
                        jobs.push((lp, slice));
                    }
                }
                cs.read_pages_batch(&mut jobs)?;
            }
        } else {
            // NVIDIA CUDA discrete VRAM: `pread` -> 40 KiB stream-ordered H2D DMA into HBM!
            let mut stage = vec![0_u8; page_bytes];
            for flt in faulted {
                let off = (flt.phys_page as usize)
                    .checked_mul(page_bytes)
                    .ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool page byte offset overflow".to_owned())
                    })?;
                cs.read_page(flt.logical_page, &mut stage)?;
                ctx.write_device_bytes_at(pool, off, &stage)?;
            }
        }
        Ok(())
    };

    page_table.unpin_all();
    let (dst_slots, write_evicted) = page_table.prepare_write_slots(*offset, s)?;
    flush_evicted(&write_evicted, kv_pool, cold_store)?;
    dst_slots_buf.write_slice(&dst_slots)?;
    page_table_buf.write_slice(page_table.logical_to_phys_slice())?;

    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let in_proj_v = a.view(scratch.in_proj_all)?;
    let q_v = a.view(scratch.q_buf)?;
    let attn_gated_v = a.view(scratch.attn_gated)?;
    let block_out_v = a.view(scratch.block_out)?;
    let tok_idx_v = a.view(scratch.idx_tok_ids)?;

    qsa.encode_in_proj(pipes, batch, mixed_v, in_proj_v, s)?;
    batch.barrier()?;

    let rotary_dim = tc.rotary_dim();
    let log_theta_inv = -2.0_f32 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32);
    let qsa_p = QsaParams {
        s,
        hq: tc.num_attention_heads,
        hk: tc.num_key_value_heads,
        d: tc.head_dim,
        in_stride: qsa.in_proj.out_dim(),
        k_off: qsa.splits[0],
        v_off: qsa.splits[1],
        rotary_dim,
        offset: *offset,
        max_ctx: page_table.hot_tokens(),
        eps: tc.rms_norm_eps,
        log_theta_inv,
        scale: (tc.head_dim as f32).sqrt().recip(),
    };

    let r = tc.indexer_compress_ratio.max(1);
    let n_blocks = new_offset / r;
    let idx_p = IndexerParams {
        s,
        in_stride: qsa.in_proj.out_dim(),
        idx_off: qsa.splits[2],
        n_heads: tc.indexer_n_heads,
        head_dim: tc.indexer_head_dim,
        rotary_dim,
        r,
        prev_offset: *offset,
        n_blocks,
        block_topk: tc.indexer_budget / r,
        eps: tc.rms_norm_eps,
        log_theta_inv,
        scale: (tc.indexer_head_dim as f32).sqrt().recip(),
    };

    pipes.qsa_indexer_update_q8(
        batch,
        in_proj_v,
        qsa.idx_k_norm.view(),
        pending_k.view(),
        block_keys_i8.view(),
        block_scales.view(),
        idx_p,
    )?;

    // Fast zero-sync path while every page still fits inside the GPU hot pool.
    if !page_table.has_spilled() {
        if new_offset > tc.indexer_budget {
            if n_blocks > scratch.max_idx_blocks {
                return Err(EngineError::InvalidInput(format!(
                    "paged NVMe QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
                    scratch.max_idx_blocks
                )));
            }
            let q_idx_v = a.view(scratch.k_buf)?;
            let scores_v = a.view(scratch.idx_scores)?;
            pipes.qsa_qk_rope_kv_q4_paged(
                batch,
                in_proj_v,
                qsa.q_norm.view(),
                qsa.k_norm.view(),
                q_v,
                kv_pool.view(),
                dst_slots_buf.view(),
                qsa_p,
            )?;
            pipes.qsa_indexer_prep_q(batch, in_proj_v, qsa.idx_q_norm.view(), q_idx_v, idx_p)?;
            batch.barrier()?;
            pipes.qsa_indexer_score_q8(
                batch,
                q_idx_v,
                block_keys_i8.view(),
                block_scales.view(),
                scores_v,
                idx_p,
            )?;
            batch.barrier()?;
            pipes.qsa_indexer_topk(batch, scores_v, tok_idx_v, idx_p)?;
            batch.barrier()?;
            let sel_k = idx_p
                .block_topk
                .checked_add(1)
                .and_then(|v| v.checked_mul(idx_p.r))
                .ok_or_else(|| {
                    EngineError::InvalidInput("paged NVMe QSA sel_k overflow".to_owned())
                })?;
            let n_elems = s.checked_mul(sel_k).ok_or_else(|| {
                EngineError::InvalidInput("paged NVMe QSA remap n_elems overflow".to_owned())
            })?;
            pipes.qsa_remap_tok_indices(
                batch,
                tok_idx_v,
                page_table_buf.view(),
                QsaRemapParams {
                    n_elems,
                    num_logical_pages: page_table.num_logical_pages(),
                    page_shift: PAGE_SHIFT,
                    page_mask: PAGE_MASK,
                },
            )?;
            batch.barrier()?;
            pipes.qsa_indexed_sdpa_q4_only(
                batch,
                q_v,
                kv_pool.view(),
                in_proj_v,
                tok_idx_v,
                attn_gated_v,
                qsa_p,
                idx_p,
            )?;
        } else {
            pipes.qsa_qk_rope_kv_q4_paged(
                batch,
                in_proj_v,
                qsa.q_norm.view(),
                qsa.k_norm.view(),
                q_v,
                kv_pool.view(),
                dst_slots_buf.view(),
                qsa_p,
            )?;
            pipes.qsa_fill_dense_paged_indices(
                batch,
                tok_idx_v,
                page_table_buf.view(),
                QsaDenseIdxParams {
                    s,
                    sel_k: new_offset,
                    offset: *offset,
                    num_logical_pages: page_table.num_logical_pages(),
                    page_shift: PAGE_SHIFT,
                    page_mask: PAGE_MASK,
                },
            )?;
            batch.barrier()?;
            pipes.qsa_indexed_sdpa_q4_with_sel_k(
                batch,
                q_v,
                kv_pool.view(),
                in_proj_v,
                tok_idx_v,
                attn_gated_v,
                qsa_p,
                new_offset,
            )?;
        }
        *offset = new_offset;
        batch.barrier()?;
        qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
        batch.barrier()?;
        return Ok(());
    }

    // On-demand NVMe paging path: at least one logical page has spilled to cold storage.
    let is_sparse = new_offset > tc.indexer_budget;
    let sel_k = if is_sparse {
        if n_blocks > scratch.max_idx_blocks {
            return Err(EngineError::InvalidInput(format!(
                "paged NVMe QSA scratch max_idx_blocks={} < required n_blocks={n_blocks}",
                scratch.max_idx_blocks
            )));
        }
        idx_p
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_p.r))
            .ok_or_else(|| EngineError::InvalidInput("paged NVMe QSA sel_k overflow".to_owned()))?
    } else {
        new_offset
    };
    let n_idx_elems = (s as usize).checked_mul(sel_k as usize).ok_or_else(|| {
        EngineError::InvalidInput("paged NVMe QSA n_idx_elems overflow".to_owned())
    })?;
    let idx_bytes = n_idx_elems
        .checked_mul(4)
        .ok_or_else(|| EngineError::InvalidInput("paged NVMe QSA idx_bytes overflow".to_owned()))?;
    let need_grow_idx = host_tok_idx_buf
        .as_ref()
        .is_none_or(|b| b.len_bytes() < idx_bytes);
    if need_grow_idx {
        // Flush any in-flight GPU work referencing the old `host_tok_idx_buf` before replacing it.
        let prev = std::mem::replace(batch, ctx.begin_concurrent_batch(true)?);
        prev.commit_and_wait()?;
        *host_tok_idx_buf = Some(ctx.alloc_buffer(idx_bytes.max(64), Placement::Host)?);
    }
    let idx_buf = host_tok_idx_buf
        .as_mut()
        .ok_or_else(|| EngineError::InvalidInput("missing host_tok_idx_buf".to_owned()))?;

    pipes.qsa_qk_rope_kv_q4_paged(
        batch,
        in_proj_v,
        qsa.q_norm.view(),
        qsa.k_norm.view(),
        q_v,
        kv_pool.view(),
        dst_slots_buf.view(),
        qsa_p,
    )?;
    if is_sparse {
        let q_idx_v = a.view(scratch.k_buf)?;
        let scores_v = a.view(scratch.idx_scores)?;
        pipes.qsa_indexer_prep_q(batch, in_proj_v, qsa.idx_q_norm.view(), q_idx_v, idx_p)?;
        batch.barrier()?;
        pipes.qsa_indexer_score_q8(
            batch,
            q_idx_v,
            block_keys_i8.view(),
            block_scales.view(),
            scores_v,
            idx_p,
        )?;
        batch.barrier()?;
        pipes.qsa_indexer_topk(batch, scores_v, idx_buf.view(), idx_p)?;
    }

    // Commit & wait so `kv_pool` (new tail tokens) and `idx_buf` (selected logical indices) are
    // visible to the CPU before paging.
    let prev = std::mem::replace(batch, ctx.begin_concurrent_batch(true)?);
    prev.commit_and_wait()?;

    let mut logical_indices: Vec<i32> = if is_sparse {
        let raw = idx_buf.as_bytes()?;
        let mut out = Vec::with_capacity(n_idx_elems);
        for &chunk in raw
            .get(..idx_bytes)
            .ok_or_else(|| {
                EngineError::InvalidInput("host_tok_idx_buf shorter than expected".to_owned())
            })?
            .as_chunks::<4>()
            .0
        {
            out.push(i32::from_ne_bytes(chunk));
        }
        out
    } else {
        let mut out = Vec::with_capacity(n_idx_elems);
        for row in 0..s {
            let causal_end = *offset + row;
            for col in 0..sel_k {
                out.push(if col <= causal_end { col as i32 } else { -1 });
            }
        }
        out
    };

    let plan = PagePartitionPlan::build(&logical_indices, page_table)?;
    let num_passes = plan.num_passes();
    if num_passes == 1 {
        let outcome = page_table.ensure_pages_resident(plan.pass_pages(0))?;
        flush_evicted(&outcome.evicted, kv_pool, cold_store)?;
        load_faulted(&outcome.faulted, kv_pool, cold_store)?;
        let l2p = page_table.logical_to_phys_slice();
        for slot in &mut logical_indices {
            let t = *slot;
            if t >= 0 {
                let tok = t as u32;
                let lp = (tok >> PAGE_SHIFT) as usize;
                let pp = l2p.get(lp).copied().unwrap_or(-1);
                if pp >= 0 {
                    *slot = (((pp as u32) << PAGE_SHIFT) | (tok & PAGE_MASK)) as i32;
                }
            }
        }
        idx_buf.write_slice(&logical_indices)?;
        pipes.qsa_indexed_sdpa_q4_with_sel_k(
            batch,
            q_v,
            kv_pool.view(),
            in_proj_v,
            idx_buf.view(),
            attn_gated_v,
            qsa_p,
            sel_k,
        )?;
    } else {
        // Persist all dirty resident pages (including freshly written tail tokens) before
        // multi-pass eviction cycles across the hot pool.
        let dirty_pages = page_table.dirty_resident_pages();
        if !dirty_pages.is_empty() {
            if kv_pool.placement() == Placement::Host {
                let bytes = kv_pool.as_bytes()?;
                let mut batch_pages: Vec<(u32, &[u8])> = Vec::with_capacity(dirty_pages.len());
                for &(lp, pp) in &dirty_pages {
                    let off = (pp as usize).checked_mul(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool dirty page offset overflow".to_owned())
                    })?;
                    let end = off.checked_add(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool dirty page end overflow".to_owned())
                    })?;
                    let slice = bytes.get(off..end).ok_or_else(|| {
                        EngineError::InvalidInput(
                            "kv_pool dirty page slice out of bounds".to_owned(),
                        )
                    })?;
                    batch_pages.push((lp, slice));
                }
                cold_store.write_pages_batch(&batch_pages)?;
                for &(_, pp) in &dirty_pages {
                    page_table.mark_clean(pp);
                }
            } else {
                let mut stage = vec![0_u8; page_bytes];
                for (lp, pp) in dirty_pages {
                    let off = (pp as usize).checked_mul(page_bytes).ok_or_else(|| {
                        EngineError::InvalidInput("kv_pool dirty page offset overflow".to_owned())
                    })?;
                    ctx.read_device_bytes_at(kv_pool, off, &mut stage)?;
                    cold_store.write_page(lp, &stage)?;
                    page_table.mark_clean(pp);
                }
            }
        }
        let accum_bytes = (s as usize)
            .checked_mul(tc.num_attention_heads as usize)
            .and_then(|v| v.checked_mul(258))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidInput("q4_accum_buf size overflow".to_owned()))?;
        if q4_accum_buf
            .as_ref()
            .is_none_or(|b| b.len_bytes() < accum_bytes)
        {
            *q4_accum_buf = Some(ctx.alloc_buffer(accum_bytes, Placement::DeviceUntracked)?);
        }
        let accum_buf = q4_accum_buf
            .as_ref()
            .ok_or_else(|| EngineError::InvalidInput("missing q4_accum_buf".to_owned()))?;

        let mut pass_buf = vec![-1_i32; n_idx_elems];
        for pass_idx in 0..num_passes {
            page_table.unpin_all();
            let outcome = page_table.ensure_pages_resident(plan.pass_pages(pass_idx))?;
            flush_evicted(&outcome.evicted, kv_pool, cold_store)?;
            load_faulted(&outcome.faulted, kv_pool, cold_store)?;
            plan.fill_pass_remapped(
                &logical_indices,
                pass_idx as u16,
                page_table.logical_to_phys_slice(),
                &mut pass_buf,
            );
            idx_buf.write_slice(&pass_buf)?;
            let pass_flags =
                u32::from(pass_idx == 0) | (u32::from(pass_idx + 1 == num_passes) << 1);
            pipes.qsa_indexed_sdpa_q4_accum(
                batch,
                q_v,
                kv_pool.view(),
                in_proj_v,
                idx_buf.view(),
                accum_buf.view(),
                attn_gated_v,
                qsa_p,
                sel_k,
                pass_flags,
            )?;
            if pass_idx + 1 < num_passes {
                let step_batch = std::mem::replace(batch, ctx.begin_concurrent_batch(true)?);
                step_batch.commit_and_wait()?;
            }
        }
    }

    *offset = new_offset;
    batch.barrier()?;
    qsa.encode_o_proj(pipes, batch, attn_gated_v, block_out_v, s)?;
    batch.barrier()?;
    Ok(())
}

/// Encodes one end-to-end fused 256-expert MoE + shared expert block (reused by both the 40 main
/// layers and the 1-layer Lightning MTP head).
///
/// Returns `Ok(true)` when the output resides in the L2-hot FP32 `scratch.moe_accum_f32` buffer
/// (SM80+ split-queue Marlin MoE `atomicAdd` path, zero `moe_combine_shared`!), or `Ok(false)`
/// when the output resides in BF16 `scratch.block_out`.
pub(crate) fn encode_moe_block<B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    mlp: &Moe<B>,
    scratch: &Scratch<B>,
    s: u32,
) -> Result<bool> {
    let d = tc.hidden_size;
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let moe_logits_v = a.view(scratch.moe_logits)?;
    let moe_idx_v = a.view(scratch.moe_top_idx)?;
    let moe_w_v = a.view(scratch.moe_top_w)?;
    let moe_inter_v = a.view(scratch.moe_inter)?;
    let sh_gu_v = a.view(scratch.shared_gu)?;
    let sh_act_v = a.view(scratch.shared_act)?;
    let sh_out_v = a.view(scratch.shared_out)?;
    let sh_gate_v = a.view(scratch.shared_gate)?;
    let block_out_v = a.view(scratch.block_out)?;
    let moe_accum_v = a.view(scratch.moe_accum_f32)?;

    let moe_p = MoeParams {
        s,
        d,
        i: tc.moe_intermediate_size,
        e: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        g: 64,
    };

    // Fast SM80+ Marlin MoE path with explicit dual-branch DAG overlap (`clade:RFC-129` M1):
    // - Branch 0 (Routed): router(+topk) -> [build_marlin_tasks] -> routed gate_up+SwiGLU
    // - Branch 1 (Shared): (shared_gate_up+SwiGLU || shared_gate) -> shared_down ->
    //   [seed_accum_f32]
    // - Join -> routed down (+ L2-hot FP32 atomicAdd or GEMV combine)
    // Branch 0 and Branch 1 touch disjoint scratch buffers and run concurrently inside CUDA Graph!
    if let MoeRoutedWeights::Marlin { gu, down } = &mlp.routed {
        let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
        let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
        let fuse_router_topk = pipes.can_fuse_moe_router_topk(moe_p);

        batch.parallel_branch_begin()?;

        // Branch 0 (Routed Expert path): router -> [topk] -> [build_tasks] -> routed gate_up
        if fuse_router_topk {
            pipes.moe_router_topk(
                batch,
                mixed_v,
                mlp.gate_w.view(),
                moe_logits_v,
                moe_idx_v,
                moe_w_v,
                moe_p,
            )?;
        } else {
            pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), moe_logits_v, moe_p)?;
            batch.barrier()?;
            pipes.moe_topk8(batch, moe_logits_v, moe_idx_v, moe_w_v, moe_p)?;
        }
        batch.barrier()?;
        if s <= 2 {
            pipes.moe_marlin_gemv_gate_up_swiglu_4b(
                batch,
                mixed_v,
                moe_idx_v,
                gu.as_view(),
                moe_inter_v,
                moe_p,
            )?;
        } else {
            pipes.moe_build_marlin_tasks(
                batch,
                moe_idx_v,
                expert_offsets_v,
                sorted_slots_v,
                moe_p,
            )?;
            batch.barrier()?;
            pipes.moe_marlin_gate_up_f32_4b(
                batch,
                mixed_v,
                sorted_slots_v,
                gu.as_view(),
                moe_inter_v,
                moe_p,
            )?;
        }

        // Branch 1 (Shared Expert path): overlaps completely with Branch 0!
        batch.parallel_branch_next()?;
        let sh_swiglu_fused = if mlp.lora_shared_gate_up.is_some() {
            mlp.encode_shared_gate_up(pipes, batch, mixed_v, sh_gu_v, s)?;
            false
        } else {
            match &mlp.shared_gate_up {
                LinearWeight::Marlin(mw) => {
                    pipes.qmm_marlin_swiglu(batch, mixed_v, mw.as_view(), sh_act_v, s)?;
                    true
                }
                LinearWeight::Raw(q) => {
                    pipes.qmv_or_qmm(batch, mixed_v, q.as_view(), sh_gu_v, s)?;
                    false
                }
                LinearWeight::Mxfp(mx) => {
                    pipes.mxfp_matmul(batch, mixed_v, mx.as_view(), sh_gu_v, s)?;
                    false
                }
            }
        };
        pipes.qmv_or_qmm(batch, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
        batch.barrier()?;
        if !sh_swiglu_fused {
            pipes.swiglu_split_last(
                batch,
                sh_gu_v,
                sh_act_v,
                s,
                tc.shared_expert_intermediate_size,
            )?;
            batch.barrier()?;
        }
        mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
        if s > 2 && s < 16 {
            batch.barrier()?;
            pipes.moe_seed_accum_f32(batch, sh_out_v, sh_gate_v, moe_accum_v, moe_p)?;
        }

        batch.parallel_branch_join()?;

        if s <= 2 {
            pipes.moe_marlin_gemv_down_combine_4b(
                batch,
                moe_inter_v,
                moe_idx_v,
                moe_w_v,
                down.as_view(),
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
            )?;
            batch.barrier()?;
            return Ok(false);
        }

        if s >= 16 {
            // Unified single-kernel TC Marlin Down (`BN=128`) writing L2-hot BF16 `expert_out`
            // (zero global FP32 `atomicAdd`!) + vectorized `moe_combine_shared` (`clade:RFC-132`
            // P0).
            let expert_out_v = a.view(scratch.moe_expert_out)?;
            pipes.moe_marlin_down_and_combine_4b(
                batch,
                moe_inter_v,
                sorted_slots_v,
                moe_w_v,
                down.as_view(),
                sh_out_v,
                sh_gate_v,
                expert_out_v,
                block_out_v,
                moe_p,
            )?;
            batch.barrier()?;
            return Ok(false);
        }

        pipes.moe_marlin_down_f32_4b(
            batch,
            moe_inter_v,
            sorted_slots_v,
            moe_w_v,
            down.as_view(),
            moe_accum_v,
            moe_p,
        )?;
        batch.barrier()?;
        return Ok(true);
    }

    let is_mxfp4_routed = matches!(&mlp.routed, MoeRoutedWeights::Mxfp4 { .. });
    let is_raw3b_routed = matches!(&mlp.routed, MoeRoutedWeights::Raw3b { .. });
    let is_gguf_routed = matches!(&mlp.routed, MoeRoutedWeights::Gguf { .. });
    if matches!(&mlp.routed, MoeRoutedWeights::Paged { .. }) {
        return Err(EngineError::InvalidInput(
            "paged MoE layer requires encode_moe_block_paged (solo decode/prefill/MTP path)"
                .to_owned(),
        ));
    }

    let use_fused_shared = mlp.lora_shared_gate_up.is_none()
        && match &mlp.shared_gate_up {
            LinearWeight::Raw(q) => pipes.can_fuse_moe_shared_m(s, q.bits, mlp.shared_gate.bits),
            LinearWeight::Marlin(_) | LinearWeight::Mxfp(_) => false,
        };
    let fuse_router_topk = pipes.can_fuse_moe_router_topk(moe_p);
    let fuse_shared_down = !is_mxfp4_routed
        && !is_raw3b_routed
        && !is_gguf_routed
        && use_fused_shared
        && mlp.lora_shared_down.is_none()
        && match &mlp.shared_down {
            LinearWeight::Raw(q) => pipes.can_fuse_moe_shared_down(
                moe_p,
                tc.shared_expert_intermediate_size,
                q.bits,
                q.group_size,
            ),
            LinearWeight::Marlin(_) | LinearWeight::Mxfp(_) => false,
        };

    // Concurrent Stage 1: `[router(+topk) || shared_fused (or shared_gate_up || shared_gate)]`!
    if fuse_router_topk {
        pipes.moe_router_topk(
            batch,
            mixed_v,
            mlp.gate_w.view(),
            moe_logits_v,
            moe_idx_v,
            moe_w_v,
            moe_p,
        )?;
    } else {
        pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), moe_logits_v, moe_p)?;
    }
    if use_fused_shared && let LinearWeight::Raw(q) = &mlp.shared_gate_up {
        pipes.moe_shared_fused_m(
            batch,
            mixed_v,
            q.as_view(),
            mlp.shared_gate.as_view(),
            sh_act_v,
            sh_gate_v,
            s,
            d,
            tc.shared_expert_intermediate_size,
        )?;
    } else {
        mlp.encode_shared_gate_up(pipes, batch, mixed_v, sh_gu_v, s)?;
        pipes.qmv_or_qmm(batch, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
    }
    batch.barrier()?;

    let use_grouped_moe =
        !is_raw3b_routed && !is_gguf_routed && pipes.prefer_grouped_moe(s) && scratch.max_s >= 2;
    let fuse_topk_bucket_sort =
        use_grouped_moe && !fuse_router_topk && pipes.can_fuse_moe_topk_bucket_sort(moe_p);

    // Concurrent Stage 2: `[moe_topk8(+bucket_sort) || shared_down (or swiglu_split_last)]` —
    // skipped entirely when both `router+topk` and `shared_down+down_combine` are fused!
    if !fuse_router_topk || !fuse_shared_down {
        if !fuse_router_topk {
            if fuse_topk_bucket_sort {
                let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
                let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
                pipes.moe_topk8_bucket_sort(
                    batch,
                    moe_logits_v,
                    moe_idx_v,
                    moe_w_v,
                    expert_offsets_v,
                    sorted_slots_v,
                    moe_p,
                )?;
            } else {
                pipes.moe_topk8(batch, moe_logits_v, moe_idx_v, moe_w_v, moe_p)?;
            }
        }
        if use_fused_shared {
            if !fuse_shared_down {
                mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
            }
        } else {
            pipes.swiglu_split_last(
                batch,
                sh_gu_v,
                sh_act_v,
                s,
                tc.shared_expert_intermediate_size,
            )?;
        }
        batch.barrier()?;
    }

    // Stage 3: if `!use_fused_shared`, launch `shared_down` concurrently with routed experts
    // (`shared_out` is not read until the final `combine` step!).
    if !use_fused_shared {
        mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
    }
    match &mlp.routed {
        MoeRoutedWeights::Mxfp4 {
            switch_gate_w,
            switch_gate_s,
            switch_up_w,
            switch_up_s,
            switch_down_w,
            switch_down_s,
        } => {
            if use_grouped_moe {
                let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
                let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
                let expert_out_v = a.view(scratch.moe_expert_out)?;
                pipes.moe_grouped_mxfp4_and_combine(
                    batch,
                    mixed_v,
                    moe_idx_v,
                    moe_w_v,
                    switch_gate_w.view(),
                    switch_gate_s.view(),
                    switch_up_w.view(),
                    switch_up_s.view(),
                    switch_down_w.view(),
                    switch_down_s.view(),
                    sh_out_v,
                    sh_gate_v,
                    expert_offsets_v,
                    sorted_slots_v,
                    moe_inter_v,
                    expert_out_v,
                    block_out_v,
                    moe_p,
                    fuse_topk_bucket_sort,
                )?;
            } else {
                pipes.moe_decode_and_combine_mxfp4(
                    batch,
                    mixed_v,
                    moe_idx_v,
                    moe_w_v,
                    switch_gate_w.view(),
                    switch_gate_s.view(),
                    switch_up_w.view(),
                    switch_up_s.view(),
                    switch_down_w.view(),
                    switch_down_s.view(),
                    sh_out_v,
                    sh_gate_v,
                    moe_inter_v,
                    block_out_v,
                    moe_p,
                )?;
            }
            batch.barrier()?;
            return Ok(false);
        }
        MoeRoutedWeights::Raw {
            switch_gate_w,
            switch_gate_s,
            switch_gate_b,
            switch_up_w,
            switch_up_s,
            switch_up_b,
            switch_down_w,
            switch_down_s,
            switch_down_b,
        } => {
            if use_grouped_moe {
                let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
                let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
                let expert_out_v = a.view(scratch.moe_expert_out)?;
                if fuse_topk_bucket_sort {
                    pipes.moe_grouped_prefill_4b_presorted(
                        batch,
                        mixed_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_out_v,
                        sh_gate_v,
                        expert_offsets_v,
                        sorted_slots_v,
                        moe_inter_v,
                        expert_out_v,
                        block_out_v,
                        moe_p,
                    )?;
                } else {
                    pipes.moe_grouped_prefill_4b(
                        batch,
                        mixed_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_out_v,
                        sh_gate_v,
                        expert_offsets_v,
                        sorted_slots_v,
                        moe_inter_v,
                        expert_out_v,
                        block_out_v,
                        moe_p,
                    )?;
                }
            } else {
                pipes.moe_gate_up_swiglu_4b(
                    batch,
                    mixed_v,
                    moe_idx_v,
                    switch_gate_w.view(),
                    switch_gate_s.view(),
                    switch_gate_b.view(),
                    switch_up_w.view(),
                    switch_up_s.view(),
                    switch_up_b.view(),
                    moe_inter_v,
                    moe_p,
                )?;
                batch.barrier()?;
                if fuse_shared_down && let LinearWeight::Raw(sh_down_q) = &mlp.shared_down {
                    pipes.moe_down_shared_combine(
                        batch,
                        moe_inter_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_act_v,
                        sh_down_q.as_view(),
                        sh_gate_v,
                        block_out_v,
                        moe_p,
                    )?;
                } else {
                    pipes.moe_down_combine_4b(
                        batch,
                        moe_inter_v,
                        moe_idx_v,
                        moe_w_v,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        sh_out_v,
                        sh_gate_v,
                        block_out_v,
                        moe_p,
                    )?;
                }
            }
        }
        MoeRoutedWeights::Raw3b {
            switch_gate_w,
            switch_gate_s,
            switch_gate_b,
            switch_up_w,
            switch_up_s,
            switch_up_b,
            switch_down_w,
            switch_down_s,
            switch_down_b,
        } => {
            pipes.moe_gate_up_swiglu_3b(
                batch,
                mixed_v,
                moe_idx_v,
                switch_gate_w.view(),
                switch_gate_s.view(),
                switch_gate_b.view(),
                switch_up_w.view(),
                switch_up_s.view(),
                switch_up_b.view(),
                moe_inter_v,
                moe_p,
            )?;
            batch.barrier()?;
            pipes.moe_down_combine_3b(
                batch,
                moe_inter_v,
                moe_idx_v,
                moe_w_v,
                switch_down_w.view(),
                switch_down_s.view(),
                switch_down_b.view(),
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
            )?;
        }
        MoeRoutedWeights::Gguf { gate, up, down } => {
            let expert_out_v = a.view(scratch.moe_expert_out)?;
            pipes.gguf_moe_gate_up_swiglu(
                batch,
                mixed_v,
                moe_idx_v,
                gate.as_view(),
                up.as_view(),
                moe_inter_v,
                moe_p,
            )?;
            batch.barrier()?;
            pipes.gguf_moe_down_combine_shared(
                batch,
                moe_inter_v,
                moe_idx_v,
                moe_w_v,
                down.as_view(),
                expert_out_v,
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
            )?;
        }
        MoeRoutedWeights::Marlin { .. } | MoeRoutedWeights::Paged { .. } => {
            return Err(EngineError::InvalidInput(
                "unexpected MoE routed weight variant in encode_moe_block".to_owned(),
            ));
        }
    }
    batch.barrier()?;
    Ok(false)
}

fn detect_prefix_and_fold(repo: &SafetensorsRepo) -> Result<(String, String, bool)> {
    if repo
        .meta("language_model.model.embed_tokens.weight")
        .is_some()
    {
        let has_ple_shards = repo
            .meta("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight")
            .is_some();
        return Ok((
            "language_model.model.".to_owned(),
            "language_model.lm_head".to_owned(),
            has_ple_shards,
        ));
    }
    if repo
        .meta("model.language_model.embed_tokens.weight")
        .is_some()
    {
        return Ok((
            "model.language_model.".to_owned(),
            "lm_head".to_owned(),
            true,
        ));
    }
    if repo.meta("model.embed_tokens.weight").is_some() {
        return Ok(("model.".to_owned(), "lm_head".to_owned(), false));
    }
    Err(EngineError::InvalidConfig(
        "could not detect Qwen4 tensor prefix in safetensors repo".to_owned(),
    ))
}

pub(crate) fn load_quant_linear<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    in_dim: u32,
) -> Result<QuantWeight<B>> {
    let (w_meta, w_q) = repo.load_buffer(ctx, &format!("{prefix}.weight"))?;
    let (s_meta, scales) = repo.load_buffer(ctx, &format!("{prefix}.scales"))?;
    let (_, biases) = repo.load_buffer(ctx, &format!("{prefix}.biases"))?;
    let out_dim = u32::try_from(*w_meta.shape.first().unwrap_or(&0)).unwrap_or(0);
    let w_cols = u32::try_from(*w_meta.shape.get(1).unwrap_or(&0)).unwrap_or(0);
    let s_cols = u32::try_from(*s_meta.shape.get(1).unwrap_or(&1)).unwrap_or(1);
    let group_size = in_dim / s_cols.max(1);
    let bits = (w_cols * 32) / in_dim.max(1);
    Ok(QuantWeight {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

pub(crate) fn load_hc<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    fold_one: bool,
    emit_inject: bool,
) -> Result<GatedResidual<B>> {
    let hc_d = tc
        .hc_count
        .checked_mul(tc.hidden_size)
        .ok_or_else(|| EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned()))?;
    let hc_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.hc_norm.weight"), fold_one)?;
    let down_base = load_quant_linear(ctx, repo, &format!("{prefix}.input_mix_weight_down"), hc_d)?;
    let down = if emit_inject
        && repo
            .meta(&format!("{prefix}.block_inject_weight.weight"))
            .is_some()
    {
        let inj = load_quant_linear(ctx, repo, &format!("{prefix}.block_inject_weight"), hc_d)?;
        QuantWeight::concat_rows(ctx, &[&down_base, &inj])?
    } else {
        down_base
    };
    let up = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.input_mix_weight_up"),
        tc.hc_lowrank_dim,
    )?;
    Ok(GatedResidual {
        hc_norm,
        down: LinearWeight::Raw(down),
        up: LinearWeight::Raw(up),
        emit_inject,
    })
}

fn load_gdn<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
) -> Result<Gdn<B>> {
    let d = tc.hidden_size;
    let qkv = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_qkv"), d)?;
    let z = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_z"), d)?;
    let b = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_b"), d)?;
    let a = load_quant_linear(ctx, repo, &format!("{prefix}.in_proj_a"), d)?;
    let s1 = qkv
        .out_dim
        .checked_add(z.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN in_proj split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(b.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("GDN in_proj split2 overflow".to_owned()))?;
    let splits = [qkv.out_dim, s1, s2];
    let in_proj = QuantWeight::concat_rows(ctx, &[&qkv, &z, &b, &a])?;
    let (_, conv_w) = repo.load_buffer(ctx, &format!("{prefix}.conv1d.weight"))?;
    let a_log = repo.load_f32_buffer(ctx, &format!("{prefix}.A_log"))?;
    let dt_bias = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.dt_bias"), false)?;
    // Note: `linear_attn.norm.weight` is NEVER `1 + w` folded!
    let norm_w = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.norm.weight"), false)?;
    let out_in_dim = tc
        .linear_num_value_heads
        .checked_mul(tc.linear_value_head_dim)
        .ok_or_else(|| {
            EngineError::InvalidConfig(
                "GDN linear_num_value_heads * linear_value_head_dim overflow".to_owned(),
            )
        })?;
    let out_proj = load_quant_linear(ctx, repo, &format!("{prefix}.out_proj"), out_in_dim)?;
    Ok(Gdn {
        in_proj: LinearWeight::Raw(in_proj),
        splits,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out_proj: LinearWeight::Raw(out_proj),
        lora_in: None,
        lora_out: None,
    })
}

pub(crate) fn load_qsa<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    fold_one: bool,
) -> Result<Qsa<B>> {
    let d = tc.hidden_size;
    let q = load_quant_linear(ctx, repo, &format!("{prefix}.q_proj"), d)?;
    let k = load_quant_linear(ctx, repo, &format!("{prefix}.k_proj"), d)?;
    let v = load_quant_linear(ctx, repo, &format!("{prefix}.v_proj"), d)?;
    let idx = load_quant_linear(ctx, repo, &format!("{prefix}.indexer.index_qk_proj"), d)?;
    let s1 = q
        .out_dim
        .checked_add(k.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("QSA in_proj split1 overflow".to_owned()))?;
    let s2 = s1
        .checked_add(v.out_dim)
        .ok_or_else(|| EngineError::InvalidConfig("QSA in_proj split2 overflow".to_owned()))?;
    let splits = [q.out_dim, s1, s2];
    let in_proj = QuantWeight::concat_rows(ctx, &[&q, &k, &v, &idx])?;
    let q_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.q_norm.weight"), fold_one)?;
    let k_norm = repo.load_bf16_norm_weight(ctx, &format!("{prefix}.k_norm.weight"), fold_one)?;
    let idx_q_norm = repo.load_bf16_norm_weight(
        ctx,
        &format!("{prefix}.indexer.q_layernorm.weight"),
        fold_one,
    )?;
    let idx_k_norm = repo.load_bf16_norm_weight(
        ctx,
        &format!("{prefix}.indexer.k_layernorm.weight"),
        fold_one,
    )?;
    let o_in_dim = tc
        .num_attention_heads
        .checked_mul(tc.head_dim)
        .ok_or_else(|| {
            EngineError::InvalidConfig("QSA num_attention_heads * head_dim overflow".to_owned())
        })?;
    let o_proj = load_quant_linear(ctx, repo, &format!("{prefix}.o_proj"), o_in_dim)?;
    Ok(Qsa {
        in_proj: LinearWeight::Raw(in_proj),
        splits,
        q_norm,
        k_norm,
        idx_q_norm,
        idx_k_norm,
        o_proj: LinearWeight::Raw(o_proj),
        lora_in: None,
        lora_o: None,
    })
}

pub(crate) fn load_moe<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
) -> Result<Moe<B>> {
    let d = tc.hidden_size;
    let (_, gate_w) = repo.load_buffer(ctx, &format!("{prefix}.gate.weight"))?;
    let (_, switch_gate_w) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.weight"))?;
    let (_, switch_gate_s) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.scales"))?;
    let (_, switch_gate_b) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.gate_proj.biases"))?;
    let (_, switch_up_w) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.weight"))?;
    let (_, switch_up_s) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.scales"))?;
    let (_, switch_up_b) = repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.up_proj.biases"))?;
    let (_, switch_down_w) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.weight"))?;
    let (_, switch_down_s) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.scales"))?;
    let (_, switch_down_b) =
        repo.load_buffer(ctx, &format!("{prefix}.switch_mlp.down_proj.biases"))?;

    let sh_g = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.gate_proj"), d)?;
    let sh_u = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.up_proj"), d)?;
    let shared_gate_up = QuantWeight::concat_rows(ctx, &[&sh_g, &sh_u])?;
    let shared_down = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.shared_expert.down_proj"),
        tc.shared_expert_intermediate_size,
    )?;
    let shared_gate = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert_gate"), d)?;

    Ok(Moe {
        gate_w,
        routed: MoeRoutedWeights::Raw {
            switch_gate_w,
            switch_gate_s,
            switch_gate_b,
            switch_up_w,
            switch_up_s,
            switch_up_b,
            switch_down_w,
            switch_down_s,
            switch_down_b,
        },
        shared_gate_up: LinearWeight::Raw(shared_gate_up),
        shared_down: LinearWeight::Raw(shared_down),
        shared_gate,
        lora_shared_gate_up: None,
        lora_shared_down: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_block_paged<B: Backend>(
    ctx: &B,
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    mlp: &Moe<B>,
    scratch: &Scratch<B>,
    s: u32,
    layer_idx: usize,
    ec: &ExpertSlabCache<B>,
) -> Result<()> {
    let a = &scratch.arena;
    let mixed_v = a.view(scratch.mixed_in)?;
    let moe_logits_v = a.view(scratch.moe_logits)?;
    let moe_w_v = a.view(scratch.moe_top_w)?;
    let moe_inter_v = a.view(scratch.moe_inter)?;
    let sh_gu_v = a.view(scratch.shared_gu)?;
    let sh_act_v = a.view(scratch.shared_act)?;
    let sh_out_v = a.view(scratch.shared_out)?;
    let sh_gate_v = a.view(scratch.shared_gate)?;
    let block_out_v = a.view(scratch.block_out)?;

    let d = tc.hidden_size;
    let moe_p = MoeParams {
        s,
        d,
        i: tc.moe_intermediate_size,
        e: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        g: 64,
    };
    let n_slots = (s as usize) * (tc.num_experts_per_tok as usize);
    let layout = ec.layout();

    // Stage 1: Router + Shared Expert (runs ONCE even on routed expert cache miss!).
    pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), moe_logits_v, moe_p)?;
    let use_fused_shared = mlp.lora_shared_gate_up.is_none()
        && match &mlp.shared_gate_up {
            LinearWeight::Raw(q) => pipes.can_fuse_moe_shared_m(s, q.bits, mlp.shared_gate.bits),
            LinearWeight::Marlin(_) | LinearWeight::Mxfp(_) => false,
        };
    if use_fused_shared && let LinearWeight::Raw(q) = &mlp.shared_gate_up {
        pipes.moe_shared_fused_m(
            batch,
            mixed_v,
            q.as_view(),
            mlp.shared_gate.as_view(),
            sh_act_v,
            sh_gate_v,
            s,
            d,
            tc.shared_expert_intermediate_size,
        )?;
    } else {
        mlp.encode_shared_gate_up(pipes, batch, mixed_v, sh_gu_v, s)?;
        pipes.qmv_or_qmm(batch, mixed_v, mlp.shared_gate.as_view(), sh_gate_v, s)?;
    }
    batch.barrier()?;

    let is_prefill = s > 4;

    // Stage 2:
    // - Decode / verify (`s <= 4`): speculative single-pass paged MoE + non-blocking lookahead
    //   prefetch for layer `layer_idx + 1` overlapped with GPU execution!
    // - Prefill (`s > 4`): route-only first pass (skips wasted speculative paged MoE compute that
    //   would miss and replay), bulk-loads all unique active experts via 8-thread `pread`, then
    //   executes the two paged MoE kernels ONCE (`clade:DES-474` Phase 6B)!
    if !is_prefill {
        ec.prefetch_layer_hint(layer_idx + 1);
    }
    if use_fused_shared {
        mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
    } else {
        pipes.swiglu_split_last(
            batch,
            sh_gu_v,
            sh_act_v,
            s,
            tc.shared_expert_intermediate_size,
        )?;
    }
    ec.with_layer_step_views(ctx, layer_idx, n_slots, |top_idx_v, addr_v, miss_v| {
        pipes.moe_topk8(batch, moe_logits_v, top_idx_v, moe_w_v, moe_p)?;
        batch.barrier()?;
        if !use_fused_shared {
            mlp.encode_shared_down(pipes, batch, sh_act_v, sh_out_v, s)?;
        }
        if !is_prefill {
            pipes.moe_gate_up_swiglu_4b_paged(
                batch,
                mixed_v,
                top_idx_v,
                addr_v,
                miss_v,
                moe_inter_v,
                moe_p,
                layout,
            )?;
            batch.barrier()?;
            pipes.moe_down_combine_4b_paged(
                batch,
                moe_inter_v,
                top_idx_v,
                moe_w_v,
                addr_v,
                miss_v,
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
                layout,
            )?;
        }
        batch.barrier()?;
        Ok(())
    })?;

    // Commit to check `miss_flag` (decode) or retrieve route-only `selected_ids` (prefill).
    let concurrent = pipes.tuning().concurrent_decode;
    std::mem::replace(batch, ctx.begin_concurrent_batch(concurrent)?).commit_and_wait()?;
    let (missed, selected_ids) = ec.read_step_routing(n_slots)?;
    let loaded = ec.ensure_experts(layer_idx, &selected_ids, is_prefill)?;

    if is_prefill || missed || loaded > 0 {
        // Execute the two paged MoE kernels (first and only pass on prefill; targeted replay on
        // decode cache miss — router, shared expert, and KV/GDN caches are untouched!).
        ec.with_layer_step_views(ctx, layer_idx, n_slots, |top_idx_v, addr_v, miss_v| {
            pipes.moe_gate_up_swiglu_4b_paged(
                batch,
                mixed_v,
                top_idx_v,
                addr_v,
                miss_v,
                moe_inter_v,
                moe_p,
                layout,
            )?;
            batch.barrier()?;
            pipes.moe_down_combine_4b_paged(
                batch,
                moe_inter_v,
                top_idx_v,
                moe_w_v,
                addr_v,
                miss_v,
                sh_out_v,
                sh_gate_v,
                block_out_v,
                moe_p,
                layout,
            )?;
            batch.barrier()?;
            Ok(())
        })?;
    }
    Ok(())
}

fn load_moe_paged<B: Backend>(
    ctx: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    tc: &TextConfig,
    layer_idx: usize,
) -> Result<Moe<B>> {
    let d = tc.hidden_size;
    let (_, gate_w) = repo.load_buffer(ctx, &format!("{prefix}.gate.weight"))?;
    let sh_g = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.gate_proj"), d)?;
    let sh_u = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert.up_proj"), d)?;
    let shared_gate_up = QuantWeight::concat_rows(ctx, &[&sh_g, &sh_u])?;
    let shared_down = load_quant_linear(
        ctx,
        repo,
        &format!("{prefix}.shared_expert.down_proj"),
        tc.shared_expert_intermediate_size,
    )?;
    let shared_gate = load_quant_linear(ctx, repo, &format!("{prefix}.shared_expert_gate"), d)?;
    Ok(Moe {
        gate_w,
        routed: MoeRoutedWeights::Paged { layer_idx },
        shared_gate_up: LinearWeight::Raw(shared_gate_up),
        shared_down: LinearWeight::Raw(shared_down),
        shared_gate,
        lora_shared_gate_up: None,
        lora_shared_down: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_ple<B: Qwen4Backend>(
    ctx: &Arc<B>,
    kernels: &Qwen4Kernels<B>,
    repo: &Arc<SafetensorsRepo>,
    prefix: &str,
    tc: &TextConfig,
    ple_idx: usize,
    fold_one: bool,
    ple_bits: PleBits,
    ple_disk: bool,
) -> Result<Ple<B>> {
    let layout = NgramLayout::build(
        tc.vocab_size as usize,
        tc.ngram_size,
        tc.heads_per_ngram,
        tc.ngram_vocab_size_base,
        tc.seed,
        ple_idx,
    );

    let ng_pfx = format!("{prefix}.ple_embedding.ngram_embedding");
    let num_shards = (0..)
        .take_while(|i| repo.meta(&format!("{ng_pfx}.shards.{i}.weight")).is_some())
        .count();

    let (prefixes, first_w, first_s) = if num_shards > 0 {
        let pfx_list: Vec<String> = (0..num_shards)
            .map(|i| format!("{ng_pfx}.shards.{i}"))
            .collect();
        (
            pfx_list,
            format!("{ng_pfx}.shards.0.weight"),
            format!("{ng_pfx}.shards.0.scales"),
        )
    } else {
        let pfx_list: Vec<String> = (0..layout.ngram_heads)
            .map(|h| format!("{ng_pfx}.{h}"))
            .collect();
        (
            pfx_list,
            format!("{ng_pfx}.0.weight"),
            format!("{ng_pfx}.0.scales"),
        )
    };

    let m0 = repo
        .meta(&first_w)
        .ok_or_else(|| EngineError::InvalidConfig(format!("missing {first_w}")))?;
    let s0 = repo
        .meta(&first_s)
        .ok_or_else(|| EngineError::InvalidConfig(format!("missing {first_s}")))?;
    let w_cols = *m0.shape.get(1).unwrap_or(&16) as u32;
    let s_cols = *s0.shape.get(1).unwrap_or(&4) as u32;
    let head_dim = tc.hidden_size / u32::try_from(layout.ngram_heads).unwrap_or(16);
    let src_bits = (w_cols * 32) / head_dim.max(1);
    let src_group_size = head_dim / s_cols.max(1);

    let progressive = !ple_disk && ple_bits != PleBits::Bits3 && ple_progressive_from_env();
    let (table, bits, group_size) = if ple_disk {
        let disk = DiskPleTable::from_repo(
            &**ctx,
            Arc::clone(repo),
            &prefixes,
            &layout,
            head_dim,
            src_bits,
            src_group_size,
            tc.ngram_size,
            tc.heads_per_ngram,
        )?;
        (PleTable::Disk(disk), src_bits, src_group_size)
    } else if progressive {
        let disk = DiskPleTable::from_repo(
            &**ctx,
            Arc::clone(repo),
            &prefixes,
            &layout,
            head_dim,
            src_bits,
            src_group_size,
            tc.ngram_size,
            tc.heads_per_ngram,
        )?;
        let resident: Arc<OnceLock<ResidentPleBuffers<B>>> = Arc::new(OnceLock::new());
        let resident_bg = Arc::clone(&resident);
        let ctx_bg = Arc::clone(ctx);
        let repo_bg = Arc::clone(repo);
        let prefixes_bg = prefixes.clone();
        let mults_v = layout.multipliers.clone();
        let head_sizes_v = layout.head_vocab_sizes.clone();
        let head_offs_v = layout.head_offsets.clone();
        let handle = std::thread::Builder::new()
            .name("tensa-ple-warmup".to_owned())
            .spawn(move || {
                let t0 = Instant::now();
                let load_res = (|| -> Result<ResidentPleBuffers<B>> {
                    let mults = ctx_bg.buffer_from_slice(&mults_v)?;
                    let head_sizes = ctx_bg.buffer_from_slice(&head_sizes_v)?;
                    let head_row_offs = ctx_bg.buffer_from_slice(&head_offs_v)?;
                    let load_part = |part: &str| -> Result<B::Buffer> {
                        let names: Vec<String> =
                            prefixes_bg.iter().map(|p| format!("{p}.{part}")).collect();
                        Ok(repo_bg.load_concat_parallel(&*ctx_bg, &names)?)
                    };
                    let table_w = load_part("weight")?;
                    let table_s = load_part("scales")?;
                    let table_b = load_part("biases")?;
                    let residency = ctx_bg
                        .wire_buffers(&[
                            &mults,
                            &head_sizes,
                            &head_row_offs,
                            &table_w,
                            &table_s,
                            &table_b,
                        ])
                        .ok();
                    Ok(ResidentPleBuffers {
                        mults,
                        head_sizes,
                        head_row_offs,
                        table_w,
                        table_s,
                        table_b,
                        _residency: residency,
                    })
                })();
                match load_res {
                    Ok(bufs) => {
                        let mib = (bufs.table_w.len_bytes()
                            + bufs.table_s.len_bytes()
                            + bufs.table_b.len_bytes())
                            / (1024 * 1024);
                        let _ = resident_bg.set(bufs);
                        tracing::info!(
                            ple_mib = mib,
                            elapsed_secs = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
                            "progressive background PLE GPU warmup complete; switched to resident GPU table"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "progressive background PLE warmup failed; staying on DiskPleTable + HotPleRowCache"
                        );
                    }
                }
            })
            .ok();
        (
            PleTable::Progressive {
                disk,
                resident,
                _loader: Mutex::new(handle),
            },
            src_bits,
            src_group_size,
        )
    } else {
        let mults = ctx.buffer_from_slice(&layout.multipliers)?;
        let head_sizes = ctx.buffer_from_slice(&layout.head_vocab_sizes)?;
        let head_row_offs = ctx.buffer_from_slice(&layout.head_offsets)?;
        let (table_w, table_s, table_b, bits, group_size) = if ple_bits == PleBits::Bits3
            && src_bits > 3
        {
            let (tw, ts, tb) = repo.load_concat_ple_requantized_3bit(
                &**ctx,
                kernels,
                &prefixes,
                head_dim,
                src_bits,
                src_group_size,
            )?;
            (tw, ts, tb, 3_u32, 64_u32)
        } else {
            let load_part = |part: &str| -> Result<B::Buffer> {
                let names: Vec<String> = prefixes.iter().map(|p| format!("{p}.{part}")).collect();
                Ok(repo.load_concat_parallel(&**ctx, &names)?)
            };
            (
                load_part("weight")?,
                load_part("scales")?,
                load_part("biases")?,
                src_bits,
                src_group_size,
            )
        };
        (
            PleTable::Resident(ResidentPleBuffers {
                mults,
                head_sizes,
                head_row_offs,
                table_w,
                table_s,
                table_b,
                _residency: None,
            }),
            bits,
            group_size,
        )
    };

    let key_proj = load_quant_linear(&**ctx, repo, &format!("{prefix}.key_proj"), tc.hidden_size)?;
    let value_proj = load_quant_linear(
        &**ctx,
        repo,
        &format!("{prefix}.value_proj"),
        tc.hidden_size,
    )?;
    let norm_key =
        repo.load_bf16_norm_weight(&**ctx, &format!("{prefix}.norm_key.weight"), fold_one)?;
    let norm_query =
        repo.load_bf16_norm_weight(&**ctx, &format!("{prefix}.norm_query.weight"), fold_one)?;
    let norm_conv =
        repo.load_bf16_norm_weight(&**ctx, &format!("{prefix}.norm_conv.weight"), fold_one)?;
    let (_, conv_w) = repo.load_buffer(&**ctx, &format!("{prefix}.conv1d.weight"))?;

    Ok(Ple {
        table,
        head_dim,
        bits,
        group_size,
        num_heads: u32::try_from(layout.ngram_heads).unwrap_or(16),
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv_w,
    })
}

/// Extracts one dequantized FP32 embedding vector `[hidden_size]` from the target model's
/// quantized (or dense BF16) `embed_tokens` table. Uses a zero-GPU-sync host fast path (~2 µs)
/// on unified-memory backends (Apple Silicon Metal) and falls back to `embedding_tile` (`hc = 1`)
/// on discrete-VRAM backends (CUDA), matching `embedding_affine_tile` bit-for-bit across all bit
/// widths (`0/4/6/8`).
fn extract_quant_embed_row<B: Backend>(
    ctx: &B,
    pipes: &Qwen4Kernels<B>,
    embed: &QuantWeight<B>,
    tc: &TextConfig,
    token_id: u32,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f32; tc.hidden_size as usize];
    extract_quant_embed_row_into(ctx, pipes, embed, tc, token_id, &mut out)?;
    Ok(out)
}

fn extract_quant_embed_row_into<B: Backend>(
    ctx: &B,
    pipes: &Qwen4Kernels<B>,
    embed: &QuantWeight<B>,
    tc: &TextConfig,
    token_id: u32,
    out: &mut [f32],
) -> Result<()> {
    if token_id >= embed.out_dim {
        return Err(EngineError::InvalidInput(format!(
            "embed token_id {token_id} out of range (vocab {})",
            embed.out_dim
        )));
    }
    let d = tc.hidden_size as usize;
    if out.len() != d {
        return Err(EngineError::InvalidInput(format!(
            "embed_row_f32_into output len {} != hidden_size {d}",
            out.len()
        )));
    }
    let tok = token_id as usize;
    if matches!(embed.bits, 0 | 4 | 6 | 8)
        && let Ok(wq_all) = embed.w_q.as_bytes()
    {
        if embed.bits == 0 {
            let off = tok * d * 2;
            if let Some(row) = wq_all.get(off..off + d * 2) {
                for (c, slot) in out.iter_mut().enumerate() {
                    let bits = u16::from_le_bytes([row[2 * c], row[2 * c + 1]]);
                    *slot = half::bf16::from_bits(bits).to_f32();
                }
                return Ok(());
            }
        } else if let (Ok(sc_all), Ok(bi_all)) = (embed.scales.as_bytes(), embed.biases.as_bytes())
        {
            let gs = embed.group_size as usize;
            let n_groups = d / gs;
            let row_bytes = (d * (embed.bits as usize)) >> 3;
            let w_off = tok * row_bytes;
            let sb_off = tok * n_groups * 2;
            if let (Some(row), Some(sc_row), Some(bi_row)) = (
                wq_all.get(w_off..w_off + row_bytes),
                sc_all.get(sb_off..sb_off + n_groups * 2),
                bi_all.get(sb_off..sb_off + n_groups * 2),
            ) {
                for (c, slot) in out.iter_mut().enumerate() {
                    let q = match embed.bits {
                        8 => u32::from(row[c]),
                        4 => {
                            let bv = row[c >> 1];
                            u32::from(if (c & 1) != 0 { bv >> 4 } else { bv & 0x0f })
                        }
                        _ => {
                            let grp = c >> 2;
                            let rem = c & 3;
                            let b0 = u32::from(row[grp * 3]);
                            let b1 = u32::from(row[grp * 3 + 1]);
                            let b2 = u32::from(row[grp * 3 + 2]);
                            match rem {
                                0 => b0 & 0x3f,
                                1 => ((b0 >> 6) | (b1 << 2)) & 0x3f,
                                2 => ((b1 >> 4) | (b2 << 4)) & 0x3f,
                                _ => (b2 >> 2) & 0x3f,
                            }
                        }
                    };
                    let g_idx = c / gs;
                    let sc = half::bf16::from_bits(u16::from_le_bytes([
                        sc_row[2 * g_idx],
                        sc_row[2 * g_idx + 1],
                    ]))
                    .to_f32();
                    let bi = half::bf16::from_bits(u16::from_le_bytes([
                        bi_row[2 * g_idx],
                        bi_row[2 * g_idx + 1],
                    ]))
                    .to_f32();
                    let bf = half::bf16::from_f32((q as f32).mul_add(sc, bi));
                    *slot = bf.to_f32();
                }
                return Ok(());
            }
        }
    }

    let d_u32 = tc.hidden_size;
    let tok_i32 = i32::try_from(token_id).map_err(|_| {
        EngineError::InvalidInput(format!("embed token_id {token_id} exceeds i32::MAX"))
    })?;
    let tok_buf = ctx.buffer_from_slice(&[tok_i32])?;
    let out_buf = ctx.alloc_zeroed_buffer(d * 2, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;
    pipes.embedding_tile(
        &mut batch,
        tok_buf.view(),
        embed.w_q.view(),
        embed.scales.view(),
        embed.biases.view(),
        out_buf.view(),
        EmbedParams {
            s: 1,
            d: d_u32,
            hc: 1,
            bits: embed.bits,
            g: embed.group_size,
        },
    )?;
    batch.commit_and_wait()?;
    let mut raw = vec![0_u16; d];
    out_buf.read_into(&mut raw)?;
    for (slot, bits) in out.iter_mut().zip(raw) {
        *slot = half::bf16::from_bits(bits).to_f32();
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn qwen4_extract_bf16_row_topk_logprobs(
    row_bytes: &[u8],
    top_k: usize,
    temperature: f32,
    c2o: Option<&[u32]>,
    out_ids: &mut Vec<u32>,
    out_lps: &mut Vec<f32>,
) {
    let chunks = row_bytes.as_chunks::<2>().0;
    let inv_t = 1.0_f32 / temperature;
    let k = top_k.min(chunks.len());
    let mut row_max = f32::NEG_INFINITY;
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;

    for (idx, &b) in chunks.iter().enumerate() {
        let v = bf16::from_le_bytes(b).to_f32() * inv_t;
        if v > row_max {
            row_max = v;
        }
        if top.len() < k {
            top.push((v, idx as u32));
            if top.len() == k {
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                min_top = top[k - 1].0;
            }
        } else if v > min_top {
            let pos = top.partition_point(|&(x, _)| x >= v);
            if pos < k {
                top.insert(pos, (v, idx as u32));
                top.truncate(k);
                min_top = top[k - 1].0;
            }
        }
    }
    if top.len() < k {
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
    }

    let mut sum_exp = 0.0_f64;
    for &b in chunks {
        let v = bf16::from_le_bytes(b).to_f32() * inv_t;
        sum_exp += f64::from(v - row_max).exp();
    }
    let lse = f64::from(row_max) + sum_exp.max(1e-30).ln();

    for &(v, compact_id) in &top {
        let orig_id = match c2o {
            Some(tbl) => tbl.get(compact_id as usize).copied().unwrap_or(compact_id),
            None => compact_id,
        };
        out_ids.push(orig_id);
        out_lps.push((f64::from(v) - lse).min(0.0) as f32);
    }
    for _ in top.len()..top_k {
        out_ids.push(u32::MAX);
        out_lps.push(-1e9_f32);
    }
}
