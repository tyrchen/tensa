use super::prelude::*;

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

pub(super) fn ple_progressive_from_env() -> bool {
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
