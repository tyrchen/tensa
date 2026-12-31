use std::{
    path::Path,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};

use tensa_qwen4_backend::{
    Backend, BatchOptions, CommandList, DFlashNormParams, DFlashRopeParams, DeviceBuffer,
    Placement, Qwen4Kernels, SafetensorsRepo,
};

use super::{
    DFLASH2_MAX_BLOCK, DFLASH2_SPARSE_M, DFLASH2_TOPK_TILES, DFlash2Config, DFlash2DepthModel,
    DFlash2Session, DFlash2Stats, DFlash2WeightFormat,
    config::{CodebookStorage, DFlash2KvRing, DFlash2Layer, DiskCodebook, DraftLinear},
    quant::{build_draft_linear, f32_to_bf16_bits, quantize_codebook_sym_i8},
};
use crate::engine::{
    config::TextConfig,
    error::{EngineError, Result},
};

/// Shared, immutable DFlash2 draft model loaded on GPU backend `B`.
#[derive(Debug)]
pub struct DFlash2Model<B: Backend> {
    pub(super) config: DFlash2Config,
    pub(super) format: DFlash2WeightFormat,
    pub(super) repo: SafetensorsRepo,
    pub(super) fc: DraftLinear<B>,
    pub(super) hidden_norm: B::Buffer,
    pub(super) final_norm: B::Buffer,
    pub(super) selector_proj: DraftLinear<B>,
    pub(super) layers: Vec<DFlash2Layer<B>>,
    pub(super) pred_cb: CodebookStorage<B>,
    pub(super) succ_cb: CodebookStorage<B>,
    pub(super) mask_embedding: Vec<f32>,
    pub(super) mask_embedding_bf16: Vec<u16>,
    pub(super) use_selector: bool,
    pub(super) use_tree: bool,
    pub(super) use_stoch_tree: bool,
    pub(super) use_ring8: bool,
    pub(super) vocab_subset: bool,
    pub(super) throughput_sizing: bool,
    pub(super) weight_bytes: usize,
    pub(super) calls: AtomicUsize,
    pub(super) ingest_tokens: AtomicUsize,
    pub(super) drafted_tokens: AtomicUsize,
    pub(super) total_us: AtomicU64,
    pub(super) _residency: Option<B::Residency>,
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

    pub(super) fn encode_ctx_ingest_slice(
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
    pub(super) fn ingest_pending_up_to(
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
}
