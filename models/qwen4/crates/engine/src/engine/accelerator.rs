//! Strongly-typed external prefill accelerator extension contract for [`Qwen4Model`]
//! (`clade:DES-566`, `clade:PLAN-135` Stage 5).
//!
//! External crates (for example an out-of-tree Apple Neural Engine or specialized co-processor
//! crate) implement [`PrefillAcceleratorFactory`] and [`PrefillAccelerator`] against the
//! controlled [`Qwen4PrefillContext`] facade without accessing private fields of [`Qwen4Model`],
//! without `Any::downcast_ref`, and without forking `tensa-qwen4`.

use std::{fmt::Debug, path::Path, sync::atomic::AtomicBool, thread::JoinHandle};

use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, EmbedParams, GdnParams, MoeParams, PleGateParams,
    PleHashParams, Qwen4Kernels,
};

use crate::engine::{
    cache::{GdnStateDtype, LayerCache, ModelCache, Scratch},
    config::Qwen4Config,
    error::{EngineError, Result},
    model::{
        Mixer, MoeRoutedWeights, PleTableRef, Qwen4Model, ResidentPleBuffers,
        encode_qsa_core_from_in_proj,
    },
    vocab::ModelLoadOptions,
};

/// Background handle returning a lazily loaded [`PrefillAccelerator`] so accelerator setup
/// (e.g., co-processor weight compilation or program loading) overlaps with GPU weight loading.
pub type PendingPrefillAccelerator<B> = JoinHandle<Result<Box<dyn PrefillAccelerator<B>>>>;

/// Factory that spawns out-of-tree prefill accelerator initialization alongside
/// [`Qwen4Model::from_dir_on_with_accelerator`].
pub trait PrefillAcceleratorFactory<B: Backend>: Send + Sync + Debug {
    /// Human-readable accelerator identifier surfaced in logs and `runtime_metadata`.
    fn name(&self) -> &str;

    /// Spawns asynchronous initialization on a background thread while the main thread loads GPU
    /// weights. Failures or panics are caught by [`Qwen4Model`] and fall back cleanly to pure GPU
    /// prefill.
    fn spawn_load(
        &self,
        model_dir: &Path,
        config: &Qwen4Config,
        opts: &ModelLoadOptions,
    ) -> PendingPrefillAccelerator<B>;
}

/// Owned host-prefetched Layer-1 disk PLE window produced by
/// [`Qwen4PrefillContext::prefetch_disk_ple_window`], allowing an external accelerator to overlap
/// NVMe PLE reads with co-processor compute.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PrefetchedPleWindow {
    /// Layer index owning the disk PLE table.
    pub layer_idx: usize,
    /// Dequantized BF16 embedding rows `[tokens * num_heads * head_dim]`.
    pub embeddings_bf16: Vec<u16>,
    /// Rolling n-gram tail after the last token in the prefetched window.
    pub new_tail: Vec<i32>,
    /// Number of BF16 elements per token (`num_heads * head_dim`).
    pub elems_per_token: usize,
}

/// Default cooperative solo prefill window budget (in 512-token chunks = 2,048 tokens) used when
/// no external [`PrefillAccelerator`] overrides
/// [`PrefillAccelerator::preferred_solo_window_chunks`].
pub(crate) const DEFAULT_SOLO_PREFILL_WINDOW_CHUNKS: usize = 4;

/// External prefill accelerator attached to a loaded [`Qwen4Model`].
pub trait PrefillAccelerator<B: Backend>: Send + Sync + Debug {
    /// Human-readable accelerator identifier surfaced in logs and `runtime_metadata`.
    fn name(&self) -> &str;

    /// Minimum number of full 512-token chunks required to activate this accelerator window.
    ///
    /// Accelerators that overlap two 512-token chunks across heterogeneous devices return `2`.
    fn min_window_chunks(&self) -> usize {
        1
    }

    /// Preferred cooperative prefill window budget (in 512-token chunks) when executing solo
    /// prefill without concurrent peer sessions.
    ///
    /// Defaults to `4` (`2,048` tokens). Heterogeneous accelerators that unlock deeper zero-bubble
    /// cross-layer pipelines on larger windows (e.g., `4 × S=1024 = 8` chunks = `4,096` tokens)
    /// can override this while still yielding at `1`-chunk granularity whenever concurrent
    /// sessions arrive.
    fn preferred_solo_window_chunks(&self) -> usize {
        DEFAULT_SOLO_PREFILL_WINDOW_CHUNKS
    }

    /// Validates compatibility against the fully loaded [`Qwen4Model`] (e.g., layer layout,
    /// routed MoE weight format, or hidden dimensions). Returning `Err` causes [`Qwen4Model`] to
    /// log a warning and fall back to standard GPU prefill.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the loaded model is incompatible with this accelerator.
    fn validate_model(&self, ctx: &Qwen4PrefillContext<'_, B>) -> Result<()> {
        let _ = ctx;
        Ok(())
    }

    /// Optional custom startup GPU residency page-in hook invoked during model load when
    /// `ModelLoadOptions::startup_page_in` is active.
    ///
    /// Returning `Ok(true)` indicates the accelerator completed startup page-in; returning
    /// `Ok(false)` (the default) lets [`Qwen4Model`] run its built-in generic page-in.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors.
    fn warmup_page_in(&self, ctx: &Qwen4PrefillContext<'_, B>) -> Result<bool> {
        let _ = ctx;
        Ok(false)
    }

    /// Accelerates a contiguous window of `token_ids` (guaranteed non-empty multiple of `512`
    /// tokens, bounded by the caller's cooperative chunk budget) and advances `cache` (including
    /// `cache.processed_tokens` and, when `prefill_h_buf` / `prev_chunk_last_h` are supplied,
    /// the MTP cache + rolling `prev_chunk_last_h`).
    ///
    /// Implementations MUST:
    /// - Return the number of consumed tokens, which MUST be a multiple of `512` and `<=
    ///   token_ids.len()`.
    /// - Return `Ok(0)` to decline the window cleanly and let the caller fall back to GPU prefill.
    /// - Check `cancel.load(Ordering::Relaxed)` at chunk boundaries and stop cooperatively.
    ///
    /// # Errors
    ///
    /// Propagates GPU or accelerator runtime errors.
    #[allow(clippy::too_many_arguments)]
    fn prefill_window(
        &self,
        ctx: &Qwen4PrefillContext<'_, B>,
        token_ids: &[i32],
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        ids_buf: &mut B::Buffer,
        prefill_h_buf: Option<&B::Buffer>,
        prev_chunk_last_h: Option<&B::Buffer>,
        had_prev_chunk_h: &mut bool,
        cancel: &AtomicBool,
    ) -> Result<usize>;
}

/// Controlled, read-only facade over [`Qwen4Model`] providing geometry inspection and safe GPU
/// sub-layer encoding primitives for [`PrefillAccelerator`] implementations without exposing
/// private weight internals.
pub struct Qwen4PrefillContext<'a, B: Backend> {
    model: &'a Qwen4Model<B>,
}

impl<B: Backend> Debug for Qwen4PrefillContext<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4PrefillContext")
            .field("layers", &self.model.layer_count())
            .field("has_mtp", &self.model.mtp.is_some())
            .finish_non_exhaustive()
    }
}

impl<'a, B: Backend> Qwen4PrefillContext<'a, B> {
    pub(crate) const fn new(model: &'a Qwen4Model<B>) -> Self {
        Self { model }
    }

    /// Underlying GPU backend context (`MetalContext` or `CudaContext`).
    #[must_use]
    pub fn backend(&self) -> &'a B {
        self.model.ctx.as_ref()
    }

    /// Compiled Qwen4 kernel pipeline bundle.
    #[must_use]
    pub fn kernels(&self) -> &'a Qwen4Kernels<B> {
        &self.model.pipes
    }

    /// Parsed model configuration.
    #[must_use]
    pub fn config(&self) -> &'a Qwen4Config {
        &self.model.config
    }

    /// Total number of decoder layers (`40` on Qwen4-35B-A3B).
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.model.layer_count()
    }

    /// Returns `true` if `layer_idx` uses QSA attention (otherwise Gated DeltaNet).
    #[must_use]
    pub fn is_qsa_layer(&self, layer_idx: usize) -> bool {
        self.model
            .layer_ref(layer_idx)
            .is_some_and(|l| matches!(l.mixer, Mixer::Qsa(_)))
    }

    /// Output projection dimension of layer `layer_idx`'s mixer `in_proj`.
    #[must_use]
    pub fn layer_in_proj_out_dim(&self, layer_idx: usize) -> Option<u32> {
        self.model.layer_ref(layer_idx).map(|l| match &l.mixer {
            Mixer::Gdn(gdn) => gdn.in_proj.out_dim(),
            Mixer::Qsa(qsa) => qsa.in_proj.out_dim(),
        })
    }

    /// Returns `true` when runtime features incompatible with external prefill offload (e.g.
    /// hot-mounted LoRA or paged expert slab cache) are active on the model.
    #[must_use]
    pub fn has_runtime_blocker(&self) -> bool {
        self.model.has_accelerator_runtime_blocker()
    }

    /// Returns `true` if every layer's routed MoE weights are stored in raw 4-bit grouped format.
    #[must_use]
    pub fn all_raw_routed_moe(&self) -> bool {
        self.model.all_raw_routed_moe()
    }

    /// Returns `true` if an embedded Lightning MTP draft head is loaded.
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.model.mtp.is_some()
    }

    /// Primary EOS token ID used for PLE n-gram boundary resets.
    #[must_use]
    pub fn eos_token_id(&self) -> i32 {
        self.model.eos_token_id()
    }

    /// Active Gated DeltaNet recurrent state storage precision.
    #[must_use]
    pub fn gdn_state_dtype(&self) -> GdnStateDtype {
        self.model.gdn_state_dtype()
    }

    /// Indices of decoder layers carrying a Per-Layer Embedding (PLE) module.
    #[must_use]
    pub fn ple_layer_indices(&self) -> Vec<usize> {
        self.model.ple_layer_indices()
    }

    /// Returns `true` if `layer_idx` has a PLE module backed by an on-disk `DiskPleTable`.
    #[must_use]
    pub fn has_disk_ple_at(&self, layer_idx: usize) -> bool {
        self.model
            .layer_ref(layer_idx)
            .and_then(|l| l.ple.as_ref())
            .is_some_and(|ple| matches!(ple.table.active_ref(), PleTableRef::Disk(_)))
    }

    /// Visits every GPU weight buffer belonging to raw routed MoE experts and router gates across
    /// all layers (for custom startup GPU page-in hooks).
    pub fn for_each_routed_weight_buffer(&self, mut f: impl FnMut(&B::Buffer)) {
        self.model.for_each_routed_weight_buffer(&mut f);
    }

    /// Encodes the token embedding tile (`embed_tokens`) for `s` tokens into `out_h`
    /// (`[s, hc_count, hidden_size]` BF16).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors.
    pub fn encode_embed_chunk(
        &self,
        batch: &mut B::Batch,
        ids_view: B::View<'_>,
        out_h: B::View<'_>,
        s: u32,
    ) -> Result<()> {
        let tc = &self.model.config.text_config;
        self.model.pipes.embedding_tile(
            batch,
            ids_view,
            self.model.embed.w_q.view(),
            self.model.embed.scales.view(),
            self.model.embed.biases.view(),
            out_h,
            EmbedParams {
                s,
                d: tc.hidden_size,
                hc: tc.hc_count,
                bits: self.model.embed.bits,
                g: self.model.embed.group_size,
            },
        )?;
        Ok(())
    }

    /// Synchronously prefetches on-disk PLE n-gram rows on CPU for `token_ids` at `layer_idx`.
    ///
    /// Returns `Ok(None)` if `layer_idx` has no active on-disk PLE table.
    ///
    /// # Errors
    ///
    /// Propagates disk I/O or invalid-layer errors.
    pub fn prefetch_disk_ple_window(
        &self,
        layer_idx: usize,
        cache: &ModelCache<B>,
        token_ids: &[i32],
    ) -> Result<Option<PrefetchedPleWindow>> {
        let Some(ple) = self.model.layer_ref(layer_idx).and_then(|l| l.ple.as_ref()) else {
            return Ok(None);
        };
        let PleTableRef::Disk(disk) = ple.table.active_ref() else {
            return Ok(None);
        };
        let LayerCache::DeltaNet {
            ple_ngram_tail: Some(ple_nt),
            ple_active,
            ..
        } = &cache.layers[layer_idx]
        else {
            return Err(EngineError::InvalidInput(format!(
                "layer {layer_idx} missing PLE cache state"
            )));
        };
        let prev_tail = disk.read_tail_host(&ple_nt[*ple_active])?;
        let (embeddings_bf16, new_tail) =
            disk.prefetch_window_host(&prev_tail, token_ids, i64::from(self.model.eos_token_id()))?;
        let elems_per_token = (ple.num_heads as usize).saturating_mul(ple.head_dim as usize);
        Ok(Some(PrefetchedPleWindow {
            layer_idx,
            embeddings_bf16,
            new_tail,
            elems_per_token,
        }))
    }

    /// Encodes the full PLE lookup, key/value projections, and gated conv update for `layer_idx`
    /// over `s` tokens into `h_view` (updating the PLE rolling cache state in-place).
    ///
    /// When `prefetched_slice` is `Some((chunk_bf16, new_tail))` and `layer_idx` uses on-disk PLE,
    /// uploads the pre-fetched BF16 rows without repeating disk reads.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding or invalid-state errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ple_chunk(
        &self,
        batch: &mut B::Batch,
        layer_idx: usize,
        ids_view: B::View<'_>,
        h_view: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        prefetched_slice: Option<(&[u16], &[i32])>,
    ) -> Result<()> {
        let ple = self
            .model
            .layer_ref(layer_idx)
            .and_then(|l| l.ple.as_ref())
            .ok_or_else(|| {
                EngineError::InvalidInput(format!("layer {layer_idx} does not have a PLE module"))
            })?;
        let LayerCache::DeltaNet {
            ple_conv_state: Some(ple_cs),
            ple_ngram_tail: Some(ple_nt),
            ple_active,
            ..
        } = cache.layers.get_mut(layer_idx).ok_or_else(|| {
            EngineError::InvalidInput(format!("layer {layer_idx} out of cache bounds"))
        })?
        else {
            return Err(EngineError::InvalidInput(format!(
                "layer {layer_idx} missing PLE cache state"
            )));
        };

        let tc = &self.model.config.text_config;
        let cur_p = *ple_active;
        let nxt_p = 1 - cur_p;
        let a = &scratch.arena;
        let ple_emb_v = a.view(scratch.ple_emb)?;
        let ple_key_v = a.view(scratch.ple_key)?;
        let ple_val_v = a.view(scratch.ple_val)?;
        let ple_gated_v = a.view(scratch.ple_gated)?;
        let ple_cin_v = a.view(scratch.ple_conv_in)?;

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
                    eos_token_id: i64::from(self.model.eos_token_id()),
                    weight_scale: 1.0,
                    _pad1: 0,
                };
                self.model.pipes.ple_hash_lookup(
                    batch,
                    ple_nt[cur_p].view(),
                    ids_view,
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
            PleTableRef::Disk(disk) => {
                let [p0, p1] = ple_nt;
                let (nt_cur, nt_nxt) = if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                if let Some((chunk_bf16, new_tail)) = prefetched_slice {
                    disk.encode_upload_prefetched_chunk(
                        self.model.ctx.as_ref(),
                        batch,
                        &self.model.pipes,
                        nt_nxt,
                        chunk_bf16,
                        new_tail,
                        ple_emb_v,
                    )?;
                } else {
                    disk.encode_lookup_solo(
                        self.model.ctx.as_ref(),
                        batch,
                        &self.model.pipes,
                        nt_cur,
                        nt_nxt,
                        ids_view,
                        s,
                        i64::from(self.model.eos_token_id()),
                        ple_emb_v,
                        false,
                    )?;
                }
            }
        }
        batch.barrier()?;
        self.model
            .pipes
            .qmv_or_qmm(batch, ple_emb_v, ple.key_proj.as_view(), ple_key_v, s)?;
        self.model
            .pipes
            .qmv_or_qmm(batch, ple_emb_v, ple.value_proj.as_view(), ple_val_v, s)?;
        batch.barrier()?;
        let ple_gate_p = PleGateParams {
            s,
            hc: tc.hc_count,
            d: tc.hidden_size,
            conv_k: tc.ple_conv_kernel_size,
            dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
            eps: tc.rms_norm_eps,
        };
        self.model.pipes.ple_gate_and_conv(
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
        batch.barrier()?;
        Ok(())
    }

    /// Encodes the stateful mixer core for `layer_idx` reading pre-computed `in_proj` activations
    /// from `scratch.in_proj_all` and writing gated mixer outputs to `scratch.attn_gated` (skipping
    /// both `in_proj` and `out_proj` / `o_proj`, which the external accelerator computes).
    ///
    /// Terminates with a compute barrier on both GDN and QSA branches so callers may read
    /// `scratch.attn_gated` immediately in the same command batch.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding or cache-type mismatch errors.
    pub fn encode_mixer_core(
        &self,
        batch: &mut B::Batch,
        layer_idx: usize,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
    ) -> Result<()> {
        let layer = self.model.layer_ref(layer_idx).ok_or_else(|| {
            EngineError::InvalidInput(format!("layer {layer_idx} out of model bounds"))
        })?;
        let lcache = cache.layers.get_mut(layer_idx).ok_or_else(|| {
            EngineError::InvalidInput(format!("layer {layer_idx} out of cache bounds"))
        })?;
        let tc = &self.model.config.text_config;
        let a = &scratch.arena;
        let in_proj_v = a.view(scratch.in_proj_all)?;
        let attn_gated_v = a.view(scratch.attn_gated)?;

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
                let q_v = a.view(scratch.q_buf)?;
                let k_v = a.view(scratch.k_buf)?;
                let v_v = a.view(scratch.v_buf)?;
                let g_v = a.view(scratch.g_buf)?;
                let beta_v = a.view(scratch.beta_buf)?;
                let gdn_y_v = a.view(scratch.gdn_y)?;
                let cur_c = *conv_active;
                let nxt_c = 1 - cur_c;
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
                if self.model.gdn_state_dtype().is_compact() {
                    self.model.pipes.gdn_pre_gbeta(
                        batch,
                        in_proj_v,
                        conv_state[cur_c].view(),
                        conv_state[nxt_c].view(),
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
                    batch.barrier()?;
                    self.model.pipes.gdn_step_only_typed(
                        batch,
                        q_v,
                        k_v,
                        v_v,
                        g_v,
                        beta_v,
                        recurrent_state.view(),
                        gdn_y_v,
                        recurrent_state.view(),
                        gdn_p,
                        self.model.gdn_state_dtype().storage_mode(),
                    )?;
                    batch.barrier()?;
                    self.model.pipes.gdn_norm_gated(
                        batch,
                        gdn_y_v,
                        in_proj_v,
                        gdn.norm_w.view(),
                        attn_gated_v,
                        gdn_p,
                    )?;
                } else {
                    self.model.pipes.gdn_core(
                        batch,
                        in_proj_v,
                        conv_state[cur_c].view(),
                        conv_state[nxt_c].view(),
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
                        gdn_p,
                    )?;
                }
                *conv_active = nxt_c;
                batch.barrier()?;
                Ok(())
            }
            (Mixer::Qsa(qsa), qcache) => {
                encode_qsa_core_from_in_proj(
                    batch,
                    &self.model.pipes,
                    tc,
                    qsa,
                    qcache,
                    scratch,
                    s,
                )?;
                batch.barrier()?;
                Ok(())
            }
            _ => Err(EngineError::InvalidInput(format!(
                "layer {layer_idx} mixer/cache type mismatch"
            ))),
        }
    }

    /// Encodes routed-only grouped 4-bit MoE (router + top-k + grouped gate/up/SwiGLU + down
    /// accumulate) reading `scratch.mixed_in` and writing routed outputs into `out_routed`
    /// (`[s, hidden_size]` BF16) while leaving shared-expert computation to the accelerator.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `layer_idx` does not use raw 4-bit routed MoE
    /// weights, or propagates GPU encoding errors.
    pub fn encode_routed_moe(
        &self,
        batch: &mut B::Batch,
        layer_idx: usize,
        s: u32,
        scratch: &Scratch<B>,
        out_routed: B::View<'_>,
    ) -> Result<()> {
        let layer = self.model.layer_ref(layer_idx).ok_or_else(|| {
            EngineError::InvalidInput(format!("layer {layer_idx} out of model bounds"))
        })?;
        let MoeRoutedWeights::Raw {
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
        else {
            return Err(EngineError::InvalidInput(format!(
                "layer {layer_idx} routed MoE weights are not raw 4-bit"
            )));
        };

        let tc = &self.model.config.text_config;
        let a = &scratch.arena;
        let mixed_v = a.view(scratch.mixed_in)?;
        let moe_logits_v = a.view(scratch.moe_logits)?;
        let moe_idx_v = a.view(scratch.moe_top_idx)?;
        let moe_w_v = a.view(scratch.moe_top_w)?;
        let moe_inter_v = a.view(scratch.moe_inter)?;
        let expert_offsets_v = a.view(scratch.moe_expert_offsets)?;
        let sorted_slots_v = a.view(scratch.moe_sorted_slots)?;
        let moe_p = MoeParams {
            s,
            d: tc.hidden_size,
            i: tc.moe_intermediate_size,
            e: tc.num_experts,
            top_k: tc.num_experts_per_tok,
            g: 64,
        };

        if self.model.pipes.can_fuse_moe_router_topk(moe_p) {
            self.model.pipes.moe_router_topk(
                batch,
                mixed_v,
                layer.mlp.gate_w.view(),
                moe_logits_v,
                moe_idx_v,
                moe_w_v,
                moe_p,
            )?;
        } else {
            self.model.pipes.moe_router_mv(
                batch,
                mixed_v,
                layer.mlp.gate_w.view(),
                moe_logits_v,
                moe_p,
            )?;
            batch.barrier()?;
            self.model
                .pipes
                .moe_topk8(batch, moe_logits_v, moe_idx_v, moe_w_v, moe_p)?;
        }
        batch.barrier()?;
        self.model.pipes.moe_grouped_routed_4b(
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
            expert_offsets_v,
            sorted_slots_v,
            moe_inter_v,
            out_routed,
            moe_p,
        )?;
        Ok(())
    }

    /// Encodes the 1-layer Lightning MTP cache priming step for a completed `s`-token hidden
    /// chunk `h_chunk` (`[s, hc_count, hidden_size]` BF16) and updates `prev_chunk_last_h` /
    /// `had_prev_chunk_h`.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mtp_prime_chunk(
        &self,
        batch: &mut B::Batch,
        ids_buf: &B::Buffer,
        h_chunk: B::View<'_>,
        s: u32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        prev_chunk_last_h: &B::Buffer,
        had_prev_chunk_h: &mut bool,
    ) -> Result<()> {
        let (Some(mtp), Some(mtp_c)) = (self.model.mtp.as_ref(), cache.mtp_layer.as_mut()) else {
            return Ok(());
        };
        let tc = &self.model.config.text_config;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        if *had_prev_chunk_h {
            let first_id_v = ids_buf.slice(0, 4)?;
            mtp.encode_step_nvme(
                self.model.ctx.as_ref(),
                batch,
                &self.model.pipes,
                tc,
                &self.model.embed,
                prev_chunk_last_h.view(),
                first_id_v,
                1,
                mtp_c,
                scratch,
                &mut cache.host_tok_idx_buf,
                &mut cache.q4_accum_buf,
                None,
                None,
            )?;
        }
        if s > 1 {
            let h_prefix_elems = ((s - 1) as usize).saturating_mul(hc_d as usize);
            let ids_shift = ids_buf.slice(4, ((s - 1) as usize).saturating_mul(4))?;
            // Callers pass `h_chunk` backed by `prefill_h_buf` whose prefix `[0..s-1]` is valid.
            let _ = h_prefix_elems;
            mtp.encode_step_nvme(
                self.model.ctx.as_ref(),
                batch,
                &self.model.pipes,
                tc,
                &self.model.embed,
                h_chunk,
                ids_shift,
                s - 1,
                mtp_c,
                scratch,
                &mut cache.host_tok_idx_buf,
                &mut cache.q4_accum_buf,
                None,
                None,
            )?;
        }
        self.model.pipes.copy_bf16_slice(
            batch,
            h_chunk,
            prev_chunk_last_h.view(),
            (s - 1).saturating_mul(hc_d),
            0,
            hc_d,
        )?;
        *had_prev_chunk_h = true;
        Ok(())
    }
}

/// Checks whether a [`ModelCache`] satisfies all safety invariants required before handing a
/// prefill window to an external [`PrefillAccelerator`].
pub(crate) fn cache_allows_prefill_accelerator<B: Backend>(
    cache: &ModelCache<B>,
    prefill_chunk: usize,
) -> bool {
    if prefill_chunk != 512 || cache.rope_delta != 0 {
        return false;
    }
    !cache.layers.iter().any(|lc| {
        matches!(
            lc,
            LayerCache::QsaFrozenQ8 { .. }
                | LayerCache::QsaPagedQ4 {
                    cold_store: Some(_),
                    ..
                }
        )
    })
}

/// Validates and joins a background [`PendingPrefillAccelerator`], catching both loader errors and
/// thread panics so host model loading never fails because of an optional external accelerator.
pub(crate) fn finalize_pending_accelerator<B: Backend>(
    name: &str,
    pending: PendingPrefillAccelerator<B>,
    validate: impl FnOnce(&dyn PrefillAccelerator<B>) -> Result<()>,
) -> Option<Box<dyn PrefillAccelerator<B>>> {
    let joined = match pending.join() {
        Ok(res) => res,
        Err(_) => {
            tracing::warn!(
                accelerator = name,
                "prefill accelerator loader panicked; falling back to pure GPU prefill"
            );
            return None;
        }
    };
    let accel = match joined {
        Ok(accel) => accel,
        Err(err) => {
            tracing::warn!(
                accelerator = name,
                error = %err,
                "prefill accelerator failed to load; falling back to pure GPU prefill"
            );
            return None;
        }
    };
    if let Err(err) = validate(accel.as_ref()) {
        tracing::warn!(
            accelerator = accel.name(),
            error = %err,
            "prefill accelerator rejected loaded model; falling back to pure GPU prefill"
        );
        return None;
    }
    tracing::info!(
        accelerator = accel.name(),
        min_window_chunks = accel.min_window_chunks(),
        preferred_solo_window_chunks = accel.preferred_solo_window_chunks().max(1),
        "attached external Qwen4 prefill accelerator"
    );
    Some(accel)
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::engine::DefaultBackend;

    #[derive(Debug)]
    struct MockAccelerator {
        name: &'static str,
        min_chunks: usize,
        solo_chunks: Option<usize>,
        reject_validate: bool,
        calls: Arc<AtomicUsize>,
    }

    impl PrefillAccelerator<DefaultBackend> for MockAccelerator {
        fn name(&self) -> &str {
            self.name
        }

        fn min_window_chunks(&self) -> usize {
            self.min_chunks
        }

        fn preferred_solo_window_chunks(&self) -> usize {
            self.solo_chunks
                .unwrap_or(DEFAULT_SOLO_PREFILL_WINDOW_CHUNKS)
        }

        fn validate_model(&self, _ctx: &Qwen4PrefillContext<'_, DefaultBackend>) -> Result<()> {
            if self.reject_validate {
                Err(EngineError::InvalidConfig("incompatible mock model".into()))
            } else {
                Ok(())
            }
        }

        fn prefill_window(
            &self,
            _ctx: &Qwen4PrefillContext<'_, DefaultBackend>,
            token_ids: &[i32],
            cache: &mut ModelCache<DefaultBackend>,
            _scratch: &Scratch<DefaultBackend>,
            _ids_buf: &mut <DefaultBackend as Backend>::Buffer,
            _prefill_h_buf: Option<&<DefaultBackend as Backend>::Buffer>,
            _prev_chunk_last_h: Option<&<DefaultBackend as Backend>::Buffer>,
            _had_prev_chunk_h: &mut bool,
            cancel: &AtomicBool,
        ) -> Result<usize> {
            let mut consumed = 0usize;
            for chunk in token_ids.as_chunks::<512>().0 {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                self.calls.fetch_add(1, Ordering::Relaxed);
                consumed += chunk.len();
                cache.processed_tokens = cache
                    .processed_tokens
                    .saturating_add(u32::try_from(chunk.len()).unwrap_or(0));
            }
            Ok(consumed)
        }
    }

    #[test]
    fn test_should_fallback_cleanly_when_accelerator_loader_errors_or_panics() {
        let err_handle: PendingPrefillAccelerator<DefaultBackend> =
            std::thread::spawn(|| Err(EngineError::InvalidConfig("boom".into())));
        assert!(finalize_pending_accelerator("mock-err", err_handle, |_| Ok(())).is_none());

        let panic_handle: PendingPrefillAccelerator<DefaultBackend> =
            std::thread::spawn(|| panic!("simulated SPI panic"));
        assert!(finalize_pending_accelerator("mock-panic", panic_handle, |_| Ok(())).is_none());

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let reject_handle: PendingPrefillAccelerator<DefaultBackend> =
            std::thread::spawn(move || {
                Ok(Box::new(MockAccelerator {
                    name: "mock-reject",
                    min_chunks: 2,
                    solo_chunks: None,
                    reject_validate: true,
                    calls: calls_c,
                })
                    as Box<dyn PrefillAccelerator<DefaultBackend>>)
            });
        assert!(
            finalize_pending_accelerator("mock-reject", reject_handle, |_| {
                Err(EngineError::InvalidConfig("rejected".into()))
            })
            .is_none()
        );

        let ok_handle: PendingPrefillAccelerator<DefaultBackend> = std::thread::spawn(move || {
            Ok(Box::new(MockAccelerator {
                name: "mock-ok",
                min_chunks: 2,
                solo_chunks: Some(8),
                reject_validate: false,
                calls,
            })
                as Box<dyn PrefillAccelerator<DefaultBackend>>)
        });
        let attached = finalize_pending_accelerator("mock-ok", ok_handle, |_| Ok(()));
        assert_eq!(
            attached.as_deref().map(PrefillAccelerator::name),
            Some("mock-ok")
        );
        assert_eq!(
            attached
                .as_deref()
                .map(PrefillAccelerator::min_window_chunks),
            Some(2)
        );
        assert_eq!(
            attached
                .as_deref()
                .map(PrefillAccelerator::preferred_solo_window_chunks),
            Some(8)
        );
    }

    #[test]
    fn test_should_enforce_cache_guards_for_prefill_accelerator() {
        let mut cache = ModelCache::<DefaultBackend>::empty_for_tests();
        assert!(cache_allows_prefill_accelerator(&cache, 512));
        assert!(!cache_allows_prefill_accelerator(&cache, 256));

        cache.rope_delta = 12;
        assert!(!cache_allows_prefill_accelerator(&cache, 512));
    }

    #[test]
    fn test_should_default_preferred_solo_window_chunks_to_four() {
        #[derive(Debug)]
        struct DefaultOnlyAccel;

        impl PrefillAccelerator<DefaultBackend> for DefaultOnlyAccel {
            fn name(&self) -> &str {
                "default-only"
            }

            fn prefill_window(
                &self,
                _ctx: &Qwen4PrefillContext<'_, DefaultBackend>,
                _token_ids: &[i32],
                _cache: &mut ModelCache<DefaultBackend>,
                _scratch: &Scratch<DefaultBackend>,
                _ids_buf: &mut <DefaultBackend as Backend>::Buffer,
                _prefill_h_buf: Option<&<DefaultBackend as Backend>::Buffer>,
                _prev_chunk_last_h: Option<&<DefaultBackend as Backend>::Buffer>,
                _had_prev_chunk_h: &mut bool,
                _cancel: &AtomicBool,
            ) -> Result<usize> {
                Ok(0)
            }
        }

        let accel = DefaultOnlyAccel;
        assert_eq!(accel.min_window_chunks(), 1);
        assert_eq!(accel.preferred_solo_window_chunks(), 4);
    }
}
