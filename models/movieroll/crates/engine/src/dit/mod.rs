//! Streaming 54-layer `MovieRollDiffusionTransformer` (`clade:DES-578` §2–§3).
//!
//! Enforces HieraKV split (`[0, full_history_block_num)` full history vs
//! `[full_history_block_num, depth)` sink-recent) and atomic dual-group KV recomputation.

pub mod block;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod gpu_block;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod gpu_dit;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod gpu_refiner;
pub mod refiner;
pub mod weights;

pub use block::{FeedForwardMlp, MMDoubleStreamBlock, prepare_modulation_vec};
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub use gpu_block::GpuKvChunk;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub use gpu_dit::GpuMovieRollDit;
pub use refiner::{
    ByT5Mapper, FinalLayer, PatchEmbed1x1x1, SingleTokenRefiner, TimestepEmbedder,
    TokenRefinerBlock,
};

/// Polymorphic HieraKV cache backing either CPU [`MovieRollDit`] or GPU `GpuMovieRollDit`.
#[derive(Debug)]
pub enum MovieRollKvState {
    /// Host `f32` KV cache used by the CPU reference engine.
    Cpu(HieraKvCache<KvChunk>),
    /// Device `BF16` KV cache used by `GpuMovieRollDit`.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    Gpu(HieraKvCache<GpuKvChunk>),
}

impl MovieRollKvState {
    /// Returns `true` when the full-history layer group reached `kv_recompute_threshold`.
    #[must_use]
    pub fn should_recompute_on_threshold(&self) -> bool {
        match self {
            Self::Cpu(c) => c.should_recompute_on_threshold(),
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            Self::Gpu(c) => c.should_recompute_on_threshold(),
        }
    }
}

/// Polymorphic DiT execution engine implemented by CPU [`MovieRollDit`] and GPU
/// [`GpuMovieRollDit`].
pub trait MovieRollDitEngine: std::fmt::Debug + Send + Sync {
    /// Architectural hyperparameters.
    fn arch(&self) -> &MovieRollArchConfig;

    /// Total number of `MMDoubleStreamBlock`s (`54` in released checkpoints).
    fn num_blocks(&self) -> usize;

    /// Number of shallow full-history blocks (`6` in released checkpoints).
    fn full_history_block_num(&self) -> usize;

    /// Whether this DiT checkpoint includes the optional ByT5 glyph mapper (`byt5_in`).
    fn has_byt5(&self) -> bool;

    /// Allocates a fresh HieraKV cache matching this engine's storage tier.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on invalid cache geometry.
    fn new_kv_state(&self, recompute_threshold: usize) -> Result<MovieRollKvState>;

    /// Read-only denoising forward over the active rolling window.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on shape, RoPE, or GPU execution error.
    #[allow(clippy::too_many_arguments)]
    fn denoise_window(
        &self,
        window_latents: &[f32],
        window_frames: usize,
        frame_timesteps: &[f32],
        text_cond: &TextCondition<'_>,
        rope_table: &CompactRopeTable,
        kv_state: &MovieRollKvState,
        policy: AttentionPolicy,
        event_transition: bool,
    ) -> Result<Vec<f32>>;

    /// `t = 0` clean-chunk KV encoding pass.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on shape, RoPE, or GPU execution error.
    fn encode_clean_chunk_to_kv(
        &self,
        clean_chunk_latents: &[f32],
        chunk_frames: usize,
        rope_table: &CompactRopeTable,
        kv_state: &mut MovieRollKvState,
    ) -> Result<()>;

    /// `t = 0` atomic dual-group KV recomputation pass (FBCA).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on shape, RoPE, or GPU execution error.
    fn recompute_kv_cache(
        &self,
        selected_chunks: &[(&[f32], usize)],
        rope_table: &CompactRopeTable,
        kv_state: &mut MovieRollKvState,
    ) -> Result<()>;

    /// Releases reusable device scratch buffers between rollouts (default no-op).
    fn clear_scratch(&self) {}
}

use crate::{
    backend::{AttentionPolicy, KvChunk, MovieRollLinear, silu},
    core::{
        config::MovieRollArchConfig,
        error::{MovieRollError, Result},
        kv_cache::HieraKvCache,
        quant::{AdaLnBasis, compute_adaln_basis_svd},
        rope::CompactRopeTable,
    },
};

/// Text conditioning bundle consumed by [`MovieRollDit::denoise_window`].
#[derive(Debug, Clone)]
pub struct TextCondition<'a> {
    /// Primary LLM text hidden states (`[llm_valid_len, text_states_dim]`).
    pub llm_states: &'a [f32],
    /// Number of valid prefix LLM tokens (`>= 1`).
    pub llm_valid_len: usize,
    /// Optional ByT5 glyph hidden states (`[byt5_valid_len, byt5_dim]`).
    pub byt5_states: Option<&'a [f32]>,
    /// Number of valid ByT5 glyph tokens (`0` when no quotes were present).
    pub byt5_valid_len: usize,
}

/// Complete MovieRoll streaming MMDiT backbone.
#[derive(Debug, Clone)]
pub struct MovieRollDit {
    /// Architectural hyperparameters.
    pub arch: MovieRollArchConfig,
    /// Number of shallow blocks keeping full KV history (`6` in released checkpoints).
    pub full_history_block_num: usize,
    /// Optional `AdaLN-128` shared orthonormal projection basis.
    pub adaln_basis: Option<AdaLnBasis>,
    /// Latent patch embedder (`2 * C + 1 -> hidden`).
    pub img_in: PatchEmbed1x1x1,
    /// Global timestep embedder (`256 -> hidden`).
    pub time_in: TimestepEmbedder,
    /// LLM text token refiner (`3584 -> hidden`).
    pub txt_in: SingleTokenRefiner,
    /// Optional ByT5 glyph mapper (`1472 -> hidden`).
    pub byt5_in: Option<ByT5Mapper>,
    /// Condition-type embeddings `[0 = llm, 1 = byt5]` (`[2, hidden]`).
    pub cond_type_emb: [Vec<f32>; 2],
    /// `mm_double_blocks_depth` double-stream blocks (`54` in released checkpoints).
    pub double_blocks: Vec<MMDoubleStreamBlock>,
    /// Final AdaLN velocity head (`hidden -> out_channels`).
    pub final_layer: FinalLayer,
}

impl MovieRollDit {
    /// Builds a deterministic miniature or full-sized synthetic [`MovieRollDit`] with small
    /// bounded weights for end-to-end CPU/GPU testing and numerical invariant verification.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if `arch` is invalid or `full_history_block_num >
    /// depth`.
    pub fn new_synthetic(
        arch: MovieRollArchConfig,
        full_history_block_num: usize,
        quantize_blocks_int8: bool,
    ) -> Result<Self> {
        arch.validate()?;
        if full_history_block_num > arch.mm_double_blocks_depth {
            return Err(MovieRollError::InvalidConfig(
                "full_history_block_num exceeds depth".to_owned(),
            ));
        }
        let h = arch.hidden_size;
        let d = arch.head_dim();
        let mlp_h = h * arch.mlp_width_ratio;
        let freq_dim = 16.min(h);

        let make_lin =
            |out_f: usize, in_f: usize, seed: usize, int8: bool| -> Result<MovieRollLinear> {
                let scale = 0.04 / (in_f as f32).sqrt();
                let w: Vec<f32> = (0..(out_f * in_f))
                    .map(|i| {
                        let v = ((i.wrapping_mul(31).wrapping_add(seed * 17)) % 97) as f32 - 48.0;
                        v * (scale / 48.0)
                    })
                    .collect();
                let lin = MovieRollLinear::new_dense(out_f, in_f, w, Some(vec![0.0; out_f]))?;
                if int8 { lin.into_int8() } else { Ok(lin) }
            };

        let img_in = PatchEmbed1x1x1 {
            in_channels: arch.in_channels,
            proj: make_lin(h, arch.patch_embed_in_channels(), 1, false)?,
        };
        let time_in = TimestepEmbedder {
            frequency_dim: freq_dim,
            mlp_0: make_lin(h, freq_dim, 2, false)?,
            mlp_2: make_lin(h, h, 3, false)?,
        };
        let txt_in = SingleTokenRefiner {
            hidden_size: h,
            input_embedder: make_lin(h, arch.text_states_dim, 4, false)?,
            t_embedder: TimestepEmbedder {
                frequency_dim: freq_dim,
                mlp_0: make_lin(h, freq_dim, 5, false)?,
                mlp_2: make_lin(h, h, 6, false)?,
            },
            c_linear_1: make_lin(h, arch.text_states_dim, 7, false)?,
            c_linear_2: make_lin(h, h, 8, false)?,
            blocks: vec![TokenRefinerBlock {
                hidden_size: h,
                heads_num: arch.heads_num,
                norm1_w: vec![1.0; h],
                norm1_b: vec![0.0; h],
                qkv: make_lin(3 * h, h, 9, false)?,
                proj: make_lin(h, h, 10, false)?,
                norm2_w: vec![1.0; h],
                norm2_b: vec![0.0; h],
                mlp_fc1: make_lin(mlp_h, h, 11, false)?,
                mlp_fc2: make_lin(h, mlp_h, 12, false)?,
                adaln_mod: MovieRollLinear::new_dense(
                    2 * h,
                    h,
                    vec![0.0; 2 * h * h],
                    Some(vec![0.0; 2 * h]),
                )?,
            }],
        };

        let mut double_blocks = Vec::with_capacity(arch.mm_double_blocks_depth);
        for idx in 0..arch.mm_double_blocks_depth {
            let s = 100 + idx * 20;
            double_blocks.push(MMDoubleStreamBlock {
                hidden_size: h,
                heads_num: arch.heads_num,
                head_dim: d,
                img_mod: make_lin(6 * h, h, s, false)?,
                img_attn_qkv: make_lin(3 * h, h, s + 1, quantize_blocks_int8)?,
                img_attn_q_norm: vec![1.0; d],
                img_attn_k_norm: vec![1.0; d],
                img_attn_proj: make_lin(h, h, s + 2, quantize_blocks_int8)?,
                img_mlp: FeedForwardMlp {
                    fc1: make_lin(mlp_h, h, s + 3, quantize_blocks_int8)?,
                    fc2: make_lin(h, mlp_h, s + 4, quantize_blocks_int8)?,
                },
                txt_mod: make_lin(6 * h, h, s + 5, false)?,
                txt_attn_qkv: make_lin(3 * h, h, s + 6, quantize_blocks_int8)?,
                txt_attn_q_norm: vec![1.0; d],
                txt_attn_k_norm: vec![1.0; d],
                txt_attn_proj: make_lin(h, h, s + 7, quantize_blocks_int8)?,
                txt_mlp: FeedForwardMlp {
                    fc1: make_lin(mlp_h, h, s + 8, quantize_blocks_int8)?,
                    fc2: make_lin(h, mlp_h, s + 9, quantize_blocks_int8)?,
                },
            });
        }

        let final_layer = FinalLayer {
            hidden_size: h,
            out_channels: arch.out_channels,
            adaln_mod: make_lin(2 * h, h, 999, false)?,
            linear: make_lin(arch.out_channels, h, 1000, false)?,
        };

        Ok(Self {
            arch,
            full_history_block_num,
            adaln_basis: None,
            img_in,
            time_in,
            txt_in,
            byt5_in: None,
            cond_type_emb: [vec![0.0; h], vec![0.0; h]],
            double_blocks,
            final_layer,
        })
    }

    /// Performs load-time `AdaLN-128` SVD modulation folding (`DES-578` §4) over the canonical
    /// timestep grid `linspace(0, 1000, 1025) ∪ {1000, 800, 600, 400, 200, 150, 0}`, compressing
    /// all `img_mod` and `txt_mod` matrices from `[6*H, H]` to `[6*H, rank]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if already folded or `rank` is out of range.
    pub fn fold_adaln_in_place(&mut self, rank: usize) -> Result<()> {
        if self.adaln_basis.is_some() {
            return Err(MovieRollError::InvalidConfig(
                "AdaLN modulation is already folded".to_owned(),
            ));
        }
        let mut times = Vec::with_capacity(1032);
        for i in 0..=1024 {
            times.push((i as f32) * (1000.0 / 1024.0));
        }
        times.extend_from_slice(&[1000.0, 800.0, 600.0, 400.0, 200.0, 150.0, 0.0]);
        let raw_emb = self.time_in.forward(&times)?;
        let features: Vec<f32> = raw_emb.into_iter().map(silu).collect();
        let basis = compute_adaln_basis_svd(&features, times.len(), self.arch.hidden_size, rank)?;
        for block in &mut self.double_blocks {
            block.fold_adaln(&basis)?;
        }
        self.adaln_basis = Some(basis);
        Ok(())
    }

    fn validate_kv_cache(&self, kv_cache: &HieraKvCache<KvChunk>) -> Result<()> {
        if kv_cache.num_layers() != self.double_blocks.len()
            || kv_cache.full_history_block_num() != self.full_history_block_num
        {
            return Err(MovieRollError::Invariant(format!(
                "HieraKvCache mismatch: cache has ({} layers, {} full), DiT has ({} layers, {} \
                 full)",
                kv_cache.num_layers(),
                kv_cache.full_history_block_num(),
                self.double_blocks.len(),
                self.full_history_block_num
            )));
        }
        Ok(())
    }

    /// **Read-only denoising forward** over the active rolling window (`DenoisePass`).
    ///
    /// Guarantees the KV cache is **never** mutated (borrows `&HieraKvCache<KvChunk>`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on shape or RoPE range mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_window(
        &self,
        window_latents: &[f32],
        window_frames: usize,
        frame_timesteps: &[f32],
        text_cond: &TextCondition<'_>,
        rope_table: &CompactRopeTable,
        kv_cache: &HieraKvCache<KvChunk>,
        policy: AttentionPolicy,
        event_transition: bool,
    ) -> Result<Vec<f32>> {
        self.validate_kv_cache(kv_cache)?;
        if frame_timesteps.len() != window_frames {
            return Err(MovieRollError::Invariant(format!(
                "frame_timesteps len ({}) != window_frames ({window_frames})",
                frame_timesteps.len()
            )));
        }
        let tpf = rope_table.tokens_per_frame();
        let img_tokens = window_frames * tpf;
        let h = self.arch.hidden_size;

        let mut img = self.img_in.forward_latents(window_latents, img_tokens)?;
        let img_vec = self.time_in.forward(frame_timesteps)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, window_frames, h, self.adaln_basis.as_ref())?;

        // Text timestep uses the mean / cleanest window timestep (`t_txt = frame_timesteps[0]`).
        let txt_t = frame_timesteps.first().copied().unwrap_or(0.0);
        let txt_vec = self.time_in.forward(&[txt_t])?;
        let txt_vec_ready = prepare_modulation_vec(&txt_vec, 1, h, self.adaln_basis.as_ref())?;

        // Refine LLM text tokens + optional ByT5 glyph prefix (`reorder_txt_token` invariant).
        let mut llm_refined =
            self.txt_in
                .forward(text_cond.llm_states, text_cond.llm_valid_len, txt_t)?;
        add_cond_type_emb(
            &mut llm_refined,
            &self.cond_type_emb[0],
            text_cond.llm_valid_len,
            h,
        );

        let (mut txt, valid_txt_len) = if let (Some(mapper), Some(b_states)) =
            (&self.byt5_in, text_cond.byt5_states)
            && text_cond.byt5_valid_len > 0
        {
            let mut byt5_mapped = mapper.forward(b_states, text_cond.byt5_valid_len)?;
            add_cond_type_emb(
                &mut byt5_mapped,
                &self.cond_type_emb[1],
                text_cond.byt5_valid_len,
                h,
            );
            let mut combined = Vec::with_capacity(byt5_mapped.len() + llm_refined.len());
            combined.extend_from_slice(&byt5_mapped);
            combined.extend_from_slice(&llm_refined);
            (combined, text_cond.byt5_valid_len + text_cond.llm_valid_len)
        } else {
            (llm_refined, text_cond.llm_valid_len)
        };

        for (layer_idx, block) in self.double_blocks.iter().enumerate() {
            let cache_frames = kv_cache.layer_cached_frames(layer_idx)?;
            let (q_rope, k_rope) =
                rope_table.inference_window_slices(cache_frames, window_frames)?;
            let history = kv_cache.layer_payloads(layer_idx)?;
            let (next_img, next_txt) = block.forward_denoise(
                &img,
                &txt,
                &img_vec_ready,
                &txt_vec_ready,
                img_tokens,
                window_frames,
                valid_txt_len,
                valid_txt_len,
                q_rope,
                k_rope,
                &history,
                policy,
                event_transition,
            )?;
            img = next_img;
            txt = next_txt;
        }

        self.final_layer
            .forward(&img, &img_vec, img_tokens, window_frames)
    }

    /// **Timestep-0 clean-chunk KV encoding path** (`EncodeCleanPass`).
    ///
    /// Appends one clean chunk's pre-RoPE `(K, V)` into every layer of `kv_cache`, with
    /// `SinkRecent` layers automatically trimming back to `{sink}` **before** appending.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on shape or RoPE range mismatch.
    pub fn encode_clean_chunk_to_kv(
        &self,
        clean_chunk_latents: &[f32],
        chunk_frames: usize,
        rope_table: &CompactRopeTable,
        kv_cache: &mut HieraKvCache<KvChunk>,
    ) -> Result<()> {
        self.validate_kv_cache(kv_cache)?;
        let tpf = rope_table.tokens_per_frame();
        let img_tokens = chunk_frames * tpf;
        let h = self.arch.hidden_size;

        let mut img = self
            .img_in
            .forward_latents(clean_chunk_latents, img_tokens)?;
        let zero_ts = vec![0.0_f32; chunk_frames];
        let img_vec = self.time_in.forward(&zero_ts)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, chunk_frames, h, self.adaln_basis.as_ref())?;

        let last_idx = self.double_blocks.len().saturating_sub(1);
        for (layer_idx, block) in self.double_blocks.iter().enumerate() {
            // For SinkRecent layers, pre-write trim happens BEFORE reading history so the newly
            // encoded chunk attends only over `{sink}` + itself (never stale recent chunks).
            let pre_frames = if layer_idx >= self.full_history_block_num {
                let ranges = kv_cache.layer_frame_ranges(layer_idx)?;
                ranges.first().map_or(0, |r| r.num_frames())
            } else {
                kv_cache.layer_cached_frames(layer_idx)?
            };
            let (q_rope, k_rope) = rope_table.inference_window_slices(pre_frames, chunk_frames)?;
            let history_all = kv_cache.layer_payloads(layer_idx)?;
            let visible_history: Vec<&KvChunk> = if layer_idx >= self.full_history_block_num {
                history_all.into_iter().take(1).collect()
            } else {
                history_all
            };

            let (next_img, saved_kv) = block.forward_encode_clean(
                &img,
                &img_vec_ready,
                img_tokens,
                chunk_frames,
                q_rope,
                k_rope,
                &visible_history,
                layer_idx == last_idx,
            )?;
            kv_cache.append_clean_chunk(layer_idx, chunk_frames, saved_kv)?;
            img = next_img;
        }
        Ok(())
    }

    /// **Atomic dual-group FBCA KV recomputation** (`P4`).
    ///
    /// Rebuilds both `[0, full_history_block_num)` (from all kept chunks) and
    /// `[full_history_block_num, depth)` (from `{sink, newest kept chunk}` sliced out of the
    /// hidden states after the full-history blocks) from the **same** forward pass.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `kept_chunks` is empty or shapes mismatch.
    pub fn recompute_kv_cache(
        &self,
        kept_chunks: &[(&[f32], usize)],
        rope_table: &CompactRopeTable,
        kv_cache: &mut HieraKvCache<KvChunk>,
    ) -> Result<()> {
        self.validate_kv_cache(kv_cache)?;
        if kept_chunks.is_empty() {
            return Err(MovieRollError::Invariant(
                "recompute_kv_cache requires at least 1 kept chunk".to_owned(),
            ));
        }
        let tpf = rope_table.tokens_per_frame();
        let h = self.arch.hidden_size;
        let frame_counts: Vec<usize> = kept_chunks.iter().map(|&(_, f)| f).collect();
        let total_frames: usize = frame_counts.iter().sum();
        let total_tokens = total_frames * tpf;

        let mut concat_latents = Vec::with_capacity(total_tokens * self.arch.in_channels);
        for &(lat, _) in kept_chunks {
            concat_latents.extend_from_slice(lat);
        }

        let mut img = self.img_in.forward_latents(&concat_latents, total_tokens)?;
        let zero_ts = vec![0.0_f32; total_frames];
        let img_vec = self.time_in.forward(&zero_ts)?;
        let img_vec_ready =
            prepare_modulation_vec(&img_vec, total_frames, h, self.adaln_basis.as_ref())?;

        let full_rope = rope_table.slice_frames(0, total_frames)?;
        let last_idx = self.double_blocks.len().saturating_sub(1);
        let mut staged_layers: Vec<Vec<(usize, KvChunk)>> =
            Vec::with_capacity(self.double_blocks.len());

        // 1. Rebuild full-history blocks [0, full_history_block_num).
        for layer_idx in 0..self.full_history_block_num {
            let block = self
                .double_blocks
                .get(layer_idx)
                .ok_or_else(|| MovieRollError::Invariant("full-history block OOB".to_owned()))?;
            let (next_img, saved) = block.forward_kv_recompute(
                &img,
                &img_vec_ready,
                &frame_counts,
                tpf,
                full_rope,
                layer_idx == last_idx,
            )?;
            staged_layers.push(frame_counts.iter().copied().zip(saved).collect());
            img = next_img;
        }

        if self.full_history_block_num < self.double_blocks.len() {
            // 2. Slice `{chunk 0 (sink), last kept chunk (recent)}` out of post-full-history hidden
            //    states so sink-recent blocks see the exact same context-noised trajectory.
            let sink_frames = *frame_counts
                .first()
                .ok_or_else(|| MovieRollError::Invariant("missing sink chunk".to_owned()))?;
            let sink_tokens = sink_frames * tpf;
            let (sr_frame_counts, sr_img, sr_vec_ready) = if frame_counts.len() == 1 {
                (vec![sink_frames], img, img_vec_ready)
            } else {
                let recent_frames = *frame_counts
                    .last()
                    .ok_or_else(|| MovieRollError::Invariant("missing recent chunk".to_owned()))?;
                let recent_tokens = recent_frames * tpf;
                let recent_tok_start = total_tokens - recent_tokens;
                let mut sliced_img = Vec::with_capacity((sink_tokens + recent_tokens) * h);
                let sink_slice = img
                    .get(0..sink_tokens * h)
                    .ok_or_else(|| MovieRollError::Invariant("sink hidden OOB".to_owned()))?;
                let recent_slice = img
                    .get(recent_tok_start * h..total_tokens * h)
                    .ok_or_else(|| MovieRollError::Invariant("recent hidden OOB".to_owned()))?;
                sliced_img.extend_from_slice(sink_slice);
                sliced_img.extend_from_slice(recent_slice);

                let vec_dim = self.adaln_basis.as_ref().map_or(h, |b| b.rank);
                let recent_frame_start = total_frames - recent_frames;
                let mut sliced_vec = Vec::with_capacity((sink_frames + recent_frames) * vec_dim);
                let sink_v = img_vec_ready
                    .get(0..sink_frames * vec_dim)
                    .ok_or_else(|| MovieRollError::Invariant("sink vec OOB".to_owned()))?;
                let recent_v = img_vec_ready
                    .get(recent_frame_start * vec_dim..total_frames * vec_dim)
                    .ok_or_else(|| MovieRollError::Invariant("recent vec OOB".to_owned()))?;
                sliced_vec.extend_from_slice(sink_v);
                sliced_vec.extend_from_slice(recent_v);

                (vec![sink_frames, recent_frames], sliced_img, sliced_vec)
            };

            let sr_total_frames: usize = sr_frame_counts.iter().sum();
            let sr_rope = rope_table.slice_frames(0, sr_total_frames)?;
            let mut cur_sr_img = sr_img;
            for layer_idx in self.full_history_block_num..self.double_blocks.len() {
                let block = self
                    .double_blocks
                    .get(layer_idx)
                    .ok_or_else(|| MovieRollError::Invariant("sink-recent block OOB".to_owned()))?;
                let (next_img, saved) = block.forward_kv_recompute(
                    &cur_sr_img,
                    &sr_vec_ready,
                    &sr_frame_counts,
                    tpf,
                    sr_rope,
                    layer_idx == last_idx,
                )?;
                staged_layers.push(sr_frame_counts.iter().copied().zip(saved).collect());
                cur_sr_img = next_img;
            }
        }

        // 3. Commit all layers atomically only after the entire dual-group forward succeeded.
        for (layer_idx, pairs) in staged_layers.into_iter().enumerate() {
            kv_cache.replace_recomputed(layer_idx, pairs)?;
        }
        Ok(())
    }
}

impl MovieRollDitEngine for MovieRollDit {
    fn arch(&self) -> &MovieRollArchConfig {
        &self.arch
    }

    fn num_blocks(&self) -> usize {
        self.double_blocks.len()
    }

    fn full_history_block_num(&self) -> usize {
        self.full_history_block_num
    }

    fn has_byt5(&self) -> bool {
        self.byt5_in.is_some()
    }

    fn new_kv_state(&self, recompute_threshold: usize) -> Result<MovieRollKvState> {
        Ok(MovieRollKvState::Cpu(HieraKvCache::new(
            self.double_blocks.len(),
            self.full_history_block_num,
            recompute_threshold,
        )?))
    }

    fn denoise_window(
        &self,
        window_latents: &[f32],
        window_frames: usize,
        frame_timesteps: &[f32],
        text_cond: &TextCondition<'_>,
        rope_table: &CompactRopeTable,
        kv_state: &MovieRollKvState,
        policy: AttentionPolicy,
        event_transition: bool,
    ) -> Result<Vec<f32>> {
        let MovieRollKvState::Cpu(kv_cache) = kv_state else {
            return Err(MovieRollError::Invariant(
                "CPU MovieRollDit requires MovieRollKvState::Cpu".to_owned(),
            ));
        };
        Self::denoise_window(
            self,
            window_latents,
            window_frames,
            frame_timesteps,
            text_cond,
            rope_table,
            kv_cache,
            policy,
            event_transition,
        )
    }

    fn encode_clean_chunk_to_kv(
        &self,
        clean_chunk_latents: &[f32],
        chunk_frames: usize,
        rope_table: &CompactRopeTable,
        kv_state: &mut MovieRollKvState,
    ) -> Result<()> {
        let MovieRollKvState::Cpu(kv_cache) = kv_state else {
            return Err(MovieRollError::Invariant(
                "CPU MovieRollDit requires MovieRollKvState::Cpu".to_owned(),
            ));
        };
        Self::encode_clean_chunk_to_kv(
            self,
            clean_chunk_latents,
            chunk_frames,
            rope_table,
            kv_cache,
        )
    }

    fn recompute_kv_cache(
        &self,
        selected_chunks: &[(&[f32], usize)],
        rope_table: &CompactRopeTable,
        kv_state: &mut MovieRollKvState,
    ) -> Result<()> {
        let MovieRollKvState::Cpu(kv_cache) = kv_state else {
            return Err(MovieRollError::Invariant(
                "CPU MovieRollDit requires MovieRollKvState::Cpu".to_owned(),
            ));
        };
        Self::recompute_kv_cache(self, selected_chunks, rope_table, kv_cache)
    }
}

pub(crate) fn add_cond_type_emb(tokens: &mut [f32], emb: &[f32], count: usize, hidden: usize) {
    for t in 0..count {
        if let Some(row) = tokens.get_mut(t * hidden..(t + 1) * hidden) {
            for (dst, &e) in row.iter_mut().zip(emb.iter()) {
                *dst += e;
            }
        }
    }
}
