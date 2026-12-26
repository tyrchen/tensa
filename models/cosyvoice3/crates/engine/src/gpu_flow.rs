//! GPU-resident `CausalMaskedDiffWithDiT` (PreLookahead + 22L DiT + single-batch CFG Euler ODE)
//! on `CosyGpuRuntime<B>` (`clade:DES-526`, `clade:REV-64`).
//!
//! Executes the entire 10-step × 22-layer batched `batch = 2` (conditional + unconditional CFG)
//! DiT Euler ODE inside a **single GPU `CommandBatch`** backed by a reusable
//! [`tensa_core::ScratchArena`] with zero inter-block CPU synchronization or BF16↔FP32 host
//! roundtrips.
#![forbid(unsafe_code)]

use std::{
    fmt,
    sync::{Arc, Mutex},
};

use tensa_core::{
    ARENA_ALIGN, Backend, CommandList as _, DeviceBuffer as _, DeviceView as _, Placement,
    ScratchArena,
};
use tensa_ops::{
    AudioInferAdaLnZeroParams, AudioInferBtdBctParams, AudioInferCfgEulerParams,
    AudioInferChunkCausalSdpaParams, AudioInferDitPackParams, AudioInferDitQkvRopeParams,
    AudioInferElemActParams,
};

use crate::{
    config::{CosyVoice3Config, FlowConfig},
    error::{CosyVoice3Error, Result},
    flow::CausalMaskedDiffWithDiT,
    gpu::{CosyGpuRuntime, GpuConv1d, GpuLinear},
    weights::WeightStore,
};

struct GpuDiTBlock<B: Backend> {
    adaln: GpuLinear<B>,  // [6*d, d]
    to_qkv: GpuLinear<B>, // [3*inner, d]
    to_out: GpuLinear<B>, // [d, inner]
    ff0: GpuLinear<B>,    // [d*ff_mult, d]
    ff2: GpuLinear<B>,    // [d, d*ff_mult]
}

/// GPU-resident 22-layer `CausalMaskedDiffWithDiT` flow-matching mel decoder.
pub struct GpuCausalDiT<B: Backend> {
    gpu: Arc<CosyGpuRuntime<B>>,
    cfg: FlowConfig,
    input_embedding: Vec<f32>, // [vocab_size, input_size]
    spk_affine_w: Vec<f32>,    // [output_size, spk_embed_dim]
    spk_affine_b: Vec<f32>,    // [output_size]
    pre_conv1: GpuConv1d<B>,
    pre_conv2: GpuConv1d<B>,
    time_mlp0: GpuLinear<B>,
    time_mlp2: GpuLinear<B>,
    input_proj: GpuLinear<B>,
    conv_pos1: GpuConv1d<B>,
    conv_pos2: GpuConv1d<B>,
    blocks: Vec<GpuDiTBlock<B>>,
    norm_out: GpuLinear<B>,
    proj_out: GpuLinear<B>,
    rand_noise: Vec<f32>,
    rand_noise_frames: usize,
    scratch: Mutex<Option<ScratchArena<B>>>,
}

impl<B: Backend> fmt::Debug for GpuCausalDiT<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuCausalDiT")
            .field("depth", &self.blocks.len())
            .field("dim", &self.cfg.dit.dim)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuCausalDiT<B> {
    /// Uploads `CausalMaskedDiffWithDiT` weights onto GPU VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on missing tensors, shape mismatch, or device upload failure.
    pub fn from_weights(
        gpu: Arc<CosyGpuRuntime<B>>,
        store: &WeightStore,
        root_cfg: &CosyVoice3Config,
    ) -> Result<Self> {
        let cfg = &root_cfg.flow;
        let dit = &cfg.dit;
        let d = dit.dim;
        let inner = dit.heads * dit.dim_head;
        let ff_dim = d * dit.ff_mult;
        let in_cat = dit.mel_dim * 2 + dit.mu_dim + dit.spk_dim;

        let pfx = if store.contains("flow.input_embedding.weight") {
            "flow."
        } else {
            ""
        };
        let input_embedding = get_2d(
            store,
            &format!("{pfx}input_embedding.weight"),
            cfg.vocab_size,
            cfg.input_size,
        )?;
        let spk_affine_w = get_2d(
            store,
            &format!("{pfx}spk_embed_affine_layer.weight"),
            cfg.output_size,
            cfg.spk_embed_dim,
        )?;
        let spk_affine_b = get_1d(
            store,
            &format!("{pfx}spk_embed_affine_layer.bias"),
            cfg.output_size,
        )?;

        let k1 = cfg.pre_lookahead_len + 1;
        let pre_c1_w = store.get_conv1d_oik(
            &format!("{pfx}pre_lookahead_layer.conv1.weight"),
            cfg.pre_lookahead_channels,
            cfg.input_size,
            k1,
        )?;
        let pre_c1_b = get_1d(
            store,
            &format!("{pfx}pre_lookahead_layer.conv1.bias"),
            cfg.pre_lookahead_channels,
        )?;
        let pre_conv1 = GpuConv1d::upload(
            &gpu,
            &pre_c1_w,
            &pre_c1_b,
            cfg.pre_lookahead_channels,
            cfg.input_size,
            k1,
            1,
        )?;
        let pre_c2_w = store.get_conv1d_oik(
            &format!("{pfx}pre_lookahead_layer.conv2.weight"),
            cfg.input_size,
            cfg.pre_lookahead_channels,
            3,
        )?;
        let pre_c2_b = get_1d(
            store,
            &format!("{pfx}pre_lookahead_layer.conv2.bias"),
            cfg.input_size,
        )?;
        let pre_conv2 = GpuConv1d::upload(
            &gpu,
            &pre_c2_w,
            &pre_c2_b,
            cfg.input_size,
            cfg.pre_lookahead_channels,
            3,
            1,
        )?;

        let est = format!("{pfx}decoder.estimator");
        let tm0_p = pick_prefix(
            store,
            &[
                format!("{est}.time_embed.time_mlp.0"),
                format!("{est}.time_embed.time_mlp_0"),
            ],
        );
        let tm2_p = pick_prefix(
            store,
            &[
                format!("{est}.time_embed.time_mlp.2"),
                format!("{est}.time_embed.time_mlp_2"),
            ],
        );
        let time_mlp0 = load_gpu_linear(&gpu, store, &tm0_p, d, 256)?;
        let time_mlp2 = load_gpu_linear(&gpu, store, &tm2_p, d, d)?;
        let input_proj =
            load_gpu_linear(&gpu, store, &format!("{est}.input_embed.proj"), d, in_cat)?;

        let cp_k = dit.conv_pos_kernel_size;
        let cp_g = dit.conv_pos_groups;
        let pos_c1 = if store.contains(&format!("{est}.input_embed.conv_pos_embed.conv1.weight")) {
            format!("{est}.input_embed.conv_pos_embed.conv1")
        } else {
            format!("{est}.input_embed.conv_pos_embed.conv1.0")
        };
        let pos_c2 = if store.contains(&format!("{est}.input_embed.conv_pos_embed.conv2.weight")) {
            format!("{est}.input_embed.conv_pos_embed.conv2")
        } else {
            format!("{est}.input_embed.conv_pos_embed.conv2.0")
        };
        let cp1_w = store.get_conv1d_oik(&format!("{pos_c1}.weight"), d, d / cp_g, cp_k)?;
        let cp1_b = get_1d(store, &format!("{pos_c1}.bias"), d)?;
        let conv_pos1 = GpuConv1d::upload(&gpu, &cp1_w, &cp1_b, d, d, cp_k, cp_g)?;
        let cp2_w = store.get_conv1d_oik(&format!("{pos_c2}.weight"), d, d / cp_g, cp_k)?;
        let cp2_b = get_1d(store, &format!("{pos_c2}.bias"), d)?;
        let conv_pos2 = GpuConv1d::upload(&gpu, &cp2_w, &cp2_b, d, d, cp_k, cp_g)?;

        let mut blocks = Vec::with_capacity(dit.depth);
        for i in 0..dit.depth {
            let b = format!("{est}.transformer_blocks.{i}");
            let adaln = load_gpu_linear(&gpu, store, &format!("{b}.attn_norm.linear"), 6 * d, d)?;
            let q_w = get_2d(store, &format!("{b}.attn.to_q.weight"), inner, d)?;
            let q_b = get_1d(store, &format!("{b}.attn.to_q.bias"), inner)?;
            let k_w = get_2d(store, &format!("{b}.attn.to_k.weight"), inner, d)?;
            let k_b = get_1d(store, &format!("{b}.attn.to_k.bias"), inner)?;
            let v_w = get_2d(store, &format!("{b}.attn.to_v.weight"), inner, d)?;
            let v_b = get_1d(store, &format!("{b}.attn.to_v.bias"), inner)?;
            let mut qkv_w = Vec::with_capacity(3 * inner * d);
            qkv_w.extend_from_slice(&q_w);
            qkv_w.extend_from_slice(&k_w);
            qkv_w.extend_from_slice(&v_w);
            let mut qkv_b = Vec::with_capacity(3 * inner);
            qkv_b.extend_from_slice(&q_b);
            qkv_b.extend_from_slice(&k_b);
            qkv_b.extend_from_slice(&v_b);
            let to_qkv = GpuLinear::upload_dense(&gpu, &qkv_w, 3 * inner, d, Some(&qkv_b))?;
            let out_p = pick_prefix(
                store,
                &[format!("{b}.attn.to_out.0"), format!("{b}.attn.to_out_0")],
            );
            let ff0_p = pick_prefix(store, &[format!("{b}.ff.ff.0.0"), format!("{b}.ff.ff_0_0")]);
            let ff2_p = pick_prefix(store, &[format!("{b}.ff.ff.2"), format!("{b}.ff.ff_2")]);
            let to_out = load_gpu_linear(&gpu, store, &out_p, d, inner)?;
            let ff0 = load_gpu_linear(&gpu, store, &ff0_p, ff_dim, d)?;
            let ff2 = load_gpu_linear(&gpu, store, &ff2_p, d, ff_dim)?;
            blocks.push(GpuDiTBlock {
                adaln,
                to_qkv,
                to_out,
                ff0,
                ff2,
            });
        }

        let norm_out = load_gpu_linear(&gpu, store, &format!("{est}.norm_out.linear"), 2 * d, d)?;
        let proj_out = load_gpu_linear(&gpu, store, &format!("{est}.proj_out"), dit.mel_dim, d)?;

        let (rand_noise, rand_noise_frames) = if store.contains("flow.decoder.rand_noise") {
            let t = store.get_f32("flow.decoder.rand_noise")?;
            let frames = *t.shape.last().unwrap_or(&0);
            (t.data, frames)
        } else {
            let default_frames = 50 * 60;
            (
                deterministic_normal(0, dit.mel_dim * default_frames),
                default_frames,
            )
        };

        Ok(Self {
            gpu,
            cfg: cfg.clone(),
            input_embedding,
            spk_affine_w,
            spk_affine_b,
            pre_conv1,
            pre_conv2,
            time_mlp0,
            time_mlp2,
            input_proj,
            conv_pos1,
            conv_pos2,
            blocks,
            norm_out,
            proj_out,
            rand_noise,
            rand_noise_frames,
            scratch: Mutex::new(None),
        })
    }

    /// Appends all GPU weight buffers owned by this DiT decoder into `out` for `ResidencySet`
    /// wiring.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        self.pre_conv1.collect_buffers(out);
        self.pre_conv2.collect_buffers(out);
        self.time_mlp0.collect_buffers(out);
        self.time_mlp2.collect_buffers(out);
        self.input_proj.collect_buffers(out);
        self.conv_pos1.collect_buffers(out);
        self.conv_pos2.collect_buffers(out);
        for blk in &self.blocks {
            blk.adaln.collect_buffers(out);
            blk.to_qkv.collect_buffers(out);
            blk.to_out.collect_buffers(out);
            blk.ff0.collect_buffers(out);
            blk.ff2.collect_buffers(out);
        }
        self.norm_out.collect_buffers(out);
        self.proj_out.collect_buffers(out);
    }

    /// Runs GPU-accelerated `CausalMaskedDiffWithDiT` returning `[mel_len2, output_size]` mel.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation or GPU dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_mel(
        &self,
        tokens: &[u32],
        prompt_tokens: &[u32],
        prompt_mel: &[f32],
        prompt_mel_frames: usize,
        speaker_emb: &[f32],
        streaming: bool,
        finalize: bool,
    ) -> Result<(Vec<f32>, usize)> {
        if tokens.is_empty() {
            return Err(CosyVoice3Error::validation("tokens", "must not be empty"));
        }
        if speaker_emb.len() != self.cfg.spk_embed_dim {
            return Err(CosyVoice3Error::validation(
                "speaker_emb",
                format!(
                    "expected {} dims, got {}",
                    self.cfg.spk_embed_dim,
                    speaker_emb.len()
                ),
            ));
        }
        if prompt_mel.len() != prompt_mel_frames.saturating_mul(self.cfg.output_size) {
            return Err(CosyVoice3Error::validation(
                "prompt_mel",
                "prompt_mel length mismatch",
            ));
        }

        // 1. L2-normalize speaker embedding & project 192 -> 80
        let norm_sq: f32 = speaker_emb.iter().map(|v| v * v).sum();
        let inv_n = if norm_sq > 1e-12 {
            1.0_f32 / norm_sq.sqrt()
        } else {
            0.0
        };
        let spk_unit: Vec<f32> = speaker_emb.iter().map(|&v| v * inv_n).collect();
        let spks = host_linear(
            &spk_unit,
            &self.spk_affine_w,
            &self.spk_affine_b,
            1,
            self.cfg.spk_embed_dim,
            self.cfg.output_size,
        );

        // 2. Align paired prompt tokens & prompt mel (`1 : token_mel_ratio`).
        let ratio = self.cfg.token_mel_ratio;
        let aligned_prompt_tokens = prompt_tokens.len().min(prompt_mel_frames / ratio);
        let mel_len1 = aligned_prompt_tokens * ratio;

        let mut all_tokens = Vec::with_capacity(aligned_prompt_tokens + tokens.len());
        all_tokens.extend_from_slice(&prompt_tokens[..aligned_prompt_tokens]);
        all_tokens.extend_from_slice(tokens);
        let tok_d = self.cfg.input_size;
        let mut emb = vec![0.0_f32; all_tokens.len() * tok_d];
        for (ti, &tid) in all_tokens.iter().enumerate() {
            let id = (tid as usize).min(self.cfg.vocab_size - 1);
            emb[ti * tok_d..(ti + 1) * tok_d]
                .copy_from_slice(&self.input_embedding[id * tok_d..(id + 1) * tok_d]);
        }

        // 3. PreLookaheadLayer on GPU (`causal_conv1d_step_f32`)
        let look = self.cfg.pre_lookahead_len;
        let h_tok = if finalize || all_tokens.len() <= look {
            self.forward_pre_lookahead_gpu(&emb, all_tokens.len(), &[], 0)?
        } else {
            let main_len = all_tokens.len() - look;
            self.forward_pre_lookahead_gpu(
                &emb[..main_len * tok_d],
                main_len,
                &emb[main_len * tok_d..],
                look,
            )?
        };
        let h_tok_len = h_tok.len() / tok_d;

        // 4. Repeat interleave by `token_mel_ratio` -> [total_mel, mel_dim]
        let total_mel = h_tok_len * ratio;
        let mel_dim = self.cfg.output_size;
        let mut mu = vec![0.0_f32; total_mel * mel_dim];
        for ti in 0..h_tok_len {
            let src = &h_tok[ti * mel_dim..(ti + 1) * mel_dim];
            for r in 0..ratio {
                let dst_t = ti * ratio + r;
                mu[dst_t * mel_dim..(dst_t + 1) * mel_dim].copy_from_slice(src);
            }
        }

        let mel_len1 = mel_len1.min(total_mel);
        let mel_len2 = total_mel.saturating_sub(mel_len1);
        let mut cond = vec![0.0_f32; total_mel * mel_dim];
        cond[..mel_len1 * mel_dim].copy_from_slice(&prompt_mel[..mel_len1 * mel_dim]);

        // 5. Single-CommandBatch fused CFG (`batch = 2`) cosine Euler ODE on GPU
        let x_init = self.slice_noise(total_mel);
        let x_final =
            self.run_ode_single_batch_gpu(&x_init, &cond, &mu, &spks, total_mel, streaming)?;
        Ok((x_final[mel_len1 * mel_dim..].to_vec(), mel_len2))
    }

    fn forward_pre_lookahead_gpu(
        &self,
        inputs_tc: &[f32],
        seq_len: usize,
        context_tc: &[f32],
        ctx_len: usize,
    ) -> Result<Vec<f32>> {
        let cin = self.cfg.input_size;
        let ch = self.cfg.pre_lookahead_channels;
        let x_ct = transpose_tc_to_ct(inputs_tc, seq_len, cin);
        let ctx_ct = transpose_tc_to_ct(context_tc, ctx_len, cin);

        let bx = self.gpu.upload_f32(&x_ct)?;
        let bctx = if ctx_len > 0 {
            Some(self.gpu.upload_f32(&ctx_ct)?)
        } else {
            None
        };
        let bh1 = self.gpu.alloc_device_f32(ch * seq_len)?;
        let bout = self.gpu.alloc_host_f32(cin * seq_len)?;

        let mut batch = self.gpu.backend().begin_batch()?;
        self.pre_conv1.encode_f32(
            &self.gpu,
            &mut batch,
            bx.view(),
            bctx.as_ref().map(|b| (b.view(), ctx_len)),
            bh1.view(),
            seq_len,
            1,
            true,
        )?;
        self.gpu.audio().elem_act_f32(
            &mut batch,
            bh1.view(),
            bh1.view(),
            AudioInferElemActParams {
                count: (ch * seq_len) as u32,
                mode: 2, // LeakyReLU(0.01)
                alpha: 0.01,
                pad: 0,
            },
        )?;
        self.pre_conv2.encode_f32(
            &self.gpu,
            &mut batch,
            bh1.view(),
            None,
            bout.view(),
            seq_len,
            1,
            false,
        )?;
        batch.commit_and_wait()?;

        let out_ct = self.gpu.read_f32(&bout, cin * seq_len)?;
        let mut out_tc = transpose_ct_to_tc(&out_ct, cin, seq_len);
        for (o, &inp) in out_tc.iter_mut().zip(inputs_tc) {
            *o += inp;
        }
        Ok(out_tc)
    }

    /// Executes all cosine Euler ODE steps × 22 DiT blocks inside one GPU `CommandBatch` backed
    /// by a reusable [`ScratchArena`] with zero inter-block CPU synchronization.
    #[allow(clippy::cast_precision_loss)]
    fn run_ode_single_batch_gpu(
        &self,
        x_init: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        seq_len: usize,
        streaming: bool,
    ) -> Result<Vec<f32>> {
        let dit = &self.cfg.dit;
        let d = dit.dim;
        let mel_dim = dit.mel_dim;
        let inner = dit.heads * dit.dim_head;
        let ff_dim = d * dit.ff_mult;
        let in_cat = mel_dim * 2 + dit.mu_dim + dit.spk_dim;
        let rows2 = 2 * seq_len;
        let t_span = CausalMaskedDiffWithDiT::cosine_t_span(self.cfg.cfm.n_timesteps);
        let n_steps = t_span.len().saturating_sub(1);
        if n_steps == 0 {
            return Ok(x_init.to_vec());
        }

        // Precompute all sinusoidal timestep embeddings [n_steps, 256] once on host -> upload BF16.
        let half = 128usize;
        let emb_scale = (10_000.0_f32).ln() / ((half - 1) as f32);
        let mut t_sin_all = vec![0.0_f32; n_steps * 256];
        for (step, &timestep) in t_span.iter().take(n_steps).enumerate() {
            let row = &mut t_sin_all[step * 256..(step + 1) * 256];
            for i in 0..half {
                let freq = (-(i as f32) * emb_scale).exp() * (timestep * 1_000.0);
                row[i] = freq.sin();
                row[i + half] = freq.cos();
            }
        }
        let t_sin_buf = self.gpu.upload_bf16_from_f32(&t_sin_all)?;
        let cond_buf = self.gpu.upload_f32(cond)?;
        let mu_buf = self.gpu.upload_f32(mu)?;
        let spks_buf = self.gpu.upload_f32(spks)?;

        let mut x_mel_buf = self.gpu.alloc_host_f32(seq_len * mel_dim)?;
        x_mel_buf.write_slice(x_init)?;

        // Reserve all intermediate activations from one reusable ScratchArena.
        let need_arena = align_up(rows2 * in_cat * 2)
            + align_up(d * 2)
            + align_up(d * 2)
            + align_up(rows2 * d * 2)
            + align_up(rows2 * d * 4)
            + align_up(rows2 * d * 4) * 2
            + align_up(6 * d * 2)
            + align_up(rows2 * d * 2)
            + align_up(rows2 * 3 * inner * 2)
            + align_up(rows2 * inner * 4) * 4
            + align_up(rows2 * inner * 2)
            + align_up(rows2 * d * 2)
            + align_up(rows2 * ff_dim * 2)
            + align_up(rows2 * mel_dim * 2)
            + ARENA_ALIGN * 16;
        let mut guard = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard
            .as_ref()
            .is_none_or(|a| a.capacity_bytes() < need_arena)
        {
            *guard = Some(ScratchArena::new(
                self.gpu.backend().as_ref(),
                need_arena,
                Placement::Device,
            )?);
        }
        let arena = guard
            .as_mut()
            .ok_or_else(|| CosyVoice3Error::Audio("DiT ScratchArena unavailable".to_owned()))?;
        arena.reset();

        let cat_act = arena.reserve(rows2 * in_cat * 2)?;
        let t_h_act = arena.reserve(d * 2)?;
        let t_emb_act = arena.reserve(d * 2)?;
        let x_act = arena.reserve(rows2 * d * 2)?;
        let x_f32 = arena.reserve(rows2 * d * 4)?;
        let pos_a = arena.reserve(rows2 * d * 4)?;
        let pos_b = arena.reserve(rows2 * d * 4)?;
        let mod6_act = arena.reserve(6 * d * 2)?;
        let norm_act = arena.reserve(rows2 * d * 2)?;
        let qkv_act = arena.reserve(rows2 * 3 * inner * 2)?;
        let q_f32 = arena.reserve(rows2 * inner * 4)?;
        let k_f32 = arena.reserve(rows2 * inner * 4)?;
        let v_f32 = arena.reserve(rows2 * inner * 4)?;
        let sdpa_f32 = arena.reserve(rows2 * inner * 4)?;
        let sdpa_act = arena.reserve(rows2 * inner * 2)?;
        let out_act = arena.reserve(rows2 * d * 2)?;
        let ff_h_act = arena.reserve(rows2 * ff_dim * 2)?;
        let vel_act = arena.reserve(rows2 * mel_dim * 2)?;

        let chunk_size = if streaming { dit.static_chunk_size } else { 0 };
        let scale = 1.0_f32 / (dit.dim_head as f32).sqrt();
        let cfg_rate = self.cfg.cfm.inference_cfg_rate;
        let branch_f32_bytes = d * seq_len * 4;
        let d_bf16_bytes = d * 2;
        let audio = self.gpu.audio();

        let mut batch = self.gpu.backend().begin_batch()?;
        for step in 0..n_steps {
            let dt = t_span[step + 1] - t_span[step];

            // 1. Pack `[x_mel, cond, mu, spks]` (batch 0) and `[x_mel, 0, 0, 0]` (batch 1)
            audio.dit_pack_input_act(
                &mut batch,
                x_mel_buf.view(),
                cond_buf.view(),
                mu_buf.view(),
                spks_buf.view(),
                arena.view(cat_act)?,
                AudioInferDitPackParams {
                    seq_len: seq_len as u32,
                    mel_dim: mel_dim as u32,
                    mu_dim: dit.mu_dim as u32,
                    spk_dim: dit.spk_dim as u32,
                },
            )?;

            // 2. Timestep MLP -> SiLU on GPU
            let t_sin_step = t_sin_buf.slice(step * 256 * 2, 256 * 2)?;
            self.time_mlp0.encode_bf16(
                &self.gpu,
                &mut batch,
                t_sin_step,
                arena.view(t_h_act)?,
                1,
                false,
                false,
            )?;
            audio.silu_act(&mut batch, arena.view(t_h_act)?, d as u32)?;
            self.time_mlp2.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(t_h_act)?,
                arena.view(t_emb_act)?,
                1,
                false,
                false,
            )?;
            audio.silu_act(&mut batch, arena.view(t_emb_act)?, d as u32)?;

            // 3. `input_proj` + causal `ConvPosEmbed` (`conv1 -> Mish -> conv2 -> Mish + residual`)
            self.input_proj.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(cat_act)?,
                arena.view(x_act)?,
                rows2,
                false,
                false,
            )?;
            audio.btd_act_to_f32_bct(
                &mut batch,
                arena.view(x_act)?,
                arena.view(x_f32)?,
                arena.view(pos_a)?,
                AudioInferBtdBctParams {
                    batch: 2,
                    seq_len: seq_len as u32,
                    channels: d as u32,
                    pad: 0,
                },
            )?;
            let pos_a_view = arena.view(pos_a)?;
            let pos_b_view = arena.view(pos_b)?;
            for b_idx in 0..2 {
                let off = b_idx * branch_f32_bytes;
                let pa = pos_a_view.subslice(off, branch_f32_bytes)?;
                let pb = pos_b_view.subslice(off, branch_f32_bytes)?;
                self.conv_pos1
                    .encode_f32(&self.gpu, &mut batch, pa, None, pb, seq_len, 1, false)?;
                audio.elem_act_f32(
                    &mut batch,
                    pb,
                    pb,
                    AudioInferElemActParams {
                        count: (d * seq_len) as u32,
                        mode: 1, // Mish
                        alpha: 0.0,
                        pad: 0,
                    },
                )?;
                self.conv_pos2
                    .encode_f32(&self.gpu, &mut batch, pb, None, pa, seq_len, 1, false)?;
                audio.elem_act_f32(
                    &mut batch,
                    pa,
                    pa,
                    AudioInferElemActParams {
                        count: (d * seq_len) as u32,
                        mode: 1, // Mish
                        alpha: 0.0,
                        pad: 0,
                    },
                )?;
            }
            audio.bct_add_to_btd_f32(
                &mut batch,
                arena.view(pos_a)?,
                arena.view(x_f32)?,
                AudioInferBtdBctParams {
                    batch: 2,
                    seq_len: seq_len as u32,
                    channels: d as u32,
                    pad: 0,
                },
            )?;

            // 4. All 22 DiT blocks on GPU with zero host synchronization
            let mod6_view = arena.view(mod6_act)?;
            let shift_msa = mod6_view.subslice(0, d_bf16_bytes)?;
            let scale_msa = mod6_view.subslice(d_bf16_bytes, d_bf16_bytes)?;
            let gate_msa = mod6_view.subslice(2 * d_bf16_bytes, d_bf16_bytes)?;
            let shift_mlp = mod6_view.subslice(3 * d_bf16_bytes, d_bf16_bytes)?;
            let scale_mlp = mod6_view.subslice(4 * d_bf16_bytes, d_bf16_bytes)?;
            let gate_mlp = mod6_view.subslice(5 * d_bf16_bytes, d_bf16_bytes)?;

            for blk in &self.blocks {
                blk.adaln.encode_bf16(
                    &self.gpu,
                    &mut batch,
                    arena.view(t_emb_act)?,
                    mod6_view,
                    1,
                    false,
                    false,
                )?;
                audio.adaln_mod_f32_to_act(
                    &mut batch,
                    arena.view(x_f32)?,
                    scale_msa,
                    shift_msa,
                    arena.view(norm_act)?,
                    AudioInferAdaLnZeroParams {
                        rows: rows2 as u32,
                        dim: d as u32,
                        eps: 1e-6,
                        mode: 0,
                    },
                )?;
                blk.to_qkv.encode_bf16(
                    &self.gpu,
                    &mut batch,
                    arena.view(norm_act)?,
                    arena.view(qkv_act)?,
                    rows2,
                    false,
                    false,
                )?;
                let qkv_params = AudioInferDitQkvRopeParams {
                    batch: 2,
                    seq_len: seq_len as u32,
                    n_heads: dit.heads as u32,
                    head_dim: dit.dim_head as u32,
                    rope_theta: 10_000.0,
                    pad: 0,
                };
                audio.dit_qkv_rope_act_to_f32(
                    &mut batch,
                    arena.view(qkv_act)?,
                    arena.view(q_f32)?,
                    arena.view(k_f32)?,
                    arena.view(v_f32)?,
                    qkv_params,
                )?;
                audio.chunk_causal_sdpa_f32(
                    &mut batch,
                    arena.view(q_f32)?,
                    arena.view(k_f32)?,
                    arena.view(v_f32)?,
                    arena.view(sdpa_f32)?,
                    AudioInferChunkCausalSdpaParams {
                        batch: 2,
                        seq_len: seq_len as u32,
                        n_heads: dit.heads as u32,
                        head_dim: dit.dim_head as u32,
                        chunk_size: chunk_size as u32,
                        num_left_chunks: dit.num_decoding_left_chunks,
                        scale,
                        pad: 0,
                    },
                )?;
                audio.bhtd_to_btd_f32_to_act(
                    &mut batch,
                    arena.view(sdpa_f32)?,
                    arena.view(sdpa_act)?,
                    qkv_params,
                )?;
                blk.to_out.encode_bf16(
                    &self.gpu,
                    &mut batch,
                    arena.view(sdpa_act)?,
                    arena.view(out_act)?,
                    rows2,
                    false,
                    false,
                )?;
                audio.adaln_gate_act_to_f32(
                    &mut batch,
                    arena.view(out_act)?,
                    gate_msa,
                    arena.view(x_f32)?,
                    arena.view(x_f32)?,
                    AudioInferAdaLnZeroParams {
                        rows: rows2 as u32,
                        dim: d as u32,
                        eps: 1e-6,
                        mode: 1,
                    },
                )?;
                audio.adaln_mod_f32_to_act(
                    &mut batch,
                    arena.view(x_f32)?,
                    scale_mlp,
                    shift_mlp,
                    arena.view(norm_act)?,
                    AudioInferAdaLnZeroParams {
                        rows: rows2 as u32,
                        dim: d as u32,
                        eps: 1e-6,
                        mode: 0,
                    },
                )?;
                blk.ff0.encode_bf16(
                    &self.gpu,
                    &mut batch,
                    arena.view(norm_act)?,
                    arena.view(ff_h_act)?,
                    rows2,
                    true,
                    false,
                )?;
                blk.ff2.encode_bf16(
                    &self.gpu,
                    &mut batch,
                    arena.view(ff_h_act)?,
                    arena.view(out_act)?,
                    rows2,
                    false,
                    false,
                )?;
                audio.adaln_gate_act_to_f32(
                    &mut batch,
                    arena.view(out_act)?,
                    gate_mlp,
                    arena.view(x_f32)?,
                    arena.view(x_f32)?,
                    AudioInferAdaLnZeroParams {
                        rows: rows2 as u32,
                        dim: d as u32,
                        eps: 1e-6,
                        mode: 1,
                    },
                )?;
            }

            // 5. Final AdaLNZero + `proj_out` + CFG Euler velocity update
            let mod2_view = mod6_view.subslice(0, 2 * d_bf16_bytes)?;
            self.norm_out.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(t_emb_act)?,
                mod2_view,
                1,
                false,
                false,
            )?;
            let scale_out = mod6_view.subslice(0, d_bf16_bytes)?;
            let shift_out = mod6_view.subslice(d_bf16_bytes, d_bf16_bytes)?;
            audio.adaln_mod_f32_to_act(
                &mut batch,
                arena.view(x_f32)?,
                scale_out,
                shift_out,
                arena.view(norm_act)?,
                AudioInferAdaLnZeroParams {
                    rows: rows2 as u32,
                    dim: d as u32,
                    eps: 1e-6,
                    mode: 0,
                },
            )?;
            self.proj_out.encode_bf16(
                &self.gpu,
                &mut batch,
                arena.view(norm_act)?,
                arena.view(vel_act)?,
                rows2,
                false,
                false,
            )?;
            audio.cfg_euler_step_act(
                &mut batch,
                arena.view(vel_act)?,
                x_mel_buf.view(),
                AudioInferCfgEulerParams {
                    n: (seq_len * mel_dim) as u32,
                    dt,
                    cfg_rate,
                    pad: 0,
                },
            )?;
        }

        batch.commit_and_wait()?;
        self.gpu.read_f32(&x_mel_buf, seq_len * mel_dim)
    }

    fn slice_noise(&self, seq_len: usize) -> Vec<f32> {
        let mel_dim = self.cfg.dit.mel_dim;
        if seq_len <= self.rand_noise_frames {
            let mut out = vec![0.0_f32; seq_len * mel_dim];
            for t in 0..seq_len {
                for c in 0..mel_dim {
                    out[t * mel_dim + c] = self.rand_noise[c * self.rand_noise_frames + t];
                }
            }
            out
        } else {
            let full = deterministic_normal(0, mel_dim * seq_len);
            let mut out = vec![0.0_f32; seq_len * mel_dim];
            for t in 0..seq_len {
                for c in 0..mel_dim {
                    out[t * mel_dim + c] = full[c * seq_len + t];
                }
            }
            out
        }
    }
}

const fn align_up(bytes: usize) -> usize {
    let mask = ARENA_ALIGN - 1;
    let clamped = if bytes < 16 { 16 } else { bytes };
    clamped.saturating_add(mask) & !mask
}

fn transpose_tc_to_ct(src: &[f32], t_len: usize, c_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; c_len * t_len];
    for t in 0..t_len {
        for c in 0..c_len {
            out[c * t_len + t] = src[t * c_len + c];
        }
    }
    out
}

fn transpose_ct_to_tc(src: &[f32], c_len: usize, t_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; t_len * c_len];
    for t in 0..t_len {
        for c in 0..c_len {
            out[t * c_len + c] = src[c * t_len + t];
        }
    }
    out
}

fn host_linear(x: &[f32], w: &[f32], b: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let dst = &mut out[r * n..(r + 1) * n];
        for o in 0..n {
            let mut acc = b[o];
            let wr = &w[o * k..(o + 1) * k];
            for (&xv, &wv) in xr.iter().zip(wr) {
                acc = xv.mul_add(wv, acc);
            }
            dst[o] = acc;
        }
    }
    out
}

fn pick_prefix(store: &WeightStore, candidates: &[String]) -> String {
    for c in candidates {
        if store.contains(&format!("{c}.weight")) {
            return c.clone();
        }
    }
    candidates[0].clone()
}

fn load_gpu_linear<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    out_features: usize,
    in_features: usize,
) -> Result<GpuLinear<B>> {
    let w = get_2d(
        store,
        &format!("{prefix}.weight"),
        out_features,
        in_features,
    )?;
    let b = get_1d(store, &format!("{prefix}.bias"), out_features)?;
    GpuLinear::upload_dense(gpu, &w, out_features, in_features, Some(&b))
}

fn get_1d(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [len] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{len}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

fn get_2d(store: &WeightStore, key: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [rows, cols] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{rows}, {cols}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

fn deterministic_normal(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let y = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        #[allow(clippy::cast_precision_loss)]
        let u = ((y >> 40) as f32 + 1.0) / ((1u32 << 24) as f32 + 2.0);
        u
    };
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u1 = next_u().max(1e-7);
        let u2 = next_u();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = 2.0_f32 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < count {
            out.push(r * theta.sin());
        }
    }
    out
}
