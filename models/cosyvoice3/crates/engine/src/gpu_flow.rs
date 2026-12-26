//! GPU-resident `CausalMaskedDiffWithDiT` (PreLookahead + 22L DiT + batched CFG Euler ODE) on
//! `CosyGpuRuntime<B>` (`clade:DES-526`, `clade:REV-64` Phase 6).
//!
//! Executes batched `batch = 2` (conditional + unconditional CFG) DiT blocks using:
//! - `SharedAudioInferOps::gemm_tiled` (BF16 hardware-tiled GEMM with fused bias/GELU)
//! - `SharedAudioInferOps::adaln_zero_f32` (broadcast over both CFG branches in one dispatch)
//! - `SharedAudioInferOps::chunk_causal_sdpa_f32` (`[2, H, T, D]` bidirectional or chunk-causal)
//! - `SharedAudioInferOps::causal_conv1d_step_f32` (`PreLookaheadLayer` & `ConvPosEmbed`)
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, CommandList as _, DeviceBuffer as _};
use tensa_ops::{AudioInferAdaLnZeroParams, AudioInferChunkCausalSdpaParams};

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
        })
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

        // 5. Batched CFG (`batch = 2`) cosine Euler ODE on GPU
        let mut x = self.slice_noise(total_mel);
        let t_span = CausalMaskedDiffWithDiT::cosine_t_span(self.cfg.cfm.n_timesteps);
        let zero_mu = vec![0.0_f32; total_mel * mel_dim];
        let zero_cond = vec![0.0_f32; total_mel * mel_dim];
        let zero_spks = vec![0.0_f32; mel_dim];
        let cfg_rate = self.cfg.cfm.inference_cfg_rate;

        for step in 0..t_span.len().saturating_sub(1) {
            let t = t_span[step];
            let dt = t_span[step + 1] - t;
            let (v_cond, v_uncond) = self.forward_dit_cfg_pair_gpu(
                &x, &cond, &mu, &spks, &zero_cond, &zero_mu, &zero_spks, t, total_mel, streaming,
            )?;
            for i in 0..x.len() {
                let vel = (1.0 + cfg_rate) * v_cond[i] - cfg_rate * v_uncond[i];
                x[i] += dt * vel;
            }
        }

        Ok((x[mel_len1 * mel_dim..].to_vec(), mel_len2))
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
        let bh1 = self.gpu.alloc_host_f32(ch * seq_len)?;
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
        batch.commit_and_wait()?;

        let mut h1 = self.gpu.read_f32(&bh1, ch * seq_len)?;
        for v in &mut h1 {
            if *v < 0.0 {
                *v *= 0.01;
            }
        }
        let bh1_act = self.gpu.upload_f32(&h1)?;
        let bout = self.gpu.alloc_host_f32(cin * seq_len)?;
        let mut batch2 = self.gpu.backend().begin_batch()?;
        self.pre_conv2.encode_f32(
            &self.gpu,
            &mut batch2,
            bh1_act.view(),
            None,
            bout.view(),
            seq_len,
            1,
            false,
        )?;
        batch2.commit_and_wait()?;
        let out_ct = self.gpu.read_f32(&bout, cin * seq_len)?;
        let mut out_tc = transpose_ct_to_tc(&out_ct, cin, seq_len);
        for (o, &inp) in out_tc.iter_mut().zip(inputs_tc) {
            *o += inp;
        }
        Ok(out_tc)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dit_cfg_pair_gpu(
        &self,
        x_in: &[f32],
        cond_c: &[f32],
        mu_c: &[f32],
        spks_c: &[f32],
        cond_u: &[f32],
        mu_u: &[f32],
        spks_u: &[f32],
        timestep: f32,
        seq_len: usize,
        streaming: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let dit = &self.cfg.dit;
        let d = dit.dim;
        let mel_dim = dit.mel_dim;
        let inner = dit.heads * dit.dim_head;
        let ff_dim = d * dit.ff_mult;
        let in_cat = mel_dim * 2 + dit.mu_dim + dit.spk_dim;
        let rows2 = 2 * seq_len;

        // 1. Timestep sinusoidal embedding -> MLP on GPU (shared across cond & uncond)
        let mut t_sin = vec![0.0_f32; 256];
        let half = 128usize;
        let emb_scale = (10_000.0_f32).ln() / ((half - 1) as f32);
        for i in 0..half {
            let freq = (-(i as f32) * emb_scale).exp() * (timestep * 1_000.0);
            t_sin[i] = freq.sin();
            t_sin[i + half] = freq.cos();
        }
        let mut t_h = self.time_mlp0.forward_f32(&self.gpu, &t_sin, 1)?;
        for v in &mut t_h {
            *v = *v / (1.0 + (-*v).exp());
        }
        let t_emb = self.time_mlp2.forward_f32(&self.gpu, &t_h, 1)?;
        let t_silu: Vec<f32> = t_emb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();

        // 2. Pack [cond, uncond] input concat `[2 * seq_len, in_cat]` -> GPU `input_proj`
        let mut cat = vec![0.0_f32; rows2 * in_cat];
        for (b_idx, (cond, mu, spks)) in [(cond_c, mu_c, spks_c), (cond_u, mu_u, spks_u)]
            .into_iter()
            .enumerate()
        {
            for t in 0..seq_len {
                let row =
                    &mut cat[(b_idx * seq_len + t) * in_cat..(b_idx * seq_len + t + 1) * in_cat];
                row[0..mel_dim].copy_from_slice(&x_in[t * mel_dim..(t + 1) * mel_dim]);
                row[mel_dim..2 * mel_dim].copy_from_slice(&cond[t * mel_dim..(t + 1) * mel_dim]);
                row[2 * mel_dim..2 * mel_dim + dit.mu_dim]
                    .copy_from_slice(&mu[t * dit.mu_dim..(t + 1) * dit.mu_dim]);
                row[2 * mel_dim + dit.mu_dim..].copy_from_slice(spks);
            }
        }
        let mut x = self.input_proj.forward_f32(&self.gpu, &cat, rows2)?;

        // 3. CausalConvPositionEmbedding (causal left-pad grouped conv + Mish) per branch on GPU
        for b_idx in 0..2 {
            let slice = &mut x[b_idx * seq_len * d..(b_idx + 1) * seq_len * d];
            let pos_delta = self.forward_conv_pos_causal_gpu(slice, seq_len)?;
            for (dst, &delta) in slice.iter_mut().zip(&pos_delta) {
                *dst += delta;
            }
        }

        // 4. 22 DiT blocks on GPU (batched `batch = 2`)
        let chunk_size = if streaming { dit.static_chunk_size } else { 0 };
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0_f32 / (dit.dim_head as f32).sqrt();

        let x_f32_buf = self.gpu.upload_f32(&x)?;
        let norm_f32_buf = self.gpu.alloc_host_f32(rows2 * d)?;
        let qkv_bf16_buf = self.gpu.alloc_host_bf16(rows2 * 3 * inner)?;
        let sdpa_out_buf = self.gpu.alloc_host_f32(rows2 * inner)?;
        let out_bf16_buf = self.gpu.alloc_host_bf16(rows2 * d)?;
        let ff_h_bf16_buf = self.gpu.alloc_device_bf16(rows2 * ff_dim)?;

        for blk in &self.blocks {
            let mod6 = blk.adaln.forward_f32(&self.gpu, &t_silu, 1)?;
            let b_shift_msa = self.gpu.upload_f32(&mod6[0..d])?;
            let b_scale_msa = self.gpu.upload_f32(&mod6[d..2 * d])?;
            let b_gate_msa = self.gpu.upload_f32(&mod6[2 * d..3 * d])?;
            let b_shift_mlp = self.gpu.upload_f32(&mod6[3 * d..4 * d])?;
            let b_scale_mlp = self.gpu.upload_f32(&mod6[4 * d..5 * d])?;
            let b_gate_mlp = self.gpu.upload_f32(&mod6[5 * d..6 * d])?;

            // AdaLN(mode=0) on GPU -> BF16 QKV projection on GPU
            let mut b1 = self.gpu.backend().begin_batch()?;
            self.gpu.audio().adaln_zero_f32(
                &mut b1,
                x_f32_buf.view(),
                b_scale_msa.view(),
                b_shift_msa.view(),
                norm_f32_buf.view(),
                AudioInferAdaLnZeroParams {
                    rows: rows2 as u32,
                    dim: d as u32,
                    eps: 1e-6,
                    mode: 0,
                },
            )?;
            b1.commit_and_wait()?;
            let norm_host = self.gpu.read_f32(&norm_f32_buf, rows2 * d)?;
            let norm_bf16 = self.gpu.upload_bf16_from_f32(&norm_host)?;

            let mut b2 = self.gpu.backend().begin_batch()?;
            blk.to_qkv.encode_bf16(
                &self.gpu,
                &mut b2,
                norm_bf16.view(),
                qkv_bf16_buf.view(),
                rows2,
                false,
                false,
            )?;
            b2.commit_and_wait()?;
            let qkv = self
                .gpu
                .read_bf16_as_f32(&qkv_bf16_buf, rows2 * 3 * inner)?;

            // Unpack `[2, T, 3*H*D]` -> `[2, H, T, D]` with interleaved RoPE for GPU SDPA
            let mut q_bhtd = vec![0.0_f32; rows2 * inner];
            let mut k_bhtd = vec![0.0_f32; rows2 * inner];
            let mut v_bhtd = vec![0.0_f32; rows2 * inner];
            unpack_qkv_and_rope(
                &qkv,
                &mut q_bhtd,
                &mut k_bhtd,
                &mut v_bhtd,
                seq_len,
                dit.heads,
                dit.dim_head,
            );
            let bq = self.gpu.upload_f32(&q_bhtd)?;
            let bk = self.gpu.upload_f32(&k_bhtd)?;
            let bv = self.gpu.upload_f32(&v_bhtd)?;

            let mut b3 = self.gpu.backend().begin_batch()?;
            self.gpu.audio().chunk_causal_sdpa_f32(
                &mut b3,
                bq.view(),
                bk.view(),
                bv.view(),
                sdpa_out_buf.view(),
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
            b3.commit_and_wait()?;
            let sdpa_bhtd = self.gpu.read_f32(&sdpa_out_buf, rows2 * inner)?;
            let sdpa_btd = transpose_bhtd_to_btd(&sdpa_bhtd, 2, dit.heads, seq_len, dit.dim_head);
            let sdpa_bf16 = self.gpu.upload_bf16_from_f32(&sdpa_btd)?;

            // `to_out` on GPU -> gated residual `adaln_zero(mode=1)` + MLP `adaln_zero(mode=0)`
            let mut b4 = self.gpu.backend().begin_batch()?;
            blk.to_out.encode_bf16(
                &self.gpu,
                &mut b4,
                sdpa_bf16.view(),
                out_bf16_buf.view(),
                rows2,
                false,
                false,
            )?;
            b4.commit_and_wait()?;
            let attn_out_f32 = self.gpu.read_bf16_as_f32(&out_bf16_buf, rows2 * d)?;
            let attn_out_buf = self.gpu.upload_f32(&attn_out_f32)?;

            let mut b5 = self.gpu.backend().begin_batch()?;
            self.gpu.audio().adaln_zero_f32(
                &mut b5,
                attn_out_buf.view(),
                b_gate_msa.view(),
                x_f32_buf.view(),
                x_f32_buf.view(),
                AudioInferAdaLnZeroParams {
                    rows: rows2 as u32,
                    dim: d as u32,
                    eps: 1e-6,
                    mode: 1,
                },
            )?;
            self.gpu.audio().adaln_zero_f32(
                &mut b5,
                x_f32_buf.view(),
                b_scale_mlp.view(),
                b_shift_mlp.view(),
                norm_f32_buf.view(),
                AudioInferAdaLnZeroParams {
                    rows: rows2 as u32,
                    dim: d as u32,
                    eps: 1e-6,
                    mode: 0,
                },
            )?;
            b5.commit_and_wait()?;
            let ff_norm_host = self.gpu.read_f32(&norm_f32_buf, rows2 * d)?;
            let ff_norm_bf16 = self.gpu.upload_bf16_from_f32(&ff_norm_host)?;

            // MLP `ff0` (with fused GELU) -> `ff2` on GPU -> gated residual `adaln_zero(mode=1)`
            let mut b6 = self.gpu.backend().begin_batch()?;
            blk.ff0.encode_bf16(
                &self.gpu,
                &mut b6,
                ff_norm_bf16.view(),
                ff_h_bf16_buf.view(),
                rows2,
                true,
                false,
            )?;
            blk.ff2.encode_bf16(
                &self.gpu,
                &mut b6,
                ff_h_bf16_buf.view(),
                out_bf16_buf.view(),
                rows2,
                false,
                false,
            )?;
            b6.commit_and_wait()?;
            let ff_out_f32 = self.gpu.read_bf16_as_f32(&out_bf16_buf, rows2 * d)?;
            let ff_out_buf = self.gpu.upload_f32(&ff_out_f32)?;

            let mut b7 = self.gpu.backend().begin_batch()?;
            self.gpu.audio().adaln_zero_f32(
                &mut b7,
                ff_out_buf.view(),
                b_gate_mlp.view(),
                x_f32_buf.view(),
                x_f32_buf.view(),
                AudioInferAdaLnZeroParams {
                    rows: rows2 as u32,
                    dim: d as u32,
                    eps: 1e-6,
                    mode: 1,
                },
            )?;
            b7.commit_and_wait()?;
        }

        // 5. Final AdaLNZero + `proj_out` on GPU
        let mod2 = self.norm_out.forward_f32(&self.gpu, &t_silu, 1)?;
        let b_scale_out = self.gpu.upload_f32(&mod2[0..d])?;
        let b_shift_out = self.gpu.upload_f32(&mod2[d..2 * d])?;
        let mut bf = self.gpu.backend().begin_batch()?;
        self.gpu.audio().adaln_zero_f32(
            &mut bf,
            x_f32_buf.view(),
            b_scale_out.view(),
            b_shift_out.view(),
            norm_f32_buf.view(),
            AudioInferAdaLnZeroParams {
                rows: rows2 as u32,
                dim: d as u32,
                eps: 1e-6,
                mode: 0,
            },
        )?;
        bf.commit_and_wait()?;
        let final_norm = self.gpu.read_f32(&norm_f32_buf, rows2 * d)?;
        let vel_all = self.proj_out.forward_f32(&self.gpu, &final_norm, rows2)?;
        let split = seq_len * mel_dim;
        Ok((vel_all[..split].to_vec(), vel_all[split..].to_vec()))
    }

    fn forward_conv_pos_causal_gpu(&self, x_tc: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let d = self.cfg.dit.dim;
        let x_ct = transpose_tc_to_ct(x_tc, seq_len, d);
        let bx = self.gpu.upload_f32(&x_ct)?;
        let bh1 = self.gpu.alloc_host_f32(d * seq_len)?;
        let mut b1 = self.gpu.backend().begin_batch()?;
        self.conv_pos1.encode_f32(
            &self.gpu,
            &mut b1,
            bx.view(),
            None,
            bh1.view(),
            seq_len,
            1,
            false,
        )?;
        b1.commit_and_wait()?;
        let mut h1 = self.gpu.read_f32(&bh1, d * seq_len)?;
        for v in &mut h1 {
            let sp = if *v > 20.0 {
                *v
            } else {
                (1.0_f32 + v.exp()).ln()
            };
            *v *= sp.tanh();
        }
        let bx2 = self.gpu.upload_f32(&h1)?;
        let bh2 = self.gpu.alloc_host_f32(d * seq_len)?;
        let mut b2 = self.gpu.backend().begin_batch()?;
        self.conv_pos2.encode_f32(
            &self.gpu,
            &mut b2,
            bx2.view(),
            None,
            bh2.view(),
            seq_len,
            1,
            false,
        )?;
        b2.commit_and_wait()?;
        let mut h2 = self.gpu.read_f32(&bh2, d * seq_len)?;
        for v in &mut h2 {
            let sp = if *v > 20.0 {
                *v
            } else {
                (1.0_f32 + v.exp()).ln()
            };
            *v *= sp.tanh();
        }
        Ok(transpose_ct_to_tc(&h2, d, seq_len))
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

#[allow(clippy::cast_precision_loss)]
fn unpack_qkv_and_rope(
    qkv: &[f32],
    q_bhtd: &mut [f32],
    k_bhtd: &mut [f32],
    v_bhtd: &mut [f32],
    seq_len: usize,
    heads: usize,
    hd: usize,
) {
    let inner = heads * hd;
    let half = hd / 2;
    for b in 0..2 {
        for t in 0..seq_len {
            let src = &qkv[(b * seq_len + t) * (3 * inner)..(b * seq_len + t + 1) * (3 * inner)];
            for h in 0..heads {
                let dst_off = ((b * heads + h) * seq_len + t) * hd;
                let q_src = &src[h * hd..(h + 1) * hd];
                let k_src = &src[inner + h * hd..inner + (h + 1) * hd];
                let v_src = &src[2 * inner + h * hd..2 * inner + (h + 1) * hd];
                for i in 0..half {
                    let freq = 1.0_f32 / 10_000.0_f32.powf((2 * i) as f32 / (hd as f32));
                    let (sin, cos) = ((t as f32) * freq).sin_cos();
                    let (q0, q1) = (q_src[2 * i], q_src[2 * i + 1]);
                    q_bhtd[dst_off + 2 * i] = q0 * cos - q1 * sin;
                    q_bhtd[dst_off + 2 * i + 1] = q1 * cos + q0 * sin;
                    let (k0, k1) = (k_src[2 * i], k_src[2 * i + 1]);
                    k_bhtd[dst_off + 2 * i] = k0 * cos - k1 * sin;
                    k_bhtd[dst_off + 2 * i + 1] = k1 * cos + k0 * sin;
                }
                v_bhtd[dst_off..dst_off + hd].copy_from_slice(v_src);
            }
        }
    }
}

fn transpose_bhtd_to_btd(
    src: &[f32],
    batch: usize,
    heads: usize,
    t_len: usize,
    hd: usize,
) -> Vec<f32> {
    let inner = heads * hd;
    let mut out = vec![0.0_f32; batch * t_len * inner];
    for b in 0..batch {
        for h in 0..heads {
            for t in 0..t_len {
                let s = ((b * heads + h) * t_len + t) * hd;
                let d = (b * t_len + t) * inner + h * hd;
                out[d..d + hd].copy_from_slice(&src[s..s + hd]);
            }
        }
    }
    out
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
