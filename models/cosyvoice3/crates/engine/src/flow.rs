//! `CausalMaskedDiffWithDiT`: `PreLookaheadLayer` + 2× upsampling + 22-layer Diffusion
//! Transformer (`DiT`) + 10-step Cosine Euler ODE Flow Matching with CFG (`clade:DES-526` §3.1).
#![forbid(unsafe_code)]

use std::f32::consts::FRAC_PI_2;

use crate::{
    config::{CosyVoice3Config, FlowConfig},
    error::{CosyVoice3Error, Result},
    weights::WeightStore,
};

#[derive(Debug, Clone)]
struct PreLookaheadWeights {
    conv1_w: Vec<f32>, // [channels, in_ch, lookahead + 1]
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>, // [in_ch, channels, 3]
    conv2_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct DitBlockWeights {
    adaln_w: Vec<f32>, // [6*dim, dim]
    adaln_b: Vec<f32>, // [6*dim]
    to_q_w: Vec<f32>,  // [inner, dim]
    to_q_b: Vec<f32>,
    to_k_w: Vec<f32>,
    to_k_b: Vec<f32>,
    to_v_w: Vec<f32>,
    to_v_b: Vec<f32>,
    to_out_w: Vec<f32>, // [dim, inner]
    to_out_b: Vec<f32>,
    ff0_w: Vec<f32>, // [dim*ff_mult, dim]
    ff0_b: Vec<f32>,
    ff2_w: Vec<f32>, // [dim, dim*ff_mult]
    ff2_b: Vec<f32>,
}

/// Complete `CausalMaskedDiffWithDiT` acoustic decoder (`25 Hz tokens -> 50 Hz 80-bin Mel`).
#[derive(Debug, Clone)]
pub struct CausalMaskedDiffWithDiT {
    cfg: FlowConfig,
    input_embedding: Vec<f32>, // [vocab_size, input_size]
    spk_affine_w: Vec<f32>,    // [output_size, spk_embed_dim]
    spk_affine_b: Vec<f32>,    // [output_size]
    pre_lookahead: PreLookaheadWeights,
    time_mlp0_w: Vec<f32>, // [dim, 256]
    time_mlp0_b: Vec<f32>,
    time_mlp2_w: Vec<f32>, // [dim, dim]
    time_mlp2_b: Vec<f32>,
    input_proj_w: Vec<f32>, // [dim, 2*mel + mu + spk]
    input_proj_b: Vec<f32>,
    pos_conv1_w: Vec<f32>, // [dim, dim/groups, k]
    pos_conv1_b: Vec<f32>,
    pos_conv2_w: Vec<f32>, // [dim, dim/groups, k]
    pos_conv2_b: Vec<f32>,
    blocks: Vec<DitBlockWeights>,
    norm_out_w: Vec<f32>, // [2*dim, dim]
    norm_out_b: Vec<f32>,
    proj_out_w: Vec<f32>, // [mel_dim, dim]
    proj_out_b: Vec<f32>,
    /// Deterministic pre-seeded Gaussian noise buffer `[80, max_frames]` (seed 0, matching
    /// upstream).
    rand_noise: Vec<f32>,
    rand_noise_frames: usize,
}

impl CausalMaskedDiffWithDiT {
    /// Loads `CausalMaskedDiffWithDiT` weights from a [`WeightStore`] (accepting both `flow.*`
    /// MLX prefix and bare `input_embedding.*` official `flow.pt` keys).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Weight`] on missing keys or shape mismatch.
    pub fn from_weights(store: &WeightStore, root_cfg: &CosyVoice3Config) -> Result<Self> {
        let cfg = &root_cfg.flow;
        let pfx = if store.contains("flow.input_embedding.weight") {
            "flow."
        } else {
            ""
        };
        let dit = &cfg.dit;
        let d = dit.dim;
        let inner = dit.heads * dit.dim_head;
        let ff_inner = d * dit.ff_mult;
        let in_cat = dit.mel_dim * 2 + dit.mu_dim + dit.spk_dim;
        let est = format!("{pfx}decoder.estimator");

        let pre_lookahead = PreLookaheadWeights {
            conv1_w: store.get_conv1d_oik(
                &format!("{pfx}pre_lookahead_layer.conv1.weight"),
                cfg.pre_lookahead_channels,
                cfg.input_size,
                cfg.pre_lookahead_len + 1,
            )?,
            conv1_b: get_1d(
                store,
                &format!("{pfx}pre_lookahead_layer.conv1.bias"),
                cfg.pre_lookahead_channels,
            )?,
            conv2_w: store.get_conv1d_oik(
                &format!("{pfx}pre_lookahead_layer.conv2.weight"),
                cfg.input_size,
                cfg.pre_lookahead_channels,
                3,
            )?,
            conv2_b: get_1d(
                store,
                &format!("{pfx}pre_lookahead_layer.conv2.bias"),
                cfg.input_size,
            )?,
        };

        let mut blocks = Vec::with_capacity(dit.depth);
        for i in 0..dit.depth {
            let b = format!("{est}.transformer_blocks.{i}");
            let out_p = pick_prefix(
                store,
                &[format!("{b}.attn.to_out.0"), format!("{b}.attn.to_out_0")],
            );
            let ff0_p = pick_prefix(store, &[format!("{b}.ff.ff.0.0"), format!("{b}.ff.ff_0_0")]);
            let ff2_p = pick_prefix(store, &[format!("{b}.ff.ff.2"), format!("{b}.ff.ff_2")]);
            blocks.push(DitBlockWeights {
                adaln_w: get_2d(store, &format!("{b}.attn_norm.linear.weight"), 6 * d, d)?,
                adaln_b: get_1d(store, &format!("{b}.attn_norm.linear.bias"), 6 * d)?,
                to_q_w: get_2d(store, &format!("{b}.attn.to_q.weight"), inner, d)?,
                to_q_b: get_1d(store, &format!("{b}.attn.to_q.bias"), inner)?,
                to_k_w: get_2d(store, &format!("{b}.attn.to_k.weight"), inner, d)?,
                to_k_b: get_1d(store, &format!("{b}.attn.to_k.bias"), inner)?,
                to_v_w: get_2d(store, &format!("{b}.attn.to_v.weight"), inner, d)?,
                to_v_b: get_1d(store, &format!("{b}.attn.to_v.bias"), inner)?,
                to_out_w: get_2d(store, &format!("{out_p}.weight"), d, inner)?,
                to_out_b: get_1d(store, &format!("{out_p}.bias"), d)?,
                ff0_w: get_2d(store, &format!("{ff0_p}.weight"), ff_inner, d)?,
                ff0_b: get_1d(store, &format!("{ff0_p}.bias"), ff_inner)?,
                ff2_w: get_2d(store, &format!("{ff2_p}.weight"), d, ff_inner)?,
                ff2_b: get_1d(store, &format!("{ff2_p}.bias"), d)?,
            });
        }

        let pos_c1_key =
            if store.contains(&format!("{est}.input_embed.conv_pos_embed.conv1.weight")) {
                format!("{est}.input_embed.conv_pos_embed.conv1")
            } else {
                format!("{est}.input_embed.conv_pos_embed.conv1.0")
            };
        let pos_c2_key =
            if store.contains(&format!("{est}.input_embed.conv_pos_embed.conv2.weight")) {
                format!("{est}.input_embed.conv_pos_embed.conv2")
            } else {
                format!("{est}.input_embed.conv_pos_embed.conv2.0")
            };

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

        let rand_noise_frames = 50 * 60; // 60 s deterministic noise bank (extends on demand)
        let rand_noise = deterministic_normal(0, dit.mel_dim * rand_noise_frames);

        Ok(Self {
            cfg: cfg.clone(),
            input_embedding: get_2d(
                store,
                &format!("{pfx}input_embedding.weight"),
                cfg.vocab_size,
                cfg.input_size,
            )?,
            spk_affine_w: get_2d(
                store,
                &format!("{pfx}spk_embed_affine_layer.weight"),
                cfg.output_size,
                cfg.spk_embed_dim,
            )?,
            spk_affine_b: get_1d(
                store,
                &format!("{pfx}spk_embed_affine_layer.bias"),
                cfg.output_size,
            )?,
            pre_lookahead,
            time_mlp0_w: get_2d(store, &format!("{tm0_p}.weight"), d, 256)?,
            time_mlp0_b: get_1d(store, &format!("{tm0_p}.bias"), d)?,
            time_mlp2_w: get_2d(store, &format!("{tm2_p}.weight"), d, d)?,
            time_mlp2_b: get_1d(store, &format!("{tm2_p}.bias"), d)?,
            input_proj_w: get_2d(store, &format!("{est}.input_embed.proj.weight"), d, in_cat)?,
            input_proj_b: get_1d(store, &format!("{est}.input_embed.proj.bias"), d)?,
            pos_conv1_w: store.get_conv1d_oik(
                &format!("{pos_c1_key}.weight"),
                d,
                d / dit.conv_pos_groups,
                dit.conv_pos_kernel_size,
            )?,
            pos_conv1_b: get_1d(store, &format!("{pos_c1_key}.bias"), d)?,
            pos_conv2_w: store.get_conv1d_oik(
                &format!("{pos_c2_key}.weight"),
                d,
                d / dit.conv_pos_groups,
                dit.conv_pos_kernel_size,
            )?,
            pos_conv2_b: get_1d(store, &format!("{pos_c2_key}.bias"), d)?,
            blocks,
            norm_out_w: get_2d(store, &format!("{est}.norm_out.linear.weight"), 2 * d, d)?,
            norm_out_b: get_1d(store, &format!("{est}.norm_out.linear.bias"), 2 * d)?,
            proj_out_w: get_2d(store, &format!("{est}.proj_out.weight"), dit.mel_dim, d)?,
            proj_out_b: get_1d(store, &format!("{est}.proj_out.bias"), dit.mel_dim)?,
            rand_noise,
            rand_noise_frames,
        })
    }

    /// Computes Cosine ODE time grid `t_span[0..=n_steps]`: `1 - cos((i / n_steps) * pi / 2)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn cosine_t_span(n_steps: usize) -> Vec<f32> {
        let steps = n_steps.max(1);
        (0..=steps)
            .map(|i| 1.0_f32 - ((i as f32) / (steps as f32) * FRAC_PI_2).cos())
            .collect()
    }

    /// Runs `CausalMaskedDiffWithDiT` inference returning generated target mel frames `[T_gen, 80]`
    /// (with prompt prefix stripped), supporting both offline (`streaming=false, finalize=true`)
    /// and streaming (`streaming=true`, lookahead `pre_lookahead_len=3`) execution.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if token IDs or shapes are invalid.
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
        let spks = linear(
            &spk_unit,
            &self.spk_affine_w,
            Some(&self.spk_affine_b),
            1,
            self.cfg.spk_embed_dim,
            self.cfg.output_size,
        );

        // 2. Align paired prompt tokens & prompt mel (`1 : token_mel_ratio`), matching upstream
        //    `CosyVoiceFrontEnd` (`prompt_tokens.is_empty()` => zero prompt mel conditioning).
        let ratio = self.cfg.token_mel_ratio;
        let aligned_prompt_tokens = prompt_tokens.len().min(prompt_mel_frames / ratio);
        let mel_len1 = aligned_prompt_tokens * ratio;

        // Embed concatenated [aligned prompt_tokens, tokens]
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

        // 3. PreLookaheadLayer (exact upstream finalize vs context split)
        let look = self.cfg.pre_lookahead_len;
        let h_tok = if finalize || all_tokens.len() <= look {
            self.forward_pre_lookahead(&emb, all_tokens.len(), &[], 0)
        } else {
            let main_len = all_tokens.len() - look;
            self.forward_pre_lookahead(
                &emb[..main_len * tok_d],
                main_len,
                &emb[main_len * tok_d..],
                look,
            )
        };
        let h_tok_len = h_tok.len() / tok_d;

        // 4. Repeat interleave by token_mel_ratio (= 2) -> [T_total, 80]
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

        // 5. Euler ODE with CFG (10 steps, cosine schedule)
        let mut x = self.slice_noise(total_mel);
        let t_span = Self::cosine_t_span(self.cfg.cfm.n_timesteps);
        let zero_mu = vec![0.0_f32; total_mel * mel_dim];
        let zero_cond = vec![0.0_f32; total_mel * mel_dim];
        let zero_spks = vec![0.0_f32; mel_dim];
        let cfg_rate = self.cfg.cfm.inference_cfg_rate;

        for step in 0..t_span.len().saturating_sub(1) {
            let t = t_span[step];
            let dt = t_span[step + 1] - t;
            let v_cond = self.forward_dit(&x, &cond, &mu, &spks, t, total_mel, streaming);
            let v_uncond = self.forward_dit(
                &x, &zero_cond, &zero_mu, &zero_spks, t, total_mel, streaming,
            );
            for i in 0..x.len() {
                let vel = (1.0 + cfg_rate) * v_cond[i] - cfg_rate * v_uncond[i];
                x[i] += dt * vel;
            }
        }

        // Strip prompt mel prefix -> [mel_len2, 80]
        Ok((x[mel_len1 * mel_dim..].to_vec(), mel_len2))
    }

    fn slice_noise(&self, seq_len: usize) -> Vec<f32> {
        let mel_dim = self.cfg.dit.mel_dim;
        if seq_len <= self.rand_noise_frames {
            // Stored channel-major [80, F] -> transpose slice to [seq_len, 80]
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

    fn forward_pre_lookahead(
        &self,
        inputs: &[f32],
        seq_len: usize,
        context: &[f32],
        ctx_len: usize,
    ) -> Vec<f32> {
        let cin = self.cfg.input_size;
        let ch = self.cfg.pre_lookahead_channels;
        let look = self.cfg.pre_lookahead_len;
        let k1 = look + 1;

        // Conv1: right-pad with `context` (or zeros) -> [seq_len, ch] + leaky_relu(0.01)
        let mut h1 = vec![0.0_f32; seq_len * ch];
        for t in 0..seq_len {
            for oc in 0..ch {
                let mut acc = self.pre_lookahead.conv1_b[oc];
                let w_oc = oc * cin * k1;
                for ki in 0..k1 {
                    let pos = t + ki;
                    let src_row = if pos < seq_len {
                        Some(&inputs[pos * cin..(pos + 1) * cin])
                    } else if pos - seq_len < ctx_len {
                        let ci = pos - seq_len;
                        Some(&context[ci * cin..(ci + 1) * cin])
                    } else {
                        None
                    };
                    if let Some(row) = src_row {
                        for ic in 0..cin {
                            acc = row[ic]
                                .mul_add(self.pre_lookahead.conv1_w[w_oc + ic * k1 + ki], acc);
                        }
                    }
                }
                h1[t * ch + oc] = if acc >= 0.0 { acc } else { 0.01 * acc };
            }
        }

        // Conv2: left-pad 2 -> [seq_len, cin] + residual
        let mut out = vec![0.0_f32; seq_len * cin];
        for t in 0..seq_len {
            for oc in 0..cin {
                let mut acc = self.pre_lookahead.conv2_b[oc];
                let w_oc = oc * ch * 3;
                for ki in 0..3 {
                    let pos = (t + ki).wrapping_sub(2);
                    if pos < seq_len {
                        let row = &h1[pos * ch..(pos + 1) * ch];
                        for ic in 0..ch {
                            acc = row[ic]
                                .mul_add(self.pre_lookahead.conv2_w[w_oc + ic * 3 + ki], acc);
                        }
                    }
                }
                out[t * cin + oc] = acc + inputs[t * cin + oc];
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dit(
        &self,
        x_in: &[f32],
        cond: &[f32],
        mu: &[f32],
        spks: &[f32],
        t_scalar: f32,
        seq_len: usize,
        streaming: bool,
    ) -> Vec<f32> {
        let dit = &self.cfg.dit;
        let d = dit.dim;
        let mel_d = dit.mel_dim;
        let in_cat = mel_d * 2 + dit.mu_dim + dit.spk_dim;

        // 1. Timestep embedding
        let t_sin = sinus_timestep_embed(t_scalar, 256, 1000.0);
        let mut t_h = linear(
            &t_sin,
            &self.time_mlp0_w,
            Some(&self.time_mlp0_b),
            1,
            256,
            d,
        );
        for v in &mut t_h {
            *v = *v / (1.0 + (-*v).exp());
        }
        let t_emb = linear(&t_h, &self.time_mlp2_w, Some(&self.time_mlp2_b), 1, d, d);

        // 2. InputEmbedding: concat [x, cond, mu, spks] -> Linear + CausalConvPosEmbed + res
        let mut cat = vec![0.0_f32; seq_len * in_cat];
        for t in 0..seq_len {
            let dst = &mut cat[t * in_cat..(t + 1) * in_cat];
            dst[..mel_d].copy_from_slice(&x_in[t * mel_d..(t + 1) * mel_d]);
            dst[mel_d..2 * mel_d].copy_from_slice(&cond[t * mel_d..(t + 1) * mel_d]);
            dst[2 * mel_d..2 * mel_d + dit.mu_dim]
                .copy_from_slice(&mu[t * dit.mu_dim..(t + 1) * dit.mu_dim]);
            dst[2 * mel_d + dit.mu_dim..].copy_from_slice(&spks[..dit.spk_dim]);
        }
        let proj = linear(
            &cat,
            &self.input_proj_w,
            Some(&self.input_proj_b),
            seq_len,
            in_cat,
            d,
        );
        let pos_h1 = causal_grouped_conv1d_mish(
            &proj,
            &self.pos_conv1_w,
            &self.pos_conv1_b,
            seq_len,
            d,
            dit.conv_pos_groups,
            dit.conv_pos_kernel_size,
        );
        let pos_h2 = causal_grouped_conv1d_mish(
            &pos_h1,
            &self.pos_conv2_w,
            &self.pos_conv2_b,
            seq_len,
            d,
            dit.conv_pos_groups,
            dit.conv_pos_kernel_size,
        );
        let mut x: Vec<f32> = proj.iter().zip(&pos_h2).map(|(&a, &b)| a + b).collect();

        // 3. 22 DiT blocks
        let chunk_size = if streaming { dit.static_chunk_size } else { 0 };
        let t_silu: Vec<f32> = t_emb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        let scale = 1.0_f32 / (dit.dim_head as f32).sqrt();

        for blk in &self.blocks {
            let mod6 = linear(&t_silu, &blk.adaln_w, Some(&blk.adaln_b), 1, d, 6 * d);
            let shift_msa = &mod6[0..d];
            let scale_msa = &mod6[d..2 * d];
            let gate_msa = &mod6[2 * d..3 * d];
            let shift_mlp = &mod6[3 * d..4 * d];
            let scale_mlp = &mod6[4 * d..5 * d];
            let gate_mlp = &mod6[5 * d..6 * d];

            let norm_x = adaln_zero_mod(&x, scale_msa, shift_msa, seq_len, d, 1e-6);
            let inner = dit.heads * dit.dim_head;
            let mut q = linear(&norm_x, &blk.to_q_w, Some(&blk.to_q_b), seq_len, d, inner);
            let mut k = linear(&norm_x, &blk.to_k_w, Some(&blk.to_k_b), seq_len, d, inner);
            let v = linear(&norm_x, &blk.to_v_w, Some(&blk.to_v_b), seq_len, d, inner);

            apply_rope_interleaved(&mut q, seq_len, dit.heads, dit.dim_head, 10_000.0);
            apply_rope_interleaved(&mut k, seq_len, dit.heads, dit.dim_head, 10_000.0);

            let attn_wv = chunk_causal_attention(
                &q,
                &k,
                &v,
                seq_len,
                dit.heads,
                dit.dim_head,
                chunk_size,
                dit.num_decoding_left_chunks,
                scale,
            );
            let attn_out = linear(
                &attn_wv,
                &blk.to_out_w,
                Some(&blk.to_out_b),
                seq_len,
                inner,
                d,
            );
            for t in 0..seq_len {
                for c in 0..d {
                    x[t * d + c] += gate_msa[c] * attn_out[t * d + c];
                }
            }

            let ff_in = adaln_zero_mod(&x, scale_mlp, shift_mlp, seq_len, d, 1e-6);
            let mut ff_h = linear(
                &ff_in,
                &blk.ff0_w,
                Some(&blk.ff0_b),
                seq_len,
                d,
                d * dit.ff_mult,
            );
            for v in &mut ff_h {
                *v = gelu_tanh(*v);
            }
            let ff_out = linear(
                &ff_h,
                &blk.ff2_w,
                Some(&blk.ff2_b),
                seq_len,
                d * dit.ff_mult,
                d,
            );
            for t in 0..seq_len {
                for c in 0..d {
                    x[t * d + c] += gate_mlp[c] * ff_out[t * d + c];
                }
            }
        }

        // 4. Final AdaLNZero + linear out projection
        let mod2 = linear(
            &t_silu,
            &self.norm_out_w,
            Some(&self.norm_out_b),
            1,
            d,
            2 * d,
        );
        let final_x = adaln_zero_mod(&x, &mod2[0..d], &mod2[d..2 * d], seq_len, d, 1e-6);
        linear(
            &final_x,
            &self.proj_out_w,
            Some(&self.proj_out_b),
            seq_len,
            d,
            mel_d,
        )
    }
}

fn adaln_zero_mod(
    x: &[f32],
    scale: &[f32],
    shift: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        #[allow(clippy::cast_precision_loss)]
        let mean: f32 = src.iter().sum::<f32>() / (dim as f32);
        #[allow(clippy::cast_precision_loss)]
        let var: f32 = src.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (dim as f32);
        let inv = 1.0_f32 / (var + eps).sqrt();
        for c in 0..dim {
            dst[c] = (src[c] - mean) * inv * (1.0 + scale[c]) + shift[c];
        }
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn sinus_timestep_embed(t: f32, dim: usize, scale: f32) -> Vec<f32> {
    let half = dim / 2;
    let factor = (10_000.0_f32).ln() / ((half - 1) as f32);
    let mut out = vec![0.0_f32; dim];
    for i in 0..half {
        let angle = scale * t * (-(i as f32) * factor).exp();
        let (s, c) = angle.sin_cos();
        out[i] = s;
        out[half + i] = c;
    }
    out
}

fn causal_grouped_conv1d_mish(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    seq_len: usize,
    dim: usize,
    groups: usize,
    k: usize,
) -> Vec<f32> {
    let cpg = dim / groups;
    let pad = k - 1;
    let mut out = vec![0.0_f32; seq_len * dim];
    for t in 0..seq_len {
        for oc in 0..dim {
            let g = oc / cpg;
            let ic_start = g * cpg;
            let mut acc = b[oc];
            let w_oc = oc * cpg * k;
            for ki in 0..k {
                let pos = (t + ki).wrapping_sub(pad);
                if pos < seq_len {
                    let row = &x[pos * dim + ic_start..pos * dim + ic_start + cpg];
                    for ic_rel in 0..cpg {
                        acc = row[ic_rel].mul_add(w[w_oc + ic_rel * k + ki], acc);
                    }
                }
            }
            // Mish(x) = x * tanh(ln(1 + exp(x)))
            let sp = if acc > 20.0 {
                acc
            } else {
                (1.0_f32 + acc.exp()).ln()
            };
            out[t * dim + oc] = acc * sp.tanh();
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn chunk_causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    heads: usize,
    hd: usize,
    chunk_size: usize,
    num_left_chunks: i32,
    scale: f32,
) -> Vec<f32> {
    let inner = heads * hd;
    let mut out = vec![0.0_f32; seq_len * inner];
    for t in 0..seq_len {
        let (min_k, max_k) = if let Some(cid) = t.checked_div(chunk_size) {
            let hi = ((cid + 1) * chunk_size).min(seq_len);
            let lo = if num_left_chunks >= 0 {
                cid.saturating_sub(num_left_chunks as usize) * chunk_size
            } else {
                0
            };
            (lo, hi)
        } else {
            (0, seq_len)
        };
        let mut scores = vec![0.0_f32; max_k.saturating_sub(min_k)];
        for h in 0..heads {
            let h_off = h * hd;
            let mut max_s = f32::NEG_INFINITY;
            for (idx, kj) in (min_k..max_k).enumerate() {
                let mut dot = 0.0_f32;
                for di in 0..hd {
                    dot = q[t * inner + h_off + di].mul_add(k[kj * inner + h_off + di], dot);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores[idx] = s;
            }
            let mut sum_e = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv = 1.0_f32 / sum_e.max(1e-12);
            for di in 0..hd {
                let mut acc = 0.0_f32;
                for (idx, kj) in (min_k..max_k).enumerate() {
                    acc = (scores[idx] * inv).mul_add(v[kj * inner + h_off + di], acc);
                }
                out[t * inner + h_off + di] = acc;
            }
        }
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn apply_rope_interleaved(x: &mut [f32], seq_len: usize, heads: usize, hd: usize, theta: f32) {
    // Upstream FunAudioLLM/CosyVoice (`DiT/modules.py::AttnProcessor`) invokes
    // `x_transformers.apply_rotary_pos_emb(q, freqs)` with `rot_dim = dim_head` BEFORE reshaping
    // `[B, N, heads * dim_head]` into `[B, heads, N, dim_head]`, rotating only head 0 while
    // leaving heads `1..heads` unrotated.
    if heads == 0 {
        return;
    }
    let half = hd / 2;
    let inner = heads * hd;
    for t in 0..seq_len {
        let base = t * inner;
        for i in 0..half {
            let freq = 1.0_f32 / theta.powf((2 * i) as f32 / (hd as f32));
            let (sin, cos) = ((t as f32) * freq).sin_cos();
            let x0 = x[base + 2 * i];
            let x1 = x[base + 2 * i + 1];
            x[base + 2 * i] = x0 * cos - x1 * sin;
            x[base + 2 * i + 1] = x1 * cos + x0 * sin;
        }
    }
}

fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// Box-Muller deterministic standard normal generator (zero external state).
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

fn linear(x: &[f32], w: &[f32], b: Option<&[f32]>, rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let dst = &mut out[r * n..(r + 1) * n];
        for o in 0..n {
            let mut acc = b.map_or(0.0_f32, |bias| bias[o]);
            let wr = &w[o * k..(o + 1) * k];
            for (&xv, &wv) in xr.iter().zip(wr.iter()) {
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
