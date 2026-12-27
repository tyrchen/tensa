//! Official `thinkingmachines/Inkling-2-Mini` DFlare 3-layer bidirectional block-diffusion +
//! folded Markov-RNN (`rnn_hidden`) GPU speculative drafter (`mtp.safetensors`).
//!
//! 100% GPU-resident execution with zero per-step buffer allocations, Metal 4 NAX pre-folded
//! unembedding (`fold_weight = unembed @ hidden_out.weight`), and single-command-buffer 7-token
//! parallel drafting + fused GPU argmax.
#![forbid(unsafe_code)]

use std::path::Path;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceView, Placement, SafetensorsRepo};

use crate::{
    config::{Inkling2MtpConfig, Inkling2TextConfig},
    error::{Inkling2Error, Result},
    kernel_params::{
        InkLinearParams, InkMtpBidirAttnParams, InkMtpCtxAppendParams, InkMtpMarkovParams,
        InkMtpMixParams, InkMtpRopeParams,
    },
    model::Inkling2Model,
    mtp_kernels::{Inkling2MtpKernels, MTP_BIDIR_MAX_SPLITS, MTP_MARKOV_ARGMAX_TGS},
    weights_io::load_bf16_shaped,
};

fn load_bf16<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    shape: &[usize],
) -> Result<B::Buffer> {
    load_bf16_shaped(dev, repo, &[name], &[shape])
}

#[derive(Debug)]
struct DflareLayerWeights<B: Backend> {
    windowed: bool,
    dflare_norm: B::Buffer,
    input_norm: B::Buffer,
    post_attn_norm: B::Buffer,
    q_norm: B::Buffer,
    k_norm: B::Buffer,
    k_norm_ctx: B::Buffer,
    wq: B::Buffer,
    wk: B::Buffer,
    wv: B::Buffer,
    wk_ctx: B::Buffer,
    wv_ctx: B::Buffer,
    wo: B::Buffer,
    w_gate: B::Buffer,
    w_up: B::Buffer,
    w_down: B::Buffer,
}

#[derive(Debug)]
struct DflareCtxLayer<B: Backend> {
    windowed: bool,
    cap: usize,
    k: B::Buffer,
    v: B::Buffer,
}

#[derive(Debug)]
struct DflareScratch<B: Backend> {
    obs_cap: usize,
    obs_mixed: B::Buffer,
    obs_k: B::Buffer,
    obs_v: B::Buffer,
    anchor_tok: B::Buffer,
    x_buf: B::Buffer,
    carried_buf: B::Buffer,
    res_buf: B::Buffer,
    h_buf: B::Buffer,
    q_buf: B::Buffer,
    k_blk_buf: B::Buffer,
    v_blk_buf: B::Buffer,
    attn_buf: B::Buffer,
    bidir_partial_o: B::Buffer,
    bidir_partial_m: B::Buffer,
    bidir_partial_l: B::Buffer,
    o_buf: B::Buffer,
    gate_buf: B::Buffer,
    up_buf: B::Buffer,
    mid_buf: B::Buffer,
    base_logits_bf16: B::Buffer,
    newest_bf16: B::Buffer,
    concat_ctx_bf16: B::Buffer,
    hidden_f32: B::Buffer,
    prev_tok_u32: B::Buffer,
    rnn_state_bf16: B::Buffer,
    rnn_latent_bf16: B::Buffer,
    partial_val_f32: B::Buffer,
    partial_idx_u32: B::Buffer,
    out_tokens_u32: B::Buffer,
}

/// Official `Inkling-2-Mini` DFlare 3-layer bidirectional + folded Markov-RNN GPU drafter.
#[derive(Debug)]
pub(crate) struct OfficialDflareDrafter<B: Backend> {
    cfg: Inkling2MtpConfig,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    inter_size: usize,
    eff_vocab: usize,
    rms_eps: f32,
    window_size: usize,
    alpha: [[f32; 4]; 4],
    mask_embeds_block: B::Buffer,
    final_norm: B::Buffer,
    layers: Vec<DflareLayerWeights<B>>,
    head_dflare_norm: B::Buffer,
    markov_w1: B::Buffer,
    rnn_state_w: B::Buffer,
    rnn_ctx_w: B::Buffer,
    rnn_bias_f32: B::Buffer,
    fold_weight: B::Buffer,
    fold_bias: B::Buffer,
    ctx_layers: Vec<DflareCtxLayer<B>>,
    last_taps_bf16: B::Buffer,
    seen: usize,
    scratch: DflareScratch<B>,
    resident_bytes: u64,
}

impl<B: Backend> OfficialDflareDrafter<B> {
    /// Returns `true` when `dir/mtp.safetensors` matches the official DFlare + `markov_head`
    /// schema (`fuse_weight`, `mask_embed`, `markov_head.rnn_proj.weight`).
    pub(crate) fn is_official_dflare_file(dir: &Path) -> bool {
        let path = dir.join("mtp.safetensors");
        let Ok(repo) = SafetensorsRepo::open_file(&path) else {
            return false;
        };
        repo.contains("fuse_weight")
            && repo.contains("mask_embed")
            && repo.contains("markov_head.rnn_proj.weight")
            && repo.contains("markov_head.hidden_out.weight")
    }

    /// Loads `mtp.safetensors` and folds `markov_head.hidden_out` into `target_unembed` on GPU.
    pub(crate) fn load_from_dir(
        dev: &B,
        model: &Inkling2Model<B>,
        dir: &Path,
        tc: &Inkling2TextConfig,
        mtp_cfg: &Inkling2MtpConfig,
        max_context: usize,
    ) -> Result<Self> {
        mtp_cfg.validate(tc)?;
        if mtp_cfg.target_layer_ids.len() != 4 || mtp_cfg.block_size < 2 {
            return Err(Inkling2Error::InvalidConfig(
                "official DFlare MTP requires 4 target_layer_ids and block_size >= 2".to_owned(),
            ));
        }
        let unembed_view = model.weights().unembed_view().ok_or_else(|| {
            Inkling2Error::InvalidConfig(
                "official DFlare MTP requires unembed_view() on the weight backend".to_owned(),
            )
        })?;

        let repo = SafetensorsRepo::open_file(&dir.join("mtp.safetensors"))?;
        let d = mtp_cfg.hidden_size;
        let nh = mtp_cfg.effective_num_heads(tc);
        let nkv = mtp_cfg.effective_num_kv_heads(tc);
        let hd = mtp_cfg.effective_head_dim(tc);
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let inter = mtp_cfg.effective_intermediate_size(tc);
        let rank = mtp_cfg.markov_rank;
        let eff_vocab = tc.effective_vocab_size();
        let block = mtp_cfg.block_size;
        let window_size = mtp_cfg.sliding_window_size.max(1);

        let mut total_bytes = 0u64;
        let mut track = |buf: B::Buffer| -> B::Buffer {
            total_bytes = total_bytes.saturating_add(buf.len_bytes() as u64);
            buf
        };

        // 1. Softmax-rounded `alpha[4, 4]` from `fuse_weight [4, 4]` (exact `draft.rs:100`)
        let fuse_raw = repo.load_f32_vec("fuse_weight")?;
        if fuse_raw.len() != 16 {
            return Err(Inkling2Error::WeightFormat {
                name: "fuse_weight".to_owned(),
                reason: format!("expected 16 elems, got {}", fuse_raw.len()),
            });
        }
        let mut alpha = [[0.0_f32; 4]; 4];
        for r in 0..4 {
            let row = &fuse_raw[r * 4..(r + 1) * 4];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps = [0.0_f32; 4];
            let mut sum = 0.0_f32;
            for c in 0..4 {
                exps[c] = (row[c] - m).exp();
                sum += exps[c];
            }
            for c in 0..4 {
                alpha[r][c] = bf16::from_f32(exps[c] / sum).to_f32();
            }
        }

        // 2. Broadcast `mask_embed [D]` -> `[block - 1, D]` BF16
        let mask_f32 = repo.load_f32_vec("mask_embed")?;
        if mask_f32.len() != d {
            return Err(Inkling2Error::WeightFormat {
                name: "mask_embed".to_owned(),
                reason: format!("expected len {d}, got {}", mask_f32.len()),
            });
        }
        let mask_bf16_one: Vec<u16> = mask_f32
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        let mut mask_block = Vec::with_capacity((block - 1) * d);
        for _ in 0..(block - 1) {
            mask_block.extend_from_slice(&mask_bf16_one);
        }
        let mask_embeds_block = track(dev.device_buffer_from_slice(&mask_block)?);
        let final_norm = track(load_bf16(dev, &repo, "norm.weight", &[d])?);

        // 3. Three bidirectional DFlare layers
        let local_ids: &[usize] = if mtp_cfg.local_layer_ids.is_empty() {
            &[0, 2]
        } else {
            &mtp_cfg.local_layer_ids
        };
        let mut layers = Vec::with_capacity(mtp_cfg.num_hidden_layers);
        let mut ctx_layers = Vec::with_capacity(mtp_cfg.num_hidden_layers);
        for i in 0..mtp_cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let windowed = local_ids.contains(&i);
            layers.push(DflareLayerWeights {
                windowed,
                dflare_norm: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.dflare_norm.weight"),
                    &[d],
                )?),
                input_norm: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.input_layernorm.weight"),
                    &[d],
                )?),
                post_attn_norm: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[d],
                )?),
                q_norm: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.q_norm.weight"),
                    &[hd],
                )?),
                k_norm: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.k_norm.weight"),
                    &[hd],
                )?),
                k_norm_ctx: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.k_norm_ctx.weight"),
                    &[hd],
                )?),
                wq: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.q_proj.weight"),
                    &[q_dim, d],
                )?),
                wk: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.k_proj.weight"),
                    &[kv_dim, d],
                )?),
                wv: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.v_proj.weight"),
                    &[kv_dim, d],
                )?),
                wk_ctx: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.k_proj_ctx.weight"),
                    &[kv_dim, d],
                )?),
                wv_ctx: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.v_proj_ctx.weight"),
                    &[kv_dim, d],
                )?),
                wo: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.self_attn.o_proj.weight"),
                    &[d, q_dim],
                )?),
                w_gate: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.mlp.gate_proj.weight"),
                    &[inter, d],
                )?),
                w_up: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.mlp.up_proj.weight"),
                    &[inter, d],
                )?),
                w_down: track(load_bf16(
                    dev,
                    &repo,
                    &format!("{p}.mlp.down_proj.weight"),
                    &[d, inter],
                )?),
            });
            let cap = if windowed {
                window_size
            } else {
                max_context.max(window_size)
            };
            ctx_layers.push(DflareCtxLayer {
                windowed,
                cap,
                k: track(dev.alloc_zeroed_buffer(cap * kv_dim * 2, Placement::Device)?),
                v: track(dev.alloc_zeroed_buffer(cap * kv_dim * 2, Placement::Device)?),
            });
        }

        // 4. Markov RNN-Hidden head weights + split `rnn_proj` + GPU-fold `hidden_out` into unembed
        let head_dflare_norm = track(load_bf16(
            dev,
            &repo,
            "markov_head.dflare_norm.weight",
            &[d],
        )?);
        let markov_w1 = track(load_bf16(
            dev,
            &repo,
            "markov_head.markov_w1.weight",
            &[tc.vocab_size, rank],
        )?);

        let rnn_rows = 3 * rank;
        let rnn_in_state = 2 * rank;
        let rnn_in_ctx = 2 * d;
        let rnn_cols = rnn_in_state + rnn_in_ctx;
        let rnn_proj_f32 = repo.load_f32_vec("markov_head.rnn_proj.weight")?;
        if rnn_proj_f32.len() != rnn_rows * rnn_cols {
            return Err(Inkling2Error::WeightFormat {
                name: "markov_head.rnn_proj.weight".to_owned(),
                reason: format!(
                    "expected {} elems ([{rnn_rows}, {rnn_cols}]), got {}",
                    rnn_rows * rnn_cols,
                    rnn_proj_f32.len()
                ),
            });
        }
        let mut rnn_state_bits = Vec::with_capacity(rnn_rows * rnn_in_state);
        let mut rnn_ctx_bits = Vec::with_capacity(rnn_rows * rnn_in_ctx);
        for r in 0..rnn_rows {
            let row = &rnn_proj_f32[r * rnn_cols..(r + 1) * rnn_cols];
            for &v in &row[..rnn_in_state] {
                rnn_state_bits.push(bf16::from_f32(v).to_bits());
            }
            for &v in &row[rnn_in_state..] {
                rnn_ctx_bits.push(bf16::from_f32(v).to_bits());
            }
        }
        let rnn_state_w = track(dev.device_buffer_from_slice(&rnn_state_bits)?);
        let rnn_ctx_w = track(dev.device_buffer_from_slice(&rnn_ctx_bits)?);
        let rnn_bias_vec = repo.load_f32_vec("markov_head.rnn_proj.bias")?;
        if rnn_bias_vec.len() != rnn_rows {
            return Err(Inkling2Error::WeightFormat {
                name: "markov_head.rnn_proj.bias".to_owned(),
                reason: format!("expected {rnn_rows}, got {}", rnn_bias_vec.len()),
            });
        }
        let rnn_bias_f32 = track(dev.device_buffer_from_slice(&rnn_bias_vec)?);

        // Pre-fold `fold_weight = unembed[..eff_vocab] @ hidden_out.weight` ([eff_vocab, rank]
        // BF16) and `fold_bias = unembed[..eff_vocab] @ hidden_out.bias` ([eff_vocab] BF16) on GPU
        // (~15ms)!
        let ho_w_f32 = repo.load_f32_vec("markov_head.hidden_out.weight")?;
        if ho_w_f32.len() != d * rank {
            return Err(Inkling2Error::WeightFormat {
                name: "markov_head.hidden_out.weight".to_owned(),
                reason: format!("expected {}, got {}", d * rank, ho_w_f32.len()),
            });
        }
        let mut ho_w_t_bits = vec![0u16; rank * d];
        for row in 0..d {
            for col in 0..rank {
                ho_w_t_bits[col * d + row] = bf16::from_f32(ho_w_f32[row * rank + col]).to_bits();
            }
        }
        let ho_w_t_buf = dev.device_buffer_from_slice(&ho_w_t_bits)?;
        let ho_b_buf = load_bf16(dev, &repo, "markov_head.hidden_out.bias", &[d])?;

        let fold_weight = track(dev.alloc_zeroed_buffer(eff_vocab * rank * 2, Placement::Device)?);
        let fold_bias = track(dev.alloc_zeroed_buffer(eff_vocab * 2, Placement::Device)?);
        {
            let mut batch = dev.begin_batch()?;
            model.kernels().bf16_linear_bf16(
                &mut batch,
                B::reborrow(unembed_view),
                ho_w_t_buf.view(),
                fold_weight.view(),
                InkLinearParams {
                    m: eff_vocab as u32,
                    n: rank as u32,
                    k: d as u32,
                    pad: 0,
                },
            )?;
            model.kernels().bf16_linear_bf16(
                &mut batch,
                ho_b_buf.view(),
                unembed_view,
                fold_bias.view(),
                InkLinearParams {
                    m: 1,
                    n: eff_vocab as u32,
                    k: d as u32,
                    pad: 0,
                },
            )?;
            batch.commit_and_wait()?;
        }

        let last_taps_bf16 = track(dev.alloc_zeroed_buffer(4 * d * 2, Placement::Device)?);

        // 5. Reusable zero-alloc scratch for observe & propose
        let obs_cap = 512usize;
        let max_draft = block - 1;
        let scratch = DflareScratch {
            obs_cap,
            obs_mixed: track(dev.alloc_zeroed_buffer(obs_cap * d * 2, Placement::Device)?),
            obs_k: track(dev.alloc_zeroed_buffer(obs_cap * kv_dim * 2, Placement::Device)?),
            obs_v: track(dev.alloc_zeroed_buffer(obs_cap * kv_dim * 2, Placement::Device)?),
            anchor_tok: track(dev.alloc_zeroed_buffer(4, Placement::Host)?),
            x_buf: track(dev.alloc_zeroed_buffer(block * d * 2, Placement::Device)?),
            carried_buf: track(dev.alloc_zeroed_buffer(block * d * 2, Placement::Device)?),
            res_buf: track(dev.alloc_zeroed_buffer(block * d * 2, Placement::Device)?),
            h_buf: track(dev.alloc_zeroed_buffer(block * d * 2, Placement::Device)?),
            q_buf: track(dev.alloc_zeroed_buffer(block * q_dim * 2, Placement::Device)?),
            k_blk_buf: track(dev.alloc_zeroed_buffer(block * kv_dim * 2, Placement::Device)?),
            v_blk_buf: track(dev.alloc_zeroed_buffer(block * kv_dim * 2, Placement::Device)?),
            attn_buf: track(dev.alloc_zeroed_buffer(block * q_dim * 2, Placement::Device)?),
            bidir_partial_o: track(dev.alloc_zeroed_buffer(
                block * q_dim * MTP_BIDIR_MAX_SPLITS * 4,
                Placement::Device,
            )?),
            bidir_partial_m: track(
                dev.alloc_zeroed_buffer(block * nh * MTP_BIDIR_MAX_SPLITS * 4, Placement::Device)?,
            ),
            bidir_partial_l: track(
                dev.alloc_zeroed_buffer(block * nh * MTP_BIDIR_MAX_SPLITS * 4, Placement::Device)?,
            ),
            o_buf: track(dev.alloc_zeroed_buffer(block * d * 2, Placement::Device)?),
            gate_buf: track(dev.alloc_zeroed_buffer(block * inter * 2, Placement::Device)?),
            up_buf: track(dev.alloc_zeroed_buffer(block * inter * 2, Placement::Device)?),
            mid_buf: track(dev.alloc_zeroed_buffer(block * inter * 2, Placement::Device)?),
            base_logits_bf16: track(
                dev.alloc_zeroed_buffer(max_draft * eff_vocab * 2, Placement::Device)?,
            ),
            newest_bf16: track(dev.alloc_zeroed_buffer(d * 2, Placement::Device)?),
            concat_ctx_bf16: track(
                dev.alloc_zeroed_buffer(max_draft * 2 * d * 2, Placement::Device)?,
            ),
            hidden_f32: track(
                dev.alloc_zeroed_buffer(max_draft * rnn_rows * 4, Placement::Device)?,
            ),
            prev_tok_u32: track(dev.alloc_zeroed_buffer(4, Placement::Host)?),
            rnn_state_bf16: track(dev.alloc_zeroed_buffer(rank * 2, Placement::Host)?),
            rnn_latent_bf16: track(dev.alloc_zeroed_buffer(rank * 2, Placement::Device)?),
            partial_val_f32: track(
                dev.alloc_zeroed_buffer(MTP_MARKOV_ARGMAX_TGS * 4, Placement::Device)?,
            ),
            partial_idx_u32: track(
                dev.alloc_zeroed_buffer(MTP_MARKOV_ARGMAX_TGS * 4, Placement::Device)?,
            ),
            out_tokens_u32: track(dev.alloc_zeroed_buffer(max_draft * 4, Placement::Host)?),
        };

        Ok(Self {
            cfg: mtp_cfg.clone(),
            n_heads: nh,
            n_kv_heads: nkv,
            head_dim: hd,
            inter_size: inter,
            eff_vocab,
            rms_eps: tc.rms_norm_eps,
            window_size,
            alpha,
            mask_embeds_block,
            final_norm,
            layers,
            head_dflare_norm,
            markov_w1,
            rnn_state_w,
            rnn_ctx_w,
            rnn_bias_f32,
            fold_weight,
            fold_bias,
            ctx_layers,
            last_taps_bf16,
            seen: 0,
            scratch,
            resident_bytes: total_bytes,
        })
    }

    pub(crate) const fn config(&self) -> &Inkling2MtpConfig {
        &self.cfg
    }

    pub(crate) const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub(crate) fn reset_context(&mut self) {
        self.seen = 0;
    }

    /// Appends `accepted_rows` (`1..=tap_stride`) of GPU-resident 4-layer taps
    /// (`[4, tap_stride, D]` BF16) into the 3-layer DFlare context KV cache in one GPU batch.
    pub(crate) fn observe_gpu(
        &mut self,
        model: &Inkling2Model<B>,
        all_taps_bf16: B::View<'_>,
        tap_stride: usize,
        accepted_rows: usize,
    ) -> Result<()> {
        if accepted_rows == 0 || accepted_rows > tap_stride {
            return Ok(());
        }
        let dev = model.device();
        let kernels = model.kernels();
        let mtp_k: &Inkling2MtpKernels<B> = model.mtp_kernels();
        let d = self.cfg.hidden_size;
        let kv_dim = self.n_kv_heads * self.head_dim;

        if accepted_rows > self.scratch.obs_cap {
            self.scratch.obs_mixed =
                dev.alloc_zeroed_buffer(accepted_rows * d * 2, Placement::Device)?;
            self.scratch.obs_k =
                dev.alloc_zeroed_buffer(accepted_rows * kv_dim * 2, Placement::Device)?;
            self.scratch.obs_v =
                dev.alloc_zeroed_buffer(accepted_rows * kv_dim * 2, Placement::Device)?;
            self.scratch.obs_cap = accepted_rows;
        }

        let mut batch = dev.begin_concurrent_batch(true)?;
        for (i, (layer, ctx)) in self.layers.iter().zip(self.ctx_layers.iter()).enumerate() {
            let skip = if layer.windowed {
                accepted_rows.saturating_sub(self.window_size)
            } else {
                0
            };
            let eff_rows = accepted_rows - skip;
            if eff_rows == 0 {
                continue;
            }
            mtp_k.dflare_mix_norm_bf16(
                &mut batch,
                B::reborrow(all_taps_bf16),
                layer.dflare_norm.view(),
                self.scratch.obs_mixed.slice(0, eff_rows * d * 2)?,
                InkMtpMixParams {
                    rows: eff_rows as u32,
                    tap_stride: tap_stride as u32,
                    row_offset: skip as u32,
                    hidden_dim: d as u32,
                    alpha: self.alpha[i],
                    eps: self.rms_eps,
                    pad: 0,
                },
            )?;
            batch.barrier()?;

            let mixed_v = self.scratch.obs_mixed.slice(0, eff_rows * d * 2)?;
            let k_v = self.scratch.obs_k.slice(0, eff_rows * kv_dim * 2)?;
            let v_v = self.scratch.obs_v.slice(0, eff_rows * kv_dim * 2)?;
            let lp = InkLinearParams {
                m: eff_rows as u32,
                n: kv_dim as u32,
                k: d as u32,
                pad: 0,
            };
            kernels.bf16_linear_bf16(
                &mut batch,
                B::reborrow(mixed_v),
                layer.wk_ctx.view(),
                B::reborrow(k_v),
                lp,
            )?;
            kernels.bf16_linear_bf16(
                &mut batch,
                mixed_v,
                layer.wv_ctx.view(),
                B::reborrow(v_v),
                lp,
            )?;
            batch.barrier()?;

            mtp_k.head_norm_rope_bf16(
                &mut batch,
                B::reborrow(k_v),
                layer.k_norm_ctx.view(),
                B::reborrow(k_v),
                InkMtpRopeParams {
                    rows: eff_rows as u32,
                    n_heads: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    pos_offset: (self.seen + skip) as u32,
                    eps: self.rms_eps,
                    rope_theta: self.cfg.rope_theta,
                },
            )?;
            batch.barrier()?;

            mtp_k.ctx_append_bf16(
                &mut batch,
                k_v,
                v_v,
                ctx.k.view(),
                ctx.v.view(),
                InkMtpCtxAppendParams {
                    rows: eff_rows as u32,
                    n_kv_heads: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    start_pos: (self.seen + skip) as u32,
                    ring_cap: if ctx.windowed { ctx.cap as u32 } else { 0 },
                    max_cap: ctx.cap as u32,
                },
            )?;
            batch.barrier()?;
        }

        // Capture newest accepted row's 4 taps `[4, 1, D]` BF16 for `markov_head`
        let plane_bytes = tap_stride * d * 2;
        let last_row_off = (accepted_rows - 1) * d * 2;
        let row_f32_count = d / 2; // copy 2 bf16s as 1 u32/f32 via `copy_f32`!
        for t in 0..4 {
            let src = all_taps_bf16.subslice(t * plane_bytes + last_row_off, d * 2)?;
            let dst = self.last_taps_bf16.slice(t * d * 2, d * 2)?;
            kernels.copy_f32(&mut batch, src, dst, row_f32_count)?;
        }
        batch.commit_and_wait()?;
        self.seen += accepted_rows;
        Ok(())
    }

    /// Drafts `count` (`1..=block_size - 1`) speculative follow-up tokens in ONE GPU batch.
    pub(crate) fn propose(
        &mut self,
        model: &Inkling2Model<B>,
        anchor_token: u32,
        count: usize,
    ) -> Result<Vec<u32>> {
        let block = self.cfg.block_size;
        let k_steps = count.min(block - 1);
        if k_steps == 0 || self.seen == 0 {
            return Ok(Vec::new());
        }

        let dev = model.device();
        let kernels = model.kernels();
        let mtp_k = model.mtp_kernels();
        let d = self.cfg.hidden_size;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let inter = self.inter_size;
        let rank = self.cfg.markov_rank;
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();

        self.scratch.anchor_tok.write_slice(&[anchor_token])?;
        self.scratch.prev_tok_u32.write_slice(&[anchor_token])?;
        let zero_state = vec![0u16; rank];
        self.scratch.rnn_state_bf16.write_slice(&zero_state)?;

        let mut batch = dev.begin_concurrent_batch(true)?;

        // 1. Assemble full bidirectional block input `x[block, D] = [embed_norm(anchor), mask_embed
        //    * 7]`
        model.weights().embed_norm_bf16(
            &mut batch,
            kernels,
            self.scratch.anchor_tok.view(),
            self.scratch.x_buf.slice(0, d * 2)?,
            1,
            self.rms_eps,
        )?;
        kernels.copy_f32(
            &mut batch,
            self.mask_embeds_block.view(),
            self.scratch.x_buf.slice(d * 2, (block - 1) * d * 2)?,
            ((block - 1) * d) / 2,
        )?;
        batch.barrier()?;

        // 2. Three bidirectional DFlare layers over full block (`M = 8` -> Metal 4 NAX!)
        for (i, (layer, ctx)) in self.layers.iter().zip(self.ctx_layers.iter()).enumerate() {
            let res_opt = (i > 0).then(|| self.scratch.res_buf.view());
            mtp_k.add_norm_bf16(
                &mut batch,
                self.scratch.x_buf.view(),
                res_opt,
                layer.input_norm.view(),
                self.scratch.carried_buf.view(),
                self.scratch.h_buf.view(),
                block,
                d,
                self.rms_eps,
            )?;
            batch.barrier()?;

            // Concurrent Q/K/V projections (`M = 8` NAX)
            kernels.bf16_linear_bf16(
                &mut batch,
                self.scratch.h_buf.view(),
                layer.wq.view(),
                self.scratch.q_buf.view(),
                InkLinearParams {
                    m: block as u32,
                    n: q_dim as u32,
                    k: d as u32,
                    pad: 0,
                },
            )?;
            let kv_lp = InkLinearParams {
                m: block as u32,
                n: kv_dim as u32,
                k: d as u32,
                pad: 0,
            };
            kernels.bf16_linear_bf16(
                &mut batch,
                self.scratch.h_buf.view(),
                layer.wk.view(),
                self.scratch.k_blk_buf.view(),
                kv_lp,
            )?;
            kernels.bf16_linear_bf16(
                &mut batch,
                self.scratch.h_buf.view(),
                layer.wv.view(),
                self.scratch.v_blk_buf.view(),
                kv_lp,
            )?;
            batch.barrier()?;

            // Concurrent Q/K per-head norm + NeoX RoPE at `pos = seen`
            mtp_k.head_norm_rope_bf16(
                &mut batch,
                self.scratch.q_buf.view(),
                layer.q_norm.view(),
                self.scratch.q_buf.view(),
                InkMtpRopeParams {
                    rows: block as u32,
                    n_heads: self.n_heads as u32,
                    head_dim: self.head_dim as u32,
                    pos_offset: self.seen as u32,
                    eps: self.rms_eps,
                    rope_theta: self.cfg.rope_theta,
                },
            )?;
            mtp_k.head_norm_rope_bf16(
                &mut batch,
                self.scratch.k_blk_buf.view(),
                layer.k_norm.view(),
                self.scratch.k_blk_buf.view(),
                InkMtpRopeParams {
                    rows: block as u32,
                    n_heads: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    pos_offset: self.seen as u32,
                    eps: self.rms_eps,
                    rope_theta: self.cfg.rope_theta,
                },
            )?;
            batch.barrier()?;

            // Bidirectional GQA attending to `[context_kv, block_kv]`
            // (automatically uses GQA 3:1 lockstep L1 sharing + Split-KV when `ctx_len >= 256`).
            let ctx_len = self.seen.min(ctx.cap);
            let ctx_start_pos = self.seen.saturating_sub(ctx_len);
            mtp_k.bidir_gqa_dispatch_bf16(
                &mut batch,
                self.scratch.q_buf.view(),
                ctx.k.view(),
                ctx.v.view(),
                self.scratch.k_blk_buf.view(),
                self.scratch.v_blk_buf.view(),
                self.scratch.bidir_partial_o.view(),
                self.scratch.bidir_partial_m.view(),
                self.scratch.bidir_partial_l.view(),
                self.scratch.attn_buf.view(),
                InkMtpBidirAttnParams {
                    block_len: block as u32,
                    ctx_len: ctx_len as u32,
                    ctx_start_pos: ctx_start_pos as u32,
                    ring_cap: if ctx.windowed { ctx.cap as u32 } else { 0 },
                    n_heads: self.n_heads as u32,
                    n_kv_heads: self.n_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                    scale,
                },
            )?;
            batch.barrier()?;

            // Output projection -> residual add + post_attention_layernorm
            kernels.bf16_linear_bf16(
                &mut batch,
                self.scratch.attn_buf.view(),
                layer.wo.view(),
                self.scratch.o_buf.view(),
                InkLinearParams {
                    m: block as u32,
                    n: d as u32,
                    k: q_dim as u32,
                    pad: 0,
                },
            )?;
            batch.barrier()?;

            mtp_k.add_norm_bf16(
                &mut batch,
                self.scratch.o_buf.view(),
                Some(self.scratch.carried_buf.view()),
                layer.post_attn_norm.view(),
                self.scratch.res_buf.view(),
                self.scratch.h_buf.view(),
                block,
                d,
                self.rms_eps,
            )?;
            batch.barrier()?;

            // Dense SwiGLU MLP (`M = 8` NAX, concurrent gate & up)
            let mlp_lp = InkLinearParams {
                m: block as u32,
                n: inter as u32,
                k: d as u32,
                pad: 0,
            };
            kernels.bf16_linear_bf16(
                &mut batch,
                self.scratch.h_buf.view(),
                layer.w_gate.view(),
                self.scratch.gate_buf.view(),
                mlp_lp,
            )?;
            kernels.bf16_linear_bf16(
                &mut batch,
                self.scratch.h_buf.view(),
                layer.w_up.view(),
                self.scratch.up_buf.view(),
                mlp_lp,
            )?;
            batch.barrier()?;

            mtp_k.swiglu_bf16(
                &mut batch,
                self.scratch.gate_buf.view(),
                self.scratch.up_buf.view(),
                self.scratch.mid_buf.view(),
                block * inter,
            )?;
            batch.barrier()?;

            kernels.bf16_linear_bf16(
                &mut batch,
                self.scratch.mid_buf.view(),
                layer.w_down.view(),
                self.scratch.x_buf.view(),
                InkLinearParams {
                    m: block as u32,
                    n: d as u32,
                    k: inter as u32,
                    pad: 0,
                },
            )?;
            batch.barrier()?;
        }

        // 3. Final norm -> slice rows `1..1+k_steps`
        mtp_k.add_norm_bf16(
            &mut batch,
            self.scratch.x_buf.view(),
            Some(self.scratch.res_buf.view()),
            self.final_norm.view(),
            self.scratch.carried_buf.view(),
            self.scratch.h_buf.view(),
            block,
            d,
            self.rms_eps,
        )?;
        batch.barrier()?;

        let x_out_v = self.scratch.h_buf.slice(d * 2, k_steps * d * 2)?;

        // 4. Parallel base unembed (`[k_steps, eff_vocab]` BF16 via NAX) + `newest` mix + `hidden`
        model.weights().lm_head_bf16(
            &mut batch,
            kernels,
            B::reborrow(x_out_v),
            self.scratch
                .base_logits_bf16
                .slice(0, k_steps * self.eff_vocab * 2)?,
            k_steps,
        )?;
        mtp_k.dflare_mix_norm_bf16(
            &mut batch,
            self.last_taps_bf16.view(),
            self.head_dflare_norm.view(),
            self.scratch.newest_bf16.view(),
            InkMtpMixParams {
                rows: 1,
                tap_stride: 1,
                row_offset: 0,
                hidden_dim: d as u32,
                alpha: self.alpha[3],
                eps: self.rms_eps,
                pad: 0,
            },
        )?;
        batch.barrier()?;

        mtp_k.concat_ctx_bf16(
            &mut batch,
            x_out_v,
            self.scratch.newest_bf16.view(),
            self.scratch.concat_ctx_bf16.slice(0, k_steps * 2 * d * 2)?,
            k_steps,
            d,
        )?;
        batch.barrier()?;

        let rnn_rows = 3 * rank;
        kernels.bf16_linear_f32(
            &mut batch,
            self.scratch.concat_ctx_bf16.slice(0, k_steps * 2 * d * 2)?,
            self.rnn_ctx_w.view(),
            self.scratch.hidden_f32.slice(0, k_steps * rnn_rows * 4)?,
            InkLinearParams {
                m: k_steps as u32,
                n: rnn_rows as u32,
                k: (2 * d) as u32,
                pad: 0,
            },
        )?;
        batch.barrier()?;

        mtp_k.add_bias_f32(
            &mut batch,
            self.scratch.hidden_f32.slice(0, k_steps * rnn_rows * 4)?,
            self.rnn_bias_f32.view(),
            k_steps,
            rnn_rows,
        )?;
        batch.barrier()?;

        // 5. Sequential Markov-RNN + fused folded-unembed GPU argmax (ALL steps in ONE batch!)
        for step in 0..k_steps {
            let mp = InkMtpMarkovParams {
                step: step as u32,
                vocab_size: self.eff_vocab as u32,
                rank: rank as u32,
                num_tgs: MTP_MARKOV_ARGMAX_TGS as u32,
            };
            mtp_k.rnn_step_bf16(
                &mut batch,
                self.scratch.prev_tok_u32.view(),
                self.markov_w1.view(),
                self.rnn_state_w.view(),
                self.scratch.hidden_f32.view(),
                self.scratch.rnn_state_bf16.view(),
                self.scratch.rnn_latent_bf16.view(),
                mp,
            )?;
            batch.barrier()?;
            mtp_k.markov_argmax_stage1_bf16(
                &mut batch,
                self.scratch.base_logits_bf16.view(),
                self.fold_bias.view(),
                self.fold_weight.view(),
                self.scratch.rnn_latent_bf16.view(),
                self.scratch.partial_val_f32.view(),
                self.scratch.partial_idx_u32.view(),
                mp,
            )?;
            batch.barrier()?;
            mtp_k.markov_argmax_stage2_u32(
                &mut batch,
                self.scratch.partial_val_f32.view(),
                self.scratch.partial_idx_u32.view(),
                self.scratch.prev_tok_u32.view(),
                self.scratch.out_tokens_u32.view(),
                mp,
            )?;
            batch.barrier()?;
        }

        batch.commit_and_wait()?;
        Ok(self
            .scratch
            .out_tokens_u32
            .as_typed_slice::<u32>(k_steps)?
            .to_vec())
    }
}
