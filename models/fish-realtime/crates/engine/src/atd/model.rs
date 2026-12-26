//! GPU-resident Fish Audio Realtime1-Mini-ATD model (`0.6B AudioEncoder + 32L 4B Hybrid GDN/GQA`)
//! built on `tensa-core`, `qwen4-rs-backend`, and `fish-audio-encoder` (`clade:RFC-134`).

use std::{path::Path, sync::Arc};

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_qwen4_backend::{EmbedParams, GdnParams, QsaParams, Qwen4Kernels};

use crate::{
    atd::{
        config::{FishAtdConfig, FishAtdTextConfig},
        error::{FishAtdError, Result},
    },
    audio_encoder::{
        FishAudioBackend, FishAudioEncoder, FishAudioKernels, FishLinear, load_bf16_tensor,
    },
};

/// Tokens stepped per 320 ms ATD chunk (`[prev/slot, audio_start, 4*audio_pad, audio_end, state]`).
pub const CHUNK_TOKENS: usize = 8;

/// Per-layer Gated DeltaNet weights (`linear_attention`).
#[derive(Debug)]
struct AtdGdn<B: Backend> {
    /// Fused `[in_proj_qkv (8192), in_proj_z (4096), in_proj_b (32), in_proj_a (32)]`.
    in_proj: FishLinear<B>,
    conv_w: B::Buffer,
    a_log: B::Buffer,
    dt_bias: B::Buffer,
    norm_w: B::Buffer,
    out_proj: FishLinear<B>,
}

/// Per-layer GQA Full-Attention weights (`full_attention`).
#[derive(Debug)]
struct AtdGqa<B: Backend> {
    /// Fused `[q_proj (hq*d*2), k_proj (hk*d), v_proj (hk*d)]`.
    in_proj: FishLinear<B>,
    q_norm: B::Buffer,
    k_norm: B::Buffer,
    o_proj: FishLinear<B>,
}

#[derive(Debug)]
enum AtdMixer<B: Backend> {
    Gdn(AtdGdn<B>),
    Gqa(AtdGqa<B>),
}

/// Single hybrid ATD decoder layer (GDN or GQA + Dense SwiGLU MLP).
#[derive(Debug)]
struct AtdDecoderLayer<B: Backend> {
    input_ln: B::Buffer,
    mixer: AtdMixer<B>,
    post_attn_ln: B::Buffer,
    /// Fused `[gate_proj (intermediate), up_proj (intermediate)]`.
    gate_up: FishLinear<B>,
    down_proj: FishLinear<B>,
}

/// Per-layer persistent Gated DeltaNet recurrent + causal conv state.
#[derive(Debug)]
struct GdnLayerState<B: Backend> {
    /// Ping-pong causal conv states `[conv_k - 1, conv_dim]` (BF16).
    conv_states: [B::Buffer; 2],
    /// Current active conv buffer index (`0` or `1`).
    cur_conv: usize,
    /// In-place FP32 recurrent state `[hv, dv, dk]`.
    rec_state: B::Buffer,
}

/// Per-layer persistent GQA KV cache.
#[derive(Debug)]
struct GqaLayerCache<B: Backend> {
    /// `[hk, max_ctx, head_dim]` BF16.
    k_cache: B::Buffer,
    /// `[hk, max_ctx, head_dim]` BF16.
    v_cache: B::Buffer,
}

/// Persistent GPU cache for one streaming ATD call (up to `max_chunks * 8` tokens).
#[derive(Debug)]
pub struct AtdCache<B: Backend> {
    gdn_states: Vec<Option<GdnLayerState<B>>>,
    gqa_caches: Vec<Option<GqaLayerCache<B>>>,
    max_ctx: usize,
    seq_len: usize,
    /// Reusable chunk scratch buffers (zero per-chunk GPU allocations!).
    hidden: B::Buffer,
    norm_buf: B::Buffer,
    gdn_proj: B::Buffer,
    gdn_q: B::Buffer,
    gdn_k: B::Buffer,
    gdn_v: B::Buffer,
    gdn_g: B::Buffer,
    gdn_beta: B::Buffer,
    gdn_y: B::Buffer,
    gdn_gated: B::Buffer,
    gqa_proj: B::Buffer,
    gqa_q: B::Buffer,
    gqa_gated: B::Buffer,
    mlp_gate_up: B::Buffer,
    mlp_act: B::Buffer,
    attn_out: B::Buffer,
    final_norm_last: B::Buffer,
    turn_logits_bf16: B::Buffer,
    ids_buf: B::Buffer,
}

impl<B: Backend> AtdCache<B> {
    /// Allocates a fresh persistent GPU cache for one ATD streaming session.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, text_cfg: &FishAtdTextConfig, max_chunks: usize) -> Result<Self> {
        let max_ctx =
            max_chunks
                .checked_mul(CHUNK_TOKENS)
                .ok_or_else(|| FishAtdError::InvalidArg {
                    field: "max_chunks",
                    reason: "max_ctx overflow".to_owned(),
                })?;
        let d = text_cfg.hidden_size;
        let hk_gdn = text_cfg.linear_num_key_heads;
        let hv_gdn = text_cfg.linear_num_value_heads;
        let hd_gdn = text_cfg.linear_key_head_dim;
        let conv_k = text_cfg.linear_conv_kernel_dim;
        let conv_dim = (2 * hk_gdn + hv_gdn) * hd_gdn;
        let gdn_in_stride = conv_dim + hv_gdn * hd_gdn + 2 * hv_gdn;

        let hq = text_cfg.num_attention_heads;
        let hk = text_cfg.num_key_value_heads;
        let head_dim = text_cfg.head_dim;
        let gqa_in_stride = hq * head_dim * 2 + 2 * hk * head_dim;
        let inter = text_cfg.intermediate_size;

        let mut gdn_states = Vec::with_capacity(text_cfg.num_hidden_layers);
        let mut gqa_caches = Vec::with_capacity(text_cfg.num_hidden_layers);
        let conv_bytes = (conv_k - 1) * conv_dim * 2;
        let rec_bytes = hv_gdn * hd_gdn * hd_gdn * 4;
        let kv_bytes = hk * max_ctx * head_dim * 2;

        for lt in &text_cfg.layer_types {
            if lt == "linear_attention" {
                gdn_states.push(Some(GdnLayerState {
                    conv_states: [
                        dev.alloc_zeroed_buffer(conv_bytes, Placement::Device)?,
                        dev.alloc_zeroed_buffer(conv_bytes, Placement::Device)?,
                    ],
                    cur_conv: 0,
                    rec_state: dev.alloc_zeroed_buffer(rec_bytes, Placement::Device)?,
                }));
                gqa_caches.push(None);
            } else {
                gdn_states.push(None);
                gqa_caches.push(Some(GqaLayerCache {
                    k_cache: dev.alloc_buffer(kv_bytes, Placement::Device)?,
                    v_cache: dev.alloc_buffer(kv_bytes, Placement::Device)?,
                }));
            }
        }

        let s = CHUNK_TOKENS;
        Ok(Self {
            gdn_states,
            gqa_caches,
            max_ctx,
            seq_len: 0,
            hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            norm_buf: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            gdn_proj: dev.alloc_buffer(s * gdn_in_stride * 2, Placement::Device)?,
            gdn_q: dev.alloc_buffer(s * hk_gdn * hd_gdn * 2, Placement::Device)?,
            gdn_k: dev.alloc_buffer(s * hk_gdn * hd_gdn * 2, Placement::Device)?,
            gdn_v: dev.alloc_buffer(s * hv_gdn * hd_gdn * 2, Placement::Device)?,
            gdn_g: dev.alloc_buffer(s * hv_gdn * 4, Placement::Device)?,
            gdn_beta: dev.alloc_buffer(s * hv_gdn * 4, Placement::Device)?,
            gdn_y: dev.alloc_buffer(s * hv_gdn * hd_gdn * 2, Placement::Device)?,
            gdn_gated: dev.alloc_buffer(s * hv_gdn * hd_gdn * 2, Placement::Device)?,
            gqa_proj: dev.alloc_buffer(s * gqa_in_stride * 2, Placement::Device)?,
            gqa_q: dev.alloc_buffer(s * hq * head_dim * 2, Placement::Device)?,
            gqa_gated: dev.alloc_buffer(s * hq * head_dim * 2, Placement::Device)?,
            mlp_gate_up: dev.alloc_buffer(s * 2 * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            final_norm_last: dev.alloc_buffer(d * 2, Placement::Device)?,
            turn_logits_bf16: dev.alloc_buffer(8 * 2, Placement::Host)?,
            ids_buf: dev.device_buffer_from_slice(&vec![0u32; s])?,
        })
    }

    /// Resets all recurrent/conv states and KV offset back to 0.
    ///
    /// # Errors
    ///
    /// Propagates GPU zero-fill errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        self.seq_len = 0;
        for state in self.gdn_states.iter_mut().flatten() {
            state.cur_conv = 0;
            let conv_bytes = state.conv_states[0].len_bytes();
            let rec_bytes = state.rec_state.len_bytes();
            state.conv_states[0] = dev.alloc_zeroed_buffer(conv_bytes, Placement::Device)?;
            state.conv_states[1] = dev.alloc_zeroed_buffer(conv_bytes, Placement::Device)?;
            state.rec_state = dev.alloc_zeroed_buffer(rec_bytes, Placement::Device)?;
        }
        Ok(())
    }

    /// Number of tokens currently cached in this session (`chunks * 8`).
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum cached token capacity (`max_chunks * 8`).
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }
}

/// GPU-resident Fish Audio Realtime1-Mini-ATD model (shared across concurrent sessions).
#[derive(Debug)]
pub struct FishAtdModel<B: Backend> {
    dev: Arc<B>,
    config: FishAtdConfig,
    audio_kernels: FishAudioKernels<B>,
    qwen_kernels: Qwen4Kernels<B>,
    audio_encoder: FishAudioEncoder<B>,
    embed_tokens: FishLinear<B>,
    layers: Vec<AtdDecoderLayer<B>>,
    final_norm: B::Buffer,
    /// Pre-gathered 8 turn-token rows `[8, hidden_size]` (BF16) for < 0.02 ms 8-way head
    /// projection.
    turn_head_w: B::Buffer,
    /// Dummy 4-byte buffer bound for zero-bias BF16 projections.
    dummy_buf: B::Buffer,
    /// Static GPU index buffers `[2, 3, 4, 5]` and `[frame_lo..frame_hi]` for audio splice.
    audio_dst_rows: B::Buffer,
    audio_src_rows: B::Buffer,
    memory_bytes: usize,
    _residency: B::Residency,
}

impl<B: FishAudioBackend> FishAtdModel<B> {
    /// Loads `fishaudio/realtime1-mini-atd` (BF16 or MLX affine Q4/Q8) from a local directory.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError`] if config or safetensors weights are missing or GPU load fails.
    pub fn load(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        let config = FishAtdConfig::load_from_dir(model_dir)?;
        let repo = SafetensorsRepo::open(model_dir)?;
        let audio_kernels = FishAudioKernels::load(dev.as_ref())?;
        let qwen_kernels = Qwen4Kernels::load(dev.as_ref())?;

        let audio_encoder = FishAudioEncoder::load(
            dev.as_ref(),
            &repo,
            config.audio_encoder_config.clone(),
            "audio_encoder",
        )?;

        let tc = &config.text_config;
        let d = tc.hidden_size;
        let add_one = tc.layernorm_zero_centered_gamma;
        let lm_pfx = "model.language_model";

        let embed_tokens = FishLinear::load(
            dev.as_ref(),
            &repo,
            &format!("{lm_pfx}.embed_tokens"),
            tc.vocab_size,
            d,
        )?;
        let final_norm =
            repo.load_bf16_norm_weight(dev.as_ref(), &format!("{lm_pfx}.norm.weight"), add_one)?;

        let hk_gdn = tc.linear_num_key_heads;
        let hv_gdn = tc.linear_num_value_heads;
        let hd_gdn = tc.linear_key_head_dim;
        let qkv_dim = (2 * hk_gdn + hv_gdn) * hd_gdn;
        let z_dim = hv_gdn * hd_gdn;

        let hq = tc.num_attention_heads;
        let hk = tc.num_key_value_heads;
        let head_dim = tc.head_dim;
        let q_out = hq * head_dim * if tc.attn_output_gate { 2 } else { 1 };
        let kv_out = hk * head_dim;
        let inter = tc.intermediate_size;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for (i, layer_type) in tc.layer_types.iter().enumerate().take(tc.num_hidden_layers) {
            let lp = format!("{lm_pfx}.layers.{i}");
            let input_ln = repo.load_bf16_norm_weight(
                dev.as_ref(),
                &format!("{lp}.input_layernorm.weight"),
                add_one,
            )?;
            let post_attn_ln = repo.load_bf16_norm_weight(
                dev.as_ref(),
                &format!("{lp}.post_attention_layernorm.weight"),
                add_one,
            )?;

            let mixer = if layer_type == "linear_attention" {
                let gp = format!("{lp}.linear_attn");
                let in_proj = FishLinear::load_fused_concat(
                    dev.as_ref(),
                    &repo,
                    &[
                        (&format!("{gp}.in_proj_qkv"), qkv_dim),
                        (&format!("{gp}.in_proj_z"), z_dim),
                        (&format!("{gp}.in_proj_b"), hv_gdn),
                        (&format!("{gp}.in_proj_a"), hv_gdn),
                    ],
                    d,
                )?;
                let conv_w = load_bf16_tensor(dev.as_ref(), &repo, &format!("{gp}.conv1d.weight"))?;
                let a_log = repo.load_f32_buffer(dev.as_ref(), &format!("{gp}.A_log"))?;
                let dt_bias = load_bf16_tensor(dev.as_ref(), &repo, &format!("{gp}.dt_bias"))?;
                // `Qwen3_5RMSNormGated` uses unit-centered gamma directly (never 1 + w).
                let norm_w =
                    repo.load_bf16_norm_weight(dev.as_ref(), &format!("{gp}.norm.weight"), false)?;
                let out_proj =
                    FishLinear::load(dev.as_ref(), &repo, &format!("{gp}.out_proj"), d, z_dim)?;
                AtdMixer::Gdn(AtdGdn {
                    in_proj,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                })
            } else {
                let ap = format!("{lp}.self_attn");
                let in_proj = FishLinear::load_fused_concat(
                    dev.as_ref(),
                    &repo,
                    &[
                        (&format!("{ap}.q_proj"), q_out),
                        (&format!("{ap}.k_proj"), kv_out),
                        (&format!("{ap}.v_proj"), kv_out),
                    ],
                    d,
                )?;
                let q_norm = repo.load_bf16_norm_weight(
                    dev.as_ref(),
                    &format!("{ap}.q_norm.weight"),
                    add_one,
                )?;
                let k_norm = repo.load_bf16_norm_weight(
                    dev.as_ref(),
                    &format!("{ap}.k_norm.weight"),
                    add_one,
                )?;
                let o_proj = FishLinear::load(
                    dev.as_ref(),
                    &repo,
                    &format!("{ap}.o_proj"),
                    d,
                    hq * head_dim,
                )?;
                AtdMixer::Gqa(AtdGqa {
                    in_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                })
            };

            let mp = format!("{lp}.mlp");
            let gate_up = FishLinear::load_fused_concat(
                dev.as_ref(),
                &repo,
                &[
                    (&format!("{mp}.gate_proj"), inter),
                    (&format!("{mp}.up_proj"), inter),
                ],
                d,
            )?;
            let down_proj =
                FishLinear::load(dev.as_ref(), &repo, &format!("{mp}.down_proj"), d, inter)?;

            layers.push(AtdDecoderLayer {
                input_ln,
                mixer,
                post_attn_ln,
                gate_up,
                down_proj,
            });
        }

        let dummy_buf = dev.alloc_zeroed_buffer(4, Placement::Device)?;
        // Pre-materialize the 8 turn-token rows `[8, D]` in BF16 on GPU from `embed_tokens`
        // (supports both BF16 and MLX quantized embedding tables seamlessly!).
        let turn_ids_buf = dev.buffer_from_slice(&config.turn_detection.turn_token_ids)?;
        let turn_head_w = dev.alloc_buffer(8 * d * 2, Placement::Device)?;
        {
            let mut batch = dev.begin_batch()?;
            Self::encode_embed_lookup(
                &qwen_kernels,
                &audio_kernels,
                &dummy_buf,
                &embed_tokens,
                &mut batch,
                turn_ids_buf.view(),
                turn_head_w.view(),
                8,
                d as u32,
            )?;
            batch.commit_and_wait()?;
        }

        let [frame_lo, frame_hi] = config.turn_detection.chunk_encoder_frames;
        let audio_slots = frame_hi - frame_lo;
        let dst_rows: Vec<u32> = (0..audio_slots).map(|i| (2 + i) as u32).collect();
        let src_rows: Vec<u32> = (frame_lo..frame_hi).map(|i| i as u32).collect();
        let audio_dst_rows = dev.device_buffer_from_slice(&dst_rows)?;
        let audio_src_rows = dev.device_buffer_from_slice(&src_rows)?;

        let mut memory_bytes = audio_encoder.memory_bytes()
            + embed_tokens.memory_bytes()
            + final_norm.len_bytes()
            + turn_head_w.len_bytes();
        for l in &layers {
            memory_bytes += l.input_ln.len_bytes()
                + l.post_attn_ln.len_bytes()
                + l.gate_up.memory_bytes()
                + l.down_proj.memory_bytes();
            memory_bytes += match &l.mixer {
                AtdMixer::Gdn(g) => {
                    g.in_proj.memory_bytes()
                        + g.conv_w.len_bytes()
                        + g.a_log.len_bytes()
                        + g.dt_bias.len_bytes()
                        + g.norm_w.len_bytes()
                        + g.out_proj.memory_bytes()
                }
                AtdMixer::Gqa(q) => {
                    q.in_proj.memory_bytes()
                        + q.q_norm.len_bytes()
                        + q.k_norm.len_bytes()
                        + q.o_proj.memory_bytes()
                }
            };
        }

        let mut weight_bufs: Vec<&B::Buffer> = Vec::with_capacity(512);
        audio_encoder.collect_weight_buffers(&mut weight_bufs);
        embed_tokens.collect_buffers(&mut weight_bufs);
        weight_bufs.push(&final_norm);
        weight_bufs.push(&turn_head_w);
        for l in &layers {
            weight_bufs.push(&l.input_ln);
            weight_bufs.push(&l.post_attn_ln);
            l.gate_up.collect_buffers(&mut weight_bufs);
            l.down_proj.collect_buffers(&mut weight_bufs);
            match &l.mixer {
                AtdMixer::Gdn(g) => {
                    g.in_proj.collect_buffers(&mut weight_bufs);
                    weight_bufs.push(&g.conv_w);
                    weight_bufs.push(&g.a_log);
                    weight_bufs.push(&g.dt_bias);
                    weight_bufs.push(&g.norm_w);
                    g.out_proj.collect_buffers(&mut weight_bufs);
                }
                AtdMixer::Gqa(q) => {
                    q.in_proj.collect_buffers(&mut weight_bufs);
                    weight_bufs.push(&q.q_norm);
                    weight_bufs.push(&q.k_norm);
                    q.o_proj.collect_buffers(&mut weight_bufs);
                }
            }
        }
        let residency = dev.wire_buffers(&weight_bufs)?;

        Ok(Self {
            dev,
            config,
            audio_kernels,
            qwen_kernels,
            audio_encoder,
            embed_tokens,
            layers,
            final_norm,
            turn_head_w,
            dummy_buf,
            audio_dst_rows,
            audio_src_rows,
            memory_bytes,
            _residency: residency,
        })
    }

    /// Returns the shared GPU device context.
    #[must_use]
    pub fn device(&self) -> &Arc<B> {
        &self.dev
    }

    /// Returns the model configuration.
    #[must_use]
    pub const fn config(&self) -> &FishAtdConfig {
        &self.config
    }

    /// Approximate GPU memory footprint of loaded weights in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Allocates a new persistent [`AtdCache`] for a streaming call.
    ///
    /// # Errors
    ///
    /// Propagates cache allocation errors.
    pub fn new_cache(&self, max_chunks: usize) -> Result<AtdCache<B>> {
        AtdCache::new(self.dev.as_ref(), &self.config.text_config, max_chunks)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_embed_lookup(
        qwen_kernels: &Qwen4Kernels<B>,
        audio_kernels: &FishAudioKernels<B>,
        dummy_buf: &B::Buffer,
        embed: &FishLinear<B>,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
    ) -> Result<()> {
        match embed {
            FishLinear::Bf16 { weight, .. } => {
                audio_kernels.gather_rows(batch, weight.view(), token_ids, out, s, d)?;
            }
            FishLinear::Quant { weight, .. } => {
                qwen_kernels.embedding_tile(
                    batch,
                    token_ids,
                    weight.w_q.view(),
                    weight.scales.view(),
                    weight.biases.view(),
                    out,
                    EmbedParams {
                        s,
                        d,
                        hc: 1,
                        bits: weight.bits,
                        g: weight.group_size,
                    },
                )?;
                let _ = dummy_buf;
            }
        }
        Ok(())
    }

    /// Runs one 320 ms chunk forward pass (`300` mel frames -> `4` audio slots + `8` tokens ->
    /// 8-class turn logits) updating `cache` in place.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError`] if `cache` capacity is exceeded, GPU execution fails, or logits
    /// contain non-finite values.
    pub fn forward_chunk(
        &self,
        cache: &mut AtdCache<B>,
        input_ids: [u32; CHUNK_TOKENS],
        mel_window: &[f32],
    ) -> Result<[f32; 8]> {
        if cache.seq_len + CHUNK_TOKENS > cache.max_ctx {
            return Err(FishAtdError::SessionState(format!(
                "ATD cache overflow: seq_len={} + {} > max_ctx={}",
                cache.seq_len, CHUNK_TOKENS, cache.max_ctx
            )));
        }

        // 1. Encode 300-frame causal mel window -> [39, 2560] BF16 on GPU.
        let enc_frames = self.config.turn_detection.chunk_frames;
        let encoded = self.audio_encoder.encode_mel_segments(
            self.dev.as_ref(),
            &self.audio_kernels,
            &self.qwen_kernels,
            mel_window,
            &[enc_frames],
        )?;

        let tc = &self.config.text_config;
        let d = tc.hidden_size as u32;
        let s = CHUNK_TOKENS as u32;
        let hk_gdn = tc.linear_num_key_heads as u32;
        let hv_gdn = tc.linear_num_value_heads as u32;
        let hd_gdn = tc.linear_key_head_dim as u32;
        let conv_k = tc.linear_conv_kernel_dim as u32;
        let qkv_dim = (2 * hk_gdn + hv_gdn) * hd_gdn;
        let z_dim = hv_gdn * hd_gdn;
        let gdn_params = GdnParams {
            s,
            hk: hk_gdn,
            hv: hv_gdn,
            d: hd_gdn,
            conv_k,
            in_stride: qkv_dim + z_dim + 2 * hv_gdn,
            z_off: qkv_dim,
            b_off: qkv_dim + z_dim,
            a_off: qkv_dim + z_dim + hv_gdn,
            use_sigmoid: 0,
            eps: tc.rms_norm_eps,
        };

        let hq = tc.num_attention_heads as u32;
        let hk = tc.num_key_value_heads as u32;
        let head_dim = tc.head_dim as u32;
        let rotary_dim =
            ((head_dim as f32) * tc.rope_parameters.partial_rotary_factor).round() as u32;
        let q_out = hq * head_dim * 2;
        let kv_out = hk * head_dim;
        let qsa_params = QsaParams {
            s,
            hq,
            hk,
            d: head_dim,
            in_stride: q_out + 2 * kv_out,
            k_off: q_out,
            v_off: q_out + kv_out,
            rotary_dim,
            offset: cache.seq_len as u32,
            max_ctx: cache.max_ctx as u32,
            eps: tc.rms_norm_eps,
            log_theta_inv: -2.0 * tc.rope_parameters.rope_theta.log2() / (rotary_dim as f32),
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        let inter = tc.intermediate_size as u32;

        self.dev
            .write_device_slice(&mut cache.ids_buf, &input_ids)?;
        let mut batch = self.dev.begin_batch()?;

        // 2. Embed 8 chunk tokens and splice the 4 encoded audio frames [35..39] into slots 2..6.
        Self::encode_embed_lookup(
            &self.qwen_kernels,
            &self.audio_kernels,
            &self.dummy_buf,
            &self.embed_tokens,
            &mut batch,
            cache.ids_buf.view(),
            cache.hidden.view(),
            s,
            d,
        )?;
        batch.barrier()?;

        let audio_slots = self.config.turn_detection.audio_slots_per_chunk as u32;
        self.audio_kernels.splice_rows(
            &mut batch,
            cache.hidden.view(),
            encoded.hidden_states.view(),
            self.audio_dst_rows.view(),
            self.audio_src_rows.view(),
            audio_slots,
            d,
        )?;
        batch.barrier()?;

        // 3. Run all 32 hybrid GDN / GQA + Dense SwiGLU decoder layers.
        for (idx, layer) in self.layers.iter().enumerate() {
            self.qwen_kernels.rms_norm_full(
                &mut batch,
                cache.hidden.view(),
                layer.input_ln.view(),
                cache.norm_buf.view(),
                s,
                d,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;

            match &layer.mixer {
                AtdMixer::Gdn(gdn) => {
                    let state = cache.gdn_states[idx].as_mut().ok_or_else(|| {
                        FishAtdError::SessionState("missing GDN state".to_owned())
                    })?;
                    let prev_c = state.cur_conv;
                    let next_c = 1 - prev_c;

                    self.audio_kernels.linear(
                        &self.qwen_kernels,
                        &mut batch,
                        cache.norm_buf.view(),
                        &gdn.in_proj,
                        cache.gdn_proj.view(),
                        s,
                        false,
                    )?;
                    batch.barrier()?;

                    self.qwen_kernels.gdn_core(
                        &mut batch,
                        cache.gdn_proj.view(),
                        state.conv_states[prev_c].view(),
                        state.conv_states[next_c].view(),
                        gdn.conv_w.view(),
                        gdn.a_log.view(),
                        gdn.dt_bias.view(),
                        gdn.norm_w.view(),
                        state.rec_state.view(),
                        state.rec_state.view(),
                        cache.gdn_q.view(),
                        cache.gdn_k.view(),
                        cache.gdn_v.view(),
                        cache.gdn_g.view(),
                        cache.gdn_beta.view(),
                        cache.gdn_y.view(),
                        cache.gdn_gated.view(),
                        gdn_params,
                    )?;
                    batch.barrier()?;
                    state.cur_conv = next_c;

                    self.audio_kernels.linear(
                        &self.qwen_kernels,
                        &mut batch,
                        cache.gdn_gated.view(),
                        &gdn.out_proj,
                        cache.attn_out.view(),
                        s,
                        false,
                    )?;
                    batch.barrier()?;
                }
                AtdMixer::Gqa(gqa) => {
                    let kv = cache.gqa_caches[idx].as_ref().ok_or_else(|| {
                        FishAtdError::SessionState("missing GQA cache".to_owned())
                    })?;

                    self.audio_kernels.linear(
                        &self.qwen_kernels,
                        &mut batch,
                        cache.norm_buf.view(),
                        &gqa.in_proj,
                        cache.gqa_proj.view(),
                        s,
                        false,
                    )?;
                    batch.barrier()?;

                    self.qwen_kernels.qsa_dense_gated(
                        &mut batch,
                        cache.gqa_proj.view(),
                        gqa.q_norm.view(),
                        gqa.k_norm.view(),
                        cache.gqa_q.view(),
                        kv.k_cache.view(),
                        kv.v_cache.view(),
                        cache.gqa_gated.view(),
                        qsa_params,
                    )?;
                    batch.barrier()?;

                    self.audio_kernels.linear(
                        &self.qwen_kernels,
                        &mut batch,
                        cache.gqa_gated.view(),
                        &gqa.o_proj,
                        cache.attn_out.view(),
                        s,
                        false,
                    )?;
                    batch.barrier()?;
                }
            }

            // Residual add after mixer.
            self.audio_kernels.residual_add(
                &mut batch,
                cache.hidden.view(),
                cache.attn_out.view(),
                s,
                d,
            )?;
            batch.barrier()?;

            // Post-attention RMSNorm + Dense SwiGLU MLP + residual add.
            self.qwen_kernels.rms_norm_full(
                &mut batch,
                cache.hidden.view(),
                layer.post_attn_ln.view(),
                cache.norm_buf.view(),
                s,
                d,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;

            self.audio_kernels.linear(
                &self.qwen_kernels,
                &mut batch,
                cache.norm_buf.view(),
                &layer.gate_up,
                cache.mlp_gate_up.view(),
                s,
                false,
            )?;
            batch.barrier()?;

            self.qwen_kernels.swiglu_split_last(
                &mut batch,
                cache.mlp_gate_up.view(),
                cache.mlp_act.view(),
                s,
                inter,
            )?;
            batch.barrier()?;

            self.audio_kernels.linear(
                &self.qwen_kernels,
                &mut batch,
                cache.mlp_act.view(),
                &layer.down_proj,
                cache.attn_out.view(),
                s,
                false,
            )?;
            batch.barrier()?;

            self.audio_kernels.residual_add(
                &mut batch,
                cache.hidden.view(),
                cache.attn_out.view(),
                s,
                d,
            )?;
            batch.barrier()?;
        }

        // 4. Final RMSNorm on ONLY the last token (index 7) + 8-row fast turn-head projection!
        let last_tok_byte_off = (CHUNK_TOKENS - 1) * tc.hidden_size * 2;
        let last_hidden_view = cache.hidden.slice(last_tok_byte_off, tc.hidden_size * 2)?;
        self.qwen_kernels.rms_norm_full(
            &mut batch,
            last_hidden_view,
            self.final_norm.view(),
            cache.final_norm_last.view(),
            1,
            d,
            tc.rms_norm_eps,
        )?;
        batch.barrier()?;

        self.audio_kernels.bf16_linear_raw(
            &mut batch,
            cache.final_norm_last.view(),
            self.turn_head_w.view(),
            self.dummy_buf.view(),
            cache.turn_logits_bf16.view(),
            crate::audio_encoder::LinearParams {
                m: 1,
                n: 8,
                k: d,
                has_bias: 0,
                apply_gelu: 0,
            },
        )?;

        batch.commit_and_wait()?;
        cache.seq_len += CHUNK_TOKENS;

        let mut raw_u16 = [0_u16; 8];
        cache.turn_logits_bf16.read_into(&mut raw_u16)?;
        let mut logits = [0.0_f32; 8];
        for i in 0..8 {
            let v = bf16::from_bits(raw_u16[i]).to_f32();
            if !v.is_finite() {
                return Err(FishAtdError::NonFiniteLogits {
                    chunk: cache.seq_len / CHUNK_TOKENS,
                });
            }
            logits[i] = v;
        }
        Ok(logits)
    }
}
