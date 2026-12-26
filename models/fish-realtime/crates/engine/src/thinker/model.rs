//! GPU-resident Fish Audio Realtime1-Mini Thinker (`0.6B AudioEncoder + 40L 35B-A3B Hybrid GDN/GQA
//! + 256E/Top-8 MoE`) built on `tensa-core`, `qwen4-rs-backend`, and `fish-audio-encoder`
//! (`clade:RFC-134`).

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_qwen4_backend::{EmbedParams, GdnParams, MoeParams, QsaParams, Qwen4Kernels};
use tokenizers::Tokenizer;

use crate::{
    audio_encoder::{
        FishAudioBackend, FishAudioEncoder, FishAudioKernels, FishLinear, LogMelSpectrogram,
        MelCalibration, load_bf16_tensor,
    },
    thinker::{
        config::{FishThinkerConfig, FishThinkerTextConfig},
        error::{FishThinkerError, Result},
        parser::{ThinkerStreamEvent, ThinkerStreamParser},
    },
};

/// Default prefill chunk length (`64` tokens keeps scratch memory compact while saturating
/// MoE/GDN).
pub const DEFAULT_PREFILL_CHUNK: usize = 64;

/// 3D MLX affine 4-bit `g64` routed MoE expert weights `[E, out, in]`.
#[derive(Debug)]
struct MoeRouted4b<B: Backend> {
    gate_w: B::Buffer,
    gate_s: B::Buffer,
    gate_b: B::Buffer,
    up_w: B::Buffer,
    up_s: B::Buffer,
    up_b: B::Buffer,
    down_w: B::Buffer,
    down_s: B::Buffer,
    down_b: B::Buffer,
    group_size: u32,
}

impl<B: Backend> MoeRouted4b<B> {
    fn memory_bytes(&self) -> usize {
        self.gate_w.len_bytes()
            + self.gate_s.len_bytes()
            + self.gate_b.len_bytes()
            + self.up_w.len_bytes()
            + self.up_s.len_bytes()
            + self.up_b.len_bytes()
            + self.down_w.len_bytes()
            + self.down_s.len_bytes()
            + self.down_b.len_bytes()
    }
}

/// Per-layer Gated DeltaNet weights (`linear_attention`).
#[derive(Debug)]
struct ThinkerGdn<B: Backend> {
    in_proj: FishLinear<B>,
    conv_w: B::Buffer,
    a_log: B::Buffer,
    dt_bias: B::Buffer,
    norm_w: B::Buffer,
    out_proj: FishLinear<B>,
}

/// Per-layer GQA Full-Attention weights (`full_attention`).
#[derive(Debug)]
struct ThinkerGqa<B: Backend> {
    in_proj: FishLinear<B>,
    q_norm: B::Buffer,
    k_norm: B::Buffer,
    o_proj: FishLinear<B>,
}

#[derive(Debug)]
enum ThinkerMixer<B: Backend> {
    Gdn(ThinkerGdn<B>),
    Gqa(ThinkerGqa<B>),
}

/// Per-layer 256E/Top-8 MoE + Shared Expert block.
#[derive(Debug)]
struct ThinkerMoe<B: Backend> {
    /// Router matrix `[E, D]` in BF16 (dequantized once at load time if stored as MLX Q8).
    router_w: B::Buffer,
    /// Routed experts in 4-bit affine `g64` layout matching `Qwen4Kernels::moe_*_4b`.
    routed: MoeRouted4b<B>,
    /// Shared expert fused `[gate_proj (shared_inter), up_proj (shared_inter)]`.
    shared_gate_up: FishLinear<B>,
    /// Shared expert `down_proj` `[D, shared_inter]`.
    shared_down: FishLinear<B>,
    /// Scalar gate `[1, D]` producing `shared_gate_logit[S, 1]`.
    shared_gate: FishLinear<B>,
}

/// Single hybrid Thinker decoder layer.
#[derive(Debug)]
struct ThinkerLayer<B: Backend> {
    input_ln: B::Buffer,
    mixer: ThinkerMixer<B>,
    post_attn_ln: B::Buffer,
    moe: ThinkerMoe<B>,
}

#[derive(Debug)]
struct GdnLayerState<B: Backend> {
    conv_states: [B::Buffer; 2],
    cur_conv: usize,
    rec_state: B::Buffer,
}

#[derive(Debug)]
struct GqaLayerCache<B: Backend> {
    k_cache: B::Buffer,
    v_cache: B::Buffer,
}

/// Persistent GPU KV/GDN cache + reusable scratch buffers for one Thinker conversation.
#[derive(Debug)]
pub struct ThinkerCache<B: Backend> {
    gdn_states: Vec<Option<GdnLayerState<B>>>,
    gqa_caches: Vec<Option<GqaLayerCache<B>>>,
    max_ctx: usize,
    max_chunk: usize,
    seq_len: usize,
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
    attn_out: B::Buffer,
    router_logits: B::Buffer,
    top_idx: B::Buffer,
    top_weights: B::Buffer,
    moe_inter: B::Buffer,
    shared_gate_up_buf: B::Buffer,
    shared_act_buf: B::Buffer,
    shared_out_buf: B::Buffer,
    shared_gate_logit: B::Buffer,
    final_norm_last: B::Buffer,
    logits_last: B::Buffer,
    argmax_out: B::Buffer,
    token_ids_buf: B::Buffer,
}

impl<B: Backend> ThinkerCache<B> {
    /// Allocates persistent GDN/KV state and reusable prefill/decode scratch for one conversation.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(
        dev: &B,
        tc: &FishThinkerTextConfig,
        max_ctx: usize,
        max_chunk: usize,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let hk_gdn = tc.linear_num_key_heads;
        let hv_gdn = tc.linear_num_value_heads;
        let hd_gdn = tc.linear_key_head_dim;
        let conv_k = tc.linear_conv_kernel_dim;
        let conv_dim = (2 * hk_gdn + hv_gdn) * hd_gdn;
        let gdn_in_stride = conv_dim + hv_gdn * hd_gdn + 2 * hv_gdn;

        let hq = tc.num_attention_heads;
        let hk = tc.num_key_value_heads;
        let head_dim = tc.head_dim;
        let gqa_in_stride = hq * head_dim * 2 + 2 * hk * head_dim;

        let conv_bytes = (conv_k - 1) * conv_dim * 2;
        let rec_bytes = hv_gdn * hd_gdn * hd_gdn * 4;
        let kv_bytes = hk * max_ctx * head_dim * 2;

        let mut gdn_states = Vec::with_capacity(tc.num_hidden_layers);
        let mut gqa_caches = Vec::with_capacity(tc.num_hidden_layers);
        for lt in &tc.layer_types {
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

        let s = max_chunk.max(1);
        let e = tc.num_experts;
        let top_k = tc.num_experts_per_tok;
        let moe_i = tc.moe_intermediate_size;
        let sh_i = tc.shared_expert_intermediate_size;

        Ok(Self {
            gdn_states,
            gqa_caches,
            max_ctx,
            max_chunk: s,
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
            attn_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            router_logits: dev.alloc_buffer(s * e * 4, Placement::Device)?,
            top_idx: dev.alloc_buffer(s * top_k * 4, Placement::Device)?,
            top_weights: dev.alloc_buffer(s * top_k * 4, Placement::Device)?,
            moe_inter: dev.alloc_buffer(s * top_k * moe_i * 2, Placement::Device)?,
            shared_gate_up_buf: dev.alloc_buffer(s * 2 * sh_i * 2, Placement::Device)?,
            shared_act_buf: dev.alloc_buffer(s * sh_i * 2, Placement::Device)?,
            shared_out_buf: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            shared_gate_logit: dev.alloc_buffer(s * 2, Placement::Device)?,
            final_norm_last: dev.alloc_buffer(d * 2, Placement::Device)?,
            logits_last: dev.alloc_buffer(tc.vocab_size * 2, Placement::Device)?,
            argmax_out: dev.alloc_buffer(4, Placement::Host)?,
            token_ids_buf: dev.device_buffer_from_slice(&vec![0u32; s])?,
        })
    }

    /// Resets KV/GDN states back to position 0 for a fresh conversation.
    ///
    /// # Errors
    ///
    /// Propagates GPU zero-fill errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        self.seq_len = 0;
        for st in self.gdn_states.iter_mut().flatten() {
            st.cur_conv = 0;
            let cb = st.conv_states[0].len_bytes();
            let rb = st.rec_state.len_bytes();
            st.conv_states[0] = dev.alloc_zeroed_buffer(cb, Placement::Device)?;
            st.conv_states[1] = dev.alloc_zeroed_buffer(cb, Placement::Device)?;
            st.rec_state = dev.alloc_zeroed_buffer(rb, Placement::Device)?;
        }
        Ok(())
    }

    /// Number of tokens currently cached in this conversation.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }
}

/// Generation options for [`FishThinkerModel::generate_stream`].
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Maximum number of new tokens to emit (`512` default).
    pub max_new_tokens: usize,
    /// Additional EOS stop token IDs beyond `config.eos_token_id`.
    pub stop_token_ids: Vec<u32>,
    /// Whether the prompt already opened `<think>\n` so the stream parser starts in Thinking mode.
    pub starts_in_thinking: bool,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 512,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        }
    }
}

/// GPU-resident Fish Audio Realtime1-Mini Thinker (`FishOmniModel`).
pub struct FishThinkerModel<B: Backend> {
    dev: Arc<B>,
    config: FishThinkerConfig,
    audio_kernels: FishAudioKernels<B>,
    qwen_kernels: Qwen4Kernels<B>,
    mel: LogMelSpectrogram,
    audio_encoder: FishAudioEncoder<B>,
    embed_tokens: FishLinear<B>,
    layers: Vec<ThinkerLayer<B>>,
    final_norm: B::Buffer,
    lm_head: FishLinear<B>,
    tokenizer: Option<Tokenizer>,
    memory_bytes: usize,
    _residency: B::Residency,
}

impl<B: Backend> std::fmt::Debug for FishThinkerModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FishThinkerModel")
            .field("layers", &self.layers.len())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: FishAudioBackend> FishThinkerModel<B> {
    /// Loads `fishaudio/realtime1-mini-thinker` (official BF16 or MLX 4-bit `switch_mlp`) from a
    /// local checkpoint directory onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`FishThinkerError`] if config, weights, or GPU initialization fails.
    pub fn load(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        let config = FishThinkerConfig::load_from_dir(model_dir)?;
        let repo = SafetensorsRepo::open(model_dir)?;
        let audio_kernels = FishAudioKernels::load(dev.as_ref())?;
        let qwen_kernels = Qwen4Kernels::load(dev.as_ref())?;
        let mel = LogMelSpectrogram::new(MelCalibration::default())?;

        let audio_repo = if repo.contains("audio_encoder.conv2d1.weight") {
            None
        } else {
            let sidecar = model_dir.join("audio_encoder.safetensors");
            if sidecar.is_file() {
                Some(SafetensorsRepo::open_file(&sidecar)?)
            } else {
                None
            }
        };
        let audio_encoder = FishAudioEncoder::load(
            dev.as_ref(),
            audio_repo.as_ref().unwrap_or(&repo),
            config.audio_encoder_config.clone(),
            "audio_encoder",
        )?;

        // Auto-detect MLX vs HuggingFace official weight prefix.
        let is_mlx = repo.contains("language_model.model.embed_tokens.weight");
        let (lm_pfx, head_pfx) = if is_mlx {
            ("language_model.model", "language_model.lm_head")
        } else {
            ("model.language_model", "lm_head")
        };

        let tc = &config.text_config;
        let d = tc.hidden_size;
        // `mlx-lm`'s Qwen3.5 converter already folds `+1.0` into zero-centered RMSNorm weights
        // when writing MLX checkpoints (`language_model.model.*`), while keeping
        // `layernorm_zero_centered_gamma: true` in `config.json`.
        let add_one = tc.layernorm_zero_centered_gamma && !is_mlx;

        let embed_tokens = FishLinear::load(
            dev.as_ref(),
            &repo,
            &format!("{lm_pfx}.embed_tokens"),
            tc.vocab_size,
            d,
        )?;
        let final_norm =
            repo.load_bf16_norm_weight(dev.as_ref(), &format!("{lm_pfx}.norm.weight"), add_one)?;
        let lm_head = if tc.tie_word_embeddings || !repo.contains(&format!("{head_pfx}.weight")) {
            FishLinear::load(
                dev.as_ref(),
                &repo,
                &format!("{lm_pfx}.embed_tokens"),
                tc.vocab_size,
                d,
            )?
        } else {
            FishLinear::load(dev.as_ref(), &repo, head_pfx, tc.vocab_size, d)?
        };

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
        let sh_i = tc.shared_expert_intermediate_size;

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
                let norm_w =
                    repo.load_bf16_norm_weight(dev.as_ref(), &format!("{gp}.norm.weight"), false)?;
                let out_proj =
                    FishLinear::load(dev.as_ref(), &repo, &format!("{gp}.out_proj"), d, z_dim)?;
                ThinkerMixer::Gdn(ThinkerGdn {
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
                ThinkerMixer::Gqa(ThinkerGqa {
                    in_proj,
                    q_norm,
                    k_norm,
                    o_proj,
                })
            };

            let mp = format!("{lp}.mlp");
            let router_w = load_router_as_bf16(
                dev.as_ref(),
                &repo,
                &format!("{mp}.gate"),
                tc.num_experts,
                d,
            )?;
            let routed = load_moe_routed_4b(dev.as_ref(), &repo, &mp, tc)?;
            let shared_gate_up = FishLinear::load_fused_concat(
                dev.as_ref(),
                &repo,
                &[
                    (&format!("{mp}.shared_expert.gate_proj"), sh_i),
                    (&format!("{mp}.shared_expert.up_proj"), sh_i),
                ],
                d,
            )?;
            let shared_down = FishLinear::load(
                dev.as_ref(),
                &repo,
                &format!("{mp}.shared_expert.down_proj"),
                d,
                sh_i,
            )?;
            // `shared_expert_gate` is a single `[1, D]` vector (4 KiB in BF16); dequantize once at
            // load time if stored in MLX 8-bit format so prefill QMM never sees `N = 1`.
            let shared_gate_w = load_router_as_bf16(
                dev.as_ref(),
                &repo,
                &format!("{mp}.shared_expert_gate"),
                1,
                d,
            )?;
            let shared_gate = FishLinear::Bf16 {
                weight: shared_gate_w,
                bias: None,
                out_dim: 1,
                in_dim: d as u32,
            };

            layers.push(ThinkerLayer {
                input_ln,
                mixer,
                post_attn_ln,
                moe: ThinkerMoe {
                    router_w,
                    routed,
                    shared_gate_up,
                    shared_down,
                    shared_gate,
                },
            });
        }

        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = if tok_path.is_file() {
            Some(
                Tokenizer::from_file(&tok_path)
                    .map_err(|e| FishThinkerError::Tokenizer(e.to_string()))?,
            )
        } else {
            None
        };

        let mut memory_bytes = audio_encoder.memory_bytes()
            + embed_tokens.memory_bytes()
            + final_norm.len_bytes()
            + lm_head.memory_bytes();
        for l in &layers {
            memory_bytes += l.input_ln.len_bytes()
                + l.post_attn_ln.len_bytes()
                + l.moe.router_w.len_bytes()
                + l.moe.routed.memory_bytes()
                + l.moe.shared_gate_up.memory_bytes()
                + l.moe.shared_down.memory_bytes()
                + l.moe.shared_gate.memory_bytes();
            memory_bytes += match &l.mixer {
                ThinkerMixer::Gdn(g) => {
                    g.in_proj.memory_bytes()
                        + g.conv_w.len_bytes()
                        + g.a_log.len_bytes()
                        + g.dt_bias.len_bytes()
                        + g.norm_w.len_bytes()
                        + g.out_proj.memory_bytes()
                }
                ThinkerMixer::Gqa(q) => {
                    q.in_proj.memory_bytes()
                        + q.q_norm.len_bytes()
                        + q.k_norm.len_bytes()
                        + q.o_proj.memory_bytes()
                }
            };
        }

        let mut weight_bufs: Vec<&B::Buffer> = Vec::with_capacity(1024);
        audio_encoder.collect_weight_buffers(&mut weight_bufs);
        embed_tokens.collect_buffers(&mut weight_bufs);
        weight_bufs.push(&final_norm);
        lm_head.collect_buffers(&mut weight_bufs);
        for l in &layers {
            weight_bufs.push(&l.input_ln);
            weight_bufs.push(&l.post_attn_ln);
            match &l.mixer {
                ThinkerMixer::Gdn(g) => {
                    g.in_proj.collect_buffers(&mut weight_bufs);
                    weight_bufs.push(&g.conv_w);
                    weight_bufs.push(&g.a_log);
                    weight_bufs.push(&g.dt_bias);
                    weight_bufs.push(&g.norm_w);
                    g.out_proj.collect_buffers(&mut weight_bufs);
                }
                ThinkerMixer::Gqa(q) => {
                    q.in_proj.collect_buffers(&mut weight_bufs);
                    weight_bufs.push(&q.q_norm);
                    weight_bufs.push(&q.k_norm);
                    q.o_proj.collect_buffers(&mut weight_bufs);
                }
            }
            weight_bufs.push(&l.moe.router_w);
            weight_bufs.push(&l.moe.routed.gate_w);
            weight_bufs.push(&l.moe.routed.gate_s);
            weight_bufs.push(&l.moe.routed.gate_b);
            weight_bufs.push(&l.moe.routed.up_w);
            weight_bufs.push(&l.moe.routed.up_s);
            weight_bufs.push(&l.moe.routed.up_b);
            weight_bufs.push(&l.moe.routed.down_w);
            weight_bufs.push(&l.moe.routed.down_s);
            weight_bufs.push(&l.moe.routed.down_b);
            l.moe.shared_gate_up.collect_buffers(&mut weight_bufs);
            l.moe.shared_down.collect_buffers(&mut weight_bufs);
            l.moe.shared_gate.collect_buffers(&mut weight_bufs);
        }
        let residency = dev.wire_buffers(&weight_bufs)?;

        Ok(Self {
            dev,
            config,
            audio_kernels,
            qwen_kernels,
            mel,
            audio_encoder,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            tokenizer,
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
    pub const fn config(&self) -> &FishThinkerConfig {
        &self.config
    }

    /// Returns the optional loaded HuggingFace tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> Option<&Tokenizer> {
        self.tokenizer.as_ref()
    }

    /// Approximate GPU memory footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Allocates a new persistent [`ThinkerCache`] for a conversation.
    ///
    /// # Errors
    ///
    /// Propagates allocation errors.
    pub fn new_cache(&self, max_ctx: usize) -> Result<ThinkerCache<B>> {
        ThinkerCache::new(
            self.dev.as_ref(),
            &self.config.text_config,
            max_ctx,
            DEFAULT_PREFILL_CHUNK,
        )
    }

    /// Prefills a multimodal token sequence where each `audio_pad_token_id` slot is replaced on
    /// GPU by the corresponding frame encoded from `audio_clips_16k`, returning the greedy next
    /// token ID predicted at the final position.
    ///
    /// # Errors
    ///
    /// Returns [`FishThinkerError`] if audio pad slot count mismatches encoded frames or GPU fails.
    pub fn prefill_multimodal(
        &self,
        cache: &mut ThinkerCache<B>,
        token_ids: &[u32],
        audio_clips_16k: &[&[f32]],
    ) -> Result<u32> {
        if token_ids.is_empty() {
            return Err(FishThinkerError::InvalidArg {
                field: "token_ids",
                reason: "prompt must contain at least 1 token".to_owned(),
            });
        }
        if cache.seq_len + token_ids.len() > cache.max_ctx {
            return Err(FishThinkerError::DecodeState(format!(
                "prompt overflows cache: seq_len={} + {} > max_ctx={}",
                cache.seq_len,
                token_ids.len(),
                cache.max_ctx
            )));
        }

        // 1. Encode all 16 kHz audio clips through the shared 0.6B causal audio encoder.
        let encoded_audio = if audio_clips_16k.is_empty() {
            None
        } else {
            let mut mels_per_clip = Vec::with_capacity(audio_clips_16k.len());
            let mut feature_lens = Vec::with_capacity(audio_clips_16k.len());
            for &clip in audio_clips_16k {
                let (mel_buf, n_frames) = self.mel.forward_mel_major(clip)?;
                mels_per_clip.push(mel_buf);
                feature_lens.push(n_frames);
            }
            let total_mel_frames: usize = feature_lens.iter().sum();
            let n_mels = self.config.audio_encoder_config.num_mel_bins;
            let mut concat_mel = vec![0.0_f32; n_mels * total_mel_frames];
            let mut col_off = 0_usize;
            for (clip_mel, &len) in mels_per_clip.iter().zip(&feature_lens) {
                for m in 0..n_mels {
                    concat_mel
                        [m * total_mel_frames + col_off..m * total_mel_frames + col_off + len]
                        .copy_from_slice(&clip_mel[m * len..(m + 1) * len]);
                }
                col_off += len;
            }
            Some(self.audio_encoder.encode_mel_segments(
                self.dev.as_ref(),
                &self.audio_kernels,
                &self.qwen_kernels,
                &concat_mel,
                &feature_lens,
            )?)
        };

        let pad_id = self.config.audio_pad_token_id;
        let pad_positions: Vec<usize> = token_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, &id)| (id == pad_id).then_some(idx))
            .collect();
        let total_audio_frames = encoded_audio.as_ref().map_or(0, |e| e.total_frames);
        if pad_positions.len() != total_audio_frames {
            return Err(FishThinkerError::InvalidArg {
                field: "audio_pad_token_id",
                reason: format!(
                    "prompt has {} audio_pad tokens but encoder produced {} frames",
                    pad_positions.len(),
                    total_audio_frames
                ),
            });
        }

        // 2. Chunked prefill across the sequence, splicing audio embeddings into each chunk.
        let mut audio_cursor = 0_usize;
        let mut next_tok = self.config.eos_token_id;
        let total_len = token_ids.len();
        let mut pos = 0_usize;
        while pos < total_len {
            let chunk_len = (total_len - pos).min(cache.max_chunk);
            let chunk_ids = &token_ids[pos..pos + chunk_len];
            let is_last = pos + chunk_len == total_len;

            let mut dst_rows = Vec::new();
            let mut src_rows = Vec::new();
            for (local_i, &tid) in chunk_ids.iter().enumerate() {
                if tid == pad_id {
                    dst_rows.push(local_i as u32);
                    src_rows.push(audio_cursor as u32);
                    audio_cursor += 1;
                }
            }
            let splice = if dst_rows.is_empty() {
                None
            } else {
                encoded_audio
                    .as_ref()
                    .map(|enc| (&enc.hidden_states, dst_rows, src_rows))
            };

            let maybe_tok = self.forward_tokens(cache, chunk_ids, splice, is_last)?;
            if let Some(tok) = maybe_tok {
                next_tok = tok;
            }
            pos += chunk_len;
        }

        Ok(next_tok)
    }

    /// Runs a single autoregressive decode step (`S = 1`) and returns the next greedy token ID.
    ///
    /// # Errors
    ///
    /// Propagates cache overflow or GPU execution errors.
    pub fn decode_step(&self, cache: &mut ThinkerCache<B>, token_id: u32) -> Result<u32> {
        let tok = self.forward_tokens(cache, &[token_id], None, true)?;
        tok.ok_or_else(|| FishThinkerError::DecodeState("missing decode output token".to_owned()))
    }

    /// Runs end-to-end multimodal prefill + streaming autoregressive decoding, invoking `on_event`
    /// with incremental [`ThinkerStreamEvent`]s (`ThinkingDelta`, `SpeakDelta`, `ToolCall`) and
    /// immediately aborting when `cancel` is set to `true` (barge-in / `resumed` cancellation).
    ///
    /// # Errors
    ///
    /// Propagates tokenizer, prefill, or decode errors.
    pub fn generate_stream<F>(
        &self,
        cache: &mut ThinkerCache<B>,
        token_ids: &[u32],
        audio_clips_16k: &[&[f32]],
        opts: &GenerateOptions,
        cancel: &AtomicBool,
        mut on_event: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(ThinkerStreamEvent),
    {
        if cancel.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }
        let mut next_tok = self.prefill_multimodal(cache, token_ids, audio_clips_16k)?;
        let mut generated = Vec::new();
        let mut parser = ThinkerStreamParser::new_with_thinking(opts.starts_in_thinking);
        let mut prev_decoded_len = 0_usize;

        for _ in 0..opts.max_new_tokens {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            if next_tok == self.config.eos_token_id || opts.stop_token_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            if let Some(tok) = &self.tokenizer {
                let full = tok
                    .decode(&generated, false)
                    .map_err(|e| FishThinkerError::Tokenizer(e.to_string()))?;
                if full.len() > prev_decoded_len && full.is_char_boundary(prev_decoded_len) {
                    let delta = &full[prev_decoded_len..];
                    prev_decoded_len = full.len();
                    for ev in parser.push(delta) {
                        on_event(ev);
                    }
                }
            }
            if generated.len() >= opts.max_new_tokens || cancel.load(Ordering::Acquire) {
                break;
            }
            next_tok = self.decode_step(cache, next_tok)?;
        }

        if !cancel.load(Ordering::Acquire) {
            for ev in parser.finish() {
                on_event(ev);
            }
        }
        Ok(generated)
    }

    fn forward_tokens(
        &self,
        cache: &mut ThinkerCache<B>,
        token_ids: &[u32],
        audio_splice: Option<(&B::Buffer, Vec<u32>, Vec<u32>)>,
        compute_logits: bool,
    ) -> Result<Option<u32>> {
        let s_usize = token_ids.len();
        if s_usize == 0 || s_usize > cache.max_chunk {
            return Err(FishThinkerError::InvalidArg {
                field: "token_ids",
                reason: format!("chunk len {s_usize} outside [1, {}]", cache.max_chunk),
            });
        }
        if cache.seq_len + s_usize > cache.max_ctx {
            return Err(FishThinkerError::DecodeState(format!(
                "Thinker cache overflow: seq_len={} + {s_usize} > max_ctx={}",
                cache.seq_len, cache.max_ctx
            )));
        }

        let tc = &self.config.text_config;
        let s = s_usize as u32;
        let d = tc.hidden_size as u32;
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
        let sh_i = tc.shared_expert_intermediate_size as u32;

        self.dev
            .write_device_slice(&mut cache.token_ids_buf, token_ids)?;
        let splice_bufs = match audio_splice {
            Some((audio_buf, dst_rows, src_rows)) => {
                let count = dst_rows.len() as u32;
                Some((
                    audio_buf,
                    self.dev.device_buffer_from_slice(&dst_rows)?,
                    self.dev.device_buffer_from_slice(&src_rows)?,
                    count,
                ))
            }
            None => None,
        };

        let mut batch = self.dev.begin_batch()?;

        // 1. Embedding lookup + optional audio embedding splice.
        match &self.embed_tokens {
            FishLinear::Bf16 { weight, .. } => {
                self.audio_kernels.gather_rows(
                    &mut batch,
                    weight.view(),
                    cache.token_ids_buf.view(),
                    cache.hidden.view(),
                    s,
                    d,
                )?;
            }
            FishLinear::Quant { weight, .. } => {
                self.qwen_kernels.embedding_tile(
                    &mut batch,
                    cache.token_ids_buf.view(),
                    weight.w_q.view(),
                    weight.scales.view(),
                    weight.biases.view(),
                    cache.hidden.view(),
                    EmbedParams {
                        s,
                        d,
                        hc: 1,
                        bits: weight.bits,
                        g: weight.group_size,
                    },
                )?;
            }
        }
        batch.barrier()?;

        if let Some((audio_buf, dst_buf, src_buf, count)) = &splice_bufs {
            self.audio_kernels.splice_rows(
                &mut batch,
                cache.hidden.view(),
                audio_buf.view(),
                dst_buf.view(),
                src_buf.view(),
                *count,
                d,
            )?;
            batch.barrier()?;
        }

        // 2. All 40 hybrid GDN / GQA + 256E/Top-8 MoE layers.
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
                ThinkerMixer::Gdn(gdn) => {
                    let state = cache.gdn_states[idx].as_mut().ok_or_else(|| {
                        FishThinkerError::DecodeState("missing GDN state".to_owned())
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
                ThinkerMixer::Gqa(gqa) => {
                    let kv = cache.gqa_caches[idx].as_ref().ok_or_else(|| {
                        FishThinkerError::DecodeState("missing GQA cache".to_owned())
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

            self.audio_kernels.residual_add(
                &mut batch,
                cache.hidden.view(),
                cache.attn_out.view(),
                s,
                d,
            )?;
            batch.barrier()?;

            // Post-attention RMSNorm + 256E/Top-8 MoE + Shared Expert.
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

            let moe_params = MoeParams {
                s,
                d,
                i: tc.moe_intermediate_size as u32,
                e: tc.num_experts as u32,
                top_k: tc.num_experts_per_tok as u32,
                g: layer.moe.routed.group_size,
            };

            self.qwen_kernels.moe_router_topk(
                &mut batch,
                cache.norm_buf.view(),
                layer.moe.router_w.view(),
                cache.router_logits.view(),
                cache.top_idx.view(),
                cache.top_weights.view(),
                moe_params,
            )?;
            // Shared expert branch (independent of routed experts until combine).
            self.audio_kernels.linear(
                &self.qwen_kernels,
                &mut batch,
                cache.norm_buf.view(),
                &layer.moe.shared_gate_up,
                cache.shared_gate_up_buf.view(),
                s,
                false,
            )?;
            self.audio_kernels.linear(
                &self.qwen_kernels,
                &mut batch,
                cache.norm_buf.view(),
                &layer.moe.shared_gate,
                cache.shared_gate_logit.view(),
                s,
                false,
            )?;
            batch.barrier()?;

            self.qwen_kernels.swiglu_split_last(
                &mut batch,
                cache.shared_gate_up_buf.view(),
                cache.shared_act_buf.view(),
                s,
                sh_i,
            )?;
            self.qwen_kernels.moe_gate_up_swiglu_4b(
                &mut batch,
                cache.norm_buf.view(),
                cache.top_idx.view(),
                layer.moe.routed.gate_w.view(),
                layer.moe.routed.gate_s.view(),
                layer.moe.routed.gate_b.view(),
                layer.moe.routed.up_w.view(),
                layer.moe.routed.up_s.view(),
                layer.moe.routed.up_b.view(),
                cache.moe_inter.view(),
                moe_params,
            )?;
            batch.barrier()?;

            self.audio_kernels.linear(
                &self.qwen_kernels,
                &mut batch,
                cache.shared_act_buf.view(),
                &layer.moe.shared_down,
                cache.shared_out_buf.view(),
                s,
                false,
            )?;
            batch.barrier()?;

            self.qwen_kernels.moe_down_combine_4b(
                &mut batch,
                cache.moe_inter.view(),
                cache.top_idx.view(),
                cache.top_weights.view(),
                layer.moe.routed.down_w.view(),
                layer.moe.routed.down_s.view(),
                layer.moe.routed.down_b.view(),
                cache.shared_out_buf.view(),
                cache.shared_gate_logit.view(),
                cache.attn_out.view(),
                moe_params,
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

        // 3. Final RMSNorm + LM Head + GPU argmax on the last token when requested.
        if compute_logits {
            let last_off = (s_usize - 1) * tc.hidden_size * 2;
            let last_hidden = cache.hidden.slice(last_off, tc.hidden_size * 2)?;
            self.qwen_kernels.rms_norm_full(
                &mut batch,
                last_hidden,
                self.final_norm.view(),
                cache.final_norm_last.view(),
                1,
                d,
                tc.rms_norm_eps,
            )?;
            batch.barrier()?;

            self.audio_kernels.linear(
                &self.qwen_kernels,
                &mut batch,
                cache.final_norm_last.view(),
                &self.lm_head,
                cache.logits_last.view(),
                1,
                false,
            )?;
            batch.barrier()?;

            self.qwen_kernels.argmax_bf16(
                &mut batch,
                cache.logits_last.view(),
                cache.argmax_out.view(),
                1,
                tc.vocab_size as u32,
            )?;
        }

        batch.commit_and_wait()?;
        cache.seq_len += s_usize;

        if compute_logits {
            let mut tok = [0_u32; 1];
            cache.argmax_out.read_into(&mut tok)?;
            Ok(Some(tok[0]))
        } else {
            Ok(None)
        }
    }
}

/// Loads `mlp.gate` as BF16 `[E, D]` (dequantizing MLX affine 8-bit/4-bit once at load time).
fn load_router_as_bf16<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    num_experts: usize,
    hidden_size: usize,
) -> Result<B::Buffer> {
    let s_key = format!("{prefix}.scales");
    if !repo.contains(&s_key) {
        return Ok(load_bf16_tensor(dev, repo, &format!("{prefix}.weight"))?);
    }
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.biases");
    let (w_meta, w_raw) = repo.read_vec(&w_key)?;
    let (s_meta, s_raw) = repo.read_vec(&s_key)?;
    let (_, b_raw) = repo.read_vec(&b_key)?;

    let packed_cols = w_meta.shape[1];
    let num_groups = s_meta.shape[1];
    let group_size = hidden_size / num_groups;
    let bits = (packed_cols * 32) / hidden_size;
    let vals_per_u32 = 32 / bits;
    let mask = (1_u32 << bits) - 1;

    let w_u32: Vec<u32> = w_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let scales: Vec<f32> = read_bf16_or_f32_slice(s_meta.dtype, &s_raw);
    let biases: Vec<f32> = read_bf16_or_f32_slice(s_meta.dtype, &b_raw);

    let mut out = vec![0_u16; num_experts * hidden_size];
    for r in 0..num_experts {
        for g in 0..num_groups {
            let sc = scales[r * num_groups + g];
            let bi = biases[r * num_groups + g];
            for j in 0..group_size {
                let col = g * group_size + j;
                let word = w_u32[r * packed_cols + col / vals_per_u32];
                let shift = (col % vals_per_u32) * bits;
                let q = ((word >> shift) & mask) as f32;
                out[r * hidden_size + col] = bf16::from_f32(q * sc + bi).to_bits();
            }
        }
    }
    Ok(dev.buffer_from_slice(&out)?)
}

/// Loads routed MoE experts as 4-bit MLX affine `g64` tensors (zero-copy for MLX `switch_mlp`,
/// or on-load quantization from official BF16 `experts.gate_up_proj` + `experts.down_proj`).
fn load_moe_routed_4b<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    mlp_pfx: &str,
    tc: &FishThinkerTextConfig,
) -> Result<MoeRouted4b<B>> {
    let sw = format!("{mlp_pfx}.switch_mlp");
    if repo.contains(&format!("{sw}.gate_proj.scales")) {
        let s_meta = repo
            .meta(&format!("{sw}.gate_proj.scales"))
            .ok_or_else(|| FishThinkerError::Weight {
                name: format!("{sw}.gate_proj.scales"),
                reason: "missing switch_mlp gate scales".to_owned(),
            })?;
        let num_groups = *s_meta.shape.last().unwrap_or(&1);
        let group_size = (tc.hidden_size / num_groups) as u32;
        return Ok(MoeRouted4b {
            gate_w: repo.load_buffer(dev, &format!("{sw}.gate_proj.weight"))?.1,
            gate_s: load_bf16_tensor(dev, repo, &format!("{sw}.gate_proj.scales"))?,
            gate_b: load_bf16_tensor(dev, repo, &format!("{sw}.gate_proj.biases"))?,
            up_w: repo.load_buffer(dev, &format!("{sw}.up_proj.weight"))?.1,
            up_s: load_bf16_tensor(dev, repo, &format!("{sw}.up_proj.scales"))?,
            up_b: load_bf16_tensor(dev, repo, &format!("{sw}.up_proj.biases"))?,
            down_w: repo.load_buffer(dev, &format!("{sw}.down_proj.weight"))?.1,
            down_s: load_bf16_tensor(dev, repo, &format!("{sw}.down_proj.scales"))?,
            down_b: load_bf16_tensor(dev, repo, &format!("{sw}.down_proj.biases"))?,
            group_size,
        });
    }

    // Official BF16 checkpoint (`experts.gate_up_proj [E, 2*I, D]`, `experts.down_proj [E, D, I]`):
    // quantize on load to affine 4-bit g64 (~72 GB -> ~19.5 GB) so it fits on 64 GB Mac & A100-40G.
    let gu_key = format!("{mlp_pfx}.experts.gate_up_proj");
    let dn_key = format!("{mlp_pfx}.experts.down_proj");
    let (gu_meta, gu_raw) = repo.read_vec(&gu_key)?;
    let (dn_meta, dn_raw) = repo.read_vec(&dn_key)?;
    let gu_vals = read_bf16_or_f32_slice(gu_meta.dtype, &gu_raw);
    let dn_vals = read_bf16_or_f32_slice(dn_meta.dtype, &dn_raw);

    let e = tc.num_experts;
    let inter = tc.moe_intermediate_size;
    let d = tc.hidden_size;
    let mut gate_f32 = Vec::with_capacity(e * inter * d);
    let mut up_f32 = Vec::with_capacity(e * inter * d);
    for ex in 0..e {
        let base = ex * 2 * inter * d;
        gate_f32.extend_from_slice(&gu_vals[base..base + inter * d]);
        up_f32.extend_from_slice(&gu_vals[base + inter * d..base + 2 * inter * d]);
    }

    let (gate_w, gate_s, gate_b) = quantize_rows_affine_4b_g64(dev, &gate_f32, e * inter, d)?;
    let (up_w, up_s, up_b) = quantize_rows_affine_4b_g64(dev, &up_f32, e * inter, d)?;
    let (down_w, down_s, down_b) = quantize_rows_affine_4b_g64(dev, &dn_vals, e * d, inter)?;
    Ok(MoeRouted4b {
        gate_w,
        gate_s,
        gate_b,
        up_w,
        up_s,
        up_b,
        down_w,
        down_s,
        down_b,
        group_size: 64,
    })
}

fn read_bf16_or_f32_slice(dtype: StDtype, raw: &[u8]) -> Vec<f32> {
    match dtype {
        StDtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect(),
        _ => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
    }
}

fn quantize_rows_affine_4b_g64<B: Backend>(
    dev: &B,
    data: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(B::Buffer, B::Buffer, B::Buffer)> {
    const G: usize = 64;
    let groups = cols / G;
    let packed_cols = cols / 8;
    let mut w_q = vec![0_u32; rows * packed_cols];
    let mut scales = vec![0_u16; rows * groups];
    let mut biases = vec![0_u16; rows * groups];

    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        for g in 0..groups {
            let grp = &row[g * G..(g + 1) * G];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in grp {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let sc = if (mx - mn) > 1e-12 {
                (mx - mn) / 15.0
            } else {
                1.0
            };
            let inv_sc = 1.0 / sc;
            scales[r * groups + g] = bf16::from_f32(sc).to_bits();
            biases[r * groups + g] = bf16::from_f32(mn).to_bits();
            for (j, &val) in grp.iter().enumerate().take(G) {
                let q = ((val - mn) * inv_sc).round().clamp(0.0, 15.0) as u32;
                let col = g * G + j;
                let word_idx = r * packed_cols + col / 8;
                w_q[word_idx] |= q << ((col % 8) * 4);
            }
        }
    }
    Ok((
        dev.buffer_from_slice(&w_q)?,
        dev.buffer_from_slice(&scales)?,
        dev.buffer_from_slice(&biases)?,
    ))
}
