//! Qwen4 Trainable Backbone (GDN + Hyper-Connections + QSA + SwiGLU Grouped-MoE + ViT)
//! (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use tensa_autograd::{
    MoeActivation, Variable, axial_rope_2d, gdn_chunked, grouped_moe_ffn, hc_mix, qsa_sparse_attn,
    rms_norm, sdpa_general,
};
use tensa_nn::{Embedding, Linear, Module, Parameter, init};
use tensa_ops::{SharedGdnBwdOps, SharedGemma4BwdOps, SharedMoeTrainOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::{LmTrainError, Result},
    multimodal::{NamedTrainableParam, PolicyLinear},
    recipe_v2::SubmodulePolicy,
};

/// Mixer type for one Qwen4 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// Gated DeltaNet linear recurrent mixer.
    Gdn,
    /// QSA block-sparse causal attention mixer.
    Qsa,
}

/// Configuration for a trainable Qwen4 hybrid Causal LM.
#[derive(Debug, Clone)]
pub struct Qwen4TrainConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Per-stream hidden dimension `D`.
    pub hidden_size: usize,
    /// Hyper-Connections stream count `HC` (`4` in Qwen4).
    pub hc_streams: usize,
    /// Ordered layer mixer types (`Gdn` vs `Qsa`).
    pub layer_kinds: Vec<Qwen4LayerKind>,
    /// GDN key head count `Hk`.
    pub gdn_hk: usize,
    /// GDN value head count `Hv` (`Hv % Hk == 0`).
    pub gdn_hv: usize,
    /// GDN key head dim `Dk`.
    pub gdn_dk: usize,
    /// GDN value head dim `Dv`.
    pub gdn_dv: usize,
    /// QSA query heads.
    pub qsa_hq: usize,
    /// QSA KV heads.
    pub qsa_hkv: usize,
    /// QSA head dim.
    pub qsa_head_dim: usize,
    /// QSA sparse KV block size.
    pub qsa_block_size: usize,
    /// QSA top blocks selected per query position.
    pub qsa_top_b: usize,
    /// MoE expert count.
    pub num_experts: usize,
    /// MoE active top-K experts.
    pub top_k: usize,
    /// MoE expert SwiGLU intermediate width.
    pub moe_intermediate_size: usize,
    /// Switch Aux loss coefficient.
    pub aux_loss_coef: f32,
    /// Router Z-loss coefficient.
    pub z_loss_coef: f32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
}

#[derive(Debug)]
enum Qwen4Mixer<B: PrimBackend + TrainBackend> {
    Gdn {
        q_proj: Linear<B>,
        k_proj: Linear<B>,
        v_proj: Linear<B>,
        g_proj: Linear<B>,
        beta_proj: Linear<B>,
        o_proj: Linear<B>,
    },
    Qsa {
        q_proj: Linear<B>,
        k_proj: Linear<B>,
        v_proj: Linear<B>,
        o_proj: Linear<B>,
    },
}

#[derive(Debug)]
struct Qwen4DecoderLayer<B: PrimBackend + TrainBackend> {
    norm1: Parameter<B>,
    mixer: Qwen4Mixer<B>,
    hc_alpha1: Linear<B>,
    hc_beta1: Linear<B>,
    norm2: Parameter<B>,
    router: Linear<B>,
    w_gate: Parameter<B>,
    w_up: Parameter<B>,
    w_down: Parameter<B>,
    hc_alpha2: Linear<B>,
    hc_beta2: Linear<B>,
}

/// Trainable Qwen4 Causal LM combining Hyper-Connections, Gated DeltaNet, QSA sparse attention,
/// and Zero-Sync SwiGLU Grouped-MoE.
#[derive(Debug)]
pub struct Qwen4TrainModel<B: PrimBackend + TrainBackend> {
    cfg: Qwen4TrainConfig,
    gdn_ops: Arc<SharedGdnBwdOps<B>>,
    moe_ops: Arc<SharedMoeTrainOps<B>>,
    /// Input token embedding `[V, D]`.
    pub embed_tokens: Embedding<B>,
    layers: Vec<Qwen4DecoderLayer<B>>,
    /// Final RMSNorm `[D]`.
    pub final_norm: Parameter<B>,
    /// Output LM head `[V, D]`.
    pub lm_head: Linear<B>,
}

impl<B: PrimBackend + TrainBackend> Qwen4TrainModel<B> {
    /// Constructs a freshly initialized trainable [`Qwen4TrainModel`].
    ///
    /// # Errors
    /// Propagates kernel loading or allocation errors.
    pub fn new(dev: &Device<B>, cfg: Qwen4TrainConfig) -> Result<Self> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        if cfg.hidden_size == 0 || cfg.vocab_size == 0 || cfg.hc_streams == 0 {
            return Err(LmTrainError::Config(
                "Qwen4TrainConfig hidden_size, vocab_size, and hc_streams must be > 0".to_owned(),
            ));
        }
        if cfg.num_experts == 0 || cfg.top_k == 0 || cfg.top_k > cfg.num_experts {
            return Err(LmTrainError::Config(
                "Qwen4TrainConfig invalid MoE num_experts/top_k".to_owned(),
            ));
        }
        if cfg.layer_kinds.contains(&Qwen4LayerKind::Gdn)
            && (cfg.gdn_hk == 0
                || !cfg.gdn_hv.is_multiple_of(cfg.gdn_hk)
                || cfg.gdn_dk == 0
                || cfg.gdn_dv == 0)
        {
            return Err(LmTrainError::Config(
                "Qwen4TrainConfig invalid GDN dimensions".to_owned(),
            ));
        }
        if cfg.layer_kinds.contains(&Qwen4LayerKind::Qsa)
            && (cfg.qsa_hkv == 0
                || !cfg.qsa_hq.is_multiple_of(cfg.qsa_hkv)
                || cfg.qsa_head_dim == 0
                || cfg.qsa_block_size == 0
                || cfg.qsa_top_b == 0)
        {
            return Err(LmTrainError::Config(
                "Qwen4TrainConfig invalid QSA attention dimensions".to_owned(),
            ));
        }
        let gdn_ops = Arc::new(dev.backend().load_gdn_bwd_ops()?);
        let moe_ops = Arc::new(dev.backend().load_moe_train_ops()?);
        let d = cfg.hidden_size;
        let hc = cfg.hc_streams;
        let ones = |n: usize| -> Result<Parameter<B>> {
            Ok(Parameter::new(Tensor::ones(
                dev,
                [n],
                tensa_core::DType::F32,
            )?))
        };

        let mut layers = Vec::with_capacity(cfg.layer_kinds.len());
        for &kind in &cfg.layer_kinds {
            let mixer = match kind {
                Qwen4LayerKind::Gdn => Qwen4Mixer::Gdn {
                    q_proj: Linear::new(dev, d, cfg.gdn_hk * cfg.gdn_dk, false).map_err(map_nn)?,
                    k_proj: Linear::new(dev, d, cfg.gdn_hk * cfg.gdn_dk, false).map_err(map_nn)?,
                    v_proj: Linear::new(dev, d, cfg.gdn_hv * cfg.gdn_dv, false).map_err(map_nn)?,
                    g_proj: Linear::new(dev, d, cfg.gdn_hv, false).map_err(map_nn)?,
                    beta_proj: Linear::new(dev, d, cfg.gdn_hv, false).map_err(map_nn)?,
                    o_proj: Linear::new(dev, cfg.gdn_hv * cfg.gdn_dv, d, false).map_err(map_nn)?,
                },
                Qwen4LayerKind::Qsa => Qwen4Mixer::Qsa {
                    q_proj: Linear::new(dev, d, cfg.qsa_hq * cfg.qsa_head_dim, false)
                        .map_err(map_nn)?,
                    k_proj: Linear::new(dev, d, cfg.qsa_hkv * cfg.qsa_head_dim, false)
                        .map_err(map_nn)?,
                    v_proj: Linear::new(dev, d, cfg.qsa_hkv * cfg.qsa_head_dim, false)
                        .map_err(map_nn)?,
                    o_proj: Linear::new(dev, cfg.qsa_hq * cfg.qsa_head_dim, d, false)
                        .map_err(map_nn)?,
                },
            };
            let w_gate = Parameter::new(
                init::kaiming_uniform(
                    dev,
                    [cfg.num_experts, cfg.moe_intermediate_size, d],
                    5.0_f32.sqrt(),
                )
                .map_err(map_nn)?,
            );
            let w_up = Parameter::new(
                init::kaiming_uniform(
                    dev,
                    [cfg.num_experts, cfg.moe_intermediate_size, d],
                    5.0_f32.sqrt(),
                )
                .map_err(map_nn)?,
            );
            let w_down = Parameter::new(
                init::kaiming_uniform(
                    dev,
                    [cfg.num_experts, d, cfg.moe_intermediate_size],
                    5.0_f32.sqrt(),
                )
                .map_err(map_nn)?,
            );
            layers.push(Qwen4DecoderLayer {
                norm1: ones(d)?,
                mixer,
                hc_alpha1: Linear::new(dev, d, hc * hc, true).map_err(map_nn)?,
                hc_beta1: Linear::new(dev, d, hc, true).map_err(map_nn)?,
                norm2: ones(d)?,
                router: Linear::new(dev, d, cfg.num_experts, false).map_err(map_nn)?,
                w_gate,
                w_up,
                w_down,
                hc_alpha2: Linear::new(dev, d, hc * hc, true).map_err(map_nn)?,
                hc_beta2: Linear::new(dev, d, hc, true).map_err(map_nn)?,
            });
        }

        Ok(Self {
            embed_tokens: Embedding::new(dev, cfg.vocab_size, d).map_err(map_nn)?,
            final_norm: ones(d)?,
            lm_head: Linear::new(dev, d, cfg.vocab_size, false).map_err(map_nn)?,
            cfg,
            gdn_ops,
            moe_ops,
            layers,
        })
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen4TrainConfig {
        &self.cfg
    }

    /// Builds causal top-block index table `[B, S, top_b]` (`I32`) selecting the most recent
    /// `top_b` causal KV blocks per query position (zero host sync after upload).
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn build_causal_qsa_blocks(
        dev: &Device<B>,
        bs: usize,
        seq_len: usize,
        block_size: usize,
        top_b: usize,
    ) -> Result<Tensor<B>> {
        let mut idx = vec![0_i32; bs * seq_len * top_b];
        let sentinel = (seq_len + 1) as i32;
        for b in 0..bs {
            for qi in 0..seq_len {
                let cur_blk = qi / block_size;
                let base = (b * seq_len + qi) * top_b;
                for bi in 0..top_b {
                    idx[base + bi] = if cur_blk >= bi {
                        (cur_blk - bi) as i32
                    } else {
                        sentinel
                    };
                }
            }
        }
        Ok(Tensor::from_slice_i32(dev, &idx, [bs, seq_len, top_b])?)
    }

    /// Runs the full Qwen4 stack returning `(logits [B, S, V], aux_z_loss_total [1])`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward_with_aux(&self, input_ids: &Tensor<B>) -> Result<(Variable<B>, Variable<B>)> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let (bs, seq_len) = (input_ids.dims()[0], input_ids.dims()[1]);
        let d = self.cfg.hidden_size;
        let hc = self.cfg.hc_streams;
        let nt = bs * seq_len;

        // Expand token embeddings into HC parallel Hyper-Connections streams `[N, HC, D]`
        let emb = self
            .embed_tokens
            .forward(input_ids)
            .map_err(map_nn)?
            .reshape([nt, 1, d])?;
        let emb_refs: Vec<&Variable<B>> = vec![&emb; hc];
        let mut streams = Variable::cat(&emb_refs, 1)?;
        let mut reg_loss = Variable::constant(Tensor::zeros(
            streams.device(),
            [1],
            tensa_core::DType::F32,
        )?);
        let qsa_blocks = Self::build_causal_qsa_blocks(
            streams.device(),
            bs,
            seq_len,
            self.cfg.qsa_block_size.max(1),
            self.cfg.qsa_top_b.max(1),
        )?;

        for layer in &self.layers {
            // Collapse HC streams -> `[B, S, D]` for mixer input
            let agg1 = streams.mean_dim(1, false)?; // [N, D]
            let hn1 = rms_norm(&agg1, Some(&layer.norm1.var()), self.cfg.rms_norm_eps)?
                .reshape([bs, seq_len, d])?;

            let branch1 = match &layer.mixer {
                Qwen4Mixer::Gdn {
                    q_proj,
                    k_proj,
                    v_proj,
                    g_proj,
                    beta_proj,
                    o_proj,
                } => {
                    let q = q_proj.forward(&hn1).map_err(map_nn)?.reshape([
                        bs,
                        seq_len,
                        self.cfg.gdn_hk,
                        self.cfg.gdn_dk,
                    ])?;
                    let k = k_proj.forward(&hn1).map_err(map_nn)?.reshape([
                        bs,
                        seq_len,
                        self.cfg.gdn_hk,
                        self.cfg.gdn_dk,
                    ])?;
                    let v = v_proj.forward(&hn1).map_err(map_nn)?.reshape([
                        bs,
                        seq_len,
                        self.cfg.gdn_hv,
                        self.cfg.gdn_dv,
                    ])?;
                    let g = g_proj.forward(&hn1).map_err(map_nn)?.sigmoid()?;
                    let beta = beta_proj.forward(&hn1).map_err(map_nn)?.sigmoid()?;
                    let y = gdn_chunked(Arc::clone(&self.gdn_ops), &q, &k, &v, &g, &beta, 8)?
                        .reshape([bs, seq_len, self.cfg.gdn_hv * self.cfg.gdn_dv])?;
                    o_proj.forward(&y).map_err(map_nn)?.reshape([nt, d])?
                }
                Qwen4Mixer::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                } => {
                    let (hq, hkv, hd) = (self.cfg.qsa_hq, self.cfg.qsa_hkv, self.cfg.qsa_head_dim);
                    let q = q_proj
                        .forward(&hn1)
                        .map_err(map_nn)?
                        .reshape([bs, seq_len, hq, hd])?
                        .transpose(1, 2)?;
                    let k = k_proj
                        .forward(&hn1)
                        .map_err(map_nn)?
                        .reshape([bs, seq_len, hkv, hd])?
                        .transpose(1, 2)?;
                    let v = v_proj
                        .forward(&hn1)
                        .map_err(map_nn)?
                        .reshape([bs, seq_len, hkv, hd])?
                        .transpose(1, 2)?;
                    let scale = (hd as f32).sqrt().recip();
                    let y = qsa_sparse_attn(
                        Arc::clone(&self.gdn_ops),
                        &q,
                        &k,
                        &v,
                        &qsa_blocks,
                        self.cfg.qsa_block_size.max(1),
                        scale,
                    )?
                    .transpose(1, 2)?
                    .reshape([bs, seq_len, hq * hd])?;
                    o_proj.forward(&y).map_err(map_nn)?.reshape([nt, d])?
                }
            };

            let alpha1 = layer
                .hc_alpha1
                .forward(&agg1)
                .map_err(map_nn)?
                .reshape([nt, hc, hc])?
                .softmax(-1)?;
            let beta1 = layer
                .hc_beta1
                .forward(&agg1)
                .map_err(map_nn)?
                .sigmoid()?
                .mul_scalar(2.0)?;
            streams = hc_mix(
                Arc::clone(&self.gdn_ops),
                &streams,
                &branch1,
                &alpha1,
                &beta1,
            )?;

            // Sublayer 2: SwiGLU Zero-Sync Grouped-MoE + Hyper-Connections mix
            let agg2 = streams.mean_dim(1, false)?;
            let hn2 = rms_norm(&agg2, Some(&layer.norm2.var()), self.cfg.rms_norm_eps)?;
            let r_logits = layer.router.forward(&hn2).map_err(map_nn)?;
            let moe = grouped_moe_ffn(
                Arc::clone(&self.moe_ops),
                &hn2,
                &r_logits,
                Some(&layer.w_gate.var()),
                &layer.w_up.var(),
                &layer.w_down.var(),
                self.cfg.top_k,
                true,
                MoeActivation::SwiGlu,
            )?;
            reg_loss = reg_loss
                .add(&moe.aux_loss.mul_scalar(self.cfg.aux_loss_coef)?)?
                .add(&moe.z_loss.mul_scalar(self.cfg.z_loss_coef)?)?;

            let alpha2 = layer
                .hc_alpha2
                .forward(&agg2)
                .map_err(map_nn)?
                .reshape([nt, hc, hc])?
                .softmax(-1)?;
            let beta2 = layer
                .hc_beta2
                .forward(&agg2)
                .map_err(map_nn)?
                .sigmoid()?
                .mul_scalar(2.0)?;
            streams = hc_mix(
                Arc::clone(&self.gdn_ops),
                &streams,
                &moe.output,
                &alpha2,
                &beta2,
            )?;
        }

        let collapsed = streams.mean_dim(1, false)?.reshape([bs, seq_len, d])?;
        let h_final = rms_norm(
            &collapsed,
            Some(&self.final_norm.var()),
            self.cfg.rms_norm_eps,
        )?;
        let logits = self.lm_head.forward(&h_final).map_err(map_nn)?;
        Ok((logits, reg_loss))
    }

    /// Computes total training loss (`CE + aux_loss + z_loss`).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward_loss(&self, input_ids: &Tensor<B>, targets: &Tensor<B>) -> Result<Variable<B>> {
        let (logits, reg_loss) = self.forward_with_aux(input_ids)?;
        let (bs, s, v) = (logits.dims()[0], logits.dims()[1], logits.dims()[2]);
        let ce = logits
            .reshape([bs * s, v])?
            .cross_entropy_logits(&targets.reshape([bs * s])?)?;
        Ok(ce.add(&reg_loss.sum_all()?)?)
    }

    /// Returns all trainable parameters keyed by deterministic canonical names.
    #[must_use]
    pub fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        self.embed_tokens.named_parameters("embed_tokens", &mut out);
        for (i, layer) in self.layers.iter().enumerate() {
            let p = format!("layers.{i}");
            out.insert(format!("{p}.norm1"), layer.norm1.clone());
            match &layer.mixer {
                Qwen4Mixer::Gdn {
                    q_proj,
                    k_proj,
                    v_proj,
                    g_proj,
                    beta_proj,
                    o_proj,
                } => {
                    q_proj.named_parameters(&format!("{p}.gdn.q_proj"), &mut out);
                    k_proj.named_parameters(&format!("{p}.gdn.k_proj"), &mut out);
                    v_proj.named_parameters(&format!("{p}.gdn.v_proj"), &mut out);
                    g_proj.named_parameters(&format!("{p}.gdn.g_proj"), &mut out);
                    beta_proj.named_parameters(&format!("{p}.gdn.beta_proj"), &mut out);
                    o_proj.named_parameters(&format!("{p}.gdn.o_proj"), &mut out);
                }
                Qwen4Mixer::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                } => {
                    q_proj.named_parameters(&format!("{p}.qsa.q_proj"), &mut out);
                    k_proj.named_parameters(&format!("{p}.qsa.k_proj"), &mut out);
                    v_proj.named_parameters(&format!("{p}.qsa.v_proj"), &mut out);
                    o_proj.named_parameters(&format!("{p}.qsa.o_proj"), &mut out);
                }
            }
            layer
                .hc_alpha1
                .named_parameters(&format!("{p}.hc_alpha1"), &mut out);
            layer
                .hc_beta1
                .named_parameters(&format!("{p}.hc_beta1"), &mut out);
            out.insert(format!("{p}.norm2"), layer.norm2.clone());
            layer
                .router
                .named_parameters(&format!("{p}.router"), &mut out);
            out.insert(format!("{p}.w_gate"), layer.w_gate.clone());
            out.insert(format!("{p}.w_up"), layer.w_up.clone());
            out.insert(format!("{p}.w_down"), layer.w_down.clone());
            layer
                .hc_alpha2
                .named_parameters(&format!("{p}.hc_alpha2"), &mut out);
            layer
                .hc_beta2
                .named_parameters(&format!("{p}.hc_beta2"), &mut out);
        }
        out.insert("final_norm".to_owned(), self.final_norm.clone());
        self.lm_head.named_parameters("lm_head", &mut out);
        out
    }
}

/// Configuration for the trainable Qwen4 Vision Encoder (2D M-RoPE + Spatial Merger).
#[derive(Debug, Clone)]
pub struct Qwen4VisionTrainConfig {
    /// Raw patch vector width.
    pub patch_dim: usize,
    /// Vision hidden width.
    pub hidden_size: usize,
    /// Number of attention heads (`head_dim % 4 == 0`).
    pub num_heads: usize,
    /// MLP intermediate width.
    pub intermediate_size: usize,
    /// Number of ViT blocks.
    pub num_layers: usize,
    /// Spatial merger factor (`4` merges 2x2 patches into one LLM token).
    pub spatial_merge: usize,
    /// Target LLM embedding dimension.
    pub llm_hidden_size: usize,
    /// 2D M-RoPE theta (`10_000.0`).
    pub rope_theta: f32,
}

#[derive(Debug)]
struct Qwen4VitBlock<B: PrimBackend + TrainBackend> {
    norm1: Parameter<B>,
    norm2: Parameter<B>,
    q_proj: PolicyLinear<B>,
    k_proj: PolicyLinear<B>,
    v_proj: PolicyLinear<B>,
    o_proj: PolicyLinear<B>,
    fc1: PolicyLinear<B>,
    fc2: PolicyLinear<B>,
}

/// Trainable Qwen4 ViT Vision Encoder with 2D M-RoPE & Spatial Merger backward.
#[derive(Debug)]
pub struct Qwen4VisionTrainTower<B: PrimBackend + TrainBackend> {
    cfg: Qwen4VisionTrainConfig,
    vit_policy: SubmodulePolicy,
    rope_ops: Arc<SharedGemma4BwdOps<B>>,
    patch_embed: PolicyLinear<B>,
    blocks: Vec<Qwen4VitBlock<B>>,
    merger_fc1: PolicyLinear<B>,
    merger_fc2: PolicyLinear<B>,
}

impl<B: PrimBackend + TrainBackend> Qwen4VisionTrainTower<B> {
    /// Constructs a trainable [`Qwen4VisionTrainTower`].
    ///
    /// # Errors
    /// Propagates kernel loading or allocation errors.
    pub fn new(
        dev: &Device<B>,
        cfg: Qwen4VisionTrainConfig,
        vit_policy: SubmodulePolicy,
        merger_policy: SubmodulePolicy,
        lora_rank: usize,
        lora_alpha: f32,
    ) -> Result<Self> {
        if cfg.hidden_size == 0
            || cfg.num_heads == 0
            || !cfg.hidden_size.is_multiple_of(cfg.num_heads)
            || !(cfg.hidden_size / cfg.num_heads).is_multiple_of(4)
        {
            return Err(LmTrainError::Config(
                "Qwen4VisionTrainConfig invalid hidden_size/num_heads".to_owned(),
            ));
        }
        let rope_ops = Arc::new(dev.backend().load_gemma4_bwd_ops()?);
        let mk_lin = |name: String,
                      in_f: usize,
                      out_f: usize,
                      pol: SubmodulePolicy|
         -> Result<PolicyLinear<B>> {
            PolicyLinear::new(
                dev, name, in_f, out_f, false, pol, lora_rank, lora_alpha, 4, 32,
            )
        };
        let patch_embed = mk_lin(
            "qwen4_vit.patch_embed".to_owned(),
            cfg.patch_dim,
            cfg.hidden_size,
            vit_policy,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Qwen4VitBlock {
                norm1: Parameter::new(Tensor::ones(
                    dev,
                    [cfg.hidden_size],
                    tensa_core::DType::F32,
                )?),
                norm2: Parameter::new(Tensor::ones(
                    dev,
                    [cfg.hidden_size],
                    tensa_core::DType::F32,
                )?),
                q_proj: mk_lin(
                    format!("qwen4_vit.blocks.{i}.q_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    vit_policy,
                )?,
                k_proj: mk_lin(
                    format!("qwen4_vit.blocks.{i}.k_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    vit_policy,
                )?,
                v_proj: mk_lin(
                    format!("qwen4_vit.blocks.{i}.v_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    vit_policy,
                )?,
                o_proj: mk_lin(
                    format!("qwen4_vit.blocks.{i}.o_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size,
                    vit_policy,
                )?,
                fc1: mk_lin(
                    format!("qwen4_vit.blocks.{i}.fc1"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    vit_policy,
                )?,
                fc2: mk_lin(
                    format!("qwen4_vit.blocks.{i}.fc2"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    vit_policy,
                )?,
            });
        }
        let merged_in = cfg.hidden_size * cfg.spatial_merge.max(1);
        let merger_fc1 = mk_lin(
            "qwen4_vit.merger_fc1".to_owned(),
            merged_in,
            merged_in,
            merger_policy,
        )?;
        let merger_fc2 = mk_lin(
            "qwen4_vit.merger_fc2".to_owned(),
            merged_in,
            cfg.llm_hidden_size,
            merger_policy,
        )?;
        Ok(Self {
            cfg,
            vit_policy,
            rope_ops,
            patch_embed,
            blocks,
            merger_fc1,
            merger_fc2,
        })
    }

    /// Encodes `patches: [B, N, patch_dim]` with 2D grid coordinates `pos_x, pos_y: [N]` into
    /// spatially merged LLM visual tokens `[B, N / spatial_merge, llm_hidden_size]`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward(
        &self,
        patches: &Variable<B>,
        pos_x: &Tensor<B>,
        pos_y: &Tensor<B>,
    ) -> Result<Variable<B>> {
        let (bs, np) = (patches.dims()[0], patches.dims()[1]);
        let nh = self.cfg.num_heads;
        let hd = self.cfg.hidden_size / nh;
        let scale = (hd as f32).sqrt().recip();
        let mut h = self.patch_embed.forward(patches)?;

        for blk in &self.blocks {
            let n1 = rms_norm(&h, Some(&blk.norm1.var()), 1e-6)?;
            let q = blk
                .q_proj
                .forward(&n1)?
                .reshape([bs, np, nh, hd])?
                .transpose(1, 2)?;
            let k = blk
                .k_proj
                .forward(&n1)?
                .reshape([bs, np, nh, hd])?
                .transpose(1, 2)?;
            let v = blk
                .v_proj
                .forward(&n1)?
                .reshape([bs, np, nh, hd])?
                .transpose(1, 2)?;
            let q_rot = axial_rope_2d(
                Arc::clone(&self.rope_ops),
                &q,
                pos_x,
                pos_y,
                self.cfg.rope_theta,
            )?;
            let k_rot = axial_rope_2d(
                Arc::clone(&self.rope_ops),
                &k,
                pos_x,
                pos_y,
                self.cfg.rope_theta,
            )?;
            let attn = sdpa_general(&q_rot, &k_rot, &v, None, false, Some(scale))?
                .transpose(1, 2)?
                .reshape([bs, np, self.cfg.hidden_size])?;
            h = h.add(&blk.o_proj.forward(&attn)?)?;

            let n2 = rms_norm(&h, Some(&blk.norm2.var()), 1e-6)?;
            let ff = blk.fc1.forward(&n2)?.gelu()?;
            h = h.add(&blk.fc2.forward(&ff)?)?;
        }

        let sm = self.cfg.spatial_merge.max(1);
        if !np.is_multiple_of(sm) {
            return Err(LmTrainError::InvalidInput(format!(
                "Qwen4VisionTrainTower num_patches={np} must be divisible by spatial_merge={sm}"
            )));
        }
        let merged = h.reshape([bs, np / sm, self.cfg.hidden_size * sm])?;
        let m1 = self.merger_fc1.forward(&merged)?.gelu()?;
        self.merger_fc2.forward(&m1)
    }

    /// Collects all trainable leaf variables across the Qwen4 ViT & Spatial Merger.
    #[must_use]
    pub fn trainable_params(&self) -> Vec<NamedTrainableParam<B>> {
        let mut out = Vec::new();
        self.patch_embed.collect_params(1.0, &mut out);
        let train_norms = matches!(
            self.vit_policy,
            SubmodulePolicy::Full | SubmodulePolicy::Qat
        );
        for (i, b) in self.blocks.iter().enumerate() {
            if train_norms {
                out.push(NamedTrainableParam {
                    name: format!("qwen4_vit.blocks.{i}.norm1"),
                    var: b.norm1.var(),
                    lr_scale: 1.0,
                    apply_weight_decay: false,
                });
                out.push(NamedTrainableParam {
                    name: format!("qwen4_vit.blocks.{i}.norm2"),
                    var: b.norm2.var(),
                    lr_scale: 1.0,
                    apply_weight_decay: false,
                });
            }
            b.q_proj.collect_params(1.0, &mut out);
            b.k_proj.collect_params(1.0, &mut out);
            b.v_proj.collect_params(1.0, &mut out);
            b.o_proj.collect_params(1.0, &mut out);
            b.fc1.collect_params(1.0, &mut out);
            b.fc2.collect_params(1.0, &mut out);
        }
        self.merger_fc1.collect_params(1.0, &mut out);
        self.merger_fc2.collect_params(1.0, &mut out);
        out
    }
}
