//! Generic Trainable Vision Tower (`VisionTowerEncoder<B>`) implementing [`ModalityEncoder`]
//! for Vision-Language Models (`Qwen2.5-VL`, `Qwen3-VL`, `Gemma3/SigLIP2`, `Pixtral/LLaVA`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{
    Conv2dConfig, Variable, axial_rope_2d, conv2d, is_grad_enabled, layer_norm, no_grad, rms_norm,
    sdpa_general, swiglu,
};
use tensa_core::DType;
use tensa_graph::checkpoint;
use tensa_nn::Parameter;
use tensa_ops::{SharedGemma4BwdOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    ModalityEncoder, MultimodalWrapperConfig, NamedOptimParam, NamedTrainableParam, PolicyLinear,
    PolicyLinearSpec, map_ag, map_t,
    vlm_policy::{
        PatchEmbedMode, VisionMlpKind, VisionNormKind, VisionPosEmbKind, VisionTowerConfig,
    },
};
use crate::{
    error::{LmTrainError, Result},
    recipe_v2::SubmodulePolicy,
};

#[derive(Debug, Clone)]
enum VisionMlp<B: PrimBackend> {
    Gelu {
        fc1: PolicyLinear<B>,
        fc2: PolicyLinear<B>,
    },
    SwiGlu {
        gate_proj: PolicyLinear<B>,
        up_proj: PolicyLinear<B>,
        down_proj: PolicyLinear<B>,
    },
}

#[derive(Debug, Clone)]
struct VisionEncoderBlock<B: PrimBackend> {
    norm1_w: Parameter<B>,
    norm1_b: Option<Parameter<B>>,
    q_proj: PolicyLinear<B>,
    k_proj: PolicyLinear<B>,
    v_proj: PolicyLinear<B>,
    o_proj: PolicyLinear<B>,
    norm2_w: Parameter<B>,
    norm2_b: Option<Parameter<B>>,
    mlp: VisionMlp<B>,
}

/// Generic trainable Vision Tower implementing [`ModalityEncoder`] for VLM multimodal training.
#[derive(Debug, Clone)]
pub struct VisionTowerEncoder<B: PrimBackend> {
    cfg: VisionTowerConfig,
    policy: SubmodulePolicy,
    rope_ops: Option<Arc<SharedGemma4BwdOps<B>>>,
    patch_embed: PolicyLinear<B>,
    learned_pos_embed: Option<Parameter<B>>,
    blocks: Vec<VisionEncoderBlock<B>>,
    ln_post_w: Parameter<B>,
    ln_post_b: Option<Parameter<B>>,
    grad_checkpoint: Arc<AtomicBool>,
}

impl<B: PrimBackend + TrainBackend> VisionTowerEncoder<B> {
    /// Constructs a new [`VisionTowerEncoder`] governed by `wrapper_cfg.encoder_policy`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid configuration or backend allocation error.
    pub fn new(
        dev: &Device<B>,
        cfg: VisionTowerConfig,
        wrapper_cfg: &MultimodalWrapperConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let policy = wrapper_cfg.encoder_policy;
        let train_base = matches!(policy, SubmodulePolicy::Full | SubmodulePolicy::Qat);
        let d = cfg.hidden_size;
        let hd = d / cfg.num_heads;
        let qat_bits = wrapper_cfg.effective_encoder_qat_bits();

        let rope_ops = if cfg.pos_emb_kind == VisionPosEmbKind::Rotary2D && hd.is_multiple_of(4) {
            Some(Arc::new(dev.backend().load_gemma4_bwd_ops()?))
        } else {
            None
        };

        let mk_lin = |name: String, in_d: usize, out_d: usize, has_bias: bool| {
            PolicyLinear::new(
                dev,
                name,
                in_d,
                out_d,
                has_bias,
                policy,
                wrapper_cfg.adapter_rank,
                wrapper_cfg.adapter_alpha,
                qat_bits,
                wrapper_cfg.qat_group_size,
            )
        };

        let mk_norm = || -> Result<(Parameter<B>, Option<Parameter<B>>)> {
            let w = Parameter::with_requires_grad(
                Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
                train_base,
            );
            let b = if cfg.norm_kind == VisionNormKind::LayerNorm {
                Some(Parameter::with_requires_grad(
                    Tensor::zeros(dev, [d], DType::F32).map_err(map_t)?,
                    train_base,
                ))
            } else {
                None
            };
            Ok((w, b))
        };

        let patch_embed = mk_lin(
            "vision_tower.patch_embed".to_owned(),
            cfg.patch_dim(),
            d,
            cfg.use_bias,
        )?;

        let learned_pos_embed = if cfg.pos_emb_kind == VisionPosEmbKind::Learned2D {
            let max_p = cfg.max_patches.max(16);
            let init_t = Tensor::randn(dev, [1, max_p, d])
                .map_err(map_t)?
                .mul_scalar(0.02)
                .map_err(map_t)?;
            Some(Parameter::with_requires_grad(init_t, train_base))
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let pfx = format!("vision_tower.blocks.{l}");
            let (norm1_w, norm1_b) = mk_norm()?;
            let (norm2_w, norm2_b) = mk_norm()?;
            let mlp = match cfg.mlp_kind {
                VisionMlpKind::Gelu => VisionMlp::Gelu {
                    fc1: mk_lin(
                        format!("{pfx}.mlp.fc1"),
                        d,
                        cfg.intermediate_size,
                        cfg.use_bias,
                    )?,
                    fc2: mk_lin(
                        format!("{pfx}.mlp.fc2"),
                        cfg.intermediate_size,
                        d,
                        cfg.use_bias,
                    )?,
                },
                VisionMlpKind::SwiGlu => VisionMlp::SwiGlu {
                    gate_proj: mk_lin(
                        format!("{pfx}.mlp.gate_proj"),
                        d,
                        cfg.intermediate_size,
                        cfg.use_bias,
                    )?,
                    up_proj: mk_lin(
                        format!("{pfx}.mlp.up_proj"),
                        d,
                        cfg.intermediate_size,
                        cfg.use_bias,
                    )?,
                    down_proj: mk_lin(
                        format!("{pfx}.mlp.down_proj"),
                        cfg.intermediate_size,
                        d,
                        cfg.use_bias,
                    )?,
                },
            };
            blocks.push(VisionEncoderBlock {
                norm1_w,
                norm1_b,
                q_proj: mk_lin(format!("{pfx}.attn.q_proj"), d, d, cfg.use_bias)?,
                k_proj: mk_lin(format!("{pfx}.attn.k_proj"), d, d, cfg.use_bias)?,
                v_proj: mk_lin(format!("{pfx}.attn.v_proj"), d, d, cfg.use_bias)?,
                o_proj: mk_lin(format!("{pfx}.attn.o_proj"), d, d, cfg.use_bias)?,
                norm2_w,
                norm2_b,
                mlp,
            });
        }
        let (ln_post_w, ln_post_b) = mk_norm()?;

        Ok(Self {
            cfg,
            policy,
            rope_ops,
            patch_embed,
            learned_pos_embed,
            blocks,
            ln_post_w,
            ln_post_b,
            grad_checkpoint: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Returns the vision tower configuration.
    #[must_use]
    pub const fn config(&self) -> &VisionTowerConfig {
        &self.cfg
    }

    /// Returns `true` when the vision tower is completely frozen (`SubmodulePolicy::Freeze`).
    #[must_use]
    pub const fn is_frozen(&self) -> bool {
        matches!(self.policy, SubmodulePolicy::Freeze)
    }

    /// Output embedding width after spatial patch merging (`hidden_size * m * m`).
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.cfg.merged_output_dim()
    }

    /// Returns whether activation gradient checkpointing is enabled on ViT blocks.
    #[must_use]
    pub fn is_grad_checkpoint(&self) -> bool {
        self.grad_checkpoint.load(Ordering::Relaxed)
    }

    fn apply_norm(
        &self,
        x: &Variable<B>,
        w: &Variable<B>,
        b: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        match self.cfg.norm_kind {
            VisionNormKind::RmsNorm => rms_norm(x, Some(w), self.cfg.norm_eps).map_err(map_ag),
            VisionNormKind::LayerNorm => {
                layer_norm(x, Some(w), b, self.cfg.norm_eps).map_err(map_ag)
            }
        }
    }

    /// Extracts patches and spatial coordinates `(grid_h, grid_w)` from either a 4D `[B, C, H, W]`
    /// image tensor or a pre-patchified 3D `[B, N, patch_dim]` tensor.
    fn embed_patches(
        &self,
        raw_input: &Variable<B>,
        explicit_grid: Option<(usize, usize)>,
    ) -> Result<(Variable<B>, usize, usize)> {
        let dims = raw_input.dims();
        let m = self.cfg.spatial_merge_size.max(1);
        match dims.len() {
            4 => {
                let (b, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
                let p = self.cfg.patch_size;
                if c != self.cfg.in_channels {
                    return Err(LmTrainError::InvalidInput(format!(
                        "VisionTowerEncoder expects {} channels, got {c}",
                        self.cfg.in_channels
                    )));
                }
                if h == 0 || w == 0 || !h.is_multiple_of(p) || !w.is_multiple_of(p) {
                    return Err(LmTrainError::InvalidInput(format!(
                        "image dimensions ({h}x{w}) must be positive multiples of patch_size={p}"
                    )));
                }
                let gh = h / p;
                let gw = w / p;
                if !gh.is_multiple_of(m) || !gw.is_multiple_of(m) {
                    return Err(LmTrainError::InvalidInput(format!(
                        "patch grid ({gh}x{gw}) must be divisible by spatial_merge_size={m}"
                    )));
                }

                // True `Conv2d` patch stem when `PatchEmbedMode::Conv2d` and non-adapter policy,
                // sharing the exact underlying `[D, C * P * P]` weight matrix; unfolded
                // `PolicyLinear` when LoRA/DoRA/QAT or `PatchEmbedMode::Linear` is selected.
                let use_conv2d = self.cfg.patch_embed_mode == PatchEmbedMode::Conv2d
                    && matches!(self.policy, SubmodulePolicy::Freeze | SubmodulePolicy::Full);
                let tokens = if use_conv2d {
                    let w_conv = self
                        .patch_embed
                        .weight
                        .var()
                        .reshape([self.cfg.hidden_size, c, p, p])
                        .map_err(map_ag)?;
                    let b_conv = self.patch_embed.bias.as_ref().map(Parameter::var);
                    let conv_cfg = Conv2dConfig {
                        stride: (p, p),
                        padding: (0, 0),
                        dilation: (1, 1),
                        groups: 1,
                    };
                    let feat =
                        conv2d(raw_input, &w_conv, b_conv.as_ref(), conv_cfg).map_err(map_ag)?; // [B, D, gh, gw]
                    feat.permute(&[0, 2, 3, 1]).map_err(map_ag)? // [B, gh, gw, D]
                } else {
                    // Zero-copy unfold `[B, C, gh, p, gw, p] -> [B, gh, gw, C * p * p]`
                    let unfolded = raw_input
                        .reshape([b, c, gh, p, gw, p])
                        .map_err(map_ag)?
                        .permute(&[0, 2, 4, 1, 3, 5])
                        .map_err(map_ag)?
                        .reshape([b, gh * gw, c * p * p])
                        .map_err(map_ag)?;
                    self.patch_embed
                        .forward(&unfolded)?
                        .reshape([b, gh, gw, self.cfg.hidden_size])
                        .map_err(map_ag)?
                };

                // Reorder into `m x m` spatial merge blocks so contiguous `m*m` tokens form one
                // spatial window before the final patch merger reshape.
                let ordered = if m > 1 {
                    tokens
                        .reshape([b, gh / m, m, gw / m, m, self.cfg.hidden_size])
                        .map_err(map_ag)?
                        .permute(&[0, 1, 3, 2, 4, 5])
                        .map_err(map_ag)?
                        .reshape([b, gh * gw, self.cfg.hidden_size])
                        .map_err(map_ag)?
                } else {
                    tokens
                        .reshape([b, gh * gw, self.cfg.hidden_size])
                        .map_err(map_ag)?
                };
                Ok((ordered, gh, gw))
            }
            3 => {
                let (b, n, pd) = (dims[0], dims[1], dims[2]);
                if pd != self.cfg.patch_dim() {
                    return Err(LmTrainError::InvalidInput(format!(
                        "VisionTowerEncoder expects patch_dim={}, got {pd}",
                        self.cfg.patch_dim()
                    )));
                }
                let (gh, gw) = match explicit_grid {
                    Some((h, w)) => {
                        if h.saturating_mul(w) != n {
                            return Err(LmTrainError::InvalidInput(format!(
                                "explicit grid {h}x{w} does not match num_patches={n}"
                            )));
                        }
                        (h, w)
                    }
                    None => infer_grid_hw(n, m)?,
                };
                if !gh.is_multiple_of(m) || !gw.is_multiple_of(m) {
                    return Err(LmTrainError::InvalidInput(format!(
                        "patch grid ({gh}x{gw}) must be divisible by spatial_merge_size={m}"
                    )));
                }
                let projected = self.patch_embed.forward(raw_input)?;
                debug_assert_eq!(projected.dims(), &[b, n, self.cfg.hidden_size]);
                Ok((projected, gh, gw))
            }
            _ => Err(LmTrainError::InvalidInput(format!(
                "VisionTowerEncoder expects 4D [B, C, H, W] or 3D [B, N, patch_dim], got {dims:?}"
            ))),
        }
    }

    fn build_2d_coords(
        &self,
        dev: &Device<B>,
        gh: usize,
        gw: usize,
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        let m = self.cfg.spatial_merge_size.max(1);
        let n = gh * gw;
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for by in 0..(gh / m) {
            for bx in 0..(gw / m) {
                for dy in 0..m {
                    for dx in 0..m {
                        ys.push((by * m + dy) as f32);
                        xs.push((bx * m + dx) as f32);
                    }
                }
            }
        }
        let pos_x = Tensor::from_slice_f32(dev, &xs, [n]).map_err(map_t)?;
        let pos_y = Tensor::from_slice_f32(dev, &ys, [n]).map_err(map_t)?;
        Ok((pos_x, pos_y))
    }

    fn add_positional_embedding(
        &self,
        h: Variable<B>,
        gh: usize,
        gw: usize,
    ) -> Result<Variable<B>> {
        let n = gh * gw;
        match self.cfg.pos_emb_kind {
            VisionPosEmbKind::Rotary2D if self.rope_ops.is_some() => Ok(h),
            VisionPosEmbKind::Rotary2D | VisionPosEmbKind::Sinusoidal2D => {
                let vals = build_sinusoidal_2d_pos_emb(
                    gh,
                    gw,
                    self.cfg.spatial_merge_size.max(1),
                    self.cfg.hidden_size,
                );
                let pos_t = Tensor::from_slice_f32(h.device(), &vals, [1, n, self.cfg.hidden_size])
                    .map_err(map_t)?;
                let pos_t = if pos_t.dtype() != h.dtype() {
                    pos_t.to_dtype(h.dtype()).map_err(map_t)?
                } else {
                    pos_t
                };
                h.add(&Variable::constant(pos_t)).map_err(map_ag)
            }
            VisionPosEmbKind::Learned2D => {
                let Some(ref table) = self.learned_pos_embed else {
                    return Ok(h);
                };
                let max_p = table.data().dims()[1];
                let pos_var = if n <= max_p {
                    table.var().narrow(1, 0, n).map_err(map_ag)?
                } else {
                    // Fallback deterministic sinusoidal extension when an image exceeds
                    // `max_patches`.
                    let vals = build_sinusoidal_2d_pos_emb(
                        gh,
                        gw,
                        self.cfg.spatial_merge_size.max(1),
                        self.cfg.hidden_size,
                    );
                    Variable::constant(
                        Tensor::from_slice_f32(h.device(), &vals, [1, n, self.cfg.hidden_size])
                            .map_err(map_t)?,
                    )
                };
                let pos_var = if pos_var.dtype() != h.dtype() {
                    pos_var.to_dtype(h.dtype()).map_err(map_ag)?
                } else {
                    pos_var
                };
                h.add(&pos_var).map_err(map_ag)
            }
        }
    }

    fn run_block(
        &self,
        blk: &VisionEncoderBlock<B>,
        hidden: &Variable<B>,
        pos_xy: Option<(&Tensor<B>, &Tensor<B>)>,
    ) -> Result<Variable<B>> {
        let d = self.cfg.hidden_size;
        let nh = self.cfg.num_heads;
        let hd = d / nh;
        let scale = (hd as f32).sqrt().recip();
        let norm_kind = self.cfg.norm_kind;
        let eps = self.cfg.norm_eps;
        let rope_theta = self.cfg.rope_theta;

        if self.is_grad_checkpoint() && is_grad_enabled() {
            let mut vars: Vec<Variable<B>> = Vec::with_capacity(32);
            vars.push(hidden.clone());
            vars.push(blk.norm1_w.var());
            let has_n1b = if let Some(ref b) = blk.norm1_b {
                vars.push(b.var());
                true
            } else {
                false
            };
            let q_spec: PolicyLinearSpec<B> = blk.q_proj.push_checkpoint_vars(&mut vars);
            let k_spec: PolicyLinearSpec<B> = blk.k_proj.push_checkpoint_vars(&mut vars);
            let v_spec: PolicyLinearSpec<B> = blk.v_proj.push_checkpoint_vars(&mut vars);
            let o_spec: PolicyLinearSpec<B> = blk.o_proj.push_checkpoint_vars(&mut vars);
            vars.push(blk.norm2_w.var());
            let has_n2b = if let Some(ref b) = blk.norm2_b {
                vars.push(b.var());
                true
            } else {
                false
            };
            let (is_swiglu, mlp_specs) = match &blk.mlp {
                VisionMlp::Gelu { fc1, fc2 } => (
                    false,
                    vec![
                        fc1.push_checkpoint_vars(&mut vars),
                        fc2.push_checkpoint_vars(&mut vars),
                    ],
                ),
                VisionMlp::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => (
                    true,
                    vec![
                        gate_proj.push_checkpoint_vars(&mut vars),
                        up_proj.push_checkpoint_vars(&mut vars),
                        down_proj.push_checkpoint_vars(&mut vars),
                    ],
                ),
            };
            let rope_ops = self.rope_ops.clone();
            let pos_pair = pos_xy.map(|(px, py)| (px.clone(), py.clone()));
            let refs: Vec<&Variable<B>> = vars.iter().collect();

            return checkpoint(&refs, move |ins| {
                let x = &ins[0];
                let (b, n) = (x.dims()[0], x.dims()[1]);
                let mut cur = 1_usize;
                let n1w = &ins[cur];
                cur += 1;
                let n1b = if has_n1b {
                    let v = &ins[cur];
                    cur += 1;
                    Some(v)
                } else {
                    None
                };
                let n1 = match norm_kind {
                    VisionNormKind::RmsNorm => rms_norm(x, Some(n1w), eps)?,
                    VisionNormKind::LayerNorm => layer_norm(x, Some(n1w), n1b, eps)?,
                };
                let q = q_spec
                    .forward_from_slice(&n1, ins, &mut cur)?
                    .reshape([b, n, nh, hd])?
                    .transpose(1, 2)?;
                let k = k_spec
                    .forward_from_slice(&n1, ins, &mut cur)?
                    .reshape([b, n, nh, hd])?
                    .transpose(1, 2)?;
                let v = v_spec
                    .forward_from_slice(&n1, ins, &mut cur)?
                    .reshape([b, n, nh, hd])?
                    .transpose(1, 2)?;
                let (q_rot, k_rot) = match (&rope_ops, &pos_pair) {
                    (Some(ops), Some((px, py))) => (
                        axial_rope_2d(Arc::clone(ops), &q, px, py, rope_theta)?,
                        axial_rope_2d(Arc::clone(ops), &k, px, py, rope_theta)?,
                    ),
                    _ => (q, k),
                };
                let attn = sdpa_general(&q_rot, &k_rot, &v, None, false, Some(scale))?
                    .transpose(1, 2)?
                    .reshape([b, n, d])?;
                let h = x.add(&o_spec.forward_from_slice(&attn, ins, &mut cur)?)?;

                let n2w = &ins[cur];
                cur += 1;
                let n2b = if has_n2b {
                    let v = &ins[cur];
                    cur += 1;
                    Some(v)
                } else {
                    None
                };
                let n2 = match norm_kind {
                    VisionNormKind::RmsNorm => rms_norm(&h, Some(n2w), eps)?,
                    VisionNormKind::LayerNorm => layer_norm(&h, Some(n2w), n2b, eps)?,
                };
                let ffn = if is_swiglu {
                    let gate = mlp_specs[0].forward_from_slice(&n2, ins, &mut cur)?;
                    let up = mlp_specs[1].forward_from_slice(&n2, ins, &mut cur)?;
                    mlp_specs[2].forward_from_slice(&swiglu(&gate, &up)?, ins, &mut cur)?
                } else {
                    let fc1 = mlp_specs[0]
                        .forward_from_slice(&n2, ins, &mut cur)?
                        .gelu()?;
                    mlp_specs[1].forward_from_slice(&fc1, ins, &mut cur)?
                };
                h.add(&ffn)
            })
            .map_err(|e| LmTrainError::Config(e.to_string()));
        }

        let (b, n) = (hidden.dims()[0], hidden.dims()[1]);
        let n1b = blk.norm1_b.as_ref().map(Parameter::var);
        let n1 = self.apply_norm(hidden, &blk.norm1_w.var(), n1b.as_ref())?;
        let q = blk
            .q_proj
            .forward(&n1)?
            .reshape([b, n, nh, hd])
            .map_err(map_ag)?
            .transpose(1, 2)
            .map_err(map_ag)?;
        let k = blk
            .k_proj
            .forward(&n1)?
            .reshape([b, n, nh, hd])
            .map_err(map_ag)?
            .transpose(1, 2)
            .map_err(map_ag)?;
        let v = blk
            .v_proj
            .forward(&n1)?
            .reshape([b, n, nh, hd])
            .map_err(map_ag)?
            .transpose(1, 2)
            .map_err(map_ag)?;

        let (q_rot, k_rot) = match (&self.rope_ops, pos_xy) {
            (Some(ops), Some((px, py))) => (
                axial_rope_2d(Arc::clone(ops), &q, px, py, rope_theta).map_err(map_ag)?,
                axial_rope_2d(Arc::clone(ops), &k, px, py, rope_theta).map_err(map_ag)?,
            ),
            _ => (q, k),
        };

        let attn = sdpa_general(&q_rot, &k_rot, &v, None, false, Some(scale))
            .map_err(map_ag)?
            .transpose(1, 2)
            .map_err(map_ag)?
            .reshape([b, n, d])
            .map_err(map_ag)?;
        let h = hidden.add(&blk.o_proj.forward(&attn)?).map_err(map_ag)?;

        let n2b = blk.norm2_b.as_ref().map(Parameter::var);
        let n2 = self.apply_norm(&h, &blk.norm2_w.var(), n2b.as_ref())?;
        let ffn = match &blk.mlp {
            VisionMlp::Gelu { fc1, fc2 } => {
                let h1 = fc1.forward(&n2)?.gelu().map_err(map_ag)?;
                fc2.forward(&h1)?
            }
            VisionMlp::SwiGlu {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let gate = gate_proj.forward(&n2)?;
                let up = up_proj.forward(&n2)?;
                down_proj.forward(&swiglu(&gate, &up).map_err(map_ag)?)?
            }
        };
        h.add(&ffn).map_err(map_ag)
    }

    fn encode_inner(
        &self,
        raw_input: &Variable<B>,
        explicit_grid: Option<(usize, usize)>,
    ) -> Result<Variable<B>> {
        let (mut h, gh, gw) = self.embed_patches(raw_input, explicit_grid)?;
        h = self.add_positional_embedding(h, gh, gw)?;

        let pos_xy = if self.rope_ops.is_some() {
            Some(self.build_2d_coords(h.device(), gh, gw)?)
        } else {
            None
        };
        let pos_ref = pos_xy.as_ref().map(|(x, y)| (x, y));

        for blk in &self.blocks {
            h = self.run_block(blk, &h, pos_ref)?;
        }

        let ln_b = self.ln_post_b.as_ref().map(Parameter::var);
        let normed = self.apply_norm(&h, &self.ln_post_w.var(), ln_b.as_ref())?;

        // Spatial `m x m` patch merger (`[B, N, D] -> [B, N / m^2, D * m^2]`).
        let m = self.cfg.spatial_merge_size.max(1);
        if m > 1 {
            let b = normed.dims()[0];
            let n = normed.dims()[1];
            let m2 = m * m;
            normed
                .reshape([b, n / m2, self.cfg.hidden_size * m2])
                .map_err(map_ag)
        } else {
            Ok(normed)
        }
    }

    /// Encodes `raw_input` with explicit `(grid_h, grid_w)` spatial patch grid metadata.
    ///
    /// Executes inside `no_grad` and returns a detached leaf when [`Self::is_frozen`] is `true`,
    /// eliminating intermediate vision activation memory from the autograd graph.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn encode_with_grid(
        &self,
        raw_input: &Variable<B>,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Variable<B>> {
        if self.is_frozen() {
            let detached = no_grad(|| self.encode_inner(raw_input, Some((grid_h, grid_w))))?;
            Ok(Variable::constant(detached.data().clone()))
        } else {
            self.encode_inner(raw_input, Some((grid_h, grid_w)))
        }
    }
}

impl<B: PrimBackend + TrainBackend> ModalityEncoder<B> for VisionTowerEncoder<B> {
    fn encode(&self, raw_input: &Variable<B>) -> Result<Variable<B>> {
        if self.is_frozen() {
            let detached = no_grad(|| self.encode_inner(raw_input, None))?;
            Ok(Variable::constant(detached.data().clone()))
        } else {
            self.encode_inner(raw_input, None)
        }
    }

    fn collect_trainable_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>) {
        let mut optim_params = Vec::new();
        self.collect_optim_params(lr_scale, &mut optim_params);
        for p in optim_params {
            out.push(NamedTrainableParam {
                name: p.name,
                var: p.param.var(),
                lr_scale: p.lr_scale,
                apply_weight_decay: p.apply_weight_decay,
            });
        }
    }

    fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        if self.is_frozen() {
            return;
        }
        self.patch_embed.collect_optim_params(lr_scale, out);
        if let Some(ref pos) = self.learned_pos_embed
            && pos.requires_grad()
        {
            out.push(NamedOptimParam {
                name: "vision_tower.pos_embed".to_owned(),
                param: pos.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        for (l, blk) in self.blocks.iter().enumerate() {
            let pfx = format!("vision_tower.blocks.{l}");
            if blk.norm1_w.requires_grad() {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.norm1.weight"),
                    param: blk.norm1_w.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            if let Some(ref b) = blk.norm1_b
                && b.requires_grad()
            {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.norm1.bias"),
                    param: b.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            blk.q_proj.collect_optim_params(lr_scale, out);
            blk.k_proj.collect_optim_params(lr_scale, out);
            blk.v_proj.collect_optim_params(lr_scale, out);
            blk.o_proj.collect_optim_params(lr_scale, out);
            if blk.norm2_w.requires_grad() {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.norm2.weight"),
                    param: blk.norm2_w.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            if let Some(ref b) = blk.norm2_b
                && b.requires_grad()
            {
                out.push(NamedOptimParam {
                    name: format!("{pfx}.norm2.bias"),
                    param: b.clone(),
                    lr_scale,
                    apply_weight_decay: false,
                });
            }
            match &blk.mlp {
                VisionMlp::Gelu { fc1, fc2 } => {
                    fc1.collect_optim_params(lr_scale, out);
                    fc2.collect_optim_params(lr_scale, out);
                }
                VisionMlp::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    gate_proj.collect_optim_params(lr_scale, out);
                    up_proj.collect_optim_params(lr_scale, out);
                    down_proj.collect_optim_params(lr_scale, out);
                }
            }
        }
        if self.ln_post_w.requires_grad() {
            out.push(NamedOptimParam {
                name: "vision_tower.ln_post.weight".to_owned(),
                param: self.ln_post_w.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref b) = self.ln_post_b
            && b.requires_grad()
        {
            out.push(NamedOptimParam {
                name: "vision_tower.ln_post.bias".to_owned(),
                param: b.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
    }

    fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        self.patch_embed.collect_all_parameters(out);
        if let Some(ref pos) = self.learned_pos_embed {
            out.insert("vision_tower.pos_embed".to_owned(), pos.clone());
        }
        for (l, blk) in self.blocks.iter().enumerate() {
            let pfx = format!("vision_tower.blocks.{l}");
            out.insert(format!("{pfx}.norm1.weight"), blk.norm1_w.clone());
            if let Some(ref b) = blk.norm1_b {
                out.insert(format!("{pfx}.norm1.bias"), b.clone());
            }
            blk.q_proj.collect_all_parameters(out);
            blk.k_proj.collect_all_parameters(out);
            blk.v_proj.collect_all_parameters(out);
            blk.o_proj.collect_all_parameters(out);
            out.insert(format!("{pfx}.norm2.weight"), blk.norm2_w.clone());
            if let Some(ref b) = blk.norm2_b {
                out.insert(format!("{pfx}.norm2.bias"), b.clone());
            }
            match &blk.mlp {
                VisionMlp::Gelu { fc1, fc2 } => {
                    fc1.collect_all_parameters(out);
                    fc2.collect_all_parameters(out);
                }
                VisionMlp::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    gate_proj.collect_all_parameters(out);
                    up_proj.collect_all_parameters(out);
                    down_proj.collect_all_parameters(out);
                }
            }
        }
        out.insert(
            "vision_tower.ln_post.weight".to_owned(),
            self.ln_post_w.clone(),
        );
        if let Some(ref b) = self.ln_post_b {
            out.insert("vision_tower.ln_post.bias".to_owned(), b.clone());
        }
    }

    fn set_qat_active(&self, active: bool) {
        self.patch_embed.set_qat_active(active);
        for blk in &self.blocks {
            blk.q_proj.set_qat_active(active);
            blk.k_proj.set_qat_active(active);
            blk.v_proj.set_qat_active(active);
            blk.o_proj.set_qat_active(active);
            match &blk.mlp {
                VisionMlp::Gelu { fc1, fc2 } => {
                    fc1.set_qat_active(active);
                    fc2.set_qat_active(active);
                }
                VisionMlp::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    gate_proj.set_qat_active(active);
                    up_proj.set_qat_active(active);
                    down_proj.set_qat_active(active);
                }
            }
        }
    }

    fn set_grad_checkpoint(&self, enabled: bool) {
        self.grad_checkpoint.store(enabled, Ordering::Relaxed);
    }
}

fn infer_grid_hw(n: usize, m: usize) -> Result<(usize, usize)> {
    let m2 = m.saturating_mul(m).max(1);
    if n == 0 || !n.is_multiple_of(m2) {
        return Err(LmTrainError::InvalidInput(format!(
            "cannot infer 2D patch grid for num_patches={n} with spatial_merge_size={m}"
        )));
    }
    let root = (n as f64).sqrt().round() as usize;
    if root * root == n && root.is_multiple_of(m) {
        return Ok((root, root));
    }
    let mut best_h = m;
    let mut h = m;
    while h * h <= n {
        if n.is_multiple_of(h) && (n / h).is_multiple_of(m) {
            best_h = h;
        }
        h += m;
    }
    let w = n / best_h;
    if best_h * w == n && w.is_multiple_of(m) {
        Ok((best_h, w))
    } else {
        Err(LmTrainError::InvalidInput(format!(
            "cannot factor num_patches={n} into multiples of spatial_merge_size={m}"
        )))
    }
}

/// Builds deterministic 2D sinusoidal positional embeddings `[gh * gw, channels]` in spatial-merge
/// block order.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn build_sinusoidal_2d_pos_emb(
    gh: usize,
    gw: usize,
    spatial_merge_size: usize,
    channels: usize,
) -> Vec<f32> {
    let m = spatial_merge_size.max(1);
    let n = gh * gw;
    let mut out = vec![0.0_f32; n * channels];
    let quarter = channels / 4;
    if quarter == 0 || n == 0 {
        return out;
    }
    let freqs: Vec<f64> = (0..quarter)
        .map(|i| 1.0 / 10_000.0_f64.powf((i as f64) / (quarter as f64)))
        .collect();
    let mut idx = 0_usize;
    for by in 0..(gh / m) {
        for bx in 0..(gw / m) {
            for dy in 0..m {
                for dx in 0..m {
                    let y = (by * m + dy) as f64;
                    let x = (bx * m + dx) as f64;
                    let row = idx * channels;
                    for (i, &w) in freqs.iter().enumerate() {
                        let ay = y * w;
                        let ax = x * w;
                        out[row + i] = ay.sin() as f32;
                        out[row + quarter + i] = ay.cos() as f32;
                        out[row + 2 * quarter + i] = ax.sin() as f32;
                        out[row + 3 * quarter + i] = ax.cos() as f32;
                    }
                    idx += 1;
                }
            }
        }
    }
    out
}
