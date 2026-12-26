//! Conditional Flow Matching (CFM) `DiT` estimator (`cfm_estimator.safetensors`) and all-GPU
//! 25-step Euler ODE solver with Classifier-Free Guidance (CFG) on native Apple Metal.

use std::{path::Path, sync::Arc};

use crate::metal_runtime::{BufferSlice, CommandBatch, MetalBuffer, ScratchArena, ops::UnaryAct};

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f32_to_bf16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let rounding = 0x7FFF_u32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn load_bf16_shaped(
    weights: &FilteredWeights,
    key: &str,
    expected_shape: &[usize],
    rt: &CoreMetal,
) -> Result<Arc<MetalBuffer>> {
    let t = weights
        .tensors
        .get(key)
        .ok_or_else(|| IndexTtsError::weight_load(key, "missing CFM tensor"))?;
    if t.shape != expected_shape {
        return Err(IndexTtsError::weight_load(
            key,
            format!("expected {expected_shape:?}, got {:?}", t.shape),
        ));
    }
    let vals = t.as_f32()?;
    let bf16_bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    Ok(Arc::new(
        rt.ctx.buffer_from_slice(&bf16_bits).map_err(metal_err)?,
    ))
}

fn load_fused_bf16_shaped(
    weights: &FilteredWeights,
    key_a: &str,
    key_b: &str,
    expected_part_shape: &[usize],
    rt: &CoreMetal,
) -> Result<Arc<MetalBuffer>> {
    let ta = weights
        .tensors
        .get(key_a)
        .ok_or_else(|| IndexTtsError::weight_load(key_a, "missing CFM tensor"))?;
    let tb = weights
        .tensors
        .get(key_b)
        .ok_or_else(|| IndexTtsError::weight_load(key_b, "missing CFM tensor"))?;
    if ta.shape != expected_part_shape || tb.shape != expected_part_shape {
        return Err(IndexTtsError::weight_load(
            key_a,
            format!(
                "expected {expected_part_shape:?} for fused pair, got {:?} and {:?}",
                ta.shape, tb.shape
            ),
        ));
    }
    let va = ta.as_f32()?;
    let vb = tb.as_f32()?;
    let mut bf16_bits = Vec::with_capacity(va.len() + vb.len());
    bf16_bits.extend(va.iter().map(|&v| f32_to_bf16_bits(v)));
    bf16_bits.extend(vb.iter().map(|&v| f32_to_bf16_bits(v)));
    Ok(Arc::new(
        rt.ctx.buffer_from_slice(&bf16_bits).map_err(metal_err)?,
    ))
}

use crate::core::{
    error::{IndexTtsError, Result},
    models::{
        CoreMetal, FilteredWeights, ModelWeightKind, SafeTensorsLoader, Tensor, metal::metal_err,
    },
};

/// Transformer & `WaveNet` model dimension (`512`).
pub const CFM_DIM: usize = 512;
/// Number of U-ViT Transformer layers (`13`).
pub const CFM_NUM_LAYERS: usize = 13;
/// Number of attention heads (`8`).
pub const CFM_NUM_HEADS: usize = 8;
/// Per-head dimension (`64`).
pub const CFM_HEAD_DIM: usize = 64;
/// `RoPE` theta base (`10000.0`).
pub const CFM_ROPE_BASE: f32 = 10_000.0;
/// `RMSNorm` epsilon (`1e-5`).
pub const CFM_NORM_EPS: f32 = 1e-5;
/// `SwiGLU` intermediate dimension (`1536`).
pub const CFM_INTERMEDIATE: usize = 1_536;
/// Mel spectrogram channel dimension (`80`).
pub const CFM_IN_CHANNELS: usize = 80;
/// Speaker style vector dimension (`192`).
pub const CFM_STYLE_DIM: usize = 192;
/// Number of `WaveNet` residual layers (`8`).
pub const CFM_WN_LAYERS: usize = 8;
/// `WaveNet` convolution kernel size (`5`).
pub const CFM_WN_KERNEL: usize = 5;
/// Merged input dimension before `cond_x_merge_linear` (`80 + 80 + 512 + 192 = 864`).
pub const CFM_MERGED_IN_DIM: usize = CFM_IN_CHANNELS * 2 + CFM_DIM + CFM_STYLE_DIM;

const SKIP_SPLIT_LAYER: usize = CFM_NUM_LAYERS / 2;
const FINAL_NORM_EPS: f32 = 1e-6;
const ATTN_SCALE: f32 = 0.125;

/// Precomputes rotary position embedding cosine/sine tables `[seq_len, 32, 2]`.
///
/// # Errors
///
/// Returns [`IndexTtsError::Validation`] if `seq_len == 0`.
#[allow(clippy::cast_precision_loss)]
pub fn compute_rope_freqs(seq_len: usize) -> Result<Tensor> {
    if seq_len == 0 {
        return Err(IndexTtsError::validation(
            "seq_len",
            "seq_len must be >= 1 for RoPE frequency table",
        ));
    }
    let half_dim = CFM_HEAD_DIM / 2;
    let mut inv_freqs = Vec::with_capacity(half_dim);
    for k in 0..half_dim {
        let exponent = (2 * k) as f32 / (CFM_HEAD_DIM as f32);
        inv_freqs.push(1.0_f32 / CFM_ROPE_BASE.powf(exponent));
    }
    let mut table = Vec::with_capacity(seq_len * half_dim * 2);
    for t in 0..seq_len {
        let t_f32 = t as f32;
        for &freq in &inv_freqs {
            let angle = t_f32 * freq;
            table.push(angle.cos());
            table.push(angle.sin());
        }
    }
    let rt = CoreMetal::shared()?;
    Tensor::from_f32_slice(&rt, &table, &[seq_len, half_dim, 2])
}

#[allow(clippy::cast_precision_loss)]
fn build_rope_cos_sin(rt: &CoreMetal, seq_len: usize) -> Result<(MetalBuffer, MetalBuffer)> {
    let half_dim = CFM_HEAD_DIM / 2;
    let mut inv_freqs = Vec::with_capacity(half_dim);
    for k in 0..half_dim {
        let exponent = (2 * k) as f32 / (CFM_HEAD_DIM as f32);
        inv_freqs.push(1.0_f32 / CFM_ROPE_BASE.powf(exponent));
    }
    let mut cos_v = Vec::with_capacity(seq_len * half_dim);
    let mut sin_v = Vec::with_capacity(seq_len * half_dim);
    for t in 0..seq_len {
        let tf = t as f32;
        for &freq in &inv_freqs {
            let angle = tf * freq;
            cos_v.push(angle.cos());
            sin_v.push(angle.sin());
        }
    }
    Ok((
        rt.ctx.buffer_from_slice(&cos_v).map_err(metal_err)?,
        rt.ctx.buffer_from_slice(&sin_v).map_err(metal_err)?,
    ))
}

#[derive(Debug, Clone)]
struct TimestepEmbedder {
    freqs_1000: Vec<f32>,
    mlp0_weight: Arc<MetalBuffer>,
    mlp0_bias: Arc<MetalBuffer>,
    mlp2_weight: Arc<MetalBuffer>,
    mlp2_bias: Arc<MetalBuffer>,
}

impl TimestepEmbedder {
    #[allow(clippy::cast_precision_loss)]
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        let half = 128_usize;
        let ln_10000 = 10_000.0_f32.ln();
        let mut freqs_1000 = Vec::with_capacity(half);
        for k in 0..half {
            freqs_1000.push(1000.0_f32 * (-ln_10000 * (k as f32) / (half as f32)).exp());
        }
        Ok(Self {
            freqs_1000,
            mlp0_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.mlp.layers.0.weight"),
                &[CFM_DIM, 256],
                rt,
            )?,
            mlp0_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.mlp.layers.0.bias"),
                &[CFM_DIM],
                rt,
            )?,
            mlp2_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.mlp.layers.2.weight"),
                &[CFM_DIM, CFM_DIM],
                rt,
            )?,
            mlp2_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.mlp.layers.2.bias"),
                &[CFM_DIM],
                rt,
            )?,
        })
    }

    /// Precomputes `[n_steps, 512]` timestep embeddings for `t_vals` on GPU in one batch.
    fn precompute_table(&self, rt: &CoreMetal, t_vals: &[f32]) -> Result<MetalBuffer> {
        let n = t_vals.len();
        let mut sincos = Vec::with_capacity(n * 256);
        for &t in t_vals {
            for &f in &self.freqs_1000 {
                sincos.push((t * f).cos());
            }
            for &f in &self.freqs_1000 {
                sincos.push((t * f).sin());
            }
        }
        let in_buf = rt.ctx.buffer_from_slice(&sincos).map_err(metal_err)?;
        let mid_buf = rt.ctx.alloc_buffer(n * CFM_DIM * 4).map_err(metal_err)?;
        let out_buf = rt.ctx.alloc_buffer(n * CFM_DIM * 4).map_err(metal_err)?;
        let batch = rt.ctx.begin_batch().map_err(metal_err)?;
        rt.ops.matmul_f32(
            &batch,
            in_buf.as_slice(),
            self.mlp0_weight.as_slice(),
            Some(self.mlp0_bias.as_slice()),
            mid_buf.as_slice(),
            n,
            256,
            CFM_DIM,
        );
        rt.ops.unary_act_f32(
            &batch,
            mid_buf.as_slice(),
            mid_buf.as_slice(),
            n * CFM_DIM,
            UnaryAct::Silu,
        );
        rt.ops.matmul_f32(
            &batch,
            mid_buf.as_slice(),
            self.mlp2_weight.as_slice(),
            Some(self.mlp2_bias.as_slice()),
            out_buf.as_slice(),
            n,
            CFM_DIM,
            CFM_DIM,
        );
        batch.commit_and_wait().map_err(metal_err)?;
        Ok(out_buf)
    }
}

#[derive(Debug, Clone)]
struct AdaLn {
    proj_weight: Arc<MetalBuffer>,
    proj_bias: Arc<MetalBuffer>,
    norm_weight: Arc<MetalBuffer>,
}

impl AdaLn {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            proj_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.project_layer.weight"),
                &[CFM_DIM * 2, CFM_DIM],
                rt,
            )?,
            proj_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.project_layer.bias"),
                &[CFM_DIM * 2],
                rt,
            )?,
            norm_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.norm.weight"),
                &[CFM_DIM],
                rt,
            )?,
        })
    }

    /// Encodes `w * RMSNorm(x) + b` where `c_row` is a single `[512]` timestep vector shared
    /// across all `rows` (`2 * T`) of `x`.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::many_single_char_names
    )]
    fn encode_bf16(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        c_row: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let wb = arena.alloc_f32(CFM_DIM * 2)?;

        rt.ops.matmul_f32(
            batch,
            c_row,
            self.proj_weight.as_slice(),
            Some(self.proj_bias.as_slice()),
            wb,
            1,
            CFM_DIM,
            CFM_DIM * 2,
        );
        rt.ops.rmsnorm_adaln_bf16(
            batch,
            x,
            self.norm_weight.as_slice(),
            wb,
            dst,
            rows,
            CFM_DIM,
            CFM_NORM_EPS,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct TransformerBlock {
    norm1: AdaLn,
    wqkv_weight: Arc<MetalBuffer>,
    wo_weight: Arc<MetalBuffer>,
    norm2: AdaLn,
    w13_weight: Arc<MetalBuffer>,
    w2_weight: Arc<MetalBuffer>,
    skip_in_weight: Arc<MetalBuffer>,
    skip_in_bias: Arc<MetalBuffer>,
}

impl TransformerBlock {
    fn from_weights(weights: &FilteredWeights, layer_idx: usize, rt: &CoreMetal) -> Result<Self> {
        let prefix = format!("transformer.layers.{layer_idx}");
        Ok(Self {
            norm1: AdaLn::from_weights(weights, &format!("{prefix}.attention_norm"), rt)?,
            wqkv_weight: load_bf16_shaped(
                weights,
                &format!("{prefix}.attention.wqkv.weight"),
                &[CFM_DIM * 3, CFM_DIM],
                rt,
            )?,
            wo_weight: load_bf16_shaped(
                weights,
                &format!("{prefix}.attention.wo.weight"),
                &[CFM_DIM, CFM_DIM],
                rt,
            )?,
            norm2: AdaLn::from_weights(weights, &format!("{prefix}.ffn_norm"), rt)?,
            w13_weight: load_fused_bf16_shaped(
                weights,
                &format!("{prefix}.feed_forward.w1.weight"),
                &format!("{prefix}.feed_forward.w3.weight"),
                &[CFM_INTERMEDIATE, CFM_DIM],
                rt,
            )?,
            w2_weight: load_bf16_shaped(
                weights,
                &format!("{prefix}.feed_forward.w2.weight"),
                &[CFM_DIM, CFM_INTERMEDIATE],
                rt,
            )?,
            skip_in_weight: load_bf16_shaped(
                weights,
                &format!("{prefix}.skip_in_linear.weight"),
                &[CFM_DIM, CFM_DIM * 2],
                rt,
            )?,
            skip_in_bias: load_bf16_shaped(
                weights,
                &format!("{prefix}.skip_in_linear.bias"),
                &[CFM_DIM],
                rt,
            )?,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::many_single_char_names
    )]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        c_row: BufferSlice<'_>,
        skip_in: Option<BufferSlice<'_>>,
        cos_table: BufferSlice<'_>,
        sin_table: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let x_in = if let Some(skip) = skip_in {
            let cat = arena.alloc_f16(rows * CFM_DIM * 2)?;
            let fused = arena.alloc_f16(rows * CFM_DIM)?;
            rt.ops
                .concat_last_dim_bf16(batch, x, skip, cat, rows, CFM_DIM, CFM_DIM);
            rt.ops
                .linear_bf16(
                    batch,
                    cat,
                    &self.skip_in_weight,
                    Some(&self.skip_in_bias),
                    fused,
                    rows,
                    CFM_DIM * 2,
                    CFM_DIM,
                )
                .map_err(metal_err)?;
            fused
        } else {
            x
        };

        // 1. Fused AdaLN + QKV + fused split/RoPE + tiled FlashAttention-2 + Wo + residual
        let n1 = arena.alloc_f16(rows * CFM_DIM)?;
        let qkv = arena.alloc_f16(rows * CFM_DIM * 3)?;
        let q = arena.alloc_f16(rows * CFM_DIM)?;
        let k = arena.alloc_f16(rows * CFM_DIM)?;
        let v = arena.alloc_f16(rows * CFM_DIM)?;
        let attn = arena.alloc_f16(rows * CFM_DIM)?;
        let hidden = arena.alloc_f16(rows * CFM_DIM)?;

        self.norm1
            .encode_bf16(rt, batch, arena, x_in, c_row, n1, rows)?;
        rt.ops
            .linear_bf16(
                batch,
                n1,
                &self.wqkv_weight,
                None,
                qkv,
                rows,
                CFM_DIM,
                CFM_DIM * 3,
            )
            .map_err(metal_err)?;
        rt.ops.split_qkv_rope_traditional_bf16(
            batch,
            qkv,
            q,
            k,
            v,
            cos_table,
            sin_table,
            b,
            t,
            CFM_NUM_HEADS,
            CFM_HEAD_DIM,
        );
        rt.ops.sdpa_full_d64_bf16(
            batch,
            q,
            k,
            v,
            attn,
            b,
            t,
            t,
            CFM_NUM_HEADS,
            CFM_NUM_HEADS,
            ATTN_SCALE,
        );
        // Reuse n1 as attn_out
        rt.ops
            .linear_bf16(
                batch,
                attn,
                &self.wo_weight,
                None,
                n1,
                rows,
                CFM_DIM,
                CFM_DIM,
            )
            .map_err(metal_err)?;
        rt.ops
            .add_scaled_bf16(batch, x_in, n1, hidden, 1.0, rows * CFM_DIM)
            .map_err(metal_err)?;

        // 2. Fused AdaLN + fused Gate/Up SwiGLU FFN + residual
        let n2 = n1;
        let gate_up = arena.alloc_f16(rows * CFM_INTERMEDIATE * 2)?;
        let swiglu = arena.alloc_f16(rows * CFM_INTERMEDIATE)?;
        self.norm2
            .encode_bf16(rt, batch, arena, hidden, c_row, n2, rows)?;
        rt.ops
            .linear_bf16(
                batch,
                n2,
                &self.w13_weight,
                None,
                gate_up,
                rows,
                CFM_DIM,
                CFM_INTERMEDIATE * 2,
            )
            .map_err(metal_err)?;
        rt.ops
            .swiglu_split_bf16(batch, gate_up, swiglu, rows, CFM_INTERMEDIATE)
            .map_err(metal_err)?;
        rt.ops
            .linear_bf16(
                batch,
                swiglu,
                &self.w2_weight,
                None,
                n2,
                rows,
                CFM_INTERMEDIATE,
                CFM_DIM,
            )
            .map_err(metal_err)?;
        rt.ops
            .add_scaled_bf16(batch, hidden, n2, dst, 1.0, rows * CFM_DIM)
            .map_err(metal_err)?;
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct WaveNetLayer {
    in_weight: Arc<MetalBuffer>,
    in_bias: Arc<MetalBuffer>,
    res_skip_weight: Arc<MetalBuffer>,
    res_skip_bias: Arc<MetalBuffer>,
    is_last: bool,
}

#[derive(Debug, Clone)]
struct WaveNet {
    cond_weight: Arc<MetalBuffer>,
    cond_bias: Arc<MetalBuffer>,
    layers: Vec<WaveNetLayer>,
}

impl WaveNet {
    fn from_weights(weights: &FilteredWeights, rt: &CoreMetal) -> Result<Self> {
        let cond_weight = weights.tensor_metal_shaped(
            "wavenet.cond_layer.weight",
            &[CFM_DIM * 2 * CFM_WN_LAYERS, 1, CFM_DIM],
            rt,
        )?;
        let cond_bias = weights.tensor_metal_shaped(
            "wavenet.cond_layer.bias",
            &[CFM_DIM * 2 * CFM_WN_LAYERS],
            rt,
        )?;
        let mut layers = Vec::with_capacity(CFM_WN_LAYERS);
        for i in 0..CFM_WN_LAYERS {
            let is_last = i + 1 == CFM_WN_LAYERS;
            let rs_out_ch = if is_last { CFM_DIM } else { CFM_DIM * 2 };
            layers.push(WaveNetLayer {
                in_weight: load_bf16_shaped(
                    weights,
                    &format!("wavenet.in_layers.{i}.weight"),
                    &[CFM_DIM * 2, CFM_WN_KERNEL, CFM_DIM],
                    rt,
                )?,
                in_bias: load_bf16_shaped(
                    weights,
                    &format!("wavenet.in_layers.{i}.bias"),
                    &[CFM_DIM * 2],
                    rt,
                )?,
                res_skip_weight: load_bf16_shaped(
                    weights,
                    &format!("wavenet.res_skip_layers.{i}.weight"),
                    &[rs_out_ch, 1, CFM_DIM],
                    rt,
                )?,
                res_skip_bias: load_bf16_shaped(
                    weights,
                    &format!("wavenet.res_skip_layers.{i}.bias"),
                    &[rs_out_ch],
                    rt,
                )?,
                is_last,
            });
        }
        Ok(Self {
            cond_weight,
            cond_bias,
            layers,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::many_single_char_names
    )]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x_in: BufferSlice<'_>,
        t2_row: BufferSlice<'_>,
        out_dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        // Single GEMV over t2_row[512] produces conditioning vector for all 8 layers!
        let g_all = arena.alloc_f32(CFM_DIM * 2 * CFM_WN_LAYERS)?;
        rt.ops.matmul_f32(
            batch,
            t2_row,
            self.cond_weight.as_slice(),
            Some(self.cond_bias.as_slice()),
            g_all,
            1,
            CFM_DIM,
            CFM_DIM * 2 * CFM_WN_LAYERS,
        );

        let h = arena.alloc_f16(rows * CFM_DIM)?;
        let im2col = arena.alloc_f16(rows * CFM_WN_KERNEL * CFM_DIM)?;
        let acts = arena.alloc_f16(rows * CFM_DIM * 2)?;
        let gated = arena.alloc_f16(rows * CFM_DIM)?;
        let rs = arena.alloc_f16(rows * CFM_DIM * 2)?;
        let part_a = arena.alloc_f16(rows * CFM_DIM)?;

        rt.ops.copy_bf16(batch, x_in, h, rows * CFM_DIM);

        for (i, layer) in self.layers.iter().enumerate() {
            let g_i = g_all
                .subslice(i * CFM_DIM * 2 * 4, CFM_DIM * 2 * 4)
                .map_err(metal_err)?;
            rt.ops
                .im2col_1d_bf16(batch, h, im2col, b, t, t, CFM_DIM, CFM_WN_KERNEL, 1, 1, 2);
            rt.ops
                .linear_bf16(
                    batch,
                    im2col,
                    &layer.in_weight,
                    Some(&layer.in_bias),
                    acts,
                    rows,
                    CFM_WN_KERNEL * CFM_DIM,
                    CFM_DIM * 2,
                )
                .map_err(metal_err)?;
            rt.ops
                .wavenet_act_bf16(batch, acts, g_i, gated, rows, CFM_DIM);

            if layer.is_last {
                rt.ops
                    .linear_bf16(
                        batch,
                        gated,
                        &layer.res_skip_weight,
                        Some(&layer.res_skip_bias),
                        part_a,
                        rows,
                        CFM_DIM,
                        CFM_DIM,
                    )
                    .map_err(metal_err)?;
                rt.ops
                    .add_scaled_bf16(batch, out_dst, part_a, out_dst, 1.0, rows * CFM_DIM)
                    .map_err(metal_err)?;
            } else {
                rt.ops
                    .linear_bf16(
                        batch,
                        gated,
                        &layer.res_skip_weight,
                        Some(&layer.res_skip_bias),
                        rs,
                        rows,
                        CFM_DIM,
                        CFM_DIM * 2,
                    )
                    .map_err(metal_err)?;
                rt.ops
                    .wavenet_rs_add_bf16(batch, rs, h, out_dst, rows, CFM_DIM, i == 0);
            }
        }
        arena.restore(mark);
        Ok(())
    }
}

/// Conditional Flow Matching `DiT` estimator (`cfm_estimator.safetensors`) on native Apple Metal.
#[derive(Debug, Clone)]
pub struct CfmDit {
    rt: Arc<CoreMetal>,
    cond_proj_weight: Arc<MetalBuffer>,
    cond_proj_bias: Arc<MetalBuffer>,
    merge_weight: Arc<MetalBuffer>,
    merge_bias: Arc<MetalBuffer>,
    t_embedder: TimestepEmbedder,
    t_embedder2: TimestepEmbedder,
    blocks: Vec<TransformerBlock>,
    transformer_norm: AdaLn,
    skip_linear_weight: Arc<MetalBuffer>,
    skip_linear_bias: Arc<MetalBuffer>,
    conv1_weight: Arc<MetalBuffer>,
    conv1_bias: Arc<MetalBuffer>,
    res_proj_weight: Arc<MetalBuffer>,
    res_proj_bias: Arc<MetalBuffer>,
    wavenet: WaveNet,
    final_ada_weight: Arc<MetalBuffer>,
    final_ada_bias: Arc<MetalBuffer>,
    final_linear_weight: Arc<MetalBuffer>,
    final_linear_bias: Arc<MetalBuffer>,
    conv2_weight: Arc<MetalBuffer>,
    conv2_bias: Arc<MetalBuffer>,
}

impl CfmDit {
    /// Constructs a [`CfmDit`] from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required parameter tensor is missing or has
    /// an unexpected shape.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let mut blocks = Vec::with_capacity(CFM_NUM_LAYERS);
        for i in 0..CFM_NUM_LAYERS {
            blocks.push(TransformerBlock::from_weights(weights, i, &rt)?);
        }
        Ok(Self {
            cond_proj_weight: weights.tensor_metal_shaped(
                "cond_projection.weight",
                &[CFM_DIM, CFM_DIM],
                &rt,
            )?,
            cond_proj_bias: weights.tensor_metal_shaped("cond_projection.bias", &[CFM_DIM], &rt)?,
            merge_weight: load_bf16_shaped(
                weights,
                "cond_x_merge_linear.weight",
                &[CFM_DIM, CFM_MERGED_IN_DIM],
                &rt,
            )?,
            merge_bias: load_bf16_shaped(weights, "cond_x_merge_linear.bias", &[CFM_DIM], &rt)?,
            t_embedder: TimestepEmbedder::from_weights(weights, "t_embedder", &rt)?,
            t_embedder2: TimestepEmbedder::from_weights(weights, "t_embedder2", &rt)?,
            blocks,
            transformer_norm: AdaLn::from_weights(weights, "transformer.norm", &rt)?,
            skip_linear_weight: load_bf16_shaped(
                weights,
                "skip_linear.weight",
                &[CFM_DIM, CFM_DIM + CFM_IN_CHANNELS],
                &rt,
            )?,
            skip_linear_bias: load_bf16_shaped(weights, "skip_linear.bias", &[CFM_DIM], &rt)?,
            conv1_weight: load_bf16_shaped(weights, "conv1.weight", &[CFM_DIM, CFM_DIM], &rt)?,
            conv1_bias: load_bf16_shaped(weights, "conv1.bias", &[CFM_DIM], &rt)?,
            res_proj_weight: load_bf16_shaped(
                weights,
                "res_projection.weight",
                &[CFM_DIM, CFM_DIM],
                &rt,
            )?,
            res_proj_bias: load_bf16_shaped(weights, "res_projection.bias", &[CFM_DIM], &rt)?,
            wavenet: WaveNet::from_weights(weights, &rt)?,
            final_ada_weight: weights.tensor_metal_shaped(
                "final_layer.adaLN_modulation.layers.1.weight",
                &[CFM_DIM * 2, CFM_DIM],
                &rt,
            )?,
            final_ada_bias: weights.tensor_metal_shaped(
                "final_layer.adaLN_modulation.layers.1.bias",
                &[CFM_DIM * 2],
                &rt,
            )?,
            final_linear_weight: weights.tensor_metal_shaped(
                "final_layer.linear.weight",
                &[CFM_DIM, CFM_DIM],
                &rt,
            )?,
            final_linear_bias: weights.tensor_metal_shaped(
                "final_layer.linear.bias",
                &[CFM_DIM],
                &rt,
            )?,
            conv2_weight: weights.tensor_metal_shaped(
                "conv2.weight",
                &[CFM_IN_CHANNELS, 1, CFM_DIM],
                &rt,
            )?,
            conv2_bias: weights.tensor_metal_shaped("conv2.bias", &[CFM_IN_CHANNELS], &rt)?,
            rt,
        })
    }

    /// Loads [`CfmDit`] weights from `cfm_estimator.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::CfmEstimator, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of U-ViT Transformer layers (`13`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Encodes one CFG `DiT` velocity step (`B=2`, `rows=2*t_total`) inside `batch`, writing
    /// time-major `[2, t_total, 80]` velocity into `v_out`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn encode_step(
        &self,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x_cfg_t: BufferSlice<'_>,
        x_merged: BufferSlice<'_>,
        t1_row: BufferSlice<'_>,
        t2_row: BufferSlice<'_>,
        cos_table: BufferSlice<'_>,
        sin_table: BufferSlice<'_>,
        v_out: BufferSlice<'_>,
        t_total: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let b = 2_usize;
        let rows = b * t_total;

        let h_a = arena.alloc_f16(rows * CFM_DIM)?;
        let h_b = arena.alloc_f16(rows * CFM_DIM)?;
        let x_cfg_bf16 = arena.alloc_f16(rows * CFM_IN_CHANNELS)?;
        let x_merged_bf16 = arena.alloc_f16(rows * CFM_MERGED_IN_DIM)?;
        let mut skip_slots = Vec::with_capacity(SKIP_SPLIT_LAYER);
        for _ in 0..SKIP_SPLIT_LAYER {
            skip_slots.push(arena.alloc_f16(rows * CFM_DIM)?);
        }

        // Convert FP32 ODE inputs to BF16 once at step entry (ODE state stays exact FP32)
        self.rt
            .ops
            .f32_to_bf16(batch, x_cfg_t, x_cfg_bf16, rows * CFM_IN_CHANNELS)
            .map_err(metal_err)?;
        self.rt
            .ops
            .f32_to_bf16(batch, x_merged, x_merged_bf16, rows * CFM_MERGED_IN_DIM)
            .map_err(metal_err)?;

        // 1. cond_x_merge_linear: [2*T, 864] -> [2*T, 512]
        self.rt
            .ops
            .linear_bf16(
                batch,
                x_merged_bf16,
                &self.merge_weight,
                Some(&self.merge_bias),
                h_a,
                rows,
                CFM_MERGED_IN_DIM,
                CFM_DIM,
            )
            .map_err(metal_err)?;

        // 2. 13 U-ViT Transformer layers with long skip connections
        let mut cur_is_a = true;
        let mut skip_depth = 0_usize;
        for (i, block) in self.blocks.iter().enumerate() {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            let skip_in = if i > SKIP_SPLIT_LAYER {
                skip_depth = skip_depth.saturating_sub(1);
                skip_slots.get(skip_depth).copied()
            } else {
                None
            };
            block.encode(
                &self.rt, batch, arena, src, t1_row, skip_in, cos_table, sin_table, dst, b, t_total,
            )?;
            if i < SKIP_SPLIT_LAYER
                && let Some(&slot) = skip_slots.get(skip_depth)
            {
                self.rt.ops.copy_bf16(batch, dst, slot, rows * CFM_DIM);
                skip_depth += 1;
            }
            cur_is_a = !cur_is_a;
        }
        let (tr_src, tr_dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
        self.transformer_norm
            .encode_bf16(&self.rt, batch, arena, tr_src, t1_row, tr_dst, rows)?;

        // 3. skip_linear(cat(h, x_t)) -> conv1 -> WaveNet + res_projection
        let hx = arena.alloc_f16(rows * (CFM_DIM + CFM_IN_CHANNELS))?;
        let x_res = tr_src;
        self.rt.ops.concat_last_dim_bf16(
            batch,
            tr_dst,
            x_cfg_bf16,
            hx,
            rows,
            CFM_DIM,
            CFM_IN_CHANNELS,
        );
        self.rt
            .ops
            .linear_bf16(
                batch,
                hx,
                &self.skip_linear_weight,
                Some(&self.skip_linear_bias),
                x_res,
                rows,
                CFM_DIM + CFM_IN_CHANNELS,
                CFM_DIM,
            )
            .map_err(metal_err)?;
        let conv1_out = tr_dst;
        self.rt
            .ops
            .linear_bf16(
                batch,
                x_res,
                &self.conv1_weight,
                Some(&self.conv1_bias),
                conv1_out,
                rows,
                CFM_DIM,
                CFM_DIM,
            )
            .map_err(metal_err)?;
        let wn_out = arena.alloc_f16(rows * CFM_DIM)?;
        self.wavenet.encode(
            &self.rt, batch, arena, conv1_out, t2_row, wn_out, b, t_total,
        )?;
        let res_proj = conv1_out;
        self.rt
            .ops
            .linear_bf16(
                batch,
                x_res,
                &self.res_proj_weight,
                Some(&self.res_proj_bias),
                res_proj,
                rows,
                CFM_DIM,
                CFM_DIM,
            )
            .map_err(metal_err)?;
        self.rt
            .ops
            .add_scaled_bf16(batch, wn_out, res_proj, wn_out, 1.0, rows * CFM_DIM)
            .map_err(metal_err)?;

        // 4. FinalLayer(h, t1) + conv2(512 -> 80) in FP32 for exact log-mel velocity precision
        let t1_silu = arena.alloc_f32(CFM_DIM)?;
        let mod_wb = arena.alloc_f32(CFM_DIM * 2)?;
        self.rt
            .ops
            .unary_act_f32(batch, t1_row, t1_silu, CFM_DIM, UnaryAct::Silu);
        self.rt.ops.matmul_f32(
            batch,
            t1_silu,
            self.final_ada_weight.as_slice(),
            Some(self.final_ada_bias.as_slice()),
            mod_wb,
            1,
            CFM_DIM,
            CFM_DIM * 2,
        );
        let shift = mod_wb.subslice(0, CFM_DIM * 4).map_err(metal_err)?;
        let scale = mod_wb
            .subslice(CFM_DIM * 4, CFM_DIM * 4)
            .map_err(metal_err)?;

        let wn_f32 = arena.alloc_f32(rows * CFM_DIM)?;
        let normed_f32 = arena.alloc_f32(rows * CFM_DIM)?;
        self.rt
            .ops
            .bf16_to_f32(batch, wn_out, wn_f32, rows * CFM_DIM)
            .map_err(metal_err)?;
        self.rt.ops.layernorm_f32(
            batch,
            wn_f32,
            None,
            None,
            normed_f32,
            rows,
            CFM_DIM,
            FINAL_NORM_EPS,
        );
        self.rt
            .ops
            .adaln_modulate_f32(batch, normed_f32, scale, shift, wn_f32, 1, rows, CFM_DIM);
        self.rt.ops.matmul_f32(
            batch,
            wn_f32,
            self.final_linear_weight.as_slice(),
            Some(self.final_linear_bias.as_slice()),
            normed_f32,
            rows,
            CFM_DIM,
            CFM_DIM,
        );
        self.rt.ops.matmul_f32(
            batch,
            normed_f32,
            self.conv2_weight.as_slice(),
            Some(self.conv2_bias.as_slice()),
            v_out,
            rows,
            CFM_DIM,
            CFM_IN_CHANNELS,
        );

        arena.restore(mark);
        Ok(())
    }

    /// Runs the 25-step all-GPU Euler ODE solver with Classifier-Free Guidance (CFG) on native
    /// Apple Metal with zero per-step buffer allocations.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if input tensor shapes are incompatible or
    /// `n_timesteps == 0`, or [`IndexTtsError::Mlx`] if GPU execution fails.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn solve_euler(
        &self,
        cat_condition: &Tensor,
        ref_mel: &Tensor,
        style: &Tensor,
        noise_z: &Tensor,
        n_timesteps: usize,
        cfg_rate: f32,
    ) -> Result<Tensor> {
        if n_timesteps == 0 {
            return Err(IndexTtsError::validation(
                "n_timesteps",
                "n_timesteps must be >= 1",
            ));
        }
        if cat_condition.ndim() != 3 || cat_condition.dim(0) != 1 || cat_condition.dim(2) != CFM_DIM
        {
            return Err(IndexTtsError::validation(
                "cat_condition",
                format!(
                    "expected [1, T_total, 512], got shape {:?}",
                    cat_condition.shape()
                ),
            ));
        }
        if ref_mel.ndim() != 3 || ref_mel.dim(0) != 1 || ref_mel.dim(1) != CFM_IN_CHANNELS {
            return Err(IndexTtsError::validation(
                "ref_mel",
                format!("expected [1, 80, T_ref], got shape {:?}", ref_mel.shape()),
            ));
        }
        if style.ndim() != 2 || style.dim(0) != 1 || style.dim(1) != CFM_STYLE_DIM {
            return Err(IndexTtsError::validation(
                "style",
                format!("expected [1, 192], got shape {:?}", style.shape()),
            ));
        }

        let t_total = cat_condition.dim(1);
        let prompt_len = ref_mel.dim(2);
        if prompt_len >= t_total {
            return Err(IndexTtsError::validation(
                "ref_mel",
                format!(
                    "ref_mel length ({prompt_len}) must be strictly less than cat_condition \
                     length ({t_total})"
                ),
            ));
        }
        if noise_z.shape() != [1, CFM_IN_CHANNELS, t_total] {
            return Err(IndexTtsError::validation(
                "noise_z",
                format!(
                    "expected shape [1, 80, {t_total}], got {:?}",
                    noise_z.shape()
                ),
            ));
        }
        let gen_len = t_total - prompt_len;

        // 1. Precompute static CFG tail [2, T_total, 784], RoPE tables, timestep tables, and mask.
        let tail_dim = CFM_IN_CHANNELS + CFM_DIM + CFM_STYLE_DIM;
        let ref_mel_host = ref_mel.to_f32_vec()?;
        let style_host = style.to_f32_vec()?;
        let cond_proj_pos = {
            let out = self
                .rt
                .ctx
                .alloc_buffer(t_total * CFM_DIM * 4)
                .map_err(metal_err)?;
            let batch = self.rt.ctx.begin_unretained_batch().map_err(metal_err)?;
            self.rt.ops.matmul_f32(
                &batch,
                cat_condition.as_slice(),
                self.cond_proj_weight.as_slice(),
                Some(self.cond_proj_bias.as_slice()),
                out.as_slice(),
                t_total,
                CFM_DIM,
                CFM_DIM,
            );
            batch.commit_and_wait().map_err(metal_err)?;
            out.read_vec::<f32>(0, t_total * CFM_DIM)
                .map_err(metal_err)?
        };
        let cond_proj_bias_host = self
            .cond_proj_bias
            .read_vec::<f32>(0, CFM_DIM)
            .map_err(metal_err)?;

        let mut static_tail = vec![0.0_f32; 2 * t_total * tail_dim];
        // Positive branch (b=0): [prompt_x_t(80), cond_proj(512), style(192)]
        for t in 0..t_total {
            let row_off = t * tail_dim;
            if t < prompt_len {
                for c in 0..CFM_IN_CHANNELS {
                    if let Some(&v) = ref_mel_host.get(c * prompt_len + t)
                        && let Some(slot) = static_tail.get_mut(row_off + c)
                    {
                        *slot = v;
                    }
                }
            }
            if let Some(dst) =
                static_tail.get_mut(row_off + CFM_IN_CHANNELS..row_off + CFM_IN_CHANNELS + CFM_DIM)
                && let Some(src) = cond_proj_pos.get(t * CFM_DIM..(t + 1) * CFM_DIM)
            {
                dst.copy_from_slice(src);
            }
            if let Some(dst) =
                static_tail.get_mut(row_off + CFM_IN_CHANNELS + CFM_DIM..row_off + tail_dim)
            {
                dst.copy_from_slice(&style_host);
            }
        }
        // Negative branch (b=1): [zeros(80), cond_proj(zeros)=cond_proj_bias(512), zeros(192)]
        for t in 0..t_total {
            let row_off = (t_total + t) * tail_dim;
            if let Some(dst) =
                static_tail.get_mut(row_off + CFM_IN_CHANNELS..row_off + CFM_IN_CHANNELS + CFM_DIM)
            {
                dst.copy_from_slice(&cond_proj_bias_host);
            }
        }
        let static_tail_buf = self
            .rt
            .ctx
            .buffer_from_slice(&static_tail)
            .map_err(metal_err)?;

        let (cos_buf, sin_buf) = build_rope_cos_sin(&self.rt, t_total)?;
        let dt_val = 1.0_f32 / (n_timesteps as f32);
        let t_vals: Vec<f32> = (0..n_timesteps).map(|s| (s as f32) * dt_val).collect();
        let t1_table = self.t_embedder.precompute_table(&self.rt, &t_vals)?;
        let t2_table = self.t_embedder2.precompute_table(&self.rt, &t_vals)?;

        let mut mask_vals = vec![1.0_f32; t_total];
        for slot in mask_vals.iter_mut().take(prompt_len) {
            *slot = 0.0_f32;
        }
        let prompt_mask_buf = self
            .rt
            .ctx
            .buffer_from_slice(&mask_vals)
            .map_err(metal_err)?;

        // 2. Allocate persistent state `x[T_total, 80]` (time-major) and reusable ScratchArena
        let x_buf = self
            .rt
            .ctx
            .alloc_buffer(t_total * CFM_IN_CHANNELS * 4)
            .map_err(metal_err)?;
        {
            let batch = self.rt.ctx.begin_unretained_batch().map_err(metal_err)?;
            self.rt.ops.transpose_2d_f32(
                &batch,
                noise_z.as_slice(),
                x_buf.as_slice(),
                CFM_IN_CHANNELS,
                t_total,
            );
            batch.commit_and_wait().map_err(metal_err)?;
        }

        // Scratch budget per step for B=2, T=t_total:
        // ~24 * (2*T*512) + 2*(2*T*1536) + (2*T*864) + 32 KB
        let rows = 2 * t_total;
        let arena_floats = rows * (CFM_DIM * 24 + CFM_INTERMEDIATE * 3 + CFM_MERGED_IN_DIM * 2);
        let arena =
            ScratchArena::new(&self.rt.ctx, arena_floats * 4 + 128 * 1024).map_err(metal_err)?;

        let x_cfg_t = arena.alloc_f32(rows * CFM_IN_CHANNELS)?;
        let x_merged = arena.alloc_f32(rows * CFM_MERGED_IN_DIM)?;
        let v_cfg = arena.alloc_f32(rows * CFM_IN_CHANNELS)?;
        let v_pos = v_cfg
            .subslice(0, t_total * CFM_IN_CHANNELS * 4)
            .map_err(metal_err)?;
        let v_neg = v_cfg
            .subslice(t_total * CFM_IN_CHANNELS * 4, t_total * CFM_IN_CHANNELS * 4)
            .map_err(metal_err)?;

        // 3. 25-step Euler ODE loop in ONE single CommandBatch (zero mid-ODE GPU sync stalls!)
        let chunk_steps = n_timesteps;
        let mut step = 0_usize;
        while step < n_timesteps {
            let chunk_end = (step + chunk_steps).min(n_timesteps);
            let batch = self.rt.ctx.begin_unretained_batch().map_err(metal_err)?;
            for s in step..chunk_end {
                let t1_row = t1_table
                    .as_slice()
                    .subslice(s * CFM_DIM * 4, CFM_DIM * 4)
                    .map_err(metal_err)?;
                let t2_row = t2_table
                    .as_slice()
                    .subslice(s * CFM_DIM * 4, CFM_DIM * 4)
                    .map_err(metal_err)?;

                self.rt.ops.broadcast_row_mul_f32(
                    &batch,
                    x_buf.as_slice(),
                    prompt_mask_buf.as_slice(),
                    x_buf.as_slice(),
                    t_total,
                    CFM_IN_CHANNELS,
                );
                self.rt.ops.repeat_2x_f32(
                    &batch,
                    x_buf.as_slice(),
                    x_cfg_t,
                    t_total,
                    CFM_IN_CHANNELS,
                    false,
                );
                self.rt.ops.concat_last_dim_f32(
                    &batch,
                    x_cfg_t,
                    static_tail_buf.as_slice(),
                    x_merged,
                    rows,
                    CFM_IN_CHANNELS,
                    tail_dim,
                );
                self.encode_step(
                    &batch,
                    &arena,
                    x_cfg_t,
                    x_merged,
                    t1_row,
                    t2_row,
                    cos_buf.as_slice(),
                    sin_buf.as_slice(),
                    v_cfg,
                    t_total,
                )?;
                self.rt.ops.cfm_cfg_euler_step_f32(
                    &batch,
                    x_buf.as_slice(),
                    v_pos,
                    v_neg,
                    t_total * CFM_IN_CHANNELS,
                    dt_val,
                    cfg_rate,
                );
            }
            batch.commit_and_wait().map_err(metal_err)?;
            step = chunk_end;
        }

        // 4. Slice generated frames [prompt_len..t_total, 80] and transpose to [1, 80, gen_len]
        let out_buf = self
            .rt
            .ctx
            .alloc_buffer(CFM_IN_CHANNELS * gen_len * 4)
            .map_err(metal_err)?;
        let gen_slice = x_buf
            .as_slice()
            .subslice(
                prompt_len * CFM_IN_CHANNELS * 4,
                gen_len * CFM_IN_CHANNELS * 4,
            )
            .map_err(metal_err)?;
        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.rt.ops.transpose_2d_f32(
            &batch,
            gen_slice,
            out_buf.as_slice(),
            gen_len,
            CFM_IN_CHANNELS,
        );
        batch.commit_and_wait().map_err(metal_err)?;
        Ok(Tensor::from_f32_buffer(
            out_buf,
            vec![1, CFM_IN_CHANNELS, gen_len],
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::DEFAULT_MODEL_REPO, dsp::cosine_similarity_and_max_diff, models::resolve_model_dir,
    };

    #[test]
    fn test_should_match_python_reference_cp13_cfm_euler_solver() {
        let Ok(model_dir) = resolve_model_dir(None, DEFAULT_MODEL_REPO) else {
            return;
        };
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_ref.safetensors");
        #[allow(clippy::disallowed_methods)]
        let Ok(bytes) = fs::read(&fixture_path) else {
            return;
        };
        let Ok(st) = SafeTensors::deserialize(&bytes) else {
            return;
        };

        let dit_res = CfmDit::load_from_path(model_dir.join("cfm_estimator.safetensors"));
        assert!(dit_res.is_ok(), "CfmDit load error: {:?}", dit_res.err());
        let Ok(dit) = dit_res else {
            return;
        };
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };

        let (prompt_cond_shape, prompt_cond) = extract_f32(&st, "prompt_condition");
        let (infer_cond_shape, infer_cond) = extract_f32(&st, "cond_infer");
        let (ref_mel_shape, ref_mel_data) = extract_f32(&st, "ref_mel");
        let (style_shape, style_data) = extract_f32(&st, "style");
        let (noise_shape, noise_data) = extract_f32(&st, "noise_z");
        let (expected_mel_shape, expected_mel) = extract_f32(&st, "generated_mel");

        let t_total = prompt_cond_shape.get(1).copied().unwrap_or(0)
            + infer_cond_shape.get(1).copied().unwrap_or(0);
        let mut cat_data = Vec::with_capacity(prompt_cond.len() + infer_cond.len());
        cat_data.extend_from_slice(&prompt_cond);
        cat_data.extend_from_slice(&infer_cond);

        let Ok(cat_cond) = Tensor::from_f32_slice(&rt, &cat_data, &[1, t_total, CFM_DIM]) else {
            return;
        };
        let Ok(ref_mel) = Tensor::from_f32_slice(&rt, &ref_mel_data, &ref_mel_shape) else {
            return;
        };
        let Ok(style) = Tensor::from_f32_slice(&rt, &style_data, &style_shape) else {
            return;
        };
        let Ok(noise_z) = Tensor::from_f32_slice(&rt, &noise_data, &noise_shape) else {
            return;
        };

        let out_res = dit.solve_euler(&cat_cond, &ref_mel, &style, &noise_z, 25, 0.7);
        assert!(
            out_res.is_ok(),
            "CfmDit solve_euler error: {:?}",
            out_res.err()
        );
        if let Ok(out) = out_res {
            assert_eq!(out.shape(), expected_mel_shape.as_slice());
            let rust_vals = out.to_f32_vec().unwrap_or_default();
            assert_eq!(rust_vals.len(), expected_mel.len());
            let (cos, max_diff) = cosine_similarity_and_max_diff(&rust_vals, &expected_mel);
            assert!(
                cos >= 0.999_5,
                "CP-13 generated_mel cosine similarity {cos} < 0.9995"
            );
            assert!(
                max_diff < 5e-2,
                "CP-13 generated_mel max_abs_diff {max_diff} >= 5e-2"
            );
        }
    }

    fn extract_f32(st: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<f32>) {
        let Ok(view) = st.tensor(name) else {
            return (Vec::new(), Vec::new());
        };
        let mut out = Vec::with_capacity(view.data().len() / 4);
        for &b in view.data().as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(b));
        }
        (view.shape().to_vec(), out)
    }
}
