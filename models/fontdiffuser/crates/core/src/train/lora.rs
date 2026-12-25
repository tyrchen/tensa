//! GPU-resident Rank-`r` LoRA parameter registry, trainable Conv2d/Linear wrappers, AdamW +
//! global gradient norm clipping + EMA update, and Stage 9 `.safetensors` export (`clade:DES-491`).

use std::{collections::BTreeMap, path::Path};

use half::f16;
use safetensors::{Dtype, tensor::TensorView};
use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, Placement};
use tensa_ops::{
    AdamWStepParams, Conv2dSpec, SharedTrainOps, SharedVisionOps, SharedVisionTrainOps,
    VisionActivation,
};

use crate::{
    error::{FontDiffuserError, Result},
    weights::{GpuConv2d, GpuLinear, WeightStore},
};

/// Single LoRA adapter `(lora_A, lora_B)` with GPU gradients, AdamW moments, and EMA shadow copy.
#[derive(Debug)]
pub struct LoraParam<B: Backend> {
    /// Safetensors key prefix (e.g. `"unet.down_blocks.0.resnets.0.conv1"` or
    /// `"style.blocks.1.0.conv1"`).
    pub name: String,
    /// Saved tensor shape of `lora_A` (`[r, in]` for Linear; `[r, c_in, kh, kw]` for Conv2d).
    pub shape_a: Vec<usize>,
    /// Saved tensor shape of `lora_B` (`[out, r]` for Linear; `[c_out, r, 1, 1]` for Conv2d).
    pub shape_b: Vec<usize>,
    /// Effective rank `r`.
    pub rank: usize,
    /// Forward/backward LoRA scale (`alpha / r`).
    pub scale: f32,
    /// Element count of `lora_A`.
    pub len_a: usize,
    /// Element count of `lora_B`.
    pub len_b: usize,
    /// GPU `lora_A` weights (FP32, Host-visible for clean export & readback).
    pub a: B::Buffer,
    /// GPU `lora_B` weights (FP32, Host-visible).
    pub b: B::Buffer,
    /// GPU gradient `d_lora_A` (FP32, Host-visible).
    pub da: B::Buffer,
    /// GPU gradient `d_lora_B` (FP32, Host-visible).
    pub db: B::Buffer,
    /// AdamW 1st moment for `A`.
    pub ma: B::Buffer,
    /// AdamW 2nd moment for `A`.
    pub va: B::Buffer,
    /// AdamW 1st moment for `B`.
    pub mb: B::Buffer,
    /// AdamW 2nd moment for `B`.
    pub vb: B::Buffer,
    /// EMA shadow copy of `A` (Host-visible for export).
    pub ema_a: B::Buffer,
    /// EMA shadow copy of `B` (Host-visible for export).
    pub ema_b: B::Buffer,
}

/// Reusable GPU scratch buffers shared across forward & backward passes of one training step.
#[derive(Debug)]
pub struct TrainScratch<B: Backend> {
    /// `im2col` / `x_nhwc` buffer (`>= max_m * max_k`).
    pub col: B::Buffer,
    /// Forward GEMM / backward `d_y_nhwc` buffer (`>= max_m * max_c`).
    pub gemm: B::Buffer,
    /// Backward `d_col` buffer (`>= max_m * max_k`).
    pub dcol: B::Buffer,
    /// LoRA intermediate activation `h = x @ A^T` (`>= max_m * max_rank`).
    pub lora_h: B::Buffer,
    /// LoRA intermediate gradient `dh = scale * dY @ B` (`>= max_m * max_rank`).
    pub lora_dh: B::Buffer,
    /// SDPA backward `lse` buffer (`>= B * H * max_q_len`).
    pub sdpa_lse: B::Buffer,
    /// SDPA backward `delta` buffer (`>= B * H * max_q_len`).
    pub sdpa_delta: B::Buffer,
    /// Reduction scratch for `grad_norm_sq` & `mse_loss_bwd` (`256` floats, Host-visible).
    pub partial_sq: B::Buffer,
    /// Dummy BF16 buffer passed to `adamw_step_f32` when `sync_bf16 == 0`.
    pub dummy_bf16: B::Buffer,
}

impl<B: Backend> TrainScratch<B> {
    /// Allocates reusable scratch arenas sized for `max_batch` at `res x res` (e.g. `96 x 96`) and
    /// `max_rank` (e.g. `32`).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation failures.
    pub fn allocate(dev: &B, max_batch: usize, res: usize, max_rank: usize) -> Result<Self> {
        let max_col = (max_batch * (res / 2) * (res / 2) * 384 * 9)
            .max(max_batch * res * res * 256 * 9)
            .max(max_batch * (res / 4) * (res / 4) * 512 * 9)
            .max(max_batch * (res / 8) * (res / 8) * 1024 * 9);
        let max_gemm = (max_batch * res * res * 256)
            .max(max_batch * (res / 2) * (res / 2) * 512)
            .max(max_batch * (res / 4) * (res / 4) * 1024)
            .max(max_batch * (res / 8) * (res / 8) * 2048);
        let max_m = max_batch * res * res;
        let max_sdpa_q = max_batch * (res / 2) * (res / 2);

        Ok(Self {
            col: dev.alloc_buffer(max_col * 4, Placement::Device)?,
            gemm: dev.alloc_buffer(max_gemm * 4, Placement::Device)?,
            dcol: dev.alloc_buffer(max_col * 4, Placement::Device)?,
            lora_h: dev.alloc_buffer(max_m * max_rank.max(1) * 4, Placement::Device)?,
            lora_dh: dev.alloc_buffer(max_m * max_rank.max(1) * 4, Placement::Device)?,
            sdpa_lse: dev.alloc_buffer(max_sdpa_q * 4, Placement::Device)?,
            sdpa_delta: dev.alloc_buffer(max_sdpa_q * 4, Placement::Device)?,
            partial_sq: dev.alloc_buffer(256 * 4, Placement::Host)?,
            dummy_bf16: dev.alloc_buffer(64, Placement::Device)?,
        })
    }
}

/// Registry holding all trainable LoRA adapters (`unet` + `style_encoder`).
#[derive(Debug)]
pub struct LoraBank<B: Backend> {
    /// Ordered list of registered LoRA adapters.
    pub params: Vec<LoraParam<B>>,
    /// Deterministic SplitMix64 RNG state for Kaiming-uniform `lora_A` initialization.
    rng_state: u64,
}

impl<B: Backend> LoraBank<B> {
    /// Creates an empty LoRA registry seeded with `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            params: Vec::new(),
            rng_state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    fn next_u01(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1_u32 << 24) as f32)
    }

    /// Registers a new LoRA adapter with Kaiming-uniform `A` (`bound = 1 / sqrt(fan_in)`) and
    /// zero-initialized `B`, matching PyTorch's `nn.init.kaiming_uniform_(A, a=sqrt(5))`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation/upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn register(
        &mut self,
        dev: &B,
        name: String,
        shape_a: Vec<usize>,
        shape_b: Vec<usize>,
        rank: usize,
        alpha: f32,
        fan_in: usize,
    ) -> Result<usize> {
        let len_a: usize = shape_a.iter().product();
        let len_b: usize = shape_b.iter().product();
        let bound = 1.0_f32 / (fan_in.max(1) as f32).sqrt();
        let a_init: Vec<f32> = (0..len_a)
            .map(|_| (self.next_u01() * 2.0 - 1.0) * bound)
            .collect();
        let zeros_a = vec![0.0_f32; len_a];
        let zeros_b = vec![0.0_f32; len_b];

        let upload_host = |data: &[f32]| -> Result<B::Buffer> {
            let mut buf = dev.alloc_buffer(data.len() * 4, Placement::Host)?;
            let raw = buf.as_mut_bytes()?;
            for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
                *dst = v.to_le_bytes();
            }
            Ok(buf)
        };

        let a = upload_host(&a_init)?;
        let b = upload_host(&zeros_b)?;
        let da = upload_host(&zeros_a)?;
        let db = upload_host(&zeros_b)?;
        let ma = WeightStore::upload_slice(dev, &zeros_a)?;
        let va = WeightStore::upload_slice(dev, &zeros_a)?;
        let mb = WeightStore::upload_slice(dev, &zeros_b)?;
        let vb = WeightStore::upload_slice(dev, &zeros_b)?;
        let ema_a = upload_host(&a_init)?;
        let ema_b = upload_host(&zeros_b)?;

        let idx = self.params.len();
        self.params.push(LoraParam {
            name,
            shape_a,
            shape_b,
            rank,
            scale: alpha / (rank as f32),
            len_a,
            len_b,
            a,
            b,
            da,
            db,
            ma,
            va,
            mb,
            vb,
            ema_a,
            ema_b,
        });
        Ok(idx)
    }

    /// Total scalar trainable parameters across all registered LoRA pairs.
    #[must_use]
    pub fn total_params(&self) -> usize {
        self.params.iter().map(|p| p.len_a + p.len_b).sum()
    }

    /// Zeroes all GPU LoRA gradient buffers (`da`, `db`).
    ///
    /// # Errors
    ///
    /// Propagates host write failures.
    pub fn zero_grads(&mut self) -> Result<()> {
        for p in &mut self.params {
            p.da.as_mut_bytes()?.fill(0);
            p.db.as_mut_bytes()?.fill(0);
        }
        Ok(())
    }

    /// Computes global L2 gradient norm across all registered LoRA adapters on GPU.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch or readback errors.
    pub fn global_grad_norm(
        &self,
        dev: &B,
        train_ops: &SharedTrainOps<B>,
        partial_sq: &B::Buffer,
    ) -> Result<f32> {
        let mut total_sq = 0.0_f64;
        for p in &self.params {
            for (g_buf, len) in [(&p.da, p.len_a), (&p.db, p.len_b)] {
                let blocks = len.div_ceil(256).clamp(1, 256);
                let mut cmd = dev.begin_batch()?;
                train_ops.grad_norm_sq_f32(
                    &mut cmd,
                    g_buf.view(),
                    partial_sq.view(),
                    len,
                    blocks,
                )?;
                cmd.commit_and_wait()?;
                let raw = partial_sq.as_bytes()?;
                for chunk in &raw.as_chunks::<4>().0[..blocks] {
                    total_sq += f64::from(f32::from_le_bytes(*chunk));
                }
            }
        }
        Ok(total_sq.sqrt() as f32)
    }

    /// Runs 1 AdamW optimizer step (with `grad_scale` for norm clipping + grad accumulation) +
    /// EMA shadow update across all LoRA parameters in a single GPU batch.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_and_ema_step(
        &self,
        dev: &B,
        train_ops: &SharedTrainOps<B>,
        vtrain_ops: &SharedVisionTrainOps<B>,
        dummy_bf16: &B::Buffer,
        lr: f32,
        weight_decay: f32,
        grad_scale: f32,
        step_1based: usize,
        ema_decay: f32,
    ) -> Result<()> {
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let bc1 = 1.0 - beta1.powi(step_1based as i32);
        let bc2 = 1.0 - beta2.powi(step_1based as i32);

        let mut cmd = dev.begin_batch()?;
        for p in &self.params {
            for (param, grad, m, v, ema, len) in [
                (&p.a, &p.da, &p.ma, &p.va, &p.ema_a, p.len_a),
                (&p.b, &p.db, &p.mb, &p.vb, &p.ema_b, p.len_b),
            ] {
                let ap = AdamWStepParams {
                    count: len as u32,
                    lr,
                    beta1,
                    beta2,
                    eps: 1e-8,
                    weight_decay,
                    bc1,
                    bc2,
                    grad_scale,
                    zero_grad: 1,
                    sync_bf16: 0,
                    _pad: 0,
                };
                train_ops.adamw_step_f32(
                    &mut cmd,
                    param.view(),
                    grad.view(),
                    m.view(),
                    v.view(),
                    dummy_bf16.view(),
                    &ap,
                )?;
                vtrain_ops.ema_lerp_f32(&mut cmd, ema.view(), param.view(), len, ema_decay)?;
            }
        }
        cmd.commit_and_wait()?;
        Ok(())
    }

    /// Exports all LoRA adapters (`<name>.lora_A`, `<name>.lora_B`, `<name>.scale`) to a Stage 9
    /// compatible `.safetensors` file (uses EMA weights when `use_ema == true`, FP16 when
    /// `as_fp16 == true`).
    ///
    /// # Errors
    ///
    /// Propagates GPU readback, serialization, or filesystem write errors.
    #[allow(clippy::disallowed_methods)]
    pub fn save_safetensors(&self, path: &Path, use_ema: bool, as_fp16: bool) -> Result<()> {
        let mut raw_bytes: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for p in &self.params {
            let a_buf = if use_ema { &p.ema_a } else { &p.a };
            let b_buf = if use_ema { &p.ema_b } else { &p.b };
            let a_f32 = read_host_f32_slice::<B>(a_buf, p.len_a)?;
            let b_f32 = read_host_f32_slice::<B>(b_buf, p.len_b)?;

            let (dt, a_bytes, b_bytes) = if as_fp16 {
                let ab: Vec<u8> = a_f32
                    .iter()
                    .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                    .collect();
                let bb: Vec<u8> = b_f32
                    .iter()
                    .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                    .collect();
                (Dtype::F16, ab, bb)
            } else {
                let ab: Vec<u8> = a_f32.iter().flat_map(|&v| v.to_le_bytes()).collect();
                let bb: Vec<u8> = b_f32.iter().flat_map(|&v| v.to_le_bytes()).collect();
                (Dtype::F32, ab, bb)
            };

            raw_bytes.insert(
                format!("{}.lora_A", p.name),
                (dt, p.shape_a.clone(), a_bytes),
            );
            raw_bytes.insert(
                format!("{}.lora_B", p.name),
                (dt, p.shape_b.clone(), b_bytes),
            );
            raw_bytes.insert(
                format!("{}.scale", p.name),
                (Dtype::F32, vec![], p.scale.to_le_bytes().to_vec()),
            );
        }

        let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(raw_bytes.len());
        for (name, (dt, shape, bytes)) in &raw_bytes {
            let view = TensorView::new(*dt, shape.clone(), bytes)?;
            views.push((name.as_str(), view));
        }
        let data = safetensors::serialize(views, None)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| FontDiffuserError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        std::fs::write(path, data).map_err(|source| FontDiffuserError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(())
    }
}

/// Reads `len` FP32 scalars from a Host-visible GPU buffer.
///
/// # Errors
///
/// Propagates non-host buffer errors.
pub fn read_host_f32_slice<B: Backend>(buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let raw = buf.as_bytes()?;
    Ok(raw[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

/// Trainable Conv2d layer (frozen base weight + optional Rank-`r` LoRA adapter when
/// `c_in >= 32 && c_out >= 32`).
#[derive(Debug)]
pub struct TrainConv2d<B: Backend> {
    /// Frozen base convolution weights.
    pub base: GpuConv2d<B>,
    /// Index into [`LoraBank::params`], if eligible for LoRA.
    pub lora_idx: Option<usize>,
}

impl<B: Backend> TrainConv2d<B> {
    /// Loads a standard Conv2d and registers a LoRA adapter when `c_in >= 32 && c_out >= 32`.
    ///
    /// # Errors
    ///
    /// Propagates missing tensor or GPU upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        stride: usize,
        pad: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let base = GpuConv2d::load(dev, store, prefix, stride, pad)?;
        Self::wrap(dev, bank, base, prefix, rank, alpha)
    }

    /// Loads an `SNConv2d` (with 1-step folded Spectral Norm) and registers a LoRA adapter when
    /// `c_in >= 32 && c_out >= 32`.
    ///
    /// # Errors
    ///
    /// Propagates missing tensor or GPU upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn load_sn(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        stride: usize,
        pad: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let base = GpuConv2d::load_sn(dev, store, prefix, stride, pad)?;
        Self::wrap(dev, bank, base, prefix, rank, alpha)
    }

    fn wrap(
        dev: &B,
        bank: &mut LoraBank<B>,
        base: GpuConv2d<B>,
        prefix: &str,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let lora_idx = if rank > 0 && base.c_in >= 32 && base.c_out >= 32 {
            let r = rank.min(base.c_in).min(base.c_out);
            let fan_in = base.c_in * base.kh * base.kw;
            Some(bank.register(
                dev,
                prefix.to_owned(),
                vec![r, base.c_in, base.kh, base.kw],
                vec![base.c_out, r, 1, 1],
                r,
                alpha,
                fan_in,
            )?)
        } else {
            None
        };
        Ok(Self { base, lora_idx })
    }

    /// Builds [`Conv2dSpec`] for `(batch, h_in, w_in)`.
    #[must_use]
    pub const fn spec(&self, batch: usize, h_in: usize, w_in: usize) -> Conv2dSpec {
        Conv2dSpec {
            batch,
            c_in: self.base.c_in,
            c_out: self.base.c_out,
            h_in,
            w_in,
            kh: self.base.kh,
            kw: self.base.kw,
            sh: self.base.stride,
            sw: self.base.stride,
            ph: self.base.pad,
            pw: self.base.pad,
        }
    }

    /// Encodes forward pass (`base` + optional LoRA).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        h_in: usize,
        w_in: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let spec = self.spec(batch, h_in, w_in);
        if let Some(idx) = self.lora_idx {
            let lp = &bank.params[idx];
            vtrain.lora_conv2d_fwd_f32(
                fwd,
                enc,
                x,
                self.base.weight.view(),
                self.base.bias.as_ref().map(DeviceBuffer::view),
                lp.a.view(),
                lp.b.view(),
                y,
                scratch.col.view(),
                scratch.gemm.view(),
                scratch.lora_h.view(),
                spec,
                lp.rank,
                lp.scale,
                act,
            )?;
        } else {
            fwd.conv2d_nchw_f32(
                enc,
                x,
                self.base.weight.view(),
                self.base.bias.as_ref().map(DeviceBuffer::view),
                y,
                scratch.col.view(),
                scratch.gemm.view(),
                spec,
                act,
            )?;
        }
        Ok(())
    }

    /// Encodes backward pass (`d_x` with `beta_dx`, plus `d_lora_A/B += ...` when wrapped).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn backward<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        h_in: usize,
        w_in: usize,
        beta_dx: f32,
    ) -> Result<()> {
        let spec = self.spec(batch, h_in, w_in);
        if let Some(idx) = self.lora_idx {
            let lp = &bank.params[idx];
            vtrain.lora_conv2d_bwd_f32(
                fwd,
                enc,
                x,
                dy,
                self.base.weight.view(),
                lp.a.view(),
                lp.b.view(),
                dx,
                lp.da.view(),
                lp.db.view(),
                scratch.col.view(),
                scratch.gemm.view(),
                scratch.dcol.view(),
                scratch.lora_h.view(),
                scratch.lora_dh.view(),
                spec,
                lp.rank,
                lp.scale,
                beta_dx,
                1.0,
            )?;
        } else {
            vtrain.conv2d_bwd_dx_nchw_f32(
                fwd,
                enc,
                dy,
                self.base.weight.view(),
                dx,
                scratch.gemm.view(),
                scratch.dcol.view(),
                spec,
                beta_dx,
            )?;
        }
        Ok(())
    }
}

/// Trainable Linear layer (frozen base weight + optional Rank-`r` LoRA adapter when
/// `in_features >= 32 && out_features >= 32`).
#[derive(Debug)]
pub struct TrainLinear<B: Backend> {
    /// Frozen base linear weights.
    pub base: GpuLinear<B>,
    /// Index into [`LoraBank::params`], if eligible for LoRA.
    pub lora_idx: Option<usize>,
}

impl<B: Backend> TrainLinear<B> {
    /// Loads a Linear layer and registers a LoRA adapter when `in >= 32 && out >= 32`.
    ///
    /// # Errors
    ///
    /// Propagates missing tensor or GPU upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        dev: &B,
        store: &WeightStore,
        bank: &mut LoraBank<B>,
        prefix: &str,
        rank: usize,
        alpha: f32,
    ) -> Result<Self> {
        let base = GpuLinear::load(dev, store, prefix)?;
        let lora_idx = if rank > 0 && base.in_features >= 32 && base.out_features >= 32 {
            let r = rank.min(base.in_features).min(base.out_features);
            Some(bank.register(
                dev,
                prefix.to_owned(),
                vec![r, base.in_features],
                vec![base.out_features, r],
                r,
                alpha,
                base.in_features,
            )?)
        } else {
            None
        };
        Ok(Self { base, lora_idx })
    }

    /// Encodes forward pass (`base` + optional LoRA).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
    ) -> Result<()> {
        if let Some(idx) = self.lora_idx {
            let lp = &bank.params[idx];
            vtrain.lora_linear_fwd_f32(
                fwd,
                enc,
                x,
                self.base.weight.view(),
                self.base.bias.as_ref().map(DeviceBuffer::view),
                lp.a.view(),
                lp.b.view(),
                y,
                scratch.lora_h.view(),
                rows,
                self.base.in_features,
                self.base.out_features,
                lp.rank,
                lp.scale,
            )?;
        } else {
            fwd.linear_f32(
                enc,
                x,
                self.base.weight.view(),
                self.base.bias.as_ref().map(DeviceBuffer::view),
                y,
                rows,
                self.base.in_features,
                self.base.out_features,
            )?;
        }
        Ok(())
    }

    /// Encodes backward pass (`d_x` with `beta_dx`, plus `d_lora_A/B += ...` when wrapped).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn backward<E: KernelEncoder<B>>(
        &self,
        vtrain: &SharedVisionTrainOps<B>,
        bank: &LoraBank<B>,
        scratch: &TrainScratch<B>,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        rows: usize,
        beta_dx: f32,
    ) -> Result<()> {
        if let Some(idx) = self.lora_idx {
            let lp = &bank.params[idx];
            vtrain.lora_linear_bwd_f32(
                enc,
                x,
                dy,
                self.base.weight.view(),
                lp.a.view(),
                lp.b.view(),
                dx,
                lp.da.view(),
                lp.db.view(),
                scratch.lora_h.view(),
                scratch.lora_dh.view(),
                rows,
                self.base.in_features,
                self.base.out_features,
                lp.rank,
                lp.scale,
                beta_dx,
                1.0,
            )?;
        } else {
            vtrain.f32_gemm_nn(
                enc,
                dy,
                self.base.weight.view(),
                dx,
                rows,
                self.base.out_features,
                self.base.in_features,
                1.0,
                beta_dx,
            )?;
        }
        Ok(())
    }
}
