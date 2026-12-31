//! Checkpoint loading, inference/eval weight preparation, and LoRA adapter serialization for
//! [`F5DiT`].

use std::{collections::BTreeMap, fs, path::Path};

use safetensors::SafeTensors;
use tensa_audio_train::{AudioTrainError, Result, read_f32_tensor};
use tensa_core::DType;
use tensa_nn::{Linear, LoraConfig, Module, Parameter};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{F5Config, F5DiT, block::GroupedConv1d31};

impl<B: PrimBackend> F5DiT<B> {
    /// Loads pretrained `SWivid/F5-TTS` (`F5TTS_v1_Base/model_1250000.safetensors`) weights onto
    /// `dev`.
    ///
    /// # Errors
    /// Propagates file I/O, safetensors, or shape-mismatch errors.
    pub fn load_hf(
        dev: &Device<B>,
        path: &Path,
        cfg: F5Config,
        lora_cfg: LoraConfig,
    ) -> Result<Self> {
        let raw = fs::read(path)?;
        let st = SafeTensors::deserialize(&raw)?;
        let mut model = Self::new(dev, cfg, lora_cfg)?;
        let pfx = if st
            .names()
            .contains(&"ema_model.transformer.proj_out.weight")
        {
            "ema_model.transformer."
        } else {
            "transformer."
        };

        let load_t_checked = |key: &str, expected: &[usize]| -> Result<Tensor<B>> {
            let full = format!("{pfx}{key}");
            let (sh, vals) = read_f32_tensor(&st, &full)?;
            let expected_len: usize = expected.iter().product();
            if sh != expected || vals.len() != expected_len {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {full} shape mismatch: expected {expected:?}, got {sh:?}"
                )));
            }
            Ok(Tensor::from_slice_f32(dev, &vals, sh)?)
        };
        let load_lin = |lin: &Linear<B>, key: &str| -> Result<()> {
            let w_shape = lin.weight.data().dims().to_vec();
            lin.weight
                .set_data(load_t_checked(&format!("{key}.weight"), &w_shape)?);
            if let Some(ref b) = lin.bias {
                let b_shape = b.data().dims().to_vec();
                b.set_data(load_t_checked(&format!("{key}.bias"), &b_shape)?);
            }
            Ok(())
        };

        load_lin(&model.time_embed.mlp_0, "time_embed.time_mlp.0")?;
        load_lin(&model.time_embed.mlp_2, "time_embed.time_mlp.2")?;
        let text_embed_shape = model.text_embed.weight.data().dims().to_vec();
        model.text_embed.weight.set_data(load_t_checked(
            "text_embed.text_embed.weight",
            &text_embed_shape,
        )?);

        for (i, blk) in model.text_blocks.iter().enumerate() {
            let p = format!("text_embed.text_blocks.{i}");
            let dw_key = format!("{pfx}{p}.dwconv.weight");
            let (dw_sh, dw) = read_f32_tensor(&st, &dw_key)?;
            let dim = blk.dim();
            let expected_dw = [dim, 1, 7];
            if dw_sh != expected_dw || dw.len() != dim * 7 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {dw_key} shape mismatch: expected {expected_dw:?}, got \
                     {dw_sh:?}"
                )));
            }
            let mut dw_t = vec![0.0_f32; 7 * dim];
            for c in 0..dim {
                for j in 0..7 {
                    dw_t[j * dim + c] = dw[c * 7 + j];
                }
            }
            blk.dw_weight
                .set_data(Tensor::from_slice_f32(dev, &dw_t, [7, dim])?);
            blk.dw_bias
                .set_data(load_t_checked(&format!("{p}.dwconv.bias"), &[dim])?);
            blk.norm
                .weight
                .set_data(load_t_checked(&format!("{p}.norm.weight"), &[dim])?);
            blk.norm
                .bias
                .set_data(load_t_checked(&format!("{p}.norm.bias"), &[dim])?);
            load_lin(&blk.pwconv1, &format!("{p}.pwconv1"))?;
            let grn_shape = blk.grn.gamma.data().dims().to_vec();
            blk.grn
                .gamma
                .set_data(load_t_checked(&format!("{p}.grn.gamma"), &grn_shape)?);
            blk.grn
                .beta
                .set_data(load_t_checked(&format!("{p}.grn.beta"), &grn_shape)?);
            load_lin(&blk.pwconv2, &format!("{p}.pwconv2"))?;
        }

        load_lin(&model.input_proj, "input_embed.proj")?;
        let load_gconv = |gc: &GroupedConv1d31<B>, key: &str| -> Result<()> {
            // HF weight: [C_out=1024, C_in_g=64, K=31] -> [C_out=1024, K=31, C_in_g=64]
            let w_key = format!("{pfx}{key}.weight");
            let (w_sh, w) = read_f32_tensor(&st, &w_key)?;
            let dim = gc.groups * gc.g_dim;
            let dg = gc.g_dim;
            let expected_w = [dim, dg, 31];
            if w_sh != expected_w || w.len() != dim * dg * 31 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint tensor {w_key} shape mismatch: expected {expected_w:?}, got \
                     {w_sh:?}"
                )));
            }
            let mut w_dkg = vec![0.0_f32; dim * 31 * dg];
            for out_c in 0..dim {
                for ci in 0..dg {
                    for k in 0..31 {
                        let src = (out_c * dg + ci) * 31 + k;
                        let dst = (out_c * 31 + k) * dg + ci;
                        w_dkg[dst] = w[src];
                    }
                }
            }
            gc.weight_dkg
                .set_data(Tensor::from_slice_f32(dev, &w_dkg, [dim, 31, dg])?);
            gc.bias
                .set_data(load_t_checked(&format!("{key}.bias"), &[dim])?);
            Ok(())
        };
        load_gconv(&model.conv_pos_0, "input_embed.conv_pos_embed.conv1d.0")?;
        load_gconv(&model.conv_pos_2, "input_embed.conv_pos_embed.conv1d.2")?;

        if let Ok((inv_sh, inv)) = read_f32_tensor(&st, &format!("{pfx}rotary_embed.inv_freq")) {
            let expected_half = model.cfg.dim_head / 2;
            if inv_sh != [expected_half] || inv.len() != expected_half {
                return Err(AudioTrainError::InvalidArg(format!(
                    "checkpoint rotary_embed.inv_freq shape mismatch: expected [{expected_half}], \
                     got {inv_sh:?}"
                )));
            }
            model.inv_freq = inv;
        }

        for (i, blk) in model.blocks.iter().enumerate() {
            let p = format!("transformer_blocks.{i}");
            load_lin(&blk.attn_norm_linear, &format!("{p}.attn_norm.linear"))?;
            load_lin(&blk.to_q.base, &format!("{p}.attn.to_q"))?;
            load_lin(&blk.to_k.base, &format!("{p}.attn.to_k"))?;
            load_lin(&blk.to_v.base, &format!("{p}.attn.to_v"))?;
            load_lin(&blk.to_out.base, &format!("{p}.attn.to_out.0"))?;
            load_lin(&blk.ff0.base, &format!("{p}.ff.ff.0.0"))?;
            load_lin(&blk.ff2.base, &format!("{p}.ff.ff.2"))?;
        }

        load_lin(&model.norm_out_linear, "norm_out.linear")?;
        load_lin(&model.proj_out, "proj_out")?;
        Ok(model)
    }

    /// Folds LoRA weights into base matrices and caches fused 3-in-1 QKV matrices across all 22
    /// DiT blocks for peak standalone inference throughput (zero LoRA overhead + fused
    /// `gelu_mlp_bias`). Pass `use_bf16 = true` to convert frozen linear weights in-place to
    /// `DType::BF16` (halving VRAM and enabling Metal 4 NAX BF16 Tensor Core GEMMs with FP32
    /// accumulation). Because in-place BF16 conversion drops FP32 base precision, use
    /// [`Self::prepare_for_eval`] when training will resume via [`Self::unmerge_for_training`].
    ///
    /// # Errors
    /// Propagates GPU tensor errors.
    pub fn prepare_for_inference(&mut self, use_bf16: bool) -> Result<()> {
        for blk in &mut self.blocks {
            blk.prepare_fused_inference(use_bf16, false)?;
            if use_bf16 {
                blk.attn_norm_linear
                    .weight
                    .set_data(blk.attn_norm_linear.weight.data().to_dtype(DType::BF16)?);
            }
        }
        if use_bf16 {
            self.conv_pos_0
                .weight_dkg
                .set_data(self.conv_pos_0.weight_dkg.data().to_dtype(DType::BF16)?);
            self.conv_pos_0.bf16_weight_dkg = None;
            self.conv_pos_2
                .weight_dkg
                .set_data(self.conv_pos_2.weight_dkg.data().to_dtype(DType::BF16)?);
            self.conv_pos_2.bf16_weight_dkg = None;
            self.input_proj
                .weight
                .set_data(self.input_proj.weight.data().to_dtype(DType::BF16)?);
            self.norm_out_linear
                .weight
                .set_data(self.norm_out_linear.weight.data().to_dtype(DType::BF16)?);
            self.proj_out
                .weight
                .set_data(self.proj_out.weight.data().to_dtype(DType::BF16)?);
        }
        Ok(())
    }

    /// Reversible inference preparation for periodic evaluation during LoRA training.
    /// When `use_bf16 = true`, caches BF16 inference copies alongside lossless FP32 base weights
    /// so [`Self::unmerge_for_training`] restores bit-exact FP32 base weights.
    ///
    /// # Errors
    /// Propagates GPU tensor errors.
    pub fn prepare_for_eval(&mut self, use_bf16: bool) -> Result<()> {
        for blk in &mut self.blocks {
            blk.prepare_fused_inference(use_bf16, true)?;
        }
        if use_bf16 {
            self.conv_pos_0.bf16_weight_dkg =
                Some(self.conv_pos_0.weight_dkg.data().to_dtype(DType::BF16)?);
            self.conv_pos_2.bf16_weight_dkg =
                Some(self.conv_pos_2.weight_dkg.data().to_dtype(DType::BF16)?);
        }
        Ok(())
    }

    /// Reverses [`Self::prepare_for_eval`] (or FP32 [`Self::prepare_for_inference`]), restoring
    /// separate LoRA branches and exact FP32 base weights for continued fine-tuning.
    ///
    /// # Errors
    /// Returns an error if called after destructive BF16 [`Self::prepare_for_inference`], or
    /// propagates GPU tensor errors.
    pub fn unmerge_for_training(&mut self) -> Result<()> {
        self.conv_pos_0.bf16_weight_dkg = None;
        self.conv_pos_2.bf16_weight_dkg = None;
        for blk in &mut self.blocks {
            blk.unmerge_inference()?;
        }
        Ok(())
    }

    /// Freezes all base pretrained weights and enables gradients exclusively on LoRA adapters.
    pub fn freeze_base_for_lora(&self) -> Vec<Parameter<B>> {
        let mut all = BTreeMap::new();
        self.named_parameters("", &mut all);
        for p in all.values() {
            p.set_requires_grad(false);
        }
        let lora = self.lora_named_parameters();
        let mut trainable = Vec::with_capacity(lora.len());
        for p in lora.into_values() {
            p.set_requires_grad(true);
            trainable.push(p);
        }
        trainable
    }

    /// Returns all LoRA adapter parameters keyed by stable names.
    #[must_use]
    pub fn lora_named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.lora_named_parameters(&format!("blocks.{i}"), &mut out);
        }
        out
    }

    /// Saves only the LoRA adapter parameters to a compact safetensors file (~19 MB for `r=16`).
    ///
    /// # Errors
    /// Propagates safetensors serialization errors.
    pub fn save_lora(&self, path: &Path) -> Result<()> {
        let lora = self.lora_named_parameters();
        let mut host: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(lora.len());
        for (k, p) in lora {
            let t = p.data();
            let dims = t.dims().to_vec();
            let vals = t.to_vec_f32()?;
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            host.push((k, dims, bytes));
        }
        let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = host
            .iter()
            .map(|(k, dims, bytes)| {
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, dims.clone(), bytes)
                    .map(|tv| (k.as_str(), tv))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let data = safetensors::serialize(views, None)?;
        fs::write(path, data)?;
        Ok(())
    }

    /// Loads LoRA adapter parameters saved by [`F5DiT::save_lora`].
    ///
    /// # Errors
    /// Propagates file I/O or missing-key errors.
    pub fn load_lora(&self, dev: &Device<B>, path: &Path) -> Result<()> {
        let raw = fs::read(path)?;
        self.load_lora_bytes(dev, &raw)
    }

    /// Loads LoRA adapter parameters directly from an in-memory safetensors byte slice.
    ///
    /// # Errors
    /// Propagates safetensors deserialization or shape-mismatch errors.
    pub fn load_lora_bytes(&self, dev: &Device<B>, raw: &[u8]) -> Result<()> {
        let st = SafeTensors::deserialize(raw)?;
        let lora = self.lora_named_parameters();
        for (k, p) in lora {
            let expected = p.data().dims().to_vec();
            let (sh, vals) = read_f32_tensor(&st, &k)?;
            if sh != expected {
                return Err(AudioTrainError::InvalidArg(format!(
                    "LoRA tensor {k} shape mismatch: expected {expected:?}, got {sh:?}"
                )));
            }
            p.set_data(Tensor::from_slice_f32(dev, &vals, sh)?);
        }
        Ok(())
    }
}
