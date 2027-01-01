//! Unified all-format linear weight auto-detection (`BF16`, `MLX`, `Marlin`, `BlockFp8`, `NvFp4`,
//! `AWQ`, `GPTQ`, `GGUF`) and Diffusers / BFL AutoencoderKL VAE weight directory helpers.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use safetensors::Dtype as StDtype;
use tensa_core::{Backend, CheckpointRoot, DEFAULT_FP8_BLOCK_SIZE, ShardIndex};
use tensa_ops::{GgufWeight, GptqZeroOffset, LoadTimeQuantBits, NvfpWeight, SharedLinearWeight};

use super::{
    ModelWeightLoader, WeightLoaderRef, WeightSource,
    repo_io::{f32_slice_to_bf16_bytes, read_scalar_f32, read_u8_bytes, require_meta},
    source::validate_gguf_shape,
};
use crate::error::{ModelKitError, Result};

impl<B: Backend> WeightLoaderRef<'_, B> {
    /// Auto-detects and loads a 2D SafeTensors linear projection `[out_dim, in_dim]` into
    /// [`SharedLinearWeight<B>`] across every supported storage format:
    /// 1. **MLX affine** (`{prefix}.weight` + `{prefix}.scales` + `{prefix}.biases`) -> `Quant` /
    ///    `Marlin`.
    /// 2. **2D Block-FP8** (`{prefix}.weight` `F8_E4M3`/`U8` + `{prefix}.weight_scale_inv` or
    ///    `{prefix}.scale_inv`) -> `BlockFp8`.
    /// 3. **NVFP4 `[1, 16]`** (`{prefix}.weight` `[out_dim, in_dim/2]` `U8` +
    ///    `{prefix}.weight_scale` `[out_dim, in_dim/16]` + optional `{prefix}.weight_scale_2`) ->
    ///    `NvFp4`.
    /// 4. **AutoAWQ / AutoGPTQ 4-bit** (`{prefix}.qweight` + `{prefix}.scales` + optional
    ///    `{prefix}.qzeros` / `{prefix}.g_idx`) -> `Quant` / `Marlin`.
    /// 5. **Dense BF16/F16/F32** (`{prefix}.weight` or exact `prefix`) -> `Bf16` (or load-time
    ///    quantized `Quant` / `Marlin`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensors, shape/byte/dtype mismatches, invalid
    /// quantization geometry, or GPU upload failures.
    pub fn load_unified_linear(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        quant_override: Option<LoadTimeQuantBits>,
        allow_marlin_override: Option<bool>,
    ) -> Result<SharedLinearWeight<B>> {
        let allow_marlin = allow_marlin_override.unwrap_or(self.allow_marlin);
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");

        // 1. MLX affine triplet -> Quant or Marlin
        if self.contains(&weight_key) && self.contains(&scales_key) && self.contains(&biases_key) {
            return self.load_linear(
                prefix,
                out_dim,
                in_dim,
                quant_override,
                allow_marlin_override,
            );
        }

        // 2. 2D Block-FP8 (`weight_scale_inv` or `scale_inv`) -> BlockFp8
        let fp8_scale_key = [
            format!("{prefix}.weight_scale_inv"),
            format!("{prefix}.scale_inv"),
        ]
        .into_iter()
        .find(|k| self.contains(k));
        if let Some(scale_key) = fp8_scale_key
            && self.contains(&weight_key)
        {
            let w_meta = require_meta(self.repo, &weight_key)?;
            if matches!(w_meta.dtype, StDtype::F8_E4M3 | StDtype::U8)
                && w_meta.shape.as_slice() == [out_dim, in_dim]
            {
                let (block_n, block_k) =
                    infer_block_fp8_sizes(self.repo, &scale_key, out_dim, in_dim)?;
                let weight = self.load_block_fp8_weight(
                    &weight_key,
                    &scale_key,
                    out_dim,
                    in_dim,
                    block_n,
                    block_k,
                )?;
                return Ok(SharedLinearWeight::from_block_fp8(weight));
            }
        }

        // 3. NVFP4 `[1, 16]` (`weight` U8 `[out_dim, in_dim/2]` + `weight_scale` `[out_dim,
        //    in_dim/16]` + optional scalar `weight_scale_2`) -> NvFp4
        let nvfp_scale_key = format!("{prefix}.weight_scale");
        if self.contains(&weight_key) && self.contains(&nvfp_scale_key) && in_dim.is_multiple_of(16)
        {
            let w_meta = require_meta(self.repo, &weight_key)?;
            if w_meta.dtype == StDtype::U8 && w_meta.shape.as_slice() == [out_dim, in_dim / 2] {
                return self.load_nvfp4_linear(prefix, out_dim, in_dim, allow_marlin);
            }
        }

        // 4. AutoAWQ / AutoGPTQ 4-bit (`qweight` + `scales`) -> Quant or Marlin
        let qweight_key = format!("{prefix}.qweight");
        if self.contains(&qweight_key) && self.contains(&scales_key) {
            return self.load_awq_or_gptq_linear(prefix, out_dim, in_dim, allow_marlin);
        }

        // 5. Dense BF16 / F16 / F32 fallback (honors load-time quantization & Marlin policy)
        self.load_linear(
            prefix,
            out_dim,
            in_dim,
            quant_override,
            allow_marlin_override,
        )
    }

    fn load_nvfp4_linear(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        allow_marlin: bool,
    ) -> Result<SharedLinearWeight<B>> {
        let weight_key = format!("{prefix}.weight");
        let scale_key = format!("{prefix}.weight_scale");
        let scale2_key = format!("{prefix}.weight_scale_2");

        let pk_cols = in_dim / 2;
        let sc_cols = in_dim / 16;
        self.validate_tensor(&weight_key, &[out_dim, pk_cols])?;
        let s_meta = self.validate_tensor(&scale_key, &[out_dim, sc_cols])?;
        if !matches!(s_meta.dtype, StDtype::F8_E4M3 | StDtype::U8) {
            return Err(ModelKitError::UnsupportedDtype {
                name: scale_key,
                dtype: s_meta.dtype_str().to_owned(),
            });
        }
        let packed = read_u8_bytes(self.repo, &weight_key, out_dim * pk_cols)?;
        let scales = read_u8_bytes(self.repo, &scale_key, out_dim * sc_cols)?;
        let outer_scale = if self.contains(&scale2_key) {
            read_scalar_f32(self.repo, &scale2_key)?
        } else {
            1.0_f32
        };
        let weight = NvfpWeight::from_raw_bytes(
            self.dev,
            &packed,
            &scales,
            outer_scale,
            out_dim,
            in_dim,
            allow_marlin,
        )?;
        Ok(SharedLinearWeight::from_nvfp4(weight))
    }

    fn load_awq_or_gptq_linear(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        allow_marlin: bool,
    ) -> Result<SharedLinearWeight<B>> {
        let qweight_key = format!("{prefix}.qweight");
        let scales_key = format!("{prefix}.scales");
        let qzeros_key = format!("{prefix}.qzeros");
        let g_idx_key = format!("{prefix}.g_idx");

        let qw_meta = require_meta(self.repo, &qweight_key)?;
        let sc_meta = require_meta(self.repo, &scales_key)?;
        if sc_meta.shape.len() != 2 || sc_meta.shape[0] == 0 || sc_meta.shape[1] != out_dim {
            return Err(ModelKitError::ShapeMismatch {
                name: scales_key,
                expected: vec![in_dim / 128, out_dim],
                actual: sc_meta.shape.clone(),
            });
        }
        let num_groups = sc_meta.shape[0];
        if !in_dim.is_multiple_of(num_groups) {
            return Err(ModelKitError::InvalidInput(format!(
                "in_dim ({in_dim}) not divisible by 4-bit scales groups ({num_groups}) for \
                 '{scales_key}'"
            )));
        }
        let group_size = in_dim / num_groups;
        let loader = self.with_allow_marlin(allow_marlin);

        // Distinguish AWQ `[in_dim, out_dim / 8]` vs GPTQ `[in_dim / 8, out_dim]`.
        let is_awq_shape = out_dim.is_multiple_of(8)
            && qw_meta.shape.as_slice() == [in_dim, out_dim / 8]
            && self.contains(&qzeros_key)
            && !self.contains(&g_idx_key);
        if is_awq_shape {
            return loader.load_awq_linear(
                &qweight_key,
                &scales_key,
                &qzeros_key,
                out_dim,
                in_dim,
                group_size,
            );
        }

        let qzeros = self.contains(&qzeros_key).then_some(qzeros_key.as_str());
        let g_idx = self.contains(&g_idx_key).then_some(g_idx_key.as_str());
        loader.load_gptq_linear(
            &qweight_key,
            &scales_key,
            qzeros,
            g_idx,
            GptqZeroOffset::PlusOne,
            out_dim,
            in_dim,
            group_size,
        )
    }
}

impl<B: Backend> ModelWeightLoader<B> {
    /// Auto-detects and loads a 2D linear projection `[out_dim, in_dim]` into
    /// [`SharedLinearWeight<B>`] seamlessly across ALL supported formats:
    /// - **GGUF** (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS` -> native
    ///   zero-expansion [`SharedLinearWeight::Gguf`]; unquantized GGUF tensors -> `Bf16` /
    ///   load-time `Quant`/`Marlin`)
    /// - **SafeTensors** (`BF16`/`F16`/`F32`, `MLX` affine, `Marlin`, 2D `BlockFp8`, `NvFp4`,
    ///   `AutoAWQ`, `AutoGPTQ`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensors, shape/byte/dtype mismatches, invalid
    /// quantization geometry, or GPU upload failure.
    pub fn load_unified_linear(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        quant_override: Option<LoadTimeQuantBits>,
        allow_marlin_override: Option<bool>,
    ) -> Result<SharedLinearWeight<B>> {
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_unified_linear(
                prefix,
                out_dim,
                in_dim,
                quant_override,
                allow_marlin_override,
            ),
            WeightSource::Gguf(repo) => {
                let weight_key = format!("{prefix}.weight");
                let resolved_key = if self.contains(&weight_key) {
                    weight_key
                } else if self.contains(prefix) {
                    prefix.to_owned()
                } else {
                    return Err(ModelKitError::MissingTensor { name: weight_key });
                };
                let info = validate_gguf_shape(repo, &resolved_key, &[out_dim, in_dim])?;
                if info.ggml_type.has_fused_gpu_kernel() {
                    let weight =
                        GgufWeight::from_gguf_repo(self.dev.as_ref(), repo, &resolved_key)?;
                    return Ok(SharedLinearWeight::from_gguf(weight));
                }
                let vals = self.load_f32_auto(&resolved_key, &[out_dim, in_dim])?;
                let bf16_bytes = f32_slice_to_bf16_bytes(&vals);
                let quant_bits = quant_override.unwrap_or(self.default_quant);
                let allow_marlin = allow_marlin_override.unwrap_or(self.allow_marlin);
                Ok(SharedLinearWeight::from_bf16_bytes(
                    self.dev.as_ref(),
                    &bf16_bytes,
                    out_dim,
                    in_dim,
                    quant_bits,
                    allow_marlin,
                )?)
            }
        }
    }

    /// Opens a Diffusers / BFL AutoencoderKL VAE weights directory or single `.safetensors` file.
    ///
    /// Resolves in order:
    /// 1. Direct `.safetensors` file path.
    /// 2. `diffusion_pytorch_model.safetensors` inside `vae_path`.
    /// 3. Sharded `diffusion_pytorch_model.safetensors.index.json` inside `vae_path`.
    /// 4. `ae.safetensors` or `model.safetensors` / `model.safetensors.index.json` inside
    ///    `vae_path`.
    /// 5. Sorted `*.safetensors` files inside `vae_path`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if no valid SafeTensors weights exist or headers are corrupt.
    #[allow(clippy::disallowed_methods)]
    pub fn open_vae_weights(dev: Arc<B>, vae_path: &Path) -> Result<Self> {
        if vae_path.is_file() {
            return Self::open_file(dev, vae_path);
        }
        if !vae_path.is_dir() {
            return Err(ModelKitError::InvalidInput(format!(
                "VAE weights path does not exist: {}",
                vae_path.display()
            )));
        }

        for single in [
            "diffusion_pytorch_model.safetensors",
            "ae.safetensors",
            "model.safetensors",
        ] {
            let candidate = vae_path.join(single);
            if candidate.is_file() {
                return Self::open_file(dev, &candidate);
            }
        }

        for index_name in [
            "diffusion_pytorch_model.safetensors.index.json",
            "model.safetensors.index.json",
        ] {
            let index_path = vae_path.join(index_name);
            if index_path.is_file() {
                let shards = parse_safetensors_index_shards(vae_path, &index_path)?;
                return Self::open_files(dev, &shards);
            }
        }

        let mut shards: Vec<PathBuf> = std::fs::read_dir(vae_path)
            .map_err(|e| {
                ModelKitError::InvalidInput(format!(
                    "failed to list VAE directory {}: {e}",
                    vae_path.display()
                ))
            })?
            .filter_map(std::result::Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        shards.sort();
        if shards.is_empty() {
            return Err(ModelKitError::InvalidInput(format!(
                "no .safetensors VAE weights found in {}",
                vae_path.display()
            )));
        }
        Self::open_files(dev, &shards)
    }
}

fn infer_block_fp8_sizes(
    repo: &tensa_core::SafetensorsRepo,
    scale_key: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<(usize, usize)> {
    let s_meta = require_meta(repo, scale_key)?;
    if s_meta.shape.len() != 2 || s_meta.shape[0] == 0 || s_meta.shape[1] == 0 {
        return Err(ModelKitError::ShapeMismatch {
            name: scale_key.to_owned(),
            expected: vec![
                out_dim.div_ceil(DEFAULT_FP8_BLOCK_SIZE as usize),
                in_dim.div_ceil(DEFAULT_FP8_BLOCK_SIZE as usize),
            ],
            actual: s_meta.shape.clone(),
        });
    }
    let scale_rows = s_meta.shape[0];
    let scale_cols = s_meta.shape[1];
    let def = DEFAULT_FP8_BLOCK_SIZE as usize;
    let block_n = if out_dim.div_ceil(def) == scale_rows {
        def
    } else {
        out_dim.div_ceil(scale_rows)
    };
    let block_k = if in_dim.div_ceil(def) == scale_cols {
        def
    } else {
        in_dim.div_ceil(scale_cols)
    };
    Ok((block_n, block_k))
}

fn parse_safetensors_index_shards(dir: &Path, index_path: &Path) -> Result<Vec<PathBuf>> {
    let root = CheckpointRoot::open(dir)?;
    let idx = ShardIndex::load_from_path(index_path)?;
    let mut shards = Vec::new();
    for fname in idx.into_unique_shards() {
        shards.push(root.resolve_file(&fname)?);
    }
    if shards.is_empty() {
        return Err(ModelKitError::InvalidInput(format!(
            "empty shard index {}",
            index_path.display()
        )));
    }
    Ok(shards)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]
mod tests {
    use std::collections::BTreeMap;

    use half::bf16;
    use safetensors::{Dtype, serialize, tensor::TensorView};
    use tensa_core::{quantize_bf16_mlx_affine, quantize_f32_to_block_fp8_e4m3};
    use tensa_cpu::CpuContext;

    use super::*;

    #[test]
    fn load_unified_linear_auto_detects_bf16_mlx_block_fp8_nvfp4_awq_gptq() {
        let dev = Arc::new(CpuContext::new());
        let dir = tempfile::tempdir().unwrap();
        let (n, k) = (16usize, 64usize);

        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let w_bf16: Vec<u8> = w_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let (mlx_wq, mlx_sc, mlx_bi) = quantize_bf16_mlx_affine(&w_bf16, n, k, 4, 32).unwrap();
        let mlx_sc_bytes: Vec<u8> = mlx_sc.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mlx_bi_bytes: Vec<u8> = mlx_bi.iter().flat_map(|b| b.to_le_bytes()).collect();

        let (fp8_w, fp8_sc) = quantize_f32_to_block_fp8_e4m3(&w_f32, n, k, 128, 128).unwrap();
        let fp8_sc_bytes: Vec<u8> = fp8_sc.iter().flat_map(|s| s.to_le_bytes()).collect();

        let nv_pk = vec![0x21u8; n * (k / 2)];
        let nv_sc = vec![0x38u8; n * (k / 16)];
        let nv_sc2 = 0.25_f32.to_le_bytes().to_vec();

        // AWQ [k, n/8] + scales [k/32, n] + qzeros [k/32, n/8]
        let awq_qw = vec![0u8; k * (n / 8) * 4];
        let awq_qz = vec![0u8; (k / 32) * (n / 8) * 4];
        let awq_sc: Vec<u8> = vec![0.1_f32; (k / 32) * n]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        // GPTQ [k/8, n] + scales [k/32, n] (symmetric, no qzeros)
        let gptq_qw = vec![0u8; (k / 8) * n * 4];
        let gptq_sc = awq_sc.clone();

        let mut raw: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        raw.insert("dense.weight".into(), (Dtype::BF16, vec![n, k], w_bf16));
        raw.insert("mlx.weight".into(), (Dtype::U32, vec![n, k / 8], mlx_wq));
        raw.insert("mlx.scales".into(), (Dtype::BF16, vec![n, 2], mlx_sc_bytes));
        raw.insert("mlx.biases".into(), (Dtype::BF16, vec![n, 2], mlx_bi_bytes));
        raw.insert("fp8.weight".into(), (Dtype::F8_E4M3, vec![n, k], fp8_w));
        raw.insert(
            "fp8.weight_scale_inv".into(),
            (Dtype::F32, vec![1, 1], fp8_sc_bytes),
        );
        raw.insert("nvfp.weight".into(), (Dtype::U8, vec![n, k / 2], nv_pk));
        raw.insert(
            "nvfp.weight_scale".into(),
            (Dtype::F8_E4M3, vec![n, k / 16], nv_sc),
        );
        raw.insert("nvfp.weight_scale_2".into(), (Dtype::F32, vec![1], nv_sc2));
        raw.insert("awq.qweight".into(), (Dtype::I32, vec![k, n / 8], awq_qw));
        raw.insert(
            "awq.qzeros".into(),
            (Dtype::I32, vec![k / 32, n / 8], awq_qz),
        );
        raw.insert("awq.scales".into(), (Dtype::F32, vec![k / 32, n], awq_sc));
        raw.insert("gptq.qweight".into(), (Dtype::I32, vec![k / 8, n], gptq_qw));
        raw.insert("gptq.scales".into(), (Dtype::F32, vec![k / 32, n], gptq_sc));

        let views: Vec<(String, TensorView<'_>)> = raw
            .iter()
            .map(|(name, (dt, sh, bytes))| {
                (
                    name.clone(),
                    TensorView::new(*dt, sh.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let st_path = dir.path().join("model.safetensors");
        std::fs::write(&st_path, serialize(views, None).unwrap()).unwrap();

        let loader = ModelWeightLoader::open_file(dev, &st_path).unwrap();
        assert!(matches!(
            loader
                .load_unified_linear("dense", n, k, None, None)
                .unwrap(),
            SharedLinearWeight::Bf16 { .. }
        ));
        assert!(matches!(
            loader.load_unified_linear("mlx", n, k, None, None).unwrap(),
            SharedLinearWeight::Quant(_)
        ));
        assert!(matches!(
            loader.load_unified_linear("fp8", n, k, None, None).unwrap(),
            SharedLinearWeight::BlockFp8 { .. }
        ));
        assert!(matches!(
            loader
                .load_unified_linear("nvfp", n, k, None, None)
                .unwrap(),
            SharedLinearWeight::NvFp4 { .. }
        ));
        assert!(matches!(
            loader.load_unified_linear("awq", n, k, None, None).unwrap(),
            SharedLinearWeight::Quant(_)
        ));
        assert!(matches!(
            loader
                .load_unified_linear("gptq", n, k, None, None)
                .unwrap(),
            SharedLinearWeight::Quant(_)
        ));
    }
}
