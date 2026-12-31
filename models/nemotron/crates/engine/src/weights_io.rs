//! Safe, direct-`pread` safetensors loading adapters for `tensa-nemotron` (`clade:RFC-160`,
//! `clade:RFC-159`), delegating validation, conversion, and quantization to
//! `tensa_model_kit::weight_loader`.
#![forbid(unsafe_code)]

use tensa_core::{Backend, QuantWeight, SafetensorsRepo};
use tensa_model_kit::{ModelKitError, WeightLoaderRef, weight_loader};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use crate::error::{NemotronError, Result};

fn map_kit_err(err: ModelKitError) -> NemotronError {
    match err {
        ModelKitError::Backend(b) => NemotronError::Backend(b),
        other => NemotronError::Weights(other.to_string()),
    }
}

/// Loads a floating-point tensor (`F32`, `BF16`, `F16`, or `F8_E4M3`) as an FP32 GPU buffer.
pub(crate) fn load_f32_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<B::Buffer> {
    WeightLoaderRef::new(dev, repo)
        .load_f32_by_elems(name, expected_elems)
        .map_err(map_kit_err)
}

/// Loads a floating-point tensor (`BF16`, `F16`, or `F32`) into a BF16 GPU buffer.
pub(crate) fn load_bf16_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<B::Buffer> {
    WeightLoaderRef::new(dev, repo)
        .load_bf16_by_elems(name, expected_elems)
        .map_err(map_kit_err)
}

/// Reads a floating-point tensor (`BF16`, `F16`, or `F32`) as packed little-endian BF16 bytes.
pub(crate) fn load_bf16_bytes(
    repo: &SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<Vec<u8>> {
    weight_loader::read_bf16_bytes(repo, name, expected_elems).map_err(map_kit_err)
}

/// Loads an MLX-Affine quantized linear projection (`{prefix}.weight`, `{prefix}.scales`,
/// `{prefix}.biases`) into a [`QuantWeight`].
pub(crate) fn load_mlx_quant_weight<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Result<QuantWeight<B>> {
    WeightLoaderRef::new(dev, repo)
        .load_mlx_quant_weight(prefix, out_dim, in_dim, bits, group_size)
        .map_err(map_kit_err)
}

/// Loads a dense BF16/F16/F32 weight tensor into a [`SharedLinearWeight`], optionally quantizing
/// at load time (`Q8` or `Q4`, with automatic Marlin repacking on CUDA SM80+ when `allow_marlin`
/// is `true`).
pub(crate) fn load_shared_bf16_or_quant<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    out_dim: usize,
    in_dim: usize,
    quant_bits: LoadTimeQuantBits,
    allow_marlin: bool,
) -> Result<SharedLinearWeight<B>> {
    WeightLoaderRef::new(dev, repo)
        .load_linear(name, out_dim, in_dim, Some(quant_bits), Some(allow_marlin))
        .map_err(map_kit_err)
}

/// Loads an MLX-Affine Q4/Q8 projection (automatically Marlin-repacked on CUDA SM80+ when
/// `allow_marlin` is `true`), falling back to dense BF16 when `{prefix}.scales` is absent.
pub(crate) fn load_shared_mlx_or_bf16<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    allow_marlin: bool,
) -> Result<SharedLinearWeight<B>> {
    WeightLoaderRef::new(dev, repo)
        .load_linear(
            prefix,
            out_dim,
            in_dim,
            Some(LoadTimeQuantBits::None),
            Some(allow_marlin),
        )
        .map_err(map_kit_err)
}

/// Loads a single scalar `f32` tensor (e.g. ModelOpt NVFP4 `weight_scale_2`).
pub(crate) fn load_scalar_f32(repo: &SafetensorsRepo, name: &str) -> Result<f32> {
    weight_loader::read_scalar_f32(repo, name).map_err(map_kit_err)
}

/// Loads a raw U8 / F8_E4M3 tensor with exact byte-length verification.
pub(crate) fn load_u8_bytes(
    repo: &SafetensorsRepo,
    name: &str,
    expected_bytes: usize,
) -> Result<Vec<u8>> {
    weight_loader::read_u8_bytes(repo, name, expected_bytes).map_err(map_kit_err)
}
