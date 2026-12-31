//! Safe, direct-`pread` safetensors loading helpers for `tensa-nemotron` (`clade:RFC-160`,
//! `clade:RFC-159`).
#![forbid(unsafe_code)]

use half::{bf16, f16};
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, QuantWeight, SafetensorsRepo};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use crate::error::{NemotronError, Result};

/// Reads raw bytes for `name` from `repo`, validating exact byte length.
pub(crate) fn read_raw_bytes(
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<(StDtype, Vec<usize>, Vec<u8>)> {
    let (meta, bytes) = repo
        .read_vec(name)
        .map_err(|e| NemotronError::Weights(format!("failed reading `{name}`: {e}")))?;
    Ok((meta.dtype, meta.shape.clone(), bytes))
}

/// Converts any supported floating-point tensor (`BF16`, `F16`, `F32`) to host `Vec<f32>`.
pub(crate) fn load_f32_vec(
    repo: &SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<Vec<f32>> {
    let (dtype, shape, bytes) = read_raw_bytes(repo, name)?;
    let elems: usize = shape.iter().product();
    if elems != expected_elems {
        return Err(NemotronError::Weights(format!(
            "tensor `{name}` element count {elems} != expected {expected_elems} (shape={shape:?})"
        )));
    }
    match dtype {
        StDtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        StDtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        StDtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        other => Err(NemotronError::Weights(format!(
            "tensor `{name}` has unsupported float dtype {other:?}"
        ))),
    }
}

/// Loads a floating-point tensor as an FP32 GPU buffer.
pub(crate) fn load_f32_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<B::Buffer> {
    let vals = load_f32_vec(repo, name, expected_elems)?;
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(dev.device_buffer_from_slice(&bytes)?)
}

/// Loads a floating-point tensor (`BF16`, `F16`, or `F32`) into a BF16 GPU buffer.
pub(crate) fn load_bf16_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<B::Buffer> {
    let (dtype, shape, bytes) = read_raw_bytes(repo, name)?;
    let elems: usize = shape.iter().product();
    if elems != expected_elems {
        return Err(NemotronError::Weights(format!(
            "tensor `{name}` element count {elems} != expected {expected_elems} (shape={shape:?})"
        )));
    }
    let bf16_bytes = to_bf16_bytes(name, dtype, &bytes)?;
    Ok(dev.device_buffer_from_slice(&bf16_bytes)?)
}

/// Converts raw floating-point bytes (`BF16`, `F16`, or `F32`) to packed BF16 bytes.
pub(crate) fn to_bf16_bytes(name: &str, dtype: StDtype, bytes: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        StDtype::BF16 => Ok(bytes.to_vec()),
        StDtype::F32 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for &c in bytes.as_chunks::<4>().0 {
                out.extend_from_slice(&bf16::from_f32(f32::from_le_bytes(c)).to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F16 => {
            let mut out = Vec::with_capacity(bytes.len());
            for &c in bytes.as_chunks::<2>().0 {
                out.extend_from_slice(
                    &bf16::from_f32(f16::from_le_bytes(c).to_f32()).to_le_bytes(),
                );
            }
            Ok(out)
        }
        other => Err(NemotronError::Weights(format!(
            "tensor `{name}` has unsupported dtype {other:?} for BF16 conversion"
        ))),
    }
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
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scales");
    let b_name = format!("{prefix}.biases");

    let (_, w_shape, w_bytes) = read_raw_bytes(repo, &w_name)?;
    let expected_w_bytes = out_dim * in_dim * (bits as usize) / 8;
    if w_bytes.len() != expected_w_bytes {
        return Err(NemotronError::Weights(format!(
            "MLX weight `{w_name}` byte len {} != expected {expected_w_bytes} (shape={w_shape:?})",
            w_bytes.len()
        )));
    }
    let groups = in_dim / (group_size as usize);
    let s_buf = load_bf16_buf(dev, repo, &s_name, out_dim * groups)?;
    let b_buf = load_bf16_buf(dev, repo, &b_name, out_dim * groups)?;
    let w_buf = dev.device_buffer_from_slice(&w_bytes)?;

    Ok(QuantWeight {
        w_q: w_buf,
        scales: s_buf,
        biases: b_buf,
        out_dim: out_dim as u32,
        in_dim: in_dim as u32,
        bits,
        group_size,
    })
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
    let (dtype, shape, bytes) = read_raw_bytes(repo, name)?;
    let elems: usize = shape.iter().product();
    if elems != out_dim * in_dim {
        return Err(NemotronError::Weights(format!(
            "tensor `{name}` element count {elems} != expected {} (shape={shape:?})",
            out_dim * in_dim
        )));
    }
    let bf16_bytes = to_bf16_bytes(name, dtype, &bytes)?;
    Ok(SharedLinearWeight::from_bf16_bytes(
        dev,
        &bf16_bytes,
        out_dim,
        in_dim,
        quant_bits,
        allow_marlin,
    )?)
}

/// Loads an MLX-Affine Q4/Q8 projection (automatically Marlin-repacked on CUDA SM80+ when
/// `allow_marlin` is `true`), falling back to dense BF16 when `{prefix}.scales` is absent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_shared_mlx_or_bf16<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
    allow_marlin: bool,
) -> Result<SharedLinearWeight<B>> {
    let s_name = format!("{prefix}.scales");
    if !repo.contains(&s_name) {
        return load_shared_bf16_or_quant(
            dev,
            repo,
            &format!("{prefix}.weight"),
            out_dim,
            in_dim,
            LoadTimeQuantBits::None,
            false,
        );
    }
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.biases");
    let (_, w_shape, w_bytes) = read_raw_bytes(repo, &w_name)?;
    let expected_w_bytes = out_dim * in_dim * (bits as usize) / 8;
    if w_bytes.len() != expected_w_bytes {
        return Err(NemotronError::Weights(format!(
            "MLX weight `{w_name}` byte len {} != expected {expected_w_bytes} (shape={w_shape:?})",
            w_bytes.len()
        )));
    }
    let groups = in_dim / (group_size as usize);
    let (s_dt, s_sh, s_raw) = read_raw_bytes(repo, &s_name)?;
    let (b_dt, b_sh, b_raw) = read_raw_bytes(repo, &b_name)?;
    let s_elems: usize = s_sh.iter().product();
    let b_elems: usize = b_sh.iter().product();
    if s_elems != out_dim * groups || b_elems != out_dim * groups {
        return Err(NemotronError::Weights(format!(
            "MLX scales/biases `{prefix}` element count mismatch"
        )));
    }
    let s_bf16_bytes = to_bf16_bytes(&s_name, s_dt, &s_raw)?;
    let b_bf16_bytes = to_bf16_bytes(&b_name, b_dt, &b_raw)?;
    Ok(SharedLinearWeight::from_mlx_quant_bf16_bytes(
        dev,
        &w_bytes,
        &s_bf16_bytes,
        &b_bf16_bytes,
        out_dim,
        in_dim,
        bits,
        group_size,
        allow_marlin,
    )?)
}

/// Loads a single scalar `f32` tensor (e.g. ModelOpt NVFP4 `weight_scale_2`).
pub(crate) fn load_scalar_f32(repo: &SafetensorsRepo, name: &str) -> Result<f32> {
    let vals = load_f32_vec(repo, name, 1)?;
    vals.first()
        .copied()
        .ok_or_else(|| NemotronError::Weights(format!("empty scalar tensor `{name}`")))
}

/// Loads a raw U8 / F8_E4M3 tensor with exact byte-length verification.
pub(crate) fn load_u8_bytes(
    repo: &SafetensorsRepo,
    name: &str,
    expected_bytes: usize,
) -> Result<Vec<u8>> {
    let (dtype, shape, bytes) = read_raw_bytes(repo, name)?;
    if !matches!(dtype, StDtype::U8 | StDtype::F8_E4M3) {
        return Err(NemotronError::Weights(format!(
            "tensor `{name}` expected U8/F8_E4M3, got {dtype:?}"
        )));
    }
    if bytes.len() != expected_bytes {
        return Err(NemotronError::Weights(format!(
            "tensor `{name}` byte len {} != expected {expected_bytes} (shape={shape:?})",
            bytes.len()
        )));
    }
    Ok(bytes)
}
