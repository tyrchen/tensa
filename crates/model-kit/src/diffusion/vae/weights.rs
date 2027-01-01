//! Weight structures and SafeTensors loaders for [`super::AutoencoderKlDecoder`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer};

use crate::{
    error::{ModelKitError, Result},
    weight_loader::ModelWeightLoader,
};

pub(super) struct Conv2dWeights<B: Backend> {
    pub(super) weight: B::Buffer,
    pub(super) bias: Option<B::Buffer>,
    pub(super) c_in: usize,
    pub(super) c_out: usize,
    pub(super) k: usize,
    pub(super) pad: usize,
}

pub(super) struct GroupNormWeights<B: Backend> {
    pub(super) weight: B::Buffer,
    pub(super) bias: B::Buffer,
    pub(super) channels: usize,
}

pub(super) struct ResnetBlockWeights<B: Backend> {
    pub(super) norm1: GroupNormWeights<B>,
    pub(super) conv1: Conv2dWeights<B>,
    pub(super) norm2: GroupNormWeights<B>,
    pub(super) conv2: Conv2dWeights<B>,
    pub(super) shortcut: Option<Conv2dWeights<B>>,
}

pub(super) struct MidAttentionWeights<B: Backend> {
    pub(super) group_norm: GroupNormWeights<B>,
    pub(super) to_q: (B::Buffer, Option<B::Buffer>),
    pub(super) to_k: (B::Buffer, Option<B::Buffer>),
    pub(super) to_v: (B::Buffer, Option<B::Buffer>),
    pub(super) to_out: (B::Buffer, Option<B::Buffer>),
    pub(super) channels: usize,
    pub(super) num_heads: usize,
}

pub(super) struct UpBlockWeights<B: Backend> {
    pub(super) resnets: Vec<ResnetBlockWeights<B>>,
    pub(super) upsample_conv: Option<Conv2dWeights<B>>,
}

pub(super) fn load_conv2d<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    k: usize,
    pad: usize,
    bytes: &mut usize,
) -> Result<Conv2dWeights<B>> {
    let weight = loader.load_f32(&format!("{prefix}.weight"), &[c_out, c_in, k, k])?;
    *bytes = bytes.saturating_add(weight.len_bytes());
    let bias = loader.load_optional_bias_f32(&format!("{prefix}.bias"), c_out)?;
    if let Some(ref b) = bias {
        *bytes = bytes.saturating_add(b.len_bytes());
    }
    Ok(Conv2dWeights {
        weight,
        bias,
        c_in,
        c_out,
        k,
        pad,
    })
}

pub(super) fn load_group_norm<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix: &str,
    channels: usize,
    bytes: &mut usize,
) -> Result<GroupNormWeights<B>> {
    let weight = loader.load_f32(&format!("{prefix}.weight"), &[channels])?;
    let bias = loader.load_f32(&format!("{prefix}.bias"), &[channels])?;
    *bytes = bytes.saturating_add(weight.len_bytes() + bias.len_bytes());
    Ok(GroupNormWeights {
        weight,
        bias,
        channels,
    })
}

pub(super) fn load_resnet<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    bytes: &mut usize,
) -> Result<ResnetBlockWeights<B>> {
    let norm1 = load_group_norm(loader, &format!("{prefix}.norm1"), in_ch, bytes)?;
    let conv1 = load_conv2d(
        loader,
        &format!("{prefix}.conv1"),
        in_ch,
        out_ch,
        3,
        1,
        bytes,
    )?;
    let norm2 = load_group_norm(loader, &format!("{prefix}.norm2"), out_ch, bytes)?;
    let conv2 = load_conv2d(
        loader,
        &format!("{prefix}.conv2"),
        out_ch,
        out_ch,
        3,
        1,
        bytes,
    )?;
    let shortcut = if in_ch != out_ch {
        let sc = if loader.contains(&format!("{prefix}.conv_shortcut.weight")) {
            format!("{prefix}.conv_shortcut")
        } else {
            format!("{prefix}.nin_shortcut")
        };
        Some(load_conv2d(loader, &sc, in_ch, out_ch, 1, 0, bytes)?)
    } else {
        None
    };
    Ok(ResnetBlockWeights {
        norm1,
        conv1,
        norm2,
        conv2,
        shortcut,
    })
}

fn load_attn_proj<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix: &str,
    names: &[&str],
    c: usize,
    bytes: &mut usize,
) -> Result<(B::Buffer, Option<B::Buffer>)> {
    let w_keys: Vec<String> = names
        .iter()
        .map(|n| format!("{prefix}.{n}.weight"))
        .collect();
    let w_refs: Vec<&str> = w_keys.iter().map(String::as_str).collect();
    let w = loader.load_f32_any(&w_refs, &[&[c, c], &[c, c, 1, 1]])?;
    *bytes = bytes.saturating_add(w.len_bytes());
    let b = names
        .iter()
        .map(|n| format!("{prefix}.{n}.bias"))
        .find(|k| loader.contains(k))
        .map(|k| loader.load_f32(&k, &[c]))
        .transpose()?;
    if let Some(ref bbuf) = b {
        *bytes = bytes.saturating_add(bbuf.len_bytes());
    }
    Ok((w, b))
}

pub(super) fn load_mid_attention<B: Backend>(
    loader: &ModelWeightLoader<B>,
    prefix: &str,
    channels: usize,
    bytes: &mut usize,
) -> Result<MidAttentionWeights<B>> {
    let group_norm = load_group_norm(loader, &format!("{prefix}.group_norm"), channels, bytes)?;
    let to_q = load_attn_proj(loader, prefix, &["to_q", "query", "q"], channels, bytes)?;
    let to_k = load_attn_proj(loader, prefix, &["to_k", "key", "k"], channels, bytes)?;
    let to_v = load_attn_proj(loader, prefix, &["to_v", "value", "v"], channels, bytes)?;
    let to_out = load_attn_proj(
        loader,
        prefix,
        &["to_out.0", "proj_attn", "proj_out"],
        channels,
        bytes,
    )?;
    let num_heads = if channels <= 512 {
        1
    } else if channels.is_multiple_of(64) {
        channels / 64
    } else {
        return Err(ModelKitError::InvalidInput(format!(
            "mid_attention channels={channels} > 512 must be divisible by 64"
        )));
    };
    Ok(MidAttentionWeights {
        group_norm,
        to_q,
        to_k,
        to_v,
        to_out,
        channels,
        num_heads,
    })
}
