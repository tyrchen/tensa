//! Weight loaders and GPU layer structs for [`crate::gpu_hift::GpuCausalHiFT`].
#![forbid(unsafe_code)]

use tensa_core::Backend;

use crate::{
    error::{CosyVoice3Error, Result},
    gpu::{CosyGpuRuntime, GpuConv1d},
    weights::WeightStore,
};

pub(crate) struct GpuStridedConv1d<B: Backend> {
    pub(crate) weight_f32: B::Buffer,
    pub(crate) bias_f32: B::Buffer,
    pub(crate) c_out: usize,
    pub(crate) c_in: usize,
    pub(crate) kernel_size: usize,
    pub(crate) stride: usize,
}

pub(crate) struct GpuResBlock<B: Backend> {
    pub(crate) convs1: Vec<(GpuConv1d<B>, usize)>,
    pub(crate) convs2: Vec<GpuConv1d<B>>,
    pub(crate) alphas1: Vec<B::Buffer>,
    pub(crate) alphas2: Vec<B::Buffer>,
}

pub(crate) fn load_conv1d_raw_any(
    store: &WeightStore,
    prefixes: &[&str],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    for &prefix in prefixes {
        for suffix in ["", ".conv"] {
            let wk = format!("{prefix}{suffix}.weight");
            let bk = format!("{prefix}{suffix}.bias");
            if store.contains(&wk) {
                let weight = store.get_conv1d_oik(&wk, c_out, c_in, k)?;
                let bias = if store.contains(&bk) {
                    get_1d(store, &bk, c_out)?
                } else {
                    vec![0.0; c_out]
                };
                return Ok((weight, bias));
            }
        }
    }
    Err(CosyVoice3Error::weight(
        prefixes.join(" | "),
        format!("missing Conv1d [{c_out}, {c_in}, {k}]"),
    ))
}

pub(crate) fn load_gpu_conv1d_any<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefixes: &[&str],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<GpuConv1d<B>> {
    let (weight, bias) = load_conv1d_raw_any(store, prefixes, c_out, c_in, k)?;
    GpuConv1d::upload(gpu, &weight, &bias, c_out, c_in, k, 1)
}

pub(crate) fn load_gpu_strided_conv1d<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
    stride: usize,
) -> Result<GpuStridedConv1d<B>> {
    let (weight, bias) = load_conv1d_raw_any(store, &[prefix], c_out, c_in, k)?;
    Ok(GpuStridedConv1d {
        weight_f32: gpu.upload_f32(&weight)?,
        bias_f32: gpu.upload_f32(&bias)?,
        c_out,
        c_in,
        kernel_size: k,
        stride,
    })
}

pub(crate) fn load_gpu_conv1d<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<GpuConv1d<B>> {
    load_gpu_conv1d_any(gpu, store, &[prefix], c_out, c_in, k)
}

pub(crate) fn load_gpu_resblock<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    ch: usize,
    k: usize,
    dilations: &[usize],
) -> Result<GpuResBlock<B>> {
    let mut convs1 = Vec::with_capacity(dilations.len());
    let mut convs2 = Vec::with_capacity(dilations.len());
    let mut alphas1 = Vec::with_capacity(dilations.len());
    let mut alphas2 = Vec::with_capacity(dilations.len());
    for (i, &dil) in dilations.iter().enumerate() {
        convs1.push((
            load_gpu_conv1d(gpu, store, &format!("{prefix}.convs1.{i}"), ch, ch, k)?,
            dil,
        ));
        convs2.push(load_gpu_conv1d(
            gpu,
            store,
            &format!("{prefix}.convs2.{i}"),
            ch,
            ch,
            k,
        )?);
        alphas1.push(gpu.upload_f32(&load_snake_alpha(
            store,
            &format!("{prefix}.activations1.{i}.alpha"),
            ch,
        )?)?);
        alphas2.push(gpu.upload_f32(&load_snake_alpha(
            store,
            &format!("{prefix}.activations2.{i}.alpha"),
            ch,
        )?)?);
    }
    Ok(GpuResBlock {
        convs1,
        convs2,
        alphas1,
        alphas2,
    })
}

fn load_snake_alpha(store: &WeightStore, key: &str, ch: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.data.len() != ch {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected {ch} snake alpha params, got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

pub(crate) fn get_1d(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [len] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{len}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

pub(crate) fn get_2d(store: &WeightStore, key: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [rows, cols] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{rows}, {cols}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}
