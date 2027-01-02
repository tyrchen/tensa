//! Shared macOS Metal runtime context, buffer I/O, Split-KV scratch, and MoE dispatch helpers.

#![forbid(unsafe_code)]

use std::{path::Path, sync::OnceLock};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tensa_unlimited_svg::{
    core::Precision,
    metal_runtime::{
        BufferView, CommandBatch, CommandList, DeviceBuffer, MetalBuffer, MetalContext,
        StorageMode, WeightMatrix, ops,
    },
};

use super::{TestRes, TestResult};

pub fn ctx() -> &'static MetalContext {
    static CTX: OnceLock<MetalContext> = OnceLock::new();
    CTX.get_or_init(|| MetalContext::new().expect("MetalContext::new"))
}

pub fn read_bf16_raw(buf: &MetalBuffer, len: usize) -> TestRes<Vec<bf16>> {
    let mut out = vec![bf16::ZERO; len];
    buf.read_into(&mut out)?;
    Ok(out)
}

pub fn read_bf16(buf: &MetalBuffer, len: usize) -> TestRes<Vec<f32>> {
    Ok(read_bf16_raw(buf, len)?
        .into_iter()
        .map(bf16::to_f32)
        .collect())
}

pub fn alloc_s(c: &MetalContext, bytes: usize) -> TestRes<MetalBuffer> {
    Ok(c.alloc_buffer(bytes, StorageMode::Shared)?)
}

pub fn alloc_p(c: &MetalContext, bytes: usize) -> TestRes<MetalBuffer> {
    Ok(c.alloc_buffer(bytes, StorageMode::Private)?)
}

pub fn run_batch<F: FnOnce(&mut CommandBatch) -> TestResult>(c: &MetalContext, f: F) -> TestResult {
    let mut batch = c.begin_batch()?;
    f(&mut batch)?;
    batch.commit_and_wait()?;
    Ok(())
}

pub fn write_st(path: &Path, entries: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) -> TestResult {
    let views: Vec<_> = entries
        .iter()
        .map(|(k, dt, s, b)| Ok((*k, TensorView::new(*dt, s.clone(), b)?)))
        .collect::<Result<_, safetensors::SafeTensorError>>()?;
    safetensors::serialize_to_file(views, None, path)?;
    Ok(())
}

pub fn run_topp_plain(
    c: &MetalContext,
    logits: &[bf16],
    temp: f32,
    top_p: f32,
    u: f32,
) -> TestRes<u32> {
    let lb = c.buffer_from_slice(logits)?;
    let bv = alloc_p(c, 256 * 4)?;
    let bi = alloc_p(c, 256 * 4)?;
    let out = alloc_s(c, 4)?;
    run_batch(c, |b| {
        ops::sample_top_p_bf16(
            c,
            b,
            lb.view(),
            bv.view(),
            bi.view(),
            out.view(),
            logits.len(),
            temp,
            top_p,
            u,
        )?;
        Ok(())
    })?;
    Ok(out.read_scalar::<u32>(0)?)
}

#[derive(Clone, Copy)]
pub struct AttnCfg {
    pub nh: usize,
    pub hd: usize,
    pub theta: f32,
}

impl AttnCfg {
    pub const fn new(nh: usize, hd: usize, theta: f32) -> Self {
        Self { nh, hd, theta }
    }
    pub const fn dim(self) -> usize {
        self.nh * self.hd
    }
    pub fn rope_qkv(
        self,
        c: &MetalContext,
        b: &mut CommandBatch,
        v: [BufferView<'_>; 4],
        s: usize,
        pos: usize,
    ) -> TestResult {
        ops::rope_and_kv_write_qkv(
            c, b, v[0], v[1], v[2], v[3], s, pos, self.nh, self.hd, self.theta,
        )?;
        Ok(())
    }
    pub fn rope_devpos(
        self,
        c: &MetalContext,
        b: &mut CommandBatch,
        v: [BufferView<'_>; 5],
        s: usize,
    ) -> TestResult {
        ops::rope_and_kv_write_qkv_devpos(
            c, b, v[0], v[1], v[2], v[3], v[4], s, self.nh, self.hd, self.theta,
        )?;
        Ok(())
    }
    pub fn rope_sep(
        self,
        c: &MetalContext,
        b: &mut CommandBatch,
        v: [BufferView<'_>; 5],
        s: usize,
        pos: usize,
    ) -> TestResult {
        ops::rope_and_kv_write(
            c, b, v[0], v[1], v[2], v[3], v[4], s, pos, self.nh, self.hd, self.theta,
        )?;
        Ok(())
    }
    pub fn causal(
        self,
        c: &MetalContext,
        b: &mut CommandBatch,
        v: [BufferView<'_>; 4],
        s: usize,
        pos: usize,
    ) -> TestResult {
        ops::causal_flash_attn(c, b, v[0], v[1], v[2], v[3], s, pos, self.nh, self.hd)?;
        Ok(())
    }
}

pub struct SplitKvScratch {
    pub cfg: AttnCfg,
    pub num_splits: usize,
    pub po: MetalBuffer,
    pub pm: MetalBuffer,
    pub pl: MetalBuffer,
}

impl SplitKvScratch {
    pub fn alloc(
        c: &MetalContext,
        cfg: AttnCfg,
        splits: usize,
        mode: StorageMode,
    ) -> TestRes<Self> {
        Ok(Self {
            cfg,
            num_splits: splits,
            po: c.alloc_buffer(cfg.nh * splits * cfg.hd * 4, mode)?,
            pm: c.alloc_buffer(cfg.nh * splits * 4, mode)?,
            pl: c.alloc_buffer(cfg.nh * splits * 4, mode)?,
        })
    }
    pub fn decode(
        &self,
        c: &MetalContext,
        b: &mut CommandBatch,
        v: [BufferView<'_>; 4],
        kv_len: usize,
    ) -> TestResult {
        ops::decode_flash_attn_split_kv(
            c,
            b,
            v[0],
            v[1],
            v[2],
            self.po.view(),
            self.pm.view(),
            self.pl.view(),
            v[3],
            kv_len,
            self.cfg.nh,
            self.cfg.hd,
            self.num_splits,
        )?;
        Ok(())
    }
    pub fn decode_devlen(
        &self,
        c: &MetalContext,
        b: &mut CommandBatch,
        v: [BufferView<'_>; 5],
    ) -> TestResult {
        ops::decode_flash_attn_split_kv_devlen(
            c,
            b,
            v[0],
            v[1],
            v[2],
            self.po.view(),
            self.pm.view(),
            self.pl.view(),
            v[3],
            v[4],
            self.cfg.nh,
            self.cfg.hd,
            self.num_splits,
        )?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct MoeCfg {
    pub s: usize,
    pub d: usize,
    pub inter: usize,
    pub e: usize,
    pub top_k: usize,
}

pub struct MoeWeights {
    pub gate: WeightMatrix,
    pub up: WeightMatrix,
    pub down: WeightMatrix,
}

impl MoeWeights {
    pub fn from_bf16(
        c: &MetalContext,
        cfg: MoeCfg,
        gw: &[bf16],
        uw: &[bf16],
        dw: &[bf16],
        prec: Precision,
    ) -> TestRes<Self> {
        Ok(Self {
            gate: WeightMatrix::from_bf16_buffer(
                c,
                c.buffer_from_slice(gw)?,
                cfg.e * cfg.inter,
                cfg.d,
                prec,
            )?,
            up: WeightMatrix::from_bf16_buffer(
                c,
                c.buffer_from_slice(uw)?,
                cfg.e * cfg.inter,
                cfg.d,
                prec,
            )?,
            down: WeightMatrix::from_bf16_buffer(
                c,
                c.buffer_from_slice(dw)?,
                cfg.e * cfg.d,
                cfg.inter,
                prec,
            )?,
        })
    }
}

impl MoeCfg {
    pub fn run_decode(
        self,
        c: &MetalContext,
        b: &mut CommandBatch,
        w: &MoeWeights,
        v: [BufferView<'_>; 7],
    ) -> TestResult {
        ops::moe_router_topk6(
            c, b, v[0], v[1], v[2], v[3], self.s, self.d, self.e, self.top_k,
        )?;
        ops::moe_gate_up_swiglu(
            c, b, v[0], &w.gate, &w.up, v[2], v[4], self.s, self.d, self.inter, self.e, self.top_k,
        )?;
        ops::moe_down_combine(
            c, b, v[4], &w.down, v[2], v[3], v[5], v[6], self.s, self.d, self.inter, self.e,
            self.top_k,
        )?;
        Ok(())
    }
    pub fn run_grouped(
        self,
        c: &MetalContext,
        b: &mut CommandBatch,
        w: &MoeWeights,
        io: [BufferView<'_>; 5],
        sc: [BufferView<'_>; 5],
    ) -> TestResult {
        ops::moe_grouped_prefill(
            c, b, io[0], &w.gate, &w.up, &w.down, io[1], io[2], io[3], io[4], sc[0], sc[1], sc[2],
            sc[3], sc[4], self.s, self.d, self.inter, self.e, self.top_k,
        )?;
        Ok(())
    }
}
