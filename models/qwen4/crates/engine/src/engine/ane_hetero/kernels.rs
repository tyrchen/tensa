//! Metal utility shaders and dedicated super-batch scratch buffers for the Direct `IOSurface`
//! zero-copy heterogeneous prefill engine.

use tensa_metal::{CommandBatch, ComputePipeline, MetalBuffer, MetalContext};
use tensa_qwen4_backend::{Backend, DeviceBuffer, KernelEncoder, Placement};

use super::{D, SUPER_MOE_S};
use crate::engine::{EngineError, Result, TextConfig};

const HETERO_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct LayoutParams {
    uint s;
    uint c;
    uint s_stride;
    uint s_off;
};

kernel void bf16_to_f16_t(const device bfloat *src [[buffer(0)]],
                          device half *dst [[buffer(1)]],
                          constant LayoutParams &p [[buffer(2)]],
                          uint2 tile [[threadgroup_position_in_grid]],
                          uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup half tmp[16][17];
    uint s_idx = tile.y * 16u + t.y;
    uint c_idx = tile.x * 16u + t.x;
    tmp[t.y][t.x] = (s_idx < p.s && c_idx < p.c) ? half(float(src[s_idx * p.c + c_idx])) : half(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_c = tile.x * 16u + t.y;
    uint out_s = tile.y * 16u + t.x;
    if (out_c < p.c && out_s < p.s) {
        dst[out_c * p.s_stride + (p.s_off + out_s)] = tmp[t.x][t.y];
    }
}

kernel void f16_t_to_bf16(const device half *src [[buffer(0)]],
                          device bfloat *dst [[buffer(1)]],
                          constant LayoutParams &p [[buffer(2)]],
                          uint2 tile [[threadgroup_position_in_grid]],
                          uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup half tmp[16][17];
    uint c_idx = tile.y * 16u + t.y;
    uint s_idx = tile.x * 16u + t.x;
    tmp[t.y][t.x] = (c_idx < p.c && s_idx < p.s) ? src[c_idx * p.s_stride + (p.s_off + s_idx)] : half(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_s = tile.x * 16u + t.y;
    uint out_c = tile.y * 16u + t.x;
    if (out_s < p.s && out_c < p.c) {
        dst[out_s * p.c + out_c] = bfloat(float(tmp[t.x][t.y]));
    }
}

// Fused Top-8 routed join + shared expert add + HC residual inject directly into ANE FP16
// [HD, s_len] layout (`block_out` round-trip and intermediate chip-wide barrier eliminated!).
kernel void f16_t_join_top8_hc_inject(const device half *h2 [[buffer(0)]],
                                      const device half *inj [[buffer(1)]],
                                      const device half *shared_out [[buffer(2)]],
                                      const device bfloat *slots [[buffer(3)]],
                                      device half *h_dst [[buffer(4)]],
                                      constant uint &s_len [[buffer(5)]],
                                      uint2 tile [[threadgroup_position_in_grid]],
                                      uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup float blk[16][17];
    uint row = tile.y * 16u + t.y;
    uint col = tile.x * 16u + t.x;
    float acc = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        acc += float(slots[(row * 8u + k) * 2048u + col]);
    }
    blk[t.y][t.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_d = tile.x * 16u + t.y;
    uint out_s = tile.y * 16u + t.x;
    float bval = blk[t.x][t.y] + float(shared_out[out_d * s_len + out_s]);
    for (uint hc = 0u; hc < 4u; ++hc) {
        float g = float(inj[hc * s_len + out_s]);
        uint idx = (hc * 2048u + out_d) * s_len + out_s;
        h_dst[idx] = half(float(h2[idx]) + bval * g);
    }
}

// Vectorized 16-byte GPU copy (`uint4`) for page-aligned FP16 [C, S] surfaces (`8-16 MiB`).
kernel void copy_u32x4(const device uint4 *src [[buffer(0)]],
                       device uint4 *dst [[buffer(1)]],
                       constant uint &n_vec4 [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid < n_vec4) {
        dst[gid] = src[gid];
    }
}

// Vectorized 16-byte GPU zero-fill (`uint4`) used during startup page-in to fault demand-zero
// zero-copy surfaces and scratch buffers into physical unified memory at 400 GB/s (~1.5 ms).
kernel void zero_u32x4(device uint4 *dst [[buffer(0)]],
                       constant uint &n_vec4 [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid < n_vec4) {
        dst[gid] = uint4(0u);
    }
}

// Startup GPU MMU page-in: touches 1 uint per 16 KiB Apple Silicon VM page across all 40 layers'
// resident weight buffers (`~5 MiB` total reads for `21 GiB` of weights) so the GPU page tables
// are wired upfront instead of stalling request #1.
kernel void page_in_u32(const device uint *src [[buffer(0)]],
                        device uint *sink [[buffer(1)]],
                        constant uint &n_pages [[buffer(2)]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint gid [[thread_position_in_grid]]) {
    uint v = (gid < n_pages) ? src[size_t(gid) * 4096ul] : 0u;
    uint s = simd_sum(v);
    if (lane == 0u && s == 0xDEADCAFEu) {
        sink[0] = s;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct LayoutParams {
    s: u32,
    c: u32,
    s_stride: u32,
    s_off: u32,
}

pub(super) struct HeteroPipelines {
    pack: ComputePipeline,
    unpack: ComputePipeline,
    join_hc_inject_f16: ComputePipeline,
    copy_u32x4: ComputePipeline,
    zero_u32x4: ComputePipeline,
    page_in_u32: ComputePipeline,
}

impl std::fmt::Debug for HeteroPipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeteroPipelines").finish_non_exhaustive()
    }
}

impl HeteroPipelines {
    pub(super) fn compile(ctx: &MetalContext) -> Result<Self> {
        let lib = ctx.compile_source("ane_hetero_zc", HETERO_MSL)?;
        Ok(Self {
            pack: lib.pipeline("bf16_to_f16_t")?,
            unpack: lib.pipeline("f16_t_to_bf16")?,
            join_hc_inject_f16: lib.pipeline("f16_t_join_top8_hc_inject")?,
            copy_u32x4: lib.pipeline("copy_u32x4")?,
            zero_u32x4: lib.pipeline("zero_u32x4")?,
            page_in_u32: lib.pipeline("page_in_u32")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_pack_slice(
        &self,
        batch: &mut CommandBatch,
        src: tensa_metal::BufferView<'_>,
        dst: tensa_metal::BufferView<'_>,
        s: usize,
        c: usize,
        s_stride: usize,
        s_off: usize,
    ) -> Result<()> {
        let p = LayoutParams {
            s: u32::try_from(s).unwrap_or(0),
            c: u32::try_from(c).unwrap_or(0),
            s_stride: u32::try_from(s_stride).unwrap_or(0),
            s_off: u32::try_from(s_off).unwrap_or(0),
        };
        batch.set_kernel(&self.pack)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &p)?;
        batch.dispatch_threadgroups((c.div_ceil(16), s.div_ceil(16), 1), (16, 16, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_unpack_slice(
        &self,
        batch: &mut CommandBatch,
        src: tensa_metal::BufferView<'_>,
        dst: tensa_metal::BufferView<'_>,
        s: usize,
        c: usize,
        s_stride: usize,
        s_off: usize,
    ) -> Result<()> {
        let p = LayoutParams {
            s: u32::try_from(s).unwrap_or(0),
            c: u32::try_from(c).unwrap_or(0),
            s_stride: u32::try_from(s_stride).unwrap_or(0),
            s_off: u32::try_from(s_off).unwrap_or(0),
        };
        batch.set_kernel(&self.unpack)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &p)?;
        batch.dispatch_threadgroups((s.div_ceil(16), c.div_ceil(16), 1), (16, 16, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_join_hc_inject(
        &self,
        batch: &mut CommandBatch,
        h2_zc: tensa_metal::BufferView<'_>,
        inj_zc: tensa_metal::BufferView<'_>,
        shared_zc: tensa_metal::BufferView<'_>,
        slots_v: tensa_metal::BufferView<'_>,
        h_dst: tensa_metal::BufferView<'_>,
        s_len: usize,
    ) -> Result<()> {
        let s_u32 = u32::try_from(s_len)
            .map_err(|_| EngineError::InvalidInput("join_hc_inject s_len overflow".to_owned()))?;
        batch.set_kernel(&self.join_hc_inject_f16)?;
        batch.set_buffer(0, h2_zc)?;
        batch.set_buffer(1, inj_zc)?;
        batch.set_buffer(2, shared_zc)?;
        batch.set_buffer(3, slots_v)?;
        batch.set_buffer(4, h_dst)?;
        batch.set_bytes(5, &s_u32)?;
        batch.dispatch_threadgroups((D / 16, s_len / 16, 1), (16, 16, 1))?;
        Ok(())
    }

    pub(super) fn encode_copy_bytes(
        &self,
        batch: &mut CommandBatch,
        src: tensa_metal::BufferView<'_>,
        dst: tensa_metal::BufferView<'_>,
        bytes: usize,
    ) -> Result<()> {
        let n_vec4 = u32::try_from(bytes / 16)
            .map_err(|_| EngineError::InvalidInput("copy_u32x4 size overflow".to_owned()))?;
        batch.set_kernel(&self.copy_u32x4)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &n_vec4)?;
        batch.dispatch_threads((n_vec4 as usize, 1, 1), (256, 1, 1))?;
        Ok(())
    }

    pub(super) fn encode_zero_bytes(
        &self,
        batch: &mut CommandBatch,
        dst: tensa_metal::BufferView<'_>,
        bytes: usize,
    ) -> Result<()> {
        let n_vec4 = u32::try_from(bytes / 16)
            .map_err(|_| EngineError::InvalidInput("zero_u32x4 size overflow".to_owned()))?;
        if n_vec4 == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.zero_u32x4)?;
        batch.set_buffer(0, dst)?;
        batch.set_bytes(1, &n_vec4)?;
        batch.dispatch_threads((n_vec4 as usize, 1, 1), (256, 1, 1))?;
        Ok(())
    }

    pub(super) fn encode_page_in_buf(
        &self,
        batch: &mut CommandBatch,
        buf: &MetalBuffer,
        sink: tensa_metal::BufferView<'_>,
    ) -> Result<()> {
        let bytes = buf.len_bytes();
        if bytes < 4 {
            return Ok(());
        }
        // 16 KiB page stride (4096 u32s); round down to last full u32-aligned page start.
        let n_pages = u32::try_from(((bytes - 4) / 16_384) + 1)
            .map_err(|_| EngineError::InvalidInput("page_in_u32 page count overflow".to_owned()))?;
        batch.set_kernel(&self.page_in_u32)?;
        batch.set_buffer(0, buf.view())?;
        batch.set_buffer(1, sink)?;
        batch.set_bytes(2, &n_pages)?;
        batch.dispatch_threads((n_pages as usize, 1, 1), (256, 1, 1))?;
        Ok(())
    }
}

/// Dedicated reusable GPU scratch (`~45 MiB`) for `S_moe = 1,024` Routed MoE, completely disjoint
/// from `Scratch::arena` so `MOE_1024(t)` and `CORE(t+2)` never alias.
pub(super) struct Moe1024Scratch {
    pub(super) mixed: MetalBuffer,
    pub(super) logits: MetalBuffer,
    pub(super) top_idx: MetalBuffer,
    pub(super) top_w: MetalBuffer,
    pub(super) offsets: MetalBuffer,
    pub(super) sorted_slots: MetalBuffer,
    pub(super) inter: MetalBuffer,
    pub(super) expert_out: MetalBuffer,
}

impl Moe1024Scratch {
    pub(super) fn alloc(ctx: &MetalContext, tc: &TextConfig) -> Result<Self> {
        let e = tc.num_experts as usize;
        let k = tc.num_experts_per_tok as usize;
        let i = tc.moe_intermediate_size as usize;
        let d = tc.hidden_size as usize;
        Ok(Self {
            mixed: ctx.alloc_buffer(SUPER_MOE_S * d * 2, Placement::DeviceUntracked)?,
            logits: ctx.alloc_buffer(SUPER_MOE_S * e * 4, Placement::DeviceUntracked)?,
            top_idx: ctx.alloc_buffer(SUPER_MOE_S * k * 4, Placement::DeviceUntracked)?,
            top_w: ctx.alloc_buffer(SUPER_MOE_S * k * 4, Placement::DeviceUntracked)?,
            offsets: ctx.alloc_buffer((e * 2 + 2) * 4, Placement::DeviceUntracked)?,
            sorted_slots: ctx.alloc_buffer(SUPER_MOE_S * k * 4, Placement::DeviceUntracked)?,
            inter: ctx.alloc_buffer(SUPER_MOE_S * k * i * 2, Placement::DeviceUntracked)?,
            expert_out: ctx.alloc_buffer(SUPER_MOE_S * k * d * 2, Placement::DeviceUntracked)?,
        })
    }
}
