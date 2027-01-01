//! Safe, typed GPU kernel dispatch wrappers over [`CommandBatch`] (`clade:DES-401`).
//!
//! Higher-level crates (`crates/unlimited-svg`) invoke exclusively these typed helpers and keep
//! `#![forbid(unsafe_code)]`.

use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceView, KernelEncoder, QuantView};
use tensa_ops::SwiGluMoeParams;

use crate::metal_runtime::{
    buffer::BufferView,
    context::{DeviceContext, MetalContext},
    encoder::CommandBatch,
    error::Result,
    quant::{QUANT_GROUP_SIZE, WeightMatrix},
};

#[repr(C)]
#[derive(Clone, Copy)]
struct PatchEmbedParams {
    img_size: u32,
    patch_size: u32,
    grid_size: u32,
    out_chans: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParams {
    rows: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WindowParams {
    h: u32,
    w: u32,
    hp: u32,
    wp: u32,
    ws: u32,
    c: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SamAttnParams {
    b: u32,
    h: u32,
    w: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Conv2dParams {
    in_h: u32,
    in_w: u32,
    in_c: u32,
    out_h: u32,
    out_w: u32,
    out_c: u32,
    k: u32,
    stride: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClipEmbedParams {
    num_patches: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClipAttnParams {
    seq: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackVisParams {
    grid: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScatterVisParams {
    dst_offset: u32,
    num_vis: u32,
    dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeKvParams {
    s: u32,
    pos_offset: u32,
    num_heads: u32,
    head_dim: u32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CausalAttnParams {
    s: u32,
    pos_offset: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitKvParams {
    kv_len: u32,
    num_heads: u32,
    head_dim: u32,
    num_splits: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeParams {
    s: u32,
    d: u32,
    i: u32,
    e: u32,
    top_k: u32,
    g: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxParams {
    vocab_size: u32,
    num_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TopPParams {
    vocab_size: u32,
    num_blocks: u32,
    temperature: f32,
    top_p: f32,
    rand_u: f32,
}

/// Dispatches `Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])` for `BF16` weights.
/// Automatically selects `bf16_gemv` for `M <= 4` and Metal 4 NAX `bf16_gemm` for `M > 4`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn linear_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    w: BufferView<'_>,
    bias: Option<BufferView<'_>>,
    y: BufferView<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let allow_nax = ctx.shared_dense().supports_nax();
    ctx.shared_dense()
        .linear_bf16(batch, x, w, bias, y, m, k, n, allow_nax)?;
    Ok(())
}

/// Dispatches a bias-free linear projection supporting `BF16`, `Q8`, and `Q4` [`WeightMatrix`].
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn linear_weight(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    w: &WeightMatrix,
    y: BufferView<'_>,
    m: usize,
) -> Result<()> {
    match w {
        WeightMatrix::Bf16 { buf, rows, cols } => {
            linear_bf16(ctx, batch, x, buf.view(), None, y, m, *rows, *cols)
        }
        WeightMatrix::Affine {
            q_buf,
            scales,
            biases,
            bits,
            rows,
            cols,
        } => {
            ctx.shared_quant().linear_affine_quantized(
                batch,
                x,
                QuantView {
                    w_q: q_buf.view(),
                    scales: scales.view(),
                    biases: biases.view(),
                    out_dim: *rows as u32,
                    in_dim: *cols as u32,
                    bits: u32::from(*bits),
                    group_size: QUANT_GROUP_SIZE as u32,
                },
                y,
                m as u32,
            )?;
            Ok(())
        }
    }
}

/// SAM-ViT-B 16x16 patch embedding + pre-interpolated `pos_embed` addition.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn sam_patch_embed(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    img_chw: BufferView<'_>,
    weight: BufferView<'_>,
    bias: BufferView<'_>,
    pos_embed: BufferView<'_>,
    out_hwc: BufferView<'_>,
    img_size: usize,
    patch_size: usize,
    out_chans: usize,
) -> Result<()> {
    let grid = img_size / patch_size;
    let params = PatchEmbedParams {
        img_size: img_size as u32,
        patch_size: patch_size as u32,
        grid_size: grid as u32,
        out_chans: out_chans as u32,
    };
    let pipe = ctx.pipeline("sam_patch_embed_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, img_chw)?;
    batch.set_buffer(1, weight)?;
    batch.set_buffer(2, bias)?;
    batch.set_buffer(3, pos_embed)?;
    batch.set_buffer(4, out_hwc)?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threads((out_chans, grid, grid), (64, 1, 1))?;
    Ok(())
}

/// Per-row LayerNorm (`BF16`, FP32 stats) — handles both ViT tokens and NHWC `LayerNorm2d`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    weight: BufferView<'_>,
    bias: BufferView<'_>,
    out: BufferView<'_>,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let params = LayerNormParams {
        rows: rows as u32,
        dim: dim as u32,
        eps,
    };
    let pipe = ctx.pipeline("layernorm_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, weight)?;
    batch.set_buffer(2, bias)?;
    batch.set_buffer(3, out)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;
    Ok(())
}

/// Partitions `[H, W, C]` into zero-padded `[num_windows, ws, ws, C]`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn window_partition_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    windows: BufferView<'_>,
    h: usize,
    w: usize,
    hp: usize,
    wp: usize,
    ws: usize,
    c: usize,
) -> Result<()> {
    let params = WindowParams {
        h: h as u32,
        w: w as u32,
        hp: hp as u32,
        wp: wp as u32,
        ws: ws as u32,
        c: c as u32,
    };
    let pipe = ctx.pipeline("window_partition_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, windows)?;
    batch.set_bytes(2, &params)?;
    batch.dispatch_threads((c, wp, hp), (64, 1, 1))?;
    Ok(())
}

/// Unpartitions `[num_windows, ws, ws, C]` back into `[H, W, C]` removing padding.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn window_unpartition_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    windows: BufferView<'_>,
    out: BufferView<'_>,
    h: usize,
    w: usize,
    hp: usize,
    wp: usize,
    ws: usize,
    c: usize,
) -> Result<()> {
    let params = WindowParams {
        h: h as u32,
        w: w as u32,
        hp: hp as u32,
        wp: wp as u32,
        ws: ws as u32,
        c: c as u32,
    };
    let pipe = ctx.pipeline("window_unpartition_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, windows)?;
    batch.set_buffer(1, out)?;
    batch.set_bytes(2, &params)?;
    batch.dispatch_threads((c, w, h), (64, 1, 1))?;
    Ok(())
}

/// Zero-materialization SAM FlashAttention with decomposed `rel_pos_h` and `rel_pos_w`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn sam_flash_attn_relpos(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    qkv: BufferView<'_>,
    rel_pos_h: BufferView<'_>,
    rel_pos_w: BufferView<'_>,
    out: BufferView<'_>,
    b: usize,
    h: usize,
    w: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let params = SamAttnParams {
        b: b as u32,
        h: h as u32,
        w: w as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let pipe = ctx.pipeline("sam_flash_attn_relpos_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, qkv)?;
    batch.set_buffer(1, rel_pos_h)?;
    batch.set_buffer(2, rel_pos_w)?;
    batch.set_buffer(3, out)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups(((h * w).div_ceil(32), num_heads, b), (128, 1, 1))?;
    Ok(())
}

/// NHWC 2D `im2col` (`[in_h, in_w, in_c] -> [out_h * out_w, k * k * in_c]` `BF16`).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn im2col_2d_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    col: BufferView<'_>,
    in_h: usize,
    in_w: usize,
    in_c: usize,
    out_h: usize,
    out_w: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> Result<()> {
    let params = Conv2dParams {
        in_h: in_h as u32,
        in_w: in_w as u32,
        in_c: in_c as u32,
        out_h: out_h as u32,
        out_w: out_w as u32,
        out_c: 0,
        k: k as u32,
        stride: stride as u32,
        pad: pad as u32,
    };
    let pipe = ctx.pipeline("im2col_2d_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, col)?;
    batch.set_bytes(2, &params)?;
    let kk_c = k * k * in_c;
    let out_hw = out_h * out_w;
    batch.dispatch_threads(
        (kk_c, out_hw, 1),
        (64.min(kk_c.max(1)), 4.min(out_hw.max(1)), 1),
    )?;
    Ok(())
}

/// NHWC bias-free `Conv2d` (`BF16`) consuming PyTorch OIHW weights.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_nhwc_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    weight_oihw: BufferView<'_>,
    out: BufferView<'_>,
    in_h: usize,
    in_w: usize,
    in_c: usize,
    out_h: usize,
    out_w: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> Result<()> {
    let params = Conv2dParams {
        in_h: in_h as u32,
        in_w: in_w as u32,
        in_c: in_c as u32,
        out_h: out_h as u32,
        out_w: out_w as u32,
        out_c: out_c as u32,
        k: k as u32,
        stride: stride as u32,
        pad: pad as u32,
    };
    let pipe = ctx.pipeline("conv2d_nhwc_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, weight_oihw)?;
    batch.set_buffer(2, out)?;
    batch.set_bytes(3, &params)?;
    batch.dispatch_threads((out_c, out_w, out_h), (64, 1, 1))?;
    Ok(())
}

/// CLIP-L-14 embeddings prep (prepend CLS + add pre-interpolated 1025x1024 positional embedding).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn clip_embeddings_prep(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    sam_hwc: BufferView<'_>,
    cls_embed: BufferView<'_>,
    pos_embed: BufferView<'_>,
    out: BufferView<'_>,
    num_patches: usize,
    dim: usize,
) -> Result<()> {
    let params = ClipEmbedParams {
        num_patches: num_patches as u32,
        dim: dim as u32,
    };
    let pipe = ctx.pipeline("clip_embeddings_prep_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, sam_hwc)?;
    batch.set_buffer(1, cls_embed)?;
    batch.set_buffer(2, pos_embed)?;
    batch.set_buffer(3, out)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threads((dim, num_patches + 1, 1), (64, 1, 1))?;
    Ok(())
}

/// CLIP-L-14 bidirectional online-softmax FlashAttention.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn clip_flash_attn(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    qkv: BufferView<'_>,
    out: BufferView<'_>,
    seq: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let params = ClipAttnParams {
        seq: seq as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let pipe = ctx.pipeline("clip_flash_attn_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, qkv)?;
    batch.set_buffer(1, out)?;
    batch.set_bytes(2, &params)?;
    batch.dispatch_threadgroups((seq.div_ceil(32), num_heads, 1), (128, 1, 1))?;
    Ok(())
}

/// In-place exact GELU (`BF16`, used in SAM MLP).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn gelu_exact_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    n: usize,
) -> Result<()> {
    let pipe = ctx.pipeline("gelu_exact_bf16")?;
    let count = n as u32;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, x)?;
    batch.set_bytes(1, &count)?;
    batch.dispatch_threads((n, 1, 1), (256, 1, 1))?;
    Ok(())
}

/// In-place QuickGELU (`BF16`, used in CLIP MLP).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn quick_gelu_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    n: usize,
) -> Result<()> {
    let pipe = ctx.pipeline("quick_gelu_bf16")?;
    let count = n as u32;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, x)?;
    batch.set_bytes(1, &count)?;
    batch.dispatch_threads((n, 1, 1), (256, 1, 1))?;
    Ok(())
}

/// In-place residual add `dst += src` (`BF16`).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn residual_add_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    dst: BufferView<'_>,
    src: BufferView<'_>,
    n: usize,
) -> Result<()> {
    ctx.shared_dense()
        .add_scaled_bf16(batch, dst, src, DeviceContext::reborrow(dst), 1.0, n)?;
    Ok(())
}

/// Concatenates `clip_out[1..]` and `sam_hwc` into `[1024, 2048]`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn concat_clip_sam(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    clip_out: BufferView<'_>,
    sam_hwc: BufferView<'_>,
    out: BufferView<'_>,
    num_patches: usize,
) -> Result<()> {
    let pipe = ctx.pipeline("concat_clip_sam_bf16")?;
    let n = num_patches as u32;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, clip_out)?;
    batch.set_buffer(1, sam_hwc)?;
    batch.set_buffer(2, out)?;
    batch.set_bytes(3, &n)?;
    batch.dispatch_threads((2048, num_patches, 1), (64, 1, 1))?;
    Ok(())
}

/// Packs projected `[32, 32, 1280]` tokens + `image_newline` + `view_seperator` -> `[1057, 1280]`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn pack_vis_tokens(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    proj: BufferView<'_>,
    image_newline: BufferView<'_>,
    view_sep: BufferView<'_>,
    vis_tokens: BufferView<'_>,
    grid: usize,
    dim: usize,
) -> Result<()> {
    let params = PackVisParams {
        grid: grid as u32,
        dim: dim as u32,
    };
    let total = grid * (grid + 1) + 1;
    let pipe = ctx.pipeline("pack_vis_tokens_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, proj)?;
    batch.set_buffer(1, image_newline)?;
    batch.set_buffer(2, view_sep)?;
    batch.set_buffer(3, vis_tokens)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threads((dim, total, 1), (64, 1, 1))?;
    Ok(())
}

/// RMSNorm (`BF16`, FP32 accumulation).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    weight: BufferView<'_>,
    out: BufferView<'_>,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    ctx.shared_dense()
        .rmsnorm_bf16(batch, x, weight, out, rows, dim, eps)?;
    Ok(())
}

/// Fused Residual Add + RMSNorm (`hidden += delta; out = rmsnorm(hidden, weight)`).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    hidden: BufferView<'_>,
    delta: BufferView<'_>,
    weight: BufferView<'_>,
    out: BufferView<'_>,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    ctx.shared_dense().add_rmsnorm_bf16(
        batch,
        hidden,
        delta,
        weight,
        DeviceContext::reborrow(hidden),
        out,
        1.0,
        rows,
        dim,
        eps,
    )?;
    Ok(())
}

/// Token embedding table lookup (`u32[S]` -> `bf16[S, dim]`).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn embed_lookup(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    token_ids: BufferView<'_>,
    table: BufferView<'_>,
    out: BufferView<'_>,
    seq_len: usize,
    dim: usize,
) -> Result<()> {
    let vocab_size = if dim == 0 {
        0
    } else {
        table.len_bytes() / (dim * 2)
    };
    ctx.shared_dense()
        .embed_lookup_bf16(batch, token_ids, table, out, seq_len, dim, vocab_size, 1.0)?;
    Ok(())
}

/// Copies `[num_vis, dim]` visual tokens into `hidden[dst_offset..dst_offset + num_vis]`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn scatter_vis_tokens(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    vis_tokens: BufferView<'_>,
    hidden: BufferView<'_>,
    dst_offset: usize,
    num_vis: usize,
    dim: usize,
) -> Result<()> {
    let params = ScatterVisParams {
        dst_offset: dst_offset as u32,
        num_vis: num_vis as u32,
        dim: dim as u32,
    };
    let pipe = ctx.pipeline("scatter_vis_tokens_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, vis_tokens)?;
    batch.set_buffer(1, hidden)?;
    batch.set_bytes(2, &params)?;
    batch.dispatch_threads((dim, num_vis, 1), (64, 1, 1))?;
    Ok(())
}

/// Fused half-split RoPE + static KV cache write.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn rope_and_kv_write(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    q: BufferView<'_>,
    k: BufferView<'_>,
    v: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    s: usize,
    pos_offset: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) -> Result<()> {
    let params = RopeKvParams {
        s: s as u32,
        pos_offset: pos_offset as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        rope_theta,
    };
    let pipe = ctx.pipeline("rope_and_kv_write_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, q)?;
    batch.set_buffer(1, k)?;
    batch.set_buffer(2, v)?;
    batch.set_buffer(3, k_cache)?;
    batch.set_buffer(4, v_cache)?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threads((head_dim / 2, num_heads, s), (64, 1, 1))?;
    Ok(())
}

/// Fused QKV split + half-split RoPE + static KV cache write from fused `qkv[S, 3*D]`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn rope_and_kv_write_qkv(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    qkv: BufferView<'_>,
    q_out: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    s: usize,
    pos_offset: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) -> Result<()> {
    let params = RopeKvParams {
        s: s as u32,
        pos_offset: pos_offset as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        rope_theta,
    };
    let pipe = ctx.pipeline("rope_and_kv_write_qkv_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, qkv)?;
    batch.set_buffer(1, q_out)?;
    batch.set_buffer(2, k_cache)?;
    batch.set_buffer(3, v_cache)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threads((head_dim / 2, num_heads, s), (64, 1, 1))?;
    Ok(())
}

/// Graph-invariant fused QKV split + RoPE + KV write reading `pos_offset` from device buffer
/// `pos_dev[0]` (zero scalar param updates across decode steps).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn rope_and_kv_write_qkv_devpos(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    qkv: BufferView<'_>,
    q_out: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    pos_dev: BufferView<'_>,
    s: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) -> Result<()> {
    let params = RopeKvParams {
        s: s as u32,
        pos_offset: 0,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        rope_theta,
    };
    let pipe = ctx.pipeline("rope_and_kv_write_qkv_devpos_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, qkv)?;
    batch.set_buffer(1, q_out)?;
    batch.set_buffer(2, k_cache)?;
    batch.set_buffer(3, v_cache)?;
    batch.set_buffer(4, pos_dev)?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threads((head_dim / 2, num_heads, s), (64, 1, 1))?;
    Ok(())
}

/// Causal online-softmax FlashAttention for Prefill (`S > 1`) or short Decode.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn causal_flash_attn(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    q: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    out: BufferView<'_>,
    s: usize,
    pos_offset: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<()> {
    let params = CausalAttnParams {
        s: s as u32,
        pos_offset: pos_offset as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let pipe = ctx.pipeline("causal_flash_attn_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, q)?;
    batch.set_buffer(1, k_cache)?;
    batch.set_buffer(2, v_cache)?;
    batch.set_buffer(3, out)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((s, num_heads, 1), (32, 1, 1))?;
    Ok(())
}

/// Split-KV Flash-Decoding (`S == 1`, saturates all 20 Apple Silicon GPU cores on long contexts).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn decode_flash_attn_split_kv(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    q: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    partial_o: BufferView<'_>,
    partial_m: BufferView<'_>,
    partial_l: BufferView<'_>,
    out: BufferView<'_>,
    kv_len: usize,
    num_heads: usize,
    head_dim: usize,
    num_splits: usize,
) -> Result<()> {
    let params = SplitKvParams {
        kv_len: kv_len as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        num_splits: num_splits as u32,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let p1 = ctx.pipeline("decode_flash_attn_split_bf16")?;
    batch.set_kernel(&p1)?;
    batch.set_buffer(0, q)?;
    batch.set_buffer(1, k_cache)?;
    batch.set_buffer(2, v_cache)?;
    batch.set_buffer(3, partial_o)?;
    batch.set_buffer(4, partial_m)?;
    batch.set_buffer(5, partial_l)?;
    batch.set_bytes(6, &params)?;
    batch.dispatch_threadgroups((num_splits, num_heads, 1), (32, 1, 1))?;

    let p2 = ctx.pipeline("decode_flash_attn_reduce_bf16")?;
    batch.set_kernel(&p2)?;
    batch.set_buffer(0, partial_o)?;
    batch.set_buffer(1, partial_m)?;
    batch.set_buffer(2, partial_l)?;
    batch.set_buffer(3, out)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((1, num_heads, 1), (32, 1, 1))?;
    Ok(())
}

/// Graph-invariant Split-KV Flash-Decoding (`S == 1`) reading `kv_len` from device buffer
/// `kv_len_dev[0]` (zero scalar param updates across decode steps).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn decode_flash_attn_split_kv_devlen(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    q: BufferView<'_>,
    k_cache: BufferView<'_>,
    v_cache: BufferView<'_>,
    partial_o: BufferView<'_>,
    partial_m: BufferView<'_>,
    partial_l: BufferView<'_>,
    kv_len_dev: BufferView<'_>,
    out: BufferView<'_>,
    num_heads: usize,
    head_dim: usize,
    num_splits: usize,
) -> Result<()> {
    let params = SplitKvParams {
        kv_len: 0,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        num_splits: num_splits as u32,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let p1 = ctx.pipeline("decode_flash_attn_split_devlen_bf16")?;
    batch.set_kernel(&p1)?;
    batch.set_buffer(0, q)?;
    batch.set_buffer(1, k_cache)?;
    batch.set_buffer(2, v_cache)?;
    batch.set_buffer(3, partial_o)?;
    batch.set_buffer(4, partial_m)?;
    batch.set_buffer(5, partial_l)?;
    batch.set_buffer(6, kv_len_dev)?;
    batch.set_bytes(7, &params)?;
    batch.dispatch_threadgroups((num_splits, num_heads, 1), (32, 1, 1))?;

    let p2 = ctx.pipeline("decode_flash_attn_reduce_bf16")?;
    batch.set_kernel(&p2)?;
    batch.set_buffer(0, partial_o)?;
    batch.set_buffer(1, partial_m)?;
    batch.set_buffer(2, partial_l)?;
    batch.set_buffer(3, out)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((1, num_heads, 1), (32, 1, 1))?;
    Ok(())
}

/// Elementwise `SwiGLU`: `out = silu(gate) * up`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn swiglu_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    gate: BufferView<'_>,
    up: BufferView<'_>,
    out: BufferView<'_>,
    n: usize,
) -> Result<()> {
    ctx.shared_dense().swiglu_bf16(batch, gate, up, out, n)?;
    Ok(())
}

/// Fused split `SwiGLU`: `gate_up[rows, 2 * inter_dim] -> out[rows, inter_dim]`.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn swiglu_split_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    gate_up: BufferView<'_>,
    out: BufferView<'_>,
    rows: usize,
    inter_dim: usize,
) -> Result<()> {
    ctx.shared_dense()
        .swiglu_split_bf16(batch, gate_up, out, rows, inter_dim)?;
    Ok(())
}

/// Fused MoE router matvec + FP32 softmax + greedy Top-6 selection.
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn moe_router_topk6(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    gate_w: BufferView<'_>,
    topk_idx: BufferView<'_>,
    topk_w: BufferView<'_>,
    s: usize,
    d: usize,
    e: usize,
    top_k: usize,
) -> Result<()> {
    let params = MoeParams {
        s: s as u32,
        d: d as u32,
        i: 0,
        e: e as u32,
        top_k: top_k as u32,
        g: QUANT_GROUP_SIZE as u32,
    };
    let pipe = ctx.pipeline("moe_router_topk6_softmax_bf16")?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, gate_w)?;
    batch.set_buffer(2, topk_idx)?;
    batch.set_buffer(3, topk_w)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((s, 1, 1), (e, 1, 1))?;
    Ok(())
}

/// Fused MoE `gate_proj + up_proj + SwiGLU` across all `S * top_k` selected experts
/// (`BF16`/`Q8`/`Q4`).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_swiglu(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    gate_w: &WeightMatrix,
    up_w: &WeightMatrix,
    topk_idx: BufferView<'_>,
    inter: BufferView<'_>,
    s: usize,
    d: usize,
    inter_dim: usize,
    e: usize,
    top_k: usize,
) -> Result<()> {
    let params = MoeParams {
        s: s as u32,
        d: d as u32,
        i: inter_dim as u32,
        e: e as u32,
        top_k: top_k as u32,
        g: QUANT_GROUP_SIZE as u32,
    };
    let rows_div2 = inter_dim.div_ceil(2);
    let sk = s * top_k;
    match (gate_w, up_w) {
        (WeightMatrix::Bf16 { buf: gw, .. }, WeightMatrix::Bf16 { buf: uw, .. }) => {
            let sp = SwiGluMoeParams {
                num_tokens: s as u32,
                hidden_dim: d as u32,
                inter_dim: inter_dim as u32,
                num_experts: e as u32,
                top_k: top_k as u32,
                group_size: 0,
                add_shared: 0,
                pad0: 0,
            };
            batch.set_kernel(&ctx.shared_moe_decode().gate_up_bf16)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, topk_idx)?;
            batch.set_buffer(2, gw.view())?;
            batch.set_buffer(3, uw.view())?;
            batch.set_buffer(4, inter)?;
            batch.set_bytes(5, &sp)?;
            batch.dispatch_threadgroups((inter_dim.div_ceil(8), top_k, s), (32, 8, 1))?;
            Ok(())
        }
        (
            WeightMatrix::Affine {
                q_buf: gq,
                scales: gs,
                biases: gb,
                bits: 4,
                ..
            },
            WeightMatrix::Affine {
                q_buf: uq,
                scales: us,
                biases: ub,
                bits: 4,
                ..
            },
        ) => {
            let sp = SwiGluMoeParams {
                num_tokens: s as u32,
                hidden_dim: d as u32,
                inter_dim: inter_dim as u32,
                num_experts: e as u32,
                top_k: top_k as u32,
                group_size: QUANT_GROUP_SIZE as u32,
                add_shared: 0,
                pad0: 0,
            };
            batch.set_kernel(&ctx.shared_moe_decode().gate_up_q4)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, topk_idx)?;
            batch.set_buffer(2, gq.view())?;
            batch.set_buffer(3, gs.view())?;
            batch.set_buffer(4, gb.view())?;
            batch.set_buffer(5, uq.view())?;
            batch.set_buffer(6, us.view())?;
            batch.set_buffer(7, ub.view())?;
            batch.set_buffer(8, inter)?;
            batch.set_bytes(9, &sp)?;
            batch.dispatch_threadgroups((inter_dim.div_ceil(8), top_k, s), (32, 8, 1))?;
            Ok(())
        }
        (
            WeightMatrix::Affine {
                q_buf: gq,
                scales: gs,
                biases: gb,
                bits: 8,
                ..
            },
            WeightMatrix::Affine {
                q_buf: uq,
                scales: us,
                biases: ub,
                bits: 8,
                ..
            },
        ) => {
            let pipe = ctx.pipeline("moe_gate_up_swiglu_q8")?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, gq.view())?;
            batch.set_buffer(2, gs.view())?;
            batch.set_buffer(3, gb.view())?;
            batch.set_buffer(4, uq.view())?;
            batch.set_buffer(5, us.view())?;
            batch.set_buffer(6, ub.view())?;
            batch.set_buffer(7, topk_idx)?;
            batch.set_buffer(8, inter)?;
            batch.set_bytes(9, &params)?;
            batch.dispatch_threads((32, rows_div2, sk), (32, 4, 1))?;
            Ok(())
        }
        _ => Err(crate::metal_runtime::error::MetalError::InvalidArgs {
            kernel: "moe_gate_up_swiglu",
            reason: "gate_w and up_w must share the same precision".to_owned(),
        }),
    }
}

/// Fused MoE `down_proj + weighted combine + shared_out + residual add` (`BF16`/`Q8`/`Q4`).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_combine(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    inter: BufferView<'_>,
    down_w: &WeightMatrix,
    topk_idx: BufferView<'_>,
    topk_w: BufferView<'_>,
    shared_out: BufferView<'_>,
    hidden: BufferView<'_>,
    s: usize,
    d: usize,
    inter_dim: usize,
    e: usize,
    top_k: usize,
) -> Result<()> {
    let params = MoeParams {
        s: s as u32,
        d: d as u32,
        i: inter_dim as u32,
        e: e as u32,
        top_k: top_k as u32,
        g: QUANT_GROUP_SIZE as u32,
    };
    let rows_div4 = d.div_ceil(4);
    let sd = s * d;
    let out_bytes = sd * 2;
    let moe_shared = ctx.shared_moe_decode();
    match down_w {
        WeightMatrix::Bf16 { buf: dw, .. } => {
            if out_bytes > moe_shared.reduce_scratch.len_bytes() {
                return Err(crate::metal_runtime::error::MetalError::InvalidArgs {
                    kernel: "moe_down_combine",
                    reason: format!(
                        "moe_down_combine output {out_bytes}B exceeds {}B pre-allocated scratch",
                        moe_shared.reduce_scratch.len_bytes()
                    ),
                });
            }
            let scratch = moe_shared.reduce_scratch.slice(0, out_bytes)?;
            let sp = SwiGluMoeParams {
                num_tokens: s as u32,
                hidden_dim: d as u32,
                inter_dim: inter_dim as u32,
                num_experts: e as u32,
                top_k: top_k as u32,
                group_size: 0,
                add_shared: 1,
                pad0: 0,
            };
            batch.set_kernel(&moe_shared.down_reduce_bf16)?;
            batch.set_buffer(0, inter)?;
            batch.set_buffer(1, topk_idx)?;
            batch.set_buffer(2, topk_w)?;
            batch.set_buffer(3, dw.view())?;
            batch.set_buffer(4, shared_out)?;
            batch.set_buffer(5, DeviceContext::reborrow(scratch))?;
            batch.set_bytes(6, &sp)?;
            batch.dispatch_threadgroups((d.div_ceil(8), s, 1), (32, 8, 1))?;
            batch.barrier()?;
            ctx.shared_dense().add_scaled_bf16(
                batch,
                hidden,
                scratch,
                DeviceContext::reborrow(hidden),
                1.0,
                sd,
            )?;
            Ok(())
        }
        WeightMatrix::Affine {
            q_buf: dq,
            scales: ds,
            biases: db,
            bits: 4,
            ..
        } => {
            if out_bytes > moe_shared.reduce_scratch.len_bytes() {
                return Err(crate::metal_runtime::error::MetalError::InvalidArgs {
                    kernel: "moe_down_combine",
                    reason: format!(
                        "moe_down_combine output {out_bytes}B exceeds {}B pre-allocated scratch",
                        moe_shared.reduce_scratch.len_bytes()
                    ),
                });
            }
            let scratch = moe_shared.reduce_scratch.slice(0, out_bytes)?;
            let sp = SwiGluMoeParams {
                num_tokens: s as u32,
                hidden_dim: d as u32,
                inter_dim: inter_dim as u32,
                num_experts: e as u32,
                top_k: top_k as u32,
                group_size: QUANT_GROUP_SIZE as u32,
                add_shared: 1,
                pad0: 0,
            };
            batch.set_kernel(&moe_shared.down_reduce_q4)?;
            batch.set_buffer(0, inter)?;
            batch.set_buffer(1, topk_idx)?;
            batch.set_buffer(2, topk_w)?;
            batch.set_buffer(3, dq.view())?;
            batch.set_buffer(4, ds.view())?;
            batch.set_buffer(5, db.view())?;
            batch.set_buffer(6, shared_out)?;
            batch.set_buffer(7, DeviceContext::reborrow(scratch))?;
            batch.set_bytes(8, &sp)?;
            batch.dispatch_threadgroups((d.div_ceil(8), s, 1), (32, 8, 1))?;
            batch.barrier()?;
            ctx.shared_dense().add_scaled_bf16(
                batch,
                hidden,
                scratch,
                DeviceContext::reborrow(hidden),
                1.0,
                sd,
            )?;
            Ok(())
        }
        WeightMatrix::Affine {
            q_buf: dq,
            scales: ds,
            biases: db,
            bits: 8,
            ..
        } => {
            let pipe = ctx.pipeline("moe_down_combine_q8")?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, inter)?;
            batch.set_buffer(1, dq.view())?;
            batch.set_buffer(2, ds.view())?;
            batch.set_buffer(3, db.view())?;
            batch.set_buffer(4, topk_idx)?;
            batch.set_buffer(5, topk_w)?;
            batch.set_buffer(6, shared_out)?;
            batch.set_buffer(7, hidden)?;
            batch.set_bytes(8, &params)?;
            batch.dispatch_threads((32, rows_div4, s), (32, 4, 1))?;
            Ok(())
        }
        WeightMatrix::Affine { bits, .. } => {
            Err(crate::metal_runtime::error::MetalError::InvalidArgs {
                kernel: "moe_down_combine",
                reason: format!("unsupported affine bit-width {bits}"),
            })
        }
    }
}

/// GPU Grouped-GEMM MoE prefill (`S > 4`): groups `S * top_k` routed tokens by expert on GPU,
/// runs 32x-weight-reuse tiled NAX/SM80-TC Gate+Up+SwiGLU and Down projections, and scatters the
/// weighted sum + `shared_out` into `hidden` (in-place residual).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_prefill(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    x: BufferView<'_>,
    gate_w: &WeightMatrix,
    up_w: &WeightMatrix,
    down_w: &WeightMatrix,
    topk_idx: BufferView<'_>,
    topk_w: BufferView<'_>,
    shared_out: BufferView<'_>,
    hidden: BufferView<'_>,
    expert_offsets: BufferView<'_>,
    sorted_tokens: BufferView<'_>,
    inv_map: BufferView<'_>,
    x_or_down_grouped: BufferView<'_>,
    inter_grouped: BufferView<'_>,
    s: usize,
    d: usize,
    inter_dim: usize,
    e: usize,
    top_k: usize,
) -> Result<()> {
    let params = MoeParams {
        s: s as u32,
        d: d as u32,
        i: inter_dim as u32,
        e: e as u32,
        top_k: top_k as u32,
        g: QUANT_GROUP_SIZE as u32,
    };

    // 1. Group tokens by expert (deterministic, zero atomics)
    let p_grp = ctx.pipeline("moe_group_tokens")?;
    batch.set_kernel(&p_grp)?;
    batch.set_buffer(0, topk_idx)?;
    batch.set_buffer(1, expert_offsets)?;
    batch.set_buffer(2, sorted_tokens)?;
    batch.set_buffer(3, inv_map)?;
    batch.set_bytes(4, &params)?;
    batch.dispatch_threadgroups((1, 1, 1), (e.max(64), 1, 1))?;

    // 2. Gather x[sorted_tokens] -> x_grouped[S * top_k, D]
    let p_gath = ctx.pipeline("moe_gather_bf16")?;
    batch.set_kernel(&p_gath)?;
    batch.set_buffer(0, x)?;
    batch.set_buffer(1, sorted_tokens)?;
    batch.set_buffer(2, x_or_down_grouped)?;
    batch.set_bytes(3, &params)?;
    batch.dispatch_threads((d, s * top_k, 1), (64.min(d.max(1)), 4, 1))?;

    // 3. Grouped Gate + Up + SwiGLU (32x weight reuse)
    let max_m_tiles = s.div_ceil(32);
    match (gate_w, up_w) {
        (WeightMatrix::Bf16 { buf: gw, .. }, WeightMatrix::Bf16 { buf: uw, .. }) => {
            let p_gu = ctx.pipeline("moe_grouped_gate_up_swiglu_bf16")?;
            batch.set_kernel(&p_gu)?;
            batch.set_buffer(0, x_or_down_grouped)?;
            batch.set_buffer(1, gw.view())?;
            batch.set_buffer(2, uw.view())?;
            batch.set_buffer(3, expert_offsets)?;
            batch.set_buffer(4, inter_grouped)?;
            batch.set_bytes(5, &params)?;
            batch.dispatch_threadgroups((inter_dim.div_ceil(32), max_m_tiles, e), (128, 1, 1))?;
        }
        (
            WeightMatrix::Affine {
                q_buf: gq,
                scales: gs,
                biases: gb,
                bits,
                ..
            },
            WeightMatrix::Affine {
                q_buf: uq,
                scales: us,
                biases: ub,
                ..
            },
        ) => {
            let kernel = if *bits == 8 {
                "moe_grouped_gate_up_swiglu_q8"
            } else {
                "moe_grouped_gate_up_swiglu_q4"
            };
            let p_gu = ctx.pipeline(kernel)?;
            batch.set_kernel(&p_gu)?;
            batch.set_buffer(0, x_or_down_grouped)?;
            batch.set_buffer(1, gq.view())?;
            batch.set_buffer(2, gs.view())?;
            batch.set_buffer(3, gb.view())?;
            batch.set_buffer(4, uq.view())?;
            batch.set_buffer(5, us.view())?;
            batch.set_buffer(6, ub.view())?;
            batch.set_buffer(7, expert_offsets)?;
            batch.set_buffer(8, inter_grouped)?;
            batch.set_bytes(9, &params)?;
            batch.dispatch_threadgroups((inter_dim.div_ceil(32), max_m_tiles, e), (128, 1, 1))?;
        }
        _ => {
            return Err(crate::metal_runtime::error::MetalError::InvalidArgs {
                kernel: "moe_grouped_gate_up_swiglu",
                reason: "gate_w and up_w must share the same precision".to_owned(),
            });
        }
    }

    // 4. Grouped Down projection (reuses x_or_down_grouped as down_grouped!)
    match down_w {
        WeightMatrix::Bf16 { buf: dw, .. } => {
            let p_dn = ctx.pipeline("moe_grouped_down_bf16")?;
            batch.set_kernel(&p_dn)?;
            batch.set_buffer(0, inter_grouped)?;
            batch.set_buffer(1, dw.view())?;
            batch.set_buffer(2, expert_offsets)?;
            batch.set_buffer(3, x_or_down_grouped)?;
            batch.set_bytes(4, &params)?;
            batch.dispatch_threadgroups((d.div_ceil(32), max_m_tiles, e), (128, 1, 1))?;
        }
        WeightMatrix::Affine {
            q_buf: dq,
            scales: ds,
            biases: db,
            bits,
            ..
        } => {
            let kernel = if *bits == 8 {
                "moe_grouped_down_q8"
            } else {
                "moe_grouped_down_q4"
            };
            let p_dn = ctx.pipeline(kernel)?;
            batch.set_kernel(&p_dn)?;
            batch.set_buffer(0, inter_grouped)?;
            batch.set_buffer(1, dq.view())?;
            batch.set_buffer(2, ds.view())?;
            batch.set_buffer(3, db.view())?;
            batch.set_buffer(4, expert_offsets)?;
            batch.set_buffer(5, x_or_down_grouped)?;
            batch.set_bytes(6, &params)?;
            batch.dispatch_threadgroups((d.div_ceil(32), max_m_tiles, e), (128, 1, 1))?;
        }
    }

    // 5. Scatter + weighted combine + shared_out + residual add
    let p_sc = ctx.pipeline("moe_scatter_combine_bf16")?;
    batch.set_kernel(&p_sc)?;
    batch.set_buffer(0, x_or_down_grouped)?;
    batch.set_buffer(1, inv_map)?;
    batch.set_buffer(2, topk_w)?;
    batch.set_buffer(3, shared_out)?;
    batch.set_buffer(4, hidden)?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threads((d, s, 1), (64.min(d.max(1)), 4.min(s.max(1)), 1))?;
    Ok(())
}

/// GPU two-pass argmax over `vocab_size` BF16 logits (writes single `u32` token ID to `out_token`).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn argmax_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    logits: BufferView<'_>,
    block_vals: BufferView<'_>,
    block_ids: BufferView<'_>,
    out_token: BufferView<'_>,
    vocab_size: usize,
) -> Result<()> {
    let num_blocks = 256usize;
    let params = ArgmaxParams {
        vocab_size: vocab_size as u32,
        num_blocks: num_blocks as u32,
    };
    let p1 = ctx.pipeline("argmax_pass1_bf16")?;
    batch.set_kernel(&p1)?;
    batch.set_buffer(0, logits)?;
    batch.set_buffer(1, block_vals)?;
    batch.set_buffer(2, block_ids)?;
    batch.set_bytes(3, &params)?;
    batch.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))?;

    let p2 = ctx.pipeline("argmax_pass2_f32")?;
    batch.set_kernel(&p2)?;
    batch.set_buffer(0, block_vals)?;
    batch.set_buffer(1, block_ids)?;
    batch.set_buffer(2, out_token)?;
    batch.set_bytes(3, &params)?;
    batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
    Ok(())
}

/// Converts BF16 logits to FP32 on GPU (used when stochastic `temperature > 0` sampling is active).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
pub fn logits_bf16_to_f32(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    src: BufferView<'_>,
    dst: BufferView<'_>,
    n: usize,
) -> Result<()> {
    ctx.shared_dense().bf16_to_f32(batch, src, dst, n)?;
    Ok(())
}

/// GPU two-pass Top-P nucleus sampler over `vocab_size` BF16 logits (writes 4-byte `u32` token ID).
///
/// # Errors
///
/// Propagates pipeline or encoder errors.
#[allow(clippy::too_many_arguments)]
pub fn sample_top_p_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch,
    logits: BufferView<'_>,
    block_vals: BufferView<'_>,
    block_ids: BufferView<'_>,
    out_token: BufferView<'_>,
    vocab_size: usize,
    temperature: f32,
    top_p: f32,
    rand_u: f32,
) -> Result<()> {
    let num_blocks = 256usize;
    let a_params = ArgmaxParams {
        vocab_size: vocab_size as u32,
        num_blocks: num_blocks as u32,
    };
    let p1 = ctx.pipeline("argmax_pass1_bf16")?;
    batch.set_kernel(&p1)?;
    batch.set_buffer(0, logits)?;
    batch.set_buffer(1, block_vals)?;
    batch.set_buffer(2, block_ids)?;
    batch.set_bytes(3, &a_params)?;
    batch.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))?;

    let t_params = TopPParams {
        vocab_size: vocab_size as u32,
        num_blocks: num_blocks as u32,
        temperature,
        top_p,
        rand_u,
    };
    let p2 = ctx.pipeline("topp_sample_bf16")?;
    batch.set_kernel(&p2)?;
    batch.set_buffer(0, logits)?;
    batch.set_buffer(1, block_vals)?;
    batch.set_buffer(2, block_ids)?;
    batch.set_buffer(3, out_token)?;
    batch.set_bytes(4, &t_params)?;
    batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
    Ok(())
}
