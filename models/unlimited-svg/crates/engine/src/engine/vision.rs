//! DeepEncoder native Apple Metal 4 implementation (`clade:DES-401`):
//! SAM-ViT-B (12 layers, window 14 / global [2,5,8,11], decomposed rel_pos)
//! -> neck + net_2 + net_3 -> CLIP-L-14 (24 layers, QuickGELU) -> Projector -> 1,057 visual tokens.

use crate::metal_runtime::{
    CommandList, DeviceBuffer, MetalBuffer, MetalContext, SafetensorsReader, ScratchArena,
    StorageMode, ops,
};

/// Reorders a PyTorch `OIHW` `[out_c, in_c, k, k]` BF16 Conv2d weight into `[out_c, k * k * in_c]`
/// (`OHWI` / `O(KK)I`) row-major layout so 2D convolutions execute through `im2col_2d_bf16` +
/// NAX/TC `linear_bf16`.
fn load_conv2d_okki_bf16(
    ctx: &MetalContext,
    reader: &SafetensorsReader,
    name: &str,
    out_c: usize,
    in_c: usize,
    k: usize,
) -> Result<MetalBuffer> {
    let (_, raw) = reader.read_raw_bytes(name)?;
    let kk = k * k;
    let src_u16: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let mut dst_u16 = vec![0u16; out_c * kk * in_c];
    for oc in 0..out_c {
        let src_oc = oc * in_c * kk;
        let dst_oc = oc * kk * in_c;
        for ic in 0..in_c {
            let src_ic = src_oc + ic * kk;
            for k_idx in 0..kk {
                dst_u16[dst_oc + k_idx * in_c + ic] = src_u16[src_ic + k_idx];
            }
        }
    }
    Ok(ctx.buffer_from_slice(&dst_u16)?)
}

use crate::engine::{
    bicubic::{f32_to_bf16_vec, interpolate_1d_linear, interpolate_2d_bicubic_hwc},
    error::Result,
};

const SAM_DEPTH: usize = 12;
const SAM_DIM: usize = 768;
const SAM_MLP_DIM: usize = 3072;
const SAM_HEADS: usize = 12;
const SAM_HEAD_DIM: usize = 64;
const SAM_WINDOW: usize = 14;
const SAM_GRID: usize = 128; // 2048 / 16
const SAM_PAD_GRID: usize = 140; // ceil(128 / 14) * 14
const SAM_GLOBAL_LAYERS: [usize; 4] = [2, 5, 8, 11];
const SAM_LN_EPS: f32 = 1e-6;

const CLIP_DEPTH: usize = 24;
const CLIP_DIM: usize = 1024;
const CLIP_MLP_DIM: usize = 4096;
const CLIP_HEADS: usize = 16;
const CLIP_HEAD_DIM: usize = 64;
const CLIP_PATCHES: usize = 1024; // 32 * 32
const CLIP_SEQ: usize = 1025; // CLS + 1024
const CLIP_LN_EPS: f32 = 1e-5;

const LLM_DIM: usize = 1280;

/// Number of visual tokens produced for a 2048x2048 input image (`32 * 33 + 1 = 1057`).
pub const NUM_VISUAL_TOKENS: usize = 1057;

#[derive(Debug)]
struct SamBlockWeights {
    is_global: bool,
    norm1_w: MetalBuffer,
    norm1_b: MetalBuffer,
    qkv_w: MetalBuffer,
    qkv_b: MetalBuffer,
    proj_w: MetalBuffer,
    proj_b: MetalBuffer,
    rel_pos_h: MetalBuffer,
    rel_pos_w: MetalBuffer,
    norm2_w: MetalBuffer,
    norm2_b: MetalBuffer,
    lin1_w: MetalBuffer,
    lin1_b: MetalBuffer,
    lin2_w: MetalBuffer,
    lin2_b: MetalBuffer,
}

#[derive(Debug)]
struct ClipBlockWeights {
    ln1_w: MetalBuffer,
    ln1_b: MetalBuffer,
    qkv_w: MetalBuffer,
    qkv_b: MetalBuffer,
    out_w: MetalBuffer,
    out_b: MetalBuffer,
    ln2_w: MetalBuffer,
    ln2_b: MetalBuffer,
    fc1_w: MetalBuffer,
    fc1_b: MetalBuffer,
    fc2_w: MetalBuffer,
    fc2_b: MetalBuffer,
}

/// All GPU-resident weights for DeepEncoder (kept in native `BF16`, ~802 MiB).
#[derive(Debug)]
pub struct DeepEncoder {
    // SAM-ViT-B
    patch_w: MetalBuffer,
    patch_b: MetalBuffer,
    sam_pos_embed: MetalBuffer, // pre-interpolated [128, 128, 768] BF16
    sam_blocks: Vec<SamBlockWeights>,
    neck0_w: MetalBuffer,
    neck1_w: MetalBuffer,
    neck1_b: MetalBuffer,
    neck2_w: MetalBuffer,
    neck3_w: MetalBuffer,
    neck3_b: MetalBuffer,
    net2_w: MetalBuffer,
    net3_w: MetalBuffer,

    // CLIP-L-14
    clip_cls: MetalBuffer,
    clip_pos_embed: MetalBuffer, // pre-interpolated [1025, 1024] BF16
    clip_pre_ln_w: MetalBuffer,
    clip_pre_ln_b: MetalBuffer,
    clip_blocks: Vec<ClipBlockWeights>,

    // Projector + layout tokens
    proj_w: MetalBuffer,
    proj_b: MetalBuffer,
    image_newline: MetalBuffer,
    view_seperator: MetalBuffer,
}

/// Outputs of the DeepEncoder pipeline (supports intermediate inspection for golden-parity tests).
#[derive(Debug)]
pub struct VisionStages {
    /// SAM output `[32, 32, 1024]` BF16 (NHWC).
    pub sam_hwc: MetalBuffer,
    /// CLIP output `[1025, 1024]` BF16.
    pub clip_out: MetalBuffer,
    /// Final visual tokens `[1057, 1280]` BF16 ready to scatter into the LLM prompt.
    pub vis_tokens: MetalBuffer,
}

impl DeepEncoder {
    /// Loads DeepEncoder weights from `reader` and precomputes fixed 2048x2048 positional
    /// embeddings on CPU once.
    ///
    /// # Errors
    ///
    /// Propagates weight loading or Metal allocation errors.
    pub fn load(ctx: &MetalContext, reader: &SafetensorsReader) -> Result<Self> {
        let (_, patch_w) =
            reader.load_bf16_buffer(ctx, "model.sam_model.patch_embed.proj.weight")?;
        let (_, patch_b) = reader.load_bf16_buffer(ctx, "model.sam_model.patch_embed.proj.bias")?;

        // Pre-interpolate SAM pos_embed [1, 64, 64, 768] -> [128, 128, 768] bicubic(antialias=True)
        let (_, sam_pos_f32) = reader.read_f32("model.sam_model.pos_embed")?;
        let sam_pos_interp =
            interpolate_2d_bicubic_hwc(&sam_pos_f32, 64, 64, SAM_GRID, SAM_GRID, SAM_DIM);
        let sam_pos_embed = ctx.buffer_from_slice(&f32_to_bf16_vec(&sam_pos_interp))?;

        let mut sam_blocks = Vec::with_capacity(SAM_DEPTH);
        for i in 0..SAM_DEPTH {
            let pfx = format!("model.sam_model.blocks.{i}");
            let is_global = SAM_GLOBAL_LAYERS.contains(&i);
            let (rel_pos_h, rel_pos_w) = if is_global {
                // Global block rel_pos [127, 64] -> linear interpolate to [255, 64]
                let (_, rh_f32) = reader.read_f32(&format!("{pfx}.attn.rel_pos_h"))?;
                let (_, rw_f32) = reader.read_f32(&format!("{pfx}.attn.rel_pos_w"))?;
                let rh = interpolate_1d_linear(&rh_f32, 127, 2 * SAM_GRID - 1, SAM_HEAD_DIM);
                let rw = interpolate_1d_linear(&rw_f32, 127, 2 * SAM_GRID - 1, SAM_HEAD_DIM);
                (
                    ctx.buffer_from_slice(&f32_to_bf16_vec(&rh))?,
                    ctx.buffer_from_slice(&f32_to_bf16_vec(&rw))?,
                )
            } else {
                // Window block rel_pos is already [27, 64] (2*14 - 1 = 27)
                (
                    reader
                        .load_bf16_buffer(ctx, &format!("{pfx}.attn.rel_pos_h"))?
                        .1,
                    reader
                        .load_bf16_buffer(ctx, &format!("{pfx}.attn.rel_pos_w"))?
                        .1,
                )
            };

            sam_blocks.push(SamBlockWeights {
                is_global,
                norm1_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.norm1.weight"))?
                    .1,
                norm1_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.norm1.bias"))?
                    .1,
                qkv_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.attn.qkv.weight"))?
                    .1,
                qkv_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.attn.qkv.bias"))?
                    .1,
                proj_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.attn.proj.weight"))?
                    .1,
                proj_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.attn.proj.bias"))?
                    .1,
                rel_pos_h,
                rel_pos_w,
                norm2_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.norm2.weight"))?
                    .1,
                norm2_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.norm2.bias"))?
                    .1,
                lin1_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.lin1.weight"))?
                    .1,
                lin1_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.lin1.bias"))?
                    .1,
                lin2_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.lin2.weight"))?
                    .1,
                lin2_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.lin2.bias"))?
                    .1,
            });
        }

        let neck0_w = reader
            .load_bf16_buffer(ctx, "model.sam_model.neck.0.weight")?
            .1;
        let neck1_w = reader
            .load_bf16_buffer(ctx, "model.sam_model.neck.1.weight")?
            .1;
        let neck1_b = reader
            .load_bf16_buffer(ctx, "model.sam_model.neck.1.bias")?
            .1;
        let neck2_w =
            load_conv2d_okki_bf16(ctx, reader, "model.sam_model.neck.2.weight", 256, 256, 3)?;
        let neck3_w = reader
            .load_bf16_buffer(ctx, "model.sam_model.neck.3.weight")?
            .1;
        let neck3_b = reader
            .load_bf16_buffer(ctx, "model.sam_model.neck.3.bias")?
            .1;
        let net2_w =
            load_conv2d_okki_bf16(ctx, reader, "model.sam_model.net_2.weight", 512, 256, 3)?;
        let net3_w =
            load_conv2d_okki_bf16(ctx, reader, "model.sam_model.net_3.weight", 1024, 512, 3)?;

        // CLIP-L-14
        let clip_cls = reader
            .load_bf16_buffer(ctx, "model.vision_model.embeddings.class_embedding")?
            .1;
        // Pre-interpolate CLIP position_embedding [257, 1024]: keep CLS [0], bicubic 16x16 -> 32x32
        let (_, clip_pos_raw) =
            reader.read_f32("model.vision_model.embeddings.position_embedding.weight")?;
        let mut clip_pos_full = Vec::with_capacity(CLIP_SEQ * CLIP_DIM);
        clip_pos_full.extend_from_slice(&clip_pos_raw[..CLIP_DIM]);
        let clip_grid =
            interpolate_2d_bicubic_hwc(&clip_pos_raw[CLIP_DIM..], 16, 16, 32, 32, CLIP_DIM);
        clip_pos_full.extend_from_slice(&clip_grid);
        let clip_pos_embed = ctx.buffer_from_slice(&f32_to_bf16_vec(&clip_pos_full))?;

        let clip_pre_ln_w = reader
            .load_bf16_buffer(ctx, "model.vision_model.pre_layrnorm.weight")?
            .1;
        let clip_pre_ln_b = reader
            .load_bf16_buffer(ctx, "model.vision_model.pre_layrnorm.bias")?
            .1;

        let mut clip_blocks = Vec::with_capacity(CLIP_DEPTH);
        for i in 0..CLIP_DEPTH {
            let pfx = format!("model.vision_model.transformer.layers.{i}");
            clip_blocks.push(ClipBlockWeights {
                ln1_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.layer_norm1.weight"))?
                    .1,
                ln1_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.layer_norm1.bias"))?
                    .1,
                qkv_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.qkv_proj.weight"))?
                    .1,
                qkv_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.qkv_proj.bias"))?
                    .1,
                out_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.out_proj.weight"))?
                    .1,
                out_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.self_attn.out_proj.bias"))?
                    .1,
                ln2_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.layer_norm2.weight"))?
                    .1,
                ln2_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.layer_norm2.bias"))?
                    .1,
                fc1_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.fc1.weight"))?
                    .1,
                fc1_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.fc1.bias"))?
                    .1,
                fc2_w: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.fc2.weight"))?
                    .1,
                fc2_b: reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.fc2.bias"))?
                    .1,
            });
        }

        let proj_w = reader
            .load_bf16_buffer(ctx, "model.projector.layers.weight")?
            .1;
        let proj_b = reader
            .load_bf16_buffer(ctx, "model.projector.layers.bias")?
            .1;
        let image_newline = reader.load_bf16_buffer(ctx, "model.image_newline")?.1;
        let view_seperator = reader.load_bf16_buffer(ctx, "model.view_seperator")?.1;

        Ok(Self {
            patch_w,
            patch_b,
            sam_pos_embed,
            sam_blocks,
            neck0_w,
            neck1_w,
            neck1_b,
            neck2_w,
            neck3_w,
            neck3_b,
            net2_w,
            net3_w,
            clip_cls,
            clip_pos_embed,
            clip_pre_ln_w,
            clip_pre_ln_b,
            clip_blocks,
            proj_w,
            proj_b,
            image_newline,
            view_seperator,
        })
    }

    /// Collects all weight buffer references for `MTLResidencySet` wiring.
    pub fn push_buffers<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.extend([
            &self.patch_w,
            &self.patch_b,
            &self.sam_pos_embed,
            &self.neck0_w,
            &self.neck1_w,
            &self.neck1_b,
            &self.neck2_w,
            &self.neck3_w,
            &self.neck3_b,
            &self.net2_w,
            &self.net3_w,
            &self.clip_cls,
            &self.clip_pos_embed,
            &self.clip_pre_ln_w,
            &self.clip_pre_ln_b,
            &self.proj_w,
            &self.proj_b,
            &self.image_newline,
            &self.view_seperator,
        ]);
        for b in &self.sam_blocks {
            out.extend([
                &b.norm1_w,
                &b.norm1_b,
                &b.qkv_w,
                &b.qkv_b,
                &b.proj_w,
                &b.proj_b,
                &b.rel_pos_h,
                &b.rel_pos_w,
                &b.norm2_w,
                &b.norm2_b,
                &b.lin1_w,
                &b.lin1_b,
                &b.lin2_w,
                &b.lin2_b,
            ]);
        }
        for b in &self.clip_blocks {
            out.extend([
                &b.ln1_w, &b.ln1_b, &b.qkv_w, &b.qkv_b, &b.out_w, &b.out_b, &b.ln2_w, &b.ln2_b,
                &b.fc1_w, &b.fc1_b, &b.fc2_w, &b.fc2_b,
            ]);
        }
    }

    /// Total GPU memory occupied by DeepEncoder weights in bytes.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        let mut bufs = Vec::with_capacity(480);
        self.push_buffers(&mut bufs);
        bufs.iter().map(|b| b.len_bytes()).sum()
    }

    /// Runs the full DeepEncoder pipeline on a normalized `[3, 2048, 2048]` `f32` tensor using
    /// preallocated scratch buffers (zero dynamic intermediate attention matrices).
    ///
    /// # Errors
    ///
    /// Propagates Metal execution or allocation errors.
    pub fn encode_stages(&self, ctx: &MetalContext, chw_f32: &[f32]) -> Result<VisionStages> {
        let mut arena = ctx.alloc_arena(240 * 1024 * 1024, StorageMode::Private)?;
        self.encode_stages_with_arena(ctx, chw_f32, &mut arena)
    }

    /// Runs the full DeepEncoder pipeline reusing a caller-owned `>= 240 MiB` [`ScratchArena`]
    /// to eliminate per-image arena allocation overhead.
    ///
    /// # Errors
    ///
    /// Propagates Metal execution or allocation errors.
    pub fn encode_stages_with_arena(
        &self,
        ctx: &MetalContext,
        chw_f32: &[f32],
        arena: &mut ScratchArena,
    ) -> Result<VisionStages> {
        let img_buf = ctx.buffer_from_slice(chw_f32)?;
        arena.reset();

        let sam_tokens = SAM_GRID * SAM_GRID; // 16384
        let win_tokens = SAM_PAD_GRID * SAM_PAD_GRID; // 19600 (100 windows x 196)

        let slot_x = arena.reserve(sam_tokens * SAM_DIM * 2)?;
        let slot_norm = arena.reserve(sam_tokens * SAM_DIM * 2)?;
        let phase_mark = arena.checkpoint();

        // Phase 1: SAM PatchEmbed + pos_embed
        {
            let mut batch = ctx.begin_batch()?;
            ops::sam_patch_embed(
                ctx,
                &mut batch,
                img_buf.view(),
                self.patch_w.view(),
                self.patch_b.view(),
                self.sam_pos_embed.view(),
                arena.view(slot_x)?,
                2048,
                16,
                SAM_DIM,
            )?;
            batch.commit_and_wait()?;
        }
        drop(img_buf);

        // Allocate overlaid SAM block scratch buffers
        let slot_win = arena.reserve(win_tokens * SAM_DIM * 2)?;
        let slot_qkv = arena.reserve(win_tokens * (3 * SAM_DIM) * 2)?;
        let slot_attn = arena.reserve(win_tokens * SAM_DIM * 2)?;

        // Phase 2: 12 SAM-ViT-B blocks batched in 2 command buffers (6 blocks each)
        for chunk in self.sam_blocks.chunks(6) {
            let mut batch = ctx.begin_unretained_batch()?;
            for blk in chunk {
                ops::layer_norm_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_x)?,
                    blk.norm1_w.view(),
                    blk.norm1_b.view(),
                    arena.view(slot_norm)?,
                    sam_tokens,
                    SAM_DIM,
                    SAM_LN_EPS,
                )?;

                if blk.is_global {
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        arena.view(slot_norm)?,
                        blk.qkv_w.view(),
                        Some(blk.qkv_b.view()),
                        arena.view(slot_qkv)?,
                        sam_tokens,
                        3 * SAM_DIM,
                        SAM_DIM,
                    )?;
                    ops::sam_flash_attn_relpos(
                        ctx,
                        &mut batch,
                        arena.view(slot_qkv)?,
                        blk.rel_pos_h.view(),
                        blk.rel_pos_w.view(),
                        arena.view(slot_attn)?,
                        1,
                        SAM_GRID,
                        SAM_GRID,
                        SAM_HEADS,
                        SAM_HEAD_DIM,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        arena.view(slot_attn)?,
                        blk.proj_w.view(),
                        Some(blk.proj_b.view()),
                        arena.view(slot_norm)?,
                        sam_tokens,
                        SAM_DIM,
                        SAM_DIM,
                    )?;
                } else {
                    ops::window_partition_bf16(
                        ctx,
                        &mut batch,
                        arena.view(slot_norm)?,
                        arena.view(slot_win)?,
                        SAM_GRID,
                        SAM_GRID,
                        SAM_PAD_GRID,
                        SAM_PAD_GRID,
                        SAM_WINDOW,
                        SAM_DIM,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        arena.view(slot_win)?,
                        blk.qkv_w.view(),
                        Some(blk.qkv_b.view()),
                        arena.view(slot_qkv)?,
                        win_tokens,
                        3 * SAM_DIM,
                        SAM_DIM,
                    )?;
                    let num_windows = (SAM_PAD_GRID / SAM_WINDOW) * (SAM_PAD_GRID / SAM_WINDOW); // 100
                    ops::sam_flash_attn_relpos(
                        ctx,
                        &mut batch,
                        arena.view(slot_qkv)?,
                        blk.rel_pos_h.view(),
                        blk.rel_pos_w.view(),
                        arena.view(slot_attn)?,
                        num_windows,
                        SAM_WINDOW,
                        SAM_WINDOW,
                        SAM_HEADS,
                        SAM_HEAD_DIM,
                    )?;
                    ops::linear_bf16(
                        ctx,
                        &mut batch,
                        arena.view(slot_attn)?,
                        blk.proj_w.view(),
                        Some(blk.proj_b.view()),
                        arena.view(slot_win)?,
                        win_tokens,
                        SAM_DIM,
                        SAM_DIM,
                    )?;
                    ops::window_unpartition_bf16(
                        ctx,
                        &mut batch,
                        arena.view(slot_win)?,
                        arena.view(slot_norm)?,
                        SAM_GRID,
                        SAM_GRID,
                        SAM_PAD_GRID,
                        SAM_PAD_GRID,
                        SAM_WINDOW,
                        SAM_DIM,
                    )?;
                }

                // Residual 1: x += attn_proj
                ops::residual_add_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_x)?,
                    arena.view(slot_norm)?,
                    sam_tokens * SAM_DIM,
                )?;

                // MLP: norm2 -> lin1 (768->3072) -> GELU -> lin2 (3072->768) -> residual
                let mlp_mid_view = arena
                    .buffer()
                    .slice(slot_win.offset, sam_tokens * SAM_MLP_DIM * 2)?;

                ops::layer_norm_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_x)?,
                    blk.norm2_w.view(),
                    blk.norm2_b.view(),
                    arena.view(slot_norm)?,
                    sam_tokens,
                    SAM_DIM,
                    SAM_LN_EPS,
                )?;
                ops::linear_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_norm)?,
                    blk.lin1_w.view(),
                    Some(blk.lin1_b.view()),
                    mlp_mid_view,
                    sam_tokens,
                    SAM_MLP_DIM,
                    SAM_DIM,
                )?;
                ops::gelu_exact_bf16(ctx, &mut batch, mlp_mid_view, sam_tokens * SAM_MLP_DIM)?;
                ops::linear_bf16(
                    ctx,
                    &mut batch,
                    mlp_mid_view,
                    blk.lin2_w.view(),
                    Some(blk.lin2_b.view()),
                    arena.view(slot_norm)?,
                    sam_tokens,
                    SAM_DIM,
                    SAM_MLP_DIM,
                )?;
                ops::residual_add_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_x)?,
                    arena.view(slot_norm)?,
                    sam_tokens * SAM_DIM,
                )?;
            }
            batch.commit_and_wait()?;
        }

        // Phase 3: SAM neck + net_2 + net_3 via NAX/TC GEMM (`linear_bf16` + `im2col_2d_bf16`)
        arena.rewind_to(phase_mark);
        let slot_neck_a = arena.reserve(128 * 128 * 256 * 2)?;
        let slot_neck_b = arena.reserve(128 * 128 * 256 * 2)?;
        let slot_net2 = arena.reserve(64 * 64 * 512 * 2)?;
        let slot_im2col = arena.reserve(128 * 128 * 9 * 256 * 2)?;
        let sam_hwc = ctx.alloc_buffer(32 * 32 * 1024 * 2, StorageMode::Shared)?;

        {
            let mut batch = ctx.begin_unretained_batch()?;
            // neck0: 1x1 conv (768 -> 256) is an exact BF16 GEMM!
            ops::linear_bf16(
                ctx,
                &mut batch,
                arena.view(slot_x)?,
                self.neck0_w.view(),
                None,
                arena.view(slot_neck_a)?,
                128 * 128,
                256,
                768,
            )?;
            ops::layer_norm_bf16(
                ctx,
                &mut batch,
                arena.view(slot_neck_a)?,
                self.neck1_w.view(),
                self.neck1_b.view(),
                arena.view(slot_neck_b)?,
                128 * 128,
                256,
                SAM_LN_EPS,
            )?;
            // neck2: 3x3 s1 p1 (256 -> 256) via im2col + BF16 GEMM
            ops::im2col_2d_bf16(
                ctx,
                &mut batch,
                arena.view(slot_neck_b)?,
                arena.view(slot_im2col)?,
                128,
                128,
                256,
                128,
                128,
                3,
                1,
                1,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                arena.view(slot_im2col)?,
                self.neck2_w.view(),
                None,
                arena.view(slot_neck_a)?,
                128 * 128,
                256,
                9 * 256,
            )?;
            ops::layer_norm_bf16(
                ctx,
                &mut batch,
                arena.view(slot_neck_a)?,
                self.neck3_w.view(),
                self.neck3_b.view(),
                arena.view(slot_neck_b)?,
                128 * 128,
                256,
                SAM_LN_EPS,
            )?;
            // net2: 3x3 s2 p1 (256 -> 512) via im2col + BF16 GEMM
            ops::im2col_2d_bf16(
                ctx,
                &mut batch,
                arena.view(slot_neck_b)?,
                arena.view(slot_im2col)?,
                128,
                128,
                256,
                64,
                64,
                3,
                2,
                1,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                arena.view(slot_im2col)?,
                self.net2_w.view(),
                None,
                arena.view(slot_net2)?,
                64 * 64,
                512,
                9 * 256,
            )?;
            // net3: 3x3 s2 p1 (512 -> 1024) via im2col + BF16 GEMM
            ops::im2col_2d_bf16(
                ctx,
                &mut batch,
                arena.view(slot_net2)?,
                arena.view(slot_im2col)?,
                64,
                64,
                512,
                32,
                32,
                3,
                2,
                1,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                arena.view(slot_im2col)?,
                self.net3_w.view(),
                None,
                sam_hwc.view(),
                32 * 32,
                1024,
                9 * 512,
            )?;
            batch.commit_and_wait()?;
        }

        // Phase 4: CLIP-L-14 (24 layers) + Projector + PackVisTokens
        arena.reset();
        let clip_out = ctx.alloc_buffer(CLIP_SEQ * CLIP_DIM * 2, StorageMode::Shared)?;
        let vis_tokens = ctx.alloc_buffer(NUM_VISUAL_TOKENS * LLM_DIM * 2, StorageMode::Shared)?;

        let slot_cx = arena.reserve(CLIP_SEQ * CLIP_DIM * 2)?;
        let slot_cnorm = arena.reserve(CLIP_SEQ * CLIP_DIM * 2)?;
        let slot_cqkv = arena.reserve(CLIP_SEQ * (3 * CLIP_DIM) * 2)?;
        let slot_cq = arena.reserve(CLIP_SEQ * CLIP_DIM * 2)?;
        let slot_ck = arena.reserve(CLIP_SEQ * CLIP_DIM * 2)?;
        let slot_cv = arena.reserve(CLIP_SEQ * CLIP_DIM * 2)?;
        let slot_clse = arena.reserve(CLIP_HEADS * CLIP_SEQ * 4)?;
        let slot_cattn = arena.reserve(CLIP_SEQ * CLIP_DIM * 2)?;
        let slot_cmlp = arena.reserve(CLIP_SEQ * CLIP_MLP_DIM * 2)?;
        let slot_concat = arena.reserve(CLIP_PATCHES * 2048 * 2)?;
        let slot_proj = arena.reserve(CLIP_PATCHES * LLM_DIM * 2)?;

        {
            let mut batch = ctx.begin_batch()?;
            ops::clip_embeddings_prep(
                ctx,
                &mut batch,
                sam_hwc.view(),
                self.clip_cls.view(),
                self.clip_pos_embed.view(),
                arena.view(slot_cx)?,
                CLIP_PATCHES,
                CLIP_DIM,
            )?;
            ops::layer_norm_bf16(
                ctx,
                &mut batch,
                arena.view(slot_cx)?,
                self.clip_pre_ln_w.view(),
                self.clip_pre_ln_b.view(),
                clip_out.view(),
                CLIP_SEQ,
                CLIP_DIM,
                CLIP_LN_EPS,
            )?;

            for blk in &self.clip_blocks {
                ops::layer_norm_bf16(
                    ctx,
                    &mut batch,
                    clip_out.view(),
                    blk.ln1_w.view(),
                    blk.ln1_b.view(),
                    arena.view(slot_cnorm)?,
                    CLIP_SEQ,
                    CLIP_DIM,
                    CLIP_LN_EPS,
                )?;
                ops::linear_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_cnorm)?,
                    blk.qkv_w.view(),
                    Some(blk.qkv_b.view()),
                    arena.view(slot_cqkv)?,
                    CLIP_SEQ,
                    3 * CLIP_DIM,
                    CLIP_DIM,
                )?;
                ops::clip_flash_attn_fa2(
                    ctx,
                    &mut batch,
                    arena.view(slot_cqkv)?,
                    arena.view(slot_cq)?,
                    arena.view(slot_ck)?,
                    arena.view(slot_cv)?,
                    arena.view(slot_clse)?,
                    arena.view(slot_cattn)?,
                    CLIP_SEQ,
                    CLIP_HEADS,
                    CLIP_HEAD_DIM,
                )?;
                ops::linear_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_cattn)?,
                    blk.out_w.view(),
                    Some(blk.out_b.view()),
                    arena.view(slot_cnorm)?,
                    CLIP_SEQ,
                    CLIP_DIM,
                    CLIP_DIM,
                )?;
                ops::residual_add_bf16(
                    ctx,
                    &mut batch,
                    clip_out.view(),
                    arena.view(slot_cnorm)?,
                    CLIP_SEQ * CLIP_DIM,
                )?;

                ops::layer_norm_bf16(
                    ctx,
                    &mut batch,
                    clip_out.view(),
                    blk.ln2_w.view(),
                    blk.ln2_b.view(),
                    arena.view(slot_cnorm)?,
                    CLIP_SEQ,
                    CLIP_DIM,
                    CLIP_LN_EPS,
                )?;
                ops::linear_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_cnorm)?,
                    blk.fc1_w.view(),
                    Some(blk.fc1_b.view()),
                    arena.view(slot_cmlp)?,
                    CLIP_SEQ,
                    CLIP_MLP_DIM,
                    CLIP_DIM,
                )?;
                ops::quick_gelu_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_cmlp)?,
                    CLIP_SEQ * CLIP_MLP_DIM,
                )?;
                ops::linear_bf16(
                    ctx,
                    &mut batch,
                    arena.view(slot_cmlp)?,
                    blk.fc2_w.view(),
                    Some(blk.fc2_b.view()),
                    arena.view(slot_cnorm)?,
                    CLIP_SEQ,
                    CLIP_DIM,
                    CLIP_MLP_DIM,
                )?;
                ops::residual_add_bf16(
                    ctx,
                    &mut batch,
                    clip_out.view(),
                    arena.view(slot_cnorm)?,
                    CLIP_SEQ * CLIP_DIM,
                )?;
            }

            // Concatenate CLIP[1..1025] + SAM[0..1024] -> [1024, 2048] -> Projector [1024, 1280] ->
            // Pack [1057, 1280]
            ops::concat_clip_sam(
                ctx,
                &mut batch,
                clip_out.view(),
                sam_hwc.view(),
                arena.view(slot_concat)?,
                CLIP_PATCHES,
            )?;
            ops::linear_bf16(
                ctx,
                &mut batch,
                arena.view(slot_concat)?,
                self.proj_w.view(),
                Some(self.proj_b.view()),
                arena.view(slot_proj)?,
                CLIP_PATCHES,
                LLM_DIM,
                2048,
            )?;
            ops::pack_vis_tokens(
                ctx,
                &mut batch,
                arena.view(slot_proj)?,
                self.image_newline.view(),
                self.view_seperator.view(),
                vis_tokens.view(),
                32,
                LLM_DIM,
            )?;

            batch.commit_and_wait()?;
        }

        Ok(VisionStages {
            sam_hwc,
            clip_out,
            vis_tokens,
        })
    }
}
