//! Tied token embedding and stage-sliced LM head projection (`EmbedTable`).

use half::bf16;

use super::{ChunkLogits, StageBlockLogits};
use crate::{
    core::Stage,
    lm::{error::LmResult, sampler::VocabLayout},
    metal_runtime::{
        MetalBuffer, MetalContext, MetalResidencySet, QUANT_GROUP_SIZE, ScratchArena,
        ops::{
            encode_bf16_to_f32, encode_embed_lookup_bf16, encode_embed_lookup_int4_g32_bf16,
            encode_linear_bf16, encode_linear_int4_g32_slices,
        },
    },
};

/// Tied token embedding / LM-head table stored in either BF16 or group-32 affine INT4.
#[derive(Debug)]
pub(crate) enum EmbedTable {
    Bf16(MetalBuffer),
    Int4G32 {
        packed: MetalBuffer,
        scales: MetalBuffer,
        q_biases: MetalBuffer,
    },
}

impl EmbedTable {
    pub(super) fn add_to_residency(&self, residency: &mut MetalResidencySet) {
        match self {
            Self::Bf16(buf) => residency.add_buffer(buf),
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
            } => {
                residency.add_buffer(packed);
                residency.add_buffer(scales);
                residency.add_buffer(q_biases);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lookup(
        &self,
        ctx: &MetalContext,
        batch: &crate::metal_runtime::CommandBatch,
        tok_slice: crate::metal_runtime::BufferSlice<'_>,
        out: crate::metal_runtime::BufferSlice<'_>,
        seq_len: usize,
        h_dim: usize,
        vocab_size: usize,
    ) -> LmResult<()> {
        match self {
            Self::Bf16(buf) => {
                encode_embed_lookup_bf16(
                    ctx,
                    batch,
                    buf.as_slice(),
                    tok_slice,
                    out,
                    seq_len,
                    h_dim,
                    vocab_size,
                )?;
            }
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
            } => {
                encode_embed_lookup_int4_g32_bf16(
                    ctx,
                    batch,
                    packed.as_slice(),
                    scales.as_slice(),
                    q_biases.as_slice(),
                    tok_slice,
                    out,
                    seq_len,
                    h_dim,
                    vocab_size,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_head_slice_rows(
        &self,
        ctx: &MetalContext,
        batch: &crate::metal_runtime::CommandBatch,
        input: crate::metal_runtime::BufferSlice<'_>,
        output: crate::metal_runtime::BufferSlice<'_>,
        rows: usize,
        row_start: usize,
        row_count: usize,
        h_dim: usize,
    ) -> LmResult<()> {
        if rows == 0 || row_count == 0 {
            return Ok(());
        }
        match self {
            Self::Bf16(buf) => {
                let slice = buf.subslice(row_start * h_dim * 2, row_count * h_dim * 2)?;
                encode_linear_bf16(
                    ctx, batch, input, slice, None, output, rows, h_dim, row_count,
                )?;
            }
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
            } => {
                let packed_row_bytes = (h_dim / 8) * 4;
                let meta_row_bytes = (h_dim / QUANT_GROUP_SIZE) * 2;
                let p_slice =
                    packed.subslice(row_start * packed_row_bytes, row_count * packed_row_bytes)?;
                let s_slice =
                    scales.subslice(row_start * meta_row_bytes, row_count * meta_row_bytes)?;
                let b_slice =
                    q_biases.subslice(row_start * meta_row_bytes, row_count * meta_row_bytes)?;
                encode_linear_int4_g32_slices(
                    ctx, batch, input, p_slice, s_slice, b_slice, output, rows, h_dim, row_count,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_head_slice(
        &self,
        ctx: &MetalContext,
        batch: &crate::metal_runtime::CommandBatch,
        input: crate::metal_runtime::BufferSlice<'_>,
        output: crate::metal_runtime::BufferSlice<'_>,
        row_start: usize,
        row_count: usize,
        h_dim: usize,
    ) -> LmResult<()> {
        self.encode_head_slice_rows(ctx, batch, input, output, 1, row_start, row_count, h_dim)
    }

    /// Projects `rows` normalized hidden states `[rows, h_dim]` through the stage-sliced LM head,
    /// commits `batch`, and reads back [`StageBlockLogits`] in FP32.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn project_stage_rows_and_commit(
        &self,
        ctx: &MetalContext,
        batch: crate::metal_runtime::CommandBatch,
        arena: &ScratchArena,
        normed_hidden: crate::metal_runtime::BufferSlice<'_>,
        rows: usize,
        h_dim: usize,
        vocab_size: usize,
        active_stage: Stage,
        vocab: &VocabLayout,
    ) -> LmResult<StageBlockLogits> {
        match active_stage {
            Stage::Music => {
                let music_count =
                    (vocab.last_music_id.saturating_sub(vocab.first_music_id) as usize) + 1;
                let total_music = rows * music_count;
                let logits_bf16 = arena.alloc_elems::<bf16>(total_music)?;
                let logits_f32 = arena.alloc_elems::<f32>(total_music)?;
                let eos_bf16 = arena.alloc_elems::<bf16>(rows)?;
                let im_end_bf16 = arena.alloc_elems::<bf16>(rows)?;

                self.encode_head_slice_rows(
                    ctx,
                    &batch,
                    normed_hidden,
                    logits_bf16,
                    rows,
                    vocab.first_music_id as usize,
                    music_count,
                    h_dim,
                )?;
                self.encode_head_slice_rows(
                    ctx,
                    &batch,
                    normed_hidden,
                    eos_bf16,
                    rows,
                    vocab.eos_token_id as usize,
                    1,
                    h_dim,
                )?;
                self.encode_head_slice_rows(
                    ctx,
                    &batch,
                    normed_hidden,
                    im_end_bf16,
                    rows,
                    vocab.im_end_token_id as usize,
                    1,
                    h_dim,
                )?;
                encode_bf16_to_f32(ctx, &batch, logits_bf16, logits_f32, total_music)?;
                batch.commit_and_wait()?;

                let music = logits_f32.read_vec::<f32>(total_music)?;
                let eos: Vec<f32> = eos_bf16
                    .read_vec::<bf16>(rows)?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let im_end: Vec<f32> = im_end_bf16
                    .read_vec::<bf16>(rows)?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                Ok(StageBlockLogits::Music {
                    rows,
                    music_count,
                    music,
                    eos,
                    im_end,
                })
            }
            Stage::Plan => {
                let prefix_rows = (vocab.first_music_id as usize).min(vocab_size);
                let tail_start = (vocab.last_music_id as usize)
                    .saturating_add(1)
                    .min(vocab_size);
                let tail_rows = vocab_size.saturating_sub(tail_start);

                let pref_bf16 = if prefix_rows > 0 {
                    let b = arena.alloc_elems::<bf16>(rows * prefix_rows)?;
                    self.encode_head_slice_rows(
                        ctx,
                        &batch,
                        normed_hidden,
                        b,
                        rows,
                        0,
                        prefix_rows,
                        h_dim,
                    )?;
                    Some(b)
                } else {
                    None
                };
                let tail_bf16 = if tail_rows > 0 {
                    let b = arena.alloc_elems::<bf16>(rows * tail_rows)?;
                    self.encode_head_slice_rows(
                        ctx,
                        &batch,
                        normed_hidden,
                        b,
                        rows,
                        tail_start,
                        tail_rows,
                        h_dim,
                    )?;
                    Some(b)
                } else {
                    None
                };
                batch.commit_and_wait()?;

                let mut full = vec![f32::NEG_INFINITY; rows * vocab_size];
                if let Some(pb) = pref_bf16 {
                    let p_vals = pb.read_vec::<bf16>(rows * prefix_rows)?;
                    for r in 0..rows {
                        let src = &p_vals[r * prefix_rows..(r + 1) * prefix_rows];
                        let dst = &mut full[r * vocab_size..r * vocab_size + prefix_rows];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = s.to_f32();
                        }
                    }
                }
                if let Some(tb) = tail_bf16 {
                    let t_vals = tb.read_vec::<bf16>(rows * tail_rows)?;
                    for r in 0..rows {
                        let src = &t_vals[r * tail_rows..(r + 1) * tail_rows];
                        let dst = &mut full
                            [r * vocab_size + tail_start..r * vocab_size + tail_start + tail_rows];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = s.to_f32();
                        }
                    }
                }
                Ok(StageBlockLogits::Full {
                    rows,
                    vocab_size,
                    logits: full,
                })
            }
            Stage::Abc => {
                let text_rows = (vocab.text_limit as usize).min(vocab_size);
                let text_bf16 = if text_rows > 0 {
                    let b = arena.alloc_elems::<bf16>(rows * text_rows)?;
                    self.encode_head_slice_rows(
                        ctx,
                        &batch,
                        normed_hidden,
                        b,
                        rows,
                        0,
                        text_rows,
                        h_dim,
                    )?;
                    Some(b)
                } else {
                    None
                };
                batch.commit_and_wait()?;

                let mut full = vec![f32::NEG_INFINITY; rows * vocab_size];
                if let Some(tb) = text_bf16 {
                    let vals = tb.read_vec::<bf16>(rows * text_rows)?;
                    for r in 0..rows {
                        let src = &vals[r * text_rows..(r + 1) * text_rows];
                        let dst = &mut full[r * vocab_size..r * vocab_size + text_rows];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = s.to_f32();
                        }
                    }
                }
                Ok(StageBlockLogits::Full {
                    rows,
                    vocab_size,
                    logits: full,
                })
            }
        }
    }

    /// Projects a single normalized hidden row `[1, h_dim]` through the stage-sliced LM head,
    /// commits `batch`, advances `pos_slot = next_pos`, and returns [`ChunkLogits`].
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn project_single_row_and_commit(
        &self,
        ctx: &MetalContext,
        batch: crate::metal_runtime::CommandBatch,
        arena: &ScratchArena,
        last_norm: crate::metal_runtime::BufferSlice<'_>,
        h_dim: usize,
        vocab_size: usize,
        active_stage: Stage,
        vocab: &VocabLayout,
        music_sliced_only: bool,
        pos_slot: &mut usize,
        next_pos: usize,
    ) -> LmResult<ChunkLogits> {
        match active_stage {
            Stage::Music => {
                // Project only `[first_music_id..=last_music_id]` plus the 2 stop tokens (~88%
                // bandwidth cut; 4x further cut when `embed_tokens` is Int4G32).
                let music_count =
                    (vocab.last_music_id.saturating_sub(vocab.first_music_id) as usize) + 1;
                let logits_bf16 = arena.alloc_elems::<bf16>(music_count)?;
                let logits_f32 = arena.alloc_elems::<f32>(music_count)?;
                let eos_out = arena.alloc_elems::<bf16>(1)?;
                let im_end_out = arena.alloc_elems::<bf16>(1)?;

                self.encode_head_slice(
                    ctx,
                    &batch,
                    last_norm,
                    logits_bf16,
                    vocab.first_music_id as usize,
                    music_count,
                    h_dim,
                )?;
                self.encode_head_slice(
                    ctx,
                    &batch,
                    last_norm,
                    eos_out,
                    vocab.eos_token_id as usize,
                    1,
                    h_dim,
                )?;
                self.encode_head_slice(
                    ctx,
                    &batch,
                    last_norm,
                    im_end_out,
                    vocab.im_end_token_id as usize,
                    1,
                    h_dim,
                )?;
                encode_bf16_to_f32(ctx, &batch, logits_bf16, logits_f32, music_count)?;
                batch.commit_and_wait()?;

                *pos_slot = next_pos;
                let music_vals = logits_f32.read_vec::<f32>(music_count)?;
                let eos_val = eos_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());
                let im_end_val = im_end_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());

                if music_sliced_only {
                    return Ok(ChunkLogits::MusicSliced(music_vals, eos_val, im_end_val));
                }
                let mut full = vec![f32::NEG_INFINITY; vocab_size];
                if let Some(dst) = full.get_mut(
                    (vocab.first_music_id as usize)..(vocab.first_music_id as usize) + music_count,
                ) {
                    dst.copy_from_slice(&music_vals);
                }
                if let Some(slot) = full.get_mut(vocab.eos_token_id as usize) {
                    *slot = eos_val;
                }
                if let Some(slot) = full.get_mut(vocab.im_end_token_id as usize) {
                    *slot = im_end_val;
                }
                Ok(ChunkLogits::Full(full))
            }
            Stage::Plan => {
                // Skip the 32,768 masked-out music rows `[first_music_id..=last_music_id]`.
                let v_sz = vocab_size;
                let prefix_rows = (vocab.first_music_id as usize).min(v_sz);
                let tail_start = (vocab.last_music_id as usize).saturating_add(1).min(v_sz);
                let tail_rows = v_sz.saturating_sub(tail_start);

                let pref_bf16 = arena.alloc_elems::<bf16>(prefix_rows)?;
                let pref_f32 = arena.alloc_elems::<f32>(prefix_rows)?;
                if prefix_rows > 0 {
                    self.encode_head_slice(
                        ctx,
                        &batch,
                        last_norm,
                        pref_bf16,
                        0,
                        prefix_rows,
                        h_dim,
                    )?;
                    encode_bf16_to_f32(ctx, &batch, pref_bf16, pref_f32, prefix_rows)?;
                }
                let tail_f32 = if tail_rows > 0 {
                    let tb = arena.alloc_elems::<bf16>(tail_rows)?;
                    let tf = arena.alloc_elems::<f32>(tail_rows)?;
                    self.encode_head_slice(
                        ctx, &batch, last_norm, tb, tail_start, tail_rows, h_dim,
                    )?;
                    encode_bf16_to_f32(ctx, &batch, tb, tf, tail_rows)?;
                    Some(tf)
                } else {
                    None
                };
                batch.commit_and_wait()?;

                *pos_slot = next_pos;
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if prefix_rows > 0 {
                    let p_vals = pref_f32.read_vec::<f32>(prefix_rows)?;
                    if let Some(dst) = full.get_mut(..prefix_rows) {
                        dst.copy_from_slice(&p_vals);
                    }
                }
                if let Some(tf) = tail_f32 {
                    let t_vals = tf.read_vec::<f32>(tail_rows)?;
                    if let Some(dst) = full.get_mut(tail_start..tail_start + tail_rows) {
                        dst.copy_from_slice(&t_vals);
                    }
                }
                Ok(ChunkLogits::Full(full))
            }
            Stage::Abc => {
                // Skip all rows >= text_limit (`apply_stage_vocab_mask` masks them to -inf).
                let v_sz = vocab_size;
                let text_rows = (vocab.text_limit as usize).min(v_sz);
                let logits_bf16 = arena.alloc_elems::<bf16>(text_rows)?;
                let logits_f32 = arena.alloc_elems::<f32>(text_rows)?;
                if text_rows > 0 {
                    self.encode_head_slice(
                        ctx,
                        &batch,
                        last_norm,
                        logits_bf16,
                        0,
                        text_rows,
                        h_dim,
                    )?;
                    encode_bf16_to_f32(ctx, &batch, logits_bf16, logits_f32, text_rows)?;
                }
                batch.commit_and_wait()?;

                *pos_slot = next_pos;
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if text_rows > 0 {
                    let vals = logits_f32.read_vec::<f32>(text_rows)?;
                    if let Some(dst) = full.get_mut(..text_rows) {
                        dst.copy_from_slice(&vals);
                    }
                }
                Ok(ChunkLogits::Full(full))
            }
        }
    }
}
