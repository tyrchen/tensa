//! Multimodal prompt tokenization, inline image encoding, and chunk-scoped embedding span slicing
//! for [`crate::chat::Inkling2ChatModel`] (`clade:DES-525` §5.1).
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use tensa_core::Backend;
use tokenizers::Tokenizer;

use crate::{
    error::{Inkling2Error, Result},
    protocol::CTRL_IMAGE,
    vision::{Inkling2ImagePreprocessConfig, Inkling2VisionTower},
    vision_decode::decode_inline_rgb_image,
};

/// Owned `(token_start_offset, flat_embeds_f32)` span produced by multimodal prompt assembly.
pub(crate) type OwnedImageSpan = (usize, Vec<f32>);

/// Decodes and encodes all inline images in `raw_images`, splits `prompt` at [`CTRL_IMAGE`]
/// markers, and returns `(token_ids, image_spans)` ready for chunked multimodal prefill.
///
/// # Errors
///
/// Returns [`Inkling2Error::Cancelled`] on cooperative cancellation, [`Inkling2Error::InvalidArgs`]
/// on image decoding/marker mismatches, or propagates tokenizer/GPU errors.
pub(crate) fn assemble_multimodal_prompt<B: Backend>(
    prompt: &str,
    raw_images: &[&str],
    vision: &Inkling2VisionTower<B>,
    tokenizer: &Tokenizer,
    image_token_id: u32,
    vocab_size: usize,
    cancel: &AtomicBool,
) -> Result<(Vec<u32>, Vec<OwnedImageSpan>)> {
    let segments: Vec<&str> = prompt.split(CTRL_IMAGE).collect();
    if segments.len() != raw_images.len().saturating_add(1) {
        return Err(Inkling2Error::InvalidArgs(format!(
            "multimodal marker count {} mismatches image count {}",
            segments.len().saturating_sub(1),
            raw_images.len()
        )));
    }

    let placeholder_id = if (image_token_id as usize) < vocab_size {
        image_token_id
    } else {
        0
    };
    let norm = Inkling2ImagePreprocessConfig::default();

    let mut prompt_ids = Vec::with_capacity(prompt.len() / 3 + raw_images.len() * 256);
    let mut image_spans: Vec<(usize, Vec<f32>)> = Vec::with_capacity(raw_images.len());

    for (idx, seg) in segments.iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            return Err(Inkling2Error::Cancelled);
        }
        if !seg.is_empty() {
            let enc = tokenizer
                .encode(*seg, false)
                .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
            prompt_ids.extend_from_slice(enc.get_ids());
        }
        if let Some(&raw_img) = raw_images.get(idx) {
            let (rgb, width, height) = decode_inline_rgb_image(raw_img)?;
            let (embeds_f32, num_img_toks) = vision.encode_rgb_image(&rgb, width, height, norm)?;
            let span_start = prompt_ids.len();
            prompt_ids.extend(std::iter::repeat_n(placeholder_id, num_img_toks));
            image_spans.push((span_start, embeds_f32));
        }
    }
    Ok((prompt_ids, image_spans))
}

/// Slices full-prompt `image_spans` to the subset overlapping token range `[chunk_start,
/// chunk_end)`, returning chunk-relative `(local_start, &[f32])` spans for
/// [`crate::Inkling2Model::forward_multimodal_with_taps`].
pub(crate) fn slice_chunk_image_spans(
    image_spans: &[OwnedImageSpan],
    hidden_size: usize,
    chunk_start: usize,
    chunk_end: usize,
) -> Vec<(usize, &[f32])> {
    if image_spans.is_empty() || hidden_size == 0 || chunk_end <= chunk_start {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (span_start, embeds) in image_spans {
        let span_toks = embeds.len() / hidden_size;
        let span_end = span_start.saturating_add(span_toks);
        let ov_start = (*span_start).max(chunk_start);
        let ov_end = span_end.min(chunk_end);
        if ov_start < ov_end {
            let local_start = ov_start - chunk_start;
            let elem_start = (ov_start - *span_start) * hidden_size;
            let elem_end = (ov_end - *span_start) * hidden_size;
            if let Some(slice) = embeds.get(elem_start..elem_end) {
                out.push((local_start, slice));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_slice_image_spans_cleanly_across_prefill_chunk_boundaries() {
        // 4 tokens of hidden_size=2 starting at pos 500 -> covers [500, 504)
        let spans = vec![(500usize, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])];
        // Chunk [0, 502) gets tokens 500..502 at local offset 500
        let c0 = slice_chunk_image_spans(&spans, 2, 0, 502);
        assert_eq!(c0.len(), 1);
        assert_eq!(c0[0].0, 500);
        assert_eq!(c0[0].1, &[1.0, 2.0, 3.0, 4.0]);
        // Chunk [502, 600) gets tokens 502..504 at local offset 0
        let c1 = slice_chunk_image_spans(&spans, 2, 502, 600);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].0, 0);
        assert_eq!(c1[0].1, &[5.0, 6.0, 7.0, 8.0]);
        // Non-overlapping chunk [600, 700) is empty
        assert!(slice_chunk_image_spans(&spans, 2, 600, 700).is_empty());
    }
}
