#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::ops::ControlFlow;

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4::engine::{BatchedSlotSampling, ModelCache, Qwen4Model, SamplingConfig};
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement, Qwen4Kernels};

use super::{cosine_sim_f32, max_abs_diff_f32};

pub fn bf16_vec(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

pub fn bf16_buf(ctx: &MetalContext, vals: &[f32]) -> <MetalContext as Backend>::Buffer {
    let b = bf16_vec(vals);
    ctx.buffer_from_slice(&b).expect("bf16 buffer")
}

pub fn read_bf16(buf: &<MetalContext as Backend>::Buffer) -> Vec<f32> {
    buf.to_vec::<bf16>()
        .expect("read bf16")
        .into_iter()
        .map(bf16::to_f32)
        .collect()
}

pub fn greedy_slot<'a>() -> BatchedSlotSampling<'a, MetalContext> {
    BatchedSlotSampling {
        sampling: SamplingConfig::default(),
        step_seed: 0,
        penalty_bufs: None,
        grammar_mask: None,
    }
}

/// Runs `tokens` through `model` into `cache` in chunks of `chunk_size`, capturing the exact
/// final-position BF16 logits (converted to f32) and greedy argmax token ID.
pub fn forward_chunks_logits_and_argmax(
    model: &Qwen4Model<MetalContext>,
    pipes: &Qwen4Kernels<MetalContext>,
    tokens: &[u32],
    chunk_size: usize,
    cache: &mut ModelCache<MetalContext>,
) -> (Vec<f32>, u32) {
    let vocab = model.config().text_config.vocab_size as usize;
    let max_s = u32::try_from(chunk_size.max(1).min(tokens.len().max(1))).unwrap_or(1);
    let scratch = model
        .new_scratch_for_ctx(max_s, cache.max_ctx)
        .expect("scratch");
    let mut ids_buf = model
        .ctx()
        .alloc_buffer((max_s as usize) * 4, Placement::Host)
        .expect("ids_buf");
    let out_tok_buf = model
        .ctx()
        .alloc_buffer(4, Placement::Host)
        .expect("out_tok");
    let logits_host = model
        .ctx()
        .alloc_buffer(vocab * 2, Placement::Host)
        .expect("logits_host");

    let total_chunks = tokens.chunks(chunk_size.max(1)).len();
    for (ci, chunk) in tokens.chunks(chunk_size.max(1)).enumerate() {
        let i32s: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
        ids_buf.write_slice(&i32s).expect("write ids");
        let mut batch = model.ctx().begin_concurrent_batch(true).expect("batch");
        model
            .encode_forward_and_argmax(
                &mut batch,
                ids_buf.view(),
                chunk.len() as u32,
                cache,
                &scratch,
                out_tok_buf.view(),
                true,
            )
            .expect("encode_forward_and_argmax");
        if ci + 1 == total_chunks {
            let logits_view = scratch.arena.view(scratch.logits).expect("logits view");
            pipes
                .copy_bf16_slice(
                    &mut batch,
                    logits_view,
                    logits_host.view(),
                    0,
                    0,
                    vocab as u32,
                )
                .expect("copy logits");
            batch.barrier().expect("barrier");
        }
        batch.commit_and_wait().expect("commit");
    }
    let tok = out_tok_buf.to_vec::<u32>().expect("read tok")[0];
    let logits = read_bf16(&logits_host);
    (logits, tok)
}

pub fn decode_greedy_n(
    model: &Qwen4Model<MetalContext>,
    pipes: &Qwen4Kernels<MetalContext>,
    cache: &mut ModelCache<MetalContext>,
    first_tok: u32,
    n: usize,
) -> Vec<u32> {
    let mut out = vec![first_tok];
    let mut cur = first_tok;
    for _ in 1..n {
        let (_, nxt) = forward_chunks_logits_and_argmax(model, pipes, &[cur], 1, cache);
        out.push(nxt);
        cur = nxt;
    }
    out
}

pub fn collect_stream_tokens(
    model: &Qwen4Model<MetalContext>,
    cache: &mut ModelCache<MetalContext>,
    prompt: &[u32],
    max_tokens: usize,
    eos: &[u32],
    sc: SamplingConfig,
) -> (Vec<u32>, usize) {
    let mut out = Vec::new();
    let report = model
        .generate_streaming_with_cache(cache, prompt, max_tokens, eos, 0, sc, None, |t| {
            out.push(t);
            ControlFlow::Continue(())
        })
        .expect("generate_streaming_with_cache");
    (out, report.prompt_tokens)
}

pub fn assert_logits_close(a: &[f32], b: &[f32], max_diff: f32, min_cos: f64, ctx: &str) {
    let diff = max_abs_diff_f32(a, b);
    let cos = cosine_sim_f32(a, b);
    assert!(
        diff < max_diff && cos > min_cos,
        "{ctx}: logit diff={diff} (limit {max_diff}), cos={cos} (min {min_cos})"
    );
}
