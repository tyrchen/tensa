//! Exact FP32 reference parity tests for [`tensa_ops::SharedSparseAttnOps`] across `CpuContext`,
//! Apple Metal GPU, and NVIDIA CUDA (`clade:RFC-176`, `clade:DES-603`).
//!
//! Covers:
//! - Partial tail block mean-pooling (`seq_len % block_size != 0`)
//! - `top_k_blocks < num_blocks` and `top_k_blocks > num_blocks` (padded `-1` slots)
//! - Deterministic lowest-index tie-breaking on equal/zero scores
//! - GQA ratios `> 1` (including `gqa_ratio = 3, 4, 6` spanning multiple 4-warp chunks)
//! - Strict causal masking (`block_start > start_pos + qi` and `tok_pos > start_pos + qi`)
//! - Full equivalence to dense causal GQA when all causal blocks are selected
//! - All-`-1` block indices clean zero output and argument validation errors
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use half::bf16;
use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, Placement};
use tensa_ops::{SPARSE_ATTN_MAX_HEAD_DIM, SPARSE_ATTN_MAX_TOP_K, SharedSparseAttnOps};

struct SplitMix(u64);

impl SplitMix {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec_bf16_rounded(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| bf16::from_f32(self.f32(scale)).to_f32())
            .collect()
    }
}

fn f32_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
    }
    out
}

fn i32_to_bytes(xs: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn read_bf16<B: Backend>(buf: &B::Buffer, len: usize) -> Vec<f32> {
    let raw = buf.to_vec::<u8>().expect("read_bf16");
    raw[..len * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

fn read_i32<B: Backend>(buf: &B::Buffer, len: usize) -> Vec<i32> {
    let raw = buf.to_vec::<u8>().expect("read_i32");
    raw[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn ref_pool_block_keys(
    k: &[f32],
    seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
) -> Vec<f32> {
    let num_blocks = seq_len.div_ceil(block_size);
    let row_dim = n_kv_heads * head_dim;
    let mut out = vec![0.0_f32; num_blocks * row_dim];
    for b in 0..num_blocks {
        let t_start = b * block_size;
        let t_end = (t_start + block_size).min(seq_len);
        let count = (t_end - t_start) as f32;
        for idx in 0..row_dim {
            let mut sum = 0.0_f64;
            for t in t_start..t_end {
                sum += f64::from(k[t * row_dim + idx]);
            }
            out[b * row_dim + idx] = bf16::from_f32((sum / f64::from(count)) as f32).to_f32();
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_score_select_topk(
    q: &[f32],
    block_k: &[f32],
    q_len: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    num_blocks: usize,
    top_k_blocks: usize,
    start_pos: usize,
) -> Vec<i32> {
    let gqa = n_q_heads / n_kv_heads;
    let mut out = vec![-1_i32; q_len * top_k_blocks];
    for qi in 0..q_len {
        let max_pos = start_pos + qi;
        let mut cands: Vec<(f32, i32)> = Vec::new();
        for b in 0..num_blocks {
            if b * block_size > max_pos {
                continue;
            }
            let mut score = 0.0_f32;
            for h in 0..n_q_heads {
                let hk = h / gqa;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    let qv = q[(qi * n_q_heads + h) * head_dim + d];
                    let kv = block_k[(b * n_kv_heads + hk) * head_dim + d];
                    dot += qv * kv;
                }
                if dot > 0.0 {
                    score += dot;
                }
            }
            cands.push((score, b as i32));
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for slot in 0..top_k_blocks.min(cands.len()) {
            out[qi * top_k_blocks + slot] = cands[slot].1;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_sparse_block_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    block_indices: &[i32],
    q_len: usize,
    kv_len: usize,
    start_pos: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    top_k_blocks: usize,
    scale: f32,
) -> Vec<f32> {
    let gqa = n_q_heads / n_kv_heads;
    let mut out = vec![0.0_f32; q_len * n_q_heads * head_dim];
    for qi in 0..q_len {
        let causal_limit = (start_pos + qi + 1).min(kv_len);
        let mut positions: Vec<usize> = Vec::new();
        for slot in 0..top_k_blocks {
            let blk = block_indices[qi * top_k_blocks + slot];
            if blk < 0 {
                continue;
            }
            let t_start = (blk as usize) * block_size;
            if t_start >= causal_limit {
                continue;
            }
            let t_end = (t_start + block_size).min(causal_limit);
            for ki in t_start..t_end {
                positions.push(ki);
            }
        }
        if positions.is_empty() {
            continue;
        }
        for h in 0..n_q_heads {
            let kv_h = h / gqa;
            let mut scores = Vec::with_capacity(positions.len());
            let mut max_s = f64::NEG_INFINITY;
            for &ki in &positions {
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += f64::from(q[(qi * n_q_heads + h) * head_dim + d])
                        * f64::from(k[(ki * n_kv_heads + kv_h) * head_dim + d]);
                }
                let s = dot * f64::from(scale);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0_f64;
                for (i, &ki) in positions.iter().enumerate() {
                    acc +=
                        (exps[i] / sum_e) * f64::from(v[(ki * n_kv_heads + kv_h) * head_dim + d]);
                }
                out[(qi * n_q_heads + h) * head_dim + d] = acc as f32;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_dense_causal_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    start_pos: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let all_blocks: Vec<i32> = (0..q_len).flat_map(|_| 0..kv_len as i32).collect();
    ref_sparse_block_gqa(
        q,
        k,
        v,
        &all_blocks,
        q_len,
        kv_len,
        start_pos,
        n_q_heads,
        n_kv_heads,
        head_dim,
        1,
        kv_len,
        scale,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_sparse_case<B: Backend>(
    dev: &B,
    ops: &SharedSparseAttnOps<B>,
    seed: u64,
    q_len: usize,
    kv_len: usize,
    start_pos: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    top_k_blocks: usize,
    assert_dense_when_full: bool,
) {
    let mut rng = SplitMix::new(seed);
    let q_f32 = rng.vec_bf16_rounded(q_len * n_q_heads * head_dim, 0.7);
    let k_f32 = rng.vec_bf16_rounded(kv_len * n_kv_heads * head_dim, 0.7);
    let v_f32 = rng.vec_bf16_rounded(kv_len * n_kv_heads * head_dim, 0.7);
    let num_blocks = kv_len.div_ceil(block_size);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let q_buf = dev.buffer_from_slice(&f32_to_bf16_bytes(&q_f32)).unwrap();
    let k_buf = dev.buffer_from_slice(&f32_to_bf16_bytes(&k_f32)).unwrap();
    let v_buf = dev.buffer_from_slice(&f32_to_bf16_bytes(&v_f32)).unwrap();
    let block_k_buf = dev
        .alloc_zeroed_buffer(
            (num_blocks * n_kv_heads * head_dim * 2).max(64),
            Placement::Host,
        )
        .unwrap();
    let indices_buf = dev
        .alloc_zeroed_buffer((q_len * top_k_blocks * 4).max(64), Placement::Host)
        .unwrap();
    let out_buf = dev
        .alloc_zeroed_buffer((q_len * n_q_heads * head_dim * 2).max(64), Placement::Host)
        .unwrap();

    let mut batch = dev.begin_batch().unwrap();
    ops.pool_block_keys_bf16(
        &mut batch,
        k_buf.view(),
        block_k_buf.view(),
        kv_len,
        n_kv_heads,
        head_dim,
        block_size,
    )
    .unwrap();
    batch.barrier().unwrap();
    ops.score_select_topk_blocks_bf16(
        &mut batch,
        q_buf.view(),
        block_k_buf.view(),
        indices_buf.view(),
        q_len,
        n_q_heads,
        n_kv_heads,
        head_dim,
        block_size,
        num_blocks,
        top_k_blocks,
        start_pos,
    )
    .unwrap();
    batch.barrier().unwrap();
    ops.sparse_block_gqa_bf16(
        &mut batch,
        q_buf.view(),
        k_buf.view(),
        v_buf.view(),
        indices_buf.view(),
        out_buf.view(),
        q_len,
        kv_len,
        start_pos,
        n_q_heads,
        n_kv_heads,
        head_dim,
        block_size,
        top_k_blocks,
        scale,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let got_block_k = read_bf16::<B>(&block_k_buf, num_blocks * n_kv_heads * head_dim);
    let ref_block_k = ref_pool_block_keys(&k_f32, kv_len, n_kv_heads, head_dim, block_size);
    let pool_diff = max_abs_diff(&got_block_k, &ref_block_k);
    assert!(
        pool_diff <= 1e-2,
        "pool_block_keys_bf16 mismatch (seed={seed}, kv_len={kv_len}, bs={block_size}): \
         {pool_diff}"
    );

    let got_indices = read_i32::<B>(&indices_buf, q_len * top_k_blocks);
    let ref_indices = ref_score_select_topk(
        &q_f32,
        &got_block_k,
        q_len,
        n_q_heads,
        n_kv_heads,
        head_dim,
        block_size,
        num_blocks,
        top_k_blocks,
        start_pos,
    );
    assert_eq!(
        got_indices, ref_indices,
        "score_select_topk_blocks_bf16 mismatch (seed={seed}, q_len={q_len}, \
         num_blocks={num_blocks}, top_k={top_k_blocks})"
    );

    // Every non-negative selected index must satisfy causal bound block_start <= start_pos + qi.
    for qi in 0..q_len {
        let max_pos = start_pos + qi;
        let expected_valid = num_blocks.min(max_pos / block_size + 1).min(top_k_blocks);
        for slot in 0..top_k_blocks {
            let blk = got_indices[qi * top_k_blocks + slot];
            if slot < expected_valid {
                assert!(blk >= 0 && (blk as usize) * block_size <= max_pos);
            } else {
                assert_eq!(blk, -1, "expected -1 in unused slot {slot} for qi={qi}");
            }
        }
    }

    let got_out = read_bf16::<B>(&out_buf, q_len * n_q_heads * head_dim);
    let ref_out = ref_sparse_block_gqa(
        &q_f32,
        &k_f32,
        &v_f32,
        &got_indices,
        q_len,
        kv_len,
        start_pos,
        n_q_heads,
        n_kv_heads,
        head_dim,
        block_size,
        top_k_blocks,
        scale,
    );
    let attn_diff = max_abs_diff(&got_out, &ref_out);
    assert!(
        attn_diff <= 1.5e-2,
        "sparse_block_gqa_bf16 mismatch (seed={seed}, q_len={q_len}, kv_len={kv_len}, gqa={}): \
         {attn_diff}",
        n_q_heads / n_kv_heads
    );

    if assert_dense_when_full {
        let dense_ref = ref_dense_causal_gqa(
            &q_f32, &k_f32, &v_f32, q_len, kv_len, start_pos, n_q_heads, n_kv_heads, head_dim,
            scale,
        );
        let dense_diff = max_abs_diff(&got_out, &dense_ref);
        assert!(
            dense_diff <= 1.5e-2,
            "full-block sparse GQA must match dense causal GQA: {dense_diff}"
        );
    }
}

fn run_tiebreak_and_edge_cases<B: Backend>(dev: &B, ops: &SharedSparseAttnOps<B>) {
    // 1. Exact tie-break test: all block keys identical (and negative dot -> ReLU == 0.0).
    // Lowest block indices [0, 1, 2] must win deterministically, followed by -1 padding.
    let q_len = 2;
    let n_q_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 32;
    let block_size = 4;
    let num_blocks = 5;
    let top_k_blocks = 4;
    let start_pos = 8; // qi=0 -> valid blocks 0..3 (3 blocks < top_k=4 -> [0, 1, 2, -1]);
    // qi=1 -> valid blocks 0..3 (max_pos=9 -> 9/4+1=3 -> [0, 1, 2, -1]).

    let q_f32 = vec![1.0_f32; q_len * n_q_heads * head_dim];
    let bk_f32 = vec![-0.5_f32; num_blocks * n_kv_heads * head_dim]; // dot < 0 -> relu == 0 for all blocks

    let q_buf = dev.buffer_from_slice(&f32_to_bf16_bytes(&q_f32)).unwrap();
    let bk_buf = dev.buffer_from_slice(&f32_to_bf16_bytes(&bk_f32)).unwrap();
    let idx_buf = dev
        .alloc_zeroed_buffer(q_len * top_k_blocks * 4, Placement::Host)
        .unwrap();

    let mut batch = dev.begin_batch().unwrap();
    ops.score_select_topk_blocks_bf16(
        &mut batch,
        q_buf.view(),
        bk_buf.view(),
        idx_buf.view(),
        q_len,
        n_q_heads,
        n_kv_heads,
        head_dim,
        block_size,
        num_blocks,
        top_k_blocks,
        start_pos,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let got = read_i32::<B>(&idx_buf, q_len * top_k_blocks);
    assert_eq!(got, vec![0, 1, 2, -1, 0, 1, 2, -1]);

    // 2. All -1 block indices -> sparse_block_gqa_bf16 produces exact zeros (no NaN).
    let k_buf = dev
        .buffer_from_slice(&f32_to_bf16_bytes(&vec![
            0.5_f32;
            8 * n_kv_heads * head_dim
        ]))
        .unwrap();
    let v_buf = dev
        .buffer_from_slice(&f32_to_bf16_bytes(&vec![
            1.25_f32;
            8 * n_kv_heads * head_dim
        ]))
        .unwrap();
    let neg_idx_buf = dev
        .buffer_from_slice(&i32_to_bytes(&vec![-1_i32; q_len * top_k_blocks]))
        .unwrap();
    let out_buf = dev
        .buffer_from_slice(&f32_to_bf16_bytes(&vec![
            9.0_f32;
            q_len * n_q_heads * head_dim
        ]))
        .unwrap();

    let mut batch = dev.begin_batch().unwrap();
    ops.sparse_block_gqa_bf16(
        &mut batch,
        q_buf.view(),
        k_buf.view(),
        v_buf.view(),
        neg_idx_buf.view(),
        out_buf.view(),
        q_len,
        8,
        0,
        n_q_heads,
        n_kv_heads,
        head_dim,
        block_size,
        top_k_blocks,
        1.0 / (head_dim as f32).sqrt(),
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let zeros = read_bf16::<B>(&out_buf, q_len * n_q_heads * head_dim);
    assert!(
        zeros.iter().all(|&x| x == 0.0),
        "expected clean zeros for all -1 blocks"
    );

    // 3. Invalid argument guards.
    let mut batch = dev.begin_batch().unwrap();
    assert!(matches!(
        ops.pool_block_keys_bf16(&mut batch, k_buf.view(), bk_buf.view(), 0, 2, 32, 4),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        ops.score_select_topk_blocks_bf16(
            &mut batch,
            q_buf.view(),
            bk_buf.view(),
            idx_buf.view(),
            1,
            5,
            2,
            32,
            4,
            4,
            2,
            0,
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        ops.score_select_topk_blocks_bf16(
            &mut batch,
            q_buf.view(),
            bk_buf.view(),
            idx_buf.view(),
            1,
            4,
            2,
            32,
            4,
            4,
            SPARSE_ATTN_MAX_TOP_K + 1,
            0,
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        ops.sparse_block_gqa_bf16(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            neg_idx_buf.view(),
            out_buf.view(),
            1,
            8,
            0,
            4,
            2,
            SPARSE_ATTN_MAX_HEAD_DIM + 1,
            4,
            2,
            0.125,
        ),
        Err(BackendError::InvalidArgs { .. })
    ));
}

fn run_full_matrix<B: Backend>(dev: &B, ops: &SharedSparseAttnOps<B>) {
    // Partial tail block (19 % 4 == 3), top_k < num_blocks, GQA ratio = 4.
    run_sparse_case(dev, ops, 101, 5, 19, 14, 8, 2, 64, 4, 3, false);

    // Partial tail block of 1 token (17 % 16 == 1), top_k > num_blocks (padded -1), matches dense!
    run_sparse_case(dev, ops, 202, 4, 17, 13, 6, 2, 48, 16, 5, true);

    // GQA ratio = 6 (> 4 warps per TG -> tests heads_per_kv_chunks = 2), non-multiple-of-4
    // head_dim=30.
    run_sparse_case(dev, ops, 303, 3, 25, 22, 12, 2, 30, 8, 2, false);

    // Prefill from start_pos = 0: exercises strict causal block masking across early queries.
    run_sparse_case(dev, ops, 404, 14, 14, 0, 4, 2, 128, 4, 4, true);

    // Single-token decode with larger block_size = 16 and 9 blocks, top_k = 3.
    run_sparse_case(dev, ops, 505, 1, 135, 134, 8, 2, 64, 16, 3, false);

    run_tiebreak_and_edge_cases(dev, ops);
}

#[cfg(feature = "cpu")]
#[test]
fn sparse_attn_cpu_parity() {
    let dev = tensa_cpu::CpuContext::new();
    let lib = tensa_ops::CpuOpsLibrary::load();
    let ops = SharedSparseAttnOps::<tensa_cpu::CpuContext>::from_library(lib.library())
        .expect("SharedSparseAttnOps CPU");
    run_full_matrix(&dev, &ops);
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn sparse_attn_metal_parity() {
    use std::sync::Arc;
    let ctx = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
    let lib =
        tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&ctx)).expect("metal SharedOpsLibrary");
    let ops = SharedSparseAttnOps::<tensa_metal::MetalContext>::from_library(lib.library())
        .expect("SharedSparseAttnOps Metal");
    run_full_matrix(ctx.as_ref(), &ops);
}

#[cfg(feature = "cuda")]
#[test]
fn sparse_attn_cuda_parity() {
    use std::sync::Arc;
    let Ok(ctx) = tensa_cuda::CudaContext::with_ordinal(0) else {
        return;
    };
    let ctx = Arc::new(ctx);
    let lib =
        tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&ctx)).expect("cuda SharedOpsLibrary");
    let ops = SharedSparseAttnOps::<tensa_cuda::CudaContext>::from_library(lib.library())
        .expect("SharedSparseAttnOps CUDA");
    run_full_matrix(ctx.as_ref(), &ops);
}
