//! V4-P2 (`clade:DES-477`) lossless stochastic multi-branch tree verification (`W <= 8`)
//! statistical exactness & parity tests (`gpu_tree_verify_sample_w8_native`).

#![cfg(target_os = "macos")]

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{
    Backend, BatchedSampleSlotDesc, CommandList, DeviceBuffer, Placement, Qwen4Kernels,
    SpecTreeSampleW8,
};

fn exact_softmax_probs(logits: &[f32], inv_temp: f32) -> Vec<f64> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&v| f64::from(((v - max_v) * inv_temp).exp()))
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.into_iter().map(|w| w / sum).collect()
}

#[test]
fn test_should_preserve_exact_target_distribution_on_multi_branch_tree_w8() {
    let ctx = MetalContext::open().expect("open Metal context");
    let pipes = Qwen4Kernels::load(&ctx).expect("load Qwen4Kernels");
    assert!(
        pipes.has_tree_verify_sample(),
        "gpu_tree_verify_sample_w8_native must load on Metal 3/4/4.1"
    );

    // 4-node tree with diverse shapes:
    // - Node 0: 3 children covering top-3 bimodal+tail tokens (high accept ~0.85)
    // - Node 1: 2 children covering tokens 0 & 4 (medium accept ~0.55)
    // - Node 2: 1 child covering a rare token (low accept ~0.04, tests complement dominance)
    // - Node 3: 0 children (leaf node, pure Gumbel-Max bonus draw)
    let width = 4_usize;
    let vocab = 64_usize;
    let inv_temp = 1.0_f32 / 0.8_f32;

    let mut logits_f32 = vec![vec![-4.0_f32; vocab]; width];
    // Node 0: skewed 5-way distribution
    logits_f32[0][3] = 2.2;
    logits_f32[0][11] = 2.0;
    logits_f32[0][29] = 1.5;
    logits_f32[0][47] = 1.1;
    logits_f32[0][55] = 0.7;
    // Node 1: flat 4-way distribution
    for &t in &[0_usize, 4, 9, 17] {
        logits_f32[1][t] = 2.5;
    }
    // Node 2: sharp peak at 21 + rare child 7
    logits_f32[2][21] = 3.2;
    logits_f32[2][7] = 0.5;
    logits_f32[2][33] = 2.1;
    // Node 3: leaf node with 6 active modes
    for (i, &t) in [2_usize, 5, 13, 27, 41, 60].iter().enumerate() {
        logits_f32[3][t] = 2.4 - 0.25 * (i as f32);
    }

    let mut logits_bf16 = Vec::with_capacity(width * vocab);
    let mut target_probs = Vec::with_capacity(width);
    for row in &logits_f32 {
        let mut q_row = Vec::with_capacity(vocab);
        for &v in row {
            let b = bf16::from_f32(v);
            logits_bf16.push(b.to_bits());
            q_row.push(b.to_f32());
        }
        target_probs.push(exact_softmax_probs(&q_row, inv_temp));
    }

    let logits_buf = ctx
        .buffer_from_slice(&logits_bf16)
        .expect("upload logits_bf16");
    let mut slot_descs_buf = ctx
        .alloc_zeroed_buffer(
            width * std::mem::size_of::<BatchedSampleSlotDesc>(),
            Placement::Host,
        )
        .expect("alloc slot_descs");
    let out_tok_buf = ctx
        .alloc_zeroed_buffer(width * 4, Placement::Host)
        .expect("alloc out_tok");

    let mut params = SpecTreeSampleW8 {
        width: width as u32,
        v: vocab as u32,
        use_vocab_map: 0,
        stage_salt: 0x42,
        child_count: [0; 8],
        child_toks: [[u32::MAX; 8]; 8],
    };
    params.child_count[0] = 3;
    params.child_toks[0][..3].copy_from_slice(&[3, 11, 29]);
    params.child_count[1] = 2;
    params.child_toks[1][..2].copy_from_slice(&[0, 4]);
    params.child_count[2] = 1;
    params.child_toks[2][0] = 7;
    params.child_count[3] = 0;

    // 1. Greedy fallback parity (inv_temp = 0)
    let greedy_descs = [BatchedSampleSlotDesc::default(); 4];
    slot_descs_buf
        .write_slice(&greedy_descs)
        .expect("write greedy descs");
    let mut b0 = ctx.begin_batch().expect("begin greedy");
    pipes
        .tree_verify_sample_w8(
            &mut b0,
            logits_buf.view(),
            slot_descs_buf.view(),
            None,
            out_tok_buf.view(),
            params,
        )
        .expect("encode greedy");
    b0.commit_and_wait().expect("wait greedy");
    let mut greedy_out = [0_u32; 4];
    out_tok_buf.read_into(&mut greedy_out).expect("read greedy");
    assert_eq!(greedy_out, [3, 0, 21, 2], "greedy argmax parity mismatch");

    // 2. Statistical exactness over N = 12,000 independent Philox seeds (batched 500/submit)
    let trials = 12_000_usize;
    let mut counts = vec![vec![0_u64; vocab]; width];
    let mut rng = 0xCAFE_BABE_1234_5678_u64;
    let mut next_seed = || -> u32 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 32) as u32
    };

    // Pack 250 trials per GPU submission for fast execution (< 150 ms total!)
    let batch_trials = 250_usize;
    let mut batch_descs = ctx
        .alloc_zeroed_buffer(
            batch_trials * width * std::mem::size_of::<BatchedSampleSlotDesc>(),
            Placement::Host,
        )
        .expect("alloc batch_descs");
    let batch_out = ctx
        .alloc_zeroed_buffer(batch_trials * width * 4, Placement::Host)
        .expect("alloc batch_out");
    let mut host_descs = vec![BatchedSampleSlotDesc::default(); batch_trials * width];
    let mut host_out = vec![0_u32; batch_trials * width];
    let sd_stride = width * std::mem::size_of::<BatchedSampleSlotDesc>();

    for chunk_start in (0..trials).step_by(batch_trials) {
        let n_this = (trials - chunk_start).min(batch_trials);
        for d in &mut host_descs[..n_this * width] {
            *d = BatchedSampleSlotDesc {
                inv_temp,
                top_p: 1.0,
                min_p: 0.0,
                top_k: 0,
                rng_seed: next_seed(),
                ..BatchedSampleSlotDesc::default()
            };
        }
        batch_descs
            .write_slice(&host_descs[..n_this * width])
            .expect("write batch_descs");
        let mut batch = ctx.begin_concurrent_batch(true).expect("begin batch");
        for t in 0..n_this {
            pipes
                .tree_verify_sample_w8(
                    &mut batch,
                    logits_buf.view(),
                    batch_descs
                        .slice(t * sd_stride, sd_stride)
                        .expect("slice descs"),
                    None,
                    batch_out
                        .slice(t * width * 4, width * 4)
                        .expect("slice out"),
                    params,
                )
                .expect("encode trial");
        }
        batch.commit_and_wait().expect("wait batch");
        batch_out
            .read_into(&mut host_out[..n_this * width])
            .expect("read batch_out");
        for t in 0..n_this {
            for u in 0..width {
                let tok = host_out[t * width + u] as usize;
                assert!(tok < vocab, "sampled token {tok} out of range");
                counts[u][tok] += 1;
            }
        }
    }

    for u in 0..width {
        let mut tv = 0.0_f64;
        for v in 0..vocab {
            let emp = (counts[u][v] as f64) / (trials as f64);
            tv += (emp - target_probs[u][v]).abs();
        }
        tv *= 0.5;
        println!(
            "[V4-P2 StochTree Node {u} (m={})] TV_distance={tv:.5} (N={trials})",
            params.child_count[u]
        );
        assert!(
            tv < 0.02,
            "node {u} TV distance {tv:.5} exceeded 0.02 — distribution bias detected!"
        );
    }
}
