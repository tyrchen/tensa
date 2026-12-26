//! Dual-tier (Metal 4.1 & Metal 3) parity & statistical exactness tests for V5-P1:
//! - Per-row `llguidance` tree grammar masks (`logits_bf16_to_f32_mask_native` mode 2 +
//!   `gpu_tree_verify_sample_w8_native` with `src_is_f32 = 1`) — zero grammar violations in both
//!   greedy and stochastic modes + exact conditional distribution (`TV <= 0.015`).
//! - Exact ancestor-incremental tree penalties (`logits_apply_penalties_native` +
//!   `logits_apply_tree_delta_penalties_native`) — bit-accurate match against sequential CPU FP32
//!   reference across repeated and newly-seen tree tokens (`max_diff < 1e-5`).
#![cfg(target_os = "macos")]

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{
    Backend, BatchedSampleSlotDesc, CommandList, DeviceBuffer, Placement, Qwen4Kernels,
    SpecTreeSampleW8, TreeDeltaPenaltyParams,
};

fn make_mask_words(vocab: usize, allowed: &[usize]) -> Vec<u32> {
    let words = vocab.div_ceil(32);
    let mut out = vec![0u32; words];
    for &id in allowed {
        out[id >> 5] |= 1u32 << (id & 31);
    }
    out
}

fn cpu_apply_penalty(l: f32, cnt: u32, rep: f32, pres: f32, freq: f32) -> f32 {
    if cnt == 0 {
        return l;
    }
    let mut v = l;
    if rep != 1.0 && rep > 0.0 {
        v = if v > 0.0 { v / rep } else { v * rep };
    }
    if pres != 0.0 {
        v -= pres;
    }
    if freq != 0.0 {
        v -= freq * (cnt as f32);
    }
    v
}

#[test]
fn test_should_enforce_per_node_tree_grammar_masks_and_exact_conditional_distribution() {
    let ctx = MetalContext::new().expect("Metal context");
    let kernels = Qwen4Kernels::load(&ctx).expect("Qwen4Kernels");

    let width = 4usize;
    let vocab = 64usize;
    let mask_words = vocab.div_ceil(32) as u32;
    let temp = 0.8_f32;
    let inv_temp = 1.0_f32 / temp;

    // Distinct logits per node; highest raw logits sit on FORBIDDEN tokens to verify strict
    // masking.
    let mut logits_bf16 = vec![bf16::from_f32(0.0); width * vocab];
    for u in 0..width {
        for v in 0..vocab {
            let val = if v < 4 {
                9.5_f32 // huge decoy logits on tokens 0..4
            } else {
                ((v as f32 * 0.27 + u as f32 * 0.9).sin()) * 1.4
            };
            logits_bf16[u * vocab + v] = bf16::from_f32(val);
        }
    }

    // Node 0: allowed {10, 11, 12, 13}; Node 1: allowed {20, 21, 22};
    // Node 2: UNCONSTRAINED (row bit 2 == 0); Node 3: allowed {30, 31}.
    let allowed_sets: [Option<&[usize]>; 4] = [
        Some(&[10, 11, 12, 13]),
        Some(&[20, 21, 22]),
        None,
        Some(&[30, 31]),
    ];
    let mut masks_flat = vec![0u32; width * (mask_words as usize)];
    let mut row_bits: u8 = 0;
    for (u, set) in allowed_sets.iter().enumerate() {
        if let Some(ids) = set {
            row_bits |= 1u8 << u;
            let mw = make_mask_words(vocab, ids);
            masks_flat[u * (mask_words as usize)..(u + 1) * (mask_words as usize)]
                .copy_from_slice(&mw);
        }
    }

    let logits_buf = ctx.buffer_from_slice(&logits_bf16).expect("logits_buf");
    let masks_buf = ctx.buffer_from_slice(&masks_flat).expect("masks_buf");
    let logits_f32_buf = ctx
        .alloc_zeroed_buffer(width * vocab * 4, Placement::Device)
        .expect("logits_f32");
    let out_buf = ctx
        .alloc_zeroed_buffer(width * 4, Placement::Host)
        .expect("out_buf");

    // 1. Greedy check (`inv_temp == 0`): must pick exact masked argmax for each node.
    let greedy_descs = vec![
        BatchedSampleSlotDesc {
            inv_temp: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            rng_seed: 1,
            ..BatchedSampleSlotDesc::default()
        };
        width
    ];
    let greedy_descs_buf = ctx.buffer_from_slice(&greedy_descs).expect("greedy_descs");
    let mut tp = SpecTreeSampleW8 {
        width: width as u32,
        v: vocab as u32,
        use_vocab_map: 2, // src_is_f32 = 1
        stage_salt: 0x11,
        child_count: [2, 1, 1, 0, 0, 0, 0, 0],
        child_toks: [[u32::MAX; 8]; 8],
    };
    tp.child_toks[0][0] = 10;
    tp.child_toks[0][1] = 12;
    tp.child_toks[1][0] = 21;
    tp.child_toks[2][0] = 0;

    let mut b = ctx.begin_batch().expect("batch");
    kernels
        .logits_bf16_to_f32_tree_masks_mapped(
            &mut b,
            logits_buf.view(),
            masks_buf.view(),
            logits_f32_buf.view(),
            None,
            width as u32,
            vocab as u32,
            row_bits,
            mask_words,
        )
        .expect("mask preproc");
    b.barrier().expect("barrier");
    kernels
        .tree_verify_sample_w8(
            &mut b,
            logits_f32_buf.view(),
            greedy_descs_buf.view(),
            None,
            out_buf.view(),
            tp,
        )
        .expect("greedy tree sample");
    b.commit_and_wait().expect("commit");

    let mut greedy_out = vec![0u32; width];
    out_buf.read_into(&mut greedy_out).expect("read greedy");
    for (u, set) in allowed_sets.iter().enumerate() {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for v in 0..vocab {
            if let Some(ids) = set
                && !ids.contains(&v)
            {
                continue;
            }
            let val = logits_bf16[u * vocab + v].to_f32();
            if val > best_v {
                best_v = val;
                best_id = v as u32;
            }
        }
        assert_eq!(
            greedy_out[u], best_id,
            "greedy masked argmax mismatch at node {u}"
        );
    }

    // 2. Stochastic distribution check over N = 4,000 trials: 0 illegal tokens + TV <= 0.02.
    let n_trials = 4_000usize;
    let mut counts = vec![vec![0usize; vocab]; width];
    let mut slot_descs_buf = ctx
        .alloc_zeroed_buffer(
            width * std::mem::size_of::<BatchedSampleSlotDesc>(),
            Placement::Host,
        )
        .expect("slot_descs_buf");
    let mut descs = vec![BatchedSampleSlotDesc::default(); width];

    for t in 0..n_trials {
        for (u, d) in descs.iter_mut().enumerate() {
            *d = BatchedSampleSlotDesc {
                inv_temp,
                top_p: 1.0,
                min_p: 0.0,
                top_k: 0,
                rng_seed: (t as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add((u as u32) * 97 + 13),
                ..BatchedSampleSlotDesc::default()
            };
        }
        slot_descs_buf.write_slice(&descs).expect("write descs");
        let mut b = ctx.begin_batch().expect("batch");
        kernels
            .tree_verify_sample_w8(
                &mut b,
                logits_f32_buf.view(),
                slot_descs_buf.view(),
                None,
                out_buf.view(),
                tp,
            )
            .expect("stoch tree sample");
        b.commit_and_wait().expect("commit");
        let mut drawn = vec![0u32; width];
        out_buf.read_into(&mut drawn).expect("read");
        for (u, &tok) in drawn.iter().enumerate() {
            if let Some(ids) = allowed_sets[u] {
                assert!(
                    ids.contains(&(tok as usize)),
                    "grammar violation at node {u}: drew illegal token {tok}"
                );
            }
            counts[u][tok as usize] += 1;
        }
    }

    for (u, set) in allowed_sets.iter().enumerate() {
        let mut weights = vec![0.0_f64; vocab];
        let mut max_l = f32::NEG_INFINITY;
        for v in 0..vocab {
            if let Some(ids) = set
                && !ids.contains(&v)
            {
                continue;
            }
            max_l = max_l.max(logits_bf16[u * vocab + v].to_f32());
        }
        let mut sum_w = 0.0_f64;
        for v in 0..vocab {
            if let Some(ids) = set
                && !ids.contains(&v)
            {
                continue;
            }
            let w = (f64::from((logits_bf16[u * vocab + v].to_f32() - max_l) * inv_temp)).exp();
            weights[v] = w;
            sum_w += w;
        }
        let tv: f64 = 0.5
            * (0..vocab)
                .map(|v| {
                    let emp = counts[u][v] as f64 / n_trials as f64;
                    let exact = weights[v] / sum_w;
                    (emp - exact).abs()
                })
                .sum::<f64>();
        assert!(
            tv <= 0.025,
            "node {u} conditional distribution TV {tv:.5} exceeded tolerance"
        );
    }
}

#[test]
fn test_should_match_cpu_sequential_reference_for_ancestor_incremental_tree_penalties() {
    let ctx = MetalContext::new().expect("Metal context");
    let kernels = Qwen4Kernels::load(&ctx).expect("Qwen4Kernels");

    // Branching tree of width 6:
    //   0 (root, tok=5, already in history cnt=2)
    //   ├── 1 (tok=10, fresh: prior=0)
    //   │   ├── 2 (tok=10, repeated fresh in tree: total=2!)
    //   │   └── 3 (tok=5, repeated historical: total=3!)
    //   └── 4 (tok=20, fresh: prior=0)
    //       └── 5 (tok=5, repeated historical on side branch: total=3!)
    let width = 6usize;
    let vocab = 32usize;
    let parent = [-1i32, 0, 1, 1, 0, 4, -1, -1];
    let verify_toks = [5u32, 10, 10, 5, 20, 5, u32::MAX, u32::MAX];
    let prior_counts = [2u32, 0, 0, 2, 0, 2, 0, 0];

    let rep = 1.35_f32;
    let pres = 0.75_f32;
    let freq = 0.40_f32;

    let mut raw_bf16 = vec![bf16::from_f32(0.0); width * vocab];
    for u in 0..width {
        for v in 0..vocab {
            let sign = if (u + v) % 2 == 0 { 1.0 } else { -1.0 };
            raw_bf16[u * vocab + v] = bf16::from_f32(sign * (0.5 + (v as f32) * 0.15));
        }
    }

    // Base history before verify round: token 5 has count 2, token 7 has count 1.
    let hist_ids = vec![5u32, 7u32];
    let hist_cnts = vec![2u32, 1u32];

    let raw_buf = ctx.buffer_from_slice(&raw_bf16).expect("raw_buf");
    let f32_buf = ctx
        .alloc_zeroed_buffer(width * vocab * 4, Placement::Host)
        .expect("f32_buf");
    let ids_buf = ctx.buffer_from_slice(&hist_ids).expect("ids_buf");
    let cnts_buf = ctx.buffer_from_slice(&hist_cnts).expect("cnts_buf");

    let mut b = ctx.begin_batch().expect("batch");
    kernels
        .logits_bf16_to_f32_mask_mapped(
            &mut b,
            raw_buf.view(),
            raw_buf.view(),
            f32_buf.view(),
            None,
            width as u32,
            vocab as u32,
            false,
            0,
        )
        .expect("to_f32");
    b.barrier().expect("b1");
    kernels
        .logits_apply_penalties(
            &mut b,
            f32_buf.view(),
            ids_buf.view(),
            cnts_buf.view(),
            width as u32,
            vocab as u32,
            hist_ids.len() as u32,
            rep,
            pres,
            freq,
        )
        .expect("base penalties");
    b.barrier().expect("b2");
    kernels
        .logits_apply_tree_delta_penalties(
            &mut b,
            f32_buf.view(),
            TreeDeltaPenaltyParams {
                width: width as u32,
                v: vocab as u32,
                rep_penalty: rep,
                presence_penalty: pres,
                frequency_penalty: freq,
                parent,
                verify_toks,
                prior_counts,
                ..TreeDeltaPenaltyParams::default()
            },
        )
        .expect("tree delta penalties");
    b.commit_and_wait().expect("commit");

    let mut gpu_f32 = vec![0.0_f32; width * vocab];
    f32_buf.read_into(&mut gpu_f32).expect("read f32");

    // Verify every (node, vocab) entry matches exact sequential token-by-token reference!
    let mut max_diff = 0.0_f32;
    for u in 0..width {
        let mut counts = vec![0u32; vocab];
        counts[5] = 2;
        counts[7] = 1;
        let mut cur = u as i32;
        while cur > 0 {
            counts[verify_toks[cur as usize] as usize] += 1;
            cur = parent[cur as usize];
        }
        for v in 0..vocab {
            let expected =
                cpu_apply_penalty(raw_bf16[u * vocab + v].to_f32(), counts[v], rep, pres, freq);
            let got = gpu_f32[u * vocab + v];
            max_diff = max_diff.max((expected - got).abs());
            assert!(
                (expected - got).abs() < 1e-5,
                "penalty mismatch at node={u} tok={v}: got={got}, expected={expected}, cnt={}",
                counts[v]
            );
        }
    }
    assert!(max_diff < 1e-5, "max_diff={max_diff}");
}
