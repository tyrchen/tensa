use std::path::{Path, PathBuf};

use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, QuantWeight, Qwen4Kernels};

use super::{DFlash2Config, DFlash2DepthModel, DFlash2Model, DFlash2WeightFormat};
use crate::engine::{DefaultBackend, config::TextConfig, model::LinearWeight};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn quant_bf16_vec(vals: &[f32]) -> Vec<f32> {
    vals.iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect()
}

fn write_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0_usize;
    for (name, shape, data) in tensors {
        let end = offset + data.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap_or_default();
    let mut file = Vec::with_capacity(8 + header_bytes.len() + offset);
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    for (_, _, data) in tensors {
        file.extend_from_slice(data);
    }
    std::fs::write(path, file).expect("write model.safetensors");
}

#[test]
fn test_should_select_dflash2_depth_via_dinkelbach_renewal_reward() {
    let mut dm = DFlash2DepthModel::new(DFlash2WeightFormat::Mxfp4);
    // Simulate M5 Pro verify cost curve: v(j) = 11.0 + 1.5*j
    for _ in 0..8 {
        dm.observe_verify(1, 1, 12.5);
        dm.observe_verify(4, 3, 17.0);
        dm.observe_verify(7, 5, 21.5);
    }
    // High-confidence coding sequence should choose deep block (>= 5)
    let hi_probs = [0.96, 0.94, 0.92, 0.90, 0.88, 0.85, 0.80];
    let j_hi = dm.choose_depth(&hi_probs, 1, 1.0, 1.2);
    assert!(
        j_hi >= 5,
        "high-confidence code should pick j>=5, got {j_hi}"
    );

    // Low-confidence sequence should clip early (<= 2)
    let lo_probs = [0.35, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10];
    let j_lo = dm.choose_depth(&lo_probs, 1, 1.0, 1.2);
    assert!(
        j_lo <= 2,
        "low-confidence text should clip to j<=2, got {j_lo}"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::expect_used)]
fn test_should_load_and_propose_dflash2_across_bf16_q8_q4_and_mxfp4() {
    let h = 128_usize;
    let inter = 256_usize;
    let num_layers = 2_usize;
    let nq = 4_usize;
    let nk = 2_usize;
    let hd = 32_usize;
    let q_dim = nq * hd;
    let kv_dim = nk * hd;
    let vocab = 256_usize;
    let block_size = 4_usize;
    let window = 16_usize;
    let ks = 2_usize;
    let gs = 32_usize;
    let groups = h / gs;
    let dyn_dim = 2 * ks * groups;
    let rank = 64_usize;
    let top_k = 8_usize;
    let target_layers = [1_usize, 5_usize];
    let concat_dim = target_layers.len() * h;

    let dir = std::env::temp_dir().join(format!(
        "tensa-dflash2-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());

    let cfg_json = serde_json::json!({
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": nq,
        "num_key_value_heads": nk,
        "head_dim": hd,
        "vocab_size": vocab,
        "block_size": block_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "dflash_config": {
            "target_layer_ids": target_layers,
            "mask_token_id": 7,
            "sliding_window": window,
            "conv_kernel_size": ks,
            "conv_group_size": gs,
            "selector_rank": rank,
            "selector_top_k": top_k,
            "is_causal": false
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).expect("serialize config"),
    )
    .expect("write config.json");

    let mut rng = 0x5EED_DF1A_5402_0001_u64;
    let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((rng >> 40) as f32) / ((1_u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    };

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_t = |name: &str, shape: Vec<usize>, vals: &[f32]| {
        tensors.push((name.to_owned(), shape, bf16_bytes(vals)));
    };

    push_t(
        "fc.weight",
        vec![h, concat_dim],
        &rand_vec(h * concat_dim, 0.15),
    );
    push_t("hidden_norm.weight", vec![h], &vec![1.0_f32; h]);
    push_t("norm.weight", vec![h], &vec![1.0_f32; h]);
    push_t(
        "candidate_selector.hidden_projection.weight",
        vec![rank, h],
        &rand_vec(rank * h, 0.15),
    );
    push_t(
        "candidate_selector.predecessor_codebook",
        vec![vocab, rank],
        &rand_vec(vocab * rank, 0.2),
    );
    push_t(
        "candidate_selector.successor_codebook",
        vec![vocab, rank],
        &rand_vec(vocab * rank, 0.2),
    );

    for l in 0..num_layers {
        let p = |s: &str| format!("layers.{l}.{s}");
        push_t(&p("input_layernorm.weight"), vec![h], &vec![1.0_f32; h]);
        push_t(
            &p("post_attention_layernorm.weight"),
            vec![h],
            &vec![1.0_f32; h],
        );
        push_t(
            &p("attention_conv.base_kernel"),
            vec![2, ks, h],
            &rand_vec(2 * ks * h, 0.1),
        );
        push_t(
            &p("attention_conv.kernel_projection.weight"),
            vec![dyn_dim, h],
            &rand_vec(dyn_dim * h, 0.1),
        );
        push_t(
            &p("mlp_conv.base_kernel"),
            vec![2, ks, h],
            &rand_vec(2 * ks * h, 0.1),
        );
        push_t(
            &p("mlp_conv.kernel_projection.weight"),
            vec![dyn_dim, h],
            &rand_vec(dyn_dim * h, 0.1),
        );
        push_t(
            &p("self_attn.q_proj.weight"),
            vec![q_dim, h],
            &rand_vec(q_dim * h, 0.15),
        );
        push_t(
            &p("self_attn.k_proj.weight"),
            vec![kv_dim, h],
            &rand_vec(kv_dim * h, 0.15),
        );
        push_t(
            &p("self_attn.v_proj.weight"),
            vec![kv_dim, h],
            &rand_vec(kv_dim * h, 0.15),
        );
        push_t(
            &p("self_attn.o_proj.weight"),
            vec![h, q_dim],
            &rand_vec(h * q_dim, 0.15),
        );
        push_t(&p("self_attn.q_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
        push_t(&p("self_attn.k_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
        push_t(
            &p("mlp.gate_proj.weight"),
            vec![inter, h],
            &rand_vec(inter * h, 0.15),
        );
        push_t(
            &p("mlp.up_proj.weight"),
            vec![inter, h],
            &rand_vec(inter * h, 0.15),
        );
        push_t(
            &p("mlp.down_proj.weight"),
            vec![h, inter],
            &rand_vec(h * inter, 0.15),
        );
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, s, b)| (n.as_str(), s.clone(), b.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed);

    // Build matching synthetic target TextConfig + mismatch validation test
    let mut tc: TextConfig = serde_json::from_value(serde_json::json!({
        "hidden_size": h,
        "num_hidden_layers": 10,
        "vocab_size": vocab,
        "num_attention_heads": nq,
        "num_key_value_heads": nk,
        "head_dim": hd,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "rms_norm_eps": 1e-6,
        "hc_count": 4,
        "hc_lowrank_dim": 64
    }))
    .expect("parse synthetic TextConfig");
    let parsed = DFlash2Config::from_dir(&dir, &tc).expect("valid DFlash2Config");
    assert_eq!(parsed.target_layer_ids, target_layers);

    // Verify mismatched hidden_size is rejected cleanly
    let mut bad_tc = tc.clone();
    bad_tc.hidden_size = 256;
    assert!(
        DFlash2Config::from_dir(&dir, &bad_tc).is_err(),
        "mismatched hidden_size must fail DFlash2Config::from_dir"
    );
    tc.hidden_size = h as u32;

    // Open real GPU backend + kernels (skip cleanly on GPU-less Linux CI runners)
    let Ok(ctx) = DefaultBackend::open() else {
        return;
    };
    let pipes = Qwen4Kernels::load(&ctx).expect("load Qwen4Kernels");
    assert!(pipes.has_dflash2(), "DFlash2 kernels must be loaded");

    // Build strong-signal lm_head (row `t` strongly aligned with distinct directions so
    // quantized formats preserve top-1 determinism cleanly).
    let lm_w_f32 = quant_bf16_vec(&rand_vec(vocab * h, 0.4));
    let lm_w_bytes = bf16_bytes(&lm_w_f32);
    let lm_qw =
        QuantWeight::from_bf16_bytes(&ctx, &lm_w_bytes, vocab, h, 8, 64).expect("quantize lm_head");
    let lm_head = LinearWeight::Raw(lm_qw);

    let mask_emb = rand_vec(h, 0.3);
    let anchor_emb = rand_vec(h, 0.3);
    let ctx_rows_step1 = rand_vec(6 * concat_dim, 0.25);
    let ctx_rows_step2 = rand_vec(3 * concat_dim, 0.25);

    let mut proposals_by_fmt = Vec::new();
    for fmt in [
        DFlash2WeightFormat::Bf16,
        DFlash2WeightFormat::Q8Affine,
        DFlash2WeightFormat::Q4Affine,
        DFlash2WeightFormat::Mxfp4,
    ] {
        let model =
            DFlash2Model::load(&ctx, &dir, &tc, mask_emb.clone(), fmt).expect("load DFlash2Model");
        assert!(model.weight_bytes > 0);
        let mut sess = model.new_session(&ctx, vocab as u32).expect("new_session");
        sess.push_captured_flat(&ctx_rows_step1)
            .expect("push step 1");
        let p1 = model
            .propose_with_sampling(
                &ctx,
                &pipes,
                &mut sess,
                11,
                &anchor_emb,
                &lm_head,
                None,
                3,
                crate::engine::mtp::SamplingConfig::default(),
                0,
                |_| Ok(()),
            )
            .expect("propose step 1");
        assert!(!p1.is_empty() && p1.len() <= 3);
        assert!(p1.iter().all(|&t| (t as usize) < vocab));

        sess.observe_verify(p1.len(), p1.len(), 12.0);
        sess.push_captured_flat(&ctx_rows_step2)
            .expect("push step 2");
        let p2 = model
            .propose_with_sampling(
                &ctx,
                &pipes,
                &mut sess,
                p1[0],
                &anchor_emb,
                &lm_head,
                None,
                3,
                crate::engine::mtp::SamplingConfig::default(),
                0,
                |_| Ok(()),
            )
            .expect("propose step 2");
        assert!(!p2.is_empty() && p2.len() <= 3);
        assert!(p2.iter().all(|&t| (t as usize) < vocab));
        assert_eq!(model.stats().calls, 2);
        assert_eq!(model.stats().ingest_tokens, 9);
        proposals_by_fmt.push((fmt, p1, p2));
    }

    // Q8Affine must match BF16 proposals identically on both steps!
    assert_eq!(
        proposals_by_fmt[0].1, proposals_by_fmt[1].1,
        "Q8Affine step 1 must match BF16 reference"
    );
    assert_eq!(
        proposals_by_fmt[0].2, proposals_by_fmt[1].2,
        "Q8Affine step 2 must match BF16 reference"
    );

    // Verify bidirectional full-width backbone + single-sync `encode_propose_into` (greedy &
    // stochastic sparse `q` distribution normalization).
    let bf16_model = DFlash2Model::load(&ctx, &dir, &tc, mask_emb, DFlash2WeightFormat::Bf16)
        .expect("load BF16 DFlash2Model");
    assert!(!bf16_model.config().is_causal);
    assert_eq!(bf16_model.backbone_len(1), block_size as u32);
    assert_eq!(bf16_model.backbone_len(2), block_size as u32);
    assert_eq!(bf16_model.backbone_len(3), block_size as u32);
    if !bf16_model.has_gpu_selector() {
        return;
    }

    // Proposing drafts=2 vs drafts=3 on bidirectional block_size=4 must produce identical
    // prefix tokens because the 5-layer backbone runs at full `block_size=4`.
    let mut s_full = bf16_model
        .new_session(&ctx, vocab as u32)
        .expect("session full");
    s_full
        .push_captured_flat(&ctx_rows_step1)
        .expect("push full");
    let ids_full = ctx
        .alloc_zeroed_buffer(block_size * 4, tensa_qwen4_backend::Placement::Host)
        .expect("ids full");
    let mut b_full = ctx
        .begin(tensa_qwen4_backend::BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })
        .expect("batch full");
    bf16_model
        .encode_propose_into(
            &ctx,
            &pipes,
            &mut b_full,
            &mut s_full,
            11,
            &anchor_emb,
            &lm_head,
            None,
            Some(ids_full.view()),
            3,
            crate::engine::mtp::SamplingConfig::default(),
            0,
        )
        .expect("encode full");
    b_full.commit_and_wait().expect("wait full");
    let mut v_full = vec![0_i32; 4];
    ids_full.read_into(&mut v_full).expect("read full");
    assert_eq!(v_full[0], 11);

    let mut s_sub = bf16_model
        .new_session(&ctx, vocab as u32)
        .expect("session sub");
    s_sub.push_captured_flat(&ctx_rows_step1).expect("push sub");
    let ids_sub = ctx
        .alloc_zeroed_buffer(block_size * 4, tensa_qwen4_backend::Placement::Host)
        .expect("ids sub");
    let mut b_sub = ctx
        .begin(tensa_qwen4_backend::BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })
        .expect("batch sub");
    bf16_model
        .encode_propose_into(
            &ctx,
            &pipes,
            &mut b_sub,
            &mut s_sub,
            11,
            &anchor_emb,
            &lm_head,
            None,
            Some(ids_sub.view()),
            2,
            crate::engine::mtp::SamplingConfig::default(),
            0,
        )
        .expect("encode sub");
    b_sub.commit_and_wait().expect("wait sub");
    let mut v_sub = vec![0_i32; 3];
    ids_sub.read_into(&mut v_sub).expect("read sub");
    assert_eq!(
        &v_sub[..3],
        &v_full[..3],
        "bidirectional DFlash2 must produce identical prefix tokens regardless of drafts slice"
    );

    // Verify stochastic `walk_sampled` emits valid normalized sparse `q` distributions matching
    // `s_draft_ids` and `s_probs`!
    let mut s_stoch = bf16_model
        .new_session(&ctx, vocab as u32)
        .expect("session stoch");
    s_stoch
        .push_captured_flat(&ctx_rows_step1)
        .expect("push stoch");
    let ids_stoch = ctx
        .alloc_zeroed_buffer(block_size * 4, tensa_qwen4_backend::Placement::Host)
        .expect("ids stoch");
    let mut b_stoch = ctx
        .begin(tensa_qwen4_backend::BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        })
        .expect("batch stoch");
    let stoch_cfg = crate::engine::mtp::SamplingConfig {
        temperature: 0.7,
        top_p: 0.9,
        min_p: 0.05,
        top_k: 12,
        ..crate::engine::mtp::SamplingConfig::default()
    };
    bf16_model
        .encode_propose_into(
            &ctx,
            &pipes,
            &mut b_stoch,
            &mut s_stoch,
            11,
            &anchor_emb,
            &lm_head,
            None,
            Some(ids_stoch.view()),
            3,
            stoch_cfg,
            0x1234_5678,
        )
        .expect("encode stoch");
    b_stoch.commit_and_wait().expect("wait stoch");
    let mut v_stoch = vec![0_i32; 4];
    ids_stoch.read_into(&mut v_stoch).expect("read v_stoch");
    let mut d_ids = vec![0_u32; 3];
    s_stoch
        .s_draft_ids
        .read_into(&mut d_ids)
        .expect("read d_ids");
    let mut probs = vec![0.0_f32; 3];
    s_stoch.s_probs.read_into(&mut probs).expect("read probs");
    let mut dist_raw = vec![[0_u32; 2]; 3 * super::DFLASH2_SPARSE_M];
    s_stoch
        .s_draft_dist
        .read_into(&mut dist_raw)
        .expect("read dist");
    assert_eq!(v_stoch[0], 11);
    for p in 0..3 {
        assert_eq!(v_stoch[1 + p].cast_unsigned(), d_ids[p]);
        let mut sum_q = 0.0_f32;
        let mut found_q = 0.0_f32;
        for m in 0..super::DFLASH2_SPARSE_M {
            let [tok, bits] = dist_raw[p * super::DFLASH2_SPARSE_M + m];
            if tok != u32::MAX {
                let qp = f32::from_bits(bits);
                assert!(qp > 0.0 && qp <= 1.0 + 1e-5);
                sum_q += qp;
                if tok == d_ids[p] {
                    found_q = qp;
                }
            }
        }
        assert!(
            (sum_q - 1.0).abs() < 1e-4,
            "sparse q sum at pos {p} must be 1.0, got {sum_q}"
        );
        assert!(
            found_q > 0.0 && found_q <= 1.0 + 1e-5,
            "chosen token {} missing from sparse q at pos {p}",
            d_ids[p]
        );
        assert!(
            probs[p] > 0.0 && probs[p] <= 1.0 + 1e-5,
            "intrinsic confidence prob out of bounds at pos {p}: {}",
            probs[p]
        );
    }
}

#[test]
fn test_should_build_best_first_tree_w8_and_walk_branches() {
    // 1. Confident lattice must degenerate to a zero-overhead linear chain!
    let mut cands = vec![0_u32; 4 * 16];
    let mut lps = vec![-1e30_f32; 4 * 16 * 16];
    for s in 0..4 {
        cands[s * 16] = (100 + s) as u32;
        cands[s * 16 + 1] = (200 + s) as u32;
        for p in 0..16 {
            lps[(s * 16 + p) * 16] = (0.95_f32).ln();
            lps[(s * 16 + p) * 16 + 1] = (0.05_f32).ln();
        }
    }
    let chain = super::build_best_first_tree_w8(42, &cands, &lps, 4, 2, 4);
    assert!(chain.is_chain());
    assert_eq!(chain.tokens, vec![42, 100, 101, 102, 103]);

    // 2. Ambiguous root (0.55 vs 0.45) must fork and lay out main path first!
    let mut lps2 = vec![-1e30_f32; 4 * 16 * 16];
    lps2[0] = (0.55_f32).ln();
    lps2[1] = (0.45_f32).ln();
    // Both root children have confident single continuations (0.90)
    lps2[16 * 16] = (0.90_f32).ln();
    lps2[(16 + 1) * 16 + 1] = (0.90_f32).ln();
    lps2[32 * 16] = (0.90_f32).ln();
    let tree = super::build_best_first_tree_w8(42, &cands, &lps2, 3, 2, 4);
    assert!(!tree.is_chain());
    assert_eq!(tree.width(), 5);
    // Main path 42 -> 100 -> 101 -> 102 occupies rows 0, 1, 2, 3 contiguously;
    // side branch 42 -> 200 occupies row 4 (parent == 0)!
    assert_eq!(tree.tokens[0], 42);
    assert_eq!(tree.tokens[1], 100);
    assert_eq!(tree.parent[1], 0);
    assert_eq!(tree.parent[2], 1);
    assert_eq!(tree.tokens[4], 200);
    assert_eq!(tree.parent[4], 0);
    assert_eq!(tree.depth[4], 1);
    assert_eq!(tree.anc_mask[4], (1 << 0) | (1 << 4));

    // Main-chain accept requires NO KV compaction!
    let preds_main = [100_u32, 101, 999, 0, 0];
    let (rows_m, bonus_m) = tree.walk(&preds_main);
    assert_eq!(rows_m, vec![0, 1, 2]);
    assert_eq!(bonus_m, 999);
    assert!(!tree.commit_meta(&rows_m).1);

    // Side-branch accept (42 -> 200, then bonus 777) flags KV compaction!
    let preds_side = [200_u32, 0, 0, 0, 777];
    let (rows_s, bonus_s) = tree.walk(&preds_side);
    assert_eq!(rows_s, vec![0, 4]);
    assert_eq!(bonus_s, 777);
    let (meta_s, needs_compact) = tree.commit_meta(&rows_s);
    assert!(needs_compact);
    assert_eq!(meta_s.accepted_len, 2);
    assert_eq!(&meta_s.accepted_rows[..2], &[0, 4]);
}

#[test]
fn test_should_run_concurrent_multi_slot_dflash2_proposals_without_cross_contamination() {
    let h = 128_usize;
    let inter = 256_usize;
    let num_layers = 2_usize;
    let nq = 4_usize;
    let nk = 2_usize;
    let hd = 32_usize;
    let q_dim = nq * hd;
    let kv_dim = nk * hd;
    let vocab = 256_usize;
    let block_size = 4_usize;
    let window = 16_usize;
    let ks = 2_usize;
    let gs = 32_usize;
    let dyn_dim = 2 * ks * (h / gs);
    let rank = 64_usize;
    let top_k = 8_usize;
    let target_layers = [1_usize, 5_usize];
    let concat_dim = target_layers.len() * h;

    let dir = std::env::temp_dir().join(format!(
        "tensa-dflash2-batched-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempDirGuard(dir.clone());

    let cfg_json = serde_json::json!({
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": nq,
        "num_key_value_heads": nk,
        "head_dim": hd,
        "vocab_size": vocab,
        "block_size": block_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "dflash_config": {
            "target_layer_ids": target_layers,
            "mask_token_id": 7,
            "sliding_window": window,
            "conv_kernel_size": ks,
            "conv_group_size": gs,
            "selector_rank": rank,
            "selector_top_k": top_k,
            "is_causal": true
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).expect("serialize"),
    )
    .expect("write config");

    let mut rng = 0xB47C_4ED0_0001_u64;
    let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((rng >> 40) as f32) / ((1_u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_t = |name: &str, shape: Vec<usize>, vals: &[f32]| {
        tensors.push((name.to_owned(), shape, bf16_bytes(vals)));
    };
    push_t(
        "fc.weight",
        vec![h, concat_dim],
        &rand_vec(h * concat_dim, 0.15),
    );
    push_t("hidden_norm.weight", vec![h], &vec![1.0_f32; h]);
    push_t("norm.weight", vec![h], &vec![1.0_f32; h]);
    push_t(
        "candidate_selector.hidden_projection.weight",
        vec![rank, h],
        &rand_vec(rank * h, 0.15),
    );
    push_t(
        "candidate_selector.predecessor_codebook",
        vec![vocab, rank],
        &rand_vec(vocab * rank, 0.2),
    );
    push_t(
        "candidate_selector.successor_codebook",
        vec![vocab, rank],
        &rand_vec(vocab * rank, 0.2),
    );
    for l in 0..num_layers {
        let p = |s: &str| format!("layers.{l}.{s}");
        push_t(&p("input_layernorm.weight"), vec![h], &vec![1.0_f32; h]);
        push_t(
            &p("post_attention_layernorm.weight"),
            vec![h],
            &vec![1.0_f32; h],
        );
        push_t(
            &p("attention_conv.base_kernel"),
            vec![2, ks, h],
            &rand_vec(2 * ks * h, 0.1),
        );
        push_t(
            &p("attention_conv.kernel_projection.weight"),
            vec![dyn_dim, h],
            &rand_vec(dyn_dim * h, 0.1),
        );
        push_t(
            &p("mlp_conv.base_kernel"),
            vec![2, ks, h],
            &rand_vec(2 * ks * h, 0.1),
        );
        push_t(
            &p("mlp_conv.kernel_projection.weight"),
            vec![dyn_dim, h],
            &rand_vec(dyn_dim * h, 0.1),
        );
        push_t(
            &p("self_attn.q_proj.weight"),
            vec![q_dim, h],
            &rand_vec(q_dim * h, 0.15),
        );
        push_t(
            &p("self_attn.k_proj.weight"),
            vec![kv_dim, h],
            &rand_vec(kv_dim * h, 0.15),
        );
        push_t(
            &p("self_attn.v_proj.weight"),
            vec![kv_dim, h],
            &rand_vec(kv_dim * h, 0.15),
        );
        push_t(
            &p("self_attn.o_proj.weight"),
            vec![h, q_dim],
            &rand_vec(h * q_dim, 0.15),
        );
        push_t(&p("self_attn.q_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
        push_t(&p("self_attn.k_norm.weight"), vec![hd], &vec![1.0_f32; hd]);
        push_t(
            &p("mlp.gate_proj.weight"),
            vec![inter, h],
            &rand_vec(inter * h, 0.15),
        );
        push_t(
            &p("mlp.up_proj.weight"),
            vec![inter, h],
            &rand_vec(inter * h, 0.15),
        );
        push_t(
            &p("mlp.down_proj.weight"),
            vec![h, inter],
            &rand_vec(h * inter, 0.15),
        );
    }
    let borrowed: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, s, b)| (n.as_str(), s.clone(), b.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &borrowed);

    let tc: TextConfig = serde_json::from_value(serde_json::json!({
        "hidden_size": h,
        "num_hidden_layers": 10,
        "vocab_size": vocab,
        "num_attention_heads": nq,
        "num_key_value_heads": nk,
        "head_dim": hd,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "rms_norm_eps": 1e-6,
        "hc_count": 4,
        "hc_lowrank_dim": 64
    }))
    .expect("parse TextConfig");

    let Ok(ctx) = DefaultBackend::open() else {
        return;
    };
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
    let lm_w = bf16_bytes(&quant_bf16_vec(&rand_vec(vocab * h, 0.4)));
    let lm_head = LinearWeight::Raw(
        QuantWeight::from_bf16_bytes(&ctx, &lm_w, vocab, h, 8, 64).expect("lm_head"),
    );
    let model = DFlash2Model::load(
        &ctx,
        &dir,
        &tc,
        rand_vec(h, 0.3),
        DFlash2WeightFormat::Mxfp4,
    )
    .expect("load DFlash2");

    // Create 4 distinct slots with distinct prompt features, anchors, and sampling configs.
    let slot_ctxs: Vec<Vec<f32>> = (0..4)
        .map(|i| rand_vec((3 + i) * concat_dim, 0.25))
        .collect();
    let slot_embs: Vec<Vec<f32>> = (0..4).map(|_| rand_vec(h, 0.3)).collect();
    let slot_anchors = [11_u32, 37, 89, 145];
    let slot_samps = [
        crate::engine::mtp::SamplingConfig::default(),
        crate::engine::mtp::SamplingConfig {
            temperature: 0.7,
            top_p: 0.9,
            ..crate::engine::mtp::SamplingConfig::default()
        },
        crate::engine::mtp::SamplingConfig::default(),
        crate::engine::mtp::SamplingConfig {
            temperature: 1.0,
            top_p: 0.95,
            ..crate::engine::mtp::SamplingConfig::default()
        },
    ];

    // 1. Solo reference runs (independent per slot)
    let mut solo_ids = Vec::new();
    for i in 0..4 {
        let mut s = model.new_session(&ctx, vocab as u32).expect("solo sess");
        s.push_captured_flat(&slot_ctxs[i]).expect("push");
        let mut b = ctx.begin_concurrent_batch(true).expect("batch");
        model
            .encode_propose_into(
                &ctx,
                &pipes,
                &mut b,
                &mut s,
                slot_anchors[i],
                &slot_embs[i],
                &lm_head,
                None,
                None,
                2,
                slot_samps[i],
                0x5000 + (i as u32),
            )
            .expect("solo encode");
        b.commit_and_wait().expect("wait");
        let mut ids = [0_u32; 2];
        s.s_draft_ids.read_into(&mut ids).expect("read");
        solo_ids.push(ids);
    }

    // 2. Concurrent B=4 batched run inside ONE shared GPU command buffer!
    let mut batched_sessions: Vec<_> = (0..4)
        .map(|i| {
            let mut s = model.new_session(&ctx, vocab as u32).expect("batch sess");
            s.push_captured_flat(&slot_ctxs[i]).expect("push");
            s
        })
        .collect();
    let mut b_all = ctx.begin_concurrent_batch(true).expect("shared batch");
    for (i, s) in batched_sessions.iter_mut().enumerate() {
        model
            .encode_propose_into(
                &ctx,
                &pipes,
                &mut b_all,
                s,
                slot_anchors[i],
                &slot_embs[i],
                &lm_head,
                None,
                None,
                2,
                slot_samps[i],
                0x5000 + (i as u32),
            )
            .expect("batched encode");
    }
    b_all.commit_and_wait().expect("wait shared");
    for (i, s) in batched_sessions.iter().enumerate() {
        let mut ids = [0_u32; 2];
        s.s_draft_ids.read_into(&mut ids).expect("read");
        assert_eq!(
            ids, solo_ids[i],
            "batched DFlash2 slot {i} diverged from solo reference (cross-slot contamination!)"
        );
    }
}

#[test]
fn test_should_adaptively_suspend_and_recover_batched_dflash2() {
    let mut ctrl = super::AdaptiveDFlash2Controller::new(None);
    assert_eq!(ctrl.choose_k(4, 2), 2);
    assert_eq!(ctrl.choose_k(1, 2), 0);
    assert_eq!(ctrl.choose_k(9, 2), 0);

    // Sustained high-entropy burst (0% acceptance at B=4) suspends Batched DFlash2.
    for _ in 0..20 {
        ctrl.observe(0, 8, 4, 25.0);
    }
    assert_eq!(ctrl.choose_k(4, 2), 0);
    assert!(ctrl.ewma_tps(4).is_some());
    // Independent bucket B=8 stays active until observed directly.
    assert_eq!(ctrl.choose_k(8, 2), 2);

    // After 31 more suspended calls (32 total), controller probes DFlash2 again.
    for _ in 0..30 {
        assert_eq!(ctrl.choose_k(4, 2), 0);
    }
    assert_eq!(ctrl.choose_k(4, 2), 2);
    // Strong probe acceptance re-enables Batched DFlash2 immediately.
    ctrl.observe(6, 8, 4, 22.0);
    assert_eq!(ctrl.choose_k(4, 2), 2);
    assert!(ctrl.ewma_accept(4) > 0.7);
}
