use std::sync::Arc;

use tensa_autograd::no_grad;
use tensa_cpu::CpuContext;
use tensa_tensor::Device;

use super::{trainer::compute_batched_listwise_loss, *};

fn tiny_cfg(qat_bits: Option<u32>) -> RerankerConfig {
    RerankerConfig {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        has_qk_norm: true,
        max_seq_len: 64,
        qat_bits,
        qat_group_size: 32,
        candidate_marker_token_id: Some(1),
    }
}

#[test]
fn test_should_parse_and_validate_reranker_jsonl() {
    let tmp = tempfile::tempdir().expect("tmp");
    let p = tmp.path().join("rerank.jsonl");
    let row = serde_json::json!({
        "context": "ctx",
        "query": "q1",
        "candidates": ["alpha", "beta", "gamma"],
        "gold_idx": 1,
        "base_scores": [0.1, 0.4, 0.2],
        "teacher_scores": [0.2, 2.5, 0.1]
    });
    std::fs::write(&p, format!("{row}\n")).expect("write");
    let cfg = tiny_cfg(None);
    let groups = load_reranker_jsonl(&p, None, &cfg).expect("load");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].slot_positions.len(), 3);
    assert_eq!(groups[0].gold_idx, 1);

    let bad_p = tmp.path().join("bad.jsonl");
    std::fs::write(
        &bad_p,
        "{\"query\":\"q\",\"candidates\":[\"a\",\"b\"],\"gold_idx\":5}\n",
    )
    .expect("write");
    assert!(load_reranker_jsonl(&bad_p, None, &cfg).is_err());
}

#[test]
fn test_should_train_reranker_forward_backward_export_and_reload_on_cpu() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let cfg = tiny_cfg(Some(4));
    let model = BidirectionalRerankerModel::new(&dev, cfg.clone()).expect("model");

    let recs = [
        RerankerGroupRecord {
            context: "math".to_owned(),
            query: "2+2".to_owned(),
            candidates: vec!["4".to_owned(), "5".to_owned(), "9".to_owned()],
            gold_idx: 0,
            base_scores: Some(vec![0.2, 0.1, -0.3]),
            teacher_scores: Some(vec![3.0, 0.2, -1.0]),
        },
        RerankerGroupRecord {
            context: "color".to_owned(),
            query: "sky".to_owned(),
            candidates: vec!["green".to_owned(), "blue".to_owned(), "iron".to_owned()],
            gold_idx: 1,
            base_scores: Some(vec![0.0, 0.3, -0.2]),
            teacher_scores: Some(vec![-0.5, 2.8, -0.8]),
        },
    ];
    let groups: Vec<TokenizedRerankerGroup> = recs
        .iter()
        .map(|r| {
            tokenize_reranker_group(r, None, cfg.vocab_size, cfg.max_seq_len, Some(1)).expect("tok")
        })
        .collect();

    let train_cfg = RerankerTrainConfig {
        epochs: 10,
        batch_size: 2,
        lr: 1.5e-2,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
        ce_weight: 1.0,
        teacher_kl_weight: 0.25,
        teacher_temperature: 1.5,
        base_score_weight: 0.1,
        head_lr_mult: 3.0,
        qat_start_frac: 0.5,
        warmup_frac: 0.1,
    };
    let trainer = RerankerTrainer::new(model, train_cfg).expect("trainer");
    let history = trainer.fit(&groups, Some(&groups), |_| {}).expect("fit");
    assert_eq!(history.len(), 10);
    let first = history.first().expect("first");
    let last = history.last().expect("last");
    assert!(
        last.train_loss < first.train_loss,
        "reranker loss must drop: first={first:?} last={last:?}"
    );

    // Export Safetensors and verify strict reload reproduces identical forward scores!
    let tmp = tempfile::tempdir().expect("tmp");
    let exp = trainer
        .model()
        .export_safetensors(tmp.path())
        .expect("export");
    assert!(exp.tensor_count > 0);
    assert!(tmp.path().join("reranker_config.json").is_file());

    let loaded_cfg: RerankerConfig = serde_json::from_str(
        &std::fs::read_to_string(tmp.path().join("reranker_config.json")).expect("cfg"),
    )
    .expect("parse cfg");
    let reloaded = BidirectionalRerankerModel::new(&dev, loaded_cfg).expect("new reloaded");
    let n_loaded = reloaded
        .load_safetensors_strict(tmp.path())
        .expect("reload");
    assert_eq!(n_loaded, exp.tensor_count);

    let orig_scores = no_grad(|| {
        trainer
            .model()
            .forward_group(&groups[0], 0.1)
            .expect("orig")
            .data()
            .to_vec_f32()
            .expect("vec")
    });
    let new_scores = no_grad(|| {
        reloaded
            .forward_group(&groups[0], 0.1)
            .expect("new")
            .data()
            .to_vec_f32()
            .expect("vec")
    });
    assert_eq!(orig_scores.len(), new_scores.len());
    for (a, b) in orig_scores.iter().zip(&new_scores) {
        assert!((a - b).abs() < 1e-5, "reload score mismatch: {a} vs {b}");
    }
}

#[test]
fn test_should_match_batched_and_unbatched_scores_across_variable_lengths_and_candidate_counts() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let cfg = tiny_cfg(None);
    let model = BidirectionalRerankerModel::new(&dev, cfg.clone()).expect("model");

    let recs = [
        RerankerGroupRecord {
            context: "short".to_owned(),
            query: "a".to_owned(),
            candidates: vec!["x".to_owned(), "yy".to_owned()],
            gold_idx: 0,
            base_scores: Some(vec![0.1, -0.2]),
            teacher_scores: Some(vec![1.5, 0.2]),
        },
        RerankerGroupRecord {
            context: "a much longer context sequence to exercise padding mask".to_owned(),
            query: "query text".to_owned(),
            candidates: vec![
                "first".to_owned(),
                "second".to_owned(),
                "third".to_owned(),
                "fourth".to_owned(),
            ],
            gold_idx: 2,
            base_scores: Some(vec![0.0, 0.2, 0.5, -0.1]),
            teacher_scores: Some(vec![0.1, 0.3, 2.2, -0.4]),
        },
    ];
    let groups: Vec<TokenizedRerankerGroup> = recs
        .iter()
        .map(|r| {
            tokenize_reranker_group(r, None, cfg.vocab_size, cfg.max_seq_len, Some(1)).expect("tok")
        })
        .collect();
    assert_ne!(groups[0].token_ids.len(), groups[1].token_ids.len());
    assert_ne!(
        groups[0].slot_positions.len(),
        groups[1].slot_positions.len()
    );

    let refs: Vec<&TokenizedRerankerGroup> = groups.iter().collect();
    let batched = no_grad(|| {
        model
            .forward_batch(&refs, 0.25)
            .expect("batched")
            .data()
            .to_vec_f32()
            .expect("vec")
    });
    let k_max = 4_usize;
    for (bi, g) in groups.iter().enumerate() {
        let single = no_grad(|| {
            model
                .forward_group(g, 0.25)
                .expect("single")
                .data()
                .to_vec_f32()
                .expect("vec")
        });
        for (ci, &s_val) in single.iter().enumerate() {
            let b_val = batched[bi * k_max + ci];
            assert!(
                (s_val - b_val).abs() < 1e-4,
                "batched vs single mismatch at group={bi} cand={ci}: {b_val} vs {s_val}"
            );
        }
    }

    // Verify batched backward produces finite gradients across variable-K groups
    let scores = model.forward_batch(&refs, 0.25).expect("fwd");
    let loss = compute_batched_listwise_loss(&scores, &refs, 1.0, 0.5, 1.5).expect("batched loss");
    loss.backward().expect("bwd");
    for (name, p) in model.named_parameters() {
        let grad = p
            .grad()
            .unwrap_or_else(|| panic!("missing grad for {name}"));
        let vals = grad.to_vec_f32().expect("grad vec");
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "non-finite grad in {name}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_train_batched_bf16_reranker_with_qat_on_metal_gpu() {
    let Ok(metal) = tensa_metal::MetalContext::new() else {
        return;
    };
    let dev = Device::new(Arc::new(metal)).expect("metal device");
    let cfg = tiny_cfg(Some(4));
    let model = BidirectionalRerankerModel::new(&dev, cfg.clone()).expect("model");
    let recs = [
        RerankerGroupRecord {
            context: "math".to_owned(),
            query: "2+2".to_owned(),
            candidates: vec!["4".to_owned(), "5".to_owned(), "9".to_owned()],
            gold_idx: 0,
            base_scores: Some(vec![0.2, 0.1, -0.3]),
            teacher_scores: Some(vec![3.0, 0.2, -1.0]),
        },
        RerankerGroupRecord {
            context: "color context longer".to_owned(),
            query: "sky".to_owned(),
            candidates: vec!["green".to_owned(), "blue".to_owned()],
            gold_idx: 1,
            base_scores: Some(vec![0.0, 0.3]),
            teacher_scores: Some(vec![-0.5, 2.8]),
        },
    ];
    let groups: Vec<TokenizedRerankerGroup> = recs
        .iter()
        .map(|r| {
            tokenize_reranker_group(r, None, cfg.vocab_size, cfg.max_seq_len, Some(1)).expect("tok")
        })
        .collect();
    let train_cfg = RerankerTrainConfig {
        epochs: 6,
        batch_size: 2,
        lr: 1.5e-2,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
        ce_weight: 1.0,
        teacher_kl_weight: 0.25,
        teacher_temperature: 1.5,
        base_score_weight: 0.1,
        head_lr_mult: 5.0,
        qat_start_frac: 0.5,
        warmup_frac: 0.1,
    };
    let trainer = RerankerTrainer::new(model, train_cfg).expect("trainer");
    let history = trainer.fit(&groups, Some(&groups), |_| {}).expect("fit");
    assert_eq!(history.len(), 6);
    let first = history.first().expect("first");
    let last = history.last().expect("last");
    assert!(first.train_loss.is_finite() && last.train_loss.is_finite());
    assert!(
        last.train_loss < first.train_loss,
        "Metal BF16 batched reranker loss must decrease: first={first:?} last={last:?}"
    );
}
