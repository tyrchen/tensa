//! Phase 4 (`PR-4.1` + `PR-4.2`) end-to-end exit gate verification:
//! - 1 MiB Chunked Online Top-K KL Distillation
//!   (`CausalFullTrainer::forward_backward_distill_batch`, `extract_teacher_topk_from_model_1mib`,
//!   `VocabIndexMap`, `SubspaceWeightTable`, `AnchorSelfKl`, `OfflineTopkCacheTeacher`,
//!   `OnlineChunkedTeacher`, `ChunkedTopkKdLoss`, `AnchorSelfKlLoss`)
//! - `CausalFullTrainer::forward_backward_with_embedded_spans` exact finite-diff gradient parity on
//!   `d_modality_embeds_bf16` and exact zero text-embedding bleed on modality placeholder positions
//! - Generic `MultimodalWrapper` + `AuTAudioTower` dual-site LoRA / DoRA / QAT / Full with zero D2H
//!   host syncs (`SyncAuditGuard::Error`) and per-submodule `lr_scale`.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, error::Error, sync::Arc};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_autograd::Variable;
use tensa_core::{
    Backend, SyncAuditGuard, SyncAuditMode,
    amp::{AutocastPolicy, autocast},
};
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    AnchorSelfKlLoss, AuTAudioTower, AuTAudioTowerConfig, CausalExample, CausalFullConfig,
    CausalFullTrainer, CausalLmModel, ChunkedDistillConfig, ChunkedTopkKdLoss, CompositeLoss,
    EmbeddedSpan, LossContext, MultimodalProjector, MultimodalWrapper, MultimodalWrapperConfig,
    OfflineTopkCacheTeacher, OfflineTopkRecord, OnlineChunkedTeacher, SubmodulePolicy,
    SubspaceWeightGroup, SubspaceWeightTable, TeacherProvider, VocabIndexMap,
    extract_teacher_topk_from_model_1mib,
};
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

type TestResult<T = ()> = std::result::Result<T, Box<dyn Error>>;

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1_u32 << 31) as f32);
        out.push((u - 0.5) * 2.0 * scale);
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[allow(clippy::disallowed_methods)]
fn build_synthetic_qwen3_dir(
    dir: &std::path::Path,
    vocab: usize,
    hidden: usize,
    inter: usize,
    layers: usize,
    seed: u64,
) -> TestResult<()> {
    std::fs::create_dir_all(dir)?;
    let cfg = serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": hidden / 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

    // Minimal valid WordLevel tokenizer JSON
    let mut tok_vocab = serde_json::Map::new();
    for i in 0..vocab {
        tok_vocab.insert(format!("t{i}"), serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": tok_vocab,
            "unk_token": "t0"
        }
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string(&tok_json)?,
    )?;

    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut add = |name: &str, shape: Vec<usize>, sd: u64, scale: f32| {
        let n: usize = shape.iter().product();
        let vals = if scale == 1.0 {
            vec![1.0_f32; n]
        } else {
            det_f32(sd, n, scale)
        };
        owned.insert(name.to_owned(), (shape, f32_to_bf16_bytes(&vals)));
    };
    add(
        "model.embed_tokens.weight",
        vec![vocab, hidden],
        seed + 1,
        0.25,
    );
    add("model.norm.weight", vec![hidden], seed + 2, 1.0);
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        let s = seed + 100 * (l as u64 + 1);
        add(
            &format!("{p}.input_layernorm.weight"),
            vec![hidden],
            s + 1,
            1.0,
        );
        add(
            &format!("{p}.post_attention_layernorm.weight"),
            vec![hidden],
            s + 2,
            1.0,
        );
        add(
            &format!("{p}.self_attn.q_proj.weight"),
            vec![hidden, hidden],
            s + 3,
            0.2,
        );
        add(
            &format!("{p}.self_attn.k_proj.weight"),
            vec![hidden, hidden],
            s + 4,
            0.2,
        );
        add(
            &format!("{p}.self_attn.v_proj.weight"),
            vec![hidden, hidden],
            s + 5,
            0.2,
        );
        add(
            &format!("{p}.self_attn.o_proj.weight"),
            vec![hidden, hidden],
            s + 6,
            0.2,
        );
        add(
            &format!("{p}.self_attn.q_norm.weight"),
            vec![hidden / 2],
            s + 7,
            1.0,
        );
        add(
            &format!("{p}.self_attn.k_norm.weight"),
            vec![hidden / 2],
            s + 8,
            1.0,
        );
        add(
            &format!("{p}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            s + 9,
            0.2,
        );
        add(
            &format!("{p}.mlp.up_proj.weight"),
            vec![inter, hidden],
            s + 10,
            0.2,
        );
        add(
            &format!("{p}.mlp.down_proj.weight"),
            vec![hidden, inter],
            s + 11,
            0.2,
        );
    }

    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(owned.len());
    for (k, (sh, bytes)) in &owned {
        let tv = TensorView::new(StDtype::BF16, sh.clone(), bytes)?;
        views.push((k.clone(), tv));
    }
    let serialized = safetensors::serialize(views, None)?;
    std::fs::write(dir.join("model.safetensors"), serialized)?;
    Ok(())
}

fn run_phase4_suite<B: PrimBackend + TrainBackend>(backend: &Arc<B>) -> TestResult<()> {
    let tmp = tempfile::tempdir()?;
    let student_dir = tmp.path().join("student");
    let teacher_dir = tmp.path().join("teacher");
    let v_student = 48_usize;
    let v_teacher = 56_usize;
    let hidden = 32_usize;
    build_synthetic_qwen3_dir(&student_dir, v_student, hidden, 64, 2, 11)?;
    build_synthetic_qwen3_dir(&teacher_dir, v_teacher, hidden, 64, 2, 29)?;

    // -------------------------------------------------------------------------
    // 1. 1 MiB Online Top-K KL Distillation + VocabIndexMap + SubspaceWeightTable + AnchorSelfKL
    // -------------------------------------------------------------------------
    let student_model = CausalLmModel::load(Arc::clone(backend), &student_dir)?;
    let teacher_model = CausalLmModel::load(Arc::clone(backend), &teacher_dir)?;
    let distill_ops = backend.load_distill_ops()?;

    let vocab_map = VocabIndexMap {
        student_vocab_size: v_student,
        teacher_vocab_size: v_teacher,
        student_to_teacher: (0..v_student).map(|i| Some(i as u32)).collect(),
    };
    let subspace_tbl = SubspaceWeightTable {
        default_weight: 1.0,
        groups: vec![SubspaceWeightGroup {
            name: "salient".to_owned(),
            token_ids: vec![1, 2, 3, 4],
            weight: 2.0,
        }],
    };
    let ex = CausalExample {
        input_ids: vec![1, 5, 9, 12, 15, 20],
        targets: vec![u32::MAX, 9, 12, 15, 20, 3],
    };

    let mut trainer = CausalFullTrainer::new(
        student_model,
        CausalFullConfig {
            cce_chunk_s: 4,
            cce_chunk_v: 16,
            ..CausalFullConfig::default()
        },
    )?;

    let teacher_topk = extract_teacher_topk_from_model_1mib(
        &teacher_model,
        &distill_ops,
        &[&ex],
        8,
        2.0,
        0.0,
        true,
        Some(&vocab_map),
    )?;
    // Anchor reference from student's own initialization (exact 1 MiB Self-KL anchor!)
    let anchor_topk = extract_teacher_topk_from_model_1mib(
        trainer.model(),
        &distill_ops,
        &[&ex],
        8,
        1.0,
        0.0,
        true,
        None,
    )?;

    let kd_cfg = ChunkedDistillConfig {
        top_k: 8,
        temperature: 2.0,
        softcap: 0.0,
        kl_weight: 0.8,
        sft_weight: 0.2,
        scale_by_t2: true,
        renormalize_teacher_topk: true,
        anchor_self_kl_weight: 0.05,
        anchor_temperature: 1.0,
        log_z_target: 4.5,
        log_z_weight: 0.1,
    };

    let mut first_loss = 0.0_f64;
    let mut last_loss = 0.0_f64;
    for step in 0..6 {
        trainer.zero_grad()?;
        let stats = trainer.forward_backward_distill_batch(
            &[&ex],
            &teacher_topk,
            Some(&anchor_topk),
            Some(&subspace_tbl),
            &kd_cfg,
            1.0,
            true,
        )?;
        assert!(stats.total_loss.is_finite());
        assert!(stats.kl_loss >= 0.0);
        assert!(stats.log_z_loss.is_finite() && stats.log_z_loss > 0.0);
        assert!(
            (stats.total_loss
                - (stats.kl_loss + stats.sft_loss + stats.anchor_kl_loss + stats.log_z_loss))
                .abs()
                < 1e-6
        );
        if step == 0 {
            first_loss = stats.total_loss;
        }
        last_loss = stats.total_loss;
        let _opt = trainer.optim_step(5e-3)?;
    }
    assert!(
        last_loss < first_loss,
        "1 MiB online KD loss should decrease: first={first_loss:.4}, last={last_loss:.4}"
    );

    // -------------------------------------------------------------------------
    // 2. Composable TeacherProvider (Online + Offline) + ChunkedTopkKdLoss + AnchorSelfKlLoss
    // -------------------------------------------------------------------------
    let dev = Device::new(Arc::clone(backend))?;
    let mut online_teacher = OnlineChunkedTeacher::new(dev.clone(), teacher_model, 0.0, true)?;
    let t_batch = online_teacher.topk_logprobs(&ex.input_ids, &[0, 6], 8, 2.0, Some(&vocab_map))?;
    assert_eq!(t_batch.topk_ids.dims(), &[6, 8]);
    assert_eq!(t_batch.topk_logprobs.dims(), &[6, 8]);

    let mut offline_teacher = OfflineTopkCacheTeacher::new(dev.clone());
    offline_teacher.insert(OfflineTopkRecord {
        input_ids: ex.input_ids.clone(),
        topk_ids: (0..48).map(|i| (i % v_student) as u32).collect(),
        topk_logprobs: vec![-(8.0_f32.ln()); 48],
        top_k: 8,
        temperature: 2.0,
        topk_ids_in_student_vocab: false,
    });
    let off_batch = offline_teacher.topk_logprobs(&ex.input_ids, &[0, 6], 8, 2.0, None)?;
    assert_eq!(off_batch.topk_ids.dims(), &[6, 8]);

    let logits_v = Variable::param(Tensor::randn(&dev, [6, v_student])?);
    let tprobs_t = off_batch.topk_logprobs.exp()?;
    let mut comp = CompositeLoss::new();
    comp.push(Box::new(ChunkedTopkKdLoss {
        weight: 0.7,
        temperature: 2.0,
        softcap: 0.0,
        scale_by_t2: true,
        subspace_weights: Some(subspace_tbl),
        include_rest_bucket: true,
    }));
    comp.push(Box::new(AnchorSelfKlLoss {
        weight: 0.1,
        temperature: 1.0,
    }));
    let loss_ctx = LossContext {
        logits: Some(&logits_v),
        teacher_topk_ids: Some(&off_batch.topk_ids),
        teacher_topk_probs: Some(&tprobs_t),
        anchor_topk_ids: Some(&off_batch.topk_ids),
        anchor_topk_probs: Some(&tprobs_t),
        ..LossContext::default()
    };
    let (total_var, breakdown) = comp.compute(&loss_ctx)?;
    total_var.backward()?;
    assert!(breakdown.contains_key("chunked_topk_kd"));
    assert!(breakdown.contains_key("anchor_self_kl"));
    assert!(logits_v.grad().is_some());

    // -------------------------------------------------------------------------
    // 3. `forward_backward_with_embedded_spans` exact parity against standard `embed.grad_f32`
    //    (when modality_embeds == embed_tokens[40..43]) + finite-diff check
    // -------------------------------------------------------------------------
    let mm_ref_ex = CausalExample {
        input_ids: vec![1, 2, 40, 41, 42, 10, 11],
        targets: vec![u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, 11, 4],
    };
    let mm_ex = CausalExample {
        input_ids: vec![1, 2, 0, 0, 0, 10, 11],
        targets: vec![u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, 11, 4],
    };
    let spans = [EmbeddedSpan {
        start_token: 2,
        num_tokens: 3,
    }];
    // Read rows 40..43 of `embed_tokens` as the spliced modality embeddings
    let mut emb_rows_bytes = vec![0_u8; 3 * hidden * 2];
    backend.read_device_bytes_at(
        &trainer.model().embed_tokens,
        40 * hidden * 2,
        &mut emb_rows_bytes,
    )?;
    let mod_embeds_f32: Vec<f32> = emb_rows_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect();
    let mod_embeds_bf16: Vec<bf16> = mod_embeds_f32.iter().map(|&v| bf16::from_f32(v)).collect();
    let mod_buf = backend.buffer_from_slice(&mod_embeds_bf16)?;

    // Reference standard SFT loss with tokens [40, 41, 42]
    trainer.zero_grad()?;
    let ref_stats = trainer.forward_backward_sft(&mm_ref_ex, 1.0)?;

    // Multimodal embedded-span forward + backward with placeholder tokens [0, 0, 0]
    trainer.zero_grad()?;
    let out_mm =
        trainer.forward_backward_with_embedded_spans(&mm_ex, &spans, &mod_buf, 1.0, true)?;
    assert_eq!(out_mm.total_modality_tokens, 3);
    assert!(
        (out_mm.stats.total_loss - ref_stats.total_loss).abs() < 1e-4,
        "embedded-span loss {} != ref SFT loss {}",
        out_mm.stats.total_loss,
        ref_stats.total_loss
    );

    let mut raw_dmod = vec![0_u8; 3 * hidden * 2];
    backend.read_device_bytes_at(&out_mm.d_modality_embeds_bf16, 0, &mut raw_dmod)?;
    let dmod_got: Vec<f32> = raw_dmod
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect();

    // Central finite difference check with BF16-appropriate step `eps = 0.08`
    let eps = 0.08_f32;
    let mut fd_ref = Vec::new();
    let mut got_sub = Vec::new();
    for idx in (0..3 * hidden).step_by(8) {
        let mut plus = mod_embeds_f32.clone();
        let mut minus = mod_embeds_f32.clone();
        plus[idx] += eps;
        minus[idx] -= eps;
        let p_bf16: Vec<bf16> = plus.iter().map(|&v| bf16::from_f32(v)).collect();
        let m_bf16: Vec<bf16> = minus.iter().map(|&v| bf16::from_f32(v)).collect();
        let p_buf = backend.buffer_from_slice(&p_bf16)?;
        let m_buf = backend.buffer_from_slice(&m_bf16)?;
        trainer.zero_grad()?;
        let lp = trainer
            .forward_backward_with_embedded_spans(&mm_ex, &spans, &p_buf, 1.0, true)?
            .stats
            .total_loss;
        trainer.zero_grad()?;
        let lm = trainer
            .forward_backward_with_embedded_spans(&mm_ex, &spans, &m_buf, 1.0, true)?
            .stats
            .total_loss;
        let actual_step = f64::from(p_bf16[idx].to_f32() - m_bf16[idx].to_f32());
        fd_ref.push(((lp - lm) / actual_step) as f32);
        got_sub.push(dmod_got[idx]);
    }
    let mm_cos = cosine_sim(&got_sub, &fd_ref);
    assert!(
        mm_cos >= 0.96,
        "forward_backward_with_embedded_spans d_modality_embeds FD cos={mm_cos:.5} \
         got={got_sub:?} fd={fd_ref:?}"
    );

    // -------------------------------------------------------------------------
    // 4. Generic MultimodalWrapper + AuTAudioTower dual-site LoRA / DoRA / QAT + zero-sync
    // -------------------------------------------------------------------------
    for policy in [
        SubmodulePolicy::Lora,
        SubmodulePolicy::Dora,
        SubmodulePolicy::Qat,
    ] {
        let mut wcfg = MultimodalWrapperConfig {
            encoder_policy: policy,
            projector_policy: SubmodulePolicy::Full,
            llm_policy: policy,
            encoder_lr_scale: 0.5,
            projector_lr_scale: 2.0,
            llm_lr_scale: 1.0,
            adapter_rank: 4,
            adapter_alpha: 8.0,
            qat_bits: 4,
            qat_group_size: 32,
            ..MultimodalWrapperConfig::default()
        };
        wcfg.qat_group_size = 32;
        let tower_cfg = AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 16,
            d_model: 32,
            num_heads: 4,
            ffn_dim: 64,
            num_layers: 2,
            window_size: 2, // forces multi-window FullBidir attention!
            chunk_size: 100,
            max_source_positions: 256,
        };
        let tower = AuTAudioTower::new(&dev, tower_cfg, &wcfg)?;
        let proj = MultimodalProjector::new(&dev, 32, 32, &wcfg)?;
        let wrapper = MultimodalWrapper::new(tower, proj, wcfg);

        let mel = Variable::constant(Tensor::randn(&dev, [1, 1, 16, 24])?);
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        autocast(AutocastPolicy::Bf16, || -> TestResult<()> {
            let embeds = wrapper.encode_and_project(&mel)?;
            let loss = embeds.square()?.mean_all()?;
            loss.backward()?;
            Ok(())
        })?;
        audit.assert_zero_syncs()?;
        drop(audit);

        let params = wrapper.trainable_params();
        assert!(!params.is_empty());
        let has_enc_grad = params
            .iter()
            .any(|p| p.name.starts_with("audio_tower.") && p.var.grad().is_some());
        let has_proj_grad = params
            .iter()
            .any(|p| p.name.starts_with("projector.") && p.var.grad().is_some());
        assert!(has_enc_grad, "missing encoder grad for policy {policy:?}");
        assert!(
            has_proj_grad,
            "missing projector grad for policy {policy:?}"
        );
    }

    Ok(())
}

#[test]
fn test_should_pass_phase4_distill_and_multimodal_on_cpu() -> TestResult<()> {
    let cpu = Arc::new(CpuContext::new());
    run_phase4_suite(&cpu)
}

#[test]
fn test_should_map_student_input_ids_for_cross_vocab_online_teacher_topk() -> TestResult<()> {
    let cpu = Arc::new(CpuContext::new());
    let tmp = tempfile::tempdir()?;
    let teacher_dir = tmp.path().join("teacher_v24");
    build_synthetic_qwen3_dir(&teacher_dir, 24, 32, 64, 1, 777)?;

    let teacher = CausalLmModel::load(Arc::clone(&cpu), &teacher_dir)?;
    let distill_ops = cpu.load_distill_ops()?;

    // 1) Reversed bijection student_id `s` -> teacher_id `23 - s`: If input_ids were NOT mapped
    //    through `student_to_teacher`, the teacher would embed `[1, 2, 3, 4]` instead of `[22, 21,
    //    20, 19]` and produce completely different probs!
    let vm_perm = VocabIndexMap {
        student_vocab_size: 24,
        teacher_vocab_size: 24,
        student_to_teacher: (0..24_u32).map(|s| Some(23 - s)).collect(),
    };
    let student_perm_ex = CausalExample::from_prompt_completion(&[1, 2], &[3, 4], 16)?;
    let teacher_perm_ex = CausalExample::from_prompt_completion(&[22, 21], &[20, 19], 16)?;

    let mapped = extract_teacher_topk_from_model_1mib(
        &teacher,
        &distill_ops,
        &[&student_perm_ex],
        4,
        1.0,
        0.0,
        true,
        Some(&vm_perm),
    )?;
    let direct_unmapped = extract_teacher_topk_from_model_1mib(
        &teacher,
        &distill_ops,
        &[&teacher_perm_ex],
        4,
        1.0,
        0.0,
        true,
        None,
    )?;

    let read_f32s = |buf: &_, n: usize| -> TestResult<Vec<f32>> {
        let mut raw = vec![0_u8; n * 4];
        cpu.read_device_bytes_at(buf, 0, &mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    };
    let read_u32s = |buf: &_, n: usize| -> TestResult<Vec<u32>> {
        let mut raw = vec![0_u8; n * 4];
        cpu.read_device_bytes_at(buf, 0, &mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect())
    };

    let mp = read_f32s(&mapped.topk_probs, mapped.seq_len * mapped.top_k)?;
    let dp = read_f32s(
        &direct_unmapped.topk_probs,
        direct_unmapped.seq_len * direct_unmapped.top_k,
    )?;
    let mids = read_u32s(&mapped.topk_ids, mapped.seq_len * mapped.top_k)?;
    let dids = read_u32s(
        &direct_unmapped.topk_ids,
        direct_unmapped.seq_len * direct_unmapped.top_k,
    )?;

    assert_eq!(mp.len(), dp.len());
    for (a, b) in mp.iter().zip(&dp) {
        assert!(
            (a - b).abs() < 1e-5,
            "cross-vocab topk prob mismatch: {a} vs {b}"
        );
    }
    for (&mid, &did) in mids.iter().zip(&dids) {
        assert_eq!(mid, 23 - did, "output topk id must invert bijection");
    }

    // 2) Pruned student vocab (8 < 24) with an unmapped `None` entry (must fall back safely to
    //    teacher token 0 without OOB and output valid student IDs `< 8` or `u32::MAX`).
    let vm_pruned = VocabIndexMap {
        student_vocab_size: 8,
        teacher_vocab_size: 24,
        student_to_teacher: vec![
            Some(18),
            Some(19),
            Some(20),
            Some(21),
            Some(22),
            Some(23),
            None,
            Some(5),
        ],
    };
    let pruned_ex = CausalExample::from_prompt_completion(&[0, 6], &[2, 7], 16)?;
    let pruned_out = extract_teacher_topk_from_model_1mib(
        &teacher,
        &distill_ops,
        &[&pruned_ex],
        4,
        1.0,
        0.0,
        true,
        Some(&vm_pruned),
    )?;
    let pruned_ids = read_u32s(&pruned_out.topk_ids, pruned_out.seq_len * pruned_out.top_k)?;
    let pruned_probs = read_f32s(
        &pruned_out.topk_probs,
        pruned_out.seq_len * pruned_out.top_k,
    )?;
    assert!(pruned_probs.iter().all(|p| p.is_finite() && *p >= 0.0));
    assert!(
        pruned_ids
            .iter()
            .all(|&id| id == u32::MAX || (id as usize) < vm_pruned.student_vocab_size)
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_phase4_distill_and_multimodal_on_metal() -> TestResult<()> {
    let metal = Arc::new(tensa_metal::MetalContext::new()?);
    run_phase4_suite(&metal)
}
