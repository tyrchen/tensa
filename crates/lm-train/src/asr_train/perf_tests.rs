//! Equivalence, parity, and memory-plan tests for response-only `lm_head`, per-layer gradient
//! checkpointing, frozen BF16 teacher distillation, and true batched multimodal `AuT` ASR
//! training.

use std::{collections::BTreeMap, sync::Arc};

use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_nn::Parameter;
use tensa_tensor::{Device, Tensor};

use super::*;
use crate::{
    multimodal::{AuTAudioTowerConfig, MultimodalWrapperConfig},
    recipe_v2::SubmodulePolicy,
};

fn perf_test_spec(chunk_size: usize, window_size: usize) -> AutAsrModelSpec {
    let d_model = 16_usize;
    let llm_hidden = 16_usize;
    let vocab = 32_usize;
    let hq = 4_usize;
    let hkv = 2_usize;
    let head_dim = llm_hidden / hq;
    AutAsrModelSpec {
        model_type: "qwen3_asr".to_owned(),
        audio: AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 8,
            d_model,
            num_heads: 4,
            ffn_dim: d_model * 2,
            num_layers: 2,
            window_size,
            chunk_size,
            max_source_positions: 256,
        },
        llm_hidden_size: llm_hidden,
        llm_vocab_size: vocab,
        llm_intermediate_size: llm_hidden * 2,
        llm_num_layers: 2,
        llm_num_attention_heads: hq,
        llm_num_key_value_heads: hkv,
        llm_head_dim: head_dim,
        llm_rms_norm_eps: 1e-6,
        llm_rope_theta: 1_000_000.0,
        llm_max_position_embeddings: 256,
        llm_has_qk_norm: true,
        tie_word_embeddings: true,
        audio_token_id: (vocab - 1) as u32,
        audio_start_token_id: (vocab - 2) as u32,
        audio_end_token_id: (vocab - 3) as u32,
        im_start_token_id: (vocab - 4) as u32,
        im_end_token_id: (vocab - 5) as u32,
    }
}

fn copy_params(
    src: &BTreeMap<String, Parameter<CpuContext>>,
    dst: &BTreeMap<String, Parameter<CpuContext>>,
) {
    assert_eq!(src.len(), dst.len(), "parameter count mismatch");
    for (k, p_src) in src {
        let p_dst = dst.get(k).unwrap_or_else(|| panic!("missing param `{k}`"));
        let vals = p_src.data().to_vec_f32().expect("src f32");
        let shape = p_src.data().dims().to_vec();
        let t = Tensor::from_slice_f32(p_dst.data().device(), &vals, shape).expect("clone tensor");
        p_dst.set_data(t);
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn deterministic_mel(
    dev: &Device<CpuContext>,
    f_mel: usize,
    t_mel: usize,
    seed: f32,
) -> Tensor<CpuContext> {
    let mut vals = Vec::with_capacity(f_mel * t_mel);
    for f in 0..f_mel {
        for t in 0..t_mel {
            let x = ((f as f32) * 0.13 + (t as f32) * 0.07 + seed).sin() * 0.5;
            vals.push(x);
        }
    }
    Tensor::from_slice_f32(dev, &vals, [1, 1, f_mel, t_mel]).expect("mel")
}

fn snapshot_param_diffs(
    a: &BTreeMap<String, Parameter<CpuContext>>,
    b: &BTreeMap<String, Parameter<CpuContext>>,
) -> (f32, String) {
    let mut worst = 0.0_f32;
    let mut worst_name = String::new();
    for (k, pa) in a {
        let pb = b.get(k).expect("matching param");
        let va = pa.data().to_vec_f32().expect("va");
        let vb = pb.data().to_vec_f32().expect("vb");
        let d = max_abs_diff(&va, &vb);
        if d > worst {
            worst = d;
            worst_name = k.clone();
        }
    }
    (worst, worst_name)
}

fn snapshot_grad_diffs(
    a: &BTreeMap<String, Parameter<CpuContext>>,
    b: &BTreeMap<String, Parameter<CpuContext>>,
) -> (f32, String) {
    let mut worst = 0.0_f32;
    let mut worst_name = String::new();
    for (k, pa) in a {
        if !pa.requires_grad() {
            continue;
        }
        let pb = b.get(k).expect("matching param");
        let ga = pa
            .grad()
            .unwrap_or_else(|| panic!("missing grad on a `{k}`"))
            .to_vec_f32()
            .expect("ga");
        let gb = pb
            .grad()
            .unwrap_or_else(|| panic!("missing grad on b `{k}`"))
            .to_vec_f32()
            .expect("gb");
        let d = max_abs_diff(&ga, &gb);
        if d > worst {
            worst = d;
            worst_name = k.clone();
        }
    }
    (worst, worst_name)
}

#[test]
fn test_should_match_response_only_lm_head_vs_full_sequence_narrow() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    let spec = perf_test_spec(16, 4);
    let wrapper_cfg = MultimodalWrapperConfig {
        encoder_policy: SubmodulePolicy::Full,
        projector_policy: SubmodulePolicy::Full,
        llm_policy: SubmodulePolicy::Full,
        ..MultimodalWrapperConfig::default()
    };
    let cfg = AutAsrTrainConfig {
        wrapper: wrapper_cfg,
        grad_checkpoint: false,
        ..AutAsrTrainConfig::default()
    };
    let t_full = AutAsrTrainer::new(&dev, spec.clone(), cfg.clone()).expect("t_full");
    let t_resp = AutAsrTrainer::new(&dev, spec, cfg).expect("t_resp");
    copy_params(&t_full.all_parameters(), &t_resp.all_parameters());

    let mel = deterministic_mel(&dev, 16, 36, 0.3);
    let sample = AutAsrSample::new(mel.clone(), vec![2, 5, 7, 11, 3]);

    // Forward logits parity (`max_diff < 1e-6`).
    let (full_logits, seq_full) = t_full
        .forward_multimodal_with_mel(&sample, &mel)
        .expect("full fwd");
    let full_resp = full_logits
        .narrow(0, seq_full.pred_start, seq_full.response_targets.len())
        .expect("narrow");
    let (resp_only, seq_resp) = t_resp
        .forward_multimodal_response_with_mel(&sample, &mel)
        .expect("resp fwd");
    assert_eq!(seq_full.input_ids, seq_resp.input_ids);
    assert_eq!(full_resp.dims(), resp_only.dims());

    let logit_diff = max_abs_diff(
        &full_resp.data().to_vec_f32().expect("full v"),
        &resp_only.data().to_vec_f32().expect("resp v"),
    );
    assert!(
        logit_diff < 1e-6,
        "response-only lm_head logit diff {logit_diff} >= 1e-6"
    );

    // Backward gradient parity across tied `embed_tokens`, decoder, projector, and audio tower.
    let tgt_i32: Vec<i32> = seq_full
        .response_targets
        .iter()
        .map(|&id| id as i32)
        .collect();
    let tgt_t = Tensor::from_slice_i32(&dev, &tgt_i32, [tgt_i32.len()]).expect("tgt");
    let loss_full = full_resp.cross_entropy_logits(&tgt_t).expect("ce full");
    let loss_resp = resp_only.cross_entropy_logits(&tgt_t).expect("ce resp");
    loss_full.backward().expect("bwd full");
    loss_resp.backward().expect("bwd resp");

    let (grad_diff, worst_param) =
        snapshot_grad_diffs(&t_full.all_parameters(), &t_resp.all_parameters());
    assert!(
        grad_diff < 1e-6,
        "response-only lm_head grad diff {grad_diff} >= 1e-6 on `{worst_param}`"
    );
}

#[test]
fn test_should_match_grad_checkpoint_true_vs_false_for_full_qat_and_lora() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    // Use `d_model = llm_hidden = 32` so valid Group-STE QAT (`group_size = 32`) executes on
    // every AudioTower, Projector, Decoder linear, and tied `embed_tokens` projection.
    let mut spec = perf_test_spec(16, 4);
    spec.audio.d_model = 32;
    spec.audio.ffn_dim = 64;
    spec.llm_hidden_size = 32;
    spec.llm_intermediate_size = 64;
    spec.llm_head_dim = 8;
    let mel = deterministic_mel(&dev, 16, 40, 1.1);
    let sample = AutAsrSample::new(mel.clone(), vec![1, 4, 9, 13, 6]);

    for (label, policy) in [
        ("full", SubmodulePolicy::Full),
        ("qat", SubmodulePolicy::Qat),
        ("lora", SubmodulePolicy::Lora),
    ] {
        let wrapper_cfg = MultimodalWrapperConfig {
            encoder_policy: policy,
            projector_policy: policy,
            llm_policy: policy,
            adapter_rank: 4,
            adapter_alpha: 8.0,
            qat_bits: 4,
            encoder_qat_bits: Some(8),
            embed_qat_bits: Some(8),
            llm_qat_bits: Some(4),
            qat_group_size: 32,
            qat_start_step: 0,
            ..MultimodalWrapperConfig::default()
        };
        let cfg_off = AutAsrTrainConfig {
            wrapper: wrapper_cfg.clone(),
            grad_checkpoint: false,
            ..AutAsrTrainConfig::default()
        };
        let cfg_on = AutAsrTrainConfig {
            wrapper: wrapper_cfg,
            grad_checkpoint: true,
            ..AutAsrTrainConfig::default()
        };

        let t_off = AutAsrTrainer::new(&dev, spec.clone(), cfg_off).expect("t_off");
        let t_on = AutAsrTrainer::new(&dev, spec.clone(), cfg_on).expect("t_on");
        copy_params(&t_off.all_parameters(), &t_on.all_parameters());

        assert!(!t_off.is_grad_checkpoint());
        assert!(t_on.is_grad_checkpoint());

        let (logits_off, seq_off) = t_off
            .forward_multimodal_response_with_mel(&sample, &mel)
            .expect("off fwd");
        let (logits_on, _) = t_on
            .forward_multimodal_response_with_mel(&sample, &mel)
            .expect("on fwd");

        let tgt_i32: Vec<i32> = seq_off
            .response_targets
            .iter()
            .map(|&id| id as i32)
            .collect();
        let tgt_t = Tensor::from_slice_i32(&dev, &tgt_i32, [tgt_i32.len()]).expect("tgt");
        let loss_off = logits_off.cross_entropy_logits(&tgt_t).expect("ce off");
        let loss_on = logits_on.cross_entropy_logits(&tgt_t).expect("ce on");

        let loss_diff = (loss_off.data().to_vec_f32().expect("l0")[0]
            - loss_on.data().to_vec_f32().expect("l1")[0])
            .abs();
        assert!(
            loss_diff < 1e-5,
            "[{label}] grad_checkpoint loss diff {loss_diff} >= 1e-5"
        );

        loss_off.backward().expect("bwd off");
        loss_on.backward().expect("bwd on");

        let (grad_diff, worst_param) =
            snapshot_grad_diffs(&t_off.all_parameters(), &t_on.all_parameters());
        assert!(
            grad_diff < 1e-5,
            "[{label}] grad_checkpoint grad diff {grad_diff} >= 1e-5 on `{worst_param}`"
        );
    }
}

#[test]
fn test_should_match_batched_4_vs_grad_accum_4_with_mixed_lengths_and_skip_kd() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    // `chunk_size = 16`, `window_size = 4`: exercises multi-chunk (`T >= 16`), sub-chunk (`T <
    // 16`), multi-window, and partial-window batching simultaneously!
    let spec = perf_test_spec(16, 4);

    // 4 samples with mixed mel lengths (sub-chunk + multi-chunk), unequal response lengths,
    // and mixed `skip_kd` (2 speech rows + 2 silence rows).
    let samples = vec![
        AutAsrSample::new(deterministic_mel(&dev, 16, 12, 0.1), vec![2, 4, 6]),
        AutAsrSample::new(deterministic_mel(&dev, 16, 20, 0.4), vec![3, 5]).with_skip_kd(true),
        AutAsrSample::new(deterministic_mel(&dev, 16, 36, 0.7), vec![7, 8, 9, 10, 11]),
        AutAsrSample::new(deterministic_mel(&dev, 16, 28, 1.2), vec![12, 13, 14])
            .with_skip_kd(true),
    ];

    for use_kd in [false, true] {
        let wrapper_cfg = MultimodalWrapperConfig {
            encoder_policy: SubmodulePolicy::Full,
            projector_policy: SubmodulePolicy::Full,
            llm_policy: SubmodulePolicy::Full,
            ..MultimodalWrapperConfig::default()
        };
        let base_cfg = AutAsrTrainConfig {
            wrapper: wrapper_cfg,
            lr: 2e-4,
            weight_decay: 0.0,
            kl_coef: 0.0,
            epochs: 1,
            batch_size: 1,
            grad_accum: 4,
            grad_checkpoint: true,
            seed: 42,
            max_steps: Some(1),
            warmup_steps: 0,
            log_every: 1,
            max_grad_norm: 0.0,
            kd_kl_coef: if use_kd { 0.5 } else { 0.0 },
            kd_topk: 8,
            kd_temp: 2.0,
            ..AutAsrTrainConfig::default()
        };
        let batched_cfg = AutAsrTrainConfig {
            batch_size: 4,
            grad_accum: 1,
            ..base_cfg.clone()
        };

        let mut t_seq = AutAsrTrainer::new(&dev, spec.clone(), base_cfg).expect("t_seq");
        let mut t_bat = AutAsrTrainer::new(&dev, spec.clone(), batched_cfg).expect("t_bat");
        copy_params(&t_seq.all_parameters(), &t_bat.all_parameters());

        if use_kd {
            let teacher_a = AutAsrTeacher::from_spec_frozen(&dev, spec.clone()).expect("ta");
            let teacher_b = AutAsrTeacher::from_spec_frozen(&dev, spec.clone()).expect("tb");
            copy_params(&teacher_a.all_parameters(), &teacher_b.all_parameters());
            t_seq.attach_teacher(teacher_a).expect("attach a");
            t_bat.attach_teacher(teacher_b).expect("attach b");
        }

        // First verify exact raw gradient equivalence (`max_diff < 1e-5`) before AdamW
        // normalizes near-zero shift-invariant biases (such as `k_proj.bias` whose true gradient
        // is identically 0 under softmax shift invariance).
        {
            let mels: Vec<Tensor<CpuContext>> = samples
                .iter()
                .map(|s| s.materialize_mel(&dev).expect("mel"))
                .collect();
            let s_refs: Vec<&AutAsrSample<CpuContext>> = samples.iter().collect();
            let alpha = if use_kd { 0.5_f32 } else { 0.0_f32 };

            // Sequential 4x micro-step backward (`batch_size = 1, grad_accum = 4`).
            for (s, m) in samples.iter().zip(&mels) {
                let (logits, seq) = t_seq
                    .forward_multimodal_response_with_mel(s, m)
                    .expect("seq");
                let tgt_i32: Vec<i32> = seq.response_targets.iter().map(|&id| id as i32).collect();
                let tgt_t = Tensor::from_slice_i32(&dev, &tgt_i32, [tgt_i32.len()]).expect("tgt");
                let ce = logits.cross_entropy_logits(&tgt_t).expect("ce");
                let loss = if use_kd && !s.skip_kd {
                    let (tids, tprobs) = t_seq
                        .teacher()
                        .unwrap()
                        .forward_response_topk_with_mel(s, m, 2.0, 8)
                        .expect("t");
                    let kl = compute_response_topk_kl(&logits, &tids, &tprobs, 2.0).expect("kl");
                    ce.mul_scalar(1.0 - alpha)
                        .unwrap()
                        .add(&kl.mul_scalar(alpha).unwrap())
                        .unwrap()
                } else {
                    ce
                };
                loss.mul_scalar(0.25).unwrap().backward().expect("seq bwd");
            }

            // Batched 1x micro-step backward (`batch_size = 4, grad_accum = 1`).
            let (bat_logits, bat_seqs) = t_bat
                .forward_batch_response_with_mels(&s_refs, &mels)
                .expect("bat");
            let mut off = 0_usize;
            let mut bat_total: Option<tensa_autograd::Variable<CpuContext>> = None;
            let mut kd_slices = Vec::new();
            let mut kd_sw = Vec::new();
            let mut kd_samples = Vec::new();
            let mut kd_mels = Vec::new();
            for (i, (s, seq)) in samples.iter().zip(&bat_seqs).enumerate() {
                let rl = seq.response_targets.len();
                let sl = bat_logits.narrow(0, off, rl).unwrap();
                off += rl;
                let tgt_i32: Vec<i32> = seq.response_targets.iter().map(|&id| id as i32).collect();
                let tgt_t = Tensor::from_slice_i32(&dev, &tgt_i32, [rl]).expect("tgt");
                let ce = sl.cross_entropy_logits(&tgt_t).unwrap();
                let w = if use_kd && !s.skip_kd {
                    kd_slices.push(sl);
                    kd_sw.extend(std::iter::repeat_n(1.0_f32 / (rl as f32), rl));
                    kd_samples.push(s);
                    kd_mels.push(mels[i].clone());
                    (1.0 - alpha) * 0.25
                } else {
                    0.25
                };
                let term = ce.mul_scalar(w).unwrap();
                bat_total = Some(match bat_total {
                    Some(acc) => acc.add(&term).unwrap(),
                    None => term,
                });
            }
            let mut bat_loss = bat_total.unwrap();
            if use_kd && !kd_samples.is_empty() {
                let (tids, tprobs) = t_bat
                    .teacher()
                    .unwrap()
                    .forward_batch_response_topk_with_mels(&kd_samples, &kd_mels, 2.0, 8)
                    .expect("bat t");
                let kd_refs: Vec<&tensa_autograd::Variable<CpuContext>> =
                    kd_slices.iter().collect();
                let kd_cat = tensa_autograd::Variable::cat(&kd_refs, 0).unwrap();
                let sw_t = Tensor::from_slice_f32(&dev, &kd_sw, [kd_sw.len()]).unwrap();
                let kl =
                    compute_weighted_response_topk_kl(&kd_cat, &tids, &tprobs, 2.0, Some(&sw_t))
                        .unwrap();
                let kl_term = kl
                    .mul_scalar(alpha * (kd_samples.len() as f32) * 0.25)
                    .unwrap();
                bat_loss = bat_loss.add(&kl_term).unwrap();
            }
            bat_loss.backward().expect("bat bwd");

            let (raw_grad_diff, worst_g) =
                snapshot_grad_diffs(&t_seq.all_parameters(), &t_bat.all_parameters());
            assert!(
                raw_grad_diff < 1e-5,
                "[use_kd={use_kd}] batched vs grad_accum raw grad diff {raw_grad_diff} >= 1e-5 on \
                 `{worst_g}`"
            );
        }

        let mut step_seq = Vec::new();
        let mut step_bat = Vec::new();
        t_seq
            .fit_with_callbacks(&samples, |m| step_seq.push(*m), |_| {})
            .expect("fit seq");
        t_bat
            .fit_with_callbacks(&samples, |m| step_bat.push(*m), |_| {})
            .expect("fit bat");

        assert_eq!(step_seq.len(), 1);
        assert_eq!(step_bat.len(), 1);
        let loss_diff = (step_seq[0].total_loss - step_bat[0].total_loss).abs();
        let ce_diff = (step_seq[0].ce_loss - step_bat[0].ce_loss).abs();
        let kl_diff = (step_seq[0].kl_loss - step_bat[0].kl_loss).abs();
        assert!(
            loss_diff < 1e-4 && ce_diff < 1e-4 && kl_diff < 1e-4,
            "[use_kd={use_kd}] batched vs grad_accum loss mismatch: total={loss_diff}, \
             ce={ce_diff}, kl={kl_diff}"
        );

        let (param_diff, worst_param) =
            snapshot_param_diffs(&t_seq.all_parameters(), &t_bat.all_parameters());
        assert!(
            param_diff < 1e-4,
            "[use_kd={use_kd}] batched vs grad_accum updated param diff {param_diff} >= 1e-4 on \
             `{worst_param}`"
        );
    }
}

#[test]
fn test_should_skip_teacher_when_entire_micro_batch_has_skip_kd() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    let spec = perf_test_spec(16, 4);
    let cfg = AutAsrTrainConfig {
        wrapper: MultimodalWrapperConfig {
            encoder_policy: SubmodulePolicy::Lora,
            projector_policy: SubmodulePolicy::Full,
            llm_policy: SubmodulePolicy::Lora,
            adapter_rank: 4,
            adapter_alpha: 8.0,
            ..MultimodalWrapperConfig::default()
        },
        epochs: 1,
        batch_size: 2,
        grad_accum: 1,
        kd_kl_coef: 0.5,
        kl_coef: 0.0,
        ..AutAsrTrainConfig::default()
    };
    let mut trainer = AutAsrTrainer::new(&dev, spec.clone(), cfg).expect("trainer");
    let teacher = AutAsrTeacher::from_spec_frozen(&dev, spec).expect("teacher");
    trainer.attach_teacher(teacher).expect("attach");

    let samples = vec![
        AutAsrSample::new(deterministic_mel(&dev, 16, 20, 0.2), vec![1, 2]).with_skip_kd(true),
        AutAsrSample::new(deterministic_mel(&dev, 16, 24, 0.5), vec![3, 4, 5]).with_skip_kd(true),
    ];
    let hist = trainer.fit(&samples, |_| {}).expect("fit all skip_kd");
    assert_eq!(hist.len(), 1);
    assert!(hist[0].ce_loss.is_finite() && hist[0].ce_loss > 0.0);
    assert_eq!(hist[0].kl_loss, 0.0);
}

#[test]
fn test_should_cast_frozen_teacher_to_bf16_and_preserve_forward_parity() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    let spec = perf_test_spec(16, 4);

    let teacher_f32 = AutAsrTeacher::from_spec_frozen(&dev, spec.clone()).expect("f32 teacher");
    let teacher_bf16 = AutAsrTeacher::from_spec_frozen(&dev, spec).expect("bf16 teacher");
    copy_params(
        &teacher_f32.all_parameters(),
        &teacher_bf16.all_parameters(),
    );

    assert!(!teacher_bf16.is_bf16_weights());
    let converted = teacher_bf16.cast_weights_bf16().expect("cast bf16");
    assert!(converted > 0);
    assert!(teacher_bf16.is_bf16_weights());
    for (name, p) in teacher_bf16.all_parameters() {
        assert_eq!(
            p.data().dtype(),
            DType::BF16,
            "teacher param `{name}` was not converted to BF16"
        );
        assert!(
            !p.requires_grad(),
            "teacher param `{name}` must remain frozen"
        );
    }

    let mel0 = deterministic_mel(&dev, 16, 24, 0.3);
    let mel1 = deterministic_mel(&dev, 16, 36, 0.9);
    let s0 = AutAsrSample::new(mel0.clone(), vec![2, 5, 9]);
    let s1 = AutAsrSample::new(mel1.clone(), vec![4, 7, 11, 13]);

    let (ids_f32_0, probs_f32_0) = teacher_f32
        .forward_response_topk_with_mel(&s0, &mel0, 2.0, 8)
        .expect("f32 single");
    let (ids_bf16_0, probs_bf16_0) = teacher_bf16
        .forward_response_topk_with_mel(&s0, &mel0, 2.0, 8)
        .expect("bf16 single");
    assert_eq!(ids_f32_0.dims(), [3, 8]);
    assert_eq!(ids_bf16_0.dims(), [3, 8]);
    let p_f32 = probs_f32_0.to_vec_f32().expect("pf32");
    let p_bf16 = probs_bf16_0.to_vec_f32().expect("pbf16");
    let bf16_prob_diff = max_abs_diff(&p_f32, &p_bf16);
    assert!(
        bf16_prob_diff < 2e-2,
        "BF16 teacher vs F32 teacher top-k prob diff {bf16_prob_diff} too large"
    );

    // Batched BF16 teacher must match single-sample BF16 teacher tightly.
    let (_ids_bf16_1, probs_bf16_1) = teacher_bf16
        .forward_response_topk_with_mel(&s1, &mel1, 2.0, 8)
        .expect("bf16 single 1");
    let (ids_bat, probs_bat) = teacher_bf16
        .forward_batch_response_topk_with_mels(&[&s0, &s1], &[mel0, mel1], 2.0, 8)
        .expect("bf16 batch");
    assert_eq!(ids_bat.dims(), [7, 8]);
    assert_eq!(probs_bat.dims(), [7, 8]);

    let mut expected_probs = p_bf16;
    expected_probs.extend(probs_bf16_1.to_vec_f32().expect("p1"));
    let bat_diff = max_abs_diff(&expected_probs, &probs_bat.to_vec_f32().expect("pbat"));
    assert!(
        bat_diff < 1e-4,
        "batched BF16 teacher vs single BF16 teacher diff {bat_diff} >= 1e-4"
    );
}

#[test]
fn test_should_estimate_plan_vram_with_checkpoint_batch_and_bf16_teacher() {
    let student_spec = AutAsrModelSpec::from_model_spec("Qwen/Qwen3-ASR-0.6B").expect("0.6b");
    let teacher_spec = AutAsrModelSpec::from_model_spec("Qwen/Qwen3-ASR-1.7B").expect("1.7b");
    let cfg = MultimodalWrapperConfig {
        encoder_policy: SubmodulePolicy::Qat,
        projector_policy: SubmodulePolicy::Qat,
        llm_policy: SubmodulePolicy::Qat,
        ..MultimodalWrapperConfig::default()
    };

    let p_ckpt_b1 = estimate_aut_asr_plan(&student_spec, &cfg, 100, 1, 1)
        .with_kd_plan(Some("teacher".to_owned()), None, 0.5, 64, 2.0)
        .with_teacher_spec(&student_spec, Some(&teacher_spec))
        .with_batch_and_checkpoint(&student_spec, 1, 4, true);

    let p_ckpt_b4 = estimate_aut_asr_plan(&student_spec, &cfg, 100, 1, 4)
        .with_kd_plan(Some("teacher".to_owned()), None, 0.5, 64, 2.0)
        .with_teacher_spec(&student_spec, Some(&teacher_spec))
        .with_batch_and_checkpoint(&student_spec, 4, 1, true);

    let p_nockpt_b4 = estimate_aut_asr_plan(&student_spec, &cfg, 100, 1, 4)
        .with_kd_plan(Some("teacher".to_owned()), None, 0.5, 64, 2.0)
        .with_teacher_spec(&student_spec, Some(&teacher_spec))
        .with_batch_and_checkpoint(&student_spec, 4, 1, false);

    let p_ckpt_b4_fp32_opt = p_ckpt_b4.clone().with_adamw_8bit(&student_spec, false);

    assert_eq!(p_ckpt_b1.total_steps, 25);
    assert_eq!(p_ckpt_b4.total_steps, 25);
    assert!(p_ckpt_b1.adamw_8bit);
    assert!(!p_ckpt_b4_fp32_opt.adamw_8bit);
    assert!(p_ckpt_b1.teacher_total_params > 1_500_000_000);
    assert!(
        p_ckpt_b4.estimated_peak_bytes > p_ckpt_b1.estimated_peak_bytes,
        "batch_size=4 should estimate more peak memory than batch_size=1"
    );
    assert!(
        p_ckpt_b4_fp32_opt.estimated_peak_bytes
            > p_ckpt_b4.estimated_peak_bytes + 4 * 1024 * 1024 * 1024,
        "FP32 AdamW should estimate >4 GiB more VRAM than 8-bit AdamW on 0.6B student"
    );
    assert!(
        p_nockpt_b4.estimated_peak_bytes > p_ckpt_b4.estimated_peak_bytes + 4 * 1024 * 1024 * 1024,
        "grad_checkpoint=false should estimate multi-GiB more activation VRAM than true"
    );
}

#[test]
fn test_should_keep_live_bytes_flat_across_steps_for_adamw_8bit_and_fp32() {
    let spec = perf_test_spec(16, 4);
    let mut final_live_by_mode = [0_usize; 2];

    for (mode_idx, adamw_8bit) in [true, false].into_iter().enumerate() {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
        let cfg = AutAsrTrainConfig {
            wrapper: MultimodalWrapperConfig {
                encoder_policy: SubmodulePolicy::Full,
                projector_policy: SubmodulePolicy::Full,
                llm_policy: SubmodulePolicy::Full,
                ..MultimodalWrapperConfig::default()
            },
            lr: 5e-4,
            weight_decay: 0.01,
            kl_coef: 0.0,
            epochs: 4,
            batch_size: 2,
            grad_accum: 1,
            grad_checkpoint: true,
            adamw_8bit,
            seed: 13,
            max_steps: Some(4),
            warmup_steps: 1,
            log_every: 1,
            max_grad_norm: 1.0,
            kd_kl_coef: 0.5,
            kd_topk: 8,
            kd_temp: 2.0,
            ..AutAsrTrainConfig::default()
        };
        let mut trainer = AutAsrTrainer::new(&dev, spec.clone(), cfg).expect("trainer");
        let teacher = AutAsrTeacher::from_spec_frozen(&dev, spec.clone()).expect("teacher");
        trainer.attach_teacher(teacher).expect("attach teacher");

        let samples = vec![
            AutAsrSample::new(deterministic_mel(&dev, 16, 24, 0.2), vec![2, 5, 7]),
            AutAsrSample::new(deterministic_mel(&dev, 16, 36, 0.8), vec![3, 6, 9, 11]),
        ];

        let mut step_live_bytes = Vec::new();
        let hist = trainer
            .fit_with_callbacks(
                &samples,
                |m| {
                    assert!(m.total_loss.is_finite() && m.ce_loss.is_finite());
                    step_live_bytes.push(dev.allocator_stats().live_bytes);
                },
                |_| {},
            )
            .expect("fit 4 steps");

        assert_eq!(hist.len(), 4);
        assert_eq!(step_live_bytes.len(), 4);
        // After Step 1 initializes optimizer states, live_bytes must stay flat across Steps 2..4
        // with zero retained autograd graph or activation leaks.
        for s in 1..4 {
            assert_eq!(
                step_live_bytes[s],
                step_live_bytes[0],
                "[adamw_8bit={adamw_8bit}] live_bytes grew from step 1 ({}) to step {} ({})",
                step_live_bytes[0],
                s + 1,
                step_live_bytes[s]
            );
        }
        final_live_by_mode[mode_idx] = step_live_bytes[3];
    }

    assert!(
        final_live_by_mode[0] < final_live_by_mode[1],
        "adamw_8bit=true live_bytes ({}) must be strictly smaller than fp32 ({})",
        final_live_by_mode[0],
        final_live_by_mode[1]
    );
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_train_batched_checkpointed_bf16_teacher_qat_on_metal() {
    let Ok(metal) = tensa_metal::MetalContext::new() else {
        return;
    };
    let dev = Device::new(Arc::new(metal)).expect("metal dev");
    let mut spec = perf_test_spec(16, 4);
    spec.audio.d_model = 32;
    spec.audio.ffn_dim = 64;
    spec.llm_hidden_size = 32;
    spec.llm_intermediate_size = 64;
    spec.llm_head_dim = 8;

    let cfg = AutAsrTrainConfig {
        wrapper: MultimodalWrapperConfig {
            encoder_policy: SubmodulePolicy::Qat,
            projector_policy: SubmodulePolicy::Qat,
            llm_policy: SubmodulePolicy::Qat,
            qat_bits: 4,
            encoder_qat_bits: Some(8),
            embed_qat_bits: Some(8),
            llm_qat_bits: Some(4),
            qat_group_size: 32,
            qat_start_step: 0,
            ..MultimodalWrapperConfig::default()
        },
        lr: 5e-3,
        weight_decay: 0.0,
        kl_coef: 0.0,
        epochs: 2,
        batch_size: 4,
        grad_accum: 1,
        grad_checkpoint: true,
        seed: 7,
        kd_kl_coef: 0.5,
        kd_topk: 8,
        kd_temp: 2.0,
        ..AutAsrTrainConfig::default()
    };
    let mut trainer = AutAsrTrainer::new(&dev, spec.clone(), cfg).expect("metal trainer");
    let teacher = AutAsrTeacher::from_spec_frozen(&dev, spec).expect("metal teacher");
    let converted = teacher.cast_weights_bf16().expect("cast teacher bf16");
    assert!(converted > 0);
    trainer.attach_teacher(teacher).expect("attach");

    let samples = vec![
        AutAsrSample::new(
            Tensor::randn(&dev, [1, 1, 16, 12]).expect("m0"),
            vec![2, 4, 6],
        ),
        AutAsrSample::new(Tensor::randn(&dev, [1, 1, 16, 20]).expect("m1"), vec![3, 5])
            .with_skip_kd(true),
        AutAsrSample::new(
            Tensor::randn(&dev, [1, 1, 16, 36]).expect("m2"),
            vec![7, 8, 9, 10],
        ),
        AutAsrSample::new(
            Tensor::randn(&dev, [1, 1, 16, 28]).expect("m3"),
            vec![11, 12, 13],
        )
        .with_skip_kd(true),
    ];

    let hist = trainer.fit(&samples, |_| {}).expect("fit on metal");
    assert_eq!(hist.len(), 2);
    for m in &hist {
        assert!(m.total_loss.is_finite() && m.ce_loss.is_finite() && m.kl_loss.is_finite());
        assert!(m.kl_loss > 0.0);
        assert!(m.qat_active);
    }
}
