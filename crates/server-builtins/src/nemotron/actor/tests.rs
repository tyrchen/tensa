//! E2E unit tests for [`super::NemotronBatchHandle`] solo 1-step async overlap parity and
//! mid-stream cancellation safety.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tensa_core::Backend as _;
use tensa_nemotron::{
    FinishReason, GenerationOptions, NemotronChatModel, NemotronConfig, NemotronKvPrecision,
    SamplingParams,
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, MemoryDriver, ModelCapability, ModelDescriptor, ModelLoader,
    ModelManager, Result as RuntimeResult, RuntimeConfig,
};
use tokio::sync::mpsc;

use super::{ActorRequest, NemotronBatchHandle, NemotronMetrics, NemotronStreamEvent, QueueGuard};

#[derive(Debug)]
struct TestDriver;

impl MemoryDriver for TestDriver {
    fn device_name(&self) -> String {
        "test-gpu".to_owned()
    }
    fn device_kind(&self) -> tensa_core::DeviceKind {
        tensa_core::DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
        None
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        32 * 1024 * 1024 * 1024
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
        drop_handle();
    }
}

#[derive(Debug)]
struct DummyLoaded;
impl LoadedModel for DummyLoaded {
    fn capabilities(&self) -> &[ModelCapability] {
        &[ModelCapability::Chat]
    }
    fn memory_bytes(&self) -> u64 {
        1024
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[derive(Debug)]
struct DummyLoader;
impl ModelLoader for DummyLoader {
    fn load(&self, _desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        Ok(Box::new(DummyLoaded))
    }
}

fn det_vals(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn put_bf16(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    tensors.insert(name, (Dtype::BF16, shape, bytes));
}

fn put_f32(
    tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) {
    let bytes: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
    tensors.insert(name, (Dtype::F32, shape, bytes));
}

fn write_tiny_nemotron_checkpoint(dir: &Path) {
    let cfg_json = r#"{
  "model_type": "nemotron_h",
  "architectures": ["NemotronHForCausalLM"],
  "vocab_size": 128,
  "hidden_size": 128,
  "num_hidden_layers": 5,
  "hybrid_override_pattern": "MEM*E",
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "n_routed_experts": 8,
  "n_shared_experts": 1,
  "num_experts_per_tok": 2,
  "n_group": 1,
  "topk_group": 1,
  "norm_topk_prob": true,
  "routed_scaling_factor": 2.5,
  "mamba_num_heads": 4,
  "mamba_head_dim": 16,
  "ssm_state_size": 16,
  "conv_kernel": 4,
  "n_groups": 2,
  "chunk_size": 4,
  "use_conv_bias": true,
  "layer_norm_epsilon": 1e-5,
  "max_position_embeddings": 1024,
  "tie_word_embeddings": false,
  "bos_token_id": 1,
  "eos_token_id": [2, 11],
  "pad_token_id": 0
}"#;
    let cfg = NemotronConfig::from_json_bytes(cfg_json.as_bytes()).expect("cfg");
    let d = cfg.hidden_size;
    let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();

    put_bf16(
        &mut tensors,
        "backbone.embeddings.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &det_vals(cfg.vocab_size * d, 1, 0.2),
    );
    put_bf16(
        &mut tensors,
        "backbone.norm_f.weight".to_owned(),
        vec![d],
        &vec![1.0; d],
    );
    // Zero EOS rows so synthetic greedy decode runs all requested steps deterministically.
    let mut lm_head = det_vals(cfg.vocab_size * d, 2, 0.2);
    for &eos in &[2usize, 11usize] {
        for c in 0..d {
            lm_head[eos * d + c] = 0.0;
        }
    }
    put_bf16(
        &mut tensors,
        "lm_head.weight".to_owned(),
        vec![cfg.vocab_size, d],
        &lm_head,
    );

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (l, ch) in "MEM*E".chars().enumerate() {
        let pfx = format!("backbone.layers.{l}.mixer");
        put_bf16(
            &mut tensors,
            format!("backbone.layers.{l}.norm.weight"),
            vec![d],
            &vec![1.0; d],
        );
        let s = (l as u64 + 1) * 100;
        match ch {
            'M' => {
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.in_proj.weight"),
                    vec![cfg.mamba_in_proj_dim(), d],
                    &det_vals(cfg.mamba_in_proj_dim() * d, s + 1, 0.1),
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.out_proj.weight"),
                    vec![d, cfg.mamba_d_inner()],
                    &det_vals(d * cfg.mamba_d_inner(), s + 2, 0.1),
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.conv1d.weight"),
                    vec![cfg.mamba_conv_dim(), 1, cfg.conv_kernel],
                    &det_vals(cfg.mamba_conv_dim() * cfg.conv_kernel, s + 3, 0.1),
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.conv1d.bias"),
                    vec![cfg.mamba_conv_dim()],
                    &det_vals(cfg.mamba_conv_dim(), s + 4, 0.05),
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.A_log"),
                    vec![cfg.mamba_num_heads],
                    &vec![-0.5; cfg.mamba_num_heads],
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.dt_bias"),
                    vec![cfg.mamba_num_heads],
                    &vec![0.1; cfg.mamba_num_heads],
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.D"),
                    vec![cfg.mamba_num_heads],
                    &vec![1.0; cfg.mamba_num_heads],
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.norm.weight"),
                    vec![cfg.mamba_d_inner()],
                    &vec![1.0; cfg.mamba_d_inner()],
                );
            }
            'E' => {
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.gate.weight"),
                    vec![cfg.n_routed_experts, d],
                    &det_vals(cfg.n_routed_experts * d, s + 10, 0.1),
                );
                put_f32(
                    &mut tensors,
                    format!("{pfx}.gate.e_score_correction_bias"),
                    vec![cfg.n_routed_experts],
                    &vec![0.0; cfg.n_routed_experts],
                );
                for ei in 0..cfg.n_routed_experts {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.experts.{ei}.up_proj.weight"),
                        vec![cfg.moe_intermediate_size, d],
                        &det_vals(cfg.moe_intermediate_size * d, s + 20 + ei as u64, 0.08),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.experts.{ei}.down_proj.weight"),
                        vec![d, cfg.moe_intermediate_size],
                        &det_vals(d * cfg.moe_intermediate_size, s + 40 + ei as u64, 0.08),
                    );
                }
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.shared_experts.up_proj.weight"),
                    vec![cfg.moe_shared_expert_intermediate_size, d],
                    &det_vals(cfg.moe_shared_expert_intermediate_size * d, s + 60, 0.08),
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.shared_experts.down_proj.weight"),
                    vec![d, cfg.moe_shared_expert_intermediate_size],
                    &det_vals(d * cfg.moe_shared_expert_intermediate_size, s + 61, 0.08),
                );
            }
            '*' => {
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.q_proj.weight"),
                    vec![q_dim, d],
                    &det_vals(q_dim * d, s + 70, 0.1),
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.k_proj.weight"),
                    vec![kv_dim, d],
                    &det_vals(kv_dim * d, s + 71, 0.1),
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.v_proj.weight"),
                    vec![kv_dim, d],
                    &det_vals(kv_dim * d, s + 72, 0.1),
                );
                put_bf16(
                    &mut tensors,
                    format!("{pfx}.o_proj.weight"),
                    vec![d, q_dim],
                    &det_vals(d * q_dim, s + 73, 0.1),
                );
            }
            _ => unreachable!(),
        }
    }

    fs::write(dir.join("config.json"), cfg_json).expect("config.json");
    let mut vocab = serde_json::Map::new();
    for i in 0..128u32 {
        let tok = match i {
            0 => "<pad>".to_owned(),
            1 => "<s>".to_owned(),
            2 => "</s>".to_owned(),
            11 => "<|im_end|>".to_owned(),
            _ => format!("w{i} "),
        };
        vocab.insert(tok, serde_json::Value::Number(i.into()));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<pad>" }
    })
    .to_string();
    fs::write(dir.join("tokenizer.json"), tok_json).expect("tokenizer.json");

    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (dt, sh, bytes))| {
            (
                k.as_str(),
                TensorView::new(*dt, sh.clone(), bytes.as_slice()).expect("view"),
            )
        })
        .collect();
    let bytes = safetensors::serialize(views, None).expect("serialize");
    fs::write(dir.join("model.safetensors"), bytes).expect("safetensors");
}

#[tokio::test]
async fn e2e_actor_solo_1step_async_overlap_parity_and_midstream_cancel() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_tiny_nemotron_checkpoint(dir.path());

    let backend = match tensa::DefaultBackend::open() {
        Ok(dev) => Arc::new(dev),
        Err(tensa_core::BackendError::NoDevice) if !cfg!(target_os = "macos") => return,
        Err(err) => panic!("unexpected gpu device error: {err}"),
    };
    let mut ref_chat = NemotronChatModel::load_with_prefix_slots(
        Arc::clone(&backend),
        dir.path(),
        256,
        NemotronKvPrecision::Bf16,
        2,
    )
    .expect("ref chat");
    let prompt_tokens = vec![1u32, 5, 13, 21, 34, 55];
    let opts = GenerationOptions {
        max_tokens: 10,
        sampling: SamplingParams::greedy(),
        enable_thinking: false,
        enable_loop_breaker: false,
        ..GenerationOptions::default()
    };
    let sid = tensa_nemotron::NemotronSessionId::new("sync-ref");
    let sync_res = ref_chat
        .generate_tokens_stream_for_session(&sid, &prompt_tokens, &opts, None, |_| {})
        .expect("sync generate");
    assert!(sync_res.completion_tokens > 0);
    drop(ref_chat);

    let chat_model = NemotronChatModel::load_with_prefix_slots(
        Arc::clone(&backend),
        dir.path(),
        256,
        NemotronKvPrecision::Bf16,
        2,
    )
    .expect("actor chat");
    let metrics = Arc::new(NemotronMetrics::new());
    let handle = NemotronBatchHandle::spawn(chat_model, Arc::clone(&backend), Arc::clone(&metrics))
        .expect("spawn actor");

    let manager = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    manager.register_model(
        ModelDescriptor {
            id: "nemotron-test".to_owned(),
            family: "nemotron".to_owned(),
            capabilities: vec![ModelCapability::Chat],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: None,
        },
        Arc::new(DummyLoader),
    );
    let queued = Arc::new(AtomicUsize::new(0));

    // 1) Exact token/text parity vs synchronous reference.
    let lease1 = manager
        .acquire("nemotron-test", AcquireOptions::default())
        .await
        .expect("lease1");
    let (tx1, mut rx1) = mpsc::channel(64);
    queued.fetch_add(1, Ordering::AcqRel);
    handle
        .submit(ActorRequest {
            prompt_tokens: prompt_tokens.clone(),
            options: opts.clone(),
            cancel: Arc::new(AtomicBool::new(false)),
            tx: tx1,
            started: Instant::now(),
            _lease: lease1,
            _q_guard: QueueGuard::from_raw(Arc::clone(&queued)),
        })
        .expect("submit 1");

    let mut done1 = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx1.recv())
        .await
        .expect("timeout 1")
    {
        match ev {
            NemotronStreamEvent::Delta(_) => {}
            NemotronStreamEvent::Done(r) => {
                done1 = Some(r);
                break;
            }
            NemotronStreamEvent::Error(e) => panic!("unexpected error: {e:?}"),
        }
    }
    let done1 = done1.expect("missing Done 1");
    assert_eq!(done1.text, sync_res.text);
    assert_eq!(done1.completion_tokens, sync_res.completion_tokens);
    assert_eq!(done1.finish_reason, sync_res.finish_reason);

    // 2) Mid-stream cancellation during 1-step async overlap drains cleanly without hang.
    let lease2 = manager
        .acquire("nemotron-test", AcquireOptions::default())
        .await
        .expect("lease2");
    let cancel2 = Arc::new(AtomicBool::new(false));
    let (tx2, mut rx2) = mpsc::channel(64);
    let long_opts = GenerationOptions {
        max_tokens: 32,
        ..opts.clone()
    };
    queued.fetch_add(1, Ordering::AcqRel);
    handle
        .submit(ActorRequest {
            prompt_tokens: prompt_tokens.clone(),
            options: long_opts,
            cancel: Arc::clone(&cancel2),
            tx: tx2,
            started: Instant::now(),
            _lease: lease2,
            _q_guard: QueueGuard::from_raw(Arc::clone(&queued)),
        })
        .expect("submit 2");

    let mut deltas_seen = 0usize;
    let mut done2 = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx2.recv())
        .await
        .expect("timeout 2")
    {
        match ev {
            NemotronStreamEvent::Delta(_) => {
                deltas_seen += 1;
                if deltas_seen == 2 {
                    cancel2.store(true, Ordering::SeqCst);
                }
            }
            NemotronStreamEvent::Done(r) => {
                done2 = Some(r);
                break;
            }
            NemotronStreamEvent::Error(e) => panic!("unexpected error on cancel: {e:?}"),
        }
    }
    let done2 = done2.expect("missing Done 2");
    assert_eq!(done2.finish_reason, FinishReason::Cancelled);
    assert!(done2.completion_tokens < 32);

    // 3) Post-cancellation follow-up request proves zero ghost state / cache corruption.
    let lease3 = manager
        .acquire("nemotron-test", AcquireOptions::default())
        .await
        .expect("lease3");
    let (tx3, mut rx3) = mpsc::channel(64);
    queued.fetch_add(1, Ordering::AcqRel);
    handle
        .submit(ActorRequest {
            prompt_tokens: prompt_tokens.clone(),
            options: opts,
            cancel: Arc::new(AtomicBool::new(false)),
            tx: tx3,
            started: Instant::now(),
            _lease: lease3,
            _q_guard: QueueGuard::from_raw(Arc::clone(&queued)),
        })
        .expect("submit 3");

    let mut done3 = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx3.recv())
        .await
        .expect("timeout 3")
    {
        if let NemotronStreamEvent::Done(r) = ev {
            done3 = Some(r);
            break;
        }
    }
    let done3 = done3.expect("missing Done 3");
    assert_eq!(done3.text, sync_res.text);
    assert_eq!(done3.completion_tokens, sync_res.completion_tokens);

    handle.shutdown_and_join();
    assert_eq!(queued.load(Ordering::Acquire), 0);
}
