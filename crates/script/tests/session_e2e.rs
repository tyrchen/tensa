//! End-to-end integration test for `tensa.Session` 7-primitive LLM training & `Tensor.pad`
//! (`clade:DES-575`, `clade:PLAN-141`).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::cast_precision_loss
)]

use std::{collections::BTreeMap, fs, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use serde_json::json;
use tensa_lm_train::SplitMix64;
use tensa_script::{ScriptConfig, ScriptDevice, run_script};

fn write_tiny_qwen3_dir(dir: &Path, seed: u64) {
    let vocab_size = 64_usize;
    let hidden_size = 32_usize;
    let inter_size = 64_usize;
    let n_layers = 2_usize;
    let n_heads = 2_usize;
    let kv_heads = 2_usize;
    let head_dim = 16_usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let cfg = json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 2
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("cfg"),
    )
    .expect("write cfg");

    let mut vocab = serde_json::Map::new();
    for i in 0..vocab_size {
        vocab.insert(format!("t{i}"), json!(i));
    }
    let tok = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok).expect("tok"),
    )
    .expect("write tok");

    let mut rng = SplitMix64::new(seed);
    let mut raw: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let make_mat =
        |rng: &mut SplitMix64, rows: usize, cols: usize, scale: f32| -> (Vec<usize>, Vec<u8>) {
            let mut bytes = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                let u = ((rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                bytes.extend_from_slice(&bf16::from_f32(u * scale).to_le_bytes());
            }
            (vec![rows, cols], bytes)
        };
    let make_ones = |len: usize| -> (Vec<usize>, Vec<u8>) {
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            bytes.extend_from_slice(&bf16::from_f32(1.0).to_le_bytes());
        }
        (vec![len], bytes)
    };

    raw.insert(
        "model.embed_tokens.weight".to_owned(),
        make_mat(&mut rng, vocab_size, hidden_size, 0.05),
    );
    raw.insert(
        "lm_head.weight".to_owned(),
        make_mat(&mut rng, vocab_size, hidden_size, 0.05),
    );
    raw.insert("model.norm.weight".to_owned(), make_ones(hidden_size));
    for l in 0..n_layers {
        raw.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            make_ones(hidden_size),
        );
        raw.insert(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            make_ones(hidden_size),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.q_norm.weight"),
            make_ones(head_dim),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.k_norm.weight"),
            make_ones(head_dim),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            make_mat(&mut rng, q_dim, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            make_mat(&mut rng, kv_dim, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            make_mat(&mut rng, kv_dim, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            make_mat(&mut rng, hidden_size, q_dim, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            make_mat(&mut rng, inter_size, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            make_mat(&mut rng, inter_size, hidden_size, 0.05),
        );
        raw.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            make_mat(&mut rng, hidden_size, inter_size, 0.05),
        );
    }

    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(name, (shape, bytes))| {
            (
                name.as_str(),
                TensorView::new(StDtype::BF16, shape.clone(), bytes).expect("view"),
            )
        })
        .collect();
    let st = safetensors::serialize(views, None).expect("serialize");
    fs::write(dir.join("model.safetensors"), st).expect("write st");
}

#[test]
fn session_7_primitives_and_pad_e2e_on_cpu() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let model_dir = tmp.path().join("tiny_qwen3");
    let ckpt_dir = tmp.path().join("ckpt");
    let peft_dir = tmp.path().join("peft_out");
    fs::create_dir_all(&model_dir).expect("mkdir");
    write_tiny_qwen3_dir(&model_dir, 42);

    let script = format!(
        r#"
import tensa as t

# Verify Tensor.pad()
x = t.ones([2, 3])
p = x.pad([(1, 0), (0, 2)], value=0.0)
assert p.shape == (3, 5), f"bad pad shape {{p.shape}}"
assert p.sum().item() == 6.0

model_dir = "{model}"
ckpt_dir = "{ckpt}"
peft_dir = "{peft}"

with t.Session(model=model_dir, quant="bf16", rank=4, targets="all", lr=0.05, seed=7) as sess:
    st = sess.stats()
    assert st["trainableParams"] > 0 and st["modelMemoryBytes"] > 0

    rendered = sess.render([{{"role": "user", "content": "t1 t2 t3"}}])
    assert len(rendered["tokenIds"]) >= 1
    assert len(rendered["promptSha256"]) == 64

    rollouts = sess.sample([{{"promptIds": [1, 3, 4]}}], n=2, max_new_tokens=4, temperature=0.8)
    comps = rollouts["completions"]
    assert len(comps) == 2
    assert len(comps[0]["completionIds"]) >= 1
    assert len(comps[0]["logprobs"]) == len(comps[0]["completionIds"])

    ex = [{{"inputIds": [1, 3, 4, 5, 6], "targets": [-100, -100, 5, 6, 2]}}]
    fwd_base = sess.forward(ex, weights="base")
    assert len(fwd_base["outputs"]) == 1 and fwd_base["outputs"][0]["supervisedTokens"] == 3

    # SFT convergence over 5 steps
    first_nll = 0.0
    last_nll = 0.0
    for i in range(5):
        fb = sess.forward_backward(ex, loss={{"type": "sft"}}, zero_grad=True)
        step = sess.optim_step(lr=0.05)
        if i == 0:
            first_nll = fb["meanNll"]
        if i == 4:
            last_nll = fb["meanNll"]
    assert last_nll < first_nll, f"expected SFT NLL drop: {{first_nll}} -> {{last_nll}}"

    # Linear per-token loss (GRPO/RLOO primitive)
    fb_lin = sess.forward_backward(
        ex,
        loss={{"type": "linear", "coeffs": [[0.0, 0.0, -0.5, -0.5, -0.5]]}},
        zero_grad=True,
    )
    assert fb_lin["supervisedTokens"] == 3
    step2 = sess.optim_step(lr=0.01)
    assert step2["step"] == 6

    # Checkpoint save & resume
    sess.save_state(ckpt_dir, epoch=1, cursor=5)
    meta = sess.load_state(ckpt_dir)
    assert meta["step"] == 6 and meta["epoch"] == 1 and meta["cursor"] == 5

    # Export PEFT adapter
    sess.export(peft_dir, prompt_digest=rendered["promptSha256"])

print(f"SESSION_E2E_OK {{first_nll:.4f}} -> {{last_nll:.4f}}")
"#,
        model = model_dir.display(),
        ckpt = ckpt_dir.display(),
        peft = peft_dir.display(),
    );

    let report = run_script(
        &script,
        "session_e2e.py",
        ScriptConfig {
            device: ScriptDevice::Cpu,
            allowed_dirs: vec![tmp.path().to_path_buf()],
            ..Default::default()
        },
    )
    .expect("run session_e2e.py");

    assert!(
        report.stdout.contains("SESSION_E2E_OK"),
        "stdout: {}",
        report.stdout
    );
    assert!(
        peft_dir.join("adapter_model.safetensors").is_file(),
        "missing exported adapter_model.safetensors"
    );
    assert!(
        peft_dir.join("adapter_config.json").is_file(),
        "missing exported adapter_config.json"
    );
    assert_eq!(
        report.allocator_stats.live_bytes, 0,
        "expected zero leaked bytes after session close"
    );
}
