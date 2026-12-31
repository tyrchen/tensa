//! Real-GPU CUDA async solo-decode E2E parity & zero-ghost-state verification for
//! `tensa-gemma4-backbone` (`decode_step_async_from_id` + `finish_decode_async_slot`).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::{path::Path, sync::Arc};

use half::bf16;
use serde_json::json;
use tensa_gemma4_backbone::{
    CacheToken, Gemma4Backbone, Gemma4ModelConfig, LoadOptions, SamplingParams,
};

fn try_cuda_ctx() -> Option<Arc<tensa_cuda::CudaContext>> {
    match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Some(Arc::new(c)),
        Err(tensa_core::BackendError::NoDevice) => None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    }
}

fn pseudo_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            bf16::from_f32((u * 2.0 - 1.0) * scale)
        })
        .collect()
}

fn bf16_bytes(xs: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            name.to_owned(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    let hb = serde_json::to_vec(&header).expect("header json");
    let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&payload);
    std::fs::write(path, out).expect("write safetensors");
}

fn write_tiny_backbone_dir(dir: &Path) -> Gemma4ModelConfig {
    let cfg_val = json!({
        "model_type": "gemma4",
        "eos_token_id": [1, 106],
        "text_config": {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "global_head_dim": 128,
            "sliding_window": 8,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "vocab_size": 128,
            "vocab_size_per_layer_input": 128,
            "layer_types": ["sliding_attention", "full_attention"]
        }
    });
    let cfg = Gemma4ModelConfig::from_json_str(&cfg_val.to_string()).expect("config");
    std::fs::write(dir.join("config.json"), cfg_val.to_string()).expect("config.json");

    let mut vocab = serde_json::Map::new();
    for id in 0..cfg.text.vocab_size {
        vocab.insert(format!("t{id}"), json!(id));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
    });
    std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).expect("tokenizer.json");

    let tc = &cfg.text;
    let d = tc.hidden_size;
    let v = tc.vocab_size;
    let nh = tc.num_attention_heads;
    let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_bf16 = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                     name: String,
                     shape: Vec<usize>,
                     seed: u64,
                     scale: f32| {
        let elems: usize = shape.iter().product();
        out.push((
            name,
            "BF16".to_owned(),
            shape,
            bf16_bytes(&pseudo_bf16(elems, seed, scale)),
        ));
    };
    let push_ones =
        |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, len: usize| {
            out.push((
                name,
                "BF16".to_owned(),
                vec![len],
                bf16_bytes(&vec![bf16::ONE; len]),
            ));
        };

    push_bf16(
        &mut owned,
        "model.language_model.embed_tokens.weight".into(),
        vec![v, d],
        1,
        0.2,
    );
    push_ones(&mut owned, "model.language_model.norm.weight".into(), d);

    for l in 0..tc.num_hidden_layers {
        let lp = format!("model.language_model.layers.{l}");
        let (hd, kvh, _) = tc.layer_attn_dims(l);
        let inter = tc.layer_intermediate_size(l);
        let s = (l as u64 + 1) * 100;
        push_ones(&mut owned, format!("{lp}.input_layernorm.weight"), d);
        push_ones(&mut owned, format!("{lp}.self_attn.q_norm.weight"), hd);
        push_ones(&mut owned, format!("{lp}.self_attn.k_norm.weight"), hd);
        push_bf16(
            &mut owned,
            format!("{lp}.self_attn.q_proj.weight"),
            vec![nh * hd, d],
            s + 1,
            0.15,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.self_attn.k_proj.weight"),
            vec![kvh * hd, d],
            s + 2,
            0.15,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.self_attn.v_proj.weight"),
            vec![kvh * hd, d],
            s + 3,
            0.15,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d, nh * hd],
            s + 4,
            0.15,
        );
        push_ones(
            &mut owned,
            format!("{lp}.post_attention_layernorm.weight"),
            d,
        );
        push_ones(
            &mut owned,
            format!("{lp}.pre_feedforward_layernorm.weight"),
            d,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, d],
            s + 5,
            0.15,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, d],
            s + 6,
            0.15,
        );
        push_bf16(
            &mut owned,
            format!("{lp}.mlp.down_proj.weight"),
            vec![d, inter],
            s + 7,
            0.15,
        );
        push_ones(
            &mut owned,
            format!("{lp}.post_feedforward_layernorm.weight"),
            d,
        );
    }

    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors_file(&dir.join("model.safetensors"), &refs);
    cfg
}

#[test]
fn gemma4_cuda_async_decode_from_id_parity_and_cancel_zero_ghost_state() {
    let Some(cuda) = try_cuda_ctx() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let _cfg = write_tiny_backbone_dir(dir.path());
    let backbone =
        Gemma4Backbone::load(cuda, dir.path(), LoadOptions::default()).expect("load backbone");

    let mut kv_sync = backbone.allocate_kv_cache(64, 256).expect("kv_sync");
    let mut kv_async = backbone.allocate_kv_cache(64, 256).expect("kv_async");

    let prompt = [2u32, 5, 9, 13, 17];
    let cache_toks: Vec<CacheToken> = prompt.iter().copied().map(CacheToken::Text).collect();
    backbone
        .prefill_tokens_cancellable(&mut kv_sync, &prompt, &[], &cache_toks, None)
        .expect("prefill sync");
    let mut tok_sync = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample sync");

    backbone
        .prefill_tokens_cancellable(&mut kv_async, &prompt, &[], &cache_toks, None)
        .expect("prefill async");
    let mut tok_async = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample async");
    assert_eq!(tok_async, tok_sync);

    // 10 consecutive decode steps across sliding_window=8 boundary comparing
    // `decode_step_async_from_id` + `finish_decode_async_slot` vs synchronous `decode_step`.
    for step in 0..10usize {
        let next_sync = backbone
            .decode_step(&mut kv_sync, tok_sync, SamplingParams::greedy())
            .expect("decode_step sync");
        let h_sync = backbone.last_hidden_vec().expect("hidden sync");

        let pos = kv_async.seq_len();
        backbone
            .ensure_decode_capacity(&mut kv_async, pos + 1)
            .expect("ensure_decode_capacity");
        let pending = backbone
            .decode_step_async_from_id(&kv_async, pos, tok_async, 0, SamplingParams::greedy())
            .expect("decode_step_async_from_id");
        let next_async = backbone
            .finish_decode_async_slot(pending, 0)
            .expect("finish_decode_async_slot");
        kv_async.commit_single_token(CacheToken::Text(tok_async));
        let h_async = backbone.last_hidden_vec().expect("hidden async");

        assert_eq!(
            next_async, next_sync,
            "step {step}: async decode_step_async_from_id diverged from sync decode_step"
        );
        let max_h_diff = h_sync
            .iter()
            .zip(h_async.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_h_diff <= 1e-3,
            "step {step}: hidden drift {max_h_diff} between async and sync decode"
        );

        tok_sync = next_sync;
        tok_async = next_async;
    }

    // Simulate Gemma4BatchActor mid-stream cancellation during overlapped solo decode:
    // GPU runs speculative step at `pos`, host cancels -> GPU handle is unconditionally drained
    // via `finish_decode_async_slot`, KV slot is NOT committed and is marked dirty (`truncate(0)`).
    let cancel_pos = kv_async.seq_len();
    backbone
        .ensure_decode_capacity(&mut kv_async, cancel_pos + 1)
        .expect("cap before cancel");
    let speculative = backbone
        .decode_step_async_from_id(
            &kv_async,
            cancel_pos,
            tok_async,
            0,
            SamplingParams::greedy(),
        )
        .expect("speculative submit");
    let _discarded = backbone
        .finish_decode_async_slot(speculative, 0)
        .expect("unconditional drain on cancel");
    let _ = kv_async.truncate(0);
    assert_eq!(kv_async.seq_len(), 0);

    // Follow-up request reusing the recycled `kv_async` must match a brand-new `kv_fresh`
    // bit-for-bit across 8 decode steps (zero ghost state in full or sliding-ring KV layers).
    let mut kv_fresh = backbone.allocate_kv_cache(64, 256).expect("kv_fresh");
    let followup = [3u32, 7, 11, 19];
    let followup_cache: Vec<CacheToken> = followup.iter().copied().map(CacheToken::Text).collect();

    backbone
        .prefill_tokens_cancellable(&mut kv_async, &followup, &[], &followup_cache, None)
        .expect("prefill recycled");
    let mut t_rec = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample recycled");

    backbone
        .prefill_tokens_cancellable(&mut kv_fresh, &followup, &[], &followup_cache, None)
        .expect("prefill fresh");
    let mut t_fresh = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample fresh");
    assert_eq!(t_rec, t_fresh, "follow-up prefill token ghost state");

    for step in 0..8usize {
        let p = kv_async.seq_len();
        backbone
            .ensure_decode_capacity(&mut kv_async, p + 1)
            .expect("cap rec");
        let pend = backbone
            .decode_step_async_from_id(&kv_async, p, t_rec, 0, SamplingParams::greedy())
            .expect("rec async");
        let next_rec = backbone
            .finish_decode_async_slot(pend, 0)
            .expect("finish rec");
        kv_async.commit_single_token(CacheToken::Text(t_rec));

        let next_fresh = backbone
            .decode_step(&mut kv_fresh, t_fresh, SamplingParams::greedy())
            .expect("fresh sync");
        assert_eq!(
            next_rec, next_fresh,
            "follow-up step {step}: ghost state leaked after mid-stream cancel"
        );
        t_rec = next_rec;
        t_fresh = next_fresh;
    }
}
