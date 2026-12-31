//! Real-GPU CUDA Graph E2E parity & cache-reset verification for `tensa-cohere-asr`
//! (`CohereAsrModel::encode_decoder_step_batched` `seq_len == 1` zero-update graph capture).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::{TempDir, tempdir};
use tensa_cohere_asr::{
    core::MelSpectrogram,
    engine::{ModelConfig, Precision, model::CohereAsrModel},
};

const D_ENC: usize = 128;
const ENC_LAYERS: usize = 2;
const ENC_HEADS: usize = 2;
const ENC_INTER: usize = 256;
const C_SUB: usize = 16;
const NUM_MELS: usize = 128;
const CONV_K: usize = 9;

const D_DEC: usize = 128;
const DEC_LAYERS: usize = 2;
const DEC_Q_HEADS: usize = 2;
const DEC_KV_HEADS: usize = 1;
const DEC_HEAD_DIM: usize = 64;
const DEC_INTER: usize = 256;
const VOCAB_SIZE: usize = 64;

const CTC_VOCAB: usize = 32;
const C_ALIGN: usize = 32;
const SUB_FACTOR: usize = 8;

fn try_cuda_ctx() -> Option<Arc<tensa_cuda::CudaContext>> {
    match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Some(Arc::new(c)),
        Err(tensa_core::BackendError::NoDevice) => None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    }
}

fn bf16_bytes_sin(count: usize, seed: f32, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = (((i as f32) * 0.031 + seed).sin()) * scale;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn bf16_bytes_const(count: usize, val: f32) -> Vec<u8> {
    let bits = bf16::from_f32(val).to_le_bytes();
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        out.extend_from_slice(&bits);
    }
    out
}

fn build_synthetic_asr_checkpoint() -> TempDir {
    let dir = tempdir().expect("tempdir");

    let config_json = serde_json::json!({
        "encoder_config": {
            "hidden_size": D_ENC,
            "num_hidden_layers": ENC_LAYERS,
            "num_attention_heads": ENC_HEADS,
            "intermediate_size": ENC_INTER,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000.0 },
            "conv_kernel_size": CONV_K,
            "subsampling_factor": SUB_FACTOR,
            "subsampling_conv_channels": C_SUB,
            "num_mel_bins": NUM_MELS,
            "feed_forward_residual_scale": 0.5
        },
        "decoder_config": {
            "vocab_size": VOCAB_SIZE,
            "hidden_size": D_DEC,
            "num_hidden_layers": DEC_LAYERS,
            "num_attention_heads": DEC_Q_HEADS,
            "num_key_value_heads": DEC_KV_HEADS,
            "head_dim": DEC_HEAD_DIM,
            "intermediate_size": DEC_INTER,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000.0 },
            "max_position_embeddings": 1024
        },
        "alignment_head_config": {
            "word_timestamp_layer": 0,
            "vocab_size": CTC_VOCAB,
            "word_boundary_layer": 1,
            "hidden_size": C_ALIGN,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2]
        },
        "vocab_size": VOCAB_SIZE,
        "decoder_start_token_id": 4,
        "eos_token_id": 3,
        "pad_token_id": 2
    });
    std::fs::write(dir.path().join("config.json"), config_json.to_string()).expect("config.json");

    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let add = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
               name: &str,
               shape: Vec<usize>,
               seed: f32| {
        let elems: usize = shape.iter().product();
        t.insert(name.to_owned(), (shape, bf16_bytes_sin(elems, seed, 0.04)));
    };
    let add_const = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                     name: &str,
                     shape: Vec<usize>,
                     val: f32| {
        let elems: usize = shape.iter().product();
        t.insert(name.to_owned(), (shape, bf16_bytes_const(elems, val)));
    };

    // Subsampler
    add(
        &mut tensors,
        "encoder.pre_encode.conv.0.weight",
        vec![C_SUB, 1, 3, 3],
        0.1,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.0.bias",
        vec![C_SUB],
        0.2,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.2.weight",
        vec![C_SUB, 1, 3, 3],
        0.3,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.2.bias",
        vec![C_SUB],
        0.4,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.3.weight",
        vec![C_SUB, C_SUB, 1, 1],
        0.5,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.3.bias",
        vec![C_SUB],
        0.6,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.5.weight",
        vec![C_SUB, 1, 3, 3],
        0.7,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.5.bias",
        vec![C_SUB],
        0.8,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.6.weight",
        vec![C_SUB, C_SUB, 1, 1],
        0.9,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.conv.6.bias",
        vec![C_SUB],
        1.0,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.out.weight",
        vec![D_ENC, C_SUB * 16],
        1.1,
    );
    add(
        &mut tensors,
        "encoder.pre_encode.out.bias",
        vec![D_ENC],
        1.2,
    );

    // FastConformer encoder
    for i in 0..ENC_LAYERS {
        let p = format!("encoder.layers.{i}");
        let s = 2.0 + (i as f32) * 3.0;
        add_const(
            &mut tensors,
            &format!("{p}.norm_feed_forward1.weight"),
            vec![D_ENC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward1.gate_proj.weight"),
            vec![ENC_INTER, D_ENC],
            s + 0.1,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward1.gate_proj.bias"),
            vec![ENC_INTER],
            s + 0.2,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward1.up_proj.weight"),
            vec![ENC_INTER, D_ENC],
            s + 0.3,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward1.up_proj.bias"),
            vec![ENC_INTER],
            s + 0.4,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward1.down_proj.weight"),
            vec![D_ENC, ENC_INTER],
            s + 0.5,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward1.down_proj.bias"),
            vec![D_ENC],
            s + 0.6,
        );

        add_const(
            &mut tensors,
            &format!("{p}.norm_self_att.weight"),
            vec![D_ENC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attn.linear_q.weight"),
            vec![D_ENC, D_ENC],
            s + 0.7,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attn.linear_k.weight"),
            vec![D_ENC, D_ENC],
            s + 0.8,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attn.linear_v.weight"),
            vec![D_ENC, D_ENC],
            s + 0.9,
        );
        add_const(
            &mut tensors,
            &format!("{p}.self_attn.q_norm.weight"),
            vec![D_ENC / ENC_HEADS],
            1.0,
        );
        add_const(
            &mut tensors,
            &format!("{p}.self_attn.k_norm.weight"),
            vec![D_ENC / ENC_HEADS],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attn.linear_out.weight"),
            vec![D_ENC, D_ENC],
            s + 1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attn.linear_out.bias"),
            vec![D_ENC],
            s + 1.1,
        );

        add_const(
            &mut tensors,
            &format!("{p}.norm_conv.weight"),
            vec![D_ENC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.conv.pointwise_conv1.weight"),
            vec![2 * D_ENC, D_ENC, 1],
            s + 1.2,
        );
        add(
            &mut tensors,
            &format!("{p}.conv.pointwise_conv1.bias"),
            vec![2 * D_ENC],
            s + 1.3,
        );
        add(
            &mut tensors,
            &format!("{p}.conv.depthwise_conv.weight"),
            vec![D_ENC, 1, CONV_K],
            s + 1.4,
        );
        add(
            &mut tensors,
            &format!("{p}.conv.depthwise_conv.bias"),
            vec![D_ENC],
            s + 1.5,
        );
        add_const(
            &mut tensors,
            &format!("{p}.conv.batch_norm.weight"),
            vec![D_ENC],
            1.0,
        );
        add_const(
            &mut tensors,
            &format!("{p}.conv.batch_norm.bias"),
            vec![D_ENC],
            0.0,
        );
        add_const(
            &mut tensors,
            &format!("{p}.conv.batch_norm.running_mean"),
            vec![D_ENC],
            0.0,
        );
        add_const(
            &mut tensors,
            &format!("{p}.conv.batch_norm.running_var"),
            vec![D_ENC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.conv.pointwise_conv2.weight"),
            vec![D_ENC, D_ENC, 1],
            s + 1.6,
        );
        add(
            &mut tensors,
            &format!("{p}.conv.pointwise_conv2.bias"),
            vec![D_ENC],
            s + 1.7,
        );

        add_const(
            &mut tensors,
            &format!("{p}.norm_feed_forward2.weight"),
            vec![D_ENC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward2.gate_proj.weight"),
            vec![ENC_INTER, D_ENC],
            s + 1.8,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward2.gate_proj.bias"),
            vec![ENC_INTER],
            s + 1.9,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward2.up_proj.weight"),
            vec![ENC_INTER, D_ENC],
            s + 2.0,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward2.up_proj.bias"),
            vec![ENC_INTER],
            s + 2.1,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward2.down_proj.weight"),
            vec![D_ENC, ENC_INTER],
            s + 2.2,
        );
        add(
            &mut tensors,
            &format!("{p}.feed_forward2.down_proj.bias"),
            vec![D_ENC],
            s + 2.3,
        );
    }

    add_const(&mut tensors, "encoder.final_norm.weight", vec![D_ENC], 1.0);
    add(
        &mut tensors,
        "transf_decoder._decoder.encoder_bridge.weight",
        vec![D_DEC, D_ENC],
        9.0,
    );

    // Zero out EOS row (token 3) so greedy decode never terminates before all 8 steps finish.
    let mut emb = bf16_bytes_sin(VOCAB_SIZE * D_DEC, 9.5, 0.04);
    let eos_row_start = 3 * D_DEC * 2;
    let eos_row_end = 4 * D_DEC * 2;
    emb[eos_row_start..eos_row_end].fill(0);
    tensors.insert(
        "transf_decoder._decoder.embedding.token_embedding.weight".to_owned(),
        (vec![VOCAB_SIZE, D_DEC], emb),
    );

    // Decoder layers
    let kv_dim = DEC_KV_HEADS * DEC_HEAD_DIM;
    for i in 0..DEC_LAYERS {
        let p = format!("transf_decoder._decoder.layers.{i}");
        let s = 11.0 + (i as f32) * 3.0;
        add_const(
            &mut tensors,
            &format!("{p}.self_norm.weight"),
            vec![D_DEC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attention.q_proj.weight"),
            vec![D_DEC, D_DEC],
            s + 0.1,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attention.k_proj.weight"),
            vec![kv_dim, D_DEC],
            s + 0.2,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attention.v_proj.weight"),
            vec![kv_dim, D_DEC],
            s + 0.3,
        );
        add(
            &mut tensors,
            &format!("{p}.self_attention.o_proj.weight"),
            vec![D_DEC, D_DEC],
            s + 0.4,
        );
        add_const(
            &mut tensors,
            &format!("{p}.self_attention.q_norm.weight"),
            vec![DEC_HEAD_DIM],
            1.0,
        );
        add_const(
            &mut tensors,
            &format!("{p}.self_attention.k_norm.weight"),
            vec![DEC_HEAD_DIM],
            1.0,
        );

        add_const(
            &mut tensors,
            &format!("{p}.cross_norm.weight"),
            vec![D_DEC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.cross_attention.q_proj.weight"),
            vec![D_DEC, D_DEC],
            s + 0.5,
        );
        add(
            &mut tensors,
            &format!("{p}.cross_attention.k_proj.weight"),
            vec![D_DEC, D_DEC],
            s + 0.6,
        );
        add(
            &mut tensors,
            &format!("{p}.cross_attention.v_proj.weight"),
            vec![D_DEC, D_DEC],
            s + 0.7,
        );
        add(
            &mut tensors,
            &format!("{p}.cross_attention.o_proj.weight"),
            vec![D_DEC, D_DEC],
            s + 0.8,
        );
        add_const(
            &mut tensors,
            &format!("{p}.cross_attention.q_norm.weight"),
            vec![DEC_HEAD_DIM],
            1.0,
        );
        add_const(
            &mut tensors,
            &format!("{p}.cross_attention.k_norm.weight"),
            vec![DEC_HEAD_DIM],
            1.0,
        );

        add_const(
            &mut tensors,
            &format!("{p}.ffn_norm.weight"),
            vec![D_DEC],
            1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.ffn.gate_proj.weight"),
            vec![DEC_INTER, D_DEC],
            s + 0.9,
        );
        add(
            &mut tensors,
            &format!("{p}.ffn.up_proj.weight"),
            vec![DEC_INTER, D_DEC],
            s + 1.0,
        );
        add(
            &mut tensors,
            &format!("{p}.ffn.down_proj.weight"),
            vec![D_DEC, DEC_INTER],
            s + 1.1,
        );
    }
    add_const(
        &mut tensors,
        "transf_decoder._decoder.final_norm.weight",
        vec![D_DEC],
        1.0,
    );

    // Alignment heads
    add(
        &mut tensors,
        "aux_ctc.heads.0.net.1.weight",
        vec![CTC_VOCAB, D_ENC],
        18.0,
    );
    add(
        &mut tensors,
        "aux_ctc.heads.0.net.1.bias",
        vec![CTC_VOCAB],
        18.1,
    );
    add(
        &mut tensors,
        "aux_ctc.boundary_head.enc_proj.weight",
        vec![C_ALIGN, D_ENC],
        18.2,
    );
    add(
        &mut tensors,
        "aux_ctc.boundary_head.enc_proj.bias",
        vec![C_ALIGN],
        18.3,
    );
    add(
        &mut tensors,
        "aux_ctc.boundary_head.sub",
        vec![SUB_FACTOR, C_ALIGN],
        18.4,
    );
    add(
        &mut tensors,
        "aux_ctc.boundary_head.mel_proj.weight",
        vec![C_ALIGN, NUM_MELS, 5],
        18.5,
    );
    add(
        &mut tensors,
        "aux_ctc.boundary_head.mel_proj.bias",
        vec![C_ALIGN],
        18.6,
    );
    for idx in 0..2 {
        let bp = format!("aux_ctc.boundary_head.blocks.{idx}");
        let s = 19.0 + (idx as f32);
        add_const(
            &mut tensors,
            &format!("{bp}.norm.weight"),
            vec![C_ALIGN],
            1.0,
        );
        add_const(&mut tensors, &format!("{bp}.norm.bias"), vec![C_ALIGN], 0.0);
        add(
            &mut tensors,
            &format!("{bp}.conv.weight"),
            vec![C_ALIGN, C_ALIGN, 5],
            s + 0.1,
        );
        add(
            &mut tensors,
            &format!("{bp}.conv.bias"),
            vec![C_ALIGN],
            s + 0.2,
        );
        add(
            &mut tensors,
            &format!("{bp}.pw.weight"),
            vec![C_ALIGN, C_ALIGN],
            s + 0.3,
        );
        add(
            &mut tensors,
            &format!("{bp}.pw.bias"),
            vec![C_ALIGN],
            s + 0.4,
        );
    }
    add(
        &mut tensors,
        "aux_ctc.boundary_head.out.weight",
        vec![2, C_ALIGN],
        21.0,
    );
    add(
        &mut tensors,
        "aux_ctc.boundary_head.out.bias",
        vec![2],
        21.1,
    );

    let views: BTreeMap<String, TensorView<'_>> = tensors
        .iter()
        .map(|(k, (shape, bytes))| {
            (
                k.clone(),
                TensorView::new(Dtype::BF16, shape.clone(), bytes).expect("TensorView"),
            )
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .expect("serialize model.safetensors");
    dir
}

fn synthetic_mel(frames: usize, seed: f32) -> MelSpectrogram {
    let data: Vec<f32> = (0..frames * NUM_MELS)
        .map(|i| ((i as f32) * 0.017 + seed).sin() * 0.5)
        .collect();
    MelSpectrogram {
        total_frames: frames,
        valid_frames: frames - 1,
        num_mel_bins: NUM_MELS,
        data,
    }
}

#[test]
fn cohere_asr_cuda_graph_seq1_decode_parity_and_cache_reset() {
    let Some(cuda) = try_cuda_ctx() else {
        return;
    };
    let dir = build_synthetic_asr_checkpoint();
    let cfg = ModelConfig::load_from_dir(dir.path()).expect("ModelConfig");
    let mut model =
        CohereAsrModel::load_on(cuda, dir.path(), cfg, Precision::Bf16).expect("load_on");

    // 1. Encode chunk A (64 mel frames) and compare eager vs graphed greedy decode over 8 steps.
    let mel_a = synthetic_mel(64, 0.3);
    let _ = model.encode_chunk(&mel_a, false).expect("encode_chunk A");

    let prompt = [5u32, 6, 11, 7];
    model.set_decode_graph_enabled(false);
    let eager_a = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("eager decode A");
    assert_eq!(eager_a.token_ids.len(), 8);
    assert_eq!(model.decode_graph_stats().captures, 0);

    model.set_decode_graph_enabled(true);
    let graphed_a = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("graphed decode A");
    assert_eq!(
        graphed_a.token_ids, eager_a.token_ids,
        "graphed seq_len==1 decode diverged from eager on chunk A"
    );

    let stats_a = model.decode_graph_stats();
    assert!(
        stats_a.captures >= 1 && stats_a.replays >= 1 && stats_a.capture_fallbacks == 0,
        "expected CUDA Graph capture+replay on cohere-asr: {stats_a:?}"
    );

    // 2. Encode chunk B (different encoder length -> valid_enc key change) and verify cache reset +
    //    re-capture parity with zero ghost state.
    let mel_b = synthetic_mel(96, 1.9);
    let _ = model.encode_chunk(&mel_b, false).expect("encode_chunk B");

    model.set_decode_graph_enabled(false);
    let eager_b = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("eager decode B");
    assert_eq!(eager_b.token_ids.len(), 8);

    model.set_decode_graph_enabled(true);
    let graphed_b = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("graphed decode B");
    assert_eq!(
        graphed_b.token_ids, eager_b.token_ids,
        "graphed seq_len==1 decode diverged from eager after cache reset on chunk B"
    );

    let stats_b = model.decode_graph_stats();
    assert!(
        stats_b.captures > stats_a.captures && stats_b.replays > stats_a.replays,
        "expected clean re-capture on new valid_enc: a={stats_a:?} b={stats_b:?}"
    );
}
