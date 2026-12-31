#![allow(clippy::unwrap_used, clippy::cast_precision_loss)]

use std::{collections::BTreeMap, fs, sync::Arc};

use half::bf16;

use super::LtxDitModel;
use crate::{
    core::{AudioLatentShape, VideoLatentShape},
    metal_runtime::{MetalContext, MetalOps},
};

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn synthetic_dual_stream_dit_and_connectors_run_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mini_dit.safetensors");

    let v_heads = 2usize;
    let v_hd = 64usize; // v_dim = 128
    let v_dim = v_heads * v_hd;
    let a_heads = 2usize;
    let a_hd = 32usize; // a_dim = 64
    let a_dim = a_heads * a_hd;
    let in_ch = 16usize;
    let num_regs = 4usize;

    let cfg = serde_json::json!({
        "transformer": {
            "num_attention_heads": v_heads,
            "attention_head_dim": v_hd,
            "in_channels": in_ch,
            "out_channels": in_ch,
            "num_layers": 1,
            "cross_attention_dim": v_dim,
            "norm_eps": 1e-6,
            "positional_embedding_theta": 10000.0,
            "positional_embedding_max_pos": [20.0, 2048.0, 2048.0],
            "timestep_scale_multiplier": 1000.0,
            "av_ca_timestep_scale_multiplier": 1000.0,
            "audio_num_attention_heads": a_heads,
            "audio_attention_head_dim": a_hd,
            "audio_out_channels": in_ch,
            "audio_cross_attention_dim": a_dim,
            "audio_positional_embedding_max_pos": [20.0],
            "apply_gated_attention": true,
            "cross_attention_adaln": true,
            "connector_num_layers": 1,
            "connector_num_attention_heads": v_heads,
            "connector_attention_head_dim": v_hd,
            "audio_connector_num_attention_heads": a_heads,
            "audio_connector_attention_head_dim": a_hd,
            "connector_num_learnable_registers": num_regs,
            "connector_positional_embedding_max_pos": [4096.0],
            "connector_norm_output": true,
            "connector_apply_gated_attention": true
        }
    });

    struct Writer {
        payload: Vec<u8>,
        header: BTreeMap<String, serde_json::Value>,
    }
    impl Writer {
        fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
            let start = self.payload.len();
            self.payload.extend_from_slice(&bytes);
            let end = self.payload.len();
            self.header.insert(
                name.to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        fn add_bf16_linear(&mut self, prefix: &str, out_f: usize, in_f: usize) {
            self.add(
                &format!("{prefix}.weight"),
                "BF16",
                vec![out_f, in_f],
                bf16_bytes(&vec![0.01; out_f * in_f]),
            );
            self.add(
                &format!("{prefix}.bias"),
                "BF16",
                vec![out_f],
                bf16_bytes(&vec![0.0; out_f]),
            );
        }
        fn add_convrot_linear(&mut self, prefix: &str, out_f: usize, in_f: usize, g: usize) {
            let w: Vec<u8> = (0..out_f * in_f)
                .map(|i| (((i * 7 + 3) % 13) as i8 - 6) as u8)
                .collect();
            let s = f32_bytes(&vec![0.005; out_f]);
            let cq =
                format!(r#"{{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":{g}}}"#)
                    .into_bytes();
            self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w);
            self.add(&format!("{prefix}.weight_scale"), "F32", vec![out_f, 1], s);
            self.add(&format!("{prefix}.comfy_quant"), "U8", vec![cq.len()], cq);
            self.add(
                &format!("{prefix}.bias"),
                "BF16",
                vec![out_f],
                bf16_bytes(&vec![0.0; out_f]),
            );
        }
        fn add_adaln(&mut self, prefix: &str, dim: usize, mult: usize) {
            self.add_bf16_linear(&format!("{prefix}.emb.timestep_embedder.linear_1"), dim, 64);
            self.add_bf16_linear(
                &format!("{prefix}.emb.timestep_embedder.linear_2"),
                dim,
                dim,
            );
            self.add_bf16_linear(&format!("{prefix}.linear"), dim * mult, dim);
        }
        #[allow(clippy::too_many_arguments)]
        fn add_attn(
            &mut self,
            prefix: &str,
            q_in: usize,
            kv_in: usize,
            inner: usize,
            out_dim: usize,
            heads: usize,
            g: usize,
        ) {
            self.add_convrot_linear(&format!("{prefix}.to_q"), inner, q_in, g);
            self.add_convrot_linear(&format!("{prefix}.to_k"), inner, kv_in, g);
            self.add_convrot_linear(&format!("{prefix}.to_v"), inner, kv_in, g);
            self.add_convrot_linear(&format!("{prefix}.to_out.0"), out_dim, inner, g);
            self.add(
                &format!("{prefix}.q_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            self.add(
                &format!("{prefix}.k_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            self.add_bf16_linear(&format!("{prefix}.to_gate_logits"), heads, q_in);
        }
    }

    let mut w = Writer {
        payload: Vec::new(),
        header: BTreeMap::new(),
    };
    w.header.insert(
        "__metadata__".to_owned(),
        serde_json::json!({"config": cfg.to_string()}),
    );
    let p = "model.diffusion_model.";

    // Connectors
    w.add(
        &format!("{p}video_embeddings_connector.learnable_registers"),
        "BF16",
        vec![num_regs, v_dim],
        bf16_bytes(&vec![0.1; num_regs * v_dim]),
    );
    w.add_attn(
        &format!("{p}video_embeddings_connector.transformer_1d_blocks.0.attn1"),
        v_dim,
        v_dim,
        v_dim,
        v_dim,
        v_heads,
        64,
    );
    w.add_convrot_linear(
        &format!("{p}video_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj"),
        v_dim * 2,
        v_dim,
        64,
    );
    w.add_convrot_linear(
        &format!("{p}video_embeddings_connector.transformer_1d_blocks.0.ff.net.2"),
        v_dim,
        v_dim * 2,
        64,
    );

    w.add(
        &format!("{p}audio_embeddings_connector.learnable_registers"),
        "BF16",
        vec![num_regs, a_dim],
        bf16_bytes(&vec![0.1; num_regs * a_dim]),
    );
    w.add_attn(
        &format!("{p}audio_embeddings_connector.transformer_1d_blocks.0.attn1"),
        a_dim,
        a_dim,
        a_dim,
        a_dim,
        a_heads,
        64,
    );
    w.add_convrot_linear(
        &format!("{p}audio_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj"),
        a_dim * 2,
        a_dim,
        64,
    );
    w.add_convrot_linear(
        &format!("{p}audio_embeddings_connector.transformer_1d_blocks.0.ff.net.2"),
        a_dim,
        a_dim * 2,
        64,
    );

    // Top-level proj & AdaLN
    w.add_bf16_linear(&format!("{p}patchify_proj"), v_dim, in_ch);
    w.add_bf16_linear(&format!("{p}audio_patchify_proj"), a_dim, in_ch);
    w.add_bf16_linear(&format!("{p}proj_out"), in_ch, v_dim);
    w.add_bf16_linear(&format!("{p}audio_proj_out"), in_ch, a_dim);
    w.add(
        &format!("{p}scale_shift_table"),
        "F32",
        vec![2, v_dim],
        f32_bytes(&vec![0.0; 2 * v_dim]),
    );
    w.add(
        &format!("{p}audio_scale_shift_table"),
        "F32",
        vec![2, a_dim],
        f32_bytes(&vec![0.0; 2 * a_dim]),
    );

    w.add_adaln(&format!("{p}adaln_single"), v_dim, 9);
    w.add_adaln(&format!("{p}audio_adaln_single"), a_dim, 9);
    w.add_adaln(&format!("{p}prompt_adaln_single"), v_dim, 2);
    w.add_adaln(&format!("{p}audio_prompt_adaln_single"), a_dim, 2);
    w.add_adaln(
        &format!("{p}av_ca_video_scale_shift_adaln_single"),
        v_dim,
        4,
    );
    w.add_adaln(
        &format!("{p}av_ca_audio_scale_shift_adaln_single"),
        a_dim,
        4,
    );
    w.add_adaln(&format!("{p}av_ca_a2v_gate_adaln_single"), v_dim, 1);
    w.add_adaln(&format!("{p}av_ca_v2a_gate_adaln_single"), a_dim, 1);

    // Block 0
    let b0 = format!("{p}transformer_blocks.0");
    w.add_attn(
        &format!("{b0}.attn1"),
        v_dim,
        v_dim,
        v_dim,
        v_dim,
        v_heads,
        64,
    );
    w.add_attn(
        &format!("{b0}.attn2"),
        v_dim,
        v_dim,
        v_dim,
        v_dim,
        v_heads,
        64,
    );
    w.add_convrot_linear(&format!("{b0}.ff.net.0.proj"), v_dim * 2, v_dim, 64);
    w.add_convrot_linear(&format!("{b0}.ff.net.2"), v_dim, v_dim * 2, 64);
    w.add(
        &format!("{b0}.scale_shift_table"),
        "F32",
        vec![9, v_dim],
        f32_bytes(&vec![0.0; 9 * v_dim]),
    );
    w.add(
        &format!("{b0}.prompt_scale_shift_table"),
        "F32",
        vec![2, v_dim],
        f32_bytes(&vec![0.0; 2 * v_dim]),
    );

    w.add_attn(
        &format!("{b0}.audio_attn1"),
        a_dim,
        a_dim,
        a_dim,
        a_dim,
        a_heads,
        64,
    );
    w.add_attn(
        &format!("{b0}.audio_attn2"),
        a_dim,
        a_dim,
        a_dim,
        a_dim,
        a_heads,
        64,
    );
    w.add_convrot_linear(&format!("{b0}.audio_ff.net.0.proj"), a_dim * 2, a_dim, 64);
    w.add_convrot_linear(&format!("{b0}.audio_ff.net.2"), a_dim, a_dim * 2, 64);
    w.add(
        &format!("{b0}.audio_scale_shift_table"),
        "F32",
        vec![9, a_dim],
        f32_bytes(&vec![0.0; 9 * a_dim]),
    );
    w.add(
        &format!("{b0}.audio_prompt_scale_shift_table"),
        "F32",
        vec![2, a_dim],
        f32_bytes(&vec![0.0; 2 * a_dim]),
    );

    w.add_attn(
        &format!("{b0}.audio_to_video_attn"),
        v_dim,
        a_dim,
        a_dim,
        v_dim,
        a_heads,
        64,
    );
    w.add_attn(
        &format!("{b0}.video_to_audio_attn"),
        a_dim,
        v_dim,
        a_dim,
        a_dim,
        a_heads,
        64,
    );
    w.add(
        &format!("{b0}.scale_shift_table_a2v_ca_video"),
        "F32",
        vec![5, v_dim],
        f32_bytes(&vec![0.0; 5 * v_dim]),
    );
    w.add(
        &format!("{b0}.scale_shift_table_a2v_ca_audio"),
        "F32",
        vec![5, a_dim],
        f32_bytes(&vec![0.0; 5 * a_dim]),
    );

    let hdr_json = serde_json::to_vec(&w.header).unwrap();
    let mut file = Vec::with_capacity(8 + hdr_json.len() + w.payload.len());
    file.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    file.extend_from_slice(&hdr_json);
    file.extend_from_slice(&w.payload);
    #[allow(clippy::disallowed_methods)]
    fs::write(&path, file).unwrap();

    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = Arc::new(MetalOps::new(ctx.clone()).unwrap());
    let dit = LtxDitModel::load(ctx, ops, &path).unwrap();

    let text_len = 8usize;
    let mask = [0u32, 0, 1, 1, 1, 1, 1, 1];
    let v_feat = vec![bf16::from_f32(0.2); text_len * v_dim];
    let a_feat = vec![bf16::from_f32(-0.15); text_len * a_dim];
    let (v_ctx, a_ctx) = dit.prepare_text_contexts(&v_feat, &a_feat, &mask).unwrap();

    let v_shape = VideoLatentShape {
        batch: 1,
        channels: in_ch,
        frames: 2,
        height: 2,
        width: 4,
    };
    let a_shape = AudioLatentShape {
        batch: 1,
        channels: 2,
        frames: 6,
        mel_bins: 8,
    };
    let v_lat = vec![0.1_f32; v_shape.num_tokens() * in_ch];
    let a_lat = vec![-0.1_f32; a_shape.num_tokens() * in_ch];

    let out = dit
        .forward_step(
            &v_lat,
            v_shape,
            Some(&a_lat),
            Some(a_shape),
            &v_ctx,
            Some(&a_ctx),
            text_len,
            0.909_375,
            24.0,
        )
        .unwrap();
    assert_eq!(out.video_velocity.len(), v_shape.num_tokens() * in_ch);
    assert!(out.video_velocity.iter().all(|v| v.is_finite()));
    let a_vel = out.audio_velocity.unwrap();
    assert_eq!(a_vel.len(), a_shape.num_tokens() * in_ch);
    assert!(a_vel.iter().all(|v| v.is_finite()));
}
