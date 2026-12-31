#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use half::bf16;

use super::*;
use crate::{
    core::{config::VoxCpmConfig, hub::resolve_model_files},
    metal_runtime::{MetalBuffer, MetalContext, MetalOps, SafetensorsReader, ScratchArena},
};

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn rms(v: &[f32]) -> f32 {
    let sum: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sum / (v.len().max(1) as f64)).sqrt() as f32
}

fn det_f32(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = 0x517c_c1b7_2722_0a95_u64 ^ seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn bf16_buf_to_f32(buf: &MetalBuffer, count: usize) -> Vec<f32> {
    buf.read_vec::<bf16>(0, count)
        .expect("read bf16")
        .into_iter()
        .map(bf16::to_f32)
        .collect()
}

fn verify_checkpoint_forward(model_id: &str) {
    let resolved = match resolve_model_files(model_id) {
        Ok(r) => r,
        Err(_) => return, // Skip if model not cached locally
    };
    let cfg = VoxCpmConfig::from_file(&resolved.config_path).expect("config");
    let quant = cfg.quantization.as_ref();
    let res_cfg = cfg.residual_lm_config();
    let enc_cfg = cfg.loc_enc_lm_config();
    let dit_cfg = cfg.loc_dit_lm_config();

    let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
    let ops = MetalOps::new(ctx.clone()).expect("metal ops");
    let reader = SafetensorsReader::open_files(&resolved.weight_files).expect("reader");
    let met_base = MetalMiniCpmModel::load(&reader, "base_lm", &cfg.lm_config, quant, &ctx, None)
        .expect("met base_lm");
    let met_res = MetalMiniCpmModel::load(&reader, "residual_lm", &res_cfg, quant, &ctx, None)
        .expect("met res_lm");
    let met_enc = MetalLocEnc::load(&reader, "feat_encoder", &enc_cfg, cfg.feat_dim, &ctx, None)
        .expect("met loc_enc");
    let met_fsq = MetalFsq::load(
        &reader,
        "fsq_layer",
        cfg.lm_config.hidden_size,
        cfg.lm_config.hidden_size,
        cfg.scalar_quantization_latent_dim,
        cfg.scalar_quantization_scale,
        &ctx,
        None,
    )
    .expect("met fsq");
    let met_dit = MetalLocDiTV2::load(
        &reader,
        "feat_decoder.estimator",
        &dit_cfg,
        cfg.feat_dim,
        &ctx,
        None,
    )
    .expect("met dit");

    let arena = ScratchArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
    let h_lm = cfg.lm_config.hidden_size;

    // 1. base_lm: verify prefill + KV-cached incremental decode matches full-sequence prefill
    let tok_ids: Vec<i32> = vec![1, 128, 512, 1024, 2048, 101];
    let ids_buf = ctx.buffer_from_slice(&tok_ids).expect("ids");
    let emb_buf = ctx.alloc_buffer(tok_ids.len() * h_lm * 2).expect("emb");
    let full_out = ctx.alloc_buffer(tok_ids.len() * h_lm * 2).expect("full");
    let mut full_cache = met_base.new_cache(&ctx, 128).expect("full cache");
    let mut keepalive = Vec::new();
    let batch = ctx.begin_batch().expect("batch");
    met_base
        .embed_tokens(
            &ops,
            &batch,
            ids_buf.as_slice(),
            emb_buf.as_slice(),
            tok_ids.len(),
            1.0,
        )
        .expect("met emb");
    met_base
        .forward_causal(
            &ops,
            &batch,
            &arena,
            emb_buf.as_slice(),
            full_out.as_slice(),
            tok_ids.len(),
            &mut full_cache,
            &mut keepalive,
        )
        .expect("full prefill");
    batch.commit_and_wait().expect("commit");
    let full_v = bf16_buf_to_f32(&full_out, tok_ids.len() * h_lm);
    assert!(
        full_v.iter().all(|v| v.is_finite()),
        "{model_id} non-finite prefill"
    );
    assert!(rms(&full_v) > 0.05, "{model_id} degenerate prefill");

    // Split same 6 tokens into 3-token prefill + 3 single-token cached decode steps
    let mut inc_cache = met_base.new_cache(&ctx, 128).expect("inc cache");
    let p3_out = ctx.alloc_buffer(3 * h_lm * 2).expect("p3");
    let batch = ctx.begin_batch().expect("batch");
    met_base
        .forward_causal(
            &ops,
            &batch,
            &arena,
            emb_buf.as_slice().subslice(0, 3 * h_lm * 2).expect("sub"),
            p3_out.as_slice(),
            3,
            &mut inc_cache,
            &mut keepalive,
        )
        .expect("p3 prefill");
    batch.commit_and_wait().expect("commit");
    let mut inc_v = bf16_buf_to_f32(&p3_out, 3 * h_lm);
    for step in 3..6usize {
        let step_out = ctx.alloc_buffer(h_lm * 2).expect("step");
        let batch = ctx.begin_batch().expect("batch");
        met_base
            .forward_causal(
                &ops,
                &batch,
                &arena,
                emb_buf
                    .as_slice()
                    .subslice(step * h_lm * 2, h_lm * 2)
                    .expect("sub"),
                step_out.as_slice(),
                1,
                &mut inc_cache,
                &mut keepalive,
            )
            .expect("step decode");
        batch.commit_and_wait().expect("commit");
        inc_v.extend(bf16_buf_to_f32(&step_out, h_lm));
    }
    let cos_kv = cosine_sim(&full_v, &inc_v);
    assert!(
        cos_kv > 0.999,
        "{model_id} base_lm prefill vs incremental KV cache cos={cos_kv}"
    );

    // 2. residual_lm (no_rope = true)
    let res_in_b: Vec<bf16> = det_f32(4 * h_lm, 0.3, 200)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let res_in_buf = ctx.buffer_from_slice(&res_in_b).expect("in");
    let res_out_buf = ctx.alloc_buffer(4 * h_lm * 2).expect("out");
    let mut met_rc = met_res.new_cache(&ctx, 64).expect("rc");
    let batch = ctx.begin_batch().expect("batch");
    met_res
        .forward_causal(
            &ops,
            &batch,
            &arena,
            res_in_buf.as_slice(),
            res_out_buf.as_slice(),
            4,
            &mut met_rc,
            &mut keepalive,
        )
        .expect("met res");
    batch.commit_and_wait().expect("commit");
    let met_res_v = bf16_buf_to_f32(&res_out_buf, 4 * h_lm);
    assert!(met_res_v.iter().all(|v| v.is_finite()) && rms(&met_res_v) > 0.05);

    // 3. FSQ layer
    let fsq_out_buf = ctx.alloc_buffer(4 * h_lm * 2).expect("fsq out");
    let batch = ctx.begin_batch().expect("batch");
    met_fsq
        .forward(
            &ops,
            &batch,
            &arena,
            res_out_buf.as_slice(),
            fsq_out_buf.as_slice(),
            4,
        )
        .expect("met fsq");
    batch.commit_and_wait().expect("commit");
    let met_fsq_v = bf16_buf_to_f32(&fsq_out_buf, 4 * h_lm);
    assert!(met_fsq_v.iter().all(|v| v.is_finite()) && rms(&met_fsq_v) > 0.01);

    // 4. LocEnc (3 patches of [P=4, D=64])
    let n_p = 3usize;
    let p_sz = cfg.patch_size;
    let f_dim = cfg.feat_dim;
    let enc_in_b: Vec<bf16> = det_f32(n_p * p_sz * f_dim, 0.5, 300)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let enc_in_buf = ctx.buffer_from_slice(&enc_in_b).expect("enc in");
    let enc_out_buf = ctx
        .alloc_buffer(n_p * cfg.encoder_config.hidden_dim * 2)
        .expect("enc out");
    let batch = ctx.begin_batch().expect("batch");
    met_enc
        .forward(
            &ops,
            &batch,
            &arena,
            enc_in_buf.as_slice(),
            enc_out_buf.as_slice(),
            n_p,
            p_sz,
            &mut keepalive,
        )
        .expect("met enc");
    batch.commit_and_wait().expect("commit");
    let met_enc_v = bf16_buf_to_f32(&enc_out_buf, n_p * cfg.encoder_config.hidden_dim);
    assert!(met_enc_v.iter().all(|v| v.is_finite()) && rms(&met_enc_v) > 0.05);

    // 5. LocDiT V2 + UnifiedCfm (CFG-Zero* 2-step Euler ODE)
    let dit_h = cfg.dit_config.hidden_dim;
    let x_pc_f = det_f32(p_sz * f_dim, 0.7, 400);
    let cond_b: Vec<bf16> = det_f32(p_sz * f_dim, 0.5, 401)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let mu_b: Vec<bf16> = det_f32(2 * dit_h, 0.4, 402)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let met_cfm = MetalUnifiedCfm::new(
        cfg.feat_dim,
        cfg.dit_config.cfm_config.clone(),
        met_dit,
        cfg.dit_config.mean_mode,
    );
    let x_f32_buf = ctx.buffer_from_slice(&x_pc_f).expect("x_f32");
    let mu_buf = ctx.buffer_from_slice(&mu_b).expect("mu");
    let cond_buf = ctx.buffer_from_slice(&cond_b).expect("cond");
    let batch = ctx.begin_batch().expect("batch");
    met_cfm
        .solve_euler_in_batch(
            &ops,
            &batch,
            &arena,
            x_f32_buf.as_slice(),
            mu_buf.as_slice(),
            cond_buf.as_slice(),
            p_sz,
            CfmSampleOptions {
                n_timesteps: 2,
                patch_size: p_sz,
                temperature: 1.0,
                cfg_value: 2.0,
                use_cfg_zero_star: true,
            },
            &mut keepalive,
        )
        .expect("cfm");
    batch.commit_and_wait().expect("commit");
    let met_x_after = x_f32_buf.read_vec::<f32>(0, p_sz * f_dim).expect("read");
    assert!(met_x_after.iter().all(|v| v.is_finite()) && rms(&met_x_after) > 0.05);
}

#[test]
fn test_should_run_all_transformer_and_dit_modules_on_8bit_and_bf16() {
    verify_checkpoint_forward("mlx-community/VoxCPM2-8bit");
    verify_checkpoint_forward("mlx-community/VoxCPM2-bf16");
}
