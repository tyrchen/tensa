use std::{fs, sync::Arc};

use rand::SeedableRng;
use tensa_core::DType;
use tensa_cpu::CpuContext;

use super::*;

#[test]
fn test_prepare_for_eval_bf16_preserves_exact_fp32_base_weights() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    let cfg = F5Config {
        dim: 32,
        depth: 1,
        heads: 2,
        dim_head: 16,
        ff_mult: 2,
        text_dim: 16,
        conv_layers: 1,
        text_num_embeds: 64,
        mel_dim: 8,
    };
    let lora = LoraConfig {
        rank: 4,
        alpha: 8.0,
    };
    let mut model = F5DiT::new(&dev, cfg, lora)?;

    // Seed non-zero LoRA B weights so merge/unmerge adds/subtracts a real delta.
    for (name, p) in model.lora_named_parameters() {
        if name.ends_with(".lora_b") {
            let n = p.data().numel();
            let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.1).collect();
            p.set_data(Tensor::from_slice_f32(
                &dev,
                &vals,
                p.data().dims().to_vec(),
            )?);
        }
    }

    let before_out = model.blocks[0].to_out.base.weight.data().to_vec_f32()?;
    let before_ff0 = model.blocks[0].ff0.base.weight.data().to_vec_f32()?;
    let before_ff2 = model.blocks[0].ff2.base.weight.data().to_vec_f32()?;

    // Reversible BF16 eval must NOT round FP32 base weights.
    model.prepare_for_eval(true)?;
    assert_eq!(
        model.blocks[0].to_out.base.weight.data().dtype(),
        DType::F32
    );
    assert_eq!(
        model.blocks[0]
            .infer_cache
            .as_ref()
            .and_then(|c| c.out_weight.as_ref())
            .map(Tensor::dtype),
        Some(DType::BF16)
    );
    model.unmerge_for_training()?;

    for (label, before, after) in [
        (
            "to_out",
            before_out,
            model.blocks[0].to_out.base.weight.data().to_vec_f32()?,
        ),
        (
            "ff0",
            before_ff0,
            model.blocks[0].ff0.base.weight.data().to_vec_f32()?,
        ),
        (
            "ff2",
            before_ff2,
            model.blocks[0].ff2.base.weight.data().to_vec_f32()?,
        ),
    ] {
        let max_err = before
            .iter()
            .zip(after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-6,
            "{label} FP32 base drifted across BF16 eval/unmerge: max_err={max_err}"
        );
    }

    // Standalone destructive BF16 inference must fail closed if unmerge is attempted.
    model.prepare_for_inference(true)?;
    assert!(model.unmerge_for_training().is_err());
    Ok(())
}

#[test]
fn test_load_hf_rejects_malformed_conv_shapes_without_panicking() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    let cfg = F5Config {
        dim: 32,
        depth: 1,
        heads: 2,
        dim_head: 16,
        ff_mult: 2,
        text_dim: 16,
        conv_layers: 1,
        text_num_embeds: 64,
        mel_dim: 8,
    };
    let tmp = tempfile::tempdir()?;
    let ckpt_path = tmp.path().join("bad_conv.safetensors");

    // Build a minimal safetensors whose `dwconv.weight` is undersized ([16, 1, 3] instead of
    // [16, 1, 7]); `load_hf` must return an error instead of panicking on slice indexing.
    let tensors: Vec<(&str, Vec<usize>)> = vec![
        ("transformer.time_embed.time_mlp.0.weight", vec![32, 256]),
        ("transformer.time_embed.time_mlp.0.bias", vec![32]),
        ("transformer.time_embed.time_mlp.2.weight", vec![32, 32]),
        ("transformer.time_embed.time_mlp.2.bias", vec![32]),
        ("transformer.text_embed.text_embed.weight", vec![65, 16]),
        (
            "transformer.text_embed.text_blocks.0.dwconv.weight",
            vec![16, 1, 3],
        ),
    ];
    let buffers: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(k, sh)| {
            let n: usize = sh.iter().product();
            (k, sh, vec![0u8; n * 4])
        })
        .collect();
    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = buffers
        .iter()
        .map(|(k, sh, bytes)| {
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, sh.clone(), bytes)
                .map(|tv| (*k, tv))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    fs::write(&ckpt_path, safetensors::serialize(views, None)?)?;

    let err = F5DiT::load_hf(&dev, &ckpt_path, cfg, LoraConfig::default())
        .expect_err("undersized dwconv.weight must fail with shape error");
    assert!(
        err.to_string().contains("shape mismatch"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn test_cfm_infill_loss_validates_short_sequences_and_mismatched_lens() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    let cfg = F5Config {
        dim: 32,
        depth: 1,
        heads: 2,
        dim_head: 16,
        ff_mult: 2,
        text_dim: 16,
        conv_layers: 1,
        text_num_embeds: 64,
        mel_dim: 8,
    };
    let model = F5DiT::new(&dev, cfg, LoraConfig::default())?;
    let mut rng = StdRng::seed_from_u64(7);

    // Short sequence (seq_len=3 < 4) must succeed cleanly without panicking.
    let short_mel = Tensor::zeros(&dev, [1, 3, 8], DType::F32)?;
    let loss = model.cfm_infill_loss(&short_mel, &[vec![1, 2]], &[3], &mut rng)?;
    assert!(loss.data().item_f32()?.is_finite());

    // Mismatched batch/length arrays or out-of-range valid_lens must return Err.
    assert!(
        model
            .cfm_infill_loss(&short_mel, &[vec![1]], &[3, 3], &mut rng)
            .is_err()
    );
    assert!(
        model
            .cfm_infill_loss(&short_mel, &[vec![1]], &[0], &mut rng)
            .is_err()
    );
    assert!(
        model
            .cfm_infill_loss(&short_mel, &[vec![1]], &[4], &mut rng)
            .is_err()
    );
    Ok(())
}

#[test]
fn test_cfm_distill_loss_backward_and_validation() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    let cfg = F5Config {
        dim: 32,
        depth: 1,
        heads: 2,
        dim_head: 16,
        ff_mult: 2,
        text_dim: 16,
        conv_layers: 1,
        text_num_embeds: 64,
        mel_dim: 8,
    };
    let lora = LoraConfig {
        rank: 4,
        alpha: 8.0,
    };
    let mut teacher = F5DiT::new(&dev, cfg.clone(), lora)?;
    teacher.prepare_for_inference(false)?;
    let student = F5DiT::new(&dev, cfg, lora)?;
    let trainable = student.freeze_base_for_lora();

    let mel = Tensor::rand_range(&dev, [1, 16, 8], -4.0, 0.0)?;
    let mut rng = StdRng::seed_from_u64(11);
    let loss = student.cfm_distill_loss(
        &teacher,
        &mel,
        &[vec![1, 2, 3, 4]],
        &[16],
        6,
        2,
        2.0,
        -1.0,
        true,
        &mut rng,
    )?;
    assert!(loss.data().item_f32()?.is_finite());
    loss.backward()?;
    assert!(trainable.iter().all(|p| p.grad().is_some()));

    // Invalid hyperparameters must fail closed
    assert!(
        student
            .cfm_distill_loss(
                &teacher,
                &mel,
                &[vec![1]],
                &[16],
                0,
                2,
                2.0,
                -1.0,
                true,
                &mut rng
            )
            .is_err()
    );
    assert!(
        student
            .cfm_distill_loss(
                &teacher,
                &mel,
                &[vec![1]],
                &[16],
                6,
                0,
                2.0,
                -1.0,
                true,
                &mut rng
            )
            .is_err()
    );
    Ok(())
}
