//! Metal GPU context, shared synthetic checkpoint, and LoRA training helpers.

#![forbid(unsafe_code)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use tempfile::TempDir;
use tensa_metal::MetalContext;
use tensa_strands_decider::{
    LoraConfig, LoraExample, LoraTarget, LoraTrainer, StrandsDeciderModel,
};

use super::{TestResult, ckpt::build_synthetic_checkpoint_dir};

pub fn shared_metal() -> Arc<MetalContext> {
    static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
    Arc::clone(CTX.get_or_init(|| match MetalContext::new() {
        Ok(c) => Arc::new(c),
        Err(e) => panic!("MetalContext::new failed: {e}"),
    }))
}

pub fn shared_ckpt_dir() -> &'static Path {
    static DIR: OnceLock<TempDir> = OnceLock::new();
    DIR.get_or_init(|| match build_synthetic_checkpoint_dir() {
        Ok(d) => d,
        Err(e) => panic!("build_synthetic_checkpoint_dir failed: {e}"),
    })
    .path()
}

pub fn shared_bf16_model() -> &'static Arc<StrandsDeciderModel<MetalContext>> {
    static MODEL: OnceLock<Arc<StrandsDeciderModel<MetalContext>>> = OnceLock::new();
    MODEL.get_or_init(
        || match StrandsDeciderModel::load(shared_metal(), shared_ckpt_dir()) {
            Ok(m) => Arc::new(m),
            Err(e) => panic!("load shared model failed: {e}"),
        },
    )
}

pub fn load_fresh_model() -> Result<StrandsDeciderModel<MetalContext>, Box<dyn std::error::Error>> {
    Ok(StrandsDeciderModel::load(
        shared_metal(),
        shared_ckpt_dir(),
    )?)
}

pub fn load_fresh_arc_model()
-> Result<Arc<StrandsDeciderModel<MetalContext>>, Box<dyn std::error::Error>> {
    Ok(Arc::new(load_fresh_model()?))
}

pub fn small_lora_config(seed: u64) -> LoraConfig {
    LoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: vec![LoraTarget::QProj, LoraTarget::OProj],
        layer_range: Some((0, 2)),
        seed,
        ..LoraConfig::default()
    }
}

/// Runs `steps` standard zero_grad -> forward_backward -> optim_step iterations on `trainer`.
/// Returns `(loss, grad_norm)` per step.
pub fn train_lora_steps(
    trainer: &mut LoraTrainer<MetalContext>,
    ex: &LoraExample,
    steps: usize,
    lr: f32,
) -> Result<Vec<(f32, f32)>, Box<dyn std::error::Error>> {
    let mut history = Vec::with_capacity(steps);
    for _ in 0..steps {
        trainer.zero_grad()?;
        let st = trainer.forward_backward(ex, 1.0)?;
        assert!(st.loss.is_finite() && st.entropy >= 0.0);
        let opt = trainer.optim_step(lr)?;
        assert!(opt.grad_norm.is_finite());
        history.push((st.loss, opt.grad_norm));
    }
    Ok(history)
}

/// Copies the 3 PEFT adapter files from `src` to `dst` and flips the last byte of the weights.
pub fn copy_and_tamper_peft(src: &Path, dst: &Path, mask: u8) -> TestResult {
    for name in [
        "adapter_model.safetensors",
        "adapter_config.json",
        "manifest.json",
    ] {
        std::fs::copy(src.join(name), dst.join(name))?;
    }
    super::tamper_last_byte(&dst.join("adapter_model.safetensors"), mask)
}
