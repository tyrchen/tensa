//! Shared Metal GPU buffer helpers, synthetic model loaders, and `OnceLock` rig.

#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use half::bf16;
use tempfile::TempDir;
use tensa_core::{Backend, SafetensorsRepo};
use tensa_fish_realtime::{
    atd::FishAtdModel,
    audio_encoder::{FishAudioEncoder, FishAudioKernels},
    thinker::FishThinkerModel,
};
use tensa_metal::{MetalBuffer, MetalContext};
use tensa_qwen4_backend::Qwen4Kernels;

use super::ckpt::{
    build_synthetic_atd_checkpoint, build_synthetic_thinker_checkpoint, compact_atd_config,
};

pub fn read_bf16_buf(
    dev: &MetalContext,
    buf: &MetalBuffer,
    elems: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut bytes = vec![0_u8; elems * 2];
    dev.read_device_bytes_at(buf, 0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_le_bytes(b).to_f32())
        .collect())
}

pub type LoadedAtdModel = (TempDir, Arc<FishAtdModel<MetalContext>>);
pub type LoadedThinkerModel = (TempDir, FishThinkerModel<MetalContext>);

pub fn load_synthetic_atd_model(
    distinct_state_embeds: bool,
) -> Result<LoadedAtdModel, Box<dyn std::error::Error>> {
    let dir = build_synthetic_atd_checkpoint(distinct_state_embeds)?;
    let dev = Arc::new(MetalContext::new()?);
    let model = Arc::new(FishAtdModel::load(dev, dir.path())?);
    Ok((dir, model))
}

pub fn load_synthetic_thinker_model(
    with_tokenizer: bool,
) -> Result<LoadedThinkerModel, Box<dyn std::error::Error>> {
    let dir = build_synthetic_thinker_checkpoint(with_tokenizer)?;
    let dev = Arc::new(MetalContext::new()?);
    let model = FishThinkerModel::load(dev, dir.path())?;
    Ok((dir, model))
}

pub struct SharedMetalRig {
    _atd_dir: TempDir,
    _thinker_dir: TempDir,
    pub dev: Arc<MetalContext>,
    pub audio_k: FishAudioKernels<MetalContext>,
    pub qwen_k: Qwen4Kernels<MetalContext>,
    pub atd_model: Arc<FishAtdModel<MetalContext>>,
    pub thinker_model: Arc<FishThinkerModel<MetalContext>>,
    pub standalone_encoder: FishAudioEncoder<MetalContext>,
}

pub fn shared_metal_rig() -> &'static SharedMetalRig {
    static RIG: OnceLock<SharedMetalRig> = OnceLock::new();
    RIG.get_or_init(|| {
        let atd_dir =
            build_synthetic_atd_checkpoint(true).unwrap_or_else(|e| panic!("atd ckpt: {e}"));
        let thinker_dir = build_synthetic_thinker_checkpoint(true)
            .unwrap_or_else(|e| panic!("thinker ckpt: {e}"));
        let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("MetalContext: {e}")));
        let audio_k = FishAudioKernels::load(dev.as_ref()).unwrap_or_else(|e| panic!("{e}"));
        let qwen_k = Qwen4Kernels::load(dev.as_ref()).unwrap_or_else(|e| panic!("{e}"));
        let atd_model = Arc::new(
            FishAtdModel::load(Arc::clone(&dev), atd_dir.path())
                .unwrap_or_else(|e| panic!("atd load: {e}")),
        );
        let thinker_model = Arc::new(
            FishThinkerModel::load(Arc::clone(&dev), thinker_dir.path())
                .unwrap_or_else(|e| panic!("thinker load: {e}")),
        );
        let repo = SafetensorsRepo::open(atd_dir.path()).unwrap_or_else(|e| panic!("{e}"));
        let standalone_encoder = FishAudioEncoder::load(
            dev.as_ref(),
            &repo,
            compact_atd_config().audio_encoder_config,
            "audio_encoder",
        )
        .unwrap_or_else(|e| panic!("encoder load: {e}"));

        SharedMetalRig {
            _atd_dir: atd_dir,
            _thinker_dir: thinker_dir,
            dev,
            audio_k,
            qwen_k,
            atd_model,
            thinker_model,
            standalone_encoder,
        }
    })
}
