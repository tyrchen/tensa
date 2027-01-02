//! MoE Dual-Expert residency manager (`WanDualExpertDit`) for Wan 2.2 A14B (`HighNoise` +
//! `LowNoise` switching at `boundary_ratio * 1000.0`).
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use super::{DitExecCache, WanDitModel};
use crate::core::{
    Result, SharedBuffer, WanDitConfig, WanError, WanExpertSlot, WanGpu, WanLoraSet,
    select_moe_expert,
};

/// MoE Dual-Expert manager for Wan 2.2 A14B (`HighNoise` + `LowNoise` switching at `t_switch`).
///
/// When `keep_both_resident` is `false` (< 36 GiB VRAM), keeps at most ONE 14B FP8 expert (~13.4
/// GiB) resident at a time and drops the outgoing expert before loading the next. When
/// `keep_both_resident` is `true` (>= 36 GiB VRAM, e.g. A100-40GB / L40S-48GB / H100 / G4), keeps
/// both LoRA-merged experts resident (~26.8 GiB total) for zero-reload switching across requests.
#[derive(Debug)]
pub struct WanDualExpertDit {
    cfg: WanDitConfig,
    high_paths: Vec<PathBuf>,
    low_paths: Vec<PathBuf>,
    lora_high_path: Option<PathBuf>,
    lora_low_path: Option<PathBuf>,
    lora_strength: f32,
    keep_both_resident: bool,
    high_model: Option<WanDitModel>,
    low_model: Option<WanDitModel>,
    /// Single reusable activation scratch + 3D RoPE cache shared across both experts (~3.3 GiB
    /// saved at 81 frames when both 14B experts stay VRAM-resident on 40 GB A100).
    shared_exec_cache: Arc<Mutex<Option<DitExecCache>>>,
}

impl WanDualExpertDit {
    /// Creates a lazy dual-expert manager (streams one expert at a time by default).
    #[must_use]
    pub fn new(
        cfg: WanDitConfig,
        high_paths: Vec<PathBuf>,
        low_paths: Vec<PathBuf>,
        lora_high_path: Option<PathBuf>,
        lora_low_path: Option<PathBuf>,
        lora_strength: f32,
    ) -> Self {
        Self {
            cfg,
            high_paths,
            low_paths,
            lora_high_path,
            lora_low_path,
            lora_strength,
            keep_both_resident: false,
            high_model: None,
            low_model: None,
            shared_exec_cache: Arc::new(Mutex::new(None)),
        }
    }

    /// Configures whether both `HighNoise` and `LowNoise` experts may stay resident simultaneously
    /// in VRAM (`true` on GPUs with >= 36 GiB VRAM).
    #[must_use]
    pub const fn with_keep_both_resident(mut self, keep_both: bool) -> Self {
        self.keep_both_resident = keep_both;
        self
    }

    /// Selects the required expert for `timestep`, swapping GPU residency cleanly when crossing
    /// `boundary_ratio * 1000.0`, and runs one DiT forward pass.
    ///
    /// # Errors
    /// Returns [`WanError`] if loading or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_for_timestep(
        &mut self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
    ) -> Result<Vec<f32>> {
        self.forward_for_timestep_with_options(
            gpu,
            latent_in,
            t_lat,
            h_lat,
            w_lat,
            timestep,
            text_embeds_bf16,
            text_len,
            false,
        )
    }

    /// Selects the required expert for `timestep` and runs one DiT forward pass with optional
    /// `first_frame_zero_t` (`true` for `Wan2.2-TI2V-5B` I2V conditioning).
    ///
    /// # Errors
    /// Returns [`WanError`] if loading or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_for_timestep_with_options(
        &mut self,
        gpu: &WanGpu,
        latent_in: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        timestep: f32,
        text_embeds_bf16: &SharedBuffer,
        text_len: usize,
        first_frame_zero_t: bool,
    ) -> Result<Vec<f32>> {
        let wanted = select_moe_expert(timestep, self.cfg.boundary_ratio);
        let effective = if wanted == WanExpertSlot::LowNoise && self.low_paths.is_empty() {
            WanExpertSlot::HighNoise
        } else {
            wanted
        };
        let is_loaded = match effective {
            WanExpertSlot::HighNoise => self.high_model.is_some(),
            WanExpertSlot::LowNoise => self.low_model.is_some(),
        };
        if !is_loaded {
            if !self.keep_both_resident {
                // Drop the outgoing expert FIRST so peak GPU VRAM never doubles during swap.
                self.high_model = None;
                self.low_model = None;
            }
            let (paths, lora_path) = match effective {
                WanExpertSlot::HighNoise => (&self.high_paths, self.lora_high_path.as_deref()),
                WanExpertSlot::LowNoise => (&self.low_paths, self.lora_low_path.as_deref()),
            };
            let lora = match lora_path {
                Some(p) if self.lora_strength != 0.0 => {
                    Some(WanLoraSet::load(p, self.lora_strength)?)
                }
                _ => None,
            };
            tracing::info!(
                expert = ?effective,
                timestep,
                keep_both_resident = self.keep_both_resident,
                "loading Wan 2.2 DiT expert onto GPU"
            );
            let loaded = WanDitModel::load(gpu, self.cfg.clone(), paths, lora.as_ref())?
                .with_shared_exec_cache(Arc::clone(&self.shared_exec_cache));
            match effective {
                WanExpertSlot::HighNoise => self.high_model = Some(loaded),
                WanExpertSlot::LowNoise => self.low_model = Some(loaded),
            }
        }

        let model = match effective {
            WanExpertSlot::HighNoise => self.high_model.as_ref(),
            WanExpertSlot::LowNoise => self.low_model.as_ref(),
        }
        .ok_or_else(|| WanError::Weight("active DiT expert unexpectedly missing".to_owned()))?;
        model.forward_with_options(
            gpu,
            latent_in,
            t_lat,
            h_lat,
            w_lat,
            timestep,
            text_embeds_bf16,
            text_len,
            first_frame_zero_t,
        )
    }

    /// Drops all resident experts and shared activation scratch to immediately release GPU memory.
    pub fn evict(&mut self) {
        self.high_model = None;
        self.low_model = None;
        if let Ok(mut guard) = self.shared_exec_cache.lock() {
            *guard = None;
        }
    }

    /// Currently resident GPU memory bytes (`0` when evicted).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.high_model
            .as_ref()
            .map_or(0, WanDitModel::memory_bytes)
            + self.low_model.as_ref().map_or(0, WanDitModel::memory_bytes)
    }
}
