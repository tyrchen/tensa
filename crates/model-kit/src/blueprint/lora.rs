//! Zero-overhead opt-in runtime LoRA adapter overlay (`BlueprintLoraOverlay<B>`) for
//! [`super::BlueprintDecoderModel<B>`] and [`super::BlueprintSession<B>`].
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::Backend;
use tensa_ops::RuntimeLoraOverlay;

use super::weights::{BlueprintWeights, ChannelWeights};
use crate::error::{ModelKitError, Result};

/// Target linear projection within a decoder transformer layer for [`BlueprintLoraOverlay<B>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlueprintLoraTarget {
    /// Attention query projection (`self_attn.q_proj`).
    QProj,
    /// Attention key projection (`self_attn.k_proj`).
    KProj,
    /// Attention value projection (`self_attn.v_proj`).
    VProj,
    /// Attention output projection (`self_attn.o_proj`).
    OProj,
    /// Dense FFN gate projection (`mlp.gate_proj`).
    GateProj,
    /// Dense FFN up projection (`mlp.up_proj`).
    UpProj,
    /// Dense FFN down projection (`mlp.down_proj`).
    DownProj,
}

/// Per-layer fixed-slot LoRA overlays (zero `HashMap` lookup on the hot decode path).
#[derive(Debug)]
pub(crate) struct LayerLoraOverlay<B: Backend> {
    pub(crate) q_proj: Option<RuntimeLoraOverlay<B>>,
    pub(crate) k_proj: Option<RuntimeLoraOverlay<B>>,
    pub(crate) v_proj: Option<RuntimeLoraOverlay<B>>,
    pub(crate) o_proj: Option<RuntimeLoraOverlay<B>>,
    pub(crate) gate_proj: Option<RuntimeLoraOverlay<B>>,
    pub(crate) up_proj: Option<RuntimeLoraOverlay<B>>,
    pub(crate) down_proj: Option<RuntimeLoraOverlay<B>>,
}

impl<B: Backend> Default for LayerLoraOverlay<B> {
    fn default() -> Self {
        Self {
            q_proj: None,
            k_proj: None,
            v_proj: None,
            o_proj: None,
            gate_proj: None,
            up_proj: None,
            down_proj: None,
        }
    }
}

impl<B: Backend> LayerLoraOverlay<B> {
    pub(crate) fn slot(&self, target: BlueprintLoraTarget) -> Option<&RuntimeLoraOverlay<B>> {
        match target {
            BlueprintLoraTarget::QProj => self.q_proj.as_ref(),
            BlueprintLoraTarget::KProj => self.k_proj.as_ref(),
            BlueprintLoraTarget::VProj => self.v_proj.as_ref(),
            BlueprintLoraTarget::OProj => self.o_proj.as_ref(),
            BlueprintLoraTarget::GateProj => self.gate_proj.as_ref(),
            BlueprintLoraTarget::UpProj => self.up_proj.as_ref(),
            BlueprintLoraTarget::DownProj => self.down_proj.as_ref(),
        }
    }

    fn slot_mut(&mut self, target: BlueprintLoraTarget) -> &mut Option<RuntimeLoraOverlay<B>> {
        match target {
            BlueprintLoraTarget::QProj => &mut self.q_proj,
            BlueprintLoraTarget::KProj => &mut self.k_proj,
            BlueprintLoraTarget::VProj => &mut self.v_proj,
            BlueprintLoraTarget::OProj => &mut self.o_proj,
            BlueprintLoraTarget::GateProj => &mut self.gate_proj,
            BlueprintLoraTarget::UpProj => &mut self.up_proj,
            BlueprintLoraTarget::DownProj => &mut self.down_proj,
        }
    }
}

/// Optional per-layer [`RuntimeLoraOverlay<B>`] collection mounted on a
/// [`super::BlueprintDecoderModel<B>`] or [`super::BlueprintSession<B>`].
///
/// When no overlay is mounted (`None`), forward passes execute zero extra kernels and allocate
/// zero LoRA scratch buffers.
pub struct BlueprintLoraOverlay<B: Backend> {
    layers: Vec<LayerLoraOverlay<B>>,
    max_rank: usize,
    memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for BlueprintLoraOverlay<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintLoraOverlay")
            .field("layers", &self.layers.len())
            .field("max_rank", &self.max_rank)
            .field("memory_bytes", &self.memory_bytes)
            .finish()
    }
}

impl<B: Backend> BlueprintLoraOverlay<B> {
    /// Creates an empty LoRA overlay set sized for `num_layers` decoder layers.
    #[must_use]
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(LayerLoraOverlay::default());
        }
        Self {
            layers,
            max_rank: 0,
            memory_bytes: 0,
        }
    }

    /// Inserts or replaces the [`RuntimeLoraOverlay<B>`] for `(layer_idx, target)`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer_idx >= self.num_layers()`.
    pub fn insert(
        &mut self,
        layer_idx: usize,
        target: BlueprintLoraTarget,
        overlay: RuntimeLoraOverlay<B>,
    ) -> Result<()> {
        let num_layers = self.layers.len();
        let layer = self.layers.get_mut(layer_idx).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "LoRA layer_idx {layer_idx} out of range (num_layers={num_layers})"
            ))
        })?;
        *layer.slot_mut(target) = Some(overlay);
        self.recompute_stats();
        Ok(())
    }

    /// Number of decoder layers addressed by this overlay container.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Maximum LoRA rank across all attached projections (`0` when empty).
    #[must_use]
    pub const fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// Total device memory bytes occupied by attached LoRA matrices.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Returns `true` when no projection overlays are attached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.max_rank == 0
    }

    /// Looks up the overlay for `(layer_idx, target)`, if any.
    #[must_use]
    pub fn get(
        &self,
        layer_idx: usize,
        target: BlueprintLoraTarget,
    ) -> Option<&RuntimeLoraOverlay<B>> {
        self.layers.get(layer_idx).and_then(|l| l.slot(target))
    }

    pub(crate) fn layer(&self, layer_idx: usize) -> Option<&LayerLoraOverlay<B>> {
        self.layers.get(layer_idx)
    }

    pub(crate) fn validate_against_weights(&self, weights: &BlueprintWeights<B>) -> Result<()> {
        if self.layers.len() != weights.layers.len() {
            return Err(ModelKitError::InvalidInput(format!(
                "LoRA overlay layer count ({}) != model layer count ({})",
                self.layers.len(),
                weights.layers.len()
            )));
        }
        for (l_idx, (lo, lw)) in self.layers.iter().zip(&weights.layers).enumerate() {
            check_proj_dims(
                l_idx,
                "q_proj",
                lo.q_proj.as_ref(),
                lw.attn.q_proj.weight.dims(),
            )?;
            check_proj_dims(
                l_idx,
                "k_proj",
                lo.k_proj.as_ref(),
                lw.attn.k_proj.weight.dims(),
            )?;
            check_proj_dims(
                l_idx,
                "v_proj",
                lo.v_proj.as_ref(),
                lw.attn.v_proj.weight.dims(),
            )?;
            check_proj_dims(
                l_idx,
                "o_proj",
                lo.o_proj.as_ref(),
                lw.attn.o_proj.weight.dims(),
            )?;
            match &lw.channel {
                ChannelWeights::Dense(ffn) => {
                    check_proj_dims(
                        l_idx,
                        "gate_proj",
                        lo.gate_proj.as_ref(),
                        ffn.gate_proj.weight.dims(),
                    )?;
                    check_proj_dims(
                        l_idx,
                        "up_proj",
                        lo.up_proj.as_ref(),
                        ffn.up_proj.weight.dims(),
                    )?;
                    check_proj_dims(
                        l_idx,
                        "down_proj",
                        lo.down_proj.as_ref(),
                        ffn.down_proj.weight.dims(),
                    )?;
                }
                ChannelWeights::SparseMoe(_) => {
                    if lo.gate_proj.is_some() || lo.up_proj.is_some() || lo.down_proj.is_some() {
                        return Err(ModelKitError::InvalidInput(format!(
                            "layer {l_idx} is SparseMoe and does not support dense FFN LoRA \
                             overlays (attach to q/k/v/o projections instead)"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn recompute_stats(&mut self) {
        let mut max_r = 0_usize;
        let mut bytes = 0_usize;
        for l in &self.layers {
            for ov in [
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.gate_proj,
                &l.up_proj,
                &l.down_proj,
            ]
            .into_iter()
            .flatten()
            {
                max_r = max_r.max(ov.rank);
                bytes = bytes.saturating_add(ov.memory_bytes());
            }
        }
        self.max_rank = max_r;
        self.memory_bytes = bytes;
    }
}

fn check_proj_dims<B: Backend>(
    layer_idx: usize,
    name: &str,
    overlay: Option<&RuntimeLoraOverlay<B>>,
    expected: (usize, usize),
) -> Result<()> {
    let Some(ov) = overlay else {
        return Ok(());
    };
    if (ov.out_dim, ov.in_dim) != expected {
        return Err(ModelKitError::InvalidInput(format!(
            "layer {layer_idx} `{name}` LoRA dims ({}x{}) != base weight dims ({}x{})",
            ov.out_dim, ov.in_dim, expected.0, expected.1
        )));
    }
    Ok(())
}
