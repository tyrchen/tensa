//! Top-level backend-generic GPU accelerator wiring LM, DiT Flow, and HiFT weights into a
//! [`tensa_core::ResidencySet`] (`clade:DES-526`, `clade:REV-64`).
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::Backend;

use crate::{
    error::Result,
    gpu::{CosyGpuRuntime, GpuEngineOps},
    gpu_flow_cache::FlowStreamCache,
    hift::HiFtStreamState,
    lm::LmKvCache,
};

/// Complete backend-generic GPU accelerator combining GPU-resident `CosyVoice3LM`,
/// `CausalMaskedDiffWithDiT`, and `CausalHiFTGenerator` on any [`tensa_core::Backend`].
pub struct CosyGpuAccelerator<B: Backend> {
    gpu: Arc<CosyGpuRuntime<B>>,
    lm: crate::gpu_lm::GpuCosyVoice3Lm<B>,
    flow: crate::gpu_flow::GpuCausalDiT<B>,
    hift: crate::gpu_hift::GpuCausalHiFT<B>,
    _residency: B::Residency,
}

impl<B: Backend> fmt::Debug for CosyGpuAccelerator<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CosyGpuAccelerator")
            .field("backend", &self.gpu.backend_name())
            .field("lm", &self.lm)
            .field("flow", &self.flow)
            .field("hift", &self.hift)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CosyGpuAccelerator<B> {
    /// Uploads LM, DiT Flow, and HiFT weights from `store` directly into GPU VRAM and wires all
    /// resident weight buffers into a backend [`tensa_core::ResidencySet`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on missing tensors, shape mismatch, or device upload failure.
    pub fn from_weights(
        gpu: Arc<CosyGpuRuntime<B>>,
        store: &crate::weights::WeightStore,
        cfg: &crate::config::CosyVoice3Config,
    ) -> Result<Self> {
        let lm = crate::gpu_lm::GpuCosyVoice3Lm::from_weights(Arc::clone(&gpu), store, cfg)?;
        let flow = crate::gpu_flow::GpuCausalDiT::from_weights(Arc::clone(&gpu), store, cfg)?;
        let hift = crate::gpu_hift::GpuCausalHiFT::from_weights(Arc::clone(&gpu), store, cfg)?;
        let mut resident_bufs = Vec::with_capacity(512);
        resident_bufs.push(gpu.zero_buffer());
        lm.collect_buffers(&mut resident_bufs);
        flow.collect_buffers(&mut resident_bufs);
        hift.collect_buffers(&mut resident_bufs);
        let residency = gpu.backend().wire_buffers(&resident_bufs)?;
        Ok(Self {
            gpu,
            lm,
            flow,
            hift,
            _residency: residency,
        })
    }
}

impl<B: Backend + 'static> GpuEngineOps for CosyGpuAccelerator<B> {
    fn backend_name(&self) -> &'static str {
        self.gpu.backend_name()
    }

    fn residency_bytes(&self) -> u64 {
        self.gpu.allocated_bytes()
    }

    fn lm_forward_and_logits(
        &self,
        kv: &mut LmKvCache,
        embeds: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.lm.forward_and_logits(kv, embeds)
    }

    fn lm_project_logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        self.lm.project_logits(hidden)
    }

    fn flow_infer_mel(
        &self,
        tokens: &[u32],
        prompt_tokens: &[u32],
        prompt_mel: &[f32],
        prompt_mel_frames: usize,
        speaker_emb: &[f32],
        streaming: bool,
        finalize: bool,
        flow_cache: Option<&mut FlowStreamCache>,
    ) -> Result<(Vec<f32>, usize)> {
        self.flow.infer_mel_cached(
            tokens,
            prompt_tokens,
            prompt_mel,
            prompt_mel_frames,
            speaker_emb,
            streaming,
            finalize,
            flow_cache,
        )
    }

    fn hift_synthesize(
        &self,
        mel: &[f32],
        n_frames: usize,
        finalize: bool,
        stream_state: Option<&mut HiFtStreamState>,
    ) -> Result<Vec<f32>> {
        self.hift.synthesize(mel, n_frames, finalize, stream_state)
    }
}
