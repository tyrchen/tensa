//! Per-session GPU chunk KV + causal `ConvPosEmbed` cache for streaming `CausalMaskedDiffWithDiT`
//! (`clade:DES-526`).
//!
//! Caches finalized `chunk_size`-aligned prefix frames (`0..cached_mel_len`) across all ODE steps
//! and all 22 DiT blocks so subsequent streaming chunks compute only the new frames while
//! producing numerically identical results to full-prefix recomputation.
#![forbid(unsafe_code)]

use std::{any::Any, fmt};

use tensa_core::{ARENA_ALIGN, Backend, DeviceBuffer as _, Placement};

use crate::{
    error::{CosyVoice3Error, Result},
    gpu::{CosyGpuRuntime, GpuLinear},
    weights::WeightStore,
};

/// Upper bound on cached mel frames per active streaming session (`1280` frames = `25.6 s`,
/// covering typical zero-shot prompts of 150-350 frames plus full utterances).
/// Utterances exceeding this bound seamlessly fall back to stateless full-sequence execution.
pub const MAX_FLOW_CACHE_FRAMES: usize = 1280;

/// Backend-erased streaming DiT cache handle owned by [`crate::streaming::BiStreamSession`].
pub trait GpuFlowCacheState: Send + Sync + fmt::Debug {
    /// Clears cached frame count and host prefix snapshots while releasing or resetting buffers.
    fn reset(&mut self);
    /// Downcasts mutably for backend-specific DiT cache dispatch.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Session-scoped wrapper holding optional GPU streaming DiT KV + ConvPosEmbed cache state.
#[derive(Debug, Default)]
pub struct FlowStreamCache {
    gpu: Option<Box<dyn GpuFlowCacheState>>,
}

impl FlowStreamCache {
    /// Creates an empty streaming DiT cache (allocates zero GPU memory until first streaming
    /// chunk).
    #[must_use]
    pub fn new() -> Self {
        Self { gpu: None }
    }

    /// Drops all GPU cache buffers immediately on session close, cancellation, or error.
    pub fn reset(&mut self) {
        if let Some(mut g) = self.gpu.take() {
            g.reset();
        }
    }

    pub(crate) fn gpu_mut(&mut self) -> &mut Option<Box<dyn GpuFlowCacheState>> {
        &mut self.gpu
    }
}

/// Concrete backend-generic GPU DiT chunk KV & ping-pong `ConvPosEmbed` cache backed by
/// contiguous device pools (minimizing Metal/CUDA buffer allocation latency on first chunk).
pub(crate) struct GpuFlowStreamState<B: Backend> {
    pub(crate) n_steps: usize,
    pub(crate) n_layers: usize,
    pub(crate) kv_capacity: usize,
    pub(crate) kv_slot_bytes: usize,
    pub(crate) cached_mel_len: usize,
    pub(crate) cached_mu: Vec<f32>,
    pub(crate) cached_cond: Vec<f32>,
    pub(crate) cached_x_final: Vec<f32>,
    /// Single contiguous BF16 K pool `[n_steps * n_layers, 2, n_heads, kv_capacity, head_dim]`.
    pub(crate) k_pool: Option<B::Buffer>,
    /// Single contiguous BF16 V pool `[n_steps * n_layers, 2, n_heads, kv_capacity, head_dim]`.
    pub(crate) v_pool: Option<B::Buffer>,
    /// Contiguous ping-pong FP32 causal conv caches `[n_steps * 2, D, k - 1]`.
    pub(crate) conv1_slot_bytes: usize,
    pub(crate) conv2_slot_bytes: usize,
    pub(crate) conv1_a: Option<B::Buffer>,
    pub(crate) conv1_b: Option<B::Buffer>,
    pub(crate) conv2_a: Option<B::Buffer>,
    pub(crate) conv2_b: Option<B::Buffer>,
    /// `false` => read `*_a`, write `*_b`; `true` => read `*_b`, write `*_a`.
    pub(crate) conv_parity: bool,
}

impl<B: Backend> fmt::Debug for GpuFlowStreamState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuFlowStreamState")
            .field("n_steps", &self.n_steps)
            .field("n_layers", &self.n_layers)
            .field("kv_capacity", &self.kv_capacity)
            .field("cached_mel_len", &self.cached_mel_len)
            .finish_non_exhaustive()
    }
}

impl<B: Backend + 'static> GpuFlowStreamState<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate(
        gpu: &CosyGpuRuntime<B>,
        n_steps: usize,
        n_layers: usize,
        n_heads: usize,
        head_dim: usize,
        dim: usize,
        conv1_cache_len: usize,
        conv2_cache_len: usize,
        kv_capacity: usize,
    ) -> Result<Self> {
        let total_kv_slots = n_steps * n_layers;
        let kv_slot_bytes = align_up(2 * n_heads * kv_capacity * head_dim * 2);
        let total_kv_bytes = total_kv_slots * kv_slot_bytes;
        let k_pool = Some(
            gpu.backend()
                .alloc_buffer(total_kv_bytes, Placement::Device)?,
        );
        let v_pool = Some(
            gpu.backend()
                .alloc_buffer(total_kv_bytes, Placement::Device)?,
        );

        let conv_slots = n_steps * 2;
        let conv1_slot_bytes = align_up((dim * conv1_cache_len.max(1)) * 4);
        let conv2_slot_bytes = align_up((dim * conv2_cache_len.max(1)) * 4);
        let conv1_a = Some(
            gpu.backend()
                .alloc_buffer(conv_slots * conv1_slot_bytes, Placement::Device)?,
        );
        let conv1_b = Some(
            gpu.backend()
                .alloc_buffer(conv_slots * conv1_slot_bytes, Placement::Device)?,
        );
        let conv2_a = Some(
            gpu.backend()
                .alloc_buffer(conv_slots * conv2_slot_bytes, Placement::Device)?,
        );
        let conv2_b = Some(
            gpu.backend()
                .alloc_buffer(conv_slots * conv2_slot_bytes, Placement::Device)?,
        );

        Ok(Self {
            n_steps,
            n_layers,
            kv_capacity,
            kv_slot_bytes,
            cached_mel_len: 0,
            cached_mu: Vec::new(),
            cached_cond: Vec::new(),
            cached_x_final: Vec::new(),
            k_pool,
            v_pool,
            conv1_slot_bytes,
            conv2_slot_bytes,
            conv1_a,
            conv1_b,
            conv2_a,
            conv2_b,
            conv_parity: false,
        })
    }

    pub(crate) fn reset_prefix(&mut self) {
        self.cached_mel_len = 0;
        self.cached_mu.clear();
        self.cached_cond.clear();
        self.cached_x_final.clear();
        self.conv_parity = false;
    }

    pub(crate) fn kv_views(&self, slot: usize) -> Result<(B::View<'_>, B::View<'_>)> {
        let off = slot * self.kv_slot_bytes;
        let kp = self
            .k_pool
            .as_ref()
            .ok_or_else(|| CosyVoice3Error::Audio("flow k_pool released".to_owned()))?;
        let vp = self
            .v_pool
            .as_ref()
            .ok_or_else(|| CosyVoice3Error::Audio("flow v_pool released".to_owned()))?;
        Ok((
            kp.slice(off, self.kv_slot_bytes)?,
            vp.slice(off, self.kv_slot_bytes)?,
        ))
    }

    pub(crate) fn conv1_prev_next(&self, slot: usize) -> Result<(B::View<'_>, B::View<'_>)> {
        let off = slot * self.conv1_slot_bytes;
        let a = self
            .conv1_a
            .as_ref()
            .ok_or_else(|| CosyVoice3Error::Audio("flow conv1_a released".to_owned()))?
            .slice(off, self.conv1_slot_bytes)?;
        let b = self
            .conv1_b
            .as_ref()
            .ok_or_else(|| CosyVoice3Error::Audio("flow conv1_b released".to_owned()))?
            .slice(off, self.conv1_slot_bytes)?;
        Ok(if self.conv_parity { (b, a) } else { (a, b) })
    }

    pub(crate) fn conv2_prev_next(&self, slot: usize) -> Result<(B::View<'_>, B::View<'_>)> {
        let off = slot * self.conv2_slot_bytes;
        let a = self
            .conv2_a
            .as_ref()
            .ok_or_else(|| CosyVoice3Error::Audio("flow conv2_a released".to_owned()))?
            .slice(off, self.conv2_slot_bytes)?;
        let b = self
            .conv2_b
            .as_ref()
            .ok_or_else(|| CosyVoice3Error::Audio("flow conv2_b released".to_owned()))?
            .slice(off, self.conv2_slot_bytes)?;
        Ok(if self.conv_parity { (b, a) } else { (a, b) })
    }

    /// Ensures `fc` holds a ready [`GpuFlowStreamState`] covering `seq_len` frames and returns
    /// `(state_ref, reuse_len)` after verifying exact `mu`/`cond` prefix stability.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_for_step<'a>(
        fc: &'a mut FlowStreamCache,
        gpu: &CosyGpuRuntime<B>,
        n_steps: usize,
        n_layers: usize,
        n_heads: usize,
        head_dim: usize,
        dim: usize,
        conv1_cache_len: usize,
        conv2_cache_len: usize,
        seq_len: usize,
        chunk_size: usize,
        mel_dim: usize,
        mu: &[f32],
        cond: &[f32],
    ) -> Result<(Option<&'a mut Self>, usize)> {
        let needs_alloc = fc
            .gpu_mut()
            .as_mut()
            .and_then(|g| g.as_any_mut().downcast_mut::<Self>())
            .is_none_or(|st| {
                st.kv_capacity < seq_len || st.n_steps != n_steps || st.n_layers != n_layers
            });
        if needs_alloc {
            let cap = MAX_FLOW_CACHE_FRAMES;
            *fc.gpu_mut() = Some(Box::new(Self::allocate(
                gpu,
                n_steps,
                n_layers,
                n_heads,
                head_dim,
                dim,
                conv1_cache_len,
                conv2_cache_len,
                cap,
            )?));
        }
        let Some(st) = fc
            .gpu_mut()
            .as_mut()
            .and_then(|g| g.as_any_mut().downcast_mut::<Self>())
        else {
            return Ok((None, 0));
        };
        let reuse_len = if st.cached_mel_len > 0
            && st.cached_mel_len < seq_len
            && st.cached_mel_len.is_multiple_of(chunk_size)
            && st.cached_mu.len() == st.cached_mel_len * mel_dim
            && st.cached_cond.len() == st.cached_mel_len * mel_dim
            && st.cached_mu == mu[..st.cached_mel_len * mel_dim]
            && st.cached_cond == cond[..st.cached_mel_len * mel_dim]
        {
            st.cached_mel_len
        } else {
            st.reset_prefix();
            0
        };
        Ok((Some(st), reuse_len))
    }
}

impl<B: Backend + 'static> GpuFlowCacheState for GpuFlowStreamState<B> {
    fn reset(&mut self) {
        self.reset_prefix();
        self.k_pool = None;
        self.v_pool = None;
        self.conv1_a = None;
        self.conv1_b = None;
        self.conv2_a = None;
        self.conv2_b = None;
        self.kv_capacity = 0;
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) const fn align_up(bytes: usize) -> usize {
    let mask = ARENA_ALIGN - 1;
    let clamped = if bytes < 16 { 16 } else { bytes };
    clamped.saturating_add(mask) & !mask
}

pub(crate) fn transpose_tc_to_ct(src: &[f32], t_len: usize, c_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; c_len * t_len];
    for t in 0..t_len {
        for c in 0..c_len {
            out[c * t_len + t] = src[t * c_len + c];
        }
    }
    out
}

pub(crate) fn transpose_ct_to_tc(src: &[f32], c_len: usize, t_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; t_len * c_len];
    for t in 0..t_len {
        for c in 0..c_len {
            out[t * c_len + c] = src[c * t_len + t];
        }
    }
    out
}

pub(crate) fn host_linear(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    rows: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        let dst = &mut out[r * n..(r + 1) * n];
        for o in 0..n {
            let mut acc = b[o];
            let wr = &w[o * k..(o + 1) * k];
            for (&xv, &wv) in xr.iter().zip(wr) {
                acc = xv.mul_add(wv, acc);
            }
            dst[o] = acc;
        }
    }
    out
}

pub(crate) fn pick_prefix(store: &WeightStore, candidates: &[String]) -> String {
    for c in candidates {
        if store.contains(&format!("{c}.weight")) {
            return c.clone();
        }
    }
    candidates[0].clone()
}

pub(crate) fn load_gpu_linear<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    out_features: usize,
    in_features: usize,
) -> Result<GpuLinear<B>> {
    let w = get_2d(
        store,
        &format!("{prefix}.weight"),
        out_features,
        in_features,
    )?;
    let b = get_1d(store, &format!("{prefix}.bias"), out_features)?;
    GpuLinear::upload_dense(gpu, &w, out_features, in_features, Some(&b))
}

pub(crate) fn get_1d(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [len] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{len}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

pub(crate) fn get_2d(store: &WeightStore, key: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [rows, cols] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{rows}, {cols}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

pub(crate) fn sinusoidal_timestep_embeds(t_span: &[f32], n_steps: usize) -> Vec<f32> {
    let half = 128usize;
    #[allow(clippy::cast_precision_loss)]
    let emb_scale = (10_000.0_f32).ln() / ((half - 1) as f32);
    let mut t_sin_all = vec![0.0_f32; n_steps * 256];
    for (step, &timestep) in t_span.iter().take(n_steps).enumerate() {
        let row = &mut t_sin_all[step * 256..(step + 1) * 256];
        for i in 0..half {
            #[allow(clippy::cast_precision_loss)]
            let freq = (-(i as f32) * emb_scale).exp() * (timestep * 1_000.0);
            row[i] = freq.sin();
            row[i + half] = freq.cos();
        }
    }
    t_sin_all
}

pub(crate) fn deterministic_normal(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let y = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        #[allow(clippy::cast_precision_loss)]
        let u = ((y >> 40) as f32 + 1.0) / ((1u32 << 24) as f32 + 2.0);
        u
    };
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u1 = next_u().max(1e-7);
        let u2 = next_u();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = 2.0_f32 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < count {
            out.push(r * theta.sin());
        }
    }
    out
}
