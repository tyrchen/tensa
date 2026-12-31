use crate::{
    core::{
        config::LmConfig,
        error::{Result, VoxCpmError},
    },
    metal_runtime::{MetalBuffer, MetalContext, MetalResidencySet, SafetensorsReader},
};

/// LongRoPE positional embeddings with precomputed on-device FP32 `cos`/`sin` tables.
#[derive(Debug)]
pub struct MetalLongRoPe {
    inv_freq: Vec<f32>,
    short_factor: Vec<f32>,
    long_factor: Vec<f32>,
    original_max_position_embeddings: usize,
    scaling_factor: f32,
    cos_short: MetalBuffer,
    sin_short: MetalBuffer,
    pub(super) cached_len: usize,
}

impl MetalLongRoPe {
    /// Precomputed table length covering up to ~10 minutes of 6.25 Hz speech with zero recompute.
    const INITIAL_CACHE_LEN: usize = 4096;

    /// Loads or derives LongRoPE frequencies and precomputes the `(cos, sin)` Metal tables.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let head_dim = config.head_dim();
        let half_dim = head_dim / 2;

        let inv_key = format!("{prefix}.inv_freq");
        let inv_freq = if reader.contains(&inv_key) {
            reader.load_f32_vec(&inv_key)?.0
        } else {
            (0..half_dim)
                .map(|i| 1.0_f32 / config.rope_theta.powf((i as f32) / (half_dim as f32)))
                .collect()
        };

        let sf_key = format!("{prefix}.short_factor");
        let short_factor = if reader.contains(&sf_key) {
            reader.load_f32_vec(&sf_key)?.0
        } else {
            config
                .rope_scaling
                .as_ref()
                .filter(|r| !r.short_factor.is_empty())
                .map_or_else(|| vec![1.0; half_dim], |r| r.short_factor.clone())
        };

        let lf_key = format!("{prefix}.long_factor");
        let long_factor = if reader.contains(&lf_key) {
            reader.load_f32_vec(&lf_key)?.0
        } else {
            config
                .rope_scaling
                .as_ref()
                .filter(|r| !r.long_factor.is_empty())
                .map_or_else(|| vec![1.0; half_dim], |r| r.long_factor.clone())
        };

        if inv_freq.len() != half_dim
            || short_factor.len() != half_dim
            || long_factor.len() != half_dim
        {
            return Err(VoxCpmError::Config(format!(
                "LongRoPE factor length mismatch at '{prefix}': expected {half_dim}, got \
                 inv_freq={}, short_factor={}, long_factor={}",
                inv_freq.len(),
                short_factor.len(),
                long_factor.len()
            )));
        }

        let orig_max = config.original_max_position_embeddings().max(2);
        let scale = (config.max_position_embeddings as f64) / (orig_max as f64);
        let scaling_factor = (1.0 + scale.max(1.0).ln() / (orig_max as f64).ln()).sqrt() as f32;

        let cached_len = Self::INITIAL_CACHE_LEN.min(orig_max);
        let (cos_vals, sin_vals) =
            compute_cos_sin_cpu(0, cached_len, &inv_freq, &short_factor, scaling_factor);
        let cos_short = ctx.buffer_from_slice(&cos_vals)?;
        let sin_short = ctx.buffer_from_slice(&sin_vals)?;
        if let Some(res) = residency {
            res.add_buffer(&cos_short);
            res.add_buffer(&sin_short);
        }

        Ok(Self {
            inv_freq,
            short_factor,
            long_factor,
            original_max_position_embeddings: orig_max,
            scaling_factor,
            cos_short,
            sin_short,
            cached_len,
        })
    }

    /// Returns borrowed or freshly computed `(cos_buf, sin_buf, effective_offset)` covering
    /// positions `offset..offset + seq_len`.
    pub(super) fn tables_for(
        &self,
        ctx: &MetalContext,
        offset: usize,
        seq_len: usize,
    ) -> Result<RopeTables<'_>> {
        let end = offset
            .checked_add(seq_len)
            .ok_or_else(|| VoxCpmError::InvalidInput("sequence offset overflow".into()))?;
        if end <= self.cached_len {
            Ok(RopeTables::Borrowed {
                cos: &self.cos_short,
                sin: &self.sin_short,
                pos_offset: offset,
            })
        } else {
            let factors = if end > self.original_max_position_embeddings {
                &self.long_factor
            } else {
                &self.short_factor
            };
            let (cos_v, sin_v) = compute_cos_sin_cpu(
                offset,
                seq_len,
                &self.inv_freq,
                factors,
                self.scaling_factor,
            );
            Ok(RopeTables::Owned {
                cos: ctx.buffer_from_slice(&cos_v)?,
                sin: ctx.buffer_from_slice(&sin_v)?,
                pos_offset: 0,
            })
        }
    }
}

pub(super) enum RopeTables<'a> {
    Borrowed {
        cos: &'a MetalBuffer,
        sin: &'a MetalBuffer,
        pos_offset: usize,
    },
    Owned {
        cos: MetalBuffer,
        sin: MetalBuffer,
        pos_offset: usize,
    },
}

impl RopeTables<'_> {
    pub(super) fn refs(&self) -> (&MetalBuffer, &MetalBuffer, usize) {
        match self {
            Self::Borrowed {
                cos,
                sin,
                pos_offset,
            } => (cos, sin, *pos_offset),
            Self::Owned {
                cos,
                sin,
                pos_offset,
            } => (cos, sin, *pos_offset),
        }
    }
}

fn compute_cos_sin_cpu(
    offset: usize,
    seq_len: usize,
    inv_freq: &[f32],
    factors: &[f32],
    scaling_factor: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half_d = inv_freq.len();
    let head_dim = half_d * 2;
    let inv_f: Vec<f32> = inv_freq
        .iter()
        .zip(factors.iter())
        .map(|(&f, &fac)| f / fac)
        .collect();
    let mut cos = vec![0.0_f32; seq_len * head_dim];
    let mut sin = vec![0.0_f32; seq_len * head_dim];
    for l in 0..seq_len {
        let pos = (offset + l) as f32;
        let row = l * head_dim;
        for d in 0..half_d {
            let angle = pos * inv_f[d];
            let c = angle.cos() * scaling_factor;
            let s = angle.sin() * scaling_factor;
            cos[row + d] = c;
            cos[row + d + half_d] = c;
            sin[row + d] = s;
            sin[row + d + half_d] = s;
        }
    }
    (cos, sin)
}
