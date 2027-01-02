//! Causal encoder and stateful streaming/batch causal decoder stages for AudioVAE V2.

use super::{
    TensorRef, VaeLoader, VaeRun,
    layers::{
        CausalConv1d, CausalResidualUnit, CausalTransposeConv1d, DecoderConvIn, NoiseBlock,
        SampleRateConditionLayer, Snake1d, load_res_stack,
    },
};
use crate::{
    core::{config::AudioVaeConfig, error::Result},
    metal_runtime::MetalBuffer,
};

/// Single downsampling encoder stage.
#[derive(Debug)]
struct CausalEncoderBlock {
    res: [CausalResidualUnit; 3],
    snake: Snake1d,
    conv: CausalConv1d,
}

impl CausalEncoderBlock {
    fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        stride: usize,
        groups: usize,
    ) -> Result<Self> {
        Ok(Self {
            res: load_res_stack(loader, prefix, groups)?,
            snake: Snake1d::load(loader, &format!("{prefix}.snake"))?,
            conv: CausalConv1d::load(
                loader,
                &format!("{prefix}.conv"),
                stride,
                1,
                stride.div_ceil(2),
                stride % 2,
                1,
                true,
            )?,
        })
    }

    fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_len: usize,
    ) -> Result<(TensorRef, usize)> {
        let mut h = x_ref;
        for (idx, res) in self.res.iter().enumerate() {
            let next = res.forward(run, h, t_len, None)?;
            if idx > 0 {
                run.release(h);
            }
            h = next;
        }
        let s = self.snake.forward(run, h, t_len)?;
        run.release(h);
        let out = self.conv.forward(run, s, t_len, None)?;
        run.release(s);
        Ok(out)
    }
}

/// Causal 16 kHz waveform -> 25 Hz continuous latent encoder.
#[derive(Debug)]
pub(super) struct CausalEncoder {
    conv_in: CausalConv1d,
    blocks: Vec<CausalEncoderBlock>,
    fc_mu: CausalConv1d,
}

impl CausalEncoder {
    pub(super) fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        config: &AudioVaeConfig,
    ) -> Result<Self> {
        let conv_in = CausalConv1d::load_simple(loader, &format!("{prefix}.conv_in"), 3, 1, true)?;
        let mut blocks = Vec::with_capacity(config.encoder_rates.len());
        let mut curr_dim = config.encoder_dim;
        for (i, &stride) in config.encoder_rates.iter().enumerate() {
            let next_dim = curr_dim * 2;
            let groups = if config.depthwise { next_dim / 2 } else { 1 };
            blocks.push(CausalEncoderBlock::load(
                loader,
                &format!("{prefix}.blocks.layers.{i}"),
                stride,
                groups,
            )?);
            curr_dim = next_dim;
        }
        let fc_mu = CausalConv1d::load_simple(loader, &format!("{prefix}.fc_mu"), 1, 1, true)?;
        Ok(Self {
            conv_in,
            blocks,
            fc_mu,
        })
    }

    pub(super) fn forward(&self, run: &mut VaeRun<'_>, t_in: usize) -> Result<(TensorRef, usize)> {
        let (mut h, mut t) = self.conv_in.forward(run, TensorRef::Input, t_in, None)?;
        for block in &self.blocks {
            let (next, t_next) = block.forward(run, h, t)?;
            run.release(h);
            (h, t) = (next, t_next);
        }
        let out = self.fc_mu.forward(run, h, t, None)?;
        run.release(h);
        Ok(out)
    }
}

/// Per-block causal convolution tail buffers for bit-exact stateful streaming decoding.
#[derive(Debug, Default)]
struct DecoderBlockState {
    conv_t: Option<MetalBuffer>,
    res: [Option<MetalBuffer>; 3],
}

/// Single upsampling decoder stage.
#[derive(Debug)]
struct CausalDecoderBlock {
    snake: Snake1d,
    conv_t: CausalTransposeConv1d,
    noise: Option<NoiseBlock>,
    res: [CausalResidualUnit; 3],
}

impl CausalDecoderBlock {
    fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        stride: usize,
        groups: usize,
        use_noise_block: bool,
    ) -> Result<Self> {
        Ok(Self {
            snake: Snake1d::load(loader, &format!("{prefix}.snake"))?,
            conv_t: CausalTransposeConv1d::load(
                loader,
                &format!("{prefix}.conv_t"),
                stride,
                stride.div_ceil(2),
                stride % 2,
            )?,
            noise: if use_noise_block {
                Some(NoiseBlock::load(loader, &format!("{prefix}.noise"))?)
            } else {
                None
            },
            res: load_res_stack(loader, prefix, groups)?,
        })
    }

    fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_len: usize,
        mut state: Option<&mut DecoderBlockState>,
        rng_state: &mut u64,
    ) -> Result<(TensorRef, usize)> {
        let s = self.snake.forward(run, x_ref, t_len)?;
        let (mut h, t1) =
            self.conv_t
                .forward(run, s, t_len, state.as_deref_mut().map(|st| &mut st.conv_t))?;
        run.release(s);
        if let Some(noise) = &self.noise {
            let next = noise.forward(run, h, t1, rng_state)?;
            run.release(h);
            h = next;
        }
        for (i, res) in self.res.iter().enumerate() {
            let next = res.forward(run, h, t1, state.as_deref_mut().map(|st| &mut st.res[i]))?;
            run.release(h);
            h = next;
        }
        Ok((h, t1))
    }
}

/// Complete causal convolution state across all decoder stages.
#[derive(Debug)]
pub(super) struct StreamingDecoderState {
    conv_in: Option<MetalBuffer>,
    blocks: Vec<DecoderBlockState>,
    conv_out: Option<MetalBuffer>,
}

impl StreamingDecoderState {
    pub(super) fn new(num_blocks: usize) -> Self {
        Self {
            conv_in: None,
            blocks: (0..num_blocks)
                .map(|_| DecoderBlockState::default())
                .collect(),
            conv_out: None,
        }
    }
}

/// Causal 25 Hz continuous latent -> 48 kHz waveform decoder with sample-rate conditioning.
#[derive(Debug)]
pub(super) struct CausalDecoder {
    conv_in: DecoderConvIn,
    blocks: Vec<CausalDecoderBlock>,
    sr_cond_layers: Vec<SampleRateConditionLayer>,
    sr_boundaries: Option<Vec<i32>>,
    snake_out: Snake1d,
    conv_out: CausalConv1d,
}

impl CausalDecoder {
    pub(super) fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        config: &AudioVaeConfig,
    ) -> Result<Self> {
        let conv_in = if config.depthwise {
            DecoderConvIn::Depthwise {
                dw: CausalConv1d::load_simple(
                    loader,
                    &format!("{prefix}.conv_in.layers.0"),
                    3,
                    config.latent_dim,
                    true,
                )?,
                pw: CausalConv1d::load_simple(
                    loader,
                    &format!("{prefix}.conv_in.layers.1"),
                    0,
                    1,
                    true,
                )?,
            }
        } else {
            DecoderConvIn::Dense(CausalConv1d::load_simple(
                loader,
                &format!("{prefix}.conv_in"),
                3,
                1,
                true,
            )?)
        };

        let mut blocks = Vec::with_capacity(config.decoder_rates.len());
        for (i, &stride) in config.decoder_rates.iter().enumerate() {
            let output_dim = config.decoder_dim >> (i + 1);
            let groups = if config.depthwise { output_dim } else { 1 };
            blocks.push(CausalDecoderBlock::load(
                loader,
                &format!("{prefix}.blocks.layers.{i}"),
                stride,
                groups,
                config.use_noise_block,
            )?);
        }

        let sr_key = format!("{prefix}._sr_boundaries");
        let sr_boundaries = if loader.reader.contains(&sr_key) {
            Some(loader.reader.load_i32_vec(&sr_key)?.0)
        } else {
            config.sr_bin_boundaries.clone()
        };

        let mut sr_cond_layers = Vec::new();
        if sr_boundaries.is_some() {
            for i in 0..blocks.len() {
                sr_cond_layers.push(SampleRateConditionLayer::load(
                    loader,
                    &format!("{prefix}.sr_cond_layers.{i}"),
                    &config.cond_type,
                    config.cond_out_layer,
                )?);
            }
        }

        Ok(Self {
            conv_in,
            blocks,
            sr_cond_layers,
            sr_boundaries,
            snake_out: Snake1d::load(loader, &format!("{prefix}.snake_out"))?,
            conv_out: CausalConv1d::load_simple(loader, &format!("{prefix}.conv_out"), 3, 1, true)?,
        })
    }

    pub(super) fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    fn sr_bucket_idx(&self, sample_rate: i32) -> usize {
        match &self.sr_boundaries {
            Some(bounds) => bounds.iter().filter(|&&b| sample_rate >= b).count(),
            None => 0,
        }
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        t_in: usize,
        sample_rate: i32,
        mut state: Option<&mut StreamingDecoderState>,
        rng_state: &mut u64,
    ) -> Result<(TensorRef, usize)> {
        let (mut h, mut t) =
            self.conv_in
                .forward(run, t_in, state.as_deref_mut().map(|s| &mut s.conv_in))?;
        let mut curr_c = self.conv_in.out_channels();
        let sr_idx = self.sr_bucket_idx(sample_rate);
        for (i, block) in self.blocks.iter().enumerate() {
            if let Some(cond) = self.sr_cond_layers.get(i) {
                let next = cond.forward(run, h, t, curr_c, sr_idx)?;
                run.release(h);
                h = next;
            }
            let block_state = state.as_deref_mut().map(|s| &mut s.blocks[i]);
            let (next, t_next) = block.forward(run, h, t, block_state, rng_state)?;
            run.release(h);
            (h, t) = (next, t_next);
            curr_c = block.conv_t.c_out;
        }
        let s = self.snake_out.forward(run, h, t)?;
        run.release(h);
        let (h_out, t_out) = self
            .conv_out
            .forward(run, s, t, state.map(|st| &mut st.conv_out))?;
        run.release(s);
        let out = run.emit_f32(t_out, 1, |r, dst| {
            r.ops.tanh_f32(&r.batch, r.resolve(h_out), dst, t_out)
        })?;
        run.release(h_out);
        Ok((out, t_out))
    }
}
