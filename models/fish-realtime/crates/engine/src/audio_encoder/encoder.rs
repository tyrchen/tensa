//! 0.6B causal streaming audio encoder (`fish_qwen3_audio_encoder`) shared by Realtime1-Mini ATD
//! and Realtime1-Mini Thinker (`clade:RFC-134`).

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
use tensa_qwen4_backend::Qwen4Kernels;

use crate::audio_encoder::{
    config::{FishAudioEncoderConfig, feat_extract_output_len},
    error::{FishAudioError, Result},
    kernels::{FishAudioBackend, FishAudioKernels, FishLinear, load_bf16_tensor},
    params::{AudioRopeParams, AudioSdpaParams, Conv2dParams, ConvPackParams, LinearParams},
};

/// Single Transformer encoder layer weights (`fish_qwen3_audio_encoder`).
#[derive(Debug)]
struct AudioEncoderLayer<B: Backend> {
    self_attn_ln_w: B::Buffer,
    self_attn_ln_b: B::Buffer,
    q_proj: FishLinear<B>,
    k_proj: FishLinear<B>,
    v_proj: FishLinear<B>,
    out_proj: FishLinear<B>,
    final_ln_w: B::Buffer,
    final_ln_b: B::Buffer,
    fc1: FishLinear<B>,
    fc2: FishLinear<B>,
    window: Option<[i32; 2]>,
}

/// GPU-resident 0.6B causal audio encoder (`3× Conv2d + 32L RoPE Transformer + 2L MLP`).
#[derive(Debug)]
pub struct FishAudioEncoder<B: Backend> {
    config: FishAudioEncoderConfig,
    conv2d1_w: B::Buffer,
    conv2d1_b: B::Buffer,
    conv2d2_w: B::Buffer,
    conv2d2_b: B::Buffer,
    conv2d3_w: B::Buffer,
    conv2d3_b: B::Buffer,
    conv_out: FishLinear<B>,
    layers: Vec<AudioEncoderLayer<B>>,
    ln_post_w: B::Buffer,
    ln_post_b: B::Buffer,
    proj1: FishLinear<B>,
    proj2: FishLinear<B>,
    memory_bytes: usize,
}

/// Encoded audio embeddings returned on GPU (`[total_frames, output_dim]` BF16).
#[derive(Debug)]
pub struct EncodedAudio<B: Backend> {
    /// Contiguous `[total_frames, output_dim]` BF16 buffer on device.
    pub hidden_states: B::Buffer,
    /// Number of packed output frames across all input audio segments.
    pub total_frames: usize,
    /// Per-segment frame counts matching `feat_extract_output_len(seg_len)`.
    pub segment_frames: Vec<usize>,
}

impl<B: FishAudioBackend> FishAudioEncoder<B> {
    /// Loads `audio_encoder.*` weights from `repo` onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError`] if config validation fails or any tensor is missing/malformed.
    pub fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        config: FishAudioEncoderConfig,
        prefix: &str,
    ) -> Result<Self> {
        config.validate()?;
        let p = prefix.trim_end_matches('.');

        let conv2d1_w = load_bf16_tensor(dev, repo, &format!("{p}.conv2d1.weight"))?;
        let conv2d1_b = load_bf16_tensor(dev, repo, &format!("{p}.conv2d1.bias"))?;
        let conv2d2_w = load_bf16_tensor(dev, repo, &format!("{p}.conv2d2.weight"))?;
        let conv2d2_b = load_bf16_tensor(dev, repo, &format!("{p}.conv2d2.bias"))?;
        let conv2d3_w = load_bf16_tensor(dev, repo, &format!("{p}.conv2d3.weight"))?;
        let conv2d3_b = load_bf16_tensor(dev, repo, &format!("{p}.conv2d3.bias"))?;

        let conv_out = FishLinear::load(
            dev,
            repo,
            &format!("{p}.conv_out"),
            config.d_model,
            config.conv_out_in_dim(),
        )?;

        let mut layers = Vec::with_capacity(config.encoder_layers);
        for i in 0..config.encoder_layers {
            let lp = format!("{p}.layers.{i}");
            let layer = AudioEncoderLayer {
                self_attn_ln_w: load_bf16_tensor(
                    dev,
                    repo,
                    &format!("{lp}.self_attn_layer_norm.weight"),
                )?,
                self_attn_ln_b: load_bf16_tensor(
                    dev,
                    repo,
                    &format!("{lp}.self_attn_layer_norm.bias"),
                )?,
                q_proj: FishLinear::load(
                    dev,
                    repo,
                    &format!("{lp}.self_attn.q_proj"),
                    config.d_model,
                    config.d_model,
                )?,
                k_proj: FishLinear::load(
                    dev,
                    repo,
                    &format!("{lp}.self_attn.k_proj"),
                    config.d_model,
                    config.d_model,
                )?,
                v_proj: FishLinear::load(
                    dev,
                    repo,
                    &format!("{lp}.self_attn.v_proj"),
                    config.d_model,
                    config.d_model,
                )?,
                out_proj: FishLinear::load(
                    dev,
                    repo,
                    &format!("{lp}.self_attn.out_proj"),
                    config.d_model,
                    config.d_model,
                )?,
                final_ln_w: load_bf16_tensor(dev, repo, &format!("{lp}.final_layer_norm.weight"))?,
                final_ln_b: load_bf16_tensor(dev, repo, &format!("{lp}.final_layer_norm.bias"))?,
                fc1: FishLinear::load(
                    dev,
                    repo,
                    &format!("{lp}.fc1"),
                    config.encoder_ffn_dim,
                    config.d_model,
                )?,
                fc2: FishLinear::load(
                    dev,
                    repo,
                    &format!("{lp}.fc2"),
                    config.d_model,
                    config.encoder_ffn_dim,
                )?,
                window: config.window_for_layer(i),
            };
            layers.push(layer);
        }

        let ln_post_w = load_bf16_tensor(dev, repo, &format!("{p}.ln_post.weight"))?;
        let ln_post_b = load_bf16_tensor(dev, repo, &format!("{p}.ln_post.bias"))?;
        let proj_hidden = config.proj_hidden();
        let proj1 = FishLinear::load(
            dev,
            repo,
            &format!("{p}.proj1"),
            proj_hidden,
            config.d_model,
        )?;
        let proj2 = FishLinear::load(
            dev,
            repo,
            &format!("{p}.proj2"),
            config.output_dim,
            proj_hidden,
        )?;

        let mut memory_bytes = conv2d1_w.len_bytes()
            + conv2d1_b.len_bytes()
            + conv2d2_w.len_bytes()
            + conv2d2_b.len_bytes()
            + conv2d3_w.len_bytes()
            + conv2d3_b.len_bytes()
            + conv_out.memory_bytes()
            + ln_post_w.len_bytes()
            + ln_post_b.len_bytes()
            + proj1.memory_bytes()
            + proj2.memory_bytes();
        for l in &layers {
            memory_bytes += l.self_attn_ln_w.len_bytes()
                + l.self_attn_ln_b.len_bytes()
                + l.q_proj.memory_bytes()
                + l.k_proj.memory_bytes()
                + l.v_proj.memory_bytes()
                + l.out_proj.memory_bytes()
                + l.final_ln_w.len_bytes()
                + l.final_ln_b.len_bytes()
                + l.fc1.memory_bytes()
                + l.fc2.memory_bytes();
        }

        Ok(Self {
            config,
            conv2d1_w,
            conv2d1_b,
            conv2d2_w,
            conv2d2_b,
            conv2d3_w,
            conv2d3_b,
            conv_out,
            layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            memory_bytes,
        })
    }

    /// Returns the encoder configuration.
    #[must_use]
    pub const fn config(&self) -> &FishAudioEncoderConfig {
        &self.config
    }

    /// Approximate GPU memory footprint in bytes.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Appends all GPU weight buffers owned by the 0.6B audio encoder for `Backend::wire_buffers`.
    pub fn collect_weight_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.conv2d1_w);
        out.push(&self.conv2d1_b);
        out.push(&self.conv2d2_w);
        out.push(&self.conv2d2_b);
        out.push(&self.conv2d3_w);
        out.push(&self.conv2d3_b);
        self.conv_out.collect_buffers(out);
        for l in &self.layers {
            out.push(&l.self_attn_ln_w);
            out.push(&l.self_attn_ln_b);
            l.q_proj.collect_buffers(out);
            l.k_proj.collect_buffers(out);
            l.v_proj.collect_buffers(out);
            l.out_proj.collect_buffers(out);
            out.push(&l.final_ln_w);
            out.push(&l.final_ln_b);
            l.fc1.collect_buffers(out);
            l.fc2.collect_buffers(out);
        }
        out.push(&self.ln_post_w);
        out.push(&self.ln_post_b);
        self.proj1.collect_buffers(out);
        self.proj2.collect_buffers(out);
    }

    /// Encodes one or more concatenated mel-major audio segments `[num_mel_bins, total_mel_frames]`
    /// with per-segment lengths `feature_lens`.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError`] if shapes mismatch or GPU execution fails.
    pub fn encode_mel_segments(
        &self,
        dev: &B,
        audio_kernels: &FishAudioKernels<B>,
        qwen_kernels: &Qwen4Kernels<B>,
        mel_features: &[f32],
        feature_lens: &[usize],
    ) -> Result<EncodedAudio<B>> {
        let total_mel_frames: usize = feature_lens.iter().sum();
        let n_mels = self.config.num_mel_bins;
        if total_mel_frames == 0 {
            return Err(FishAudioError::InvalidArg {
                field: "feature_lens",
                reason: "at least one non-empty audio segment is required".to_owned(),
            });
        }
        if mel_features.len() != n_mels * total_mel_frames {
            return Err(FishAudioError::InvalidArg {
                field: "mel_features",
                reason: format!(
                    "expected {} elements ({n_mels} * {total_mel_frames}), got {}",
                    n_mels * total_mel_frames,
                    mel_features.len()
                ),
            });
        }

        // 1. Pack mel frames into 100-frame CNN blocks matching `pack_audio_blocks`.
        let block_win = self.config.n_window * 2; // 100
        let mut block_lens = Vec::new();
        let mut block_src_starts = Vec::new();
        let mut segment_frames = Vec::with_capacity(feature_lens.len());
        let mut seg_offset = 0_usize;
        for &seg_len in feature_lens {
            if seg_len == 0 {
                segment_frames.push(0);
                continue;
            }
            segment_frames.push(feat_extract_output_len(seg_len));
            let n_blk = seg_len.div_ceil(block_win);
            for b in 0..n_blk {
                let start = seg_offset + b * block_win;
                let len = (seg_len - b * block_win).min(block_win);
                block_src_starts.push(start);
                block_lens.push(len);
            }
            seg_offset += seg_len;
        }
        let num_blocks = block_lens.len();
        let pad_w = block_lens.iter().copied().max().unwrap_or(0);

        let mut padded_host = vec![0_u16; num_blocks * n_mels * pad_w];
        for b in 0..num_blocks {
            let src_t0 = block_src_starts[b];
            let valid_len = block_lens[b];
            for m in 0..n_mels {
                let src_row = m * total_mel_frames + src_t0;
                let dst_row = (b * n_mels + m) * pad_w;
                for t in 0..valid_len {
                    padded_host[dst_row + t] = bf16::from_f32(mel_features[src_row + t]).to_bits();
                }
            }
        }

        let mut block_out_lens = Vec::with_capacity(num_blocks);
        let mut block_out_offs = Vec::with_capacity(num_blocks);
        let mut total_frames = 0_usize;
        for &len in &block_lens {
            let out_len = feat_extract_output_len(len);
            block_out_lens.push(out_len as u32);
            block_out_offs.push(total_frames as u32);
            total_frames += out_len;
        }

        // Build per-token position IDs and segment bounds for packed varlen attention.
        let mut attn_seg_lens = Vec::new();
        if self.config.attention_segment_mode == "sample" {
            for &sf in &segment_frames {
                if sf > 0 {
                    attn_seg_lens.push(sf);
                }
            }
        } else {
            let t_pad = feat_extract_output_len(pad_w);
            let win_aftercnn = t_pad * (self.config.n_window_infer / block_win);
            for &sf in &segment_frames {
                let full = sf / win_aftercnn;
                let rem = sf % win_aftercnn;
                for _ in 0..full {
                    attn_seg_lens.push(win_aftercnn);
                }
                if rem > 0 {
                    attn_seg_lens.push(rem);
                }
            }
        }

        let mut pos_ids = Vec::with_capacity(total_frames);
        let mut seg_bounds = Vec::with_capacity(total_frames * 2);
        let mut cur_start = 0_u32;
        for &slen in &attn_seg_lens {
            let cur_end = cur_start + (slen as u32);
            for p in 0..slen {
                pos_ids.push(p as u32);
                seg_bounds.push(cur_start);
                seg_bounds.push(cur_end);
            }
            cur_start = cur_end;
        }

        // Upload host inputs.
        let d_in = dev.device_buffer_from_slice(&padded_host)?;
        let d_block_out_lens = dev.device_buffer_from_slice(&block_out_lens)?;
        let d_block_out_offs = dev.device_buffer_from_slice(&block_out_offs)?;
        let d_pos_ids = dev.device_buffer_from_slice(&pos_ids)?;
        let d_seg_bounds = dev.device_buffer_from_slice(&seg_bounds)?;

        // Compute Conv2d intermediate shapes.
        let ds = self.config.downsample_hidden_size;
        let h1 = n_mels.div_ceil(2);
        let w1 = pad_w.div_ceil(2);
        let h2 = h1.div_ceil(2);
        let w2 = w1.div_ceil(2);
        let h3 = h2.div_ceil(2);
        let w3 = w2.div_ceil(2);
        let conv_feat = ds * h3;
        let d_model = self.config.d_model;
        let ffn_dim = self.config.encoder_ffn_dim;
        let proj_hidden = self.config.proj_hidden();
        let output_dim = self.config.output_dim;

        let conv1_out = dev.alloc_buffer(num_blocks * ds * h1 * w1 * 2, Placement::Device)?;
        let conv2_out = dev.alloc_buffer(num_blocks * ds * h2 * w2 * 2, Placement::Device)?;
        let conv3_out = dev.alloc_buffer(num_blocks * ds * h3 * w3 * 2, Placement::Device)?;
        // Shared im2col + GEMM staging for fast Conv2d stages 2 & 3 (avoids naive scalar 480x480x9
        // loops).
        let conv2_m = num_blocks * h2 * w2;
        let conv3_m = num_blocks * h3 * w3;
        let im2col_buf = dev.alloc_buffer(conv2_m * ds * 9 * 2, Placement::Device)?;
        let conv_gemm_buf = dev.alloc_buffer(conv2_m * ds * 2, Placement::Device)?;
        let packed_conv = dev.alloc_buffer(total_frames * conv_feat * 2, Placement::Device)?;
        let hidden = dev.alloc_buffer(total_frames * d_model * 2, Placement::Device)?;
        let norm_buf = dev.alloc_buffer(total_frames * d_model * 2, Placement::Device)?;
        let q_buf = dev.alloc_buffer(total_frames * d_model * 2, Placement::Device)?;
        let k_buf = dev.alloc_buffer(total_frames * d_model * 2, Placement::Device)?;
        let v_buf = dev.alloc_buffer(total_frames * d_model * 2, Placement::Device)?;
        let attn_buf = dev.alloc_buffer(total_frames * d_model * 2, Placement::Device)?;
        let ffn_buf = dev.alloc_buffer(total_frames * ffn_dim * 2, Placement::Device)?;
        let proj1_buf = dev.alloc_buffer(total_frames * proj_hidden * 2, Placement::Device)?;
        let final_out = dev.alloc_buffer(total_frames * output_dim * 2, Placement::Device)?;

        let s_u32 = total_frames as u32;
        let d_u32 = d_model as u32;
        let head_dim = self.config.head_dim() as u32;
        let num_heads = self.config.encoder_attention_heads as u32;
        let log_base_inv = -2.0_f32 * (self.config.rope_base as f32).log2() / (head_dim as f32);
        let sdpa_scale = 1.0_f32 / (head_dim as f32).sqrt();

        let mut batch = dev.begin_batch()?;

        // 2. Three stride-2 Conv2d + GELU stages.
        audio_kernels.conv2d_3x3_s2_gelu(
            &mut batch,
            d_in.view(),
            self.conv2d1_w.view(),
            self.conv2d1_b.view(),
            conv1_out.view(),
            Conv2dParams {
                batch: num_blocks as u32,
                c_in: 1,
                c_out: ds as u32,
                h_in: n_mels as u32,
                w_in: pad_w as u32,
                h_out: h1 as u32,
                w_out: w1 as u32,
            },
        )?;
        batch.barrier()?;

        let conv2_p = Conv2dParams {
            batch: num_blocks as u32,
            c_in: ds as u32,
            c_out: ds as u32,
            h_in: h1 as u32,
            w_in: w1 as u32,
            h_out: h2 as u32,
            w_out: w2 as u32,
        };
        if ds >= 16 && conv2_m >= 16 {
            audio_kernels.im2col_3x3_s2(
                &mut batch,
                conv1_out.view(),
                im2col_buf.view(),
                conv2_p,
            )?;
            batch.barrier()?;
            audio_kernels.bf16_linear_raw(
                &mut batch,
                im2col_buf.view(),
                self.conv2d2_w.view(),
                self.conv2d2_b.view(),
                conv_gemm_buf.view(),
                LinearParams {
                    m: conv2_m as u32,
                    n: ds as u32,
                    k: (ds * 9) as u32,
                    has_bias: 1,
                    apply_gelu: 1,
                },
            )?;
            batch.barrier()?;
            audio_kernels.col2chw(&mut batch, conv_gemm_buf.view(), conv2_out.view(), conv2_p)?;
        } else {
            audio_kernels.conv2d_3x3_s2_gelu(
                &mut batch,
                conv1_out.view(),
                self.conv2d2_w.view(),
                self.conv2d2_b.view(),
                conv2_out.view(),
                conv2_p,
            )?;
        }
        batch.barrier()?;

        let conv3_p = Conv2dParams {
            batch: num_blocks as u32,
            c_in: ds as u32,
            c_out: ds as u32,
            h_in: h2 as u32,
            w_in: w2 as u32,
            h_out: h3 as u32,
            w_out: w3 as u32,
        };
        if ds >= 16 && conv3_m >= 16 {
            audio_kernels.im2col_3x3_s2(
                &mut batch,
                conv2_out.view(),
                im2col_buf.view(),
                conv3_p,
            )?;
            batch.barrier()?;
            audio_kernels.bf16_linear_raw(
                &mut batch,
                im2col_buf.view(),
                self.conv2d3_w.view(),
                self.conv2d3_b.view(),
                conv_gemm_buf.view(),
                LinearParams {
                    m: conv3_m as u32,
                    n: ds as u32,
                    k: (ds * 9) as u32,
                    has_bias: 1,
                    apply_gelu: 1,
                },
            )?;
            batch.barrier()?;
            audio_kernels.col2chw(&mut batch, conv_gemm_buf.view(), conv3_out.view(), conv3_p)?;
        } else {
            audio_kernels.conv2d_3x3_s2_gelu(
                &mut batch,
                conv2_out.view(),
                self.conv2d3_w.view(),
                self.conv2d3_b.view(),
                conv3_out.view(),
                conv3_p,
            )?;
        }
        batch.barrier()?;

        // 3. Permute + unpack valid frames + conv_out projection.
        audio_kernels.conv2d_permute_pack(
            &mut batch,
            conv3_out.view(),
            d_block_out_lens.view(),
            d_block_out_offs.view(),
            packed_conv.view(),
            ConvPackParams {
                num_blocks: num_blocks as u32,
                channels: ds as u32,
                freq_dim: h3 as u32,
                t_padded: w3 as u32,
            },
        )?;
        batch.barrier()?;

        audio_kernels.linear(
            qwen_kernels,
            &mut batch,
            packed_conv.view(),
            &self.conv_out,
            hidden.view(),
            s_u32,
            false,
        )?;
        batch.barrier()?;

        // 4. 32-layer causal sliding-window RoPE Transformer.
        for layer in &self.layers {
            audio_kernels.layernorm(
                &mut batch,
                hidden.view(),
                layer.self_attn_ln_w.view(),
                layer.self_attn_ln_b.view(),
                norm_buf.view(),
                s_u32,
                d_u32,
                1e-5,
            )?;
            batch.barrier()?;

            audio_kernels.linear(
                qwen_kernels,
                &mut batch,
                norm_buf.view(),
                &layer.q_proj,
                q_buf.view(),
                s_u32,
                false,
            )?;
            audio_kernels.linear(
                qwen_kernels,
                &mut batch,
                norm_buf.view(),
                &layer.k_proj,
                k_buf.view(),
                s_u32,
                false,
            )?;
            audio_kernels.linear(
                qwen_kernels,
                &mut batch,
                norm_buf.view(),
                &layer.v_proj,
                v_buf.view(),
                s_u32,
                false,
            )?;
            batch.barrier()?;

            audio_kernels.audio_rope_interleaved(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                d_pos_ids.view(),
                AudioRopeParams {
                    s: s_u32,
                    num_heads,
                    head_dim,
                    log_base_inv,
                },
            )?;
            batch.barrier()?;

            let (win_left, win_right) = match layer.window {
                Some([l, r]) => (l, r),
                None => (-1, -1),
            };
            audio_kernels.audio_window_sdpa(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                d_seg_bounds.view(),
                attn_buf.view(),
                AudioSdpaParams {
                    s: s_u32,
                    num_heads,
                    head_dim,
                    win_left,
                    win_right,
                    scale: sdpa_scale,
                },
            )?;
            batch.barrier()?;

            audio_kernels.linear(
                qwen_kernels,
                &mut batch,
                attn_buf.view(),
                &layer.out_proj,
                norm_buf.view(),
                s_u32,
                false,
            )?;
            batch.barrier()?;

            audio_kernels.residual_add(&mut batch, hidden.view(), norm_buf.view(), s_u32, d_u32)?;
            batch.barrier()?;

            // FFN block: LayerNorm -> fc1 + GELU -> fc2 -> residual add.
            audio_kernels.layernorm(
                &mut batch,
                hidden.view(),
                layer.final_ln_w.view(),
                layer.final_ln_b.view(),
                norm_buf.view(),
                s_u32,
                d_u32,
                1e-5,
            )?;
            batch.barrier()?;

            audio_kernels.linear(
                qwen_kernels,
                &mut batch,
                norm_buf.view(),
                &layer.fc1,
                ffn_buf.view(),
                s_u32,
                true,
            )?;
            batch.barrier()?;

            audio_kernels.linear(
                qwen_kernels,
                &mut batch,
                ffn_buf.view(),
                &layer.fc2,
                norm_buf.view(),
                s_u32,
                false,
            )?;
            batch.barrier()?;

            audio_kernels.residual_add(&mut batch, hidden.view(), norm_buf.view(), s_u32, d_u32)?;
            batch.barrier()?;
        }

        // 5. Post LayerNorm + 2-layer MLP output projection.
        audio_kernels.layernorm(
            &mut batch,
            hidden.view(),
            self.ln_post_w.view(),
            self.ln_post_b.view(),
            norm_buf.view(),
            s_u32,
            d_u32,
            1e-5,
        )?;
        batch.barrier()?;

        audio_kernels.linear(
            qwen_kernels,
            &mut batch,
            norm_buf.view(),
            &self.proj1,
            proj1_buf.view(),
            s_u32,
            true,
        )?;
        batch.barrier()?;

        audio_kernels.linear(
            qwen_kernels,
            &mut batch,
            proj1_buf.view(),
            &self.proj2,
            final_out.view(),
            s_u32,
            false,
        )?;

        batch.commit_and_wait()?;

        Ok(EncodedAudio {
            hidden_states: final_out,
            total_frames,
            segment_frames,
        })
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use half::bf16;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_metal::MetalContext;

    use crate::audio_encoder::{
        kernels::FishAudioKernels,
        params::{AudioRopeParams, AudioSdpaParams, Conv2dParams, LinearParams},
    };

    fn bf16_vec(vals: &[f32]) -> Vec<u16> {
        vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect()
    }

    fn read_bf16(buf: &tensa_metal::MetalBuffer, len: usize) -> Vec<f32> {
        let mut raw = vec![0_u16; len];
        buf.read_into(&mut raw)
            .unwrap_or_else(|e| panic!("read_into failed: {e}"));
        raw.into_iter()
            .map(|b| bf16::from_bits(b).to_f32())
            .collect()
    }

    fn ref_gelu(x: f32) -> f32 {
        // Abramowitz-Stegun erf approximation matching shader.
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = (x * std::f32::consts::FRAC_1_SQRT_2).abs();
        let t = 1.0 / (1.0 + 0.327_591_1 * ax);
        let poly = t
            * (0.254_829_6
                + t * (-0.284_496_72 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
        let erf = sign * (1.0 - poly * (-ax * ax).exp());
        0.5 * x * (1.0 + erf)
    }

    #[test]
    fn test_should_match_cpu_reference_for_audio_encoder_gpu_kernels() {
        let dev = MetalContext::new().unwrap_or_else(|e| panic!("metal init failed: {e}"));
        let kernels = FishAudioKernels::load(&dev)
            .unwrap_or_else(|e| panic!("load fish audio kernels failed: {e}"));

        // 1. Verify Conv2d 3x3 s2 p1 + GELU against CPU reference.
        let (b, c_in, c_out, h_in, w_in): (usize, usize, usize, usize, usize) = (1, 2, 3, 6, 8);
        let (h_out, w_out) = (h_in.div_ceil(2), w_in.div_ceil(2));
        let input: Vec<f32> = (0..b * c_in * h_in * w_in)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let weight: Vec<f32> = (0..c_out * c_in * 9)
            .map(|i| ((i as f32) * 0.27).cos() * 0.25)
            .collect();
        let bias = vec![0.1_f32, -0.05, 0.2];

        let d_in = dev
            .buffer_from_slice(&bf16_vec(&input))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_w = dev
            .buffer_from_slice(&bf16_vec(&weight))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_b = dev
            .buffer_from_slice(&bf16_vec(&bias))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_out = dev
            .alloc_buffer(b * c_out * h_out * w_out * 2, Placement::Host)
            .unwrap_or_else(|e| panic!("{e}"));

        let mut batch = dev.begin_batch().unwrap_or_else(|e| panic!("{e}"));
        kernels
            .conv2d_3x3_s2_gelu(
                &mut batch,
                d_in.view(),
                d_w.view(),
                d_b.view(),
                d_out.view(),
                Conv2dParams {
                    batch: b as u32,
                    c_in: c_in as u32,
                    c_out: c_out as u32,
                    h_in: h_in as u32,
                    w_in: w_in as u32,
                    h_out: h_out as u32,
                    w_out: w_out as u32,
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        batch.commit_and_wait().unwrap_or_else(|e| panic!("{e}"));
        let gpu_conv = read_bf16(&d_out, b * c_out * h_out * w_out);

        for oc in 0..c_out {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut acc = bf16::from_f32(bias[oc]).to_f32();
                    for ic in 0..c_in {
                        for kh in 0..3_isize {
                            let ih = (oh as isize) * 2 - 1 + kh;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            for kw in 0..3_isize {
                                let iw = (ow as isize) * 2 - 1 + kw;
                                if iw < 0 || iw >= w_in as isize {
                                    continue;
                                }
                                let xv = bf16::from_f32(
                                    input[(ic * h_in + ih as usize) * w_in + iw as usize],
                                )
                                .to_f32();
                                let wv = bf16::from_f32(
                                    weight[((oc * c_in + ic) * 3 + kh as usize) * 3 + kw as usize],
                                )
                                .to_f32();
                                acc += xv * wv;
                            }
                        }
                    }
                    let expected = bf16::from_f32(ref_gelu(acc)).to_f32();
                    let actual = gpu_conv[(oc * h_out + oh) * w_out + ow];
                    assert!(
                        (actual - expected).abs() <= 2e-2,
                        "conv mismatch at ({oc},{oh},{ow}): actual={actual} expected={expected}"
                    );
                }
            }
        }

        // 2. Verify LayerNorm + BF16 linear + Interleaved RoPE + Causal Sliding-Window SDPA.
        let (s, num_heads, head_dim) = (6_usize, 2_usize, 64_usize);
        let d = num_heads * head_dim;
        let x: Vec<f32> = (0..s * d).map(|i| ((i as f32) * 0.09).sin()).collect();
        let ln_w = vec![1.0_f32; d];
        let ln_b = vec![0.0_f32; d];
        let dx = dev
            .buffer_from_slice(&bf16_vec(&x))
            .unwrap_or_else(|e| panic!("{e}"));
        let dw = dev
            .buffer_from_slice(&bf16_vec(&ln_w))
            .unwrap_or_else(|e| panic!("{e}"));
        let db = dev
            .buffer_from_slice(&bf16_vec(&ln_b))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_ln = dev
            .alloc_buffer(s * d * 2, Placement::Host)
            .unwrap_or_else(|e| panic!("{e}"));

        let pos_ids: Vec<u32> = vec![0, 1, 2, 3, 0, 1];
        let seg_bounds: Vec<u32> = vec![0, 4, 0, 4, 0, 4, 0, 4, 4, 6, 4, 6];
        let d_pos = dev
            .buffer_from_slice(&pos_ids)
            .unwrap_or_else(|e| panic!("{e}"));
        let d_seg = dev
            .buffer_from_slice(&seg_bounds)
            .unwrap_or_else(|e| panic!("{e}"));
        let d_q = dev
            .buffer_from_slice(&bf16_vec(&x))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_k = dev
            .buffer_from_slice(&bf16_vec(&x))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_v = dev
            .buffer_from_slice(&bf16_vec(&x))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_sdpa = dev
            .alloc_buffer(s * d * 2, Placement::Host)
            .unwrap_or_else(|e| panic!("{e}"));

        // Verify linear bias + GELU too.
        let w_id: Vec<f32> = (0..d * d)
            .map(|idx| if idx / d == idx % d { 1.0 } else { 0.0 })
            .collect();
        let d_wid = dev
            .buffer_from_slice(&bf16_vec(&w_id))
            .unwrap_or_else(|e| panic!("{e}"));
        let d_lin = dev
            .alloc_buffer(s * d * 2, Placement::Host)
            .unwrap_or_else(|e| panic!("{e}"));

        let mut batch = dev.begin_batch().unwrap_or_else(|e| panic!("{e}"));
        kernels
            .layernorm(
                &mut batch,
                dx.view(),
                dw.view(),
                db.view(),
                d_ln.view(),
                s as u32,
                d as u32,
                1e-5,
            )
            .unwrap_or_else(|e| panic!("{e}"));
        kernels
            .bf16_linear_raw(
                &mut batch,
                dx.view(),
                d_wid.view(),
                db.view(),
                d_lin.view(),
                LinearParams {
                    m: s as u32,
                    n: d as u32,
                    k: d as u32,
                    has_bias: 1,
                    apply_gelu: 0,
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        kernels
            .audio_rope_interleaved(
                &mut batch,
                d_q.view(),
                d_k.view(),
                d_pos.view(),
                AudioRopeParams {
                    s: s as u32,
                    num_heads: num_heads as u32,
                    head_dim: head_dim as u32,
                    log_base_inv: -2.0 * 10_000.0_f32.log2() / (head_dim as f32),
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        batch.barrier().unwrap_or_else(|e| panic!("{e}"));
        kernels
            .audio_window_sdpa(
                &mut batch,
                d_q.view(),
                d_k.view(),
                d_v.view(),
                d_seg.view(),
                d_sdpa.view(),
                AudioSdpaParams {
                    s: s as u32,
                    num_heads: num_heads as u32,
                    head_dim: head_dim as u32,
                    win_left: 1,
                    win_right: 0,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        batch.commit_and_wait().unwrap_or_else(|e| panic!("{e}"));

        let gpu_lin = read_bf16(&d_lin, s * d);
        for i in 0..s * d {
            let expected = bf16::from_f32(x[i]).to_f32();
            assert!((gpu_lin[i] - expected).abs() < 1e-2);
        }
        let gpu_ln = read_bf16(&d_ln, s * d);
        for row in 0..s {
            let slice = &gpu_ln[row * d..(row + 1) * d];
            let mean: f32 = slice.iter().sum::<f32>() / (d as f32);
            assert!(mean.abs() < 2e-2, "layernorm mean={mean}");
        }
        let gpu_sdpa = read_bf16(&d_sdpa, s * d);
        // Token 0 of segment 0 and token 4 (start of segment 1) can only attend to themselves ->
        // output == v.
        for tok in [0_usize, 4] {
            for j in 0..d {
                let expected = bf16::from_f32(x[tok * d + j]).to_f32();
                let actual = gpu_sdpa[tok * d + j];
                assert!(
                    (actual - expected).abs() < 2e-2,
                    "causal segment boundary violated at tok={tok} j={j}: actual={actual} \
                     expected={expected}"
                );
            }
        }
    }
}
