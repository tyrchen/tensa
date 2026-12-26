//! Stage 1 GPT-2 `UnifiedVoice` autoregressive decoder (`gpt_int8.safetensors`) with 8-bit group
//! quantization (`group_size=64, bits=8`) and zero-allocation in-place native Metal KV cache.

use std::{path::Path, sync::Arc};

use crate::{
    core::{
        align::{ALIGNMENT_HEADS, ALIGNMENT_LAYERS},
        error::{IndexTtsError, Result},
        models::{
            CoreMetal, FilteredWeights, ModelWeightKind, SafeTensorsLoader, Tensor,
            metal::{WeightLinear, metal_err},
        },
    },
    metal_runtime::{
        BufferSlice, CommandBatch, MetalBuffer, ScratchArena,
        ops::{BinaryOp, UnaryAct},
    },
};

/// GPT hidden model dimension (`1280`).
pub const GPT_DIM: usize = 1_280;
/// Number of attention heads (`20`).
pub const GPT_NUM_HEADS: usize = 20;
/// Per-head dimension (`64`).
pub const GPT_HEAD_DIM: usize = 64;
/// Number of GPT-2 transformer layers (`24`).
pub const GPT_NUM_LAYERS: usize = 24;
/// MLP intermediate dimension (`5120`).
pub const GPT_INNER_DIM: usize = 5_120;
/// `LayerNorm` epsilon (`1e-5`).
pub const GPT_NORM_EPS: f32 = 1e-5;
/// Mel token vocabulary size (`8194`).
pub const GPT_MEL_VOCAB: usize = 8_194;
/// Text token vocabulary size (`60510`).
pub const GPT_TEXT_VOCAB: usize = 60_510;
/// Language token vocabulary size (`107`).
pub const GPT_LANG_VOCAB: usize = 107;
/// Maximum Mel positional embedding length (`1818`).
pub const GPT_MEL_POS_LEN: usize = 1_818;
/// Maximum text positional embedding length (`602`).
pub const GPT_TEXT_POS_LEN: usize = 602;
/// Default preallocated KV cache sequence capacity (`2048`).
pub const DEFAULT_KV_MAX_SEQ: usize = 2_048;

/// Start-of-text token ID (`0`).
pub const START_TEXT_TOKEN: i32 = 0;
/// End-of-text token ID (`1`).
pub const STOP_TEXT_TOKEN: i32 = 1;
/// Start-of-Mel token ID (`8192`).
pub const START_MEL_TOKEN: i32 = 8_192;
/// Stop-of-Mel token ID (`8193`).
pub const STOP_MEL_TOKEN: i32 = 8_193;

const ATTN_SCALE: f32 = 0.125; // 64^(-0.5)
const KV_ALLOC_STEP: usize = 256;
/// Number of conditioning frames preceding the text span (`3`).
const CONDS_PREFIX: usize = 3;

/// Preallocated in-place Key/Value cache across all 24 GPT-2 attention layers in unified Metal
/// memory, paired with a reusable `M=1` decode scratch arena and output logits buffer so single-
/// token decode performs zero runtime allocations.
#[derive(Debug)]
pub struct KvCache {
    rt: Arc<CoreMetal>,
    keys: Vec<MetalBuffer>,
    values: Vec<MetalBuffer>,
    cur_cap: usize,
    valid_len: usize,
    max_seq: usize,
    step_in: MetalBuffer,
    step_arena: ScratchArena,
    logits_buf: MetalBuffer,
}

impl KvCache {
    /// Allocates a new zero-initialized [`KvCache`] with capacity up to `max_seq` tokens.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `max_seq == 0`, or [`IndexTtsError::Mlx`] if
    /// Metal buffer allocation fails.
    pub fn new(max_seq: usize) -> Result<Self> {
        if max_seq == 0 {
            return Err(IndexTtsError::validation(
                "max_seq",
                "KV cache max_seq must be >= 1",
            ));
        }
        let rt = CoreMetal::shared()?;
        let init_cap = max_seq.min(KV_ALLOC_STEP);
        let layer_bytes = init_cap * GPT_DIM * 4;
        let mut keys = Vec::with_capacity(GPT_NUM_LAYERS);
        let mut values = Vec::with_capacity(GPT_NUM_LAYERS);
        for _ in 0..GPT_NUM_LAYERS {
            keys.push(rt.ctx.alloc_buffer(layer_bytes).map_err(metal_err)?);
            values.push(rt.ctx.alloc_buffer(layer_bytes).map_err(metal_err)?);
        }
        let step_in = rt.ctx.alloc_buffer(GPT_DIM * 4).map_err(metal_err)?;
        // M=1 scratch needs: h_a(1280), h_b(1280), n1(1280), qkv(3840), attn(1280), fc(5120)
        // = ~14k floats (~56 KB); allocate 256 KB with generous 256-byte alignment margin.
        let step_arena = ScratchArena::new(&rt.ctx, 256 * 1024).map_err(metal_err)?;
        let logits_buf = rt.ctx.alloc_buffer(GPT_MEL_VOCAB * 4).map_err(metal_err)?;

        Ok(Self {
            rt,
            keys,
            values,
            cur_cap: init_cap,
            valid_len: 0,
            max_seq,
            step_in,
            step_arena,
            logits_buf,
        })
    }

    /// Resets the valid sequence length to `0`, retaining preallocated layer buffers for reuse.
    pub fn reset(&mut self) {
        self.valid_len = 0;
    }

    /// Returns the number of currently populated sequence positions in the cache.
    #[must_use]
    pub const fn valid_len(&self) -> usize {
        self.valid_len
    }

    /// Returns the maximum sequence capacity of the cache.
    #[must_use]
    pub const fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Ensures the cache buffers can hold at least `needed_len` tokens (up to `max_seq`).
    fn ensure_capacity(&mut self, needed_len: usize) -> Result<()> {
        if needed_len > self.max_seq {
            return Err(IndexTtsError::validation(
                "kv_cache",
                format!(
                    "sequence length {needed_len} exceeds KV cache capacity {}",
                    self.max_seq
                ),
            ));
        }
        if needed_len <= self.cur_cap {
            return Ok(());
        }
        let target_cap = needed_len.next_multiple_of(KV_ALLOC_STEP).min(self.max_seq);
        let new_bytes = target_cap * GPT_DIM * 4;
        let copy_bytes = self.valid_len * GPT_DIM * 4;
        for layer_idx in 0..GPT_NUM_LAYERS {
            let mut new_k = self.rt.ctx.alloc_buffer(new_bytes).map_err(metal_err)?;
            let mut new_v = self.rt.ctx.alloc_buffer(new_bytes).map_err(metal_err)?;
            if copy_bytes > 0 {
                if let Some(old_k) = self.keys.get(layer_idx) {
                    new_k
                        .copy_from(0, old_k, 0, copy_bytes)
                        .map_err(metal_err)?;
                }
                if let Some(old_v) = self.values.get(layer_idx) {
                    new_v
                        .copy_from(0, old_v, 0, copy_bytes)
                        .map_err(metal_err)?;
                }
            }
            if let Some(slot) = self.keys.get_mut(layer_idx) {
                *slot = new_k;
            }
            if let Some(slot) = self.values.get_mut(layer_idx) {
                *slot = new_v;
            }
        }
        self.cur_cap = target_cap;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Gpt2Block {
    ln1_weight: Arc<MetalBuffer>,
    ln1_bias: Arc<MetalBuffer>,
    c_attn: WeightLinear,
    c_proj: WeightLinear,
    ln2_weight: Arc<MetalBuffer>,
    ln2_bias: Arc<MetalBuffer>,
    c_fc: WeightLinear,
    mlp_c_proj: WeightLinear,
}

impl Gpt2Block {
    fn from_weights(weights: &FilteredWeights, layer_idx: usize, rt: &CoreMetal) -> Result<Self> {
        let prefix = format!("gpt.h.{layer_idx}");
        Ok(Self {
            ln1_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.ln_1.weight"),
                &[GPT_DIM],
                rt,
            )?,
            ln1_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.ln_1.bias"),
                &[GPT_DIM],
                rt,
            )?,
            c_attn: weights.weight_linear(
                &format!("{prefix}.attn.c_attn"),
                GPT_DIM * 3,
                GPT_DIM,
                true,
                rt,
            )?,
            c_proj: weights.weight_linear(
                &format!("{prefix}.attn.c_proj"),
                GPT_DIM,
                GPT_DIM,
                true,
                rt,
            )?,
            ln2_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.ln_2.weight"),
                &[GPT_DIM],
                rt,
            )?,
            ln2_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.ln_2.bias"),
                &[GPT_DIM],
                rt,
            )?,
            c_fc: weights.weight_linear(
                &format!("{prefix}.mlp.c_fc"),
                GPT_INNER_DIM,
                GPT_DIM,
                true,
                rt,
            )?,
            mlp_c_proj: weights.weight_linear(
                &format!("{prefix}.mlp.c_proj"),
                GPT_DIM,
                GPT_INNER_DIM,
                true,
                rt,
            )?,
        })
    }

    /// Encodes one GPT-2 block into `batch` (`seq_len` new tokens at `pos_offset`, attending over
    /// `0..pos_offset + seq_len` in `k_cache`/`v_cache`), optionally capturing causal softmax
    /// attention weights for any requested `(head, query_start, out_buf)` alignment taps!
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        v_cache: BufferSlice<'_>,
        seq_len: usize,
        pos_offset: usize,
        attn_taps: &[(usize, usize, BufferSlice<'_>)],
    ) -> Result<()> {
        let mark = arena.mark();
        let total_kv = pos_offset + seq_len;

        let n1 = arena.alloc_f32(seq_len * GPT_DIM)?;
        let qkv = arena.alloc_f32(seq_len * GPT_DIM * 3)?;
        let attn_out = arena.alloc_f32(seq_len * GPT_DIM)?;
        let hidden = arena.alloc_f32(seq_len * GPT_DIM)?;

        rt.ops.layernorm_f32(
            batch,
            x,
            Some(self.ln1_weight.as_slice()),
            Some(self.ln1_bias.as_slice()),
            n1,
            seq_len,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.c_attn.encode(rt, batch, n1, qkv, seq_len);

        let (q_slice, k_slice, v_slice) = if seq_len == 1 {
            // Fast path: for M=1, qkv[0..1280], [1280..2560], [2560..3840] are already contiguous!
            (
                qkv.subslice(0, GPT_DIM * 4).map_err(metal_err)?,
                qkv.subslice(GPT_DIM * 4, GPT_DIM * 4).map_err(metal_err)?,
                qkv.subslice(GPT_DIM * 2 * 4, GPT_DIM * 4)
                    .map_err(metal_err)?,
            )
        } else {
            let q = arena.alloc_f32(seq_len * GPT_DIM)?;
            let k = arena.alloc_f32(seq_len * GPT_DIM)?;
            let v = arena.alloc_f32(seq_len * GPT_DIM)?;
            rt.ops
                .slice_last_dim_f32(batch, qkv, q, seq_len, GPT_DIM * 3, 0, GPT_DIM);
            rt.ops
                .slice_last_dim_f32(batch, qkv, k, seq_len, GPT_DIM * 3, GPT_DIM, GPT_DIM);
            rt.ops
                .slice_last_dim_f32(batch, qkv, v, seq_len, GPT_DIM * 3, GPT_DIM * 2, GPT_DIM);
            (q, k, v)
        };

        rt.ops.kv_cache_write_f32(
            batch, k_slice, v_slice, k_cache, v_cache, seq_len, GPT_DIM, pos_offset,
        );

        for &(target_head, query_start, tap_out) in attn_taps {
            let l_q = seq_len.saturating_sub(query_start);
            if l_q > 0 {
                let q_sub = q_slice
                    .subslice(query_start * GPT_DIM * 4, l_q * GPT_DIM * 4)
                    .map_err(metal_err)?;
                rt.ops.gpt_head_attn_weights_f32(
                    batch,
                    q_sub,
                    k_cache,
                    tap_out,
                    l_q,
                    total_kv,
                    pos_offset + query_start,
                    GPT_NUM_HEADS,
                    GPT_HEAD_DIM,
                    target_head,
                    ATTN_SCALE,
                );
            }
        }

        rt.ops.sdpa_causal_kv_f32(
            batch,
            q_slice,
            k_cache,
            v_cache,
            attn_out,
            seq_len,
            total_kv,
            pos_offset,
            GPT_NUM_HEADS,
            GPT_NUM_HEADS,
            GPT_HEAD_DIM,
            ATTN_SCALE,
        );

        self.c_proj.encode(rt, batch, attn_out, n1, seq_len);
        rt.ops
            .binary_f32(batch, x, n1, hidden, seq_len * GPT_DIM, BinaryOp::Add, 1.0);

        // Pre-LN + GELU-approx MLP + residual
        let fc = arena.alloc_f32(seq_len * GPT_INNER_DIM)?;
        rt.ops.layernorm_f32(
            batch,
            hidden,
            Some(self.ln2_weight.as_slice()),
            Some(self.ln2_bias.as_slice()),
            n1,
            seq_len,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.c_fc.encode(rt, batch, n1, fc, seq_len);
        rt.ops
            .unary_act_f32(batch, fc, fc, seq_len * GPT_INNER_DIM, UnaryAct::GeluApprox);
        self.mlp_c_proj.encode(rt, batch, fc, n1, seq_len);
        rt.ops.binary_f32(
            batch,
            hidden,
            n1,
            dst,
            seq_len * GPT_DIM,
            BinaryOp::Add,
            1.0,
        );

        arena.restore(mark);
        Ok(())
    }
}

/// Output of [`Gpt::teacher_forced`].
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct TeacherForced {
    /// Row-major `[codes, text tokens + 2]` attention averaged over [`ALIGNMENT_HEADS`] (empty
    /// when not requested).
    pub attention: Vec<f32>,
    /// Log-probability of every code given the text and the codes before it.
    pub log_probs: Vec<f32>,
}

/// Stage 1 Int8-quantized GPT-2 `UnifiedVoice` autoregressive decoder (`gpt_int8.safetensors`)
/// running on native Apple Metal.
#[derive(Debug, Clone)]
pub struct Gpt {
    rt: Arc<CoreMetal>,
    text_embedding: Arc<MetalBuffer>,
    lang_embedding: Arc<MetalBuffer>,
    mel_embedding: Arc<MetalBuffer>,
    mel_pos_embedding: Arc<MetalBuffer>,
    text_pos_embedding: Arc<MetalBuffer>,
    blocks: Vec<Gpt2Block>,
    ln_f_weight: Arc<MetalBuffer>,
    ln_f_bias: Arc<MetalBuffer>,
    final_norm_weight: Arc<MetalBuffer>,
    final_norm_bias: Arc<MetalBuffer>,
    mel_head: WeightLinear,
}

impl Gpt {
    /// Constructs a [`Gpt`] decoder from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required parameter tensor is missing or has
    /// an unexpected shape.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let text_embedding = weights.tensor_metal_shaped(
            "text_embedding.weight",
            &[GPT_TEXT_VOCAB, GPT_DIM],
            &rt,
        )?;
        let lang_embedding = weights.tensor_metal_shaped(
            "lang_embedding.weight",
            &[GPT_LANG_VOCAB, GPT_DIM],
            &rt,
        )?;
        let mel_embedding =
            weights.tensor_metal_shaped("mel_embedding.weight", &[GPT_MEL_VOCAB, GPT_DIM], &rt)?;
        let mel_pos_embedding = weights.tensor_metal_shaped(
            "mel_pos_embedding.emb.weight",
            &[GPT_MEL_POS_LEN, GPT_DIM],
            &rt,
        )?;
        let text_pos_embedding = weights.tensor_metal_shaped(
            "text_pos_embedding.emb.weight",
            &[GPT_TEXT_POS_LEN, GPT_DIM],
            &rt,
        )?;

        let mut blocks = Vec::with_capacity(GPT_NUM_LAYERS);
        for i in 0..GPT_NUM_LAYERS {
            blocks.push(Gpt2Block::from_weights(weights, i, &rt)?);
        }

        let ln_f_weight = weights.tensor_metal_shaped("gpt.ln_f.weight", &[GPT_DIM], &rt)?;
        let ln_f_bias = weights.tensor_metal_shaped("gpt.ln_f.bias", &[GPT_DIM], &rt)?;
        let final_norm_weight =
            weights.tensor_metal_shaped("final_norm.weight", &[GPT_DIM], &rt)?;
        let final_norm_bias = weights.tensor_metal_shaped("final_norm.bias", &[GPT_DIM], &rt)?;
        let mel_head = weights.weight_linear("mel_head", GPT_MEL_VOCAB, GPT_DIM, true, &rt)?;

        Ok(Self {
            rt,
            text_embedding,
            lang_embedding,
            mel_embedding,
            mel_pos_embedding,
            text_pos_embedding,
            blocks,
            ln_f_weight,
            ln_f_bias,
            final_norm_weight,
            final_norm_bias,
            mel_head,
        })
    }

    /// Loads [`Gpt`] weights from `gpt_int8.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::GptInt8, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of GPT-2 layers (`24`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Assembles `[conds(3), <BOS>, text_tokens..., <EOS>, <START_MEL>, mel_codes...]` directly
    /// into a contiguous `[seq_len, 1280]` Metal buffer using zero-copy unified-memory table
    /// reads (takes < 50 µs, zero GPU gather overhead).
    #[allow(clippy::cast_sign_loss, clippy::too_many_lines)]
    fn build_sequence_embedding(
        &self,
        text_tokens: &[i32],
        conds: &Tensor,
        lang_id: i32,
        mel_codes: &[i32],
    ) -> Result<(MetalBuffer, usize)> {
        if text_tokens.is_empty() {
            return Err(IndexTtsError::validation(
                "text_tokens",
                "text_tokens must not be empty",
            ));
        }
        let full_text_len = text_tokens.len() + 2;
        if full_text_len > GPT_TEXT_POS_LEN {
            return Err(IndexTtsError::validation(
                "text_tokens",
                format!("text sequence length {full_text_len} exceeds {GPT_TEXT_POS_LEN}"),
            ));
        }
        if conds.shape() != [1, 3, GPT_DIM] {
            return Err(IndexTtsError::validation(
                "conds",
                format!("expected shape [1, 3, 1280], got {:?}", conds.shape()),
            ));
        }
        if !(0..i32::try_from(GPT_LANG_VOCAB).unwrap_or(107)).contains(&lang_id) {
            return Err(IndexTtsError::validation(
                "lang_id",
                format!("lang_id {lang_id} out of range 0..{GPT_LANG_VOCAB}"),
            ));
        }
        if mel_codes.len() + 3 > GPT_MEL_POS_LEN {
            return Err(IndexTtsError::validation(
                "codes",
                format!(
                    "{} codes exceed the Mel positional capacity",
                    mel_codes.len()
                ),
            ));
        }

        let seq_len = CONDS_PREFIX + full_text_len + 1 + mel_codes.len();
        let mut out = vec![0.0_f32; seq_len * GPT_DIM];

        let conds_slice = conds
            .buffer()
            .as_typed_slice::<f32>(CONDS_PREFIX * GPT_DIM)
            .map_err(metal_err)?;
        let text_tbl = self
            .text_embedding
            .as_typed_slice::<f32>(GPT_TEXT_VOCAB * GPT_DIM)
            .map_err(metal_err)?;
        let lang_tbl = self
            .lang_embedding
            .as_typed_slice::<f32>(GPT_LANG_VOCAB * GPT_DIM)
            .map_err(metal_err)?;
        let text_pos_tbl = self
            .text_pos_embedding
            .as_typed_slice::<f32>(GPT_TEXT_POS_LEN * GPT_DIM)
            .map_err(metal_err)?;
        let mel_tbl = self
            .mel_embedding
            .as_typed_slice::<f32>(GPT_MEL_VOCAB * GPT_DIM)
            .map_err(metal_err)?;
        let mel_pos_tbl = self
            .mel_pos_embedding
            .as_typed_slice::<f32>(GPT_MEL_POS_LEN * GPT_DIM)
            .map_err(metal_err)?;

        // 1. conds (3 frames)
        if let Some(dst) = out.get_mut(..CONDS_PREFIX * GPT_DIM) {
            dst.copy_from_slice(conds_slice);
        }

        // 2. [<BOS>, text_tokens..., <EOS>] + lang_emb + text_pos_emb[0..full_text_len]
        let lang_row = lang_tbl
            .get((lang_id as usize) * GPT_DIM..(lang_id as usize + 1) * GPT_DIM)
            .unwrap_or_default();
        for pos in 0..full_text_len {
            let tok = if pos == 0 {
                START_TEXT_TOKEN
            } else if pos + 1 == full_text_len {
                STOP_TEXT_TOKEN
            } else {
                text_tokens.get(pos - 1).copied().unwrap_or(0)
            };
            let tid = usize::try_from(tok)
                .ok()
                .filter(|&i| i < GPT_TEXT_VOCAB)
                .ok_or_else(|| {
                    IndexTtsError::validation(
                        "text_tokens",
                        format!("text token {tok} out of range 0..{GPT_TEXT_VOCAB}"),
                    )
                })?;
            let t_row = text_tbl
                .get(tid * GPT_DIM..(tid + 1) * GPT_DIM)
                .unwrap_or_default();
            let p_row = text_pos_tbl
                .get(pos * GPT_DIM..(pos + 1) * GPT_DIM)
                .unwrap_or_default();
            let dst_off = (CONDS_PREFIX + pos) * GPT_DIM;
            if let Some(dst) = out.get_mut(dst_off..dst_off + GPT_DIM) {
                for (((d, &te), &le), &pe) in dst.iter_mut().zip(t_row).zip(lang_row).zip(p_row) {
                    *d = te + le + pe;
                }
            }
        }

        // 3. <START_MEL> + mel_pos_emb[0]
        let start_mel_idx = START_MEL_TOKEN as usize;
        let sm_row = mel_tbl
            .get(start_mel_idx * GPT_DIM..(start_mel_idx + 1) * GPT_DIM)
            .unwrap_or_default();
        let mp0_row = mel_pos_tbl.get(..GPT_DIM).unwrap_or_default();
        let start_mel_off = (CONDS_PREFIX + full_text_len) * GPT_DIM;
        if let Some(dst) = out.get_mut(start_mel_off..start_mel_off + GPT_DIM) {
            for ((d, &me), &pe) in dst.iter_mut().zip(sm_row).zip(mp0_row) {
                *d = me + pe;
            }
        }

        // 4. mel_codes at mel_pos[2..2 + mel_codes.len()]
        for (i, &code) in mel_codes.iter().enumerate() {
            let cid = usize::try_from(code)
                .ok()
                .filter(|&c| c < GPT_MEL_VOCAB)
                .ok_or_else(|| {
                    IndexTtsError::validation(
                        "codes",
                        format!("mel code {code} out of range 0..{GPT_MEL_VOCAB}"),
                    )
                })?;
            let m_row = mel_tbl
                .get(cid * GPT_DIM..(cid + 1) * GPT_DIM)
                .unwrap_or_default();
            let p_row = mel_pos_tbl
                .get((i + 2) * GPT_DIM..(i + 3) * GPT_DIM)
                .unwrap_or_default();
            let dst_off = (CONDS_PREFIX + full_text_len + 1 + i) * GPT_DIM;
            if let Some(dst) = out.get_mut(dst_off..dst_off + GPT_DIM) {
                for ((d, &me), &pe) in dst.iter_mut().zip(m_row).zip(p_row) {
                    *d = me + pe;
                }
            }
        }

        let buf = self.rt.ctx.buffer_from_slice(&out).map_err(metal_err)?;
        Ok((buf, seq_len))
    }

    /// Prefills the KV cache with `[conds (3), <BOS>, text_tokens..., <EOS>, <START_MEL>]` and
    /// returns the `[8194]` next-token logits as a CPU `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `text_tokens` is empty or exceeds positional
    /// limits, or [`IndexTtsError::Mlx`] if GPU execution fails.
    pub fn prefill(
        &self,
        text_tokens: &[i32],
        conds: &Tensor,
        lang_id: i32,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        self.prefill_after(text_tokens, conds, lang_id, &[], cache)
    }

    /// Like [`Self::prefill`], but continues after `prior_codes`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] for empty or oversized inputs, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    pub fn prefill_after(
        &self,
        text_tokens: &[i32],
        conds: &Tensor,
        lang_id: i32,
        prior_codes: &[i32],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let (emb_buf, seq_len) =
            self.build_sequence_embedding(text_tokens, conds, lang_id, prior_codes)?;
        cache.reset();
        cache.ensure_capacity(seq_len)?;

        // Scratch for prefill: h_a, h_b + block temps (n1, qkv, q, k, v, attn, hidden, fc)
        let arena_bytes = (seq_len * (GPT_DIM * 12 + GPT_INNER_DIM) * 4).saturating_add(64 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;
        let h_a = arena.alloc_f32(seq_len * GPT_DIM)?;
        let h_b = arena.alloc_f32(seq_len * GPT_DIM)?;
        let last_ln = arena.alloc_f32(GPT_DIM)?;
        let last_final = arena.alloc_f32(GPT_DIM)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.rt
            .ops
            .copy_f32(&batch, emb_buf.as_slice(), h_a, seq_len * GPT_DIM);

        let mut cur_is_a = true;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            let k_cache = cache
                .keys
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache key layer out of bounds"))?
                .as_slice();
            let v_cache = cache
                .values
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache value layer out of bounds"))?
                .as_slice();
            block.encode(
                &self.rt,
                &batch,
                &arena,
                src,
                dst,
                k_cache,
                v_cache,
                seq_len,
                0,
                &[],
            )?;
            cur_is_a = !cur_is_a;
        }
        let final_h = if cur_is_a { h_a } else { h_b };
        let last_row = final_h
            .subslice((seq_len - 1) * GPT_DIM * 4, GPT_DIM * 4)
            .map_err(metal_err)?;

        self.rt.ops.layernorm_f32(
            &batch,
            last_row,
            Some(self.ln_f_weight.as_slice()),
            Some(self.ln_f_bias.as_slice()),
            last_ln,
            1,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.rt.ops.layernorm_f32(
            &batch,
            last_ln,
            Some(self.final_norm_weight.as_slice()),
            Some(self.final_norm_bias.as_slice()),
            last_final,
            1,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.mel_head
            .encode(&self.rt, &batch, last_final, cache.logits_buf.as_slice(), 1);
        batch.commit_and_wait().map_err(metal_err)?;

        cache.valid_len = seq_len;
        cache
            .logits_buf
            .read_vec(0, GPT_MEL_VOCAB)
            .map_err(metal_err)
    }

    /// Executes a single autoregressive decode step for `mel_token_id` at positional index
    /// `pos_idx` (`step + 2`), encoding all 24 GPT-2 layers + head into ONE `CommandBatch` with
    /// zero runtime GPU buffer allocations!
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `mel_token_id` or `pos_idx` is out of bounds, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    #[allow(clippy::cast_sign_loss)]
    pub fn step(&self, cache: &mut KvCache, mel_token_id: i32, pos_idx: i32) -> Result<Vec<f32>> {
        let vocab_i32 = i32::try_from(GPT_MEL_VOCAB).unwrap_or(8_194);
        let pos_len_i32 = i32::try_from(GPT_MEL_POS_LEN).unwrap_or(1_818);
        if !(0..vocab_i32).contains(&mel_token_id) {
            return Err(IndexTtsError::validation(
                "mel_token_id",
                format!("mel_token_id {mel_token_id} out of range 0..{GPT_MEL_VOCAB}"),
            ));
        }
        if !(0..pos_len_i32).contains(&pos_idx) {
            return Err(IndexTtsError::validation(
                "pos_idx",
                format!("pos_idx {pos_idx} out of range 0..{GPT_MEL_POS_LEN}"),
            ));
        }

        let pos_offset = cache.valid_len;
        let new_valid_len = pos_offset + 1;
        cache.ensure_capacity(new_valid_len)?;

        // Build 1-token embedding [1, 1280] directly from unified-memory tables
        let mel_tbl = self
            .mel_embedding
            .as_typed_slice::<f32>(GPT_MEL_VOCAB * GPT_DIM)
            .map_err(metal_err)?;
        let pos_tbl = self
            .mel_pos_embedding
            .as_typed_slice::<f32>(GPT_MEL_POS_LEN * GPT_DIM)
            .map_err(metal_err)?;
        let m_off = (mel_token_id as usize) * GPT_DIM;
        let p_off = (pos_idx as usize) * GPT_DIM;
        let mut emb = [0.0_f32; GPT_DIM];
        if let (Some(mr), Some(pr)) = (
            mel_tbl.get(m_off..m_off + GPT_DIM),
            pos_tbl.get(p_off..p_off + GPT_DIM),
        ) {
            for ((slot, &m), &p) in emb.iter_mut().zip(mr).zip(pr) {
                *slot = m + p;
            }
        }
        cache.step_in.write_slice(0, &emb).map_err(metal_err)?;

        cache.step_arena.reset();
        let h_a = cache.step_arena.alloc_f32(GPT_DIM)?;
        let h_b = cache.step_arena.alloc_f32(GPT_DIM)?;

        let batch = self.rt.ctx.begin_unretained_batch().map_err(metal_err)?;
        self.rt
            .ops
            .copy_f32(&batch, cache.step_in.as_slice(), h_a, GPT_DIM);

        let mut cur_is_a = true;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            let k_cache = cache
                .keys
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache key layer out of bounds"))?
                .as_slice();
            let v_cache = cache
                .values
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache value layer out of bounds"))?
                .as_slice();
            block.encode(
                &self.rt,
                &batch,
                &cache.step_arena,
                src,
                dst,
                k_cache,
                v_cache,
                1,
                pos_offset,
                &[],
            )?;
            cur_is_a = !cur_is_a;
        }
        let (final_src, final_tmp) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };

        self.rt.ops.layernorm_f32(
            &batch,
            final_src,
            Some(self.ln_f_weight.as_slice()),
            Some(self.ln_f_bias.as_slice()),
            final_tmp,
            1,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.rt.ops.layernorm_f32(
            &batch,
            final_tmp,
            Some(self.final_norm_weight.as_slice()),
            Some(self.final_norm_bias.as_slice()),
            final_src,
            1,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.mel_head
            .encode(&self.rt, &batch, final_src, cache.logits_buf.as_slice(), 1);
        batch.commit_and_wait().map_err(metal_err)?;

        cache.valid_len = new_valid_len;
        cache
            .logits_buf
            .read_vec(0, GPT_MEL_VOCAB)
            .map_err(metal_err)
    }

    /// Replays a recording's `codes` with teacher forcing through the full decoder, returning
    /// both the [`ALIGNMENT_HEADS`] text attention and every code's log-probability.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] for empty or oversized inputs, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    pub fn teacher_forced(
        &self,
        text_tokens: &[i32],
        conds: &Tensor,
        lang_id: i32,
        codes: &[i32],
        cache: &mut KvCache,
    ) -> Result<TeacherForced> {
        self.replay(text_tokens, conds, lang_id, codes, cache, true)
    }

    /// Teacher-forced log-probability of every code under `text_tokens` without reading attention.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] for empty or oversized inputs, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    pub fn code_log_probs(
        &self,
        text_tokens: &[i32],
        conds: &Tensor,
        lang_id: i32,
        codes: &[i32],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        Ok(self
            .replay(text_tokens, conds, lang_id, codes, cache, false)?
            .log_probs)
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    fn replay(
        &self,
        text_tokens: &[i32],
        conds: &Tensor,
        lang_id: i32,
        codes: &[i32],
        cache: &mut KvCache,
        attention: bool,
    ) -> Result<TeacherForced> {
        let Some((_, fed)) = codes.split_last() else {
            return Err(IndexTtsError::validation(
                "codes",
                "codes must not be empty",
            ));
        };
        let (emb_buf, seq_len) = self.build_sequence_embedding(text_tokens, conds, lang_id, fed)?;
        let text_lo = CONDS_PREFIX;
        let text_len = text_tokens.len() + 2;
        let text_hi = text_lo + text_len;
        let n_codes = codes.len();

        cache.reset();
        cache.ensure_capacity(seq_len)?;

        let tap_bufs: Vec<MetalBuffer> = if attention {
            let mut v = Vec::with_capacity(ALIGNMENT_HEADS.len());
            for _ in ALIGNMENT_HEADS {
                v.push(
                    self.rt
                        .ctx
                        .alloc_buffer(n_codes * seq_len * 4)
                        .map_err(metal_err)?,
                );
            }
            v
        } else {
            Vec::new()
        };

        let logits_buf = self
            .rt
            .ctx
            .alloc_buffer(n_codes * GPT_MEL_VOCAB * 4)
            .map_err(metal_err)?;
        let arena_bytes = (seq_len * (GPT_DIM * 12 + GPT_INNER_DIM) * 4).saturating_add(64 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;
        let h_a = arena.alloc_f32(seq_len * GPT_DIM)?;
        let h_b = arena.alloc_f32(seq_len * GPT_DIM)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.rt
            .ops
            .copy_f32(&batch, emb_buf.as_slice(), h_a, seq_len * GPT_DIM);

        let mut cur_is_a = true;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            let k_cache = cache
                .keys
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache key layer out of bounds"))?
                .as_slice();
            let v_cache = cache
                .values
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache value layer out of bounds"))?
                .as_slice();

            let mut taps = Vec::new();
            if attention {
                for (tap_i, &(layer, head)) in ALIGNMENT_HEADS.iter().enumerate() {
                    if layer == layer_idx
                        && let Some(tb) = tap_bufs.get(tap_i)
                    {
                        taps.push((head, text_hi, tb.as_slice()));
                    }
                }
            }

            block.encode(
                &self.rt, &batch, &arena, src, dst, k_cache, v_cache, seq_len, 0, &taps,
            )?;
            cur_is_a = !cur_is_a;
        }
        let (final_src, final_dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };

        // Apply ln_f + final_norm + mel_head ONLY to query rows `text_hi..seq_len` (`n_codes` rows)
        let q_rows = final_src
            .subslice(text_hi * GPT_DIM * 4, n_codes * GPT_DIM * 4)
            .map_err(metal_err)?;
        let q_ln = final_dst
            .subslice(0, n_codes * GPT_DIM * 4)
            .map_err(metal_err)?;
        let q_final = arena.alloc_f32(n_codes * GPT_DIM)?;

        self.rt.ops.layernorm_f32(
            &batch,
            q_rows,
            Some(self.ln_f_weight.as_slice()),
            Some(self.ln_f_bias.as_slice()),
            q_ln,
            n_codes,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.rt.ops.layernorm_f32(
            &batch,
            q_ln,
            Some(self.final_norm_weight.as_slice()),
            Some(self.final_norm_bias.as_slice()),
            q_final,
            n_codes,
            GPT_DIM,
            GPT_NORM_EPS,
        );
        self.mel_head
            .encode(&self.rt, &batch, q_final, logits_buf.as_slice(), n_codes);
        batch.commit_and_wait().map_err(metal_err)?;
        cache.reset();

        // Exact log-softmax gather on CPU in f64 (reads directly from unified memory)
        let logits_slice = logits_buf
            .as_typed_slice::<f32>(n_codes * GPT_MEL_VOCAB)
            .map_err(metal_err)?;
        let mut log_probs = Vec::with_capacity(n_codes);
        for (i, &code) in codes.iter().enumerate() {
            let row = logits_slice
                .get(i * GPT_MEL_VOCAB..(i + 1) * GPT_MEL_VOCAB)
                .unwrap_or_default();
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = row.iter().map(|&v| f64::from(v - max_v).exp()).sum();
            let lse = f64::from(max_v) + sum_exp.ln();
            let target = row.get(code as usize).copied().unwrap_or(f32::NEG_INFINITY);
            #[allow(clippy::cast_possible_truncation)]
            log_probs.push((f64::from(target) - lse) as f32);
        }

        let attention_out = if tap_bufs.is_empty() {
            Vec::new()
        } else {
            average_alignment_taps(&tap_bufs, n_codes, seq_len, text_lo, text_len)?
        };

        Ok(TeacherForced {
            attention: attention_out,
            log_probs,
        })
    }

    /// Replays generated `codes` (after `prior_codes`) with teacher forcing through only the
    /// first [`ALIGNMENT_LAYERS`] layers and returns text attention averaged over
    /// [`ALIGNMENT_HEADS`]: row-major `[codes.len(), text_tokens.len() + 2]`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] for empty or oversized inputs, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    pub fn alignment_attention(
        &self,
        text_tokens: &[i32],
        conds: &Tensor,
        lang_id: i32,
        prior_codes: &[i32],
        codes: &[i32],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let Some((_, new_fed)) = codes.split_last() else {
            return Err(IndexTtsError::validation(
                "codes",
                "codes must not be empty",
            ));
        };
        let fed: Vec<i32> = prior_codes.iter().chain(new_fed).copied().collect();
        let (emb_buf, seq_len) =
            self.build_sequence_embedding(text_tokens, conds, lang_id, &fed)?;
        let text_lo = CONDS_PREFIX;
        let text_len = text_tokens.len() + 2;
        let text_hi = text_lo + text_len;
        let query_start = text_hi + prior_codes.len();
        let n_codes = codes.len();

        cache.reset();
        cache.ensure_capacity(seq_len)?;

        let mut tap_bufs = Vec::with_capacity(ALIGNMENT_HEADS.len());
        for _ in ALIGNMENT_HEADS {
            tap_bufs.push(
                self.rt
                    .ctx
                    .alloc_buffer(n_codes * seq_len * 4)
                    .map_err(metal_err)?,
            );
        }

        let arena_bytes = (seq_len * (GPT_DIM * 12 + GPT_INNER_DIM) * 4).saturating_add(64 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;
        let h_a = arena.alloc_f32(seq_len * GPT_DIM)?;
        let h_b = arena.alloc_f32(seq_len * GPT_DIM)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.rt
            .ops
            .copy_f32(&batch, emb_buf.as_slice(), h_a, seq_len * GPT_DIM);

        let mut cur_is_a = true;
        for (layer_idx, block) in self.blocks.iter().take(ALIGNMENT_LAYERS).enumerate() {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            let k_cache = cache
                .keys
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache key layer out of bounds"))?
                .as_slice();
            let v_cache = cache
                .values
                .get(layer_idx)
                .ok_or_else(|| IndexTtsError::mlx("KV cache value layer out of bounds"))?
                .as_slice();

            let mut taps = Vec::new();
            for (tap_i, &(layer, head)) in ALIGNMENT_HEADS.iter().enumerate() {
                if layer == layer_idx
                    && let Some(tb) = tap_bufs.get(tap_i)
                {
                    taps.push((head, query_start, tb.as_slice()));
                }
            }

            block.encode(
                &self.rt, &batch, &arena, src, dst, k_cache, v_cache, seq_len, 0, &taps,
            )?;
            cur_is_a = !cur_is_a;
        }
        batch.commit_and_wait().map_err(metal_err)?;
        cache.reset();

        average_alignment_taps(&tap_bufs, n_codes, seq_len, text_lo, text_len)
    }
}

#[allow(clippy::cast_precision_loss)]
fn average_alignment_taps(
    tap_bufs: &[MetalBuffer],
    n_codes: usize,
    seq_len: usize,
    text_lo: usize,
    text_len: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f32; n_codes * text_len];
    let inv = 1.0_f32 / (tap_bufs.len() as f32);
    for buf in tap_bufs {
        let raw = buf
            .as_typed_slice::<f32>(n_codes * seq_len)
            .map_err(metal_err)?;
        for r in 0..n_codes {
            let src_row = raw
                .get(r * seq_len + text_lo..r * seq_len + text_lo + text_len)
                .unwrap_or_default();
            if let Some(dst_row) = out.get_mut(r * text_len..(r + 1) * text_len) {
                for (d, &s) in dst_row.iter_mut().zip(src_row) {
                    *d += s * inv;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::{cmp::Ordering, fs, path::PathBuf};

    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::{DEFAULT_MODEL_REPO, Language},
        dsp::cosine_similarity_and_max_diff,
        models::resolve_model_dir,
    };

    #[test]
    fn test_should_match_python_reference_cp10_gpt_prefill_logits() {
        let Ok(model_dir) = resolve_model_dir(None, DEFAULT_MODEL_REPO) else {
            return;
        };
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_ref.safetensors");
        #[allow(clippy::disallowed_methods)]
        let Ok(bytes) = fs::read(&fixture_path) else {
            return;
        };
        let Ok(st) = SafeTensors::deserialize(&bytes) else {
            return;
        };

        let gpt_res = Gpt::load_from_path(model_dir.join("gpt_int8.safetensors"));
        assert!(gpt_res.is_ok());
        let Ok(gpt) = gpt_res else {
            return;
        };

        let token_ids_0 = extract_i32(&st, "token_ids_0");
        let Ok(conds) = extract_tensor(&st, "conds") else {
            return;
        };
        let (_, expected_logits) = extract_f32(&st, "prefill_logits");

        let Ok(mut cache) = KvCache::new(DEFAULT_KV_MAX_SEQ) else {
            return;
        };
        let logits_res = gpt.prefill(&token_ids_0, &conds, Language::Zh.token_id(), &mut cache);
        assert!(logits_res.is_ok());
        let Ok(rust_logits) = logits_res else {
            return;
        };

        assert_eq!(rust_logits.len(), expected_logits.len());
        let (cos, _max_diff) = cosine_similarity_and_max_diff(&rust_logits, &expected_logits);
        assert!(
            cos >= 0.999_9,
            "CP-10 prefill_logits cosine similarity {cos} < 0.9999"
        );

        let rust_top10 = top_k_indices(&rust_logits, 10);
        let ref_top10 = top_k_indices(&expected_logits, 10);
        assert_eq!(
            rust_top10, ref_top10,
            "CP-10 prefill_logits Top-10 token IDs mismatch"
        );
    }

    fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
        let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        pairs.into_iter().take(k).map(|(idx, _)| idx).collect()
    }

    fn extract_f32(st: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<f32>) {
        let Ok(view) = st.tensor(name) else {
            return (Vec::new(), Vec::new());
        };
        let mut out = Vec::with_capacity(view.data().len() / 4);
        for &b in view.data().as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(b));
        }
        (view.shape().to_vec(), out)
    }

    fn extract_i32(st: &SafeTensors<'_>, name: &str) -> Vec<i32> {
        let Ok(view) = st.tensor(name) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(view.data().len() / 4);
        for &b in view.data().as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(b));
        }
        out
    }

    fn extract_tensor(st: &SafeTensors<'_>, name: &str) -> Result<Tensor> {
        let (shape, data) = extract_f32(st, name);
        let rt = CoreMetal::shared()?;
        Tensor::from_f32_slice(&rt, &data, &shape)
    }
}
