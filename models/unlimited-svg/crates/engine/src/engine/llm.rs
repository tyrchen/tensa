//! 12-layer DeepseekV2 Sparse MoE Decoder (standard MHA, `use_mla=false`) on Native Apple Metal 4
//! (`clade:DES-401`).
//!
//! Architecture constants for `baidu/Unlimited-SVG`:
//! - `num_hidden_layers = 12` (Layer 0 Dense SwiGLU, Layers 1..12 64-expert Top-6 Softmax MoE + 2
//!   shared)
//! - `hidden_size = 1280`, `num_attention_heads = 10`, `head_dim = 128`, `rope_theta = 10000.0`
//! - `vocab_size = 129280`, `bos_token_id = 0`, `eos_token_id = 1`

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use tensa_core::PendingWork;
use tensa_ops::{DecodeStepGraph, DecodeStepGraphStats, PendingDecodeStep, decode_graph_key};

use crate::{
    core::Precision,
    engine::error::{EngineError, Result},
    metal_runtime::{
        ArenaSlot, CommandBatch, CommandList, DeviceBuffer, DeviceContext, MetalBuffer,
        MetalContext, SafetensorsReader, ScratchArena, StorageMode, WeightMatrix, ops,
    },
};

static NEXT_KV_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// In-flight single-token GPU decode submitted via [`DeepseekDecoder::submit_decode_step_async`].
///
/// Allows callers to overlap step-`t` host detokenization and streaming callbacks with step-`t+1`
/// GPU execution, backed by either an eager batch or an asynchronous zero-update CUDA Graph
/// replay.
#[derive(Debug)]
pub struct PendingSvgDecode {
    pending: PendingDecodeStep<DeviceContext, <CommandBatch as CommandList>::Pending>,
    next_kv_len: usize,
}

/// Number of transformer decoder layers.
pub const LLM_LAYERS: usize = 12;
/// Hidden dimension.
pub const LLM_DIM: usize = 1280;
/// Number of attention heads (MHA, `num_kv_heads == num_heads`).
pub const LLM_HEADS: usize = 10;
/// Per-head dimension (`1280 / 10 = 128`).
pub const LLM_HEAD_DIM: usize = 128;
/// Layer 0 dense FFN intermediate size.
pub const LLM_DENSE_INTER: usize = 6848;
/// Routed MoE expert intermediate size.
pub const LLM_MOE_INTER: usize = 896;
/// Fused 2-shared-expert intermediate size (`2 * 896 = 1792`).
pub const LLM_SHARED_INTER: usize = 1792;
/// Number of routed experts per MoE layer.
pub const LLM_NUM_EXPERTS: usize = 64;
/// Active experts per token.
pub const LLM_TOP_K: usize = 6;
/// Vocabulary size.
pub const LLM_VOCAB_SIZE: usize = 129_280;
/// BOS token ID.
pub const BOS_TOKEN_ID: u32 = 0;
/// EOS token ID.
pub const EOS_TOKEN_ID: u32 = 1;
/// Image placeholder token ID (`<image>`).
pub const IMAGE_TOKEN_ID: u32 = 128_815;
/// RMSNorm epsilon.
pub const LLM_RMS_EPS: f32 = 1e-6;
/// RoPE base theta.
pub const LLM_ROPE_THETA: f32 = 10_000.0;
/// Number of Split-KV partitions for long-context Flash-Decoding.
const SPLIT_KV_PARTITIONS: usize = 16;

#[derive(Debug)]
struct DenseMlpWeights {
    gate_up: WeightMatrix, // [2 * 6848, 1280]
    down_w: WeightMatrix,  // [1280, 6848]
}

#[derive(Debug)]
struct MoeMlpWeights {
    router_w: MetalBuffer,
    experts_gate: WeightMatrix,   // [64 * 896, 1280]
    experts_up: WeightMatrix,     // [64 * 896, 1280]
    experts_down: WeightMatrix,   // [64 * 1280, 896]
    shared_gate_up: WeightMatrix, // [2 * 1792, 1280]
    shared_down: WeightMatrix,    // [1280, 1792]
}

#[derive(Debug)]
enum LayerMlp {
    Dense(Box<DenseMlpWeights>),
    Moe(Box<MoeMlpWeights>),
}

#[derive(Debug)]
struct DecoderLayerWeights {
    input_ln: MetalBuffer,
    qkv_proj: WeightMatrix, // [3 * 1280, 1280]
    o_proj: WeightMatrix,   // [1280, 1280]
    post_attn_ln: MetalBuffer,
    mlp: LayerMlp,
}

/// GPU-resident weights for the 12-layer DeepseekV2 MoE decoder.
#[derive(Debug)]
pub struct DeepseekDecoder {
    embed_tokens: MetalBuffer,
    layers: Vec<DecoderLayerWeights>,
    final_norm: MetalBuffer,
    lm_head: WeightMatrix,
    precision: Precision,
}

/// Preallocated static KV cache (`12 layers x [K, V] x [max_seq, 1280] BF16`).
#[derive(Debug)]
pub struct KvCache {
    id: u64,
    k_caches: Vec<MetalBuffer>,
    v_caches: Vec<MetalBuffer>,
    max_seq: usize,
    cur_len: usize,
}

impl KvCache {
    /// Allocates static private GPU KV cache for up to `max_seq` total tokens.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc(ctx: &MetalContext, max_seq: usize) -> Result<Self> {
        let per_layer_bytes = max_seq * LLM_DIM * 2; // bf16
        let mut k_caches = Vec::with_capacity(LLM_LAYERS);
        let mut v_caches = Vec::with_capacity(LLM_LAYERS);
        for _ in 0..LLM_LAYERS {
            k_caches.push(ctx.alloc_buffer(per_layer_bytes, StorageMode::Private)?);
            v_caches.push(ctx.alloc_buffer(per_layer_bytes, StorageMode::Private)?);
        }
        Ok(Self {
            id: NEXT_KV_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            k_caches,
            v_caches,
            max_seq,
            cur_len: 0,
        })
    }

    /// Resets logical sequence position to 0 without deallocating GPU buffers.
    pub const fn reset(&mut self) {
        self.cur_len = 0;
    }

    /// Current cached sequence length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.cur_len
    }

    /// Returns `true` if no tokens are cached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cur_len == 0
    }

    /// Maximum sequence capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.max_seq
    }

    /// Total GPU bytes occupied by the static KV cache.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.k_caches
            .iter()
            .map(MetalBuffer::len_bytes)
            .sum::<usize>()
            + self
                .v_caches
                .iter()
                .map(MetalBuffer::len_bytes)
                .sum::<usize>()
    }
}

/// Static preallocated scratchpad for `S == 1` autoregressive decode (zero runtime allocation).
#[derive(Debug)]
pub struct DecodeScratch {
    arena: ScratchArena,
    hidden: ArenaSlot,
    normed: ArenaSlot,
    qkv: ArenaSlot,
    q: ArenaSlot,
    attn_out: ArenaSlot,
    o_out: ArenaSlot,
    partial_o: ArenaSlot,
    partial_m: ArenaSlot,
    partial_l: ArenaSlot,
    dense_gate_up: ArenaSlot,
    dense_inter: ArenaSlot,
    shared_gate_up: ArenaSlot,
    shared_inter: ArenaSlot,
    shared_out: ArenaSlot,
    topk_idx: ArenaSlot,
    topk_w: ArenaSlot,
    moe_inter: ArenaSlot,
    logits_bf16: ArenaSlot,
    argmax_vals: ArenaSlot,
    argmax_ids: ArenaSlot,
    // Small shared host-visible buffers for 1-token input, device-side pos/kv_len (zero graph
    // param updates), and 4-byte greedy/top-p output (or f32 logits).
    token_in: MetalBuffer,
    pos_dev: MetalBuffer,
    kv_len_dev: MetalBuffer,
    token_out: MetalBuffer,
    logits_f32: MetalBuffer,
    decode_graph: DecodeStepGraph<DeviceContext>,
}

impl DecodeScratch {
    /// Allocates all decode scratch buffers once at engine startup (~2.5 MiB total).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc(ctx: &MetalContext) -> Result<Self> {
        let mut arena = ctx.alloc_arena(4 * 1024 * 1024, StorageMode::Private)?;
        let hidden = arena.reserve(LLM_DIM * 2)?;
        let normed = arena.reserve(LLM_DIM * 2)?;
        let qkv = arena.reserve(3 * LLM_DIM * 2)?;
        let q = arena.reserve(LLM_DIM * 2)?;
        let attn_out = arena.reserve(LLM_DIM * 2)?;
        let o_out = arena.reserve(LLM_DIM * 2)?;
        let partial_o = arena.reserve(LLM_HEADS * SPLIT_KV_PARTITIONS * LLM_HEAD_DIM * 4)?;
        let partial_m = arena.reserve(LLM_HEADS * SPLIT_KV_PARTITIONS * 4)?;
        let partial_l = arena.reserve(LLM_HEADS * SPLIT_KV_PARTITIONS * 4)?;
        let dense_gate_up = arena.reserve(2 * LLM_DENSE_INTER * 2)?;
        let dense_inter = arena.reserve(LLM_DENSE_INTER * 2)?;
        let shared_gate_up = arena.reserve(2 * LLM_SHARED_INTER * 2)?;
        let shared_inter = arena.reserve(LLM_SHARED_INTER * 2)?;
        let shared_out = arena.reserve(LLM_DIM * 2)?;
        let topk_idx = arena.reserve(LLM_TOP_K * 4)?;
        let topk_w = arena.reserve(LLM_TOP_K * 4)?;
        let moe_inter = arena.reserve(LLM_TOP_K * LLM_MOE_INTER * 2)?;
        let logits_bf16 = arena.reserve(LLM_VOCAB_SIZE * 2)?;
        let argmax_vals = arena.reserve(256 * 4)?;
        let argmax_ids = arena.reserve(256 * 4)?;

        let token_in = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let pos_dev = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let kv_len_dev = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let token_out = ctx.alloc_buffer(4, StorageMode::Shared)?;
        let logits_f32 = ctx.alloc_buffer(LLM_VOCAB_SIZE * 4, StorageMode::Shared)?;

        Ok(Self {
            arena,
            hidden,
            normed,
            qkv,
            q,
            attn_out,
            o_out,
            partial_o,
            partial_m,
            partial_l,
            dense_gate_up,
            dense_inter,
            shared_gate_up,
            shared_inter,
            shared_out,
            topk_idx,
            topk_w,
            moe_inter,
            logits_bf16,
            argmax_vals,
            argmax_ids,
            token_in,
            pos_dev,
            kv_len_dev,
            token_out,
            logits_f32,
            decode_graph: DecodeStepGraph::new(Arc::clone(ctx.shared())),
        })
    }

    /// Returns zero-update CUDA Graph capture/replay counters for this decode scratchpad.
    #[must_use]
    pub const fn decode_graph_stats(&self) -> DecodeStepGraphStats {
        self.decode_graph.stats()
    }

    /// Invalidates any captured CUDA decode graph (e.g. before swapping KV caches).
    pub fn invalidate_decode_graph(&mut self) {
        self.decode_graph.invalidate();
    }

    /// Enables or disables zero-update CUDA decode graph capture/replay.
    pub fn set_decode_graph_enabled(&mut self, enabled: bool) {
        self.decode_graph.set_enabled(enabled);
    }
}

impl DeepseekDecoder {
    /// Constructs a compact 2-layer synthetic decoder (Layer 0 Dense + Layer 1 64-expert MoE)
    /// directly on GPU with deterministic BF16 weights for real-GPU CUDA Graph E2E verification.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation or weight-upload errors.
    #[doc(hidden)]
    pub fn new_synthetic_for_test(ctx: &MetalContext) -> Result<Self> {
        let det_bf16 = |len: usize, seed: u64, scale: f32| -> Result<MetalBuffer> {
            let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                #[allow(clippy::cast_precision_loss)]
                let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
                out.push(half::bf16::from_f32((u * 2.0 - 1.0) * scale));
            }
            Ok(ctx.buffer_from_slice(&out)?)
        };
        let ones_bf16 = |len: usize| -> Result<MetalBuffer> {
            Ok(ctx.buffer_from_slice(&vec![half::bf16::ONE; len])?)
        };
        let det_weight =
            |rows: usize, cols: usize, seed: u64, scale: f32| -> Result<WeightMatrix> {
                let buf = det_bf16(rows * cols, seed, scale)?;
                Ok(WeightMatrix::from_bf16_buffer(
                    ctx,
                    buf,
                    rows,
                    cols,
                    Precision::Bf16,
                )?)
            };

        let embed_tokens = det_bf16(LLM_VOCAB_SIZE * LLM_DIM, 1, 0.05)?;
        let final_norm = ones_bf16(LLM_DIM)?;
        let lm_head = det_weight(LLM_VOCAB_SIZE, LLM_DIM, 2, 0.03)?;

        let layer0 = DecoderLayerWeights {
            input_ln: ones_bf16(LLM_DIM)?,
            qkv_proj: det_weight(3 * LLM_DIM, LLM_DIM, 10, 0.04)?,
            o_proj: det_weight(LLM_DIM, LLM_DIM, 11, 0.04)?,
            post_attn_ln: ones_bf16(LLM_DIM)?,
            mlp: LayerMlp::Dense(Box::new(DenseMlpWeights {
                gate_up: det_weight(2 * LLM_DENSE_INTER, LLM_DIM, 12, 0.03)?,
                down_w: det_weight(LLM_DIM, LLM_DENSE_INTER, 13, 0.03)?,
            })),
        };
        let layer1 = DecoderLayerWeights {
            input_ln: ones_bf16(LLM_DIM)?,
            qkv_proj: det_weight(3 * LLM_DIM, LLM_DIM, 20, 0.04)?,
            o_proj: det_weight(LLM_DIM, LLM_DIM, 21, 0.04)?,
            post_attn_ln: ones_bf16(LLM_DIM)?,
            mlp: LayerMlp::Moe(Box::new(MoeMlpWeights {
                router_w: det_bf16(LLM_NUM_EXPERTS * LLM_DIM, 22, 0.08)?,
                experts_gate: det_weight(LLM_NUM_EXPERTS * LLM_MOE_INTER, LLM_DIM, 23, 0.03)?,
                experts_up: det_weight(LLM_NUM_EXPERTS * LLM_MOE_INTER, LLM_DIM, 24, 0.03)?,
                experts_down: det_weight(LLM_NUM_EXPERTS * LLM_DIM, LLM_MOE_INTER, 25, 0.03)?,
                shared_gate_up: det_weight(2 * LLM_SHARED_INTER, LLM_DIM, 26, 0.03)?,
                shared_down: det_weight(LLM_DIM, LLM_SHARED_INTER, 27, 0.03)?,
            })),
        };

        Ok(Self {
            embed_tokens,
            layers: vec![layer0, layer1],
            final_norm,
            lm_head,
            precision: Precision::Bf16,
        })
    }

    /// Loads all 12 decoder layers from `reader`, stacking the 64 routed experts per MoE layer
    /// into contiguous GPU buffers and optionally quantizing MoE + `lm_head` to `Q8` or `Q4`
    /// on GPU at load time.
    ///
    /// # Errors
    ///
    /// Propagates weight loading or Metal errors.
    pub fn load(
        ctx: &MetalContext,
        reader: &SafetensorsReader,
        precision: Precision,
    ) -> Result<Self> {
        let (_, embed_tokens) = reader.load_bf16_buffer(ctx, "model.embed_tokens.weight")?;
        let (_, final_norm) = reader.load_bf16_buffer(ctx, "model.norm.weight")?;
        let (_, lm_head_bf16) = reader.load_bf16_buffer(ctx, "lm_head.weight")?;
        let lm_head =
            WeightMatrix::from_bf16_buffer(ctx, lm_head_bf16, LLM_VOCAB_SIZE, LLM_DIM, precision)?;

        let mut layers = Vec::with_capacity(LLM_LAYERS);
        for l in 0..LLM_LAYERS {
            let pfx = format!("model.layers.{l}");
            let input_ln = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.input_layernorm.weight"))?
                .1;
            let (_, qkv_bf16) = reader.load_stacked_bf16_experts(
                ctx,
                &[
                    format!("{pfx}.self_attn.q_proj.weight"),
                    format!("{pfx}.self_attn.k_proj.weight"),
                    format!("{pfx}.self_attn.v_proj.weight"),
                ],
            )?;
            let qkv_proj =
                WeightMatrix::from_bf16_buffer(ctx, qkv_bf16, 3 * LLM_DIM, LLM_DIM, precision)?;
            let (_, o_bf16) =
                reader.load_bf16_buffer(ctx, &format!("{pfx}.self_attn.o_proj.weight"))?;
            let o_proj = WeightMatrix::from_bf16_buffer(ctx, o_bf16, LLM_DIM, LLM_DIM, precision)?;
            let post_attn_ln = reader
                .load_bf16_buffer(ctx, &format!("{pfx}.post_attention_layernorm.weight"))?
                .1;

            let mlp = if l == 0 {
                let (_, gu_bf16) = reader.load_stacked_bf16_experts(
                    ctx,
                    &[
                        format!("{pfx}.mlp.gate_proj.weight"),
                        format!("{pfx}.mlp.up_proj.weight"),
                    ],
                )?;
                let gate_up = WeightMatrix::from_bf16_buffer(
                    ctx,
                    gu_bf16,
                    2 * LLM_DENSE_INTER,
                    LLM_DIM,
                    precision,
                )?;
                let (_, down_bf16) =
                    reader.load_bf16_buffer(ctx, &format!("{pfx}.mlp.down_proj.weight"))?;
                let down_w = WeightMatrix::from_bf16_buffer(
                    ctx,
                    down_bf16,
                    LLM_DIM,
                    LLM_DENSE_INTER,
                    precision,
                )?;
                LayerMlp::Dense(Box::new(DenseMlpWeights { gate_up, down_w }))
            } else {
                let router_w = reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.gate.weight"))?
                    .1;
                let (_, sgu_bf16) = reader.load_stacked_bf16_experts(
                    ctx,
                    &[
                        format!("{pfx}.mlp.shared_experts.gate_proj.weight"),
                        format!("{pfx}.mlp.shared_experts.up_proj.weight"),
                    ],
                )?;
                let shared_gate_up = WeightMatrix::from_bf16_buffer(
                    ctx,
                    sgu_bf16,
                    2 * LLM_SHARED_INTER,
                    LLM_DIM,
                    precision,
                )?;
                let (_, sdown_bf16) = reader
                    .load_bf16_buffer(ctx, &format!("{pfx}.mlp.shared_experts.down_proj.weight"))?;
                let shared_down = WeightMatrix::from_bf16_buffer(
                    ctx,
                    sdown_bf16,
                    LLM_DIM,
                    LLM_SHARED_INTER,
                    precision,
                )?;

                let gate_names: Vec<String> = (0..LLM_NUM_EXPERTS)
                    .map(|e| format!("{pfx}.mlp.experts.{e}.gate_proj.weight"))
                    .collect();
                let up_names: Vec<String> = (0..LLM_NUM_EXPERTS)
                    .map(|e| format!("{pfx}.mlp.experts.{e}.up_proj.weight"))
                    .collect();
                let down_names: Vec<String> = (0..LLM_NUM_EXPERTS)
                    .map(|e| format!("{pfx}.mlp.experts.{e}.down_proj.weight"))
                    .collect();

                let (_, g_bf16) = reader.load_stacked_bf16_experts(ctx, &gate_names)?;
                let (_, u_bf16) = reader.load_stacked_bf16_experts(ctx, &up_names)?;
                let (_, d_bf16) = reader.load_stacked_bf16_experts(ctx, &down_names)?;

                let experts_gate = WeightMatrix::from_bf16_buffer(
                    ctx,
                    g_bf16,
                    LLM_NUM_EXPERTS * LLM_MOE_INTER,
                    LLM_DIM,
                    precision,
                )?;
                let experts_up = WeightMatrix::from_bf16_buffer(
                    ctx,
                    u_bf16,
                    LLM_NUM_EXPERTS * LLM_MOE_INTER,
                    LLM_DIM,
                    precision,
                )?;
                let experts_down = WeightMatrix::from_bf16_buffer(
                    ctx,
                    d_bf16,
                    LLM_NUM_EXPERTS * LLM_DIM,
                    LLM_MOE_INTER,
                    precision,
                )?;

                LayerMlp::Moe(Box::new(MoeMlpWeights {
                    router_w,
                    experts_gate,
                    experts_up,
                    experts_down,
                    shared_gate_up,
                    shared_down,
                }))
            };

            layers.push(DecoderLayerWeights {
                input_ln,
                qkv_proj,
                o_proj,
                post_attn_ln,
                mlp,
            });
        }

        Ok(Self {
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            precision,
        })
    }

    /// Decoder quantization precision.
    #[must_use]
    pub const fn precision(&self) -> Precision {
        self.precision
    }

    /// Collects all weight buffer references for `MTLResidencySet` wiring.
    pub fn push_buffers<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        out.push(&self.embed_tokens);
        out.push(&self.final_norm);
        self.lm_head.push_buffers(out);
        for l in &self.layers {
            out.extend([&l.input_ln, &l.post_attn_ln]);
            l.qkv_proj.push_buffers(out);
            l.o_proj.push_buffers(out);
            match &l.mlp {
                LayerMlp::Dense(d) => {
                    d.gate_up.push_buffers(out);
                    d.down_w.push_buffers(out);
                }
                LayerMlp::Moe(m) => {
                    out.push(&m.router_w);
                    m.shared_gate_up.push_buffers(out);
                    m.shared_down.push_buffers(out);
                    m.experts_gate.push_buffers(out);
                    m.experts_up.push_buffers(out);
                    m.experts_down.push_buffers(out);
                }
            }
        }
    }

    /// Total GPU memory occupied by decoder weights in bytes.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        let mut bufs = Vec::with_capacity(200);
        self.push_buffers(&mut bufs);
        bufs.iter().map(|b| b.len_bytes()).sum()
    }

    /// Prefills the 1,060-token multimodal prompt (`[BOS, 1057 visual tokens, suffix_ids...]`)
    /// into `kv`, returning the first sampled token ID and optionally the first-step `f32` logits.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ContextOverflow`] or propagates Metal execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        ctx: &MetalContext,
        prompt_ids: &[u32],
        vis_tokens: &MetalBuffer,
        vis_offset: usize,
        num_vis: usize,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        temperature: f32,
        top_p: f32,
        rng: &mut StdRng,
    ) -> Result<u32> {
        let seq_len = prompt_ids.len();
        if seq_len > kv.capacity() {
            return Err(EngineError::ContextOverflow {
                needed: seq_len,
                capacity: kv.capacity(),
            });
        }
        kv.reset();

        // Allocate single reusable prefill arena and execute ALL 12 layers + lm_head + sampler in
        // ONE single unretained CommandBatch (zero mid-prefill GPU sync stalls!).
        let pf_bytes = (seq_len * 44_000 * 2).max(96 * 1024 * 1024);
        let mut pf_arena = ctx.alloc_arena(pf_bytes, StorageMode::Private)?;
        let slot_hidden = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_normed = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_qkv = pf_arena.reserve(seq_len * 3 * LLM_DIM * 2)?;
        let slot_q = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_attn = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_o = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_dense_gu = pf_arena.reserve(seq_len * 2 * LLM_DENSE_INTER * 2)?;
        let slot_dense_inter = pf_arena.reserve(seq_len * LLM_DENSE_INTER * 2)?;
        let slot_sout = pf_arena.reserve(seq_len * LLM_DIM * 2)?;
        let slot_tidx = pf_arena.reserve(seq_len * LLM_TOP_K * 4)?;
        let slot_tw = pf_arena.reserve(seq_len * LLM_TOP_K * 4)?;
        let slot_inter = pf_arena.reserve(seq_len * LLM_TOP_K * LLM_MOE_INTER * 2)?;
        let slot_exp_off = pf_arena.reserve((LLM_NUM_EXPERTS + 1) * 4)?;
        let slot_sorted_toks = pf_arena.reserve(seq_len * LLM_TOP_K * 4)?;
        let slot_inv_map = pf_arena.reserve(seq_len * LLM_TOP_K * 4)?;

        let shared_gu_view = pf_arena
            .buffer()
            .slice(slot_dense_gu.offset, seq_len * 2 * LLM_SHARED_INTER * 2)?;
        let shared_inter_view = pf_arena
            .buffer()
            .slice(slot_dense_inter.offset, seq_len * LLM_SHARED_INTER * 2)?;
        let moe_grouped_x_view = pf_arena
            .buffer()
            .slice(slot_dense_gu.offset, seq_len * LLM_TOP_K * LLM_DIM * 2)?;

        let ids_buf = ctx.buffer_from_slice(prompt_ids)?;
        let mut batch = ctx.begin_unretained_batch()?;

        ops::embed_lookup(
            ctx,
            &mut batch,
            ids_buf.view(),
            self.embed_tokens.view(),
            pf_arena.view(slot_hidden)?,
            seq_len,
            LLM_DIM,
        )?;
        ops::scatter_vis_tokens(
            ctx,
            &mut batch,
            vis_tokens.view(),
            pf_arena.view(slot_hidden)?,
            vis_offset,
            num_vis,
            LLM_DIM,
        )?;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            ops::rms_norm_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_hidden)?,
                layer.input_ln.view(),
                pf_arena.view(slot_normed)?,
                seq_len,
                LLM_DIM,
                LLM_RMS_EPS,
            )?;
            ops::linear_weight(
                ctx,
                &mut batch,
                pf_arena.view(slot_normed)?,
                &layer.qkv_proj,
                pf_arena.view(slot_qkv)?,
                seq_len,
            )?;
            ops::rope_and_kv_write_qkv(
                ctx,
                &mut batch,
                pf_arena.view(slot_qkv)?,
                pf_arena.view(slot_q)?,
                kv.k_caches[l_idx].view(),
                kv.v_caches[l_idx].view(),
                seq_len,
                0,
                LLM_HEADS,
                LLM_HEAD_DIM,
                LLM_ROPE_THETA,
            )?;
            ops::causal_flash_attn(
                ctx,
                &mut batch,
                pf_arena.view(slot_q)?,
                kv.k_caches[l_idx].view(),
                kv.v_caches[l_idx].view(),
                pf_arena.view(slot_attn)?,
                seq_len,
                0,
                LLM_HEADS,
                LLM_HEAD_DIM,
            )?;
            ops::linear_weight(
                ctx,
                &mut batch,
                pf_arena.view(slot_attn)?,
                &layer.o_proj,
                pf_arena.view(slot_o)?,
                seq_len,
            )?;
            ops::add_rms_norm_bf16(
                ctx,
                &mut batch,
                pf_arena.view(slot_hidden)?,
                pf_arena.view(slot_o)?,
                layer.post_attn_ln.view(),
                pf_arena.view(slot_normed)?,
                seq_len,
                LLM_DIM,
                LLM_RMS_EPS,
            )?;

            match &layer.mlp {
                LayerMlp::Dense(d) => {
                    ops::linear_weight(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        &d.gate_up,
                        pf_arena.view(slot_dense_gu)?,
                        seq_len,
                    )?;
                    ops::swiglu_split_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_dense_gu)?,
                        pf_arena.view(slot_dense_inter)?,
                        seq_len,
                        LLM_DENSE_INTER,
                    )?;
                    ops::linear_weight(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_dense_inter)?,
                        &d.down_w,
                        pf_arena.view(slot_o)?,
                        seq_len,
                    )?;
                    ops::residual_add_bf16(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_hidden)?,
                        pf_arena.view(slot_o)?,
                        seq_len * LLM_DIM,
                    )?;
                }
                LayerMlp::Moe(m) => {
                    ops::linear_weight(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        &m.shared_gate_up,
                        shared_gu_view,
                        seq_len,
                    )?;
                    ops::swiglu_split_bf16(
                        ctx,
                        &mut batch,
                        shared_gu_view,
                        shared_inter_view,
                        seq_len,
                        LLM_SHARED_INTER,
                    )?;
                    ops::linear_weight(
                        ctx,
                        &mut batch,
                        shared_inter_view,
                        &m.shared_down,
                        pf_arena.view(slot_sout)?,
                        seq_len,
                    )?;

                    ops::moe_router_topk6(
                        ctx,
                        &mut batch,
                        pf_arena.view(slot_normed)?,
                        m.router_w.view(),
                        pf_arena.view(slot_tidx)?,
                        pf_arena.view(slot_tw)?,
                        seq_len,
                        LLM_DIM,
                        LLM_NUM_EXPERTS,
                        LLM_TOP_K,
                    )?;
                    if seq_len > 4 {
                        ops::moe_grouped_prefill(
                            ctx,
                            &mut batch,
                            pf_arena.view(slot_normed)?,
                            &m.experts_gate,
                            &m.experts_up,
                            &m.experts_down,
                            pf_arena.view(slot_tidx)?,
                            pf_arena.view(slot_tw)?,
                            pf_arena.view(slot_sout)?,
                            pf_arena.view(slot_hidden)?,
                            pf_arena.view(slot_exp_off)?,
                            pf_arena.view(slot_sorted_toks)?,
                            pf_arena.view(slot_inv_map)?,
                            moe_grouped_x_view,
                            pf_arena.view(slot_inter)?,
                            seq_len,
                            LLM_DIM,
                            LLM_MOE_INTER,
                            LLM_NUM_EXPERTS,
                            LLM_TOP_K,
                        )?;
                    } else {
                        ops::moe_gate_up_swiglu(
                            ctx,
                            &mut batch,
                            pf_arena.view(slot_normed)?,
                            &m.experts_gate,
                            &m.experts_up,
                            pf_arena.view(slot_tidx)?,
                            pf_arena.view(slot_inter)?,
                            seq_len,
                            LLM_DIM,
                            LLM_MOE_INTER,
                            LLM_NUM_EXPERTS,
                            LLM_TOP_K,
                        )?;
                        ops::moe_down_combine(
                            ctx,
                            &mut batch,
                            pf_arena.view(slot_inter)?,
                            &m.experts_down,
                            pf_arena.view(slot_tidx)?,
                            pf_arena.view(slot_tw)?,
                            pf_arena.view(slot_sout)?,
                            pf_arena.view(slot_hidden)?,
                            seq_len,
                            LLM_DIM,
                            LLM_MOE_INTER,
                            LLM_NUM_EXPERTS,
                            LLM_TOP_K,
                        )?;
                    }
                }
            }
        }

        kv.cur_len = seq_len;

        // Final norm + lm_head on ONLY the last token `[seq_len - 1]` -> GPU sampler
        let last_row_off = (seq_len - 1) * LLM_DIM * 2;
        let last_hidden = pf_arena
            .buffer()
            .slice(slot_hidden.offset + last_row_off, LLM_DIM * 2)?;

        ops::rms_norm_bf16(
            ctx,
            &mut batch,
            last_hidden,
            self.final_norm.view(),
            scratch.arena.view(scratch.normed)?,
            1,
            LLM_DIM,
            LLM_RMS_EPS,
        )?;
        ops::linear_weight(
            ctx,
            &mut batch,
            scratch.arena.view(scratch.normed)?,
            &self.lm_head,
            scratch.arena.view(scratch.logits_bf16)?,
            1,
        )?;

        if temperature <= 0.0 {
            ops::argmax_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.logits_bf16)?,
                scratch.arena.view(scratch.argmax_vals)?,
                scratch.arena.view(scratch.argmax_ids)?,
                scratch.token_out.view(),
                LLM_VOCAB_SIZE,
            )?;
        } else {
            let rand_u: f32 = rng.random();
            ops::sample_top_p_bf16(
                ctx,
                &mut batch,
                scratch.arena.view(scratch.logits_bf16)?,
                scratch.arena.view(scratch.argmax_vals)?,
                scratch.arena.view(scratch.argmax_ids)?,
                scratch.token_out.view(),
                LLM_VOCAB_SIZE,
                temperature,
                top_p,
                rand_u,
            )?;
        }
        batch.commit_and_wait()?;
        Ok(scratch.token_out.to_vec::<u32>()?[0])
    }

    /// Submits ONE autoregressive decode step (`S == 1`) asynchronously with graph-invariant
    /// device-buffer `pos_dev`/`kv_len_dev` (zero `cuGraphExecKernelNodeSetParams` updates on
    /// CUDA), returning a [`PendingSvgDecode`] handle that must be awaited via
    /// [`Self::finish_decode_step`].
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ContextOverflow`] or propagates backend encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_decode_step_async(
        &self,
        ctx: &MetalContext,
        token_id: u32,
        kv: &KvCache,
        scratch: &mut DecodeScratch,
        temperature: f32,
        top_p: f32,
        rng: &mut StdRng,
    ) -> Result<PendingSvgDecode> {
        let pos = kv.cur_len;
        if pos >= kv.capacity() {
            return Err(EngineError::ContextOverflow {
                needed: pos + 1,
                capacity: kv.capacity(),
            });
        }
        let kv_len = pos + 1;
        scratch.token_in.write_slice(&[token_id])?;
        scratch.pos_dev.write_slice(&[pos as u32])?;
        scratch.kv_len_dev.write_slice(&[kv_len as u32])?;

        let encode_and_submit = |scratch_ref: &DecodeScratch,
                                 rand_u_opt: Option<f32>|
         -> Result<<CommandBatch as CommandList>::Pending> {
            let mut batch = ctx.begin_unretained_batch()?;

            ops::embed_lookup(
                ctx,
                &mut batch,
                scratch_ref.token_in.view(),
                self.embed_tokens.view(),
                scratch_ref.arena.view(scratch_ref.hidden)?,
                1,
                LLM_DIM,
            )?;

            for (l_idx, layer) in self.layers.iter().enumerate() {
                ops::rms_norm_bf16(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.hidden)?,
                    layer.input_ln.view(),
                    scratch_ref.arena.view(scratch_ref.normed)?,
                    1,
                    LLM_DIM,
                    LLM_RMS_EPS,
                )?;
                ops::linear_weight(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.normed)?,
                    &layer.qkv_proj,
                    scratch_ref.arena.view(scratch_ref.qkv)?,
                    1,
                )?;
                ops::rope_and_kv_write_qkv_devpos(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.qkv)?,
                    scratch_ref.arena.view(scratch_ref.q)?,
                    kv.k_caches[l_idx].view(),
                    kv.v_caches[l_idx].view(),
                    scratch_ref.pos_dev.view(),
                    1,
                    LLM_HEADS,
                    LLM_HEAD_DIM,
                    LLM_ROPE_THETA,
                )?;
                ops::decode_flash_attn_split_kv_devlen(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.q)?,
                    kv.k_caches[l_idx].view(),
                    kv.v_caches[l_idx].view(),
                    scratch_ref.arena.view(scratch_ref.partial_o)?,
                    scratch_ref.arena.view(scratch_ref.partial_m)?,
                    scratch_ref.arena.view(scratch_ref.partial_l)?,
                    scratch_ref.kv_len_dev.view(),
                    scratch_ref.arena.view(scratch_ref.attn_out)?,
                    LLM_HEADS,
                    LLM_HEAD_DIM,
                    SPLIT_KV_PARTITIONS,
                )?;
                ops::linear_weight(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.attn_out)?,
                    &layer.o_proj,
                    scratch_ref.arena.view(scratch_ref.o_out)?,
                    1,
                )?;
                ops::add_rms_norm_bf16(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.hidden)?,
                    scratch_ref.arena.view(scratch_ref.o_out)?,
                    layer.post_attn_ln.view(),
                    scratch_ref.arena.view(scratch_ref.normed)?,
                    1,
                    LLM_DIM,
                    LLM_RMS_EPS,
                )?;

                match &layer.mlp {
                    LayerMlp::Dense(d) => {
                        ops::linear_weight(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.normed)?,
                            &d.gate_up,
                            scratch_ref.arena.view(scratch_ref.dense_gate_up)?,
                            1,
                        )?;
                        ops::swiglu_split_bf16(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.dense_gate_up)?,
                            scratch_ref.arena.view(scratch_ref.dense_inter)?,
                            1,
                            LLM_DENSE_INTER,
                        )?;
                        ops::linear_weight(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.dense_inter)?,
                            &d.down_w,
                            scratch_ref.arena.view(scratch_ref.o_out)?,
                            1,
                        )?;
                        ops::residual_add_bf16(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.hidden)?,
                            scratch_ref.arena.view(scratch_ref.o_out)?,
                            LLM_DIM,
                        )?;
                    }
                    LayerMlp::Moe(m) => {
                        ops::linear_weight(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.normed)?,
                            &m.shared_gate_up,
                            scratch_ref.arena.view(scratch_ref.shared_gate_up)?,
                            1,
                        )?;
                        ops::swiglu_split_bf16(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.shared_gate_up)?,
                            scratch_ref.arena.view(scratch_ref.shared_inter)?,
                            1,
                            LLM_SHARED_INTER,
                        )?;
                        ops::linear_weight(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.shared_inter)?,
                            &m.shared_down,
                            scratch_ref.arena.view(scratch_ref.shared_out)?,
                            1,
                        )?;

                        ops::moe_router_topk6(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.normed)?,
                            m.router_w.view(),
                            scratch_ref.arena.view(scratch_ref.topk_idx)?,
                            scratch_ref.arena.view(scratch_ref.topk_w)?,
                            1,
                            LLM_DIM,
                            LLM_NUM_EXPERTS,
                            LLM_TOP_K,
                        )?;
                        ops::moe_gate_up_swiglu(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.normed)?,
                            &m.experts_gate,
                            &m.experts_up,
                            scratch_ref.arena.view(scratch_ref.topk_idx)?,
                            scratch_ref.arena.view(scratch_ref.moe_inter)?,
                            1,
                            LLM_DIM,
                            LLM_MOE_INTER,
                            LLM_NUM_EXPERTS,
                            LLM_TOP_K,
                        )?;
                        ops::moe_down_combine(
                            ctx,
                            &mut batch,
                            scratch_ref.arena.view(scratch_ref.moe_inter)?,
                            &m.experts_down,
                            scratch_ref.arena.view(scratch_ref.topk_idx)?,
                            scratch_ref.arena.view(scratch_ref.topk_w)?,
                            scratch_ref.arena.view(scratch_ref.shared_out)?,
                            scratch_ref.arena.view(scratch_ref.hidden)?,
                            1,
                            LLM_DIM,
                            LLM_MOE_INTER,
                            LLM_NUM_EXPERTS,
                            LLM_TOP_K,
                        )?;
                    }
                }
            }

            // Final norm + lm_head + GPU sampler in the exact same single CommandBuffer!
            ops::rms_norm_bf16(
                ctx,
                &mut batch,
                scratch_ref.arena.view(scratch_ref.hidden)?,
                self.final_norm.view(),
                scratch_ref.arena.view(scratch_ref.normed)?,
                1,
                LLM_DIM,
                LLM_RMS_EPS,
            )?;
            ops::linear_weight(
                ctx,
                &mut batch,
                scratch_ref.arena.view(scratch_ref.normed)?,
                &self.lm_head,
                scratch_ref.arena.view(scratch_ref.logits_bf16)?,
                1,
            )?;

            if let Some(rand_u) = rand_u_opt {
                ops::sample_top_p_bf16(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.logits_bf16)?,
                    scratch_ref.arena.view(scratch_ref.argmax_vals)?,
                    scratch_ref.arena.view(scratch_ref.argmax_ids)?,
                    scratch_ref.token_out.view(),
                    LLM_VOCAB_SIZE,
                    temperature,
                    top_p,
                    rand_u,
                )?;
            } else {
                ops::argmax_bf16(
                    ctx,
                    &mut batch,
                    scratch_ref.arena.view(scratch_ref.logits_bf16)?,
                    scratch_ref.arena.view(scratch_ref.argmax_vals)?,
                    scratch_ref.arena.view(scratch_ref.argmax_ids)?,
                    scratch_ref.token_out.view(),
                    LLM_VOCAB_SIZE,
                )?;
            }
            Ok(batch.commit_async())
        };

        // Greedy decode (`temperature <= 0.0`) has 100% invariant kernel params across steps,
        // enabling zero-update whole-step CUDA Graph capture/replay via shared `DecodeStepGraph`.
        // Stochastic top-p passes a fresh `rand_u` each step and runs cleanly on the eager path.
        let pending = if temperature <= 0.0 {
            let graph_key =
                decode_graph_key(&[kv.id, kv.capacity() as u64, self.layers.len() as u64]);
            let mut graph = std::mem::replace(
                &mut scratch.decode_graph,
                DecodeStepGraph::new(Arc::clone(ctx.shared())),
            );
            let res = graph.run_or_capture_async(graph_key, || encode_and_submit(scratch, None));
            scratch.decode_graph = graph;
            res?
        } else {
            let rand_u: f32 = rng.random();
            PendingDecodeStep::Eager(Some(encode_and_submit(scratch, Some(rand_u))?))
        };
        Ok(PendingSvgDecode {
            pending,
            next_kv_len: kv_len,
        })
    }

    /// Awaits an in-flight [`PendingSvgDecode`], commits `kv.cur_len`, and reads the sampled token.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or readback errors.
    pub fn finish_decode_step(
        &self,
        pending: PendingSvgDecode,
        kv: &mut KvCache,
        scratch: &DecodeScratch,
    ) -> Result<u32> {
        pending.pending.wait()?;
        kv.cur_len = pending.next_kv_len;
        Ok(scratch.token_out.to_vec::<u32>()?[0])
    }

    /// Executes ONE autoregressive decode step (`S == 1`) across all 12 layers + `lm_head` +
    /// sampler inside a **single `MTLCommandBuffer`** with zero dynamic GPU allocations.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::ContextOverflow`] or propagates Metal execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step(
        &self,
        ctx: &MetalContext,
        token_id: u32,
        kv: &mut KvCache,
        scratch: &mut DecodeScratch,
        temperature: f32,
        top_p: f32,
        rng: &mut StdRng,
    ) -> Result<u32> {
        let pending =
            self.submit_decode_step_async(ctx, token_id, kv, scratch, temperature, top_p, rng)?;
        self.finish_decode_step(pending, kv, scratch)
    }

    /// Reads the `f32` logits from the most recent `prefill` / `decode_step` when needed for tests.
    ///
    /// # Errors
    ///
    /// Propagates Metal execution or read errors.
    pub fn read_last_logits_f32(
        &self,
        ctx: &MetalContext,
        scratch: &DecodeScratch,
    ) -> Result<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        ops::logits_bf16_to_f32(
            ctx,
            &mut batch,
            scratch.arena.view(scratch.logits_bf16)?,
            scratch.logits_f32.view(),
            LLM_VOCAB_SIZE,
        )?;
        batch.commit_and_wait()?;
        Ok(scratch.logits_f32.to_vec::<f32>()?)
    }
}

/// Builds a deterministic RNG for sampling.
#[must_use]
pub fn make_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_os_rng(),
    }
}
