//! End-to-end verification of `WeightSource` and multi-format `ModelWeightLoader<B>` across
//! SafeTensors, GGUF (`Q8_0` & `Q4_K`), 2D Block-FP8 (`128×128`), AWQ, and GPTQ on CPU and
//! Metal/CUDA (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use std::{collections::BTreeMap, sync::Arc};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_core::{
    Backend, DeviceBuffer, GgmlType, dequantize_block_fp8_e4m3_to_f32,
    dequantize_gguf_bytes_to_f32, dequantize_mlx_affine_f32, quantize_f32_to_block_fp8_e4m3,
};
use tensa_cpu::CpuContext;
use tensa_model_kit::{
    ModelKitError, ModelWeightLoader, WeightSource, discover_gguf_shards,
    is_companion_gguf_filename, is_gguf_checkpoint_path,
};
use tensa_ops::{GptqZeroOffset, SharedLinearWeight};

const AWQ_ORDER_MAP: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

#[cfg(feature = "cuda")]
fn try_cuda_context() -> Option<Arc<tensa_cuda::CudaContext>> {
    tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f16_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn bf16_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_to_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_buf_bytes<B: Backend>(dev: &B, buf: &B::Buffer) -> Vec<u8> {
    let mut raw = vec![0_u8; buf.len_bytes()];
    dev.read_device_bytes_at(buf, 0, &mut raw)
        .expect("read_device_bytes_at");
    raw
}

fn read_bf16_buf<B: Backend>(dev: &B, buf: &B::Buffer) -> Vec<f32> {
    let raw = read_buf_bytes(dev, buf);
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

fn read_f32_buf<B: Backend>(dev: &B, buf: &B::Buffer) -> Vec<f32> {
    let raw = read_buf_bytes(dev, buf);
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct GgufTensorSpec<'a> {
    name: &'a str,
    dims_gguf: &'a [u64],
    ggml_type: GgmlType,
    payload: Vec<u8>,
}

fn build_gguf_v3(arch: &str, tensors: &[GgufTensorSpec<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&1_u64.to_le_bytes()); // 1 KV

    push_gguf_str(&mut out, "general.architecture");
    out.extend_from_slice(&8_u32.to_le_bytes());
    push_gguf_str(&mut out, arch);

    // Compute 32-byte aligned relative offsets within data section.
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0_u64;
    for t in tensors {
        rel_offsets.push(cur);
        let len = t.payload.len() as u64;
        cur = (cur + len).div_ceil(32) * 32;
    }

    for (t, &rel_off) in tensors.iter().zip(&rel_offsets) {
        push_gguf_str(&mut out, t.name);
        out.extend_from_slice(&(t.dims_gguf.len() as u32).to_le_bytes());
        for &d in t.dims_gguf {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.as_u32().to_le_bytes());
        out.extend_from_slice(&rel_off.to_le_bytes());
    }

    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_start = out.len();
    for (t, &rel_off) in tensors.iter().zip(&rel_offsets) {
        let target = data_start + rel_off as usize;
        assert!(out.len() <= target);
        out.resize(target, 0);
        out.extend_from_slice(&t.payload);
    }
    out
}

fn make_q8_0_payload(rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let blocks_per_row = cols / 32;
    let mut payload = vec![0_u8; rows * blocks_per_row * 34];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let base = (r * blocks_per_row + b) * 34;
            let scale = 0.0625 * ((r + b + 1) as f32);
            payload[base..base + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            for j in 0..32 {
                let q = (((r * 13 + b * 7 + j * 5) % 63) as i32 - 31) as i8;
                payload[base + 2 + j] = q as u8;
            }
        }
    }
    payload
}

fn make_q4_k_payload(rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let blocks_per_row = cols / 256;
    let mut payload = vec![0_u8; rows * blocks_per_row * 144];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let base = (r * blocks_per_row + b) * 144;
            // d (f16) and dmin (f16)
            payload[base..base + 2].copy_from_slice(&f16::from_f32(0.05).to_le_bytes());
            payload[base + 2..base + 4].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
            // 12-byte packed scales/mins
            for s in 0..12 {
                payload[base + 4 + s] = ((r * 3 + b + s + 1) % 31) as u8;
            }
            // 128-byte qs (4-bit nibbles)
            for q in 0..128 {
                let lo = ((r + q * 3) % 16) as u8;
                let hi = ((r * 2 + q * 5 + 1) % 16) as u8;
                payload[base + 16 + q] = (hi << 4) | lo;
            }
        }
    }
    payload
}

// ============================================================================
// 1. SafeTensors + WeightSource auto-detection
// ============================================================================

fn verify_safetensors_auto<B: Backend>(dev: Arc<B>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let st_path = dir.path().join("model.safetensors");

    let w_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
    let w_bytes = bf16_to_le_bytes(&w_vals);
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "proj.weight".to_owned(),
        TensorView::new(StDtype::BF16, vec![4, 4], &w_bytes).expect("view"),
    );
    std::fs::write(
        &st_path,
        safetensors::serialize(&tensors, None).expect("ser"),
    )
    .expect("write safetensors");

    assert!(!is_gguf_checkpoint_path(dir.path()));
    assert!(!is_gguf_checkpoint_path(&st_path));

    let loader = ModelWeightLoader::open_auto(Arc::clone(&dev), dir.path()).expect("open_auto dir");
    assert!(loader.source().is_safetensors());
    assert!(!loader.source().is_gguf());
    assert!(loader.safetensors_repo().is_some());
    assert!(loader.gguf_repo().is_none());
    assert_eq!(loader.source().len(), 1);
    assert!(!loader.source().is_empty());
    assert!(loader.contains("proj.weight"));
    assert_eq!(loader.tensor_shape("proj.weight"), Some(vec![4, 4]));

    let got_f32 = loader
        .load_f32_auto("proj.weight", &[4, 4])
        .expect("load_f32_auto");
    for (&got, &exp) in got_f32.iter().zip(&w_vals) {
        assert!((got - bf16::from_f32(exp).to_f32()).abs() < 1e-6);
    }

    let got_bf16_buf = loader
        .load_bf16_auto("proj.weight", &[4, 4])
        .expect("load_bf16_auto");
    let got_bf16 = read_bf16_buf(dev.as_ref(), &got_bf16_buf);
    assert_eq!(got_bf16, got_f32);

    let lin = loader
        .load_linear_bf16("proj.weight", 4, 4)
        .expect("load_linear_bf16");
    assert!(matches!(
        lin,
        SharedLinearWeight::Bf16 {
            out_dim: 4,
            in_dim: 4,
            ..
        }
    ));

    // Calling load_gguf_weight on SafeTensors must error cleanly without panicking.
    assert!(matches!(
        loader.load_gguf_weight("proj.weight", 4, 4),
        Err(ModelKitError::InvalidInput(_))
    ));

    // Single-file open_auto also works.
    let single = ModelWeightLoader::open_auto(dev, &st_path).expect("open_auto file");
    assert!(single.source().is_safetensors());
}

// ============================================================================
// 2. Synthetic GGUF (Q8_0, Q4_K, F32, companion filtering, multi-shard)
// ============================================================================

fn verify_gguf_weight_source<B: Backend>(dev: Arc<B>) {
    assert!(is_companion_gguf_filename("mmproj-BF16.gguf"));
    assert!(is_companion_gguf_filename("dflash-q8.gguf"));
    assert!(is_companion_gguf_filename("mtp-draft.gguf"));
    assert!(!is_companion_gguf_filename("qwen4-00001-of-00002.gguf"));

    let dir = tempfile::tempdir().expect("tempdir");
    let q8_payload = make_q8_0_payload(4, 32);
    let q4k_payload = make_q4_k_payload(2, 256);
    let norm_vals: Vec<f32> = (0..32).map(|i| 0.5 + (i as f32) * 0.01).collect();

    // Shard 1: Q8_0 + F32 norm
    let shard1_bytes = build_gguf_v3(
        "qwen4exp",
        &[
            GgufTensorSpec {
                name: "blk.0.attn_q.weight",
                dims_gguf: &[32, 4], // GGUF [K=32, N=4] -> row-major [4, 32]
                ggml_type: GgmlType::Q8_0,
                payload: q8_payload.clone(),
            },
            GgufTensorSpec {
                name: "blk.0.attn_norm.weight",
                dims_gguf: &[32],
                ggml_type: GgmlType::F32,
                payload: f32_to_le_bytes(&norm_vals),
            },
        ],
    );
    // Shard 2: Q4_K
    let shard2_bytes = build_gguf_v3(
        "qwen4exp",
        &[GgufTensorSpec {
            name: "blk.0.ffn_gate.weight",
            dims_gguf: &[256, 2], // GGUF [K=256, N=2] -> row-major [2, 256]
            ggml_type: GgmlType::Q4K,
            payload: q4k_payload.clone(),
        }],
    );
    // Companion files that MUST be ignored (alphabetically before "qwen4-*").
    let mmproj_bytes = build_gguf_v3(
        "clip",
        &[GgufTensorSpec {
            name: "vision.patch_embd.weight",
            dims_gguf: &[32],
            ggml_type: GgmlType::F32,
            payload: f32_to_le_bytes(&norm_vals),
        }],
    );

    let shard1_path = dir.path().join("qwen4-00001-of-00002.gguf");
    let shard2_path = dir.path().join("qwen4-00002-of-00002.gguf");
    std::fs::write(&shard1_path, &shard1_bytes).expect("write shard1");
    std::fs::write(&shard2_path, &shard2_bytes).expect("write shard2");
    std::fs::write(dir.path().join("mmproj-bf16.gguf"), &mmproj_bytes).expect("write mmproj");
    std::fs::write(dir.path().join("dflash-q8.gguf"), &mmproj_bytes).expect("write dflash");
    std::fs::write(dir.path().join("mtp-q8.gguf"), &mmproj_bytes).expect("write mtp");

    assert!(is_gguf_checkpoint_path(dir.path()));
    assert!(is_gguf_checkpoint_path(&shard1_path));
    let discovered = discover_gguf_shards(dir.path()).expect("discover dir");
    assert_eq!(discovered.len(), 2);

    // open_auto on directory attaches both shards and skips companions.
    let loader = ModelWeightLoader::open_auto(Arc::clone(&dev), dir.path()).expect("open_auto dir");
    assert!(loader.source().is_gguf());
    assert!(!loader.source().is_safetensors());
    assert!(loader.gguf_repo().is_some());
    assert!(loader.safetensors_repo().is_none());
    assert!(loader.try_as_ref().is_none());
    assert!(loader.meta("blk.0.attn_q.weight").is_none());
    assert_eq!(loader.source().len(), 3);
    assert!(!loader.contains("vision.patch_embd.weight"));
    assert_eq!(
        loader.tensor_shape("blk.0.attn_q.weight"),
        Some(vec![4, 32])
    );
    assert_eq!(
        loader.tensor_shape("blk.0.ffn_gate.weight"),
        Some(vec![2, 256])
    );

    // open_auto on shard 1 file also auto-discovers shard 2!
    let by_file =
        ModelWeightLoader::open_auto(Arc::clone(&dev), &shard1_path).expect("open_auto shard1");
    assert_eq!(by_file.source().len(), 3);
    assert!(by_file.contains("blk.0.ffn_gate.weight"));

    // Verify load_f32_auto & load_bf16_auto numerically against reference CPU dequantization.
    let expected_q8 =
        dequantize_gguf_bytes_to_f32(GgmlType::Q8_0, &q8_payload, 4 * 32).expect("ref q8");
    let got_q8_f32 = loader
        .load_f32_auto("blk.0.attn_q.weight", &[4, 32])
        .expect("load_f32_auto q8");
    assert_eq!(got_q8_f32, expected_q8);

    let got_q8_bf16_buf = loader
        .load_bf16_auto("blk.0.attn_q.weight", &[4, 32])
        .expect("load_bf16_auto q8");
    let got_q8_bf16 = read_bf16_buf(dev.as_ref(), &got_q8_bf16_buf);
    for (&got, &exp) in got_q8_bf16.iter().zip(&expected_q8) {
        assert!((got - bf16::from_f32(exp).to_f32()).abs() < 1e-6);
    }

    let expected_q4k =
        dequantize_gguf_bytes_to_f32(GgmlType::Q4K, &q4k_payload, 2 * 256).expect("ref q4k");
    let got_q4k_f32 = loader
        .load_f32_auto("blk.0.ffn_gate.weight", &[2, 256])
        .expect("load_f32_auto q4k");
    assert_eq!(got_q4k_f32, expected_q4k);

    // Unified load_norm_bf16 (with add_one = true) and load_f32 on GGUF.
    let norm_plus_one = loader
        .load_norm_bf16("blk.0.attn_norm.weight", 32, true)
        .expect("load_norm_bf16 gguf");
    let norm_got = read_bf16_buf(dev.as_ref(), &norm_plus_one);
    for (&got, &exp) in norm_got.iter().zip(&norm_vals) {
        assert!((got - bf16::from_f32(exp + 1.0).to_f32()).abs() < 1e-6);
    }

    // Native packed GGUF GPU weights (zero host expansion) for both Q8_0 and Q4_K.
    let gw_q8 = loader
        .load_gguf_weight("blk.0.attn_q.weight", 4, 32)
        .expect("load_gguf_weight Q8_0");
    assert_eq!(gw_q8.ggml_type, GgmlType::Q8_0);
    assert_eq!(gw_q8.out_dim, 4);
    assert_eq!(gw_q8.in_dim, 32);
    assert_eq!(gw_q8.memory_bytes(), q8_payload.len());

    let gw_q4k = loader
        .load_gguf_weight("blk.0.ffn_gate.weight", 2, 256)
        .expect("load_gguf_weight Q4_K");
    assert_eq!(gw_q4k.ggml_type, GgmlType::Q4K);
    assert_eq!(gw_q4k.out_dim, 2);
    assert_eq!(gw_q4k.in_dim, 256);
    assert_eq!(gw_q4k.memory_bytes(), q4k_payload.len());

    // Error guards on GGUF.
    assert!(matches!(
        loader.load_gguf_weight("blk.0.attn_q.weight", 8, 32),
        Err(ModelKitError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        loader.load_gguf_weight("missing.weight", 4, 32),
        Err(ModelKitError::MissingTensor { .. })
    ));
    assert!(matches!(
        loader.load_gguf_weight("blk.0.attn_norm.weight", 1, 32),
        Err(ModelKitError::ShapeMismatch { .. })
    ));
    // SafeTensors-only loaders return InvalidInput (never panic) on GGUF.
    assert!(matches!(
        loader.load_block_fp8_weight("w", "s", 128, 128, 128, 128),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        loader.load_awq_linear("qw", "sc", "qz", 16, 64, 32),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        loader.load_gptq_linear("qw", "sc", None, None, GptqZeroOffset::Zero, 16, 64, 32),
        Err(ModelKitError::InvalidInput(_))
    ));

    // Also test WeightSource::open_gguf + ModelWeightLoader::from_source directly.
    let src = WeightSource::open_gguf(dir.path()).expect("WeightSource::open_gguf");
    let from_src = ModelWeightLoader::from_source(dev, src);
    assert_eq!(from_src.source().len(), 3);
}

// ============================================================================
// 3. Synthetic 2D Block-FP8 (128x128) SafeTensors checkpoint
// ============================================================================

fn verify_block_fp8_weight<B: Backend>(dev: Arc<B>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let (out_dim, in_dim) = (200, 300); // non-multiple of 128 -> 2x3 scale grid
    let src: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| {
            let r = i / in_dim;
            let c = i % in_dim;
            let gain = if r >= 128 && c >= 256 {
                16.0
            } else if c >= 128 {
                0.08
            } else {
                2.0
            };
            gain * (((i * 23) % 89) as f32 / 44.5 - 1.0)
        })
        .collect();
    let (w_fp8, scale_inv) =
        quantize_f32_to_block_fp8_e4m3(&src, out_dim, in_dim, 128, 128).expect("quantize fp8");
    let scale_f32_bytes = f32_to_le_bytes(&scale_inv);
    let scale_bf16_bytes = bf16_to_le_bytes(&scale_inv);
    let bad_i32_bytes = vec![0_u8; out_dim * in_dim * 4];

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "mlp.weight".to_owned(),
        TensorView::new(StDtype::F8_E4M3, vec![out_dim, in_dim], &w_fp8).expect("fp8 view"),
    );
    tensors.insert(
        "mlp.weight_scale_inv".to_owned(),
        TensorView::new(StDtype::F32, vec![2, 3], &scale_f32_bytes).expect("scale view"),
    );
    tensors.insert(
        "mlp.weight_scale_bf16".to_owned(),
        TensorView::new(StDtype::BF16, vec![2, 3], &scale_bf16_bytes).expect("bf16 scale view"),
    );
    tensors.insert(
        "mlp.bad_dtype".to_owned(),
        TensorView::new(StDtype::I32, vec![out_dim, in_dim], &bad_i32_bytes).expect("bad view"),
    );
    let st_path = dir.path().join("model.safetensors");
    std::fs::write(
        &st_path,
        safetensors::serialize(&tensors, None).expect("ser"),
    )
    .expect("write fp8 safetensors");

    let loader = ModelWeightLoader::open_auto(Arc::clone(&dev), dir.path()).expect("open fp8");
    let fp8 = loader
        .load_block_fp8_weight(
            "mlp.weight",
            "mlp.weight_scale_inv",
            out_dim,
            in_dim,
            128,
            128,
        )
        .expect("load_block_fp8_weight");
    assert_eq!(fp8.out_dim, out_dim as u32);
    assert_eq!(fp8.in_dim, in_dim as u32);
    assert_eq!(fp8.block_n, 128);
    assert_eq!(fp8.block_k, 128);
    assert_eq!(fp8.w_fp8.len_bytes(), out_dim * in_dim);
    assert_eq!(fp8.scale_inv.len_bytes(), 2 * 3 * 4);

    // Read back GPU buffers and verify numerical roundtrip.
    let got_w = read_buf_bytes(dev.as_ref(), &fp8.w_fp8);
    let got_scales = read_f32_buf(dev.as_ref(), &fp8.scale_inv);
    assert_eq!(got_w, w_fp8);
    assert_eq!(got_scales, scale_inv);
    let deq = dequantize_block_fp8_e4m3_to_f32(&got_w, &got_scales, out_dim, in_dim, 128, 128)
        .expect("dequant fp8");
    for (&a, &b) in src.iter().zip(&deq) {
        let err = (a - b).abs();
        assert!(err <= a.abs() * 0.08 + 2e-2, "a={a} b={b} err={err}");
    }

    // BF16 scale conversion also works cleanly.
    let fp8_bf16_scale = loader
        .load_block_fp8_weight(
            "mlp.weight",
            "mlp.weight_scale_bf16",
            out_dim,
            in_dim,
            128,
            128,
        )
        .expect("load_block_fp8_weight bf16 scale");
    assert_eq!(fp8_bf16_scale.scale_inv.len_bytes(), 2 * 3 * 4);

    // Error guards.
    assert!(matches!(
        loader.load_block_fp8_weight(
            "mlp.bad_dtype",
            "mlp.weight_scale_inv",
            out_dim,
            in_dim,
            128,
            128
        ),
        Err(ModelKitError::UnsupportedDtype { .. })
    ));
    assert!(matches!(
        loader.load_block_fp8_weight(
            "mlp.weight",
            "mlp.weight_scale_inv",
            out_dim,
            in_dim,
            0,
            128
        ),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        loader.load_block_fp8_weight(
            "mlp.weight",
            "mlp.weight_scale_inv",
            out_dim,
            in_dim,
            64,
            64
        ),
        Err(ModelKitError::ShapeMismatch { .. })
    ));
}

// ============================================================================
// 4. Synthetic AWQ and GPTQ (v1 PlusOne, v2 symmetric qzeros=None, desc_act g_idx)
// ============================================================================

fn verify_awq_and_gptq<B: Backend>(dev: Arc<B>) {
    let (out_dim, in_dim, group_size) = (16, 64, 32);
    let num_groups = in_dim / group_size;
    let n_words = out_dim / 8;
    let k_words = in_dim / 8;

    // Build AWQ tensors: qweight [K, N/8] (I32), qzeros [G, N/8] (I32), scales [G, N] (F16).
    let mut awq_expected = vec![0.0_f32; out_dim * in_dim];
    let mut awq_qw = vec![0_u32; in_dim * n_words];
    let mut awq_qz = vec![0_u32; num_groups * n_words];
    let mut awq_scales = vec![0.0_f32; num_groups * out_dim];

    for g in 0..num_groups {
        for n in 0..out_dim {
            awq_scales[g * out_dim + n] = 0.0625 * ((g * 2 + (n % 4) + 1) as f32);
        }
        for nw in 0..n_words {
            let mut z_word = 0_u32;
            for (slot, &col_off) in AWQ_ORDER_MAP.iter().enumerate() {
                let n = nw * 8 + col_off;
                let z = ((g + n) % 10 + 3) as u32;
                z_word |= (z & 0x0F) << (slot * 4);
            }
            awq_qz[g * n_words + nw] = z_word;
        }
    }
    for k in 0..in_dim {
        let g = k / group_size;
        for nw in 0..n_words {
            let mut w_word = 0_u32;
            for (slot, &col_off) in AWQ_ORDER_MAP.iter().enumerate() {
                let n = nw * 8 + col_off;
                let q = ((k * 3 + n * 5) % 16) as u32;
                w_word |= q << (slot * 4);
                let z = ((g + n) % 10 + 3) as f32;
                let s = awq_scales[g * out_dim + n];
                awq_expected[n * in_dim + k] = (q as f32 - z) * s;
            }
            awq_qw[k * n_words + nw] = w_word;
        }
    }

    // Build GPTQ tensors: qweight [K/8, N] (I32), qzeros [G, N/8] (I32), scales [G, N] (F16),
    // and non-sequential desc_act g_idx [K] (I32).
    let mut gptq_qw = vec![0_u32; k_words * out_dim];
    let mut gptq_qz = vec![0_u32; num_groups * n_words];
    let mut gptq_scales = vec![0.0_f32; num_groups * out_dim];
    for g in 0..num_groups {
        for n in 0..out_dim {
            gptq_scales[g * out_dim + n] = 0.125 * ((g + 1) as f32);
        }
        for nw in 0..n_words {
            let mut z_word = 0_u32;
            for slot in 0..8 {
                let n = nw * 8 + slot;
                let raw_z = ((n + g + 2) % 10) as u32;
                z_word |= raw_z << (slot * 4);
            }
            gptq_qz[g * n_words + nw] = z_word;
        }
    }
    for kw in 0..k_words {
        for n in 0..out_dim {
            let mut w_word = 0_u32;
            for slot in 0..8 {
                let k = kw * 8 + slot;
                let q = ((k + n * 7) % 16) as u32;
                w_word |= q << (slot * 4);
            }
            gptq_qw[kw * out_dim + n] = w_word;
        }
    }
    let gptq_g_idx: Vec<i32> = (0..in_dim).map(|k| (k % num_groups) as i32).collect();

    let awq_qw_bytes = u32_to_le_bytes(&awq_qw);
    let awq_qz_bytes = u32_to_le_bytes(&awq_qz);
    let awq_sc_bytes = f16_to_le_bytes(&awq_scales);
    let gptq_qw_bytes = u32_to_le_bytes(&gptq_qw);
    let gptq_qz_bytes = u32_to_le_bytes(&gptq_qz);
    let gptq_sc_bytes = f16_to_le_bytes(&gptq_scales);
    let gptq_gidx_bytes = i32_to_le_bytes(&gptq_g_idx);

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "awq.qweight".to_owned(),
        TensorView::new(StDtype::I32, vec![in_dim, n_words], &awq_qw_bytes).expect("awq qw"),
    );
    tensors.insert(
        "awq.qzeros".to_owned(),
        TensorView::new(StDtype::I32, vec![num_groups, n_words], &awq_qz_bytes).expect("awq qz"),
    );
    tensors.insert(
        "awq.scales".to_owned(),
        TensorView::new(StDtype::F16, vec![num_groups, out_dim], &awq_sc_bytes).expect("awq sc"),
    );
    tensors.insert(
        "gptq.qweight".to_owned(),
        TensorView::new(StDtype::I32, vec![k_words, out_dim], &gptq_qw_bytes).expect("gptq qw"),
    );
    tensors.insert(
        "gptq.qzeros".to_owned(),
        TensorView::new(StDtype::I32, vec![num_groups, n_words], &gptq_qz_bytes).expect("gptq qz"),
    );
    tensors.insert(
        "gptq.scales".to_owned(),
        TensorView::new(StDtype::F16, vec![num_groups, out_dim], &gptq_sc_bytes).expect("gptq sc"),
    );
    tensors.insert(
        "gptq.g_idx".to_owned(),
        TensorView::new(StDtype::I32, vec![in_dim], &gptq_gidx_bytes).expect("gptq gidx"),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("model.safetensors"),
        safetensors::serialize(&tensors, None).expect("ser"),
    )
    .expect("write");

    // Disable Marlin so we can directly inspect & dequantize the uploaded QuantWeight buffers
    // deterministically across CPU, Metal, and CUDA.
    let loader = ModelWeightLoader::open_auto(Arc::clone(&dev), dir.path())
        .expect("open")
        .with_allow_marlin(false);

    // 4a. AWQ exact lossless repack & GPU roundtrip.
    let awq_lin = loader
        .load_awq_linear(
            "awq.qweight",
            "awq.scales",
            "awq.qzeros",
            out_dim,
            in_dim,
            group_size,
        )
        .expect("load_awq_linear");
    let SharedLinearWeight::Quant(awq_q) = awq_lin else {
        panic!("expected Quant when allow_marlin=false");
    };
    let w_raw = read_buf_bytes(dev.as_ref(), &awq_q.w_q);
    let s_bf16: Vec<bf16> = read_bf16_buf(dev.as_ref(), &awq_q.scales)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let b_bf16: Vec<bf16> = read_bf16_buf(dev.as_ref(), &awq_q.biases)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let awq_deq = dequantize_mlx_affine_f32(
        &w_raw,
        &s_bf16,
        &b_bf16,
        out_dim,
        in_dim,
        4,
        group_size as u32,
    )
    .expect("dequant awq");
    for (idx, (&got, &exp)) in awq_deq.iter().zip(&awq_expected).enumerate() {
        assert!(
            (got - exp).abs() < 2e-2,
            "awq idx={idx} got={got} exp={exp}"
        );
    }

    // 4b. GPTQ v1 (PlusOne) with explicit qzeros.
    let gptq_v1 = loader
        .load_gptq_linear(
            "gptq.qweight",
            "gptq.scales",
            Some("gptq.qzeros"),
            None,
            GptqZeroOffset::PlusOne,
            out_dim,
            in_dim,
            group_size,
        )
        .expect("load_gptq_linear v1");
    let SharedLinearWeight::Quant(q1) = gptq_v1 else {
        panic!("expected Quant");
    };
    let w1_raw = read_buf_bytes(dev.as_ref(), &q1.w_q);
    let s1: Vec<bf16> = read_bf16_buf(dev.as_ref(), &q1.scales)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let b1: Vec<bf16> = read_bf16_buf(dev.as_ref(), &q1.biases)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let gptq_v1_deq =
        dequantize_mlx_affine_f32(&w1_raw, &s1, &b1, out_dim, in_dim, 4, group_size as u32)
            .expect("dequant gptq v1");
    for n in 0..out_dim {
        for k in 0..in_dim {
            let g = k / group_size;
            let q = ((k + n * 7) % 16) as f32;
            let z = (((n + g + 2) % 10) + 1) as f32;
            let exp = (q - z) * gptq_scales[g * out_dim + n];
            let got = gptq_v1_deq[n * in_dim + k];
            assert!(
                (got - exp).abs() < 2e-2,
                "gptq v1 n={n} k={k} got={got} exp={exp}"
            );
        }
    }

    // 4c. GPTQ v2 symmetric (qzeros = None -> zero = 8.0 for all channels/groups).
    let gptq_sym = loader
        .load_gptq_linear(
            "gptq.qweight",
            "gptq.scales",
            None,
            None,
            GptqZeroOffset::Zero,
            out_dim,
            in_dim,
            group_size,
        )
        .expect("load_gptq_linear symmetric");
    let SharedLinearWeight::Quant(qs) = gptq_sym else {
        panic!("expected Quant");
    };
    let ws_raw = read_buf_bytes(dev.as_ref(), &qs.w_q);
    let ss: Vec<bf16> = read_bf16_buf(dev.as_ref(), &qs.scales)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let bs: Vec<bf16> = read_bf16_buf(dev.as_ref(), &qs.biases)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let gptq_sym_deq =
        dequantize_mlx_affine_f32(&ws_raw, &ss, &bs, out_dim, in_dim, 4, group_size as u32)
            .expect("dequant gptq sym");
    for n in 0..out_dim {
        for k in 0..in_dim {
            let g = k / group_size;
            let q = ((k + n * 7) % 16) as f32;
            let exp = (q - 8.0) * gptq_scales[g * out_dim + n];
            let got = gptq_sym_deq[n * in_dim + k];
            assert!(
                (got - exp).abs() < 2e-2,
                "gptq sym n={n} k={k} got={got} exp={exp}"
            );
        }
    }

    // 4d. GPTQ desc_act with non-sequential g_idx.
    let gptq_desc = loader
        .load_gptq_linear(
            "gptq.qweight",
            "gptq.scales",
            Some("gptq.qzeros"),
            Some("gptq.g_idx"),
            GptqZeroOffset::Zero,
            out_dim,
            in_dim,
            group_size,
        )
        .expect("load_gptq_linear desc_act");
    assert_eq!(gptq_desc.dims(), (out_dim, in_dim));

    // Error guards.
    assert!(matches!(
        loader.load_awq_linear(
            "awq.qweight",
            "awq.scales",
            "awq.qzeros",
            out_dim,
            in_dim,
            48
        ),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        loader.load_gptq_linear(
            "gptq.qweight",
            "gptq.scales",
            Some("gptq.qzeros"),
            None,
            GptqZeroOffset::PlusOne,
            out_dim + 8,
            in_dim,
            group_size
        ),
        Err(ModelKitError::ShapeMismatch { .. })
    ));
}

fn verify_all_formats<B: Backend>(dev: Arc<B>) {
    verify_safetensors_auto(Arc::clone(&dev));
    verify_gguf_weight_source(Arc::clone(&dev));
    verify_block_fp8_weight(Arc::clone(&dev));
    verify_awq_and_gptq(dev);
}

#[test]
fn weight_source_all_formats_cpu() {
    verify_all_formats(Arc::new(CpuContext::new()));
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn weight_source_all_formats_metal() {
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    verify_all_formats(metal);
}

#[cfg(feature = "cuda")]
#[test]
fn weight_source_all_formats_cuda() {
    let Some(cuda) = try_cuda_context() else {
        return;
    };
    verify_all_formats(cuda);
}
