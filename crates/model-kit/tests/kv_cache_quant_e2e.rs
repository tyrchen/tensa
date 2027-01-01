//! End-to-end verification for quantized [`UnifiedKvCache<B>`] (`Fp8E4m3`, `Int8`, `RotQ4`)
//! across CPU, Apple Metal, and NVIDIA CUDA:
//! - Exact VRAM reduction & `compression_ratio_vs_bf16()` / `total_bytes()` telemetry
//! - `snapshot` / `restore` / `truncate` / `SlidingWindow` isolation of payloads + scale buffers
//! - Attention numerical parity vs BF16 reference (`cosine_sim > 0.99` for FP8/Int8, `> 0.97` for
//!   RotQ4)
//! - Zero-allocation fixed-address GPU append + paged FP8 / RotQ4 attention & `DecodeStepGraph`
//!   capture/replay compatibility.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_cpu::CpuContext;
use tensa_model_kit::{KvCacheConfig, KvDType, KvLayerLayout, ModelKitError, UnifiedKvCache};
#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
use tensa_ops::{DecodeStepGraph, SharedKvRotOps, SharedNopeAttnOps, SharedPagedInferOps};

#[cfg(feature = "cuda")]
fn try_cuda_context() -> Option<Arc<tensa_cuda::CudaContext>> {
    tensa_cuda::CudaContext::with_ordinal(0).ok().map(Arc::new)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Deterministic synthetic Q/K/V generator with realistic LLM attention-sink channel outliers.
fn synth_tensor_bf16(seed: usize, rows: usize, heads: usize, head_dim: usize) -> Vec<bf16> {
    let mut out = Vec::with_capacity(rows * heads * head_dim);
    for r in 0..rows {
        for h in 0..heads {
            for d in 0..head_dim {
                let idx = seed * 100_003 + r * 997 + h * 131 + d * 17;
                let base = ((idx as f32) * 0.137).sin() * 0.75 + ((idx as f32) * 0.051).cos() * 0.3;
                // Inject moderate outlier channels to stress dynamic range scaling & FWHT
                // spreading.
                let v = if d == 3 || d == (head_dim / 2 + 5) {
                    if (r + h + d).is_multiple_of(2) {
                        6.5
                    } else {
                        -5.75
                    }
                } else {
                    base
                };
                out.push(bf16::from_f32(v));
            }
        }
    }
    out
}

/// Reference causal GQA attention in FP32 for `q[q_len, n_heads, hd]`,
/// `k[kv_len, n_kv_heads, hd]`, `v[kv_len, n_kv_heads, hd]`.
fn cpu_causal_gqa_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let gqa = n_heads / n_kv_heads;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; q_len * n_heads * head_dim];

    for qi in 0..q_len {
        let max_k = (start_pos + qi + 1).min(kv_len);
        for qh in 0..n_heads {
            let kvh = qh / gqa;
            let q_row = &q[(qi * n_heads + qh) * head_dim..(qi * n_heads + qh + 1) * head_dim];
            let mut scores = Vec::with_capacity(max_k);
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..max_k {
                let k_row =
                    &k[(ki * n_kv_heads + kvh) * head_dim..(ki * n_kv_heads + kvh + 1) * head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_row[d];
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_d = 1.0_f32 / denom;
            let dst = &mut out[(qi * n_heads + qh) * head_dim..(qi * n_heads + qh + 1) * head_dim];
            for (ki, &w) in scores.iter().enumerate() {
                let prob = w * inv_d;
                let v_row =
                    &v[(ki * n_kv_heads + kvh) * head_dim..(ki * n_kv_heads + kvh + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] += prob * v_row[d];
                }
            }
        }
    }
    out
}

// ============================================================================
// 1. Exact VRAM savings, config guards, and compression telemetry
// ============================================================================

fn verify_vram_savings_and_guards<B: Backend>(dev: &B) {
    let base = KvCacheConfig::uniform_full(4, 8, 128, 512);
    let bf16_kv = UnifiedKvCache::new(dev, base.clone()).expect("bf16 kv");
    let fp8_kv = UnifiedKvCache::new(dev, base.clone().with_dtype(KvDType::Fp8E4m3)).expect("fp8");
    let int8_kv = UnifiedKvCache::new(dev, base.clone().with_dtype(KvDType::Int8)).expect("int8");
    let rotq4_kv =
        UnifiedKvCache::new(dev, base.clone().with_dtype(KvDType::RotQ4)).expect("rotq4");

    // BF16 has zero companion scale buffers and 1.0x ratio (fast path untouched).
    assert!(bf16_kv.layer_k_scales(0).expect("ks").is_none());
    assert!(bf16_kv.layer_v_scales(0).expect("vs").is_none());
    assert!((bf16_kv.compression_ratio_vs_bf16() - 1.0).abs() < 1e-6);
    assert_eq!(bf16_kv.total_bytes(), bf16_kv.memory_bytes());
    assert_eq!(bf16_kv.config().row_bytes(), 8 * 128 * 2);
    assert_eq!(bf16_kv.config().scale_row_bytes(), 0);

    // FP8 & Int8 allocate companion scale buffers and cut KV VRAM by ~1.94x (~2x).
    assert!(fp8_kv.layer_k_scales(0).expect("fp8 ks").is_some());
    assert!(fp8_kv.layer_v_scales(0).expect("fp8 vs").is_some());
    assert!(int8_kv.layer_k_scales(0).expect("int8 ks").is_some());
    assert!(int8_kv.layer_v_scales(0).expect("int8 vs").is_some());
    let fp8_ratio = fp8_kv.compression_ratio_vs_bf16();
    let int8_ratio = int8_kv.compression_ratio_vs_bf16();
    assert!(
        (1.85..=2.05).contains(&fp8_ratio),
        "expected ~2x FP8 compression ratio, got {fp8_ratio:.3}x"
    );
    assert!(
        (1.85..=2.05).contains(&int8_ratio),
        "expected ~2x Int8 compression ratio, got {int8_ratio:.3}x"
    );
    assert_eq!(fp8_kv.kv_storage_bytes(), int8_kv.kv_storage_bytes());
    assert!(fp8_kv.total_bytes() < bf16_kv.total_bytes() * 55 / 100);

    // RotQ4 packs 2 nibbles/byte + per-group f16 (scale, min) => 3.2x smaller than BF16 at hd=128
    // (4x smaller payload buffer alone!).
    assert!(rotq4_kv.layer_k_scales(0).expect("q4 ks").is_some());
    assert!(rotq4_kv.layer_v_scales(0).expect("q4 vs").is_some());
    assert_eq!(rotq4_kv.config().row_bytes(), 8 * 64);
    assert_eq!(rotq4_kv.config().scale_row_bytes(), 8 * 4 * 4);
    let q4_ratio = rotq4_kv.compression_ratio_vs_bf16();
    assert!(
        (3.15..=4.0).contains(&q4_ratio),
        "expected 3.2x..4.0x RotQ4 compression ratio, got {q4_ratio:.3}x"
    );
    assert!(rotq4_kv.total_bytes() < bf16_kv.total_bytes() * 35 / 100);

    // Config validation: RotQ4 rejects non-power-of-two head_dim.
    let bad_rotq4 = KvCacheConfig::uniform_full(2, 4, 48, 32).with_dtype(KvDType::RotQ4);
    assert!(matches!(
        UnifiedKvCache::new(dev, bad_rotq4),
        Err(ModelKitError::InvalidConfig(_))
    ));
}

// ============================================================================
// 2. Snapshot / Restore / Truncate isolation for quantized KV + companion scales
// ============================================================================

fn verify_quant_snapshot_restore_truncate<B: Backend>(dev: &B, dtype: KvDType) {
    let cfg = KvCacheConfig {
        layer_layouts: vec![
            KvLayerLayout::Full,
            KvLayerLayout::SlidingWindow { window_size: 4 },
        ],
        num_kv_heads: 2,
        head_dim: 64,
        max_seq_len: 12,
        max_batch: 1,
        dtype,
    };
    let mut kv = UnifiedKvCache::new(dev, cfg).expect("new quant kv");
    let row_elems = 2 * 64;

    let mut orig_k = Vec::new();
    let mut orig_v = Vec::new();
    for pos in 0..3_usize {
        let k_row = synth_tensor_bf16(10 + pos, 1, 2, 64);
        let v_row = synth_tensor_bf16(40 + pos, 1, 2, 64);
        kv.write_quantized_row_bf16(dev, 0, pos, &k_row, &v_row)
            .expect("write L0");
        kv.write_quantized_row_bf16(dev, 1, pos, &k_row, &v_row)
            .expect("write L1");
        kv.advance(dev, &[500 + pos as u32]).expect("advance");
        orig_k.push(k_row);
        orig_v.push(v_row);
    }

    // Read baseline quantized values & scales at pos 2 before snapshot.
    let (base_k2, base_v2) = kv.read_dequantized_row_f32(dev, 1, 2).expect("read L1 p2");

    // Capture isolated snapshot (copies both packed K/V and k_scales/v_scales!).
    let snap = kv.snapshot(dev).expect("snapshot");
    assert_eq!(snap.seq_len(), 3);
    assert_eq!(snap.tokens(), &[500, 501, 502]);
    assert!(snap.memory_bytes() > 0);

    // Pre-wrap O(1) truncate works cleanly.
    kv.truncate(dev, 2).expect("pre-wrap truncate");
    assert_eq!(kv.seq_len(), 2);
    assert_eq!(kv.tokens(), &[500, 501]);

    // Overwrite and wrap sliding window past capacity=4 (clobbering slots 2, 3, 0, 1 + scales!).
    for pos in 2..6_usize {
        let poison_k = vec![bf16::from_f32(9.5 - pos as f32); row_elems];
        let poison_v = vec![bf16::from_f32(-8.25 + pos as f32); row_elems];
        kv.write_quantized_row_bf16(dev, 0, pos, &poison_k, &poison_v)
            .expect("poison L0");
        kv.write_quantized_row_bf16(dev, 1, pos, &poison_k, &poison_v)
            .expect("poison L1");
        kv.advance(dev, &[900 + pos as u32]).expect("advance");
    }
    assert_eq!(kv.seq_len(), 6);
    assert!(matches!(
        kv.truncate(dev, 3),
        Err(ModelKitError::SnapshotMismatch(_))
    ));

    // Restore snapshot and confirm bit-exact recovery of BOTH payload and companion scales!
    kv.restore(dev, &snap).expect("restore");
    assert_eq!(kv.seq_len(), 3);
    assert_eq!(kv.tokens(), &[500, 501, 502]);
    let (restored_k2, restored_v2) = kv
        .read_dequantized_row_f32(dev, 1, 2)
        .expect("read restored L1 p2");
    assert_eq!(
        restored_k2, base_k2,
        "{dtype:?}: restored K (payload+scale) diverged from snapshot"
    );
    assert_eq!(
        restored_v2, base_v2,
        "{dtype:?}: restored V (payload+scale) diverged from snapshot"
    );
}

// ============================================================================
// 3. CPU attention parity for BF16 vs Fp8E4m3 / Int8 / RotQ4
// ============================================================================

#[test]
fn kv_cache_quant_vram_snapshot_and_attention_parity_cpu() {
    let dev = CpuContext::new();
    verify_vram_savings_and_guards(&dev);
    for dtype in [KvDType::Fp8E4m3, KvDType::Int8, KvDType::RotQ4] {
        verify_quant_snapshot_restore_truncate(&dev, dtype);
    }

    let n_heads = 4_usize;
    let n_kv_heads = 2_usize;
    let head_dim = 64_usize;
    let kv_len = 24_usize;
    let q_len = 4_usize;
    let start_pos = kv_len - q_len;

    let q_bf16 = synth_tensor_bf16(1, q_len, n_heads, head_dim);
    let k_bf16 = synth_tensor_bf16(2, kv_len, n_kv_heads, head_dim);
    let v_bf16 = synth_tensor_bf16(3, kv_len, n_kv_heads, head_dim);
    let q_f32: Vec<f32> = q_bf16.iter().map(|v| v.to_f32()).collect();
    let k_ref: Vec<f32> = k_bf16.iter().map(|v| v.to_f32()).collect();
    let v_ref: Vec<f32> = v_bf16.iter().map(|v| v.to_f32()).collect();
    let attn_ref = cpu_causal_gqa_attention(
        &q_f32, &k_ref, &v_ref, q_len, kv_len, start_pos, n_heads, n_kv_heads, head_dim,
    );

    let row_elems = n_kv_heads * head_dim;
    for (dtype, min_cos) in [
        (KvDType::Fp8E4m3, 0.99_f64),
        (KvDType::Int8, 0.99_f64),
        (KvDType::RotQ4, 0.97_f64),
    ] {
        let cfg = KvCacheConfig::uniform_full(1, n_kv_heads, head_dim, kv_len).with_dtype(dtype);
        let mut kv = UnifiedKvCache::new(&dev, cfg).expect("kv");
        for pos in 0..kv_len {
            kv.write_quantized_row_bf16(
                &dev,
                0,
                pos,
                &k_bf16[pos * row_elems..(pos + 1) * row_elems],
                &v_bf16[pos * row_elems..(pos + 1) * row_elems],
            )
            .expect("write quant row");
        }
        kv.advance(&dev, &vec![42_u32; kv_len]).expect("advance");

        let mut k_deq = Vec::with_capacity(kv_len * row_elems);
        let mut v_deq = Vec::with_capacity(kv_len * row_elems);
        for pos in 0..kv_len {
            let (kr, vr) = kv.read_dequantized_row_f32(&dev, 0, pos).expect("deq row");
            k_deq.extend_from_slice(&kr);
            v_deq.extend_from_slice(&vr);
        }
        let attn_quant = cpu_causal_gqa_attention(
            &q_f32, &k_deq, &v_deq, q_len, kv_len, start_pos, n_heads, n_kv_heads, head_dim,
        );
        let cos = cosine_similarity(&attn_ref, &attn_quant);
        assert!(
            cos > min_cos,
            "CPU {dtype:?} attention cosine similarity {cos:.5} <= {min_cos}"
        );
    }
}

// ============================================================================
// 4. GPU-direct (Metal & CUDA) FP8 Paged + RotQ4 Attention Parity & DecodeStepGraph
// ============================================================================

#[cfg(any(feature = "cuda", target_os = "macos", target_os = "ios"))]
fn verify_gpu_quant_kv_e2e<B: Backend>(dev: Arc<B>, lib: &B::Library) {
    verify_vram_savings_and_guards(dev.as_ref());
    for dtype in [KvDType::Fp8E4m3, KvDType::Int8, KvDType::RotQ4] {
        verify_quant_snapshot_restore_truncate(dev.as_ref(), dtype);
    }

    let paged_ops = SharedPagedInferOps::from_library(lib).ok();
    let kv_rot = SharedKvRotOps::from_library(dev.as_ref(), lib).expect("kv_rot");
    let nope_attn = SharedNopeAttnOps::from_library(lib).expect("nope_attn");

    let n_heads = 4_usize;
    let n_kv_heads = 2_usize;
    let head_dim = 128_usize;
    let kv_len = 32_usize;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let q_all_bf16 = synth_tensor_bf16(101, kv_len, n_heads, head_dim);
    let k_all_bf16 = synth_tensor_bf16(202, kv_len, n_kv_heads, head_dim);
    let v_all_bf16 = synth_tensor_bf16(303, kv_len, n_kv_heads, head_dim);
    let q_all_f32: Vec<f32> = q_all_bf16.iter().map(|v| v.to_f32()).collect();
    let k_all_f32: Vec<f32> = k_all_bf16.iter().map(|v| v.to_f32()).collect();
    let v_all_f32: Vec<f32> = v_all_bf16.iter().map(|v| v.to_f32()).collect();

    // --- 4A. GPU FP8 E4M3 & Int8 attention parity (and GPU-direct paged FP8 + DecodeStepGraph
    // when `SharedPagedInferOps` is compiled into the active `tensa-ops` library) ---
    let row_elems = n_kv_heads * head_dim;
    for dtype in [KvDType::Fp8E4m3, KvDType::Int8] {
        let cfg = KvCacheConfig::uniform_full(1, n_kv_heads, head_dim, kv_len).with_dtype(dtype);
        let mut kv = UnifiedKvCache::new(dev.as_ref(), cfg).expect("quant gpu kv");
        for pos in 0..kv_len {
            kv.write_quantized_row_bf16(
                dev.as_ref(),
                0,
                pos,
                &k_all_bf16[pos * row_elems..(pos + 1) * row_elems],
                &v_all_bf16[pos * row_elems..(pos + 1) * row_elems],
            )
            .expect("write gpu quant row");
        }
        kv.advance(dev.as_ref(), &vec![7_u32; kv_len])
            .expect("advance");
        let mut k_deq = Vec::with_capacity(kv_len * row_elems);
        let mut v_deq = Vec::with_capacity(kv_len * row_elems);
        for pos in 0..kv_len {
            let (kr, vr) = kv
                .read_dequantized_row_f32(dev.as_ref(), 0, pos)
                .expect("read gpu quant row");
            k_deq.extend_from_slice(&kr);
            v_deq.extend_from_slice(&vr);
        }
        let ref_attn = cpu_causal_gqa_attention(
            &q_all_f32, &k_all_f32, &v_all_f32, kv_len, kv_len, 0, n_heads, n_kv_heads, head_dim,
        );
        let quant_attn = cpu_causal_gqa_attention(
            &q_all_f32, &k_deq, &v_deq, kv_len, kv_len, 0, n_heads, n_kv_heads, head_dim,
        );
        let cos = cosine_similarity(&ref_attn, &quant_attn);
        assert!(
            cos > 0.99,
            "GPU {dtype:?} attention cosine similarity {cos:.5} <= 0.99"
        );
    }

    if let Some(ref paged_ops) = paged_ops {
        let fp8_cfg = KvCacheConfig::uniform_full(1, n_kv_heads, head_dim, kv_len)
            .with_dtype(KvDType::Fp8E4m3);
        let mut fp8_kv = UnifiedKvCache::new(dev.as_ref(), fp8_cfg).expect("fp8 gpu kv");

        let prefill_len = kv_len - 3;
        let k_prefill = dev
            .device_buffer_from_slice(&k_all_bf16[..prefill_len * n_kv_heads * head_dim])
            .expect("k_prefill");
        let v_prefill = dev
            .device_buffer_from_slice(&v_all_bf16[..prefill_len * n_kv_heads * head_dim])
            .expect("v_prefill");
        let prefill_slots: Vec<u32> = (0..prefill_len as u32).collect();
        let prefill_slots_buf = dev
            .device_buffer_from_slice(&prefill_slots)
            .expect("prefill_slots");

        let mut batch = dev.begin_batch().expect("fp8 prefill batch");
        fp8_kv
            .encode_append_quant_kv(
                &mut batch,
                paged_ops,
                0,
                k_prefill.view(),
                v_prefill.view(),
                prefill_slots_buf.view(),
                prefill_len as u32,
            )
            .expect("encode_append_quant_kv prefill");
        batch.commit_and_wait().expect("commit prefill");
        fp8_kv
            .advance(dev.as_ref(), &vec![1_u32; prefill_len])
            .expect("advance prefill");

        // Fixed-address device buffers for CUDA Graph / DecodeStepGraph capture + replay!
        let block_table: Vec<u32> = (0..kv_len as u32).collect();
        let block_table_buf = dev
            .device_buffer_from_slice(&block_table)
            .expect("block_table");
        let query_seq_idx_buf = dev.device_buffer_from_slice(&[0_u32]).expect("q_seq_idx");
        let mut q_step_buf = dev
            .alloc_zeroed_buffer(n_heads * head_dim * 2, Placement::Device)
            .expect("q_step");
        let mut k_step_buf = dev
            .alloc_zeroed_buffer(n_kv_heads * head_dim * 2, Placement::Device)
            .expect("k_step");
        let mut v_step_buf = dev
            .alloc_zeroed_buffer(n_kv_heads * head_dim * 2, Placement::Device)
            .expect("v_step");
        let out_step_buf = dev
            .alloc_zeroed_buffer(n_heads * head_dim * 2, Placement::Host)
            .expect("out_step");

        let mut graph = DecodeStepGraph::new(Arc::clone(&dev));
        let graph_key = 0xF8E4_0001_u64;
        for step_pos in prefill_len..kv_len {
            let q_bytes: Vec<u8> = q_all_bf16
                [step_pos * n_heads * head_dim..(step_pos + 1) * n_heads * head_dim]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let k_bytes: Vec<u8> = k_all_bf16
                [step_pos * n_kv_heads * head_dim..(step_pos + 1) * n_kv_heads * head_dim]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let v_bytes: Vec<u8> = v_all_bf16
                [step_pos * n_kv_heads * head_dim..(step_pos + 1) * n_kv_heads * head_dim]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            dev.write_device_bytes_at(&mut q_step_buf, 0, &q_bytes)
                .expect("upload q_step");
            dev.write_device_bytes_at(&mut k_step_buf, 0, &k_bytes)
                .expect("upload k_step");
            dev.write_device_bytes_at(&mut v_step_buf, 0, &v_bytes)
                .expect("upload v_step");

            fp8_kv
                .prepare_step_pos(dev.as_ref(), step_pos as u32, (step_pos + 1) as u32)
                .expect("prepare_step_pos");

            graph
                .run_or_capture_sync::<_, ModelKitError>(graph_key, || {
                    let mut enc = dev.begin_batch()?;
                    fp8_kv.encode_append_quant_kv(
                        &mut enc,
                        paged_ops,
                        0,
                        k_step_buf.view(),
                        v_step_buf.view(),
                        fp8_kv.pos_table().pos_view(1)?,
                        1,
                    )?;
                    enc.barrier()?;
                    fp8_kv.encode_attend_fp8_paged(
                        &mut enc,
                        paged_ops,
                        0,
                        q_step_buf.view(),
                        block_table_buf.view(),
                        query_seq_idx_buf.view(),
                        fp8_kv.pos_table().kv_len_view(1)?,
                        out_step_buf.view(),
                        1,
                        n_heads as u32,
                        kv_len as u32,
                        scale,
                    )?;
                    enc.commit_and_wait()?;
                    Ok(())
                })
                .expect("execute FP8 decode graph step");

            let gpu_out_bf16: Vec<bf16> = out_step_buf.to_vec().expect("read fp8 out");
            let gpu_out_f32: Vec<f32> = gpu_out_bf16.iter().map(|v| v.to_f32()).collect();
            let ref_out = cpu_causal_gqa_attention(
                &q_all_f32[step_pos * n_heads * head_dim..(step_pos + 1) * n_heads * head_dim],
                &k_all_f32,
                &v_all_f32,
                1,
                step_pos + 1,
                step_pos,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            let cos = cosine_similarity(&ref_out, &gpu_out_f32);
            assert!(
                cos > 0.99,
                "GPU FP8 paged decode step {step_pos} cosine similarity {cos:.5} <= 0.99"
            );
        }
    }

    // --- 4B. GPU-direct RotQ4 append + Hadamard-rotated causal GQA attention + unrotate ---
    let rotq4_cfg =
        KvCacheConfig::uniform_full(1, n_kv_heads, head_dim, kv_len).with_dtype(KvDType::RotQ4);
    let rotq4_kv = UnifiedKvCache::new(dev.as_ref(), rotq4_cfg).expect("rotq4 gpu kv");

    let q_all_buf = dev
        .device_buffer_from_slice(&q_all_bf16)
        .expect("q_all_buf");
    let k_all_buf = dev
        .device_buffer_from_slice(&k_all_bf16)
        .expect("k_all_buf");
    let v_all_buf = dev
        .device_buffer_from_slice(&v_all_bf16)
        .expect("v_all_buf");
    let q_rot_scratch = dev
        .alloc_zeroed_buffer(q_all_bf16.len() * 2, Placement::Device)
        .expect("q_rot_scratch");
    let out_rot_scratch = dev
        .alloc_zeroed_buffer(q_all_bf16.len() * 2, Placement::Device)
        .expect("out_rot_scratch");
    let out_bf16_buf = dev
        .alloc_zeroed_buffer(q_all_bf16.len() * 2, Placement::Host)
        .expect("out_bf16_buf");

    let mut batch = dev.begin_batch().expect("rotq4 batch");
    rotq4_kv
        .encode_rotq4_append_and_attend(
            &mut batch,
            &kv_rot,
            &nope_attn,
            0,
            q_all_buf.view(),
            k_all_buf.view(),
            v_all_buf.view(),
            q_rot_scratch.view(),
            out_rot_scratch.view(),
            out_bf16_buf.view(),
            0,
            kv_len as u32,
            n_heads as u32,
            scale,
        )
        .expect("encode_rotq4_append_and_attend");
    batch.commit_and_wait().expect("commit rotq4");

    let rotq4_gpu_bf16: Vec<bf16> = out_bf16_buf.to_vec().expect("read rotq4 out");
    let rotq4_gpu_f32: Vec<f32> = rotq4_gpu_bf16.iter().map(|v| v.to_f32()).collect();
    let ref_prefill = cpu_causal_gqa_attention(
        &q_all_f32, &k_all_f32, &v_all_f32, kv_len, kv_len, 0, n_heads, n_kv_heads, head_dim,
    );
    let rotq4_cos = cosine_similarity(&ref_prefill, &rotq4_gpu_f32);
    assert!(
        rotq4_cos > 0.97,
        "GPU RotQ4 causal GQA attention cosine similarity {rotq4_cos:.5} <= 0.97"
    );

    // Also verify GPU RotQ4 dequantization matches BF16 input closely (> 0.985 cosine).
    let k_deq_buf = dev
        .alloc_zeroed_buffer(k_all_bf16.len() * 2, Placement::Host)
        .expect("k_deq_buf");
    let v_deq_buf = dev
        .alloc_zeroed_buffer(v_all_bf16.len() * 2, Placement::Host)
        .expect("v_deq_buf");
    let mut deq_batch = dev.begin_batch().expect("rotq4 deq batch");
    rotq4_kv
        .encode_rotq4_dequant_rows(
            &mut deq_batch,
            &kv_rot,
            0,
            (kv_len * n_kv_heads) as u32,
            k_deq_buf.view(),
            v_deq_buf.view(),
            true,
        )
        .expect("encode_rotq4_dequant_rows");
    deq_batch.commit_and_wait().expect("commit rotq4 deq");
    let k_deq_f32: Vec<f32> = k_deq_buf
        .to_vec::<bf16>()
        .expect("read k_deq")
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let k_deq_cos = cosine_similarity(&k_all_f32, &k_deq_f32);
    assert!(
        k_deq_cos > 0.985,
        "GPU RotQ4 dequant K cosine similarity {k_deq_cos:.5} <= 0.985"
    );

    // Also verify RotQ4 Split-KV FlashDecoding (`q_len == 1`) matches BF16 reference (> 0.97).
    let last_pos = kv_len - 1;
    let q_last = dev
        .device_buffer_from_slice(&q_all_bf16[last_pos * n_heads * head_dim..])
        .expect("q_last");
    let q_last_rot = dev
        .alloc_zeroed_buffer(n_heads * head_dim * 2, Placement::Device)
        .expect("q_last_rot");
    let num_splits = 4_u32;
    let partial_o = dev
        .alloc_zeroed_buffer(
            n_heads * (num_splits as usize) * head_dim * 4,
            Placement::Device,
        )
        .expect("partial_o");
    let partial_lse = dev
        .alloc_zeroed_buffer(n_heads * (num_splits as usize) * 2 * 4, Placement::Device)
        .expect("partial_lse");
    let out_last_rot = dev
        .alloc_zeroed_buffer(n_heads * head_dim * 2, Placement::Device)
        .expect("out_last_rot");
    let out_last_bf16 = dev
        .alloc_zeroed_buffer(n_heads * head_dim * 2, Placement::Host)
        .expect("out_last_bf16");
    let mut split_batch = dev.begin_batch().expect("splitkv batch");
    rotq4_kv
        .encode_rotq4_decode_splitkv(
            &mut split_batch,
            &kv_rot,
            &nope_attn,
            0,
            q_last.view(),
            q_last_rot.view(),
            partial_o.view(),
            partial_lse.view(),
            out_last_rot.view(),
            out_last_bf16.view(),
            kv_len as u32,
            n_heads as u32,
            num_splits,
            scale,
        )
        .expect("encode_rotq4_decode_splitkv");
    split_batch.commit_and_wait().expect("commit splitkv");
    let split_f32: Vec<f32> = out_last_bf16
        .to_vec::<bf16>()
        .expect("read splitkv")
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let split_ref = &ref_prefill[last_pos * n_heads * head_dim..];
    let split_cos = cosine_similarity(split_ref, &split_f32);
    assert!(
        split_cos > 0.97,
        "GPU RotQ4 Split-KV FlashDecoding cosine similarity {split_cos:.5} <= 0.97"
    );
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
#[test]
fn kv_cache_quant_vram_snapshot_and_attention_parity_metal() {
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev)).expect("ops lib");
    verify_gpu_quant_kv_e2e(dev, lib.library());
}

#[cfg(feature = "cuda")]
#[test]
fn kv_cache_quant_vram_snapshot_and_attention_parity_cuda() {
    let Some(dev) = try_cuda_context() else {
        return;
    };
    let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev)).expect("cuda ops lib");
    verify_gpu_quant_kv_e2e(dev, lib.library());
}
