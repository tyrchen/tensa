//! Strictly orthogonal numerical, Split-RoPE invariance, dual-stream isolation, ConvRot INT8 vs
//! BF16 error budget, and poison E2E suite for `ltx-dit` (`clade:VP-50`, Domain D54).
//!
//! Zero overlap with `ltx_dit_e2e.rs`: covers 3D/1D Split-RoPE norm conservation & relative-shift
//! invariance up to `pos = 4096`, `AdaLayerNormSingle` extreme sigma / odd-dim / Lipschitz
//! stability, `FrameConditioningTimestep` edge cases, corrupt JSON/prefix matrices, and (on macOS
//! Metal) bidirectional AV cross-attention coupling, 15-cycle `DitWorkspace` reuse determinism,
//! ConvRot INT8 vs BF16 dense equivalence budget, prime token counts (`1, 3, 7, 17, 33`), sigma
//! boundary smoothness, and connector padding-order invariance.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

use std::{
    collections::{BTreeMap, HashMap},
    fs,
};

use tempfile::tempdir;
use tensa_ltx::{
    core::{
        AudioLatentShape, AudioPatchifier, VideoLatentShape, VideoPatchifier,
        precompute_1d_split_rope, precompute_3d_split_rope,
    },
    dit::{
        DitError, FrameConditioningTimestep, LtxDitConfig,
        adaln::{AdaLayerNormSingle, pack_mod_vec, sinusoidal_timestep_embedding},
    },
    metal_runtime::SafetensorsReader,
};

fn write_st(
    path: &std::path::Path,
    metadata: Option<serde_json::Value>,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut header = BTreeMap::new();
    if let Some(m) = metadata {
        header.insert("__metadata__".to_owned(), m);
    }
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let hdr_bytes = serde_json::to_vec(&header).expect("hdr");
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out).expect("write");
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn apply_split_rope_cpu(x: &[f64], cos: &[f32], sin: &[f32]) -> Vec<f64> {
    let half = x.len() / 2;
    let mut out = vec![0.0f64; x.len()];
    for i in 0..half {
        let a = x[i];
        let b = x[half + i];
        let c = f64::from(cos[i]);
        let s = f64::from(sin[i]);
        out[i] = a * c - b * s;
        out[half + i] = b * c + a * s;
    }
    out
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

// ============================================================================
// Cross-Platform CPU Tests (15 tests)
// ============================================================================

#[test]
fn dit_num_3d_split_rope_norm_conservation_up_to_pos_4096() {
    let positions: Vec<[f64; 3]> = [
        [0.0, 0.0, 0.0],
        [0.5, 32.0, 64.0],
        [10.0, 1024.0, 1024.0],
        [20.0, 2048.0, 2048.0],
        [40.0, 3072.0, 4096.0],
        [4096.0, 4096.0, 4096.0],
    ]
    .to_vec();
    let rope = precompute_3d_split_rope(&positions, 10_000.0, [20.0, 2048.0, 2048.0], 256)
        .expect("3d rope up to 4096");
    assert_eq!((rope.seq_len, rope.half_dim), (positions.len(), 128));
    for i in 0..rope.cos.len() {
        let c = rope.cos[i];
        let s = rope.sin[i];
        assert!(c.is_finite() && s.is_finite());
        let norm2 = c * c + s * s;
        assert!((norm2 - 1.0).abs() < 1e-5, "norm2={norm2} at idx {i}");
    }
}

#[test]
fn dit_num_1d_split_rope_norm_conservation_up_to_pos_4096() {
    let positions: Vec<f64> = (0..=4096).step_by(17).map(|p| p as f64).collect();
    for max_pos in [20.0f64, 4096.0] {
        let rope = precompute_1d_split_rope(&positions, 10_000.0, max_pos, 128).expect("1d rope");
        assert_eq!((rope.seq_len, rope.half_dim), (positions.len(), 64));
        for i in 0..rope.cos.len() {
            let n2 = rope.cos[i].powi(2) + rope.sin[i].powi(2);
            assert!((n2 - 1.0).abs() < 1e-5, "max_pos={max_pos} idx={i} n2={n2}");
        }
    }
}

#[test]
fn dit_num_3d_split_rope_relative_shift_invariance() {
    let dim = 64usize;
    let half = dim / 2;
    let max_pos = [20.0, 2048.0, 2048.0];
    let p1 = [1.25, 160.0, 320.0];
    let p2 = [4.75, 640.0, 960.0];
    let delta = [3.5, 480.0, 512.0];
    let p1s = [p1[0] + delta[0], p1[1] + delta[1], p1[2] + delta[2]];
    let p2s = [p2[0] + delta[0], p2[1] + delta[1], p2[2] + delta[2]];

    let rope = precompute_3d_split_rope(&[p1, p2, p1s, p2s], 10_000.0, max_pos, dim).expect("rope");
    let q: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.37).sin()).collect();
    let k: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.53).cos()).collect();

    let q1 = apply_split_rope_cpu(&q, &rope.cos[0..half], &rope.sin[0..half]);
    let k2 = apply_split_rope_cpu(&k, &rope.cos[half..2 * half], &rope.sin[half..2 * half]);
    let q1s = apply_split_rope_cpu(
        &q,
        &rope.cos[2 * half..3 * half],
        &rope.sin[2 * half..3 * half],
    );
    let k2s = apply_split_rope_cpu(
        &k,
        &rope.cos[3 * half..4 * half],
        &rope.sin[3 * half..4 * half],
    );

    let d_orig = dot_f64(&q1, &k2);
    let d_shift = dot_f64(&q1s, &k2s);
    assert!(
        (d_orig - d_shift).abs() < 1e-4,
        "3D Split-RoPE relative-shift invariance broken: orig={d_orig}, shifted={d_shift}"
    );
    // Euclidean norm of rotated q must equal norm of unrotated q.
    assert!((dot_f64(&q1, &q1) - dot_f64(&q, &q)).abs() < 1e-4);
}

#[test]
fn dit_num_1d_split_rope_relative_shift_invariance_up_to_4096() {
    let dim = 64usize;
    let half = dim / 2;
    let q: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.29).sin()).collect();
    let k: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.41).cos()).collect();

    for &(p1, p2, delta) in &[(10.0, 27.0, 500.0), (0.0, 128.0, 3968.0)] {
        let rope =
            precompute_1d_split_rope(&[p1, p2, p1 + delta, p2 + delta], 10_000.0, 4096.0, dim)
                .expect("1d");
        let q1 = apply_split_rope_cpu(&q, &rope.cos[0..half], &rope.sin[0..half]);
        let k2 = apply_split_rope_cpu(&k, &rope.cos[half..2 * half], &rope.sin[half..2 * half]);
        let q1s = apply_split_rope_cpu(
            &q,
            &rope.cos[2 * half..3 * half],
            &rope.sin[2 * half..3 * half],
        );
        let k2s = apply_split_rope_cpu(
            &k,
            &rope.cos[3 * half..4 * half],
            &rope.sin[3 * half..4 * half],
        );
        assert!(
            (dot_f64(&q1, &k2) - dot_f64(&q1s, &k2s)).abs() < 1e-3,
            "1D Split-RoPE shift invariance broken for ({p1}, {p2}, +{delta})"
        );
    }
}

#[test]
fn dit_num_3d_split_rope_padding_residue_classes_and_error_matrix() {
    // half_dim % 3 in {0, 1, 2} -> leading identity pad slots == 0, 1, 2.
    for (inner_dim, expected_pad) in [(12usize, 0usize), (14, 1), (16, 2), (4096, 2)] {
        let rope = precompute_3d_split_rope(
            &[[2.5, 100.0, 200.0]],
            10_000.0,
            [20.0, 2048.0, 2048.0],
            inner_dim,
        )
        .expect("valid");
        for i in 0..expected_pad {
            assert_eq!(rope.cos[i], 1.0);
            assert_eq!(rope.sin[i], 0.0);
        }
    }

    // Adversarial rejections.
    assert!(precompute_3d_split_rope(&[[1.0, 1.0, 1.0]], 1.0, [20.0, 2048.0, 2048.0], 64).is_err());
    assert!(
        precompute_3d_split_rope(&[[1.0, 1.0, 1.0]], -100.0, [20.0, 2048.0, 2048.0], 64).is_err()
    );
    assert!(
        precompute_3d_split_rope(
            &[[1.0, 1.0, 1.0]],
            f64::INFINITY,
            [20.0, 2048.0, 2048.0],
            64
        )
        .is_err()
    );
    assert!(
        precompute_3d_split_rope(&[[1.0, 1.0, 1.0]], 10_000.0, [20.0, f64::NAN, 2048.0], 64)
            .is_err()
    );
    assert!(
        precompute_3d_split_rope(&[[1.0, 1.0, 1.0]], 10_000.0, [20.0, 2048.0, -1.0], 64).is_err()
    );
    assert!(precompute_1d_split_rope(&[1.0], f64::NAN, 20.0, 64).is_err());
    assert!(precompute_1d_split_rope(&[1.0], 10_000.0, f64::INFINITY, 64).is_err());
}

#[test]
fn dit_num_sinusoidal_timestep_extreme_sigmas_and_odd_dims() {
    for &dim in &[0usize, 1, 3, 5, 17, 255, 257] {
        for &t in &[-1e6_f64, -1e-9, 0.0, 1e-9, 1000.0, 1e6, 1e9] {
            let emb = sinusoidal_timestep_embedding(t, dim);
            assert_eq!(emb.len(), dim);
            assert!(emb.iter().all(|v| v.is_finite()), "dim={dim}, t={t}");
            let half = dim / 2;
            for i in 0..half {
                let n2 = emb[i].powi(2) + emb[i + half].powi(2);
                assert!((n2 - 1.0).abs() < 1e-5, "dim={dim}, t={t}, i={i}, n2={n2}");
            }
            if dim % 2 == 1 {
                assert_eq!(emb[dim - 1], 0.0, "odd trailing slot must be 0");
            }
        }
    }
}

#[test]
fn dit_num_adaln_extreme_sigma_stability_and_lipschitz_smoothness() {
    let dir = tempdir().expect("dir");
    let path = dir.path().join("adaln_ext.safetensors");
    let w1: Vec<f32> = (0..16 * 16)
        .map(|i| ((i as f32) * 0.13).sin() * 0.25)
        .collect();
    let w2: Vec<f32> = (0..16 * 16)
        .map(|i| ((i as f32) * 0.17).cos() * 0.25)
        .collect();
    let wo: Vec<f32> = (0..48 * 16)
        .map(|i| ((i as f32) * 0.19).sin() * 0.25)
        .collect();
    write_st(
        &path,
        None,
        &[
            (
                "a.emb.timestep_embedder.linear_1.weight",
                "F32",
                vec![16, 16],
                f32_bytes(&w1),
            ),
            (
                "a.emb.timestep_embedder.linear_2.weight",
                "F32",
                vec![16, 16],
                f32_bytes(&w2),
            ),
            ("a.linear.weight", "F32", vec![48, 16], f32_bytes(&wo)),
        ],
    );
    let reader = SafetensorsReader::open_file(&path).expect("open");
    let adaln = AdaLayerNormSingle::load(&reader, "a").expect("load");

    for &t in &[0.0f64, 1e-9, 1e-5, 0.5, 500.0, 1000.0, 1e6, -1e4] {
        let (p, e) = adaln.forward(t);
        assert!(p.iter().all(|v| v.is_finite()), "proj non-finite at t={t}");
        assert!(e.iter().all(|v| v.is_finite()), "emb non-finite at t={t}");
    }

    // Smoothness check: tiny perturbation dt = 1e-4 produces tiny output change.
    let (p0, _) = adaln.forward(500.0);
    let (p1, _) = adaln.forward(500.0001);
    let max_d = p0
        .iter()
        .zip(p1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-2, "AdaLN non-smooth near t=500: max_d={max_d}");
}

#[test]
fn dit_num_adaln_odd_input_dim_and_zero_weight_stability() {
    let dir = tempdir().expect("dir");
    let path = dir.path().join("adaln_odd.safetensors");
    // Odd in_dim = 17, zero weights, explicit bias -> must return exact bias with zero NaN.
    let bias_out: Vec<f32> = (0..15).map(|i| (i as f32) * 0.25 - 1.5).collect();
    write_st(
        &path,
        None,
        &[
            (
                "a.emb.timestep_embedder.linear_1.weight",
                "F32",
                vec![5, 17],
                f32_bytes(&[0.0; 85]),
            ),
            (
                "a.emb.timestep_embedder.linear_2.weight",
                "F32",
                vec![5, 5],
                f32_bytes(&[0.0; 25]),
            ),
            ("a.linear.weight", "F32", vec![15, 5], f32_bytes(&[0.0; 75])),
            ("a.linear.bias", "F32", vec![15], f32_bytes(&bias_out)),
        ],
    );
    let reader = SafetensorsReader::open_file(&path).expect("open");
    let adaln = AdaLayerNormSingle::load(&reader, "a").expect("load");
    let (proj, emb) = adaln.forward(999.0);
    assert_eq!(emb, vec![0.0; 5]);
    assert_eq!(proj, bias_out);
}

#[test]
fn dit_num_adaln_load_poison_prefix_and_rank_matrix() {
    let dir = tempdir().expect("dir");

    // 1. Bias only (no weight).
    let p1 = dir.path().join("bias_only.st");
    write_st(
        &p1,
        None,
        &[(
            "a.emb.timestep_embedder.linear_1.bias",
            "F32",
            vec![4],
            f32_bytes(&[0.0; 4]),
        )],
    );
    let r1 = SafetensorsReader::open_file(&p1).expect("open");
    assert!(matches!(
        AdaLayerNormSingle::load(&r1, "a"),
        Err(DitError::Config(_))
    ));

    // 2. 1D weight on out linear.
    let p2 = dir.path().join("out_1d.st");
    write_st(
        &p2,
        None,
        &[
            (
                "a.emb.timestep_embedder.linear_1.weight",
                "F32",
                vec![4, 8],
                f32_bytes(&[0.0; 32]),
            ),
            (
                "a.emb.timestep_embedder.linear_2.weight",
                "F32",
                vec![4, 4],
                f32_bytes(&[0.0; 16]),
            ),
            ("a.linear.weight", "F32", vec![12], f32_bytes(&[0.0; 12])),
        ],
    );
    let r2 = SafetensorsReader::open_file(&p2).expect("open");
    assert!(matches!(
        AdaLayerNormSingle::load(&r2, "a"),
        Err(DitError::Config(_))
    ));
}

#[test]
fn dit_num_pack_mod_vec_extreme_bf16_saturation_and_zero_dim() {
    let mut pack = Vec::new();
    assert_eq!(pack_mod_vec(&mut pack, &[], &[], 0, 0), 0);
    assert!(pack.is_empty());

    let table = [30_000.0f32, -30_000.0, 1e-35, -1e-35];
    let ada = [500.0f32, -500.0, 1e-35, -1e-35];
    let off = pack_mod_vec(&mut pack, &table, &ada, 0, 4);
    assert_eq!(off, 0);
    assert!(pack.iter().all(|v| v.to_f32().is_finite()));

    let mut pack_swapped = Vec::new();
    pack_mod_vec(&mut pack_swapped, &ada, &table, 0, 4);
    assert_eq!(pack, pack_swapped, "table + ada must be commutative");
}

#[test]
fn dit_num_frame_conditioning_timestep_edge_cases() {
    let cases = [
        FrameConditioningTimestep {
            first_frame: false,
            last_frame: false,
            cond_sigma: 0.0,
        },
        FrameConditioningTimestep {
            first_frame: true,
            last_frame: false,
            cond_sigma: 1.0,
        },
        FrameConditioningTimestep {
            first_frame: false,
            last_frame: true,
            cond_sigma: 1e-9,
        },
        FrameConditioningTimestep {
            first_frame: true,
            last_frame: true,
            cond_sigma: 0.5,
        },
    ];
    for i in 0..cases.len() {
        let c = cases[i];
        assert_eq!(c, cases[i]);
        for j in (i + 1)..cases.len() {
            assert_ne!(cases[i], cases[j]);
        }
    }
}

#[test]
fn dit_num_config_corrupt_json_and_adversarial_metadata_matrix() {
    let bad_vals: Vec<serde_json::Value> = vec![
        serde_json::Value::Null,
        serde_json::json!(["not-a-usize"]),
        serde_json::Value::String(String::new()),
        serde_json::Value::String("{truncated".to_owned()),
        serde_json::json!({"num_layers": -1}),
        serde_json::json!({"norm_eps": "not-a-float"}),
        serde_json::json!({"transformer": "not-an-object"}),
        serde_json::json!({"transformer": null}),
    ];
    for val in bad_vals {
        let mut meta = HashMap::new();
        meta.insert("config".to_owned(), val.clone());
        assert!(
            matches!(
                LtxDitConfig::from_safetensors_metadata(&meta),
                Err(DitError::Config(_))
            ),
            "expected Config error for {val}"
        );
    }

    // Extra unknown fields must be tolerated cleanly (forward-compatible checkpoint metadata).
    let mut meta = HashMap::new();
    meta.insert(
        "config".to_owned(),
        serde_json::json!({"transformer": {"num_layers": 2, "future_experimental_flag": true}}),
    );
    let cfg = LtxDitConfig::from_safetensors_metadata(&meta).expect("tolerate extra fields");
    assert_eq!(cfg.num_layers, 2);
}

#[test]
fn dit_num_config_extreme_asymmetric_dims_and_non_gated() {
    let mut meta = HashMap::new();
    meta.insert(
        "config".to_owned(),
        serde_json::json!({
            "num_attention_heads": 6,
            "attention_head_dim": 64,
            "audio_num_attention_heads": 2,
            "audio_attention_head_dim": 16,
            "apply_gated_attention": false,
            "cross_attention_adaln": false,
            "connector_num_learnable_registers": 0
        }),
    );
    let cfg = LtxDitConfig::from_safetensors_metadata(&meta).expect("asym");
    assert_eq!(cfg.video_dim(), 384);
    assert_eq!(cfg.audio_dim(), 32);
    assert_ne!(cfg.video_dim(), cfg.audio_dim());
    assert_eq!(cfg.connector_num_learnable_registers, 0);
}

#[test]
fn dit_num_patchifier_nonstandard_fps_and_prime_shapes() {
    for fps in [1.0f64, 12.0, 23.976, 60.0] {
        for &(f, h, w) in &[(1usize, 1usize, 1usize), (3, 5, 7), (7, 11, 13)] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 8,
                frames: f,
                height: h,
                width: w,
            };
            let pos = VideoPatchifier::new(fps).build_positions(shape);
            assert_eq!(pos.len(), f * h * w);
            assert!(pos.windows(2).all(|pair| pair[1][0] >= pair[0][0]));
        }
    }
    let a_pos = AudioPatchifier::default().build_positions(AudioLatentShape {
        batch: 1,
        channels: 8,
        frames: 17,
        mel_bins: 16,
    });
    assert_eq!(a_pos.len(), 17);
    assert!(a_pos.windows(2).all(|w| w[1] > w[0]));
}

#[test]
fn dit_num_1d_rope_antisymmetry_and_zero_seq_len() {
    let empty = precompute_1d_split_rope(&[], 10_000.0, 20.0, 64).expect("empty");
    assert_eq!(empty.seq_len, 0);
    assert!(empty.cos.is_empty() && empty.sin.is_empty());

    // Around max_pos / 2 = 2048.0, scaled(max - p) == -scaled(p) -> cos even, sin odd.
    let rope =
        precompute_1d_split_rope(&[123.0, 4096.0 - 123.0], 10_000.0, 4096.0, 64).expect("sym");
    for k in 0..32 {
        assert!((rope.cos[k] - rope.cos[32 + k]).abs() < 1e-5);
        assert!((rope.sin[k] + rope.sin[32 + k]).abs() < 1e-5);
    }
}

// ============================================================================
// macOS Metal E2E Tests (15 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        fs,
        path::PathBuf,
        sync::{Arc, Mutex, OnceLock},
    };

    use half::bf16;
    use tempfile::TempDir;
    use tensa_ltx::{
        core::{AudioLatentShape, VideoLatentShape},
        dit::{Embeddings1DConnector, FrameConditioningTimestep, LtxDitModel},
        metal_runtime::{MetalContext, MetalOps, SafetensorsReader},
    };

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xd, yd) = (f64::from(x), f64::from(y));
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    fn cpu_fwht_block(data: &mut [f64], group_size: usize) {
        let inv_sqrt = 1.0 / (group_size as f64).sqrt();
        let is_pow4 =
            group_size >= 4 && group_size.is_power_of_two() && (group_size & 0x5555_5555) != 0;
        for chunk in data.chunks_exact_mut(group_size) {
            if is_pow4 {
                let mut stride = 1;
                while stride < group_size {
                    for base in (0..group_size).step_by(stride * 4) {
                        for off in 0..stride {
                            let a = chunk[base + off];
                            let b = chunk[base + off + stride];
                            let c = chunk[base + off + 2 * stride];
                            let d = chunk[base + off + 3 * stride];
                            let s = (a + b) + (c + d);
                            chunk[base + off] = s - 2.0 * d;
                            chunk[base + off + stride] = s - 2.0 * c;
                            chunk[base + off + 2 * stride] = s - 2.0 * b;
                            chunk[base + off + 3 * stride] = s - 2.0 * a;
                        }
                    }
                    stride <<= 2;
                }
            } else {
                let mut stride = 1;
                while stride < group_size {
                    for base in (0..group_size).step_by(stride * 2) {
                        for off in 0..stride {
                            let a = chunk[base + off];
                            let b = chunk[base + off + stride];
                            chunk[base + off] = a + b;
                            chunk[base + off + stride] = a - b;
                        }
                    }
                    stride <<= 1;
                }
            }
            for v in chunk.iter_mut() {
                *v *= inv_sqrt;
            }
        }
    }

    struct StWriter {
        payload: Vec<u8>,
        header: BTreeMap<String, serde_json::Value>,
    }
    impl StWriter {
        fn new() -> Self {
            Self {
                payload: Vec::new(),
                header: BTreeMap::new(),
            }
        }
        fn set_meta(&mut self, meta: serde_json::Value) {
            self.header.insert("__metadata__".to_owned(), meta);
        }
        fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
            let start = self.payload.len();
            self.payload.extend_from_slice(&bytes);
            let end = self.payload.len();
            self.header.insert(
                name.to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        /// Adds a linear layer whose exact unrotated weights are deterministic from `seed`;
        /// when `convrot == true` and `in_f % 64 == 0`, applies exact offline FWHT + per-row INT8
        /// quantization so BF16 and ConvRot checkpoints represent the SAME mathematical operator!
        fn add_linear_matched(
            &mut self,
            prefix: &str,
            out_f: usize,
            in_f: usize,
            seed: usize,
            convrot: bool,
        ) {
            let w_f32: Vec<f32> = (0..out_f * in_f)
                .map(|i| (((i * 7 + seed * 13) as f32) * 0.17).sin() * 0.08)
                .collect();
            if convrot && in_f.is_multiple_of(64) {
                let mut w_rot: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
                for row in w_rot.chunks_exact_mut(in_f) {
                    cpu_fwht_block(row, 64);
                }
                let mut w_i8 = vec![0u8; out_f * in_f];
                let mut scales = vec![0.0f32; out_f];
                for r in 0..out_f {
                    let row = &w_rot[r * in_f..(r + 1) * in_f];
                    let max_abs = row.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-8);
                    let sc = (max_abs / 127.0) as f32;
                    scales[r] = sc;
                    for c in 0..in_f {
                        #[allow(clippy::cast_possible_truncation)]
                        let q = (row[c] / f64::from(sc)).round().clamp(-127.0, 127.0) as i8;
                        w_i8[r * in_f + c] = q as u8;
                    }
                }
                let cq = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#
                    .to_vec();
                self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w_i8);
                self.add(
                    &format!("{prefix}.weight_scale"),
                    "F32",
                    vec![out_f, 1],
                    f32_bytes(&scales),
                );
                self.add(&format!("{prefix}.comfy_quant"), "U8", vec![cq.len()], cq);
            } else {
                self.add(
                    &format!("{prefix}.weight"),
                    "BF16",
                    vec![out_f, in_f],
                    bf16_bytes(&w_f32),
                );
            }
            let b: Vec<f32> = (0..out_f)
                .map(|i| (((i + seed) as f32) * 0.11).cos() * 0.01)
                .collect();
            self.add(
                &format!("{prefix}.bias"),
                "BF16",
                vec![out_f],
                bf16_bytes(&b),
            );
        }
        fn add_adaln(
            &mut self,
            prefix: &str,
            in_dim: usize,
            hidden: usize,
            out_dim: usize,
            seed: usize,
        ) {
            let w1: Vec<f32> = (0..hidden * in_dim)
                .map(|i| (((i + seed) as f32) * 0.21).sin() * 0.08)
                .collect();
            let w2: Vec<f32> = (0..hidden * hidden)
                .map(|i| (((i + seed) as f32) * 0.19).cos() * 0.08)
                .collect();
            let wo: Vec<f32> = (0..out_dim * hidden)
                .map(|i| (((i + seed) as f32) * 0.23).sin() * 0.08)
                .collect();
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_1.weight"),
                "F32",
                vec![hidden, in_dim],
                f32_bytes(&w1),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_1.bias"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![0.02; hidden]),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_2.weight"),
                "F32",
                vec![hidden, hidden],
                f32_bytes(&w2),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_2.bias"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![-0.01; hidden]),
            );
            self.add(
                &format!("{prefix}.linear.weight"),
                "F32",
                vec![out_dim, hidden],
                f32_bytes(&wo),
            );
            self.add(
                &format!("{prefix}.linear.bias"),
                "F32",
                vec![out_dim],
                f32_bytes(&vec![0.01; out_dim]),
            );
        }
        #[allow(clippy::too_many_arguments)]
        fn add_attn(
            &mut self,
            prefix: &str,
            q_in: usize,
            kv_in: usize,
            inner: usize,
            out_dim: usize,
            heads: usize,
            convrot: bool,
            seed: usize,
        ) {
            self.add_linear_matched(&format!("{prefix}.to_q"), inner, q_in, seed + 1, convrot);
            self.add_linear_matched(&format!("{prefix}.to_k"), inner, kv_in, seed + 2, convrot);
            self.add_linear_matched(&format!("{prefix}.to_v"), inner, kv_in, seed + 3, convrot);
            self.add_linear_matched(
                &format!("{prefix}.to_out.0"),
                out_dim,
                inner,
                seed + 4,
                convrot,
            );
            self.add(
                &format!("{prefix}.q_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            self.add(
                &format!("{prefix}.k_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            self.add_linear_matched(
                &format!("{prefix}.to_gate_logits"),
                heads,
                q_in,
                seed + 5,
                false,
            );
        }
        fn finish(&self, path: &std::path::Path) {
            let hdr_json = serde_json::to_vec(&self.header).expect("hdr");
            let mut out = Vec::with_capacity(8 + hdr_json.len() + self.payload.len());
            out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
            out.extend_from_slice(&hdr_json);
            out.extend_from_slice(&self.payload);
            fs::write(path, out).expect("write");
        }
    }

    fn write_dit(dir: &TempDir, name: &str, convrot: bool, with_kf_emb: bool) -> PathBuf {
        let (v_heads, v_hd, v_dim) = (4usize, 32usize, 128usize);
        let (a_heads, a_hd, a_dim) = (2usize, 32usize, 64usize);
        let (lat_ch, num_regs) = (8usize, 4usize);
        let cfg = serde_json::json!({
            "transformer": {
                "num_attention_heads": v_heads,
                "attention_head_dim": v_hd,
                "in_channels": lat_ch,
                "out_channels": lat_ch,
                "num_layers": 1,
                "cross_attention_dim": v_dim,
                "norm_eps": 1e-6,
                "positional_embedding_theta": 10000.0,
                "positional_embedding_max_pos": [20.0, 2048.0, 2048.0],
                "timestep_scale_multiplier": 1000.0,
                "av_ca_timestep_scale_multiplier": 1000.0,
                "audio_num_attention_heads": a_heads,
                "audio_attention_head_dim": a_hd,
                "audio_out_channels": lat_ch,
                "audio_cross_attention_dim": a_dim,
                "audio_positional_embedding_max_pos": [20.0],
                "apply_gated_attention": true,
                "cross_attention_adaln": true,
                "connector_num_layers": 1,
                "connector_num_attention_heads": v_heads,
                "connector_attention_head_dim": v_hd,
                "audio_connector_num_attention_heads": a_heads,
                "audio_connector_attention_head_dim": a_hd,
                "connector_num_learnable_registers": num_regs,
                "connector_positional_embedding_max_pos": [4096.0],
                "connector_norm_output": true,
                "connector_apply_gated_attention": true
            }
        });
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({"config": cfg.to_string()}));
        for (cp, heads, dim, seed) in [
            ("video_embeddings_connector", v_heads, v_dim, 100),
            ("audio_embeddings_connector", a_heads, a_dim, 200),
        ] {
            let regs: Vec<f32> = (0..num_regs * dim)
                .map(|i| (((i + seed) as f32) * 0.31).sin() * 0.25)
                .collect();
            w.add(
                &format!("{cp}.learnable_registers"),
                "F32",
                vec![num_regs, dim],
                f32_bytes(&regs),
            );
            let bp = format!("{cp}.transformer_1d_blocks.0");
            w.add_attn(
                &format!("{bp}.attn1"),
                dim,
                dim,
                dim,
                dim,
                heads,
                convrot,
                seed,
            );
            w.add_linear_matched(
                &format!("{bp}.ff.net.0.proj"),
                dim * 2,
                dim,
                seed + 10,
                convrot,
            );
            w.add_linear_matched(&format!("{bp}.ff.net.2"), dim, dim * 2, seed + 11, convrot);
        }
        w.add_linear_matched("patchify_proj", v_dim, lat_ch, 1, false);
        w.add_linear_matched("audio_patchify_proj", a_dim, lat_ch, 2, false);
        if with_kf_emb {
            let kf: Vec<f32> = (0..v_dim)
                .map(|i| ((i as f32) * 0.15).sin() * 0.5)
                .collect();
            w.add(
                "keyframes_abs_pos_embedding",
                "BF16",
                vec![v_dim],
                bf16_bytes(&kf),
            );
        }
        w.add_linear_matched("proj_out", lat_ch, v_dim, 3, convrot);
        w.add_linear_matched("audio_proj_out", lat_ch, a_dim, 4, convrot);
        w.add(
            "scale_shift_table",
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.02; 2 * v_dim]),
        );
        w.add(
            "audio_scale_shift_table",
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.02; 2 * a_dim]),
        );
        w.add_adaln("adaln_single", 16, v_dim, 9 * v_dim, 30);
        w.add_adaln("audio_adaln_single", 16, a_dim, 9 * a_dim, 31);
        w.add_adaln("prompt_adaln_single", 16, v_dim, 2 * v_dim, 32);
        w.add_adaln("audio_prompt_adaln_single", 16, a_dim, 2 * a_dim, 33);
        w.add_adaln(
            "av_ca_video_scale_shift_adaln_single",
            16,
            v_dim,
            4 * v_dim,
            34,
        );
        w.add_adaln(
            "av_ca_audio_scale_shift_adaln_single",
            16,
            a_dim,
            4 * a_dim,
            35,
        );
        w.add_adaln("av_ca_a2v_gate_adaln_single", 16, v_dim, v_dim, 36);
        w.add_adaln("av_ca_v2a_gate_adaln_single", 16, a_dim, a_dim, 37);

        let bp = "transformer_blocks.0";
        w.add_attn(
            &format!("{bp}.attn1"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            convrot,
            40,
        );
        w.add_attn(
            &format!("{bp}.attn2"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            convrot,
            45,
        );
        w.add_linear_matched(
            &format!("{bp}.ff.net.0.proj"),
            v_dim * 2,
            v_dim,
            50,
            convrot,
        );
        w.add_linear_matched(&format!("{bp}.ff.net.2"), v_dim, v_dim * 2, 51, convrot);
        w.add(
            &format!("{bp}.scale_shift_table"),
            "F32",
            vec![9, v_dim],
            f32_bytes(&vec![0.01; 9 * v_dim]),
        );
        w.add(
            &format!("{bp}.prompt_scale_shift_table"),
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.01; 2 * v_dim]),
        );
        w.add_attn(
            &format!("{bp}.audio_attn1"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            convrot,
            60,
        );
        w.add_attn(
            &format!("{bp}.audio_attn2"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            convrot,
            65,
        );
        w.add_linear_matched(
            &format!("{bp}.audio_ff.net.0.proj"),
            a_dim * 2,
            a_dim,
            70,
            convrot,
        );
        w.add_linear_matched(
            &format!("{bp}.audio_ff.net.2"),
            a_dim,
            a_dim * 2,
            71,
            convrot,
        );
        w.add(
            &format!("{bp}.audio_scale_shift_table"),
            "F32",
            vec![9, a_dim],
            f32_bytes(&vec![0.01; 9 * a_dim]),
        );
        w.add(
            &format!("{bp}.audio_prompt_scale_shift_table"),
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.01; 2 * a_dim]),
        );
        w.add_attn(
            &format!("{bp}.audio_to_video_attn"),
            v_dim,
            a_dim,
            a_dim,
            v_dim,
            a_heads,
            convrot,
            80,
        );
        w.add_attn(
            &format!("{bp}.video_to_audio_attn"),
            a_dim,
            v_dim,
            a_dim,
            a_dim,
            a_heads,
            convrot,
            85,
        );
        w.add(
            &format!("{bp}.scale_shift_table_a2v_ca_video"),
            "F32",
            vec![5, v_dim],
            f32_bytes(&vec![0.01; 5 * v_dim]),
        );
        w.add(
            &format!("{bp}.scale_shift_table_a2v_ca_audio"),
            "F32",
            vec![5, a_dim],
            f32_bytes(&vec![0.01; 5 * a_dim]),
        );

        let path = dir.path().join(name);
        w.finish(&path);
        path
    }

    struct DitFixture {
        _dir: TempDir,
        ctx: Arc<MetalContext>,
        ops: Arc<MetalOps>,
        gpu_lock: Mutex<()>,
        bf16: LtxDitModel,
        convrot: LtxDitModel,
        with_kf: LtxDitModel,
        conn_path: PathBuf,
    }

    fn fixture() -> &'static DitFixture {
        static FIX: OnceLock<DitFixture> = OnceLock::new();
        FIX.get_or_init(|| {
            let dir = tempfile::tempdir().expect("tempdir");
            let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
            let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
            let p_bf16 = write_dit(&dir, "dit_bf16.safetensors", false, false);
            let p_rot = write_dit(&dir, "dit_convrot.safetensors", true, false);
            let p_kf = write_dit(&dir, "dit_kf.safetensors", false, true);

            let bf16 =
                LtxDitModel::load(Arc::clone(&ctx), Arc::clone(&ops), &p_bf16).expect("bf16");
            let convrot =
                LtxDitModel::load(Arc::clone(&ctx), Arc::clone(&ops), &p_rot).expect("convrot");
            let with_kf = LtxDitModel::load(Arc::clone(&ctx), Arc::clone(&ops), &p_kf).expect("kf");
            DitFixture {
                _dir: dir,
                ctx,
                ops,
                gpu_lock: Mutex::new(()),
                bf16,
                convrot,
                with_kf,
                conn_path: p_bf16,
            }
        })
    }

    fn sample_text(len: usize) -> (Vec<bf16>, Vec<bf16>, Vec<u32>) {
        let vf: Vec<bf16> = (0..len * 128)
            .map(|i| bf16::from_f32(((i as f32) * 0.13).sin() * 0.4))
            .collect();
        let af: Vec<bf16> = (0..len * 64)
            .map(|i| bf16::from_f32(((i as f32) * 0.19).cos() * 0.4))
            .collect();
        let mask = vec![1u32; len];
        (vf, af, mask)
    }

    #[test]
    fn dit_metal_dual_stream_av_cross_attention_bidirectional_coupling() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, a_ctx) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 4,
            mel_bins: 4,
        };
        let v_lat1: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.15).sin())
            .collect();
        let v_lat2: Vec<f32> = v_lat1.iter().map(|v| -v * 2.0 + 0.5).collect();
        let a_lat: Vec<f32> = (0..a_shape.frames * a_shape.dit_channels())
            .map(|i| (i as f32 * 0.21).cos())
            .collect();

        let v_only = f
            .bf16
            .forward_step(&v_lat1, v_shape, None, None, &v_ctx, None, 4, 0.725, 24.0)
            .expect("v only");
        let av1 = f
            .bf16
            .forward_step(
                &v_lat1,
                v_shape,
                Some(&a_lat),
                Some(a_shape),
                &v_ctx,
                Some(&a_ctx),
                4,
                0.725,
                24.0,
            )
            .expect("av1");
        let av2 = f
            .bf16
            .forward_step(
                &v_lat2,
                v_shape,
                Some(&a_lat),
                Some(a_shape),
                &v_ctx,
                Some(&a_ctx),
                4,
                0.725,
                24.0,
            )
            .expect("av2");

        assert!(av1.video_velocity.iter().all(|v| v.is_finite()));
        let a1 = av1.audio_velocity.expect("a1");
        let a2 = av2.audio_velocity.expect("a2");
        assert!(a1.iter().all(|v| v.is_finite()));
        // A2V coupling: enabling audio modifies video velocity.
        assert_ne!(v_only.video_velocity, av1.video_velocity);
        // V2A coupling: modifying video latent modifies audio velocity.
        assert_ne!(a1, a2);
    }

    #[test]
    fn dit_metal_video_only_vs_dual_stream_isolation() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, a_ctx) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            mel_bins: 4,
        };
        let v_lat = vec![0.3f32; v_shape.numel()];
        let a_lat = vec![-0.4f32; a_shape.frames * a_shape.dit_channels()];

        let r1 = f
            .bf16
            .forward_step(&v_lat, v_shape, None, None, &v_ctx, None, 4, 0.5, 24.0)
            .expect("r1");
        assert!(r1.audio_velocity.is_none());

        // Interleave a dual-stream pass.
        let av = f
            .bf16
            .forward_step(
                &v_lat,
                v_shape,
                Some(&a_lat),
                Some(a_shape),
                &v_ctx,
                Some(&a_ctx),
                4,
                0.5,
                24.0,
            )
            .expect("av");
        assert!(av.audio_velocity.is_some());

        // Repeat video-only pass -> must match r1 bit-exact!
        let r2 = f
            .bf16
            .forward_step(&v_lat, v_shape, None, None, &v_ctx, None, 4, 0.5, 24.0)
            .expect("r2");
        assert_eq!(r1.video_velocity, r2.video_velocity);
    }

    #[test]
    fn dit_metal_workspace_15_cycle_video_only_reuse_determinism() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, _) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let mut ws = f.bf16.create_workspace(v_shape, None, 4, 24.0).expect("ws");
        let base_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let base_out = f
            .bf16
            .forward_step_with_workspace(&mut ws, &base_lat, None, &v_ctx, None, 0.85)
            .expect("cycle 0");

        for cycle in 1..15 {
            let lat: Vec<f32> = (0..v_shape.numel())
                .map(|i| ((i + cycle * 7) as f32 * 0.19).cos())
                .collect();
            let sigma = (cycle as f64) / 15.0;
            let o = f
                .bf16
                .forward_step_with_workspace(&mut ws, &lat, None, &v_ctx, None, sigma)
                .expect("cycle");
            assert!(o.video_velocity.iter().all(|v| v.is_finite()));
        }

        let replay = f
            .bf16
            .forward_step_with_workspace(&mut ws, &base_lat, None, &v_ctx, None, 0.85)
            .expect("cycle 15");
        assert_eq!(
            base_out.video_velocity, replay.video_velocity,
            "15-cycle workspace reuse drifted"
        );
    }

    #[test]
    fn dit_metal_workspace_15_cycle_dual_stream_reuse_determinism() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, a_ctx) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            mel_bins: 4,
        };
        let mut ws = f
            .bf16
            .create_workspace(v_shape, Some(a_shape), 4, 24.0)
            .expect("ws");
        let v0: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.11).sin())
            .collect();
        let a0: Vec<f32> = (0..a_shape.frames * a_shape.dit_channels())
            .map(|i| (i as f32 * 0.23).cos())
            .collect();
        let out0 = f
            .bf16
            .forward_step_with_workspace(&mut ws, &v0, Some(&a0), &v_ctx, Some(&a_ctx), 0.725)
            .expect("0");

        for c in 1..15 {
            let vc: Vec<f32> = v0.iter().map(|v| v * (1.0 + 0.05 * c as f32)).collect();
            let ac: Vec<f32> = a0.iter().map(|v| v * (1.0 - 0.03 * c as f32)).collect();
            let oc = f
                .bf16
                .forward_step_with_workspace(&mut ws, &vc, Some(&ac), &v_ctx, Some(&a_ctx), 0.5)
                .expect("c");
            assert!(oc.video_velocity.iter().all(|v| v.is_finite()));
            assert!(oc.audio_velocity.expect("av").iter().all(|v| v.is_finite()));
        }

        let out15 = f
            .bf16
            .forward_step_with_workspace(&mut ws, &v0, Some(&a0), &v_ctx, Some(&a_ctx), 0.725)
            .expect("15");
        assert_eq!(out0.video_velocity, out15.video_velocity);
        assert_eq!(out0.audio_velocity, out15.audio_velocity);
    }

    #[test]
    fn dit_metal_convrot_int8_vs_bf16_dense_error_budget() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx_b, a_ctx_b) = f
            .bf16
            .prepare_text_contexts(&vf, &af, &mask)
            .expect("ctx b");
        let (v_ctx_r, a_ctx_r) = f
            .convrot
            .prepare_text_contexts(&vf, &af, &mask)
            .expect("ctx r");

        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 4,
            mel_bins: 4,
        };
        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.19).sin())
            .collect();
        let a_lat: Vec<f32> = (0..a_shape.frames * a_shape.dit_channels())
            .map(|i| (i as f32 * 0.29).cos())
            .collect();

        let out_b = f
            .bf16
            .forward_step(
                &v_lat,
                v_shape,
                Some(&a_lat),
                Some(a_shape),
                &v_ctx_b,
                Some(&a_ctx_b),
                4,
                0.75,
                24.0,
            )
            .expect("bf16");
        let out_r = f
            .convrot
            .forward_step(
                &v_lat,
                v_shape,
                Some(&a_lat),
                Some(a_shape),
                &v_ctx_r,
                Some(&a_ctx_r),
                4,
                0.75,
                24.0,
            )
            .expect("convrot");

        let v_cos = cosine_sim(&out_b.video_velocity, &out_r.video_velocity);
        let a_cos = cosine_sim(
            out_b.audio_velocity.as_deref().expect("ab"),
            out_r.audio_velocity.as_deref().expect("ar"),
        );
        assert!(
            v_cos > 0.96,
            "ConvRot INT8 vs BF16 video velocity cosine too low: {v_cos}"
        );
        assert!(
            a_cos > 0.96,
            "ConvRot INT8 vs BF16 audio velocity cosine too low: {a_cos}"
        );
    }

    #[test]
    fn dit_metal_i2v_conditioned_vs_unconditioned_sensitivity_all_modes() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, _) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 3,
            height: 1,
            width: 2,
        };
        let mut ws = f.bf16.create_workspace(v_shape, None, 4, 24.0).expect("ws");
        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.23).sin())
            .collect();

        let uncond = f
            .bf16
            .forward_step_with_workspace_conditioned(&mut ws, &v_lat, None, &v_ctx, None, 0.9, None)
            .expect("uncond");
        let first_only = f
            .bf16
            .forward_step_with_workspace_conditioned(
                &mut ws,
                &v_lat,
                None,
                &v_ctx,
                None,
                0.9,
                Some(FrameConditioningTimestep {
                    first_frame: true,
                    last_frame: false,
                    cond_sigma: 0.0,
                }),
            )
            .expect("first");
        let last_only = f
            .bf16
            .forward_step_with_workspace_conditioned(
                &mut ws,
                &v_lat,
                None,
                &v_ctx,
                None,
                0.9,
                Some(FrameConditioningTimestep {
                    first_frame: false,
                    last_frame: true,
                    cond_sigma: 0.0,
                }),
            )
            .expect("last");
        let both = f
            .bf16
            .forward_step_with_workspace_conditioned(
                &mut ws,
                &v_lat,
                None,
                &v_ctx,
                None,
                0.9,
                Some(FrameConditioningTimestep {
                    first_frame: true,
                    last_frame: true,
                    cond_sigma: 0.0,
                }),
            )
            .expect("both");
        let noop_sigma = f
            .bf16
            .forward_step_with_workspace_conditioned(
                &mut ws,
                &v_lat,
                None,
                &v_ctx,
                None,
                0.9,
                Some(FrameConditioningTimestep {
                    first_frame: true,
                    last_frame: true,
                    cond_sigma: 0.9,
                }),
            )
            .expect("same sigma");

        assert_ne!(uncond.video_velocity, first_only.video_velocity);
        assert_ne!(uncond.video_velocity, last_only.video_velocity);
        assert_ne!(first_only.video_velocity, last_only.video_velocity);
        assert_ne!(first_only.video_velocity, both.video_velocity);
        // When cond_sigma == sigma (without keyframes_abs_pos_embedding), output matches uncond!
        let max_d = uncond
            .video_velocity
            .iter()
            .zip(noop_sigma.video_velocity.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d < 1e-3,
            "cond_sigma == sigma should match uncond, max_d={max_d}"
        );
    }

    #[test]
    fn dit_metal_prime_video_token_counts_1_3_7_17_33() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, _) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");

        for &(frames, height, width, expected_tokens) in &[
            (1usize, 1usize, 1usize, 1usize),
            (1, 1, 3, 3),
            (1, 1, 7, 7),
            (1, 1, 17, 17),
            (3, 1, 11, 33),
        ] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 8,
                frames,
                height,
                width,
            };
            assert_eq!(shape.num_tokens(), expected_tokens);
            let lat: Vec<f32> = (0..shape.numel())
                .map(|i| (i as f32 * 0.13).sin())
                .collect();
            let out = f
                .bf16
                .forward_step(&lat, shape, None, None, &v_ctx, None, 4, 0.725, 24.0)
                .expect("prime tokens");
            assert_eq!(out.video_velocity.len(), expected_tokens * 8);
            assert!(
                out.video_velocity.iter().all(|v| v.is_finite()),
                "non-finite for prime token count {expected_tokens}"
            );
        }
    }

    #[test]
    fn dit_metal_prime_audio_token_counts_1_3_7_17_33() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, a_ctx) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 1,
            height: 2,
            width: 2,
        };
        let v_lat = vec![0.2f32; v_shape.numel()];

        for &a_tokens in &[1usize, 3, 7, 17, 33] {
            let a_shape = AudioLatentShape {
                batch: 1,
                channels: 2,
                frames: a_tokens,
                mel_bins: 4,
            };
            let a_lat: Vec<f32> = (0..a_tokens * 8).map(|i| (i as f32 * 0.17).cos()).collect();
            let out = f
                .bf16
                .forward_step(
                    &v_lat,
                    v_shape,
                    Some(&a_lat),
                    Some(a_shape),
                    &v_ctx,
                    Some(&a_ctx),
                    4,
                    0.5,
                    24.0,
                )
                .expect("prime audio");
            let av = out.audio_velocity.expect("av");
            assert_eq!(av.len(), a_tokens * 8);
            assert!(av.iter().all(|v| v.is_finite()));
            assert!(out.video_velocity.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn dit_metal_sigma_boundary_0_0p5_1_smoothness_and_distinctness() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, _) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let mut ws = f.bf16.create_workspace(v_shape, None, 4, 24.0).expect("ws");
        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.17).sin())
            .collect();

        // With timestep_scale_multiplier = 1000.0, sigma = 1e-5 gives t = 0.01 rad (tiny step).
        let sigmas = [0.0f64, 1e-5, 0.25, 0.5, 0.75, 0.999, 1.0];
        let mut outs = Vec::with_capacity(sigmas.len());
        for &s in &sigmas {
            let o = f
                .bf16
                .forward_step_with_workspace(&mut ws, &v_lat, None, &v_ctx, None, s)
                .expect("sigma");
            assert!(
                o.video_velocity.iter().all(|v| v.is_finite()),
                "non-finite at sigma={s}"
            );
            outs.push(o.video_velocity);
        }

        // Exact boundaries 0.0, 0.5, 1.0 are pairwise distinct.
        assert_ne!(outs[0], outs[3]);
        assert_ne!(outs[3], outs[6]);
        assert_ne!(outs[0], outs[6]);

        // Smoothness: distance(0.0, 1e-5) < distance(0.0, 0.5) and < distance(0.0, 1.0).
        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt()
        };
        assert!(l2(&outs[0], &outs[1]) < l2(&outs[0], &outs[3]));
        assert!(l2(&outs[0], &outs[1]) < l2(&outs[0], &outs[6]));
    }

    #[test]
    fn dit_metal_zero_and_extreme_magnitude_latent_stability() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, a_ctx) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            mel_bins: 4,
        };

        for scale in [0.0f32, 10.0, -10.0] {
            let v_lat = vec![scale; v_shape.numel()];
            let a_lat = vec![-scale; a_shape.frames * a_shape.dit_channels()];
            let out = f
                .bf16
                .forward_step(
                    &v_lat,
                    v_shape,
                    Some(&a_lat),
                    Some(a_shape),
                    &v_ctx,
                    Some(&a_ctx),
                    4,
                    0.5,
                    24.0,
                )
                .expect("extreme latent");
            assert!(out.video_velocity.iter().all(|v| v.is_finite()));
            assert!(
                out.audio_velocity
                    .expect("av")
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
    }

    #[test]
    fn dit_metal_connector_left_pad_vs_right_pad_order_invariance() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let reader = SafetensorsReader::open_file(&f.conn_path).expect("open");
        let mut res = f.ctx.new_residency_set(64).expect("res");
        let conn = Embeddings1DConnector::load(
            &f.ctx,
            &reader,
            &mut res,
            "audio_embeddings_connector",
            2,
            32,
            1,
            4,
            10_000.0,
            4096.0,
            1e-6,
            true,
        )
        .expect("load conn");

        let dim = 64usize;
        let tok_a: Vec<bf16> = (0..dim)
            .map(|i| bf16::from_f32((i as f32 * 0.11).sin()))
            .collect();
        let tok_b: Vec<bf16> = (0..dim)
            .map(|i| bf16::from_f32((i as f32 * 0.23).cos()))
            .collect();
        let junk = vec![bf16::from_f32(99.0); dim];

        // Left-padded [junk, junk, A, B] with mask [0, 0, 1, 1]
        let mut left_feats = Vec::new();
        left_feats.extend_from_slice(&junk);
        left_feats.extend_from_slice(&junk);
        left_feats.extend_from_slice(&tok_a);
        left_feats.extend_from_slice(&tok_b);

        // Right-padded [A, B, junk, junk] with mask [1, 1, 0, 0]
        let mut right_feats = Vec::new();
        right_feats.extend_from_slice(&tok_a);
        right_feats.extend_from_slice(&tok_b);
        right_feats.extend_from_slice(&junk);
        right_feats.extend_from_slice(&junk);

        let out_l: Vec<bf16> = conn
            .forward(&f.ctx, &f.ops, &left_feats, &[0, 0, 1, 1])
            .expect("left")
            .read_vec(0, 4 * dim)
            .expect("read l");
        let out_r: Vec<bf16> = conn
            .forward(&f.ctx, &f.ops, &right_feats, &[1, 1, 0, 0])
            .expect("right")
            .read_vec(0, 4 * dim)
            .expect("read r");
        assert_eq!(
            out_l, out_r,
            "connector must compact valid tokens identically regardless of pad side"
        );
    }

    #[test]
    fn dit_metal_connector_all_masked_vs_all_valid_and_prime_lengths() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let reader = SafetensorsReader::open_file(&f.conn_path).expect("open");
        let mut res = f.ctx.new_residency_set(64).expect("res");
        let conn = Embeddings1DConnector::load(
            &f.ctx,
            &reader,
            &mut res,
            "audio_embeddings_connector",
            2,
            32,
            1,
            4,
            10_000.0,
            4096.0,
            1e-6,
            true,
        )
        .expect("load conn");

        let dim = 64usize;
        let feats: Vec<bf16> = (0..4 * dim)
            .map(|i| bf16::from_f32((i as f32 * 0.17).sin() * 0.5))
            .collect();
        let o_masked: Vec<bf16> = conn
            .forward(&f.ctx, &f.ops, &feats, &[0, 0, 0, 0])
            .expect("masked")
            .read_vec(0, 4 * dim)
            .expect("read");
        let o_valid: Vec<bf16> = conn
            .forward(&f.ctx, &f.ops, &feats, &[1, 1, 1, 1])
            .expect("valid")
            .read_vec(0, 4 * dim)
            .expect("read");
        assert!(o_masked.iter().all(|v| v.to_f32().is_finite()));
        assert_ne!(o_masked, o_valid);

        for &len in &[1usize, 3, 7, 17] {
            let pf = vec![bf16::from_f32(0.25); len * dim];
            let pm = vec![1u32; len];
            let r1: Vec<bf16> = conn
                .forward(&f.ctx, &f.ops, &pf, &pm)
                .expect("p1")
                .read_vec(0, len * dim)
                .expect("r1");
            let r2: Vec<bf16> = conn
                .forward(&f.ctx, &f.ops, &pf, &pm)
                .expect("p2")
                .read_vec(0, len * dim)
                .expect("r2");
            assert_eq!(r1, r2);
            assert!(r1.iter().all(|v| v.to_f32().is_finite()));
        }
    }

    #[test]
    fn dit_metal_keyframes_abs_pos_embedding_sensitivity() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx_no, _) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("no");
        let (v_ctx_kf, _) = f
            .with_kf
            .prepare_text_contexts(&vf, &af, &mask)
            .expect("kf");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 3,
            height: 1,
            width: 2,
        };
        let mut ws_no = f
            .bf16
            .create_workspace(v_shape, None, 4, 24.0)
            .expect("ws no");
        let mut ws_kf = f
            .with_kf
            .create_workspace(v_shape, None, 4, 24.0)
            .expect("ws kf");
        let v_lat: Vec<f32> = (0..v_shape.numel())
            .map(|i| (i as f32 * 0.2).sin())
            .collect();
        let cond = Some(FrameConditioningTimestep {
            first_frame: true,
            last_frame: false,
            cond_sigma: 0.0,
        });

        let o_no = f
            .bf16
            .forward_step_with_workspace_conditioned(
                &mut ws_no, &v_lat, None, &v_ctx_no, None, 0.8, cond,
            )
            .expect("o_no");
        let o_kf = f
            .with_kf
            .forward_step_with_workspace_conditioned(
                &mut ws_kf, &v_lat, None, &v_ctx_kf, None, 0.8, cond,
            )
            .expect("o_kf");
        assert!(o_kf.video_velocity.iter().all(|v| v.is_finite()));
        assert_ne!(o_no.video_velocity, o_kf.video_velocity);
    }

    #[test]
    fn dit_metal_shape_mismatch_and_missing_context_error_guards() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, a_ctx) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            mel_bins: 4,
        };
        let mut ws = f
            .bf16
            .create_workspace(v_shape, Some(a_shape), 4, 24.0)
            .expect("ws");

        // Wrong video latent length rejected.
        assert!(
            f.bf16
                .forward_step_with_workspace(&mut ws, &[0.0; 5], None, &v_ctx, None, 0.5)
                .is_err()
        );
        // Missing audio_ctx when audio_latents is Some cleanly disables audio stream (video-only).
        let v_ok = vec![0.0f32; v_shape.numel()];
        let a_ok = vec![0.0f32; a_shape.frames * a_shape.dit_channels()];
        let fallback = f
            .bf16
            .forward_step_with_workspace(&mut ws, &v_ok, Some(&a_ok), &v_ctx, None, 0.5)
            .expect("missing audio_ctx falls back to video-only");
        assert!(fallback.audio_velocity.is_none());
        // Massively oversized audio latent length with active audio_ctx rejected by GPU bounds
        // check.
        let oversized_a = vec![0.0f32; 8192];
        assert!(
            f.bf16
                .forward_step_with_workspace(
                    &mut ws,
                    &v_ok,
                    Some(&oversized_a),
                    &v_ctx,
                    Some(&a_ctx),
                    0.5
                )
                .is_err()
        );
    }

    #[test]
    fn dit_metal_multi_shape_workspace_recreation_stability() {
        let f = fixture();
        let _g = f.gpu_lock.lock().expect("gpu lock");
        let (vf, af, mask) = sample_text(4);
        let (v_ctx, _) = f.bf16.prepare_text_contexts(&vf, &af, &mask).expect("ctx");

        for &(fr, h, w) in &[(1usize, 1usize, 1usize), (2, 2, 3), (3, 1, 5), (1, 4, 2)] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 8,
                frames: fr,
                height: h,
                width: w,
            };
            let mut ws = f.bf16.create_workspace(shape, None, 4, 24.0).expect("ws");
            let lat: Vec<f32> = (0..shape.numel())
                .map(|i| (i as f32 * 0.13).cos())
                .collect();
            let out = f
                .bf16
                .forward_step_with_workspace(&mut ws, &lat, None, &v_ctx, None, 0.6)
                .expect("step");
            assert_eq!(out.video_velocity.len(), shape.numel());
            assert!(out.video_velocity.iter().all(|v| v.is_finite()));
        }
    }
}
