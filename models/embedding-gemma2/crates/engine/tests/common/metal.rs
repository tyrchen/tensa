#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::{
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use tempfile::TempDir;
use tensa_core::Backend;
use tensa_embedding_gemma2::{
    EmbedInput, EmbedLoadOptions, EmbedOptions, EmbeddingGemma2Model, cosine_similarity,
};
use tensa_metal::MetalContext;

use super::{
    TestResult, assert_unit_norm,
    ckpt::{SyntheticSpec, write_synthetic_checkpoint},
    max_abs_diff,
};

pub fn shared_metal() -> Arc<MetalContext> {
    static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
    Arc::clone(CTX.get_or_init(|| match MetalContext::new() {
        Ok(c) => Arc::new(c),
        Err(e) => panic!("MetalContext::new failed: {e}"),
    }))
}

pub fn shared_text_dir() -> &'static Path {
    static DIR: OnceLock<TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = tempfile::tempdir().expect("tempdir failed");
        write_synthetic_checkpoint(
            d.path(),
            SyntheticSpec {
                layer_seed_base: 300,
                layer_seed_stride: 40,
                ..SyntheticSpec::default()
            },
        );
        d
    })
    .path()
}

pub fn shared_vision_dir() -> &'static Path {
    static DIR: OnceLock<TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = tempfile::tempdir().expect("tempdir failed");
        write_synthetic_checkpoint(
            d.path(),
            SyntheticSpec {
                with_vision: true,
                layer_seed_base: 300,
                layer_seed_stride: 40,
                ..SyntheticSpec::default()
            },
        );
        d
    })
    .path()
}

pub fn shared_text_model() -> &'static Arc<EmbeddingGemma2Model<MetalContext>> {
    static MODEL: OnceLock<Arc<EmbeddingGemma2Model<MetalContext>>> = OnceLock::new();
    MODEL.get_or_init(|| {
        let dev = shared_metal();
        Arc::new(
            EmbeddingGemma2Model::load(dev, shared_text_dir(), EmbedLoadOptions::default())
                .expect("load shared text model"),
        )
    })
}

pub fn shared_vision_model() -> &'static Arc<EmbeddingGemma2Model<MetalContext>> {
    static MODEL: OnceLock<Arc<EmbeddingGemma2Model<MetalContext>>> = OnceLock::new();
    MODEL.get_or_init(|| {
        let dev = shared_metal();
        Arc::new(
            EmbeddingGemma2Model::load(dev, shared_vision_dir(), EmbedLoadOptions::default())
                .expect("load shared vision model"),
        )
    })
}

pub fn load_synthetic_model(
    spec: SyntheticSpec,
    load_vision: bool,
) -> (EmbeddingGemma2Model<MetalContext>, TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    write_synthetic_checkpoint(dir.path(), spec);
    let dev = shared_metal();
    let mut opts = EmbedLoadOptions::default();
    opts.load_vision = load_vision;
    let model = EmbeddingGemma2Model::load(dev, dir.path(), opts).expect("load model");
    (model, dir)
}

/// Runs `items` individually and as a single batch, asserting exact embedding parity (within
/// `max_diff` and optional `min_cos`) and token-count sum. Returns `batch.prompt_tokens`.
pub fn assert_batch_matches_singles(
    model: &EmbeddingGemma2Model<MetalContext>,
    items: &[EmbedInput],
    opts: &EmbedOptions,
    min_cos: Option<f32>,
    max_diff: f32,
    check_unit_tol: Option<f32>,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut solos = Vec::with_capacity(items.len());
    let mut sum_tokens = 0_usize;
    for item in items {
        let out = model.embed_batch(std::slice::from_ref(item), opts)?;
        sum_tokens += out.prompt_tokens;
        solos.push(out.embeddings[0].clone());
    }

    let batch = model.embed_batch(items, opts)?;
    assert_eq!(batch.embeddings.len(), items.len());
    assert_eq!(batch.prompt_tokens, sum_tokens);
    for (idx, (solo, batched)) in solos.iter().zip(&batch.embeddings).enumerate() {
        if let Some(tol) = check_unit_tol {
            assert_unit_norm(batched, tol);
        }
        if let Some(cos_floor) = min_cos {
            let cos = cosine_similarity(solo, batched);
            assert!(cos > cos_floor, "item {idx} cos={cos}");
        }
        let diff = max_abs_diff(solo, batched);
        assert!(diff < max_diff, "item {idx} max_abs={diff}");
    }
    Ok(batch.prompt_tokens)
}

/// Runs a 20-cycle `load -> embed -> drop` lifecycle inside `with_autoreleasepool`, asserting
/// unit norm, cycle-to-cycle determinism, and bounded Metal memory growth (`<= 24 MiB`).
pub fn assert_twenty_cycle_zero_leak<F>(
    dir: &Path,
    expect_vision: bool,
    mut make_input: F,
    label: &str,
) -> TestResult
where
    F: FnMut() -> EmbedInput,
{
    // Serialize leak-check loops and ensure process-static shared models are already resident
    // before sampling `after_cycle_1_bytes`, so concurrent `OnceLock` initialization in sibling
    // tests cannot inflate `cycle20 - cycle1` on the shared Metal device.
    static LEAK_LOCK: Mutex<()> = Mutex::new(());
    let _guard = LEAK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _ = shared_text_model();
    let _ = shared_vision_model();

    let dev = shared_metal();
    let mut first_emb: Option<Vec<f32>> = None;
    let mut after_cycle_1_bytes = 0_usize;

    for cycle in 0..20_usize {
        let inp = make_input();
        let emb = dev.with_autoreleasepool(|| -> Result<Vec<f32>, String> {
            let model =
                EmbeddingGemma2Model::load(Arc::clone(&dev), dir, EmbedLoadOptions::default())
                    .map_err(|e| e.to_string())?;
            if expect_vision {
                assert!(model.has_vision());
            }
            let out = model
                .embed_batch(&[inp], &EmbedOptions::default())
                .map_err(|e| e.to_string())?;
            let v = out.embeddings[0].clone();
            drop(model);
            Ok(v)
        })?;
        assert_unit_norm(&emb, 1e-5);
        if cycle == 0 {
            first_emb = Some(emb);
            after_cycle_1_bytes = dev.current_allocated_bytes();
        } else if let Some(ref f) = first_emb {
            assert!(max_abs_diff(f, &emb) < 1e-5);
        }
    }
    let after_cycle_20_bytes = dev.current_allocated_bytes();
    assert!(
        after_cycle_20_bytes <= after_cycle_1_bytes.saturating_add(24 * 1024 * 1024),
        "possible {label} Metal leak: cycle1={after_cycle_1_bytes}B, \
         cycle20={after_cycle_20_bytes}B"
    );
    Ok(())
}
