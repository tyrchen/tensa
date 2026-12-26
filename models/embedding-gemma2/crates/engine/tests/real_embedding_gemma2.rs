//! Real-checkpoint GPU integration test for `google/embeddinggemma-2` (`clade:DES-512`).
//!
//! Run with:
//! `cargo test --release -p embedding-gemma2 --test real_embedding_gemma2 -- --ignored --nocapture`
#![forbid(unsafe_code)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_real_tests {
    use std::{path::PathBuf, sync::Arc};

    use tensa_embedding_gemma2::{
        EmbedInput, EmbedLoadOptions, EmbedOptions, EmbeddingGemma2Model, cosine_similarity,
    };
    use tensa_metal::MetalContext;

    #[allow(clippy::disallowed_methods)]
    fn find_cached_embedding_gemma2() -> Option<PathBuf> {
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        let hub = std::env::var_os("HF_HUB_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
        let snaps = hub
            .join("models--google--embeddinggemma-2")
            .join("snapshots");
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(snaps)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("config.json").is_file() && p.join("model.safetensors").is_file())
            .collect();
        dirs.sort();
        dirs.pop()
    }

    #[test]
    #[ignore = "requires local `google/embeddinggemma-2` snapshot (`tensa pull embeddinggemma-2`)"]
    fn test_should_produce_normalized_bilingual_and_mrl_embeddings_on_real_weights() {
        let Some(model_dir) = find_cached_embedding_gemma2() else {
            return;
        };
        let dev = Arc::new(MetalContext::new().expect("metal context"));
        let model = EmbeddingGemma2Model::load(dev, &model_dir, EmbedLoadOptions::default())
            .expect("load embeddinggemma-2");
        assert_eq!(model.embedding_dim(), 768);
        assert!(model.has_vision());

        let batch = model
            .embed_batch(
                &[
                    EmbedInput::Text("Costco grocery receipt for milk and apples".to_owned()),
                    EmbedInput::Text("超市购买牛奶和苹果的消费小票".to_owned()),
                    EmbedInput::Text("blood pressure measurement 120/80 mmHg".to_owned()),
                ],
                &EmbedOptions::default(),
            )
            .expect("embed batch");
        assert_eq!(batch.embeddings.len(), 3);
        assert_eq!(batch.dimensions, 768);
        for v in &batch.embeddings {
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
        }
        let sim_pos = cosine_similarity(&batch.embeddings[0], &batch.embeddings[1]);
        let sim_neg = cosine_similarity(&batch.embeddings[0], &batch.embeddings[2]);
        assert!(
            sim_pos > sim_neg + 0.15,
            "expected bilingual semantic margin: pos={sim_pos}, neg={sim_neg}"
        );

        // Verify MRL truncation to 256-d preserves unit norm
        let mrl = model
            .embed_batch(
                &[EmbedInput::Text("Costco receipt".to_owned())],
                &EmbedOptions {
                    dimensions: Some(256),
                    normalize: true,
                    task: Some("query".to_owned()),
                    title: None,
                },
            )
            .expect("embed 256-d");
        assert_eq!(mrl.dimensions, 256);
        assert_eq!(mrl.embeddings[0].len(), 256);
        let norm256: f32 = mrl.embeddings[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm256 - 1.0).abs() < 1e-4, "norm256={norm256}");
    }
}
