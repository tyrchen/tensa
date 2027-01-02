//! Pure-Rust GPU `F5-TTS` v1 CLI: `smoke-test`, zero-shot / LoRA `infer`, `pack-lance`,
//! `train-lora`, and `distill-lora` over Lance multimodal audio datasets.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod cli;

use clap::Parser;
use tensa_audio_train::Result;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    cli::Cli::parse().run()
}
