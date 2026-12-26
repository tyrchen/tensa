#![forbid(unsafe_code)]
//! Qwen4-35B-A3B native Metal/CUDA inference engine, domain configuration, and tokenizer/grammar
//! pipeline (`clade:RFC-157`).

/// Core types, YAML configuration, sampling parameters, and virtual model aliases.
pub mod core;
/// Backend-generic 40-layer Qwen4-35B-A3B inference engine.
pub mod engine;
/// Zero-Python tokenizer, minijinja chat template, streaming tool/thinking parser, and llguidance
/// grammar engine.
pub mod tokenizer;
