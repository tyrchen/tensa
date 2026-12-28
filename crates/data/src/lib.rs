//! High-throughput multi-threaded async prefetch [`DataLoader`], deterministic resumable
//! samplers, JSONL / Image / WAV datasets, and vision/audio augmentations (`clade:DES-497`,
//! M3-PR2).
#![forbid(unsafe_code)]

pub mod augment;
pub mod dataset;
pub mod error;
#[cfg(feature = "lance")]
pub mod lance;
pub mod loader;
pub mod packing;
pub mod prefetch;
pub mod sampler;
pub mod streaming;

pub use augment::{crop_chw, horizontal_flip_chw, normalize_chw, spec_augment_mask};
pub use dataset::{
    AudioSample, Dataset, ImageDataset, ImageSample, InMemoryDataset, JsonlDataset,
    ParquetRowDataset, SymphoniaAudioDataset, WavAudioDataset,
};
pub use error::{DataError, Result};
#[cfg(feature = "lance")]
pub use lance::{LanceAudioDataset, LanceWriteMode, MultimodalAudioRecord};
pub use loader::{
    DataLoader, DataLoaderCheckpoint, DataLoaderConfig, StatefulDataLoader,
    validate_dataloader_checkpoint,
};
pub use packing::{PackedSequenceBin, TokenSequence, VarlenTokenPacker};
pub use prefetch::{DevicePrefetcher, HostByteBatch, PrefetchStats};
pub use sampler::{
    BatchSampler, BucketBatchSampler, DeterministicShuffleSampler, Sampler, SamplerCheckpoint,
    SequentialSampler,
};
pub use streaming::{
    IterableDataset, StreamCursor, WebDataset, WebDatasetSample, write_webdataset_tar,
};
