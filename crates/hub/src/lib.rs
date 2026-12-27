//! Unified zero-Python Hugging Face Hub client, validated cache layout, and resumable downloader
//! (`clade:RFC-159`).
//!
//! All external repository filenames, shard names, and `refs/*` targets are validated through
//! [`tensa_core::FileName`], [`tensa_core::RepoPath`], [`tensa_core::CheckpointRoot`], and
//! [`tensa_core::ShardIndex`] before joining onto local filesystem roots or encoding segment-by-
//! segment into HTTP URLs.
#![forbid(unsafe_code)]

pub mod cache;
pub mod download;
pub mod transfer;
pub mod validate;

pub use cache::{
    commit_hf_ref, dir_size_bytes, find_cached_snapshot, find_cached_snapshot_with_legacy,
    find_cached_tokenizer, has_complete_weights, is_complete_exact_files,
    is_complete_model_snapshot, link_snapshot_to_blob, part_path_for,
};
pub use download::{
    DownloadFilter, DownloadedRepo, DownloadedShardedModel, HfLfsInfo, HfRepoInfo, HfSibling,
    HubOptions, download_exact_files_to_dir, download_repo_files, download_sharded_model_files,
    download_sharded_model_files_blocking,
};
pub use transfer::{download_single_file, download_single_file_with_progress};
pub use validate::{
    DEFAULT_HF_ENDPOINT, HubError, Result, bearer_header, build_hf_api_url,
    build_hf_dataset_resolve_url, build_hf_resolve_url, build_http_client, default_hf_cache_dir,
    no_downgrade_redirect_policy, parse_ref_target, read_hf_token_file, read_validated_ref,
    repo_cache_dirname, resolve_hf_token, validate_blob_id, validate_endpoint, validate_repo_id,
    validate_revision, validate_snapshot_sha,
};
