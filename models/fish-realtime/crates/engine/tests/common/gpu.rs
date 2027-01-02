//! Shared GPU backend selection and HuggingFace cache discovery for golden real-checkpoint tests.

#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub type ActiveBackend = tensa_cuda::CudaContext;
#[cfg(target_os = "macos")]
pub type ActiveBackend = tensa_metal::MetalContext;

pub fn init_active_backend() -> Arc<ActiveBackend> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(ActiveBackend::new().unwrap_or_else(|e| panic!("metal init: {e}")))
    }
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    {
        Arc::new(ActiveBackend::with_ordinal(0).unwrap_or_else(|e| panic!("cuda init: {e}")))
    }
}

pub fn find_hf_snapshot(repo_slug: &str) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let snaps = Path::new(&home)
        .join(".cache/huggingface/hub")
        .join(format!("models--{repo_slug}"))
        .join("snapshots");
    let entries = std::fs::read_dir(&snaps).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.pop()
}

pub fn resolve_hf_model_dir(env_var: &str, repo_slug: &str) -> PathBuf {
    if let Some(p) = std::env::var_os(env_var) {
        return PathBuf::from(p);
    }
    find_hf_snapshot(repo_slug)
        .unwrap_or_else(|| panic!("no cached {repo_slug} snapshot found (or set {env_var})"))
}
