//! Lightweight persistent hardware micro-autotune cache (`clade:RES-233`, P2).
//!
//! Inspired by CubeCL's persistent tuning cache: on first execution on an unseen GPU, runs a
//! sub-5ms micro-benchmark comparing `BM=32` vs `BM=64` Tensor Core / NAX tile dispatch for
//! `bf16_gemm_nn` and persists the winning threshold to `~/.cache/tensa/train_autotune_v1.json`
//! keyed by `(backend_kind, device_name)`. Subsequent runs hit the disk cache in microseconds.
//!
//! Set `TENSA_AUTOTUNE=0` to bypass probing and use conservative defaults.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceKind, Placement, Result};

use crate::SharedTrainOps;

/// Default `M` threshold above which `bf16_gemm_nn` switches from `BM=32` to `BM=64` tiles.
pub const DEFAULT_BM64_MIN_M: usize = 48;

/// Persisted per-GPU training kernel tuning profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainAutotuneProfile {
    /// Minimum `M` rows at which `bf16_gemm_nn` prefers the `BM=64, BN=64` kernel over `BM=32`.
    /// Set to `usize::MAX` (serialized as `u64::MAX`) to always prefer `BM=32`.
    pub bm64_min_m: usize,
}

impl Default for TrainAutotuneProfile {
    fn default() -> Self {
        Self {
            bm64_min_m: DEFAULT_BM64_MIN_M,
        }
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AutotuneDiskFile {
    version: u32,
    devices: BTreeMap<String, TrainAutotuneProfile>,
}

fn cache_key(kind: DeviceKind, device_name: &str) -> String {
    let prefix = match kind {
        DeviceKind::Metal => "metal",
        DeviceKind::Cuda => "cuda",
        DeviceKind::Cpu => "cpu",
    };
    format!("{prefix}:{}", device_name.trim())
}

fn default_cache_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("TENSA_AUTOTUNE_CACHE")
        && !explicit.trim().is_empty()
    {
        return Some(PathBuf::from(explicit));
    }
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("tensa")
            .join("train_autotune_v1.json"),
    )
}

fn autotune_disabled() -> bool {
    std::env::var("TENSA_AUTOTUNE").is_ok_and(|v| matches!(v.trim(), "0" | "false" | "off" | "no"))
}

#[allow(clippy::disallowed_methods)]
fn read_disk_cache(path: &Path) -> AutotuneDiskFile {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return AutotuneDiskFile {
            version: 1,
            devices: BTreeMap::new(),
        };
    };
    serde_json::from_str::<AutotuneDiskFile>(&raw).unwrap_or_else(|_| AutotuneDiskFile {
        version: 1,
        devices: BTreeMap::new(),
    })
}

#[allow(clippy::disallowed_methods)]
fn write_disk_cache(path: &Path, data: &AutotuneDiskFile) {
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let Ok(json) = serde_json::to_string_pretty(data) else {
        return;
    };
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, json).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Loads or micro-probes a [`TrainAutotuneProfile`] for `dev` and `ops`.
///
/// Always infallible in practice: if cache IO fails or the GPU lacks both `BM=32` and `BM=64`
/// matrix-unit GEMM kernels, falls back to [`TrainAutotuneProfile::default()`].
pub fn load_or_probe_profile<B: Backend>(dev: &B, ops: &SharedTrainOps<B>) -> TrainAutotuneProfile {
    if autotune_disabled() || !ops.has_bm64_nn_kernel() {
        return TrainAutotuneProfile::default();
    }
    let key = cache_key(dev.caps().kind, dev.device_name());
    let path_opt = default_cache_path();
    if let Some(path) = &path_opt {
        let cached = read_disk_cache(path);
        if let Some(&profile) = cached.devices.get(&key) {
            return profile;
        }
    }

    let profile = probe_bm64_threshold(dev, ops).unwrap_or_default();
    if let Some(path) = &path_opt {
        let mut disk = read_disk_cache(path);
        disk.version = 1;
        disk.devices.insert(key, profile);
        write_disk_cache(path, &disk);
    }
    profile
}

fn probe_bm64_threshold<B: Backend>(
    dev: &B,
    ops: &SharedTrainOps<B>,
) -> Result<TrainAutotuneProfile> {
    // Representative hidden-projection backward shape: K=1536, N=1536 (~5.2 MiB total temp VRAM).
    let max_m = 128_usize;
    let k = 1536_usize;
    let n = 1536_usize;
    let a = dev.alloc_zeroed_buffer(max_m * k * 2, Placement::Device)?;
    let b = dev.alloc_zeroed_buffer(k * n * 2, Placement::Device)?;
    let y = dev.alloc_zeroed_buffer(max_m * n * 2, Placement::Device)?;

    let time_kernel = |m: usize, use_bm64: bool| -> Result<u128> {
        // Warmup 1 launch + time 3 back-to-back launches in one command batch.
        {
            let mut batch = dev.begin_batch()?;
            ops.bf16_gemm_nn_with_tile(
                &mut batch,
                a.view(),
                b.view(),
                y.view(),
                m,
                k,
                n,
                1.0,
                0.0,
                use_bm64,
            )?;
            batch.commit_and_wait()?;
        }
        let t0 = Instant::now();
        {
            let mut batch = dev.begin_batch()?;
            for _ in 0..3 {
                ops.bf16_gemm_nn_with_tile(
                    &mut batch,
                    a.view(),
                    b.view(),
                    y.view(),
                    m,
                    k,
                    n,
                    1.0,
                    0.0,
                    use_bm64,
                )?;
            }
            batch.commit_and_wait()?;
        }
        Ok(t0.elapsed().as_nanos())
    };

    for &m in &[32_usize, 48, 64, 128] {
        let t32 = time_kernel(m, false)?;
        let t64 = time_kernel(m, true)?;
        if t64 < t32 {
            return Ok(TrainAutotuneProfile { bm64_min_m: m });
        }
    }
    Ok(TrainAutotuneProfile {
        bm64_min_m: usize::MAX,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::disallowed_methods, clippy::expect_used)]
    fn test_should_roundtrip_autotune_disk_cache_and_handle_corrupt_files() {
        let dir = std::env::temp_dir().join(format!("tensa_autotune_test_{}", std::process::id()));
        let path = dir.join("train_autotune_v1.json");
        let _ = std::fs::remove_dir_all(&dir);

        // Missing file -> empty default
        let empty = read_disk_cache(&path);
        assert!(empty.devices.is_empty());

        // Write + read roundtrip
        let mut disk = AutotuneDiskFile {
            version: 1,
            devices: BTreeMap::new(),
        };
        disk.devices.insert(
            cache_key(DeviceKind::Metal, "Apple M5 Pro"),
            TrainAutotuneProfile { bm64_min_m: 64 },
        );
        disk.devices.insert(
            cache_key(DeviceKind::Cuda, "Tesla T4"),
            TrainAutotuneProfile { bm64_min_m: 48 },
        );
        write_disk_cache(&path, &disk);
        let loaded = read_disk_cache(&path);
        assert_eq!(loaded.version, 1);
        assert_eq!(
            loaded.devices.get("metal:Apple M5 Pro"),
            Some(&TrainAutotuneProfile { bm64_min_m: 64 })
        );
        assert_eq!(
            loaded.devices.get("cuda:Tesla T4"),
            Some(&TrainAutotuneProfile { bm64_min_m: 48 })
        );

        // Corrupt JSON degrades gracefully
        std::fs::write(&path, "{not valid json").expect("write corrupt");
        let fallback = read_disk_cache(&path);
        assert!(fallback.devices.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
