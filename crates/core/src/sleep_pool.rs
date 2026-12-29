//! Single-GPU Train-Serve Co-Location Sleepable Memory Pool (`clade:DES-559` §1, `clade:PLAN-130`
//! Phase 2.1).
//!
//! Provides a strongly-typed, zero-`unsafe` state machine (`Active <-> Sleeping`) for GPU buffers
//! tagged by role ([`PoolTag::Weights`], [`PoolTag::KvCache`], [`PoolTag::Optimizer`],
//! [`PoolTag::Activations`]):
//! - [`SleepLevel::OffloadToHost`]: copies resident GPU bytes into a [`PinnedHostBuffer`], frees
//!   physical GPU backing immediately, and verifies exact length & 64-bit FNV-1a integrity on
//!   [`SleepPool::wake`].
//! - [`SleepLevel::Discard`]: frees transient GPU buffers with `0` host RAM cost and reallocates
//!   zero-initialized device buffers on [`SleepPool::wake`].
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    device::{Backend, DeviceBuffer, Placement},
    error::{BackendError, Result},
    lifecycle::{LiveResourceSnapshot, ResourceLifecycle},
    pinned::PinnedHostBuffer,
    types::ByteSize,
};

/// Logical ownership tag of a GPU buffer managed by [`SleepPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolTag {
    /// Model parameters or adapters (typically preserved via [`SleepLevel::OffloadToHost`]).
    Weights,
    /// Inference/rollout KV caches (safely discardable via [`SleepLevel::Discard`]).
    KvCache,
    /// Optimizer first/second moment buffers.
    Optimizer,
    /// Intermediate activations or scratch buffers.
    Activations,
}

/// Sleep strategy applied when transitioning active GPU regions to the sleeping state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepLevel {
    /// Offload active GPU bytes into host (pinned when supported) memory and free GPU buffers;
    /// [`SleepPool::wake`] restores exact bytes and verifies integrity.
    OffloadToHost,
    /// Drop GPU buffers with zero host RAM overhead; [`SleepPool::wake`] reallocates zeroed GPU
    /// buffers of the original size and placement.
    Discard,
}

/// Explicit state-machine phase of a [`SleepPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepPoolState {
    /// All registered regions are resident on the compute device.
    Active,
    /// One or more regions have released their physical GPU allocations.
    Sleeping {
        /// Strategy used during the most recent `sleep()` transition.
        level: SleepLevel,
        /// Total device bytes released by `sleep()`.
        slept_bytes: usize,
        /// Number of regions currently asleep.
        slept_regions: usize,
    },
}

/// Summary returned by [`SleepPool::sleep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SleepReport {
    /// Applied sleep strategy.
    pub level: SleepLevel,
    /// Number of regions transitioned from device-resident to sleeping.
    pub regions_slept: usize,
    /// Device VRAM bytes released during this transition.
    pub vram_freed_bytes: usize,
    /// Host RAM bytes occupied by offloaded snapshots (`0` for [`SleepLevel::Discard`]).
    pub host_offloaded_bytes: usize,
}

/// Summary returned by [`SleepPool::wake`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WakeReport {
    /// Number of regions restored onto the compute device.
    pub regions_restored: usize,
    /// Device VRAM bytes reallocated during wake.
    pub vram_restored_bytes: usize,
    /// Host RAM bytes freed back to the OS after restoring offloaded snapshots.
    pub host_released_bytes: usize,
}

#[derive(Debug)]
enum RegionBacking<B: Backend> {
    Resident(B::Buffer),
    Offloaded { host: PinnedHostBuffer, fnv1a: u64 },
    Discarded,
}

#[derive(Debug)]
struct ManagedRegion<B: Backend> {
    tag: PoolTag,
    placement: Placement,
    len_bytes: usize,
    backing: RegionBacking<B>,
}

/// Deterministic 64-bit FNV-1a content fingerprint used to detect silent host-RAM corruption across
/// `sleep(OffloadToHost) -> wake()` roundtrips.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Backend-neutral sleepable GPU buffer pool for single-GPU train-serve co-location.
#[derive(Debug)]
pub struct SleepPool<B: Backend> {
    dev: Arc<B>,
    state: SleepPoolState,
    regions: BTreeMap<String, ManagedRegion<B>>,
    live_vram_bytes: usize,
    peak_vram_bytes: usize,
    offloaded_host_bytes: usize,
    wake_count: u64,
    sleep_count: u64,
}

impl<B: Backend> SleepPool<B> {
    /// Creates an empty active sleep pool bound to `dev`.
    #[must_use]
    pub fn new(dev: Arc<B>) -> Self {
        Self {
            dev,
            state: SleepPoolState::Active,
            regions: BTreeMap::new(),
            live_vram_bytes: 0,
            peak_vram_bytes: 0,
            offloaded_host_bytes: 0,
            wake_count: 0,
            sleep_count: 0,
        }
    }

    /// Current state-machine phase (`Active` or `Sleeping`).
    #[must_use]
    pub const fn state(&self) -> SleepPoolState {
        self.state
    }

    /// Currently resident GPU VRAM bytes managed by this pool.
    #[must_use]
    pub const fn live_vram_bytes(&self) -> usize {
        self.live_vram_bytes
    }

    /// Peak resident GPU VRAM bytes observed across the lifetime of this pool.
    #[must_use]
    pub const fn peak_vram_bytes(&self) -> usize {
        self.peak_vram_bytes
    }

    /// Host RAM bytes currently holding offloaded snapshots.
    #[must_use]
    pub const fn offloaded_host_bytes(&self) -> usize {
        self.offloaded_host_bytes
    }

    /// Number of registered regions (resident + sleeping).
    #[must_use]
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// Returns `true` when no regions are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Registers a resident GPU buffer under a unique `name` and [`PoolTag`].
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if the pool is currently sleeping, `name` is empty,
    /// or `name` is already registered.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        tag: PoolTag,
        placement: Placement,
        buf: B::Buffer,
    ) -> Result<()> {
        if !matches!(self.state, SleepPoolState::Active) {
            return Err(BackendError::InvalidArgs {
                kernel: "SleepPool::register",
                reason: "cannot register new buffers while SleepPool is sleeping".to_owned(),
            });
        }
        let key = name.into();
        if key.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: "SleepPool::register",
                reason: "region name must not be empty".to_owned(),
            });
        }
        if self.regions.contains_key(&key) {
            return Err(BackendError::InvalidArgs {
                kernel: "SleepPool::register",
                reason: format!("region `{key}` is already registered in SleepPool"),
            });
        }
        let len_bytes = buf.len_bytes();
        self.regions.insert(
            key,
            ManagedRegion {
                tag,
                placement,
                len_bytes,
                backing: RegionBacking::Resident(buf),
            },
        );
        self.live_vram_bytes = self.live_vram_bytes.saturating_add(len_bytes);
        self.peak_vram_bytes = self.peak_vram_bytes.max(self.live_vram_bytes);
        Ok(())
    }

    /// Borrows a resident device buffer by `name` (returns `None` if absent or currently sleeping).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&B::Buffer> {
        match self.regions.get(name)?.backing {
            RegionBacking::Resident(ref b) => Some(b),
            RegionBacking::Offloaded { .. } | RegionBacking::Discarded => None,
        }
    }

    /// Mutably borrows a resident device buffer by `name` (returns `None` if absent or sleeping).
    #[must_use]
    pub fn get_mut(&mut self, name: &str) -> Option<&mut B::Buffer> {
        match self.regions.get_mut(name)?.backing {
            RegionBacking::Resident(ref mut b) => Some(b),
            RegionBacking::Offloaded { .. } | RegionBacking::Discarded => None,
        }
    }

    /// Transitions matching resident regions (`tags = None` sleeps all regions; `Some(filter)`
    /// sleeps only matching [`PoolTag`]s) out of device VRAM using `level`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if the pool is already sleeping, or propagates
    /// device readback / pinned-host allocation errors while keeping un-slept regions intact.
    pub fn sleep(&mut self, level: SleepLevel, tags: Option<&[PoolTag]>) -> Result<SleepReport> {
        if !matches!(self.state, SleepPoolState::Active) {
            return Err(BackendError::InvalidArgs {
                kernel: "SleepPool::sleep",
                reason: "SleepPool is already sleeping; call wake() first".to_owned(),
            });
        }

        // First stage host snapshots (for OffloadToHost) before dropping any GPU buffers so a
        // mid-way allocation/readback failure leaves the pool completely Active and uncorrupted.
        let target_keys: Vec<String> = self
            .regions
            .iter()
            .filter(|(_, r)| {
                matches!(r.backing, RegionBacking::Resident(_))
                    && tags.is_none_or(|allowed| allowed.contains(&r.tag))
            })
            .map(|(k, _)| k.clone())
            .collect();

        if target_keys.is_empty() {
            return Ok(SleepReport {
                level,
                regions_slept: 0,
                vram_freed_bytes: 0,
                host_offloaded_bytes: 0,
            });
        }

        let mut staged: Vec<(String, RegionBacking<B>, usize, usize)> =
            Vec::with_capacity(target_keys.len());

        for key in &target_keys {
            let Some(region) = self.regions.get(key) else {
                continue;
            };
            let RegionBacking::Resident(ref dev_buf) = region.backing else {
                continue;
            };
            let n = region.len_bytes;
            match level {
                SleepLevel::OffloadToHost => {
                    let mut pinned = self.dev.alloc_pinned_host(n)?;
                    if n > 0 {
                        let dst = pinned.slice_mut_checked(n, "SleepPool::sleep")?;
                        self.dev.read_device_bytes_at(dev_buf, 0, dst)?;
                    }
                    let checksum = fnv1a_64(pinned.slice_checked(n, "SleepPool::sleep")?);
                    staged.push((
                        key.clone(),
                        RegionBacking::Offloaded {
                            host: pinned,
                            fnv1a: checksum,
                        },
                        n,
                        n,
                    ));
                }
                SleepLevel::Discard => {
                    staged.push((key.clone(), RegionBacking::Discarded, n, 0));
                }
            }
        }

        let mut vram_freed = 0_usize;
        let mut host_used = 0_usize;
        let regions_slept = staged.len();
        for (key, new_backing, dev_bytes, host_bytes) in staged {
            if let Some(region) = self.regions.get_mut(&key) {
                // Dropping the previous Resident(B::Buffer) releases physical GPU memory now.
                region.backing = new_backing;
                vram_freed = vram_freed.saturating_add(dev_bytes);
                host_used = host_used.saturating_add(host_bytes);
            }
        }

        self.live_vram_bytes = self.live_vram_bytes.saturating_sub(vram_freed);
        self.offloaded_host_bytes = self.offloaded_host_bytes.saturating_add(host_used);
        self.sleep_count = self.sleep_count.saturating_add(1);
        self.state = SleepPoolState::Sleeping {
            level,
            slept_bytes: vram_freed,
            slept_regions: regions_slept,
        };

        Ok(SleepReport {
            level,
            regions_slept,
            vram_freed_bytes: vram_freed,
            host_offloaded_bytes: host_used,
        })
    }

    /// Restores every sleeping region back onto the compute device and verifies exact length and
    /// FNV-1a checksum integrity for all [`SleepLevel::OffloadToHost`] regions.
    ///
    /// If GPU allocation fails mid-wake (e.g. OOM), the pool remains safely in `Sleeping` with
    /// all host snapshots intact so the caller can retry once memory pressure subsides.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if the pool is already `Active`, or propagates GPU
    /// allocation / integrity errors.
    pub fn wake(&mut self) -> Result<WakeReport> {
        if !matches!(self.state, SleepPoolState::Sleeping { .. }) {
            return Err(BackendError::InvalidArgs {
                kernel: "SleepPool::wake",
                reason: "SleepPool is not sleeping".to_owned(),
            });
        }

        let sleeping_keys: Vec<String> = self
            .regions
            .iter()
            .filter(|(_, r)| !matches!(r.backing, RegionBacking::Resident(_)))
            .map(|(k, _)| k.clone())
            .collect();

        // Stage all restored GPU allocations before mutating region state so OOM keeps host backups
        // completely intact for retry.
        let mut restored: Vec<(String, B::Buffer, usize, usize)> =
            Vec::with_capacity(sleeping_keys.len());

        for key in &sleeping_keys {
            let Some(region) = self.regions.get(key) else {
                continue;
            };
            let n = region.len_bytes;
            match &region.backing {
                RegionBacking::Offloaded { host, fnv1a } => {
                    let src = host.slice_checked(n, "SleepPool::wake")?;
                    let actual = fnv1a_64(src);
                    if actual != *fnv1a {
                        return Err(BackendError::Execution(format!(
                            "SleepPool::wake checksum mismatch for offloaded region `{key}` \
                             (expected {fnv1a:#018x}, got {actual:#018x})"
                        )));
                    }
                    let mut dev_buf = self.dev.alloc_buffer(n, region.placement)?;
                    if n > 0 {
                        self.dev.write_device_bytes_at(&mut dev_buf, 0, src)?;
                    }
                    restored.push((key.clone(), dev_buf, n, n));
                }
                RegionBacking::Discarded => {
                    let dev_buf = self.dev.alloc_zeroed_buffer(n, region.placement)?;
                    restored.push((key.clone(), dev_buf, n, 0));
                }
                RegionBacking::Resident(_) => {}
            }
        }

        let mut vram_restored = 0_usize;
        let mut host_released = 0_usize;
        let regions_restored = restored.len();
        for (key, dev_buf, dev_bytes, host_bytes) in restored {
            if let Some(region) = self.regions.get_mut(&key) {
                // Dropping Offloaded { host } releases pinned host RAM immediately.
                region.backing = RegionBacking::Resident(dev_buf);
                vram_restored = vram_restored.saturating_add(dev_bytes);
                host_released = host_released.saturating_add(host_bytes);
            }
        }

        self.live_vram_bytes = self.live_vram_bytes.saturating_add(vram_restored);
        self.peak_vram_bytes = self.peak_vram_bytes.max(self.live_vram_bytes);
        self.offloaded_host_bytes = self.offloaded_host_bytes.saturating_sub(host_released);
        self.wake_count = self.wake_count.saturating_add(1);
        self.state = SleepPoolState::Active;

        Ok(WakeReport {
            regions_restored,
            vram_restored_bytes: vram_restored,
            host_released_bytes: host_released,
        })
    }

    /// Releases every managed device buffer and host snapshot immediately, returning the pool to
    /// an empty `Active` state with zero live or offloaded bytes.
    pub fn clear(&mut self) {
        self.regions.clear();
        self.live_vram_bytes = 0;
        self.offloaded_host_bytes = 0;
        self.state = SleepPoolState::Active;
    }
}

impl<B: Backend> ResourceLifecycle for SleepPool<B> {
    type Error = BackendError;

    fn flush_pending(&self) -> Result<()> {
        Ok(())
    }

    fn reclaim_idle(&self) -> Result<()> {
        Ok(())
    }

    fn resource_snapshot(&self) -> LiveResourceSnapshot {
        LiveResourceSnapshot {
            live_bytes: ByteSize(self.live_vram_bytes),
            peak_live_bytes: ByteSize(self.peak_vram_bytes),
            cached_bytes: ByteSize(self.offloaded_host_bytes),
            cache_hits: self.wake_count,
            cache_misses: self.sleep_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fnv1a_64_detects_single_bit_flip() {
        let a = b"tensa-sleep-pool-payload-v1";
        let mut b = *a;
        b[12] ^= 0x01;
        assert_ne!(fnv1a_64(a), fnv1a_64(&b));
        assert_eq!(fnv1a_64(a), fnv1a_64(a));
    }
}
