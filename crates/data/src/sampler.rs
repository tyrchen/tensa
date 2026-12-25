//! Deterministic, checkpointable samplers for fault-tolerant single-device training
//! (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Serializable cursor snapshot enabling exact mid-epoch resume after interruption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SamplerCheckpoint {
    /// Deterministic shuffle seed.
    pub seed: u64,
    /// Current epoch number (`0`-indexed).
    pub epoch: u64,
    /// Number of samples already yielded in the current epoch.
    pub cursor: usize,
}

/// Sample index generator for a [`crate::DataLoader`].
pub trait Sampler: Send + Sync {
    /// Produces the ordered list of dataset indices for the remainder of the current epoch.
    fn indices(&self) -> Vec<usize>;
}

/// Deterministic sequential sampler `0..len`.
#[derive(Debug, Clone, Copy)]
pub struct SequentialSampler {
    len: usize,
    cursor: usize,
}

impl SequentialSampler {
    /// Creates a sequential sampler over `0..len`.
    #[must_use]
    pub const fn new(len: usize) -> Self {
        Self { len, cursor: 0 }
    }

    /// Resumes from sample offset `cursor`.
    #[must_use]
    pub const fn from_cursor(len: usize, cursor: usize) -> Self {
        Self { len, cursor }
    }
}

impl Sampler for SequentialSampler {
    fn indices(&self) -> Vec<usize> {
        (self.cursor.min(self.len)..self.len).collect()
    }
}

/// Seeded SplitMix64 Fisher-Yates shuffle sampler with exact mid-epoch [`SamplerCheckpoint`]
/// resume.
#[derive(Debug, Clone, Copy)]
pub struct DeterministicShuffleSampler {
    len: usize,
    seed: u64,
    epoch: u64,
    cursor: usize,
}

impl DeterministicShuffleSampler {
    /// Creates a seeded shuffle sampler for `len` items at epoch `0`.
    #[must_use]
    pub const fn new(len: usize, seed: u64) -> Self {
        Self {
            len,
            seed,
            epoch: 0,
            cursor: 0,
        }
    }

    /// Sets the epoch (deterministically alters the permutation per epoch).
    #[must_use]
    pub const fn with_epoch(mut self, epoch: u64) -> Self {
        self.epoch = epoch;
        self
    }

    /// Restores a sampler from a saved [`SamplerCheckpoint`].
    #[must_use]
    pub const fn from_checkpoint(len: usize, ckpt: SamplerCheckpoint) -> Self {
        Self {
            len,
            seed: ckpt.seed,
            epoch: ckpt.epoch,
            cursor: ckpt.cursor,
        }
    }

    /// Captures a resumable [`SamplerCheckpoint`] at `cursor`.
    #[must_use]
    pub const fn checkpoint_at(&self, cursor: usize) -> SamplerCheckpoint {
        SamplerCheckpoint {
            seed: self.seed,
            epoch: self.epoch,
            cursor,
        }
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

impl Sampler for DeterministicShuffleSampler {
    fn indices(&self) -> Vec<usize> {
        let mut perm: Vec<usize> = (0..self.len).collect();
        let mut state = self.seed ^ self.epoch.wrapping_mul(0x517C_C1B7_2722_0A95);
        for i in (1..self.len).rev() {
            state = splitmix64(state);
            let j = (state as usize) % (i + 1);
            perm.swap(i, j);
        }
        perm.split_off(self.cursor.min(self.len))
    }
}
