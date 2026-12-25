//! Deterministic counter-based Philox-4x32-10 PRNG (`clade:DES-497`, M1-PR1).
//!
//! Matches the exact Salmon et al. (2011) Philox-4x32-10 specification used by PyTorch, JAX, and
//! Triton so GPU (Metal / CUDA) and CPU produce bit-identical uniform, normal (Box-Muller), and
//! Bernoulli dropout streams, and Activation Checkpointing can reproduce masks from a 16-byte
//! `(seed, offset)` checkpoint.
#![forbid(unsafe_code)]

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Deterministic `(seed, offset)` state snapshot (16 bytes) for reproducible RNG and Activation
/// Checkpointing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhiloxState {
    /// 64-bit RNG key (`seed`).
    pub seed: u64,
    /// Monotonically increasing counter offset in 4-word blocks.
    pub offset: u64,
}

impl PhiloxState {
    /// Creates a new Philox state initialized at offset `0`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { seed, offset: 0 }
    }

    /// Reserves `num_elements` output floats and returns the starting [`PhiloxState`] for this
    /// launch while advancing `self.offset`.
    pub const fn reserve(&mut self, num_elements: usize) -> Self {
        let snapshot = *self;
        let blocks = (num_elements as u64).div_ceil(4);
        self.offset = self.offset.wrapping_add(blocks);
        snapshot
    }
}

#[inline(always)]
const fn mul_hi_lo(a: u32, b: u32) -> (u32, u32) {
    let prod = (a as u64) * (b as u64);
    ((prod >> 32) as u32, prod as u32)
}

/// Evaluates 10 rounds of Philox-4x32 for `(seed, counter)`, returning 4 independent `u32` words.
#[inline]
#[must_use]
pub const fn philox4x32_10(seed: u64, counter: u64) -> [u32; 4] {
    let mut k0 = seed as u32;
    let mut k1 = (seed >> 32) as u32;
    let mut c0 = counter as u32;
    let mut c1 = (counter >> 32) as u32;
    let mut c2 = 0_u32;
    let mut c3 = 0_u32;

    let mut round = 0;
    while round < 10 {
        let (hi0, lo0) = mul_hi_lo(PHILOX_M0, c0);
        let (hi1, lo1) = mul_hi_lo(PHILOX_M1, c2);
        let n0 = hi1 ^ c1 ^ k0;
        let n1 = lo1;
        let n2 = hi0 ^ c3 ^ k1;
        let n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 = k0.wrapping_add(PHILOX_W0);
        k1 = k1.wrapping_add(PHILOX_W1);
        round += 1;
    }
    [c0, c1, c2, c3]
}

/// Maps a `u32` Philox output to `(0, 1]` uniform `f32` (strictly positive for Box-Muller `ln`).
#[inline]
#[must_use]
pub fn u32_to_uniform_open0_closed1(x: u32) -> f32 {
    // 24-bit mantissa precision in (0, 1]
    const INV_24: f32 = 1.0 / 16_777_216.0;
    (((x >> 8) as f32) + 0.5) * INV_24
}

/// Generates 4 uniform `f32` samples in `[low, high)` from `(seed, counter)`.
#[inline]
#[must_use]
pub fn philox_uniform4(seed: u64, counter: u64, low: f32, high: f32) -> [f32; 4] {
    let w = philox4x32_10(seed, counter);
    let span = high - low;
    [
        low + u32_to_uniform_open0_closed1(w[0]) * span,
        low + u32_to_uniform_open0_closed1(w[1]) * span,
        low + u32_to_uniform_open0_closed1(w[2]) * span,
        low + u32_to_uniform_open0_closed1(w[3]) * span,
    ]
}

/// Generates 4 Gaussian `N(mean, std^2)` samples via Box-Muller transform from `(seed, counter)`.
#[inline]
#[must_use]
pub fn philox_normal4(seed: u64, counter: u64, mean: f32, std: f32) -> [f32; 4] {
    let w = philox4x32_10(seed, counter);
    let u0 = u32_to_uniform_open0_closed1(w[0]);
    let u1 = u32_to_uniform_open0_closed1(w[1]);
    let u2 = u32_to_uniform_open0_closed1(w[2]);
    let u3 = u32_to_uniform_open0_closed1(w[3]);

    let r0 = (-2.0_f32 * u0.ln()).sqrt();
    let t0 = std::f32::consts::TAU * u1;
    let r1 = (-2.0_f32 * u2.ln()).sqrt();
    let t1 = std::f32::consts::TAU * u3;

    [
        mean + std * (r0 * t0.cos()),
        mean + std * (r0 * t0.sin()),
        mean + std * (r1 * t1.cos()),
        mean + std * (r1 * t1.sin()),
    ]
}
