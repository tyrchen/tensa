//! Backend-neutral Automatic Mixed Precision (`Autocast`) policy and thread-local scope guard
//! (`clade:DES-545` §2.1, `clade:DES-497`).
//!
//! Living in `tensa-core` breaks the `tensa-autograd` <-> `tensa-graph` dependency cycle so
//! autograd operators, `tensa-nn` layers, and `tensa-graph` step runners share one canonical
//! thread-local precision context and weight-cast cache epoch.
#![forbid(unsafe_code)]

use std::{
    cell::{Cell, RefCell},
    sync::atomic::{AtomicU64, Ordering},
};

use crate::fp8::DType;

/// Active automatic mixed-precision policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AutocastPolicy {
    /// Disabled: all operations run in their input precision (FP32).
    #[default]
    Off,
    /// BF16 Tensor Core / NAX compute with FP32 master weights, norms, softmax, and reductions.
    Bf16,
    /// FP16 Tensor Core compute paired with dynamic loss scaling (`GradScaler`).
    Fp16,
    /// FP8 E4M3 compute paired with delayed per-tensor/blockwise amax scaling (`Fp8DelayedScaler`).
    Fp8E4M3,
}

/// Op-level precision category used by [`AutocastPolicy::target_dtype`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AmpOpClass {
    /// GEMM / Linear / Conv / SDPA (safe & 2x-4x faster in low precision).
    MatrixCompute,
    /// Softmax / LogSoftmax / LayerNorm / RMSNorm / Exp / Log / Loss / Reductions (always FP32).
    NumericSensitive,
    /// Elementwise Add / Mul / Cat (promote to widest input dtype).
    Promote,
}

impl AutocastPolicy {
    /// Resolves the compute [`DType`] for `op_class` under this autocast policy.
    #[must_use]
    pub const fn target_dtype(self, op_class: AmpOpClass, input_dtype: DType) -> DType {
        match (self, op_class) {
            (Self::Off, _) | (_, AmpOpClass::Promote) => input_dtype,
            (_, AmpOpClass::NumericSensitive) => DType::F32,
            (Self::Bf16, AmpOpClass::MatrixCompute) => DType::BF16,
            (Self::Fp16, AmpOpClass::MatrixCompute) => DType::F16,
            (Self::Fp8E4M3, AmpOpClass::MatrixCompute) => DType::F8E4M3,
        }
    }

    /// Returns `true` when autocast is active (not [`Self::Off`]).
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Monotonic step/parameter version token used by autocast weight-view caches to avoid redundant
/// FP32 -> BF16/FP16/FP8 casts within a single optimization step (`clade:DES-545` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct AutocastEpoch(u64);

impl AutocastEpoch {
    /// Raw monotonic counter value.
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

static AUTOCAST_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Returns the current global [`AutocastEpoch`].
#[inline]
#[must_use]
pub fn current_autocast_epoch() -> AutocastEpoch {
    AutocastEpoch(AUTOCAST_EPOCH.load(Ordering::Acquire))
}

/// Advances the global [`AutocastEpoch`] after parameter updates, invalidating per-step cached
/// low-precision weight views.
#[inline]
pub fn bump_autocast_epoch() -> AutocastEpoch {
    let prev = AUTOCAST_EPOCH.fetch_add(1, Ordering::AcqRel);
    AutocastEpoch(prev.wrapping_add(1))
}

thread_local! {
    static AUTOCAST_POLICY: Cell<AutocastPolicy> = const { Cell::new(AutocastPolicy::Off) };
    static AUTOCAST_EXIT_HOOKS: RefCell<Vec<fn()>> = const { RefCell::new(Vec::new()) };
}

/// Registers an idempotent thread-local cleanup hook invoked whenever the outermost
/// [`AutocastGuard`] exits back to [`AutocastPolicy::Off`] (including panic unwinds).
///
/// Higher crates (such as `tensa-autograd`) use this to release thread-local weight-cast buffer
/// caches so zero GPU/Metal/CUDA allocations remain pinned after an autocast scope finishes.
pub fn register_autocast_exit_hook(hook: fn()) {
    AUTOCAST_EXIT_HOOKS.with(|cell| {
        let mut hooks = cell.borrow_mut();
        let addr = hook as usize;
        if !hooks.iter().any(|&h| (h as usize) == addr) {
            hooks.push(hook);
        }
    });
}

/// Returns the calling thread's active [`AutocastPolicy`].
#[inline]
#[must_use]
pub fn current_autocast() -> AutocastPolicy {
    AUTOCAST_POLICY.with(Cell::get)
}

/// RAII scope guard restoring the prior [`AutocastPolicy`] on drop (including early returns and
/// panics).
#[derive(Debug)]
pub struct AutocastGuard {
    prev: AutocastPolicy,
}

impl AutocastGuard {
    /// Activates `policy` on the current thread until dropped.
    #[must_use]
    pub fn enter(policy: AutocastPolicy) -> Self {
        let prev = AUTOCAST_POLICY.with(|c| c.replace(policy));
        Self { prev }
    }
}

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        AUTOCAST_POLICY.with(|c| c.set(self.prev));
        if self.prev == AutocastPolicy::Off {
            let hooks: Vec<fn()> = AUTOCAST_EXIT_HOOKS.with(|cell| cell.borrow().clone());
            for hook in hooks {
                hook();
            }
        }
    }
}

/// Runs `f` with `policy` active on the current thread.
pub fn autocast<R>(policy: AutocastPolicy, f: impl FnOnce() -> R) -> R {
    let _guard = AutocastGuard::enter(policy);
    f()
}

#[cfg(test)]
mod tests {
    use super::{
        AmpOpClass, AutocastGuard, AutocastPolicy, autocast, bump_autocast_epoch, current_autocast,
        current_autocast_epoch,
    };
    use crate::fp8::DType;

    #[test]
    fn test_should_resolve_target_dtypes_for_all_autocast_policies() {
        assert_eq!(
            AutocastPolicy::Off.target_dtype(AmpOpClass::MatrixCompute, DType::F32),
            DType::F32
        );
        assert!(!AutocastPolicy::Off.is_enabled());
        assert!(AutocastPolicy::Bf16.is_enabled());
        assert_eq!(
            AutocastPolicy::Bf16.target_dtype(AmpOpClass::MatrixCompute, DType::F32),
            DType::BF16
        );
        assert_eq!(
            AutocastPolicy::Fp16.target_dtype(AmpOpClass::MatrixCompute, DType::F32),
            DType::F16
        );
        assert_eq!(
            AutocastPolicy::Fp8E4M3.target_dtype(AmpOpClass::MatrixCompute, DType::F32),
            DType::F8E4M3
        );
        assert_eq!(
            AutocastPolicy::Bf16.target_dtype(AmpOpClass::NumericSensitive, DType::BF16),
            DType::F32
        );
        assert_eq!(
            AutocastPolicy::Fp8E4M3.target_dtype(AmpOpClass::Promote, DType::BF16),
            DType::BF16
        );
    }

    #[test]
    fn test_should_nest_and_restore_autocast_guards_including_on_unwind() {
        assert_eq!(current_autocast(), AutocastPolicy::Off);
        autocast(AutocastPolicy::Bf16, || {
            assert_eq!(current_autocast(), AutocastPolicy::Bf16);
            let inner = AutocastGuard::enter(AutocastPolicy::Fp8E4M3);
            assert_eq!(current_autocast(), AutocastPolicy::Fp8E4M3);
            drop(inner);
            assert_eq!(current_autocast(), AutocastPolicy::Bf16);
        });
        assert_eq!(current_autocast(), AutocastPolicy::Off);

        let res = std::panic::catch_unwind(|| {
            let _g = AutocastGuard::enter(AutocastPolicy::Fp16);
            assert_eq!(current_autocast(), AutocastPolicy::Fp16);
            panic!("simulated failure inside autocast");
        });
        assert!(res.is_err());
        assert_eq!(current_autocast(), AutocastPolicy::Off);
    }

    #[test]
    fn test_should_monotonically_advance_autocast_epoch() {
        let e0 = current_autocast_epoch();
        let e1 = bump_autocast_epoch();
        let e2 = current_autocast_epoch();
        assert!(e1.raw() > e0.raw());
        assert!(e2.raw() >= e1.raw());
    }
}
