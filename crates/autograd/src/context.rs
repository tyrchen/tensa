//! Thread-local gradient recording mode (`no_grad`, `enable_grad`, [`NoGradGuard`]) matching
//! PyTorch semantics (`clade:DES-497`, M1-PR2).
#![forbid(unsafe_code)]

use std::cell::Cell;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Returns `true` if gradient tape recording is currently enabled on this thread.
#[must_use]
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// Sets gradient recording mode on the current thread and returns the previous value.
pub fn set_grad_enabled(enabled: bool) -> bool {
    GRAD_ENABLED.with(|c| c.replace(enabled))
}

/// RAII scope guard that restores the prior gradient recording state on drop (even across unwinds).
#[derive(Debug)]
pub struct GradModeGuard {
    prev: bool,
}

impl GradModeGuard {
    /// Disables gradient tracking until this guard is dropped.
    #[must_use]
    pub fn no_grad() -> Self {
        Self {
            prev: set_grad_enabled(false),
        }
    }

    /// Enables gradient tracking until this guard is dropped (e.g. inside `create_graph = true`).
    #[must_use]
    pub fn enable_grad() -> Self {
        Self {
            prev: set_grad_enabled(true),
        }
    }
}

impl Drop for GradModeGuard {
    fn drop(&mut self) {
        set_grad_enabled(self.prev);
    }
}

/// Executes `f` with gradient tape recording disabled (zero graph memory overhead).
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    let _guard = GradModeGuard::no_grad();
    f()
}

/// Executes `f` with gradient tape recording enabled (used internally for higher-order AD).
pub fn enable_grad<R>(f: impl FnOnce() -> R) -> R {
    let _guard = GradModeGuard::enable_grad();
    f()
}
