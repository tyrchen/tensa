//! Dynamic reverse-mode automatic differentiation with arbitrary-order derivatives
//! (`create_graph = true`) and fused `tensa-ops` [`CustomFunction`] super-ops (`clade:DES-497`,
//! M1-PR2).
#![forbid(unsafe_code)]

pub mod context;
pub mod custom;
pub mod error;
pub mod variable;

pub use context::{GradModeGuard, enable_grad, is_grad_enabled, no_grad, set_grad_enabled};
pub use custom::{
    CustomFunction, FunctionCtx, FusedAppleCceFn, FusedCausalSdpaFn, FusedRmsNormFn, FusedSwiGluFn,
    apply_custom,
};
pub use error::{AutogradError, Result};
pub use variable::{GradHook, GradNode, VarId, Variable, grad, unbroadcast_var};
