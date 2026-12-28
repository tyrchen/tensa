//! Zero-Python PyTorch `torch.export` (ATen Core IR) Importer, FX → `tensa-graph` Lowering Pass,
//! Layer-by-Layer Parity Verifier, and Trainable Native `Module<B>` Runtime (`clade:DES-497`,
//! M5-PR1, `clade:PLAN-125` PR-7.2).
#![forbid(unsafe_code)]

pub mod error;
pub mod lower;
pub mod module;
pub mod ops_eval;
mod ops_eval_helpers;
pub mod schema;
pub mod verify;

pub use error::{ImportError, Result};
pub use lower::{FxLoweringReport, LoweredFxProgram, analyze_fx_lowering, lower_fx_to_graph};
pub use module::{ForwardTrace, ImportedModule};
pub use schema::{
    AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, NodeArg,
    SUPPORTED_ATEN_OPS,
};
pub use verify::{ImportVerifyReport, LayerParityEntry, verify_program_against_reference};
