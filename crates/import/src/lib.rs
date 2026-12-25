//! Zero-Python PyTorch `torch.export` (ATen Core IR) Importer & Trainable Native `Module<B>`
//! Runtime (`clade:DES-497`, M5-PR1).
#![forbid(unsafe_code)]

pub mod error;
pub mod module;
pub mod schema;

pub use error::{ImportError, Result};
pub use module::ImportedModule;
pub use schema::{
    AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, NodeArg,
    SUPPORTED_ATEN_OPS,
};
