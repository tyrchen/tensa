//! Model-agnostic adapter kit shared by built-in and external third-party
//! [`crate::host::ModelAdapter`] implementations (`clade:DES-566`).
//!
//! Everything in this module has zero model-crate dependencies so external repositories can build
//! custom adapters, HTTP bridges, and managed on-demand model loaders on top of `tensa-server`
//! without duplicating lifecycle or error-envelope boilerplate.
#![forbid(unsafe_code)]

pub mod chat_bridges;
pub mod managed;

pub use chat_bridges::{CountersMetricsSource, json_bad_request};
pub use managed::{Checkpoint, insert_model, mount_once};
