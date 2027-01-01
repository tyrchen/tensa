//! Re-exports of zero-Python Hugging Face dataset pull (`hf:org/repo[:subset][:split]`) and Hub
//! push (`tensa push` / `--push-to-hub`) shared with `tensa-server`.
#![forbid(unsafe_code)]

pub use tensa_server_builtins::hf_hub::{
    PushHubOptions, push_to_hf_hub, push_to_hf_hub_blocking, require_hf_token,
    resolve_dataset_input, set_client_version,
};
