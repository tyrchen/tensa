//! Invoke the host in-process with no weights or network listener.
#![forbid(unsafe_code)]

use std::{
    error::Error,
    io::{self, Write},
};

use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use tensa_server::host::TensaHost;
use tower::ServiceExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let data = tempfile::tempdir()?;
    let host = TensaHost::builder().data_dir(data.path()).build().await?;
    let control = host.control();
    let response = host
        .router()
        .oneshot(Request::get("/health").body(Body::empty())?)
        .await?;
    let body = to_bytes(response.into_body(), 64 * 1024).await?;
    writeln!(io::stdout(), "{}", String::from_utf8_lossy(&body))?;
    writeln!(
        io::stdout(),
        "Registered checkpoints: {}",
        control.metrics().checkpoints.len()
    )?;
    control.request_shutdown();
    host.shutdown().await?;
    Ok(())
}
