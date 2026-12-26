//! Serve a local Gemma 4 checkpoint on loopback. Pass its directory as the first argument.
#![forbid(unsafe_code)]

use std::{env, error::Error};

use tensa_server::host::TensaHost;
use tensa_server_builtins::Gemma4;
use tokio::net::TcpListener;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let dir = env::args_os()
        .nth(1)
        .ok_or("expected a Gemma 4 directory")?;
    let listener = TcpListener::bind("127.0.0.1:8080").await?;
    let host = TensaHost::builder()
        .data_dir("./gemma-data")
        .register(Gemma4::new("local", dir))
        .build()
        .await?;

    let serving = host.serve_tcp(listener);
    tokio::pin!(serving);
    let result = tokio::select! {
        result = &mut serving => result,
        _ = tokio::signal::ctrl_c() => {
            host.control().request_shutdown();
            serving.await
        }
    };
    host.shutdown().await?;
    Ok(result?)
}
