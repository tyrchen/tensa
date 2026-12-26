//! Pass Gemma and Qwen directories, in that order, and set TENSA_TOKEN to a random bearer token.
//! Try GET /ready or GET /v1/models with an Authorization header. Press Ctrl-C to drain.
#![forbid(unsafe_code)]

use std::{env, error::Error};

use axum::{
    Router,
    extract::{Request, State},
    http::{StatusCode, header::AUTHORIZATION},
    middleware::{Next, from_fn_with_state},
    response::Response,
    routing::get,
};
use tensa_server::host::TensaHost;
use tensa_server_builtins::{Gemma4, Qwen4};
use tokio::net::TcpListener;

async fn require_auth(
    State(expected): State<blake3::Hash>,
    request: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    let token = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.as_bytes().strip_prefix(b"Bearer "))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    // BLAKE3 hash equality compares fixed-size digests in constant time.
    if blake3::hash(token) != expected {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(next.run(request).await)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut dirs = env::args_os().skip(1);
    let gemma = dirs.next().ok_or("expected a Gemma 4 directory")?;
    let qwen = dirs.next().ok_or("expected a Qwen 4 directory")?;
    let token = env::var("TENSA_TOKEN")?;
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("TENSA_TOKEN must be a nonempty ASCII token without whitespace".into());
    }
    let expected = blake3::hash(token.as_bytes());
    drop(token);
    let listener = TcpListener::bind("127.0.0.1:8080").await?;
    let host = TensaHost::builder()
        .data_dir("./service-data")
        .register(Gemma4::new("gemma", gemma).alias("fast"))
        .register(Qwen4::new("qwen", qwen).alias("reasoning"))
        .default_chat_model("gemma")
        .build()
        .await?;

    let inference = host
        .router()
        .layer(from_fn_with_state(expected, require_auth));
    let app = Router::new()
        .merge(inference)
        .route("/ready", get(|| async { "ready" }));
    let control = host.control();
    let shutdown = host.shutdown_signal();
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => control.request_shutdown(),
                () = shutdown.wait() => {}
            }
        })
        .await;
    host.shutdown().await?;
    Ok(result?)
}
