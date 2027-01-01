//! Shared HTTP/SSE/TCP, payload builders, media-encoding, and Prometheus helpers for
//! `tensa-server-builtins` integration tests.
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::{
    io::Cursor,
    net::SocketAddr,
    sync::{Arc, OnceLock},
    time::Duration,
};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::{Value, json};
use tensa_core::Backend as _;
use tensa_server::{ShutdownSignal, serve_listener_with_shutdown};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    task::{JoinHandle, JoinSet},
};
use tower::ServiceExt;

pub fn shared_gpu_backend() -> Option<Arc<tensa::DefaultBackend>> {
    static BACKEND: OnceLock<Option<Arc<tensa::DefaultBackend>>> = OnceLock::new();
    BACKEND
        .get_or_init(|| tensa::DefaultBackend::open().ok().map(Arc::new))
        .clone()
}

async fn oneshot_bytes(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let (status, hdrs) = (resp.status(), resp.headers().clone());
    let bytes = to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .expect("read body")
        .to_vec();
    (status, hdrs, bytes)
}

pub async fn send_req(
    app: &Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut b = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        b = b.header(k, v);
    }
    oneshot_bytes(
        app,
        b.body(body.map_or_else(Body::empty, Body::from))
            .expect("req"),
    )
    .await
}

pub async fn send_raw_headers(
    app: &Router,
    method: Method,
    uri: &str,
    headers: Vec<(header::HeaderName, HeaderValue)>,
    body: Option<Vec<u8>>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut b = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        b = b.header(k, v);
    }
    oneshot_bytes(
        app,
        b.body(body.map_or_else(Body::empty, Body::from))
            .expect("req"),
    )
    .await
}

pub async fn get_req(app: &Router, uri: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
    send_req(app, Method::GET, uri, &[], None).await
}

pub async fn post_json_raw(
    app: &Router,
    uri: &str,
    payload: &Value,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    post_raw_bytes(app, uri, payload.to_string().as_bytes()).await
}

pub async fn post_raw_bytes(
    app: &Router,
    uri: &str,
    raw: &[u8],
) -> (StatusCode, HeaderMap, Vec<u8>) {
    send_req(
        app,
        Method::POST,
        uri,
        &[("content-type", "application/json")],
        Some(raw.to_vec()),
    )
    .await
}

pub async fn send_json_hdrs_text(
    app: &Router,
    method: Method,
    uri: &str,
    extra_headers: &[(&str, &str)],
    body: Option<Value>,
) -> (StatusCode, HeaderMap, String) {
    let mut hdrs = extra_headers.to_vec();
    let raw = body.map(|v| {
        hdrs.push(("content-type", "application/json"));
        v.to_string().into_bytes()
    });
    let (status, resp_headers, bytes) = send_req(app, method, uri, &hdrs, raw).await;
    (
        status,
        resp_headers,
        String::from_utf8_lossy(&bytes).into_owned(),
    )
}

pub async fn send_json_text(
    app: &Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, String) {
    let (status, _, text) = send_json_hdrs_text(app, method, uri, extra_headers, body).await;
    (status, text)
}

pub async fn post_json_text(app: &Router, uri: &str, body: Value) -> (StatusCode, String) {
    send_json_text(app, Method::POST, uri, Some(body), &[]).await
}

pub async fn get_text_plain(app: &Router, uri: &str) -> (StatusCode, String) {
    send_json_text(app, Method::GET, uri, None, &[]).await
}

pub async fn post_json_hdrs_text(
    app: &Router,
    uri: &str,
    body: Value,
) -> (StatusCode, HeaderMap, String) {
    send_json_hdrs_text(app, Method::POST, uri, &[], Some(body)).await
}

pub async fn get_hdrs_text(app: &Router, uri: &str) -> (StatusCode, HeaderMap, String) {
    send_json_hdrs_text(app, Method::GET, uri, &[], None).await
}

pub async fn post_json_parsed_val(app: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
    send_json_parsed(app, Method::POST, uri, Some(body)).await
}

pub async fn get_json_parsed_val(app: &Router, uri: &str) -> (StatusCode, Value) {
    send_json_parsed(app, Method::GET, uri, None).await
}

pub async fn post_json_parsed(app: &Router, uri: &str, payload: &Value) -> (StatusCode, Value) {
    let (status, _, bytes) = post_json_raw(app, uri, payload).await;
    let parsed = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "_raw": String::from_utf8_lossy(&bytes).to_string() }));
    (status, parsed)
}

pub async fn send_json_parsed(
    app: &Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let hdrs = if body.is_some() {
        &[("content-type", "application/json")][..]
    } else {
        &[]
    };
    let raw = body.map(|v| serde_json::to_vec(&v).expect("ser json"));
    let (status, _, bytes) = send_req(app, method, uri, hdrs, raw).await;
    let parsed = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes).to_string() }));
    (status, parsed)
}

pub async fn get_json_val(
    app: &Router,
    uri: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    let (s, _, b) = send_req(app, Method::GET, uri, headers, None).await;
    (s, serde_json::from_slice(&b).expect("json"))
}

pub fn parse_json(b: &[u8]) -> Value {
    serde_json::from_slice(b).expect("json")
}

pub fn parse_val(s: &str) -> Value {
    serde_json::from_str(s).expect("valid json")
}

pub async fn get_hdr(
    app: &Router,
    uri: &str,
    k: &str,
    v: &str,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    send_req(app, Method::GET, uri, &[(k, v)], None).await
}

pub async fn post_ok_json(app: &Router, uri: &str, payload: &Value) -> Value {
    let (s, _, b) = post_json_raw(app, uri, payload).await;
    assert_eq!(
        s,
        StatusCode::OK,
        "POST {uri} failed: {}",
        String::from_utf8_lossy(&b)
    );
    parse_json(&b)
}

pub async fn expect_get(app: &Router, uri: &str, expected: StatusCode) {
    assert_eq!(get_req(app, uri).await.0, expected, "GET {uri}");
}

pub async fn expect_post(app: &Router, uri: &str, payload: &Value, expected: StatusCode) {
    assert_eq!(
        post_json_raw(app, uri, payload).await.0,
        expected,
        "POST {uri}"
    );
}

pub async fn expect_post_val(app: &Router, uri: &str, payload: Value, expected: StatusCode) {
    expect_post(app, uri, &payload, expected).await;
}

pub async fn expect_put_val(app: &Router, uri: &str, payload: Value, expected: StatusCode) {
    let (s, _) = send_json_text(app, Method::PUT, uri, Some(payload), &[]).await;
    assert_eq!(s, expected, "PUT {uri}");
}

pub async fn expect_del(app: &Router, uri: &str, expected: StatusCode) {
    let (s, _, _) = send_req(app, Method::DELETE, uri, &[], None).await;
    assert_eq!(s, expected, "DELETE {uri}");
}

pub async fn expect_req(
    app: &Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
    expected: StatusCode,
) {
    assert_eq!(
        send_req(app, method.clone(), uri, headers, body).await.0,
        expected,
        "{method} {uri}"
    );
}

// --- Standard JSON request payload constructors ---

pub fn chat_req(model: &str, content: &str, max_tokens: u32, stream: bool) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "stream": stream
    })
}

pub fn msg_req(model: &str, content: &str, max_tokens: u32, stream: bool) -> Value {
    json!({
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": content}],
        "stream": stream
    })
}

pub fn resp_req(model: &str, input: &str, max_tokens: u32, stream: bool) -> Value {
    json!({
        "model": model,
        "input": input,
        "max_output_tokens": max_tokens,
        "stream": stream
    })
}

pub fn chat_img_req(model: &str, text: &str, url: &str) -> Value {
    json!({
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": url}}
            ]
        }]
    })
}

pub fn resp_img_req(model: &str, text: &str, url: &str) -> Value {
    json!({
        "model": model,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": text},
                {"type": "input_image", "image_url": url}
            ]
        }]
    })
}

pub fn anth_img_req(model: &str, text: &str, source: Value) -> Value {
    json!({
        "model": model,
        "max_tokens": 4,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image", "source": source}
            ]
        }]
    })
}

pub fn conv_payload(id: &str, title: &str, updated_at: u64) -> Value {
    json!({
        "id": id,
        "title": title,
        "model": "qwen4-instant",
        "apiMode": "chat",
        "messages": [],
        "updatedAt": updated_at
    })
}

pub async fn put_conv(
    app: &Router,
    user: Option<&str>,
    id: &str,
    title: &str,
    updated_at: u64,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut hdrs = vec![("content-type", "application/json")];
    if let Some(u) = user {
        hdrs.push(("x-tensa-user", u));
    }
    send_req(
        app,
        Method::PUT,
        &format!("/v1/conversations/{id}"),
        &hdrs,
        Some(conv_payload(id, title, updated_at).to_string().into_bytes()),
    )
    .await
}

pub fn parse_sse_events(body: &str) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    let mut cur_event: Option<String> = None;
    let mut cur_data: Vec<String> = Vec::new();
    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if !cur_data.is_empty() || cur_event.is_some() {
                out.push((cur_event.take(), cur_data.join("\n")));
                cur_data.clear();
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(ev) = line.strip_prefix("event:") {
            cur_event = Some(ev.trim().to_owned());
        } else if let Some(d) = line.strip_prefix("data:") {
            cur_data.push(d.trim_start().to_owned());
        }
    }
    if !cur_data.is_empty() || cur_event.is_some() {
        out.push((cur_event, cur_data.join("\n")));
    }
    out
}

pub fn parse_prometheus_gauge(text: &str, name: &str) -> Option<f64> {
    text.lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.trim().parse().ok())
}

pub async fn wait_gauge_zero(render: impl Fn() -> String, name: &str) {
    for _ in 0..100 {
        if parse_prometheus_gauge(&render(), name) == Some(0.0) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let prom = render();
    assert_eq!(
        parse_prometheus_gauge(&prom, name),
        Some(0.0),
        "{name} leaked:\n{prom}"
    );
}

pub async fn spawn_loopback_server(
    router: Router,
    shutdown: ShutdownSignal,
    label: &str,
) -> (SocketAddr, JoinHandle<std::io::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let tag = label.to_owned();
    let handle = tokio::spawn(async move {
        serve_listener_with_shutdown(listener, router, None, Vec::new(), tag, shutdown).await
    });
    (addr, handle)
}

pub async fn stop_server(shutdown: &ShutdownSignal, handle: JoinHandle<std::io::Result<()>>) {
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
}

pub async fn drain_join_set<T: 'static>(mut set: JoinSet<T>) -> usize {
    let mut n = 0;
    while let Some(res) = set.join_next().await {
        res.expect("task must not panic");
        n += 1;
    }
    n
}

pub async fn raw_tcp_request(addr: SocketAddr, raw: &[u8], timeout: Duration) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let _ = stream.write_all(raw).await;
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(timeout, stream.read_to_end(&mut buf)).await;
    String::from_utf8_lossy(&buf).into_owned()
}

pub async fn assert_tcp_health_ok(addr: SocketAddr) {
    let ok = raw_tcp_request(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        Duration::from_secs(2),
    )
    .await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"), "health failed: {ok}");
}

pub async fn post_sse_events(
    app: &Router,
    uri: &str,
    body: Value,
) -> (Vec<(Option<String>, String)>, String) {
    let (status, headers, text) = post_json_hdrs_text(app, uri, body).await;
    assert_eq!(status, StatusCode::OK, "body={text}");
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("text/event-stream")),
        "missing text/event-stream header"
    );
    (parse_sse_events(&text), text)
}

pub fn user_resp_msg(model: &str, max_tokens: u32, content: Value) -> Value {
    json!({
        "model": model,
        "max_output_tokens": max_tokens,
        "input": [{ "type": "message", "role": "user", "content": content }]
    })
}

pub async fn connect_write_and_rst(addr: SocketAddr, raw: &[u8], read_bytes: usize) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(raw).await.expect("write");
    if read_bytes > 0 {
        let mut buf = vec![0_u8; read_bytes];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
    }
    drop(stream);
}

pub fn http_post_raw(path: &str, body: &str) -> Vec<u8> {
    format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: \
         application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

pub fn encode_image(w: u32, h: u32, rgb: [u8; 3], fmt: ImageFormat) -> Vec<u8> {
    let img = RgbImage::from_pixel(w, h, Rgb(rgb));
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), fmt)
        .expect("encode synthetic image");
    out
}

pub fn image_b64(w: u32, h: u32, rgb: [u8; 3], fmt: ImageFormat) -> String {
    BASE64_STANDARD.encode(encode_image(w, h, rgb, fmt))
}

pub fn image_data_uri(w: u32, h: u32, rgb: [u8; 3], fmt: ImageFormat, mime: &str) -> String {
    format!("data:{mime};base64,{}", image_b64(w, h, rgb, fmt))
}

pub fn encode_solid_png_b64(w: u32, h: u32, rgb: [u8; 3]) -> String {
    image_b64(w, h, rgb, ImageFormat::Png)
}

pub fn minimal_png_bytes(w: u32, h: u32) -> Vec<u8> {
    encode_image(w, h, [42, 128, 210], ImageFormat::Png)
}

pub fn minimal_wav_pcm16_16k(num_samples: usize) -> Vec<u8> {
    let data_len = (num_samples * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..num_samples {
        let s = ((i as f32 * 0.05).sin() * 4000.0) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn build_multipart_body(boundary: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for &(name, filename, content) in parts {
        let hdr = match filename {
            Some(f) => format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; \
                 filename=\"{f}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            ),
            None => {
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
            }
        };
        body.extend_from_slice(hdr.as_bytes());
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

pub fn weather_tool_openai() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get city weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }
        }
    })
}

pub fn weather_tool_anthropic() -> Value {
    json!({
        "name": "get_weather",
        "description": "Get city weather",
        "input_schema": {
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }
    })
}
