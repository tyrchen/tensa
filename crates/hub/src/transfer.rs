//! Resumable single-file HTTP download with `Content-Range` verification and atomic `.part`
//! staging (`clade:RFC-159`).
#![forbid(unsafe_code)]

use std::path::Path;

use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::{
    Client, StatusCode,
    header::{AUTHORIZATION, CONTENT_RANGE, RANGE},
};
use secrecy::SecretString;
use tokio::io::AsyncWriteExt;
use url::Url;

use crate::{
    cache::part_path_for,
    validate::{HubError, Result, bearer_header},
};

/// Downloads a single file from `url` to `dest` via atomic `.part` staging and HTTP Range resume.
///
/// # Errors
/// Returns [`HubError`] on HTTP/network failure, truncated transfer, empty response, or I/O error.
#[allow(clippy::too_many_arguments)]
pub async fn download_single_file(
    client: &Client,
    url: &Url,
    dest: &Path,
    token: Option<&SecretString>,
    show_progress: bool,
    file_index: usize,
    total_files: usize,
    display_name: &str,
) -> Result<()> {
    download_single_file_with_progress(
        client,
        url,
        dest,
        token,
        show_progress,
        file_index,
        total_files,
        display_name,
        |_, _| {},
    )
    .await
}

/// Same as [`download_single_file`], additionally invoking `on_progress(written_bytes,
/// total_bytes)`.
///
/// # Errors
/// Returns [`HubError`] on HTTP/network failure, truncated transfer, empty response, or I/O error.
#[allow(clippy::too_many_arguments)]
pub async fn download_single_file_with_progress<F>(
    client: &Client,
    url: &Url,
    dest: &Path,
    token: Option<&SecretString>,
    show_progress: bool,
    file_index: usize,
    total_files: usize,
    display_name: &str,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(u64, u64),
{
    let part_path = part_path_for(dest);
    let existing_len = tokio::fs::metadata(&part_path)
        .await
        .map(|m| m.len())
        .unwrap_or(0);

    let mut req = client.get(url.clone());
    if let Some(tok) = token {
        req = req.header(AUTHORIZATION, bearer_header(tok)?);
    }
    if existing_len > 0 {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let resp = req.send().await.map_err(|source| HubError::Network {
        context: format!("GET {display_name} failed"),
        source,
    })?;
    match resp.status() {
        StatusCode::PARTIAL_CONTENT if existing_len > 0 => {
            let content_range = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range);
            match content_range {
                Some(ContentRange::Range { start, end, total }) if start == existing_len => {
                    let expected_chunk = resp
                        .content_length()
                        .or_else(|| end.checked_sub(start).and_then(|d| d.checked_add(1)));
                    let total_bytes = total.unwrap_or_else(|| {
                        existing_len.saturating_add(expected_chunk.unwrap_or(0))
                    });
                    write_stream_to_file(
                        resp,
                        &part_path,
                        dest,
                        existing_len,
                        expected_chunk,
                        total_bytes,
                        show_progress,
                        file_index,
                        total_files,
                        display_name,
                        &mut on_progress,
                    )
                    .await
                }
                _ => {
                    drop(resp);
                    let _ = tokio::fs::remove_file(&part_path).await;
                    restart_full_download(
                        client,
                        url,
                        &part_path,
                        dest,
                        token,
                        show_progress,
                        file_index,
                        total_files,
                        display_name,
                        &mut on_progress,
                    )
                    .await
                }
            }
        }
        StatusCode::OK => {
            let expected = resp.content_length();
            write_stream_to_file(
                resp,
                &part_path,
                dest,
                0,
                expected,
                expected.unwrap_or(0),
                show_progress,
                file_index,
                total_files,
                display_name,
                &mut on_progress,
            )
            .await
        }
        StatusCode::RANGE_NOT_SATISFIABLE if existing_len > 0 => {
            let exact_total = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range);
            if matches!(exact_total, Some(ContentRange::Unsatisfied { total }) if total == existing_len)
            {
                tokio::fs::rename(&part_path, dest).await?;
                on_progress(existing_len, existing_len);
                return Ok(());
            }
            drop(resp);
            let _ = tokio::fs::remove_file(&part_path).await;
            restart_full_download(
                client,
                url,
                &part_path,
                dest,
                token,
                show_progress,
                file_index,
                total_files,
                display_name,
                &mut on_progress,
            )
            .await
        }
        other => Err(HubError::HttpStatus {
            status: other.as_u16(),
            context: format!("downloading {display_name}"),
        }),
    }
}

#[allow(clippy::too_many_arguments)]
async fn restart_full_download<F>(
    client: &Client,
    url: &Url,
    part_path: &Path,
    dest: &Path,
    token: Option<&SecretString>,
    show_progress: bool,
    file_index: usize,
    total_files: usize,
    display_name: &str,
    on_progress: &mut F,
) -> Result<()>
where
    F: FnMut(u64, u64),
{
    let mut retry = client.get(url.clone());
    if let Some(tok) = token {
        retry = retry.header(AUTHORIZATION, bearer_header(tok)?);
    }
    let retry_resp = retry.send().await.map_err(|source| HubError::Network {
        context: format!("retry GET {display_name} failed"),
        source,
    })?;
    if retry_resp.status() != StatusCode::OK {
        return Err(HubError::HttpStatus {
            status: retry_resp.status().as_u16(),
            context: format!("downloading {display_name}"),
        });
    }
    let expected = retry_resp.content_length();
    write_stream_to_file(
        retry_resp,
        part_path,
        dest,
        0,
        expected,
        expected.unwrap_or(0),
        show_progress,
        file_index,
        total_files,
        display_name,
        on_progress,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn write_stream_to_file<F>(
    resp: reqwest::Response,
    part_path: &Path,
    dest: &Path,
    initial_bytes: u64,
    expected_chunk_bytes: Option<u64>,
    total_bytes: u64,
    show_progress: bool,
    file_index: usize,
    total_files: usize,
    display_name: &str,
    on_progress: &mut F,
) -> Result<()>
where
    F: FnMut(u64, u64),
{
    let pb = if show_progress {
        let bar = if total_bytes > 0 {
            let b = ProgressBar::new(total_bytes);
            if let Ok(style) = ProgressStyle::with_template(
                "  [{msg}] [{bar:32.cyan/dim}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
            ) {
                b.set_style(style.progress_chars("=> "));
            }
            b.set_position(initial_bytes);
            b
        } else {
            ProgressBar::new_spinner()
        };
        bar.set_message(format!("{file_index}/{total_files} {display_name}"));
        Some(bar)
    } else {
        None
    };

    let mut file = if initial_bytes > 0 {
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(part_path)
            .await?
    } else {
        tokio::fs::File::create(part_path).await?
    };

    let mut bytes_received = 0_u64;
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(source) => {
                if let Some(ref bar) = pb {
                    bar.abandon();
                }
                return Err(HubError::Network {
                    context: format!("stream error downloading {display_name}"),
                    source,
                });
            }
        };
        file.write_all(&chunk).await?;
        let n = u64::try_from(chunk.len()).unwrap_or(0);
        bytes_received = bytes_received.saturating_add(n);
        let written = initial_bytes.saturating_add(bytes_received);
        if let Some(ref bar) = pb {
            bar.inc(n);
        }
        on_progress(written, total_bytes);
    }
    file.flush().await?;
    drop(file);

    if let Some(expected) = expected_chunk_bytes
        && bytes_received != expected
    {
        if let Some(ref bar) = pb {
            bar.abandon();
        }
        return Err(HubError::Download(format!(
            "incomplete download for {display_name}: received {bytes_received} bytes, expected \
             {expected} bytes (partial file kept for resume)"
        )));
    }
    let final_size = initial_bytes.saturating_add(bytes_received);
    if final_size == 0 {
        if let Some(ref bar) = pb {
            bar.abandon();
        }
        let _ = tokio::fs::remove_file(part_path).await;
        return Err(HubError::Download(format!(
            "downloaded file {display_name} is empty (0 bytes)"
        )));
    }

    tokio::fs::rename(part_path, dest).await?;
    if let Some(bar) = pb {
        bar.finish_and_clear();
    }
    Ok(())
}

/// Parsed HTTP `Content-Range` response header for byte ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContentRange {
    Range {
        start: u64,
        end: u64,
        total: Option<u64>,
    },
    Unsatisfied {
        total: u64,
    },
}

fn parse_content_range(raw: &str) -> Option<ContentRange> {
    let rest = raw.trim().strip_prefix("bytes ")?;
    let (range_part, total_part) = rest.split_once('/')?;
    let total = if total_part.trim() == "*" {
        None
    } else {
        Some(total_part.trim().parse::<u64>().ok()?)
    };
    if range_part.trim() == "*" {
        return Some(ContentRange::Unsatisfied { total: total? });
    }
    let (start_s, end_s) = range_part.split_once('-')?;
    let start = start_s.trim().parse::<u64>().ok()?;
    let end = end_s.trim().parse::<u64>().ok()?;
    if end < start {
        return None;
    }
    Some(ContentRange::Range { start, end, total })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_content_range_headers() {
        assert_eq!(
            parse_content_range("bytes 100-199/500"),
            Some(ContentRange::Range {
                start: 100,
                end: 199,
                total: Some(500),
            })
        );
        assert_eq!(
            parse_content_range("bytes */500"),
            Some(ContentRange::Unsatisfied { total: 500 })
        );
        assert_eq!(parse_content_range("bytes 200-100/500"), None);
    }
}
