#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

use crate::{commands::browser_url_for_bind, *};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("apps/cli sits two levels below workspace root")
        .to_path_buf()
}

/// Splits a shell command line into argv tokens, stopping at unquoted `#` comments.
fn split_shell_command(line: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
        } else if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                '#' if current.is_empty() => break,
                '\'' => in_single = true,
                '"' => in_double = true,
                c if c.is_whitespace() => {
                    if !current.is_empty() {
                        args.push(std::mem::take(&mut current));
                    }
                }
                c => current.push(c),
            }
        }
    }
    if !current.is_empty() {
        args.push(current);
    }
    args
}

/// Extracts every documented `tensa ...` invocation from Markdown fenced bash blocks or
/// HTML/JavaScript code blocks across the README, guides, and GitHub Pages site.
fn extract_tensa_commands(content: &str) -> Vec<(usize, Vec<String>)> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::new();
    let mut idx = 0usize;

    while idx < lines.len() {
        let line_no = idx + 1;
        let trimmed = lines[idx].trim();
        let stripped_html = trimmed
            .strip_prefix("<pre><code>")
            .or_else(|| trimmed.strip_prefix("<pre><code class=\"mono\">"))
            .unwrap_or(trimmed);
        let candidate = stripped_html
            .strip_prefix("$ ")
            .unwrap_or(stripped_html)
            .trim_start_matches('`');
        let rest = candidate
            .strip_prefix("tensa ")
            .or_else(|| candidate.strip_prefix("./target/release/tensa "));
        let Some(rest) = rest else {
            idx += 1;
            continue;
        };
        // Skip prose lines or HTML lines that only mention `tensa ` inside text
        // (including Markdown prose starting with an inline code span like `` `tensa serve`
        // exposes ... ``).
        if rest.starts_with("is ")
            || rest.starts_with("unifies ")
            || rest.starts_with("boots ")
            || rest.starts_with("shares ")
            || rest.starts_with("reaches ")
            || rest.starts_with("runs ")
            || rest.starts_with("将")
            || rest.starts_with("冷启动")
            || rest.starts_with("原生")
            || rest.contains("</div>")
            || rest.contains("</p>")
            || rest.contains("</td>")
            || (stripped_html.starts_with('`')
                && !stripped_html.ends_with("`,")
                && rest.contains('`'))
        {
            idx += 1;
            continue;
        }

        let mut joined = rest
            .trim_end_matches("</code></pre>")
            .trim_end_matches("`,")
            .to_owned();
        while joined.trim_end().ends_with('\\') && idx + 1 < lines.len() {
            let without_slash = joined.trim_end().trim_end_matches('\\').trim_end();
            joined = without_slash.to_owned();
            idx += 1;
            let cont = lines[idx]
                .trim()
                .trim_end_matches("</code></pre>")
                .trim_end_matches("`,");
            if !cont.is_empty() {
                joined.push(' ');
                joined.push_str(cont);
            }
        }

        // Decode minimal HTML entities that can appear inside `<pre><code>` blocks.
        let decoded = joined
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&amp;", "&");
        let mut argv = vec!["tensa".to_owned()];
        argv.extend(split_shell_command(&decoded));
        if argv.len() >= 2 {
            out.push((line_no, argv));
        }
        idx += 1;
    }
    out
}

#[test]
fn test_should_default_to_warn_logging_for_non_serve_commands() {
    assert_eq!(default_log_filter(false, false), "warn");
    assert_eq!(default_log_filter(false, true), "info");
    assert_eq!(default_log_filter(true, false), "info");
    assert_eq!(default_log_filter(true, true), "info");
}

#[test]
fn test_should_parse_serve_open_and_verbose_flags() {
    let cli = Cli::try_parse_from(["tensa", "serve", "--open"]).expect("serve --open parses");
    assert!(!cli.verbose);
    match cli.command {
        Command::Serve(args) => {
            assert!(args.open);
            assert_eq!(args.resolved_bind().to_string(), "127.0.0.1:8420");
        }
        other => panic!("expected Serve, got {other:?}"),
    }

    let host_port = Cli::try_parse_from(["tensa", "serve", "--host", "0.0.0.0", "--port", "8431"])
        .expect("serve --host --port parses");
    match host_port.command {
        Command::Serve(args) => {
            assert_eq!(args.resolved_bind().to_string(), "0.0.0.0:8431");
        }
        other => panic!("expected Serve, got {other:?}"),
    }

    assert!(
        Cli::try_parse_from([
            "tensa",
            "serve",
            "--bind",
            "127.0.0.1:8420",
            "--port",
            "8431"
        ])
        .is_err(),
        "--bind must conflict with --port"
    );

    let hw = Cli::try_parse_from(["tensa", "--verbose", "hardware"]).expect("--verbose parses");
    assert!(hw.verbose);
    assert!(matches!(hw.command, Command::Hardware));
}

#[test]
fn test_should_parse_rerank_subcommand_and_serve_rerank_flags() {
    let cli = Cli::try_parse_from([
        "tensa",
        "rerank",
        "--model",
        "qwen3-reranker-0.6b",
        "--query",
        "rust gpu inference",
        "--doc",
        "python script",
        "--doc",
        "native rust metal and cuda kernels",
        "--top-n",
        "1",
        "--return-documents",
        "--instruction",
        "Find systems docs",
        "--raw",
    ])
    .expect("tensa rerank parses");
    match cli.command {
        Command::Rerank(args) => {
            assert_eq!(args.model.as_deref(), Some("qwen3-reranker-0.6b"));
            assert_eq!(args.query, "rust gpu inference");
            assert_eq!(
                args.docs,
                vec![
                    "python script".to_owned(),
                    "native rust metal and cuda kernels".to_owned()
                ]
            );
            assert_eq!(args.top_n, Some(1));
            assert!(args.return_documents);
            assert_eq!(args.instruction.as_deref(), Some("Find systems docs"));
            assert!(args.raw);
        }
        other => panic!("expected Rerank, got {other:?}"),
    }

    // Missing `--doc` must fail parsing
    assert!(Cli::try_parse_from(["tensa", "rerank", "--query", "hello"]).is_err());

    // `tensa serve --rerank-model-dir` parses cleanly
    let serve = Cli::try_parse_from([
        "tensa",
        "serve",
        "--rerank-model-dir",
        "/tmp/qwen3-reranker",
        "--rerank-model-id",
        "qwen3-reranker-custom",
    ])
    .expect("serve rerank flags parse");
    match serve.command {
        Command::Serve(args) => {
            assert_eq!(
                args.extra.rerank_model_dir,
                Some(PathBuf::from("/tmp/qwen3-reranker"))
            );
            assert_eq!(args.extra.rerank_model_id, "qwen3-reranker-custom");
        }
        other => panic!("expected Serve, got {other:?}"),
    }
}

#[test]
fn test_should_parse_run_flags_and_emit_stubs_and_trailing_args() {
    let cli = Cli::try_parse_from([
        "tensa",
        "run",
        "--device",
        "metal",
        "--read-dir",
        "./models",
        "--write-dir",
        "./runs",
        "--max-heap-mb",
        "128",
        "--max-vram-mb",
        "4096",
        "--timeout-ms",
        "15000",
        "--audit-sync",
        "--stats",
        "train.py",
        "--",
        "--lr",
        "0.001",
    ])
    .expect("tensa run parses");
    match cli.command {
        Command::Run {
            script,
            code,
            device,
            allow_dirs,
            read_dirs,
            max_heap_mb,
            max_vram_mb,
            timeout_ms,
            audit_sync,
            emit_stubs,
            stats,
            script_args,
        } => {
            assert_eq!(script, Some(PathBuf::from("train.py")));
            assert!(code.is_none());
            assert_eq!(device, "metal");
            assert_eq!(read_dirs, vec![PathBuf::from("./models")]);
            assert_eq!(allow_dirs, vec![PathBuf::from("./runs")]);
            assert_eq!(max_heap_mb, 128);
            assert_eq!(max_vram_mb, 4096);
            assert_eq!(timeout_ms, 15_000);
            assert!(audit_sync);
            assert!(emit_stubs.is_none());
            assert!(stats);
            assert_eq!(script_args, vec!["--lr".to_owned(), "0.001".to_owned()]);
        }
        other => panic!("expected Run, got {other:?}"),
    }

    let stubs = Cli::try_parse_from(["tensa", "run", "--emit-stubs", "tensa.pyi"])
        .expect("emit-stubs parses");
    match stubs.command {
        Command::Run {
            script,
            code,
            emit_stubs,
            ..
        } => {
            assert!(script.is_none());
            assert!(code.is_none());
            assert_eq!(emit_stubs, Some(PathBuf::from("tensa.pyi")));
        }
        other => panic!("expected Run, got {other:?}"),
    }
}

#[test]
fn test_should_format_browser_url_for_unspecified_bind_addresses() {
    let v4_any: SocketAddr = "0.0.0.0:8420".parse().expect("valid v4");
    assert_eq!(browser_url_for_bind(v4_any), "http://127.0.0.1:8420");
    let v4_local: SocketAddr = "127.0.0.1:9000".parse().expect("valid v4");
    assert_eq!(browser_url_for_bind(v4_local), "http://127.0.0.1:9000");
    let v6_any: SocketAddr = "[::]:8420".parse().expect("valid v6");
    assert_eq!(browser_url_for_bind(v6_any), "http://[::1]:8420");
}

#[tokio::test]
async fn test_should_parse_all_documented_tensa_cli_commands() {
    let root = workspace_root();
    let doc_files = [
        "README.md",
        "README.zh-CN.md",
        "docs/guides/inference.md",
        "docs/guides/training.md",
        "docs/guides/architecture.md",
        "docs/index.html",
        "docs/inference.html",
        "docs/training.html",
        "docs/api.html",
    ];
    let mut total_checked = 0usize;

    for rel in doc_files {
        let path = root.join(rel);
        let content = tokio::fs::read_to_string(&path)
            .await
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let commands = extract_tensa_commands(&content);
        assert!(
            !commands.is_empty(),
            "expected at least one documented `tensa` command in {rel}"
        );
        for (line_no, argv) in commands {
            if let Err(err) = Cli::try_parse_from(&argv) {
                panic!(
                    "stale or invalid CLI command in {rel}:{line_no}: {:?}\n{err}",
                    argv
                );
            }
            total_checked += 1;
        }
    }

    assert!(
        total_checked >= 50,
        "expected >= 50 documented CLI commands to be validated, got {total_checked}"
    );
}

#[test]
fn test_should_parse_bench_serve_and_bench_batch_subcommands() {
    let serve = Cli::try_parse_from([
        "tensa",
        "bench",
        "serve",
        "--url",
        "http://127.0.0.1:8420",
        "--model",
        "qwen3-1.7b",
        "--batches",
        "1,4,8,16,32",
        "--max-tokens",
        "128",
        "--mode",
        "distinct",
        "--json-out",
        "/tmp/tensa-bench.json",
        "--baseline",
        "/tmp/vllm-baseline.json",
    ])
    .expect("tensa bench serve parses");
    assert_eq!(serve.url, "http://127.0.0.1:8420");
    match serve.command {
        Command::Bench(args) => match args.command {
            bench::BenchCommand::Serve(s) => {
                assert_eq!(s.model, "qwen3-1.7b");
                assert_eq!(s.batches, "1,4,8,16,32");
                assert_eq!(s.max_tokens, 128);
                assert_eq!(s.mode, bench::BenchMode::Distinct);
                assert_eq!(s.json_out, Some(PathBuf::from("/tmp/tensa-bench.json")));
                assert_eq!(s.baseline, Some(PathBuf::from("/tmp/vllm-baseline.json")));
            }
            other => panic!("expected BenchCommand::Serve, got {other:?}"),
        },
        other => panic!("expected Command::Bench, got {other:?}"),
    }

    let batch = Cli::try_parse_from([
        "tensa",
        "bench",
        "batch",
        "--model",
        "/models/qwen3-1.7b",
        "--num-prompts",
        "128",
        "--max-tokens",
        "128",
        "--dtype",
        "bf16",
        "--kv-dtype",
        "fp8",
        "--json-out",
        "/tmp/batch-bench.json",
    ])
    .expect("tensa bench batch parses");
    match batch.command {
        Command::Bench(args) => match args.command {
            bench::BenchCommand::Batch(b) => {
                assert_eq!(b.model, "/models/qwen3-1.7b");
                assert_eq!(b.num_prompts, 128);
                assert_eq!(b.max_tokens, 128);
                assert_eq!(b.dtype, "bf16");
                assert_eq!(b.kv_dtype, "fp8");
                assert_eq!(b.json_out, Some(PathBuf::from("/tmp/batch-bench.json")));
            }
            other => panic!("expected BenchCommand::Batch, got {other:?}"),
        },
        other => panic!("expected Command::Bench, got {other:?}"),
    }
}

#[tokio::test]
async fn test_should_keep_docs_free_of_stale_ports_targets_and_routes() {
    let root = workspace_root();
    let doc_files = [
        "README.md",
        "README.zh-CN.md",
        "docs/guides/inference.md",
        "docs/guides/training.md",
        "docs/guides/benchmarks.md",
        "docs/guides/architecture.md",
        "docs/index.html",
        "docs/inference.html",
        "docs/training.html",
        "docs/api.html",
    ];
    let forbidden = [
        "127.0.0.1:8080",
        "make studio-build",
        "/v1/video/generations",
        "/v1/models/{id}/load",
        "/v1/models/{id}/unload",
        "/v1/models/{id}/{load,unload}",
        "/v1/system/status",
    ];

    for rel in doc_files {
        let path = root.join(rel);
        let content = tokio::fs::read_to_string(&path)
            .await
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for pattern in forbidden {
            assert!(
                !content.contains(pattern),
                "found stale reference `{pattern}` in {rel}"
            );
        }
    }
}
