//! Pluggable external reward / verifier subprocess runner for generative GRPO / RLOO
//! (`tensa train grpo --reward-cmd "..."`).
//!
//! Security & reliability invariants:
//! - Executes commands via **strict argv** (`Command::new(&argv[0]).args(&argv[1..])`), never via
//!   `sh -c` string concatenation.
//! - Passes each `(prompt, completion, answer)` payload as one JSON object over `stdin`.
//! - Parses either a bare floating-point score (e.g. `1.0`) or a JSON object (`{"reward": 1.0}`)
//!   from `stdout`, rejecting non-finite scores.
//! - Enforces a hard wall-clock timeout per rollout (`timeout_ms`), killing hung verifier
//!   subprocesses deterministically.
#![forbid(unsafe_code)]

use std::{
    io::{Read, Write},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use serde::Serialize;

use crate::error::{LmTrainError, Result};

const MAX_REWARD_STDOUT_BYTES: usize = 64 * 1024;
const POLL_INTERVAL_MS: u64 = 10;

/// Strict-argv external reward verifier executed for each generated completion during GRPO/RLOO.
#[derive(Debug, Clone)]
pub struct ExternalRewardVerifier {
    program: String,
    args: Vec<String>,
    timeout: Duration,
}

#[derive(Debug, Serialize)]
struct RewardPayload<'a> {
    prompt: &'a str,
    completion: &'a str,
    answer: &'a str,
}

impl ExternalRewardVerifier {
    /// Parses a command string into strict argv tokens (respecting single/double quotes) and
    /// validates non-empty executable + positive timeout.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] if `cmd` is empty, has unbalanced quotes, or
    /// `timeout_ms == 0`.
    pub fn parse(cmd: &str, timeout_ms: u64) -> Result<Self> {
        if timeout_ms == 0 || timeout_ms > 600_000 {
            return Err(LmTrainError::InvalidInput(format!(
                "--reward-timeout-ms must be in 1..=600000, got {timeout_ms}"
            )));
        }
        let tokens = split_argv(cmd)?;
        let Some((program, rest)) = tokens.split_first() else {
            return Err(LmTrainError::InvalidInput(
                "--reward-cmd must not be empty".to_owned(),
            ));
        };
        if program.contains('\0') || rest.iter().any(|a| a.contains('\0')) {
            return Err(LmTrainError::InvalidInput(
                "--reward-cmd must not contain NUL bytes".to_owned(),
            ));
        }
        Ok(Self {
            program: program.clone(),
            args: rest.to_vec(),
            timeout: Duration::from_millis(timeout_ms),
        })
    }

    /// Evaluates one generated completion by invoking the external verifier subprocess with
    /// JSON on `stdin` and reading a finite scalar reward from `stdout`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] if the subprocess fails to spawn, times out, exits non-zero, or
    /// prints an unparsable / non-finite reward.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn score(&self, prompt: &str, completion: &str, answer: &str) -> Result<f64> {
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "failed to spawn reward verifier `{}`: {e}",
                    self.program
                ))
            })?;

        let payload = serde_json::to_vec(&RewardPayload {
            prompt,
            completion,
            answer,
        })?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&payload);
            let _ = stdin.write_all(b"\n");
        }

        // Drain stdout & stderr concurrently so chatty verifiers can never deadlock on OS pipe
        // buffers before exit; killing the child on timeout closes both write ends immediately.
        let stdout_handle = child.stdout.take().map(|out| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = out
                    .take(MAX_REWARD_STDOUT_BYTES as u64)
                    .read_to_end(&mut buf);
                buf
            })
        });
        let stderr_handle = child.stderr.take().map(|err| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = err.take(4096).read_to_end(&mut buf);
                buf
            })
        });

        let deadline = Instant::now() + self.timeout;
        let status = loop {
            if let Some(st) = child.try_wait()? {
                break st;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err(LmTrainError::InvalidInput(format!(
                    "reward verifier `{}` timed out after {} ms",
                    self.program,
                    self.timeout.as_millis()
                )));
            }
            std::thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
        };

        let stdout_buf = stdout_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            let stderr_buf = stderr_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            return Err(LmTrainError::InvalidInput(format!(
                "reward verifier `{}` exited with {status}: {}",
                self.program,
                String::from_utf8_lossy(&stderr_buf).trim()
            )));
        }
        if let Some(h) = stderr_handle {
            let _ = h.join();
        }

        let stdout_str = String::from_utf8_lossy(&stdout_buf);
        parse_reward_output(&stdout_str)
    }
}

fn parse_reward_output(raw: &str) -> Result<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "reward verifier printed empty stdout".to_owned(),
        ));
    }
    let val = if trimmed.starts_with('{') {
        let json: serde_json::Value = serde_json::from_str(trimmed)?;
        json.get("reward")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                LmTrainError::InvalidInput(format!(
                    "reward JSON missing numeric `reward` field: {trimmed}"
                ))
            })?
    } else {
        // Take the last non-empty line so debug prints above a final numeric score still parse.
        let last = trimmed
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or(trimmed)
            .trim();
        last.parse::<f64>().map_err(|e| {
            LmTrainError::InvalidInput(format!("failed to parse reward float `{last}`: {e}"))
        })?
    };
    if !val.is_finite() {
        return Err(LmTrainError::InvalidInput(format!(
            "reward must be finite, got {val}"
        )));
    }
    Ok(val)
}

fn split_argv(input: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                }
                c => cur.push(c),
            }
        }
    }
    if in_single || in_double {
        return Err(LmTrainError::InvalidInput(
            "unbalanced quotes in --reward-cmd".to_owned(),
        ));
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_bare_and_json_reward_outputs() {
        assert!((parse_reward_output("1.0\n").expect("bare") - 1.0).abs() < 1e-12);
        assert!(
            (parse_reward_output(r#"{"reward": -0.5, "ok": true}"#).expect("json") + 0.5).abs()
                < 1e-12
        );
        assert!(parse_reward_output("NaN").is_err());
        assert!(parse_reward_output("").is_err());
    }

    #[test]
    fn test_should_execute_external_reward_verifier_and_enforce_timeout() {
        let v = ExternalRewardVerifier::parse(
            "python3 -c \"import json,sys; d=json.load(sys.stdin); print(json.dumps({'reward': \
             1.0 if d['answer'] in d['completion'] else 0.0}))\"",
            5000,
        )
        .expect("parse");
        let r_hit = v.score("2+2?", "The answer is 4.", "4").expect("hit");
        let r_miss = v.score("2+2?", "The answer is 5.", "4").expect("miss");
        assert!((r_hit - 1.0).abs() < 1e-9);
        assert!((r_miss - 0.0).abs() < 1e-9);

        // Timeout enforcement
        let slow = ExternalRewardVerifier::parse("python3 -c \"import time; time.sleep(5)\"", 100)
            .expect("slow");
        let err = slow.score("p", "c", "a").unwrap_err();
        assert!(err.to_string().contains("timed out"));
    }
}
