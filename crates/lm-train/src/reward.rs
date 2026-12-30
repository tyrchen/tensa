//! Built-in zero-code reward verifiers (`exact`, `contains`, `regex:...`, `json`, `json-keys:...`,
//! `json-schema:...`, `exit-code:...`) and pluggable external subprocess verifiers (`--reward-cmd`)
//! for generative GRPO / RLOO.
//!
//! Security & reliability invariants:
//! - Executes subprocesses via **strict argv** (`Command::new(&argv[0]).args(&argv[1..])`), never
//!   via `sh -c` string concatenation.
//! - Compiles untrusted regex patterns with explicit `size_limit` and `dfa_size_limit` caps.
//! - Drains `stdout` and `stderr` concurrently and enforces a hard wall-clock timeout per rollout.
#![forbid(unsafe_code)]

use std::{
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use regex::{Regex, RegexBuilder};
use serde::Serialize;
use serde_json::Value;

use crate::{
    error::{LmTrainError, Result},
    reward_py::PyScriptReward,
};

const MAX_REWARD_STDOUT_BYTES: usize = 64 * 1024;
const MAX_REGEX_PATTERN_BYTES: usize = 4096;
const MAX_SCHEMA_FILE_BYTES: u64 = 1024 * 1024;
const POLL_INTERVAL_MS: u64 = 10;

/// Unified reward verifier for generative GRPO / RLOO (`--reward <SPEC>` or `--reward-cmd <CMD>`).
#[derive(Debug, Clone)]
pub enum RewardVerifier {
    /// Exact trimmed match (also extracts `#### <ans>` or `\boxed{<ans>}` when present).
    Exact,
    /// Case-insensitive substring match against `answer`.
    Contains,
    /// Linear-time regular expression match against completion (`regex:<pattern>`).
    Regex(Regex),
    /// Valid JSON completion (strips optional markdown ````json ... ```` fences).
    JsonValid {
        /// Optional top-level keys that must exist on a JSON object.
        required_keys: Vec<String>,
    },
    /// Valid JSON conforming to a loaded JSON Schema (`json-schema:<path>`).
    JsonSchema(Value),
    /// Strict-argv command piping `completion` to stdin; exit 0 => `1.0`, non-zero => `0.0`.
    ExitCode(ExternalRewardVerifier),
    /// Strict-argv command reading JSON `{"prompt","completion","answer"}` and printing float/JSON.
    External(ExternalRewardVerifier),
    /// Sandboxed in-process PocketPy v2 verifier (`py:<path.py>` or `py-expr:<expr>`,
    /// `clade:DES-575`).
    PyScript(PyScriptReward),
}

impl RewardVerifier {
    /// Parses a human-friendly `--reward` specification:
    /// - `"exact"` — exact match (supports `#### <ans>` and `\boxed{<ans>}`)
    /// - `"contains"` — case-insensitive substring match
    /// - `"regex:<pattern>"` — regex match on completion
    /// - `"json"` — valid JSON (fenced or bare)
    /// - `"json-keys:k1,k2"` — valid JSON object containing all listed keys
    /// - `"json-schema:<path>"` — valid JSON matching schema file
    /// - `"exit-code:<cmd>"` — subprocess exit code 0 => 1.0, else 0.0
    /// - `"cmd:<cmd>"` — external subprocess returning float or `{"reward": f64}`
    /// - `"py:<path.py>"` — sandboxed PocketPy script defining `score(prompt, completion, answer)`
    /// - `"py-expr:<expr>"` — sandboxed single-line PocketPy expression returning float/bool
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] on unknown spec, invalid regex, missing schema, or
    /// malformed command.
    #[allow(clippy::disallowed_methods)]
    pub fn from_spec(spec: &str, timeout_ms: u64) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("exact") {
            return Ok(Self::Exact);
        }
        if trimmed.eq_ignore_ascii_case("contains") {
            return Ok(Self::Contains);
        }
        if trimmed.eq_ignore_ascii_case("json") {
            return Ok(Self::JsonValid {
                required_keys: Vec::new(),
            });
        }
        if let Some(keys_raw) = trimmed.strip_prefix("json-keys:") {
            let keys: Vec<String> = keys_raw
                .split(',')
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .map(str::to_owned)
                .collect();
            if keys.is_empty() {
                return Err(LmTrainError::InvalidInput(
                    "json-keys:<k1,k2> requires at least one key name".to_owned(),
                ));
            }
            return Ok(Self::JsonValid {
                required_keys: keys,
            });
        }
        if let Some(pat) = trimmed.strip_prefix("regex:") {
            if pat.is_empty() || pat.len() > MAX_REGEX_PATTERN_BYTES {
                return Err(LmTrainError::InvalidInput(format!(
                    "regex pattern length must be in 1..={MAX_REGEX_PATTERN_BYTES}"
                )));
            }
            let re = RegexBuilder::new(pat)
                .size_limit(1024 * 1024)
                .dfa_size_limit(1024 * 1024)
                .build()
                .map_err(|e| LmTrainError::InvalidInput(format!("invalid regex `{pat}`: {e}")))?;
            return Ok(Self::Regex(re));
        }
        if let Some(schema_path) = trimmed.strip_prefix("json-schema:") {
            let p = Path::new(schema_path.trim());
            let meta = std::fs::metadata(p)?;
            if !meta.is_file() || meta.len() > MAX_SCHEMA_FILE_BYTES {
                return Err(LmTrainError::InvalidInput(format!(
                    "json-schema `{}` must be a regular file <= {MAX_SCHEMA_FILE_BYTES} bytes",
                    p.display()
                )));
            }
            let text = std::fs::read_to_string(p)?;
            let schema: Value = serde_json::from_str(&text)?;
            return Ok(Self::JsonSchema(schema));
        }
        if let Some(cmd) = trimmed.strip_prefix("exit-code:") {
            return Ok(Self::ExitCode(ExternalRewardVerifier::parse(
                cmd, timeout_ms,
            )?));
        }
        if let Some(cmd) = trimmed.strip_prefix("cmd:") {
            return Ok(Self::External(ExternalRewardVerifier::parse(
                cmd, timeout_ms,
            )?));
        }
        if let Some(py_path) = trimmed.strip_prefix("py:") {
            let p = Path::new(py_path.trim());
            return Ok(Self::PyScript(PyScriptReward::from_file(p, timeout_ms)?));
        }
        if let Some(py_expr) = trimmed.strip_prefix("py-expr:") {
            return Ok(Self::PyScript(PyScriptReward::from_expr(
                py_expr, timeout_ms,
            )?));
        }
        Err(LmTrainError::InvalidInput(format!(
            "unknown --reward spec `{trimmed}` (supported: exact, contains, regex:<pat>, json, \
             json-keys:<k1,k2>, json-schema:<path>, exit-code:<cmd>, cmd:<cmd>, py:<path.py>, \
             py-expr:<expr>)"
        )))
    }

    /// Scores one `(prompt, completion, answer)` rollout in `[-inf, +inf]` (built-ins return `0.0`
    /// or `1.0`).
    ///
    /// # Errors
    ///
    /// Propagates subprocess spawn/timeout errors for external verifiers.
    pub fn score(&self, prompt: &str, completion: &str, answer: &str) -> Result<f64> {
        match self {
            Self::Exact => Ok(score_exact(completion, answer)),
            Self::Contains => {
                let ans = answer.trim().to_ascii_lowercase();
                if ans.is_empty() {
                    return Ok(0.0);
                }
                Ok(if completion.to_ascii_lowercase().contains(&ans) {
                    1.0
                } else {
                    0.0
                })
            }
            Self::Regex(re) => Ok(if re.is_match(completion) { 1.0 } else { 0.0 }),
            Self::JsonValid { required_keys } => {
                let Some(val) = parse_completion_json(completion) else {
                    return Ok(0.0);
                };
                if required_keys.is_empty() {
                    return Ok(1.0);
                }
                let ok = val
                    .as_object()
                    .is_some_and(|obj| required_keys.iter().all(|k| obj.contains_key(k)));
                Ok(if ok { 1.0 } else { 0.0 })
            }
            Self::JsonSchema(schema) => {
                let Some(val) = parse_completion_json(completion) else {
                    return Ok(0.0);
                };
                Ok(if validate_json_schema(&val, schema, 0) {
                    1.0
                } else {
                    0.0
                })
            }
            Self::ExitCode(ext) => ext.score_exit_code(completion),
            Self::External(ext) => ext.score(prompt, completion, answer),
            Self::PyScript(py) => py.score(prompt, completion, answer),
        }
    }
}

fn score_exact(completion: &str, answer: &str) -> f64 {
    let ans = answer.trim();
    if ans.is_empty() {
        return 0.0;
    }
    let comp = completion.trim();
    if comp.eq_ignore_ascii_case(ans) {
        return 1.0;
    }
    if let Some((_, tail)) = comp.rsplit_once("####")
        && tail.trim().eq_ignore_ascii_case(ans)
    {
        return 1.0;
    }
    if let Some(idx) = comp.rfind("\\boxed{") {
        let rest = &comp[idx + "\\boxed{".len()..];
        if let Some(end) = rest.find('}')
            && rest[..end].trim().eq_ignore_ascii_case(ans)
        {
            return 1.0;
        }
    }
    0.0
}

fn parse_completion_json(completion: &str) -> Option<Value> {
    let trimmed = completion.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    // Extract from ```json ... ``` or ``` ... ``` markdown fence
    if let Some(start) = trimmed.find("```") {
        let after = &trimmed[start + 3..];
        let body = after
            .strip_prefix("json")
            .or_else(|| after.strip_prefix("JSON"))
            .unwrap_or(after);
        if let Some(end) = body.find("```") {
            let candidate = body[..end].trim();
            if let Ok(v) = serde_json::from_str::<Value>(candidate) {
                return Some(v);
            }
        }
    }
    // Fallback: slice outermost `{ ... }` or `[ ... ]`
    if let (Some(l), Some(r)) = (trimmed.find('{'), trimmed.rfind('}'))
        && l < r
        && let Ok(v) = serde_json::from_str::<Value>(&trimmed[l..=r])
    {
        return Some(v);
    }
    None
}

fn validate_json_schema(val: &Value, schema: &Value, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    let Some(s_obj) = schema.as_object() else {
        return true;
    };
    if let Some(ty) = s_obj.get("type").and_then(Value::as_str) {
        let ok = match ty {
            "object" => val.is_object(),
            "array" => val.is_array(),
            "string" => val.is_string(),
            "number" => val.is_number(),
            "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
            "boolean" => val.is_boolean(),
            "null" => val.is_null(),
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    if let Some(allowed) = s_obj.get("enum").and_then(Value::as_array)
        && !allowed.contains(val)
    {
        return false;
    }
    if let Some(s) = val.as_str() {
        let len = s.chars().count();
        if let Some(min_l) = s_obj.get("minLength").and_then(Value::as_u64)
            && (len as u64) < min_l
        {
            return false;
        }
        if let Some(max_l) = s_obj.get("maxLength").and_then(Value::as_u64)
            && (len as u64) > max_l
        {
            return false;
        }
    }
    if let Some(num) = val.as_f64() {
        if let Some(min_v) = s_obj.get("minimum").and_then(Value::as_f64)
            && num < min_v
        {
            return false;
        }
        if let Some(max_v) = s_obj.get("maximum").and_then(Value::as_f64)
            && num > max_v
        {
            return false;
        }
    }
    if let Some(obj) = val.as_object() {
        if let Some(req) = s_obj.get("required").and_then(Value::as_array) {
            for r in req {
                if let Some(key) = r.as_str()
                    && !obj.contains_key(key)
                {
                    return false;
                }
            }
        }
        if let Some(props) = s_obj.get("properties").and_then(Value::as_object) {
            for (k, prop_schema) in props {
                if let Some(child) = obj.get(k)
                    && !validate_json_schema(child, prop_schema, depth + 1)
                {
                    return false;
                }
            }
        }
    }
    if let Some(arr) = val.as_array()
        && let Some(item_schema) = s_obj.get("items")
    {
        for item in arr {
            if !validate_json_schema(item, item_schema, depth + 1) {
                return false;
            }
        }
    }
    true
}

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

    /// Pipes `completion` directly to `stdin` and maps process exit status (`0` => `1.0`, non-zero
    /// or timeout => `0.0`), letting users reuse any compiler, linter, or unit test command with
    /// zero wrapper scripts.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] only if the executable fails to spawn.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn score_exit_code(&self, completion: &str) -> Result<f64> {
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "failed to spawn exit-code verifier `{}`: {e}",
                    self.program
                ))
            })?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(completion.as_bytes());
        }
        let deadline = Instant::now() + self.timeout;
        loop {
            if let Some(st) = child.try_wait()? {
                return Ok(if st.success() { 1.0 } else { 0.0 });
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(0.0);
            }
            std::thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
        }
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
#[allow(clippy::disallowed_methods)]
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

    #[test]
    fn test_should_score_builtin_zero_code_reward_verifiers() {
        let exact = RewardVerifier::from_spec("exact", 5000).expect("exact");
        assert!((exact.score("q", "#### 42", "42").unwrap() - 1.0).abs() < 1e-9);
        assert!((exact.score("q", "So \\boxed{42}", "42").unwrap() - 1.0).abs() < 1e-9);
        assert!((exact.score("q", "41", "42").unwrap() - 0.0).abs() < 1e-9);

        let re = RewardVerifier::from_spec("regex:^TICKET-[0-9]{3}$", 5000).expect("regex");
        assert!((re.score("", "TICKET-123", "").unwrap() - 1.0).abs() < 1e-9);
        assert!((re.score("", "nope", "").unwrap() - 0.0).abs() < 1e-9);

        let json_keys = RewardVerifier::from_spec("json-keys:category,priority", 5000).unwrap();
        assert!(
            (json_keys
                .score(
                    "",
                    "```json\n{\"category\":\"billing\",\"priority\":1}\n```",
                    ""
                )
                .unwrap()
                - 1.0)
                .abs()
                < 1e-9
        );
        assert!(
            (json_keys
                .score("", "{\"category\":\"billing\"}", "")
                .unwrap()
                - 0.0)
                .abs()
                < 1e-9
        );

        let dir = tempfile::tempdir().unwrap();
        let schema_path = dir.path().join("schema.json");
        std::fs::write(
            &schema_path,
            r#"{
                "type": "object",
                "required": ["route", "score"],
                "properties": {
                    "route": {"type": "string", "enum": ["billing", "support"]},
                    "score": {"type": "integer", "minimum": 1, "maximum": 5}
                }
            }"#,
        )
        .unwrap();
        let js = RewardVerifier::from_spec(&format!("json-schema:{}", schema_path.display()), 5000)
            .unwrap();
        assert!(
            (js.score("", r#"{"route":"billing","score":4}"#, "")
                .unwrap()
                - 1.0)
                .abs()
                < 1e-9
        );
        assert!(
            (js.score("", r#"{"route":"unknown","score":4}"#, "")
                .unwrap()
                - 0.0)
                .abs()
                < 1e-9
        );
        assert!(
            (js.score("", r#"{"route":"billing","score":9}"#, "")
                .unwrap()
                - 0.0)
                .abs()
                < 1e-9
        );

        let exit_ok = RewardVerifier::from_spec(
            "exit-code:python3 -c \"import sys; sys.exit(0 if 'OK' in sys.stdin.read() else 1)\"",
            5000,
        )
        .unwrap();
        assert!((exit_ok.score("", "result: OK", "").unwrap() - 1.0).abs() < 1e-9);
        assert!((exit_ok.score("", "result: FAIL", "").unwrap() - 0.0).abs() < 1e-9);
    }
}
