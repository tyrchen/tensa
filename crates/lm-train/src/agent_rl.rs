//! High-throughput single-process Agent RL & multi-turn tool verifier (`clade:DES-556` §4,
//! `clade:PLAN-127` Phase 4).
//!
//! Provides:
//! - Safe deterministic in-memory tool sandbox (`CalculatorTool`, `JsonStoreTool`,
//!   `RegexValidateTool`) plus strict-argv allowlisted subprocess tools (zero `sh -c`).
//! - Multi-turn `<tool_call>...</tool_call>` parsing, `<tool_response>...</tool_response>`
//!   execution, and exact **assistant-only loss masking** (tool environment tokens strictly receive
//!   `mask = 0.0` so RL gradients never reinforce environment observations).
//! - Length-bucketed [`BatchedRolloutPlanner`] and group-normalized [`compute_group_advantages`]
//!   supporting GRPO, RLOO, and Dr.GRPO.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet},
    io::Read,
    process::{Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{LmTrainError, Result};

const MAX_TOOL_OUTPUT_BYTES: usize = 64 * 1024;
const MAX_TOOL_STDERR_BYTES: usize = 16 * 1024;
const MAX_EPISODE_TURNS: usize = 16;
const MAX_EXPR_DEPTH: usize = 32;
const MAX_LOSS_MASK_TOKENS: usize = 1_048_576;

/// Parsed `<tool_call>` invocation emitted by an agent turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    /// Registered tool name.
    pub name: String,
    /// Structured JSON arguments object.
    #[serde(default)]
    pub arguments: Value,
}

/// Result returned by a [`ToolEnv::execute`] invocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolExecutionResult {
    /// Tool name that executed.
    pub name: String,
    /// Whether execution succeeded.
    pub ok: bool,
    /// Bounded UTF-8 textual observation returned to the model.
    pub output: String,
}

/// Deterministic, thread-safe tool execution interface for multi-turn Agent RL.
pub trait ToolEnv: Send + Sync + std::fmt::Debug {
    /// Unique tool identifier matched against `<tool_call>{"name": "..."}</tool_call>`.
    fn name(&self) -> &str;

    /// Executes `arguments` and returns a bounded observation.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] for malformed tool arguments or sandbox rejection.
    fn execute(&self, arguments: &Value) -> Result<ToolExecutionResult>;
}

/// Pure-Rust recursive-descent arithmetic calculator tool (zero shell / `eval` exposure).
#[derive(Debug, Default)]
pub struct CalculatorTool;

impl ToolEnv for CalculatorTool {
    fn name(&self) -> &str {
        "calculator"
    }

    fn execute(&self, arguments: &Value) -> Result<ToolExecutionResult> {
        let expr = arguments
            .get("expression")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                LmTrainError::InvalidInput("calculator requires string `expression`".to_owned())
            })?;
        if expr.len() > 256 {
            return Err(LmTrainError::InvalidInput(
                "calculator expression exceeds 256 bytes".to_owned(),
            ));
        }
        match eval_arithmetic(expr) {
            Ok(v) => Ok(ToolExecutionResult {
                name: self.name().to_owned(),
                ok: true,
                output: if (v.fract()).abs() < 1e-12 && v.abs() < 1e15 {
                    format!("{}", v.round() as i64)
                } else {
                    format!("{v:.6}")
                },
            }),
            Err(msg) => Ok(ToolExecutionResult {
                name: self.name().to_owned(),
                ok: false,
                output: format!("error: {msg}"),
            }),
        }
    }
}

/// In-memory key-value JSON store simulating deterministic API/database tool calls in RL episodes.
#[derive(Debug, Default)]
pub struct JsonStoreTool {
    store: Mutex<BTreeMap<String, Value>>,
}

impl JsonStoreTool {
    /// Creates a store pre-seeded with `initial` key-value pairs.
    #[must_use]
    pub fn with_seed(initial: BTreeMap<String, Value>) -> Self {
        Self {
            store: Mutex::new(initial),
        }
    }
}

impl ToolEnv for JsonStoreTool {
    fn name(&self) -> &str {
        "kv_store"
    }

    fn execute(&self, arguments: &Value) -> Result<ToolExecutionResult> {
        let op = arguments.get("op").and_then(Value::as_str).unwrap_or("get");
        let key = arguments
            .get("key")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if key.len() > 128 {
            return Err(LmTrainError::InvalidInput(
                "kv_store key exceeds 128 bytes".to_owned(),
            ));
        }
        let mut guard = self
            .store
            .lock()
            .map_err(|_| LmTrainError::InvalidInput("kv_store lock poisoned".to_owned()))?;
        match op {
            "get" => {
                let val = guard.get(key).cloned().unwrap_or(Value::Null);
                Ok(ToolExecutionResult {
                    name: self.name().to_owned(),
                    ok: true,
                    output: serde_json::to_string(&val)?,
                })
            }
            "set" => {
                if guard.len() >= 1024 && !guard.contains_key(key) {
                    return Ok(ToolExecutionResult {
                        name: self.name().to_owned(),
                        ok: false,
                        output: "error: store capacity (1024) reached".to_owned(),
                    });
                }
                let val = arguments.get("value").cloned().unwrap_or(Value::Null);
                guard.insert(key.to_owned(), val);
                Ok(ToolExecutionResult {
                    name: self.name().to_owned(),
                    ok: true,
                    output: json!({ "stored": key }).to_string(),
                })
            }
            "keys" => {
                let keys: Vec<&String> = guard.keys().collect();
                Ok(ToolExecutionResult {
                    name: self.name().to_owned(),
                    ok: true,
                    output: serde_json::to_string(&keys)?,
                })
            }
            other => Ok(ToolExecutionResult {
                name: self.name().to_owned(),
                ok: false,
                output: format!("error: unsupported kv_store op `{other}`"),
            }),
        }
    }
}

/// Linear-time regex validation tool with strict DFA size bounds.
#[derive(Debug, Default)]
pub struct RegexValidateTool;

impl ToolEnv for RegexValidateTool {
    fn name(&self) -> &str {
        "regex_match"
    }

    fn execute(&self, arguments: &Value) -> Result<ToolExecutionResult> {
        let pattern = arguments
            .get("pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                LmTrainError::InvalidInput("regex_match requires `pattern`".to_owned())
            })?;
        let text = arguments
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if pattern.len() > 512 || text.len() > 8192 {
            return Err(LmTrainError::InvalidInput(
                "regex_match input exceeds size limit".to_owned(),
            ));
        }
        let re = RegexBuilder::new(pattern)
            .size_limit(256 * 1024)
            .dfa_size_limit(256 * 1024)
            .build()
            .map_err(|e| LmTrainError::InvalidInput(format!("invalid regex: {e}")))?;
        Ok(ToolExecutionResult {
            name: self.name().to_owned(),
            ok: true,
            output: json!({ "matched": re.is_match(text) }).to_string(),
        })
    }
}

/// Strict-argv subprocess tool gated by an explicit executable allowlist and wall-clock timeout.
#[derive(Debug, Clone)]
pub struct AllowlistSubprocessTool {
    tool_name: String,
    allowlist: HashSet<String>,
    timeout: Duration,
}

impl AllowlistSubprocessTool {
    /// Creates an allowlisted subprocess tool. Only exact binary names in `allowlist` may run.
    #[must_use]
    pub fn new(
        tool_name: impl Into<String>,
        allowlist: impl IntoIterator<Item = String>,
        timeout: Duration,
    ) -> Self {
        Self {
            tool_name: tool_name.into(),
            allowlist: allowlist.into_iter().collect(),
            timeout,
        }
    }
}

impl ToolEnv for AllowlistSubprocessTool {
    fn name(&self) -> &str {
        &self.tool_name
    }

    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    fn execute(&self, arguments: &Value) -> Result<ToolExecutionResult> {
        let bin = arguments
            .get("program")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                LmTrainError::InvalidInput("subprocess tool requires string `program`".to_owned())
            })?;
        if !self.allowlist.contains(bin) {
            return Err(LmTrainError::InvalidInput(format!(
                "program `{bin}` is not in subprocess allowlist"
            )));
        }
        let args: Vec<String> = arguments
            .get("args")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .take(32)
                    .collect()
            })
            .unwrap_or_default();

        let mut child = Command::new(bin)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        // Drain stdout & stderr concurrently on reader threads so large output never deadlocks
        // the OS pipe buffer before the child exits.
        let stdout_handle = child.stdout.take().map(|out| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = out.take(MAX_TOOL_OUTPUT_BYTES as u64).read_to_end(&mut buf);
                buf
            })
        });
        let stderr_handle = child.stderr.take().map(|err| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = err.take(MAX_TOOL_STDERR_BYTES as u64).read_to_end(&mut buf);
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
                return Ok(ToolExecutionResult {
                    name: self.tool_name.clone(),
                    ok: false,
                    output: format!("error: timed out after {}ms", self.timeout.as_millis()),
                });
            }
            std::thread::sleep(Duration::from_millis(10));
        };

        let buf = stdout_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if let Some(h) = stderr_handle {
            let _ = h.join();
        }
        Ok(ToolExecutionResult {
            name: self.tool_name.clone(),
            ok: status.success(),
            output: String::from_utf8_lossy(&buf).into_owned(),
        })
    }
}

/// Registry dispatching parsed `<tool_call>` JSON blocks to safe [`ToolEnv`] handlers.
#[derive(Debug, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Box<dyn ToolEnv>>,
}

impl ToolRegistry {
    /// Creates a registry preloaded with the built-in zero-shell tools (`calculator`, `kv_store`,
    /// `regex_match`).
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::default();
        reg.register(Box::new(CalculatorTool));
        reg.register(Box::new(JsonStoreTool::default()));
        reg.register(Box::new(RegexValidateTool));
        reg
    }

    /// Registers a tool implementation by its [`ToolEnv::name`].
    pub fn register(&mut self, tool: Box<dyn ToolEnv>) {
        self.tools.insert(tool.name().to_owned(), tool);
    }

    /// Dispatches `call` to the matching registered tool.
    ///
    /// # Errors
    /// Propagates tool validation errors; unknown tools return an `ok: false` observation.
    pub fn dispatch(&self, call: &ToolCall) -> Result<ToolExecutionResult> {
        let Some(tool) = self.tools.get(&call.name) else {
            return Ok(ToolExecutionResult {
                name: call.name.clone(),
                ok: false,
                output: format!("error: unknown tool `{}`", call.name),
            });
        };
        tool.execute(&call.arguments)
    }
}

/// Role of a span inside a multi-turn Agent RL episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeSpanRole {
    /// System or user prompt (masked out of policy gradient).
    Prompt,
    /// Model-generated assistant tokens (supervised in policy gradient).
    Assistant,
    /// Environment `<tool_response>` tokens (strictly masked out of policy gradient).
    ToolResponse,
}

/// One tokenized span inside a [`MultiTurnEpisode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EpisodeSpan {
    /// Span role controlling whether policy gradients flow through these tokens.
    pub role: EpisodeSpanRole,
    /// Rendered text of this span.
    pub text: String,
    /// Token count of this span.
    pub token_count: usize,
}

/// Complete multi-turn agent rollout episode ready for masked GRPO/RLOO advantage updates.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MultiTurnEpisode {
    /// Ordered spans (prompt, assistant turns, and tool responses).
    pub spans: Vec<EpisodeSpan>,
    /// Number of tool calls executed during this episode.
    pub tool_calls_executed: usize,
    /// Final assistant answer text.
    pub final_answer: String,
    /// Scalar reward assigned by the episode verifier.
    pub reward: f64,
}

/// Parses the first `<tool_call>{...}</tool_call>` block from an assistant response, if present.
#[must_use]
pub fn parse_tool_call(assistant_text: &str) -> Option<ToolCall> {
    let start_tag = "<tool_call>";
    let end_tag = "</tool_call>";
    let s = assistant_text.find(start_tag)? + start_tag.len();
    let rest = assistant_text.get(s..)?;
    let e = rest.find(end_tag)?;
    let body = rest.get(..e)?.trim();
    serde_json::from_str::<ToolCall>(body).ok()
}

/// Formats a [`ToolExecutionResult`] as a `<tool_response>` environment turn.
#[must_use]
pub fn format_tool_response(res: &ToolExecutionResult) -> String {
    format!(
        "<tool_response>{}</tool_response>",
        json!({ "name": res.name, "ok": res.ok, "output": res.output })
    )
}

/// Executes a bounded multi-turn agent episode using a caller-supplied generation callback
/// `generate_turn(transcript) -> (assistant_text, token_count)` and exact token counter
/// `count_obs_tokens(obs_text) -> usize` (pass `tokenizer.encode(obs, false).len()` for exact BPE
/// alignment on `<tool_response>` spans).
///
/// # Errors
/// Propagates tool or generator errors.
pub fn run_multi_turn_episode_with_counter<F, C>(
    prompt: &str,
    prompt_tokens: usize,
    registry: &ToolRegistry,
    max_turns: usize,
    mut generate_turn: F,
    mut count_obs_tokens: C,
) -> Result<MultiTurnEpisode>
where
    F: FnMut(&str) -> Result<(String, usize)>,
    C: FnMut(&str) -> usize,
{
    let capped_turns = max_turns.clamp(1, MAX_EPISODE_TURNS);
    let mut transcript = prompt.to_owned();
    let mut spans = vec![EpisodeSpan {
        role: EpisodeSpanRole::Prompt,
        text: prompt.to_owned(),
        token_count: prompt_tokens.min(MAX_LOSS_MASK_TOKENS),
    }];
    let mut tool_calls_executed = 0usize;
    let mut final_answer = String::new();

    for _ in 0..capped_turns {
        let (reply, tok_len) = generate_turn(&transcript)?;
        transcript.push_str(&reply);
        spans.push(EpisodeSpan {
            role: EpisodeSpanRole::Assistant,
            text: reply.clone(),
            token_count: tok_len.min(MAX_LOSS_MASK_TOKENS),
        });
        final_answer = reply.clone();

        let Some(call) = parse_tool_call(&reply) else {
            break;
        };
        let res = registry.dispatch(&call)?;
        tool_calls_executed += 1;
        let obs = format_tool_response(&res);
        let obs_tokens = count_obs_tokens(&obs).clamp(1, MAX_LOSS_MASK_TOKENS);
        transcript.push('\n');
        transcript.push_str(&obs);
        transcript.push('\n');
        spans.push(EpisodeSpan {
            role: EpisodeSpanRole::ToolResponse,
            text: obs,
            token_count: obs_tokens,
        });
    }

    Ok(MultiTurnEpisode {
        spans,
        tool_calls_executed,
        final_answer,
        reward: 0.0,
    })
}

/// Executes a bounded multi-turn agent episode using a subword-aware fallback token estimator for
/// `<tool_response>` spans when no BPE tokenizer is provided.
///
/// # Errors
/// Propagates tool or generator errors.
pub fn run_multi_turn_episode<F>(
    prompt: &str,
    prompt_tokens: usize,
    registry: &ToolRegistry,
    max_turns: usize,
    generate_turn: F,
) -> Result<MultiTurnEpisode>
where
    F: FnMut(&str) -> Result<(String, usize)>,
{
    run_multi_turn_episode_with_counter(
        prompt,
        prompt_tokens,
        registry,
        max_turns,
        generate_turn,
        |obs| obs.len().div_ceil(4).max(1),
    )
}

/// Builds a bounded per-token float loss mask (`1.0` strictly on `Assistant` tokens, `0.0` on
/// `Prompt` and `ToolResponse` tokens; total length strictly capped at [`MAX_LOSS_MASK_TOKENS`]).
#[must_use]
pub fn build_assistant_only_loss_mask(spans: &[EpisodeSpan]) -> Vec<f32> {
    let total = spans
        .iter()
        .fold(0usize, |acc, s| acc.saturating_add(s.token_count))
        .min(MAX_LOSS_MASK_TOKENS);
    let mut mask = Vec::with_capacity(total);
    for span in spans {
        let remaining = MAX_LOSS_MASK_TOKENS.saturating_sub(mask.len());
        if remaining == 0 {
            break;
        }
        let add = span.token_count.min(remaining);
        let val = if span.role == EpisodeSpanRole::Assistant {
            1.0_f32
        } else {
            0.0_f32
        };
        mask.resize(mask.len() + add, val);
    }
    mask
}

/// RL group advantage estimator selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupAdvantageKind {
    /// Standard GRPO `(r - mean) / (std + eps)`.
    Grpo,
    /// Leave-one-out RLOO `r_i - mean_{j != i}(r_j)`.
    Rloo,
    /// Unnormalized Dr.GRPO `r - mean` (avoids std amplification on low-variance groups).
    DrGrpo,
}

/// Computes group-relative advantages for a rollout group of scalar rewards.
#[must_use]
pub fn compute_group_advantages(rewards: &[f64], kind: GroupAdvantageKind) -> Vec<f64> {
    let n = rewards.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    let sum: f64 = rewards.iter().copied().sum();
    let mean = sum / (n as f64);
    match kind {
        GroupAdvantageKind::DrGrpo => rewards.iter().map(|&r| r - mean).collect(),
        GroupAdvantageKind::Rloo => {
            let denom = (n - 1) as f64;
            rewards.iter().map(|&r| r - (sum - r) / denom).collect()
        }
        GroupAdvantageKind::Grpo => {
            let var = rewards.iter().map(|&r| (r - mean).powi(2)).sum::<f64>() / (n as f64);
            let std = var.sqrt();
            if std < 1e-8 {
                vec![0.0; n]
            } else {
                rewards.iter().map(|&r| (r - mean) / (std + 1e-8)).collect()
            }
        }
    }
}

/// Length-bucketed rollout batch plan minimizing KV-cache padding across concurrent rollouts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RolloutBatchPlan {
    /// Original prompt indices grouped into balanced batches.
    pub batches: Vec<Vec<usize>>,
    /// Estimated padding waste ratio (`0.0` = identical lengths in every batch).
    pub estimated_padding_ratio: f64,
}

/// Groups prompt lengths into fixed-size batches sorted by length for high-throughput KV rollouts.
#[must_use]
pub fn plan_batched_rollouts(prompt_lengths: &[usize], max_batch_size: usize) -> RolloutBatchPlan {
    let bs = max_batch_size.max(1);
    let mut order: Vec<(usize, usize)> = prompt_lengths.iter().copied().enumerate().collect();
    order.sort_by_key(|&(_, len)| len);

    let mut batches = Vec::new();
    let mut total_slots = 0usize;
    let mut total_real = 0usize;

    for chunk in order.chunks(bs) {
        let max_len = chunk.iter().map(|&(_, l)| l).max().unwrap_or(0);
        total_slots += max_len * chunk.len();
        total_real += chunk.iter().map(|&(_, l)| l).sum::<usize>();
        batches.push(chunk.iter().map(|&(idx, _)| idx).collect());
    }

    let estimated_padding_ratio = if total_slots == 0 {
        0.0
    } else {
        1.0 - (total_real as f64) / (total_slots as f64)
    };
    RolloutBatchPlan {
        batches,
        estimated_padding_ratio,
    }
}

// --- Safe recursive-descent arithmetic evaluator (no shell, bounded recursion) ---

fn eval_arithmetic(input: &str) -> std::result::Result<f64, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let val = parse_add_sub(bytes, &mut pos, 0)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!("unexpected trailing character at byte {pos}"));
    }
    if !val.is_finite() {
        return Err("non-finite arithmetic result".to_owned());
    }
    Ok(val)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && b[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_add_sub(b: &[u8], pos: &mut usize, depth: usize) -> std::result::Result<f64, String> {
    if depth > MAX_EXPR_DEPTH {
        return Err("expression nesting depth exceeded".to_owned());
    }
    let mut lhs = parse_mul_div(b, pos, depth + 1)?;
    loop {
        skip_ws(b, pos);
        if *pos >= b.len() {
            break;
        }
        match b[*pos] {
            b'+' => {
                *pos += 1;
                lhs += parse_mul_div(b, pos, depth + 1)?;
            }
            b'-' => {
                *pos += 1;
                lhs -= parse_mul_div(b, pos, depth + 1)?;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_mul_div(b: &[u8], pos: &mut usize, depth: usize) -> std::result::Result<f64, String> {
    let mut lhs = parse_unary(b, pos, depth + 1)?;
    loop {
        skip_ws(b, pos);
        if *pos >= b.len() {
            break;
        }
        match b[*pos] {
            b'*' => {
                *pos += 1;
                lhs *= parse_unary(b, pos, depth + 1)?;
            }
            b'/' => {
                *pos += 1;
                let rhs = parse_unary(b, pos, depth + 1)?;
                if rhs.abs() < 1e-15 {
                    return Err("division by zero".to_owned());
                }
                lhs /= rhs;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_unary(b: &[u8], pos: &mut usize, depth: usize) -> std::result::Result<f64, String> {
    skip_ws(b, pos);
    if *pos < b.len() && b[*pos] == b'-' {
        *pos += 1;
        return Ok(-parse_unary(b, pos, depth + 1)?);
    }
    if *pos < b.len() && b[*pos] == b'+' {
        *pos += 1;
        return parse_unary(b, pos, depth + 1);
    }
    parse_primary(b, pos, depth + 1)
}

fn parse_primary(b: &[u8], pos: &mut usize, depth: usize) -> std::result::Result<f64, String> {
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err("unexpected end of expression".to_owned());
    }
    if b[*pos] == b'(' {
        *pos += 1;
        let inner = parse_add_sub(b, pos, depth + 1)?;
        skip_ws(b, pos);
        if *pos >= b.len() || b[*pos] != b')' {
            return Err("missing closing parenthesis".to_owned());
        }
        *pos += 1;
        return Ok(inner);
    }
    let start = *pos;
    while *pos < b.len() && (b[*pos].is_ascii_digit() || b[*pos] == b'.') {
        *pos += 1;
    }
    if *pos == start {
        return Err(format!("expected number at byte {start}"));
    }
    let slice = std::str::from_utf8(&b[start..*pos]).map_err(|_| "invalid utf8".to_owned())?;
    slice
        .parse::<f64>()
        .map_err(|_| format!("invalid number `{slice}`"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_turn_agent_episode_mask_and_advantages() {
        let reg = ToolRegistry::with_builtins();
        let mut turn = 0usize;
        let ep = run_multi_turn_episode("What is (12 + 8) * 3?", 6, &reg, 4, |transcript| {
            turn += 1;
            if turn == 1 {
                Ok((
                    r#"Let me calculate. <tool_call>{"name":"calculator","arguments":{"expression":"(12 + 8) * 3"}}</tool_call>"#
                        .to_owned(),
                    10,
                ))
            } else {
                assert!(transcript.contains("\"output\":\"60\""));
                Ok(("The answer is 60.".to_owned(), 5))
            }
        })
        .expect("episode succeeds");

        assert_eq!(ep.tool_calls_executed, 1);
        assert_eq!(ep.spans.len(), 4); // Prompt, Assistant, ToolResponse, Assistant
        let mask = build_assistant_only_loss_mask(&ep.spans);
        assert_eq!(mask.iter().filter(|&&v| v > 0.5).count(), 15); // 10 + 5 assistant tokens
        assert_eq!(mask[0..6].iter().sum::<f32>(), 0.0); // prompt masked out
        let tool_start = 6 + 10;
        let tool_end = tool_start + ep.spans[2].token_count;
        assert_eq!(mask[tool_start..tool_end].iter().sum::<f32>(), 0.0); // tool obs masked out

        // Advantages
        let adv = compute_group_advantages(&[1.0, 0.0, 1.0, 0.0], GroupAdvantageKind::Grpo);
        assert!(adv[0] > 0.9 && adv[1] < -0.9);
        let rloo = compute_group_advantages(&[1.0, 0.0, 0.0], GroupAdvantageKind::Rloo);
        assert!((rloo[0] - 1.0).abs() < 1e-9);

        // Allowlist rejects non-whitelisted program
        let sub =
            AllowlistSubprocessTool::new("exec", vec!["echo".to_owned()], Duration::from_secs(1));
        assert!(
            sub.execute(&json!({"program": "rm", "args": ["-rf", "/"]}))
                .is_err()
        );

        // Length bucketing minimizes padding waste
        let plan = plan_batched_rollouts(&[100, 12, 104, 14, 102, 11], 3);
        assert_eq!(plan.batches.len(), 2);
        assert!(plan.estimated_padding_ratio < 0.15);
    }
}
