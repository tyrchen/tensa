//! The JSON shapes of the `tensa serve` API this client reads and writes, as
//! the web Studio's `types.ts`, `runtimeApi.ts` and the server's
//! `StoredConversation` name them: a conversation saved here is one the web
//! Studio opens, and the other way round. Fields a server may leave out are
//! `Option` or default, so a newer server never breaks a reader.

use serde::{Deserialize, Serialize};

/// Who said a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// The user.
    User,
    /// The model.
    Assistant,
}

/// How much the model thinks before it answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// The alias decides.
    #[default]
    Auto,
    /// No thinking.
    Off,
    /// A small budget.
    Low,
    /// A large budget.
    High,
    /// The largest budget.
    Xhigh,
}

impl ReasoningEffort {
    /// Every effort, as the settings list them.
    pub const ALL: [ReasoningEffort; 5] = [
        ReasoningEffort::Auto,
        ReasoningEffort::Off,
        ReasoningEffort::Low,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
    ];

    /// The word the settings show, as the server takes it.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            ReasoningEffort::Auto => "auto",
            ReasoningEffort::Off => "off",
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Xhigh => "xhigh",
        }
    }
}

/// Which of the server's protocols a conversation speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiMode {
    /// `/v1/messages`, the Anthropic Messages API.
    #[default]
    Anthropic,
    /// `/v1/chat/completions`, the `OpenAI` Chat Completions API.
    Chat,
    /// `/v1/responses`, the `OpenAI` Responses API.
    Responses,
}

impl ApiMode {
    /// Every mode, as the settings list them.
    pub const ALL: [ApiMode; 3] = [ApiMode::Anthropic, ApiMode::Chat, ApiMode::Responses];

    /// The word the settings show.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            ApiMode::Anthropic => "Anthropic messages",
            ApiMode::Chat => "OpenAI chat completions",
            ApiMode::Responses => "OpenAI responses",
        }
    }

    /// The protocol's short name, as the web Studio's segmented buttons show it.
    #[must_use]
    pub fn short(self) -> &'static str {
        match self {
            ApiMode::Anthropic => "Anthropic",
            ApiMode::Chat => "OpenAI Chat",
            ApiMode::Responses => "Responses",
        }
    }
}

/// A tool call the model made.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Its id.
    pub id: String,
    /// The tool.
    pub name: String,
    /// The arguments, as JSON text.
    pub arguments: String,
}

/// What one reply cost, measured as it streamed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageStats {
    /// Milliseconds until the first token.
    pub ttft_ms: f64,
    /// Decode speed once the first token came.
    pub tok_per_sec: f64,
    /// The prompt's tokens.
    pub prompt_tokens: u64,
    /// The prompt tokens read from the cache.
    pub cached_tokens: u64,
    /// The reply's tokens.
    pub completion_tokens: u64,
    /// How long the model thought.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_duration_ms: Option<f64>,
    /// Why the model stopped (`end_turn`, `max_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// The state the server saved for the conversation, when it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_id: Option<String>,
    /// The Responses API's response id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
}

/// One message of a conversation, as the server stores it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatMessage {
    /// Its id, unique in the conversation.
    pub id: String,
    /// Who said it.
    pub role: Role,
    /// The text.
    pub content: String,
    /// The model's reasoning, when it thought aloud.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reasoning: String,
    /// The tool calls the model made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// What the reply cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<MessageStats>,
    /// Why the reply failed, when it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// When it was made, in Unix milliseconds.
    pub created_at: u64,
}

impl ChatMessage {
    /// A message said now.
    #[must_use]
    pub fn new(id: String, role: Role, content: impl Into<String>) -> Self {
        Self {
            id,
            role,
            content: content.into(),
            reasoning: String::new(),
            tool_calls: None,
            stats: None,
            error: None,
            created_at: unix_millis(),
        }
    }

    /// Whether the API may take the message: not a failed reply, and a user
    /// message, or a reply with text, reasoning or a tool call (the web
    /// Studio's history filter; a `tool_use` block is not an empty reply).
    #[must_use]
    pub fn is_sendable(&self) -> bool {
        self.error.is_none()
            && (self.role == Role::User
                || !self.content.is_empty()
                || !self.reasoning.is_empty()
                || self
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty()))
    }

    /// A reply that says nothing yet: no text, reasoning or tool call, and
    /// no error (the placeholder a send puts in, which Stop takes away).
    #[must_use]
    pub fn is_empty_reply(&self) -> bool {
        self.content.is_empty()
            && self.reasoning.is_empty()
            && self.tool_calls.as_ref().is_none_or(Vec::is_empty)
            && self.error.is_none()
    }
}

/// A conversation, as the server stores it (`StoredConversation`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Conversation {
    /// Its id (`^[A-Za-z0-9_-]{1,64}$`).
    pub id: String,
    /// Whose it is.
    pub user_id: String,
    /// The sidebar's title.
    pub title: String,
    /// The model alias.
    pub model: String,
    /// The protocol.
    pub api_mode: ApiMode,
    /// The messages, oldest first.
    pub messages: Vec<ChatMessage>,
    /// The state a continuation continues from, when the server saved one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_state_id: Option<String>,
    /// How many messages that state already encodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_encoded_message_count: Option<usize>,
    /// When it last changed, in Unix milliseconds.
    pub updated_at: i64,
}

impl Conversation {
    /// A new, empty conversation for `user_id` on `model`.
    #[must_use]
    pub fn new(user_id: &str, model: &str, api_mode: ApiMode) -> Self {
        Self {
            id: make_id("conv"),
            user_id: user_id.to_owned(),
            title: "New conversation".to_owned(),
            model: model.to_owned(),
            api_mode,
            messages: Vec::new(),
            active_state_id: None,
            state_encoded_message_count: None,
            updated_at: unix_millis().cast_signed(),
        }
    }

    /// The messages the API may take: a failed reply is left out, and so is
    /// a reply with neither text, reasoning nor a tool call.
    #[must_use]
    pub fn history(&self) -> Vec<ChatMessage> {
        self.messages
            .iter()
            .filter(|message| message.is_sendable())
            .cloned()
            .collect()
    }
}

/// The JSON schema a reply is asked to follow unless another is written.
pub const DEFAULT_JSON_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "summary": {
      "type": "string"
    },
    "points": {
      "type": "array",
      "items": {
        "type": "string"
      }
    },
    "confidence": {
      "type": "number"
    }
  },
  "required": [
    "summary",
    "points",
    "confidence"
  ],
  "additionalProperties": false
}"#;

/// The schema presets the web Studio offers, beside the default.
pub const SCHEMA_PRESETS: [(&str, &str); 2] = [
    ("Summary", DEFAULT_JSON_SCHEMA),
    (
        "CityInfo",
        r#"{
  "type": "object",
  "properties": {
    "city": {
      "type": "string"
    },
    "country": {
      "type": "string"
    },
    "population_millions": {
      "type": "number"
    },
    "landmark": {
      "type": "string"
    }
  },
  "required": [
    "city",
    "country",
    "population_millions",
    "landmark"
  ],
  "additionalProperties": false
}"#,
    ),
];

/// The settings of the Studio, per user: what the server keeps, and the key
/// this client keeps to itself.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ChatSettings {
    /// The system prompt a conversation starts with.
    pub system_prompt: String,
    /// The sampling temperature.
    pub temperature: f64,
    /// The nucleus sampling cutoff.
    pub top_p: f64,
    /// The most tokens a reply may hold.
    pub max_tokens: u32,
    /// How much to think.
    pub reasoning_effort: ReasoningEffort,
    /// The presence penalty.
    pub presence_penalty: f64,
    /// The frequency penalty.
    pub frequency_penalty: f64,
    /// Whether to ask for JSON matching `json_schema_text`.
    pub json_schema_enabled: bool,
    /// The JSON Schema, as text.
    pub json_schema_text: String,
    /// Whether the server saves a state per reply (what a fork continues).
    pub save_state: bool,
}

impl Default for ChatSettings {
    fn default() -> Self {
        Self {
            system_prompt: String::new(),
            temperature: 0.2,
            top_p: 0.9,
            max_tokens: 32_768,
            reasoning_effort: ReasoningEffort::Auto,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            json_schema_enabled: false,
            json_schema_text: DEFAULT_JSON_SCHEMA.to_owned(),
            save_state: false,
        }
    }
}

impl std::fmt::Debug for ChatSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatSettings")
            .field("system_prompt", &self.system_prompt)
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("max_tokens", &self.max_tokens)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("save_state", &self.save_state)
            .finish_non_exhaustive()
    }
}

/// `GET /health`: the server and its device.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Health {
    /// `ok` once it answers.
    pub status: String,
    /// The server's version.
    #[serde(default)]
    pub version: String,
    /// The device, as the backend names it.
    #[serde(default)]
    pub device: String,
    /// The backend (`metal`, `cuda`).
    #[serde(default)]
    pub backend: String,
    /// How many models are resident.
    #[serde(default)]
    pub loaded_models: u32,
    /// The chat engine, once one is loaded.
    #[serde(default)]
    pub engine: Option<EngineHealth>,
}

/// The chat engine behind `/health`: the chip brand it runs on, whether the
/// backend's NAX kernels were verified, and its multi-token prediction head.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineHealth {
    /// The chip, as the engine names it.
    pub chip_brand: String,
    /// Whether the backend's NAX kernels were verified.
    #[serde(default)]
    pub nax_verified: bool,
    /// Whether a multi-token prediction head is there.
    #[serde(default)]
    pub mtp_available: bool,
    /// How many tokens the head drafts.
    #[serde(default)]
    pub mtp_draft_depth: u32,
}

/// Minimal runtime descriptor nested under `tensa` on `/v1/models` entries.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ModelAliasTensa {
    /// Model family and advertised capabilities.
    pub descriptor: ModelDescriptor,
}

/// One entry of `GET /v1/models`: a model alias.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ModelAliasInfo {
    /// The alias a request names.
    pub id: String,
    /// Owning model family (`qwen4`, `gemma4`, ...), if reported by the server.
    #[serde(default)]
    pub owned_by: Option<String>,
    /// What the alias selects, in a sentence.
    #[serde(default)]
    pub description: Option<String>,
    /// Optional runtime snapshot carrying model family & capabilities.
    #[serde(default)]
    pub tensa: Option<ModelAliasTensa>,
}

impl ModelAliasInfo {
    /// Whether this `/v1/models` entry can serve Chat endpoints (`qwen4`, `gemma4`, `inkling2`,
    /// or `chat` capability; entries without metadata are treated as legacy Qwen4 aliases).
    #[must_use]
    pub fn is_chat_model(&self) -> bool {
        let family = self
            .tensa
            .as_ref()
            .map(|snap| snap.descriptor.family.as_str())
            .or(self.owned_by.as_deref());
        if matches!(family, Some("qwen4" | "gemma4" | "inkling2")) {
            return true;
        }
        if let Some(ref snap) = self.tensa {
            return snap.descriptor.capabilities.iter().any(|cap| cap == "chat");
        }
        self.owned_by
            .as_deref()
            .is_none_or(|owner| owner == "qwen4-rs")
    }
}

/// `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ModelsResponse {
    /// The aliases.
    #[serde(default)]
    pub data: Vec<ModelAliasInfo>,
}

/// A Studio user profile.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioUser {
    /// Its id (`^[A-Za-z0-9_-]{1,64}$`).
    pub id: String,
    /// The name shown.
    pub name: String,
    /// The avatar's color, as `#rrggbb`.
    #[serde(default)]
    pub avatar_color: String,
    /// How many conversations it has.
    #[serde(default)]
    pub conversation_count: u32,
    /// When it was made, in Unix milliseconds.
    #[serde(default)]
    pub created_at: u64,
    /// When it last changed, in Unix milliseconds.
    #[serde(default)]
    pub updated_at: u64,
}

/// `GET /v1/users`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct UsersResponse {
    /// The users.
    #[serde(default)]
    pub users: Vec<StudioUser>,
}

/// `POST /v1/users` and `PATCH /v1/users/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct UserResponse {
    /// The user.
    pub user: StudioUser,
}

/// The body of `POST /v1/users`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateUserRequest {
    /// The name shown.
    pub name: String,
    /// The avatar's color.
    pub avatar_color: String,
}

/// The body of `PATCH /v1/users/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateUserRequest {
    /// The new name, when renamed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The new color, when changed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avatar_color: Option<String>,
}

/// `GET /v1/conversations`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ConversationsResponse {
    /// The user's conversations.
    #[serde(default)]
    pub conversations: Vec<Conversation>,
    /// Whether the server keeps them (false: it has no store, and nothing
    /// saved will come back).
    #[serde(default)]
    pub persistent: bool,
}

/// `GET /v1/studio/settings`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsResponse {
    /// The settings, once saved.
    #[serde(default)]
    pub settings: Option<ChatSettings>,
}

/// Where a job is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// Waiting for a worker.
    Queued,
    /// Loading its model.
    LoadingModel,
    /// Running.
    Running,
    /// Done; its artifact is ready.
    Completed,
    /// It failed.
    Failed,
    /// It was cancelled.
    Cancelled,
}

impl JobState {
    /// The word the list shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::LoadingModel => "loading model",
            JobState::Running => "running",
            JobState::Completed => "completed",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }

    /// Whether nothing more will happen to the job.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            JobState::Completed | JobState::Failed | JobState::Cancelled
        )
    }
}

/// One entry of `GET /v1/jobs`: a long-running generation.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobRecord {
    /// Its id.
    pub id: String,
    /// What it makes (`music`, `video`, `svg`, ...).
    #[serde(default)]
    pub capability: String,
    /// The model.
    #[serde(default)]
    pub model_id: String,
    /// Where it is.
    pub state: JobState,
    /// How far, 0 to 1.
    #[serde(default)]
    pub progress: f64,
    /// What it is doing, in a phrase.
    #[serde(default)]
    pub stage: String,
    /// The artifact it made, once done.
    #[serde(default)]
    pub artifact_id: Option<String>,
    /// Why it failed.
    #[serde(default)]
    pub error: Option<String>,
    /// What the job wrote down as it went (a plan, a stage's detail, counts).
    #[serde(default)]
    pub metadata: serde_json::Value,
    /// When it was made, in Unix seconds.
    #[serde(default)]
    pub created_at_unix_s: Option<u64>,
}

/// What the page shows of a video job that failed without saying why, as the
/// web Studio's does.
pub const JOB_FAILED_MESSAGE: &str = "Video generation failed";

impl JobRecord {
    /// What the job wrote down under `key`, when it is a string (a stage's
    /// key, a message).
    #[must_use]
    pub fn meta_text(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(serde_json::Value::as_str)
    }

    /// What the job wrote down under `key`, when it is a number (seconds,
    /// mebibytes, counts).
    #[must_use]
    pub fn meta_number(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(serde_json::Value::as_f64)
    }

    /// The key of the stage the job is on, as the server words it
    /// (`stage_b_dit`): what its metadata says, else its stage.
    #[must_use]
    pub fn stage_key(&self) -> &str {
        self.meta_text("stageKey").unwrap_or(&self.stage)
    }

    /// What it is doing, in the server's words: the message its metadata
    /// carries, else its stage, else that it is starting.
    #[must_use]
    pub fn message(&self) -> &str {
        match self.meta_text("message") {
            Some(message) if !message.is_empty() => message,
            _ if !self.stage.is_empty() => &self.stage,
            _ => "Starting…",
        }
    }

    /// How long the job has run, in seconds.
    #[must_use]
    pub fn elapsed_secs(&self) -> Option<f64> {
        self.meta_number("elapsedSecs")
    }

    /// The GPU memory the job holds, in MiB.
    #[must_use]
    pub fn gpu_allocated_mib(&self) -> Option<f64> {
        self.meta_number("gpuAllocatedMib")
    }
}

/// `GET /v1/jobs`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct JobsResponse {
    /// The jobs, newest first.
    #[serde(default)]
    pub jobs: Vec<JobRecord>,
}

/// The body of `POST /v1/runtime/models/load`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadModelRequest {
    /// The model.
    pub model_id: String,
    /// Whether to pin it (never evicted while idle).
    pub pin: bool,
    /// How long the model stays resident once idle, in seconds; the server's
    /// default when left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive_s: Option<u64>,
}

/// The body of `POST /v1/runtime/models/unload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnloadModelRequest {
    /// The model; `None` with `all` unloads every one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Whether to unload every model.
    pub all: bool,
}

/// `POST /v1/state/fork`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkResponse {
    /// The states forked, in order.
    #[serde(default, rename = "forkedStateIds", alias = "forked_state_ids")]
    pub forked_state_ids: Vec<String>,
}

/// One saved state, as `GET /v1/state` lists it.
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct StateHandle {
    /// Its id (`state-…`).
    pub state_id: String,
    /// How many tokens the state holds.
    pub tokens: usize,
    /// How long ago it was saved, in seconds.
    pub age_secs: u64,
    /// What it holds on the device, in bytes, when the server says.
    #[serde(default)]
    pub bytes: Option<u64>,
}

/// `GET /v1/state`: the saved states.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct StateListResponse {
    /// The states.
    #[serde(default)]
    pub states: Vec<StateHandle>,
    /// The states, as an older server named them.
    #[serde(default)]
    pub data: Vec<StateHandle>,
}

impl StateListResponse {
    /// The states, as either name holds them.
    #[must_use]
    pub fn list(self) -> Vec<StateHandle> {
        if self.states.is_empty() {
            self.data
        } else {
            self.states
        }
    }
}

/// `GET /v1/runtime/status`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    /// The device's name.
    pub device_name: String,
    /// The backend's name (`metal`, `cuda`).
    pub backend: String,
    /// The Metal tier, on Apple Silicon.
    #[serde(default)]
    pub metal_tier: Option<String>,
    /// What the device recommends for a working set, in bytes.
    #[serde(default)]
    pub recommended_max_working_set_bytes: u64,
    /// The memory budget the runtime keeps to, in bytes.
    #[serde(default)]
    pub memory_budget_bytes: u64,
    /// What the device has allocated, in bytes.
    #[serde(default)]
    pub device_allocated_bytes: u64,
    /// What the loaded models weigh, in bytes.
    #[serde(default)]
    pub tracked_model_bytes: u64,
    /// How many models are resident.
    #[serde(default)]
    pub loaded_models: u32,
    /// How many models are registered.
    #[serde(default)]
    pub registered_models: u32,
}

/// A model as the runtime registered it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDescriptor {
    /// The id a load or unload names.
    pub id: String,
    /// The family (`qwen4`, `voxcpm`, ...).
    pub family: String,
    /// What the model can do (`chat`, `tts`, `asr`, `music`, `video`, `svg`).
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// The model's size once loaded, in bytes.
    #[serde(default)]
    pub estimated_bytes: u64,
    /// The directory the weights load from.
    #[serde(default)]
    pub source_path: Option<String>,
    /// How long it stays resident idle, in seconds.
    #[serde(default)]
    pub default_keep_alive_s: Option<u64>,
}

/// Where a model is in its lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelState {
    /// Not in GPU memory.
    Unloaded,
    /// Loading.
    Loading,
    /// Resident and serving.
    Ready,
    /// Being evicted.
    Unloading,
}

impl ModelState {
    /// The word the UI shows for the state.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            ModelState::Unloaded => "unloaded",
            ModelState::Loading => "loading",
            ModelState::Ready => "ready",
            ModelState::Unloading => "unloading",
        }
    }
}

/// One entry of `GET /v1/runtime/models`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSnapshot {
    /// The model.
    pub descriptor: ModelDescriptor,
    /// Where it is.
    pub state: ModelState,
    /// What it holds on the device, in bytes.
    #[serde(default)]
    pub allocated_bytes: u64,
    /// How many leases keep it resident.
    #[serde(default)]
    pub active_leases: u32,
    /// Whether it is pinned in memory.
    #[serde(default)]
    pub pinned: bool,
    /// Its idle TTL, in seconds.
    #[serde(default)]
    pub keep_alive_s: Option<u64>,
    /// How long it has been idle, in seconds.
    #[serde(default)]
    pub idle_seconds: Option<f64>,
    /// When it was loaded, in Unix seconds.
    #[serde(default)]
    pub loaded_at_unix_s: Option<u64>,
    /// How many times it was loaded.
    #[serde(default)]
    pub load_count: Option<u64>,
    /// When the current load began, in Unix milliseconds.
    #[serde(default)]
    pub loading_started_at_unix_ms: Option<u64>,
}

/// `GET /v1/runtime/models`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RuntimeModelsResponse {
    /// The registered models.
    #[serde(default)]
    pub models: Vec<ModelSnapshot>,
}

/// What `GET /v1/runtime/events` says as each model changes state.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum RuntimeEventPayload {
    /// A model started loading.
    ModelLoading {
        /// The model.
        model_id: String,
        /// Its size, in bytes.
        estimated_bytes: u64,
        /// Whether it is the first load since the server started.
        first_load: Option<bool>,
        /// When the load began, in Unix milliseconds.
        started_at_unix_ms: Option<u64>,
    },
    /// A model became resident.
    ModelLoaded {
        /// The model.
        model_id: String,
        /// What it holds, in bytes.
        allocated_bytes: u64,
        /// What the device holds now, in bytes.
        device_allocated_bytes: u64,
        /// Whether it was the first load since the server started.
        first_load: Option<bool>,
        /// How long the load took, in milliseconds.
        elapsed_ms: Option<u64>,
    },
    /// A model left GPU memory.
    ModelUnloaded {
        /// The model.
        model_id: String,
        /// Why it left (`ttl`, `evicted`, `explicit`).
        reason: String,
        /// What the device holds now, in bytes.
        device_allocated_bytes: u64,
    },
    /// A load failed.
    ModelLoadFailed {
        /// The model.
        model_id: String,
        /// Why.
        reason: String,
        /// Whether it was the first load since the server started.
        first_load: Option<bool>,
        /// How long the attempt took, in milliseconds.
        elapsed_ms: Option<u64>,
    },
}

/// The `snapshot` event of `/v1/runtime/events`: the state before the events
/// that follow it.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeSnapshot {
    /// The runtime's status.
    #[serde(default)]
    pub status: Option<RuntimeStatus>,
    /// The registered models.
    #[serde(default)]
    pub models: Option<Vec<ModelSnapshot>>,
}

/// Formats a byte count as the web Studio does (`19.60 GiB`, `704.0 MiB`).
#[must_use]
#[allow(clippy::cast_precision_loss)] // a byte count as a float of GiB: the mantissa is enough
pub fn format_bytes(bytes: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else {
        format!("{} KiB", (bytes / 1024).max(1))
    }
}

/// How long ago a Unix time was, as the web Studio says it (`just now`,
/// `5m ago`).
#[must_use]
pub fn format_time_ago(unix_millis: i64, now_millis: i64) -> String {
    let seconds = (now_millis - unix_millis).max(0) / 1000;
    if seconds < 60 {
        "just now".to_owned()
    } else if seconds < 3600 {
        format!("{}m ago", seconds / 60)
    } else if seconds < 86_400 {
        format!("{}h ago", seconds / 3600)
    } else {
        format!("{}d ago", seconds / 86_400)
    }
}

/// Now, in Unix milliseconds.
#[must_use]
pub fn unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
        })
}

/// An id for a message or a conversation: the prefix, the time in base 36,
/// and a counter, as the web Studio's `makeId` does.
#[must_use]
pub fn make_id(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let time = unix_millis();
    format!("{prefix}_{time:x}_{count:x}")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_read_runtime_events_with_their_camel_case_fields() {
        let json = r#"{"type":"modelLoaded","modelId":"qwen4-35b-a3b","allocatedBytes":100,"deviceAllocatedBytes":200,"elapsedMs":12}"#;
        let event: RuntimeEventPayload = serde_json::from_str(json).unwrap();
        assert_eq!(
            event,
            RuntimeEventPayload::ModelLoaded {
                model_id: "qwen4-35b-a3b".to_owned(),
                allocated_bytes: 100,
                device_allocated_bytes: 200,
                first_load: None,
                elapsed_ms: Some(12),
            }
        );
    }

    #[test]
    fn test_should_format_bytes_as_the_web_studio_does() {
        assert_eq!(format_bytes(0), "1 KiB");
        assert_eq!(format_bytes(1024), "1 KiB");
        assert_eq!(format_bytes(704 * 1024), "704 KiB");
        assert_eq!(format_bytes(704 * 1024 * 1024), "704.0 MiB");
        assert_eq!(format_bytes(40 * 1024 * 1024 * 1024), "40.00 GiB");
        assert_eq!(format_bytes(1536 * 1024), "1.5 MiB");
        assert_eq!(format_bytes(40 * 1024 * 1024 * 1024), "40.00 GiB");
    }

    #[test]
    fn test_should_say_how_long_ago_a_time_was() {
        let now = 10_000_000;
        assert_eq!(format_time_ago(now - 5_000, now), "just now");
        assert_eq!(format_time_ago(now - 5 * 60_000, now), "5m ago");
        assert_eq!(format_time_ago(now - 3 * 3_600_000, now), "3h ago");
        assert_eq!(format_time_ago(now - 2 * 86_400_000, now), "2d ago");
        assert_eq!(format_time_ago(now + 1_000, now), "just now");
    }

    #[test]
    fn test_should_round_trip_a_conversation_as_the_web_studio_writes_it() {
        let json = r#"{"id":"conv_1","userId":"default","title":"T","model":"qwen4-instant","apiMode":"anthropic","messages":[{"id":"m1","role":"user","content":"Hi","createdAt":5},{"id":"m2","role":"assistant","content":"Hello","reasoning":"hmm","createdAt":6,"stats":{"ttftMs":10.0,"tokPerSec":2.0,"promptTokens":1,"cachedTokens":0,"completionTokens":2}}],"updatedAt":7}"#;
        let conversation: Conversation = serde_json::from_str(json).unwrap();
        assert_eq!(conversation.messages.len(), 2);
        assert_eq!(conversation.messages[1].reasoning, "hmm");
        let saved = serde_json::to_string(&conversation).unwrap();
        assert!(saved.contains("\"apiMode\":\"anthropic\""));
        assert!(
            !saved.contains("\"reasoning\":\"\""),
            "an empty reasoning is left out: {saved}"
        );
    }

    #[test]
    fn test_should_fill_settings_from_a_partial_document() {
        let settings: ChatSettings = serde_json::from_str(r#"{"temperature":0.7}"#).unwrap();
        assert_eq!(settings.temperature, 0.7);
        assert_eq!(settings.max_tokens, 32_768);
        let json = serde_json::to_string(&settings).unwrap();
        assert!(
            !json.contains("apiKey"),
            "the key is never part of the settings: {json}"
        );
    }

    #[test]
    fn test_should_make_ids_that_differ_and_start_with_the_prefix() {
        let a = make_id("msg");
        let b = make_id("msg");
        assert!(a.starts_with("msg_") && b.starts_with("msg_"));
        assert_ne!(a, b);
    }

    #[test]
    fn test_should_recognize_inkling2_and_gemma4_and_qwen4_as_chat_models() {
        for family in ["qwen4", "gemma4", "inkling2"] {
            let info = ModelAliasInfo {
                id: family.to_owned(),
                owned_by: Some(family.to_owned()),
                description: None,
                tensa: None,
            };
            assert!(info.is_chat_model(), "expected {family} to be a chat model");
        }
        let tts = ModelAliasInfo {
            id: "voxcpm2".to_owned(),
            owned_by: Some("voxcpm".to_owned()),
            description: None,
            tensa: None,
        };
        assert!(!tts.is_chat_model());
    }
}
