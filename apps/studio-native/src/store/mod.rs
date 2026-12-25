//! The app's state: what `main` handed it, the server it talks to, the
//! shell's tab, the users, the settings, the runtime as the server reports
//! it, and the conversations. Plain functions over a few globals (one per
//! surface, so every test has its own); nothing outside writes a signal these
//! functions do not write. What the server keeps is the truth: the app reads
//! it when a user is chosen and writes it back after each change.

pub mod asr;
pub mod decide;
pub mod media;
pub mod music;
pub mod realtime;
pub mod recording;
pub mod speech;
pub mod svg;
pub mod video;

/// Runs `f` on the runtime's blocking threads and gives its answer; a task
/// that ended without one is an error.
pub(crate) async fn off_thread<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    blocking(f)
        .await
        .unwrap_or_else(|joined| Err(format!("the task ended: {joined}")))
}

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    fmt,
    future::Future,
    rc::Rc,
    sync::OnceLock,
    time::{Duration, Instant},
};

use nsh_core::{element::codes, prelude::*, storage::Storage};
use tokio::sync::mpsc;

use crate::api::{
    self,
    dto::{
        ApiMode, ChatMessage, ChatSettings, Conversation, Health, JobRecord, JobState,
        ModelAliasInfo, ModelSnapshot, ModelState, Role, RuntimeEventPayload, RuntimeSnapshot,
        StateHandle, StudioUser,
    },
    sse::{SharedEventSource, SseEvent, StreamRequest},
    stream::{self, RequestOptions, StreamEvent, is_truncated},
};

/// The server a `tensa serve` with no arguments listens on.
pub const DEFAULT_SERVER: &str = "http://127.0.0.1:8420";

/// The storage key of the user the app last showed.
const ACTIVE_USER_KEY: &str = "tensa_studio_active_user";

/// The storage key of the theme the user chose, as the web Studio's
/// `localStorage` keeps it (`light` or `dark`; nothing until a choice).
const THEME_KEY: &str = "tensa_studio_theme_v1";

/// How long a model's pill glows after it became ready, as the web's
/// `animate-model-ready`.
pub const READY_GLOW_MS: u64 = 2600;

/// How many replies a single send may stitch on when each runs out of tokens.
const MAX_AUTO_CONTINUES: usize = 3;

/// What `main` parsed from the command line, read when the engine starts.
#[derive(Debug, Clone)]
pub struct Launch {
    /// The server's base URL.
    pub server: String,
    /// The key every call sends, when the server wants one.
    pub api_key: String,
}

static LAUNCH: OnceLock<Launch> = OnceLock::new();

/// Records what `main` parsed (once per process); `false` if it was set
/// already.
pub fn set_launch(launch: Launch) -> bool {
    LAUNCH.set(launch).is_ok()
}

/// The server the app talks to, and as whom.
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ServerConfig {
    /// The server's base URL.
    pub base_url: String,
    /// The key sent as `Authorization: Bearer`, when the server wants one.
    pub api_key: String,
    /// The user whose conversations the app shows (`X-Tensa-User`).
    pub user_id: String,
}

impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    "none"
                } else {
                    "<redacted>"
                },
            )
            .field("user_id", &self.user_id)
            .finish()
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        let from_env = || {
            std::env::var("TENSA_SERVER_URL")
                .ok()
                .filter(|value| !value.trim().is_empty())
        };
        Self {
            // `--server` when `main` parsed it; else the environment, for a host
            // that runs the root without `main` (`nsh run`, `nsh test`); else the
            // server on this machine.
            base_url: LAUNCH
                .get()
                .map(|launch| launch.server.clone())
                .or_else(from_env)
                .unwrap_or_else(|| DEFAULT_SERVER.to_owned())
                .trim_end_matches('/')
                .to_owned(),
            api_key: LAUNCH
                .get()
                .map_or_else(String::new, |launch| launch.api_key.clone()),
            user_id: Storage::get_item(ACTIVE_USER_KEY)
                .filter(|id| !id.trim().is_empty())
                .unwrap_or_else(|| "default".to_owned()),
        }
    }
}

/// The server configuration.
#[must_use]
pub fn config() -> Signal<ServerConfig> {
    global()
}

/// `path` (starting with `/`) on the server.
#[must_use]
pub fn url(path: &str) -> String {
    config().with(|config| format!("{}{path}", config.base_url.trim_end_matches('/')))
}

/// The headers every call sends, as the web Studio's `authHeaders` does.
#[must_use]
pub fn auth_headers() -> Vec<(String, String)> {
    config().with(|config| {
        let mut headers = vec![("Content-Type".to_owned(), "application/json".to_owned())];
        let key = config.api_key.trim();
        if !key.is_empty() {
            headers.push(("Authorization".to_owned(), format!("Bearer {key}")));
        }
        let user = config.user_id.trim();
        if !user.is_empty() {
            headers.push(("X-Tensa-User".to_owned(), user.to_owned()));
        }
        headers
    })
}

/// Sets the server's base URL and key (the settings panel).
pub fn set_server(base_url: &str, api_key: &str) {
    let base_url = base_url.trim_end_matches('/');
    config().update(|config| {
        config.base_url.clear();
        config.base_url.push_str(base_url);
        config.api_key.clear();
        config.api_key.push_str(api_key);
    });
}

/// Runs `future` as the app's own, not as the control that asked for it: a
/// task spawned under a control ends when the control goes (a dialog
/// closing, a row leaving, a button changing), and an action the user asked
/// for must finish whatever happens to the control.
pub(crate) fn spawn_app<T: 'static>(future: impl Future<Output = T> + 'static) {
    drop(spawn_app_task(future));
}

/// [`spawn_app`] with the task returned, to cancel it later.
fn spawn_app_task<T: 'static>(future: impl Future<Output = T> + 'static) -> Spawned<T> {
    Owner::detached().run(|| spawn(future))
}

/// The task running each block's server run, to cancel it as the web's
/// abort does.
#[derive(Default)]
struct CodeTasks(Rc<RefCell<HashMap<String, Spawned<()>>>>);

impl fmt::Debug for CodeTasks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CodeTasks(..)")
    }
}

fn code_tasks() -> Signal<CodeTasks> {
    global()
}

// --- The shell ---------------------------------------------------------------

/// A tab of the left rail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tab {
    /// The conversation.
    #[default]
    Chat,
    /// The full-duplex voice call.
    Realtime,
    /// The Strands Decider.
    Decide,
    /// Speech synthesis.
    Speech,
    /// Transcription.
    Transcribe,
    /// Music.
    Music,
    /// Video.
    Video,
    /// Image to SVG.
    Svg,
    /// Models and memory.
    Runtime,
}

impl Tab {
    /// Every tab, in the rail's order.
    pub const ALL: [Tab; 9] = [
        Tab::Chat,
        Tab::Realtime,
        Tab::Decide,
        Tab::Speech,
        Tab::Transcribe,
        Tab::Music,
        Tab::Video,
        Tab::Svg,
        Tab::Runtime,
    ];

    /// The word under the icon.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Tab::Chat => "Chat",
            Tab::Realtime => "Realtime",
            Tab::Decide => "Decide",
            Tab::Speech => "Speech",
            Tab::Transcribe => "ASR",
            Tab::Music => "Music",
            Tab::Video => "Video",
            Tab::Svg => "SVG",
            Tab::Runtime => "Runtime",
        }
    }

    /// Whether the tab has a page yet.
    #[must_use]
    pub fn available(self) -> bool {
        matches!(
            self,
            Tab::Chat
                | Tab::Realtime
                | Tab::Decide
                | Tab::Speech
                | Tab::Transcribe
                | Tab::Music
                | Tab::Video
                | Tab::Svg
                | Tab::Runtime
        )
    }
}

/// The selected tab.
#[must_use]
pub fn tab() -> Signal<Tab> {
    global()
}

/// The tabs whose page was opened once and stays mounted, so a stream in it
/// is not cut by switching away (the web Studio's `mountedTabs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mounted(u16);

impl Default for Mounted {
    fn default() -> Self {
        Self(1 << Tab::Chat as u16)
    }
}

impl Mounted {
    /// Whether `tab`'s page is mounted.
    #[must_use]
    pub fn has(self, tab: Tab) -> bool {
        self.0 & (1 << tab as u16) != 0
    }

    /// `self`, with `tab`'s page mounted.
    #[must_use]
    pub fn mount(self, tab: Tab) -> Self {
        Self(self.0 | (1 << tab as u16))
    }
}

/// The mounted tabs.
#[must_use]
pub fn mounted() -> Signal<Mounted> {
    global()
}

/// Selects `next`: its page is mounted if it was not, and shown.
pub fn select(next: Tab) {
    if !next.available() {
        return;
    }
    tab().set(next);
    mounted().update(|mounted| *mounted = mounted.mount(next));
}

/// The appearance the app asks for.
#[must_use]
pub fn appearance() -> Signal<Appearance> {
    global()
}

/// The theme the user chose, read at startup: the web Studio's key keeps
/// `light` or `dark`; with nothing there (the first launch) the app follows
/// the system.
#[must_use]
pub fn saved_appearance() -> Appearance {
    appearance_from_saved(Storage::get_item(THEME_KEY).as_deref())
}

/// The appearance a saved theme stands for: `light` or `dark` as the web
/// Studio writes them; anything else, the system's.
#[must_use]
fn appearance_from_saved(saved: Option<&str>) -> Appearance {
    match saved {
        Some("light") => Appearance::Light,
        Some("dark") => Appearance::Dark,
        _ => Appearance::System,
    }
}

/// The appearance the theme toggle goes to from the scheme shown now: the
/// other one, as the web Studio's `setDark(d => !d)`.
#[must_use]
fn toggled_appearance(shown_dark: bool) -> Appearance {
    if shown_dark {
        Appearance::Light
    } else {
        Appearance::Dark
    }
}

/// Shows the theme the user chose last time, or the system's, as the app
/// starts.
pub fn start_appearance() {
    let saved = saved_appearance();
    appearance().set(saved);
    set_color_scheme(saved);
}

/// The theme to keep for `next`, as the web Studio writes it; nothing for
/// the system's own, which is never asked for.
#[must_use]
fn saved_theme(next: Appearance) -> Option<&'static str> {
    match next {
        Appearance::Light => Some("light"),
        Appearance::Dark => Some("dark"),
        Appearance::System => None,
    }
}

/// Asks for `next` and keeps the choice, so the next launch shows it too.
pub fn set_appearance(next: Appearance) {
    appearance().set(next);
    if let Some(saved) = saved_theme(next)
        && let Err(error) = Storage::set_item(THEME_KEY, saved)
    {
        log::warn!("storage: {error}");
    }
    set_color_scheme(next);
}

/// Switches the theme shown: the resolved scheme flips, so from a dark
/// system the first press goes light, as the web Studio's `setDark(d => !d)`.
pub fn toggle_appearance() {
    set_appearance(toggled_appearance(dark()));
}

// --- Users -------------------------------------------------------------------

/// The Studio's user profiles, as the server lists them.
#[must_use]
pub fn users() -> Signal<Vec<StudioUser>> {
    global()
}

/// The last error of the users' actions (its own type, so it is its own
/// signal, apart from the global banner's).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserError(pub Option<String>);

/// The last error of the users' actions, shown in the user menu until the
/// next switch or create.
#[must_use]
pub fn user_error() -> Signal<UserError> {
    global()
}

/// Clears the user menu's error.
pub fn clear_user_error() {
    user_error().set(UserError(None));
}

/// Records why a user action failed: the menu shows it, and the global
/// banner says it too when the menu is closed.
fn fail_user(message: String) {
    log::warn!("{message}");
    user_error().set(UserError(Some(message.clone())));
    raise_notice(message);
}

/// The user the app shows conversations for.
#[must_use]
pub fn active_user() -> Option<StudioUser> {
    let id = config().with(|config| config.user_id.clone());
    users().with(|users| users.iter().find(|user| user.id == id).cloned())
}

/// Reads the users from the server.
pub async fn load_users() {
    match api::client::users().await {
        Ok(list) => users().set(list),
        Err(error) => log::warn!("users: {error}"),
    }
}

/// Shows `user`'s conversations and settings; remembered for the next launch.
pub fn select_user(user: &StudioUser) {
    // The web Studio remounts the chat for another user: its streams end
    // and its drafts go.
    abort_all_streams();
    clear_user_error();
    config().update(|config| config.user_id.clone_from(&user.id));
    if let Err(error) = Storage::set_item(ACTIVE_USER_KEY, user.id.clone()) {
        log::warn!("storage: {error}");
    }
    // Detached from the menu row that asked: the lists must arrive after it
    // closed.
    spawn_app(async move {
        load_conversations().await;
        load_settings().await;
    });
}

/// Ends every reply streaming, as leaving the chat does: the tasks are
/// cancelled, an empty placeholder goes, and nothing is saved for a user
/// who is being left.
pub fn abort_all_streams() {
    let streaming = chat().with(|chat| chat.streaming.clone());
    chat_tasks().with(|tasks| {
        // A task is detached: dropping its handle keeps it running; only
        // `cancel` ends it.
        for (_, task) in tasks.0.borrow_mut().drain() {
            task.cancel();
        }
    });
    chat().update(|chat| {
        chat.streaming.clear();
        chat.drafts.clear();
        for id in &streaming {
            edit_conversation(chat, id, drop_empty_reply);
        }
    });
}

/// Takes the trailing assistant message away while it says nothing (the
/// web Studio's stopped placeholder).
fn drop_empty_reply(conversation: &mut Conversation) {
    if conversation
        .messages
        .last()
        .is_some_and(|reply| reply.role == Role::Assistant && reply.is_empty_reply())
    {
        conversation.messages.pop();
    }
}

/// Makes a user profile with `color` for its avatar and shows it; `false`
/// when the name is blank.
#[must_use]
pub fn create_user(name: &str, color: &str) -> bool {
    let name = name.trim();
    if name.is_empty() {
        return false;
    }
    clear_user_error();
    let color = AVATAR_PALETTE
        .iter()
        .find(|candidate| **candidate == color)
        .map_or(AVATAR_PALETTE[0], |color| *color);
    let request = api::dto::CreateUserRequest {
        name: name.to_owned(),
        avatar_color: color.to_owned(),
    };
    spawn_app(async move {
        match api::client::create_user(&request).await {
            Ok(user) => {
                load_users().await;
                select_user(&user);
            }
            Err(error) => fail_user(format!("Could not create the user: {error}")),
        }
    });
    true
}

/// The color the new-user form offers next, as the web Studio's does: the
/// one after the last of as many users as there are.
#[must_use]
pub fn next_avatar_color() -> &'static str {
    AVATAR_PALETTE[(users().with(Vec::len) + 1) % AVATAR_PALETTE.len()]
}

/// The color the new-user form starts on: the web Studio's second.
pub const NEW_USER_COLOR: &str = AVATAR_PALETTE[1];

/// Renames any user, not only the one shown.
pub fn rename_user(id: &str, name: &str) {
    let name = name.trim();
    if name.is_empty() {
        return;
    }
    clear_user_error();
    let request = api::dto::UpdateUserRequest {
        name: Some(name.to_owned()),
        avatar_color: None,
    };
    let id = id.to_owned();
    spawn_app(async move {
        match api::client::update_user(&id, &request).await {
            Ok(_) => load_users().await,
            Err(error) => fail_user(format!("Could not rename the user: {error}")),
        }
    });
}

/// Deletes a user; another one is shown. The default profile cannot go.
pub fn delete_user(id: &str) {
    if id == "default" {
        return;
    }
    clear_user_error();
    let id = id.to_owned();
    spawn_app(async move {
        if let Err(error) = api::client::delete_user(&id).await {
            fail_user(format!("Could not delete the user: {error}"));
            return;
        }
        load_users().await;
        if config().with(|config| config.user_id == id) {
            let fallback = users().with(|users| {
                users
                    .iter()
                    .find(|user| user.id == "default")
                    .or_else(|| users.first())
                    .cloned()
            });
            if let Some(fallback) = fallback {
                select_user(&fallback);
            }
        }
    });
}

/// The Studio's avatar colors, as the web Studio lists them.
pub const AVATAR_PALETTE: &[&str] = &[
    "#d97757", "#2d7a56", "#3b82f6", "#8b5cf6", "#ec4899", "#d97706", "#0891b2", "#dc2626",
];

// --- Settings ----------------------------------------------------------------

/// The active user's settings (the key stays on this device).
#[must_use]
pub fn settings() -> Signal<ChatSettings> {
    global()
}

/// The model aliases the server serves.
#[must_use]
pub fn models() -> Signal<Vec<ModelAliasInfo>> {
    global()
}

/// The `max_tokens` the web Studio had before it raised it, upgraded on load
/// so HTML and code replies are not cut.
const LEGACY_MAX_TOKENS: u32 = 2048;

/// Reads the settings of the active user, keeping the key this device has.
pub async fn load_settings() {
    match api::client::settings().await {
        Ok(Some(saved)) => {
            settings().set(match saved {
                saved if saved.max_tokens == LEGACY_MAX_TOKENS => ChatSettings {
                    max_tokens: ChatSettings::default().max_tokens,
                    ..saved
                },
                saved => saved,
            });
        }
        Ok(None) => {}
        Err(error) => log::warn!("settings: {error}"),
    }
}

/// Reads the model aliases; an empty list keeps the web Studio's own three,
/// so the composer has something to offer.
pub async fn load_models() {
    let list = match api::client::models().await {
        Ok(list) if !list.is_empty() => {
            let chat_only: Vec<ModelAliasInfo> = list
                .iter()
                .filter(|model| model.is_chat_model())
                .cloned()
                .collect();
            if chat_only.is_empty() {
                list
            } else {
                chat_only
            }
        }
        Ok(_) => {
            log::warn!("models: the server names none; the Studio's own are offered");
            fallback_models()
        }
        Err(error) => {
            log::warn!("models: {error}");
            return;
        }
    };
    if let Some(first_id) = list.first().map(|model| model.id.clone()) {
        let valid_ids: std::collections::HashSet<&str> =
            list.iter().map(|model| model.id.as_str()).collect();
        chat().update(|chat| {
            for conversation in &mut chat.conversations {
                if conversation.messages.is_empty()
                    && !valid_ids.contains(conversation.model.as_str())
                {
                    conversation.model.clone_from(&first_id);
                }
            }
        });
    }
    models().set(list);
}

/// The model aliases the web Studio starts with.
fn fallback_models() -> Vec<ModelAliasInfo> {
    stream::FALLBACK_MODELS
        .iter()
        .map(|(id, description)| ModelAliasInfo {
            id: (*id).to_owned(),
            owned_by: Some("qwen4".to_owned()),
            description: Some((*description).to_owned()),
            tensa: None,
        })
        .collect()
}

/// Reads the model aliases every 10 s, as the web Studio's server-info
/// refresh does, so a model the server adds appears without a reload.
fn watch_models() -> Spawned<()> {
    spawn(async move {
        loop {
            timer(Duration::from_secs(10)).await;
            load_models().await;
        }
    })
}

/// Changes the settings with `change` and saves them (the key aside) a
/// moment later, so typing does not send a request per keystroke.
pub fn update_settings(change: impl FnOnce(&mut ChatSettings) + 'static) {
    settings().update(|settings| change(settings));
    // Saved to the server once the edits settle for 300 ms — the last of a
    // run of changes saves, as the web's timer does.
    let ticket = SETTINGS_EDITS.with(|edits| {
        let next = edits.get().wrapping_add(1);
        edits.set(next);
        next
    });
    drop(set_timeout(Duration::from_millis(300), move || {
        if SETTINGS_EDITS.with(|edits| edits.get() != ticket) {
            return;
        }
        spawn(async move {
            let to_save = settings().with(Clone::clone);
            if let Err(error) = api::client::save_settings(&to_save).await {
                raise_notice(format!("Could not save the settings: {error}"));
            }
        });
    }));
}

thread_local! {
    // The latest of the settings edits, so only the last one is saved.
    static SETTINGS_EDITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A message the UI shows until the next one, as the web Studio's banners.
#[must_use]
pub fn notice() -> Signal<Option<String>> {
    global()
}

fn raise_notice(message: String) {
    log::warn!("{message}");
    global::<Option<String>>().set(Some(message));
}

// --- The runtime -------------------------------------------------------------

/// How the runtime event stream is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamState {
    /// Nothing heard yet.
    #[default]
    Connecting,
    /// Receiving events.
    Live,
    /// The stream ended; waiting to open it again.
    Reconnecting,
    /// The server could not be reached.
    Failed,
}

impl StreamState {
    /// The word the header shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            StreamState::Connecting => "connecting",
            StreamState::Live => "live",
            StreamState::Reconnecting => "reconnecting",
            StreamState::Failed => "offline",
        }
    }
}

/// Where a model's startup notice stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticePhase {
    /// Being loaded into GPU memory.
    Loading,
    /// Loaded and ready.
    Ready,
    /// The load failed.
    Failed,
}

/// A model's startup notice, as the web Studio floats it at the top of the
/// page: the model being loaded with the time it has taken so far, then
/// ready or failed with how long it took.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelNotice {
    /// The model's id.
    pub model_id: String,
    /// Where it stands.
    pub phase: NoticePhase,
    /// Whether this is the model's first load (it takes longer).
    pub first_load: bool,
    /// When the load began, in unix milliseconds.
    pub started_at_ms: u64,
    /// How long it took, once done or failed.
    pub elapsed_ms: Option<u64>,
    /// Why it failed.
    pub error: Option<String>,
}

/// The tick the notices count their loading time by.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct NoticeTick(u64);

/// The runtime, as `/v1/runtime/*` reports it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RuntimeState {
    /// The device and its memory, once known.
    pub status: Option<api::dto::RuntimeStatus>,
    /// The registered models.
    pub models: Vec<ModelSnapshot>,
    /// The event stream.
    pub stream: StreamState,
    /// The last error heard, if any.
    pub last_error: Option<String>,
    /// The model whose load, pin or unload is in flight (`__all__` for every
    /// one), while its request goes.
    pub busy_id: Option<String>,
    /// When each ready model became so, in unix milliseconds: its pill
    /// glows for a moment after.
    pub ready_at_ms: HashMap<String, u64>,
    /// What each model's TTL field holds, by id, as typed.
    pub ttl_input: HashMap<String, String>,
    /// The model startup notices floating over the page, oldest first.
    pub notices: Vec<ModelNotice>,
}

/// The busy mark of a request for every model.
pub const ALL_MODELS: &str = "__all__";

/// Whether the page is busy with the model `id` (`ALL_MODELS` for every
/// one): its load, pin or unload is in flight, or it is loading or
/// unloading, as the web Studio's `isBusy`.
#[must_use]
pub fn runtime_busy(id: &str) -> bool {
    runtime().with(|state| {
        matches!(state.busy_id.as_deref(), Some(busy) if busy == id || busy == ALL_MODELS)
            || state.models.iter().any(|model| {
                model.descriptor.id == id
                    && matches!(model.state, ModelState::Loading | ModelState::Unloading)
            })
    })
}

/// Whether any model's load, pin or unload is in flight.
#[must_use]
pub fn any_model_busy() -> bool {
    runtime().with(|state| state.busy_id.is_some())
}

/// The runtime state.
#[must_use]
pub fn runtime() -> Signal<RuntimeState> {
    global()
}

/// The jobs the server is running or ran, newest first.
#[must_use]
pub fn jobs() -> Signal<Vec<JobRecord>> {
    global()
}

/// How many jobs are still running, loading their model or waiting for a
/// worker: the header's pill and the rail's dot.
#[must_use]
pub fn active_job_count(list: &[JobRecord]) -> usize {
    list.iter().filter(|job| !job.state.is_terminal()).count()
}

/// How many jobs have a worker and a model, as the Runtime page's figure
/// counts them: running or loading their model, not queued.
#[must_use]
pub fn working_job_count(list: &[JobRecord]) -> usize {
    list.iter()
        .filter(|job| matches!(job.state, JobState::Running | JobState::LoadingModel))
        .count()
}

/// The TTL a model's field sends for `text`: any finite number of seconds
/// from zero up, cut to whole seconds; nothing for anything else, so the
/// server's default stands.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a finite, non-negative count of seconds, cut to whole ones
pub fn parse_keep_alive(text: &str) -> Option<u64> {
    let seconds = js_number(text.trim())?;
    (seconds.is_finite() && seconds >= 0.0).then_some(seconds.floor() as u64)
}

/// `text` as a count of seconds, read as the web Studio's `Number` reads
/// it: a number, or a whole one still being typed (`5.`).
fn js_number(text: &str) -> Option<f64> {
    if let Ok(seconds) = text.parse::<f64>() {
        return Some(seconds);
    }
    let whole = text.strip_suffix('.')?;
    if !whole.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    whole.parse().ok()
}

/// The server itself and what it keeps.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ServerInfo {
    /// `/health`, once answered.
    pub health: Option<Health>,
    /// How many saved states the server keeps, once read.
    pub state_count: Option<usize>,
    /// The saved states themselves, once read.
    pub states: Vec<StateHandle>,
}

impl ServerInfo {
    /// The saved states, newest first.
    #[must_use]
    pub fn saved_states(&self) -> &[StateHandle] {
        &self.states
    }
}

/// The server info.
#[must_use]
pub fn info() -> Signal<ServerInfo> {
    global()
}

/// The models that are resident or becoming so, in the models' order.
#[must_use]
pub fn resident_models(state: &RuntimeState) -> Vec<&ModelSnapshot> {
    state
        .models
        .iter()
        .filter(|model| {
            matches!(
                model.state,
                ModelState::Loading | ModelState::Ready | ModelState::Unloading
            )
        })
        .collect()
}

/// Applies the `snapshot` event (or a fresh read of the two endpoints).
pub fn apply_snapshot(snapshot: RuntimeSnapshot) {
    runtime().update(|state| {
        if let Some(status) = snapshot.status {
            state.status = Some(status);
        }
        if let Some(models) = snapshot.models {
            let now = api::dto::unix_millis();
            for model in &models {
                if model.state == ModelState::Loading
                    && !state
                        .notices
                        .iter()
                        .any(|notice| notice.model_id == model.descriptor.id)
                {
                    state.notices.push(ModelNotice {
                        model_id: model.descriptor.id.clone(),
                        phase: NoticePhase::Loading,
                        first_load: model.load_count.unwrap_or(0) == 0,
                        started_at_ms: model.loading_started_at_unix_ms.unwrap_or(now),
                        elapsed_ms: None,
                        error: None,
                    });
                }
            }
            state.models = models;
            // A model the server no longer shows as ready stopped glowing.
            state.ready_at_ms.retain(|id, _| {
                state
                    .models
                    .iter()
                    .any(|model| model.descriptor.id == *id && model.state == ModelState::Ready)
            });
        }
    });
}

/// Applies one `runtime` event to the models and the device's memory.
pub fn apply_runtime_event(payload: &RuntimeEventPayload) {
    runtime().update(|state| match payload {
        RuntimeEventPayload::ModelLoading {
            model_id,
            first_load,
            started_at_unix_ms,
            ..
        } => {
            notice_loading(state, model_id, *first_load, *started_at_unix_ms);
            state.ready_at_ms.remove(model_id);
            edit_model(state, model_id, |model| {
                model.state = ModelState::Loading;
                model.loading_started_at_unix_ms = *started_at_unix_ms;
            });
        }
        RuntimeEventPayload::ModelLoaded {
            model_id,
            allocated_bytes,
            device_allocated_bytes,
            first_load,
            elapsed_ms,
        } => {
            let now = api::dto::unix_millis();
            let elapsed = elapsed_ms.unwrap_or_else(|| {
                state
                    .notices
                    .iter()
                    .find(|notice| notice.model_id == *model_id)
                    .map_or(0, |notice| now.saturating_sub(notice.started_at_ms))
            });
            notice_done(
                state,
                model_id,
                NoticePhase::Ready,
                *first_load,
                elapsed,
                None,
            );
            schedule_notice_dismiss(model_id, 4500);
            state.ready_at_ms.insert(model_id.clone(), now);
            edit_model(state, model_id, |model| {
                model.state = ModelState::Ready;
                model.allocated_bytes = *allocated_bytes;
                model.loading_started_at_unix_ms = None;
                model.load_count = Some(model.load_count.unwrap_or(0) + 1);
            });
            set_device_allocated(state, *device_allocated_bytes);
        }
        RuntimeEventPayload::ModelUnloaded {
            model_id,
            device_allocated_bytes,
            ..
        } => {
            state.notices.retain(|notice| {
                !(notice.model_id == *model_id && notice.phase == NoticePhase::Loading)
            });
            // The pin stays as it was: the web Studio keeps it, and the
            // server says when a pin goes.
            state.ready_at_ms.remove(model_id);
            edit_model(state, model_id, |model| {
                model.state = ModelState::Unloaded;
                model.allocated_bytes = 0;
                model.loading_started_at_unix_ms = None;
            });
            set_device_allocated(state, *device_allocated_bytes);
        }
        RuntimeEventPayload::ModelLoadFailed {
            model_id,
            reason,
            first_load,
            elapsed_ms,
        } => {
            let now = api::dto::unix_millis();
            let elapsed = elapsed_ms.unwrap_or_else(|| {
                state
                    .notices
                    .iter()
                    .find(|notice| notice.model_id == *model_id)
                    .map_or(0, |notice| now.saturating_sub(notice.started_at_ms))
            });
            notice_done(
                state,
                model_id,
                NoticePhase::Failed,
                *first_load,
                elapsed,
                Some(reason.clone()),
            );
            schedule_notice_dismiss(model_id, 10_000);
            state.ready_at_ms.remove(model_id);
            edit_model(state, model_id, |model| {
                model.state = ModelState::Unloaded;
                model.loading_started_at_unix_ms = None;
            });
            state.last_error = Some(format!("{model_id}: {reason}"));
        }
    });
}

/// Starts (or restarts) a model's loading notice.
fn notice_loading(
    state: &mut RuntimeState,
    model_id: &str,
    first_load: Option<bool>,
    started_at_unix_ms: Option<u64>,
) {
    let started_at_ms = started_at_unix_ms.unwrap_or_else(api::dto::unix_millis);
    let first_load = first_load.unwrap_or_else(|| {
        state
            .models
            .iter()
            .find(|model| model.descriptor.id == model_id)
            .is_none_or(|model| model.load_count.unwrap_or(0) == 0)
    });
    let notice = ModelNotice {
        model_id: model_id.to_owned(),
        phase: NoticePhase::Loading,
        first_load,
        started_at_ms,
        elapsed_ms: None,
        error: None,
    };
    if let Some(existing) = state
        .notices
        .iter_mut()
        .find(|notice| notice.model_id == model_id)
    {
        *existing = notice;
    } else {
        state.notices.push(notice);
    }
}

/// Turns a model's loading notice into its outcome (ready or failed), or
/// adds one when the load began before this page watched.
fn notice_done(
    state: &mut RuntimeState,
    model_id: &str,
    phase: NoticePhase,
    first_load: Option<bool>,
    elapsed_ms: u64,
    error: Option<String>,
) {
    if let Some(notice) = state
        .notices
        .iter_mut()
        .find(|notice| notice.model_id == model_id)
    {
        notice.phase = phase;
        notice.elapsed_ms = Some(elapsed_ms);
        notice.error = error;
        return;
    }
    let now = api::dto::unix_millis();
    state.notices.push(ModelNotice {
        model_id: model_id.to_owned(),
        phase,
        first_load: first_load.unwrap_or(false),
        started_at_ms: now.saturating_sub(elapsed_ms),
        elapsed_ms: Some(elapsed_ms),
        error,
    });
}

/// Takes a model's notice away after `delay_ms`, unless it is loading again.
fn schedule_notice_dismiss(model_id: &str, delay_ms: u64) {
    let model_id = model_id.to_owned();
    drop(set_timeout(Duration::from_millis(delay_ms), move || {
        runtime().update(|state| {
            state.notices.retain(|notice| {
                notice.model_id != model_id || notice.phase == NoticePhase::Loading
            });
        });
    }));
}

/// Takes a model's notice away now.
pub fn dismiss_notice(model_id: &str) {
    let model_id = model_id.to_owned();
    runtime().update(move |state| {
        state.notices.retain(|notice| notice.model_id != model_id);
    });
}

/// Whether the notices' ticker has been started.
static NOTICE_TICKER: std::sync::OnceLock<()> = std::sync::OnceLock::new();

/// The tick the notices and the header's pills count by: it moves twice a
/// second while a model loads, unloads or has just become ready, so the
/// elapsed time in a notice and a pill keeps up.
#[must_use]
pub fn notice_clock() -> Memo<u64> {
    let tick: Signal<NoticeTick> = global();
    if NOTICE_TICKER.set(()).is_ok() {
        drop(set_interval(Duration::from_millis(500), move || {
            let now = api::dto::unix_millis();
            let moving = runtime().with(|state| {
                state
                    .notices
                    .iter()
                    .any(|notice| notice.phase == NoticePhase::Loading)
                    || state.models.iter().any(|model| {
                        matches!(model.state, ModelState::Loading | ModelState::Unloading)
                    })
                    || state
                        .ready_at_ms
                        .values()
                        .any(|ready_at| now.saturating_sub(*ready_at) < READY_GLOW_MS)
            });
            if moving {
                tick.set(NoticeTick(now));
            }
        }));
    }
    computed(move || tick.get().0)
}

fn edit_model(state: &mut RuntimeState, id: &str, edit: impl FnOnce(&mut ModelSnapshot)) {
    if let Some(model) = state
        .models
        .iter_mut()
        .find(|model| model.descriptor.id == id)
    {
        edit(model);
    }
}

fn set_device_allocated(state: &mut RuntimeState, bytes: u64) {
    if let Some(status) = state.status.as_mut() {
        status.device_allocated_bytes = bytes;
    }
}

/// Asks the runtime to load `model_id` (`pin`: never evicted while idle),
/// with the TTL its field holds when the user typed one. The runtime's
/// events say how it goes; the page is busy with the model until the
/// request is answered.
pub fn load_model(model_id: &str, pin: bool) {
    let keep_alive_s = runtime().with(|state| {
        state
            .ttl_input
            .get(model_id)
            .and_then(|ttl| parse_keep_alive(ttl))
    });
    let request = api::dto::LoadModelRequest {
        model_id: model_id.to_owned(),
        pin,
        keep_alive_s,
    };
    runtime().update(|state| {
        edit_model(state, model_id, |model| model.pinned = pin);
        state.last_error = None;
        state.busy_id = Some(model_id.to_owned());
    });
    spawn_app(async move {
        let outcome = api::client::load_model(&request).await;
        runtime().update(|state| {
            state.busy_id = None;
            if let Err(error) = outcome {
                state.last_error = Some(error.to_string());
            }
        });
        refresh_after_event().await;
    });
}

/// Types into a model's TTL field: how long it stays once idle, in seconds.
pub fn set_ttl(model_id: &str, value: &str) {
    let (model_id, value) = (model_id.to_owned(), value.to_owned());
    runtime().update(move |state| {
        state.ttl_input.insert(model_id, value);
    });
}

/// What a model's TTL field shows: what was typed, else the TTL the server
/// gave it (its own, else its default), else nothing.
#[must_use]
pub fn ttl_of(model_id: &str) -> String {
    runtime().with(|state| {
        state.ttl_input.get(model_id).cloned().unwrap_or_else(|| {
            state
                .models
                .iter()
                .find(|model| model.descriptor.id == model_id)
                .and_then(|model| model.keep_alive_s.or(model.descriptor.default_keep_alive_s))
                .map_or_else(String::new, |seconds| seconds.to_string())
        })
    })
}

/// Asks the runtime to unload `model_id`, or every model with `None`; the
/// page is busy with it until the request is answered.
pub fn unload_model(model_id: Option<&str>) {
    let request = api::dto::UnloadModelRequest {
        model_id: model_id.map(str::to_owned),
        all: model_id.is_none(),
    };
    runtime().update(|state| {
        state.last_error = None;
        state.busy_id = Some(model_id.unwrap_or(ALL_MODELS).to_owned());
    });
    spawn_app(async move {
        let outcome = api::client::unload_model(&request).await;
        runtime().update(|state| {
            state.busy_id = None;
            if let Err(error) = outcome {
                state.last_error = Some(error.to_string());
            }
        });
        refresh_after_event().await;
    });
}

/// Frees a saved state on the server, and reads the states again.
pub fn delete_state(state_id: &str) {
    let state_id = state_id.to_owned();
    spawn_app(async move {
        match api::client::delete_state(&state_id).await {
            Ok(()) => match api::client::states().await {
                Ok(states) => info().update(|info| {
                    info.state_count = Some(states.len());
                    info.states = states;
                }),
                Err(error) => log::debug!("states: {error}"),
            },
            Err(error) => raise_notice(format!("Could not free the state: {error}")),
        }
    });
}

/// Cancels a job.
pub fn cancel_job(job_id: &str) {
    let job_id = job_id.to_owned();
    spawn_app(async move {
        if let Err(error) = api::client::cancel_job(&job_id).await {
            raise_notice(format!("Could not cancel the job: {error}"));
        }
    });
}

/// Keeps the runtime, the jobs and the server info current for as long as
/// the root lives: the runtime's snapshot and event stream (reopened with a
/// pause that grows), the jobs every 5 s, the info every 10 s.
pub fn start_background() {
    drop(spawn(load_account()));
    drop(watch_runtime());
    drop(watch_jobs());
    drop(watch_info());
    drop(watch_models());
}

/// Asks the server the settings name for its models, users, conversations
/// and settings again (after the settings changed it).
pub fn reload_account() {
    drop(spawn(load_account()));
}

/// Reads what the server knows of this account: its models, its users, the
/// active user's conversations and settings.
async fn load_account() {
    load_models().await;
    load_users().await;
    let users = users().with(Clone::clone);
    let remembered = config().with(|config| config.user_id.clone());
    // A user remembered from a former server that no longer exists falls back to the first.
    if !users.iter().any(|user| user.id == remembered)
        && let Some(first) = users.first().cloned()
    {
        select_user(&first);
        return;
    }
    load_conversations().await;
    load_settings().await;
}

/// Reads the server's status, models, states and jobs again (the Runtime
/// page's Refresh).
pub fn refresh_runtime() {
    spawn(async move {
        refresh_snapshot().await;
        match api::client::states().await {
            Ok(states) => info().update(|info| {
                info.state_count = Some(states.len());
                info.states = states;
            }),
            Err(error) => log::debug!("states: {error}"),
        }
        match api::client::jobs().await {
            Ok(list) => jobs().set(list),
            Err(error) => log::debug!("jobs: {error}"),
        }
    });
}

fn watch_runtime() -> Spawned<()> {
    spawn(async move {
        refresh_snapshot().await;
        let source = api::event_source();
        let mut pause = Pause::default();
        loop {
            let request = StreamRequest::get(url("/v1/runtime/events"), stream_headers());
            let mut events = source.open(request);
            runtime().update(|state| {
                state.stream = StreamState::Live;
                // The stream is back: whatever it said when it went is old.
                state.last_error = None;
            });
            while let Some(item) = events.recv().await {
                match item {
                    Ok(event) => handle_runtime_event(&event),
                    Err(error) => {
                        log::warn!("runtime events: {error}");
                        runtime().update(|state| {
                            state.stream = StreamState::Reconnecting;
                            state.last_error = Some(error.to_string());
                        });
                    }
                }
            }
            runtime().update(|state| state.stream = StreamState::Reconnecting);
            timer(pause.next()).await;
        }
    })
}

async fn refresh_snapshot() {
    let result = match api::client::runtime_status().await {
        Err(error) => Err(error),
        Ok(status) => match api::client::runtime_models().await {
            Err(error) => Err(error),
            Ok(models) => Ok(RuntimeSnapshot {
                status: Some(status),
                models: Some(models),
            }),
        },
    };
    match result {
        Ok(snapshot) => apply_snapshot(snapshot),
        Err(error) => runtime().update(|state| {
            state.stream = StreamState::Failed;
            state.last_error = Some(error.to_string());
        }),
    }
}

pub(crate) fn stream_headers() -> Vec<(String, String)> {
    let mut headers = auth_headers();
    headers.push(("Accept".to_owned(), "text/event-stream".to_owned()));
    headers
}

fn handle_runtime_event(event: &SseEvent) {
    match event.event.as_deref() {
        Some("snapshot") => match serde_json::from_str::<RuntimeSnapshot>(&event.data) {
            Ok(snapshot) => apply_snapshot(snapshot),
            Err(error) => log::warn!("runtime snapshot: {error}"),
        },
        Some("runtime") => match serde_json::from_str::<RuntimeEventPayload>(&event.data) {
            Ok(payload) => {
                apply_runtime_event(&payload);
                // The event says what became of one model; the figures the
                // server counts and the jobs are read again, as the web
                // Studio's `refresh` does after each event.
                drop(spawn(refresh_after_event()));
            }
            Err(error) => log::warn!("runtime event: {error}"),
        },
        other => log::debug!("ignored runtime event {other:?}"),
    }
}

/// Reads again what a runtime event does not carry: the counts the status
/// keeps (`loadedModels`, `trackedModelBytes`) and the jobs. The models and
/// the device's allocation stay as the events put them, which are ahead of
/// what the server answers to a read at that moment.
async fn refresh_after_event() {
    if let Ok(status) = api::client::runtime_status().await {
        runtime().update(|state| {
            if let Some(known) = state.status.as_mut() {
                known.loaded_models = status.loaded_models;
                known.tracked_model_bytes = status.tracked_model_bytes;
                known.registered_models = status.registered_models;
            }
        });
    }
    if let Ok(list) = api::client::jobs().await {
        jobs().set(list);
    }
}

fn watch_jobs() -> Spawned<()> {
    spawn(async move {
        loop {
            match api::client::jobs().await {
                Ok(list) => jobs().set(list),
                Err(error) => log::debug!("jobs: {error}"),
            }
            timer(Duration::from_secs(5)).await;
        }
    })
}

fn watch_info() -> Spawned<()> {
    spawn(async move {
        loop {
            let health = api::client::health().await.ok();
            let states = api::client::states().await.ok();
            info().update(|info| {
                if health.is_some() {
                    info.health = health;
                }
                if let Some(states) = states {
                    info.state_count = Some(states.len());
                    info.states = states;
                }
            });
            timer(Duration::from_secs(10)).await;
        }
    })
}

/// How long to wait before opening the stream again: 1 s, 2 s, 5 s, then
/// 30 s.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pause {
    delay: Duration,
}

impl Default for Pause {
    fn default() -> Self {
        Self {
            delay: Duration::from_secs(1),
        }
    }
}

impl Pause {
    pub(crate) fn next(&mut self) -> Duration {
        let delay = self.delay;
        self.delay = match delay.as_secs() {
            1 => Duration::from_secs(2),
            2 => Duration::from_secs(5),
            _ => Duration::from_secs(30),
        };
        delay
    }
}

// --- Conversations -----------------------------------------------------------

/// The conversations and what is streaming in them.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatState {
    /// The user's conversations, newest first.
    pub conversations: Vec<Conversation>,
    /// The one shown.
    pub active: Option<String>,
    /// What is typed in each conversation's composer, by conversation id
    /// (the web Studio's `draftsByConv`); a draft stays with its own.
    pub drafts: Vec<(String, String)>,
    /// The conversations a reply streams into.
    pub streaming: Vec<String>,
    /// The conversations a reply finished in while they were not the one
    /// shown, marked with the web Studio's green dot until opened.
    pub unread_done: Vec<String>,
    /// Whether the server keeps conversations (so they are saved to it).
    pub persistent: bool,
    /// The last error of a load, if any.
    pub error: Option<String>,
}

impl Default for ChatState {
    fn default() -> Self {
        Self {
            conversations: Vec::new(),
            active: None,
            drafts: Vec::new(),
            streaming: Vec::new(),
            unread_done: Vec::new(),
            persistent: true,
            error: None,
        }
    }
}

/// The conversations.
#[must_use]
pub fn chat() -> Signal<ChatState> {
    global()
}

/// What is typed in conversation `id`'s composer.
#[must_use]
pub fn draft_of(id: &str) -> String {
    chat().with(|chat| {
        chat.drafts
            .iter()
            .find(|(owner, _)| owner == id)
            .map_or_else(String::new, |(_, draft)| draft.clone())
    })
}

/// Sets what is typed in conversation `id`'s composer; an empty draft is
/// kept nowhere.
pub fn set_draft(id: &str, text: &str) {
    chat().update(|chat| {
        chat.drafts.retain(|(owner, _)| owner != id);
        if !text.is_empty() {
            chat.drafts.push((id.to_owned(), text.to_owned()));
        }
    });
}

/// The counter the composer focuses on: bumped when something wants the
/// prompt box to take the keyboard.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ComposerFocus(pub u64);

/// Asks the composer to take the keyboard.
pub fn focus_composer() {
    global::<ComposerFocus>().update(|focus| focus.0 = focus.0.wrapping_add(1));
}

/// The composer's focus counter.
#[must_use]
pub fn composer_focus() -> Signal<ComposerFocus> {
    global()
}

/// The conversation shown.
#[must_use]
pub fn active_conversation(state: &ChatState) -> Option<&Conversation> {
    state
        .active
        .as_deref()
        .and_then(|id| state.conversations.iter().find(|c| c.id == id))
}

/// Counts the loads of a user's data, so a late answer for a user who was
/// left meanwhile is dropped.
#[derive(Debug, Default)]
struct UserLoads(Rc<Cell<u64>>);

fn begin_user_load() -> u64 {
    global::<UserLoads>().with(|loads| {
        loads.0.set(loads.0.get() + 1);
        loads.0.get()
    })
}

fn is_current_user_load(ticket: u64) -> bool {
    global::<UserLoads>().with(|loads| loads.0.get() == ticket)
}

/// Reads the active user's conversations from the server and shows the first,
/// or the one shown before.
pub async fn load_conversations() {
    let ticket = begin_user_load();
    let last_shown = chat().with(|chat| chat.active.clone());
    match api::client::conversations().await {
        Ok(response) => {
            if !is_current_user_load(ticket) {
                return;
            }
            let fresh = empty_conversation();
            chat().update(|chat| {
                chat.persistent = response.persistent;
                chat.error = None;
                chat.conversations = response.conversations;
                if chat.conversations.is_empty() {
                    // An empty conversation at hand, as the web Studio starts with one.
                    chat.conversations.push(fresh);
                }
                chat.active = chat
                    .conversations
                    .iter()
                    .find(|conversation| Some(&conversation.id) == last_shown.as_ref())
                    .or_else(|| chat.conversations.first())
                    .map(|conversation| conversation.id.clone());
            });
        }
        Err(error) => {
            if !is_current_user_load(ticket) {
                return;
            }
            let fresh = empty_conversation();
            // Without the server's store, the conversations stay on this
            // device, as the web Studio's localStorage keeps them.
            let saved = load_local_conversations();
            chat().update(|chat| {
                chat.persistent = false;
                chat.error = Some(error.to_string());
                if !saved.is_empty() {
                    chat.conversations = saved;
                    chat.active = chat
                        .conversations
                        .iter()
                        .find(|conversation| Some(&conversation.id) == last_shown.as_ref())
                        .or_else(|| chat.conversations.first())
                        .map(|conversation| conversation.id.clone());
                } else if chat.conversations.is_empty() {
                    chat.active = Some(fresh.id.clone());
                    chat.conversations.push(fresh);
                }
            });
        }
    }
}

/// How many conversations stay on the device per user, as the web keeps in
/// its localStorage.
const LOCAL_KEEP: usize = 40;

/// Where the active user's conversations stay when the server keeps none.
fn local_conversations_key(user: &str) -> String {
    format!("tensa.conversations.{user}")
}

/// Keeps the active user's conversations on this device: the newest
/// `LOCAL_KEEP`, those with something said, without their pinned states (as
/// the web Studio's localStorage strips them).
fn save_local_conversations() {
    let user = config().with(|config| config.user_id.clone());
    let kept: Vec<Conversation> = chat().with(|chat| {
        chat.conversations
            .iter()
            .take(LOCAL_KEEP)
            .filter(|conversation| !conversation.messages.is_empty())
            .cloned()
            .map(|mut conversation| {
                conversation.active_state_id = None;
                conversation.state_encoded_message_count = None;
                conversation
            })
            .collect()
    });
    let Ok(json) = serde_json::to_string(&kept) else {
        return;
    };
    if let Err(error) = Storage::set_item(local_conversations_key(&user), json) {
        log::warn!("conversations on this device: {error}");
    }
}

/// The conversations kept on this device for the active user, if any.
fn load_local_conversations() -> Vec<Conversation> {
    let user = config().with(|config| config.user_id.clone());
    Storage::get_item(&local_conversations_key(&user))
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default()
}

/// The model and protocol a new conversation starts with: those of the one
/// shown, else the first alias the server serves.
fn new_conversation_defaults() -> (String, ApiMode) {
    chat().with(|chat| {
        active_conversation(chat).map_or_else(
            || {
                let model = models().with(|models| {
                    models
                        .first()
                        .map_or_else(|| "qwen4-instant".to_owned(), |model| model.id.clone())
                });
                (model, ApiMode::Anthropic)
            },
            |conversation| (conversation.model.clone(), conversation.api_mode),
        )
    })
}

/// A new, empty conversation for the active user on the default model.
#[must_use]
pub fn empty_conversation() -> Conversation {
    let user_id = config().with(|config| config.user_id.clone());
    let (model, api_mode) = new_conversation_defaults();
    Conversation::new(&user_id, &model, api_mode)
}

/// Starts a new conversation and shows it; on a conversation that is empty
/// and idle already, only the composer takes the keyboard.
pub fn new_conversation() {
    if chat().with(|chat| {
        active_conversation(chat).is_some_and(|conversation| {
            conversation.messages.is_empty()
                && !chat
                    .streaming
                    .iter()
                    .any(|streaming| streaming == &conversation.id)
        })
    }) {
        focus_composer();
        return;
    }
    let user_id = config().with(|config| config.user_id.clone());
    let (model, api_mode) = new_conversation_defaults();
    let conversation = Conversation::new(&user_id, &model, api_mode);
    let id = conversation.id.clone();
    chat().update(|chat| {
        chat.conversations.insert(0, conversation);
        chat.active = Some(id);
    });
}

/// Shows a conversation.
pub fn select_conversation(id: &str) {
    chat().update(|chat| {
        chat.active = Some(id.to_owned());
        chat.unread_done.retain(|unread| unread != id);
    });
}

/// Renames a conversation.
pub fn rename_conversation(id: &str, title: &str) {
    let title = title.trim();
    if title.is_empty() {
        return;
    }
    chat().update(|chat| {
        edit_conversation(chat, id, |conversation| {
            conversation.title = title.chars().take(64).collect();
            conversation.updated_at = api::dto::unix_millis().cast_signed();
        });
    });
    save_conversation(id);
}

/// Drops the conversation's pinned GPU state: the next turn sends the full
/// history instead (the web Studio's State pinned ×).
pub fn unpin_state(id: &str) {
    chat().update(|chat| {
        edit_conversation(chat, id, |conversation| {
            conversation.active_state_id = None;
            conversation.state_encoded_message_count = None;
            conversation.updated_at = api::dto::unix_millis().cast_signed();
        });
    });
    save_conversation(id);
}

/// Deletes a conversation (its reply stopped first), on the server too.
pub fn delete_conversation(id: &str) {
    stop(Some(id));
    let removed = chat().with(|chat| {
        chat.conversations
            .iter()
            .find(|conversation| conversation.id == id)
            .cloned()
    });
    chat().update(|chat| {
        chat.conversations
            .retain(|conversation| conversation.id != id);
        chat.drafts.retain(|(owner, _)| owner != id);
        if chat.active.as_deref() == Some(id) {
            chat.active = chat
                .conversations
                .first()
                .map(|conversation| conversation.id.clone());
        }
    });
    if !chat().with(|chat| chat.persistent) {
        save_local_conversations();
        return;
    }
    if let Some(conversation) = removed
        && !conversation.messages.is_empty()
    {
        let id = id.to_owned();
        spawn_app(async move {
            if let Err(error) = api::client::delete_conversation(&id).await {
                raise_notice(format!("Could not delete the conversation: {error}"));
            }
        });
    }
}

/// Changes the model alias or the protocol a conversation uses. Another
/// protocol cannot continue the pinned state, so the pin goes with it.
pub fn set_conversation_mode(id: &str, model: Option<String>, api_mode: Option<ApiMode>) {
    chat().update(|chat| {
        edit_conversation(chat, id, |conversation| {
            if let Some(model) = model {
                conversation.model = model;
            }
            if let Some(api_mode) = api_mode {
                if conversation.api_mode != api_mode {
                    conversation.active_state_id = None;
                    conversation.state_encoded_message_count = None;
                }
                conversation.api_mode = api_mode;
            }
        });
    });
    save_conversation(id);
}

/// Forks the conversation from the state `message_id`'s reply saved: a new
/// conversation at the top of the list, titled `Branch: …`, holding the
/// messages up to that reply, whose next reply continues the forked state.
/// Saved to the server at once. Blocked while a reply streams there.
pub fn fork_conversation(id: &str, message_id: &str) {
    let Some((source, state_id, encoded)) = chat().with(|chat| {
        if chat.streaming.iter().any(|streaming| streaming == id) {
            return None;
        }
        let conversation = chat
            .conversations
            .iter()
            .find(|conversation| conversation.id == id)?;
        let (index, message) = conversation
            .messages
            .iter()
            .enumerate()
            .find(|(_, message)| message.id == message_id)?;
        let state_id = message
            .stats
            .as_ref()
            .and_then(|stats| stats.state_id.clone())?;
        Some((conversation.clone(), state_id, index))
    }) else {
        log::debug!("fork: the reply saved no state, or a reply streams there");
        return;
    };
    let user_id = source.user_id.clone();
    spawn_app(async move {
        match api::client::fork_state(&state_id).await {
            Ok(forked) => {
                let mut branch = source.clone();
                branch.id = api::dto::make_id("conv");
                branch.user_id = user_id;
                let title: String = source.title.chars().take(30).collect();
                branch.title = format!("Branch: {title}");
                branch.messages.truncate(encoded + 1);
                branch.active_state_id = Some(forked);
                branch.state_encoded_message_count = Some(encoded + 1);
                branch.updated_at = api::dto::unix_millis().cast_signed();
                let new_id = branch.id.clone();
                chat().update(|chat| {
                    chat.conversations.insert(0, branch);
                    chat.active = Some(new_id.clone());
                });
                save_conversation(&new_id);
            }
            Err(error) => raise_notice(format!("Could not fork: {error}")),
        }
    });
}

/// Sends `text` as the user's next message in the conversation shown and
/// streams the reply into it. `false` when nothing was sent: the text is
/// blank, no conversation is shown, or a reply streams there already.
#[must_use]
pub fn send(text: &str) -> bool {
    let Some(conversation_id) = chat().with(|chat| chat.active.clone()) else {
        return false;
    };
    send_in(&conversation_id, text)
}

/// What a turn asks the server for: the messages the API may take, the
/// protocol, and the options.
struct Prepared {
    history: Vec<ChatMessage>,
    mode: ApiMode,
    options: RequestOptions,
}

/// The messages and options for a turn in `conversation` whose messages
/// will be `messages` (its own, plus what is being sent). A fresh turn
/// continues the pinned state and sends only what it does not encode; a
/// prefill continuation (`continuing`) sends them all. The settings' JSON
/// Schema is checked first, as the web Studio does before any request.
fn prepare(
    conversation: &Conversation,
    messages: &[ChatMessage],
    continuing: bool,
) -> Result<Prepared, String> {
    let settings = settings().get_untracked();
    if let Some(message) = stream::invalid_schema(&settings) {
        return Err(message);
    }
    let history = stream::history_for(messages, conversation, continuing);
    let options = RequestOptions::for_history(&history, conversation, &settings, continuing);
    Ok(Prepared {
        history,
        mode: conversation.api_mode,
        options,
    })
}

/// Puts the user's message and the reply's placeholder into the
/// conversation, titled after the first message.
fn add_turn(conversation_id: &str, user: ChatMessage, reply: &ChatMessage) {
    chat().update(|chat| {
        edit_conversation(chat, conversation_id, |conversation| {
            let fresh = conversation.messages.is_empty();
            if fresh {
                conversation.title = user.content.chars().take(42).collect();
            }
            conversation.messages.push(user);
            conversation.messages.push(reply.clone());
            conversation.updated_at = api::dto::unix_millis().cast_signed();
        });
    });
}

/// Sends `text` into `conversation_id`; as [`send`]. The conversation's
/// draft goes with it.
#[must_use]
pub fn send_in(conversation_id: &str, text: &str) -> bool {
    let text = text.trim();
    if text.is_empty() {
        return false;
    }
    // What the conversation holds before the message, read without changing it.
    let prepared = chat().with(|chat| {
        if chat.streaming.iter().any(|id| id == conversation_id) {
            return None;
        }
        let conversation = chat
            .conversations
            .iter()
            .find(|conversation| conversation.id == conversation_id)?;
        let user = ChatMessage::new(api::dto::make_id("msg"), Role::User, text);
        let reply = ChatMessage::new(api::dto::make_id("msg"), Role::Assistant, "");
        let mut messages = conversation.messages.clone();
        messages.push(user.clone());
        Some((conversation.clone(), messages, user, reply))
    });
    let Some((conversation, messages, user, reply)) = prepared else {
        return false;
    };
    add_turn(conversation_id, user, &reply);
    set_draft(conversation_id, "");
    let prepared = match prepare(&conversation, &messages, false) {
        Ok(prepared) => prepared,
        Err(message) => {
            fail(conversation_id, &reply.id, message);
            return true;
        }
    };
    start_reply(conversation_id, &reply.id, &prepared, 0)
}

/// Asks again for the conversation's last turn: the trailing reply (and the
/// state it was built on) goes and the messages that remain are sent, so a
/// conversation whose last message is the user's gets its answer too.
/// `false` when there is nothing to ask or a reply streams already.
#[must_use]
pub fn retry_last(conversation_id: &str) -> bool {
    let prepared = chat().with(|chat| {
        if chat.streaming.iter().any(|id| id == conversation_id) {
            return None;
        }
        let conversation = chat
            .conversations
            .iter()
            .find(|conversation| conversation.id == conversation_id)?;
        let mut messages = conversation.messages.clone();
        if messages
            .last()
            .is_some_and(|message| message.role == Role::Assistant)
        {
            messages.pop();
        }
        if messages.is_empty() {
            return None;
        }
        let mut conversation = conversation.clone();
        conversation.active_state_id = None;
        conversation.state_encoded_message_count = None;
        let reply = ChatMessage::new(api::dto::make_id("msg"), Role::Assistant, "");
        Some((conversation, messages, reply))
    });
    let Some((conversation, messages, reply)) = prepared else {
        return false;
    };
    chat().update(|chat| {
        edit_conversation(chat, conversation_id, |current| {
            current.messages.truncate(messages.len());
            current.messages.push(reply.clone());
            current.active_state_id = None;
            current.state_encoded_message_count = None;
            current.updated_at = api::dto::unix_millis().cast_signed();
        });
    });
    let prepared = match prepare(&conversation, &messages, false) {
        Ok(prepared) => prepared,
        Err(message) => {
            fail(conversation_id, &reply.id, message);
            return true;
        }
    };
    start_reply(conversation_id, &reply.id, &prepared, 0)
}

/// Asks for the rest of the last reply when it ran out of tokens: the reply
/// so far goes back as a prefill and what comes next is added to it (the
/// web Studio's Continue generating).
#[must_use]
pub fn continue_last(conversation_id: &str) -> bool {
    let prepared = chat().with(|chat| {
        if chat.streaming.iter().any(|id| id == conversation_id) {
            return None;
        }
        let conversation = chat
            .conversations
            .iter()
            .find(|conversation| conversation.id == conversation_id)?;
        let last = conversation.messages.last()?;
        if last.role != Role::Assistant
            || !last
                .stats
                .as_ref()
                .and_then(|stats| stats.finish_reason.as_deref())
                .is_some_and(|reason| is_truncated(Some(reason)))
        {
            return None;
        }
        let carried = last
            .stats
            .as_ref()
            .map_or(0, |stats| stats.completion_tokens);
        Some((last.id.clone(), conversation.clone(), carried))
    });
    let Some((reply_id, conversation, carried)) = prepared else {
        return false;
    };
    // The history with the partial reply goes again, as a prefill
    // continuation; what it measured so far is carried into the stats.
    let Ok(prepared) = prepare(&conversation, &conversation.messages, true) else {
        return false;
    };
    start_reply(conversation_id, &reply_id, &prepared, carried)
}

/// A line a reply's preview page wrote to its console.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleLine {
    /// `log`, `info`, `warn` or `error`.
    pub level: String,
    /// What it wrote.
    pub text: String,
}

/// The preview pages' consoles, by the id of the reply they belong to.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConsoleLogs(pub Vec<(String, Vec<ConsoleLine>)>);

/// How many lines one reply's console keeps, as the web's.
const CONSOLE_KEEP: usize = 100;

/// What the reply `id`'s preview page wrote to its console.
#[must_use]
pub fn console_lines(id: &str) -> Vec<ConsoleLine> {
    global::<ConsoleLogs>().with(|logs| {
        logs.0
            .iter()
            .find(|(owner, _)| owner == id)
            .map_or_else(Vec::new, |(_, lines)| lines.clone())
    })
}

/// Takes one message the reply `id`'s preview page posted (its console as
/// the bridge writes it: `{"level":"log","text":"…"}`).
pub fn console_line(id: &str, data: &str) {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
        return;
    };
    let line = ConsoleLine {
        level: value
            .get("level")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("log")
            .to_owned(),
        text: cut_text(
            value
                .get("text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default(),
            CONSOLE_TEXT_MAX,
        ),
    };
    global::<ConsoleLogs>().update(|logs| {
        if let Some((_, lines)) = logs.0.iter_mut().find(|(owner, _)| owner == id) {
            lines.push(line);
            if lines.len() > CONSOLE_KEEP {
                let excess = lines.len() - CONSOLE_KEEP;
                lines.drain(..excess);
            }
        } else {
            logs.0.push((id.to_owned(), vec![line]));
        }
    });
}

/// How much of one console line is kept, in bytes: a page may log a string
/// of any length, and the panel keeps a hundred lines of it.
const CONSOLE_TEXT_MAX: usize = 4096;

/// `text` cut to `max` bytes at a character's edge, an ellipsis marking the
/// cut.
fn cut_text(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut edge = max;
    while !text.is_char_boundary(edge) {
        edge -= 1;
    }
    let mut kept = text[..edge].to_owned();
    kept.push('…');
    kept
}

/// Empties the reply `id`'s console.
pub fn clear_console(id: &str) {
    global::<ConsoleLogs>().update(|logs| {
        logs.0.retain(|(owner, _)| owner != id);
    });
}

/// Where a reply's JavaScript runs: in the page's Worker (the web Studio's
/// Browser), or in the server's sandbox as Node (its Node Sandbox).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CodeRuntime {
    /// The hidden web view's Worker, as the web's browser sandbox does.
    #[default]
    Browser,
    /// The server's sandbox (`POST /v1/sandbox/run`), as the web's Node
    /// Sandbox does.
    Server,
}

impl CodeRuntime {
    /// Every runtime, in the order the choice shows them.
    pub const ALL: [CodeRuntime; 2] = [CodeRuntime::Browser, CodeRuntime::Server];

    /// The word the choice shows.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            CodeRuntime::Browser => "Browser",
            CodeRuntime::Server => "Node Sandbox",
        }
    }
}

/// The runtime chosen for the reply's JavaScript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CodeRuntimeChoice(pub CodeRuntime);

/// The runtime chosen for the reply's JavaScript (the web's Execution
/// runtime).
#[must_use]
pub fn code_runtime() -> Signal<CodeRuntimeChoice> {
    global()
}

/// Chooses the runtime the reply's JavaScript runs in.
pub fn set_code_runtime(runtime: CodeRuntime) {
    code_runtime().set(CodeRuntimeChoice(runtime));
}

/// How a code block's run stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CodeRunState {
    /// Nothing to show under the block: not run yet, or its output was
    /// cleared or stopped.
    #[default]
    Idle,
    /// Going.
    Running,
    /// Ended, with what it wrote or why it could not.
    Done,
}

/// A code block's last run, as the web Studio shows it under the block.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the web's run result: each flag is one of its fields"
)]
pub struct CodeRun {
    /// How it stands.
    pub state: CodeRunState,
    /// Which run of the block it is: the late answer of a run that was
    /// stopped (the web's aborted request) is of an older run, and drops.
    pub ticket: u64,
    /// Whether it goes (or went) in the page's worker rather than the
    /// server's sandbox; a stopped worker's result still lands, as the
    /// web's does.
    pub in_browser: bool,
    /// The block's language, as it named itself.
    pub language: String,
    /// The block.
    pub code: String,
    /// What ran it.
    pub runtime: String,
    /// Whether it ran inside the OS sandbox.
    pub sandboxed: bool,
    /// How it ended, when it ended itself.
    pub exit_code: Option<i32>,
    /// Whether the sandbox stopped it.
    pub timed_out: bool,
    /// How long it took.
    pub duration_ms: u64,
    /// What it wrote out.
    pub stdout: String,
    /// What it wrote to its error stream.
    pub stderr: String,
    /// Whether an output stream was cut at the capture cap.
    pub truncated: bool,
    /// Why it could not, when it could not.
    pub error: Option<String>,
}

/// The code blocks' last runs, by the id the reply gave each block
/// (`message_id:occurrence`), as the web Studio keeps one per block.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CodeRuns(pub HashMap<String, CodeRun>);

/// The code blocks' last runs, by block id.
#[must_use]
pub fn code_runs() -> Signal<CodeRuns> {
    global()
}

/// The block `block_id`'s last run, when it has one to show.
#[must_use]
pub fn code_run(block_id: &str) -> Option<CodeRun> {
    code_runs().with(|CodeRuns(runs)| {
        runs.get(block_id)
            .filter(|run| run.state != CodeRunState::Idle)
            .cloned()
    })
}

/// The block `block_id`'s entry written by `give`, when its run `ticket`
/// is still the one to answer.
fn land(block_id: &str, ticket: u64, give: impl FnOnce(&mut CodeRun)) -> bool {
    let landed = Cell::new(false);
    code_runs().update(|CodeRuns(runs)| {
        if let Some(run) = runs.get_mut(block_id)
            && run.ticket == ticket
        {
            give(run);
            landed.set(true);
        }
    });
    landed.get()
}

/// Starts the block `block_id`'s run `ticket`: going, nothing written yet.
fn start_run(block_id: &str, ticket: u64, in_browser: bool, language: &str, code: &str) {
    code_runs().update(|CodeRuns(runs)| {
        runs.insert(
            block_id.to_owned(),
            CodeRun {
                state: CodeRunState::Running,
                ticket,
                in_browser,
                language: language.trim().to_owned(),
                code: code.to_owned(),
                ..CodeRun::default()
            },
        );
    });
}

/// The next run's number of the block `block_id`.
fn next_ticket(block_id: &str) -> u64 {
    code_runs().with(|CodeRuns(runs)| {
        runs.get(block_id)
            .map_or(0, |run| run.ticket.wrapping_add(1))
    })
}

/// Ends the block's run `ticket` with why it could not happen.
fn fail_run(block_id: &str, ticket: u64, error: String) {
    land(block_id, ticket, |run| {
        run.state = CodeRunState::Done;
        run.error = Some(error);
    });
}

/// Stops the block `block_id`'s run, as the web Studio's Stop does: a
/// server run's answer is dropped when it arrives (its request aborted
/// there), while the page's worker cannot be stopped and its result lands.
pub fn stop_code_run(block_id: &str) {
    code_runs().update(|CodeRuns(runs)| {
        if let Some(run) = runs.get_mut(block_id)
            && run.state == CodeRunState::Running
        {
            run.state = CodeRunState::Idle;
            if !run.in_browser {
                run.ticket = run.ticket.wrapping_add(1);
            }
        }
    });
    // The server run's request is dropped with its task, as the web's abort
    // drops the fetch.
    if let Some(task) = code_tasks().with(|tasks| tasks.0.borrow_mut().remove(block_id)) {
        task.cancel();
    }
}

/// Clears the block `block_id`'s last run (or why it could not happen), as
/// the web Studio's Clear output does.
pub fn clear_code_run(block_id: &str) {
    code_runs().update(|CodeRuns(runs)| {
        if let Some(run) = runs.get_mut(block_id) {
            run.state = CodeRunState::Idle;
            run.error = None;
        }
    });
}

/// Runs the reply's code block `block_id` (the id the reply gave it) in the
/// sandbox, as the web Studio's Run does; the result shows under the block.
pub fn run_code(block_id: &str, block: &nsh_base::text_view::CodeBlock) {
    let language = block.language.clone().unwrap_or_default();
    let ticket = next_ticket(block_id);
    if api::sandbox::runs_in_browser(&language) {
        // The web's Execution runtime: JavaScript's browser choice (the
        // page's Worker) or Node in the server's sandbox.
        if api::sandbox::chooses_runtime(&language)
            && code_runtime().with(|choice| choice.0) == CodeRuntime::Server
        {
            run_on_server(block_id, ticket, &language, &block.code);
        } else {
            run_in_browser(block_id, ticket, &language, &block.code);
        }
        return;
    }
    if !api::sandbox::runs(&language) {
        start_run(block_id, ticket, false, &language, &block.code);
        fail_run(
            block_id,
            ticket,
            format!(
                "{language} does not run here: Python, Bash, Rust, Node, JavaScript and \
                 TypeScript do."
            ),
        );
        return;
    }
    run_on_server(block_id, ticket, &language, &block.code);
}

/// Runs the block in the server's sandbox; stopped, its answer is dropped.
fn run_on_server(block_id: &str, ticket: u64, language: &str, code: &str) {
    let (block_id, language, code) = (
        block_id.to_owned(),
        language.trim().to_owned(),
        code.to_owned(),
    );
    start_run(&block_id, ticket, false, &language, &code);
    let owner = block_id.clone();
    let task = spawn_app_task(async move {
        match api::sandbox::run(&language, &code).await {
            Ok(run) => {
                land(&block_id, ticket, |entry| {
                    entry.state = CodeRunState::Done;
                    entry.runtime = run.runtime;
                    entry.sandboxed = run.sandboxed;
                    entry.exit_code = run.exit_code;
                    entry.timed_out = run.timed_out;
                    entry.duration_ms = run.duration_ms;
                    entry.stdout = run.stdout;
                    entry.stderr = run.stderr;
                    entry.truncated = run.truncated;
                });
            }
            Err(error) => fail_run(&block_id, ticket, error.to_string()),
        }
        code_tasks().with(|tasks| tasks.0.borrow_mut().remove(&block_id));
    });
    code_tasks().with(|tasks| tasks.0.borrow_mut().insert(owner, task));
}

/// The hidden web view whose page runs JavaScript and TypeScript, as the
/// web Studio's browser worker does; attached by the shell once.
#[derive(Debug, Clone, PartialEq, Default)]
struct JsSandboxView(Rc<RefCell<Option<ElementRef>>>);

/// Whether the sandbox page loaded.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct JsSandboxReady(pub bool);

/// Whether the sandbox page loaded (the shell says so on `on_load`).
#[must_use]
pub fn js_sandbox_ready() -> Signal<JsSandboxReady> {
    global()
}

/// Binds the shell's hidden web view as the page that runs scripts.
pub fn attach_js_sandbox(view: ElementRef) {
    global::<JsSandboxView>().with(|cell| *cell.0.borrow_mut() = Some(view));
}

/// Runs a block in the sandbox page's worker, as the web's browser sandbox
/// does: the types stripped in-process for TypeScript, the script handed to
/// `__tensaRun`, the answer shown under the reply.
fn run_in_browser(block_id: &str, ticket: u64, language: &str, code: &str) {
    let typescript =
        api::sandbox::TYPESCRIPT_LANGUAGES.contains(&language.trim().to_ascii_lowercase().as_str());
    let runtime = if typescript {
        "JavaScriptCore (TS)"
    } else {
        "JavaScriptCore (Worker)"
    };
    start_run(block_id, ticket, true, language, code);
    let source = match browser_source(typescript, code) {
        Ok(source) => source,
        Err(errors) => {
            // The web's shape for a block that does not compile.
            land(block_id, ticket, |run| {
                run.state = CodeRunState::Done;
                runtime.clone_into(&mut run.runtime);
                run.sandboxed = true;
                run.exit_code = Some(1);
                run.stderr = format!("TypeScript compile error: {errors}");
            });
            return;
        }
    };
    let Some(view) = global::<JsSandboxView>().with(|cell| *cell.0.borrow()) else {
        fail_run(
            block_id,
            ticket,
            "JavaScript needs the web view, and this window has none.".to_owned(),
        );
        return;
    };
    let script = format!(
        "globalThis.__tensaRun({}, {})",
        serde_json::to_string(&source).unwrap_or_default(),
        api::sandbox::BROWSER_TIMEOUT_MS
    );
    let block_id = block_id.to_owned();
    spawn_app(async move {
        if !script_engine_available().await {
            fail_run(
                &block_id,
                ticket,
                "JavaScript needs the web view; it does not run here.".to_owned(),
            );
            return;
        }
        wait_for_sandbox_page().await;
        let started = std::time::Instant::now();
        // A backstop past the page's own time limit, for a page that cannot stop.
        let mut options = EvaluateOptions::default();
        options.timeout =
            std::time::Duration::from_millis(api::sandbox::BROWSER_TIMEOUT_MS + 1_000);
        let outcome = view.evaluate(script, options).await;
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        // Stopped from the reply, the worker's result still lands, as the
        // web's does; only a newer run of the block (or a stopped server
        // run) keeps its answer out.
        record_browser_run(&block_id, ticket, runtime, duration_ms, view, outcome);
    });
}

/// The script as the page runs it: a TypeScript block without its types.
fn browser_source(typescript: bool, code: &str) -> Result<String, String> {
    if typescript {
        api::sandbox::strip_typescript(code)
    } else {
        Ok(code.to_owned())
    }
}

/// Whether the web view runs scripts here; a platform that never answers
/// (a harness without a web engine) counts as one that does not.
async fn script_engine_available() -> bool {
    let asked = std::pin::Pin::new(Box::new(web_evaluate_available()));
    let given_up = std::pin::Pin::new(Box::new(timer(std::time::Duration::from_millis(500))));
    match futures_util::future::select(asked, given_up).await {
        futures_util::future::Either::Left((available, _)) => available,
        futures_util::future::Either::Right(_) => false,
    }
}

/// Gives a page still loading a moment before the first run asks it.
async fn wait_for_sandbox_page() {
    for _ in 0..60 {
        if js_sandbox_ready().with(|ready| ready.0) {
            return;
        }
        timer(std::time::Duration::from_millis(50)).await;
    }
}

/// Shows what the sandbox page answered, as the web's worker's result.
fn record_browser_run(
    block_id: &str,
    ticket: u64,
    runtime: &'static str,
    duration_ms: u64,
    view: ElementRef,
    outcome: Result<Evaluation, JsError>,
) {
    let show = |exit_code: Option<i32>, timed_out: bool, stdout: String, stderr: String| {
        land(block_id, ticket, |run| {
            run.state = CodeRunState::Done;
            runtime.clone_into(&mut run.runtime);
            run.sandboxed = true;
            run.exit_code = exit_code;
            run.timed_out = timed_out;
            run.duration_ms = duration_ms;
            run.stdout = stdout;
            run.stderr = stderr;
        });
    };
    match outcome {
        Ok(evaluation) => {
            match serde_json::from_value::<api::sandbox::BrowserRun>(evaluation.value) {
                Ok(run) => show(
                    match (run.ok, run.timed_out) {
                        (true, false) => Some(0),
                        (_, true) => None,
                        (false, false) => Some(1),
                    },
                    run.timed_out,
                    run.stdout,
                    run.stderr,
                ),
                Err(error) => fail_run(
                    block_id,
                    ticket,
                    format!("the sandbox page answered strangely: {error}"),
                ),
            }
        }
        Err(error) if error.code() == Some(codes::TIMED_OUT) => {
            // A script the page could not stop: the page goes, and the run is
            // reported as timed out, as the web's terminated worker would be.
            view.reload();
            show(
                None,
                true,
                String::new(),
                format!(
                    "Execution timed out after {} ms",
                    api::sandbox::BROWSER_TIMEOUT_MS
                ),
            );
        }
        Err(error) => fail_run(
            block_id,
            ticket,
            match error.code() {
                Some(codes::UNAVAILABLE) => {
                    "JavaScript needs the web view; it does not run here.".to_owned()
                }
                _ => error.message().to_owned(),
            },
        ),
    }
}

/// Saves markup of `language` where the user chooses, as the web Studio's
/// Download file and Download artifact do (`qwen4-artifact.<ext>`).
pub fn save_artifact_code(language: &str, code: &str) {
    let language = language.to_owned();
    let code = code.to_owned();
    spawn_app(async move {
        let dialog = nsh_core::file_dialog::SaveDialog::new()
            .file_name(format!(
                "qwen4-artifact.{}",
                api::sandbox::extension(&language)
            ))
            .title("Save the code");
        let Some(path) = pick_save_path(dialog).await.unwrap_or_else(|error| {
            log::warn!("save code: {error}");
            None
        }) else {
            return;
        };
        if let Err(error) = tokio::fs::write(path, code).await {
            log::warn!("save code: {error}");
        }
    });
}

/// Streams a reply into `conversation_id` from what [`prepare`] kept for
/// the turn; `carried` is what the reply measured before a continuation.
fn start_reply(conversation_id: &str, reply_id: &str, prepared: &Prepared, carried: u64) -> bool {
    let request = stream::build_request(
        prepared.mode,
        &url(stream::path(prepared.mode)),
        auth_headers(),
        &prepared.history,
        &prepared.options,
    );
    chat().update(|chat| chat.streaming.push(conversation_id.to_owned()));
    let handed_over = global::<Replies>().with(|replies| {
        replies.0.borrow().as_ref().is_some_and(|tx| {
            tx.send(Job {
                source: api::event_source(),
                conversation_id: conversation_id.to_owned(),
                reply_id: reply_id.to_owned(),
                mode: prepared.mode,
                carried,
                request,
            })
            .is_ok()
        })
    });
    if !handed_over {
        fail(
            conversation_id,
            reply_id,
            "No reply runner: the root did not start one.".to_owned(),
        );
        return false;
    }
    true
}

/// Stops the reply streaming into `conversation_id`, or into the one shown;
/// its connection ends with the task.
pub fn stop(conversation_id: Option<&str>) {
    let target = conversation_id
        .map(str::to_owned)
        .or_else(|| chat().with(|chat| chat.active.clone()));
    let Some(target) = target else {
        return;
    };
    let was_streaming = chat().with(|chat| chat.streaming.contains(&target));
    if !was_streaming {
        return;
    }
    if let Some(task) = chat_tasks().with(|tasks| tasks.0.borrow_mut().remove(&target)) {
        task.cancel();
    }
    chat().update(|chat| {
        chat.streaming.retain(|id| id != &target);
        // A reply that said nothing yet goes, as the web Studio's stopped
        // placeholder does; what arrived stays.
        edit_conversation(chat, &target, drop_empty_reply);
    });
    save_conversation(&target);
}

/// Saves a conversation to the server (the key aside), and the users' counts
/// with it.
fn save_conversation(id: &str) {
    let Some(conversation) = chat().with(|chat| {
        chat.conversations
            .iter()
            .find(|conversation| conversation.id == id)
            .cloned()
    }) else {
        return;
    };
    if !chat().with(|chat| chat.persistent) {
        save_local_conversations();
        return;
    }
    // Detached: a save asked by Stop outlives the Stop button, which goes
    // the moment the reply stops streaming.
    spawn_app(async move {
        if let Err(error) = api::client::save_conversation(&conversation).await {
            raise_notice(format!("Could not save the conversation: {error}"));
        } else {
            load_users().await;
        }
    });
}

fn edit_conversation(chat: &mut ChatState, id: &str, edit: impl FnOnce(&mut Conversation)) {
    if let Some(conversation) = chat
        .conversations
        .iter_mut()
        .find(|conversation| conversation.id == id)
    {
        edit(conversation);
    }
}

fn edit_message(conversation_id: &str, reply_id: &str, edit: impl FnOnce(&mut ChatMessage)) {
    chat().update(|chat| {
        edit_conversation(chat, conversation_id, |conversation| {
            if let Some(reply) = conversation
                .messages
                .iter_mut()
                .find(|message| message.id == reply_id)
            {
                edit(reply);
            }
        });
    });
}

/// Marks the reply failed; an error naming a state the server no longer has
/// drops the pin, so the next turn sends the full history.
fn fail(conversation_id: &str, reply_id: &str, message: String) {
    if message.contains("not found") {
        chat().update(|chat| {
            edit_conversation(chat, conversation_id, |conversation| {
                conversation.active_state_id = None;
                conversation.state_encoded_message_count = None;
            });
        });
    }
    edit_message(conversation_id, reply_id, |reply| {
        reply.error.replace(message);
    });
    finish(conversation_id);
}

fn finish(conversation_id: &str) {
    chat().update(|chat| {
        chat.streaming.retain(|id| id != conversation_id);
        if chat.active.as_deref() != Some(conversation_id)
            && !chat.unread_done.iter().any(|id| id == conversation_id)
        {
            chat.unread_done.push(conversation_id.to_owned());
        }
        edit_conversation(chat, conversation_id, |conversation| {
            conversation.updated_at = api::dto::unix_millis().cast_signed();
        });
    });
    chat_tasks().with(|tasks| tasks.0.borrow_mut().remove(conversation_id));
    save_conversation(conversation_id);
}

/// A reply to stream, as [`send_in`] hands it to the runner [`start_replies`]
/// started.
struct Job {
    source: SharedEventSource,
    conversation_id: String,
    reply_id: String,
    mode: ApiMode,
    /// What the reply measured before this continuation.
    carried: u64,
    request: StreamRequest,
}

/// Where [`send_in`] hands a reply to the runner, once the root started it.
#[derive(Default)]
struct Replies(Rc<RefCell<Option<mpsc::UnboundedSender<Job>>>>);

/// The task streaming each conversation's reply, to cancel it.
#[derive(Default)]
struct ChatTasks(Rc<RefCell<HashMap<String, Spawned<()>>>>);

impl fmt::Debug for ChatTasks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ChatTasks(..)")
    }
}

fn chat_tasks() -> Signal<ChatTasks> {
    global()
}

/// Streams the replies the user sends, for as long as the root lives. A
/// reply's task belongs to the root, not to the button that sent it: the
/// composer swaps Send for Stop the moment a reply starts, which disposes
/// the branch the button is in, and a task owned by that branch would be
/// cancelled with it. The task ends with the owner that started it.
#[must_use]
pub fn start_replies() -> Spawned<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Job>();
    global::<Replies>().with(|replies| replies.0.replace(Some(tx)));
    spawn(async move {
        while let Some(job) = rx.recv().await {
            let conversation_id = job.conversation_id.clone();
            let task = spawn(async move { run_reply(job).await });
            chat_tasks().with(|tasks| {
                tasks.0.borrow_mut().insert(conversation_id, task);
            });
        }
    })
}

/// What one segment of a reply measured, to stitch the stats of several.
#[derive(Debug, Default)]
struct SegmentStats {
    first_token: Option<Instant>,
    thinking_started: Option<Instant>,
    thinking_ended: Option<Instant>,
    /// How much text and reasoning the segment produced.
    chars: usize,
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
    stop_reason: Option<String>,
    state_id: Option<String>,
    response_id: Option<String>,
}

/// Streams a reply, stitching up to [`MAX_AUTO_CONTINUES`] continuations when
/// a segment runs out of tokens after producing text and no JSON Schema
/// constrains the reply (the web Studio's Assistant Prefill), then saves the
/// conversation. The stats of the segments add up, on top of what a
/// continuation carries.
async fn run_reply(job: Job) {
    let Job {
        source,
        conversation_id,
        reply_id,
        mode,
        carried,
        mut request,
    } = job;
    let total_start = Instant::now();
    let mut totals = SegmentStats {
        output_tokens: carried,
        ..SegmentStats::default()
    };
    let mut first_ttft: Option<Duration> = None;
    let mut thinking_total = Duration::ZERO;
    for segment in 0..=MAX_AUTO_CONTINUES {
        // A failed reply says why itself; the conversation is saved with it.
        let Ok(stats) = stream_segment(&source, request, mode, &conversation_id, &reply_id).await
        else {
            return;
        };
        if first_ttft.is_none() {
            first_ttft = stats
                .first_token
                .map(|first| first.duration_since(total_start));
        }
        if let (Some(from), Some(to)) = (stats.thinking_started, stats.thinking_ended) {
            thinking_total += to.duration_since(from);
        }
        // The prompt is the first segment's, as the web Studio reads it.
        if totals.input_tokens == 0 {
            totals.input_tokens = stats.input_tokens;
        }
        if segment == 0 {
            totals.cached_tokens = stats.cached_tokens;
        }
        totals.output_tokens += stats.output_tokens;
        totals.stop_reason.clone_from(&stats.stop_reason);
        if stats.state_id.is_some() {
            totals.state_id.clone_from(&stats.state_id);
        }
        if stats.response_id.is_some() {
            totals.response_id.clone_from(&stats.response_id);
        }
        let schema_on = settings().with(|settings| settings.json_schema_enabled);
        if segment == MAX_AUTO_CONTINUES
            || stats.chars == 0
            || schema_on
            || !is_truncated(stats.stop_reason.as_deref())
        {
            break;
        }
        // Continue the reply: the history with the partial reply goes again,
        // as a prefill continuation.
        let conversation = current_conversation(&conversation_id);
        let Ok(continued) = prepare(&conversation, &conversation.messages, true) else {
            break;
        };
        request = stream::build_request(
            mode,
            &url(stream::path(mode)),
            auth_headers(),
            &continued.history,
            &continued.options,
        );
    }
    let total = total_start.elapsed();
    let stats = stitched_stats(
        &totals,
        carried,
        first_ttft.unwrap_or(total),
        total,
        thinking_total,
    );
    edit_message(&conversation_id, &reply_id, |reply| {
        reply.stats = Some(stats);
    });
    if let Some(state_id) = totals.state_id.as_deref() {
        let encoded = chat().with(|chat| {
            chat.conversations
                .iter()
                .find(|conversation| conversation.id == conversation_id)
                .map_or(0, |conversation| conversation.messages.len())
        });
        chat().update(|chat| {
            edit_conversation(chat, &conversation_id, |conversation| {
                conversation.active_state_id = Some(state_id.to_owned());
                conversation.state_encoded_message_count = Some(encoded);
            });
        });
    }
    finish(&conversation_id);
}

/// What a reply of one or more segments cost, stitched as the web Studio
/// does: the first segment's prompt and time to first token, every segment's
/// tokens, and the decode speed over the whole reply.
fn stitched_stats(
    totals: &SegmentStats,
    carried: u64,
    first: Duration,
    total: Duration,
    thinking_total: Duration,
) -> api::dto::MessageStats {
    let decode = total.saturating_sub(first).as_secs_f64().max(1e-4);
    let completion = totals.output_tokens;
    #[allow(clippy::cast_precision_loss)] // token counts as a rate
    let tok_per_sec = if carried > 0 {
        // A continuation: the whole reply's tokens over its decoding time.
        completion as f64 / decode
    } else if completion > 1 {
        f64::from(u32::try_from(completion - 1).unwrap_or(u32::MAX)) / decode
    } else {
        f64::from(u32::try_from(completion).unwrap_or(u32::MAX)) / total.as_secs_f64().max(1e-4)
    };
    api::dto::MessageStats {
        ttft_ms: first.as_secs_f64() * 1000.0,
        tok_per_sec,
        prompt_tokens: totals.input_tokens,
        cached_tokens: totals.cached_tokens,
        completion_tokens: completion,
        thinking_duration_ms: (thinking_total > Duration::ZERO)
            .then_some(thinking_total.as_secs_f64() * 1000.0),
        finish_reason: totals.stop_reason.clone(),
        state_id: totals.state_id.clone(),
        response_id: totals.response_id.clone(),
    }
}

/// The conversation a reply streams into, for its options.
fn current_conversation(conversation_id: &str) -> Conversation {
    chat()
        .with(|chat| {
            chat.conversations
                .iter()
                .find(|conversation| conversation.id == conversation_id)
                .cloned()
        })
        .unwrap_or_else(|| Conversation::new("default", "qwen4-instant", ApiMode::Anthropic))
}

/// Reads one segment's stream into the reply; what it measured, or `Err`
/// once the reply was marked failed.
async fn stream_segment(
    source: &SharedEventSource,
    request: StreamRequest,
    mode: ApiMode,
    conversation_id: &str,
    reply_id: &str,
) -> Result<SegmentStats, ()> {
    let mut stats = SegmentStats::default();
    let mut reducer = stream::Reducer::new(mode);
    let mut events = source.open(request);
    while let Some(item) = events.recv().await {
        match item {
            Ok(event) => {
                for event in reducer.push(&event) {
                    match event {
                        StreamEvent::Started {
                            input_tokens,
                            cached_tokens,
                        } => {
                            stats.input_tokens = input_tokens;
                            stats.cached_tokens = cached_tokens;
                        }
                        StreamEvent::Thinking(text) => {
                            stats.first_token.get_or_insert_with(Instant::now);
                            stats.chars += text.len();
                            stats.thinking_started.get_or_insert_with(Instant::now);
                            edit_message(conversation_id, reply_id, |reply| {
                                reply.reasoning.push_str(&text);
                            });
                        }
                        StreamEvent::Text(text) => {
                            stats.first_token.get_or_insert_with(Instant::now);
                            stats.chars += text.len();
                            if stats.thinking_started.is_some() {
                                stats.thinking_ended.get_or_insert_with(Instant::now);
                            }
                            edit_message(conversation_id, reply_id, |reply| {
                                reply.content.push_str(&text);
                            });
                        }
                        StreamEvent::ToolCall(call) => {
                            stats.first_token.get_or_insert_with(Instant::now);
                            edit_message(conversation_id, reply_id, |reply| {
                                reply.tool_calls.get_or_insert_with(Vec::new).push(call);
                            });
                        }
                        StreamEvent::Finished {
                            output_tokens,
                            stop_reason,
                            state_id,
                            response_id,
                        } => {
                            if output_tokens > 0 {
                                stats.output_tokens = output_tokens;
                            }
                            stats.stop_reason = stop_reason;
                            stats.state_id = state_id;
                            stats.response_id = response_id;
                        }
                        StreamEvent::Failed(message) => {
                            fail(conversation_id, reply_id, message);
                            return Err(());
                        }
                        StreamEvent::Done => return Ok(stats),
                    }
                }
            }
            Err(error) => {
                fail(conversation_id, reply_id, error.to_string());
                return Err(());
            }
        }
    }
    if stats.stop_reason.is_some() {
        // A stream that closed after its finish, without a terminal event.
        return Ok(stats);
    }
    fail(
        conversation_id,
        reply_id,
        "Stream terminated unexpectedly before message completion".to_owned(),
    );
    Err(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_mount_a_tab_once_and_keep_the_first_mounted() {
        let mounted = Mounted::default().mount(Tab::Runtime).mount(Tab::Runtime);
        assert!(mounted.has(Tab::Chat));
        assert!(mounted.has(Tab::Runtime));
        assert!(!mounted.has(Tab::Svg));
        assert!(Tab::ALL.into_iter().all(Tab::available));
    }

    #[test]
    fn test_should_grow_the_pause_between_reconnects_up_to_thirty_seconds() {
        let mut pause = Pause::default();
        assert_eq!(pause.next(), Duration::from_secs(1));
        assert_eq!(pause.next(), Duration::from_secs(2));
        assert_eq!(pause.next(), Duration::from_secs(5));
        assert_eq!(pause.next(), Duration::from_secs(30));
        assert_eq!(pause.next(), Duration::from_secs(30));
    }

    #[test]
    fn test_should_redact_the_api_key_in_debug_output() {
        let config = ServerConfig {
            base_url: "http://127.0.0.1:8420".to_owned(),
            api_key: "secret".to_owned(),
            user_id: "default".to_owned(),
        };
        let shown = format!("{config:?}");
        assert!(!shown.contains("secret"));
        assert!(shown.contains("<redacted>"));
    }

    #[test]
    fn test_should_count_the_jobs_still_running() {
        let job = |state| JobRecord {
            id: "j".to_owned(),
            capability: "music".to_owned(),
            model_id: "m".to_owned(),
            state,
            progress: 0.0,
            stage: String::new(),
            artifact_id: None,
            error: None,
            metadata: serde_json::Value::Null,
            created_at_unix_s: None,
        };
        let jobs = vec![
            job(api::dto::JobState::Running),
            job(api::dto::JobState::Completed),
            job(api::dto::JobState::Queued),
            job(api::dto::JobState::Failed),
        ];
        assert_eq!(active_job_count(&jobs), 2);
    }

    #[test]
    fn test_should_count_only_the_jobs_with_a_worker_as_working() {
        let job = |state| JobRecord {
            id: "j".to_owned(),
            capability: "music".to_owned(),
            model_id: "m".to_owned(),
            state,
            progress: 0.0,
            stage: String::new(),
            artifact_id: None,
            error: None,
            metadata: serde_json::Value::Null,
            created_at_unix_s: None,
        };
        let jobs = vec![
            job(JobState::Running),
            job(JobState::LoadingModel),
            job(JobState::Queued),
            job(JobState::Completed),
        ];
        assert_eq!(working_job_count(&jobs), 2);
        assert_eq!(active_job_count(&jobs), 3);
    }

    #[test]
    fn test_should_send_any_finite_ttl_from_zero_up_in_whole_seconds() {
        assert_eq!(parse_keep_alive("3600"), Some(3600));
        assert_eq!(parse_keep_alive(" 12.9 "), Some(12));
        assert_eq!(parse_keep_alive("0"), Some(0));
        assert_eq!(parse_keep_alive(""), None);
        assert_eq!(parse_keep_alive("abc"), None);
        assert_eq!(parse_keep_alive("-5"), None);
        assert_eq!(parse_keep_alive("inf"), None);
        assert_eq!(parse_keep_alive("nan"), None);
        // A whole number still being typed, as the web's `Number("5.")`.
        assert_eq!(parse_keep_alive("5."), Some(5));
        assert_eq!(parse_keep_alive("5.5."), None);
        assert_eq!(parse_keep_alive("1e3."), None);
    }

    #[test]
    fn test_should_read_the_saved_theme_and_follow_the_system_without_one() {
        assert_eq!(appearance_from_saved(Some("dark")), Appearance::Dark);
        assert_eq!(appearance_from_saved(Some("light")), Appearance::Light);
        assert_eq!(appearance_from_saved(None), Appearance::System);
        assert_eq!(appearance_from_saved(Some("blue")), Appearance::System);
        assert_eq!(saved_theme(Appearance::Dark), Some("dark"));
        assert_eq!(saved_theme(Appearance::Light), Some("light"));
        assert_eq!(saved_theme(Appearance::System), None);
    }

    #[test]
    fn test_should_toggle_the_scheme_shown_not_the_one_asked_for() {
        // On a dark system with the appearance still the system's, the
        // first press goes light.
        assert_eq!(toggled_appearance(true), Appearance::Light);
        assert_eq!(toggled_appearance(false), Appearance::Dark);
    }
}
