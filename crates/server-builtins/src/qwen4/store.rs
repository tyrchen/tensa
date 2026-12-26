//! Actor-isolated SQLite persistence for Web UI conversations and non-secret studio settings.
//!
//! Because [`rusqlite::Connection`] is synchronous and `!Sync`, all SQLite I/O runs on a single
//! dedicated OS thread (`qwen4-sqlite`) accessed via bounded [`tokio::sync::mpsc`] channels —
//! never blocking Tokio async workers and never wrapping a connection in a `Mutex`.
#![allow(clippy::disallowed_methods)]

use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

/// Maximum number of conversations returned in a single list query.
const MAX_LIST_CONVERSATIONS: i64 = 200;
/// Maximum serialized byte size of a conversation's message array (4 MiB).
pub const MAX_MESSAGES_JSON_BYTES: usize = 4 * 1024 * 1024;
/// Maximum serialized byte size of studio settings JSON (64 KiB).
pub const MAX_SETTINGS_JSON_BYTES: usize = 64 * 1024;
/// Bounded actor request queue depth.
const STORE_QUEUE_CAPACITY: usize = 64;
/// Default built-in user profile ID used when no `X-Tensa-User` header is supplied.
pub const DEFAULT_USER_ID: &str = "default";

/// Persisted Studio user profile for multi-user chat isolation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct StudioUser {
    /// Stable user identifier (`^[A-Za-z0-9_-]{1,64}$`).
    pub id: String,
    /// Display name shown in the Studio user switcher.
    pub name: String,
    /// Accent hex/token color for the user's avatar badge.
    pub avatar_color: String,
    /// Number of saved conversations belonging to this user.
    #[serde(default)]
    pub conversation_count: usize,
    /// Creation timestamp in UNIX milliseconds.
    pub created_at: i64,
    /// Last update timestamp in UNIX milliseconds.
    pub updated_at: i64,
}

/// Persisted conversation record matching the Web Studio's `Conversation` JSON schema.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoredConversation {
    /// Stable conversation identifier (`^[A-Za-z0-9_-]{1,64}$`).
    pub id: String,
    /// Owning user identifier (`default` when omitted by legacy clients).
    #[serde(default = "default_user_id_string")]
    pub user_id: String,
    /// Human-readable sidebar title.
    pub title: String,
    /// Virtual model alias (`qwen4-instant`, `qwen4-35b-a3b`, `qwen4-reasoner`).
    pub model: String,
    /// Active protocol mode (`anthropic`, `chat`, `responses`).
    pub api_mode: String,
    /// Ordered chat messages (stored atomically as JSON array).
    pub messages: Vec<Value>,
    /// Optional pinned `/v1/state/fork` or `previous_response_id` handle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_state_id: Option<String>,
    /// Number of messages already encoded in `active_state_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_encoded_message_count: Option<usize>,
    /// Last updated timestamp in UNIX milliseconds.
    pub updated_at: i64,
}

fn default_user_id_string() -> String {
    DEFAULT_USER_ID.to_owned()
}

enum StoreCmd {
    ListUsers {
        reply: oneshot::Sender<Result<Vec<StudioUser>>>,
    },
    CreateUser {
        id: String,
        name: String,
        avatar_color: String,
        reply: oneshot::Sender<Result<StudioUser>>,
    },
    UpdateUser {
        id: String,
        name: Option<String>,
        avatar_color: Option<String>,
        reply: oneshot::Sender<Result<Option<StudioUser>>>,
    },
    DeleteUser {
        id: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    ListConversations {
        user_id: String,
        reply: oneshot::Sender<Result<Vec<StoredConversation>>>,
    },
    UpsertConversation {
        user_id: String,
        conv: StoredConversation,
        reply: oneshot::Sender<Result<()>>,
    },
    DeleteConversation {
        user_id: String,
        id: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    GetSettings {
        user_id: String,
        reply: oneshot::Sender<Result<Option<Value>>>,
    },
    PutSettings {
        user_id: String,
        value: Value,
        reply: oneshot::Sender<Result<()>>,
    },
    CountConversations {
        reply: oneshot::Sender<Result<usize>>,
    },
}

/// Cloneable async handle to the dedicated SQLite persistence actor thread.
#[derive(Debug, Clone)]
pub struct ConversationStore {
    tx: mpsc::Sender<StoreCmd>,
    db_path: Option<PathBuf>,
}

/// Resolves the default on-disk SQLite database path:
/// - `$QWEN4_DATA_DIR/studio.db` when `QWEN4_DATA_DIR` is set
/// - macOS: `~/Library/Application Support/qwen4-rs/studio.db`
/// - Linux/other: `$XDG_DATA_HOME/qwen4-rs/studio.db` or `~/.local/share/qwen4-rs/studio.db`
#[must_use]
pub fn default_db_path() -> PathBuf {
    if let Ok(dir) = std::env::var("QWEN4_DATA_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir.trim()).join("studio.db");
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("qwen4-rs")
                .join("studio.db");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("qwen4-rs").join("studio.db");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("qwen4-rs")
            .join("studio.db");
    }
    PathBuf::from(".qwen4-studio.db")
}

impl ConversationStore {
    /// Opens (or creates) an on-disk SQLite database at `path` on a dedicated actor thread.
    ///
    /// # Errors
    ///
    /// Returns an error if the parent directory cannot be created, SQLite fails to open/migrate,
    /// or the background actor thread cannot be spawned.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let db_path = path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create SQLite data dir {}", parent.display())
            })?;
        }
        let conn = Connection::open(&db_path)
            .with_context(|| format!("failed to open SQLite database {}", db_path.display()))?;
        init_schema(&conn)?;
        Self::spawn_actor(conn, Some(db_path))
    }

    /// Opens an ephemeral in-memory SQLite store (for unit & integration tests).
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite initialization or thread spawn fails.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory SQLite")?;
        init_schema(&conn)?;
        Self::spawn_actor(conn, None)
    }

    fn spawn_actor(conn: Connection, db_path: Option<PathBuf>) -> Result<Self> {
        let (tx, mut rx) = mpsc::channel::<StoreCmd>(STORE_QUEUE_CAPACITY);
        thread::Builder::new()
            .name("qwen4-sqlite".to_owned())
            .spawn(move || {
                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        StoreCmd::ListUsers { reply } => {
                            let _ = reply.send(db_list_users(&conn));
                        }
                        StoreCmd::CreateUser {
                            id,
                            name,
                            avatar_color,
                            reply,
                        } => {
                            let _ = reply.send(db_create_user(&conn, &id, &name, &avatar_color));
                        }
                        StoreCmd::UpdateUser {
                            id,
                            name,
                            avatar_color,
                            reply,
                        } => {
                            let _ = reply.send(db_update_user(
                                &conn,
                                &id,
                                name.as_deref(),
                                avatar_color.as_deref(),
                            ));
                        }
                        StoreCmd::DeleteUser { id, reply } => {
                            let _ = reply.send(db_delete_user(&conn, &id));
                        }
                        StoreCmd::ListConversations { user_id, reply } => {
                            let _ = reply.send(db_list_conversations(&conn, &user_id));
                        }
                        StoreCmd::UpsertConversation {
                            user_id,
                            conv,
                            reply,
                        } => {
                            let _ = reply.send(db_upsert_conversation(&conn, &user_id, &conv));
                        }
                        StoreCmd::DeleteConversation { user_id, id, reply } => {
                            let _ = reply.send(db_delete_conversation(&conn, &user_id, &id));
                        }
                        StoreCmd::GetSettings { user_id, reply } => {
                            let _ = reply.send(db_get_settings(&conn, &user_id));
                        }
                        StoreCmd::PutSettings {
                            user_id,
                            value,
                            reply,
                        } => {
                            let _ = reply.send(db_put_settings(&conn, &user_id, &value));
                        }
                        StoreCmd::CountConversations { reply } => {
                            let _ = reply.send(db_count_conversations(&conn));
                        }
                    }
                }
            })
            .context("failed to spawn qwen4-sqlite actor thread")?;
        Ok(Self { tx, db_path })
    }

    /// Returns the backing database file path (`None` for in-memory test stores).
    #[must_use]
    pub fn db_path(&self) -> Option<&Path> {
        self.db_path.as_deref()
    }

    /// Lists all Studio user profiles along with their saved conversation counts.
    ///
    /// # Errors
    ///
    /// Returns an error if the store actor has exited or SQLite returns an error.
    pub async fn list_users(&self) -> Result<Vec<StudioUser>> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::ListUsers { reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Creates a new Studio user profile.
    ///
    /// # Errors
    ///
    /// Returns an error if the user already exists or SQLite returns an error.
    pub async fn create_user(
        &self,
        id: String,
        name: String,
        avatar_color: String,
    ) -> Result<StudioUser> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::CreateUser {
                id,
                name,
                avatar_color,
                reply: tx,
            })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Updates a Studio user profile's display name and/or avatar color.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite returns an error.
    pub async fn update_user(
        &self,
        id: String,
        name: Option<String>,
        avatar_color: Option<String>,
    ) -> Result<Option<StudioUser>> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::UpdateUser {
                id,
                name,
                avatar_color,
                reply: tx,
            })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Deletes a non-default user profile and cascades deletion of its conversations & settings.
    ///
    /// # Errors
    ///
    /// Returns an error if attempting to delete `default` or SQLite fails.
    pub async fn delete_user(&self, id: String) -> Result<bool> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::DeleteUser { id, reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Lists up to 200 conversations for the default user ordered by `updated_at DESC`.
    ///
    /// # Errors
    ///
    /// Returns an error if the store actor has exited or SQLite returns an error.
    pub async fn list_conversations(&self) -> Result<Vec<StoredConversation>> {
        self.list_conversations_for_user(DEFAULT_USER_ID).await
    }

    /// Lists up to 200 conversations belonging to `user_id` ordered by `updated_at DESC`.
    ///
    /// # Errors
    ///
    /// Returns an error if the store actor has exited or SQLite returns an error.
    pub async fn list_conversations_for_user(
        &self,
        user_id: &str,
    ) -> Result<Vec<StoredConversation>> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::ListConversations {
                user_id: user_id.to_owned(),
                reply: tx,
            })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Inserts or replaces a conversation atomically for the default user.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or SQLite persistence fails.
    pub async fn upsert_conversation(&self, conv: StoredConversation) -> Result<()> {
        let user_id = if conv.user_id.trim().is_empty() {
            DEFAULT_USER_ID.to_owned()
        } else {
            conv.user_id.clone()
        };
        self.upsert_conversation_for_user(&user_id, conv).await
    }

    /// Inserts or replaces a conversation atomically scoped to `user_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or SQLite persistence fails.
    pub async fn upsert_conversation_for_user(
        &self,
        user_id: &str,
        mut conv: StoredConversation,
    ) -> Result<()> {
        conv.user_id = user_id.to_owned();
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::UpsertConversation {
                user_id: user_id.to_owned(),
                conv,
                reply: tx,
            })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Deletes a conversation by `id` for the default user, returning `true` if removed.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite delete fails.
    pub async fn delete_conversation(&self, id: String) -> Result<bool> {
        self.delete_conversation_for_user(DEFAULT_USER_ID, id).await
    }

    /// Deletes a conversation by `id` scoped to `user_id`, returning `true` if a row was removed.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite delete fails.
    pub async fn delete_conversation_for_user(&self, user_id: &str, id: String) -> Result<bool> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::DeleteConversation {
                user_id: user_id.to_owned(),
                id,
                reply: tx,
            })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Loads persisted non-secret Web Studio settings JSON for the default user.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite query or JSON decode fails.
    pub async fn get_settings(&self) -> Result<Option<Value>> {
        self.get_settings_for_user(DEFAULT_USER_ID).await
    }

    /// Loads persisted non-secret Web Studio settings JSON for `user_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite query or JSON decode fails.
    pub async fn get_settings_for_user(&self, user_id: &str) -> Result<Option<Value>> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::GetSettings {
                user_id: user_id.to_owned(),
                reply: tx,
            })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Persists non-secret Web Studio settings JSON for the default user (strips `apiKey`).
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite write fails.
    pub async fn put_settings(&self, value: Value) -> Result<()> {
        self.put_settings_for_user(DEFAULT_USER_ID, value).await
    }

    /// Persists non-secret Web Studio settings JSON for `user_id` (strips `apiKey`).
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite write fails.
    pub async fn put_settings_for_user(&self, user_id: &str, mut value: Value) -> Result<()> {
        // Never persist API keys to disk in plaintext.
        if let Some(obj) = value.as_object_mut() {
            obj.remove("apiKey");
            obj.remove("api_key");
        }
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::PutSettings {
                user_id: user_id.to_owned(),
                value,
                reply: tx,
            })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Counts stored conversations.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite query fails.
    pub async fn count_conversations(&self) -> Result<usize> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::CountConversations { reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }
}

/// Synchronously counts conversations in an existing SQLite file (used by `qwen4 doctor`).
#[must_use]
pub fn inspect_saved_conversation_count(path: &Path) -> Option<usize> {
    if !path.is_file() {
        return None;
    }
    let conn = Connection::open(path).ok()?;
    db_count_conversations(&conn).ok()
}

fn init_schema(conn: &Connection) -> Result<()> {
    let now = now_millis();
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;

         CREATE TABLE IF NOT EXISTS users (
             id TEXT PRIMARY KEY,
             name TEXT NOT NULL,
             avatar_color TEXT NOT NULL,
             created_at INTEGER NOT NULL,
             updated_at INTEGER NOT NULL
         );

         CREATE TABLE IF NOT EXISTS conversations (
             id TEXT PRIMARY KEY,
             user_id TEXT NOT NULL DEFAULT 'default',
             title TEXT NOT NULL,
             model TEXT NOT NULL,
             api_mode TEXT NOT NULL,
             active_state_id TEXT,
             state_encoded_message_count INTEGER,
             messages_json TEXT NOT NULL,
             updated_at INTEGER NOT NULL,
             created_at INTEGER NOT NULL
         );

         CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
             ON conversations (updated_at DESC);

         CREATE TABLE IF NOT EXISTS studio_settings (
             key TEXT PRIMARY KEY,
             value_json TEXT NOT NULL,
             updated_at INTEGER NOT NULL
         );

         CREATE TABLE IF NOT EXISTS user_settings (
             user_id TEXT PRIMARY KEY,
             value_json TEXT NOT NULL,
             updated_at INTEGER NOT NULL
         );",
    )
    .context("failed to initialize SQLite schema")?;

    // Ensure the built-in default user exists.
    conn.execute(
        "INSERT OR IGNORE INTO users (id, name, avatar_color, created_at, updated_at)
         VALUES (?1, 'Default', '#d97757', ?2, ?2)",
        params![DEFAULT_USER_ID, now],
    )?;

    // Automatic idempotent migration: add `user_id` to legacy `conversations` tables.
    let has_user_id_col = {
        let mut stmt = conn.prepare("PRAGMA table_info(conversations)")?;
        let cols = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .filter_map(std::result::Result::ok)
            .collect::<Vec<_>>();
        cols.iter().any(|c| c == "user_id")
    };
    if !has_user_id_col {
        conn.execute_batch(
            "ALTER TABLE conversations ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default';",
        )?;
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
             ON conversations (user_id, updated_at DESC);",
    )?;

    // Automatic idempotent migration: copy legacy `studio_settings(key='default')` into
    // `user_settings`.
    conn.execute(
        "INSERT OR IGNORE INTO user_settings (user_id, value_json, updated_at)
         SELECT 'default', value_json, updated_at FROM studio_settings WHERE key = 'default'",
        [],
    )?;
    Ok(())
}

fn ensure_user_exists(conn: &Connection, user_id: &str) -> Result<()> {
    let now = now_millis();
    conn.execute(
        "INSERT OR IGNORE INTO users (id, name, avatar_color, created_at, updated_at)
         VALUES (?1, ?2, '#d97757', ?3, ?3)",
        params![user_id, user_id, now],
    )?;
    Ok(())
}

fn db_list_users(conn: &Connection) -> Result<Vec<StudioUser>> {
    let mut stmt = conn.prepare(
        "SELECT u.id, u.name, u.avatar_color, u.created_at, u.updated_at,
                (SELECT COUNT(*) FROM conversations c WHERE c.user_id = u.id) AS conv_count
         FROM users u
         ORDER BY CASE WHEN u.id = 'default' THEN 0 ELSE 1 END, u.created_at ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        let count_i64: i64 = row.get(5)?;
        Ok(StudioUser {
            id: row.get(0)?,
            name: row.get(1)?,
            avatar_color: row.get(2)?,
            created_at: row.get(3)?,
            updated_at: row.get(4)?,
            conversation_count: usize::try_from(count_i64).unwrap_or(0),
        })
    })?;
    let mut out = Vec::new();
    for item in rows {
        out.push(item?);
    }
    Ok(out)
}

fn db_create_user(
    conn: &Connection,
    id: &str,
    name: &str,
    avatar_color: &str,
) -> Result<StudioUser> {
    let now = now_millis();
    conn.execute(
        "INSERT INTO users (id, name, avatar_color, created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?4)",
        params![id, name, avatar_color, now],
    )?;
    Ok(StudioUser {
        id: id.to_owned(),
        name: name.to_owned(),
        avatar_color: avatar_color.to_owned(),
        conversation_count: 0,
        created_at: now,
        updated_at: now,
    })
}

fn db_update_user(
    conn: &Connection,
    id: &str,
    name: Option<&str>,
    avatar_color: Option<&str>,
) -> Result<Option<StudioUser>> {
    let existing: Option<(String, String, i64)> = conn
        .query_row(
            "SELECT name, avatar_color, created_at FROM users WHERE id = ?1",
            params![id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    let Some((old_name, old_color, created_at)) = existing else {
        return Ok(None);
    };
    let new_name = name.unwrap_or(&old_name);
    let new_color = avatar_color.unwrap_or(&old_color);
    let now = now_millis();
    conn.execute(
        "UPDATE users SET name = ?1, avatar_color = ?2, updated_at = ?3 WHERE id = ?4",
        params![new_name, new_color, now, id],
    )?;
    let count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM conversations WHERE user_id = ?1",
        params![id],
        |r| r.get(0),
    )?;
    Ok(Some(StudioUser {
        id: id.to_owned(),
        name: new_name.to_owned(),
        avatar_color: new_color.to_owned(),
        conversation_count: usize::try_from(count).unwrap_or(0),
        created_at,
        updated_at: now,
    }))
}

fn db_delete_user(conn: &Connection, id: &str) -> Result<bool> {
    if id == DEFAULT_USER_ID {
        anyhow::bail!("cannot delete the built-in default user");
    }
    conn.execute("DELETE FROM conversations WHERE user_id = ?1", params![id])?;
    conn.execute("DELETE FROM user_settings WHERE user_id = ?1", params![id])?;
    let affected = conn.execute("DELETE FROM users WHERE id = ?1", params![id])?;
    Ok(affected > 0)
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn db_list_conversations(conn: &Connection, user_id: &str) -> Result<Vec<StoredConversation>> {
    let mut stmt = conn.prepare(
        "SELECT id, user_id, title, model, api_mode, active_state_id, \
         state_encoded_message_count, messages_json, updated_at FROM conversations WHERE user_id \
         = ?1 ORDER BY updated_at DESC LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![user_id, MAX_LIST_CONVERSATIONS], |row| {
        let messages_raw: String = row.get(7)?;
        let count_i64: Option<i64> = row.get(6)?;
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, Option<String>>(5)?,
            count_i64.and_then(|n| usize::try_from(n).ok()),
            messages_raw,
            row.get::<_, i64>(8)?,
        ))
    })?;

    let mut out = Vec::new();
    for item in rows {
        let (
            id,
            row_user_id,
            title,
            model,
            api_mode,
            active_state_id,
            state_encoded_message_count,
            messages_raw,
            updated_at,
        ) = item?;
        let messages: Vec<Value> = serde_json::from_str(&messages_raw).unwrap_or_default();
        out.push(StoredConversation {
            id,
            user_id: row_user_id,
            title,
            model,
            api_mode,
            messages,
            active_state_id,
            state_encoded_message_count,
            updated_at,
        });
    }
    Ok(out)
}

fn db_upsert_conversation(
    conn: &Connection,
    user_id: &str,
    conv: &StoredConversation,
) -> Result<()> {
    ensure_user_exists(conn, user_id)?;
    let messages_json = serde_json::to_string(&conv.messages)
        .context("failed to serialize conversation messages")?;
    let count_i64 = conv
        .state_encoded_message_count
        .and_then(|n| i64::try_from(n).ok());
    let now = now_millis();
    let updated_at = if conv.updated_at > 0 {
        conv.updated_at
    } else {
        now
    };

    conn.execute(
        "INSERT INTO conversations (
             id, user_id, title, model, api_mode, active_state_id, state_encoded_message_count,
             messages_json, updated_at, created_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(id) DO UPDATE SET
             title = excluded.title,
             model = excluded.model,
             api_mode = excluded.api_mode,
             active_state_id = excluded.active_state_id,
             state_encoded_message_count = excluded.state_encoded_message_count,
             messages_json = excluded.messages_json,
             updated_at = excluded.updated_at
         WHERE conversations.user_id = excluded.user_id",
        params![
            conv.id,
            user_id,
            conv.title,
            conv.model,
            conv.api_mode,
            conv.active_state_id,
            count_i64,
            messages_json,
            updated_at,
            now
        ],
    )?;
    Ok(())
}

fn db_delete_conversation(conn: &Connection, user_id: &str, id: &str) -> Result<bool> {
    let affected = conn.execute(
        "DELETE FROM conversations WHERE id = ?1 AND user_id = ?2",
        params![id, user_id],
    )?;
    Ok(affected > 0)
}

fn db_get_settings(conn: &Connection, user_id: &str) -> Result<Option<Value>> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT value_json FROM user_settings WHERE user_id = ?1",
            params![user_id],
            |row| row.get(0),
        )
        .optional()?;
    match raw {
        Some(s) => Ok(Some(
            serde_json::from_str(&s).context("failed to parse stored studio settings JSON")?,
        )),
        None => Ok(None),
    }
}

fn db_put_settings(conn: &Connection, user_id: &str, value: &Value) -> Result<()> {
    ensure_user_exists(conn, user_id)?;
    let json_str = serde_json::to_string(value).context("failed to serialize studio settings")?;
    let now = now_millis();
    conn.execute(
        "INSERT INTO user_settings (user_id, value_json, updated_at)
         VALUES (?1, ?2, ?3)
         ON CONFLICT(user_id) DO UPDATE SET
             value_json = excluded.value_json,
             updated_at = excluded.updated_at",
        params![user_id, json_str, now],
    )?;
    Ok(())
}

fn db_count_conversations(conn: &Connection) -> Result<usize> {
    let count: i64 = conn.query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))?;
    Ok(usize::try_from(count).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ConversationStore, StoredConversation};

    #[tokio::test]
    async fn test_should_persist_list_update_and_delete_conversations_and_strip_api_key() {
        let store = match ConversationStore::open_in_memory() {
            Ok(s) => s,
            Err(err) => panic!("failed opening in-memory sqlite: {err}"),
        };

        let c1 = StoredConversation {
            id: "conv_1".to_owned(),
            user_id: "default".to_owned(),
            title: "First chat".to_owned(),
            model: "qwen4-instant".to_owned(),
            api_mode: "anthropic".to_owned(),
            messages: vec![json!({ "id": "m1", "role": "user", "content": "hi" })],
            active_state_id: None,
            state_encoded_message_count: None,
            updated_at: 1000,
        };
        let c2 = StoredConversation {
            id: "conv_2".to_owned(),
            user_id: "default".to_owned(),
            title: "Second chat".to_owned(),
            model: "qwen4-reasoner".to_owned(),
            api_mode: "chat".to_owned(),
            messages: vec![],
            active_state_id: Some("st_123".to_owned()),
            state_encoded_message_count: Some(2),
            updated_at: 2000,
        };

        assert!(store.upsert_conversation(c1).await.is_ok());
        assert!(store.upsert_conversation(c2).await.is_ok());

        let list = store.list_conversations().await;
        assert!(list.is_ok());
        if let Ok(items) = list {
            assert_eq!(items.len(), 2);
            assert_eq!(items.first().map(|c| c.id.as_str()), Some("conv_2"));
            assert_eq!(items.get(1).map(|c| c.id.as_str()), Some("conv_1"));
        }

        // Settings must strip apiKey before persisting.
        assert!(
            store
                .put_settings(json!({ "maxTokens": 8192, "apiKey": "secret-should-strip" }))
                .await
                .is_ok()
        );
        let settings = store.get_settings().await;
        assert!(settings.is_ok());
        if let Ok(Some(val)) = settings {
            assert_eq!(val.get("maxTokens").and_then(|v| v.as_u64()), Some(8192));
            assert!(val.get("apiKey").is_none());
        }

        assert!(matches!(
            store.delete_conversation("conv_1".to_owned()).await,
            Ok(true)
        ));
        assert!(matches!(store.count_conversations().await, Ok(1)));
    }

    #[tokio::test]
    async fn test_should_isolate_conversations_and_settings_across_multiple_users() {
        let store = match ConversationStore::open_in_memory() {
            Ok(s) => s,
            Err(err) => panic!("failed opening in-memory sqlite: {err}"),
        };

        let alice = store
            .create_user("alice".to_owned(), "Alice".to_owned(), "#3b82f6".to_owned())
            .await
            .expect("create alice");
        assert_eq!(alice.id, "alice");
        let bob = store
            .create_user("bob".to_owned(), "Bob".to_owned(), "#2d7a56".to_owned())
            .await
            .expect("create bob");
        assert_eq!(bob.id, "bob");

        let a_conv = StoredConversation {
            id: "conv_alice_1".to_owned(),
            user_id: "alice".to_owned(),
            title: "Alice chat".to_owned(),
            model: "qwen4-instant".to_owned(),
            api_mode: "anthropic".to_owned(),
            messages: vec![json!({ "id": "m1", "role": "user", "content": "hello alice" })],
            active_state_id: None,
            state_encoded_message_count: None,
            updated_at: 1000,
        };
        let b_conv = StoredConversation {
            id: "conv_bob_1".to_owned(),
            user_id: "bob".to_owned(),
            title: "Bob chat".to_owned(),
            model: "qwen4-reasoner".to_owned(),
            api_mode: "chat".to_owned(),
            messages: vec![json!({ "id": "m2", "role": "user", "content": "hello bob" })],
            active_state_id: None,
            state_encoded_message_count: None,
            updated_at: 2000,
        };

        store
            .upsert_conversation_for_user("alice", a_conv)
            .await
            .expect("upsert alice");
        store
            .upsert_conversation_for_user("bob", b_conv)
            .await
            .expect("upsert bob");

        let alice_list = store
            .list_conversations_for_user("alice")
            .await
            .expect("list alice");
        assert_eq!(alice_list.len(), 1);
        assert_eq!(alice_list[0].id, "conv_alice_1");

        let bob_list = store
            .list_conversations_for_user("bob")
            .await
            .expect("list bob");
        assert_eq!(bob_list.len(), 1);
        assert_eq!(bob_list[0].id, "conv_bob_1");

        // Bob cannot delete Alice's conversation.
        assert!(
            !store
                .delete_conversation_for_user("bob", "conv_alice_1".to_owned())
                .await
                .expect("delete cross-user")
        );

        // User-scoped settings isolation.
        store
            .put_settings_for_user("alice", json!({ "temperature": 0.2 }))
            .await
            .expect("put alice settings");
        store
            .put_settings_for_user("bob", json!({ "temperature": 0.9 }))
            .await
            .expect("put bob settings");
        assert_eq!(
            store
                .get_settings_for_user("alice")
                .await
                .expect("get alice settings")
                .and_then(|v| v.get("temperature").and_then(|t| t.as_f64())),
            Some(0.2)
        );
        assert_eq!(
            store
                .get_settings_for_user("bob")
                .await
                .expect("get bob settings")
                .and_then(|v| v.get("temperature").and_then(|t| t.as_f64())),
            Some(0.9)
        );

        // Deleting Alice cascades her conversations.
        assert!(
            store
                .delete_user("alice".to_owned())
                .await
                .expect("delete alice")
        );
        assert!(
            store
                .list_conversations_for_user("alice")
                .await
                .expect("list after delete")
                .is_empty()
        );
        assert_eq!(
            store
                .list_conversations_for_user("bob")
                .await
                .expect("bob untouched")
                .len(),
            1
        );
    }
}
