//! HTTP endpoints for multi-user SQLite-backed Web Studio user profiles, conversations, and
//! non-secret settings persistence:
//! - `GET    /v1/users`
//! - `POST   /v1/users`
//! - `PATCH  /v1/users/{id}`
//! - `DELETE /v1/users/{id}`
//! - `GET    /v1/conversations`
//! - `PUT    /v1/conversations/{id}`
//! - `DELETE /v1/conversations/{id}`
//! - `GET    /v1/studio/settings`
//! - `PUT    /v1/studio/settings`

use axum::{
    Json,
    extract::{Path, Query, State},
    http::HeaderMap,
};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::qwen4::{
    AppState,
    middleware::ApiError,
    store::{
        DEFAULT_USER_ID, MAX_MESSAGES_JSON_BYTES, MAX_SETTINGS_JSON_BYTES, StoredConversation,
    },
};

/// HTTP header selecting the active Studio user profile (`default` when omitted).
pub const USER_ID_HEADER: &str = "x-tensa-user";

const MAX_TITLE_BYTES: usize = 512;
const MAX_MODEL_BYTES: usize = 128;
const MAX_USER_NAME_BYTES: usize = 128;
const MAX_COLOR_BYTES: usize = 32;

const AVATAR_PALETTE: &[&str] = &[
    "#d97757", "#2d7a56", "#3b82f6", "#8b5cf6", "#ec4899", "#eab308", "#06b6d4", "#f97316",
];

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserQuery {
    #[serde(default, alias = "user_id")]
    pub user_id: Option<String>,
}

fn validate_identifier(id: &str, label: &str) -> Result<(), ApiError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(ApiError::bad_request(format!(
            "{label} must match ^[A-Za-z0-9_-]{{1,64}}$"
        )));
    }
    Ok(())
}

fn resolve_user_id(headers: &HeaderMap, query: &UserQuery) -> Result<String, ApiError> {
    if let Some(val) = headers.get(USER_ID_HEADER) {
        let raw = val.to_str().map_err(|_| {
            ApiError::bad_request("user id header must contain valid ASCII characters")
        })?;
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            validate_identifier(trimmed, "user id")?;
            return Ok(trimmed.to_owned());
        }
    }
    if let Some(ref raw) = query.user_id {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            validate_identifier(trimmed, "user id")?;
            return Ok(trimmed.to_owned());
        }
    }
    Ok(DEFAULT_USER_ID.to_owned())
}

fn slugify_user_id(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 24 {
            break;
        }
    }
    let cleaned = out.trim_matches('-');
    let suffix = &Uuid::new_v4().simple().to_string()[..6];
    if cleaned.is_empty() {
        format!("user-{suffix}")
    } else {
        format!("{cleaned}-{suffix}")
    }
}

/// Request payload for `POST /v1/users`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateUserRequest {
    #[serde(default)]
    pub id: Option<String>,
    pub name: String,
    #[serde(default, alias = "avatar_color")]
    pub avatar_color: Option<String>,
}

/// Request payload for `PATCH /v1/users/{id}`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateUserRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, alias = "avatar_color")]
    pub avatar_color: Option<String>,
}

/// `GET /v1/users` — lists all Studio user profiles and their conversation counts.
pub async fn list_users(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let Some(ref store) = state.store else {
        return Ok(Json(json!({
            "users": [{
                "id": DEFAULT_USER_ID,
                "name": "Default",
                "avatarColor": "#d97757",
                "conversationCount": 0,
                "createdAt": 0,
                "updatedAt": 0,
            }],
            "persistent": false,
        })));
    };
    let users = store
        .list_users()
        .await
        .map_err(|err| ApiError::internal(format!("failed listing users: {err}")))?;
    Ok(Json(json!({
        "users": users,
        "persistent": true,
    })))
}

/// `POST /v1/users` — creates a new Studio user profile.
pub async fn create_user(
    State(state): State<AppState>,
    Json(req): Json<CreateUserRequest>,
) -> Result<Json<Value>, ApiError> {
    let name = req.name.trim().to_owned();
    if name.is_empty() || name.len() > MAX_USER_NAME_BYTES {
        return Err(ApiError::bad_request(format!(
            "user name must be 1..={MAX_USER_NAME_BYTES} bytes"
        )));
    }
    let id = match req.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(explicit) => {
            validate_identifier(explicit, "user id")?;
            explicit.to_owned()
        }
        None => slugify_user_id(&name),
    };
    let avatar_color = req
        .avatar_color
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= MAX_COLOR_BYTES)
        .map_or_else(
            || {
                let idx = id
                    .bytes()
                    .fold(0_usize, |acc, b| acc.wrapping_add(b as usize))
                    % AVATAR_PALETTE.len();
                AVATAR_PALETTE[idx].to_owned()
            },
            str::to_owned,
        );

    let Some(ref store) = state.store else {
        return Ok(Json(json!({
            "user": {
                "id": id,
                "name": name,
                "avatarColor": avatar_color,
                "conversationCount": 0,
                "createdAt": 0,
                "updatedAt": 0,
            },
            "persistent": false,
        })));
    };
    let user = store
        .create_user(id, name, avatar_color)
        .await
        .map_err(|err| ApiError::bad_request(format!("failed creating user: {err}")))?;
    Ok(Json(json!({ "user": user, "persistent": true })))
}

/// `PATCH /v1/users/{id}` — updates a Studio user profile's display name or color.
pub async fn update_user(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<UpdateUserRequest>,
) -> Result<Json<Value>, ApiError> {
    validate_identifier(&id, "user id")?;
    let name = match req.name {
        Some(raw) => {
            let trimmed = raw.trim().to_owned();
            if trimmed.is_empty() || trimmed.len() > MAX_USER_NAME_BYTES {
                return Err(ApiError::bad_request(format!(
                    "user name must be 1..={MAX_USER_NAME_BYTES} bytes"
                )));
            }
            Some(trimmed)
        }
        None => None,
    };
    let avatar_color = match req.avatar_color {
        Some(raw) => {
            let trimmed = raw.trim().to_owned();
            if trimmed.is_empty() || trimmed.len() > MAX_COLOR_BYTES {
                return Err(ApiError::bad_request(format!(
                    "avatarColor must be 1..={MAX_COLOR_BYTES} bytes"
                )));
            }
            Some(trimmed)
        }
        None => None,
    };
    let Some(ref store) = state.store else {
        return Err(ApiError::not_found("user store is not persistent"));
    };
    let Some(user) = store
        .update_user(id, name, avatar_color)
        .await
        .map_err(|err| ApiError::internal(format!("failed updating user: {err}")))?
    else {
        return Err(ApiError::not_found("user not found"));
    };
    Ok(Json(json!({ "user": user, "persistent": true })))
}

/// `DELETE /v1/users/{id}` — deletes a non-default user profile and all its conversations.
pub async fn delete_user(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    validate_identifier(&id, "user id")?;
    if id == DEFAULT_USER_ID {
        return Err(ApiError::bad_request(
            "cannot delete the built-in default user",
        ));
    }
    let Some(ref store) = state.store else {
        return Ok(Json(json!({ "deleted": false, "persistent": false })));
    };
    let deleted = store
        .delete_user(id)
        .await
        .map_err(|err| ApiError::bad_request(format!("failed deleting user: {err}")))?;
    Ok(Json(json!({ "deleted": deleted, "persistent": true })))
}

/// `GET /v1/conversations` — lists saved conversations for the active user.
pub async fn list_conversations(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<UserQuery>,
) -> Result<Json<Value>, ApiError> {
    let user_id = resolve_user_id(&headers, &query)?;
    let Some(ref store) = state.store else {
        return Ok(Json(json!({
            "userId": user_id,
            "conversations": [],
            "persistent": false,
        })));
    };
    let conversations = store
        .list_conversations_for_user(&user_id)
        .await
        .map_err(|err| ApiError::internal(format!("failed loading conversations: {err}")))?;
    Ok(Json(json!({
        "userId": user_id,
        "conversations": conversations,
        "persistent": true,
    })))
}

/// `PUT /v1/conversations/{id}` — atomically inserts or updates a conversation for the active user.
pub async fn upsert_conversation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<UserQuery>,
    Path(id): Path<String>,
    Json(mut conv): Json<StoredConversation>,
) -> Result<Json<Value>, ApiError> {
    let user_id = resolve_user_id(&headers, &query)?;
    validate_identifier(&id, "conversation id")?;
    if conv.id != id {
        conv.id = id;
    }
    if conv.title.len() > MAX_TITLE_BYTES {
        return Err(ApiError::bad_request(format!(
            "title exceeds maximum length of {MAX_TITLE_BYTES} bytes"
        )));
    }
    if conv.model.is_empty() || conv.model.len() > MAX_MODEL_BYTES {
        return Err(ApiError::bad_request(format!(
            "model must be 1..={MAX_MODEL_BYTES} bytes"
        )));
    }
    if !matches!(conv.api_mode.as_str(), "anthropic" | "chat" | "responses") {
        return Err(ApiError::bad_request(
            "apiMode must be one of: anthropic, chat, responses",
        ));
    }
    let approx_bytes = serde_json::to_vec(&conv.messages)
        .map(|b| b.len())
        .unwrap_or(MAX_MESSAGES_JSON_BYTES + 1);
    if approx_bytes > MAX_MESSAGES_JSON_BYTES {
        return Err(ApiError::bad_request(format!(
            "conversation messages exceed maximum size of {MAX_MESSAGES_JSON_BYTES} bytes"
        )));
    }

    let Some(ref store) = state.store else {
        return Ok(Json(
            json!({ "ok": true, "userId": user_id, "persistent": false }),
        ));
    };
    store
        .upsert_conversation_for_user(&user_id, conv)
        .await
        .map_err(|err| ApiError::internal(format!("failed saving conversation: {err}")))?;
    Ok(Json(
        json!({ "ok": true, "userId": user_id, "persistent": true }),
    ))
}

/// `DELETE /v1/conversations/{id}` — deletes a conversation for the active user.
pub async fn delete_conversation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<UserQuery>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let user_id = resolve_user_id(&headers, &query)?;
    validate_identifier(&id, "conversation id")?;
    let Some(ref store) = state.store else {
        return Ok(Json(json!({ "deleted": false, "persistent": false })));
    };
    let deleted = store
        .delete_conversation_for_user(&user_id, id)
        .await
        .map_err(|err| ApiError::internal(format!("failed deleting conversation: {err}")))?;
    Ok(Json(
        json!({ "deleted": deleted, "userId": user_id, "persistent": true }),
    ))
}

/// `GET /v1/studio/settings` — returns persisted non-secret Web Studio settings for the active
/// user.
pub async fn get_studio_settings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<UserQuery>,
) -> Result<Json<Value>, ApiError> {
    let user_id = resolve_user_id(&headers, &query)?;
    let Some(ref store) = state.store else {
        return Ok(Json(
            json!({ "userId": user_id, "settings": null, "persistent": false }),
        ));
    };
    let settings = store
        .get_settings_for_user(&user_id)
        .await
        .map_err(|err| ApiError::internal(format!("failed loading studio settings: {err}")))?;
    Ok(Json(json!({
        "userId": user_id,
        "settings": settings,
        "persistent": true,
    })))
}

/// `PUT /v1/studio/settings` — saves non-secret Web Studio settings for the active user.
pub async fn put_studio_settings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<UserQuery>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let user_id = resolve_user_id(&headers, &query)?;
    if !body.is_object() {
        return Err(ApiError::bad_request(
            "settings payload must be a JSON object",
        ));
    }
    let approx_bytes = serde_json::to_vec(&body)
        .map(|b| b.len())
        .unwrap_or(MAX_SETTINGS_JSON_BYTES + 1);
    if approx_bytes > MAX_SETTINGS_JSON_BYTES {
        return Err(ApiError::bad_request(format!(
            "settings payload exceeds {MAX_SETTINGS_JSON_BYTES} bytes"
        )));
    }
    let Some(ref store) = state.store else {
        return Ok(Json(
            json!({ "ok": true, "userId": user_id, "persistent": false }),
        ));
    };
    store
        .put_settings_for_user(&user_id, body)
        .await
        .map_err(|err| ApiError::internal(format!("failed saving studio settings: {err}")))?;
    Ok(Json(
        json!({ "ok": true, "userId": user_id, "persistent": true }),
    ))
}
