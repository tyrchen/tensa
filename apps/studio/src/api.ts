import type {
  ApiMode,
  ChatItem,
  ChatSettings,
  Conversation,
  EngineHealth,
  MessageStats,
  ModelAliasInfo,
  ToolCallItem,
} from "./types";

function authHeaders(apiKey: string, userId?: string): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (apiKey.trim()) {
    headers["Authorization"] = `Bearer ${apiKey.trim()}`;
  }
  if (userId && userId.trim()) {
    headers["X-Tensa-User"] = userId.trim();
  }
  return headers;
}

export async function fetchHealth(): Promise<EngineHealth | null> {
  try {
    const res = await fetch("/health");
    if (!res.ok) return null;
    return (await res.json()) as EngineHealth;
  } catch {
    return null;
  }
}

const LEGACY_MODEL_ALIASES: Record<string, string> = {
  cascade3: "nemotron",
  "cascade-3": "nemotron",
  "nemotron-h": "nemotron",
  "gemma-4": "gemma4",
  "inkling-2": "inkling2",
};

/**
 * Resolves known legacy model aliases saved in older conversations (e.g. `cascade3` -> `nemotron`)
 * to the canonical model ID advertised by `/v1/models`.
 */
export function resolveCanonicalModelId(
  modelId: string,
  availableModels: ModelAliasInfo[],
): string {
  const trimmed = modelId.trim();
  if (!trimmed || availableModels.length === 0) return trimmed;
  if (availableModels.some((m) => m.id === trimmed)) return trimmed;
  const mapped = LEGACY_MODEL_ALIASES[trimmed.toLowerCase()];
  if (mapped && availableModels.some((m) => m.id === mapped)) {
    return mapped;
  }
  return trimmed;
}

export function isChatCapableModel(model: ModelAliasInfo): boolean {
  const family = model.tensa?.descriptor?.family ?? model.owned_by;
  if (
    family === "qwen4" ||
    family === "gemma4" ||
    family === "inkling2" ||
    family === "nemotron" ||
    family === "causal_lm" ||
    family === "tensa-lora"
  ) {
    return true;
  }
  const caps = model.tensa?.descriptor?.capabilities;
  if (Array.isArray(caps)) {
    return caps.includes("chat");
  }
  // Legacy standalone Qwen4 servers omit `tensa` metadata; treat entries without metadata as chat aliases.
  return !model.owned_by || model.owned_by === "qwen4-rs";
}

export async function fetchAllModels(apiKey = ""): Promise<ModelAliasInfo[]> {
  try {
    const res = await fetch("/v1/models", { headers: authHeaders(apiKey) });
    if (!res.ok) return [];
    const body = (await res.json()) as { data?: ModelAliasInfo[] };
    return Array.isArray(body.data) ? body.data : [];
  } catch {
    return [];
  }
}

export async function fetchModels(apiKey: string): Promise<ModelAliasInfo[]> {
  const res = await fetch("/v1/models", { headers: authHeaders(apiKey) });
  if (!res.ok) {
    throw new Error(`GET /v1/models failed (${res.status})`);
  }
  const body = (await res.json()) as { data?: ModelAliasInfo[] };
  const all = body.data ?? [];
  const chatOnly = all.filter(isChatCapableModel);
  return chatOnly.length > 0 ? chatOnly : all;
}

export async function fetchStateCount(apiKey: string): Promise<number> {
  try {
    const res = await fetch("/v1/state", { headers: authHeaders(apiKey) });
    if (!res.ok) return 0;
    const body = (await res.json()) as { states?: unknown[] };
    return body.states?.length ?? 0;
  } catch {
    return 0;
  }
}

export async function forkState(
  stateId: string,
  apiKey: string,
): Promise<string> {
  const res = await fetch("/v1/state/fork", {
    method: "POST",
    headers: authHeaders(apiKey),
    body: JSON.stringify({ state_id: stateId, count: 1 }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Fork failed (${res.status}): ${text}`);
  }
  const body = (await res.json()) as { forkedStateIds?: string[]; forked_state_ids?: string[] };
  const ids = body.forkedStateIds ?? body.forked_state_ids ?? [];
  if (!ids[0]) {
    throw new Error("Fork response did not include a forked state ID");
  }
  return ids[0];
}

export async function fetchConversationsFromDb(
  apiKey: string,
  userId = "default",
): Promise<{ conversations: Conversation[]; persistent: boolean } | null> {
  try {
    const res = await fetch("/v1/conversations", {
      headers: authHeaders(apiKey, userId),
    });
    if (!res.ok) return null;
    const body = (await res.json()) as {
      conversations?: Conversation[];
      persistent?: boolean;
    };
    return {
      conversations: Array.isArray(body.conversations)
        ? body.conversations
        : [],
      persistent: Boolean(body.persistent),
    };
  } catch {
    return null;
  }
}

export async function saveConversationToDb(
  conv: Conversation,
  apiKey: string,
  userId = "default",
): Promise<void> {
  try {
    await fetch(`/v1/conversations/${encodeURIComponent(conv.id)}`, {
      method: "PUT",
      headers: authHeaders(apiKey, userId),
      body: JSON.stringify({
        id: conv.id,
        userId,
        title: conv.title,
        model: conv.model,
        apiMode: conv.apiMode,
        messages: conv.messages,
        activeStateId: conv.activeStateId,
        stateEncodedMessageCount: conv.stateEncodedMessageCount,
        updatedAt: conv.updatedAt,
      }),
    });
  } catch {
    // Non-fatal: localStorage backup still holds state
  }
}

export async function deleteConversationFromDb(
  id: string,
  apiKey: string,
  userId = "default",
): Promise<void> {
  try {
    await fetch(`/v1/conversations/${encodeURIComponent(id)}`, {
      method: "DELETE",
      headers: authHeaders(apiKey, userId),
    });
  } catch {
    // Non-fatal
  }
}

export async function fetchStudioSettingsFromDb(
  apiKey: string,
  userId = "default",
): Promise<Partial<ChatSettings> | null> {
  try {
    const res = await fetch("/v1/studio/settings", {
      headers: authHeaders(apiKey, userId),
    });
    if (!res.ok) return null;
    const body = (await res.json()) as { settings?: Partial<ChatSettings> | null };
    return body.settings ?? null;
  } catch {
    return null;
  }
}

export async function saveStudioSettingsToDb(
  settings: ChatSettings,
  apiKey: string,
  userId = "default",
): Promise<void> {
  try {
    const { apiKey: _secret, ...persistable } = settings;
    void _secret;
    await fetch("/v1/studio/settings", {
      method: "PUT",
      headers: authHeaders(apiKey, userId),
      body: JSON.stringify(persistable),
    });
  } catch {
    // Non-fatal
  }
}

export interface StreamCallbacks {
  onContentDelta: (text: string) => void;
  onReasoningDelta: (text: string) => void;
  onToolCall: (tc: ToolCallItem) => void;
  onDone: (stats: MessageStats) => void;
}

export async function streamInference(args: {
  apiMode: ApiMode;
  model: string;
  history: ChatItem[];
  settings: ChatSettings;
  baseStateId?: string;
  stateEncodedMessageCount?: number;
  signal: AbortSignal;
  callbacks: StreamCallbacks;
}): Promise<void> {
  const {
    apiMode,
    model,
    history,
    settings,
    baseStateId,
    stateEncodedMessageCount,
    signal,
    callbacks,
  } = args;

  let parsedSchema: unknown | undefined;
  if (settings.jsonSchemaEnabled) {
    try {
      parsedSchema = JSON.parse(settings.jsonSchemaText);
    } catch (e) {
      throw new Error(
        `Invalid JSON Schema: ${e instanceof Error ? e.message : String(e)}`,
      );
    }
  }

  const isContinuation = Boolean(baseStateId);
  const rawSlice = isContinuation
    ? history.slice(stateEncodedMessageCount ?? Math.max(0, history.length - 1))
    : history;
  const parseDataImageUri = (
    dataUrl: string,
  ): { mediaType: string; data: string } | null => {
    const match = /^data:(image\/(?:png|jpeg|webp|gif));base64,(.+)$/i.exec(
      dataUrl.trim(),
    );
    if (!match) return null;
    return { mediaType: match[1].toLowerCase(), data: match[2] };
  };

  const effectiveMessages = rawSlice.filter(
    (m) =>
      !m.error &&
      (m.role === "user" ||
        m.content.length > 0 ||
        (m.images?.length ?? 0) > 0 ||
        Boolean(m.reasoning) ||
        (m.toolCalls?.length ?? 0) > 0),
  );

  // Clamp requested max_tokens so selecting 64K/128K in the UI never triggers
  // server-side `prompt + max_tokens > 131072` rejection.
  const estPromptChars =
    settings.systemPrompt.length +
    effectiveMessages.reduce(
      (sum, m) => sum + m.content.length + (m.reasoning?.length ?? 0) + 32,
      0,
    );
  const estPromptTokens = Math.ceil(estPromptChars / 2) + 512;
  const effectiveMaxTokens = Math.max(
    1024,
    Math.min(settings.maxTokens, Math.max(1024, 131072 - estPromptTokens)),
  );

  const parseSseJson = (raw: string): Record<string, unknown> => {
    try {
      return JSON.parse(raw) as Record<string, unknown>;
    } catch (err) {
      throw new Error(
        `Malformed SSE JSON frame: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

  const tStart = performance.now();
  let tFirstToken: number | null = null;
  let tThinkingStart: number | null = null;
  let tThinkingEnd: number | null = null;

  const markFirst = () => {
    if (tFirstToken === null) {
      tFirstToken = performance.now();
    }
  };

  if (apiMode === "anthropic") {
    const messages = effectiveMessages.map((m) => {
      if (m.role === "user" && (m.images?.length ?? 0) > 0) {
        const blocks: Array<Record<string, unknown>> = [];
        for (const img of m.images ?? []) {
          const parsed = parseDataImageUri(img);
          if (parsed) {
            blocks.push({
              type: "image",
              source: {
                type: "base64",
                media_type: parsed.mediaType,
                data: parsed.data,
              },
            });
          }
        }
        if (m.content) {
          blocks.push({ type: "text", text: m.content });
        }
        return { role: m.role, content: blocks };
      }
      if (
        m.role === "assistant" &&
        (Boolean(m.reasoning) || (m.toolCalls?.length ?? 0) > 0)
      ) {
        const blocks: Array<Record<string, unknown>> = [];
        if (m.reasoning) {
          blocks.push({ type: "thinking", thinking: m.reasoning });
        }
        if (m.content) {
          blocks.push({ type: "text", text: m.content });
        }
        if (m.toolCalls) {
          for (const tc of m.toolCalls) {
            let inputObj: unknown = {};
            try {
              inputObj = JSON.parse(tc.arguments);
            } catch {
              inputObj = { raw: tc.arguments };
            }
            blocks.push({
              type: "tool_use",
              id: tc.id,
              name: tc.name,
              input: inputObj,
            });
          }
        }
        return { role: m.role, content: blocks };
      }
      return {
        role: m.role,
        content: m.content,
      };
    });
    const payload: Record<string, unknown> = {
      model,
      messages,
      max_tokens: effectiveMaxTokens,
      temperature: settings.temperature,
      top_p: settings.topP,
      stream: true,
      save_state: settings.saveState,
    };
    if (!isContinuation && settings.systemPrompt.trim()) {
      payload.system = settings.systemPrompt.trim();
    }
    if (settings.reasoningEffort === "off") {
      payload.thinking = { type: "disabled" };
    } else if (settings.reasoningEffort !== "auto") {
      const budgetMap: Record<string, number> = {
        low: 2048,
        high: 8192,
        xhigh: 16384,
      };
      payload.thinking = {
        type: "enabled",
        budget_tokens: budgetMap[settings.reasoningEffort] ?? 4096,
      };
    }
    if (parsedSchema) {
      payload.output_config = {
        format: { type: "json_schema", schema: parsedSchema },
      };
    }
    if (baseStateId) {
      payload.state_id = baseStateId;
    }

    const headers: Record<string, string> = {
      ...authHeaders(settings.apiKey),
      "anthropic-version": "2023-06-01",
    };
    if (settings.apiKey.trim()) {
      headers["x-api-key"] = settings.apiKey.trim();
    }

    const res = await fetch("/v1/messages", {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      throw new Error(await extractErrorMessage(res));
    }

    let promptTokens = 0;
    let cachedTokens = 0;
    let completionTokens = 0;
    let finishReason: string | undefined;
    let savedStateId: string | undefined;
    let sawTerminalEvent = false;
    const activeTools = new Map<number, { id: string; name: string; json: string }>();

    await consumeSse(res, (evName, data) => {
      if (data === "[DONE]") {
        sawTerminalEvent = true;
        return;
      }
      const ev = parseSseJson(data);
      const kind = (ev.type as string) || evName;

      if (kind === "error") {
        const err = ev.error as { message?: string } | undefined;
        throw new Error(err?.message ?? "Anthropic stream error");
      } else if (kind === "message_stop") {
        sawTerminalEvent = true;
      } else if (kind === "message_start") {
        const msg = ev.message as
          | { usage?: { input_tokens?: number; cache_read_input_tokens?: number } }
          | undefined;
        promptTokens = msg?.usage?.input_tokens ?? promptTokens;
        cachedTokens = msg?.usage?.cache_read_input_tokens ?? cachedTokens;
      } else if (kind === "content_block_start") {
        const idx = typeof ev.index === "number" ? ev.index : 0;
        const cb = ev.content_block as
          | { type?: string; id?: string; name?: string }
          | undefined;
        if (cb?.type === "tool_use" && cb.name) {
          activeTools.set(idx, {
            id: cb.id ?? `toolu_${Date.now()}`,
            name: cb.name,
            json: "",
          });
        }
      } else if (kind === "content_block_delta") {
        const idx = typeof ev.index === "number" ? ev.index : 0;
        const delta = ev.delta as
          | {
              type?: string;
              text?: string;
              thinking?: string;
              partial_json?: string;
            }
          | undefined;
        if (delta?.type === "thinking_delta" && delta.thinking) {
          markFirst();
          if (tThinkingStart === null) tThinkingStart = performance.now();
          callbacks.onReasoningDelta(delta.thinking);
        } else if (delta?.type === "text_delta" && delta.text) {
          markFirst();
          if (tThinkingStart !== null && tThinkingEnd === null) {
            tThinkingEnd = performance.now();
          }
          callbacks.onContentDelta(delta.text);
        } else if (delta?.type === "input_json_delta" && delta.partial_json) {
          markFirst();
          const tool = activeTools.get(idx);
          if (tool) tool.json += delta.partial_json;
        }
      } else if (kind === "content_block_stop") {
        const idx = typeof ev.index === "number" ? ev.index : 0;
        const tool = activeTools.get(idx);
        if (tool) {
          callbacks.onToolCall({
            id: tool.id,
            name: tool.name,
            arguments: tool.json || "{}",
          });
          activeTools.delete(idx);
        }
      } else if (kind === "message_delta") {
        sawTerminalEvent = true;
        const delta = ev.delta as { stop_reason?: string } | undefined;
        if (delta?.stop_reason) finishReason = delta.stop_reason;
        const usage = ev.usage as
          | {
              input_tokens?: number;
              output_tokens?: number;
              cache_read_input_tokens?: number;
            }
          | undefined;
        if (usage) {
          promptTokens = usage.input_tokens ?? promptTokens;
          completionTokens = usage.output_tokens ?? completionTokens;
          cachedTokens = usage.cache_read_input_tokens ?? cachedTokens;
        }
        if (typeof ev.state_id === "string") {
          savedStateId = ev.state_id;
        }
      }
    });

    if (!sawTerminalEvent && !signal.aborted) {
      throw new Error("Stream terminated unexpectedly before message completion");
    }

    const tEnd = performance.now();
    const ttftMs = (tFirstToken ?? tEnd) - tStart;
    const decodeSecs = Math.max((tEnd - (tFirstToken ?? tStart)) / 1000, 1e-4);
    const tokPerSec =
      completionTokens > 1
        ? (completionTokens - 1) / decodeSecs
        : completionTokens / Math.max((tEnd - tStart) / 1000, 1e-4);

    callbacks.onDone({
      ttftMs,
      tokPerSec,
      promptTokens,
      cachedTokens,
      completionTokens,
      thinkingDurationMs:
        tThinkingStart !== null
          ? (tThinkingEnd ?? tEnd) - tThinkingStart
          : undefined,
      finishReason,
      stateId: savedStateId,
    });
    return;
  }

  if (apiMode === "chat") {
    const messages: Array<Record<string, unknown>> = [];
    if (!isContinuation && settings.systemPrompt.trim()) {
      messages.push({ role: "system", content: settings.systemPrompt.trim() });
    }
    for (const m of effectiveMessages) {
      let content: unknown = m.content;
      if (m.role === "user" && (m.images?.length ?? 0) > 0) {
        const parts: Array<Record<string, unknown>> = [];
        for (const img of m.images ?? []) {
          parts.push({ type: "image_url", image_url: { url: img } });
        }
        if (m.content) {
          parts.push({ type: "text", text: m.content });
        }
        content = parts;
      }
      const entry: Record<string, unknown> = {
        role: m.role,
        content,
      };
      if (m.role === "assistant" && m.reasoning) {
        entry.reasoning_content = m.reasoning;
      }
      messages.push(entry);
    }

    const payload: Record<string, unknown> = {
      model,
      messages,
      temperature: settings.temperature,
      top_p: settings.topP,
      max_tokens: effectiveMaxTokens,
      presence_penalty: settings.presencePenalty,
      frequency_penalty: settings.frequencyPenalty,
      stream: true,
      stream_options: { include_usage: true },
      save_state: settings.saveState,
    };
    if (settings.reasoningEffort !== "auto") {
      payload.reasoning_effort = settings.reasoningEffort;
    }
    if (parsedSchema) {
      payload.response_format = {
        type: "json_schema",
        json_schema: { name: "custom_output", schema: parsedSchema },
      };
    }
    if (baseStateId) {
      payload.state_id = baseStateId;
    }

    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: authHeaders(settings.apiKey),
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      throw new Error(await extractErrorMessage(res));
    }

    let promptTokens = 0;
    let cachedTokens = 0;
    let completionTokens = 0;
    let finishReason: string | undefined;
    let savedStateId: string | undefined;
    let sawTerminalEvent = false;

    await consumeSse(res, (_evName, data) => {
      if (data === "[DONE]") {
        sawTerminalEvent = true;
        return;
      }
      const chunk = parseSseJson(data) as {
        error?: { message?: string };
        choices?: Array<{
          delta?: {
            content?: string;
            reasoning_content?: string;
            tool_calls?: Array<{
              id?: string;
              function?: { name?: string; arguments?: string };
            }>;
          };
          finish_reason?: string | null;
        }>;
        usage?: {
          prompt_tokens?: number;
          completion_tokens?: number;
          prompt_tokens_details?: { cached_tokens?: number };
        };
        state_id?: string;
      };

      if (chunk.error?.message) {
        throw new Error(chunk.error.message);
      }
      if (chunk.state_id) {
        savedStateId = chunk.state_id;
      }
      if (chunk.usage) {
        promptTokens = chunk.usage.prompt_tokens ?? promptTokens;
        completionTokens = chunk.usage.completion_tokens ?? completionTokens;
        cachedTokens =
          chunk.usage.prompt_tokens_details?.cached_tokens ?? cachedTokens;
      }
      const choice = chunk.choices?.[0];
      if (!choice) return;
      if (choice.finish_reason) {
        finishReason = choice.finish_reason;
        sawTerminalEvent = true;
      }
      const delta = choice.delta;
      if (!delta) return;
      if (delta.reasoning_content) {
        markFirst();
        if (tThinkingStart === null) tThinkingStart = performance.now();
        callbacks.onReasoningDelta(delta.reasoning_content);
      }
      if (delta.content) {
        markFirst();
        if (tThinkingStart !== null && tThinkingEnd === null) {
          tThinkingEnd = performance.now();
        }
        callbacks.onContentDelta(delta.content);
      }
      if (delta.tool_calls) {
        markFirst();
        for (const tc of delta.tool_calls) {
          if (tc.function?.name) {
            callbacks.onToolCall({
              id: tc.id ?? `call_${Date.now()}`,
              name: tc.function.name,
              arguments: tc.function.arguments ?? "{}",
            });
          }
        }
      }
    });

    if (!sawTerminalEvent && !signal.aborted) {
      throw new Error("Stream terminated unexpectedly before completion");
    }

    const tEnd = performance.now();
    const ttftMs = (tFirstToken ?? tEnd) - tStart;
    const decodeSecs = Math.max((tEnd - (tFirstToken ?? tStart)) / 1000, 1e-4);
    const tokPerSec =
      completionTokens > 1
        ? (completionTokens - 1) / decodeSecs
        : completionTokens / Math.max((tEnd - tStart) / 1000, 1e-4);

    callbacks.onDone({
      ttftMs,
      tokPerSec,
      promptTokens,
      cachedTokens,
      completionTokens,
      thinkingDurationMs:
        tThinkingStart !== null
          ? (tThinkingEnd ?? tEnd) - tThinkingStart
          : undefined,
      finishReason,
      stateId: savedStateId,
    });
    return;
  }

  // OpenAI Responses API (`/v1/responses`)
  const inputItems = effectiveMessages.map((m) => {
    if (m.role === "user" && (m.images?.length ?? 0) > 0) {
      const parts: Array<Record<string, unknown>> = [];
      for (const img of m.images ?? []) {
        parts.push({ type: "input_image", image_url: img });
      }
      if (m.content) {
        parts.push({ type: "input_text", text: m.content });
      }
      return {
        type: "message",
        role: m.role,
        content: parts,
      };
    }
    return {
      type: "message",
      role: m.role,
      content: m.content,
    };
  });
  const payload: Record<string, unknown> = {
    model,
    input: inputItems,
    temperature: settings.temperature,
    top_p: settings.topP,
    max_output_tokens: effectiveMaxTokens,
    presence_penalty: settings.presencePenalty,
    frequency_penalty: settings.frequencyPenalty,
    stream: true,
    store: true,
  };
  if (!isContinuation && settings.systemPrompt.trim()) {
    payload.instructions = settings.systemPrompt.trim();
  }
  if (settings.reasoningEffort !== "auto") {
    payload.reasoning = { effort: settings.reasoningEffort };
  }
  if (parsedSchema) {
    payload.text = {
      format: {
        type: "json_schema",
        name: "custom_output",
        schema: parsedSchema,
      },
    };
  }
  if (baseStateId) {
    payload.previous_response_id = baseStateId;
  }

  const res = await fetch("/v1/responses", {
    method: "POST",
    headers: authHeaders(settings.apiKey),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }

  let promptTokens = 0;
  let cachedTokens = 0;
  let completionTokens = 0;
  let finishReason: string | undefined;
  let responseId: string | undefined;
  let savedStateId: string | undefined;
  let sawTerminalEvent = false;

  await consumeSse(res, (evName, data) => {
    if (data === "[DONE]") {
      sawTerminalEvent = true;
      return;
    }
    const body = parseSseJson(data);
    const type = (body.type as string) || evName;

    if (
      type === "response.reasoning_text.delta" ||
      type === "response.reasoning_summary_text.delta"
    ) {
      markFirst();
      if (tThinkingStart === null) tThinkingStart = performance.now();
      if (typeof body.delta === "string") {
        callbacks.onReasoningDelta(body.delta);
      }
    } else if (type === "response.output_text.delta") {
      markFirst();
      if (tThinkingStart !== null && tThinkingEnd === null) {
        tThinkingEnd = performance.now();
      }
      if (typeof body.delta === "string") {
        callbacks.onContentDelta(body.delta);
      }
    } else if (type === "response.output_item.done") {
      const item = body.item as
        | { type?: string; call_id?: string; name?: string; arguments?: string }
        | undefined;
      if (item?.type === "function_call" && item.name) {
        callbacks.onToolCall({
          id: item.call_id ?? `fc_${Date.now()}`,
          name: item.name,
          arguments: item.arguments ?? "{}",
        });
      }
    } else if (type === "response.completed" || type === "response.incomplete") {
      sawTerminalEvent = true;
      const r = body.response as
        | {
            id?: string;
            status?: string;
            state_id?: string;
            usage?: {
              input_tokens?: number;
              output_tokens?: number;
              input_tokens_details?: { cached_tokens?: number };
            };
          }
        | undefined;
      responseId = r?.id;
      savedStateId = r?.state_id;
      finishReason = r?.status;
      promptTokens = r?.usage?.input_tokens ?? promptTokens;
      completionTokens = r?.usage?.output_tokens ?? completionTokens;
      cachedTokens = r?.usage?.input_tokens_details?.cached_tokens ?? cachedTokens;
    } else if (type === "response.failed" || type === "error") {
      const r = body.response as
        | { error?: { message?: string } }
        | undefined;
      const topErr = body.error as { message?: string } | undefined;
      throw new Error(r?.error?.message ?? topErr?.message ?? "Response failed");
    }
  });

  if (!sawTerminalEvent && !signal.aborted) {
    throw new Error("Response stream terminated unexpectedly before completion");
  }

  const tEnd = performance.now();
  const ttftMs = (tFirstToken ?? tEnd) - tStart;
  const decodeSecs = Math.max((tEnd - (tFirstToken ?? tStart)) / 1000, 1e-4);
  const tokPerSec =
    completionTokens > 1
      ? (completionTokens - 1) / decodeSecs
      : completionTokens / Math.max((tEnd - tStart) / 1000, 1e-4);

  callbacks.onDone({
    ttftMs,
    tokPerSec,
    promptTokens,
    cachedTokens,
    completionTokens,
    thinkingDurationMs:
      tThinkingStart !== null
        ? (tThinkingEnd ?? tEnd) - tThinkingStart
        : undefined,
    finishReason,
    stateId: savedStateId,
    responseId,
  });
}

async function extractErrorMessage(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as {
      error?: { message?: string } | string;
      message?: string;
    };
    if (typeof body.error === "string" && body.error) {
      return `${res.status}: ${body.error}`;
    }
    if (typeof body.error === "object" && body.error?.message) {
      return `${res.status}: ${body.error.message}`;
    }
    if (typeof body.message === "string" && body.message) {
      return `${res.status}: ${body.message}`;
    }
  } catch {
    // fall through
  }
  return `HTTP ${res.status} ${res.statusText}`;
}

export interface ImageLoraSpec {
  path: string;
  scale: number;
}

export interface ImageGenerationRequest {
  model?: string;
  prompt: string;
  negative_prompt?: string;
  size: string;
  n?: number;
  steps?: number;
  guidance_scale?: number;
  cfg_rescale?: number;
  seed?: number;
  loras?: ImageLoraSpec[];
  response_format?: "b64_json" | "job";
}

export interface ImageGenerationDatum {
  b64_json: string;
  seed?: number;
}

export interface ImageGenerationResponse {
  created: number;
  model: string;
  engine?: string;
  activeLoras?: number | string[];
  data: ImageGenerationDatum[];
}

export async function generateImages(
  request: ImageGenerationRequest,
  apiKey = "",
  signal?: AbortSignal,
): Promise<ImageGenerationResponse> {
  const res = await fetch("/v1/images/generations", {
    method: "POST",
    headers: authHeaders(apiKey),
    body: JSON.stringify(request),
    signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as ImageGenerationResponse;
}

export interface EmbeddingsApiRequest {
  model?: string;
  input: string | string[];
  dimensions?: number;
  encoding_format?: "float" | "base64";
  task?: string;
  normalize?: boolean;
}

export interface EmbeddingDataEntry {
  object: "embedding";
  index: number;
  embedding: number[];
}

export interface EmbeddingsApiResponse {
  object: "list";
  model: string;
  data: EmbeddingDataEntry[];
  usage: {
    prompt_tokens: number;
    total_tokens: number;
  };
}

export async function createEmbeddings(
  request: EmbeddingsApiRequest,
  apiKey = "",
  signal?: AbortSignal,
): Promise<EmbeddingsApiResponse> {
  const res = await fetch("/v1/embeddings", {
    method: "POST",
    headers: authHeaders(apiKey),
    body: JSON.stringify(request),
    signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as EmbeddingsApiResponse;
}

export interface RerankApiRequest {
  model?: string;
  query: string;
  documents: string[];
  top_n?: number;
  return_documents?: boolean;
  instruction?: string;
}

export interface RerankResultEntry {
  index: number;
  relevance_score: number;
  document?: { text: string };
}

export interface RerankApiResponse {
  id: string;
  model: string;
  results: RerankResultEntry[];
  usage: {
    total_tokens: number;
  };
}

export async function rerankDocuments(
  request: RerankApiRequest,
  apiKey = "",
  signal?: AbortSignal,
): Promise<RerankApiResponse> {
  const res = await fetch("/v1/rerank", {
    method: "POST",
    headers: authHeaders(apiKey),
    body: JSON.stringify(request),
    signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as RerankApiResponse;
}

async function consumeSse(
  res: Response,
  onEvent: (eventName: string, data: string) => void,
): Promise<void> {
  const reader = res.body?.getReader();
  if (!reader) return;

  const decoder = new TextDecoder();
  let buffer = "";
  let currentEvent = "message";
  let dataLines: string[] = [];

  const flushEvent = () => {
    if (dataLines.length > 0) {
      const payload = dataLines.join("\n");
      const ev = currentEvent;
      dataLines = [];
      currentEvent = "message";
      if (payload) {
        onEvent(ev, payload);
      }
    } else {
      currentEvent = "message";
    }
  };

  const processLine = (rawLine: string) => {
    const line = rawLine.replace(/\r$/, "");
    if (line === "") {
      flushEvent();
      return;
    }
    if (line.startsWith(":")) {
      return;
    }
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const value = line.slice(5);
      dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let nlIdx: number;
      while ((nlIdx = buffer.indexOf("\n")) !== -1) {
        processLine(buffer.slice(0, nlIdx));
        buffer = buffer.slice(nlIdx + 1);
      }
    }
    // Flush any remaining multi-byte UTF-8 tail and final event lacking a trailing newline.
    buffer += decoder.decode();
    if (buffer.length > 0) {
      for (const line of buffer.split("\n")) {
        processLine(line);
      }
    }
    flushEvent();
  } finally {
    reader.releaseLock();
  }
}
