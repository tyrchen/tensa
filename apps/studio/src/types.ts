export type ApiMode = "anthropic" | "chat" | "responses";

export type ReasoningEffortChoice = "auto" | "off" | "low" | "high" | "xhigh";

export interface ModelAliasInfo {
  id: string;
  owned_by?: string;
  description?: string;
  reasoning_effort?: string;
  tensa?: {
    descriptor?: {
      family?: string;
      capabilities?: string[];
    };
  };
}

export interface EngineHealth {
  status: string;
  version: string;
  engine?: {
    chipBrand: string;
    naxVerified: boolean;
    mtpAvailable: boolean;
    mtpDraftDepth: number;
    numLayers: number;
    vocabSize: number;
  };
  models?: string[];
}

export interface MessageStats {
  ttftMs: number;
  tokPerSec: number;
  promptTokens: number;
  cachedTokens: number;
  completionTokens: number;
  thinkingDurationMs?: number;
  finishReason?: string;
  stateId?: string;
  responseId?: string;
}

export interface ToolCallItem {
  id: string;
  name: string;
  arguments: string;
}

export interface ChatItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  images?: string[];
  reasoning?: string;
  toolCalls?: ToolCallItem[];
  stats?: MessageStats;
  error?: string;
  createdAt: number;
}

export interface Conversation {
  id: string;
  title: string;
  model: string;
  apiMode: ApiMode;
  messages: ChatItem[];
  /** Optional `/v1/state/fork` or `previous_response_id` handle pinned to this branch. */
  activeStateId?: string;
  /** Number of messages already encoded inside `activeStateId`. */
  stateEncodedMessageCount?: number;
  updatedAt: number;
}

export interface ChatSettings {
  systemPrompt: string;
  temperature: number;
  topP: number;
  maxTokens: number;
  reasoningEffort: ReasoningEffortChoice;
  presencePenalty: number;
  frequencyPenalty: number;
  jsonSchemaEnabled: boolean;
  jsonSchemaText: string;
  saveState: boolean;
  apiKey: string;
}

export const DEFAULT_JSON_SCHEMA = JSON.stringify(
  {
    type: "object",
    properties: {
      summary: { type: "string" },
      points: {
        type: "array",
        items: { type: "string" },
      },
      confidence: { type: "number" },
    },
    required: ["summary", "points", "confidence"],
    additionalProperties: false,
  },
  null,
  2,
);

export const DEFAULT_SETTINGS: ChatSettings = {
  systemPrompt: "",
  temperature: 0.2,
  topP: 0.9,
  maxTokens: 32768,
  reasoningEffort: "auto",
  presencePenalty: 0.0,
  frequencyPenalty: 0.0,
  jsonSchemaEnabled: false,
  jsonSchemaText: DEFAULT_JSON_SCHEMA,
  saveState: false,
  apiKey: "",
};
