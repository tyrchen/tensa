export type ModelCapability =
  | "chat"
  | "tts"
  | "asr"
  | "music"
  | "video"
  | "image"
  | "svg"
  | "embed"
  | "rerank"
  | "turnDetection"
  | "realtime"
  | "decide";
export type ModelState = "unloaded" | "loading" | "ready" | "unloading";

export interface StudioPanelDescriptor {
  id: string;
  label: string;
  icon: string;
  routePath: string;
  order: number;
}

export interface RuntimeStatus {
  deviceName: string;
  backend: string;
  metalTier?: string;
  recommendedMaxWorkingSetBytes: number;
  memoryBudgetBytes: number;
  deviceAllocatedBytes: number;
  trackedModelBytes: number;
  loadedModels: number;
  registeredModels: number;
  systemAvailableBytes?: number;
  systemWiredBytes?: number;
  memoryPressure?: "normal" | "warning" | "critical" | string;
  effectiveBudgetBytes?: number;
  capabilities?: string[];
  studioPanels?: StudioPanelDescriptor[];
}

export interface ModelDescriptor {
  id: string;
  family: string;
  capabilities: ModelCapability[];
  estimatedBytes: number;
  sourcePath?: string;
  defaultKeepAliveS?: number;
}

export interface ModelSnapshot {
  descriptor: ModelDescriptor;
  state: ModelState;
  allocatedBytes: number;
  activeLeases: number;
  pinned: boolean;
  keepAliveS?: number;
  idleSeconds?: number;
  loadedAtUnixS?: number;
  loadCount?: number;
  loadingStartedAtUnixMs?: number;
  runtimeMetadata?: Record<string, string>;
}

export type RuntimeEventPayload =
  | {
      type: "modelLoading";
      modelId: string;
      estimatedBytes: number;
      firstLoad?: boolean;
      startedAtUnixMs?: number;
    }
  | {
      type: "modelLoaded";
      modelId: string;
      allocatedBytes: number;
      deviceAllocatedBytes: number;
      firstLoad?: boolean;
      elapsedMs?: number;
    }
  | {
      type: "modelUnloaded";
      modelId: string;
      reason: string;
      deviceAllocatedBytes: number;
    }
  | {
      type: "modelLoadFailed";
      modelId: string;
      reason: string;
      firstLoad?: boolean;
      elapsedMs?: number;
    };

export interface JobRecord {
  id: string;
  capability: ModelCapability;
  modelId: string;
  state: "queued" | "loading_model" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  stage: string;
  artifactId?: string;
  error?: string;
  metadata?: Record<string, unknown>;
  createdAtUnixS?: number;
  updatedAtUnixS?: number;
}

export interface HistoryEntry {
  id: string;
  capability: ModelCapability;
  modelId: string;
  mimeType: string;
  extension: string;
  sizeBytes: number;
  title: string;
  metadata?: Record<string, unknown>;
  createdAtUnixS: number;
  url: string;
}

export interface StudioUser {
  id: string;
  name: string;
  avatarColor: string;
  conversationCount: number;
  createdAt: number;
  updatedAt: number;
}

export interface HybridStateEntry {
  id: string;
  token_count?: number;
  bytes?: number;
  created_at?: number;
  last_used_at?: number;
}

export async function fetchRuntimeStatus(): Promise<RuntimeStatus | null> {
  try {
    const resp = await fetch("/v1/runtime/status");
    if (!resp.ok) return null;
    return (await resp.json()) as RuntimeStatus;
  } catch {
    return null;
  }
}

export async function fetchRuntimeModels(): Promise<ModelSnapshot[]> {
  try {
    const resp = await fetch("/v1/runtime/models");
    if (!resp.ok) return [];
    const data = (await resp.json()) as { models?: ModelSnapshot[] };
    return data.models ?? [];
  } catch {
    return [];
  }
}

export async function fetchJobs(): Promise<JobRecord[]> {
  try {
    const resp = await fetch("/v1/jobs");
    if (!resp.ok) return [];
    const data = (await resp.json()) as { jobs?: JobRecord[] };
    return data.jobs ?? [];
  } catch {
    return [];
  }
}

export async function fetchHistory(
  capability?: ModelCapability,
  limit = 50,
): Promise<HistoryEntry[]> {
  try {
    const params = new URLSearchParams();
    if (capability) params.set("capability", capability);
    params.set("limit", String(limit));
    const resp = await fetch(`/v1/history?${params.toString()}`);
    if (!resp.ok) return [];
    const data = (await resp.json()) as { items?: HistoryEntry[] };
    return data.items ?? [];
  } catch {
    return [];
  }
}

export async function fetchArtifactMeta(id: string): Promise<HistoryEntry | null> {
  try {
    const resp = await fetch(`/v1/artifacts/${encodeURIComponent(id)}/meta`);
    if (!resp.ok) return null;
    return (await resp.json()) as HistoryEntry;
  } catch {
    return null;
  }
}

export async function deleteArtifact(id: string): Promise<void> {
  const resp = await fetch(`/v1/artifacts/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (!resp.ok && resp.status !== 404) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
}

export async function loadRuntimeModel(
  modelId: string,
  pin = false,
  keepAliveS?: number,
): Promise<void> {
  const payload: Record<string, unknown> = { modelId, pin };
  if (keepAliveS !== undefined) payload.keepAliveS = keepAliveS;
  const resp = await fetch("/v1/runtime/models/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
}

export async function unloadRuntimeModel(modelId?: string, all = false): Promise<void> {
  const resp = await fetch("/v1/runtime/models/unload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ modelId, all }),
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
}

export async function cancelRuntimeJob(jobId: string): Promise<void> {
  await fetch(`/v1/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export async function fetchHybridStates(apiKey?: string): Promise<HybridStateEntry[]> {
  try {
    const headers: Record<string, string> = {};
    if (apiKey?.trim()) headers.Authorization = `Bearer ${apiKey.trim()}`;
    const resp = await fetch("/v1/state", { headers });
    if (!resp.ok) return [];
    const data = (await resp.json()) as { states?: HybridStateEntry[]; data?: HybridStateEntry[] };
    return data.states ?? data.data ?? [];
  } catch {
    return [];
  }
}

export async function deleteHybridState(id: string, apiKey?: string): Promise<void> {
  const headers: Record<string, string> = {};
  if (apiKey?.trim()) headers.Authorization = `Bearer ${apiKey.trim()}`;
  await fetch(`/v1/state/${encodeURIComponent(id)}`, { method: "DELETE", headers });
}

export function isTerminalJobState(state: JobRecord["state"]): boolean {
  return state === "completed" || state === "failed" || state === "cancelled";
}

/**
 * Subscribes to live server-sent events for an async job (`/v1/jobs/{id}/events`), with automatic
 * cleanup once the job reaches a terminal state and fallback single fetch on reconnect error.
 */
export function subscribeJobEvents(
  jobId: string,
  onUpdate: (job: JobRecord) => void,
  onError?: (err: string) => void,
): () => void {
  let closed = false;
  const es = new EventSource(`/v1/jobs/${encodeURIComponent(jobId)}/events`);

  const handleJob = (ev: MessageEvent<string>) => {
    if (closed) return;
    try {
      const job = JSON.parse(ev.data) as JobRecord;
      onUpdate(job);
      if (isTerminalJobState(job.state)) {
        closed = true;
        es.close();
      }
    } catch {
      // Ignore malformed SSE frame.
    }
  };

  es.addEventListener("job", handleJob as EventListener);
  es.onerror = () => {
    if (closed) return;
    // Verify current state once in case server closed cleanly right after terminal frame.
    void fetch(`/v1/jobs/${encodeURIComponent(jobId)}`)
      .then(async (r) => {
        if (!r.ok) return;
        const job = (await r.json()) as JobRecord;
        if (!closed) {
          onUpdate(job);
          if (isTerminalJobState(job.state)) {
            closed = true;
            es.close();
          }
        }
      })
      .catch(() => {
        if (!closed) onError?.("Lost connection to job event stream");
      });
  };

  return () => {
    closed = true;
    es.close();
  };
}

// ---------------------------------------------------------------------------
// Multi-user profile API (`/v1/users`)
// ---------------------------------------------------------------------------

export async function fetchUsers(apiKey?: string): Promise<StudioUser[]> {
  try {
    const headers: Record<string, string> = {};
    if (apiKey?.trim()) headers.Authorization = `Bearer ${apiKey.trim()}`;
    const resp = await fetch("/v1/users", { headers });
    if (!resp.ok) return [];
    const data = (await resp.json()) as { users?: StudioUser[] };
    return data.users ?? [];
  } catch {
    return [];
  }
}

export async function createStudioUser(
  name: string,
  avatarColor?: string,
  apiKey?: string,
): Promise<StudioUser> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey?.trim()) headers.Authorization = `Bearer ${apiKey.trim()}`;
  const resp = await fetch("/v1/users", {
    method: "POST",
    headers,
    body: JSON.stringify({ name, avatarColor }),
  });
  const data = (await resp.json().catch(() => ({}))) as {
    user?: StudioUser;
    error?: { message?: string } | string;
  };
  if (!resp.ok || !data.user) {
    const msg = typeof data.error === "string" ? data.error : data.error?.message;
    throw new Error(msg || `HTTP ${resp.status}`);
  }
  return data.user;
}

export async function updateStudioUser(
  id: string,
  patch: { name?: string; avatarColor?: string },
  apiKey?: string,
): Promise<StudioUser> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey?.trim()) headers.Authorization = `Bearer ${apiKey.trim()}`;
  const resp = await fetch(`/v1/users/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers,
    body: JSON.stringify(patch),
  });
  const data = (await resp.json().catch(() => ({}))) as {
    user?: StudioUser;
    error?: { message?: string } | string;
  };
  if (!resp.ok || !data.user) {
    const msg = typeof data.error === "string" ? data.error : data.error?.message;
    throw new Error(msg || `HTTP ${resp.status}`);
  }
  return data.user;
}

export async function deleteStudioUser(id: string, apiKey?: string): Promise<void> {
  const headers: Record<string, string> = {};
  if (apiKey?.trim()) headers.Authorization = `Bearer ${apiKey.trim()}`;
  const resp = await fetch(`/v1/users/${encodeURIComponent(id)}`, {
    method: "DELETE",
    headers,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
}

export function formatBytes(bytes: number): string {
  const gib = 1024 ** 3;
  if (bytes >= gib) return `${(bytes / gib).toFixed(2)} GiB`;
  const mib = 1024 ** 2;
  if (bytes >= mib) return `${(bytes / mib).toFixed(1)} MiB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KiB`;
}

export function formatTimeAgo(unixSeconds?: number): string {
  if (!unixSeconds) return "";
  const diff = Math.max(0, Math.floor(Date.now() / 1000) - unixSeconds);
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

export function utf8ByteLength(str: string): number {
  return new TextEncoder().encode(str).length;
}
