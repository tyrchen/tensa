export interface TrainSessionInfo {
  sessionId: string;
  modelPath: string;
  modelType: string;
  device: string;
  numLayers: number;
  hiddenSize: number;
  vocabSize: number;
  trainableParams: number;
  baseMemoryBytes: number;
  trainerMemoryBytes: number;
  step: number;
  accumulatedMicroBatches: number;
  lastSeq?: number;
  snapshots: string[];
  createdAtUnixS: number;
}

export interface TrainSessionsResponse {
  sessions: TrainSessionInfo[];
  maxSessions: number;
}

export interface CreateTrainSessionPayload {
  model: string;
  quant: "q4" | "q8" | "bf16";
  rank: number;
  loraPlus: number;
  optim8bit: boolean;
}

export interface TrainEventRecord {
  sessionId: string;
  kind: string;
  step: number;
  timestampMs: number;
  data: Record<string, unknown>;
}

export interface ForwardBackwardResult {
  totalLoss: number;
  meanNll: number;
  supervisedTokens: number;
  accumulatedMicroBatches: number;
  replayed: boolean;
}

export interface OptimStepResult {
  step: number;
  lr: number;
  gradNorm: number;
  gradScale: number;
  replayed: boolean;
}

export interface SampledCompletion {
  promptIndex: number;
  promptIds: number[];
  completionIds: number[];
  samplingLogprobs: number[];
  entropies: number[];
  finishedEos: boolean;
  text?: string;
}

export interface SampleResult {
  weights: string;
  completions: SampledCompletion[];
}

export interface TrainRunRecord {
  runId: string;
  mode: string;
  target: string;
  model: string;
  quant: string;
  rank: number;
  status: string;
  outDir: string;
  metricsJson: string;
  startedAt: number;
  finishedAt?: number;
}

async function readErrorMessage(resp: Response): Promise<string> {
  try {
    const body = (await resp.json()) as {
      error?: { message?: string } | string;
      message?: string;
    };
    if (typeof body.error === "string") return body.error;
    if (body.error?.message) return body.error.message;
    if (body.message) return body.message;
  } catch {
    // ignore JSON decode errors
  }
  return `HTTP ${resp.status} ${resp.statusText}`;
}

export async function fetchTrainSessions(): Promise<TrainSessionsResponse> {
  const resp = await fetch("/v1/train/sessions");
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainSessionsResponse;
}

export async function createTrainSession(
  payload: CreateTrainSessionPayload,
): Promise<TrainSessionInfo> {
  const resp = await fetch("/v1/train/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainSessionInfo;
}

export async function deleteTrainSession(sessionId: string): Promise<void> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
}

export async function runForwardBackward(
  sessionId: string,
  prompt: string,
  completion: string,
): Promise<ForwardBackwardResult> {
  const resp = await fetch(
    `/v1/train/sessions/${encodeURIComponent(sessionId)}/forward_backward`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        examples: [{ prompt, completion }],
        loss: { type: "cross_entropy" },
        zeroGrad: true,
      }),
    },
  );
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as ForwardBackwardResult;
}

export async function runOptimStep(sessionId: string, lr: number): Promise<OptimStepResult> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/optim_step`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lr }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as OptimStepResult;
}

export async function runSessionSample(
  sessionId: string,
  prompt: string,
  weights: "base" | "current",
  maxNewTokens: number,
  temperature: number,
): Promise<SampleResult> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/sample`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompts: [{ prompt }],
      n: 1,
      maxNewTokens,
      temperature,
      weights,
      decode: true,
    }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as SampleResult;
}

export async function exportTrainSession(
  sessionId: string,
  outDir: string,
): Promise<Record<string, unknown>> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ outDir }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as Record<string, unknown>;
}

export async function fetchTrainRuns(limit = 50): Promise<TrainRunRecord[]> {
  try {
    const resp = await fetch(`/v1/train/runs?limit=${encodeURIComponent(String(limit))}`);
    if (!resp.ok) return [];
    const data = (await resp.json()) as { runs?: TrainRunRecord[] };
    return data.runs ?? [];
  } catch {
    return [];
  }
}

export function subscribeTrainEvents(
  sessionId: string,
  onEvent: (ev: TrainEventRecord) => void,
): () => void {
  const es = new EventSource(`/v1/train/sessions/${encodeURIComponent(sessionId)}/events`);
  const eventTypes = [
    "session_created",
    "forward",
    "forward_backward",
    "optim_step",
    "sample",
    "snapshot",
    "restore",
    "save_state",
    "load_state",
    "export",
    "session_closed",
  ];
  const handler = (raw: MessageEvent) => {
    try {
      const parsed = JSON.parse(String(raw.data)) as TrainEventRecord;
      onEvent(parsed);
    } catch {
      // ignore malformed event frames
    }
  };
  for (const kind of eventTypes) {
    es.addEventListener(kind, handler as EventListener);
  }
  return () => {
    es.close();
  };
}
