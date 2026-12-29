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

export interface BeforeAfterSample {
  prompt: string;
  expected: string;
  baseOutput: string;
  tunedOutput: string;
}

export interface SftJobReport {
  modelType: string;
  outDir: string;
  trainExamples: number;
  valExamples: number;
  stepsCompleted: number;
  epochsCompleted: number;
  earlyStopped: boolean;
  cancelled: boolean;
  initialTrainNll: number;
  finalTrainNll: number;
  initialValNll?: number;
  bestValNll?: number;
  elapsedSecs: number;
  comparisons: BeforeAfterSample[];
}

export interface TrainJobInfo {
  jobId: string;
  status: "running" | "completed" | "cancelled" | "failed" | string;
  phase?: string;
  phaseDetail?: string;
  model: string;
  outDir: string;
  quant: string;
  rank: number;
  epochs: number;
  currentEpoch: number;
  step: number;
  totalSteps: number;
  progress: number;
  trainNll?: number;
  valNll?: number;
  bestValNll?: number;
  tokensPerSec?: number;
  elapsedSecs?: number;
  etaSecs?: number;
  rationale: string;
  createdAtUnixS: number;
  report?: SftJobReport;
  error?: string;
}

export interface TrainPresetInfo {
  id: string;
  repoId: string;
  label: string;
  params: string;
  approxVramQ4Gib: number;
  approxDownloadGib: number;
  recommended: boolean;
  cached: boolean;
  cachedPath?: string;
  summary: string;
}

export interface TrainPresetsResponse {
  presets: TrainPresetInfo[];
  hfTokenConfigured: boolean;
}

export interface PreviewSampleRow {
  prompt: string;
  completion: string;
}

export interface DatasetPreviewResponse {
  detectedKind: string;
  rowCount: number;
  duplicateCount: number;
  emptyCount: number;
  leakageCount?: number;
  leakageSamples?: string[];
  samples: PreviewSampleRow[];
  warnings: string[];
  ready: boolean;
}

export interface CleanDatasetResponse {
  inputRows: number;
  keptRows: number;
  removedDuplicates: number;
  removedMalformed: number;
  removedTruncated: number;
  cleanedJsonl: string;
}

export interface CompareJobResponse {
  prompt: string;
  baseOutput: string;
  tunedOutput: string;
  baseMs: number;
  tunedMs: number;
}

export interface PushHubReport {
  repoId: string;
  repoUrl: string;
  commitUrl?: string;
  regularFiles: number;
  lfsFiles: number;
  totalBytes: number;
}

export async function fetchTrainPresets(): Promise<TrainPresetsResponse> {
  const resp = await fetch("/v1/train/presets");
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainPresetsResponse;
}

export async function previewTrainDataset(payload: {
  inlineData?: string;
  inlineFormat?: string;
  dataPath?: string;
  evalDataPath?: string;
}): Promise<DatasetPreviewResponse> {
  const resp = await fetch("/v1/train/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as DatasetPreviewResponse;
}

export async function cleanTrainDataset(payload: {
  inlineData?: string;
  inlineFormat?: string;
  dataPath?: string;
}): Promise<CleanDatasetResponse> {
  const resp = await fetch("/v1/train/clean", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as CleanDatasetResponse;
}

export async function compareTrainJob(
  jobId: string,
  prompt: string,
  maxNewTokens = 96,
  systemPrompt?: string,
): Promise<CompareJobResponse> {
  const resp = await fetch(`/v1/train/jobs/${encodeURIComponent(jobId)}/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      maxNewTokens,
      ...(systemPrompt?.trim() ? { systemPrompt: systemPrompt.trim() } : {}),
    }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as CompareJobResponse;
}

export async function pushTrainArtifact(payload: {
  path: string;
  repoId: string;
  isDataset?: boolean;
  private?: boolean;
  commitMessage?: string;
  token?: string;
}): Promise<PushHubReport> {
  const resp = await fetch("/v1/train/push", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as PushHubReport;
}

export interface SynthDatasetResponse {
  count: number;
  jsonl: string;
}

export async function synthTrainDataset(payload: {
  idea: string;
  count?: number;
  apiBase?: string;
  apiModel?: string;
  apiKey?: string;
  seedExamples?: string;
}): Promise<SynthDatasetResponse> {
  const resp = await fetch("/v1/train/synth", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as SynthDatasetResponse;
}

export interface MergeAdapterResponse {
  outDir: string;
  shardsWritten: number;
  fusedProjections: number;
  totalTensors: number;
  totalBytes: number;
  rank: number;
  scale: number;
}

export async function mergeTrainAdapter(payload: {
  model: string;
  adapterDir: string;
  outDir: string;
}): Promise<MergeAdapterResponse> {
  const resp = await fetch("/v1/train/merge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as MergeAdapterResponse;
}

export interface RunMetricRow {
  step: number;
  epoch: number;
  phase: string;
  nll?: number;
  lr?: number;
  gradNorm?: number;
  rewardMean?: number;
  rewardMargin?: number;
}

export interface TrainRunDetailsResponse {
  runId: string;
  outDir: string;
  metrics: RunMetricRow[];
  report?: SftJobReport | null;
}

export async function fetchTrainRunDetails(runId: string): Promise<TrainRunDetailsResponse> {
  const resp = await fetch(`/v1/train/runs/${encodeURIComponent(runId)}/details`);
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainRunDetailsResponse;
}

export interface StartTrainJobPayload {
  model: string;
  outDir: string;
  dataPath?: string;
  evalDataPath?: string;
  inlineData?: string;
  inlineFormat?: "jsonl" | "csv" | "tsv" | "md" | "txt";
  quant?: "q4" | "q8" | "bf16";
  rank?: number;
  epochs?: number;
  lr?: number;
  maxSeqLen?: number;
  reward?: string;
  targets?: string;
  neftuneAlpha?: number;
  initAdapter?: string;
  systemPrompt?: string;
  compareSamples?: number;
}

export async function fetchTrainJobs(): Promise<TrainJobInfo[]> {
  try {
    const resp = await fetch("/v1/train/jobs");
    if (!resp.ok) return [];
    const data = (await resp.json()) as { jobs?: TrainJobInfo[] };
    return data.jobs ?? [];
  } catch {
    return [];
  }
}

export async function startTrainJob(payload: StartTrainJobPayload): Promise<TrainJobInfo> {
  const resp = await fetch("/v1/train/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainJobInfo;
}

export async function cancelOrDeleteTrainJob(jobId: string): Promise<void> {
  const resp = await fetch(`/v1/train/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
}

export interface MountedAdapterResponse {
  mounted: boolean;
  name: string;
  model: string;
  adapterDir: string;
  quant: string;
  endpoint: string;
}

export async function mountTrainJobAdapter(
  jobId: string,
  name: string,
): Promise<MountedAdapterResponse> {
  const resp = await fetch(`/v1/train/jobs/${encodeURIComponent(jobId)}/mount`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as MountedAdapterResponse;
}

export async function unmountLiveAdapter(): Promise<void> {
  const resp = await fetch("/v1/train/mounted", { method: "DELETE" });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
}

export interface MountedChatTurn {
  role: "user" | "assistant" | "system";
  content: string;
}

export interface MountedChatResponse {
  reply: string;
  latencyMs: number;
  usingAdapter: boolean;
  adapterName: string;
}

export async function chatWithMountedAdapter(payload: {
  messages: MountedChatTurn[];
  useAdapter: boolean;
  maxNewTokens?: number;
  temperature?: number;
  systemPrompt?: string;
}): Promise<MountedChatResponse> {
  const resp = await fetch("/v1/train/mounted/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as MountedChatResponse;
}

export async function mountLmAdapter(name: string, path: string): Promise<void> {
  const resp = await fetch("/v1/lm/adapters", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, path }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
}

export function subscribeTrainJobEvents(
  jobId: string,
  onEvent: (ev: Record<string, unknown>) => void,
): () => void {
  const es = new EventSource(`/v1/train/jobs/${encodeURIComponent(jobId)}/events`);
  es.onmessage = (raw) => {
    try {
      onEvent(JSON.parse(String(raw.data)) as Record<string, unknown>);
    } catch {
      // ignore malformed frames
    }
  };
  return () => {
    es.close();
  };
}

export interface SmartPlanResponse {
  recommendation: {
    method: string;
    computeAdvice: "run_local" | "offload_cloud";
    quant: string;
    rank: number;
    qatBits?: number;
    optim8bit: boolean;
    fp8: boolean;
    epochs: number;
    batchSize: number;
    microBatch: number;
    lr: number;
    maxSeqLen: number;
    estimatedPeakVramBytes: number;
    estimatedSteps: number;
    rationale: string;
  };
  computePlan: {
    target: { kind: string; [key: string]: unknown };
    rationale: string;
    minVramGib: number;
  };
}

export async function fetchSmartTrainPlan(payload: {
  datasetKind?: "sft" | "dpo" | "grpo" | "asr" | "text_corpus";
  numExamples: number;
  p95SeqLen?: number;
  modelParams?: number;
  localVramGib?: number;
  deployment?: "cloud_bf16" | "adapter" | "edge_q4" | "edge_q8";
  hasOnlineTeacher?: boolean;
  hasOfflineTeacherCache?: boolean;
  supportsFp8?: boolean;
  compute?: string;
}): Promise<SmartPlanResponse> {
  const resp = await fetch("/v1/train/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as SmartPlanResponse;
}

export interface TraceImportResponse {
  totalLines: number;
  trainExamples: number;
  evalExamples: number;
  skippedMalformed: number;
  filteredQuality: number;
  rejectedSecrets: number;
  deduplicated: number;
  trainPath: string;
  evalPath: string;
}

export async function importProductionTraces(payload: {
  inputPath: string;
  outDir: string;
  config?: {
    minRating?: number;
    maxLatencyMs?: number;
    evalFraction?: number;
  };
}): Promise<TraceImportResponse> {
  const resp = await fetch("/v1/train/trace-import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TraceImportResponse;
}

export interface ArtifactVerifyResponse {
  verified: boolean;
  legacyCompat: boolean;
  schema?: string;
  kind?: string;
  filesChecked: number;
  probeVerified: boolean;
  tokenizerVerified: boolean;
  warnings?: string[];
}

export async function verifyTrainArtifact(payload: {
  artifactDir: string;
  modelDir?: string;
  strict?: boolean;
}): Promise<ArtifactVerifyResponse> {
  const resp = await fetch("/v1/train/artifacts/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as ArtifactVerifyResponse;
}

export async function fetchWorkerStatus(): Promise<{
  workers: Array<{ workerId: string; vramGib: number; device: string; lastSeenUnixSecs: number }>;
  tasks: Array<{
    taskId: string;
    method: string;
    model: string;
    status: string;
    minVramGib: number;
    leasedBy?: string;
    step: number;
  }>;
}> {
  const resp = await fetch("/v1/train/worker/status");
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as {
    workers: Array<{ workerId: string; vramGib: number; device: string; lastSeenUnixSecs: number }>;
    tasks: Array<{
      taskId: string;
      method: string;
      model: string;
      status: string;
      minVramGib: number;
      leasedBy?: string;
      step: number;
    }>;
  };
}
