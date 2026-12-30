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
  quant: "q4" | "dynamic_q4" | "q8" | "bf16";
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

export async function runForwardOnly(
  sessionId: string,
  prompt: string,
  completion: string,
): Promise<{ totalLoss: number; meanNll: number; supervisedTokens: number }> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/forward`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      examples: [{ prompt, completion }],
      loss: { type: "cross_entropy" },
    }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as { totalLoss: number; meanNll: number; supervisedTokens: number };
}

export interface SessionSnapshotResponse {
  name: string;
  step: number;
  snapshotCount: number;
}

export async function createSessionSnapshot(
  sessionId: string,
  name: string,
): Promise<SessionSnapshotResponse> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/snapshot`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as SessionSnapshotResponse;
}

export async function restoreSessionSnapshot(
  sessionId: string,
  name: string,
): Promise<TrainSessionInfo> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/restore`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainSessionInfo;
}

export async function deleteSessionSnapshot(
  sessionId: string,
  name: string,
): Promise<TrainSessionInfo> {
  const resp = await fetch(
    `/v1/train/sessions/${encodeURIComponent(sessionId)}/snapshots/${encodeURIComponent(name)}`,
    { method: "DELETE" },
  );
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainSessionInfo;
}

export interface SaveSessionStateResponse {
  outDir: string;
  step: number;
  epoch: number;
  dataCursor: number;
  stateBlake3: string;
}

export async function saveSessionState(
  sessionId: string,
  outDir: string,
  epoch = 0,
  dataCursor = 0,
): Promise<SaveSessionStateResponse> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/save_state`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ outDir, epoch, dataCursor }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as SaveSessionStateResponse;
}

export async function loadSessionState(
  sessionId: string,
  checkpointDir: string,
): Promise<TrainSessionInfo> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/load_state`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ checkpointDir }),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TrainSessionInfo;
}

export interface AgentRolloutResponse {
  episode: {
    prompt: string;
    turns: Array<{
      role: string;
      content: string;
      toolName?: string;
      toolOutput?: string;
    }>;
    finalAnswer: string;
    toolCallsExecuted: number;
    terminatedReason: string;
  };
  maskSummary: {
    totalTokens: number;
    supervisedTokens: number;
    maskedTokens: number;
    supervisedRatio: number;
  };
  reward: number;
  groupAdvantages: number[];
}

export async function runSessionAgentRollout(
  sessionId: string,
  payload: {
    prompt: string;
    turns: string[];
    maxTurns?: number;
    verifier?: string;
    expected?: string;
    peerRewards?: number[];
    advantageKind?: "grpo" | "rloo" | "dr_grpo";
  },
): Promise<AgentRolloutResponse> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/agent_rollout`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as AgentRolloutResponse;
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
  status: "running" | "paused" | "completed" | "cancelled" | "failed" | string;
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

export type SubmodulePolicy = "freeze" | "lora" | "dora" | "qat" | "full";

export interface StartTrainJobPayload {
  model: string;
  outDir: string;
  dataPath?: string;
  evalDataPath?: string;
  inlineData?: string;
  inlineFormat?: "jsonl" | "csv" | "tsv" | "md" | "txt";
  quant?: "q4" | "dynamic_q4" | "q8" | "bf16";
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
  method?:
    | "auto"
    | "sft_lora"
    | "dpo"
    | "simpo"
    | "orpo"
    | "kto"
    | "grpo"
    | "full_ft"
    | "full_qat"
    | "distill"
    | "asr"
    | "reranker";
  qatBits?: 4 | 8;
  teacherModel?: string;
  teacherCache?: string;
  exportQuantized?: boolean;
  fp8?: boolean;
  varlenPacking?: boolean;
  encoderPolicy?: SubmodulePolicy;
  projectorPolicy?: SubmodulePolicy;
  llmPolicy?: SubmodulePolicy;
  klCoef?: number;
  numLayers?: number;
  teacherKlWeight?: number;
  baseScoreWeight?: number;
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
  modelId?: string;
  baseModelId?: string;
  model: string;
  adapterDir: string;
  quant: string;
  endpoint: string;
}

export interface MountedAdapterStatus {
  name: string;
  modelId?: string;
  baseModelId?: string;
  model: string;
  adapterDir: string;
  quant: string;
}

export async function fetchMountedAdapter(): Promise<MountedAdapterStatus | null> {
  try {
    const resp = await fetch("/v1/train/mounted");
    if (!resp.ok) return null;
    const data = (await resp.json()) as { mounted?: MountedAdapterStatus | null };
    return data.mounted ?? null;
  } catch {
    return null;
  }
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
  datasetKind?: "sft" | "dpo" | "grpo" | "asr" | "reranker" | "text_corpus";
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

export async function pauseTrainJob(jobId: string): Promise<{ jobId: string; status: string }> {
  const resp = await fetch(`/v1/train/jobs/${encodeURIComponent(jobId)}/pause`, {
    method: "POST",
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as { jobId: string; status: string };
}

export async function resumeTrainJob(jobId: string): Promise<{ jobId: string; status: string }> {
  const resp = await fetch(`/v1/train/jobs/${encodeURIComponent(jobId)}/resume`, {
    method: "POST",
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as { jobId: string; status: string };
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

export interface WorkerInfo {
  workerId: string;
  vramGib: number;
  device: string;
  lastSeenUnixSecs: number;
}

export interface WorkerTaskRecord {
  taskId: string;
  method: string;
  model: string;
  data: string;
  out: string;
  minVramGib: number;
  recipe?: Record<string, unknown>;
  status: "pending" | "leased" | "parked" | "completed" | "failed" | string;
  leasedBy?: string;
  leaseExpiresUnixSecs?: number;
  checkpointDir?: string;
  step: number;
  lastLoss?: number;
  error?: string;
  createdUnixSecs: number;
}

export interface WorkerStatusResponse {
  workers: WorkerInfo[];
  tasks: WorkerTaskRecord[];
}

export async function fetchWorkerStatus(): Promise<WorkerStatusResponse> {
  const resp = await fetch("/v1/train/worker/status");
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as WorkerStatusResponse;
}

export interface BuildTrainRecipeV2Input {
  method:
    | "sft_lora"
    | "full_ft"
    | "full_qat"
    | "distill"
    | "dpo"
    | "grpo"
    | "asr"
    | "reranker";
  model: string;
  modelFamily?: string;
  data: string;
  out: string;
  evalData?: string;
  quant?: string;
  rank?: number;
  targets?: string;
  initAdapter?: string;
  numLayers?: number;
  submodules?: Record<string, SubmodulePolicy>;
  epochs?: number;
  maxSeqLen?: number;
  neftuneAlpha?: number;
  systemPrompt?: string;
  rlReward?: string;
  qatBits?: number;
  klCoef?: number;
  teacherKlWeight?: number;
  teacherTemperature?: number;
  baseScoreWeight?: number;
  teacherSource?: string;
  teacherOfflineCache?: boolean;
}

/**
 * Builds a strict `TrainRecipeV2` (`schemaVersion: 2`, `deny_unknown_fields`) JSON payload
 * accepted by `tensa train worker` -> `TrainRecipeV2::load_from_path()`.
 */
export function buildTrainRecipeV2(input: BuildTrainRecipeV2Input): Record<string, unknown> {
  const isQat = input.method === "full_qat";
  const isDistill = input.method === "distill";
  const isAsr = input.method === "asr";
  const isReranker = input.method === "reranker";
  const wantsQat =
    isQat || (isReranker && (input.qatBits === 4 || input.qatBits === 8));
  const bits = input.qatBits === 8 ? 8 : 4;

  const losses: Array<Record<string, unknown>> = [];
  if (isAsr && input.klCoef !== undefined && input.klCoef > 0) {
    losses.push({
      kind: "anchorSelfKl",
      weight: input.klCoef,
      temperature: 1.0,
    });
  }
  if (isReranker) {
    losses.push({
      kind: "listwiseRerank",
      weight: 1.0,
      teacherKlWeight: Math.max(0, input.teacherKlWeight ?? 0),
      temperature: Math.max(0.1, input.teacherTemperature ?? 1.0),
      baseScoreWeight: input.baseScoreWeight ?? 0,
    });
  }

  return {
    schemaVersion: 2,
    method: input.method,
    model: {
      path: input.model,
      ...(input.modelFamily ? { family: input.modelFamily } : {}),
      ...(input.quant ? { quant: input.quant } : {}),
      ...(input.rank !== undefined && input.rank > 0 ? { rank: input.rank } : {}),
      ...(input.targets ? { targets: input.targets } : {}),
      ...(input.initAdapter ? { initAdapter: input.initAdapter } : {}),
      ...(input.numLayers !== undefined && input.numLayers > 0
        ? { numLayers: input.numLayers }
        : {}),
      ...(input.submodules && Object.keys(input.submodules).length > 0
        ? { submodules: input.submodules }
        : {}),
    },
    precision: {
      dtype: "bf16",
      ...(wantsQat
        ? {
            qat: {
              defaultScheme: { scheme: "mlxAffine", bits, groupSize: 64 },
              rules: [],
              warmupSteps: 0,
              clipGradOutsideRange: false,
            },
          }
        : {}),
    },
    ...(losses.length > 0 ? { losses } : {}),
    ...(isDistill && input.teacherSource
      ? {
          teacher: {
            source: input.teacherSource,
            offlineCache: Boolean(input.teacherOfflineCache),
            topK: 64,
            temperature: 1.0,
          },
        }
      : {}),
    data: {
      trainPath: input.data,
      ...(isAsr ? { format: "audio" } : {}),
      ...(input.evalData ? { evalPath: input.evalData } : {}),
      ...(input.maxSeqLen !== undefined && input.maxSeqLen > 0
        ? { maxSeqLen: input.maxSeqLen }
        : {}),
      ...(input.systemPrompt ? { system: input.systemPrompt } : {}),
    },
    train: {
      out: input.out,
      epochs: Math.max(1, input.epochs ?? 3),
      exportQuantized: isQat,
      ...(input.neftuneAlpha && input.neftuneAlpha > 0
        ? { neftuneAlpha: input.neftuneAlpha }
        : {}),
      ...(input.rlReward ? { rlReward: input.rlReward } : {}),
    },
  };
}

export interface EnqueueWorkerTaskPayload {
  method: string;
  model: string;
  data: string;
  out: string;
  minVramGib?: number;
  recipe?: Record<string, unknown>;
}

export async function enqueueWorkerTask(
  payload: EnqueueWorkerTaskPayload,
): Promise<WorkerTaskRecord> {
  const resp = await fetch("/v1/train/worker/enqueue", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as WorkerTaskRecord;
}

export interface SessionRenderMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface SessionRenderResponse {
  sessionId: string;
  renderedText: string;
  tokenIds: number[];
  chatTemplateSourceSha256: string;
  promptSha256: string;
  renderSha256: string;
  tokenizerSha256?: string;
}

export async function renderSessionPrompt(
  sessionId: string,
  payload: {
    messages: SessionRenderMessage[];
    addGenerationPrompt?: boolean;
    systemPrompt?: string;
  },
): Promise<SessionRenderResponse> {
  const resp = await fetch(`/v1/train/sessions/${encodeURIComponent(sessionId)}/render`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as SessionRenderResponse;
}

export interface SynthFactoryReport {
  inputPrompts: number;
  totalCandidates: number;
  deduplicatedPrompts: number;
  candidatePassRate: number;
  sftExamples: number;
  evalExamples: number;
  dpoPairs: number;
  grpoPrompts: number;
  sftPath: string;
  evalPath: string;
  dpoPath: string;
  grpoPath: string;
  manifestPath: string;
  fileSha256: Record<string, string>;
}

export async function runSynthFactoryApi(payload: {
  inputPath?: string;
  batches?: Array<{
    prompt: string;
    answer?: string;
    candidates: Array<{ completion: string; score?: number }>;
  }>;
  outDir: string;
  config?: {
    verifierSpec?: string;
    dedupThreshold?: number;
    dpoMinMargin?: number;
    evalFraction?: number;
  };
}): Promise<SynthFactoryReport> {
  const resp = await fetch("/v1/train/synth-factory", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as SynthFactoryReport;
}

export interface TaskEvalCaseInput {
  id?: string;
  prompt: string;
  expected?: string;
  baseOutput?: string;
  candidateOutput: string;
  verifier?: string;
  tags?: string[];
  baseLatencyMs?: number;
  candidateLatencyMs?: number;
}

export interface TaskEvalCaseDiff {
  id: string;
  prompt: string;
  expected: string;
  baseOutput: string;
  candidateOutput: string;
  baseScore: number;
  candidateScore: number;
  status: "improved" | "regressed" | "both_pass" | "both_fail";
  tags: string[];
}

export interface TaskEvalGateReport {
  totalCases: number;
  basePassRate: number;
  candidatePassRate: number;
  deltaPp: number;
  baseMeanScore: number;
  candidateMeanScore: number;
  improved: number;
  regressed: number;
  bothPass: number;
  bothFail: number;
  leakageCount: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  gatePassed: boolean;
  gateReasons: string[];
  cases: TaskEvalCaseDiff[];
}

export async function runTaskEvalGateApi(payload: {
  cases?: TaskEvalCaseInput[];
  suitePath?: string;
  trainPromptsPath?: string;
  config?: {
    defaultVerifier?: string;
    minPassRate?: number;
    maxRegressions?: number;
  };
}): Promise<TaskEvalGateReport> {
  const resp = await fetch("/v1/train/eval-gate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TaskEvalGateReport;
}

export async function runAudioFlywheelApi(
  payload:
    | {
        mode: "plan_tts_synth";
        phrases: string[];
        speakers: string[];
        speeds?: number[];
        audioOutDir: string;
      }
    | {
        mode: "tts_to_asr";
        candidates: Array<{
          audioPath: string;
          text: string;
          mos: number;
          durationS: number;
          speaker?: string;
          acousticArtifactDetected?: boolean;
        }>;
        outDir: string;
        config?: { minMos?: number; evalFraction?: number };
      }
    | {
        mode: "mine_tts_dpo";
        groups: Array<{
          text: string;
          candidates: Array<{
            audioPath: string;
            asrTranscript: string;
            mos: number;
            speakerCosine: number;
          }>;
        }>;
        outDir: string;
      },
): Promise<Record<string, unknown>> {
  const resp = await fetch("/v1/train/audio-flywheel", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as Record<string, unknown>;
}

export interface TokenMaskSpan {
  position: number;
  tokenId: number;
  text: string;
  supervised: boolean;
  truncated: boolean;
  isEos: boolean;
}

export interface TokenMaskInspection {
  tokens: TokenMaskSpan[];
  totalTokens: number;
  keptTokens: number;
  supervisedTokens: number;
  maskedTokens: number;
  truncatedTokens: number;
  supervisedRatio: number;
  eosPresent: boolean;
  eosSupervised: boolean;
  eosTruncated: boolean;
  warnings: string[];
}

export async function inspectTokenLossMask(payload: {
  modelDir: string;
  messages: Array<{ role: string; content: string }>;
  maxSeqLen?: number;
}): Promise<TokenMaskInspection> {
  const resp = await fetch("/v1/train/inspect-tokens", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as TokenMaskInspection;
}

export interface PreFlightProbeReport {
  recommendedMicroBatch: number;
  oomBackoffs: number;
  initialLoss: number;
  meanStepMs: number;
  measuredTokPerSec: number;
  estimatedEpochSecs: number;
  lrCurve: Array<{ step: number; lr: number; loss: number }>;
  recommendedLr?: number;
}

export async function runPreflightProbe(payload: {
  modelDir: string;
  dataPath?: string;
  inlineData?: string;
  inlineFormat?: string;
  quant?: string;
  rank?: number;
  microBatch?: number;
  maxSeqLen?: number;
  runLrFinder?: boolean;
}): Promise<PreFlightProbeReport> {
  const resp = await fetch("/v1/train/probe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as PreFlightProbeReport;
}

export interface GgufExportReport {
  outFile: string;
  architecture: string;
  quant: string;
  tensorCount: number;
  quantizedTensors: number;
  unquantizedTensors: number;
  totalBytes: number;
  blake3Hex: string;
}

export async function exportGgufModel(payload: {
  modelDir: string;
  outFile: string;
  quant?: "f16" | "q8_0" | "q4_0";
  modelName?: string;
}): Promise<GgufExportReport> {
  const resp = await fetch("/v1/train/export-gguf", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as GgufExportReport;
}

export interface CurriculumExportReport {
  exportedCases: number;
  regressedCases: number;
  hardFailCases: number;
  skippedDuplicates: number;
  outPath: string;
}

export async function exportFailedCurriculum(payload: {
  cases?: TaskEvalCaseInput[];
  suitePath?: string;
  config?: {
    defaultVerifier?: string;
    passThreshold?: number;
    minPassRate?: number;
    maxRegressions?: number;
    maxLeakage?: number;
  };
  outPath: string;
  maxCases?: number;
}): Promise<CurriculumExportReport> {
  const resp = await fetch("/v1/train/curriculum-export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as CurriculumExportReport;
}

export type FeedbackSource = "chat" | "asr" | "decide" | "speech";
export type FeedbackRating = "positive" | "negative" | "corrected";

export interface FeedbackItem {
  id: string;
  source: FeedbackSource;
  rating: FeedbackRating;
  modelId: string;
  prompt: string;
  originalOutput: string;
  idealOutput?: string;
  metadata: Record<string, unknown>;
  createdAtUnixS: number;
}

export interface FeedbackSummary {
  total: number;
  chat: number;
  asr: number;
  decide: number;
  speech: number;
  sftReady: number;
  dpoReady: number;
}

export interface PromoteFeedbackResponse {
  datasetPath: string;
  format: "sft" | "dpo" | "asr";
  exportedCount: number;
  skippedDuplicates: number;
  inlineJsonl: string;
}

export async function submitFlywheelFeedback(payload: {
  source: FeedbackSource;
  rating: FeedbackRating;
  modelId: string;
  prompt: string;
  originalOutput: string;
  idealOutput?: string;
  metadata?: Record<string, unknown>;
}): Promise<{ item: FeedbackItem; summary: FeedbackSummary }> {
  const resp = await fetch("/v1/train/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as { item: FeedbackItem; summary: FeedbackSummary };
}

export async function fetchFlywheelFeedback(
  source?: FeedbackSource,
  limit = 100,
): Promise<{ items: FeedbackItem[]; summary: FeedbackSummary }> {
  const params = new URLSearchParams();
  if (source) params.set("source", source);
  params.set("limit", String(limit));
  const resp = await fetch(`/v1/train/feedback?${params.toString()}`);
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as { items: FeedbackItem[]; summary: FeedbackSummary };
}

export async function deleteFlywheelFeedback(
  id: string,
): Promise<{ deleted: boolean; summary: FeedbackSummary }> {
  const resp = await fetch(`/v1/train/feedback/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as { deleted: boolean; summary: FeedbackSummary };
}

export async function promoteFlywheelFeedback(payload: {
  source?: FeedbackSource;
  format?: "sft" | "dpo" | "asr";
  outDir?: string;
  maxItems?: number;
}): Promise<PromoteFeedbackResponse> {
  const resp = await fetch("/v1/train/feedback/promote", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await readErrorMessage(resp));
  return (await resp.json()) as PromoteFeedbackResponse;
}
