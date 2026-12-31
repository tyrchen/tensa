// Studio Phase 4 API client:
// 1. Serve-to-Train Closed-Loop Flywheel (/v1/studio/flywheel/*)
// 2. Multi-Model Eval Diff & Side-by-Side Arena (/v1/studio/arena/*)
// 3. Real-Time GPU & Training Hardware Bottleneck Telemetry (/v1/studio/telemetry/*)

export type SampleVerdict = "good" | "bad" | "edited";
export type SnapshotFormat = "sft" | "dpo" | "eval" | "asr";
export type FlywheelTrainMethod = "lora" | "sft" | "dpo" | "distill";
export type ArtifactLifecycleState =
  | "candidate"
  | "gate_passed"
  | "gate_failed"
  | "promoted"
  | "rolled_back";

export interface TrafficFeedbackRecord {
  id: string;
  source: string;
  modelId: string;
  statusCode: number;
  latencyMs: number;
  score?: number;
  verdict: SampleVerdict;
  tags: string[];
  prompt: string;
  originalOutput: string;
  idealOutput?: string;
  metadata: Record<string, unknown>;
  createdAtUnixS: number;
  updatedAtUnixS: number;
}

export interface FlywheelSampleSummary {
  total: number;
  good: number;
  bad: number;
  edited: number;
  lowScoreOrError: number;
  sftReady: number;
  dpoReady: number;
  models: string[];
}

export interface DatasetSnapshot {
  id: string;
  name: string;
  format: SnapshotFormat;
  itemIds: string[];
  recordCount: number;
  skippedDuplicates: number;
  sha256Digest: string;
  jsonlPreview: string;
  filterSummary: Record<string, unknown>;
  createdAtUnixS: number;
}

export interface FlywheelJobRecord {
  jobId: string;
  flywheelSnapshotId: string;
  snapshotSha256: string;
  baseModel: string;
  method: FlywheelTrainMethod;
  hyperparams: Record<string, unknown>;
  status: string;
  artifactId: string;
  createdAtUnixS: number;
  updatedAtUnixS: number;
}

export interface EvalGateResult {
  passed: boolean;
  baselineScore: number;
  candidateScore: number;
  deltaVsBaseline: number;
  passRate: number;
  regressions: number;
  evaluator: string;
  notes?: string;
  evaluatedAtUnixS: number;
}

export interface FlywheelArtifactRecord {
  artifactId: string;
  slot: string;
  flywheelSnapshotId: string;
  trainingJobId: string;
  modelId: string;
  state: ArtifactLifecycleState;
  evalGate?: EvalGateResult;
  hotMountReady: boolean;
  forceAuditReason?: string;
  previousPromotedArtifactId?: string;
  createdAtUnixS: number;
  updatedAtUnixS: number;
}

export interface PromotionAuditEntry {
  id: number;
  artifactId: string;
  slot: string;
  fromState: string;
  toState: string;
  forced: boolean;
  reason?: string;
  actor: string;
  createdAtUnixS: number;
}

export interface FlywheelLineageResponse {
  snapshots: DatasetSnapshot[];
  jobs: FlywheelJobRecord[];
  artifacts: FlywheelArtifactRecord[];
  activeBySlot: Record<string, string>;
  auditLog: PromotionAuditEntry[];
}

export interface FlywheelSamplesFilter {
  model?: string;
  source?: string;
  verdict?: SampleVerdict | "";
  statusCode?: number;
  minScore?: number;
  maxScore?: number;
  minLatencyMs?: number;
  maxLatencyMs?: number;
  tag?: string;
  q?: string;
  limit?: number;
}

// --- Arena types ---

export type ComparisonOutcome = "win" | "tie" | "loss";
export type VoteWinner = "baseline" | "candidate" | "tie";

export interface DiffSegment {
  kind: "same" | "removed" | "added";
  text: string;
}

export interface ModelOutputMetrics {
  output: string;
  score: number;
  latencyMs: number;
  tokensPerSec: number;
}

export interface ArenaCaseInput {
  caseId: string;
  prompt: string;
  expected?: string;
  baseline: ModelOutputMetrics;
  candidates: Record<string, ModelOutputMetrics>;
}

export interface CandidateCaseComparison {
  candidateModel: string;
  metrics: ModelOutputMetrics;
  scoreDelta: number;
  latencyDeltaMs: number;
  tokPerSecDelta: number;
  outcome: ComparisonOutcome;
  isRegression: boolean;
  diff: DiffSegment[];
}

export interface ArenaCaseResult {
  caseId: string;
  prompt: string;
  expected?: string;
  baseline: ModelOutputMetrics;
  comparisons: CandidateCaseComparison[];
}

export interface ModelComparisonSummary {
  candidateModel: string;
  totalCases: number;
  wins: number;
  ties: number;
  losses: number;
  winRate: number;
  avgBaselineScore: number;
  avgCandidateScore: number;
  avgScoreDelta: number;
  avgLatencyDeltaMs: number;
  avgTokPerSecDelta: number;
  regressionCount: number;
  regressedCaseIds: string[];
}

export interface ArenaVoteRecord {
  id: string;
  runId: string;
  caseId: string;
  candidateModel: string;
  winner: VoteWinner;
  notes?: string;
  exportedSampleId?: string;
  createdAtUnixS: number;
}

export interface ArenaRunRecord {
  runId: string;
  name: string;
  baselineModel: string;
  candidateModels: string[];
  regressionThreshold: number;
  summaries: ModelComparisonSummary[];
  cases: ArenaCaseResult[];
  votes: ArenaVoteRecord[];
  createdAtUnixS: number;
}

export interface ArenaRunListItem {
  runId: string;
  name: string;
  baselineModel: string;
  candidateModels: string[];
  caseCount: number;
  voteCount: number;
  summaries: ModelComparisonSummary[];
  createdAtUnixS: number;
}

// --- Hardware Telemetry types ---

export type BottleneckKind =
  | "compute_bound_healthy"
  | "hbm_bound"
  | "padding_wasted"
  | "launch_bound"
  | "vram_pressure"
  | "telemetry_incomplete";

export type DiagnosisSeverity = "healthy" | "warning" | "critical" | "info";

export interface HardwareDiagnosis {
  kind: BottleneckKind;
  badge: string;
  severity: DiagnosisSeverity;
  summary: string;
  recommendation: string;
  triggeredMetrics: Record<string, unknown>;
}

export interface TelemetryPoint {
  step: number;
  timestampUnixMs?: number;
  loss?: number;
  gradNorm?: number;
  learningRate?: number;
  hbmBandwidthGbps?: number;
  hbmUtilizationPct?: number;
  tensorCoreMfuPct?: number;
  effectiveNonPadTokenPct?: number;
  tokensPerSec?: number;
  stepTimeMs?: number;
  vramUsedMib?: number;
  vramTotalMib?: number;
  cudaGraphReplays?: number;
}

export interface TelemetryRunSummary {
  runId: string;
  pointCount: number;
  latestStep: number;
  latestTimestampUnixMs: number;
  latest: TelemetryPoint;
  diagnosis: HardwareDiagnosis;
}

export interface TelemetryHistoryResponse {
  runId: string;
  points: TelemetryPoint[];
  diagnosis: HardwareDiagnosis;
}

export interface TelemetryStreamFrame {
  runId: string;
  point: TelemetryPoint;
  diagnosis: HardwareDiagnosis;
}

async function parseApiError(resp: Response): Promise<string> {
  try {
    const body = (await resp.json()) as {
      error?: { message?: string; code?: string } | string;
      message?: string;
      code?: string;
    };
    if (typeof body.error === "string") return body.error;
    if (body.error?.message) return body.error.message;
    if (body.message) return body.message;
    if (body.code) return body.code;
  } catch {
    // ignore decode failures
  }
  return `HTTP ${resp.status} ${resp.statusText}`;
}

// --- Flywheel API ---

export async function fetchFlywheelSamples(
  filter: FlywheelSamplesFilter = {},
): Promise<{ items: TrafficFeedbackRecord[]; summary: FlywheelSampleSummary }> {
  const params = new URLSearchParams();
  if (filter.model?.trim()) params.set("model", filter.model.trim());
  if (filter.source?.trim()) params.set("source", filter.source.trim());
  if (filter.verdict) params.set("verdict", filter.verdict);
  if (filter.statusCode !== undefined) params.set("statusCode", String(filter.statusCode));
  if (filter.minScore !== undefined) params.set("minScore", String(filter.minScore));
  if (filter.maxScore !== undefined) params.set("maxScore", String(filter.maxScore));
  if (filter.minLatencyMs !== undefined) params.set("minLatencyMs", String(filter.minLatencyMs));
  if (filter.maxLatencyMs !== undefined) params.set("maxLatencyMs", String(filter.maxLatencyMs));
  if (filter.tag?.trim()) params.set("tag", filter.tag.trim());
  if (filter.q?.trim()) params.set("q", filter.q.trim());
  if (filter.limit !== undefined) params.set("limit", String(filter.limit));
  const qs = params.toString();
  const resp = await fetch(`/v1/studio/flywheel/samples${qs ? `?${qs}` : ""}`);
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { items: TrafficFeedbackRecord[]; summary: FlywheelSampleSummary };
}

export async function ingestFlywheelSample(payload: {
  source?: string;
  modelId: string;
  statusCode?: number;
  latencyMs?: number;
  score?: number;
  verdict?: SampleVerdict;
  tags?: string[];
  prompt: string;
  originalOutput: string;
  idealOutput?: string;
  metadata?: Record<string, unknown>;
}): Promise<{ item: TrafficFeedbackRecord; summary: FlywheelSampleSummary }> {
  const resp = await fetch("/v1/studio/flywheel/samples", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { item: TrafficFeedbackRecord; summary: FlywheelSampleSummary };
}

export async function updateFlywheelSample(
  id: string,
  payload: {
    verdict?: SampleVerdict;
    idealOutput?: string;
    tags?: string[];
    score?: number;
  },
): Promise<{ item: TrafficFeedbackRecord; summary: FlywheelSampleSummary }> {
  const resp = await fetch(`/v1/studio/flywheel/samples/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { item: TrafficFeedbackRecord; summary: FlywheelSampleSummary };
}

export async function deleteFlywheelSample(
  id: string,
): Promise<{ deleted: boolean; summary: FlywheelSampleSummary }> {
  const resp = await fetch(`/v1/studio/flywheel/samples/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { deleted: boolean; summary: FlywheelSampleSummary };
}

export async function createFlywheelSnapshot(payload: {
  name: string;
  format: SnapshotFormat;
  sampleIds?: string[];
  filter?: FlywheelSamplesFilter;
  maxItems?: number;
}): Promise<DatasetSnapshot> {
  const resp = await fetch("/v1/studio/flywheel/snapshots", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as DatasetSnapshot;
}

export async function launchFlywheelRun(payload: {
  flywheelSnapshotId: string;
  baseModel: string;
  method: FlywheelTrainMethod;
  slot?: string;
  rank?: number;
  epochs?: number;
  learningRate?: number;
  batchSize?: number;
}): Promise<{ job: FlywheelJobRecord; artifact: FlywheelArtifactRecord }> {
  const resp = await fetch("/v1/studio/flywheel/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { job: FlywheelJobRecord; artifact: FlywheelArtifactRecord };
}

export async function fetchFlywheelLineage(): Promise<FlywheelLineageResponse> {
  const resp = await fetch("/v1/studio/flywheel/lineage");
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as FlywheelLineageResponse;
}

export async function bindFlywheelEvalGate(
  artifactId: string,
  payload: {
    passed: boolean;
    baselineScore: number;
    candidateScore: number;
    passRate: number;
    regressions?: number;
    evaluator: string;
    notes?: string;
  },
): Promise<{ artifact: FlywheelArtifactRecord }> {
  const resp = await fetch(
    `/v1/studio/flywheel/artifacts/${encodeURIComponent(artifactId)}/eval-gate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { artifact: FlywheelArtifactRecord };
}

export async function promoteFlywheelArtifact(
  artifactId: string,
  payload: { force?: boolean; forceAuditReason?: string; actor?: string } = {},
): Promise<{
  promoted: boolean;
  artifact: FlywheelArtifactRecord;
  previousPromotedArtifactId?: string;
}> {
  const resp = await fetch(
    `/v1/studio/flywheel/artifacts/${encodeURIComponent(artifactId)}/promote`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as {
    promoted: boolean;
    artifact: FlywheelArtifactRecord;
    previousPromotedArtifactId?: string;
  };
}

export async function rollbackFlywheelArtifact(
  artifactId: string,
  payload: { reason?: string; actor?: string } = {},
): Promise<{
  rolledBack: boolean;
  rolledBackArtifact: FlywheelArtifactRecord;
  activeArtifact: FlywheelArtifactRecord;
}> {
  const resp = await fetch(
    `/v1/studio/flywheel/artifacts/${encodeURIComponent(artifactId)}/rollback`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as {
    rolledBack: boolean;
    rolledBackArtifact: FlywheelArtifactRecord;
    activeArtifact: FlywheelArtifactRecord;
  };
}

// --- Arena API ---

export async function createArenaRun(payload: {
  name: string;
  baselineModel: string;
  candidateModels: string[];
  cases: ArenaCaseInput[];
  regressionThreshold?: number;
}): Promise<ArenaRunRecord> {
  const resp = await fetch("/v1/studio/arena/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as ArenaRunRecord;
}

export async function fetchArenaRuns(): Promise<{ runs: ArenaRunListItem[] }> {
  const resp = await fetch("/v1/studio/arena/runs");
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { runs: ArenaRunListItem[] };
}

export async function fetchArenaRun(runId: string): Promise<ArenaRunRecord> {
  const resp = await fetch(`/v1/studio/arena/runs/${encodeURIComponent(runId)}`);
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as ArenaRunRecord;
}

export async function castArenaVote(
  runId: string,
  payload: {
    caseId: string;
    candidateModel: string;
    winner: VoteWinner;
    notes?: string;
    exportToFlywheelDpo?: boolean;
  },
): Promise<{ vote: ArenaVoteRecord }> {
  const resp = await fetch(`/v1/studio/arena/runs/${encodeURIComponent(runId)}/vote`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { vote: ArenaVoteRecord };
}

export async function exportArenaDpoSnapshot(
  runId: string,
  payload: { snapshotName?: string; includeScoredPairs?: boolean } = {},
): Promise<{ snapshot: DatasetSnapshot; createdSamples: number }> {
  const resp = await fetch(`/v1/studio/arena/runs/${encodeURIComponent(runId)}/export-dpo`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { snapshot: DatasetSnapshot; createdSamples: number };
}

// --- Hardware Telemetry API ---

export async function fetchTelemetryRuns(): Promise<{ runs: TelemetryRunSummary[] }> {
  const resp = await fetch("/v1/studio/telemetry/runs");
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { runs: TelemetryRunSummary[] };
}

export async function fetchTelemetryRun(
  runId: string,
  limit = 500,
): Promise<TelemetryHistoryResponse> {
  const resp = await fetch(
    `/v1/studio/telemetry/runs/${encodeURIComponent(runId)}?limit=${encodeURIComponent(String(limit))}`,
  );
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as TelemetryHistoryResponse;
}

export async function ingestTelemetryPoints(
  runId: string,
  points: TelemetryPoint[],
): Promise<{ runId: string; ingested: number; diagnosis?: HardwareDiagnosis }> {
  const resp = await fetch(`/v1/studio/telemetry/runs/${encodeURIComponent(runId)}/points`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ points }),
  });
  if (!resp.ok) throw new Error(await parseApiError(resp));
  return (await resp.json()) as { runId: string; ingested: number; diagnosis?: HardwareDiagnosis };
}

export function subscribeHardwareTelemetry(
  runId: string,
  handlers: {
    onSnapshot?: (snap: TelemetryHistoryResponse) => void;
    onFrame?: (frame: TelemetryStreamFrame) => void;
    onError?: () => void;
  },
): () => void {
  if (typeof EventSource === "undefined") {
    return () => {};
  }
  const es = new EventSource(
    `/v1/studio/telemetry/runs/${encodeURIComponent(runId)}/stream`,
  );
  es.addEventListener("snapshot", (raw: MessageEvent) => {
    try {
      const parsed = JSON.parse(String(raw.data)) as TelemetryHistoryResponse;
      handlers.onSnapshot?.(parsed);
    } catch {
      // ignore malformed snapshot
    }
  });
  es.addEventListener("telemetry", (raw: MessageEvent) => {
    try {
      const parsed = JSON.parse(String(raw.data)) as TelemetryStreamFrame;
      handlers.onFrame?.(parsed);
    } catch {
      // ignore malformed frame
    }
  });
  es.onerror = () => {
    handlers.onError?.();
  };
  return () => {
    es.close();
  };
}
