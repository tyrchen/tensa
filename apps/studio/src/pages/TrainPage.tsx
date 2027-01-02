import {
  Activity,
  ArrowRightLeft,
  CheckCircle2,
  Download,
  Flame,
  History,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { formatBytes } from "../runtimeApi";
import { QuickTrainWizard } from "../components/QuickTrainWizard";
import { ArtifactRegistryPanel } from "../components/train/ArtifactRegistryPanel";
import { CartridgeRouterWorkbench } from "../components/train/CartridgeRouterWorkbench";
import { ClosedLoopFlywheelPanel } from "../components/train/ClosedLoopFlywheelPanel";
import { EvalArenaPanel } from "../components/train/EvalArenaPanel";
import { FlywheelLoopTracker } from "../components/train/FlywheelLoopTracker";
import { FlywheelPanel } from "../components/train/FlywheelPanel";
import { HardwareTelemetryPanel } from "../components/train/HardwareTelemetryPanel";
import { ScriptWorkbenchPanel } from "../components/train/ScriptWorkbenchPanel";
import { SdkQuickstartPanel } from "../components/train/SdkQuickstartPanel";
import { SessionPrimitivesPanel } from "../components/train/SessionPrimitivesPanel";
import { SessionRenderInspector } from "../components/train/SessionRenderInspector";
import { SweepParetoPanel } from "../components/train/SweepParetoPanel";
import { WorkerQueuePanel } from "../components/train/WorkerQueuePanel";
import type { PromotedTrainDataset } from "./DecidePage";
import {
  createTrainSession,
  deleteTrainSession,
  exportTrainSession,
  fetchTrainRunDetails,
  fetchTrainRuns,
  fetchTrainSessions,
  fetchWorkerStatus,
  runForwardBackward,
  runForwardOnly,
  runOptimStep,
  runSessionSample,
  subscribeTrainEvents,
  type SampledCompletion,
  type TrainEventRecord,
  type TrainRunDetailsResponse,
  type TrainRunRecord,
  type TrainSessionInfo,
} from "../trainApi";

interface MetricPoint {
  step: number;
  loss?: number;
  gradNorm?: number;
  ts: number;
}

function SvgMetricChart({
  points,
  metric,
  stroke,
  label,
}: {
  points: MetricPoint[];
  metric: "loss" | "gradNorm";
  stroke: string;
  label: string;
}) {
  const filtered = points.filter((p) => typeof p[metric] === "number" && Number.isFinite(p[metric]));
  if (filtered.length === 0) {
    return (
      <div className="flex h-40 w-full items-center justify-center rounded-xl border border-dashed border-black/10 bg-black/[0.015] text-xs text-[#7D7B74] dark:border-white/10 dark:bg-white/[0.02] dark:text-[#9E9C94]">
        Run a training step or connect an active session to stream live {label} telemetry.
      </div>
    );
  }

  const values = filtered.map((p) => p[metric] as number);
  const minV = Math.min(...values);
  const maxV = Math.max(...values);
  const span = Math.max(maxV - minV, 1e-4);
  const width = 640;
  const height = 160;
  const padX = 36;
  const padY = 18;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const coords = filtered.map((p, i) => {
    const x =
      filtered.length === 1 ? padX + innerW / 2 : padX + (i / (filtered.length - 1)) * innerW;
    const v = p[metric] as number;
    const y = padY + (1 - (v - minV) / span) * innerH;
    return { x, y, v, step: p.step };
  });
  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const latest = coords[coords.length - 1];

  return (
    <div className="w-full rounded-xl border border-black/8 bg-white/70 p-3 dark:border-white/10 dark:bg-[#1C1B19]">
      <div className="mb-1.5 flex items-center justify-between text-xs">
        <span className="font-medium text-[#141413] dark:text-[#F4F3EE]">{label}</span>
        <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
          min {minV.toFixed(4)} · max {maxV.toFixed(4)} · latest{" "}
          <strong style={{ color: stroke }}>{latest.v.toFixed(4)}</strong>
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-40 w-full overflow-visible">
        <line
          x1={padX}
          y1={padY}
          x2={width - padX}
          y2={padY}
          stroke="currentColor"
          strokeOpacity="0.1"
          strokeDasharray="4 4"
        />
        <line
          x1={padX}
          y1={height - padY}
          x2={width - padX}
          y2={height - padY}
          stroke="currentColor"
          strokeOpacity="0.1"
        />
        <polyline
          fill="none"
          stroke={stroke}
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={polyline}
        />
        {coords.map((c, idx) => (
          <circle key={`${c.step}-${idx}`} cx={c.x} cy={c.y} r="3.2" fill={stroke} />
        ))}
      </svg>
    </div>
  );
}

function formatUnix(ts?: number): string {
  if (!ts) return "—";
  try {
    return new Date(ts * 1000).toLocaleString();
  } catch {
    return String(ts);
  }
}

function meanOf(xs: number[]): number {
  if (xs.length === 0) return 0;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

const OVERLAY_COLORS = ["#D97757", "#10B981", "#3B82F6", "#8B5CF6"];

function parseRunMetricsSummary(metricsJson: string): {
  bestValNll?: number;
  finalTrainNll?: number;
  elapsedSecs?: number;
} {
  try {
    const m = JSON.parse(metricsJson) as Record<string, unknown>;
    const num = (...keys: string[]) => {
      for (const k of keys) {
        const v = m[k];
        if (typeof v === "number" && Number.isFinite(v)) return v;
      }
      return undefined;
    };
    return {
      bestValNll: num("bestValNll", "best_val_nll"),
      finalTrainNll: num("finalTrainNll", "final_train_nll", "final_loss"),
      elapsedSecs: num("elapsedSecs", "elapsed_secs"),
    };
  } catch {
    return {};
  }
}

function MultiRunOverlaySvg({
  series,
}: {
  series: { runId: string; label: string; color: string; points: { step: number; nll: number }[] }[];
}) {
  const nonEmpty = series.filter((s) => s.points.length > 0);
  if (nonEmpty.length === 0) return null;
  const allVals = nonEmpty.flatMap((s) => s.points.map((p) => p.nll));
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const spanV = Math.max(maxV - minV, 1e-4);
  const maxStep = Math.max(...nonEmpty.flatMap((s) => s.points.map((p) => p.step)), 1);
  const width = 640;
  const height = 170;
  const padX = 24;
  const padY = 16;
  const toX = (st: number) => padX + (st / maxStep) * (width - padX * 2);
  const toY = (v: number) => height - padY - ((v - minV) / spanV) * (height - padY * 2);

  return (
    <div className="w-full rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-3">
          {nonEmpty.map((s) => (
            <span
              key={s.runId}
              className="inline-flex items-center gap-1.5 font-mono text-[#141413] dark:text-[#F4F3EE]"
            >
              <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
        <span className="font-mono text-[#7D7B74]">
          range {minV.toFixed(3)} – {maxV.toFixed(3)} (lower is better)
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-44 w-full">
        {nonEmpty.map((s) => {
          const d = s.points
            .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p.nll).toFixed(1)}`)
            .join(" ");
          return (
            <path
              key={s.runId}
              d={d}
              fill="none"
              stroke={s.color}
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          );
        })}
      </svg>
    </div>
  );
}

export function TrainPage({
  onModelActivity,
  onOpenChat,
  promotedDataset = null,
}: {
  onModelActivity?: () => void;
  onOpenChat?: (modelId?: string) => void;
  promotedDataset?: PromotedTrainDataset | null;
}) {
  const [viewMode, setViewMode] = useState<
    | "wizard"
    | "artifacts"
    | "workbench"
    | "sweep"
    | "script"
    | "flywheel"
    | "arena"
    | "telemetry"
    | "workers"
    | "lab"
    | "sdk"
  >("wizard");
  const [externalDataset, setExternalDataset] = useState<PromotedTrainDataset | null>(null);

  useEffect(() => {
    if (promotedDataset) {
      setExternalDataset(promotedDataset);
      setViewMode("wizard");
    }
  }, [promotedDataset]);
  const [onlineWorkersCount, setOnlineWorkersCount] = useState<number>(0);
  const [queuedTasksCount, setQueuedTasksCount] = useState<number>(0);
  const [selectedRunDetails, setSelectedRunDetails] = useState<TrainRunDetailsResponse | null>(
    null,
  );
  const [compareRunIds, setCompareRunIds] = useState<string[]>([]);
  const [compareCache, setCompareCache] = useState<Record<string, TrainRunDetailsResponse>>({});
  const [loadingRunId, setLoadingRunId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<TrainSessionInfo[]>([]);
  const [maxSessions, setMaxSessions] = useState<number>(2);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [runs, setRuns] = useState<TrainRunRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Create session form
  const [modelInput, setModelInput] = useState<string>("deepseek-r1-1.5b");
  const [quant, setQuant] = useState<"q4" | "dynamic_q4" | "q8" | "bf16">("q4");
  const [rank, setRank] = useState<number>(16);
  const [loraPlus, setLoraPlus] = useState<number>(4.0);
  const [optim8bit, setOptim8bit] = useState<boolean>(true);
  const [creating, setCreating] = useState<boolean>(false);

  // Live SSE telemetry
  const [events, setEvents] = useState<TrainEventRecord[]>([]);
  const [metrics, setMetrics] = useState<MetricPoint[]>([]);
  const [chartTab, setChartTab] = useState<"loss" | "gradNorm">("loss");

  // Interactive 1-step & Export
  const [stepPrompt, setStepPrompt] = useState<string>("What is the capital of France?");
  const [stepCompletion, setStepCompletion] = useState<string>(" The capital of France is Paris.");
  const [stepLr, setStepLr] = useState<string>("3e-4");
  const [stepping, setStepping] = useState<boolean>(false);
  const [evalBusy, setEvalBusy] = useState<boolean>(false);
  const [exportDir, setExportDir] = useState<string>("./peft_studio_export");
  const [exporting, setExporting] = useState<boolean>(false);

  // Base vs LoRA A/B comparison
  const [abPrompt, setAbPrompt] = useState<string>("What is the capital of France?");
  const [abMaxTokens, setAbMaxTokens] = useState<number>(48);
  const [abBusy, setAbBusy] = useState<boolean>(false);
  const [abBase, setAbBase] = useState<SampledCompletion | null>(null);
  const [abLora, setAbLora] = useState<SampledCompletion | null>(null);

  const refreshAll = useCallback(async () => {
    setLoading(true);
    try {
      const [sessRes, runList, workerRes] = await Promise.all([
        fetchTrainSessions().catch(() => ({ sessions: [], maxSessions: 2 })),
        fetchTrainRuns(50),
        fetchWorkerStatus().catch(() => ({ workers: [], tasks: [] })),
      ]);
      setSessions(sessRes.sessions);
      setMaxSessions(sessRes.maxSessions);
      setRuns(runList);
      const nowS = Math.floor(Date.now() / 1000);
      setOnlineWorkersCount(
        workerRes.workers.filter((w) => nowS - w.lastSeenUnixSecs <= 180).length,
      );
      setQueuedTasksCount(
        workerRes.tasks.filter(
          (t) => t.status === "pending" || t.status === "leased" || t.status === "parked",
        ).length,
      );
      setSelectedId((prev) => {
        if (prev && sessRes.sessions.some((s) => s.sessionId === prev)) return prev;
        return sessRes.sessions[0]?.sessionId ?? null;
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
    const id = window.setInterval(() => {
      void fetchWorkerStatus()
        .then((workerRes) => {
          const nowS = Math.floor(Date.now() / 1000);
          setOnlineWorkersCount(
            workerRes.workers.filter((w) => nowS - w.lastSeenUnixSecs <= 180).length,
          );
          setQueuedTasksCount(
            workerRes.tasks.filter(
              (t) => t.status === "pending" || t.status === "leased" || t.status === "parked",
            ).length,
          );
        })
        .catch(() => {});
    }, 8000);
    return () => window.clearInterval(id);
  }, [refreshAll]);

  // Subscribe to SSE telemetry whenever selected session changes
  useEffect(() => {
    setEvents([]);
    setMetrics([]);
    setAbBase(null);
    setAbLora(null);
    if (!selectedId) return;
    const unsub = subscribeTrainEvents(selectedId, (ev) => {
      setEvents((prev) => [ev, ...prev].slice(0, 80));
      const data = ev.data ?? {};
      if (ev.kind === "forward_backward" && typeof data.meanNll === "number") {
        setMetrics((prev) =>
          [...prev, { step: ev.step, loss: data.meanNll as number, ts: ev.timestampMs }].slice(-200),
        );
      } else if (ev.kind === "optim_step" && typeof data.gradNorm === "number") {
        setMetrics((prev) =>
          [...prev, { step: ev.step, gradNorm: data.gradNorm as number, ts: ev.timestampMs }].slice(
            -200,
          ),
        );
        void refreshAll();
      } else if (ev.kind === "session_closed") {
        void refreshAll();
      }
    });
    return unsub;
  }, [selectedId, refreshAll]);

  const activeSession = useMemo(
    () => sessions.find((s) => s.sessionId === selectedId) ?? null,
    [sessions, selectedId],
  );

  const handleCreateSession = async () => {
    setCreating(true);
    setError(null);
    setNotice(null);
    try {
      const created = await createTrainSession({
        model: modelInput.trim(),
        quant,
        rank,
        loraPlus,
        optim8bit,
      });
      setSelectedId(created.sessionId);
      setMetrics([]);
      setEvents([]);
      setNotice(`Session ${created.sessionId} ready on ${created.device}`);
      await refreshAll();
      onModelActivity?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  };

  const handleDeleteSession = async (id: string) => {
    setError(null);
    try {
      await deleteTrainSession(id);
      setNotice(`Closed session ${id} and released GPU memory.`);
      await refreshAll();
      onModelActivity?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleForwardEval = async () => {
    if (!activeSession) return;
    setEvalBusy(true);
    setError(null);
    setNotice(null);
    try {
      const fwd = await runForwardOnly(activeSession.sessionId, stepPrompt, stepCompletion);
      setNotice(
        `Forward-only eval: mean NLL=${fwd.meanNll.toFixed(4)} (${fwd.supervisedTokens} supervised tokens, weights unchanged).`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setEvalBusy(false);
    }
  };

  const handleRunStep = async () => {
    if (!activeSession) return;
    setStepping(true);
    setError(null);
    setNotice(null);
    try {
      const lrNum = Number(stepLr);
      if (!Number.isFinite(lrNum) || lrNum <= 0) {
        throw new Error("Learning rate must be a positive number (e.g. 3e-4)");
      }
      const fb = await runForwardBackward(activeSession.sessionId, stepPrompt, stepCompletion);
      const opt = await runOptimStep(activeSession.sessionId, lrNum);
      setNotice(
        `Step ${opt.step} complete: mean_nll=${fb.meanNll.toFixed(4)}, grad_norm=${opt.gradNorm.toFixed(3)}`,
      );
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStepping(false);
    }
  };

  const handleExport = async () => {
    if (!activeSession) return;
    setExporting(true);
    setError(null);
    setNotice(null);
    try {
      await exportTrainSession(activeSession.sessionId, exportDir.trim());
      setNotice(`Exported standard HuggingFace PEFT adapter to ${exportDir.trim()}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const handleCompareAB = async () => {
    if (!activeSession) return;
    setAbBusy(true);
    setError(null);
    try {
      const baseRes = await runSessionSample(
        activeSession.sessionId,
        abPrompt,
        "base",
        abMaxTokens,
        0.0,
      );
      const loraRes = await runSessionSample(
        activeSession.sessionId,
        abPrompt,
        "current",
        abMaxTokens,
        0.0,
      );
      setAbBase(baseRes.completions[0] ?? null);
      setAbLora(loraRes.completions[0] ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAbBusy(false);
    }
  };

  const latestLoss = [...metrics].reverse().find((m) => m.loss !== undefined)?.loss;
  const latestGrad = [...metrics].reverse().find((m) => m.gradNorm !== undefined)?.gradNorm;

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-y-auto bg-[#FAF9F5] p-5 dark:bg-[#141413]">
      <div className="w-full min-w-0 space-y-5">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#D97757]/15 text-[#D97757]">
              <Flame className="h-5 w-5" />
            </div>
            <div>
              <h1 className="font-serif-editorial text-xl font-semibold tracking-tight text-[#141413] dark:text-[#F4F3EE]">
                Fine-Tune Studio
              </h1>
              <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                Foolproof single-GPU training: Production Traces, Smart Advisor (QLoRA / Full-FT /
                QAT / 1 MiB Distill), Worker Queue, tensa.artifact/1 Verification &amp; 7-Primitive
                Lab
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex flex-wrap rounded-xl border border-black/10 bg-white p-0.5 text-xs dark:border-white/12 dark:bg-[#1F1E1C]">
              {(
                [
                  ["wizard", "Guided Fine-Tuning"],
                  ["artifacts", "Artifacts & Gates"],
                  ["workbench", "Cartridges & Router"],
                  ["sweep", "Sweep & Pareto"],
                  ["script", "Script Workbench"],
                  ["flywheel", "Data & Eval Flywheel"],
                  ["arena", "Eval Diff & Arena"],
                  ["telemetry", "Hardware Telemetry"],
                  [
                    "workers",
                    `Workers & Queue${onlineWorkersCount > 0 || queuedTasksCount > 0 ? ` (${onlineWorkersCount}/${queuedTasksCount})` : ""}`,
                  ],
                  ["lab", "Interactive Lab"],
                  ["sdk", "SDK & CLI"],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setViewMode(mode)}
                  className={`rounded-lg px-3 py-1 font-medium transition ${
                    viewMode === mode
                      ? "bg-[#D97757] text-white"
                      : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => void refreshAll()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white px-3 py-1.5 text-xs font-medium text-[#141413] transition hover:bg-black/5 disabled:opacity-50 dark:border-white/12 dark:bg-[#1F1E1C] dark:text-[#F4F3EE] dark:hover:bg-white/10"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {/* Status banners */}
        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-xs text-red-700 dark:text-red-300">
            {error}
          </div>
        )}
        {notice && (
          <div className="flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-800 dark:text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{notice}</span>
          </div>
        )}

        {viewMode === "wizard" && (
          <div className="w-full min-w-0 space-y-5">
            <FlywheelLoopTracker
              onNotice={setNotice}
              onError={setError}
              onOpenChat={onOpenChat}
              onModelActivity={onModelActivity}
            />
            <QuickTrainWizard
              onNotice={setNotice}
              onError={setError}
              onOpenChat={onOpenChat}
              onModelActivity={onModelActivity}
              onOpenWorkers={() => setViewMode("workers")}
              onlineWorkersCount={onlineWorkersCount}
              externalDataset={externalDataset}
            />
            {runs.length > 0 && (
              <div className="w-full min-w-0 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <History className="h-4 w-4 text-[#D97757]" />
                    <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      Recent Experiments Comparison ({runs.length})
                    </h2>
                  </div>
                  <span className="text-[11px] text-[#7D7B74]">
                    Check 2–4 runs to overlay curves · click a row to replay Before/After samples
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-black/8 text-[11px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                        <th className="py-2 pr-2">Cmp</th>
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 pr-3">Mode</th>
                        <th className="py-2 pr-3">Config</th>
                        <th className="py-2 pr-3">Val NLL</th>
                        <th className="py-2 pr-3">Train NLL</th>
                        <th className="py-2 pr-3">Time</th>
                        <th className="py-2 pr-3">Status</th>
                        <th className="py-2 pr-3">Output</th>
                        <th className="py-2">Started</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-black/6 dark:divide-white/8">
                      {runs.slice(0, 12).map((r) => {
                        const ms = parseRunMetricsSummary(r.metricsJson);
                        const checked = compareRunIds.includes(r.runId);
                        return (
                          <tr
                            key={r.runId}
                            onClick={() => {
                              setLoadingRunId(r.runId);
                              void fetchTrainRunDetails(r.runId)
                                .then((d) => {
                                  setSelectedRunDetails(d);
                                  setCompareCache((prev) => ({ ...prev, [r.runId]: d }));
                                })
                                .catch((e) =>
                                  setError(e instanceof Error ? e.message : String(e)),
                                )
                                .finally(() => setLoadingRunId(null));
                            }}
                            className={`cursor-pointer transition hover:bg-black/[0.025] dark:hover:bg-white/[0.03] ${
                              selectedRunDetails?.runId === r.runId
                                ? "bg-[#FFF8F5] dark:bg-[#241B17]"
                                : ""
                            } text-[#141413] dark:text-[#F4F3EE]`}
                          >
                            <td
                              className="py-2 pr-2"
                              onClick={(e) => e.stopPropagation()}
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => {
                                  if (checked) {
                                    setCompareRunIds((prev) => prev.filter((id) => id !== r.runId));
                                  } else {
                                    setCompareRunIds((prev) => [...prev.slice(-3), r.runId]);
                                    if (!compareCache[r.runId]) {
                                      void fetchTrainRunDetails(r.runId)
                                        .then((d) =>
                                          setCompareCache((prev) => ({ ...prev, [r.runId]: d })),
                                        )
                                        .catch(() => {});
                                    }
                                  }
                                }}
                                aria-label={`Compare ${r.runId}`}
                                className="accent-[#D97757]"
                              />
                            </td>
                            <td className="py-2 pr-3 font-mono text-[11px]">
                              {loadingRunId === r.runId ? "Loading… " : ""}
                              {r.model}
                            </td>
                            <td className="py-2 pr-3 uppercase text-[11px]">{r.mode}</td>
                            <td className="py-2 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                              {r.quant} · r={r.rank}
                            </td>
                            <td className="py-2 pr-3 font-mono text-[11px] text-emerald-700 dark:text-emerald-300">
                              {ms.bestValNll !== undefined ? ms.bestValNll.toFixed(4) : "—"}
                            </td>
                            <td className="py-2 pr-3 font-mono text-[11px] text-[#D97757]">
                              {ms.finalTrainNll !== undefined ? ms.finalTrainNll.toFixed(4) : "—"}
                            </td>
                            <td className="py-2 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                              {ms.elapsedSecs !== undefined ? `${ms.elapsedSecs.toFixed(1)}s` : "—"}
                            </td>
                            <td className="py-2 pr-3">
                              <span
                                className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                                  r.status === "succeeded"
                                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                    : r.status === "failed"
                                      ? "bg-red-500/15 text-red-700 dark:text-red-300"
                                      : "bg-[#D97757]/15 text-[#D97757]"
                                }`}
                              >
                                {r.status}
                              </span>
                            </td>
                            <td className="max-w-[200px] truncate py-2 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                              {r.outDir}
                            </td>
                            <td className="py-2 font-mono text-[11px] text-[#7D7B74]">
                              {formatUnix(r.startedAt)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {compareRunIds.length >= 2 && (
                  <div className="mt-4 space-y-2 border-t border-black/8 pt-3 dark:border-white/10">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        Multi-Run Loss Curve Overlay ({compareRunIds.length} runs)
                      </span>
                      <button
                        type="button"
                        onClick={() => setCompareRunIds([])}
                        className="text-[11px] text-[#7D7B74] hover:text-[#141413]"
                      >
                        Clear Comparison
                      </button>
                    </div>
                    <MultiRunOverlaySvg
                      series={compareRunIds.map((id, idx) => {
                        const row = runs.find((x) => x.runId === id);
                        const det = compareCache[id];
                        const pts = (det?.metrics ?? [])
                          .filter((m) => typeof m.nll === "number")
                          .map((m) => ({ step: m.step, nll: m.nll as number }));
                        return {
                          runId: id,
                          label: row ? `${row.model} (r=${row.rank} ${row.quant})` : id,
                          color: OVERLAY_COLORS[idx % OVERLAY_COLORS.length],
                          points: pts,
                        };
                      })}
                    />
                  </div>
                )}

                {selectedRunDetails && (
                  <div className="mt-4 space-y-3 border-t border-black/8 pt-3 dark:border-white/10">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        Historical Replay ·{" "}
                        <span className="font-mono font-normal text-[#6B6A64]">
                          {selectedRunDetails.runId}
                        </span>
                      </span>
                      <button
                        type="button"
                        onClick={() => setSelectedRunDetails(null)}
                        className="text-[11px] text-[#7D7B74] hover:text-[#141413]"
                      >
                        Close
                      </button>
                    </div>
                    <SvgMetricChart
                      points={selectedRunDetails.metrics
                        .filter((m) => typeof m.nll === "number")
                        .map((m) => ({ step: m.step, loss: m.nll, ts: m.step }))}
                      metric="loss"
                      stroke="#D97757"
                      label="Saved Training / Eval Error (NLL)"
                    />
                    {selectedRunDetails.report?.comparisons &&
                      selectedRunDetails.report.comparisons.length > 0 && (
                        <div className="space-y-2 pt-1">
                          <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                            Saved Before vs After Held-Out Samples
                          </div>
                          <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
                            {selectedRunDetails.report.comparisons.map((c, idx) => (
                              <div
                                key={`hist-cmp-${idx}`}
                                className="flex min-w-0 flex-col gap-1.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]"
                              >
                                <div className="truncate font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                                  Q: {c.prompt}
                                </div>
                                <div className="rounded-lg border border-black/8 bg-white p-2 dark:border-white/10 dark:bg-[#1A1917]">
                                  <div className="text-[10px] font-semibold uppercase text-[#7D7B74]">
                                    Base
                                  </div>
                                  <div className="mt-0.5 break-words font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                                    {c.baseOutput || "(empty)"}
                                  </div>
                                </div>
                                <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-2">
                                  <div className="text-[10px] font-semibold uppercase text-emerald-700 dark:text-emerald-300">
                                    Fine-Tuned
                                  </div>
                                  <div className="mt-0.5 break-words font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                                    {c.tunedOutput || "(empty)"}
                                  </div>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {viewMode === "artifacts" && (
          <ArtifactRegistryPanel
            onNotice={setNotice}
            onError={setError}
            onOpenChat={onOpenChat}
            onModelActivity={onModelActivity}
          />
        )}

        {viewMode === "workbench" && (
          <CartridgeRouterWorkbench
            onNotice={setNotice}
            onError={setError}
            onOpenWorkers={() => setViewMode("workers")}
          />
        )}

        {viewMode === "sweep" && (
          <SweepParetoPanel
            onNotice={setNotice}
            onError={setError}
            onOpenArtifacts={() => setViewMode("artifacts")}
          />
        )}

        {viewMode === "script" && <ScriptWorkbenchPanel onError={setError} />}

        {viewMode === "lab" && (
          <>
            <div className="rounded-xl border border-black/8 bg-white px-3.5 py-2 text-xs text-[#6B6A64] dark:border-white/10 dark:bg-[#1A1917] dark:text-[#9E9C94]">
              <strong className="text-[#141413] dark:text-[#F4F3EE]">Advanced API Lab</strong>{" "}
              exposes the low-level 7-primitive HTTP/SSE Trainer API (
              <code className="font-mono">/v1/train/sessions/*</code>) for custom multi-turn agent
              RL or external distillation scripts. For standard SFT/DPO/GRPO fine-tuning, use{" "}
              <button
                type="button"
                onClick={() => setViewMode("wizard")}
                className="font-medium text-[#D97757] hover:underline"
              >
                Guided Fine-Tuning
              </button>
              .
            </div>

        {/* Top KPI Row (full width 4-col grid) */}
        <div className="grid w-full grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#7D7B74]">
              Active Sessions
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-[#141413] dark:text-[#F4F3EE]">
              {sessions.length}{" "}
              <span className="text-sm font-normal text-[#7D7B74]">/ {maxSessions}</span>
            </div>
          </div>
          <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#7D7B74]">
              Selected Step
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-[#141413] dark:text-[#F4F3EE]">
              {activeSession ? activeSession.step : "—"}
            </div>
          </div>
          <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#7D7B74]">
              Latest Loss / Grad Norm
            </div>
            <div className="mt-1 font-mono text-lg font-semibold text-[#D97757]">
              {latestLoss !== undefined ? latestLoss.toFixed(4) : "—"}
              <span className="mx-1.5 text-[#7D7B74]">/</span>
              <span className="text-[#3B82F6]">
                {latestGrad !== undefined ? latestGrad.toFixed(3) : "—"}
              </span>
            </div>
          </div>
          <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#7D7B74]">
              Recorded CLI Runs
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold text-[#141413] dark:text-[#F4F3EE]">
              {runs.length}
            </div>
          </div>
        </div>

        {/* Row 1: Session Launcher + Live Telemetry Chart */}
        <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
          {/* Left 5 cols: Create & Active Sessions */}
          <div className="flex min-w-0 flex-col gap-4 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                <Plus className="h-4 w-4 text-[#D97757]" />
                Interactive Training Sessions
              </h2>
              <span className="font-mono text-[11px] text-[#7D7B74]">/v1/train/sessions</span>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <label className="sm:col-span-2">
                <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                  Model Directory or Preset
                </span>
                <input
                  value={modelInput}
                  onChange={(e) => setModelInput(e.target.value)}
                  placeholder="deepseek-r1-1.5b or /path/to/model"
                  className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                />
              </label>
              <label>
                <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                  Base Quantization
                </span>
                <select
                  value={quant}
                  onChange={(e) =>
                    setQuant(e.target.value as "q4" | "dynamic_q4" | "q8" | "bf16")
                  }
                  className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                >
                  <option value="q4">Q4 QLoRA (smallest VRAM)</option>
                  <option value="dynamic_q4">Dynamic Q4 (BF16 sensitive layers)</option>
                  <option value="q8">Q8 QLoRA</option>
                  <option value="bf16">BF16 Full Base</option>
                </select>
              </label>
              <label>
                <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                  LoRA Rank / LoRA+
                </span>
                <div className="flex gap-2">
                  <input
                    type="number"
                    min={1}
                    max={256}
                    value={rank}
                    onChange={(e) => setRank(Number(e.target.value) || 16)}
                    className="w-1/2 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                  />
                  <input
                    type="number"
                    step={0.5}
                    min={1}
                    max={16}
                    value={loraPlus}
                    onChange={(e) => setLoraPlus(Number(e.target.value) || 1)}
                    className="w-1/2 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                  />
                </div>
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="inline-flex items-center gap-2 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                <input
                  type="checkbox"
                  checked={optim8bit}
                  onChange={(e) => setOptim8bit(e.target.checked)}
                  className="accent-[#D97757]"
                />
                8-bit AdamW (3.94x smaller optimizer state)
              </label>
              <button
                type="button"
                onClick={() => void handleCreateSession()}
                disabled={creating || !modelInput.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-[#c56343] disabled:opacity-50"
              >
                {creating ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                Start Session
              </button>
            </div>

            {/* Active Session Cards */}
            <div className="space-y-2 border-t border-black/8 pt-3 dark:border-white/10">
              {sessions.length === 0 ? (
                <p className="text-xs text-[#7D7B74]">
                  No active GPU training sessions. Start one above or connect via{" "}
                  <code className="font-mono">POST /v1/train/sessions</code>.
                </p>
              ) : (
                sessions.map((s) => {
                  const selected = s.sessionId === selectedId;
                  return (
                    <div
                      key={s.sessionId}
                      onClick={() => setSelectedId(s.sessionId)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") setSelectedId(s.sessionId);
                      }}
                      className={`cursor-pointer rounded-xl border p-3 transition ${
                        selected
                          ? "border-[#D97757] bg-[#D97757]/8"
                          : "border-black/8 bg-[#FAF9F5] hover:border-black/20 dark:border-white/10 dark:bg-[#141413]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="min-w-0">
                          <div className="truncate font-mono text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                            {s.sessionId} · {s.modelType} ({s.numLayers}L)
                          </div>
                          <div className="mt-0.5 truncate text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                            step {s.step} · base {formatBytes(s.baseMemoryBytes)} + trainer{" "}
                            {formatBytes(s.trainerMemoryBytes)} · {(s.trainableParams / 1e6).toFixed(2)}M
                            LoRA
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDeleteSession(s.sessionId);
                          }}
                          title="Close session and release GPU memory"
                          className="rounded-lg p-1.5 text-[#7D7B74] transition hover:bg-red-500/15 hover:text-red-600"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {/* Right 7 cols: Live SSE Charts & Event Stream */}
          <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                <Activity className="h-4 w-4 text-[#D97757]" />
                Live SSE Telemetry
              </h2>
              <div className="inline-flex rounded-xl border border-black/10 bg-[#FAF9F5] p-0.5 text-xs dark:border-white/10 dark:bg-[#141413]">
                <button
                  type="button"
                  onClick={() => setChartTab("loss")}
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    chartTab === "loss"
                      ? "bg-white text-[#D97757] shadow-sm dark:bg-[#242320]"
                      : "text-[#6B6A64]"
                  }`}
                >
                  NLL Loss
                </button>
                <button
                  type="button"
                  onClick={() => setChartTab("gradNorm")}
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    chartTab === "gradNorm"
                      ? "bg-white text-[#3B82F6] shadow-sm dark:bg-[#242320]"
                      : "text-[#6B6A64]"
                  }`}
                >
                  Grad Norm
                </button>
              </div>
            </div>

            <SvgMetricChart
              points={metrics}
              metric={chartTab}
              stroke={chartTab === "loss" ? "#D97757" : "#3B82F6"}
              label={chartTab === "loss" ? "Mean NLL Loss" : "Global L2 Grad Norm"}
            />

            <div className="max-h-36 overflow-y-auto rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 font-mono text-[11px] dark:border-white/10 dark:bg-[#141413]">
              {events.length === 0 ? (
                <div className="text-[#7D7B74]">Waiting for SSE events…</div>
              ) : (
                events.slice(0, 15).map((ev, idx) => (
                  <div
                    key={`${ev.timestampMs}-${idx}`}
                    className="flex items-center justify-between gap-2 border-b border-black/5 py-1 last:border-b-0 dark:border-white/5"
                  >
                    <span className="font-semibold text-[#D97757]">{ev.kind}</span>
                    <span className="truncate text-[#6B6A64] dark:text-[#9E9C94]">
                      step={ev.step} {JSON.stringify(ev.data)}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Row 2: Interactive 1-Step Playground + Base vs LoRA A/B Comparison */}
        <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
          {/* Interactive Step & Export */}
          <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Sparkles className="h-4 w-4 text-[#D97757]" />
              Interactive Fine-Tune Step &amp; PEFT Export
            </h2>
            <label>
              <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                Prompt
              </span>
              <textarea
                rows={2}
                value={stepPrompt}
                onChange={(e) => setStepPrompt(e.target.value)}
                className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] p-2.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </label>
            <label>
              <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                Supervised Target Completion
              </span>
              <textarea
                rows={2}
                value={stepCompletion}
                onChange={(e) => setStepCompletion(e.target.value)}
                className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] p-2.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </label>
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={stepLr}
                onChange={(e) => setStepLr(e.target.value)}
                className="w-24 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                title="Learning rate"
              />
              <button
                type="button"
                onClick={() => void handleRunStep()}
                disabled={!activeSession || stepping}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#141413] px-3.5 py-1.5 text-xs font-semibold text-white transition hover:opacity-90 disabled:opacity-40 dark:bg-[#F4F3EE] dark:text-[#141413]"
              >
                {stepping ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                Run 1 Step (Fwd+Bwd+Optim)
              </button>
              <button
                type="button"
                onClick={() => void handleForwardEval()}
                disabled={!activeSession || evalBusy}
                className="inline-flex items-center gap-1.5 rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 text-xs font-medium text-[#141413] transition hover:border-[#D97757] disabled:opacity-40 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              >
                {evalBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                Forward Eval
              </button>
            </div>
            <div className="flex flex-wrap items-center gap-2 border-t border-black/8 pt-3 dark:border-white/10">
              <input
                value={exportDir}
                onChange={(e) => setExportDir(e.target.value)}
                className="min-w-0 flex-1 rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                placeholder="./peft_out"
              />
              <button
                type="button"
                onClick={() => void handleExport()}
                disabled={!activeSession || exporting || !exportDir.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#D97757]/40 bg-[#D97757]/12 px-3 py-1.5 text-xs font-semibold text-[#D97757] transition hover:bg-[#D97757]/20 disabled:opacity-40"
              >
                {exporting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Download className="h-3.5 w-3.5" />
                )}
                Export PEFT
              </button>
            </div>
          </div>

          {/* Base vs Current LoRA Side-by-Side A/B */}
          <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                <ArrowRightLeft className="h-4 w-4 text-[#D97757]" />
                Base vs Current LoRA A/B Comparison
              </h2>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={8}
                  max={512}
                  value={abMaxTokens}
                  onChange={(e) => setAbMaxTokens(Number(e.target.value) || 48)}
                  className="w-20 rounded-xl border border-black/12 bg-[#FAF9F5] px-2.5 py-1 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                  title="Max new tokens"
                />
                <button
                  type="button"
                  onClick={() => void handleCompareAB()}
                  disabled={!activeSession || abBusy || !abPrompt.trim()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-[#c56343] disabled:opacity-40"
                >
                  {abBusy ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <ArrowRightLeft className="h-3.5 w-3.5" />
                  )}
                  Compare A/B
                </button>
              </div>
            </div>

            <input
              value={abPrompt}
              onChange={(e) => setAbPrompt(e.target.value)}
              placeholder="Enter an evaluation prompt to compare base weights vs current LoRA..."
              className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-2 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />

            <div className="grid min-w-0 grid-cols-1 gap-3 md:grid-cols-2">
              <div className="rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[#6B6A64] dark:text-[#9E9C94]">
                    BASE MODEL (LoRA OFF)
                  </span>
                  {abBase && (
                    <span className="font-mono text-[#7D7B74]">
                      avg lp {meanOf(abBase.samplingLogprobs).toFixed(3)} · H{" "}
                      {meanOf(abBase.entropies).toFixed(2)}
                    </span>
                  )}
                </div>
                <pre className="min-h-24 whitespace-pre-wrap break-words font-mono text-xs text-[#141413] dark:text-[#F4F3EE]">
                  {abBase ? (abBase.text ?? abBase.completionIds.join(", ")) : "Click Compare A/B to sample."}
                </pre>
              </div>
              <div className="rounded-xl border border-[#D97757]/30 bg-[#D97757]/5 p-3">
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[#D97757]">
                    CURRENT LoRA (STEP {activeSession?.step ?? 0})
                  </span>
                  {abLora && (
                    <span className="font-mono text-[#D97757]">
                      avg lp {meanOf(abLora.samplingLogprobs).toFixed(3)} · H{" "}
                      {meanOf(abLora.entropies).toFixed(2)}
                    </span>
                  )}
                </div>
                <pre className="min-h-24 whitespace-pre-wrap break-words font-mono text-xs text-[#141413] dark:text-[#F4F3EE]">
                  {abLora ? (abLora.text ?? abLora.completionIds.join(", ")) : "Click Compare A/B to sample."}
                </pre>
              </div>
            </div>
          </div>
        </div>

        {/* Row 2.4: Snapshots, Disk State Checkpoints & Multi-Turn Agent Rollout Debugger */}
        <SessionPrimitivesPanel
          session={activeSession}
          onSessionUpdated={() => {
            void refreshAll();
            onModelActivity?.();
          }}
          onNotice={setNotice}
          onError={setError}
        />

        {/* Row 2.5: /render Chat Template & SHA-256 Probe Inspector */}
        <SessionRenderInspector
          sessionId={activeSession?.sessionId ?? null}
          onError={setError}
        />

        {/* Row 3: Full-Width SQLite Training Run History */}
        <div className="w-full min-w-0 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <History className="h-4 w-4 text-[#D97757]" />
              Local Training Run History (SQLite)
            </h2>
            <span className="font-mono text-[11px] text-[#7D7B74]">
              GET /v1/train/runs · tensa train runs
            </span>
          </div>
          {runs.length === 0 ? (
            <p className="text-xs text-[#7D7B74]">
              No CLI training runs recorded yet. Run{" "}
              <code className="font-mono">
                tensa train sft --model deepseek-r1-1.5b --data sft.jsonl --out ./peft_sft
              </code>{" "}
              to populate this table automatically.
            </p>
          ) : (
            <div className="w-full overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-black/8 text-[11px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                    <th className="py-2 pr-3">Run ID</th>
                    <th className="py-2 pr-3">Mode</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Quant / Rank</th>
                    <th className="py-2 pr-3">Metrics</th>
                    <th className="py-2">Started</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr
                      key={r.runId}
                      className="border-b border-black/5 last:border-b-0 dark:border-white/5"
                    >
                      <td className="py-2 pr-3 font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                        {r.runId}
                      </td>
                      <td className="py-2 pr-3">
                        <span className="rounded-md bg-[#D97757]/12 px-2 py-0.5 font-mono text-[11px] font-medium text-[#D97757]">
                          {r.mode}
                        </span>
                      </td>
                      <td className="py-2 pr-3">
                        <span
                          className={`rounded-md px-2 py-0.5 font-mono text-[11px] font-medium ${
                            r.status === "succeeded"
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                              : r.status === "failed"
                                ? "bg-red-500/15 text-red-700 dark:text-red-300"
                                : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                          }`}
                        >
                          {r.status}
                        </span>
                      </td>
                      <td className="max-w-xs truncate py-2 pr-3 font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                        {r.model}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        {r.quant} / r={r.rank}
                      </td>
                      <td className="max-w-md truncate py-2 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        {r.metricsJson}
                      </td>
                      <td className="whitespace-nowrap py-2 text-[11px] text-[#7D7B74]">
                        {formatUnix(r.startedAt)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
          </>
        )}

        {viewMode === "flywheel" && (
          <div className="w-full min-w-0 space-y-6">
            <ClosedLoopFlywheelPanel onNotice={setNotice} onError={setError} />
            <FlywheelPanel
              onNotice={setNotice}
              onError={setError}
              onSelectDataset={(trainPath, evalPath) => {
                setExternalDataset({ trainPath, evalPath, nonce: Date.now() });
                setViewMode("wizard");
              }}
            />
          </div>
        )}

        {viewMode === "arena" && <EvalArenaPanel onNotice={setNotice} onError={setError} />}

        {viewMode === "telemetry" && (
          <HardwareTelemetryPanel onNotice={setNotice} onError={setError} />
        )}

        {viewMode === "workers" && (
          <WorkerQueuePanel onNotice={setNotice} onError={setError} />
        )}

        {viewMode === "sdk" && <SdkQuickstartPanel />}
      </div>
    </div>
  );
}
