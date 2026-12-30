import {
  Activity,
  Cpu,
  Database,
  Flame,
  Loader2,
  MessageSquare,
  Pause,
  Pin,
  Play,
  Power,
  RefreshCw,
  Trash2,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import {
  cancelRuntimeJob,
  deleteHybridState,
  fetchHybridStates,
  formatBytes,
  type HybridStateEntry,
  type JobRecord,
  loadRuntimeModel,
  type ModelSnapshot,
  type RuntimeStatus,
  unloadRuntimeModel,
} from "../runtimeApi";
import {
  cancelOrDeleteTrainJob,
  deleteTrainSession,
  pauseTrainJob,
  resumeTrainJob,
  unmountLiveAdapter,
  type MountedAdapterStatus,
  type TrainJobInfo,
  type TrainSessionInfo,
} from "../trainApi";

interface RuntimePageProps {
  status: RuntimeStatus | null;
  models: ModelSnapshot[];
  jobs: JobRecord[];
  trainJobs?: TrainJobInfo[];
  trainSessions?: TrainSessionInfo[];
  mountedAdapter?: MountedAdapterStatus | null;
  onOpenTrain?: () => void;
  onOpenChat?: (modelId?: string) => void;
  onRefresh: () => void;
}

export function RuntimePage({
  status,
  models,
  jobs,
  trainJobs = [],
  trainSessions = [],
  mountedAdapter = null,
  onOpenTrain,
  onOpenChat,
  onRefresh,
}: RuntimePageProps) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ttlByModel, setTtlByModel] = useState<Record<string, string>>({});
  const [states, setStates] = useState<HybridStateEntry[]>([]);

  const refreshStates = useCallback(async () => {
    const list = await fetchHybridStates();
    setStates(list);
  }, []);

  useEffect(() => {
    void refreshStates();
  }, [refreshStates, models]);

  const handleLoad = async (modelId: string, pin: boolean) => {
    setBusyId(modelId);
    setError(null);
    try {
      const rawTtl = ttlByModel[modelId]?.trim();
      const parsedTtl = rawTtl ? Number(rawTtl) : undefined;
      await loadRuntimeModel(
        modelId,
        pin,
        parsedTtl !== undefined && Number.isFinite(parsedTtl) && parsedTtl >= 0
          ? Math.floor(parsedTtl)
          : undefined,
      );
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  const handleUnload = async (modelId?: string, all = false) => {
    setBusyId(all ? "__all__" : modelId ?? null);
    setError(null);
    try {
      await unloadRuntimeModel(modelId, all);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  const handleCancel = async (jobId: string) => {
    setBusyId(jobId);
    try {
      await cancelRuntimeJob(jobId);
      onRefresh();
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteState = async (stateId: string) => {
    await deleteHybridState(stateId);
    await refreshStates();
  };

  const effectiveBudgetBytes =
    status?.effectiveBudgetBytes && status.effectiveBudgetBytes > 0
      ? status.effectiveBudgetBytes
      : (status?.memoryBudgetBytes ?? 0);
  const allocatedPct =
    status && effectiveBudgetBytes > 0
      ? Math.min(100, Math.round((status.deviceAllocatedBytes / effectiveBudgetBytes) * 100))
      : 0;
  const pressureTier = status?.memoryPressure?.toLowerCase();
  const activeTrainJobs = trainJobs.filter(
    (j) => j.status === "running" || j.status === "paused",
  );
  const sessionVramBytes = trainSessions.reduce(
    (acc, s) => acc + s.baseMemoryBytes + s.trainerMemoryBytes,
    0,
  );

  const handleTogglePauseTrain = async (job: TrainJobInfo) => {
    setBusyId(job.jobId);
    setError(null);
    try {
      if (job.status === "paused") {
        await resumeTrainJob(job.jobId);
      } else {
        await pauseTrainJob(job.jobId);
      }
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  const handleCancelTrain = async (jobId: string) => {
    setBusyId(jobId);
    setError(null);
    try {
      await cancelOrDeleteTrainJob(jobId);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteTrainSession = async (sessionId: string) => {
    setBusyId(sessionId);
    setError(null);
    try {
      await deleteTrainSession(sessionId);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  const handleUnmountAdapter = async () => {
    setBusyId("__unmount_adapter__");
    setError(null);
    try {
      await unmountLiveAdapter();
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-y-auto bg-[#FAF9F5] p-5 dark:bg-[#141413]">
      <div className="w-full space-y-5">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#D97757]/15 text-[#D97757]">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h1 className="font-serif-editorial text-xl font-semibold tracking-tight text-[#141413] dark:text-[#F4F3EE]">
                Runtime Control Plane
              </h1>
              <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                Shared GPU memory budget, on-demand model pinning &amp; TTL eviction, live async
                jobs, and Qwen4 Hybrid State pool
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                onRefresh();
                void refreshStates();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#E5E2D9] bg-white px-3 py-1.5 text-xs font-medium transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:hover:bg-[#262624]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
            <button
              type="button"
              disabled={busyId !== null}
              onClick={() => void handleUnload(undefined, true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-amber-600/40 bg-amber-500/10 px-3 py-1.5 text-xs font-semibold text-amber-700 transition hover:bg-amber-500/20 disabled:opacity-50 dark:text-amber-300"
            >
              <Power className="h-3.5 w-3.5" />
              Unload All Idle
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-xs text-red-600 dark:text-red-300">
            {error}
          </div>
        )}

        {/* Top KPI Row */}
        {status && (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="text-[11px] font-medium text-[#8C8A82]">GPU Device</div>
              <div className="mt-1 font-serif-editorial text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {status.deviceName}
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[#6B6A64] uppercase dark:text-[#9E9C94]">
                {status.backend}
                {status.metalTier ? ` · ${status.metalTier}` : ""}
              </div>
            </div>

            <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="flex items-center justify-between text-[11px] font-medium text-[#8C8A82]">
                <span>VRAM / Unified Memory</span>
                <div className="flex items-center gap-1.5">
                  {pressureTier && (
                    <span
                      className={`rounded-full px-1.5 py-0.2 font-mono text-[10px] font-semibold uppercase ${
                        pressureTier === "critical"
                          ? "bg-red-500/15 text-red-700 dark:text-red-300"
                          : pressureTier === "warning"
                            ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                            : "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                      }`}
                    >
                      {pressureTier}
                    </span>
                  )}
                  <span className="font-mono text-[#D97757]">{allocatedPct}%</span>
                </div>
              </div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {formatBytes(status.deviceAllocatedBytes)}{" "}
                <span className="text-xs font-normal text-[#8C8A82]">
                  / {formatBytes(effectiveBudgetBytes)}
                </span>
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#ECE9DF] dark:bg-[#262624]">
                <div
                  className={`h-full rounded-full transition-all ${
                    pressureTier === "critical" || allocatedPct >= 85
                      ? "bg-red-500"
                      : pressureTier === "warning" || allocatedPct >= 65
                        ? "bg-amber-500"
                        : "bg-[#D97757]"
                  }`}
                  style={{ width: `${allocatedPct}%` }}
                />
              </div>
              {(status.systemAvailableBytes !== undefined ||
                status.systemWiredBytes !== undefined) && (
                <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                  {status.systemAvailableBytes !== undefined && (
                    <span>Safe Avail: {formatBytes(status.systemAvailableBytes)}</span>
                  )}
                  {status.systemWiredBytes !== undefined && (
                    <span>Wired: {formatBytes(status.systemWiredBytes)}</span>
                  )}
                </div>
              )}
            </div>

            <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="text-[11px] font-medium text-[#8C8A82]">Resident Models</div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {status.loadedModels}{" "}
                <span className="text-xs font-normal text-[#8C8A82]">
                  / {status.registeredModels} registered
                </span>
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Tracked: {formatBytes(status.trackedModelBytes)}
              </div>
            </div>

            <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="text-[11px] font-medium text-[#8C8A82]">
                Jobs, Training &amp; States
              </div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {jobs.filter((j) => j.state === "running" || j.state === "loading_model").length +
                  activeTrainJobs.length +
                  trainSessions.length}{" "}
                active
                <span className="text-xs font-normal text-[#8C8A82]">
                  {" "}
                  · {states.length} GPU states
                </span>
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Train: {activeTrainJobs.length} job · {trainSessions.length} lab
                {sessionVramBytes > 0 ? ` (${formatBytes(sessionVramBytes)})` : ""}
              </div>
            </div>
          </div>
        )}

        {/* Active Training & Hot-Mounted Adapters (Single-GPU Co-Location Ledger) */}
        {(activeTrainJobs.length > 0 || trainSessions.length > 0 || mountedAdapter) && (
          <section className="rounded-2xl border border-[#D97757]/25 bg-white p-4 dark:border-[#D97757]/30 dark:bg-[#1C1C1A]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-xs font-semibold tracking-wider text-[#141413] uppercase dark:text-[#F4F3EE]">
                <Flame className="h-3.5 w-3.5 text-[#D97757]" />
                Single-GPU Training &amp; Hot-Mounted Adapters
              </h2>
              {onOpenTrain && (
                <button
                  type="button"
                  onClick={onOpenTrain}
                  className="rounded-lg border border-[#D97757]/35 bg-[#D97757]/10 px-2.5 py-1 text-[11px] font-semibold text-[#D97757] hover:bg-[#D97757]/20"
                >
                  Open Train Studio
                </button>
              )}
            </div>
            <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-2">
              {activeTrainJobs.map((tj) => (
                <div
                  key={tj.jobId}
                  className="flex flex-col gap-2 rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] p-3 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        {tj.jobId} · {tj.quant.toUpperCase()} {tj.rank > 0 ? `r=${tj.rank}` : "full"}
                      </div>
                      <div className="truncate text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        {tj.phaseDetail ?? tj.phase}
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        disabled={busyId === tj.jobId}
                        onClick={() => void handleTogglePauseTrain(tj)}
                        className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 text-[11px] font-medium hover:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                      >
                        {tj.status === "paused" ? (
                          <>
                            <Play className="h-3 w-3" /> Resume
                          </>
                        ) : (
                          <>
                            <Pause className="h-3 w-3" /> Pause
                          </>
                        )}
                      </button>
                      <button
                        type="button"
                        disabled={busyId === tj.jobId}
                        onClick={() => void handleCancelTrain(tj.jobId)}
                        className="rounded-lg p-1 text-[#7D7B74] hover:bg-red-500/15 hover:text-red-600"
                        title="Cancel training job"
                      >
                        <XCircle className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#E5E2D9] dark:bg-[#262624]">
                    <div
                      className="h-full rounded-full bg-[#D97757] transition-all"
                      style={{ width: `${Math.round(tj.progress * 100)}%` }}
                    />
                  </div>
                </div>
              ))}

              {trainSessions.map((s) => (
                <div
                  key={s.sessionId}
                  className="flex items-center justify-between gap-2 rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] p-3 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                >
                  <div className="min-w-0">
                    <div className="truncate font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      {s.sessionId} · {s.modelType} (step {s.step})
                    </div>
                    <div className="truncate font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      VRAM: {formatBytes(s.baseMemoryBytes + s.trainerMemoryBytes)} ·{" "}
                      {(s.trainableParams / 1e6).toFixed(2)}M LoRA
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={busyId === s.sessionId}
                    onClick={() => void handleDeleteTrainSession(s.sessionId)}
                    title="Close session & release VRAM"
                    className="rounded-lg p-1.5 text-[#7D7B74] hover:bg-red-500/15 hover:text-red-600"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}

              {mountedAdapter && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/8 p-3 text-xs">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 font-mono font-semibold text-emerald-800 dark:text-emerald-200">
                      <span className="h-2 w-2 rounded-full bg-emerald-500" />
                      {mountedAdapter.modelId ?? `lora:${mountedAdapter.name}`}
                    </div>
                    <div className="truncate font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      {mountedAdapter.quant.toUpperCase()} · {mountedAdapter.adapterDir}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {onOpenChat && (
                      <button
                        type="button"
                        onClick={() =>
                          onOpenChat(mountedAdapter.modelId ?? `lora:${mountedAdapter.name}`)
                        }
                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                      >
                        <MessageSquare className="h-3 w-3" />
                        Chat
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={busyId === "__unmount_adapter__"}
                      onClick={() => void handleUnmountAdapter()}
                      className="inline-flex items-center gap-1 rounded-lg border border-black/10 bg-white px-2.5 py-1 text-[11px] font-medium hover:text-red-600 dark:border-white/12 dark:bg-[#1C1C1A]"
                    >
                      <Power className="h-3 w-3" />
                      Unmount
                    </button>
                  </div>
                </div>
              )}
            </div>
          </section>
        )}

        {/* Two-Column Full-Width Control Plane */}
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,0.95fr)]">
          {/* Left: Registered Models with Pin & Keep-Alive TTL */}
          <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
            <h2 className="mb-3 text-xs font-semibold tracking-wider text-[#6B6A64] uppercase dark:text-[#9E9C94]">
              Registered Models ({models.length})
            </h2>
            {models.length === 0 ? (
              <p className="py-6 text-center text-xs text-[#8C8A82]">
                No models registered on this daemon.
              </p>
            ) : (
              <div className="space-y-2.5">
                {models.map((m) => {
                  const id = m.descriptor.id;
                  const isReady = m.state === "ready";
                  const isBusy = busyId === id || m.state === "loading" || m.state === "unloading";
                  const ttlVal =
                    ttlByModel[id] ??
                    (m.keepAliveS !== undefined
                      ? String(m.keepAliveS)
                      : m.descriptor.defaultKeepAliveS !== undefined
                        ? String(m.descriptor.defaultKeepAliveS)
                        : "");

                  return (
                    <div
                      key={id}
                      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] p-3.5 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                    >
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                            {id}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-medium uppercase ${
                              isReady
                                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                : m.state === "loading"
                                  ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                                  : "bg-[#E5E2D9] text-[#57564F] dark:bg-[#262624] dark:text-[#A3A199]"
                            }`}
                          >
                            {m.state}
                          </span>
                          {m.pinned && (
                            <span className="inline-flex items-center gap-1 rounded-full bg-[#D97757]/15 px-2 py-0.5 text-[10px] font-medium text-[#C66545] dark:text-[#E89174]">
                              <Pin className="h-2.5 w-2.5" />
                              Pinned
                            </span>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                          <span>family: {m.descriptor.family}</span>
                          <span>· caps: {m.descriptor.capabilities.join(", ")}</span>
                          <span>
                            · est: {formatBytes(m.descriptor.estimatedBytes)}
                            {isReady ? ` (actual ${formatBytes(m.allocatedBytes)})` : ""}
                          </span>
                          <span>· leases: {m.activeLeases}</span>
                          {m.idleSeconds !== undefined && <span>· idle: {m.idleSeconds}s</span>}
                        </div>
                        {m.runtimeMetadata && Object.keys(m.runtimeMetadata).length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                            {Object.entries(m.runtimeMetadata)
                              .sort(([a], [b]) => a.localeCompare(b))
                              .map(([key, value]) => (
                                <span
                                  key={key}
                                  className="inline-flex items-center gap-1 rounded-md border border-[#E5E2D9] bg-white px-1.5 py-0.5 font-mono text-[10px] text-[#57564F] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#A3A199]"
                                >
                                  <span className="opacity-70">{key}:</span>
                                  <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                                    {value}
                                  </span>
                                </span>
                              ))}
                          </div>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <label className="flex items-center gap-1 text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                          TTL(s)
                          <input
                            type="number"
                            min={0}
                            placeholder="default"
                            value={ttlVal}
                            onChange={(e) =>
                              setTtlByModel((prev) => ({ ...prev, [id]: e.target.value }))
                            }
                            className="w-16 rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 font-mono text-[11px] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                          />
                        </label>

                        {isReady ? (
                          <>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => void handleLoad(id, !m.pinned)}
                              className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1 text-[11px] font-medium hover:border-[#D97757] disabled:opacity-50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                            >
                              <Pin className="h-3 w-3" />
                              {m.pinned ? "Unpin" : "Pin"}
                            </button>
                            <button
                              type="button"
                              disabled={isBusy || m.activeLeases > 0}
                              onClick={() => void handleUnload(id, false)}
                              className="inline-flex items-center gap-1 rounded-lg border border-red-500/35 bg-red-500/10 px-2.5 py-1 text-[11px] font-medium text-red-600 hover:bg-red-500/20 disabled:opacity-45 dark:text-red-300"
                            >
                              <Power className="h-3 w-3" />
                              Unload
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => void handleLoad(id, false)}
                              className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-3 py-1 text-[11px] font-semibold text-white hover:bg-[#C66545] disabled:opacity-50"
                            >
                              {isBusy && <Loader2 className="h-3 w-3 animate-spin" />}
                              Load
                            </button>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => void handleLoad(id, true)}
                              title="Load and pin model in GPU memory"
                              className="inline-flex items-center gap-1 rounded-lg border border-[#D97757]/50 bg-[#D97757]/10 px-2.5 py-1 text-[11px] font-medium text-[#C66545] hover:bg-[#D97757]/20 disabled:opacity-50 dark:text-[#E89174]"
                            >
                              <Pin className="h-3 w-3" />
                              Pin
                            </button>
                          </>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Right: Active Jobs & Qwen4 Hybrid States */}
          <div className="space-y-5">
            <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <h2 className="mb-3 flex items-center gap-1.5 text-xs font-semibold tracking-wider text-[#6B6A64] uppercase dark:text-[#9E9C94]">
                <Activity className="h-3.5 w-3.5 text-[#D97757]" />
                Async Jobs ({jobs.length})
              </h2>
              {jobs.length === 0 ? (
                <p className="py-4 text-center text-xs text-[#8C8A82]">
                  No async multimodal jobs recorded yet.
                </p>
              ) : (
                <div className="max-h-72 space-y-2 overflow-y-auto pr-0.5">
                  {jobs.map((j) => {
                    const active =
                      j.state === "queued" || j.state === "loading_model" || j.state === "running";
                    return (
                      <div
                        key={j.id}
                        className="rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] p-3 text-xs dark:border-[#2A2A27] dark:bg-[#141413]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-2 font-mono text-[11px]">
                              <span className="rounded bg-[#D97757]/15 px-1.5 py-0.5 text-[#C66545] uppercase dark:text-[#E89174]">
                                {j.capability}
                              </span>
                              <span className="truncate font-semibold text-[#141413] dark:text-[#F4F3EE]">
                                {j.modelId}
                              </span>
                              <span className="text-[#8C8A82]">{j.state}</span>
                            </div>
                            <div className="mt-1 truncate text-[11px] text-[#57564F] dark:text-[#A3A199]">
                              {j.stage}
                            </div>
                          </div>
                          {active && (
                            <button
                              type="button"
                              disabled={busyId === j.id}
                              onClick={() => void handleCancel(j.id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-red-500/35 px-2 py-1 text-[11px] text-red-600 hover:bg-red-500/10 dark:text-red-300"
                            >
                              <XCircle className="h-3 w-3" />
                              Cancel
                            </button>
                          )}
                        </div>
                        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#E5E2D9] dark:bg-[#262624]">
                          <div
                            className="h-full rounded-full bg-[#D97757] transition-all"
                            style={{ width: `${Math.round(j.progress * 100)}%` }}
                          />
                        </div>
                        {j.error && (
                          <div className="mt-1.5 text-[11px] text-red-600 dark:text-red-400">
                            {j.error}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            {/* Qwen4 Hybrid GPU State Pool */}
            <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="flex items-center gap-1.5 text-xs font-semibold tracking-wider text-[#6B6A64] uppercase dark:text-[#9E9C94]">
                  <Database className="h-3.5 w-3.5 text-[#D97757]" />
                  Resident Qwen4 Hybrid States ({states.length})
                </h2>
                <button
                  type="button"
                  onClick={() => void refreshStates()}
                  className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                </button>
              </div>
              {states.length === 0 ? (
                <p className="py-4 text-center text-xs text-[#8C8A82]">
                  No pinned `/v1/state` KV/DeltaNet handles resident.
                </p>
              ) : (
                <div className="space-y-1.5">
                  {states.map((st) => (
                    <div
                      key={st.id}
                      className="flex items-center justify-between gap-2 rounded-xl border border-[#ECE9DF] bg-[#FAF9F5] px-3 py-2 font-mono text-[11px] dark:border-[#2A2A27] dark:bg-[#141413]"
                    >
                      <div className="min-w-0 flex-1 truncate">
                        <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                          {st.id}
                        </span>
                        {st.token_count !== undefined && (
                          <span className="ml-2 text-[#8C8A82]">{st.token_count} tok</span>
                        )}
                        {st.bytes !== undefined && (
                          <span className="ml-2 text-[#8C8A82]">{formatBytes(st.bytes)}</span>
                        )}
                      </div>
                      <button
                        type="button"
                        title="Free GPU state"
                        onClick={() => void handleDeleteState(st.id)}
                        className="rounded p-1 text-red-500 hover:bg-red-500/15"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
