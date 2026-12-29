import {
  Activity,
  Cpu,
  Database,
  Loader2,
  Pin,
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

interface RuntimePageProps {
  status: RuntimeStatus | null;
  models: ModelSnapshot[];
  jobs: JobRecord[];
  onRefresh: () => void;
}

export function RuntimePage({ status, models, jobs, onRefresh }: RuntimePageProps) {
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

  const allocatedPct =
    status && status.memoryBudgetBytes > 0
      ? Math.min(100, Math.round((status.deviceAllocatedBytes / status.memoryBudgetBytes) * 100))
      : 0;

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
                <span className="font-mono text-[#D97757]">{allocatedPct}%</span>
              </div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {formatBytes(status.deviceAllocatedBytes)}{" "}
                <span className="text-xs font-normal text-[#8C8A82]">
                  / {formatBytes(status.memoryBudgetBytes)}
                </span>
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#ECE9DF] dark:bg-[#262624]">
                <div
                  className="h-full rounded-full bg-[#D97757] transition-all"
                  style={{ width: `${allocatedPct}%` }}
                />
              </div>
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
              <div className="text-[11px] font-medium text-[#8C8A82]">Async Jobs &amp; States</div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {jobs.filter((j) => j.state === "running" || j.state === "loading_model").length}{" "}
                active
                <span className="text-xs font-normal text-[#8C8A82]">
                  {" "}
                  · {states.length} GPU states
                </span>
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Total tracked jobs: {jobs.length}
              </div>
            </div>
          </div>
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
