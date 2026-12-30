import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileCode2,
  History,
  Loader2,
  MessageSquare,
  RefreshCw,
  Rocket,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  X,
} from "lucide-react";
import { formatBytes } from "../../runtimeApi";
import {
  fetchTrainArtifacts,
  promoteTrainArtifact,
  rollbackTrainArtifact,
  type ArtifactRegistryEntry,
  type PromotionRecord,
} from "../../trainApi";

const KIND_FILTERS = [
  { id: "all", label: "All Kinds" },
  { id: "peft_lora", label: "LLM LoRA" },
  { id: "quantized_qat", label: "QAT" },
  { id: "merged_model", label: "Merged" },
  { id: "gguf", label: "GGUF" },
  { id: "asr", label: "ASR" },
  { id: "reranker", label: "Reranker" },
  { id: "cartridge", label: "Cartridge" },
  { id: "router", label: "Router" },
] as const;

function shortHash(h?: string): string {
  if (!h) return "—";
  return h.length > 16 ? `${h.slice(0, 12)}…${h.slice(-4)}` : h;
}

function formatTs(ts?: number): string {
  if (!ts) return "—";
  try {
    return new Date(ts * 1000).toLocaleString();
  } catch {
    return String(ts);
  }
}

export function ArtifactRegistryPanel({
  onNotice,
  onError,
  onOpenChat,
  onModelActivity,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
  onOpenChat?: (modelId?: string) => void;
  onModelActivity?: () => void;
}) {
  const [kindFilter, setKindFilter] = useState<string>("all");
  const [search, setSearch] = useState<string>("");
  const [scanRoot, setScanRoot] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [artifacts, setArtifacts] = useState<ArtifactRegistryEntry[]>([]);
  const [promotions, setPromotions] = useState<PromotionRecord[]>([]);
  const [history, setHistory] = useState<PromotionRecord[]>([]);
  const [selected, setSelected] = useState<ArtifactRegistryEntry | null>(null);
  const [promoteBusyId, setPromoteBusyId] = useState<string | null>(null);
  const [rollbackBusyKey, setRollbackBusyKey] = useState<string | null>(null);
  const [forceOverrideId, setForceOverrideId] = useState<string | null>(null);
  const [slotNameInput, setSlotNameInput] = useState<string>("");

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchTrainArtifacts({
        root: scanRoot.trim() || undefined,
        kind: kindFilter,
        search: search.trim() || undefined,
      });
      setArtifacts(res.artifacts);
      setPromotions(res.promotions);
      setHistory(res.history);
      setSelected((prev) =>
        prev ? (res.artifacts.find((a) => a.id === prev.id) ?? null) : null,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [kindFilter, search, scanRoot, onError]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const stats = useMemo(() => {
    const verified = artifacts.filter((a) => a.integrityStatus === "verified").length;
    const tampered = artifacts.filter((a) => a.integrityStatus !== "verified").length;
    const gatePassed = artifacts.filter((a) => a.evalGate.status === "passed").length;
    return { total: artifacts.length, verified, tampered, gatePassed };
  }, [artifacts]);

  const handlePromote = async (entry: ArtifactRegistryEntry, force = false) => {
    setPromoteBusyId(entry.id);
    onError(null);
    onNotice(null);
    try {
      const res = await promoteTrainArtifact({
        artifactDir: entry.artifactDir,
        name: slotNameInput.trim() || undefined,
        force,
      });
      setForceOverrideId(null);
      setSlotNameInput("");
      const warnSuffix =
        res.warnings.length > 0 ? ` (${res.warnings.join("; ")})` : "";
      onNotice(
        `Promoted ${entry.name} as ${res.active.mountedModelId} (rev #${res.revision})${warnSuffix}`,
      );
      await refresh();
      onModelActivity?.();
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (msg.toLowerCase().includes("eval gate") && entry.integrityStatus === "verified") {
        setForceOverrideId(entry.id);
      }
      onError(msg);
    } finally {
      setPromoteBusyId(null);
    }
  };

  const handleRollback = async (rec: PromotionRecord) => {
    const key = `${rec.target}:${rec.name}`;
    setRollbackBusyKey(key);
    onError(null);
    onNotice(null);
    try {
      const res = await rollbackTrainArtifact({
        target: rec.target,
        name: rec.name,
      });
      onNotice(
        `Rolled back ${rec.mountedModelId} from rev #${res.previousRevision} to rev #${res.restoredFromRevision} (new rev #${res.revision}).`,
      );
      await refresh();
      onModelActivity?.();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setRollbackBusyKey(null);
    }
  };

  return (
    <div className="w-full min-w-0 space-y-4">
      {/* Header & Controls */}
      <div className="w-full rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <ShieldCheck className="h-4 w-4 text-[#D97757]" />
              Unified Artifact &amp; Eval Gate Registry (tensa.artifact/1)
            </h2>
            <p className="mt-0.5 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              Cryptographic SHA-256 verification, chat-template probe &amp; tokenizer digests,
              deterministic eval gates, 1-click promotion, and safe revision rollback.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              value={scanRoot}
              onChange={(e) => setScanRoot(e.target.value)}
              placeholder="Optional scan root (blank = default output root)"
              className="w-64 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
            <div className="relative">
              <Search className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-[#7D7B74]" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter by name or model..."
                className="w-48 rounded-xl border border-black/10 bg-[#FAF9F5] py-1.5 pr-3 pl-8 text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </div>
            <button
              type="button"
              onClick={() => void refresh()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 text-xs font-medium text-[#141413] hover:bg-black/5 disabled:opacity-50 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Rescan
            </button>
          </div>
        </div>

        {/* Kind Filter Chips + KPI Strip */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5">
            {KIND_FILTERS.map((k) => (
              <button
                key={k.id}
                type="button"
                onClick={() => setKindFilter(k.id)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                  kindFilter === k.id
                    ? "bg-[#D97757] text-white"
                    : "border border-black/8 bg-[#FAF9F5] text-[#6B6A64] hover:text-[#141413] dark:border-white/10 dark:bg-[#141413] dark:text-[#9E9C94]"
                }`}
              >
                {k.label}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <span className="rounded-lg bg-black/5 px-2 py-0.5 text-[#141413] dark:bg-white/10 dark:text-[#F4F3EE]">
              {stats.total} sealed
            </span>
            <span className="rounded-lg bg-emerald-500/12 px-2 py-0.5 text-emerald-700 dark:text-emerald-300">
              {stats.verified} verified
            </span>
            {stats.tampered > 0 && (
              <span className="rounded-lg bg-red-500/15 px-2 py-0.5 font-semibold text-red-700 dark:text-red-300">
                {stats.tampered} tampered/missing
              </span>
            )}
            <span className="rounded-lg bg-[#D97757]/15 px-2 py-0.5 text-[#D97757]">
              {promotions.length} promoted
            </span>
          </div>
        </div>
      </div>

      {/* Active Promoted Slots Bar with 1-Click Rollback */}
      {promotions.length > 0 && (
        <div className="w-full rounded-2xl border border-emerald-500/25 bg-emerald-500/[0.04] p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-semibold text-emerald-800 dark:text-emerald-200">
              Active Promoted Serving Slots ({promotions.length})
            </span>
            <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              POST /v1/train/artifacts/rollback restores prior verified revision
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-3">
            {promotions.map((p) => {
              const slotKey = `${p.target}:${p.name}`;
              return (
                <div
                  key={slotKey}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-black/8 bg-white p-3 text-xs dark:border-white/10 dark:bg-[#1A1917]"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      <span>{p.mountedModelId}</span>
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-700 dark:text-emerald-300">
                        rev #{p.revision}
                      </span>
                      {p.isRollback && (
                        <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-700 dark:text-amber-300">
                          rollback
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[10px] text-[#7D7B74]">
                      {p.artifactDir}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {p.target === "lora" && onOpenChat && (
                      <button
                        type="button"
                        onClick={() => onOpenChat(p.mountedModelId)}
                        className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-medium text-white hover:opacity-90"
                      >
                        <MessageSquare className="h-3 w-3" />
                        Chat
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={rollbackBusyKey === slotKey}
                      onClick={() => void handleRollback(p)}
                      className="inline-flex items-center gap-1 rounded-lg border border-black/10 px-2.5 py-1 text-[11px] font-medium text-[#141413] hover:bg-black/5 disabled:opacity-50 dark:border-white/12 dark:text-[#F4F3EE]"
                    >
                      {rollbackBusyKey === slotKey ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <RotateCcw className="h-3 w-3" />
                      )}
                      Rollback
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Main Content: Full-Width Table + Optional Detail Drawer */}
      <div
        className={`grid w-full grid-cols-1 gap-4 ${selected ? "xl:grid-cols-12" : ""}`}
      >
        <div
          className={`${selected ? "xl:col-span-7" : "w-full"} min-w-0 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]`}
        >
          {artifacts.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-black/10 py-12 text-center text-xs text-[#7D7B74] dark:border-white/10">
              <ShieldCheck className="mb-2 h-6 w-6 opacity-50" />
              <p className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                No sealed tensa.artifact/1 directories found
              </p>
              <p className="mt-1 max-w-md text-[11px]">
                Complete a training job, export a session adapter, or specify a custom scan root
                above containing `tensa_artifact.json`.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-black/8 text-[11px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                    <th className="py-2 pr-3">Artifact</th>
                    <th className="py-2 pr-3">Kind</th>
                    <th className="py-2 pr-3">SHA-256 Integrity</th>
                    <th className="py-2 pr-3">Eval Gate</th>
                    <th className="py-2 pr-3">Template / Tok</th>
                    <th className="py-2 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-black/6 dark:divide-white/8">
                  {artifacts.map((a) => {
                    const isSelected = selected?.id === a.id;
                    const busy = promoteBusyId === a.id;
                    return (
                      <tr
                        key={a.id}
                        onClick={() => setSelected(a)}
                        className={`cursor-pointer transition hover:bg-black/[0.02] dark:hover:bg-white/[0.03] ${
                          isSelected ? "bg-[#FFF8F5] dark:bg-[#241B17]" : ""
                        }`}
                      >
                        <td className="py-2.5 pr-3">
                          <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                            {a.name}
                            {a.promoted && a.mountedModelId && (
                              <span className="ml-2 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-700 dark:text-emerald-300">
                                {a.mountedModelId}
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 font-mono text-[10px] text-[#7D7B74]">
                            {a.modelType} · step {a.step}
                            {a.baseModelId ? ` · ${a.baseModelId}` : ""}
                          </div>
                        </td>
                        <td className="py-2.5 pr-3">
                          <span className="rounded-md bg-black/5 px-2 py-0.5 font-mono text-[10px] text-[#4A4945] dark:bg-white/10 dark:text-[#C5C3BB]">
                            {a.displayCategory}
                          </span>
                        </td>
                        <td className="py-2.5 pr-3">
                          {a.integrityStatus === "verified" ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                              <CheckCircle2 className="h-3 w-3" />
                              verified ({a.filesChecked})
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full bg-red-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-red-700 dark:text-red-300">
                              <ShieldAlert className="h-3 w-3" />
                              {a.integrityStatus}
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 pr-3">
                          {a.evalGate.status === "passed" ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                              passed
                              {typeof a.evalGate.valNll === "number"
                                ? ` · NLL ${a.evalGate.valNll.toFixed(3)}`
                                : ""}
                            </span>
                          ) : a.evalGate.status === "failed" ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-red-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-red-700 dark:text-red-300">
                              <AlertTriangle className="h-3 w-3" />
                              failed
                            </span>
                          ) : (
                            <span className="rounded-full bg-black/5 px-2 py-0.5 font-mono text-[10px] text-[#7D7B74] dark:bg-white/10">
                              unscored
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                          <div>probe {shortHash(a.renderSha256)}</div>
                          <div>tok {shortHash(a.tokenizerSha256)}</div>
                        </td>
                        <td
                          className="py-2.5 text-right"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={busy || a.integrityStatus !== "verified"}
                              onClick={() => void handlePromote(a, false)}
                              title={
                                a.integrityStatus !== "verified"
                                  ? "Tampered or incomplete artifacts cannot be promoted"
                                  : "Promote artifact to active serving slot"
                              }
                              className="inline-flex items-center gap-1 rounded-lg bg-[#141413] px-2.5 py-1 text-[11px] font-semibold text-white hover:opacity-90 disabled:opacity-40 dark:bg-[#F4F3EE] dark:text-[#141413]"
                            >
                              {busy ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <Rocket className="h-3 w-3" />
                              )}
                              Promote
                            </button>
                            {a.mountedModelId?.startsWith("lora:") && onOpenChat && (
                              <button
                                type="button"
                                onClick={() => onOpenChat(a.mountedModelId)}
                                className="inline-flex items-center gap-1 rounded-lg border border-[#D97757]/40 px-2 py-1 text-[11px] font-medium text-[#D97757] hover:bg-[#D97757]/10"
                              >
                                <MessageSquare className="h-3 w-3" />
                                Chat
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Detail Drawer */}
        {selected && (
          <div className="xl:col-span-5 min-w-0 space-y-3 rounded-2xl border border-black/8 bg-white p-4 text-xs dark:border-white/10 dark:bg-[#1A1917]">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <h3 className="truncate text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    {selected.name}
                  </h3>
                  <span className="rounded bg-black/5 px-1.5 py-0.5 font-mono text-[10px] dark:bg-white/10">
                    {selected.displayCategory}
                  </span>
                </div>
                <p className="mt-0.5 truncate font-mono text-[10px] text-[#7D7B74]">
                  {selected.artifactDir}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="rounded-lg p-1 text-[#7D7B74] hover:bg-black/5 dark:hover:bg-white/10"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {selected.integrityError && (
              <div className="rounded-xl border border-red-500/35 bg-red-500/10 p-2.5 font-mono text-[11px] text-red-700 dark:text-red-300">
                Integrity failure: {selected.integrityError}
              </div>
            )}

            {/* Digests */}
            <div className="space-y-1.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 font-mono text-[11px] dark:border-white/10 dark:bg-[#141413]">
              <div className="font-sans text-[11px] font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Cryptographic Fingerprints ({selected.schema})
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#7D7B74]">chatTemplateSha256</span>
                <span className="truncate">{shortHash(selected.chatTemplateSourceSha256)}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#7D7B74]">promptSha256</span>
                <span className="truncate">{shortHash(selected.promptSha256)}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#7D7B74]">probeRenderSha256</span>
                <span className="truncate">{shortHash(selected.renderSha256)}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#7D7B74]">tokenizerSha256</span>
                <span className="truncate">{shortHash(selected.tokenizerSha256)}</span>
              </div>
            </div>

            {/* Eval Gate Summary */}
            <div className="space-y-1.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  Eval Gate Verdict
                </span>
                <span className="font-mono text-[11px] uppercase">
                  {selected.evalGate.status}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                <div>Val NLL: {selected.evalGate.valNll?.toFixed(4) ?? "—"}</div>
                <div>Before NLL: {selected.evalGate.beforeValNll?.toFixed(4) ?? "—"}</div>
                <div>
                  Pass Rate:{" "}
                  {typeof selected.evalGate.passRate === "number"
                    ? `${(selected.evalGate.passRate * 100).toFixed(1)}%`
                    : "—"}
                </div>
                <div>Regressions: {selected.evalGate.regressions ?? "—"}</div>
              </div>
              {selected.evalGate.reason && (
                <p className="text-[11px] text-red-700 dark:text-red-300">
                  {selected.evalGate.reason}
                </p>
              )}
            </div>

            {/* Promote Controls */}
            <div className="space-y-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={slotNameInput}
                  onChange={(e) => setSlotNameInput(e.target.value)}
                  placeholder={`Slot name (default: ${selected.name})`}
                  className="min-w-0 flex-1 rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
                <button
                  type="button"
                  disabled={
                    promoteBusyId === selected.id || selected.integrityStatus !== "verified"
                  }
                  onClick={() => void handlePromote(selected, false)}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-3 py-1.5 font-semibold text-white hover:opacity-90 disabled:opacity-40"
                >
                  <Rocket className="h-3.5 w-3.5" />
                  Promote
                </button>
              </div>
              {(forceOverrideId === selected.id ||
                (selected.evalGate.status === "failed" &&
                  selected.integrityStatus === "verified")) && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 p-2 text-[11px] text-amber-800 dark:text-amber-200">
                  <span>Eval gate failed. Acknowledge risk to force promote?</span>
                  <button
                    type="button"
                    disabled={promoteBusyId === selected.id}
                    onClick={() => void handlePromote(selected, true)}
                    className="rounded-md bg-amber-600 px-2.5 py-1 font-semibold text-white hover:bg-amber-700"
                  >
                    Force Promote
                  </button>
                </div>
              )}
            </div>

            {/* Sealed Files */}
            <div className="space-y-1.5">
              <div className="flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
                <FileCode2 className="h-3.5 w-3.5 text-[#D97757]" />
                Sealed Files ({selected.files.length})
              </div>
              <div className="max-h-48 space-y-1 overflow-y-auto rounded-xl border border-black/8 bg-[#FAF9F5] p-2 font-mono text-[10px] dark:border-white/10 dark:bg-[#141413]">
                {selected.files.map((f) => (
                  <div key={f.path} className="flex items-center justify-between gap-2">
                    <span className="truncate">{f.path}</span>
                    <span className="shrink-0 text-[#7D7B74]">
                      {formatBytes(f.bytes)} · {shortHash(f.sha256)} ·{" "}
                      <strong
                        className={
                          f.status === "verified"
                            ? "text-emerald-600 dark:text-emerald-400"
                            : "text-red-600 dark:text-red-400"
                        }
                      >
                        {f.status}
                      </strong>
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Promotion & Rollback Audit History */}
      {history.length > 0 && (
        <div className="w-full rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <History className="h-4 w-4 text-[#D97757]" />
            Promotion &amp; Rollback Audit Log ({history.length})
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-black/8 text-[10px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                  <th className="py-1.5 pr-3">Rev</th>
                  <th className="py-1.5 pr-3">Slot</th>
                  <th className="py-1.5 pr-3">Artifact Dir</th>
                  <th className="py-1.5 pr-3">Gate</th>
                  <th className="py-1.5">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/6 font-mono text-[11px] dark:divide-white/8">
                {history.slice(0, 15).map((h) => (
                  <tr key={h.revision}>
                    <td className="py-1.5 pr-3">
                      #{h.revision}
                      {h.isRollback ? " (rollback)" : ""}
                    </td>
                    <td className="py-1.5 pr-3">{h.mountedModelId}</td>
                    <td className="max-w-xs truncate py-1.5 pr-3 text-[#7D7B74]">
                      {h.artifactDir}
                    </td>
                    <td className="py-1.5 pr-3">
                      {h.evalGateStatus}
                      {h.forced ? " (forced)" : ""}
                    </td>
                    <td className="py-1.5 text-[#7D7B74]">{formatTs(h.promotedAtUnixS)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
