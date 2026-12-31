import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Database,
  Edit3,
  Filter,
  GitBranch,
  Loader2,
  Plus,
  RefreshCw,
  Rocket,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  bindFlywheelEvalGate,
  createFlywheelSnapshot,
  deleteFlywheelSample,
  fetchFlywheelLineage,
  fetchFlywheelSamples,
  ingestFlywheelSample,
  launchFlywheelRun,
  promoteFlywheelArtifact,
  rollbackFlywheelArtifact,
  updateFlywheelSample,
  type ArtifactLifecycleState,
  type FlywheelArtifactRecord,
  type FlywheelLineageResponse,
  type FlywheelSampleSummary,
  type FlywheelTrainMethod,
  type SampleVerdict,
  type SnapshotFormat,
  type TrafficFeedbackRecord,
} from "../../studioPhase4Api";

const STATE_BADGE: Record<ArtifactLifecycleState, string> = {
  candidate: "bg-slate-500/15 text-slate-700 dark:text-slate-300",
  gate_passed: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
  gate_failed: "bg-red-500/15 text-red-700 dark:text-red-300",
  promoted: "bg-[#D97757]/15 text-[#D97757] ring-1 ring-[#D97757]/40",
  rolled_back: "bg-amber-500/15 text-amber-700 dark:text-amber-300",
};

export function ClosedLoopFlywheelPanel({
  onNotice,
  onError,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}) {
  const [samples, setSamples] = useState<TrafficFeedbackRecord[]>([]);
  const [summary, setSummary] = useState<FlywheelSampleSummary | null>(null);
  const [lineage, setLineage] = useState<FlywheelLineageResponse | null>(null);
  const [loading, setLoading] = useState(false);

  // Filter controls
  const [filterModel, setFilterModel] = useState("");
  const [filterVerdict, setFilterVerdict] = useState<SampleVerdict | "">("");
  const [filterTag, setFilterTag] = useState("");
  const [filterKeyword, setFilterKeyword] = useState("");
  const [filterMaxScore, setFilterMaxScore] = useState("");

  // Quick traffic capture form
  const [capModel, setCapModel] = useState("qwen4-instant");
  const [capVerdict, setCapVerdict] = useState<SampleVerdict>("bad");
  const [capStatus, setCapStatus] = useState("200");
  const [capLatency, setCapLatency] = useState("148");
  const [capScore, setCapScore] = useState("0.32");
  const [capTags, setCapTags] = useState("billing, hallucination");
  const [capPrompt, setCapPrompt] = useState("");
  const [capOriginal, setCapOriginal] = useState("");
  const [capIdeal, setCapIdeal] = useState("");
  const [capturing, setCapturing] = useState(false);

  // Inline editor state
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editIdeal, setEditIdeal] = useState("");
  const [editVerdict, setEditVerdict] = useState<SampleVerdict>("edited");
  const [editTags, setEditTags] = useState("");

  // Snapshot curation state
  const [snapName, setSnapName] = useState("prod-flywheel-v1");
  const [snapFormat, setSnapFormat] = useState<SnapshotFormat>("sft");
  const [curating, setCurating] = useState(false);

  // One-click flywheel launch state
  const [launchSnapId, setLaunchSnapId] = useState("");
  const [launchBaseModel, setLaunchBaseModel] = useState("qwen4-instant");
  const [launchMethod, setLaunchMethod] = useState<FlywheelTrainMethod>("lora");
  const [launchSlot, setLaunchSlot] = useState("prod-chat");
  const [launchRank, setLaunchRank] = useState("16");
  const [launchEpochs, setLaunchEpochs] = useState("3");
  const [launching, setLaunching] = useState(false);

  // Eval gate & force-promote audit modal/inline state
  const [gateArtifactId, setGateArtifactId] = useState<string | null>(null);
  const [gatePassed, setGatePassed] = useState(true);
  const [gateBaseScore, setGateBaseScore] = useState("0.74");
  const [gateCandScore, setGateCandScore] = useState("0.88");
  const [gatePassRate, setGatePassRate] = useState("0.92");
  const [gateRegressions, setGateRegressions] = useState("0");
  const [gateEvaluator, setGateEvaluator] = useState("deterministic-json-suite");
  const [forceArtifactId, setForceArtifactId] = useState<string | null>(null);
  const [forceReason, setForceReason] = useState("");
  const [busyArtifactId, setBusyArtifactId] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    setLoading(true);
    try {
      const maxS = filterMaxScore.trim() ? Number(filterMaxScore) : undefined;
      const [sampRes, linRes] = await Promise.all([
        fetchFlywheelSamples({
          model: filterModel || undefined,
          verdict: filterVerdict || undefined,
          tag: filterTag || undefined,
          q: filterKeyword || undefined,
          maxScore: maxS !== undefined && Number.isFinite(maxS) ? maxS : undefined,
          limit: 100,
        }),
        fetchFlywheelLineage(),
      ]);
      setSamples(sampRes.items);
      setSummary(sampRes.summary);
      setLineage(linRes);
      if (!launchSnapId && linRes.snapshots.length > 0) {
        setLaunchSnapId(linRes.snapshots[0].id);
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [filterKeyword, filterMaxScore, filterModel, filterTag, filterVerdict, launchSnapId, onError]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const handleIngest = async () => {
    if (!capPrompt.trim()) {
      onError("Provide a prompt before capturing a sample.");
      return;
    }
    setCapturing(true);
    onError(null);
    onNotice(null);
    try {
      const scoreVal = capScore.trim() ? Number(capScore) : undefined;
      const tags = capTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      const res = await ingestFlywheelSample({
        source: "serve",
        modelId: capModel.trim() || "qwen4-instant",
        statusCode: Number(capStatus) || 200,
        latencyMs: Number(capLatency) || 0,
        score: scoreVal !== undefined && Number.isFinite(scoreVal) ? scoreVal : undefined,
        verdict: capVerdict,
        tags,
        prompt: capPrompt.trim(),
        originalOutput: capOriginal,
        idealOutput: capIdeal.trim() || undefined,
      });
      setCapPrompt("");
      setCapOriginal("");
      setCapIdeal("");
      onNotice(`Captured traffic sample ${res.item.id} (${res.item.verdict}).`);
      await refreshAll();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setCapturing(false);
    }
  };

  const handleSaveInlineEdit = async (id: string) => {
    onError(null);
    onNotice(null);
    try {
      const tags = editTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      await updateFlywheelSample(id, {
        verdict: editVerdict,
        idealOutput: editIdeal,
        tags,
      });
      setEditingId(null);
      onNotice(`Updated sample ${id}.`);
      await refreshAll();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleCurateSnapshot = async () => {
    if (!snapName.trim()) return;
    setCurating(true);
    onError(null);
    onNotice(null);
    try {
      const maxS = filterMaxScore.trim() ? Number(filterMaxScore) : undefined;
      const snap = await createFlywheelSnapshot({
        name: snapName.trim(),
        format: snapFormat,
        filter: {
          model: filterModel || undefined,
          verdict: filterVerdict || undefined,
          tag: filterTag || undefined,
          q: filterKeyword || undefined,
          maxScore: maxS !== undefined && Number.isFinite(maxS) ? maxS : undefined,
        },
      });
      setLaunchSnapId(snap.id);
      onNotice(
        `Curated immutable snapshot ${snap.id} (${snap.recordCount} rows, SHA-256 ${snap.sha256Digest.slice(0, 12)}…).`,
      );
      await refreshAll();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setCurating(false);
    }
  };

  const handleLaunchRun = async () => {
    if (!launchSnapId) {
      onError("Curate or select a dataset snapshot first.");
      return;
    }
    setLaunching(true);
    onError(null);
    onNotice(null);
    try {
      const res = await launchFlywheelRun({
        flywheelSnapshotId: launchSnapId,
        baseModel: launchBaseModel.trim() || "qwen4-instant",
        method: launchMethod,
        slot: launchSlot.trim() || "prod-chat",
        rank: Number(launchRank) || 16,
        epochs: Number(launchEpochs) || 3,
      });
      onNotice(
        `Launched ${res.job.method.toUpperCase()} job ${res.job.jobId} -> candidate artifact ${res.artifact.artifactId}.`,
      );
      await refreshAll();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLaunching(false);
    }
  };

  const handleBindGate = async (artifactId: string) => {
    setBusyArtifactId(artifactId);
    onError(null);
    onNotice(null);
    try {
      const res = await bindFlywheelEvalGate(artifactId, {
        passed: gatePassed,
        baselineScore: Number(gateBaseScore) || 0,
        candidateScore: Number(gateCandScore) || 0,
        passRate: Number(gatePassRate) || 0,
        regressions: Number(gateRegressions) || 0,
        evaluator: gateEvaluator.trim() || "deterministic-suite",
      });
      setGateArtifactId(null);
      onNotice(
        `Eval gate bound on ${artifactId}: state -> ${res.artifact.state} (delta ${((res.artifact.evalGate?.deltaVsBaseline ?? 0) * 100).toFixed(1)}%).`,
      );
      await refreshAll();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyArtifactId(null);
    }
  };

  const handlePromote = async (artifact: FlywheelArtifactRecord, force = false) => {
    setBusyArtifactId(artifact.artifactId);
    onError(null);
    onNotice(null);
    try {
      await promoteFlywheelArtifact(artifact.artifactId, {
        force,
        forceAuditReason: force ? forceReason.trim() : undefined,
      });
      setForceArtifactId(null);
      setForceReason("");
      onNotice(`Promoted ${artifact.artifactId} to slot "${artifact.slot}" (hot-mount ready).`);
      await refreshAll();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyArtifactId(null);
    }
  };

  const handleRollback = async (artifact: FlywheelArtifactRecord) => {
    setBusyArtifactId(artifact.artifactId);
    onError(null);
    onNotice(null);
    try {
      const res = await rollbackFlywheelArtifact(artifact.artifactId, {
        reason: "Studio operator rollback",
      });
      onNotice(
        `Rolled back ${artifact.artifactId}; restored active artifact ${res.activeArtifact.artifactId} in slot "${artifact.slot}".`,
      );
      await refreshAll();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyArtifactId(null);
    }
  };

  return (
    <div className="w-full min-w-0 space-y-5">
      {/* KPI summary row */}
      <div className="grid w-full grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            Captured Traffic
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-[#141413] dark:text-[#F4F3EE]">
            {summary?.total ?? 0}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            Low-Score / Errors
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-amber-600 dark:text-amber-400">
            {summary?.lowScoreOrError ?? 0}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            SFT Ready
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-emerald-600 dark:text-emerald-400">
            {summary?.sftReady ?? 0}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            DPO Pairs Ready
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-[#D97757]">
            {summary?.dpoReady ?? 0}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            SHA-256 Snapshots
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-[#141413] dark:text-[#F4F3EE]">
            {lineage?.snapshots.length ?? 0}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            Hot-Mount Slots
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-emerald-600 dark:text-emerald-400">
            {Object.keys(lineage?.activeBySlot ?? {}).length}
          </div>
        </div>
      </div>

      {/* Stage 1: Ingest, Filter & Curate Production Traffic */}
      <div className="w-full min-w-0 space-y-4 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Database className="h-4 w-4 text-[#D97757]" />
              1. Serve-to-Train Traffic Curation &amp; Immutable Snapshot Builder
            </h2>
            <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              Filter captured serving failures &amp; feedback, edit ideal reference outputs inline,
              and seal immutable SHA-256 training/eval snapshots.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void refreshAll()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 text-xs font-medium dark:border-white/12 dark:bg-[#141413]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Sync Flywheel
          </button>
        </div>

        {/* Filter bar */}
        <div className="grid w-full grid-cols-1 gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs sm:grid-cols-2 lg:grid-cols-6 dark:border-white/10 dark:bg-[#141413]">
          <div className="flex items-center gap-1.5 font-medium text-[#6B6A64] lg:col-span-6">
            <Filter className="h-3.5 w-3.5 text-[#D97757]" />
            <span>Filter Traffic &amp; Feedback</span>
          </div>
          <input
            value={filterModel}
            onChange={(e) => setFilterModel(e.target.value)}
            placeholder="Model ID (e.g. qwen4-instant)"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
          />
          <select
            value={filterVerdict}
            onChange={(e) => setFilterVerdict(e.target.value as SampleVerdict | "")}
            aria-label="Filter verdict"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 text-xs dark:border-white/12 dark:bg-[#1A1917]"
          >
            <option value="">All verdicts</option>
            <option value="good">good</option>
            <option value="bad">bad</option>
            <option value="edited">edited</option>
          </select>
          <input
            value={filterTag}
            onChange={(e) => setFilterTag(e.target.value)}
            placeholder="Tag (e.g. billing)"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
          />
          <input
            value={filterMaxScore}
            onChange={(e) => setFilterMaxScore(e.target.value)}
            placeholder="Max score (e.g. 0.5)"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
          />
          <input
            value={filterKeyword}
            onChange={(e) => setFilterKeyword(e.target.value)}
            placeholder="Keyword search…"
            className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 text-xs lg:col-span-2 dark:border-white/12 dark:bg-[#1A1917]"
          />
        </div>

        {/* Quick capture + Curate snapshot row */}
        <div className="grid w-full grid-cols-1 gap-4 xl:grid-cols-12">
          <div className="space-y-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs xl:col-span-7 dark:border-white/10 dark:bg-[#141413]">
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Capture Serving Sample / Failure
            </div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
              <input
                value={capModel}
                onChange={(e) => setCapModel(e.target.value)}
                placeholder="Model ID"
                className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs sm:col-span-2 dark:border-white/12 dark:bg-[#1A1917]"
              />
              <select
                value={capVerdict}
                onChange={(e) => setCapVerdict(e.target.value as SampleVerdict)}
                aria-label="Capture verdict"
                className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
              >
                <option value="good">good</option>
                <option value="bad">bad</option>
                <option value="edited">edited</option>
              </select>
              <input
                value={capScore}
                onChange={(e) => setCapScore(e.target.value)}
                placeholder="Score 0..1"
                className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <input
                value={capLatency}
                onChange={(e) => setCapLatency(e.target.value)}
                placeholder="Latency ms"
                className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <input
                value={capTags}
                onChange={(e) => setCapTags(e.target.value)}
                placeholder="Tags (comma-separated)"
                className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <input
                value={capStatus}
                onChange={(e) => setCapStatus(e.target.value)}
                placeholder="HTTP Status (200)"
                className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
            </div>
            <input
              value={capPrompt}
              onChange={(e) => setCapPrompt(e.target.value)}
              placeholder="Prompt from production traffic…"
              className="w-full rounded-lg border border-black/10 bg-white px-2.5 py-1.5 text-xs dark:border-white/12 dark:bg-[#1A1917]"
            />
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <textarea
                rows={2}
                value={capOriginal}
                onChange={(e) => setCapOriginal(e.target.value)}
                placeholder="Original serving output…"
                className="w-full rounded-lg border border-black/10 bg-white p-2 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
              <textarea
                rows={2}
                value={capIdeal}
                onChange={(e) => setCapIdeal(e.target.value)}
                placeholder="Ideal reference output (required for edited / DPO)…"
                className="w-full rounded-lg border border-black/10 bg-white p-2 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
              />
            </div>
            <button
              type="button"
              disabled={capturing || !capPrompt.trim()}
              onClick={() => void handleIngest()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#141413] px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50 dark:bg-[#F4F3EE] dark:text-[#141413]"
            >
              {capturing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
              Ingest Sample
            </button>
          </div>

          <div className="flex flex-col justify-between gap-3 rounded-xl border border-[#D97757]/30 bg-[#D97757]/[0.04] p-3 text-xs xl:col-span-5">
            <div className="space-y-2.5">
              <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Curate Versioned Dataset Snapshot (SHA-256)
              </div>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Deduplicates matching samples under your active filter and seals an immutable
                content-addressed JSONL snapshot for reproducible training &amp; eval lineage.
              </p>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <input
                  value={snapName}
                  onChange={(e) => setSnapName(e.target.value)}
                  placeholder="Snapshot name"
                  className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
                <select
                  value={snapFormat}
                  onChange={(e) => setSnapFormat(e.target.value as SnapshotFormat)}
                  aria-label="Snapshot format"
                  className="rounded-lg border border-black/10 bg-white px-2.5 py-1.5 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                >
                  <option value="sft">SFT (chat messages)</option>
                  <option value="dpo">DPO (chosen / rejected)</option>
                  <option value="eval">Eval Suite (held-out)</option>
                  <option value="asr">ASR (audio / text)</option>
                </select>
              </div>
            </div>
            <button
              type="button"
              disabled={curating || !snapName.trim()}
              onClick={() => void handleCurateSnapshot()}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white hover:bg-[#C66545] disabled:opacity-50"
            >
              {curating ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Database className="h-3.5 w-3.5" />
              )}
              Curate Immutable Snapshot ({samples.length} filtered)
            </button>
          </div>
        </div>

        {/* Captured samples table with inline editing */}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-black/8 text-[11px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                <th className="py-2 pr-3">Model / Verdict</th>
                <th className="py-2 pr-3">Metrics</th>
                <th className="py-2 pr-3">Prompt &amp; Original</th>
                <th className="py-2 pr-3">Ideal Output (Inline Edit)</th>
                <th className="py-2">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-black/6 dark:divide-white/8">
              {samples.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-6 text-center text-[#7D7B74]">
                    No captured serving samples match the current filter.
                  </td>
                </tr>
              ) : (
                samples.map((s) => {
                  const isEditing = editingId === s.id;
                  return (
                    <tr key={s.id} className="align-top">
                      <td className="py-2.5 pr-3">
                        <div className="font-mono text-[11px] font-semibold">{s.modelId}</div>
                        <span
                          className={`mt-1 inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            s.verdict === "good"
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                              : s.verdict === "bad"
                                ? "bg-red-500/15 text-red-700 dark:text-red-300"
                                : "bg-[#D97757]/15 text-[#D97757]"
                          }`}
                        >
                          {s.verdict}
                        </span>
                        {s.tags.length > 0 && (
                          <div className="mt-1 flex flex-wrap gap-1">
                            {s.tags.map((t) => (
                              <span
                                key={t}
                                className="rounded bg-black/5 px-1.5 py-0.5 font-mono text-[10px] dark:bg-white/10"
                              >
                                #{t}
                              </span>
                            ))}
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        <div>HTTP {s.statusCode}</div>
                        <div>{s.latencyMs.toFixed(0)} ms</div>
                        <div>score: {s.score !== undefined ? s.score.toFixed(2) : "—"}</div>
                      </td>
                      <td className="max-w-md py-2.5 pr-3">
                        <div className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                          {s.prompt}
                        </div>
                        <div className="mt-1 rounded-lg bg-black/[0.03] p-1.5 font-mono text-[11px] text-[#6B6A64] dark:bg-white/[0.04] dark:text-[#9E9C94]">
                          {s.originalOutput || "(empty)"}
                        </div>
                      </td>
                      <td className="min-w-[240px] py-2.5 pr-3">
                        {isEditing ? (
                          <div className="space-y-1.5">
                            <textarea
                              rows={2}
                              value={editIdeal}
                              onChange={(e) => setEditIdeal(e.target.value)}
                              className="w-full rounded-lg border border-[#D97757] bg-white p-1.5 font-mono text-[11px] dark:bg-[#141413]"
                            />
                            <div className="flex flex-wrap gap-1.5">
                              <select
                                value={editVerdict}
                                onChange={(e) => setEditVerdict(e.target.value as SampleVerdict)}
                                className="rounded border border-black/10 bg-white px-2 py-0.5 text-[11px] dark:border-white/12 dark:bg-[#141413]"
                              >
                                <option value="edited">edited</option>
                                <option value="good">good</option>
                                <option value="bad">bad</option>
                              </select>
                              <input
                                value={editTags}
                                onChange={(e) => setEditTags(e.target.value)}
                                placeholder="tags"
                                className="flex-1 rounded border border-black/10 bg-white px-2 py-0.5 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
                              />
                              <button
                                type="button"
                                onClick={() => void handleSaveInlineEdit(s.id)}
                                className="rounded bg-[#D97757] px-2.5 py-0.5 text-[11px] font-semibold text-white"
                              >
                                Save
                              </button>
                              <button
                                type="button"
                                onClick={() => setEditingId(null)}
                                className="rounded border border-black/10 px-2 py-0.5 text-[11px]"
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
                        ) : (
                          <div className="font-mono text-[11px] text-emerald-700 dark:text-emerald-300">
                            {s.idealOutput ?? (
                              <span className="text-[#7D7B74]">(click Edit to supply ideal output)</span>
                            )}
                          </div>
                        )}
                      </td>
                      <td className="py-2.5">
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            title="Edit ideal output inline"
                            onClick={() => {
                              setEditingId(s.id);
                              setEditIdeal(s.idealOutput ?? s.originalOutput);
                              setEditVerdict("edited");
                              setEditTags(s.tags.join(", "));
                            }}
                            className="rounded-lg p-1.5 text-[#6B6A64] hover:bg-black/5 hover:text-[#141413] dark:hover:bg-white/10"
                          >
                            <Edit3 className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            title="Delete sample"
                            onClick={() => {
                              void deleteFlywheelSample(s.id)
                                .then(() => refreshAll())
                                .catch((e) => onError(e instanceof Error ? e.message : String(e)));
                            }}
                            className="rounded-lg p-1.5 text-[#6B6A64] hover:bg-red-500/15 hover:text-red-600"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Stage 2 & 3: One-Click Flywheel Launch + Gated Promotion State Machine */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Stage 2: One-Click Flywheel Launch */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <Rocket className="h-4 w-4 text-[#D97757]" />
            2. One-Click Flywheel Launch (Immutable Lineage)
          </h2>
          <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
            Launch a LoRA / SFT / DPO / Distill run directly from a curated SHA-256 snapshot.
            Lineage is sealed as <code className="font-mono">snapshot → job → artifact</code>.
          </p>

          <label className="flex flex-col gap-1 text-xs">
            <span className="text-[11px] text-[#6B6A64]">Curated Dataset Snapshot</span>
            <select
              value={launchSnapId}
              onChange={(e) => setLaunchSnapId(e.target.value)}
              aria-label="Curated Dataset Snapshot"
              className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            >
              <option value="">Select snapshot…</option>
              {(lineage?.snapshots ?? []).map((snap) => (
                <option key={snap.id} value={snap.id}>
                  {snap.name} ({snap.format.toUpperCase()} · {snap.recordCount} rows ·{" "}
                  {snap.sha256Digest.slice(0, 8)})
                </option>
              ))}
            </select>
          </label>

          <div className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64]">Base Model</span>
              <input
                value={launchBaseModel}
                onChange={(e) => setLaunchBaseModel(e.target.value)}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64]">Method</span>
              <select
                value={launchMethod}
                onChange={(e) => setLaunchMethod(e.target.value as FlywheelTrainMethod)}
                aria-label="Training Method"
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 text-xs dark:border-white/12 dark:bg-[#141413]"
              >
                <option value="lora">LoRA / QLoRA</option>
                <option value="sft">Full SFT</option>
                <option value="dpo">DPO Preference</option>
                <option value="distill">1 MiB Distill</option>
              </select>
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64]">Serving Hot-Mount Slot</span>
              <input
                value={launchSlot}
                onChange={(e) => setLaunchSlot(e.target.value)}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <div className="grid grid-cols-2 gap-2">
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64]">Rank</span>
                <input
                  type="number"
                  value={launchRank}
                  onChange={(e) => setLaunchRank(e.target.value)}
                  className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64]">Epochs</span>
                <input
                  type="number"
                  value={launchEpochs}
                  onChange={(e) => setLaunchEpochs(e.target.value)}
                  className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                />
              </label>
            </div>
          </div>

          <button
            type="button"
            disabled={launching || !launchSnapId}
            onClick={() => void handleLaunchRun()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white hover:bg-[#C66545] disabled:opacity-50"
          >
            {launching ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Rocket className="h-3.5 w-3.5" />}
            Launch Linked Flywheel Run
          </button>
        </div>

        {/* Stage 3: Gated Promotion & Hot-Mount State Machine */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <GitBranch className="h-4 w-4 text-emerald-600" />
              3. Gated Promotion &amp; Hot-Mount Readiness
            </h2>
            <span className="font-mono text-[10px] text-[#7D7B74]">
              Candidate → GatePassed → Promoted / RolledBack
            </span>
          </div>

          <div className="space-y-2.5">
            {(lineage?.artifacts ?? []).length === 0 ? (
              <div className="rounded-xl border border-dashed border-black/10 p-6 text-center text-xs text-[#7D7B74] dark:border-white/10">
                Launch a flywheel run from a curated snapshot to create a tracked candidate
                artifact.
              </div>
            ) : (
              (lineage?.artifacts ?? []).map((art) => (
                <div
                  key={art.artifactId}
                  className="space-y-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        {art.artifactId}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${STATE_BADGE[art.state]}`}
                      >
                        {art.state}
                      </span>
                      <span className="rounded-md bg-black/5 px-1.5 py-0.5 font-mono text-[10px] dark:bg-white/10">
                        slot: {art.slot}
                      </span>
                      {art.hotMountReady && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                          <CheckCircle2 className="h-3 w-3" />
                          Hot-Mount Ready
                        </span>
                      )}
                    </div>
                    <span className="font-mono text-[10px] text-[#7D7B74]">
                      {art.flywheelSnapshotId} → {art.trainingJobId}
                    </span>
                  </div>

                  {art.evalGate && (
                    <div className="flex flex-wrap items-center gap-3 rounded-lg border border-black/6 bg-white px-2.5 py-1.5 font-mono text-[11px] dark:border-white/8 dark:bg-[#1A1917]">
                      <span
                        className={
                          art.evalGate.passed
                            ? "font-semibold text-emerald-600"
                            : "font-semibold text-red-600"
                        }
                      >
                        {art.evalGate.passed ? "GATE PASSED" : "GATE FAILED"}
                      </span>
                      <span>
                        delta {(art.evalGate.deltaVsBaseline >= 0 ? "+" : "")}
                        {(art.evalGate.deltaVsBaseline * 100).toFixed(1)}%
                      </span>
                      <span>pass {(art.evalGate.passRate * 100).toFixed(0)}%</span>
                      <span>regressions: {art.evalGate.regressions}</span>
                      <span className="text-[#7D7B74]">{art.evalGate.evaluator}</span>
                    </div>
                  )}

                  {art.forceAuditReason && (
                    <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] text-amber-800 dark:text-amber-200">
                      Force-promoted audit reason: {art.forceAuditReason}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-2">
                    {art.state !== "promoted" && (
                      <button
                        type="button"
                        onClick={() =>
                          setGateArtifactId(gateArtifactId === art.artifactId ? null : art.artifactId)
                        }
                        className="inline-flex items-center gap-1 rounded-lg border border-black/10 bg-white px-2.5 py-1 text-[11px] font-medium dark:border-white/12 dark:bg-[#1A1917]"
                      >
                        <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
                        Bind Eval Gate
                      </button>
                    )}
                    {art.state === "gate_passed" && (
                      <button
                        type="button"
                        disabled={busyArtifactId === art.artifactId}
                        onClick={() => void handlePromote(art, false)}
                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                      >
                        Promote to Slot
                      </button>
                    )}
                    {(art.state === "gate_failed" || art.state === "candidate") && (
                      <button
                        type="button"
                        onClick={() =>
                          setForceArtifactId(
                            forceArtifactId === art.artifactId ? null : art.artifactId,
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] font-semibold text-amber-800 dark:text-amber-200"
                      >
                        <ShieldAlert className="h-3.5 w-3.5" />
                        Force Promote (Audit)
                      </button>
                    )}
                    {art.state === "promoted" && art.previousPromotedArtifactId && (
                      <button
                        type="button"
                        disabled={busyArtifactId === art.artifactId}
                        onClick={() => void handleRollback(art)}
                        className="inline-flex items-center gap-1 rounded-lg border border-red-500/30 bg-red-500/10 px-2.5 py-1 text-[11px] font-semibold text-red-700 dark:text-red-300"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        Rollback to {art.previousPromotedArtifactId}
                      </button>
                    )}
                  </div>

                  {/* Inline Eval Gate binder */}
                  {gateArtifactId === art.artifactId && (
                    <div className="grid grid-cols-2 gap-2 rounded-lg border border-black/10 bg-white p-2.5 sm:grid-cols-6 dark:border-white/12 dark:bg-[#1A1917]">
                      <select
                        value={gatePassed ? "pass" : "fail"}
                        onChange={(e) => setGatePassed(e.target.value === "pass")}
                        className="rounded border border-black/10 px-2 py-1 text-[11px] dark:border-white/12 dark:bg-[#141413]"
                      >
                        <option value="pass">Pass</option>
                        <option value="fail">Fail</option>
                      </select>
                      <input
                        value={gateBaseScore}
                        onChange={(e) => setGateBaseScore(e.target.value)}
                        placeholder="Baseline"
                        className="rounded border border-black/10 px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
                      />
                      <input
                        value={gateCandScore}
                        onChange={(e) => setGateCandScore(e.target.value)}
                        placeholder="Candidate"
                        className="rounded border border-black/10 px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
                      />
                      <input
                        value={gatePassRate}
                        onChange={(e) => setGatePassRate(e.target.value)}
                        placeholder="Pass rate"
                        className="rounded border border-black/10 px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
                      />
                      <input
                        value={gateRegressions}
                        onChange={(e) => setGateRegressions(e.target.value)}
                        placeholder="Regr"
                        className="rounded border border-black/10 px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
                      />
                      <button
                        type="button"
                        onClick={() => void handleBindGate(art.artifactId)}
                        className="rounded bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white"
                      >
                        Save Gate
                      </button>
                      <input
                        value={gateEvaluator}
                        onChange={(e) => setGateEvaluator(e.target.value)}
                        placeholder="Evaluator name"
                        className="col-span-2 rounded border border-black/10 px-2 py-1 font-mono text-[11px] sm:col-span-6 dark:border-white/12 dark:bg-[#141413]"
                      />
                    </div>
                  )}

                  {/* Inline Force-Promote Audit Guard */}
                  {forceArtifactId === art.artifactId && (
                    <div className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-500/40 bg-amber-500/5 p-2">
                      <input
                        value={forceReason}
                        onChange={(e) => setForceReason(e.target.value)}
                        placeholder="Mandatory force-audit reason (min 8 chars)…"
                        className="flex-1 rounded border border-amber-500/40 bg-white px-2.5 py-1 text-[11px] dark:bg-[#141413]"
                      />
                      <button
                        type="button"
                        disabled={forceReason.trim().length < 8}
                        onClick={() => void handlePromote(art, true)}
                        className="rounded bg-amber-600 px-3 py-1 text-[11px] font-semibold text-white disabled:opacity-40"
                      >
                        Confirm Force Promote
                      </button>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
