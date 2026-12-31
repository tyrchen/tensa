import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gauge,
  Info,
  Loader2,
  Plus,
  Radio,
  RefreshCw,
} from "lucide-react";
import {
  fetchTelemetryRun,
  fetchTelemetryRuns,
  ingestTelemetryPoints,
  subscribeHardwareTelemetry,
  type DiagnosisSeverity,
  type HardwareDiagnosis,
  type TelemetryPoint,
  type TelemetryRunSummary,
} from "../../studioPhase4Api";

const SEVERITY_STYLES: Record<DiagnosisSeverity, string> = {
  healthy: "border-emerald-500/40 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200",
  warning: "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200",
  critical: "border-red-500/50 bg-red-500/12 text-red-800 dark:text-red-200",
  info: "border-slate-500/30 bg-slate-500/10 text-slate-700 dark:text-slate-300",
};

function SparklineCard({
  title,
  unit,
  color,
  points,
  accessor,
  domainMin,
  domainMax,
}: {
  title: string;
  unit: string;
  color: string;
  points: TelemetryPoint[];
  accessor: (p: TelemetryPoint) => number | undefined;
  domainMin?: number;
  domainMax?: number;
}) {
  const series = points
    .map((p) => ({ step: p.step, value: accessor(p) }))
    .filter((d): d is { step: number; value: number } => typeof d.value === "number" && Number.isFinite(d.value));

  if (series.length === 0) {
    return (
      <div className="flex h-44 w-full flex-col justify-between rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">{title}</div>
        <div className="flex flex-1 items-center justify-center text-xs text-[#7D7B74]">
          No {title} samples reported yet.
        </div>
      </div>
    );
  }

  const values = series.map((s) => s.value);
  const minV = domainMin ?? Math.min(...values);
  const maxV = domainMax ?? Math.max(...values);
  const span = Math.max(maxV - minV, 1e-4);
  const width = 480;
  const height = 110;
  const padX = 16;
  const padY = 12;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const coords = series.map((d, i) => {
    const x = series.length === 1 ? padX + innerW / 2 : padX + (i / (series.length - 1)) * innerW;
    const clamped = Math.min(maxV, Math.max(minV, d.value));
    const y = padY + (1 - (clamped - minV) / span) * innerH;
    return { x, y, value: d.value };
  });
  const linePath = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaPath =
    coords.length > 1
      ? `${linePath} L${coords[coords.length - 1].x.toFixed(1)},${(height - padY).toFixed(1)} L${coords[0].x.toFixed(1)},${(height - padY).toFixed(1)} Z`
      : "";
  const latest = series[series.length - 1].value;

  return (
    <div className="w-full rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
      <div className="mb-1.5 flex items-baseline justify-between gap-2">
        <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">{title}</span>
        <span className="font-mono text-xs font-semibold" style={{ color }}>
          {latest.toFixed(1)}
          {unit}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-28 w-full overflow-visible">
        <line
          x1={padX}
          y1={padY}
          x2={width - padX}
          y2={padY}
          stroke="currentColor"
          strokeOpacity="0.08"
          strokeDasharray="3 3"
        />
        <line
          x1={padX}
          y1={height - padY}
          x2={width - padX}
          y2={height - padY}
          stroke="currentColor"
          strokeOpacity="0.1"
        />
        {areaPath && <path d={areaPath} fill={color} fillOpacity="0.10" />}
        <path
          d={linePath}
          fill="none"
          stroke={color}
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        {coords.map((c, idx) => (
          <circle key={idx} cx={c.x} cy={c.y} r="2.6" fill={color} />
        ))}
      </svg>
      <div className="mt-1 flex justify-between font-mono text-[10px] text-[#7D7B74]">
        <span>step {series[0].step}</span>
        <span>
          min {Math.min(...values).toFixed(1)}
          {unit} · max {Math.max(...values).toFixed(1)}
          {unit}
        </span>
        <span>step {series[series.length - 1].step}</span>
      </div>
    </div>
  );
}

export function HardwareTelemetryPanel({
  onNotice,
  onError,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}) {
  const [runs, setRuns] = useState<TelemetryRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [points, setPoints] = useState<TelemetryPoint[]>([]);
  const [diagnosis, setDiagnosis] = useState<HardwareDiagnosis | null>(null);
  const [sseConnected, setSseConnected] = useState(false);
  const [loading, setLoading] = useState(false);

  // Quick probe / replay telemetry publisher
  const [probeRunId, setProbeRunId] = useState("h100-qwen4-run");
  const [probeProfile, setProbeProfile] = useState<
    "healthy" | "hbm" | "padding" | "launch" | "vram"
  >("healthy");
  const [ingesting, setIngesting] = useState(false);

  const loadRuns = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchTelemetryRuns();
      setRuns(res.runs);
      if (!selectedRunId && res.runs.length > 0) {
        setSelectedRunId(res.runs[0].runId);
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [onError, selectedRunId]);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  useEffect(() => {
    if (!selectedRunId) return;
    let active = true;
    void fetchTelemetryRun(selectedRunId, 500)
      .then((hist) => {
        if (!active) return;
        setPoints(hist.points);
        setDiagnosis(hist.diagnosis);
      })
      .catch((e) => {
        if (active) onError(e instanceof Error ? e.message : String(e));
      });

    setSseConnected(true);
    const unsub = subscribeHardwareTelemetry(selectedRunId, {
      onSnapshot: (snap) => {
        if (!active) return;
        setPoints(snap.points);
        if (snap.diagnosis) setDiagnosis(snap.diagnosis);
      },
      onFrame: (frame) => {
        if (!active) return;
        setPoints((prev) => [...prev, frame.point].slice(-500));
        setDiagnosis(frame.diagnosis);
      },
      onError: () => {
        if (active) setSseConnected(false);
      },
    });
    return () => {
      active = false;
      setSseConnected(false);
      unsub();
    };
  }, [onError, selectedRunId]);

  const handleEmitSampleTelemetry = async () => {
    const rid = probeRunId.trim() || "h100-qwen4-run";
    setIngesting(true);
    onError(null);
    onNotice(null);
    try {
      const baseStep = selectedRunId === rid && points.length > 0 ? points[points.length - 1].step + 1 : 1;
      const presets: Record<typeof probeProfile, Partial<TelemetryPoint>> = {
        healthy: {
          hbmBandwidthGbps: 2180,
          hbmUtilizationPct: 64,
          tensorCoreMfuPct: 58.4,
          effectiveNonPadTokenPct: 94.2,
          tokensPerSec: 18400,
          stepTimeMs: 41.2,
          vramUsedMib: 52400,
          vramTotalMib: 81920,
          cudaGraphReplays: 120,
        },
        hbm: {
          hbmBandwidthGbps: 2950,
          hbmUtilizationPct: 88.5,
          tensorCoreMfuPct: 26.0,
          effectiveNonPadTokenPct: 91.0,
          tokensPerSec: 9200,
          stepTimeMs: 82.0,
          vramUsedMib: 48000,
          vramTotalMib: 81920,
          cudaGraphReplays: 64,
        },
        padding: {
          hbmBandwidthGbps: 1450,
          hbmUtilizationPct: 52.0,
          tensorCoreMfuPct: 34.0,
          effectiveNonPadTokenPct: 54.5,
          tokensPerSec: 7100,
          stepTimeMs: 74.0,
          vramUsedMib: 41000,
          vramTotalMib: 81920,
          cudaGraphReplays: 40,
        },
        launch: {
          hbmBandwidthGbps: 980,
          hbmUtilizationPct: 31.0,
          tensorCoreMfuPct: 21.5,
          effectiveNonPadTokenPct: 92.0,
          tokensPerSec: 5400,
          stepTimeMs: 98.0,
          vramUsedMib: 38000,
          vramTotalMib: 81920,
          cudaGraphReplays: 0,
        },
        vram: {
          hbmBandwidthGbps: 2300,
          hbmUtilizationPct: 71.0,
          tensorCoreMfuPct: 51.0,
          effectiveNonPadTokenPct: 93.0,
          tokensPerSec: 14200,
          stepTimeMs: 53.0,
          vramUsedMib: 77800,
          vramTotalMib: 81920,
          cudaGraphReplays: 90,
        },
      };
      const cfg = presets[probeProfile];
      const batch: TelemetryPoint[] = [0, 1, 2].map((i) => ({
        step: baseStep + i,
        loss: Math.max(0.2, 1.45 - (baseStep + i) * 0.04),
        gradNorm: 0.82 - i * 0.05,
        learningRate: 2e-4,
        ...cfg,
      }));
      const res = await ingestTelemetryPoints(rid, batch);
      setSelectedRunId(rid);
      await loadRuns();
      const hist = await fetchTelemetryRun(rid, 500);
      setPoints(hist.points);
      setDiagnosis(hist.diagnosis);
      onNotice(
        `Ingested ${res.ingested} steps for ${rid} · Rust diagnosis: ${res.diagnosis?.badge ?? "updated"}`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setIngesting(false);
    }
  };

  const latest = useMemo(() => (points.length > 0 ? points[points.length - 1] : null), [points]);
  const vramPct =
    latest?.vramUsedMib !== undefined && latest?.vramTotalMib && latest.vramTotalMib > 0
      ? (latest.vramUsedMib / latest.vramTotalMib) * 100
      : undefined;

  return (
    <div className="w-full min-w-0 space-y-5">
      {/* Top Toolbar: Run Selector + Live SSE Badge + Emitter */}
      <div className="flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#D97757]/15 text-[#D97757]">
            <Gauge className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Real-Time GPU &amp; Training Hardware Telemetry
            </h2>
            <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              Live SSE hardware counters with single-source-of-truth Rust bottleneck diagnosis
            </p>
          </div>
          <select
            value={selectedRunId}
            onChange={(e) => setSelectedRunId(e.target.value)}
            aria-label="Select Telemetry Run"
            className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
          >
            <option value="">Select run…</option>
            {runs.map((r) => (
              <option key={r.runId} value={r.runId}>
                {r.runId} (step {r.latestStep} · {r.diagnosis.badge})
              </option>
            ))}
          </select>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono text-[11px] font-medium ${
              sseConnected
                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                : "bg-black/6 text-[#7D7B74] dark:bg-white/10"
            }`}
          >
            <Radio className={`h-3 w-3 ${sseConnected ? "animate-pulse" : ""}`} />
            {sseConnected ? "SSE Live" : "Idle"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            value={probeRunId}
            onChange={(e) => setProbeRunId(e.target.value)}
            placeholder="Run ID"
            className="w-36 rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
          />
          <select
            value={probeProfile}
            onChange={(e) =>
              setProbeProfile(e.target.value as "healthy" | "hbm" | "padding" | "launch" | "vram")
            }
            aria-label="Telemetry Replay Profile"
            className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 text-xs dark:border-white/12 dark:bg-[#141413]"
          >
            <option value="healthy">Compute-Bound (Healthy)</option>
            <option value="hbm">HBM-Bound</option>
            <option value="padding">Padding-Wasted</option>
            <option value="launch">Launch-Bound (0 Graphs)</option>
            <option value="vram">VRAM-Pressure (&gt;92%)</option>
          </select>
          <button
            type="button"
            disabled={ingesting}
            onClick={() => void handleEmitSampleTelemetry()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#C66545] disabled:opacity-50"
          >
            {ingesting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
            Ingest Steps
          </button>
          <button
            type="button"
            onClick={() => void loadRuns()}
            disabled={loading}
            className="rounded-xl border border-black/10 p-1.5 dark:border-white/12"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {/* Rust Single-Source-of-Truth Bottleneck Diagnosis Banner */}
      {diagnosis && (
        <div
          className={`flex w-full flex-wrap items-start justify-between gap-3 rounded-2xl border p-4 text-xs ${SEVERITY_STYLES[diagnosis.severity]}`}
        >
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              {diagnosis.severity === "healthy" ? (
                <CheckCircle2 className="h-4 w-4 shrink-0" />
              ) : diagnosis.severity === "info" ? (
                <Info className="h-4 w-4 shrink-0" />
              ) : (
                <AlertTriangle className="h-4 w-4 shrink-0" />
              )}
              <span className="rounded-full bg-black/10 px-2.5 py-0.5 font-mono text-[11px] font-bold dark:bg-white/15">
                {diagnosis.badge}
              </span>
              <span className="font-mono text-[10px] uppercase opacity-75">
                {diagnosis.kind}
              </span>
            </div>
            <div className="font-medium">{diagnosis.summary}</div>
            <div className="opacity-90">Recommendation: {diagnosis.recommendation}</div>
          </div>
          {latest && (
            <div className="font-mono text-[11px] opacity-85">
              Step #{latest.step} · LR{" "}
              {latest.learningRate !== undefined ? latest.learningRate.toExponential(1) : "—"}
            </div>
          )}
        </div>
      )}

      {/* Full-Width 6-Card Hardware KPI Grid */}
      <div className="grid w-full grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            Tensor Core MFU
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-[#D97757]">
            {latest?.tensorCoreMfuPct !== undefined ? `${latest.tensorCoreMfuPct.toFixed(1)}%` : "—"}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            HBM Bandwidth / Util
          </div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#3B82F6]">
            {latest?.hbmBandwidthGbps !== undefined ? `${latest.hbmBandwidthGbps.toFixed(0)} GB/s` : "—"}
            <span className="ml-1.5 text-xs text-[#7D7B74]">
              ({latest?.hbmUtilizationPct !== undefined ? `${latest.hbmUtilizationPct.toFixed(0)}%` : "—"})
            </span>
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            Non-Pad Eff Tokens
          </div>
          <div className="mt-1 font-mono text-2xl font-semibold text-emerald-600 dark:text-emerald-400">
            {latest?.effectiveNonPadTokenPct !== undefined
              ? `${latest.effectiveNonPadTokenPct.toFixed(1)}%`
              : "—"}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            VRAM Headroom
          </div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
            {vramPct !== undefined ? `${vramPct.toFixed(1)}%` : "—"}
          </div>
          {latest?.vramUsedMib !== undefined && latest?.vramTotalMib !== undefined && (
            <div className="mt-1 font-mono text-[10px] text-[#7D7B74]">
              {(latest.vramUsedMib / 1024).toFixed(1)} / {(latest.vramTotalMib / 1024).toFixed(1)} GiB
            </div>
          )}
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            Throughput / Step
          </div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#141413] dark:text-[#F4F3EE]">
            {latest?.tokensPerSec !== undefined ? `${latest.tokensPerSec.toFixed(0)} tok/s` : "—"}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-[#7D7B74]">
            {latest?.stepTimeMs !== undefined ? `${latest.stepTimeMs.toFixed(1)} ms/step` : "—"}
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-3.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
            CUDA Graph Replays
          </div>
          <div className="mt-1 flex items-center gap-1.5 font-mono text-2xl font-semibold text-[#8B5CF6]">
            <Cpu className="h-4 w-4" />
            {latest?.cudaGraphReplays !== undefined ? latest.cudaGraphReplays : "—"}
          </div>
        </div>
      </div>

      {/* Full-Width Responsive Sparklines Grid */}
      <div className="grid w-full grid-cols-1 gap-4 lg:grid-cols-2 xl:grid-cols-3">
        <SparklineCard
          title="Tensor Core MFU"
          unit="%"
          color="#D97757"
          points={points}
          accessor={(p) => p.tensorCoreMfuPct}
          domainMin={0}
          domainMax={100}
        />
        <SparklineCard
          title="HBM Utilization"
          unit="%"
          color="#3B82F6"
          points={points}
          accessor={(p) => p.hbmUtilizationPct}
          domainMin={0}
          domainMax={100}
        />
        <SparklineCard
          title="Effective Non-Pad Tokens"
          unit="%"
          color="#10B981"
          points={points}
          accessor={(p) => p.effectiveNonPadTokenPct}
          domainMin={0}
          domainMax={100}
        />
        <SparklineCard
          title="Training Loss"
          unit=""
          color="#EF4444"
          points={points}
          accessor={(p) => p.loss}
        />
        <SparklineCard
          title="Throughput (tok/s)"
          unit=""
          color="#8B5CF6"
          points={points}
          accessor={(p) => p.tokensPerSec}
        />
        <SparklineCard
          title="Gradient Norm"
          unit=""
          color="#F59E0B"
          points={points}
          accessor={(p) => p.gradNorm}
        />
      </div>

      {points.length === 0 && (
        <div className="flex w-full items-center justify-center gap-2 rounded-2xl border border-dashed border-black/12 bg-white/60 p-8 text-xs text-[#7D7B74] dark:border-white/12 dark:bg-[#1A1917]/60">
          <Activity className="h-4 w-4 text-[#D97757]" />
          <span>
            No telemetry points yet. Stream steps via{" "}
            <code className="font-mono">POST /v1/studio/telemetry/runs/&#123;run_id&#125;/points</code>{" "}
            or click <strong>Ingest Steps</strong> above.
          </span>
        </div>
      )}
    </div>
  );
}
