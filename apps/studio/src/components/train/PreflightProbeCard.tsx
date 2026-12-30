import { Gauge, Loader2, Sparkles, Zap } from "lucide-react";
import { useState } from "react";
import { runPreflightProbe, type PreFlightProbeReport } from "../../trainApi";

interface PreflightProbeCardProps {
  model: string;
  dataMode: "inline" | "path" | "hf" | "traces" | "synth";
  dataPath: string;
  inlineData: string;
  inlineFormat: "jsonl" | "csv" | "tsv" | "md" | "txt";
  quant: string;
  rank: number;
  onApplyRecommendedLr?: (lr: number) => void;
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
}

function LrCurveSvg({ points }: { points: Array<{ step: number; lr: number; loss: number }> }) {
  if (points.length < 2) return null;
  const losses = points.map((p) => p.loss).filter(Number.isFinite);
  if (losses.length < 2) return null;
  const minL = Math.min(...losses);
  const maxL = Math.max(...losses);
  const span = Math.max(maxL - minL, 1e-4);
  const w = 360;
  const h = 76;
  const padX = 12;
  const padY = 10;
  const innerW = w - padX * 2;
  const innerH = h - padY * 2;
  const poly = points
    .map((p, idx) => {
      const x = padX + (idx / Math.max(1, points.length - 1)) * innerW;
      const y = padY + (1 - (p.loss - minL) / span) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="h-20 w-full">
      <polyline
        fill="none"
        stroke="#D97757"
        strokeWidth="2"
        strokeLinejoin="round"
        strokeLinecap="round"
        points={poly}
      />
    </svg>
  );
}

export function PreflightProbeCard({
  model,
  dataMode,
  dataPath,
  inlineData,
  inlineFormat,
  quant,
  rank,
  onApplyRecommendedLr,
  onNotice,
  onError,
}: PreflightProbeCardProps) {
  const [runLrFinder, setRunLrFinder] = useState(true);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<PreFlightProbeReport | null>(null);

  const canRun =
    model.trim().length > 0 &&
    (dataMode === "inline" || dataMode === "synth"
      ? inlineData.trim().length > 0
      : dataMode === "path" && dataPath.trim().length > 0);

  const handleRun = async () => {
    if (!canRun) return;
    setBusy(true);
    try {
      const payload =
        dataMode === "inline" || dataMode === "synth"
          ? {
              modelDir: model.trim(),
              inlineData,
              inlineFormat,
              quant: quant || "q4",
              rank: rank || 16,
              runLrFinder,
            }
          : {
              modelDir: model.trim(),
              dataPath: dataPath.trim(),
              quant: quant || "q4",
              rank: rank || 16,
              runLrFinder,
            };
      const res = await runPreflightProbe(payload);
      setReport(res);
      onNotice?.(
        `GPU preflight probe complete: ${Math.round(res.measuredTokPerSec)} tok/s · micro-batch ${res.recommendedMicroBatch}${res.recommendedLr ? ` · recommended LR ${res.recommendedLr.toExponential(2)}` : ""}`,
      );
    } catch (err) {
      onError?.(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
          <Gauge className="h-3.5 w-3.5 text-[#D97757]" />
          2-Step Physical GPU Micro-Probe &amp; LR Finder
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
            <input
              type="checkbox"
              checked={runLrFinder}
              onChange={(e) => setRunLrFinder(e.target.checked)}
              className="accent-[#D97757]"
            />
            Include LR Finder
          </label>
          <button
            type="button"
            disabled={busy || !canRun}
            onClick={() => void handleRun()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#D97757]/40 bg-[#D97757]/12 px-2.5 py-1 text-[11px] font-semibold text-[#D97757] transition hover:bg-[#D97757]/20 disabled:opacity-45"
          >
            {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : <Zap className="h-3 w-3" />}
            {busy ? "Probing GPU..." : "Run GPU Probe"}
          </button>
        </div>
      </div>

      {!report ? (
        <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
          Runs 2 real forward/backward steps on your GPU (automatically reclaiming idle inference
          VRAM first) to measure exact throughput, safe micro-batch, epoch ETA, and optional LR
          curve.
        </p>
      ) : (
        <div className="space-y-2 rounded-xl border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div>
              <div className="text-[10px] text-[#7D7B74]">Measured Speed</div>
              <div className="font-mono text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {Math.round(report.measuredTokPerSec).toLocaleString()} tok/s
              </div>
            </div>
            <div>
              <div className="text-[10px] text-[#7D7B74]">Safe Micro-Batch</div>
              <div className="font-mono text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {report.recommendedMicroBatch}
                {report.oomBackoffs > 0 ? ` (${report.oomBackoffs} OOM backoffs)` : ""}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-[#7D7B74]">Initial Loss / Step</div>
              <div className="font-mono text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {report.initialLoss.toFixed(3)} · {report.meanStepMs.toFixed(0)} ms
              </div>
            </div>
            <div>
              <div className="text-[10px] text-[#7D7B74]">Est. Epoch Time</div>
              <div className="font-mono text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                {report.estimatedEpochSecs < 60
                  ? `${report.estimatedEpochSecs.toFixed(1)}s`
                  : `${(report.estimatedEpochSecs / 60).toFixed(1)}m`}
              </div>
            </div>
          </div>

          {report.lrCurve.length >= 2 && (
            <div className="rounded-lg border border-black/6 bg-[#FAF9F5] p-2 dark:border-white/8 dark:bg-[#141413]">
              <div className="mb-1 flex items-center justify-between text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                <span>LR Finder Loss Curve ({report.lrCurve.length} steps)</span>
                {report.recommendedLr !== undefined && (
                  <span className="font-mono font-semibold text-[#D97757]">
                    Recommended LR: {report.recommendedLr.toExponential(2)}
                  </span>
                )}
              </div>
              <LrCurveSvg points={report.lrCurve} />
            </div>
          )}

          {report.recommendedLr !== undefined && onApplyRecommendedLr && (
            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => onApplyRecommendedLr(report.recommendedLr!)}
                className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#c56343]"
              >
                <Sparkles className="h-3 w-3" />
                Apply LR {report.recommendedLr.toExponential(2)}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
