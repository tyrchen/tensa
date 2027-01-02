import {
  ArrowRight,
  Loader2,
  Pause,
  Play,
  Square,
  Trash2,
} from "lucide-react";
import type { Fp8StepTelemetry, TrainJobInfo, WorkerTaskRecord } from "../../trainApi";
import { Fp8TelemetryPills } from "./FlywheelLoopTracker";
import {
  DualLossSvg,
  HelpTip,
  formatDuration,
  type LossPoint,
} from "./wizardShared";

export interface WizardMonitorStepProps {
  activeJob: TrainJobInfo | null;
  liveFp8Telemetry?: Fp8StepTelemetry | null;
  queuedTask: WorkerTaskRecord | null;
  lossPoints: LossPoint[];
  diagnosis: { tone: "good" | "warn" | "info"; headline: string; detail: string } | null;
  pauseBusy: boolean;
  handleTogglePause: (job: TrainJobInfo) => Promise<void>;
  handleCancelOrDelete: (jobId: string) => Promise<void>;
  onOpenWorkers?: () => void;
}

export function WizardMonitorStep(p: WizardMonitorStepProps) {
  const {
    activeJob, liveFp8Telemetry, queuedTask, lossPoints, diagnosis,
    pauseBusy, handleTogglePause, handleCancelOrDelete, onOpenWorkers,
  } = p;
  const effectiveFp8 = liveFp8Telemetry ?? activeJob?.fp8Telemetry ?? activeJob?.report?.fp8Telemetry;
  return (
    <>
        {/* Right 6 cols: Step 3 Live Monitor & Plain-English Diagnosis */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-6 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="inline-flex items-center text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Step 3 · Live Learning Progress
                <HelpTip
                  title="How to read this chart"
                  body="Orange = error on training examples. Green dashed = error on 10% held-out examples the model never trained on. Both going down means real learning; if green goes up while orange goes down, Tensa restores the best checkpoint automatically."
                />
              </h2>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Automatic 90/10 validation split · zero-VRAM best snapshot · automatic early stop
              </p>
            </div>
            {activeJob && (
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-medium ${
                  activeJob.status === "completed"
                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : activeJob.status === "failed"
                      ? "bg-red-500/15 text-red-700 dark:text-red-300"
                      : activeJob.status === "paused"
                        ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                        : "bg-[#D97757]/15 text-[#D97757]"
                }`}
              >
                {activeJob.status} · {(activeJob.progress * 100).toFixed(0)}%
              </span>
            )}
          </div>

          {queuedTask && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#D97757]/30 bg-[#FFF8F5] px-3 py-2 text-xs dark:bg-[#241B17]">
              <div className="space-y-0.5">
                <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  Dispatched Remote Worker Task{" "}
                  <span className="font-mono text-[#D97757]">{queuedTask.taskId}</span>
                </div>
                <div className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  {queuedTask.method} · {queuedTask.model} · &gt;={queuedTask.minVramGib} GiB ·
                  status: {queuedTask.status}
                </div>
              </div>
              {onOpenWorkers && (
                <button
                  type="button"
                  onClick={onOpenWorkers}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#C96848]"
                >
                  Inspect Queue
                  <ArrowRight className="h-3 w-3" />
                </button>
              )}
            </div>
          )}

          {activeJob && (
            <div className="space-y-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-[11px] text-[#6B6A64]">
                  Pass {activeJob.currentEpoch}/{activeJob.epochs} · Step {activeJob.step}/
                  {activeJob.totalSteps || "…"} ·{" "}
                  {(activeJob.precision ?? activeJob.quant).toUpperCase()} r={activeJob.rank}
                  {activeJob.status === "paused" && (
                    <span className="ml-2 rounded-full bg-amber-500/15 px-2 py-0.5 font-sans text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                      Paused · GPU yielded
                    </span>
                  )}
                </span>
                <div className="flex items-center gap-1.5">
                  {(activeJob.status === "running" || activeJob.status === "paused") && (
                    <button
                      type="button"
                      disabled={pauseBusy}
                      onClick={() => void handleTogglePause(activeJob)}
                      className="inline-flex items-center gap-1 rounded-lg border border-black/10 px-2 py-0.5 text-[11px] text-[#4A4945] hover:border-[#D97757] hover:text-[#D97757] disabled:opacity-50 dark:border-white/12 dark:text-[#C5C3BB]"
                    >
                      {activeJob.status === "paused" ? (
                        <>
                          <Play className="h-3 w-3" /> Resume
                        </>
                      ) : (
                        <>
                          <Pause className="h-3 w-3" /> Pause
                        </>
                      )}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void handleCancelOrDelete(activeJob.jobId)}
                    className="inline-flex items-center gap-1 rounded-lg border border-black/10 px-2 py-0.5 text-[11px] text-[#6B6A64] hover:text-red-600 dark:border-white/12"
                  >
                    {activeJob.status === "running" || activeJob.status === "paused" ? (
                      <>
                        <Square className="h-3 w-3" /> Stop
                      </>
                    ) : (
                      <>
                        <Trash2 className="h-3 w-3" /> Clear
                      </>
                    )}
                  </button>
                </div>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-black/8 dark:bg-white/10">
                <div
                  className="h-full rounded-full bg-[#D97757] transition-all duration-300"
                  style={{ width: `${Math.min(100, Math.max(2, activeJob.progress * 100))}%` }}
                />
              </div>
              <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] text-[#4A4945] dark:text-[#C5C3BB]">
                <span>
                  Train Error:{" "}
                  <strong className="text-[#D97757]">
                    {activeJob.trainNll !== undefined
                      ? `${activeJob.trainNll.toFixed(3)} (PPL ${Math.exp(Math.min(activeJob.trainNll, 10)).toFixed(1)})`
                      : "—"}
                  </strong>
                </span>
                <span>
                  Best Val Error:{" "}
                  <strong className="text-emerald-600 dark:text-emerald-400">
                    {activeJob.bestValNll !== undefined
                      ? `${activeJob.bestValNll.toFixed(3)} (PPL ${Math.exp(Math.min(activeJob.bestValNll, 10)).toFixed(1)})`
                      : "—"}
                  </strong>
                </span>
                {activeJob.tokensPerSec !== undefined && activeJob.tokensPerSec > 0 && (
                  <span>{Math.round(activeJob.tokensPerSec)} tok/s</span>
                )}
                {activeJob.status === "running" && activeJob.etaSecs !== undefined && (
                  <span>ETA ~{formatDuration(activeJob.etaSecs)}</span>
                )}
                {activeJob.status === "paused" && activeJob.elapsedSecs !== undefined && (
                  <span>Elapsed {formatDuration(activeJob.elapsedSecs)}</span>
                )}
                {activeJob.elapsedSecs !== undefined &&
                  activeJob.status !== "running" &&
                  activeJob.status !== "paused" && (
                    <span>Done in {formatDuration(activeJob.elapsedSecs)}</span>
                  )}
              </div>
              {activeJob.status === "running" && activeJob.phaseDetail && (
                <div className="flex items-center gap-1.5 rounded-lg bg-[#D97757]/10 px-2.5 py-1.5 text-[11px] text-[#9A4B31] dark:text-[#F6B99E]">
                  <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                  <span>{activeJob.phaseDetail}</span>
                </div>
              )}
              <Fp8TelemetryPills
                precision={activeJob.precision}
                telemetry={effectiveFp8}
              />
              {activeJob.error && (
                <div className="rounded-lg bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-700 dark:text-red-300">
                  {activeJob.error}
                </div>
              )}
            </div>
          )}

          {diagnosis && (
            <div
              className={`rounded-xl border p-3 text-xs ${
                diagnosis.tone === "good"
                  ? "border-emerald-500/30 bg-emerald-500/8 text-emerald-900 dark:text-emerald-200"
                  : diagnosis.tone === "warn"
                    ? "border-amber-500/30 bg-amber-500/8 text-amber-900 dark:text-amber-200"
                    : "border-black/10 bg-[#FAF9F5] text-[#141413] dark:border-white/10 dark:bg-[#141413] dark:text-[#F4F3EE]"
              }`}
            >
              <div className="font-semibold">{diagnosis.headline}</div>
              <p className="mt-0.5 text-[11px] opacity-90">{diagnosis.detail}</p>
            </div>
          )}

          <DualLossSvg points={lossPoints} />
        </div>

    </>
  );
}
