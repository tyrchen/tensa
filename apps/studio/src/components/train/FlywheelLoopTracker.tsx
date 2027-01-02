import {
  CheckCircle2,
  Cpu,
  Database,
  Flame,
  Loader2,
  MessageSquare,
  Rocket,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  cancelFlywheelRun,
  fetchFlywheelRuns,
  mountFlywheelRun,
  rollbackFlywheelRun,
  startFlywheelRun,
  type FeedbackSummary,
  type FlywheelEvalComparison,
  type FlywheelRunRecord,
  type FlywheelStage,
  type Fp8StepTelemetry,
  type TrainPrecisionMode,
} from "../../trainApi";

const PIPELINE_STEPS = [
  { id: "feedback", label: "1. Feedback" },
  { id: "dataset", label: "2. Dataset" },
  { id: "train", label: "3. Train" },
  { id: "eval_gate", label: "4. Eval Gate" },
  { id: "hot_mount", label: "5. Hot-Mount" },
] as const;

export function resolveFlywheelStepIndex(stage: FlywheelStage): number {
  switch (stage.stage) {
    case "feedback_collected":
      return 0;
    case "dataset_promoted":
      return 1;
    case "training":
      return 2;
    case "eval_gating":
    case "sealed_artifact":
      return 3;
    case "ready_or_mounted":
      return stage.mounted ? 5 : 4;
    case "cancelled":
    case "failed":
      return -1;
  }
}

export function extractEvalComparison(stage: FlywheelStage): FlywheelEvalComparison | null {
  switch (stage.stage) {
    case "eval_gating":
    case "sealed_artifact":
    case "ready_or_mounted":
      return stage.evalComparison;
    default:
      return null;
  }
}

export function Fp8TelemetryPills({
  telemetry,
  precision,
}: {
  telemetry?: Fp8StepTelemetry | null;
  precision?: string;
}) {
  const isFp8 = precision === "fp8" || Boolean(telemetry && telemetry.activePath !== "disabled");
  if (!isFp8) return null;

  const pathLabel =
    telemetry?.activePath === "hardware_tensor_core"
      ? "HW Tensor Core"
      : telemetry?.activePath === "bf16_circuit_breaker"
        ? "BF16 Circuit Breaker"
        : "Emulated FP8";
  const totalGemms =
    (telemetry?.fp8Gemms ?? 0) + (telemetry?.fp8EmulatedGemms ?? 0);
  const overflows = telemetry?.fp8OverflowCount ?? 0;
  const amaxStr =
    typeof telemetry?.fp8AmaxMax === "number" && Number.isFinite(telemetry.fp8AmaxMax)
      ? telemetry.fp8AmaxMax.toFixed(3)
      : "—";

  return (
    <div
      data-testid="fp8-telemetry-pills"
      className="flex flex-wrap items-center gap-1.5 text-[11px]"
    >
      <span className="inline-flex items-center gap-1 rounded-full border border-indigo-500/35 bg-indigo-500/10 px-2 py-0.5 font-mono font-medium text-indigo-700 dark:text-indigo-300">
        <Cpu className="h-3 w-3" />
        FP8 · {pathLabel}
      </span>
      <span className="rounded-full border border-black/10 bg-black/[0.03] px-2 py-0.5 font-mono text-[#141413] dark:border-white/12 dark:bg-white/[0.04] dark:text-[#F4F3EE]">
        FP8 GEMMs: <strong>{totalGemms.toLocaleString()}</strong>
      </span>
      <span className="rounded-full border border-black/10 bg-black/[0.03] px-2 py-0.5 font-mono text-[#141413] dark:border-white/12 dark:bg-white/[0.04] dark:text-[#F4F3EE]">
        amax: <strong>{amaxStr}</strong>
      </span>
      <span
        className={`rounded-full px-2 py-0.5 font-mono font-medium ${
          overflows === 0
            ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
            : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
        }`}
      >
        Overflow Guard: {overflows}
      </span>
    </div>
  );
}

export function FlywheelLoopTracker({
  defaultModel = "qwen3-1.7b",
  defaultPrecision = "fp8",
  onNotice,
  onError,
  onOpenChat,
  onModelActivity,
}: {
  defaultModel?: string;
  defaultPrecision?: TrainPrecisionMode;
  onNotice?: (msg: string | null) => void;
  onError?: (msg: string | null) => void;
  onOpenChat?: (modelId?: string) => void;
  onModelActivity?: () => void;
}) {
  const [runs, setRuns] = useState<FlywheelRunRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [feedbackSummary, setFeedbackSummary] = useState<FeedbackSummary | null>(null);
  const [modelInput, setModelInput] = useState(defaultModel);
  const [precision, setPrecision] = useState<TrainPrecisionMode>(defaultPrecision);
  const [format, setFormat] = useState<"sft" | "dpo">("sft");
  const [adapterName, setAdapterName] = useState("flywheel-ft");
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await fetchFlywheelRuns();
      setRuns(res.runs);
      if (res.feedbackSummary) {
        setFeedbackSummary(res.feedbackSummary);
      }
      setSelectedRunId((prev) =>
        prev && res.runs.some((r) => r.runId === prev) ? prev : (res.runs[0]?.runId ?? null),
      );
    } catch {
      // Server may not have flywheel runs yet
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, 4000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const activeRun = useMemo(
    () => runs.find((r) => r.runId === selectedRunId) ?? runs[0] ?? null,
    [runs, selectedRunId],
  );

  const evalCmp = activeRun ? extractEvalComparison(activeRun.state) : null;
  const completedIdx = activeRun ? resolveFlywheelStepIndex(activeRun.state) : 0;

  const handlePromoteAndTrain = async () => {
    setBusyAction("promote_train");
    onError?.(null);
    onNotice?.(null);
    try {
      const created = await startFlywheelRun({
        model: modelInput.trim() || defaultModel,
        outDir: `./flywheel_runs/${adapterName.trim() || "flywheel-ft"}`,
        precision,
        format,
        adapterName: adapterName.trim() || "flywheel-ft",
      });
      setSelectedRunId(created.runId);
      setRuns((prev) => [created, ...prev.filter((r) => r.runId !== created.runId)]);
      onNotice?.(
        `Launched closed-loop flywheel run ${created.runId} (${created.precision.toUpperCase()} · ${created.format.toUpperCase()}).`,
      );
      onModelActivity?.();
    } catch (e) {
      onError?.(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const handleMount = async (run: FlywheelRunRecord) => {
    setBusyAction("mount");
    onError?.(null);
    onNotice?.(null);
    try {
      const updated = await mountFlywheelRun(run.runId, {
        adapterName: run.adapterName,
      });
      setRuns((prev) => prev.map((r) => (r.runId === updated.runId ? updated : r)));
      onModelActivity?.();
      onNotice?.(`Hot-mounted adapter lora:${updated.adapterName} live for serving.`);
    } catch (e) {
      onError?.(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRollback = async (run: FlywheelRunRecord) => {
    setBusyAction("rollback");
    onError?.(null);
    onNotice?.(null);
    try {
      const updated = await rollbackFlywheelRun(run.runId);
      setRuns((prev) => prev.map((r) => (r.runId === updated.runId ? updated : r)));
      onModelActivity?.();
      onNotice?.(`Rolled back adapter lora:${updated.adapterName}.`);
    } catch (e) {
      onError?.(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const handleCancel = async (run: FlywheelRunRecord) => {
    setBusyAction("cancel");
    onError?.(null);
    try {
      const updated = await cancelFlywheelRun(run.runId);
      setRuns((prev) => prev.map((r) => (r.runId === updated.runId ? updated : r)));
      onNotice?.(`Cancelled flywheel run ${updated.runId}.`);
    } catch (e) {
      onError?.(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const isMounted =
    activeRun?.state.stage === "ready_or_mounted" && activeRun.state.mounted;
  const canHotMount =
    activeRun !== null &&
    (activeRun.state.stage === "sealed_artifact" ||
      (activeRun.state.stage === "ready_or_mounted" && !activeRun.state.mounted));

  return (
    <section
      data-testid="flywheel-loop-tracker"
      className="w-full min-w-0 space-y-3 rounded-2xl border border-[#D97757]/25 bg-white p-4 dark:border-[#D97757]/30 dark:bg-[#1A1917]"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#D97757]/15 text-[#D97757]">
            <Flame className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Flywheel Loop Tracker
            </h2>
            <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              Feedback → Dataset → Train (BF16 / FP8 / Q4) → Eval Gate → Seal &amp; Hot-Mount
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {feedbackSummary && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-black/10 bg-[#FAF9F5] px-2.5 py-1 font-mono text-[11px] text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]">
              <Database className="h-3 w-3 text-[#D97757]" />
              {feedbackSummary.sftReady} SFT · {feedbackSummary.dpoReady} DPO queued
            </span>
          )}
          <input
            aria-label="Flywheel model"
            value={modelInput}
            onChange={(e) => setModelInput(e.target.value)}
            placeholder="qwen3-1.7b"
            className="w-36 rounded-lg border border-black/10 bg-[#FAF9F5] px-2.5 py-1 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
          />
          <select
            aria-label="Flywheel precision"
            value={precision}
            onChange={(e) => setPrecision(e.target.value as TrainPrecisionMode)}
            className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 text-xs font-medium text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
          >
            <option value="bf16">BF16 LoRA</option>
            <option value="fp8">FP8 Delayed-Scaling</option>
            <option value="q4">Q4 QLoRA</option>
          </select>
          <select
            aria-label="Flywheel dataset format"
            value={format}
            onChange={(e) => setFormat(e.target.value as "sft" | "dpo")}
            className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 text-xs font-medium text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
          >
            <option value="sft">SFT</option>
            <option value="dpo">DPO</option>
          </select>
          <input
            aria-label="Flywheel adapter name"
            value={adapterName}
            onChange={(e) => setAdapterName(e.target.value)}
            placeholder="flywheel-ft"
            className="w-28 rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
          />
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={() => void handlePromoteAndTrain()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#C66647] disabled:opacity-50"
          >
            {busyAction === "promote_train" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Rocket className="h-3.5 w-3.5" />
            )}
            Promote &amp; Train
          </button>
        </div>
      </div>

      {/* 5-Stage Full-Width Stepper */}
      <div className="grid w-full grid-cols-2 gap-2 sm:grid-cols-5">
        {PIPELINE_STEPS.map((step, idx) => {
          const isFailed = activeRun?.state.stage === "failed";
          const isCancelled = activeRun?.state.stage === "cancelled";
          const done = !isFailed && !isCancelled && activeRun !== null && completedIdx > idx;
          const current = !isFailed && !isCancelled && activeRun !== null && completedIdx === idx;
          return (
            <div
              key={step.id}
              data-stage={step.id}
              data-state={done ? "done" : current ? "active" : "pending"}
              className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs transition ${
                done
                  ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200"
                  : current
                    ? "border-[#D97757] bg-[#FFF8F5] font-semibold text-[#C66545] dark:bg-[#241B17] dark:text-[#F4A58A]"
                    : "border-black/8 bg-[#FAF9F5] text-[#7D7B74] dark:border-white/10 dark:bg-[#141413]"
              }`}
            >
              <span>{step.label}</span>
              {done ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
              ) : current ? (
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#D97757]" />
              ) : null}
            </div>
          );
        })}
      </div>

      {/* Active Run Telemetry, Eval Gate Diff & One-Click Hot-Mount / Rollback */}
      {activeRun && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-black/8 bg-[#FAF9F5] px-3.5 py-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
          <div className="flex flex-wrap items-center gap-2.5">
            {runs.length > 1 && (
              <select
                aria-label="Select flywheel run"
                value={activeRun.runId}
                onChange={(e) => setSelectedRunId(e.target.value)}
                className="rounded-lg border border-black/10 bg-white px-2 py-0.5 font-mono text-[11px] dark:border-white/12 dark:bg-[#1A1917]"
              >
                {runs.map((r) => (
                  <option key={r.runId} value={r.runId}>
                    {r.runId} ({r.precision.toUpperCase()} · {r.state.stage})
                  </option>
                ))}
              </select>
            )}
            <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              {activeRun.runId} · {activeRun.model} ·{" "}
              <strong className="uppercase text-[#141413] dark:text-[#F4F3EE]">
                {activeRun.precision}
              </strong>
            </span>

            {activeRun.state.stage === "training" && (
              <>
                <span className="font-mono text-[11px] text-[#D97757]">
                  Step {activeRun.state.step}/{activeRun.state.totalSteps || "…"} (
                  {(activeRun.state.progress * 100).toFixed(0)}%)
                </span>
                <Fp8TelemetryPills
                  precision={activeRun.state.precision}
                  telemetry={activeRun.state.fp8Telemetry}
                />
              </>
            )}

            {evalCmp && (
              <div
                data-testid="flywheel-eval-gate-badge"
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                  evalCmp.gatePassed
                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    : "bg-red-500/15 text-red-700 dark:text-red-300"
                }`}
              >
                {evalCmp.gatePassed ? (
                  <ShieldCheck className="h-3.5 w-3.5" />
                ) : (
                  <ShieldAlert className="h-3.5 w-3.5" />
                )}
                <span>
                  Eval Gate {evalCmp.gatePassed ? "PASS" : "FAIL"}:{" "}
                  {(evalCmp.baselinePassRate * 100).toFixed(0)}% →{" "}
                  {(evalCmp.candidatePassRate * 100).toFixed(0)}% (
                  {evalCmp.delta >= 0 ? "+" : ""}
                  {(evalCmp.delta * 100).toFixed(1)} pp)
                </span>
              </div>
            )}

            {activeRun.state.stage === "failed" && (
              <span className="inline-flex items-center gap-1 text-red-600 dark:text-red-400">
                <XCircle className="h-3.5 w-3.5" />
                Failed at {activeRun.state.failedStage}: {activeRun.state.error}
              </span>
            )}
            {activeRun.state.stage === "cancelled" && (
              <span className="text-amber-700 dark:text-amber-300">
                Cancelled at {activeRun.state.lastStage}
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {activeRun.state.stage === "training" && (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void handleCancel(activeRun)}
                className="rounded-lg border border-black/10 px-2.5 py-1 text-[11px] font-medium text-[#6B6A64] hover:border-red-500/40 hover:text-red-600 dark:border-white/12"
              >
                Cancel Run
              </button>
            )}
            {canHotMount && (
              <button
                type="button"
                disabled={busyAction !== null || (evalCmp !== null && !evalCmp.gatePassed)}
                onClick={() => void handleMount(activeRun)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-emerald-700 disabled:opacity-50"
              >
                {busyAction === "mount" ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Rocket className="h-3 w-3" />
                )}
                Hot-Mount Adapter
              </button>
            )}
            {isMounted && (
              <>
                <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                  Mounted: lora:{activeRun.adapterName}
                </span>
                {onOpenChat && (
                  <button
                    type="button"
                    onClick={() => onOpenChat(`lora:${activeRun.adapterName}`)}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#C66647]"
                  >
                    <MessageSquare className="h-3 w-3" />
                    Chat Live
                  </button>
                )}
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={() => void handleRollback(activeRun)}
                  className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] font-semibold text-amber-800 hover:bg-amber-500/20 dark:text-amber-200"
                >
                  <RotateCcw className="h-3 w-3" />
                  Rollback
                </button>
              </>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
