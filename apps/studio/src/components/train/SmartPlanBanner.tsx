import { useEffect, useState } from "react";
import {
  Cloud,
  Cpu,
  GraduationCap,
  Loader2,
  Server,
  Sparkles,
  Wand2,
} from "lucide-react";
import { fetchSmartTrainPlan, type SmartPlanResponse } from "../../trainApi";

export type DeploymentGoal = "adapter" | "edge_q4" | "edge_q8" | "cloud_bf16";
export type ComputeMode = "local" | "worker";

const METHOD_LABELS: Record<string, string> = {
  qlora_q4: "QLoRA Q4",
  qlora_q8: "QLoRA Q8",
  full_bf16: "Full-FT BF16",
  full_qat_q4: "Full-FT + Group-STE QAT (Q4)",
  full_qat_q8: "Full-FT + Group-STE QAT (Q8)",
  distill_1mib_online: "1 MiB Online Distillation",
  distill_1mib_offline: "1 MiB Offline Top-K Distillation",
  dpo: "DPO Alignment",
  grpo: "GRPO Rule-RL",
  asr: "Multimodal ASR (AuT / Cohere)",
  reranker: "Bidirectional Listwise Reranker",
  cartridge: "Context Cartridge",
};

const GOAL_CARDS: Array<{
  id: DeploymentGoal;
  label: string;
  hint: string;
}> = [
  { id: "adapter", label: "PEFT Adapter", hint: "Hot-mount LoRA (~20 MB)" },
  { id: "edge_q4", label: "Edge Q4 (QAT)", hint: "Bit-exact 4-bit export" },
  { id: "edge_q8", label: "Edge Q8 (QAT)", hint: "High-precision 8-bit" },
  { id: "cloud_bf16", label: "Cloud BF16", hint: "Full-FT or high-rank LoRA" },
];

export function estimateModelParams(modelSpec: string, presetParams?: string): number {
  const source = (presetParams || modelSpec).toLowerCase();
  const match = source.match(/(\d+(?:\.\d+)?)\s*([bm])\b/);
  if (match) {
    const val = Number(match[1]);
    if (Number.isFinite(val) && val > 0) {
      return match[2] === "b" ? Math.round(val * 1_000_000_000) : Math.round(val * 1_000_000);
    }
  }
  return 1_700_000_000;
}

export function SmartPlanBanner({
  datasetKind,
  numExamples,
  modelParams,
  deployment,
  onDeploymentChange,
  useDistill,
  onUseDistillChange,
  teacherModel,
  onTeacherModelChange,
  teacherCache,
  onTeacherCacheChange,
  localVramGib,
  onLocalVramGibChange,
  computeMode,
  onComputeModeChange,
  onlineWorkersCount,
  onPlanChange,
  onApplyRecommendation,
}: {
  datasetKind: "sft" | "dpo" | "grpo" | "asr" | "reranker" | "text_corpus";
  numExamples: number;
  modelParams: number;
  deployment: DeploymentGoal;
  onDeploymentChange: (d: DeploymentGoal) => void;
  useDistill: boolean;
  onUseDistillChange: (v: boolean) => void;
  teacherModel: string;
  onTeacherModelChange: (v: string) => void;
  teacherCache: string;
  onTeacherCacheChange: (v: string) => void;
  localVramGib: number;
  onLocalVramGibChange: (v: number) => void;
  computeMode: ComputeMode;
  onComputeModeChange: (m: ComputeMode) => void;
  onlineWorkersCount: number;
  onPlanChange: (plan: SmartPlanResponse | null) => void;
  onApplyRecommendation: (plan: SmartPlanResponse) => void;
}) {
  const [plan, setPlan] = useState<SmartPlanResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const timer = window.setTimeout(() => {
      setLoading(true);
      void fetchSmartTrainPlan({
        datasetKind,
        numExamples: Math.max(1, numExamples),
        modelParams,
        localVramGib,
        deployment,
        hasOnlineTeacher: useDistill && teacherModel.trim().length > 0 && !teacherCache.trim(),
        hasOfflineTeacherCache: useDistill && teacherCache.trim().length > 0,
        compute:
          computeMode === "worker"
            ? `worker:${typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8420"}`
            : "auto",
      })
        .then((res) => {
          if (cancelled) return;
          setPlan(res);
          onPlanChange(res);
        })
        .catch(() => {
          if (!cancelled) {
            setPlan(null);
            onPlanChange(null);
          }
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }, 280);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    datasetKind,
    numExamples,
    modelParams,
    localVramGib,
    deployment,
    useDistill,
    teacherModel,
    teacherCache,
    computeMode,
    onPlanChange,
  ]);

  const rec = plan?.recommendation;
  const peakGib = rec ? rec.estimatedPeakVramBytes / (1024 * 1024 * 1024) : 0;
  const methodLabel = rec ? (METHOD_LABELS[rec.method] ?? rec.method) : "Calculating...";
  const needsWorkerOrCli =
    rec?.method === "full_bf16" ||
    rec?.method === "full_qat_q4" ||
    rec?.method === "full_qat_q8" ||
    rec?.method === "distill_1mib_online" ||
    rec?.method === "distill_1mib_offline";

  return (
    <div className="space-y-3 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
      {/* Deployment Goal Selector */}
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <Sparkles className="h-3.5 w-3.5 text-[#D97757]" />
            Deployment Goal &amp; Smart Method Advisor
          </span>
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-[#4A4945] dark:text-[#C5C3BB]">
            <input
              type="checkbox"
              checked={useDistill}
              onChange={(e) => onUseDistillChange(e.target.checked)}
              className="accent-[#D97757]"
            />
            <GraduationCap className="h-3.5 w-3.5 text-[#D97757]" />
            1 MiB Teacher Distillation
          </label>
        </div>

        <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
          {GOAL_CARDS.map((g) => {
            const active = deployment === g.id;
            return (
              <button
                key={g.id}
                type="button"
                onClick={() => onDeploymentChange(g.id)}
                className={`rounded-xl border px-2.5 py-2 text-left transition ${
                  active
                    ? "border-[#D97757] bg-[#FFF8F5] ring-1 ring-[#D97757]/35 dark:bg-[#241B17]"
                    : "border-black/10 bg-white hover:border-black/25 dark:border-white/10 dark:bg-[#1A1917]"
                }`}
              >
                <div className="text-[11px] font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {g.label}
                </div>
                <div className="text-[10px] text-[#7D7B74]">{g.hint}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Optional Distillation Teacher Inputs */}
      {useDistill && (
        <div className="grid grid-cols-1 gap-2 rounded-xl border border-[#D97757]/25 bg-[#FFF8F5] p-2.5 sm:grid-cols-2 dark:bg-[#241B17]">
          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
              Online Teacher Model (HF repo or local path)
            </span>
            <input
              value={teacherModel}
              onChange={(e) => onTeacherModelChange(e.target.value)}
              placeholder="e.g. Qwen/Qwen3-8B"
              className="rounded-lg border border-black/10 bg-white px-2.5 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
              Or Offline Top-K Teacher Cache (.bin)
            </span>
            <input
              value={teacherCache}
              onChange={(e) => onTeacherCacheChange(e.target.value)}
              placeholder="optional: ./teacher_topk.bin"
              className="rounded-lg border border-black/10 bg-white px-2.5 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </label>
        </div>
      )}

      {/* Smart Advisor Live Bill of Materials */}
      <div className="rounded-xl border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            {loading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[#D97757]" />
            ) : (
              <Wand2 className="h-3.5 w-3.5 text-[#D97757]" />
            )}
            <span className="rounded-md bg-[#D97757]/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-[#D97757]">
              {methodLabel}
            </span>
            {rec && (
              <>
                <span className="font-mono text-[11px] text-[#4A4945] dark:text-[#C5C3BB]">
                  Peak ~<strong>{peakGib.toFixed(1)} GiB</strong>
                </span>
                <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  {rec.quant.toUpperCase()}
                  {rec.rank > 0 ? ` · r=${rec.rank}` : " · full weights"} · {rec.epochs} ep · ~
                  {rec.estimatedSteps} steps
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                    rec.computeAdvice === "run_local"
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                  }`}
                >
                  {rec.computeAdvice === "run_local" ? "Fits Local GPU" : "Suggest Remote Worker"}
                </span>
              </>
            )}
          </div>
          {plan && (
            <button
              type="button"
              onClick={() => onApplyRecommendation(plan)}
              className="rounded-lg border border-[#D97757]/35 bg-[#D97757]/10 px-2 py-0.5 text-[11px] font-medium text-[#D97757] hover:bg-[#D97757]/20"
            >
              Apply Defaults
            </button>
          )}
        </div>
        {rec && (
          <p className="mt-1.5 text-[11px] leading-relaxed text-[#6B6A64] dark:text-[#9E9C94]">
            {rec.rationale}
          </p>
        )}
      </div>

      {/* Compute Target Selector (Single-GPU Local vs Pull-Based Remote Worker Queue) */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <div className="inline-flex rounded-xl border border-black/10 bg-white p-0.5 text-[11px] dark:border-white/12 dark:bg-[#1A1917]">
          <button
            type="button"
            onClick={() => onComputeModeChange("local")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium transition ${
              computeMode === "local"
                ? "bg-[#141413] text-white dark:bg-[#F4F3EE] dark:text-[#141413]"
                : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94]"
            }`}
          >
            <Cpu className="h-3 w-3" />
            Local GPU (Direct)
          </button>
          <button
            type="button"
            onClick={() => onComputeModeChange("worker")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium transition ${
              computeMode === "worker"
                ? "bg-[#D97757] text-white"
                : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94]"
            }`}
          >
            <Server className="h-3 w-3" />
            Remote Worker Queue ({onlineWorkersCount} online)
          </button>
        </div>

        <label className="inline-flex items-center gap-1.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
          <Cloud className="h-3 w-3" />
          Local VRAM:
          <input
            type="number"
            min={4}
            max={192}
            value={localVramGib}
            onChange={(e) => onLocalVramGibChange(Math.max(4, Number(e.target.value) || 24))}
            className="w-14 rounded-lg border border-black/10 bg-white px-2 py-0.5 font-mono text-[11px] text-[#141413] dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
          />
          GiB
        </label>
      </div>

      {needsWorkerOrCli && computeMode === "local" && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/[0.06] px-2.5 py-1.5 text-[11px] text-emerald-900 dark:text-emerald-200">
          <span>
            <strong>{methodLabel}</strong> is now supported natively on <strong>Local GPU</strong>{" "}
            via Tensa&apos;s unified executor (or offload to the Worker Queue if VRAM is tight).
          </span>
          <button
            type="button"
            onClick={() => onComputeModeChange("worker")}
            className="rounded-md border border-emerald-600/35 bg-white px-2 py-0.5 text-[10px] font-semibold text-emerald-700 hover:bg-emerald-500/10 dark:bg-[#1A1917] dark:text-emerald-300"
          >
            Offload to Worker
          </button>
        </div>
      )}
    </div>
  );
}
