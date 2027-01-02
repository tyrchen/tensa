import type { Dispatch, SetStateAction } from "react";
import {
  Play,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import type {
  SmartPlanResponse,
  SubmodulePolicy,
  TrainPrecisionMode,
  TrainPresetInfo,
} from "../../trainApi";
import { PreflightProbeCard } from "./PreflightProbeCard";
import {
  SmartPlanBanner,
  type ComputeMode,
  type DeploymentGoal,
} from "./SmartPlanBanner";
import {
  HelpTip,
  SUBMODULE_POLICY_OPTIONS,
} from "./wizardShared";

export interface WizardModelStepProps {
  presets: TrainPresetInfo[];
  useCustomModel: boolean;
  setUseCustomModel: Dispatch<SetStateAction<boolean>>;
  model: string;
  setModel: Dispatch<SetStateAction<string>>;
  outDir: string;
  setOutDir: Dispatch<SetStateAction<string>>;
  deployment: DeploymentGoal;
  setDeployment: Dispatch<SetStateAction<DeploymentGoal>>;
  useDistill: boolean;
  setUseDistill: Dispatch<SetStateAction<boolean>>;
  teacherModel: string;
  setTeacherModel: Dispatch<SetStateAction<string>>;
  teacherCache: string;
  setTeacherCache: Dispatch<SetStateAction<string>>;
  localVramGib: number;
  setLocalVramGib: Dispatch<SetStateAction<number>>;
  computeMode: ComputeMode;
  setComputeMode: Dispatch<SetStateAction<ComputeMode>>;
  smartPlan: SmartPlanResponse | null;
  setSmartPlan: Dispatch<SetStateAction<SmartPlanResponse | null>>;
  showOverrides: boolean;
  setShowOverrides: Dispatch<SetStateAction<boolean>>;
  quantOverride: "" | "q4" | "dynamic_q4" | "q8" | "bf16";
  setQuantOverride: Dispatch<SetStateAction<"" | "q4" | "dynamic_q4" | "q8" | "bf16">>;
  trainPrecision: TrainPrecisionMode;
  setTrainPrecision: Dispatch<SetStateAction<TrainPrecisionMode>>;
  epochsOverride: string;
  setEpochsOverride: Dispatch<SetStateAction<string>>;
  rankOverride: string;
  setRankOverride: Dispatch<SetStateAction<string>>;
  lrOverride: string;
  setLrOverride: Dispatch<SetStateAction<string>>;
  targetsOverride: "all" | "attn" | "mlp";
  setTargetsOverride: Dispatch<SetStateAction<"all" | "attn" | "mlp">>;
  neftuneAlpha: number;
  setNeftuneAlpha: Dispatch<SetStateAction<number>>;
  initAdapterPath: string;
  setInitAdapterPath: Dispatch<SetStateAction<string>>;
  wizardTrack: "auto" | "asr" | "reranker";
  setWizardTrack: Dispatch<SetStateAction<"auto" | "asr" | "reranker">>;
  asrArch: "auto" | "aut-asr" | "cohere";
  setAsrArch: Dispatch<SetStateAction<"auto" | "aut-asr" | "cohere">>;
  asrEncoderPolicy: SubmodulePolicy;
  setAsrEncoderPolicy: Dispatch<SetStateAction<SubmodulePolicy>>;
  asrProjectorPolicy: SubmodulePolicy;
  setAsrProjectorPolicy: Dispatch<SetStateAction<SubmodulePolicy>>;
  asrLlmPolicy: SubmodulePolicy;
  setAsrLlmPolicy: Dispatch<SetStateAction<SubmodulePolicy>>;
  asrKlCoef: number;
  setAsrKlCoef: Dispatch<SetStateAction<number>>;
  rerankerNumLayers: string;
  setRerankerNumLayers: Dispatch<SetStateAction<string>>;
  rerankerQatBits: "" | "4" | "8";
  setRerankerQatBits: Dispatch<SetStateAction<"" | "4" | "8">>;
  rerankerTeacherKl: number;
  setRerankerTeacherKl: Dispatch<SetStateAction<number>>;
  rerankerBaseWeight: number;
  setRerankerBaseWeight: Dispatch<SetStateAction<number>>;
  rerankerMaxSeqLen: number;
  setRerankerMaxSeqLen: Dispatch<SetStateAction<number>>;
  dataMode: "inline" | "hf" | "path" | "synth" | "traces";
  inlineFormat: "jsonl" | "csv" | "tsv" | "md" | "txt";
  inlineData: string;
  dataPathInput: string;
  advisorDatasetKind: "sft" | "dpo" | "grpo" | "asr" | "reranker" | "text_corpus";
  estimatedModelParams: number;
  estimatedRowCount: number;
  onlineWorkersCount: number;
  submitting: boolean;
  handleApplySmartPlan: (plan: SmartPlanResponse) => void;
  handleStart: () => Promise<void>;
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}

export function WizardModelStep(p: WizardModelStepProps) {
  const {
    presets, useCustomModel, setUseCustomModel, model, setModel, outDir, setOutDir,
    deployment, setDeployment, useDistill, setUseDistill, teacherModel, setTeacherModel,
    teacherCache, setTeacherCache, localVramGib, setLocalVramGib, computeMode, setComputeMode,
    smartPlan, setSmartPlan, showOverrides, setShowOverrides, quantOverride, setQuantOverride,
    trainPrecision, setTrainPrecision,
    epochsOverride, setEpochsOverride, rankOverride, setRankOverride, lrOverride, setLrOverride,
    targetsOverride, setTargetsOverride, neftuneAlpha, setNeftuneAlpha,
    initAdapterPath, setInitAdapterPath, wizardTrack, setWizardTrack, asrArch, setAsrArch,
    asrEncoderPolicy, setAsrEncoderPolicy, asrProjectorPolicy, setAsrProjectorPolicy,
    asrLlmPolicy, setAsrLlmPolicy, asrKlCoef, setAsrKlCoef, rerankerNumLayers,
    setRerankerNumLayers, rerankerQatBits, setRerankerQatBits, rerankerTeacherKl,
    setRerankerTeacherKl, rerankerBaseWeight, setRerankerBaseWeight, rerankerMaxSeqLen,
    setRerankerMaxSeqLen, dataMode, inlineFormat, inlineData, dataPathInput, advisorDatasetKind,
    estimatedModelParams, estimatedRowCount, onlineWorkersCount, submitting,
    handleApplySmartPlan, handleStart, onNotice, onError,
  } = p;
  void smartPlan;
  return (
    <>
          {/* Step 2: Base Model Cards */}
          <div className="space-y-2.5 border-t border-black/8 pt-3 dark:border-white/10">
            <div className="flex items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                <Sparkles className="h-4 w-4 text-[#D97757]" />
                Step 2 · Base Model &amp; Output
              </h2>
              <button
                type="button"
                onClick={() => setUseCustomModel((v) => !v)}
                className="text-[11px] font-medium text-[#D97757] hover:underline"
              >
                {useCustomModel ? "Choose from Presets" : "Use Custom Local Path / HF Repo"}
              </button>
            </div>

            {!useCustomModel && presets.length > 0 ? (
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {presets.map((p) => {
                  const selected = model === p.id || (p.cachedPath && model === p.cachedPath);
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setModel(p.id)}
                      className={`flex flex-col gap-1 rounded-xl border p-2.5 text-left transition ${
                        selected
                          ? "border-[#D97757] bg-[#FFF8F5] ring-1 ring-[#D97757]/40 dark:bg-[#241B17]"
                          : "border-black/10 bg-[#FAF9F5] hover:border-black/25 dark:border-white/10 dark:bg-[#141413]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                          {p.label}
                        </span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                            p.cached
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                              : p.recommended
                                ? "bg-[#D97757]/15 text-[#D97757]"
                                : "bg-black/5 text-[#6B6A64] dark:bg-white/10 dark:text-[#9E9C94]"
                          }`}
                        >
                          {p.cached ? "Cached locally" : `~${p.approxDownloadGib} GB`}
                        </span>
                      </div>
                      <p className="line-clamp-2 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        {p.summary}
                      </p>
                      <span className="font-mono text-[10px] text-[#8A8880]">
                        {p.params} · ~{p.approxVramQ4Gib} GiB GPU memory (Q4)
                      </span>
                    </button>
                  );
                })}
              </div>
            ) : (
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                  Base Model Preset, Local Directory, or HF Repo
                </span>
                <input
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="qwen3-1.7b or /path/to/checkpoint"
                  className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                />
              </label>
            )}

            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
              {(
                [
                  {
                    id: "auto" as const,
                    label: "Auto / Causal LM",
                    hint: "SFT · QAT · Distill · DPO · GRPO",
                  },
                  {
                    id: "asr" as const,
                    label: "Speech ASR (AuT / Cohere)",
                    hint: "Encoder / Projector / LLM policies",
                  },
                  {
                    id: "reranker" as const,
                    label: "Listwise Reranker",
                    hint: "Bidirectional cross-encoder + QAT",
                  },
                ] as const
              ).map((t) => {
                const active = wizardTrack === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => {
                      setWizardTrack(t.id);
                      if (t.id === "asr") {
                        setComputeMode("worker");
                        setUseCustomModel(true);
                        if (!model.toLowerCase().includes("asr")) {
                          setModel("Qwen/Qwen3-ASR-0.6B");
                        }
                      } else if (t.id === "reranker") {
                        setComputeMode("worker");
                      }
                    }}
                    className={`rounded-xl border px-2.5 py-2 text-left transition ${
                      active
                        ? "border-[#D97757] bg-[#FFF8F5] ring-1 ring-[#D97757]/35 dark:bg-[#241B17]"
                        : "border-black/10 bg-[#FAF9F5] hover:border-black/25 dark:border-white/10 dark:bg-[#141413]"
                    }`}
                  >
                    <div className="text-[11px] font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      {t.label}
                    </div>
                    <div className="text-[10px] text-[#7D7B74]">{t.hint}</div>
                  </button>
                );
              })}
            </div>

            {wizardTrack === "asr" && (
              <div className="grid grid-cols-2 gap-2 rounded-xl border border-[#D97757]/25 bg-[#FFF9F6] p-2.5 text-xs sm:grid-cols-3 dark:bg-[#231B17]">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    ASR Architecture
                  </span>
                  <select
                    value={asrArch}
                    onChange={(e) => setAsrArch(e.target.value as "auto" | "aut-asr" | "cohere")}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#141413]"
                  >
                    <option value="auto">Auto (config.json)</option>
                    <option value="aut-asr">AuT / Qwen3-ASR</option>
                    <option value="cohere">Cohere Transcribe</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Encoder Policy
                  </span>
                  <select
                    value={asrEncoderPolicy}
                    onChange={(e) => setAsrEncoderPolicy(e.target.value as SubmodulePolicy)}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#141413]"
                  >
                    {SUBMODULE_POLICY_OPTIONS.map((p) => (
                      <option key={p} value={p}>
                        {p}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Projector Policy
                  </span>
                  <select
                    value={asrProjectorPolicy}
                    onChange={(e) => setAsrProjectorPolicy(e.target.value as SubmodulePolicy)}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#141413]"
                  >
                    {SUBMODULE_POLICY_OPTIONS.map((p) => (
                      <option key={p} value={p}>
                        {p}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    LLM Policy
                  </span>
                  <select
                    value={asrLlmPolicy}
                    onChange={(e) => setAsrLlmPolicy(e.target.value as SubmodulePolicy)}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#141413]"
                  >
                    {SUBMODULE_POLICY_OPTIONS.map((p) => (
                      <option key={p} value={p}>
                        {p}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    KL Anchor Coef
                  </span>
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={5}
                    value={asrKlCoef}
                    onChange={(e) => setAsrKlCoef(Math.max(0, Number(e.target.value) || 0))}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
              </div>
            )}

            {wizardTrack === "reranker" && (
              <div className="grid grid-cols-2 gap-2 rounded-xl border border-[#D97757]/25 bg-[#FFF9F6] p-2.5 text-xs sm:grid-cols-3 dark:bg-[#231B17]">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Encoder Layers
                  </span>
                  <input
                    value={rerankerNumLayers}
                    onChange={(e) => setRerankerNumLayers(e.target.value)}
                    placeholder="6 (blank = all)"
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Group-STE QAT
                  </span>
                  <select
                    value={rerankerQatBits}
                    onChange={(e) => setRerankerQatBits(e.target.value as "" | "4" | "8")}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#141413]"
                  >
                    <option value="">Off (BF16)</option>
                    <option value="4">4-bit (MLX Affine)</option>
                    <option value="8">8-bit (MLX Affine)</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Teacher KL Weight
                  </span>
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={5}
                    value={rerankerTeacherKl}
                    onChange={(e) =>
                      setRerankerTeacherKl(Math.max(0, Number(e.target.value) || 0))
                    }
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Base Score Weight
                  </span>
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={5}
                    value={rerankerBaseWeight}
                    onChange={(e) =>
                      setRerankerBaseWeight(Math.max(0, Number(e.target.value) || 0))
                    }
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                    Max Seq Len
                  </span>
                  <input
                    type="number"
                    min={32}
                    max={4096}
                    value={rerankerMaxSeqLen}
                    onChange={(e) =>
                      setRerankerMaxSeqLen(Math.max(32, Number(e.target.value) || 256))
                    }
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
              </div>
            )}

            <label className="flex flex-col gap-1 text-xs">
              <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                Save Trained Artifact To
              </span>
              <input
                value={outDir}
                onChange={(e) => setOutDir(e.target.value)}
                placeholder="./peft_quick_out"
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </label>

            {/* First-Class Training Precision Selector (BF16 / FP8 Delayed-Scaling / Q4 QLoRA) */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                  Training Precision
                </span>
                <span className="font-mono text-[10px] text-[#7D7B74]">
                  {trainPrecision === "fp8"
                    ? "E4M3 fwd · E5M2 bwd · first/last BF16 guard"
                    : trainPrecision === "bf16"
                      ? "Full BF16 base + LoRA"
                      : "4-bit zero-materialization QLoRA"}
                </span>
              </div>
              <div
                role="radiogroup"
                aria-label="Training Precision"
                className="grid grid-cols-1 gap-1.5 sm:grid-cols-3"
              >
                {(
                  [
                    {
                      id: "bf16" as const,
                      label: "BF16 LoRA",
                      hint: "Exact BF16 base weights",
                    },
                    {
                      id: "fp8" as const,
                      label: "FP8 Delayed-Scaling",
                      hint: "SM89+ Tensor Core / Emulated parity",
                    },
                    {
                      id: "q4" as const,
                      label: "Q4 QLoRA",
                      hint: "Lowest single-GPU VRAM",
                    },
                  ] as const
                ).map((opt) => {
                  const active = trainPrecision === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => {
                        setTrainPrecision(opt.id);
                        setQuantOverride(opt.id === "q4" ? "q4" : "bf16");
                      }}
                      className={`rounded-xl border px-2.5 py-2 text-left transition ${
                        active
                          ? "border-[#D97757] bg-[#FFF8F5] ring-1 ring-[#D97757]/40 dark:bg-[#241B17]"
                          : "border-black/10 bg-[#FAF9F5] hover:border-black/25 dark:border-white/10 dark:bg-[#141413]"
                      }`}
                    >
                      <div className="text-[11px] font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        {opt.label}
                      </div>
                      <div className="text-[10px] text-[#7D7B74]">{opt.hint}</div>
                    </button>
                  );
                })}
              </div>
            </div>

            <SmartPlanBanner
              datasetKind={advisorDatasetKind}
              numExamples={estimatedRowCount}
              modelParams={estimatedModelParams}
              deployment={deployment}
              onDeploymentChange={setDeployment}
              useDistill={useDistill}
              onUseDistillChange={setUseDistill}
              teacherModel={teacherModel}
              onTeacherModelChange={setTeacherModel}
              teacherCache={teacherCache}
              onTeacherCacheChange={setTeacherCache}
              localVramGib={localVramGib}
              onLocalVramGibChange={setLocalVramGib}
              computeMode={computeMode}
              onComputeModeChange={setComputeMode}
              onlineWorkersCount={onlineWorkersCount}
              onPlanChange={setSmartPlan}
              onApplyRecommendation={handleApplySmartPlan}
            />

            {computeMode === "local" && wizardTrack === "auto" && (
              <PreflightProbeCard
                model={model}
                dataMode={dataMode}
                dataPath={dataPathInput}
                inlineData={inlineData}
                inlineFormat={inlineFormat}
                quant={quantOverride || smartPlan?.recommendation.quant || "q4"}
                rank={
                  rankOverride.trim()
                    ? Number(rankOverride)
                    : (smartPlan?.recommendation.rank ?? 16)
                }
                onApplyRecommendedLr={(lr) => {
                  setLrOverride(lr.toExponential(2));
                  setShowOverrides(true);
                  onNotice(`Applied probed learning rate ${lr.toExponential(2)} to tuning overrides.`);
                }}
                onNotice={(msg) => onNotice(msg)}
                onError={(msg) => onError(msg)}
              />
            )}

            <button
              type="button"
              onClick={() => setShowOverrides((v) => !v)}
              className="inline-flex w-fit items-center gap-1.5 text-xs text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {showOverrides
                ? "Hide optional tuning controls"
                : "Optional tuning controls (auto-configured by default)"}
            </button>

            {showOverrides && (
              <div className="grid grid-cols-2 gap-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 sm:grid-cols-3 dark:border-white/10 dark:bg-[#141413]">
                <label className="flex flex-col gap-1 text-[11px]">
                  <span className="inline-flex items-center text-[#6B6A64]">
                    Memory Mode
                    <HelpTip
                      title="Base Quantization (Q4 / Q8 / BF16)"
                      body="Compresses the frozen base model to save GPU memory. Q4 uses ~4× less VRAM with nearly identical fine-tuning quality — best default for single GPUs."
                    />
                  </span>
                  <select
                    value={quantOverride}
                    onChange={(e) =>
                      setQuantOverride(
                        e.target.value as "" | "q4" | "dynamic_q4" | "q8" | "bf16",
                      )
                    }
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  >
                    <option value="">Auto (Recommended)</option>
                    <option value="dynamic_q4">Dynamic Q4 · Protect Sensitive Layers</option>
                    <option value="q4">Q4 · Lowest VRAM</option>
                    <option value="q8">Q8 · Balanced</option>
                    <option value="bf16">BF16 · Full Precision</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1 text-[11px]">
                  <span className="inline-flex items-center text-[#6B6A64]">
                    Adapter Size (r)
                    <HelpTip
                      title="LoRA Rank r"
                      body="How many trainable parameters the adapter has. Use 8 for simple tone/JSON formatting, 16 for general tasks, 32 for complex domain knowledge."
                    />
                  </span>
                  <input
                    value={rankOverride}
                    onChange={(e) => setRankOverride(e.target.value)}
                    placeholder="Auto (8–32)"
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  />
                </label>
                <label className="flex flex-col gap-1 text-[11px]">
                  <span className="inline-flex items-center text-[#6B6A64]">
                    Passes (Epochs)
                    <HelpTip
                      title="Training Epochs"
                      body="How many full passes the model reads your dataset. Too many causes memorization; Tensa automatically stops early if validation stops improving."
                    />
                  </span>
                  <input
                    value={epochsOverride}
                    onChange={(e) => setEpochsOverride(e.target.value)}
                    placeholder="Auto (2–5)"
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  />
                </label>
                <label className="flex flex-col gap-1 text-[11px]">
                  <span className="inline-flex items-center text-[#6B6A64]">
                    Adapted Layers
                    <HelpTip
                      title="LoRA Target Modules"
                      body="All (7 projections) gives maximum quality. Attention-only uses fewer trainable params for fast style tuning; MLP-only targets factual/domain capacity."
                    />
                  </span>
                  <select
                    value={targetsOverride}
                    onChange={(e) =>
                      setTargetsOverride(e.target.value as "all" | "attn" | "mlp")
                    }
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  >
                    <option value="all">All Layers (Best Quality)</option>
                    <option value="attn">Attention Only (Faster)</option>
                    <option value="mlp">MLP Only (Domain Facts)</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1 text-[11px]">
                  <span className="inline-flex items-center text-[#6B6A64]">
                    NEFTune Noise
                    <HelpTip
                      title="NEFTune Embedding Regularization"
                      body="Adds tiny uniform noise to token embeddings during training (alpha=5 is standard). Helps small datasets generalize without memorizing exact phrasings, at zero extra VRAM."
                    />
                  </span>
                  <select
                    value={String(neftuneAlpha)}
                    onChange={(e) => setNeftuneAlpha(Number(e.target.value))}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  >
                    <option value="0">Off (0.0)</option>
                    <option value="5">Standard (5.0 · Small Data)</option>
                    <option value="10">Strong (10.0)</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1 text-[11px]">
                  <span className="inline-flex items-center text-[#6B6A64]">
                    Learning Rate
                  </span>
                  <input
                    value={lrOverride}
                    onChange={(e) => setLrOverride(e.target.value)}
                    placeholder="Auto (e.g. 2e-4)"
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  />
                </label>
                <label className="flex flex-col gap-1 text-[11px]">
                  <span className="inline-flex items-center text-[#6B6A64]">
                    Continue From Adapter
                    <HelpTip
                      title="Multi-Stage Training (--init-adapter)"
                      body="Optional path to an existing PEFT adapter directory to warm-start from (e.g. run DPO or GRPO on top of an SFT adapter without merging base weights first)."
                    />
                  </span>
                  <input
                    value={initAdapterPath}
                    onChange={(e) => setInitAdapterPath(e.target.value)}
                    placeholder="./prev_peft_adapter"
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  />
                </label>
              </div>
            )}

            <button
              type="button"
              disabled={
                submitting ||
                !model.trim() ||
                !outDir.trim() ||
                dataMode === "traces" ||
                dataMode === "synth" ||
                (dataMode === "inline" ? !inlineData.trim() : !dataPathInput.trim())
              }
              onClick={() => void handleStart()}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-[#C96848] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {dataMode === "traces"
                ? "Import & Click 'Use Clean Dataset' Above First"
                : dataMode === "synth"
                  ? "Click 'Generate Dataset' Above First"
                  : submitting
                    ? computeMode === "worker"
                      ? "Dispatching to Worker Queue..."
                      : "Launching Single-GPU Job..."
                    : computeMode === "worker"
                      ? "Dispatch to Single-GPU Worker Queue"
                      : "Start Auto Fine-Tuning"}
            </button>
          </div>

    </>
  );
}
