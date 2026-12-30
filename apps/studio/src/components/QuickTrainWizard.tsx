import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  Check,
  CheckCircle2,
  CloudUpload,
  Copy,
  Database,
  ExternalLink,
  HelpCircle,
  Loader2,
  MessageSquare,
  Pause,
  Play,
  Rocket,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import {
  buildTrainRecipeV2,
  cancelOrDeleteTrainJob,
  chatWithMountedAdapter,
  cleanTrainDataset,
  compareTrainJob,
  enqueueWorkerTask,
  fetchTrainJobs,
  fetchTrainPresets,
  fetchTrainRunDetails,
  mergeTrainAdapter,
  mountTrainJobAdapter,
  pauseTrainJob,
  previewTrainDataset,
  pushTrainArtifact,
  resumeTrainJob,
  startTrainJob,
  subscribeTrainJobEvents,
  synthTrainDataset,
  unmountLiveAdapter,
  type BeforeAfterSample,
  type CompareJobResponse,
  type DatasetPreviewResponse,
  type MergeAdapterResponse,
  type MountedChatTurn,
  type PushHubReport,
  type SmartPlanResponse,
  type SubmodulePolicy,
  type TrainJobInfo,
  type TrainPresetInfo,
  type WorkerTaskRecord,
} from "../trainApi";
import { ArtifactVerificationBadge } from "./train/ArtifactVerificationBadge";
import { DatasetTableInspector } from "./train/DatasetTableInspector";
import { PreflightProbeCard } from "./train/PreflightProbeCard";
import type { PromotedTrainDataset } from "../pages/DecidePage";
import {
  estimateModelParams,
  SmartPlanBanner,
  type ComputeMode,
  type DeploymentGoal,
} from "./train/SmartPlanBanner";
import { TaskEvalGateCard } from "./train/TaskEvalGateCard";
import { TraceImportPanel } from "./train/TraceImportPanel";

const SAMPLE_CSV = `question,answer
"Classify: My invoice #4021 was double charged.","{""category"":""billing"",""priority"":""high""}"
"Classify: How do I reset my API token?","{""category"":""account"",""priority"":""normal""}"
"Classify: Package arrived damaged in transit.","{""category"":""shipping"",""priority"":""high""}"
"Classify: Can I upgrade from Pro to Team?","{""category"":""billing"",""priority"":""normal""}"
"Classify: Login returns 500 on Safari.","{""category"":""bug"",""priority"":""high""}"
"Classify: Where can I download my VAT receipt?","{""category"":""billing"",""priority"":""low""}"
"Classify: Feature request: dark mode export.","{""category"":""feature"",""priority"":""low""}"
"Classify: Webhook delivery timed out twice.","{""category"":""bug"",""priority"":""high""}"
"Classify: Need to update my credit card expiration.","{""category"":""billing"",""priority"":""normal""}"
"Classify: Exported CSV has broken UTF-8 headers.","{""category"":""bug"",""priority"":""high""}"
`;

const SAMPLE_DPO_JSONL = [
  {
    prompt: "Summarize in one crisp sentence: How does LoRA reduce fine-tuning GPU memory?",
    chosen:
      "LoRA freezes the base model weights and trains tiny low-rank adapter matrices, cutting memory by 4x or more.",
    rejected:
      "Well, that is a very interesting question! There are many things to consider when talking about LoRA and deep learning models in general, so let me begin with a long history of neural networks...",
  },
  {
    prompt: "Summarize in one crisp sentence: Why use Q4 quantization for single-GPU training?",
    chosen:
      "Q4 compresses frozen base weights to 4 bits per parameter so larger models fit comfortably on one GPU.",
    rejected:
      "Sure! Here is a comprehensive 10-point essay exploring every aspect of numerical representations...",
  },
  {
    prompt: "Summarize in one crisp sentence: What is early stopping?",
    chosen:
      "Early stopping halts training once held-out validation error stops improving and restores the best weights.",
    rejected:
      "Early stopping is a concept you might encounter in machine learning courses and textbooks...",
  },
  {
    prompt: "Summarize in one crisp sentence: Why split out a validation set?",
    chosen:
      "A held-out validation split measures real generalization on unseen data instead of memorization.",
    rejected:
      "Let me walk you through the philosophical foundations of statistics before answering...",
  },
  {
    prompt: "Summarize in one crisp sentence: What does DPO optimize?",
    chosen:
      "DPO directly increases the likelihood of preferred answers over rejected ones without training a separate reward model.",
    rejected:
      "Preference optimization is a broad field with many papers, let us list twenty of them...",
  },
  {
    prompt: "Summarize in one crisp sentence: What is NEFTune?",
    chosen:
      "NEFTune adds tiny uniform noise to token embeddings during training to reduce overfitting on small datasets.",
    rejected:
      "Great question! Noise in neural networks has been studied since the 1980s...",
  },
  {
    prompt: "Summarize in one crisp sentence: What does mmap token caching do?",
    chosen:
      "Memory-mapped token caches stream pre-tokenized IDs directly from disk so sweeps start instantly with near-zero RAM.",
    rejected:
      "Operating systems have virtual memory subsystems that date back decades...",
  },
  {
    prompt: "Summarize in one crisp sentence: Why run a train/eval leakage check?",
    chosen:
      "Leakage checks catch prompts duplicated across train and eval sets so validation scores stay trustworthy.",
    rejected:
      "Data hygiene is super important for all organizations, here are some general tips...",
  },
  {
    prompt: "Summarize in one crisp sentence: When should you merge a LoRA adapter?",
    chosen:
      "Merge LoRA weights into the base checkpoint when you want a standalone model with zero adapter runtime overhead.",
    rejected:
      "There are pros and cons to every deployment topology, let us write a long comparison...",
  },
  {
    prompt: "Summarize in one crisp sentence: What is GRPO?",
    chosen:
      "GRPO scores multiple candidate rollouts with an automatic verifier and reinforces higher-scoring answers.",
    rejected:
      "Reinforcement learning has a fascinating history starting from dynamic programming...",
  },
]
  .map((row) => JSON.stringify(row))
  .join("\n");

const SAMPLE_GRPO_JSONL = [
  { prompt: "Compute 12 + 7. Reply with only the integer.", answer: "19" },
  { prompt: "Compute 9 * 6. Reply with only the integer.", answer: "54" },
  { prompt: "Compute 45 - 18. Reply with only the integer.", answer: "27" },
  { prompt: "Compute 84 / 7. Reply with only the integer.", answer: "12" },
  { prompt: "Compute 15 + 28. Reply with only the integer.", answer: "43" },
  { prompt: "Compute 8 * 9. Reply with only the integer.", answer: "72" },
  { prompt: "Compute 100 - 37. Reply with only the integer.", answer: "63" },
  { prompt: "Compute 64 / 8. Reply with only the integer.", answer: "8" },
  { prompt: "Compute 23 + 19. Reply with only the integer.", answer: "42" },
  { prompt: "Compute 11 * 7. Reply with only the integer.", answer: "77" },
]
  .map((row) => JSON.stringify(row))
  .join("\n");

const SAMPLE_ASR_JSONL = [
  { audio: "./clips/sample_01.wav", text: "Enable hardware accelerated quantization." },
  { audio: "./clips/sample_02.wav", text: "Deploy the fine-tuned adapter to local inference." },
  { audio: "./clips/sample_03.wav", text: "Check latency metrics across validation splits." },
]
  .map((row) => JSON.stringify(row))
  .join("\n");

const SAMPLE_RERANKER_JSONL = [
  {
    context: "Systems documentation",
    query: "How to reduce fine-tuning GPU memory?",
    candidates: [
      "Use Q4 base quantization with LoRA adapters.",
      "Increase batch size to 512 in FP32.",
      "Disable gradient checkpointing everywhere.",
    ],
    gold_idx: 0,
    base_scores: [0.4, 0.2, -0.1],
    teacher_scores: [3.2, 0.1, -1.4],
  },
  {
    context: "API troubleshooting",
    query: "Why did validation error increase?",
    candidates: [
      "The learning rate was zero.",
      "The model overfit the training split; enable early stopping.",
      "The tokenizer file was read-only.",
    ],
    gold_idx: 1,
    base_scores: [0.1, 0.3, 0.0],
    teacher_scores: [-0.8, 2.9, -1.1],
  },
]
  .map((row) => JSON.stringify(row))
  .join("\n");

const SUBMODULE_POLICY_OPTIONS: SubmodulePolicy[] = ["freeze", "lora", "dora", "qat", "full"];

const HF_EXAMPLE_DATASETS = [
  { id: "hf:tatsu-lab/alpaca", label: "Alpaca (52k instructions)" },
  { id: "hf:databricks/databricks-dolly-15k", label: "Dolly 15k (Q&A)" },
];

interface LossPoint {
  step: number;
  trainNll?: number;
  valNll?: number;
}

function HelpTip({ title, body }: { title: string; body: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span className="relative inline-flex items-center">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        onBlur={() => setOpen(false)}
        aria-label={`Explain ${title}`}
        className="ml-1 inline-flex text-[#8A8880] transition hover:text-[#D97757]"
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </button>
      {open && (
        <span className="absolute bottom-full left-0 z-30 mb-1.5 w-64 rounded-xl border border-black/12 bg-[#141413] p-2.5 text-left text-[11px] leading-relaxed font-normal text-[#F4F3EE] shadow-xl dark:border-white/15 dark:bg-[#262522]">
          <span className="mb-0.5 block font-semibold text-[#F6B99E]">{title}</span>
          {body}
        </span>
      )}
    </span>
  );
}

function formatDuration(secs?: number): string {
  if (secs === undefined || !Number.isFinite(secs) || secs < 0) return "—";
  if (secs < 60) return `${Math.round(secs)}s`;
  const m = Math.floor(secs / 60);
  const s = Math.round(secs % 60);
  return `${m}m ${s}s`;
}

function DualLossSvg({ points }: { points: LossPoint[] }) {
  const trainPts = points.filter((p) => p.trainNll !== undefined);
  const valPts = points.filter((p) => p.valNll !== undefined);
  if (trainPts.length === 0 && valPts.length === 0) {
    return (
      <div className="flex h-44 w-full flex-col items-center justify-center gap-1 rounded-xl border border-dashed border-black/10 px-4 text-center text-xs text-[#7D7B74] dark:border-white/10">
        <span>Learning curve will stream here as soon as training starts.</span>
        <span className="text-[11px] opacity-80">
          Lower error = better predictions. Tensa automatically tracks held-out accuracy to prevent
          memorization.
        </span>
      </div>
    );
  }
  const allVals = [
    ...trainPts.map((p) => p.trainNll as number),
    ...valPts.map((p) => p.valNll as number),
  ];
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const spanV = Math.max(maxV - minV, 1e-4);
  const maxStep = Math.max(...points.map((p) => p.step), 1);

  const w = 520;
  const h = 160;
  const padX = 14;
  const padY = 14;
  const toX = (s: number) => padX + (s / maxStep) * (w - padX * 2);
  const toY = (v: number) => h - padY - ((v - minV) / spanV) * (h - padY * 2);

  const trainPath = trainPts
    .map(
      (p, i) =>
        `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p.trainNll as number).toFixed(1)}`,
    )
    .join(" ");
  const valPath = valPts
    .map(
      (p, i) =>
        `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p.valNll as number).toFixed(1)}`,
    )
    .join(" ");

  return (
    <div className="w-full rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#D97757]" />
            Training Error (NLL)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#10B981]" />
            Validation Error (unseen 10%)
          </span>
        </div>
        <span className="font-mono">
          lower is better · range {minV.toFixed(2)} – {maxV.toFixed(2)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-40 w-full">
        {trainPath && (
          <path d={trainPath} fill="none" stroke="#D97757" strokeWidth="2.2" strokeLinecap="round" />
        )}
        {valPath && (
          <path
            d={valPath}
            fill="none"
            stroke="#10B981"
            strokeWidth="2.2"
            strokeDasharray="5 3"
            strokeLinecap="round"
          />
        )}
        {valPts.map((p) => (
          <circle
            key={`v-${p.step}`}
            cx={toX(p.step)}
            cy={toY(p.valNll as number)}
            r="3.2"
            fill="#10B981"
          />
        ))}
      </svg>
    </div>
  );
}

function buildPlainDiagnosis(job: TrainJobInfo): {
  tone: "good" | "warn" | "info";
  headline: string;
  detail: string;
} | null {
  if (job.status !== "completed" || !job.report) return null;
  const r = job.report;
  const initVal = r.initialValNll;
  const bestVal = r.bestValNll;

  if (initVal !== undefined && bestVal !== undefined && initVal > 0) {
    const dropPct = ((initVal - bestVal) / initVal) * 100;
    if (dropPct >= 15) {
      return {
        tone: "good",
        headline: `Unseen validation error dropped ${dropPct.toFixed(0)}% (${initVal.toFixed(2)} → ${bestVal.toFixed(2)})`,
        detail: r.earlyStopped
          ? "Tensa stopped early and automatically restored the best checkpoint before overfitting could start. Ready to test below."
          : "The fine-tuned model generalizes well on held-out examples and is ready to test or deploy.",
      };
    }
    if (dropPct > 0) {
      return {
        tone: "warn",
        headline: `Modest validation improvement (${dropPct.toFixed(0)}%: ${initVal.toFixed(2)} → ${bestVal.toFixed(2)})`,
        detail:
          "Try testing below — if outputs still miss your target style, add 20–50 more diverse examples or raise Epochs by 1–2.",
      };
    }
    return {
      tone: "warn",
      headline: "Validation error did not decrease significantly",
      detail:
        "Your dataset may be very small or noisy. Check that prompt/answer pairs are consistent and add more examples.",
    };
  }

  const trainDrop =
    r.initialTrainNll > 0
      ? ((r.initialTrainNll - r.finalTrainNll) / r.initialTrainNll) * 100
      : 0;
  return {
    tone: "info",
    headline: `Training error dropped ${Math.max(0, trainDrop).toFixed(0)}% (${r.initialTrainNll.toFixed(2)} → ${r.finalTrainNll.toFixed(2)})`,
    detail:
      "Dataset had fewer than 5 examples so no held-out validation split was reserved. Add 10+ examples for automatic overfitting protection.",
  };
}

export function QuickTrainWizard({
  onNotice,
  onError,
  onOpenChat,
  onOpenWorkers,
  onModelActivity,
  onlineWorkersCount = 0,
  externalDataset = null,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
  onOpenChat?: (modelId?: string) => void;
  onOpenWorkers?: () => void;
  onModelActivity?: () => void;
  onlineWorkersCount?: number;
  externalDataset?: PromotedTrainDataset | null;
}) {
  // Step 1: Data source
  const [dataMode, setDataMode] = useState<"inline" | "hf" | "path" | "synth" | "traces">("inline");
  const [inlineFormat, setInlineFormat] = useState<"jsonl" | "csv" | "tsv" | "md" | "txt">("csv");
  const [inlineData, setInlineData] = useState(SAMPLE_CSV);
  const [dataPathInput, setDataPathInput] = useState("hf:tatsu-lab/alpaca");
  const [synthIdea, setSynthIdea] = useState(
    "Classify customer support messages into strict JSON {category, priority}",
  );
  const [synthCount, setSynthCount] = useState(20);
  const [synthApiBase, setSynthApiBase] = useState("");
  const [synthApiKey, setSynthApiKey] = useState("");
  const [synthBusy, setSynthBusy] = useState(false);
  const [rewardRule, setRewardRule] = useState("exact");
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [evalLeakagePath, setEvalLeakagePath] = useState("");
  const [cleanBusy, setCleanBusy] = useState(false);
  const [systemPrompt, setSystemPrompt] = useState("");

  // Step 2: Model, deployment goal, compute target & optional overrides
  const [presets, setPresets] = useState<TrainPresetInfo[]>([]);
  const [hfTokenConfigured, setHfTokenConfigured] = useState(false);
  const [useCustomModel, setUseCustomModel] = useState(false);
  const [model, setModel] = useState("qwen3-1.7b");
  const [outDir, setOutDir] = useState("./peft_quick_out");
  const [deployment, setDeployment] = useState<DeploymentGoal>("adapter");
  const [useDistill, setUseDistill] = useState(false);
  const [teacherModel, setTeacherModel] = useState("");
  const [teacherCache, setTeacherCache] = useState("");
  const [localVramGib, setLocalVramGib] = useState(24);
  const [computeMode, setComputeMode] = useState<ComputeMode>("local");
  const [smartPlan, setSmartPlan] = useState<SmartPlanResponse | null>(null);
  const [queuedTask, setQueuedTask] = useState<WorkerTaskRecord | null>(null);
  const [showOverrides, setShowOverrides] = useState(false);
  const [showGlossary, setShowGlossary] = useState(false);
  const [quantOverride, setQuantOverride] = useState<"" | "q4" | "dynamic_q4" | "q8" | "bf16">("");
  const [epochsOverride, setEpochsOverride] = useState("");
  const [rankOverride, setRankOverride] = useState("");
  const [lrOverride, setLrOverride] = useState("");
  const [targetsOverride, setTargetsOverride] = useState<"all" | "attn" | "mlp">("all");
  const [neftuneAlpha, setNeftuneAlpha] = useState<number>(0);
  const [initAdapterPath, setInitAdapterPath] = useState("");
  const [wizardTrack, setWizardTrack] = useState<"auto" | "asr" | "reranker">("auto");
  const [asrArch, setAsrArch] = useState<"auto" | "aut-asr" | "cohere">("auto");
  const [asrEncoderPolicy, setAsrEncoderPolicy] = useState<SubmodulePolicy>("lora");
  const [asrProjectorPolicy, setAsrProjectorPolicy] = useState<SubmodulePolicy>("full");
  const [asrLlmPolicy, setAsrLlmPolicy] = useState<SubmodulePolicy>("lora");
  const [asrKlCoef, setAsrKlCoef] = useState<number>(0.1);
  const [rerankerNumLayers, setRerankerNumLayers] = useState<string>("6");
  const [rerankerQatBits, setRerankerQatBits] = useState<"" | "4" | "8">("");
  const [rerankerTeacherKl, setRerankerTeacherKl] = useState<number>(0.2);
  const [rerankerBaseWeight, setRerankerBaseWeight] = useState<number>(0.0);
  const [rerankerMaxSeqLen, setRerankerMaxSeqLen] = useState<number>(256);

  // Step 3: Live jobs & telemetry
  const [jobs, setJobs] = useState<TrainJobInfo[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [lossPoints, setLossPoints] = useState<LossPoint[]>([]);
  const [liveComparisons, setLiveComparisons] = useState<BeforeAfterSample[]>([]);
  const [submitting, setSubmitting] = useState(false);

  // Step 4: Live side-by-side playground + Mount + Push HF
  const [testPrompt, setTestPrompt] = useState(
    "Classify: My credit card was billed twice for April.",
  );
  const [comparing, setComparing] = useState(false);
  const [liveCompare, setLiveCompare] = useState<CompareJobResponse | null>(null);
  const [mounting, setMounting] = useState(false);
  const [mountedLive, setMountedLive] = useState(false);
  const [mountedName, setMountedName] = useState<string | null>(null);
  const [adapterName, setAdapterName] = useState("quick-ft");
  const [chatHistory, setChatHistory] = useState<
    (MountedChatTurn & { latencyMs?: number; usingAdapter?: boolean })[]
  >([]);
  const [chatInput, setChatInput] = useState("");
  const [chatUseAdapter, setChatUseAdapter] = useState(true);
  const [chatBusy, setChatBusy] = useState(false);
  const [mergeOutDir, setMergeOutDir] = useState("./merged_standalone");
  const [merging, setMerging] = useState(false);
  const [pauseBusy, setPauseBusy] = useState(false);
  const [mergeReport, setMergeReport] = useState<MergeAdapterResponse | null>(null);
  const [hfRepoId, setHfRepoId] = useState("");
  const [hfPrivate, setHfPrivate] = useState(true);
  const [hfTokenInput, setHfTokenInput] = useState("");
  const [pushing, setPushing] = useState(false);
  const [pushReport, setPushReport] = useState<PushHubReport | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Load presets once
  useEffect(() => {
    void (async () => {
      try {
        const res = await fetchTrainPresets();
        setPresets(res.presets);
        setHfTokenConfigured(res.hfTokenConfigured);
        const firstCached = res.presets.find((p) => p.cached);
        const recommended = res.presets.find((p) => p.recommended) ?? res.presets[0];
        if (firstCached) {
          setModel(firstCached.id);
        } else if (recommended) {
          setModel(recommended.id);
        }
      } catch {
        // server might be starting up
      }
    })();
  }, []);

  const refreshJobs = useCallback(async () => {
    const list = await fetchTrainJobs();
    setJobs(list);
    setActiveJobId((prev) =>
      prev && list.some((j) => j.jobId === prev) ? prev : (list[0]?.jobId ?? null),
    );
  }, []);

  useEffect(() => {
    void refreshJobs();
    const id = window.setInterval(() => {
      void refreshJobs();
    }, 3000);
    return () => window.clearInterval(id);
  }, [refreshJobs]);

  const activeJob = jobs.find((j) => j.jobId === activeJobId) ?? jobs[0] ?? null;

  useEffect(() => {
    if (!activeJobId) return;
    let cancelled = false;
    void (async () => {
      try {
        const details = await fetchTrainRunDetails(activeJobId);
        if (cancelled) return;
        const pts: LossPoint[] = [];
        for (const m of details.metrics) {
          if (typeof m.nll !== "number" || !Number.isFinite(m.nll)) continue;
          if (m.phase === "eval") {
            pts.push({ step: m.step, valNll: m.nll });
          } else {
            pts.push({ step: m.step, trainNll: m.nll });
          }
        }
        if (pts.length > 0) {
          setLossPoints(pts.slice(-240));
        }
        if (details.report?.comparisons && details.report.comparisons.length > 0) {
          setLiveComparisons(details.report.comparisons);
        }
      } catch {
        // Brand-new job may not have flushed metrics.jsonl yet
      }
    })();
    const unsub = subscribeTrainJobEvents(activeJobId, (ev) => {
      const ty = String(ev.type ?? "");
      if (ty === "step" && typeof ev.step === "number" && typeof ev.train_nll === "number") {
        setLossPoints((prev) => [
          ...prev.slice(-240),
          { step: ev.step as number, trainNll: ev.train_nll as number },
        ]);
      } else if (ty === "eval" && typeof ev.val_nll === "number") {
        setLossPoints((prev) => {
          const lastStep =
            typeof ev.step === "number" && ev.step > 0
              ? ev.step
              : (prev[prev.length - 1]?.step ?? Number(ev.epoch ?? 1));
          return [...prev.slice(-240), { step: lastStep, valNll: ev.val_nll as number }];
        });
      } else if (ty === "comparison" && Array.isArray(ev.samples)) {
        setLiveComparisons(ev.samples as BeforeAfterSample[]);
      } else if (ty === "completed" || ty === "paused" || ty === "resumed") {
        void refreshJobs();
      }
    });
    return () => {
      cancelled = true;
      unsub();
    };
  }, [activeJobId, refreshJobs]);

  const runPreview = useCallback(async () => {
    setPreviewBusy(true);
    try {
      const payload = {
        ...(dataMode === "inline"
          ? { inlineData, inlineFormat }
          : { dataPath: dataPathInput.trim() }),
        ...(evalLeakagePath.trim() ? { evalDataPath: evalLeakagePath.trim() } : {}),
      };
      const res = await previewTrainDataset(payload);
      setPreview(res);
    } catch (e) {
      setPreview(null);
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setPreviewBusy(false);
    }
  }, [dataMode, inlineData, inlineFormat, dataPathInput, evalLeakagePath, onError]);

  const handleCleanInline = async () => {
    onError(null);
    onNotice(null);
    setCleanBusy(true);
    try {
      const res = await cleanTrainDataset({ inlineData, inlineFormat });
      setInlineFormat("jsonl");
      setInlineData(res.cleanedJsonl);
      onNotice(
        `Cleaned dataset: kept ${res.keptRows}/${res.inputRows} rows (removed ${res.removedDuplicates} duplicates + ${res.removedMalformed} malformed)`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setCleanBusy(false);
    }
  };

  // Auto-preview inline data cleanly (debounced)
  useEffect(() => {
    if (dataMode !== "inline" || !inlineData.trim()) return;
    const t = window.setTimeout(() => {
      void runPreview();
    }, 450);
    return () => window.clearTimeout(t);
  }, [dataMode, inlineData, inlineFormat, runPreview]);

  // Accept dataset handoff from Data & Eval Flywheel or Inference Workbenches (Chat/ASR/Decide)
  useEffect(() => {
    if (!externalDataset) return;
    if (externalDataset.track) {
      setWizardTrack(externalDataset.track);
    }
    if (externalDataset.inlineJsonl && externalDataset.inlineJsonl.trim().length > 0) {
      setDataMode("inline");
      setInlineFormat("jsonl");
      setInlineData(externalDataset.inlineJsonl);
      setEvalLeakagePath(externalDataset.evalPath ?? "");
      return;
    }
    setDataMode("path");
    setDataPathInput(externalDataset.trainPath);
    setEvalLeakagePath(externalDataset.evalPath ?? "");
    setPreviewBusy(true);
    void previewTrainDataset({
      dataPath: externalDataset.trainPath,
      ...(externalDataset.evalPath ? { evalDataPath: externalDataset.evalPath } : {}),
    })
      .then((res) => setPreview(res))
      .catch((e) => onError(e instanceof Error ? e.message : String(e)))
      .finally(() => setPreviewBusy(false));
  }, [externalDataset, onError]);

  const handleFilePick = async (file: File) => {
    const text = await file.text();
    setDataMode("inline");
    setInlineData(text);
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".csv")) setInlineFormat("csv");
    else if (lower.endsWith(".tsv")) setInlineFormat("tsv");
    else if (lower.endsWith(".md")) setInlineFormat("md");
    else if (lower.endsWith(".txt")) setInlineFormat("txt");
    else setInlineFormat("jsonl");
    onNotice(`Loaded ${file.name} (${(file.size / 1024).toFixed(1)} KiB)`);
  };

  const handleStart = async () => {
    onError(null);
    onNotice(null);
    setSubmitting(true);
    try {
      if (computeMode === "worker") {
        if (dataMode === "inline" || dataMode === "synth" || dataMode === "traces") {
          onError(
            "Remote Worker Queue requires a dataset path or HuggingFace URI (e.g. ./train.jsonl, hf:..., or imported Production Traces).",
          );
          return;
        }
        const rec = smartPlan?.recommendation;
        const workerMethod:
          | "sft_lora"
          | "full_ft"
          | "full_qat"
          | "distill"
          | "dpo"
          | "grpo"
          | "asr"
          | "reranker" =
          wizardTrack === "asr" || preview?.detectedKind === "asr"
            ? "asr"
            : wizardTrack === "reranker" || preview?.detectedKind === "reranker"
              ? "reranker"
              : rec?.method === "full_bf16"
                ? "full_ft"
                : rec?.method === "full_qat_q4" || rec?.method === "full_qat_q8"
                  ? "full_qat"
                  : rec?.method === "distill_1mib_online" ||
                      rec?.method === "distill_1mib_offline"
                    ? "distill"
                    : rec?.method === "dpo"
                      ? "dpo"
                      : rec?.method === "grpo"
                        ? "grpo"
                        : "sft_lora";
        const teacherSource = teacherCache.trim() || teacherModel.trim();
        if (workerMethod === "distill" && !teacherSource) {
          onError(
            "Distillation worker tasks require an online teacher model or offline Top-K cache path.",
          );
          return;
        }
        const minVramGib = Math.max(
          8,
          smartPlan?.computePlan.minVramGib ??
            Math.ceil((rec?.estimatedPeakVramBytes ?? 8 * 1024 * 1024 * 1024) / (1024 ** 3)),
        );
        const parsedRrLayers = rerankerNumLayers.trim() ? Number(rerankerNumLayers) : undefined;
        const recipe = buildTrainRecipeV2({
          method: workerMethod,
          model: model.trim(),
          modelFamily: workerMethod === "asr" ? asrArch : undefined,
          data: dataPathInput.trim(),
          out: outDir.trim(),
          evalData: evalLeakagePath.trim() || undefined,
          quant: quantOverride || rec?.quant,
          rank: rankOverride.trim() ? Number(rankOverride) : rec?.rank,
          targets: targetsOverride,
          initAdapter: initAdapterPath.trim() || undefined,
          submodules:
            workerMethod === "asr"
              ? {
                  audio_tower: asrEncoderPolicy,
                  projector: asrProjectorPolicy,
                  llm: asrLlmPolicy,
                }
              : undefined,
          klCoef: workerMethod === "asr" ? asrKlCoef : undefined,
          numLayers:
            workerMethod === "reranker" &&
            parsedRrLayers &&
            Number.isFinite(parsedRrLayers) &&
            parsedRrLayers > 0
              ? parsedRrLayers
              : undefined,
          teacherKlWeight: workerMethod === "reranker" ? rerankerTeacherKl : undefined,
          baseScoreWeight: workerMethod === "reranker" ? rerankerBaseWeight : undefined,
          maxSeqLen: workerMethod === "reranker" ? rerankerMaxSeqLen : undefined,
          epochs: epochsOverride.trim() ? Number(epochsOverride) : rec?.epochs,
          neftuneAlpha: neftuneAlpha > 0 ? neftuneAlpha : undefined,
          systemPrompt: systemPrompt.trim() || undefined,
          rlReward: preview?.detectedKind === "grpo" ? rewardRule.trim() || undefined : undefined,
          qatBits:
            workerMethod === "reranker"
              ? rerankerQatBits
                ? Number(rerankerQatBits)
                : undefined
              : rec?.qatBits ?? (deployment === "edge_q8" ? 8 : 4),
          teacherSource: workerMethod === "distill" ? teacherSource : undefined,
          teacherOfflineCache: workerMethod === "distill" ? Boolean(teacherCache.trim()) : undefined,
        });
        const task = await enqueueWorkerTask({
          method: workerMethod,
          model: model.trim(),
          data: dataPathInput.trim(),
          out: outDir.trim(),
          minVramGib,
          recipe,
        });
        setQueuedTask(task);
        onNotice(
          `Dispatched task ${task.taskId} (${task.method}, >=${task.minVramGib} GiB) to the single-GPU Worker Queue.`,
        );
        return;
      }

      setLossPoints([]);
      setLiveComparisons([]);
      setLiveCompare(null);
      setPushReport(null);
      setMergeReport(null);
      setMountedLive(false);
      const dataPart =
        dataMode === "inline" || dataMode === "synth"
          ? { inlineData, inlineFormat }
          : { dataPath: dataPathInput.trim() };
      const rec = smartPlan?.recommendation;
      const isAsrTrack = wizardTrack === "asr" || preview?.detectedKind === "asr";
      const isRerankerTrack =
        wizardTrack === "reranker" || preview?.detectedKind === "reranker";
      const localMethod:
        | "auto"
        | "sft_lora"
        | "dpo"
        | "grpo"
        | "full_ft"
        | "full_qat"
        | "distill"
        | "asr"
        | "reranker" = isAsrTrack
        ? "asr"
        : isRerankerTrack
          ? "reranker"
          : useDistill && (teacherModel.trim() || teacherCache.trim())
            ? "distill"
            : rec?.method === "full_bf16"
              ? "full_ft"
              : rec?.method === "full_qat_q4" || rec?.method === "full_qat_q8"
                ? "full_qat"
                : "auto";
      const parsedRrLayers = rerankerNumLayers.trim() ? Number(rerankerNumLayers) : undefined;
      const parsedLr = lrOverride.trim() ? Number(lrOverride) : undefined;
      const payload = {
        model: model.trim(),
        outDir: outDir.trim(),
        ...dataPart,
        ...(localMethod !== "auto" ? { method: localMethod } : {}),
        ...(localMethod === "asr"
          ? {
              encoderPolicy: asrEncoderPolicy,
              projectorPolicy: asrProjectorPolicy,
              llmPolicy: asrLlmPolicy,
              klCoef: asrKlCoef,
            }
          : {}),
        ...(localMethod === "reranker"
          ? {
              ...(parsedRrLayers && Number.isFinite(parsedRrLayers) && parsedRrLayers > 0
                ? { numLayers: parsedRrLayers }
                : {}),
              ...(rerankerQatBits ? { qatBits: Number(rerankerQatBits) as 4 | 8 } : {}),
              teacherKlWeight: rerankerTeacherKl,
              baseScoreWeight: rerankerBaseWeight,
              maxSeqLen: rerankerMaxSeqLen,
            }
          : {}),
        ...(localMethod === "full_qat"
          ? {
              qatBits: (rec?.qatBits === 8 || deployment === "edge_q8" ? 8 : 4) as 4 | 8,
              exportQuantized: true,
            }
          : {}),
        ...(localMethod === "distill" && teacherModel.trim()
          ? { teacherModel: teacherModel.trim() }
          : {}),
        ...(localMethod === "distill" && teacherCache.trim()
          ? { teacherCache: teacherCache.trim() }
          : {}),
        ...(parsedLr && Number.isFinite(parsedLr) && parsedLr > 0 ? { lr: parsedLr } : {}),
        ...(rec?.fp8 ? { fp8: true } : {}),
        varlenPacking: true,
        ...(preview?.detectedKind === "grpo" && rewardRule.trim()
          ? { reward: rewardRule.trim() }
          : {}),
        ...(quantOverride ? { quant: quantOverride } : {}),
        ...(epochsOverride.trim() ? { epochs: Number(epochsOverride) } : {}),
        ...(rankOverride.trim() ? { rank: Number(rankOverride) } : {}),
        ...(targetsOverride !== "all" ? { targets: targetsOverride } : {}),
        ...(neftuneAlpha > 0 ? { neftuneAlpha } : {}),
        ...(initAdapterPath.trim() ? { initAdapter: initAdapterPath.trim() } : {}),
        ...(systemPrompt.trim() ? { systemPrompt: systemPrompt.trim() } : {}),
        ...(evalLeakagePath.trim() ? { evalDataPath: evalLeakagePath.trim() } : {}),
      };
      const created = await startTrainJob(payload);
      setActiveJobId(created.jobId);
      setJobs((prev) => [created, ...prev.filter((j) => j.jobId !== created.jobId)]);
      onNotice(`Fine-tuning launched (${created.rationale})`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSynth = async () => {
    if (!synthIdea.trim()) return;
    onError(null);
    onNotice(null);
    setSynthBusy(true);
    try {
      const res = await synthTrainDataset({
        idea: synthIdea.trim(),
        count: synthCount,
        ...(synthApiBase.trim() ? { apiBase: synthApiBase.trim() } : {}),
        ...(synthApiKey.trim() ? { apiKey: synthApiKey.trim() } : {}),
      });
      setInlineFormat("jsonl");
      setInlineData(res.jsonl);
      setDataMode("inline");
      onNotice(`Generated ${res.count} deduplicated examples — review below and start training!`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setSynthBusy(false);
    }
  };

  const handleMerge = async (job: TrainJobInfo) => {
    if (!mergeOutDir.trim()) return;
    onError(null);
    onNotice(null);
    setMerging(true);
    try {
      const rep = await mergeTrainAdapter({
        model: job.model,
        adapterDir: job.outDir,
        outDir: mergeOutDir.trim(),
      });
      setMergeReport(rep);
      onNotice(
        `Merged standalone HuggingFace model (${rep.fusedProjections} projections) -> ${rep.outDir}`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setMerging(false);
    }
  };

  const handleCancelOrDelete = async (jobId: string) => {
    try {
      await cancelOrDeleteTrainJob(jobId);
      await refreshJobs();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleTogglePause = async (job: TrainJobInfo) => {
    if (pauseBusy) return;
    onError(null);
    setPauseBusy(true);
    try {
      if (job.status === "paused") {
        await resumeTrainJob(job.jobId);
        onNotice("Training resumed.");
      } else if (job.status === "running") {
        await pauseTrainJob(job.jobId);
        onNotice("Training paused — GPU yielded to inference.");
      }
      await refreshJobs();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setPauseBusy(false);
    }
  };

  const handleCompare = async () => {
    if (!activeJob || !testPrompt.trim()) return;
    onError(null);
    setComparing(true);
    try {
      const res = await compareTrainJob(
        activeJob.jobId,
        testPrompt.trim(),
        96,
        systemPrompt.trim() || undefined,
      );
      setLiveCompare(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setComparing(false);
    }
  };

  const handleMount = async (jobId: string) => {
    onError(null);
    onNotice(null);
    setMounting(true);
    try {
      const res = await mountTrainJobAdapter(jobId, adapterName.trim() || "quick-ft");
      setMountedLive(true);
      setMountedName(res.name);
      setChatHistory([]);
      onModelActivity?.();
      onNotice(
        `Mounted "${res.modelId ?? `lora:${res.name}`}" live on GPU — now available in Main Chat & OpenAI /v1/chat/completions (zero restart)!`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setMounting(false);
    }
  };

  const handleUnmount = async () => {
    onError(null);
    try {
      await unmountLiveAdapter();
      setMountedLive(false);
      setMountedName(null);
      setChatHistory([]);
      onModelActivity?.();
      onNotice("Unmounted live adapter and released GPU memory.");
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleSendChat = async () => {
    const text = chatInput.trim();
    if (!text || chatBusy) return;
    onError(null);
    const nextHistory = [...chatHistory, { role: "user" as const, content: text }];
    setChatHistory(nextHistory);
    setChatInput("");
    setChatBusy(true);
    try {
      const res = await chatWithMountedAdapter({
        messages: nextHistory.map((m) => ({ role: m.role, content: m.content })),
        useAdapter: chatUseAdapter,
        maxNewTokens: 160,
        temperature: 0.2,
        ...(systemPrompt.trim() ? { systemPrompt: systemPrompt.trim() } : {}),
      });
      setChatHistory((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.reply,
          latencyMs: res.latencyMs,
          usingAdapter: res.usingAdapter,
        },
      ]);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setChatBusy(false);
    }
  };

  const handlePush = async (dir: string) => {
    if (!hfRepoId.trim()) {
      onError("Enter a HuggingFace repository ID like your-name/my-adapter");
      return;
    }
    onError(null);
    onNotice(null);
    setPushing(true);
    try {
      const rep = await pushTrainArtifact({
        path: dir,
        repoId: hfRepoId.trim(),
        isDataset: false,
        private: hfPrivate,
        ...(hfTokenInput.trim() ? { token: hfTokenInput.trim() } : {}),
      });
      setPushReport(rep);
      onNotice(`Published ${rep.regularFiles + rep.lfsFiles} files to ${rep.repoUrl}`);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setPushing(false);
    }
  };

  const comparisons = activeJob?.report?.comparisons ?? liveComparisons;
  const diagnosis = useMemo(
    () => (activeJob ? buildPlainDiagnosis(activeJob) : null),
    [activeJob],
  );
  const selectedPreset = useMemo(
    () => presets.find((p) => p.id === model || (p.cachedPath && p.cachedPath === model)),
    [presets, model],
  );
  const advisorDatasetKind = useMemo<
    "sft" | "dpo" | "grpo" | "asr" | "reranker" | "text_corpus"
  >(() => {
    if (wizardTrack === "asr") return "asr";
    if (wizardTrack === "reranker") return "reranker";
    if (preview?.detectedKind === "dpo") return "dpo";
    if (preview?.detectedKind === "grpo") return "grpo";
    if (preview?.detectedKind === "asr") return "asr";
    if (preview?.detectedKind === "reranker") return "reranker";
    if (preview?.detectedKind === "text_corpus" || preview?.detectedKind === "text") {
      return "text_corpus";
    }
    return "sft";
  }, [wizardTrack, preview?.detectedKind]);
  const estimatedModelParams = useMemo(
    () => estimateModelParams(model, selectedPreset?.params),
    [model, selectedPreset?.params],
  );
  const estimatedRowCount = useMemo(() => {
    if (preview?.rowCount && preview.rowCount > 0) return preview.rowCount;
    if (dataMode === "inline") {
      const lines = inlineData.trim().split("\n").filter(Boolean).length;
      return Math.max(1, inlineFormat === "csv" || inlineFormat === "tsv" ? lines - 1 : lines);
    }
    return 1000;
  }, [preview?.rowCount, dataMode, inlineData, inlineFormat]);
  const activeJobModelDir = useMemo(() => {
    if (!activeJob) return undefined;
    const match = presets.find((p) => p.id === activeJob.model || p.repoId === activeJob.model);
    if (match?.cachedPath) return match.cachedPath;
    if (activeJob.model.startsWith("/") || activeJob.model.startsWith("./")) {
      return activeJob.model;
    }
    return undefined;
  }, [activeJob, presets]);

  const handleApplySmartPlan = useCallback(
    (plan: SmartPlanResponse) => {
      const rec = plan.recommendation;
      if (
        rec.quant === "q4" ||
        rec.quant === "dynamic_q4" ||
        rec.quant === "q8" ||
        rec.quant === "bf16"
      ) {
        setQuantOverride(rec.quant);
      }
      setRankOverride(rec.rank > 0 ? String(rec.rank) : "");
      setEpochsOverride(String(rec.epochs));
      setShowOverrides(true);
      onNotice(
        `Applied Smart Advisor defaults (${rec.method}: ${rec.quant.toUpperCase()}, epochs=${rec.epochs}${rec.rank > 0 ? `, rank=${rec.rank}` : ""}).`,
      );
    },
    [onNotice],
  );

  const activeStep = activeJob?.status === "completed" ? 4 : activeJob?.status === "running" ? 3 : 1;

  return (
    <div className="w-full min-w-0 space-y-5">
      {/* 4-Step Visual Guide Bar + Plain-English Glossary Toggle */}
      <div className="flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl border border-black/8 bg-white px-4 py-3 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {[
            { n: 1, label: "1. Choose Data" },
            { n: 2, label: "2. Pick Base Model" },
            { n: 3, label: "3. Train & Monitor" },
            { n: 4, label: "4. Test & Publish" },
          ].map((s, idx) => (
            <div key={s.n} className="flex items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium ${
                  activeStep === s.n
                    ? "bg-[#D97757] text-white"
                    : activeStep > s.n
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "bg-black/[0.04] text-[#6B6A64] dark:bg-white/[0.06] dark:text-[#9E9C94]"
                }`}
              >
                {activeStep > s.n && <CheckCircle2 className="h-3 w-3" />}
                {s.label}
              </span>
              {idx < 3 && <ArrowRight className="h-3 w-3 text-[#B0AEA6]" />}
            </div>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setShowGlossary((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1 text-xs font-medium text-[#4A4945] hover:bg-black/5 dark:border-white/12 dark:bg-[#141413] dark:text-[#D1CFC7]"
        >
          <BookOpen className="h-3.5 w-3.5 text-[#D97757]" />
          {showGlossary ? "Hide Plain-English Guide" : "New to Fine-Tuning? Quick Guide"}
        </button>
      </div>

      {showGlossary && (
        <div className="grid w-full grid-cols-1 gap-3 rounded-2xl border border-[#D97757]/25 bg-[#FFF9F6] p-4 text-xs md:grid-cols-2 xl:grid-cols-4 dark:bg-[#231B17]">
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              What is LoRA Fine-Tuning?
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              Instead of retraining billions of weights, Tensa freezes the base model and trains a
              tiny adapter (~10–40 MB) that teaches your exact output format, rules, or tone.
            </p>
          </div>
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Error Score (NLL) — Lower is Better
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              Measures how surprised the model is by your expected answer. Tensa holds back 10% of
              your data as an unseen quiz (green line) so you know it is truly learning, not
              memorizing.
            </p>
          </div>
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Q4 / Q8 / BF16 &amp; Rank r
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              <strong>Q4</strong> shrinks GPU memory ~4× with almost identical accuracy.{" "}
              <strong>Rank r</strong> sets adapter capacity: 8 for style/JSON, 16 for general tasks,
              32 for rich domain knowledge. Auto handles both safely.
            </p>
          </div>
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Zero-Config Safety Nets
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              Tensa automatically splits validation data, snapshots the best weights in RAM, stops
              early if validation stops improving, and halves batch size automatically on GPU memory
              spikes.
            </p>
          </div>
        </div>
      )}

      {/* Main 12-Col Grid: Left 6 = Step 1 & Step 2 Setup; Right 6 = Step 3 Live Monitor */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex min-w-0 flex-col gap-4 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-6 dark:border-white/10 dark:bg-[#1A1917]">
          {/* Step 1: Data Source */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                <Database className="h-4 w-4 text-[#D97757]" />
                Step 1 · Training Data
              </h2>
              <div className="inline-flex flex-wrap rounded-xl border border-black/10 bg-[#FAF9F5] p-0.5 text-[11px] dark:border-white/12 dark:bg-[#141413]">
                {(
                  [
                    ["inline", "Paste / Upload"],
                    ["traces", "Production Traces"],
                    ["synth", "AI Generate"],
                    ["hf", "HuggingFace (hf:)"],
                    ["path", "Local Parquet / File"],
                  ] as const
                ).map(([m, label]) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => {
                      setDataMode(m);
                      setPreview(null);
                      if (m === "hf" && !dataPathInput.startsWith("hf:")) {
                        setDataPathInput("hf:tatsu-lab/alpaca");
                      } else if (m === "path" && dataPathInput.startsWith("hf:")) {
                        setDataPathInput("./train.parquet");
                      }
                    }}
                    className={`rounded-lg px-2.5 py-1 font-medium transition ${
                      dataMode === m
                        ? "bg-[#D97757] text-white"
                        : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94]"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {dataMode === "traces" ? (
              <TraceImportPanel
                onError={onError}
                onNotice={onNotice}
                onImported={(trainPath, evalPath) => {
                  setDataPathInput(trainPath);
                  setEvalLeakagePath(evalPath);
                  setDataMode("path");
                  setPreviewBusy(true);
                  void previewTrainDataset({ dataPath: trainPath, evalDataPath: evalPath })
                    .then((res) => setPreview(res))
                    .catch((e) => onError(e instanceof Error ? e.message : String(e)))
                    .finally(() => setPreviewBusy(false));
                }}
              />
            ) : dataMode === "synth" ? (
              <div className="space-y-2 rounded-xl border border-[#D97757]/25 bg-[#FFF9F6] p-3 text-xs dark:bg-[#231B17]">
                <div className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                  No dataset yet? Describe what you want and generate clean training pairs
                </div>
                <textarea
                  value={synthIdea}
                  onChange={(e) => setSynthIdea(e.target.value)}
                  rows={2}
                  placeholder="Describe the task, tone, or output JSON format..."
                  className="w-full rounded-xl border border-black/10 bg-white p-2 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                />
                <div className="flex flex-wrap items-center gap-2">
                  <label className="inline-flex items-center gap-1 text-[11px] text-[#6B6A64]">
                    Examples:
                    <input
                      type="number"
                      min={5}
                      max={200}
                      value={synthCount}
                      onChange={(e) => setSynthCount(Number(e.target.value) || 20)}
                      className="w-16 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                    />
                  </label>
                  <input
                    value={synthApiBase}
                    onChange={(e) => setSynthApiBase(e.target.value)}
                    placeholder="API Base (default: OpenAI or local :8420/v1)"
                    className="min-w-[180px] flex-1 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
                  />
                  <input
                    type="password"
                    value={synthApiKey}
                    onChange={(e) => setSynthApiKey(e.target.value)}
                    placeholder="Optional API key"
                    className="w-32 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
                  />
                  <button
                    type="button"
                    disabled={synthBusy || !synthIdea.trim()}
                    onClick={() => void handleSynth()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#C96848] disabled:opacity-50"
                  >
                    {synthBusy ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Sparkles className="h-3.5 w-3.5" />
                    )}
                    {synthBusy ? "Generating..." : "Generate Dataset"}
                  </button>
                </div>
              </div>
            ) : dataMode === "inline" ? (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".jsonl,.csv,.tsv,.md,.txt"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) void handleFilePick(f);
                      }}
                    />
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1 text-xs font-medium text-[#141413] hover:bg-black/5 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                    >
                      <Upload className="h-3.5 w-3.5" />
                      Upload CSV / JSONL / MD
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setInlineFormat("csv");
                        setInlineData(SAMPLE_CSV);
                      }}
                      className="rounded-lg border border-[#D97757]/25 bg-[#D97757]/8 px-2 py-0.5 text-[11px] font-medium text-[#D97757] hover:bg-[#D97757]/15"
                    >
                      SFT Sample (JSON)
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setInlineFormat("jsonl");
                        setInlineData(SAMPLE_DPO_JSONL);
                      }}
                      className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-0.5 text-[11px] font-medium text-[#4A4945] hover:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#D1CFC7]"
                    >
                      DPO Sample (Style)
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setInlineFormat("jsonl");
                        setInlineData(SAMPLE_GRPO_JSONL);
                        setRewardRule("exact");
                        setWizardTrack("auto");
                      }}
                      className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-0.5 text-[11px] font-medium text-[#4A4945] hover:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#D1CFC7]"
                    >
                      GRPO Sample (Rule RL)
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setInlineFormat("jsonl");
                        setInlineData(SAMPLE_ASR_JSONL);
                        setWizardTrack("asr");
                        setComputeMode("worker");
                      }}
                      className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-0.5 text-[11px] font-medium text-[#4A4945] hover:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#D1CFC7]"
                    >
                      ASR Sample (AuT)
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setInlineFormat("jsonl");
                        setInlineData(SAMPLE_RERANKER_JSONL);
                        setWizardTrack("reranker");
                        setComputeMode("worker");
                      }}
                      className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-0.5 text-[11px] font-medium text-[#4A4945] hover:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#D1CFC7]"
                    >
                      Reranker Sample (Listwise)
                    </button>
                  </div>
                  <select
                    value={inlineFormat}
                    onChange={(e) =>
                      setInlineFormat(e.target.value as "jsonl" | "csv" | "tsv" | "md" | "txt")
                    }
                    className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 text-xs text-[#141413] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                  >
                    <option value="csv">CSV</option>
                    <option value="jsonl">JSONL (OpenAI / ShareGPT / Alpaca)</option>
                    <option value="tsv">TSV</option>
                    <option value="md">Markdown</option>
                    <option value="txt">Plain Text</option>
                  </select>
                </div>
                <DatasetTableInspector
                  inlineData={inlineData}
                  inlineFormat={inlineFormat}
                  onInlineDataChange={setInlineData}
                  modelDir={model}
                  maxSeqLen={wizardTrack === "reranker" ? rerankerMaxSeqLen : 512}
                  onError={(msg) => onError(msg)}
                />
              </div>
            ) : (
              <div className="space-y-2">
                <div className="flex gap-2">
                  <input
                    value={dataPathInput}
                    onChange={(e) => setDataPathInput(e.target.value)}
                    placeholder={
                      dataMode === "hf"
                        ? "hf:owner/dataset[:split] (e.g. hf:tatsu-lab/alpaca)"
                        : "/path/to/train.parquet or ./data.tok.safetensors"
                    }
                    className="flex-1 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                  />
                  <button
                    type="button"
                    disabled={previewBusy || !dataPathInput.trim()}
                    onClick={() => void runPreview()}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 text-xs font-medium text-[#141413] hover:bg-black/5 disabled:opacity-50 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                  >
                    {previewBusy ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                    )}
                    Inspect
                  </button>
                </div>
                {dataMode === "hf" && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="text-[#7D7B74]">Try public Parquet datasets:</span>
                    {HF_EXAMPLE_DATASETS.map((ds) => (
                      <button
                        key={ds.id}
                        type="button"
                        onClick={() => setDataPathInput(ds.id)}
                        className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-0.5 font-mono text-[11px] text-[#4A4945] hover:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#D1CFC7]"
                      >
                        {ds.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            <label className="flex flex-col gap-1 text-xs">
              <span className="inline-flex items-center font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                Optional System Prompt (Applied to Training, Eval &amp; Live Chat)
                <HelpTip
                  title="Consistent System Prompt (--system)"
                  body="Prepended automatically to every training example, evaluation sample, and live chat turn so train and serve formatting stay identical. Persisted inside the adapter manifest."
                />
              </span>
              <input
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                placeholder="e.g. You are a strict JSON ticket classifier."
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              />
            </label>

            {/* Instant Data Health Summary */}
            {preview && (
              <div className="space-y-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        preview.ready
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-red-500/15 text-red-700 dark:text-red-300"
                      }`}
                    >
                      {preview.ready ? "Ready" : "Needs attention"}
                    </span>
                    <span className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                      {preview.rowCount.toLocaleString()} examples
                    </span>
                    <span className="rounded bg-black/5 px-1.5 py-0.5 font-mono text-[10px] uppercase text-[#6B6A64] dark:bg-white/10">
                      {preview.detectedKind}
                    </span>
                    {preview.duplicateCount > 0 && (
                      <span className="text-[11px] text-amber-600 dark:text-amber-400">
                        {preview.duplicateCount} duplicates
                      </span>
                    )}
                    {(preview.leakageCount ?? 0) > 0 && (
                      <span className="rounded-full bg-red-500/15 px-2 py-0.5 text-[11px] font-semibold text-red-700 dark:text-red-300">
                        {preview.leakageCount} eval leakage
                      </span>
                    )}
                  </div>
                  {dataMode === "inline" && (
                    <button
                      type="button"
                      disabled={cleanBusy || !inlineData.trim()}
                      onClick={() => void handleCleanInline()}
                      className="inline-flex items-center gap-1 rounded-lg border border-black/10 bg-white px-2 py-0.5 text-[11px] font-medium text-[#141413] hover:border-[#D97757] disabled:opacity-50 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
                    >
                      {cleanBusy ? <Loader2 className="h-3 w-3 animate-spin" /> : null}
                      Clean &amp; Deduplicate
                    </button>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2 pt-0.5">
                  <input
                    value={evalLeakagePath}
                    onChange={(e) => setEvalLeakagePath(e.target.value)}
                    placeholder="Optional: held-out eval set path or hf:... (used for leakage check & validation curve)"
                    className="min-w-[200px] flex-1 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#1A1917]"
                  />
                  <button
                    type="button"
                    disabled={previewBusy || !evalLeakagePath.trim()}
                    onClick={() => void runPreview()}
                    className="rounded-lg border border-black/10 bg-white px-2 py-1 text-[11px] font-medium text-[#141413] hover:bg-black/5 disabled:opacity-50 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
                  >
                    Check Leakage
                  </button>
                </div>
                {preview.leakageSamples && preview.leakageSamples.length > 0 && (
                  <div className="rounded-lg border border-red-500/25 bg-red-500/8 p-2 text-[11px] text-red-700 dark:text-red-300">
                    <div className="font-semibold">Overlapping eval prompts detected:</div>
                    {preview.leakageSamples.map((s, idx) => (
                      <div key={idx} className="truncate font-mono">
                        • {s}
                      </div>
                    ))}
                  </div>
                )}
                {preview.warnings.map((w, i) => (
                  <div
                    key={i}
                    className="flex items-start gap-1.5 text-[11px] text-amber-700 dark:text-amber-300"
                  >
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>{w}</span>
                  </div>
                ))}
                {preview.detectedKind === "grpo" && (
                  <div className="flex flex-wrap items-center gap-2 border-t border-black/6 pt-2 text-[11px] dark:border-white/8">
                    <span className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                      GRPO Auto-Verifier Rule:
                    </span>
                    <input
                      value={rewardRule}
                      onChange={(e) => setRewardRule(e.target.value)}
                      placeholder="exact | contains | json | json-keys:k1,k2 | regex:..."
                      className="min-w-[200px] flex-1 rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-[11px] dark:border-white/12 dark:bg-[#1A1917]"
                    />
                  </div>
                )}
                {preview.samples.length > 0 && (
                  <div className="max-h-24 space-y-1 overflow-y-auto border-t border-black/6 pt-1.5 font-mono text-[11px] dark:border-white/8">
                    {preview.samples.slice(0, 2).map((s, i) => (
                      <div key={i} className="truncate text-[#5C5B55] dark:text-[#B5B3AB]">
                        <span className="text-[#D97757]">Q:</span> {s.prompt}{" "}
                        <span className="text-emerald-600">→</span> {s.completion}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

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
        </div>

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
                  {activeJob.totalSteps || "…"} · {activeJob.quant.toUpperCase()} r={activeJob.rank}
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
      </div>

      {/* Step 4: Test Side-by-Side & Publish (Mount Live + Push to HuggingFace Hub) */}
      {activeJob?.status === "completed" && (
        <div className="w-full min-w-0 space-y-4 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <MessageSquare className="h-4 w-4 text-emerald-600" />
              Step 4 · Verify Artifact, Test Side-by-Side &amp; Publish
            </h2>
            <span className="font-mono text-[11px] text-[#6B6A64]">
              Saved artifact: {activeJob.outDir}
            </span>
          </div>

          <ArtifactVerificationBadge
            artifactDir={activeJob.outDir}
            modelDir={activeJobModelDir}
            autoRun
          />

          <TaskEvalGateCard comparisons={comparisons} onError={onError} />

          {/* Interactive Live Side-by-Side Test */}
          <div className="space-y-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 dark:border-white/10 dark:bg-[#141413]">
            <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
              Try a brand-new prompt right now (Base Model vs Your Fine-Tuned Model)
            </div>
            <div className="flex flex-wrap gap-2">
              <input
                value={testPrompt}
                onChange={(e) => setTestPrompt(e.target.value)}
                placeholder="Type any new prompt to compare Base vs Fine-Tuned..."
                className="min-w-[240px] flex-1 rounded-xl border border-black/10 bg-white px-3 py-1.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
              />
              <button
                type="button"
                disabled={comparing || !testPrompt.trim()}
                onClick={() => void handleCompare()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#141413] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-black/80 disabled:opacity-50 dark:bg-[#F4F3EE] dark:text-[#141413]"
              >
                {comparing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                {comparing ? "Generating..." : "Compare Base vs Tuned"}
              </button>
            </div>

            {liveCompare && (
              <div className="grid grid-cols-1 gap-3 pt-1 md:grid-cols-2">
                <div className="rounded-xl border border-black/8 bg-white p-3 text-xs dark:border-white/10 dark:bg-[#1A1917]">
                  <div className="mb-1 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[#7D7B74]">
                    <span>Base Model (Before)</span>
                    <span className="font-mono font-normal">{liveCompare.baseMs} ms</span>
                  </div>
                  <pre className="whitespace-pre-wrap break-words font-mono text-xs text-[#5C5B55] dark:text-[#B5B3AB]">
                    {liveCompare.baseOutput || "(empty)"}
                  </pre>
                </div>
                <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/5 p-3 text-xs">
                  <div className="mb-1 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-300">
                    <span>Your Fine-Tuned Model (After)</span>
                    <span className="font-mono font-normal">{liveCompare.tunedMs} ms</span>
                  </div>
                  <pre className="whitespace-pre-wrap break-words font-mono text-xs text-[#141413] dark:text-[#F4F3EE]">
                    {liveCompare.tunedOutput || "(empty)"}
                  </pre>
                </div>
              </div>
            )}
          </div>

          {/* One-Click Mount, Standalone Merge & Push to HuggingFace Hub */}
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
            <div className="flex flex-col justify-between gap-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
              <div>
                <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  Deploy Locally to Live Inference
                </div>
                <p className="mt-0.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Hot-mount this LoRA adapter into `/v1/lm/chat/completions` with zero restart.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={adapterName}
                  onChange={(e) => setAdapterName(e.target.value)}
                  placeholder="adapter-name"
                  className="w-36 rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
                <button
                  type="button"
                  disabled={mounting}
                  onClick={() => void handleMount(activeJob.jobId)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                >
                  <Rocket className="h-3.5 w-3.5" />
                  {mounting ? "Mounting..." : mountedLive ? "Remount Live" : "Mount Live"}
                </button>
                {mountedLive && (
                  <button
                    type="button"
                    onClick={() => void handleUnmount()}
                    className="rounded-lg border border-black/10 px-2.5 py-1.5 text-xs text-[#6B6A64] hover:text-red-600 dark:border-white/12"
                  >
                    Unmount
                  </button>
                )}
                {mountedLive && onOpenChat && (
                  <button
                    type="button"
                    onClick={() => onOpenChat(mountedName ? `lora:${mountedName}` : undefined)}
                    className="inline-flex items-center gap-1 rounded-lg border border-emerald-600/30 bg-emerald-500/10 px-2.5 py-1.5 text-xs font-semibold text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300"
                  >
                    Main Chat
                    <ArrowRight className="h-3 w-3" />
                  </button>
                )}
              </div>
            </div>

            <div className="flex flex-col justify-between gap-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
              <div>
                <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  Export Standalone Model (Merge)
                </div>
                <p className="mt-0.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Fuse LoRA weights offline into a standalone HF checkpoint (0 GPU VRAM).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={mergeOutDir}
                  onChange={(e) => setMergeOutDir(e.target.value)}
                  placeholder="./merged_standalone"
                  className="min-w-[140px] flex-1 rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
                <button
                  type="button"
                  disabled={merging || !mergeOutDir.trim()}
                  onClick={() => void handleMerge(activeJob)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#141413] px-3 py-1.5 text-xs font-semibold text-white hover:bg-black/80 disabled:opacity-50 dark:bg-[#F4F3EE] dark:text-[#141413]"
                >
                  {merging ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                  {merging ? "Merging..." : "Merge Offline"}
                </button>
              </div>
              {mergeReport && (
                <div className="font-mono text-[11px] text-emerald-700 dark:text-emerald-300">
                  Merged {mergeReport.fusedProjections} projections → {mergeReport.outDir}
                </div>
              )}
            </div>

            <div className="flex flex-col justify-between gap-2.5 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]">
              <div>
                <div className="flex items-center justify-between font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  <span>Publish to HuggingFace Hub</span>
                  <span className="font-mono text-[10px] font-normal text-[#6B6A64]">
                    {hfTokenConfigured ? "HF_TOKEN ready" : "token required"}
                  </span>
                </div>
                <p className="mt-0.5 text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Creates the repo if needed and uploads weights via Git-LFS (zero Python).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={hfRepoId}
                  onChange={(e) => setHfRepoId(e.target.value)}
                  placeholder="your-org/my-adapter"
                  className="min-w-[160px] flex-1 rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
                {!hfTokenConfigured && (
                  <input
                    type="password"
                    value={hfTokenInput}
                    onChange={(e) => setHfTokenInput(e.target.value)}
                    placeholder="hf_... write token"
                    className="w-36 rounded-lg border border-black/10 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                  />
                )}
                <label className="inline-flex items-center gap-1 text-[11px] text-[#6B6A64]">
                  <input
                    type="checkbox"
                    checked={hfPrivate}
                    onChange={(e) => setHfPrivate(e.target.checked)}
                  />
                  Private
                </label>
                <button
                  type="button"
                  disabled={pushing || !hfRepoId.trim()}
                  onClick={() => void handlePush(activeJob.outDir)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#C96848] disabled:opacity-50"
                >
                  {pushing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <CloudUpload className="h-3.5 w-3.5" />
                  )}
                  {pushing ? "Pushing..." : "Push to Hub"}
                </button>
              </div>
              {pushReport && (
                <a
                  href={pushReport.repoUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700 hover:underline dark:text-emerald-300"
                >
                  Published: {pushReport.repoUrl}
                  <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
          </div>

          {/* Live Multi-Turn Chat Playground with Mounted LoRA Adapter */}
          {mountedLive && (
            <div className="space-y-2.5 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.04] p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  <MessageSquare className="h-4 w-4 text-emerald-600" />
                  <span>
                    Live Multi-Turn Chat ·{" "}
                    <span className="font-mono text-emerald-700 dark:text-emerald-300">
                      {mountedName ?? adapterName}
                    </span>
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="inline-flex rounded-lg border border-black/10 bg-white p-0.5 text-[11px] dark:border-white/12 dark:bg-[#1A1917]">
                    <button
                      type="button"
                      onClick={() => setChatUseAdapter(true)}
                      className={`rounded-md px-2 py-0.5 font-medium ${
                        chatUseAdapter
                          ? "bg-emerald-600 text-white"
                          : "text-[#6B6A64] dark:text-[#9E9C94]"
                      }`}
                    >
                      Fine-Tuned Adapter
                    </button>
                    <button
                      type="button"
                      onClick={() => setChatUseAdapter(false)}
                      className={`rounded-md px-2 py-0.5 font-medium ${
                        !chatUseAdapter
                          ? "bg-[#141413] text-white dark:bg-[#F4F3EE] dark:text-[#141413]"
                          : "text-[#6B6A64] dark:text-[#9E9C94]"
                      }`}
                    >
                      Base Model
                    </button>
                  </div>
                  {chatHistory.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setChatHistory([])}
                      className="text-[11px] text-[#7D7B74] hover:text-[#141413]"
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>

              {chatHistory.length > 0 && (
                <div className="max-h-60 space-y-2 overflow-y-auto rounded-lg border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
                  {chatHistory.map((m, idx) => (
                    <div
                      key={`chat-${idx}`}
                      className={`rounded-lg px-2.5 py-1.5 ${
                        m.role === "user"
                          ? "bg-[#FAF9F5] text-[#141413] dark:bg-[#141413] dark:text-[#F4F3EE]"
                          : "border border-emerald-500/20 bg-emerald-500/5 text-[#141413] dark:text-[#F4F3EE]"
                      }`}
                    >
                      <div className="mb-0.5 flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
                        <span>
                          {m.role === "user"
                            ? "You"
                            : m.usingAdapter
                              ? `Fine-Tuned (${mountedName ?? adapterName})`
                              : "Base Model"}
                        </span>
                        {m.latencyMs !== undefined && (
                          <span className="font-mono font-normal">{m.latencyMs} ms</span>
                        )}
                      </div>
                      <pre className="whitespace-pre-wrap break-words font-mono text-xs">
                        {m.content || "(empty)"}
                      </pre>
                    </div>
                  ))}
                </div>
              )}

              <div className="flex flex-wrap gap-2">
                <input
                  value={systemPrompt}
                  onChange={(e) => setSystemPrompt(e.target.value)}
                  placeholder="Optional system prompt (auto-loaded from adapter if left blank)..."
                  className="w-full rounded-xl border border-black/10 bg-white px-3 py-1.5 text-xs text-[#141413] outline-none focus:border-emerald-600 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
                />
              </div>

              <div className="flex gap-2">
                <input
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      void handleSendChat();
                    }
                  }}
                  placeholder="Chat multi-turn with your mounted model (Enter to send)..."
                  className="flex-1 rounded-xl border border-black/10 bg-white px-3 py-1.5 text-xs text-[#141413] outline-none focus:border-emerald-600 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
                />
                <button
                  type="button"
                  disabled={chatBusy || !chatInput.trim()}
                  onClick={() => void handleSendChat()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                >
                  {chatBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                  {chatBusy ? "Replying..." : "Send"}
                </button>
              </div>
            </div>
          )}

          {/* Reproduce in CLI / Git (`train.yaml`) */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] px-3 py-2 text-xs dark:border-white/10 dark:bg-[#141413]">
            <div className="text-[#4A4945] dark:text-[#C5C3BB]">
              <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Reproduce in Git or Scale Up:
              </span>{" "}
              Export this run as a version-controlled{" "}
              <code className="font-mono">train.yaml</code> (ready for{" "}
              <code className="font-mono">tensa train sweep</code>) or copy the CLI command.
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  const dataArg =
                    dataMode === "inline" || dataMode === "synth"
                      ? `${activeJob.outDir}/uploaded_data.${inlineFormat}`
                      : dataPathInput.trim();
                  const detectedMode =
                    preview?.detectedKind === "dpo"
                      ? "dpo"
                      : preview?.detectedKind === "grpo"
                        ? "grpo"
                        : "sft";
                  const lines = [
                    "# Generated by Tensa Studio",
                    `mode: ${detectedMode}`,
                    `model: ${model.trim()}`,
                    `data: ${dataArg}`,
                    ...(evalLeakagePath.trim() ? [`eval_data: ${evalLeakagePath.trim()}`] : []),
                    `out: ${activeJob.outDir}`,
                    `quant: ${activeJob.quant}`,
                    `rank: ${activeJob.rank}`,
                    `epochs: ${activeJob.epochs}`,
                    `targets: ${targetsOverride}`,
                    ...(neftuneAlpha > 0 ? [`neftune_alpha: ${neftuneAlpha}`] : []),
                    ...(initAdapterPath.trim() ? [`init_adapter: ${initAdapterPath.trim()}`] : []),
                    ...(systemPrompt.trim()
                      ? [`system: ${JSON.stringify(systemPrompt.trim())}`]
                      : []),
                    ...(detectedMode === "grpo" && rewardRule.trim()
                      ? [`reward: ${JSON.stringify(rewardRule.trim())}`]
                      : []),
                    "early_stop_patience: 2",
                    "# sweep:",
                    "#   rank: [8, 16]",
                    "#   lr: [0.0001, 0.0003]",
                  ];
                  void navigator.clipboard?.writeText(lines.join("\n"));
                  setCopiedKey("yaml");
                  window.setTimeout(() => setCopiedKey(null), 1800);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-black/12 bg-white px-2.5 py-1 font-medium text-[#141413] hover:bg-black/5 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
              >
                {copiedKey === "yaml" ? (
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedKey === "yaml" ? "Copied train.yaml" : "Copy train.yaml"}
              </button>
              <button
                type="button"
                onClick={() => {
                  const dataArg =
                    dataMode === "inline" || dataMode === "synth"
                      ? `${activeJob.outDir}/uploaded_data.${inlineFormat}`
                      : dataPathInput.trim();
                  const isDistillCli = useDistill && Boolean(teacherModel.trim() || teacherCache.trim());
                  const parts = isDistillCli
                    ? [
                        "tensa train distill",
                        `--model ${model.trim()}`,
                        ...(teacherModel.trim() ? [`--teacher ${teacherModel.trim()}`] : []),
                        ...(teacherCache.trim()
                          ? [`--teacher-cache ${teacherCache.trim()}`]
                          : []),
                        `--data ${dataArg}`,
                        `--out ${activeJob.outDir}`,
                        `--epochs ${activeJob.epochs}`,
                      ]
                    : [
                        "tensa train auto",
                        `--model ${model.trim()}`,
                        `--data ${dataArg}`,
                        ...(evalLeakagePath.trim() ? [`--eval-data ${evalLeakagePath.trim()}`] : []),
                        `--out ${activeJob.outDir}`,
                        ...(deployment !== "adapter" ? [`--deployment ${deployment}`] : []),
                        `--rank ${activeJob.rank}`,
                        `--epochs ${activeJob.epochs}`,
                        ...(targetsOverride !== "all" ? [`--targets ${targetsOverride}`] : []),
                        ...(neftuneAlpha > 0 ? [`--neftune ${neftuneAlpha}`] : []),
                        ...(initAdapterPath.trim()
                          ? [`--init-adapter ${initAdapterPath.trim()}`]
                          : []),
                        ...(systemPrompt.trim()
                          ? [`--system ${JSON.stringify(systemPrompt.trim())}`]
                          : []),
                        ...(preview?.detectedKind === "grpo" && rewardRule.trim()
                          ? [`--reward ${JSON.stringify(rewardRule.trim())}`]
                          : []),
                      ];
                  void navigator.clipboard?.writeText(parts.join(" "));
                  setCopiedKey("cli");
                  window.setTimeout(() => setCopiedKey(null), 1800);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-black/12 bg-white px-2.5 py-1 font-medium text-[#141413] hover:bg-black/5 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
              >
                {copiedKey === "cli" ? (
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedKey === "cli" ? "Copied CLI" : "Copy CLI Command"}
              </button>
            </div>
          </div>

          {/* Held-Out Automatic Before vs After Samples */}
          {comparisons.length > 0 && (
            <div className="space-y-2 border-t border-black/8 pt-3 dark:border-white/10">
              <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Automatic Held-Out Validation Samples (Never Seen During Training)
              </div>
              <div className="grid w-full grid-cols-1 gap-3 lg:grid-cols-3">
                {comparisons.map((c, idx) => (
                  <div
                    key={`cmp-${idx}`}
                    className="flex min-w-0 flex-col gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-3 text-xs dark:border-white/10 dark:bg-[#141413]"
                  >
                    <div className="font-medium text-[#141413] dark:text-[#F4F3EE]">
                      Prompt: <span className="font-mono font-normal">{c.prompt}</span>
                    </div>
                    <div className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      Expected: <span className="font-mono">{c.expected}</span>
                    </div>
                    <div className="rounded-lg border border-black/8 bg-white p-2 dark:border-white/10 dark:bg-[#1A1917]">
                      <div className="text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
                        Base Model (Before)
                      </div>
                      <div className="mt-0.5 break-words font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                        {c.baseOutput || "(empty)"}
                      </div>
                    </div>
                    <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-2">
                      <div className="text-[10px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-300">
                        Fine-Tuned (After)
                      </div>
                      <div className="mt-0.5 break-words font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                        {c.tunedOutput || "(empty)"}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
