import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  type Fp8StepTelemetry,
  type MergeAdapterResponse,
  type MountedChatTurn,
  type PushHubReport,
  type SmartPlanResponse,
  type SubmodulePolicy,
  type TrainJobInfo,
  type TrainPrecisionMode,
  type TrainPresetInfo,
  type WorkerTaskRecord,
} from "../trainApi";
import type { PromotedTrainDataset } from "../pages/DecidePage";
import {
  estimateModelParams,
  type ComputeMode,
  type DeploymentGoal,
} from "./train/SmartPlanBanner";
import { WizardDataStep } from "./train/WizardDataStep";
import { WizardGuideHeader } from "./train/WizardGuideHeader";
import { WizardModelStep } from "./train/WizardModelStep";
import { WizardMonitorStep } from "./train/WizardMonitorStep";
import { WizardPublishStep } from "./train/WizardPublishStep";
import {
  buildPlainDiagnosis,
  SAMPLE_CSV,
  type LossPoint,
} from "./train/wizardShared";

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
  const [trainPrecision, setTrainPrecision] = useState<TrainPrecisionMode>("q4");
  const [liveFp8Telemetry, setLiveFp8Telemetry] = useState<Fp8StepTelemetry | null>(null);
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
        if (ev.fp8 && typeof ev.fp8 === "object") {
          setLiveFp8Telemetry(ev.fp8 as Fp8StepTelemetry);
        }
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
      setLiveFp8Telemetry(null);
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
        precision: trainPrecision,
        ...(trainPrecision === "fp8" || rec?.fp8 ? { fp8: true } : {}),
        varlenPacking: true,
        ...(preview?.detectedKind === "grpo" && rewardRule.trim()
          ? { reward: rewardRule.trim() }
          : {}),
        ...(trainPrecision !== "fp8" && quantOverride ? { quant: quantOverride } : {}),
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
      <WizardGuideHeader
        activeStep={activeStep}
        showGlossary={showGlossary}
        setShowGlossary={setShowGlossary}
      />

      {/* Main 12-Col Grid: Left 6 = Step 1 & Step 2 Setup; Right 6 = Step 3 Live Monitor */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex min-w-0 flex-col gap-4 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-6 dark:border-white/10 dark:bg-[#1A1917]">
          <WizardDataStep
            dataMode={dataMode}
            setDataMode={setDataMode}
            inlineFormat={inlineFormat}
            setInlineFormat={setInlineFormat}
            inlineData={inlineData}
            setInlineData={setInlineData}
            dataPathInput={dataPathInput}
            setDataPathInput={setDataPathInput}
            synthIdea={synthIdea}
            setSynthIdea={setSynthIdea}
            synthCount={synthCount}
            setSynthCount={setSynthCount}
            synthApiBase={synthApiBase}
            setSynthApiBase={setSynthApiBase}
            synthApiKey={synthApiKey}
            setSynthApiKey={setSynthApiKey}
            synthBusy={synthBusy}
            rewardRule={rewardRule}
            setRewardRule={setRewardRule}
            preview={preview}
            setPreview={setPreview}
            previewBusy={previewBusy}
            setPreviewBusy={setPreviewBusy}
            evalLeakagePath={evalLeakagePath}
            setEvalLeakagePath={setEvalLeakagePath}
            cleanBusy={cleanBusy}
            systemPrompt={systemPrompt}
            setSystemPrompt={setSystemPrompt}
            wizardTrack={wizardTrack}
            setWizardTrack={setWizardTrack}
            setComputeMode={setComputeMode}
            model={model}
            rerankerMaxSeqLen={rerankerMaxSeqLen}
            fileInputRef={fileInputRef}
            handleFilePick={handleFilePick}
            handleSynth={handleSynth}
            handleCleanInline={handleCleanInline}
            runPreview={runPreview}
            onNotice={onNotice}
            onError={onError}
          />
          <WizardModelStep
            presets={presets}
            useCustomModel={useCustomModel}
            setUseCustomModel={setUseCustomModel}
            model={model}
            setModel={setModel}
            outDir={outDir}
            setOutDir={setOutDir}
            deployment={deployment}
            setDeployment={setDeployment}
            useDistill={useDistill}
            setUseDistill={setUseDistill}
            teacherModel={teacherModel}
            setTeacherModel={setTeacherModel}
            teacherCache={teacherCache}
            setTeacherCache={setTeacherCache}
            localVramGib={localVramGib}
            setLocalVramGib={setLocalVramGib}
            computeMode={computeMode}
            setComputeMode={setComputeMode}
            smartPlan={smartPlan}
            setSmartPlan={setSmartPlan}
            showOverrides={showOverrides}
            setShowOverrides={setShowOverrides}
            quantOverride={quantOverride}
            setQuantOverride={setQuantOverride}
            trainPrecision={trainPrecision}
            setTrainPrecision={setTrainPrecision}
            epochsOverride={epochsOverride}
            setEpochsOverride={setEpochsOverride}
            rankOverride={rankOverride}
            setRankOverride={setRankOverride}
            lrOverride={lrOverride}
            setLrOverride={setLrOverride}
            targetsOverride={targetsOverride}
            setTargetsOverride={setTargetsOverride}
            neftuneAlpha={neftuneAlpha}
            setNeftuneAlpha={setNeftuneAlpha}
            initAdapterPath={initAdapterPath}
            setInitAdapterPath={setInitAdapterPath}
            wizardTrack={wizardTrack}
            setWizardTrack={setWizardTrack}
            asrArch={asrArch}
            setAsrArch={setAsrArch}
            asrEncoderPolicy={asrEncoderPolicy}
            setAsrEncoderPolicy={setAsrEncoderPolicy}
            asrProjectorPolicy={asrProjectorPolicy}
            setAsrProjectorPolicy={setAsrProjectorPolicy}
            asrLlmPolicy={asrLlmPolicy}
            setAsrLlmPolicy={setAsrLlmPolicy}
            asrKlCoef={asrKlCoef}
            setAsrKlCoef={setAsrKlCoef}
            rerankerNumLayers={rerankerNumLayers}
            setRerankerNumLayers={setRerankerNumLayers}
            rerankerQatBits={rerankerQatBits}
            setRerankerQatBits={setRerankerQatBits}
            rerankerTeacherKl={rerankerTeacherKl}
            setRerankerTeacherKl={setRerankerTeacherKl}
            rerankerBaseWeight={rerankerBaseWeight}
            setRerankerBaseWeight={setRerankerBaseWeight}
            rerankerMaxSeqLen={rerankerMaxSeqLen}
            setRerankerMaxSeqLen={setRerankerMaxSeqLen}
            dataMode={dataMode}
            inlineFormat={inlineFormat}
            inlineData={inlineData}
            dataPathInput={dataPathInput}
            advisorDatasetKind={advisorDatasetKind}
            estimatedModelParams={estimatedModelParams}
            estimatedRowCount={estimatedRowCount}
            onlineWorkersCount={onlineWorkersCount}
            submitting={submitting}
            handleApplySmartPlan={handleApplySmartPlan}
            handleStart={handleStart}
            onNotice={onNotice}
            onError={onError}
          />
        </div>

        <WizardMonitorStep
          activeJob={activeJob}
          liveFp8Telemetry={liveFp8Telemetry}
          queuedTask={queuedTask}
          lossPoints={lossPoints}
          diagnosis={diagnosis}
          pauseBusy={pauseBusy}
          handleTogglePause={handleTogglePause}
          handleCancelOrDelete={handleCancelOrDelete}
          onOpenWorkers={onOpenWorkers}
        />
      </div>

      <WizardPublishStep
        activeJob={activeJob}
        activeJobModelDir={activeJobModelDir}
        comparisons={comparisons}
        testPrompt={testPrompt}
        setTestPrompt={setTestPrompt}
        comparing={comparing}
        liveCompare={liveCompare}
        mounting={mounting}
        mountedLive={mountedLive}
        mountedName={mountedName}
        adapterName={adapterName}
        setAdapterName={setAdapterName}
        chatHistory={chatHistory}
        setChatHistory={setChatHistory}
        chatInput={chatInput}
        setChatInput={setChatInput}
        chatUseAdapter={chatUseAdapter}
        setChatUseAdapter={setChatUseAdapter}
        chatBusy={chatBusy}
        mergeOutDir={mergeOutDir}
        setMergeOutDir={setMergeOutDir}
        merging={merging}
        mergeReport={mergeReport}
        hfRepoId={hfRepoId}
        setHfRepoId={setHfRepoId}
        hfPrivate={hfPrivate}
        setHfPrivate={setHfPrivate}
        hfTokenInput={hfTokenInput}
        setHfTokenInput={setHfTokenInput}
        hfTokenConfigured={hfTokenConfigured}
        pushing={pushing}
        pushReport={pushReport}
        copiedKey={copiedKey}
        setCopiedKey={setCopiedKey}
        dataMode={dataMode}
        inlineFormat={inlineFormat}
        model={model}
        initAdapterPath={initAdapterPath}
        dataPathInput={dataPathInput}
        evalLeakagePath={evalLeakagePath}
        rewardRule={rewardRule}
        targetsOverride={targetsOverride}
        neftuneAlpha={neftuneAlpha}
        systemPrompt={systemPrompt}
        setSystemPrompt={setSystemPrompt}
        preview={preview}
        deployment={deployment}
        useDistill={useDistill}
        teacherModel={teacherModel}
        teacherCache={teacherCache}
        smartPlan={smartPlan}
        wizardTrack={wizardTrack}
        asrArch={asrArch}
        asrEncoderPolicy={asrEncoderPolicy}
        asrProjectorPolicy={asrProjectorPolicy}
        asrLlmPolicy={asrLlmPolicy}
        asrKlCoef={asrKlCoef}
        rerankerNumLayers={rerankerNumLayers}
        rerankerQatBits={rerankerQatBits}
        rerankerTeacherKl={rerankerTeacherKl}
        rerankerBaseWeight={rerankerBaseWeight}
        rerankerMaxSeqLen={rerankerMaxSeqLen}
        handleCompare={handleCompare}
        handleMount={handleMount}
        handleUnmount={handleUnmount}
        handleSendChat={handleSendChat}
        handleMerge={handleMerge}
        handlePush={handlePush}
        onOpenChat={onOpenChat}
        onError={onError}
      />
    </div>
  );
}
