import type { Dispatch, SetStateAction } from "react";
import {
  ArrowRight,
  Check,
  CloudUpload,
  Copy,
  ExternalLink,
  Loader2,
  MessageSquare,
  Rocket,
  Sparkles,
} from "lucide-react";
import type {
  BeforeAfterSample,
  CompareJobResponse,
  DatasetPreviewResponse,
  MergeAdapterResponse,
  MountedChatTurn,
  PushHubReport,
  SmartPlanResponse,
  SubmodulePolicy,
  TrainJobInfo,
} from "../../trainApi";
import { ArtifactVerificationBadge } from "./ArtifactVerificationBadge";
import type { DeploymentGoal } from "./SmartPlanBanner";
import { TaskEvalGateCard } from "./TaskEvalGateCard";

export interface WizardPublishStepProps {
  activeJob: TrainJobInfo | null;
  activeJobModelDir?: string;
  comparisons: BeforeAfterSample[];
  testPrompt: string;
  setTestPrompt: Dispatch<SetStateAction<string>>;
  comparing: boolean;
  liveCompare: CompareJobResponse | null;
  mounting: boolean;
  mountedLive: boolean;
  mountedName: string | null;
  adapterName: string;
  setAdapterName: Dispatch<SetStateAction<string>>;
  chatHistory: Array<MountedChatTurn & { latencyMs?: number; usingAdapter?: boolean }>;
  setChatHistory: Dispatch<SetStateAction<Array<MountedChatTurn & { latencyMs?: number; usingAdapter?: boolean }>>>;
  chatInput: string;
  setChatInput: Dispatch<SetStateAction<string>>;
  chatUseAdapter: boolean;
  setChatUseAdapter: Dispatch<SetStateAction<boolean>>;
  chatBusy: boolean;
  mergeOutDir: string;
  setMergeOutDir: Dispatch<SetStateAction<string>>;
  merging: boolean;
  mergeReport: MergeAdapterResponse | null;
  hfRepoId: string;
  setHfRepoId: Dispatch<SetStateAction<string>>;
  hfPrivate: boolean;
  setHfPrivate: Dispatch<SetStateAction<boolean>>;
  hfTokenInput: string;
  setHfTokenInput: Dispatch<SetStateAction<string>>;
  hfTokenConfigured: boolean;
  pushing: boolean;
  pushReport: PushHubReport | null;
  copiedKey: string | null;
  setCopiedKey: Dispatch<SetStateAction<string | null>>;
  dataMode: "inline" | "hf" | "path" | "synth" | "traces";
  inlineFormat: "jsonl" | "csv" | "tsv" | "md" | "txt";
  model: string;
  initAdapterPath: string;
  dataPathInput: string;
  evalLeakagePath: string;
  rewardRule: string;
  targetsOverride: "all" | "attn" | "mlp";
  neftuneAlpha: number;
  systemPrompt: string;
  setSystemPrompt: Dispatch<SetStateAction<string>>;
  preview: DatasetPreviewResponse | null;
  deployment: DeploymentGoal;
  useDistill: boolean;
  teacherModel: string;
  teacherCache: string;
  smartPlan: SmartPlanResponse | null;
  wizardTrack: "auto" | "asr" | "reranker";
  asrArch: "auto" | "aut-asr" | "cohere";
  asrEncoderPolicy: SubmodulePolicy;
  asrProjectorPolicy: SubmodulePolicy;
  asrLlmPolicy: SubmodulePolicy;
  asrKlCoef: number;
  rerankerNumLayers: string;
  rerankerQatBits: "" | "4" | "8";
  rerankerTeacherKl: number;
  rerankerBaseWeight: number;
  rerankerMaxSeqLen: number;
  handleCompare: () => Promise<void>;
  handleMount: (jobId: string) => Promise<void>;
  handleUnmount: () => Promise<void>;
  handleSendChat: () => Promise<void>;
  handleMerge: (job: TrainJobInfo) => Promise<void>;
  handlePush: (dir: string) => Promise<void>;
  onOpenChat?: (modelId?: string) => void;
  onError: (msg: string | null) => void;
}

export function WizardPublishStep(p: WizardPublishStepProps) {
  const {
    activeJob, activeJobModelDir, comparisons, testPrompt, setTestPrompt, comparing, liveCompare,
    mounting, mountedLive, mountedName, adapterName, setAdapterName, chatHistory, setChatHistory,
    chatInput, setChatInput, chatUseAdapter, setChatUseAdapter, chatBusy, mergeOutDir,
    setMergeOutDir, merging, mergeReport, hfRepoId, setHfRepoId, hfPrivate, setHfPrivate,
    hfTokenInput, setHfTokenInput, hfTokenConfigured, pushing, pushReport, copiedKey, setCopiedKey,
    dataMode, inlineFormat, model, initAdapterPath, dataPathInput, evalLeakagePath, rewardRule,
    targetsOverride, neftuneAlpha, systemPrompt, setSystemPrompt, preview, deployment, useDistill,
    teacherModel, teacherCache, smartPlan,
    wizardTrack, asrArch, asrEncoderPolicy, asrProjectorPolicy, asrLlmPolicy, asrKlCoef,
    rerankerNumLayers, rerankerQatBits, rerankerTeacherKl, rerankerBaseWeight, rerankerMaxSeqLen,
    handleCompare, handleMount, handleUnmount, handleSendChat, handleMerge, handlePush,
    onOpenChat, onError,
  } = p;
  void deployment;
  void useDistill;
  void teacherModel;
  void teacherCache;
  void smartPlan;
  void wizardTrack;
  void asrArch;
  void asrEncoderPolicy;
  void asrProjectorPolicy;
  void asrLlmPolicy;
  void asrKlCoef;
  void rerankerNumLayers;
  void rerankerQatBits;
  void rerankerTeacherKl;
  void rerankerBaseWeight;
  void rerankerMaxSeqLen;
  return (
    <>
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
    </>
  );
}
