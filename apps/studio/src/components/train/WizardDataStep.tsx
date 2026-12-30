import type { Dispatch, RefObject, SetStateAction } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Loader2,
  Sparkles,
  Upload,
} from "lucide-react";
import { previewTrainDataset, type DatasetPreviewResponse } from "../../trainApi";
import { DatasetTableInspector } from "./DatasetTableInspector";
import type { ComputeMode } from "./SmartPlanBanner";
import { TraceImportPanel } from "./TraceImportPanel";
import {
  HF_EXAMPLE_DATASETS,
  HelpTip,
  SAMPLE_ASR_JSONL,
  SAMPLE_CSV,
  SAMPLE_DPO_JSONL,
  SAMPLE_GRPO_JSONL,
  SAMPLE_RERANKER_JSONL,
} from "./wizardShared";

export interface WizardDataStepProps {
  dataMode: "inline" | "hf" | "path" | "synth" | "traces";
  setDataMode: Dispatch<SetStateAction<"inline" | "hf" | "path" | "synth" | "traces">>;
  inlineFormat: "jsonl" | "csv" | "tsv" | "md" | "txt";
  setInlineFormat: Dispatch<SetStateAction<"jsonl" | "csv" | "tsv" | "md" | "txt">>;
  inlineData: string;
  setInlineData: Dispatch<SetStateAction<string>>;
  dataPathInput: string;
  setDataPathInput: Dispatch<SetStateAction<string>>;
  synthIdea: string;
  setSynthIdea: Dispatch<SetStateAction<string>>;
  synthCount: number;
  setSynthCount: Dispatch<SetStateAction<number>>;
  synthApiBase: string;
  setSynthApiBase: Dispatch<SetStateAction<string>>;
  synthApiKey: string;
  setSynthApiKey: Dispatch<SetStateAction<string>>;
  synthBusy: boolean;
  rewardRule: string;
  setRewardRule: Dispatch<SetStateAction<string>>;
  preview: DatasetPreviewResponse | null;
  setPreview: Dispatch<SetStateAction<DatasetPreviewResponse | null>>;
  previewBusy: boolean;
  setPreviewBusy: Dispatch<SetStateAction<boolean>>;
  evalLeakagePath: string;
  setEvalLeakagePath: Dispatch<SetStateAction<string>>;
  cleanBusy: boolean;
  systemPrompt: string;
  setSystemPrompt: Dispatch<SetStateAction<string>>;
  wizardTrack: "auto" | "asr" | "reranker";
  setWizardTrack: Dispatch<SetStateAction<"auto" | "asr" | "reranker">>;
  setComputeMode: Dispatch<SetStateAction<ComputeMode>>;
  model: string;
  rerankerMaxSeqLen: number;
  fileInputRef: RefObject<HTMLInputElement | null>;
  handleFilePick: (file: File) => Promise<void>;
  handleSynth: () => Promise<void>;
  handleCleanInline: () => Promise<void>;
  runPreview: () => Promise<void>;
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}

export function WizardDataStep(p: WizardDataStepProps) {
  const {
    dataMode, setDataMode, inlineFormat, setInlineFormat, inlineData, setInlineData,
    dataPathInput, setDataPathInput, synthIdea, setSynthIdea, synthCount, setSynthCount,
    synthApiBase, setSynthApiBase, synthApiKey, setSynthApiKey, synthBusy,
    rewardRule, setRewardRule, preview, setPreview, previewBusy, setPreviewBusy, evalLeakagePath,
    setEvalLeakagePath, cleanBusy, systemPrompt, setSystemPrompt, wizardTrack, setWizardTrack,
    setComputeMode, model, rerankerMaxSeqLen,
    fileInputRef, handleFilePick, handleSynth, handleCleanInline, runPreview,
    onNotice, onError,
  } = p;
  return (
    <>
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

    </>
  );
}
