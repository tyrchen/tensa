import { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  Cpu,
  Loader2,
  Plus,
  RefreshCw,
  Server,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import {
  buildTrainRecipeV2,
  enqueueWorkerTask,
  fetchWorkerStatus,
  verifyTrainArtifact,
  type SubmodulePolicy,
  type WorkerInfo,
  type WorkerTaskRecord,
} from "../../trainApi";

function formatAge(unixSecs: number, nowSecs: number): string {
  const diff = Math.max(0, nowSecs - unixSecs);
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  return `${Math.floor(diff / 3600)}h ago`;
}

function statusPillClass(status: string): string {
  switch (status) {
    case "completed":
      return "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300";
    case "leased":
      return "bg-[#D97757]/15 text-[#D97757]";
    case "parked":
      return "bg-amber-500/15 text-amber-700 dark:text-amber-300";
    case "failed":
      return "bg-red-500/15 text-red-700 dark:text-red-300";
    default:
      return "bg-black/8 text-[#4A4945] dark:bg-white/10 dark:text-[#C5C3BB]";
  }
}

type WorkerMethod =
  | "sft_lora"
  | "full_ft"
  | "full_qat"
  | "distill"
  | "dpo"
  | "grpo"
  | "asr"
  | "reranker";

const SUBMODULE_POLICIES: SubmodulePolicy[] = ["freeze", "lora", "dora", "qat", "full"];

export function WorkerQueuePanel({
  onNotice,
  onError,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}) {
  const [workers, setWorkers] = useState<WorkerInfo[]>([]);
  const [tasks, setTasks] = useState<WorkerTaskRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [nowSecs, setNowSecs] = useState(() => Math.floor(Date.now() / 1000));
  const [copied, setCopied] = useState(false);

  // Quick Enqueue form
  const [method, setMethod] = useState<WorkerMethod>("sft_lora");
  const [model, setModel] = useState("qwen3-1.7b");
  const [data, setData] = useState("./datasets/train.jsonl");
  const [out, setOut] = useState("./artifacts/worker_run");
  const [minVramGib, setMinVramGib] = useState(16);
  const [teacher, setTeacher] = useState("");
  const [asrArch, setAsrArch] = useState<"auto" | "aut-asr" | "cohere">("auto");
  const [encoderPolicy, setEncoderPolicy] = useState<SubmodulePolicy>("lora");
  const [projectorPolicy, setProjectorPolicy] = useState<SubmodulePolicy>("full");
  const [llmPolicy, setLlmPolicy] = useState<SubmodulePolicy>("lora");
  const [asrKlCoef, setAsrKlCoef] = useState(0.1);
  const [rerankerLayers, setRerankerLayers] = useState("6");
  const [rerankerQatBits, setRerankerQatBits] = useState<"" | "4" | "8">("");
  const [rerankerTeacherKl, setRerankerTeacherKl] = useState(0.2);
  const [rerankerBaseWeight, setRerankerBaseWeight] = useState(0.0);
  const [submitting, setSubmitting] = useState(false);
  const [verifyingId, setVerifyingId] = useState<string | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const refresh = useCallback(
    async (silent = false) => {
      if (!silent) setLoading(true);
      try {
        const res = await fetchWorkerStatus();
        if (!mountedRef.current) return;
        setWorkers(res.workers);
        setTasks(
          [...res.tasks].sort((a, b) => (b.createdUnixSecs ?? 0) - (a.createdUnixSecs ?? 0)),
        );
        setNowSecs(Math.floor(Date.now() / 1000));
      } catch (e) {
        if (!silent && mountedRef.current) {
          onError(e instanceof Error ? e.message : String(e));
        }
      } finally {
        if (!silent && mountedRef.current) setLoading(false);
      }
    },
    [onError],
  );

  useEffect(() => {
    void refresh(false);
    const id = window.setInterval(() => {
      void refresh(true);
    }, 4000);
    return () => window.clearInterval(id);
  }, [refresh]);

  const handleEnqueue = async () => {
    if (!model.trim() || !data.trim() || !out.trim()) return;
    if (method === "distill" && !teacher.trim()) {
      onError("Distillation tasks require a teacher model or offline Top-K cache path.");
      return;
    }
    onError(null);
    onNotice(null);
    setSubmitting(true);
    try {
      const teacherTrimmed = teacher.trim();
      const isOfflineCache =
        teacherTrimmed.endsWith(".safetensors") ||
        teacherTrimmed.endsWith(".jsonl") ||
        teacherTrimmed.endsWith(".bin");
      const parsedLayers = rerankerLayers.trim() ? Number(rerankerLayers) : undefined;
      const recipe = buildTrainRecipeV2({
        method,
        model: model.trim(),
        modelFamily: method === "asr" ? asrArch : undefined,
        data: data.trim(),
        out: out.trim(),
        qatBits:
          method === "full_qat"
            ? 4
            : method === "reranker" && rerankerQatBits
              ? Number(rerankerQatBits)
              : undefined,
        submodules:
          method === "asr"
            ? {
                audio_tower: encoderPolicy,
                projector: projectorPolicy,
                llm: llmPolicy,
              }
            : undefined,
        klCoef: method === "asr" ? asrKlCoef : undefined,
        numLayers:
          method === "reranker" && parsedLayers && Number.isFinite(parsedLayers) && parsedLayers > 0
            ? parsedLayers
            : undefined,
        teacherKlWeight: method === "reranker" ? rerankerTeacherKl : undefined,
        baseScoreWeight: method === "reranker" ? rerankerBaseWeight : undefined,
        teacherSource: method === "distill" ? teacherTrimmed : undefined,
        teacherOfflineCache: method === "distill" ? isOfflineCache : undefined,
      });
      const task = await enqueueWorkerTask({
        method,
        model: model.trim(),
        data: data.trim(),
        out: out.trim(),
        minVramGib,
        recipe,
      });
      onNotice(
        `Queued single-GPU worker task ${task.taskId} (${task.method} · >=${task.minVramGib} GiB).`,
      );
      await refresh(true);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const handleVerifyTask = async (task: WorkerTaskRecord) => {
    onError(null);
    onNotice(null);
    setVerifyingId(task.taskId);
    try {
      const rep = await verifyTrainArtifact({ artifactDir: task.out, strict: false });
      onNotice(
        `Artifact ${task.out} verified: ${rep.filesChecked} files checked${rep.probeVerified ? " · probe matched" : ""}.`,
      );
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setVerifyingId(null);
    }
  };

  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8420";
  const workerCmd = `tensa train worker --server ${origin}`;
  const onlineWorkers = workers.filter((w) => nowSecs - w.lastSeenUnixSecs <= 180);
  const totalVram = onlineWorkers.reduce((acc, w) => acc + w.vramGib, 0);
  const activeCount = tasks.filter(
    (t) => t.status === "pending" || t.status === "leased" || t.status === "parked",
  ).length;

  return (
    <div className="w-full min-w-0 space-y-5">
      {/* Top KPI Summary Strip */}
      <div className="grid w-full grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[11px] font-medium text-[#7D7B74]">Online Single-GPU Workers</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-[#141413] dark:text-[#F4F3EE]">
              {onlineWorkers.length}
            </span>
            <span className="text-xs text-[#6B6A64]">/ {workers.length} registered</span>
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[11px] font-medium text-[#7D7B74]">Available Fleet VRAM</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-emerald-600 dark:text-emerald-400">
            {totalVram} GiB
          </div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[11px] font-medium text-[#7D7B74]">Queued / Active / Parked</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-[#D97757]">{activeCount}</div>
        </div>
        <div className="rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="text-[11px] font-medium text-[#7D7B74]">Pull-Based Lease Protocol</div>
          <div className="mt-1 text-xs leading-relaxed text-[#4A4945] dark:text-[#C5C3BB]">
            Zero DB creds on GPU hosts · automatic lease reclaim + spot preemption{" "}
            <code className="font-mono">/park</code>
          </div>
        </div>
      </div>

      {/* Connect a Remote Single-GPU Worker */}
      <div className="flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#D97757]/25 bg-[#FFF9F6] px-4 py-3 text-xs dark:bg-[#231B17]">
        <div className="flex min-w-0 flex-1 items-center gap-2.5">
          <Terminal className="h-4 w-4 shrink-0 text-[#D97757]" />
          <div className="min-w-0 flex-1">
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Attach any single-GPU machine (Mac, Linux CUDA, SSH, or Colab)
            </div>
            <div className="mt-0.5 truncate font-mono text-[11px] text-[#5C5B55] dark:text-[#C5C3BB]">
              {workerCmd}
            </div>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              void navigator.clipboard?.writeText(workerCmd);
              setCopied(true);
              window.setTimeout(() => setCopied(false), 1800);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#C96848]"
          >
            {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "Copied" : "Copy Worker Command"}
          </button>
          <button
            type="button"
            disabled={loading}
            onClick={() => void refresh()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-white px-3 py-1.5 text-xs font-medium text-[#141413] hover:bg-black/5 dark:border-white/12 dark:bg-[#1A1917] dark:text-[#F4F3EE]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Main Grid: Enqueue Form (5 cols) + Registered Workers (7 cols) */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <Plus className="h-4 w-4 text-[#D97757]" />
            Enqueue Single-GPU Training Task
          </h2>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Method</span>
              <select
                value={method}
                onChange={(e) => setMethod(e.target.value as WorkerMethod)}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 text-xs dark:border-white/12 dark:bg-[#141413]"
              >
                <option value="sft_lora">QLoRA SFT</option>
                <option value="full_ft">Full-FT BF16</option>
                <option value="full_qat">Full-FT + Group-STE QAT</option>
                <option value="distill">1 MiB Distillation</option>
                <option value="dpo">DPO Alignment</option>
                <option value="grpo">GRPO Rule-RL</option>
                <option value="asr">Speech ASR (AuT / Qwen3-ASR / Cohere)</option>
                <option value="reranker">Cross-Encoder Listwise Reranker</option>
              </select>
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Min VRAM Required (GiB)
              </span>
              <input
                type="number"
                min={4}
                max={192}
                value={minVramGib}
                onChange={(e) => setMinVramGib(Math.max(4, Number(e.target.value) || 8))}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
          </div>
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              Base Model (Preset, HF Repo, or Local Path)
            </span>
            <input
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
          </label>
          <div className="grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Dataset Path / URI</span>
              <input
                value={data}
                onChange={(e) => setData(e.target.value)}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Output Artifact Dir</span>
              <input
                value={out}
                onChange={(e) => setOut(e.target.value)}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
          </div>
          {method === "distill" && (
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Teacher Model or Offline Top-K Cache
              </span>
              <input
                value={teacher}
                onChange={(e) => setTeacher(e.target.value)}
                placeholder="Qwen/Qwen3-8B or ./teacher_topk.bin"
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
          )}
          {method === "asr" && (
            <div className="grid grid-cols-2 gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">ASR Arch</span>
                <select
                  value={asrArch}
                  onChange={(e) => setAsrArch(e.target.value as "auto" | "aut-asr" | "cohere")}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                >
                  <option value="auto">Auto (config.json)</option>
                  <option value="aut-asr">AuT / Qwen3-ASR</option>
                  <option value="cohere">Cohere Transcribe</option>
                </select>
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">KL Anchor</span>
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={5}
                  value={asrKlCoef}
                  onChange={(e) => setAsrKlCoef(Math.max(0, Number(e.target.value) || 0))}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Encoder</span>
                <select
                  value={encoderPolicy}
                  onChange={(e) => setEncoderPolicy(e.target.value as SubmodulePolicy)}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                >
                  {SUBMODULE_POLICIES.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Projector</span>
                <select
                  value={projectorPolicy}
                  onChange={(e) => setProjectorPolicy(e.target.value as SubmodulePolicy)}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                >
                  {SUBMODULE_POLICIES.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </label>
              <label className="col-span-2 flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">LLM Submodule</span>
                <select
                  value={llmPolicy}
                  onChange={(e) => setLlmPolicy(e.target.value as SubmodulePolicy)}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                >
                  {SUBMODULE_POLICIES.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          )}
          {method === "reranker" && (
            <div className="grid grid-cols-2 gap-2 rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 text-xs dark:border-white/10 dark:bg-[#141413]">
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Encoder Layers
                </span>
                <input
                  value={rerankerLayers}
                  onChange={(e) => setRerankerLayers(e.target.value)}
                  placeholder="6 (blank = all)"
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Group-STE QAT
                </span>
                <select
                  value={rerankerQatBits}
                  onChange={(e) => setRerankerQatBits(e.target.value as "" | "4" | "8")}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 text-xs dark:border-white/12 dark:bg-[#1A1917]"
                >
                  <option value="">Off (BF16)</option>
                  <option value="4">4-bit (MLX Affine)</option>
                  <option value="8">8-bit (MLX Affine)</option>
                </select>
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Teacher KL Coef
                </span>
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={5}
                  value={rerankerTeacherKl}
                  onChange={(e) => setRerankerTeacherKl(Math.max(0, Number(e.target.value) || 0))}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Base Score Weight
                </span>
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={5}
                  value={rerankerBaseWeight}
                  onChange={(e) => setRerankerBaseWeight(Math.max(0, Number(e.target.value) || 0))}
                  className="rounded-lg border border-black/10 bg-white px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#1A1917]"
                />
              </label>
            </div>
          )}
          <button
            type="button"
            disabled={submitting || !model.trim() || !data.trim() || !out.trim()}
            onClick={() => void handleEnqueue()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white hover:bg-[#C96848] disabled:opacity-50"
          >
            {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Server className="h-3.5 w-3.5" />}
            {submitting ? "Enqueuing..." : "Enqueue to Single-GPU Worker Pool"}
          </button>
        </div>

        {/* Registered Workers Table */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Cpu className="h-4 w-4 text-emerald-600" />
              Registered Single-GPU Workers ({workers.length})
            </h2>
            <span className="font-mono text-[11px] text-[#7D7B74]">GET /v1/train/worker/status</span>
          </div>
          {workers.length === 0 ? (
            <div className="flex flex-1 items-center justify-center rounded-xl border border-dashed border-black/10 p-6 text-center text-xs text-[#7D7B74] dark:border-white/10">
              No workers registered yet. Run the worker command above on any CUDA or Apple Silicon
              host to start leasing queued jobs automatically.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-black/8 text-[11px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                    <th className="py-2 pr-3">Worker ID</th>
                    <th className="py-2 pr-3">Device</th>
                    <th className="py-2 pr-3">VRAM</th>
                    <th className="py-2 pr-3">Last Heartbeat</th>
                    <th className="py-2">State</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-black/6 dark:divide-white/8">
                  {workers.map((w) => {
                    const online = nowSecs - w.lastSeenUnixSecs <= 180;
                    return (
                      <tr key={w.workerId}>
                        <td className="py-2 pr-3 font-mono text-[11px] font-medium text-[#141413] dark:text-[#F4F3EE]">
                          {w.workerId}
                        </td>
                        <td className="py-2 pr-3 text-[#4A4945] dark:text-[#C5C3BB]">{w.device}</td>
                        <td className="py-2 pr-3 font-mono text-[11px] font-semibold">
                          {w.vramGib} GiB
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px] text-[#7D7B74]">
                          {formatAge(w.lastSeenUnixSecs, nowSecs)}
                        </td>
                        <td className="py-2">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                              online
                                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                : "bg-black/8 text-[#6B6A64] dark:bg-white/10"
                            }`}
                          >
                            {online ? "online" : "stale"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Full-Width Worker Task Queue */}
      <div className="w-full min-w-0 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <Server className="h-4 w-4 text-[#D97757]" />
            Worker Task Queue ({tasks.length})
          </h2>
          <span className="text-[11px] text-[#7D7B74]">
            Expired leases automatically return to pending · parked spot jobs resume from checkpoint
          </span>
        </div>
        {tasks.length === 0 ? (
          <p className="text-xs text-[#7D7B74]">
            Queue is empty. Enqueue a task above or select <strong>Remote Worker Queue</strong> in
            Guided Fine-Tuning Step 2.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-black/8 text-[11px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                  <th className="py-2 pr-3">Task ID</th>
                  <th className="py-2 pr-3">Method</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Min VRAM</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Worker</th>
                  <th className="py-2 pr-3">Step / Loss</th>
                  <th className="py-2 pr-3">Output / Checkpoint</th>
                  <th className="py-2">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/6 dark:divide-white/8">
                {tasks.map((t) => (
                  <tr key={t.taskId}>
                    <td className="py-2 pr-3 font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                      {t.taskId}
                    </td>
                    <td className="py-2 pr-3 font-mono text-[11px] text-[#D97757]">{t.method}</td>
                    <td className="max-w-[160px] truncate py-2 pr-3 font-mono text-[11px]">
                      {t.model}
                    </td>
                    <td className="py-2 pr-3 font-mono text-[11px]">{t.minVramGib} GiB</td>
                    <td className="py-2 pr-3">
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${statusPillClass(
                          t.status,
                        )}`}
                      >
                        {t.status}
                      </span>
                    </td>
                    <td className="py-2 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      {t.leasedBy ?? "—"}
                    </td>
                    <td className="py-2 pr-3 font-mono text-[11px]">
                      step {t.step}
                      {t.lastLoss !== undefined ? ` · loss ${t.lastLoss.toFixed(3)}` : ""}
                    </td>
                    <td className="max-w-[220px] truncate py-2 pr-3 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                      {t.checkpointDir ? `ckpt: ${t.checkpointDir}` : t.out}
                      {t.error ? ` · err: ${t.error}` : ""}
                    </td>
                    <td className="py-2">
                      {t.status === "completed" ? (
                        <button
                          type="button"
                          disabled={verifyingId === t.taskId}
                          onClick={() => void handleVerifyTask(t)}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-700 hover:bg-emerald-500/20 disabled:opacity-50 dark:text-emerald-300"
                        >
                          {verifyingId === t.taskId ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <ShieldCheck className="h-3 w-3" />
                          )}
                          Verify
                        </button>
                      ) : (
                        <span className="text-[11px] text-[#9E9C94]">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
