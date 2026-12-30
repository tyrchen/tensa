import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Clock,
  Loader2,
  Play,
  RotateCcw,
  ShieldAlert,
  Terminal,
} from "lucide-react";
import { formatBytes } from "../../runtimeApi";
import {
  fetchScriptExamples,
  runPocketPyScript,
  type RunScriptResponse,
  type ScriptExampleTemplate,
} from "../../trainApi";

export function ScriptWorkbenchPanel({
  onError,
}: {
  onError: (msg: string | null) => void;
}) {
  const [examples, setExamples] = useState<ScriptExampleTemplate[]>([]);
  const [maxScriptBytes, setMaxScriptBytes] = useState<number>(256 * 1024);
  const [selectedId, setSelectedId] = useState<string>("");
  const [source, setSource] = useState<string>("");
  const [device, setDevice] = useState<"cpu" | "auto" | "metal" | "cuda">("cpu");
  const [timeoutMs, setTimeoutMs] = useState<number>(15000);
  const [maxVramMb, setMaxVramMb] = useState<number>(2048);
  const [running, setRunning] = useState<boolean>(false);
  const [result, setResult] = useState<RunScriptResponse | null>(null);

  const loadExamples = useCallback(async () => {
    try {
      const res = await fetchScriptExamples();
      setExamples(res.examples);
      setMaxScriptBytes(res.limits.maxScriptBytes);
      if (res.examples.length > 0) {
        setSelectedId((prev) => prev || res.examples[0].id);
        setSource((prev) => prev || res.examples[0].source);
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  }, [onError]);

  useEffect(() => {
    void loadExamples();
  }, [loadExamples]);

  const handleSelectExample = (ex: ScriptExampleTemplate) => {
    setSelectedId(ex.id);
    setSource(ex.source);
    setResult(null);
  };

  const handleRun = async () => {
    if (!source.trim()) {
      onError("Write or select a PocketPy script before running.");
      return;
    }
    setRunning(true);
    onError(null);
    try {
      const res = await runPocketPyScript({
        source,
        filename: `${selectedId || "studio_script"}.py`,
        device,
        timeoutMs,
        maxVramMb,
      });
      setResult(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  };

  const byteCount = new TextEncoder().encode(source).length;
  const metricEntries = result ? Object.entries(result.metrics) : [];

  return (
    <div className="w-full min-w-0 space-y-4">
      {/* Header + Template Selector */}
      <div className="w-full rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Terminal className="h-4 w-4 text-[#D97757]" />
              Embedded PocketPy (`tensa run`) Sandboxed Scripting Workbench
            </h2>
            <p className="mt-0.5 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              Zero-PyTorch embedded Python 3 runtime with native Tensa autograd, `@tensa.compile`
              JIT, isolated scratch sandbox, watchdog timeout, and PoolAllocator VRAM cap.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5">
              <span className="text-[#7D7B74]">Device</span>
              <select
                value={device}
                onChange={(e) =>
                  setDevice(e.target.value as "cpu" | "auto" | "metal" | "cuda")
                }
                className="rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              >
                <option value="cpu">cpu</option>
                <option value="auto">auto</option>
                <option value="metal">metal</option>
                <option value="cuda">cuda</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5">
              <span className="text-[#7D7B74]">Timeout (ms)</span>
              <input
                type="number"
                min={100}
                max={120000}
                step={500}
                value={timeoutMs}
                onChange={(e) => setTimeoutMs(Number(e.target.value) || 15000)}
                className="w-24 rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <label className="flex items-center gap-1.5">
              <span className="text-[#7D7B74]">Max VRAM (MiB)</span>
              <input
                type="number"
                min={0}
                max={65536}
                step={256}
                value={maxVramMb}
                onChange={(e) => setMaxVramMb(Number(e.target.value) || 0)}
                className="w-24 rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <button
              type="button"
              disabled={running}
              onClick={() => void handleRun()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
            >
              {running ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Run Script
            </button>
          </div>
        </div>

        {/* Template Selector Pills */}
        {examples.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {examples.map((ex) => (
              <button
                key={ex.id}
                type="button"
                onClick={() => handleSelectExample(ex)}
                className={`rounded-xl border px-3 py-1.5 text-left text-xs transition ${
                  selectedId === ex.id
                    ? "border-[#D97757] bg-[#D97757]/10 text-[#141413] dark:text-[#F4F3EE]"
                    : "border-black/8 bg-[#FAF9F5] text-[#6B6A64] hover:text-[#141413] dark:border-white/10 dark:bg-[#141413] dark:text-[#9E9C94]"
                }`}
              >
                <div className="font-semibold">{ex.title}</div>
                <div className="font-mono text-[10px] opacity-75">{ex.category}</div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Full-Width Split Editor & Console */}
      <div className="grid w-full grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Editor (7 cols) */}
        <div className="xl:col-span-7 min-w-0 space-y-2 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono font-semibold text-[#141413] dark:text-[#F4F3EE]">
              {selectedId || "studio_script"}.py
            </span>
            <div className="flex items-center gap-3 font-mono text-[11px] text-[#7D7B74]">
              <span>
                {formatBytes(byteCount)} / {formatBytes(maxScriptBytes)}
              </span>
              {selectedId && (
                <button
                  type="button"
                  onClick={() => {
                    const ex = examples.find((e) => e.id === selectedId);
                    if (ex) setSource(ex.source);
                  }}
                  className="inline-flex items-center gap-1 hover:text-[#141413] dark:hover:text-[#F4F3EE]"
                >
                  <RotateCcw className="h-3 w-3" />
                  Reset
                </button>
              )}
            </div>
          </div>
          <textarea
            value={source}
            onChange={(e) => setSource(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                void handleRun();
              }
            }}
            spellCheck={false}
            rows={20}
            className="w-full rounded-xl border border-black/10 bg-[#141413] p-3 font-mono text-xs leading-relaxed text-[#F4F3EE] focus:border-[#D97757] focus:outline-none dark:border-white/12"
          />
          <div className="text-[11px] text-[#7D7B74]">
            Tip: Emit structured metrics with{" "}
            <code className="rounded bg-black/5 px-1 font-mono dark:bg-white/10">
              {`print('@@metric {"loss": 0.42}')`}
            </code>{" "}
            or press <kbd className="rounded bg-black/5 px-1 font-mono dark:bg-white/10">⌘/Ctrl+Enter</kbd>{" "}
            to execute.
          </div>
        </div>

        {/* Console & Metrics (5 cols) */}
        <div className="xl:col-span-5 min-w-0 space-y-3 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Execution Console &amp; Parsed Metrics
            </span>
            {result && (
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                {result.status === "ok" ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-700 dark:text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" />
                    exit 0
                  </span>
                ) : result.status === "timeout" ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 font-semibold text-amber-700 dark:text-amber-300">
                    <Clock className="h-3 w-3" />
                    timeout (124)
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-red-500/15 px-2 py-0.5 font-semibold text-red-700 dark:text-red-300">
                    <ShieldAlert className="h-3 w-3" />
                    error ({result.exitCode})
                  </span>
                )}
                <span className="rounded-full bg-black/5 px-2 py-0.5 dark:bg-white/10">
                  {result.device} · {result.durationMs} ms
                </span>
                <span className="rounded-full bg-black/5 px-2 py-0.5 dark:bg-white/10">
                  live {formatBytes(result.allocatorLiveBytes)} · peak{" "}
                  {formatBytes(result.allocatorPeakBytes)}
                </span>
              </div>
            )}
          </div>

          {/* Parsed Metrics Grid */}
          {metricEntries.length > 0 && (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {metricEntries.map(([k, v]) => (
                <div
                  key={k}
                  className="rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 dark:border-white/10 dark:bg-[#141413]"
                >
                  <div className="truncate font-mono text-[10px] text-[#7D7B74]">{k}</div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-[#D97757]">
                    {Number.isInteger(v) ? v : v.toFixed(4)}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Stdout */}
          <div className="space-y-1">
            <div className="font-mono text-[10px] uppercase tracking-wider text-[#7D7B74]">
              stdout {result?.stdoutTruncated ? "(truncated)" : ""}
            </div>
            <pre className="max-h-64 min-h-[120px] overflow-auto rounded-xl border border-black/8 bg-[#FAF9F5] p-3 font-mono text-[11px] text-[#141413] whitespace-pre-wrap dark:border-white/10 dark:bg-[#141413] dark:text-[#F4F3EE]">
              {running
                ? "Executing inside isolated PocketPy VM sandbox..."
                : result
                  ? result.stdout || "(no stdout output)"
                  : "Click Run Script to execute inside the isolated PocketPy sandbox."}
            </pre>
          </div>

          {/* Stderr */}
          {result?.stderr && (
            <div className="space-y-1">
              <div className="font-mono text-[10px] uppercase tracking-wider text-red-600 dark:text-red-400">
                stderr
              </div>
              <pre className="max-h-48 overflow-auto rounded-xl border border-red-500/30 bg-red-500/10 p-3 font-mono text-[11px] text-red-800 whitespace-pre-wrap dark:text-red-200">
                {result.stderr}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
