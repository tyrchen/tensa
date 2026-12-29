import { useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Eye, Loader2 } from "lucide-react";
import { inspectTokenLossMask, type TokenMaskInspection } from "../../trainApi";

interface TokenMaskMicroscopeProps {
  defaultModelDir?: string;
  defaultMaxSeqLen?: number;
}

export function TokenMaskMicroscope({
  defaultModelDir = "",
  defaultMaxSeqLen = 512,
}: TokenMaskMicroscopeProps) {
  const [modelDir, setModelDir] = useState(defaultModelDir);
  const [maxSeqLenStr, setMaxSeqLenStr] = useState(String(defaultMaxSeqLen));
  const [userPrompt, setUserPrompt] = useState("Explain why single-GPU QLoRA saves VRAM.");
  const [assistantReply, setAssistantReply] = useState(
    "4-bit quantized base weights cut static memory by ~3.5x while LoRA adapters train in BF16.",
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<TokenMaskInspection | null>(null);
  const reqIdRef = useRef(0);

  const handleInspect = async () => {
    if (!modelDir.trim()) {
      setError("Enter a local HuggingFace model directory (containing tokenizer.json).");
      return;
    }
    const reqId = ++reqIdRef.current;
    const parsedMax = Number(maxSeqLenStr);
    const maxSeqLen = Number.isFinite(parsedMax)
      ? Math.min(16384, Math.max(2, Math.floor(parsedMax)))
      : 512;
    setError(null);
    setBusy(true);
    try {
      const res = await inspectTokenLossMask({
        modelDir: modelDir.trim(),
        maxSeqLen,
        messages: [
          { role: "user", content: userPrompt },
          { role: "assistant", content: assistantReply },
        ],
      });
      if (reqId !== reqIdRef.current) return;
      setReport(res);
    } catch (e) {
      if (reqId !== reqIdRef.current) return;
      setReport(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqIdRef.current) setBusy(false);
    }
  };

  return (
    <div className="w-full min-w-0 space-y-3 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            <Eye className="h-4 w-4 text-[#D97757]" />
            Token Loss-Mask Microscope
          </h3>
          <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
            Verify exact chat-template rendering: green = supervised loss, gray = masked prompt, red
            = truncated beyond max_seq_len.
          </p>
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => void handleInspect()}
          className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#C96848] disabled:opacity-50"
        >
          {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Eye className="h-3.5 w-3.5" />}
          {busy ? "Inspecting…" : "Inspect Tokens"}
        </button>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
        <input
          value={modelDir}
          onChange={(e) => setModelDir(e.target.value)}
          placeholder="Local model directory (e.g. ~/.cache/huggingface/...)"
          className="sm:col-span-2 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
        />
        <label className="flex items-center gap-2 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 text-xs dark:border-white/12 dark:bg-[#141413]">
          <span className="shrink-0 text-[#6B6A64] dark:text-[#9E9C94]">max_seq_len</span>
          <input
            type="number"
            min={2}
            max={16384}
            value={maxSeqLenStr}
            onChange={(e) => setMaxSeqLenStr(e.target.value)}
            className="w-full min-w-0 bg-transparent font-mono text-xs text-[#141413] outline-none dark:text-[#F4F3EE]"
          />
        </label>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <textarea
          rows={2}
          value={userPrompt}
          onChange={(e) => setUserPrompt(e.target.value)}
          placeholder="Sample user prompt…"
          className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
        />
        <textarea
          rows={2}
          value={assistantReply}
          onChange={(e) => setAssistantReply(e.target.value)}
          placeholder="Sample assistant target…"
          className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
        />
      </div>

      {error && (
        <div className="rounded-xl bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {report && (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-[#4A4945] dark:text-[#C5C3BB]">
            <span>Total: {report.totalTokens}</span>
            <span className="text-emerald-700 dark:text-emerald-300">
              Supervised: {report.supervisedTokens} ({(report.supervisedRatio * 100).toFixed(1)}%)
            </span>
            <span>Masked: {report.maskedTokens}</span>
            {report.truncatedTokens > 0 && (
              <span className="text-red-600 dark:text-red-400">
                Truncated: {report.truncatedTokens}
              </span>
            )}
            <span className="inline-flex items-center gap-1">
              {report.eosSupervised && !report.eosTruncated ? (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                  EOS supervised
                </>
              ) : (
                <>
                  <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
                  {report.eosTruncated ? "EOS truncated" : "EOS not supervised"}
                </>
              )}
            </span>
          </div>

          {report.warnings.length > 0 && (
            <div className="space-y-1 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-200">
              {report.warnings.map((w, i) => (
                <div key={i}>• {w}</div>
              ))}
            </div>
          )}

          {report.tokens.length < report.totalTokens && (
            <div className="text-[11px] text-[#7D7B74]">
              Showing first {report.tokens.length} of {report.totalTokens} tokens.
            </div>
          )}

          <div className="flex max-h-56 flex-wrap gap-1 overflow-y-auto rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 font-mono text-[11px] dark:border-white/10 dark:bg-[#141413]">
            {report.tokens.map((t) => (
              <span
                key={t.position}
                title={`#${t.position} id=${t.tokenId}${t.isEos ? " (EOS)" : ""}`}
                className={`rounded px-1.5 py-0.5 ${
                  t.truncated
                    ? "bg-red-500/20 text-red-700 line-through dark:text-red-300"
                    : t.supervised
                      ? "bg-emerald-500/20 text-emerald-800 dark:text-emerald-200"
                      : "bg-black/6 text-[#6B6A64] dark:bg-white/8 dark:text-[#9E9C94]"
                }`}
              >
                {t.text === "" ? `<${t.tokenId}>` : t.text}
                {t.isEos ? " [EOS]" : ""}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
