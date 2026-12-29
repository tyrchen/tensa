import { useEffect, useRef, useState } from "react";
import { FileCode2, Loader2, ShieldCheck } from "lucide-react";
import { renderSessionPrompt, type SessionRenderResponse } from "../../trainApi";

export function SessionRenderInspector({
  sessionId,
  onError,
}: {
  sessionId: string | null;
  onError: (msg: string | null) => void;
}) {
  const [systemPrompt, setSystemPrompt] = useState(
    "You are a concise assistant returning strict JSON.",
  );
  const [userPrompt, setUserPrompt] = useState("Classify: Invoice #4021 was double charged.");
  const [addGenPrompt, setAddGenPrompt] = useState(true);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<SessionRenderResponse | null>(null);
  const reqIdRef = useRef(0);

  useEffect(() => {
    reqIdRef.current += 1;
    setResult(null);
    setBusy(false);
  }, [sessionId]);

  const handleRender = async () => {
    if (!sessionId || !userPrompt.trim()) return;
    const reqId = ++reqIdRef.current;
    onError(null);
    setBusy(true);
    try {
      const res = await renderSessionPrompt(sessionId, {
        messages: [{ role: "user", content: userPrompt }],
        addGenerationPrompt: addGenPrompt,
        ...(systemPrompt.trim() ? { systemPrompt: systemPrompt.trim() } : {}),
      });
      if (reqId !== reqIdRef.current) return;
      setResult(res);
    } catch (e) {
      if (reqId !== reqIdRef.current) return;
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === reqIdRef.current) {
        setBusy(false);
      }
    }
  };

  return (
    <div className="w-full min-w-0 space-y-3 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileCode2 className="h-4 w-4 text-emerald-600" />
          <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
            Chat Template &amp; SHA-256 Probe Inspector
          </h2>
        </div>
        <span className="font-mono text-[11px] text-[#7D7B74]">
          POST /v1/train/sessions/{"{id}"}/render · Zero Train-Serve Drift Verification
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        <div className="space-y-2.5 lg:col-span-5">
          <label className="block text-xs">
            <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
              System Prompt Override
            </span>
            <input
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] px-3 py-1.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
          </label>
          <label className="block text-xs">
            <span className="mb-1 block text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
              User Message
            </span>
            <textarea
              rows={2}
              value={userPrompt}
              onChange={(e) => setUserPrompt(e.target.value)}
              className="w-full rounded-xl border border-black/12 bg-[#FAF9F5] p-2.5 text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
            />
          </label>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label className="inline-flex items-center gap-1.5 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              <input
                type="checkbox"
                checked={addGenPrompt}
                onChange={(e) => setAddGenPrompt(e.target.checked)}
                className="accent-[#D97757]"
              />
              Append assistant generation header
            </label>
            <button
              type="button"
              disabled={!sessionId || busy || !userPrompt.trim()}
              onClick={() => void handleRender()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#141413] px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-40 dark:bg-[#F4F3EE] dark:text-[#141413]"
            >
              {busy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <ShieldCheck className="h-3.5 w-3.5" />
              )}
              Render &amp; Fingerprint
            </button>
          </div>
        </div>

        <div className="space-y-2 lg:col-span-7">
          {result ? (
            <>
              <div className="grid grid-cols-1 gap-1.5 rounded-xl border border-emerald-500/25 bg-emerald-500/[0.04] p-2.5 font-mono text-[10px] sm:grid-cols-2">
                <div className="truncate">
                  <span className="text-[#7D7B74]">prompt_sha256: </span>
                  <span className="text-emerald-700 dark:text-emerald-300">
                    {result.promptSha256}
                  </span>
                </div>
                <div className="truncate">
                  <span className="text-[#7D7B74]">render_sha256: </span>
                  <span className="text-emerald-700 dark:text-emerald-300">
                    {result.renderSha256}
                  </span>
                </div>
                <div className="truncate">
                  <span className="text-[#7D7B74]">template_sha256: </span>
                  <span>{result.chatTemplateSourceSha256}</span>
                </div>
                <div className="truncate">
                  <span className="text-[#7D7B74]">tokenizer_sha256: </span>
                  <span>{result.tokenizerSha256 ?? "n/a"}</span>
                </div>
              </div>
              <div className="rounded-xl border border-black/8 bg-[#FAF9F5] p-2.5 dark:border-white/10 dark:bg-[#141413]">
                <div className="mb-1 flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[#7D7B74]">
                  <span>Rendered Prompt Text</span>
                  <span className="font-mono font-normal">
                    {result.tokenIds.length} tokens
                  </span>
                </div>
                <pre className="max-h-28 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px] text-[#141413] dark:text-[#F4F3EE]">
                  {result.renderedText}
                </pre>
              </div>
              {result.tokenIds.length > 0 && (
                <div className="truncate rounded-lg border border-black/6 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-[10px] text-[#6B6A64] dark:border-white/8 dark:bg-[#141413] dark:text-[#9E9C94]">
                  Token IDs: [{result.tokenIds.slice(0, 32).join(", ")}
                  {result.tokenIds.length > 32 ? `, ... (${result.tokenIds.length} total)` : ""}]
                </div>
              )}
            </>
          ) : (
            <div className="flex h-full min-h-32 items-center justify-center rounded-xl border border-dashed border-black/10 p-4 text-center text-xs text-[#7D7B74] dark:border-white/10">
              {sessionId
                ? "Click Render & Fingerprint to inspect the exact Jinja chat template, token IDs, and SHA-256 digests embedded into tensa.artifact/1."
                : "Create or select an active Interactive Lab session above to inspect its chat template and token fingerprints."}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
