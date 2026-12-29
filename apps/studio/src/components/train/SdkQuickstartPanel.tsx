import { useEffect, useState } from "react";
import { Check, Code2, Copy, ExternalLink, Terminal } from "lucide-react";

type SnippetTab = "python" | "typescript" | "cli";

export function SdkQuickstartPanel() {
  const [tab, setTab] = useState<SnippetTab>("python");
  const [copied, setCopied] = useState(false);
  const [openapiPaths, setOpenapiPaths] = useState<Array<{ path: string; summary: string }>>([]);

  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8420";

  useEffect(() => {
    const controller = new AbortController();
    void fetch("/v1/train/openapi.json", { signal: controller.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((spec: { paths?: Record<string, Record<string, { summary?: string }>> } | null) => {
        if (controller.signal.aborted || !spec?.paths) return;
        const rows: Array<{ path: string; summary: string }> = [];
        for (const [p, methods] of Object.entries(spec.paths)) {
          for (const [m, info] of Object.entries(methods)) {
            rows.push({
              path: `${m.toUpperCase()} ${p}`,
              summary: info.summary ?? "",
            });
          }
        }
        setOpenapiPaths(rows);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  const snippets: Record<SnippetTab, string> = {
    python: `from tensa_sdk import TensaClient

# Zero-PyTorch native single-GPU Trainer SDK (stdlib urllib only)
client = TensaClient("${origin}")

# 1. Pre-flight Smart Advisor & VRAM bill of materials
plan = client.plan(
    dataset_kind="sft",
    num_examples=2000,
    model_params=1_700_000_000,
    local_vram_gib=24,
    deployment="edge_q4",
)
print("Recommended:", plan["recommendation"]["method"])

# 2. 7-Primitive interactive session (custom RL / GRPO / DPO / Online KD)
sess = client.create_session(model="qwen3-1.7b", quant="q4", rank=16)
rendered = sess.render([{"role": "user", "content": "Solve 12 * 7."}])
print("Prompt SHA-256:", rendered["promptSha256"])

rollouts = sess.sample([{"prompt": rendered["renderedText"]}], n=4, max_new_tokens=64)
sess.forward_backward(
    examples=[{"prompt": rendered["renderedText"], "completion": "84"}],
    loss={"type": "cross_entropy"},
    seq=1,
)
step = sess.optim_step(2e-4)
sess.export("./peft_agent_out")  # Sealed with tensa.artifact/1 manifest
sess.close()`,
    typescript: `import { TensaClient } from "@tensa/sdk";

// Zero-dependency TypeScript SDK (native fetch)
const client = new TensaClient({ baseUrl: "${origin}" });

// 1. Pre-flight Smart Advisor & VRAM bill of materials
const plan = await client.plan({
  datasetKind: "sft",
  numExamples: 1500,
  modelParams: 1_700_000_000,
  localVramGib: 24,
  deployment: "adapter",
});
console.log("Recommended:", plan.recommendation);

// 2. Drive the 7-primitive Trainer API from Node / Edge / Bun
const session = await client.createSession({ model: "qwen3-1.7b", quant: "q4", rank: 16 });
const rendered = await session.render([
  { role: "user", content: "Classify: Double charged invoice." },
]);
console.log("renderSha256:", rendered.renderSha256);

await session.forwardBackward(
  [{ prompt: rendered.renderedText, completion: '{"category":"billing"}' }],
  { loss: { type: "cross_entropy" }, seq: 1 },
);
await session.optimStep(2e-4);
await session.export("./peft_ts_out");
await session.close();`,
    cli: `# 1. Foolproof one-command auto training (auto-picks QLoRA / Full-FT / QAT / Distill)
tensa train auto --model qwen3-1.7b --data ./train.jsonl --deployment edge_q4 --out ./out_q4

# 2. Import OpenAI / tensa serve logs into clean zero-leakage train.jsonl + eval.jsonl
tensa train trace-import --input ./serve_traces.jsonl --out ./datasets/clean --min-rating 4

# 3. 1 MiB chunked Top-K knowledge distillation (online teacher or offline cache)
tensa train distill --model qwen3-0.6b --teacher qwen3-8b --data ./train.jsonl --out ./distilled

# 4. Verify tensa.artifact/1 SHA-256 integrity & chat-template probe before serving
tensa train verify-artifact ./out_q4 --model qwen3-1.7b --strict

# 5. Run synthetic data factory (Best-of-N verification + semantic dedup + SFT/DPO/GRPO/Eval split)
tensa train synth-factory --input ./rollouts.jsonl --out ./datasets/factory --verifier json

# 6. Run deterministic task-level eval & zero-regression promotion gate
tensa train eval-gate --suite ./eval_suite.jsonl --verifier json --min-pass-rate 0.85

# 7. Run cross-modal TTS->ASR or ASR+UTMOS+WeSpeaker->TTS DPO audio flywheel
tensa train audio-flywheel --mode tts-to-asr --input ./synth_audio.jsonl --out ./datasets/asr

# 8. Attach any remote single-GPU machine to this Studio worker queue
tensa train worker --server ${origin}`,
  };

  const activeCode = snippets[tab];

  return (
    <div className="w-full min-w-0 space-y-5">
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Left 7 cols: Interactive Copyable SDK / CLI Snippets */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Code2 className="h-4 w-4 text-[#D97757]" />
              <h2 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Zero-PyTorch SDKs &amp; CLI Quickstart
              </h2>
            </div>
            <div className="flex items-center gap-2">
              <div className="inline-flex rounded-xl border border-black/10 bg-[#FAF9F5] p-0.5 text-xs dark:border-white/12 dark:bg-[#141413]">
                {(
                  [
                    ["python", "Python SDK"],
                    ["typescript", "TypeScript SDK"],
                    ["cli", "tensa CLI"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setTab(id)}
                    className={`rounded-lg px-2.5 py-1 font-medium transition ${
                      tab === id
                        ? "bg-[#D97757] text-white"
                        : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94]"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard?.writeText(activeCode);
                  setCopied(true);
                  window.setTimeout(() => setCopied(false), 1800);
                }}
                className="inline-flex items-center gap-1 rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1 text-xs font-medium text-[#141413] hover:bg-black/5 dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
              >
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copied ? "Copied" : "Copy"}
              </button>
            </div>
          </div>

          <pre className="overflow-x-auto rounded-xl border border-black/8 bg-[#141413] p-4 font-mono text-xs leading-relaxed text-[#F4F3EE] dark:border-white/10">
            {activeCode}
          </pre>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#6B6A64] dark:text-[#9E9C94]">
            <span>
              SDK source packages live in <code className="font-mono">sdk/python</code> and{" "}
              <code className="font-mono">sdk/typescript</code> — zero PyTorch, zero native deps.
            </span>
            <a
              href="/v1/train/openapi.json"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 font-medium text-[#D97757] hover:underline"
            >
              OpenAPI 3.1.0 JSON
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>

        {/* Right 5 cols: Live OpenAPI 3.1.0 Control Plane Reference */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Terminal className="h-4 w-4 text-emerald-600" />
              Live Control-Plane Endpoints ({openapiPaths.length})
            </h2>
            <span className="font-mono text-[11px] text-[#7D7B74]">/v1/train/openapi.json</span>
          </div>
          <div className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1">
            {openapiPaths.length === 0 ? (
              <div className="rounded-xl border border-dashed border-black/10 p-4 text-xs text-[#7D7B74] dark:border-white/10">
                Start <code className="font-mono">tensa serve</code> to load the live OpenAPI 3.1.0
                endpoint catalog.
              </div>
            ) : (
              openapiPaths.map((ep) => (
                <div
                  key={ep.path}
                  className="rounded-xl border border-black/6 bg-[#FAF9F5] px-3 py-2 dark:border-white/8 dark:bg-[#141413]"
                >
                  <div className="font-mono text-[11px] font-semibold text-[#D97757]">
                    {ep.path}
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#5C5B55] dark:text-[#C5C3BB]">
                    {ep.summary}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
