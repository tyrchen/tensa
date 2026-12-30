import { CheckCircle2, Flame, Gauge, ImagePlus, Play, Plus, Scale, Trash2, X } from "lucide-react";
import { type ChangeEvent, useMemo, useRef, useState } from "react";
import type { ModelSnapshot } from "../runtimeApi";
import { promoteFlywheelFeedback, submitFlywheelFeedback } from "../trainApi";

export interface PromotedTrainDataset {
  trainPath: string;
  evalPath?: string;
  inlineJsonl?: string;
  track?: "auto" | "asr" | "reranker";
  nonce: number;
}

interface DecidePageProps {
  models: ModelSnapshot[];
  onModelActivity: () => void;
  onPromoteToTrain?: (dataset: PromotedTrainDataset) => void;
}

type QuestionKind = "choice" | "noul" | "score";

interface DraftQuestion {
  id: string;
  name: string;
  kind: QuestionKind;
  instructions: string;
  optionsText: string;
}

interface DecideUsage {
  state_tokens: number;
  question_tokens: number;
  total_tokens: number;
  latency_ms: number;
  state_cache_hit?: boolean;
}

interface DecideAnswer {
  type: QuestionKind;
  noul?: number;
  choice?: string;
  score?: number;
  confidence?: number;
  probabilities?: Record<string, number>;
  legend?: Record<string, string>;
}

interface DecideResponse {
  model: string;
  answers: Record<string, DecideAnswer>;
  usage: DecideUsage;
}

const DEFAULT_STATE =
  "Customer ticket #84729: Hi team, my company's automated payouts have been failing with HTTP 502 since Tuesday morning. We have 140 contractors waiting on invoices and our finance director is escalating to legal if this isn't resolved before 5pm today.";

const DEFAULT_QUESTIONS: DraftQuestion[] = [
  {
    id: "q1",
    name: "route",
    kind: "choice",
    instructions: "Which team should handle this ticket?",
    optionsText:
      "billing: payouts, invoices, ledger\nsales: pricing and enterprise deals\nsecurity: account compromise\nsupport: general inquiries",
  },
  {
    id: "q2",
    name: "urgent",
    kind: "noul",
    instructions: "Does this ticket require urgent same-day escalation?",
    optionsText: "",
  },
  {
    id: "q3",
    name: "frustration",
    kind: "score",
    instructions: "How frustrated is the customer?",
    optionsText: "calm\nannoyed\nangry\nfurious",
  },
];

export function DecidePage({ models, onModelActivity, onPromoteToTrain }: DecidePageProps) {
  const decideModels = useMemo(
    () =>
      models.filter(
        (m) =>
          m.descriptor.family === "strands-decider" ||
          m.descriptor.capabilities.includes("decide"),
      ),
    [models],
  );

  const [selectedModel, setSelectedModel] = useState<string>("");
  const [stateText, setStateText] = useState<string>(DEFAULT_STATE);
  const [images, setImages] = useState<Array<{ id: string; name: string; dataUri: string }>>([]);
  const [questions, setQuestions] = useState<DraftQuestion[]>(DEFAULT_QUESTIONS);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DecideResponse | null>(null);
  const [feedbackByQuestion, setFeedbackByQuestion] = useState<Record<string, string>>({});
  const [decideSavedCount, setDecideSavedCount] = useState<number>(0);
  const [promoteBusy, setPromoteBusy] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const recordDecideFeedback = async (
    qName: string,
    ans: DecideAnswer,
    chosenLabel: string,
  ) => {
    const qDef = questions.find((q) => (q.name.trim() || q.id) === qName);
    const predicted =
      ans.type === "noul"
        ? (ans.noul ?? 0) >= 0.5
          ? "true"
          : "false"
        : ans.type === "choice"
          ? (ans.choice ?? "")
          : String(ans.score ?? "");
    const isCorrected = chosenLabel !== predicted;
    try {
      const prompt = `State:\n${stateText}\n\nQuestion (${qName}): ${qDef?.instructions ?? qName}`;
      const res = await submitFlywheelFeedback({
        source: "decide",
        rating: isCorrected ? "corrected" : "positive",
        modelId: result?.model ?? activeModelId,
        prompt,
        originalOutput: predicted,
        ...(isCorrected ? { idealOutput: chosenLabel } : {}),
        metadata: { questionName: qName, questionType: ans.type },
      });
      setFeedbackByQuestion((prev) => ({
        ...prev,
        [qName]: isCorrected ? `Corrected → ${chosenLabel}` : `Confirmed (${chosenLabel})`,
      }));
      setDecideSavedCount(res.summary.decide);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handlePromoteDecide = async () => {
    setPromoteBusy(true);
    setError(null);
    try {
      const promoted = await promoteFlywheelFeedback({ source: "decide", format: "sft" });
      onPromoteToTrain?.({
        trainPath: promoted.datasetPath,
        inlineJsonl: promoted.inlineJsonl,
        track: "auto",
        nonce: Date.now(),
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPromoteBusy(false);
    }
  };

  const onSelectImages = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    for (const file of Array.from(files)) {
      const reader = new FileReader();
      reader.onload = () => {
        const dataUri = typeof reader.result === "string" ? reader.result : "";
        if (dataUri) {
          setImages((prev) => [
            ...prev,
            { id: `img_${Date.now()}_${Math.random()}`, name: file.name, dataUri },
          ]);
        }
      };
      reader.readAsDataURL(file);
    }
    e.target.value = "";
  };

  const activeModelId =
    selectedModel || decideModels[0]?.descriptor.id || "strands-decider-e2b";

  const addQuestion = (kind: QuestionKind) => {
    const idx = questions.length + 1;
    setQuestions((prev) => [
      ...prev,
      {
        id: `q_${Date.now()}_${idx}`,
        name: `${kind}_${idx}`,
        kind,
        instructions:
          kind === "noul"
            ? "Does the statement hold for this state?"
            : kind === "choice"
              ? "Select the best category."
              : "Rate the severity.",
        optionsText:
          kind === "choice"
            ? "option_a: description A\noption_b: description B"
            : kind === "score"
              ? "low\nmedium\nhigh"
              : "",
      },
    ]);
  };

  const updateQuestion = (id: string, patch: Partial<DraftQuestion>) => {
    setQuestions((prev) => prev.map((q) => (q.id === id ? { ...q, ...patch } : q)));
  };

  const removeQuestion = (id: string) => {
    setQuestions((prev) => prev.filter((q) => q.id !== id));
  };

  const runDecide = async () => {
    setRunning(true);
    setError(null);
    try {
      const qPayload: Record<string, unknown> = {};
      for (const q of questions) {
        const key = q.name.trim() || q.id;
        if (q.kind === "noul") {
          qPayload[key] = { type: "noul", instructions: q.instructions };
        } else if (q.kind === "choice") {
          const criteria: Record<string, string | null> = {};
          for (const rawLine of q.optionsText.split("\n")) {
            const line = rawLine.trim();
            if (!line) continue;
            const sep = line.indexOf(":");
            if (sep > 0) {
              criteria[line.slice(0, sep).trim()] = line.slice(sep + 1).trim() || null;
            } else {
              criteria[line] = null;
            }
          }
          qPayload[key] = {
            type: "choice",
            instructions: q.instructions,
            criteria,
          };
        } else {
          const levels = q.optionsText
            .split("\n")
            .map((l) => l.trim())
            .filter(Boolean);
          qPayload[key] = {
            type: "score",
            instructions: q.instructions,
            criteria: levels,
          };
        }
      }

      let parsedState: unknown = stateText;
      const trimmed = stateText.trim();
      if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
        try {
          parsedState = JSON.parse(trimmed);
        } catch {
          parsedState = stateText;
        }
      }

      const resp = await fetch("/v1/decide", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: activeModelId,
          state: parsedState,
          ...(images.length > 0 ? { images: images.map((im) => im.dataUri) } : {}),
          questions: qPayload,
        }),
      });
      const rawText = await resp.text();
      let data: unknown = null;
      if (rawText.trim().length > 0) {
        try {
          data = JSON.parse(rawText);
        } catch {
          data = null;
        }
      }
      if (!resp.ok) {
        const errObj = data as { error?: string | { message?: string } } | null;
        const msg =
          typeof errObj?.error === "string"
            ? errObj.error
            : errObj?.error?.message ??
              (rawText.trim() || `HTTP ${resp.status} ${resp.statusText}`.trim());
        throw new Error(msg);
      }
      if (!data || typeof data !== "object") {
        throw new Error("Server returned an empty or invalid JSON response from /v1/decide.");
      }
      setResult(data as DecideResponse);
      onModelActivity();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-[#FAF9F5] text-[#141413] dark:bg-[#141413] dark:text-[#F4F3EE]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E5E2D9] px-6 py-4 dark:border-[#2E2E2B]">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#D97757]/12 text-[#D97757]">
            <Scale className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight">Strands Decider v2</h1>
            <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
              Single-pass Gemma 4 System-1 routing, guardrails & calibrated scoring (shared prefix KV)
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {decideModels.length > 0 && (
            <select
              value={activeModelId}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs font-medium outline-none dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
            >
              {decideModels.map((m) => (
                <option key={m.descriptor.id} value={m.descriptor.id}>
                  {m.descriptor.id} ({m.state})
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            disabled={running || questions.length === 0}
            onClick={() => void runDecide()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-[#C66545] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? "Evaluating…" : `Run ${questions.length} Question${questions.length === 1 ? "" : "s"}`}
          </button>
        </div>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-5 overflow-y-auto p-6 lg:grid-cols-12">
        <div className="flex flex-col gap-4 lg:col-span-7">
          <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
            <div className="mb-2 flex items-center justify-between gap-2">
              <label className="text-xs font-semibold uppercase tracking-wider text-[#6B6A64] dark:text-[#9E9C94]">
                Shared State (Text, JSON &amp; Images)
              </label>
              <div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp,image/gif"
                  multiple
                  className="hidden"
                  onChange={onSelectImages}
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium transition hover:border-[#D97757] hover:text-[#D97757] dark:border-[#2E2E2B]"
                >
                  <ImagePlus className="h-3.5 w-3.5" />
                  Attach Image
                </button>
              </div>
            </div>
            {images.length > 0 && (
              <div className="mb-3 flex flex-wrap gap-2">
                {images.map((im) => (
                  <div
                    key={im.id}
                    className="group relative overflow-hidden rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    <img
                      src={im.dataUri}
                      alt={im.name}
                      className="h-16 w-20 object-cover"
                    />
                    <button
                      type="button"
                      onClick={() => setImages((prev) => prev.filter((x) => x.id !== im.id))}
                      className="absolute right-1 top-1 rounded-full bg-black/70 p-0.5 text-white opacity-90 hover:bg-black"
                      title={`Remove ${im.name}`}
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <textarea
              value={stateText}
              onChange={(e) => setStateText(e.target.value)}
              rows={5}
              className="w-full resize-y rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 font-mono text-xs leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              placeholder="Paste ticket, user message, agent trace, or JSON state…"
            />
          </section>

          <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#6B6A64] dark:text-[#9E9C94]">
                Questions ({questions.length})
              </span>
              <div className="flex items-center gap-1.5">
                {(["choice", "noul", "score"] as QuestionKind[]).map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => addQuestion(k)}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium transition hover:border-[#D97757] hover:text-[#D97757] dark:border-[#2E2E2B]"
                  >
                    <Plus className="h-3 w-3" />
                    {k}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-3">
              {questions.map((q) => (
                <div
                  key={q.id}
                  className="rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 dark:border-[#2E2E2B] dark:bg-[#141413]"
                >
                  <div className="mb-2 flex items-center gap-2">
                    <input
                      value={q.name}
                      onChange={(e) => updateQuestion(q.id, { name: e.target.value })}
                      className="w-36 rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 font-mono text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                      placeholder="name"
                    />
                    <select
                      value={q.kind}
                      onChange={(e) =>
                        updateQuestion(q.id, { kind: e.target.value as QuestionKind })
                      }
                      className="rounded-lg border border-[#E5E2D9] bg-white px-2 py-1 text-xs outline-none dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                    >
                      <option value="choice">choice</option>
                      <option value="noul">noul (yes/no)</option>
                      <option value="score">score</option>
                    </select>
                    <div className="flex-1" />
                    <button
                      type="button"
                      onClick={() => removeQuestion(q.id)}
                      className="rounded-lg p-1 text-[#6B6A64] hover:bg-red-500/10 hover:text-red-500"
                      title="Remove question"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <input
                    value={q.instructions}
                    onChange={(e) => updateQuestion(q.id, { instructions: e.target.value })}
                    className="mb-2 w-full rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                    placeholder="Question instructions…"
                  />
                  {q.kind !== "noul" && (
                    <textarea
                      value={q.optionsText}
                      onChange={(e) => updateQuestion(q.id, { optionsText: e.target.value })}
                      rows={3}
                      className="w-full resize-y rounded-lg border border-[#E5E2D9] bg-white p-2 font-mono text-[11px] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                      placeholder={
                        q.kind === "choice"
                          ? "One option per line (name: optional description)"
                          : "One ordered rubric level per line (lowest first)"
                      }
                    />
                  )}
                </div>
              ))}
            </div>
          </section>
        </div>

        <div className="flex flex-col gap-4 lg:col-span-5">
          {error && (
            <div className="rounded-2xl border border-red-500/40 bg-red-500/10 p-4 text-xs text-red-700 dark:text-red-300">
              {error}
            </div>
          )}

          {result ? (
            <section className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E2D9] pb-3 dark:border-[#2E2E2B]">
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
                  <span>{result.model}</span>
                </div>
                <div className="flex items-center gap-2 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  <Gauge className="h-3.5 w-3.5 text-[#D97757]" />
                  <span>{result.usage.latency_ms.toFixed(1)} ms</span>
                  <span>·</span>
                  <span>
                    {result.usage.state_tokens}+{result.usage.question_tokens} toks
                  </span>
                  {result.usage.state_cache_hit && (
                    <span
                      className="rounded-full bg-emerald-500/12 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300"
                      title="Reused cached state prefix KV (skipped state prefill & Vision Tower)"
                    >
                      KV hit
                    </span>
                  )}
                  {decideSavedCount > 0 && onPromoteToTrain && (
                    <button
                      type="button"
                      disabled={promoteBusy}
                      onClick={() => void handlePromoteDecide()}
                      className="inline-flex items-center gap-1 rounded-full bg-[#D97757] px-2.5 py-0.5 font-sans text-[10px] font-semibold text-white hover:bg-[#c56343] disabled:opacity-50"
                    >
                      <Flame className="h-3 w-3" />
                      Train ({decideSavedCount})
                    </button>
                  )}
                </div>
              </div>

              <div className="space-y-4">
                {Object.entries(result.answers).map(([name, ans]) => (
                  <div
                    key={name}
                    className="rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 dark:border-[#2E2E2B] dark:bg-[#141413]"
                  >
                    <div className="mb-2 flex items-center justify-between">
                      <span className="font-mono text-xs font-semibold">{name}</span>
                      <span className="rounded-full bg-[#D97757]/12 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#D97757]">
                        {ans.type === "noul"
                          ? `P(true) = ${((ans.noul ?? 0) * 100).toFixed(1)}%`
                          : ans.type === "choice"
                            ? `${ans.choice} · conf ${((ans.confidence ?? 0) * 100).toFixed(1)}%`
                            : `score ${ans.score?.toFixed(2)} · conf ${((ans.confidence ?? 0) * 100).toFixed(1)}%`}
                      </span>
                    </div>

                    {ans.type === "noul" && (
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#E5E2D9] dark:bg-[#2E2E2B]">
                        <div
                          className="h-full rounded-full bg-[#D97757] transition-all"
                          style={{ width: `${Math.min(100, (ans.noul ?? 0) * 100)}%` }}
                        />
                      </div>
                    )}

                    {ans.probabilities && (
                      <div className="space-y-1.5">
                        {Object.entries(ans.probabilities).map(([opt, prob]) => {
                          const label =
                            ans.legend && ans.legend[opt] ? `[${opt}] ${ans.legend[opt]}` : opt;
                          const pct = Math.min(100, prob * 100);
                          return (
                            <div key={opt} className="space-y-0.5">
                              <div className="flex items-center justify-between text-[11px]">
                                <span className="truncate font-medium">{label}</span>
                                <span className="font-mono text-[#6B6A64] dark:text-[#9E9C94]">
                                  {pct.toFixed(1)}%
                                </span>
                              </div>
                              <div className="h-2 w-full overflow-hidden rounded-full bg-[#E5E2D9] dark:bg-[#2E2E2B]">
                                <div
                                  className="h-full rounded-full bg-[#2D7A56] transition-all dark:bg-emerald-500"
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {/* 1-Click Flywheel Label Confirmation / Override */}
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-1.5 border-t border-[#E5E2D9] pt-2 dark:border-[#2E2E2B]">
                      <span className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                        {feedbackByQuestion[name] ? (
                          <span className="font-medium text-emerald-700 dark:text-emerald-300">
                            ✓ {feedbackByQuestion[name]}
                          </span>
                        ) : (
                          "Flywheel label:"
                        )}
                      </span>
                      <div className="flex flex-wrap items-center gap-1">
                        {ans.type === "noul" ? (
                          (["true", "false"] as const).map((val) => (
                            <button
                              key={val}
                              type="button"
                              onClick={() => void recordDecideFeedback(name, ans, val)}
                              className="rounded-md border border-[#E5E2D9] bg-white px-2 py-0.5 font-mono text-[10px] hover:border-[#D97757] hover:text-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                            >
                              {val}
                            </button>
                          ))
                        ) : ans.probabilities ? (
                          Object.keys(ans.probabilities).map((opt) => (
                            <button
                              key={opt}
                              type="button"
                              onClick={() => void recordDecideFeedback(name, ans, opt)}
                              className="rounded-md border border-[#E5E2D9] bg-white px-2 py-0.5 font-mono text-[10px] hover:border-[#D97757] hover:text-[#D97757] dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                            >
                              {opt}
                            </button>
                          ))
                        ) : null}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          ) : (
            <div className="flex h-56 flex-col items-center justify-center rounded-2xl border border-dashed border-[#E5E2D9] p-6 text-center text-xs text-[#6B6A64] dark:border-[#2E2E2B] dark:text-[#9E9C94]">
              <Scale className="mb-2 h-6 w-6 opacity-40" />
              <p className="font-medium">Click “Run Questions” to evaluate via POST /v1/decide</p>
              <p className="mt-1 opacity-75">
                All questions share a single bidirectional state KV pass on Metal 4 NAX / CUDA.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
