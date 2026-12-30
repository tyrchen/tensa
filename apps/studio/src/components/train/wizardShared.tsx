import { useState } from "react";
import { HelpCircle } from "lucide-react";
import type { SubmodulePolicy, TrainJobInfo } from "../../trainApi";

export const SAMPLE_CSV = `question,answer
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

export const SAMPLE_DPO_JSONL = [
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

export const SAMPLE_GRPO_JSONL = [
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

export const SAMPLE_ASR_JSONL = [
  { audio: "./clips/sample_01.wav", text: "Enable hardware accelerated quantization." },
  { audio: "./clips/sample_02.wav", text: "Deploy the fine-tuned adapter to local inference." },
  { audio: "./clips/sample_03.wav", text: "Check latency metrics across validation splits." },
]
  .map((row) => JSON.stringify(row))
  .join("\n");

export const SAMPLE_RERANKER_JSONL = [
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

export const SUBMODULE_POLICY_OPTIONS: SubmodulePolicy[] = ["freeze", "lora", "dora", "qat", "full"];

export const HF_EXAMPLE_DATASETS = [
  { id: "hf:tatsu-lab/alpaca", label: "Alpaca (52k instructions)" },
  { id: "hf:databricks/databricks-dolly-15k", label: "Dolly 15k (Q&A)" },
];

export interface LossPoint {
  step: number;
  trainNll?: number;
  valNll?: number;
}

export function HelpTip({ title, body }: { title: string; body: string }) {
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

export function formatDuration(secs?: number): string {
  if (secs === undefined || !Number.isFinite(secs) || secs < 0) return "—";
  if (secs < 60) return `${Math.round(secs)}s`;
  const m = Math.floor(secs / 60);
  const s = Math.round(secs % 60);
  return `${m}m ${s}s`;
}

export function DualLossSvg({ points }: { points: LossPoint[] }) {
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

export function buildPlainDiagnosis(job: TrainJobInfo): {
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

