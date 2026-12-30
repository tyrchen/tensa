import { ArrowRight, BookOpen, CheckCircle2 } from "lucide-react";

export function WizardGuideHeader({
  activeStep,
  showGlossary,
  setShowGlossary,
}: {
  activeStep: number;
  showGlossary: boolean;
  setShowGlossary: (fn: (v: boolean) => boolean) => void;
}) {
  return (
    <>
      {/* 4-Step Visual Guide Bar + Plain-English Glossary Toggle */}
      <div className="flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl border border-black/8 bg-white px-4 py-3 dark:border-white/10 dark:bg-[#1A1917]">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {[
            { n: 1, label: "1. Choose Data" },
            { n: 2, label: "2. Pick Base Model" },
            { n: 3, label: "3. Train & Monitor" },
            { n: 4, label: "4. Test & Publish" },
          ].map((s, idx) => (
            <div key={s.n} className="flex items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium ${
                  activeStep === s.n
                    ? "bg-[#D97757] text-white"
                    : activeStep > s.n
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "bg-black/[0.04] text-[#6B6A64] dark:bg-white/[0.06] dark:text-[#9E9C94]"
                }`}
              >
                {activeStep > s.n && <CheckCircle2 className="h-3 w-3" />}
                {s.label}
              </span>
              {idx < 3 && <ArrowRight className="h-3 w-3 text-[#B0AEA6]" />}
            </div>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setShowGlossary((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1 text-xs font-medium text-[#4A4945] hover:bg-black/5 dark:border-white/12 dark:bg-[#141413] dark:text-[#D1CFC7]"
        >
          <BookOpen className="h-3.5 w-3.5 text-[#D97757]" />
          {showGlossary ? "Hide Plain-English Guide" : "New to Fine-Tuning? Quick Guide"}
        </button>
      </div>

      {showGlossary && (
        <div className="grid w-full grid-cols-1 gap-3 rounded-2xl border border-[#D97757]/25 bg-[#FFF9F6] p-4 text-xs md:grid-cols-2 xl:grid-cols-4 dark:bg-[#231B17]">
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              What is LoRA Fine-Tuning?
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              Instead of retraining billions of weights, Tensa freezes the base model and trains a
              tiny adapter (~10–40 MB) that teaches your exact output format, rules, or tone.
            </p>
          </div>
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Error Score (NLL) — Lower is Better
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              Measures how surprised the model is by your expected answer. Tensa holds back 10% of
              your data as an unseen quiz (green line) so you know it is truly learning, not
              memorizing.
            </p>
          </div>
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Q4 / Q8 / BF16 &amp; Rank r
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              <strong>Q4</strong> shrinks GPU memory ~4× with almost identical accuracy.{" "}
              <strong>Rank r</strong> sets adapter capacity: 8 for style/JSON, 16 for general tasks,
              32 for rich domain knowledge. Auto handles both safely.
            </p>
          </div>
          <div>
            <div className="font-semibold text-[#141413] dark:text-[#F4F3EE]">
              Zero-Config Safety Nets
            </div>
            <p className="mt-1 leading-relaxed text-[#5C5B55] dark:text-[#C5C3BB]">
              Tensa automatically splits validation data, snapshots the best weights in RAM, stops
              early if validation stops improving, and halves batch size automatically on GPU memory
              spikes.
            </p>
          </div>
        </div>
      )}

    </>
  );
}
