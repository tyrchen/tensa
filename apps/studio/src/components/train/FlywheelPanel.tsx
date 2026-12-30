import { useRef, useState } from "react";
import { ArrowRight, AudioWaveform, Factory, Loader2, ShieldCheck } from "lucide-react";
import {
  exportGgufModel,
  runAudioFlywheelApi,
  runSynthFactoryApi,
  type GgufExportReport,
  type SynthFactoryReport,
} from "../../trainApi";
import { TaskEvalGateCard } from "./TaskEvalGateCard";
import { TokenMaskMicroscope } from "./TokenMaskMicroscope";

export function FlywheelPanel({
  onNotice,
  onError,
  onSelectDataset,
}: {
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
  onSelectDataset?: (trainPath: string, evalPath?: string) => void;
}) {
  // 1. Synth Factory state
  const [sfInputPath, setSfInputPath] = useState("./datasets/best_of_n_rollouts.jsonl");
  const [sfOutDir, setSfOutDir] = useState("./datasets/synth_factory_out");
  const [sfVerifier, setSfVerifier] = useState("json");
  const [sfDedup, setSfDedup] = useState("0.88");
  const [sfEvalPct, setSfEvalPct] = useState("10");
  const [sfBusy, setSfBusy] = useState(false);
  const [sfReport, setSfReport] = useState<SynthFactoryReport | null>(null);

  // 2. Audio Cross-Modal Flywheel state (all 3 backend modes)
  const [audioMode, setAudioMode] = useState<"plan_tts_synth" | "tts_to_asr" | "mine_tts_dpo">(
    "plan_tts_synth",
  );
  const [phrasesText, setPhrasesText] = useState(
    "myocardial infarction protocol\ntroponin elevation baseline\nelectrocardiogram ST elevation",
  );
  const [speakersText, setSpeakersText] = useState("spk_zh_01, spk_en_02");
  const [audioOutDir, setAudioOutDir] = useState("./datasets/audio_flywheel/wavs");
  const [ttsToAsrJson, setTtsToAsrJson] = useState(
    JSON.stringify(
      [
        {
          audioPath: "./datasets/audio_flywheel/wavs/clip_001.wav",
          text: "myocardial infarction protocol",
          mos: 4.15,
          durationS: 2.8,
          speaker: "spk_en_02",
        },
        {
          audioPath: "./datasets/audio_flywheel/wavs/clip_002.wav",
          text: "troponin elevation baseline",
          mos: 3.92,
          durationS: 2.4,
          speaker: "spk_zh_01",
        },
      ],
      null,
      2,
    ),
  );
  const [ttsToAsrMinMos, setTtsToAsrMinMos] = useState("3.5");
  const [mineDpoJson, setMineDpoJson] = useState(
    JSON.stringify(
      [
        {
          text: "Native GPU inference in pure Rust.",
          candidates: [
            {
              audioPath: "./wavs/a.wav",
              asrTranscript: "Native GPU inference in pure Rust.",
              mos: 4.25,
              speakerCosine: 0.91,
            },
            {
              audioPath: "./wavs/b.wav",
              asrTranscript: "Native GPU in France impure rust.",
              mos: 3.1,
              speakerCosine: 0.72,
            },
          ],
        },
      ],
      null,
      2,
    ),
  );
  const [audioBusy, setAudioBusy] = useState(false);
  const [audioResult, setAudioResult] = useState<Record<string, unknown> | null>(null);
  const [ggufModelDir, setGgufModelDir] = useState("./merged_standalone");
  const [ggufOutFile, setGgufOutFile] = useState("./model-q8_0.gguf");
  const [ggufQuant, setGgufQuant] = useState<"f16" | "q8_0" | "q4_0">("q8_0");
  const [ggufBusy, setGgufBusy] = useState(false);
  const [ggufReport, setGgufReport] = useState<GgufExportReport | null>(null);
  const sfReqIdRef = useRef(0);
  const audioReqIdRef = useRef(0);
  const ggufReqIdRef = useRef(0);

  const handleExportGguf = async () => {
    if (!ggufModelDir.trim() || !ggufOutFile.trim()) {
      onError("Provide both merged model directory and destination .gguf path.");
      return;
    }
    const reqId = ++ggufReqIdRef.current;
    onError(null);
    onNotice(null);
    setGgufBusy(true);
    try {
      const rep = await exportGgufModel({
        modelDir: ggufModelDir.trim(),
        outFile: ggufOutFile.trim(),
        quant: ggufQuant,
      });
      if (reqId !== ggufReqIdRef.current) return;
      setGgufReport(rep);
      onNotice(`Exported GGUF v3 (${rep.quant}, ${rep.tensorCount} tensors) -> ${rep.outFile}`);
    } catch (e) {
      if (reqId !== ggufReqIdRef.current) return;
      setGgufReport(null);
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === ggufReqIdRef.current) setGgufBusy(false);
    }
  };

  const handleRunSynthFactory = async () => {
    if (!sfInputPath.trim() || !sfOutDir.trim()) return;
    const reqId = ++sfReqIdRef.current;
    onError(null);
    onNotice(null);
    setSfBusy(true);
    try {
      const dedupNum = Number(sfDedup);
      const evalNum = Number(sfEvalPct);
      const res = await runSynthFactoryApi({
        inputPath: sfInputPath.trim(),
        outDir: sfOutDir.trim(),
        config: {
          verifierSpec: sfVerifier.trim() || "json",
          dedupThreshold: Number.isFinite(dedupNum) ? Math.min(1, Math.max(0.5, dedupNum)) : 0.88,
          evalFraction:
            sfEvalPct.trim() !== "" && Number.isFinite(evalNum)
              ? Math.min(0.5, Math.max(0, evalNum / 100))
              : 0.1,
        },
      });
      if (reqId !== sfReqIdRef.current) return;
      setSfReport(res);
      onNotice(
        `Synth Factory complete: SFT=${res.sftExamples}, Eval=${res.evalExamples}, DPO=${res.dpoPairs}, GRPO=${res.grpoPrompts} (${res.deduplicatedPrompts} near-duplicates removed).`,
      );
    } catch (e) {
      if (reqId !== sfReqIdRef.current) return;
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === sfReqIdRef.current) setSfBusy(false);
    }
  };

  const handleRunAudioFlywheel = async () => {
    const reqId = ++audioReqIdRef.current;
    onError(null);
    onNotice(null);
    setAudioBusy(true);
    try {
      let res: Record<string, unknown>;
      if (audioMode === "plan_tts_synth") {
        const phrases = phrasesText
          .split("\n")
          .map((l) => l.trim())
          .filter(Boolean);
        const speakers = speakersText
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        if (phrases.length === 0 || speakers.length === 0) {
          throw new Error("Provide at least one phrase and one speaker profile.");
        }
        res = await runAudioFlywheelApi({
          mode: "plan_tts_synth",
          phrases,
          speakers,
          speeds: [0.9, 1.0, 1.1],
          audioOutDir: audioOutDir.trim() || "./datasets/audio_flywheel/wavs",
        });
      } else if (audioMode === "tts_to_asr") {
        const candidates = JSON.parse(ttsToAsrJson) as Array<{
          audioPath: string;
          text: string;
          mos: number;
          durationS: number;
          speaker?: string;
        }>;
        const minMos = Number(ttsToAsrMinMos);
        res = await runAudioFlywheelApi({
          mode: "tts_to_asr",
          candidates,
          outDir: audioOutDir.trim() || "./datasets/audio_flywheel/asr",
          config: { minMos: Number.isFinite(minMos) ? minMos : 3.5, evalFraction: 0.1 },
        });
      } else {
        const groups = JSON.parse(mineDpoJson) as Array<{
          text: string;
          candidates: Array<{
            audioPath: string;
            asrTranscript: string;
            mos: number;
            speakerCosine: number;
          }>;
        }>;
        res = await runAudioFlywheelApi({
          mode: "mine_tts_dpo",
          groups,
          outDir: audioOutDir.trim() || "./datasets/audio_flywheel/tts_dpo",
        });
      }
      if (reqId !== audioReqIdRef.current) return;
      setAudioResult(res);
      const count = Array.isArray(res.jobs) ? res.jobs.length : undefined;
      onNotice(
        count !== undefined
          ? `Planned ${count} multi-speaker, multi-speed TTS->ASR synthesis clips.`
          : `Audio Flywheel (${audioMode}) completed.`,
      );
    } catch (e) {
      if (reqId !== audioReqIdRef.current) return;
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === audioReqIdRef.current) setAudioBusy(false);
    }
  };

  return (
    <div className="w-full min-w-0 space-y-5">
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-12">
        {/* P0-1: Inference-Driven Synthetic Data Factory */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-7 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <Factory className="h-4 w-4 text-[#D97757]" />
              Inference-Driven Synthetic Data Factory (SFT + DPO + GRPO + Eval)
            </h2>
            <span className="font-mono text-[10px] text-[#7D7B74]">POST /v1/train/synth-factory</span>
          </div>
          <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
            Verify Best-of-N rollouts deterministically, remove semantic near-duplicates via cosine
            similarity, and split one batch into verified SFT, DPO preference pairs, medium-difficulty
            GRPO prompts, and zero-leakage Eval JSONL.
          </p>

          <div className="grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Best-of-N Rollouts JSONL Path
              </span>
              <input
                value={sfInputPath}
                onChange={(e) => setSfInputPath(e.target.value)}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Output Artifact Directory
              </span>
              <input
                value={sfOutDir}
                onChange={(e) => setSfOutDir(e.target.value)}
                className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-end gap-2 text-xs">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Verifier Spec</span>
              <input
                value={sfVerifier}
                onChange={(e) => setSfVerifier(e.target.value)}
                placeholder="json | exact | json-keys:a,b | regex:..."
                className="w-48 rounded-lg border border-black/10 bg-[#FAF9F5] px-2.5 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Cosine Dedup</span>
              <input
                type="number"
                step="0.02"
                min={0.5}
                max={1}
                value={sfDedup}
                onChange={(e) => setSfDedup(e.target.value)}
                className="w-20 rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">Eval Holdout (%)</span>
              <input
                type="number"
                min={0}
                max={50}
                value={sfEvalPct}
                onChange={(e) => setSfEvalPct(e.target.value)}
                className="w-20 rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-1 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
              />
            </label>
            <button
              type="button"
              disabled={sfBusy || !sfInputPath.trim() || !sfOutDir.trim()}
              onClick={() => void handleRunSynthFactory()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[#C96848] disabled:opacity-50"
            >
              {sfBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Factory className="h-3.5 w-3.5" />}
              Run Synth Factory
            </button>
          </div>

          {sfReport && (
            <div className="space-y-2 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.04] p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                <span className="font-semibold text-emerald-700 dark:text-emerald-300">
                  Pass Rate {(sfReport.candidatePassRate * 100).toFixed(1)}% · Dedup{" "}
                  {sfReport.deduplicatedPrompts}
                </span>
                <span>
                  SFT {sfReport.sftExamples} · Eval {sfReport.evalExamples} · DPO{" "}
                  {sfReport.dpoPairs} · GRPO {sfReport.grpoPrompts}
                </span>
              </div>
              {onSelectDataset && (
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => onSelectDataset(sfReport.sftPath, sfReport.evalPath)}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#C96848]"
                  >
                    Train on SFT
                    <ArrowRight className="h-3 w-3" />
                  </button>
                  {sfReport.dpoPairs > 0 && (
                    <button
                      type="button"
                      onClick={() => onSelectDataset(sfReport.dpoPath)}
                      className="inline-flex items-center gap-1 rounded-lg border border-black/12 bg-white px-2.5 py-1 text-[11px] font-medium dark:border-white/12 dark:bg-[#1A1917]"
                    >
                      Train on DPO
                    </button>
                  )}
                  {sfReport.grpoPrompts > 0 && (
                    <button
                      type="button"
                      onClick={() => onSelectDataset(sfReport.grpoPath)}
                      className="inline-flex items-center gap-1 rounded-lg border border-black/12 bg-white px-2.5 py-1 text-[11px] font-medium dark:border-white/12 dark:bg-[#1A1917]"
                    >
                      Train on GRPO
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* P1-5: Cross-Modal Audio Flywheel (TTS -> ASR & ASR+UTMOS+WeSpeaker -> TTS DPO) */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-black/8 bg-white p-4 xl:col-span-5 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
              <AudioWaveform className="h-4 w-4 text-emerald-600" />
              Audio Cross-Modal Flywheel (TTS ↔ ASR)
            </h2>
            <span className="font-mono text-[10px] text-[#7D7B74]">POST /v1/train/audio-flywheel</span>
          </div>
          <p className="text-xs text-[#6B6A64] dark:text-[#9E9C94]">
            Bootstrap domain ASR LoRA datasets from zero recordings using multi-speaker TTS + UTMOS
            filtering, or mine TTS DPO pairs from ASR WER + UTMOS + WeSpeaker speaker similarity.
          </p>

          {/* Mode Switcher for all 3 Audio Flywheel pipelines */}
          <div className="inline-flex w-fit rounded-xl border border-black/10 bg-[#FAF9F5] p-0.5 text-[11px] dark:border-white/12 dark:bg-[#141413]">
            {(
              [
                ["plan_tts_synth", "1. Plan TTS"],
                ["tts_to_asr", "2. TTS → ASR Gate"],
                ["mine_tts_dpo", "3. Mine TTS DPO"],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => {
                  setAudioMode(m);
                  setAudioResult(null);
                }}
                className={`rounded-lg px-2.5 py-1 font-medium transition ${
                  audioMode === m
                    ? "bg-white text-emerald-700 shadow-2xs dark:bg-[#242320] dark:text-emerald-300"
                    : "text-[#6B6A64]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {audioMode === "plan_tts_synth" ? (
            <>
              <label className="flex flex-col gap-1 text-xs">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  Domain Vocabulary / Phrases (one per line)
                </span>
                <textarea
                  rows={3}
                  value={phrasesText}
                  onChange={(e) => setPhrasesText(e.target.value)}
                  className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] p-2.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                />
              </label>
              <div className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                    Speaker Profiles (comma-separated)
                  </span>
                  <input
                    value={speakersText}
                    onChange={(e) => setSpeakersText(e.target.value)}
                    className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                    Output Dir
                  </span>
                  <input
                    value={audioOutDir}
                    onChange={(e) => setAudioOutDir(e.target.value)}
                    className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
              </div>
            </>
          ) : audioMode === "tts_to_asr" ? (
            <>
              <div className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                    Min UTMOS Gate
                  </span>
                  <input
                    value={ttsToAsrMinMos}
                    onChange={(e) => setTtsToAsrMinMos(e.target.value)}
                    className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                    ASR Dataset Output Dir
                  </span>
                  <input
                    value={audioOutDir}
                    onChange={(e) => setAudioOutDir(e.target.value)}
                    className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                  />
                </label>
              </div>
              <textarea
                rows={4}
                value={ttsToAsrJson}
                onChange={(e) => setTtsToAsrJson(e.target.value)}
                className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] p-2 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
              />
            </>
          ) : (
            <>
              <label className="flex flex-col gap-1 text-xs">
                <span className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                  TTS DPO Output Dir
                </span>
                <input
                  value={audioOutDir}
                  onChange={(e) => setAudioOutDir(e.target.value)}
                  className="rounded-xl border border-black/10 bg-[#FAF9F5] px-2.5 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
                />
              </label>
              <textarea
                rows={4}
                value={mineDpoJson}
                onChange={(e) => setMineDpoJson(e.target.value)}
                className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] p-2 font-mono text-[11px] dark:border-white/12 dark:bg-[#141413]"
              />
            </>
          )}

          <button
            type="button"
            disabled={audioBusy}
            onClick={() => void handleRunAudioFlywheel()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
          >
            {audioBusy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <AudioWaveform className="h-3.5 w-3.5" />
            )}
            {audioMode === "plan_tts_synth"
              ? "Plan TTS → ASR Synthesis Matrix"
              : audioMode === "tts_to_asr"
                ? "Filter by UTMOS & Build ASR Dataset"
                : "Mine Multi-Objective TTS SFT + DPO"}
          </button>
          {audioResult && (
            <div className="space-y-2 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.05] px-3 py-2 font-mono text-[11px] text-emerald-800 dark:text-emerald-200">
              <div className="flex items-center gap-1.5">
                <ShieldCheck className="h-4 w-4 shrink-0" />
                <span className="truncate">
                  {audioMode === "plan_tts_synth"
                    ? `Scheduled ${String(Array.isArray(audioResult.jobs) ? audioResult.jobs.length : (audioResult.count ?? 0))} clips`
                    : JSON.stringify(audioResult).slice(0, 160)}
                </span>
              </div>
              {onSelectDataset &&
                (typeof audioResult.trainPath === "string" ||
                  typeof audioResult.dpoPath === "string" ||
                  typeof audioResult.sftPath === "string") && (
                  <div className="flex flex-wrap gap-1.5">
                    {typeof audioResult.trainPath === "string" && (
                      <button
                        type="button"
                        onClick={() =>
                          onSelectDataset(
                            audioResult.trainPath as string,
                            typeof audioResult.evalPath === "string"
                              ? (audioResult.evalPath as string)
                              : undefined,
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 font-sans text-[11px] font-semibold text-white hover:bg-[#c56343]"
                      >
                        Train on ASR Split <ArrowRight className="h-3 w-3" />
                      </button>
                    )}
                    {typeof audioResult.dpoPath === "string" && (
                      <button
                        type="button"
                        onClick={() => onSelectDataset(audioResult.dpoPath as string)}
                        className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 font-sans text-[11px] font-semibold text-white hover:bg-[#c56343]"
                      >
                        Train on TTS DPO <ArrowRight className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                )}
            </div>
          )}
        </div>
      </div>

      {/* P0-2: Standalone Task-Level Eval & Regression Gate Runner */}
      <div className="w-full min-w-0 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
        <TaskEvalGateCard comparisons={[]} onError={onError} />
      </div>

      {/* Wave 3: Token Loss-Mask Microscope & Zero-Python GGUF v3 Export */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 xl:grid-cols-2">
        <TokenMaskMicroscope />
        <div className="w-full min-w-0 space-y-3 rounded-2xl border border-black/8 bg-white p-4 dark:border-white/10 dark:bg-[#1A1917]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                Pure-Rust GGUF v3 Exporter
              </h3>
              <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
                Zero-Python export from merged Safetensors directly to llama.cpp / Ollama GGUF v3
                (F16 / Q8_0 / Q4_0).
              </p>
            </div>
            <span className="font-mono text-[10px] text-[#7D7B74]">POST /v1/train/export-gguf</span>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
            <input
              value={ggufModelDir}
              onChange={(e) => setGgufModelDir(e.target.value)}
              placeholder="Merged Safetensors dir"
              className="sm:col-span-2 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
            <select
              value={ggufQuant}
              onChange={(e) => setGgufQuant(e.target.value as "f16" | "q8_0" | "q4_0")}
              className="rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            >
              <option value="q8_0">Q8_0 (high accuracy)</option>
              <option value="q4_0">Q4_0 (smallest)</option>
              <option value="f16">F16 (unquantized)</option>
            </select>
          </div>
          <div className="flex flex-wrap gap-2">
            <input
              value={ggufOutFile}
              onChange={(e) => setGgufOutFile(e.target.value)}
              placeholder="./model-q8_0.gguf"
              className="flex-1 rounded-xl border border-black/10 bg-[#FAF9F5] px-3 py-1.5 font-mono text-xs dark:border-white/12 dark:bg-[#141413]"
            />
            <button
              type="button"
              disabled={ggufBusy}
              onClick={() => void handleExportGguf()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#C96848] disabled:opacity-50"
            >
              {ggufBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              {ggufBusy ? "Exporting…" : "Export GGUF v3"}
            </button>
          </div>
          {ggufReport && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/[0.06] px-3 py-2 font-mono text-[11px] text-emerald-700 dark:text-emerald-300">
              {ggufReport.outFile} · {ggufReport.architecture} · {ggufReport.quant.toUpperCase()} ·{" "}
              {(ggufReport.totalBytes / (1024 * 1024)).toFixed(2)} MiB · {ggufReport.tensorCount}{" "}
              tensors · BLAKE3 {ggufReport.blake3Hex.slice(0, 12)}…
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
