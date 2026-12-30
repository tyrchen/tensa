import { ChotuTTS, type SynthesisResult, VOICES, type VoiceId } from "chotu-tts-web";
import chotuWasmJsUrl from "chotu-tts-web/wasm?url";
import chotuWasmBinUrl from "chotu-tts-web/wasm/chotu_tts_core_bg.wasm?url";
import {
  CheckCircle2,
  Download,
  Globe,
  Loader2,
  Play,
  Square,
  Volume2,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { WaveformPlayer } from "../../components/studio/WaveformPlayer";

const SAMPLE_PROMPTS: Array<{ label: string; voice: VoiceId; text: string }> = [
  {
    label: "中英科技混读",
    voice: "zf_wenjing",
    text: "我们用纯 Rust 把整套 Chotu-TTS 语音引擎压进了 64 KB 的 WebAssembly SIMD，直接在浏览器本地实现 10 毫秒开口、零 GPU 占用的中英双语朗读。",
  },
  {
    label: "男声研发播报",
    voice: "zm_zheyuan",
    text: "各位听众晚上好。Chotu-TTS 搭配 909 KB 量化权重与无损二进制词典，完全在本地浏览器合成，无需占用 Tensa 服务端显存。",
  },
  {
    label: "女声散文",
    voice: "zf_wenjing",
    text: "清晨的阳光透过窗帘洒在书桌上，空气中飘散着淡淡的咖啡香气，新的一天充满了希望。",
  },
  {
    label: "English Studio",
    voice: "af_heart",
    text: "Chotu-TTS runs entirely inside your browser via a 64 KB pure-Rust WebAssembly SIMD engine, leaving your GPU free for large language models.",
  },
];

type Precision = "i8" | "fp32";

export function ChotuTtsWorkbench() {
  const [precision, setPrecision] = useState<Precision>("i8");
  const [voice, setVoice] = useState<VoiceId>("zf_wenjing");
  const [text, setText] = useState(SAMPLE_PROMPTS[0].text);

  const [engineState, setEngineState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [simdEnabled, setSimdEnabled] = useState<boolean | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SynthesisResult | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);

  const ttsRef = useRef<ChotuTTS | null>(null);
  const loadedPrecisionRef = useRef<Precision | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Release blob URLs and Web Audio / WASM handles cleanly on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      if (ttsRef.current) {
        void ttsRef.current.dispose();
        ttsRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const ensureEngine = useCallback(async (targetPrecision: Precision): Promise<ChotuTTS> => {
    if (ttsRef.current && loadedPrecisionRef.current === targetPrecision) {
      return ttsRef.current;
    }
    if (ttsRef.current) {
      await ttsRef.current.dispose();
      ttsRef.current = null;
      loadedPrecisionRef.current = null;
    }
    setEngineState("loading");
    setError(null);
    try {
      const instance = await ChotuTTS.create({
        precision: targetPrecision,
        wasmJsUrl: chotuWasmJsUrl,
        wasmUrl: chotuWasmBinUrl,
      });
      ttsRef.current = instance;
      loadedPrecisionRef.current = targetPrecision;
      setSimdEnabled(instance.simdEnabled);
      setEngineState("ready");
      return instance;
    } catch (err) {
      setEngineState("error");
      const msg = err instanceof Error ? err.message : String(err);
      setError(`Failed to load Chotu-TTS browser engine: ${msg}`);
      throw err;
    }
  }, []);

  const handlePrecisionChange = useCallback(
    async (next: Precision) => {
      if (next === precision) return;
      abortRef.current?.abort();
      setPrecision(next);
      if (ttsRef.current) {
        try {
          await ensureEngine(next);
        } catch {
          // error state already recorded
        }
      }
    },
    [precision, ensureEngine],
  );

  const handleSpeak = useCallback(async () => {
    const clean = text.trim();
    if (!clean || busy) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    setError(null);
    try {
      const tts = await ensureEngine(precision);
      const res = await tts.speak(clean, { voice, signal: ctrl.signal });
      if (ctrl.signal.aborted) return;
      setResult(res);
      setAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(res.wav);
      });
    } catch (err) {
      if (!ctrl.signal.aborted) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setBusy(false);
    }
  }, [text, busy, precision, voice, ensureEngine]);

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
    ttsRef.current?.stop();
    setBusy(false);
  }, []);

  const handleDownload = useCallback(() => {
    if (!audioUrl) return;
    const a = document.createElement("a");
    a.href = audioUrl;
    a.download = `chotu_v03_${voice}_${precision}.wav`;
    a.click();
  }, [audioUrl, voice, precision]);

  const zhVoices = VOICES.filter((v) => v.lang === "zh-en");
  const enVoices = VOICES.filter((v) => v.lang !== "zh-en");

  return (
    <div className="flex min-h-0 w-full min-w-0 flex-1 flex-col overflow-y-auto px-5 py-4">
      {/* Compact Browser-Native Banner */}
      <div className="mb-4 flex w-full flex-wrap items-center justify-between gap-3 rounded-xl border border-[#E5E2D9] bg-white/90 px-4 py-2.5 dark:border-[#2A2A27] dark:bg-[#1B1B19]">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-[#D97757]/15 text-[#D97757]">
            <Globe className="h-4 w-4" />
          </span>
          <div className="text-xs">
            <div className="font-medium text-[#141413] dark:text-[#F4F3EE]">
              100% Client-Side Browser TTS · Zero GPU / Zero Server Load
            </div>
            <div className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              64 KB Pure-Rust WASM SIMD + {precision === "i8" ? "909 KB INT8" : "3.33 MB FP32"} weights ·{" "}
              {engineState === "ready"
                ? `Ready (${simdEnabled ? "SIMD128" : "WASM"})`
                : engineState === "loading"
                  ? "Loading browser engine & weights…"
                  : "Lazy-loaded on first playback"}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg border border-[#E5E2D9] bg-[#F5F3EC] p-0.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
            <button
              type="button"
              onClick={() => void handlePrecisionChange("i8")}
              className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                precision === "i8"
                  ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                  : "text-[#6B6A64] dark:text-[#9E9C94]"
              }`}
            >
              INT8 · 0.91 MB
            </button>
            <button
              type="button"
              onClick={() => void handlePrecisionChange("fp32")}
              className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                precision === "fp32"
                  ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                  : "text-[#6B6A64] dark:text-[#9E9C94]"
              }`}
            >
              FP32 · 3.33 MB
            </button>
          </div>
          {engineState === "ready" && (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Local Ready
            </span>
          )}
        </div>
      </div>

      {/* Main Responsive Two-Column Workspace (full viewport width) */}
      <div className="grid w-full min-w-0 grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Text, Presets, Controls & Waveform */}
        <div className="flex min-w-0 flex-col gap-4 lg:col-span-7">
          <div className="flex flex-col gap-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs dark:border-[#2A2A27] dark:bg-[#1B1B19]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
                Input Script (Mandarin / English / Code-Switching)
              </span>
              <div className="flex flex-wrap gap-1.5">
                {SAMPLE_PROMPTS.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    onClick={() => {
                      setText(sample.text);
                      setVoice(sample.voice);
                    }}
                    className="rounded-full border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-0.5 text-[11px] text-[#4A4944] transition hover:border-[#D97757] hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#C5C3BA] dark:hover:text-[#F4F3EE]"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  void handleSpeak();
                }
              }}
              rows={5}
              placeholder="输入中文、英文或中英混读文本，Cmd/Ctrl + Enter 立即本地流式朗读…"
              className="w-full resize-y rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-3 text-sm leading-relaxed text-[#141413] outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
            />

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={busy || !text.trim()}
                  onClick={() => void handleSpeak()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#C66546] disabled:opacity-50"
                >
                  {busy || engineState === "loading" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Play className="h-3.5 w-3.5 fill-current" />
                  )}
                  {engineState === "loading"
                    ? "Loading 64 KB WASM…"
                    : busy
                      ? "Streaming…"
                      : "Stream Locally"}
                </button>
                <button
                  type="button"
                  onClick={handleStop}
                  disabled={!busy}
                  className="inline-flex items-center gap-1 rounded-xl border border-[#E5E2D9] px-3 py-2 text-xs font-medium text-[#4A4944] transition hover:bg-[#F5F3EC] disabled:opacity-40 dark:border-[#2E2E2B] dark:text-[#C5C3BA] dark:hover:bg-[#262624]"
                >
                  <Square className="h-3 w-3 fill-current" />
                  Stop
                </button>
              </div>

              {audioUrl && (
                <button
                  type="button"
                  onClick={handleDownload}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#E5E2D9] px-3 py-2 text-xs font-medium text-[#141413] transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:text-[#F4F3EE] dark:hover:bg-[#262624]"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download WAV
                </button>
              )}
            </div>

            {error && (
              <div className="rounded-lg border border-red-300/70 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/40 dark:text-red-300">
                {error}
              </div>
            )}
          </div>

          {/* Metrics & Waveform Output */}
          <div className="flex flex-col gap-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs dark:border-[#2A2A27] dark:bg-[#1B1B19]">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <div className="rounded-xl bg-[#FAF9F5] p-2.5 dark:bg-[#141413]">
                <div className="text-[10px] font-medium uppercase text-[#6B6A64] dark:text-[#9E9C94]">
                  TTFA
                </div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-[#D97757]">
                  {result ? `${result.ttfaMs.toFixed(1)} ms` : "—"}
                </div>
              </div>
              <div className="rounded-xl bg-[#FAF9F5] p-2.5 dark:bg-[#141413]">
                <div className="text-[10px] font-medium uppercase text-[#6B6A64] dark:text-[#9E9C94]">
                  Speed
                </div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {result ? `${result.xrt.toFixed(1)}× RT` : "—"}
                </div>
              </div>
              <div className="rounded-xl bg-[#FAF9F5] p-2.5 dark:bg-[#141413]">
                <div className="text-[10px] font-medium uppercase text-[#6B6A64] dark:text-[#9E9C94]">
                  Duration
                </div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {result ? `${result.audioSec.toFixed(2)} s` : "—"}
                </div>
              </div>
              <div className="rounded-xl bg-[#FAF9F5] p-2.5 dark:bg-[#141413]">
                <div className="text-[10px] font-medium uppercase text-[#6B6A64] dark:text-[#9E9C94]">
                  Total Synth
                </div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {result ? `${result.totalMs.toFixed(0)} ms` : "—"}
                </div>
              </div>
            </div>

            <WaveformPlayer src={audioUrl} height={72} compact />

            {result?.ipa && (
              <details className="rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] px-3 py-2 text-xs dark:border-[#2E2E2B] dark:bg-[#141413]">
                <summary className="cursor-pointer font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                  Bilingual IPA Phonemes (179-token vocabulary)
                </summary>
                <div className="mt-2 break-all font-mono text-[11px] leading-relaxed text-[#141413] dark:text-[#E5E3DA]">
                  {result.ipa}
                </div>
              </details>
            )}
          </div>
        </div>

        {/* Right: 10 Voices (896 B each) */}
        <div className="flex min-w-0 flex-col gap-3 rounded-2xl border border-[#E5E2D9] bg-white p-4 shadow-2xs lg:col-span-5 dark:border-[#2A2A27] dark:bg-[#1B1B19]">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[#6B6A64] dark:text-[#9E9C94]">
              <Volume2 className="h-3.5 w-3.5" />
              Voices (10 · 896 B each)
            </span>
            <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              <Zap className="h-3 w-3 text-[#D97757]" />
              24 kHz PCM
            </span>
          </div>

          <div className="text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
            Mandarin + Code-Switching
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {zhVoices.map((v) => (
              <button
                key={v.id}
                type="button"
                onClick={() => setVoice(v.id)}
                className={`flex flex-col items-start rounded-xl border p-2.5 text-left transition ${
                  voice === v.id
                    ? "border-[#D97757] bg-[#D97757]/10 text-[#141413] dark:text-[#F4F3EE]"
                    : "border-[#E5E2D9] bg-[#FAF9F5] text-[#4A4944] hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#C5C3BA]"
                }`}
              >
                <div className="flex w-full items-center justify-between gap-1">
                  <span className="text-xs font-semibold">{v.name}</span>
                  <span className="rounded-full bg-black/5 px-1.5 py-0.5 font-mono text-[10px] dark:bg-white/10">
                    ZH+EN
                  </span>
                </div>
                <span className="mt-0.5 text-[11px] opacity-75">{v.description}</span>
              </button>
            ))}
          </div>

          <div className="mt-1 text-[11px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
            English Studio Voices
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {enVoices.map((v) => (
              <button
                key={v.id}
                type="button"
                onClick={() => setVoice(v.id)}
                className={`flex flex-col items-start rounded-xl border p-2.5 text-left transition ${
                  voice === v.id
                    ? "border-[#D97757] bg-[#D97757]/10 text-[#141413] dark:text-[#F4F3EE]"
                    : "border-[#E5E2D9] bg-[#FAF9F5] text-[#4A4944] hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#C5C3BA]"
                }`}
              >
                <div className="flex w-full items-center justify-between gap-1">
                  <span className="text-xs font-semibold">{v.name}</span>
                  <span className="rounded-full bg-black/5 px-1.5 py-0.5 font-mono text-[10px] uppercase dark:bg-white/10">
                    {v.lang}
                  </span>
                </div>
                <span className="mt-0.5 text-[11px] opacity-75">{v.description}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
