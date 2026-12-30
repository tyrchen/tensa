import {
  Check,
  Copy,
  Download,
  FileAudio,
  Flame,
  History,
  Loader2,
  Mic,
  Pencil,
  RefreshCw,
  Scissors,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { copyTextToClipboard } from "../clipboard";
import { MicRecorder, type RecordedAudioResult } from "../components/studio/MicRecorder";
import { WaveformPlayer, type WaveformHighlight } from "../components/studio/WaveformPlayer";
import {
  deleteArtifact,
  fetchHistory,
  formatTimeAgo,
  type HistoryEntry,
} from "../runtimeApi";
import { promoteFlywheelFeedback, submitFlywheelFeedback } from "../trainApi";
import type { PromotedTrainDataset } from "./DecidePage";

interface TranscribePageProps {
  onModelActivity: () => void;
  onPromoteToTrain?: (dataset: PromotedTrainDataset) => void;
}

type AsrMode = "dual" | "transcribe" | "align";

interface WordTimestamp {
  text: string;
  start: number;
  end: number;
}

interface FillerSpan {
  text: string;
  start: number;
  end: number;
  word_indices?: number[];
}

interface DiffSegment {
  op?: string;
  kind?: string;
  text: string;
  start?: number | null;
  end?: number | null;
}

interface TranscribeMetrics {
  audio_duration_s?: number;
  encoder_ms?: number;
  decoder_ms?: number;
  align_ms?: number;
  total_ms?: number;
  decode_tokens?: number;
  decode_tok_s?: number;
  realtime_factor?: number;
}

interface TranscribeResult {
  text: string;
  language?: string;
  duration?: number;
  words?: WordTimestamp[];
  metrics?: TranscribeMetrics;
}

interface DualResult {
  verbatim: string;
  clean: string;
  language?: string;
  words?: WordTimestamp[];
  diff?: DiffSegment[];
  fillers?: FillerSpan[];
  alignment_warning?: string | null;
  metrics?: TranscribeMetrics;
}

interface AlignResult {
  text: string;
  words?: WordTimestamp[];
  unaligned_words?: string[];
  alignment_warning?: string | null;
  metrics?: TranscribeMetrics;
}

const LANGUAGES = [
  { code: "auto", label: "Auto-detect" },
  { code: "en", label: "English (en)" },
  { code: "zh", label: "Chinese (zh)" },
  { code: "ja", label: "Japanese (ja)" },
  { code: "ko", label: "Korean (ko)" },
  { code: "de", label: "German (de)" },
  { code: "fr", label: "French (fr)" },
  { code: "es", label: "Spanish (es)" },
  { code: "it", label: "Italian (it)" },
  { code: "pt", label: "Portuguese (pt)" },
  { code: "nl", label: "Dutch (nl)" },
  { code: "pl", label: "Polish (pl)" },
  { code: "vi", label: "Vietnamese (vi)" },
  { code: "ar", label: "Arabic (ar)" },
  { code: "el", label: "Greek (el)" },
];

function isCjk(text: string): boolean {
  return /[\u3040-\u30ff\u3400-\u9fff]/.test(text);
}

function fmtSrtTime(sec: number, vtt = false): string {
  const s = Math.max(0, sec);
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = Math.floor(s % 60);
  const ms = Math.floor((s - Math.floor(s)) * 1000);
  const sep = vtt ? "." : ",";
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}${sep}${String(ms).padStart(3, "0")}`;
}

function wordsToSubtitles(words: WordTimestamp[], vtt: boolean): string {
  const header = vtt ? "WEBVTT\n\n" : "";
  if (words.length === 0) return header;
  const joined = words.map((w) => w.text).join("");
  const noSpace = isCjk(joined);
  const groupSize = noSpace ? 16 : 8;
  const blocks: string[] = [];
  for (let i = 0; i < words.length; i += groupSize) {
    const slice = words.slice(i, i + groupSize);
    const start = slice[0].start;
    const end = slice[slice.length - 1].end;
    const line = slice.map((w) => w.text).join(noSpace ? "" : " ");
    const idxLine = vtt ? "" : `${blocks.length + 1}\n`;
    blocks.push(`${idxLine}${fmtSrtTime(start, vtt)} --> ${fmtSrtTime(end, vtt)}\n${line}`);
  }
  return `${header}${blocks.join("\n\n")}\n`;
}

const ASR_SAMPLE_RATE = 16000;
const CLIENT_EXTRACT_THRESHOLD_BYTES = 16 * 1024 * 1024;
const SERVER_MAX_UPLOAD_BYTES = 128 * 1024 * 1024;
const VIDEO_EXT_RE = /\.(mp4|mov|m4v|webm|mkv|avi)$/i;

function shouldExtractAudioInBrowser(file: File): boolean {
  return (
    file.type.startsWith("video/") ||
    VIDEO_EXT_RE.test(file.name) ||
    file.size > CLIENT_EXTRACT_THRESHOLD_BYTES
  );
}

function encodeMonoPcm16Wav(samples: Float32Array, sampleRate: number): Blob {
  const numBytes = samples.length * 2;
  const buf = new ArrayBuffer(44 + numBytes);
  const view = new DataView(buf);
  const writeAscii = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i += 1) {
      view.setUint8(offset + i, s.charCodeAt(i));
    }
  };
  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + numBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(36, "data");
  view.setUint32(40, numBytes, true);
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function extractMono16kWav(file: File): Promise<File> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx || typeof OfflineAudioContext === "undefined") {
    throw new Error("Web Audio API is unavailable in this browser");
  }
  const raw = await file.arrayBuffer();
  const ctx = new AudioCtx();
  let decoded: AudioBuffer;
  try {
    decoded = await ctx.decodeAudioData(raw);
  } finally {
    await ctx.close().catch(() => {});
  }
  const targetFrames = Math.max(1, Math.ceil(decoded.duration * ASR_SAMPLE_RATE));
  const offline = new OfflineAudioContext(1, targetFrames, ASR_SAMPLE_RATE);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  const wavBlob = encodeMonoPcm16Wav(rendered.getChannelData(0), ASR_SAMPLE_RATE);
  const stem = file.name.replace(/\.[^.]+$/, "") || "audio";
  return new File([wavBlob], `${stem}.wav`, { type: "audio/wav" });
}

function triggerDownload(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function TranscribePage({ onModelActivity, onPromoteToTrain }: TranscribePageProps) {
  const [mode, setMode] = useState<AsrMode>("dual");
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const [language, setLanguage] = useState("auto");
  const [transcriptStyle, setTranscriptStyle] = useState<"verbatim" | "clean">("verbatim");
  const [referenceScript, setReferenceScript] = useState("");

  const [busy, setBusy] = useState(false);
  const [busyStage, setBusyStage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [asrEditOpen, setAsrEditOpen] = useState(false);
  const [asrCorrectionText, setAsrCorrectionText] = useState("");
  const [asrAudioPathInput, setAsrAudioPathInput] = useState("");
  const [asrFeedbackBusy, setAsrFeedbackBusy] = useState(false);
  const [asrSavedCount, setAsrSavedCount] = useState(0);
  const [asrSavedNotice, setAsrSavedNotice] = useState<string | null>(null);
  const extractedCacheRef = useRef<{ source: File; prepared: File } | null>(null);

  const [dualResult, setDualResult] = useState<DualResult | null>(null);
  const [transcribeResult, setTranscribeResult] = useState<TranscribeResult | null>(null);
  const [alignResult, setAlignResult] = useState<AlignResult | null>(null);

  const [playTime, setPlayTime] = useState(0);
  const [seekTarget, setSeekTarget] = useState<{
    time: number;
    autoplay?: boolean;
    nonce: number;
  } | null>(null);

  const [historyOpen, setHistoryOpen] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const refreshHistory = useCallback(async () => {
    const items = await fetchHistory("asr", 40);
    setHistory(items);
  }, []);

  useEffect(() => {
    void refreshHistory();
  }, [refreshHistory]);

  useEffect(() => {
    return () => {
      if (audioUrl && audioUrl.startsWith("blob:")) {
        URL.revokeObjectURL(audioUrl);
      }
    };
  }, [audioUrl]);

  const setLoadedFile = (file: File) => {
    if (audioUrl && audioUrl.startsWith("blob:")) {
      URL.revokeObjectURL(audioUrl);
    }
    setAudioFile(file);
    setAudioUrl(URL.createObjectURL(file));
    extractedCacheRef.current = null;
    setError(null);
  };

  const handleMicRecorded = (res: RecordedAudioResult) => {
    const file = new File([res.wavBlob], `mic-${Date.now()}.wav`, { type: "audio/wav" });
    setLoadedFile(file);
  };

  const seekAndPlay = (time: number) => {
    if (!Number.isFinite(time)) return;
    setSeekTarget((prev) => ({
      time: Math.max(0, time),
      autoplay: true,
      nonce: (prev?.nonce ?? 0) + 1,
    }));
  };

  const handleRun = async () => {
    if (!audioFile || busy) return;
    if (mode === "align" && !referenceScript.trim()) {
      setError("Please enter a reference script for 10ms forced alignment.");
      return;
    }
    setBusy(true);
    setBusyStage(null);
    setError(null);
    try {
      let uploadFile = audioFile;
      if (shouldExtractAudioInBrowser(audioFile)) {
        if (extractedCacheRef.current?.source === audioFile) {
          uploadFile = extractedCacheRef.current.prepared;
        } else {
          setBusyStage("Extracting 16 kHz audio…");
          try {
            const prepared = await extractMono16kWav(audioFile);
            extractedCacheRef.current = { source: audioFile, prepared };
            uploadFile = prepared;
          } catch (extractErr) {
            if (audioFile.size > SERVER_MAX_UPLOAD_BYTES) {
              const mb = (audioFile.size / (1024 * 1024)).toFixed(1);
              throw new Error(
                `File is ${mb} MiB (server limit 128 MiB) and browser could not extract its audio track: ${
                  extractErr instanceof Error ? extractErr.message : String(extractErr)
                }`,
              );
            }
          }
        }
      }
      if (uploadFile.size > SERVER_MAX_UPLOAD_BYTES) {
        const mb = (uploadFile.size / (1024 * 1024)).toFixed(1);
        throw new Error(`Extracted audio (${mb} MiB) exceeds the 128 MiB upload limit.`);
      }
      setBusyStage(null);

      const form = new FormData();
      form.append("file", uploadFile, uploadFile.name);
      form.append("language", language);

      if (mode === "dual") {
        form.append("timestamps", "true");
        const resp = await fetch("/v1/audio/transcribe/dual", {
          method: "POST",
          body: form,
        });
        if (!resp.ok) {
          const body = (await resp.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error ?? `HTTP ${resp.status}`);
        }
        const data = (await resp.json()) as DualResult;
        setDualResult(data);
      } else if (mode === "transcribe") {
        form.append("mode", transcriptStyle);
        form.append("timestamps", "true");
        form.append("response_format", "verbose_json");
        const resp = await fetch("/v1/audio/transcriptions", {
          method: "POST",
          body: form,
        });
        if (!resp.ok) {
          const body = (await resp.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error ?? `HTTP ${resp.status}`);
        }
        const data = (await resp.json()) as TranscribeResult;
        setTranscribeResult(data);
      } else {
        form.append("text", referenceScript.trim());
        const resp = await fetch("/v1/audio/align", {
          method: "POST",
          body: form,
        });
        if (!resp.ok) {
          const body = (await resp.json().catch(() => ({}))) as { error?: string };
          throw new Error(body.error ?? `HTTP ${resp.status}`);
        }
        const data = (await resp.json()) as AlignResult;
        setAlignResult(data);
      }
      onModelActivity();
      void refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
      setBusyStage(null);
    }
  };

  const handleLoadHistory = async (entry: HistoryEntry) => {
    try {
      const resp = await fetch(entry.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const payload = (await resp.json()) as {
        kind?: string;
        result?: unknown;
        text?: string;
        words?: WordTimestamp[];
        metrics?: TranscribeMetrics;
        language?: string;
      };
      if (payload.kind === "dual" && payload.result) {
        setMode("dual");
        setDualResult(payload.result as DualResult);
      } else if (payload.kind === "align" && payload.result) {
        setMode("align");
        setAlignResult(payload.result as AlignResult);
      } else {
        setMode("transcribe");
        setTranscribeResult({
          text: payload.text ?? "",
          language: payload.language,
          words: payload.words ?? [],
          metrics: payload.metrics,
        });
      }
      setHistoryOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteHistory = async (id: string) => {
    await deleteArtifact(id);
    await refreshHistory();
  };

  const activeWords = useMemo<WordTimestamp[]>(() => {
    if (mode === "dual") return dualResult?.words ?? [];
    if (mode === "transcribe") return transcribeResult?.words ?? [];
    return alignResult?.words ?? [];
  }, [mode, dualResult, transcribeResult, alignResult]);

  const activeMetrics = useMemo<TranscribeMetrics | null>(() => {
    if (mode === "dual") return dualResult?.metrics ?? null;
    if (mode === "transcribe") return transcribeResult?.metrics ?? null;
    return alignResult?.metrics ?? null;
  }, [mode, dualResult, transcribeResult, alignResult]);

  const activePlainText = useMemo(() => {
    if (mode === "dual") return dualResult?.clean ?? "";
    if (mode === "transcribe") return transcribeResult?.text ?? "";
    return alignResult?.text ?? "";
  }, [mode, dualResult, transcribeResult, alignResult]);

  const fillerHighlights = useMemo<WaveformHighlight[]>(() => {
    if (mode !== "dual" || !dualResult?.fillers) return [];
    return dualResult.fillers.map((f) => ({
      start: f.start,
      end: f.end,
      label: f.text,
    }));
  }, [mode, dualResult]);

  const trimmableSecs = useMemo(() => {
    if (!dualResult?.fillers) return 0;
    return dualResult.fillers.reduce(
      (acc, f) => acc + Math.max(0, (f.end ?? 0) - (f.start ?? 0)),
      0,
    );
  }, [dualResult]);

  const activePayloadForJson =
    mode === "dual" ? dualResult : mode === "transcribe" ? transcribeResult : alignResult;

  const stemName = (audioFile?.name ?? "transcript").replace(/\.[^.]+$/, "");

  const handleCopy = async () => {
    if (!activePlainText) return;
    const ok = await copyTextToClipboard(activePlainText);
    if (ok) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  const diffSegments = useMemo<DiffSegment[]>(() => {
    if (!dualResult) return [];
    if (Array.isArray(dualResult.diff) && dualResult.diff.length > 0) {
      return dualResult.diff;
    }
    return (dualResult.words ?? []).map((w) => ({
      op: "equal",
      text: w.text,
      start: w.start,
      end: w.end,
    }));
  }, [dualResult]);

  return (
    <div className="relative flex h-full w-full min-h-0 min-w-0 overflow-hidden bg-[#FAF9F5] dark:bg-[#141413]">
      {/* Left Control Column */}
      <aside className="flex w-[360px] shrink-0 flex-col overflow-y-auto border-r border-[#E5E2D9] bg-[#F5F3EC]/70 p-4 dark:border-[#2A2A27] dark:bg-[#181816]">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h1 className="font-serif-editorial text-lg font-semibold tracking-tight text-[#141413] dark:text-[#F4F3EE]">
              Cohere Transcribe 2
            </h1>
            <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              15-language ASR, CutDesk dual filler diff &amp; 10ms alignment
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setHistoryOpen((v) => !v);
              void refreshHistory();
            }}
            className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-white px-2.5 py-1 text-[11px] font-medium text-[#57564F] transition hover:border-[#D97757]/60 dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#B5B3AB]"
          >
            <History className="h-3.5 w-3.5" />
            History ({history.length})
          </button>
        </div>

        {/* 3-Mode Segmented Tabs */}
        <div className="grid grid-cols-3 gap-1 rounded-xl border border-[#E5E2D9] bg-[#ECE9DF]/70 p-1 dark:border-[#2E2E2B] dark:bg-[#141413]">
          {(
            [
              { id: "dual", label: "Dual Diff" },
              { id: "transcribe", label: "Transcribe" },
              { id: "align", label: "Align 10ms" },
            ] as const
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setMode(m.id)}
              className={`rounded-lg px-2 py-1.5 text-xs font-medium transition ${
                mode === m.id
                  ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                  : "text-[#6B6A64] hover:text-[#141413] dark:text-[#9E9C94] dark:hover:text-[#F4F3EE]"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        {/* Audio Input Dropzone + Mic Recorder */}
        <div className="mt-4 space-y-2.5 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const file = e.dataTransfer.files?.[0];
              if (file) setLoadedFile(file);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-xl border-2 border-dashed p-3.5 text-center transition ${
              dragOver
                ? "border-[#D97757] bg-[#D97757]/10"
                : "border-[#DFDCD2] bg-[#FAF9F5] hover:border-[#D97757]/60 dark:border-[#2E2E2B] dark:bg-[#141413]"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) setLoadedFile(file);
              }}
            />
            {audioFile ? (
              <div className="flex items-center justify-center gap-2 text-xs">
                <FileAudio className="h-4 w-4 shrink-0 text-[#D97757]" />
                <span className="truncate font-medium text-[#141413] dark:text-[#F4F3EE]">
                  {audioFile.name}
                </span>
                <span className="shrink-0 font-mono text-[10px] text-[#8C8A82]">
                  {(audioFile.size / 1024).toFixed(0)} KB
                </span>
              </div>
            ) : (
              <div>
                <Upload className="mx-auto mb-1 h-5 w-5 text-[#D97757]" />
                <div className="text-xs font-medium text-[#141413] dark:text-[#F4F3EE]">
                  Drop audio or click to browse
                </div>
                <div className="mt-0.5 text-[10px] text-[#8C8A82]">
                  WAV, MP3, FLAC, M4A, OGG, WebM
                </div>
              </div>
            )}
          </div>

          <div className="border-t border-[#ECE9DF] pt-2.5 dark:border-[#2A2A27]">
            <MicRecorder
              compact
              rawFidelity={false}
              onRecorded={handleMicRecorded}
              onError={(msg) => setError(msg)}
              startLabel="Record Mic"
              stopLabel="Stop"
            />
          </div>
        </div>

        {/* Language & Mode-specific Parameters */}
        <div className="mt-4 space-y-3 rounded-2xl border border-[#E5E2D9] bg-white p-3.5 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
          <label className="block space-y-1">
            <span className="text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
              Language (15 supported)
            </span>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="w-full rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-2 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
            >
              {LANGUAGES.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.label}
                </option>
              ))}
            </select>
          </label>

          {mode === "transcribe" && (
            <div className="space-y-1.5">
              <span className="block text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                Transcript Style
              </span>
              <div className="grid grid-cols-2 gap-1.5">
                {(["verbatim", "clean"] as const).map((st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setTranscriptStyle(st)}
                    className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium capitalize transition ${
                      transcriptStyle === st
                        ? "border-[#D97757] bg-[#D97757]/12 text-[#C66545] dark:text-[#E89174]"
                        : "border-[#E5E2D9] text-[#6B6A64] dark:border-[#2E2E2B] dark:text-[#9E9C94]"
                    }`}
                  >
                    {st}
                  </button>
                ))}
              </div>
            </div>
          )}

          {mode === "align" && (
            <label className="block space-y-1">
              <span className="text-xs font-medium text-[#57564F] dark:text-[#B5B3AB]">
                Reference Script (Decoder-Free 10ms Alignment)
              </span>
              <textarea
                rows={5}
                value={referenceScript}
                onChange={(e) => setReferenceScript(e.target.value)}
                placeholder="Paste the exact spoken transcript to align every word at 10ms resolution…"
                className="w-full rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-2.5 text-xs leading-relaxed outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
              />
            </label>
          )}
        </div>

        {error && (
          <div className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-300">
            {error}
          </div>
        )}

        <button
          type="button"
          disabled={busy || !audioFile}
          onClick={() => void handleRun()}
          className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#D97757] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#C66545] disabled:cursor-not-allowed disabled:opacity-45"
        >
          {busy ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : mode === "dual" ? (
            <Scissors className="h-4 w-4" />
          ) : (
            <Sparkles className="h-4 w-4" />
          )}
          {busy
            ? (busyStage ?? "Analyzing Audio…")
            : mode === "dual"
              ? "Run Dual CutDesk Diff"
              : mode === "transcribe"
                ? "Transcribe Audio"
                : "Align Words (10ms)"}
        </button>
      </aside>

      {/* Right Main Waveform + Word-Synced Result Workspace */}
      <section className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto p-5">
        <div className="w-full space-y-4">
          {/* Interactive Waveform Player with Filler Highlight Overlay */}
          <WaveformPlayer
            src={audioUrl}
            highlights={fillerHighlights}
            seekTarget={seekTarget}
            onTimeUpdate={(t) => setPlayTime(t)}
            height={88}
            extraControls={
              fillerHighlights.length > 0 ? (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-red-500/12 px-2.5 py-0.5 font-mono text-[11px] font-medium text-red-600 dark:text-red-400">
                  <Scissors className="h-3 w-3" />
                  {fillerHighlights.length} filler spans · {trimmableSecs.toFixed(2)}s trimmable
                </span>
              ) : null
            }
          />

          {/* Telemetry & Export Bar */}
          {activePayloadForJson && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white px-4 py-2.5 text-xs dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
                {activeMetrics?.realtime_factor !== undefined && (
                  <span className="rounded-md bg-[#D97757]/15 px-2 py-0.5 font-semibold text-[#C66545] dark:text-[#E89174]">
                    {activeMetrics.realtime_factor.toFixed(1)}× realtime
                  </span>
                )}
                {activeMetrics?.encoder_ms !== undefined && (
                  <span>enc {activeMetrics.encoder_ms.toFixed(0)}ms</span>
                )}
                {activeMetrics?.decoder_ms !== undefined && (
                  <span>
                    · dec {activeMetrics.decoder_ms.toFixed(0)}ms
                    {activeMetrics.decode_tok_s
                      ? ` (${activeMetrics.decode_tok_s.toFixed(0)} tok/s)`
                      : ""}
                  </span>
                )}
                {activeMetrics?.align_ms !== undefined && (
                  <span>· align {activeMetrics.align_ms.toFixed(0)}ms</span>
                )}
                {activeMetrics?.total_ms !== undefined && (
                  <span>· total {activeMetrics.total_ms.toFixed(0)}ms</span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void handleCopy()}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                >
                  {copied ? (
                    <Check className="h-3 w-3 text-emerald-500" />
                  ) : (
                    <Copy className="h-3 w-3" />
                  )}
                  {copied ? "Copied" : "Copy"}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    triggerDownload(activePlainText, `${stemName}.txt`, "text/plain;charset=utf-8")
                  }
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium transition hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                >
                  <Download className="h-3 w-3" />
                  TXT
                </button>
                <button
                  type="button"
                  disabled={activeWords.length === 0}
                  onClick={() =>
                    triggerDownload(
                      wordsToSubtitles(activeWords, false),
                      `${stemName}.srt`,
                      "text/plain;charset=utf-8",
                    )
                  }
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium transition hover:bg-[#F5F3EC] disabled:opacity-40 dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                >
                  <Download className="h-3 w-3" />
                  SRT
                </button>
                <button
                  type="button"
                  disabled={activeWords.length === 0}
                  onClick={() =>
                    triggerDownload(
                      wordsToSubtitles(activeWords, true),
                      `${stemName}.vtt`,
                      "text/vtt;charset=utf-8",
                    )
                  }
                  className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] px-2.5 py-1 text-[11px] font-medium transition hover:bg-[#F5F3EC] disabled:opacity-40 dark:border-[#2E2E2B] dark:hover:bg-[#262624]"
                >
                  <Download className="h-3 w-3" />
                  VTT
                </button>
                <button
                  type="button"
                  onClick={() =>
                    triggerDownload(
                      JSON.stringify(activePayloadForJson, null, 2),
                      `${stemName}.json`,
                      "application/json",
                    )
                  }
                  className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-[#C66545]"
                >
                  <Download className="h-3 w-3" />
                  JSON
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setAsrEditOpen((v) => {
                      const next = !v;
                      if (next) {
                        setAsrCorrectionText(activePlainText);
                        setAsrAudioPathInput(audioFile?.name ?? `${stemName}.wav`);
                      }
                      return next;
                    });
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-emerald-600/35 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 transition hover:bg-emerald-500/20 dark:text-emerald-300"
                >
                  <Pencil className="h-3 w-3" />
                  Correct → ASR Flywheel
                </button>
              </div>
            </div>
          )}

          {/* Inline ASR Transcript Correction -> Flywheel */}
          {asrEditOpen && activePlainText && (
            <div className="space-y-2.5 rounded-2xl border border-emerald-600/30 bg-emerald-500/[0.04] p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 font-semibold text-emerald-800 dark:text-emerald-200">
                  <Flame className="h-3.5 w-3.5 text-[#D97757]" />
                  Correct Transcript for ASR LoRA Fine-Tuning
                </span>
                <div className="flex items-center gap-2">
                  {asrSavedNotice && (
                    <span className="text-[11px] text-emerald-700 dark:text-emerald-300">
                      {asrSavedNotice}
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() => setAsrEditOpen(false)}
                    className="rounded p-0.5 text-[#6B6A64] hover:bg-black/8"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
              <input
                value={asrAudioPathInput}
                onChange={(e) => setAsrAudioPathInput(e.target.value)}
                placeholder="Audio file path on disk (e.g. ./clips/sample.wav)"
                className="w-full rounded-xl border border-[#E5E2D9] bg-white px-3 py-1.5 font-mono text-xs dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
              />
              <textarea
                rows={3}
                value={asrCorrectionText}
                onChange={(e) => setAsrCorrectionText(e.target.value)}
                className="w-full rounded-xl border border-[#E5E2D9] bg-white p-2.5 text-xs dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
              />
              <div className="flex flex-wrap items-center justify-end gap-2">
                <button
                  type="button"
                  disabled={asrFeedbackBusy || !asrCorrectionText.trim()}
                  onClick={async () => {
                    setAsrFeedbackBusy(true);
                    setError(null);
                    try {
                      const trimmed = asrCorrectionText.trim();
                      const changed = trimmed !== activePlainText.trim();
                      const res = await submitFlywheelFeedback({
                        source: "asr",
                        rating: changed ? "corrected" : "positive",
                        modelId: "cohere-asr",
                        prompt: asrAudioPathInput.trim() || audioFile?.name || "audio.wav",
                        originalOutput: activePlainText,
                        ...(changed ? { idealOutput: trimmed } : {}),
                        metadata: {
                          audioPath: asrAudioPathInput.trim() || audioFile?.name || "audio.wav",
                          language,
                        },
                      });
                      setAsrSavedCount(res.summary.asr);
                      setAsrSavedNotice(
                        `Saved to ASR flywheel (${res.summary.asr} clip${res.summary.asr === 1 ? "" : "s"} curated).`,
                      );
                    } catch (e) {
                      setError(e instanceof Error ? e.message : String(e));
                    } finally {
                      setAsrFeedbackBusy(false);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                >
                  {asrFeedbackBusy ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Check className="h-3.5 w-3.5" />
                  )}
                  Save ASR Correction
                </button>
                {asrSavedCount > 0 && onPromoteToTrain && (
                  <button
                    type="button"
                    disabled={asrFeedbackBusy}
                    onClick={async () => {
                      setAsrFeedbackBusy(true);
                      setError(null);
                      try {
                        const promoted = await promoteFlywheelFeedback({
                          source: "asr",
                          format: "asr",
                        });
                        onPromoteToTrain({
                          trainPath: promoted.datasetPath,
                          inlineJsonl: promoted.inlineJsonl,
                          track: "asr",
                          nonce: Date.now(),
                        });
                      } catch (e) {
                        setError(e instanceof Error ? e.message : String(e));
                      } finally {
                        setAsrFeedbackBusy(false);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#D97757] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#c56343] disabled:opacity-50"
                  >
                    <Flame className="h-3.5 w-3.5" />
                    Train ASR LoRA ({asrSavedCount}) →
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Mode-Specific Results */}
          {mode === "dual" && dualResult ? (
            <div className="space-y-4">
              {/* Interactive Verbatim vs Clean Diff */}
              <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    Verbatim vs Clean Interactive Diff (click any word to seek)
                  </span>
                  <div className="flex items-center gap-2 text-[10px]">
                    <span className="rounded bg-red-500/15 px-1.5 py-0.5 text-red-600 line-through dark:text-red-400">
                      Removed filler
                    </span>
                    <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-700 dark:text-emerald-300">
                      Normalized
                    </span>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1 text-sm leading-relaxed">
                  {diffSegments.map((seg, idx) => {
                    const kind = (seg.op ?? seg.kind ?? "equal").toLowerCase();
                    const hasTime =
                      typeof seg.start === "number" && typeof seg.end === "number";
                    const isActive =
                      hasTime &&
                      playTime >= (seg.start as number) &&
                      playTime <= (seg.end as number);

                    if (kind === "delete" || kind === "removed") {
                      return (
                        <button
                          key={idx}
                          type="button"
                          title={
                            hasTime
                              ? `${(seg.start as number).toFixed(2)}s – ${(seg.end as number).toFixed(2)}s`
                              : "Removed filler"
                          }
                          onClick={() => hasTime && seekAndPlay(seg.start as number)}
                          className={`rounded-md px-1.5 py-0.5 line-through transition ${
                            isActive
                              ? "bg-red-600 text-white"
                              : "bg-red-500/15 text-red-700 hover:bg-red-500/25 dark:text-red-300"
                          }`}
                        >
                          {seg.text}
                        </button>
                      );
                    }
                    if (kind === "insert" || kind === "inserted") {
                      return (
                        <span
                          key={idx}
                          className="rounded-md bg-emerald-500/15 px-1.5 py-0.5 text-emerald-700 dark:text-emerald-300"
                        >
                          {seg.text}
                        </span>
                      );
                    }
                    return (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => hasTime && seekAndPlay(seg.start as number)}
                        className={`rounded-md px-1 py-0.5 transition ${
                          isActive
                            ? "bg-[#D97757] text-white"
                            : "text-[#141413] hover:bg-[#F2EFE7] dark:text-[#F4F3EE] dark:hover:bg-[#262624]"
                        }`}
                      >
                        {seg.text}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Clean Transcript + Detected Filler Spans Side-by-Side */}
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <div className="mb-2 text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    Clean Transcript
                  </div>
                  <p className="font-serif-editorial text-sm leading-7 whitespace-pre-wrap text-[#141413] dark:text-[#F4F3EE]">
                    {dualResult.clean || "(empty)"}
                  </p>
                </div>

                <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <div className="mb-2 flex items-center justify-between text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    <span>Detected CutDesk Filler Spans</span>
                    <span className="font-mono text-[10px] text-[#8C8A82]">
                      {dualResult.fillers?.length ?? 0} spans
                    </span>
                  </div>
                  {!dualResult.fillers || dualResult.fillers.length === 0 ? (
                    <p className="text-xs text-[#8C8A82]">
                      No removable filler spans detected — recording is already clean.
                    </p>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {dualResult.fillers.map((f, i) => (
                        <button
                          key={i}
                          type="button"
                          onClick={() => seekAndPlay(f.start)}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/30 bg-red-500/10 px-2.5 py-1 text-xs text-red-700 transition hover:bg-red-500/20 dark:text-red-300"
                        >
                          <span className="font-medium">{f.text}</span>
                          <span className="font-mono text-[10px] opacity-80">
                            {f.start.toFixed(2)}s–{f.end.toFixed(2)}s
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : (mode === "transcribe" && transcribeResult) || (mode === "align" && alignResult) ? (
            <div className="space-y-4">
              <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                <div className="mb-2 text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {mode === "transcribe" ? "Transcript" : "Aligned Script"}
                </div>
                <p className="font-serif-editorial text-sm leading-7 whitespace-pre-wrap text-[#141413] dark:text-[#F4F3EE]">
                  {activePlainText || "(empty)"}
                </p>
              </div>

              {activeWords.length > 0 && (
                <div className="rounded-2xl border border-[#E5E2D9] bg-white p-4 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <div className="mb-2.5 flex items-center justify-between text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                    <span>Word Timestamps ({activeWords.length} words — click to jump)</span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {activeWords.map((w, idx) => {
                      const active = playTime >= w.start && playTime <= w.end;
                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => seekAndPlay(w.start)}
                          className={`inline-flex items-baseline gap-1 rounded-lg border px-2 py-1 text-xs transition ${
                            active
                              ? "border-[#D97757] bg-[#D97757] text-white"
                              : "border-[#E5E2D9] bg-[#FAF9F5] text-[#141413] hover:border-[#D97757]/60 dark:border-[#2E2E2B] dark:bg-[#141413] dark:text-[#F4F3EE]"
                          }`}
                        >
                          <span>{w.text}</span>
                          <span
                            className={`font-mono text-[9px] ${
                              active ? "text-white/85" : "text-[#8C8A82]"
                            }`}
                          >
                            {w.start.toFixed(2)}s
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-[#DFDCD2] bg-white/50 py-16 text-center dark:border-[#2E2E2B] dark:bg-[#181816]/50">
              <Mic className="mb-3 h-10 w-10 text-[#D97757]/60" />
              <h2 className="font-serif-editorial text-xl text-[#141413] dark:text-[#F4F3EE]">
                Ready to Transcribe &amp; Align
              </h2>
              <p className="mt-1 max-w-md text-xs text-[#6B6A64] dark:text-[#9E9C94]">
                Drop an audio file or record directly from your microphone on the left. Click any
                word or filler span in the result to jump straight to that timestamp on the
                waveform.
              </p>
            </div>
          )}
        </div>
      </section>

      {/* Slide-out History Drawer */}
      {historyOpen && (
        <aside className="absolute inset-y-0 right-0 z-30 flex w-80 flex-col border-l border-[#E5E2D9] bg-white shadow-2xl dark:border-[#2E2E2B] dark:bg-[#181816]">
          <div className="flex items-center justify-between border-b border-[#E5E2D9] px-4 py-3 dark:border-[#2A2A27]">
            <span className="text-xs font-semibold">ASR History ({history.length})</span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => void refreshHistory()}
                className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setHistoryOpen(false)}
                className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          <div className="flex-1 space-y-2 overflow-y-auto p-3">
            {history.length === 0 ? (
              <div className="py-8 text-center text-xs text-[#8C8A82]">
                No saved transcriptions yet.
              </div>
            ) : (
              history.map((item) => {
                const m = (item.metadata ?? {}) as Record<string, unknown>;
                const kind = typeof m.kind === "string" ? m.kind : "asr";
                const rtf = typeof m.realtimeFactor === "number" ? m.realtimeFactor : null;
                const preview = typeof m.preview === "string" ? m.preview : item.title;
                return (
                  <div
                    key={item.id}
                    className="group rounded-xl border border-[#E5E2D9] bg-[#FAF9F5] p-2.5 transition hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => void handleLoadHistory(item)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="flex items-center gap-1.5 font-mono text-[10px]">
                          <span className="rounded bg-[#D97757]/15 px-1.5 py-0.5 text-[#C66545] uppercase dark:text-[#E89174]">
                            {kind}
                          </span>
                          <span className="truncate font-sans font-medium text-[#141413] dark:text-[#F4F3EE]">
                            {item.title}
                          </span>
                        </div>
                        <p className="mt-1 line-clamp-2 text-[11px] text-[#57564F] dark:text-[#B5B3AB]">
                          {preview}
                        </p>
                        <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-[#8C8A82]">
                          {rtf !== null && <span>{rtf.toFixed(1)}× RT</span>}
                          <span>{formatTimeAgo(item.createdAtUnixS)}</span>
                        </div>
                      </button>
                      <button
                        type="button"
                        title="Delete entry"
                        onClick={() => void handleDeleteHistory(item.id)}
                        className="rounded p-1 text-[#8C8A82] opacity-0 transition hover:bg-red-500/15 hover:text-red-500 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
