import { AudioLines, Cpu, Globe, Sparkles, Waves } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { ModelSnapshot } from "../runtimeApi";
import { ChotuTtsWorkbench } from "./speech/ChotuTtsWorkbench";
import { CosyVoice3Workbench } from "./speech/CosyVoice3Workbench";
import { F5TtsWorkbench, type F5TtsVoiceDto } from "./speech/F5TtsWorkbench";
import { IndexTtsWorkbench, type IndexTtsVoiceDto } from "./speech/IndexTtsWorkbench";
import {
  type SavedVoxVoice,
  VoxCpmWorkbench,
  type VoxPreset,
} from "./speech/VoxCpmWorkbench";

interface SpeechPageProps {
  models: ModelSnapshot[];
  onModelActivity: () => void;
}

type SpeechEngine = "voxcpm2" | "cosyvoice3" | "indextts" | "f5tts" | "chotu";

export function SpeechPage({ models, onModelActivity }: SpeechPageProps) {
  const [engine, setEngine] = useState<SpeechEngine>("voxcpm2");
  const [presets, setPresets] = useState<VoxPreset[]>([]);
  const [savedVoices, setSavedVoices] = useState<SavedVoxVoice[]>([]);
  const [indexttsVoices, setIndexttsVoices] = useState<IndexTtsVoiceDto[]>([]);
  const [f5ttsVoices, setF5ttsVoices] = useState<F5TtsVoiceDto[]>([]);

  const ttsModels = useMemo(
    () => models.filter((m) => m.descriptor.capabilities.includes("tts")),
    [models],
  );
  const cv3Model = useMemo(
    () =>
      ttsModels.find(
        (m) =>
          m.descriptor.family === "cosyvoice3" ||
          m.descriptor.id.toLowerCase().includes("cosyvoice"),
      )?.descriptor.id,
    [ttsModels],
  );
  const ittsModel = useMemo(
    () =>
      ttsModels.find((m) => {
        const fam = m.descriptor.family.toLowerCase();
        return fam === "index-tts" || m.descriptor.id.toLowerCase().includes("indextts");
      })?.descriptor.id,
    [ttsModels],
  );
  const f5Model = useMemo(
    () =>
      ttsModels.find((m) => {
        const fam = m.descriptor.family.toLowerCase();
        if (fam === "f5-tts") return true;
        const id = m.descriptor.id.toLowerCase();
        return id.includes("f5-tts") || id.includes("f5tts");
      })?.descriptor.id,
    [ttsModels],
  );
  const voxModel = useMemo(
    () =>
      ttsModels.find((m) => {
        const fam = m.descriptor.family.toLowerCase();
        if (fam === "voxcpm") return true;
        if (fam === "cosyvoice3" || fam === "index-tts" || fam === "f5-tts") return false;
        const id = m.descriptor.id.toLowerCase();
        return (
          !id.includes("cosyvoice") &&
          !id.includes("indextts") &&
          !id.includes("f5-tts") &&
          !id.includes("f5tts")
        );
      })?.descriptor.id,
    [ttsModels],
  );

  useEffect(() => {
    if (!voxModel && cv3Model && engine === "voxcpm2") {
      setEngine("cosyvoice3");
    }
  }, [voxModel, cv3Model, engine]);

  const refreshVoices = useCallback(async () => {
    try {
      const resp = await fetch("/v1/audio/voices");
      if (!resp.ok) return;
      const data = (await resp.json()) as {
        presets?: VoxPreset[];
        voices?: SavedVoxVoice[];
        indexttsVoices?: IndexTtsVoiceDto[];
        f5ttsVoices?: F5TtsVoiceDto[];
      };
      setPresets(data.presets ?? []);
      setSavedVoices(data.voices ?? []);
      setIndexttsVoices(data.indexttsVoices ?? []);
      setF5ttsVoices(data.f5ttsVoices ?? []);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void refreshVoices();
  }, [refreshVoices]);

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden bg-[#FAF9F5] dark:bg-[#141413]">
      {/* Top Engine Selector Header */}
      <div className="flex h-12 shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[#E5E2D9] bg-white/85 px-5 dark:border-[#2A2A27] dark:bg-[#181816]/95">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#D97757]/15 text-[#D97757]">
            <AudioLines className="h-4 w-4" />
          </div>
          <div>
            <h1 className="font-serif-editorial text-base font-semibold leading-tight text-[#141413] dark:text-[#F4F3EE]">
              Speech Studio
            </h1>
            <p className="text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              {engine === "voxcpm2"
                ? "VoxCPM2 · Natural voices, instant cloning & voice training"
                : engine === "cosyvoice3"
                  ? "Fun-CosyVoice 3.0 · Expressive speech, dialects & voice cloning"
                  : engine === "indextts"
                    ? "IndexTTS-2.5 · Director scripts & fine-grained emotion control"
                    : engine === "f5tts"
                      ? "F5-TTS v1 · Fast bilingual speech & custom voice adapters"
                      : "Chotu-TTS v0.3 · 64 KB Pure-Rust Browser WASM SIMD (<1 MB, zero GPU)"}
            </p>
          </div>
        </div>

        <div className="inline-flex rounded-xl border border-[#E5E2D9] bg-[#F5F3EC] p-0.5 dark:border-[#2E2E2B] dark:bg-[#141413]">
          <button
            type="button"
            onClick={() => setEngine("voxcpm2")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              engine === "voxcpm2"
                ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                : "text-[#6B6A64] dark:text-[#9E9C94]"
            }`}
          >
            <AudioLines className="h-3.5 w-3.5" />
            VoxCPM2
          </button>
          <button
            type="button"
            onClick={() => setEngine("cosyvoice3")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              engine === "cosyvoice3"
                ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                : "text-[#6B6A64] dark:text-[#9E9C94]"
            }`}
          >
            <Waves className="h-3.5 w-3.5" />
            CosyVoice3
          </button>
          <button
            type="button"
            onClick={() => setEngine("indextts")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              engine === "indextts"
                ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                : "text-[#6B6A64] dark:text-[#9E9C94]"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            IndexTTS-2.5
          </button>
          <button
            type="button"
            onClick={() => setEngine("f5tts")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              engine === "f5tts"
                ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                : "text-[#6B6A64] dark:text-[#9E9C94]"
            }`}
          >
            <Cpu className="h-3.5 w-3.5" />
            F5-TTS
            {f5Model && (
              <span className="hidden font-mono text-[10px] opacity-65 sm:inline">
                ({f5Model})
              </span>
            )}
          </button>
          <button
            type="button"
            onClick={() => setEngine("chotu")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium transition ${
              engine === "chotu"
                ? "bg-white text-[#141413] shadow-2xs dark:bg-[#262624] dark:text-[#F4F3EE]"
                : "text-[#6B6A64] dark:text-[#9E9C94]"
            }`}
          >
            <Globe className="h-3.5 w-3.5" />
            Chotu-TTS
            <span className="hidden rounded bg-[#D97757]/15 px-1 font-mono text-[9px] text-[#D97757] sm:inline">
              WASM
            </span>
          </button>
        </div>
      </div>

      {/* Keep speech engines mounted once visited so switching doesn't drop drafts */}
      <div className={engine === "voxcpm2" ? "flex min-h-0 flex-1 flex-col overflow-hidden" : "hidden"}>
        <VoxCpmWorkbench
          modelId={voxModel}
          presets={presets}
          savedVoices={savedVoices}
          onRefreshVoices={refreshVoices}
          onModelActivity={onModelActivity}
        />
      </div>
      <div className={engine === "cosyvoice3" ? "flex min-h-0 flex-1 flex-col overflow-hidden" : "hidden"}>
        <CosyVoice3Workbench
          modelId={cv3Model}
          savedVoices={savedVoices}
          onRefreshVoices={refreshVoices}
          onModelActivity={onModelActivity}
        />
      </div>
      <div className={engine === "indextts" ? "flex min-h-0 flex-1 flex-col overflow-hidden" : "hidden"}>
        <IndexTtsWorkbench
          modelId={ittsModel}
          voices={indexttsVoices}
          onRefreshVoices={refreshVoices}
          onModelActivity={onModelActivity}
        />
      </div>
      <div className={engine === "f5tts" ? "flex min-h-0 flex-1 flex-col overflow-hidden" : "hidden"}>
        <F5TtsWorkbench
          modelId={f5Model}
          voices={f5ttsVoices}
          onRefreshVoices={refreshVoices}
          onModelActivity={onModelActivity}
        />
      </div>
      <div className={engine === "chotu" ? "flex min-h-0 flex-1 flex-col overflow-hidden" : "hidden"}>
        <ChotuTtsWorkbench />
      </div>
    </div>
  );
}
