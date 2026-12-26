import { AudioLines, Sparkles, Waves } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { ModelSnapshot } from "../runtimeApi";
import { CosyVoice3Workbench } from "./speech/CosyVoice3Workbench";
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

type SpeechEngine = "voxcpm2" | "cosyvoice3" | "indextts";

export function SpeechPage({ models, onModelActivity }: SpeechPageProps) {
  const [engine, setEngine] = useState<SpeechEngine>("voxcpm2");
  const [presets, setPresets] = useState<VoxPreset[]>([]);
  const [savedVoices, setSavedVoices] = useState<SavedVoxVoice[]>([]);
  const [indexttsVoices, setIndexttsVoices] = useState<IndexTtsVoiceDto[]>([]);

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
      ttsModels.find(
        (m) =>
          m.descriptor.family === "index-tts" ||
          m.descriptor.id.toLowerCase().includes("indextts"),
      )?.descriptor.id,
    [ttsModels],
  );
  const voxModel = useMemo(
    () =>
      ttsModels.find(
        (m) =>
          m.descriptor.family !== "cosyvoice3" &&
          m.descriptor.family !== "index-tts" &&
          !m.descriptor.id.toLowerCase().includes("cosyvoice") &&
          !m.descriptor.id.toLowerCase().includes("indextts"),
      )?.descriptor.id,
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
      };
      setPresets(data.presets ?? []);
      setSavedVoices(data.voices ?? []);
      setIndexttsVoices(data.indexttsVoices ?? []);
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
                ? "VoxCPM2 · 48 kHz streaming TTS, 3-step voice cloning & LoRA recording studio"
                : engine === "cosyvoice3"
                  ? "Fun-CosyVoice 3.0 · Native 24 kHz bi-streaming, dialect/instruct control & RL post-trained LM"
                  : "IndexTTS-2.5 · Director scripts [[emo=...]], DeepSeek pacing & live streaming audition"}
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
            {voxModel && (
              <span className="hidden font-mono text-[10px] opacity-65 sm:inline">
                ({voxModel})
              </span>
            )}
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
            {cv3Model && (
              <span className="hidden font-mono text-[10px] opacity-65 sm:inline">
                ({cv3Model})
              </span>
            )}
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
            {ittsModel && (
              <span className="hidden font-mono text-[10px] opacity-65 sm:inline">
                ({ittsModel})
              </span>
            )}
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
    </div>
  );
}
