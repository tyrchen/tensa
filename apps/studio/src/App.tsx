import {
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Flame,
  GitFork,
  ImagePlus,
  MessageSquare,
  PanelLeft,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Square,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import { memo, useCallback, useEffect, useRef, useState } from "react";
import {
  deleteConversationFromDb,
  fetchConversationsFromDb,
  fetchHealth,
  fetchModels,
  fetchStateCount,
  fetchStudioSettingsFromDb,
  forkState,
  resolveCanonicalModelId,
  saveConversationToDb,
  saveStudioSettingsToDb,
  streamInference,
} from "./api";
import { copyTextToClipboard } from "./clipboard";
import { MarkdownView } from "./components/MarkdownView";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { TensaLogo } from "./components/TensaLogo";
import type { RuntimeStatus } from "./runtimeApi";
import type { PromotedTrainDataset } from "./pages/DecidePage";
import {
  fetchFlywheelFeedback,
  fetchMountedAdapter,
  promoteFlywheelFeedback,
  submitFlywheelFeedback,
  type FeedbackSummary,
  type MountedAdapterStatus,
} from "./trainApi";
import {
  DEFAULT_SETTINGS,
  type ApiMode,
  type ChatItem,
  type ChatSettings,
  type Conversation,
  type EngineHealth,
  type MessageStats,
  type ModelAliasInfo,
} from "./types";

const STORAGE_KEY_CONVS = "qwen4_rs_conversations_v1";
const STORAGE_KEY_SETTINGS = "qwen4_rs_settings_v1";

function userConvsKey(userId: string): string {
  return userId === "default" ? STORAGE_KEY_CONVS : `${STORAGE_KEY_CONVS}_${userId}`;
}

function userSettingsKey(userId: string): string {
  return userId === "default" ? STORAGE_KEY_SETTINGS : `${STORAGE_KEY_SETTINGS}_${userId}`;
}

const STARTER_PROMPTS = [
  {
    label: "Write safe Rust",
    prompt:
      "Write a lock-free SPSC ring buffer in safe Rust with clear doc comments and a unit test.",
  },
  {
    label: "Step-by-step reasoning",
    prompt:
      "A snail climbs 3m up a 10m well each day and slides down 2m each night. On which day does it reach the top? Explain clearly.",
  },
  {
    label: "Architecture analysis",
    prompt:
      "Compare DeltaNet linear attention vs sparse QSA attention for 128K context inference on Apple Silicon unified memory.",
  },
  {
    label: "Protocol comparison",
    prompt:
      "Compare Anthropic Messages API, OpenAI Chat Completions, and OpenAI Responses API in a concise Markdown table.",
  },
];

function makeId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function omitKey<T>(
  record: Record<string, T>,
  key: string,
): Record<string, T> {
  if (!(key in record)) return record;
  const next = { ...record };
  delete next[key];
  return next;
}

function timeGreeting(): string {
  const hour = new Date().getHours();
  if (hour < 12) return "Good morning";
  if (hour < 18) return "Good afternoon";
  return "Good evening";
}

function createEmptyConversation(
  model: string,
  apiMode: ApiMode,
): Conversation {
  return {
    id: makeId("conv"),
    title: "New conversation",
    model,
    apiMode,
    messages: [],
    updatedAt: Date.now(),
  };
}

/** Anthropic-inspired warm terracotta geometric starburst emblem. */
function WarmSparkMark({ className = "h-6 w-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <path
        d="M12 2.2v6.1m0 7.4v6.1M2.2 12h6.1m7.4 0h6.1M5.07 5.07l4.31 4.31m5.24 5.24 4.31 4.31M18.93 5.07l-4.31 4.31m-5.24 5.24-4.31 4.31"
        stroke="#D97757"
        strokeWidth="2.1"
        strokeLinecap="round"
      />
      <circle cx="12" cy="12" r="2.1" fill="#D97757" />
    </svg>
  );
}

const ThinkingBlock = memo(function ThinkingBlock({
  reasoning,
  isStreaming,
  durationMs,
}: {
  reasoning: string;
  isStreaming: boolean;
  durationMs?: number;
}) {
  const [expanded, setExpanded] = useState(isStreaming);
  useEffect(() => {
    if (isStreaming) setExpanded(true);
  }, [isStreaming]);

  const secs =
    durationMs !== undefined ? `${(durationMs / 1000).toFixed(1)}s` : undefined;

  return (
    <div className="mb-3.5 overflow-hidden rounded-xl border border-[#E5E2D9] bg-[#F3F1E8]/80 dark:border-[#3A3935] dark:bg-[#2E2D2A]">
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center gap-2 px-3.5 py-2 text-left text-xs font-medium text-[#6B685E] transition hover:text-[#141413] dark:text-[#A6A39A] dark:hover:text-[#F4F3EE]"
      >
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${
            isStreaming ? "animate-pulse bg-[#D97757]" : "bg-[#B6B1A4] dark:bg-[#6E6B63]"
          }`}
        />
        <span>
          {isStreaming
            ? "Thinking..."
            : secs
              ? `Thought for ${secs}`
              : "Thinking process"}
        </span>
        {expanded ? (
          <ChevronDown className="ml-auto h-3.5 w-3.5" />
        ) : (
          <ChevronRight className="ml-auto h-3.5 w-3.5" />
        )}
      </button>
      {expanded && (
        <div className="max-h-72 overflow-y-auto border-t border-[#E5E2D9] px-4 py-3 whitespace-pre-wrap text-xs leading-relaxed text-[#57544C] dark:border-[#3A3935] dark:text-[#B5B2A8]">
          {reasoning}
        </div>
      )}
    </div>
  );
});

export interface ChatAppProps {
  userId?: string;
  userName?: string;
  userAvatarColor?: string;
  runtimeStatus?: RuntimeStatus | null;
  onUsersChanged?: () => void;
  preferredModelId?: string | null;
  modelsRefreshNonce?: number;
  onPreferredModelConsumed?: () => void;
  onPromoteToTrain?: (dataset: PromotedTrainDataset) => void;
  mountedAdapter?: MountedAdapterStatus | null;
  onOpenTrain?: () => void;
}

export function App({
  userId = "default",
  userName = "Default",
  userAvatarColor = "#d97757",
  runtimeStatus = null,
  onUsersChanged,
  preferredModelId = null,
  modelsRefreshNonce = 0,
  onPreferredModelConsumed,
  onPromoteToTrain,
  mountedAdapter: mountedAdapterProp = null,
  onOpenTrain,
}: ChatAppProps = {}) {
  const [sidebarOpen, setSidebarOpen] = useState(
    () => typeof window === "undefined" || window.innerWidth >= 1024,
  );
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const [health, setHealth] = useState<EngineHealth | null>(null);
  const [models, setModels] = useState<ModelAliasInfo[]>([
    { id: "qwen4-instant", description: "Fast non-thinking alias" },
    { id: "qwen4-reasoner", description: "Extended thinking alias" },
    { id: "qwen4-35b-a3b", description: "Balanced Qwen4-35B-A3B alias" },
  ]);
  const modelsRef = useRef<ModelAliasInfo[]>([]);
  const [stateCount, setStateCount] = useState(0);
  const [sqliteEnabled, setSqliteEnabled] = useState(false);
  const dbHydratedRef = useRef(false);

  const [settings, setSettings] = useState<ChatSettings>(() => {
    try {
      const raw = localStorage.getItem(userSettingsKey(userId));
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<ChatSettings>;
        return {
          ...DEFAULT_SETTINGS,
          ...parsed,
          // Smoothly upgrade legacy default 2048 so HTML/code outputs don't get truncated.
          maxTokens:
            parsed.maxTokens === 2048 || parsed.maxTokens === undefined
              ? DEFAULT_SETTINGS.maxTokens
              : parsed.maxTokens,
          apiKey: "",
        };
      }
    } catch {
      // ignore
    }
    return DEFAULT_SETTINGS;
  });

  const [conversations, setConversations] = useState<Conversation[]>(() => {
    try {
      const raw = localStorage.getItem(userConvsKey(userId));
      if (raw) {
        const parsed = JSON.parse(raw) as Conversation[];
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed.map((c) => ({
            ...c,
            activeStateId: undefined,
            stateEncodedMessageCount: undefined,
          }));
        }
      }
    } catch {
      // ignore
    }
    return [createEmptyConversation("qwen4-instant", "anthropic")];
  });
  const [activeId, setActiveId] = useState<string>(
    () => conversations[0]?.id ?? "",
  );
  const [draftsByConv, setDraftsByConv] = useState<Record<string, string>>({});
  const [draftImagesByConv, setDraftImagesByConv] = useState<
    Record<string, string[]>
  >({});
  const [streamingByConv, setStreamingByConv] = useState<
    Record<string, string>
  >({});
  const [unreadDoneIds, setUnreadDoneIds] = useState<Record<string, true>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [ratedByMsgId, setRatedByMsgId] = useState<
    Record<string, "positive" | "corrected">
  >({});
  const [editingFeedbackMsgId, setEditingFeedbackMsgId] = useState<string | null>(null);
  const [idealReplyDraft, setIdealReplyDraft] = useState<string>("");
  const [feedbackBusy, setFeedbackBusy] = useState<boolean>(false);
  const [feedbackSummary, setFeedbackSummary] = useState<FeedbackSummary | null>(null);
  const [localMountedAdapter, setLocalMountedAdapter] = useState<MountedAdapterStatus | null>(null);
  const activeMountedAdapter = mountedAdapterProp ?? localMountedAdapter;
  const imageInputRef = useRef<HTMLInputElement | null>(null);

  const abortByConvRef = useRef<Map<string, AbortController>>(new Map());
  const dirtyConvIdsRef = useRef<Set<string>>(new Set());
  const deletedConvIdsRef = useRef<Set<string>>(new Set());
  const saveTimersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(
    new Map(),
  );
  const conversationsRef = useRef<Conversation[]>(conversations);
  const activeIdRef = useRef<string>(activeId);
  const apiKeyRef = useRef<string>(settings.apiKey);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeConv =
    conversations.find((c) => c.id === activeId) ?? conversations[0];
  const activeModelInfo = models.find((m) => m.id === activeConv?.model);
  const activeModelFamily =
    activeModelInfo?.tensa?.descriptor?.family ?? activeModelInfo?.owned_by;
  const activeStreamingMsgId = activeConv
    ? (streamingByConv[activeConv.id] ?? null)
    : null;
  const isActiveGenerating = activeStreamingMsgId !== null;
  const activeStreamCount = Object.keys(streamingByConv).length;
  const input = activeConv ? (draftsByConv[activeConv.id] ?? "") : "";
  const draftImages = activeConv ? (draftImagesByConv[activeConv.id] ?? []) : [];

  const setActiveInput = useCallback(
    (value: string) => {
      const targetId = activeConv?.id;
      if (!targetId) return;
      setDraftsByConv((prev) =>
        value ? { ...prev, [targetId]: value } : omitKey(prev, targetId),
      );
    },
    [activeConv?.id],
  );

  const appendDraftImages = useCallback(
    (files: FileList | File[]) => {
      const targetId = activeConv?.id;
      if (!targetId) return;
      const list = Array.from(files).filter((f) =>
        /^image\/(png|jpeg|webp|gif)$/i.test(f.type),
      );
      if (list.length === 0) return;
      const maxImages = 4;
      const maxBytes = 16 * 1024 * 1024;
      for (const file of list) {
        if (file.size > maxBytes) {
          setBannerError("Each attached image must be <= 16 MiB.");
          continue;
        }
        const reader = new FileReader();
        reader.onload = () => {
          const result = typeof reader.result === "string" ? reader.result : "";
          if (!result) return;
          setDraftImagesByConv((prev) => {
            const cur = prev[targetId] ?? [];
            if (cur.length >= maxImages) return prev;
            return { ...prev, [targetId]: [...cur, result] };
          });
        };
        reader.readAsDataURL(file);
      }
    },
    [activeConv?.id],
  );

  const removeDraftImage = useCallback(
    (index: number) => {
      const targetId = activeConv?.id;
      if (!targetId) return;
      setDraftImagesByConv((prev) => {
        const cur = prev[targetId] ?? [];
        const next = cur.filter((_, idx) => idx !== index);
        return next.length > 0 ? { ...prev, [targetId]: next } : omitKey(prev, targetId);
      });
    },
    [activeConv?.id],
  );

  useEffect(() => {
    conversationsRef.current = conversations;
  }, [conversations]);

  useEffect(() => {
    activeIdRef.current = activeId;
  }, [activeId]);

  useEffect(() => {
    apiKeyRef.current = settings.apiKey;
  }, [settings.apiKey]);

  useEffect(() => {
    const controllers = abortByConvRef.current;
    const saveTimers = saveTimersRef.current;
    return () => {
      for (const controller of controllers.values()) {
        controller.abort();
      }
      controllers.clear();
      for (const timer of saveTimers.values()) {
        clearTimeout(timer);
      }
      saveTimers.clear();
    };
  }, []);

  const persistConvsToLocalStorage = useCallback(
    (convs: Conversation[]) => {
      try {
        const serializable = convs.slice(0, 40).map((c) => ({
          ...c,
          activeStateId: undefined,
          stateEncodedMessageCount: undefined,
        }));
        localStorage.setItem(userConvsKey(userId), JSON.stringify(serializable));
      } catch {
        // ignore
      }
    },
    [userId],
  );

  useEffect(() => {
    const timer = setTimeout(() => {
      persistConvsToLocalStorage(conversations);
    }, 400);
    return () => clearTimeout(timer);
  }, [conversations, persistConvsToLocalStorage]);

  useEffect(() => {
    const onBeforeUnload = () => {
      persistConvsToLocalStorage(conversationsRef.current);
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [persistConvsToLocalStorage]);

  useEffect(() => {
    try {
      const { apiKey: _secret, ...persistable } = settings;
      void _secret;
      localStorage.setItem(userSettingsKey(userId), JSON.stringify(persistable));
    } catch {
      // ignore
    }
    if (dbHydratedRef.current) {
      const timer = setTimeout(() => {
        void saveStudioSettingsToDb(settings, settings.apiKey, userId);
      }, 300);
      return () => clearTimeout(timer);
    }
  }, [settings, userId]);

  // Hydrate conversations & studio settings from server-side SQLite scoped to `userId`.
  useEffect(() => {
    let cancelled = false;
    const hydrate = async () => {
      const [dbConvs, dbSettings] = await Promise.all([
        fetchConversationsFromDb(settings.apiKey, userId),
        fetchStudioSettingsFromDb(settings.apiKey, userId),
      ]);
      if (cancelled) return;
      if (dbSettings) {
        setSettings((prev) => ({
          ...prev,
          ...dbSettings,
          apiKey: prev.apiKey,
        }));
      }
      if (dbConvs?.persistent) {
        setSqliteEnabled(true);
        if (dbConvs.conversations.length > 0) {
          const liveModels = modelsRef.current;
          const loaded = dbConvs.conversations.map((c) => {
            const canonicalModel =
              liveModels.length > 0
                ? resolveCanonicalModelId(c.model, liveModels)
                : c.model;
            if (canonicalModel !== c.model && c.messages.length > 0) {
              dirtyConvIdsRef.current.add(c.id);
            }
            return {
              ...c,
              model: canonicalModel,
              activeStateId: undefined,
              stateEncodedMessageCount: undefined,
            };
          });
          if (abortByConvRef.current.size === 0) {
            setConversations(loaded);
            activeIdRef.current = loaded[0].id;
            setActiveId(loaded[0].id);
          } else {
            setConversations((prev) => {
              const existingIds = new Set(prev.map((c) => c.id));
              const merged = [
                ...prev,
                ...loaded.filter((c) => !existingIds.has(c.id)),
              ];
              return merged;
            });
          }
        } else {
          // One-time migration of any existing localStorage chats into SQLite for this user.
          setConversations((current) => {
            for (const c of current) {
              if (c.messages.length > 0) {
                void saveConversationToDb(c, settings.apiKey, userId);
              }
            }
            return current;
          });
        }
      }
      dbHydratedRef.current = true;
    };
    void hydrate();
    return () => {
      cancelled = true;
    };
    // Re-hydrate when API key or userId changes.
  }, [settings.apiKey, userId]);

  // Persist every mutated conversation to SQLite once its own stream settles,
  // including background conversations finishing while the user works in another tab.
  useEffect(() => {
    if (!dbHydratedRef.current || !sqliteEnabled) {
      return;
    }
    const byId = new Map(conversations.map((c) => [c.id, c]));
    for (const convId of Array.from(dirtyConvIdsRef.current)) {
      if (deletedConvIdsRef.current.has(convId)) {
        dirtyConvIdsRef.current.delete(convId);
        continue;
      }
      if (streamingByConv[convId]) {
        continue;
      }
      dirtyConvIdsRef.current.delete(convId);
      const conv = byId.get(convId);
      if (!conv || conv.messages.length === 0) {
        continue;
      }
      const existingTimer = saveTimersRef.current.get(convId);
      if (existingTimer) {
        clearTimeout(existingTimer);
      }
      const apiKey = settings.apiKey;
      const timer = setTimeout(() => {
        saveTimersRef.current.delete(convId);
        if (!deletedConvIdsRef.current.has(convId)) {
          void saveConversationToDb(conv, apiKey, userId).then(() => {
            onUsersChanged?.();
          });
        }
      }, 250);
      saveTimersRef.current.set(convId, timer);
    }
  }, [conversations, streamingByConv, sqliteEnabled, settings.apiKey, userId, onUsersChanged]);

  const refreshServerInfo = useCallback(async () => {
    const h = await fetchHealth();
    setHealth((prev) =>
      JSON.stringify(prev) === JSON.stringify(h) ? prev : h,
    );
    try {
      const list = await fetchModels(settings.apiKey);
      if (list.length > 0) {
        modelsRef.current = list;
        setModels((prev) =>
          JSON.stringify(prev) === JSON.stringify(list) ? prev : list,
        );
        const validIds = new Set(list.map((m) => m.id));
        const fallbackId = list[0].id;
        setConversations((prev) => {
          let changed = false;
          const next = prev.map((c) => {
            const canonicalModel = resolveCanonicalModelId(c.model, list);
            const resolvedModel =
              c.messages.length === 0 && !validIds.has(canonicalModel)
                ? fallbackId
                : canonicalModel;
            if (resolvedModel !== c.model) {
              changed = true;
              if (c.messages.length > 0) {
                dirtyConvIdsRef.current.add(c.id);
              }
              return { ...c, model: resolvedModel };
            }
            return c;
          });
          return changed ? next : prev;
        });
      }
    } catch {
      // keep fallback list
    }
    const nextCount = await fetchStateCount(settings.apiKey);
    setStateCount((prev) => (prev === nextCount ? prev : nextCount));
    fetchFlywheelFeedback("chat", 1)
      .then((res) => setFeedbackSummary(res.summary))
      .catch(() => {});
  }, [settings.apiKey]);

  const findPrecedingUserPrompt = (msgIdx: number): string => {
    const msgs = activeConv?.messages ?? [];
    for (let i = msgIdx - 1; i >= 0; i -= 1) {
      if (msgs[i]?.role === "user" && msgs[i].content.trim()) {
        return msgs[i].content.trim();
      }
    }
    return "";
  };

  const handleThumbUp = async (msg: ChatItem, msgIdx: number) => {
    const prompt = findPrecedingUserPrompt(msgIdx);
    if (!prompt || !msg.content.trim()) return;
    setFeedbackBusy(true);
    try {
      const res = await submitFlywheelFeedback({
        source: "chat",
        rating: "positive",
        modelId: activeConv?.model ?? "qwen4",
        prompt,
        originalOutput: msg.content,
        metadata: settings.systemPrompt.trim()
          ? { systemPrompt: settings.systemPrompt.trim() }
          : undefined,
      });
      setRatedByMsgId((prev) => ({ ...prev, [msg.id]: "positive" }));
      setFeedbackSummary(res.summary);
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : String(e));
    } finally {
      setFeedbackBusy(false);
    }
  };

  const handleSubmitIdealReply = async (msg: ChatItem, msgIdx: number) => {
    const prompt = findPrecedingUserPrompt(msgIdx);
    const ideal = idealReplyDraft.trim();
    if (!prompt || !ideal) return;
    setFeedbackBusy(true);
    try {
      const res = await submitFlywheelFeedback({
        source: "chat",
        rating: "corrected",
        modelId: activeConv?.model ?? "qwen4",
        prompt,
        originalOutput: msg.content,
        idealOutput: ideal,
        metadata: settings.systemPrompt.trim()
          ? { systemPrompt: settings.systemPrompt.trim() }
          : undefined,
      });
      setRatedByMsgId((prev) => ({ ...prev, [msg.id]: "corrected" }));
      setEditingFeedbackMsgId(null);
      setIdealReplyDraft("");
      setFeedbackSummary(res.summary);
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : String(e));
    } finally {
      setFeedbackBusy(false);
    }
  };

  const handlePromoteChatFeedback = async (format: "sft" | "dpo") => {
    setFeedbackBusy(true);
    try {
      const promoted = await promoteFlywheelFeedback({ source: "chat", format });
      onPromoteToTrain?.({
        trainPath: promoted.datasetPath,
        inlineJsonl: promoted.inlineJsonl,
        track: "auto",
        nonce: Date.now(),
      });
    } catch (e) {
      setBannerError(e instanceof Error ? e.message : String(e));
    } finally {
      setFeedbackBusy(false);
    }
  };

  useEffect(() => {
    void refreshServerInfo();
    if (!mountedAdapterProp) {
      void fetchMountedAdapter()
        .then((m) => setLocalMountedAdapter(m))
        .catch(() => {});
    }
    const timer = setInterval(() => void refreshServerInfo(), 10000);
    return () => clearInterval(timer);
  }, [refreshServerInfo, mountedAdapterProp]);

  useEffect(() => {
    if (modelsRefreshNonce > 0) {
      void refreshServerInfo();
    }
  }, [modelsRefreshNonce, refreshServerInfo]);

  useEffect(() => {
    if (!preferredModelId) return;
    let cancelled = false;
    void refreshServerInfo().then(() => {
      if (cancelled) return;
      const targetId = preferredModelId;
      const isLoraOrCausal =
        targetId.startsWith("lora:") ||
        modelsRef.current.some(
          (m) =>
            m.id === targetId &&
            (m.owned_by === "tensa-lora" || m.owned_by === "causal_lm"),
        );
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== activeIdRef.current) return c;
          return {
            ...c,
            model: targetId,
            apiMode: isLoraOrCausal ? "chat" : c.apiMode,
          };
        }),
      );
      onPreferredModelConsumed?.();
    });
    return () => {
      cancelled = true;
    };
  }, [preferredModelId, refreshServerInfo, onPreferredModelConsumed]);

  useEffect(() => {
    const scroller = scrollContainerRef.current;
    if (scroller) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  }, [activeId]);

  const lastMsg = activeConv?.messages[activeConv.messages.length - 1];
  const streamTick = lastMsg
    ? lastMsg.content.length + (lastMsg.reasoning?.length ?? 0)
    : 0;
  useEffect(() => {
    const scroller = scrollContainerRef.current;
    if (!scroller) return;
    const distFromBottom =
      scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    if (distFromBottom < 180) {
      bottomRef.current?.scrollIntoView({
        behavior: isActiveGenerating ? "auto" : "smooth",
      });
    }
  }, [activeConv?.messages.length, isActiveGenerating, streamTick]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [input, activeConv?.id]);

  const mutateConv = useCallback(
    (convId: string, updater: (c: Conversation) => Conversation) => {
      if (deletedConvIdsRef.current.has(convId)) return;
      dirtyConvIdsRef.current.add(convId);
      setConversations((prev) =>
        prev.map((c) => (c.id === convId ? updater(c) : c)),
      );
    },
    [],
  );

  const selectConversation = useCallback((id: string) => {
    activeIdRef.current = id;
    setActiveId(id);
    setUnreadDoneIds((prev) => omitKey(prev, id));
    if (typeof window !== "undefined" && window.innerWidth < 1024) {
      setSidebarOpen(false);
    }
    if (typeof window !== "undefined" && window.innerWidth >= 1024) {
      requestAnimationFrame(() => {
        textareaRef.current?.focus();
      });
    }
  }, []);

  const handleNewChat = () => {
    if (activeConv && activeConv.messages.length === 0 && !isActiveGenerating) {
      textareaRef.current?.focus();
      return;
    }
    const conv = createEmptyConversation(
      activeConv?.model ?? models[0]?.id ?? "qwen4-instant",
      activeConv?.apiMode ?? "anthropic",
    );
    setConversations((prev) => [conv, ...prev]);
    activeIdRef.current = conv.id;
    setActiveId(conv.id);
    if (typeof window !== "undefined" && window.innerWidth < 1024) {
      setSidebarOpen(false);
    }
    requestAnimationFrame(() => {
      textareaRef.current?.focus();
    });
  };

  const handleDeleteConv = (id: string) => {
    deletedConvIdsRef.current.add(id);
    dirtyConvIdsRef.current.delete(id);
    const pendingTimer = saveTimersRef.current.get(id);
    if (pendingTimer) {
      clearTimeout(pendingTimer);
      saveTimersRef.current.delete(id);
    }
    const controller = abortByConvRef.current.get(id);
    if (controller) {
      controller.abort();
      abortByConvRef.current.delete(id);
    }
    setStreamingByConv((prev) => omitKey(prev, id));
    setDraftsByConv((prev) => omitKey(prev, id));
    setDraftImagesByConv((prev) => omitKey(prev, id));
    setUnreadDoneIds((prev) => omitKey(prev, id));
    if (sqliteEnabled) {
      void deleteConversationFromDb(id, settings.apiKey, userId).then(() => {
        onUsersChanged?.();
      });
    }
    const currentActiveId = activeConv?.id;
    const remaining = conversationsRef.current.filter((c) => c.id !== id);
    if (remaining.length === 0) {
      const fresh = createEmptyConversation(
        models[0]?.id ?? "qwen4-instant",
        "anthropic",
      );
      setConversations([fresh]);
      activeIdRef.current = fresh.id;
      setActiveId(fresh.id);
      return;
    }
    setConversations((prev) => {
      const next = prev.filter((c) => c.id !== id);
      return next.length > 0
        ? next
        : [
            createEmptyConversation(
              models[0]?.id ?? "qwen4-instant",
              "anthropic",
            ),
          ];
    });
    if (id === currentActiveId) {
      activeIdRef.current = remaining[0].id;
      setActiveId(remaining[0].id);
      setUnreadDoneIds((prev) => omitKey(prev, remaining[0].id));
    }
  };

  const handleStop = (convId?: string) => {
    const targetId = convId ?? activeConv?.id;
    if (!targetId) return;
    abortByConvRef.current.get(targetId)?.abort();
  };

  const runCompletion = async (
    conv: Conversation,
    historyWithUser: ChatItem[],
    continueExisting?: {
      assistantId: string;
      initialContent: string;
      initialReasoning: string;
      initialCompletionTokens: number;
    },
  ) => {
    if (abortByConvRef.current.has(conv.id)) return;

    const reqSettings: ChatSettings = { ...settings };
    const assistantId = continueExisting?.assistantId ?? makeId("msg");
    if (!continueExisting) {
      const placeholder: ChatItem = {
        id: assistantId,
        role: "assistant",
        content: "",
        reasoning: "",
        createdAt: Date.now(),
      };

      const nextTitle =
        conv.messages.length === 0
          ? historyWithUser[0]?.content.slice(0, 42) || "New conversation"
          : conv.title;

      mutateConv(conv.id, (c) => ({
        ...c,
        title: nextTitle,
        messages: [...historyWithUser, placeholder],
        updatedAt: Date.now(),
      }));
    }

    const controller = new AbortController();
    abortByConvRef.current.set(conv.id, controller);
    setStreamingByConv((prev) => ({ ...prev, [conv.id]: assistantId }));
    setUnreadDoneIds((prev) => omitKey(prev, conv.id));

    // Automatically stitch up to 3 continuation segments (4 x maxTokens, e.g. 32,768 tokens)
    // via native Assistant Message Prefill whenever a turn hits `max_tokens`/`length`, so large
    // interactive HTML/React artifacts finish cleanly inside a single message & Preview card.
    const MAX_AUTO_CONTINUES = 3;
    let accContent = continueExisting?.initialContent ?? "";
    let accReasoning = continueExisting?.initialReasoning ?? "";
    let totalCompletionTokens = continueExisting?.initialCompletionTokens ?? 0;
    let firstSegmentTtftMs: number | null = null;
    let firstPromptTokens = 0;
    let firstCachedTokens = 0;
    let totalThinkingMs = 0;
    const totalStartMs = performance.now();

    const isTruncatedReason = (reason?: string) =>
      reason === "length" || reason === "max_tokens" || reason === "incomplete";

    try {
      for (let seg = 0; seg <= MAX_AUTO_CONTINUES; seg++) {
        const isPrefillContinuation = seg > 0 || Boolean(continueExisting);
        const segHistory: ChatItem[] = isPrefillContinuation
          ? [
              ...historyWithUser,
              {
                id: assistantId,
                role: "assistant",
                content: accContent,
                reasoning: accReasoning,
                createdAt: Date.now(),
              },
            ]
          : historyWithUser;

        let segNewChars = 0;
        let segStats: MessageStats | null = null;

        await streamInference({
          apiMode: conv.apiMode,
          model: conv.model,
          history: segHistory,
          settings: reqSettings,
          // Assistant prefill sends full history to leverage PrefixCache seamlessly.
          baseStateId: isPrefillContinuation ? undefined : conv.activeStateId,
          stateEncodedMessageCount: isPrefillContinuation
            ? undefined
            : conv.stateEncodedMessageCount,
          signal: controller.signal,
          callbacks: {
            onContentDelta: (chunk) => {
              accContent += chunk;
              segNewChars += chunk.length;
              mutateConv(conv.id, (c) => ({
                ...c,
                messages: c.messages.map((m) =>
                  m.id === assistantId ? { ...m, content: accContent } : m,
                ),
              }));
            },
            onReasoningDelta: (chunk) => {
              accReasoning += chunk;
              segNewChars += chunk.length;
              mutateConv(conv.id, (c) => ({
                ...c,
                messages: c.messages.map((m) =>
                  m.id === assistantId ? { ...m, reasoning: accReasoning } : m,
                ),
              }));
            },
            onToolCall: (tc) => {
              mutateConv(conv.id, (c) => ({
                ...c,
                messages: c.messages.map((m) =>
                  m.id === assistantId
                    ? { ...m, toolCalls: [...(m.toolCalls ?? []), tc] }
                    : m,
                ),
              }));
            },
            onDone: (stats) => {
              segStats = stats;
            },
          },
        });

        const doneStats = segStats as MessageStats | null;
        if (doneStats) {
          if (firstSegmentTtftMs === null) {
            firstSegmentTtftMs = doneStats.ttftMs;
            firstPromptTokens = doneStats.promptTokens;
            firstCachedTokens = doneStats.cachedTokens;
          }
          totalCompletionTokens += doneStats.completionTokens;
          if (doneStats.thinkingDurationMs) {
            totalThinkingMs += doneStats.thinkingDurationMs;
          }
          const elapsedSecs = Math.max(
            (performance.now() - totalStartMs - (firstSegmentTtftMs ?? 0)) / 1000,
            1e-4,
          );
          const mergedStats: MessageStats = {
            ...doneStats,
            ttftMs: firstSegmentTtftMs ?? doneStats.ttftMs,
            promptTokens: firstPromptTokens || doneStats.promptTokens,
            cachedTokens: firstCachedTokens,
            completionTokens: totalCompletionTokens,
            tokPerSec:
              seg === 0 && !continueExisting
                ? doneStats.tokPerSec
                : totalCompletionTokens / elapsedSecs,
            thinkingDurationMs:
              totalThinkingMs > 0 ? totalThinkingMs : undefined,
          };

          mutateConv(conv.id, (c) => {
            const updatedMsgs = c.messages.map((m) =>
              m.id === assistantId ? { ...m, stats: mergedStats } : m,
            );
            const selectedModelInfo = models.find((m) => m.id === conv.model);
            const selectedFamily =
              selectedModelInfo?.tensa?.descriptor?.family ??
              selectedModelInfo?.owned_by;
            const supportsResponseIdState =
              selectedFamily === "qwen4" ||
              selectedFamily === "qwen4-rs" ||
              !selectedFamily;
            const newHandle =
              conv.apiMode === "responses" && supportsResponseIdState
                ? (doneStats.stateId ?? doneStats.responseId)
                : doneStats.stateId;
            return {
              ...c,
              messages: updatedMsgs,
              activeStateId: newHandle ?? c.activeStateId,
              stateEncodedMessageCount: newHandle
                ? updatedMsgs.length
                : c.stateEncodedMessageCount,
              updatedAt: Date.now(),
            };
          });

          const shouldContinue =
            !controller.signal.aborted &&
            seg < MAX_AUTO_CONTINUES &&
            segNewChars > 0 &&
            !reqSettings.jsonSchemaEnabled &&
            isTruncatedReason(doneStats.finishReason);
          if (!shouldContinue) {
            break;
          }
        } else {
          break;
        }
      }
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        mutateConv(conv.id, (c) => ({
          ...c,
          messages: c.messages.filter(
            (m) =>
              m.id !== assistantId ||
              m.content.length > 0 ||
              (m.reasoning?.length ?? 0) > 0,
          ),
        }));
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        const staleState =
          msg.includes("not found") && Boolean(conv.activeStateId);
        mutateConv(conv.id, (c) => ({
          ...c,
          activeStateId: staleState ? undefined : c.activeStateId,
          stateEncodedMessageCount: staleState
            ? undefined
            : c.stateEncodedMessageCount,
          messages: c.messages.map((m) =>
            m.id === assistantId ? { ...m, error: msg } : m,
          ),
        }));
      }
    } finally {
      if (abortByConvRef.current.get(conv.id) === controller) {
        abortByConvRef.current.delete(conv.id);
      }
      setStreamingByConv((prev) =>
        prev[conv.id] === assistantId ? omitKey(prev, conv.id) : prev,
      );
      if (
        !controller.signal.aborted &&
        !deletedConvIdsRef.current.has(conv.id) &&
        activeIdRef.current !== conv.id
      ) {
        setUnreadDoneIds((prev) => ({ ...prev, [conv.id]: true }));
      }
      void fetchStateCount(apiKeyRef.current).then(setStateCount);
    }
  };

  const handleContinueInPlace = async (msg: ChatItem) => {
    if (!activeConv || abortByConvRef.current.has(activeConv.id)) return;
    const idx = activeConv.messages.findIndex((m) => m.id === msg.id);
    if (idx < 0) return;
    const historyBeforeAssistant = activeConv.messages.slice(0, idx);
    await runCompletion(activeConv, historyBeforeAssistant, {
      assistantId: msg.id,
      initialContent: msg.content,
      initialReasoning: msg.reasoning ?? "",
      initialCompletionTokens: msg.stats?.completionTokens ?? 0,
    });
  };

  const handleSend = async (overrideText?: string) => {
    const text = (overrideText ?? input).trim();
    const attachedImages = overrideText === undefined ? draftImages : [];
    if (
      (!text && attachedImages.length === 0) ||
      !activeConv ||
      abortByConvRef.current.has(activeConv.id)
    ) {
      return;
    }
    const targetConv = activeConv;
    if (overrideText === undefined) {
      setDraftsByConv((prev) => omitKey(prev, targetConv.id));
      setDraftImagesByConv((prev) => omitKey(prev, targetConv.id));
    }
    const userMsg: ChatItem = {
      id: makeId("usr"),
      role: "user",
      content: text,
      images: attachedImages.length > 0 ? attachedImages : undefined,
      createdAt: Date.now(),
    };
    const nextHistory = [...targetConv.messages, userMsg];
    await runCompletion(targetConv, nextHistory);
  };

  const handleRegenerate = async () => {
    if (
      !activeConv ||
      abortByConvRef.current.has(activeConv.id) ||
      activeConv.messages.length === 0
    ) {
      return;
    }
    const msgs = [...activeConv.messages];
    if (msgs[msgs.length - 1]?.role === "assistant") {
      msgs.pop();
    }
    if (msgs.length === 0) return;
    const resetConv: Conversation = {
      ...activeConv,
      activeStateId: undefined,
      stateEncodedMessageCount: undefined,
    };
    mutateConv(activeConv.id, () => resetConv);
    await runCompletion(resetConv, msgs);
  };

  const handleForkBranch = async (msgIndex: number, stateId: string) => {
    if (!activeConv || abortByConvRef.current.has(activeConv.id)) return;
    try {
      const forkedId = await forkState(stateId, settings.apiKey);
      const sliced = activeConv.messages.slice(0, msgIndex + 1);
      const branched: Conversation = {
        id: makeId("conv"),
        title: `Branch: ${activeConv.title.slice(0, 30)}`,
        model: activeConv.model,
        apiMode: activeConv.apiMode,
        messages: sliced,
        activeStateId: forkedId,
        stateEncodedMessageCount: sliced.length,
        updatedAt: Date.now(),
      };
      setConversations((prev) => [branched, ...prev]);
      activeIdRef.current = branched.id;
      setActiveId(branched.id);
      setBannerError(null);
      if (sqliteEnabled) {
        void saveConversationToDb(branched, settings.apiKey, userId).then(() => {
          onUsersChanged?.();
        });
      }
      void fetchStateCount(settings.apiKey).then(setStateCount);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const copyMessage = (id: string, text: string) => {
    void copyTextToClipboard(text).then((ok) => {
      if (!ok) return;
      setCopiedId(id);
      setTimeout(
        () => setCopiedId((cur) => (cur === id ? null : cur)),
        1500,
      );
    });
  };

  const online = health?.status === "ok";

  const protocolLabel = (mode: ApiMode) => {
    if (mode === "anthropic") return "Anthropic";
    if (mode === "chat") return "OpenAI Chat";
    return "Responses";
  };

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 overflow-hidden bg-[#FAF9F5] text-[#141413] dark:bg-[#1C1C1A] dark:text-[#F4F3EE]">
      {/* Left Warm Sand Sidebar (Claude.ai style; overlay on narrow viewports) */}
      {sidebarOpen && (
        <>
          <div
            className="fixed inset-0 z-20 bg-black/25 lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-hidden="true"
          />
          <aside className="fixed inset-y-0 left-0 z-30 flex h-full w-64 max-w-[82vw] shrink-0 flex-col border-r border-[#E5E2D9] bg-[#F0EEE6] shadow-xl lg:static lg:z-auto lg:shadow-none dark:border-[#2E2E2B] dark:bg-[#171715]">
            <div className="flex items-center justify-between px-3.5 py-3">
              <div className="flex min-w-0 items-center gap-2">
                <span
                  className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-bold text-white shadow-2xs"
                  style={{ backgroundColor: userAvatarColor }}
                  title={`Active user: ${userName}`}
                >
                  {userName.slice(0, 1).toUpperCase()}
                </span>
                <div className="min-w-0">
                  <div className="truncate font-serif-editorial text-[15px] font-semibold leading-tight tracking-tight">
                    Tensa Chat
                  </div>
                  <div className="truncate text-[10px] text-[#6B685E] dark:text-[#A6A39A]">
                    {userName} · {conversations.length} chats
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                title="Hide sidebar"
                aria-label="Hide sidebar"
                className="rounded-lg p-1.5 text-[#6B685E] transition hover:bg-black/5 hover:text-[#141413] dark:text-[#A6A39A] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
              >
                <PanelLeft className="h-4 w-4" />
              </button>
            </div>

          <div className="px-3 pb-2.5">
            <button
              type="button"
              onClick={handleNewChat}
              className="flex w-full items-center gap-2 rounded-xl border border-[#DFDCD2] bg-[#FAF9F5] px-3 py-2 text-xs font-medium text-[#141413] shadow-2xs transition hover:border-[#D97757]/60 hover:bg-white dark:border-[#3D3C38] dark:bg-[#2A2926] dark:text-[#F4F3EE] dark:hover:border-[#D97757]/60"
            >
              <Plus className="h-3.5 w-3.5 text-[#D97757]" />
              <span>New chat</span>
            </button>
          </div>

          <div className="flex items-center justify-between px-3.5 pt-1 pb-1 text-[10px] font-medium tracking-wider text-[#8C887D] uppercase dark:text-[#7E7B72]">
            <span>Recents</span>
            {activeStreamCount > 0 && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[#D97757]/15 px-1.5 py-0.5 text-[10px] font-medium tracking-normal text-[#C66647] normal-case dark:text-[#E3886A]">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#D97757]" />
                {activeStreamCount} active
              </span>
            )}
          </div>

          <div className="flex-1 space-y-0.5 overflow-y-auto px-2 py-1">
            {conversations.map((c) => {
              const selected = c.id === activeConv?.id;
              const convStreaming = Boolean(streamingByConv[c.id]);
              const convUnreadDone = Boolean(unreadDoneIds[c.id]) && !selected;
              return (
                <div
                  key={c.id}
                  className={`group flex items-center gap-1 rounded-xl px-1.5 py-1 text-xs transition ${
                    selected
                      ? "bg-[#E4E1D6] font-medium text-[#141413] dark:bg-[#32312D] dark:text-[#F4F3EE]"
                      : "text-[#57544C] hover:bg-[#E7E4DA]/70 dark:text-[#B5B2A8] dark:hover:bg-[#2A2926]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => selectConversation(c.id)}
                    className="flex min-w-0 flex-1 items-center gap-2 rounded-lg px-1 py-1 text-left outline-none focus-visible:ring-2 focus-visible:ring-[#D97757]/60"
                  >
                    {convStreaming ? (
                      <WarmSparkMark className="h-3.5 w-3.5 shrink-0 animate-spin" />
                    ) : (
                      <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-55" />
                    )}
                    <span className="flex-1 truncate">{c.title}</span>
                    {convUnreadDone && (
                      <span
                        title="Finished generating"
                        aria-label="Finished generating"
                        className="h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500"
                      />
                    )}
                    {c.activeStateId && (
                      <GitFork
                        className="h-3 w-3 shrink-0 text-[#D97757]"
                        aria-label="Pinned hybrid GPU state"
                      />
                    )}
                  </button>
                  {convStreaming && (
                    <button
                      type="button"
                      onClick={() => handleStop(c.id)}
                      title="Stop generation in this conversation"
                      aria-label={`Stop generation in ${c.title}`}
                      className="rounded p-1 text-[#C66647] transition hover:bg-[#D97757]/15 dark:text-[#E3886A]"
                    >
                      <Square className="h-3 w-3 fill-current" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => handleDeleteConv(c.id)}
                    title="Delete conversation"
                    aria-label={`Delete conversation ${c.title}`}
                    className="rounded p-1 opacity-0 transition hover:bg-black/10 group-hover:opacity-100 focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-[#D97757]/60 dark:hover:bg-white/15"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </div>

          {/* Hardware & Local Engine Status Card */}
          <div className="border-t border-[#E5E2D9] p-3 text-[11px] dark:border-[#3A3935]">
            <div className="flex items-center gap-2 font-medium">
              <span
                className={`h-2 w-2 rounded-full ${
                  online ? "bg-emerald-600 dark:bg-emerald-400" : "bg-red-500"
                }`}
              />
              <span className="truncate">
                {online
                  ? (runtimeStatus?.deviceName ??
                      health?.engine?.chipBrand ??
                      "tensa")
                  : "Server offline"}
              </span>
            </div>
            {online && health?.engine && (
              <div className="mt-1.5 flex flex-wrap gap-1 text-[10px] text-[#6B685E] dark:text-[#A6A39A]">
                <span className="rounded-md bg-[#E4E1D6] px-1.5 py-0.5 dark:bg-[#2E2D2A]">
                  {health.engine.naxVerified ? "Metal 4 NAX" : "Metal"}
                </span>
                {health.engine.mtpAvailable && (
                  <span className="rounded-md bg-[#E4E1D6] px-1.5 py-0.5 dark:bg-[#2E2D2A]">
                    MTP K={health.engine.mtpDraftDepth}
                  </span>
                )}
                <span className="rounded-md bg-[#E4E1D6] px-1.5 py-0.5 dark:bg-[#2E2D2A]">
                  {stateCount} states
                </span>
                {sqliteEnabled && (
                  <span
                    title="Conversations persisted to local SQLite database"
                    className="rounded-md bg-[#D97757]/15 px-1.5 py-0.5 font-medium text-[#C66647] dark:text-[#E3886A]"
                  >
                    SQLite
                  </span>
                )}
              </div>
            )}
          </div>
          </aside>
        </>
      )}

      {/* Main Warm Editorial Workspace */}
      <main className="flex min-w-0 flex-1 flex-col">
        {/* Minimal Top Header */}
        <header className="flex h-13 shrink-0 items-center justify-between px-4">
          <div className="flex items-center gap-2">
            {!sidebarOpen && (
              <>
                <button
                  type="button"
                  onClick={() => setSidebarOpen(true)}
                  title="Show sidebar"
                  aria-label="Show sidebar"
                  className="rounded-lg p-2 text-[#6B685E] transition hover:bg-black/5 dark:text-[#A6A39A] dark:hover:bg-white/10"
                >
                  <PanelLeft className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={handleNewChat}
                  title="New chat"
                  aria-label="New chat"
                  className="rounded-lg p-2 text-[#D97757] transition hover:bg-[#D97757]/10"
                >
                  <Plus className="h-4 w-4" />
                </button>
              </>
            )}

            <span className="font-serif-editorial max-w-[260px] truncate text-sm text-[#57544C] dark:text-[#B5B2A8]">
              {activeConv && activeConv.messages.length > 0
                ? activeConv.title
                : ""}
            </span>

            {(() => {
              const curModelId = (activeConv?.model ?? "").toLowerCase();
              const caps = activeModelInfo?.tensa?.descriptor?.capabilities ?? [];
              const isVlm =
                caps.some((c) => c === "vision" || c === "vlm" || c === "multimodal") ||
                curModelId.includes("vl") ||
                curModelId.includes("gemma4") ||
                curModelId.includes("gemma-4") ||
                curModelId.includes("qwen4") ||
                curModelId.includes("vision") ||
                draftImages.length > 0;
              if (!isVlm) return null;
              return (
                <span
                  data-testid="vlm-capability-badge"
                  className="inline-flex items-center gap-1 rounded-full border border-sky-500/35 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-medium text-sky-700 dark:text-sky-300"
                >
                  <ImagePlus className="h-3 w-3" />
                  <span>
                    VLM · Multi-Image{draftImages.length > 0 ? ` (${draftImages.length}/4)` : ""}
                  </span>
                </span>
              );
            })()}

            {activeMountedAdapter && (
              <div
                data-testid="active-adapter-pill"
                className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-800 dark:text-emerald-200"
              >
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                <span className="font-mono">
                  {activeMountedAdapter.modelId ?? `lora:${activeMountedAdapter.name}`}
                </span>
                {onOpenTrain && (
                  <button
                    type="button"
                    onClick={onOpenTrain}
                    className="ml-0.5 rounded-full bg-emerald-600/15 px-1.5 py-0.2 text-[10px] font-semibold hover:bg-emerald-600/25"
                  >
                    Train / Flywheel →
                  </button>
                )}
              </div>
            )}

            {activeConv?.activeStateId && (
              <button
                type="button"
                disabled={isActiveGenerating}
                title="Click to unpin GPU state and send full conversation history"
                onClick={() =>
                  mutateConv(activeConv.id, (c) => ({
                    ...c,
                    activeStateId: undefined,
                    stateEncodedMessageCount: undefined,
                  }))
                }
                className="inline-flex items-center gap-1 rounded-full border border-[#D97757]/35 bg-[#D97757]/10 px-2.5 py-0.5 text-[11px] font-medium text-[#C66647] transition hover:bg-[#D97757]/20 dark:text-[#E3886A]"
              >
                <GitFork className="h-3 w-3" />
                <span>State pinned ×</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {feedbackSummary && (
              <div
                data-testid="chat-flywheel-queue-indicator"
                className="inline-flex items-center gap-1.5 rounded-full border border-[#D97757]/35 bg-[#D97757]/10 px-2.5 py-0.5 text-[11px] font-medium text-[#C66545] dark:text-[#E89174]"
              >
                <Flame className="h-3 w-3 shrink-0" />
                <span>Flywheel: {feedbackSummary.total}</span>
                {onPromoteToTrain && feedbackSummary.sftReady > 0 && (
                  <>
                    <span className="opacity-50">·</span>
                    <button
                      type="button"
                      disabled={feedbackBusy}
                      onClick={() => void handlePromoteChatFeedback("sft")}
                      title="Promote thumbs-up & corrected turns as SFT dataset in Train Studio"
                      className="hover:underline disabled:opacity-50"
                    >
                      SFT ({feedbackSummary.sftReady})
                    </button>
                  </>
                )}
                {onPromoteToTrain && feedbackSummary.dpoReady > 0 && (
                  <>
                    <span className="opacity-50">·</span>
                    <button
                      type="button"
                      disabled={feedbackBusy}
                      onClick={() => void handlePromoteChatFeedback("dpo")}
                      title="Promote corrected turns as DPO chosen/rejected pairs in Train Studio"
                      className="hover:underline disabled:opacity-50"
                    >
                      DPO ({feedbackSummary.dpoReady})
                    </button>
                  </>
                )}
                {onOpenTrain && (
                  <button
                    type="button"
                    onClick={onOpenTrain}
                    className="ml-0.5 rounded-full bg-[#D97757]/15 px-1.5 text-[10px] font-semibold hover:bg-[#D97757]/25"
                  >
                    Open
                  </button>
                )}
              </div>
            )}
            <button
              type="button"
              onClick={() => setSettingsOpen((o) => !o)}
              title="Parameters & JSON Schema"
              aria-label="Toggle parameters drawer"
              aria-expanded={settingsOpen}
              className={`rounded-lg p-2 transition ${
                settingsOpen
                  ? "bg-[#E4E1D6] text-[#141413] dark:bg-[#3A3935] dark:text-[#F4F3EE]"
                  : "text-[#6B685E] hover:bg-black/5 hover:text-[#141413] dark:text-[#A6A39A] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
              }`}
            >
              <SlidersHorizontal className="h-4 w-4" />
            </button>
          </div>
        </header>

        {bannerError && (
          <div
            role="alert"
            className="mb-2 flex w-full items-center justify-between gap-3 px-6"
          >
            <div className="flex w-full items-center justify-between gap-3 rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2 text-xs text-red-700 dark:text-red-300">
              <span>{bannerError}</span>
              <button
                type="button"
                onClick={() => setBannerError(null)}
                aria-label="Dismiss error"
                className="rounded p-0.5 hover:bg-red-500/15"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        {/* Scrollable Message Canvas or Anthropic Welcome Screen */}
        <div ref={scrollContainerRef} className="flex-1 overflow-y-auto">
          {!activeConv || activeConv.messages.length === 0 ? (
            <div className="flex min-h-full w-full flex-col items-center justify-center px-6 py-8 text-center">
              <div className="mb-4 flex items-center justify-center">
                <TensaLogo className="h-12 w-12 drop-shadow-md" />
              </div>
              <h1 className="font-serif-editorial text-3xl font-normal tracking-tight text-[#141413] sm:text-4xl dark:text-[#F4F3EE]">
                {timeGreeting()}, {userName}
              </h1>
              <p className="mt-2 text-sm text-[#6B685E] dark:text-[#A6A39A]">
                {activeConv?.model ?? models[0]?.id ?? "Tensa LLM"} running locally on{" "}
                {runtimeStatus?.deviceName ?? health?.engine?.chipBrand ?? "Tensa GPU"}{" "}
                {runtimeStatus?.backend ? `(${runtimeStatus.backend})` : ""}
              </p>

              <div className="mt-8 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() => void handleSend(item.prompt)}
                    className="rounded-2xl border border-[#E5E2D9] bg-white/75 p-3.5 text-left transition hover:border-[#D97757]/50 hover:bg-white dark:border-[#3A3935] dark:bg-[#2F2E2B]/70 dark:hover:border-[#D97757]/50 dark:hover:bg-[#34332F]"
                  >
                    <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                      {item.label}
                    </div>
                    <div className="mt-1 line-clamp-2 text-xs text-[#6B685E] dark:text-[#A6A39A]">
                      {item.prompt}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="w-full space-y-7 px-6 py-6">
              {activeConv.messages.map((msg, idx) => {
                const isThisStreaming = msg.id === activeStreamingMsgId;
                const isLast = idx === activeConv.messages.length - 1;

                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[82%] space-y-2 rounded-2xl bg-[#EDEBE2] px-4 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap text-[#141413] dark:bg-[#353430] dark:text-[#F4F3EE]">
                        {msg.images && msg.images.length > 0 && (
                          <div className="flex flex-wrap gap-2">
                            {msg.images.map((src, i) => (
                              <img
                                key={i}
                                src={src}
                                alt={`Attachment ${i + 1}`}
                                className="max-h-48 max-w-[220px] rounded-xl border border-black/10 object-cover dark:border-white/10"
                              />
                            ))}
                          </div>
                        )}
                        {msg.content && <div>{msg.content}</div>}
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={msg.id} className="group flex gap-3.5">
                    <div className="mt-1 flex h-6 w-6 shrink-0 items-center justify-center">
                      <WarmSparkMark
                        className={`h-5 w-5 ${isThisStreaming ? "animate-spin" : ""}`}
                      />
                    </div>
                    <div className="min-w-0 flex-1">
                      {msg.reasoning && (
                        <ThinkingBlock
                          reasoning={msg.reasoning}
                          isStreaming={isThisStreaming && !msg.content}
                          durationMs={msg.stats?.thinkingDurationMs}
                        />
                      )}

                      {msg.content ? (
                        <MarkdownView
                          content={msg.content}
                          apiKey={settings.apiKey}
                          isStreaming={isThisStreaming}
                        />
                      ) : isThisStreaming && !msg.reasoning && !msg.error ? (
                        <span className="inline-block h-4 w-2 animate-pulse rounded-xs bg-[#D97757]" />
                      ) : null}

                      {msg.error && (
                        <div className="mt-2 rounded-xl border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-sm text-red-600 dark:text-red-400">
                          {msg.error}
                        </div>
                      )}

                      {!isThisStreaming &&
                        isLast &&
                        (msg.stats?.finishReason === "length" ||
                          msg.stats?.finishReason === "max_tokens" ||
                          msg.stats?.finishReason === "incomplete") && (
                          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-900 dark:text-amber-200">
                            <span>
                              Reached Max Tokens ({settings.maxTokens}). You can
                              continue generating or raise Max Tokens in
                              Parameters.
                            </span>
                            <button
                              type="button"
                              disabled={isActiveGenerating}
                              onClick={() => void handleContinueInPlace(msg)}
                              className="rounded-lg bg-[#D97757] px-2.5 py-1 font-medium text-white transition hover:bg-[#C66647] disabled:opacity-40"
                            >
                              Continue generating
                            </button>
                          </div>
                        )}

                      {msg.toolCalls && msg.toolCalls.length > 0 && (
                        <div className="mt-3 space-y-2">
                          {msg.toolCalls.map((tc) => (
                            <div
                              key={tc.id}
                              className="rounded-xl border border-[#E5E2D9] bg-[#F3F1E8] p-3 text-xs dark:border-[#3A3935] dark:bg-[#2E2D2A]"
                            >
                              <div className="mb-1 flex items-center gap-1.5 font-mono font-semibold text-[#C66647] dark:text-[#E3886A]">
                                <Wrench className="h-3.5 w-3.5" />
                                <span>{tc.name}</span>
                              </div>
                              <pre className="overflow-x-auto font-mono text-[11px] opacity-85">
                                {tc.arguments}
                              </pre>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Inline Ideal-Reply Correction Box for Flywheel DPO + SFT */}
                      {!isThisStreaming && editingFeedbackMsgId === msg.id && (
                        <div className="mt-2 space-y-2 rounded-xl border border-[#D97757]/35 bg-[#FFF8F5] p-3 text-xs dark:bg-[#241B17]">
                          <div className="flex items-center justify-between text-[11px] font-semibold text-[#C66545] dark:text-[#E89174]">
                            <span>Edit Ideal Reply (saves DPO chosen/rejected + SFT pair)</span>
                            <button
                              type="button"
                              onClick={() => setEditingFeedbackMsgId(null)}
                              className="rounded p-0.5 hover:bg-black/10"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                          <textarea
                            rows={3}
                            value={idealReplyDraft}
                            onChange={(e) => setIdealReplyDraft(e.target.value)}
                            className="w-full rounded-lg border border-black/10 bg-white p-2 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
                          />
                          <div className="flex items-center justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setEditingFeedbackMsgId(null)}
                              className="rounded-lg px-2.5 py-1 text-[11px] text-[#6B6A64] hover:text-[#141413]"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              disabled={feedbackBusy || !idealReplyDraft.trim()}
                              onClick={() => void handleSubmitIdealReply(msg, idx)}
                              className="inline-flex items-center gap-1 rounded-lg bg-[#D97757] px-3 py-1 text-[11px] font-semibold text-white hover:bg-[#c56343] disabled:opacity-50"
                            >
                              <Flame className="h-3 w-3" />
                              Save to Flywheel
                            </button>
                          </div>
                        </div>
                      )}

                      {/* Subtle Action & Telemetry Strip */}
                      {!isThisStreaming && (
                        <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[11px] text-[#7A766B] dark:text-[#9A968C]">
                          <button
                            type="button"
                            onClick={() => copyMessage(msg.id, msg.content)}
                            title="Copy response"
                            className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-black/5 hover:text-[#141413] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
                          >
                            {copiedId === msg.id ? (
                              <Check className="h-3.5 w-3.5 text-[#D97757]" />
                            ) : (
                              <Copy className="h-3.5 w-3.5" />
                            )}
                          </button>
                          {msg.content.trim().length > 0 && (
                            <>
                              <button
                                type="button"
                                disabled={feedbackBusy}
                                onClick={() => void handleThumbUp(msg, idx)}
                                title="Good reply — add to Training Flywheel SFT pool"
                                className={`inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition ${
                                  ratedByMsgId[msg.id] === "positive"
                                    ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                    : "hover:bg-black/5 hover:text-emerald-700 dark:hover:bg-white/10 dark:hover:text-emerald-300"
                                }`}
                              >
                                <ThumbsUp className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                disabled={feedbackBusy}
                                onClick={() => {
                                  if (editingFeedbackMsgId === msg.id) {
                                    setEditingFeedbackMsgId(null);
                                  } else {
                                    setEditingFeedbackMsgId(msg.id);
                                    setIdealReplyDraft(msg.content);
                                  }
                                }}
                                title="Edit ideal reply — creates a DPO + SFT correction pair in the Training Flywheel"
                                className={`inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition ${
                                  ratedByMsgId[msg.id] === "corrected" ||
                                  editingFeedbackMsgId === msg.id
                                    ? "bg-[#D97757]/15 text-[#D97757]"
                                    : "hover:bg-black/5 hover:text-[#D97757] dark:hover:bg-white/10"
                                }`}
                              >
                                <ThumbsDown className="h-3.5 w-3.5" />
                              </button>
                            </>
                          )}
                          {isLast && (
                            <button
                              type="button"
                              onClick={() => void handleRegenerate()}
                              title="Retry"
                              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-black/5 hover:text-[#141413] dark:hover:bg-white/10 dark:hover:text-[#F4F3EE]"
                            >
                              <RefreshCw className="h-3.5 w-3.5" />
                            </button>
                          )}
                          {msg.stats?.stateId && (
                            <button
                              type="button"
                              onClick={() =>
                                void handleForkBranch(idx, msg.stats!.stateId!)
                              }
                              title="Zero-prefill fork into a new branch"
                              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 transition hover:bg-[#D97757]/15 hover:text-[#C66647] dark:hover:text-[#E3886A]"
                            >
                              <GitFork className="h-3.5 w-3.5" />
                              <span>Fork</span>
                            </button>
                          )}
                          {msg.stats && (
                            <span className="ml-1 font-mono text-[11px] opacity-80">
                              {Math.round(msg.stats.ttftMs)}ms TTFT ·{" "}
                              {msg.stats.tokPerSec.toFixed(1)} tok/s ·{" "}
                              {msg.stats.promptTokens} in
                              {msg.stats.cachedTokens > 0
                                ? ` (${Math.round(
                                    (msg.stats.cachedTokens /
                                      Math.max(msg.stats.promptTokens, 1)) *
                                      100,
                                  )}% cached)`
                                : ""}{" "}
                              / {msg.stats.completionTokens} out
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {/* Floating Claude.ai-Style Composer Card (Full Viewport Width) */}
        <div className="shrink-0 px-6 pt-2 pb-4">
          <div className="w-full">
            <div className="rounded-2xl border border-[#DFDCD2] bg-white px-4 pt-3 pb-2.5 shadow-sm transition focus-within:border-[#D97757]/70 dark:border-[#3D3C38] dark:bg-[#30302E] dark:focus-within:border-[#D97757]/70">
              {draftImages.length > 0 && (
                <div className="mb-2.5 flex flex-wrap gap-2">
                  {draftImages.map((src, idx) => (
                    <div key={idx} className="group relative">
                      <img
                        src={src}
                        alt={`Pending attachment ${idx + 1}`}
                        className="h-14 w-14 rounded-lg border border-[#DFDCD2] object-cover dark:border-[#4A4944]"
                      />
                      <button
                        type="button"
                        onClick={() => removeDraftImage(idx)}
                        aria-label={`Remove image ${idx + 1}`}
                        className="absolute -top-1.5 -right-1.5 flex h-4 w-4 items-center justify-center rounded-full bg-[#141413] text-white shadow-xs transition hover:bg-[#D97757]"
                      >
                        <X className="h-2.5 w-2.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
              <input
                ref={imageInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/gif"
                multiple
                className="hidden"
                onChange={(e) => {
                  if (e.target.files) {
                    appendDraftImages(e.target.files);
                    e.target.value = "";
                  }
                }}
              />
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => setActiveInput(e.target.value)}
                onPaste={(e) => {
                  const files = e.clipboardData?.files;
                  if (files && files.length > 0) {
                    appendDraftImages(files);
                  }
                }}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing
                  ) {
                    if (!isActiveGenerating) {
                      e.preventDefault();
                      void handleSend();
                    }
                  }
                }}
                placeholder="How can I help you today?"
                className="max-h-52 w-full resize-none bg-transparent text-[15px] leading-relaxed outline-none placeholder:text-[#8C887D] dark:placeholder:text-[#8E8B82]"
              />
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    disabled={isActiveGenerating || draftImages.length >= 4}
                    onClick={() => imageInputRef.current?.click()}
                    title="Attach image for vision models (up to 4 images, PNG/JPEG/WebP/GIF)"
                    aria-label="Attach image"
                    className="rounded-lg p-1.5 text-[#57544C] transition hover:bg-[#F0EEE6] disabled:opacity-40 dark:text-[#C4C1B8] dark:hover:bg-[#3A3935]"
                  >
                    <ImagePlus className="h-4 w-4" />
                  </button>
                  {/* Model Alias Selector inside Composer (Claude.ai style) */}
                  <div className="relative">
                    {(() => {
                      const selectedModel =
                        activeConv?.model ?? models[0]?.id ?? "qwen4-instant";
                      const hasSelectedOption = models.some(
                        (m) => m.id === selectedModel,
                      );
                      return (
                        <select
                          aria-label="Select model alias"
                          value={selectedModel}
                          disabled={isActiveGenerating}
                          onChange={(e) => {
                            const nextModel = e.target.value;
                            const nextInfo = models.find((m) => m.id === nextModel);
                            const nextFam =
                              nextInfo?.tensa?.descriptor?.family ?? nextInfo?.owned_by;
                            const forceOpenAiChat =
                              nextModel.startsWith("lora:") ||
                              nextFam === "tensa-lora" ||
                              nextFam === "causal_lm";
                            if (activeConv) {
                              mutateConv(activeConv.id, (c) => ({
                                ...c,
                                model: nextModel,
                                apiMode: forceOpenAiChat ? "chat" : c.apiMode,
                              }));
                            }
                          }}
                          className="cursor-pointer appearance-none rounded-lg border border-transparent py-1 pr-6 pl-2 text-xs font-medium text-[#57544C] outline-none transition hover:bg-[#F0EEE6] dark:text-[#C4C1B8] dark:hover:bg-[#3A3935]"
                        >
                          {!hasSelectedOption && selectedModel && (
                            <option
                              value={selectedModel}
                              className="bg-[#FAF9F5] text-[#141413] dark:bg-[#262624] dark:text-[#F4F3EE]"
                            >
                              {selectedModel} (legacy)
                            </option>
                          )}
                          {models.map((m) => (
                            <option
                              key={m.id}
                              value={m.id}
                              className="bg-[#FAF9F5] text-[#141413] dark:bg-[#262624] dark:text-[#F4F3EE]"
                            >
                              {m.id}
                            </option>
                          ))}
                        </select>
                      );
                    })()}
                    <ChevronDown className="pointer-events-none absolute top-1/2 right-1.5 h-3 w-3 -translate-y-1/2 opacity-60" />
                  </div>

                  {activeModelFamily && (
                    <span
                      className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-medium ${
                        activeModelFamily === "tensa-lora"
                          ? "border border-emerald-500/35 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                          : "bg-[#F0EEE6] text-[#6B685E] dark:bg-[#3A3935] dark:text-[#A6A39A]"
                      }`}
                    >
                      {activeModelFamily === "tensa-lora"
                        ? "LoRA · tensa.artifact/1 ✓"
                        : activeModelFamily}
                    </span>
                  )}

                  {/* Protocol Switcher (Anthropic / OpenAI Chat / Responses) */}
                  <div className="flex items-center rounded-lg bg-[#F0EEE6] p-0.5 text-[11px] dark:bg-[#252422]">
                    {(["anthropic", "chat", "responses"] as ApiMode[]).map(
                      (mode) => (
                        <button
                          key={mode}
                          type="button"
                          disabled={isActiveGenerating}
                          onClick={() =>
                            activeConv &&
                            mutateConv(activeConv.id, (c) => ({
                              ...c,
                              apiMode: mode,
                              activeStateId: undefined,
                              stateEncodedMessageCount: undefined,
                            }))
                          }
                          className={`rounded-md px-2 py-0.5 font-medium transition ${
                            activeConv?.apiMode === mode
                              ? "bg-white text-[#141413] shadow-2xs dark:bg-[#3A3935] dark:text-[#F4F3EE]"
                              : "text-[#6B685E] hover:text-[#141413] dark:text-[#9A968C] dark:hover:text-[#F4F3EE]"
                          }`}
                        >
                          {protocolLabel(mode)}
                        </button>
                      ),
                    )}
                  </div>

                  {settings.jsonSchemaEnabled && (
                    <span className="rounded-full bg-[#D97757]/15 px-2 py-0.5 text-[11px] font-medium text-[#C66647] dark:text-[#E3886A]">
                      JSON Schema
                    </span>
                  )}
                  {settings.reasoningEffort !== "auto" && (
                    <span className="rounded-full bg-[#F0EEE6] px-2 py-0.5 text-[11px] text-[#6B685E] dark:bg-[#3A3935] dark:text-[#A6A39A]">
                      {settings.reasoningEffort}
                    </span>
                  )}
                </div>

                {/* Anthropic Terracotta Send / Stop Button */}
                {isActiveGenerating ? (
                  <button
                    type="button"
                    onClick={() => handleStop()}
                    title="Stop generation in this conversation"
                    aria-label="Stop generation"
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#D97757] text-white transition hover:bg-[#C66647]"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void handleSend()}
                    disabled={!input.trim() && draftImages.length === 0}
                    title="Send message"
                    aria-label="Send message"
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#D97757] text-white transition hover:bg-[#C66647] disabled:bg-[#D97757]/35"
                  >
                    <ArrowUp className="h-4 w-4" />
                  </button>
                )}
              </div>
            </div>
            <p className="mt-2 text-center text-[11px] text-[#8C887D] dark:text-[#7E7B72]">
              100% local native GPU inference via Tensa · Enter to send, Shift+Enter
              for new line
            </p>
          </div>
        </div>
      </main>

      {/* Right Settings Drawer */}
      <SettingsDrawer
        open={settingsOpen}
        apiMode={activeConv?.apiMode ?? "anthropic"}
        settings={settings}
        onChange={setSettings}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
}
