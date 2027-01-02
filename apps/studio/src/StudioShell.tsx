import {
  Activity,
  AlertCircle,
  AudioLines,
  Box,
  Check,
  CheckCircle2,
  ChevronDown,
  Cpu,
  Film,
  Flame,
  Gauge,
  Grid3x3,
  Image as ImageIcon,
  Layers,
  Loader2,
  MessageSquare,
  Mic,
  Moon,
  Music,
  Pencil,
  Plus,
  Power,
  Puzzle,
  Radio,
  Scale,
  Shapes,
  Sparkles,
  Sun,
  Terminal,
  Trash2,
  UserPlus,
  Wrench,
  X,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { App as ChatPage } from "./App";
import { TensaLogo } from "./components/TensaLogo";
import { DecidePage, type PromotedTrainDataset } from "./pages/DecidePage";
import { EmbedRerankPage } from "./pages/EmbedRerankPage";
import { ImagePage } from "./pages/ImagePage";
import { MusicPage } from "./pages/MusicPage";
import { RealtimePage } from "./pages/RealtimePage";
import { RuntimePage } from "./pages/RuntimePage";
import { SpeechPage } from "./pages/SpeechPage";
import { SvgPage } from "./pages/SvgPage";
import { TrainPage } from "./pages/TrainPage";
import { TranscribePage } from "./pages/TranscribePage";
import { VideoPage } from "./pages/VideoPage";
import {
  createStudioUser,
  deleteStudioUser,
  fetchJobs,
  fetchRuntimeModels,
  fetchRuntimeStatus,
  fetchUsers,
  formatBytes,
  type JobRecord,
  type ModelSnapshot,
  type RuntimeEventPayload,
  type RuntimeStatus,
  type StudioPanelDescriptor,
  type StudioUser,
  unloadRuntimeModel,
  updateStudioUser,
} from "./runtimeApi";
import {
  fetchMountedAdapter,
  fetchTrainJobs,
  fetchTrainSessions,
  type MountedAdapterStatus,
  type TrainJobInfo,
  type TrainSessionInfo,
} from "./trainApi";

interface ModelLoadNotice {
  modelId: string;
  phase: "loading" | "ready" | "error";
  firstLoad: boolean;
  startedAtMs: number;
  elapsedMs?: number;
  error?: string;
}

function formatDurationCompact(ms: number): string {
  const safeMs = Math.max(0, ms);
  if (safeMs < 1000) return `${Math.round(safeMs)}ms`;
  const secs = safeMs / 1000;
  if (secs < 60) return `${secs.toFixed(1)}s`;
  const mins = Math.floor(secs / 60);
  const rem = Math.round(secs % 60);
  return `${mins}m ${rem}s`;
}

type BuiltinTab =
  | "chat"
  | "realtime"
  | "decide"
  | "tts"
  | "asr"
  | "music"
  | "image"
  | "video"
  | "embed"
  | "svg"
  | "train"
  | "runtime";

type StudioTab = BuiltinTab | `panel:${string}`;

interface NavItem {
  id: BuiltinTab;
  label: string;
  icon: typeof MessageSquare;
  /** Required capability slugs (any match shows this tab). `null` means always visible. */
  capabilities: readonly string[] | null;
}

const NAV_ITEMS: NavItem[] = [
  { id: "chat", label: "Chat", icon: MessageSquare, capabilities: ["chat"] },
  { id: "realtime", label: "Realtime", icon: Radio, capabilities: ["realtime"] },
  { id: "decide", label: "Decide", icon: Scale, capabilities: ["decide"] },
  { id: "tts", label: "Speech", icon: AudioLines, capabilities: null },
  { id: "asr", label: "Transcribe", icon: Mic, capabilities: ["asr"] },
  { id: "music", label: "Music", icon: Music, capabilities: ["music"] },
  { id: "image", label: "Image", icon: ImageIcon, capabilities: ["image"] },
  { id: "video", label: "Video", icon: Film, capabilities: ["video"] },
  { id: "embed", label: "Embed", icon: Grid3x3, capabilities: ["embed", "rerank"] },
  { id: "svg", label: "SVG", icon: Shapes, capabilities: ["svg"] },
  { id: "train", label: "Train", icon: Flame, capabilities: ["train"] },
  { id: "runtime", label: "Runtime", icon: Cpu, capabilities: null },
];

const PANEL_ICONS: Record<string, typeof MessageSquare> = {
  activity: Activity,
  box: Box,
  cpu: Cpu,
  gauge: Gauge,
  layers: Layers,
  puzzle: Puzzle,
  sparkles: Sparkles,
  terminal: Terminal,
  wrench: Wrench,
  zap: Zap,
};

function resolvePanelIcon(name: string): typeof MessageSquare {
  return PANEL_ICONS[name.toLowerCase()] ?? Puzzle;
}

function isSafePanelRoutePath(routePath: string): boolean {
  return (
    routePath.startsWith("/") &&
    !routePath.startsWith("//") &&
    !routePath.includes("..") &&
    !routePath.includes("\\")
  );
}

const STORAGE_THEME = "tensa_studio_theme_v1";
const STORAGE_USER_LOCAL = "tensa_studio_active_user_v1";
const STORAGE_USER_SESSION = "tensa_studio_tab_user_v1";

const USER_COLORS = [
  "#d97757",
  "#2d7a56",
  "#3b82f6",
  "#8b5cf6",
  "#ec4899",
  "#d97706",
  "#0891b2",
  "#dc2626",
];

function readInitialTheme(): boolean {
  try {
    const saved =
      localStorage.getItem(STORAGE_THEME) ||
      localStorage.getItem("qwen4_rs_theme_v1") ||
      localStorage.getItem("qwen4_ui_theme_v1");
    if (saved) return saved === "dark";
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  } catch {
    return false;
  }
}

function readInitialUserId(): string {
  try {
    return (
      sessionStorage.getItem(STORAGE_USER_SESSION) ||
      localStorage.getItem(STORAGE_USER_LOCAL) ||
      "default"
    );
  } catch {
    return "default";
  }
}

export function StudioShell() {
  const [tab, setTab] = useState<StudioTab>("chat");
  // Keep-alive lazy mount set so switching tabs NEVER aborts Chat streams or clears workbenches.
  const [mountedTabs, setMountedTabs] = useState<Record<string, boolean>>({
    chat: true,
    realtime: false,
    decide: false,
    tts: false,
    asr: false,
    music: false,
    image: false,
    video: false,
    embed: false,
    svg: false,
    train: false,
    runtime: false,
  });

  const [dark, setDark] = useState<boolean>(readInitialTheme);
  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const [models, setModels] = useState<ModelSnapshot[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [trainJobs, setTrainJobs] = useState<TrainJobInfo[]>([]);
  const [trainSessions, setTrainSessions] = useState<TrainSessionInfo[]>([]);
  const [mountedAdapter, setMountedAdapter] = useState<MountedAdapterStatus | null>(null);
  const [preferredChatModel, setPreferredChatModel] = useState<string | null>(null);
  const [chatModelsRefreshNonce, setChatModelsRefreshNonce] = useState<number>(0);
  const [promotedTrainDataset, setPromotedTrainDataset] =
    useState<PromotedTrainDataset | null>(null);

  // Live model-loading notifications & green-ready transition state for top bar pills.
  const [loadNotices, setLoadNotices] = useState<ModelLoadNotice[]>([]);
  const [justReadyIds, setJustReadyIds] = useState<Record<string, number>>({});
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const dismissTimersRef = useRef<Record<string, number>>({});
  const readyAnimTimersRef = useRef<Record<string, number>>({});
  const loadStartRef = useRef<Record<string, { startedAtMs: number; firstLoad: boolean }>>({});

  // Multi-user profile state (isolated per browser tab via sessionStorage so two users can chat
  // concurrently from separate tabs against Qwen4's continuous-batching engine).
  const [users, setUsers] = useState<StudioUser[]>([
    {
      id: "default",
      name: "Default",
      avatarColor: "#d97757",
      conversationCount: 0,
      createdAt: 0,
      updatedAt: 0,
    },
  ]);
  const [activeUserId, setActiveUserId] = useState<string>(readInitialUserId);
  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const [newUserName, setNewUserName] = useState("");
  const [newUserColor, setNewUserColor] = useState(USER_COLORS[1]);
  const [editingUserId, setEditingUserId] = useState<string | null>(null);
  const [editingUserName, setEditingUserName] = useState("");
  const [userError, setUserError] = useState<string | null>(null);
  const userMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem(STORAGE_THEME, dark ? "dark" : "light");
    } catch {
      // ignore
    }
  }, [dark]);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (userMenuRef.current && !userMenuRef.current.contains(e.target as Node)) {
        setUserMenuOpen(false);
        setEditingUserId(null);
      }
    };
    if (userMenuOpen) {
      document.addEventListener("mousedown", handleOutside);
      return () => document.removeEventListener("mousedown", handleOutside);
    }
  }, [userMenuOpen]);

  const selectTab = useCallback((next: StudioTab) => {
    setTab(next);
    setMountedTabs((prev) => (prev[next] ? prev : { ...prev, [next]: true }));
  }, []);

  const refreshUsers = useCallback(async () => {
    const list = await fetchUsers();
    if (list.length > 0) {
      setUsers(list);
      setActiveUserId((cur) => (list.some((u) => u.id === cur) ? cur : list[0].id));
    }
  }, []);

  const refresh = useCallback(async () => {
    const [st, ms, js, tJobs, tSess, mounted] = await Promise.all([
      fetchRuntimeStatus(),
      fetchRuntimeModels(),
      fetchJobs(),
      fetchTrainJobs().catch(() => []),
      fetchTrainSessions().catch(() => ({ sessions: [], maxSessions: 2 })),
      fetchMountedAdapter().catch(() => null),
    ]);
    setStatus(st);
    setModels(ms);
    setJobs(js);
    setTrainJobs(tJobs);
    setTrainSessions(tSess.sessions);
    setMountedAdapter(mounted);
  }, []);

  const openChatWithModel = useCallback(
    (modelId?: string) => {
      if (modelId) {
        setPreferredChatModel(modelId);
      }
      setChatModelsRefreshNonce((n) => n + 1);
      selectTab("chat");
    },
    [selectTab],
  );

  const openTrainWithDataset = useCallback(
    (dataset: PromotedTrainDataset) => {
      setPromotedTrainDataset(dataset);
      selectTab("train");
    },
    [selectTab],
  );

  const dismissNotice = useCallback((modelId: string) => {
    const existing = dismissTimersRef.current[modelId];
    if (existing !== undefined) {
      window.clearTimeout(existing);
      delete dismissTimersRef.current[modelId];
    }
    setLoadNotices((prev) => prev.filter((n) => n.modelId !== modelId));
  }, []);

  const scheduleNoticeDismiss = useCallback(
    (modelId: string, delayMs: number) => {
      const existing = dismissTimersRef.current[modelId];
      if (existing !== undefined) {
        window.clearTimeout(existing);
      }
      dismissTimersRef.current[modelId] = window.setTimeout(() => {
        delete dismissTimersRef.current[modelId];
        setLoadNotices((prev) => prev.filter((n) => n.modelId !== modelId));
      }, delayMs);
    },
    [],
  );

  const triggerReadyPillAnimation = useCallback((modelId: string) => {
    const existing = readyAnimTimersRef.current[modelId];
    if (existing !== undefined) {
      window.clearTimeout(existing);
    }
    setJustReadyIds((prev) => ({ ...prev, [modelId]: Date.now() }));
    readyAnimTimersRef.current[modelId] = window.setTimeout(() => {
      delete readyAnimTimersRef.current[modelId];
      setJustReadyIds((prev) => {
        if (!(modelId in prev)) return prev;
        const next = { ...prev };
        delete next[modelId];
        return next;
      });
    }, 2600);
  }, []);

  useEffect(() => {
    const hasLoading =
      models.some((m) => m.state === "loading") ||
      loadNotices.some((n) => n.phase === "loading");
    if (!hasLoading) return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 500);
    return () => window.clearInterval(id);
  }, [models, loadNotices]);

  useEffect(() => {
    return () => {
      for (const timer of Object.values(dismissTimersRef.current)) {
        window.clearTimeout(timer);
      }
      for (const timer of Object.values(readyAnimTimersRef.current)) {
        window.clearTimeout(timer);
      }
    };
  }, []);

  useEffect(() => {
    void refresh();
    void refreshUsers();
    let es: EventSource | null = null;
    try {
      es = new EventSource("/v1/runtime/events");
      es.addEventListener("snapshot", (event: MessageEvent) => {
        try {
          const payload = JSON.parse(String(event.data)) as {
            status?: RuntimeStatus;
            models?: ModelSnapshot[];
          };
          if (payload.status) setStatus(payload.status);
          if (Array.isArray(payload.models)) {
            setModels(payload.models);
            const loadingSnapshots = payload.models.filter((m) => m.state === "loading");
            if (loadingSnapshots.length > 0) {
              setLoadNotices((prev) => {
                const next = [...prev];
                for (const m of loadingSnapshots) {
                  const startedAtMs = m.loadingStartedAtUnixMs ?? Date.now();
                  const firstLoad = (m.loadCount ?? 0) === 0;
                  loadStartRef.current[m.descriptor.id] = { startedAtMs, firstLoad };
                  const idx = next.findIndex((n) => n.modelId === m.descriptor.id);
                  const entry: ModelLoadNotice = {
                    modelId: m.descriptor.id,
                    phase: "loading",
                    firstLoad,
                    startedAtMs,
                  };
                  if (idx >= 0) next[idx] = entry;
                  else next.push(entry);
                }
                return next;
              });
            }
          }
        } catch {
          void refresh();
        }
      });
      es.addEventListener("runtime", (event: MessageEvent) => {
        try {
          const ev = JSON.parse(String(event.data)) as RuntimeEventPayload;
          if (ev.type === "modelLoading") {
            const startedAtMs = ev.startedAtUnixMs ?? Date.now();
            const firstLoad = ev.firstLoad ?? true;
            loadStartRef.current[ev.modelId] = { startedAtMs, firstLoad };
            const existingDismiss = dismissTimersRef.current[ev.modelId];
            if (existingDismiss !== undefined) {
              window.clearTimeout(existingDismiss);
              delete dismissTimersRef.current[ev.modelId];
            }
            setModels((prev) =>
              prev.map((m) =>
                m.descriptor.id === ev.modelId
                  ? { ...m, state: "loading", loadingStartedAtUnixMs: startedAtMs }
                  : m,
              ),
            );
            setLoadNotices((prev) => {
              const entry: ModelLoadNotice = {
                modelId: ev.modelId,
                phase: "loading",
                firstLoad,
                startedAtMs,
              };
              const idx = prev.findIndex((n) => n.modelId === ev.modelId);
              if (idx >= 0) {
                const next = [...prev];
                next[idx] = entry;
                return next;
              }
              return [...prev, entry];
            });
          } else if (ev.type === "modelLoaded") {
            const tracked = loadStartRef.current[ev.modelId];
            const firstLoad = ev.firstLoad ?? tracked?.firstLoad ?? false;
            const elapsedMs =
              ev.elapsedMs ?? (tracked ? Math.max(0, Date.now() - tracked.startedAtMs) : undefined);
            delete loadStartRef.current[ev.modelId];
            setModels((prev) =>
              prev.map((m) =>
                m.descriptor.id === ev.modelId
                  ? {
                      ...m,
                      state: "ready",
                      allocatedBytes: ev.allocatedBytes,
                      loadCount: (m.loadCount ?? 0) + 1,
                      loadingStartedAtUnixMs: undefined,
                    }
                  : m,
              ),
            );
            triggerReadyPillAnimation(ev.modelId);
            setLoadNotices((prev) => {
              const entry: ModelLoadNotice = {
                modelId: ev.modelId,
                phase: "ready",
                firstLoad,
                startedAtMs: tracked?.startedAtMs ?? Date.now(),
                elapsedMs,
              };
              const idx = prev.findIndex((n) => n.modelId === ev.modelId);
              if (idx >= 0) {
                const next = [...prev];
                next[idx] = entry;
                return next;
              }
              return [...prev, entry];
            });
            scheduleNoticeDismiss(ev.modelId, 4500);
          } else if (ev.type === "modelLoadFailed") {
            const tracked = loadStartRef.current[ev.modelId];
            const firstLoad = ev.firstLoad ?? tracked?.firstLoad ?? false;
            delete loadStartRef.current[ev.modelId];
            setModels((prev) =>
              prev.map((m) =>
                m.descriptor.id === ev.modelId
                  ? { ...m, state: "unloaded", loadingStartedAtUnixMs: undefined }
                  : m,
              ),
            );
            setLoadNotices((prev) => {
              const entry: ModelLoadNotice = {
                modelId: ev.modelId,
                phase: "error",
                firstLoad,
                startedAtMs: tracked?.startedAtMs ?? Date.now(),
                elapsedMs: ev.elapsedMs,
                error: ev.reason,
              };
              const idx = prev.findIndex((n) => n.modelId === ev.modelId);
              if (idx >= 0) {
                const next = [...prev];
                next[idx] = entry;
                return next;
              }
              return [...prev, entry];
            });
            scheduleNoticeDismiss(ev.modelId, 10000);
          } else if (ev.type === "modelUnloaded") {
            delete loadStartRef.current[ev.modelId];
            setModels((prev) =>
              prev.map((m) =>
                m.descriptor.id === ev.modelId
                  ? { ...m, state: "unloaded", allocatedBytes: 0, loadingStartedAtUnixMs: undefined }
                  : m,
              ),
            );
            setLoadNotices((prev) =>
              prev.filter((n) => !(n.modelId === ev.modelId && n.phase === "loading")),
            );
          }
        } catch {
          // fall through to refresh
        }
        void refresh();
      });
    } catch {
      // Runtime SSE unavailable when served by legacy standalone server.
    }
    return () => {
      es?.close();
    };
  }, [refresh, refreshUsers, scheduleNoticeDismiss, triggerReadyPillAnimation]);

  const switchUser = useCallback((id: string) => {
    setActiveUserId(id);
    setUserMenuOpen(false);
    setEditingUserId(null);
    setUserError(null);
    try {
      sessionStorage.setItem(STORAGE_USER_SESSION, id);
      localStorage.setItem(STORAGE_USER_LOCAL, id);
    } catch {
      // ignore
    }
  }, []);

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newUserName.trim();
    if (!trimmed) return;
    setUserError(null);
    try {
      const created = await createStudioUser(trimmed, newUserColor);
      setNewUserName("");
      setNewUserColor(USER_COLORS[(users.length + 1) % USER_COLORS.length]);
      await refreshUsers();
      switchUser(created.id);
    } catch (err) {
      setUserError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRenameUser = async (id: string) => {
    const trimmed = editingUserName.trim();
    if (!trimmed) return;
    setUserError(null);
    try {
      await updateStudioUser(id, { name: trimmed });
      setEditingUserId(null);
      await refreshUsers();
    } catch (err) {
      setUserError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteUser = async (id: string) => {
    setUserError(null);
    try {
      await deleteStudioUser(id);
      if (activeUserId === id) {
        switchUser("default");
      }
      await refreshUsers();
    } catch (err) {
      setUserError(err instanceof Error ? err.message : String(err));
    }
  };

  const activeUser = useMemo(
    () => users.find((u) => u.id === activeUserId) ?? users[0],
    [users, activeUserId],
  );

  // Dynamically filter built-in workbenches by host-advertised capabilities (keeping all tabs
  // when connected to a legacy server that omits `capabilities`, and always keeping `runtime`).
  const visibleNavItems = useMemo(() => {
    const caps = status?.capabilities;
    if (!caps || caps.length === 0) return NAV_ITEMS;
    const capSet = new Set(caps.map((c) => c.toLowerCase()));
    return NAV_ITEMS.filter(
      (item) =>
        item.capabilities === null || item.capabilities.some((slug) => capSet.has(slug)),
    );
  }, [status?.capabilities]);

  const extensionPanels: StudioPanelDescriptor[] = useMemo(
    () =>
      (status?.studioPanels ?? []).filter((panel) => isSafePanelRoutePath(panel.routePath)),
    [status?.studioPanels],
  );

  const visibleTabIds = useMemo<StudioTab[]>(
    () => [
      ...visibleNavItems.map((item) => item.id),
      ...extensionPanels.map((panel): StudioTab => `panel:${panel.id}`),
    ],
    [visibleNavItems, extensionPanels],
  );

  // Redirect to the first available tab if the current tab is not advertised by this host.
  useEffect(() => {
    if (visibleTabIds.length > 0 && !visibleTabIds.includes(tab)) {
      selectTab(visibleTabIds[0]);
    }
  }, [visibleTabIds, tab, selectTab]);

  const headerModels = useMemo(
    () =>
      models.filter(
        (m) => m.state === "loading" || m.state === "ready" || m.state === "unloading",
      ),
    [models],
  );
  const activeJobCount = jobs.filter(
    (j) => j.state === "queued" || j.state === "loading_model" || j.state === "running",
  ).length;
  const activeTrainJobs = useMemo(
    () => trainJobs.filter((j) => j.status === "running" || j.status === "paused"),
    [trainJobs],
  );
  const activeTrainCount = activeTrainJobs.length + trainSessions.length;
  const effectiveBudget =
    status?.effectiveBudgetBytes && status.effectiveBudgetBytes > 0
      ? status.effectiveBudgetBytes
      : (status?.memoryBudgetBytes ?? 0);
  const memPct =
    status && effectiveBudget > 0
      ? Math.min(100, Math.round((status.deviceAllocatedBytes / effectiveBudget) * 100))
      : 0;
  const pressureTier = status?.memoryPressure?.toLowerCase();

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#FAF9F5] text-[#141413] dark:bg-[#141413] dark:text-[#F4F3EE]">
      {/* Shared left capability rail */}
      <aside className="flex w-[68px] shrink-0 flex-col items-center border-r border-[#E5E2D9] bg-[#F2EFE7] py-3 dark:border-[#2A2A27] dark:bg-[#181816]">
        <button
          type="button"
          onClick={() => selectTab(visibleTabIds[0] ?? "runtime")}
          className="group mb-3 flex h-10 w-10 items-center justify-center rounded-xl transition-transform duration-200 hover:scale-[1.05] active:scale-[0.97]"
          title="Tensa Studio"
        >
          <TensaLogo className="h-10 w-10 drop-shadow-sm transition-all duration-200 group-hover:drop-shadow-md" />
        </button>

        <nav className="flex flex-1 flex-col items-center gap-1 overflow-y-auto">
          {visibleNavItems.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            const showJobDot =
              (item.id === "runtime" && activeJobCount > 0) ||
              (item.id === "train" && activeTrainCount > 0);
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => selectTab(item.id)}
                title={item.label}
                className={`relative flex h-12 w-13 shrink-0 flex-col items-center justify-center rounded-xl transition ${
                  active
                    ? "bg-[#D97757]/15 text-[#C66545] font-semibold dark:bg-[#D97757]/20 dark:text-[#E89174]"
                    : "text-[#6B6A64] hover:bg-black/5 hover:text-[#141413] dark:text-[#9E9C94] dark:hover:bg-white/6 dark:hover:text-[#F4F3EE]"
                }`}
              >
                <Icon className="h-[18px] w-[18px]" />
                <span className="mt-0.5 text-[10px] leading-none">{item.label}</span>
                {showJobDot && (
                  <span className="absolute top-1.5 right-2 h-2 w-2 animate-pulse rounded-full bg-[#D97757]" />
                )}
              </button>
            );
          })}
          {extensionPanels.length > 0 && (
            <span className="my-1 h-px w-8 bg-[#DDD9CE] dark:bg-[#2E2E2B]" />
          )}
          {extensionPanels.map((panel) => {
            const panelTabId: StudioTab = `panel:${panel.id}`;
            const Icon = resolvePanelIcon(panel.icon);
            const active = tab === panelTabId;
            return (
              <button
                key={panel.id}
                type="button"
                onClick={() => selectTab(panelTabId)}
                title={panel.label}
                className={`relative flex h-12 w-13 shrink-0 flex-col items-center justify-center rounded-xl transition ${
                  active
                    ? "bg-[#D97757]/15 text-[#C66545] font-semibold dark:bg-[#D97757]/20 dark:text-[#E89174]"
                    : "text-[#6B6A64] hover:bg-black/5 hover:text-[#141413] dark:text-[#9E9C94] dark:hover:bg-white/6 dark:hover:text-[#F4F3EE]"
                }`}
              >
                <Icon className="h-[18px] w-[18px]" />
                <span className="mt-0.5 max-w-[50px] truncate text-[10px] leading-none">
                  {panel.label}
                </span>
              </button>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={() => setDark((d) => !d)}
          title={dark ? "Switch to light theme" : "Switch to dark theme"}
          className="mt-2 flex h-9 w-9 items-center justify-center rounded-xl border border-[#E5E2D9] bg-white/70 text-[#57564F] transition hover:bg-white hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#A3A199] dark:hover:bg-[#2B2B28] dark:hover:text-[#F4F3EE]"
        >
          {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </aside>

      {/* Main viewport + unified top telemetry & multi-user bar */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <header className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-[#E5E2D9] bg-[#FAF9F5]/95 px-4 text-xs backdrop-blur-sm dark:border-[#2A2A27] dark:bg-[#161614]/95">
          {/* Left: Brand wordmark + Hardware + VRAM telemetry */}
          <div className="flex min-w-0 items-center gap-3">
            <span className="hidden items-baseline gap-1 select-none sm:inline-flex">
              <span className="text-[13px] font-semibold tracking-tight text-[#141413] dark:text-[#F4F3EE]">
                Tensa
              </span>
              <span className="text-[11px] font-medium tracking-wide text-[#8C897F] uppercase dark:text-[#8E8C84]">
                Studio
              </span>
            </span>
            <span className="hidden h-3.5 w-px bg-[#E5E2D9] sm:inline-block dark:bg-[#2E2E2B]" />
            {status ? (
              <>
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  <span className="h-2 w-2 rounded-full bg-emerald-500" />
                  <span className="truncate">{status.deviceName}</span>
                </span>
                <span className="hidden rounded-md border border-[#E5E2D9] bg-[#F2EFE7] px-1.5 py-0.5 font-mono text-[10px] text-[#57564F] uppercase sm:inline dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#A3A199]">
                  {status.metalTier ?? status.backend}
                </span>
                <div
                  className="hidden items-center gap-2 md:flex"
                  title={[
                    `Allocated: ${formatBytes(status.deviceAllocatedBytes)}`,
                    `Budget: ${formatBytes(effectiveBudget)}`,
                    status.systemAvailableBytes !== undefined
                      ? `Safe Available: ${formatBytes(status.systemAvailableBytes)}`
                      : null,
                    status.systemWiredBytes !== undefined
                      ? `System Wired: ${formatBytes(status.systemWiredBytes)}`
                      : null,
                    pressureTier ? `Memory Pressure: ${pressureTier}` : null,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                >
                  <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[#E5E2D9] dark:bg-[#2A2A27]">
                    <div
                      className={`h-full transition-all ${
                        pressureTier === "critical" || memPct >= 85
                          ? "bg-red-500"
                          : pressureTier === "warning" || memPct >= 65
                            ? "bg-amber-500"
                            : "bg-[#D97757]"
                      }`}
                      style={{ width: `${memPct}%` }}
                    />
                  </div>
                  <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#A3A199]">
                    {formatBytes(status.deviceAllocatedBytes)} / {formatBytes(effectiveBudget)}
                  </span>
                  {pressureTier && pressureTier !== "normal" && (
                    <span
                      className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                        pressureTier === "critical"
                          ? "bg-red-500/15 text-red-700 dark:text-red-300"
                          : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                      }`}
                    >
                      {pressureTier}
                    </span>
                  )}
                </div>
              </>
            ) : (
              <span className="text-[#6B6A64] dark:text-[#9E9C94]">Tensa Studio</span>
            )}
          </div>

          {/* Center/Right: Resident & loading model pills + User switcher */}
          <div className="flex items-center gap-2.5">
            <div className="hidden max-w-[46vw] items-center gap-1.5 overflow-x-auto md:flex">
              {activeTrainJobs.map((tj) => (
                <button
                  key={tj.jobId}
                  type="button"
                  onClick={() => selectTab("train")}
                  title={`Active training job (${tj.phase}) · Click to inspect`}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-[#D97757]/45 bg-[#D97757]/12 px-2.5 py-0.5 text-[11px] font-medium text-[#C66545] transition hover:bg-[#D97757]/20 dark:text-[#E89174]"
                >
                  <Flame className="h-3 w-3 shrink-0 animate-pulse" />
                  <span>
                    {tj.status === "paused" ? "Paused" : "Train"}{" "}
                    {Math.round(tj.progress * 100)}%
                  </span>
                </button>
              ))}
              {trainSessions.length > 0 && (
                <button
                  type="button"
                  onClick={() => selectTab("train")}
                  title="Active interactive training sessions"
                  className="inline-flex shrink-0 items-center gap-1 rounded-full border border-[#D97757]/35 bg-[#D97757]/10 px-2 py-0.5 font-mono text-[10px] font-medium text-[#C66545] hover:bg-[#D97757]/20 dark:text-[#E89174]"
                >
                  <Flame className="h-3 w-3" />
                  {trainSessions.length} lab
                </button>
              )}
              {mountedAdapter && (
                <button
                  type="button"
                  onClick={() =>
                    openChatWithModel(mountedAdapter.modelId ?? `lora:${mountedAdapter.name}`)
                  }
                  title={`Hot-mounted LoRA adapter (${mountedAdapter.adapterDir}) · Click to chat`}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-emerald-500/45 bg-emerald-500/12 px-2.5 py-0.5 font-mono text-[11px] font-medium text-emerald-700 transition hover:bg-emerald-500/20 dark:text-emerald-300"
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                  {mountedAdapter.modelId ?? `lora:${mountedAdapter.name}`}
                </button>
              )}
              {headerModels.length === 0 &&
              activeTrainJobs.length === 0 &&
              trainSessions.length === 0 &&
              !mountedAdapter ? (
                <span className="text-[11px] text-[#8C8A82] dark:text-[#787670]">
                  On-demand · 0 resident
                </span>
              ) : (
                headerModels.map((m) => {
                  const id = m.descriptor.id;
                  const isLoading = m.state === "loading";
                  const isUnloading = m.state === "unloading";
                  const isJustReady = Boolean(justReadyIds[id]) && m.state === "ready";
                  const isFirstLoad = (m.loadCount ?? 0) === 0;
                  const startedAt =
                    m.loadingStartedAtUnixMs ?? loadStartRef.current[id]?.startedAtMs ?? nowMs;
                  const elapsedSecs = Math.max(0, Math.floor((nowMs - startedAt) / 1000));

                  if (isLoading) {
                    return (
                      <span
                        key={id}
                        title={
                          isFirstLoad
                            ? `首次启动 ${id}：正在加载权重与初始化 GPU 管线…`
                            : `正在加载 ${id}…`
                        }
                        className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-amber-500/45 bg-amber-500/12 px-2.5 py-0.5 text-[11px] font-medium text-amber-800 transition-all duration-500 dark:border-amber-400/40 dark:bg-amber-500/15 dark:text-amber-200"
                      >
                        <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[#D97757] dark:text-amber-300" />
                        <span>{id}</span>
                        <span className="rounded-full bg-amber-500/15 px-1.5 py-0.2 font-mono text-[10px] text-amber-900 dark:bg-amber-400/15 dark:text-amber-100">
                          {isFirstLoad ? "首次启动" : "加载中"} {elapsedSecs}s
                        </span>
                      </span>
                    );
                  }

                  if (isUnloading) {
                    return (
                      <span
                        key={id}
                        className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-[#D4D0C4] bg-[#F2EFE7] px-2.5 py-0.5 text-[11px] font-medium text-[#6B6A64] transition-all duration-300 dark:border-[#343430] dark:bg-[#222220] dark:text-[#9E9C94]"
                      >
                        <Loader2 className="h-3 w-3 shrink-0 animate-spin" />
                        <span>{id}</span>
                        <span className="text-[10px] opacity-80">卸载中</span>
                      </span>
                    );
                  }

                  return (
                    <span
                      key={id}
                      className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-all duration-500 ${
                        isJustReady
                          ? "animate-model-ready border-emerald-500/70 bg-emerald-500/20 text-emerald-800 dark:border-emerald-400/70 dark:bg-emerald-500/25 dark:text-emerald-200"
                          : "border-emerald-600/30 bg-emerald-500/10 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300"
                      }`}
                    >
                      {isJustReady ? (
                        <CheckCircle2 className="h-3 w-3 shrink-0 text-emerald-600 dark:text-emerald-300" />
                      ) : (
                        <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500" />
                      )}
                      <span>{id}</span>
                      {m.pinned && (
                        <span className="text-[9px] uppercase opacity-75">pin</span>
                      )}
                      <button
                        type="button"
                        title={`Unload ${id}`}
                        onClick={() => {
                          void unloadRuntimeModel(id, false).then(refresh);
                        }}
                        className="rounded-full p-0.5 transition hover:bg-emerald-600/20"
                      >
                        <Power className="h-3 w-3" />
                      </button>
                    </span>
                  );
                })
              )}
            </div>

            {/* Multi-User Profile Switcher */}
            <div ref={userMenuRef} className="relative">
              <button
                type="button"
                onClick={() => {
                  setUserMenuOpen((v) => !v);
                  void refreshUsers();
                }}
                className="inline-flex items-center gap-2 rounded-full border border-[#E5E2D9] bg-white px-2.5 py-1 text-xs font-medium text-[#141413] shadow-2xs transition hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#F4F3EE] dark:hover:border-[#D97757]/50"
                title="Switch or manage Studio users (supports concurrent multi-user Chat)"
              >
                <span
                  className="flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-bold text-white"
                  style={{ backgroundColor: activeUser?.avatarColor ?? "#d97757" }}
                >
                  {(activeUser?.name ?? "D").slice(0, 1).toUpperCase()}
                </span>
                <span className="max-w-[110px] truncate">{activeUser?.name ?? "Default"}</span>
                <ChevronDown className="h-3 w-3 opacity-60" />
              </button>

              {userMenuOpen && (
                <div className="absolute right-0 z-50 mt-1.5 w-72 rounded-2xl border border-[#E5E2D9] bg-white p-3 shadow-xl dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <div className="mb-2 flex items-center justify-between">
                    <div>
                      <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        Studio Users
                      </div>
                      <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                        Isolated chats &amp; settings per user (multi-tab ready)
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setUserMenuOpen(false)}
                      className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  {userError && (
                    <div className="mb-2 rounded-lg border border-red-500/30 bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-600 dark:text-red-300">
                      {userError}
                    </div>
                  )}

                  <div className="max-h-56 space-y-1 overflow-y-auto py-1">
                    {users.map((u) => {
                      const isCurrent = u.id === activeUser?.id;
                      const isEditing = editingUserId === u.id;
                      return (
                        <div
                          key={u.id}
                          className={`group flex items-center gap-2 rounded-xl px-2 py-1.5 text-xs transition ${
                            isCurrent
                              ? "bg-[#D97757]/12 text-[#141413] dark:bg-[#D97757]/20 dark:text-[#F4F3EE]"
                              : "hover:bg-[#F5F3EC] dark:hover:bg-[#262624]"
                          }`}
                        >
                          <span
                            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-bold text-white"
                            style={{ backgroundColor: u.avatarColor }}
                          >
                            {u.name.slice(0, 1).toUpperCase()}
                          </span>

                          {isEditing ? (
                            <div className="flex flex-1 items-center gap-1">
                              <input
                                value={editingUserName}
                                onChange={(e) => setEditingUserName(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === "Enter") void handleRenameUser(u.id);
                                  if (e.key === "Escape") setEditingUserId(null);
                                }}
                                autoFocus
                                className="min-w-0 flex-1 rounded-md border border-[#D97757] bg-white px-1.5 py-0.5 text-xs outline-none dark:bg-[#141413]"
                              />
                              <button
                                type="button"
                                onClick={() => void handleRenameUser(u.id)}
                                className="rounded p-1 text-emerald-600 hover:bg-emerald-500/10"
                              >
                                <Check className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => switchUser(u.id)}
                              className="flex min-w-0 flex-1 flex-col text-left"
                            >
                              <span className="truncate font-medium">{u.name}</span>
                              <span className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                                {u.conversationCount} chats · {u.id}
                              </span>
                            </button>
                          )}

                          {!isEditing && (
                            <div className="flex items-center gap-0.5 opacity-0 transition group-hover:opacity-100">
                              <button
                                type="button"
                                title="Rename user"
                                onClick={() => {
                                  setEditingUserId(u.id);
                                  setEditingUserName(u.name);
                                }}
                                className="rounded p-1 text-[#6B6A64] hover:bg-black/10 dark:hover:bg-white/10"
                              >
                                <Pencil className="h-3 w-3" />
                              </button>
                              {u.id !== "default" && (
                                <button
                                  type="button"
                                  title="Delete user and their chats"
                                  onClick={() => void handleDeleteUser(u.id)}
                                  className="rounded p-1 text-red-500 hover:bg-red-500/15"
                                >
                                  <Trash2 className="h-3 w-3" />
                                </button>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  <form
                    onSubmit={(e) => void handleCreateUser(e)}
                    className="mt-2.5 border-t border-[#E5E2D9] pt-2.5 dark:border-[#2E2E2B]"
                  >
                    <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                      <UserPlus className="h-3 w-3" />
                      Add New User
                    </div>
                    <div className="flex items-center gap-1.5">
                      <input
                        value={newUserName}
                        onChange={(e) => setNewUserName(e.target.value)}
                        placeholder="e.g. Alice, Team..."
                        className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                      />
                      <button
                        type="submit"
                        disabled={!newUserName.trim()}
                        className="inline-flex h-7 items-center gap-1 rounded-lg bg-[#D97757] px-2.5 text-xs font-medium text-white transition hover:bg-[#C66545] disabled:opacity-40"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        Add
                      </button>
                    </div>
                    <div className="mt-2 flex items-center gap-1.5">
                      {USER_COLORS.map((c) => (
                        <button
                          key={c}
                          type="button"
                          onClick={() => setNewUserColor(c)}
                          className={`h-4 w-4 rounded-full transition ${
                            newUserColor === c ? "ring-2 ring-offset-1 ring-[#141413] dark:ring-white dark:ring-offset-[#1C1C1A]" : "opacity-75 hover:opacity-100"
                          }`}
                          style={{ backgroundColor: c }}
                          aria-label={`Select color ${c}`}
                        />
                      ))}
                    </div>
                  </form>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Keep-Alive Viewport: Switching tabs preserves active Chat streams & all workbench state */}
        <main className="relative min-h-0 min-w-0 flex-1 overflow-hidden">
          {/* Top floating model-startup notifications */}
          {loadNotices.length > 0 && (
            <div
              aria-live="polite"
              className="pointer-events-none absolute inset-x-0 top-3 z-40 flex flex-col items-center gap-2 px-4"
            >
              {loadNotices.map((notice) => {
                const elapsedMs =
                  notice.phase === "loading"
                    ? Math.max(0, nowMs - notice.startedAtMs)
                    : (notice.elapsedMs ?? Math.max(0, nowMs - notice.startedAtMs));
                const elapsedLabel = formatDurationCompact(elapsedMs);

                const cardClasses =
                  notice.phase === "loading"
                    ? "border-amber-500/40 bg-[#FFFDF8]/95 text-[#141413] dark:border-amber-400/35 dark:bg-[#1E1C17]/95 dark:text-[#F4F3EE]"
                    : notice.phase === "ready"
                      ? "animate-model-ready border-emerald-500/50 bg-[#F3FCF7]/95 text-emerald-950 dark:border-emerald-400/45 dark:bg-[#10241B]/95 dark:text-emerald-100"
                      : "border-red-500/45 bg-[#FFF6F6]/95 text-red-950 dark:border-red-400/40 dark:bg-[#261414]/95 dark:text-red-100";

                return (
                  <div
                    key={notice.modelId}
                    className={`animate-toast-in pointer-events-auto relative w-full max-w-xl overflow-hidden rounded-2xl border shadow-lg backdrop-blur-md transition-all duration-500 ${cardClasses}`}
                  >
                    <div className="flex items-start gap-3 px-4 py-2.5">
                      <div className="mt-0.5 shrink-0">
                        {notice.phase === "loading" ? (
                          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-amber-500/15 text-[#D97757] dark:bg-amber-400/15 dark:text-amber-300">
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          </span>
                        ) : notice.phase === "ready" ? (
                          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-emerald-500/20 text-emerald-600 dark:text-emerald-300">
                            <CheckCircle2 className="h-4 w-4" />
                          </span>
                        ) : (
                          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-red-500/15 text-red-600 dark:text-red-300">
                            <AlertCircle className="h-4 w-4" />
                          </span>
                        )}
                      </div>

                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
                          {notice.phase === "loading" ? (
                            <>
                              <span>
                                {notice.firstLoad
                                  ? `正在首次启动模型 ${notice.modelId}`
                                  : `正在加载模型 ${notice.modelId}`}
                              </span>
                              <span className="rounded-full bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] font-medium text-amber-800 dark:bg-amber-400/15 dark:text-amber-200">
                                已耗时 {Math.floor(elapsedMs / 1000)}s
                              </span>
                            </>
                          ) : notice.phase === "ready" ? (
                            <>
                              <span>模型 {notice.modelId} 已启动就绪</span>
                              <span className="rounded-full bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-700 dark:text-emerald-200">
                                耗时 {elapsedLabel}
                              </span>
                            </>
                          ) : (
                            <span>模型 {notice.modelId} 启动失败</span>
                          )}
                        </div>
                        <p className="mt-0.5 text-[11px] leading-relaxed opacity-80">
                          {notice.phase === "loading"
                            ? notice.firstLoad
                              ? "这是首次启动该模型，需要加载权重并初始化 GPU 管线，会额外花一些时间，请稍候…"
                              : "正在将模型权重载入显存，完成后会自动开始推理…"
                            : notice.phase === "ready"
                              ? "模型已完成加载并常驻显存，后续请求将直接响应。"
                              : (notice.error ?? "模型加载过程发生错误，请检查模型权重或日志。")}
                        </p>
                      </div>

                      <button
                        type="button"
                        onClick={() => dismissNotice(notice.modelId)}
                        title="关闭提示"
                        className="rounded-lg p-1 opacity-60 transition hover:bg-black/8 hover:opacity-100 dark:hover:bg-white/10"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {notice.phase === "loading" && (
                      <div className="shimmer-bar h-0.5 w-full" />
                    )}
                    {notice.phase === "ready" && (
                      <div className="h-0.5 w-full bg-emerald-500/70 transition-all duration-500" />
                    )}
                  </div>
                );
              })}
            </div>
          )}
          {mountedTabs.chat && (
            <div className={tab === "chat" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <ChatPage
                key={activeUser?.id ?? "default"}
                userId={activeUser?.id ?? "default"}
                userName={activeUser?.name ?? "Default"}
                userAvatarColor={activeUser?.avatarColor ?? "#d97757"}
                runtimeStatus={status}
                onUsersChanged={() => void refreshUsers()}
                preferredModelId={preferredChatModel}
                modelsRefreshNonce={chatModelsRefreshNonce}
                onPreferredModelConsumed={() => setPreferredChatModel(null)}
                onPromoteToTrain={openTrainWithDataset}
                mountedAdapter={mountedAdapter}
                onOpenTrain={() => selectTab("train")}
              />
            </div>
          )}
          {mountedTabs.realtime && (
            <div className={tab === "realtime" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <RealtimePage models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.decide && (
            <div className={tab === "decide" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <DecidePage
                models={models}
                onModelActivity={() => void refresh()}
                onPromoteToTrain={openTrainWithDataset}
              />
            </div>
          )}
          {mountedTabs.tts && (
            <div className={tab === "tts" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <SpeechPage models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.asr && (
            <div className={tab === "asr" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <TranscribePage
                onModelActivity={() => void refresh()}
                onPromoteToTrain={openTrainWithDataset}
              />
            </div>
          )}
          {mountedTabs.music && (
            <div className={tab === "music" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <MusicPage models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.image && (
            <div className={tab === "image" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <ImagePage models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.video && (
            <div className={tab === "video" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <VideoPage status={status} models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.embed && (
            <div className={tab === "embed" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <EmbedRerankPage models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.svg && (
            <div className={tab === "svg" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <SvgPage status={status} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.train && (
            <div className={tab === "train" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <TrainPage
                onModelActivity={() => {
                  setChatModelsRefreshNonce((n) => n + 1);
                  void refresh();
                }}
                onOpenChat={openChatWithModel}
                promotedDataset={promotedTrainDataset}
              />
            </div>
          )}
          {mountedTabs.runtime && (
            <div className={tab === "runtime" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <RuntimePage
                status={status}
                models={models}
                jobs={jobs}
                trainJobs={trainJobs}
                trainSessions={trainSessions}
                mountedAdapter={mountedAdapter}
                onOpenTrain={() => selectTab("train")}
                onOpenChat={openChatWithModel}
                onRefresh={() => {
                  setChatModelsRefreshNonce((n) => n + 1);
                  void refresh();
                }}
              />
            </div>
          )}
          {extensionPanels.map((panel) => {
            const panelTabId: StudioTab = `panel:${panel.id}`;
            if (!mountedTabs[panelTabId]) return null;
            return (
              <div
                key={panel.id}
                className={tab === panelTabId ? "h-full w-full min-h-0 min-w-0" : "hidden"}
              >
                <iframe
                  src={panel.routePath}
                  title={panel.label}
                  sandbox="allow-scripts allow-same-origin allow-forms"
                  className="h-full w-full border-0 bg-transparent"
                />
              </div>
            );
          })}
        </main>
      </div>
    </div>
  );
}
