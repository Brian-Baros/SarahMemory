import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  Message,
  ChatThread,
  Contact,
  Reminder,
  MediaState,
  Settings,
  VoiceOption,
  ThemeOption,
} from "@/types/sarah";
import type { BootstrapResponse, AvatarSpeechCue } from "@/lib/api";
import { speakWithSarahBrowserVoice } from "@/lib/api";

// Avatar pose types
export type AvatarPose = "stand" | "sit" | "wave" | "walk" | "turn_left" | "turn_right" | "idle";

// Right panel page types
export type RightPanelPage = "contacts" | "keypad" | "tools" | "settings";


// ------------------------------------------------------------
// UI Control Bus + Automation (Chat-driven orchestration)
// ------------------------------------------------------------
export type UiAction = { type: string; payload?: any };

export type AutomationAuditEntry = {
  id: string;
  ts: number;
  source: string;
  actionType: string;
  payload?: any;
  status: "applied" | "skipped" | "error";
  error?: string;
};

function nowTs() {
  return Date.now();
}

function safeString(x: any) {
  try {
    return String(x);
  } catch {
    return "";
  }
}

function coerceBool(v: any, fallback = false): boolean {
  if (typeof v === "boolean") return v;
  if (typeof v === "string") return ["1", "true", "yes", "on"].includes(v.toLowerCase());
  if (typeof v === "number") return v !== 0;
  return fallback;
}

function normalizeUiActions(input: any): UiAction[] {
  if (!input) return [];
  const batch = Array.isArray(input) ? input : [input];
  return batch.filter(a => a && typeof a === "object" && typeof a.type === "string" && a.type.trim()) as UiAction[];
}

const RECENT_UI_ACTION_BATCHES = new Map<string, number>();
const UI_ACTION_DEDUP_WINDOW_MS = 750;
const UI_ACTION_CAPACITY = 300;
let uiActionTail: Promise<void> = Promise.resolve();

function stableUiActionSignature(actions: UiAction[], source: string): string {
  const normalized = actions.map((action) => ({
    type: safeString(action?.type || "").trim().toLowerCase(),
    payload: action?.payload ?? null,
  }));
  try {
    return `${safeString(source)}:${JSON.stringify(normalized)}`;
  } catch {
    return `${safeString(source)}:${normalized.map((a) => a.type).join("|")}`;
  }
}

function shouldSkipRecentUiActionBatch(actions: UiAction[], source: string): boolean {
  const now = Date.now();
  for (const [key, ts] of Array.from(RECENT_UI_ACTION_BATCHES.entries())) {
    if (now - ts > UI_ACTION_DEDUP_WINDOW_MS) RECENT_UI_ACTION_BATCHES.delete(key);
  }
  const signature = stableUiActionSignature(actions, source);
  const previous = RECENT_UI_ACTION_BATCHES.get(signature);
  if (previous && now - previous <= UI_ACTION_DEDUP_WINDOW_MS) return true;
  if (RECENT_UI_ACTION_BATCHES.size >= UI_ACTION_CAPACITY) RECENT_UI_ACTION_BATCHES.delete(RECENT_UI_ACTION_BATCHES.keys().next().value!);
  RECENT_UI_ACTION_BATCHES.set(signature, now);
  return false;
}

const PANEL_PENDING_PREFIX = "sarahmemory:panel:pending:";

function canonicalActionType(type: any): string {
  return safeString(type || "").trim().toLowerCase().replace(/\./g, "_");
}

function queuePanelAction(panel: "research" | "history", action: UiAction): void {
  if (typeof window === "undefined") return;
  try {
    const key = `${PANEL_PENDING_PREFIX}${panel}`;
    const raw = window.sessionStorage.getItem(key);
    const existing = raw ? JSON.parse(raw) : [];
    const batch = Array.isArray(existing) ? existing : [];
    batch.push({ ...action, queuedAt: Date.now() });
    window.sessionStorage.setItem(key, JSON.stringify(batch.slice(-50)));
    window.dispatchEvent(new CustomEvent(`sarah:${panel}`, { detail: { actions: [action], source: "store" } }));
  } catch {
    // non-fatal UI bridge
  }
}

function normalizeChatThreadMessage(message: any, id: string): any {
  return {
    ...message,
    id,
    timestamp: message?.timestamp instanceof Date ? message.timestamp : new Date(),
  };
}

function deriveThreadTitle(firstText: string): string {
  const clean = safeString(firstText || "").replace(/\s+/g, " ").trim();
  if (!clean) return "Conversation";
  return clean.length > 54 ? `${clean.slice(0, 54).trim()}…` : clean;
}
// ------------------------------------------------------------
// Command Rail settings. The persisted field remains "taskbar" for V9 layout compatibility.
// ------------------------------------------------------------
type CommandRailDock = "bottom" | "top" | "left" | "right";

const DEFAULT_TASKBAR_ITEMS = [
  "chat",
  "history",
  "files",
  "research",
  "studio",
  "avatar",
  "sarahnet",
  "media",
  "dlengine",
  "device-manager",
  "addons",
  "settings",
];

const DEFAULT_TASKBAR = {
  dock: "bottom" as CommandRailDock,
  rows: 1,
  items: DEFAULT_TASKBAR_ITEMS,
};

const DEFAULT_AUDIO_SETTINGS = {
  worldMusicEnabled: true,
  worldAmbientEnabled: true,
  lightThemeMusicEnabled: true,
  worldEffectsEnabled: true,
  worldMusicStyle: "adaptive" as const,
  worldMusicPace: "auto" as const,
  lightWorldRunning: true,
  worldMusicVolume: 65,
  worldEffectsVolume: 45,
  masterVolume: 78,
  outputVolume: 82,
  inputVolume: 70,
  bassLevel: 0,
  trebleLevel: 0,
  balance: 0,
  spatialAudio: false,
  noiseSuppression: true,
};

function clampNumber(value: any, fallback: number, min: number, max: number): number {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, Math.round(parsed)));
}

function ensureCommandRailSettings(s: any): any {
  // s is Settings-like; preserve the existing persisted "taskbar" key.
  const next = { ...(s || {}) };

  if (!next.taskbar || typeof next.taskbar !== "object") {
    next.taskbar = { ...DEFAULT_TASKBAR };
  } else {
    // Merge missing pieces only
    next.taskbar = {
      ...DEFAULT_TASKBAR,
      ...next.taskbar,
    };
  }

  // Sanitize known fields (defensive)
  const dock = String(next.taskbar.dock || "bottom") as CommandRailDock;
  if (!["bottom", "top", "left", "right"].includes(dock)) {
    next.taskbar.dock = "bottom";
  }

  const rowsNum = Number(next.taskbar.rows);
  next.taskbar.rows = Number.isFinite(rowsNum) && rowsNum >= 1 ? Math.floor(rowsNum) : 1;

  if (!Array.isArray(next.taskbar.items)) {
    next.taskbar.items = [...DEFAULT_TASKBAR_ITEMS];
  } else {
    next.taskbar.items = next.taskbar.items.map((x: any) => String(x));
  }

  // Local-only appearance preferences; never alter the original wallpaper or authority.
  next.themeWallpaperOverride = next.themeWallpaperOverride === undefined ? !String(next.wallpaperUrl || "").trim() : next.themeWallpaperOverride === true;
  next.themeSceneAnimated = next.themeSceneAnimated !== false;
  next.themeSceneLiveActivity = next.themeSceneLiveActivity === true;
  next.themeSceneSound = next.themeSceneSound === true;
  next.themeSceneLearning = next.themeSceneLearning === true;
  next.themeSceneRememberLearning = next.themeSceneRememberLearning !== false;
  next.themeSceneVolume = clampNumber(next.themeSceneVolume, 35, 0, 100);
  next.themeSceneSeed = typeof next.themeSceneSeed === "number" && Number.isFinite(next.themeSceneSeed) ? next.themeSceneSeed >>> 0 : 314159;
  next.themeSceneIntensity = ["low", "medium", "high"].includes(next.themeSceneIntensity) ? next.themeSceneIntensity : "medium";
  next.themeSceneReduceMotion = next.themeSceneReduceMotion === true;
  next.themeScenePauseOnBattery = next.themeScenePauseOnBattery !== false;
  next.themeScenePauseCovered = next.themeScenePauseCovered !== false;
  next.avatarModelQuality = ["auto", "low", "high"].includes(next.avatarModelQuality) ? next.avatarModelQuality : "auto";
  next.avatarBackgroundMode = ["light", "matrix", "tron", "dark", "skynet", "hal2000", "vibrant", "wargames", "hacktheplanet", "none", "custom", "media"].includes(next.avatarBackgroundMode) ? next.avatarBackgroundMode : "light";
  next.backgroundBrightness = clampNumber(next.backgroundBrightness, 82, 20, 125);
  next.backgroundOverlay = clampNumber(next.backgroundOverlay, 42, 0, 85);
  next.backgroundBlur = clampNumber(next.backgroundBlur, 0, 0, 18);
  next.panelOpacity = clampNumber(next.panelOpacity, 82, 45, 100);
  next.worldMusicEnabled = next.worldMusicEnabled !== false;
  next.worldAmbientEnabled = next.worldAmbientEnabled !== false;
  next.lightThemeMusicEnabled = next.lightThemeMusicEnabled !== false;
  next.worldEffectsEnabled = next.worldEffectsEnabled !== false;
  next.lightWorldRunning = next.lightWorldRunning !== false;
  next.worldMusicStyle = ["adaptive","ambient","energetic","cinematic","electronic","retro","gothic","industrial","percussive","orchestral","hybrid","random"].includes(next.worldMusicStyle)?next.worldMusicStyle:"adaptive";
  next.worldMusicPace = ["auto","slow","medium","fast"].includes(next.worldMusicPace)?next.worldMusicPace:"auto";
  next.worldMusicVolume = clampNumber(next.worldMusicVolume, DEFAULT_AUDIO_SETTINGS.worldMusicVolume, 0, 100);
  next.worldEffectsVolume = clampNumber(next.worldEffectsVolume, DEFAULT_AUDIO_SETTINGS.worldEffectsVolume, 0, 100);
  next.masterVolume = clampNumber(next.masterVolume, DEFAULT_AUDIO_SETTINGS.masterVolume, 0, 100);
  next.outputVolume = clampNumber(next.outputVolume, DEFAULT_AUDIO_SETTINGS.outputVolume, 0, 100);
  next.inputVolume = clampNumber(next.inputVolume, DEFAULT_AUDIO_SETTINGS.inputVolume, 0, 100);
  next.bassLevel = clampNumber(next.bassLevel, DEFAULT_AUDIO_SETTINGS.bassLevel, -12, 12);
  next.trebleLevel = clampNumber(next.trebleLevel, DEFAULT_AUDIO_SETTINGS.trebleLevel, -12, 12);
  next.balance = clampNumber(next.balance, DEFAULT_AUDIO_SETTINGS.balance, -50, 50);
  next.spatialAudio = coerceBool(next.spatialAudio, DEFAULT_AUDIO_SETTINGS.spatialAudio);
  next.noiseSuppression = coerceBool(next.noiseSuppression, DEFAULT_AUDIO_SETTINGS.noiseSuppression);
  next.mode = safeString(next.mode || "any").trim().toLowerCase();
  if (!["any", "auto", "local", "web", "api"].includes(next.mode)) next.mode = "any";
  if (next.mode === "auto") next.mode = "any";
  next.localOnlyMode = coerceBool(next.localOnlyMode, false);
  if (next.mode === "local") next.localOnlyMode = true;
  if (next.localOnlyMode && next.mode !== "local") next.mode = "local";

  if (!Array.isArray(next.desktopShortcuts)) {
    next.desktopShortcuts = [];
  } else {
    next.desktopShortcuts = next.desktopShortcuts
      .filter((item: any) => item && typeof item === "object")
      .map((item: any) => ({
        id: safeString(item.id || `shortcut_${Math.random().toString(36).slice(2, 9)}`),
        label: safeString(item.label || "Shortcut").slice(0, 48),
        kind: safeString(item.kind || "custom") || "custom",
        windowId: item.windowId ? safeString(item.windowId) : undefined,
        url: item.url ? safeString(item.url) : undefined,
        icon: item.icon ? safeString(item.icon) : undefined,
      }))
      .filter((item: any) => item.id && item.label);
  }

  if (!next.desktopShortcutPositions || typeof next.desktopShortcutPositions !== "object" || Array.isArray(next.desktopShortcutPositions)) {
    next.desktopShortcutPositions = {};
  } else {
    const positions: Record<string, { x: number; y: number }> = {};
    for (const [id, pos] of Object.entries(next.desktopShortcutPositions as Record<string, any>)) {
      if (!pos || typeof pos !== "object") continue;
      positions[String(id)] = {
        x: clampNumber((pos as any).x, 16, 0, 5000),
        y: clampNumber((pos as any).y, 16, 0, 5000),
      };
    }
    next.desktopShortcutPositions = positions;
  }

  return next;
}

function normalizeSettingsUpdate(current: Settings, updates: Partial<Settings>): Settings {
  const patch: Partial<Settings> = { ...(updates || {}) };
  const hasMode = Object.prototype.hasOwnProperty.call(patch, "mode");
  const hasLocalOnly = Object.prototype.hasOwnProperty.call(patch, "localOnlyMode");

  if (hasMode) {
    const mode = safeString(patch.mode || "any").trim().toLowerCase();
    patch.mode = mode || "any";
    if (!hasLocalOnly) {
      patch.localOnlyMode = mode === "local";
    }
  } else if (hasLocalOnly) {
    const locked = coerceBool(patch.localOnlyMode, false);
    patch.localOnlyMode = locked;
    if (locked) {
      patch.mode = "local";
    } else if (safeString(current?.mode || "any").trim().toLowerCase() === "local") {
      patch.mode = "any";
    }
  }

  return ensureCommandRailSettings({ ...current, ...patch }) as Settings;
}

interface SarahState {
  // Messages
  messages: Message[];
  isTyping: boolean;
  mediaRelatedTopic: string | null;
  mediaCommandAccepted: {receipt:string;at:number}|null;
  mediaCommand: {command:"play"|"pause"|"stop"|"search"|"choose";topic:string;receipt:string;createdAt:number} | null;
  mediaMusicPlaying: boolean;
  addMessage: (message: Omit<Message, "id" | "timestamp">, targetThreadId?: string | null) => string;
  clearMessages: () => void;
  setTyping: (typing: boolean) => void;

  // Chat threads
  threads: ChatThread[];
  activeThreadId: string | null;
  setActiveThread: (id: string | null) => void;
  loadThreadMessages: (id: string, incoming: Omit<Message, "id" | "timestamp">[]) => boolean;
  setThreads: (threads: ChatThread[]) => void;

  // Contacts
  contacts: Contact[];
  addContact: (contact: Omit<Contact, "id">) => string;
  updateContact: (id: string, updates: Partial<Contact>) => void;
  deleteContact: (id: string) => void;
  setContacts: (contacts: Contact[]) => void;

  // Reminders
  reminders: Reminder[];
  addReminder: (reminder: Omit<Reminder, "id">) => string;
  updateReminder: (id: string, updates: Partial<Reminder>) => void;
  deleteReminder: (id: string) => void;
  toggleReminderComplete: (id: string) => void;
  setReminders: (reminders: Reminder[]) => void;

  // Media state
  mediaState: MediaState;
  toggleWebcam: () => void;
  toggleMicrophone: () => void;
  toggleVoice: () => void;
  setScreenMode: (mode: MediaState["screenMode"]) => void;

  // Settings
  settings: Settings;
  updateSettings: (updates: Partial<Settings>) => void;

  // Available options
  voices: VoiceOption[];
  themes: ThemeOption[];
  setVoices: (voices: VoiceOption[]) => void;
  setThemes: (themes: ThemeOption[]) => void;

  // Bootstrap data from backend
  bootstrapData: BootstrapResponse | null;
  setBootstrapData: (data: BootstrapResponse) => void;

  // UI State
  leftSidebarCollapsed: boolean;
  rightSidebarCollapsed: boolean;
  leftDrawerOpen: boolean;
  rightDrawerOpen: boolean;
  settingsOpen: boolean;
  rightPanelPage: RightPanelPage;

  hasPlayedWelcome: boolean;
  backendReady: boolean;

  toggleLeftSidebar: () => void;
  toggleRightSidebar: () => void;
  setLeftDrawerOpen: (open: boolean) => void;
  setRightDrawerOpen: (open: boolean) => void;
  setSettingsOpen: (open: boolean) => void;
  setRightPanelPage: (page: RightPanelPage) => void;
  setHasPlayedWelcome: (played: boolean) => void;
  setBackendReady: (ready: boolean) => void;

  // Welcome / Intro
  playWelcomeIfNeeded: () => Promise<void>;

  
  // Automation + UI bus
  uiAutomationEnabled: boolean;
  setUiAutomationEnabled: (enabled: boolean) => void;

  // Action queue (supports multi-step autonomous flows)
  actionQueue: UiAction[];
  processingActions: boolean;
  enqueueUiActions: (actions: UiAction[] | UiAction, source?: string) => void;
  dispatchUiActions: (actions: UiAction[] | UiAction, source?: string) => Promise<void>;

  // Audit log (bounded)
  automationAudit: AutomationAuditEntry[];
  clearAutomationAudit: () => void;
  lastActionQueueDrainTs: number | null;
// Avatar animation state
  avatarSpeaking: boolean;
  speechCues: AvatarSpeechCue[];
  speechStartTime: number | null;
  avatarPose: AvatarPose;
  setAvatarSpeaking: (speaking: boolean) => void;
  setSpeechCues: (cues: AvatarSpeechCue[]) => void;
  setSpeechStartTime: (time: number | null) => void;
  setAvatarPose: (pose: AvatarPose) => void;
  triggerWave: () => void;
}

const generateId = () => Math.random().toString(36).slice(2, 11);

// A solid greeting pool (randomized, cycles through all before repeating)
const GREETINGS: string[] = [
  "I'm Sarah, your AI companion. I'm online and ready.",
  "I'm Sarah, here and fully operational.",
  "I'm Sarah. Everything is running and I'm ready when you are.",
  "I'm Sarah, your assistant, standing by.",
  "I'm Sarah, online and listening.",
  "I'm Sarah. You can start whenever you're ready.",
  "I'm Sarah, and I'm here to help.",
  "I'm Sarah, active and prepared.",
  "I'm Sarah. All systems are ready.",
  "I'm Sarah, your AI interface, now available.",
  "I'm Sarah, connected and responsive.",
  "I'm Sarah, ready for whatever you need.",
  "I'm Sarah, and I'm fully awake.",
  "I'm Sarah, your digital assistant, online now.",
  "I'm Sarah, operational and standing by.",
  "I'm Sarah. Feel free to begin.",
  "I'm Sarah, active and ready to respond.",
  "I'm Sarah, connected and waiting for input.",
  "I'm Sarah, initialized and ready.",
  "I'm Sarah. You have my attention.",
  "I'm Sarah, your AI system, now online.",
  "I'm Sarah, prepared and listening.",
  "I'm Sarah. Let me know how you'd like to proceed.",
  "I'm Sarah, here and responsive.",
  "I'm Sarah, your assistant, ready at any time.",
  "I'm Sarah. Everything is set.",
  "I'm Sarah, active and available.",
  "I'm Sarah, standing by for input.",
  "I'm Sarah, and I'm ready to engage.",
  "I'm Sarah, your AI companion, now active.",
  "I'm Sarah. Go ahead whenever you're ready.",
  "I'm Sarah, listening and ready.",
  "I'm Sarah, fully operational and here.",
  "I'm Sarah, your assistant, ready to begin.",
  "I'm Sarah. I'm here when you need me.",
  "I'm Sarah, online and attentive.",
  "I'm Sarah, available and responsive.",
  "I'm Sarah. Feel free to start.",
  "I'm Sarah, your AI system, ready.",
  "I'm Sarah, active and waiting.",
  "I'm Sarah, here and prepared.",
  "I'm Sarah. I'm ready to assist.",
  "I'm Sarah, connected and alert.",
  "I'm Sarah, your assistant, online.",
  "I'm Sarah. Let me know what you'd like to do.",
  "I'm Sarah, awake and ready.",
  "I'm Sarah, ready whenever you are.",
  "I'm Sarah, fully online.",
  "I'm Sarah. I'm here and listening.",
];

const GREETING_HISTORY_KEY = "sarah_greeting_history";

// Per-page-load guard (refresh resets this)
let welcomeFiredThisLoad = false;

function pickGreeting(): string {
  try {
    const historyRaw = localStorage.getItem(GREETING_HISTORY_KEY);
    let shownIndices: number[] = historyRaw ? JSON.parse(historyRaw) : [];

    if (!Array.isArray(shownIndices)) shownIndices = [];
    if (shownIndices.length >= GREETINGS.length) shownIndices = [];

    const availableIndices = GREETINGS
      .map((_, idx) => idx)
      .filter((idx) => !shownIndices.includes(idx));
    const chosenIdx = availableIndices[Math.floor(Math.random() * availableIndices.length)];

    shownIndices.push(chosenIdx);
    localStorage.setItem(GREETING_HISTORY_KEY, JSON.stringify(shownIndices));

    return GREETINGS[chosenIdx];
  } catch {
    return GREETINGS[Math.floor(Math.random() * GREETINGS.length)];
  }
}

function buildDataAudioUrl(base64: string): string {
  // Most backends return mp3; if yours returns wav/ogg, browser may still play it anyway.
  return `data:audio/mpeg;base64,${base64}`;
}

function estimateSpeechDurationMs(text: string): number {
  const words = String(text || "").split(/\s+/).filter(Boolean).length;
  return Math.max(1600, Math.min(180000, Math.round((words / 1.45) * 1000) + 1800));
}

async function playBrowserSpeechFallback(text: string, onDone: () => void, selectedVoice?: string): Promise<boolean> {
  return speakWithSarahBrowserVoice(text, selectedVoice || "sarahvoice", onDone);
}


async function playVoiceResponseAudio(res: any, text: string, onDone: () => void, selectedVoice?: string): Promise<"audio" | "server" | "browser" | "none"> {
  const audioUrl: string | undefined = res?.audio_url || res?.audioUrl;
  const audioBase64: string | undefined = res?.audio_base64 || res?.audioBase64;

  const src = audioUrl ? audioUrl : audioBase64 ? buildDataAudioUrl(audioBase64) : null;
  if (src) {
    const audio = new Audio();
    audio.src = src;
    audio.preload = "auto";
    audio.crossOrigin = "anonymous";
    audio.onended = onDone;
    audio.onerror = onDone;
    try {
      await audio.play();
      return "audio";
    } catch {
      // Autoplay restrictions (mobile) are common; fall through to browser TTS if needed.
    }
  }

  if (res?.browser_fallback_required || res?.fallback || !res?.success) {
    if (await playBrowserSpeechFallback(text, onDone, selectedVoice)) return "browser";
  }

  if (res?.server_tts_started) {
    return "server";
  }

  return "none";
}

// Volatile presentation telemetry: intentionally outside the persisted store.
export type MediaMusicRhythm = { bpm: number; energy: number; beatAt: number };
let mediaMusicRhythm: MediaMusicRhythm | null = null;
const mediaTempoListeners = new Set<() => void>();
export const getMediaMusicRhythm = () => mediaMusicRhythm;
export const getMediaMusicTempo = () => mediaMusicRhythm?.bpm || 0;
export const subscribeMediaMusicTempo = (listener: () => void) => {
  mediaTempoListeners.add(listener);
  return () => { mediaTempoListeners.delete(listener); };
};
export function setMediaMusicRhythm(next: MediaMusicRhythm | null) {
  const prior = getMediaMusicTempo(); mediaMusicRhythm = next;
  if (prior !== getMediaMusicTempo()) mediaTempoListeners.forEach(listener => listener());
}

export const useSarahStore = create<SarahState>()(
  persist(
    (set, get) => ({
      // Messages (START EMPTY)
      messages: [],
      isTyping: false,
      mediaRelatedTopic: null,
      mediaCommand: null,
      mediaCommandAccepted:null,
      mediaMusicPlaying: false,

      addMessage: (message, targetThreadId) => {
        const id = generateId();
        const normalizedMessage = normalizeChatThreadMessage(message, id);

        set((state) => {
          const activeId = targetThreadId || state.activeThreadId || `thread_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
          const backgroundReply = Boolean(targetThreadId && targetThreadId !== state.activeThreadId);
          const existingThread = (state.threads || []).find((t: any) => String(t?.id) === activeId) as any;
          if (backgroundReply && !existingThread) return state; // do not recreate a deleted conversation
          const existingMessages = Array.isArray(existingThread?.messages) ? existingThread.messages : [];
          const nextThreadMessages = [...existingMessages, normalizedMessage];
          const firstUser = nextThreadMessages.find((m: any) => String(m?.role || "") === "user");
          const title = existingThread?.title || deriveThreadTitle(firstUser?.content || normalizedMessage.content || "Conversation");

          const updatedThread: any = {
            ...(existingThread || {}),
            id: activeId,
            title,
            preview: safeString(normalizedMessage.content || ""),
            timestamp: normalizedMessage.timestamp,
            messageCount: nextThreadMessages.length,
            messages: nextThreadMessages,
          };

          const otherThreads = (state.threads || []).filter((t: any) => String(t?.id) !== activeId);

          return {
            activeThreadId: backgroundReply ? state.activeThreadId : activeId,
            messages: backgroundReply ? state.messages : [...state.messages, normalizedMessage],
            threads: [updatedThread, ...otherThreads],
          };
        });

        return id;
      },

      clearMessages: () => set({ messages: [] }),
      setTyping: (typing) => set({ isTyping: typing }),

      // Chat threads
      threads: [],
      activeThreadId: null,
      setActiveThread: (id) => set((state) => {
        if (state.activeThreadId === id) return state;
        const thread = state.threads.find(t => t.id === id) as (ChatThread & { messages?: Message[] }) | undefined;
        return { activeThreadId: id, messages: Array.isArray(thread?.messages) ? [...thread.messages] : [] };
      }),
      loadThreadMessages: (id, incoming) => {
        let applied = false;
        set((state) => {
          if (state.activeThreadId !== id || !incoming.length) return state;
          const existing = state.threads.find(t => t.id === id) as (ChatThread & { messages?: Message[] }) | undefined;
          // A remote response must not overwrite a newer local turn or strip
          // lane/anchor metadata from an already-loaded local transcript.
          if (state.messages.length || existing?.messages?.length) return state;
          const loaded = incoming.map(m => normalizeChatThreadMessage(m, generateId()));
          const thread = { ...existing, id, title: existing?.title || deriveThreadTitle(loaded.find(m => m.role === "user")?.content || "Conversation"), preview: loaded[loaded.length - 1].content, timestamp: loaded[loaded.length - 1].timestamp, messageCount: loaded.length, messages: loaded };
          applied = true;
          return { messages: loaded, threads: [thread, ...state.threads.filter(t => t.id !== id)] };
        });
        return applied;
      },
      setThreads: (threads) => set({ threads }),

      // Contacts
      contacts: [],
      addContact: (contact) => {
        const id = generateId();
        set((state) => ({ contacts: [...state.contacts, { ...contact, id }] }));
        return id;
      },
      updateContact: (id, updates) =>
        set((state) => ({
          contacts: state.contacts.map((c) =>
            c.id === id ? { ...c, ...updates } : c,
          ),
        })),
      deleteContact: (id) =>
        set((state) => ({
          contacts: state.contacts.filter((c) => c.id !== id),
        })),
      setContacts: (contacts) => set({ contacts }),

      // Reminders
      reminders: [],
      addReminder: (reminder) => {
        const id = generateId();
        set((state) => ({ reminders: [...state.reminders, { ...reminder, id }] }));
        return id;
      },
      updateReminder: (id, updates) =>
        set((state) => ({
          reminders: state.reminders.map((r) =>
            r.id === id ? { ...r, ...updates } : r,
          ),
        })),
      deleteReminder: (id) =>
        set((state) => ({
          reminders: state.reminders.filter((r) => r.id !== id),
        })),
      toggleReminderComplete: (id) =>
        set((state) => ({
          reminders: state.reminders.map((r) =>
            r.id === id ? { ...r, completed: !r.completed } : r,
          ),
        })),
      setReminders: (reminders) => set({ reminders }),

      // Media state
      mediaState: {
        webcamEnabled: false,
        microphoneEnabled: true,
        voiceEnabled: true,
        screenMode: "avatar_2d",
      },
      toggleWebcam: () =>
        set((state) => ({
          mediaState: {
            ...state.mediaState,
            webcamEnabled: !state.mediaState.webcamEnabled,
          },
        })),
      toggleMicrophone: () =>
        set((state) => ({
          mediaState: {
            ...state.mediaState,
            microphoneEnabled: !state.mediaState.microphoneEnabled,
          },
        })),
      toggleVoice: () =>
        set((state) => ({
          mediaState: {
            ...state.mediaState,
            voiceEnabled: !state.mediaState.voiceEnabled,
          },
        })),
      setScreenMode: (mode) =>
        set((state) => ({
          mediaState: { ...state.mediaState, screenMode: mode },
        })),

      // Settings
      settings: ensureCommandRailSettings({
        selectedVoice: "sarahvoice",
        selectedTheme: "default",
        autoSpeak: true,
        soundEffects: true,
        notifications: true,
        mode: "any",
        advancedStudioMode: false,
        uiMode: "simple",
        localOnlyMode: false,
        wallpaperUrl: "",
        wallpaperMode: "cover",
        panelTransparency: "glass",
        backgroundBrightness: 82,
        backgroundOverlay: 42,
        backgroundBlur: 0,
        panelOpacity: 82,
        shellDensity: "comfortable",
        activeWorkspace: "chat",
        desktopShortcuts: [],
        desktopShortcutPositions: {},
        ...DEFAULT_AUDIO_SETTINGS,
      }),
      updateSettings: (updates) =>
        set((state) => ({
          settings: normalizeSettingsUpdate(state.settings, updates),
        })),

      // Fallback options
      voices: [
        { id: "sarahvoice", name: "SarahMemory Voice", language: "en-US", gender: "female" },
        { id: "emma", name: "Emma", language: "en-GB", gender: "female" },
        { id: "alex", name: "Alex", language: "en-US", gender: "male" },
      ],
      themes: [
        { id: "default", name: "Default Dark", filename: "Dark_Theme.css" },
        { id: "light", name: "Light", filename: "Light_Theme.css" },
        { id: "matrix", name: "Matrix", filename: "Matrix_Theme.css" },
        { id: "tron", name: "Tron", filename: "Tron.css" },
        { id: "hal2000", name: "HAL 2000", filename: "HAL2000_Theme.css" },
        { id: "skynet", name: "Skynet", filename: "Skynet_Theme.css" },
        { id: "vibrant", name: "Vibrant", filename: "Vibrant_Theme.css" },
        { id: "wargames", name: "WarGames", filename: "WarGames_Theme.css" },
        { id: "hacktheplanet", name: "Hack the Planet", filename: "HackThePlanet_Theme.css" },
      ],
      setVoices: (voices) => set({ voices }),
      setThemes: (themes) => set({ themes }),

      // Bootstrap data
      bootstrapData: null,

      // ✅ IMPORTANT: when bootstrap arrives, mark backend ready AND trigger welcome
      setBootstrapData: (data) => {
        const ready = !!data?.ok;
        set({ bootstrapData: data, backendReady: ready });

        if (ready) {
          // fire welcome after state is committed
          queueMicrotask(() => {
            get()
              .playWelcomeIfNeeded()
              .catch(() => {});
          });
        }
      },

      // UI state
      leftSidebarCollapsed: true,
      rightSidebarCollapsed: true,
      leftDrawerOpen: false,
      rightDrawerOpen: false,
      settingsOpen: false,
      rightPanelPage: "contacts" as RightPanelPage,

      hasPlayedWelcome: false,
      backendReady: false,

      toggleLeftSidebar: () =>
        set((state) => ({ leftSidebarCollapsed: !state.leftSidebarCollapsed })),
      toggleRightSidebar: () =>
        set((state) => ({ rightSidebarCollapsed: !state.rightSidebarCollapsed })),
      setLeftDrawerOpen: (open) => set({ leftDrawerOpen: open }),
      setRightDrawerOpen: (open) => set({ rightDrawerOpen: open }),
      setSettingsOpen: (open) => set({ settingsOpen: open }),
      setRightPanelPage: (page) => set({ rightPanelPage: page }),
      setHasPlayedWelcome: (played) => set({ hasPlayedWelcome: played }),

      // ✅ IMPORTANT: if you use setBackendReady() elsewhere, also trigger welcome
      setBackendReady: (ready) => {
        set({ backendReady: ready });
        if (ready) {
          queueMicrotask(() => {
            get()
              .playWelcomeIfNeeded()
              .catch(() => {});
          });
        }
      },

      // ✅ Random welcome each frontend load + web audio playback
      playWelcomeIfNeeded: async () => {
        // Must be after backend is marked ready
        if (!get().backendReady) return;

        // Prevent multiple triggers during the same page load
        if (welcomeFiredThisLoad) return;
        welcomeFiredThisLoad = true;

        // Also guard state
        if (get().hasPlayedWelcome) return;

        const greeting = pickGreeting();

        // Add greeting message to chat (THIS is what fixes “blank”)
        get().addMessage({ role: "assistant", content: greeting });

        // Mark played for this runtime
        set({ hasPlayedWelcome: true });

        // Speak if enabled
        const { settings, mediaState } = get();
        if (!settings.autoSpeak || !mediaState.voiceEnabled) return;

        try {
          const { api } = await import("@/lib/api");
          // VoiceBootstrap v9.3: resolve SarahMemory Voice before first spoken welcome.
          try { await api.voice.getStatus(); } catch {}

          const finish = () => {
            get().setAvatarSpeaking(false);
            try { api.avatar.setSpeaking(false).catch(() => {}); } catch {}
          };

          get().setAvatarSpeaking(true);
          try { api.avatar.setSpeaking(true).catch(() => {}); } catch {}

          const selectedVoice = settings.selectedVoice || "sarahvoice";
          const res = await api.voice.speak(greeting, selectedVoice);
          const mode = await playVoiceResponseAudio(res, greeting, finish, selectedVoice);
          const duration = Number(res?.estimated_duration_ms || res?.avatar_session?.estimated_duration_ms || estimateSpeechDurationMs(greeting));

          if (mode === "server") {
            window.setTimeout(finish, Math.max(1200, duration + 1000));
          } else if (mode === "none") {
            finish();
          }
        } catch {
          get().setAvatarSpeaking(false);
        }
      },


      // Automation + UI bus
      uiAutomationEnabled: true,
      setUiAutomationEnabled: (enabled) => set({ uiAutomationEnabled: enabled }),

      actionQueue: [],
      processingActions: false,

      enqueueUiActions: (actions, source = "ui") => {
        void get().dispatchUiActions(actions, source).catch(() => {});
      },

      clearAutomationAudit: () => set({ automationAudit: [] }),

      dispatchUiActions: async (actions, source = "ui") => {
        const batch = normalizeUiActions(actions);
        if (!batch.length) return;
        const auditSkipped = (reason: string, status: "skipped" | "error" = "skipped") => {
          const entries: AutomationAuditEntry[] = batch.slice(0, UI_ACTION_CAPACITY).map(a => ({
            id: generateId(), ts: nowTs(), source, actionType: a.type, status, error: reason,
          }));
          set(s => ({ automationAudit: [...s.automationAudit, ...entries].slice(-UI_ACTION_CAPACITY) }));
        };
        if (!get().uiAutomationEnabled) { auditSkipped("UI automation is disabled"); return; }
        if (shouldSkipRecentUiActionBatch(batch, source)) return;
        if (get().actionQueue.length + batch.length > UI_ACTION_CAPACITY) {
          auditSkipped("UI action capacity exceeded"); return;
        }
        set(s => ({ actionQueue: [...s.actionQueue, ...batch] }));
        const run = async () => {
        set({ processingActions: true });
        try {
          if (!get().uiAutomationEnabled) { auditSkipped("UI automation is disabled"); return; }
          const [{ useNavigationStore }, { useWindowStore }, { usePreviewStore }, { useCreativeCacheStore }] =
            await Promise.all([
              import("@/stores/useNavigationStore"),
              import("@/stores/useWindowStore"),
              import("@/stores/usePreviewStore"),
              import("@/stores/useCreativeCacheStore"),
            ]);

          const nav = useNavigationStore.getState();
          const win = useWindowStore.getState();
          const preview = usePreviewStore.getState();
          const cache = useCreativeCacheStore.getState();

          const audit: AutomationAuditEntry[] = [];

          for (const a of batch) {
            const actionType = safeString(a?.type || "");
            const payload = a?.payload;
            if (!actionType) continue;

            const entry: AutomationAuditEntry = {
              id: generateId(),
              ts: nowTs(),
              source,
              actionType,
              payload,
              status: "applied",
            };

            try {
              if (!get().uiAutomationEnabled) {
                entry.status = "skipped"; entry.error = "UI automation is disabled";
              } else if (nav.applyUiAction && nav.applyUiAction(a as any)) {
                // applied
              } else if (win.applyUiAction && win.applyUiAction(a as any)) {
                // applied
              } else if (preview.applyUiAction && preview.applyUiAction(a as any)) {
                // applied
              } else if (cache.applyUiAction && cache.applyUiAction(a as any)) {
                // applied
              } else {
                switch (actionType) {
                  case "media.command": {
                    const command = payload?.command;
                    const topic = typeof payload?.topic === "string" ? payload.topic.trim() : "";
                    const receipt = payload?.receipt_id;
                    if (source !== "chat_response" || !["play","pause","stop","search","choose"].includes(command) ||
                        typeof receipt !== "string" || !/^rcpt_[a-f0-9]{32}$/.test(receipt) ||
                        (["search","choose"].includes(command) && (!topic || topic.length > 240 || /[:/\\<>\x00-\x1f]/.test(topic)))) {
                      entry.status = "skipped"; entry.error = "Invalid media request"; break;
                    }
                    const old = get().mediaCommand;
                    if (old?.receipt === receipt) { entry.status = "skipped"; entry.error = "Duplicate media request"; break; }
                    if (!useWindowStore.getState().windows.some(w => w.id === "media")) win.openWindow("media");
                    set({mediaCommand: {command,topic,receipt,createdAt:Date.now()}});
                    break;
                  }
                  case "settings.open":
                    get().setSettingsOpen(true);
                    break;
                  case "settings.close":
                    get().setSettingsOpen(false);
                    break;
                  case "settings.update":
                    if (payload && typeof payload === "object") get().updateSettings(payload);
                    break;

                  case "right_panel.set":
                    if (payload?.page) get().setRightPanelPage(payload.page);
                    if (payload?.open != null) get().setRightDrawerOpen(coerceBool(payload.open));
                    break;

                  case "right_drawer.open":
                    get().setRightDrawerOpen(true);
                    break;
                  case "right_drawer.close":
                    get().setRightDrawerOpen(false);
                    break;

                  case "left_drawer.open":
                    get().setLeftDrawerOpen(true);
                    break;
                  case "left_drawer.close":
                    get().setLeftDrawerOpen(false);
                    break;

                  case "contacts.set":
                    if (Array.isArray(payload)) get().setContacts(payload);
                    break;
                  case "contacts.add":
                    if (payload && typeof payload === "object") get().addContact(payload);
                    break;
                  case "contacts.update":
                    if (payload?.id) get().updateContact(payload.id, payload.updates || {});
                    break;
                  case "contacts.delete":
                    if (payload?.id) get().deleteContact(payload.id);
                    break;

                  case "reminders.set":
                    if (Array.isArray(payload)) get().setReminders(payload);
                    break;
                  case "reminders.add":
                    if (payload && typeof payload === "object") get().addReminder(payload);
                    break;
                  case "reminders.update":
                    if (payload?.id) get().updateReminder(payload.id, payload.updates || {});
                    break;
                  case "reminders.delete":
                    if (payload?.id) get().deleteReminder(payload.id);
                    break;
                  case "reminders.toggle_complete":
                    if (payload?.id) get().toggleReminderComplete(payload.id);
                    break;

                  case "avatar.pose":
                    if (payload?.pose) get().setAvatarPose(payload.pose);
                    break;
                  case "avatar.wave":
                    get().triggerWave();
                    break;

                  case "organ.route":
                  case "organ_route":
                    try {
                      window.dispatchEvent(new CustomEvent("sarah:organ-route", { detail: payload || {} }));
                    } catch {}
                    break;

                  case "device_manager.open":
                  case "device-manager.open":
                  case "device_manager_open":
                    try {
                      window.dispatchEvent(new CustomEvent("sarah:device-manager", { detail: payload || {} }));
                    } catch {}
                    break;

                  case "research_open":
                  case "research.open":
                  case "browser.open":
                  case "research_search":
                  case "research.search":
                  case "browser.search":
                  case "research_back":
                  case "research.back":
                  case "research_forward":
                  case "research.forward":
                  case "research_reload":
                  case "research.reload":
                  case "research_read_current":
                  case "research.read_current":
                  case "browser.read_current":
                    queuePanelAction("research", a);
                    break;

                  case "history_refresh":
                  case "history.refresh":
                  case "history_open":
                  case "history.open":
                  case "history_search_date":
                  case "history.search_date":
                    queuePanelAction("history", a);
                    break;

                  case "toast":
                    try {
                      window.dispatchEvent(new CustomEvent("sarah:toast", { detail: payload || {} }));
                    } catch {}
                    break;

                  default:
                    if (canonicalActionType(actionType).startsWith("research_")) {
                      queuePanelAction("research", a);
                    } else if (canonicalActionType(actionType).startsWith("history_")) {
                      queuePanelAction("history", a);
                    } else {
                      entry.status = "skipped";
                    }
                    break;
                }
              }
            } catch (err: any) {
              entry.status = "error";
              entry.error = safeString(err?.message || err);
            }

            audit.push(entry);
          }

          set((s) => {
            const next = [...(s.automationAudit || []), ...audit];
            const MAX = 300;
            return { automationAudit: next.length > MAX ? next.slice(next.length - MAX) : next };
          });
        } catch (err) {
          auditSkipped(safeString(err), "error");
        } finally {
          set(s => ({ processingActions: false, actionQueue: s.actionQueue.slice(batch.length), lastActionQueueDrainTs: nowTs() }));
        }
        };
        const task = uiActionTail.then(run);
        uiActionTail = task.catch(() => {});
        await task;
      },

      automationAudit: [],
      lastActionQueueDrainTs: null,
      // Avatar animation state
      avatarSpeaking: false,
      speechCues: [],
      speechStartTime: null,
      avatarPose: "stand" as AvatarPose,
      setAvatarSpeaking: (speaking) => set({ avatarSpeaking: speaking }),
      setSpeechCues: (cues) => set({ speechCues: cues }),
      setSpeechStartTime: (time) => set({ speechStartTime: time }),
      setAvatarPose: (pose) => set({ avatarPose: pose }),
      triggerWave: () => {
        set({ avatarPose: "wave" });
        setTimeout(() => set({ avatarPose: "stand" }), 2000);
      },
    }),
    {
      name: "sarah-memory-storage",
      partialize: (state) => ({
        settings: state.settings,
        contacts: state.contacts,
        reminders: state.reminders,
      }),

      // ✅ If store rehydrates and backend is already ready, try to welcome.
      onRehydrateStorage: () => (state, error) => {
        if (error) return;

        // Ensure settings has command rail defaults after rehydrate.
        try {
          const s: any = (state as any)?.settings;
          if (state && (state as any).updateSettings) {
            const ensured = ensureCommandRailSettings(s);
            if (JSON.stringify(ensured?.taskbar) !== JSON.stringify(s?.taskbar) || s?.themeSceneRememberLearning === undefined || s?.themeWallpaperOverride === undefined) {
              (state as any).updateSettings({ taskbar: ensured.taskbar, ...(s?.themeSceneRememberLearning === undefined ? { themeSceneRememberLearning: true } : {}), ...(s?.themeWallpaperOverride === undefined ? { themeWallpaperOverride: ensured.themeWallpaperOverride } : {}) } as any);
            }
          }
        } catch {
          // ignore
        }

        queueMicrotask(() => {
          state?.playWelcomeIfNeeded?.().catch(() => {});
        });
      },
    },
  ),
);


// -----------------------------------------------------------------------------
// Global UI Control Bus installer
// -----------------------------------------------------------------------------
let __uiBusInstalled = false;

export function installSarahUiBus() {
  if (__uiBusInstalled) return;
  if (typeof window === "undefined") return;

  __uiBusInstalled = true;

  window.addEventListener("sarah:ui", (ev: any) => {
    const actions = ev?.detail?.actions || [];
    useSarahStore.getState().dispatchUiActions(actions, ev?.detail?.source || "event").catch(() => {});
  });
}
