import { useEffect, useMemo, useRef, useState } from "react";
import {
  ExternalLink,
  Heart,
  Github,
  Zap,
  Database,
  Globe,
  Cpu,
  MessageCircle,
  Clock,
  Folder,
  Search,
  Palette,
  User,
  Network,
  Play,
  Settings,
  LayoutGrid,
  CheckCircle2,
  AlertTriangle,
  Loader2,
  Terminal,
  MonitorCog,
  Volume2,
  Wifi,
  ShieldCheck,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { config } from "@/lib/config";
import { api } from "@/lib/api";
import { useSarahStore } from "@/stores/useSarahStore";
import { useWindowStore } from "@/stores/useWindowStore";
import { featurePresentation } from "@/lib/featurePresentation";
import { AiOSShellCenter } from "@/components/shell/AiOSShellCenter";
import { AudioMixerPanel } from "@/components/panels/audio-mixer/AudioMixerPanel";
import { SystemClockPanel } from "@/components/panels/system-clock/SystemClockPanel";

interface SystemStatus {
  local: boolean;
  web: boolean;
  api: boolean;
  network: boolean;
  cpuPercent: number | null;
  memoryPercent: number | null;
}

const MODE_LABELS: Record<string, { label: string; icon: typeof Zap }> = {
  any: { label: "Auto", icon: Zap },
  local: { label: "Local", icon: Database },
  web: { label: "Web", icon: Globe },
  api: { label: "API", icon: Cpu },
};

const MODE_ORDER = ["any", "local", "web", "api"] as const;

const COMMAND_RAIL_ORDER_KEY = "sm_command_rail_order_v1";
const LEGACY_TASKBAR_ORDER_KEY = "sm_taskbar_order_v1";

const DEFAULT_TASKBAR_IDS = [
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
  "smugcc",
  "nailde",
  "terminal",
  "addons",
  "settings",
] as const;

type CommandRailId = (typeof DEFAULT_TASKBAR_IDS)[number] | string;

function safeParseOrder(raw: string | null): CommandRailId[] | null {
  if (!raw) return null;
  try {
    const v = JSON.parse(raw);
    if (!Array.isArray(v)) return null;
    return v.map((x) => String(x));
  } catch {
    return null;
  }
}

function uniqKeepOrder(ids: CommandRailId[]) {
  const out: CommandRailId[] = [];
  const seen = new Set<string>();
  for (const id of ids) {
    const k = String(id);
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(id);
  }
  return out;
}

function mergeWithDefaults(userOrder: CommandRailId[] | null) {
  const base = userOrder && userOrder.length ? userOrder : [];
  return uniqKeepOrder([...base, ...DEFAULT_TASKBAR_IDS]);
}

function formatClock(d: Date) {
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function StatusBar() {
  const barRef = useRef<HTMLDivElement>(null);

  const { settings, updateSettings } = useSarahStore();
  const { windows, openWindow, focusWindow, restoreWindow, focusedWindowId } =
    useWindowStore();

  const [status, setStatus] = useState<SystemStatus>({
    local: false,
    web: typeof navigator !== "undefined" ? navigator.onLine : false,
    api: false,
    network: typeof navigator !== "undefined" ? navigator.onLine : false,
    cpuPercent: null,
    memoryPercent: null,
  });

  const [now, setNow] = useState<Date>(() => new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  const initialOrder = useMemo(() => {
    const s = settings as any;
    const fromSettings = Array.isArray(s?.taskbar?.items)
      ? (s.taskbar.items as CommandRailId[]).map((x: any) => String(x))
      : null;

    if (fromSettings && fromSettings.length) return mergeWithDefaults(fromSettings);

    const saved = safeParseOrder(
      typeof window !== "undefined"
        ? window.localStorage.getItem(COMMAND_RAIL_ORDER_KEY) || window.localStorage.getItem(LEGACY_TASKBAR_ORDER_KEY)
        : null,
    );
    return mergeWithDefaults(saved);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const [commandRailOrder, setCommandRailOrder] = useState<CommandRailId[]>(initialOrder);

  useEffect(() => {
    try {
      window.localStorage.setItem(COMMAND_RAIL_ORDER_KEY, JSON.stringify(commandRailOrder));
    } catch {}
  }, [commandRailOrder]);

  useEffect(() => {
    const s: any = settings as any;
    if (!s?.taskbar) return;

    const existing = Array.isArray(s.taskbar.items) ? s.taskbar.items.map(String) : [];
    const desired = commandRailOrder.map(String);

    const same =
      existing.length === desired.length &&
      existing.every((v: string, i: number) => v === desired[i]);

    if (same) return;

    try {
      updateSettings({
        taskbar: {
          ...(s.taskbar || {}),
          items: desired,
        },
      } as any);
    } catch {}
  }, [commandRailOrder, settings, updateSettings]);

  const dragIdRef = useRef<string | null>(null);

  const moveItem = (fromId: string, toId: string) => {
    if (!fromId || !toId || fromId === toId) return;
    setCommandRailOrder((prev) => {
      const next = [...prev];
      const fromIdx = next.findIndex((x) => String(x) === fromId);
      const toIdx = next.findIndex((x) => String(x) === toId);
      if (fromIdx === -1 || toIdx === -1) return prev;
      const [moved] = next.splice(fromIdx, 1);
      next.splice(toIdx, 0, moved);
      return next;
    });
  };

  useEffect(() => {
    const el = barRef.current;
    if (!el) return;

    const apply = () => {
      const dock = (settings as any)?.taskbar?.dock || "bottom";
      const size =
        dock === "left" || dock === "right" ? el.offsetWidth || 56 : el.offsetHeight || 56;

      document.documentElement.style.setProperty("--taskbar-dock", String(dock));
      document.documentElement.style.setProperty("--taskbar-size", `${size}px`);
      document.documentElement.style.setProperty("--bottom-bar-h", `${el.offsetHeight || 56}px`);
    };

    apply();

    let ro: ResizeObserver | null = null;
    try {
      ro = new ResizeObserver(() => apply());
      ro.observe(el);
    } catch {
      window.addEventListener("resize", apply);
    }

    return () => {
      try {
        ro?.disconnect();
      } catch {}
      window.removeEventListener("resize", apply);
    };
  }, [settings]);

  useEffect(() => {
    let mounted = true;
    const checkHealth = async () => {
      const network = navigator.onLine;
      const [health, metrics] = await Promise.allSettled([
        api.proxy.call("/api/health", { method: "GET", timeoutMs: 7000 }),
        api.proxy.call("/api/system/operational-snapshot", { method: "GET", timeoutMs: 7000 }),
      ]);
      if (!mounted) return;
      const h = health.status === "fulfilled" ? health.value as any : null;
      const m = metrics.status === "fulfilled" ? metrics.value as any : null;
      const snapshot = m?.ok === true ? m.snapshot : null;
      setStatus({
        api: Boolean(h?.ok === true && !h?.fallback),
        local: Boolean(snapshot),
        network,
        web: network,
        cpuPercent: typeof snapshot?.cpu_percent === "number" ? snapshot.cpu_percent : null,
        memoryPercent: typeof snapshot?.memory_percent === "number" ? snapshot.memory_percent : null,
      });
    };
    const onlineChange = () => void checkHealth();
    window.addEventListener("online", onlineChange);
    window.addEventListener("offline", onlineChange);
    void checkHealth();
    const interval = window.setInterval(() => void checkHealth(), 30000);
    return () => {
      mounted = false;
      window.clearInterval(interval);
      window.removeEventListener("online", onlineChange);
      window.removeEventListener("offline", onlineChange);
    };
  }, []);

  const backendLocalLock = (window as any).SARAH_LOCAL_ONLY === true || (window as any).SARAH_UI_BOOT?.localOnly === true;
  const currentModeId = (settings.mode || "any") as keyof typeof MODE_LABELS;
  const currentMode = MODE_LABELS[currentModeId] || MODE_LABELS.any;
  const ModeIcon = currentMode.icon;
  const commandRailDock = String((settings as any)?.taskbar?.dock || "bottom");
  const isVerticalDock = commandRailDock === "left" || commandRailDock === "right";

  const nextModeId = useMemo(() => {
    const idx = MODE_ORDER.indexOf(currentModeId as any);
    const next = MODE_ORDER[(idx + 1) % MODE_ORDER.length];
    return next;
  }, [currentModeId]);

  const cycleMode = async () => {
    const newMode = nextModeId;
    updateSettings({ mode: newMode });

    try {
      await api.settings.setSetting("api_mode", newMode);
      await api.settings.setSetting("mode", newMode);
    } catch {}
  };

  const clickWindow = (id: any) => {
    const win = windows.find((w) => w.id === id);
    if (!win) {
      openWindow(id);
    } else if (win.isMinimized) {
      restoreWindow(id);
    } else {
      focusWindow(id);
    }
  };

  const openDeviceManager = (tab: "network" | "all" = "network") => {
    try {
      window.sessionStorage.setItem("sarahmemory:device-manager:tab", tab);
    } catch {
      // non-fatal launch hint
    }
    clickWindow("device-manager");
    window.setTimeout(() => {
      window.dispatchEvent(new CustomEvent("sarah:device-manager", { detail: { tab, source: "statusbar" } }));
    }, 80);
  };

  const TASKBAR_ITEMS: Record<
    string,
    { label: string; Icon: any; onClick: () => void }
  > = {
    chat: {
      label: "Sarah Chat",
      Icon: MessageCircle,
      onClick: () => clickWindow("chat"),
    },
    history: {
      label: "Memory Trail",
      Icon: Clock,
      onClick: () => clickWindow("history"),
    },
    files: {
      label: "File Cortex",
      Icon: Folder,
      onClick: () => clickWindow("files"),
    },
    research: {
      label: "Evidence Lens",
      Icon: Search,
      onClick: () => clickWindow("research"),
    },
    studio: {
      label: "Creation Bay",
      Icon: Palette,
      onClick: () => clickWindow("studio"),
    },
    avatar: {
      label: "Avatar Core",
      Icon: User,
      onClick: () => clickWindow("avatar"),
    },
    sarahnet: {
      label: "SarahNet",
      Icon: Network,
      onClick: () => clickWindow("sarahnet"),
    },
    media: {
      label: "Media Deck",
      Icon: Play,
      onClick: () => clickWindow("media"),
    },
    dlengine: {
      label: "Model Forge",
      Icon: Cpu,
      onClick: () => clickWindow("dlengine"),
    },
    "device-manager": {
      label: "Device Manager",
      Icon: MonitorCog,
      onClick: () => clickWindow("device-manager"),
    },
    smugcc: {
      label: "SMUGCC Contract",
      Icon: ShieldCheck,
      onClick: () => clickWindow("smugcc"),
    },
    nailde: {
      label: "NAILDE",
      Icon: MonitorCog,
      onClick: () => clickWindow("nailde"),
    },
    terminal: {
      label: "Operator Terminal",
      Icon: Terminal,
      onClick: () => clickWindow("terminal"),
    },
    addons: {
      label: "Addons",
      Icon: LayoutGrid,
      onClick: () => clickWindow("addons"),
    },
    settings: {
      label: "System Tuning",
      Icon: Settings,
      onClick: () => clickWindow("settings"),
    },
  };

  const renderCommandRailButton = (id: string) => {
    const entry = TASKBAR_ITEMS[id];
    if (!entry) return null;

    const isOpen = windows.some((w) => w.id === id);
    const isFocused = focusedWindowId === id;

    return (
      <button
        key={id}
        draggable
        onDragStart={() => {
          dragIdRef.current = id;
        }}
        onDragOver={(e) => {
          e.preventDefault();
        }}
        onDrop={() => {
          const from = dragIdRef.current;
          if (from) moveItem(from, id);
          dragIdRef.current = null;
        }}
        onDragEnd={() => {
          dragIdRef.current = null;
        }}
        onClick={entry.onClick}
        className={cn(
          "relative p-2 rounded-lg transition-all duration-150 select-none",
          "hover:bg-primary/20 hover:scale-110 active:scale-95",
          "cursor-pointer",
          isFocused && "bg-primary/30",
          "focus:outline-none focus:ring-1 focus:ring-primary/40",
        )}
        aria-label={featurePresentation(id, entry.label, settings.uiMode)}
        title={`${featurePresentation(id, entry.label, settings.uiMode)} - drag to reorder on command rail`}
      >
        <entry.Icon
          className={cn(
            "h-5 w-5",
            isFocused
              ? "text-primary"
              : isOpen
                ? "text-foreground"
                : "text-muted-foreground",
          )}
        />
        {isOpen && (
          <span
            className={cn(
              "absolute bottom-1 left-1/2 -translate-x-1/2 w-1 h-1 rounded-full",
              isFocused ? "bg-primary" : "bg-muted-foreground",
            )}
          />
        )}
      </button>
    );
  };

  const overall = useMemo(() => {
    if (status.api) return { label: "Bridge Ready", tone: "ok" as const };
    return { label: "Bridge Unavailable", tone: "warn" as const };
  }, [status.api]);

  const statusTitle = useMemo(() => {
    return [
      `Host metrics: ${status.local ? "local CORE verified" : "unavailable / remote"}`,
      `Browser network: ${status.network ? "online" : "offline"}`,
      `API Bridge health: ${status.api ? "healthy" : "unavailable"}`,
      `CPU: ${status.cpuPercent === null ? "unknown" : `${status.cpuPercent}%`}`,
      `Memory: ${status.memoryPercent === null ? "unknown" : `${status.memoryPercent}%`}`,
    ].join("  |  ");
  }, [status]);

  const StatusIcon =
    overall.tone === "ok" ? CheckCircle2 : overall.tone === "warn" ? AlertTriangle : Loader2;

  return (
    <div
      ref={barRef}
      className={cn(
        "sarah-material h-full min-h-14 w-full shrink-0 border-border",
        isVerticalDock
          ? "flex flex-col items-stretch justify-start gap-3 overflow-y-auto px-2 py-3"
          : "flex items-center justify-between gap-3 px-3",
      )}
      data-command-rail="true"
      data-taskbar="true"
    >
      <div className={cn("flex min-w-0", isVerticalDock ? "flex-col gap-2" : "items-center gap-3")}>
        <button
          type="button"
          onClick={cycleMode}
          className={cn(
            "flex items-center gap-1.5 px-2 py-1 rounded-md",
            "bg-secondary/40 hover:bg-secondary/60 transition-colors",
            "text-foreground/80 hover:text-foreground",
          )}
          title={`Requested lane: ${currentMode.label}. ${backendLocalLock ? "Backend started in local-only mode; external research remains blocked. " : ""}Switch request lane to ${MODE_LABELS[nextModeId].label}`}
          aria-label="Toggle execution lane"
        >
          <span className="text-sm text-muted-foreground">LANE:</span>
          <ModeIcon className="h-3.5 w-3.5 text-primary" />
          <span className="text-sm font-medium text-foreground">
            {currentMode.label}{backendLocalLock && currentModeId !== "local" ? " (offline lock)" : ""}
          </span>
        </button>

        <div className={cn("bg-border hidden sm:block", isVerticalDock ? "h-px w-full" : "h-4 w-px")} />

        <a
          href={config.githubUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground transition-colors truncate"
          title="SarahMemory source ledger"
        >
          <Github className="h-3.5 w-3.5 shrink-0" />
          <span className="hidden md:inline truncate">
            Source Ledger
          </span>
          <span className="md:hidden">Ledger</span>
          <ExternalLink className="h-3 w-3 shrink-0" />
        </a>
      </div>

      <div className={cn("flex flex-1 items-center justify-center min-w-0", isVerticalDock && "w-full flex-none")}>
        <div className={cn(
          "gap-1 bg-secondary/50 rounded-xl",
          isVerticalDock
            ? "grid w-full grid-cols-2 px-1.5 py-2"
            : "flex max-w-full items-center overflow-x-auto px-3 py-1.5",
        )}>
          {commandRailOrder.map((id) => renderCommandRailButton(String(id)))}
        </div>
      </div>

      <div className={cn("flex", isVerticalDock ? "flex-col gap-2" : "items-center gap-3")}>
        <div className={cn(
          "flex items-center gap-1 rounded-md bg-secondary/30 px-1.5 py-1 text-muted-foreground",
          isVerticalDock ? "justify-center" : "hidden md:flex",
        )}>
          <Popover>
            <PopoverTrigger asChild>
              <button
                type="button"
                className="flex h-7 items-center gap-1 rounded-md px-1.5 transition hover:bg-secondary hover:text-foreground"
                title="Open audio mixer"
                aria-label="Open audio command deck"
              >
                <Volume2 className="h-4 w-4" />
                <span className="hidden text-xs tabular-nums xl:inline">
                  {Number((settings as any).masterVolume ?? 78)}%
                </span>
              </button>
            </PopoverTrigger>
            <PopoverContent
              align={isVerticalDock ? "start" : "end"}
              side={isVerticalDock ? "right" : "top"}
              className="w-auto max-w-[calc(100vw-1rem)] border-border/80 bg-popover/95 p-3 backdrop-blur-xl"
            >
              <AudioMixerPanel />
            </PopoverContent>
          </Popover>
          <button
            type="button"
            className="flex h-7 items-center gap-1 rounded-md px-1.5 transition hover:bg-secondary hover:text-foreground"
            title="Open Network Device Manager"
            aria-label="Open Network Device Manager"
            onClick={() => openDeviceManager("network")}
          >
            <Wifi className={cn("h-4 w-4", status.network ? "text-status-online" : "text-status-error")} />
          </button>
        </div>

        <Popover>
          <PopoverTrigger asChild>
            <button
              type="button"
              className={cn(
                "items-center gap-2 px-2 py-1 rounded-md bg-secondary/30 transition hover:bg-secondary hover:text-foreground",
                isVerticalDock ? "flex justify-center" : "hidden sm:flex",
              )}
              title={`Open system clock: ${now.toLocaleString()}`}
              aria-label="Open system clock and date settings"
            >
              <Clock className="h-4 w-4 text-muted-foreground" />
              <span className="text-sm text-muted-foreground tabular-nums">
                {formatClock(now)}
              </span>
            </button>
          </PopoverTrigger>
          <PopoverContent
            align={isVerticalDock ? "start" : "end"}
            side={isVerticalDock ? "right" : "top"}
            className="w-auto max-w-[calc(100vw-1rem)] border-border/80 bg-popover/95 p-3 backdrop-blur-xl"
          >
            <SystemClockPanel />
          </PopoverContent>
        </Popover>

        <AiOSShellCenter status={status} />

        <div className={cn("bg-border hidden sm:block", isVerticalDock ? "h-px w-full" : "h-4 w-px")} />

        <Button
          variant="outline"
          size="sm"
          className={cn(
            "h-8 px-3 text-xs border-primary/30 hover:border-primary hover:bg-primary/10",
            isVerticalDock && "hidden",
          )}
          asChild
        >
          <a
            href={config.donateUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5"
          >
            <Heart className="h-3 w-3 text-destructive" />
            <span>Donate</span>
          </a>
        </Button>

        <div className={cn("bg-border hidden sm:block", isVerticalDock ? "h-px w-full" : "h-4 w-px")} />

        <div
          className={cn(
            "flex items-center gap-2 px-2.5 py-1 rounded-md",
            "bg-secondary/30 border border-border",
            isVerticalDock && "justify-center",
          )}
          title={statusTitle}
          aria-label="Gate status"
        >
          <StatusIcon
            className={cn(
              "h-4 w-4",
              overall.tone === "ok"
                ? "text-status-online"
                : overall.tone === "warn"
                  ? "text-status-warning"
                  : "text-status-error",
              StatusIcon === Loader2 && "animate-spin",
            )}
          />
          <span className="text-sm text-muted-foreground whitespace-nowrap">
            {overall.label}
          </span>
          {status.local && (
            <span className="hidden text-xs tabular-nums text-muted-foreground xl:inline" aria-label="Host resource usage">
              CPU {status.cpuPercent === null ? "—" : `${status.cpuPercent}%`} · RAM {status.memoryPercent === null ? "—" : `${status.memoryPercent}%`}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
