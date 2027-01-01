import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bot,
  Brain,
  CheckCircle2,
  Code2,
  Command,
  Cpu,
  Database,
  FileCode2,
  FileText,
  FolderTree,
  Gauge,
  GitCompareArrows,
  Hammer,
  Layers,
  Loader2,
  Lock,
  Maximize2,
  Minimize2,
  MonitorCog,
  Orbit,
  PackageCheck,
  PanelRightOpen,
  Play,
  RefreshCw,
  RotateCw,
  Save,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Square,
  Sparkles,
  Terminal,
  Usb,
  Wand2,
  Workflow,
  X,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import { api } from "@/lib/api";
import { useNavigationStore } from "@/stores/useNavigationStore";
import { apiFetch, getApiBase } from "@/lib/config";
import { cn } from "@/lib/utils";

interface FloatingWindowState {
  id: string;
  title: string;
  x: number;
  y: number;
  w: number;
  h: number;
  z: number;
  open: boolean;
  minimized: boolean;
  maximized: boolean;
  dock?: string;
}

interface DragState {
  type: "move" | "resize";
  id: string;
  startX: number;
  startY: number;
  startWindow: FloatingWindowState;
}

type WindowsMap = Record<string, FloatingWindowState>;
type LogEntry = { ts: string; level: string; text: string };
type FileRow = { path: string; size?: number; mtime?: number; text_candidate?: boolean };

type MenuItem = {
  id?: string;
  label?: string;
  command?: string;
  shortcut?: string;
  requires?: string[];
};

type MenuGroup = { id?: string; label?: string; items?: MenuItem[] };

type ToolboxItem = {
  id?: string;
  category?: string;
  label?: string;
  kind?: string;
  icon?: string;
  description?: string;
  code_snippet?: string;
  tsx_snippet?: string;
  form_object?: Record<string, unknown>;
  block_object?: Record<string, unknown>;
  sandbox_only?: boolean;
  execution_authority?: boolean;
};

const TOOLBOX_MIME = "application/x-nailde-toolbox-item";

const DEFAULT_TOP_PROMPT = "";
const DEFAULT_DETAILS_PROMPT =
  "";

const ACTIVITY_TO_WINDOW: Record<string, string> = {
  explorer: "explorer",
  search: "search",
  source: "diff",
  run_debug: "run_debug",
  extensions: "sdk",
  toolbox: "toolbox",
  database: "database_builder",
  agents: "agents",
  models: "model_bay",
  blocks: "blockforge",
  forms: "form_designer",
  devices: "device_bay",
  terminal: "terminal",
  filesystem: "filesystem",
  problems: "problems",
  settings: "settings",
  github: "github",
  development_tools: "development_tools",
  holoforge: "holoforge",
  governance: "governance",
};

const PANEL_ICONS: Record<string, any> = {
  battle_plan: ShieldCheck,
  explorer: FolderTree,
  prompt: Wand2,
  editor: Code2,
  output: Terminal,
  sdk: Database,
  agents: Bot,
  weightlab: SlidersHorizontal,
  toolbox: Hammer,
  device_bay: Usb,
  holoforge: Orbit,
  validation: CheckCircle2,
  terminal: Terminal,
  search: Search,
  diff: GitCompareArrows,
  graph: Workflow,
  blockforge: Workflow,
  form_designer: Layers,
  model_bay: Cpu,
  governance: Lock,
  receipts: FileText,
  properties: PanelRightOpen,
  simulation: Gauge,
  run_debug: Play,
  database_builder: Database,
  filesystem: FolderTree,
  problems: CheckCircle2,
  settings: Lock,
  github: GitCompareArrows,
};

const DEFAULT_WINDOWS: WindowsMap = {
  battle_plan: { id: "battle_plan", title: "Battle Plan", x: 16, y: 88, w: 260, h: 230, z: 1, open: true, minimized: false, maximized: false, dock: "float" },
  explorer: { id: "explorer", title: "Project Explorer", x: 16, y: 332, w: 260, h: 370, z: 2, open: true, minimized: false, maximized: false, dock: "float" },
  prompt: { id: "prompt", title: "Natural Language Build Prompt", x: 292, y: 88, w: 520, h: 200, z: 3, open: true, minimized: false, maximized: false, dock: "float" },
  editor: { id: "editor", title: "Code Editor", x: 292, y: 304, w: 700, h: 398, z: 4, open: true, minimized: false, maximized: false, dock: "float" },
  output: { id: "output", title: "Output / Evidence", x: 292, y: 718, w: 700, h: 220, z: 5, open: true, minimized: false, maximized: false, dock: "float" },
  sdk: { id: "sdk", title: "SDK Library", x: 16, y: 718, w: 260, h: 220, z: 6, open: false, minimized: false, maximized: false, dock: "float" },
  agents: { id: "agents", title: "Agent Mission Bay", x: 700, y: 88, w: 420, h: 240, z: 7, open: false, minimized: false, maximized: false, dock: "float" },
  weightlab: { id: "weightlab", title: "WeightLab", x: 700, y: 348, w: 420, h: 260, z: 8, open: false, minimized: false, maximized: false, dock: "float" },
  toolbox: { id: "toolbox", title: "VB Toolbox", x: 1008, y: 88, w: 300, h: 250, z: 9, open: true, minimized: false, maximized: false, dock: "float" },
  device_bay: { id: "device_bay", title: "Device Bay", x: 1008, y: 348, w: 300, h: 260, z: 10, open: false, minimized: false, maximized: false, dock: "float" },
  holoforge: { id: "holoforge", title: "HoloForge / XR", x: 1008, y: 348, w: 300, h: 260, z: 11, open: false, minimized: false, maximized: false, dock: "float" },
  validation: { id: "validation", title: "Validation", x: 16, y: 718, w: 260, h: 220, z: 12, open: false, minimized: false, maximized: false, dock: "float" },
  terminal: { id: "terminal", title: "Governed Terminal", x: 1008, y: 718, w: 300, h: 220, z: 13, open: true, minimized: false, maximized: false, dock: "float" },
  search: { id: "search", title: "Workspace Search", x: 188, y: 174, w: 450, h: 300, z: 14, open: false, minimized: false, maximized: false, dock: "float" },
  diff: { id: "diff", title: "Diff Viewer", x: 740, y: 184, w: 600, h: 330, z: 15, open: false, minimized: false, maximized: false, dock: "float" },
  graph: { id: "graph", title: "Flow Graph", x: 500, y: 520, w: 560, h: 360, z: 16, open: false, minimized: false, maximized: false, dock: "float" },
  blockforge: { id: "blockforge", title: "SMAGENT Forge / BlockForge", x: 325, y: 110, w: 970, h: 790, z: 17, open: false, minimized: false, maximized: false, dock: "float" },
  form_designer: { id: "form_designer", title: "Form Designer", x: 580, y: 580, w: 560, h: 360, z: 18, open: false, minimized: false, maximized: false, dock: "float" },
  model_bay: { id: "model_bay", title: "Model Bay", x: 760, y: 230, w: 480, h: 300, z: 19, open: false, minimized: false, maximized: false, dock: "float" },
  governance: { id: "governance", title: "Governance Gates", x: 260, y: 230, w: 520, h: 340, z: 20, open: false, minimized: false, maximized: false, dock: "float" },
  receipts: { id: "receipts", title: "Ledger Receipts", x: 820, y: 280, w: 520, h: 320, z: 21, open: false, minimized: false, maximized: false, dock: "float" },
  properties: { id: "properties", title: "Properties", x: 1008, y: 354, w: 300, h: 340, z: 22, open: true, minimized: false, maximized: false, dock: "float" },
  simulation: { id: "simulation", title: "Simulation Media", x: 500, y: 250, w: 620, h: 340, z: 23, open: false, minimized: false, maximized: false, dock: "float" },
  run_debug: { id: "run_debug", title: "Run and Debug", x: 620, y: 250, w: 560, h: 330, z: 24, open: false, minimized: false, maximized: false, dock: "float" },
  database_builder: { id: "database_builder", title: "Access-Style Database Builder", x: 1008, y: 354, w: 300, h: 340, z: 25, open: false, minimized: false, maximized: false, dock: "float" },
  filesystem: { id: "filesystem", title: "Filesystem Map", x: 70, y: 220, w: 500, h: 420, z: 26, open: false, minimized: false, maximized: false, dock: "float" },
  problems: { id: "problems", title: "Problems / Bugs / Tasks", x: 560, y: 925, w: 640, h: 300, z: 27, open: false, minimized: false, maximized: false, dock: "float" },
  settings: { id: "settings", title: "NAILDE Settings", x: 1220, y: 190, w: 540, h: 420, z: 28, open: false, minimized: false, maximized: false, dock: "float" },
  development_tools: { id: "development_tools", title: "Development Tools", x: 292, y: 88, w: 720, h: 670, z: 30, open: false, minimized: false, maximized: false, dock: "float" },
  github: { id: "github", title: "GitHub Sandbox Bridge", x: 1220, y: 640, w: 540, h: 360, z: 29, open: false, minimized: false, maximized: false, dock: "float" },
};

function nowIso() {
  return new Date().toISOString();
}

function redactLocalPaths(text: string): string {
  return text
    .replace(/C:\\SarahMemory\\/gi, "SARAHMEMORY_ROOT\\")
    .replace(/C:\\\\SarahMemory\\\\/gi, "SARAHMEMORY_ROOT\\\\")
    .replace(/"absolute_path":\s*"[^"]*"/gi, '"absolute_path": "[redacted: local path]"')
    .replace(/"manifest_path":\s*"[^"]*"/gi, '"manifest_path": "[redacted: local path]"')
    .replace(/"workspace_root":\s*"[^"]*"/gi, '"workspace_root": "[redacted: local path]"');
}

function pretty(value: unknown): string {
  try {
    return redactLocalPaths(JSON.stringify(value, null, 2));
  } catch {
    return redactLocalPaths(String(value ?? ""));
  }
}

function isAbortError(err: unknown): boolean {
  const text = String((err as any)?.message || err || "").toLowerCase();
  return text.includes("abort") || text.includes("cancel");
}

function short(value: unknown, limit = 96): string {
  const s = String(value ?? "");
  return s.length > limit ? `${s.slice(0, limit)}…` : s;
}

function recoverySummary(value: unknown): {
  workspaceId: string;
  status: string;
  savedAt: string;
  files: string[];
  executionAuthority: boolean;
  restoreAvailable: boolean;
} {
  const root = (value && typeof value === "object" ? value : {}) as Record<string, any>;
  const recovery = (root.recovery && typeof root.recovery === "object" ? root.recovery : {}) as Record<string, any>;
  const snapshot = (root.snapshot && typeof root.snapshot === "object" ? root.snapshot : {}) as Record<string, any>;
  const files = Array.isArray(snapshot.generated_files)
    ? snapshot.generated_files.map((item: unknown) => String(item || "")).filter(Boolean).slice(0, 6)
    : [];
  return {
    workspaceId: String(root.workspace_id || recovery.workspace_id || snapshot.workspace_id || "unknown"),
    status: String(recovery.status || snapshot.status || "unknown"),
    savedAt: String(root.saved_at || recovery.last_saved_at || snapshot.saved_at || "unknown"),
    files,
    executionAuthority: Boolean(root.execution_authority || recovery.execution_authority || snapshot.execution_authority),
    restoreAvailable: Boolean(recovery.restore_available || root.restore_available),
  };
}

function clamp(n: number, min: number, max: number) {
  return Math.max(min, Math.min(max, n));
}

function buildLayoutPayload(windows: WindowsMap) {
  return {
    schema: "SarahMemory.nailde.floating_layout.v1",
    updated_at: nowIso(),
    windows,
    execution_authority: false,
  };
}

function StatCard({ icon: Icon, label, value, detail }: { icon: any; label: string; value: string; detail?: string }) {
  return (
    <div className="rounded-lg border border-border bg-background/70 p-2 min-w-0">
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <Icon className="h-3.5 w-3.5" />
        <span>{label}</span>
      </div>
      <div className="mt-1 truncate text-sm font-semibold">{value}</div>
      {detail ? <div className="mt-1 truncate text-[10px] text-muted-foreground">{detail}</div> : null}
    </div>
  );
}

function MiniButton({ children, onClick, disabled }: { children: React.ReactNode; onClick?: () => void; disabled?: boolean }) {
  return (
    <Button size="sm" variant="outline" className="h-7 px-2 text-xs" onClick={onClick} disabled={disabled}>
      {children}
    </Button>
  );
}

function LineNumberedEditor({
  value,
  onChange,
  onDrop,
  textareaRef,
}: {
  value: string;
  onChange: (value: string) => void;
  onDrop: (event: React.DragEvent<HTMLTextAreaElement>) => void;
  textareaRef: React.MutableRefObject<HTMLTextAreaElement | null>;
}) {
  const lines = Math.max(1, value.split("\n").length);
  const numbers = Array.from({ length: lines }, (_, index) => index + 1).join("\n");
  return (
    <div className="min-h-0 flex-1 overflow-hidden rounded-md border border-primary/30 bg-background/95">
      <div className="grid h-full grid-cols-[3.5rem_1fr]">
        <pre className="select-none overflow-hidden border-r border-border bg-muted/40 px-2 py-2 text-right font-mono text-xs leading-5 text-muted-foreground">
          {numbers}
        </pre>
        <Textarea
          ref={textareaRef}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; }}
          onDrop={onDrop}
          className="h-full min-h-0 resize-none rounded-none border-0 bg-[linear-gradient(to_right,transparent_0,transparent_calc(2ch-1px),hsl(var(--border)/0.22)_calc(2ch-1px),hsl(var(--border)/0.22)_2ch)] bg-[length:4ch_100%] font-mono text-xs leading-5 focus-visible:ring-0"
          spellCheck={false}
        />
      </div>
    </div>
  );
}

function WindowFrame({
  win,
  active,
  children,
  onFocus,
  onClose,
  onMinimize,
  onMaximize,
  onStartDrag,
  onStartResize,
}: {
  win: FloatingWindowState;
  active: boolean;
  children: React.ReactNode;
  onFocus: (id: string) => void;
  onClose: (id: string) => void;
  onMinimize: (id: string) => void;
  onMaximize: (id: string) => void;
  onStartDrag: (event: React.PointerEvent, id: string) => void;
  onStartResize: (event: React.PointerEvent, id: string) => void;
}) {
  if (!win.open || win.minimized) return null;
  const Icon = PANEL_ICONS[win.id] || PanelRightOpen;
  const vbPanels = new Set(["toolbox", "properties", "form_designer", "database_builder", "blockforge"]);
  const badge = vbPanels.has(win.id) ? "VB6" : win.id === "editor" ? "CODE" : "VSC";
  const style = win.maximized
    ? { left: 56, top: 40, width: "calc(100% - 72px)", height: "calc(100% - 72px)", zIndex: win.z }
    : { left: win.x, top: win.y, width: win.w, height: win.h, zIndex: win.z };
  return (
    <div
      className={cn(
        "absolute overflow-hidden rounded-lg border bg-[#0b1020]/95 shadow-2xl shadow-black/40 backdrop-blur",
        active ? "border-cyan-400/80 ring-1 ring-cyan-400/30" : "border-slate-700/80",
      )}
      style={style}
      onPointerDown={() => onFocus(win.id)}
    >
      <div
        className="flex h-9 cursor-move select-none items-center justify-between border-b border-slate-700 bg-[linear-gradient(180deg,rgba(30,41,59,0.95),rgba(15,23,42,0.95))] px-2"
        onPointerDown={(event) => onStartDrag(event, win.id)}
      >
        <div className="flex min-w-0 items-center gap-2">
          <Icon className="h-4 w-4 text-cyan-300" />
          <span className="truncate text-xs font-semibold uppercase tracking-wide">{win.title}</span>
          <Badge variant="outline" className="h-5 border-cyan-500/40 px-1.5 text-[10px] text-cyan-100">{badge}</Badge>
        </div>
        <div className="flex items-center gap-1">
          <Button size="icon" variant="ghost" className="h-6 w-6" onPointerDown={(e) => e.stopPropagation()} onClick={() => onMinimize(win.id)}>
            <Minimize2 className="h-3.5 w-3.5" />
          </Button>
          <Button size="icon" variant="ghost" className="h-6 w-6" onPointerDown={(e) => e.stopPropagation()} onClick={() => onMaximize(win.id)}>
            <Maximize2 className="h-3.5 w-3.5" />
          </Button>
          <Button size="icon" variant="ghost" className="h-6 w-6" onPointerDown={(e) => e.stopPropagation()} onClick={() => onClose(win.id)}>
            <X className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>
      <div className="h-[calc(100%-2.25rem)] overflow-hidden bg-[#050814]/80 p-3">{children}</div>
      {!win.maximized ? (
        <div
          className="absolute bottom-0 right-0 h-5 w-5 cursor-se-resize border-b-2 border-r-2 border-primary/60"
          onPointerDown={(event) => onStartResize(event, win.id)}
        />
      ) : null}
    </div>
  );
}

// Agent Forge V1 — visual composition over existing governed NAILDE/Terminal contracts.
// UI shapes and animations never imply a passport was issued or an agent launched.
type ForgeKind = "agent" | "harness" | "mission" | "research" | "governance" | "capsule" | "return" | "compare" | "output" | "memory" | "sensor";
type ForgeNode = { id: string; kind: ForgeKind; label: string; x: number; y: number };
type ForgeEdge = { source: string; target: string };
const FORGE_STEPS: { kind: ForgeKind; label: string; x: number; y: number }[] = [
  { kind: "agent", label: "SMAGENT", x: 78, y: 94 },
  { kind: "harness", label: "Harness", x: 250, y: 94 },
  { kind: "mission", label: "Mission", x: 422, y: 94 },
  { kind: "research", label: "Research", x: 594, y: 94 },
  { kind: "governance", label: "Governance", x: 768, y: 94 },
  { kind: "capsule", label: "SEALED SPHERE", x: 768, y: 290 },
  { kind: "return", label: "Return", x: 594, y: 290 },
  { kind: "compare", label: "Compare", x: 422, y: 290 },
  { kind: "output", label: "Output", x: 250, y: 290 },
];
const forgeInitialNodes = (): ForgeNode[] => FORGE_STEPS.map((n) => ({ ...n, id: n.kind }));
const forgeInitialEdges = (): ForgeEdge[] => FORGE_STEPS.slice(1).map((n, i) => ({ source: FORGE_STEPS[i].kind, target: n.kind }));
const FORGE_FILL: Record<ForgeKind, string> = {
  agent: "#16c7df", harness: "#537cea", mission: "#f5ab40", research: "#a57afa",
  governance: "#27c98c", capsule: "#19d2e7", return: "#f4bd58", compare: "#b484ef",
  output: "#4ade80", memory: "#38bdf8", sensor: "#f472b6",
};
function ForgeGlyph({ kind }: { kind: ForgeKind }) {
  const fill = FORGE_FILL[kind];
  const poly: Partial<Record<ForgeKind, string>> = {
    agent: "50,4 62,34 96,35 69,55 79,91 50,70 21,91 31,55 4,35 38,34",
    mission: "50,10 94,88 6,88", research: "26,8 74,8 96,50 74,92 26,92 4,50",
    governance: "50,4 96,50 50,96 4,50", return: "50,4 96,40 78,93 22,93 4,40",
    compare: "34,5 66,5 95,34 95,66 66,95 34,95 5,66 5,34",
    sensor: "28,8 96,8 72,92 4,92",
  };
  return <svg viewBox="0 0 100 100" className={kind === "capsule" ? "h-24 w-24" : "h-16 w-16"} aria-hidden="true">
    {kind === "capsule" ? <><circle cx="50" cy="50" r="45" fill={fill} fillOpacity=".12" stroke={fill} strokeWidth="3"/><ellipse cx="50" cy="50" rx="22" ry="45" fill="none" stroke={fill} strokeOpacity=".55"/><path d="M5 50h90" stroke={fill} strokeOpacity=".65"/></> :
      poly[kind] ? <polygon points={poly[kind]} fill={fill} fillOpacity=".16" stroke={fill} strokeWidth="3"/> :
      kind === "harness" ? <rect x="8" y="8" width="84" height="84" rx="7" fill={fill} fillOpacity=".15" stroke={fill} strokeWidth="3"/> :
      <circle cx="50" cy="50" r="43" fill={fill} fillOpacity=".16" stroke={fill} strokeWidth="3"/>}
    {kind === "agent" ? <><circle cx="50" cy="51" r="9" fill={fill}/><path d="M75 74l7 3v7l-7 5-7-5v-7z" stroke="#fff" fill="#0e2538" strokeWidth="2"/></> : null}
    {kind === "governance" ? <path d="M33 51l12 12 24-28" fill="none" stroke={fill} strokeWidth="5"/> : null}
  </svg>;
}

function AgentForgePanel({ workspaceId, defaultObjective, createWorkspace, onLog }: {
  workspaceId: string; defaultObjective: string; createWorkspace: () => void; onLog: (level: string, text: string) => void;
}) {
  const [nodes, setNodes] = useState<ForgeNode[]>(forgeInitialNodes);
  const [edges, setEdges] = useState<ForgeEdge[]>(forgeInitialEdges);
  const [objective, setObjective] = useState(defaultObjective);
  const [destination, setDestination] = useState("local");
  const [selected, setSelected] = useState("");
  const [connecting, setConnecting] = useState("");
  const [sealed, setSealed] = useState<any>(null);
  const [inspected, setInspected] = useState<any>(null);
  const [working, setWorking] = useState(false);
  const [message, setMessage] = useState("Compose blocks, then seal the sandbox mission capsule.");
  const [terminalTask, setTerminalTask] = useState("");
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const approvedGraphHash = useRef("");
  const previousObjective = useRef(defaultObjective);
  useEffect(() => {
    if (defaultObjective.trim() && defaultObjective !== previousObjective.current) {
      setObjective(defaultObjective.trim());
      setSealed(null); setInspected(null); setTerminalTask(""); approvedGraphHash.current = "";
    }
    previousObjective.current = defaultObjective;
  }, [defaultObjective]);
  const touch = useCallback(() => {
    setSealed(null); setInspected(null); setTerminalTask(""); approvedGraphHash.current = "";
  }, []);
  const addBlock = (kind: ForgeKind) => {
    const count = nodes.filter((n) => n.kind === kind).length;
    if (nodes.length >= 32) return;
    const id = `${kind}_${Date.now().toString(36)}`;
    setNodes((prev) => [...prev, { id, kind, label: `${kind.toUpperCase()}${count ? ` ${count + 1}` : ""}`, x: 140 + (prev.length % 6) * 110, y: 175 }]);
    setSelected(id); touch();
  };
  const selectBlock = (id: string) => {
    if (connecting && connecting !== id) {
      if (!edges.some((e) => e.source === connecting && e.target === id)) {
        setEdges((prev) => [...prev, { source: connecting, target: id }]); touch();
      }
      setConnecting("");
    }
    setSelected(id);
  };
  const moveNode = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const id = event.dataTransfer.getData("application/x-sarah-forge-node");
    const bounds = canvasRef.current?.getBoundingClientRect();
    if (!id || !bounds) return;
    const x = Math.round(Math.max(65, Math.min(815, (event.clientX - bounds.left) * (920 / bounds.width))));
    const y = Math.round(Math.max(75, Math.min(310, (event.clientY - bounds.top) * (400 / bounds.height))));
    setNodes((prev) => prev.map((n) => n.id === id ? { ...n, x, y } : n));
  };
  const runCommand = async (command: "forge.seal" | "forge.status" | "forge.evaluate", params: Record<string, unknown> = {}) => {
    const result: any = await api.nailde.command({ command, workspace_id: workspaceId,
      args: { workspace_id: workspaceId, objective, destination,
        graph: { nodes: nodes.map(({ id, kind, label, x, y }) => ({ id, kind, label, x, y })), edges }, ...params } });
    if (!result?.ok) throw new Error(String(result?.reason || result?.error || "forge_command_blocked"));
    return result;
  };
  const seal = async () => {
    if (!workspaceId) { setMessage("Create a NAILDE sandbox workspace before sealing."); return; }
    setWorking(true);
    try {
      const result = await runCommand("forge.seal");
      setSealed(result.capsule); setInspected(result.capsule?.inspection);
      approvedGraphHash.current = String(result.capsule?.hash || "");
      setMessage("Sealed in NAILDE sandbox. Passport issuance and external launch have NOT occurred.");
      onLog("info", "Agent Forge graph sealed with Ledger receipt; launch not authorized.");
    } catch (err) { setMessage(String(err)); onLog("error", `Agent Forge seal blocked: ${String(err)}`); }
    finally { setWorking(false); }
  };
  const evaluate = async (count: number) => {
    if (!sealed || !workspaceId) return;
    setWorking(true);
    try {
      let next: any = null;
      const remaining = Math.min(count, 10 - (Array.isArray(sealed.trials) ? sealed.trials.length : 0));
      for (let index = 0; index < remaining; index++) {
        const variant = trialRows.length + index + 1;
        // Explicitly differentiated bounded policy candidates, not invented test results.
        const candidate = { source_budget: variant, review_depth: Math.min(5, Math.ceil(variant / 2)), local_fallback: true };
        next = await runCommand("forge.evaluate", { candidate });
        setSealed(next.capsule); setInspected(next.trial?.inspection);
        setMessage(`Structural evaluation ${next.capsule.trials.length}/10 recorded. No live agent execution.`);
      }
      if (!next && remaining === 0) setMessage("Trial cap reached (10). Seal a revised graph in a new evaluation series.");
      else onLog("info", `${remaining} bounded Agent Forge structural evaluation(s) recorded.`);
    } catch (err) { setMessage(String(err)); onLog("error", `Forge evaluation error: ${String(err)}`); }
    finally { setWorking(false); }
  };
  const loadCapsule = async () => {
    if (!workspaceId) { setMessage("Create or select a NAILDE workspace first."); return; }
    setWorking(true);
    try {
      const result = await runCommand("forge.status");
      const capsule = result.capsule;
      const graph = capsule?.graph;
      if (!graph || !Array.isArray(graph.nodes) || !Array.isArray(graph.edges)) throw new Error("Saved graph missing");
      setNodes(graph.nodes.map((n: ForgeNode) => ({...n, x: Number(n.x ?? 400), y: Number(n.y ?? 180)})));
      setEdges(graph.edges); setObjective(String(graph.objective || ""));
      setDestination(String(graph.destination || "local"));
      setSealed(capsule); setInspected(capsule.inspection);
      approvedGraphHash.current = String(capsule.hash || "");
      setMessage("Saved mission capsule loaded from the NAILDE sandbox. No launch occurred.");
    } catch (err) { setMessage(`No valid saved capsule: ${String(err)}`); }
    finally { setWorking(false); }
  };

  const prepareTerminal = async () => {
    if (!sealed || !workspaceId || !approvedGraphHash.current) return;
    setWorking(true);
    try {
      const mission: any = await api.nailde.agentMission({ workspace_id: workspaceId, goal: objective,
        mission_type: "agent_forge_review", target_files: ["sandbox/forge/mission.json"] });
      if (!mission?.ok) throw new Error(String(mission?.reason || "NAILDE mission proposal failed"));
      const reply: any = await api.terminal.agent({ task: `/agent inspect ${objective}`,
        source: "nailde_agent_forge", workspace_id: workspaceId, graph_hash: approvedGraphHash.current,
        passport_required: true, compare_required: true, session_id: `forge_${workspaceId}` });
      setTerminalTask(String(reply?.task_spine?.task_id || reply?.task_id || ""));
      setMessage(reply?.blocked ? `Terminal Bay blocked: ${String(reply.reason || "governance")}` :
        "Mission proposed to Terminal Bay for inspection. No passport issued or external agent launched.");
      onLog(reply?.blocked ? "warn" : "info", "Agent Forge handed a non-executing proposal to Terminal Bay.");
    } catch (err) { setMessage(`Terminal handoff failed: ${String(err)}`); onLog("error", `Forge Terminal handoff failed: ${String(err)}`); }
    finally { setWorking(false); }
  };
  const trialRows = Array.isArray(sealed?.trials) ? sealed.trials : [];
  const sendToChat = () => {
    const draft = ["Review this governed SMAgent Forge mission proposal. No agent launched.",
      `Objective: ${objective}`, `Destination: ${destination}`,
      `Capsule: ${sealed?.hash || "not sealed"}`,
      `Structural evaluations: ${trialRows.length}/10`,
      `Average structural score: ${sealed?.average_structural_score_percent ?? "unknown"}%`,
      `Preferred trial: ${sealed?.preferred_trial ?? "none qualified"}`,
      "These are static contract results, NOT measured field success rates. Advise on next verification steps."].join("\n");
    try { window.sessionStorage.setItem("sarah:chat-pending-draft", draft); } catch { /* optional */ }
    window.dispatchEvent(new CustomEvent("sarah:chat-draft", { detail: { draft } }));
    useNavigationStore.getState().setCurrentScreen("chat");
    setMessage("Forge report staged as a Chat draft. Operator must review and send it.");
  };
  const best = trialRows.length ? Math.max(...trialRows.map((t: any) => Number(t.inspection?.structural_score_percent || 0))) : null;
  const selectedNode = nodes.find((n) => n.id === selected);
  return <div className="flex h-full min-h-0 flex-col gap-2 text-xs">
    <style>{`@keyframes sarahForgeFlow {to{stroke-dashoffset:-24}} .sarah-forge-flow{animation:sarahForgeFlow 1.5s linear infinite} @media(prefers-reduced-motion:reduce){.sarah-forge-flow{animation:none}}`}</style>
    <div className="flex flex-wrap items-center gap-2 rounded-md border border-cyan-500/30 bg-cyan-950/20 p-2">
      <span className="font-semibold tracking-wide text-cyan-200">SMAGENT FORGE</span>
      <span className="text-slate-400">NAILDE × TERMINAL × CHAT</span>
      <span className="ml-auto text-[10px] text-amber-200">SANDBOX / NO AUTO-LAUNCH</span>
    </div>
    <div className="flex flex-wrap items-center gap-2">
      <Input aria-label="Forge objective" value={objective} onChange={(e) => {setObjective(e.target.value); touch();}} className="h-8 min-w-[230px] flex-1" placeholder="Mission objective" />
      <select aria-label="Forge destination" value={destination} onChange={(e) => {setDestination(e.target.value); touch();}} className="h-8 rounded border border-slate-600 bg-slate-900 px-2">
        <option value="local">Local evidence</option><option value="approved_web_proposal">Web access proposal</option>
      </select>
      {!workspaceId ? <MiniButton onClick={createWorkspace}>Create Workspace</MiniButton> : <span className="truncate text-[10px] text-slate-400">{workspaceId}</span>}
    </div>
    <div className="flex flex-wrap gap-1">
      {(["memory", "sensor"] as ForgeKind[]).map((kind) =>
        <button key={kind} className="rounded border border-slate-600 bg-slate-800 px-2 py-1 hover:border-cyan-400" onClick={() => addBlock(kind)}>+ {kind}</button>)}
      <button className="rounded border border-slate-600 px-2 py-1 disabled:opacity-40" disabled={!selected} onClick={() => setConnecting(selected)}>Connect from selected</button>
      <button className="rounded border border-slate-600 px-2 py-1 disabled:opacity-40" disabled={!selectedNode || FORGE_STEPS.some((n) => n.kind === selectedNode.kind && n.kind !== "memory" && n.kind !== "sensor")} onClick={() => {
        setNodes((prev) => prev.filter((n) => n.id !== selected)); setEdges((prev) => prev.filter((e) => e.source !== selected && e.target !== selected)); setSelected(""); touch();
      }}>Remove optional</button>
      {connecting ? <span className="text-cyan-300">Select destination block for {connecting}</span> : null}
    </div>
    <div ref={canvasRef} className="relative min-h-[340px] flex-1 overflow-hidden rounded-lg border border-slate-700 bg-[#050c17]" onDragOver={(e) => e.preventDefault()} onDrop={moveNode}>
      <div className="pointer-events-none absolute inset-0 opacity-30" style={{backgroundImage:"radial-gradient(#28647d 1px, transparent 1px)",backgroundSize:"20px 20px"}}/>
      <svg viewBox="0 0 920 400" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full" aria-label="Forge block connections">
        <defs><marker id="forgeArrow" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="none" stroke="#38bdf8" strokeWidth="1.3"/></marker></defs>
        {edges.map((edge) => {
          const a = nodes.find((n) => n.id === edge.source), b = nodes.find((n) => n.id === edge.target);
          if (!a || !b) return null;
          return <line key={`${edge.source}-${edge.target}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#38bdf8" strokeOpacity=".8" strokeWidth="2" strokeDasharray="7 6" markerEnd="url(#forgeArrow)" className={working ? "sarah-forge-flow" : undefined}/>;
        })}
      </svg>
      {nodes.map((node) => <button draggable onDragStart={(e) => e.dataTransfer.setData("application/x-sarah-forge-node", node.id)}
        onClick={() => selectBlock(node.id)} key={node.id} title={`Drag to reposition · ${node.kind}`}
        className={cn("absolute flex w-[112px] -translate-x-1/2 -translate-y-1/2 flex-col items-center gap-1 rounded-lg border px-1 py-1 backdrop-blur-sm transition-shadow", selected === node.id ? "border-cyan-300 bg-slate-800/80 shadow-[0_0_20px_#0e7490]" : "border-transparent bg-slate-900/40 hover:border-cyan-500/60")}
        style={{left:`${100*node.x/920}%`,top:`${100*node.y/400}%`}}>
        <ForgeGlyph kind={node.kind}/><span className="max-w-full truncate font-semibold tracking-wide text-slate-100">{node.label}</span>
        {node.kind === "agent" ? <span className="text-[9px] text-amber-300">passport: pending</span> : null}
      </button>)}
    </div>
    <div className="flex flex-wrap gap-2">
      <Button size="sm" variant="outline" disabled={working || !workspaceId} onClick={loadCapsule}>Load Capsule</Button>
      <Button size="sm" disabled={working || !workspaceId || !objective.trim()} onClick={seal}><ShieldCheck className="mr-1 h-4 w-4"/>Seal Sphere</Button>
      <Button size="sm" variant="outline" disabled={working || !sealed || trialRows.length >= 10} onClick={() => void evaluate(1)}>Evaluate 1</Button>
      <Button size="sm" variant="outline" disabled={working || !sealed || trialRows.length >= 10} onClick={() => void evaluate(10)}>{working ? "Evaluating..." : "Evaluate up to 10"}</Button>
      <Button size="sm" variant="outline" disabled={working || !sealed} onClick={prepareTerminal}><Terminal className="mr-1 h-4 w-4"/>Terminal Proposal</Button>
      <Button size="sm" variant="outline" disabled={working || !sealed} onClick={sendToChat}><Bot className="mr-1 h-4 w-4"/>Review in Chat</Button>
    </div>
    <div className="grid grid-cols-3 gap-2 rounded-md border border-slate-700 p-2 text-center">
      <div><div className="text-slate-400">Capsule</div><div className="font-semibold">{sealed ? "SEALED" : "DRAFT"}</div></div>
      <div><div className="text-slate-400">Structural trials</div><div className="font-semibold">{trialRows.length}/10</div></div>
      <div><div className="text-slate-400">Best qualified score</div><div className="font-semibold">{sealed?.preferred_trial ? `${best}% · #${sealed.preferred_trial}` : "not qualified"}</div></div>
    </div>
    {trialRows.length > 0 ? <div className="flex flex-wrap items-center gap-1" aria-label="Trial results">{trialRows.map((t: any) => <span key={t.index} title={`Sources ${t.candidate?.source_budget ?? "?"}, review depth ${t.candidate?.review_depth ?? "?"}`} className={cn("rounded px-2 py-1", t.inspection?.qualified ? "bg-emerald-950/50 text-emerald-200" : "bg-amber-950/50 text-amber-200")}>#{t.index} {t.inspection?.structural_score_percent}%</span>)}</div> : null}
    <div role="status" className="rounded border border-slate-700 bg-slate-900/70 p-2 text-slate-300">{message}{terminalTask ? ` · Terminal task: ${terminalTask}` : ""}</div>
    <div className="text-[10px] text-slate-400">Percentages measure deterministic structural checks, not empirical mission success. Each trial changes bounded evaluation parameters but does not perform real-world execution. No external execution or successful return validation is claimed.</div>
  </div>;
}

const BRIDGE_TOOL_NAMES: Record<string, string> = { nailde: "NAILDE native", vscode: "VS Code", visual_studio: "Visual Studio / Build Tools", powershell: "PowerShell", git: "Git", python: "Python", node: "Node.js", dotnet: ".NET SDK" };
function DevelopmentToolsPanel({ workspaceId, onLog }: { workspaceId: string; onLog: (level: string, text: string) => void }) {
  const [catalog, setCatalog] = useState<any>(null);
  const [items, setItems] = useState<any[]>([]);
  const [token, setToken] = useState("");
  const [target, setTarget] = useState("vscode");
  const [objective, setObjective] = useState("");
  const [evidence, setEvidence] = useState("");
  const [selected, setSelected] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("Discover tools on demand. No external process starts automatically.");
  const call = async (command: string, args: Record<string, unknown> = {}) => {
    const base = new URL(getApiBase(), window.location.origin);
    const allowed = (u: URL) => ["127.0.0.1", "[::1]", "localhost"].includes(u.hostname) && ["http:", "https:"].includes(u.protocol) && !u.username && !u.password;
    if (!allowed(base) || !allowed(new URL(window.location.origin)) || base.pathname !== "/" || base.search || base.hash) throw new Error("Development exchange is available only from a local NAILDE UI and API.");
    if (command !== "bridge.tools" && (token.length < 32 || token.length > 512 || /[^\x21-\x7e]/.test(token))) throw new Error("Enter the local bridge token first.");
    const result = await apiFetch<any>("/api/nailde/command", {method: "POST", redirect: "error", headers: command === "bridge.tools" ? {} : {"X-Sarah-NAILDE-Token": token}, body: JSON.stringify({command, args})});
    if (result?.ok !== true || result?.execution_authority !== false || result?.schema !== "SarahMemory.nailde.development_bridge.v1") throw new Error(String(result?.error || "Bridge response not verified"));
    return result;
  };
  const run = async (command: string, args: Record<string, unknown> = {}) => {
    setBusy(true);
    try {
      const result = await call(command, args);
      if (command === "bridge.tools") setCatalog(result);
      else if (command === "bridge.list") setItems(Array.isArray(result.items) ? result.items : []);
      else {
        setItems(prev => [...prev.filter(i => i.id !== result.item.id), result.item]);
        setObjective(""); setEvidence("");
        onLog("info", `Development bridge: ${result.item.status} · ${result.item.receipt_id}`);
      }
      setMessage(command === "bridge.tools" ? "Discovery complete; adapter availability is not execution proof." : "Exchange complete. Evidence is unverified; no execution authority.");
    } catch (err) { setMessage(String(err)); }
    finally { setBusy(false); }
  };
  const pending = items.find(i => i.id === selected && i.status === "proposal_only");
  return <div className="flex h-full min-h-0 flex-col gap-3 overflow-auto p-1 text-sm">
    <div className="flex flex-wrap items-center gap-2"><Button disabled={busy} size="sm" onClick={() => void run("bridge.tools")}>Discover tools</Button><span className="text-xs text-muted-foreground">Optional IDEs · API host only</span></div>
    {catalog && <div className="grid gap-2 sm:grid-cols-2">{(catalog.tools || []).map((tool: any) => <div key={tool.id} className="rounded border border-border p-2"><div className="font-medium">{BRIDGE_TOOL_NAMES[tool.id] || tool.id}</div><div className="text-xs text-muted-foreground">{tool.available ? "Detected" : "Not detected"} · {tool.adapter === "native" ? "Built in" : tool.adapter === "proposal_bridge" ? "Optional bridge" : "Discovery only"}</div></div>)}</div>}
    <div className="space-y-2 rounded border border-border p-3">
      <div className="font-semibold">Local development exchange</div>
      <p className="text-xs text-muted-foreground">Authenticated, temporary proposal mailbox. No source upload, auto-launch, remote control or shell execution. Use the same token in your external adapter; never paste secrets into objectives or evidence.</p>
      <label className="block text-xs">Bridge token<Input type="password" autoComplete="off" maxLength={512} value={token} onChange={e => {setToken(e.target.value); setItems([]); setSelected("");}} placeholder="Local bridge token (not saved)" /></label>
      <label className="block text-xs">Destination<select className="block w-full rounded border border-border bg-background p-2" value={target} onChange={e => setTarget(e.target.value)}>{["vscode", "visual_studio", "powershell"].map(id => <option key={id} value={id}>{BRIDGE_TOOL_NAMES[id]}</option>)}</select></label>
      <Textarea aria-label="Handoff objective" maxLength={1200} value={objective} onChange={e => setObjective(e.target.value)} placeholder="Describe a proposed review or task. Do not include credentials." />
      <div className="flex flex-wrap gap-2"><Button size="sm" disabled={busy || !objective.trim() || token.length < 32} onClick={() => void run("bridge.submit", {source:"nailde", target, objective, workspace_id:workspaceId})}>Queue proposal</Button><Button size="sm" variant="outline" disabled={busy || token.length < 32} onClick={() => void run("bridge.list")}>Refresh exchange</Button></div>
    </div>
    <div className="space-y-2">{items.map(i => <button key={i.id} onClick={() => {setSelected(i.id);setEvidence("");}} className={cn("block w-full rounded border border-border p-2 text-left", selected === i.id && "border-primary")}><div className="font-medium">{BRIDGE_TOOL_NAMES[i.source]} → {BRIDGE_TOOL_NAMES[i.target]} · {i.status}</div><div className="whitespace-pre-wrap break-words text-xs">{i.objective}</div>{i.evidence && <div className="mt-1 whitespace-pre-wrap break-words text-xs text-muted-foreground">Unverified return: {i.evidence}</div>}<div className="text-[10px] text-muted-foreground">{i.receipt_id}</div></button>)}</div>
    {pending && <div className="space-y-2">{pending.target === "nailde" && <><Textarea maxLength={4000} value={evidence} onChange={e => setEvidence(e.target.value)} placeholder="Operator-reviewed evidence (not execution approval)"/><Button size="sm" disabled={busy || !evidence.trim()} onClick={() => void run("bridge.return", {source:"nailde", id:pending.id, evidence})}>Return evidence</Button></>} <Button size="sm" variant="outline" disabled={busy} onClick={() => void run("bridge.dismiss", {source:"nailde", id:pending.id})}>Dismiss proposal</Button></div>}
    <div role="status" className="text-xs text-muted-foreground">{message}</div>
  </div>;
}

// Launch only the existing passported Terminal health adapter. No generic command
// construction from objectives, bridge messages, or AI-generated content.
function terminalHealthLaunchPayload(workspaceId: string, healthUrl: string) {
  return { task: "/agent launch", skill_id: "api.local.health_check", backend: "local_terminal_agent",
    allowed_sources: [healthUrl], allowed_methods: ["GET"], passport_required: true,
    compare_required: true, auto_consume_passport: true, confirmed: true,
    workspace_id: workspaceId, session_id: `nailde_health_${workspaceId}`, caller: "NAILDE.operator",
    execution_authority: false };
}
function terminalHealthVerified(packet: any): boolean {
  const a = packet?.adapter_execution;
  const s = packet?.agent_status;
  return packet?.ok === true && packet?.blocked === false && packet?.execution_authority === false &&
    s?.agent_firewall_available === true && s?.task_verdict?.verdict === "ALLOW" &&
    s?.launch_gate?.passport_verified === true && a?.ok === true && a?.adapter_result?.ok === true &&
    a?.adapter_result?.adapter === "passported_local_get_v1" && a?.compare_result?.accepted === true &&
    Array.isArray(a?.receipt_ids) && a.receipt_ids.length > 0 && s?.managed_passport_close?.ok === true;
}
function GovernedAgentLaunchPanel({ workspaceId, onLog, onPlan }: {
  workspaceId: string; onLog: (level: string, text: string) => void; onPlan: () => void;
}) {
  const [approval, setApproval] = useState(false);
  const [working, setWorking] = useState(false);
  const [message, setMessage] = useState("Choose a mission. No launch occurs automatically.");
  const inFlight = useRef(false);
  useEffect(() => { setApproval(false); setMessage("Choose a mission. No launch occurs automatically."); }, [workspaceId]);
  const launch = async () => {
    if (!approval || !workspaceId || inFlight.current) return;
    setApproval(false); inFlight.current = true; setWorking(true);
    try {
      const base = new URL(getApiBase(), window.location.origin);
      const origin = new URL(window.location.origin);
      const local = (u: URL) => ["127.0.0.1", "[::1]"].includes(u.hostname) && !u.username && !u.password;
      if (!local(base) || !local(origin) || base.protocol !== "http:" || !["http:", "https:"].includes(origin.protocol) || base.pathname !== "/" || base.search || base.hash) throw new Error("Launch requires a numeric loopback HTTP API and local UI.");
      const packet = await apiFetch<any>("/api/terminal/agent", {method:"POST", redirect:"error", timeoutMs:30000,
        allowStatuses:[400,403,409,423,500,501,503], body:JSON.stringify(terminalHealthLaunchPayload(workspaceId, `${base.origin}/api/health`))});
      const verified = terminalHealthVerified(packet);
      const detail = verified ? "Verified local agent result returned; Compare accepted and managed passport closed." :
        `No verified completion. ${String(packet?.reason || packet?.error || "Review Terminal Bay evidence and passport policy.").slice(0,240)}`;
      setMessage(detail); onLog(verified ? "info" : "warn", detail);
      if (verified) onLog("info", `Terminal receipts: ${packet.adapter_execution.receipt_ids.map((id: unknown)=>String(id).slice(0,100)).slice(0,8).join(", ")}`);
    } catch (err) { setMessage(`Launch outcome unverified: ${String(err).slice(0,240)}. Inspect Terminal Bay before retrying.`); }
    finally { inFlight.current=false; setWorking(false); }
  };
  const openTerminal = () => {
    const nav = useNavigationStore.getState();
    nav.setActiveDesktopApp("terminal"); nav.setCurrentScreen("terminal");
  };
  return <div className="flex h-full flex-col gap-3 overflow-auto p-1 text-sm">
    <div className="font-semibold">Agent missions</div>
    <div className="flex flex-wrap gap-2"><MiniButton onClick={onPlan} disabled={working || !workspaceId}>Prepare coding mission</MiniButton><MiniButton onClick={openTerminal} disabled={working}>Open Terminal Bay</MiniButton></div>
    <section className="space-y-2 rounded border border-border p-3">
      <div className="font-medium">Launch local health agent</div>
      <p className="text-xs text-muted-foreground">One read-only GET to the local health API. Terminal owns launch, AgentFirewall and TrustRegistry verify the passport, and Compare and Ledger verify the return. Requires existing developer mode and managed-passport policy; these settings are never changed here.</p>
      {!approval ? <Button size="sm" onClick={()=>setApproval(true)} disabled={working || !workspaceId}>Review launch</Button> : <div className="space-y-2"><p className="text-xs">Approve one local health mission through Terminal and AgentFirewall? No shell, file writes or external network access.</p><div className="flex gap-2"><Button size="sm" onClick={()=>void launch()} disabled={working}>Approve and launch</Button><MiniButton onClick={()=>setApproval(false)}>Cancel</MiniButton></div></div>}
    </section>
    <div role="status" className="text-xs text-muted-foreground">{working ? "Awaiting Terminal evidence…" : message}</div>
    <p className="text-xs text-muted-foreground">Other agent missions and manual passports remain managed in Terminal Bay. No automatic launch, no execution through the development exchange.</p>
  </div>;
}

export default function NAILDEScreen() {
  const [status, setStatus] = useState<any>(null);
  const [sdk, setSdk] = useState<any>(null);
  const [environment, setEnvironment] = useState<any>(null);
  const [toolbox, setToolbox] = useState<any>(null);
  const [toolboxSearch, setToolboxSearch] = useState("");
  const [workspaceId, setWorkspaceId] = useState("");
  const [goal, setGoal] = useState(DEFAULT_TOP_PROMPT);
  const [prompt, setPrompt] = useState(DEFAULT_DETAILS_PROMPT);
  const [filePath, setFilePath] = useState("sandbox/README.md");
  const editorRevision = useRef<{ workspace: string; path: string; sha256: string } | null>(null);
  const editorLoadSequence = useRef(0);
  const [editorText, setEditorText] = useState("# NAILDE Sandbox\n\nCreate or load a sandbox file to edit here.\n");
  useEffect(() => { editorLoadSequence.current++; editorRevision.current = null; }, [workspaceId]);
  const [battlePlan, setBattlePlan] = useState("Requirements:\n- Natural language coding\n- AI-agent code proposals\n- Floating adjustable panels\n- Sandbox-only writes\n- Validation before staging\n- No production tensor/global weight edits\n");
  const [terminalText, setTerminalText] = useState("NAILDE governed terminal-output panel. Shell authority is false.\n");
  const [outputText, setOutputText] = useState("NAILDE output stream ready.\n");
  const [validationText, setValidationText] = useState("Validation not run.\n");
  const [filesystemText, setFilesystemText] = useState("Filesystem map not loaded.\n");
  const [problemsText, setProblemsText] = useState("No problems collected yet.\n");
  const [settingsText, setSettingsText] = useState("NAILDE settings not loaded.\n");
  const [githubRepo, setGithubRepo] = useState("");
  const [githubBranch, setGithubBranch] = useState("main");
  const [githubOperation, setGithubOperation] = useState("status");
  const [searchQuery, setSearchQuery] = useState("");
  const [searchText, setSearchText] = useState("Search not run.\n");
  const [diffText, setDiffText] = useState("Diff not generated.\n");
  const [propertiesText, setPropertiesText] = useState("Select a panel/file/block to view editable properties.\n");
  const [files, setFiles] = useState<FileRow[]>([]);
  const [windows, setWindows] = useState<WindowsMap>(DEFAULT_WINDOWS);
  const [activeWindow, setActiveWindow] = useState("editor");
  const [activeMenu, setActiveMenu] = useState<string | null>(null);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [commandFilter, setCommandFilter] = useState("");
  const [busy, setBusy] = useState(false);
  const [logs, setLogs] = useState<LogEntry[]>([{ ts: nowIso(), level: "info", text: "NAILDE Workbench initialized." }]);
  const [projectSeedHash, setProjectSeedHash] = useState("");
  const [lastTopPrompt, setLastTopPrompt] = useState(DEFAULT_TOP_PROMPT);
  const [workspaceDecision, setWorkspaceDecision] = useState<any | null>(null);
  const [postBuildPopup, setPostBuildPopup] = useState<any | null>(null);
  const [recoveryPopup, setRecoveryPopup] = useState<any | null>(null);
  const [noviceMode, setNoviceMode] = useState(true);
  const [interfaceMode, setInterfaceMode] = useState<"beginner" | "developer" | "engineering">("beginner");
  const [mainPanel, setMainPanel] = useState("editor");
  const [bottomPanel, setBottomPanel] = useState("output");
  const [showAssistant, setShowAssistant] = useState(true);
  const operationAbortRef = useRef<AbortController | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const editorRef = useRef<HTMLTextAreaElement | null>(null);

  const menus: MenuGroup[] = useMemo(() => (Array.isArray(environment?.menus) ? environment.menus : []), [environment]);
  const commands: any[] = useMemo(() => (Array.isArray(environment?.commands) ? environment.commands : []), [environment]);
  const filteredCommands = useMemo(() => {
    const q = commandFilter.trim().toLowerCase();
    if (!q) return commands.slice(0, 80);
    return commands.filter((item) => `${item.label || ""} ${item.command || ""} ${item.menu || ""}`.toLowerCase().includes(q)).slice(0, 80);
  }, [commands, commandFilter]);

  const toolboxItems = useMemo<ToolboxItem[]>(() => {
    const items: ToolboxItem[] = [];
    const direct = Array.isArray(toolbox?.items) ? toolbox.items : [];
    for (const item of direct) {
      if (item && typeof item === "object") items.push(item as ToolboxItem);
    }
    if (!items.length && Array.isArray(toolbox?.categories)) {
      for (const category of toolbox.categories) {
        const categoryId = String(category?.id || category?.label || "toolbox");
        for (const raw of category?.items || []) {
          if (typeof raw === "string") {
            items.push({ id: `${categoryId}.${raw}`, category: categoryId, label: raw, kind: "toolbox_item", code_snippet: `/* ${raw} */`, sandbox_only: true, execution_authority: false });
          } else if (raw && typeof raw === "object") {
            items.push({ category: categoryId, ...(raw as ToolboxItem) });
          }
        }
      }
    }
    const q = toolboxSearch.trim().toLowerCase();
    return items.filter((item) => {
      if (!q) return true;
      return `${item.label || ""} ${item.category || ""} ${item.kind || ""} ${item.description || ""}`.toLowerCase().includes(q);
    });
  }, [toolbox, toolboxSearch]);

  const addLog = useCallback((level: string, text: string) => {
    setLogs((prev) => [{ ts: nowIso(), level, text }, ...prev].slice(0, 200));
    setTerminalText((prev) => `[${new Date().toLocaleTimeString()}] ${level.toUpperCase()}: ${text}\n${prev}`.slice(0, 24000));
  }, []);

  const snippetForToolboxItem = useCallback((item: ToolboxItem): string => {
    const snippet = item.tsx_snippet || item.code_snippet;
    if (snippet) return String(snippet);
    if (item.form_object) return `// NAILDE form object\n${pretty(item.form_object)}`;
    if (item.block_object) return `// NAILDE block object\n${pretty(item.block_object)}`;
    return `/* NAILDE Toolbox Item: ${item.label || item.id || "unnamed"} */`;
  }, []);

  const insertSnippetAtCursor = useCallback((snippet: string, label = "Toolbox Item") => {
    const textarea = editorRef.current;
    const current = editorText;
    const insertion = `\n\n{/* NAILDE ${label} — sandbox-only insert */}\n${snippet}\n`;
    if (!textarea) {
      setEditorText((prev) => `${prev}${insertion}`);
      addLog("info", `Inserted ${label} at end of editor.`);
      return;
    }
    const start = textarea.selectionStart ?? current.length;
    const end = textarea.selectionEnd ?? current.length;
    const next = `${current.slice(0, start)}${insertion}${current.slice(end)}`;
    setEditorText(next);
    requestAnimationFrame(() => {
      try {
        textarea.focus();
        textarea.selectionStart = textarea.selectionEnd = start + insertion.length;
      } catch {
        // focus restoration is best-effort only
      }
    });
    addLog("info", `Dragged ${label} into sandbox editor.`);
  }, [addLog, editorText]);

  const handleToolboxDragStart = useCallback((event: React.DragEvent, item: ToolboxItem) => {
    const serialized = JSON.stringify(item);
    event.dataTransfer.setData(TOOLBOX_MIME, serialized);
    event.dataTransfer.setData("text/plain", snippetForToolboxItem(item));
    event.dataTransfer.effectAllowed = "copy";
  }, [snippetForToolboxItem]);

  const handleEditorDrop = useCallback((event: React.DragEvent<HTMLTextAreaElement>) => {
    const serialized = event.dataTransfer.getData(TOOLBOX_MIME);
    if (!serialized) return;
    event.preventDefault();
    try {
      const item = JSON.parse(serialized) as ToolboxItem;
      insertSnippetAtCursor(snippetForToolboxItem(item), String(item.label || item.id || "Toolbox Item"));
    } catch {
      insertSnippetAtCursor(event.dataTransfer.getData("text/plain") || "", "Toolbox Item");
    }
  }, [insertSnippetAtCursor, snippetForToolboxItem]);

  const focusWindow = useCallback((id: string) => {
    setActiveWindow(id);
    if (["output", "terminal", "validation", "problems", "receipts", "run_debug"].includes(id)) setBottomPanel(id);
    else if (id === "prompt") setShowAssistant(true);
    else if (id !== "properties" && id !== "battle_plan") setMainPanel(id);
    setWindows((prev) => {
      const maxZ = Math.max(1, ...Object.values(prev).map((w) => w.z || 1));
      const current = prev[id] || DEFAULT_WINDOWS[id];
      if (!current) return prev;
      return { ...prev, [id]: { ...current, open: true, minimized: false, z: maxZ + 1 } };
    });
  }, []);

  const openWindow = useCallback((id: string) => focusWindow(id), [focusWindow]);

  useEffect(() => {
    const acceptObjective = (value: string) => {
      const target = String(value || "").trim().slice(0, 1200);
      if (!target) return;
      setGoal(target); setPrompt(target); openWindow("blockforge");
    };
    try {
      const pending = window.sessionStorage.getItem("sarah:forge:pending-objective");
      if (pending) { window.sessionStorage.removeItem("sarah:forge:pending-objective"); acceptObjective(pending); }
    } catch { /* storage may be unavailable */ }
    const onForge = (event: Event) => acceptObjective(String((event as CustomEvent<{objective?: string}>).detail?.objective || ""));
    window.addEventListener("sarah:forge-open", onForge);
    return () => window.removeEventListener("sarah:forge-open", onForge);
  }, [openWindow]);

  const closeWindow = useCallback((id: string) => {
    setWindows((prev) => ({ ...prev, [id]: { ...prev[id], open: false } }));
  }, []);

  const minimizeWindow = useCallback((id: string) => {
    setWindows((prev) => ({ ...prev, [id]: { ...prev[id], minimized: true } }));
  }, []);

  const maximizeWindow = useCallback((id: string) => {
    setWindows((prev) => ({ ...prev, [id]: { ...prev[id], maximized: !prev[id]?.maximized, open: true, minimized: false } }));
  }, []);

  const resetLayout = useCallback(async () => {
    setWindows(DEFAULT_WINDOWS);
    try {
      await api.nailde.layout({ workspace_id: workspaceId || "__global__", action: "reset" });
    } catch {
      // local reset still works
    }
    addLog("info", "Floating layout reset.");
  }, [addLog, workspaceId]);

  const persistLayout = useCallback(async () => {
    try {
      await api.nailde.layout({ workspace_id: workspaceId || "__global__", action: "save", layout: buildLayoutPayload(windows) });
      addLog("info", "Floating layout saved to NAILDE UI state.");
    } catch (err) {
      addLog("warn", `Layout save failed: ${String(err)}`);
    }
  }, [addLog, windows, workspaceId]);

  const startDrag = useCallback((event: React.PointerEvent, id: string) => {
    const win = windows[id];
    if (!win) return;
    event.preventDefault();
    event.stopPropagation();
    focusWindow(id);
    dragRef.current = { type: "move", id, startX: event.clientX, startY: event.clientY, startWindow: { ...win } };
  }, [focusWindow, windows]);

  const startResize = useCallback((event: React.PointerEvent, id: string) => {
    const win = windows[id];
    if (!win) return;
    event.preventDefault();
    event.stopPropagation();
    focusWindow(id);
    dragRef.current = { type: "resize", id, startX: event.clientX, startY: event.clientY, startWindow: { ...win } };
  }, [focusWindow, windows]);

  useEffect(() => {
    const onMove = (event: PointerEvent) => {
      const drag = dragRef.current;
      if (!drag) return;
      const dx = event.clientX - drag.startX;
      const dy = event.clientY - drag.startY;
      setWindows((prev) => {
        const current = prev[drag.id];
        if (!current) return prev;
        if (drag.type === "move") {
          return { ...prev, [drag.id]: { ...current, x: clamp(drag.startWindow.x + dx, 0, 3600), y: clamp(drag.startWindow.y + dy, 40, 2600) } };
        }
        return { ...prev, [drag.id]: { ...current, w: clamp(drag.startWindow.w + dx, 240, 2600), h: clamp(drag.startWindow.h + dy, 180, 2000) } };
      });
    };
    const onUp = () => { dragRef.current = null; };
    globalThis.addEventListener("pointermove", onMove);
    globalThis.addEventListener("pointerup", onUp);
    return () => {
      globalThis.removeEventListener("pointermove", onMove);
      globalThis.removeEventListener("pointerup", onUp);
    };
  }, []);

  const refreshCore = useCallback(async () => {
    setBusy(true);
    try {
      const [statusPacket, sdkPacket, envPacket, toolboxPacket, fsPacket, settingsPacket] = await Promise.all([
        api.nailde.status(),
        api.nailde.sdk(),
        api.nailde.environment(),
        api.nailde.toolbox(),
        api.nailde.filesystemStatus(),
        api.nailde.settings({ action: "load" }),
      ]);
      setStatus(statusPacket);
      setSdk(sdkPacket);
      setEnvironment(envPacket);
      setToolbox(toolboxPacket);
      setFilesystemText(pretty(fsPacket).slice(0, 24000));
      setSettingsText(pretty(settingsPacket).slice(0, 24000));
      const gh = (settingsPacket as any)?.settings?.github || {};
      if (gh.repo_url) setGithubRepo(String(gh.repo_url));
      if (gh.branch) setGithubBranch(String(gh.branch));
      setOutputText(pretty({ status: statusPacket, environment: envPacket }).slice(0, 24000));
      addLog("info", "NAILDE status, SDK, environment, and toolbox refreshed.");
    } catch (err) {
      addLog("error", `Refresh failed: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }, [addLog]);

  useEffect(() => {
    refreshCore();
  }, [refreshCore]);

  const loadLayout = useCallback(async (nextWorkspaceId?: string) => {
    try {
      const packet = await api.nailde.layout({ workspace_id: nextWorkspaceId || workspaceId || "__global__", action: "load" });
      const loaded = (packet as any)?.layout?.windows;
      if (loaded && typeof loaded === "object") {
        setWindows((prev) => ({ ...prev, ...loaded }));
        addLog("info", "Floating layout loaded from backend state.");
      }
    } catch (err) {
      addLog("warn", `Layout load failed: ${String(err)}`);
    }
  }, [addLog, workspaceId]);

  useEffect(() => {
    loadLayout("__global__");
  }, [loadLayout]);

  const refreshFiles = useCallback(async (id?: string) => {
    const wid = id || workspaceId;
    if (!wid) return;
    try {
      const packet = await api.nailde.files({ action: "list", workspace_id: wid });
      if ((packet as any)?.ok === false) throw new Error(String((packet as any)?.error || "file_listing_failed"));
      setFiles(Array.isArray((packet as any).files) ? (packet as any).files : []);
      addLog("info", `Workspace files refreshed: ${wid}`);
    } catch (err) {
      addLog("error", `File refresh failed: ${String(err)}`);
    }
  }, [addLog, workspaceId]);

  const beginOperation = useCallback(() => {
    operationAbortRef.current?.abort();
    const controller = new AbortController();
    operationAbortRef.current = controller;
    return controller;
  }, []);

  const finishOperation = useCallback((controller: AbortController) => {
    const isCurrent = operationAbortRef.current === controller;
    if (isCurrent) operationAbortRef.current = null;
    return isCurrent;
  }, []);

  const stopOperation = useCallback(() => {
    operationAbortRef.current?.abort();
    operationAbortRef.current = null;
    setBusy(false);
    addLog("warn", "Stopped waiting for the response. Backend cancellation is not verified.");
  }, [addLog]);

  const postNailde = useCallback(async (path: string, body: Record<string, unknown>, options: { allowStatuses?: number[]; signal?: AbortSignal } = {}) => {
    return await apiFetch<any>(path, {
      method: "POST",
      body: JSON.stringify(body),
      allowStatuses: options.allowStatuses,
      signal: options.signal,
    });
  }, []);

  const checkRecovery = useCallback(async () => {
    try {
      const packet = await apiFetch<any>('/api/nailde/workspace/recovery?action=latest', { method: "GET" });
      if (packet?.restore_available && !workspaceId) {
        setRecoveryPopup(packet.latest || packet);
        addLog("info", "Recoverable NAILDE workspace found.");
      }
    } catch (err) {
      addLog("warn", `Recovery check failed: ${String(err)}`);
    }
  }, [addLog, workspaceId]);

  const restoreWorkspace = useCallback(async () => {
    try {
      const packet = await postNailde('/api/nailde/workspace/recovery', { action: 'restore' });
      const snapshot = packet?.snapshot || {};
      const wid = String(packet?.workspace_id || snapshot.workspace_id || "");
      if (wid) setWorkspaceId(wid);
      if (snapshot.top_prompt) setGoal(String(snapshot.top_prompt));
      if (snapshot.details_prompt) setPrompt(String(snapshot.details_prompt));
      if (snapshot.project_seed_hash) setProjectSeedHash(String(snapshot.project_seed_hash));
      if (snapshot.file_path) setFilePath(String(snapshot.file_path));
      if (snapshot.editor_text) setEditorText(String(snapshot.editor_text));
      if (snapshot.battle_plan) setBattlePlan(String(snapshot.battle_plan));
      setRecoveryPopup(null);
      setOutputText(pretty(packet).slice(0, 24000));
      addLog("info", `Restored NAILDE workspace: ${wid}`);
      await refreshFiles(wid);
    } catch (err) {
      addLog("error", `Restore failed: ${String(err)}`);
    }
  }, [addLog, postNailde, refreshFiles]);

  useEffect(() => {
    if (!workspaceId) void checkRecovery();
  }, [checkRecovery, workspaceId]);

  useEffect(() => {
    if (!workspaceId) return;
    const timer = globalThis.setTimeout(() => {
      void postNailde('/api/nailde/workspace/autosave', {
        workspace_id: workspaceId,
        top_prompt: goal,
        details_prompt: prompt,
        project_seed_hash: projectSeedHash,
        file_path: filePath,
        editor_text: editorText,
        battle_plan: battlePlan,
        dirty: true,
        status: 'ui_autosave',
      }).catch(() => undefined);
    }, 1800);
    return () => globalThis.clearTimeout(timer);
  }, [battlePlan, editorText, filePath, goal, postNailde, projectSeedHash, prompt, workspaceId]);

  const createWorkspace = useCallback(async () => {
    setBusy(true);
    try {
      const packet = await api.nailde.createWorkspace({ goal, mode: "PLAN" });
      const wid = String((packet as any)?.workspace?.workspace_id || "");
      if ((packet as any)?.ok === false || !wid) throw new Error(String((packet as any)?.error || "workspace_not_created"));
      setWorkspaceId(wid);
      setOutputText(pretty(packet));
      addLog("info", `Workspace created: ${wid}`);
      await refreshFiles(wid);
      await loadLayout(wid);
    } catch (err) {
      addLog("error", `Workspace create failed: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }, [addLog, goal, loadLayout, refreshFiles]);


  const runAutoBuild = useCallback(async (promptChangeDecision?: string) => {
    if (!goal.trim()) { addLog("warn", "Enter a project objective first."); return; }
    if (!promptChangeDecision && (workspaceDecision || postBuildPopup || recoveryPopup)) { setBottomPanel("approvals"); return; }
    const controller = beginOperation();
    setBusy(true);
    try {
      const packet = await postNailde("/api/nailde/auto-build", {
        top_prompt: goal,
        details_prompt: prompt,
        current_workspace_id: workspaceId,
        current_project_seed_hash: projectSeedHash,
        previous_top_prompt: lastTopPrompt,
        previous_details_prompt: prompt,
        prompt_change_decision: promptChangeDecision || "",
        editor_text: editorText,
        file_path: filePath,
        novice_mode: noviceMode,
      }, { allowStatuses: [409], signal: controller.signal });
      if (packet?.requires_workspace_decision) {
        setWorkspaceDecision(packet);
        addLog("warn", "Top prompt changed. Waiting for workspace save/discard decision before creating a new sandbox.");
        return;
      }
      if (!packet?.ok) {
        setOutputText(pretty(packet).slice(0, 30000));
        addLog("warn", `Auto-build blocked: ${String(packet?.error || packet?.message || "unknown")}`);
        return;
      }
      const wid = String(packet.workspace_id || "");
      setWorkspaceId(wid);
      setProjectSeedHash(String(packet.project_seed_hash || ""));
      setLastTopPrompt(goal);
      setBattlePlan(String(packet.battle_plan || battlePlan));
      const firstFile = Array.isArray(packet.files) ? packet.files.find((f: any) => String(f?.path || "").endsWith("README.md")) || packet.files[0] : null;
      if (firstFile?.path) setFilePath(String(firstFile.path));
      setOutputText(pretty(packet).slice(0, 30000));
      setValidationText(pretty(packet.validation || {}));
      setProblemsText(pretty({ problems: packet.validation?.problems || [], tasks: packet.validation?.tasks || [] }));
      setPostBuildPopup(packet.post_test_popup || null);
      addLog("info", `Auto-build completed from Natural Language Prompt: ${goal}`);
      await refreshFiles(wid);
      openWindow("battle_plan");
      openWindow("editor");
      openWindow("validation");
      openWindow("output");
    } catch (err) {
      if (!isAbortError(err)) addLog("error", `Auto-build failed: ${String(err)}`);
    } finally {
      if (finishOperation(controller)) setBusy(false);
    }
  }, [addLog, battlePlan, beginOperation, editorText, filePath, finishOperation, goal, lastTopPrompt, noviceMode, openWindow, postNailde, projectSeedHash, prompt, refreshFiles, workspaceId, workspaceDecision, postBuildPopup, recoveryPopup]);

  const resolveWorkspacePromptChange = useCallback(async (decision: string) => {
    setWorkspaceDecision(null);
    await runAutoBuild(decision);
  }, [runAutoBuild]);

  const draftFromLanguage = useCallback(async () => {
    const controller = beginOperation();
    setBusy(true);
    try {
      const packet = await postNailde("/api/nailde/code/draft", { workspace_id: workspaceId, prompt, target: "extreme_workbench_addon" }, { signal: controller.signal });
      const wid = String((packet as any)?.workspace_id || workspaceId);
      if (wid) setWorkspaceId(wid);
      const firstFile = Array.isArray((packet as any)?.files) ? (packet as any).files[0] : null;
      if (firstFile?.path) {
        setFilePath(String(firstFile.path));
        setEditorText(String(firstFile.content || ""));
      }
      setOutputText(pretty(packet).slice(0, 30000));
      setValidationText(pretty((packet as any)?.validation || {}));
      addLog("info", "Natural-language code draft generated into sandbox.");
      await refreshFiles(wid);
      openWindow("editor");
    } catch (err) {
      if (!isAbortError(err)) addLog("error", `Draft failed: ${String(err)}`);
    } finally {
      if (finishOperation(controller)) setBusy(false);
    }
  }, [addLog, beginOperation, finishOperation, openWindow, postNailde, prompt, refreshFiles, workspaceId]);

  const scaffoldExtreme = useCallback(async () => {
    const controller = beginOperation();
    setBusy(true);
    try {
      const packet = await postNailde("/api/nailde/scaffold", { workspace_id: workspaceId, goal: prompt, target: "extreme_workbench_addon" }, { signal: controller.signal });
      const wid = String((packet as any)?.workspace_id || workspaceId);
      if (wid) setWorkspaceId(wid);
      setOutputText(pretty(packet).slice(0, 30000));
      setValidationText(pretty((packet as any)?.validation || {}));
      addLog("info", "Extreme multi-surface scaffold created.");
      await refreshFiles(wid);
      openWindow("graph");
      openWindow("blockforge");
      openWindow("form_designer");
    } catch (err) {
      if (!isAbortError(err)) addLog("error", `Scaffold failed: ${String(err)}`);
    } finally {
      if (finishOperation(controller)) setBusy(false);
    }
  }, [addLog, beginOperation, finishOperation, openWindow, postNailde, prompt, refreshFiles, workspaceId]);

  const saveEditor = useCallback(async () => {
    if (!workspaceId) {
      addLog("warn", "Create a workspace before saving sandbox files.");
      return;
    }
    try {
      const revision = editorRevision.current;
      const expected = revision?.workspace === workspaceId && revision.path === filePath ? revision.sha256 : undefined;
      const packet = await api.nailde.files({ action: "save", workspace_id: workspaceId, path: filePath, content: editorText, expected_sha256: expected });

      if ((packet as any)?.ok === false || (packet as any)?.success === false) {
        throw new Error(String((packet as any)?.error || "file_save_rejected"));
      }
      const afterHash = (packet as any)?.artifact?.after_hash;
      if (typeof afterHash === "string") editorRevision.current = { workspace: workspaceId, path: filePath, sha256: afterHash };
      setOutputText(pretty(packet));
      addLog("info", `Saved sandbox file: ${filePath}`);
      await refreshFiles(workspaceId);
    } catch (err) {
      addLog("error", `Save failed: ${String(err)}`);
    }
  }, [addLog, editorText, filePath, refreshFiles, workspaceId]);

  const openFile = useCallback(async (path: string) => {
    if (!workspaceId) return;
    const sequence = ++editorLoadSequence.current;
    try {
      const packet = await api.nailde.files({ action: "read", workspace_id: workspaceId, path });
      if (sequence !== editorLoadSequence.current) return;
      if ((packet as any)?.ok) {
        const hash = String((packet as any).sha256 || "");
        editorRevision.current = { workspace: workspaceId, path, sha256: hash };
        setFilePath(path);
        setEditorText(String((packet as any).content || ""));
        setPropertiesText(pretty({ path, size: String((packet as any).content || "").length, sha256: (packet as any).sha256 }));
        openWindow("editor");
        openWindow("properties");
        addLog("info", `Opened sandbox file: ${path}`);
      } else {
        setOutputText(pretty(packet));
      }
    } catch (err) {
      addLog("error", `Open file failed: ${String(err)}`);
    }
  }, [addLog, openWindow, workspaceId]);

  const runThought = useCallback(async () => {
    try {
      const packet = await api.nailde.thoughtLoop({ workspace_id: workspaceId, problem: prompt, selected_object: filePath, max_ideas: 8 });
      setOutputText(pretty(packet).slice(0, 30000));
      addLog("info", "Thought Loop generated sandbox ideas.");
      openWindow("output");
    } catch (err) {
      addLog("error", `Thought Loop failed: ${String(err)}`);
    }
  }, [addLog, filePath, openWindow, prompt, workspaceId]);

  const runWeightLab = useCallback(async () => {
    try {
      const packet = await api.nailde.weightLabSimulate({ workspace_id: workspaceId, problem: prompt, category: "coder", max_candidates: 8 });
      setOutputText(pretty(packet).slice(0, 30000));
      addLog("info", "WeightLab simulated sandbox-only learning weights.");
      openWindow("weightlab");
    } catch (err) {
      addLog("error", `WeightLab failed: ${String(err)}`);
    }
  }, [addLog, openWindow, prompt, workspaceId]);

  const validateEditor = useCallback(async () => {
    try {
      const packet = await api.nailde.editorValidate({ workspace_id: workspaceId, path: filePath, content: editorText });
      setValidationText(pretty(packet));
      setProblemsText(pretty({ problems: (packet as any)?.problems || [], tasks: (packet as any)?.tasks || [] }));
      addLog((packet as any)?.ok ? "info" : "warn", "Editor syntax/indent diagnostics completed.");
      openWindow("validation");
      if (!((packet as any)?.ok)) openWindow("problems");
    } catch (err) {
      addLog("error", `Validation failed: ${String(err)}`);
    }
  }, [addLog, editorText, filePath, openWindow, workspaceId]);

  const createApplicationFromEditor = useCallback(async () => {
    const controller = beginOperation();
    setBusy(true);
    try {
      const packet = await postNailde("/api/nailde/editor/create-application", { workspace_id: workspaceId, path: filePath, content: editorText, goal, prompt }, { signal: controller.signal });
      const wid = String((packet as any)?.workspace_id || workspaceId);
      if (wid) setWorkspaceId(wid);
      setOutputText(pretty(packet).slice(0, 30000));
      setValidationText(pretty((packet as any)?.validation || {}));
      setFilesystemText(pretty((packet as any)?.filesystem || {}));
      setProblemsText(pretty({ problems: (packet as any)?.validation?.problems || [], tasks: (packet as any)?.validation?.tasks || [] }));
      addLog("info", "Sandbox application draft created from Code Editor.");
      await refreshFiles(wid);
      openWindow("output");
      openWindow("filesystem");
    } catch (err) {
      if (!isAbortError(err)) addLog("error", `Create application failed: ${String(err)}`);
    } finally {
      if (finishOperation(controller)) setBusy(false);
    }
  }, [addLog, beginOperation, editorText, filePath, finishOperation, goal, openWindow, postNailde, prompt, refreshFiles, workspaceId]);

  const installAddonFromSandbox = useCallback(async () => {
    const controller = beginOperation();
    setBusy(true);
    try {
      const packet = await apiFetch<any>('/api/nailde/addons/install-authorized', {
        method: 'POST',
        body: JSON.stringify({
          workspace_id: workspaceId,
          confirm: true,
          confirmed: true,
          user_confirmed: true,
        }),
        signal: controller.signal,
      });
      let registryPacket: any = null;
      try {
        registryPacket = await apiFetch<any>('/api/store/addons/registry', { method: 'GET' });
      } catch (registryErr) {
        registryPacket = { ok: false, error: String(registryErr) };
      }
      const registrySource = registryPacket?.data || registryPacket || {};
      const registryItems = Array.isArray(registrySource.addons) ? registrySource.addons : Array.isArray(registrySource.candidates) ? registrySource.candidates : [];
      const installedId = String(packet?.addon_id || packet?.install_state?.addon_id || packet?.data?.addon_id || '');
      const visibleInAddons = installedId ? registryItems.some((item: any) => String(item?.id || item?.addon_id || '') === installedId) : registryItems.length > 0;
      setOutputText(pretty({ install: packet, addons_registry_visibility: { checked: true, visible_in_addons: visibleInAddons, installed_id: installedId, registry_count: registryItems.length, registry: registryPacket } }).slice(0, 30000));
      addLog(packet?.ok && visibleInAddons ? 'info' : 'warn', packet?.ok && visibleInAddons ? 'Installed sandbox addon and verified Addons registry visibility.' : 'Addon install completed or failed, but registry visibility needs review.');
      openWindow('output');
      openWindow('filesystem');
    } catch (err) {
      if (!isAbortError(err)) addLog('error', `Install addon failed: ${String(err)}`);
    } finally {
      if (finishOperation(controller)) setBusy(false);
    }
  }, [addLog, beginOperation, finishOperation, openWindow, workspaceId]);

  const handlePostBuildDecision = useCallback(async (action: string) => {
    if (action === "add_to_addons") {
      setPostBuildPopup(null);
      await installAddonFromSandbox();
      return;
    }
    try {
      const body: Record<string, unknown> = {
        action,
        workspace_id: workspaceId,
        top_prompt: goal,
        details_prompt: prompt,
        project_seed_hash: projectSeedHash,
        file_path: filePath,
        editor_text: editorText,
        battle_plan: battlePlan,
      };
      if (action === "save_as") {
        const isoFileSuffixPattern = new RegExp("[" + ["-", ":", ".", "T", "Z"].join("") + "]", "g");
        const suffix = new Date().toISOString().replace(isoFileSuffixPattern, "").slice(0, 12);
        body.new_workspace_id = `${workspaceId || "NAILDEWorkspace"}_copy_${suffix}`;
      }
      const packet = await postNailde('/api/nailde/workspace/decision', body);
      if (packet?.workspace_id && action === "save_as") setWorkspaceId(String(packet.workspace_id));
      setOutputText(pretty(packet).slice(0, 24000));
      addLog(packet?.ok ? "info" : "warn", `Post-build decision: ${action}`);
      setPostBuildPopup(null);
    } catch (err) {
      addLog("error", `Post-build decision failed: ${String(err)}`);
    }
  }, [addLog, battlePlan, editorText, filePath, goal, installAddonFromSandbox, postNailde, projectSeedHash, prompt, workspaceId]);

  const loadFilesystemMap = useCallback(async () => {
    try {
      const packet = await api.nailde.filesystemMap({ workspace_id: workspaceId, include_checksums: false, max_files: 250 });
      setFilesystemText(pretty(packet).slice(0, 30000));
      addLog("info", "Filesystem map refreshed for NAILDE sandbox.");
      openWindow("filesystem");
    } catch (err) {
      addLog("error", `Filesystem map failed: ${String(err)}`);
    }
  }, [addLog, openWindow, workspaceId]);

  const saveSettings = useCallback(async () => {
    try {
      const packet = await api.nailde.settings({
        action: "save",
        settings: {
          editor: { line_numbers: true, indent_grid: true, indent_size: 4, show_problems: true },
          filesystem: { show_sandbox_map: true, checksum_on_demand: true, live_files_read_only: true },
          github: { enabled: Boolean(githubRepo), repo_url: githubRepo, branch: githubBranch, auth_mode: "user_managed", store_tokens_here: false },
        },
      });
      setSettingsText(pretty(packet).slice(0, 24000));
      addLog("info", "NAILDE settings saved without secrets.");
      openWindow("settings");
    } catch (err) {
      addLog("error", `Settings save failed: ${String(err)}`);
    }
  }, [addLog, githubBranch, githubRepo, openWindow]);

  const planGithubOperation = useCallback(async () => {
    try {
      const packet = await api.nailde.githubPlan({ workspace_id: workspaceId, repo_url: githubRepo, branch: githubBranch, operation: githubOperation });
      setSettingsText(pretty(packet).slice(0, 30000));
      setOutputText(pretty(packet).slice(0, 30000));
      addLog("info", `GitHub ${githubOperation} plan prepared; no network execution.`);
      openWindow("github");
      await refreshFiles(String((packet as any)?.plan?.workspace_id || workspaceId));
    } catch (err) {
      addLog("error", `GitHub plan failed: ${String(err)}`);
    }
  }, [addLog, githubBranch, githubOperation, githubRepo, openWindow, refreshFiles, workspaceId]);

  const reconcileEditor = useCallback(async () => {
    try {
      const packet = await api.nailde.reconcile({ path: filePath, original: "", edited: editorText });
      setDiffText(String((packet as any)?.artifact?.diff || pretty(packet)));
      addLog("info", "Human edit reconciliation artifact generated.");
      openWindow("diff");
    } catch (err) {
      addLog("error", `Reconcile failed: ${String(err)}`);
    }
  }, [addLog, editorText, filePath, openWindow]);

  const prepareAgentMission = useCallback(async () => {
    try {
      const packet = await api.nailde.agentMission({ workspace_id: workspaceId, goal: prompt, target_files: [filePath], mission_type: "code_generation_review" });
      if ((packet as any)?.ok === false) throw new Error(String((packet as any)?.error || "agent_mission_not_prepared"));
      setOutputText(pretty(packet));
      addLog("info", "Agent mission prepared; not launched.");
      openWindow("agents");
    } catch (err) {
      addLog("error", `Agent mission failed: ${String(err)}`);
    }
  }, [addLog, filePath, openWindow, prompt, workspaceId]);

  const searchWorkspace = useCallback(async () => {
    if (!workspaceId || !searchQuery.trim()) {
      setSearchText("Create a workspace and enter a search query.\n");
      openWindow("search");
      return;
    }
    try {
      const packet = await api.nailde.search({ workspace_id: workspaceId, query: searchQuery });
      setSearchText(pretty(packet));
      addLog("info", `Search complete: ${searchQuery}`);
      openWindow("search");
    } catch (err) {
      addLog("error", `Search failed: ${String(err)}`);
    }
  }, [addLog, openWindow, searchQuery, workspaceId]);

  const sendAvatarMessage = useCallback(async () => {
    try {
      const packet = await api.nailde.avatarMessage({ workspace_id: workspaceId, message: "NAILDE is operating in sandbox-only development mode. Live apply is locked.", speak: true, level: "info" });
      setOutputText(pretty(packet));
      addLog("info", "NAILDE avatar channel message requested.");
    } catch (err) {
      addLog("error", `Avatar message failed: ${String(err)}`);
    }
  }, [addLog, workspaceId]);

  const runCommand = useCallback(async (item: MenuItem | any) => {
    const command = String(item?.command || item?.id || "");
    setActiveMenu(null);
    setCommandPaletteOpen(false);
    if (!command) return;
    const openMap: Record<string, string> = {
      show_explorer: "explorer",
      show_search: "search",
      show_flow_graph: "graph",
      show_blockforge: "blockforge",
      show_form_designer: "form_designer",
      show_toolbox: "toolbox",
      show_development_tools: "development_tools",
      show_device_bay: "device_bay",
      show_holoforge: "holoforge",
      show_simulation: "simulation",
      show_output: "output",
      show_run_debug: "run_debug",
      show_terminal: "terminal",
      show_terminal_boundary: "terminal",
      show_validation: "validation",
      show_diagnostics: "validation",
      show_problems: "problems",
      show_diff: "diff",
      show_sdk: "sdk",
      show_database_builder: "database_builder",
      show_model_bay: "model_bay",
      show_properties: "properties",
      show_github: "github",
      show_github_settings: "github",
      show_filesystem: "filesystem",
      show_settings: "settings",
      show_governance: "governance",
      show_doctrine: "governance",
      show_shortcuts: "governance",
      show_boundaries: "governance",
      show_research_notes: "governance",
    };
    if (openMap[command]) {
      openWindow(openMap[command]);
      return;
    }
    if (command === "show_command_palette" || command === "go_to_file" || command === "go_to_symbol" || command === "go_to_line") {
      setCommandPaletteOpen(true);
      return;
    }
    if (command === "reset_layout") return resetLayout();
    if (command === "new_sandbox_file") {
      const stamp = new Date().toISOString().replace(/[^0-9]/g, "").slice(0, 14);
      setFilePath(`sandbox/untitled_${stamp}.md`);
      setEditorText("# New NAILDE Sandbox File\n\n");
      openWindow("editor");
      addLog("info", "New sandbox file buffer opened.");
      return;
    }
    if (command === "clear_terminal_output") {
      setTerminalText("NAILDE governed terminal-output panel. Shell authority is false.\n");
      return;
    }
    if (command === "create_workspace") return createWorkspace();
    if (command === "save_workspace_file") return saveEditor();
    if (command === "validate_sandbox" || command === "validate_text_artifact") return validateEditor();
    if (command === "compare_sandbox") { addLog("warn", "Compare is not verified by editor syntax validation. Use the governed backend review path."); openWindow("governance"); return; }
    if (command === "create_application_from_editor") return createApplicationFromEditor();
    if (command === "auto_build" || command === "build_automatically") return runAutoBuild();
    if (command === "github_plan" || command === "github_status") return planGithubOperation();
    if (command === "search_workspace") return searchWorkspace();
    if (command === "natural_language_code_draft") return draftFromLanguage();
    if (command === "thought_loop") return runThought();
    if (command === "weightlab_simulate") return runWeightLab();
    if (command === "reconcile_edits") return reconcileEditor();
    if (command === "prepare_agent_mission") return prepareAgentMission();
    try {
      const packet = await api.nailde.command({ command, workspace_id: workspaceId, args: { workspace_id: workspaceId, goal, prompt, path: filePath, content: editorText } });
      setOutputText(pretty(packet));
      addLog((packet as any)?.ok ? "info" : "warn", `Command result: ${command}`);
    } catch (err) {
      addLog("error", `Command failed ${command}: ${String(err)}`);
    }
  }, [addLog, createApplicationFromEditor, createWorkspace, draftFromLanguage, editorText, filePath, goal, openWindow, planGithubOperation, prepareAgentMission, prompt, reconcileEditor, resetLayout, runAutoBuild, runThought, runWeightLab, saveEditor, searchWorkspace, validateEditor, workspaceId]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      const key = event.key.toLowerCase();
      const ctrl = event.ctrlKey || event.metaKey;
      if (ctrl && event.shiftKey && key === "p") {
        event.preventDefault();
        setCommandPaletteOpen(true);
        return;
      }
      if (ctrl && event.shiftKey && key === "n") {
        event.preventDefault();
        void createWorkspace();
        return;
      }
      if (ctrl && !event.shiftKey && key === "n") {
        event.preventDefault();
        const stamp = new Date().toISOString().replace(/[^0-9]/g, "").slice(0, 14);
        setFilePath(`sandbox/untitled_${stamp}.md`);
        setEditorText("# New NAILDE Sandbox File\n\n");
        openWindow("editor");
        addLog("info", "New sandbox file buffer opened.");
        return;
      }
      if (ctrl && !event.shiftKey && key === "o") {
        event.preventDefault();
        openWindow("explorer");
        return;
      }
      if (ctrl && !event.shiftKey && key === "f") {
        event.preventDefault();
        openWindow("search");
        return;
      }
      if (ctrl && !event.shiftKey && key === "h") {
        event.preventDefault();
        openWindow("search");
        return;
      }
      if (ctrl && event.shiftKey && key === "e") {
        event.preventDefault();
        openWindow("explorer");
        return;
      }
      if (ctrl && event.shiftKey && key === "f") {
        event.preventDefault();
        openWindow("search");
        return;
      }
      if (ctrl && event.shiftKey && key === "g") {
        event.preventDefault();
        openWindow("diff");
        return;
      }
      if (ctrl && event.shiftKey && key === "m") {
        event.preventDefault();
        openWindow("validation");
        return;
      }
      if (ctrl && event.shiftKey && key === "d") {
        event.preventDefault();
        openWindow("run_debug");
        return;
      }
      if (ctrl && event.shiftKey && key === "x") {
        event.preventDefault();
        openWindow("sdk");
        return;
      }
      if (ctrl && event.shiftKey && key === "u") {
        event.preventDefault();
        openWindow("output");
        return;
      }
      if (ctrl && key === "`") {
        event.preventDefault();
        openWindow("terminal");
        return;
      }
      if (ctrl && key === "s") {
        event.preventDefault();
        void saveEditor();
        return;
      }
      if (ctrl && key === "r") {
        event.preventDefault();
        void reconcileEditor();
        return;
      }
      if (ctrl && event.altKey && key === "t") {
        event.preventDefault();
        void runThought();
        return;
      }
      if (event.key === "F5") {
        event.preventDefault();
        void validateEditor();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [addLog, createWorkspace, openWindow, reconcileEditor, runThought, saveEditor, validateEditor]);

  const panelContent = useCallback((id: string) => {
    switch (id) {
      case "development_tools": return <DevelopmentToolsPanel workspaceId={workspaceId} onLog={addLog} />;
      case "battle_plan":
        return <Textarea value={battlePlan} onChange={(e) => setBattlePlan(e.target.value)} className="h-full resize-none font-mono text-xs" />;
      case "explorer":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="flex gap-2">
              <MiniButton onClick={() => refreshFiles()}>Refresh</MiniButton>
              <MiniButton onClick={createWorkspace}>New Workspace</MiniButton>
            </div>
            <div className="text-xs text-muted-foreground">Workspace: {workspaceId || "none"}</div>
            <ScrollArea className="min-h-0 flex-1 rounded-md border border-border bg-background/60 p-2">
              {files.length ? files.map((file) => (
                <button key={file.path} className="block w-full truncate rounded px-2 py-1 text-left text-xs hover:bg-muted" onClick={() => openFile(file.path)}>
                  <FileCode2 className="mr-1 inline h-3 w-3" />{file.path}
                </button>
              )) : <div className="p-2 text-xs text-muted-foreground">No sandbox files loaded.</div>}
            </ScrollArea>
          </div>
        );
      case "prompt":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="rounded-lg border border-primary/30 bg-primary/5 p-2">
              <div className="mb-1 flex items-center justify-between gap-2">
                <div className="text-[11px] font-semibold uppercase tracking-wide text-primary">Top Natural Language Prompt — project seed</div>
                <label className="flex items-center gap-1 text-[10px] text-muted-foreground">
                  <input type="checkbox" checked={noviceMode} onChange={(event) => setNoviceMode(event.target.checked)} />
                  Guided build mode
                </label>
              </div>
              <Input value={goal} onChange={(e) => setGoal(e.target.value)} placeholder="What would you like to build?" className="h-9 text-sm" />
              <div className="mt-1 text-[10px] text-muted-foreground">Changing this top prompt creates a new workspace only after NAILDE asks what to do with the previous one.</div>
            </div>
            <div className="min-h-0 flex-1 rounded-lg border border-border bg-background/60 p-2">
              <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">Extra instructions for this workspace</div>
              <Textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} className="h-[calc(100%-1.25rem)] resize-none font-mono text-xs" placeholder="Optional requirements and test expectations" />
            </div>
            <div className="flex flex-wrap gap-2">
              <MiniButton onClick={() => runAutoBuild()} disabled={busy}><Sparkles className="mr-1 h-3 w-3" />Build Automatically</MiniButton>
              <MiniButton onClick={draftFromLanguage} disabled={busy}><Wand2 className="mr-1 h-3 w-3" />Advanced Draft</MiniButton>
              <MiniButton onClick={scaffoldExtreme} disabled={busy}>Enterprise Scaffold</MiniButton>
              <MiniButton onClick={runThought}><Brain className="mr-1 h-3 w-3" />Think</MiniButton>
              <MiniButton onClick={runWeightLab}><SlidersHorizontal className="mr-1 h-3 w-3" />WeightLab</MiniButton>
              <MiniButton onClick={prepareAgentMission}><Bot className="mr-1 h-3 w-3" />Agent</MiniButton>
            </div>
          </div>
        );
      case "editor":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="flex flex-wrap gap-2">
              <Input value={filePath} onChange={(e) => setFilePath(e.target.value)} className="h-8 font-mono text-xs" />
              <MiniButton onClick={saveEditor}><Save className="mr-1 h-3 w-3" />Save</MiniButton>
              <MiniButton onClick={validateEditor}>Validate</MiniButton>
              <MiniButton onClick={reconcileEditor}>Reconcile</MiniButton>
              <MiniButton onClick={createApplicationFromEditor}>Create App</MiniButton>
              <MiniButton disabled><PackageCheck className="mr-1 h-3 w-3" />Install locked</MiniButton>
              <MiniButton onClick={loadFilesystemMap}>FS Map</MiniButton>
            </div>
            <LineNumberedEditor
              value={editorText}
              onChange={setEditorText}
              onDrop={handleEditorDrop}
              textareaRef={editorRef}
            />
            <div className="rounded-md border border-dashed border-primary/40 bg-primary/5 px-2 py-1 text-[11px] text-muted-foreground">Drag Visual Toolbox controls here. Inserts sandbox snippets only; live files and global weights remain locked.</div>
          </div>
        );
      case "output":
        return <Textarea value={outputText} onChange={(e) => setOutputText(e.target.value)} className="h-full resize-none font-mono text-xs" spellCheck={false} />;
      case "terminal":
        return <Textarea value={terminalText} onChange={(e) => setTerminalText(e.target.value)} className="h-full resize-none font-mono text-xs" spellCheck={false} />;
      case "validation":
        return <Textarea value={validationText} onChange={(e) => setValidationText(e.target.value)} className="h-full resize-none font-mono text-xs" spellCheck={false} />;
      case "search":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="flex gap-2">
              <Input value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} placeholder="Search sandbox text" className="h-8 text-xs" />
              <MiniButton onClick={searchWorkspace}>Search</MiniButton>
            </div>
            <Textarea value={searchText} onChange={(e) => setSearchText(e.target.value)} className="min-h-0 flex-1 resize-none font-mono text-xs" />
          </div>
        );
      case "diff":
        return <Textarea value={diffText} onChange={(e) => setDiffText(e.target.value)} className="h-full resize-none font-mono text-xs" />;
      case "sdk":
        return <Textarea value={pretty(sdk)} readOnly className="h-full resize-none font-mono text-xs" />;
      case "toolbox":
        return (
          <div className="flex h-full flex-col gap-2">
            <Input value={toolboxSearch} onChange={(e) => setToolboxSearch(e.target.value)} placeholder="Search toolbox controls" className="h-8 text-xs" />
            <div className="grid grid-cols-2 gap-1 text-[10px] text-muted-foreground">
              <Badge variant="outline" className="justify-center">VB-style controls</Badge>
              <Badge variant="outline" className="justify-center">Access-style data</Badge>
            </div>
            <ScrollArea className="min-h-0 flex-1 rounded-md border border-border bg-background/60 p-2">
              <div className="space-y-2">
                {toolboxItems.map((item) => (
                  <button
                    key={`${item.category}-${item.id}-${item.label}`}
                    draggable
                    onDragStart={(event) => handleToolboxDragStart(event, item)}
                    onDoubleClick={() => insertSnippetAtCursor(snippetForToolboxItem(item), String(item.label || item.id || "Toolbox Item"))}
                    className="block w-full rounded-md border border-border bg-card/80 p-2 text-left hover:border-primary/50 hover:bg-primary/5"
                    title="Drag into the Code Editor or double-click to insert"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-semibold">{item.label || item.id}</span>
                      <Badge variant="secondary" className="h-5 px-1 text-[9px]">{item.category}</Badge>
                    </div>
                    <div className="mt-1 line-clamp-2 text-[10px] text-muted-foreground">{item.description || item.kind || "Sandbox toolbox template"}</div>
                  </button>
                ))}
                {!toolboxItems.length ? <div className="p-2 text-xs text-muted-foreground">No toolbox items loaded.</div> : null}
              </div>
            </ScrollArea>
            <div className="rounded-md border border-dashed border-border p-2 text-[10px] text-muted-foreground">Drag/drop inserts templates into the active sandbox editor only. It does not apply to live files.</div>
          </div>
        );
      case "filesystem":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="flex flex-wrap gap-2">
              <MiniButton onClick={loadFilesystemMap}>Refresh Map</MiniButton>
              <MiniButton onClick={() => openWindow("settings")}>Settings</MiniButton>
            </div>
            <Textarea value={filesystemText} onChange={(e) => setFilesystemText(e.target.value)} className="min-h-0 flex-1 resize-none font-mono text-xs" spellCheck={false} />
          </div>
        );
      case "problems":
        return <Textarea value={problemsText} onChange={(e) => setProblemsText(e.target.value)} className="h-full resize-none font-mono text-xs" spellCheck={false} />;
      case "settings":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="grid grid-cols-2 gap-2">
              <div>
                <div className="mb-1 text-[11px] text-muted-foreground">GitHub repository URL</div>
                <Input value={githubRepo} onChange={(e) => setGithubRepo(e.target.value)} placeholder="https://github.com/OWNER/REPO.git" className="h-8 text-xs" />
              </div>
              <div>
                <div className="mb-1 text-[11px] text-muted-foreground">Branch</div>
                <Input value={githubBranch} onChange={(e) => setGithubBranch(e.target.value)} placeholder="main" className="h-8 text-xs" />
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <MiniButton onClick={saveSettings}>Save Settings</MiniButton>
              <MiniButton onClick={() => openWindow("github")}>GitHub Bridge</MiniButton>
              <MiniButton onClick={loadFilesystemMap}>Filesystem Map</MiniButton>
            </div>
            <div className="rounded-md border border-dashed border-border p-2 text-[11px] text-muted-foreground">
              Settings store repo metadata only. Tokens/passwords/client secrets are not persisted by NAILDE.
            </div>
            <Textarea value={settingsText} onChange={(e) => setSettingsText(e.target.value)} className="min-h-0 flex-1 resize-none font-mono text-xs" spellCheck={false} />
          </div>
        );
      case "github":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="grid grid-cols-[1fr_9rem_8rem] gap-2">
              <Input value={githubRepo} onChange={(e) => setGithubRepo(e.target.value)} placeholder="Repository URL" className="h-8 text-xs" />
              <Input value={githubBranch} onChange={(e) => setGithubBranch(e.target.value)} placeholder="Branch" className="h-8 text-xs" />
              <select value={githubOperation} onChange={(e) => setGithubOperation(e.target.value)} className="h-8 rounded-md border border-border bg-background px-2 text-xs">
                <option value="status">status</option>
                <option value="clone">clone</option>
                <option value="fetch">fetch</option>
                <option value="pull">pull</option>
                <option value="push">push</option>
              </select>
            </div>
            <div className="flex flex-wrap gap-2">
              <MiniButton onClick={saveSettings}>Save Repo Metadata</MiniButton>
              <MiniButton onClick={planGithubOperation}>Prepare Push/Pull Plan</MiniButton>
            </div>
            <div className="rounded-md border border-dashed border-primary/40 bg-primary/5 p-2 text-[11px] text-muted-foreground">
              GitHub actions are plan-only in NAILDE. Actual clone/fetch/pull/push requires governed Terminal/DevBridge, credentials managed by the user, and explicit approval.
            </div>
            <Textarea value={settingsText} onChange={(e) => setSettingsText(e.target.value)} className="min-h-0 flex-1 resize-none font-mono text-xs" spellCheck={false} />
          </div>
        );
      case "agents":
        return <GovernedAgentLaunchPanel workspaceId={workspaceId} onLog={addLog} onPlan={prepareAgentMission} />;
      case "weightlab":
        return <Textarea value={pretty(status?.weight_isolation || { sandbox_only: true, raw_tensor_edit: false, global_dlpanel_write: false })} readOnly className="h-full resize-none font-mono text-xs" />;
      case "device_bay":
        return <Textarea value={"READ_ONLY_DISCOVERY\n\nBlocked: upload_firmware, write_plc_logic, toggle_outputs, start_motors, arbitrary_serial_commands.\n\n" + pretty(status?.desktop_status || {})} readOnly className="h-full resize-none font-mono text-xs" />;
      case "database_builder":
        return (
          <div className="flex h-full flex-col gap-2">
            <div className="grid grid-cols-2 gap-2">
              <MiniButton onClick={() => insertSnippetAtCursor("CREATE TABLE IF NOT EXISTS items (\n  id INTEGER PRIMARY KEY AUTOINCREMENT,\n  name TEXT NOT NULL,\n  notes TEXT,\n  created_ts TEXT\n);", "SQLite Local Table")}>Insert Table</MiniButton>
              <MiniButton onClick={() => insertSnippetAtCursor("// Bound form: items.name -> txtName\nconst binding = { table: 'items', field: 'name', control: 'txtName', sandboxOnly: true };", "Bound Form")}>Insert Binding</MiniButton>
            </div>
            <Textarea value={"Access-style builder:\n- Tables\n- Fields\n- Relationships\n- Forms\n- Queries\n- Reports\n\nDrag Data / Access toolbox items into the code editor. Generated database artifacts remain addon-local and sandbox-only."} readOnly className="min-h-0 flex-1 resize-none font-mono text-xs" />
          </div>
        );
      case "run_debug":
        return <Textarea value={"Run and Debug\n\nF5 = sandbox validation only.\nNo shell authority. No live apply. No hardware writes.\n\nAvailable runs:\n- Validate current text artifact\n- Thought Loop\n- WeightLab Simulation\n- Prepare Agent Mission\n- Compare/Assurance request packet"} readOnly className="h-full resize-none font-mono text-xs" />;
      case "holoforge":
        return <Textarea value={"HoloForge / XR Spatial Coding\n\nVR/XR object edits update the NAILDE sandbox graph/model only. No live file/device/model action authority.\n\nObjects: modules, routes, React panels, tables, agents, passports, models, device nodes, validation gates."} readOnly className="h-full resize-none font-mono text-xs" />;
      case "graph":
        return <Textarea value={"flowchart LR\n  UserPrompt --> NAILDEPlanner\n  NAILDEPlanner --> AgentMission\n  AgentMission --> SandboxCode\n  SandboxCode --> Validation\n  Validation --> Compare\n  Compare --> Ledger\n  Ledger --> UserApproval\n"} onChange={() => undefined} className="h-full resize-none font-mono text-xs" />;
      case "blockforge":
        return <AgentForgePanel workspaceId={workspaceId} defaultObjective={prompt} createWorkspace={createWorkspace} onLog={addLog} />;
      case "form_designer":
        return <Textarea value={"Object: txtGoal\nType: TextArea\nBound Field: project.goal\nRequired: true\n\nObject: btnBuild\nType: Button\nEvent: onClick -> Build Sandbox\n\nObject: gridFiles\nType: Table/Grid\nSource: workspace_files"} onChange={() => undefined} className="h-full resize-none font-mono text-xs" />;
      case "model_bay":
        return <Textarea value={pretty(status?.dl_status || {})} readOnly className="h-full resize-none font-mono text-xs" />;
      case "governance":
        return <Textarea value={"NAILDE Governance Gates\n\nPASS required before live apply:\n- Sandbox validation\n- Compare\n- Assurance/Security where relevant\n- Ledger receipt\n- Backup ZIP\n- User confirmation #1\n- User confirmation #2\n\nCurrent hard boundary:\n" + pretty(status?.denied_actions || [])} readOnly className="h-full resize-none font-mono text-xs" />;
      case "receipts":
        return <Textarea value={logs.map((l) => `${l.ts} ${l.level.toUpperCase()} ${l.text}`).join("\n")} readOnly className="h-full resize-none font-mono text-xs" />;
      case "properties":
        return <Textarea value={propertiesText} onChange={(e) => setPropertiesText(e.target.value)} className="h-full resize-none font-mono text-xs" />;
      case "simulation":
        return <Textarea value={"Simulation Media Panel\n\nSimulation is advisory and sandbox-only. Runtime validation remains NOT VERIFIED until tested. Hardware write is LOCKED. Live apply requires user approval."} readOnly className="h-full resize-none font-mono text-xs" />;
      default:
        return <Textarea value={`Panel ${id}`} readOnly className="h-full resize-none font-mono text-xs" />;
    }
  }, [addLog, battlePlan, busy, createWorkspace, diffText, draftFromLanguage, editorText, filePath, files, goal, handleEditorDrop, handleToolboxDragStart, insertSnippetAtCursor, logs, openFile, outputText, prepareAgentMission, prompt, propertiesText, reconcileEditor, refreshFiles, runAutoBuild, runThought, runWeightLab, saveEditor, scaffoldExtreme, sdk, searchQuery, searchText, searchWorkspace, snippetForToolboxItem, status, toolbox, toolboxItems, toolboxSearch, terminalText, validateEditor, validationText, workspaceId, createApplicationFromEditor, installAddonFromSandbox, filesystemText, githubBranch, githubOperation, githubRepo, loadFilesystemMap, planGithubOperation, problemsText, saveSettings, settingsText, noviceMode]);

  useEffect(() => { if (workspaceDecision || postBuildPopup || recoveryPopup) setBottomPanel("approvals"); }, [workspaceDecision, postBuildPopup, recoveryPopup]);
  const pendingApprovals = Number(Boolean(workspaceDecision)) + Number(Boolean(postBuildPopup)) + Number(Boolean(recoveryPopup));
  const approvalContent = <>{/* Decisions are inline; approval is never inferred from closing a panel. */}
      {workspaceDecision ? (
        <div className="mb-2">
          <div className="rounded-lg border border-border bg-card p-3">
            <div className="mb-3 flex items-center gap-2">
              <ShieldCheck className="h-5 w-5 text-primary" />
              <h2 className="text-base font-semibold">Project prompt changed</h2>
            </div>
            <p className="text-sm text-muted-foreground">NAILDE will create a new sandbox only after you decide what to do with the current workspace.</p>
            <div className="mt-3 grid gap-2 rounded-lg border border-border bg-background/70 p-3 text-xs">
              <div><span className="font-semibold">Previous:</span> {workspaceDecision.previous_prompt || lastTopPrompt || "current workspace"}</div>
              <div><span className="font-semibold">Next:</span> {workspaceDecision.next_prompt || goal}</div>
            </div>
            <div className="mt-4 grid grid-cols-2 gap-2">
              <Button onClick={() => void resolveWorkspacePromptChange("keep_save_current")}>Keep and Save Current</Button>
              <Button variant="outline" onClick={() => void resolveWorkspacePromptChange("save_as_current")}>Save Current As</Button>
              <Button variant="outline" onClick={() => void resolveWorkspacePromptChange("discard_current")}>Discard Current</Button>
              <Button variant="secondary" onClick={() => setWorkspaceDecision(null)}>Cancel Prompt Change</Button>
            </div>
          </div>
        </div>
      ) : null}

      {postBuildPopup ? (
        <div className="mb-2">
          <div className="rounded-lg border border-border bg-card p-3">
            <div className="mb-3 flex items-center gap-2">
              <PackageCheck className="h-5 w-5 text-primary" />
              <h2 className="text-base font-semibold">{postBuildPopup.title || "Sandbox build completed"}</h2>
            </div>
            <p className="text-sm text-muted-foreground">{postBuildPopup.message || "Choose what to do next."}</p>
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3 text-xs">
              <div className="rounded border border-border p-2"><div className="text-muted-foreground">Application</div><div className="font-semibold">{postBuildPopup.application_name || "NAILDE App"}</div></div>
              <div className="rounded border border-border p-2"><div className="text-muted-foreground">Validation</div><div className="font-semibold">{postBuildPopup.validation || "UNKNOWN"}</div></div>
              <div className="rounded border border-border p-2"><div className="text-muted-foreground">Install</div><div className="font-semibold">{postBuildPopup.install_readiness || "UNKNOWN"}</div></div>
            </div>
            <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
              <Button onClick={() => void handlePostBuildDecision("add_to_addons")} disabled title="Verified OperatorCore receipt required">Install locked</Button>
              <Button variant="outline" onClick={() => void handlePostBuildDecision("save")}>Save</Button>
              <Button variant="outline" onClick={() => void handlePostBuildDecision("save_as")}>Save As</Button>
              <Button variant="secondary" onClick={() => void handlePostBuildDecision("cancel")}>Cancel</Button>
            </div>
            <p className="mt-3 text-[11px] text-muted-foreground">Cancel keeps the current session active. It does not delete the autosave recovery files.</p>
          </div>
        </div>
      ) : null}

      {recoveryPopup ? (
        <div className="mb-2">
          <div className="rounded-lg border border-border bg-card p-3">
            {(() => {
              const summary = recoverySummary(recoveryPopup);
              return (
                <>
            <div className="mb-3 flex items-center gap-2">
              <RotateCw className="h-5 w-5 text-primary" />
              <h2 className="text-base font-semibold">Restore unfinished NAILDE workspace?</h2>
            </div>
            <p className="text-sm text-muted-foreground">Power-loss/session recovery found a sandbox workspace that can be restored.</p>
            <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
              <div className="rounded border border-border bg-background/70 p-2">
                <div className="text-muted-foreground">Workspace</div>
                <div className="break-words font-semibold">{summary.workspaceId}</div>
              </div>
              <div className="rounded border border-border bg-background/70 p-2">
                <div className="text-muted-foreground">Status</div>
                <div className="font-semibold">{summary.status}</div>
              </div>
              <div className="rounded border border-border bg-background/70 p-2">
                <div className="text-muted-foreground">Saved</div>
                <div className="font-semibold">{summary.savedAt}</div>
              </div>
              <div className="rounded border border-border bg-background/70 p-2">
                <div className="text-muted-foreground">Authority</div>
                <div className="font-semibold">{summary.executionAuthority ? "Execution requested" : "Sandbox only"}</div>
              </div>
            </div>
            {summary.files.length ? (
              <div className="mt-3 rounded border border-border bg-background/70 p-2 text-xs">
                <div className="text-muted-foreground">Generated sandbox files</div>
                <div className="mt-1 flex flex-wrap gap-1">
                  {summary.files.map((file) => (
                    <span key={file} className="rounded border border-border px-2 py-1 font-mono text-[11px]">{file}</span>
                  ))}
                </div>
              </div>
            ) : null}
            <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-3">
              <Button onClick={() => void restoreWorkspace()} disabled={!summary.restoreAvailable}>Restore</Button>
              <Button variant="outline" onClick={() => setRecoveryPopup(null)}>Not Now</Button>
              <Button variant="secondary" onClick={() => setRecoveryPopup(null)}>Cancel</Button>
            </div>
                </>
              );
            })()}
          </div>
        </div>
      ) : null}
    {!pendingApprovals && <p className="p-2 text-sm text-muted-foreground">No pending workspace decisions.</p>}</>;
  const modeControl = <select aria-label="NAILDE interface mode" className="rounded border border-border bg-background px-2 py-1 text-xs" value={interfaceMode} onChange={e => {const value=e.target.value as typeof interfaceMode; setInterfaceMode(value); setNoviceMode(value === "beginner");}}><option value="beginner">Beginner</option><option value="developer">Developer</option><option value="engineering">Engineering</option></select>;
  if (interfaceMode === "beginner") return <div className="flex h-full min-h-0 flex-col overflow-auto bg-background text-foreground">
    <header className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border p-3">
      <Code2 className="h-5 w-5 text-primary"/><strong>Build an app</strong><span className="text-xs text-muted-foreground">NAILDE</span>
      <div className="ml-auto">{modeControl}</div>
    </header>
    <main className="mx-auto flex w-full max-w-3xl flex-col gap-4 p-4 sm:p-6">
      <section className="space-y-3">
        <h2 className="text-xl font-semibold">What would you like to build?</h2>
        <p className="text-sm text-muted-foreground">Describe your idea in your own words. Sarah can prepare a draft in a separate project area. Nothing is installed automatically.</p>
        <label className="block space-y-1 text-sm font-medium">Your idea
          <Textarea value={goal} onChange={e=>setGoal(e.target.value)} disabled={busy || Boolean(pendingApprovals)} placeholder="For example: Build a lightcycle game with two players." className="min-h-[100px] text-base"/>
        </label>
        <label className="block space-y-1 text-sm font-medium">Anything else? (optional)
          <Textarea value={prompt} onChange={e=>setPrompt(e.target.value)} disabled={busy || Boolean(pendingApprovals)} placeholder="For example: Make it easy to play with a keyboard." className="min-h-[80px]"/>
        </label>
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={()=>void runAutoBuild()} disabled={busy || !goal.trim() || Boolean(pendingApprovals)} className="min-h-11">{busy ? "Working…" : "Create draft"}</Button>
          {busy && <Button variant="outline" onClick={stopOperation}>Stop waiting</Button>}
        </div>
        <p className="text-xs text-muted-foreground">{pendingApprovals ? "Review the decision below before continuing." : !goal.trim() ? "Enter an idea to enable Create draft." : "You can review the draft and its test results before deciding what to do next."}</p>
      </section>
      {pendingApprovals > 0 && <section aria-label="Your approval required" className="rounded-lg border border-primary/50 bg-card p-3">
        <h2 className="mb-2 text-base font-semibold">Your decision is required ({pendingApprovals})</h2>
        <p className="mb-3 text-sm text-muted-foreground">Read the options carefully. Sarah will not choose for you.</p>
        {approvalContent}
      </section>}
      <section className="space-y-2 rounded-lg border border-border p-3" role="status" aria-live="polite">
        <h2 className="text-sm font-semibold">Project status</h2>
        <p className="text-sm">{busy ? "Waiting for the system to respond." : pendingApprovals ? "Waiting for your decision." : workspaceId ? "Project area available." : "No project area created yet."}</p>
        <p className="break-words text-xs text-muted-foreground">{logs[0]?.text || "No recent activity."}</p>
        <p className="text-xs text-muted-foreground">{status?.ok === true ? "Backend available" : "Backend connection not verified"} · Live writes locked</p>
      </section>
      {workspaceId && <details className="rounded-lg border border-border p-3">
        <summary className="cursor-pointer text-sm font-medium">Project files ({files.length})</summary>
        <div className="mt-2 max-h-48 overflow-auto text-sm">{files.length ? files.map(file=><div key={file.path} className="break-all py-1">{file.path}</div>) : <p className="text-muted-foreground">No project files loaded.</p>}</div>
        <p className="mt-2 text-xs text-muted-foreground">Switch to Developer mode to inspect or edit files.</p>
      </details>}
      <details className="rounded-lg border border-border p-3">
        <summary className="cursor-pointer text-sm font-medium">Test results and technical details</summary>
        <div className="mt-2 space-y-2">
          <h3 className="text-xs font-semibold">Validation</h3><pre className="max-h-48 overflow-auto whitespace-pre-wrap break-all text-xs">{validationText || "No validation result available."}</pre>
          <h3 className="text-xs font-semibold">Problems</h3><pre className="max-h-48 overflow-auto whitespace-pre-wrap break-all text-xs">{problemsText || "No problem report available."}</pre>
          <h3 className="text-xs font-semibold">System response</h3><pre className="max-h-48 overflow-auto whitespace-pre-wrap break-all text-xs">{outputText || "No response available."}</pre>
        </div>
      </details>
      <p className="text-xs text-muted-foreground">Developer and Engineering modes expose more tools, not extra execution permissions.</p>
    </main>
  </div>;
  if (interfaceMode !== "engineering") return <div className="flex h-full min-h-0 flex-col overflow-auto bg-background text-foreground">
    <header className="flex flex-wrap items-center gap-2 border-b border-border p-2"><Code2 className="h-5 w-5 text-primary"/><strong>NAILDE</strong>{modeControl}<span className="text-xs text-muted-foreground">Sandbox · no live apply</span><div className="ml-auto flex flex-wrap gap-2"><MiniButton onClick={createWorkspace} disabled={busy || Boolean(pendingApprovals)}>New project</MiniButton><MiniButton onClick={() => void runAutoBuild()} disabled={busy || !goal.trim() || Boolean(pendingApprovals)}>Build draft</MiniButton><MiniButton onClick={validateEditor} disabled={busy}>Validate</MiniButton>{busy && <MiniButton onClick={stopOperation}>Stop waiting</MiniButton>}<MiniButton onClick={refreshCore} disabled={busy}>Refresh</MiniButton></div></header>
    <nav className="flex flex-wrap gap-1 border-b border-border p-2" aria-label="Workbench views">{([ ["editor","Editor"],["explorer","Project"],["toolbox","Designer tools"],["agents","Agents"],["development_tools","Tools"],["settings","Settings"], ...(interfaceMode === "developer" ? [["blockforge","Agent Forge"],["search","Search"],["diff","Diff"],["sdk","SDK"],["governance","Governance"],["model_bay","Models"]] : []) ]).map(([id,label]) => <Button key={id} size="sm" variant={mainPanel === id ? "default" : "ghost"} onClick={() => setMainPanel(id)}>{label}</Button>)}<Button size="sm" variant="ghost" onClick={() => setCommandPaletteOpen(v=>!v)}>Commands</Button><Button size="sm" variant="ghost" onClick={() => setShowAssistant(v=>!v)}>{showAssistant ? "Hide assistant" : "Show assistant"}</Button><Button size="sm" variant={bottomPanel === "approvals" ? "default" : "outline"} onClick={() => setBottomPanel("approvals")}>Decisions ({pendingApprovals})</Button></nav>
    {commandPaletteOpen && <section className="border-b border-border p-2"><Input value={commandFilter} onChange={e=>setCommandFilter(e.target.value)} placeholder="Find a command" aria-label="Find a command"/><div className="max-h-40 overflow-auto">{filteredCommands.map(item=><button key={`${item.id}-${item.command}`} className="block w-full rounded px-2 py-1 text-left text-xs hover:bg-muted" onClick={()=>void runCommand(item)}>{item.label}</button>)}</div></section>}
    <div className="grid min-h-[420px] flex-1 gap-2 p-2 lg:grid-cols-[minmax(0,1fr)_minmax(250px,30%)]" style={showAssistant ? undefined : {gridTemplateColumns:"minmax(0,1fr)"}}>
      <section className="flex min-h-[360px] min-w-0 flex-col overflow-hidden rounded border border-border p-2"><div className="mb-2 flex items-center justify-between text-xs font-semibold"><span>{DEFAULT_WINDOWS[mainPanel]?.title || mainPanel}</span><span className="truncate text-muted-foreground">{workspaceId || "No workspace"}</span></div><div className="min-h-0 flex-1 overflow-auto">{panelContent(mainPanel)}</div></section>
      {showAssistant && <aside className="flex min-h-[280px] min-w-0 flex-col overflow-auto rounded border border-border p-2"><h2 className="mb-2 text-sm font-semibold">SarahMemory assistant</h2><label className="text-xs">Project objective<Input value={goal} onChange={e=>setGoal(e.target.value)} placeholder="What would you like to build?" /></label><label className="mt-2 flex min-h-[120px] flex-1 flex-col text-xs">Requirements<Textarea className="flex-1" value={prompt} onChange={e=>setPrompt(e.target.value)} placeholder="Optional details" /></label><div className="mt-2 flex flex-wrap gap-2"><MiniButton onClick={() => void runAutoBuild()} disabled={busy || !goal.trim() || Boolean(pendingApprovals)}>Build draft</MiniButton><MiniButton onClick={runThought} disabled={busy || !prompt.trim()}>Think</MiniButton><MiniButton onClick={prepareAgentMission} disabled={busy || !workspaceId}>Plan agent</MiniButton></div><p className="mt-2 text-xs text-muted-foreground">Draft, review, or launch supported agents through Terminal Bay. External tools optional.</p></aside>}
    </div>
    <section className="min-h-[180px] shrink-0 border-t border-border p-2"><div className="mb-2 flex flex-wrap gap-1">{[["output","Output"],["terminal","Terminal output"],["validation","Validation"],["problems","Problems"],["approvals",`Decisions (${pendingApprovals})`],["receipts","Activity"]].map(([id,label]) => <Button key={id} size="sm" variant={bottomPanel===id?"default":"ghost"} onClick={()=>setBottomPanel(id)}>{label}</Button>)}</div><div className="h-[180px] overflow-auto">{bottomPanel === "approvals" ? approvalContent : panelContent(bottomPanel)}</div></section>
    <footer className="flex flex-wrap gap-3 border-t border-border p-2 text-xs text-muted-foreground"><span>{status?.ok === true ? "Backend available" : "Backend not verified"}</span><span>Live writes locked</span><span>{busy ? "Working" : "Idle"}</span></footer>
  </div>;

  return (
    <div className="nailde-workbench relative h-full min-h-0 overflow-hidden bg-[#050814] text-foreground">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_left,rgba(34,211,238,0.18),transparent_28%),radial-gradient(circle_at_bottom_right,rgba(168,85,247,0.14),transparent_30%),linear-gradient(rgba(148,163,184,0.045)_1px,transparent_1px),linear-gradient(90deg,rgba(148,163,184,0.045)_1px,transparent_1px)] bg-[size:auto,auto,24px_24px,24px_24px]" />

      <div className="relative z-[10000] flex min-h-10 flex-wrap items-center gap-2 border-b border-slate-700 bg-[#101827]/95 px-2 shadow-sm backdrop-blur">
        <div className="flex items-center gap-2 pr-3">
          <div className="grid h-7 w-7 place-items-center rounded bg-cyan-500 text-slate-950"><Code2 className="h-4 w-4" /></div>
          <div>
            <div className="text-xs font-bold uppercase tracking-widest text-cyan-100">NAILDE Workbench</div>
            <div className="hidden text-[10px] uppercase tracking-[0.18em] text-slate-400 sm:block">VS Code navigation + VB6 toolbox/forms</div>
          </div>
        </div>
        <div className="flex h-10 min-w-0 flex-1 items-center overflow-x-auto">
          {menus.map((menu) => (
            <div key={menu.id || menu.label} className="relative h-full">
              <button className="h-full px-3 text-xs hover:bg-muted" onClick={() => setActiveMenu(activeMenu === menu.id ? null : String(menu.id || ""))}>
                {menu.label}
              </button>
              {activeMenu === menu.id ? (
                <div className="absolute left-0 top-10 z-[12000] w-72 rounded-md border border-border bg-popover p-1 shadow-xl">
                  {(menu.items || []).map((item) => (
                    <button key={item.id || item.label} className="flex w-full items-center justify-between rounded px-2 py-1.5 text-left text-xs hover:bg-muted" onClick={() => runCommand(item)}>
                      <span>{item.label}</span>
                      {item.shortcut ? <span className="text-[10px] text-muted-foreground">{item.shortcut}</span> : null}
                    </button>
                  ))}
                </div>
              ) : null}
            </div>
          ))}
        </div>
        <div className="ml-auto flex items-center gap-2">
          {modeControl}
          <Button size="sm" variant="outline" className="h-7 text-xs" onClick={() => setCommandPaletteOpen(true)}><Command className="mr-1 h-3 w-3" />Command</Button>
          <Button size="sm" variant="outline" className="hidden h-7 text-xs sm:inline-flex" onClick={persistLayout}>Save Layout</Button>
          <Button size="sm" variant="outline" className="hidden h-7 text-xs sm:inline-flex" onClick={resetLayout}>Reset</Button>
          {busy ? (
            <Button size="sm" variant="secondary" className="h-7 text-xs" onClick={stopOperation}>
              <Square className="mr-1 h-3 w-3" />Stop
            </Button>
          ) : null}
          <Button size="sm" variant="outline" className="h-7 text-xs" onClick={refreshCore} disabled={busy}>{busy ? <Loader2 className="mr-1 h-3 w-3 animate-spin" /> : <RefreshCw className="mr-1 h-3 w-3" />}Refresh</Button>
        </div>
      </div>

      <div className="absolute left-0 top-10 z-[9999] hidden h-[calc(100%-4.5rem)] w-12 flex-col items-center gap-2 border-r border-slate-700 bg-[#101827]/90 py-2 backdrop-blur md:flex">
        {Object.entries(ACTIVITY_TO_WINDOW).map(([activity, panel]) => {
          const Icon = PANEL_ICONS[panel] || Workflow;
          const isOpen = Boolean(windows[panel]?.open && !windows[panel]?.minimized);
          return (
            <button key={activity} className={cn("grid h-9 w-9 place-items-center rounded-md hover:bg-muted", isOpen && "bg-primary/15 text-primary")} onClick={() => openWindow(panel)} title={activity}>
              <Icon className="h-4 w-4" />
            </button>
          );
        })}
        <div className="mt-auto flex flex-col gap-2">
          <button className="grid h-9 w-9 place-items-center rounded-md hover:bg-muted" onClick={() => openWindow("receipts")} title="Receipts"><FileText className="h-4 w-4" /></button>
          <button className="grid h-9 w-9 place-items-center rounded-md hover:bg-muted" onClick={sendAvatarMessage} title="Avatar"><MonitorCog className="h-4 w-4" /></button>
        </div>
      </div>

      <div className="absolute bottom-8 left-0 right-0 top-[5.5rem] overflow-auto md:left-12 md:top-10">
        <div className="relative h-[980px] min-w-[1320px] xl:min-w-[1500px]">
          <div className="absolute left-4 top-4 right-4 grid grid-cols-2 gap-2 md:grid-cols-3 xl:grid-cols-6">
            <StatCard icon={ShieldCheck} label="Sandbox" value={status?.sandbox_first ? "ON" : "UNKNOWN"} detail="live files read-only" />
            <StatCard icon={Lock} label="Execution" value={status?.execution_authority ? "AUTH" : "FALSE"} detail="NAILDE cannot self-apply" />
            <StatCard icon={SlidersHorizontal} label="Weights" value="ISOLATED" detail="sandbox only" />
            <StatCard icon={Database} label="SDK" value={String(status?.sdk_count ?? "—")} detail="capability adapters" />
            <StatCard icon={FolderTree} label="Workspace" value={workspaceId || "none"} detail="sandbox write zone" />
            <StatCard icon={Cpu} label="DL" value={status?.dl_status?.ok ? "READY" : "UNKNOWN"} detail="no raw tensor edit" />
          </div>
          {Object.values(windows).map((win) => (
            <WindowFrame
              key={win.id}
              win={win}
              active={activeWindow === win.id}
              onFocus={focusWindow}
              onClose={closeWindow}
              onMinimize={minimizeWindow}
              onMaximize={maximizeWindow}
              onStartDrag={startDrag}
              onStartResize={startResize}
            >
              {panelContent(win.id)}
            </WindowFrame>
          ))}
        </div>
      </div>

      <div className="absolute bottom-0 left-0 right-0 z-[10000] flex h-8 items-center gap-3 overflow-x-auto whitespace-nowrap border-t border-slate-700 bg-[#101827]/95 px-3 text-[11px] text-slate-400 backdrop-blur md:left-12">
        <span>Workspace: {workspaceId || "none"}</span>
        <span>Sandbox: ON</span>
        <span>Live Write: BLOCKED</span>
        <span>Shell: FALSE</span>
        <span>Device Write: BLOCKED</span>
        <span>Production Tensor Edit: FALSE</span>
        <span>Global DLScreen Write: USER ONLY</span>
        <span className="ml-auto">{busy ? "Working…" : "Ready"}</span>
      </div>

      {Object.values(windows).filter((win) => win.open && win.minimized).length ? (
        <div className="absolute bottom-9 left-16 z-[12000] flex flex-wrap gap-1 rounded-md border border-border bg-card/95 p-1 shadow-xl">
          {Object.values(windows).filter((win) => win.open && win.minimized).map((win) => (
            <button key={win.id} className="rounded border border-border px-2 py-1 text-[11px] hover:bg-muted" onClick={() => focusWindow(win.id)}>{win.title}</button>
          ))}
        </div>
      ) : null}

      {commandPaletteOpen ? (
        <div className="absolute inset-0 z-[15000] bg-background/60 backdrop-blur-sm" onClick={() => setCommandPaletteOpen(false)}>
          <div className="mx-auto mt-20 w-[720px] rounded-xl border border-border bg-popover p-3 shadow-2xl" onClick={(e) => e.stopPropagation()}>
            <div className="mb-2 flex items-center gap-2">
              <Command className="h-4 w-4 text-primary" />
              <Input value={commandFilter} onChange={(e) => setCommandFilter(e.target.value)} placeholder="Type a NAILDE command…" className="h-9" autoFocus />
            </div>
            <ScrollArea className="h-[420px]">
              {filteredCommands.map((item) => (
                <button key={`${item.id}-${item.command}`} className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-sm hover:bg-muted" onClick={() => runCommand(item)}>
                  <span>{item.label}</span>
                  <span className="text-xs text-muted-foreground">{item.menu} · {item.command}</span>
                </button>
              ))}
            </ScrollArea>
          </div>
        </div>
      ) : null}
      {pendingApprovals > 0 && <div className="absolute bottom-10 right-3 z-[16000] max-h-[80%] w-[min(95%,640px)] overflow-auto rounded-lg border border-border bg-background p-3"><h2 className="mb-2 font-semibold">Approvals / workspace decisions</h2>{approvalContent}</div>}

    </div>
  );
}
