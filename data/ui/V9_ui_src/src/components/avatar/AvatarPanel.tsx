import { getThemeLearningSummary, getCivilizationVisualSnapshot, CIVILIZATION_ROLES, CITIZEN_COURSES, verifiedSimulationCount, getThemePracticeWords, type ThemeSceneId } from '@/lib/themeScenes';
// AvatarPanel.tsx
import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { Camera, ExternalLink, Maximize2, Monitor, UserRound, Settings2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { toast } from "sonner";

import { useSarahStore, getMediaMusicTempo, subscribeMediaMusicTempo } from "@/stores/useSarahStore";
import { usePreviewStore } from "@/stores/usePreviewStore";
import { probeWorldClient, type WorldClientGraphics } from "@/lib/worldResolution";
import { api, registerConversationalSelfBody, takeConversationalOutfitProposal, takePersonalPresentationProposal, type PersonalProfile, type AvatarEvolutionStatus, type AvatarEvolutionCandidate } from "@/lib/api";
import { apiFetch, getApiBase } from "@/lib/config";
import { useGLTF } from "@react-three/drei";
import { inspectLocalAvatarGlb, trainMotorTracking, motorTrackingLoss, inferStyleContext, type SelfInspection, type AvatarSelfStudio, type StyleContext, WARDROBE_PROFILES, contextualWardrobe, customWardrobeColor, readAvatarAppearancePreference, writeAvatarAppearancePreference, avatarAppearanceNeedsHigh, AVATAR_APPEARANCE_KEY, type AvatarAppearance, restoreCloset, retainCloset, type WardrobeProfile, type TextileDesign, restorePersonal, PERSONAL_KEY, PERSONAL_SCENES, PERSONAL_OUTFITS, choosePersonalPresentation, type PersonalPreferences, type PersonalInspection, type PersonalObserved, type PersonalScene, PERSONAL_ACTIVITIES } from "@/lib/avatarEmbodiment";

import { AvatarBackground } from "./AvatarBackground";
import { WebcamOverlay } from "./WebcamOverlay";
import { Avatar3D, AvatarSpec } from "./Avatar3D";

import sarahAvatarPng from "@/assets/sarah-avatar.png?w=640";

type LocalAvatarState = {
  mode: "avatar_2d" | "avatar_3d" | "desktop_mirror" | "media" | "idle";
  expression: string;
  speaking: boolean;
  listening: boolean;
  current_action?: string;
  spec?: AvatarSpec;
};


const DEFAULT_3D_SPEC: AvatarSpec = {
  renderMode: "gold_standard_avatar",
  modelUrl: "",
  backgroundType: "none",
  pose: "stand",
  gesture: "none",
  loaderState: "3D_LOADING",
  quality: "high",
  fpsCap: 30,
  lightingProfile: "high_end",
  shadowQuality: "high",
  stageOffsetY: -0.08,
  avatarOffsetY: -0.08,
  useRuntimeStage: true,
  materialMode: "high_end",
  runtimeVisualPriority: "gold_standard",
  goldStandardScale: 1.0,
  goldStandardYOffset: 0,
  goldStandardPanelBottomPx: 58,
  goldStandardPanelHeightPct: 92,
  meshFallbackUrl: "",
  bodyProfile: {
    profile_name: "SarahMemory_default_humanoid",
    height_m: 1.68,
    weight_kg_visual_target: 58.0,
    head_height_ratio: 0.132,
    shoulder_width_ratio: 0.245,
    hip_width_ratio: 0.190,
    leg_length_ratio: 0.515,
    arm_span_ratio: 1.0,
    center_of_mass_y_ratio: 0.55,
    rig_units: "meters",
    biological_plausibility: "visual_anatomy_reference_only",
    robot_mapping_status: "future_bridge_required_no_physical_actuation_here",
  },
};


function joinUrl(base: string, path: string): string {
  if (!base) return path;
  const b = base.endsWith("/") ? base.slice(0, -1) : base;
  const p = path.startsWith("/") ? path : `/${path}`;
  return `${b}${p}`;
}

// R18 display-only mirror. The browser's native source picker authorizes only
// this local preview. No frames are sent to the backend, Vision, or an agent.
function DesktopMirrorView({ enabled }: { enabled: boolean }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const generation = useRef(0);
  const [active, setActive] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const local = ["127.0.0.1", "localhost", "[::1]"].includes(window.location.hostname);
  const available = local && window.isSecureContext && typeof navigator.mediaDevices?.getDisplayMedia === "function";
  const release = () => {
    generation.current++;
    const old = streamRef.current;
    streamRef.current = null;
    old?.getTracks().forEach(track => track.stop());
    if (videoRef.current) videoRef.current.srcObject = null;
  };
  const stop = () => { release(); setActive(false); setPending(false); };
  useEffect(() => {
    if (!enabled) { stop(); setError(""); }
    const pageExit = () => stop();
    const visibility = () => { if (document.hidden && streamRef.current) stop(); };
    document.addEventListener("visibilitychange", visibility);
    window.addEventListener("pagehide", pageExit);
    return () => { window.removeEventListener("pagehide", pageExit); document.removeEventListener("visibilitychange", visibility); release(); };
  }, [enabled]);
  const start = async () => {
    if (!enabled || !available || pending || streamRef.current) return;
    const request = ++generation.current;
    setError(""); setPending(true);
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({video: {frameRate: {ideal: 8, max: 15}, width: {ideal: 1280}, height: {ideal: 720}}, audio: false});
      if (request !== generation.current || !videoRef.current) { stream.getTracks().forEach(t => t.stop()); return; }
      streamRef.current = stream;
      stream.getVideoTracks().forEach(track => track.addEventListener("ended", () => {
        if (streamRef.current === stream) stop();
      }, {once: true}));
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      if (request === generation.current) setActive(true);
    } catch (err) {
      if (request === generation.current) { stop(); setError(err instanceof Error ? err.message : "Screen sharing was not started."); }
    } finally { if (request === generation.current) setPending(false); }
  };
  if (!enabled) return null;
  return <div className="absolute inset-0 z-10 flex items-center justify-center bg-background">
    <video ref={videoRef} className={cn("h-full w-full object-contain", !active && "invisible")} autoPlay playsInline muted />
    <div className={cn("absolute flex flex-col items-center gap-2 p-3 text-center", active ? "left-2 top-9 rounded bg-slate-950/90 text-white" : "inset-0 justify-center")}>
      <div className="text-sm">{active ? "Desktop Mirror — local preview" : "Desktop Mirror"}</div>
      {!active && <div className="max-w-xs text-xs text-muted-foreground">Choose a screen or window in the browser's sharing dialog. Frames stay in this browser; no AI access or desktop control is granted.</div>}
      {!available && <div className="text-xs">Requires a supported browser on the local loopback address.</div>}
      {error && <div role="alert" className="max-w-xs text-xs">{error}</div>}
      {active || pending ? <Button size="sm" variant="outline" onClick={stop}>{active ? "Stop sharing" : "Cancel preview"}</Button> : <Button size="sm" onClick={() => void start()} disabled={!available}>Share screen</Button>}
    </div>
  </div>;
}

function useCompactAvatarViewport(): boolean {
  const [compact, setCompact] = useState(() => {
    if (typeof window === "undefined") return false;
    return window.matchMedia("(max-width: 768px), (orientation: portrait)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const query = window.matchMedia("(max-width: 768px), (orientation: portrait)");
    const update = () => setCompact(query.matches);
    update();
    if (typeof query.addEventListener === "function") {
      query.addEventListener("change", update);
      return () => query.removeEventListener("change", update);
    }
    query.addListener(update);
    return () => query.removeListener(update);
  }, []);

  return compact;
}

type AvatarSurfaceBoundaryProps = {
  children: React.ReactNode;
  fallback: React.ReactNode;
  onFailure?: (error: Error) => void;
  worldMode?: boolean;
  onRetry?: () => void;
  onExitWorld?: () => void;
  onUse2D?: () => void;
};

type AvatarSurfaceBoundaryState = {
  hasError: boolean;
  errorMessage?: string;
};

class AvatarSurfaceBoundary extends React.Component<AvatarSurfaceBoundaryProps, AvatarSurfaceBoundaryState> {
  constructor(props: AvatarSurfaceBoundaryProps) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(error: unknown): AvatarSurfaceBoundaryState {
    return { hasError: true, errorMessage: (error instanceof Error ? error.message : String(error)).slice(0, 500) };
  }

  componentDidCatch(error: Error) {
    // Prevent a 3D/mobile render failure from taking down the whole mobile shell.
    // The avatar falls back to the 2D surface and the backend remains authoritative.
    // eslint-disable-next-line no-console
    console.warn("[AvatarPanel] Render surface fallback activated:", error);
    this.props.onFailure?.(error);
  }


  render() {
    if (this.state.hasError && this.props.worldMode) return (
      <div role="alert" className="flex h-full w-full flex-col items-center justify-center gap-3 p-4 text-center text-cyan-100">
        <strong>SarahMemoryWorld could not initialize.</strong>
        <p className="max-w-lg break-words text-xs text-slate-300">{this.state.errorMessage || "Unknown rendering error"}</p>
        <div className="flex flex-wrap justify-center gap-2"><Button size="sm" variant="outline" onClick={this.props.onRetry}>Retry World</Button><Button size="sm" variant="outline" onClick={this.props.onUse2D}>Use 2D World overview</Button><Button size="sm" variant="outline" onClick={this.props.onExitWorld}>Return to Avatar</Button></div>
        <p className="text-xs text-slate-400">The existing learning checkpoint and avatar assets have not been erased.</p>
      </div>
    );
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

function Avatar2DImageSurface({
  src,
  speaking = false,
  listening = false,
  expression = "neutral",
  onLoad,
  onError,
}: {
  src: string;
  speaking?: boolean;
  listening?: boolean;
  expression?: string;
  onLoad: () => void;
  onError: () => void;
}) {
  const expressionText = String(expression || "neutral").toLowerCase();
  return (
    <div
      className={cn(
        "relative flex h-full w-full items-center justify-center overflow-hidden bg-transparent",
        speaking && "sarah-avatar-speaking",
        listening && !speaking && "sarah-avatar-listening",
        expressionText.includes("happy") && "sarah-avatar-happy",
      )}
    >
      <img
        src={src}
        alt="Sarah AI Avatar"
        fetchPriority="high"
        width={1254}
        height={1254}
        className={cn(
          "h-full w-full max-h-full max-w-full object-contain opacity-100 transition-all duration-150",
          speaking && "scale-[1.012]",
          listening && !speaking && "scale-[1.006]",
        )}
        draggable={false}
        onLoad={onLoad}
        onError={onError}
      />
      {(speaking || listening) && (
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_36%,rgba(34,211,238,0.22),transparent_38%)]" />
      )}
      <div className="pointer-events-none absolute bottom-2 right-2 rounded border border-cyan-500/20 bg-slate-950/70 px-1.5 py-0.5 text-[10px] text-cyan-100/70">
        {speaking ? "Browser/Server Voice Active" : listening ? "Listening Motion" : "2D Fallback"}
      </div>
    </div>
  );
}

type MorphImageEntry = { url: string; image: HTMLImageElement; loadedAt: number };

type Avatar2DMorphSurfaceProps = {
  worldRef?: React.RefObject<HTMLCanvasElement>;
  src: string;
  speaking: boolean;
  listening: boolean;
  expression: string;
  onLoad: () => void;
  onError: () => void;
};

function Avatar2DMorphSurface({ src, speaking, listening, expression, onLoad, onError, worldRef }: Avatar2DMorphSurfaceProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const workCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const historyCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cacheRef = useRef<Map<string, MorphImageEntry>>(new Map());
  const currentRef = useRef<MorphImageEntry | null>(null);
  const previousRef = useRef<MorphImageEntry | null>(null);
  const pendingSrcRef = useRef<string>(src);
  const transitionRef = useRef({ started: 0, duration: 560, lockedUntil: 0 });
  const rafRef = useRef<number | null>(null);
  const lastDrawRef = useRef<number>(0);
  const fallbackSrcRef = useRef<string>(src);
  const stableFrameReadyRef = useRef(false);
  const [canvasFailed, setCanvasFailed] = useState(false);

  const clamp = (v: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
  const smootherstep = (t: number) => {
    const x = clamp(t);
    return x * x * x * (x * (x * 6 - 15) + 10);
  };

  const ensureOffscreen = (ref: React.MutableRefObject<HTMLCanvasElement | null>, width: number, height: number) => {
    if (!ref.current) ref.current = document.createElement("canvas");
    if (ref.current.width !== width || ref.current.height !== height) {
      ref.current.width = width;
      ref.current.height = height;
    }
    return ref.current;
  };

  const drawContained = (
    ctx: CanvasRenderingContext2D,
    img: HTMLImageElement,
    width: number,
    height: number,
    alpha: number,
    phase: number,
    emphasis: number,
  ) => {
    const iw = img.naturalWidth || img.width || 1;
    const ih = img.naturalHeight || img.height || 1;
    const bodyStability = speaking ? 0.25 : listening ? 0.42 : 0.55;
    const scalePulse = 0.0025 * Math.sin(phase * Math.PI * 2) * emphasis * bodyStability;
    const scale = Math.min(width / iw, height / ih) * (1 + scalePulse);
    const dw = iw * scale;
    const dh = ih * scale;
    const bob = Math.sin(phase * Math.PI * 2) * 0.75 * emphasis * bodyStability;
    const x = (width - dw) / 2;
    const y = (height - dh) / 2 + bob;
    ctx.globalAlpha = clamp(alpha);
    ctx.drawImage(img, x, y, dw, dh);
    ctx.globalAlpha = 1;
  };

  const acceptTarget = (entry: MorphImageEntry, cleanSrc: string) => {
    const now = performance.now();
    const transition = transitionRef.current;
    const elapsed = now - transition.started;
    const progress = transition.started ? elapsed / Math.max(1, transition.duration) : 1;
    const urgent = speaking || listening;

    if (
      currentRef.current &&
      currentRef.current.url !== cleanSrc &&
      now < transition.lockedUntil &&
      progress < 0.72 &&
      !urgent
    ) {
      pendingSrcRef.current = cleanSrc;
      return;
    }

    previousRef.current = currentRef.current || entry;
    currentRef.current = entry;
    const duration = speaking ? 460 : listening ? 540 : 680;
    transitionRef.current = {
      started: now,
      duration,
      lockedUntil: now + Math.max(320, duration * 0.72),
    };
  };

  useEffect(() => {
    let cancelled = false;
    const cleanSrc = String(src || "").trim();
    if (!cleanSrc) return;
    fallbackSrcRef.current = cleanSrc;
    pendingSrcRef.current = cleanSrc;

    const cached = cacheRef.current.get(cleanSrc);
    if (cached) {
      acceptTarget(cached, cleanSrc);
      onLoad();
      return;
    }

    const img = new Image();
    img.decoding = "async";
    img.loading = "eager";
    img.onload = () => {
      if (cancelled) return;
      const entry = { url: cleanSrc, image: img, loadedAt: Date.now() };
      cacheRef.current.set(cleanSrc, entry);
      // Bounded hot cache. Keep current/pending states and avoid decode churn.
      if (cacheRef.current.size > 20) {
        const keep = new Set([cleanSrc, currentRef.current?.url, previousRef.current?.url, pendingSrcRef.current].filter(Boolean));
        for (const key of Array.from(cacheRef.current.keys())) {
          if (cacheRef.current.size <= 14) break;
          if (!keep.has(key)) cacheRef.current.delete(key);
        }
      }
      acceptTarget(entry, cleanSrc);
      setCanvasFailed(false);
      onLoad();
    };
    img.onerror = () => {
      if (cancelled) return;
      setCanvasFailed(true);
      onError();
    };
    img.src = cleanSrc;
    return () => {
      cancelled = true;
    };
  // Deliberately keyed to avatar state inputs only. Parent onLoad/onError lambdas change every render.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, speaking, listening]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap || canvasFailed) return;

    const render = (now: number) => {
      rafRef.current = requestAnimationFrame(render);
      const fps = speaking ? 22 : listening ? 16 : 10;
      if (now - lastDrawRef.current < 1000 / fps) return;
      lastDrawRef.current = now;

      const rect = wrap.getBoundingClientRect();
      const cssW = Math.max(1, Math.floor(rect.width));
      const cssH = Math.max(1, Math.floor(rect.height));
      const dpr = Math.min(1.5, window.devicePixelRatio || 1);
      const w = Math.max(1, Math.floor(cssW * dpr));
      const h = Math.max(1, Math.floor(cssH * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;
        stableFrameReadyRef.current = false;
      }

      const ctx = canvas.getContext("2d", { alpha: false });
      if (!ctx) {
        setCanvasFailed(true);
        onError();
        return;
      }
      const work = ensureOffscreen(workCanvasRef, w, h);
      const history = ensureOffscreen(historyCanvasRef, w, h);
      const workCtx = work.getContext("2d", { alpha: false });
      const historyCtx = history.getContext("2d", { alpha: false });
      if (!workCtx || !historyCtx) return;

      const current = currentRef.current;
      const previous = previousRef.current;
      workCtx.imageSmoothingEnabled = true;
      workCtx.imageSmoothingQuality = "high";
      historyCtx.imageSmoothingEnabled = true;
      historyCtx.imageSmoothingQuality = "high";
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";

      // Alpha-edge guard: use a stable dark backdrop before blending transparent WebP assets.
      workCtx.globalAlpha = 1;
      workCtx.fillStyle = "#020617";
      workCtx.fillRect(0, 0, w, h);
      // Composite the same already-rendered ecosystem under the 2D sprite. The
      // opaque backing and existing temporal stabilizer are preserved.
      const world=worldRef?.current;
      if(world&&world.width>0&&world.height>0)workCtx.drawImage(world,0,0,w,h);

      const transition = transitionRef.current;
      const t = clamp((now - transition.started) / Math.max(1, transition.duration));
      const eased = smootherstep(t);
      const exp = String(expression || "").toLowerCase();
      const energy = speaking ? 1 : listening ? 0.55 : exp.includes("thinking") || exp.includes("ponder") ? 0.42 : 0.22;
      const phase = (now / (speaking ? 840 : 2800)) % 1;

      if (previous?.image && current?.image && previous.url !== current.url && t < 1) {
        drawContained(workCtx, previous.image, w, h, 1 - eased, phase, energy);
        drawContained(workCtx, current.image, w, h, eased, phase + 0.08, energy);
      } else if (current?.image) {
        drawContained(workCtx, current.image, w, h, 1, phase, energy);
      }

      // Region-biased speech/life overlay. This avoids hard speaking_soft/open texture thrash.
      if (speaking || listening) {
        const pulse = speaking ? 0.045 + 0.035 * Math.sin(now / 115) : 0.025 + 0.02 * Math.sin(now / 240);
        const grad = workCtx.createRadialGradient(w * 0.5, h * 0.42, 0, w * 0.5, h * 0.42, Math.max(w, h) * 0.42);
        grad.addColorStop(0, `rgba(34,211,238,${pulse})`);
        grad.addColorStop(1, "rgba(34,211,238,0)");
        workCtx.fillStyle = grad;
        workCtx.fillRect(0, 0, w, h);
      }

      // Temporal anti-flicker stabilizer: blend the new morph frame with the previous stable output.
      if (!stableFrameReadyRef.current) {
        historyCtx.drawImage(work, 0, 0);
        stableFrameReadyRef.current = true;
      } else {
        const previousWeight = speaking ? 0.74 : listening ? 0.80 : 0.86;
        historyCtx.globalAlpha = previousWeight;
        historyCtx.drawImage(history, 0, 0);
        historyCtx.globalAlpha = 1 - previousWeight;
        historyCtx.drawImage(work, 0, 0);
        historyCtx.globalAlpha = 1;
      }

      ctx.drawImage(history, 0, 0);
    };

    rafRef.current = requestAnimationFrame(render);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [speaking, listening, expression, canvasFailed, worldRef]);

  if (canvasFailed) {
    return (
      <Avatar2DImageSurface
        src={fallbackSrcRef.current || src}
        speaking={speaking}
        listening={listening}
        expression={expression}
        onLoad={onLoad}
        onError={onError}
      />
    );
  }

  return (
    <div ref={wrapRef} className="relative flex h-full w-full items-center justify-center overflow-hidden bg-slate-950">
      <canvas ref={canvasRef} className="h-full w-full max-h-full max-w-full object-contain" aria-label="Sarah AI Avatar MorphShader LiveLoop" />
      <div className="pointer-events-none absolute bottom-2 right-2 rounded border border-cyan-500/20 bg-slate-950/70 px-1.5 py-0.5 text-[10px] text-cyan-100/70">
        MorphShader RAM
      </div>
    </div>
  );
}

function ScreenHeader({ icon, title, right }: { icon: React.ReactNode; title: string; right?: React.ReactNode }) {
  return (
    <div className="pointer-events-none absolute left-3 right-3 top-3 z-30 flex items-center justify-between">
      <div className="flex items-center gap-2 rounded-md border border-cyan-500/20 bg-slate-950/95 px-2 py-1 text-xs text-cyan-100 shadow-lg backdrop-blur">
        {icon}
        <span>{title}</span>
      </div>
      {right}
    </div>
  );
}

type SessionAvatarAsset={url:string;name:string;detail:string};
function useSessionAvatarAsset(kind:"glb"|"atlas"){
  const [asset,setAsset]=useState<SessionAvatarAsset|null>(null),[error,setError]=useState("");
  const revision=useRef(0);
  useEffect(()=>()=>{revision.current++;},[]);
  useEffect(()=>()=>{if(asset){if(kind==="glb")useGLTF.clear(asset.url);URL.revokeObjectURL(asset.url);}},[asset,kind]);
  const clear=()=>{revision.current++;setAsset(null);setError("");};
  async function choose(file:File|undefined){
    if(!file)return;const token=++revision.current;setError("Inspecting local asset…");
    try{
      let detail="";
      if(kind==="glb"){
        if(!/\.glb$/i.test(file.name)||file.size>64*1024*1024)throw Error("Select a self-contained GLB up to 64 MiB.");
        const info=inspectLocalAvatarGlb(await file.arrayBuffer());detail=`${info.vertices.toLocaleString()} vertices · ${info.clips} clips · ${info.skins} skins`;
      }else{
        // PNG only for this bounded atlas import. Inspect header before image decode.
        if(file.type!=="image/png"||file.size<24||file.size>8*1024*1024)throw Error("Select a compatible PNG atlas up to 8 MiB.");
        const bytes=new DataView(await file.slice(0,24).arrayBuffer());
        if(bytes.getUint32(0)!==0x89504e47||bytes.getUint32(4)!==0x0d0a1a0a||bytes.getUint32(12)!==0x49484452||!bytes.getUint32(16)||!bytes.getUint32(20)||bytes.getUint32(16)>4096||bytes.getUint32(20)>4096)throw Error("Invalid PNG or dimensions exceed 4096px.");
        const bitmap=await createImageBitmap(file);try{detail=`${bitmap.width} × ${bitmap.height}`;}finally{bitmap.close();}
      }
      if(token!==revision.current)return;
      const url=URL.createObjectURL(new Blob([file],{type:kind==="glb"?"model/gltf-binary":"image/png"}));
      setAsset({url,name:file.name.slice(0,120),detail});setError("");return true;
    }catch(e){if(token===revision.current)setError(e instanceof Error?e.message:"Asset inspection failed.");}
  }
  return {asset,error,choose,clear};
}

function isLocalAvatarService(){try{const u=new URL(getApiBase(),window.location.href);return u.origin===window.location.origin&&["127.0.0.1","localhost","[::1]"].includes(u.hostname)&&u.pathname==="/"&&!u.username&&!u.password;}catch{return false;}}

const AVATAR_AUTO_RETAIN_KEY="sarah.avatar.autoRetain.v1";
let avatarAutoRetainSession:boolean|undefined;
function readAvatarAutoRetain():boolean {
  if(avatarAutoRetainSession!==undefined)return avatarAutoRetainSession;
  try{return localStorage.getItem(AVATAR_AUTO_RETAIN_KEY)!=="0";}catch{return true;}
}

const AVATAR_OPTION_SECTIONS = [
  ["display", "Display & graphics"],
  ["appearance", "Appearance"],
  ["wardrobe", "Wardrobe & closet"],
  ["environment", "Rooms & activities"],
  ["world", "World & citizens"],
  ["learning", "Learning & cognition"],
  ["studio", "Avatar studio"],
  ["diagnostics", "Diagnostics"],
] as const;
type AvatarOptionSection = typeof AVATAR_OPTION_SECTIONS[number][0];

function AvatarOptionGroup({title, children}: {title:string; children:React.ReactNode}) {
  return <section className="min-w-0 space-y-2.5 rounded-lg border border-border bg-card p-3">
    <h3 className="text-sm font-semibold text-card-foreground">{title}</h3>
    {children}
  </section>;
}

export function AvatarPanel({acceptWorldLaunch=false,onWorldViewChange}: {acceptWorldLaunch?:boolean;onWorldViewChange?:(visible:boolean)=>void} = {}) {
  const worldRef=useRef<HTMLCanvasElement>(null);
  const [optionsOpen,setOptionsOpen]=useState(false);
  const [optionsSection,setOptionsSection]=useState<AvatarOptionSection>("display");
  const optionsId=React.useId();
  const optionsButtonRef=useRef<HTMLButtonElement>(null);
  const optionsCloseRef=useRef<HTMLButtonElement>(null);
  const closeOptions=useCallback(()=>{setOptionsOpen(false);optionsButtonRef.current?.focus();},[]);
  useEffect(()=>{
    if(!optionsOpen)return;
    optionsCloseRef.current?.focus();
    const onKey=(event:KeyboardEvent)=>{if(event.key==="Escape"&&!event.defaultPrevented){event.preventDefault();closeOptions();}};
    window.addEventListener("keydown",onKey);
    return()=>window.removeEventListener("keydown",onKey);
  },[optionsOpen,closeOptions]);
  const [selfStyleEnabled,setSelfStyleEnabled]=useState(true);
  const [personal,setPersonal]=useState<PersonalPreferences>(()=>{try{return restorePersonal(localStorage.getItem(PERSONAL_KEY));}catch{return restorePersonal(null);}});
  const personalRef=useRef(personal);
  const [personalProposal,setPersonalProposal]=useState<PersonalProfile>();
  const [worldBuildJob,setWorldBuildJob]=useState<string>();
  const [worldBuildBusy,setWorldBuildBusy]=useState(false);
  const [personalNote,setPersonalNote]=useState("");
  const [waveRequest,setWaveRequest]=useState(0);
  const waveSequence=useRef(0);
  const finishWave=useCallback((id:number)=>setWaveRequest(current=>current===id?0:current),[]);
  useEffect(()=>{if(!waveRequest)return;const timer=window.setTimeout(()=>finishWave(waveRequest),12000);return()=>window.clearTimeout(timer);},[waveRequest,finishWave]);
  const [personalInspection,setPersonalInspection]=useState<PersonalInspection>();
  const [personalActivity,setPersonalActivity]=useState<PersonalObserved>("idle");
  const [observedPersonalRoom,setObservedPersonalRoom]=useState<PersonalScene|null>(null);
  const savePersonal=(next:PersonalPreferences)=>{
    const clean=restorePersonal(JSON.stringify(next));const old=personalRef.current;personalRef.current=clean;setPersonal(clean);
    if(old.outfit!==clean.outfit||old.scene!==clean.scene||old.glasses!==clean.glasses||old.shoes!==clean.shoes)setPersonalInspection(undefined);
    try{localStorage.setItem(PERSONAL_KEY,JSON.stringify(clean));setPersonalNote("Local wardrobe preference saved.");}
    catch{setPersonalNote("Storage unavailable; preference retained in this session.");}
  };
  useEffect(()=>{const receive=()=>{
    const profile=takePersonalPresentationProposal();if(!profile)return;
    if(!isLocalAvatarService())return;
    if(profile==="wave"){setWaveRequest(++waveSequence.current);setPersonalNote("Local wave animation requested.");return;}
    if(profile==="world_build"){setPersonalProposal(profile);setOptionsSection("world");setOptionsOpen(true);setPersonalNote("Review the original botanical pavilion design before generating a mesh.");return;}
    const current=personalRef.current,plan=choosePersonalPresentation(profile,current);
    if(!plan){setPersonalNote("Suggested outfit is not allowed by your wardrobe preferences.");return;}
    if(current.auto){savePersonal(plan);setPersonalNote("Applied your opt-in contextual presentation preference; waiting for body verification.");}
    else{setPersonalProposal(profile);setOptionsSection("wardrobe");setOptionsOpen(true);setPersonalNote("Sarah has a presentation suggestion for your review.");}
  };window.addEventListener("sarah-avatar-personal-proposal",receive);receive();return()=>window.removeEventListener("sarah-avatar-personal-proposal",receive);},[]);
  const [selfReview,setSelfReview]=useState(0);
  const [stylePreference,setStylePreference]=useState(0);
  const [styleOverride,setStyleOverride]=useState<StyleContext|"auto">("auto");
  const [wardrobeProfile,setWardrobeProfile]=useState<WardrobeProfile|"auto">("auto");
  const [closet,setCloset]=useState<TextileDesign[]>(()=>{try{return localStorage.getItem("sarah.avatar.closet.enabled")==="1"?restoreCloset(localStorage.getItem("sarah.avatar.closet.v1")):[];}catch{return [];}});
  const [persistCloset,setPersistCloset]=useState(()=>{try{return localStorage.getItem("sarah.avatar.closet.enabled")==="1";}catch{return false;}});
  const [savedRecipe,setSavedRecipe]=useState<TextileDesign|undefined>();
  const [appearance,setAppearance]=useState<AvatarAppearance>(()=>readAvatarAppearancePreference());
  const [hairColor,setHairColor]=useState(appearance.hair??'#632740'),[skinColor,setSkinColor]=useState(appearance.skin??'#d9aa90');
  const appearanceRef=useRef(appearance);
  const [appearanceStatus,setAppearanceStatus]=useState('Saved appearance is restored when a compatible 3D body loads.');
  const applyAppearance=(next:AvatarAppearance)=>{const saved=writeAvatarAppearancePreference(next);appearanceRef.current=saved.value;setAppearance(saved.value);if(!saved.value.hair&&!saved.value.skin){setHairColor('#632740');setSkinColor('#d9aa90');}setAppearanceStatus(saved.persisted?'Appearance saved on this browser.':'Local storage unavailable; appearance retained for this session only.');setSelfReview(n=>n+1);window.dispatchEvent(new Event('sarah-avatar-appearance'));};
  useEffect(()=>{const sync=()=>{const saved=readAvatarAppearancePreference();if(JSON.stringify(appearanceRef.current)===JSON.stringify(saved))return;appearanceRef.current=saved;setAppearance(saved);setHairColor(saved.hair??'#632740');setSkinColor(saved.skin??'#d9aa90');};const onStorage=(event:StorageEvent)=>{if(event.key===AVATAR_APPEARANCE_KEY||event.key===null)sync();};window.addEventListener('storage',onStorage);window.addEventListener('sarah-avatar-appearance',sync);return()=>{window.removeEventListener('storage',onStorage);window.removeEventListener('sarah-avatar-appearance',sync);};},[]);
  const [garmentColor,setGarmentColor]=useState("#315d88"),[trimColor,setTrimColor]=useState("#70ddff");
  const [closetStatus,setClosetStatus]=useState("");
  const [selfInspection,setSelfInspection]=useState<SelfInspection>({status:"Waiting for R32 installed body."});
  useEffect(()=>{if(selfInspection.recipe)setCloset(old=>retainCloset(old,selfInspection.recipe!));},[selfInspection.recipe]);
  useEffect(()=>{try{if(persistCloset){localStorage.setItem("sarah.avatar.closet.v1",JSON.stringify({version:1,recipes:closet}));localStorage.setItem("sarah.avatar.closet.enabled","1");setClosetStatus("Closet saved on this browser.");}else{localStorage.removeItem("sarah.avatar.closet.v1");localStorage.removeItem("sarah.avatar.closet.enabled");setClosetStatus("Session-only closet.");}}catch{setClosetStatus("Local storage unavailable; session-only closet.");}},[closet,persistCloset]);
  const [exercise,setExercise]=useState("");
  const [exerciseRequest,setExerciseRequest]=useState(0);
  const [cameraFocus,setCameraFocus]=useState(false);
  const viewportRef=useRef<HTMLElement>(null),viewportDialog=useRef<HTMLDialogElement>(null);
  const [viewportPopped,setViewportPopped]=useState(false),[viewportFullscreen,setViewportFullscreen]=useState(false);
  useEffect(()=>{const sync=()=>setViewportFullscreen(document.fullscreenElement===viewportRef.current);document.addEventListener("fullscreenchange",sync);return()=>document.removeEventListener("fullscreenchange",sync);},[]);
  // Keep the existing default; a user-selected pause survives panel remounts.
  const [autoRetain,setAutoRetain]=useState(readAvatarAutoRetain);
  const saveAutoRetain=(enabled:boolean)=>{
    avatarAutoRetainSession=enabled;
    try{localStorage.setItem(AVATAR_AUTO_RETAIN_KEY,enabled?"1":"0");}catch{/* session only */}
    window.dispatchEvent(new Event("sarah-avatar-auto-retain"));
  };
  const [autoStatus,setAutoStatus]=useState(()=>autoRetain?"Avatar self-evaluation ready.":"Automatic learning paused.");
  const autoAttempted=useRef(new Set<string>());
  const autoRunning=useRef(false);
  useEffect(()=>{
    const sync=()=>{
      const next=readAvatarAutoRetain();
      setAutoRetain(next);
      if(next){autoAttempted.current.clear();setAutoStatus("Avatar self-evaluation enabled.");}
      else setAutoStatus("Automatic learning paused; an already accepted CORE request may finish.");
    };
    const onStorage=(event:StorageEvent)=>{if(event.key===AVATAR_AUTO_RETAIN_KEY||event.key===null){avatarAutoRetainSession=undefined;sync();}};
    window.addEventListener("sarah-avatar-auto-retain",sync);
    window.addEventListener("storage",onStorage);
    return()=>{window.removeEventListener("sarah-avatar-auto-retain",sync);window.removeEventListener("storage",onStorage);};
  },[]);
  const modelQuality=useSarahStore(s=>s.settings.avatarModelQuality??"auto");
  const backgroundMode=useSarahStore(s=>s.settings.avatarBackgroundMode??"light");
  const updateSettings=useSarahStore(s=>s.updateSettings);
  const [autoHighFailed,setAutoHighFailed]=useState(false);
  const [customImage,setCustomImage]=useState<File|null>(null);
  const [avatarImageError,setAvatarImageError]=useState("");
  const bodyAsset=useSessionAvatarAsset("glb"),guestAsset=useSessionAvatarAsset("glb"),atlasAsset=useSessionAvatarAsset("atlas");
  const [evolutionStatus,setEvolutionStatus]=useState<AvatarEvolutionStatus|null>(null);
  const [evolutionSelected,setEvolutionSelected]=useState("");
  const [evolutionConsent,setEvolutionConsent]=useState(false);
  const [evolutionError,setEvolutionError]=useState("");
  const [evolutionBusy,setEvolutionBusy]=useState(false);
  const [evolutionAsset,setEvolutionAsset]=useState<{url:string;id:string}|null>(null);
  const evolutionRequest=useRef(0),evolutionFetch=useRef<AbortController|null>(null);
  const evolutionPreference="sarah.avatar.evolution.selected.v1";
  const savedEvolutionAttempted=useRef(false);
  useEffect(()=>()=>{evolutionRequest.current++;evolutionFetch.current?.abort();},[]);
  useEffect(()=>()=>{if(evolutionAsset){useGLTF.clear(evolutionAsset.url);URL.revokeObjectURL(evolutionAsset.url);}},[evolutionAsset]);
  const evolutionRecord=evolutionStatus?.candidates?.find(c=>c.job_id===evolutionSelected);
  const evolutionCanUse=isLocalAvatarService()&&!bodyAsset.asset&&!atlasAsset.asset&&modelQuality!=="low";
  function restoreEvolution(){
    evolutionRequest.current++;evolutionFetch.current?.abort();setEvolutionBusy(false);setEvolutionAsset(null);setEvolutionError("");
    try{localStorage.removeItem(evolutionPreference);}catch{}
  }
  async function activateEvolution(candidate:AvatarEvolutionCandidate,remember=true){
    if(!isLocalAvatarService()||bodyAsset.asset||atlasAsset.asset||candidate.status!=="completed"||candidate.evidence?.rig_preserved!==true)return;
    const art=candidate.artifacts.find(a=>a.filename==="avatar.glb");
    const token=++evolutionRequest.current;evolutionFetch.current?.abort();const abort=new AbortController();evolutionFetch.current=abort;
    setEvolutionBusy(true);setEvolutionError("");
    const timer=window.setTimeout(()=>abort.abort(),90000);
    try{
      if(!art||!Number.isSafeInteger(art.size_bytes)||art.size_bytes<20||art.size_bytes>128*1024*1024||!/^[a-f0-9]{64}$/.test(art.sha256))throw Error("Invalid candidate manifest.");
      const url=api.media.avatarEvolutionArtifactUrl(candidate.job_id,"avatar.glb",true);
      const response=await fetch(url,{credentials:"include",redirect:"error",cache:"no-store",signal:abort.signal});
      if(!response.ok||!response.body)throw Error("Candidate unavailable or the installed rig/reference changed.");
      const reader=response.body.getReader();const chunks:Uint8Array<ArrayBuffer>[]=[];let size=0;
      try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>art.size_bytes)throw Error("Candidate exceeds expected size.");chunks.push(new Uint8Array(value));}}finally{await reader.cancel().catch(()=>{});}
      if(size!==art.size_bytes)throw Error("Candidate length mismatch.");
      const blob=new Blob(chunks,{type:"model/gltf-binary"});const bytes=await blob.arrayBuffer();const view=new DataView(bytes);
      if(view.getUint32(0,true)!==0x46546c67||view.getUint32(4,true)!==2||view.getUint32(8,true)!==size)throw Error("Invalid candidate GLB.");
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
      if(hash!==art.sha256)throw Error("Candidate SHA-256 mismatch.");
      if(token!==evolutionRequest.current)return;
      setAutoHighFailed(false);
      if(remember){updateSettings({avatarModelQuality:"high"});try{localStorage.setItem(evolutionPreference,candidate.job_id);}catch{}}
      setEvolutionAsset({url:URL.createObjectURL(blob),id:candidate.job_id});setEvolutionSelected(candidate.job_id);
    }catch(e){if(token===evolutionRequest.current){setEvolutionError(e instanceof Error?e.message:"Candidate activation failed.");if(!remember){try{localStorage.removeItem(evolutionPreference);}catch{}}}}
    finally{window.clearTimeout(timer);if(token===evolutionRequest.current)setEvolutionBusy(false);}
  }
  async function evolutionAction(action:"start"|"cancel"){
    if(evolutionBusy||!isLocalAvatarService())return;
    setEvolutionBusy(true);setEvolutionError("");
    try{
      const model=evolutionStatus?.source_model;
      const active=evolutionStatus?.active_job;
      if(action==="start"&&(!evolutionConsent||!model||!evolutionStatus?.source_available))return;
      if(action==="cancel"&&!active)return;
      const r=action==="start"?await api.media.avatarEvolutionAction({avatar_action:"start",consent:true,model:model!}):await api.media.avatarEvolutionAction({avatar_action:"cancel",job_id:active!});
      if(!r.ok)throw Error([r.error,r.detail].filter(Boolean).join(" · ")||"Avatar evolution request failed.");
      if(r.job_id)setEvolutionSelected(r.job_id);
      setEvolutionConsent(false);
      const status=await api.media.avatarEvolutionStatus();if(!status.ok)throw Error(status.error||"Status unavailable.");setEvolutionStatus(status);
    }catch(e){setEvolutionError(e instanceof Error?e.message:"Avatar evolution request failed.");}finally{setEvolutionBusy(false);}
  }
  useEffect(()=>{
    if(!evolutionCanUse&&evolutionAsset){evolutionRequest.current++;evolutionFetch.current?.abort();setEvolutionAsset(null);setEvolutionBusy(false);}
  },[evolutionCanUse,evolutionAsset]);
  const [settlementWorld,setSettlementWorld]=useState(false);
  const [worldRetry,setWorldRetry]=useState(0);
  const [clientGraphics,setClientGraphics]=useState<WorldClientGraphics|null>(null);
  const [world2D,setWorld2D]=useState(false);
  const launchPending=usePreviewStore(s=>s.worldLaunchPending),consumeWorldLaunch=usePreviewStore(s=>s.consumeWorldLaunch);
  const enterWorld=()=>{setCameraFocus(false);setOptionsOpen(false);setWorld2D(false);setSettlementWorld(true);};
  const exitWorld=()=>{setSettlementWorld(false);setWorld2D(false);clearQuarantine();};
  // Reuse the existing local Creative Studios mesh contract, the verified
  // artifact download, and the existing removable guest plot. No new routes.
  const buildWorldPavilion=async()=>{
    if(worldBuildBusy||!isLocalAvatarService())return;
    setWorldBuildBusy(true);
    try{const r=await api.media.studioMeshAction({mesh_action:"start",consent:true,mode:"procedural",kind:"conservatory"});
      if(r?.ok!==true||r.execution_authority!==false||!/^mesh_[a-f0-9]{32}$/.test(r.job_id))throw Error(r?.error||"Mesh request was not admitted");
      setWorldBuildJob(r.job_id);setPersonalProposal(undefined);setPersonalNote("Conservatory geometry and blueprint job started. Choose Preview on World plot when ready.");
    }catch(e){setPersonalNote(e instanceof Error?e.message:"Local mesh unavailable");}finally{setWorldBuildBusy(false);}
  };
  const previewWorldPavilion=async()=>{
    if(!worldBuildJob||worldBuildBusy||guestAsset.asset||!isLocalAvatarService())return;
    setWorldBuildBusy(true);
    try{
      const state=await api.media.studioMeshStatus();const job=state?.jobs?.find((j:any)=>j.job_id===worldBuildJob);
      if(job?.status!=="completed"||job.kind!=="conservatory"||!job.result_receipt||job.execution_authority!==false)throw Error(job?.status==="running"?"Still generating. Try Preview again when complete.":"No verified completed conservatory job.");
      const response=await fetch(api.media.studioMeshArtifactUrl(worldBuildJob),{credentials:"same-origin",redirect:"error",cache:"no-store",signal:AbortSignal.timeout(15000)});
      if(!response.ok)throw Error("Verified artifact download failed");
      const blob=await response.blob();
      if(blob.size!==job.artifact?.size_bytes||blob.size>64*1024*1024)throw Error("Mesh artifact size mismatch");
      const bytes=await blob.arrayBuffer();const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),b=>b.toString(16).padStart(2,"0")).join("");
      if(digest!==job.artifact.sha256)throw Error("Mesh artifact hash mismatch");
      const admitted=await guestAsset.choose(new File([bytes],"Conservatory-preview.glb",{type:"model/gltf-binary"}));
      if(!admitted)throw Error("Guest plot did not admit the mesh");
      setAgentId("");setPersonalNote("Verified architectural scale model loaded on the existing guest plot. It can be removed in World Options.");enterWorld();
    }catch(e){setPersonalNote(e instanceof Error?e.message:"Preview unavailable");}finally{setWorldBuildBusy(false);}
  };

  useEffect(()=>{if(acceptWorldLaunch&&launchPending&&consumeWorldLaunch())enterWorld();},[acceptWorldLaunch,launchPending,consumeWorldLaunch]);
  useEffect(()=>{onWorldViewChange?.(settlementWorld);},[settlementWorld,onWorldViewChange]);
  const retryClient=()=>{setClientGraphics(null);setWorld2D(false);setWorldRetry(v=>v+1);};
  const graphicsLost=React.useCallback(()=>{setClientGraphics(prev=>prev?{...prev,webgl2:false,reason:'Active browser graphics context lost; retry when ready'}:prev);},[]);
  const [agentRows,setAgentRows]=useState<{id:string;status:string}[]>([]),[agentId,setAgentId]=useState("");
  const [quarantineProxyCount,setQuarantineProxyCount]=useState(0),[quarantineStatus,setQuarantineStatus]=useState("No quarantine record inspection requested."),[quarantineBusy,setQuarantineBusy]=useState(false);
  const quarantineEpoch=useRef(0);
  useEffect(()=>()=>{quarantineEpoch.current++;},[]);
  const [agentStatus,setAgentStatus]=useState("No agent status requested.");
  const [motorCandidate,setMotorCandidate]=useState<ReturnType<typeof trainMotorTracking>|null>(null);
  const [motorBusy,setMotorBusy]=useState(false),[motorStatus,setMotorStatus]=useState("No motor benchmark run.");
  async function inspectAgents(){
    if(!isLocalAvatarService()){setAgentStatus("Requires same-origin local backend.");return;}
    try{
      const result=await apiFetch<{ok?:boolean;execution_authority?:boolean;details?:{outbound?:unknown[]}}>("/api/terminal/agents/scoreboard?section=outbound&limit=8",{redirect:"error",cache:"no-store",timeoutMs:5000});
      if(result.ok!==true||result.execution_authority!==false||!Array.isArray(result.details?.outbound))throw Error("Agent scoreboard unavailable.");
      const rows=result.details.outbound.slice(0,8).flatMap((x:any)=>typeof x?.agent_id==="string"&&x.agent_id.length<=128&&typeof x.status==="string"&&["active","issued","departed"].includes(x.status.toLowerCase())?[{id:x.agent_id,status:x.status}]:[]);
      setAgentRows(rows.filter((r,i)=>rows.findIndex(t=>t.id===r.id)===i));setAgentId("");setAgentStatus(rows.length?"Observed passport records; presentation association only.":"No active passport records returned.");
    }catch(e){setAgentRows([]);setAgentId("");setAgentStatus(e instanceof Error?e.message:"Agent status unavailable.");}
  }
  async function inspectQuarantine(){
    if(quarantineBusy||!isLocalAvatarService()){setQuarantineStatus("Requires same-origin local backend.");return;}
    const epoch=++quarantineEpoch.current;setQuarantineBusy(true);setQuarantineProxyCount(0);
    try{
      const result=await apiFetch<{ok?:boolean;schema?:string;section?:string;execution_authority?:boolean;tables_available?:Record<string,boolean>;details?:{quarantined?:unknown[]}}>("/api/terminal/agents/scoreboard?section=quarantined&limit=8",{redirect:"error",cache:"no-store",timeoutMs:5000});
      if(epoch!==quarantineEpoch.current)return;
      if(result.ok!==true||result.schema!=="SARAHMEMORY_AGENT_SCOREBOARD_V1"||result.section!=="quarantined"||result.execution_authority!==false||result.tables_available?.terminal_agent_artifacts!==true||!Array.isArray(result.details?.quarantined))throw Error("Quarantine records unavailable.");
      // Deduplicate only bounded observed identifiers. Never retain or execute their payloads.
      const ids=new Set(result.details.quarantined.slice(0,8).flatMap((row:unknown)=>{if(!row||typeof row!=="object")return [];const r=row as Record<string,unknown>;return typeof r.agent_id==="string"&&r.agent_id.trim().length>0&&r.agent_id.length<=128&&typeof r.quarantine_status==="string"&&["quarantined","quarantine"].includes(r.quarantine_status.toLowerCase())?[r.agent_id]:[];}));
      setQuarantineProxyCount(ids.size);setQuarantineStatus(`${ids.size} distinct agent identifiers in sampled quarantine artifact records. Synthetic workers only; not live agents.`);
    }catch(e){if(epoch===quarantineEpoch.current){setQuarantineProxyCount(0);setQuarantineStatus(e instanceof Error?e.message:"Quarantine records unavailable.");}}finally{if(epoch===quarantineEpoch.current)setQuarantineBusy(false);}
  }
  function clearQuarantine(){quarantineEpoch.current++;setQuarantineProxyCount(0);setQuarantineBusy(false);setQuarantineStatus("Quarantine presentation cleared.");}
  function practiceMotor(){const c=trainMotorTracking();setMotorCandidate(c);setMotorStatus(`Trained on 20 gains. Selected ${c.weights.gain/20}; training squared error ${c.summary.best}. Ready for automatic avatar review.`);}
  async function retainMotor(){
    if(!motorCandidate||motorBusy||!isLocalAvatarService())return;
    
    setMotorBusy(true);try{
      const r=await apiFetch<{ok:boolean;reason?:string;benchmark?:{candidate:number;baseline:number;fixtures:number}}>("/api/self/simulation-learning",{method:"POST",body:JSON.stringify(motorCandidate),headers:{"X-Sarah-Simulation-Consent":"retain-v1"},cache:"no-store",redirect:"error",timeoutMs:60000});
      setMotorStatus((r.ok?"Verified and retained":"Not retained: "+(r.reason||"denied"))+(r.benchmark?` · holdout squared error ${r.benchmark.candidate} vs ${r.benchmark.baseline}`:""));
    }catch(e){setMotorStatus(e instanceof Error?e.message:"Retention unavailable.");}finally{setMotorBusy(false);}
  }
  async function loadMotor(){
    if(motorBusy||!isLocalAvatarService())return;setMotorBusy(true);try{
      const r=await apiFetch<{ok:boolean;records?:{weights:{gain:number};scope:string;execution_authority:boolean}[]}>("/api/self/simulation-learning?domain=motor",{redirect:"error",cache:"no-store",timeoutMs:10000});
      const record=r.records?.[0];const gain=record?.weights?.gain;
      if(r.ok!==true||record?.scope!=="synthetic_visual_tracking_only"||record.execution_authority!==false||typeof gain!=="number"||!Number.isInteger(gain)||gain<1||gain>20)throw Error("No verified tracking gain available.");
      // Reapply only in a fresh synthetic sequence, never to a real camera or body.
      setMotorStatus(`Retrieved gain ${gain/20}; new synthetic sequence error ${motorTrackingLoss(gain,20261)} vs reference ${motorTrackingLoss(4,20261)}. No motor promotion.`);
    }catch(e){setMotorStatus(e instanceof Error?e.message:"Verified tracking unavailable.");}finally{setMotorBusy(false);}
  }

  // Probe the viewing browser before mounting the 3D renderer; never use host GPU as admission.
  const autoQuality=clientGraphics?.modelQuality??"low";
  const [themeLearningStatus, setThemeLearningStatus] = useState(getThemeLearningSummary);
  const [citizenRoster,setCitizenRoster]=useState(getCivilizationVisualSnapshot);
  const [citizenPage,setCitizenPage]=useState(0),citizenPageCount=Math.max(1,Math.ceil(citizenRoster.citizens.length/40)),safeCitizenPage=Math.min(citizenPage,citizenPageCount-1);
  useEffect(()=>{if(!optionsOpen||optionsSection!=="world")return;const refresh=()=>setCitizenRoster(getCivilizationVisualSnapshot());refresh();const timer=window.setInterval(refresh,2000);return()=>window.clearInterval(timer);},[optionsOpen,optionsSection]);
  useEffect(() => { const timer = window.setInterval(() => setThemeLearningStatus(getThemeLearningSummary()), 2000); return () => window.clearInterval(timer); }, []);

  const rememberLanguage=useSarahStore(s=>s.settings.themeSceneRememberLearning===true);
  const [practiceMessage,setPracticeMessage]=useState('');
  const [practiceSpeaking,setPracticeSpeaking]=useState(false);
  const [verifiedWords,setVerifiedWords]=useState<{word:string;definition:string}[]>([]);
  const [wordBusy,setWordBusy]=useState(false);
  async function syncVocabulary(retain:boolean){
    if(wordBusy||!isLocalAvatarService())return;
    setWordBusy(true);try{
      if(retain){
        const words=getThemePracticeWords(rememberLanguage?window.localStorage:undefined).map(x=>x.word).sort();
        if(!words.length){setPracticeMessage("No practiced words available.");return;}
        
        const r=await apiFetch<{ok:boolean;reason?:string}>("/api/self/simulation-learning",{method:"POST",body:JSON.stringify({summary:{game:"VOCABULARY PRACTICE",rounds:words.length,clears:words.length,best:words.length,level:1},weights:{words},consent:true}),headers:{"X-Sarah-Simulation-Consent":"retain-v1"},cache:"no-store",redirect:"error",timeoutMs:60000});
        if(r.ok!==true)throw Error(r.reason||"Retention denied.");
      }
      const r=await apiFetch<{ok:boolean;scope:string;execution_authority:boolean;entries:{word:string;definition:string}[]}>("/api/self/simulation-learning?domain=vocabulary",{cache:"no-store",redirect:"error",timeoutMs:10000});
      if(r.ok!==true||r.scope!=="curriculum_vocabulary_only"||r.execution_authority!==false||!Array.isArray(r.entries)||r.entries.length>42||r.entries.some(e=>typeof e.word!=="string"||!/^[A-Z]{1,16}$/.test(e.word)||typeof e.definition!=="string"||e.definition.length>160))throw Error("Verified vocabulary unavailable.");
      setVerifiedWords(r.entries);setPracticeMessage(`AdvCU vocabulary loaded: ${r.entries.length} words for rehearsal.`);
    }catch(e){setPracticeMessage(e instanceof Error?e.message:"Vocabulary unavailable.");}finally{setWordBusy(false);}
  }
  const practiceUtterance=useRef<SpeechSynthesisUtterance|null>(null);
  const practiceIndex=useRef(0);
  useEffect(()=>()=>{const u=practiceUtterance.current;if(u){u.onend=null;u.onerror=null;practiceUtterance.current=null;}},[]);
  function rehearseWord(){
    if(avatarSpeaking||avatarListening||practiceUtterance.current||!window.speechSynthesis||window.speechSynthesis.speaking||window.speechSynthesis.pending){setPracticeMessage('Voice busy or unavailable.');return;}
    let storage:Storage|undefined;try{if(rememberLanguage)storage=window.localStorage;}catch{/* no retained words */}
    const words=verifiedWords.length?verifiedWords.map(x=>({word:x.word,clue:x.definition})):getThemePracticeWords(storage);if(!words.length){setPracticeMessage('Complete a word puzzle first.');return;}
    const voice=window.speechSynthesis.getVoices().find(v=>v.localService&&v.lang.toLowerCase().startsWith('en'));if(!voice){setPracticeMessage('No local English voice available.');return;}
    const word=words[practiceIndex.current++%words.length];const u=new SpeechSynthesisUtterance(`${word.word.toLowerCase()}. ${word.clue.toLowerCase()}.`);u.voice=voice;u.rate=.85;u.lang=voice.lang;practiceUtterance.current=u;setPracticeMessage(`${word.word} — ${word.clue}`);
    u.onstart=()=>setPracticeSpeaking(true);u.onend=u.onerror=()=>{if(practiceUtterance.current===u){practiceUtterance.current=null;setPracticeSpeaking(false);}};try{window.speechSynthesis.speak(u);}catch{practiceUtterance.current=null;setPracticeSpeaking(false);setPracticeMessage('Local voice unavailable.');}
  }
  const mediaState = useSarahStore((s) => s.mediaState);
  const themeLearningEnabled=useSarahStore(s=>s.settings.themeSceneLearning===true);
  useEffect(()=>{
    if(!autoRetain)return;
    let cancelled=false;
    const controller=new AbortController();
    const run=async()=>{
      if(cancelled||document.hidden||autoRunning.current||motorBusy||wordBusy)return;
      autoRunning.current=true;
      try{
        const motor=trainMotorTracking();
        const gain=motor.weights.gain;
        const localLoss=motorTrackingLoss(gain,20261),referenceLoss=motorTrackingLoss(4,20261);
        if(localLoss>=referenceLoss){setAutoStatus("Avatar self-evaluation rejected the synthetic tracking candidate.");return;}
        setMotorStatus(`Avatar self-evaluation: gain ${gain/20}; synthetic error ${localLoss} vs ${referenceLoss}. No physical motor promotion.`);
        if(!isLocalAvatarService()){setAutoStatus("Avatar self-evaluation passed; persistent Synapes unavailable outside the local backend.");return;}
        let storage:Storage|undefined;try{if(rememberLanguage)storage=window.localStorage;}catch{/* RAM only */}
        const words=themeLearningEnabled?getThemePracticeWords(storage).map(x=>x.word).sort():[];
        const vocabulary={summary:{game:"VOCABULARY PRACTICE",rounds:words.length,clears:words.length,best:words.length,level:1},weights:{words},consent:true};
        const candidates=[motor,...(words.length?[vocabulary]:[])];
        const candidate=candidates.find(c=>!autoAttempted.current.has(JSON.stringify(c.weights)));
        if(!candidate||cancelled)return;
        const key=JSON.stringify(candidate.weights);
        if(autoAttempted.current.size>=64){setAutoStatus("Session candidate budget reached; restart panel to resume.");return;}
        autoAttempted.current.add(key);
        setAutoStatus(`Evaluating ${candidate.summary.game} through CORE…`);
        const r=await apiFetch<{ok:boolean;reason?:string;error?:string;audit_id?:string}>("/api/self/simulation-learning",{method:"POST",body:JSON.stringify(candidate),headers:{"X-Sarah-Simulation-Consent":"retain-v1"},cache:"no-store",redirect:"error",timeoutMs:60000,signal:controller.signal});
        if(cancelled)return;
        if(r.ok!==true){setAutoStatus(`Not retained: ${r.reason||r.error||"governance denied"}`);return;}
        const domain=candidate.summary.game==="MOTOR TRACKING LAB"?"motor":"vocabulary";
        const readback=await apiFetch<{ok:boolean;scope?:string;execution_authority?:boolean;entries?:{word:string;definition:string}[];records?:{weights:{gain:number};scope:string;execution_authority:boolean}[]}>(`/api/self/simulation-learning?domain=${domain}`,{cache:"no-store",redirect:"error",timeoutMs:10000,signal:controller.signal});
        if(cancelled)return;
        if(domain==="motor"){
          const record=readback.records?.find(x=>x.scope==="synthetic_visual_tracking_only"&&x.execution_authority===false&&x.weights?.gain===motor.weights.gain);
          if(readback.ok!==true||!record)throw Error("Motor retention returned success; readback not confirmed.");
          setMotorStatus(`Verified synthetic gain ${record.weights.gain/20}; fresh sequence error ${motorTrackingLoss(record.weights.gain,20261)}. No physical motor promotion.`);
        }else{
          const entries=readback.entries;
          if(readback.ok!==true||readback.scope!=="curriculum_vocabulary_only"||readback.execution_authority!==false||!Array.isArray(entries)||entries.length>42||entries.some(e=>typeof e.word!=="string"||!/^[A-Z]{1,16}$/.test(e.word)||typeof e.definition!=="string"||e.definition.length>160)||!words.every(w=>entries.some(e=>e.word===w)))throw Error("Vocabulary retention returned success; readback not confirmed.");
          setVerifiedWords(entries);setPracticeMessage(`Verified vocabulary loaded: ${entries.length} words.`);
        }
        setAutoStatus(`CORE verified and read back ${domain}${r.audit_id?` · audit ${r.audit_id}`:""}.`);
      }catch(e){if(!cancelled)setAutoStatus(e instanceof Error?e.message:"Automatic learning unavailable.");}finally{autoRunning.current=false;}
    };
    const timer=window.setInterval(()=>void run(),90000);
    void run();
    return()=>{cancelled=true;controller.abort();window.clearInterval(timer);};
  },[autoRetain,themeLearningEnabled,rememberLanguage,motorBusy,wordBusy]);
  const setScreenMode = useSarahStore((s) => s.setScreenMode);

  const avatarSpeaking = useSarahStore((s) => s.avatarSpeaking);
  const mediaMusicPlaying = useSarahStore(s=>s.mediaMusicPlaying);
  const mediaMusicBpm = useSyncExternalStore(subscribeMediaMusicTempo,getMediaMusicTempo,getMediaMusicTempo);
  const foregroundBusy = useSarahStore(s=>s.isTyping);
  const avatarListening = useSarahStore((s) => (s as any).avatarListening ?? false);
  const bootstrapData = useSarahStore((s) => s.bootstrapData);

  type LiveAvatarState = LocalAvatarState & {
    embodiment?: AvatarSpec["embodiment"];
    current_image?: string;
    avatar_image?: string;
    avatar_image_url?: string;
    emotion?: string;
    sequence?: number;
    life_state?: string;
    heartbeat_count?: number;
    idle_seconds?: number;
    night_mode?: boolean;
    busy?: boolean;
    thinking?: boolean;
    diagnostics?: boolean;
    manifest?: {
      files?: string[];
      base_url?: string;
      role_map?: Record<string, string>;
      supports_dynamic_29?: boolean;
      supports_morph?: boolean;
      runtime_format?: string;
      morph?: Record<string, any>;
    };
  };

  const [avatarState, setAvatarState] = useState<LiveAvatarState>({
    mode: "avatar_2d",
    expression: "neutral",
    emotion: "neutral",
    speaking: false,
    listening: false,
    current_action: "idle",
    current_image: "sarah_avatar.webp",
    spec: DEFAULT_3D_SPEC,
  });

  // The full 3D spec owns installed asset selection. Lite polls cannot replace it.
  const [full3DSpec,setFull3DSpec]=useState<AvatarSpec|null>(null);
  const [webcamVisible, setWebcamVisible] = useState(mediaState.webcamEnabled);
  useEffect(()=>{setWebcamVisible(mediaState.webcamEnabled);},[mediaState.webcamEnabled]);
  const [frameTick, setFrameTick] = useState(0);
  const [imageLoadFailed, setImageLoadFailed] = useState(false);

  const screenModes = useMemo(
    () => [
      { value: "avatar_2d", label: "Avatar 2D" },
      { value: "avatar_3d", label: "Avatar 3D" },
      { value: "desktop_mirror", label: "Desktop Mirror" },
      { value: "media", label: "Media Display" },
      { value: "idle", label: "Idle" },
    ],
    [],
  );

  const baseMode = (mediaState.screenMode || avatarState.mode || "avatar_2d") as LocalAvatarState["mode"];
  // World is a local presentation override. Exiting restores the user's prior Avatar mode.
  const currentMode = settlementWorld ? "avatar_3d" : baseMode;
  const is3DMode = currentMode === "avatar_3d";
  useEffect(()=>{
    if(!optionsOpen||optionsSection!=="studio"||!is3DMode||!isLocalAvatarService())return;
    const abort=new AbortController();let running=false;
    const refresh=async()=>{if(running)return;running=true;try{
      const status=await api.media.avatarEvolutionStatus(abort.signal);
      if(!status.ok)throw Error(status.error||"Avatar evolution unavailable.");
      if(abort.signal.aborted)return;
      setEvolutionStatus(status);
      setEvolutionSelected(old=>old||status.active_job||status.candidates?.find(c=>c.status==="completed")?.job_id||status.candidates?.[0]?.job_id||"");
    }catch(e){if(!abort.signal.aborted)setEvolutionError(e instanceof Error?e.message:"Avatar status unavailable.");}finally{running=false;}};
    void refresh();const timer=window.setInterval(refresh,5000);
    return()=>{abort.abort();window.clearInterval(timer);};
  },[optionsOpen,optionsSection,is3DMode]);
  useEffect(()=>{
    if(!is3DMode||!evolutionCanUse||savedEvolutionAttempted.current)return;
    let saved:string|null=null;try{saved=localStorage.getItem(evolutionPreference);}catch{}
    if(!saved||!/^avevo_[a-f0-9]{32}$/.test(saved)){savedEvolutionAttempted.current=true;return;}
    const abort=new AbortController();
    void api.media.avatarEvolutionStatus(abort.signal).then(status=>{
      if(abort.signal.aborted)return;
      savedEvolutionAttempted.current=true;
      if(!status.ok)throw Error(status.error||"Saved avatar status unavailable.");
      const candidate=status.candidates?.find(c=>c.job_id===saved&&c.status==="completed");
      if(candidate){setEvolutionStatus(status);void activateEvolution(candidate,false);}
      else setEvolutionError("Saved avatar candidate unavailable; original retained.");
    }).catch(e=>{if(!abort.signal.aborted)setEvolutionError(e instanceof Error?e.message:"Saved avatar unavailable.");});
    return()=>abort.abort();
  },[is3DMode,evolutionCanUse]);

  const isDesktopMirror = currentMode === "desktop_mirror";
  const isCallMode = currentMode === "media" && String(avatarState.current_action || "").toLowerCase().includes("call");
  const apiBase = bootstrapData?.env?.api_base || "";
  const isCompactViewport = useCompactAvatarViewport();
  const render3DInline = is3DMode && clientGraphics?.webgl2 === true && !world2D;
  useEffect(()=>{if(is3DMode&&!clientGraphics&&!world2D)setClientGraphics(probeWorldClient());},[is3DMode,clientGraphics,world2D]);
  useEffect(()=>{if(!is3DMode||bodyAsset.asset||atlasAsset.asset)setSelfInspection({status:"Self-view paused while the primary installed 3D body is not active."});},[is3DMode,bodyAsset.asset,atlasAsset.asset]);

  const normalizeAvatarUrl = (url: string): string => {
    if (!url) return sarahAvatarPng;
    if (url.startsWith("http://") || url.startsWith("https://") || url.startsWith("data:")) return url;
    return joinUrl(apiBase || window.location.origin, url);
  };

  const normalizeAssetUrl = (url?: string): string | undefined => {
    if (!url) return undefined;
    if (url.startsWith("http://") || url.startsWith("https://") || url.startsWith("data:")) return url;
    return joinUrl(apiBase || window.location.origin, url);
  };

  const avatar3DSpec = useMemo<AvatarSpec>(() => {
    const incoming = {...DEFAULT_3D_SPEC,...(full3DSpec??{}),...(avatarState.spec && typeof avatarState.spec === "object" ? avatarState.spec : {}),qualityVariants:full3DSpec?.qualityVariants??avatarState.spec?.qualityVariants};
    const merged: AvatarSpec = {
      ...DEFAULT_3D_SPEC,
      ...incoming,
      expression: avatarState.expression || incoming.expression || "neutral",
      speaking: avatarState.speaking ?? incoming.speaking ?? false,
      listening: avatarState.listening ?? incoming.listening ?? false,
      thinking: avatarState.thinking ?? incoming.thinking ?? false,
      currentAction: avatarState.current_action || "",
      embodiment: avatarState.embodiment,
    };

    const pinHigh=avatarAppearanceNeedsHigh(appearance,modelQuality);
    const desired=pinHigh?"high":modelQuality==="auto"?(autoHighFailed?"low":autoQuality):modelQuality;
    const variants=merged.qualityVariants;
    const selected=variants?.[desired] ?? (desired==="low"?variants?.high:undefined);
    if(desired==="high"&&!selected?.modelUrl&&(modelQuality==="high"||pinHigh)){merged.modelUrl="";merged.meshFallbackUrl="";merged.renderMode="gold_standard_avatar";merged.forceMeshRuntime=false;}
    if(selected?.modelUrl){
      merged.modelUrl=selected.modelUrl;
      merged.meshFallbackUrl=selected.modelUrl;
      merged.renderMode="gltf_model";
      merged.runtimeVisualPriority="gltf_model";
      merged.forceMeshRuntime=true;
      const low=selected===variants?.low;
      merged.quality=low?"preview":"high";
      merged.shadowQuality=low?"off":"medium";
      merged.fpsCap=30;
    }
    if(bodyAsset.asset){merged.modelUrl=bodyAsset.asset.url;merged.meshFallbackUrl=bodyAsset.asset.url;merged.renderMode="gltf_model";merged.runtimeVisualPriority="gltf_model";merged.forceMeshRuntime=true;merged.quality="balanced";merged.shadowQuality="medium";}
    const evolved=evolutionCanUse?evolutionAsset?.url:undefined;
    if(evolved){merged.modelUrl=evolved;merged.meshFallbackUrl=evolved;merged.renderMode="gltf_model";merged.runtimeVisualPriority="gltf_model";merged.forceMeshRuntime=true;merged.quality="high";merged.shadowQuality="medium";}
    merged.localAtlasUrl=atlasAsset.asset?.url;
    merged.settlementWorld=settlementWorld;
    merged.quarantineProxyCount=settlementWorld?quarantineProxyCount:0;
    merged.guestModelUrl=settlementWorld?guestAsset.asset?.url:undefined;
    merged.guestLabel=settlementWorld&&guestAsset.asset&&agentId?agentRows.find(r=>r.id===agentId)?.id:undefined;
    // The panel canvas owns the selected backdrop for both 2D and 3D.
    if(backgroundMode!=="media"){merged.backgroundType="none";merged.backgroundUrl=undefined;}
    if (merged.renderMode === "gltf_model" && !merged.modelUrl) {
      merged.renderMode = "gold_standard_avatar";
      merged.runtimeVisualPriority = "gold_standard";
      (merged as any).forceMeshRuntime = false;
    }

    // V9 Avatar Panel correction:
    // The user-visible Avatar 3D surface must not fall back to the procedural GLB
    // mannequin.  The GLB is diagnostic/future-rig fallback only.  Gold-standard
    // mode is forced unless a developer explicitly sets forceMeshRuntime=true.
    const priority = String((merged as any).runtimeVisualPriority || "gold_standard").toLowerCase();
    const forceMesh = Boolean((merged as any).forceMeshRuntime) || priority === "mesh_diagnostic" || priority === "mesh-debug";
    if (!forceMesh) {
      merged.meshFallbackUrl = merged.modelUrl || merged.meshFallbackUrl || "";
      merged.renderMode = "gold_standard_avatar";
      merged.runtimeVisualPriority = "gold_standard";
      (merged as any).forceMeshRuntime = false;
      merged.quality = "high";
      merged.fpsCap = Math.max(Number(merged.fpsCap || 0), 30);
      merged.stageOffsetY = -1.18;
      merged.avatarOffsetY = -0.52;
      merged.goldStandardScale = merged.goldStandardScale ?? 1.0;
      merged.goldStandardYOffset = merged.goldStandardYOffset ?? 0;
      (merged as any).goldStandardPanelBottomPx = Number((merged as any).goldStandardPanelBottomPx ?? 58);
      (merged as any).goldStandardPanelHeightPct = Number((merged as any).goldStandardPanelHeightPct ?? 92);
    }

    return {
      ...merged,
      modelUrl: bodyAsset.asset?.url || evolved || normalizeAssetUrl(merged.modelUrl),
      videoUrl: normalizeAssetUrl(merged.videoUrl),
      backgroundUrl: normalizeAssetUrl(merged.backgroundUrl),
      goldStandardUrl: normalizeAssetUrl(merged.goldStandardUrl),
      goldStandardIdleUrl: normalizeAssetUrl(merged.goldStandardIdleUrl),
      goldStandardFocusedUrl: normalizeAssetUrl(merged.goldStandardFocusedUrl),
      goldStandardListeningUrl: normalizeAssetUrl(merged.goldStandardListeningUrl),
      goldStandardHappyUrl: normalizeAssetUrl(merged.goldStandardHappyUrl),
      meshFallbackUrl: bodyAsset.asset?.url || evolved || normalizeAssetUrl(merged.meshFallbackUrl),
    };
  }, [apiBase, avatarState.spec, avatarState.expression, avatarState.speaking, avatarState.listening, avatarState.thinking, avatarState.current_action, avatarState.embodiment, full3DSpec, appearance, modelQuality, autoQuality, autoHighFailed, backgroundMode,bodyAsset.asset,atlasAsset.asset,guestAsset.asset,settlementWorld,agentId,agentRows,quarantineProxyCount,evolutionAsset,evolutionCanUse]);

  // Chat can request a local wardrobe proposal. It does not click Apply,
  // mutate textures, persist preferences or grant execution authority.
  useEffect(()=>{
    const receive=()=>{
      const color=takeConversationalOutfitProposal();
      if(typeof color!=="string"||!/^#[0-9a-f]{6}$/i.test(color))return;
      setGarmentColor(color);setOptionsSection("wardrobe");setOptionsOpen(true);
      setClosetStatus("Chat proposed a garment color. Review and select Apply colors to approve.");
    };
    window.addEventListener("sarah-avatar-outfit-proposal",receive);receive();
    return ()=>window.removeEventListener("sarah-avatar-outfit-proposal",receive);
  },[]);
  useEffect(()=>registerConversationalSelfBody(()=>{
    const b=selfInspection.body;
    const compatible=!!b&&render3DInline&&!bodyAsset.asset&&!atlasAsset.asset&&
      /\/high\/SarahMemory_AvatarBootstrap\.glb(?:[?#]|$)/i.test(avatar3DSpec.modelUrl??"");
    const mode=settlementWorld&&is3DMode?"world":currentMode;
    return {mode,joints:compatible?b!.joints:0,clips:compatible?b!.clips.length:0,morphs:compatible?b!.morphs.length:0,compatible,
      hair:compatible&&(!appearance.hair||selfInspection.reportedHair===appearance.hair)?selfInspection.reportedHair??null:null,
      garment:compatible?selfInspection.reportedGarment??null:null,
      ...(compatible&&personalInspection?.dimensions?{dimensions:personalInspection.dimensions}:{}),
      ...(compatible&&personalInspection?.ready&&mode==="avatar_3d"&&(observedPersonalRoom||personal.scene==="portrait")?{personal:{outfit:personalInspection.outfit,scene:observedPersonalRoom??"portrait",glasses:personalInspection.glasses,shoes:personalInspection.shoes??"default",activity:personal.scene==="portrait"?"idle":personalActivity}}:{})};
  }),[currentMode,settlementWorld,is3DMode,render3DInline,bodyAsset.asset,atlasAsset.asset,avatar3DSpec.modelUrl,selfInspection,appearance.hair,personalInspection,personal.scene,personalActivity,observedPersonalRoom]);
  const styleContext = styleOverride==="auto" ? inferStyleContext(avatarState.current_action||"",backgroundMode) : styleOverride;
  const selectedProfile=wardrobeProfile==="auto"?contextualWardrobe(avatarState.current_action||"",styleContext):wardrobeProfile;
  // Only primary installed high-detail avatar receives the autonomous presentation controller.
  const selfStudio=useMemo<AvatarSelfStudio|undefined>(()=>bodyAsset.asset?undefined:{
    enabled:selfStyleEnabled,context:styleContext,request:selfReview,preference:stylePreference,onInspection:setSelfInspection,
    motion:exercise||undefined,motionRequest:exerciseRequest,gestureRequest:waveRequest,onGestureComplete:finishWave,wardrobeProfile:selectedProfile,automaticProfile:wardrobeProfile==="auto"&&!savedRecipe,savedRecipe,appearance,
    personal:!atlasAsset.asset?{outfit:personal.outfit,scene:personal.scene,glasses:personal.glasses,shoes:personal.shoes,activity:personal.activity,ambient:personal.ambient,motionRequest:personal.motionRequest}:undefined,onPersonalInspection:setPersonalInspection,onPersonalActivity:setPersonalActivity,onPersonalRoom:setObservedPersonalRoom,
  },[bodyAsset.asset,selfStyleEnabled,styleContext,selfReview,stylePreference,exercise,exerciseRequest,waveRequest,finishWave,selectedProfile,savedRecipe,wardrobeProfile,appearance,personal.outfit,personal.scene,personal.glasses,personal.shoes,personal.activity,personal.ambient,personal.motionRequest,settlementWorld,atlasAsset.asset]);

  const resolveRoleFile = (role: string, fallback: string): string => {
    const key = String(role || "").toLowerCase();
    const roleMap = avatarState.manifest?.role_map || {};
    const mapped = roleMap[key];
    return typeof mapped === "string" && mapped.trim() ? mapped : fallback;
  };

  const localRoleFile = useMemo(() => {
    const expression = String(avatarState.expression || avatarState.emotion || "neutral").toLowerCase();
    if (avatarState.speaking) {
      return resolveRoleFile("speaking_soft", "07_speaking_soft.png");
    }
    if (avatarState.listening) return resolveRoleFile("listening", "09_listening_thinking.png");
    if (expression === "joy" || expression === "happy") return resolveRoleFile("happy", "11_happy_open_smile.png");
    if (expression === "surprise") return resolveRoleFile("surprise", "13_surprised_open_mouth.png");
    if (expression === "anger" || expression === "angry") return resolveRoleFile("angry", "16_angry_yelling.png");
    if (expression === "sad" || expression === "sadness") return resolveRoleFile("sad", "05_sad_worried.png");
    if (expression === "thinking") return resolveRoleFile("thinking", "09_listening_thinking.png");
    if (expression === "sleepy" || expression === "rem_dreaming") return resolveRoleFile("sleepy", "02_sleepy_half_lidded.png");
    if (expression === "asleep" || expression === "rem_sleep") return resolveRoleFile("asleep", "01_relaxed_closed_eyes.png");
    if (expression === "very_sleepy" || expression === "exhausted") return resolveRoleFile("very_sleepy", "25_exhausted_sleepy.png");
    if (expression === "success" || expression === "victory") return resolveRoleFile("success", "26_victory_celebration.png");
    if (expression === "thumbs_up" || expression === "approval") return resolveRoleFile("thumbs_up", "21_thumbs_up_smile.png");
    if (expression === "pondering" || expression === "rem_sandbox" || expression === "rem_review") return resolveRoleFile("pondering", "24_pondering_stare.png");
    if (expression === "wondering" || expression === "planning") return resolveRoleFile("wondering", "28_wondering_planning_stare.png");
    if (expression === "state_29" || expression === "extra_29" || expression === "random_29") {
      return resolveRoleFile("state_29", avatarState.current_image || "19_neutral_forward.png");
    }
    return resolveRoleFile("neutral", "19_neutral_forward.png");
  }, [
    avatarState.speaking,
    avatarState.listening,
    avatarState.expression,
    avatarState.emotion,
    avatarState.manifest?.role_map,
    avatarState.current_image,
    frameTick,
  ]);

  const avatarImageSrc = useMemo(() => {
    if (imageLoadFailed) return sarahAvatarPng;

    // Speaking/listening animation must be driven by the local frame clock.
    // Do not let the backend's last avatar_image_url freeze the mouth frame
    // between /api/avatar/state polls while Sarah is still speaking.
    const liveAnimationActive = Boolean(avatarState.speaking || avatarState.listening);
    const backendUrl = liveAnimationActive ? "" : avatarState.avatar_image_url;
    const raw = backendUrl || `/api/avatar/2d/${localRoleFile}`;
    const absolute = normalizeAvatarUrl(raw);
    if (liveAnimationActive || avatarState.manifest?.supports_morph) {
      return absolute;
    }
    const seq = avatarState.sequence ?? frameTick;
    return `${absolute}${absolute.includes("?") ? "&" : "?"}seq=${seq}`;
  }, [avatarState.avatar_image_url, avatarState.sequence, avatarState.speaking, avatarState.listening, frameTick, imageLoadFailed, localRoleFile]);

  const fetchAvatarState = async (): Promise<Partial<LiveAvatarState>> => {
    return (await api.avatar.getLiteState()) as Partial<LiveAvatarState>;
  };

  const postAvatarState = async (payload: Record<string, unknown>): Promise<Partial<LiveAvatarState>> => {
    const url = joinUrl(apiBase || window.location.origin, "/api/avatar/state/live");
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`Avatar update failed: ${res.status}`);
    return (await res.json()) as Partial<LiveAvatarState>;
  };

  useEffect(() => {
    let alive = true;
    let pending = false;

    const syncState = async () => {
      if (pending) return;
      pending = true;
      try {
        const state = await fetchAvatarState();
        if (!alive) return;
        setImageLoadFailed(false);
        setAvatarState((prev) => ({
          ...prev,
          ...state,
          embodiment: state.embodiment ?? null,
          mode: (state.mode as LocalAvatarState["mode"]) || prev.mode || "avatar_2d",
          expression: String(state.expression || state.emotion || prev.expression || "neutral"),
          speaking: Boolean(state.speaking ?? prev.speaking),
          listening: Boolean(state.listening ?? prev.listening),
          spec: (state.spec as AvatarSpec) || prev.spec || DEFAULT_3D_SPEC,
        }));
      } catch {
        // Keep the avatar alive, but never reuse a stale CORE packet as new motion.
        if (alive) setAvatarState(prev => ({...prev, embodiment: null}));
      } finally { pending = false; }
    };

    void syncState();
    const interval = window.setInterval(syncState, avatarState.speaking ? 300 : 900);
    return () => {
      alive = false;
      window.clearInterval(interval);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiBase, avatarState.speaking]);

  const bootHeartbeatSent = useRef(false);
  useEffect(() => {
    let alive = true;
    let pending = false;
    const heartbeatUrl = joinUrl(apiBase || window.location.origin, "/api/avatar/heartbeat?detail=lite");

    const sendHeartbeat = async (payload: Record<string, unknown> = {}) => {
      if (pending) return;
      pending = true;
      try {
        const res = await fetch(heartbeatUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          cache: "no-store",
          body: JSON.stringify({ ...payload, detail: "lite" }),
        });
        if (!res.ok) return;
        const state = (await res.json()) as Partial<LiveAvatarState>;
        if (!alive) return;
        setImageLoadFailed(false);
        setAvatarState((prev) => ({
          ...prev,
          ...state,
          embodiment: prev.embodiment,
          mode: (state.mode as LocalAvatarState["mode"]) || prev.mode || "avatar_2d",
          expression: String(state.expression || state.emotion || prev.expression || "neutral"),
          speaking: Boolean(state.speaking ?? prev.speaking),
          listening: Boolean(state.listening ?? prev.listening),
          spec: (state.spec as AvatarSpec) || prev.spec || DEFAULT_3D_SPEC,
        }));
      } catch {
        // Heartbeat is advisory. UI state polling above remains authoritative.
      } finally { pending = false; }
    };

    if (!bootHeartbeatSent.current) { bootHeartbeatSent.current = true; void sendHeartbeat({ event: "boot" }); }
    const interval = window.setInterval(() => {
      if (!avatarState.speaking && !avatarState.listening) {
        void sendHeartbeat({ touch: false });
      }
    }, 2500);

    return () => {
      alive = false;
      window.clearInterval(interval);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiBase, avatarState.speaking, avatarState.listening]);

  useEffect(() => {
    if (!is3DMode) return;
    let alive = true;
    const specUrl = joinUrl(apiBase || window.location.origin, "/api/avatar/3d/spec");

    const load3DSpec = async () => {
      try {
        const res = await fetch(`${specUrl}?t=${Date.now()}`, {
          method: "GET",
          credentials: "include",
          cache: "no-store",
        });
        if (!res.ok) throw new Error(`Avatar 3D spec failed: ${res.status}`);
        const data = await res.json();
        const spec = (data?.spec || data) as AvatarSpec;
        if (!alive || !spec) return;
        setFull3DSpec(spec);
        setAvatarState((prev) => ({
          ...prev,
          spec: {
            ...DEFAULT_3D_SPEC,
            ...spec,
          },
        }));
      } catch {
        if (!alive) return;
        setAvatarState((prev) => ({
          ...prev,
          spec: prev.spec || DEFAULT_3D_SPEC,
        }));
      }
    };

    void load3DSpec();
    return () => {
      alive = false;
    };
  }, [apiBase, is3DMode, worldRetry]);

  useEffect(() => {
    if (!avatarState.speaking && !avatarState.listening) return;
    const interval = window.setInterval(() => setFrameTick((v) => v + 1), avatarState.speaking ? 600 : 900);
    return () => window.clearInterval(interval);
  }, [avatarState.speaking, avatarState.listening]);

  useEffect(() => {
    setAvatarState((prev) => ({ ...prev, speaking: !!avatarSpeaking, listening: avatarSpeaking ? false : prev.listening }));
    postAvatarState({ speaking: !!avatarSpeaking }).catch(() => {
      api.avatar.setSpeaking(!!avatarSpeaking).catch(() => {});
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [avatarSpeaking]);

  useEffect(() => {
    setAvatarState((prev) => ({ ...prev, listening: !!avatarListening, speaking: avatarListening ? false : prev.speaking }));
    postAvatarState({ listening: !!avatarListening }).catch(() => {
      api.avatar.setListening(!!avatarListening).catch(() => {});
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [avatarListening]);

  const handleModeChange = async (mode: LocalAvatarState["mode"]) => {
    if(settlementWorld)exitWorld();
    setScreenMode(mode as any);
    setAvatarState((p) => ({ ...p, mode }));

    try {
      const state = await postAvatarState({ mode, touch: true });
      setAvatarState((p) => ({ ...p, ...state, mode }));
    } catch {
      try {
        await api.avatar.setMode(mode);
      } catch {
        // backend mode sync is optional; local UI still switches immediately
      }
    }
  };

  const openExternal = () => {const dialog=viewportDialog.current;if(!dialog)return;if(dialog.open){dialog.close();setViewportPopped(false);return;}try{dialog.showModal();setViewportPopped(true);}catch{toast.error("Unable to open the world viewport.");}};
  const openFullscreen = async () => {const el=viewportRef.current;if(!el)return;try{if(document.fullscreenElement===el){await document.exitFullscreen();return;}if(!el.requestFullscreen)throw Error("Fullscreen unavailable");await el.requestFullscreen();}catch{if(!viewportDialog.current?.open)openExternal();toast.info("Native fullscreen unavailable; use the expanded viewport.");}};
  const statusLabel = avatarState.speaking
    ? "Speaking"
    : avatarState.listening
      ? "Listening"
      : avatarState.busy
        ? "Busy"
        : avatarState.diagnostics
          ? "Diagnostics"
          : avatarState.life_state
            ? String(avatarState.life_state).replace(/_/g, " ")
            : "Ready";

  const worldChrome = settlementWorld;
  const worldFallback = settlementWorld && (!render3DInline || !Boolean(avatar3DSpec.modelUrl || avatar3DSpec.meshFallbackUrl));

  return (
    <div className="relative flex h-full min-h-0 max-h-[100svh] flex-col overflow-hidden rounded-none border border-border bg-background text-foreground shadow-[0_0_30px_rgba(0,148,255,0.10)] sm:rounded-xl">
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-1 border-b border-border bg-background px-2 py-1 text-foreground">
        <span className="truncate text-xs font-medium">{autoRetain?"Auto learning enabled":"Avatar"}</span>
        <div className="flex min-w-0 flex-wrap items-center gap-1">
          {mediaState.webcamEnabled&&<Button size="sm" variant="outline" aria-pressed={cameraFocus} onClick={()=>{setCameraFocus(v=>!v);setWebcamVisible(true);}}>{cameraFocus?"Split view":"Camera focus"}</Button>}
          <Button size="sm" variant="outline" className="min-h-10" aria-pressed={settlementWorld} onClick={settlementWorld?exitWorld:enterWorld}>{settlementWorld?"Return to Avatar":"SarahMemoryWorld"}</Button>
          <Button ref={optionsButtonRef} size="sm" variant="outline" aria-expanded={optionsOpen} aria-controls={optionsId} onClick={()=>{if(optionsOpen)closeOptions();else setOptionsOpen(true);}}><Settings2 className="h-4 w-4"/> Options</Button>
        </div>
      </div>
      {is3DMode&&!settlementWorld&&clientGraphics&&!clientGraphics.webgl2&&<div role="status" className="shrink-0 flex flex-wrap items-center gap-1 px-2 py-1 text-xs border-b border-border"><span className="min-w-0 break-words">{clientGraphics.reason}. Showing 2D Avatar.</span><Button size="sm" variant="outline" onClick={retryClient}>Rescan device</Button></div>}
      {optionsOpen&&<aside id={optionsId} aria-label="Avatar options" className="absolute inset-y-0 right-0 z-50 flex w-[min(100%,26rem)] flex-col overflow-hidden border-l border-border bg-background text-foreground shadow-2xl">
        <header className="shrink-0 border-b border-border p-3">
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-base font-semibold">Avatar options</h2>
            <Button ref={optionsCloseRef} size="icon" variant="ghost" aria-label="Close avatar options" onClick={closeOptions}><X className="h-4 w-4"/></Button>
          </div>
          <nav aria-label="Avatar option categories" className="grid grid-cols-2 gap-1.5">
            {AVATAR_OPTION_SECTIONS.map(([id,label])=><Button key={id} size="sm" variant={optionsSection===id?"default":"outline"} aria-pressed={optionsSection===id} onClick={()=>setOptionsSection(id)} className="h-auto min-h-10 min-w-0 justify-start whitespace-normal px-2 py-1.5 text-left text-xs">{label}</Button>)}
          </nav>
        </header>
        <div key={optionsSection} className="min-h-0 flex-1 space-y-3 overflow-y-auto overflow-x-hidden p-3 text-sm text-foreground [overflow-wrap:anywhere] [&_select]:min-h-9 [&_select]:max-w-full [&_select]:rounded-md [&_select]:border [&_select]:border-input [&_select]:bg-background [&_select]:px-2 [&_select]:py-1 [&_select]:text-sm [&_select]:text-foreground [&_input[type=checkbox]]:h-4 [&_input[type=checkbox]]:w-4 [&_input[type=checkbox]]:shrink-0 [&_input[type=checkbox]]:accent-primary [&_input[type=color]]:h-9 [&_input[type=color]]:w-12 [&_input[type=file]]:block [&_input[type=file]]:max-w-full [&_input[type=file]]:text-xs [&_input[type=range]]:min-w-0 [&_label]:min-w-0 [&_label]:flex-wrap [&_button]:whitespace-normal [&_button]:h-auto [&_button]:min-h-9 [&_button]:py-1.5 [&_p]:text-xs [&_p]:leading-relaxed [&_summary]:cursor-pointer [&_summary]:font-medium">
        {optionsSection==="display"&&<>
          <AvatarOptionGroup title="Display settings">
        <label>3D detail <select aria-label="3D model detail" className="bg-background text-foreground border border-border rounded px-2 py-1" value={modelQuality} onChange={e=>{setAutoHighFailed(false);updateSettings({avatarModelQuality:e.target.value as "auto"|"low"|"high"});}}><option value="auto">Auto ({autoQuality})</option><option value="low">Low resolution</option><option value="high">High resolution</option></select></label>
        <span title={avatar3DSpec.modelUrl}>{evolutionAsset&&evolutionCanUse?"Selected model: Defusior candidate":bodyAsset.asset?"Selected model: Local preview":(avatar3DSpec.modelUrl?.includes("/low/") || avatar3DSpec.modelUrl?.endsWith("SarahMemory_RigBootstrapLOW.glb"))?"Selected model: Low":(avatar3DSpec.modelUrl?.includes("/high/") || avatar3DSpec.modelUrl?.endsWith("SarahMemory_RigBootstrapHI.glb"))?"Selected model: High":"Legacy/default model"}</span>
        <label>Background <select aria-label="Avatar background" className="bg-background text-foreground border border-border rounded px-2 py-1" value={backgroundMode} onChange={e=>{const value=e.target.value as ThemeSceneId|"none"|"custom"|"media";updateSettings({avatarBackgroundMode:value});if(value!=="custom"){setCustomImage(null);setAvatarImageError("");}}}>{[ ["light","Light ecosystem"],["dark","Voyager"],["matrix","Matrix"],["tron","TRON"],["skynet","SKYNET"],["hal2000","HAL2000"],["vibrant","Vibrant"],["wargames","WarGames"],["hacktheplanet","Hack the Planet"],["none","Plain"],["media","Existing media"],["custom","Local image"] ].map(([v,l])=><option key={v} value={v}>{l}</option>)}</select></label>
        {backgroundMode==="custom"&&<><input aria-label="Choose local avatar background" type="file" accept="image/png,image/jpeg,image/webp" onChange={e=>{const file=e.target.files?.[0];if(!file)return;if(file.size>8*1024*1024||!/^image\/(png|jpeg|webp)$/.test(file.type)){setAvatarImageError("Choose a PNG, JPEG or WebP up to 8 MB.");return;}setAvatarImageError("");setCustomImage(file);}}/><span>{avatarImageError||"Image stays in this session."}</span></>}
          </AvatarOptionGroup>
        </>}
        {optionsSection==="appearance"&&<>
          <AvatarOptionGroup title="Hair & skin">
        <div className="space-y-2"><div className="flex flex-wrap items-center gap-2 py-2"><label>Hair <input aria-label="Hair color" type="color" value={hairColor} onChange={e=>setHairColor(e.target.value)}/></label><label>Skin <input aria-label="Skin tone" type="color" value={skinColor} onChange={e=>setSkinColor(e.target.value)}/></label>{(['hair','skin'] as const).map(part=><Button key={part} size="sm" variant="outline" disabled={!!bodyAsset.asset||!!atlasAsset.asset} onClick={()=>{if(!avatar3DSpec.qualityVariants?.high?.modelUrl){setSelfInspection({status:'Install the marked compatible High body first.'});return;}setAutoHighFailed(false);updateSettings({avatarModelQuality:'high'});applyAppearance({...readAvatarAppearancePreference(),[part]:part==='hair'?hairColor:skinColor});}}>Apply {part}</Button>)}<Button size="sm" variant="outline" onClick={()=>applyAppearance({figureWidth:appearance.figureWidth,figureDepth:appearance.figureDepth})}>Reset hair &amp; skin</Button><Button size="sm" variant="outline" disabled={!!bodyAsset.asset||!!atlasAsset.asset||!avatar3DSpec.qualityVariants?.high?.modelUrl} onClick={()=>{setAutoHighFailed(false);updateSettings({avatarModelQuality:'high'});applyAppearance({...appearance,hair:hairColor,skin:skinColor});}}>Apply both</Button></div><p role="status">{appearanceStatus}{modelQuality==='low'&&(appearance.hair||appearance.skin)?' Saved colors are suspended on Low detail; choose High or Auto to restore.':''}</p><p className="text-muted-foreground">High R32 body only. Conservative color-derived atlas masks preserve mapped garment pixels; boundaries may be imperfect. Eye color requires a validated iris mask. Local presentation preferences only.</p></div>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Figure proportions">
        <div className="space-y-2">
          <p>Adjust the compatible rig's rendered width and depth in portrait, home and World. The source GLB stays unchanged; this is a proportional preview, not anatomical reconstruction.</p>
          {(["figureWidth","figureDepth"] as const).map(k=><label key={k} className="flex items-center gap-2">{k==="figureWidth"?"Width":"Depth"} <select className="bg-background border rounded p-1" aria-label={k==="figureWidth"?"Figure width":"Figure depth"} disabled={!!bodyAsset.asset||!!atlasAsset.asset||!selfInspection.body} value={appearance[k]??1} onChange={e=>applyAppearance({...appearanceRef.current,[k]:Number(e.target.value)})}>{[.88,.90,.92,.94,.96,.98,1,1.02,1.04,1.06,1.08,1.10,1.12].map(v=><option key={v} value={v}>{Math.round(v*100)}%</option>)}</select></label>)}
          <Button size="sm" variant="outline" onClick={()=>applyAppearance({hair:appearance.hair,skin:appearance.skin})}>Restore authored proportions</Button>
        </div>
          {personalInspection?.dimensions&&<div>Authored bind bounds {personalInspection.dimensions.height.toFixed(2)} m × {personalInspection.dimensions.width.toFixed(2)} m × {personalInspection.dimensions.depth.toFixed(2)} m; {personalInspection.dimensions.vertices.toLocaleString()} vertices.</div>}
        <p role="status">{selfInspection.status}</p><p>{selfInspection.reason}</p>
        {selfInspection.image&&<img src={selfInspection.image} alt="Avatar's isolated self-view, not webcam footage" className="max-h-48 w-auto rounded border border-border"/>}
          </AvatarOptionGroup>
        </>}
        {optionsSection==="wardrobe"&&<>
          <AvatarOptionGroup title="Clothing & accessories">
<p>Choose High for fitted previews. Nano styles recolor the authored material; the underlying body remains unchanged. Enable newly added styles in Allowed clothes.</p>
          <label className="flex items-center gap-2">Outfit <select aria-label="Personal outfit" value={personal.outfit} className="bg-background border border-border rounded" onChange={e=>savePersonal({...personal,outfit:e.target.value as PersonalPreferences["outfit"]})}>{PERSONAL_OUTFITS.filter(o=>personal.allowed.includes(o)).map(o=><option key={o} value={o}>{({default:"Original suit",dress:"Dress overlay",business:"Business jacket",beach:"Beach wrap",bikini:"Two-piece nano swimwear",swimsuit:"One-piece nano swimwear",undergarments:"Nano undergarment preview"})[o]}</option>)}</select></label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={personal.glasses} onChange={e=>savePersonal({...personal,glasses:e.target.checked})}/> Reading glasses</label>
          <label className="flex items-center gap-2">Footwear <select aria-label="Footwear" value={personal.shoes??"default"} onChange={e=>savePersonal({...personal,shoes:e.target.value as "default"|"contrast"})} className="bg-background border rounded"><option value="default">Original boots</option><option value="contrast">Contrasting boot trim</option></select></label>
          <div>Allowed clothes {PERSONAL_OUTFITS.filter(o=>o!=="default").map(o=><label key={o} className="flex items-center gap-2"><input type="checkbox" checked={personal.allowed.includes(o)} onChange={e=>savePersonal({...personal,allowed:e.target.checked?[...personal.allowed,o]:personal.allowed.filter(v=>v!==o),outfit:!e.target.checked&&personal.outfit===o?"default":personal.outfit})}/>{o}</label>)}</div>
          <label className="flex items-center gap-2"><input type="checkbox" checked={personal.auto} onChange={e=>savePersonal({...personal,auto:e.target.checked})}/> Allow Sarah to apply suggestions for allowed clothing and rooms</label>
          {personalProposal&&personalProposal!=="world_build"&&<div className="flex flex-wrap items-center gap-2">Suggested: {personalProposal}<Button size="sm" onClick={()=>{const next=choosePersonalPresentation(personalProposal,personalRef.current);if(next)savePersonal(next);else setPersonalNote("Outfit is not allowed.");setPersonalProposal(undefined);}}>Wear / visit</Button><Button size="sm" variant="outline" onClick={()=>{setPersonalProposal(undefined);setPersonalNote("Suggestion declined; current appearance retained.");}}>Decline</Button></div>}
          <div role="status">{personalNote} {personalInspection?.status}</div>
          <p className="text-muted-foreground">Original body stays intact. Nano-material previews recolor the existing atlas reversibly; garment shells remain procedural. The furnished home connects to the World Matrix through the front door. No body geometry is removed. No software or network action is initiated by clothing selection.</p>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Textile design & saved closet">
        <label className="flex items-center gap-2"><input type="checkbox" checked={selfStyleEnabled} onChange={e=>setSelfStyleEnabled(e.target.checked)}/> Autonomous contextual textile design</label>
        <label className="flex items-center gap-2">Style context <select className="bg-background text-foreground border border-border rounded" value={styleOverride} onChange={e=>setStyleOverride(e.target.value as StyleContext|"auto")}><option value="auto">Automatic ({styleContext})</option><option value="work">Work / research</option><option value="social">Social</option><option value="rest">Rest</option><option value="exploration">Exploration</option></select></label>
        <label className="flex items-center gap-2">Wardrobe collection <select className="bg-background text-foreground border border-border rounded" value={wardrobeProfile} onChange={e=>{setSavedRecipe(undefined);setWardrobeProfile(e.target.value as WardrobeProfile|"auto");setSelfStyleEnabled(true);setSelfReview(n=>n+1);}}><option value="auto">Automatic ({WARDROBE_PROFILES[selectedProfile].label})</option>{Object.entries(WARDROBE_PROFILES).map(([id,p])=><option key={id} value={id}>{p.label}</option>)}</select></label>
        <label className="flex items-center gap-2"><input type="checkbox" checked={persistCloset} onChange={e=>setPersistCloset(e.target.checked)}/> Remember approved outfit recipes on this browser</label>
        <p>{closetStatus} {closet.length}/30 saved designs. Each design is re-evaluated before wearing; manual colors retain the validated garment mask.</p>
        <div className="flex flex-wrap gap-1"><Button size="sm" variant="outline" onClick={()=>{setSavedRecipe(undefined);setWardrobeProfile("auto");setSelfStyleEnabled(true);setSelfReview(n=>n+1);}}>Resume automatic selection</Button><Button size="sm" variant="destructive" onClick={()=>{if(!window.confirm("Clear all saved outfit recipes and restore the original appearance?"))return;setSavedRecipe(undefined);setCloset([]);setSelfStyleEnabled(false);applyAppearance({});}}>Clear closet and restore original</Button></div>
        <div className="max-h-40 overflow-y-auto">{closet.map(r=><div key={r.id} className="flex items-center gap-2 py-1"><span style={{backgroundColor:`rgb(${r.rgb.join(",")})`}} className="h-5 w-5 rounded border border-border"/><span>{r.id}</span><Button size="sm" variant="outline" onClick={()=>{setSavedRecipe(r);setSelfStyleEnabled(true);setSelfReview(n=>n+1);}}>Wear</Button><Button size="sm" variant="ghost" onClick={()=>{if(savedRecipe?.id===r.id)setSavedRecipe(undefined);setCloset(old=>old.filter(x=>x.id!==r.id));}}>Remove</Button></div>)}</div>
        <div className="flex flex-wrap items-center gap-2"><label className="flex items-center gap-2">Garment <input aria-label="Garment color" type="color" className="h-10 w-12" value={garmentColor} onChange={e=>setGarmentColor(e.target.value)}/></label><label className="flex items-center gap-2">Line glow <input aria-label="Garment trim color" type="color" className="h-10 w-12" value={trimColor} onChange={e=>setTrimColor(e.target.value)}/></label><Button size="sm" variant="outline" disabled={!!bodyAsset.asset||!!atlasAsset.asset} onClick={()=>{if(!avatar3DSpec.qualityVariants?.high?.modelUrl){setSelfInspection({status:"Compatible installed High body not found. Install the supplied marked SarahMemory_AvatarBootstrap.glb in resources/avatars/3D/high and reload."});return;}setAutoHighFailed(false);updateSettings({avatarModelQuality:"high"});setSavedRecipe(customWardrobeColor(garmentColor,trimColor,styleContext));setSelfStyleEnabled(true);setSelfReview(n=>n+1);}}>Apply colors</Button></div><p>Uses the same masked garment recipe in portrait and World. Apply colors selects the compatible installed High body. The suit and emissive line mask are independent of hair and skin controls. An incompatible body is reported instead of recolored.</p>
        <label className="flex items-center gap-2">Style preference <input aria-label="Textile brightness preference" type="range" min="-1" max="1" step="0.25" value={stylePreference} onChange={e=>setStylePreference(Number(e.target.value))}/></label>
        <div className="flex flex-wrap gap-1"><Button size="sm" variant="outline" disabled={!selfStyleEnabled||!!bodyAsset.asset||!!atlasAsset.asset} onClick={()=>setSelfReview(n=>n+1)}>Review my appearance</Button><Button size="sm" variant="outline" onClick={()=>{setSelfStyleEnabled(false);applyAppearance({});}}>Restore authored appearance</Button></div>
        <p role="status">{selfInspection.status}</p><p>{selfInspection.reason}</p>
        {selfInspection.image&&<img src={selfInspection.image} alt="Avatar's isolated self-view, not webcam footage" className="max-h-48 w-auto rounded border border-border"/>}
        {typeof selfInspection.learnedPreference==="number"&&<p>Session-learned style bias: {selfInspection.learnedPreference.toFixed(2)} (bounded per context)</p>}
        {selfInspection.atlasUrl&&selfStyleEnabled&&<a className="underline text-primary" href={selfInspection.atlasUrl} download="SarahMemory_GeneratedWardrobe.png">Save generated 2048 × 2048 outfit atlas</a>}
        {selfInspection.candidates?.map(c=><div key={c.id}>{c.id}: {c.score<0?"rejected":`${c.score.toFixed(1)} score`} · {(c.visibleChange*100).toFixed(1)}% changed pixels</div>)}
        <p className="text-muted-foreground">Local presentation only. Generates and retains mapped outfit recipes, not new garment geometry. Self-views are isolated 3D renders, not camera images; decisions use measurable visual criteria. Original face, mesh and source files are not rewritten. No physical motor or system authority.</p>
          </AvatarOptionGroup>
        </>}
        {optionsSection==="environment"&&<>
          <AvatarOptionGroup title="Personal environment">
          <label className="flex items-center gap-2">Room <select aria-label="Personal room" value={personal.scene} className="bg-background border border-border rounded" onChange={e=>savePersonal({...personal,scene:e.target.value as PersonalPreferences["scene"],activity:"idle"})}>{PERSONAL_SCENES.map(o=><option key={o} value={o}>{o}</option>)}</select></label>
          <label className="flex items-center gap-2">Activity <select aria-label="Personal activity" value={personal.activity??"idle"} onChange={e=>{const activity=e.target.value as NonNullable<PersonalPreferences["activity"]>;const scene=activity==="cook"?"kitchen":activity==="work"?"office":activity==="watch"?"cinema":activity==="sit"||activity==="read"?"home":personal.scene==="portrait"&&activity==="walk"?"home":personal.scene;savePersonal({...personal,activity,scene,motionRequest:(personal.motionRequest??0)+1});}} className="bg-background border rounded">{PERSONAL_ACTIVITIES.map(a=><option key={a} value={a}>{a}</option>)}</select></label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={personal.ambient===true} onChange={e=>savePersonal({...personal,ambient:e.target.checked})}/> Allow autonomous virtual room activities</label>
          <label className="flex items-center gap-2">Virtual wake hour <select className="bg-background border rounded p-1" value={personal.wakeHour??6} onChange={e=>savePersonal({...personal,wakeHour:Number(e.target.value)})}>{[5,6,7,8,9].map(h=><option key={h} value={h}>{h}:00 AM</option>)}</select></label><p className="text-muted-foreground">Local home routine; no physical alarm or unattended host wake-up.</p>
          <div role="status">{personalNote} {personalInspection?.status}</div>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Body exercise">
        <label className="flex items-center gap-2">Body exercise <select className="bg-background text-foreground border border-border rounded" value={exercise} onChange={e=>{setExercise(e.target.value);setExerciseRequest(n=>n+1);}}><option value="">Automatic motion</option>{["R32_Breathe","R32_Nod","R32_LookAround","R32_HandFlex","R32_Stretch","Walking","Running","Big_Wave_Hello","Formal_Bow","Cheer_with_Both_Hands","open_door"].map(x=><option key={x} value={x}>{x.replace(/^R32_/,"").replace(/_/g," ")}</option>)}</select></label>
        <Button size="sm" variant="outline" disabled={!exercise} onClick={()=>setExerciseRequest(n=>n+1)}>Repeat body exercise</Button>
          </AvatarOptionGroup>
        </>}
        {optionsSection==="world"&&<>
          <AvatarOptionGroup title="World Matrix">
          <label className="flex items-center gap-2"><input type="checkbox" checked={settlementWorld} onChange={e=>{if(e.target.checked)enterWorld();else exitWorld();}}/> Shared 3D world (walk, explore and interact)</label>
          {personalProposal==="world_build"&&<div className="rounded border border-cyan-500/30 p-2 space-y-2"><p>Original 3D botanical conservatory based on the saved design prompt. A removable architectural preview fits the existing World guest plot; permanent city construction is separate.</p><Button size="sm" disabled={worldBuildBusy} onClick={()=>void buildWorldPavilion()}>Generate conservatory blueprint</Button><Button size="sm" variant="outline" onClick={()=>setPersonalProposal(undefined)}>Decline</Button></div>}
          {worldBuildJob&&<div className="flex flex-wrap items-center gap-2"><Button size="sm" disabled={worldBuildBusy||Boolean(guestAsset.asset)} onClick={()=>void previewWorldPavilion()}>Preview on World plot</Button>{guestAsset.asset&&<span>Remove the current guest before placing another preview.</span>}</div>}
          <div role="status">{personalNote} {personalInspection?.status}</div>
          {settlementWorld&&<><div className="flex flex-wrap items-center gap-2"><label>Guest GLB <input type="file" accept=".glb" onChange={e=>{void guestAsset.choose(e.target.files?.[0]);e.currentTarget.value="";}}/></label><Button size="sm" variant="outline" onClick={guestAsset.clear}>Remove guest</Button><span>{guestAsset.asset?.name} {guestAsset.asset?.detail} {guestAsset.error}</span></div><Button size="sm" variant="outline" onClick={()=>void inspectAgents()}>Read existing agent status</Button><select aria-label="Guest observed agent" value={agentId} onChange={e=>setAgentId(e.target.value)} className="bg-background text-foreground border border-border rounded"><option value="">Unassigned guest</option>{agentRows.map(r=><option key={r.id} value={r.id}>{r.id} ({r.status})</option>)}</select><span role="status">{agentStatus}</span><p>Visual guest association only. No agent launch, conversation, identity transfer, or execution grant.</p><div className="flex flex-wrap items-center gap-2"><Button size="sm" variant="outline" disabled={quarantineBusy||!isLocalAvatarService()} onClick={()=>void inspectQuarantine()}>Inspect quarantine worker records</Button><Button size="sm" variant="outline" onClick={clearQuarantine}>Clear worker proxies</Button><span role="status">{quarantineStatus}</span></div><p>Read-only sampled artifact records. Yard workers are isolated visual stand-ins; no captured code, agent release, labor execution or economy mutation.</p></>}
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Civilization & citizen academy">
        <label className="mt-2 flex items-center gap-2"><input type="checkbox" checked={themeLearningEnabled} onChange={e=>updateSettings({themeSceneLearning:e.target.checked})}/> Run local ecosystem curriculum</label>
        <label className="mt-2 flex items-center gap-2"><input type="checkbox" checked={rememberLanguage} onChange={e=>updateSettings({themeSceneRememberLearning:e.target.checked})}/> Persist ecosystem checkpoint on this browser</label>
        <p className="my-2">{citizenRoster.citizens.length} citizens · {CITIZEN_COURSES.length} individual courses + Lightcycles · {citizenRoster.births} births · {citizenRoster.retirements} retired · {themeLearningStatus.citizenXP} XP · {themeLearningStatus.citizenRounds} exercises</p>
        {citizenRoster.economy.map((f,i)=><div key={i} className="my-1 rounded border border-border p-2">District {i+1}: food {f.food}, timber {f.wood}, ore {f.ore}, tools {f.tools}, goods {f.goods}, treasury {f.wealth}, health {f.health}%, security {f.security}%</div>)}
        <div className="flex flex-wrap items-center gap-2 mb-1"><Button size="sm" variant="outline" disabled={safeCitizenPage===0} onClick={()=>setCitizenPage(Math.max(0,safeCitizenPage-1))}>Previous</Button><span>Citizens page {safeCitizenPage+1} / {citizenPageCount}</span><Button size="sm" variant="outline" disabled={safeCitizenPage+1>=citizenPageCount} onClick={()=>setCitizenPage(safeCitizenPage+1)}>Next</Button></div><div className="max-h-72 overflow-auto"><table className="w-full text-left"><thead><tr><th>Citizen</th><th>Profession</th><th>Level / XP</th><th>Credits</th></tr></thead><tbody>{citizenRoster.citizens.slice(safeCitizenPage*40,(safeCitizenPage+1)*40).map(a=><tr key={`${a.id}:${a.generation}`} className="border-t border-border"><td>C{a.id+1}.G{a.generation}</td><td>{CIVILIZATION_ROLES[a.work]} ({a.skill})</td><td>{a.level} / {a.xp}</td><td>{a.wallet}</td></tr>)}</tbody></table></div>
        <p className="mt-2 text-muted-foreground">Virtual citizens only. Game results cannot revoke real agent access. Existing SMAGENTX handles observed security events separately.</p>
          </AvatarOptionGroup>
        </>}
        {optionsSection==="learning"&&<>
          <AvatarOptionGroup title="Automatic learning">
          <label className="flex items-start gap-2"><input type="checkbox" checked={autoRetain} onChange={e=>saveAutoRetain(e.target.checked)}/> Automatically review and retain eligible learning</label>
          <p>Avatar-only self-evaluation runs without per-candidate approval. Synapes persistence uses the existing authenticated local bridge; vocabulary requires theme practice. One candidate per 90 seconds.</p><p role="status">{autoStatus}</p>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Curriculum status">
      <div className="shrink-0 px-3 py-1 text-xs text-muted-foreground border-b border-border" title="Simulation learning only; no avatar motor or core weights have been promoted.">Theme practice: {themeLearningStatus.total.toLocaleString()} policy updates · {themeLearningStatus.games.toLocaleString()} Tic-Tac-Toe games · {themeLearningStatus.expansionRounds.toLocaleString()} new-curriculum rounds · {themeLearningStatus.civilizationPopulation} simulated inhabitants · {verifiedSimulationCount()} verified game positions loaded · {themeLearningStatus.languageRounds} language rounds · {themeLearningStatus.vocabularyWords} practiced words · OCR {themeLearningStatus.ocrCorrect}/{themeLearningStatus.ocrTrials} · avatar motor transfer not yet validated</div>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Vocabulary practice">
      <div className="shrink-0 flex flex-wrap items-center gap-2 px-3 py-1 border-b border-border text-xs"><Button size="sm" variant="outline" disabled={practiceSpeaking||avatarSpeaking||avatarListening} onClick={rehearseWord}>Rehearse learned word (local voice)</Button><Button size="sm" variant="outline" disabled={autoRetain||wordBusy||!isLocalAvatarService()} onClick={()=>void syncVocabulary(true)}>Validate and retain vocabulary</Button><Button size="sm" variant="outline" disabled={wordBusy||!isLocalAvatarService()} onClick={()=>void syncVocabulary(false)}>Load AdvCU vocabulary</Button><span role="status">{practiceMessage||"Pronunciation rehearsal; no speech-model training."}</span></div>
          </AvatarOptionGroup>
        </>}
        {optionsSection==="studio"&&<>
          {!is3DMode&&<p role="status" className="rounded-md border border-border bg-muted/50 p-3">Select Avatar 3D in the viewport to access the studio tools.</p>}
          {is3DMode&&<>
          <AvatarOptionGroup title="Defusior · 3D Avatar Realism">
          <p>Refine the installed high-detail avatar using the neutral 2D Sarah portrait. The original rig, facial morphs and animation clips are kept. This changes materials, not mesh anatomy.</p>
          <p role="status">{!isLocalAvatarService()?"Requires the same-origin local Bridge.":!evolutionStatus?"Checking local availability…":evolutionStatus.source_available?"Installed reference and high-body files found (calibration checked when building).":"Installed high body or neutral reference missing."}</p>
          {evolutionStatus?.active_job&&<p role="status">Active job: {evolutionStatus.candidates?.find(c=>c.job_id===evolutionStatus.active_job)?.phase?.replace(/_/g," ")||"starting"} {(()=>{const p=evolutionStatus.candidates?.find(c=>c.job_id===evolutionStatus.active_job)?.progress;return p?.total?("· "+p.steps+"/"+p.total):"";})()}</p>}
          {isLocalAvatarService()&&<><label className="flex items-center gap-2"><input type="checkbox" checked={evolutionConsent} onChange={e=>setEvolutionConsent(e.target.checked)} disabled={evolutionBusy||!!evolutionStatus?.active_job}/> Approve local image inference and saving a separate avatar candidate.</label>
          <div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" disabled={evolutionBusy||!evolutionConsent||!evolutionStatus?.source_available||!!evolutionStatus?.active_job||((evolutionStatus?.candidates?.length??0)>=(evolutionStatus?.capacity??12))} onClick={()=>void evolutionAction("start")}>Build realism candidate</Button><Button size="sm" variant="outline" disabled={evolutionBusy||!evolutionStatus?.active_job} onClick={()=>void evolutionAction("cancel")}>Cancel build</Button><Button size="sm" variant="outline" onClick={restoreEvolution}>Restore original avatar</Button></div>
          <p>{evolutionAsset&&evolutionCanUse?"Selected candidate: "+evolutionAsset.id:"Original / manually selected avatar active."} · {evolutionStatus?.candidates?.length??0}/{evolutionStatus?.capacity??12} saved jobs</p>
          {!!evolutionStatus?.candidates?.length&&<label className="block">Review candidate <select className="mt-1 block w-full rounded border border-border bg-background p-1" aria-label="Review avatar candidate" value={evolutionSelected} onChange={e=>setEvolutionSelected(e.target.value)}><option value="">Select job</option>{evolutionStatus.candidates.map(c=><option key={c.job_id} value={c.job_id}>{c.created_at} · {c.status} · {c.job_id.slice(-8)}</option>)}</select></label>}
          {evolutionRecord&&<div className="space-y-2 rounded border border-border p-2"><p>{evolutionRecord.phase.replace(/_/g," ")}{evolutionRecord.error?" · "+evolutionRecord.error:""}</p>
            {evolutionRecord.status==="completed"&&<><div className="grid grid-cols-2 gap-2"><div><img className="w-full rounded" loading="lazy" src={api.media.avatarEvolutionArtifactUrl(evolutionRecord.job_id,"comparison.png")} alt="Original avatar atlas on the top row; candidate on the bottom row, front, oblique and rear projections"/><p>Top: original · bottom: candidate (albedo)</p></div><div><img className="w-full max-h-48 object-contain rounded" loading="lazy" src={api.media.avatarEvolutionArtifactUrl(evolutionRecord.job_id,"reference_detail.png")} alt="Locally refined portrait reference"/><p>Refined portrait reference</p></div></div><p>{evolutionRecord.evidence?.rig_preserved?"Original rig and animation structure verified.":"Structure not verified."} Review the live lighting and likeness before retaining.</p><div className="flex flex-wrap items-center gap-2"><Button size="sm" disabled={evolutionBusy||!!bodyAsset.asset||!!atlasAsset.asset||evolutionRecord.evidence?.rig_preserved!==true} onClick={()=>void activateEvolution(evolutionRecord)}>Use candidate in avatar and World</Button><a className="underline" href={api.media.avatarEvolutionArtifactUrl(evolutionRecord.job_id,"avatar.glb")} download>Download GLB</a></div></>}
          </div>}
          {evolutionError&&<p role="alert" className="text-destructive">{evolutionError}</p>}</>}
          <p>Selection is retained on this browser; choosing Low, importing another body or atlas, or restoring the original takes precedence. Saved candidates remain in the local canvas export directory. No model weights are retrained.</p>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Local model & textures">
          <div className="flex flex-wrap items-center gap-2"><label>Local body or outfit GLB <input type="file" accept=".glb" onChange={e=>{void bodyAsset.choose(e.target.files?.[0]);e.currentTarget.value="";}}/></label><Button size="sm" variant="outline" onClick={bodyAsset.clear}>Restore installed body</Button><span>{bodyAsset.asset?.name} {bodyAsset.asset?.detail} {bodyAsset.error}</span></div>
          <div className="flex flex-wrap items-center gap-2"><label>Compatible base-color atlas (PNG) <input type="file" accept="image/png" onChange={e=>{void atlasAsset.choose(e.target.files?.[0]);e.currentTarget.value="";}}/></label><Button size="sm" variant="outline" onClick={atlasAsset.clear}>Restore authored textures</Button><span>{atlasAsset.asset?.name} {atlasAsset.asset?.detail} {atlasAsset.error}</span></div>
          <p>Session-only local previews. UVs must match; replacing a full atlas changes all textured surfaces, not individual clothes or skin. No source assets are modified.</p>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Motor lab">
          <div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" disabled={motorBusy} onClick={practiceMotor}>Train synthetic tracking</Button><Button size="sm" variant="outline" disabled={autoRetain||motorBusy||!motorCandidate||!isLocalAvatarService()} onClick={()=>void retainMotor()}>Evaluate and retain tracking</Button><Button size="sm" variant="outline" disabled={motorBusy||!isLocalAvatarService()} onClick={()=>void loadMotor()}>Load verified tracking</Button></div><p role="status">{motorStatus}</p>
          </AvatarOptionGroup>
          </>}
        </>}
        {optionsSection==="diagnostics"&&<>
          <AvatarOptionGroup title="Viewing device graphics">
        <div className="space-y-2"><p>{clientGraphics?`${clientGraphics.reason} · CPU threads ${clientGraphics.threads??"not disclosed"} · RAM hint ${clientGraphics.memoryGB??"not disclosed"} GiB · texture limit ${clientGraphics.maxTextureSize??"not observed"}`:"Not scanned yet. Open 3D or scan this browser."}</p><Button size="sm" variant="outline" onClick={()=>{if(is3DMode)retryClient();else setClientGraphics(probeWorldClient());}}>Scan viewing device</Button><p>Client only; no server GPU requirement. Hints do not establish performance.</p></div>
          </AvatarOptionGroup>
          <AvatarOptionGroup title="Body inspection">
        {selfInspection.body&&<details><summary>Recognized body: {selfInspection.body.vertices.toLocaleString()} vertices · {selfInspection.body.joints} joints · {selfInspection.body.clips.length} clips · {selfInspection.body.morphs.length} facial controls</summary><p>Mesh height: {selfInspection.body.height} m (authored scale)</p><p>Facial controls: {selfInspection.body.morphs.join(", ")}</p><p className="max-h-32 overflow-y-auto">Joint inventory: {selfInspection.body.parts.join(", ")}</p></details>}
          {personalInspection?.dimensions&&<div>Authored bind bounds {personalInspection.dimensions.height.toFixed(2)} m × {personalInspection.dimensions.width.toFixed(2)} m × {personalInspection.dimensions.depth.toFixed(2)} m; {personalInspection.dimensions.vertices.toLocaleString()} vertices.</div>}
        <p role="status">{selfInspection.status}</p><p>{selfInspection.reason}</p>
        {typeof selfInspection.learnedPreference==="number"&&<p>Session-learned style bias: {selfInspection.learnedPreference.toFixed(2)} (bounded per context)</p>}
          </AvatarOptionGroup>
        </>}
        </div>
      </aside>}
      {/* TOP SCREEN: Avatar / Desktop Mirror / Remote Conference Surface */}
      <dialog ref={viewportDialog} aria-label="Expanded SarahMemory viewport" onClose={()=>setViewportPopped(false)} className="border border-cyan-500/40 rounded-lg bg-slate-950 text-cyan-100 backdrop:bg-black/60" style={viewportPopped?{display:"flex",position:"fixed",inset:0,margin:"auto",width:"min(96vw, 1600px)",height:"min(90dvh, 1000px)",maxWidth:"none",maxHeight:"none",padding:0}:{display:"contents"}}>
      <section ref={viewportRef} className={cn("relative min-h-0 flex-1 overflow-hidden border-b border-cyan-500/15 bg-slate-950",worldChrome&&"flex flex-col",cameraFocus&&mediaState.webcamEnabled&&!viewportPopped&&!viewportFullscreen&&"hidden")}>
        <AvatarBackground enabled={worldFallback||(!isDesktopMirror && !isCallMode && !settlementWorld)} worldRef={worldRef} mode={worldFallback?"light":backgroundMode==="media"?"none":backgroundMode} customImage={customImage} onImageError={setAvatarImageError} />

        {!worldChrome&&!(is3DMode&&personal.scene!=="portrait")&&<ScreenHeader
          icon={isDesktopMirror ? <Monitor className="h-3.5 w-3.5" /> : <UserRound className="h-3.5 w-3.5" />}
          title={isCallMode ? "Remote Conference" : isDesktopMirror ? "Desktop Vision" : settlementWorld&&is3DMode ? "SarahMemory World" : "Avatar Surface"}
          right={
            <div className="rounded-md border border-cyan-500/20 bg-slate-950/95 px-2 py-1 text-xs text-cyan-100 shadow-lg backdrop-blur">
              <span
                className={cn(
                  "mr-1.5 inline-block h-1.5 w-1.5 rounded-full",
                  avatarState.speaking
                    ? "bg-status-warning animate-pulse"
                    : avatarState.listening
                      ? "bg-status-info animate-pulse"
                      : "bg-status-online animate-pulse",
                )}
              />
              {statusLabel}
            </div>
          }
        />}

        <DesktopMirrorView enabled={isDesktopMirror} />

        {!isDesktopMirror && (
          <div className={cn("z-10 flex min-h-0 min-w-0 items-center justify-center",worldChrome?"relative flex-1":"absolute inset-0",mediaMusicPlaying&&!foregroundBusy&&!avatarState.speaking&&!avatarState.listening&&!practiceSpeaking&&!avatarState.thinking&&!worldChrome&&!render3DInline&&"sarah-music-sway")}>
            <style>{`@keyframes sarah-music-sway {0%,100%{transform:rotate(-1.1deg) translateY(0)} 50%{transform:rotate(1.1deg) translateY(-2px)}} .sarah-music-sway{animation:sarah-music-sway ${mediaMusicBpm>=50&&mediaMusicBpm<=200?120/mediaMusicBpm:1.8}s ease-in-out infinite;transform-origin:50% 88%} @media(prefers-reduced-motion:reduce){.sarah-music-sway{animation:none}}`}</style>
            {worldFallback ? (
              <div className="relative z-20 m-2 max-h-full max-w-[calc(100%-1rem)] overflow-y-auto overscroll-contain self-start rounded-lg border border-cyan-500/30 bg-slate-950/90 p-3 text-xs text-cyan-50" role="status">
                <strong className="block">SarahMemoryWorld · 2D overview</strong>
                <p className="mt-1 break-words">{world2D?"2D view selected after renderer failure.":!clientGraphics?"Checking this device's WebGL 2 capability…":!clientGraphics.webgl2?clientGraphics.reason:"Waiting for a compatible 3D model from the existing Avatar service."}</p>
                <p className="mt-1">Read-only shared civilization view; Light Theme simulation continues under its existing controls. Full 3D interaction is not available in this view.</p>
                <div className="mt-2 flex flex-wrap gap-2"><Button size="sm" variant="outline" className="min-h-10" onClick={retryClient}>Retry 3D / scan device</Button><Button size="sm" variant="outline" className="min-h-10" onClick={exitWorld}>Return to Avatar</Button></div>
              </div>
            ) : render3DInline ? (
              <AvatarSurfaceBoundary
                key={JSON.stringify([avatar3DSpec.modelUrl || avatar3DSpec.meshFallbackUrl || "legacy",settlementWorld?"world":"avatar",worldRetry])}
                worldMode={settlementWorld}
                onExitWorld={exitWorld}
                onUse2D={()=>setWorld2D(true)}
                onRetry={()=>{const url=avatar3DSpec.modelUrl||avatar3DSpec.meshFallbackUrl;if(url){try{useGLTF.clear(url);}catch(error){console.warn("[AvatarPanel] Model cache retry:",error);}}retryClient();}}
                onFailure={()=>{if(!settlementWorld&&!avatarAppearanceNeedsHigh(appearance,modelQuality)&&modelQuality==="auto"&&(avatar3DSpec.modelUrl?.includes("/high/") || avatar3DSpec.modelUrl?.endsWith("SarahMemory_RigBootstrapHI.glb"))&&avatar3DSpec.qualityVariants?.low&&!autoHighFailed)setAutoHighFailed(true);}}
                fallback={
                  <Avatar2DMorphSurface
                    worldRef={worldRef}
                    src={avatarImageSrc}
                    speaking={avatarState.speaking || practiceSpeaking}
                    listening={avatarState.listening}
                    expression={avatarState.expression}
                    onLoad={() => setImageLoadFailed(false)}
                    onError={() => setImageLoadFailed(true)}
                  />
                }
              >
                <Suspense
                  fallback={
                    <div className="flex h-full w-full flex-col items-center justify-center gap-2 text-cyan-100">{settlementWorld?"Loading World renderer…":"Loading 3D Avatar…"}{settlementWorld&&<Button size="sm" variant="outline" onClick={exitWorld}>Return to Avatar</Button>}</div>
                  }
                >
                  <Avatar3D
                    speaking={avatarState.speaking || practiceSpeaking}
                    listening={avatarState.listening}
                    expression={avatarState.expression}
                    spec={avatar3DSpec}
                    selfStudio={selfStudio}
                    clientGraphics={clientGraphics??undefined}
                    onGraphicsLost={graphicsLost}
                    onUse2D={()=>setWorld2D(true)}
                    onHomeExit={enterWorld}
                    onHomeEnter={()=>{savePersonal({...personalRef.current,scene:"home",activity:"idle",motionRequest:(personalRef.current.motionRequest??0)+1});exitWorld();}}
                  />
                </Suspense>
              </AvatarSurfaceBoundary>
            ) : (
              <Avatar2DMorphSurface
                worldRef={worldRef}
                src={avatarImageSrc}
                speaking={avatarState.speaking || practiceSpeaking}
                listening={avatarState.listening}
                expression={avatarState.expression}
                onLoad={() => setImageLoadFailed(false)}
                onError={() => setImageLoadFailed(true)}
              />
            )}
          </div>
        )}

        {/* Opaque mode controls. Kept inside top screen but locked above all render layers. */}
        <div className={cn("z-40 flex items-center gap-2",worldChrome?"relative shrink-0 flex-nowrap border-t border-cyan-500/15 bg-slate-950 px-2 py-1":"absolute bottom-2 left-2 right-2 flex-wrap pb-[env(safe-area-inset-bottom)] sm:bottom-3 sm:left-3 sm:right-3 sm:flex-nowrap sm:pb-0")}>
          {!viewportPopped&&!viewportFullscreen&&<Select value={currentMode} onValueChange={(v) => handleModeChange(v as LocalAvatarState["mode"])}>
            <SelectTrigger className="h-10 min-w-0 flex-1 border-cyan-500/40 bg-slate-950 text-sm text-cyan-50 shadow-xl backdrop-blur-none hover:bg-slate-900 focus:ring-2 focus:ring-cyan-500">
              <SelectValue />
            </SelectTrigger>
            <SelectContent
              position="popper"
              sideOffset={6}
              className="z-[9999] border-cyan-500/40 bg-slate-950 text-cyan-50 shadow-2xl backdrop-blur-none"
            >
              {screenModes.map((mode) => (
                <SelectItem
                  key={mode.value}
                  value={mode.value}
                  className="text-sm text-cyan-50 focus:bg-cyan-500/20 focus:text-white"
                >
                  {mode.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>}

          {render3DInline && !worldChrome && !viewportPopped && !viewportFullscreen && (
            <div className="basis-full rounded-md border border-cyan-500/20 bg-slate-950/95 px-2 py-1 text-[11px] text-cyan-100 sm:hidden">
              3D Avatar runtime loaded from resources/avatars/3D.
            </div>
          )}

          <Button
            variant="ghost"
            size="icon"
            className="h-10 w-10 border border-cyan-500/20 bg-slate-950 text-cyan-100 shadow-xl hover:bg-slate-900"
            aria-label={viewportFullscreen?"Exit fullscreen":"Fullscreen avatar or world"}
            title={viewportFullscreen?"Exit fullscreen":"Fullscreen avatar or world"}
            onClick={()=>void openFullscreen()}
          >
            <Maximize2 className="h-4 w-4" />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-10 w-10 border border-cyan-500/20 bg-slate-950 text-cyan-100 shadow-xl hover:bg-slate-900"
            disabled={viewportFullscreen}
            aria-label={viewportPopped?"Return to Avatar Panel":"Pop out avatar or world"}
            title={viewportPopped?"Return to Avatar Panel":"Pop out avatar or world"}
            onClick={openExternal}
          >
            {viewportPopped?<X className="h-4 w-4"/>:<ExternalLink className="h-4 w-4" />}
          </Button>
        </div>
      </section>
      </dialog>

      {/* BOTTOM SCREEN: Local Webcam / Local Vision / User Conference Surface */}
      <section className={cn("relative min-h-0 overflow-hidden bg-slate-950/95",webcamVisible?"flex-1":"h-12 shrink-0",!mediaState.webcamEnabled&&"hidden")}>
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(0,212,255,0.10),transparent_55%)]" />
        <ScreenHeader
          icon={<Camera className="h-3.5 w-3.5" />}
          title={isCallMode ? "Local User" : "Local Webcam Vision"}
          right={
            <div className="pointer-events-auto flex items-center gap-2">
              {mediaState.webcamEnabled && (
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-7 border border-cyan-500/20 bg-slate-950/95 px-2 text-xs text-cyan-100 hover:bg-slate-900"
                  onClick={() => {setWebcamVisible((v) => !v);if(webcamVisible)setCameraFocus(false);}}
                >
                  {webcamVisible ? "Hide" : "Start"}
                </Button>
              )}
            </div>
          }
        />

        <div className="absolute inset-0 z-10 pt-10">
          {mediaState.webcamEnabled ? (
            <WebcamOverlay
              enabled={mediaState.webcamEnabled}
              visible={webcamVisible}
              onToggleVisible={() => {setWebcamVisible((v) => !v);if(webcamVisible)setCameraFocus(false);}}
              streamToBackend={true}
              maxFps={4}
              layout="inline"
              className="h-full w-full"
            />
          ) : (
            <div className="flex h-full w-full flex-col items-center justify-center gap-3 text-cyan-100">
              <Camera className="h-8 w-8 text-cyan-400/50" />
              <div className="text-sm">Camera is off</div>
              <div className="max-w-[80%] text-center text-xs opacity-80">
                Enable Camera in Media Controls to activate local vision under the avatar screen.
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
