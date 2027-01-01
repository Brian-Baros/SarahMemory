import React, { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { registerAvatarWebcam } from "@/lib/api";
import { apiFetch, getApiBase } from "@/lib/config";
import { Camera, EyeOff, Eye, AlertTriangle } from "lucide-react";

type VisionPolicy = {
  enabled?: boolean;
  accept_frontend_frames?: boolean;
  backend_controls_fps?: boolean;
  max_fps?: number;
  max_width?: number;
  max_height?: number;
  jpeg_quality?: number;
  frame_ttl_seconds?: number;
};

const DEFAULT_VISION_POLICY: Required<Pick<VisionPolicy, "enabled" | "accept_frontend_frames" | "backend_controls_fps" | "max_fps" | "max_width" | "max_height" | "jpeg_quality">> = {
  enabled: true,
  accept_frontend_frames: true,
  backend_controls_fps: true,
  max_fps: 2,
  max_width: 640,
  max_height: 360,
  jpeg_quality: 0.7,
};

function clampNumber(value: unknown, fallback: number, min: number, max: number): number {
  const n = typeof value === "number" && Number.isFinite(value) ? value : Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

/**
 * WebcamOverlay:
 * - Frontend authority: camera ON/OFF, show/hide preview, and user submit only.
 * - Backend authority: whether frames are accepted, max FPS, frame dimensions, learning policy.
 * - overlay layout: legacy corner camera overlay
 * - inline layout: full bottom-screen camera/vision pane for AvatarPanel dual-screen mode
 */
export function WebcamOverlay({
  enabled,
  visible,
  onToggleVisible,
  streamToBackend = true,
  maxFps = 4,
  layout = "overlay",
  className,
}: {
  enabled: boolean;
  visible: boolean;
  onToggleVisible: () => void;
  /** Legacy prop retained for compatibility. Backend policy is authoritative. */
  streamToBackend?: boolean;
  /** Legacy prop retained for compatibility. Backend policy max_fps is authoritative. */
  maxFps?: number;
  layout?: "overlay" | "inline";
  className?: string;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [policy, setPolicy] = useState<VisionPolicy>(DEFAULT_VISION_POLICY);
  const [policyReady, setPolicyReady] = useState(false);
  const [ingest, setIngest] = useState("Awaiting local vision policy");
  const [attentionEnabled, setAttentionEnabled] = useState(true);
  const [mimicEnabled, setMimicEnabled] = useState(true);
  const [pageVisible, setPageVisible] = useState(!document.hidden);
  function localBody() {
    try { const u = new URL(getApiBase(), window.location.href); return ["localhost", "127.0.0.1", "[::1]"].includes(u.hostname) && u.origin === window.location.origin && !u.username && !u.password && u.pathname === "/"; } catch { return false; }
  }
  useEffect(() => {
    const changed = () => setPageVisible(!document.hidden);
    document.addEventListener("visibilitychange", changed);
    return () => document.removeEventListener("visibilitychange", changed);
  }, []);

  useEffect(()=>{if(!enabled||!visible||!pageVisible||!ready||!localBody())return;return registerAvatarWebcam(()=>videoRef.current);},[enabled,visible,pageVisible,ready]);
  const isInline = layout === "inline";
  const backendAcceptsFrames = policyReady && policy.enabled === true && policy.accept_frontend_frames === true;
  const canStream = enabled && visible && pageVisible && backendAcceptsFrames && streamToBackend && localBody();
  const backendMaxFps = clampNumber(policy.max_fps, DEFAULT_VISION_POLICY.max_fps, 0.25, 10);
  const effectiveMaxFps = policy.backend_controls_fps === false ? clampNumber(maxFps, DEFAULT_VISION_POLICY.max_fps, 0.25, 10) : backendMaxFps;
  const targetWidth = Math.round(clampNumber(policy.max_width, DEFAULT_VISION_POLICY.max_width, 160, 1280));
  const targetHeight = Math.round(clampNumber(policy.max_height, DEFAULT_VISION_POLICY.max_height, 90, 720));
  const jpegQuality = clampNumber(policy.jpeg_quality, DEFAULT_VISION_POLICY.jpeg_quality, 0.35, 0.92);

  useEffect(() => {
    let cancelled = false;
    const loadPolicy = async () => {
      try {
        if (!localBody()) throw new Error("Vision ingest requires a same-origin local backend");
        const data = await apiFetch<any>("/api/vision/policy", { method: "GET", cache: "no-store", redirect: "error", timeoutMs: 4000 });
        const next = data?.policy && typeof data.policy === "object" ? data.policy : data;
        if (!cancelled && data?.ok === true && next && typeof next === "object") {
          setPolicy({ ...DEFAULT_VISION_POLICY, ...next });
          setPolicyReady(next.enabled === true && next.accept_frontend_frames === true);
        } else if (!cancelled) {
          setPolicyReady(false);
        }
      } catch {
        if (!cancelled) setPolicyReady(false);
      }
    };
    void loadPolicy();
    const timer = window.setInterval(loadPolicy, 15000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let cancelled = false;

    const start = async () => {
      setReady(false);
      if (!enabled || !visible || !pageVisible) return;

      setError(null);
      setReady(false);

      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: targetWidth }, height: { ideal: targetHeight }, facingMode: "user" },
          audio: false,
        });

        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          if (cancelled) return;
          setReady(true);
          stream.getVideoTracks().forEach(t => t.addEventListener("ended", () => { if (!cancelled) { setReady(false); setError("Camera stream ended"); } }, { once: true }));
        }
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : "Unable to access webcam";
        if (!cancelled) setError(msg);
      }
    };

    start();

    return () => {
      cancelled = true;
      if (stream) stream.getTracks().forEach((t) => t.stop());
    };
  }, [enabled, visible, pageVisible, targetWidth, targetHeight]);

  useEffect(() => {
    if (!canStream || !ready) return;
    let disposed = false;
    let timer: number | undefined;
    let controller: AbortController | undefined;
    async function capture() {
      if (disposed || document.hidden || !localBody()) return;
      const video = videoRef.current, canvas = canvasRef.current;
      if (!video || !canvas || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        timer = window.setTimeout(capture, 500); return;
      }
      controller = new AbortController();
      let delay = Math.max(1000, 1000 / effectiveMaxFps);
      try {
        const scale = Math.min(1, targetWidth / video.videoWidth, targetHeight / video.videoHeight);
        canvas.width = Math.max(1, Math.floor(video.videoWidth * scale));
        canvas.height = Math.max(1, Math.floor(video.videoHeight * scale));
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("Camera capture unavailable");
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const data = canvas.toDataURL("image/jpeg", jpegQuality);
        const result = await apiFetch<{ok?: boolean; frame?: {cached?: boolean; frame_id?: string}; attention?: {status?: string; mimic?: {status?: string; posture?: string; hands?: number; hand_status?: string}}; hud_packet?: {active_targets?: Array<{label?: string}>; vision?: {errors?: unknown[]}}}>("/api/vision/frame/submit", {
          method: "POST", signal: controller.signal, timeoutMs: 20000, redirect: "error", cache: "no-store",
          body: JSON.stringify({imageBase64: data, source: "webcam_overlay", cache_only: true, analyze: false, avatar_attention: attentionEnabled || mimicEnabled, avatar_mimic: mimicEnabled, learning_allowed: false, question: "Observe objects in this frame."}),
        });
        if (!disposed) {
          if (result.ok !== true || result.frame?.cached !== true) throw new Error("Backend did not confirm frame acceptance");
          const labels = (result.hud_packet?.active_targets || []).map(t => String(t.label || "")).filter(Boolean).slice(0, 4);
          setIngest("CORE frame accepted " + new Date().toLocaleTimeString() + (attentionEnabled ? " · attention: " + (result.attention?.status || "waiting") : labels.length ? " · " + labels.join(", ") : " · analysis on visual request") + (mimicEnabled ? " · pose: " + (result.attention?.mimic?.status || "waiting") + " / " + (result.attention?.mimic?.posture || "-") + " · hands: " + (result.attention?.mimic?.hand_status === "observed" ? result.attention.mimic.hands : "unavailable") : ""));
        }
      } catch(e) {
        delay = Math.max(delay, 3000);
        if (!disposed) setIngest("Vision ingest: " + (e instanceof Error ? e.message.slice(0, 120) : "request failed"));
      } finally {
        if (!disposed) timer = window.setTimeout(capture, delay);
      }
    }
    setIngest("Sending local camera frames…");
    void capture();
    return () => { disposed = true; controller?.abort(); if (timer !== undefined) window.clearTimeout(timer); };
  }, [canStream, effectiveMaxFps, ready, targetWidth, targetHeight, jpegQuality, attentionEnabled, mimicEnabled]);

  useEffect(() => { if (!enabled || !visible || !pageVisible) { setAttentionEnabled(false); setMimicEnabled(false); } }, [enabled, visible, pageVisible]);

  if (!enabled) return null;

  if (isInline) {
    return (
      <div className={cn("relative h-full w-full overflow-hidden bg-slate-950", className)}>
        {visible ? (
          <div className="relative h-full w-full">
            {error ? (
              <div className="flex h-full w-full items-center justify-center p-3 text-xs text-muted-foreground">
                <div className="flex max-w-[80%] items-center gap-2 rounded-lg border border-red-500/20 bg-red-950/20 p-3">
                  <AlertTriangle className="h-4 w-4" />
                  {error}
                </div>
              </div>
            ) : (
              <>
                <video ref={videoRef} className="block h-full w-full object-contain" playsInline muted />
                <canvas ref={canvasRef} className="hidden" />
                {!ready && (
                  <div className="absolute inset-0 flex items-center justify-center text-xs text-muted-foreground">
                    Starting camera…
                  </div>
                )}
                {ready && (
                  <div className="absolute bottom-2 left-2 rounded bg-background/70 px-2 py-1 text-[10px] text-muted-foreground backdrop-blur">
                    {canStream ? ingest : "Preview only — local backend ingest not authorized"}
                    {canStream && <label className="ml-2 inline-flex items-center gap-1"><button type="button" className="rounded border px-2 py-1" aria-pressed={attentionEnabled} onClick={()=>setAttentionEnabled(v=>!v)}>Face follow: {attentionEnabled?"On":"Off"}</button></label>}
                    {canStream && <label className="ml-2 inline-flex items-center gap-1"><button type="button" className="rounded border px-2 py-1" aria-pressed={mimicEnabled} onClick={()=>setMimicEnabled(v=>!v)}>Pose response: {mimicEnabled?"On":"Off"}</button></label>}
                  </div>
                )}
              </>
            )}
          </div>
        ) : (
          <div className="flex h-full w-full flex-col items-center justify-center gap-3 text-muted-foreground">
            <EyeOff className="h-8 w-8 text-cyan-400/50" />
            <div className="text-sm">Local vision hidden</div>
            <Button variant="outline" size="sm" onClick={onToggleVisible}>
              Show Webcam
            </Button>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className={cn("absolute left-2 top-2 z-30", className)}>
      <div
        className={cn(
          "overflow-hidden rounded-lg border border-border bg-background/70 shadow-sm backdrop-blur",
          !visible && "opacity-70",
        )}
      >
        <div className="flex items-center justify-between border-b border-border px-2 py-1">
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <Camera className="h-3.5 w-3.5" />
            Vision
          </div>
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            onClick={onToggleVisible}
            title={visible ? "Hide webcam" : "Show webcam"}
          >
            {visible ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
          </Button>
        </div>

        {visible && (
          <div className="relative">
            {error ? (
              <div className="flex items-center gap-2 p-3 text-xs text-muted-foreground">
                <AlertTriangle className="h-4 w-4" />
                {error}
              </div>
            ) : (
              <>
                <video ref={videoRef} className="block h-[135px] w-[240px] object-cover" playsInline muted />
                <canvas ref={canvasRef} className="hidden" />
                {!ready && (
                  <div className="absolute inset-0 flex items-center justify-center text-xs text-muted-foreground">
                    Starting camera…
                  </div>
                )}
                {ready && (
                  <div className="absolute bottom-1 left-1 rounded bg-background/70 px-1.5 py-0.5 text-[9px] text-muted-foreground backdrop-blur">
                    {canStream ? ingest : "Preview only"}
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
