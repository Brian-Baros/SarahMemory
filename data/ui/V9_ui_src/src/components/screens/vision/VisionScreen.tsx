import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, AlertTriangle, Camera, Crosshair, Maximize2, Pause, Play, Radar, Shield, Video } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { api, type VisionHudPacket, type VisionHudTarget } from "@/lib/api";

const FRAME_SUBMIT_INTERVAL_MS = 500;
const ANALYZE_INTERVAL_MS = 1500;
const HUD_PACKET_POLL_MS = 750;

// Display-only correction. Raw frames submitted to appvision/SOBJE/FacialRecognition
// stay canonical. Only the human-facing camera layer is horizontally corrected,
// and HUD text is drawn separately so the writing stays readable.
const DISPLAY_MIRROR_X = true;

type HudMode = "idle" | "starting" | "running" | "paused" | "error";

function pct(value: unknown, fallback = 0): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(0, Math.min(100, n * 100));
}

function confidenceText(value: unknown): string {
  const n = Number(value);
  if (!Number.isFinite(n)) return "--";
  return `${Math.round(Math.max(0, Math.min(1, n)) * 100)}%`;
}

function compact(value: unknown, fallback = "--"): string {
  if (value === null || value === undefined || value === "") return fallback;
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(2);
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return fallback;
  }
}

function normalizeTarget(target: VisionHudTarget, mirrorX = false) {
  const box = Array.isArray(target.bbox) ? target.bbox : [0.42, 0.35, 0.58, 0.55];
  const [rawX1, rawY1, rawX2, rawY2] = box.map((v) => Math.max(0, Math.min(1, Number(v) || 0)));
  const x1 = Math.min(rawX1, rawX2);
  const x2 = Math.max(rawX1, rawX2);
  const y1 = Math.min(rawY1, rawY2);
  const y2 = Math.max(rawY1, rawY2);
  return {
    x: mirrorX ? 1 - x2 : x1,
    y: y1,
    w: Math.abs(x2 - x1),
    h: Math.abs(y2 - y1),
  };
}

function mirrorVectorDx(value: unknown, mirrorX = false): unknown {
  if (!mirrorX) return value;
  const n = Number(value);
  if (!Number.isFinite(n)) return value;
  return -n;
}

function TargetBracket({ target, index, mirrorX = false }: { target: VisionHudTarget; index: number; mirrorX?: boolean }) {
  const b = normalizeTarget(target, mirrorX);
  const x = pct(b.x);
  const y = pct(b.y);
  const w = Math.max(4, pct(b.w));
  const h = Math.max(4, pct(b.h));
  const label = String(target.label || target.class || target.id || `TARGET_${index}`);
  const conf = confidenceText(target.confidence);
  const dx = compact(mirrorVectorDx(target.vectors?.dx, mirrorX));
  const dy = compact(target.vectors?.dy);
  const dz = compact(target.vectors?.dz_est);

  return (
    <div
      className="absolute pointer-events-none"
      style={{ left: `${x}%`, top: `${y}%`, width: `${w}%`, height: `${h}%` }}
    >
      <div className="absolute left-0 top-0 h-5 w-5 border-l-2 border-t-2 border-red-500/90" />
      <div className="absolute right-0 top-0 h-5 w-5 border-r-2 border-t-2 border-red-500/90" />
      <div className="absolute bottom-0 left-0 h-5 w-5 border-b-2 border-l-2 border-red-500/90" />
      <div className="absolute bottom-0 right-0 h-5 w-5 border-b-2 border-r-2 border-red-500/90" />
      <div className="absolute -right-2 top-0 translate-x-full min-w-40 rounded border border-red-500/60 bg-black/70 px-2 py-1 font-mono text-[10px] uppercase tracking-wide text-red-200 shadow-lg">
        <div className="text-red-400">{label}</div>
        <div>CONF {conf}</div>
        <div>DX {dx} DY {dy}</div>
        <div>DZ {dz}</div>
      </div>
    </div>
  );
}

function DataTape({ title, rows }: { title: string; rows: Array<[string, unknown]> }) {
  return (
    <div className="rounded border border-red-500/30 bg-black/55 p-3 font-mono text-[11px] text-red-200 backdrop-blur-sm">
      <div className="mb-2 flex items-center gap-2 text-red-500">
        <Activity className="h-3.5 w-3.5" />
        <span className="uppercase tracking-[0.22em]">{title}</span>
      </div>
      <div className="space-y-1">
        {rows.map(([k, v]) => (
          <div key={k} className="flex justify-between gap-4 border-b border-red-500/10 pb-1">
            <span className="text-red-400/80">{k}</span>
            <span className="min-w-0 text-right text-red-100 [overflow-wrap:anywhere]">{compact(v)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function VisionScreen() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cameraRequestRef = useRef(0);
  const busyRef = useRef(false);
  const submitBusyRef = useRef(false);
  const [mode, setMode] = useState<HudMode>("idle");
  const [error, setError] = useState("");
  const [hudPacket, setHudPacket] = useState<VisionHudPacket | null>(null);
  const [frameStatus, setFrameStatus] = useState<any>(null);
  const [lastLatencyMs, setLastLatencyMs] = useState<number | null>(null);
  const [analyzeEnabled, setAnalyzeEnabled] = useState(true);

  const targets = useMemo(() => hudPacket?.active_targets || [], [hudPacket]);
  const compute = hudPacket?.compute_integrity || {};
  const kinetic = hudPacket?.kinetic_integrity || {};
  const smget = hudPacket?.smget_state || {};
  const vision = hudPacket?.vision || {};

  const releaseCamera = useCallback(() => {
    cameraRequestRef.current += 1;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  const stopCamera = useCallback(() => {
    releaseCamera();
    setError("");
    setMode("idle");
  }, [releaseCamera]);

  const startCamera = useCallback(async () => {
    releaseCamera();
    const request = cameraRequestRef.current;
    setError("");
    setMode("starting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      if (request !== cameraRequestRef.current || !videoRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      if (request === cameraRequestRef.current) setMode("running");
    } catch (err: any) {
      if (request !== cameraRequestRef.current) return;
      releaseCamera();
      setMode("error");
      setError(String(err?.message || err || "Camera start failed"));
    }
  }, [releaseCamera]);

  const captureDataUrl = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return null;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 360;
    if (!width || !height) return null;
    const maxWidth = 640;
    const scale = Math.min(1, maxWidth / width);
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.62);
  }, []);

  const submitFrame = useCallback(async () => {
    if (submitBusyRef.current || mode !== "running") return;
    const dataUrl = captureDataUrl();
    if (!dataUrl) return;
    submitBusyRef.current = true;
    try {
      const result = await api.vision.submitFrame(dataUrl, {
        source: "vision_screen_live_submit",
        analyze: false,
        question: "VR HUD live frame submit",
      });
      if (result?.hud_packet) setHudPacket(result.hud_packet);
      if (result?.frame_status) setFrameStatus(result.frame_status);
      if (!result?.ok && result?.error) setError(result.error);
    } catch (err: any) {
      setError(String(err?.message || err || "Vision frame submit failed"));
    } finally {
      submitBusyRef.current = false;
    }
  }, [captureDataUrl, mode]);

  const analyzeFrame = useCallback(async () => {
    if (busyRef.current || mode !== "running" || !analyzeEnabled) return;
    const dataUrl = captureDataUrl();
    if (!dataUrl) return;
    busyRef.current = true;
    const started = performance.now();
    try {
      const result = await api.vision.analyzeFrame(dataUrl, "VR HUD observation pass", false);
      setLastLatencyMs(Math.round(performance.now() - started));
      if (result?.hud_packet) setHudPacket(result.hud_packet);
      if (!result?.ok && result?.error) setError(result.error);
      const status = await api.vision.frameStatus().catch(() => null);
      if (status) setFrameStatus(status);
    } catch (err: any) {
      setError(String(err?.message || err || "Vision analysis failed"));
    } finally {
      busyRef.current = false;
    }
  }, [analyzeEnabled, captureDataUrl, mode]);

  useEffect(() => releaseCamera, [releaseCamera]);

  useEffect(() => {
    if (window.location.pathname === "/vr-hud") {
      void startCamera();
    }
  }, [startCamera]);

  useEffect(() => {
    const timer = window.setInterval(() => void submitFrame(), FRAME_SUBMIT_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [submitFrame]);

  useEffect(() => {
    const timer = window.setInterval(() => void analyzeFrame(), ANALYZE_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [analyzeFrame]);

  useEffect(() => {
    const timer = window.setInterval(async () => {
      try {
        const [packet, status] = await Promise.all([
          api.vision.hudPacket().catch(() => null),
          api.vision.frameStatus().catch(() => null),
        ]);
        if (packet?.hud_packet) setHudPacket(packet.hud_packet);
        if (status) setFrameStatus(status);
      } catch {
        // HUD polling is advisory only.
      }
    }, HUD_PACKET_POLL_MS);
    return () => window.clearInterval(timer);
  }, []);

  const goFullscreen = async () => {
    try {
      await document.documentElement.requestFullscreen();
    } catch (err: any) {
      setError(String(err?.message || err || "Fullscreen request failed"));
    }
  };

  return (
    <div className="relative h-full min-h-0 w-full overflow-hidden bg-black text-red-100">
      <video
        ref={videoRef}
        className="absolute inset-0 h-full w-full object-cover opacity-85 contrast-125 grayscale"
        style={{ transform: DISPLAY_MIRROR_X ? "scaleX(-1)" : undefined }}
        muted
        playsInline
      />
      <canvas ref={canvasRef} className="hidden" />
      <div className="absolute inset-0 bg-red-950/10 mix-blend-screen" />
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,transparent_0,transparent_48%,rgba(0,0,0,0.65)_100%)]" />
      <div className="absolute inset-0 opacity-[0.08] [background-image:linear-gradient(rgba(255,0,0,.8)_1px,transparent_1px),linear-gradient(90deg,rgba(255,0,0,.8)_1px,transparent_1px)] [background-size:48px_48px]" />

      {/* Center reticle */}
      <div className="absolute left-1/2 top-1/2 h-28 w-28 -translate-x-1/2 -translate-y-1/2 rounded-full border border-red-500/30">
        <Crosshair className="absolute left-1/2 top-1/2 h-10 w-10 -translate-x-1/2 -translate-y-1/2 text-red-500/80" />
      </div>

      {targets.map((target, idx) => (
        <TargetBracket key={target.id || idx} target={target} index={idx} mirrorX={DISPLAY_MIRROR_X} />
      ))}

      <div className="sarah-vision-layout">
        <header className="flex min-w-0 flex-wrap items-center gap-2 rounded border border-red-500/30 bg-black/70 px-2 py-1 font-mono text-[10px] backdrop-blur-sm sm:text-xs">
          <Button asChild variant="outline" size="sm" className="min-h-11 shrink-0 border-red-500/40 bg-black/40 text-red-100 hover:bg-red-950/40">
            <Link to="/">Back to SarahMemory</Link>
          </Button>
          <div className="flex items-center gap-2 uppercase tracking-[0.18em] text-red-500 sm:gap-3 sm:tracking-[0.25em]">
            <Radar className="h-4 w-4" />
            <span className="truncate">SarahMemory Camera Vision HUD</span>
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-red-200 sm:gap-4">
            <span>MODE {hudPacket?.mode || "OBSERVE_ONLY"}</span>
            <span className="[overflow-wrap:anywhere]">FRAME {frameStatus?.frame_id || hudPacket?.frame?.frame_id || "NO_FRAME"}</span>
            <span>LAT {lastLatencyMs ?? "--"}MS</span>
            <span>TGT {targets.length}</span>
          </div>
        </header>

        <main className="sarah-vision-body" aria-label="Camera preview diagnostics" tabIndex={0}>
          <details className="w-full max-w-[40rem] rounded border border-red-500/40 bg-black/75">
            <summary className="min-h-11 cursor-pointer px-3 py-3 font-mono text-xs text-red-200">Camera and system diagnostics</summary>
            <div className="grid gap-2 p-2 md:grid-cols-2">
              <DataTape
                title="Compute Integrity"
                rows={[
                  ["HUD SCHEMA", hudPacket?.schema || "SMHUD_PACKET_V1"],
                  ["THREADS", (compute as any)?.thread_state?.active_threads],
                  ["MEM MB", (compute as any)?.memory_pool_mb],
                  ["LATENCY", lastLatencyMs === null ? "--" : `${lastLatencyMs}ms`],
                  ["ANALYSIS", analyzeEnabled ? "ACTIVE" : "PAUSED"],
                ]}
              />
              <DataTape
                title="Vision Feed"
                rows={[
                  ["CAMERA", mode.toUpperCase()],
                  ["FRAME", frameStatus?.has_frame ? "LOCKED" : "NO FRAME"],
                  ["SOURCE", frameStatus?.source || hudPacket?.frame?.source],
                  ["SIZE", frameStatus?.width && frameStatus?.height ? `${frameStatus.width}x${frameStatus.height}` : "--"],
                  ["CONF", confidenceText((vision as any)?.confidence)],
                ]}
              />
              <DataTape
                title="Kinetic Integrity"
                rows={[
                  ["BODY", (kinetic as any)?.body_state || "OBSERVE_ONLY"],
                  ["MOVE LOCK", (kinetic as any)?.movement_lock === false ? "OPEN" : "LOCKED"],
                  ["DEVICES", Array.isArray((kinetic as any)?.devices) ? (kinetic as any).devices.length : 0],
                  ["MSDC", (kinetic as any)?.msdc?.ok === false ? "DEGRADED" : "READY"],
                  ["FAULT", "NONE"],
                ]}
              />
              <DataTape
                title="SMGET Gate"
                rows={[
                  ["STATE", (smget as any)?.state || "NO_ACTIVE_ACTION_CONTRACT"],
                  ["DECISION", (smget as any)?.decision || "READ_ONLY_WITNESS"],
                  ["ROLLBACK", (smget as any)?.rollback_ready === false ? "NO" : "READY"],
                  ["HOW", (smget as any)?.six_question_loop?.HOW || "STANDBY"],
                  ["AUTHORITY", "USER"],
                ]}
              />
            </div>
          </details>
          {mode === "idle" && (
            <div className="mt-2 max-w-[40rem] rounded border border-red-500/30 bg-black/80 p-3 text-sm">
              <h1 className="font-mono text-red-300">VR Operator HUD</h1>
              <p className="mt-1 text-red-100/80">This browser view mirrors the camera and its observations. Use Settings to select the native VR renderer.</p>
            </div>
          )}
        </main>

        {/* Controls */}
        <footer className="sarah-vision-controls rounded border border-red-500/30 bg-black/80 px-2 py-2 backdrop-blur-sm" aria-label="Camera controls">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4 text-red-500" />
            <Label className="font-mono text-[10px] uppercase tracking-[0.16em] text-red-200 sm:text-xs sm:tracking-[0.22em]">
              OBSERVE_ONLY / MOVEMENT LOCKED / HUD CANNOT AUTHORIZE ACTIONS
            </Label>
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            {mode === "running" || mode === "starting" ? (
              <Button variant="outline" size="sm" onClick={stopCamera} className="border-red-500/40 bg-black/40 text-red-100 hover:bg-red-950/40">
                <Pause className="mr-2 h-4 w-4" /> {mode === "starting" ? "Cancel Camera" : "Stop Camera"}
              </Button>
            ) : (
              <Button variant="outline" size="sm" onClick={startCamera} className="border-red-500/40 bg-black/40 text-red-100 hover:bg-red-950/40">
                <Camera className="mr-2 h-4 w-4" /> Start Camera
              </Button>
            )}
            <Button variant="outline" size="sm" onClick={() => setAnalyzeEnabled((v) => !v)} className="border-red-500/40 bg-black/40 text-red-100 hover:bg-red-950/40">
              {analyzeEnabled ? <Pause className="mr-2 h-4 w-4" /> : <Play className="mr-2 h-4 w-4" />}
              {analyzeEnabled ? "Pause Analysis" : "Resume Analysis"}
            </Button>
            <Button variant="outline" size="sm" disabled={mode !== "running" || !analyzeEnabled} onClick={() => void analyzeFrame()} className="border-red-500/40 bg-black/40 text-red-100 hover:bg-red-950/40">
              <Video className="mr-2 h-4 w-4" /> Analyze Now
            </Button>
            <Button variant="outline" size="sm" onClick={() => void goFullscreen()} className="border-red-500/40 bg-black/40 text-red-100 hover:bg-red-950/40">
              <Maximize2 className="mr-2 h-4 w-4" /> Fullscreen
            </Button>
          </div>
          {error && (
            <div role="alert" className="mt-2 flex items-start gap-2 rounded border border-yellow-500/50 bg-black/80 p-2 text-sm text-yellow-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="min-w-0 [overflow-wrap:anywhere]">{error}</span>
            </div>
          )}
        </footer>
      </div>
    </div>
  );
}

export default VisionScreen;
