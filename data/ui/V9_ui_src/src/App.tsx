import React, { useEffect } from "react";
import type { ErrorInfo } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";

import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";

import Index from "@/pages/Index";
import { LightWorldRuntime } from "@/components/shell/ThemeScene";
import { resolveThemeScene } from "@/lib/themeScenes";
import NotFound from "@/pages/NotFound";
import { VisionScreen } from "@/components/screens/vision/VisionScreen";
import NAILDEScreen from "@/components/screens/nailde/NAILDEScreen";

import { api } from "@/lib/api";
import { apiFetch } from "@/lib/config";
import { installSarahUiBus, useSarahStore } from "@/stores/useSarahStore";

const queryClient = new QueryClient();
let queueRequestInFlight = false;

class AppErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error?: unknown }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, error: undefined };
  }

  static getDerivedStateFromError(error: unknown) {
    return { hasError: true, error };
  }

  componentDidCatch(error: unknown, info: ErrorInfo) {
    // eslint-disable-next-line no-console
    console.error("[AppErrorBoundary] Crash:", error, info);
  }

  render() {
    if (this.state.hasError) {
      let message = "Unknown error";

      if (this.state.error instanceof Error) message = this.state.error.message;
      else if (typeof this.state.error === "string") message = this.state.error;
      else if (this.state.error) {
        try {
          message = JSON.stringify(this.state.error, null, 2);
        } catch {
          message = String(this.state.error);
        }
      }

      return (
        <div style={{ padding: 16, fontFamily: "ui-sans-serif, system-ui" }}>
          <h1 style={{ fontSize: 18, fontWeight: 700 }}>SarahMemory UI crashed</h1>
          <p style={{ marginTop: 8, opacity: 0.9 }}>Check the console for details. Here’s the error:</p>
          <pre
            style={{
              marginTop: 12,
              padding: 12,
              background: "rgba(0,0,0,0.08)",
              borderRadius: 8,
              overflow: "auto",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
            }}
          >
            {message}
          </pre>
        </div>
      );
    }

    return this.props.children;
  }
}

export default function App() {
  const setBootstrapData = useSarahStore((s) => s.setBootstrapData);
  const setBackendReady = useSarahStore((s) => s.setBackendReady);
  const enqueueUiActions = useSarahStore((s) => s.enqueueUiActions);

  const backendReady = useSarahStore(s => s.backendReady);
  const automationEnabled = useSarahStore(s => s.uiAutomationEnabled);
  // The civilization clock lives at application scope, not on the desktop route.
  const worldSettings=useSarahStore(s=>s.settings);
  const [sleeping,setSleeping]=React.useState(false);
  useEffect(()=>{
    const sleep=()=>setSleeping(true),wake=(event:Event)=>{if(event.isTrusted)setSleeping(false);};
    window.addEventListener('sarah:system-sleep',sleep);
    window.addEventListener('pointerdown',wake);window.addEventListener('pointermove',wake);window.addEventListener('keydown',wake);
    return()=>{window.removeEventListener('sarah:system-sleep',sleep);window.removeEventListener('pointerdown',wake);window.removeEventListener('pointermove',wake);window.removeEventListener('keydown',wake);};
  },[]);


  useEffect(() => { installSarahUiBus(); }, []);

  // The handshake is read-only. Retry only while disconnected, never replay a
  // mutation. Scheduling initial work also survives StrictMode's cleanup cycle.
  useEffect(() => {
    let stopped = false, busy = false, delay = 1500;
    let timer: number | undefined;
    const schedule = (ms: number) => {
      window.clearTimeout(timer);
      if (!stopped) timer = window.setTimeout(() => void connect(), ms);
    };
    async function connect() {
      if (stopped || busy) return;
      if (document.hidden || navigator.onLine === false) { schedule(5000); return; }
      busy = true;
      try {
        const res = await api.bootstrap.init();
        if (stopped) return;
        if (res?.ok === true && typeof res.version === "string" && res.runtime && res.features) {
          setBootstrapData(res);
          return;
        }
        setBackendReady(false);
      } catch {
        if (!stopped) setBackendReady(false);
      } finally { busy = false; }
      schedule(delay);
      delay = Math.min(delay * 2, 30000);
    }
    const resume = () => {
      if (!document.hidden && navigator.onLine !== false && !useSarahStore.getState().backendReady) schedule(0);
    };
    if (!backendReady) schedule(0);
    window.addEventListener("online", resume);
    document.addEventListener("visibilitychange", resume);
    return () => {
      stopped = true; window.clearTimeout(timer);
      window.removeEventListener("online", resume);
      document.removeEventListener("visibilitychange", resume);
    };
  }, [backendReady, setBootstrapData, setBackendReady]);

  useEffect(() => {
    if (!backendReady || !automationEnabled) return;
    let stopped = false, busy = false, failures = 0;
    let timer: number | undefined;
    const schedule = (ms: number) => {
      window.clearTimeout(timer);
      if (!stopped) timer = window.setTimeout(() => void pollUiActions(), ms);
    };
    async function pollUiActions() {
      if (stopped || busy) return;
      if (queueRequestInFlight) { schedule(1500); return; }
      if (document.hidden || navigator.onLine === false || useSarahStore.getState().actionQueue.length > 250) {
        schedule(3000); return;
      }
      busy = true; queueRequestInFlight = true;
      try {
        // GET drains a bounded server queue; never issue concurrent requests.
        const data = await apiFetch<any>("/api/ui/actions/poll?surface=webui&limit=25", {
          method: "GET", cache: "no-store", timeoutMs: 10000,
        });
        if (data?.ok !== true || !Array.isArray(data.actions)) throw Error("Invalid UI queue response");
        // Even if the effect was cleaned up, retain a delivered batch in the
        // store; its authority and automation preference are checked there.
        const actions = data.actions;
        if (actions.length) enqueueUiActions(actions, "backend_queue");
        failures = 0;
      } catch {
        failures += 1;
        if (failures >= 3 && !stopped) setBackendReady(false);
      } finally {
        busy = false; queueRequestInFlight = false;
        schedule(failures ? Math.min(30000, 1500 * 2 ** Math.min(failures, 5)) : 1500);
      }
    }
    schedule(0);
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [backendReady, automationEnabled, enqueueUiActions, setBackendReady]);

  return (
    <AppErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <Toaster />
          <Sonner />
          <LightWorldRuntime enabled={true} cryptology={resolveThemeScene(worldSettings.selectedTheme)==="hacktheplanet"} running={worldSettings.lightWorldRunning!==false} learning={worldSettings.themeSceneLearning===true} remember={worldSettings.themeSceneRememberLearning!==false} pauseOnBattery={worldSettings.themeScenePauseOnBattery!==false} sleeping={sleeping}/>
          <BrowserRouter>
            <Routes>
              <Route path="/" element={<Index sleeping={sleeping} />} />
              <Route path="/vision" element={<VisionScreen />} />
              <Route path="/nailde" element={<NAILDEScreen />} />
              <Route path="/vr-hud" element={<VisionScreen />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </BrowserRouter>
        </TooltipProvider>
      </QueryClientProvider>
    </AppErrorBoundary>
  );
}
