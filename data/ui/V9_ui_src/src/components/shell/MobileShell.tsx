import { useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Bot,
  Camera,
  Clock,
  Files,
  Grid3X3,
  Globe,
  LayoutGrid,
  MessageCircle,
  Mic,
  MonitorCog,
  Network,
  Palette,
  Play,
  Search,
  Settings,
  Terminal,
  User,
  Volume2,
  Wifi,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { AudioMixerPanel } from "@/components/panels/audio-mixer/AudioMixerPanel";
import { useSwipeGesture } from "@/hooks/useSwipeGesture";
import { useNavigationStore, type MobileScreen } from "@/stores/useNavigationStore";
import { useSarahStore } from "@/stores/useSarahStore";
import { usePreviewStore } from "@/stores/usePreviewStore";
import { cn } from "@/lib/utils";
import { getFeatureComponent, SHELL_FEATURES, type ShellFeatureDefinition } from "@/features/featureRegistry";
import { featurePresentation } from "@/lib/featurePresentation";

interface MobileShellProps {
  className?: string;
}

/**
 * Mobile shell container with SarahMemory swipe-field navigation.
 */
export function MobileShell({ className }: MobileShellProps) {
  const navigate = useNavigate();
  const { currentScreen, setCurrentScreen, swipeLeft, swipeRight } = useNavigationStore();
  const { mediaState, toggleMicrophone, settings, updateSettings } = useSarahStore();
  const [appLauncherOpen, setAppLauncherOpen] = useState(false);
  const [audioMixerOpen, setAudioMixerOpen] = useState(false);
  const routeModes = ["auto", "local", "web", "api"];
  const routeMode = settings.localOnlyMode ? "local" : String(settings.mode || "auto").toLowerCase();
  const routeLabel = routeMode === "api" ? "API" : routeMode.charAt(0).toUpperCase() + routeMode.slice(1);
  const cycleRouteMode = () => {
    const current = routeModes.includes(routeMode) ? routeMode : "auto";
    const next = routeModes[(routeModes.indexOf(current) + 1) % routeModes.length];
    updateSettings({ mode: next, localOnlyMode: next === "local" } as any);
  };

  const swipeHandlers = useSwipeGesture({
    onSwipeLeft: swipeRight,
    onSwipeRight: swipeLeft,
    threshold: 75,
  });

  // Both the quick rail and Nexus use the same navigation owner. Close
  // transient tool panels when opening an application to free screen space.
  const selectScreen = (screen: MobileScreen) => {
    setCurrentScreen(screen);
    setAppLauncherOpen(false);
    setAudioMixerOpen(false);
  };

  const featureToMobileScreen = (feature: ShellFeatureDefinition): MobileScreen => {
    return (feature.id === "studio" ? "studios" : feature.id) as MobileScreen;
  };

  const featureIcon = (feature: ShellFeatureDefinition) => {
    const iconMap: Record<string, any> = {
      chat: MessageCircle,
      history: Clock,
      files: Files,
      research: Search,
      studio: Palette,
      avatar: User,
      sarahnet: Network,
      media: Play,
      dlengine: Bot,
      "device-manager": MonitorCog,
      nailde: MonitorCog,
      terminal: Terminal,
      addons: LayoutGrid,
      settings: Settings,
    };
    return iconMap[feature.id] || Grid3X3;
  };

  return (
    <div className={cn("h-full flex-1 flex flex-col min-h-0 min-w-0 overflow-hidden", className)} {...swipeHandlers}>
      <div className="sarah-mobile-tools shrink-0 min-w-0 border-b border-border bg-card/75 px-2 py-2 backdrop-blur-xl">
          <nav aria-label="Mobile application shortcuts" data-sarah-no-swipe="true" className="flex gap-2 overflow-x-auto overscroll-x-contain pb-0.5">
            {[
              { label: "Chat", icon: MessageCircle, action: () => selectScreen("chat") },
              { label: "Nexus", icon: Grid3X3, action: () => { setAudioMixerOpen(false); setAppLauncherOpen((open) => !open); }, active: appLauncherOpen, title: "Apps" },
              { label: "Vision", icon: Camera, action: () => navigate("/vision") },
              { label: "Voice", icon: Mic, action: toggleMicrophone, active: mediaState.microphoneEnabled },
              { label: "Audio", icon: Volume2, action: () => { setAppLauncherOpen(false); setAudioMixerOpen((open) => !open); }, active: audioMixerOpen },
              { label: routeLabel, icon: Wifi, action: cycleRouteMode, active: routeMode !== "auto", title: "Execution lane" },
              { label: "Devices", icon: MonitorCog, action: () => selectScreen("device-manager") },
              { label: "Files", icon: Files, action: () => selectScreen("files") },
              { label: "Avatar", icon: User, action: () => selectScreen("avatar") },
              { label: "World", icon: Globe, action: () => { selectScreen("avatar"); usePreviewStore.getState().requestWorldLaunch(); }, title: "Open SarahMemoryWorld directly" },
              { label: "NAILDE", icon: MonitorCog, action: () => selectScreen("nailde") },
              { label: "Models", icon: Bot, action: () => selectScreen("dlengine") },
              { label: "SarahNet", icon: Network, action: () => selectScreen("sarahnet") },
              { label: "SMUGCC", icon: Globe, action: () => selectScreen("smugcc") },
              { label: "Studios", icon: Palette, action: () => selectScreen("studios") },
              { label: "Media", icon: Play, action: () => selectScreen("media") },
              { label: "Tuning", icon: Settings, action: () => selectScreen("settings") },
              { label: "Trail", icon: Clock, action: () => selectScreen("history") },
              { label: "Evidence", icon: Search, action: () => selectScreen("research") },
              { label: "Ops", icon: Terminal, action: () => selectScreen("terminal") },
            ].map((item) => {
              const Icon = item.icon;
              const isActive =
                ("active" in item && item.active) ||
                currentScreen.toLowerCase() === item.label.toLowerCase() ||
                (item.label === "Models" && currentScreen === "dlengine") ||
                (item.label === "Devices" && currentScreen === "device-manager") ||
                (item.label === "Tuning" && currentScreen === "settings") ||
                (item.label === "Trail" && currentScreen === "history") ||
                (item.label === "Evidence" && currentScreen === "research") ||
                (item.label === "Ops" && currentScreen === "terminal");
              return (
                <Button
                  key={item.label}
                  type="button"
                  variant={isActive ? "default" : "outline"}
                  size="sm"
                  onClick={item.action}
                  className="h-12 shrink-0 min-w-[74px] flex-col gap-1 rounded-xl px-2 text-[11px]"
                  aria-expanded={item.label === "Audio" ? audioMixerOpen : item.label === "Nexus" ? appLauncherOpen : undefined}
                  title={item.label === "Vision" ? "Open Camera Vision object-recognition HUD" : item.title || item.label}
                >
                  <Icon className="h-4 w-4" />
                  <span>{item.label}</span>
                </Button>
              );
            })}
          </nav>
          {audioMixerOpen && (
            <div className="sarah-mobile-tools-panel mt-2 rounded-xl border border-border/70 bg-background/80 p-3 shadow-xl shadow-black/20">
              <AudioMixerPanel />
            </div>
          )}
          {appLauncherOpen && (
            <div className="sarah-mobile-tools-panel mt-2 grid grid-cols-3 gap-2 min-[360px]:grid-cols-4 rounded-xl border border-border/70 bg-background/70 p-2 shadow-xl shadow-black/20 sm:grid-cols-6">
              {SHELL_FEATURES.map((feature) => {
                const Icon = featureIcon(feature);
                const screen = featureToMobileScreen(feature);
                const isActive = currentScreen === screen;
                return (
                  <button
                    key={feature.id}
                    type="button"
                    onClick={() => selectScreen(screen)}
                    className={cn(
                    "sarah-focus-ring flex min-h-16 flex-col items-center justify-center gap-1 rounded-xl border px-2 py-2 text-center text-[11px] transition",
                      isActive
                        ? "border-primary/60 bg-primary/15 text-primary"
                        : "border-border/55 bg-card/45 text-foreground/80 hover:border-primary/40 hover:bg-card/80",
                    )}
                    title={feature.purpose}
                    aria-label={`Open ${featurePresentation(feature.id, feature.title, settings.uiMode)}`}
                  >
                    <Icon className="h-4 w-4" />
                    <span className="line-clamp-2 leading-tight">{featurePresentation(feature.id, feature.title, settings.uiMode)}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      <div className="sarah-mobile-screen-content flex-1 min-h-0 animate-fade-in overflow-hidden">
        {getFeatureComponent(currentScreen)}
      </div>
    </div>
  );
}
