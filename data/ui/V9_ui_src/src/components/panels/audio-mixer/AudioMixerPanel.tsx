import { useSyncExternalStore } from "react";
import { subscribeWorldView, getWorldView } from "@/lib/worldAudio";
import { resolveThemeScene } from "@/lib/themeScenes";
import { getWorldAudioStatus, subscribeWorldAudio, worldAudioCommand, WORLD_MUSIC_LABELS, type WorldMusicStyle, type WorldMusicPace } from "@/lib/worldAudio";
import { Headphones, Mic, SlidersHorizontal, Volume2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { useSarahStore } from "@/stores/useSarahStore";
import { useWindowStore } from "@/stores/useWindowStore";

function clampNumber(value: any, fallback: number, min: number, max: number): number {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, Math.round(parsed)));
}

function AudioSlider(props: {
  label: string;
  value: number;
  min?: number;
  max?: number;
  suffix?: string;
  onChange: (value: number) => void;
}) {
  const min = props.min ?? 0;
  const max = props.max ?? 100;
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-3 text-xs">
        <span className="font-medium text-foreground/85">{props.label}</span>
        <span className="tabular-nums text-muted-foreground">
          {props.value}
          {props.suffix ?? "%"}
        </span>
      </div>
      <Slider
        value={[props.value]}
        min={min}
        max={max}
        step={1}
        onValueChange={(value) => props.onChange(value[0] ?? props.value)}
        aria-label={props.label}
      />
    </div>
  );
}

function announceAudioChange(key: string, value: unknown) {
  try {
    window.dispatchEvent(
      new CustomEvent("sarah:audio", {
        detail: {
          source: "taskbar-audio-mixer",
          settings: { [key]: value },
        },
      }),
    );
  } catch {
    // local UI event only
  }
}

export function WorldMusicControls({surface="auto"}:{surface?:"auto"|"light"|"world"}={}){
 const settings=useSarahStore(s=>s.settings),update=useSarahStore(s=>s.updateSettings);
 const status=useSyncExternalStore(subscribeWorldAudio,getWorldAudioStatus,getWorldAudioStatus);
 const view=useSyncExternalStore(subscribeWorldView,getWorldView,getWorldView);
 const light=surface==="light"||(surface==="auto"&&!view.active&&resolveThemeScene(settings.selectedTheme)==="light");
 const setMusic=(enabled:boolean)=>update(light?{lightThemeMusicEnabled:enabled}:{worldMusicEnabled:enabled});
 return <div className="min-w-0 space-y-2 rounded border border-border p-2" aria-label="Adaptive World soundtrack">
  <div className="flex flex-wrap gap-2 items-center"><button type="button" className="min-h-10 rounded border border-current px-2" onClick={()=>{setMusic(true);worldAudioCommand('resume');}}>Play / resume</button><button type="button" className="min-h-10 rounded border border-current px-2" onClick={()=>setMusic(false)}>Stop music</button><button type="button" className="min-h-10 rounded border border-current px-2" disabled={!status.enabled} onClick={()=>worldAudioCommand('previous')}>Previous</button><button type="button" className="min-h-10 rounded border border-current px-2" disabled={!status.enabled} onClick={()=>worldAudioCommand('next')}>Next</button></div>
  <div className="grid gap-2 sm:grid-cols-2"><label className="flex flex-col gap-1">Music style<select className="min-h-10 w-full rounded border border-border bg-background text-foreground px-2" value={settings.worldMusicStyle??'adaptive'} onChange={e=>update({worldMusicStyle:e.target.value as WorldMusicStyle})}>{Object.entries(WORLD_MUSIC_LABELS).map(([v,label])=><option key={v} value={v}>{label}</option>)}</select></label><label className="flex flex-col gap-1">Pace<select className="min-h-10 w-full rounded border border-border bg-background text-foreground px-2" value={settings.worldMusicPace??'auto'} onChange={e=>update({worldMusicPace:e.target.value as WorldMusicPace})}>{(['auto','slow','medium','fast'] as const).map(v=><option key={v} value={v}>{v}</option>)}</select></label></div>
  {surface!=="light"&&<label className="flex items-center gap-2 min-h-10"><input type="checkbox" className="h-5 w-5" checked={light?settings.worldAmbientEnabled!==false:settings.worldEffectsEnabled!==false} onChange={e=>update(light?{worldAmbientEnabled:e.target.checked}:{worldEffectsEnabled:e.target.checked})}/> {light?"Light sound effects":"World sound effects"}</label>}
  <p role="status" className="text-xs break-words">{status.state} · {status.compositions} score requests this active session</p><p className="text-xs opacity-80">Adaptive mode follows simulated daylight, weather and activity. Manual style and pace changes take effect when the new composition is ready. Retro, action, electronic and hybrid arrangements exercise 8/16/32/64-bit guest arithmetic in the browser; PCM remains 16-bit. Browser playback may require a tap.</p>
 </div>;
}

export function AudioMixerPanel({ showSettingsButton = true }: { showSettingsButton?: boolean }) {
  const { settings, updateSettings, mediaState, toggleMicrophone, toggleVoice } = useSarahStore();
  const { openWindow } = useWindowStore();

  const masterVolume = clampNumber((settings as any).masterVolume, 78, 0, 100);
  const outputVolume = clampNumber((settings as any).outputVolume, 82, 0, 100);
  const inputVolume = clampNumber((settings as any).inputVolume, 70, 0, 100);
  const bassLevel = clampNumber((settings as any).bassLevel, 0, -12, 12);
  const trebleLevel = clampNumber((settings as any).trebleLevel, 0, -12, 12);
  const balance = clampNumber((settings as any).balance, 0, -50, 50);
  const spatialAudio = Boolean((settings as any).spatialAudio);
  const noiseSuppression = Boolean((settings as any).noiseSuppression);

  const setNumber = (key: string, value: number) => {
    updateSettings({ [key]: value } as any);
    announceAudioChange(key, value);
  };

  const setBoolean = (key: string, value: boolean) => {
    updateSettings({ [key]: value } as any);
    announceAudioChange(key, value);
  };

  return (
    <div className="w-[min(92vw,380px)] space-y-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Volume2 className="h-4 w-4 text-primary" />
            Audio Mixer
          </div>
          <div className="mt-0.5 text-xs text-muted-foreground">
            Frontend mixer ready for driver/AppSys binding.
          </div>
        </div>
        {showSettingsButton && (
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-8 text-xs"
            onClick={() => openWindow("settings")}
          >
            Settings
          </Button>
        )}
      </div>

      <div className="grid gap-3 rounded-lg border border-border/70 bg-background/50 p-3">
        <AudioSlider label="Master volume" value={masterVolume} onChange={(value) => setNumber("masterVolume", value)} />
        <AudioSlider label="Output volume" value={outputVolume} onChange={(value) => setNumber("outputVolume", value)} />
        <WorldMusicControls />
        <AudioSlider label="World music" value={clampNumber(settings.worldMusicVolume, 65, 0, 100)} onChange={(value) => setNumber("worldMusicVolume", value)} />
        <AudioSlider label="World sound effects" value={clampNumber(settings.worldEffectsVolume, 45, 0, 100)} onChange={(value) => setNumber("worldEffectsVolume", value)} />
        <AudioSlider label="Desktop theme effects" value={clampNumber(settings.themeSceneVolume, 35, 0, 100)} onChange={(value) => setNumber("themeSceneVolume", value)} />
        <AudioSlider label="Microphone gain" value={inputVolume} onChange={(value) => setNumber("inputVolume", value)} />
      </div>

      <div className="grid gap-3 rounded-lg border border-border/70 bg-background/50 p-3">
        <div className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
          <SlidersHorizontal className="h-4 w-4" />
          Equalizer
        </div>
        <AudioSlider label="Bass" value={bassLevel} min={-12} max={12} suffix=" dB" onChange={(value) => setNumber("bassLevel", value)} />
        <AudioSlider label="Treble" value={trebleLevel} min={-12} max={12} suffix=" dB" onChange={(value) => setNumber("trebleLevel", value)} />
        <AudioSlider label="Balance" value={balance} min={-50} max={50} suffix="" onChange={(value) => setNumber("balance", value)} />
      </div>

      <div className="grid gap-2 rounded-lg border border-border/70 bg-background/50 p-3">
        <label className="flex items-center justify-between gap-3">
          <span className="flex items-center gap-2 text-sm">
            <Volume2 className="h-4 w-4 text-muted-foreground" />
            Voice output
          </span>
          <Switch checked={mediaState.voiceEnabled} onCheckedChange={toggleVoice} />
        </label>
        <label className="flex items-center justify-between gap-3">
          <span className="flex items-center gap-2 text-sm">
            <Mic className="h-4 w-4 text-muted-foreground" />
            Microphone input
          </span>
          <Switch checked={mediaState.microphoneEnabled} onCheckedChange={toggleMicrophone} />
        </label>
        <label className="flex items-center justify-between gap-3">
          <span className="flex items-center gap-2 text-sm">
            <Headphones className="h-4 w-4 text-muted-foreground" />
            Spatial audio
          </span>
          <Switch checked={spatialAudio} onCheckedChange={(checked) => setBoolean("spatialAudio", checked)} />
        </label>
        <label className="flex items-center justify-between gap-3">
          <span className="flex items-center gap-2 text-sm">
            <Mic className="h-4 w-4 text-muted-foreground" />
            Noise suppression
          </span>
          <Switch checked={noiseSuppression} onCheckedChange={(checked) => setBoolean("noiseSuppression", checked)} />
        </label>
      </div>

      <div className="rounded-lg border border-border/60 bg-muted/20 p-2 text-[11px] text-muted-foreground">
        Driver binding event: <span className="font-mono">sarah:audio</span>. Backend driver/AppSys
        routing can subscribe without changing this panel contract.
      </div>
    </div>
  );
}
