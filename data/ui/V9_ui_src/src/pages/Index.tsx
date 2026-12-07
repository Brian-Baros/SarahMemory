import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Header } from "@/components/layout/Header";
import { MobileDrawers } from "@/components/layout/MobileDrawers";
import { SettingsModal } from "@/components/panels/settings-modal/SettingsModal";
import { useSarahStore } from "@/stores/useSarahStore";
import { api } from "@/lib/api";
import { applyThemeStyles } from "@/lib/themeStyles";
import { useViewportProfile } from "@/hooks/use-mobile";

// Phase 1 Mobile Shell
import { MobileShell } from "@/components/shell/MobileShell";

// Desktop Shell
import { DesktopShell } from "@/components/shell/DesktopShell";
import { ThemeActivityBridge } from "@/components/shell/ThemeLiveCockpit";
import { ThemeScene, LightWorldRuntime, LightWorldOverview } from "@/components/shell/ThemeScene";
import { getCivilizationVisualSnapshot, resolveThemeScene, sceneSeed, sceneIntensity } from "@/lib/themeScenes";
import { sampleWorldEnvironment } from "@/lib/avatarEmbodiment";
import { getApiBase, apiFetch } from "@/lib/config";
import { WorldAudio, worldAudioLevel, localScoreOrigin, readWorldScoreBlob, renderBrowserWorldScore, worldMusicKey, setWorldAudioOwner, publishWorldAudioStatus, subscribeWorldView, getWorldView, type WorldMusicProfile } from "@/lib/worldAudio";

/** One bounded music owner across avatar, World, and orientation changes. */
function WorldAudioRuntime({light,sleeping,backendReady}:{light:boolean;sleeping:boolean;backendReady:boolean}){
  const settings=useSarahStore(s=>s.settings);
  const view=useSyncExternalStore(subscribeWorldView,getWorldView,getWorldView);
  const active=light||view.active;
  const local=localScoreOrigin(getApiBase(),window.location.origin);
  const ready=active;
  const synchronize=useRef<(()=>void)|undefined>(undefined);const coreRequests=useRef(0);
  const inputs=useRef({settings,view,light,sleeping,backendReady});inputs.current={settings,view,light,sleeping,backendReady};
  useEffect(()=>{
    if(!ready)return;
    const controller=new WorldAudio(async(signal,key)=>{
      if(signal.aborted)throw Error("Music cancelled");
      const profile=JSON.parse(key) as WorldMusicProfile,seed=crypto.getRandomValues(new Uint32Array(1))[0];
      // Non-loopback devices cannot access the protected CORE render route. After eight local jobs,
      // generate in RAM on this device to avoid unbounded persistent render artifacts.
      if(!local||!inputs.current.backendReady||coreRequests.current>=8)return {blob:renderBrowserWorldScore(profile,seed),source:"original browser-local score (no CORE affect packet)"};
      coreRequests.current++;
      const jobId=`world_music_${crypto.randomUUID()}`;
      const result=await apiFetch<{ok:boolean;result?:{status:string;job_id:string;artifacts?:{role:string;filename:string;size_bytes:number;mime:string;sha256:string}[]}}>('/api/media/job/render',{method:'POST',signal,redirect:'error',timeoutMs:180000,body:JSON.stringify({job_id:jobId,kind:'music',music:{world_score:{seed,...profile}},output:{format:'wav',filename:'world.wav'}})});
      const item=result.result?.artifacts?.find(a=>a.role==='audio'&&a.filename==='world.wav');
      if(!result.ok||result.result?.status!=='complete'||result.result.job_id!==jobId||!item||item.size_bytes>4*1024*1024||item.size_bytes<=44||!Number.isSafeInteger(item.size_bytes)||!(/^[a-f0-9]{64}$/i.test(item.sha256)))throw Error('Creative Studios did not return a valid World score');
      const download=new AbortController(),abort=()=>download.abort(),timer=window.setTimeout(abort,30000);
      if(signal.aborted)abort();else signal.addEventListener('abort',abort,{once:true});
      try{const response=await fetch(`/api/media/job/download?job_id=${encodeURIComponent(jobId)}&filename=world.wav`,{credentials:'same-origin',signal:download.signal,redirect:'error'});const blob=await readWorldScoreBlob(response,download.signal);if(blob.size!==item.size_bytes)throw Error('World score length mismatch');const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await blob.arrayBuffer())),v=>v.toString(16).padStart(2,'0')).join('');if(digest!==item.sha256.toLowerCase())throw Error('World score integrity check failed');return {blob,source:'original CORE Adaptive / RhythmCognition score'};}
      finally{window.clearTimeout(timer);signal.removeEventListener('abort',abort);}
    },publishWorldAudioStatus,()=>new Audio(),{adaptive:true,budget:Infinity,cacheLimit:5});
    setWorldAudioOwner(controller);
    const sync=()=>{
      const {settings,view,light,sleeping}=inputs.current,snap=getCivilizationVisualSnapshot();
      const climate=sampleWorldEnvironment(snap.tick,snap.infrastructure?.regions[0]?.utility.rain??null);
      const musicEnabled=view.active?settings.worldMusicEnabled!==false:light&&settings.lightThemeMusicEnabled!==false;
      const effectsEnabled=view.active&&settings.worldEffectsEnabled!==false&&settings.soundEffects!==false;
      controller.setEffectsEnabled(effectsEnabled);
      if(!musicEnabled&&controller.isEnabled())controller.disable();
      controller.setPaused(document.hidden||sleeping||(light&&settings.lightWorldRunning===false)||(view.active&&view.paused));
      controller.setScoreKey(worldMusicKey({season:climate.season,daylight:Math.round(climate.daylight*100),weather:climate.weather.name,motion:view.moving,style:settings.worldMusicStyle??'adaptive',pace:settings.worldMusicPace??'auto'}));
      controller.setLevels(worldAudioLevel(settings.worldMusicVolume??65,settings.masterVolume??78,settings.outputVolume??82),worldAudioLevel(effectsEnabled?settings.worldEffectsVolume??45:0,settings.masterVolume??78,settings.outputVolume??82));
      if(musicEnabled&&!controller.isEnabled())controller.enable();
    };
    synchronize.current=sync;
    const unlock=(event:Event)=>{if(event.isTrusted)controller.resumeGesture();};
    sync();const timer=window.setInterval(sync,2000);document.addEventListener('visibilitychange',sync);window.addEventListener('pointerdown',unlock);window.addEventListener('keydown',unlock);
    return()=>{window.clearInterval(timer);document.removeEventListener('visibilitychange',sync);window.removeEventListener('pointerdown',unlock);window.removeEventListener('keydown',unlock);controller.dispose();synchronize.current=undefined;setWorldAudioOwner(undefined);publishWorldAudioStatus({enabled:false,state:'World audio inactive',compositions:0});};
  },[ready,local]);
  useEffect(()=>{synchronize.current?.();},[settings.worldMusicStyle,settings.worldMusicPace,settings.worldMusicEnabled,settings.lightThemeMusicEnabled,settings.worldEffectsEnabled,settings.worldMusicVolume,settings.worldEffectsVolume,settings.soundEffects,settings.masterVolume,settings.outputVolume,settings.lightWorldRunning,view.active,view.paused,view.moving,light,sleeping]);
  return null;
}

/**
 * SarahMemory viewport shell switch:
 *  - vertical phone/tablet posture => Mobile shell
 *  - horizontal posture / desktop viewport => Desktop shell
 *
 * The logic is centralized in useViewportProfile so child components do not
 * independently disagree about mobile vs desktop during orientation changes.
 */
const Index = () => {
  const {
    mediaState,
    backendReady,
    setVoices,
    playWelcomeIfNeeded,
  } = useSarahStore();

  const selectedTheme = useSarahStore(s => s.settings.selectedTheme);
  const worldSettings=useSarahStore(s=>s.settings),updateSettings=useSarahStore(s=>s.updateSettings);
  const light=resolveThemeScene(selectedTheme)==='light';
  const htp=resolveThemeScene(selectedTheme)==='hacktheplanet';
  const matrix=resolveThemeScene(selectedTheme)==='matrix';
  const [sleeping,setSleeping]=useState(false);
  useEffect(()=>{const sleep=()=>setSleeping(true),wake=(e:Event)=>{if(e.isTrusted)setSleeping(false);};window.addEventListener('sarah:system-sleep',sleep);window.addEventListener('pointerdown',wake);window.addEventListener('pointermove',wake);window.addEventListener('keydown',wake);return()=>{window.removeEventListener('sarah:system-sleep',sleep);window.removeEventListener('pointerdown',wake);window.removeEventListener('pointermove',wake);window.removeEventListener('keydown',wake);};},[]);
  const themes = useSarahStore(s => s.themes);
  useEffect(() => { applyThemeStyles(selectedTheme, themes); }, [selectedTheme, themes]);

  const viewport = useViewportProfile();
  const isMobileShell = viewport.shellMode === "mobile";

  // Fetch available voices after backend is ready
  useEffect(() => {
    if (!backendReady) return;

    (async () => {
      try {
        const voices = await api.voice.listVoices();
        if (voices?.length) {
          setVoices(voices);
          console.log("[Index] Loaded voices:", voices.length);
        }
      } catch (error) {
        console.warn("[Index] Failed to load voices:", error);
      }
    })();
  }, [backendReady, setVoices]);

  // Welcome speech authority is centralized in useSarahStore.playWelcomeIfNeeded().
  // Index only triggers the governed bootstrap after backend + voice list loading.
  useEffect(() => {
    if (!backendReady || !mediaState.voiceEnabled) return;
    playWelcomeIfNeeded().catch((error) => {
      console.warn("[Index] Governed welcome bootstrap skipped:", error);
    });
  }, [backendReady, mediaState.voiceEnabled, playWelcomeIfNeeded]);

  return (
    <div
      className="sarah-viewport-shell h-full min-h-0 flex flex-col overflow-hidden bg-background"
      data-shell-mode={viewport.shellMode}
      data-orientation={viewport.isPortrait ? "portrait" : "landscape"}
      data-touch={viewport.isTouch ? "true" : "false"}
    >
      <LightWorldRuntime enabled={light||htp||(isMobileShell&&worldSettings.themeSceneLearning===true)} cryptology={htp} running={light?worldSettings.lightWorldRunning!==false:worldSettings.themeSceneLearning===true} learning={worldSettings.themeSceneLearning===true} remember={worldSettings.themeSceneRememberLearning!==false} pauseOnBattery={worldSettings.themeScenePauseOnBattery!==false} sleeping={sleeping}/>
      <WorldAudioRuntime light={light} sleeping={sleeping} backendReady={backendReady}/>
      {light&&<LightWorldOverview running={worldSettings.lightWorldRunning!==false} sleeping={sleeping} onToggle={()=>updateSettings({lightWorldRunning:worldSettings.lightWorldRunning===false})}/>}
      {isMobileShell&&<ThemeActivityBridge enabled={worldSettings.themeSceneLiveActivity===true&&!sleeping}/> }
      {isMobileShell ? (
        <div className="relative flex-1 min-h-0 flex flex-col overflow-hidden">
          {(light||htp||matrix)&&worldSettings.themeWallpaperOverride===true&&<div className="absolute inset-0 pointer-events-none opacity-60"><ThemeScene scene={htp?"hacktheplanet":matrix?"matrix":"light"} observeLight={light} seed={sceneSeed(worldSettings.themeSceneSeed)} intensity={sceneIntensity(worldSettings.themeSceneIntensity)} animated={worldSettings.themeSceneAnimated!==false} paused={sleeping} reduceMotion={worldSettings.themeSceneReduceMotion===true} pauseOnBattery={worldSettings.themeScenePauseOnBattery!==false} sound={worldSettings.worldAmbientEnabled!==false&&worldSettings.soundEffects!==false&&worldSettings.lightWorldRunning!==false} volume={(worldSettings.themeSceneVolume??35)/100*(worldSettings.masterVolume??78)/100*(worldSettings.outputVolume??82)/100}/></div>}
          <div className="relative flex-1 min-h-0 flex flex-col overflow-hidden">
          <Header />
          <div className="flex-1 min-h-0 overflow-hidden">
            <MobileShell />
          </div>
          <MobileDrawers />
          </div>
        </div>
      ) : (
        <DesktopShell />
      )}

      <SettingsModal />
    </div>
  );
};

export default Index;
