import { useEffect, useRef, useState } from 'react';
import { THEME_LEARNING_KEY, advanceLightWorld, getRetainedThemeLearning, getCivilizationVisualSnapshot, createAvatarWorldScene, canvasSize, createBackgroundCurriculum, publishThemeLearning, themeLearningSummary, createScene, createSceneSeed, createThemeLearningSession, loadThemeLearning, saveThemeLearning, type ThemeLearningSession, SCENE_FPS, type ThemeSceneId, type SceneIntensity } from '@/lib/themeScenes';

import { REGION_SITES, updateHomeRoutineWitness } from "@/lib/avatarEmbodiment";
import { initializeRegionProjection } from "@/lib/themeScenes";
import matrixAvatarGlyph from '@/assets/sarah-goldstandard-idle.png';
import { createThemeAudio } from '@/lib/themeSceneAudio';

interface Props {
  scene: ThemeSceneId;
  seed: number;
  intensity: SceneIntensity;
  animated: boolean;
  paused?: boolean;
  reduceMotion?: boolean;
  pauseOnBattery?: boolean;
  sound?: boolean;
  volume?: number;
  live?: boolean;
  learning?: boolean;
  learningPaused?: boolean;
  visible?: boolean;
  rememberLearning?: boolean;
  observeLight?: boolean;
  managedLearning?: boolean;
}
// Battery Status API is optional and unavailable on some browsers.
interface BatteryState extends EventTarget { charging: boolean }

/** Decorative canvas only: never owns input events, user data, or execution. */
export function ThemeScene({ scene, seed, intensity, animated, paused = false, reduceMotion = false, pauseOnBattery = true, sound = false, volume = .35, live = false, learning = false, rememberLearning = false, learningPaused = false, visible = true, observeLight=false, managedLearning=false }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const learningSession = useRef<ThemeLearningSession | undefined>(undefined);
  const curriculum = useRef<{bank:ThemeLearningSession;runner:ReturnType<typeof createBackgroundCurriculum>} | undefined>(undefined);
  const lastCheckpoint = useRef(0);
  const lastSavedRevision = useRef(0);
  // Fresh seed per desktop mount/refresh, stable through settings changes and resizing.
  const sessionSeed = useRef<number | null>(null);
  if (sessionSeed.current === null) sessionSeed.current = createSceneSeed();
  useEffect(() => {
    if (managedLearning) { curriculum.current = undefined; learningSession.current = learning ? getRetainedThemeLearning() : undefined; }
    else if (!learning || !live) { curriculum.current = undefined; learningSession.current = undefined; lastCheckpoint.current = 0; lastSavedRevision.current = 0; }
    else if (!learningSession.current) {
      learningSession.current = getRetainedThemeLearning();
      if (!learningSession.current&&rememberLearning) { try { learningSession.current = loadThemeLearning(window.localStorage); } catch { /* storage unavailable */ } }
      learningSession.current ??= getRetainedThemeLearning() ?? createThemeLearningSession();
      lastCheckpoint.current = performance.now();
      lastSavedRevision.current = rememberLearning ? -1 : themeLearningSummary(learningSession.current).total;
    }
    const bank=learningSession.current;
    if(bank&&live&&learning&&scene==='hacktheplanet'&&!bank.htp.enabled){bank.htp.enabled=true;bank.htp.revision++;}
    if(!managedLearning&&bank&&curriculum.current?.bank!==bank)curriculum.current={bank,runner:createBackgroundCurriculum(bank,(sessionSeed.current??seed)^0x52423135)};
    const canvas = ref.current;
    if (!canvas) return;
    let context: CanvasRenderingContext2D | null = null;
    try { context = canvas.getContext('2d', { alpha: false }); } catch { /* CSS fallback */ }
    if (!context) { canvas.style.visibility = "hidden"; return; }
    const c = context;
    const sceneSeed = live && scene === 'tron' ? (seed ^ (sessionSeed.current ?? 0)) >>> 0 : seed;
    const soundscape = (live||observeLight) && sound ? createThemeAudio(scene, volume) : undefined;
    const unlock = (event: Event) => soundscape?.unlock(event);
    if (soundscape) { window.addEventListener('pointerdown', unlock); window.addEventListener('keydown', unlock); }
    let disposed = false, lost = false, failed = false;
    let lastPublish=0;
    let frame = 0, previous = 0, clock = 0, slowFrames = 0, fastFrames = 0, fps = SCENE_FPS[intensity];
    let renderer: ReturnType<typeof createScene> | undefined;
    let battery: BatteryState | undefined;
    const motion = typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-reduced-motion: reduce)') : undefined;
    const cancel = () => { soundscape?.setActive(false); if (frame) cancelAnimationFrame(frame); frame = 0; previous = 0; };
    const canAnimate = () => !disposed && !lost && !failed && visible && animated && !paused && !reduceMotion && !motion?.matches && !document.hidden && !(pauseOnBattery && battery && !battery.charging);
    function draw(dt: number) {
      if (!renderer || disposed || lost || failed) return;
      try { renderer(clock, dt); canvas.style.visibility = ''; }
      catch { failed = true; canvas.style.visibility = 'hidden'; cancel(); }
    }
    function flushLearning() {
      const bank = learningSession.current;
      if (managedLearning || !live || !learning || !rememberLearning || !bank) return;
      const revision = bank.portal.revision + bank.htp.revision + themeLearningSummary(bank).total + bank.ocr.trials + bank.vocabulary.reduce((a,b)=>a+b,0) + bank.civilization.tick + bank.tetrisProgress.bestLines + bank.tetrisProgress.bestLevel + bank.tetrisProgress.bestScore + bank.tetrisProgress.byStart.reduce((a,b)=>a+b,0) + bank.pacProgress.bestScore + bank.pacProgress.byLevel.reduce((a,b)=>a+b,0) + bank.cubeProgress.solved + bank.sudokuProgress.solved + bank.civilization.worldMemory.minds.reduce((n,r)=>n+r.counts[1]+r.counts[2],0) + bank.civilization.worldMemory.relations.reduce((n,r)=>n+r.count,0) + bank.civilization.society.revision;
      if (revision === lastSavedRevision.current) {
        try { if (window.localStorage.getItem(THEME_LEARNING_KEY) !== null) return; } catch { return; }
      }
      try { if (saveThemeLearning(bank, window.localStorage)) { lastSavedRevision.current = revision; lastCheckpoint.current = performance.now(); } } catch { /* retain previous checkpoint */ }
    }
    function visibilityChanged() { if (document.hidden) flushLearning(); sync(); }
    function tick(now: number) {
      frame = 0;
      if (!canAnimate()) { soundscape?.setActive(false); return; }
      if (managedLearning && learning && learningSession.current !== getRetainedThemeLearning()) { learningSession.current = getRetainedThemeLearning(); resize(true); return; }
      if (!previous) previous = now;
      const elapsed = now - previous;
      if (elapsed >= 1000 / fps) {
        previous = now;
        const dt = Math.min(elapsed / 1000, .1); // never catch up missed frames in bursts
        clock += dt;
        const start = performance.now(); draw(dt);
        const cost = performance.now() - start;
        const bank = learningSession.current;
        if(!managedLearning && live && now-lastPublish>=1000){publishThemeLearning(bank);lastPublish=now;}
        // Fixed-size overwrite, periodic and lifecycle-triggered. Never delete on pause.
        if (!failed && now - lastCheckpoint.current >= 15000) { lastCheckpoint.current = now; flushLearning(); }
        if (cost > 1000 / fps * .65 || elapsed > 1000 / fps * 2.5) { slowFrames++; fastFrames = 0; }
        else { slowFrames = Math.max(0, slowFrames - 1); if (cost < 1000 / fps * .25) fastFrames++; else fastFrames = 0; }
        if (slowFrames >= 8) { fps = Math.max(6, Math.floor(fps / 2)); slowFrames = fastFrames = 0; }
        else if (fastFrames >= 90) { fps = Math.min(SCENE_FPS[intensity], fps + 3); fastFrames = 0; }
      }
      if (canAnimate()) frame = requestAnimationFrame(tick);
    }
    function sync() {
      cancel();
      if (canAnimate() && renderer) { soundscape?.setActive(true); frame = requestAnimationFrame(tick); }
    }
    function resize(force = false) {
      if (disposed || lost || failed) return;
      const bounds = canvas.getBoundingClientRect();
      if (!bounds.width || !bounds.height) { cancel(); return; }
      const size = canvasSize(bounds.width, bounds.height);
      if (!force && renderer && canvas.width === size.width && canvas.height === size.height) { if (!frame && canAnimate()) sync(); return; }
      cancel(); canvas.width = size.width; canvas.height = size.height;
      clock = 0;
      try { renderer = observeLight?createAvatarWorldScene(c,size.width,size.height,sceneSeed,undefined,soundscape?.emit):createScene(c, scene, size.width, size.height, sceneSeed, intensity, soundscape?.emit, learningSession.current, live && !!learningSession.current && scene === 'light',scene==='matrix'?matrixAvatarGlyph:undefined); draw(0); sync(); }
      catch { failed = true; canvas.style.visibility = 'hidden'; }
    }
    const onResize = () => { if (failed && !lost) { failed = false; resize(true); } else resize(); };
    const onLost = (event: Event) => { event.preventDefault(); lost = true; cancel(); canvas.style.visibility = 'hidden'; };
    const onRestored = () => { lost = false; failed = false; resize(true); };
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(onResize) : undefined;
    observer?.observe(canvas);
    window.addEventListener('resize', onResize);
    document.addEventListener('visibilitychange', visibilityChanged);
    window.addEventListener('pagehide', flushLearning);
    motion?.addEventListener?.('change', sync);
    canvas.addEventListener('contextlost', onLost);
    canvas.addEventListener('contextrestored', onRestored);
    if (pauseOnBattery && (learning || (visible && animated && !paused && !reduceMotion))) {
      const nav = navigator as Navigator & { getBattery?: () => Promise<BatteryState> };
      try { nav.getBattery?.().then(value => {
        if (disposed) return;
        battery = value; battery.addEventListener('chargingchange', sync); sync();
      }).catch(() => { /* Unsupported: other caps remain active. */ }); } catch { /* optional API */ }
    }
    // Independent of wallpaper visibility, motion preferences and maximized windows.
    // Honor explicit learning stop, sleep, background-tab suspension and battery policy.
    const practiceTimer=!managedLearning&&live&&learning&&bank?window.setInterval(()=>{
      if(disposed||learningPaused||document.hidden||(pauseOnBattery&&battery&&!battery.charging))return;
      curriculum.current?.runner.tick();
      const now=performance.now();if(now-lastPublish>=1000){publishThemeLearning(bank);lastPublish=now;}
      if(now-lastCheckpoint.current>=15000){lastCheckpoint.current=now;flushLearning();}
    },100):undefined;
    if(!managedLearning&&live) publishThemeLearning(learningSession.current);
    flushLearning();
    resize(true);
    const mapRefresh=(observeLight||scene==='hacktheplanet')?window.setInterval(()=>{if(!canAnimate()&&visible&&!paused&&!document.hidden&&!disposed&&!(pauseOnBattery&&battery&&!battery.charging))draw(0);},1000):undefined;
    return () => {
      if(practiceTimer!==undefined)window.clearInterval(practiceTimer);
      if(mapRefresh!==undefined)window.clearInterval(mapRefresh);
      flushLearning();
      if(!managedLearning&&live) publishThemeLearning(learningSession.current);
      disposed = true; cancel(); observer?.disconnect(); soundscape?.dispose();
      window.removeEventListener('pointerdown', unlock); window.removeEventListener('keydown', unlock);
      window.removeEventListener('resize', onResize);
      document.removeEventListener('visibilitychange', visibilityChanged);
      window.removeEventListener('pagehide', flushLearning);
      motion?.removeEventListener?.('change', sync);
      canvas.removeEventListener('contextlost', onLost);
      canvas.removeEventListener('contextrestored', onRestored);
      battery?.removeEventListener('chargingchange', sync);
    };
  }, [scene, seed, intensity, animated, paused, reduceMotion, pauseOnBattery, sound, volume, live, learning, rememberLearning, learningPaused, visible, observeLight, managedLearning]);
  return <div className="sarah-theme-scene" data-scene={scene} aria-hidden="true"><canvas ref={ref} /></div>;
}

/** A single shell-owned clock per workstation document. Theme and WebGL views are consumers.
 * Preserve the same civic engine and checkpoint; never run the optional academy as a second civic clock.
 * Browser/OS suspension cannot be defeated: at most two due ticks per wake, no unbounded backlog.
 */
export function LightWorldRuntime({enabled,running,learning,remember,pauseOnBattery,sleeping,cryptology=false}:{enabled:boolean;running:boolean;learning:boolean;remember:boolean;pauseOnBattery:boolean;sleeping:boolean;cryptology?:boolean}){
 const config=useRef({running,learning,remember,pauseOnBattery,sleeping,cryptology});
 config.current={running,learning,remember,pauseOnBattery,sleeping,cryptology};
 const reconcile=useRef<(()=>void)|undefined>(undefined);
 useEffect(()=>{
  if(!enabled)return;
  initializeRegionProjection(REGION_SITES.map(site=>({id:site.id,name:site.name,kind:site.kind,...site.cell})));
  let bank=getRetainedThemeLearning();
  if(!bank&&config.current.remember){try{bank=loadThemeLearning(window.localStorage);}catch{/* storage unavailable */}}
  bank??=createThemeLearningSession();
  let disposed=false,battery:BatteryState|undefined,revision=-1;
  let curriculum:ReturnType<typeof createBackgroundCurriculum>|undefined;
  const interval=1000; // R12: 300 civic ticks per five-minute world day.
  let next=performance.now()+interval,wasPermitted=false;
  const permitted=()=>!disposed&&config.current.running&&!config.current.sleeping&&!(config.current.pauseOnBattery&&battery&&!battery.charging);
  const ensureCurrent=()=>{
    const retained=getRetainedThemeLearning();
    if(bank!==retained){
      bank=retained??createThemeLearningSession();
      curriculum=undefined;
      revision=-1;
      publishThemeLearning(bank);
    }
    if(config.current.cryptology&&config.current.learning&&!bank.htp.enabled){bank.htp.enabled=true;bank.htp.revision++;}
    return bank;
  };
  const flush=()=>{
    // Forget invalidates the old session; never resurrect it during cleanup.
    if(!config.current.remember||!bank||getRetainedThemeLearning()!==bank)return;
    const value=bank.portal.revision+bank.htp.revision+bank.civilization.tick+themeLearningSummary(bank).total+bank.ocr.trials+bank.vocabulary.reduce((a,b)=>a+b,0)+bank.civilization.society.revision+bank.tetrisProgress.bestScore+bank.pacProgress.bestScore+bank.cubeProgress.solved+bank.sudokuProgress.solved;
    if(value===revision)return;
    try{if(saveThemeLearning(bank,window.localStorage))revision=value;}catch{/* retain existing checkpoint */}
  };
  const sync=()=>{
    const active=permitted();
    if(active!==wasPermitted){
      wasPermitted=active;next=performance.now()+interval;
      if(!active){updateHomeRoutineWitness(false);flush();}
    }
    if(!config.current.learning)curriculum=undefined;
  };
  const tick=()=>{
    sync();
    if(!wasPermitted)return;
    const now=performance.now();
    if(now<next)return;
    updateHomeRoutineWitness(true);
    const current=ensureCurrent();
    const due=Math.min(2,1+Math.floor((now-next)/interval));
    // Drop excess elapsed time rather than create a backlog after browser throttling or OS sleep.
    next=now-next>=2*interval?now+interval:next+due*interval;
    for(let i=0;i<due;i++)advanceLightWorld(current,true);
    publishThemeLearning(current);
  };
  const practice=()=>{
    if(!permitted()||!config.current.learning||document.hidden)return;
    const current=ensureCurrent();
    curriculum??=createBackgroundCurriculum(current,current.civilization.seed^0x533237,false);
    curriculum.tick();
  };
  publishThemeLearning(bank);
  sync();
  if(wasPermitted&&bank.civilization.tick===0){advanceLightWorld(ensureCurrent(),true);publishThemeLearning(bank);}
  const clock=window.setInterval(tick,500),practiceTimer=window.setInterval(practice,100),save=window.setInterval(flush,15000);
  if(config.current.pauseOnBattery||typeof (navigator as Navigator&{getBattery?:()=>Promise<BatteryState>}).getBattery==='function'){
    try{(navigator as Navigator&{getBattery?:()=>Promise<BatteryState>}).getBattery?.().then(value=>{if(!disposed){battery=value;battery.addEventListener('chargingchange',sync);sync();}}).catch(()=>{});}catch{/* optional API */}
  }
  reconcile.current=sync;
  window.addEventListener('pagehide',flush);document.addEventListener('visibilitychange',flush);
  return()=>{disposed=true;updateHomeRoutineWitness(false);reconcile.current=undefined;window.clearInterval(clock);window.clearInterval(save);window.clearInterval(practiceTimer);flush();battery?.removeEventListener('chargingchange',sync);window.removeEventListener('pagehide',flush);document.removeEventListener('visibilitychange',flush);};
 },[enabled]);
 useEffect(()=>{reconcile.current?.();},[running,learning,remember,pauseOnBattery,sleeping,cryptology]);
 return null;
}

/** Read-only overview in normal document flow, never a second simulation. */
export function LightWorldOverview({running,sleeping,onToggle}:{running:boolean;sleeping:boolean;onToggle:()=>void}){
 const [snap,setSnap]=useState(getCivilizationVisualSnapshot);
 useEffect(()=>{const refresh=()=>{if(!document.hidden)setSnap(getCivilizationVisualSnapshot());};refresh();const timer=window.setInterval(refresh,1000);return()=>window.clearInterval(timer);},[]);
 return <details className="shrink-0 min-w-0 border-b border-border bg-card text-card-foreground px-3 py-1 text-xs" aria-label="Light World overview"><summary className="cursor-pointer min-h-8 flex items-center gap-2 flex-wrap">World map · {snap.citizens.length} citizens · tick {snap.tick} · {running&&!sleeping?'simulation enabled':'paused'}</summary><div className="flex flex-wrap items-center gap-2 pb-2 max-h-[min(35dvh,220px)] overflow-y-auto overscroll-contain"><svg viewBox="0 0 1000 1000" role="img" aria-label="Approximate civilization coordinates, not live 3D actor positions" className="w-28 h-24 bg-emerald-100 rounded border border-border"><path d="M550 0 Q450 500 600 1000" fill="none" stroke="#4795b4" strokeWidth="70"/>{snap.citizens.map(a=><circle key={a.id} cx={a.x} cy={a.y} r="15" fill={['#835b25','#284c91','#94384c'][a.faction%3]} />)}</svg><div className="min-w-0 flex-1">Trades {snap.trade} · Disputes {snap.disputes}<p>Shared simulated state; no host execution.</p><button type="button" onClick={onToggle} className="rounded border border-border px-2 py-1 min-h-8">{running?'Pause civilization':'Resume civilization'}</button></div></div></details>;
}
