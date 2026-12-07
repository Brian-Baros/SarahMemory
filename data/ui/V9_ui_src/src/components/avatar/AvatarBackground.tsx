import { useEffect, useRef, type RefObject } from "react";
import { createAvatarWorldScene, createScene, type ThemeSceneId } from "@/lib/themeScenes";
import { useSarahStore } from "@/stores/useSarahStore";

interface AvatarBackgroundProps { className?: string; enabled?: boolean; worldRef?: RefObject<HTMLCanvasElement>; mode?: ThemeSceneId|"none"|"custom"; customImage?: File|null; onImageError?: (message:string)=>void; }

/** Same Light ecosystem renderer, read-only. No extra civilization ticks or learning writes. */
export function AvatarBackground({ className, enabled = true, worldRef, mode="light", customImage, onImageError }: AvatarBackgroundProps) {
  const ownRef=useRef<HTMLCanvasElement>(null);const canvasRef=worldRef??ownRef;
  const remember=useSarahStore(s=>s.settings.themeSceneRememberLearning===true);
  const seed=useSarahStore(s=>s.settings.themeSceneSeed??314159);
  const animated=useSarahStore(s=>s.settings.themeSceneAnimated!==false && s.settings.themeSceneReduceMotion!==true);
  useEffect(()=>{
    const canvas=canvasRef.current;if(!canvas||!enabled)return;
    const ctx=canvas.getContext('2d',{alpha:false});if(!ctx)return;
    const motion=window.matchMedia('(prefers-reduced-motion: reduce)');
    let storage:Storage|undefined;try{if(remember)storage=window.localStorage;}catch{/* unavailable */}
    let raf=0,last=0,clock=0,disposed=false,renderer:ReturnType<typeof createAvatarWorldScene>|undefined;
    let image:HTMLImageElement|undefined,url:string|undefined;
    const drawCustom=()=>{ctx.fillStyle="#020617";ctx.fillRect(0,0,canvas.width,canvas.height);if(image?.naturalWidth){const scale=Math.max(canvas.width/image.naturalWidth,canvas.height/image.naturalHeight),w=image.naturalWidth*scale,h=image.naturalHeight*scale;ctx.drawImage(image,(canvas.width-w)/2,(canvas.height-h)/2,w,h);}};
    if(mode==="custom"&&customImage){url=URL.createObjectURL(customImage);image=new Image();image.onload=()=>{if(disposed)return;if(image!.naturalWidth*image!.naturalHeight>16000000){image=undefined;onImageError?.("Image exceeds 16 megapixels.");}drawCustom();};image.onerror=()=>{if(!disposed)onImageError?.("Image could not be decoded.");};image.src=url;}
    const stop=()=>{if(raf)cancelAnimationFrame(raf);raf=0;last=0;};
    const frame=(now:number)=>{raf=0;if(disposed||document.hidden||motion.matches||!animated)return;if(!last)last=now;if(now-last>=1000/12){const dt=Math.min(.1,(now-last)/1000);last=now;clock+=dt;renderer?.(clock,dt);}raf=requestAnimationFrame(frame);};
    const sync=()=>{stop();if(!disposed&&!document.hidden&&animated&&!motion.matches&&mode!=="none"&&mode!=="custom")raf=requestAnimationFrame(frame);};
    const resize=()=>{const rect=canvas.getBoundingClientRect();if(!rect.width||!rect.height)return;const scale=Math.min(1,960/rect.width,540/rect.height),w=Math.max(1,Math.round(rect.width*scale)),h=Math.max(1,Math.round(rect.height*scale));if(renderer&&canvas.width===w&&canvas.height===h)return;canvas.width=w;canvas.height=h;renderer=mode==="light"?createAvatarWorldScene(ctx,w,h,seed,storage):mode==="custom"||mode==="none"?drawCustom:createScene(ctx,mode,w,h,seed,"low",undefined,undefined,true);renderer(clock,0);sync();};
    const observer=typeof ResizeObserver!=='undefined'?new ResizeObserver(resize):undefined;observer?.observe(canvas);window.addEventListener('resize',resize);document.addEventListener('visibilitychange',sync);motion.addEventListener('change',sync);resize();
    return()=>{disposed=true;stop();if(image){image.onload=null;image.onerror=null;}if(url)URL.revokeObjectURL(url);observer?.disconnect();window.removeEventListener('resize',resize);document.removeEventListener('visibilitychange',sync);motion.removeEventListener('change',sync);};
  },[enabled,remember,seed,animated,canvasRef,mode,customImage,onImageError]);
  return enabled?<canvas ref={canvasRef} aria-label={`Avatar backdrop: ${mode}`} className={`pointer-events-none absolute inset-0 w-full h-full ${className||''}`} style={{background:'#020617'}}/>:null;
}
