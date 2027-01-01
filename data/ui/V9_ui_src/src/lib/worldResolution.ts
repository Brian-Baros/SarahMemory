// Session-local spatial resolution policy; no generated frames or execution authority.
export type WorldResolutionMode = 'native' | 'quality' | 'balanced' | 'performance';
export function worldDpr(mode: WorldResolutionMode, device: number): number {
  const native = Number.isFinite(device) && device > 0 ? Math.min(device, 3) : 1;
  const scale = {native: 1, quality: .85, balanced: .67, performance: .5}[mode];
  return Math.max(.5, native * scale);
}
export class ResolutionGovernor {
  private elapsed = 0;
  private samples = 0;
  private slow = 0;
  private fast = 0;
  private level = 0;
  constructor(private readonly base: number) {}
  sample(seconds: number): number {
    if (!Number.isFinite(seconds) || seconds <= 0 || seconds > .25) {
      this.elapsed = this.samples = this.slow = this.fast = 0;
      return this.value();
    }
    this.elapsed += seconds; this.samples++;
    if (this.elapsed >= 1) {
      const ms = 1000 * this.elapsed / this.samples;
      this.slow = ms > 20 ? this.slow + 1 : 0;
      this.fast = ms < 17 ? this.fast + 1 : 0;
      if (this.slow >= 2) { this.level = Math.min(3, this.level + 1); this.slow = this.fast = 0; }
      if (this.fast >= 5) { this.level = Math.max(0, this.level - 1); this.slow = this.fast = 0; }
      this.elapsed = this.samples = 0;
    }
    return this.value();
  }
  value(): number { return Math.max(.5, this.base * (1 - .1 * this.level)); }
}

/** Read-only CORE observations. Never infer host capability from a user agent. */
export type WorldHardware = {
 inventory_available:boolean;inventory_timestamp:string|null;compute_timestamp:string|null;
 cpu:{name:string|null;threads:number|null;cores:number|null;load_percent:number|null};motherboard:string|null;
 ram:{total_mb:number|null;available_mb:number|null;load_percent:number|null;inventory_gb:number|null};
 gpu:{name:string|null;driver:string|null;vram_total_mb:number|null;vram_free_mb_at_inventory:number|null;load_percent_at_inventory:number|null};
 machine_class:string|null;adaptive_mode:string|null;
 resource_policy:{level:'normal'|'balanced'|'conservative';vm_slice_ms:number;minimum_think_seconds:number;resolution_scale_ceiling:number};
};
const record=(v:unknown):Record<string,unknown>=>v&&typeof v==='object'&&!Array.isArray(v)?v as Record<string,unknown>:{};
const text=(v:unknown)=>typeof v==='string'&&v.length<=160?v:null;
const number=(v:unknown,max=1e9)=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=max?v:null;
export function readWorldHardware(value:unknown):WorldHardware|null {
 const envelope=record(value),v=record(envelope.data),cpu=record(v.cpu),ram=record(v.ram),gpu=record(v.gpu),p=record(v.resource_policy);
 if(envelope.ok!==true||v.schema!=='SMWORLD_HARDWARE_V1'||v.execution_authority!==false||v.physical_action_authority!==false||v.clock_mutation_allowed!==false||typeof v.inventory_available!=='boolean')return null;
 const level=p.level==='normal'||p.level==='balanced'||p.level==='conservative'?p.level:null;
 if(!level)return null;
 const slice=number(p.vm_slice_ms,1.5),think=number(p.minimum_think_seconds,10),scale=number(p.resolution_scale_ceiling,1);
 if(slice===null||slice<.5||think===null||think<.75||scale===null||scale<.5)return null;
 if(level!=='conservative'&&(!v.inventory_available||v.compute_source!=='SarahMemoryAdaptive.compute_passport'))return null;
 return {inventory_available:v.inventory_available,inventory_timestamp:text(v.inventory_timestamp),compute_timestamp:text(v.compute_timestamp),
 cpu:{name:text(cpu.name),threads:number(cpu.threads,4096),cores:number(cpu.cores,4096),load_percent:number(cpu.load_percent,100)},motherboard:text(v.motherboard),
 ram:{total_mb:number(ram.total_mb),available_mb:number(ram.available_mb),load_percent:number(ram.load_percent,100),inventory_gb:number(ram.inventory_gb)},
 gpu:{name:text(gpu.name),driver:text(gpu.driver),vram_total_mb:number(gpu.vram_total_mb),vram_free_mb_at_inventory:number(gpu.vram_free_mb_at_inventory),load_percent_at_inventory:number(gpu.load_percent_at_inventory,100)},
 machine_class:text(v.machine_class),adaptive_mode:text(v.adaptive_mode),resource_policy:{level,vm_slice_ms:slice,minimum_think_seconds:think,resolution_scale_ceiling:scale}};
}
export const worldSafeResourcePolicy:WorldHardware['resource_policy']={level:'conservative',vm_slice_ms:.5,minimum_think_seconds:1.5,resolution_scale_ceiling:.67};
/** Only a loopback same-origin UI may use backend host data to tune this browser. */
export function isLocalWorldHardwareOrigin(base:string,location:string):boolean {
 try{const loc=new URL(location),url=new URL(base,loc);return url.origin===loc.origin&&['127.0.0.1','localhost','[::1]'].includes(url.hostname)&&url.pathname==='/'&&!url.username&&!url.password;}catch{return false;}
}
export type WorldGraphicsInfo={api:string;version:string;renderer:string|null;backend:string;maxTextureSize:number|null;webGPUExposed:boolean};
/** Inspect the renderer already in use, not a second GPU context. */
export function readWorldGraphics(gl:{getParameter:(p:number)=>unknown;getExtension:(name:string)=>unknown;VERSION:number;RENDERER:number;MAX_TEXTURE_SIZE:number},webgl2:boolean,webGPUExposed:boolean):WorldGraphicsInfo {
 const safe=(p:number)=>{try{return gl.getParameter(p)}catch{return null}};
 let renderer=text(safe(gl.RENDERER));
 try{const ext=record(gl.getExtension('WEBGL_debug_renderer_info'));if(typeof ext.UNMASKED_RENDERER_WEBGL==='number')renderer=text(safe(ext.UNMASKED_RENDERER_WEBGL))??renderer;}catch{/* privacy-restricted context */}
 const backend=renderer&&/\bvulkan\b/i.test(renderer)?'Vulkan (reported by browser renderer)':renderer&&/\b(?:direct3d|d3d)\s*1[012]\b/i.test(renderer)?'Direct3D (reported by browser renderer)':renderer&&/\bopengl\b/i.test(renderer)?'OpenGL (reported by browser renderer)':'Underlying native API not disclosed';
 return {api:webgl2?'WebGL 2 / OpenGL ES 3.0':'WebGL / OpenGL ES',version:text(safe(gl.VERSION))??'Not disclosed',renderer,backend,maxTextureSize:number(safe(gl.MAX_TEXTURE_SIZE)),webGPUExposed};
}

/** A session-only observed-population assessment, not an extrapolated crash limit.
 * No agent creation, deletion, host clock changes or authority is granted here.
 * Require stable resolution/count, fresh local host evidence and uninterrupted frames.
 */
export type WorldPopulationWitness = {roster:number; observed:number};
export function countWorldPopulationWitness(
 roster: readonly {id:number;generation?:number}[],
 activity: ReadonlyMap<number,{generation:number}>,
):WorldPopulationWitness {
 let observed=0;
 for(const citizen of roster) {
   if(activity.get(citizen.id)?.generation===(citizen.generation??0))observed++;
 }
 return {roster:roster.length,observed};
}
/** Conservative scene-only admission. No census modification, no GPU/VRAM claim. */
export function chooseWorldRenderBudget(current:number,ceiling:number,roster:number,stableFast:number,stableSlow:number,localHeadroom:boolean){
 const cap=Math.max(64,Math.min(256,Math.floor(ceiling/32)*32)),v=Math.max(64,Math.min(cap,Math.floor(current/32)*32));
 if(stableSlow>=3||!localHeadroom&&v>128)return Math.max(64,v-32);
 if(localHeadroom&&stableFast>=5&&roster>v)return Math.min(cap,v+32);
 return v;
}
export type WorldCapacityObservation={population:number;rosterPopulation:number;fps:number;p95:number;p99:number;width:number;height:number;sampledAt:number;sampledWallAt:number;hardwareAt:number;hardware:WorldHardware|null};
const COMPUTE_FRESH_MS=45000;
const COMPUTE_FUTURE_SKEW_MS=2000;
/** Only the running same-origin browser calls this gate. Adaptive currently emits
 * Python local ISO timestamps without a zone; interpret those in browser-local
 * time, never as guessed UTC. Missing or inconsistent evidence fails closed. */
function isFreshComputeTimestamp(value:string|null|undefined,wall:number):boolean {
 if(!value||!Number.isFinite(wall)||!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})?$/.test(value))return false;
 const generated=Date.parse(value);
 return Number.isFinite(generated)&&wall-generated<=COMPUTE_FRESH_MS&&generated-wall<=COMPUTE_FUTURE_SKEW_MS;
}
export type WorldCapacityAssessment={state:'measuring'|'hold'|'observed';population:number;stableWindows:number;observedPopulation:number|null;nextCandidate:number|null;configuredLimit:number|null;reason:string};
export class WorldCapacityMonitor {
 private consecutive=0; private signature=''; private previousAt=-1;
 reset(){this.consecutive=0;this.signature='';this.previousAt=-1;}
 observe(o:WorldCapacityObservation,limit:number|null):WorldCapacityAssessment {
  const validLimit=limit===null?null:typeof limit==="number"&&Number.isSafeInteger(limit)&&limit>=1?limit:0;
  const n=Number.isSafeInteger(o.population)&&o.population>=0?o.population:0;
  const result=(state:WorldCapacityAssessment['state'],reason:string,observedPopulation:number|null=null):WorldCapacityAssessment=>({state,population:n,stableWindows:this.consecutive,observedPopulation,nextCandidate:observedPopulation!==null&&(validLimit===null||n<validLimit)?n+1:null,configuredLimit:validLimit,reason});
  const h=o.hardware,stamp=o.sampledAt,hw=o.hardwareAt;
  const fresh=Number.isFinite(stamp)&&Number.isFinite(hw)&&stamp>=hw&&stamp-hw<=45000;
  if(validLimit===0||!n||(validLimit!==null&&n>validLimit)||!fresh||!h?.inventory_available||h.cpu.load_percent===null||h.ram.load_percent===null||h.ram.available_mb===null||![h.cpu.load_percent,h.ram.load_percent,h.ram.available_mb].every(v=>Number.isFinite(v)&&v>=0)){this.reset();return result('hold','Insufficient current local evidence; no growth recommendation.');}
  if(!Number.isSafeInteger(o.rosterPopulation)||o.rosterPopulation!==n){this.reset();return result('hold','Not all existing citizens have current-generation scene activity; rendered cohort is smaller than census. Full-population headroom not established; no growth recommendation.');}
  if(!isFreshComputeTimestamp(h.compute_timestamp,o.sampledWallAt)){this.reset();return result('hold','CORE compute observation is stale or lacks a usable timestamp; no growth recommendation.');}
  if(h.resource_policy.level!=='normal'||h.cpu.load_percent>=60||h.ram.load_percent>=65||h.ram.available_mb<2048){this.reset();return result('hold','CPU/RAM headroom reserve or CORE resource policy requires a hold.');}
  if(![o.fps,o.p95,o.p99,o.width,o.height].every(v=>Number.isFinite(v)&&v>0)||o.fps<55||o.p95>20||o.p99>25){this.reset();return result('hold','Frame timing is outside the conservative assessment budget.');}
  const sig=`${n}:${o.width}:${o.height}`;
  if(sig!==this.signature||stamp<=this.previousAt||stamp-this.previousAt>5000)this.consecutive=0;
  this.signature=sig;this.previousAt=stamp;this.consecutive=Math.min(5,this.consecutive+1);
  if(this.consecutive<5)return result('measuring','Collecting five consecutive stable frame windows.');
  return result('observed',n===validLimit?'Observed at the configured legacy limit; higher populations not tested.':'Current population observed within CPU/RAM and frame budgets; next increment requires admission testing.',n);
 }
}


/** Browser-local graphics admission. This is a bounded context check, NOT a GPU
 * benchmark or a server inventory. No renderer fingerprint or values are sent
 * to CORE, and an unknown CPU/RAM hint is never a reason to deny 3D. */
export type WorldClientGraphics = {
  webgl2: boolean; reason: string; maxTextureSize: number | null;
  maxRenderbufferSize: number | null; threads: number | null; memoryGB: number | null;
  coarsePointer: boolean; resolution: WorldResolutionMode; modelQuality: 'low' | 'high';
};
export function probeWorldClient(doc: Document = document, nav: Navigator = navigator, coarsePointer = typeof window !== 'undefined' && window.matchMedia?.('(pointer: coarse)').matches === true): WorldClientGraphics {
  const positive = (v: unknown, max: number) => typeof v === 'number' && Number.isFinite(v) && v > 0 && v <= max ? v : null;
  const threads = positive(nav.hardwareConcurrency,4096), memoryGB = positive((nav as Navigator & {deviceMemory?:number}).deviceMemory,1024);
  const base: WorldClientGraphics = {webgl2:false,reason:'WebGL 2 context unavailable in this browser',maxTextureSize:null,maxRenderbufferSize:null,threads,memoryGB,coarsePointer,resolution:'performance',modelQuality:'low'};
  let gl: WebGL2RenderingContext | null = null;
  let canvas: HTMLCanvasElement | null = null;
  try {
    canvas = doc.createElement('canvas'); canvas.width=16; canvas.height=16;
    // Three r170 uses WebGL 2; WebGL 1 exposure alone is insufficient.
    gl = canvas.getContext('webgl2', {antialias:false,alpha:true,depth:true,stencil:false,failIfMajorPerformanceCaveat:false});
    if (!gl || gl.isContextLost()) return base;
    const maxTextureSize=positive(gl.getParameter(gl.MAX_TEXTURE_SIZE),1048576), maxRenderbufferSize=positive(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE),1048576);
    if (maxTextureSize===null || maxRenderbufferSize===null || gl.isContextLost()) return {...base,reason:'WebGL 2 limits could not be verified'};
    const constrained=(threads!==null&&threads<=4)||(memoryGB!==null&&memoryGB<=4)||Math.min(maxTextureSize,maxRenderbufferSize)<4096;
    const strong=!coarsePointer&&!constrained&&threads!==null&&threads>=8&&(memoryGB===null||memoryGB>=8)&&Math.min(maxTextureSize,maxRenderbufferSize)>=8192;
    return {...base,webgl2:true,reason:'WebGL 2 context and limits verified; full World performance requires live frame measurements',maxTextureSize,maxRenderbufferSize,resolution:constrained?'performance':strong?'quality':'balanced',modelQuality:strong?'high':'low'};
  } catch { return {...base,reason:'Browser graphics probe failed; 3D not verified'}; }
  finally {
    try { gl?.getExtension('WEBGL_lose_context')?.loseContext(); } catch { /* optional extension */ }
    if (canvas) { canvas.width=1; canvas.height=1; }
  }
}

// REAL-3D client optics: bounded camera geometry, not a physical polarization claim.
export type WorldStereoPattern = "rows" | "columns" | "checker";
export type WorldStereoLensChoice = "" | "left" | "right" | "both" | "neither";
export type WorldStereoLensVerdict = "pending" | "pass" | "reversed" | "fail";
export function worldStereoLensVerdict(left:WorldStereoLensChoice,right:WorldStereoLensChoice):WorldStereoLensVerdict {
 if(!left||!right)return "pending";
 if(left==="left"&&right==="right")return "pass";
 if(left==="right"&&right==="left")return "reversed";
 return "fail";
}
export function worldStereoPatternIndex(pattern:WorldStereoPattern):number {
 return pattern==="columns"?1:pattern==="checker"?2:0;
}
export function worldStereoTargetSize(width:number,height:number,maxTexture:number):{width:number;height:number} {
 const w=Math.max(1,Math.floor(Number.isFinite(width)?width:1)),h=Math.max(1,Math.floor(Number.isFinite(height)?height:1));
 const limit=Math.max(1,Math.floor(Number.isFinite(maxTexture)?maxTexture:1));
 const scale=Math.min(1,1920/w,1080/h,limit/w,limit/h);
 return {width:Math.max(1,Math.floor(w*scale)),height:Math.max(1,Math.floor(h*scale))};
}
export function worldStereoGeometry({near,projectionX,humanHeight,focusDistance,referenceNear,depthStrength,focusScale}:{
 near:number;projectionX:number;humanHeight:number;focusDistance:number;referenceNear:number;depthStrength:number;focusScale:number;
}):{focus:number;separation:number;referenceDepth:number} {
 const safeNear=Number.isFinite(near)&&near>0?near:.1;
 const p=Number.isFinite(projectionX)?Math.max(1e-6,Math.abs(projectionX)):1;
 const height=Number.isFinite(humanHeight)&&humanHeight>0?humanHeight:.68;
 const scale=Number.isFinite(focusScale)?Math.max(.5,Math.min(2,focusScale)):1;
 const focus=Math.max(safeNear*4,Math.min(350,(Number.isFinite(focusDistance)&&focusDistance>0?focusDistance:2)*scale));
 const referenceDepth=Math.max(safeNear*2,Math.min(focus*.5,Number.isFinite(referenceNear)&&referenceNear>0?referenceNear:.35));
 const strength=Number.isFinite(depthStrength)?Math.max(0,Math.min(1.5,depthStrength)):1;
 // Nominal 64 mm interocular separation scaled to the existing virtual avatar height.
 const requested=height*(.064/1.70)*strength;
 // For parallel off-axis cameras, screen-width disparity = |P00*b*(1/z-1/f)|/2.
 // Cap disparity to 2.5% at the reference depth and infinity; closer geometry can exceed this.
 const gain=.5*p*Math.max(Math.abs(1/referenceDepth-1/focus),1/focus);
 return {focus,separation:Math.min(requested,focus*.04,.025/Math.max(gain,1e-9)),referenceDepth};
}
export function worldStereoProjectionShift(projectionX:number,eyeOffset:number,focus:number):number {
 return Number.isFinite(projectionX)&&Number.isFinite(eyeOffset)&&Number.isFinite(focus)&&focus>0?-projectionX*eyeOffset/focus:0;
}
