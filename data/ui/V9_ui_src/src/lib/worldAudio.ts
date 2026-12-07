import {worldMusicGuest,type VMBits} from "./worldVirtualCPU";
/** One user-controlled World soundscape. CORE renders are bounded and same-origin;
 * browser-local original scores are explicitly identified. No microphone or cloud. */
export type WorldScoreContext = {seed:number;season:number;daylight:number;motion:boolean};
export const WORLD_MUSIC_LABELS={adaptive:"Adaptive",ambient:"Calm ambient",energetic:"Action pulse",cinematic:"Cinematic",electronic:"Electro precision",retro:"Retro action",gothic:"Gothic night drive",industrial:"Neon industrial",percussive:"Percussive performance",orchestral:"Symphonic",hybrid:"Hybrid action",random:"Random"} as const;
export type WorldMusicStyle=keyof typeof WORLD_MUSIC_LABELS;
type ConcreteStyle=Exclude<WorldMusicStyle,"adaptive"|"random">;
export type WorldMusicPace = "auto"|"slow"|"medium"|"fast";
export type WorldMusicProfile = Omit<WorldScoreContext,"seed"> & {weather:"clear"|"cloudy"|"rain"|"storm";style:WorldMusicStyle;pace:WorldMusicPace};
export type WorldScoreResult = Blob | {blob:Blob;source:string};
export type WorldAudioStatus = {enabled:boolean;state:string;compositions:number};
export const WORLD_SCORE_BUDGET = 3;
export const WORLD_SCORE_MAX_BYTES = 4*1024*1024;
export function worldAudioLevel(channel:number,master:number,output:number):number {
 const fraction=(n:number)=>Number.isFinite(n)?Math.max(0,Math.min(100,n))/100:0;
 return fraction(channel)*fraction(master)*fraction(output);
}
export function localScoreOrigin(base:string,origin:string):boolean {
 try{const u=new URL(base);return u.origin===origin&&['127.0.0.1','localhost','[::1]'].includes(u.hostname)&&['http:','https:'].includes(u.protocol)&&!u.username&&!u.password;}catch{return false;}
}
export async function readWorldScoreBlob(response:Response,signal:AbortSignal):Promise<Blob> {
 if(!response.ok||!/^audio\/(wav|x-wav|wave)(?:;|$)/i.test(response.headers.get('content-type')||''))throw Error('Local music download unavailable');
 const declared=Number(response.headers.get('content-length')||0);
 if(declared>WORLD_SCORE_MAX_BYTES||!response.body)throw Error('World music exceeds buffer limit');
 const reader=response.body.getReader(),parts:Uint8Array<ArrayBuffer>[]=[];let size=0;
 try{while(true){if(signal.aborted)throw Error('World music cancelled');const {value,done}=await reader.read();if(done)break;if(value){size+=value.byteLength;if(size>WORLD_SCORE_MAX_BYTES)throw Error('World music exceeds buffer limit');parts.push(new Uint8Array(value));}}}
 finally{try{await reader.cancel();}catch{/* completed stream */}reader.releaseLock();}
 if(size<=44)throw Error('Empty World music');
 const blob=new Blob(parts,{type:'audio/wav'});const header=new Uint8Array(await blob.slice(0,12).arrayBuffer());
 if(String.fromCharCode(...header.slice(0,4))!=='RIFF'||String.fromCharCode(...header.slice(8,12))!=='WAVE')throw Error('Invalid World music PCM container');
 return blob;
}
export class WorldAudio {
 private audio:HTMLAudioElement;
 private context?:AudioContext; private effects?:GainNode;private foot?:AudioBuffer;private source?:AudioBufferSourceNode;
 private active=false;private paused=false;private disposed=false;private pending=false;private count=0;private url='';private queued='';private error='';private musicLevel=0;private effectsLevel=0;
 private independentEffects=false;
 setEffectsEnabled(value:boolean){this.independentEffects=value;if(!value)this.stopEffect();}
 private controller=new AbortController();private library:string[]=[];
 private desiredKey='';private meta=new Map<string,{key:string;source:string}>();private advanceOnReady=false;private blocked=false;private lastAttempt=-Infinity;
 isEnabled(){return this.active;}
 private get adaptive(){return this.options.adaptive===true;}
 private get budget(){return this.options.budget??WORLD_SCORE_BUDGET;}
 setScoreKey(key:string){if(!this.adaptive||key===this.desiredKey)return;let userChanged=false;try{const a=JSON.parse(this.desiredKey),b=JSON.parse(key);userChanged=a.style!==b.style||a.pace!==b.pace;}catch{/* first score */}this.desiredKey=key;this.queued='';this.error='';if(userChanged){this.advanceOnReady=true;this.lastAttempt=-Infinity;}if(this.active&&!this.paused&&this.url)void this.generate();}
 next(){if(!this.active||this.disposed)return;if(!this.adaptive){this.audio.onended?.(new Event('ended'));return;}if(this.queued&&this.meta.get(this.queued)?.key===this.desiredKey){const next=this.queued;this.queued='';this.adopt(next);void this.play();return;}this.advanceOnReady=true;this.error='';this.lastAttempt=-Infinity;void this.generate();}
 previous(){if(!this.active||this.disposed)return;const i=this.library.indexOf(this.url);if(i>0){this.adopt(this.library[i-1]);void this.play();}else if(this.url)this.audio.currentTime=0;}
 resumeGesture(){if((!this.active&&!this.independentEffects)||this.disposed||this.paused)return;if(this.effectsLevel>0)this.unlockEffects();if(this.blocked&&this.url)void this.play();}
 private trim(){const limit=this.options.cacheLimit??3;while(this.library.length>limit){const index=this.library.findIndex(u=>u!==this.url&&u!==this.queued);if(index<0)break;const [removed]=this.library.splice(index,1);this.meta.delete(removed);URL.revokeObjectURL(removed);}}
 constructor(private readonly request:(signal:AbortSignal,key:string)=>Promise<WorldScoreResult>,private readonly notify:(status:WorldAudioStatus)=>void,private readonly createAudio:()=>HTMLAudioElement=()=>new Audio(),private readonly options:{adaptive?:boolean;budget?:number;cacheLimit?:number}={}) {
  this.audio=createAudio();this.audio.preload='auto';this.audio.loop=true;this.audio.volume=0;
  this.audio.onended=()=>{if(this.disposed)return;if(this.adaptive){if(this.queued&&this.meta.get(this.queued)?.key===this.desiredKey){const next=this.queued;this.queued='';this.adopt(next);}else{this.advanceOnReady=true;if(!this.error)void this.generate();}if(this.active&&!this.paused&&this.url){this.audio.currentTime=0;void this.play();}return;}if(this.queued){const next=this.queued;this.queued='';this.adopt(next);}else if(this.library.length>1){const index=this.library.indexOf(this.url);this.adopt(this.library[(index+1)%this.library.length]);}if(this.active&&!this.paused)void this.play();};
  this.audio.ontimeupdate=()=>{if(this.active&&!this.paused&&!this.queued&&this.audio.currentTime>=Math.min(12,this.audio.duration*.5)&&!this.error)void this.generate();};
  this.audio.onplaying=()=>{this.blocked=false;this.report(this.adaptive?`Playing ${this.meta.get(this.url)?.source??"original music"}`:"Playing original CORE music");};
  this.audio.onerror=()=>{if(!this.disposed&&this.url){this.error='Audio decoding failed';this.report(this.error);}};
 }
 private report(state:string){if(!this.disposed)this.notify({enabled:this.active,state,compositions:this.count});}
 setLevels(music:number,effects:number){this.musicLevel=Number.isFinite(music)?Math.max(0,Math.min(1,music)):0;this.effectsLevel=Number.isFinite(effects)?Math.max(0,Math.min(1,effects)):0;this.audio.volume=this.musicLevel;if(this.effects)this.effects.gain.value=this.effectsLevel*.48;}
 private unlockEffects(){try{if(!this.context){const ctx=this.context=new AudioContext();this.effects=ctx.createGain();this.effects.connect(ctx.destination);this.effects.gain.value=this.effectsLevel*.48;const buffer=this.foot=ctx.createBuffer(1,Math.floor(ctx.sampleRate*.16),ctx.sampleRate),data=buffer.getChannelData(0);let low=0;for(let i=0;i<data.length;i++){low=.86*low+.14*(Math.random()*2-1);const t=i/data.length;data[i]=low*Math.min(1,t*22)*Math.pow(1-t,2)*.85;}}if(this.context.state==='suspended')void this.context.resume().catch(()=>{});}catch{/* music remains independent of WebAudio */}}
 enable(){if(this.disposed)return;this.active=true;if(!this.adaptive)this.unlockEffects();if(this.url){if(!this.paused)void this.play();else this.report('World paused');}else if(this.paused)this.report('World paused');else if(this.pending)this.report('Composing original music…');else if(this.count<this.budget){this.error='';void this.generate();}else this.report(this.error||'Session composition budget used');}
 disable(){this.active=false;this.audio.pause();if(!this.independentEffects)this.stopEffect();this.report('Audio disabled');}
 setPaused(value:boolean){if(this.paused===value)return;this.paused=value;if(value){this.audio.pause();this.stopEffect();if(this.active)this.report('World audio paused');}else if(this.active){if(this.url)void this.play();else if(this.pending)this.report('Composing original music…');else if(!this.error)void this.generate();}}
 private async play(){if(this.disposed||!this.active||this.paused||!this.url)return;try{await this.audio.play();if(!this.active||this.paused||this.disposed)this.audio.pause();}catch{this.blocked=true;this.report('Tap or press a key to allow browser audio');}}
 private adopt(url:string){this.url=url;this.audio.src=url;this.audio.loop=!this.adaptive&&this.library.length<2;}
 private async generate(){
  if(this.disposed||!this.active||this.paused||this.pending||this.queued||this.count>=this.budget)return;
  if(this.adaptive&&performance.now()-this.lastAttempt<3000)return;
  this.lastAttempt=performance.now();this.pending=true;this.count=Math.min(Number.MAX_SAFE_INTEGER,this.count+1);const key=this.desiredKey;
  this.report(this.url?'Playing · composing next original score…':'Composing original music…');
  try{const result=await this.request(this.controller.signal,key);if(this.disposed)return;const blob=result instanceof Blob?result:result.blob;
   if(blob.size<=44||blob.size>WORLD_SCORE_MAX_BYTES)throw Error('Invalid score buffer');
   const url=URL.createObjectURL(blob);this.library.push(url);this.meta.set(url,{key,source:result instanceof Blob?'original CORE music':result.source});
   if(!this.url||(this.adaptive&&key===this.desiredKey&&this.advanceOnReady)){
    this.advanceOnReady=false;this.adopt(url);if(this.active&&!this.paused)await this.play();else this.report(this.active?'Music ready · paused':'Audio disabled');
   }else if(!this.adaptive||key===this.desiredKey){this.queued=url;this.audio.loop=false;}
   this.trim();
  }catch(err){if(!this.disposed){this.error=err instanceof Error?err.message:'Music unavailable';this.report(this.url?'Playing existing score · next composition unavailable':this.error);}}
  finally{this.pending=false;if(!this.disposed&&key!==this.desiredKey&&this.advanceOnReady){this.lastAttempt=-Infinity;void this.generate();}}
 }

 step(){if(this.disposed||(!this.active&&!this.independentEffects)||this.paused||!this.effectsLevel||this.context?.state!=='running'||!this.foot||!this.effects||this.source)return;const s=this.source=this.context.createBufferSource();s.buffer=this.foot;s.connect(this.effects);s.onended=()=>{s.disconnect();if(this.source===s)this.source=undefined;};s.start();}
 private stopEffect(){const s=this.source;this.source=undefined;if(s){try{s.stop();}catch{/* ended */}s.disconnect();}}
 dispose(){if(this.disposed)return;this.disposed=true;this.active=false;this.controller.abort();this.audio.pause();this.audio.onended=this.audio.ontimeupdate=this.audio.onplaying=this.audio.onerror=null;this.audio.removeAttribute('src');this.audio.load();for(const url of this.library)URL.revokeObjectURL(url);this.library=[];this.meta.clear();this.url='';this.queued='';this.stopEffect();if(this.context)void this.context.close().catch(()=>{});}
}

/** One UI-session audio owner. Views report presence, never create another player. */
let sharedPlayer:WorldAudio|undefined;
let sharedStatus:WorldAudioStatus={enabled:false,state:"World audio inactive",compositions:0};
const sharedListeners=new Set<()=>void>();
export const subscribeWorldAudio=(listener:()=>void)=>{sharedListeners.add(listener);return()=>{sharedListeners.delete(listener);};};
export const getWorldAudioStatus=()=>sharedStatus;
export function publishWorldAudioStatus(status:WorldAudioStatus){sharedStatus=status;sharedListeners.forEach(fn=>fn());}
export function setWorldAudioOwner(player:WorldAudio|undefined){sharedPlayer=player;}
export function worldAudioCommand(command:"resume"|"next"|"previous"|"step"){if(command==="resume"){sharedPlayer?.resumeGesture();}else sharedPlayer?.[command]();}
type WorldViewState={active:boolean;paused:boolean;moving:boolean};
const worldViews=new Map<symbol,WorldViewState>();
const viewListeners=new Set<()=>void>();
let sharedView:WorldViewState={active:false,paused:false,moving:false};
export const subscribeWorldView=(listener:()=>void)=>{viewListeners.add(listener);return()=>{viewListeners.delete(listener);};};
export const getWorldView=()=>sharedView;
export function publishWorldView(owner:symbol,view:WorldViewState|undefined){if(view)worldViews.set(owner,view);else worldViews.delete(owner);const all=[...worldViews.values()].filter(v=>v.active);const next={active:all.length>0,paused:all.length>0&&all.every(v=>v.paused),moving:all.some(v=>v.moving&&!v.paused)};if(next.active===sharedView.active&&next.paused===sharedView.paused&&next.moving===sharedView.moving)return;sharedView=next;viewListeners.forEach(fn=>fn());}
/** Quantize environmental changes; composition changes at track boundaries, not per frame. */
export function worldMusicKey(profile:WorldMusicProfile){return JSON.stringify({...profile,daylight:profile.daylight<35?15:profile.daylight<65?50:85});}
/** Original bounded 12-bar score. Guest word sizes are composition arithmetic, not audio bit depth. */
export function renderBrowserWorldScore(profile:WorldMusicProfile,seed:number):Blob{
 let n=seed>>>0;const rand=()=>{n=(Math.imul(n,1664525)+1013904223)>>>0;return n/4294967296;};
 const styles=Object.keys(WORLD_MUSIC_LABELS).filter(s=>s!=='adaptive'&&s!=='random') as ConcreteStyle[];
 let style:ConcreteStyle=profile.style==='random'?styles[Math.floor(rand()*styles.length)]:profile.style==='adaptive'?(profile.weather==='storm'?'industrial':profile.weather==='rain'?'gothic':profile.daylight<35?'electronic':profile.motion?'energetic':'hybrid'):profile.style;
 const base={ambient:84,energetic:138,cinematic:112,electronic:134,retro:150,gothic:126,industrial:142,percussive:128,orchestral:116,hybrid:136}[style];
 const tempo=Math.max(76,({slow:76,medium:104,fast:144,auto:profile.style==='adaptive'?Math.round(94+52*(profile.weather==='storm'?.72:profile.weather==='rain'?.22:profile.daylight<35?.18:.45+(profile.motion?.25:0))):base}[profile.pace])+Math.floor(rand()*7)-3);
 const bits:VMBits=style==='retro'?8:style==='gothic'||style==='energetic'?16:style==='electronic'||style==='industrial'?32:64;
 const guest=worldMusicGuest(bits,seed),rate=22050,beat=60/tempo,frames=Math.ceil(rate*beat*48),left=new Float32Array(frames),right=new Float32Array(frames);
 const minor=profile.weather==='rain'||profile.weather==='storm'||profile.daylight<35||profile.season===3;
 const scale=minor?[0,2,3,5,7,8,10]:[0,2,4,5,7,9,11],root=48+[0,2,5,7,9][Math.floor(rand()*5)],motif=[0,guest[0]%7,guest[1]%7,2,guest[2]%7,guest[3]%7,4,2];
 type Voice='chip'|'organ'|'strings'|'brass'|'fm'|'bass'|'guitar'|'keys'|'kick'|'snare'|'hat'|'metal';
 const palettes:Record<ConcreteStyle,[Voice,Voice,Voice,Voice]>={ambient:['keys','strings','keys','hat'],energetic:['chip','guitar','fm','snare'],cinematic:['brass','strings','keys','metal'],electronic:['fm','organ','chip','snare'],retro:['chip','organ','chip','snare'],gothic:['organ','strings','brass','metal'],industrial:['guitar','fm','metal','metal'],percussive:['keys','organ','metal','metal'],orchestral:['brass','strings','keys','metal'],hybrid:['fm','strings','brass','snare']};
 const [lead,harmony,counter,snare]=palettes[style],tau=2*Math.PI;
 const tone=(voice:Voice,pitch:number,start:number,length:number,gain:number,pan=0)=>{
  const freq=440*Math.pow(2,(pitch-69)/12),from=Math.floor(start*beat*rate),len=Math.min(frames-from,Math.floor(length*beat*rate)),attack=voice==='strings'?.07:voice==='brass'?.035:.009,release=voice==='strings'?.13:.055;
  const gl=Math.sqrt((1-pan)/2)*gain,gr=Math.sqrt((1+pan)/2)*gain;let prior=0;
  for(let i=0;i<len;i++){const t=i/rate,p=t*freq*tau,s=Math.sin(p);let y:number;
   switch(voice){case 'chip':y=Math.round((.7*s+.24*Math.sin(3*p)+.12*Math.sin(5*p))*15)/15;break;case 'organ':y=.55*s+.24*Math.sin(2*p)+.16*Math.sin(3*p)+.05*Math.sin(4*p);break;case 'strings':{const q=p+.13*Math.sin(tau*5.1*t);y=.54*Math.sin(q)+.22*Math.sin(2*q)+.14*Math.sin(3*q)+.08*Math.sin(4*q);break;}case 'brass':y=Math.tanh(1.6*(s+.35*Math.sin(2*p)));break;case 'fm':y=.8*Math.sin(p+(1.8*Math.exp(-2*t)+.35)*Math.sin(2*p));break;case 'bass':y=.7*s+.22*Math.sin(2*p)+.08*Math.sin(3*p);break;case 'guitar':y=Math.tanh(2.5*(s+.3*Math.sin(2*p)+.12*Math.sin(3*p)))*Math.exp(-2*t);break;case 'keys':y=(.65*s+.22*Math.sin(2*p)+.13*Math.sin(3.01*p))*Math.exp(-3.5*t);break;case 'kick':y=Math.sin(tau*(48*t+38*(1-Math.exp(-35*t))/35))*Math.exp(-15*t);break;case 'snare':y=(.65*(rand()*2-1)+.35*Math.sin(tau*175*t))*Math.exp(-18*t);break;case 'hat':{const noise=rand()*2-1;y=(noise-prior)*.5*Math.exp(-40*t);prior=noise;break;}case 'metal':y=(.55*Math.sin(tau*310*t)+.25*Math.sin(tau*517*t)+.2*(rand()*2-1))*Math.exp(-12*t);break;}
   const env=Math.max(0,Math.min(1,t/attack,(len-i)/(rate*release)));left[from+i]+=y*env*gl;right[from+i]+=y*env*gr;
  }
 };
 const pitch=(d:number,o=0)=>root+scale[d%7]+12*(Math.floor(d/7)+o),quiet=style==='ambient',driving=['retro','energetic','industrial','electronic','percussive','hybrid'].includes(style);
 const progressions=minor?[[0,5,3,4],[5,3,1,4],[0,3,4,0]]:[[0,4,5,3],[5,1,3,4],[0,3,4,0]];
 for(let section=0;section<3;section++)for(let bar=0;bar<4;bar++){const start=(section*4+bar)*4,degree=progressions[section][bar];
  for(const d of [degree,degree+2,degree+4])tone(harmony,pitch(d),start,3.65,.09,-.36);
  const count=driving?8:4,step=driving?.5:1;
  for(let i=0;i<count;i++){tone('bass',pitch(degree+(i%4===2?4:0),-1),start+i*step,step*.8,i%2?.12:.19);if(!(section===1&&i%4===3)&&!(quiet&&i%2)){let d=motif[(i+bar+section*2)%8];if(section===1)d=6-d;tone(lead,pitch((d+degree)%7,1+(section===2&&i>=4?1:0)),start+i*step,step*.76,i%2?.15:.22,.2);}}
  if(section>0)for(const i of [0,2])tone(counter,pitch(degree+(i?2:4),1),start+i,1.35,.12,.55);
  if(!quiet||section===2){for(const i of driving?[0,1.5,2,3.5]:[0,2])tone('kick',36,start+i,.28,.32);for(const i of [1,3])tone(snare,38,start+i,.22,.22,-.12);for(let i=0;i<8;i++)tone('hat',42,start+i*.5,.10,i%2?.055:.09,.4);if(section===1&&bar===3)for(const i of [2.5,3.25,3.5,3.75])tone(snare,38,start+i,.15,.13);}
 }
 const bytes=new ArrayBuffer(44+frames*4),v=new DataView(bytes);const text=(o:number,s:string)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));};text(0,'RIFF');v.setUint32(4,36+frames*4,true);text(8,'WAVE');text(12,'fmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,2,true);v.setUint32(24,rate,true);v.setUint32(28,rate*4,true);v.setUint16(32,4,true);v.setUint16(34,16,true);text(36,'data');v.setUint32(40,frames*4,true);
 let peak=0;for(let i=0;i<frames;i++)peak=Math.max(peak,Math.abs(left[i]),Math.abs(right[i]));const gain=Math.min(2,.91/Math.max(.001,peak));for(let i=0;i<frames;i++){const fade=Math.min(1,i/(rate*.025),(frames-i)/(rate*.10));v.setInt16(44+i*4,Math.round(left[i]*gain*fade*32767),true);v.setInt16(46+i*4,Math.round(right[i]*gain*fade*32767),true);}return new Blob([bytes],{type:'audio/wav'});
}
