import type { SceneSound, ThemeSceneId } from './themeScenes';
import { HAL_VOICE_DATA } from './themeVoiceData';

/** Optional scene-local audio. No microphone, media devices, network, speech queue or logs. */
export function createThemeAudio(scene: ThemeSceneId, volume: number) {
  let ctx: AudioContext | undefined, gain: GainNode | undefined, disposed=false, active=false, last=-Infinity, generation=0;
  const sources=new Set<AudioScheduledSourceNode>();
  const buffers=new Map<number,AudioBuffer>();
  const amplitude=Math.max(0,Math.min(1,volume));
  function stop() { generation++; for(const source of sources){try{source.stop();}catch{/* already ended */}} sources.clear(); }
  function setActive(value:boolean){if(active===value)return;active=value;if(!active)stop();}
  function unlock(event: Event) {
    if(!event.isTrusted||disposed||!amplitude)return;
    try{if(!ctx){ctx=new AudioContext();gain=ctx.createGain();gain.gain.value=amplitude*.45;gain.connect(ctx.destination);}if(ctx.state==='suspended')void ctx.resume().catch(()=>{});}catch{/* unsupported browser */}
  }
  function track(source:AudioScheduledSourceNode, cleanup?:()=>void){sources.add(source);source.onended=()=>{sources.delete(source);source.disconnect();cleanup?.();};}
  function tone(freq:number,end:number,duration:number,level:number,offset=0,type:OscillatorType='sine'){
    if(!ctx||!gain||sources.size>=8)return;const o=ctx.createOscillator(),g=ctx.createGain(),start=ctx.currentTime+offset;
    o.type=type;o.frequency.setValueAtTime(freq,start);o.frequency.exponentialRampToValueAtTime(end,start+duration);
    g.gain.setValueAtTime(.001,start);g.gain.exponentialRampToValueAtTime(level,start+.035);g.gain.exponentialRampToValueAtTime(.001,start+duration);
    o.connect(g);g.connect(gain);track(o,()=>g.disconnect());o.start(start);o.stop(start+duration+.01);
  }
  async function speak(index:number){
    const current=ctx, destination=gain, epoch=generation;
    if(!current||!destination||!HAL_VOICE_DATA[index]||sources.size)return;
    try{let buffer=buffers.get(index);if(!buffer){const bytes=Uint8Array.from(atob(HAL_VOICE_DATA[index]),x=>x.charCodeAt(0));buffer=await current.decodeAudioData(bytes.buffer);if(disposed)return;buffers.set(index,buffer);}
      if(disposed||!active||generation!==epoch||current.state!=='running'||sources.size)return;
      const source=current.createBufferSource();source.buffer=buffer;source.connect(destination);track(source);source.start();
    }catch{/* unsupported codec or stopped scene */}
  }
  function emit(event:SceneSound,phrase?:number){
    if(disposed||!active||!ctx||ctx.state!=='running'||!amplitude)return;
    const now=ctx.currentTime;if(now-last<.28&&event!=='winner')return;last=now;
    if(event==='hal'&&typeof phrase==='number'){void speak(phrase);return;}
    if(event==='winner'){[330,440,660].forEach((f,i)=>tone(f,f*1.05,.29,.16,i*.13,'triangle'));return;}
    if(event==='crash'){tone(210,42,.3,.20,0,'triangle');tone(98,38,.36,.13,0,'sine');return;}
    if(event==='flyby'){tone(100,250,.95,.12);return;}
    if(event==='game'){tone(530,330,.2,.13,0,'triangle');return;}
    const f=scene==='matrix'?390:scene==='skynet'?140:scene==='light'?540:scene==='vibrant'?460:scene==='wargames'?660:300;
    tone(f,f*1.32,.32,.11,0,scene==='skynet'?'triangle':'sine');
  }
  function dispose(){disposed=true;active=false;stop();buffers.clear();if(ctx)void ctx.close().catch(()=>{});}
  return {unlock,setActive,emit,dispose};
}
