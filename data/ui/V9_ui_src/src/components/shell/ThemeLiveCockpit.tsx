import { useEffect, useRef, useState } from 'react';
import { apiFetch, getApiBase } from '@/lib/config';
import { setHalSceneSensor, setThemeCognitiveActivity, readMaintenanceWitness, readThemeWorkloads, readThemeResources, type CognitiveActivity } from '@/lib/themeScenes';
import type { VisionFrameSubmitResponse, VisionHudTarget } from '@/lib/api';

/** Only the same-origin loopback body may receive wallpaper requests. No remote fallback. */
function isLocalBody() {
  try {
    const url = new URL(getApiBase(), window.location.href);
    return ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname) && url.origin === window.location.origin && !url.username && !url.password && url.pathname === '/';
  } catch { return false; }
}

export function ThemeActivityBridge({ enabled }: { enabled: boolean }) {
  useEffect(() => {
    setThemeCognitiveActivity();
    if (!enabled || !isLocalBody()) return;
    let disposed = false, generation = 0;
    let controller: AbortController | undefined;
    let timer: number | undefined;
    async function refresh() {
      if (disposed || document.hidden) return;
      if (!isLocalBody()) { setThemeCognitiveActivity(); return; }
      const current=++generation;controller = new AbortController();
      try {
        const data = await apiFetch<CognitiveActivity & {ok:boolean;execution_authority:boolean}>('/api/self/theme-activity', { method:'GET', signal:controller.signal, timeoutMs:3000, cache:'no-store', redirect:'error' });
        if (!disposed && current===generation && !document.hidden && data.ok === true && data.execution_authority === false && data.organs && typeof data.organs === 'object') {
          const organs:Record<string,boolean>={};
          for (const name of ['Neuron','Synapes','Thinker','AdvCU','DL','SelfAware','Compare','Compass','Database','LogicCalc','QuantumSafe','Ledger','Security','Assurance','Operator','Identity','Avatar','Research','AgentX','Network','API','WebSYM','NetBridge','NetBridge2','Cleanup','CleanupDaily','Audit','Diagnostics','MCP']) if(typeof data.organs[name]==='boolean') organs[name]=data.organs[name];
          const n=(v:unknown)=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=0?v:null;
          const b=(v:unknown)=>typeof v==='boolean'?v:null;
          const memory:Record<string,boolean>={};for(const key of ['Meta','User','Context','Ledger','Trust'])if(typeof data.memory?.[key]==='boolean')memory[key]=data.memory[key];
          const profile=data.mathProfile;const mathProfile=profile&&Array.isArray(profile.exploration)&&profile.exploration.length===8&&profile.exploration.every(x=>typeof x==='number'&&Number.isFinite(x)&&x>=.025-1e-9&&x<=.12)&& (profile.activity===null||(typeof profile.activity==='number'&&Number.isFinite(profile.activity)&&profile.activity>=0&&profile.activity<=1))?profile:undefined;
          const circuits:NonNullable<CognitiveActivity['circuits']>={};for(const key of ['Research','Compare','API','Vision','AdvCU','Governance','Thought']){const v=data.circuits?.[key];if(v&&n(v.calls)!==null&&n(v.active)!==null)circuits[key]={calls:v.calls,active:v.active,lastMs:typeof v.lastMs==='number'&&Number.isFinite(v.lastMs)&&v.lastMs>=0?v.lastMs:null};}
          const memoryOps:Record<string,number>={};for(const key of ['QA reads','QA writes','History writes']){const v=n(data.memoryOps?.[key]);if(v!==null)memoryOps[key]=v;}
          const stages:Record<string,import('@/lib/themeScenes').CognitiveStageMetric>={};
          const stageKeys:Record<string,string[]>={chat:['answered','gap','held','error','unknown'],model:['hit','miss','error','unavailable','bad_result'],research:['hit','miss','timeout','error','cached','unavailable'],recovery:['accepted','rejected','skipped','miss','error'],compare:['accepted','rejected','unavailable']};
          const ms=(v:unknown)=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=3600000?v:null;
          for(const [key,allowed] of Object.entries(stageKeys)){const v=data.diagnostics?.stages?.[key];if(!v||n(v.count)===null||v.count>512)continue;const outcomes:Record<string,number>={};for(const k of allowed){const a=n(v.outcomes?.[k]);if(a!==null&&a<=512)outcomes[k]=a;}if(Object.values(outcomes).reduce((a,b)=>a+b,0)!==v.count)continue;stages[key]={count:v.count,outcomes,last:typeof v.last==='string'&&allowed.includes(v.last)?v.last:null,lastMs:ms(v.lastMs),meanMs:ms(v.meanMs)};}
          const m=data.diagnostics?.mcp;const mcp=m&&typeof m.ok==='boolean'&&n(m.steps)!==null&&m.steps<=512&&n(m.errors)!==null&&m.errors<=512&&ms(m.elapsedMs)!==null&&typeof m.completedAt==='number'&&Number.isFinite(m.completedAt)&&m.completedAt>0?{ok:m.ok,steps:m.steps,errors:m.errors,elapsedMs:m.elapsedMs,completedAt:m.completedAt}:null;
          const modelDetails:Record<string,{reason:string;elapsedMs:number}>={};
          const modelReasons=['output','provider_disabled','circuit_open','runtime_missing','model_missing','model_path_denied','out_of_memory','timeout','connection_failed','empty_output','provider_error','invalid_result'];
          for(const key of ['local_llm','ollama']){const v=data.diagnostics?.modelDetails?.[key];if(v&&typeof v.reason==='string'&&modelReasons.includes(v.reason)&&ms(v.elapsedMs)!==null)modelDetails[key]={reason:v.reason,elapsedMs:v.elapsedMs};}
          const diagnostics=data.diagnostics?{stages,mcp,modelDetails}:undefined;
          const coreEntries:NonNullable<CognitiveActivity['coreEntries']>={};
          for(const key of ['SarahMemoryNeuron','SarahMemoryCompare','SarahMemoryDatabase','SarahMemoryResearch','SarahMemoryAdvCU','SarahMemoryCognitiveThinker','SarahMemorySynapes','SarahMemoryAgentFirewall']){const file=key+'.py',v=data.coreEntries?.[file];if(v&&n(v.calls)!==null&&typeof v.lastAt==='number'&&Number.isFinite(v.lastAt)&&v.lastAt>0&&v.lastAt<=Date.now()+60000)coreEntries[file]={calls:v.calls,lastAt:v.lastAt};}
          setThemeCognitiveActivity({workloads:readThemeWorkloads(data.workloads),resources:readThemeResources(data.resources),maintenance:readMaintenanceWitness(data.maintenance),coreEntries,diagnostics,activityEpoch:typeof data.activityEpoch==='string'?data.activityEpoch.slice(0,64):undefined,circuits:data.circuits?circuits:undefined,memoryOps:data.memoryOps?memoryOps:undefined,sampleCommits:n(data.sampleCommits),organs,memory,synapesCache:n(data.synapesCache),mathProfile,neuronRunning:b(data.neuronRunning),neuronQueue:n(data.neuronQueue),neuronInFlight:n(data.neuronInFlight),synapesRunning:b(data.synapesRunning),receivedAt:Date.now()});
        } else if(!disposed&&current===generation) setThemeCognitiveActivity();
      } catch { if(!disposed&&current===generation) setThemeCognitiveActivity(); }
      finally { if(!disposed&&current===generation&&!document.hidden) timer=window.setTimeout(refresh,2000); }
    }
    function visibility() { generation++;if(timer!==undefined) window.clearTimeout(timer); controller?.abort();setThemeCognitiveActivity();if(!document.hidden) timer=window.setTimeout(refresh,2000); }
    void refresh();document.addEventListener('visibilitychange',visibility);
    return ()=>{disposed=true;controller?.abort();if(timer!==undefined)window.clearTimeout(timer);document.removeEventListener('visibilitychange',visibility);setThemeCognitiveActivity();};
  },[enabled]);
  return null;
}

type Target = { label:string; box:number[]; confidence:number|null };
function safeTargets(input:VisionHudTarget[]|undefined):Target[] {
  if(!Array.isArray(input))return [];
  return input.slice(0,12).flatMap(t=>{
    if(!t||!Array.isArray(t.bbox)||t.bbox.length!==4||!t.bbox.every(v=>Number.isFinite(v)&&v>=0&&v<=1)||t.bbox[2]<=t.bbox[0]||t.bbox[3]<=t.bbox[1])return [];
    return [{label:String(t.label||t.class||'region').slice(0,48),box:t.bbox.slice(),confidence:typeof t.confidence==='number'&&Number.isFinite(t.confidence)&&t.confidence>=0&&t.confidence<=1?t.confidence:null}];
  });
}

/** Explicit, session-only camera/mic capture; no recording or identity learning. */
export function HalLiveCockpit({ sound = false, volume = .35 }: { sound?: boolean; volume?: number }) {
  const video = useRef<HTMLVideoElement>(null);
  const utterance=useRef<SpeechSynthesisUtterance|null>(null);
  function stopSpeech(){if(utterance.current){utterance.current=null;window.speechSynthesis?.cancel();}}
  useEffect(()=>{if(!sound)stopSpeech();return ()=>stopSpeech();},[sound,volume]);
  const camera = useRef<MediaStream|null>(null), mic=useRef<MediaStream|null>(null);
  const cameraEpoch=useRef(0), micEpoch=useRef(0), analysisEpoch=useRef(0);
  const audio=useRef<AudioContext|null>(null), request=useRef<AbortController|null>(null);
  const mounted=useRef(false), levelRef=useRef(0), targetsRef=useRef(0), pending=useRef(false);
  const [cameraOn,setCameraOn]=useState(false),[micOn,setMicOn]=useState(false),[analyze,setAnalyze]=useState(false);
  const [camBusy,setCamBusy]=useState(false),[micBusy,setMicBusy]=useState(false);
  const [level,setLevel]=useState(0),[targets,setTargets]=useState<Target[]>([]),[message,setMessage]=useState('Sensors off. Enable separately for this session.');
  const updateLens=()=>setHalSceneSensor({camera:!!camera.current,mic:!!mic.current,level:levelRef.current,targets:targetsRef.current});
  function stopAnalysis(){stopSpeech();analysisEpoch.current++;request.current?.abort();request.current=null;targetsRef.current=0;if(mounted.current){setAnalyze(false);setTargets([]);}updateLens();}
  function stopCamera(){cameraEpoch.current++;stopAnalysis();camera.current?.getTracks().forEach(t=>t.stop());camera.current=null;if(video.current)video.current.srcObject=null;if(mounted.current){setCameraOn(false);setCamBusy(false);}updateLens();}
  function stopMic(){micEpoch.current++;mic.current?.getTracks().forEach(t=>t.stop());mic.current=null;const ctx=audio.current;audio.current=null;if(ctx)void ctx.close().catch(()=>{});levelRef.current=0;if(mounted.current){setMicOn(false);setMicBusy(false);setLevel(0);}updateLens();}
  useEffect(()=>{mounted.current=true;const hide=()=>{if(document.hidden){stopCamera();stopMic();setMessage('Sensors stopped because the desktop was hidden.');}};document.addEventListener('visibilitychange',hide);window.addEventListener('pagehide',hide);return()=>{mounted.current=false;stopCamera();stopMic();document.removeEventListener('visibilitychange',hide);window.removeEventListener('pagehide',hide);};},[]);
  async function startCamera(){if(camera.current||camBusy||document.hidden)return;const epoch=++cameraEpoch.current;setCamBusy(true);try{const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:360}},audio:false});if(!mounted.current||epoch!==cameraEpoch.current||document.hidden){stream.getTracks().forEach(t=>t.stop());return;}camera.current=stream;stream.getVideoTracks().forEach(t=>t.addEventListener('ended',()=>{if(camera.current===stream)stopCamera();},{once:true}));if(!video.current)throw new Error('Preview unavailable');video.current.srcObject=stream;await video.current.play();if(epoch!==cameraEpoch.current||!mounted.current)return;setCameraOn(true);setMessage('Camera live. Preview only until analysis is enabled.');updateLens();}catch{if(mounted.current&&epoch===cameraEpoch.current){stopCamera();setMessage('Camera unavailable or permission denied.');}}finally{if(mounted.current&&epoch===cameraEpoch.current)setCamBusy(false);}}
  async function startMic(){if(mic.current||micBusy||document.hidden)return;const epoch=++micEpoch.current;setMicBusy(true);try{const stream=await navigator.mediaDevices.getUserMedia({audio:true,video:false});if(!mounted.current||epoch!==micEpoch.current||document.hidden){stream.getTracks().forEach(t=>t.stop());return;}mic.current=stream;stream.getAudioTracks().forEach(t=>t.addEventListener('ended',()=>{if(mic.current===stream)stopMic();},{once:true}));const ctx=new AudioContext();audio.current=ctx;await ctx.resume();if(epoch!==micEpoch.current||!mounted.current)return;setMicOn(true);updateLens();}catch{if(mounted.current&&epoch===micEpoch.current){stopMic();setMessage('Microphone unavailable or permission denied.');}}finally{if(mounted.current&&epoch===micEpoch.current)setMicBusy(false);}}
  useEffect(()=>{if(!micOn||!mic.current||!audio.current)return;const ctx=audio.current,analyser=ctx.createAnalyser(),source=ctx.createMediaStreamSource(mic.current);analyser.fftSize=256;source.connect(analyser);const samples=new Uint8Array(analyser.fftSize);const timer=window.setInterval(()=>{analyser.getByteTimeDomainData(samples);let power=0;for(const s of samples)power+=((s-128)/128)**2;levelRef.current=Math.min(1,Math.sqrt(power/samples.length)*4);setLevel(levelRef.current);updateLens();},150);return()=>{window.clearInterval(timer);source.disconnect();analyser.disconnect();};},[micOn]);
  useEffect(()=>{if(!analyze||!cameraOn)return;let disposed=false;const epoch=++analysisEpoch.current;let timer:number|undefined;
    async function observe(){if(disposed||epoch!==analysisEpoch.current||document.hidden)return;if(!isLocalBody()){stopAnalysis();setMessage('Analysis requires the same-origin local SarahMemory backend.');return;}if(pending.current){timer=window.setTimeout(observe,5000);return;}const v=video.current;if(!v||v.readyState<2||!v.videoWidth){timer=window.setTimeout(observe,5000);return;}pending.current=true;const ctl=new AbortController();request.current=ctl;
      try{const canvas=document.createElement('canvas');const scale=Math.min(1,640/v.videoWidth);canvas.width=Math.round(v.videoWidth*scale);canvas.height=Math.round(v.videoHeight*scale);const c=canvas.getContext('2d');if(!c)throw new Error('Capture unavailable');c.drawImage(v,0,0,canvas.width,canvas.height);const data=canvas.toDataURL('image/jpeg',.62);canvas.width=canvas.height=1;
        const result=await apiFetch<VisionFrameSubmitResponse>('/api/vision/analyze',{method:'POST',signal:ctl.signal,timeoutMs:20000,redirect:'error',cache:'no-store',body:JSON.stringify({imageBase64:data,data_url:data,question:'Observe objects in this frame.',learning_allowed:false,source:'hal_theme_observation',ts:Date.now()})});if(disposed||epoch!==analysisEpoch.current)return;if(result.ok!==true)throw new Error('Vision analysis denied or unavailable');const list=safeTargets(result.hud_packet?.active_targets);targetsRef.current=list.length;setTargets(list);updateLens();const partial=Array.isArray(result.analysis?.errors)&&result.analysis.errors.length>0;setMessage((partial?'Partial analysis / ': '')+(list.length?`Last HUD: ${list.map(t=>t.label).slice(0,4).join(', ')}`:'Last observation: no HUD targets returned.'));
      }catch{if(!disposed&&epoch===analysisEpoch.current){stopAnalysis();setMessage('Vision analysis stopped: unavailable, denied or timed out.');}}finally{pending.current=false;if(request.current===ctl)request.current=null;if(!disposed&&epoch===analysisEpoch.current)timer=window.setTimeout(observe,5000);}}
    void observe();return()=>{disposed=true;request.current?.abort();if(timer!==undefined)window.clearTimeout(timer);};
  },[analyze,cameraOn]);
  function speakObservation(){
    if(!sound||!targets.length||!window.speechSynthesis||window.speechSynthesis.speaking||window.speechSynthesis.pending)return;
    const local=window.speechSynthesis.getVoices().find(v=>v.localService&&v.lang.toLowerCase().startsWith('en'));
    if(!local){setMessage('No local English voice is available.');return;}
    const text='Last analyzed frame contains '+targets.slice(0,4).map(t=>t.label).join(', ')+'.';
    const u=new SpeechSynthesisUtterance(text);u.voice=local;u.volume=Math.max(0,Math.min(1,volume));u.rate=.85;u.pitch=.85;utterance.current=u;
    u.onend=u.onerror=()=>{if(utterance.current===u)utterance.current=null;};window.speechSynthesis.speak(u);
  }
  const button='rounded border border-red-800 bg-black/70 px-2 py-1 hover:bg-red-950 disabled:opacity-50';
  return <section aria-label="HAL sensory console" className="absolute right-3 bottom-3 z-10 w-[min(360px,calc(100%-1.5rem))] rounded border border-red-800 bg-[#10090a]/95 p-2 text-xs text-red-100 shadow-lg font-mono space-y-2">
    <div className="flex justify-between"><strong>HAL / SENSORY CONSOLE</strong><span>{cameraOn||micOn?'LIVE':'STANDBY'}</span></div>
    <div className={`relative bg-black ${cameraOn?'':'hidden'}`}><video ref={video} muted playsInline className="block w-full h-auto"/><div aria-hidden="true" className="absolute inset-0 pointer-events-none">{targets.map((t,i)=><div key={i} className="absolute border border-red-500 text-[9px] text-white" style={{left:`${t.box[0]*100}%`,top:`${t.box[1]*100}%`,width:`${(t.box[2]-t.box[0])*100}%`,height:`${(t.box[3]-t.box[1])*100}%`}}><span className="bg-black/80">{t.label}{t.confidence!==null?` ${Math.round(t.confidence*100)}%`:''}</span></div>)}</div></div>
    <div className="flex flex-wrap gap-1"><button className={button} onClick={()=>cameraOn||camBusy?stopCamera():void startCamera()}>{cameraOn||camBusy?'Stop camera':'Start camera'}</button><button className={button} onClick={()=>micOn||micBusy?stopMic():void startMic()}>{micOn||micBusy?'Stop microphone':'Start microphone'}</button><button className={button} disabled={!cameraOn||!isLocalBody()} onClick={()=>{if(analyze)stopAnalysis();else if(window.confirm('Send camera snapshots to the local Vision backend every five seconds? The backend caches the latest image; learning is disabled for this request.'))setAnalyze(true);}}>{analyze?'Stop analysis':'Analyze camera'}</button>{sound&&<button className={button} disabled={!targets.length} onClick={speakObservation}>Speak observation</button>}</div>
    <div>MIC LEVEL <meter min={0} max={1} value={level} className="w-28"/> {Math.round(level*100)}%</div>
    <p role="status">{message}</p><p className="text-red-200/70">Boxes describe the last analyzed frame; not real-time tracking. Microphone level only; no recording. Backend may retain its latest frame. No sensor learning.</p><a href="/vision" className="underline">Open Vision Cockpit</a>
  </section>;
}
