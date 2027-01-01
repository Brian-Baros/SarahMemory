import { useEffect, useState } from 'react';
import { apiFetch, getApiBase } from '@/lib/config';
import { buildSimulationTttCandidate, buildSimulationOcrCandidate, useVerifiedSimulationKnowledge, clearVerifiedSimulationKnowledge, verifiedSimulationCount } from '@/lib/themeScenes';
import { useSarahStore } from '@/stores/useSarahStore';
import { Button } from '@/components/ui/button';
import { WorldMusicControls } from '@/components/panels/audio-mixer/AudioMixerPanel';
import { createSceneSeed, resolveThemeScene, SCENE_NAMES, sceneIntensity, forgetThemeLearning, retryBlockedHtp, getHtpSnapshot, HTP_CATALOG, queueHtpAlgorithm, buildHtpEvidenceCandidate, useVerifiedHtpCoverage, useVerifiedMatrixOcr, clearVerifiedMatrixOcr, getThemeLearningSummary, getThemeCheckpointStatus } from '@/lib/themeScenes';

/** Shared presentation controls; preferences are persisted by the existing local store. */
export function ThemeSceneSettings() {
  const settings = useSarahStore(s => s.settings);
  const update = useSarahStore(s => s.updateSettings);
  const scene = resolveThemeScene(settings.selectedTheme);
  const enabled = settings.themeWallpaperOverride === true && !!scene;
  const [syncBusy,setSyncBusy]=useState(false),[syncStatus,setSyncStatus]=useState('No Synapes synchronization requested.');
  const [htpSnapshot,setHtpSnapshot]=useState(getHtpSnapshot);
  const [worldRuntime,setWorldRuntime]=useState(()=>({summary:getThemeLearningSummary(),checkpoint:getThemeCheckpointStatus()}));
  useEffect(()=>{const refresh=()=>setWorldRuntime({summary:getThemeLearningSummary(),checkpoint:getThemeCheckpointStatus()});refresh();const timer=window.setInterval(refresh,2000);return()=>window.clearInterval(timer);},[]);

  useEffect(()=>{if(scene!=='hacktheplanet')return;const refresh=()=>setHtpSnapshot(getHtpSnapshot());refresh();const timer=window.setInterval(refresh,1000);return()=>window.clearInterval(timer);},[scene]);
  async function themeEvidence(domain:'htp'|'ocr',retain:boolean){
    if(syncBusy||!localBody()){setSyncStatus('Requires the same-origin local backend.');return;}
    if(retain&&!window.confirm('Independently evaluate this synthetic theme evidence and retain eligible records in local Synapes? No model training or security-policy changes.'))return;
    setSyncBusy(true);try{
      if(retain){const candidate=domain==='htp'?buildHtpEvidenceCandidate(settings.themeSceneRememberLearning?window.localStorage:undefined):buildSimulationOcrCandidate(settings.themeSceneRememberLearning?window.localStorage:undefined);if(!candidate){setSyncStatus('No eligible practice evidence yet. Continue the local curriculum.');return;}
        const result=await apiFetch<{ok:boolean;reason?:string;verification?:{new_records:number;records:number}}>('/api/self/simulation-learning',{method:'POST',body:JSON.stringify(candidate),headers:{'X-Sarah-Simulation-Consent':'retain-v1'},cache:'no-store',redirect:'error',timeoutMs:60000});if(!result.ok){setSyncStatus(`Not retained: ${result.reason??'governance denied'}.`);return;}
        setSyncStatus(`Verified retention: ${result.verification?.records??'see audit'} records, ${result.verification?.new_records??0} new. Load verified evidence to view the result.`);return;}
      const data=await apiFetch<{ok:boolean;records:unknown;verified_fixtures?:number;fixture_capacity?:number;coverage?:Record<string,number>;integrity_replay?:{ok:boolean;fixtures:number;tests:number;valid_accepted:number;baseline_tamper_rejected:number;candidate_tamper_rejected:number;enforcement_modified:false;execution_authority:false};verified_relay_records?:number|null}>(`/api/self/simulation-learning?domain=${domain}`,{cache:'no-store',redirect:'error',timeoutMs:15000});if(!data.ok)throw Error('Verified evidence unavailable');
      if(domain==='ocr'){if(!useVerifiedMatrixOcr(data.records))throw Error('No verified OCR weights available');setSyncStatus('Verified glyph reader loaded for Matrix recognition display. Practice weights unchanged.');}
      else {if(!useVerifiedHtpCoverage(data.records))throw Error('Invalid integrity evidence readback');setSyncStatus(`AgentX defensive curriculum: ${data.verified_fixtures??0}/${data.fixture_capacity??36} public integrity fixtures. ${Object.entries(data.coverage??{}).map(([k,v])=>`${k}: ${v}/9`).join(' · ')}. ${data.integrity_replay?.ok&&data.integrity_replay.execution_authority===false?`Replay: ${data.integrity_replay.valid_accepted} valid accepted, ${data.integrity_replay.candidate_tamper_rejected}/${data.integrity_replay.fixtures} altered public fixtures rejected (syntax-only reference: ${data.integrity_replay.baseline_tamper_rejected}).`:'Replay unavailable.'} Relay evidence: ${data.verified_relay_records??'unavailable'}. Enforcement unchanged.`);}
    }catch(e){setSyncStatus(e instanceof Error?e.message:'Theme evidence unavailable.');}finally{setSyncBusy(false);}
  }
  async function testPqcProviders(){
    if(syncBusy||!localBody()){setSyncStatus('Requires the same-origin local backend.');return;}
    if(!window.confirm('Run standardized PQC verification on synthetic messages and disposable keys? No production keys, network calls or policy changes.'))return;
    setSyncBusy(true);
    try{
      const data=await apiFetch<{ok:boolean;status:string;algorithms?:{algorithm:string;status:string;reason?:string}[];execution_authority:false}>('/api/self/simulation-learning',{method:'POST',body:JSON.stringify({pqc_test:true,consent:true}),headers:{'X-Sarah-Simulation-Consent':'retain-v1'},cache:'no-store',redirect:'error',timeoutMs:75000});
      if(data.execution_authority!==false||!Array.isArray(data.algorithms))throw Error('Provider result unavailable.');
      setSyncStatus('PQC provider test: '+data.algorithms.map(a=>a.algorithm+': '+a.status+(a.reason?' ('+a.reason+')':'')).join(' · ')+'. Synthetic provider checks only; no production key migration.');
    }catch(e){setSyncStatus(e instanceof Error?e.message:'PQC provider test unavailable.');}finally{setSyncBusy(false);}
  }

  async function benchmarkPathfinder(retain=false){
    if(syncBusy||!localBody())return;setSyncBusy(true);
    try{const data=await apiFetch<{ok:boolean;benchmark:{ok:boolean;selected:number;baseline:{cost:number;delivered:number;fixtures:number};candidate:{cost:number;delivered:number}};reuse?:{ok:boolean;reason?:string;baseline?:{cost:number;delivered:number;fixtures:number};candidate?:{cost:number;delivered:number};threshold_pass?:boolean;execution_authority:false};candidate_v2?:{ok:boolean;selected:number;execution_authority:false};experiment?:{selected:number;baseline:{cost:number;delivered:number;fixtures:number};candidate:{cost:number;delivered:number};threshold_pass:boolean;retention_authority:false;execution_authority:false};knowledge:{ok:boolean;records:unknown[]}}>('/api/self/simulation-learning?domain=pathfinder',{cache:'no-store',redirect:'error',timeoutMs:15000});
      if(!data.ok||!data.benchmark)throw Error('Routing benchmark unavailable');const b=data.benchmark,delta=(1-b.candidate.cost/b.baseline.cost)*100;
      const message=`Matched holdout: ${b.candidate.delivered}/${b.baseline.fixtures} deliveries vs ${b.baseline.delivered}; cost reduction ${delta.toFixed(2)}%; ${b.ok?'eligible':'REJECTED (requires ≥5% reduction, no delivery regression)'}. Retained records: ${data.knowledge?.records?.length??0}.`;
      const e=data.experiment;const experiment=e&&e.retention_authority===false&&e.execution_authority===false&&e.baseline.cost>0?` C03 independent research: policy ${e.selected}, ${e.candidate.delivered}/${e.baseline.fixtures} deliveries vs ${e.baseline.delivered}, ${((1-e.candidate.cost/e.baseline.cost)*100).toFixed(2)}% cost reduction; ${e.threshold_pass?'threshold met':'threshold not met'}; experimental report; separate retention evaluation ${data.candidate_v2?.ok?'eligible':'denied'}.`:'';
      const v2=data.candidate_v2;const actions=v2?.ok===true&&v2.execution_authority===false?[2,v2.selected]:b.ok?[b.selected]:null;
      const r=data.reuse;const reuse=r?.ok&&r.execution_authority===false&&r.baseline&&r.candidate?` Independent retained-policy reuse: ${r.candidate.delivered}/${r.baseline.fixtures} delivered, ${((1-r.candidate.cost/r.baseline.cost)*100).toFixed(2)}% cost reduction; ${r.threshold_pass?'threshold met':'threshold not met'}.`:' No independently retained v2 policy available for reuse.';
      setSyncStatus(message+experiment+reuse);if(!retain||!actions)return;
      if(!window.confirm('Retain only independently verified synthetic relay evidence? Production routing remains unchanged.'))return;
      const result=await apiFetch<{ok:boolean;reason?:string}>('/api/self/simulation-learning',{method:'POST',body:JSON.stringify({summary:{game:'VOYAGER',rounds:1,clears:0,best:0,level:1},actions,consent:true}),headers:{'X-Sarah-Simulation-Consent':'retain-v1'},cache:'no-store',redirect:'error',timeoutMs:60000});setSyncStatus(message+experiment+' '+(result.ok?'Governed retention verified.':`Not retained: ${result.reason??'governance denied'}.`));
    }catch(e){setSyncStatus(e instanceof Error?e.message:'Routing benchmark unavailable');}finally{setSyncBusy(false);}
  }
  function localBody(){try{const u=new URL(getApiBase(),window.location.href);return u.origin===window.location.origin&&['127.0.0.1','localhost','[::1]'].includes(u.hostname)&&u.pathname==='/'&&!u.username&&!u.password;}catch{return false;}}
  async function syncSynapes(retain:boolean){
    if(syncBusy||!localBody()){setSyncStatus('Requires the same-origin local backend.');return;}
    if(retain&&!window.confirm('Independently evaluate the current Tic-Tac-Toe policy and retain only verified improvements in local synapses.db? No model training or general execution authority.'))return;
    setSyncBusy(true);
    try{
      const status=await apiFetch<{ok:boolean;fixtures:unknown;knowledge:{ok:boolean;records:unknown}}>('/api/self/simulation-learning',{cache:'no-store',redirect:'error',timeoutMs:15000});
      if(status.ok!==true)throw Error('Learning service unavailable');
      if(!retain){if(status.knowledge?.ok!==true||!useVerifiedSimulationKnowledge(status.knowledge.records))throw Error('Verified dataset unavailable or invalid');setSyncStatus(`Loaded ${verifiedSimulationCount()} verified positions for this session.`);return;}
      const candidate=buildSimulationTttCandidate(status.fixtures,settings.themeSceneRememberLearning?window.localStorage:undefined);
      if(!candidate){setSyncStatus('No trained Tic-Tac-Toe policy available. Run the WarGames theme first.');return;}
      const result=await apiFetch<{ok:boolean;reason?:string;decision?:string;benchmark?:{candidate:number;baseline:number;fixtures:number};verification?:{new_records:number;records:number}}>('/api/self/simulation-learning',{method:'POST',body:JSON.stringify(candidate),headers:{'X-Sarah-Simulation-Consent':'retain-v1'},cache:'no-store',redirect:'error',timeoutMs:60000});
      if(result.ok!==true){setSyncStatus(`Not retained: ${result.reason??result.decision??'governance denied or no improvement'}.`);return;}
      setSyncStatus(`Verified ${result.verification?.records??0} strategies; ${result.verification?.new_records??0} new records. Load verified strategies to use them.`);
    }catch(e){setSyncStatus(e instanceof Error?e.message:'Learning unavailable; no success confirmed.');}finally{setSyncBusy(false);}
  }

  async function retainOcr(){
    if(syncBusy||!localBody())return;
    if(!window.confirm('Benchmark the trained synthetic letter weights independently and retain only an eligible candidate in local Synapes? No camera OCR, speech training, or intent-weight changes.'))return;
    setSyncBusy(true);try{
      const candidate=buildSimulationOcrCandidate(settings.themeSceneRememberLearning?window.localStorage:undefined);
      if(!candidate){setSyncStatus('Complete at least four OCR laboratory rounds first.');return;}
      const result=await apiFetch<{ok:boolean;reason?:string;benchmark?:{candidate:number;fixtures:number;clean_template:number};verification?:{new_records:number}}>('/api/self/simulation-learning',{method:'POST',body:JSON.stringify(candidate),headers:{'X-Sarah-Simulation-Consent':'retain-v1'},cache:'no-store',redirect:'error',timeoutMs:60000});
      const b=result.benchmark;setSyncStatus(`${result.ok?'OCR weights verified and retained':'OCR candidate not retained: '+(result.reason??'denied')}${b?' — '+b.candidate+'/'+b.fixtures+' independent samples; clean template '+b.clean_template:''}.`);
    }catch(e){setSyncStatus(e instanceof Error?e.message:'OCR evaluation unavailable.');}finally{setSyncBusy(false);}
  }
  return (
    <section className="rounded-lg border border-border bg-background/40 p-3 space-y-3" aria-label="Theme background">
      <label className="flex items-start gap-3 text-sm font-medium cursor-pointer">
        <input type="checkbox" className="mt-0.5 h-4 w-4 accent-primary" checked={enabled} disabled={!scene}
          onChange={e => update({ themeWallpaperOverride: e.target.checked, ...(e.target.checked && (settings.themeSceneSeed === undefined || settings.themeSceneSeed === 314159) ? { themeSceneSeed: createSceneSeed() } : {}) })} />
        <span>Override my wallpaper with the theme background
          <span className="block text-xs font-normal text-muted-foreground mt-1">{scene ? SCENE_NAMES[scene] : 'This custom theme has no built-in scene.'}. Your original wallpaper is kept.</span>
        </span>
      </label>
      <section className="space-y-2 rounded border border-border p-2" aria-label="World Matrix runtime">
        <strong className="text-sm">World Matrix background simulation</strong>
        <p className="text-xs text-muted-foreground">Observed civic tick {worldRuntime.summary.civilizationTicks} · {worldRuntime.summary.civilizationPopulation} citizens · {settings.themeSceneRememberLearning!==false?worldRuntime.checkpoint.replace(/_/g,' '):'session only'}</p>
        <label className="flex items-start gap-3 text-sm cursor-pointer"><input type="checkbox" checked={settings.lightWorldRunning!==false} onChange={e=>update({lightWorldRunning:e.target.checked})}/><span>Run civilization while SarahMemory is open<span className="block text-xs text-muted-foreground">Independent of wallpaper, graphics, VR windows and optional theme practice. One civic tick every second when scheduled (five minutes per World day, forty minutes per citizen year). Explicit sleep, pause and battery policy still apply; browser suspension may delay it.</span></span></label>
        <label className="flex items-start gap-3 text-sm cursor-pointer"><input type="checkbox" checked={settings.themeSceneRememberLearning!==false} onChange={e=>update({themeSceneRememberLearning:e.target.checked})}/><span>Remember simulation strategies and civilization state on this device<span className="block text-xs text-muted-foreground">Overwrite one bounded checkpoint every 15 seconds when changed and on orderly exit. Turning retention off does not erase the existing checkpoint. Use the same browser profile and address.</span></span></label>
        <label className="flex items-center gap-3 text-sm"><input type="checkbox" checked={settings.themeScenePauseOnBattery!==false} onChange={e=>update({themeScenePauseOnBattery:e.target.checked})}/> Pause simulation and wallpaper on battery when supported</label>
      </section>
      {scene==="light" && <div className="space-y-2 rounded border border-border p-2">
        <strong className="text-sm">Light World sound and music</strong>
        <label className="flex items-center gap-2 min-h-10 text-sm"><input type="checkbox" className="h-5 w-5" checked={settings.lightThemeMusicEnabled!==false} onChange={e=>update({lightThemeMusicEnabled:e.target.checked})}/> Play Light Theme music</label>
        <label className="flex items-center gap-2 min-h-10 text-sm"><input type="checkbox" className="h-5 w-5" checked={settings.worldAmbientEnabled!==false} onChange={e=>update({worldAmbientEnabled:e.target.checked})}/> Play Light Theme sound effects</label>
        <WorldMusicControls surface="light"/>
        <label className="flex flex-wrap items-center gap-2 min-h-10 text-sm">Music volume <input type="range" min="0" max="100" step="5" className="min-w-0 flex-1" value={settings.worldMusicVolume??65} onChange={e=>update({worldMusicVolume:Number(e.target.value)})}/> {settings.worldMusicVolume??65}%</label>
        <p className="text-xs text-muted-foreground">Preferences are retained on this device. Music and effects are independent; neither switch stops the civilization. In 3D World, the World audio preferences take precedence.</p>
      </div>}
      {enabled && <>
        <label className="flex items-center gap-3 text-sm cursor-pointer">
          <input type="checkbox" className="h-4 w-4 accent-primary" checked={settings.themeSceneAnimated !== false}
            onChange={e => update({ themeSceneAnimated: e.target.checked })} /> Animate background
        </label>
        <label className="flex items-start gap-3 text-sm cursor-pointer">
          <input type="checkbox" className="mt-0.5 h-4 w-4 accent-primary" checked={settings.themeSceneLearning === true}
            onChange={e => update({ themeSceneLearning: e.target.checked, ...(e.target.checked && settings.themeSceneRememberLearning === undefined ? {themeSceneRememberLearning:true}: {}) })} />
          <span>Let theme simulations learn and practice
            <span className="block text-xs text-muted-foreground">Optional games, navigation, weather and pattern practice continue in RAM even when the wallpaper is disabled. World civilization runs separately controlled by the World Matrix runtime. Sleep, World pause, hidden tabs and the battery policy pause optional practice. No automatic database or core-model updates.</span>
          </span>
        </label>
        {scene==='hacktheplanet'&&<section className="rounded border border-border p-2 text-xs space-y-2"><strong>Hack the Planet V2 · station queue</strong><p>13 closed research exercises. Choose the next assignment or let the station rotate randomly. The active puzzle cannot be skipped. {htpSnapshot.summary.eligible}/36 distinct local public integrity fixtures recorded. Load AgentX coverage between retention batches. Standardized PQC provider checks are separate from these simulations.</p><div className="grid grid-cols-1 sm:grid-cols-2 gap-2">{htpSnapshot.slots.map(q=><label key={q.station} className="block min-w-0 rounded border border-border p-2"><span className="block font-medium">Station {q.station+1} · {q.name}</span><span className="block text-muted-foreground">Round {q.round+1} · {q.solved} verified</span><select aria-label={`Next cryptology assignment for station ${q.station+1}`} className="w-full min-h-10 rounded border border-border bg-background text-foreground" disabled={!htpSnapshot.summary.enabled||settings.themeSceneLearning!==true} value={q.next??''} onChange={e=>{const v=e.target.value;const ok=queueHtpAlgorithm(q.station,v===''?null:Number(v));setSyncStatus(ok?'Queued for after verified completion.':'No active research bank.');setHtpSnapshot(getHtpSnapshot());}}><option value="">Random after verification</option>{HTP_CATALOG.map((name,i)=><option key={i} value={i}>{name}</option>)}</select></label>)}</div><div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" disabled={settings.themeSceneLearning!==true} onClick={()=>setSyncStatus(`Retried ${retryBlockedHtp()} blocked stations; original puzzles retained.`)}>Retry blocked stations</Button><Button size="sm" variant="outline" disabled={syncBusy||!localBody()||settings.themeSceneLearning!==true} onClick={()=>void themeEvidence('htp',true)}>Evaluate &amp; retain integrity evidence</Button><Button size="sm" variant="outline" disabled={syncBusy||!localBody()} onClick={()=>void themeEvidence('htp',false)}>Read AgentX coverage</Button><Button size="sm" variant="outline" disabled={syncBusy||!localBody()} onClick={()=>void testPqcProviders()}>Test PQC providers</Button></div><p role="status">{syncStatus}</p></section>}
        {scene==='dark'&&<section className="rounded border border-border p-2 text-xs space-y-2"><strong>Pathfinder · independent synthetic relay benchmark</strong><p>Compares fixed priority and bounded adaptive routing on identical synthetic fixtures. No live network traffic or endpoint changes.</p><div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" disabled={syncBusy||!localBody()} onClick={()=>void benchmarkPathfinder()}>Run independent benchmark</Button><Button size="sm" variant="outline" disabled={syncBusy||!localBody()||settings.themeSceneLearning!==true} onClick={()=>void benchmarkPathfinder(true)}>Evaluate &amp; retain if eligible</Button></div><p role="status">{syncStatus}</p></section>}
        {scene==='matrix'&&<section className="rounded border border-border p-2 text-xs space-y-2"><strong>Matrix Rain · glyph emergence and recognition</strong><p>Procedural citizens, city structures, faces and Sarah's bundled avatar image emerge from code. The shared curriculum learns synthetic raster letters and numerical patterns; these are not real face identification results.</p><div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" disabled={syncBusy||!localBody()||settings.themeSceneLearning!==true} onClick={()=>void themeEvidence('ocr',true)}>Evaluate &amp; retain glyph learning</Button><Button size="sm" variant="outline" disabled={syncBusy||!localBody()} onClick={()=>void themeEvidence('ocr',false)}>Load verified glyph reader</Button><Button size="sm" variant="outline" onClick={()=>{clearVerifiedMatrixOcr();setSyncStatus('Session glyph advice cleared; database unchanged.');}}>Clear glyph advice</Button></div><p role="status">{syncStatus}</p></section>}
        <div className="rounded border border-border p-2 space-y-2 text-xs">
          <strong>Governed Synapes learning (Tic-Tac-Toe and synthetic OCR)</strong>
          <p>Independent minimax and synthetic OCR benchmarks; only eligible scoped candidates can enter local Synapes. No automatic general model training. Requires local-only mode, NEOSKYMATRIX and existing governance approvals.</p>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" variant="outline" disabled={syncBusy||!localBody()||settings.themeSceneLearning!==true} onClick={()=>void syncSynapes(true)}>Evaluate and retain</Button>
            <Button size="sm" variant="outline" disabled={syncBusy||!localBody()||settings.themeSceneLearning!==true} onClick={()=>void retainOcr()}>Evaluate and retain OCR weights</Button>
            <Button size="sm" variant="outline" disabled={syncBusy||!localBody()} onClick={()=>void syncSynapes(false)}>Load verified strategies</Button>
            <Button size="sm" variant="outline" disabled={syncBusy} onClick={()=>{clearVerifiedSimulationKnowledge();setSyncStatus('Session advice cleared; database unchanged.');}}>Clear session advice</Button>
          </div><p role="status">{syncStatus}</p>
        </div>
        {settings.themeSceneLearning !== true && <Button variant="outline" size="sm" onClick={() => { if(window.confirm('Permanently erase saved theme learning on this browser?')) { if(!forgetThemeLearning(window.localStorage)) window.alert('Could not erase saved learning.'); } }}>Erase saved theme learning</Button>}
        {<label className="flex items-start gap-3 text-sm cursor-pointer"><input type="checkbox" checked={settings.themeSceneLiveActivity === true} onChange={e=>update({themeSceneLiveActivity:e.target.checked})} /><span>Use live local cognitive activity and CORE mathematics<span className="block text-xs text-muted-foreground">Read-only status and mathematical exploration pacing, one request every two seconds while visible. SKYNET also observes the active World scene locally. No database scans or model activation. Only the same-origin local backend is supported.</span></span></label>}
        {scene === 'hal2000' && <p className="text-xs text-muted-foreground">Use the desktop HAL console to opt into camera, microphone level or local Vision analysis for this session. The backend may cache the last image.</p>}
        {scene!=="light" && <label className="flex items-center gap-3 text-sm cursor-pointer">
          <input type="checkbox" className="h-4 w-4 accent-primary" checked={settings.themeSceneSound === true}
            onChange={e => update({themeSceneSound:e.target.checked})} /> Wallpaper sound effects and scene voices
        </label>}
        {(scene==="light"?settings.worldAmbientEnabled!==false:settings.themeSceneSound === true) && <div className="space-y-1 text-xs text-muted-foreground">
          <label className="flex items-center gap-2">Wallpaper volume <input type="range" min="0" max="100" step="5" value={settings.themeSceneVolume ?? 35} onChange={e=>update({themeSceneVolume:Number(e.target.value)})} /> {settings.themeSceneVolume ?? 35}%</label>
          <p>After enabling, click anywhere in the workstation to unlock audio if your browser requires it. Scene voices are fictional, not live SarahMemory responses.</p>
        </div>}
        <div className="flex flex-wrap items-center gap-2">
          <Button type="button" variant="outline" size="sm" onClick={() => update({ themeSceneSeed: createSceneSeed() })}>Randomize scene</Button>
          <span className="text-xs text-muted-foreground">Changes apply immediately and stay on this device.</span>
        </div>
        <details className="text-sm space-y-3">
          <summary className="cursor-pointer text-muted-foreground">Motion and performance options</summary>
          <label className="flex flex-wrap items-center justify-between gap-2">Animation detail
            <select className="rounded-md border border-border bg-secondary px-2 py-1" value={sceneIntensity(settings.themeSceneIntensity)}
              onChange={e => update({ themeSceneIntensity: sceneIntensity(e.target.value) })}>
              <option value="low">Low / 12 FPS cap</option><option value="medium">Medium / 24 FPS cap</option><option value="high">High / 30 FPS cap</option>
            </select>
          </label>
          <label className="flex items-center gap-3"><input type="checkbox" className="h-4 w-4 accent-primary" checked={settings.themeSceneReduceMotion === true} onChange={e => update({ themeSceneReduceMotion: e.target.checked })} /> Reduce motion (still image)</label>
          <label className="flex items-center gap-3"><input type="checkbox" className="h-4 w-4 accent-primary" checked={settings.themeScenePauseCovered !== false} onChange={e => update({ themeScenePauseCovered: e.target.checked })} /> Pause behind maximized windows</label>
          <p className="text-xs text-muted-foreground">Always respects your system's reduced-motion preference. Animation pauses in hidden tabs and slows down if rendering becomes expensive.</p>
        </details>
      </>}
    </section>
  );
}
