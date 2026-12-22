import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const src=readFileSync(new URL('../src/lib/themeScenes.ts',import.meta.url),'utf8');
const out=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});
assert.equal(out.diagnostics.filter(d=>d.category===ts.DiagnosticCategory.Error).length,0);
const m=await importTranspiled(out.outputText);
const bank=m.createThemeLearningSession(),pair=m.createThemeLearningSession();
for(const b of [bank,pair])for(let i=0;i<1600;i++)b.pacman.observe(i%4,1);
const a=m.createPacGame(529,bank.pacman,bank.riders,bank.pacProgress,bank.gridBugs),b=m.createPacGame(529,pair.pacman,pair.riders,pair.pacProgress,pair.gridBugs);
assert.equal(a.ghosts.length,5);assert.equal(new Set(a.bugAgents.map(x=>x.speed)).size,5);assert.equal(new Set(a.bugAgents.map(x=>x.skill)).size,5);
let asyncTicks=0,moveTicks=0,allTicks=0;
for(let i=0;i<8000;i++){
 const before=a.ghosts.slice(),games=a.games,wasEnded=a.ended;
 a.step();b.step();assert.deepEqual(a.ghosts,b.ghosts);assert.deepEqual(a.bugAgents,b.bugAgents);assert.equal(a.pos,b.pos);
 assert.equal(new Set(a.ghosts).size,a.ghosts.length);assert(a.ghosts.every(p=>!a.walls[p]));
 if(!wasEnded&&games===a.games){const moved=a.ghosts.filter((p,j)=>p!==before[j]).length;if(moved){moveTicks++;if(moved<a.ghosts.length)asyncTicks++;else allTicks++;}}
}
assert(a.games>0);assert(asyncTicks>100&&asyncTicks>allTicks);assert(bank.gridBugs.every(x=>x.observations>0));
assert.equal(m.createPacGame(529,bank.pacman).bugAgents.length,0);
const storageMap=new Map(),storage={getItem:k=>storageMap.get(k)??null,setItem:(k,v)=>storageMap.set(k,v),removeItem:k=>storageMap.delete(k)};
assert(m.saveThemeLearning(bank,storage));const raw=storageMap.get(m.THEME_LEARNING_KEY);assert(raw.length<=m.THEME_LEARNING_MAX_CHARS);const restored=m.loadThemeLearning(storage);assert(restored);assert.deepEqual(restored.gridBugs.map(x=>x.checkpoint()),bank.gridBugs.map(x=>x.checkpoint()));
const legacy=JSON.parse(raw);delete legacy.games.gridBugs;storageMap.set(m.THEME_LEARNING_KEY,JSON.stringify(legacy));const migrated=m.loadThemeLearning(storage);assert(migrated&&migrated.gridBugs.every(x=>x.observations===0));assert.deepEqual(migrated.pacman.checkpoint(),bank.pacman.checkpoint());
console.log(JSON.stringify({pairedSteps:8000,games:a.games,moveTicks,asyncTicks,allTicks,agents:a.bugAgents.map(({name,totalMoves,catches,speed,skill})=>({name,totalMoves,catches,speed,skill})),observations:bank.gridBugs.map(x=>x.observations),checkpointChars:raw.length,legacyMigration:true}));
// Observe actual drawing instructions: ambient motion changes even with idle counters,
// but the distinctive measured gold pulse color cannot appear until a real delta arrives.
const calls=[],gradient={addColorStop(){}};const mock=new Proxy({}, {get(o,k){if(k==='createLinearGradient'||k==='createRadialGradient')return ()=>gradient;if(k==='arc')return (...args)=>calls.push(['arc',o.fillStyle,...args]);if(k==='fillText')return (...args)=>calls.push(['text',...args]);return o[k]??(()=>{});},set(o,k,v){o[k]=v;return true;}});
const now=Date.now(),base={organs:{Neuron:true},neuronRunning:true,neuronQueue:0,neuronInFlight:0,synapesRunning:true,activityEpoch:'test',receivedAt:now,circuits:{AdvCU:{calls:10,active:0,lastMs:3}},memoryOps:{'QA reads':4},sampleCommits:7};
const sky=m.createScene(mock,'skynet',1000,600,77,'medium',undefined,bank);const frame=(t)=>{calls.length=0;sky(t,.1);return calls.slice();};
m.setThemeCognitiveActivity(base);const f0=frame(0),f1=frame(1);assert.notDeepEqual(f0.filter(x=>x[0]==='arc'),f1.filter(x=>x[0]==='arc'));const gold=f=>f.filter(x=>x[0]==='arc'&&x[1]==='#fff1b5').length;assert.equal(gold(f0),0);assert.equal(gold(f1),0);
m.setThemeCognitiveActivity({...base,receivedAt:now+2000,circuits:{AdvCU:{calls:16,active:0,lastMs:4}}});assert(gold(frame(2))>0);assert.equal(gold(frame(5)),0);m.setThemeCognitiveActivity({...base,receivedAt:now+4000,activityEpoch:'restart'});assert.equal(gold(frame(6)),0);m.setThemeCognitiveActivity();assert.equal(gold(frame(7)),0);
console.log('PASS: ambient movement during idle, measured firing on actual delta, pulse expiration, restart and unavailable telemetry');
let Canvas;try{({Canvas}=require('skia-canvas'));}catch{console.log('SKIP optional Canvas');process.exit(0);}
const canvas=new Canvas(1440,810),c=canvas.getContext('2d');const draw=m.createScene(c,'skynet',1440,810,77,'high',undefined,bank);m.setThemeCognitiveActivity(base);draw(0,.1);draw(1,.1);if(process.env.SM_R10_PREVIEW)writeFileSync(`${process.env.SM_R10_PREVIEW}/R10_SKYNET_idle.png`,await canvas.toBuffer('png'));m.setThemeCognitiveActivity({...base,receivedAt:now+2000,circuits:{AdvCU:{calls:16,active:1,lastMs:4}},memoryOps:{'QA reads':8},sampleCommits:9});draw(2,.1);draw(2.7,.1);if(process.env.SM_R10_PREVIEW)writeFileSync(`${process.env.SM_R10_PREVIEW}/R10_SKYNET_active.png`,await canvas.toBuffer('png'));m.setThemeCognitiveActivity();
console.log('PASS: actual SKYNET Canvas rendering');
