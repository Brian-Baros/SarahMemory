import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const source=readFileSync(new URL('../src/lib/themeScenes.ts',import.meta.url),'utf8');
const out=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});
assert.equal(out.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
const m=await importTranspiled(out.outputText);
const bank=m.createThemeLearningSession();
const store=new Map(),storage={getItem:k=>store.get(k)??null,setItem:(k,v)=>store.set(k,v),removeItem:k=>store.delete(k)};
// Seed only by measured updates to test visual progression and checkpoint migration.
for(let i=0;i<400;i++){bank.riders[0].observe(i%5,i%2?1:-1);bank.weather.observe(i%4,i%3?1:-1);bank.creative.observe(i%4,i%2?1:-1);}
assert.equal(m.themeLearningSummary(bank).total,1200);
assert(m.saveThemeLearning(bank,storage));const raw=store.get(m.THEME_LEARNING_KEY);assert(raw.length<=m.THEME_LEARNING_MAX_CHARS);
const loaded=m.loadThemeLearning(storage);assert(loaded);assert.deepEqual(loaded.weather.checkpoint(),bank.weather.checkpoint());assert.deepEqual(loaded.creative.checkpoint(),bank.creative.checkpoint());
const old=JSON.parse(raw);delete old.games.weather;delete old.games.creative;store.set(m.THEME_LEARNING_KEY,JSON.stringify(old));assert.equal(m.loadThemeLearning(storage).weather.observations,0);
m.publishThemeLearning(bank);assert.equal(m.getThemeLearningSummary().total,1200);m.publishThemeLearning();assert.equal(m.getThemeLearningSummary().total,0);
m.setThemeCognitiveActivity({organs:{Neuron:true},neuronRunning:true,neuronQueue:2,neuronInFlight:1,synapesRunning:null,receivedAt:Date.now()-30000});assert.equal(m.getThemeCognitiveActivity(),undefined);
m.setThemeCognitiveActivity({organs:{Neuron:true},neuronRunning:true,neuronQueue:2,neuronInFlight:1,synapesRunning:null,receivedAt:Date.now()});assert.equal(m.getThemeCognitiveActivity().neuronQueue,2);m.setThemeCognitiveActivity();assert.equal(m.getThemeCognitiveActivity(),undefined);
console.log('PASS: compact learning summary, R6 migration, snapshot freshness; checkpoint',raw.length,'characters');
// Optional development-only native Canvas dependency, not a runtime dependency.
let Canvas;try{({Canvas}=require('skia-canvas'));}catch{console.log('SKIP: optional Skia Canvas not installed');process.exit(0);}
let rendered=0;for(const id of Object.keys(m.SCENE_NAMES))for(const intensity of ['low','medium','high']){
 const canvas=new Canvas(800,450),ctx=canvas.getContext('2d'),learning=m.createThemeLearningSession(),draw=m.createScene(ctx,id,800,450,42,intensity,undefined,learning);
 const times=id==='tron'?[0,1,33,65,97,129,161]:id==='matrix'?[0,1,15,29,43,57]:id==='light'?[0,6,12,18,24,30]:[0,1,18,35];
 for(const t of times){draw(t,.1);for(let j=0;j<3;j++)draw(t+(j+1)*.1,.1);const pixels=ctx.getImageData(0,0,800,450).data;assert(pixels.some((x,i)=>i%4!==3&&x!==0));}
 if(id==='matrix')assert(learning.pattern.observations>0);if(id==='light')assert(learning.weather.observations>0);if(id==='vibrant')assert(learning.creative.observations>0);
 // R8 rotates only after an episode ends; discontinuous sample timestamps do not drive every arcade branch.
 if(id==='tron')assert(learning.riders.some(x=>x.observations>0));rendered++;
}
console.log('PASS:',rendered,'Canvas scene/intensity combinations (sampled frames; R8 rotation is checked separately)');
