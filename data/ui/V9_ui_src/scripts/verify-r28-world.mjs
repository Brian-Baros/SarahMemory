import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
async function load(name){const src=readFileSync(new URL('../src/lib/'+name+'.ts',import.meta.url),'utf8');const out=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});assert.equal(out.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);return importTranspiled(out.outputText);}
const a=await load('avatarEmbodiment'),m=await load('themeScenes');
const bank=m.createThemeLearningSession();for(let i=0;i<2000;i++)m.stepCivilization(bank.civilization);m.publishThemeLearning(bank);
const before=JSON.stringify(bank.civilization),snap=m.getCivilizationVisualSnapshot();assert.equal(snap.citizens.length,bank.civilization.citizens.length);assert(snap.citizens.length>0);assert.equal(snap.civicLife.people.length,snap.citizens.length);assert.equal(JSON.stringify(bank.civilization),before);snap.citizens[0].x=0;assert.equal(JSON.stringify(bank.civilization),before);
const l=a.settlementLayout(m.getCivilizationVisualSnapshot(),true);assert.equal(l.houses.length,snap.homes.reduce((n,h)=>n+Math.min(16,h),0));assert(l.blocked.has(a.cellKey(a.WORLD_GUEST)));let routes=0;
for(let x=0;x<a.WORLD_WIDTH;x++)for(let z=0;z<a.WORLD_DEPTH;z++){const path=a.planSettlementRoute(a.WORLD_SPAWN,{x,z},l.blocked);if(!path)continue;let prev=a.WORLD_SPAWN;for(const p of path){assert(!l.blocked.has(a.cellKey(p)));assert.equal(Math.abs(p.x-prev.x)+Math.abs(p.z-prev.z),1);prev=p;}assert.deepEqual(prev,{x,z});routes++;}assert(routes>=30);console.log('PASS read-only settlement snapshot, houses',l.houses.length,'walkable routes',routes);
const c=a.trainMotorTracking();assert.equal(c.weights.gain,16);assert(a.motorTrackingLoss(16,20261)<a.motorTrackingLoss(4,20261));console.log('PASS synthetic gain',c.weights.gain/20,'fresh sequence error',a.motorTrackingLoss(16,20261),'baseline',a.motorTrackingLoss(4,20261));
for(const file of process.argv.slice(2)){const b=readFileSync(file);const arr=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);console.log('PASS local GLB validator',file,a.inspectLocalAvatarGlb(arr));const invalid=arr.slice(0);new DataView(invalid).setUint32(0,0,true);assert.throws(()=>a.inspectLocalAvatarGlb(invalid));}
