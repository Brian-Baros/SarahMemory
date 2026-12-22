import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { performance } from 'node:perf_hooks';
const require=createRequire(import.meta.url), ts=require('typescript');
const src=readFileSync(new URL('../src/lib/avatarEmbodiment.ts',import.meta.url),'utf8');
const out=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});
assert.equal(out.diagnostics.filter(d=>d.category===ts.DiagnosticCategory.Error).length,0);
const {actorGroundStepClear:f}=await importTranspiled(out.outputText);
const a={x:0,z:0};
const cases=[
 [1,0,[a],true],[1,0,[{x:.5,z:0}],false],[3,0,[{x:1.5,z:0}],false],
 [1,0,[{x:.5,z:.36}],true],[1,0,[{x:.5,z:.35}],false],[-1,0,[{x:.1,z:0}],true],
 [1,0,[{x:.1,z:0}],false],[1,0,[{x:0,z:0}],true],[NaN,0,[],false],
 [0,0,[a],true],[1,1,[{x:.5,z:.5}],false],[1,0,[{x:2,z:0}],true],[1,0,[{x:1,z:.1}],false]
];
for(const [x,z,actors,expected] of cases)assert.equal(f(a,x,z,actors),expected);
assert.equal(f(a,1,0,[],-1),false);
console.log('PASS',cases.length+1,'collision cases');
const actors=new Map(Array.from({length:49},(_,i)=>[i,{x:(i%7)*1.2,z:Math.floor(i/7)*1.2}]));
let result=0;
function run(guard){const start=performance.now();for(const p of actors.values()){if(!guard||f(p,p.x+.0275,p.z,actors.values()))result++}return performance.now()-start}
for(let i=0;i<5000;i++){run(false);run(true)}
const base=[],after=[];
for(let i=0;i<10000;i++){base.push(run(false));after.push(run(true))}
function stats(x){x.sort((a,b)=>a-b);return [0.5,.95,.99].map(q=>+x[Math.floor(q*x.length)].toFixed(5))}
assert.equal(result,1470000);
console.log(JSON.stringify({actors:49,trials:10000,units:'ms per 49-actor batch (CPU microbenchmark only)',baseline:stats(base),guarded:stats(after),result}));
