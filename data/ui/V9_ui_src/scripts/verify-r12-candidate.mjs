import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const code=ts.transpileModule(readFileSync(new URL('../src/lib/themeScenes.ts',import.meta.url),'utf8'),{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const m=await importTranspiled(code);
const fixtures=JSON.parse(readFileSync(process.argv[2],'utf8'));
const bank=m.createThemeLearningSession();let seed=42;const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
m.publishThemeLearning(bank);assert.equal(m.buildSimulationTttCandidate(fixtures),undefined);
for(let i=0;i<50000;i++)bank.ticTacToe.practice(random);
const before=m.buildSimulationTttCandidate(fixtures);assert(before);assert.equal(before.summary.rounds,50000);assert.equal(before.actions.length,10);
const map=new Map(),storage={getItem:k=>map.get(k)??null,setItem:(k,v)=>map.set(k,v),removeItem:k=>map.delete(k)};
assert(m.saveThemeLearning(bank,storage));m.publishThemeLearning(undefined);
const restored=m.buildSimulationTttCandidate(fixtures,storage);assert(restored);assert.deepEqual(restored,before);
writeFileSync(process.argv[3],JSON.stringify(restored));
if(process.argv[4]){const records=JSON.parse(readFileSync(process.argv[4],'utf8'));assert(m.useVerifiedSimulationKnowledge(records));assert(m.verifiedSimulationCount()>0);for(const r of records)assert.equal(bank.ticTacToe.choose(r.board,r.turn,()=>0,1),r.action);m.publishThemeLearning(bank);assert.deepEqual(m.buildSimulationTttCandidate(fixtures),before);m.clearVerifiedSimulationKnowledge();assert.equal(m.verifiedSimulationCount(),0);assert(!m.useVerifiedSimulationKnowledge([{...records[0],execution_authority:true}]));}
console.log('PASS: 50,000 trained games, exact fixture candidate, checkpoint restore'+(process.argv[4]?', scoped advice, benchmark isolation and clearing':''));
