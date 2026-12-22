import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const src=readFileSync(new URL('../src/lib/themeScenes.ts',import.meta.url),'utf8');
const out=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});assert.equal(out.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
const m=await importTranspiled(out.outputText);
const bank=m.createThemeLearningSession();
for(let i=0;i<4;i++){
 const game=m.createLanguageGame(m.LANGUAGE_GAME_NAMES[i],137+i,bank.languageBanks[i],bank.languageRecords[i],bank.ocr,bank.vocabulary);let results={};
 for(let round=0;round<40;round++){let steps=0;while(!game.ended&&steps++<601)game.step();assert(game.ended);assert.notEqual(game.status,'REFEREE STOP');assert(game.view.cells.length<=256);results[game.status]=(results[game.status]??0)+1;if(round<39)game.step();}
 assert.equal(game.record.rounds,40);console.log(game.id,game.record,results);
}
assert(bank.ocr.trials===1040);assert(bank.ocr.correct>850);assert(bank.vocabulary.filter(n=>n>0).length>=30);
m.publishThemeLearning(bank);const candidate=m.buildSimulationOcrCandidate();assert(candidate);if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(candidate));
const map=new Map(),store={getItem:k=>map.get(k)??null,setItem:(k,v)=>map.set(k,v),removeItem:k=>map.delete(k)};
for(let i=0;i<2000;i++)m.stepCivilization(bank.civilization);assert(m.saveThemeLearning(bank,store));const raw=map.get(m.THEME_LEARNING_KEY);assert(raw.length<=m.THEME_LEARNING_MAX_CHARS);console.log("Checkpoint legacy 250000 character target:",raw.length<=250000?"PASS":"EXCEEDED; current source cap enforced");const restored=m.loadThemeLearning(store);assert(restored);assert.deepEqual(restored.ocr.checkpoint(),bank.ocr.checkpoint());assert.deepEqual(restored.vocabulary,bank.vocabulary);assert.deepEqual(restored.languageRecords,bank.languageRecords);console.log('checkpoint',raw.length,'OCR',bank.ocr.correct,bank.ocr.trials,'words',m.getThemePracticeWords().length);
const old=JSON.parse(raw);for(const k of ['languageBanks','languageRecords','ocr','vocabulary'])delete old.games[k];map.set(m.THEME_LEARNING_KEY,JSON.stringify(old));assert.equal(m.loadThemeLearning(store).ocr.trials,0);const bad=JSON.parse(raw);bad.games.ocr.w='a';map.set(m.THEME_LEARNING_KEY,JSON.stringify(bad));assert.equal(m.loadThemeLearning(store),undefined);
const {Canvas}=require('skia-canvas');const canvas=new Canvas(800,450),ctx=canvas.getContext('2d');const before=JSON.stringify(bank.civilization),weather=bank.weather.observations;const draw=m.createAvatarWorldScene(ctx,800,450,314159);for(let i=0;i<30;i++)draw(i*.7,.1);assert.equal(JSON.stringify(bank.civilization),before);assert.equal(bank.weather.observations,weather);if(process.env.SM_R13_PREVIEW)writeFileSync(process.env.SM_R13_PREVIEW+'/R13_Avatar_World.png',await canvas.toBuffer('png'));console.log('read-only avatar world PASS');
const seen=new Set(),grad={addColorStop(){}};const mock=new Proxy({}, {get(o,k){if(k==='createLinearGradient'||k==='createRadialGradient')return ()=>grad;if(k==='fillText')return v=>{for(const name of m.LANGUAGE_GAME_NAMES)if(String(v).startsWith(name+' / L'))seen.add(name);};return o[k]??(()=>{});},set(o,k,v){o[k]=v;return true;}});const scene=m.createScene(mock,'wargames',1440,810,123,'low');for(let i=0;i<50000&&seen.size<4;i++)scene(i*.65,.65);assert.equal(seen.size,4);console.log('all language rotation titles',Array.from(seen));
