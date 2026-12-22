import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const src=readFileSync(new URL('../src/lib/themeScenes.ts',import.meta.url),'utf8');
const out=ts.transpileModule(src+'\nexport {ARCADE_REGIONS};',{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});
assert.equal(out.diagnostics.filter(d=>d.category===ts.DiagnosticCategory.Error).length,0);
const m=await importTranspiled(out.outputText);
function inside(p,poly){let hit=false;for(let i=0,j=poly.length-1;i<poly.length;j=i++){const [x,y]=poly[i],[a,b]=poly[j];if((y>p.y)!==(b>p.y)&&p.x<(a-x)*(p.y-y)/(b-y)+x)hit=!hit;}return hit;}
const world=m.createFictionalWorld(12),pairs=new Set();
for(let i=0;i<1200;i++){world.step();pairs.add(world.names.join(':'));assert.notEqual(world.pair[0],world.pair[1]);world.sites.forEach((p,j)=>assert(inside(p,m.ARCADE_REGIONS[world.pair[j]]),`site outside region ${world.pair[j]}`));}
assert.equal(world.scores.reduce((a,b)=>a+b,0),world.rounds);assert.equal(world.nationWins.reduce((a,b)=>a+b,0),world.rounds-world.scores[2]);assert(pairs.size>10);
const experience=[0,100,1000,10000,100000,1e9],intervals=experience.map(m.worldAnimationInterval);assert.equal(intervals[0],.8);assert.equal(intervals.at(-1),.24);assert(intervals.every((v,i)=>i===0||v<=intervals[i-1]));assert.equal(m.worldAnimationInterval(NaN),.8);
console.log(JSON.stringify({rounds:world.rounds,pairings:pairs.size,siteChecks:2400,experience,intervals}));
const bank=m.createThemeLearningSession();for(let i=0;i<1000;i++)bank.maze.observe(i%6,1);
const data=new Map(),storage={getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,v),removeItem:k=>data.delete(k)};assert(m.saveThemeLearning(bank,storage));const restored=m.loadThemeLearning(storage);assert(restored);assert.equal(m.worldAnimationInterval(m.themeLearningSummary(restored).warGames),m.worldAnimationInterval(1000));
let Canvas;try{({Canvas}=require('skia-canvas'));}catch{console.log('SKIP optional Canvas');process.exit(0);}
const canvas=new Canvas(1440,810),ctx=canvas.getContext('2d'),draw=m.createScene(ctx,'wargames',1440,810,42,'medium',undefined,restored);
for(let i=0;i<35;i++)draw(i*.1,.1);
assert(ctx.getImageData(970,530,400,230).data.some((v,i)=>i%4!==3&&v));
if(process.env.SM_R10_PREVIEW)writeFileSync(`${process.env.SM_R10_PREVIEW}/R10_WarGames.png`,await canvas.toBuffer('png'));
console.log('PASS: world Canvas, retained experience pacing and region containment');
