import {importTranspiled} from './verify-module-loader.mjs';
/** Offline deterministic tests using the existing TypeScript dev dependency. */
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import assert from 'node:assert/strict';
const require = createRequire(import.meta.url);
const ts = require('typescript');
const source = readFileSync(new URL('../src/lib/themeScenes.ts', import.meta.url), 'utf8');
const output = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext }, reportDiagnostics: true });
assert.equal(output.diagnostics.filter(d => d.category === ts.DiagnosticCategory.Error).length, 0);
const { createLightcycleArena, resolveThemeScene, canvasSize, SCENE_FPS, SCENE_NAMES } = await importTranspiled(output.outputText);
let frames=0, crashes=0, rounds=0, resets=0;
const champions=new Set();const spawnLayouts=new Set();
for(let seed=0;seed<48;seed++){
  const [cols,rows,count]=seed%3===0?[22,14,4]:seed%3===1?[76,40,6]:[100,62,8];
  const a=createLightcycleArena(cols,rows,seed,count),b=createLightcycleArena(cols,rows,seed,count);
  spawnLayouts.add(a.riders.map(r=>`${r.x},${r.y}`).join('|'));
  for(let k=0;k<1500;k++){
    const prev=a.roundsFinished,prevRound=a.round;
    a.step();b.step();frames++;
    assert.deepEqual(a.cells,b.cells);assert.deepEqual(a.riders,b.riders);assert.equal(a.winner,b.winner);
    assert.equal(a.cells.length,cols*rows);assert(a.bursts.length<=32);assert(a.roundTicks<=180);
    const live=a.riders.filter(r=>r.alive);assert.equal(new Set(live.map(r=>`${r.x},${r.y}`)).size,live.length);
    for(const r of live){assert(r.x>=0&&r.x<cols&&r.y>=0&&r.y<rows);assert(a.cells[r.y*cols+r.x]>0);}
    if(a.roundsFinished!==prev){assert.equal(a.roundsFinished,prev+1);assert(a.winner>=0&&a.winner<count);champions.add(a.winner);rounds++;}
    if(a.round!==prevRound){resets++;assert.equal(a.winner,-1);assert.equal(live.length,count);assert.equal(a.cells.filter(Boolean).length,count);}
    assert.equal(a.riders.reduce((sum,r)=>sum+r.wins,0),a.roundsFinished);
  }
  assert(a.roundsFinished>0&&a.crashes>0);crashes+=a.crashes;
}
assert.equal(spawnLayouts.size,48);assert.equal(champions.size,8);assert(resets>0);
for(const [id,expected] of Object.entries({default:'dark',Dark_Theme:'dark',Matrix_Theme:'matrix','Tron.css':'tron',HAL2000_Theme:'hal2000',Vibrant_Theme:'vibrant',Light_Theme:'light',Skynet_Theme:'skynet',WarGames_Theme:'wargames',HackThePlanet_Theme:'hacktheplanet'})) assert.equal(resolveThemeScene(id),expected);
assert.deepEqual(Object.keys(SCENE_NAMES).sort(),['dark','hacktheplanet','hal2000','light','matrix','skynet','tron','vibrant','wargames']);assert.equal(resolveThemeScene('custom'),undefined);
assert.deepEqual(canvasSize(3840,2160),{width:1440,height:810});assert.equal(SCENE_FPS.high,30);
console.log(`PASS: ${frames} paired arena steps; ${rounds} unique-winner rounds; ${resets} resets; ${crashes} collisions; ${champions.size} champion IDs; ${spawnLayouts.size} distinct initial layouts; bounded state and 9 themes.`);
