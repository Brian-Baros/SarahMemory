import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const ts=createRequire(import.meta.url)('typescript');
const out=ts.transpileModule(readFileSync(new URL('../src/lib/themeScenes.ts',import.meta.url),'utf8'),{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});
assert.equal(out.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
const m=await importTranspiled(out.outputText);
const bank=m.createThemeLearningSession();
for(const [name,game] of [['chess',m.createChessGame(1,bank.chess)],['checkers',m.createDraughtsGame(2,bank.draughts)],['backgammon',m.createBackgammonGame(3,bank.backgammon)]]){
  let last=0;for(let i=0;i<6000;i++){game.step(.6);if(game.games!==last){assert(game.stats.last);assert(game.stats.last.moves.some(n=>n>0));assert(game.stats.last.seconds.every(Number.isFinite));assert.equal(game.stats.wins.reduce((a,b)=>a+b,0),game.games);last=game.games;}}assert(last>0);console.log(name,last,'scoreboard episodes');
}
const poker=m.createPokerGame(4,bank.poker);for(let i=0;i<600;i++){poker.step();if(poker.stage>0)for(let side=0;side<2;side++)for(let j=0;j<5;j++)assert.equal(poker.initial[side][j]===poker.hands[side][j],poker.kept[side][j]);}assert.equal(poker.wins.reduce((a,b)=>a+b,0),poker.games);console.log('draw poker',poker.games,'hands; kept/drawn identities verified');
const pong=m.createPongGame(5,bank.pong);for(let i=0;i<60000;i++){pong.step();assert(pong.x>=0&&pong.x<=1&&pong.y>=0&&pong.y<=1);assert(pong.paddles.every(x=>x>=pong.paddleHalf-1e-9&&x<=1-pong.paddleHalf+1e-9));}assert(pong.games>0);assert.equal(pong.wins.reduce((a,b)=>a+b,0),pong.games);console.log('pong',pong.games,'matches',pong.wins);
const pac=m.createPacGame(6,bank.pacman,bank.riders);for(let i=0;i<20000;i++){pac.step();assert(!pac.walls[pac.pos]);assert(pac.ghosts.every(x=>!pac.walls[x]));assert.equal(pac.pellets.reduce((a,b)=>a+b,0)+pac.score,pac.walls.filter(x=>!x).length-1);}assert(pac.games>0);console.log('maze arcade',pac.games,'episodes',pac.wins,'clears',pac.best,'best pellets');
const pattern=m.createPatternGame(7,bank.pattern);for(let i=0;i<2000;i++)pattern.step();assert(pattern.correct>1800);console.log('pattern',pattern.correct,'/',pattern.games);
const space=m.createSpaceGame(8,bank.space);for(let i=0;i<10000;i++)space.step();assert(space.games>0);assert(space.objects.length<=20);console.log('space arcade',space.games,'episodes');
assert.equal(m.blackjackTotal([12,25,7]),21);assert.equal(m.blackjackTotal([12,11,1]),14);assert.equal(m.baccaratTotal([12,11,6]),9);
const bj=m.createBlackjackGame(9,bank.blackjack),ba=m.createBaccaratGame(10,bank.baccarat),he=m.createHoldemGame(11,bank.holdem);
for(let i=0;i<12000;i++){bj.step();ba.step();he.step();for(const g of [bj,ba]){const a=[...g.player,...g.dealer];assert.equal(new Set(a).size,a.length);assert(a.length<=26);assert.equal(g.wins.reduce((a,b)=>a+b,0),g.games);}assert(ba.player.length<=3&&ba.dealer.length<=3);const cards=[...he.hands.flat(),...he.community];assert.equal(new Set(cards).size,cards.length);assert([0,3,4,5].includes(he.community.length));assert.equal(he.wins.reduce((a,b)=>a+b,0),he.games);}
for(const [n,g] of [['blackjack',bj],['baccarat',ba],['holdem',he]]){assert(g.games>100);console.log(n,g.games,'hands',g.wins);}console.log('baccarat predictions',ba.correct,'/',ba.games);
assert(m.bestHoldemRank([8,9,10,11,12,13,27])>m.bestHoldemRank([12,25,38,51,0,1,2]));
const world=m.createFictionalWorld(12);for(let i=0;i<1000;i++)world.step();assert.equal(world.scores.reduce((a,b)=>a+b,0),world.rounds);assert(world.rounds>0);assert(world.damage.every(x=>x<=6));console.log('fictional rounds',world.rounds,world.scores);
const store=new Map(),storage={getItem:k=>store.get(k)??null,setItem:(k,v)=>store.set(k,v),removeItem:k=>store.delete(k)};assert(m.saveThemeLearning(bank,storage));const raw=store.get(m.THEME_LEARNING_KEY), restored=m.loadThemeLearning(storage);assert(restored);for(const key of ['pong','holdem'])assert.deepEqual(restored[key].map(x=>x.checkpoint()),bank[key].map(x=>x.checkpoint()));for(const key of ['pacman','pattern','space','blackjack','baccarat'])assert.deepEqual(restored[key].checkpoint(),bank[key].checkpoint());const old=JSON.parse(raw);for(const key of ['pong','holdem','pacman','pattern','space','blackjack','baccarat'])delete old.games[key];store.set(m.THEME_LEARNING_KEY,JSON.stringify(old));assert(m.loadThemeLearning(storage));assert.equal(m.loadThemeLearning(storage).blackjack.observations,0);assert(raw.length<=m.THEME_LEARNING_MAX_CHARS);console.log('checkpoint',raw.length,'characters; R5 compatibility PASS');
