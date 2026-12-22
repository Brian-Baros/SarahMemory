import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const out=ts.transpileModule(readFileSync(new URL('../src/lib/themeScenes.ts',import.meta.url),'utf8'),{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});
assert.equal(out.diagnostics.filter(d=>d.category===ts.DiagnosticCategory.Error).length,0);
const m=await importTranspiled(out.outputText);
const bank=m.createThemeLearningSession();
const cube=m.createCubePuzzle(22,bank.cube),su=m.createSudokuPuzzle(23,bank.sudoku),te=m.createTetrisPuzzle(24,bank.tetris);
const validateSudoku=b=>{for(let i=0;i<9;i++){assert.equal(new Set(Array.from({length:9},(_,j)=>b[i*9+j])).size,9);assert.equal(new Set(Array.from({length:9},(_,j)=>b[j*9+i])).size,9);assert.equal(new Set(Array.from({length:9},(_,j)=>b[((i/3|0)*3+(j/3|0))*9+(i%3)*3+j%3])).size,9);}assert(b.every(x=>x>=1&&x<=9));};
let tetrisClears=0;for(let j=0;j<35;j++){while(!cube.ended)cube.step();assert(cube.solved());for(let a=0;a<3;a++)for(const side of [-1,1])assert.equal(new Set(cube.face(a,side)).size,1);cube.step();while(!su.ended)su.step();assert(su.success);validateSudoku(su.board);assert(su.given.every((v,i)=>!v||v===su.board[i]));su.step();for(let n=0;!te.ended&&n<100000;n++)te.step(1);assert(te.ended);assert(te.lines<=te.placed*4);assert(te.board.every(v=>v<=7));if(te.lines>=10)tetrisClears++;te.step();}assert(tetrisClears>0);console.log('cube',cube.games,'Sudoku',su.games,'Tetris',te.games,'clears',tetrisClears);
const chess=m.createChessGame(42,bank.chess);for(let i=0;i<12000;i++)chess.step();assert(chess.stats.wins[1]>0&&chess.stats.wins[2]>0);console.log('chess W/B/D',chess.stats.wins.slice(1),chess.stats.wins[0]);
for(let i=0;i<1600;i++)bank.maze.observe(i%6,1);const maze=m.createFalkenMaze(25,bank.maze,bank.riders);assert.equal(maze.level,8);assert.equal(maze.width,79);assert.equal(maze.height,57);let n=0;while(!maze.ended&&n++<maze.cells.length*3+1)maze.step();assert(maze.ended);console.log('maze',maze.width,maze.height,maze.last,maze.moves);
const store=new Map(),storage={getItem:k=>store.get(k)??null,setItem:(k,v)=>store.set(k,v),removeItem:k=>store.delete(k)};assert(m.saveThemeLearning(bank,storage));const restored=m.loadThemeLearning(storage);assert(restored);for(const key of ['cube','sudoku','tetris','maze'])assert.deepEqual(restored[key].checkpoint(),bank[key].checkpoint());assert.equal(m.createFalkenMaze(25,restored.maze).level,8);console.log('checkpoint',store.get(m.THEME_LEARNING_KEY).length,'restored levels',m.createCubePuzzle(22,restored.cube).level,m.createSudokuPuzzle(23,restored.sudoku).level,m.createTetrisPuzzle(24,restored.tetris).level);
let Canvas;try{({Canvas}=require('skia-canvas'));}catch{console.log('SKIP: optional Canvas unavailable');process.exit(0);}
const ctx=new Canvas(480,300).getContext('2d'),labels=new Set();const fill=ctx.fillText.bind(ctx);ctx.fillText=(s,...args)=>{labels.add(s);return fill(s,...args);};const draw=m.createScene(ctx,'wargames',480,300,42,'low',undefined,undefined);for(let i=0;i<1200;i++)draw(i*.6,.6);for(const s of ['RUBIK CUBE','SUDOKU','TETRIS'])assert([...labels].some(x=>x.startsWith(s)),s);console.log('all three puzzle panels rendered');
// Advance the TRON clock continuously, rather than jumping timestamps between renders.
const tronLabels=new Set(),gradient={addColorStop(){}};
const mock=new Proxy({}, {get(o,k){if(k==='fillText')return s=>tronLabels.add(String(s));if(k==='createLinearGradient'||k==='createRadialGradient')return ()=>gradient;return o[k]??(()=>{});},set(o,k,v){o[k]=v;return true;}});
const tron=m.createScene(mock,'tron',480,300,42,'low');for(let i=0;i<12000;i++)tron(i*.15,.15);
for(const title of ['LIGHTCYCLE CHAMPIONSHIP','I/O TOWER','BATTLE GRID','MCP CONE','DIGITAL DISC'])assert([...tronLabels].some(s=>s.startsWith(title)),title);console.log('all five TRON modes reached under continuous clock');
