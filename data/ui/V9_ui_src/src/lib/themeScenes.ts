import {WORLD_LEISURE_KINDS,isWorldLeisure,type WorldLeisureKind} from './avatarEmbodiment';
import {worldObservationChannel} from './worldFixedStep';
import {sampleRegionalWeather,sampleZoneWeather} from './worldClimate';
import {REGION,WORLD_CELL,WORLD_WIDTH,WORLD_DEPTH,createPathfinderFlight,regionObstacles,settlementLayout,REGION_SITES,regionPosition,WORLD_ZONES,regionKey,districtPlots,type PathfinderFlightSnapshot} from './avatarEmbodiment';
import {isCitizenId,WORLD_CHECKPOINT_CHAR_BUDGET,chooseTrafficApproach,createSociety,packSociety,unpackSociety,pruneSociety,recordSocietyEvidence,observeProduction,observeSettlement,closeSocietyTick,societySnapshot,packCivic,unpackCivic,copyCivic,validCivicCheckpoint,type CivicCheckpoint,type SocietyState,type SocietyEvidence} from './worldSociety';
/** Local, bounded, seeded desktop artwork. No network, device, or AI authority. */
export type ThemeSceneId = 'matrix' | 'tron' | 'dark' | 'light' | 'skynet' | 'hal2000' | 'vibrant' | 'wargames' | 'hacktheplanet';
export type SceneIntensity = 'low' | 'medium' | 'high';
export const SCENE_NAMES: Record<ThemeSceneId, string> = {
  matrix: 'Digital rain', tron: 'Digital arcade championship', dark: 'Voyager deep-space flight', light: 'Sunlit meadow',
  skynet: 'Machine network', hal2000: 'Spacecraft AI chamber', vibrant: 'Color waves', wargames: 'WarGames simulation terminal', hacktheplanet: 'Hack the Planet cryptology laboratory',
};
export function resolveThemeScene(theme: string): ThemeSceneId | undefined {
  const id = String(theme || '').trim().toLowerCase().replace(/\.css$/, '').replace(/_theme$/, '');
  if (id === 'default' || id === 'dark') return 'dark';
  if (id.replace(/[ _-]/g,'')==='hacktheplanet') return 'hacktheplanet';
  return Object.prototype.hasOwnProperty.call(SCENE_NAMES, id) ? id as ThemeSceneId : undefined;
}
export function sceneIntensity(value: unknown): SceneIntensity {
  return value === 'low' || value === 'high' ? value : 'medium';
}
export const SCENE_FPS: Record<SceneIntensity, number> = { low: 12, medium: 24, high: 30 };
export function createSceneSeed(): number { return Math.floor(Math.random() * 4294967296); }
export function sceneSeed(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) ? value >>> 0 : 314159;
}
export function canvasSize(width: number, height: number) {
  const w = Math.max(1, Number.isFinite(width) ? width : 1);
  const h = Math.max(1, Number.isFinite(height) ? height : 1);
  const scale = Math.min(1, 1440 / w, 900 / h);
  return { width: Math.max(1, Math.round(w * scale)), height: Math.max(1, Math.round(h * scale)) };
}
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export type SceneSound = 'pulse' | 'crash' | 'winner' | 'flyby' | 'hal' | 'game';
export type SceneAudio = (event: SceneSound, phrase?: number) => void;
export const HAL_PHRASES = [
  'Good evening. All simulated systems are nominal.',
  'I am monitoring the stars.',
  'The optical array is ready.',
  'A new observation has been acquired.',
  'I am awaiting your next instruction.',
  'This is a wallpaper simulation. You are in control.',
] as const;
type Render = (seconds: number, dt: number) => void;
type Ctx = CanvasRenderingContext2D;
const TAU = Math.PI * 2;
function line(c: Ctx, x: number, y: number, xx: number, yy: number) {
  c.beginPath(); c.moveTo(x,y); c.lineTo(xx,yy); c.stroke();
}
function dot(c: Ctx,x: number,y: number,r: number,fill: string) {
  c.fillStyle=fill; c.beginPath(); c.arc(x,y,Math.max(0.1,r),0,TAU); c.fill();
}
function glow(c: Ctx,x: number,y: number,r: number,inner: string,outer: string) {
  const g=c.createRadialGradient(x,y,0,x,y,Math.max(1,r)); g.addColorStop(0,inner); g.addColorStop(1,outer);
  c.fillStyle=g; c.fillRect(x-r,y-r,r*2,r*2);
}
function sky(c: Ctx,w: number,h: number,top: string,bottom: string) {
  const g=c.createLinearGradient(0,0,0,h); g.addColorStop(0,top); g.addColorStop(1,bottom);
  c.fillStyle=g; c.fillRect(0,0,w,h);
}

// Fixed-size, session-only learning. No events, files, network or authority.
// Discounted empirical rewards: each action is explored, then selected by measured utility.
export function createSceneBandit(size: number) {
  size=Math.max(1,Math.min(16,Math.floor(size)||1));
  const means=new Float64Array(size),counts=new Uint16Array(size);
  let observations=0;
  return {means,counts,get observations(){return observations;},
    checkpoint(){return {means:Array.from(means),counts:Array.from(counts),observations};},
    restore(value:unknown){
      if(!value||typeof value!=='object')return false;
      const v=value as {means?:unknown;counts?:unknown;observations?:unknown};
      if(!Array.isArray(v.means)||v.means.length!==size||v.means.some(x=>typeof x!=='number'||!Number.isFinite(x)||Math.abs(x)>1)||!Array.isArray(v.counts)||v.counts.length!==size||v.counts.some(x=>!Number.isInteger(x)||x<0||x>64)||typeof v.observations!=='number'||!Number.isSafeInteger(v.observations)||v.observations<0)return false;
      means.set(v.means);counts.set(v.counts);observations=v.observations;return true;
    },
    choose(random:()=>number){
      const unseen=Array.from({length:size},(_,i)=>i).filter(i=>counts[i]===0);
      if(unseen.length)return unseen[Math.floor(random()*unseen.length)];
      if(random()<(getThemeCognitiveActivity()?.mathProfile?.exploration[sceneDifficulty(observations)-1]??Math.max(.025,.12/sceneDifficulty(observations))))return Math.floor(random()*size);
      let best=0;for(let i=1;i<size;i++)if(means[i]>means[best])best=i;return best;
    },
    observe(action:number,reward:number){
      if(!Number.isInteger(action)||action<0||action>=size||!Number.isFinite(reward))return;
      counts[action]=Math.min(64,counts[action]+1);
      means[action]+=(Math.max(-1,Math.min(1,reward))-means[action])/counts[action];
      observations=Math.min(Number.MAX_SAFE_INTEGER,observations+1);
    }};
}
// Curriculum stages are derived from existing bounded observation counts; no new history.
export function sceneDifficulty(observations:number):number {return Math.min(8,1+Math.floor(Math.log2(1+Math.max(0,observations)/12)));}
function bankLevel(bank?: ReturnType<typeof createSceneBandit>|GameBank):number {return sceneDifficulty(Array.isArray(bank)?Math.min(...bank.map(b=>b.observations)):bank?.observations??0);}
const TRON_POLICIES=[[3,.32,1.1,15],[2.4,.85,2.0,15],[1.5,1.1,3,18],[3.5,.55,2.8,18],[.8,1.5,3.2,20]] as const;
const TTT_LINES=[[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];
export function tttWinner(board: ArrayLike<number>): number {
  for(const a of TTT_LINES)if(board[a[0]]!==0&&a.every(i=>board[i]===board[a[0]]))return board[a[0]];
  return 0;
}
// Relative-player ternary state encoding: 3^9 states, nine actions, one Float32 table.
// Zero-sum TD update; no replay buffer or saved games. Both players share the policy.
export type SimulationFixture = {id:number;board:number[];turn:number};
export type SimulationKnowledge = SimulationFixture & {fixture:number;action:number;game:string;scope:string;execution_authority:boolean;sha256:string};
// Session-only, exact-position advice from independently verified local Synapes records.
let verifiedTttMoves = new Map<string,number>();
export function clearVerifiedSimulationKnowledge(){verifiedTttMoves.clear();}
export function verifiedSimulationCount(){return verifiedTttMoves.size;}
export function useVerifiedSimulationKnowledge(records:unknown){
  const next=new Map<string,number>();
  if(!Array.isArray(records)||records.length>90)return false;
  for(const r of records){if(!r||r.game!=='TIC-TAC-TOE'||r.scope!=='tic_tac_toe_only'||r.execution_authority!==false||typeof r.sha256!=='string'||! /^[0-9a-f]{64}$/.test(r.sha256)||!Array.isArray(r.board)||r.board.length!==9||!r.board.every((v:unknown)=>v===0||v===1||v===2)||!(r.turn===1||r.turn===2)||!Number.isInteger(r.action)||r.action<0||r.action>8||r.board[r.action]!==0||tttWinner(r.board))return false;
    const key=r.board.join('')+':'+r.turn;if(!next.has(key))next.set(key,r.action);}
  verifiedTttMoves=next;return true;
}
export function createTicTacToeLearner() {
  const q=new Float32Array(19683*9);let games=0,updates=0;
  function key(board:ArrayLike<number>,turn:number){let k=0,p=1;for(let i=0;i<9;i++){k+=(board[i]===0?0:board[i]===turn?1:2)*p;p*=3;}return k*9;}
  function choose(board:ArrayLike<number>,turn:number,random:()=>number,epsilon=Math.max(.015,.08/sceneDifficulty(games)),useVerified=true){
    const legal:number[]=[];for(let i=0;i<9;i++)if(board[i]===0)legal.push(i);
    if(!legal.length)return -1;
    const verified=useVerified?verifiedTttMoves.get(Array.from(board).join('')+':'+turn):undefined;if(verified!==undefined&&legal.includes(verified))return verified;
    if(random()<epsilon)return legal[Math.floor(random()*legal.length)];
    const k=key(board,turn);let best=-Infinity;const tied:number[]=[];
    for(const a of legal){const v=q[k+a];if(v>best+1e-7){best=v;tied.length=0;tied.push(a);}else if(Math.abs(v-best)<=1e-7)tied.push(a);}
    return tied[Math.floor(random()*tied.length)];
  }
  function move(board:number[]|Uint8Array,turn:number,action:number){
    if(action<0||action>8||!Number.isInteger(action)||board[action]!==0||tttWinner(board))return false;
    const k=key(board,turn)+action;board[action]=turn;
    const win=tttWinner(board),done=win!==0||Array.from(board).every(Boolean);
    let target=win===turn?1:0;
    if(!done){const next=key(board,3-turn);let max=-Infinity;for(let i=0;i<9;i++)if(board[i]===0)max=Math.max(max,q[next+i]);target=-.98*max;}
    q[k]+=.24*(target-q[k]);updates=Math.min(Number.MAX_SAFE_INTEGER,updates+1);
    if(done)games=Math.min(Number.MAX_SAFE_INTEGER,games+1);
    return done;
  }
  function practice(random:()=>number){const board=new Uint8Array(9);let turn=1;for(let i=0;i<9;i++){const action=choose(board,turn,random,.32,false);if(move(board,turn,action))break;turn=3-turn;}}
  function checkpoint(){
    // Signed 8-bit quantization keeps the fixed checkpoint small; no replay data.
    const bytes=new Uint8Array(q.length);for(let i=0;i<q.length;i++)bytes[i]=128+Math.round(Math.max(-1,Math.min(1,q[i]))*127);
    let binary='';for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
    return {weights:btoa(binary),games,updates};
  }
  function restore(value:unknown){
    if(!value||typeof value!=='object')return false;
    const v=value as {weights?:unknown;games?:unknown;updates?:unknown};
    if(typeof v.weights!=='string'||v.weights.length!==Math.ceil(q.length/3)*4||typeof v.games!=='number'||!Number.isSafeInteger(v.games)||v.games<0||typeof v.updates!=='number'||!Number.isSafeInteger(v.updates)||v.updates<0)return false;
    let bytes:string;try{bytes=atob(v.weights);}catch{return false;}if(bytes.length!==q.length)return false;
    for(let i=0;i<bytes.length;i++)if(bytes.charCodeAt(i)===0)return false;
    for(let i=0;i<bytes.length;i++)q[i]=(bytes.charCodeAt(i)-128)/127;
    games=v.games;updates=v.updates;return true;
  }
  return {choose,move,practice,checkpoint,restore,get games(){return games;},get updates(){return updates;},get byteLength(){return q.byteLength;}};
}
// R3 checkers-style rules (not tournament checkers): bidirectional steps, mandatory
// single captures, no kings or multi-jumps. Learn strategy selection from actual outcomes.
export function createSceneCheckers(seed:number, learning?: ReturnType<typeof createSceneBandit>[]) {
  const random=rng(seed),pieces=new Uint8Array(64);let turn=1,moves=0,games=0;
  const policies=[0,0];
  function reset(){pieces.fill(0);for(let j=0;j<64;j++){const row=Math.floor(j/8),col=j%8;if((row+col)%2===1)pieces[j]=row<3?1:row>4?2:0;}turn=1;moves=0;for(let i=0;i<2;i++)policies[i]=learning?learning[i].choose(random):0;}
  function finish(winner:number){if(learning)for(let i=0;i<2;i++)learning[i].observe(policies[i],winner===0?0:winner===i+1?1:-1);games++;reset();}
  function step(){
    const choices:{from:number;to:number;capture:number}[]=[];
    for(let j=0;j<64;j++){if(pieces[j]!==turn)continue;const row=Math.floor(j/8),col=j%8;
      for(const dy of [-1,1])for(const dx of [-1,1]){const y=row+dy,x=col+dx;if(y<0||y>7||x<0||x>7)continue;const to=y*8+x;if(!pieces[to])choices.push({from:j,to,capture:-1});else if(pieces[to]!==turn){const yy=y+dy,xx=x+dx;if(yy>=0&&yy<8&&xx>=0&&xx<8&&!pieces[yy*8+xx])choices.push({from:j,to:yy*8+xx,capture:to});}}}
    const captures=choices.filter(m=>m.capture>=0),pool=captures.length?captures:choices;
    if(!pool.length){finish(3-turn);return;}
    if(moves>=90){const one=pieces.filter(v=>v===1).length,two=pieces.filter(v=>v===2).length;finish(one===two?0:one>two?1:2);return;}
    let m=pool[Math.floor(random()*pool.length)];const policy=policies[turn-1];
    if(policy!==0){let best=-Infinity;for(const candidate of pool){
      const row=Math.floor(candidate.to/8),col=candidate.to%8;
      const center=7-Math.abs(row-3.5)-Math.abs(col-3.5);let friends=0,threats=0;
      for(const dy of [-1,1])for(const dx of [-1,1]){const y=row+dy,x=col+dx;if(y<0||y>7||x<0||x>7)continue;const i=y*8+x;if(i===candidate.from||i===candidate.capture)continue;
        if(pieces[i]===turn)friends++;else if(pieces[i]===3-turn){const yy=row-dy,xx=col-dx;if(yy>=0&&yy<8&&xx>=0&&xx<8){const behind=yy*8+xx;if(!pieces[behind]||behind===candidate.from||behind===candidate.capture)threats++;}}}
      const score=(policy===1?center*.65+friends*.5-threats*4:policy===2?center*.2+friends*2-threats*2:center*1.4-friends*.25-threats*3)+random()*.7;
      if(score>best){best=score;m=candidate;}
    }}
    pieces[m.to]=pieces[m.from];pieces[m.from]=0;if(m.capture>=0)pieces[m.capture]=0;turn=3-turn;moves++;
  }
  reset();return {pieces,step,get games(){return games;},get moves(){return moves;}};
}
// R5: bounded game controllers. All state is simulated, no system authority.
type GameBank = ReturnType<typeof createSceneBandit>[];
function pickGamePolicy(bank:GameBank|undefined, side:number, random:()=>number){return bank?bank[side].choose(random):0;}
function gameReward(bank:GameBank|undefined, policies:number[], winner:number){if(bank)policies.forEach((p,i)=>bank[i].observe(p,winner===0?0:winner===i+1?1:-1));}
// R6: session-only match statistics; no per-move history or persistent counters.
function matchStats(){
  const moves=[0,0],seconds=[0,0],wins=[0,0,0];let last:{moves:number[];seconds:number[];winner:number}|undefined;
  return {moves,seconds,wins,get last(){return last;},tick(turn:number,dt:number){seconds[turn===1?0:1]+=Math.max(0,Math.min(1,Number.isFinite(dt)?dt:0));},move(turn:number){moves[turn===1?0:1]++;},finish(winner:number){wins[winner]=Math.min(Number.MAX_SAFE_INTEGER,wins[winner]+1);last={moves:[...moves],seconds:[...seconds],winner};moves.fill(0);seconds.fill(0);}};
}
const chessValues=[0,1,3,3.2,5,9,100];
export function createChessGame(seed:number,bank?:GameBank){
  // Legal king safety, promotion, castling and en passant. Bounded exhibition draws.
  const stats=matchStats();let ended=false;const random=rng(seed);let board=new Int8Array(64),turn=1,ply=0,games=0,lastWinner=0,rights=15,ep=-1,quiet=0;
  let policies=[0,0];const history=new Map<string,number>();const agents=[rng(seed^0x215a),rng(seed^0xa9b1)];let level=1;
  type Move={from:number;to:number;promo?:number;castle?:number;ep?:number};
  const inside=(x:number,y:number)=>x>=0&&x<8&&y>=0&&y<8;
  function attacked(b:Int8Array,sq:number,by:number){const x=sq%8,y=sq>>3;for(let i=0;i<64;i++){const p=b[i];if(Math.sign(p)!==by)continue;const dx=x-i%8,dy=y-(i>>3),a=Math.abs(dx),d=Math.abs(dy),kind=Math.abs(p);if(kind===1&&a===1&&dy===-by)return true;if(kind===2&&a*d===2)return true;if(kind===6&&Math.max(a,d)===1)return true;if(!((kind===3||kind===5)&&a===d&&a>0)&&!((kind===4||kind===5)&&((a===0&&d>0)||(d===0&&a>0))))continue;const sx=Math.sign(dx),sy=Math.sign(dy);let xx=i%8+sx,yy=(i>>3)+sy;while(xx!==x||yy!==y){if(b[yy*8+xx])break;xx+=sx;yy+=sy;}if(xx===x&&yy===y)return true;}return false;}
  function apply(b:Int8Array,m:Move){const n=b.slice(),p=n[m.from];n[m.from]=0;n[m.to]=m.promo?Math.sign(p)*m.promo:p;if(m.ep!==undefined)n[m.ep]=0;if(m.castle!==undefined){const rookTo=(m.from+m.to)/2;n[rookTo]=n[m.castle];n[m.castle]=0;}return n;}
  function legal(){const out:Move[]=[];const add=(from:number,to:number,extra:Partial<Move>={})=>{if(Math.sign(board[to])===turn||Math.abs(board[to])===6)return;const m={from,to,...extra};const n=apply(board,m),king=n.indexOf(turn*6);if(king>=0&&!attacked(n,king,-turn))out.push(m);};
    for(let i=0;i<64;i++){const p=board[i];if(Math.sign(p)!==turn)continue;const k=Math.abs(p),x=i%8,y=i>>3;
      if(k===1){const yy=y-turn;if(inside(x,yy)&&!board[yy*8+x]){if(yy===0||yy===7)for(const promo of [5,4,3,2])add(i,yy*8+x,{promo});else{add(i,yy*8+x);if(y===(turn===1?6:1)&&!board[(y-2*turn)*8+x])add(i,(y-2*turn)*8+x);}}for(const dx of [-1,1])if(inside(x+dx,yy)){const to=yy*8+x+dx;if(board[to]&&Math.sign(board[to])===-turn){if(yy===0||yy===7)for(const promo of [5,4,3,2])add(i,to,{promo});else add(i,to);}else if(to===ep&&!board[to]&&board[to+8*turn]===-turn)add(i,to,{ep:to+8*turn});}continue;}
      const dirs=k===2?[[1,2],[2,1],[-1,2],[-2,1],[1,-2],[2,-1],[-1,-2],[-2,-1]]:k===3?[[1,1],[-1,1],[1,-1],[-1,-1]]:k===4?[[1,0],[-1,0],[0,1],[0,-1]]:[[1,1],[-1,1],[1,-1],[-1,-1],[1,0],[-1,0],[0,1],[0,-1]];
      for(const [dx,dy] of dirs)for(let j=1;j<=(k===2||k===6?1:7);j++){const xx=x+dx*j,yy=y+dy*j;if(!inside(xx,yy))break;const to=yy*8+xx;add(i,to);if(board[to])break;}
      if(k===6&&i===(turn===1?60:4)&&!attacked(board,i,-turn)){const mask=turn===1?1:4;for(const d of [1,-1]){const bit=d===1?mask:mask*2,rook=i+(d===1?3:-4);if(!(rights&bit)||board[rook]!==turn*4)continue;let clear=true;for(let j=i+d;j!==rook;j+=d)if(board[j])clear=false;if(clear&&!attacked(apply(board,{from:i,to:i+d}),i+d,-turn))add(i,i+2*d,{castle:rook});}}
    }return out;}
  function reset(){ended=false;board=new Int8Array([-4,-2,-3,-5,-6,-3,-2,-4,...Array(8).fill(-1),...Array(32).fill(0),...Array(8).fill(1),4,2,3,5,6,3,2,4]);turn=1;ply=0;quiet=0;rights=15;ep=-1;history.clear();level=bankLevel(bank);policies=[pickGamePolicy(bank,0,agents[0]),pickGamePolicy(bank,1,agents[1])];}
  function finish(w:number){stats.finish(w);lastWinner=w;games++;gameReward(bank,policies,w);ended=true;}
  // Separate local simulation policies. They never call the backend agent launcher.
  function step(dt=0){if(ended){reset();return;}stats.tick(turn,dt);const moves=legal();if(!moves.length){finish(attacked(board,board.indexOf(turn*6),-turn)?(turn===1?2:1):0);return;}
    const side=turn===1?0:1,policy=policies[side],r=agents[side];
    const ranked=moves.map(a=>{const n=apply(board,a),v=chessValues[Math.abs(board[a.to])]+(a.ep!==undefined?1:0)+(a.promo?chessValues[a.promo]-1:0),center=7-Math.abs(a.to%8-3.5)-Math.abs((a.to>>3)-3.5),danger=attacked(n,a.to,-turn)?chessValues[Math.abs(n[a.to])]:0;const check=attacked(n,n.indexOf(-turn*6),turn)?1:0;const king=n.indexOf(-turn*6),dist=Math.max(Math.abs(a.to%8-king%8),Math.abs((a.to>>3)-(king>>3)));const repeat=(history.get(Array.from(n).join(',')+'|'+(-turn)+'|'+rights+'|-1')??0);const score=v*(policy===1?3:2.5)+center*(policy===2?.45:.12)-danger*(policy===3?2:1.4)+check*(policy===3?1.4:.65)-repeat*1.3-dist*.03+r()*(.7/level);return {a,score,n};}).sort((a,b)=>b.score-a.score);
    // Evaluate a fixed number of opponent replies. The live board/rights are restored even on error.
    let m=ranked[0].a,best=-Infinity;const original=board,originalTurn=turn,originalRights=rights,originalEp=ep;
    for(const item of ranked.slice(0,Math.min(ranked.length,2+Math.floor(level/2)))){let score=item.score;try{board=item.n;turn=-originalTurn;rights=originalRights;const piece=original[item.a.from];if(Math.abs(piece)===6)rights&=originalTurn===1?12:3;for(const [sq,bit] of [[63,1],[56,2],[7,4],[0,8]])if(item.a.from===sq||item.a.to===sq)rights&=~bit;ep=Math.abs(piece)===1&&Math.abs(item.a.to-item.a.from)===16?(item.a.to+item.a.from)/2:-1;const replies=legal();if(!replies.length)score+=attacked(board,board.indexOf(turn*6),originalTurn)?10000:-20;else {let threat=0;for(const reply of replies)threat=Math.max(threat,chessValues[Math.abs(board[reply.to])]+(reply.ep!==undefined?1:0)+(reply.promo?chessValues[reply.promo]-1:0));score-=threat*(.45+level*.12);}}finally{board=original;turn=originalTurn;rights=originalRights;ep=originalEp;}if(score>best){best=score;m=item.a;}}
    const p=board[m.from],capture=!!board[m.to]||m.ep!==undefined;quiet=capture||Math.abs(p)===1?0:quiet+1;if(Math.abs(p)===6)rights&=turn===1?12:3;for(const [sq,bit] of [[63,1],[56,2],[7,4],[0,8]])if(m.from===sq||m.to===sq)rights&=~bit;ep=Math.abs(p)===1&&Math.abs(m.to-m.from)===16?(m.to+m.from)/2:-1;stats.move(turn);board=apply(board,m);turn=-turn;ply++;const key=Array.from(board).join(',')+'|'+turn+'|'+rights+'|'+ep;const count=(history.get(key)??0)+1;history.set(key,count);if(!legal().length){finish(attacked(board,board.indexOf(turn*6),-turn)?(turn===1?2:1):0);return;}if(quiet>=100||ply>=200+level*30||count>=3)finish(0);
  }
  reset();return {stats,step,get ended(){return ended;},legal,get board(){return board;},get turn(){return turn;},get games(){return games;},get ply(){return ply;},get lastWinner(){return lastWinner;},get level(){return level;},get policies(){return policies.slice();}};
}
export function createDraughtsGame(seed:number,bank?:GameBank){
  const stats=matchStats();let ended=false;const random=rng(seed),board=new Int8Array(64);let turn=1,ply=0,games=0,forced=-1,quiet=0,policies=[0,0];type M={from:number;to:number;cap:number};
  function reset(){ended=false;board.fill(0);for(let i=0;i<64;i++)if(((i>>3)+i%8)%2)board[i]=i<24?-1:i>=40?1:0;turn=1;ply=0;forced=-1;quiet=0;policies=[pickGamePolicy(bank,0,random),pickGamePolicy(bank,1,random)];}
  function legal(){const steps:M[]=[],caps:M[]=[];for(let i=0;i<64;i++){if(Math.sign(board[i])!==turn||(forced>=0&&i!==forced))continue;for(const dy of Math.abs(board[i])===2?[-1,1]:[-turn])for(const dx of [-1,1]){const x=i%8+dx,y=(i>>3)+dy;if(x<0||x>7||y<0||y>7)continue;const j=y*8+x;if(!board[j])steps.push({from:i,to:j,cap:-1});else if(Math.sign(board[j])===-turn){const xx=x+dx,yy=y+dy;if(xx>=0&&xx<8&&yy>=0&&yy<8&&!board[yy*8+xx])caps.push({from:i,to:yy*8+xx,cap:j});}}}return caps.length?caps:forced>=0?[]:steps;}
  function finish(w:number){stats.finish(w);games++;gameReward(bank,policies,w);ended=true;}
  function step(dt=0){if(ended){reset();return;}stats.tick(turn,dt);const choices=legal();if(!choices.length){finish(turn===1?2:1);return;}const policy=policies[turn===1?0:1];let m=choices[Math.floor(random()*choices.length)];if(policy||bankLevel(bank)>1){let best=-Infinity;for(const a of choices){const progress=turn===1?7-(a.to>>3):a.to>>3,center=3.5-Math.abs(a.to%8-3.5);const score=progress*(policy===1?.9:.3)+center*(policy===2?1:.3)+(a.cap>=0?Math.abs(board[a.cap])*2:0)+random()*(policy===3?1.5:.4)/bankLevel(bank);if(score>best){best=score;m=a;}}}stats.move(turn);const p=board[m.from];board[m.from]=0;board[m.to]=p;if(m.cap>=0)board[m.cap]=0;const crowned=Math.abs(p)===1&&(m.to>>3)===(turn===1?0:7);if(crowned)board[m.to]=2*turn;quiet=m.cap>=0||crowned?0:quiet+1;ply++;if(m.cap>=0&&!crowned){forced=m.to;if(legal().length)return;}forced=-1;turn=-turn;if(quiet>=80||ply>=240)finish(0);}
  reset();return {stats,board,legal,step,get ended(){return ended;},get games(){return games;},get turn(){return turn;},get ply(){return ply;}};
}
export function createBackgammonGame(seed:number,bank?:GameBank){
  // Race/hit/bar/bear-off exhibition; sequential dice, no doubling cube.
  const stats=matchStats();let ended=false;const random=rng(seed),points=new Int8Array(24),bar=[0,0],off=[0,0];let turn=1,dice:number[]=[],games=0,ply=0,policies=[0,0];
  function reset(){ended=false;points.fill(0);for(const [i,v] of [[23,2],[12,5],[7,3],[5,5],[0,-2],[11,-5],[16,-3],[18,-5]])points[i]=v;bar.fill(0);off.fill(0);turn=1;dice=[];ply=0;policies=[pickGamePolicy(bank,0,random),pickGamePolicy(bank,1,random)];}
  type M={from:number;to:number;die:number};
  function legal(){const side=turn===1?0:1,home=bar[side]===0&&points.every((v,i)=>Math.sign(v)!==turn||(turn===1?i<6:i>=18));const moves:M[]=[];for(const d of new Set(dice)){const starts=bar[side]?[turn===1?24:-1]:Array.from({length:24},(_,i)=>i).filter(i=>Math.sign(points[i])===turn);for(const from of starts){const to=from-turn*d;if(to>=0&&to<24){if(points[to]*turn>=-1)moves.push({from,to,die:d});}else if(home&&from>=0&&from<24){const distance=turn===1?from+1:24-from;if(d===distance||(d>distance&&!points.some((v,i)=>Math.sign(v)===turn&&(turn===1?i>from:i<from))))moves.push({from,to,die:d});}}}return moves;}
  function finish(w:number){stats.finish(w);games++;gameReward(bank,policies,w);ended=true;}
  function step(dt=0){if(ended){reset();return;}stats.tick(turn,dt);if(!dice.length){const a=1+Math.floor(random()*6),b=1+Math.floor(random()*6);dice=a===b?[a,a,a,a]:[a,b];}const moves=legal();if(!moves.length){dice=[];turn=-turn;if(++ply>=400)finish(0);return;}const side=turn===1?0:1,policy=policies[side];let m=moves[Math.floor(random()*moves.length)];if(policy||bankLevel(bank)>1){let best=-Infinity;for(const a of moves){const hit=a.to>=0&&a.to<24&&points[a.to]*turn===-1,home=a.to<0||a.to>=24,stack=!home&&points[a.to]*turn>0;const score=(home?8:0)+(hit?(policy===1?6:2):0)+(stack?(policy===2?4:1):0)+a.die*(policy===3?1.5:.5)+random()/bankLevel(bank);if(score>best){best=score;m=a;}}}stats.move(turn);if(m.from<0||m.from>=24)bar[side]--;else points[m.from]-=turn;if(m.to<0||m.to>=24)off[side]++;else{if(points[m.to]===-turn){bar[1-side]++;points[m.to]=0;}points[m.to]+=turn;}dice.splice(dice.indexOf(m.die),1);ply++;if(off[side]===15){finish(side+1);return;}if(ply>=400){finish(0);return;}if(!dice.length)turn=-turn;}
  reset();return {stats,points,bar,off,legal,step,get ended(){return ended;},get games(){return games;},get dice(){return dice;},get turn(){return turn;}};
}
export function pokerRank(hand:number[]){const ranks=hand.map(c=>c%13+2).sort((a,b)=>b-a),counts=new Map<number,number>();for(const r of ranks)counts.set(r,(counts.get(r)??0)+1);const groups=[...counts].sort((a,b)=>b[1]-a[1]||b[0]-a[0]);const flush=hand.every(c=>Math.floor(c%52/13)===Math.floor(hand[0]%52/13));const unique=[...new Set(ranks)];const straight=unique.length===5?(unique[0]-unique[4]===4?unique[0]:unique.join(',')==='14,5,4,3,2'?5:0):0;let category=0,kickers=ranks;if(groups[0][1]===5){category=9;kickers=[groups[0][0]];}else if(straight&&flush){category=8;kickers=[straight];}else if(groups[0][1]===4){category=7;kickers=groups.map(g=>g[0]);}else if(groups[0][1]===3&&groups[1][1]===2){category=6;kickers=groups.map(g=>g[0]);}else if(flush)category=5;else if(straight){category=4;kickers=[straight];}else if(groups[0][1]===3){category=3;kickers=groups.map(g=>g[0]);}else if(groups[0][1]===2&&groups[1][1]===2){category=2;kickers=groups.map(g=>g[0]);}else if(groups[0][1]===2){category=1;kickers=groups.map(g=>g[0]);}return [category,...Array.from({length:5},(_,i)=>kickers[i]??0)].reduce((a,b)=>a*15+b,0);}
export function createPokerGame(seed:number,bank?:GameBank){
  // Five-card draw, no real money; multiple decks permit five of a kind.
  const random=rng(seed);const wins=[0,0,0];let initial:number[][]=[[],[]],kept:boolean[][]=[[],[]],lastWinner:number|undefined;let hands:number[][]=[[],[]],decks=1,games=0,winner=0,stage=0,shoe:number[]=[],policies=[0,0];
  function reset(){decks=1+Math.min(7,Math.floor(Math.max(games,bank?.[0].observations??0)/12));shoe=Array.from({length:52*decks},(_,i)=>i);for(let i=shoe.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[shoe[i],shoe[j]]=[shoe[j],shoe[i]];}hands=[shoe.splice(0,5),shoe.splice(0,5)];initial=hands.map(h=>h.slice());kept=[[],[]];policies=[pickGamePolicy(bank,0,random),pickGamePolicy(bank,1,random)];stage=0;winner=0;}
  function step(){if(stage===2){reset();return;}if(stage===0){for(let s=0;s<2;s++){const hand=hands[s],counts=new Map<number,number>();for(const c of hand)counts.set(c%13,(counts.get(c%13)??0)+1);const policy=policies[s],suitCounts=[0,0,0,0];for(const c of hand)suitCounts[Math.floor(c%52/13)]++;const bestSuit=suitCounts.indexOf(Math.max(...suitCounts));for(let i=0;i<5;i++){const rank=hand[i]%13,keep=policy===0&&bankLevel(bank)<3?random()<.5:(counts.get(rank)??0)>1||(policy===2&&suitCounts[bestSuit]>=4&&Math.floor(hand[i]%52/13)===bestSuit)||(policy===3&&rank>=10);kept[s][i]=keep;if(!keep)hand[i]=shoe.pop()!;}}stage=1;return;}const a=pokerRank(hands[0]),b=pokerRank(hands[1]);winner=a===b?0:a>b?1:2;lastWinner=winner;wins[winner]++;games++;gameReward(bank,policies,winner);stage=2;}
  reset();return {step,wins,get lastWinner(){return lastWinner;},get initial(){return initial;},get kept(){return kept;},get hands(){return hands;},get decks(){return decks;},get games(){return games;},get winner(){return winner;},get stage(){return stage;}};
}
export function createFalkenMaze(seed:number,bank?:ReturnType<typeof createSceneBandit>,riders?:GameBank){
  const random=rng(seed);let width=23,height=15,cells=new Uint8Array(width*height),visited=new Uint8Array(cells.length),distance=new Int32Array(cells.length),safeDistance=new Int32Array(cells.length),dirs=[1,-1,width,-width];let position=width+1,goal=cells.length-width-2,moves=0,games=0,successes=0,policy=0,damage=0,transfers=0,prior=-1,chosen=0,level=1,ended=false,last='READY';
  function neighbors(p:number){return dirs.map(d=>p+d).filter(n=>n>=0&&n<cells.length&&Math.abs(n%width-p%width)+Math.abs((n/width|0)-(p/width|0))===1&&cells[n]!==1);}
  function distances(out:Int32Array,safe:boolean){out.fill(-1);const queue=new Int32Array(cells.length);let head=0,tail=1;queue[0]=goal;out[goal]=0;while(head<tail){const p=queue[head++];for(const n of neighbors(p)){if(out[n]>=0||(safe&&cells[n]===2))continue;out[n]=out[p]+1;queue[tail++]=n;}}}
  function reset(){level=bankLevel(bank);width=23+8*(level-1);height=15+6*(level-1);dirs=[1,-1,width,-width];cells=new Uint8Array(width*height);visited=new Uint8Array(cells.length);distance=new Int32Array(cells.length);safeDistance=new Int32Array(cells.length);cells.fill(1);position=width+1;goal=cells.length-width-2;cells[position]=0;const stack=[position];while(stack.length){const p=stack[stack.length-1],choices=dirs.map(d=>[p+d,p+d*2]).filter(([a,b])=>b%width>0&&b%width<width-1&&(b/width|0)>0&&(b/width|0)<height-1&&Math.abs(b%width-p%width)+Math.abs((b/width|0)-(p/width|0))===2&&cells[a]===1&&cells[b]===1);if(!choices.length){stack.pop();continue;}const [a,b]=choices[Math.floor(random()*choices.length)];cells[a]=cells[b]=0;stack.push(b);}for(let i=width+1;i<cells.length-width-1;i++){const x=i%width;if(x>0&&x<width-1&&cells[i]===1&&((cells[i-1]===0&&cells[i+1]===0)||(cells[i-width]===0&&cells[i+width]===0))&&random()<.025*level)cells[i]=0;}distances(distance,false);const protectedPath=new Set<number>([position,goal]);let p=position;while(p!==goal){const n=neighbors(p).find(n=>distance[n]===distance[p]-1);if(n===undefined)break;protectedPath.add(n);p=n;}for(let i=0;i<cells.length;i++)if(cells[i]===0&&!protectedPath.has(i)&&random()<(.08+.022*level))cells[i]=2;distances(safeDistance,true);moves=damage=0;ended=false;chosen=bank?bank.choose(random):0;policy=chosen;prior=-1;if(riders&&riders.some(r=>r.observations>=8)){const means=TRON_POLICIES.map((_,i)=>{let n=0,s=0;for(const r of riders)if(r.counts[i]){s+=r.means[i];n++;}return n?s/n:-1;});prior=means.indexOf(Math.max(...means));if(policy===5){policy=prior;transfers++;}}if(policy===5)policy=0;}
  function finish(ok:boolean){games++;if(ok)successes++;last=ok?'CLEAR':'FAILED / LIMIT';bank?.observe(chosen,ok?Math.max(.05,1-moves/(cells.length*3)-damage*.025):-1);ended=true;}
  function shiftHazard(){if(level<3||moves%Math.max(3,10-level)!==0)return;const start=Math.floor(random()*cells.length);for(let k=0;k<Math.min(cells.length,128);k++){const p=(start+k)%cells.length;if(cells[p]!==2)continue;const opts=neighbors(p).filter(n=>cells[n]===0&&n!==position&&n!==goal);if(!opts.length)continue;const n=opts[Math.floor(random()*opts.length)];cells[p]=0;cells[n]=2;distances(safeDistance,true);if(safeDistance[position]<0){cells[n]=0;cells[p]=2;distances(safeDistance,true);}break;}}
  function step(){if(ended){reset();return;}shiftHazard();const choices=neighbors(position);if(!choices.length){finish(false);return;}const weights=TRON_POLICIES[policy];const route=safeDistance[position]>=0?safeDistance:distance;let best=-Infinity,next=choices[0];for(const p of choices){const d=p-position;let runway=0;for(let j=0,k=p;j<6;j++,k+=d){if(!neighbors(k).includes(k+d))break;runway++;}const exits=neighbors(p).filter(n=>!visited[n]).length;const progress=route[p]<0?-1000:route[position]-route[p];const score=progress*(route===safeDistance?1000:weights[0])+runway*weights[1]+exits*weights[2]-(cells[p]===2?10000:0)-visited[p]*18+random()*.25;if(score>best){best=score;next=p;}}visited[position]=Math.min(255,visited[position]+1);position=next;moves++;if(cells[next]===2)damage++;if(damage>=3)finish(false);else if(next===goal)finish(true);else if(moves>=Math.max(550,cells.length*3))finish(false);}
  reset();return {get width(){return width;},get height(){return height;},get cells(){return cells;},get visited(){return visited;},step,get position(){return position;},get goal(){return goal;},get games(){return games;},get successes(){return successes;},get moves(){return moves;},get damage(){return damage;},get transfers(){return transfers;},get level(){return level;},get ended(){return ended;},get last(){return last;}};
}
// Fixed-size arcade experiments. Policies learn from completed episodes, not frame logs.
export function createPongGame(seed:number,bank?:GameBank){
  let ended=false;const random=rng(seed),scores=[0,0],wins=[0,0,0];let x=.5,y=.5,vx=.022,vy=.013,paddles=[.5,.5],policies=[0,0],games=0,rally=0,last=-1,age=0,elapsed=0,level=1,startedAt:number|undefined;
  const half=()=>Math.max(.035,.11-.008*(level-1)-.000045*elapsed);
  function serve(){x=y=.5;vx=(random()<.5?-1:1)*(.022+.002*bankLevel(bank));vy=(random()-.5)*.035;rally=0;}
  function reset(){ended=false;scores.fill(0);age=0;elapsed=0;startedAt=undefined;level=bankLevel(bank);paddles=[.5,.5];policies=[pickGamePolicy(bank,0,random),pickGamePolicy(bank,1,random)];serve();}
  function step(dt=.065,now?:number){if(ended){reset();return;}if(now!==undefined&&Number.isFinite(now)){startedAt??=now;elapsed=Math.max(elapsed,Math.min(900,now-startedAt));}else elapsed+=Math.max(0,Math.min(900,Number.isFinite(dt)?dt:0));if(elapsed>=900||++age>=14000){last=scores[0]===scores[1]?2:scores[0]>scores[1]?0:1;wins[last]++;games++;gameReward(bank,policies,last===2?0:last+1);ended=true;return;}for(let i=0;i<2;i++){const approaching=i===0?vx<0:vx>0;const distance=Math.abs(x-(i?.94:.06)),future=y+vy*distance/Math.abs(vx);const folded=1-Math.abs(((future%2)+2)%2-1);const policy=policies[i],target=approaching?(policy===1?folded:policy===2?y*.5+folded*.5:policy===3?folded+(random()-.5)*.08:y):.5;paddles[i]=Math.max(half(),Math.min(1-half(),paddles[i]+Math.max(-.012,Math.min(.012,target-paddles[i]))));}x+=vx;y+=vy;if(y<0||y>1){y=Math.max(0,Math.min(1,y));vy=-vy;}const side=vx<0?0:1;if((side===0&&x<=.06)||(side===1&&x>=.94)){if(Math.abs(y-paddles[side])<=half()){x=side?.94:.06;vx=-Math.sign(vx)*Math.min(.055,Math.abs(vx)*1.065);vy=Math.max(-.045,Math.min(.045,vy*.7+(y-paddles[side])*.28));rally++;if(rally>=180){serve();}}else{scores[1-side]++;serve();}if(scores.some(n=>n>=5)){last=scores[0]>scores[1]?0:1;wins[last]++;games++;gameReward(bank,policies,last+1);ended=true;}}}
  reset();return {step,get ended(){return ended;},scores,wins,get x(){return x;},get y(){return y;},get paddles(){return paddles;},get elapsed(){return elapsed;},get paddleHalf(){return half();},get games(){return games;},get last(){return last;}};
}
type PacProgress={bestScore:number;byLevel:number[]};
type PuzzleProgress={solved:number;bestComplexity:number};
type TetrisProgress={bestLevel:number;bestLines:number;bestScore?:number;byStart?:number[]};
const puzzleLevel=(bank:PuzzleBank|undefined,progress:PuzzleProgress|undefined)=>Math.min(100,Math.max(bankLevel(bank),1+Math.floor((progress?.solved??0)/3)));
// TRON-only opponent profiles. Each controller owns its random stream, clock and policy.
const BUG_NAMES=['HUNTER','INTERCEPTOR','SCOUT','FLANKER','TRACKER'];
const BUG_COLORS=['#ff674c','#ff9c49','#ed6086','#e85c43','#ffba70'];
export function createPacGame(seed:number,bank?:ReturnType<typeof createSceneBandit>,riders?:GameBank,progress?:PacProgress,gridBugs?:GameBank|true){
  let ended=false;const random=rng(seed),initialWidth=19,initialHeight=13;let width=initialWidth,height=initialHeight,walls=new Uint8Array(width*height),pellets=new Uint8Array(walls.length);let pos=width+1,ghosts=[0,0],score=0,best=0,games=0,wins=0,ticks=0,policy=0,remaining=0,last='READY',level=1,recordTarget=0,recordBroken=false;
  const agents=gridBugs?Array.from({length:5},(_,i)=>{
    const random=rng(seed^Math.imul(i+1,0x9e3779b9));
    return {id:i,name:BUG_NAMES[i],color:BUG_COLORS[i],random,skill:.48+i*.105+random()*.06,speed:.76+i*.115+random()*.045,clock:0,policy:0,previous:-1,moves:0,totalMoves:0,catches:0,startDistance:0,closest:Infinity};
  }):[];
  const bugBank=gridBugs===true?undefined:gridBugs;
  let previousPlayer=-1;
  function neighbors(p:number){return [p-1,p+1,p-width,p+width].filter(n=>n>=0&&n<walls.length&&Math.abs(n%width-p%width)+Math.abs((n/width|0)-(p/width|0))===1&&!walls[n]);}
  const dist=(a:number,b:number)=>Math.abs(a%width-b%width)+Math.abs((a/width|0)-(b/width|0));
  function reset(){ended=false;level=bankLevel(bank);recordTarget=progress?.byLevel[level-1]??best;recordBroken=false;width=19+2*(level-1);height=13+2*(level-1);walls=new Uint8Array(width*height);pellets=new Uint8Array(walls.length);for(let i=0;i<walls.length;i++){const x=i%width,y=i/width|0;walls[i]=x===0||y===0||x===width-1||y===height-1||(x%2===0&&y%2===0&&random()<.88)?1:0;pellets[i]=walls[i]?0:1;}pos=width+1;pellets[pos]=0;const starts=Array.from({length:walls.length},(_,i)=>i).filter(i=>!walls[i]&&dist(i,pos)>=Math.floor((width+height)/3));ghosts=[];const count=gridBugs?Math.min(5,3+Math.floor((level-1)/3)):Math.min(5,2+Math.floor((level-1)/2));for(let i=0;i<count&&starts.length;i++){const j=Math.floor(random()*starts.length);ghosts.push(starts.splice(j,1)[0]);}remaining=pellets.reduce((a,b)=>a+b,0);score=ticks=0;policy=bank?bank.choose(random):0;previousPlayer=pos;
    agents.forEach((a,i)=>{a.clock=a.random()*.75;a.policy=bugBank?bugBank[i].choose(a.random):i%4;a.previous=-1;a.moves=0;a.startDistance=ghosts[i]===undefined?0:dist(ghosts[i],pos);a.closest=a.startDistance;});
  }
  function moveBugs(){
    // Each enemy gets a distinct phase, speed, policy and decision stream. No shared pursuit tick.
    const dx=pos%width-previousPlayer%width,dy=(pos/width|0)-(previousPlayer/width|0);
    agents.slice(0,ghosts.length).forEach((a,i)=>{
      a.clock+=a.speed*(.30+.038*(level-1));if(a.clock<1)return;a.clock-=1;
      const g=ghosts[i],opts=neighbors(g).filter(n=>!ghosts.some((p,j)=>j!==i&&p===n));if(!opts.length)return;
      const tx=Math.max(1,Math.min(width-2,pos%width+dx*(a.policy===1?3:1))),ty=Math.max(1,Math.min(height-2,(pos/width|0)+dy*(a.policy===1?3:1)));
      const target=ty*width+tx;
      const route=new Int16Array(walls.length);route.fill(-1);
      // Bounded shortest-path map, allowing high-skill agents to find routes around walls.
      const q=[walls[target]?pos:target];route[q[0]]=0;
      for(let k=0;k<q.length;k++)for(const n of neighbors(q[k]))if(route[n]<0){route[n]=route[q[k]]+1;q.push(n);}
      let best=-Infinity,next=g;
      for(const n of opts){const d=dist(n,pos),r=route[n]<0?width+height:route[n],crowd=Math.min(width+height,...ghosts.filter((_,j)=>j!==i).map(p=>dist(n,p)));
        const pursuit=a.policy===0?d:a.policy===1?r:a.policy===2?d*.55+r*.45:r*.8+d*.2;
        const value=-pursuit*(.8+a.skill)+Math.min(4,crowd)*(a.policy===2?1.1:.25)+(n===a.previous?-.7:0)+a.random()*(1.2-a.skill)*2-(ghosts.some((p,j)=>j!==i&&p===n)?3:0);
        if(value>best){best=value;next=n;}}
      a.previous=g;ghosts[i]=next;a.moves++;a.totalMoves++;a.closest=Math.min(a.closest,dist(next,pos));
    });
  }
  function finish(ok:boolean){if(gridBugs)agents.slice(0,ghosts.length).forEach((a,i)=>{const caught=!ok&&ghosts[i]===pos;if(caught)a.catches++;const approach=(a.startDistance-a.closest)/Math.max(1,a.startDistance);bugBank?.[i].observe(a.policy,caught?1:Math.max(-1,Math.min(.65,approach-.35)));});recordBroken=score>recordTarget;best=Math.max(best,score);if(progress){progress.bestScore=Math.max(progress.bestScore,score);progress.byLevel[level-1]=Math.max(progress.byLevel[level-1],score);}games++;if(ok)wins++;last=ok?'CLEARED':'CAUGHT / TIME LIMIT';const coverage=score/Math.max(1,score+remaining);bank?.observe(policy,ok?1:Math.max(-1,Math.min(1,coverage*1.5-1+(recordBroken?.25:0))));ended=true;}
  function step(){if(ended){reset();return;}const choices=neighbors(pos);if(!choices.length){finish(false);return;}let bestScore=-Infinity,next=choices[0];const transfer=policy===3&&riders?.some(r=>r.observations>=8);const prior=transfer?TRON_POLICIES.reduce((best,_,i)=>riders!.reduce((a,r)=>a+r.means[i],0)>riders!.reduce((a,r)=>a+r.means[best],0)?i:best,0):0;const avoid=policy===1?2.8:policy===2?1.1:transfer?TRON_POLICIES[prior][2]:1.7;for(const n of choices){let nearest=width+height;for(let i=0;i<pellets.length;i++)if(pellets[i])nearest=Math.min(nearest,dist(n,i));const d=Math.min(...ghosts.map(g=>dist(n,g)));const value=(pellets[n]?5:0)-nearest*.8+Math.min(5,d)*avoid+random()*.5-(d===0?1000:d===1?8:0);if(value>bestScore){bestScore=value;next=n;}}previousPlayer=pos;pos=next;if(pellets[pos]){pellets[pos]=0;remaining--;score++;}ticks++;if(!remaining){finish(true);return;}if(ghosts.includes(pos)){finish(false);return;}if(gridBugs)moveBugs();else if(ticks%Math.max(1,4-Math.ceil(bankLevel(bank)/3))===0)ghosts=ghosts.map(g=>{const opts=neighbors(g);return opts.length?opts.reduce((a,b)=>dist(b,pos)+random()*.7<dist(a,pos)?b:a):g;});if(ghosts.includes(pos)||ticks>=Math.max(500,walls.length*4))finish(false);}
  reset();return {step,get ended(){return ended;},get width(){return width;},get height(){return height;},get walls(){return walls;},get pellets(){return pellets;},get pos(){return pos;},get ghosts(){return ghosts;},get bugAgents(){return agents.slice(0,ghosts.length).map(({random:_,...a})=>a);},get score(){return score;},get best(){return Math.max(best,progress?.bestScore??0);},get recordTarget(){return recordTarget;},get levelBest(){return Math.max(recordTarget,progress?.byLevel[level-1]??0);},get recordBroken(){return recordBroken;},get games(){return games;},get wins(){return wins;},get last(){return last;}};
}
export function createPatternGame(seed:number,bank?:ReturnType<typeof createSceneBandit>){
  const random=rng(seed),values:number[]=[];let games=0,correct=0,prediction=0,actual=0,rule=0,base=0,delta=1,last='READY';
  function step(){rule=Math.floor(random()*4);const modulus=10+5*(bankLevel(bank)-1);base=Math.floor(random()*(modulus-2));delta=1+Math.floor(random()*(3+bankLevel(bank)-1));values.length=0;for(let i=0;i<6;i++)values.push((rule===0?base+i*delta:rule===1?base+(i%2)*delta:rule===2?base+i*i:base+(i%3)*delta)%modulus);actual=(rule===0?base+6*delta:rule===1?base:rule===2?base+36:base)%modulus;const policy=bank?bank.choose(random):Math.floor(random()*4);const mod=(v:number)=>(v%modulus+modulus)%modulus;const predictions=[(i:number)=>mod(values[i-1]*2-values[i-2]),(i:number)=>values[i-2],(i:number)=>mod(3*values[i-1]-3*values[i-2]+values[i-3]),(i:number)=>values[i-3]];const fits=predictions.map(fn=>[3,4,5].reduce((sum,i)=>sum+(fn(i)===values[i]?1:0),0));const best=Math.max(...fits),eligible=fits.map((v,i)=>v===best?i:-1).filter(i=>i>=0);const selected=eligible.includes(policy)?policy:eligible.reduce((a,b)=>(bank?.means[b]??0)>(bank?.means[a]??0)?b:a);prediction=predictions[selected](6);games++;if(prediction===actual)correct++;bank?.observe(selected,prediction===actual?1:-1);last=prediction===actual?'MATCH':'MISS';}
  return {step,values,get games(){return games;},get correct(){return correct;},get prediction(){return prediction;},get actual(){return actual;},get last(){return last;}};
}
export function createSpaceGame(seed:number,bank?:ReturnType<typeof createSceneBandit>){
  let ended=false;const random=rng(seed);let ship=2,objects:{lane:number;y:number}[]=[],ticks=0,score=0,best=0,games=0,policy=0,last='READY';
  function reset(){ended=false;ship=2;objects=[];ticks=score=0;policy=bank?bank.choose(random):0;}
  function step(){if(ended){reset();return;}ticks++;if(ticks%Math.max(2,5-Math.ceil(bankLevel(bank)/2))===0)objects.push({lane:Math.floor(random()*5),y:0});const options=[ship-1,ship,ship+1].filter(v=>v>=0&&v<5);ship=options.reduce((a,b)=>{const value=(n:number)=>-objects.reduce((s,o)=>s+(o.lane===n?Math.max(0,o.y-(policy===1?.15:.4))*10:0),0)-Math.abs(n-2)*(policy===2?.7:.15)+(n===ship?.25:0);return value(b)>value(a)?b:a;});for(const o of objects)o.y+=.075+.009*bankLevel(bank);if(objects.some(o=>o.y>.8&&o.y<1&&o.lane===ship)||ticks>=180){best=Math.max(best,score);games++;last=ticks>=180?'CLEAR':'COLLISION';bank?.observe(policy,ticks>=180?1:Math.min(1,score/35)-1);ended=true;return;}score+=objects.filter(o=>o.y>=1).length;objects=objects.filter(o=>o.y<1);}
  reset();return {step,get ended(){return ended;},get ship(){return ship;},get objects(){return objects;},get score(){return score;},get best(){return best;},get games(){return games;},get last(){return last;}};
}
// Card-table simulations: finite shoes, no cash, wagering, networking or external inputs.
function shuffledCards(random:()=>number,decks=1){const a=Array.from({length:52*decks},(_,i)=>i);for(let i=a.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
export function blackjackTotal(cards:number[]){let total=0,aces=0;for(const v of cards){const r=v%13+2;total+=r===14?11:Math.min(10,r);if(r===14)aces++;}while(total>21&&aces){total-=10;aces--;}return total;}
export function createBlackjackGame(seed:number,bank?:ReturnType<typeof createSceneBandit>){
  const random=rng(seed),wins=[0,0,0];let shoe:number[]=[],player:number[]=[],dealer:number[]=[],stage=0,games=0,policy=0,last='READY',action='DEAL';
  function reset(){shoe=shuffledCards(random,Math.min(4,bankLevel(bank)));player=[shoe.pop()!,shoe.pop()!];dealer=[shoe.pop()!,shoe.pop()!];policy=bank?bank.choose(random):0;stage=0;action='DEAL';}
  function finish(w:number){wins[w]++;games++;last=w===0?'PUSH':w===1?'PLAYER WINS':'DEALER WINS';bank?.observe(policy,w===0?0:w===1?1:-1);stage=2;}
  function step(){if(stage===2){reset();return;}const p=blackjackTotal(player),d=blackjackTotal(dealer);if(stage===0){if(player.length===2&&dealer.length===2&&(p===21||d===21)){finish(p===d?0:p===21?1:2);return;}const up=dealer[0]%13+2,threshold=bankLevel(bank)>=3&&p>=12&&p<=16&&up>=2&&up<=6?12:[16,17,18,15][policy];if(p<threshold){player.push(shoe.pop()!);action='PLAYER HITS';if(blackjackTotal(player)>21)finish(2);return;}stage=1;action='PLAYER STANDS';return;}if(d<17){dealer.push(shoe.pop()!);action='DEALER HITS';return;}action='DEALER STANDS';finish(d>21||p>d?1:p===d?0:2);}
  reset();return {step,wins,get games(){return games;},get player(){return player;},get dealer(){return dealer;},get stage(){return stage;},get action(){return action;},get last(){return last;}};
}
export function baccaratTotal(cards:number[]){return cards.reduce((s,c)=>{const r=c%13+2;return s+(r===14?1:r>=10?0:r);},0)%10;}
export function createBaccaratGame(seed:number,bank?:ReturnType<typeof createSceneBandit>){
  const random=rng(seed),wins=[0,0,0];let shoe:number[]=[],player:number[]=[],dealer:number[]=[],stage=0,games=0,correct=0,prediction=1,last='READY',action='DEAL';
  function reset(){shoe=shuffledCards(random,bankLevel(bank));player=[shoe.pop()!,shoe.pop()!];dealer=[shoe.pop()!,shoe.pop()!];prediction=bank?bank.choose(random):Math.floor(random()*3);stage=0;action='DEAL';}
  function step(){if(stage===2){reset();return;}if(stage===0){const p=baccaratTotal(player),b=baccaratTotal(dealer);if(p<8&&b<8){let third=-1;if(p<=5){const card=shoe.pop()!;player.push(card);third=baccaratTotal([card]);}const draw=third<0?b<=5:b<=2||(b===3&&third!==8)||(b===4&&third>=2&&third<=7)||(b===5&&third>=4&&third<=7)||(b===6&&third>=6&&third<=7);if(draw)dealer.push(shoe.pop()!);}stage=1;action='DRAW RULES COMPLETE';return;}const p=baccaratTotal(player),b=baccaratTotal(dealer),w=p===b?0:p>b?1:2;wins[w]++;games++;if(w===prediction)correct++;bank?.observe(prediction,w===prediction?1:-1);last=w===0?'TIE':w===1?'PLAYER WINS':'BANKER WINS';stage=2;action='SHOWDOWN';}
  reset();return {step,wins,get games(){return games;},get correct(){return correct;},get prediction(){return prediction;},get player(){return player;},get dealer(){return dealer;},get stage(){return stage;},get action(){return action;},get last(){return last;}};
}
export function bestHoldemRank(cards:number[]){if(cards.length!==7||new Set(cards).size!==7||cards.some(c=>!Number.isInteger(c)||c<0||c>=52))throw new Error('Expected seven distinct standard cards');let best=0;for(let i=0;i<7;i++)for(let j=i+1;j<7;j++)best=Math.max(best,pokerRank(cards.filter((_,k)=>k!==i&&k!==j)));return best;}
export function createHoldemGame(seed:number,bank?:GameBank){
  const random=rng(seed),wins=[0,0,0];let shoe:number[]=[],hands:number[][]=[[],[]],community:number[]=[],stage=0,games=0,policies=[0,0],actions=['DEALT','DEALT'],last='READY';
  function reset(){shoe=shuffledCards(random);hands=[[shoe.pop()!,shoe.pop()!],[shoe.pop()!,shoe.pop()!]];community=[];stage=0;policies=[pickGamePolicy(bank,0,random),pickGamePolicy(bank,1,random)];actions=['DEALT','DEALT'];}
  function finish(w:number){wins[w]++;games++;last=w===0?'SPLIT':`P${w} WINS`;gameReward(bank,policies,w);stage=4;}
  function step(){if(stage===4){reset();return;}if(stage===0){shoe.pop();community.push(shoe.pop()!,shoe.pop()!,shoe.pop()!);stage=1;}else if(stage<3){shoe.pop();community.push(shoe.pop()!);stage++;}else{const a=bestHoldemRank([...hands[0],...community]),b=bestHoldemRank([...hands[1],...community]);finish(a===b?0:a>b?1:2);actions=['SHOW','SHOW'];return;}for(let i=0;i<2;i++){const p=policies[i],cards=[...hands[i],...community],ranks=cards.map(v=>v%13+2);const pair=new Set(ranks).size<ranks.length;const strength=pair?2:Math.max(...hands[i].map(v=>v%13+2))/14;actions[i]=bankLevel(bank)>=3&&p===0&&stage===3&&strength<.65?'FOLD':p===1&&strength<.75?'FOLD':p===2&&strength<.9?'FOLD':p===3&&stage===3&&strength<2?'FOLD':'CONTINUE';}if(actions[0]==='FOLD'&&actions[1]==='FOLD')finish(0);else if(actions[0]==='FOLD')finish(2);else if(actions[1]==='FOLD')finish(1);}
  reset();return {step,wins,get games(){return games;},get hands(){return hands;},get community(){return community;},get stage(){return stage;},get actions(){return actions;},get last(){return last;}};
}
// Bounded arcade display: invented countries on a non-geographic map.
const ARCADE_NATIONS=['NORDEN','VESPER','ORION','ASTER','MERIDIAN','SOLARA'] as const;
// Hand-drawn alternate geography: shared borders, irregular coastlines and peninsulas.
// All coordinates are normalized artwork, unrelated to actual countries or targets.
const ARCADE_REGIONS:readonly (readonly (readonly [number,number])[])[]=[
 [[.055,.29],[.09,.19],[.15,.17],[.17,.10],[.25,.13],[.29,.07],[.36,.12],[.39,.20],[.35,.27],[.38,.32],[.31,.36],[.25,.33],[.20,.39],[.14,.34],[.09,.36]],
 [[.14,.34],[.20,.39],[.25,.33],[.31,.36],[.38,.32],[.43,.41],[.39,.49],[.43,.57],[.34,.60],[.30,.55],[.25,.61],[.19,.57],[.17,.51],[.12,.48],[.09,.40],[.09,.36]],
 [[.19,.57],[.25,.61],[.30,.55],[.34,.60],[.43,.57],[.45,.64],[.40,.69],[.41,.77],[.35,.84],[.32,.93],[.26,.87],[.24,.78],[.19,.72],[.22,.65]],
 [[.53,.22],[.58,.15],[.65,.17],[.68,.09],[.75,.12],[.80,.08],[.87,.17],[.91,.21],[.86,.31],[.80,.28],[.75,.35],[.69,.31],[.64,.36],[.59,.30],[.54,.33]],
 [[.54,.33],[.59,.30],[.64,.36],[.69,.31],[.75,.35],[.80,.28],[.86,.31],[.91,.21],[.96,.31],[.92,.38],[.95,.44],[.87,.48],[.85,.56],[.79,.50],[.75,.57],[.69,.52],[.63,.56],[.59,.48],[.54,.46],[.51,.39]],
 [[.59,.48],[.63,.56],[.69,.52],[.75,.57],[.79,.50],[.85,.56],[.87,.65],[.82,.70],[.85,.76],[.78,.83],[.73,.91],[.67,.84],[.65,.75],[.60,.70],[.57,.61],[.54,.56]]
];
const ARCADE_CENTERS:readonly (readonly [number,number])[]=[[.24,.24],[.26,.46],[.32,.72],[.73,.23],[.74,.43],[.72,.69]];
export function worldAnimationInterval(experience:number){
  const n=Number.isFinite(experience)?Math.max(0,experience):0;
  return Math.max(.24,.8/(1+Math.log1p(n/100)*.28));
}
function arcadeSite(region:number,random:()=>number){const [x,y]=ARCADE_CENTERS[region];return {x:x+(random()-.5)*.075,y:y+(random()-.5)*.065};}

export function createFictionalWorld(seed:number){
  const random=rng(seed),damage=[0,0],scores=[0,0,0],nationWins=Array(ARCADE_NATIONS.length).fill(0) as number[];
  let actor=0,phase=0,rounds=0,exchanges=0,status='READY',pair=[0,1],lastWinner=-1;
  let sites:{x:number;y:number}[]=[];
  function reset(){damage.fill(0);exchanges=0;actor=random()<.5?0:1;phase=0;const first=Math.floor(random()*ARCADE_NATIONS.length);pair=[first,(first+1+Math.floor(random()*(ARCADE_NATIONS.length-1)))%ARCADE_NATIONS.length];sites=pair.map(i=>arcadeSite(i,random));status='NEW ROUND';}
  function step(){if(phase===3){reset();return;}if(phase===0){phase=1;status=ARCADE_NATIONS[pair[actor]]+(exchanges?' RETURN':' LAUNCH');return;}if(phase===1){phase=2;damage[1-actor]++;exchanges++;status=ARCADE_NATIONS[pair[1-actor]]+' IMPACT';return;}if(exchanges>=6){const winner=damage[0]===damage[1]?2:damage[0]<damage[1]?0:1;scores[winner]++;rounds++;phase=3;lastWinner=winner===2?-1:pair[winner];if(lastWinner>=0)nationWins[lastWinner]++;status=winner===2?'ROUND DRAW':ARCADE_NATIONS[lastWinner]+' WINS';return;}actor=1-actor; // reciprocal display; occasional same-side bonus yields decisive arcade rounds
    if(random()<.24)actor=1-actor;phase=0;status='NEXT EXCHANGE';sites[1-actor]=arcadeSite(pair[1-actor],random);}
  reset();return {step,damage,scores,nationWins,get actor(){return actor;},get phase(){return phase;},get rounds(){return rounds;},get status(){return status;},get pair(){return pair;},get sites(){return sites;},get names(){return pair.map(i=>ARCADE_NATIONS[i]);},get lastWinner(){return lastWinner;}};
}
// Internally generated, short digest-prefix matching only. No external targets,
// credentials, full SHA inversion, hardware acceleration, or persisted inputs.
export function createDigestPuzzle(seed:number,bank?:ReturnType<typeof createSceneBandit>){
  const random=rng(seed),algorithms=['SHA-256','SHA-384','SHA-512'] as const;let algorithm:typeof algorithms[number]='SHA-256',bits=4,attempts=0,solved=0,rounds=0,busy=false,target=-1,latest='',status='READY',nonce=0,policy=0,salt=0;
  const mask=(value:Uint8Array)=>((value[0]<<8)|value[1])>>>(16-bits);const encode=(n:number)=>new TextEncoder().encode(`SM-R5-ARTWORK:${salt}:${n}`);
  async function step(){if(busy)return;if(!globalThis.crypto?.subtle){status='SHA UNAVAILABLE';return;}busy=true;try{if(target<0){algorithm=algorithms[Math.floor(random()*algorithms.length)];bits=Math.min(10,4+Math.max(Math.floor(solved/6),bankLevel(bank)-1));attempts=0;nonce=0;salt=Math.floor(random()*0x100000000);policy=bank?bank.choose(random):0;target=mask(new Uint8Array(await crypto.subtle.digest(algorithm,encode(Math.floor(random()*65536)))));status='SEARCHING SYNTHETIC PREFIX';return;}const n=policy===1?nonce*2+1:policy===2?(nonce*40503+17)%65536:nonce;nonce++;const digest=new Uint8Array(await crypto.subtle.digest(algorithm,encode(n)));attempts++;latest=Array.from(digest.slice(0,6),b=>b.toString(16).padStart(2,'0')).join('');if(mask(digest)===target||attempts>=4096){const ok=mask(digest)===target;rounds++;if(ok)solved++;bank?.observe(policy,ok?Math.min(1,2**bits/attempts/2):0);status=ok?'PREFIX MATCH (NOT FULL HASH)':'BUDGET EXHAUSTED';target=-1;}}catch{status='SHA UNAVAILABLE';}finally{busy=false;}}
  return {step,get algorithm(){return algorithm;},get bits(){return bits;},get attempts(){return attempts;},get solved(){return solved;},get rounds(){return rounds;},get target(){return target;},get latest(){return latest;},get status(){return status;}};
}

// Natural Earth 1:110m low-resolution country outlines, public domain. Simplified.
const WORLD_RINGS:number[][][]=[[[33.9,-1.0],[39.2,-4.7],[39.2,-8.5],[40.3,-10.3],[39.5,-10.9],[34.6,-11.5],[33.7,-9.4],[30.7,-8.3],[29.6,-6.5],[29.3,-4.5],[30.8,-3.4],[30.4,-1.1],[33.9,-1.0]],[[-8.7,27.7],[-8.7,25.9],[-12.0,25.9],[-12.9,21.3],[-17.1,21.0],[-14.8,21.5],[-11.4,26.9],[-8.7,27.7]],[[-122.8,49.0],[-127.4,50.8],[-127.9,52.3],[-130.5,54.3],[-130.0,55.9],[-135.5,59.8],[-137.5,58.9],[-141.0,60.3],[-141.0,69.7],[-136.5,68.9],[-128.1,70.5],[-125.8,69.5],[-124.4,70.2],[-124.3,69.4],[-115.2,68.9],[-113.9,68.4],[-115.3,67.9],[-113.5,67.7],[-108.9,67.4],[-107.8,67.9],[-108.8,68.3],[-108.2,68.7],[-106.2,68.8],[-101.5,67.6],[-97.7,68.6],[-96.1,68.2],[-96.1,67.3],[-94.2,69.1],[-96.5,70.1],[-95.2,71.9],[-92.9,71.3],[-91.5,70.2],[-92.4,69.7],[-90.5,69.5],[-90.6,68.5],[-89.2,69.3],[-88.0,68.6],[-87.4,67.2],[-85.5,69.9],[-82.6,69.7],[-81.3,69.2],[-81.4,67.1],[-85.8,66.6],[-87.3,64.8],[-90.7,63.6],[-94.2,60.9],[-94.7,58.9],[-93.2,58.8],[-92.3,57.1],[-82.3,55.1],[-82.1,53.3],[-79.9,51.2],[-78.6,52.6],[-79.8,54.7],[-76.5,56.5],[-78.5,58.8],[-77.3,59.9],[-78.1,62.3],[-73.8,62.4],[-69.6,61.1],[-69.3,59.0],[-67.6,58.2],[-64.6,60.3],[-61.4,57.0],[-61.8,56.3],[-57.3,54.6],[-55.7,52.1],[-60.0,50.2],[-66.4,50.2],[-71.1,46.8],[-65.1,49.2],[-64.2,48.7],[-65.1,48.1],[-64.5,46.2],[-61.5,45.9],[-60.5,47.0],[-59.8,45.9],[-65.4,43.5],[-66.2,44.5],[-64.4,45.3],[-67.1,45.1],[-67.8,47.1],[-69.2,47.4],[-71.5,45.0],[-74.9,45.0],[-82.4,41.7],[-83.1,42.0],[-82.1,43.6],[-82.6,45.3],[-88.4,48.3],[-91.6,48.1],[-94.8,49.4],[-122.8,49.0]],[[-84.0,62.5],[-83.3,62.9],[-81.9,62.9],[-83.1,62.2],[-84.0,62.5]],[[-78.4,72.9],[-80.8,73.7],[-76.3,72.8],[-78.4,72.9]],[[-93.6,75.0],[-94.2,74.6],[-96.8,74.9],[-94.9,75.6],[-93.6,75.0]],[[-98.6,78.9],[-95.6,78.4],[-97.3,77.9],[-98.6,78.9]],[[-79.8,74.9],[-92.4,74.8],[-93.9,76.3],[-97.1,76.8],[-81.1,75.7],[-79.8,74.9]],[[-112.7,78.1],[-109.9,78.0],[-113.5,77.7],[-112.7,78.1]],[[-55.6,51.3],[-56.8,49.8],[-53.5,49.2],[-53.1,46.7],[-54.2,47.8],[-55.4,46.9],[-59.3,47.6],[-57.4,50.7],[-55.6,51.3]],[[-85.9,65.7],[-81.6,64.0],[-80.1,63.7],[-87.2,63.5],[-85.9,65.7]],[[-80.7,72.1],[-68.8,70.5],[-67.0,69.2],[-68.8,68.7],[-61.9,66.9],[-63.9,65.0],[-68.0,66.3],[-64.7,63.4],[-65.0,62.7],[-68.8,63.7],[-66.2,61.9],[-68.9,62.3],[-74.8,64.7],[-78.6,64.6],[-74.0,65.5],[-72.7,67.3],[-73.3,68.1],[-79.0,70.2],[-88.7,70.4],[-89.5,70.8],[-88.5,71.2],[-89.9,71.2],[-90.2,72.2],[-85.8,73.8],[-86.6,73.2],[-85.8,72.5],[-82.3,73.8],[-80.7,72.1]],[[-96.0,73.4],[-92.4,74.1],[-90.5,73.9],[-95.4,72.1],[-96.0,73.4]],[[-122.9,76.1],[-119.1,77.5],[-116.2,77.6],[-117.1,76.5],[-122.9,76.1]],[[-133.1,53.4],[-131.7,54.1],[-131.2,52.2],[-133.1,53.4]],[[-105.5,79.3],[-100.8,78.8],[-99.7,77.9],[-105.2,78.4],[-104.2,78.7],[-105.5,79.3]],[[-123.5,48.5],[-125.7,48.8],[-128.4,50.8],[-125.8,50.3],[-123.5,48.5]],[[-124.9,74.3],[-117.6,74.2],[-115.5,73.5],[-123.1,70.9],[-125.9,71.9],[-123.9,73.7],[-124.9,74.3]],[[-109.6,76.8],[-105.7,75.5],[-112.2,74.4],[-113.9,74.7],[-111.8,75.2],[-117.7,75.2],[-115.4,76.5],[-109.1,75.5],[-110.5,76.4],[-109.6,76.8]],[[-106.5,73.1],[-101.1,69.6],[-102.7,69.5],[-102.4,68.8],[-113.3,68.5],[-117.3,70.0],[-112.4,70.4],[-117.9,70.5],[-116.1,71.3],[-119.4,71.6],[-115.2,73.3],[-109.9,73.0],[-108.2,71.7],[-108.4,73.1],[-106.5,73.1]],[[-100.4,72.7],[-101.5,73.4],[-97.4,73.8],[-98.1,73.0],[-96.5,72.6],[-98.4,71.3],[-102.5,72.5],[-100.4,72.7]],[[-106.6,73.6],[-105.3,73.6],[-104.5,73.4],[-105.4,72.8],[-106.6,73.6]],[[-102.6,76.3],[-97.7,76.3],[-98.2,75.0],[-102.5,75.6],[-102.6,76.3]],[[-96.7,80.2],[-92.4,81.3],[-85.8,79.3],[-92.9,78.3],[-94.0,78.8],[-93.1,79.4],[-96.7,80.2]],[[-91.6,81.9],[-79.3,83.1],[-61.9,82.6],[-71.2,79.8],[-76.9,79.3],[-75.4,78.5],[-80.6,76.2],[-89.5,76.5],[-87.8,77.2],[-88.3,77.9],[-85.0,77.5],[-88.0,78.4],[-85.1,79.3],[-86.9,80.3],[-81.8,80.5],[-87.6,80.5],[-91.6,81.9]],[[-75.2,67.4],[-77.0,67.1],[-77.2,67.6],[-75.9,68.3],[-75.2,67.4]],[[-98.2,70.1],[-96.3,68.8],[-99.8,69.4],[-98.2,70.1]],[[-122.8,49.0],[-94.8,49.4],[-91.6,48.1],[-88.4,48.3],[-82.6,45.3],[-82.7,41.7],[-74.9,45.0],[-71.5,45.0],[-69.2,47.4],[-67.8,47.1],[-67.0,44.8],[-70.1,43.7],[-70.8,42.3],[-70.0,41.6],[-73.7,40.9],[-71.9,40.9],[-74.0,40.8],[-74.9,38.9],[-75.5,39.5],[-75.1,38.4],[-75.9,37.2],[-76.4,39.1],[-77.0,38.2],[-75.7,35.6],[-81.3,31.4],[-80.4,25.2],[-81.7,25.9],[-83.7,29.9],[-86.4,30.4],[-89.6,30.2],[-89.4,29.2],[-94.7,29.5],[-97.1,27.8],[-97.5,25.8],[-99.0,26.4],[-101.0,29.4],[-103.9,29.3],[-106.5,31.8],[-111.0,31.3],[-117.1,32.5],[-120.6,34.6],[-124.4,40.3],[-123.9,45.5],[-124.7,48.2],[-122.6,47.1],[-122.8,49.0]],[[-154.7,57.5],[-152.1,57.6],[-154.5,57.0],[-154.7,57.5]],[[-141.0,69.7],[-141.0,60.3],[-137.5,58.9],[-135.5,59.8],[-130.0,55.9],[-130.5,54.8],[-134.1,58.1],[-136.6,58.2],[-139.9,59.5],[-147.1,60.9],[-151.7,59.2],[-150.6,61.3],[-158.4,56.0],[-164.9,54.6],[-158.7,57.0],[-157.0,58.9],[-162.0,58.7],[-162.5,60.0],[-165.3,60.5],[-165.7,62.1],[-160.8,63.8],[-161.5,64.4],[-160.8,64.8],[-165.0,64.4],[-168.1,65.7],[-164.5,66.6],[-161.7,66.1],[-166.8,68.4],[-166.2,68.9],[-156.6,71.4],[-141.0,69.7]],[[-171.7,63.8],[-170.5,63.7],[-168.7,63.3],[-169.5,63.0],[-171.7,63.8]],[[87.4,49.2],[85.2,47.0],[83.2,47.3],[82.5,45.5],[80.0,44.9],[80.9,43.2],[80.3,42.3],[74.2,43.3],[71.2,42.7],[68.6,40.7],[66.7,41.2],[64.9,43.7],[62.0,43.5],[58.5,45.6],[55.9,45.0],[56.0,41.3],[54.1,42.3],[52.5,41.8],[50.3,44.6],[53.0,45.3],[53.0,46.9],[49.1,46.4],[46.5,48.4],[47.5,50.5],[48.6,49.9],[50.8,51.7],[55.7,50.6],[61.3,50.8],[60.0,52.0],[61.7,53.0],[61.4,54.0],[69.1,55.4],[73.4,53.5],[76.9,54.5],[80.0,50.9],[83.4,51.1],[87.4,49.2]],[[56.0,41.3],[55.9,45.0],[58.5,45.6],[62.0,43.5],[64.9,43.7],[66.7,41.2],[68.3,40.7],[71.0,42.3],[70.4,41.5],[73.1,40.9],[71.8,40.1],[69.3,40.7],[67.7,39.6],[67.8,37.1],[58.6,42.8],[56.0,41.3]],[[141.0,-2.6],[147.6,-6.1],[147.2,-7.4],[150.7,-10.6],[147.9,-10.1],[144.7,-7.6],[142.6,-9.3],[141.0,-9.1],[141.0,-2.6]],[[150.9,-2.5],[152.8,-4.8],[150.7,-2.7],[150.9,-2.5]],[[151.3,-5.8],[149.7,-6.3],[148.3,-5.7],[150.8,-5.5],[152.1,-4.1],[151.3,-5.8]],[[141.0,-2.6],[141.0,-9.1],[137.6,-8.4],[138.7,-7.3],[137.9,-5.4],[133.7,-3.5],[133.0,-4.1],[132.0,-2.8],[133.7,-2.2],[130.5,-0.9],[134.0,-0.8],[135.5,-3.4],[137.4,-1.7],[141.0,-2.6]],[[125.0,-8.9],[124.4,-10.1],[123.5,-10.2],[124.0,-9.3],[125.0,-8.9]],[[117.9,4.1],[117.3,3.2],[119.0,0.9],[117.8,0.8],[116.1,-4.0],[110.2,-2.9],[109.0,0.4],[109.7,2.0],[110.5,0.8],[113.8,1.2],[115.9,4.3],[117.9,4.1]],[[127.9,-3.4],[130.5,-3.1],[130.8,-3.9],[127.9,-3.4]],[[127.9,2.2],[128.7,1.1],[128.1,-0.9],[127.4,1.0],[127.9,2.2]],[[120.9,1.3],[125.2,1.4],[123.7,0.2],[120.2,0.2],[120.0,-0.5],[120.9,-1.4],[123.3,-0.6],[121.5,-1.9],[123.2,-5.3],[121.5,-4.6],[121.0,-2.6],[119.8,-5.7],[118.8,-2.8],[119.8,0.2],[120.9,1.3]],[[119.9,-8.8],[122.0,-8.5],[122.9,-8.1],[122.8,-8.6],[119.9,-8.8]],[[117.9,-8.1],[119.1,-8.7],[116.7,-9.0],[117.9,-8.1]],[[106.1,-5.9],[112.6,-6.9],[115.7,-8.4],[105.4,-6.9],[106.1,-5.9]],[[97.5,5.2],[106.1,-3.1],[105.8,-5.9],[102.6,-4.2],[95.3,5.5],[97.5,5.2]],[[-68.6,-52.6],[-67.8,-53.9],[-65.0,-54.7],[-68.6,-54.9],[-68.6,-52.6]],[[-57.6,-30.2],[-58.5,-34.4],[-56.8,-36.9],[-59.2,-38.7],[-62.3,-38.8],[-62.7,-41.0],[-65.1,-41.1],[-63.5,-42.6],[-65.2,-43.5],[-65.6,-45.0],[-67.3,-45.6],[-67.6,-46.3],[-65.6,-47.2],[-69.1,-50.7],[-68.1,-52.3],[-71.9,-52.0],[-73.4,-49.3],[-71.2,-44.8],[-72.1,-42.3],[-69.8,-34.2],[-70.5,-31.4],[-68.3,-26.9],[-68.4,-24.5],[-66.3,-21.8],[-64.4,-22.8],[-62.8,-22.0],[-57.8,-25.2],[-58.6,-27.1],[-55.7,-27.4],[-54.1,-25.5],[-53.6,-26.9],[-57.6,-30.2]],[[-68.6,-52.6],[-68.6,-54.9],[-67.0,-54.9],[-68.1,-55.6],[-74.7,-52.8],[-71.1,-54.1],[-68.6,-52.6]],[[-69.6,-17.6],[-67.8,-22.9],[-67.0,-23.0],[-68.4,-24.5],[-68.3,-26.9],[-70.5,-31.4],[-69.8,-34.2],[-72.1,-42.3],[-71.2,-44.8],[-73.4,-49.3],[-71.9,-52.0],[-68.6,-52.3],[-71.4,-53.9],[-74.9,-52.3],[-75.6,-48.7],[-74.1,-46.9],[-75.6,-46.6],[-74.4,-44.1],[-73.2,-44.5],[-72.7,-42.4],[-74.3,-43.2],[-73.6,-37.2],[-71.4,-32.4],[-70.4,-18.3],[-69.6,-17.6]],[[29.3,-4.5],[30.7,-8.3],[28.7,-8.5],[28.4,-11.8],[29.6,-12.2],[29.7,-13.3],[27.2,-11.6],[22.2,-11.1],[21.7,-7.3],[17.5,-8.1],[16.3,-5.9],[12.2,-5.8],[16.0,-3.5],[19.5,5.0],[22.4,4.0],[25.7,5.3],[29.7,4.6],[31.2,2.2],[29.9,0.6],[29.3,-4.5]],[[41.6,-1.7],[41.0,2.8],[42.1,4.2],[45.0,5.0],[48.9,9.5],[48.9,11.4],[51.1,12.0],[48.6,5.3],[41.6,-1.7]],[[39.2,-4.7],[33.9,-1.0],[35.0,1.9],[34.0,4.2],[35.3,5.5],[38.1,3.6],[41.9,3.9],[41.0,2.8],[41.6,-1.7],[39.2,-4.7]],[[24.6,8.2],[23.8,8.7],[23.5,9.0],[21.9,12.6],[23.0,15.7],[23.9,15.6],[23.9,20.0],[25.0,20.0],[25.0,22.0],[36.9,22.0],[38.4,18.0],[36.9,17.0],[34.0,8.7],[32.7,12.2],[31.4,9.8],[26.8,9.5],[25.1,10.3],[23.9,8.6],[24.6,8.2]],[[23.8,19.6],[23.9,15.6],[23.0,15.7],[21.9,12.6],[22.9,11.1],[18.0,7.9],[15.3,7.4],[14.0,9.5],[15.5,10.0],[13.5,14.4],[15.2,16.6],[15.9,20.4],[14.9,22.9],[15.9,23.4],[23.8,19.6]],[[-71.7,19.7],[-71.7,18.0],[-74.5,18.3],[-72.3,18.7],[-73.2,19.9],[-71.7,19.7]],[[-71.4,17.6],[-71.6,19.9],[-68.3,18.6],[-71.4,17.6]],[[49.1,46.4],[46.7,44.6],[48.6,41.8],[47.8,41.2],[36.7,45.2],[39.1,47.0],[38.3,47.5],[39.7,47.9],[40.1,49.6],[35.4,50.6],[33.8,52.3],[31.8,52.1],[31.3,53.1],[32.7,53.4],[30.9,55.6],[28.2,56.2],[27.3,57.5],[29.1,60.0],[28.1,60.5],[31.5,62.9],[30.0,63.6],[30.2,65.8],[29.1,66.9],[30.0,67.7],[28.6,69.1],[32.1,69.9],[41.1,67.5],[38.4,66.0],[33.2,66.6],[34.8,65.9],[34.9,64.4],[37.0,63.8],[37.2,65.1],[39.6,64.5],[40.4,64.8],[39.8,65.5],[42.1,66.5],[43.9,66.1],[44.5,66.8],[43.5,68.6],[46.3,68.2],[46.8,67.7],[45.6,67.0],[46.3,66.7],[53.7,68.9],[54.5,68.8],[53.5,68.2],[59.9,68.3],[61.1,68.9],[60.6,69.9],[68.5,68.1],[69.2,68.6],[66.9,69.5],[66.7,71.0],[69.9,73.0],[72.8,72.2],[71.8,71.4],[73.7,68.4],[71.3,66.3],[72.4,66.2],[75.1,67.8],[74.9,69.0],[73.6,69.6],[74.4,70.6],[73.1,71.4],[74.9,72.1],[74.7,72.8],[76.4,71.2],[75.9,71.9],[77.6,72.3],[81.5,71.8],[80.5,73.6],[86.8,73.9],[86.0,74.5],[87.2,75.1],[100.8,76.4],[104.4,77.7],[107.2,76.5],[114.1,75.8],[109.4,74.2],[123.2,73.0],[123.3,73.7],[127.0,73.6],[131.3,70.8],[132.3,71.8],[139.9,71.5],[139.1,72.4],[140.5,72.8],[149.5,72.2],[153.0,70.8],[159.0,70.9],[160.9,69.4],[167.8,69.6],[169.6,68.7],[170.8,69.0],[170.5,70.1],[180.0,69.0],[180.0,65.0],[177.4,64.6],[179.2,62.3],[173.7,61.7],[170.3,59.9],[168.9,60.6],[163.5,59.9],[162.0,58.2],[163.2,57.6],[162.1,54.9],[156.8,51.0],[155.4,55.4],[155.9,56.8],[163.7,61.1],[164.5,62.6],[160.1,60.5],[159.3,61.8],[156.7,61.4],[154.2,59.8],[155.0,59.1],[142.2,59.0],[135.1,54.7],[139.9,54.2],[141.3,53.1],[140.1,48.4],[134.9,43.4],[130.8,42.2],[131.0,45.0],[133.1,45.1],[135.0,48.5],[131.0,47.8],[127.7,49.8],[125.9,52.8],[123.6,53.5],[120.2,52.8],[120.7,52.0],[117.9,49.5],[114.4,50.2],[108.5,49.3],[98.9,52.0],[97.3,49.7],[92.2,50.8],[87.4,49.2],[83.4,51.1],[80.0,50.9],[76.9,54.5],[73.4,53.5],[69.1,55.4],[61.4,54.0],[61.7,53.0],[60.0,52.0],[61.3,50.8],[55.7,50.6],[50.8,51.7],[48.6,49.9],[47.5,50.5],[46.5,48.4],[49.1,46.4]],[[91.2,80.3],[95.9,81.3],[100.2,79.8],[99.9,78.9],[97.8,78.8],[91.2,80.3]],[[101.3,79.2],[105.4,78.7],[99.4,77.9],[101.3,79.2]],[[137.0,75.3],[141.5,76.1],[145.1,75.6],[139.0,74.6],[137.0,75.3]],[[148.2,75.3],[150.7,75.1],[146.1,75.2],[148.2,75.3]],[[139.9,73.4],[142.1,73.9],[143.6,73.2],[142.1,73.2],[139.9,73.4]],[[44.8,80.6],[50.0,80.9],[51.5,80.7],[47.6,80.0],[44.8,80.6]],[[22.7,54.3],[20.9,54.3],[19.7,54.4],[21.3,55.2],[22.7,54.3]],[[53.5,73.7],[61.2,76.3],[68.9,76.5],[58.5,74.3],[55.4,72.4],[57.5,70.7],[51.6,71.5],[54.4,73.6],[53.5,73.7]],[[142.2,54.2],[144.7,49.0],[143.2,49.3],[142.6,47.9],[143.5,46.1],[142.7,46.7],[142.1,46.0],[141.7,53.3],[142.2,54.2]],[[-180.0,69.0],[-174.3,66.3],[-174.6,67.1],[-171.9,66.9],[-169.9,66.0],[-172.5,65.4],[-173.0,64.3],[-178.7,66.1],[-180.0,65.0],[-180.0,69.0]],[[-177.6,71.3],[-180.0,70.8],[-180.0,71.5],[-177.6,71.3]],[[32.5,45.3],[33.7,46.2],[36.5,45.5],[33.9,44.4],[32.5,45.3]],[[-61.2,-51.9],[-58.6,-51.1],[-57.8,-51.5],[-59.4,-52.2],[-61.2,-51.9]],[[10.4,79.7],[17.0,80.1],[21.5,79.0],[15.9,76.8],[10.4,79.7]],[[31.1,69.6],[28.6,69.1],[29.0,69.8],[27.7,70.2],[24.7,68.6],[21.2,69.4],[18.0,68.6],[12.6,64.1],[12.3,60.1],[11.0,58.9],[5.7,58.6],[5.0,62.0],[19.2,69.8],[28.2,71.2],[31.3,70.5],[30.0,70.2],[31.1,69.6]],[[27.4,80.1],[23.0,79.4],[17.4,80.3],[22.9,80.7],[27.4,80.1]],[[24.7,77.9],[22.5,77.4],[20.7,77.7],[22.9,78.5],[24.7,77.9]],[[-46.8,82.6],[-27.1,83.5],[-20.8,82.7],[-31.9,82.2],[-12.2,81.3],[-20.0,80.2],[-17.7,80.1],[-19.7,78.8],[-18.5,77.0],[-21.7,76.6],[-19.8,76.1],[-19.6,75.2],[-20.7,75.2],[-19.4,74.3],[-23.6,73.3],[-22.3,72.2],[-24.8,72.3],[-21.8,70.7],[-25.5,71.4],[-25.2,70.8],[-26.4,70.2],[-22.3,70.1],[-39.8,65.5],[-42.8,62.7],[-43.4,60.1],[-48.3,60.9],[-51.6,63.6],[-54.0,67.2],[-50.9,69.9],[-54.7,69.6],[-54.4,70.8],[-51.4,70.6],[-55.8,71.7],[-54.7,72.6],[-58.6,75.5],[-68.5,76.1],[-71.4,77.0],[-66.8,77.4],[-73.3,78.0],[-65.7,79.4],[-68.0,80.1],[-62.7,81.8],[-50.4,82.4],[-44.5,81.7],[-46.8,82.6]],[[68.9,-48.6],[70.5,-49.1],[70.6,-49.3],[68.7,-49.8],[68.9,-48.6]],[[125.1,-9.4],[125.9,-8.4],[127.3,-8.4],[125.1,-9.4]],[[16.3,-28.6],[19.9,-28.5],[19.9,-24.8],[21.6,-26.7],[23.3,-25.3],[25.7,-25.5],[29.4,-22.1],[31.2,-22.3],[31.9,-24.4],[30.7,-26.7],[32.8,-26.7],[32.2,-28.8],[28.2,-32.8],[20.1,-34.8],[18.4,-34.1],[18.2,-31.7],[16.3,-28.6]],[[29.0,-29.0],[28.1,-30.5],[27.0,-29.9],[28.1,-28.9],[29.0,-29.0]],[[-117.1,32.5],[-111.0,31.3],[-106.5,31.8],[-103.9,29.3],[-101.7,29.8],[-99.0,26.4],[-97.1,25.9],[-97.9,22.4],[-95.9,18.8],[-94.4,18.1],[-91.4,18.9],[-90.3,21.0],[-87.1,21.5],[-87.8,18.3],[-91.0,17.8],[-90.5,16.1],[-91.7,16.1],[-92.2,14.5],[-93.9,15.9],[-96.6,15.7],[-103.5,18.3],[-105.5,19.9],[-106.0,22.8],[-112.2,29.0],[-113.1,31.2],[-114.9,31.4],[-109.4,23.4],[-109.9,22.8],[-115.1,27.7],[-114.2,28.6],[-117.1,32.5]],[[-57.6,-30.2],[-53.8,-32.0],[-53.8,-34.4],[-56.2,-34.9],[-58.4,-33.9],[-57.6,-30.2]],[[-53.4,-33.8],[-53.8,-32.0],[-57.6,-30.2],[-53.6,-26.1],[-54.6,-25.7],[-54.3,-24.0],[-55.4,-24.0],[-55.8,-22.4],[-57.9,-22.1],[-58.2,-16.3],[-60.2,-16.3],[-60.5,-13.8],[-65.4,-11.6],[-65.3,-9.8],[-70.5,-11.0],[-70.5,-9.5],[-72.2,-10.1],[-74.0,-7.5],[-72.9,-5.3],[-69.9,-4.3],[-69.8,1.7],[-67.5,2.0],[-65.5,0.8],[-63.4,2.2],[-64.8,4.1],[-63.1,3.8],[-60.7,5.2],[-59.0,1.3],[-56.0,2.5],[-52.9,2.1],[-51.3,4.2],[-50.0,1.7],[-50.4,-0.1],[-48.6,-0.2],[-48.6,-1.2],[-47.8,-0.6],[-44.9,-1.6],[-44.6,-2.7],[-40.0,-2.9],[-35.6,-5.1],[-34.7,-7.3],[-38.7,-13.1],[-40.9,-21.9],[-47.6,-24.9],[-48.9,-28.7],[-53.4,-33.8]],[[-69.5,-11.0],[-65.3,-9.8],[-65.4,-11.6],[-60.5,-13.8],[-60.2,-16.3],[-58.2,-16.3],[-57.9,-20.0],[-61.8,-19.6],[-62.7,-22.2],[-64.4,-22.8],[-66.3,-21.8],[-67.8,-22.9],[-69.6,-17.6],[-68.7,-12.6],[-69.5,-11.0]],[[-69.9,-4.3],[-72.9,-5.3],[-74.0,-7.5],[-72.2,-10.1],[-70.5,-9.5],[-70.5,-11.0],[-69.5,-11.0],[-68.7,-12.6],[-69.0,-16.5],[-70.4,-18.3],[-76.0,-14.6],[-81.4,-4.7],[-80.3,-3.4],[-80.4,-4.4],[-78.6,-4.5],[-75.1,-0.1],[-73.1,-2.3],[-70.0,-2.7],[-70.7,-3.7],[-69.9,-4.3]],[[-66.9,1.3],[-67.5,2.0],[-69.8,1.7],[-69.9,-4.3],[-70.7,-3.7],[-70.0,-2.7],[-73.1,-2.3],[-75.1,-0.1],[-77.4,0.4],[-79.0,1.7],[-77.1,3.8],[-77.5,8.5],[-74.9,11.1],[-71.4,12.4],[-73.3,9.2],[-72.0,7.0],[-67.3,6.1],[-67.8,2.8],[-66.9,1.3]],[[-77.4,8.7],[-77.9,7.2],[-79.1,9.0],[-80.9,7.2],[-82.9,8.1],[-82.9,9.5],[-81.4,8.8],[-79.0,9.6],[-77.4,8.7]],[[-82.5,9.6],[-83.0,8.2],[-85.9,10.9],[-83.7,10.9],[-82.5,9.6]],[[-83.7,10.9],[-85.7,11.1],[-87.7,12.9],[-83.1,15.0],[-83.7,10.9]],[[-83.1,15.0],[-87.3,13.0],[-89.4,14.4],[-87.9,15.9],[-85.0,16.0],[-83.1,15.0]],[[-89.4,14.4],[-87.7,13.8],[-87.9,13.1],[-90.1,13.7],[-89.4,14.4]],[[-92.2,14.5],[-91.7,16.1],[-90.5,16.1],[-91.0,17.8],[-89.1,17.8],[-89.2,15.9],[-88.2,15.7],[-89.4,14.4],[-90.1,13.7],[-92.2,14.5]],[[-89.1,17.8],[-88.1,18.3],[-88.9,15.9],[-89.2,15.9],[-89.1,17.8]],[[-60.7,5.2],[-63.1,3.8],[-64.8,4.1],[-63.4,2.2],[-66.3,0.7],[-67.8,2.8],[-67.3,6.1],[-72.0,7.0],[-73.3,9.2],[-72.9,10.5],[-72.0,11.6],[-71.3,11.8],[-72.1,9.9],[-71.3,9.1],[-71.4,11.0],[-69.9,12.2],[-68.2,10.6],[-61.9,10.7],[-62.7,10.4],[-59.8,8.4],[-61.4,6.0],[-60.7,5.2]],[[-56.5,1.9],[-59.6,1.8],[-60.0,5.0],[-61.4,6.0],[-59.8,8.4],[-57.1,6.0],[-58.0,4.1],[-56.5,1.9]],[[-54.5,2.3],[-56.5,1.9],[-57.6,3.3],[-57.1,6.0],[-54.0,5.8],[-54.5,2.3]],[[-51.7,4.2],[-52.9,2.1],[-54.5,2.3],[-54.0,5.8],[-51.7,4.2]],[[2.5,51.1],[8.1,49.0],[6.0,46.7],[7.4,43.7],[1.8,42.3],[-1.9,43.4],[-1.2,46.0],[-4.6,48.7],[-1.6,48.6],[-1.9,49.8],[-1.0,49.3],[2.5,51.1]],[[8.8,41.6],[9.4,43.0],[9.2,41.4],[8.8,41.6]],[[-75.4,-0.2],[-75.5,-1.6],[-78.6,-4.5],[-80.4,-4.4],[-79.8,-2.7],[-81.0,-2.2],[-80.9,-1.1],[-80.1,0.8],[-78.9,1.4],[-75.4,-0.2]],[[-78.3,18.2],[-76.9,18.4],[-76.2,17.9],[-78.3,18.2]],[[-82.3,23.2],[-78.3,22.5],[-74.2,20.3],[-77.8,19.9],[-77.1,20.4],[-78.7,21.6],[-81.8,22.6],[-85.0,21.9],[-82.3,23.2]],[[31.2,-22.3],[28.0,-21.5],[25.3,-17.7],[27.0,-17.9],[30.3,-15.5],[32.8,-16.7],[32.7,-20.3],[31.2,-22.3]],[[29.4,-22.1],[25.7,-25.5],[23.3,-25.3],[21.6,-26.7],[19.9,-24.8],[20.9,-18.3],[25.3,-17.7],[29.4,-22.1]],[[20.9,-18.3],[19.9,-28.5],[16.3,-28.6],[11.7,-17.3],[25.1,-17.6],[20.9,-18.3]],[[-16.7,13.6],[-17.6,14.7],[-16.1,16.5],[-14.6,16.6],[-12.2,14.6],[-11.5,12.4],[-16.7,12.4],[-16.8,13.2],[-13.8,13.5],[-16.7,13.6]],[[-11.5,12.4],[-11.7,15.4],[-5.5,15.5],[-6.5,25.0],[-4.9,25.0],[3.2,19.1],[4.3,19.2],[3.6,15.6],[-1.1,15.0],[-4.0,13.5],[-5.4,10.4],[-8.0,10.2],[-9.1,12.3],[-11.5,12.4]],[[-17.1,21.0],[-12.9,21.3],[-12.0,25.9],[-8.7,25.9],[-8.7,27.4],[-4.9,25.0],[-6.5,25.0],[-5.5,15.5],[-11.7,15.4],[-12.2,14.6],[-14.6,16.6],[-16.5,16.1],[-16.3,20.1],[-17.1,21.0]],[[2.7,6.3],[1.9,6.1],[0.8,10.5],[2.8,12.2],[3.8,10.7],[2.7,6.3]],[[14.9,22.9],[15.9,20.4],[15.2,16.6],[13.5,14.4],[14.6,13.3],[14.2,12.5],[13.1,13.6],[9.0,12.8],[5.4,13.9],[4.1,13.5],[3.6,11.7],[1.0,12.9],[0.4,14.9],[3.6,15.6],[4.3,19.2],[12.0,23.5],[14.9,22.9]],[[2.7,6.3],[4.4,13.7],[9.0,12.8],[13.1,13.6],[14.6,12.1],[11.7,7.0],[9.2,6.4],[8.5,4.8],[5.9,4.3],[4.3,6.3],[2.7,6.3]],[[14.5,12.9],[15.5,10.0],[14.0,9.5],[15.4,7.7],[14.5,4.7],[15.9,1.7],[9.6,2.3],[8.8,5.5],[10.1,7.0],[11.7,7.0],[14.5,12.9]],[[0.9,11.0],[1.9,6.1],[1.1,5.9],[-0.0,10.7],[0.9,11.0]],[[0.0,11.0],[1.1,5.9],[-2.9,5.0],[-2.9,11.0],[0.0,11.0]],[[-8.0,10.2],[-2.8,9.6],[-2.9,5.0],[-7.7,4.4],[-7.6,5.7],[-8.6,6.5],[-8.0,10.2]],[[-13.7,12.6],[-9.1,12.3],[-8.0,10.2],[-8.3,7.7],[-10.5,8.3],[-11.1,10.0],[-13.2,8.9],[-15.1,11.0],[-13.7,12.6]],[[-16.7,12.4],[-13.7,12.6],[-13.7,11.8],[-15.1,11.0],[-16.7,12.4]],[[-8.4,7.7],[-7.6,5.7],[-7.7,4.4],[-11.4,6.8],[-10.2,8.4],[-8.4,7.7]],[[-13.2,8.9],[-11.1,10.0],[-10.2,8.4],[-11.4,6.8],[-13.2,8.9]],[[-5.4,10.4],[-4.3,13.2],[-1.1,15.0],[0.4,14.9],[1.0,12.9],[2.2,12.6],[0.9,11.0],[-2.9,11.0],[-2.8,9.6],[-5.4,10.4]],[[27.4,5.2],[22.4,4.0],[19.5,5.0],[16.0,2.3],[14.5,5.5],[15.3,7.4],[18.0,7.9],[22.9,11.1],[23.5,9.0],[27.4,5.2]],[[18.5,3.5],[16.0,-3.5],[14.6,-5.0],[11.9,-5.0],[11.5,-2.8],[12.6,-1.9],[14.0,-2.5],[14.4,-1.3],[14.3,1.2],[13.1,2.3],[15.9,1.7],[17.1,3.7],[18.5,3.5]],[[11.3,2.3],[14.3,1.2],[14.4,-1.3],[14.0,-2.5],[12.6,-1.9],[11.5,-2.8],[11.1,-4.0],[8.8,-1.1],[9.5,1.0],[11.3,1.1],[11.3,2.3]],[[9.6,2.3],[11.3,2.3],[11.3,1.1],[9.5,1.0],[9.6,2.3]],[[30.7,-8.3],[33.2,-9.7],[33.2,-14.0],[30.2,-14.8],[27.0,-17.9],[23.2,-17.5],[21.9,-16.1],[21.9,-12.9],[24.0,-12.9],[23.9,-10.9],[29.7,-13.3],[29.6,-12.2],[28.4,-11.8],[28.4,-9.2],[30.7,-8.3]],[[32.8,-9.2],[34.3,-10.2],[34.6,-13.6],[35.7,-14.6],[35.0,-16.8],[34.5,-14.6],[32.7,-13.7],[33.5,-10.5],[32.8,-9.2]],[[34.6,-11.5],[40.3,-10.3],[40.8,-14.7],[39.5,-16.7],[34.8,-19.8],[35.5,-24.1],[32.1,-26.7],[31.2,-22.3],[32.7,-20.3],[32.8,-16.7],[30.3,-15.9],[30.2,-14.8],[33.2,-14.0],[34.5,-14.6],[35.0,-16.8],[35.7,-14.6],[34.6,-13.6],[34.6,-11.5]],[[32.1,-26.7],[30.7,-26.7],[31.0,-25.7],[31.8,-25.8],[32.1,-26.7]],[[12.3,-6.1],[16.3,-5.9],[17.5,-8.1],[21.7,-7.3],[22.2,-11.1],[24.0,-11.2],[24.0,-12.9],[21.9,-12.9],[21.9,-16.1],[23.2,-17.5],[11.7,-17.3],[13.7,-11.3],[12.3,-6.1]],[[30.5,-2.4],[30.8,-3.4],[29.3,-4.5],[29.0,-2.8],[30.5,-2.4]],[[35.7,32.7],[35.0,31.9],[34.9,29.5],[34.3,31.2],[35.1,33.1],[35.7,32.7]],[[49.5,-12.5],[50.4,-15.7],[49.7,-15.7],[47.1,-24.9],[45.4,-25.6],[44.0,-25.0],[43.3,-22.8],[44.5,-19.4],[44.0,-17.4],[49.5,-12.5]],[[-16.8,13.2],[-15.1,13.9],[-13.8,13.5],[-16.8,13.2]],[[9.5,30.3],[7.5,34.1],[8.4,36.9],[9.5,37.3],[11.0,37.1],[10.1,34.3],[11.5,33.1],[9.5,30.3]],[[-8.7,27.4],[-8.7,28.8],[-1.3,32.3],[-2.2,35.2],[-1.2,35.7],[8.4,36.9],[7.5,34.1],[9.8,29.4],[9.3,26.1],[12.0,23.5],[3.2,19.1],[-8.7,27.4]],[[35.5,32.4],[38.8,33.4],[39.2,32.2],[37.0,31.5],[38.0,30.5],[36.1,29.2],[34.9,29.5],[35.5,32.4]],[[51.6,24.2],[54.0,24.1],[56.3,25.7],[55.0,22.5],[52.0,23.0],[51.6,24.2]],[[50.8,24.8],[50.7,25.5],[51.3,26.1],[51.6,25.2],[50.8,24.8]],[[47.3,30.1],[48.4,28.6],[46.6,29.1],[47.3,30.1]],[[39.2,32.2],[38.8,33.4],[41.0,34.4],[41.3,36.4],[42.8,37.4],[44.8,37.2],[46.1,35.7],[45.4,34.0],[48.6,29.9],[44.7,29.2],[39.2,32.2]],[[55.0,20.0],[56.4,24.9],[59.8,22.3],[57.7,18.9],[53.1,16.7],[52.0,19.0],[55.0,20.0]],[[102.6,12.2],[103.0,14.2],[106.5,14.6],[107.6,13.5],[107.5,12.3],[105.8,11.6],[106.2,11.0],[103.5,10.6],[102.6,12.2]],[[105.2,14.3],[103.0,14.2],[102.6,12.2],[100.1,13.4],[99.2,9.2],[102.1,6.2],[101.2,5.7],[98.2,8.4],[99.6,11.9],[98.2,15.1],[98.9,16.2],[97.4,18.4],[100.1,20.4],[101.3,19.5],[101.1,17.5],[103.2,18.3],[104.7,17.4],[105.2,14.3]],[[107.4,14.2],[105.2,14.3],[105.6,15.6],[104.0,18.2],[101.1,17.5],[101.3,19.5],[100.1,20.4],[101.8,21.2],[101.7,22.3],[104.4,20.8],[104.8,19.9],[103.9,19.3],[107.3,15.9],[107.4,14.2]],[[101.2,21.8],[97.4,18.4],[98.9,16.2],[98.2,15.1],[99.6,11.9],[98.6,9.9],[97.2,16.9],[94.2,16.0],[94.3,18.2],[92.3,21.5],[95.1,26.6],[97.1,27.1],[97.3,28.3],[98.7,27.5],[97.6,23.9],[98.7,24.1],[99.2,22.1],[101.2,21.8]],[[104.3,10.5],[107.5,12.3],[107.6,15.2],[103.9,19.3],[104.8,19.9],[104.4,20.8],[103.2,20.8],[102.2,22.5],[105.3,23.4],[108.1,21.6],[105.7,19.1],[108.9,15.3],[109.2,11.7],[105.2,8.6],[104.3,10.5]],[[130.6,42.4],[127.5,39.8],[128.2,38.4],[124.7,38.1],[125.4,39.4],[124.3,39.9],[125.1,40.6],[130.0,43.0],[130.6,42.4]],[[126.2,37.7],[128.3,38.6],[129.5,36.8],[129.1,35.1],[126.5,34.4],[126.2,37.7]],[[87.8,49.3],[92.2,50.8],[97.3,49.7],[98.9,52.0],[108.5,49.3],[116.7,49.9],[115.7,47.7],[118.1,48.1],[119.8,47.0],[113.5,44.8],[111.9,45.1],[111.8,43.7],[110.4,42.9],[105.0,41.6],[96.3,42.7],[95.3,44.2],[90.9,45.3],[91.0,46.9],[87.8,49.3]],[[97.3,28.3],[97.1,27.1],[95.1,26.6],[92.7,22.0],[92.1,23.6],[91.2,23.5],[92.4,25.0],[88.6,26.4],[88.9,21.7],[87.0,21.5],[86.5,20.2],[80.3,15.9],[79.9,10.4],[77.5,8.0],[73.5,16.0],[72.6,21.4],[70.5,20.9],[68.2,23.7],[71.0,24.4],[69.5,26.9],[71.8,27.9],[75.3,32.3],[73.7,34.3],[77.8,35.5],[78.9,34.3],[78.7,31.5],[81.1,30.2],[80.1,28.8],[83.3,27.4],[88.1,26.4],[88.7,28.1],[89.7,26.7],[92.0,26.8],[91.7,27.8],[96.1,29.5],[96.2,28.4],[97.3,28.3]],[[92.1,23.6],[92.4,20.7],[91.4,22.8],[89.0,22.1],[88.1,24.5],[88.6,26.4],[92.4,25.0],[91.2,23.5],[92.1,23.6]],[[90.0,28.3],[92.0,26.8],[88.8,27.1],[90.0,28.3]],[[88.1,27.9],[88.1,26.4],[87.2,26.4],[80.1,28.8],[81.5,30.4],[88.1,27.9]],[[77.8,35.5],[73.7,34.3],[75.3,32.3],[71.8,27.9],[69.5,26.9],[71.0,24.4],[68.2,23.7],[66.4,25.4],[61.5,25.1],[63.3,26.8],[60.9,29.8],[66.3,29.9],[66.9,31.3],[69.3,31.9],[71.8,36.5],[75.2,37.1],[77.8,35.5]],[[66.5,37.4],[69.2,37.2],[70.8,38.5],[71.8,36.7],[75.2,37.1],[71.3,36.1],[71.6,35.2],[69.9,34.0],[69.3,31.9],[66.9,31.3],[66.3,29.9],[60.9,29.8],[61.8,30.7],[60.5,33.0],[61.2,35.7],[63.0,35.4],[66.5,37.4]],[[67.8,37.1],[67.7,39.6],[70.7,41.0],[71.0,40.2],[69.5,39.5],[73.7,39.4],[75.0,37.4],[71.8,36.7],[70.8,38.5],[67.8,37.1]],[[70.4,41.5],[74.2,43.3],[80.3,42.3],[73.7,39.4],[69.5,39.5],[73.1,40.9],[70.4,41.5]],[[52.5,41.8],[54.1,42.3],[57.1,41.3],[58.6,42.8],[66.5,37.4],[62.2,35.3],[57.3,38.0],[53.9,37.2],[53.9,39.0],[52.7,40.0],[52.9,40.9],[54.7,41.0],[53.7,42.1],[52.8,41.1],[52.5,41.8]],[[48.6,29.9],[45.4,34.0],[46.1,35.7],[44.1,39.4],[46.1,38.7],[48.1,39.6],[50.8,36.9],[56.6,38.1],[61.1,36.5],[60.5,33.0],[61.8,30.7],[60.9,29.8],[63.3,26.8],[61.5,25.1],[57.4,25.7],[57.0,27.0],[53.5,26.8],[50.1,30.1],[48.6,29.9]],[[35.7,32.7],[36.7,36.8],[42.3,37.2],[41.0,34.4],[36.8,32.3],[35.7,32.7]],[[46.5,38.8],[43.7,40.3],[43.6,41.1],[45.6,40.8],[46.5,38.8]],[[11.0,58.9],[12.6,61.3],[11.9,63.1],[16.8,68.0],[20.6,69.1],[23.5,67.9],[23.9,66.0],[17.8,62.7],[17.1,61.3],[18.8,60.1],[16.8,58.7],[15.9,56.1],[12.9,55.4],[11.0,58.9]],[[28.2,56.2],[30.9,55.6],[32.7,53.4],[31.3,53.1],[31.8,52.1],[30.6,51.3],[23.5,51.6],[23.5,53.9],[28.2,56.2]],[[30.6,51.3],[33.8,52.3],[35.4,50.6],[40.1,49.6],[39.7,47.9],[35.0,45.7],[31.7,46.7],[28.7,45.3],[28.9,46.4],[30.0,46.4],[28.7,48.1],[22.1,48.4],[23.9,50.4],[23.5,51.6],[30.6,51.3]],[[23.5,53.9],[24.0,50.7],[22.8,49.0],[16.2,50.4],[14.1,53.0],[14.1,53.8],[17.6,54.9],[23.5,53.9]],[[17.0,48.1],[14.6,46.4],[9.5,47.1],[12.9,47.5],[13.6,48.9],[17.0,48.1]],[[17.0,48.1],[22.7,47.9],[21.0,46.3],[18.5,45.8],[16.2,46.9],[17.0,48.1]],[[26.6,48.2],[28.7,48.1],[30.0,46.4],[28.2,45.5],[26.6,48.2]],[[28.2,45.5],[29.6,45.3],[28.6,43.7],[22.9,43.8],[20.2,46.1],[23.1,48.1],[26.6,48.2],[28.2,45.5]],[[26.5,55.6],[25.5,54.3],[23.5,53.9],[21.1,56.0],[26.5,55.6]],[[27.3,57.5],[28.2,56.2],[26.5,55.6],[21.1,56.0],[22.5,57.8],[23.3,57.0],[25.2,58.0],[27.3,57.5]],[[28.0,59.5],[27.3,57.5],[24.3,57.8],[23.3,59.2],[28.0,59.5]],[[14.1,53.8],[15.0,51.1],[12.2,50.3],[13.6,48.9],[12.9,47.5],[7.5,47.6],[8.1,49.0],[6.0,50.1],[7.1,53.7],[9.9,55.0],[10.9,54.0],[14.1,53.8]],[[23.0,41.3],[22.9,43.8],[28.6,43.7],[28.0,42.0],[23.0,41.3]],[[23.0,41.3],[26.6,41.6],[23.7,40.7],[24.4,40.1],[22.6,40.3],[24.0,37.7],[23.1,37.9],[22.5,36.4],[20.2,39.6],[23.0,41.3]],[[44.8,37.2],[36.7,36.8],[36.1,35.8],[36.2,36.7],[34.7,36.8],[29.7,36.1],[27.6,36.7],[26.2,39.5],[33.5,42.0],[38.3,40.9],[42.6,41.6],[44.8,39.7],[44.1,39.4],[44.8,37.2]],[[26.1,41.8],[28.0,42.0],[29.0,41.3],[26.4,40.2],[26.1,41.8]],[[21.0,40.8],[20.2,39.6],[19.4,40.3],[19.7,42.7],[21.0,40.8]],[[16.6,46.5],[19.4,45.2],[15.8,44.8],[18.5,42.5],[13.7,45.1],[16.6,46.5]],[[9.6,47.5],[10.4,46.5],[6.0,46.3],[6.7,47.5],[9.6,47.5]],[[6.2,50.8],[5.7,49.5],[2.5,51.1],[5.0,51.5],[6.2,50.8]],[[6.9,53.5],[6.2,50.8],[3.3,51.3],[4.7,53.1],[6.9,53.5]],[[-9.0,41.9],[-6.4,41.4],[-7.9,36.8],[-8.9,36.9],[-9.5,38.7],[-9.0,41.9]],[[-7.5,37.1],[-7.5,39.6],[-6.4,41.4],[-9.0,41.9],[-9.4,43.0],[-8.0,43.7],[3.0,42.5],[0.8,41.0],[0.1,38.7],[-2.1,36.7],[-5.4,35.9],[-7.5,37.1]],[[-6.2,53.9],[-6.8,52.3],[-10.0,51.8],[-9.2,52.9],[-9.7,53.9],[-7.6,55.1],[-7.6,54.1],[-6.2,53.9]],[[164.5,-20.1],[167.1,-22.2],[164.0,-20.1],[164.5,-20.1]],[[178.5,-37.7],[176.0,-41.3],[174.7,-41.3],[175.2,-40.5],[173.8,-39.5],[174.7,-37.4],[172.6,-34.5],[176.0,-37.6],[178.5,-37.7]],[[166.7,-46.2],[172.8,-40.5],[174.2,-41.3],[170.6,-45.9],[166.7,-46.2]],[[147.7,-40.8],[147.9,-43.2],[146.0,-43.5],[144.7,-40.7],[147.7,-40.8]],[[126.1,-32.2],[123.7,-33.9],[119.9,-34.0],[118.0,-35.1],[115.0,-34.2],[115.8,-32.2],[113.3,-26.1],[114.2,-26.3],[113.7,-22.5],[120.9,-19.7],[125.7,-14.2],[127.1,-13.8],[129.6,-15.0],[130.6,-12.5],[132.6,-12.1],[132.4,-11.1],[136.5,-11.9],[135.5,-15.0],[140.2,-17.7],[142.5,-10.7],[143.9,-14.5],[145.4,-15.0],[146.4,-19.0],[150.7,-22.4],[153.6,-28.1],[150.0,-37.4],[146.3,-39.0],[145.0,-37.9],[143.6,-38.8],[140.6,-38.0],[138.1,-35.6],[138.2,-34.4],[136.8,-35.3],[137.8,-32.9],[136.0,-34.9],[134.3,-32.6],[131.3,-31.5],[126.1,-32.2]],[[81.8,7.5],[80.3,6.0],[80.1,9.8],[80.8,9.3],[81.8,7.5]],[[109.5,18.2],[108.6,19.4],[110.8,20.1],[110.3,18.7],[109.5,18.2]],[[73.7,39.4],[80.9,43.2],[80.0,44.9],[82.5,45.5],[83.2,47.3],[85.2,47.0],[85.8,48.5],[87.8,49.3],[91.0,46.9],[90.9,45.3],[95.3,44.2],[96.3,42.7],[105.0,41.6],[109.2,42.5],[111.8,43.7],[111.9,45.1],[119.7,46.7],[118.1,48.1],[115.5,48.1],[116.7,49.9],[119.3,50.1],[120.7,52.0],[120.2,52.8],[122.2,53.4],[125.9,52.8],[127.7,49.8],[131.0,47.8],[135.0,48.5],[133.1,45.1],[131.0,45.0],[130.6,42.4],[130.0,43.0],[121.1,38.9],[122.2,40.4],[121.6,40.9],[117.5,38.7],[119.7,37.2],[122.4,37.5],[119.2,34.9],[121.9,31.7],[121.7,28.2],[118.7,24.5],[110.8,21.4],[110.4,20.3],[105.3,23.4],[101.7,22.3],[101.8,21.2],[99.2,22.1],[98.7,24.1],[97.6,23.9],[98.7,27.5],[96.2,28.4],[96.1,29.5],[88.8,27.3],[88.7,28.1],[85.8,28.2],[78.7,31.5],[78.9,34.3],[76.2,35.9],[73.7,39.4]],[[121.5,25.3],[121.2,22.8],[120.7,22.0],[120.1,23.6],[121.5,25.3]],[[6.8,46.0],[13.8,46.5],[13.9,45.6],[12.3,45.4],[12.6,44.1],[18.4,40.4],[18.3,39.8],[16.9,40.4],[17.1,38.9],[15.7,37.9],[15.4,40.0],[11.2,42.4],[10.2,43.9],[7.4,43.7],[6.8,46.0]],[[12.4,37.6],[15.5,38.2],[15.1,36.6],[12.4,37.6]],[[8.2,41.0],[9.8,40.5],[8.8,38.9],[8.2,41.0]],[[9.9,55.0],[8.5,55.0],[8.1,56.5],[10.6,57.7],[9.9,55.0]],[[12.4,56.1],[12.1,54.8],[11.0,55.4],[10.9,55.8],[12.4,56.1]],[[-5.7,54.6],[-7.6,54.1],[-7.6,55.1],[-5.7,54.6]],[[-3.1,53.4],[-6.1,56.8],[-5.0,58.6],[-3.0,58.6],[-4.1,57.6],[-2.0,57.7],[-3.1,56.0],[1.7,52.7],[1.4,51.3],[-5.8,50.2],[-3.4,51.4],[-5.3,52.0],[-4.2,52.3],[-4.6,53.5],[-3.1,53.4]],[[-14.5,66.5],[-13.6,65.1],[-18.7,63.5],[-22.8,64.0],[-21.8,64.4],[-24.0,64.9],[-22.2,65.4],[-24.3,65.6],[-14.5,66.5]],[[46.4,41.9],[47.8,41.2],[48.6,41.8],[50.4,40.3],[48.9,38.3],[48.1,39.6],[46.5,38.8],[45.6,39.9],[45.0,41.2],[46.5,41.1],[46.4,41.9]],[[40.0,43.4],[45.5,42.5],[46.6,41.2],[41.6,41.5],[40.0,43.4]],[[123.0,9.0],[122.9,10.9],[123.3,10.3],[124.1,11.2],[123.0,9.0]],[[126.4,8.4],[125.4,5.6],[123.6,7.8],[121.9,7.2],[125.5,9.0],[125.4,9.8],[126.4,8.4]],[[119.7,10.6],[117.2,8.4],[119.5,11.4],[119.7,10.6]],[[122.3,18.2],[121.7,14.3],[124.0,13.8],[124.1,12.5],[120.6,13.9],[119.9,15.4],[120.7,18.5],[122.3,18.2]],[[122.0,10.4],[121.9,11.9],[123.1,11.6],[122.0,10.4]],[[124.3,12.6],[125.8,11.0],[125.0,11.3],[124.8,10.1],[124.3,12.6]],[[100.1,6.5],[103.0,5.5],[104.2,1.3],[101.4,2.8],[100.1,6.5]],[[117.9,4.1],[115.9,4.3],[114.6,1.4],[109.8,1.3],[114.2,4.5],[115.3,4.3],[116.7,6.9],[119.2,5.4],[117.9,4.1]],[[13.8,46.5],[16.2,46.9],[16.6,46.5],[15.3,45.5],[13.7,45.5],[13.8,46.5]],[[28.6,69.1],[30.0,67.7],[29.1,66.9],[31.1,62.4],[28.1,60.5],[22.9,59.8],[21.3,60.7],[21.5,63.2],[25.4,65.1],[23.6,66.4],[23.5,67.9],[20.6,69.1],[24.7,68.6],[27.7,70.2],[29.0,69.8],[28.6,69.1]],[[22.6,49.1],[17.9,47.8],[16.9,48.5],[18.6,49.5],[22.6,49.1]],[[15.0,51.1],[17.6,50.4],[18.9,49.5],[14.3,48.6],[12.5,49.5],[12.2,50.3],[15.0,51.1]],[[36.4,14.4],[36.9,17.0],[38.4,18.0],[39.3,15.9],[43.1,12.7],[40.0,14.5],[36.4,14.4]],[[141.9,39.2],[140.3,35.1],[135.8,33.5],[135.1,34.6],[131.0,33.9],[132.0,33.1],[131.3,31.5],[130.2,31.4],[129.4,33.3],[132.6,35.4],[135.7,35.5],[136.7,37.3],[137.4,36.8],[139.4,38.2],[140.3,41.2],[141.4,41.4],[141.9,39.2]],[[142.0,45.6],[145.3,44.4],[145.5,43.3],[140.0,41.6],[142.0,45.6]],[[132.4,33.5],[133.9,34.4],[134.8,33.8],[133.0,32.7],[132.4,33.5]],[[-59.1,-19.4],[-57.9,-22.1],[-55.8,-22.4],[-55.4,-24.0],[-54.3,-24.0],[-55.7,-27.4],[-58.6,-27.1],[-57.8,-25.2],[-62.7,-22.2],[-61.8,-19.6],[-59.1,-19.4]],[[52.0,19.0],[53.1,16.7],[52.2,15.6],[43.5,12.6],[42.6,15.2],[43.4,17.6],[47.0,16.9],[49.1,18.6],[52.0,19.0]],[[35.0,29.4],[37.5,30.0],[37.0,31.5],[39.2,32.2],[44.7,29.2],[47.5,29.0],[50.2,26.7],[52.0,23.0],[55.2,22.7],[55.0,20.0],[49.1,18.6],[47.0,16.9],[43.4,17.6],[42.8,16.3],[39.1,21.3],[38.5,23.7],[34.6,28.1],[35.0,29.4]],[[-48.7,-78.0],[-43.9,-78.5],[-43.3,-80.0],[-54.2,-80.6],[-48.7,-78.0]],[[-66.3,-80.3],[-60.6,-79.6],[-59.6,-80.0],[-60.2,-81.0],[-66.3,-80.3]],[[-75.0,-72.1],[-72.1,-71.2],[-71.7,-69.5],[-70.3,-68.9],[-68.3,-71.4],[-71.1,-72.5],[-75.0,-72.1]],[[-102.3,-71.9],[-96.8,-72.0],[-96.2,-72.5],[-100.8,-72.5],[-102.3,-71.9]],[[-120.2,-74.1],[-122.4,-73.3],[-118.7,-73.5],[-120.2,-74.1]],[[-163.7,-78.6],[-161.2,-78.4],[-159.2,-79.5],[-161.1,-79.6],[-163.7,-78.6]],[[180.0,-84.7],[180.0,-90.0],[-180.0,-90.0],[-180.0,-84.7],[-179.1,-84.1],[-170.0,-83.9],[-158.1,-85.4],[-143.1,-85.0],[-153.6,-83.7],[-152.9,-82.0],[-156.8,-81.1],[-150.6,-81.3],[-146.4,-80.3],[-155.3,-79.1],[-158.1,-78.0],[-158.4,-76.9],[-151.3,-77.4],[-146.1,-76.5],[-146.2,-75.4],[-135.2,-74.3],[-113.9,-73.7],[-107.6,-75.2],[-100.1,-74.9],[-102.5,-74.1],[-103.7,-72.6],[-96.3,-73.6],[-89.2,-72.6],[-74.9,-73.9],[-67.4,-72.5],[-68.5,-69.7],[-67.7,-67.3],[-63.6,-64.9],[-57.8,-63.3],[-62.0,-64.8],[-62.1,-66.2],[-65.7,-68.0],[-61.8,-70.7],[-60.8,-73.7],[-70.6,-76.6],[-77.2,-76.7],[-73.7,-77.9],[-77.9,-78.4],[-78.0,-79.2],[-58.2,-83.2],[-49.8,-81.7],[-42.8,-82.1],[-28.5,-80.3],[-29.7,-79.3],[-35.6,-79.5],[-35.8,-78.3],[-17.5,-75.1],[-15.7,-74.5],[-16.5,-73.9],[-15.4,-73.1],[-6.9,-70.9],[-0.2,-71.6],[7.7,-69.9],[10.8,-70.8],[13.4,-70.0],[27.1,-70.5],[33.9,-68.5],[38.6,-69.8],[54.5,-65.8],[61.4,-68.0],[68.9,-67.9],[69.7,-69.2],[67.8,-70.3],[69.1,-70.7],[67.9,-71.9],[69.9,-72.3],[73.9,-69.9],[88.0,-66.2],[89.7,-67.2],[95.8,-67.4],[99.7,-67.2],[102.8,-65.6],[106.2,-66.9],[113.6,-65.9],[119.8,-67.3],[134.8,-66.2],[135.1,-65.3],[137.5,-67.0],[145.5,-66.9],[148.8,-68.4],[171.2,-71.7],[169.3,-73.7],[166.1,-74.4],[163.6,-76.2],[164.7,-78.2],[167.0,-78.8],[161.8,-79.2],[159.8,-80.9],[169.4,-83.8],[180.0,-84.7]],[[-2.2,35.2],[-1.3,32.3],[-8.7,28.8],[-8.8,27.1],[-11.4,26.9],[-14.8,21.5],[-17.0,21.4],[-14.4,26.3],[-9.6,29.9],[-8.7,33.2],[-5.9,35.8],[-2.2,35.2]],[[36.9,22.0],[25.0,22.0],[25.2,31.6],[34.3,31.2],[34.9,29.5],[34.2,27.8],[32.3,29.8],[36.9,22.0]],[[24.9,31.9],[25.0,20.0],[23.8,19.6],[15.9,23.4],[14.1,22.5],[10.3,24.4],[9.3,26.1],[10.0,31.4],[11.5,33.1],[19.1,30.3],[20.9,32.7],[24.9,31.9]],[[47.8,8.0],[45.0,5.0],[39.6,3.4],[36.2,4.4],[33.0,7.8],[36.4,14.4],[37.9,15.0],[41.6,13.5],[42.4,12.5],[41.8,11.1],[43.7,9.2],[47.8,8.0]],[[42.4,12.5],[43.3,12.4],[42.8,10.9],[41.8,11.1],[42.4,12.5]],[[48.9,11.4],[47.8,8.0],[43.7,9.2],[42.6,10.6],[43.1,11.5],[44.1,10.4],[48.9,11.4]],[[33.9,-1.0],[29.6,-1.3],[31.2,3.8],[34.0,4.2],[34.5,3.6],[35.0,1.9],[33.9,-1.0]],[[30.4,-1.1],[30.8,-2.3],[29.0,-2.8],[29.3,-1.6],[30.4,-1.1]],[[18.6,42.6],[16.5,44.0],[16.0,45.2],[19.4,44.9],[18.6,42.6]],[[22.4,42.3],[23.0,41.3],[20.6,41.1],[20.8,42.1],[22.4,42.3]],[[18.8,45.9],[20.2,46.1],[22.7,44.6],[22.5,42.5],[19.2,43.5],[18.8,45.9]],[[20.1,42.6],[19.4,41.9],[18.5,42.5],[19.2,43.5],[20.1,42.6]],[[20.6,41.9],[20.6,43.2],[21.8,42.7],[21.6,42.2],[20.6,41.9]],[[30.8,3.5],[29.7,4.6],[28.0,4.4],[23.9,8.6],[25.8,10.4],[26.8,9.5],[31.4,9.8],[32.1,12.0],[33.2,12.2],[34.0,8.7],[33.0,7.8],[35.3,5.5],[33.4,3.8],[30.8,3.5]]];

// Each rider learns its own tactical weights; the pilot learns three lanes per hazard context.
// R8: isolated puzzle controllers, fixed-size state; no execution authority.
type PuzzleBank=ReturnType<typeof createSceneBandit>;
export function createCubePuzzle(seed:number,bank?:PuzzleBank,progress?:PuzzleProgress){
  const random=rng(seed);type Sticker={p:number[];n:number[];color:number};type Twist={axis:number;side:number;dir:number};
  let stickers:Sticker[]=[],solution:Twist[]=[],games=0,moves=0,level=1,ended=false,policy=0,scramble=0;
  function rotate(v:number[],axis:number,dir:number){const a=(axis+1)%3,b=(axis+2)%3,z=v[a];v[a]=-dir*v[b];v[b]=dir*z;}
  function twist(m:Twist){for(const s of stickers)if(s.p[m.axis]===m.side){rotate(s.p,m.axis,m.dir);rotate(s.n,m.axis,m.dir);}}
  function solved(){return stickers.every(s=>s.n[Math.floor(s.color/2)]===(s.color%2?1:-1));}
  function reset(){level=puzzleLevel(bank,progress);policy=bank?.choose(random)??0;stickers=[];solution=[];moves=0;ended=false;for(let axis=0;axis<3;axis++)for(const side of [-1,1])for(let u=-1;u<=1;u++)for(let v=-1;v<=1;v++){const p=[0,0,0],n=[0,0,0];p[axis]=n[axis]=side;p[(axis+1)%3]=u;p[(axis+2)%3]=v;stickers.push({p,n,color:axis*2+(side===1?1:0)});}
    const seq:Twist[]=[];scramble=5+level*4;for(let i=0;i<scramble;i++){let m:Twist;do{m={axis:Math.floor(random()*3),side:random()<.5?-1:1,dir:random()<.5?-1:1};}while(i&&m.axis===seq[i-1].axis);twist(m);seq.push(m);}solution=seq.reverse().map(m=>({...m,dir:-m.dir}));}
  function step(){if(ended){reset();return;}const m=solution.shift();if(m){twist(m);moves++;}if(!solution.length){ended=true;games++;const ok=solved();if(ok&&progress){progress.solved=Math.min(1000000000,progress.solved+1);progress.bestComplexity=Math.max(progress.bestComplexity,scramble);}bank?.observe(policy,ok?1:-1);}}
  function face(axis:number,side:number){const out=Array(9).fill(-1);for(const s of stickers)if(s.n[axis]===side)out[(s.p[(axis+2)%3]+1)*3+s.p[(axis+1)%3]+1]=s.color;return out;}
  reset();return {step,face,solved,get games(){return games;},get ended(){return ended;},get level(){return level;},get moves(){return moves;},get scramble(){return scramble;}};
}
export function createSudokuPuzzle(seed:number,bank?:PuzzleBank,progress?:PuzzleProgress){
  const random=rng(seed);let board=new Uint8Array(81),given=new Uint8Array(81),games=0,level=1,ended=false,success=false,nodes=0,policy=0,clues=0;let stack:{i:number;choices:number[];at:number}[]=[];
  function candidates(b:Uint8Array,i:number){const x=i%9,y=i/9|0,used=new Uint8Array(10);for(let j=0;j<9;j++){used[b[y*9+j]]=1;used[b[j*9+x]]=1;used[b[((y/3|0)*3+(j/3|0))*9+(x/3|0)*3+j%3]]=1;}return Array.from({length:9},(_,j)=>j+1).filter(n=>!used[n]);}
  function select(b:Uint8Array){let best=-1,choices:number[]=[];for(let i=0;i<81;i++)if(!b[i]){const a=candidates(b,i);if(best<0||a.length<choices.length){best=i;choices=a;if(!a.length)break;}}return {i:best,choices};}
  function countSolutions(b:Uint8Array){let count=0,budget=18000;function visit(){if(count>=2||--budget<=0)return;const q=select(b);if(q.i<0){count++;return;}for(const n of q.choices){b[q.i]=n;visit();b[q.i]=0;if(count>=2||budget<=0)return;}}visit();return budget<=0?2:count;}
  function shuffle<T>(a:T[]){for(let i=a.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  function reset(){level=puzzleLevel(bank,progress);policy=bank?.choose(random)??0;const digits=shuffle([1,2,3,4,5,6,7,8,9]);const order=()=>shuffle([0,1,2]).flatMap(g=>shuffle([0,1,2]).map(v=>g*3+v));const rows=order(),cols=order();board=new Uint8Array(81);for(let i=0;i<81;i++){const r=rows[i/9|0],c=cols[i%9];board[i]=digits[(r*3+(r/3|0)+c)%9];}clues=81;const target=Math.max(22,49-Math.min(8,level)*3-Math.floor(Math.max(0,level-8)*3/92));for(const i of shuffle(Array.from({length:81},(_,j)=>j))){if(clues<=target)break;const v=board[i];board[i]=0;if(countSolutions(board.slice())===1)clues--;else board[i]=v;}given=board.slice();stack=[];nodes=0;ended=success=false;}
  function finish(ok:boolean){ended=true;success=ok;games++;if(ok&&progress){progress.solved=Math.min(1000000000,progress.solved+1);progress.bestComplexity=Math.max(progress.bestComplexity,81-clues);}bank?.observe(policy,ok?Math.max(.1,1-nodes/5000):-1);}
  function step(){if(ended){reset();return;}if(++nodes>10000){finish(false);return;}const q=select(board);if(q.i<0){finish(true);return;}if(q.choices.length){if(policy===1)q.choices.reverse();else if(policy===2)shuffle(q.choices);board[q.i]=q.choices[0];stack.push({...q,at:0});return;}while(stack.length){const f=stack[stack.length-1];board[f.i]=0;if(++f.at<f.choices.length){board[f.i]=f.choices[f.at];return;}stack.pop();}finish(false);}
  reset();return {step,get board(){return board;},get given(){return given;},get games(){return games;},get ended(){return ended;},get success(){return success;},get level(){return level;},get nodes(){return nodes;},get clues(){return clues;}};
}
const TETROMINOES=[[[0,0],[1,0],[2,0],[3,0]],[[0,0],[1,0],[0,1],[1,1]],[[0,0],[1,0],[2,0],[1,1]],[[0,0],[0,1],[1,1],[2,1]],[[2,0],[0,1],[1,1],[2,1]],[[1,0],[2,0],[0,1],[1,1]],[[0,0],[1,0],[1,1],[2,1]]];
// Per-stage quota, not a total-game target. Level 100 is the bounded curriculum ceiling.
export function tetrisQuota(level:number){const l=Math.max(0,Math.min(100,Math.floor(level)));return l<20?10:l<30?20:l<40?40:l===100?200:60+20*Math.floor((l-40)/10);}
export function tetrisDropSeconds(level:number){return .32*Math.pow(.065,Math.max(0,Math.min(100,level))/100);}
export function createTetrisPuzzle(seed:number,bank?:PuzzleBank,progress?:TetrisProgress){
  const random=rng(seed),width=10,height=20;let board=new Uint8Array(width*height),games=0,level=0,ended=false,cleared=false,lines=0,stageLines=0,placed=0,policy=0,kind=0,nextKind=0,scoreTotal=0,bestScore=0,px=0,py=0,shape:number[][]=[],targetX=0,gravity=0,think=0,reason='READY',startLevel=0,recordTarget=0;let bag:number[]=[];
  function next(){if(!bag.length){bag=[0,1,2,3,4,5,6];for(let i=6;i>0;i--){const j=Math.floor(random()*(i+1));[bag[i],bag[j]]=[bag[j],bag[i]];}}return bag.pop()!;}
  function fits(sh:number[][],x:number,y:number){return sh.every(([a,b])=>x+a>=0&&x+a<width&&y+b>=0&&y+b<height&&!board[(y+b)*width+x+a]);}
  function place(sh:number[][],x:number,y:number){const b=board.slice();for(const [a,d] of sh)b[(y+d)*width+x+a]=kind+1;let n=0;for(let r=height-1;r>=0;r--){if(b.slice(r*width,(r+1)*width).every(Boolean)){b.copyWithin(width,0,r*width);b.fill(0,0,width);n++;r++;}}return {b,n};}
  function score(b:Uint8Array,n:number){const heights:number[]=[];let holes=0;for(let x=0;x<width;x++){let seen=false,hh=0;for(let y=0;y<height;y++){if(b[y*width+x]){if(!seen)hh=height-y;seen=true;}else if(seen)holes++;}heights.push(hh);}const bump=heights.slice(1).reduce((a,h,i)=>a+Math.abs(h-heights[i]),0);const coeff=[[.51,.76,.18,1.2],[.6,1.4,.25,1.3],[.4,1.1,.5,2.0],[.8,1.5,.3,1.8]][policy];return n*coeff[3]*5-heights.reduce((a,b)=>a+b,0)*coeff[0]-holes*coeff[1]-bump*coeff[2]-Math.max(...heights)*.2;}
  function finish(ok:boolean,why:string){ended=true;cleared=ok;reason=why;games++;bestScore=Math.max(bestScore,scoreTotal);bank?.observe(policy,ok?1:Math.max(-1,Math.min(1,level/100+stageLines/tetrisQuota(level)*.15-.3+(scoreTotal>recordTarget?.25:0))));}
  function spawn(){px=3;py=0;gravity=think=0;shape=TETROMINOES[kind].map(a=>a.slice());let best=-Infinity;targetX=px;let candidate=shape;for(let r=0;r<4;r++){if(fits(shape,px,0))for(let x=0;x<width;x++){if(!fits(shape,x,0))continue;let y=0;while(fits(shape,x,y+1))y++;const p=place(shape,x,y),v=score(p.b,p.n)-Math.abs(x-px)*level*.005;if(v>best){best=v;targetX=x;candidate=shape;}}const rotated=shape.map(([a,b])=>[-b,a]),mx=Math.min(...rotated.map(a=>a[0])),my=Math.min(...rotated.map(a=>a[1]));shape=rotated.map(([a,b])=>[a-mx,b-my]);}shape=candidate;if(!fits(shape,px,0))finish(false,'TOP OUT');}
  function reset(){board.fill(0);level=Math.max(0,Math.min(100,progress?.bestLevel??0));startLevel=level;recordTarget=progress?.byStart?.[startLevel]??bestScore;policy=bank?.choose(random)??0;lines=stageLines=placed=scoreTotal=0;ended=cleared=false;bag=[];kind=next();nextKind=next();reason='PLAYING';spawn();}
  function lock(){const p=place(shape,px,py);board=p.b;lines+=p.n;stageLines+=p.n;placed++;scoreTotal+=([0,100,300,500,800][p.n]??0)*(level+1);if(progress){progress.bestLines=Math.max(progress.bestLines,lines);progress.bestScore=Math.max(progress.bestScore??0,scoreTotal);if(progress.byStart)progress.byStart[startLevel]=Math.max(progress.byStart[startLevel],scoreTotal);}while(stageLines>=tetrisQuota(level)){stageLines-=tetrisQuota(level);if(level===100){finish(true,'CURRICULUM COMPLETE');return;}level++;bank?.observe(policy,1);if(progress)progress.bestLevel=Math.max(progress.bestLevel,level);}if(progress)progress.bestLines=Math.max(progress.bestLines,lines);kind=nextKind;nextKind=next();spawn();}
  function step(dt=.1){if(ended){reset();return;}const elapsed=Math.max(0,Math.min(1,Number.isFinite(dt)?dt:0));gravity+=elapsed;think+=elapsed;let actions=0;while(think>=.085&&actions++<12){think-=.085;const x=px+Math.sign(targetX-px);if(x!==px&&fits(shape,x,py))px=x;}const speed=tetrisDropSeconds(level);let falls=0;while(!ended&&gravity>=speed&&falls++<48){gravity-=speed;if(fits(shape,px,py+1))py++;else{lock();break;}}}
  reset();return {step,width,height,get board(){return board;},get games(){return games;},get ended(){return ended;},get cleared(){return cleared;},get level(){return level;},get lines(){return lines;},get stageLines(){return stageLines;},get placed(){return placed;},get target(){return tetrisQuota(level);},get active(){return shape.map(([a,b])=>({x:px+a,y:py+b,value:kind+1}));},get preview(){return TETROMINOES[nextKind].map(([x,y])=>({x,y,value:nextKind+1}));},get dropSeconds(){return tetrisDropSeconds(level);},get score(){return scoreTotal;},get bestScore(){return Math.max(bestScore,progress?.bestScore??0);},get recordTarget(){return recordTarget;},get recordBroken(){return scoreTotal>recordTarget;},get startLevel(){return startLevel;},get reason(){return reason;}};
}

// Three-layer 5x5 chess variant: spatial rook/bishop/queen, knight and king moves.
// No castling or en passant in this variant; checkmate/stalemate and bounded draws.
export function createSpatialChess(seed:number,bank?:GameBank){
  const size=5,depth=3,N=75,stats=matchStats(),agents=[rng(seed^11),rng(seed^29)];let board=new Int8Array(N),turn=1,ended=false,games=0,level=1,ply=0,quiet=0,policies=[0,0],lastResult='READY';const history=new Map<string,number>();
  const xyz=(i:number)=>[i%5,Math.floor(i/5)%5,Math.floor(i/25)];const index=(x:number,y:number,z:number)=>x>=0&&x<5&&y>=0&&y<5&&z>=0&&z<3?x+5*y+25*z:-1;
  const dirs:number[][]=[];for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++)if(x||y||z)dirs.push([x,y,z]);
  const knights:number[][]=[];for(let x=-2;x<=2;x++)for(let y=-2;y<=2;y++)for(let z=-2;z<=2;z++)if([Math.abs(x),Math.abs(y),Math.abs(z)].sort().join(',')==='0,1,2')knights.push([x,y,z]);
  type Move={from:number;to:number};
  function targets(b:Int8Array,i:number,attackOnly=false){const p=b[i],side=Math.sign(p),k=Math.abs(p),[x,y,z]=xyz(i),out:number[]=[];if(k===1){if(!attackOnly){const j=index(x,y-side,z);if(j>=0&&!b[j])out.push(j);}for(const [dx,dz] of [[1,0],[-1,0],[0,1],[0,-1]]){const j=index(x+dx,y-side,z+dz);if(j>=0&&(attackOnly||Math.sign(b[j])===-side))out.push(j);}return out;}const ds=k===2?knights:dirs.filter(d=>k===3?d.filter(Boolean).length===2:k===4?d.filter(Boolean).length===1:true);for(const [dx,dy,dz] of ds)for(let r=1;r<=(k===2||k===6?1:4);r++){const j=index(x+dx*r,y+dy*r,z+dz*r);if(j<0)break;if(Math.sign(b[j])!==side)out.push(j);if(b[j])break;}return out;}
  function attacked(b:Int8Array,i:number,side:number){return i>=0&&b.some((p,j)=>Math.sign(p)===side&&targets(b,j,true).includes(i));}
  function apply(b:Int8Array,m:Move){const n=b.slice(),p=n[m.from];n[m.from]=0;n[m.to]=Math.abs(p)===1&&xyz(m.to)[1]===(p>0?0:4)?Math.sign(p)*5:p;return n;}
  function legal(pos=board,side=turn){const out:Move[]=[];for(let i=0;i<N;i++)if(Math.sign(pos[i])===side)for(const j of targets(pos,i)){if(Math.abs(pos[j])===6)continue;const m={from:i,to:j},b=apply(pos,m);if(!attacked(b,b.indexOf(side*6),-side))out.push(m);}return out;}
  function reset(){board.fill(0);for(let i=0;i<5;i++){board[index(i,4,1)]=[4,2,6,3,5][i];board[index(4-i,0,1)]=-[4,2,6,3,5][i];board[index(i,3,1)]=1;board[index(i,1,1)]=-1;}turn=1;ended=false;ply=quiet=0;history.clear();history.set(board.join(',')+'|1',1);level=bankLevel(bank);policies=agents.map((r,i)=>pickGamePolicy(bank,i,r));}
  function finish(w:number,reason:string){lastResult=reason;stats.finish(w);gameReward(bank,policies,w);games++;ended=true;}
  // At the exhibition move cap, a clearly labeled material-points decision is permitted.
  // Actual stalemate/repetition remains a draw. No invented checkmate.
  function points(){return board.reduce((v,p)=>v+(Math.abs(p)===6?0:Math.sign(p)*chessValues[Math.abs(p)]),0);}
  function step(){if(ended){reset();return;}const moves=legal();if(!moves.length){const check=attacked(board,board.indexOf(turn*6),-turn);finish(check?(turn===1?2:1):0,check?'CHECKMATE':'STALEMATE');return;}
    const side=turn===1?0:1,r=agents[side],policy=policies[side];const ranked=moves.map(m=>{const b=apply(board,m),[x,y,z]=xyz(m.to),capture=chessValues[Math.abs(board[m.to])],risk=attacked(b,m.to,-turn)?chessValues[Math.abs(b[m.to])]:0,check=attacked(b,b.indexOf(-turn*6),turn)?1:0,repeat=history.get(b.join(',')+'|'+(-turn))??0;const score=capture*3-risk*(1.2+policy*.3)+check*(1+policy*.4)-.12*(Math.abs(x-2)+Math.abs(y-2)+Math.abs(z-1))-repeat*3+r()/level;return {m,b,score,check};}).sort((a,b)=>b.score-a.score);
    let best=-Infinity,chosen=ranked[0].m;for(const item of ranked.slice(0,Math.min(ranked.length,2+Math.floor(level/3)))){const replies=legal(item.b,-turn);let score=item.score;if(!replies.length)score+=item.check?10000:-8;else score-=Math.max(...replies.map(m=>chessValues[Math.abs(item.b[m.to])]))*.9;if(score>best){best=score;chosen=item.m;}}quiet=board[chosen.to]||Math.abs(board[chosen.from])===1?0:quiet+1;stats.move(turn);board=apply(board,chosen);turn=-turn;ply++;const key=board.join(',')+'|'+turn,count=(history.get(key)??0)+1;history.set(key,count);if(!legal().length){const check=attacked(board,board.indexOf(turn*6),-turn);finish(check?(turn===1?2:1):0,check?'CHECKMATE':'STALEMATE');}else if(count>=3)finish(0,'REPETITION');else if(quiet>=70||ply>=180+level*10){const p=points();finish(p===0?0:p>0?1:2,p===0?'LIMIT DRAW':'MATERIAL POINTS');}}
  reset();return {step,legal,stats,size,depth,get board(){return board;},get turn(){return turn;},get ended(){return ended;},get games(){return games;},get level(){return level;},get ply(){return ply;},get lastResult(){return lastResult;},get materialPoints(){return points();}};
}
// Go exhibition: legal captures, suicide prohibition, simple ko, passes and area score.
export function createGoGame(seed:number,bank?:GameBank){
  const agents=[rng(seed^41),rng(seed^83)],stats=matchStats();let size=9,board=new Int8Array(81),turn=1,level=1,ended=false,games=0,moves=0,passes=0,previous='',policies=[0,0],captures=[0,0],area=[0,0];
  function adjacent(i:number){return [i%size?i-1:-1,i%size<size-1?i+1:-1,i>=size?i-size:-1,i+size<board.length?i+size:-1].filter(n=>n>=0);}
  function group(b:Int8Array,i:number){const seen=new Set<number>([i]),liberties=new Set<number>(),stack=[i];while(stack.length){for(const j of adjacent(stack.pop()!)){if(!b[j])liberties.add(j);else if(b[j]===b[i]&&!seen.has(j)){seen.add(j);stack.push(j);}}}return {stones:[...seen],liberties:liberties.size};}
  const key=(b:Int8Array)=>b.join(',');
  function move(i:number){if(i<0||i>=board.length||board[i])return;const b=board.slice();b[i]=turn;let captured=0;for(const j of adjacent(i))if(b[j]===-turn){const g=group(b,j);if(!g.liberties){captured+=g.stones.length;g.stones.forEach(k=>b[k]=0);}}const own=group(b,i);if(!own.liberties||key(b)===previous)return;return {b,captured,liberties:own.liberties};}
  function score(){area=[0,6.5];const seen=new Set<number>();for(let i=0;i<board.length;i++){if(board[i]){area[board[i]===1?0:1]++;continue;}if(seen.has(i))continue;const region=[i],border=new Set<number>();seen.add(i);for(let n=0;n<region.length;n++)for(const j of adjacent(region[n])){if(board[j])border.add(board[j]);else if(!seen.has(j)){seen.add(j);region.push(j);}}if(border.size===1)area[border.has(1)?0:1]+=region.length;}}
  function reset(){level=bankLevel(bank);size=level<3?9:level<6?13:19;board=new Int8Array(size*size);turn=1;ended=false;moves=passes=0;previous='';captures=[0,0];area=[0,0];policies=agents.map((r,i)=>pickGamePolicy(bank,i,r));}
  function finish(){score();const winner=area[0]===area[1]?0:area[0]>area[1]?1:2;stats.finish(winner);gameReward(bank,policies,winner);games++;ended=true;}
  function step(){if(ended){reset();return;}const side=turn===1?0:1,r=agents[side],empty=Array.from({length:board.length},(_,i)=>i).filter(i=>!board[i]);let best=-Infinity,chosen:ReturnType<typeof move>;const sample=Math.min(empty.length,12+level*4);for(let k=0;k<sample;k++){const j=Math.floor(r()*empty.length),i=empty.splice(j,1)[0],m=move(i);if(!m)continue;const neighbors=adjacent(i),own=neighbors.filter(j=>board[j]===turn).length,enemy=neighbors.filter(j=>board[j]===-turn).length;const v=m.captured*5+Math.min(5,m.liberties)*.45+enemy*(.3+policies[side]*.2)-own*.3-(m.liberties===1?3:0)+r()/level;if(v>best){best=v;chosen=m;}}stats.move(turn);moves++;if(chosen&&best>0){previous=key(board);board=chosen.b;captures[side]+=chosen.captured;passes=0;}else{previous='';passes++;}turn=-turn;if(passes>=2||moves>=board.length*2)finish();}
  reset();return {step,stats,move,get board(){return board;},get size(){return size;},get turn(){return turn;},get level(){return level;},get games(){return games;},get ended(){return ended;},get captures(){return captures;},get area(){return area;},get passes(){return passes;}};
}
// Single-layer Mahjong solitaire. Matching exposed row-end tiles; generated layouts have a solution.
export function createMahjongPuzzle(seed:number,bank?:PuzzleBank){
  const random=rng(seed);let width=8,height=4,board=new Uint8Array(32),level=1,ended=false,games=0,clears=0,moves=0,policy=0,remaining=0,best=0;
  function exposed(b:Uint8Array,i:number){if(!b[i])return false;const left=i%width,right=width-1-left;let l=true,r=true;for(let n=1;n<=left;n++)if(b[i-n])l=false;for(let n=1;n<=right;n++)if(b[i+n])r=false;return l||r;}
  function reset(){level=bankLevel(bank);width=8+2*Math.floor((level-1)/3);height=4+Math.floor((level-1)/2);board=new Uint8Array(width*height).fill(255);const work=board.slice();for(let k=0;k<board.length/2;k++){const free=Array.from({length:work.length},(_,i)=>i).filter(i=>exposed(work,i));const a=free.splice(Math.floor(random()*free.length),1)[0];const b=free[Math.floor(random()*free.length)];board[a]=board[b]=1+Math.floor(random()*(8+level*2));work[a]=work[b]=0;}remaining=board.length;moves=0;ended=false;policy=bank?.choose(random)??0;}
  function pairs(b:Uint8Array){const f=Array.from({length:b.length},(_,i)=>i).filter(i=>exposed(b,i)),out:number[][]=[];for(let i=0;i<f.length;i++)for(let j=i+1;j<f.length;j++)if(b[f[i]]===b[f[j]])out.push([f[i],f[j]]);return out;}
  function finish(ok:boolean){games++;if(ok)clears++;best=Math.max(best,moves);bank?.observe(policy,ok?1:2*moves/(width*height)-1);ended=true;}
  function step(){if(ended){reset();return;}const options=pairs(board);if(!options.length){finish(!remaining);return;}let bestScore=-Infinity,chosen=options[0];for(const p of options){const b=board.slice();b[p[0]]=b[p[1]]=0;const next=pairs(b).length;const rank=next*(1+policy*.25)+random()/level;if(rank>bestScore){bestScore=rank;chosen=p;}}board[chosen[0]]=board[chosen[1]]=0;remaining-=2;moves++;if(!remaining)finish(true);else if(!pairs(board).length)finish(false);}
  reset();return {step,get board(){return board;},get width(){return width;},get height(){return height;},get level(){return level;},get ended(){return ended;},get games(){return games;},get clears(){return clears;},get remaining(){return remaining;},get moves(){return moves;},get best(){return best;}};
}

// Two-axis simulated steering. Fixed nine contexts and nine actions; no flight history.
export function createVoyagerPilot(seed:number, bank?:GameBank){
  const random=rng(seed);let x=0,y=0,action=4,context=4,elapsed=0,reward=0,samples=0,trials=0;
  function step(baseX:number,baseY:number,near:readonly {x:number;y:number}[],dt:number){
    if(dt<=0)return;
    const threat=near.reduce<{x:number;y:number}|undefined>((best,o)=>!best||Math.hypot(o.x-baseX,o.y-baseY)<Math.hypot(best.x-baseX,best.y-baseY)?o:best,undefined);
    const axis=(v:number)=>v<-.10?0:v>.10?2:1;
    const observed=threat?axis(threat.x-baseX)+3*axis(threat.y-baseY):4;
    const dx=action%3-1,dy=Math.floor(action/3)-1;
    const k=Math.min(1,dt*3);x+=(dx*.30-x)*k;y+=(dy*.30-y)*k;
    if(near.length){const clearance=Math.min(...near.map(o=>Math.hypot(o.x-baseX-x,o.y-baseY-y)));reward+=Math.min(1,clearance/.55)-Math.hypot(x,y)*.22;samples++;}
    elapsed+=dt;
    if(elapsed>=.8){if(samples){bank?.[context].observe(action,reward/samples);trials++;}context=observed;
      action=bank?.[context].choose(random)??Math.floor(random()*9);elapsed=reward=samples=0;}
  }
  return {step,get x(){return x;},get y(){return y;},get action(){return action;},get trials(){return trials;}};
}
// Ecology complexity is a bounded presentation curriculum, linked to retained observations
// and measured positive prediction utility, not a claim of general intelligence.
export function ecosystemStage(bank?:ReturnType<typeof createSceneBandit>){
  if(!bank)return 1;
  const eligible=Array.from(bank.means).filter((_,i)=>bank.counts[i]>=4);
  const best=eligible.length?Math.max(0,...eligible):0;
  return Math.min(sceneDifficulty(bank.observations),1+Math.floor(best*7));
}
// R11: bounded, local puzzle and economy controllers. No replay history or external authority.
export const R11_GAME_NAMES=['KLONDIKE SOLITAIRE','MINESWEEPER','MASTERMIND','SOKOBAN','2048','CONNECT FOUR','REVERSI','NONOGRAM','KAKURO','TOWER OF HANOI','PIPE CONNECTION','CIRCUIT LOGIC','SLIDING PUZZLE','SIMON MEMORY','BREAKOUT','TRAFFIC MANAGEMENT','FACTORY FLOW','COOPERATIVE ROBOTS','SHAPE MATCHING','PROPERTY TRADING','TANGRAM FIT'] as const;
export type R11GameId=typeof R11_GAME_NAMES[number];
type R11Record={rounds:number;clears:number;best:number};
type R11View={cols:number;cells:string[];detail:string;colors?:string[]};
const r11Record=():R11Record=>({rounds:0,clears:0,best:0});
/** Local simulation referee. Not SarahMemoryAgentFirewall execution or authority. */
export function createSimulationReferee(){
 let checks=0,rejected=0,blocked=false;
 const valid=(v:{moves:number;score:number;level:number;cells:number;cols:number})=>Number.isSafeInteger(v.moves)&&v.moves>=0&&v.moves<=600&&Number.isFinite(v.score)&&v.score>=0&&v.score<=1e9&&Number.isSafeInteger(v.level)&&v.level>=1&&v.level<=100&&Number.isSafeInteger(v.cells)&&v.cells>=0&&v.cells<=256&&Number.isSafeInteger(v.cols)&&v.cols>=1&&v.cols<=32;
 return {get checks(){return checks;},get rejected(){return rejected;},get blocked(){return blocked;},reset(){blocked=false;},inspect(v:Parameters<typeof valid>[0]){checks=Math.min(1e9,checks+1);if(!valid(v)){rejected=Math.min(1e9,rejected+1);blocked=true;}return !blocked;},
 guard(action:()=>void){if(blocked)return false;checks=Math.min(1e9,checks+1);try{action();return true;}catch{rejected=Math.min(1e9,rejected+1);blocked=true;return false;}}};
}

function r11Shuffle<T>(a:T[],r:()=>number){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
export function createR11Game(id:R11GameId,seed:number,bank?:ReturnType<typeof createSceneBandit>,record?:R11Record){
 const r=rng(seed),rec=record??r11Record(),referee=createSimulationReferee();let ended=false,score=0,moves=0,level=1,policy=0,status='PLAYING',view:R11View={cols:1,cells:[],detail:''};let tick:()=>void=()=>{};
 const rand=(n:number)=>Math.floor(r()*n);const limit=()=>Math.min(100,1+Math.floor(rec.clears/3));
 function finish(ok:boolean,s:string){if(ended)return;if(!referee.inspect({moves,score,level,cells:view.cells.length,cols:view.cols})){ended=true;status='REFEREE STOP';return;}ended=true;status=s;const prior=rec.best;rec.rounds=Math.min(1000000000,rec.rounds+1);if(ok)rec.clears=Math.min(rec.rounds,rec.clears+1);rec.best=Math.max(prior,Math.min(1000000000,Math.max(0,Math.floor(score))));bank?.observe(policy,ok?Math.min(1,.65+(score>prior?.35:.15)):-.45);}
 function show(cols:number,cells:(string|number)[],detail:string,colors?:string[]){view={cols,cells:cells.map(String),detail,colors};}
 function neighbors(i:number,n:number,m=n){const a:number[]=[];if(i%n)a.push(i-1);if(i%n<n-1)a.push(i+1);if(i>=n)a.push(i-n);if(i<n*(m-1))a.push(i+n);return a;}
 function reset(){referee.reset();ended=false;score=moves=0;status='PLAYING';level=limit();policy=bank?.choose(r)??rand(3);
  switch(id){
   case 'MINESWEEPER':{
    const n=Math.min(14,7+Math.floor(level/12)),count=Math.min(Math.floor(n*n*.25),6+Math.floor(level/4));const mines=new Set(r11Shuffle(Array.from({length:n*n-1},(_,i)=>i+1),r).slice(0,count)),open=new Set<number>(),flags=new Set<number>();
    const near=(i:number)=>Array.from({length:9},(_,j)=>[i%n+j%3-1,Math.floor(i/n)+Math.floor(j/3)-1]).filter(([x,y])=>x>=0&&x<n&&y>=0&&y<n).map(([x,y])=>y*n+x).filter(j=>j!==i);
    const clue=(i:number)=>near(i).filter(j=>mines.has(j)).length;
    function reveal(i:number){if(mines.has(i)){finish(false,'MINE HIT');return;}const q=[i];while(q.length){const j=q.pop()!;if(open.has(j)||flags.has(j))continue;open.add(j);if(!clue(j))q.push(...near(j).filter(k=>!open.has(k)));}score=open.size;if(open.size===n*n-count)finish(true,'CLEAR');}
    const draw=()=>show(n,Array.from({length:n*n},(_,i)=>open.has(i)?clue(i)||'·':flags.has(i)?'⚑':ended&&mines.has(i)?'✹':'■'),`MINES ${count} | OPEN ${open.size} | FLAGS ${flags.size}`);reveal(0);draw();tick=()=>{const unknown=Array.from({length:n*n},(_,i)=>i).filter(i=>!open.has(i)&&!flags.has(i));let safe=-1;const risk=new Map<number,number>();for(const j of open){const ns=near(j),u=ns.filter(i=>!open.has(i)&&!flags.has(i)),left=clue(j)-ns.filter(i=>flags.has(i)).length;if(!u.length)continue;if(left===u.length){u.forEach(i=>flags.add(i));continue;}if(left===0)safe=u[0];else u.forEach(i=>risk.set(i,Math.max(risk.get(i)??0,left/u.length)));}const candidates=unknown.filter(i=>!flags.has(i));if(safe>=0&&!flags.has(safe))reveal(safe);else if(candidates.length){candidates.sort((a,b)=>(risk.get(a)??count/(n*n))-(risk.get(b)??count/(n*n)));reveal(candidates[policy===2?rand(Math.min(2,candidates.length)):0]);}else finish(open.size===n*n-count,'NO SAFE MOVE');draw();};break;
   }
   case 'KLONDIKE SOLITAIRE':{
    const deck=shuffledCards(r),table=Array.from({length:7},(_,i)=>deck.splice(0,i+1)),hidden=table.map(a=>a.length-1),stock=deck,waste:number[]=[],found=[0,0,0,0];let passes=0;const seen=new Set<string>();const rank=(v:number)=>v%13+1,suit=(v:number)=>Math.floor(v/13),red=(v:number)=>suit(v)%2,card=(v:number)=>'A23456789TJQK'[rank(v)-1]+'♠♥♣♦'[suit(v)];
    const draw=()=>show(7,[...table.map((a,i)=>a.length?`${card(a[a.length-1])}/${a.length}`:'—'),...table.map((a,i)=>a.length>hidden[i]?card(a[hidden[i]]):'—'),...found.map((v,i)=>`${'♠♥♣♦'[i]}${v}`),`ST${stock.length}`,waste.length?card(waste[waste.length-1]):'—',`R${passes}`],`FOUNDATIONS ${found.reduce((a,b)=>a+b,0)}/52 | STOCK ${stock.length}`);draw();tick=()=>{const actions:{run:()=>void;v:number}[]=[];const key=()=>JSON.stringify([table,hidden,stock,waste,found,passes]);const top=(a:number[])=>a[a.length-1];const expose=(i:number)=>{if(table[i].length&&hidden[i]>=table[i].length)hidden[i]=table[i].length-1;};
      for(let i=-1;i<7;i++){const a=i<0?waste:table[i];if(!a.length)continue;const v=top(a);if(found[suit(v)]+1===rank(v))actions.push({v:10+policy,run:()=>{a.pop();found[suit(v)]++;if(i>=0)expose(i);}});for(let k=i<0?a.length-1:hidden[i];k<a.length;k++){const z=a[k];for(let j=0;j<7;j++){if(i===j)continue;const b=table[j];if(b.length?(rank(top(b))!==rank(z)+1||red(top(b))===red(z)):rank(z)!==13)continue;if(i>=0&&!b.length&&k===0)continue;actions.push({v:(i>=0&&k===hidden[i]&&hidden[i]>0?7:2)+(policy===1?a.length-k:0),run:()=>{b.push(...a.splice(k));if(i>=0)expose(i);}});}}}
      // Reject previously visited states rather than endlessly moving the same run between piles.
      seen.add(key());actions.sort((a,b)=>b.v-a.v);let moved=false;for(const action of actions){const t=table.map(a=>a.slice()),h=hidden.slice(),w=waste.slice(),f=found.slice();action.run();if(!seen.has(key())){moved=true;break;}t.forEach((a,i)=>table[i].splice(0,table[i].length,...a));hidden.splice(0,7,...h);waste.splice(0,waste.length,...w);found.splice(0,4,...f);}if(!moved){if(stock.length)waste.push(stock.pop()!);else if(waste.length&&passes<Math.max(1,5-Math.floor(level/25))){stock.push(...waste.reverse());waste.length=0;passes++;}else finish(false,'BLOCKED');}score=found.reduce((a,b)=>a+b,0);if(score===52)finish(true,'CLEAR');if(moves>=300)finish(false,'MOVE LIMIT');draw();};break;
   }
   case 'SHAPE MATCHING':{
    const pairs=Math.min(24,6+Math.floor(level/5)),b=r11Shuffle(Array.from({length:pairs*2},(_,i)=>i%pairs),r),known=new Map<number,number>(),matched=new Set<number>();let first=-1,second=-1;const glyph=['●','▲','■','◆','★','⬟'];const symbol=(v:number)=>glyph[v%6]+(1+Math.floor(v/6));
    const draw=()=>show(6,b.map((v,i)=>matched.has(i)?'✓':i===first||i===second?symbol(v):'?'),`MATCHES ${matched.size/2}/${pairs} | MEMORY ${known.size}`);draw();tick=()=>{if(second>=0){first=second=-1;draw();return;}const free=b.map((_,i)=>matched.has(i)?-1:i).filter(i=>i>=0);if(first<0){const a=free.find(i=>known.has(i)&&free.some(j=>j!==i&&known.get(j)===known.get(i)));const unseen=free.filter(i=>!known.has(i));first=a??(unseen.length?unseen[rand(unseen.length)]:free[rand(free.length)]);known.set(first,b[first]);}else{const a=free.find(i=>i!==first&&known.get(i)===known.get(first)),unseen=free.filter(i=>i!==first&&!known.has(i)),other=free.filter(i=>i!==first);second=a??(unseen.length?unseen[rand(unseen.length)]:other[rand(other.length)]);known.set(second,b[second]);if(b[first]===b[second]){matched.add(first);matched.add(second);score=matched.size*50;if(matched.size===b.length)finish(true,'ALL MATCHED');}}draw();};break;
   }
   case 'MASTERMIND':{
    const n=id==='MASTERMIND'?Math.min(5,3+Math.floor(level/30)):Math.min(5,3+Math.floor(level/25)),base=Math.min(6,4+Math.floor(level/25));const secret=Array.from({length:n},()=>rand(base));let candidates=Array.from({length:base**n},(_,i)=>Array.from({length:n},(_,j)=>Math.floor(i/base**j)%base));let guess:number[]=[],exact=0,near=0;
    const result=(a:number[],b:number[])=>{let e=0;const aa=Array(base).fill(0),bb=Array(base).fill(0);a.forEach((v,i)=>{if(v===b[i])e++;else{aa[v]++;bb[b[i]]++;}});return [e,aa.reduce((s,v,i)=>s+Math.min(v,bb[i]),0)];};const glyph=['●','▲','■','◆','★','⬟'];const draw=()=>show(n,guess.map(v=>glyph[v]),`EXACT ${exact} | MISPLACED ${near} | CANDIDATES ${candidates.length}`);draw();tick=()=>{if(!candidates.length){finish(false,'INCONSISTENT');return;}guess=candidates[policy===0?0:policy===1?Math.floor(candidates.length/2):rand(candidates.length)];[exact,near]=result(guess,secret);candidates=candidates.filter(a=>{const [e,k]=result(a,guess);return e===exact&&k===near;});score=Math.max(0,1000-moves*30);if(exact===n)finish(true,'MATCH');else if(moves>=24)finish(false,'LIMIT');draw();};break;
   }
   case 'CONNECT FOUR':case 'REVERSI':{
    const rev=id==='REVERSI',w=rev?8:7,h=rev?8:6,b=Array<number>(w*h).fill(0);let turn=1,passes=0;if(rev){b[27]=b[36]=1;b[28]=b[35]=2;}
    const dirs=[[-1,-1],[0,-1],[1,-1],[-1,0],[1,0],[-1,1],[0,1],[1,1]];function ray(i:number,dx:number,dy:number){const a:number[]=[];let x=i%w+dx,y=(i/w|0)+dy;while(x>=0&&x<w&&y>=0&&y<h){a.push(y*w+x);x+=dx;y+=dy;}return a;}
    const flips=(i:number,p:number)=>dirs.flatMap(([dx,dy])=>{const a:number[]=[];for(const j of ray(i,dx,dy)){if(b[j]===3-p)a.push(j);else return b[j]===p?a:[];}return [];});const wins=(i:number,p:number)=>dirs.some(([dx,dy])=>{let k=1;for(const s of [1,-1])for(const j of ray(i,dx*s,dy*s)){if(b[j]!==p)break;k++;}return k>=4;});const draw=()=>show(w,b.map(v=>v===1?'●':v===2?'○':'·'),`TURN ${turn} | BLACK ${b.filter(v=>v===1).length} WHITE ${b.filter(v=>v===2).length}`);draw();tick=()=>{const legal=b.map((v,i)=>v?-1:i).filter(i=>i>=0&&(rev?flips(i,turn).length>0:i>=w*(h-1)||b[i+w]!==0));if(!legal.length){passes++;if(!rev||passes===2){const a=b.filter(v=>v===1).length,c=b.filter(v=>v===2).length;score=Math.abs(a-c);finish(rev&&a!==c,!rev||a===c?'DRAW':a>c?'BLACK WINS':'WHITE WINS');}else turn=3-turn;draw();return;}passes=0;const opts=legal.map(i=>({i,v:rev?flips(i,turn).length+([0,7,56,63].includes(i)?8:0):wins(i,turn)?100:wins(i,3-turn)?80:4-Math.abs(i%w-3)}));opts.sort((a,b)=>b.v-a.v);const i=opts[rand(Math.min(opts.length,policy===2&&level<30?3:1))].i;if(rev)flips(i,turn).forEach(j=>b[j]=turn);b[i]=turn;score=moves;if(!rev&&wins(i,turn))finish(true,turn===1?'BLACK WINS':'WHITE WINS');turn=3-turn;draw();};break;
   }
   case '2048':{
    const b=Array<number>(16).fill(0),spawn=()=>{const a=b.map((v,i)=>v?-1:i).filter(i=>i>=0);if(a.length)b[a[rand(a.length)]]=r()<.9?2:4;};spawn();spawn();const target=2**Math.min(11,7+Math.floor(level/20));function slide(dir:number){const out=b.slice();let gain=0;for(let i=0;i<4;i++){const idx=Array.from({length:4},(_,j)=>dir===0?i*4+j:dir===1?i*4+3-j:dir===2?j*4+i:(3-j)*4+i);const a=idx.map(j=>b[j]).filter(Boolean),q:number[]=[];for(let j=0;j<a.length;j++){if(a[j]===a[j+1]){q.push(a[j]*2);gain+=a[j]*2;j++;}else q.push(a[j]);}idx.forEach((j,k)=>out[j]=q[k]??0);}return {out,gain};}const draw=()=>show(4,b.map(v=>v||'·'),`TARGET ${target} | MAX ${Math.max(...b)}`);draw();tick=()=>{const a=[0,1,2,3].map(slide).filter(z=>z.out.some((v,i)=>v!==b[i]));if(!a.length){finish(false,'NO MOVES');return;}a.sort((a,b)=>(b.out.filter(v=>!v).length-a.out.filter(v=>!v).length)*(policy===1?100:30)+b.gain-a.gain);b.splice(0,16,...a[0].out);score+=a[0].gain;spawn();if(Math.max(...b)>=target)finish(true,'TARGET');if(moves>=500)finish(false,'LIMIT');draw();};break;
   }
   case 'SOKOBAN':case 'SLIDING PUZZLE':case 'TANGRAM FIT':{
    if(id==='SLIDING PUZZLE'){const n=3,b=Array.from({length:9},(_,i)=>(i+1)%9);let blank=8;for(let j=0;j<10+Math.min(50,level);j++){const a=neighbors(blank,n),k=a[rand(a.length)];[b[blank],b[k]]=[b[k],b[blank]];blank=k;}const goal='123456780',q=[{b:b.slice(),p:[] as number[]}],seen=new Set([b.join('')]);let path:number[]|undefined;for(let at=0;at<q.length&&at<24000;at++){const z=q[at];if(z.b.join('')===goal){path=z.p;break;}const i=z.b.indexOf(0);for(const j of neighbors(i,n)){const a=z.b.slice();[a[i],a[j]]=[a[j],a[i]];const k=a.join('');if(!seen.has(k)){seen.add(k);q.push({b:a,p:[...z.p,j]});}}}const draw=()=>show(3,b.map(v=>v||' '),`SEARCHED ${seen.size} | MOVES ${moves}`);draw();tick=()=>{if(!path){finish(false,'SEARCH LIMIT');return;}const j=path.shift();if(j!==undefined){[b[blank],b[j]]=[b[j],b[blank]];blank=j;}score=Math.max(0,1000-moves);if(b.join('')===goal)finish(true,'SOLVED');draw();};break;}
    if(id==='TANGRAM FIT'){const shapes=[[0,1,4],[0,4,5],[0,1,2],[0,4,8]],target=Array<number>(16).fill(0);let placed=0;const pieces=1+Math.min(3,Math.floor(level/15));for(let i=0;i<pieces;i++){const a=shapes[rand(shapes.length)],opts=Array.from({length:16},(_,j)=>j).filter(j=>a.every(k=>j%4+k%4<4&&j+k<16&&!target[j+k]));if(opts.length){const j=opts[rand(opts.length)];a.forEach(k=>target[j+k]=i+1);placed++;}}const remaining=target.map(v=>v?1:0),out=Array<number>(16).fill(0);const draw=()=>show(8,Array.from({length:32},(_,i)=>i%8<4?remaining[(i/8|0)*4+i%8]?'■':'·':out[(i/8|0)*4+i%8-4]?'◆':'·'),`PIECES ${placed} | COVERED ${out.filter(Boolean).length}`);draw();tick=()=>{const opts=shapes.flatMap(a=>Array.from({length:16},(_,j)=>a.map(k=>j+k)).filter((z,j)=>a.every(k=>j%4+k%4<4&&j+k<16&&remaining[j+k]&&!out[j+k])));if(!opts.length){const fit=out.filter(Boolean).length===remaining.filter(Boolean).length;finish(fit,fit?'FIT COMPLETE':'BLOCKED');draw();return;}const a=opts[policy===0?0:rand(opts.length)];a.forEach(i=>out[i]=1);score=out.filter(Boolean).length;if(score===remaining.filter(Boolean).length)finish(true,'FIT COMPLETE');draw();};break;}
    // Sokoban: single crate, changing goal distance; solve state-space without access to a move script.
    const n=Math.min(10,6+Math.floor(level/20)),walls=new Set<number>();for(let i=0;i<n*n;i++)if(i%n===0||i%n===n-1||i<n||i>=n*(n-1))walls.add(i);let player=n+1,box=2*n+2,goal=(n-2)*n+n-2;for(let i=0;i<Math.floor(level/15);i++){const j=rand(n*n);if(j!==player&&j!==box&&j!==goal)walls.add(j);}let path:number[]|undefined;const q=[{p:player,b:box,a:[] as number[]}],seen=new Set([`${player}:${box}`]);for(let i=0;i<q.length&&i<10000;i++){const z=q[i];if(z.b===goal){path=z.a;break;}for(const j of neighbors(z.p,n)){if(walls.has(j))continue;let k=z.b;if(j===k){k+=j-z.p;if(walls.has(k)||k<0||k>=n*n)continue;}const key=`${j}:${k}`;if(!seen.has(key)){seen.add(key);q.push({p:j,b:k,a:[...z.a,j]});}}}const draw=()=>show(n,Array.from({length:n*n},(_,i)=>i===player?'P':i===box?'■':i===goal?'◎':walls.has(i)?'▓':'·'),`PUSH CRATE TO GOAL | STATES ${seen.size}`);draw();tick=()=>{if(!path){finish(false,'BLOCKED');return;}const j=path.shift();if(j!==undefined){if(j===box)box+=j-player;player=j;}score=Math.max(0,1000-moves);if(box===goal)finish(true,'CLEAR');draw();};break;
   }
   case 'NONOGRAM':case 'KAKURO':case 'CIRCUIT LOGIC':case 'SIMON MEMORY':{
    if(id==='NONOGRAM'){const n=Math.min(7,4+Math.floor(level/25)),solution=Array.from({length:n*n},()=>rand(2));const clue=(a:number[])=>a.join('').split('0').filter(Boolean).map(x=>x.length).join(',')||'0';const rows=Array.from({length:n},(_,i)=>clue(solution.slice(i*n,(i+1)*n))),cols=Array.from({length:n},(_,i)=>clue(solution.filter((_,j)=>j%n===i)));const opts=rows.map(s=>Array.from({length:2**n},(_,k)=>Array.from({length:n},(_,j)=>(k>>j)&1)).filter(a=>clue(a)===s));let board:number[]=[],nodes=0,answer:number[]|undefined;function solve(i:number,b:number[]){if(answer||nodes++>20000)return;if(i===n){if(cols.every((s,j)=>clue(b.filter((_,k)=>k%n===j))===s))answer=b;return;}for(const a of opts[i])solve(i+1,[...b,...a]);}solve(0,[]);const draw=()=>show(n+1,['',...cols,...Array.from({length:n},(_,i)=>[rows[i],...Array.from({length:n},(_,j)=>board[i*n+j]===undefined?'?':board[i*n+j]?'■':'·')]).flat()],`ROW/COLUMN RUNS | SEARCH ${nodes}`);draw();tick=()=>{if(!answer){finish(false,'SEARCH LIMIT');return;}board.push(answer[board.length]);score=board.length;if(board.length===n*n)finish(true,'SOLVED');draw();};break;}
    if(id==='KAKURO'){const n=Math.min(4,2+Math.floor(level/30)),digits=r11Shuffle(Array.from({length:9},(_,i)=>i+1),r),rowOrder=r11Shuffle(Array.from({length:n},(_,i)=>i),r),colOrder=r11Shuffle(Array.from({length:n},(_,i)=>i),r),target=rowOrder.map(i=>colOrder.map(j=>digits[(i+j)%n])); // valid distinct-digit sums
     const rs=target.map(a=>a.reduce((x,y)=>x+y,0)),cs=Array.from({length:n},(_,j)=>target.reduce((s,a)=>s+a[j],0)),b=Array<number>(n*n).fill(0);let nodes=0,answer:number[]|undefined,reveal=0;function solve(i:number){if(answer||nodes++>24000)return;if(i===b.length){answer=b.slice();return;}const y=i/n|0,x=i%n;for(let v=1;v<=9;v++){const row=b.slice(y*n,i),col=b.filter((_,j)=>j%n===x&&j<i);if(row.includes(v)||col.includes(v))continue;const a=row.reduce((s,v)=>s+v,0)+v,c=col.reduce((s,v)=>s+v,0)+v;if(x===n-1?a!==rs[y]:a>=rs[y])continue;if(y===n-1?c!==cs[x]:c>=cs[x])continue;b[i]=v;solve(i+1);b[i]=0;}}solve(0);const draw=()=>show(n+1,['Σ',...cs,...rs.flatMap((s,i)=>[s,...Array.from({length:n},(_,j)=>i*n+j<reveal?answer?.[i*n+j]??'?':'?')])],`CROSS SUMS | STATES ${nodes}`);draw();tick=()=>{if(!answer){finish(false,'SEARCH LIMIT');return;}score=++reveal;if(reveal===n*n)finish(true,'SOLVED');draw();};break;}
    if(id==='CIRCUIT LOGIC'){const n=Math.min(6,3+Math.floor(level/25)),gates=Array.from({length:n-1},()=>rand(3)),inputs=Array.from({length:n},()=>rand(2));let guess=0;const evalGate=(a:number,b:number,g:number)=>g===0?a&b:g===1?a|b:a^b;const calc=(a:number[])=>a.slice(1).reduce((v,x,i)=>evalGate(v,x,gates[i]),a[0]);const target=calc(inputs);const draw=()=>show(n,[...gates.map(g=>['AND','OR','XOR'][g]),'→'+target,...Array.from({length:n},(_,i)=>(guess>>i)&1)],`FIND INPUTS FOR OUTPUT ${target}`);draw();tick=()=>{const a=Array.from({length:n},(_,i)=>(guess>>i)&1);score=Math.max(0,100-moves);if(calc(a)===target)finish(true,'OUTPUT MATCH');else if(++guess>=2**n)finish(false,'LIMIT');draw();};break;}
    const n=Math.min(40,4+Math.floor(level/3)),seq=Array.from({length:n},()=>rand(4)),memory:number[]=[],glyph=['●','▲','■','◆'];let pos=0,phase='WATCH';const draw=()=>show(8,Array.from({length:n},(_,i)=>i<pos&&phase==='WATCH'?glyph[seq[i]]:i<memory.length?glyph[memory[i]]:'·'),`${phase} | LENGTH ${n} | POSITION ${pos}`);draw();tick=()=>{if(phase==='WATCH'){memory.push(seq[pos++]);if(pos===n){phase='RECALL';pos=0;}}else{if(memory[pos]!==seq[pos]){finish(false,'MISMATCH');return;}score=++pos;if(pos===n)finish(true,'RECALLED');}draw();};break;
   }
   case 'TOWER OF HANOI':{
    const n=Math.min(9,3+Math.floor(level/15)),pegs=[Array.from({length:n},(_,i)=>n-i),[] as number[],[] as number[]],path:number[][]=[];function solve(n:number,a:number,b:number,c:number){if(!n)return;solve(n-1,a,c,b);path.push([a,c]);solve(n-1,b,a,c);}solve(n,0,1,2);const draw=()=>show(3,Array.from({length:n},(_,i)=>pegs.map(p=>p[n-i-1]??'·')).flat(),`DISKS ${n} | OPTIMAL ${2**n-1} MOVES`);draw();tick=()=>{const [a,b]=path.shift()!;const v=pegs[a].pop()!;if(pegs[b].length&&pegs[b][pegs[b].length-1]<v){finish(false,'ILLEGAL');return;}pegs[b].push(v);score=moves;if(!path.length)finish(pegs[2].length===n,'SOLVED');draw();};break;
   }
   case 'PIPE CONNECTION':case 'COOPERATIVE ROBOTS':{
    const n=Math.min(15,7+Math.floor(level/12)),wall=new Set(r11Shuffle(Array.from({length:n*n-2},(_,i)=>i+1),r).slice(0,Math.floor(n*n*.17))),positions=id==='COOPERATIVE ROBOTS'?[0,n-1]:[0],goals=positions.map((_,i)=>n*n-1-i*(n-1)),visited=new Set<number>(),done=new Set<number>();let agent=0;const draw=()=>show(n,Array.from({length:n*n},(_,i)=>positions.includes(i)?'●':goals.includes(i)?'◎':wall.has(i)?'▓':visited.has(i)?'─':'·'),`CONNECTED ${done.size}/${positions.length} | ROUTING`);draw();tick=()=>{agent=(agent+1)%positions.length;if(done.has(agent))return;const start=positions[agent],goal=goals[agent],q=[start],prev=new Map<number,number>([[start,-1]]);for(let j=0;j<q.length;j++){if(q[j]===goal)break;for(const k of neighbors(q[j],n))if((!wall.has(k)||k===goal)&&!prev.has(k)&&(!positions.includes(k)||k===start)){prev.set(k,q[j]);q.push(k);}}if(!prev.has(goal)){finish(false,'NO ROUTE');return;}let k=goal;while(prev.get(k)!==start&&k!==start)k=prev.get(k)!;positions[agent]=k;visited.add(start);if(k===goal)done.add(agent);score=done.size*100+visited.size;if(done.size===positions.length)finish(true,'CONNECTED');draw();};break;
   }
   case 'BREAKOUT':{
    const w=12,h=10,bricks=new Set(Array.from({length:w*(2+Math.min(3,Math.floor(level/20)))},(_,i)=>i));let x=5,y=7,dx=1,dy=-1,pad=5,lives=3;const draw=()=>show(w,Array.from({length:w*h},(_,i)=>i===Math.round(y)*w+Math.round(x)?'●':bricks.has(i)?'■':i/w>=h-1&&Math.abs(i%w-pad)<=1?'▬':'·'),`BRICKS ${bricks.size} | LIVES ${lives}`);draw();tick=()=>{const speed=1+Math.floor(level/25);for(let i=0;i<speed&&!ended;i++){pad+=Math.sign(x+dx*(policy===1?2:0)-pad);pad=Math.max(1,Math.min(w-2,pad));if(x+dx<0||x+dx>=w)dx=-dx;if(y+dy<0)dy=-dy;x+=dx;y+=dy;const k=y*w+x;if(bricks.delete(k)){score+=10;dy=-dy;}if(y>=h-1){if(Math.abs(x-pad)<=1){dy=-1;y=h-2;}else{lives--;x=5;y=7;dy=-1;if(!lives)finish(false,'GAME OVER');}}if(!bricks.size)finish(true,'CLEAR');}draw();};break;
   }
   case 'TRAFFIC MANAGEMENT':case 'FACTORY FLOW':{
    const q=[0,0,0,0],capacity=Math.max(5,15-Math.floor(level/10));let served=0,dropped=0,active=0;const draw=()=>show(4,[...q.map((v,i)=>`Q${i+1}:${v}`),...q.map((_,i)=>i===active?'GO':'WAIT')],`SERVED ${served} | OVERFLOW ${dropped} | CAP ${capacity}`);draw();tick=()=>{for(let i=0;i<4;i++)if(r()<.25+level*.004){if(q[i]<capacity)q[i]++;else dropped++;}active=chooseTrafficApproach(q,active,policy);const n=Math.min(q[active],id==='FACTORY FLOW'?3:2);q[active]-=n;served+=n;score=Math.max(0,served-dropped*3);if(moves>=80+level)finish(dropped===0,'SHIFT COMPLETE');draw();};break;
   }
   case 'PROPERTY TRADING':{
    const n=20,owner=Array<number>(n).fill(-1),price=Array.from({length:n},()=>60+rand(15)*10),cash=[1000,1000],pos=[0,0];let turn=0,round=0;const draw=()=>show(5,owner.map((v,i)=>`${i}:${v<0?'$'+price[i]:v===0?'A':'B'}`),`A $${cash[0]} | B $${cash[1]} | TURN ${turn+1} | ROUND ${round}`);draw();tick=()=>{const p=turn,old=pos[p];pos[p]=(old+2+rand(6)+rand(6))%n;if(pos[p]<old)cash[p]+=100;const i=pos[p];if(owner[i]<0&&cash[p]-price[i]>(p===0?[100,250,400][policy]:150+level*2)){cash[p]-=price[i];owner[i]=p;}else if(owner[i]>=0&&owner[i]!==p){const rent=Math.floor(price[i]*.2);cash[p]-=rent;cash[owner[i]]+=rent;}turn=1-turn;round+=Number(turn===0);const wealth=cash.map((v,j)=>v+owner.reduce((s,a,i)=>s+(a===j?price[i]:0),0));score=Math.max(0,wealth[0]);if(cash.some(v=>v<0)||round>=30+level)finish(wealth[0]>wealth[1],wealth[0]===wealth[1]?'DRAW':wealth[0]>wealth[1]?'A WINS':'B WINS');draw();};break;
   }
  }
 }
 reset();return {id,get ended(){return ended;},get score(){return score;},get moves(){return moves;},get level(){return level;},get status(){return status;},get record(){return rec;},get view(){return view;},get referee(){return {checks:referee.checks,rejected:referee.rejected,blocked:referee.blocked};},step(){if(ended){reset();return;}moves++;if(!referee.guard(tick)||!referee.inspect({moves,score,level,cells:view.cells.length,cols:view.cols})){ended=true;status='REFEREE STOP';return;}if(!ended&&moves>=600)finish(false,'STEP LIMIT');}};
}

// R13: synthetic English word exercises; the vocabulary is game fixture data, not an answer source.
export const LANGUAGE_GAME_NAMES=['SCRABBLE / WORD RACK','CROSSWORD','WORD FINDER','OCR / LETTER LAB'] as const;
export type LanguageGameId=typeof LANGUAGE_GAME_NAMES[number];
const WORD_FIXTURES:readonly (readonly [string,string])[]=[
 ['APPLE','FRUIT'],['BREAD','BAKED FOOD'],['CHAIR','SEAT'],['CLOUD','SKY VAPOR'],['DANCE','RHYTHMIC MOTION'],['EARTH','OUR PLANET'],['FLAME','FIRE LIGHT'],['GRASS','LAWN PLANT'],['HOUSE','HOME BUILDING'],['IMAGE','PICTURE'],['JUICE','FRUIT DRINK'],['KNIFE','CUTTING TOOL'],['LIGHT','ILLUMINATION'],['MOUSE','SMALL RODENT'],['NIGHT','AFTER DARK'],['OCEAN','LARGE SEA'],['PLANT','LIVING GREEN ORGANISM'],['QUEEN','ROYAL RULER'],['RIVER','FLOWING WATER'],['STONE','ROCK'],['TRAIN','RAIL VEHICLE'],['UNITY','TOGETHERNESS'],['VOICE','SPOKEN SOUND'],['WATER','H2O'],['YOUTH','EARLY LIFE'],['ZEBRA','STRIPED ANIMAL'],['BRIDGE','CROSSING STRUCTURE'],['CIRCUIT','CLOSED ELECTRICAL PATH'],['FOREST','MANY TREES'],['GARDEN','CULTIVATED PLOT'],['MEMORY','RETAINED INFORMATION'],['PLANET','ORBITING WORLD'],['ROBOT','PROGRAMMABLE MACHINE'],['SIGNAL','INFORMATION CARRIER'],['SYSTEM','CONNECTED COMPONENTS'],['WINDOW','GLAZED OPENING'],['ENGINE','POWER MACHINE'],['FLOWER','BLOSSOM'],['LOGIC','VALID REASONING'],['SHAPE','GEOMETRIC FORM'],['VECTOR','DIRECTED QUANTITY'],['NETWORK','CONNECTED NODES']];
// Original 5x5 raster alphabet, generated corruption is independent of prediction.
export const OCR_GLYPHS=['0111010001111111000110001','1111010001111101000111110','0111110000100001000001111','1111010001100011000111110','1111110000111101000011111','1111110000111101000010000','0111110000101111000101111','1000110001111111000110001','1111100100001000010011111','0011100010000101001001100','1000110010111001001010001','1000010000100001000011111','1000111011101011000110001','1000111001101011001110001','0111010001100011000101110','1111010001111101000010000','0111010001101011001001101','1111010001111101001010001','0111110000011100000111110','1111100100001000010000100','1000110001100011000101110','1000110001100010101000100','1000110001101011101110001','1000101010001000101010001','1000101010001000010000100','1111100010001000100011111'] as const;
const OCR_ALPHABET='ABCDEFGHIJKLMNOPQRSTUVWXYZ';
export function createOcrLearner(){
 const weights=new Float32Array(650),counts=new Uint16Array(26);let trials=0,correct=0;
 return {get trials(){return trials;},get correct(){return correct;},predict(pixels:readonly number[]){let best=-1,dist=Infinity;for(let k=0;k<26;k++){if(!counts[k])continue;let d=0;for(let j=0;j<25;j++)d+=(pixels[j]-weights[k*25+j])**2;if(d<dist){dist=d;best=k;}}return best;},
 observe(label:number,pixels:readonly number[],predicted:number){if(!Number.isInteger(label)||label<0||label>=26||pixels.length!==25||pixels.some(x=>x!==0&&x!==1))return;const n=Math.min(64,counts[label]+1);for(let j=0;j<25;j++){const i=label*25+j;weights[i]+=(pixels[j]-weights[i])/n;}counts[label]=n;trials=Math.min(1e9,trials+1);if(predicted===label)correct=Math.min(trials,correct+1);},
 checkpoint(){return {w:btoa(Array.from(weights,x=>String.fromCharCode(Math.round(x*255))).join('')),c:Array.from(counts),n:trials,k:correct};},restore(v:any){if(!v||typeof v.w!=='string'||v.w.length!==868||!Array.isArray(v.c)||v.c.length!==26||!v.c.every((x:unknown)=>typeof x==='number'&&Number.isInteger(x)&&x>=0&&x<=64)||!Number.isInteger(v.n)||v.n<0||v.n>1e9||!Number.isInteger(v.k)||v.k<0||v.k>v.n||v.c.reduce((a:number,b:number)=>a+b,0)>v.n)return false;let raw:string;try{raw=atob(v.w);}catch{return false;}if(raw.length!==650||btoa(raw)!==v.w)return false;for(let i=0;i<650;i++)weights[i]=raw.charCodeAt(i)/255;counts.set(v.c);trials=v.n;correct=v.k;return true;}};
}
let matrixVerifiedOcr:ReturnType<typeof createOcrLearner>|undefined;
export function useVerifiedMatrixOcr(records:unknown):boolean{if(!Array.isArray(records)||records.length<1||records.length>8)return false;const row=records[0];if(!row||row.scope!=='synthetic_glyph_ocr_only'||row.execution_authority!==false||row.benchmark?.verified!==true)return false;const reader=createOcrLearner();if(!reader.restore(row.weights))return false;matrixVerifiedOcr=reader;return true;}
export function clearVerifiedMatrixOcr(){matrixVerifiedOcr=undefined;}
export function ocrRaster(label:number,random:()=>number,noise:number){return Array.from(OCR_GLYPHS[label],v=>Number(v)^(random()<noise?1:0));}
const tilePoints=(word:string)=>Array.from(word,ch=> 'QZ'.includes(ch)?10:'JX'.includes(ch)?8:'K'.includes(ch)?5:'FHVWY'.includes(ch)?4:'BCMP'.includes(ch)?3:'DG'.includes(ch)?2:1).reduce((a,b)=>a+b,0);
export function createLanguageGame(id:LanguageGameId,seed:number,bank?:ReturnType<typeof createSceneBandit>,record?:R11Record,ocr?:ReturnType<typeof createOcrLearner>,vocabulary?:number[]){
 const random=rng(seed),rec=record??r11Record(),ref=createSimulationReferee(),reader=ocr??createOcrLearner();let ended=false,score=0,moves=0,level=1,policy=0,status='PLAYING',view:R11View={cols:1,cells:[],detail:''};let run=()=>{};
 const show=(cols:number,cells:string[],detail:string,colors?:string[])=>{view={cols,cells,detail,colors};};
 const learnWord=(word:string)=>{const i=WORD_FIXTURES.findIndex(([w])=>w===word);if(vocabulary&&i>=0)vocabulary[i]=Math.min(1e9,vocabulary[i]+1);};
 function finish(ok:boolean,message:string){if(ended)return;ended=true;status=message;const old=rec.best;rec.rounds=Math.min(1e9,rec.rounds+1);if(ok)rec.clears=Math.min(rec.rounds,rec.clears+1);rec.best=Math.max(old,score);bank?.observe(policy,ok?(score>old?1:.65):-.5);}
 function reset(){ended=false;score=moves=0;status='PLAYING';ref.reset();level=Math.min(100,1+Math.floor(rec.clears/3));policy=bank?.choose(random)??0;
  if(id==='SCRABBLE / WORD RACK'){
   const rackSize=7+Math.min(5,Math.floor(level/20)),eligible=WORD_FIXTURES.filter(([w])=>w.length<=rackSize),target=eligible[Math.floor(random()*eligible.length)][0],rack=r11Shuffle([...target,...Array.from({length:rackSize-target.length},()=>OCR_ALPHABET[Math.floor(random()*26)])],random),fits=(w:string)=>Array.from(w).every(ch=>w.split(ch).length<=rack.join('').split(ch).length),legal=eligible.map(x=>x[0]).filter(fits),sorted=legal.slice().sort((a,b)=>policy===0?tilePoints(b)-tilePoints(a):policy===1?b.length-a.length||tilePoints(b)-tilePoints(a):tilePoints(b)/b.length-tilePoints(a)/a.length);let chosen='';const best=Math.max(...legal.map(tilePoints));show(rackSize,rack,'FIND HIGHEST VALUE WORD FROM RACK');run=()=>{if(!chosen){chosen=sorted[0];show(rackSize,[...rack,...Array.from(chosen)],`PLAY ${chosen} | MAX ${best}`);score=tilePoints(chosen);if(fits(chosen))learnWord(chosen);finish(fits(chosen)&&score===best,score===best?'BEST RACK WORD':'VALID WORD');}};
  }else if(id==='CROSSWORD'){
   const n=11,board=Array<string>(n*n).fill(''),filled=new Set<number>(),used=new Set<string>(),entries:{word:string;clue:string;indices:number[]}[]=[];const fixtures=r11Shuffle([...WORD_FIXTURES],random);const add=(word:string,clue:string,indices:number[])=>{indices.forEach((v,i)=>board[v]=word[i]);entries.push({word,clue,indices});used.add(word);};
   const first=fixtures[0];add(first[0],first[1],Array.from(first[0],(_,i)=>5*n+2+i));
   for(const [word,clue] of fixtures){if(entries.length>=Math.min(6,2+Math.floor(level/12)))break;if(used.has(word))continue;let placed=false;for(let j=0;j<first[0].length&&!placed;j++){const x=2+j;for(let k=0;k<word.length;k++){const y=5-k;if(word[k]!==first[0][j]||y<0||y+word.length>n)continue;const indices=Array.from(word,(_,i)=>(y+i)*n+x);if(indices.some((v,i)=>board[v]&&board[v]!==word[i])||indices.filter(v=>board[v]).length!==1||entries.slice(1).some(e=>Math.abs(e.indices[0]%n-x)<=1))continue;add(word,clue,indices);placed=true;break;}}}
   let entry=0;const draw=()=>show(n,board.map((v,i)=>v?(filled.has(i)?v:'□'):'■'),entries[entry]?`CLUE ${entry+1}/${entries.length}: ${entries[entry].clue}`:'ALL CLUES FILLED',board.map((v,i)=>filled.has(i)?'#91e3b5':v?'#e2eaf3':'#34475a'));draw();run=()=>{const e=entries[entry],candidates=WORD_FIXTURES.filter(([w,clue])=>clue===e.clue&&w.length===e.indices.length&&e.indices.every((v,i)=>!filled.has(v)||board[v]===w[i]));if(candidates.length!==1){finish(false,'AMBIGUOUS CLUE');return;}e.indices.forEach(v=>filled.add(v));score+=e.word.length*10;learnWord(candidates[0][0]);entry++;draw();if(entry===entries.length)finish(true,'CROSSWORD SOLVED');};
  }else if(id==='WORD FINDER'){
   const n=Math.min(16,9+Math.floor(level/14)),grid=Array<string>(n*n).fill(''),targets:string[]=[],found=new Set<number>(),dirs=[[1,0],[0,1],[1,1],[-1,1],[-1,0],[0,-1],[-1,-1],[1,-1]];const at=(x:number,y:number)=>y*n+x;for(const [word] of r11Shuffle([...WORD_FIXTURES],random)){if(targets.length>=Math.min(8,3+Math.floor(level/15)))break;for(let trial=0;trial<90;trial++){const x=Math.floor(random()*n),y=Math.floor(random()*n),[dx,dy]=dirs[Math.floor(random()*dirs.length)],ex=x+dx*(word.length-1),ey=y+dy*(word.length-1);if(ex<0||ex>=n||ey<0||ey>=n)continue;const cells=Array.from(word,(_,k)=>at(x+dx*k,y+dy*k));if(cells.some((v,k)=>grid[v]&&grid[v]!==word[k]))continue;cells.forEach((v,k)=>grid[v]=word[k]);targets.push(word);break;}}for(let i=0;i<grid.length;i++)grid[i]||=OCR_ALPHABET[Math.floor(random()*26)];let index=0;const draw=()=>show(n,grid,`FIND ${targets[index]??'COMPLETE'} | ${index}/${targets.length}`,grid.map((_,i)=>found.has(i)?'#91e3b5':'#e2eaf3'));draw();run=()=>{const word=targets[index];let match:number[]|undefined;const scan=policy===1?[...dirs].reverse():policy===2?[...dirs.slice(4),...dirs.slice(0,4)]:dirs;for(let y=0;y<n&&!match;y++)for(let x=0;x<n&&!match;x++)for(const [dx,dy] of scan){const ex=x+dx*(word.length-1),ey=y+dy*(word.length-1);if(ex<0||ex>=n||ey<0||ey>=n)continue;const path=Array.from(word,(_,k)=>at(x+dx*k,y+dy*k));if(path.every((v,k)=>grid[v]===word[k])){match=path;break;}}if(!match){finish(false,'WORD NOT FOUND');return;}match.forEach(v=>found.add(v));score+=word.length*10;learnWord(word);index++;draw();if(index===targets.length)finish(true,'ALL WORDS FOUND');};
  }else{
   const order=r11Shuffle(Array.from({length:26},(_,i)=>i),random),noise=Math.min(.24,.04+level*.002),quota=26;let index=0,hits=0;let pixels=ocrRaster(order[0],random,noise);const draw=(detail:string)=>show(5,pixels.map(v=>v?'■':'·'),detail,pixels.map(v=>v?'#f4c779':'#526071'));draw('READ UNKNOWN RASTER LETTER');run=()=>{const label=order[index],pred=ocr?reader.predict(pixels):OCR_GLYPHS.map((g,i)=>({i,d:Array.from(g,(v,j)=>Number(v)!==pixels[j]?1:0).reduce<number>((a,b)=>a+b,0)})).sort((a,b)=>a.d-b.d||a.i-b.i)[0].i;if(pred===label)hits++;if(ocr)reader.observe(label,pixels,pred);score=hits*10;index++;const detail=`READ ${pred<0?'?':OCR_ALPHABET[pred]} / ACTUAL ${OCR_ALPHABET[label]} | ${hits}/${index}`;draw(detail);if(index===quota){finish(hits>=Math.ceil(quota*.7),`${hits}/${quota} CORRECT`);return;}pixels=ocrRaster(order[index],random,noise);draw(detail+" | NEXT");};
  }
 }
 reset();return {id,get ended(){return ended;},get score(){return score;},get moves(){return moves;},get level(){return level;},get status(){return status;},get record(){return rec;},get view(){return view;},get referee(){return {checks:ref.checks,rejected:ref.rejected,blocked:ref.blocked};},step(){if(ended){reset();return;}moves++;if(!ref.guard(run)||!ref.inspect({moves,score,level,cells:view.cells.length,cols:view.cols})){ended=true;status='REFEREE STOP';}else if(!ended&&moves>=600)finish(false,'STEP LIMIT');}};
}

// Civilizations are bounded simulated inhabitants, not execution-capable backend agents.
export const CIVILIZATION_STAGES=['WILDERNESS','SETTLEMENT','VILLAGE','TOWN','CITY','METROPOLIS','ORBITAL COLONY','SPACEFARING CITY'] as const;
export const CIVILIZATION_ROLES=['Farmer','Woodcutter','Builder','Scientist','Doctor','Craftsman','Blacksmith','Hunter','Gatherer','Fisherman','Civil defense','Merchant'] as const;
const ROLE_COUNT=CIVILIZATION_ROLES.length;
const ROLE_ROSTER=[0,1,2,3,4,5,6,7,8,9,10,11,0,1,2,9];
const roleArray=()=>Array<number>(ROLE_COUNT).fill(0);
type CivFaction={food:number;wood:number;wealth:number;homes:number;knowledge:number;relations:number;ore:number;tools:number;goods:number;health:number;security:number};
export const CITIZEN_COURSES=["PAC-MAN","FALKEN MAZE",...R11_GAME_NAMES] as const;
const COURSE_SIZES=[4,6,...R11_GAME_NAMES.map(()=>3)];
const COURSE_POLICIES=COURSE_SIZES.reduce((a,b)=>a+b,0);
const courseDefaults=()=>({xp:0,courseRounds:Array<number>(CITIZEN_COURSES.length).fill(0),courseScores:Array<number>(COURSE_POLICIES).fill(50),courseVisits:Array<number>(COURSE_POLICIES).fill(0)});
type CivCitizen={id:number;faction:number;x:number;y:number;skill:number;work:number;reward:number[];visits:number[];skills:number[];wallet:number;vehicle?:number;generation:number;parent:number;arenaRounds:number;arenaWins:number;arenaFailures:number;arenaFitness:number;arenaPolicyScores:number[];arenaPolicyVisits:number[];xp:number;courseRounds:number[];courseScores:number[];courseVisits:number[]};
/** Bounded retirement evidence, generated only by the existing arena lifecycle. */
export const WORLD_RETIREMENT_LIMIT=128;
export type WorldRetirement={sequence:number;tick:number;id:number;generation:number;faction:number;work:number;rounds:number;wins:number;fitness:number;score:number;parent:number;parentGeneration:number};
export const WORLD_RETIREMENT_REASON='Historical policy: three consecutive TRON arena scores below 40 with qualified lineage. V5 retains the individual.';
// R10: bounded local citizen decisions, typed messages, and census audit.
export type CitizenPacket={seq:number;tick:number;from:number;fg:number;to:number;tg:number;kind:0|1|2|3|4|5|6|7|8|9|10|11|12|13;zone:number;a:number;b:number};
/** Compact functional self-model: observed body/readiness, reflected goals,
 * signed outcome and adaptive preferences. Data only; never host authority. */
type CitizenSelfMemory=number[]; // fixed 18 integers, validated on restore
export type CitizenSelfView={observedTick:number;turns:number;goal:number;reviews:number;progress:number;outcome:number;wellbeing:number;stress:number;preferredGoal:number};
const selfBounds=(v:unknown,min:number,max:number)=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=min&&v<=max;
function validCitizenSelf(v:unknown,tick:number,turns:number):v is CitizenSelfMemory{
 return Array.isArray(v)&&v.length===18&&selfBounds(v[0],0,tick)&&selfBounds(v[1],0,8)&&v.slice(2,6).every(x=>selfBounds(x,0,100))&&selfBounds(v[6],0,1e9)&&selfBounds(v[7],0,10)&&selfBounds(v[8],0,12)&&selfBounds(v[9],0,turns)&&selfBounds(v[10],0,v[9])&&selfBounds(v[11],-1,1)&&v.slice(12).every(x=>selfBounds(x,0,16));
}
function initialCitizenSelf(p:Life,m:CitizenMind,tick:number):CitizenSelfMemory{
 return [tick,0,p.health,p.hunger,p.education,p.motivation,m.learned,m.affinity,m.knowledge?.length??0,0,0,0,8,8,8,8,8,8];
}
/** Observe the outcome of the previous objective. These are measured changes
 * between turns, not causal proof, subjective emotion, or model training. */
function reflectCitizenSelf(p:Life,m:CitizenMind,tick:number){
 const a=m.self??initialCitizenSelf(p,m,tick);
 if(a[0]>=tick){m.self=a;return;}
 let delta=0;
 switch(a[1]){
  case 1:delta=a[3]-p.hunger;break;
  case 2:delta=p.health-a[2];break;
  case 3:delta=(p.education-a[4])+(m.learned-a[6]);break;
  case 4:delta=m.affinity-a[7];break;
  case 5:case 6:delta=p.motivation-a[5];break;
  case 7:case 8:delta=Math.max(m.learned-a[6],(m.knowledge?.length??0)-a[8]);break;
 }
 if(a[1]>0){
  const outcome=Math.sign(delta);a[9]=plus(a[9]);if(outcome>0)a[10]=plus(a[10]);a[11]=outcome;
  if(a[1]>=3)a[12+a[1]-3]=Math.max(0,Math.min(16,a[12+a[1]-3]+outcome));
 }
 a[0]=tick;a[2]=p.health;a[3]=p.hunger;a[4]=p.education;a[5]=p.motivation;a[6]=m.learned;a[7]=m.affinity;a[8]=m.knowledge?.length??0;
 m.self=a;
}
function citizenSelfView(p:Life|undefined,m:CitizenMind|undefined):CitizenSelfView|undefined{
 const a=m?.self;if(!p||!m||!a||m.id!==p.id||m.generation!==p.generation)return;
 const preferred=a.slice(12).reduce((best,x,i,rows)=>x>rows[best]?i:best,0);
 const preference=a[12+preferred]>8?preferred+3:0;
 return {observedTick:a[0],turns:m.turns,goal:m.goal,reviews:a[9],progress:a[10],outcome:a[11],
  wellbeing:Math.round((p.health+p.motivation+(100-p.hunger))/3),stress:Math.round((100-p.health+p.hunger+100-p.motivation)/3),preferredGoal:preference};
}
type CitizenMind={id:number;generation:number;turns:number;last:number;goal:number;learned:number;peer:number;affinity:number;firstContact:number;bondTick:number;ceremony:boolean;knowledge?:number[];self?:CitizenSelfMemory};
type ResearchPublication={seq:number;tick:number;zone:number;author:number;generation:number;reviewer:number;reviewerGeneration:number;policy:number;train:number;baseline:number;test:number};
type CitizenCognition={publications?:ResearchPublication[];researchAttempts?:number;researchAccepted?:number;teachings?:number;inherited?:number;cursor:number;sequence:number;studies:number;marriages:number;projects:number;weddings:number;leisure:number;anchor:{population:number;births:number;deaths:number;tick:number};minds:CitizenMind[];packets:CitizenPacket[]};
const createCitizenCognition=(population=0,births=0,deaths=0,tick=0):CitizenCognition=>({cursor:0,sequence:0,studies:0,marriages:0,projects:0,weddings:0,leisure:0,anchor:{population,births,deaths,tick},minds:[],packets:[]});
export type CivilizationState={cognition:CitizenCognition;curriculum:WorldCurriculum;life:CivilLife;ecosystem:WorldEcosystem;retirementLedger:WorldRetirement[];society:SocietyState;worldMemory:WorldMemoryState;utilities:RegionalUtility[];market:RegionalMarketState;seed:number;tick:number;stage:number;stable:number;trade:number;disputes:number;event:number;retirements:number;births:number;factions:CivFaction[];citizens:CivCitizen[]};
// S14: compact local decision/relationship evidence owned by the existing academy bank.
// Identity slot + generation is the only binding. The separate primary avatar uses slot 48.
// No raw dialogue, private user data, credentials, system prompts or executable instructions.
export const WORLD_PRIMARY_SLOT=48;
const LEGACY_MIND_LIMIT=49,LEGACY_RELATION_LIMIT=48,WORLD_MEMORY_BYTES=2925;
const relationshipBudget=(s:CivilizationState)=>Math.max(48,s.citizens.length*6);
export const WORLD_SOCIAL_TOPICS=['community','commerce','research','infrastructure','food supply','healthcare'] as const;
export type WorldDecisionRecord={id:number;generation:number;seed:number;needs:number[];means:number[];visits:number[];counts:number[]};
export type WorldRelationRecord={a:number;ag:number;b:number;bg:number;tick:number;count:number;affinity:number;topic:number};
export type WorldMemoryState={minds:WorldDecisionRecord[];relations:WorldRelationRecord[]};
const emptyWorldMemory=():WorldMemoryState=>({minds:[],relations:[]});
const memoryId=(v:unknown):v is number=>v===WORLD_PRIMARY_SLOT||isCitizenId(v);
function validMind(r:any):r is WorldDecisionRecord{return Boolean(r&&memoryId(r.id)&&validRecord(r.generation,1e9)&&validRecord(r.seed,0xffffffff)&&validRecords(r.needs,5,255)&&validRecords(r.means,6,255)&&validRecords(r.visits,6,64)&&validRecords(r.counts,4,1e9)&&r.counts[1]+r.counts[2]<=r.counts[0]&&r.counts[3]<=r.counts[0]);}
function validRelation(r:any):r is WorldRelationRecord{return Boolean(r&&memoryId(r.a)&&memoryId(r.b)&&r.a<r.b&&validRecord(r.ag,1e9)&&validRecord(r.bg,1e9)&&validRecord(r.tick,1e9)&&validRecord(r.count,65535)&&r.count>0&&validRecord(r.affinity,100)&&validRecord(r.topic,WORLD_SOCIAL_TOPICS.length-1));}
const copyMind=(r:WorldDecisionRecord):WorldDecisionRecord=>({id:r.id,generation:r.generation,seed:r.seed,needs:r.needs.slice(),means:r.means.slice(),visits:r.visits.slice(),counts:r.counts.slice()});
const relationKey=(r:WorldRelationRecord)=>`${r.a}:${r.ag}:${r.b}:${r.bg}`;
function livingIdentity(s:CivilizationState,id:number,generation:number){return id===WORLD_PRIMARY_SLOT?generation===0:citizenById(s,id)?.generation===generation;}
function pruneWorldMemory(s:CivilizationState){s.worldMemory.minds=s.worldMemory.minds.filter(r=>livingIdentity(s,r.id,r.generation));s.worldMemory.relations=s.worldMemory.relations.filter(r=>livingIdentity(s,r.a,r.ag)&&livingIdentity(s,r.b,r.bg));}
/** A fixed bounded binary format avoids expanding the existing localStorage budget.
 * Version, row counts; mind rows 42 bytes, relationship rows 18 bytes. */
export function packWorldMemory(m:WorldMemoryState):string{
 if(!m.minds.every(validMind)||!m.relations.every(validRelation)||new Set(m.minds.map(r=>r.id)).size!==m.minds.length||new Set(m.relations.map(relationKey)).size!==m.relations.length)throw Error('Invalid World memory');
 if(m.minds.length>LEGACY_MIND_LIMIT||m.relations.length>LEGACY_RELATION_LIMIT||m.minds.some(r=>r.id>48)||m.relations.some(r=>r.a>48||r.b>48))return 'v2:'+JSON.stringify(m);
 const bytes=new Uint8Array(3+42*m.minds.length+18*m.relations.length),v=new DataView(bytes.buffer);let i=0;
 const u8=(n:number)=>v.setUint8(i++,n),u16=(n:number)=>{v.setUint16(i,n,true);i+=2;},u32=(n:number)=>{v.setUint32(i,n,true);i+=4;};
 u8(1);u8(m.minds.length);u8(m.relations.length);
 for(const r of m.minds){u8(r.id);u32(r.generation);u32(r.seed);r.needs.forEach(u8);r.means.forEach(u8);r.visits.forEach(u8);r.counts.forEach(u32);}
 for(const r of m.relations){u8(r.a);u32(r.ag);u8(r.b);u32(r.bg);u32(r.tick);u16(r.count);u8(r.affinity);u8(r.topic);}
 return btoa(Array.from(bytes,b=>String.fromCharCode(b)).join(''));
}
export function unpackWorldMemory(value:unknown):WorldMemoryState|undefined{
 if(value===undefined)return emptyWorldMemory(); // pre-S14 checkpoint
 if(typeof value!=='string'||value.length>WORLD_CHECKPOINT_CHAR_BUDGET)return;
 if(value.startsWith('v2:')){try{const m=JSON.parse(value.slice(3));if(!Array.isArray(m.minds)||!Array.isArray(m.relations)||!m.minds.every(validMind)||!m.relations.every(validRelation)||new Set(m.minds.map((r:WorldDecisionRecord)=>r.id)).size!==m.minds.length||new Set(m.relations.map(relationKey)).size!==m.relations.length)return;return {minds:m.minds.map(copyMind),relations:m.relations.map((r:WorldRelationRecord)=>({...r}))};}catch{return;}}
 if(value.length>Math.ceil(WORLD_MEMORY_BYTES/3)*4)return;
 try{const raw=atob(value);if(raw.length<3||raw.length>WORLD_MEMORY_BYTES||btoa(raw)!==value)return;
  const v=new DataView(Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer);let i=0;const u8=()=>v.getUint8(i++),u16=()=>{const n=v.getUint16(i,true);i+=2;return n;},u32=()=>{const n=v.getUint32(i,true);i+=4;return n;};
  const version=u8(),n=u8(),k=u8();if(version!==1||n>LEGACY_MIND_LIMIT||k>LEGACY_RELATION_LIMIT||raw.length!==3+n*42+k*18)return;
  const minds:WorldDecisionRecord[]=[],relations:WorldRelationRecord[]=[];
  for(let j=0;j<n;j++){const r={id:u8(),generation:u32(),seed:u32(),needs:Array.from({length:5},u8),means:Array.from({length:6},u8),visits:Array.from({length:6},u8),counts:Array.from({length:4},u32)};if(!validMind(r))return;minds.push(r);}
  for(let j=0;j<k;j++){const r={a:u8(),ag:u32(),b:u8(),bg:u32(),tick:u32(),count:u16(),affinity:u8(),topic:u8()};if(!validRelation(r))return;relations.push(r);}
  if(new Set(minds.map(r=>r.id)).size!==n||new Set(relations.map(relationKey)).size!==k)return;
  return {minds,relations};
 }catch{return;}
}
// S13: the existing civilization is the only owner of regional stock, credits and utility state.
// All quantities are normalized simulation units per economic tick, not SI measurements.
export const REGIONAL_GOODS=['food','wood','ore','tools','goods'] as const;
export type RegionalGood=typeof REGIONAL_GOODS[number];
export type RegionalUtility={raw:number;clean:number;waste:number;battery:number;pollution:number;generated:number;demand:number;served:number;waterDemand:number;waterServed:number;treated:number;spill:number;runoff:number;shortageTicks:number;emissions:number;removed:number;waterDischarge:number;energyLoss:number;rain:number;solar:number;wind:number;hydro:number;waterLevel:number;gridLevel:number;investments:number;investmentCredits:number;airExport:number};
export type RegionalTrade={tick:number;from:number;to:number;good:RegionalGood;quantity:number;unitPrice:number;credits:number};
export type RegionalMarketState={volume:number;credits:number;last:RegionalTrade[]};
const utilityKeys=['raw','clean','waste','battery','pollution','generated','demand','served','waterDemand','waterServed','treated','spill','runoff','shortageTicks','emissions','removed','waterDischarge','energyLoss','rain','solar','wind','hydro','waterLevel','gridLevel','investments','investmentCredits','airExport'] as const;
const initialUtility=():RegionalUtility=>({raw:240,clean:120,waste:0,battery:30,pollution:0,generated:0,demand:0,served:0,waterDemand:0,waterServed:0,treated:0,spill:0,runoff:0,shortageTicks:0,emissions:0,removed:0,waterDischarge:0,energyLoss:0,rain:0,solar:0,wind:0,hydro:0,waterLevel:0,gridLevel:0,investments:0,investmentCredits:0,airExport:0});
const initialMarket=():RegionalMarketState=>({volume:0,credits:0,last:[]});
const basePrices:Record<RegionalGood,number>={food:2,wood:3,ore:5,tools:8,goods:6};
export function regionalStockTarget(g:RegionalGood,pop:number){return Math.max(8,Math.max(1,pop)*({food:16,wood:3,ore:3,tools:3,goods:4}[g]));}
/** Scarcity quote, not a calibrated equilibrium or guaranteed fill. Integers avoid fractional credit drift. */
export function regionalPrice(g:RegionalGood,stock:number,pop:number){const t=regionalStockTarget(g,pop);return Math.max(1,Math.min(48,Math.round(basePrices[g]*(.5+1.5*t/(t+Math.max(0,stock))))));}
/** One bounded trade pass; stock and credits move atomically in the same JS turn.
 * No external account, new credit issuance or I/O. Only existing treasury balances. */
export function settleRegionalTrade(s:CivilizationState,pops:readonly number[]):RegionalTrade[]{
 const receipts:RegionalTrade[]=[];
 for(const good of REGIONAL_GOODS){
  const targets=pops.map(p=>regionalStockTarget(good,p));
  const order=[0,1,2].sort((a,b)=>s.factions[b][good]-targets[b]-(s.factions[a][good]-targets[a])||a-b);
  const from=order[0],to=order[2],seller=s.factions[from],buyer=s.factions[to];
  if(from===to||seller.relations+buyer.relations<80)continue;
  const price=regionalPrice(good,seller[good],pops[from])+1; // normalized transport premium, included in seller payment
  if(regionalPrice(good,buyer[good],pops[to])<price)continue;
  const q=Math.min(8,Math.max(0,seller[good]-targets[from]),Math.max(0,targets[to]-buyer[good]),Math.floor(buyer.wealth/price),Math.floor((10000-seller.wealth)/price),10000-buyer[good]);
  if(q<1)continue;
  const credits=q*price,priorStock=seller[good]+buyer[good],priorCredits=seller.wealth+buyer.wealth;seller[good]-=q;buyer[good]+=q;buyer.wealth-=credits;seller.wealth+=credits;
  observeSettlement(s.society,from,"trade",credits,priorStock===seller[good]+buyer[good]&&priorCredits===seller.wealth+buyer.wealth);
  const receipt={tick:s.tick,from,to,good,quantity:q,unitPrice:price,credits};receipts.push(receipt);
  s.market.volume=Math.min(1e9,s.market.volume+q);s.market.credits=Math.min(1e9,s.market.credits+credits);s.trade=Math.min(1e9,s.trade+1);
 }
 if(receipts.length)s.market.last=[...s.market.last,...receipts].slice(-24);
 return receipts;
}
/** Regional engineering model: conservative stock balances, dispatch, wastewater and pollution.
 * Fixed regional profiles are synthetic assumptions, not actual geography or engineering ratings.
 * Battery input/output is accounted explicitly, with bounded conversion losses. */
export function stepRegionalUtility(u:RegionalUtility,pop:number,homes:number,stage:number,tick:number,region:number,industry:number):RegionalUtility{
 const day=(tick%300)*48/300,season=Math.floor(tick/600)%4,profile=[{sun:18,wind:9,hydro:7,rain:8},{sun:12,wind:18,hydro:9,rain:10},{sun:15,wind:12,hydro:14,rain:12}][region];
 const sun=Math.max(0,Math.sin(Math.PI*(day-12)/24));const solar=day>=12&&day<=36?Math.round(profile.sun*sun*(1+stage*.35)):0;
 const wind=Math.round(profile.wind*(.7+.3*Math.sin(tick*.21+region))*(1+stage*.25));
 const hydro=Math.round(profile.hydro*(season===2?.65:1)*(1+stage*.2));
 // Legacy normalized catchment input, including upstream runoff; not instantaneous local rainfall.
 // Preserve the S20 water budget until a calibrated catchment/precipitation model is available.
 const rain=Math.max(0,Math.round((profile.rain+u.waterLevel*6)*(season===2?.55:season===1?1.3:1)+2*Math.sin(tick*.19+region)));
 const generated=solar+wind+hydro+8+stage*3+u.gridLevel*8,demand=Math.max(1,pop+Math.ceil(homes/2)+industry*2+4); // includes treatment load
 const direct=Math.min(generated,demand),deficit=demand-direct,discharge=Math.min(u.battery,deficit),served=direct+discharge;
 const surplus=generated-direct,chargeInput=Math.min(surplus,Math.ceil((120-(u.battery-discharge))/.8));
 const charge=Math.min(120-u.battery+discharge,Math.floor(chargeInput*.8)),battery=u.battery-discharge+charge;
 const energyLoss=chargeInput-charge,spill=surplus-chargeInput;
 const incoming=u.raw+rain,rawCap=Math.min(480,incoming),runoff=incoming-rawCap;
 const treatment=Math.min(rawCap,Math.floor((18+12*u.waterLevel)*served/demand),240-u.clean),cleanAvailable=u.clean+treatment;
 const waterDemand=pop*2+industry+Math.ceil(homes/4),waterServed=Math.min(cleanAvailable,waterDemand),wasteInput=Math.floor(waterServed*.75);
 const wasteAvailable=u.waste+wasteInput,recycled=Math.min(wasteAvailable,Math.floor((14+12*u.waterLevel)*served/demand),480-(rawCap-treatment));
 const wasteAfter=wasteAvailable-recycled,waterDischarge=Math.max(0,wasteAfter-320),waste=wasteAfter-waterDischarge;
 const emissions=industry+Math.ceil(pop/8)+waterDischarge,removed=Math.min(u.pollution+emissions,Math.max(1,4+region+Math.floor(wind/5))),pollution=Math.min(100000,u.pollution+emissions-removed),airExport=u.pollution+emissions-removed-pollution;
 return {raw:rawCap-treatment+recycled,clean:cleanAvailable-waterServed,waste,battery,pollution,generated,demand,served,waterDemand,waterServed,treated:treatment,spill,runoff,shortageTicks:Math.min(1e9,u.shortageTicks+Number(served<demand||waterServed<waterDemand)),emissions,removed,waterDischarge,energyLoss,rain,solar,wind,hydro,waterLevel:u.waterLevel,gridLevel:u.gridLevel,investments:u.investments,investmentCredits:u.investmentCredits,airExport};
}
/** Infrastructure construction consumes existing virtual capital and supplies. No new population or money. */
export function investRegionalUtility(f:CivFaction,u:RegionalUtility,stage:number,tick:number,admissible?:(kind:"water"|"grid")=>boolean):'water'|'grid'|null{
 if(stage<1||tick%48!==0)return null;
 const waterGap=u.waterDemand>0?1-u.waterServed/u.waterDemand:0,gridGap=u.demand>0?1-u.served/u.demand:0;
 const candidates=([{kind:'water',gap:waterGap,level:u.waterLevel},{kind:'grid',gap:gridGap,level:u.gridLevel}] as const).filter(x=>x.gap>.1&&x.level<64&&(!admissible||admissible(x.kind))).sort((a,b)=>b.gap-a.gap);
 const next=candidates[0];if(!next)return null;
 const credits=12*(next.level+1),tools=3*(next.level+1),goods=2*(next.level+1);
 if(f.wealth<credits||f.tools<tools||f.goods<goods)return null;
 f.wealth-=credits;f.tools-=tools;f.goods-=goods;
 if(next.kind==='water')u.waterLevel++;else u.gridLevel++;
 u.investments++;u.investmentCredits+=credits;return next.kind;
}
export function getRegionalInfrastructure(s:CivilizationState){
 const pops=[0,0,0];for(const a of s.citizens)pops[a.faction]++;
 return {regions:s.factions.map((f,i)=>({id:i,population:pops[i],stocks:Object.fromEntries(REGIONAL_GOODS.map(g=>[g,f[g]])) as Record<RegionalGood,number>,prices:Object.fromEntries(REGIONAL_GOODS.map(g=>[g,regionalPrice(g,f[g],pops[i])])) as Record<RegionalGood,number>,treasury:f.wealth,utility:{...s.utilities[i]}})),volume:s.market.volume,credits:s.market.credits,recent:s.market.last.map(r=>({...r}))};
}
function restoreRegionalExtension(raw:any,market:any):{utilities:RegionalUtility[];market:RegionalMarketState}|undefined{
 if(raw===undefined&&market===undefined)return {utilities:Array.from({length:3},initialUtility),market:initialMarket()};
 if(!Array.isArray(raw)||raw.length!==3||!raw.every(u=>u&&utilityKeys.every(k=>validRecord(u[k],k==='shortageTicks'?1e9:100000))&&u.raw<=480&&u.clean<=240&&u.waste<=320&&u.battery<=120&&u.waterLevel<=64&&u.gridLevel<=64&&u.investments===u.waterLevel+u.gridLevel&&u.investmentCredits===6*(u.waterLevel*(u.waterLevel+1)+u.gridLevel*(u.gridLevel+1))&&u.served<=u.demand&&u.waterServed<=u.waterDemand))return;
 if(!market||!validRecord(market.volume,1e9)||!validRecord(market.credits,1e9)||!Array.isArray(market.last)||market.last.length>24||!market.last.every((r:any)=>r&&validRecord(r.tick,1e9)&&validRecord(r.from,2)&&validRecord(r.to,2)&&r.from!==r.to&&REGIONAL_GOODS.includes(r.good)&&validRecord(r.quantity,8)&&r.quantity>0&&validRecord(r.unitPrice,49)&&r.unitPrice>0&&r.credits===r.quantity*r.unitPrice))return;
 return {utilities:raw.map(u=>Object.fromEntries(utilityKeys.map(k=>[k,u[k]])) as RegionalUtility),market:{volume:market.volume,credits:market.credits,last:market.last.map((r:RegionalTrade)=>({tick:r.tick,from:r.from,to:r.to,good:r.good,quantity:r.quantity,unitPrice:r.unitPrice,credits:r.credits}))}};
}
/** Nine-zone resource ledger. Synthetic units, not real geological estimates.
 * Raw source stocks are debited before any output can enter existing faction inventory.
 * Regeneration is explicit, seasonal and bounded; mineral deposits never regenerate. */
export type ZoneReserve={id:number;food:number;wood:number;ore:number;harvest:number;extracted:number;regenerated:number};
export type WorldLifecycleEvent={tick:number;kind:'birth'|'shortage'|'recovery'|'construction'|'research';faction:number;value:number;parent?:number;peer?:number;child?:number};
export type WorldUtilityExperiment={tick:number;faction:number;kind:'water'|'grid';baseline:number;candidate:number;balanced:boolean;adopted:boolean};
export type WorldFamily={child:number;generation:number;parent:number;parentGeneration:number;peer:number;peerGeneration:number;tick:number};
export type WorldEcosystem={experiments:WorldUtilityExperiment[];families:WorldFamily[];zones:ZoneReserve[];events:WorldLifecycleEvent[];pressure:number;growthHold:string;births:number;research:number;building:number;foodConsumed:number};
const zoneCapacity=[
 [0,0,18000],[500,100,12000],[250,100,5000],[3600,24000,1200],[800,500,500],
 [600,1200,42000],[28000,1600,300],[20000,200,900],[100,100,6000],
 [0,0,16000],[1000,100,8000],[10000,1800,200],[100,100,600],[200,600,8000],
 [300,100,10000],[1200,4800,3000],[7500,32000,1000],[100,100,72000],[15000,2000,300],
 [100,100,1500],[32000,4000,500],[10000,500,100],[24000,0,0],[16000,1800,500],[100,100,8000],
 [12000,0,0],[18000,1800,500],[24000,0,0],[0,0,0],[1000,0,500],[28000,0,0],[1000,0,0],[0,0,0],[0,0,0],[18000,0,0],
 [500,100,1000],[300,200,6000],[300,200,3000],[6000,1500,500],[12000,16000,900],[24000,0,0],[18000,0,0],[500,100,1200],[800,500,2000],[500,150,1500],[18000,10000,1200],[500,100,1200],[24000,0,0],[18000,0,0],
] as const;
const createEcosystem=():WorldEcosystem=>({experiments:[],families:[],zones:zoneCapacity.map(([food,wood,ore],i)=>({id:i+1,food,wood,ore,harvest:0,extracted:0,regenerated:0})),events:[],pressure:0,growthHold:'Establishing resource stocks',births:0,research:0,building:0,foodConsumed:0});
function ecoEvent(s:CivilizationState,event:WorldLifecycleEvent){s.ecosystem.events.push(event);if(s.ecosystem.events.length>128)s.ecosystem.events.shift();}
function regenerateZones(s:CivilizationState){
 for(const z of s.ecosystem.zones){const [food,wood]=zoneCapacity[z.id-1],w=sampleZoneWeather(s.tick,z.id),season=Math.floor(s.tick/600)%4;
  // Fractional regeneration is distributed deterministically over ticks. Small
  // renewable reserves must not become permanently nonrenewable through rounding.
  const accrue=(rate:number,salt:number)=>{const base=Math.floor(rate),slot=(Math.imul(s.tick,7919)+Math.imul(z.id+salt,1543))>>>0;return base+Number(slot%10000<Math.round((rate-base)*10000));};
  const f=Math.min(food-z.food,accrue(food/180*(season===3?.35:season===1?1.15:1)*(w.kind===3?.55:w.heat?.45:w.cold?.25:w.kind===2?1.12:1),0));
  const t=Math.min(wood-z.wood,accrue(wood/800*(season===3?.2:1),31));
  z.food+=f;z.wood+=t;z.regenerated=Math.min(1e9,z.regenerated+f+t);
 }
}
function harvestZone(s:CivilizationState,kind:'food'|'wood'|'ore',zone:number,request:number,availableSpace:number,local=false){
 const alternatives=kind==='food'?((zone>=26&&zone<=35||[41,42,48,49].includes(zone))?[27,28,31,35,41,42,48,49]:zone===7?[7,12,21]:zone===4?[4,17,12]:zone===2?[2,11,21]:[8,19,22,23,24]):kind==='wood'?[4,16,17,21]:[6,14,18,25,15,10];
 const z=(local?[zone]:alternatives).map(i=>s.ecosystem.zones[i-1]).sort((a,b)=>Number(b[kind]>=request)-Number(a[kind]>=request)||Number(b.id===zone)-Number(a.id===zone)||b[kind]-a[kind]||a.id-b.id)[0],amount=Math.max(0,Math.min(z[kind],request,availableSpace));
 z[kind]-=amount;if(kind==='ore')z.extracted=Math.min(1e9,z.extracted+amount);else z.harvest=Math.min(1e9,z.harvest+amount);return amount;
}
function utilityConserved(before:RegionalUtility,after:RegionalUtility){
 const water=(u:RegionalUtility)=>u.raw+u.clean+u.waste;
 return water(before)+after.rain-after.runoff-after.waterDischarge-(after.waterServed-Math.floor(after.waterServed*.75))===water(after)&&before.battery+after.generated-after.served-after.battery-after.energyLoss-after.spill===0&&after.waterServed<=after.waterDemand&&after.served<=after.demand;
}
function compareUtilityExperiment(s:CivilizationState,faction:number,pop:number,industry:number,kind:'water'|'grid'):WorldUtilityExperiment{
 const f=s.factions[faction],prior=s.utilities[faction],trial={...prior};if(kind==='water')trial.waterLevel++;else trial.gridLevel++;
 const baseline=stepRegionalUtility(prior,pop,f.homes,s.stage,s.tick,faction,industry),candidate=stepRegionalUtility(trial,pop,f.homes,s.stage,s.tick,faction,industry);
 return {tick:s.tick,faction,kind,baseline:kind==='water'?baseline.waterServed:baseline.served,candidate:kind==='water'?candidate.waterServed:candidate.served,balanced:utilityConserved(prior,baseline)&&utilityConserved(trial,candidate),adopted:false};
}
function restoreEcosystem(raw:any,tick:number):WorldEcosystem|undefined{
 if(raw===undefined)return createEcosystem(); // migration: existing faction assets retained
 if(!raw||!Array.isArray(raw.zones)||![25,35,zoneCapacity.length].includes(raw.zones.length)||!raw.zones.every((z:any,i:number)=>z&&z.id===i+1&&validRecord(z.food,zoneCapacity[i][0])&&validRecord(z.wood,zoneCapacity[i][1])&&validRecord(z.ore,zoneCapacity[i][2])&&[z.harvest,z.extracted,z.regenerated].every(v=>validRecord(v,1e9))&&z.ore+z.extracted===zoneCapacity[i][2]&&(z.harvest===1e9||z.regenerated===1e9||z.food+z.wood+z.harvest===zoneCapacity[i][0]+zoneCapacity[i][1]+z.regenerated))||!Array.isArray(raw.events)||raw.events.length>128||!raw.events.every((e:any,i:number)=>e&&validRecord(e.tick,tick)&&(!i||raw.events[i-1].tick<=e.tick)&&['birth','shortage','recovery','construction','research'].includes(e.kind)&&validRecord(e.faction,2)&&validRecord(e.value,1e9)&&(e.kind!=='birth'||[e.parent,e.peer,e.child].every(isCitizenId)&&e.parent!==e.peer&&e.child!==e.parent&&e.child!==e.peer))||!validRecord(raw.pressure,7)||typeof raw.growthHold!=='string'||raw.growthHold.length>120||![raw.births,raw.research,raw.building,raw.foodConsumed].every(v=>validRecord(v,1e9)))return;
 const experiments=raw.experiments??[],families=raw.families??[];
 if(!Array.isArray(experiments)||experiments.length>128||!experiments.every((e:any)=>e&&validRecord(e.tick,tick)&&validRecord(e.faction,2)&&['water','grid'].includes(e.kind)&&validRecord(e.baseline,100000)&&validRecord(e.candidate,100000)&&typeof e.balanced==='boolean'&&typeof e.adopted==='boolean'&&(!e.adopted||e.balanced&&e.candidate>e.baseline))||!Array.isArray(families)||!families.every((e:any)=>e&&[e.child,e.parent,e.peer].every(isCitizenId)&&e.parent!==e.peer&&e.child!==e.parent&&e.child!==e.peer&&[e.generation,e.parentGeneration,e.peerGeneration].every(v=>validRecord(v,1e9))&&validRecord(e.tick,tick))||new Set(families.map((e:WorldFamily)=>e.child+':'+e.generation)).size!==families.length)return;
 return {experiments:experiments.map((e:WorldUtilityExperiment)=>({tick:e.tick,faction:e.faction,kind:e.kind,baseline:e.baseline,candidate:e.candidate,balanced:e.balanced,adopted:e.adopted})),families:families.map((e:WorldFamily)=>({child:e.child,generation:e.generation,parent:e.parent,parentGeneration:e.parentGeneration,peer:e.peer,peerGeneration:e.peerGeneration,tick:e.tick})),zones:raw.zones.map((z:ZoneReserve)=>({id:z.id,food:z.food,wood:z.wood,ore:z.ore,harvest:z.harvest,extracted:z.extracted,regenerated:z.regenerated})).concat(createEcosystem().zones.slice(raw.zones.length)),events:raw.events.map((e:WorldLifecycleEvent)=>({tick:e.tick,kind:e.kind,faction:e.faction,value:e.value,...(e.kind==='birth'?{parent:e.parent,peer:e.peer,child:e.child}:{})})),pressure:raw.pressure,growthHold:raw.growthHold,births:raw.births,research:raw.research,building:raw.building,foodConsumed:raw.foodConsumed};
}
export function getWorldEcosystem(s:CivilizationState){return {experiments:s.ecosystem.experiments.map(e=>({...e})),families:s.ecosystem.families.map(e=>({...e})),zones:s.ecosystem.zones.map(z=>({...z})),events:s.ecosystem.events.map(e=>({...e})),growthHold:s.ecosystem.growthHold,births:s.ecosystem.births,research:s.ecosystem.research,building:s.ecosystem.building,foodConsumed:s.ecosystem.foodConsumed,pressure:s.ecosystem.pressure,population:s.citizens.length,simulation_only:true as const,execution_authority:false as const,physical_action_authority:false as const};}
// Civilization V5: persistent synthetic individuals and region accounts.
// All units, diagnoses, prices and policy outcomes are normalized simulation models.
export const CIVILIAN_YEAR_TICKS=2400;
export const CIVILIAN_PROFESSIONS=[
 ['Farmer','Agronomist','Rancher','Horticulturist','Irrigation technician','Food grower','Seed specialist','Greenhouse grower','Soil technician','Orchard keeper'],
 ['Forester','Arborist','Timber worker','Conservation worker','Nursery operator','Woodlot manager','Forest surveyor','Habitat restoration worker'],
 ['Carpenter','Builder','Architect','Electrician','Plumber','Welder','Civil engineer','Surveyor','Mason','Industrial mechanic','HVAC technician','Road engineer','Rail technician','Maintenance technician'],
 ['Scientist','Physicist','Chemist','Biologist','Geologist','Archaeologist','Astronomer','Software engineer','Robotics engineer','Teacher','Librarian','Research technician','Mathematician','Meteorologist','Inventor','Aerospace engineer'],
 ['Physician','Nurse','Paramedic','Pharmacist','Public health worker','Physiotherapist','Medical technician','Veterinary worker','Counselor','Caregiver'],
 ['Machinist','Fabricator','Factory operator','CNC operator','Textile maker','Electronics assembler','Baker','Furniture maker','Artist','Industrial designer','Ceramicist','Tailor','Food processor','Printer'],
 ['Metallurgist','Toolmaker','Mine technician','Refinery operator','Mechanical engineer','Automation technician','PLC technician','Power engineer','Geothermal technician','Materials engineer','Instrument technician','Millwright'],
 ['Wildlife steward','Field ranger','Naturalist','Ecology technician','Forager','Habitat surveyor','Park keeper','Field guide'],
 ['Miner','Prospector','Geological surveyor','Quarry worker','Resource inspector','Material sorter','Recycling worker','Field collector'],
 ['Fisher','Marine technician','Aquaculture worker','Port worker','Ship crew','Water operator','Marine researcher','Harbor technician'],
 ['Safety officer','Firefighter','Police officer','Mediator','Inspector','Emergency coordinator','Civic administrator','Judge','Council clerk','Health inspector'],
 ['Merchant','Shopkeeper','Accountant','Bank clerk','Restaurant operator','Hotel operator','Freight dispatcher','Bus operator','Train operator','Warehouse worker','Entrepreneur','Retail clerk','Purchasing agent','Logistics coordinator','Pilot','Journalist']
] as const;
const PURPOSES=['Family and community','Discovery and education','Craft and invention','Public service','Independence and enterprise','Exploration and stewardship','Art and expression'] as const;
const LIFE_MAX=1e9;
const plus=(n:number,k=1)=>Math.min(LIFE_MAX,n+k);
const integer=(v:unknown,max=LIFE_MAX):v is number=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=0&&v<=max;
type Life={id:number;generation:number;age:number;zone:number;career:number;specialty:number;purpose:number;motivation:number;health:number;illness:number;injury:number;hunger:number;education:number;experience:number;lastMove:number;income:number;tax:number;offenses:number;partner:number;employer:number;loan:number};
type District={id:number;food:number;goods:number;treasury:number;taxRate:number;taxes:number;spending:number;shortages:number;crimes:number;cases:number;foodUsed:number;lostFood:number;trade:number;visits:number;service:number};
export type DistrictBuilding={cell:{x:number;z:number};faction:number;kind:'house'|'market'|'clinic'|'workshop'|'station'|WorldLeisureKind;zone:number};
type Enterprise={id:number;owner:number;generation:number;zone:number;kind:number;capital:number;stock:number;sales:number;expenses:number;closed:boolean};
type Transit={from:number;to:number;mode:number;level:number;trips:number;cargo:number;fees:number;lastTick:number};
type Death={id:number;generation:number;tick:number;age:number;zone:number;career:number;specialty:number;cause:number;estate:number;heir:number};
type CivilLife={nextId:number;people:Life[];districts:District[];buildings:DistrictBuilding[];businesses:Enterprise[];routes:Transit[];deaths:Death[];deathCount:number;crimeCount:number;checks:number;failures:number;lostGoods:number;nextBusiness:number};
const BUSINESS_NAMES=['Home workshop','Commercial shop','Food store','Industrial workshop'] as const;
const TRANSIT_NAMES=['Shuttle bus','Passenger rail','Subway','Freight truck','Cargo ship / ferry','Air shuttle'] as const;
const DEATH_NAMES=['Natural aging','Illness','Injury','Food deprivation'] as const;
const district=(id:number):District=>({id,food:0,goods:0,treasury:0,taxRate:8,taxes:0,spending:0,shortages:0,crimes:0,cases:0,foodUsed:0,lostFood:0,trade:0,visits:0,service:0});
function emptyLife():CivilLife{return {nextId:0,people:[],districts:Array.from({length:WORLD_ZONES.length},(_,i)=>district(i+1)),buildings:[],businesses:[],routes:[],deaths:[],deathCount:0,crimeCount:0,checks:0,failures:0,lostGoods:0,nextBusiness:0};}
function makeLife(a:CivCitizen,tick:number,adult:boolean):Life{
 const h=(Math.imul(a.id+1,2654435761)^Math.imul(a.generation+1,1597334677))>>>0;
 return {id:a.id,generation:a.generation,age:adult?(18+h%35)*CIVILIAN_YEAR_TICKS:0,zone:5,career:a.work,specialty:h%CIVILIAN_PROFESSIONS[a.work].length,purpose:(h>>>8)%PURPOSES.length,motivation:60+h%31,health:100,illness:0,injury:0,hunger:0,education:adult?60+h%25:0,experience:0,lastMove:tick,income:0,tax:0,offenses:0,partner:-1,employer:-1,loan:0};
}
function migrateLife(roster:CivCitizen[],tick:number):CivilLife{const l=emptyLife();l.people=roster.map(a=>makeLife(a,tick,true));l.nextId=roster.length?roster[roster.length-1].id+1:0;if(l.nextId===48)l.nextId++;return l;}
function lifeAge(p:Life){return Math.floor(p.age/CIVILIAN_YEAR_TICKS);}
function lifeCheck(l:CivilLife,ok:boolean){l.checks=plus(l.checks);if(!ok)l.failures=plus(l.failures);}
function lifeById(s:CivilizationState,id:number){return s.life.people.find(p=>p.id===id);}
function citizenById(s:Pick<CivilizationState,'citizens'>,id:number):CivCitizen|undefined{
 // Sorted sparse roster. IDs are never recycled, even after extinction.
 let lo=0,hi=s.citizens.length-1;while(lo<=hi){const i=(lo+hi)>>>1,a=s.citizens[i];if(a.id===id)return a;if(a.id<id)lo=i+1;else hi=i-1;}return undefined;
}
function districtMode(from:number,to:number,pops:number[]):number{
 if(from===to)return pops[from-1]>=24?2:0;
 if([from,to].some(z=>z>=26&&z<=35||[41,42,48,49].includes(z))||[23,24,8,22].includes(from)||[23,24,8,22].includes(to))return 4;
 const a=WORLD_ZONES[from-1].cell,b=WORLD_ZONES[to-1].cell;
 const distance=Math.abs(a.x-b.x)+Math.abs(a.z-b.z);return distance>245&&([9,20,25,43,45,47].includes(from)||[9,20,25,43,45,47].includes(to))?5:distance>165?1:0;
}
// Transit is a normalized paid service between region hubs, not a claim of mesh travel.
function useTransit(s:CivilizationState,from:number,to:number,mode:number,cargo:number,fee:number):boolean{
 if(![from,to].every(x=>Number.isInteger(x)&&x>=1&&x<=WORLD_ZONES.length)||!Number.isInteger(mode)||mode<0||mode>5||!Number.isSafeInteger(cargo)||cargo<0||!Number.isSafeInteger(fee)||fee<0||cargo+fee===0)return false;
 const l=s.life,lo=Math.min(from,to),hi=Math.max(from,to);
 let r=l.routes.find(r=>r.from===lo&&r.to===hi&&r.mode===mode);
 const d=l.districts[from-1];if(!r){
  const f=s.factions[0];if(cargo>12||f.tools<2||f.goods<2)return false;f.tools-=2;f.goods-=2;
  r={from:lo,to:hi,mode,level:1,trips:0,cargo:0,fees:0,lastTick:-1};l.routes.push(r);
 }
 if(r.lastTick===s.tick)return false;
 const upgrade=d.treasury>=12&&s.factions[0].wealth<=9988&&r.level<8&&r.trips>=r.level*12;
 if(cargo>(r.level+Number(upgrade))*12)return false;
 if(upgrade){d.treasury-=12;s.factions[0].wealth+=12;d.spending=plus(d.spending,12);r.level++;}
 r.lastTick=s.tick;r.trips=plus(r.trips);r.cargo=plus(r.cargo,cargo);r.fees=plus(r.fees,fee);return true;
}
function buildDistrict(s:CivilizationState,zone:number,faction:number,kind:DistrictBuilding['kind']):boolean{
 if(zone===5&&kind==='house')return false;
 const f=s.factions[faction];if(f.wood<8||f.tools<1)return false;
 const occupied=new Set(s.life.buildings.map(x=>regionKey(x.cell)));
 const plots=districtPlots(zone),cell=plots.find(c=>!occupied.has(regionKey(c)));
 if(!cell)return false;
 f.wood-=8;f.tools--;s.life.buildings.push({cell:{...cell},faction,kind,zone});s.ecosystem.building=plus(s.ecosystem.building);return true;
}
function lifeDeath(s:CivilizationState,p:Life,a:CivCitizen,cause:number,dead:ReadonlySet<number>){
 const l=s.life,d=l.districts[p.zone-1],repaid=Math.min(p.loan,a.wallet);d.treasury+=repaid;a.wallet-=repaid;p.loan-=repaid;const estate=a.wallet;
 const heir=s.citizens.find(x=>x.id===p.partner&&x.id!==a.id&&!dead.has(x.id)&&x.wallet+estate<=10000)??s.citizens.find(x=>x.parent===a.id&&!dead.has(x.id)&&x.wallet+estate<=10000);
 if(heir)heir.wallet+=estate;else d.treasury+=estate;
 a.wallet=0;
 for(const b of l.businesses)if(!b.closed&&b.owner===a.id&&b.generation===a.generation){const home=l.districts[b.zone-1];home.treasury+=b.capital;if(b.kind===2)home.food+=b.stock;else home.goods+=b.stock;b.capital=0;b.stock=0;b.closed=true;}
 l.deathCount=plus(l.deathCount);l.deaths.push({id:a.id,generation:a.generation,tick:s.tick,age:lifeAge(p),zone:p.zone,career:p.career,specialty:p.specialty,cause,estate,heir:heir?.id??-1});
 if(l.deaths.length>128)l.deaths.shift();
}
// World curriculum: only the existing guarded Bridge can supply a fresh lesson
// selection. Checkpoints retain observations, never a live authorization lease.
export type WorldCurriculumLesson={digest:string;source_sha256:string;category:string;equation:string;left:number;right:number;operator:'+'|'-'|'*'|'/';design:boolean;source_authenticity_verified:false;scope:'exact_arithmetic_simulation_only'};
type WorldCurriculumCourse={digest:string;zones:number[];attempts:number;correct:number};
type WorldCurriculumStudent={digest:string;id:number;generation:number;correct:number;lastTick:number};
export type WorldCurriculumResult={digest:string;citizen:number;generation:number;tick:number;variant:number;answer:number;zone:number;teacher:number;correct:boolean};
type WorldCurriculumProject={digest:string;artifact:string;audit:string;cell:{x:number;z:number};zone:number;width:number;depth:number;height:number};
type WorldCurriculum={courses:WorldCurriculumCourse[];students:WorldCurriculumStudent[];results:WorldCurriculumResult[];projects:WorldCurriculumProject[]};
const worldDigest=(v:unknown):v is string=>typeof v==='string'&&/^[0-9a-f]{64}$/.test(v);
const curriculumEmpty=():WorldCurriculum=>({courses:[],students:[],results:[],projects:[]});
const curriculumLeases=new WeakMap<CivilizationState,{lessons:WorldCurriculumLesson[];until:number}>();
const worldLessonFields=(l:any):l is WorldCurriculumLesson=>!!l&&worldDigest(l.digest)&&worldDigest(l.source_sha256)&&typeof l.category==='string'&&l.category.length<=32&&typeof l.equation==='string'&&l.equation.length<=100&&Number.isInteger(l.left)&&Math.abs(l.left)<=9999&&Number.isInteger(l.right)&&Math.abs(l.right)<=9999&&['+','-','*','/'].includes(l.operator)&&(l.operator!=='/'||(l.right!==0&&l.left%l.right===0))&&typeof l.design==='boolean'&&l.source_authenticity_verified===false&&l.scope==='exact_arithmetic_simulation_only';
function validWorldLesson(l:any):l is WorldCurriculumLesson{
 if(!worldLessonFields(l))return false;
 const match=l.equation.match(/^\s*(-?[0-9]{1,4})\s*([+*/×÷-])\s*(-?[0-9]{1,4})\s*=\s*(-?[0-9]{1,8})\s*\.?\s*$/);
 return !!match&&Number(match[1])===l.left&&Number(match[3])===l.right&&(match[2]==='×'?'*':match[2]==='÷'?'/':match[2])===l.operator&&solveWorldCurriculum(l,1)===Number(match[4]);
}
function activeCurriculum(s:CivilizationState){const lease=curriculumLeases.get(s);return lease&&performance.now()<lease.until?lease.lessons:[];}
export function setWorldCurriculumLease(context:number,lessons:unknown,seconds:number):boolean{
 const s=memoryOwner(context);if(!s)return false;
 if(!Array.isArray(lessons)||lessons.length>8||!lessons.every(validWorldLesson)||new Set(lessons.map(l=>l.digest)).size!==lessons.length||!Number.isInteger(seconds)||seconds<1||seconds>75)return false;
 // Copy only closed fields. No source executable or arbitrary claim can enter.
 if(lessons.length===0){curriculumLeases.delete(s);return true;}
 const clean=lessons.map(({digest,source_sha256,category,equation,left,right,operator,design,source_authenticity_verified,scope})=>({digest,source_sha256,category,equation,left,right,operator,design,source_authenticity_verified,scope}));
 curriculumLeases.set(s,{lessons:clean,until:performance.now()+seconds*1000});
 for(const lesson of clean){
  if(s.curriculum.courses.some(c=>c.digest===lesson.digest))continue;
  if(s.curriculum.courses.length>=32){const drop=s.curriculum.courses.find(c=>!clean.some(l=>l.digest===c.digest));if(!drop)continue;s.curriculum.courses=s.curriculum.courses.filter(c=>c!==drop);s.curriculum.students=s.curriculum.students.filter(x=>x.digest!==drop.digest);}
  s.curriculum.courses.push({digest:lesson.digest,zones:[8],attempts:0,correct:0});
 }
 return true;
}
export function clearWorldCurriculumLease(context:number){const s=memoryOwner(context);if(s)curriculumLeases.delete(s);}
export function solveWorldCurriculum(l:WorldCurriculumLesson,variant:number):number{
 const a=l.left*variant,b=l.right;switch(l.operator){case '+':return a+b;case '-':return a-b;case '*':return a*b;case '/':return a/b;}
}
function stepWorldCurriculum(s:CivilizationState){
 if(s.tick%24!==0)return;
 const curriculum=s.curriculum,lessons=activeCurriculum(s);if(!lessons.length||!s.citizens.length)return;
 const roster=new Map(s.citizens.map(c=>[c.id,c.generation]));
 curriculum.students=curriculum.students.filter(x=>roster.get(x.id)===x.generation);
 const lesson=lessons[Math.floor(s.tick/24)%lessons.length],course=curriculum.courses.find(c=>c.digest===lesson.digest);if(!course)return;
 // Rotating bounded roster selection. Adolescents and working adults study only
 // when their basic needs permit it; one exercise per 24 simulation ticks.
 const n=s.life.people.length,offset=Math.floor(s.tick/24)%n;
 let person:Life|undefined;
 for(let j=0;j<Math.min(n,64);j++){const p=s.life.people[(offset+j)%n];if(p&&lifeAge(p)>=8&&p.health>=50&&p.hunger<=15&&(curriculum.students.find(x=>x.id===p.id&&x.generation===p.generation&&x.digest===lesson.digest)?.correct??0)<3){person=p;break;}}
 if(!person)return;
 const p=person;
 if(!course.zones.includes(p.zone)){
  // A physical learning-material shipment uses existing freight capacity,
  // including existing simulated route construction costs.
  if(!useTransit(s,8,p.zone,WORLD_ZONES[p.zone-1].biome==='coast'?4:3,1,0))return;
  course.zones.push(p.zone);course.zones.sort((a,b)=>a-b);
 }
 const localTeachers=new Set(s.life.people.filter(q=>q.zone===p.zone&&q.health>=50).map(q=>q.id+':'+q.generation));
 const teacher=curriculum.students.find(x=>x.digest===lesson.digest&&x.correct>=3&&x.id!==p.id&&localTeachers.has(x.id+':'+x.generation));
 let student=curriculum.students.find(x=>x.id===p.id&&x.generation===p.generation&&x.digest===lesson.digest);
 if(!student){
  if(curriculum.students.length>=512){const i=curriculum.students.findIndex(x=>!lessons.some(l=>l.digest===x.digest));if(i<0)curriculum.students.shift();else curriculum.students.splice(i,1);}
  student={digest:lesson.digest,id:p.id,generation:p.generation,correct:0,lastTick:0};curriculum.students.push(student);
 }
 const variant=1+(student.correct+(p.id%4))%4,answer=solveWorldCurriculum(lesson,variant);
 if(!Number.isSafeInteger(answer)||Math.abs(answer)>1e9)return;
 // Closed deterministic exercise result, not evidence of consciousness/LLM reasoning.
 student.correct=Math.min(3,student.correct+1);student.lastTick=s.tick;course.attempts=plus(course.attempts);course.correct=plus(course.correct);
 curriculum.results.push({digest:lesson.digest,citizen:p.id,generation:p.generation,tick:s.tick,variant,answer,zone:p.zone,teacher:teacher?.id??-1,correct:true});
 if(curriculum.results.length>64)curriculum.results.shift();
}
function curriculumMasteredIdentities(s:CivilizationState):Set<string>{
 const active=new Set(activeCurriculum(s).map(l=>l.digest));if(!active.size)return new Set();
 return new Set(s.curriculum.students.filter(x=>x.correct>=3&&active.has(x.digest)).map(x=>x.id+':'+x.generation));
}
const projectDimension=(x:unknown,max:number):x is number=>typeof x==='number'&&Number.isFinite(x)&&x>0&&x<=max;
export function applyWorldCurriculumDesign(context:number,digest:string,trial:any,audit:string):boolean{
 const s=memoryOwner(context);if(!s||!activeCurriculum(s).some(l=>l.digest===digest&&l.design)||s.curriculum.projects.length>=12||s.curriculum.projects.some(p=>p.digest===digest))return false;
 const d=trial?.selected?.design,m=trial?.artifact_measurement;
 if(trial?.ok!==true||trial.scope!=='isolated_scene_experiment_only'||trial.physical_model_validated!==false||trial.execution_authority!==false||m?.ok!==true||m.physical_model_validated!==false||m.vertices!==8||m.faces!==6||!worldDigest(trial.artifact?.sha256)||typeof audit!=='string'||!/^rcpt_[0-9a-f]{32}$/.test(audit)||!projectDimension(d?.width,1.08)||!projectDimension(d?.depth,1.08)||!projectDimension(d?.floorHeight,3)||!projectDimension(m.width,1.08)||!projectDimension(m.depth,1.08)||!projectDimension(m.height,3)||Math.abs(m.width-d.width)>1e-9||Math.abs(m.depth-d.depth)>1e-9||Math.abs(m.height-d.floorHeight)>1e-9)return false;
 const student=s.curriculum.students.find(x=>x.digest===digest&&x.correct>=3&&s.life.people.some(p=>p.id===x.id&&p.generation===x.generation&&p.zone!==5&&p.health>=50));
 if(!student)return false;
 const person=lifeById(s,student.id),citizen=citizenById(s,student.id);
 if(!person||!citizen||!buildDistrict(s,person.zone,citizen.faction,'workshop'))return false;
 const building=s.life.buildings[s.life.buildings.length-1];
 s.curriculum.projects.push({digest,artifact:trial.artifact.sha256,audit,cell:{...building.cell},zone:building.zone,width:d.width,depth:d.depth,height:d.floorHeight});
 return true;
}
function restoreWorldCurriculum(v:any,tick:number,life:CivilLife):WorldCurriculum|undefined{
 if(v===undefined)return curriculumEmpty();
 if(!v||!Array.isArray(v.courses)||v.courses.length>32||!Array.isArray(v.students)||v.students.length>512||!Array.isArray(v.results)||v.results.length>64||!Array.isArray(v.projects)||v.projects.length>12)return;
 if(!v.courses.every((c:any)=>c&&worldDigest(c.digest)&&Array.isArray(c.zones)&&c.zones.length<=WORLD_ZONES.length&&c.zones.includes(8)&&c.zones.every((z:any)=>integer(z,WORLD_ZONES.length)&&z>0)&&new Set(c.zones).size===c.zones.length&&integer(c.attempts)&&integer(c.correct,c.attempts))||new Set(v.courses.map((c:any)=>c.digest)).size!==v.courses.length)return;
 if(!v.students.every((x:any)=>x&&worldDigest(x.digest)&&v.courses.some((c:any)=>c.digest===x.digest)&&isCitizenId(x.id)&&integer(x.generation,1e9)&&integer(x.correct,3)&&integer(x.lastTick,tick))||new Set(v.students.map((x:any)=>x.digest+':'+x.id+':'+x.generation)).size!==v.students.length)return;
 if(!v.results.every((x:any)=>x&&worldDigest(x.digest)&&isCitizenId(x.citizen)&&integer(x.generation,1e9)&&integer(x.tick,tick)&&integer(x.variant,4)&&x.variant>0&&Number.isSafeInteger(x.answer)&&Math.abs(x.answer)<=1e9&&integer(x.zone,WORLD_ZONES.length)&&x.zone>0&&(x.teacher===-1||isCitizenId(x.teacher))&&typeof x.correct==='boolean'))return;
 if(!v.projects.every((x:any)=>x&&worldDigest(x.digest)&&worldDigest(x.artifact)&&typeof x.audit==='string'&&/^rcpt_[0-9a-f]{32}$/.test(x.audit)&&integer(x.zone,WORLD_ZONES.length)&&x.zone>0&&x.cell&&life.buildings.some(b=>b.zone===x.zone&&b.kind==='workshop'&&b.cell.x===x.cell.x&&b.cell.z===x.cell.z)&&projectDimension(x.width,1.08)&&projectDimension(x.depth,1.08)&&projectDimension(x.height,3))||new Set(v.projects.map((x:any)=>regionKey(x.cell))).size!==v.projects.length)return;
 return {courses:v.courses.map(({digest,zones,attempts,correct}:WorldCurriculumCourse)=>({digest,zones:[...zones],attempts,correct})),students:v.students.map(({digest,id,generation,correct,lastTick}:WorldCurriculumStudent)=>({digest,id,generation,correct,lastTick})),results:v.results.map(({digest,citizen,generation,tick,variant,answer,zone,teacher,correct}:WorldCurriculumResult)=>({digest,citizen,generation,tick,variant,answer,zone,teacher,correct})),projects:v.projects.map(({digest,artifact,audit,cell,zone,width,depth,height}:WorldCurriculumProject)=>({digest,artifact,audit,cell:{x:cell.x,z:cell.z},zone,width,depth,height}))};
}
export function getWorldCurriculumSnapshot(){
 const s=latestLearningBank?.civilization;if(!s)return {context:0,lessons:[] as WorldCurriculumLesson[],courses:[] as WorldCurriculumCourse[],mastered:0,results:[] as WorldCurriculumResult[],projects:[] as WorldCurriculumProject[]};
 const lessons=activeCurriculum(s),active=new Set(lessons.map(l=>l.digest));
 return {context:getWorldMemoryContext(),lessons:lessons.map(l=>({...l})),courses:s.curriculum.courses.map(c=>({...c,zones:[...c.zones]})),mastered:s.curriculum.students.filter(x=>active.has(x.digest)&&x.correct>=3).length,results:s.curriculum.results.map(r=>({...r})),projects:s.curriculum.projects.map(p=>({...p,cell:{...p.cell}}))};
}

// All living citizens participate, independent of the rotating 3D mesh cohort.
// Concrete exchanges use typed numeric facts, never guessed LLM dialogue.
/** Test twelve synthetic fixtures; each fixture is reproducible for independent review.
 * Scores count successful trials, not IQ, real robot proficiency, or physical authority. */
export function regionalResearchTrial(zone:number,tick:number,citizen:number,review=false){
 if(![37,38,40,44,46].includes(zone))return null;
 const sample=(j:number)=>{const demand=(tick+citizen+zone+j*7)%12+1;
  const baseline=zone===37?6:zone===44?7:5;
  const adaptive=demand+((tick+zone+j)%5===0?3:j%7===0?-1:0);
  // Reject both under-delivery and excess for normalized safe handling / resource tests.
  return [Number(baseline>=demand&&baseline<=demand+2),Number(adaptive>=demand&&adaptive<=demand+2)] as const;
 };
 if(review){let a=0,b=0;for(let i=11;i>=0;i--){const [x,y]=sample(i);a+=x;b+=y;}return {baseline:a,candidate:b};}
 const values=Array.from({length:12},(_,i)=>sample(i));return {baseline:values.reduce((n,v)=>n+v[0],0),candidate:values.reduce((n,v)=>n+v[1],0)};
}
/** Local hypothesis lab. Agents search a finite family of resource policies using noisy observations.
 * The training and holdout domains use different seeds and support, and the held-out metric cannot drive selection.
 * No chosen policy is executed in the real world or adopted as civic policy.
 * A policy index encodes an integer gain and bias, not executable code. */
const r12ResearchZones=[37,38,40,44,46];
export function researchPolicyScore(zone:number,tick:number,author:number,policy:number,holdout=false){
 if(!r12ResearchZones.includes(zone)||![tick,author,policy].every(Number.isSafeInteger)||tick<0||tick>1e9||author<0||author>=1e9||policy<0||policy>=35)throw new RangeError('invalid research fixture');
 const gain=[0,50,75,100,125][Math.floor(policy/7)],bias=policy%7-2;
 let score=0,baseline=0;
 for(let i=0;i<12;i++){
  // Disjoint seeds; holdout has unseen larger requirements and different observation errors.
  const seed=(tick%997+author%997*17+zone*31+i*53+(holdout?509:0))%997;
  const demand=1+seed%(holdout?16:12),observed=Math.max(0,demand+(seed%5)-2);
  const applied=Math.max(0,Math.round(observed*gain/100)+bias),fixed=zone===37?6:zone===44?7:5;
  score+=Number(applied>=demand&&applied<=demand+2);baseline+=Number(fixed>=demand&&fixed<=demand+2);
 }
 return {score,baseline};
}
export function proposeResearchPolicy(zone:number,tick:number,author:number){
 // Bounded local enumeration of all 35 hypotheses, no magic "adaptive" answer or LLM.
 let policy=0,score=-1;
 for(let n=0;n<35;n++){const p=researchPolicyScore(zone,tick,author,n);if(p.score>score){score=p.score;policy=n;}}
 return {policy,score};
}
export function citizenMotivationGoal(p:Pick<Life,'hunger'|'health'|'age'|'education'|'purpose'|'motivation'>,m:Pick<CitizenMind,'turns'|'learned'|'self'>,family:boolean,hasLibrary:boolean,researchEligible:boolean){
 if(p.hunger>15)return 1;if(p.health<50)return 2;if(Math.floor(p.age/CIVILIAN_YEAR_TICKS)<18)return 3;
 // Multiple competing scores, measured needs and learning history; stable ties, no external authority.
 const curiosity=(p.purpose===1?25:0)+Math.max(0,18-Math.min(18,m.learned))+m.turns%7;
 const goals:[[number,number],[number,number],[number,number],[number,number],[number,number],[number,number]]=[
 [3,Math.max(0,75-p.education)+curiosity*.35],[4,family?44+(p.purpose===0?18:0):-1],
 [5,Math.max(0,100-p.motivation)+(p.purpose===5?12:0)],[6,32+(p.purpose===4?12:0)],
 [7,researchEligible&&m.turns%3!==1?40+curiosity+(m.turns%3===0?8:0):-1],[8,hasLibrary?35+curiosity*.4+(m.turns%5===0?12:0):-1]];
 if(m.self)for(const g of goals)if(g[1]>=0)g[1]+=m.self[12+g[0]-3]-8;
 return goals.reduce((a,b)=>b[1]>a[1]?b:a)[0];
}
const regionalResearchTopic=(z:number)=>({37:'normalized grip/load',38:'resource allocation',40:'wetland water balance',44:'response-resource allocation',46:'settlement resource allocation'} as Record<number,string>)[z]??'regional';
function stepCitizenCognition(s:CivilizationState){
 const c=s.cognition, people=s.life.people, roster=new Map(s.citizens.map(a=>[a.id,a])), prior=new Map(c.minds.map(m=>[m.id,m]));
 const byZone=new Map<number,Life[]>();
 c.minds=people.map(p=>{const list=byZone.get(p.zone)??[];list.push(p);byZone.set(p.zone,list);const m=prior.get(p.id);return m?.generation===p.generation?m:{id:p.id,generation:p.generation,turns:0,last:0,goal:0,learned:0,peer:-1,affinity:0,firstContact:0,bondTick:0,ceremony:false};});
 const minds=new Map(c.minds.map(m=>[m.id,m]));
 // Every living identity has a self-model, including citizens not rendered
 // or not yet allocated a cognitive turn. Generation changes never inherit it.
 for(const p of people){const m=minds.get(p.id)!;if(!m.self)m.self=initialCitizenSelf(p,m,s.tick);}
 const library=c.publications??(c.publications=[]);
 c.researchAttempts??=0;c.researchAccepted??=0;c.teachings??=0;c.inherited??=0;
 const validSeq=new Set(library.map(p=>p.seq));
 for(const m of c.minds){
   if(m.knowledge)m.knowledge=m.knowledge.filter(id=>validSeq.has(id));
   if(m.turns===0&&m.knowledge===undefined){
     const family=s.ecosystem.families.find(f=>f.child===m.id&&f.generation===m.generation);
     if(family){const ids=[...(prior.get(family.parent)?.generation===family.parentGeneration?prior.get(family.parent)?.knowledge??[]:[]),...(prior.get(family.peer)?.generation===family.peerGeneration?prior.get(family.peer)?.knowledge??[]:[])];
       m.knowledge=[...new Set(ids)].filter(id=>validSeq.has(id)).slice(-12);c.inherited=plus(c.inherited,m.knowledge.length);}
   }
 }
 const teach=(m:CitizenMind,seq:number)=>{if(m.knowledge?.includes(seq))return false;m.knowledge=[...(m.knowledge??[]),seq].slice(-12);return true;};
 const emit=(p:Life,q:Life,kind:CitizenPacket['kind'],a:number,b:number,zone=p.zone)=>{
   if(c.sequence>=1e9)return;
   c.packets.push({seq:++c.sequence,tick:s.tick,from:p.id,fg:p.generation,to:q.id,tg:q.generation,kind,zone,a,b});
 };
 // A bounded round-robin slice; each identity retains a turn counter and intent.
 const n=people.length;if(!n){c.cursor=0;return;}
 const eligible=(p:Life)=>lifeAge(p)>=18&&lifeAge(p)<60&&p.health>=60&&p.hunger<=15&&p.partner<0&&p.motivation>=45;
 const wantsFamily=(p:Life,m:CitizenMind)=>eligible(p)&&(people.length<12||p.purpose===0||m.affinity>0||((p.id+m.turns)%7===0&&p.purpose!==1&&p.purpose!==6));
 const venueKinds:readonly string[]=WORLD_LEISURE_KINDS;
 // Birth notices refer to actual newly-created family records, not guessed children.
 for(const family of s.ecosystem.families){if(family.tick!==s.tick)continue;const p=people.find(p=>p.id===family.parent),q=people.find(q=>q.id===family.peer);if(p&&q)emit(p,q,8,family.child,family.generation);}
 for(let i=0;i<Math.min(n,8);i++){
   const p=people[(c.cursor+i)%n],m=minds.get(p.id)!, district=s.life.districts[p.zone-1],a=roster.get(p.id)!;
   reflectCitizenSelf(p,m,s.tick);
   m.turns=plus(m.turns);m.last=s.tick;
   const peers=(byZone.get(p.zone)??[]).filter(q=>q.id!==p.id&&q.health>20);
   const partner=p.partner>=0?people.find(q=>q.id===p.partner):undefined;
   // A newly formed couple can hold a bounded simulated ceremony, with a
   // witness in the same district and actual paid treasury fee.
   if(!partner){m.bondTick=0;m.ceremony=false;if(m.peer>=0&&!peers.some(q=>q.id===m.peer&&q.partner<0&&lifeAge(q)<60)){m.peer=-1;m.affinity=0;m.firstContact=0;}}
   else if(m.bondTick>0&&!m.ceremony&&s.tick-m.bondTick>=300&&partner.zone===p.zone&&p.health>=60&&partner.health>=60&&p.hunger<=15&&partner.hunger<=15){
     const pm=minds.get(partner.id)!,b=roster.get(partner.id)!,witness=(byZone.get(p.zone)??[]).find(r=>r.id!==p.id&&r.id!==partner.id&&lifeAge(r)>=18&&r.health>50);
     if(pm.bondTick===m.bondTick&&!pm.ceremony&&witness&&a.wallet>=1&&b.wallet>=1&&district.treasury<=999999998){
       const before=a.wallet+b.wallet+district.treasury;a.wallet--;b.wallet--;district.treasury+=2;district.taxes=plus(district.taxes,2);lifeCheck(s.life,before===a.wallet+b.wallet+district.treasury);
       m.ceremony=pm.ceremony=true;c.weddings=plus(c.weddings);emit(p,partner,7,witness.id,2);
     }
   }
   const researchEligible=r12ResearchZones.includes(p.zone)&&[0,2,3,4,6,7].includes(p.career)&&lifeAge(p)>=18&&p.health>=60&&p.hunger<=15;
   const unread=library.filter(x=>!m.knowledge?.includes(x.seq));
   m.goal=citizenMotivationGoal(p,m,wantsFamily(p,m),unread.length>0,researchEligible);
   m.self![1]=m.goal;
   if(m.goal===8&&unread.length){
     const article=unread[(p.id+m.turns)%unread.length];
     if(teach(m,article.seq)){c.teachings=plus(c.teachings);p.education=Math.min(100,p.education+1);}
     continue;
   }
   if(m.goal===7){
    const reviewer=peers.find(q=>[2,3,4,6].includes(q.career)&&lifeAge(q)>=18)??people.find(q=>q.id!==p.id&&lifeAge(q)>=18&&q.health>=60&&[2,3,4,6].includes(q.career));
    // Candidate packets are generated and assessed only inside the simulated research lab.
    if(reviewer&&c.sequence<1e9-2){
      const proposed=proposeResearchPolicy(p.zone,s.tick,p.id),held=researchPolicyScore(p.zone,s.tick,p.id,proposed.policy,true);
      c.researchAttempts=plus(c.researchAttempts);
      emit(p,reviewer,12,proposed.policy,proposed.score);
      const seq=c.sequence;
      emit(reviewer,p,13,held.baseline,held.score,p.zone);
      if(held.score>held.baseline&&held.score>=6){
        const article={seq,tick:s.tick,zone:p.zone,author:p.id,generation:p.generation,reviewer:reviewer.id,reviewerGeneration:reviewer.generation,policy:proposed.policy,train:proposed.score,baseline:held.baseline,test:held.score};
        // One retained publication per region/policy; repeated tests count but do not inflate the archive.
        if(!library.some(x=>x.zone===article.zone&&x.policy===article.policy)){
          library.push(article);if(library.length>64){const removed=library.shift()!;for(const mind of c.minds)if(mind.knowledge)mind.knowledge=mind.knowledge.filter(id=>id!==removed.seq);}
          c.researchAccepted=plus(c.researchAccepted);teach(m,seq);teach(minds.get(reviewer.id)!,seq);
        }
        m.learned=plus(m.learned);p.education=Math.min(100,p.education+1);a.xp=plus(a.xp);
      }
      continue;
    }
    m.goal=6;m.self![1]=6;
   }
   if(!peers.length)continue;
   // A known partner is preferred for family discussions; otherwise select a
   // compatible same-zone peer. Choices remain simulation-local.
   const compatible=(q:Life)=>eligible(q)&&roster.get(q.id)?.faction===a.faction&&wantsFamily(q,minds.get(q.id)!)&&(minds.get(q.id)!.peer===-1||minds.get(q.id)!.peer===p.id);
   const q=(m.goal===4&&peers.find(q=>q.id===m.peer&&compatible(q)))||
    (m.goal===4&&peers.find(compatible))||
    peers[(p.id+m.turns)%peers.length];
   const qm=minds.get(q.id)!;
   if(m.goal===1||m.goal===2){
    emit(p,q,0,m.goal,p.hunger);emit(q,p,1,district.food,district.service);
   }else if(m.goal===3||(m.turns%5===0)){
    // Exact local arithmetic exercise with independently computed total.
    const x=(p.id+m.turns)%21,y=(q.id+s.tick)%21,sum=x+y,verified=Array.from({length:y},()=>1).reduce((acc,one)=>acc+one,x)===sum;
    emit(p,q,2,x,y);emit(q,p,3,sum,Number(verified));
    if(verified){p.education=Math.min(100,p.education+1);m.learned=plus(m.learned);a.xp=plus(a.xp);c.studies=plus(c.studies);}
   }else if(m.goal===4&&compatible(q)){
    // Mutual familiarity requires repeated reciprocal exchanges, not proximity alone.
    if(m.peer!==q.id){m.peer=q.id;m.affinity=0;m.firstContact=s.tick;}if(qm.peer!==p.id){qm.peer=p.id;qm.affinity=0;qm.firstContact=s.tick;}
    m.affinity=Math.min(10,m.affinity+1);qm.affinity=Math.min(10,qm.affinity+1);
    emit(p,q,4,m.affinity,qm.affinity);
    if(m.affinity>=6&&qm.affinity>=6&&s.tick-Math.max(m.firstContact,qm.firstContact)>=(n<12?60:300)&&p.partner<0&&q.partner<0&&eligible(p)&&eligible(q)){
      p.partner=q.id;q.partner=p.id;m.bondTick=qm.bondTick=s.tick;m.ceremony=qm.ceremony=false;c.marriages=plus(c.marriages);emit(q,p,5,m.affinity,qm.affinity);
    }
   }else if(m.goal===5&&a.wallet>0){
    const venues=s.life.buildings.filter(b=>b.zone===p.zone&&isWorldLeisure(b.kind));
    const venue=venues.length?venues[(p.id+m.turns)%venues.length]:undefined;
    if(venue&&district.treasury<1e9){
      const before=a.wallet+district.treasury;a.wallet--;district.treasury++;district.taxes=plus(district.taxes);district.visits=plus(district.visits);lifeCheck(s.life,before===a.wallet+district.treasury);
      p.motivation=Math.min(100,p.motivation+2);if(venue.kind==='school'||venue.kind==='university')p.education=Math.min(100,p.education+1);
      c.leisure=plus(c.leisure);emit(p,q,9,venueKinds.indexOf(venue.kind),1);
    }else{emit(p,q,0,6,byZone.get(p.zone)!.length);emit(q,p,1,district.food,district.service);}
   }else{
    // Produce a verifiable district planning / cultural sketch record, not a
    // claim that an external model or 3D asset has been generated.
    const residents=byZone.get(p.zone)!.length;
    if(m.turns%4===0){c.projects=plus(c.projects);emit(p,q,6,residents,district.food);p.motivation=Math.min(100,p.motivation+1);}
    else{emit(p,q,0,6,residents);emit(q,p,1,district.food,district.service);}
   }
 }
 c.cursor=(c.cursor+Math.min(n,8))%n;c.packets=c.packets.slice(-192);
}
function restoreCitizenCognition(raw:any,life:CivilLife,births:number,tick:number):CitizenCognition|undefined{
 if(raw===undefined)return createCitizenCognition(life.people.length,births,life.deathCount,tick);
 if(!raw||!['cursor','sequence','studies','marriages','projects','weddings','leisure'].every(k=>validRecord(raw[k],1e9))||!raw.anchor||
 !validRecord(raw.anchor.population,1e9)||!validRecord(raw.anchor.births,births)||!validRecord(raw.anchor.deaths,life.deathCount)||!validRecord(raw.anchor.tick,tick)||
 !Array.isArray(raw.minds)||raw.minds.length>life.people.length||!Array.isArray(raw.packets)||raw.packets.length>192||raw.packets.length>raw.sequence)return;
 const residents=new Map(life.people.map(p=>[p.id,p.generation])),seen=new Set<number>();
 for(const m of raw.minds){if(!m||residents.get(m.id)!==m.generation||seen.has(m.id)||!validRecord(m.turns,1e9)||!validRecord(m.last,tick)||!validRecord(m.goal,8)||!validRecord(m.learned,m.turns)||!(m.peer===-1||isCitizenId(m.peer)&&m.peer<life.nextId)||!validRecord(m.affinity,10)||!validRecord(m.firstContact,tick)||!validRecord(m.bondTick,tick)||typeof m.ceremony!=="boolean"||(m.ceremony&&m.bondTick===0))return;seen.add(m.id);}
 for(const m of raw.minds)if(m.self!==undefined&&(!validCitizenSelf(m.self,tick,m.turns)||m.self[0]>m.last&&m.self[1]>0||m.self[1]!==m.goal&&m.self[1]!==0))return;
 let last=raw.sequence-raw.packets.length;
 for(const p of raw.packets){if(!p||p.seq!==++last||!validRecord(p.tick,tick)||!isCitizenId(p.from)||!isCitizenId(p.to)||p.from>=life.nextId||p.to>=life.nextId||p.from===p.to||!validRecord(p.fg,1e9)||!validRecord(p.tg,1e9)||!validRecord(p.kind,13)||!validRecord(p.zone,WORLD_ZONES.length)||p.zone===0||!validRecord(p.a,1e9)||!validRecord(p.b,1e9)||p.kind>=10&&(!r12ResearchZones.includes(p.zone)||p.a>(p.kind===12?34:12)||p.b>12))return;}
 const publications=raw.publications;
 if(publications!==undefined){
   if(!Array.isArray(publications)||publications.length>64||!['researchAttempts','researchAccepted','teachings','inherited'].every(k=>validRecord(raw[k],1e9))||raw.researchAccepted>raw.researchAttempts||raw.researchAccepted<publications.length)return;
   let prev=0;const keys=new Set<string>(),seqs=new Set<number>();
   for(const p of publications){
    if(!p||!validRecord(p.seq,raw.sequence)||p.seq<=prev||!validRecord(p.tick,tick)||!isCitizenId(p.author)||!isCitizenId(p.reviewer)||p.author===p.reviewer||p.author>=life.nextId||p.reviewer>=life.nextId||!validRecord(p.generation,1e9)||!validRecord(p.reviewerGeneration,1e9)||!r12ResearchZones.includes(p.zone)||!validRecord(p.policy,34)||!validRecord(p.train,12)||!validRecord(p.test,12)||!validRecord(p.baseline,12)||keys.has(p.zone+':'+p.policy))return;
    const proposal=proposeResearchPolicy(p.zone,p.tick,p.author),held=researchPolicyScore(p.zone,p.tick,p.author,p.policy,true);
    if(proposal.policy!==p.policy||proposal.score!==p.train||held.score!==p.test||held.baseline!==p.baseline||p.test<=p.baseline||p.test<6)return;
    prev=p.seq;seqs.add(p.seq);keys.add(p.zone+':'+p.policy);
   }
   for(const m of raw.minds)if(m.knowledge!==undefined&&(!Array.isArray(m.knowledge)||m.knowledge.length>12||new Set(m.knowledge).size!==m.knowledge.length||!m.knowledge.every((x:number)=>seqs.has(x))))return;
 }else if(raw.minds.some((m:CitizenMind)=>m.knowledge!==undefined)||['researchAttempts','researchAccepted','teachings','inherited'].some(k=>raw[k]!==undefined))return;
 // Every retained R12 result is replayed, including at the bounded history edge when its proposal is absent.
 for(let i=0;i<raw.packets.length;i++){
   const p=raw.packets[i];if(p.kind<12)continue;
   const author=p.kind===12?p.from:p.to,proposal=proposeResearchPolicy(p.zone,p.tick,author);
   if(p.kind===12){if(p.a!==proposal.policy||p.b!==proposal.score)return;}
   else{
    const h=researchPolicyScore(p.zone,p.tick,author,proposal.policy,true);
    if(p.a!==h.baseline||p.b!==h.score)return;
    if(i>0){const prior=raw.packets[i-1];if(prior.kind!==12||prior.tick!==p.tick||prior.zone!==p.zone||prior.from!==p.to||prior.to!==p.from||prior.fg!==p.tg||prior.tg!==p.fg)return;}
   }
 }
 return {...(publications!==undefined?{publications:publications.map((p:ResearchPublication)=>({...p})),researchAttempts:raw.researchAttempts,researchAccepted:raw.researchAccepted,teachings:raw.teachings,inherited:raw.inherited}:{}),cursor:raw.cursor,sequence:raw.sequence,studies:raw.studies,marriages:raw.marriages,projects:raw.projects,weddings:raw.weddings,leisure:raw.leisure,anchor:{population:raw.anchor.population,births:raw.anchor.births,deaths:raw.anchor.deaths,tick:raw.anchor.tick},minds:raw.minds.map((m:CitizenMind)=>({...m,...(m.knowledge?{knowledge:[...m.knowledge]}:{}),...(m.self?{self:[...m.self]}:{})})),packets:raw.packets.map((p:CitizenPacket)=>({...p}))};
}
export function getCitizenCognitionSnapshot(s=latestLearningBank?.civilization){
 if(!s)return null;const c=s.cognition, births=s.births-c.anchor.births,deaths=s.life.deathCount-c.anchor.deaths;
 const populationByZone=Array(WORLD_ZONES.length).fill(0) as number[],capacity=Array(WORLD_ZONES.length).fill(0) as number[];capacity[4]=3*s.factions.reduce((n,f)=>n+Math.min(16,f.homes),0);
 for(const p of s.life.people)populationByZone[p.zone-1]++;
 for(const b of s.life.buildings)if(b.kind==='house')capacity[b.zone-1]+=3;
 const pressure={hungry:s.life.people.filter(p=>p.hunger>15).length,healthLimited:s.life.people.filter(p=>p.health<70).length,crowdedDistricts:populationByZone.filter((n,i)=>n>capacity[i]).length,householdPartners:s.life.people.filter(p=>p.partner>=0).length,utilityLimited:s.utilities.filter(u=>(u.demand>0&&u.served/u.demand<.65)||(u.waterDemand>0&&u.waterServed/u.waterDemand<.65)).length};
 return {publications:(c.publications??[]).map(p=>({...p})),researchAttempts:c.researchAttempts??0,researchAccepted:c.researchAccepted??0,teachings:c.teachings??0,inherited:c.inherited??0,knowledgeHolders:c.minds.filter(m=>m.knowledge?.length).length,maxGeneration:s.citizens.reduce((n,a)=>Math.max(n,a.generation),0),pressure,familyBirths:s.ecosystem.births,tick:s.tick,population:s.citizens.length,participants:c.minds.filter(m=>m.turns>0).length,selfModels:c.minds.filter(m=>!!m.self).length,reflections:Math.min(1e9,c.minds.reduce((n,m)=>n+(m.self?.[9]??0),0)),scheduled:c.minds.length,turns:c.minds.reduce((n,m)=>n+m.turns,0),sequence:c.sequence,studies:c.studies,marriages:c.marriages,projects:c.projects,weddings:c.weddings,leisure:c.leisure,anchor:c.anchor.tick,births,deaths,net:births-deaths,residual:s.citizens.length-c.anchor.population-births+deaths,packets:c.packets.slice().reverse().map(p=>({...p}))};
}
export function decodeCitizenPacket(p:CitizenPacket):string{
 switch(p.kind){
 case 0:return p.a===1?'I need food. What supplies are available?':p.a===2?'I need care. How is our district service?':'How are our district resources doing?';
 case 1:return `The district reports ${p.a} food units and service level ${p.b}/100.`;
 case 2:return `Let’s practice arithmetic: ${p.a} + ${p.b}?`;
 case 3:return `The answer is ${p.a}. ${p.b===1?'Verified by local arithmetic.':'Not verified.'}`;
 case 4:return `Let’s build our relationship. Mutual familiarity: ${p.a}/10 and ${p.b}/10.`;
 case 5:return 'We both agreed to form a household partnership.';
 case 6:return `I recorded a district planning sketch: ${p.a} residents, ${p.b} food units.`;
 case 7:return `We registered our simulated wedding with citizen C${p.a+1} as witness and paid ${p.b} credits to the district.`;
 case 8:return `Our household welcomed citizen C${p.a+1}, generation ${p.b}.`;
 case 10:return `I tested ${regionalResearchTopic(p.zone)}: fixed baseline ${p.a}/12, adaptive candidate ${p.b}/12. Requesting independent replay.`;
 case 11:return `Peer replay of ${regionalResearchTopic(p.zone)}: ${p.a}/12 baseline, ${p.b}/12 candidate. ${p.b>p.a?'Candidate merits review.':'No improvement established.'} No policy automatically adopted.`;
 case 12:return `I searched 35 normalized resource policies in ${regionalResearchTopic(p.zone)}; candidate #${p.a+1} scored ${p.b}/12 on training. Requesting a fresh test.`;
 case 13:return `Held-out test: baseline ${p.a}/12, candidate ${p.b}/12. ${p.b>p.a&&p.b>=6?'Eligible for the local research library.':'Not eligible for publication.'} No policy automatically adopted.`;
 case 9:return `I attended the district ${WORLD_LEISURE_KINDS[p.a]?.replace(/_/g,' ')??'venue'} and paid ${p.b} credit.`;
 }
}
function stepCivicLife(s:CivilizationState,random:()=>number){
 const l=s.life,roster=s.citizens,lookup=new Map(roster.map(a=>[a.id,a])),pops=Array(WORLD_ZONES.length).fill(0) as number[],houses=Array(WORLD_ZONES.length).fill(0) as number[],workers=Array.from({length:WORLD_ZONES.length},()=>Array(12).fill(0) as number[]);
 for(const p of l.people){pops[p.zone-1]++;const a=lookup.get(p.id);if(a&&lifeAge(p)>=18&&lifeAge(p)<70&&p.health>35)workers[p.zone-1][a.work]++;}
 houses[4]=s.factions.reduce((n,f)=>n+Math.min(16,f.homes),0);
 for(const b of l.buildings)if(b.kind==='house')houses[b.zone-1]++;
 // Bulk output is held by the existing faction warehouse; regional consumption cannot create inventory.
 // Each occupied region receives bounded freight from that warehouse, with actual stock debits.
 for(let offset=0;offset<l.districts.length;offset++){const d=l.districts[(offset+s.tick)%l.districts.length],i=d.id-1,n=pops[i];if(!n)continue;
  const mode=districtMode(5,d.id,pops)===4?4:3;
  // Shared freight lane, food priority, bounded stock transfers. Rotate warehouses
  // and districts to avoid starving remote settlements through roster ordering.
  for(const good of ['food','goods'] as const){
   const floor=good==='food'?n*2:n, target=good==='food'?n*3:n*2;
   if(d[good]>=floor)continue;
   const stores=s.factions.map((_,j)=>s.factions[(j+s.tick+offset)%s.factions.length]);
   const route=l.routes.find(r=>r.from===Math.min(5,d.id)&&r.to===Math.max(5,d.id)&&r.mode===mode);
   const amount=Math.min(Math.max(0,target-d[good]),n*2,stores.reduce((sum,f)=>sum+f[good],0),d.id===5?n*2:12*(route?.level??1));
   // One paid/capacity-checked trip, with multiple warehouse contributions if necessary.
   if(amount>0&&(d.id===5||useTransit(s,5,d.id,mode,amount,0))){
    const total=d[good]+stores.reduce((sum,f)=>sum+f[good],0);let remaining=amount;
    for(const f of stores){const take=Math.min(remaining,f[good]);f[good]-=take;d[good]+=take;remaining-=take;if(!remaining)break;}
    lifeCheck(l,remaining===0&&total===d[good]+stores.reduce((sum,f)=>sum+f[good],0));d.trade=plus(d.trade,amount);
   }
  }
  // Local weather and service failure affect shelf life and public health.
  const weather=sampleZoneWeather(s.tick,d.id);
  if(s.tick%12===0){const spoiled=Math.min(d.food,Math.floor(d.food*(weather.kind===3?.12:.04)));d.food-=spoiled;d.lostFood=plus(d.lostFood,spoiled);
   const clinic=l.buildings.some(b=>b.zone===d.id&&b.kind==='clinic')||d.id===5;
   d.service=clinic?Math.min(100,workers[i][4]*24+Math.floor(d.treasury/8)):Math.min(40,workers[i][4]*10);
   // Actual tax-funded service transfer back to faction providers, without money creation.
   if(d.treasury>0&&d.service>0){const f=s.factions[i%3],pay=Math.min(d.treasury,Math.max(1,Math.floor(n/8)),10000-f.wealth);d.treasury-=pay;f.wealth+=pay;d.spending=plus(d.spending,pay);}
   if(s.tick%120===0)d.taxRate=Math.max(3,Math.min(24,d.taxRate+(d.service<50?1:d.treasury>n*12?-1:0)));
  }
 }
 const dead=new Set<number>();
 for(let j=0;j<l.people.length;j++){
  const p=l.people[(j+s.tick)%l.people.length],a=lookup.get(p.id);if(!a)continue;const d=l.districts[p.zone-1],i=p.zone-1,f=s.factions[a.faction],age=lifeAge(p);
  p.age=plus(p.age);
  if(d.food>0){d.food--;d.foodUsed=plus(d.foodUsed);s.ecosystem.foodConsumed=plus(s.ecosystem.foodConsumed);p.hunger=Math.max(0,p.hunger-2);}else{p.hunger=Math.min(100,p.hunger+1);d.shortages=plus(d.shortages);}
  // Wage tax is collected from actual wallet funds; no debt or negative accounts.
  if(s.tick%12===0){
   
   if(p.loan>0&&a.wallet>5){const paid=Math.min(p.loan,a.wallet-5,2);a.wallet-=paid;d.treasury+=paid;p.loan-=paid;}
   const weather=sampleZoneWeather(s.tick,p.zone),crowding=pops[i]>Math.max(1,houses[i]*3),stress=p.hunger>20||crowding||p.health<55||weather.heat||weather.cold;
   if(random()<.007+(stress?.025:0)+((weather.kind===3||weather.heat||weather.cold)? .016:0))p.illness=Math.min(100,p.illness+10+Math.floor(random()*22));
   if(age>=18&&age<70&&[1,2,5,6,8,9].includes(a.work)&&random()<.012+(weather.kind===3?.025:0))p.injury=Math.min(100,p.injury+8+Math.floor(random()*30));
   const treatment=Math.floor(d.service/20);p.illness=Math.max(0,p.illness-1-treatment);p.injury=Math.max(0,p.injury-1-treatment);
   const loss=(p.hunger>35?3:0)+Math.floor(p.illness/18)+Math.floor(p.injury/20)+(age>80?1:0);
   p.health=Math.max(0,Math.min(100,p.health+(loss? -loss:1+treatment)));
   p.motivation=Math.max(0,Math.min(100,p.motivation+(stress?-2:(a.reward[a.work]>55?2:1))));
   if(age<18)p.education=Math.min(100,p.education+1+Number(workers[i][3]>0));
   else if(age<70&&p.health>35&&a.reward[a.work]>50){p.experience=plus(p.experience);if(a.work===p.career)p.motivation=Math.min(100,p.motivation+1);}
   if(age>=18&&age<70&&s.tick%240===0&&a.work!==p.career&&a.skills[a.work]>=a.skills[p.career]){p.career=a.work;p.specialty=(p.id+Math.floor(s.tick/240))%CIVILIAN_PROFESSIONS[p.career].length;p.experience=0;}
   if(age>=18&&age<70&&random()<(stress&&a.wallet<8?.035:p.motivation<35?.008:.001)){
    const victim=l.people.find(q=>q.zone===p.zone&&q.id!==p.id&&!dead.has(q.id)&&(lookup.get(q.id)?.wallet??0)>0),v=victim&&lookup.get(victim.id);
    if(v&&a.wallet<10000){v.wallet--;a.wallet++;p.offenses=plus(p.offenses);d.crimes=plus(d.crimes);l.crimeCount=plus(l.crimeCount);
     if(workers[i][10]>0&&random()<.6){a.wallet--;v.wallet++;d.cases=plus(d.cases);p.motivation=Math.max(0,p.motivation-4);}
    }
   }
   if(p.health===0||age>=90+(p.id%11)||age>=65&&random()<.001*(age-64)){
    lifeDeath(s,p,a,p.hunger>35?3:p.illness>p.injury&&p.illness>0?1:p.injury>0?2:0,dead);dead.add(a.id);continue;
   }
   // Prefer an established household's location; do not break a shared home for routine migration.
   const spouse=p.partner>=0?l.people.find(q=>q.id===p.partner):undefined;
   const sharedHome=spouse?.zone===p.zone;
   const attachment=s.cognition.minds.find(m=>m.id===p.id&&m.affinity>0&&s.tick-m.firstContact<=300);
   // Regional settlement decisions are needs-driven and require a paid, usable plot.
   if(age>=18&&age<70&&p.loan===0&&!sharedHome&&(!attachment||p.hunger>25)&&s.tick-p.lastMove>=240&&(!!spouse||p.zone===5||p.hunger>25||crowding||p.purpose===5)&&random()<(p.purpose===5?.13:p.purpose===0?.035:.08)){
    const options=WORLD_ZONES.filter(z=>z.id!==5&&z.id!==p.zone&&z.id!==23&&districtPlots(z.id).length>0);
    const preferred=options.filter(z=>(z.roles as readonly number[]).includes(p.career));
    const choices=preferred.length?preferred:options;
    const sorted=choices.map(z=>({id:z.id,score:(houses[z.id-1]*3-pops[z.id-1])*2+Math.min(12,s.ecosystem.zones[z.id-1].food/1000)-pops[z.id-1]+([2,3,4,6].includes(p.career)&&[37,38,44].includes(z.id)?3:0)+random()*8})).sort((x,y)=>y.score-x.score);
    const target=spouse&&houses[spouse.zone-1]*3>pops[spouse.zone-1]?spouse.zone:spouse?undefined:sorted[0]?.id;
    if(target&&a.wallet>=1){
     const needHouse=houses[target-1]*3<=pops[target-1],f=s.factions[a.faction],mode=districtMode(p.zone,target,pops);
     const hasRoute=l.routes.some(r=>r.from===Math.min(p.zone,target)&&r.to===Math.max(p.zone,target)&&r.mode===mode);
     const occupied=new Set(l.buildings.map(b=>regionKey(b.cell)));
     const canBuild=!needHouse||(f.wood>=8&&f.tools>=1+Number(!hasRoute&&a.faction===0)*2&&districtPlots(target).some(c=>!occupied.has(regionKey(c))));
     if(canBuild&&useTransit(s,p.zone,target,mode,0,1)){
      if(needHouse){if(!buildDistrict(s,target,a.faction,'house'))throw Error('Prevalidated regional construction failed');houses[target-1]++;}
      a.wallet--;d.treasury++;pops[i]--;pops[target-1]++;p.zone=target;p.lastMove=s.tick;p.employer=-1;l.districts[target-1].visits=plus(l.districts[target-1].visits);
     }
    }
   }
   if(age>=18&&age<70&&a.wallet>0&&p.health>=35&&s.tick%48===0&&useTransit(s,p.zone,p.zone,districtMode(p.zone,p.zone,pops),0,1)){a.wallet--;l.districts[p.zone-1].treasury++;}
   // New partnerships are formed by the R10 mutual citizen decision scheduler; existing families remain intact.
  }
 }
 if(dead.size){s.citizens=roster.filter(a=>!dead.has(a.id));l.people=l.people.filter(p=>!dead.has(p.id));for(const p of l.people)if(dead.has(p.partner))p.partner=-1;for(const p of l.people)if(p.employer>=0&&!l.businesses.some(b=>b.id===p.employer&&!b.closed))p.employer=-1;pruneWorldMemory(s);pruneSociety(s.society,s.citizens);}
 // Business formation, supplies, purchases and closures: actual inventory and credit transfers.
 if(s.tick%12===0){
  const living=new Map(s.citizens.map(a=>[a.id,a]));
  for(const d of l.districts){const residents=l.people.filter(p=>p.zone===d.id),n=residents.length;if(!n)continue;for(const p of residents)p.employer=-1;
   const shops=l.businesses.filter(b=>b.zone===d.id&&!b.closed);
   if(shops.length*8<n){const owner=residents.find(p=>lifeAge(p)>=18&&lifeAge(p)<70&&p.health>=50&&!l.businesses.some(b=>!b.closed&&b.owner===p.id)&&((living.get(p.id)?.wallet??0)>=12||p.purpose===4&&p.loan===0&&d.treasury>=18));const a=owner&&living.get(owner.id);if(a&&owner){const kind=(a.id+Math.floor(s.tick/12))%4;if(d.id===5||kind===0||buildDistrict(s,d.id,a.faction,kind===3?'workshop':'market')){const credit=Math.max(0,12-a.wallet);if(credit){d.treasury-=credit;a.wallet+=credit;owner.loan=credit;}a.wallet-=12;l.businesses.push({id:l.nextBusiness++,owner:a.id,generation:a.generation,zone:d.id,kind,capital:12,stock:0,sales:0,expenses:0,closed:false});}}}
   for(const b of shops){const owner=living.get(b.owner);if(!owner)continue;const proprietor=l.people.find(p=>p.id===b.owner);if(proprietor&&proprietor.zone===b.zone)proprietor.employer=b.id;const employees=residents.filter(p=>p.id!==b.owner&&p.employer<0&&lifeAge(p)>=18&&lifeAge(p)<70&&p.health>=40&&(living.get(p.id)?.wallet??10000)<10000).sort((x,y)=>y.education-x.education||x.id-y.id).slice(0,Math.min(4,Math.floor(b.capital/8)));for(const employee of employees){const a=living.get(employee.id)!;const before=b.capital+a.wallet;b.capital--;a.wallet++;employee.income=plus(employee.income);employee.employer=b.id;b.expenses=plus(b.expenses);lifeCheck(l,before===b.capital+a.wallet);}const f=s.factions[owner.faction],good=b.kind===2?'food':'goods',price=regionalPrice(good,f[good],n);
    if((b.kind===0||b.kind===3)&&b.stock<=14&&f.wood>=2&&f.tools>0&&s.utilities[owner.faction].served>0){f.wood-=2;f.tools--;b.stock+=Math.min(2,16-b.stock);}
    const localStock=Math.max(0,d[good]-(good==='food'?n*2:0)),fromLocal=Math.min(localStock,Math.floor(b.capital/price),Math.max(0,16-b.stock),8);if(fromLocal&&f.wealth+fromLocal*price<=10000){d[good]-=fromLocal;b.stock+=fromLocal;b.capital-=fromLocal*price;f.wealth+=fromLocal*price;b.expenses=plus(b.expenses,fromLocal*price);}const qty=Math.min(8,Math.floor(b.capital/price),f[good],Math.floor((10000-f.wealth)/price),b.stock<16?16-b.stock:0);
    if(qty>0&&f.wealth+qty*price<=10000){const before=b.capital+f.wealth,stock=b.stock+f[good];b.capital-=qty*price;f.wealth+=qty*price;f[good]-=qty;b.stock+=qty;b.expenses=plus(b.expenses,qty*price);lifeCheck(l,b.capital+f.wealth===before&&b.stock+f[good]===stock);}
    const retail=2+regionalPrice(good,b.stock,n);
    for(const p of residents){const a=living.get(p.id);if(!a||a.id===b.owner||a.wallet<retail||!b.stock)continue;const before=a.wallet+b.capital+d.treasury;a.wallet-=retail;b.stock--;b.capital+=retail-1;d.treasury++;d.taxes=plus(d.taxes);b.sales=plus(b.sales,retail);if(good==='food'){p.hunger=Math.max(0,p.hunger-3);d.foodUsed=plus(d.foodUsed);s.ecosystem.foodConsumed=plus(s.ecosystem.foodConsumed);}p.motivation=Math.min(100,p.motivation+1);lifeCheck(l,before===a.wallet+b.capital+d.treasury);if(b.stock===0)break;}
    const payout=Math.min(Math.max(0,b.capital-24),10000-owner.wallet,4);b.capital-=payout;owner.wallet+=payout;
    if(b.capital===0&&b.stock===0){b.closed=true;}
   }
   for(const p of residents)if(p.employer>=0&&!shops.some(b=>b.id===p.employer&&!b.closed))p.employer=-1;
   if(d.id!==5&&n>=4&&!l.buildings.some(b=>b.zone===d.id&&b.kind==='clinic')){const a=living.get(residents[0].id);if(a)buildDistrict(s,d.id,a.faction,'clinic');}
   if(d.id!==5&&n>=8&&!l.buildings.some(b=>b.zone===d.id&&b.kind==='station')){const a=living.get(residents[0].id);if(a)buildDistrict(s,d.id,a.faction,'station');}
   if(d.id!==5&&n>=10&&!l.buildings.some(b=>b.zone===d.id&&b.kind==='workshop')){const a=living.get(residents[0].id);if(a)buildDistrict(s,d.id,a.faction,'workshop');}
   // Community-priority elected office proposes a funded venue. The existing economic
   // owner alone commits wood/tools, plot and credits. No new money or governance override.
   if(s.tick%60===0&&n>=4&&d.treasury>=24&&d.food>=n){
    const existing=l.buildings.filter(b=>b.zone===d.id&&isWorldLeisure(b.kind));
    const office=s.society.civic.offices.find(o=>o.holder!==null&&o.generation!==null&&o.until>s.society.civic.second&&o.priority==='community'&&living.has(o.holder!)&&s.factions[o.faction].wealth<=9988);
    const permitted:readonly WorldLeisureKind[]=d.id===27||d.id===26||d.id===22||d.id===24?['beach_park','resort','hotel','food_court','mall']:d.id===5?(['school','arena',...WORLD_LEISURE_KINDS.filter(k=>k!=='school'&&k!=='arena')] as readonly WorldLeisureKind[]):['school','sports_field','cinema','fairground','mall','food_court','hotel','club','tavern','games_hall','zoo','university','arena'];
    const kind=permitted.find(k=>!existing.some(b=>b.kind===k));
    if(office&&kind&&buildDistrict(s,d.id,office.faction,kind)){const f=s.factions[office.faction],before=d.treasury+f.wealth;d.treasury-=12;f.wealth+=12;d.spending=plus(d.spending,12);lifeCheck(l,before===d.treasury+f.wealth);}
   }
  }
  // Bounded historical receipts. Closed businesses hold no funds or goods.
  const closed=l.businesses.filter(b=>b.closed);if(closed.length>128){const remove=new Set(closed.slice(0,closed.length-128).map(b=>b.id));l.businesses=l.businesses.filter(b=>!remove.has(b.id));}
 }
}

function restoreLife(raw:any,roster:CivCitizen[],tick:number):CivilLife|undefined{
 if(raw===undefined)return migrateLife(roster,tick);
 if(!raw||!integer(raw.nextId)||raw.nextId===48||!integer(raw.nextBusiness)||!integer(raw.deathCount)||!integer(raw.crimeCount)||!integer(raw.checks)||!integer(raw.failures,raw.checks)||!integer(raw.lostGoods))return;
 const l=raw as CivilLife,ids=new Map(roster.map(a=>[a.id,a])),known=(id:number)=>isCitizenId(id)&&id<l.nextId,zone=(v:number)=>integer(v,l.districts?.length??0)&&v>0;
 if(l.nextId-(l.nextId>48?1:0)!==roster.length+l.deathCount||roster.some(a=>!known(a.id))||!Array.isArray(l.people)||l.people.length!==roster.length||!l.people.every((p,i)=>p&&p.id===roster[i].id&&p.generation===roster[i].generation&&integer(p.age)&&zone(p.zone)&&integer(p.career,11)&&integer(p.specialty,CIVILIAN_PROFESSIONS[p.career].length-1)&&integer(p.purpose,PURPOSES.length-1)&&[p.motivation,p.health,p.illness,p.injury,p.hunger,p.education].every(x=>integer(x,100))&&[p.experience,p.income,p.tax,p.offenses].every(x=>integer(x))&&integer(p.lastMove,tick)&&(p.partner===-1||p.partner!==p.id&&ids.has(p.partner))&&(p.employer===-1||integer(p.employer,l.nextBusiness))&&integer(p.loan,10000)))return;
 const people=new Map(l.people.map(p=>[p.id,p]));if(l.people.some(p=>p.partner!==-1&&people.get(p.partner)?.partner!==p.id))return;
 const dk=['food','goods','treasury','taxes','spending','shortages','crimes','cases','foodUsed','lostFood','trade','visits'] as const;
 if(!Array.isArray(l.districts)||![25,35,49].includes(l.districts.length)||!l.districts.every((d,i)=>d&&d.id===i+1&&dk.every(k=>integer(d[k]))&&integer(d.taxRate,24)&&d.taxRate>=3&&integer(d.service,100)&&d.cases<=d.crimes))return;
 if(!Array.isArray(l.buildings)||!l.buildings.every(b=>b&&zone(b.zone)&&integer(b.faction,2)&&(['house','market','clinic','workshop','station'].includes(b.kind)||isWorldLeisure(b.kind))&&b.cell&&districtPlots(b.zone).some(c=>c.x===b.cell.x&&c.z===b.cell.z))||new Set(l.buildings.map(b=>regionKey(b.cell))).size!==l.buildings.length)return;
 if(!Array.isArray(l.businesses)||!l.businesses.every(b=>b&&integer(b.id)&&b.id<l.nextBusiness&&known(b.owner)&&integer(b.generation)&&zone(b.zone)&&integer(b.kind,3)&&integer(b.capital)&&integer(b.stock,16)&&[b.sales,b.expenses].every(x=>integer(x))&&typeof b.closed==='boolean'&&(b.closed?b.capital===0&&b.stock===0:ids.get(b.owner)?.generation===b.generation))||new Set(l.businesses.map(b=>b.id)).size!==l.businesses.length||l.people.some(p=>p.employer>=0&&!l.businesses.some(b=>b.id===p.employer&&!b.closed&&b.zone===p.zone)))return;
 if(!Array.isArray(l.routes)||!l.routes.every(r=>r&&zone(r.from)&&zone(r.to)&&r.from<=r.to&&integer(r.mode,5)&&integer(r.level,8)&&r.level>0&&[r.trips,r.cargo,r.fees].every(x=>integer(x))&&(r.lastTick===-1||integer(r.lastTick,tick)))||new Set(l.routes.map(r=>r.from+':'+r.to+':'+r.mode)).size!==l.routes.length)return;
 if(!Array.isArray(l.deaths)||l.deaths.length>128||l.deaths.length>l.deathCount||!l.deaths.every((d,i)=>d&&known(d.id)&&!ids.has(d.id)&&integer(d.generation)&&integer(d.tick,tick)&&(!i||l.deaths[i-1].tick<=d.tick)&&integer(d.age)&&zone(d.zone)&&integer(d.career,11)&&integer(d.specialty,CIVILIAN_PROFESSIONS[d.career].length-1)&&integer(d.cause,3)&&integer(d.estate,10000)&&(d.heir===-1||known(d.heir)))||new Set(l.deaths.map(d=>d.id)).size!==l.deaths.length)return;
 const restored=JSON.parse(JSON.stringify(l)) as CivilLife;restored.districts.push(...emptyLife().districts.slice(restored.districts.length));return restored;
}
export function getCivicLifeSnapshot(s:CivilizationState){
 const l=s.life,people=l.people.map(p=>({...p,ageYears:lifeAge(p),presentation:(p.id>48?p.id-1:p.id)%2===0?"Female":"Male",profession:CIVILIAN_PROFESSIONS[p.career][p.specialty],aspiration:PURPOSES[p.purpose],phase:lifeAge(p)<6?'Childhood':lifeAge(p)<18?'Education':lifeAge(p)>=70?'Retired':p.health<35?'Recovering':(citizenById(s,p.id)?.reward[p.career]??0)===0?'Seeking work':'Working'}));
 const pops=Array(WORLD_ZONES.length).fill(0);for(const p of people)pops[p.zone-1]++;
 const districts=l.districts.map(d=>{const residents=pops[d.id-1],homes=l.buildings.filter(b=>b.zone===d.id&&b.kind==='house').length+(d.id===5?s.factions.reduce((n,f)=>n+Math.min(f.homes,16),0):0);return {...d,residents,homes,community:d.id===5?'Megacybertropolis':!residents?'Unsettled':homes>=20?'Town':homes>=5?'Village':'Homestead',businesses:l.businesses.filter(b=>!b.closed&&b.zone===d.id).length,foodPrice:regionalPrice('food',d.food,residents)};});
 return {people,districts,buildings:l.buildings.map(b=>({...b,cell:{...b.cell}})),businesses:l.businesses.map(b=>({...b,name:BUSINESS_NAMES[b.kind]})),routes:l.routes.map(r=>({...r,name:TRANSIT_NAMES[r.mode]})),deaths:l.deaths.map(d=>({...d,causeName:DEATH_NAMES[d.cause]})),deathCount:l.deathCount,crimeCount:l.crimeCount,checks:l.checks,failures:l.failures,professionCount:CIVILIAN_PROFESSIONS.reduce((n,r)=>n+r.length,0),simulation_only:true as const,execution_authority:false as const};
}

const economyDefaults=()=>({ore:12,tools:8,goods:4,health:100,security:50});
export function createCivilization(seed=314159):CivilizationState {return {cognition:createCitizenCognition(),curriculum:curriculumEmpty(),life:emptyLife(),ecosystem:createEcosystem(),retirementLedger:[],society:createSociety(),worldMemory:emptyWorldMemory(),utilities:Array.from({length:3},initialUtility),market:initialMarket(),seed:seed>>>0,tick:0,stage:0,stable:0,trade:0,disputes:0,event:0,retirements:0,births:0,factions:Array.from({length:3},()=>({food:24,wood:5,wealth:120,homes:0,knowledge:0,relations:50,...economyDefaults()})),citizens:[]};}
/** Decision-making for the existing economic owner. Profession is a bias, not
 * a predetermined itinerary. Real simulated inputs and past measured rewards
 * determine which role is viable. No new citizen, currency or external action. */
export function chooseCivilizationWork(a:CivCitizen,f:CivFaction,pop:number,profession:number,stage:number,random:()=>number,constructionAvailable?:boolean):number{
 const p=Math.max(1,pop),shelter=f.homes*3<p,foodDeficit=Math.max(0,Math.min(1,(p*16-f.food)/(p*16))),woodDeficit=Math.max(0,Math.min(1,(24-f.wood)/24));
 const shortage=(v:number,target:number)=>Math.max(0,Math.min(1,(target-v)/target));
 const values=[foodDeficit*5.5,woodDeficit*(shelter?5:2.5),f.homes<Math.max(16,Math.ceil(p/3)+3)?(shelter?5.2:1.8):0,shortage(f.knowledge,Math.max(150,35*(stage+2)**2))*2.4,shortage(f.health,100)*10,shortage(f.goods,Math.max(24,p*4))*2.2,shortage(f.tools,Math.max(20,p*3))*2.5,foodDeficit*4.6,foodDeficit*3.5+shortage(f.ore,32)*1.7,foodDeficit*4.6,shortage(f.security,100)*2.4,shortage(f.wealth,Math.max(50,p*10))*2.2];
 const feasible=[f.food<10000,f.wood<10000,(constructionAvailable??(f.homes<Math.max(16,Math.ceil(p/3)+3)))&&f.wood>=8,f.food>=2&&f.knowledge<10000,f.food>=2&&f.health<100,f.wood>=2&&f.goods<10000,f.ore>=2&&f.wood>=1&&f.tools<10000,f.food<10000,f.food<10000||f.ore<10000,f.food<10000,f.security<100||f.relations<75,f.wealth<9999&&(f.goods>=2||f.food>p*8)];
 const emergency=f.food<p*2?[0,7,8,9]:shelter&&f.wood<8?[1]:shelter&&f.wood>=8&&f.homes<Math.max(16,Math.ceil(p/3)+3)?[2]:f.health<65&&f.food>=2?[4]:null;
 const legal=Array.from({length:ROLE_COUNT},(_,i)=>i).filter(i=>feasible[i]&&(!emergency||emergency.includes(i)));
 const pool=legal.length?legal:Array.from({length:ROLE_COUNT},(_,i)=>i).filter(i=>feasible[i]);
 if(!pool.length)return 0;
 const scored=pool.map(i=>{const skill=(a.skills[i]||0)/100,prior=a.visits[i]>0?a.reward[i]/100:.5;return {i,score:values[i]+(i===profession?.85:0)+(i===a.work?.10:0)+skill*.55+prior*.6+1/(1+(a.visits[i]||0))*.18};}).sort((x,y)=>y.score-x.score||x.i-y.i);
 const unit=()=>{const n=random();return Number.isFinite(n)?Math.max(0,Math.min(.999999,n)):0;};
 // Emergency work remains needs-driven. Exploration is restricted to feasible roles.
 if(!emergency&&unit()<.12)return scored[Math.floor(unit()*Math.min(4,scored.length))].i;
 return scored[0].i;
}
/** One owned commuter car per living identity; trades settle entirely in existing simulation credits. */
export function settleCitizenVehicle(s:CivilizationState,id:number,generation:number,action:'buy'|'sell'){
 const a=s.citizens.find(v=>v.id===id&&v.generation===generation),p=s.life.people.find(v=>v.id===id&&v.generation===generation);
 if(!a||!p||lifeAge(p)<18||p.health<35)return false;
 const f=s.factions[a.faction],price=12;
 if(action==='buy'&&!a.vehicle&&a.wallet>=price+4&&f.goods>=3&&f.wealth<=10000-price){a.wallet-=price;f.wealth+=price;f.goods-=3;a.vehicle=1;observeSettlement(s.society,a.faction,'trade',price,true);return true;}
 if(action==='sell'&&a.vehicle===1&&f.wealth>=8&&a.wallet<=9992&&f.goods<=9997){a.wallet+=8;f.wealth-=8;f.goods+=3;a.vehicle=0;observeSettlement(s.society,a.faction,'trade',8,true);return true;}
 return false;
}
export function stepCivilization(s:CivilizationState){
 if(s.tick>=1000000000)return;
 const creditTotal=()=>s.factions.reduce((n,f)=>n+f.wealth,0)+s.citizens.reduce((n,a)=>n+a.wallet,0)+s.life.districts.reduce((n,d)=>n+d.treasury,0)+s.life.businesses.reduce((n,b)=>n+b.capital,0);
 const creditsBefore=creditTotal(),investmentBefore=s.utilities.reduce((n,u)=>n+u.investmentCredits,0);
 const random=rng((s.seed^Math.imul(s.tick+1,0x9e3779b9))>>>0);s.tick++;regenerateZones(s);
 const clamp=(v:number,max=10000)=>Math.max(0,Math.min(max,Math.round(v)));
 const add=(f:number,adult=false)=>{const id=s.life.nextId;if(!isCitizenId(id))return;s.life.nextId=id+1===48?49:id+1;const skill=40+Math.floor(random()*45);const index=s.citizens.filter(a=>a.faction===f).length;const work=ROLE_ROSTER[index%ROLE_ROSTER.length];const parent=s.citizens.filter(a=>a.faction===f).sort((a,b)=>b.skill-a.skill||a.id-b.id)[0];const skills=parent?parent.skills.map(v=>Math.floor(v*.55)):roleArray();skills[work]=Math.max(skill,skills[work]);s.births=Math.min(1e9,s.births+1);s.citizens.push({id,faction:f,x:Math.round((f===0?.12:f===1?.72:.29)*1000+random()*90),y:Math.round(640+random()*130),skill,work,reward:roleArray(),visits:roleArray(),skills,wallet:0,generation:parent?Math.min(1e9,parent.generation+1):0,parent:parent?.id??-1,arenaRounds:0,arenaWins:0,arenaFailures:0,arenaFitness:0,arenaPolicyScores:parent?parent.arenaPolicyScores.map(v=>Math.floor(v*.65)):Array(5).fill(0),arenaPolicyVisits:Array(5).fill(0),...courseDefaults()});s.life.people.push(makeLife(s.citizens[s.citizens.length-1],s.tick,adult));};
 if(s.tick===1&&s.citizens.length===0)for(let f=0;f<3;f++){add(f,true);add(f,true);}
 const mastered=curriculumMasteredIdentities(s),people=new Map(s.life.people.map(p=>[p.id,p]));const counts=[0,0,0],residentCounts=Array(WORLD_ZONES.length).fill(0) as number[],houseCounts=Array(WORLD_ZONES.length).fill(0) as number[];const pops=s.factions.map((_,i)=>s.citizens.filter(a=>a.faction===i).length);
 for(const p of s.life.people)residentCounts[p.zone-1]++;
 for(const b of s.life.buildings)if(b.kind==='house')houseCounts[b.zone-1]++;
 for(const a of s.citizens){const f=s.factions[a.faction],pop=pops[a.faction],index=counts[a.faction]++;const r=rng((s.seed^Math.imul(a.id+1,0x85ebca6b)^Math.imul(s.tick,0xc2b2ae35))>>>0);
  const person=people.get(a.id);if(!person||lifeAge(person)<18||lifeAge(person)>=70||person.health<35){a.reward[a.work]=0;continue;}const localRoles=WORLD_ZONES[person.zone-1].roles as readonly number[],profession=localRoles.includes(person.career)||person.zone===5?person.career:localRoles[a.id%localRoles.length],localResidents=residentCounts[person.zone-1],
  localHomes=person.zone===5?Math.min(16,f.homes):houseCounts[person.zone-1],
  constructionAvailable=person.zone===5?f.homes<16:f.tools>0&&localHomes*3<localResidents+3,
  action=chooseCivilizationWork(a,f,pop,profession,s.stage,r,constructionAvailable);
  const u=s.utilities[a.faction],industrial=action===5||action===6;
  const normalYield=1+Math.floor((a.skills[action]||Math.floor(a.skill/2))/35)+Number(f.tools>=4)+Number((action===3||action===5||action===6)&&mastered.has(a.id+':'+a.generation));
  const weather=sampleZoneWeather(s.tick,person.zone);const effective=Math.max(0,Math.floor(normalYield*person.health/100*(weather.kind===3?.65:1)));const yieldAmount=industrial&&u.demand>0?Math.floor(effective*u.served/u.demand):effective;let gain=0;
  const beforeWork={food:f.food,wood:f.wood,ore:f.ore,tools:f.tools,goods:f.goods,wealth:f.wealth};
  if(action===0){const n=harvestZone(s,"food",person.zone===5?7:person.zone,yieldAmount*4,10000-f.food,person.zone!==5);f.food+=n;gain=n?80:0;}
  if(action===1){const n=harvestZone(s,"wood",person.zone===5?4:person.zone,yieldAmount*3,10000-f.wood,person.zone!==5);f.wood+=n;gain=n?80:0;}
  if(action===2){
   if(person.zone===5&&f.wood>=8&&f.homes<16){f.wood-=8;f.homes++;s.ecosystem.building=plus(s.ecosystem.building);ecoEvent(s,{tick:s.tick,kind:"construction",faction:a.faction,value:f.homes});if(f.tools>0)f.tools--;gain=90;}
   else if(person.zone!==5){
    if(localHomes*3<localResidents+3&&buildDistrict(s,person.zone,a.faction,'house')){houseCounts[person.zone-1]++;ecoEvent(s,{tick:s.tick,kind:"construction",faction:a.faction,value:houseCounts[person.zone-1]});gain=90;}
   }
  }
  if(action===3&&f.food>=2){f.food-=2;const before=f.knowledge;f.knowledge=clamp(f.knowledge+yieldAmount);if(f.knowledge>before){s.ecosystem.research=Math.min(1e9,s.ecosystem.research+f.knowledge-before);if(Math.floor(before/50)!==Math.floor(f.knowledge/50))ecoEvent(s,{tick:s.tick,kind:"research",faction:a.faction,value:f.knowledge});}gain=f.knowledge>before?75:0;}
  if(action===4&&f.food>=2){f.food-=2;f.health=clamp(f.health+yieldAmount*3,100);gain=75;}
  if(action===5&&yieldAmount>0&&f.wood>=2&&f.goods<10000){f.wood-=2;f.goods=clamp(f.goods+Math.min(2,yieldAmount));gain=80;}
  if(action===6&&yieldAmount>0&&f.ore>=2&&f.wood>=1&&f.tools<10000){f.ore-=2;f.wood--;f.tools=clamp(f.tools+Math.min(3,yieldAmount));gain=85;}
  if(action===7){const n=harvestZone(s,"food",person.zone===5?4:person.zone,yieldAmount*3,10000-f.food,person.zone!==5);f.food+=n;gain=n?70:0;}
  if(action===8){const n=harvestZone(s,"food",person.zone===5?2:person.zone,yieldAmount*2,10000-f.food,person.zone!==5),m=harvestZone(s,"ore",person.zone===5?6:person.zone,yieldAmount*2,10000-f.ore,person.zone!==5);f.food+=n;f.ore+=m;gain=n||m?75:0;}
  if(action===9){const n=harvestZone(s,"food",person.zone===5?8:person.zone,yieldAmount*3,10000-f.food,person.zone!==5);f.food+=n;gain=n?75:0;}
  if(action===10){f.security=clamp(f.security+yieldAmount*2,100);if(f.relations<75)f.relations++;gain=65;}
  if(action===11){gain=f.goods>0||f.food>pop*2?65:0;}
  observeProduction(s.society,a.faction,beforeWork,f);
  // Simulated local currency only. Wages transfer from faction treasury; no external assets.
  // Payroll below rotates eligible workers by day.
  a.visits[action]=Math.min(64,a.visits[action]+1);a.reward[action]=Math.round(a.reward[action]+(gain-a.reward[action])/a.visits[action]);a.work=action;a.skills[action]=clamp(a.skills[action]+Number(gain>50),100);a.skill=Math.max(a.skill,a.skills[action]);
  a.x=clamp(a.x+Math.round((r()-.5)*30),1000);const left=a.faction===0?70:a.faction===1?680:250;a.x=Math.max(left,Math.min(left+150,a.x));a.y=Math.max(590,Math.min(900,a.y+Math.round((r()-.5)*22)));
 }
 let healthy=true;for(let i=0;i<3;i++){const f=s.factions[i],pop=pops[i];const spoiled=s.tick%12===0?Math.floor(Math.max(0,f.food-pop*8)*.12):0;f.food-=spoiled;s.life.districts[4].lostFood=plus(s.life.districts[4].lostFood,spoiled);f.health=clamp(f.health-(f.food<pop*2?3:1),100);f.security=clamp(f.security-1,100);if(f.food<pop*2||f.homes*3<pop)healthy=false;if(s.tick%120===0){
   const u=s.utilities[i], service=(u.waterDemand===0||u.waterServed/u.waterDemand>=.65)&&(u.demand===0||u.served/u.demand>=.65);
   const room=s.life.people.some(p=>{if(citizenById(s,p.id)?.faction!==i||p.partner<0)return false;const localHomes=p.zone===5?s.factions.reduce((n,f)=>n+Math.min(16,f.homes),0):s.life.buildings.filter(b=>b.zone===p.zone&&b.kind==="house").length;return localHomes*3>s.life.people.filter(q=>q.zone===p.zone).length;}),provision=f.food>pop*10+5&&f.health>=55;
   // This is a byte budget for opt-in persistence, not an identity count. Reserve room for the other academy modules.
   const budget=checkpointStatus!=="storage_error"&&checkpointStatus!=="invalid_or_over_budget"&&JSON.stringify(packCivilization(s)).length+8192<WORLD_CHECKPOINT_CHAR_BUDGET*.7;
   if(!budget)s.ecosystem.growthHold='Checkpoint byte headroom exhausted; existing citizens retained';
   else if(!room||!provision||!service)s.ecosystem.growthHold='Births depend on housing, health, supplies and utility service';
   else if(pop>=2){const family=s.citizens.filter(a=>{const p=people.get(a.id);return a.faction===i&&p&&lifeAge(p)>=18&&lifeAge(p)<60&&p.health>=70&&p.partner>=0&&people.get(p.partner)?.health!>=70;}).sort((a,b)=>a.id-b.id);if(!family.length)continue;const parent=family[Math.floor(s.tick/120)%family.length],peer=citizenById(s,people.get(parent.id)!.partner);if(!peer||peer.faction!==i)continue;const parentLife=people.get(parent.id)!,peerLife=people.get(peer.id);if(!peerLife||peerLife.zone!==parentLife.zone||peerLife.hunger>8||lifeAge(peerLife)<18||lifeAge(peerLife)>=60)continue;const localResidents=s.life.people.filter(p=>p.zone===parentLife.zone).length;const localHomes=parentLife.zone===5?s.factions.reduce((n,f)=>n+Math.min(16,f.homes),0):s.life.buildings.filter(b=>b.zone===parentLife.zone&&b.kind==='house').length;if(localResidents>=localHomes*3||parentLife.hunger>8||s.ecosystem.families.some(x=>s.tick-x.tick<1200&&(x.parent===parent.id||x.peer===parent.id||x.parent===peer.id||x.peer===peer.id)))continue;const count=s.citizens.length;add(i);if(s.citizens.length>count){const child=s.citizens[count];child.parent=parent.id;child.generation=Math.min(1e9,Math.max(parent.generation,peer.generation)+1);const childLife=s.life.people[s.life.people.length-1];childLife.generation=child.generation;childLife.zone=people.get(parent.id)!.zone;child.skills=parent.skills.map((v,j)=>Math.round((v+peer.skills[j])*.3));child.skill=Math.max(child.skill,...child.skills);child.skills[child.work]=Math.max(child.skill,child.skills[child.work]);f.food-=5;s.ecosystem.births=Math.min(1e9,s.ecosystem.births+1);s.ecosystem.families.push({child:child.id,generation:child.generation,parent:parent.id,parentGeneration:parent.generation,peer:peer.id,peerGeneration:peer.generation,tick:s.tick});ecoEvent(s,{tick:s.tick,kind:'birth',faction:i,value:s.citizens.length,parent:parent.id,peer:peer.id,child:child.id});s.ecosystem.growthHold='Resource-qualified family growth';}}
  }}
 for(let i=0;i<3;i++){const f=s.factions[i],industry=s.citizens.filter(a=>a.faction===i&&(a.work===5||a.work===6)).length,prior=s.utilities[i];if(s.stage>=1&&s.tick%48===0){
   const trials=(['water','grid'] as const).map(kind=>compareUtilityExperiment(s,i,pops[i],industry,kind));
   const adopted=investRegionalUtility(f,prior,s.stage,s.tick,kind=>trials.some(e=>e.kind===kind&&e.balanced&&e.candidate>e.baseline));
   for(const trial of trials){trial.adopted=trial.kind===adopted;s.ecosystem.experiments.push(trial);}s.ecosystem.experiments=s.ecosystem.experiments.slice(-128);
  }const u=stepRegionalUtility(prior,pops[i],f.homes,s.stage,s.tick,i,industry);s.utilities[i]=u;if(u.waterDemand>0&&u.waterServed/u.waterDemand<.5)f.health=clamp(f.health-1,100);}
 s.event=0;if(s.tick%8===0){const i=Math.floor(random()*3),j=(i+1+Math.floor(random()*2))%3,a=s.factions[i],b=s.factions[j];const scarce=a.food<12||b.food<12;const rel=(a.relations+b.relations)/2;
  const trades=settleRegionalTrade(s,pops);if(trades.length){s.event=1;for(const t of trades){s.factions[t.from].relations=clamp(s.factions[t.from].relations+2,100);s.factions[t.to].relations=clamp(s.factions[t.to].relations+2,100);}}else if(!scarce&&(rel>=45||random()<.65)){a.relations=clamp(a.relations+2,100);b.relations=clamp(b.relations+2,100);}
  else if(scarce&&random()<Math.max(.1,.5-(a.security+b.security)/500)){a.relations=clamp(a.relations-7,100);b.relations=clamp(b.relations-7,100);s.disputes=Math.min(1e9,s.disputes+1);s.event=2;}
  else{a.relations=clamp(a.relations+3,100);b.relations=clamp(b.relations+3,100);s.event=3;}}
 // Rotate payroll so early roster positions cannot monopolize the treasury.
 for(let i=0;i<s.citizens.length;i++){const a=s.citizens[(i+s.tick)%s.citizens.length],f=s.factions[a.faction];if(a.reward[a.work]>0&&f.wealth>0&&a.wallet<10000&&people.has(a.id)&&lifeAge(people.get(a.id)!)>=18&&lifeAge(people.get(a.id)!)<70&&people.get(a.id)!.health>=35){const person=people.get(a.id);const district=person?s.life.districts[person.zone-1]:s.life.districts[4],prior=f.wealth+a.wallet+district.treasury;f.wealth--;const tax=person&&Math.floor((person.income+1)*district.taxRate/100)>Math.floor(person.income*district.taxRate/100)?1:0;a.wallet+=1-tax;district.treasury+=tax;district.taxes=plus(district.taxes,tax);if(person){person.income=plus(person.income);person.tax=plus(person.tax,tax);}observeSettlement(s.society,a.faction,"wage",1,prior===f.wealth+a.wallet+district.treasury);}}
 // Citizens spend one local credit on available goods; treasury receives the credit.
 if(s.tick%12===0)for(const a of s.citizens){if(people.get(a.id)?.zone!==5)continue;const f=s.factions[a.faction];const price=regionalPrice("goods",f.goods,pops[a.faction]);if(a.wallet>=price&&f.goods>0&&f.wealth<=10000-price){const prior=f.wealth+a.wallet,goods=f.goods;a.wallet-=price;f.goods--;f.wealth+=price;observeSettlement(s.society,a.faction,"retail",price,prior===f.wealth+a.wallet&&goods===f.goods+1);}}
 stepCivicLife(s,random);stepCitizenCognition(s);stepWorldCurriculum(s);
 // Investment explicitly consumes simulated credits; all other money movement must conserve them.
 if(s.tick%24===0&&s.citizens.length){for(let i=0;i<Math.min(3,s.citizens.length);i++){const a=s.citizens[(Math.floor(s.tick/24)*3+i)%s.citizens.length];if(a.vehicle&&a.wallet<6)settleCitizenVehicle(s,a.id,a.generation,'sell');else if(!a.vehicle&&a.wallet>=24&&s.factions[a.faction].goods>=12)settleCitizenVehicle(s,a.id,a.generation,'buy');}}
 lifeCheck(s.life,creditsBefore===creditTotal()+s.utilities.reduce((n,u)=>n+u.investmentCredits,0)-investmentBefore);
 s.stable=healthy?Math.min(100000,s.stable+1):0;const knowledge=s.factions.reduce((n,f)=>n+f.knowledge,0),homes=s.factions.reduce((n,f)=>n+f.homes,0);
 if(s.stage<3&&s.stable>=20*(s.stage+1)&&knowledge>=35*(s.stage+1)**2&&homes>=3*(s.stage+1)){s.stage++;s.stable=0;}
 const pressure=(s.factions.some((f,i)=>f.food<pops[i]*2)||s.life.people.some(p=>p.hunger>20)?1:0)|(s.utilities.some(u=>u.waterServed<u.waterDemand)?2:0)|(s.utilities.some(u=>u.served<u.demand)?4:0);if(pressure!==s.ecosystem.pressure){const added=pressure&~s.ecosystem.pressure,recovered=s.ecosystem.pressure&~pressure;if(added)ecoEvent(s,{tick:s.tick,kind:'shortage',faction:0,value:added});if(recovered)ecoEvent(s,{tick:s.tick,kind:'recovery',faction:0,value:recovered});s.ecosystem.pressure=pressure;}closeSocietyTick(s.society,s.tick,pressure,s.stage,s.event,s.citizens);
}
// Only the background arena may commit results to simulated citizen lifecycle.
// A retirement replaces a virtual slot, never a quarantined payload or system agent.
export function recordCivilizationArena(s:CivilizationState,slot:number,generation:number,survival:number,won:boolean,policy?:number){
 const a=citizenById(s,slot);if(!a||a.generation!==generation||!Number.isFinite(survival)||survival<0||survival>1)return false;
 a.arenaRounds=Math.min(1e9,a.arenaRounds+1);if(won)a.arenaWins=Math.min(a.arenaRounds,a.arenaWins+1);
 const score=Math.round(survival*80+(won?20:0));a.xp=Math.min(1e9,a.xp+Math.floor(score/10));a.arenaFitness=Math.round(a.arenaFitness+(score-a.arenaFitness)/Math.min(a.arenaRounds,16));
 if(policy!==undefined&&Number.isInteger(policy)&&policy>=0&&policy<5){const n=a.arenaPolicyVisits[policy]=Math.min(64,a.arenaPolicyVisits[policy]+1);a.arenaPolicyScores[policy]=Math.round(a.arenaPolicyScores[policy]+(score-a.arenaPolicyScores[policy])/n);}
 a.arenaFailures=score<40?Math.min(3,a.arenaFailures+1):0;
 // Retain academic failure without replacing the citizen or terminating its life.
 if(a.arenaFailures===3){const p=lifeById(s,a.id);if(p)p.motivation=Math.max(0,p.motivation-1);}
 return true;
}
function restoreCivilization(v:any):CivilizationState|undefined{
 if(!v||!validRecord(v.seed,4294967295)||!validRecord(v.tick,1e9)||!validRecord(v.stage,3)||!validRecord(v.stable,100000)||!validRecord(v.trade,1e9)||!validRecord(v.disputes,1e9)||!validRecord(v.event,3)||!validRecord(v.retirements,1e9)||!validRecord(v.births,1e9)||!Array.isArray(v.factions)||v.factions.length!==3||!Array.isArray(v.citizens))return;
 for(const f of v.factions)if(!f||!['food','wood','wealth','knowledge','ore','tools','goods'].every(k=>validRecord(f[k],10000))||!validRecord(f.homes,10000)||!validRecord(f.relations,100)||!validRecord(f.health,100)||!validRecord(f.security,100))return;
 for(let i=0;i<v.citizens.length;i++){const a=v.citizens[i];if(!a||!isCitizenId(a.id)||(i>0&&a.id<=v.citizens[i-1].id)||!validRecord(a.faction,2)||!validRecord(a.x,1000)||!validRecord(a.y,1000)||!validRecord(a.skill,100)||!validRecord(a.work,ROLE_COUNT-1)||!validRecords(a.reward,ROLE_COUNT,100)||!validRecords(a.visits,ROLE_COUNT,64)||!validRecords(a.skills,ROLE_COUNT,100)||!validRecord(a.wallet,10000)||!validRecord(a.generation,1e9)||!(a.parent===-1||isCitizenId(a.parent))||!validRecord(a.arenaRounds,1e9)||!validRecord(a.arenaWins,a.arenaRounds)||!validRecord(a.arenaFailures,3)||!validRecord(a.arenaFitness,100)||!validRecords(a.arenaPolicyScores,5,100)||!validRecords(a.arenaPolicyVisits,5,64)||!validRecord(a.xp,1e9)||!validRecords(a.courseRounds,CITIZEN_COURSES.length,1e9)||!validRecords(a.courseScores,COURSE_POLICIES,100)||!validRecords(a.courseVisits,COURSE_POLICIES,64))return;}
 if(v.life===undefined&&(v.tick>0&&v.citizens.length<6||v.citizens.some((a:CivCitizen,i:number)=>a.id!==(i>=48?i+1:i))))return;
 if(v.life?.districts&&v.ecosystem?.zones&&v.life.districts.length!==v.ecosystem.zones.length)return; // reject mixed-version checkpoint
 const life=restoreLife(v.life,v.citizens,v.tick);if(!life)return;
 const known=(id:number,generation:number)=>isCitizenId(id)&&id<life.nextId&&((citizenById(v,id)?.generation??1e9)>=generation);
 const extension=restoreRegionalExtension(v.utilities,v.market),ecosystem=restoreEcosystem(v.ecosystem,v.tick);if(!extension||!ecosystem)return;
 const worldMemory=unpackWorldMemory(v.worldMemory),society=unpackSociety(v.society),civic=unpackCivic(v.civic);if(!worldMemory||!society||!civic||society.lastTick>v.tick||society.history.some(e=>e.tick>v.tick))return;
 if(ecosystem.families.some(l=>!known(l.child,l.generation)||!known(l.parent,l.parentGeneration)||!known(l.peer,l.peerGeneration)))return;
 const identity=(id:number,generation:number)=>id===WORLD_PRIMARY_SLOT?generation===0:citizenById(v,id)?.generation===generation;
 if(society.profiles.some(r=>!isCitizenId(r.id)||!identity(r.id,r.generation)||r.lastTick>v.tick)||civic.terms.some(t=>!isCitizenId(t.id)||!identity(t.id,t.generation))||civic.offices.some(o=>o.holder!==null&&(!identity(o.holder,o.generation!)||citizenById(v,o.holder)?.faction!==o.faction)))return;
 society.civic=civic;
 if(worldMemory.minds.some(r=>!identity(r.id,r.generation))||worldMemory.relations.some(r=>!identity(r.a,r.ag)||!identity(r.b,r.bg)||r.tick>v.tick))return;
 const receipts=extension.market.last;if(receipts.some(r=>r.tick>v.tick)||receipts.reduce((n,r)=>n+r.quantity,0)>extension.market.volume||receipts.reduce((n,r)=>n+r.credits,0)>extension.market.credits||new Set(receipts.map(r=>`${r.tick}:${r.good}`)).size!==receipts.length)return;
 const ledger:WorldRetirement[]=[];
 const rows=v.retirementLedger===undefined?[]:v.retirementLedger;
 if(!Array.isArray(rows)||rows.length>WORLD_RETIREMENT_LIMIT||rows.length>v.retirements)return;
 for(let i=0;i<rows.length;i++){
  const a=rows[i];if(!Array.isArray(a)||a.length!==12)return;
  const [sequence,tick,id,generation,faction,work,rounds,wins,fitness,score,parent,parentGeneration]=a;
  if(sequence!==v.retirements-rows.length+i+1||!validRecord(tick,v.tick)||(i>0&&tick<ledger[i-1].tick)||!known(id,generation)||!validRecord(generation,1e9)||(citizenById(v,id)&&generation>=citizenById(v,id)!.generation)||!validRecord(faction,2)||(citizenById(v,id)&&faction!==citizenById(v,id)!.faction)||!validRecord(work,ROLE_COUNT-1)||!validRecord(rounds,1e9)||rounds<3||!validRecord(wins,rounds)||!validRecord(fitness,100)||!validRecord(score,39)||!known(parent,parentGeneration)||parent===id||(citizenById(v,parent)&&citizenById(v,parent)!.faction!==faction)||!validRecord(parentGeneration,1e9)||ledger.some(x=>x.id===id&&x.generation===generation))return;
  ledger.push({sequence,tick,id,generation,faction,work,rounds,wins,fitness,score,parent,parentGeneration});
 }
 const curriculum=restoreWorldCurriculum(v.curriculum,v.tick,life);if(!curriculum)return;
 const cognition=restoreCitizenCognition(v.cognition,life,v.births,v.tick);if(!cognition)return;
 return {...extension,cognition,curriculum,life,ecosystem,retirementLedger:ledger,worldMemory,society,seed:v.seed,tick:v.tick,stage:v.stage,stable:v.stable,trade:v.trade,disputes:v.disputes,event:v.event,retirements:v.retirements,births:v.births,factions:v.factions.map((f:CivFaction)=>({food:f.food,wood:f.wood,wealth:f.wealth,homes:f.homes,knowledge:f.knowledge,relations:f.relations,ore:f.ore,tools:f.tools,goods:f.goods,health:f.health,security:f.security})),citizens:v.citizens.map((a:CivCitizen)=>({id:a.id,faction:a.faction,x:a.x,y:a.y,skill:a.skill,work:a.work,reward:a.reward.slice(),visits:a.visits.slice(),skills:a.skills.slice(),wallet:a.wallet,vehicle:a.vehicle===1?1:0,generation:a.generation,parent:a.parent,arenaRounds:a.arenaRounds,arenaWins:a.arenaWins,arenaFailures:a.arenaFailures,arenaFitness:a.arenaFitness,arenaPolicyScores:a.arenaPolicyScores.slice(),arenaPolicyVisits:a.arenaPolicyVisits.slice(),xp:a.xp,courseRounds:a.courseRounds.slice(),courseScores:a.courseScores.slice(),courseVisits:a.courseVisits.slice()}))};
}
function packCivilization(s:CivilizationState){return {v:6,cg:s.cognition,cars:s.citizens.filter(a=>a.vehicle===1).map(a=>[a.id,a.generation]),curriculum:s.curriculum,life:s.life,eco:s.ecosystem,rl:s.retirementLedger.map(a=>[a.sequence,a.tick,a.id,a.generation,a.faction,a.work,a.rounds,a.wins,a.fitness,a.score,a.parent,a.parentGeneration]),u:s.utilities,m:s.market,wm:packWorldMemory(s.worldMemory),sc:packSociety(s.society),cc:packCivic(s.society.civic),h:[s.seed,s.tick,s.stage,s.stable,s.trade,s.disputes,s.event,s.retirements,s.births],f:s.factions.map(a=>[a.food,a.wood,a.wealth,a.homes,a.knowledge,a.relations,a.ore,a.tools,a.goods,a.health,a.security]),a:s.citizens.map(a=>[a.id,a.faction,a.x,a.y,a.skill,a.work,...a.reward,...a.visits,...a.skills,a.wallet,a.generation,a.parent,a.arenaRounds,a.arenaWins,a.arenaFailures,a.arenaFitness,...a.arenaPolicyScores,...a.arenaPolicyVisits,a.xp,...a.courseRounds,...a.courseScores,...a.courseVisits])};}
function unpackCivilization(v:any):CivilizationState|undefined{
 if(!v||![1,2,3,4,5,6].includes(v.v)||!Array.isArray(v.h)||v.h.length!==(v.v>=3?9:7)||!Array.isArray(v.f)||v.f.length!==3||!v.f.every((a:any)=>Array.isArray(a)&&a.length===(v.v===1?6:11))||!Array.isArray(v.a)||!v.a.every((a:any)=>Array.isArray(a)&&a.length===(v.v===1?14:v.v===2?43:v.v===3?59:60+CITIZEN_COURSES.length+2*COURSE_POLICIES)))return;
 const [seed,tick,stage,stable,trade,disputes,event,retirements=0,births=v.a.length]=v.h;
 if(v.v===1&&v.a.some((a:any)=>!validRecord(a[5],3)||!validRecords(a.slice(6,10),4,100)||!validRecords(a.slice(10,14),4,64)))return;
 const pad=(a:number[])=>[...a,...Array(ROLE_COUNT-a.length).fill(0)];
 const cars=new Set<string>();
 if(v.cars!==undefined){if(!Array.isArray(v.cars)||v.cars.length>v.a.length)return;for(const row of v.cars){if(!Array.isArray(row)||row.length!==2||!Number.isInteger(row[0])||!Number.isInteger(row[1])||!v.a.some((a:number[])=>a[0]===row[0]&&(v.v>=3?a[43]:0)===row[1]))return;const key=row.join(':');if(cars.has(key))return;cars.add(key);}}
 if(v.v>=5&&v.life===undefined||v.v===6&&v.curriculum===undefined)return;
 return restoreCivilization({cognition:v.cg,curriculum:v.v>=6?v.curriculum:undefined,life:v.life,ecosystem:v.eco,retirementLedger:v.rl,worldMemory:v.wm,society:v.sc,civic:v.cc,utilities:v.u,market:v.m,seed,tick,stage,stable,trade,disputes,event,retirements,births,factions:v.f.map(([food,wood,wealth,homes,knowledge,relations,ore,tools,goods,health,security]:number[])=>({food,wood,wealth,homes,knowledge,relations,...(v.v===1?economyDefaults():{ore,tools,goods,health,security})})),citizens:v.a.map((a:number[])=>({id:a[0],faction:a[1],x:a[2],y:a[3],skill:a[4],work:a[5],reward:v.v===1?pad(a.slice(6,10)):a.slice(6,18),visits:v.v===1?pad(a.slice(10,14)):a.slice(18,30),skills:v.v===1?Array.from({length:ROLE_COUNT},(_,i)=>i===a[5]?a[4]:0):a.slice(30,42),wallet:v.v===1?0:a[42],vehicle:cars.has(a[0]+':'+(v.v>=3?a[43]:0))?1:0,generation:v.v>=3?a[43]:0,parent:v.v>=3?a[44]:-1,arenaRounds:v.v>=3?a[45]:0,arenaWins:v.v>=3?a[46]:0,arenaFailures:v.v>=3?a[47]:0,arenaFitness:v.v>=3?a[48]:0,arenaPolicyScores:v.v>=3?a.slice(49,54):Array(5).fill(0),arenaPolicyVisits:v.v>=3?a.slice(54,59):Array(5).fill(0),...(v.v>=4?{xp:a[59],courseRounds:a.slice(60,60+CITIZEN_COURSES.length),courseScores:a.slice(60+CITIZEN_COURSES.length,60+CITIZEN_COURSES.length+COURSE_POLICIES),courseVisits:a.slice(60+CITIZEN_COURSES.length+COURSE_POLICIES)}:courseDefaults())}))});
}

// Checkpoint ownership is document-local; compare-before-write detects observed
// external changes but is not a cross-tab atomic lock. Never grants CORE authority.
let checkpointEraseEpoch=0;
const checkpointOwners=new WeakMap<object,{epoch:number;expected:string|null}>();

/** HTP V1: nine closed educational stations. No arbitrary targets, secrets, key recovery,
 * network calls, execution authority or security-standard claims. Shared bank is local practice only. */
export const HTP_STATIONS=['CLASSICAL SHIFT','TRANSPOSITION','HEX ENCODING','SYMMETRIC LESSON','SHA-256 INTEGRITY','SHA-512 INTEGRITY','MODULAR ARITHMETIC','CODE PARITY','TOY LATTICE'] as const;
const HTP_FIXTURES=[["planet","25bf15195d804e1b8f236636d98132d3bfe9c53fb76f16b9a94bdbfe9387148d","cd0e8d5fe62c6f1843fd5fd5b1d4e50c56980126304c3d39ab33adf903d0532a8a180cbafe660f7667a4cfed5e04e8eb0a86ed4ab900d9821c1934c2fff732ee","1a9baa1bcdcb8bc0a6da29272ebbc0f1d8c34e5a6d24772f991baec04c191772c93f79b6"],["matrix","59fa6a87f8fb09f1f2cd820fce805bdc01cac13d4aa43d77c5e5e08af692d537","bbc391992e3b6f54d018bd588396de02717c8e6cb96507eceb91a2d829f25ca9be7a0346a1b72caf44c8c13c417c033e958293f7d7b775de1538fbe39714326c","e998822b99b9e7620b1717b36d9f6345a8c50043996f334d76af51cb59c890467410351e"],["synapse","9ea26fbd73babf38fbfdaf9fa947a3be352f98d22b6d01e7165c74879435339e","0dd19b00b86a3016feb51216ed5f55ef6ed8211f1d7bd3c8d5a657d7091560f9defdbc2b49852208db23e82d6ca6d59b0cf8108bcb5fa054f33ffa4c120d0740","15e4131986105a6801a70d70c5a1e975b611edcd070c41fab90e01a2327409bc9a3263b8df"],["neon","7903857a0c6a1f299b2aa1a9359c7d7ea02544ea8dd4e9dc9f3f4122f43a18cd","5959fa54b6f0182c217883b2c8ffa4660a24ab1d3b1fd5f6fe4778befacf9837c1780f9ae183480750fcec4e7b0ae7daf7ea4bb3e345328af0a704b46e06e6a7","90f79514017e01b8520c4250fd826d8e5ac9cf3b4c8f19e8b3bccff8128ddf9659f3"],["cipher","3e3c9dbf1fbc55eed33da1469c58bbaa66f3730d80622e1cfb6e13a82e6e8f06","8826f35bbc216e6d894bfbd337b583ea4e27ec30e41b9ce6848b8b476709a564fc76fb32e2a096babdf8b129cda8a180979d2ef1ebecd783ca58c4ed531b3dcd","f3784d88fc11ca9b2049f3f53f2f2abf96e386abf5e023218d40220420f333f3dbe4b3c7"],["orbit","8da0a2e3c8accc0e4ab867cdd0eae244ff1d7620d2665711619d964f813992d0","1f8b8d9afcf1d4e099e94cefbe44879b3d31ef58edc836db8e9e4e8000e1353700fff1e346702e230f5c5c1d89a799a8280a81c66500614c6ec9757ce4622124","ce9925b6c37e01853fc5c39f2f67dc445092cbe636d3838b423bcf70b609632e34b24e"],["logic","f7a85cf3ee0d288ed86fa7177b7fd0e53bbfeb155fc34bf712c0efa31c89725a","91ae9fe4b91dc1eda7e86e827ef708d5292e1fd52723168007946debe02948ee8d1cbe69354c2e0eeb2dfa8f393f4c4aed2c2ac20281c62af47ef1b411e2ebb3","b520be5a75fec4bb939b7f2d62b6116379c56f0e707041c07f688ec78bcc98432214b0"],["prism","506b56562d7abdecfbb905d6a148cd1d096053b8a9737b80dd774d1f306956ba","806fd88bd029afa5759b8e0def0d006237e062d3add14baa9696ca58c7feb6a0d28846077adf03462832bfaca4f45e4ad5c592557e99260e451ed7303eff2276","1ade04ba30a4908120594af403b832a0077c7e6055044f1eef7130b37a5d758291a3f4"],["signal","d5d21bb9eec3b06f5a88c49c496f758d1d7933cf99cd8e4b807dcf2684c23be1","47afda80ad90a5c86ef57c1640bd0a40756cfa378c4f0ab9b3a91c831ff6e51d0ff1c2b6b76931310d37bf5138374e9af905bf73886c3c20d8b29e3b3b65d017","e73a343b102d2a595b07b27b2e48b32e9df967b0bbaafb79f887ca7def0b327aecf6b729"]];
export const HTP_CATALOG=[...HTP_STATIONS,'SHA-384 INTEGRITY','HMAC-SHA256 AUTHENTICATION','AES-GCM TAMPER REJECTION','ECDSA SIGNATURE VALIDATION'] as const;
const HTP_RETAINABLE=[4,5,9,10] as const;
const htpRetainable=(a:number)=>HTP_RETAINABLE.some(x=>x===a);
const HTP_PUBLIC_KEY='SM-HTP-PUBLIC-LAB-KEY';
// These fixed fixtures are public integrity exercises, not password targets.
const HTP_EXTRA_FIXTURES=[["5c8adb6937c1ce4b0e02c5b9a3ab6720be375d85301cc28b5518cf4c711373014ee4adf48261f06948b4ffb5cecb0605","9ef7461121535a2600b2205fb6978e0f7337490ff60c1d0672f62f1ce9c80e5f"],["fc6ed9eecbf2f85bcc874916b64be28a9643dee72299da4777b175840961f2d022eeff3f67963e576812ce5ea3f011fa","343b56695865a4ad0c5970768191d912e00430a4b3eb54a5e2cdbf6b405404c5"],["87ee622e2b889eb6f24ede4689cd11dab5afd966f79d5956ddda7f4420e598d33630e9055089dbff29bb2e4a2be4e281","ab0a8c7a27320487610c1fca64c4fb14bb0c2e939f0b9d24ba0d74f7d42094be"],["403e5dd728c2044a5a785bcbab982f3a4ed97e457b18f9d65e83f254733f028edc7684efe7dbc410f558d3a01dc72c09","abf5059a2bd0d904512cb1df21fdc682debfaee3315938f9aef9fd8d3f7636da"],["deb10124b0c215f5ce8a7c0cd9512fbcb0dfe22573386256d6d81197ab38f9509393692c574489f99d01fbb1285f3127","8a04cc28b8b58daee31c5398b99706980b35d9f317ba838717ffc7f094f0fd83"],["bc5833ada8bfd2cbcd92c9eb8e32f3be47a57e1c1aed7e08c208128d90b218d827651d3ab5fa7dd8d56516ca2728de39","6e2612923aee2a1d5f29bdb76a09f6ab42ae232bf96b24e6e90cee7564a58a6e"],["e2c141f398c98172121be80a846dbf7bec25e9f5786f1bccc0ed29ebb60f800bb4657a363af29628df3077bee0e95489","9bafdc0fa6fef98578e1d0ed0fd4d0f31aca226e9dfb4df9d632dd963892aeb4"],["3741642cbe5ed2e9958cb3027dbe7f1a12d19096dbdbb1a089afa52280cd76f08c24c40f140c604fa859856f7736ba7b","1f5bad1c5eee4bd208d16978d60f6ba45d32adcdb40202f8bdd96d446d165fe2"],["ab44977d24b48ecc35a65d5f78982301aedcf42a428cc8979c6420ece991c9e526a24b666b37a67e3ece2e748ce88b0b","7d305d8d378e11634d70c2b6df3b7d0a9f037c1f0dfe0d0a71d6f62461c19579"]];
type HtpPhase=0|1|2|3|4;
type HtpSlot={round:number;phase:HtpPhase;attempts:number;solved:number;algorithm?:number;next?:number};
type HtpStaff={id:number;generation:number};
type HtpReceipt={station:number;round:number;staff:HtpStaff|null;algorithm?:number;proof?:string};
type HtpProof={algorithm:number;fixture:number;proof:string};
export type HtpState={enabled:boolean;cursor:number;revision:number;slots:HtpSlot[];staff:(HtpStaff|null)[];history:HtpReceipt[];evidence?:HtpProof[]};
export function createHtpState():HtpState{return {enabled:false,cursor:0,revision:0,staff:Array(9).fill(null),history:[],evidence:[],slots:HTP_STATIONS.map((_,i)=>({round:0,phase:0,attempts:0,solved:0,algorithm:i}))};}
function restoreHtpState(raw:unknown):HtpState|undefined{
 const r=raw as HtpState;if(!r||typeof r.enabled!=='boolean'||!validRecord(r.cursor,8)||!validRecord(r.revision,1e9)||!Array.isArray(r.slots)||r.slots.length!==9)return;
 const staff=(v:unknown):v is HtpStaff=>!!v&&typeof v==='object'&&isCitizenId((v as HtpStaff).id)&&validRecord((v as HtpStaff).generation,1e9);
 if(!Array.isArray(r.staff)||r.staff.length!==9||!r.staff.every(a=>a===null||staff(a))||!Array.isArray(r.history)||r.history.length>18||!r.history.every(h=>h&&validRecord(h.station,8)&&validRecord(h.round,1e8)&&(h.staff===null||staff(h.staff))&&h.round<r.slots[h.station]?.solved&&(h.algorithm===undefined||validRecord(h.algorithm,HTP_CATALOG.length-1))&&(h.proof===undefined||(h.algorithm!==undefined&&htpRetainable(h.algorithm)&&typeof h.proof==='string'&&/^[0-9a-f]{64,128}$/.test(h.proof)))))return;
 if(!r.slots.every(s=>s&&validRecord(s.round,1e8)&&validRecord(s.phase,4)&&validRecord(s.attempts,1e9)&&validRecord(s.solved,1e8)&&s.solved===s.round+(s.phase===3?1:0)&&s.attempts>=s.solved&&(s.algorithm===undefined||validRecord(s.algorithm,HTP_CATALOG.length-1))&&(s.next===undefined||validRecord(s.next,HTP_CATALOG.length-1))))return;
 const proofValid=(p:HtpProof)=>p&&validRecord(p.algorithm,HTP_CATALOG.length-1)&&htpRetainable(p.algorithm)&&validRecord(p.fixture,8)&&typeof p.proof==='string'&&p.proof===htpChallenge(p.algorithm,p.fixture).expected;
 const prior=r.evidence??r.history.filter(h=>h.algorithm!==undefined&&h.proof!==undefined).map(h=>({algorithm:h.algorithm!,fixture:h.round%9,proof:h.proof!}));
 if(!Array.isArray(prior)||prior.length>36||!prior.every(proofValid))return;
 const evidence=[...new Map(prior.map(p=>[`${p.algorithm}:${p.fixture}`,{algorithm:p.algorithm,fixture:p.fixture,proof:p.proof}])).values()];
 if(r.evidence!==undefined&&evidence.length!==prior.length)return;
 // In-flight WebCrypto results are not checkpointed. Resume the same challenge, never the next one.
 return {enabled:r.enabled,cursor:r.cursor,revision:r.revision,evidence,staff:r.staff.map(a=>a?{...a}:null),history:r.history.map(h=>({...h,staff:h.staff?{...h.staff}:null})),slots:r.slots.map((s,i)=>({...s,algorithm:s.algorithm??i,phase:s.phase===2?1:s.phase}))};
}
const htpHex=(v:Uint8Array)=>Array.from(v,x=>x.toString(16).padStart(2,'0')).join('');
export function htpChallenge(slot:number,round:number){
 if(!validRecord(slot,HTP_CATALOG.length-1)||!validRecord(round,1e8))throw Error('Invalid closed lesson');
 const f=HTP_FIXTURES[round%HTP_FIXTURES.length],word=f[0],k=1+round%25,nums=Array.from(word,c=>c.charCodeAt(0)),shift=(s:string,n:number)=>Array.from(s,c=>String.fromCharCode(97+(c.charCodeAt(0)-97+n+26)%26)).join('');
 switch(slot){
 case 0:{const cipher=shift(word,k);return {display:`${cipher.toUpperCase()} · shift ${k} supplied`,expected:word,solve:async()=>shift(cipher,-k)};}
 case 1:{const cipher=Array.from(word).reverse().join('');return {display:`${cipher} · public reversal`,expected:word,solve:async()=>Array.from(cipher).reverse().join('')};}
 case 2:{const cipher=htpHex(new Uint8Array(nums));return {display:cipher,expected:word,solve:async()=>new TextDecoder().decode(new Uint8Array(cipher.match(/../g)!.map(v=>parseInt(v,16))))};}
 case 3:{if(round%2===1){const iv=new Uint8Array(12);iv[11]=round%HTP_FIXTURES.length;return {display:`AES-GCM PUBLIC TEST VECTOR · ${f[3].slice(0,16)}`,expected:'SM-HTP-LESSON:'+word,solve:async()=>{if(!globalThis.crypto?.subtle)throw Error('WebCrypto unavailable');const key=await crypto.subtle.importKey('raw',Uint8Array.from({length:16},(_,j)=>j),'AES-GCM',false,['decrypt']);return new TextDecoder().decode(await crypto.subtle.decrypt({name:'AES-GCM',iv},key,Uint8Array.from(f[3].match(/../g)!,v=>parseInt(v,16))));}};}
 const cipher=nums.map(n=>n^k);return {display:`${htpHex(new Uint8Array(cipher))} · public mask ${k}`,expected:word,solve:async()=>String.fromCharCode(...cipher.map(n=>n^k))};}
 case 4:case 5:{const algo=slot===4?'SHA-256':'SHA-512';return {display:`SM-HTP-LESSON:${word} · ${f[slot-3].slice(0,14)}`,expected:f[slot-3],solve:async()=>{if(!globalThis.crypto?.subtle)throw Error('WebCrypto unavailable');return htpHex(new Uint8Array(await crypto.subtle.digest(algo,new TextEncoder().encode('SM-HTP-LESSON:'+word))));}};}
 case 6:{const a=3+round%13,b=7+round%17;return {display:`(${a} × ${b}) mod 17`,expected:String((a*b)%17),solve:async()=>{let sum=0;for(let j=0;j<b;j++)sum=(sum+a)%17;return String(sum);}};}
 case 7:{const bits=nums.flatMap(n=>Array.from({length:7},(_,i)=>(n>>i)&1));return {display:`${bits.slice(0,14).join('')}… · even parity`,expected:String(bits.reduce((a,b)=>a+b,0)%2),solve:async()=>String(bits.reduce((a,b)=>a^b,0))};}
 case 9:case 10:{const message='SM-HTP-LESSON:'+word,expected=HTP_EXTRA_FIXTURES[round%9][slot-9];return {display:`${slot===9?'SHA-384':'HMAC-SHA256'} PUBLIC FIXTURE · ${expected.slice(0,16)}`,expected,solve:async()=>{if(!globalThis.crypto?.subtle)throw Error('WebCrypto unavailable');const bytes=new TextEncoder().encode(message);if(slot===9)return htpHex(new Uint8Array(await crypto.subtle.digest('SHA-384',bytes)));const key=await crypto.subtle.importKey('raw',new TextEncoder().encode(HTP_PUBLIC_KEY),{name:'HMAC',hash:'SHA-256'},false,['sign']);return htpHex(new Uint8Array(await crypto.subtle.sign('HMAC',key,bytes)));}};}
 case 11:{return {display:'AES-GCM · reject altered public test vector',expected:'rejected',solve:async()=>{if(!globalThis.crypto?.subtle)throw Error('WebCrypto unavailable');const iv=new Uint8Array(12);iv[11]=round%HTP_FIXTURES.length;const key=await crypto.subtle.importKey('raw',Uint8Array.from({length:16},(_,j)=>j),'AES-GCM',false,['decrypt']);const ciphertext=Uint8Array.from(f[3].match(/../g)!,v=>parseInt(v,16));const clear=await crypto.subtle.decrypt({name:'AES-GCM',iv},key,ciphertext);if(new TextDecoder().decode(clear)!=='SM-HTP-LESSON:'+word)return 'invalid fixture';ciphertext[ciphertext.length-1]^=1;try{await crypto.subtle.decrypt({name:'AES-GCM',iv},key,ciphertext);}catch(e){if(e instanceof DOMException&&e.name==='OperationError')return 'rejected';throw e;}return 'accepted';}};}
 case 12:{return {display:'ECDSA P-256 · disposable key / altered message',expected:'verified and rejected',solve:async()=>{if(!globalThis.crypto?.subtle)throw Error('WebCrypto unavailable');const key=await crypto.subtle.generateKey({name:'ECDSA',namedCurve:'P-256'},false,['sign','verify']);const msg=new TextEncoder().encode('SM-HTP-LESSON:'+word),signature=await crypto.subtle.sign({name:'ECDSA',hash:'SHA-256'},key.privateKey,msg);const good=await crypto.subtle.verify({name:'ECDSA',hash:'SHA-256'},key.publicKey,signature,msg);msg[0]^=1;const bad=await crypto.subtle.verify({name:'ECDSA',hash:'SHA-256'},key.publicKey,signature,msg);return good&&!bad?'verified and rejected':'failed';}};}
 default:{const x=1+round%11,y=2+round%7,a=2*x+y,b=x+3*y;return {display:`[2 1;1 3] × [${x},${y}]`,expected:`${a},${b}`,solve:async()=>[x+x+y,x+y+y+y].join(',')};}
 }
}
const htpInFlight=new WeakMap<HtpState,Set<number>>();
const htpResults=new WeakMap<HtpState,Map<number,{round:number;value:string|null}>>();
export function stepHtp(s:HtpState,roster?:readonly CivCitizen[]){
 if(!s.enabled)return;const i=s.cursor;s.cursor=(i+1)%9;const q=s.slots[i];
 if(q.phase===4||q.round>=1e8-1)return;const mark=()=>{s.revision=Math.min(1e9,s.revision+1);};
 if(q.phase===3){const current=q.algorithm??i;let next=q.next;if(next===undefined){const choice=Math.floor(Math.random()*(HTP_CATALOG.length-1));next=choice>=current?choice+1:choice;}q.algorithm=next;delete q.next;q.round++;q.phase=0;mark();return;}
 if(q.phase===0){q.phase=1;mark();return;}
 let pending=htpInFlight.get(s);if(!pending){pending=new Set();htpInFlight.set(s,pending);}
 let results=htpResults.get(s);if(!results){results=new Map();htpResults.set(s,results);}
 const algorithm=q.algorithm??i,fixture=htpChallenge(algorithm,q.round);
 if(q.phase===1){if(pending.has(i))return;q.phase=2;q.attempts=Math.min(1e9,q.attempts+1);mark();pending.add(i);const round=q.round;
  void fixture.solve().then(value=>results!.set(i,{round,value}),()=>results!.set(i,{round,value:null})).finally(()=>pending!.delete(i));return;}
 const result=results.get(i);if(!result||result.round!==q.round)return;results.delete(i);
 if(result.value!==null&&result.value===fixture.expected){q.phase=3;q.solved++;const a=s.staff[i];const staff=a&&roster?.some(x=>x.id===a.id&&x.generation===a.generation)?{...a}:null;s.history.push({station:i,round:q.round,staff,algorithm,...(htpRetainable(algorithm)?{proof:result.value}: {})});if(s.history.length>18)s.history.shift();if(htpRetainable(algorithm)){const p={algorithm,fixture:q.round%9,proof:result.value};const corpus=s.evidence??(s.evidence=[]);if(!corpus.some(v=>v.algorithm===p.algorithm&&v.fixture===p.fixture)&&corpus.length<36)corpus.push(p);}}else q.phase=4; // retain unsolved fixture indefinitely
 mark();
}
/** Retry retains the exact same lesson. No automatic reset or false solution. */
export function retryBlockedHtp():number{const s=(latestLearningBank??getRetainedThemeLearning())?.htp;if(!s?.enabled)return 0;let n=0;for(const q of s.slots)if(q.phase===4){q.phase=1;n++;}if(n)s.revision=Math.min(1e9,s.revision+1);return n;}
export function htpSummary(s?:HtpState){return {enabled:s?.enabled===true,solved:s?.slots.reduce((n,q)=>n+q.solved,0)??0,attempts:s?.slots.reduce((n,q)=>n+q.attempts,0)??0,blocked:s?.slots.filter(q=>q.phase===4).length??0,revision:s?.revision??0,eligible:s?.evidence?.length??0};}
export function getHtpSnapshot(){const state=(latestLearningBank??getRetainedThemeLearning())?.htp;return {summary:htpSummary(state),history:(state?.history??[]).map(h=>({...h,staff:h.staff?{...h.staff}:null})),slots:(state?.slots??createHtpState().slots).map((q,i)=>({...q,station:i,algorithm:q.algorithm??i,name:HTP_CATALOG[q.algorithm??i],display:htpChallenge(q.algorithm??i,q.round).display,staff:state?.staff[i]?{...state.staff[i]!}:null}))};}
/** Queue changes only after the active assignment has verified. No skip/reset. */
export function queueHtpAlgorithm(station:number,next:number|null):boolean{const s=(latestLearningBank??getRetainedThemeLearning())?.htp;if(!s?.enabled||!validRecord(station,8)||(next!==null&&!validRecord(next,HTP_CATALOG.length-1)))return false;const q=s.slots[station];if(next===null)delete q.next;else q.next=next;s.revision=Math.min(1e9,s.revision+1);return true;}
const htpRetainedKeys=new Set<string>();
export function useVerifiedHtpCoverage(records:unknown):boolean{if(!Array.isArray(records)||records.length>36)return false;const keys=new Set<string>();for(const r of records){if(!r||r.scope!=='public_integrity_fixture_only'||r.execution_authority!==false||!validRecord(r.algorithm,HTP_CATALOG.length-1)||!htpRetainable(r.algorithm)||!validRecord(r.fixture,8)||r.proof!==htpChallenge(r.algorithm,r.fixture).expected)return false;keys.add(`${r.algorithm}:${r.fixture}`);}if(keys.size!==records.length)return false;htpRetainedKeys.clear();keys.forEach(k=>htpRetainedKeys.add(k));return true;}
export function buildHtpEvidenceCandidate(storage?:SceneStorage){const s=(latestLearningBank??getRetainedThemeLearning()??(storage?loadThemeLearning(storage):undefined))?.htp;if(!s)return;const records=s.evidence??[];const unique=records.filter(r=>!htpRetainedKeys.has(`${r.algorithm}:${r.fixture}`)).slice(0,9);if(!unique.length)return;return {summary:{game:'HACK THE PLANET',rounds:Math.min(1e9,s.slots.reduce((n,q)=>n+q.attempts,0)),clears:Math.min(1e9,s.slots.reduce((n,q)=>n+q.solved,0)),best:unique.length,level:1},actions:unique.map(r=>({...r})),consent:true};}
export function assignHtpResearcher(context:number,id:number,generation:number){const s=memoryOwner(context),lab=latestLearningBank?.htp;if(!s||!lab?.enabled||!s.citizens.some(a=>a.id===id&&a.generation===generation&&a.work===3))return false;
 const current=lab.staff.findIndex(a=>a?.id===id&&a.generation===generation);if(current>=0)return true;
 const free=lab.staff.findIndex(a=>!a||!s.citizens.some(x=>x.id===a.id&&x.generation===a.generation));if(free<0)return false;lab.staff[free]={id,generation};lab.revision=Math.min(1e9,lab.revision+1);return true;}

const HTP_INITIAL_SLOTS=createHtpState().slots;
const HTP_STATUS=['INITIALIZED','ANALYSIS','VERIFYING','VERIFIED','RETAINED / BLOCKED'];
export const HTP_COLORS=['#536dff','#00e5ff','#d965ff','#ffd34f','#ff365b'];
const HTP_SHAPES=['cube','prism','hex-prism','ring','grid','cylinder','tetra','octa','lattice'] as const;
type HtpShape=typeof HTP_SHAPES[number];
const htpWrap=(text:string,max:number)=>text.length<=max?text:`${text.slice(0,Math.max(0,max-1))}…`;
function htpDirection(seed:number){const ax=.22+Math.abs(Math.sin(seed*.73))*.95,ay=.18+Math.abs(Math.cos(seed*.51))*.85,az=.16+Math.abs(Math.sin(seed*.37+1.1))*.75;return [(seed%2?-1:1)*ax,(seed%3===1?-1:1)*ay,(seed%5<2?-1:1)*az] as const;}
function htpSpin(t:number,slot:number,round:number){const [ax,ay,az]=htpDirection(slot*17+round*13+7);return {x:t*ax+slot*.18,y:t*ay+round*.04,z:t*az-slot*.11};}
function htpMenu(slot:number,q:HtpSlot){const a=q.algorithm??slot;return [`FILE ▸ ${HTP_CATALOG[a]}`,`MODE ▸ ${a===11||a===12?'TAMPER TEST':htpRetainable(a)?'INTEGRITY':'CLOSED LAB'}`,`NEXT ▸ ${q.next===undefined?'RANDOM AFTER VERIFY':HTP_CATALOG[q.next]}`] as const;}
function htpShape(slot:number,round:number):HtpShape{return HTP_SHAPES[(slot+round)%HTP_SHAPES.length]!;}
function htpWire(c:Ctx,pts:readonly (readonly [number,number,number])[],edges:readonly (readonly [number,number])[],spin:{x:number;y:number;z:number},cx:number,cy:number,scale:number,color:string,alpha:number){
 const sx=Math.sin(spin.x),cxr=Math.cos(spin.x),sy=Math.sin(spin.y),cyr=Math.cos(spin.y),sz=Math.sin(spin.z),czr=Math.cos(spin.z);
 const project=(p:readonly [number,number,number])=>{let [x,y,z]=p;x+=Math.sin((spin.x+spin.y)*.35)*.03;const y1=y*cxr-z*sx,z1=y*sx+z*cxr,x2=x*cyr+z1*sy,z2=-x*sy+z1*cyr,x3=x2*czr-y1*sz,y3=x2*sz+y1*czr,perspective=1.9/(3.1+z2);return [cx+x3*scale*perspective,cy+y3*scale*perspective] as const;};
 const projected=pts.map(project);c.save();c.strokeStyle=color;c.globalAlpha=alpha;c.lineWidth=1;c.beginPath();for(const [a,b] of edges){c.moveTo(...projected[a]!);c.lineTo(...projected[b]!);}c.stroke();c.restore();
}
function htpDrawShape(c:Ctx,shape:HtpShape,spin:{x:number;y:number;z:number},cx:number,cy:number,size:number,color:string,alpha:number,detail:number){
 switch(shape){
  case 'cube':{const pts:[number,number,number][]=Array.from({length:8},(_,i)=>[(i&1)?1:-1,(i&2)?1:-1,(i&4)?1:-1]);const edges:[number,number][]=[[0,1],[0,2],[0,4],[1,3],[1,5],[2,3],[2,6],[3,7],[4,5],[4,6],[5,7],[6,7]];htpWire(c,pts,edges,spin,cx,cy,size*.9,color,alpha);break;}
  case 'prism':{const pts:[number,number,number][]=[[-1,-1,-.6],[1,-1,-.6],[1,1,-.6],[-1,1,-.6],[-.5,-1,.8],[1.2,-1,.8],[1.2,1,.8],[-.5,1,.8]];const edges:[number,number][]=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];htpWire(c,pts,edges,spin,cx,cy,size*.92,color,alpha);break;}
  case 'hex-prism':{const ring=(z:number)=>Array.from({length:6},(_,i)=>{const a=i*Math.PI/3+Math.PI/6;return [Math.cos(a),Math.sin(a),z] as [number,number,number];});const pts=[...ring(-.7),...ring(.7)];const edges:[number,number][]=[];for(let i=0;i<6;i++){edges.push([i,(i+1)%6],[i+6,((i+1)%6)+6],[i,i+6]);}htpWire(c,pts,edges,spin,cx,cy,size*.84,color,alpha);break;}
  case 'ring':{const major=detail===1?10:16,minor=detail===1?5:8,pts:[number,number,number][]=[],edges:[number,number][]=[];for(let i=0;i<major;i++)for(let j=0;j<minor;j++){const a=i*TAU/major,b=j*TAU/minor,r=.78+.27*Math.cos(b);pts.push([r*Math.cos(a),.27*Math.sin(b),r*Math.sin(a)]);edges.push([i*minor+j,((i+1)%major)*minor+j],[i*minor+j,i*minor+(j+1)%minor]);}htpWire(c,pts,edges,spin,cx,cy,size,color,alpha);break;}
  case 'grid':{const n=detail===1?5:8,pts:[number,number,number][]=[],edges:[number,number][]=[];for(let z=0;z<n;z++)for(let x=0;x<n;x++){const u=(x/(n-1)-.5)*2,v=(z/(n-1)-.5)*2,i=z*n+x;pts.push([u,.35*Math.sin(3*u+spin.x)*Math.cos(3*v),v]);if(x+1<n)edges.push([i,i+1]);if(z+1<n)edges.push([i,i+n]);}htpWire(c,pts,edges,spin,cx,cy,size*.86,color,alpha);break;}
  case 'cylinder':{const steps=detail<=1?8:12;const top:[number,number,number][]=[],bottom:[number,number,number][]=[];for(let i=0;i<steps;i++){const a=i*Math.PI*2/steps;top.push([Math.cos(a),-.95,Math.sin(a)]);bottom.push([Math.cos(a),.95,Math.sin(a)]);}const pts=[...top,...bottom],edges:[number,number][]=[];for(let i=0;i<steps;i++){edges.push([i,(i+1)%steps],[i+steps,((i+1)%steps)+steps],[i,i+steps]);}htpWire(c,pts,edges,spin,cx,cy,size*.82,color,alpha);break;}
  case 'tetra':{const pts:[number,number,number][]=[[0,-1.2,0],[1,1,.9],[-1,1,.9],[0,1,-1.1]];const edges:[number,number][]=[[0,1],[0,2],[0,3],[1,2],[2,3],[3,1]];htpWire(c,pts,edges,spin,cx,cy,size*.95,color,alpha);break;}
  case 'octa':{const pts:[number,number,number][]=[[0,-1.2,0],[1,0,0],[0,0,1.05],[-1,0,0],[0,0,-1.05],[0,1.2,0]];const edges:[number,number][]=[[0,1],[0,2],[0,3],[0,4],[5,1],[5,2],[5,3],[5,4],[1,2],[2,3],[3,4],[4,1]];htpWire(c,pts,edges,spin,cx,cy,size*.9,color,alpha);break;}
  default:{const cols=detail<=1?3:4,rows=detail<=1?3:4,pts:[number,number,number][]=[];for(let z=0;z<rows;z++)for(let x=0;x<cols;x++)pts.push([(x-(cols-1)/2)*.8,Math.sin((x+z+spin.x)*.8)*.15,(z-(rows-1)/2)*.8]);const edges:[number,number][]=[];for(let z=0;z<rows;z++)for(let x=0;x<cols;x++){const idx=z*cols+x;if(x+1<cols)edges.push([idx,idx+1]);if(z+1<rows)edges.push([idx,idx+cols]);if(x+1<cols&&z+1<rows)edges.push([idx,idx+cols+1]);}htpWire(c,pts,edges,spin,cx,cy,size*.72,color,alpha);break;}
 }
}
function drawHtp(c:Ctx,w:number,h:number,t:number,intensity:SceneIntensity,s?:HtpState){
 c.fillStyle='#07031a';c.fillRect(0,0,w,h);const gap=Math.max(2,Math.min(w,h)*.009),pw=(w-gap*4)/3,ph=(h-gap*4)/3;
 const fs=Math.max(6,Math.min(14,pw/24,ph/12)),small=Math.max(6,fs-2),slots=s?.slots??HTP_INITIAL_SLOTS,detail=intensity==='low'?1:intensity==='medium'?2:3;
 for(let i=0;i<9;i++){const q=slots[i],x=gap+(i%3)*(pw+gap),y=gap+Math.floor(i/3)*(ph+gap),color=HTP_COLORS[q.phase],cx=x+pw*.52,cy=y+ph*.5;
  c.save();c.beginPath();c.rect(x,y,pw,ph);c.clip();const grad=c.createRadialGradient(cx,cy,1,cx,cy,Math.max(2,pw*.78));grad.addColorStop(0,'#241048');grad.addColorStop(.5,'#12062c');grad.addColorStop(1,'#07041a');c.fillStyle=grad;c.fillRect(x,y,pw,ph);c.strokeStyle=color;c.lineWidth=1;c.strokeRect(x+.5,y+.5,pw-1,ph-1);
  c.globalAlpha=.08;c.strokeStyle=color;for(let gy=0;gy<5;gy++)line(c,x+8,y+ph*(.28+gy*.11),x+pw-8,y+ph*(.28+gy*.11));for(let gx=0;gx<6;gx++)line(c,x+pw*(.18+gx*.12),y+ph*.24,x+pw*(.18+gx*.12),y+ph*.86);c.globalAlpha=1;
  const spin=htpSpin(t,i,q.round),shape=htpShape(i,q.round),copies=intensity==='low'?1:(detail===2?2:3),size=Math.min(pw,ph)*.22;
  for(let layer=0;layer<copies;layer++){const drift=(layer-(copies-1)/2)*Math.min(pw,ph)*.055,alpha=.62-layer*.16,offsetSpin={x:spin.x+layer*.21,y:spin.y-layer*.17,z:spin.z+layer*.11};htpDrawShape(c,shape,offsetSpin,cx+drift,cy+Math.sin(t*.4+i+layer)*ph*.02,size*(1-layer*.08),color,alpha,detail);} 
  const menu=htpMenu(i,q),challenge=htpChallenge(q.algorithm??i,q.round).display;
  c.fillStyle=color;c.font=`bold ${fs}px monospace`;c.textBaseline='top';c.textAlign='left';c.fillText(`${i+1} ${HTP_CATALOG[q.algorithm??i]}`,x+4,y+4,pw-8);
  c.font=`${Math.max(6,fs-1)}px monospace`;c.fillText(htpWrap(challenge,Math.max(18,Math.floor(pw/9))),x+4,y+fs+6,pw-8);
  c.font=`${small}px monospace`;c.globalAlpha=.85;for(let m=0;m<menu.length;m++)c.fillText(menu[m],x+4,y+ph-2*fs-10-(menu.length-m)*small,pw*.54);
  c.globalAlpha=.75;c.fillStyle='#93f3ff';c.textAlign='right';c.fillText(shape.toUpperCase(),x+pw-6,y+5,pw*.35);c.fillText(`PATH ${q.round%HTP_FIXTURES.length+1}`,x+pw-6,y+5+small+2,pw*.35);
  c.globalAlpha=1;c.fillStyle=color;c.textAlign='left';c.fillText(s?.enabled?HTP_STATUS[q.phase]:'LEARNING OFF',x+4,y+ph-2*fs-6,pw-8);c.fillText(`ROUND ${q.round+1} · VERIFIED ${q.solved}`,x+4,y+ph-fs-3,pw-8);c.restore();
 }
}


export type WorldPortalMethod='avatar'|'dragon'|'plants'|'leviathan';
type PortalReceipt={sequence:number;id:number;generation:number;method:WorldPortalMethod;tick:number;state:'queued'|'admitted'|'stale'};
type PortalState={revision:number;sequence:number;records:PortalReceipt[]};
const createPortalState=():PortalState=>({revision:0,sequence:0,records:[]});
const portalMethod=(m:unknown):m is WorldPortalMethod=>m==='avatar'||m==='dragon'||m==='plants'||m==='leviathan';
function restorePortalState(raw:unknown):PortalState|undefined{const p=raw as PortalState;if(!p||!validRecord(p.revision,1e9)||!validRecord(p.sequence,1e9)||!Array.isArray(p.records)||p.records.length>32||!p.records.every((r,i)=>r&&validRecord(r.sequence,p.sequence)&&r.sequence>0&&(i===0||r.sequence>p.records[i-1].sequence)&&isCitizenId(r.id)&&validRecord(r.generation,1e9)&&portalMethod(r.method)&&validRecord(r.tick,1e9)&&['queued','admitted','stale'].includes(r.state)))return;
 const active=p.records.filter(r=>r.state==='queued');if(new Set(active.map(r=>`${r.id}:${r.generation}`)).size!==active.length)return;return {revision:p.revision,sequence:p.sequence,records:p.records.map(r=>({...r}))};}
export function getWorldTronTransfers(){return (latestLearningBank?.portal.records??[]).map(r=>({...r}));}
export function canDispatchWorldTron(context:number,id:number,generation:number){const s=memoryOwner(context),p=latestLearningBank?.portal;return !!s&&!!p&&isCitizenId(id)&&validRecord(generation,1e9)&&s.citizens.some(a=>a.id===id&&a.generation===generation)&&!p.records.some(r=>r.id===id&&r.generation===generation&&r.state==='queued')&&p.sequence<1e9&&(p.records.length<32||p.records.some(r=>r.state!=='queued'));}
/** Explicitly selected virtual citizen only; caller completes the visual transfer first. No CORE agent actions. */
export function queueWorldTronTransfer(context:number,id:number,generation:number,method:WorldPortalMethod){const s=memoryOwner(context),p=latestLearningBank?.portal;if(!s||!p||!portalMethod(method)||!canDispatchWorldTron(context,id,generation))return false;
 if(p.records.length>=32){const old=p.records.findIndex(r=>r.state!=='queued');if(old<0)return false;p.records.splice(old,1);}
 p.records.push({sequence:++p.sequence,id,generation,method,tick:s.tick,state:'queued'});p.revision=Math.min(1e9,p.revision+1);return true;}
function admitPortalCitizens(p:PortalState,roster:readonly CivCitizen[],limit:number){const selected:CivCitizen[]=[];for(const r of p.records){if(r.state!=='queued')continue;const a=roster.find(c=>c.id===r.id&&c.generation===r.generation);if(!a){r.state='stale';p.revision=Math.min(1e9,p.revision+1);continue;}if(selected.length>=limit||selected.some(c=>c.id===a.id))continue;selected.push(a);r.state='admitted';p.revision=Math.min(1e9,p.revision+1);}return selected;}

export function createThemeLearningSession(){
  const riders=Array.from({length:8},()=>createSceneBandit(TRON_POLICIES.length));
  const pilot=Array.from({length:3},()=>createSceneBandit(3));
  const pilotSpatial=Array.from({length:9},()=>createSceneBandit(9));
  const ticTacToe=createTicTacToeLearner();
  const checkers=Array.from({length:2},()=>createSceneBandit(4));
  const pairs=()=>Array.from({length:2},()=>createSceneBandit(4));
  const session={htp:createHtpState(),portal:createPortalState(),languageBanks:LANGUAGE_GAME_NAMES.map(()=>createSceneBandit(3)),languageRecords:LANGUAGE_GAME_NAMES.map(r11Record),ocr:createOcrLearner(),vocabulary:Array<number>(WORD_FIXTURES.length).fill(0),r11Banks:R11_GAME_NAMES.map(()=>createSceneBandit(3)),r11Records:R11_GAME_NAMES.map(r11Record),civilization:createCivilization(),riders,pilot,pilotSpatial,ticTacToe,checkers,gridBugs:Array.from({length:5},()=>createSceneBandit(4)),chess:pairs(),draughts:pairs(),backgammon:pairs(),poker:pairs(),maze:createSceneBandit(6),digest:createSceneBandit(3),pong:pairs(),pacman:createSceneBandit(4),pattern:createSceneBandit(4),space:createSceneBandit(4),blackjack:createSceneBandit(4),baccarat:createSceneBandit(3),holdem:pairs(),weather:createSceneBandit(4),creative:createSceneBandit(4),cube:createSceneBandit(1),sudoku:createSceneBandit(3),tetris:createSceneBandit(4),spatialChess:pairs(),go:pairs(),mahjong:createSceneBandit(4),tetrisProgress:{bestLevel:0,bestLines:0,bestScore:0,byStart:Array<number>(101).fill(0)},pacProgress:{bestScore:0,byLevel:Array<number>(8).fill(0)},cubeProgress:{solved:0,bestComplexity:0},sudokuProgress:{solved:0,bestComplexity:0}};
  checkpointOwners.set(session,{epoch:checkpointEraseEpoch,expected:null});
  return session;
}
export type ThemeLearningSession=ReturnType<typeof createThemeLearningSession>;
/** One exercise at a time; private citizen policies, actual terminal game rewards.
 * No live agent credentials, commands, or firewall authority. */
export function createCitizenAcademy(s:CivilizationState,seed:number){
 type Exercise={step:()=>unknown;readonly ended:boolean};
 type Active={slot:number;generation:number;course:number;offset:number;game:Exercise;policyBank:ReturnType<typeof createSceneBandit>;reward: number|undefined;steps:number};
 let active:Active|undefined,cursor=0;
 function start(){
  if(!s.citizens.length)return;
  const total=(a:CivCitizen)=>a.courseRounds.reduce((n,v)=>n+v,0);const ordered=s.citizens.slice(cursor).concat(s.citizens.slice(0,cursor));const a=ordered.reduce((best,x)=>total(x)<total(best)?x:best);cursor=(s.citizens.indexOf(a)+1)%s.citizens.length;
  const course=a.courseRounds.indexOf(Math.min(...a.courseRounds)),size=COURSE_SIZES[course],offset=COURSE_SIZES.slice(0,course).reduce((x,y)=>x+y,0);
  const policyBank=createSceneBandit(size);
  const counts=a.courseVisits.slice(offset,offset+size),means=a.courseScores.slice(offset,offset+size).map(v=>v/50-1);
  if(!policyBank.restore({counts,means,observations:a.courseRounds[course]}))return;
  const state={slot:a.id,generation:a.generation,course,offset,policyBank,reward:undefined,steps:0} as Omit<Active,'game'>;
  const observe=policyBank.observe;policyBank.observe=(policy,reward)=>{if(Number.isInteger(policy)&&policy>=0&&policy<size&&Number.isFinite(reward)){observe(policy,reward);state.reward=Math.max(-1,Math.min(1,reward));}};
  const fixture=(seed^Math.imul(a.id+1,0x85ebca6b)^Math.imul(a.generation+1,0xc2b2ae35)^Math.imul(a.courseRounds[course]+1,0x9e3779b9)^course)>>>0;
  const game=course===0?createPacGame(fixture,policyBank):course===1?createFalkenMaze(fixture,policyBank):createR11Game(CITIZEN_COURSES[course] as R11GameId,fixture,policyBank);
  active=Object.assign(state,{game});
 }
 return {get active(){return active?{slot:active.slot,generation:active.generation,course:active.course}:undefined;},step(){
  if(!active){start();return;}const t=active,a=citizenById(s,t.slot);
  if(!a||a.generation!==t.generation){active=undefined;return;}
  try{t.game.step();t.steps++;}catch{active=undefined;return;}
  if(!t.game.ended&&t.steps<12000)return;
  active=undefined;
  if(t.game.ended&&t.reward!==undefined){
   const cp=t.policyBank.checkpoint();cp.counts.forEach((v,i)=>{a.courseVisits[t.offset+i]=v;a.courseScores[t.offset+i]=Math.round(50*(cp.means[i]+1));});
   a.xp=Math.min(1e9,a.xp+Math.max(0,Math.round(5*(t.reward+1))));
   if(t.reward>0){const role=t.course===0?7:t.course===1?10:({"MINESWEEPER":10,"CIRCUIT LOGIC":3,"FACTORY FLOW":5,"COOPERATIVE ROBOTS":2,"PROPERTY TRADING":11,"PIPE CONNECTION":2,"SOKOBAN":5} as Record<string,number>)[CITIZEN_COURSES[t.course]]??a.work;a.skills[role]=Math.min(100,a.skills[role]+1);a.skill=Math.max(a.skill,a.skills[role]);}
  }
  // A referee stop or time limit counts as an attempted exercise, never as a successful reward.
  a.courseRounds[t.course]=Math.min(1e9,a.courseRounds[t.course]+1);
 }};
}
/** Independent, bounded local practice curriculum. One instance per learning bank.
 * The scheduler owns no canvas, network, hardware or CORE training authority. */
export function createBackgroundCurriculum(bank:ThemeLearningSession,seed:number,includeCivilization=true){
  const random=rng(seed), jobs:{name:string;run:()=>void}[]=[];
  const add=(name:string,make:()=>{step:(dt?:number)=>unknown})=>{let g:ReturnType<typeof make>|undefined;const referee=createSimulationReferee();jobs.push({name,run:()=>{referee.guard(()=>{g??=make();void g.step(.1);});}});};
  jobs.push({name:'TIC-TAC-TOE',run:()=>bank.ticTacToe.practice(random)});
  add('LIGHTCYCLES',()=>{const arena=createLightcycleArena(50,32,seed^1,6,bank,true,true);worldArenaInstances.set(bank,arena);return {step:()=>{const end=performance.now()+1.25;for(let i=0;i<8&&performance.now()<end;i++)arena.step();}};});
  add('GRID BUGS',()=>createPacGame(seed^2,bank.pacman,bank.riders,undefined,bank.gridBugs));
  add('CHESS',()=>createChessGame(seed^3,bank.chess));
  add('CHECKERS',()=>createDraughtsGame(seed^4,bank.draughts));
  add('BACKGAMMON',()=>createBackgammonGame(seed^5,bank.backgammon));
  add('DRAW POKER',()=>createPokerGame(seed^6,bank.poker));
  add('FALKEN MAZE',()=>createFalkenMaze(seed^7,bank.maze,bank.riders));
  add('PONG',()=>createPongGame(seed^8,bank.pong));
  add('PAC-MAN',()=>createPacGame(seed^9,bank.pacman,bank.riders,bank.pacProgress));
  add('PATTERN',()=>createPatternGame(seed^10,bank.pattern));
  add('VIBRANT PATTERN',()=>createPatternGame(seed^24,bank.creative));
  add('SPACE',()=>createSpaceGame(seed^11,bank.space));
  add('BLACKJACK',()=>createBlackjackGame(seed^12,bank.blackjack));
  add('BACCARAT',()=>createBaccaratGame(seed^13,bank.baccarat));
  add('HOLD EM',()=>createHoldemGame(seed^14,bank.holdem));
  add('CUBE',()=>createCubePuzzle(seed^15,bank.cube,bank.cubeProgress));
  add('SUDOKU',()=>createSudokuPuzzle(seed^16,bank.sudoku,bank.sudokuProgress));
  add('TETRIS',()=>createTetrisPuzzle(seed^17,bank.tetris,bank.tetrisProgress));
  add('3D CHESS',()=>createSpatialChess(seed^18,bank.spatialChess));
  add('GO',()=>createGoGame(seed^19,bank.go));
  add('MAHJONG',()=>createMahjongPuzzle(seed^20,bank.mahjong));
  add('SHA',()=>createDigestPuzzle(seed^21,bank.digest));
  jobs.push({name:'HACK THE PLANET',run:()=>stepHtp(bank.htp,bank.civilization.citizens)});
  R11_GAME_NAMES.forEach((name,i)=>add(name,()=>createR11Game(name,seed^(81+i),bank.r11Banks[i],bank.r11Records[i])));
  LANGUAGE_GAME_NAMES.forEach((name,i)=>add(name,()=>createLanguageGame(name,seed^(109+i),bank.languageBanks[i],bank.languageRecords[i],bank.ocr,bank.vocabulary)));
  const pilot=createVoyagerPilot(seed^23,bank.pilotSpatial);let weather=0,lastWeather=0;
  jobs.push({name:'VOYAGER',run:()=>pilot.step(0,0,[{x:random()*2-1,y:random()*2-1}],.2)});
  jobs.push({name:'LIGHT WEATHER',run:()=>{const policy=bank.weather.choose(random),predicted=[weather,(weather+1)%4,lastWeather,0][policy];const old=weather;weather=random()<.64?weather:(weather+1+Math.floor(random()*3))%4;lastWeather=old;bank.weather.observe(policy,predicted===weather?1:-1);}});
  if(includeCivilization)jobs.push({name:'LIGHT CIVILIZATION',run:()=>stepCivilization(bank.civilization)});
  const academy=createCitizenAcademy(bank.civilization,seed^0x4acade);
  jobs.push({name:'CITIZEN ACADEMY',run:()=>{const deadline=performance.now()+1;for(let i=0;i<4&&performance.now()<deadline;i++)academy.step();}});
  let cursor=0,steps=0;
  return {get steps(){return steps;},get names(){return jobs.map(j=>j.name);},tick(budgetMs=3,maxSteps=8){const end=performance.now()+Math.max(0,Math.min(5,budgetMs));let n=0;while(n<Math.min(8,maxSteps)&&performance.now()<end){const j=jobs[cursor];cursor=(cursor+1)%jobs.length;try{j.run();}catch{/* isolate a single exercise */}steps++;n++;}return n;}};
}

/** Bounded observation counters, not an intelligence or consciousness score. */
export function themeLearningSummary(bank?: ThemeLearningSession) {
  const sum=(xs: GameBank)=>xs.reduce((n,x)=>Math.min(Number.MAX_SAFE_INTEGER,n+x.observations),0);
  const counts={cryptology:htpSummary(bank?.htp).solved,tron:bank?sum([...bank.riders,...bank.gridBugs]):0,warGames:bank?sum([...bank.chess,...bank.draughts,...bank.backgammon,...bank.poker,...bank.checkers,...bank.pong,...bank.holdem,bank.maze,bank.digest,bank.pacman,bank.pattern,bank.space,bank.blackjack,bank.baccarat,bank.cube,bank.sudoku,bank.tetris,...bank.spatialChess,...bank.go,bank.mahjong,...bank.r11Banks,...bank.languageBanks]):0, voyager:bank?sum([...bank.pilot,...bank.pilotSpatial]):0, light:bank?.weather.observations??0,vibrant:bank?.creative.observations??0, ttt:bank?.ticTacToe.updates??0};
  return {...counts,total:Math.min(Number.MAX_SAFE_INTEGER,Object.values(counts).reduce((a,b)=>a+b,0)),games:bank?.ticTacToe.games??0,tetrisBestLevel:bank?.tetrisProgress.bestLevel??0,tetrisBestLines:bank?.tetrisProgress.bestLines??0,tetrisBestScore:bank?.tetrisProgress.bestScore??0,pacBestScore:bank?.pacProgress.bestScore??0,expansionRounds:bank?.r11Records.reduce((n,r)=>n+r.rounds,0)??0,expansionClears:bank?.r11Records.reduce((n,r)=>n+r.clears,0)??0,languageRounds:bank?.languageRecords.reduce((n,r)=>n+r.rounds,0)??0,ocrTrials:bank?.ocr.trials??0,ocrCorrect:bank?.ocr.correct??0,vocabularyWords:bank?.vocabulary.filter(n=>n>0).length??0,civilizationTicks:bank?.civilization.tick??0,civilizationStage:bank?.civilization.stage??0,civilizationPopulation:bank?.civilization.citizens.length??0,citizenXP:bank?.civilization.citizens.reduce((n,a)=>n+a.xp,0)??0,citizenRounds:bank?.civilization.citizens.reduce((n,a)=>n+a.courseRounds.reduce((x,y)=>x+y,0),0)??0};
}
export type ThemeLearningSummary=ReturnType<typeof themeLearningSummary>;
let latestLearning=themeLearningSummary();
const worldArenaInstances=new WeakMap<ThemeLearningSession,ReturnType<typeof createLightcycleArena>>();
export function getWorldArenaSnapshot(bank=latestLearningBank){
 const a=bank&&worldArenaInstances.get(bank);if(!a)return null;
 return {cols:a.cols,rows:a.rows,tick:a.ticks,round:a.round,winner:a.winner,cells:Array.from(a.cells),riders:a.riders.map(r=>({...r}))};
}
let latestLearningBank:ThemeLearningSession|undefined;
let learningEraseEpoch=0;
let retainedLearningBank:ThemeLearningSession|undefined;
export function getRetainedThemeLearning(){return retainedLearningBank&&checkpointOwners.get(retainedLearningBank)?.epoch===checkpointEraseEpoch?retainedLearningBank:undefined;}
export function publishThemeLearning(bank?:ThemeLearningSession){if(latestLearningBank&&latestLearningBank!==bank)curriculumLeases.delete(latestLearningBank.civilization);latestLearningBank=bank;if(bank)retainedLearningBank=bank;latestLearning=themeLearningSummary(bank);}
// A stale mounted scene must never write its memory to a replacement/erased bank.
const worldMemoryContexts=new WeakMap<CivilizationState,number>();let worldMemorySerial=0;
export function getWorldMemoryContext():number{const s=latestLearningBank?.civilization;if(!s)return 0;let token=worldMemoryContexts.get(s);if(token===undefined){token=++worldMemorySerial;worldMemoryContexts.set(s,token);}return token;}
function memoryOwner(context:number){const s=latestLearningBank?.civilization;return s&&context!==0&&getWorldMemoryContext()===context?s:undefined;}
export function readWorldDecisionMemory(context:number,id:number,generation:number):WorldDecisionRecord|undefined{const s=memoryOwner(context);if(!s||!livingIdentity(s,id,generation))return;const r=s.worldMemory.minds.find(r=>r.id===id&&r.generation===generation);return r?copyMind(r):undefined;}
export function retainWorldDecisionMemory(context:number,r:WorldDecisionRecord):boolean{const s=memoryOwner(context);if(!s||!validMind(r)||!livingIdentity(s,r.id,r.generation))return false;const i=s.worldMemory.minds.findIndex(v=>v.id===r.id);if(i>=0){const prior=s.worldMemory.minds[i];if(prior.generation!==r.generation||r.counts.some((n,j)=>n<prior.counts[j]))return false;s.worldMemory.minds[i]=copyMind(r);}else s.worldMemory.minds.push(copyMind(r));return true;}
export function worldPeerAffinity(context:number,id:number,generation:number,peer:number,peerGeneration:number):number{const s=memoryOwner(context);if(!s||!livingIdentity(s,id,generation)||!livingIdentity(s,peer,peerGeneration)||id===peer)return 0;const a=Math.min(id,peer),b=Math.max(id,peer),ag=id<peer?generation:peerGeneration,bg=id<peer?peerGeneration:generation;return (s.worldMemory.relations.find(r=>r.a===a&&r.ag===ag&&r.b===b&&r.bg===bg)?.affinity??0)/100;}
/** Caller supplies a measured local contact; this is not a trusted CORE receipt.
 * The UI must also confirm proximity and availability. No invented dialogue text.
 * Topic is an observable shared concern, not an alleged hidden thought. */
export function recordWorldContact(context:number,id:number,generation:number,peer:number,peerGeneration:number):WorldRelationRecord|undefined{
 const s=memoryOwner(context);if(!s||!memoryId(id)||!memoryId(peer)||id===peer||!livingIdentity(s,id,generation)||!livingIdentity(s,peer,peerGeneration))return;
 const a=Math.min(id,peer),b=Math.max(id,peer),ag=id<peer?generation:peerGeneration,bg=id<peer?peerGeneration:generation;
 const list=s.worldMemory.relations,index=list.findIndex(r=>r.a===a&&r.ag===ag&&r.b===b&&r.bg===bg),prior=index>=0?list[index]:undefined;
 if(prior&&s.tick-prior.tick<2)return; // bounded repeat even if the view is reopened
 const participants=[citizenById(s,id),citizenById(s,peer)].filter((a):a is CivCitizen=>!!a),roles=participants.map(c=>c.work),factions=participants.map(c=>s.factions[c.faction]),utilities=participants.map(c=>s.utilities[c.faction]);
 const topic=utilities.some(u=>u.waterDemand>0&&u.waterServed<u.waterDemand||u.demand>0&&u.served<u.demand)?3:factions.some(f=>f.food<32)?4:roles.includes(4)?5:roles.includes(3)?2:roles.includes(11)||roles.includes(5)||roles.includes(6)?1:0;
 const r={a,ag,b,bg,tick:s.tick,count:Math.min(65535,(prior?.count??0)+1),affinity:Math.min(100,(prior?.affinity??0)+5),topic};
 if(index>=0)list.splice(index,1);list.push(r);if(list.length>relationshipBudget(s))list.shift();return {...r};
}
export function recordWorldSocietyEvidence(context:number,e:SocietyEvidence,qualified:boolean){const s=memoryOwner(context);return s?recordSocietyEvidence(s.society,s.citizens,s.tick,e,qualified):{ok:false,reason:"No current civilization context"};}
export function readWorldSocietyQuest(context:number,id:number,generation:number){const s=memoryOwner(context);if(!s||!livingIdentity(s,id,generation))return;const p=s.society.profiles.find(p=>p.id===id&&p.generation===generation);return p?{phase:p.phase,lastSite:p.lastSite}:{phase:0,lastSite:255};}
export function readWorldCivicCheckpoint(context:number){const s=memoryOwner(context);return s?copyCivic(s.society.civic):undefined;}
export function retainWorldCivicCheckpoint(context:number,c:CivicCheckpoint):boolean{
 const s=memoryOwner(context);if(!s||!validCivicCheckpoint(c)||c.second<s.society.civic.second||c.terms.some(t=>!livingIdentity(s,t.id,t.generation))||c.offices.some(o=>o.holder!==null&&(!livingIdentity(s,o.holder,o.generation!)||citizenById(s,o.holder)?.faction!==o.faction)))return false;
 const old=s.society.civic;if(old.terms.some(t=>livingIdentity(s,t.id,t.generation)&&!c.terms.some(n=>n.id===t.id&&n.generation===t.generation&&n.count>=t.count))||old.offices.some(o=>!c.offices.some(n=>n.faction===o.faction&&n.term>=o.term)))return false;
 if(JSON.stringify(old)===JSON.stringify(c))return true;s.society.civic=copyCivic(c);s.society.revision=Math.min(1e9,s.society.revision+1);return true;
}
export function getWorldSocietySnapshot(){const s=latestLearningBank?.civilization;return societySnapshot(s?.society??createSociety(),s?.citizens??[]);}
export function getWorldMemorySummary(){const s=latestLearningBank?.civilization;return {context:getWorldMemoryContext(),records:s?.worldMemory.minds.length??0,relationships:s?.worldMemory.relations.map(r=>({...r}))??[],bytes:s?(s.worldMemory.minds.length>LEGACY_MIND_LIMIT||s.worldMemory.relations.length>LEGACY_RELATION_LIMIT||s.worldMemory.minds.some(r=>r.id>48)||s.worldMemory.relations.some(r=>r.a>48||r.b>48)?new TextEncoder().encode(packWorldMemory(s.worldMemory)).length:3+42*s.worldMemory.minds.length+18*s.worldMemory.relations.length):0};}

export function buildSimulationTttCandidate(fixtures:unknown,storage?:SceneStorage){
  const learner=(latestLearningBank??(storage?loadThemeLearning(storage):undefined))?.ticTacToe;
  if(!learner||learner.games<1||!Array.isArray(fixtures)||fixtures.length!==10)return undefined;
  if(!fixtures.every((f,i)=>f&&f.id===i&&Array.isArray(f.board)&&f.board.length===9&&f.board.every((v:unknown)=>v===0||v===1||v===2)&&(f.turn===1||f.turn===2)&&!tttWinner(f.board)&&f.board.includes(0)))return undefined;
  const actions=fixtures.map(f=>learner.choose(f.board,f.turn,()=>.5,0,false));
  return {summary:{game:'TIC-TAC-TOE',rounds:Math.min(1000000000,learner.games),clears:0,best:0,level:sceneDifficulty(learner.games)},actions,consent:true};
}
export function getThemeLearningSummary(){return {...latestLearning};}
/** R28 read-only bounded projection. Never step or expose mutable bank state. */
/** R33 visual-only projection published by the existing avatar world; never advances the civilization. */
type RegionProjection={source?:"layout"|"observed"|"last_observed";x:number;z:number;mode:'manual'|'auto';encounters:number;visits:number;citizens?:readonly {id:number;x:number;z:number;walking:boolean}[];sites:readonly {id:string;name:string;kind:string;x:number;z:number}[]};
let regionProjection:RegionProjection|undefined;
let pathfinderObservation:{flight:PathfinderFlightSnapshot;at:number;active:boolean}|undefined;
export function publishPathfinderFlight(flight:PathfinderFlightSnapshot){pathfinderObservation={flight:{...flight,trials:flight.trials.slice(),meanCost:flight.meanCost.slice()},at:Date.now(),active:true};}
export function markPathfinderInactive(){if(pathfinderObservation)pathfinderObservation={...pathfinderObservation,active:false};}
export function getPathfinderObservation(){const v=pathfinderObservation;return v&&v.active&&Date.now()-v.at<3000?{...v.flight,trials:v.flight.trials.slice(),meanCost:v.flight.meanCost.slice()}:undefined;}

export function publishRegionProjection(p:RegionProjection){regionProjection={...p,source:p.source??"observed",citizens:p.citizens?.map(c=>({...c})),sites:p.sites.slice(0,REGION_SITES.length).map(s=>({...s}))};}
export function initializeRegionProjection(sites:RegionProjection["sites"]){if(!regionProjection)publishRegionProjection({source:"layout",x:0,z:0,mode:"auto",encounters:0,visits:0,sites});}
export function markRegionProjectionInactive(){if(regionProjection?.source==="observed")regionProjection={...regionProjection,source:"last_observed"};}
export function getRegionProjection(){return regionProjection?{...regionProjection,citizens:regionProjection.citizens?.map(c=>({...c})),sites:regionProjection.sites.map(s=>({...s}))}:undefined;}
/** Bounded read-only maze practice evidence from actual private academy policy results.
 * A high maze score is a hypothesis for testing in World, not proof of locomotion skill. */
export function citizenNavigationPractice(a:Pick<CivCitizen,'courseRounds'|'courseScores'|'courseVisits'>){
 const offset=COURSE_SIZES[0],n=COURSE_SIZES[1];let policy=-1,score=50,visits=0;
 for(let i=0;i<n;i++){const k=offset+i,v=a.courseVisits[k]||0,r=a.courseScores[k]||0;if(v>=3&&(policy<0||r>score||(r===score&&v>visits))){policy=i;score=r;visits=v;}}
 return {rounds:a.courseRounds[1]||0,policy,score,visits};
}
export function getCivilizationVisualSnapshot(){const s=latestLearningBank?.civilization;return {society:societySnapshot(s?.society??createSociety(),s?.citizens??[]),curriculum:getWorldCurriculumSnapshot(),htp:getHtpSnapshot(),portal:getWorldTronTransfers(),tick:s?.tick??0,stage:s?.stage??0,homes:s?s.factions.map(f=>f.homes):[0,0,0],citizens:s?s.citizens.map(({id,faction,x,y,work,skills,wallet,vehicle,generation,arenaRounds,arenaWins,arenaFitness,xp,courseRounds,courseScores,courseVisits},i)=>({id,faction,x,y,work,homeZone:s.life.people[i]?.zone??5,career:s.life.people[i]?.career??work,selfModel:citizenSelfView(s.life.people[i],s.cognition.minds[i]),cognitiveGoal:s.cognition.minds[i]?.id===id?s.cognition.minds[i].goal:undefined,cognitivePeer:s.cognition.minds[i]?.id===id?s.cognition.minds[i].peer:undefined,skill:skills[work],wallet,vehicle:vehicle===1?1:0,generation,arenaRounds,arenaWins,arenaFitness,xp,level:1+Math.min(99,Math.floor(Math.sqrt(xp/10))),courseRounds:courseRounds.slice(),navigationPractice:citizenNavigationPractice({courseRounds,courseScores,courseVisits})})):[],economy:s?s.factions.map(f=>({...f})):[],trade:s?.trade??0,disputes:s?.disputes??0,births:s?.births??0,retirements:s?.retirements??0,retirementLedger:s?.retirementLedger.map(a=>({...a}))??[],infrastructure:s?getRegionalInfrastructure(s):null,memory:getWorldMemorySummary(),ecosystem:s?getWorldEcosystem(s):null,civicLife:s?getCivicLifeSnapshot(s):null};}

export function getThemePracticeWords(storage?:SceneStorage){const bank=latestLearningBank??(storage?loadThemeLearning(storage):undefined);return WORD_FIXTURES.flatMap(([word,clue],i)=>bank?.vocabulary[i]?[{word,clue,observations:bank.vocabulary[i]}]:[]);}
export function buildSimulationOcrCandidate(storage?:SceneStorage){const bank=latestLearningBank??(storage?loadThemeLearning(storage):undefined);if(!bank)return;const weights=bank.ocr.checkpoint(),rec=bank.languageRecords[3];if(weights.c.some(n=>n<4)||rec.rounds<1)return;return {summary:{game:'OCR / LETTER LAB',rounds:rec.rounds,clears:rec.clears,best:rec.best,level:Math.min(100,1+Math.floor(rec.clears/3))},weights,consent:true};}
export function createAvatarWorldScene(c:Ctx,w:number,h:number,seed:number,storage?:SceneStorage,audio?:SceneAudio):Render {
  let saved=storage?loadThemeLearning(storage):undefined;let epoch=learningEraseEpoch,bank=latestLearningBank??saved;
  let draw=createScene(c,'light',w,h,seed,'low',audio,bank,true);
  return(t,dt)=>{if(epoch!==learningEraseEpoch){saved=undefined;epoch=learningEraseEpoch;}const current=latestLearningBank??saved;if(current!==bank){bank=current;draw=createScene(c,'light',w,h,seed,'low',audio,bank,true);}draw(t,dt);};
}
export type CircuitMetric = {calls:number;active:number;lastMs:number|null};
export interface CognitiveStageMetric { count:number; outcomes:Record<string,number>; last:string|null; lastMs:number|null; meanMs:number|null; }
export interface CognitiveDiagnostics { modelDetails?:Record<string,{reason:string;elapsedMs:number}>; stages:Record<string,CognitiveStageMetric>; mcp:{ok:boolean;steps:number;errors:number;elapsedMs:number;completedAt:number}|null; }
export type MaintenanceWitness={tickets:{scanned:number;archived:number;errors:number;limited:boolean;ok:boolean;completedAt:number}|null;poison:{checked:number;suspects:number;errors:number;ok:boolean;completedAt:number}|null;audit:{attempts:number;failures:number;ok:boolean}|null;execution_authority:false};
export function readMaintenanceWitness(raw:unknown):MaintenanceWitness|undefined{
 if(!raw||typeof raw!=='object')return;const v=raw as MaintenanceWitness;if(v.execution_authority!==false)return;
 const n=(x:unknown)=>typeof x==='number'&&Number.isSafeInteger(x)&&x>=0&&x<=1e9,b=(x:unknown)=>typeof x==='boolean',stamp=(x:unknown)=>typeof x==='number'&&Number.isFinite(x)&&x>0&&x<=Date.now()+60000;
 const t=v.tickets,p=v.poison,a=v.audit;
 return {execution_authority:false,tickets:t&&n(t.scanned)&&n(t.archived)&&t.archived<=t.scanned&&n(t.errors)&&b(t.limited)&&b(t.ok)&&stamp(t.completedAt)?{scanned:t.scanned,archived:t.archived,errors:t.errors,limited:t.limited,ok:t.ok,completedAt:t.completedAt}:null,
 poison:p&&n(p.checked)&&n(p.suspects)&&p.suspects<=p.checked&&n(p.errors)&&b(p.ok)&&stamp(p.completedAt)?{checked:p.checked,suspects:p.suspects,errors:p.errors,ok:p.ok,completedAt:p.completedAt}:null,
 audit:a&&n(a.attempts)&&n(a.failures)&&a.failures<=a.attempts&&b(a.ok)?{attempts:a.attempts,failures:a.failures,ok:a.ok}:null};
}

export const THEME_WORKLOAD_NAMES=['Local models','Model downloads','Image generation','World materials','Reference study','Visual library','Avatar evolution','3D meshes','Video generation','Video editing','Vision analysis','World SOBJE','SelfAware','System indexing','System learning','Media study'] as const;
export const THEME_LEASE_NAMES={study:'Study lease',dl:'DL lease',rem:'REM lease',application:'Application lease'} as const;
export type ThemeWorkloadMetric={calls:number;active:number;finished:number};
export type ThemeResourceActivity={lane:keyof typeof THEME_LEASE_NAMES|null;foreground:boolean;foreground_grace:boolean;leases:Record<string,{calls:number;active:number}>};
export function readThemeWorkloads(raw:unknown):Record<string,ThemeWorkloadMetric>|undefined {
 if(!raw||typeof raw!=='object')return;
 const out:Record<string,ThemeWorkloadMetric>={},n=(v:unknown)=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=0;
 for(const k of THEME_WORKLOAD_NAMES){const v=(raw as Record<string,ThemeWorkloadMetric>)[k];if(v&&n(v.calls)&&n(v.active)&&n(v.finished)&&v.finished<=v.calls&&v.active<=v.calls&&v.calls-v.finished===v.active)out[k]={calls:v.calls,active:v.active,finished:v.finished};}
 return Object.keys(out).length?out:undefined;
}
export function readThemeResources(raw:unknown):ThemeResourceActivity|undefined {
 if(!raw||typeof raw!=='object')return;
 const v=raw as ThemeResourceActivity,n=(x:unknown)=>typeof x==='number'&&Number.isSafeInteger(x)&&x>=0;
 if(!(v.lane===null||Object.prototype.hasOwnProperty.call(THEME_LEASE_NAMES,v.lane))||typeof v.foreground!=='boolean'||typeof v.foreground_grace!=='boolean')return;
 const leases:ThemeResourceActivity['leases']={};
 for(const k of Object.keys(THEME_LEASE_NAMES)){const r=v.leases?.[k];if(!r||!n(r.calls)||!n(r.active)||r.active>r.calls||(r.active>0)!==(v.lane===k))return;leases[k]={calls:r.calls,active:r.active};}
 return {lane:v.lane,foreground:v.foreground,foreground_grace:v.foreground_grace,leases};
}

export interface CognitiveActivity { workloads?:Record<string,ThemeWorkloadMetric>; resources?:ThemeResourceActivity; maintenance?:MaintenanceWitness; coreEntries?:Record<string,{calls:number;lastAt:number}>; diagnostics?:CognitiveDiagnostics; activityEpoch?:string; circuits?:Record<string,CircuitMetric>; memoryOps?:Record<string,number>; sampleCommits?:number|null; organs: Record<string,boolean>; neuronRunning: boolean|null; neuronQueue:number|null; neuronInFlight:number|null; synapesRunning:boolean|null; memory?:Record<string,boolean>; synapesCache?:number|null; mathProfile?:{activity:number|null;exploration:number[]}; receivedAt:number; }
/** C03: separate transport freshness from the age of a completed diagnostic. No probe execution. */
export function assessMaintenanceWitness(activity:CognitiveActivity|undefined,now=Date.now()){
 const transport=!!activity&&Number.isFinite(activity.receivedAt)&&now-activity.receivedAt>=-60000&&now-activity.receivedAt<25000;
 const m=transport?activity?.maintenance:undefined,d=transport?activity?.diagnostics?.mcp:undefined;
 const age=(stamp:number|undefined)=>typeof stamp==='number'&&Number.isFinite(stamp)&&stamp>0&&now-(stamp<1e12?stamp*1000:stamp)>=-60000&&now-(stamp<1e12?stamp*1000:stamp)<=86400000;
 const t=m?.tickets,p=m?.poison,a=m?.audit;
 const tickets=!t?'not observed':!age(t.completedAt)?'stale':!t.ok||t.errors?'attention':t.limited?'bounded sample':'observed';
 const poison=!p?'not observed':!age(p.completedAt)?'stale':p.suspects||p.errors||!p.ok?'attention':'observed';
 const mcp=!d?'not observed':!age(d.completedAt)?'stale':!d.ok||d.errors?'attention':'observed';
 const audit=!a?'not observed':!a.ok?'attention':'observed';
 const priority=poison==='attention'?'research':tickets==='attention'||audit==='attention'?'civic':mcp==='attention'?'industry':undefined;
 const status=!transport?'PATROL / no fresh CORE witness':poison==='attention'?`INSPECT / ${p!.suspects} QA suspects, ${p!.errors} errors`:tickets==='attention'?`AUDIT / ${t!.errors} ticket inventory errors`:audit==='attention'?'AUDIT / last write degraded':mcp==='attention'?`MCP / ${d!.errors} diagnostic errors`:[tickets,poison,mcp,audit].some(v=>v==='stale'||v==='not observed')?'PATROL / incomplete or stale diagnostic evidence':'PATROL / recent bounded diagnostic observations';
 const nextAction=poison==='attention'?'Review QA candidates in existing Cleanup diagnostics; quarantine requires operator consent and verified backup.':tickets==='attention'?'Review ticket inventory and existing repair outbox; inventory errors are not closed tickets.':audit==='attention'?'Review audit write health before any maintenance.':mcp==='attention'?'Run existing MCP diagnostics from the authorized diagnostics console; inspect permissions and failed steps.':'No repair authorized; obtain fresh bounded observations before deciding.';
 return {tickets,poison,mcp,audit,priority,status,nextAction,execution_authority:false as const};
}
export type ActivityPulse = {name:string;count:number;rate:number;active:number};
export function measuredActivity(previous:CognitiveActivity|undefined,current:CognitiveActivity|undefined):ActivityPulse[]{
  if(!current)return [];
  const comparable=!!previous&&!!current.activityEpoch&&previous.activityEpoch===current.activityEpoch&&current.receivedAt>previous.receivedAt;
  const seconds=comparable?Math.max(.001,(current.receivedAt-previous!.receivedAt)/1000):1;
  const out:ActivityPulse[]=[];
  const add=(name:string,value:number,old:number|undefined,active=0)=>{const count=comparable&&typeof old==='number'&&value>=old?value-old:0;out.push({name,count,rate:count/seconds,active});};
  for(const [name,metric] of Object.entries(current.circuits??{}))add(name,metric.calls,previous?.circuits?.[name]?.calls,metric.active);
  for(const [name,value] of Object.entries(current.memoryOps??{}))add(name,value,previous?.memoryOps?.[name]);
  if(typeof current.sampleCommits==='number')add('Synapes',current.sampleCommits,previous?.sampleCommits??undefined);
  for(const [name,metric] of Object.entries(current.workloads??{}))add(name,metric.calls,previous?.workloads?.[name]?.calls,metric.active);
  for(const [key,metric] of Object.entries(current.resources?.leases??{}))if(key in THEME_LEASE_NAMES)add(THEME_LEASE_NAMES[key as keyof typeof THEME_LEASE_NAMES],metric.calls,previous?.resources?.leases[key]?.calls,metric.active);
  if(current.coreEntries&&Object.keys(current.coreEntries).length){
    let count=0;
    if(comparable&&previous?.coreEntries)for(const [key,v] of Object.entries(current.coreEntries)){const old=previous.coreEntries[key]?.calls;if(typeof old==='number'&&v.calls>=old)count+=v.calls-old;}
    out.push({name:'CORE entries',count,rate:count/seconds,active:0});
  }
  return out;
}
type WorldWitness=ReturnType<typeof worldObservationChannel.activityWitness>;
export function measuredWorldActivity(previous:WorldWitness,current:WorldWitness):ActivityPulse[]{
 if(!current||current.observation.worldPaused)return [];
 const v=current.observation,p=previous?.observation;
 const comparable=!!previous&&!!p&&previous.epoch===current.epoch&&!p.worldPaused&&current.receivedAt>previous.receivedAt&&v.tick>=p.tick&&v.activeSeconds>=p.activeSeconds;
 const seconds=comparable?Math.max(.001,(current.receivedAt-previous!.receivedAt)/1000):1;
 const out:ActivityPulse[]=[];
 const add=(name:string,value:number|undefined,old:number|undefined,active=0)=>{if(value===undefined)return;const count=comparable&&typeof old==='number'&&value>=old?value-old:0;out.push({name,count,rate:count/seconds,active});};
 add('World tick',v.tick,p?.tick);
 // Moving/traveling are snapshot gauges, not cumulative event counts.
 for(const [name,active] of [['Citizens moving',v.moving],['Traveling',v.traveling],['Meetings',v.meetings]] as const)out.push({name,count:0,rate:0,active:comparable&&v.tick>p!.tick?active:0});
 add('Work tasks',v.occupationalTasks,p?.occupationalTasks);
 add('Research jobs',v.researchJobs,p?.researchJobs);
 add('Construction',v.ecosystem?.construction,p?.ecosystem?.construction);
 add('Quests',v.questsCompleted,p?.questsCompleted);
 return out;
}
let liveActivity:CognitiveActivity|undefined;
export function setThemeCognitiveActivity(value?:CognitiveActivity){liveActivity=value;}
export function getThemeCognitiveActivity(){return liveActivity&&Date.now()-liveActivity.receivedAt<25000?liveActivity:undefined;}
// Retain only a few scalar counters between renders. No raw sensor data.
let halSensor={camera:false,mic:false,level:0,targets:0};
export function setHalSceneSensor(value:typeof halSensor){halSensor={...value};}
// One explicitly enabled checkpoint, overwritten in place. No history and no CORE access.
export const THEME_LEARNING_KEY='sarah.theme.learning.v1';
// S24 adds a strictly validated <=4096-character society field, no population increase.
export const THEME_LEARNING_MAX_CHARS=WORLD_CHECKPOINT_CHAR_BUDGET; // bounded 36-fixture HTP corpus, recent proof and queue fields
type SceneStorage=Pick<Storage,'getItem'|'setItem'|'removeItem'>;
let checkpointStatus:'not_saved'|'saved'|'stale_or_erased'|'invalid_or_over_budget'|'storage_error'='not_saved';
export function getThemeCheckpointStatus(){return checkpointStatus;}
export function saveThemeLearning(session:ThemeLearningSession,storage:SceneStorage):boolean {
  try{
    const owner=checkpointOwners.get(session);
    if(!owner||owner.epoch!==checkpointEraseEpoch){checkpointStatus="stale_or_erased";return false;}
    // Do not overwrite an existing checkpoint from a new, stale or erased bank.
    if((storage.getItem(THEME_LEARNING_KEY)||null)!==owner.expected){checkpointStatus="stale_or_erased";return false;}
    const text=JSON.stringify({schema:1,riders:session.riders.map(x=>x.checkpoint()),pilot:session.pilot.map(x=>x.checkpoint()),checkers:session.checkers.map(x=>x.checkpoint()),ticTacToe:session.ticTacToe.checkpoint(),games:{htp:session.htp,portal:session.portal,languageBanks:session.languageBanks.map(x=>{const v=x.checkpoint();return {...v,means:v.means.map(n=>Math.round(n*10000)/10000)};}),languageRecords:session.languageRecords,ocr:session.ocr.checkpoint(),vocabulary:session.vocabulary,r11Banks:session.r11Banks.map(x=>{const v=x.checkpoint();return {...v,means:v.means.map(n=>Math.round(n*10000)/10000)};}),r11Records:session.r11Records,civilization:packCivilization(session.civilization),gridBugs:session.gridBugs.map(x=>x.checkpoint()),pilotSpatial:session.pilotSpatial.map(x=>x.checkpoint()),chess:session.chess.map(x=>x.checkpoint()),draughts:session.draughts.map(x=>x.checkpoint()),backgammon:session.backgammon.map(x=>x.checkpoint()),poker:session.poker.map(x=>x.checkpoint()),maze:session.maze.checkpoint(),digest:session.digest.checkpoint(),pong:session.pong.map(x=>x.checkpoint()),pacman:session.pacman.checkpoint(),pattern:session.pattern.checkpoint(),space:session.space.checkpoint(),blackjack:session.blackjack.checkpoint(),baccarat:session.baccarat.checkpoint(),holdem:session.holdem.map(x=>x.checkpoint()),weather:session.weather.checkpoint(),creative:session.creative.checkpoint(),cube:session.cube.checkpoint(),sudoku:session.sudoku.checkpoint(),tetris:session.tetris.checkpoint(),spatialChess:session.spatialChess.map(x=>x.checkpoint()),go:session.go.map(x=>x.checkpoint()),mahjong:session.mahjong.checkpoint(),tetrisProgress:session.tetrisProgress,pacProgress:session.pacProgress,cubeProgress:session.cubeProgress,sudokuProgress:session.sudokuProgress}});
    if(text.length>THEME_LEARNING_MAX_CHARS||!decodeThemeLearning(text)){checkpointStatus="invalid_or_over_budget";return false;}
    if((storage.getItem(THEME_LEARNING_KEY)||null)!==owner.expected){checkpointStatus="stale_or_erased";return false;}
    storage.setItem(THEME_LEARNING_KEY,text);
    // If another writer changed the value, do not adopt its checkpoint as ours.
    if(storage.getItem(THEME_LEARNING_KEY)!==text){checkpointStatus="stale_or_erased";return false;}
    owner.expected=text;checkpointStatus="saved";return true;
  }catch{checkpointStatus="storage_error";return false;}
}
function validRecord(v:unknown,max:number):v is number{return typeof v==='number'&&Number.isInteger(v)&&v>=0&&v<=max;}
function validRecords(v:unknown,len:number,max:number):v is number[]{return Array.isArray(v)&&v.length===len&&v.every(n=>validRecord(n,max));}
export function loadThemeLearning(storage:SceneStorage):ThemeLearningSession|undefined {
  try{
    const text=storage.getItem(THEME_LEARNING_KEY);if(!text)return;
    const session=decodeThemeLearning(text);
    if(session)checkpointOwners.set(session,{epoch:checkpointEraseEpoch,expected:text});
    return session;
  }catch{return undefined;}
}
function decodeThemeLearning(text:string):ThemeLearningSession|undefined {
  try{
    if(!text||text.length>THEME_LEARNING_MAX_CHARS)return;
    const v=JSON.parse(text);if(v?.schema!==1||!Array.isArray(v.riders)||v.riders.length!==8||!Array.isArray(v.pilot)||v.pilot.length!==3||!Array.isArray(v.checkers)||v.checkers.length!==2)return;
    const session=createThemeLearningSession();
    if(!session.riders.every((x,i)=>x.restore(v.riders[i]))||!session.pilot.every((x,i)=>x.restore(v.pilot[i]))||!session.checkers.every((x,i)=>x.restore(v.checkers[i]))||!session.ticTacToe.restore(v.ticTacToe))return;
    if(v.games!==undefined){for(const key of ['chess','draughts','backgammon','poker'] as const){if(!Array.isArray(v.games[key])||v.games[key].length!==2||!session[key].every((x,i)=>x.restore(v.games[key][i])))return;}if(!session.maze.restore(v.games.maze)||!session.digest.restore(v.games.digest))return;if(v.games.pong!==undefined&&(!Array.isArray(v.games.pong)||v.games.pong.length!==2||!session.pong.every((x,i)=>x.restore(v.games.pong[i]))))return;for(const key of ['pacman','pattern','space','blackjack','baccarat','weather','creative','cube','sudoku','tetris','mahjong'] as const)if(v.games[key]!==undefined&&!session[key].restore(v.games[key]))return;if(v.games.holdem!==undefined&&(!Array.isArray(v.games.holdem)||v.games.holdem.length!==2||!session.holdem.every((x,i)=>x.restore(v.games.holdem[i]))))return;}
    if(v.games){if(v.games.gridBugs!==undefined&&(!Array.isArray(v.games.gridBugs)||v.games.gridBugs.length!==5||!session.gridBugs.every((x,i)=>x.restore(v.games.gridBugs[i]))))return;if(v.games.pilotSpatial!==undefined&&(!Array.isArray(v.games.pilotSpatial)||v.games.pilotSpatial.length!==9||!session.pilotSpatial.every((x,i)=>x.restore(v.games.pilotSpatial[i]))))return;for(const key of ['spatialChess','go'] as const){if(v.games[key]!==undefined&&(!Array.isArray(v.games[key])||v.games[key].length!==2||!session[key].every((x,i)=>x.restore(v.games[key][i]))))return;}const p=v.games.tetrisProgress;if(p!==undefined){if(!Number.isInteger(p.bestLevel)||p.bestLevel<0||p.bestLevel>100||!Number.isInteger(p.bestLines)||p.bestLines<0||p.bestLines>20000)return;session.tetrisProgress.bestLevel=p.bestLevel;session.tetrisProgress.bestLines=p.bestLines;
      if(p.bestScore!==undefined){if(!validRecord(p.bestScore,1000000000))return;session.tetrisProgress.bestScore=p.bestScore;}
      if(p.byStart!==undefined){if(!validRecords(p.byStart,101,1000000000))return;session.tetrisProgress.byStart=p.byStart.slice();}}
      const pac=v.games.pacProgress;if(pac!==undefined){if(!validRecord(pac.bestScore,10000)||!validRecords(pac.byLevel,8,10000)||pac.byLevel.some((n:number)=>n>pac.bestScore))return;session.pacProgress={bestScore:pac.bestScore,byLevel:pac.byLevel.slice()};}
      for(const key of ['cubeProgress','sudokuProgress'] as const){const q=v.games[key];if(q!==undefined){if(!validRecord(q.solved,1000000000)||!validRecord(q.bestComplexity,key==='cubeProgress'?405:81))return;session[key]={solved:q.solved,bestComplexity:q.bestComplexity};}}
    }
    if(v.games?.r11Banks!==undefined){if(!Array.isArray(v.games.r11Banks)||v.games.r11Banks.length!==R11_GAME_NAMES.length||!session.r11Banks.every((b,i)=>b.restore(v.games.r11Banks[i])))return;}
    if(v.games?.r11Records!==undefined){const records=v.games.r11Records;if(!Array.isArray(records)||records.length!==R11_GAME_NAMES.length||!records.every((r:any)=>r&&validRecord(r.rounds,1e9)&&validRecord(r.clears,r.rounds)&&validRecord(r.best,1e9)))return;session.r11Records=records.map((r:R11Record)=>({rounds:r.rounds,clears:r.clears,best:r.best}));}
    if(v.games?.languageBanks!==undefined&&(!Array.isArray(v.games.languageBanks)||v.games.languageBanks.length!==LANGUAGE_GAME_NAMES.length||!session.languageBanks.every((b,i)=>b.restore(v.games.languageBanks[i]))))return;
    if(v.games?.languageRecords!==undefined){const records=v.games.languageRecords;if(!Array.isArray(records)||records.length!==LANGUAGE_GAME_NAMES.length||!records.every((r:any)=>r&&validRecord(r.rounds,1e9)&&validRecord(r.clears,r.rounds)&&validRecord(r.best,1e9)))return;session.languageRecords=records.map((r:R11Record)=>({rounds:r.rounds,clears:r.clears,best:r.best}));}
    if(v.games?.ocr!==undefined&&!session.ocr.restore(v.games.ocr))return;
    if(v.games?.vocabulary!==undefined){if(!Array.isArray(v.games.vocabulary)||v.games.vocabulary.length!==WORD_FIXTURES.length||!v.games.vocabulary.every((n:unknown)=>validRecord(n,1e9)))return;session.vocabulary=v.games.vocabulary.slice();}
    if(v.games?.portal!==undefined){const portal=restorePortalState(v.games.portal);if(!portal)return;session.portal=portal;}
    if(v.games?.htp!==undefined){const htp=restoreHtpState(v.games.htp);if(!htp)return;session.htp=htp;}
    if(v.games?.civilization!==undefined){const restored=unpackCivilization(v.games.civilization);if(!restored)return;session.civilization=restored;}
    return session;
  }catch{return undefined;}
}
export function forgetThemeLearning(storage:SceneStorage):boolean {try{storage.removeItem(THEME_LEARNING_KEY);checkpointEraseEpoch++;learningEraseEpoch++;clearVerifiedMatrixOcr();htpRetainedKeys.clear();checkpointStatus="not_saved";if(latestLearningBank){latestLearningBank.htp=createHtpState();latestLearningBank.portal=createPortalState();}const s=latestLearningBank?.civilization;if(s){s.worldMemory=emptyWorldMemory();s.society=createSociety();for(const mind of s.cognition.minds)delete mind.self;curriculumLeases.delete(s);s.curriculum={...curriculumEmpty(),projects:s.curriculum.projects};worldMemoryContexts.delete(s);}return true;}catch{return false;}}


// Scene-only tactical controllers. No agent passport, API, filesystem or logging.
export function createLightcycleArena(cols: number, rows: number, seed: number, count: number, learning?: ThemeLearningSession, practice=false, lifecycle=false) {
  cols = Math.max(12, Math.min(120, Math.floor(cols) || 12));
  rows = Math.max(12, Math.min(80, Math.floor(rows) || 12));
  count = Math.max(2, Math.min(8, Math.floor(count) || 2));
  const random=rng(seed), cells=new Uint8Array(cols*rows);
  const colors=['#35dfff','#ff8c41','#bb80ff','#65ffb1','#ff568a','#f9e86d','#82aaff','#ffffff'];
  const dirs=[[1,0],[0,1],[-1,0],[0,-1]];
  type Rider={x:number;y:number;dir:number;alive:boolean;color:string;agent:string;aggression:number;score:number;wins:number;policy:number;slot?:number;generation?:number};
  const riders: Rider[]=Array.from({length:count},(_,i)=>({x:0,y:0,dir:0,alive:false,color:colors[i],agent:`SM-SIM ${i+1}`,aggression:0,score:0,wins:0,policy:0}));
  let crashes=0, ticks=0, round=0, roundTicks=0, winner=-1, hold=0, roundsFinished=0;
  const bursts:{x:number;y:number;age:number;color:string}[]=[];
  const index=(x:number,y:number)=>y*cols+x;
  const free=(x:number,y:number)=>x>=0&&x<cols&&y>=0&&y<rows&&cells[index(x,y)]===0;
  const choose=<T,>(items:T[]):T=>items[Math.floor(random()*items.length)];
  function startRound() {
    round++; roundTicks=0; winner=-1; hold=0; cells.fill(0); bursts.length=0;
    // Randomly assigned distinct sectors keep the initial field spread out.
    const sectors=Array.from({length:9},(_,i)=>i);
    for(let i=sectors.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[sectors[i],sectors[j]]=[sectors[j],sectors[i]];}
    const population=learning?.civilization.citizens??[];
    const roundCitizens=lifecycle&&learning?admitPortalCitizens(learning.portal,population,count):[];
    if(population.length>=count){for(let k=0;k<population.length&&roundCitizens.length<count;k++){const a=population[((round-1)*count+k)%population.length];if(!roundCitizens.some(c=>c.id===a.id))roundCitizens.push(a);}}
    riders.forEach((r,i)=>{
      const citizen=roundCitizens[i];
      r.slot=citizen?.id;r.generation=citizen?.generation;r.agent=citizen?`C${citizen.id+1}.G${citizen.generation}`:`SM-SIM ${i+1}`;
      const sector=sectors[i], left=Math.max(1,Math.floor((sector%3)*cols/3)), right=Math.min(cols-2,Math.floor((sector%3+1)*cols/3)-1);
      const top=Math.max(1,Math.floor(Math.floor(sector/3)*rows/3)), bottom=Math.min(rows-2,Math.floor((Math.floor(sector/3)+1)*rows/3)-1);
      const x=left+Math.floor(random()*(right-left+1)),y=top+Math.floor(random()*(bottom-top+1));
      Object.assign(r,{x,y,dir:choose([0,1,2,3].filter(d=>free(x+dirs[d][0],y+dirs[d][1]))),alive:true,aggression:.8+random()*1.4+Math.min(.6,(bankLevel(learning?.riders)-1)*.08),score:0,policy:learning?(learning.maze.observations>=8&&learning.maze.counts.slice(0,5).some(x=>x>=3)&&random()<.12?Array.from({length:5},(_,j)=>j).filter(j=>learning.maze.counts[j]>=3).reduce((a,b)=>learning.maze.means[b]>learning.maze.means[a]?b:a):learning.riders[i].choose(random)):0});
      if(citizen){const unseen=citizen.arenaPolicyVisits.map((v,j)=>v===0?j:-1).filter(j=>j>=0);r.policy=unseen.length?choose(unseen):random()<.08?Math.floor(random()*5):citizen.arenaPolicyScores.indexOf(Math.max(...citizen.arenaPolicyScores));}
      cells[index(x,y)]=i+1;
    });
  }
  function step() {
    ticks++;
    for(let i=bursts.length-1;i>=0;i--) if(++bursts[i].age>12) bursts.splice(i,1);
    if(winner>=0){if(--hold<=0)startRound();return;}
    roundTicks++;
    const before=riders.map((r,i)=>r.alive?i:-1).filter(i=>i>=0);
    const moves=riders.map((r,i)=>{
      if(!r.alive)return null;
      const enemies=riders.filter((n,j)=>j!==i&&n.alive);
      // Hunt predicted intercept points while preferring routes with an escape.
      const enemy=enemies.reduce<Rider|undefined>((best,n)=>!best||Math.abs(n.x-r.x)+Math.abs(n.y-r.y)<Math.abs(best.x-r.x)+Math.abs(best.y-r.y)?n:best,undefined);
      let best=-Infinity,dir=r.dir;
      for(const d of [r.dir,(r.dir+1)%4,(r.dir+3)%4]){
        const x=r.x+dirs[d][0],y=r.y+dirs[d][1];if(!free(x,y))continue;
        let runway=0;for(let k=1;k<=6&&free(x+dirs[d][0]*k,y+dirs[d][1]*k);k++)runway++;
        const exits=dirs.filter(([dx,dy])=>free(x+dx,y+dy)).length;
        const tx=enemy?enemy.x+dirs[enemy.dir][0]*3:cols/2,ty=enemy?enemy.y+dirs[enemy.dir][1]*3:rows/2;
        const closing=Math.abs(r.x-tx)+Math.abs(r.y-ty)-Math.abs(x-tx)-Math.abs(y-ty);
        const weights=TRON_POLICIES[r.policy];
        const score=closing*r.aggression*weights[0]+runway*weights[1]+exits*weights[2]-(exits===0?weights[3]:0)+random()*2.4;
        if(score>best){best=score;dir=d;}
      }
      return {x:r.x+dirs[dir][0],y:r.y+dirs[dir][1],dir};
    });
    const dead=moves.map((m,i)=>m!==null&&(!free(m.x,m.y)||moves.some((n,j)=>j!==i&&n!==null&&n.x===m.x&&n.y===m.y)));
    moves.forEach((m,i)=>{const r=riders[i];if(!m)return;
      if(dead[i]){crashes++;r.alive=false;if(bursts.length<32)bursts.push({x:r.x,y:r.y,age:0,color:r.color});}
      else{Object.assign(r,m);r.score++;cells[index(m.x,m.y)]=i+1;}
    });
    const alive=riders.map((r,i)=>r.alive?i:-1).filter(i=>i>=0);
    // Exactly one champion; simultaneous elimination or timeout uses a seeded draw.
    if(alive.length<=1||roundTicks>=180){
      winner=choose(alive.length?alive:before);riders[winner].wins++;roundsFinished++;hold=practice?1:30;
      // Credit observed survival and genuine sole-survivor victories, never the random trophy.
      if(learning)riders.forEach((r,i)=>learning.riders[i].observe(r.policy,.8*r.score/Math.max(1,roundTicks)+(alive.length===1&&alive[0]===i?.2:0)));
      if(lifecycle&&learning)riders.forEach((r,i)=>{if(r.slot!==undefined&&r.generation!==undefined)recordCivilizationArena(learning.civilization,r.slot,r.generation,r.score/Math.max(1,roundTicks),alive.length===1&&alive[0]===i,r.policy);});
    }
  }
  startRound();
  return {cols,rows,cells,riders,bursts,step,get crashes(){return crashes;},get ticks(){return ticks;},get round(){return round;},get roundTicks(){return roundTicks;},get winner(){return winner;},get roundsFinished(){return roundsFinished;}};
}

/** Original glyph constructions; actual World ownership remains in the existing bank. */
function createMatrixEmergence(c:Ctx,w:number,h:number,seed:number,intensity:SceneIntensity,avatarUrl?:string){
 const N=intensity==='low'?26:intensity==='high'?58:42,chars='0123456789ABCDEFアイウエオカキクケコ';
 let portrait:Uint8Array|undefined;
 if(avatarUrl&&typeof Image!=='undefined'&&typeof document!=='undefined'){const img=new Image();img.onload=()=>{try{const canvas=document.createElement('canvas');canvas.width=canvas.height=N;const ctx=canvas.getContext('2d');if(!ctx)return;ctx.drawImage(img,0,0,N,N);const data=ctx.getImageData(0,0,N,N).data;portrait=Uint8Array.from({length:N*N},(_,i)=>Math.round(data[i*4+3]/255*(.35+.65*(data[i*4]+data[i*4+1]+data[i*4+2])/765)*255));}catch{/* use original procedural silhouette */}};img.src=avatarUrl;}
 const ellipse=(x:number,y:number,cx:number,cy:number,rx:number,ry:number)=>((x-cx)/rx)**2+((y-cy)/ry)**2<1;
 const person=(x:number,y:number)=>ellipse(x,y,0,-.67,.17,.21)||(Math.abs(x)<.30-Math.max(0,y+.3)*.17&&y>-.45&&y<.28)||(Math.abs(Math.abs(x)-.33)<.08&&y>-.39&&y<.24)||(Math.abs(Math.abs(x)-.14)<.105&&y>=.24&&y<.94);
 const mask=(kind:number,x:number,y:number,ix:number,iy:number)=>{if(kind===0){const face=ellipse(x,y,0,-.09,.64,.84);return face?((ellipse(x,y,-.25,-.25,.13,.065)||ellipse(x,y,.25,-.25,.13,.065)||ellipse(x,y,0,.35,.26,.07))?.12:.5+.38*Math.max(0,1-Math.abs(x)*1.5)):0;}
 if(kind===1)return person(x,y)? .85:0;
 if(kind===2)return portrait?portrait[iy*N+ix]/255:(person(x,y)? .85:0);
 if(kind===3)return [-.55,0,.55].some((p,j)=>person((x-p)*2.5,(y-.12+j%2*.22)*1.1))?.8:0;
 if(kind===4){const tower=Math.floor((x+1)*3.5),top=[-.25,-.65,-.4,-.92,-.56,-.17,-.72][Math.max(0,Math.min(6,tower))];return y>top&&y<.9&&Math.abs(((x+1)*3.5)%1-.5)<.42?((ix%3===0||iy%4===0)?.95:.35):0;}
 const r=Math.hypot(x,y),a=Math.atan2(y,x);return (r<.78&&r>.6)||Math.abs(Math.sin(a*6))*r<.075&&r<.8?.8:0;};
 return (t:number)=>{const cycle=Math.floor(t/19),phase=t%19;const population=latestLearningBank?.civilization.citizens.length??0;const choices=population?[0,1,2,3,4,5]:[0,1,2,4,5];const kind=choices[((seed>>>0)+cycle)%choices.length];const alpha=Math.max(0,Math.min(1,(phase-2)/4,(17-phase)/4));if(alpha<=0)return 0;const step=Math.max(2,Math.min(w*.72,h*.79)/N),left=w*.52-N*step/2,top=h*.49-N*step/2;
 c.save();c.textAlign='center';c.textBaseline='middle';c.font=`${Math.max(5,step*.91)}px monospace`;
 for(let iy=0;iy<N;iy++)for(let ix=0;ix<N;ix++){const x=(ix+.5)/N*2-1,y=(iy+.5)/N*2-1,m=mask(kind,x,y,ix,iy);if(m<.12)continue;const hash=((ix*73+iy*137+cycle*31)%101)/101;if(hash>alpha*.85+.15)continue;const drift=(1-alpha)*Math.sin(ix*1.7+iy*.9)*step*3;c.globalAlpha=Math.min(1,alpha*(.35+.65*m));c.fillStyle=m>.72?'#c5ffda':'#30df84';c.fillText(chars[(ix*13+iy*7+Math.floor(t*5))%chars.length],left+ix*step,top+iy*step+drift);}
 c.globalAlpha=alpha*.85;c.font=`${Math.max(9,Math.min(14,w/65))}px monospace`;c.fillStyle='#a6ffbd';c.fillText(['FACE / PROCEDURAL','CITIZEN / SYMBOLIC','SARAH AVATAR / AGENTX MOTIF','CITIZENS / SYMBOLIC','CITY / SYMBOLIC','OBJECT / PROCEDURAL'][kind],w*.52,Math.max(12,top-step*1.3),w*.95);c.restore();return alpha;};
}

export function createScene(c: Ctx, id: ThemeSceneId, w: number, h: number, seed: number, intensity: SceneIntensity, audio?: SceneAudio, learning?: ThemeLearningSession, observer=false, matrixAvatarUrl?:string): Render {
  if(w<48||h<48) return ()=>{c.fillStyle=id==='light'?'#91c9f0':'#05101a';c.fillRect(0,0,w,h);};
  const random=rng(seed), density=intensity==='low'?.55:intensity==='high'?1.25:1;
  const range=(min:number,max:number)=>min+random()*(max-min);
  if(id==='hacktheplanet')return (t)=>drawHtp(c,w,h,t,intensity,learning?.htp??latestLearningBank?.htp);
  if(id==='matrix') {
    const emergence=createMatrixEmergence(c,w,h,seed,intensity,matrixAvatarUrl);
    const size=Math.max(10,Math.round(w/108));
    const columns=Array.from({length:Math.max(1,Math.min(120,Math.ceil(w/size)))},()=>({y:range(-h,h),speed:range(45,155)*density,length:Math.floor(range(6,22)),offset:Math.floor(range(0,1000))}));
    const chars='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZアイウエオカキクケコサシスセソ';
    let nextPulse=9, lastPractice=0, glyphEpoch=-1,glyphText="GLYPH LAB / AWAITING SAMPLE";
    const patterns=createPatternGame(seed^0x819,learning?.pattern);
    return (t,dt)=>{
      if(learning&&dt>0&&t-lastPractice>=.4){patterns.step();lastPractice=t;}
      const activeBank=learning??latestLearningBank,summary=themeLearningSummary(activeBank), stage=Math.min(1,Math.log10(1+summary.total)/6), visible=Math.max(1,Math.floor(columns.length*(.42+.58*stage)));
      if(t>=nextPulse){nextPulse=t+range(12,24);audio?.('pulse');}
      c.fillStyle='#010604'; c.fillRect(0,0,w,h);glow(c,w*(.5+.3*Math.sin(t*.05)),h*.45,w*.65,'rgba(0,100,47,.16)','rgba(0,0,0,0)'); c.font=`${size-1}px monospace`; c.textBaseline='top';
      columns.forEach((col,i)=>{col.y+=col.speed*dt*(1+stage*.8);if(i>=visible)return;if(col.y>h+col.length*size){col.y=-size;col.speed=range(45,155)*density;}
        for(let j=0;j<col.length;j++){const y=col.y-j*size;if(y< -size||y>h)continue; const n=(col.offset+j*13+Math.floor(t*6)+i*7)%chars.length;
          c.fillStyle=j===0?'#caffde':`rgba(0,${Math.round(130+110*(1-j/col.length))},80,${.12+.7*(1-j/col.length)})`;c.fillText(chars[n],i*size,y);}
      });
      const shape=Math.floor(t/14)%4, blend=stage*(.35+.65*Math.sin(t*Math.PI/14)**2)*(1-emergence(t));
      c.save();c.globalAlpha=blend;c.strokeStyle='#8effb4';c.lineWidth=1.2;
      const cx=w*.54,cy=h*.46,r=Math.min(w,h)*(.14+.13*stage);
      if(shape===0){for(let j=0;j<8;j++){c.beginPath();c.ellipse(cx,cy,r*Math.abs(Math.cos(j*Math.PI/8+t*.17))+2,r,0,0,TAU);c.stroke();}}
      else if(shape===1){let x=cx,y=cy;for(let j=1;j<=180;j++){const a=j*.24,rr=r*j/180;const nx=cx+Math.cos(a+t*.3)*rr,ny=cy+Math.sin(a+t*.3)*rr;line(c,x,y,nx,ny);x=nx;y=ny;}}
      else if(shape===2){for(let j=0;j<12;j++){const a=j*TAU/12+t*.1,b=(j*5+3)*TAU/12+t*.1;line(c,cx+Math.cos(a)*r,cy+Math.sin(a)*r,cx+Math.cos(b)*r,cy+Math.sin(b)*r);}}
      else {c.font=`${Math.max(13,r*.12)}px monospace`;c.fillStyle='#c8ffda';c.textAlign='center';c.fillText(patterns.values.join('  ')+'  →  '+(patterns.games?patterns.prediction:'?'),cx,cy);}
      c.restore();
      const epoch=Math.floor(t/5);if(epoch!==glyphEpoch){glyphEpoch=epoch;const label=((seed>>>0)+epoch)%26, pixels=ocrRaster(label,rng(seed^epoch^0x4f4352),.12),pred=(matrixVerifiedOcr??activeBank?.ocr)?.predict(pixels)??-1;glyphText=`${matrixVerifiedOcr?'RETAINED OCR':'PRACTICE OCR'} · READ ${pred<0?'?':OCR_ALPHABET[pred]} / TARGET ${OCR_ALPHABET[label]}`;}
      c.font=`${Math.max(9,Math.min(13,w/55))}px monospace`;c.fillStyle='#b2ffce';c.fillText(glyphText,10,h-34,w-20);
      c.font='12px monospace';c.fillStyle='#a6ffbd';c.fillText(`PATTERN ${patterns.correct}/${patterns.games} · GLYPH LAB ${summary.ocrCorrect}/${summary.ocrTrials} · LOCAL SIMULATION`,10,h-18,w-20);
    };
  }
  if(id==='tron') {
    const cols=Math.max(22,Math.min(100,Math.round(w/15))),rows=Math.max(14,Math.min(62,Math.round(h/15)));
    const count=intensity==='low'?4:intensity==='high'?8:6;
    const a=createLightcycleArena(cols,rows,seed,count,learning);
    // Separate seeded practice arena; never alters visible board or triggers audio.
    const practice=learning?createLightcycleArena(cols,rows,seed^0x61a0c9,count,learning,true):undefined;
    let elapsed=0, arcadeClock=0,mode=0,modeSince=0,modeHold=0; const sx=w/cols,sy=h/rows, cell=Math.min(sx,sy);
    const bugs=createPacGame(seed^0x42,learning?.pacman,learning?.riders,learning?.pacProgress,learning?.gridBugs??true), tanks=createFalkenMaze(seed^0x43,learning?.maze,learning?.riders), cone=createSpaceGame(seed^0x44,learning?.space);
    const pattern=createPatternGame(seed^0x45,learning?.pattern);
    return (t,dt)=>{
      if(practice&&dt>0){const stop=performance.now()+1;for(let i=0;i<16&&performance.now()<stop;i++)practice.step();}
      // Keep championship state during rotations; original arena resumes afterwards.
      if(modeHold&&t>=modeHold){mode=(mode+1)%5;modeSince=t;modeHold=0;arcadeClock=elapsed=0;}
      if(mode!==0){
        arcadeClock+=dt;while(arcadeClock>=.12){arcadeClock-=.12;if(modeHold)break;const g=[bugs,tanks,cone,pattern][mode-1],before=g.games;g.step();if(t-modeSince>=32&&g.games>before){modeHold=t+1.4;break;}}
        sky(c,w,h,'#02091c','#051d30');c.strokeStyle='#124464';c.lineWidth=1;for(let x=0;x<w;x+=32)line(c,x,0,x,h);for(let y=0;y<h;y+=32)line(c,0,y,w,y);
        const title=['','I/O TOWER / GRID BUGS','BATTLE GRID / TANK NAVIGATION','MCP CONE / TIMING & AVOIDANCE','DIGITAL DISC / PATTERN RECOGNITION'][mode];
        c.fillStyle='#a4efff';c.font=`bold ${Math.max(13,w*.017)}px monospace`;c.fillText(title+' // ORIGINAL SIMULATION',15,26,w-30);
        if(mode===1||mode===2){const g=mode===1?bugs:tanks;const size=Math.min(w*.76/g.width,h*.77/g.height),ox=(w-size*g.width)/2,oy=(h-size*g.height)/2;const cells=mode===1?bugs.walls:tanks.cells;for(let i=0;i<cells.length;i++){const x=ox+i%g.width*size,y=oy+Math.floor(i/g.width)*size;if(cells[i]===1){c.fillStyle='#164c78';c.fillRect(x,y,size-1,size-1);}else if(mode===1&&bugs.pellets[i])dot(c,x+size/2,y+size/2,size*.09,'#72ddf8');}
          const point=(p:number,color:string)=>{const x=ox+(p%g.width+.5)*size,y=oy+(Math.floor(p/g.width)+.5)*size;glow(c,x,y,size*.75,color+'66','rgba(0,0,0,0)');dot(c,x,y,size*.37,color);};if(mode===1){point(bugs.pos,'#25dfff');bugs.ghosts.forEach((p,i)=>{const a=bugs.bugAgents[i];point(p,a.color);c.font=`bold ${Math.max(8,size*.38)}px monospace`;c.fillStyle='#fff0dc';c.textAlign='center';c.fillText(String(i+1),ox+(p%g.width+.5)*size,oy+(Math.floor(p/g.width)+.65)*size);c.textAlign='left';});
          const font=Math.max(9,Math.min(13,w*.010));c.font=`${font}px monospace`;const agents=bugs.bugAgents,legendWidth=(w-30)/agents.length;agents.forEach((a,i)=>{const x=15+i*legendWidth;c.fillStyle=a.color;c.fillText(`B${i+1} ${a.name} / P${a.policy+1}`,x,h-58,legendWidth-5);c.fillText(`SPD ${a.speed.toFixed(2)} / SKILL ${a.skill.toFixed(2)}`,x,h-44,legendWidth-5);c.fillText(`CATCH ${a.catches}`,x,h-30,legendWidth-5);});}else{point(tanks.position,'#26cfff');point(tanks.goal,'#ffd774');}c.font=`bold ${Math.max(13,w*.017)}px monospace`;c.fillText(mode===1?`CLEARS ${bugs.wins}/${bugs.games} / SCORE ${bugs.score}`:`COURSES ${tanks.successes}/${tanks.games}`,15,h-18,w-30);
        }else if(mode===3){const cx=w*.5,cy=h*.49,r=Math.min(w,h)*.39;for(let j=0;j<5;j++){c.strokeStyle='#257bb2';c.beginPath();c.arc(cx,cy,r*(.2+j*.2),0,TAU);c.stroke();}cone.objects.forEach(o=>{const a=(o.lane-2)*.48+Math.PI/2;dot(c,cx+Math.cos(a)*r*o.y,cy+Math.sin(a)*r*o.y,6,'#ff9e55');});const a=(cone.ship-2)*.48+Math.PI/2;dot(c,cx+Math.cos(a)*r*.94,cy+Math.sin(a)*r*.94,9,'#37deff');c.fillText(`SURVIVAL ${cone.score} / EPISODES ${cone.games}`,15,h-18,w-30);
        }else{const r=Math.min(w,h)*.33;for(let j=0;j<6;j++){const a=j*TAU/6+t*.2,x=w*.5+Math.cos(a)*r,y=h*.5+Math.sin(a)*r;dot(c,x,y,r*.12,'#146494');c.fillStyle='#c0f4ff';c.textAlign='center';c.fillText(String(pattern.values[j]??'?'),x,y+5);}c.textAlign='left';c.fillText(`NEXT ${pattern.prediction} / MATCHES ${pattern.correct}/${pattern.games}`,15,h-18,w-30);}
        return;
      }
      elapsed+=dt;while(elapsed>=.085&&!modeHold){const before=a.crashes,finished=a.roundsFinished;a.step();elapsed-=.085;if(a.crashes>before)audio?.('crash');if(a.roundsFinished>finished){audio?.('winner');if(t-modeSince>=32){modeHold=t+1.4;break;}}}
      sky(c,w,h,'#010414','#041e35');glow(c,w*.5,h*.45,w*.65,'rgba(0,130,220,.21)','rgba(0,110,180,0)');
      c.strokeStyle='rgba(38,185,255,.14)';c.lineWidth=.7;
      for(let x=0;x<=cols;x++)line(c,x*sx,0,x*sx,h);for(let y=0;y<=rows;y++)line(c,0,y*sy,w,y*sy);
      for(let i=0;i<a.cells.length;i++){const v=a.cells[i];if(!v)continue;const x=(i%cols)*sx,y=Math.floor(i/cols)*sy,color=a.riders[v-1].color;
        c.fillStyle=color+'30';c.fillRect(x,y,sx,sy);c.fillStyle=color+'b0';c.fillRect(x+sx*.21,y+sy*.21,sx*.58,sy*.58);}
      a.riders.forEach(r=>{if(!r.alive)return;const x=(r.x+.5)*sx,y=(r.y+.5)*sy;
        c.save();c.translate(x,y);c.rotate(r.dir*Math.PI/2);c.shadowColor=r.color;c.shadowBlur=cell*1.4;
        c.fillStyle=r.color;c.beginPath();c.moveTo(cell*.61,0);c.lineTo(cell*.12,-cell*.34);c.lineTo(-cell*.48,-cell*.31);c.lineTo(-cell*.65,0);c.lineTo(-cell*.48,cell*.31);c.lineTo(cell*.12,cell*.34);c.closePath();c.fill();
        c.fillStyle='#04101e';c.fillRect(-cell*.39,-cell*.18,cell*.6,cell*.36);c.fillStyle='#e6fbff';c.fillRect(cell*.15,-cell*.10,cell*.37,cell*.2);c.restore();
        c.fillStyle=r.color;c.font=`${Math.max(9,cell*.68)}px monospace`;c.fillText(r.agent,x+cell*.7,y-cell*.7);});
      a.bursts.forEach(b=>{const x=(b.x+.5)*sx,y=(b.y+.5)*sy;c.strokeStyle=b.color;c.globalAlpha=1-b.age/13;c.lineWidth=2;c.beginPath();c.arc(x,y,(b.age+1)*cell*.45,0,TAU);c.stroke();for(let j=0;j<12;j++){const ang=j*TAU/12+b.age*.07;const d=(b.age+1)*cell*.27;dot(c,x+Math.cos(ang)*d,y+Math.sin(ang)*d,1.8,b.color);}c.globalAlpha=1;});
      const font=Math.max(11,Math.min(16,w/70));c.font=`bold ${font}px monospace`;c.fillStyle='#bcecff';c.textBaseline='top';c.fillText(`LIGHTCYCLE CHAMPIONSHIP // ROUND ${a.round} // SIMULATION`,12,12);
      a.riders.forEach((r,i)=>{c.fillStyle=r.color;c.fillText(`${r.agent} : ${r.wins} ${r.alive?'ACTIVE':'OUT'}${learning?' / POLICY '+(r.policy+1):''}`,12,34+i*(font+3));});
      if(learning){c.fillStyle='#bcecff';c.fillText(`RAM LEARNING / ${a.roundsFinished+(practice?.roundsFinished??0)} TRIAL ROUNDS`,12,h-font-10);}
      if(a.winner>=0){const r=a.riders[a.winner];c.fillStyle='#020b1cdd';c.fillRect(w*.19,h*.41,w*.62,h*.17);c.strokeStyle=r.color;c.strokeRect(w*.19,h*.41,w*.62,h*.17);c.textAlign='center';c.font=`bold ${Math.max(15,w*.028)}px monospace`;c.fillStyle=r.color;c.fillText(`${r.agent} WINS ROUND ${a.round}`,w*.5,h*.44);c.font=`${font}px monospace`;c.fillText('NEXT ARENA FORMING',w*.5,h*.52);c.textAlign='left';}
      c.textBaseline='alphabetic';
    };
  }
  if(id==='dark') {
    // Simulated Voyager-style camera pilot; no real ephemerides or telemetry.
    const stars=Array.from({length:Math.round(420*density)},()=>({x:range(-1,1),y:range(-1,1),z:range(.07,1),r:range(.45,1.35),tint:random()<.2?'#abcaff':'#fff6df'}));
    const bodies=[{name:'JUPITER-LIKE GIANT',color:'#d8ae83',bands:true,ring:false},{name:'SATURN-LIKE RING WORLD',color:'#d8c29a',bands:true,ring:true},{name:'ICE GIANT',color:'#85c6e1',bands:true,ring:false},{name:'ROCKY EXOPLANET',color:'#a88465',bands:false,ring:false},{name:'BLUE OCEAN WORLD',color:'#579bc9',bands:false,ring:false}];
    const rocks=Array.from({length:Math.round(16*density)},()=>({x:range(-1,1),y:range(-1,1),z:range(.12,1),r:range(3,10),phase:range(0,TAU)}));
    let age=0,pass=0, target=Math.floor(random()*bodies.length),heading=range(0,TAU), tilt=range(-.16,.16), comet=range(4,14);
    const duration=22; const dust=Array.from({length:48},()=>({x:random(),y:random(),r:range(1,3),p:range(0,TAU)}));
    const pilot=createVoyagerPilot(seed^0x725,learning?.pilotSpatial);
    const worldPilot=createPathfinderFlight(seed^0x425,undefined,!!learning);let cycle=0,obstacleStage=-1,obstacles=new Set<number>(),homesKey="";let worldSnapshot:ReturnType<typeof getCivilizationVisualSnapshot>|undefined,refreshAt=0;
    return(t,dt)=>{
      cycle=(cycle+dt)%110;
      if(cycle>=66){if(!worldSnapshot||t>=refreshAt){worldSnapshot=getCivilizationVisualSnapshot();refreshAt=t+1;}const snap=worldSnapshot,key=snap.homes.join(',');if(obstacleStage!==snap.stage||homesKey!==key){obstacles=regionObstacles(settlementLayout(snap).blocked,snap.stage,snap.homes);obstacleStage=snap.stage;homesKey=key;}
        const actual=getPathfinderObservation();if(!actual)worldPilot.step(dt,obstacles,sampleRegionalWeather(snap.tick).precipitation);const f=actual??worldPilot.snapshot(),p=getRegionProjection();
        sky(c,w,h,'#071b2b','#153d36');const px=(x:number)=>w*.12+(x/WORLD_CELL+(WORLD_WIDTH-1)/2-REGION.minX)/(REGION.maxX-REGION.minX)*w*.76,py=(z:number)=>h*.12+(z/WORLD_CELL+(WORLD_DEPTH-1)/2-REGION.minZ)/(REGION.maxZ-REGION.minZ)*h*.76;
        c.strokeStyle='#4b7681';c.lineWidth=1;for(let i=0;i<11;i++){line(c,w*.12+i*w*.076,h*.12,w*.12+i*w*.076,h*.88);line(c,w*.12,h*.12+i*h*.076,w*.88,h*.12+i*h*.076);}
        c.fillStyle='#5e8ca2';for(const s of REGION_SITES){const [x,,z]=regionPosition(s.cell);dot(c,px(x),py(z),3,'#9deac7');c.font='10px monospace';c.fillText(s.name,px(x)+5,py(z)-5,Math.max(30,w*.15));}
        if(p?.source==='observed'){for(const a of p.citizens??[]){const [x,,z]=regionPosition(a);dot(c,px(x),py(z),1.5,'#95bb8b');}}
        c.strokeStyle='#f7cc86';line(c,px(f.x),py(f.z),px(f.goalX),py(f.goalZ));c.save();c.translate(px(f.x),py(f.z));c.rotate(-f.yaw);c.fillStyle='#dcf7ff';c.beginPath();c.moveTo(0,10);c.lineTo(-6,-7);c.lineTo(0,-3);c.lineTo(6,-7);c.closePath();c.fill();c.restore();
        c.font=`${Math.max(10,Math.min(15,w/85))}px monospace`;c.fillStyle='#c6f8ff';c.fillText(`PATHFINDER / WORLD MATRIX / ${actual?'LIVE WORLD PROJECTION':'LOCAL ROUTING PRACTICE'}`,12,20,w-24);c.fillText(`${f.mission} > ${f.destination} / ${f.phase}`,12,40,w-24);c.fillText(`ALT ${f.y.toFixed(1)}  AIRSPEED ${f.airspeed.toFixed(1)}  YAW ${f.yaw.toFixed(2)}  PITCH ${f.pitch.toFixed(2)}  ROLL ${f.roll.toFixed(2)}`,12,h-36,w-24);c.fillText(`ARRIVALS ${f.completed} / REROUTES ${f.reroutes} / SIMULATED UNITS / NO NETWORK AUTHORITY`,12,h-16,w-24);return;}

      age+=dt;comet-=dt;if(age>=duration){age-=duration;pass++;target=(target+1+Math.floor(random()*(bodies.length-1)))%bodies.length;heading=(heading+range(.9,2.7))%TAU;tilt=range(-.16,.16);audio?.('flyby');}
      const baseX=Math.sin(t*.12)*.17+Math.cos(heading)*.08,baseY=Math.sin(t*.09+heading)*.17+Math.sin(heading)*.08+tilt;
      pilot.step(baseX,baseY,rocks.filter(o=>o.z<.35),dt);
      const cameraX=baseX+pilot.x,cameraY=baseY+pilot.y;
      const focal=Math.min(w,h)*.68, cx=w*.5,cy=h*.5;
      sky(c,w,h,'#01020a','#090d24');glow(c,w*.22,h*.72,w*.58,'rgba(71,46,120,.20)','rgba(0,0,0,0)');glow(c,w*.8,h*.12,w*.45,'rgba(23,71,123,.13)','rgba(0,0,0,0)');
      stars.forEach(s=>{const old=s.z;s.z-=dt*.105;if(s.z<.065){s.z=1;s.x=range(-1,1);s.y=range(-1,1);}const x=cx+(s.x-cameraX)*focal/s.z,y=cy+(s.y-cameraY)*focal/s.z;if(x<0||x>w||y<0||y>h)return;c.strokeStyle=s.tint+'65';c.lineWidth=Math.min(2,s.r/s.z*.5);if(old>s.z)line(c,cx+(s.x-cameraX)*focal/old,cy+(s.y-cameraY)*focal/old,x,y);dot(c,x,y,Math.min(2.6,s.r/s.z*.48),s.tint);});
      dust.forEach(o=>dot(c,(o.x*w+t*5)%w,o.y*h,o.r,`rgba(149,174,245,${.12+.08*Math.sin(t+o.p)})`));
      const b=bodies[target],progress=age/duration,z=1.25-progress*1.01, r=Math.min(h*.77,h*.115/z),x=cx+Math.cos(heading)*(w*.12+progress*w*.43)-cameraX*w*.22,y=cy+Math.sin(heading)*(h*.12+progress*h*.48)-cameraY*h*.22;
      if(b.ring){c.save();c.translate(x,y);c.rotate(-.27);c.strokeStyle='#c9b79b99';c.lineWidth=r*.16;c.beginPath();c.ellipse(0,0,r*1.85,r*.48,0,0,TAU);c.stroke();c.restore();}
      glow(c,x,y,r*1.15,b.color+'45','rgba(0,0,0,0)');c.save();c.beginPath();c.arc(x,y,r,0,TAU);c.clip();
      const g=c.createLinearGradient(x-r,y-r,x+r,y+r);g.addColorStop(0,'#f6e6ce');g.addColorStop(.35,b.color);g.addColorStop(.72,b.color);g.addColorStop(1,'#050716');c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2);
      if(b.bands){for(let j=-6;j<=6;j++){c.strokeStyle=j%2?'#3f244033':'#fff0c045';c.lineWidth=r*.11;c.beginPath();c.ellipse(x,y+j*r*.14,r*1.18,r*.13,.08,0,TAU);c.stroke();}}else{for(let j=0;j<10;j++){const a=j*2.4+t*.025;glow(c,x+Math.cos(a)*r*.68,y+Math.sin(a)*r*.78,r*.22,'#23465388','rgba(0,0,0,0)');}}
      const shade=c.createRadialGradient(x-r*.4,y-r*.35,r*.12,x+r*.25,y+r*.15,r*1.15);shade.addColorStop(0,'rgba(0,0,0,0)');shade.addColorStop(.58,'rgba(0,0,0,0)');shade.addColorStop(1,'rgba(0,0,12,.87)');c.fillStyle=shade;c.fillRect(x-r,y-r,r*2,r*2);c.restore();
      for(let j=0;j<2;j++){const a=t*.16+j*2.8,mx=x+Math.cos(a)*r*(1.5+j*.4),my=y+Math.sin(a)*r*.75;dot(c,mx,my,Math.max(3,r*(.12-j*.035)),j?'#7e8c9c':'#b1ac9e');}
      rocks.forEach(o=>{o.z-=dt*.14;if(o.z<.08){o.z=1;o.x=range(-1,1);o.y=range(-1,1);}const xx=cx+(o.x-cameraX)*focal/o.z,yy=cy+(o.y-cameraY)*focal/o.z,rr=Math.min(26,o.r/o.z*.43);if(xx< -30||xx>w+30||yy< -30||yy>h+30)return;c.fillStyle='#807a79';c.beginPath();for(let j=0;j<7;j++){const a=j*TAU/7+t*.2+o.phase,rad=rr*(.7+.3*Math.sin(j*3+o.phase)**2);j?c.lineTo(xx+Math.cos(a)*rad,yy+Math.sin(a)*rad):c.moveTo(xx+Math.cos(a)*rad,yy+Math.sin(a)*rad);}c.closePath();c.fill();});
      if(comet<0){const p=-comet/3;if(p<1){const xx=w*(1.1-p*1.3),yy=h*(.15+p*.52);c.strokeStyle='#c1ebff99';c.lineWidth=2;line(c,xx,yy,xx+75,yy-26);glow(c,xx,yy,22,'#c6f4ffb0','rgba(0,0,0,0)');dot(c,xx,yy,3,'#fff');}else comet=range(8,17);}
      c.strokeStyle='#83b5e777';c.lineWidth=1;line(c,cx-26,cy,cx-7,cy);line(c,cx+7,cy,cx+26,cy);line(c,cx,cy-26,cx,cy-7);line(c,cx,cy+7,cx,cy+26);c.strokeRect(w-150,15,136,48);c.font='11px monospace';c.fillStyle='#b6d6ef';c.fillText(`X ${cameraX.toFixed(2)} Y ${cameraY.toFixed(2)}`,w-143,35);c.fillText(`PASS ${Math.round(age/duration*100)}%`,w-143,51);
      c.font=`${Math.max(10,w/95)}px monospace`;c.fillStyle='#b6d6ef';c.fillText(`VOYAGER II // SIMULATED CAMERA PILOT // FLYBY ${pass+1}`,14,24);c.fillText(`OBSERVING ${b.name}  •  ${progress<.5?'APPROACH':'DEPARTURE'}`,14,44);c.fillText(learning?`RAM PILOT LEARNING / ${pilot.trials} CLEARANCE TRIALS / NO TELEMETRY SAVED`:'LIVE ARTWORK / NO TELEMETRY RECORDED',14,h-16);
    };
  }
  if(id==='light') {
    const clouds=Array.from({length:7},()=>({x:range(-.2,1.2)*w,y:range(.08,.36)*h,r:range(.035,.085)*w,s:range(2,7)}));
    const grass=Array.from({length:Math.round(430*density)},()=>({x:random()*w,y:range(.67,1.02)*h,len:range(5,25)*h/600,phase:range(0,TAU),shade:random()<.5?'#557e3e':'#8ba950'}));
    const sunX=range(.2,.8)*w,phase=range(0,TAU);let nextChime=13,weather=0,lastWeather=0,nextWeather=6,weatherTrials=0,weatherCorrect=0;
    const rain=Array.from({length:Math.round(110*density)},()=>({x:random()*w,y:random()*h,s:range(100,240)}));
    const flowers=Array.from({length:Math.round(52*density)},()=>({x:random()*w,y:range(.79,1)*h,phase:range(0,TAU),color:random()<.5?'#f1d781':'#e9dbe9'}));
    const trees=Array.from({length:28},(_,i)=>({x:(i%2?range(.64,.95):range(.04,.37))*w,y:range(.61,.84)*h,r:range(.032,.066)*h,phase:range(0,TAU),kind:i%3}));
    const shrubs=Array.from({length:36},(_,i)=>({x:(i%2?range(.65,.98):range(.02,.35))*w,y:range(.76,.96)*h,r:range(.009,.023)*h,p:range(0,TAU)}));
    const wildlife=Array.from({length:20},(_,i)=>({phase:range(0,TAU),speed:range(.012,.04),lane:i%2,kind:i%4}));
    const fish=Array.from({length:16},()=>({p:range(0,TAU),speed:range(.07,.15),depth:range(.75,.94),offset:range(-.025,.025)}));
    let growthAge=observer?Math.min(3600,(learning?.civilization.tick??0)*2):0,nextCivilization=4;const civilization=learning?.civilization;
    function drawTree(o:typeof trees[number],growth:number,season:number,t:number){
      const r=o.r*growth,x=o.x,y=o.y,wind=Math.sin(t*.65+o.phase)*r*.10;
      c.strokeStyle='#604b35';c.lineWidth=Math.max(1,r*.16);line(c,x,y,x+wind,y-r*1.65);
      const palette=season===2?['#c89c49','#a66c38','#d6b45f']:season===3?['#577266','#6b897d','#83988b']:['#426b3c','#5d8847','#769d50'];
      if(o.kind===0){for(let k=0;k<3;k++){c.fillStyle=palette[k];c.beginPath();c.moveTo(x+wind,y-r*(2.8-k*.45));c.lineTo(x-r*(.45+k*.17),y-r*(1.6-k*.42));c.lineTo(x+r*(.45+k*.17),y-r*(1.6-k*.42));c.closePath();c.fill();}}
      else for(let k=0;k<5;k++)dot(c,x+wind+Math.cos(k*2.4)*r*.53,y-r*1.7+Math.sin(k*2.4)*r*.42,r*(.52+k*.03),palette[k%3]);
    }
    const hill=(base:number,amp:number,color:string,offset:number)=>{c.fillStyle=color;c.beginPath();c.moveTo(0,h);c.lineTo(0,base);for(let i=0;i<=48;i++){const x=i*w/48;c.lineTo(x,base+Math.sin(i*.15+offset)*amp+Math.sin(i*.29+offset)*amp*.27);}c.lineTo(w,h);c.closePath();c.fill();};
    return(t,dt)=>{if(!observer&&civilization&&dt>0&&t>=nextCivilization){nextCivilization=t+1;stepCivilization(civilization);}growthAge=Math.min(3600,growthAge+Math.max(0,dt));const stage=ecosystemStage(learning?.weather),season=civilization?Math.floor(civilization.tick/600)%4:Math.floor(t/85)%4,day=civilization?Math.max(0,Math.sin(Math.PI*((civilization.tick%300)*48/300-12)/24))*((civilization.tick%300)>=75&&(civilization.tick%300)<=225?1:0):.5+.5*Math.sin(t*.027+1);if(t>=nextWeather&&dt>0){const policy=learning?.weather.choose(random)??0;const predicted=[weather,(weather+1)%4,lastWeather,0][policy];const old=weather;weather=civilization?sampleRegionalWeather(civilization.tick).kind:sampleRegionalWeather(Math.floor(t/2)).kind;lastWeather=old;weatherTrials++;if(predicted===weather)weatherCorrect++;if(!observer)learning?.weather.observe(policy,predicted===weather?1:-1);nextWeather=t+5;}if(civilization)weather=sampleRegionalWeather(civilization.tick).kind;if(t>=nextChime){nextChime=t+range(20,38);audio?.('pulse');}sky(c,w,h,weather===3?'#253549':weather===2?'#637b8a':weather===1?'#a6b9cd':'#91c9f0',weather===3?'#566b7d':weather===2?'#a6b5b7':'#f7f4d6');const sunY=h*(.17+.035*Math.sin(t*.035+phase));glow(c,sunX,sunY,h*.38,'rgba(255,245,170,.54)','rgba(255,245,170,0)');dot(c,sunX,sunY,h*.045,'#fff5cb');
      clouds.forEach(o=>{const x=((o.x+t*o.s+w*.3)%(w*1.6))-w*.3;for(let i=0;i<4;i++)glow(c,x+i*o.r*.58,o.y+Math.sin(i)*o.r*.24,o.r,'rgba(255,255,255,.69)','rgba(255,255,255,0)');});
      // Regional landscape shares named destinations and the live avatar marker with the 3D viewport.
      if(regionProjection){c.fillStyle='#899aa5';for(let j=0;j<5;j++){const mx=w*(.64+j*.09),my=h*(.28+(j%3)*.04);c.beginPath();c.moveTo(mx-w*.13,h*.60);c.lineTo(mx,my);c.lineTo(mx+w*.15,h*.60);c.closePath();c.fill();c.fillStyle='#d4e0e2';c.beginPath();c.moveTo(mx-w*.034,my+h*.09);c.lineTo(mx,my);c.lineTo(mx+w*.035,my+h*.09);c.closePath();c.fill();c.fillStyle='#899aa5';}}
      hill(h*.57,h*.05,season===3?'#a9b8ac':'#a6bf75',phase);hill(h*.69,h*.065,season===2?'#a6a05d':'#739c58',phase+2);hill(h*.82,h*.04,'#547d3f',phase+4);
      trees.slice(0,4+stage*3).forEach((o,i)=>drawTree(o,Math.min(1.18,.27+(growthAge+i*.8)/90+stage*.045),season,t));
      c.beginPath();c.moveTo(w*.51,h*.60);c.bezierCurveTo(w*.35,h*.69,w*.62,h*.73,w*.34,h);c.lineTo(w*.62,h);c.bezierCurveTo(w*.82,h*.76,w*.46,h*.69,w*.54,h*.60);c.closePath();c.fillStyle=weather>=2?'#799aa1':'#8bc4d1';c.fill();c.strokeStyle='#f5ffff66';c.lineWidth=1;for(let j=0;j<10;j++){const p=(j*.1+t*.03)%1,y=h*(.69+p*.30),x=w*(.48+.09*Math.sin(p*5));line(c,x-w*.018,y,x+w*.018,y);}
      fish.slice(0,2+stage*2).forEach(o=>{const y=h*(o.depth+.018*Math.sin(t*o.speed*2+o.p)),x=w*(.49+o.offset+.015*Math.sin(t*o.speed+o.p)),r=Math.max(2,h*.006),direction=Math.cos(t*o.speed+o.p)>0?1:-1;c.fillStyle='#497e85aa';c.beginPath();c.ellipse(x,y,r*1.5,r*.52,0,0,TAU);c.fill();c.beginPath();c.moveTo(x-direction*r,y);c.lineTo(x-direction*r*2.2,y-r*.7);c.lineTo(x-direction*r*2.2,y+r*.7);c.closePath();c.fill();});
      shrubs.slice(0,4+stage*4).forEach(o=>{const r=o.r*Math.min(1,.3+growthAge/70+stage*.05);dot(c,o.x,o.y-r*.4,r,'#527943');dot(c,o.x+r*.5,o.y-r*.8,r*.75,'#80a653');});
      c.lineWidth=1;grass.forEach(g=>{if(g.x>w*.43&&g.x<w*.59&&g.y>h*.7)return;c.strokeStyle=g.shade;line(c,g.x,g.y,g.x+Math.sin(t*1.4+g.phase)*g.len*.4,g.y-g.len);});
      flowers.forEach(f=>{const x=f.x+Math.sin(t*1.5+f.phase)*3,y=f.y-7;c.strokeStyle='#527a42';line(c,f.x,f.y,x,y);dot(c,x,y,2.1,f.color);dot(c,x,y,.65,'#af8b38');});
      for(let j=0;j<Math.min(12,3+stage);j++){const x=(w*.12+j*w*.27+t*(9+j))%(w+24)-12,y=h*(.72+j*.035)+Math.sin(t*1.4+j)*h*.025,wing=2+3*Math.abs(Math.sin(t*8+j));c.fillStyle=j%2?'#efd18c':'#e1a4b6';c.beginPath();c.ellipse(x-wing*.5,y,wing,2,-.55,0,TAU);c.ellipse(x+wing*.5,y,wing,2,.55,0,TAU);c.fill();}
      for(let j=0;j<Math.min(10,2+stage);j++){const x=((t*(8+j*2)+j*w*.11)%(w*1.3))-w*.15,y=h*(.31+j*.032)+Math.sin(t*.7+j)*5;c.strokeStyle='#526b75';c.beginPath();c.moveTo(x-7,y-2);c.quadraticCurveTo(x-3,y-5+Math.sin(t*4+j)*3,x,y);c.quadraticCurveTo(x+3,y-5+Math.sin(t*4+j)*3,x+7,y-2);c.stroke();}
      wildlife.slice(0,Math.min(20,2+stage*2)).forEach(o=>{const x=w*((o.lane?.65:.04)+.30*(.5+.5*Math.sin(t*o.speed+o.phase))),y=h*(.70+.07*Math.sin(o.phase)),r=Math.max(3,h*(o.kind===1?.009:.015)),gait=t*5+o.phase,dir=Math.cos(t*o.speed+o.phase)>0?1:-1;
        c.save();c.translate(x,y);c.scale(dir,1);const col=['#73543a','#a5a092','#7e644a','#a76c4c'][o.kind];c.fillStyle=col;c.strokeStyle=col;c.lineWidth=Math.max(1,r*.12);c.beginPath();c.ellipse(0,0,r*1.45,r*.59,0,0,TAU);c.fill();
        const neck=o.kind===0?r*1.28:o.kind===1?r*.44:r*.78;line(c,r*.9,-r*.2,r*1.4,-neck);dot(c,r*1.5,-neck,r*.39,col);
        if(o.kind===0){line(c,r*1.45,-neck-r*.2,r*1.2,-neck-r*.8);line(c,r*1.55,-neck-r*.2,r*1.8,-neck-r*.75);}else if(o.kind===1){line(c,r*1.35,-neck,r*1.2,-neck-r*.8);line(c,r*1.55,-neck,r*1.7,-neck-r*.75);}else{line(c,-r,0,-r*1.9,-r*.5);}
        for(let k=0;k<4;k++){const a=-r+k*r*.62;line(c,a,r*.3,a+Math.sin(gait+k*Math.PI/2)*r*.4,r*(o.kind===1?.72:1.25));}c.restore();});
      if(civilization&&civilization.citizens.length){const s=civilization,palette=['#cba56a','#7894bf','#b27a79'],roles=['#638c38','#795548','#d18b33','#476eaa','#d24b58','#8964a6','#4a5868','#84613f','#96a63d','#3989a2','#536d60','#c28c34'];
        for(let f=0;f<3;f++){const a=s.factions[f],left=[.055,.70,.27][f]*w;for(let j=0;j<a.homes;j++){const bx=left+(j%4)*w*.032,by=h*(.64+Math.floor(j/4)*.042),z=Math.max(7,h*.022);c.fillStyle='#a0a89c';c.fillRect(bx-z*.15,by,z*1.9,z*.18);c.fillStyle=palette[f];c.fillRect(bx,by-z*1.2,z*1.6,z*1.2);c.fillStyle='#524b43';c.fillRect(bx-z*.12,by-z*1.32,z*1.84,z*.18);c.fillStyle='#514539';c.fillRect(bx+z*.63,by-z*.52,z*.32,z*.52);c.fillStyle='#d9edf2';for(const q of [.18,1.15]){c.fillRect(bx+z*q,by-z*.95,z*.27,z*.32);c.strokeStyle='#735c44';c.strokeRect(bx+z*q,by-z*.95,z*.27,z*.32);}}}
        for(const a of s.citizens){const x=w*a.x/1000,y=h*a.y/1000,z=Math.max(1.3,h*.0021),stride=Math.sin(t*5+a.id)*z*.75;dot(c,x,y-z*2,z*.85,'#d3a781');c.fillStyle=roles[a.work]||palette[a.faction];c.fillRect(x-z*.65,y-z,z*1.3,z*2.1);c.strokeStyle='#374151';c.lineWidth=Math.max(1,z*.55);line(c,x-z*.25,y+z,x-z*.5+stride,y+z*2.7);line(c,x+z*.25,y+z,x+z*.5-stride,y+z*2.7);c.strokeStyle='#b68b68';line(c,x-z*.65,y-z*.6,x-z*1.2-stride,y+z*.7);line(c,x+z*.65,y-z*.6,x+z*1.2+stride,y+z*.7);}
        const sum=(key:'food'|'wood'|'ore'|'tools'|'goods'|'wealth')=>s.factions.reduce((n,f)=>n+f[key],0);c.fillStyle='rgba(15,29,24,.88)';c.fillRect(10,10,Math.min(w-20,600),76);c.fillStyle='#e5f7df';c.font='12px monospace';c.textBaseline='top';const max=Math.min(w-32,585);c.fillText(`CIVILIZATION ${CIVILIZATION_STAGES[s.stage]} | CITIZENS ${s.citizens.length} | DAY ${s.tick}`,16,15,max);c.fillText(`TRADE ${s.trade} | DISPUTES ${s.disputes} | JOBS ${new Set(s.citizens.map(a=>a.work)).size}/12 | RETIRED ${s.retirements}`,16,33,max);c.fillText(`FOOD ${sum('food')}  WOOD ${sum('wood')}  ORE ${sum('ore')}  TOOLS ${sum('tools')}`,16,49,max);c.fillText(`GOODS ${sum('goods')}  TREASURY ${sum('wealth')}  HEALTH ${Math.round(s.factions.reduce((n,f)=>n+f.health,0)/3)}%`,16,65,max);c.textBaseline='alphabetic';}
      if(weather>=2){c.strokeStyle='#b7d8eb88';rain.forEach(o=>{const x=(o.x+t*25)%w,y=(o.y+t*o.s)%h;line(c,x,y,x-6,y+14);});}if(weather===3){c.fillStyle='#15203455';c.fillRect(0,0,w,h);}if(day<.4){c.fillStyle=`rgba(15,29,57,${(.4-day)*.9})`;c.fillRect(0,0,w,h);}
      if(regionProjection){const p=regionProjection,mw=Math.min(235,w*.27),mh=mw*.7,mx=w-mw-18,my=Math.max(100,h-mh-42),px=(x:number)=>mx+9+(x-REGION.minX)/(REGION.maxX-REGION.minX)*(mw-18),py=(z:number)=>my+25+(z-REGION.minZ)/(REGION.maxZ-REGION.minZ)*(mh-33);c.fillStyle='#183b32e8';c.fillRect(mx,my,mw,mh);c.fillStyle='#e5f7df';c.font='10px monospace';c.fillText('SARAH REGION · '+(p.source==='observed'?p.mode.toUpperCase():'CIVIC 2D'),mx+8,my+15,mw-16);c.strokeStyle='#78b7ca';c.lineWidth=2;line(c,px(11),py(REGION.minZ),px(11),py(115));for(const x of [-30,54])line(c,px(x),py(REGION.minZ),px(x),py(REGION.maxZ));for(const z of [-30,50])line(c,px(REGION.minX),py(z),px(REGION.maxX),py(z));for(const site of p.sites){dot(c,px(site.x),py(site.z),site.kind==='town'?3:1.6,'#d5c38b');if(site.kind==='town'){c.font='9px sans-serif';c.fillStyle='#f4ead1';c.fillText(site.name,Math.min(mx+mw-65,px(site.x)+4),py(site.z)-3,62);}}if(p.source==='observed'){for(const a of p.citizens??[])dot(c,px(a.x),py(a.z),a.walking?2:1.3,a.walking?'#a4e9c2':'#9db0a4');dot(c,px(p.x),py(p.z),4,'#f09ccb');}else{for(const a of civilization?.citizens??[])dot(c,mx+9+a.x/1000*(mw-18),my+25+a.y/1000*(mh-33),1.5,'#a4e9c2');}c.fillStyle='#fff';c.font='9px monospace';c.fillText(p.source==='observed'?'Sarah · visits '+p.visits+' · encounters '+p.encounters:'2D civic positions · not 3D tracking',mx+8,my+mh-4,mw-16);}
      c.fillStyle=weather>=2?'#e5f7ef':'#25472b';c.font='12px monospace';c.fillText(`SIM ECOSYSTEM / ${['SUNNY','CLOUDY','RAIN','STORM'][weather]} / ${['SPRING','SUMMER','AUTUMN','WINTER'][season]} / ECO LEVEL ${stage} / PREDICTIONS ${weatherCorrect}/${weatherTrials}`,12,h-17,w-24);
    };
  }
  if(id==='skynet') {
    let previous:CognitiveActivity|undefined, seen:CognitiveActivity|undefined, pulses:ActivityPulse[]=[], arrived=0;
    let worldSeen:WorldWitness,worldPulses:ActivityPulse[]=[],worldArrived=0;
    const coreNames=['Research','Compare','API','Vision','AdvCU','Governance','Thought','CORE entries'];
    const memoryNames=['QA reads','QA writes','History writes','Synapes'];
    const workGroups:ReadonlyArray<readonly [string,readonly string[]]>=[
      ['Models',['Local models','Model downloads']],['Image / mesh',['Image generation','World materials','Avatar evolution','3D meshes']],
      ['Video',['Video generation','Video editing']],['Visual library',['Reference study','Visual library','Media study']],
      ['SOBJE / vision',['Vision analysis','World SOBJE']],['SelfAware',['SelfAware','System indexing','System learning']],
      ['DL / REM',['DL lease','REM lease']],['Admission',['Study lease','Application lease']]
    ];
    const worldNames=['World tick','Citizens moving','Traveling','Meetings','Work tasks','Research jobs','Construction','Quests'];
    const clusters=[{title:'CORE CIRCUITS',names:coreNames,x:.25,y:.42},{title:'MEMORY OPERATIONS',names:memoryNames,x:.25,y:.78},
      {title:'BACKGROUND WORK',names:workGroups.map(v=>v[0]),x:.75,y:.42},{title:'WORLD MATRIX / SIMULATION',names:worldNames,x:.75,y:.78}];
    const maxNodes=intensity==='low'?68:intensity==='high'?160:112;
    const nodes=Array.from({length:maxNodes},(_,i)=>{const g=i%4,center=clusters[g],a=range(0,TAU),radius=Math.sqrt(random());return {g,x:center.x+Math.cos(a)*radius*.22,y:center.y+Math.sin(a)*radius*.16,phase:range(0,TAU),speed:range(.18,.48),radius:range(1.1,2.7)};});
    const links=nodes.flatMap((_,i)=>[1,3,9].map(k=>[i,(i+k)%maxNodes] as const));
    let stats=themeLearningSummary(learning),lastStats=-Infinity;
    return(t)=>{
      sky(c,w,h,'#09050d','#21070f');const activity=getThemeCognitiveActivity(),world=worldObservationChannel.activityWitness();
      if(t-lastStats>=1||t<lastStats){stats=themeLearningSummary(learning);lastStats=t;}
      if(activity!==seen){pulses=measuredActivity(previous,activity);previous=activity;seen=activity;arrived=t;if(pulses.some(p=>p.count>0))audio?.('pulse');}
      if(world?.observation!==worldSeen?.observation||world?.epoch!==worldSeen?.epoch){worldPulses=measuredWorldActivity(worldSeen,world);worldSeen=world;worldArrived=t;}
      const age=Math.max(0,t-arrived),worldAge=Math.max(0,t-worldArrived),stage=Math.min(1,Math.log10(1+stats.total)/6),visible=Math.min(maxNodes,Math.max(36,Math.round(maxNodes*(.55+.45*stage))));
      const cx=w*.50,cy=h*.59,scale=Math.min(w,h),font=Math.max(8,Math.min(13,w/89)),header=Math.max(9,Math.min(13,w/85)),row=header+3;
      const topH=row*9+14,footerH=row*2+8,top=topH+10,usable=Math.max(25,h-top-footerH-12);
      const py=(y:number)=>top+usable*(y-.25)/.84;
      glow(c,cx,cy,scale*.62,'rgba(145,17,48,.16)','rgba(145,17,48,0)');
      const positions=nodes.slice(0,visible).map(n=>({x:w*n.x+Math.cos(t*n.speed+n.phase)*scale*.023,y:py(n.y)+Math.sin(t*n.speed*.73+n.phase)*scale*.025}));
      c.lineWidth=.7;
      for(const [i,j] of links){if(i>=visible||j>=visible)continue;const a=positions[i],b=positions[j],wave=.5+.5*Math.sin(t*.65+nodes[i].phase+nodes[j].phase);if(Math.hypot(a.x-b.x,a.y-b.y)>scale*.48)continue;c.strokeStyle=`rgba(223,48,76,${.08+wave*.24})`;line(c,a.x,a.y,b.x,b.y);if((i+j)%8===0){const q=(t*.13+nodes[i].phase/TAU)%1;dot(c,a.x+(b.x-a.x)*q,a.y+(b.y-a.y)*q,1.4,'#c63456');}}
      positions.forEach((p,i)=>{const n=nodes[i],wave=.5+.5*Math.sin(t*1.25+n.phase);if(i%6===0)glow(c,p.x,p.y,12,`rgba(232,32,68,${.14+wave*.16})`,'rgba(232,32,68,0)');dot(c,p.x,p.y,n.radius*(.75+wave*.4),`rgba(240,68,93,${.28+wave*.5})`);});
      const groupMetric=(name:string):ActivityPulse|undefined=>{const keys=workGroups.find(g=>g[0]===name)?.[1];if(!keys)return;const measured=pulses.filter(p=>keys.includes(p.name));if(!measured.length)return;return {name,count:measured.reduce((a,p)=>a+p.count,0),rate:measured.reduce((a,p)=>a+p.rate,0),active:measured.reduce((a,p)=>a+p.active,0)};};
      const backendFiring=!!activity&&pulses.some(p=>p.active>0||(p.count>0&&age<2.5)),worldFiring=!!world&&!world.observation.worldPaused&&worldPulses.some(p=>p.active>0||(p.count>0&&worldAge<2.5));
      c.font=`${font}px monospace`;c.textAlign='center';
      clusters.forEach((g,i)=>{
        const isWorld=i===3,centerY=py(g.y),rx=w*(i===1?.17:.20),ry=Math.min(usable*.15,scale*.115);
        c.fillStyle=isWorld?'#83c4cf':'#e78b97';c.fillText(g.title,w*g.x,centerY-ry-19,w*.43);
        g.names.forEach((name,j)=>{
          const angle=-Math.PI/2+(j+.5)*TAU/g.names.length,x=w*g.x+Math.cos(angle)*rx,y=centerY+Math.sin(angle)*ry;
          const metric=isWorld?worldPulses.find(p=>p.name===name):i===2?groupMetric(name):pulses.find(p=>p.name===name);
          const active=metric?.active??0,delta=metric?.count??0,elapsed=isWorld?worldAge:age;
          const firing=(isWorld?!!world&&!world.observation.worldPaused:!!activity)&&(active>0||(delta>0&&elapsed<2.5));
          const light=isWorld?'#82f6ff':'#ffcf91',packet=isWorld?'#8ffaff':'#fff1b5';
          c.lineWidth=firing?2:1;c.strokeStyle=firing?(isWorld?'#339ead':'#ffbc80'):'#81404e';line(c,cx,cy,x,y);
          if(firing){glow(c,x,y,26,isWorld?'rgba(75,226,255,.38)':'rgba(255,171,95,.48)',isWorld?'rgba(75,226,255,0)':'rgba(255,171,95,0)');const count=Math.max(1,Math.min(7,delta||active));for(let k=0;k<count;k++){const q=(elapsed*.7+k/count)%1;dot(c,cx+(x-cx)*q,cy+(y-cy)*q,3,packet);}}
          dot(c,x,y,firing?7:4,firing?light:'#b34a5d');c.fillStyle=firing?light:'#e5a3ac';
          c.fillText(name,x,y-9,w*.135);
          const gauge=isWorld&&['Citizens moving','Traveling','Meetings'].includes(name);
          c.fillText(metric?(gauge?`${active} observed`:`${metric.rate.toFixed(1)}/s${active?' · '+active+' active':''}`):(isWorld&&world?.observation.worldPaused?'PAUSED':'—'),x,y+15,w*.135);
        });
      });
      glow(c,cx,cy,45,backendFiring?'rgba(255,185,100,.38)':worldFiring?'rgba(75,226,255,.38)':'rgba(219,35,66,.22)','rgba(219,35,66,0)');dot(c,cx,cy,20,backendFiring?'#bf673b':worldFiring?'#276e80':'#733044');c.fillStyle='#ffd0bf';c.fillText('GCAIOS',cx,cy+4);c.textAlign='left';
      const panelW=(w-24)/2,diag=activity?.diagnostics,chat=diag?.stages.chat,model=diag?.stages.model,research=diag?.stages.research,recovery=diag?.stages.recovery,compare=diag?.stages.compare,mcp=diag?.mcp;
      const metric=(m:CognitiveStageMetric|undefined,key:string)=>m?String(m.outcomes[key]??0):'—';
      const rate=pulses.filter(p=>coreNames.slice(0,7).includes(p.name)).reduce((n,p)=>n+p.rate,0);
      const entries=Object.entries(activity?.coreEntries??{}).sort((a,b)=>b[1].lastAt-a[1].lastAt);
      const latencies=Object.values(activity?.circuits??{}).flatMap(v=>v.lastMs===null?[]:[v.lastMs]),modelDetails=Object.entries(diag?.modelDetails??{});
      const entryText=(v:[string,{calls:number;lastAt:number}])=>new Date(v[1].lastAt).toLocaleTimeString()+' '+v[0].replace('SarahMemory','').replace('.py','')+' ×'+v[1].calls;
      const resource=activity?.resources,activeNames=pulses.filter(p=>p.active>0&&((activity?.workloads&&p.name in activity.workloads)||Object.values(THEME_LEASE_NAMES).some(v=>v===p.name)));
      const recent=pulses.filter(p=>p.count>0&&activity?.workloads&&p.name in activity.workloads);
      c.font=`${header}px monospace`;
      c.fillStyle='#100609ee';c.fillRect(8,8,panelW,topH);c.fillRect(panelW+16,8,panelW,topH);
      const left=[
        'SKYNET / LIVE ORGANISM TELEMETRY',
        activity?`LOCAL CORE · ${rate.toFixed(1)}/s CIRCUITS · Q ${activity.neuronQueue??'—'} · IN FLIGHT ${activity.neuronInFlight??'—'}`:'BACKEND TELEMETRY NOT OBSERVED',
        `CHAT ${metric(chat,'answered')}/${chat?.count??'—'} · MODELS ${metric(model,'hit')}/${model?.count??'—'} · ${model?.last??'—'}`,
        `RESEARCH ${research?.last??'—'} · COMPARE ${compare?.last??'—'} · RECOVERY ${recovery?.last??'—'}`,
        `MCP ${mcp?(mcp.ok?'PASS':'FAIL')+' / '+mcp.steps+' STEPS':'NOT OBSERVED'} · SYNAPES ${activity?.sampleCommits??'—'}`,
        `LAST CIRCUIT MAX ${latencies.length?Math.max(...latencies).toFixed(1)+' ms':'—'} · AGENT X ${activity?.organs.AgentX===true?'LOADED':'UNVERIFIED'}`,
        modelDetails.length?'LOCAL MODEL: '+modelDetails.map(([provider,v])=>provider+' '+v.reason).join(' / '):'LOCAL MODEL: NO PROVIDER RESULT OBSERVED',
        `MODEL LAST ${model?.lastMs??'—'} ms · SYNAPES CACHE ${activity?.synapesCache??'—'}`,
        'DIAGNOSTICS: 15 MIN WINDOW · CACHE ONLY'
      ];
      const v=world?.observation;
      const right=[
        'BACKGROUND & WORLD MATRIX',
        resource?`RESOURCE OWNER ${resource.lane?.toUpperCase()??'IDLE'} · FOREGROUND ${resource.foreground?'ACTIVE':resource.foreground_grace?'GRACE':'CLEAR'}`:'RESOURCE OWNER NOT OBSERVED',
        activity?.workloads?(activeNames.length?'ACTIVE: '+activeNames.map(p=>p.name+' ×'+p.active).join(' / '):'ACTIVE: NONE IN OBSERVED WORKERS'):'WORKER TELEMETRY NOT OBSERVED',
        recent.length?'RECENT STARTS: '+recent.map(p=>p.name+' +'+p.count).join(' / '):'RECENT WORKER STARTS: —',
        v?`WORLD ${v.worldPaused?'PAUSED':'ACTIVE SCENE'} · TICK ${v.tick} · CITIZENS ${v.observed}/${v.citizens}`:'WORLD SCENE NOT OBSERVED',
        v?`MOVING ${v.moving} · TRAVELING ${v.traveling} · MEETINGS ${v.meetings} · TASKS ${v.occupationalTasks??'—'}`:'NO FRESH WORLD WITNESS',
        entries.length?'RECENT CORE / '+entries.slice(0,2).map(entryText).join(' / '):'NO INSTRUMENTED CORE ENTRY OBSERVED',
        entries.slice(2,4).map(entryText).join(' / '),
        entries.slice(4,5).map(entryText).join(' / ')
      ];
      for(const [col,lines] of [[8,left],[panelW+16,right]] as const)lines.forEach((str,i)=>{c.fillStyle=i===0?'#ffb3ac':col!==8&&(i===4||i===5)?'#8ffaff':'#ffd0bf';c.fillText(str,col+6,8+row*(i+1),panelW-12);});
      c.fillStyle='#100609ee';c.fillRect(8,h-footerH,w-16,footerH);c.fillStyle='#c99190';
      c.fillText(`CORE LOADED ${activity?Object.values(activity.organs).filter(Boolean).length:'—'} · MEMORY FILES ${activity?Object.values(activity.memory??{}).filter(Boolean).length:'—'} · SIM POLICY UPDATES ${stats.total} (NOT TRAINING)`,14,h-footerH+row,w-28);
      c.fillText('RED = AMBIENT / GOLD = MEASURED BACKEND / CYAN = WORLD SIMULATION (NOT TENSOR ACTIVATIONS)',14,h-footerH+row*2,w-28);
    };
  }
  if(id==='hal2000') {
    const phase=range(0,TAU),x=w*.66,y=h*.45,r=Math.min(w,h)*.24;
    let next=range(8,16),phrase=-1,until=0;
    return(t)=>{sky(c,w,h,'#17171b','#050507');c.fillStyle='#222226';c.fillRect(x-r*1.43,0,r*2.86,h);c.fillStyle='#0d0d10';c.fillRect(x-r*1.25,0,r*2.5,h);
      c.strokeStyle='#33333a';c.lineWidth=1;for(let j=0;j<7;j++)line(c,0,h*j/6,w,h*j/6);
      glow(c,x,y,r*1.8,`rgba(220,12,24,${.12+.04*Math.sin(t*.6+phase)+Math.min(.35,halSensor.level*.5+halSensor.targets*.025)})`,'rgba(220,12,24,0)');
      for(let j=0;j<5;j++){dot(c,x,y,r*(1.22-j*.13),['#46464d','#101014','#35353b','#08080b','#3f090b'][j]);}
      glow(c,x,y,r*.63,'#ffb147','rgba(130,0,0,0)');dot(c,x,y,r*.105,'#ffdf97');glow(c,x-r*.24,y-r*.32,r*.15,'rgba(255,255,255,.48)','rgba(255,255,255,0)');
      c.strokeStyle='rgba(255,48,39,.35)';c.lineWidth=2;c.beginPath();c.arc(x,y,r*.86,t*.14+phase,t*.14+phase+1.1);c.stroke();
      if(t>=next){phrase=(phrase+1+Math.floor(random()*(HAL_PHRASES.length-1)))%HAL_PHRASES.length;until=t+6;next=t+range(18,34);if(!halSensor.camera&&!halSensor.mic)audio?.('hal',phrase);else until=0;}
      c.font=`${Math.max(11,w/90)}px monospace`;c.fillStyle='#f7a29b';c.fillText('HAL2000 // OPTICAL CONSOLE',12,24);c.fillText(`CAMERA ${halSensor.camera?'LIVE':'OFF'} / MIC ${halSensor.mic?'LIVE':'OFF'} / HUD TARGETS ${halSensor.targets}`,12,44,w-24);
      if(t<until&&phrase>=0){c.fillStyle='#150708e8';c.fillRect(w*.08,h*.82,w*.84,h*.12);c.textAlign='center';c.fillStyle='#ffcfbd';c.fillText(HAL_PHRASES[phrase],w*.5,h*.89,w*.79);c.textAlign='left';}
    };
  }
  if(id==='wargames') {
    const titles=['GAME DIRECTORY','CHESS','CHECKERS','BACKGAMMON / EXHIBITION','TIC-TAC-TOE','POKER / FIVE-CARD DRAW',"FALKEN’S MAZE",'SHA PREFIX LAB','GLOBAL THERMONUCLEAR WAR'];
    const chess=createChessGame(seed^11,learning?.chess),draughts=createDraughtsGame(seed^12,learning?.draughts),back=createBackgammonGame(seed^13,learning?.backgammon),poker=createPokerGame(seed^14,learning?.poker),maze=createFalkenMaze(seed^15,learning?.maze,learning?.riders),hash=createDigestPuzzle(seed^16,learning?.digest);
    const practice=learning?[createChessGame(seed^21,learning.chess),createDraughtsGame(seed^22,learning.draughts),createBackgammonGame(seed^23,learning.backgammon),createPokerGame(seed^24,learning.poker),createFalkenMaze(seed^25,learning.maze,learning.riders)]:[];
    const pong=createPongGame(seed^31,learning?.pong),pac=createPacGame(seed^32,learning?.pacman,learning?.riders,learning?.pacProgress),pattern=createPatternGame(seed^33,learning?.pattern),space=createSpaceGame(seed^34,learning?.space),world=createFictionalWorld(seed^35);
    const blackjack=createBlackjackGame(seed^51,learning?.blackjack),baccarat=createBaccaratGame(seed^52,learning?.baccarat),holdem=createHoldemGame(seed^53,learning?.holdem);const cardPractice=learning?[createBlackjackGame(seed^61,learning.blackjack),createBaccaratGame(seed^62,learning.baccarat),createHoldemGame(seed^63,learning.holdem)]:[];const cardTitles=[titles[5],'BLACKJACK / SIM','BACCARAT / SIM','TEXAS HOLD’EM / EXHIBITION'];let cardSlot=0,nextCardRotate=22,cardHold=0;const cards=[poker,blackjack,baccarat,holdem];
    const arcadePractice=learning?[createPongGame(seed^41,learning.pong),createPacGame(seed^42,learning.pacman,learning.riders,learning.pacProgress),createPatternGame(seed^43,learning.pattern),createSpaceGame(seed^44,learning.space)]:[];
    const rotating=['GAME DIRECTORY','PONG / TABLE TENNIS','PAC-MAN STYLE','PATTERN RECOGNITION','SPACE ARCADE','LOGIC PUZZLE'];const tttScores=[0,0,0];let tttLast=-1,slot=0,nextArcade=.1,nextRotate=14,nextWorld=.4,worldInterval=.8,worldPhaseStart=0,arcadeHold=0,arcadeStartGames=0;
    const cube=createCubePuzzle(seed^71,learning?.cube,learning?.cubeProgress),sudoku=createSudokuPuzzle(seed^72,learning?.sudoku,learning?.sudokuProgress),tetris=createTetrisPuzzle(seed^73,learning?.tetris,learning?.tetrisProgress),spatial=createSpatialChess(seed^74,learning?.spatialChess),go=createGoGame(seed^75,learning?.go),mahjong=createMahjongPuzzle(seed^76,learning?.mahjong);
    type RotationGame={step:(dt?:number)=>void;readonly ended:boolean};
    type PuzzleSlot={panel:number;games:{game:RotationGame;title:string;level:()=>number}[];index:number;since:number;hold:number;readonly show:boolean;readonly title:string;readonly puzzle:{level:number}};
    function makeSlot(panel:number,games:PuzzleSlot['games']):PuzzleSlot{return {panel,games,index:0,since:0,hold:0,get show(){return this.index!==0;},get title(){return this.games[this.index].title;},get puzzle(){return {level:this.games[this.index].level()};}};}
    const puzzleSlots=[makeSlot(2,[{game:draughts,title:'CHECKERS',level:()=>bankLevel(learning?.draughts)},{game:cube,title:'RUBIK CUBE / INVERSE DEMO',level:()=>cube.level},{game:go,title:'GO / AREA SCORING',level:()=>go.level}]),makeSlot(3,[{game:back,title:'BACKGAMMON / EXHIBITION',level:()=>bankLevel(learning?.backgammon)},{game:sudoku,title:'SUDOKU',level:()=>sudoku.level},{game:mahjong,title:'MAHJONG SOLITAIRE',level:()=>mahjong.level}]),makeSlot(6,[{game:maze,title:"FALKEN’S MAZE",level:()=>maze.level},{game:tetris,title:'TETRIS / FALLING BLOCKS',level:()=>tetris.level}]),makeSlot(1,[{game:chess,title:'CHESS',level:()=>chess.level},{game:spatial,title:'3D CHESS / 3-LAYER VARIANT',level:()=>spatial.level}])];
    const extraGames=new Map<RotationGame,()=>ReturnType<typeof createR11Game>|ReturnType<typeof createLanguageGame>>();
    R11_GAME_NAMES.forEach((name,i)=>{let instance:ReturnType<typeof createR11Game>|undefined;const get=()=>instance??(instance=createR11Game(name,seed^Math.imul(i+81,0x9e3779b9),learning?.r11Banks[i],learning?.r11Records[i]));const wrapper:RotationGame={get ended(){return get().ended;},step(){get().step();}};extraGames.set(wrapper,get);puzzleSlots[i%4].games.push({game:wrapper,title:name,level:()=>get().level});});
    LANGUAGE_GAME_NAMES.forEach((name,i)=>{let instance:ReturnType<typeof createLanguageGame>|undefined;const get=()=>instance??(instance=createLanguageGame(name,seed^Math.imul(i+109,0x9e3779b9),learning?.languageBanks[i],learning?.languageRecords[i],learning?.ocr,learning?.vocabulary));const wrapper:RotationGame={get ended(){return get().ended;},step(){get().step();}};extraGames.set(wrapper,get);puzzleSlots[i].games.push({game:wrapper,title:name,level:()=>get().level});});
    const rotationReferees=new Map<RotationGame,ReturnType<typeof createSimulationReferee>>();for(const a of puzzleSlots)for(const item of a.games)rotationReferees.set(item.game,createSimulationReferee());
    function guardedStep(g:RotationGame,dt?:number){return rotationReferees.get(g)!.guard(()=>{const validChess=()=>{if(g!==chess&&g!==spatial)return true;const game=g===chess?chess:spatial,b=game.board;return (b.length===(g===chess?64:75))&&(game.turn===1||game.turn===-1)&&b.every(v=>Number.isInteger(v)&&Math.abs(v)<=6)&&b.filter(v=>v===6).length===1&&b.filter(v=>v===-6).length===1;};if(!validChess())throw Error('invalid chess state');g.step(dt);if(!validChess())throw Error('invalid chess state');});}
    function advancePuzzleSlot(i:number,t:number,dt?:number){const a=puzzleSlots[i];if(a.hold){if(t<a.hold)return;a.index=(a.index+1)%a.games.length;a.since=t;a.hold=0;const incoming=a.games[a.index].game;if(incoming.ended)guardedStep(incoming);return;}const g=a.games[a.index].game;if(rotationReferees.get(g)?.blocked){a.hold=Math.max(t+2,a.since+18);return;}if(g.ended){a.hold=Math.max(t+2,a.since+18);return;}guardedStep(g,dt);if(g.ended)a.hold=Math.max(t+2,a.since+18);}
    const pr=rng(seed^0x98765);let pi=0,active=0,nextActive=0,board=Array<number>(9).fill(0),turn=1,nextTTT=.4,resetAt=0,nextBoard=.5,nextPoker=.5,nextMaze=.1,nextHash=.15;
    const glyph=['','♙','♘','♗','♖','♕','♔'];const black=['','♟','♞','♝','♜','♛','♚'];
    function txt(s:string,x:number,y:number,max:number,color='#f4c779',size=12){c.fillStyle=color;c.font=`${size}px monospace`;c.textAlign='left';c.textBaseline='top';c.fillText(s,x,y,Math.max(1,max));}
    function gridBoard(x:number,y:number,pw:number,ph:number,n:number){const sz=Math.max(1,Math.min(pw-14,ph-68)),xx=x+(pw-sz)/2,yy=y+22,cell=sz/n;return {sz,xx,yy,cell};}
    function drawStats(st:ReturnType<typeof matchStats>,x:number,y:number,pw:number,ph:number,fs:number,a:string,b:string){const fmt=(n:number)=>`${Math.floor(n/60)}:${String(Math.floor(n%60)).padStart(2,'0')}`,f=Math.max(7,fs-3);txt(`${a} MOVES ${st.moves[0]} ${fmt(st.seconds[0])} | ${b} MOVES ${st.moves[1]} ${fmt(st.seconds[1])}`,x+5,y+ph-34,pw-10,'#e9eef6',f);const l=st.last;txt(`LAST ${l?l.winner===0?'DRAW':l.winner===1?a:b:'—'}${l?' '+l.moves.join(':')+' '+l.seconds.map(fmt).join('/') : ''} | W ${st.wins[1]} B ${st.wins[2]} D ${st.wins[0]}`,x+5,y+ph-17,pw-10,'#a5b2c4',f);}
    return(t,dt)=>{
      if(dt>0){if(learning){const end=performance.now()+1;for(let i=0;i<24&&performance.now()<end;i++){if(pi===0)learning.ticTacToe.practice(pr);else if(pi<=5)practice[pi-1].step();else if(pi<=9)arcadePractice[pi-6].step();else cardPractice[pi-10].step();pi=(pi+1)%13;}}
        if(t>=nextTTT){nextTTT=t+.55;if(resetAt&&t>=resetAt){board.fill(0);turn=1;resetAt=0;}if(!resetAt){const legal=board.map((v,i)=>v?-1:i).filter(i=>i>=0);if(legal.length){const a=learning?learning.ticTacToe.choose(board,turn,random):legal[Math.floor(random()*legal.length)];if(learning)learning.ticTacToe.move(board,turn,a);else board[a]=turn;turn=3-turn;}if(tttWinner(board)||board.every(Boolean)){tttLast=tttWinner(board);tttScores[tttLast]++;resetAt=t+1.4;audio?.('game');}}}
        if(!puzzleSlots[3].show&&!chess.ended)chess.stats.tick(chess.turn,dt);if(puzzleSlots[3].index===1&&!spatial.ended)spatial.stats.tick(spatial.turn,dt);if(puzzleSlots[0].index===2&&!go.ended)go.stats.tick(go.turn,dt);if(!puzzleSlots[0].show&&!draughts.ended)draughts.stats.tick(draughts.turn,dt);if(!puzzleSlots[1].show&&!back.ended)back.stats.tick(back.turn,dt);
        if(t>=nextBoard){nextBoard=t+.6;advancePuzzleSlot(3,t);advancePuzzleSlot(0,t);advancePuzzleSlot(1,t);}
        if(t>=nextPoker){nextPoker=t+1.15;const g=cards[cardSlot];if(cardHold&&t>=cardHold){cardSlot=(cardSlot+1)%cards.length;cardHold=0;nextCardRotate=t+22;}else if(!cardHold){const before=g.games;g.step();if(g.games>before&&t>=nextCardRotate)cardHold=t+2;}}
        if(puzzleSlots[2].index===1){advancePuzzleSlot(2,t,dt);}else if(t>=nextMaze){advancePuzzleSlot(2,t);nextMaze=t+(puzzleSlots[2].index>1?.18:maze.ended?1.5:.095);}if(t>=nextHash){nextHash=t+.085;void hash.step();}if(t>=nextActive){nextActive=t+8;active=(active+1)%8;}
        if(t>=nextWorld){const experience=themeLearningSummary(learning);worldInterval=worldAnimationInterval(experience.warGames+experience.tron);worldPhaseStart=t;nextWorld=t+worldInterval;world.step();}
        if(t>=nextArcade){nextArcade=t+.065;const g=slot===1?pong:slot===2?pac:slot===4?space:pattern;if(arcadeHold&&t>=arcadeHold){slot=(slot+1)%rotating.length;arcadeHold=0;nextRotate=t+14;arcadeStartGames=(slot===1?pong:slot===2?pac:slot===4?space:pattern).games;}else if(!arcadeHold){if(slot===0){if(t>=nextRotate)arcadeHold=t+.1;}else if(slot===3||slot===5){if(Math.floor(t*10)%8===0)g.step();}else if(slot===1)pong.step(.065,performance.now()/1000);else g.step();if(slot!==0&&t>=nextRotate&&g.games>arcadeStartGames&&((slot===3||slot===5)||('ended' in g&&g.ended)))arcadeHold=t+2;}}}

      c.lineWidth=1;c.globalAlpha=1;c.fillStyle='#080b11';c.fillRect(0,0,w,h);const fs=Math.max(9,Math.min(15,w/82));txt('W.O.P.R. // GAME SIMULATOR',12,8,w-24,'#f4c779',fs);txt('SHALL WE PLAY A GAME?',12,8+fs*1.35,w-24,'#f1d4a0',fs+2);txt((learning?'RAM SELF-PLAY / BOUNDED STRATEGY LEARNING':'AUTOPLAY / LOCAL SIMULATION')+` | AGENT X: ${getThemeCognitiveActivity()?.organs.AgentX===true?'CORE LOADED':'CORE UNVERIFIED'} / LOCAL REFEREE`,12,12+fs*2.8,w-24,'#a6b3c5',fs-1);
      const margin=8,gap=5,top=Math.max(54,16+fs*3.9),bottom=h-32,pw=(w-margin*2-gap*2)/3,ph=(bottom-top-gap*2)/3;
      if(pw>18&&ph>18)for(let k=0;k<9;k++){const x=margin+k%3*(pw+gap),y=top+Math.floor(k/3)*(ph+gap);c.fillStyle='#10151d';c.fillRect(x,y,pw,ph);c.strokeStyle='#596473';c.strokeRect(x,y,pw,ph);c.save();c.beginPath();c.rect(x+2,y+2,pw-4,ph-4);c.clip();const levels=[bankLevel(learning?[learning.pong[0],learning.pacman,learning.pattern,learning.space][slot===1?0:slot===2?1:slot===4?3:2]:undefined),chess.level,bankLevel(learning?.draughts),bankLevel(learning?.backgammon),sceneDifficulty(learning?.ticTacToe.games??0),bankLevel(learning?[learning.poker,learning.blackjack,learning.baccarat,learning.holdem][cardSlot]:undefined),bankLevel(learning?.maze),bankLevel(learning?.digest),1];const puzzleSlot=puzzleSlots.find(a=>a.panel===k&&a.show);const name=puzzleSlot?puzzleSlot.title:k===0?rotating[slot]:k===5?cardTitles[cardSlot]:titles[k];txt(name+(k===8?'':` / L${puzzleSlot?puzzleSlot.puzzle.level:levels[k]}`),x+5,y+4,pw-10,'#f4c779',fs);
        const extra=puzzleSlot&&extraGames.get(puzzleSlot.games[puzzleSlot.index].game);if(extra){const game=extra(),v=game.view,rows=Math.max(1,Math.ceil(v.cells.length/v.cols)),cell=Math.max(1,Math.min((pw-12)/v.cols,(ph-60)/rows)),ox=x+(pw-cell*v.cols)/2,oy=y+22;for(let j=0;j<v.cells.length;j++){const xx=ox+j%v.cols*cell,yy=oy+Math.floor(j/v.cols)*cell;c.fillStyle='#182534';c.fillRect(xx+1,yy+1,Math.max(.1,cell-2),Math.max(.1,cell-2));c.strokeStyle='#34475a';c.strokeRect(xx,yy,cell,cell);c.fillStyle=v.colors?.[j]??'#e2eaf3';c.font=`${Math.max(5,Math.min(17,cell*.55))}px monospace`;c.textAlign='center';c.textBaseline='middle';c.fillText(v.cells[j],xx+cell/2,yy+cell/2,Math.max(1,cell-2));}txt(v.detail,x+5,y+ph-36,pw-10,'#a5b2c4',fs-3);txt(`${game.status} | SCORE ${game.score} BEST ${game.record.best}`,x+5,y+ph-22,pw-10,'#f4c779',fs-3);txt(`ROUNDS ${game.record.rounds} / CLEARS ${game.record.clears} / MOVES ${game.moves} | ${game.referee.blocked?'REF STOP':'REF OK'}`,x+5,y+ph-11,pw-10,'#e9eef6',fs-4);c.restore();continue;}
        if(k===0){
          const xx=x+8,yy=y+22,ww=pw-16,hh=Math.max(1,ph-43);const foot=(s:string)=>txt(s,x+5,y+ph-15,pw-10,'#a5b2c4',fs-2);
          if(slot===0){const names=[...titles.slice(1),...rotating.slice(1),...cardTitles.slice(1),...puzzleSlots.flatMap(p=>p.games.slice(1).map(g=>g.title))];const half=Math.ceil(names.length/2);names.forEach((s,i)=>txt((i===active?'> ':'  ')+s,xx+(i>=half?ww/2:0),yy+(i%half)*Math.max(8,Math.min(fs+1,hh/half)),ww/2-2,i===active?'#e7ce87':'#a5b2c4',Math.max(7,fs-3)));foot('ROTATES AFTER ROUND COMPLETION');}
          if(slot===1){c.strokeStyle='#596473';c.strokeRect(xx,yy,ww,hh);c.setLineDash([4,5]);line(c,xx+ww/2,yy,xx+ww/2,yy+hh);c.setLineDash([]);for(let i=0;i<2;i++){c.fillStyle=i?'#e7ce87':'#e9eef6';c.fillRect(xx+ww*(i?.94:.06)-2,yy+hh*(pong.paddles[i]-pong.paddleHalf),4,hh*2*pong.paddleHalf);}dot(c,xx+ww*pong.x,yy+hh*pong.y,Math.max(2,Math.min(4,hh*.025)),'#fff');txt(pong.scores.join(' : '),xx+ww*.4,yy+3,ww*.2,'#e9eef6',fs+2);txt(`TIME ${Math.floor(pong.elapsed/60)}:${String(Math.floor(pong.elapsed%60)).padStart(2,'0')} / 15:00`,xx+3,yy+3,ww*.38,'#a5b2c4',fs-3);foot(`MATCH WINS L ${pong.wins[0]} R ${pong.wins[1]} D ${pong.wins[2]} | LAST ${pong.last<0?'—':pong.last===2?'DRAW':pong.last?'R':'L'}`);}
          if(slot===2){const z=Math.max(.1,Math.min(ww/pac.width,hh/pac.height)),px=xx+(ww-z*pac.width)/2;for(let i=0;i<pac.walls.length;i++){const a=px+i%pac.width*z,b=yy+(i/pac.width|0)*z;if(pac.walls[i]){c.fillStyle='#23547c';c.fillRect(a,b,z,z);}else if(pac.pellets[i])dot(c,a+z/2,b+z/2,Math.max(.4,z*.11),'#e7ce87');}dot(c,px+(pac.pos%pac.width+.5)*z,yy+((pac.pos/pac.width|0)+.5)*z,z*.44,'#ffd65a');for(let i=0;i<pac.ghosts.length;i++){const g=pac.ghosts[i];dot(c,px+(g%pac.width+.5)*z,yy+((g/pac.width|0)+.5)*z,z*.43,['#ff776e','#ec81c1','#71b6ec','#f4c779','#a78bf0'][i%5]);}foot(`G${pac.ghosts.length} | SCORE ${pac.score} | LEVEL BEST ${pac.levelBest} | BEST ${pac.best} | ${pac.recordBroken?'NEW RECORD':pac.last}`);}
          if(slot===3||slot===5){txt(slot===3?'PREDICT NEXT SYMBOL':'NUMERIC SEQUENCE PUZZLE',xx,yy,ww,'#a5b2c4',fs);const vals=pattern.values;for(let i=0;i<7;i++){const a=xx+i*ww/7;c.strokeStyle='#596473';c.strokeRect(a,yy+hh*.27,ww/7-3,hh*.35);txt(String(i<6?vals[i]??'—':pattern.prediction),a+3,yy+hh*.35,ww/7-6,'#e9eef6',fs+5);}txt(`PREDICT ${pattern.prediction} | ACTUAL ${pattern.actual} | ${pattern.last}`,xx,yy+hh*.73,ww,'#e7ce87',fs-1);foot(`CORRECT ${pattern.correct}/${pattern.games} | ADAPTIVE POLICY`);}
          if(slot===4){for(let i=1;i<5;i++){c.strokeStyle='#354253';line(c,xx+ww*i/5,yy,xx+ww*i/5,yy+hh);}for(const o of space.objects)dot(c,xx+ww*(o.lane+.5)/5,yy+hh*o.y,Math.max(2,hh*.04),'#e7ce87');const sx=xx+ww*(space.ship+.5)/5,sy=yy+hh*.89;c.fillStyle='#e9eef6';c.beginPath();c.moveTo(sx,sy-7);c.lineTo(sx-6,sy+5);c.lineTo(sx+6,sy+5);c.closePath();c.fill();foot(`DODGED ${space.score} BEST ${space.best} | ${space.last}`);}
        }

        if((k===1&&!puzzleSlot)||(k===2&&!puzzleSlot)){const {xx,yy,cell}=gridBoard(x,y,pw,ph,8);const b=k===1?chess.board:draughts.board;for(let i=0;i<64;i++){const a=xx+i%8*cell,d=yy+(i>>3)*cell;c.fillStyle=((i>>3)+i%8)%2?'#4b5666':'#212a38';c.fillRect(a,d,cell,cell);const p=b[i];if(!p)continue;if(k===1){c.font=`${cell*.89}px "DejaVu Sans",sans-serif`;c.fillStyle=p>0?'#f0f3f9':'#e8c879';c.textAlign='center';c.textBaseline='middle';c.fillText((p>0?glyph:black)[Math.abs(p)],a+cell/2,d+cell/2,cell);}else{dot(c,a+cell/2,d+cell/2,cell*.36,p>0?'#e9eef6':'#e1bf79');if(Math.abs(p)===2){c.strokeStyle='#202633';c.strokeRect(a+cell*.32,d+cell*.32,cell*.36,cell*.36);}}}drawStats(k===1?chess.stats:draughts.stats,x,y,pw,ph,fs,'W','B');if(k===1)txt(`SM-SIM W/P${chess.policies[0]+1} | B/P${chess.policies[1]+1}`,x+5,y+ph-48,pw-10,'#a5b2c4',Math.max(7,fs-3));}
        if(k===3&&!puzzleSlot){const left=x+7,yy=y+23,bw=pw-14,bh=Math.max(5,ph-74),cw=bw/12;for(let i=0;i<24;i++){const topHalf=i<12,j=topHalf?i:23-i,a=left+j*cw,d=topHalf?yy:yy+bh; c.fillStyle=i%2?'#475364':'#79653a';c.beginPath();c.moveTo(a,d);c.lineTo(a+cw,d);c.lineTo(a+cw*.5,d+(topHalf?1:-1)*bh*.44);c.closePath();c.fill();const v=back.points[i];for(let n=0;n<Math.min(5,Math.abs(v));n++)dot(c,a+cw/2,d+(topHalf?1:-1)*(cw*.35+n*Math.min(cw*.48,bh*.07)),cw*.29,v>0?'#e4ebf5':'#e1bf79');if(Math.abs(v)>5)txt(String(Math.abs(v)),a,d+(topHalf?1:-1)*bh*.39,cw,'#fff',8);}txt(`DICE ${back.dice.join(' ')} | OFF ${back.off.join(':')} | BAR ${back.bar.join(':')}`,x+5,y+ph-48,pw-10,'#a5b2c4',fs-2);drawStats(back.stats,x,y,pw,ph,fs,'W','B');}
        if(k===4){const {xx,yy,cell,sz}=gridBoard(x,y,pw,ph,3);c.strokeStyle='#acb9cc';c.lineWidth=1.5;for(let j=1;j<3;j++){line(c,xx+j*cell,yy,xx+j*cell,yy+sz);line(c,xx,yy+j*cell,xx+sz,yy+j*cell);}for(let i=0;i<9;i++)if(board[i]){c.font=`bold ${cell*.7}px monospace`;c.fillStyle=board[i]===1?'#e9eef6':'#e7ce87';c.textAlign='center';c.textBaseline='middle';c.fillText(board[i]===1?'X':'O',xx+(i%3+.5)*cell,yy+(Math.floor(i/3)+.5)*cell);}txt(`X WINS ${tttScores[1]} | O WINS ${tttScores[2]} | TIES ${tttScores[0]}`,x+5,y+ph-32,pw-10,'#e9eef6',fs-2);txt(`LAST ${tttLast<0?'—':tttLast===0?'TIE':tttLast===1?'X':'O'} | TRAINING ${learning?.ticTacToe.games??0}`,x+5,y+ph-15,pw-10,'#a5b2c4',fs-2);}
        if(k===5&&cardSlot===0){const cw=Math.max(5,(pw-18)/5),ch=Math.max(8,Math.min(cw*1.05,(ph-91)/2));const cardName=(v:number)=>'23456789TJQKA'[v%13]+'♣♦♥♠'[Math.floor(v%52/13)];poker.hands.forEach((hand,s)=>{const row=y+22+s*(ch+22);txt(`P${s+1} ${poker.stage===0?'DEALT':poker.kept[s].filter(Boolean).length+' KEPT / '+poker.kept[s].filter(v=>!v).length+' DRAWN'}`,x+7,row,pw-14,'#a5b2c4',fs-3);hand.forEach((v,i)=>{const a=x+7+i*cw,d=row+13,suit=Math.floor(v%52/13);c.fillStyle='#e7e8e9';c.fillRect(a,d,cw-2,ch);txt(cardName(v),a+2,d+2,cw-5,suit===1||suit===2?'#a02c36':'#202632',Math.max(7,Math.min(fs,cw*.35)));if(poker.stage>0){c.strokeStyle=poker.kept[s][i]?'#71b6ec':'#e7ce87';c.lineWidth=2;c.strokeRect(a+1,d+1,cw-4,ch-2);txt(poker.kept[s][i]?'KEEP':'DRAW '+cardName(poker.initial[s][i]),a+2,d+ch*.62,cw-5,'#202632',Math.max(6,fs-4));}});});txt(`DECKS ${poker.decks}/8 | P1 ${poker.wins[1]} P2 ${poker.wins[2]} TIES ${poker.wins[0]} | LAST ${poker.lastWinner===undefined?'—':poker.lastWinner?'P'+poker.lastWinner:'TIE'}`,x+5,y+ph-15,pw-10,'#a5b2c4',fs-2);}

        if(k===5&&cardSlot!==0){const cw=Math.max(4,Math.min((pw-20)/7,(ph-(cardSlot===3?96:80))/3.3)),ch=Math.max(6,cw*1.05),f=Math.max(7,fs-3);const name=(v:number)=>'23456789TJQKA'[v%13]+'♣♦♥♠'[Math.floor(v%52/13)];
          function cards(row:number,label:string,values:number[],hide=false){const yy=y+22+row*(ch+17);txt(label,x+6,yy,pw-12,'#a5b2c4',f);values.slice(0,10).forEach((v,i)=>{const a=x+7+i*Math.min(cw+2,(pw-15)/Math.max(1,values.length)),d=yy+12,hidden=hide&&i===1;c.fillStyle=hidden?'#4b5666':'#e7e8e9';c.fillRect(a,d,cw,ch);txt(hidden?'?':name(v),a+2,d+2,cw-3,hidden?'#e9eef6':Math.floor(v%52/13)===1||Math.floor(v%52/13)===2?'#a02c36':'#202632',Math.max(6,Math.min(fs,cw*.37)));});}
          if(cardSlot===1){cards(0,`PLAYER ${blackjackTotal(blackjack.player)} | ${blackjack.action}`,blackjack.player);cards(1,`DEALER ${blackjack.stage===0?'?':blackjackTotal(blackjack.dealer)}`,blackjack.dealer,blackjack.stage===0);txt(`${blackjack.last} | P ${blackjack.wins[1]} D ${blackjack.wins[2]} PUSH ${blackjack.wins[0]}`,x+5,y+ph-15,pw-10,'#e9eef6',f);}
          if(cardSlot===2){cards(0,`PLAYER ${baccaratTotal(baccarat.player)} | PICK ${['TIE','PLAYER','BANKER'][baccarat.prediction]}`,baccarat.player);cards(1,`BANKER ${baccaratTotal(baccarat.dealer)}`,baccarat.dealer);txt(`${baccarat.last} | P ${baccarat.wins[1]} B ${baccarat.wins[2]} T ${baccarat.wins[0]} | PICKS ${baccarat.correct}/${baccarat.games}`,x+5,y+ph-15,pw-10,'#e9eef6',f);}
          if(cardSlot===3){cards(0,`P1 ${holdem.actions[0]}`,holdem.hands[0]);cards(1,`P2 ${holdem.actions[1]}`,holdem.hands[1]);cards(2,`COMMUNITY ${holdem.community.length===3?'FLOP':holdem.community.length===4?'TURN':holdem.community.length===5?'RIVER':'PREFLOP'}`,holdem.community);txt(`${holdem.last} | P1 ${holdem.wins[1]} P2 ${holdem.wins[2]} SPLIT ${holdem.wins[0]}`,x+5,y+ph-15,pw-10,'#e9eef6',f);}
        }
        if(k===6&&!puzzleSlot){const s=Math.max(.5,Math.min((pw-14)/maze.width,(ph-40)/maze.height)),xx=x+(pw-s*maze.width)/2,yy=y+22;for(let i=0;i<maze.cells.length;i++){c.fillStyle=maze.cells[i]===1?'#4b596b':maze.cells[i]===2?'#a65a3b':maze.visited[i]?'#263b50':'#151d27';c.fillRect(xx+i%maze.width*s,yy+Math.floor(i/maze.width)*s,s+.1,s+.1);}c.fillStyle='#e7ce87';c.fillRect(xx+maze.goal%maze.width*s,yy+Math.floor(maze.goal/maze.width)*s,s,s);dot(c,xx+(maze.position%maze.width+.5)*s,yy+(Math.floor(maze.position/maze.width)+.5)*s,s*.48,'#b6deff');txt(`${maze.width}x${maze.height} ${maze.ended?maze.last:"RUN"} | HITS ${maze.damage} | SOLVED ${maze.successes}/${maze.games} | TRON ${maze.transfers} + ${practice[4]&&'transfers' in practice[4]?practice[4].transfers:0}`,x+5,y+ph-14,pw-10,'#a5b2c4',fs-2);}
        if(puzzleSlot&&k===2&&puzzleSlot.index===1){const colors=['#f4f4f4','#efab31','#cf3535','#ee7333','#2b86df','#4cb66d'];const z=Math.max(.5,Math.min((pw-18)/12,(ph-42)/9)),ox=x+(pw-z*12)/2,oy=y+22;const net=[[0,-1,0,3],[0,1,6,3],[1,-1,3,0],[1,1,3,6],[2,-1,9,3],[2,1,3,3]];for(const [axis,side,fx,fy] of net)cube.face(axis,side).forEach((v,i)=>{c.fillStyle=colors[v]||'#202633';c.fillRect(ox+(fx+i%3)*z,oy+(fy+(i/3|0))*z,z-.4,z-.4);});txt(`${cube.ended?'SOLVED':'REVERSING SCRAMBLE'} | MOVES ${cube.moves}/${cube.scramble} | SOLVED ${learning?.cubeProgress.solved??cube.games} | BEST SCRAMBLE ${learning?.cubeProgress.bestComplexity??0}`,x+5,y+ph-15,pw-10,'#a5b2c4',fs-2);}
        if(puzzleSlot&&k===3&&puzzleSlot.index===1){const z=Math.max(.5,Math.min((pw-12)/9,(ph-42)/9)),ox=x+(pw-z*9)/2,oy=y+22;for(let i=0;i<81;i++){const xx=ox+i%9*z,yy=oy+(i/9|0)*z;c.strokeStyle='#596473';c.strokeRect(xx,yy,z,z);if(sudoku.board[i])txt(String(sudoku.board[i]),xx+z*.24,yy+z*.12,z*.8,sudoku.given[i]?'#e9eef6':'#f4c779',Math.max(5,z*.7));}c.strokeStyle='#c3ccd9';c.lineWidth=1.5;for(let i=0;i<=9;i+=3){line(c,ox+i*z,oy,ox+i*z,oy+9*z);line(c,ox,oy+i*z,ox+9*z,oy+i*z);}txt(`${sudoku.ended?(sudoku.success?'SOLVED':'LIMIT'):'SOLVING'} | CLUES ${sudoku.clues} | STEPS ${sudoku.nodes} | SOLVED ${learning?.sudokuProgress.solved??sudoku.games}`,x+5,y+ph-15,pw-10,'#a5b2c4',fs-2);}
        if(puzzleSlot&&k===6){const colors=['#141c28','#48c6e8','#f5d94d','#bc81e7','#577ce9','#ed8d48','#65ca89','#e35966'];const z=Math.max(.5,Math.min((pw-18)/16,(ph-48)/20)),ox=x+(pw-z*16)/2,oy=y+22;for(let i=0;i<tetris.board.length;i++){c.fillStyle=colors[tetris.board[i]];c.fillRect(ox+i%10*z,oy+(i/10|0)*z,Math.max(.1,z-.35),Math.max(.1,z-.35));}if(!tetris.ended)for(const b of tetris.active){c.fillStyle=colors[b.value];c.fillRect(ox+b.x*z,oy+b.y*z,Math.max(.1,z-.35),Math.max(.1,z-.35));}const tx=ox+11*z;txt('NEXT',tx,oy,pw-11*z,'#a5b2c4',fs-3);for(const b of tetris.preview){c.fillStyle=colors[b.value];c.fillRect(tx+b.x*z,oy+fs+3+b.y*z,Math.max(.1,z-.35),Math.max(.1,z-.35));}txt(`L${tetris.level} / 100`,tx,oy+6*z,pw-11*z,'#f4c779',fs-2);txt(`${tetris.stageLines}/${tetris.target}`,tx,oy+9*z,pw-11*z,'#e9eef6',fs-2);txt(`${(1/tetris.dropSeconds).toFixed(1)} ROW/S`,tx,oy+12*z,pw-11*z,'#a5b2c4',fs-3);txt(`${tetris.reason} | LINES ${tetris.lines} | SCORE ${tetris.score}`,x+5,y+ph-28,pw-10,'#e9eef6',fs-3);txt(`BEST ${tetris.bestScore} PTS | ${Math.max(tetris.lines,learning?.tetrisProgress.bestLines??0)} LINES | ${tetris.recordBroken?'NEW RECORD':'TARGET '+tetris.recordTarget}`,x+5,y+ph-14,pw-10,'#a5b2c4',fs-3);}
        if(k===1&&puzzleSlot){const z=Math.max(.5,Math.min((pw-25)/17,(ph-67)/5)),ox=x+(pw-17*z)/2,oy=y+23;for(let layer=0;layer<3;layer++){for(let i=0;i<25;i++){const a=ox+(layer*6+i%5)*z,b=oy+(i/5|0)*z;c.fillStyle=(i%5+(i/5|0)+layer)%2?'#4b5666':'#212a38';c.fillRect(a,b,z,z);const v=spatial.board[layer*25+i];if(v){c.font=`${z*.85}px "DejaVu Sans",sans-serif`;c.fillStyle=v>0?'#f0f3f9':'#e8c879';c.textAlign='center';c.textBaseline='middle';c.fillText((v>0?glyph:black)[Math.abs(v)],a+z/2,b+z/2,z);}}txt(`LAYER ${layer+1}`,ox+layer*6*z,oy+5*z+3,5*z,'#a5b2c4',Math.max(6,fs-4));}drawStats(spatial.stats,x,y,pw,ph,fs,'W','B');txt(`${spatial.lastResult} | MATERIAL ${spatial.materialPoints.toFixed(1)}`,x+5,y+ph-48,pw-10,'#a5b2c4',fs-4);}
        if(k===2&&puzzleSlot?.index===2){const n=go.size,z=Math.max(.5,Math.min((pw-20)/n,(ph-55)/n)),ox=x+(pw-z*n)/2,oy=y+22;c.fillStyle='#a88450';c.fillRect(ox-z*.15,oy-z*.15,z*n,z*n);c.strokeStyle='#352b22';for(let j=0;j<n;j++){line(c,ox+j*z,oy,ox+j*z,oy+(n-1)*z);line(c,ox,oy+j*z,ox+(n-1)*z,oy+j*z);}go.board.forEach((v,i)=>{if(v)dot(c,ox+i%n*z,oy+(i/n|0)*z,z*.44,v>0?'#171a20':'#f0eee5');});txt(`CAPTURES B ${go.captures[0]} W ${go.captures[1]} | ${go.ended?'AREA '+go.area.join(':'):'PASSES '+go.passes}`,x+5,y+ph-30,pw-10,'#e9eef6',fs-3);txt(`B WINS ${go.stats.wins[1]} W WINS ${go.stats.wins[2]} D ${go.stats.wins[0]}`,x+5,y+ph-15,pw-10,'#a5b2c4',fs-3);}
        if(k===3&&puzzleSlot?.index===2){const z=Math.max(.5,Math.min((pw-16)/mahjong.width,(ph-45)/mahjong.height)),ox=x+(pw-z*mahjong.width)/2,oy=y+22;mahjong.board.forEach((v,i)=>{if(!v)return;const a=ox+i%mahjong.width*z,b=oy+(i/mahjong.width|0)*z;c.fillStyle='#e7dfcb';c.fillRect(a,b,z-2,z-2);txt(String(v),a+3,b+3,z-5,['#243648','#942e38','#38624c'][v%3],Math.max(6,z*.5));});txt(`${mahjong.ended?(mahjong.remaining?'BLOCKED':'CLEAR'):'MATCHING'} | PAIRS ${mahjong.moves} | LEFT ${mahjong.remaining} | CLEARS ${mahjong.clears}/${mahjong.games}`,x+5,y+ph-15,pw-10,'#a5b2c4',fs-3);}
        if(k===7){const vals=[`${hash.algorithm} / ${hash.bits} BITS`,`TARGET ${hash.target<0?'NEW':hash.target.toString(16)}`,`SAMPLE ${hash.latest||'—'}`,`ATTEMPTS ${hash.attempts}/4096`,`MATCHES ${hash.solved}/${hash.rounds}`,hash.status,'GENERATED CHALLENGES'];vals.forEach((s,i)=>txt(s,x+5,y+20+i*Math.max(8,Math.min(fs+1,(ph-22)/7)),pw-10,i===5?'#e7ce87':'#a5b2c4',Math.max(8,fs-2)));}
        if(k===8){const mx=x+5,my=y+21,mw=pw-10,mh=Math.max(4,ph-62);c.fillStyle='#0b101a';c.fillRect(mx,my,mw,mh);c.strokeStyle='#27374b';for(let j=1;j<8;j++){line(c,mx,my+mh*j/8,mx+mw,my+mh*j/8);line(c,mx+mw*j/8,my,mx+mw*j/8,my+mh);}
          // Connected invented nations with shared borders and coastlines.
          for(let i=0;i<ARCADE_REGIONS.length;i++){
            const [cx,cy]=ARCADE_CENTERS[i];const side=world.pair.indexOf(i);c.beginPath();ARCADE_REGIONS[i].forEach(([px,py],j)=>{const a=mx+px*mw,b=my+py*mh;j?c.lineTo(a,b):c.moveTo(a,b);});c.closePath();c.fillStyle=side>=0&&world.damage[side]?`rgba(194,41,49,${Math.min(.5,.08*world.damage[side])})`:'#172b3d';c.fill();c.strokeStyle=side>=0?'#d2aa69':'#7897b1';c.lineWidth=.8;c.stroke();txt(ARCADE_NATIONS[i],mx+(cx-.045)*mw,my+(cy-.095)*mh,mw*.16,side>=0?'#f7d395':'#b3c6d8',Math.max(6,fs-5));
          }
          const points=world.sites.map(p=>[mx+p.x*mw,my+p.y*mh]);for(let i=0;i<2;i++){const [a,b]=points[i];dot(c,a,b,2.4,i===0?'#e7ce87':'#b4d7ff');if(world.damage[i]){c.fillStyle='rgba(255,49,55,.25)';c.fillRect(a-5,b-5,10,10);}}
          const start=points[world.actor],end=points[1-world.actor];const u=Math.max(0,Math.min(1,(t-worldPhaseStart)/worldInterval));const arc=(v:number)=>[start[0]+(end[0]-start[0])*v,start[1]+(end[1]-start[1])*v-Math.sin(Math.PI*v)*mh*.18];if(world.phase===1){c.strokeStyle='#e3b875';c.lineWidth=1.6;c.beginPath();for(let j=0;j<=18;j++){const [a,b]=arc(j/18*u);j?c.lineTo(a,b):c.moveTo(a,b);}c.stroke();const [a,b]=arc(u);dot(c,a,b,2.7,'#fff0bf');}if(world.phase===2){const [a,b]=end;const r=3+u*Math.min(mh*.15,16);dot(c,a,b,3+2*(1-u),'#ffb676');for(let j=0;j<3;j++){c.strokeStyle=`rgba(255,${65+j*45},55,${Math.max(.1,1-u*.7)})`;c.lineWidth=1;c.beginPath();c.arc(a,b,r+j*3,0,TAU);c.stroke();}}
          txt(`${world.names[0]} ${world.nationWins[world.pair[0]]} | ${world.names[1]} ${world.nationWins[world.pair[1]]} | DRAWS ${world.scores[2]}`,x+5,y+ph-35,pw-10,'#e9eef6',fs-3);
          txt(`${world.status} | ROUND ${world.rounds+Number(world.phase!==3)} | ${(0.8/worldInterval).toFixed(1)}x`,x+5,y+ph-17,pw-10,'#f1d4a0',fs-3);}


        c.restore();}
      c.fillStyle='#171e29';c.fillRect(0,h-28,w,28);txt(`SYNTHETIC SHA LAB // ${hash.algorithm} / ${hash.bits}-BIT PREFIX // ${hash.status}`,8,h-21,w-16,'#f1d4a0',fs-1);c.textBaseline='alphabetic';
    };
  }
  let nextWave=12, lastColorTrial=0;const colorPattern=createPatternGame(seed^0x815,learning?.creative);const ribbons=Array.from({length:7},(_,i)=>({hue:(i*47+range(0,32))%360,phase:range(0,TAU),amp:range(.06,.17)*h}));
  const particles=Array.from({length:Math.round(75*density)},()=>({x:random()*w,y:random()*h,r:range(1,4),s:range(3,12),hue:range(0,360)}));
  return(t,dt)=>{if(learning&&dt>0&&t-lastColorTrial>=.75){colorPattern.step();lastColorTrial=t;}if(t>=nextWave){nextWave=t+range(15,26);audio?.('pulse');}sky(c,w,h,'#100c27','#19162e');for(let j=0;j<4;j++){const hue=(j*93+t*6)%360;glow(c,w*(.5+.36*Math.sin(t*.13+j*2)),h*(.5+.33*Math.cos(t*.11+j)),Math.min(w,h)*.46,`hsla(${hue},85%,58%,.17)`,'rgba(0,0,0,0)');}ribbons.forEach((r,i)=>{c.strokeStyle=`hsla(${(r.hue+t*3)%360},90%,65%,.15)`;c.lineWidth=Math.max(8,h*.055);c.beginPath();for(let j=0;j<=48;j++){const x=w*j/48,y=h*(.2+i*.1)+Math.sin(j*.13+t*.35+r.phase)*r.amp;j===0?c.moveTo(x,y):c.lineTo(x,y);}c.stroke();});
    particles.forEach(p=>dot(c,(p.x+t*p.s)%w,(p.y+Math.sin(t*.6+p.x)*13+h)%h,p.r,`hsla(${(p.hue+t*4)%360},85%,72%,.55)`));if(learning){c.fillStyle='#f3d9ff';c.font='12px monospace';c.fillText(`COLOR SEQUENCE EXPERIMENTS ${colorPattern.correct}/${colorPattern.games}`,12,h-18,w-24);}};
}

/** Single-step, bounded background civilization driver. No catch-up or renderer dependency. */
export function advanceLightWorld(bank:ThemeLearningSession, running:boolean){if(!running)return false;stepCivilization(bank.civilization);return true;}
