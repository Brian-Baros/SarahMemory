/** S24: compact, generation-bound local society evidence. No host, network,
 * financial, physical, or production-learning authority. The existing theme
 * civilization owns identity and all stocks/wallets. Never a second economy. */
// 48 is permanently reserved for the existing primary avatar, not a census limit.
export const WORLD_PRIMARY_ID=48;
export const isCitizenId=(v:unknown):v is number=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=0&&v<1e9&&v!==WORLD_PRIMARY_ID;
export const citizenIdForIndex=(i:number)=>i>=WORLD_PRIMARY_ID?i+1:i;
export const citizenIndex=(id:number)=>isCitizenId(id)?id>WORLD_PRIMARY_ID?id-1:id:-1;
export const WORLD_CHECKPOINT_CHAR_BUDGET=2_000_000;
export const SOCIETY_REQUIREMENTS=[82,83,84,85,105,108,120,123,124,125,126,128,130,131,144,145,149,151,152,160] as const;
export const SOCIETY_POLICY=Object.freeze({schema:'SMWORLD_SOCIETY_V1',citizens:null,history:24,max_encoded_chars:WORLD_CHECKPOINT_CHAR_BUDGET,individual_quest_phases:3,scope:'local_simulation_evidence',economic_mutation:false,execution_authority:false,physical_action_authority:false} as const);
export const SOCIETY_EVENT_NAMES=['Visit','Qualified work','Research','Meeting','Quest completed','Service shortage','Service recovery','Trade','Dispute','Stage advancement'] as const;
export const SOCIETY_RULES=Object.freeze([
 {id:'identity',text:'Only a current citizen identity may earn individual progress; retired identities retain no current privileges.'},
 {id:'evidence',text:'Visits, occupational work, research and contacts require observed local outcomes.'},
 {id:'equal',text:'The same evidence rules apply in each faction. Lawful dissent is not a security violation.'},
 {id:'separation',text:'Quest XP and civic recommendations cannot spend treasury credits, change CORE authority or execute physical actions.'},
] as const);
export type SocietyCitizen={id:number;generation:number;faction:number;work:number;skill?:number;wallet?:number};
export type SocietyProfile={id:number;generation:number;phase:number;completed:number;lastTick:number;lastSite:number;visits:number;work:number;research:number;contacts:number;metric:number;result:number};
export type SocietyEvent={tick:number;kind:number;actor:number;generation:number;detail:number;value:number};
// Audit columns: actual credited food, wood, ore, goods, tools; wood and ore
// consumed in work; payroll credits, retail credits, goods sold, trade credits.
export const SOCIETY_AUDIT_LABELS=['Food produced','Wood produced','Ore produced','Goods produced','Tools produced','Wood used in work','Ore used in work','Wages paid','Retail credits','Goods sold','Trade credits'] as const;
export type SocietyState={civic:CivicCheckpoint;profiles:SocietyProfile[];history:SocietyEvent[];audit:number[][];lastTick:number;pressure:number;stage:number;revision:number;checks:number;failures:number};
const MAX=1e9, bounded=(v:unknown,max=MAX):v is number=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=0&&v<=max;
const sat=(v:number)=>Math.min(MAX,v);
export function createSociety():SocietyState{return {civic:emptyCivic(),profiles:[],history:[],audit:Array.from({length:3},()=>Array(11).fill(0)),lastTick:0,pressure:0,stage:0,revision:0,checks:0,failures:0};}
const emptyProfile=(a:SocietyCitizen):SocietyProfile=>({id:a.id,generation:a.generation,phase:0,completed:0,lastTick:0,lastSite:255,visits:0,work:0,research:0,contacts:0,metric:255,result:0});
const validProfile=(p:SocietyProfile)=>p&&isCitizenId(p.id)&&bounded(p.generation)&&bounded(p.phase,2)&&bounded(p.completed)&&bounded(p.lastTick)&& (p.lastSite===255||bounded(p.lastSite,43))&&[p.visits,p.work,p.research,p.contacts,p.result].every(x=>bounded(x))&&(p.metric===255||bounded(p.metric,2))&&(p.metric!==255||p.result===0)&&p.completed<=p.visits&&p.completed<=p.work+p.research&&p.completed<=p.contacts;
const validEvent=(e:SocietyEvent)=>e&&bounded(e.tick)&&bounded(e.kind,9)&&(e.kind>=5?e.actor===255:isCitizenId(e.actor))&&bounded(e.generation)&&bounded(e.detail)&&bounded(e.value)&&(e.kind<5||e.generation===0)&&(e.kind===2?e.detail<=2&&e.value<=30000:e.kind===4?e.detail<=43&&e.value>0:e.kind===5||e.kind===6?e.detail>=1&&e.detail<=7&&e.value<=7:e.kind===7||e.kind===8?e.detail===0&&e.value===1:e.kind===9?e.detail>=1&&e.detail<=3&&e.value===e.detail:(e.kind===3?isCitizenId(e.detail):e.detail<=43));
function validSociety(s:SocietyState):boolean{return !!s&&Array.isArray(s.profiles)&&s.profiles.every(validProfile)&&new Set(s.profiles.map(p=>p.id)).size===s.profiles.length&&Array.isArray(s.history)&&s.history.length<=24&&s.history.every(validEvent)&&Array.isArray(s.audit)&&s.audit.length===3&&s.audit.every(r=>Array.isArray(r)&&r.length===11&&r.every(x=>bounded(x)))&&bounded(s.lastTick)&&bounded(s.pressure,7)&&bounded(s.stage,3)&&bounded(s.revision)&&bounded(s.checks)&&bounded(s.failures,s.checks);}
function touch(s:SocietyState){s.revision=sat(s.revision+1);}
function log(s:SocietyState,e:SocietyEvent){
 // Reserve twelve slots each for macro and individual milestones so ordinary
 // trade activity cannot evict all personal or research history.
 const macro=e.kind>=5, matching=s.history.filter(h=>(h.kind>=5)===macro).length;
 if(matching>=12){const i=s.history.findIndex(h=>(h.kind>=5)===macro);if(i>=0)s.history.splice(i,1);}
 s.history.push(e);if(s.history.length>24)s.history.shift();
}
export function pruneSociety(s:SocietyState,roster:readonly SocietyCitizen[]){const old=s.profiles.length;const current=new Map(roster.map(a=>[a.id,a.generation]));s.profiles=s.profiles.filter(p=>current.get(p.id)===p.generation);if(old!==s.profiles.length)touch(s);pruneCivic(s.civic,roster);}
export type SocietyEvidence={kind:'visit'|'work'|'research'|'meeting';id:number;generation:number;tick:number;site?:number;peer?:number;peerGeneration?:number;metric?:number;result?:number};
export type SocietyVerdict={ok:boolean;reason:string};
/** Existing World callback supplies site/work qualification. No browser packet
 * is a trusted CORE receipt, and no result can authorize a real action. */
export function evaluateSocietyEvidence(roster:readonly SocietyCitizen[],tick:number,e:SocietyEvidence,qualified:boolean):SocietyVerdict{
 const deny=(reason:string)=>({ok:false,reason});
 if(!e||!bounded(tick)||!bounded(e.tick)||e.tick>tick||tick-e.tick>64||!isCitizenId(e.id)||!bounded(e.generation))return deny('Invalid or stale evidence');
 const a=roster.find(a=>a.id===e.id&&a.generation===e.generation);if(!a)return deny('Identity is not a current citizen');
 if(!qualified)return deny('No qualifying observed outcome');
 if(!['visit','work','research','meeting'].includes(e.kind))return deny('Unsupported evidence');
 if(e.kind==='meeting'){if(!isCitizenId(e.peer)||e.peer===e.id||!bounded(e.peerGeneration)||!roster.some(a=>a.id===e.peer&&a.generation===e.peerGeneration))return deny('Contact requires two current distinct identities');}
 else if(!bounded(e.site,43))return deny('Unknown regional destination');
 if(e.kind==='research'&&(e.site!==9||!bounded(e.metric,2)||!bounded(e.result,30000)))return deny('Invalid guest research result');
 return {ok:true,reason:'Current identity and qualifying local evidence'};
}
export function recordSocietyEvidence(s:SocietyState,roster:readonly SocietyCitizen[],tick:number,e:SocietyEvidence,qualified:boolean):SocietyVerdict{
 const verdict=evaluateSocietyEvidence(roster,tick,e,qualified);if(!verdict.ok)return verdict;
 tick=e.tick;pruneSociety(s,roster);const a=roster.find(a=>a.id===e.id)!;
 let p=s.profiles.find(p=>p.id===a.id);if(!p){p=emptyProfile(a);s.profiles.push(p);}
 // At most one progression event per citizen per economic tick, no reload farming.
 if((p.visits+p.work+p.research+p.contacts)>0&&tick<=p.lastTick)return {ok:false,reason:'Identity already recorded an outcome at this tick'};
 const kind=['visit','work','research','meeting'].indexOf(e.kind);p.lastTick=tick;
 if(e.kind==='visit'){p.visits=sat(p.visits+1);if(p.phase===0&&p.lastSite!==e.site){p.phase=1;p.lastSite=e.site!;}}
 if(e.kind==='work'){p.work=sat(p.work+1);if(p.phase===1)p.phase=2;}
 if(e.kind==='research'){p.research=sat(p.research+1);p.metric=e.metric!;p.result=e.result!;if(p.phase===1)p.phase=2;}
 if(e.kind==='meeting'){p.contacts=sat(p.contacts+1);if(p.phase===2){p.phase=0;p.completed=sat(p.completed+1);log(s,{tick,kind:4,actor:p.id,generation:p.generation,detail:p.lastSite,value:p.completed});}}
 if(e.kind==='research')log(s,{tick,kind,actor:p.id,generation:p.generation,detail:e.metric!,value:e.result!});touch(s);return verdict;
}
export type SocietyStocks={food:number;wood:number;ore:number;goods:number;tools:number;wealth:number};
/** Observe actual stock deltas from the existing producer, not visual visits. */
export function observeProduction(s:SocietyState,faction:number,before:SocietyStocks,after:SocietyStocks){const a=s.audit[faction];if(!a)return;const keys=['food','wood','ore','goods','tools'] as const;for(let i=0;i<keys.length;i++)a[i]=sat(a[i]+Math.max(0,after[keys[i]]-before[keys[i]]));a[5]=sat(a[5]+Math.max(0,before.wood-after.wood));a[6]=sat(a[6]+Math.max(0,before.ore-after.ore));}
export function observeSettlement(s:SocietyState,faction:number,kind:'wage'|'retail'|'trade',amount:number,balanced:boolean){const a=s.audit[faction];if(!a||!bounded(amount,10000))return;s.checks=sat(s.checks+1);if(!balanced){s.failures=sat(s.failures+1);return;}const column=kind==='wage'?7:kind==='retail'?8:10;a[column]=sat(a[column]+amount);if(kind==='retail')a[9]=sat(a[9]+1);}
export function closeSocietyTick(s:SocietyState,tick:number,pressure:number,stage:number,event:number,roster:readonly SocietyCitizen[]){if(!bounded(tick)||tick<=s.lastTick||!bounded(pressure,7)||!bounded(stage,3))return;pruneSociety(s,roster);const put=(kind:number,detail:number,value:number)=>log(s,{tick,kind,actor:255,generation:0,detail,value});if(pressure!==s.pressure){const newBits=pressure&~s.pressure,recovered=s.pressure&~pressure;if(newBits)put(5,newBits,pressure);if(recovered)put(6,recovered,pressure);}if(event===1)put(7,0,1);if(event===2)put(8,0,1);if(stage>s.stage)put(9,stage,stage);s.pressure=pressure;s.stage=stage;s.lastTick=tick;touch(s);}
// Compact fixed-width record: 20-byte header + 48*39 + 24*15 + 132 audit bytes.
// Canonical base64, strict length and limits before allocation/decoding.
const PROFILE_BYTES=39, EVENT_BYTES=15, HEADER_BYTES=20,AUDIT_BYTES=132;
export function packSociety(s:SocietyState):string{
 if(!validSociety(s))throw new Error('Invalid society checkpoint');
 if(s.profiles.some(p=>p.id>=48)||s.history.some(e=>e.kind<5&&e.actor>=48||e.detail>255)){const {civic,...state}=s;return 'v2:'+JSON.stringify(state);}
 const bytes=new Uint8Array(HEADER_BYTES+s.profiles.length*PROFILE_BYTES+s.history.length*EVENT_BYTES+AUDIT_BYTES),v=new DataView(bytes.buffer);let i=0;const b=(n:number)=>v.setUint8(i++,n),u=(n:number)=>{v.setUint32(i,n,true);i+=4;};
 b(1);b(s.profiles.length);b(s.history.length);b(s.pressure);b(s.stage);b(0);b(0);b(0);u(s.lastTick);u(s.revision);u(s.checks); // header 20; failures in audit tail below
 for(const p of s.profiles){b(p.id);u(p.generation);b(p.phase);u(p.completed);u(p.lastTick);b(p.lastSite);u(p.visits);u(p.work);u(p.research);u(p.contacts);b(p.metric);u(p.result);b(0);b(0);b(0);}
 for(const e of s.history){u(e.tick);b(e.kind);b(e.actor);u(e.generation);b(e.detail);u(e.value);}
 s.audit.forEach(r=>r.forEach(u));if(i!==bytes.length)throw new Error('Society encoding length');
 // Failure count is not omitted: encode separately in fixed four-byte trailer.
 const trailer=new Uint8Array(4);new DataView(trailer.buffer).setUint32(0,s.failures,true);return btoa(Array.from(bytes,b=>String.fromCharCode(b)).join('')+Array.from(trailer,b=>String.fromCharCode(b)).join(''));
}
export function unpackSociety(raw:unknown):SocietyState|undefined{
 if(raw===undefined)return createSociety();if(typeof raw!=='string'||raw.length>SOCIETY_POLICY.max_encoded_chars)return;
 if(raw.startsWith('v2:')){try{const r=JSON.parse(raw.slice(3));const state={...r,civic:emptyCivic()};if(!validSociety(state))return;return {civic:emptyCivic(),profiles:state.profiles.map((p:SocietyProfile)=>({id:p.id,generation:p.generation,phase:p.phase,completed:p.completed,lastTick:p.lastTick,lastSite:p.lastSite,visits:p.visits,work:p.work,research:p.research,contacts:p.contacts,metric:p.metric,result:p.result})),history:state.history.map((e:SocietyEvent)=>({tick:e.tick,kind:e.kind,actor:e.actor,generation:e.generation,detail:e.detail,value:e.value})),audit:state.audit.map((row:number[])=>row.slice()),lastTick:state.lastTick,pressure:state.pressure,stage:state.stage,revision:state.revision,checks:state.checks,failures:state.failures};}catch{return;}}
 try{const text=atob(raw);if(btoa(text)!==raw||text.length<HEADER_BYTES+AUDIT_BYTES+4)return;const v=new DataView(Uint8Array.from(text,c=>c.charCodeAt(0)).buffer);let i=0;const b=()=>v.getUint8(i++),u=()=>{const x=v.getUint32(i,true);i+=4;return x;};
 const version=b(),n=b(),k=b(),pressure=b(),stage=b();if(b()||b()||b()||version!==1||n>48||k>24||text.length!==HEADER_BYTES+n*PROFILE_BYTES+k*EVENT_BYTES+AUDIT_BYTES+4)return;
 const lastTick=u(),revision=u(),checks=u(),profiles:SocietyProfile[]=[],history:SocietyEvent[]=[];
 for(let j=0;j<n;j++){const p={id:b(),generation:u(),phase:b(),completed:u(),lastTick:u(),lastSite:b(),visits:u(),work:u(),research:u(),contacts:u(),metric:b(),result:u()};if(b()||b()||b())return;profiles.push(p);}
 for(let j=0;j<k;j++)history.push({tick:u(),kind:b(),actor:b(),generation:u(),detail:b(),value:u()});
 const audit=Array.from({length:3},()=>Array.from({length:11},u)),failures=u(),s={civic:emptyCivic(),profiles,history,audit,lastTick,pressure,stage,revision,checks,failures};return validSociety(s)?s:undefined;
 }catch{return;}
}
const given=['Alden','Mira','Cora','Ilan','Tessa','Rowan','Lina','Emmett','Nia','Soren','Leona','Kellan','Amara','Dorian','Elsa','Tarin'] as const;
const family=['Reed','Vale','Stone','Aster','Brook','Hale','Wren','Field','Moss','Hart','Quill','Dale'] as const;
export function societyIdentityName(id:number,generation:number){const h=(Math.imul(id+1,2654435761)^Math.imul(generation+1,2246822519))>>>0;return `${given[h%given.length]} ${family[(h>>>8)%family.length]} · ${id+1}/G${generation}`;}
export function societySnapshot(s:SocietyState,roster:readonly SocietyCitizen[]){const profiles=new Map(s.profiles.map(p=>[p.id,p]));return {civic:copyCivic(s.civic),departments:[0,1,2].map(f=>civicDepartments(roster,f)),profiles:roster.map(a=>({... ((profiles.get(a.id)?.generation===a.generation?profiles.get(a.id):undefined)??emptyProfile(a)),faction:a.faction,skill:a.skill??0,wallet:a.wallet??0,name:societyIdentityName(a.id,a.generation),occupation:a.work})),history:s.history.map(e=>({...e})),audit:s.audit.map(r=>r.slice()),lastTick:s.lastTick,pressure:s.pressure,revision:s.revision,checks:s.checks,failures:s.failures,execution_authority:false as const};}

/** Existing elected council checkpoint, rebased to accumulated active scene time.
 * The browser never receives a CORE credential from a virtual office. */
export type CivicPriority='food'|'water'|'power'|'community';
export type CivicOfficeRecord={faction:number;holder:number|null;generation:number|null;term:number;until:number;eligible:number;votes:number;candidateCount:number;priority:CivicPriority};
export type CivicHistoryRecord={second:number;faction:number;term:number;holder:number|null;votes:number;eligible:number;reason:string};
export type CivicCheckpoint={second:number;terms:{id:number;generation:number;count:number}[];offices:CivicOfficeRecord[];history:CivicHistoryRecord[]};
const priorities=['food','water','power','community'] as const;
const electionReasons=['Simulated plurality election','No term-eligible candidate','Vacant: no citizens'] as const;
export const emptyCivic=():CivicCheckpoint=>({second:0,terms:[],offices:[],history:[]});
export function validCivicCheckpoint(c:CivicCheckpoint):boolean{
 if(!c||!bounded(c.second,MAX-60)||!Array.isArray(c.terms)||!Array.isArray(c.offices)||c.offices.length>3||!Array.isArray(c.history)||c.history.length>12)return false;
 if(!c.terms.every(t=>t&&isCitizenId(t.id)&&bounded(t.generation)&&bounded(t.count,2)&&t.count>0)||new Set(c.terms.map(t=>t.id)).size!==c.terms.length)return false;
 if(!c.offices.every(o=>o&&bounded(o.faction,2)&&bounded(o.term)&&o.term>0&&bounded(o.until)&&o.until<=c.second+60&&bounded(o.eligible)&&bounded(o.candidateCount,o.eligible)&&bounded(o.votes,o.eligible)&&priorities.includes(o.priority)&&(o.holder===null?o.generation===null&&o.votes===0:isCitizenId(o.holder)&&bounded(o.generation)&&c.terms.some(t=>t.id===o.holder&&t.generation===o.generation)))||new Set(c.offices.map(o=>o.faction)).size!==c.offices.length)return false;
 return c.history.every((h,i)=>h&&bounded(h.second,c.second)&&(!i||h.second>=c.history[i-1].second)&&bounded(h.faction,2)&&bounded(h.term)&&h.term>0&&(h.holder===null||isCitizenId(h.holder))&&bounded(h.eligible)&&bounded(h.votes,h.eligible)&&(electionReasons as readonly string[]).includes(h.reason)&&(h.holder===null?h.votes===0:h.votes>0));
}
export function copyCivic(c:CivicCheckpoint):CivicCheckpoint{return {second:c.second,terms:c.terms.map(x=>({...x})),offices:c.offices.map(x=>({...x})),history:c.history.map(x=>({...x}))};}
export function pruneCivic(c:CivicCheckpoint,roster:readonly SocietyCitizen[]){
 const current=new Map(roster.map(a=>[a.id,a.generation]));c.terms=c.terms.filter(t=>current.get(t.id)===t.generation);
 for(const o of c.offices)if(o.holder!==null&&!roster.some(a=>a.id===o.holder&&a.generation===o.generation&&a.faction===o.faction)){o.holder=null;o.generation=null;o.votes=0;o.candidateCount=0;o.until=c.second;}
}
export function packCivic(c:CivicCheckpoint):string{
 if(!validCivicCheckpoint(c))throw new Error('Invalid council checkpoint');
 if(c.terms.some(t=>t.id>=48)||c.offices.some(o=>(o.holder??0)>=48||o.eligible>48)||c.history.some(h=>(h.holder??0)>=48||h.eligible>48))return 'v2:'+JSON.stringify(c);
 const bytes=new Uint8Array(8+6*c.terms.length+18*c.offices.length+13*c.history.length),v=new DataView(bytes.buffer);let i=0;const b=(n:number)=>v.setUint8(i++,n),u=(n:number)=>{v.setUint32(i,n,true);i+=4;};
 b(1);b(c.terms.length);b(c.offices.length);b(c.history.length);u(c.second);
 for(const t of c.terms){b(t.id);u(t.generation);b(t.count);}
 for(const o of c.offices){b(o.faction);b(o.holder??255);u(o.generation??0);u(o.term);u(o.until);b(o.eligible);b(o.votes);b(o.candidateCount);b(priorities.indexOf(o.priority));}
 for(const h of c.history){u(h.second);b(h.faction);u(h.term);b(h.holder??255);b(h.votes);b(h.eligible);b((electionReasons as readonly string[]).indexOf(h.reason));}
 if(i!==bytes.length)throw new Error('Council encoding length');return btoa(Array.from(bytes,x=>String.fromCharCode(x)).join(''));
}
export function unpackCivic(raw:unknown):CivicCheckpoint|undefined{
 if(raw===undefined)return emptyCivic();if(typeof raw!=='string'||raw.length>WORLD_CHECKPOINT_CHAR_BUDGET)return;
 if(raw.startsWith('v2:')){try{const c=JSON.parse(raw.slice(3));return validCivicCheckpoint(c)?copyCivic(c):undefined;}catch{return;}}
 if(raw.length>676)return;
 try{const text=atob(raw);if(btoa(text)!==raw||text.length<8)return;const v=new DataView(Uint8Array.from(text,x=>x.charCodeAt(0)).buffer);let i=0;const b=()=>v.getUint8(i++),u=()=>{const n=v.getUint32(i,true);i+=4;return n;};
 const version=b(),nt=b(),no=b(),nh=b(),second=u();if(version!==1||nt>48||no>3||nh>12||text.length!==8+6*nt+18*no+13*nh)return;
 const terms:CivicCheckpoint['terms']=[],offices:CivicOfficeRecord[]=[],history:CivicHistoryRecord[]=[];
 for(let j=0;j<nt;j++)terms.push({id:b(),generation:u(),count:b()});
 for(let j=0;j<no;j++){const faction=b(),holder=b(),generation=u(),term=u(),until=u(),eligible=b(),votes=b(),candidateCount=b(),priority=priorities[b()];if(holder===255&&generation!==0)return;offices.push({faction,holder:holder===255?null:holder,generation:holder===255?null:generation,term,until,eligible,votes,candidateCount,priority});}
 for(let j=0;j<nh;j++){const second=u(),faction=b(),term=u(),holder=b(),votes=b(),eligible=b(),reason=electionReasons[b()];history.push({second,faction,term,holder:holder===255?null:holder,votes,eligible,reason});}
 const c={second,terms,offices,history};return validCivicCheckpoint(c)?c:undefined;
 }catch{return;}
}
/** Advisory civil service delegation; not an elected office or permission.
 * Select from current occupational competency, deterministic ties. */
export function civicDepartments(roster:readonly SocietyCitizen[],faction:number){
 return [{name:'Resources',roles:[0,1,7,8,9]},{name:'Infrastructure',roles:[2,5,6]},{name:'Health and civil services',roles:[4,10]},{name:'Research and commerce',roles:[3,11]}].map(d=>{
 const a=roster.filter(a=>a.faction===faction&&d.roles.includes(a.work)).sort((x,y)=>(y.skill??0)-(x.skill??0)||x.id-y.id)[0];return {name:d.name,holder:a?{id:a.id,generation:a.generation}:null};});
}

/** Shared four-approach queue scheduler: original WarGames policy semantics. */
export function chooseTrafficApproach(queues:readonly number[],active:number,policy:number):number {
 if(queues.length!==4||queues.some(v=>!Number.isFinite(v)||v<0)||!Number.isInteger(active)||active<0||active>3)throw Error('Invalid traffic queue');
 if(policy===0)return (active+1)%4;
 const weights=queues.map((v,i)=>v+(policy===1?0:i*.1));return weights.indexOf(Math.max(...weights));
}
