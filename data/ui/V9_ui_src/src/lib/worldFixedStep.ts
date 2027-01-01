import {isCitizenId,societyIdentityName} from './worldSociety';
import {regionValid,worldZoneId,worldToGrid} from './avatarEmbodiment';
/** Local presentation clock. No authority or wall-clock catch-up. */
export class WorldFixedStep {
  private remainder = 0;
  private dropped = 0;
  readonly step = 1 / 60;
  readonly maxSteps = 6;
  reset() { this.remainder = 0; }
  get droppedSeconds() { return this.dropped; }
  advance(dt: number, active: boolean, tick: (step: number) => void): number {
    if (!active || !Number.isFinite(dt) || dt < 0) { this.reset(); return 0; }
    const accepted = Math.min(dt, this.step * this.maxSteps);
    this.dropped += dt - accepted;
    this.remainder += accepted;
    let count = 0;
    while (count < this.maxSteps && this.remainder + 1e-12 >= this.step) {
      this.remainder = Math.max(0, this.remainder - this.step);
      count++;
      tick(this.step);
    }
    return count;
  }
}

/** World presentation and AgentX motion are separate authority scopes.
 * The backend's idle-asleep display state is not a virtual-world pause.
 * Explicit REM and CORE motion pause still stop AgentX, never other citizens.
 */
export function resolveWorldPause(userPaused: boolean, avatarAction: string | undefined, motionContext: string | undefined) {
  const corePaused = motionContext === "paused";
  const rem = avatarAction === "rem_sleep";
  return {
    worldPaused: userPaused,
    avatarPaused: corePaused || rem,
    reason: userPaused ? "User paused World" : corePaused ? "AgentX motion paused by CORE; citizens not paused" : rem ? "AgentX in REM; citizens not paused" : avatarAction === "asleep" ? "World active; backend avatar idle" : "World active",
  };
}


/** Bounded read-only observation from the mounted local simulation, not CORE authority.
 * No storage, network, private citizen records, or chat prompt injection.
 */
// Local directory. Only one question-scoped record (or a bounded ambiguity
// notice) crosses the chat wire; the full living roster stays in the viewport.
export type WorldPatrolReport={zone:number;target:number;visited:number[];failed:number;rounds:number;phase:'waiting'|'walking'|'transfer'};
export type WorldFieldReport={kind:'interview'|'investigation';status:'traveling'|'completed'|'failed'|'cancelled';zone:number;tick:number;id?:number;generation?:number;health?:number;hunger?:number;motivation?:number;profession?:string;purpose?:string;foodBefore?:number;shortagesBefore?:number;food?:number;shortages?:number};
export type WorldTrafficTrial={status:'running'|'completed'|'cancelled';policy:number;startSecond:number;startTransitions:number;startWaiting:number;baselineRate:number;endSecond?:number;endTransitions?:number;endWaiting?:number};
export type WorldEnvironmentEvidence={zone:number;scope:'selected'|'avatar';food:number;goods:number;residents:number;shortages:number;crimes:number;cases:number;service:number;tax:number;traffic:{drivers:number;moving:number;waiting:number;longWait:number;cellTransitions:number;pedestrianStops:number;reroutes:number;observedZones:number[];routeZones:number[]};patrol:WorldPatrolReport;field?:WorldFieldReport;trial?:WorldTrafficTrial};
const citizenConversationQuestions=['what are the citizens saying','what are they saying to each other','what are the citizens talking about','show citizen chat','show the citizen chat thread','what have the citizens learned','why did the population decrease','why is the population decreasing','how many weddings have occurred','are the citizens self-aware','are the citizens self aware','how many citizens are self-aware','how many citizens are self aware'] as const;
export function parseCitizenConversationRequest(text:string){return typeof text==='string'&&text.length<=120&&citizenConversationQuestions.includes(text.trim().toLowerCase().replace(/[?!.]+$/,'') as typeof citizenConversationQuestions[number]);}
export type CitizenConversationWitness={tick:number;population:number;participants:number;selfModels?:number;reflections?:number;sequence:number;studies:number;marriages:number;weddings:number;leisure:number;projects:number;anchor:number;births:number;deaths:number;residual:number;packets:readonly {seq:number;tick:number;from:number;fg:number;to:number;tg:number;kind:number;zone:number;a:number;b:number}[]};
function cleanCitizenConversation(r:CitizenConversationWitness|undefined,tick:number,citizens:number):CitizenConversationWitness|undefined{
 if(!r||r.tick!==tick||r.population!==citizens||![r.participants,r.sequence,r.studies,r.marriages,r.weddings,r.leisure,r.projects,r.anchor,r.births,r.deaths].every(n=>boundedInt(n))||r.participants>citizens||r.anchor>tick||r.weddings>r.marriages||!Number.isSafeInteger(r.residual)||Math.abs(r.residual)>1e9||!Array.isArray(r.packets)||r.packets.length>8||r.packets.length>r.sequence)return;
 if((r.selfModels!==undefined||r.reflections!==undefined)&&(!boundedInt(r.selfModels,citizens)||!boundedInt(r.reflections)))return;
 const packets=[];let next=r.sequence;
 for(const p of r.packets){if(!p||p.seq!==next--||!boundedInt(p.tick,tick)||!isCitizenId(p.from)||!isCitizenId(p.to)||p.from===p.to||![p.fg,p.tg,p.a,p.b].every(n=>boundedInt(n))||!boundedInt(p.kind,13)||!boundedInt(p.zone,49)||!p.zone||p.kind>=10&&(![37,38,40,44,46].includes(p.zone)||p.a>(p.kind===12?34:12)||p.b>12))return;
 packets.push({seq:p.seq,tick:p.tick,from:p.from,fg:p.fg,to:p.to,tg:p.tg,kind:p.kind,zone:p.zone,a:p.a,b:p.b});}
 return {tick:r.tick,population:r.population,participants:r.participants,selfModels:r.selfModels,reflections:r.reflections,sequence:r.sequence,studies:r.studies,marriages:r.marriages,weddings:r.weddings,leisure:r.leisure,projects:r.projects,anchor:r.anchor,births:r.births,deaths:r.deaths,residual:r.residual,packets};
}
const environmentQuestions=['describe the selected environment','what problems are in the world','what is the traffic situation','where is the dinosaur','what did the field inquiry find','what did the traffic trial find','what did the sobje scan find'] as const;
export function parseWorldEnvironmentRequest(text:string){return typeof text==='string'&&text.length<=120&&(environmentQuestions.includes(text.trim().toLowerCase().replace(/[?!.]+$/,'') as typeof environmentQuestions[number])||parseCitizenConversationRequest(text));}
/** Strip every non-contract value; the backend independently verifies the bounded DTO. */
function cleanEnvironment(e:WorldEnvironmentEvidence|undefined):WorldEnvironmentEvidence|undefined{
 if(!e||!['selected','avatar'].includes(e.scope)||![e.zone,e.food,e.goods,e.residents,e.shortages,e.crimes,e.cases,e.service,e.tax].every(n=>boundedInt(n))||e.zone<1||e.zone>49||e.service>100||e.tax>100)return;
 const t=e.traffic,p=e.patrol,f=e.field,r=e.trial,zoneList=(v:number[])=>Array.isArray(v)&&v.length<=49&&new Set(v).size===v.length&&v.every(n=>boundedInt(n,49)&&n>0);
 if(!t||!p||![t.drivers,t.moving,t.waiting,t.longWait,t.cellTransitions,t.pedestrianStops,t.reroutes,p.failed,p.rounds,p.zone,p.target].every(n=>boundedInt(n))||t.drivers>32||t.moving+t.waiting!==t.drivers||t.longWait>t.waiting||!zoneList(t.observedZones)||!zoneList(t.routeZones)||!zoneList(p.visited)||p.zone<1||p.zone>49||p.target>49||!['waiting','walking','transfer'].includes(p.phase))return;
 const field=f&&['interview','investigation'].includes(f.kind)&&['traveling','completed','failed','cancelled'].includes(f.status)&&boundedInt(f.zone,49)&&f.zone>0&&boundedInt(f.tick)&&[f.id,f.generation,f.health,f.hunger,f.motivation,f.foodBefore,f.shortagesBefore,f.food,f.shortages].every(n=>n===undefined||boundedInt(n))?{kind:f.kind,status:f.status,zone:f.zone,tick:f.tick,id:f.id,generation:f.generation,health:f.health,hunger:f.hunger,motivation:f.motivation,profession:profileText(f.profession)?f.profession:undefined,purpose:profileText(f.purpose)?f.purpose:undefined,foodBefore:f.foodBefore,shortagesBefore:f.shortagesBefore,food:f.food,shortages:f.shortages}:undefined;
 const trial=r&&['running','completed','cancelled'].includes(r.status)&&boundedInt(r.policy,2)&&[r.startSecond,r.startTransitions,r.startWaiting,r.endSecond,r.endTransitions,r.endWaiting].every(n=>n===undefined||boundedInt(n))&&Number.isFinite(r.baselineRate)&&r.baselineRate>=0?{status:r.status,policy:r.policy,startSecond:r.startSecond,startTransitions:r.startTransitions,startWaiting:r.startWaiting,baselineRate:r.baselineRate,endSecond:r.endSecond,endTransitions:r.endTransitions,endWaiting:r.endWaiting}:undefined;
 return {zone:e.zone,scope:e.scope,food:e.food,goods:e.goods,residents:e.residents,shortages:e.shortages,crimes:e.crimes,cases:e.cases,service:e.service,tax:e.tax,traffic:{drivers:t.drivers,moving:t.moving,waiting:t.waiting,longWait:t.longWait,cellTransitions:t.cellTransitions,pedestrianStops:t.pedestrianStops,reroutes:t.reroutes,observedZones:t.observedZones.slice(),routeZones:t.routeZones.slice()},patrol:{zone:p.zone,target:p.target,visited:p.visited.slice(),failed:p.failed,rounds:p.rounds,phase:p.phase},field,trial};
}
export type WorldCitizenRef=Readonly<{id:number;generation:number;name:string}>;
export type WorldCitizenProfile=Readonly<WorldCitizenRef & {
 faction:number;role:number;profession:string;phase:string;residence:number;age:number;skill:number;xp:number;rank:number;wallet:number;
 health:number;hunger:number;illness:number;injury:number;education:number;motivation:number;experience:number;purpose:string;
 council:boolean;quests:number;visits:number;contacts:number;
 selfModel?:Readonly<{observedTick:number;turns:number;goal:number;reviews:number;progress:number;outcome:number;wellbeing:number;stress:number;preferredGoal:number}>;
 scene?:Readonly<{zone:number;kind:'work'|'social'|'market'|'travel'|'rest'|'research';motion:'moving'|'traveling'|'waiting'|'stationary'|'paused';cellX:number;cellZ:number;destinationZone?:number;destinationSite?:string}>;
}>;
export type WorldCitizenRequest=Readonly<{intent:'activity'|'profile'|'location'|'rank'|'health'|'occupation'|'self';selector:string;explicit:boolean}>;
export type WorldCitizenLookup=Readonly<{status:'found'|'ambiguous'|'not_found'|'unavailable';profile?:WorldCitizenProfile;matches?:number;candidates?:readonly WorldCitizenRef[]}>;
const boundedInt=(v:unknown,max=1e9):v is number=>typeof v==='number'&&Number.isSafeInteger(v)&&v>=0&&v<=max;
const citizenRefValid=(v:WorldCitizenRef)=>!!v&&isCitizenId(v.id)&&boundedInt(v.generation)&&v.name===societyIdentityName(v.id,v.generation);
const profileText=(v:unknown,max=48):v is string=>typeof v==='string'&&v.length>=1&&v.length<=max&&/^[A-Za-z][A-Za-z0-9 /-]*$/.test(v);
export function validWorldCitizenProfile(p:WorldCitizenProfile):boolean{
 if(!citizenRefValid(p)||!boundedInt(p.faction,2)||!boundedInt(p.role,11)||!profileText(p.profession)||!profileText(p.purpose)||!['Childhood','Education','Retired','Recovering','Seeking work','Working'].includes(p.phase)||!boundedInt(p.residence,49)||p.residence<1||!boundedInt(p.age)||![p.skill,p.health,p.hunger,p.illness,p.injury,p.education,p.motivation].every(v=>boundedInt(v,100))||![p.xp,p.experience,p.quests,p.visits,p.contacts].every(v=>boundedInt(v))||!boundedInt(p.wallet,10000)||p.rank!==1+Math.min(99,Math.floor(Math.sqrt(p.xp/10)))||typeof p.council!=='boolean')return false;
 const m=p.selfModel;
 if(m!==undefined&&(!m||!boundedInt(m.observedTick)||!boundedInt(m.turns)||!boundedInt(m.goal,8)||!boundedInt(m.reviews,m.turns)||!boundedInt(m.progress,m.reviews)||![-1,0,1].includes(m.outcome)||!boundedInt(m.wellbeing,100)||!boundedInt(m.stress,100)||!(m.preferredGoal===0||boundedInt(m.preferredGoal,8)&&m.preferredGoal>=3)))return false;
 const s=p.scene;
 return s===undefined||(!!s&&boundedInt(s.zone,49)&&s.zone>0&&['work','social','market','travel','rest','research'].includes(s.kind)&&['moving','traveling','waiting','stationary','paused'].includes(s.motion)&&regionValid({x:s.cellX,z:s.cellZ})&&worldZoneId(s.cellX,s.cellZ)===s.zone&&(s.destinationZone===undefined||boundedInt(s.destinationZone,49)&&s.destinationZone>0)&&(s.destinationSite===undefined||typeof s.destinationSite==="string"&&/^[a-z0-9_-]{1,40}$/.test(s.destinationSite)));
}
const citizenSelector=(s:string)=>s.trim().replace(/[“”"]/g,'').replace(/\s*·\s*/g,' ').replace(/\s+/g,' ').toLowerCase();
// Whole-question selectors only. Explicit civilian/citizen requests may use
// the local World lane even from the normal chat surface. Bare names require
// an explicitly selected World Avatar target.
export function parseWorldCitizenRequest(text:string):WorldCitizenRequest|undefined{
 if(typeof text!=='string'||text.length>220||/[\r\n;\x00]/.test(text))return;
 const q=text.trim().replace(/[?!\.]+$/,'').replace(/’/g,"'").replace(/^(?:sarah|agentx)[, ]+ /i,'').replace(/^(?:sarah|agentx)[:, ]+/i,'').trim();
 const patterns:[WorldCitizenRequest['intent'],RegExp][]=[
  ['self',/^(?:what is|what's) (.+?) (?:thinking|learning|working toward)(?: right now)?$/i],
  ['self',/^(?:what is|what's|show me) (.+?)(?:'s|s') (?:self-awareness|self awareness|self-model|self model|cognitive state|goals?)$/i],
  ['self',/^is (.+?) self[- ]aware$/i],
  ['activity',/^(?:what is|what's) (.+?) (?:doing(?: right now| currently)?|currently doing)$/i],
  ['location',/^where is (.+?)(?: right now| currently)?$/i],
  ['rank',/^(?:what is|what's) (.+?)(?:'s|s') (?:rank|level|xp)$/i],
  ['health',/^(?:how is|how's) (.+?)(?: doing| feeling)?$/i],
  ['health',/^(?:what is|what's) (.+?)(?:'s|s') (?:health|condition)$/i],
  ['occupation',/^(?:what is|what's) (.+?)(?:'s|s') (?:job|occupation|profession|career)$/i],
  ['profile',/^(?:tell me about|who is|show(?: me)?|inspect|profile of) (.+)$/i],
  ['profile',/^(?:what are|what is|what's) (.+?)(?:'s|s') (?:stats|profile)$/i]
 ];
 for(const [intent,pattern] of patterns){const m=q.match(pattern);if(!m)continue;
  let value=m[1].trim();const explicit=/^(?:the )?(?:selected |this )?(?:world )?(?:civilian|citizen)\b/i.test(value)||/^(?:the )?selected (?:civilian|citizen)$/i.test(value);
  if(/^(?:the )?(?:selected|this) (?:civilian|citizen)$/i.test(value))return {intent,selector:'selected',explicit:true};
  value=value.replace(/^(?:the )?(?:world )?(?:civilian|citizen)\s+/i,'');
  const selector=citizenSelector(value);
  if(/^(?:c?\d{1,10}(?:[ /]g\d{1,10})?|[a-z]{2,16} [a-z]{2,16}(?: \d{1,10}\/g\d{1,10})?)$/.test(selector))return {intent,selector,explicit};
 }
 return;
}
export function matchesWorldCitizenSelector(ref:WorldCitizenRef,selector:string):boolean{
 const s=citizenSelector(selector),name=citizenSelector(ref.name);
 if(s===name||s===name.split(/ \d+\/g\d+$/)[0])return true;
 const id=s.match(/^c?(\d{1,10})(?:[ /]g(\d{1,10}))?$/);
 return !!id&&Number(id[1])===ref.id+1&&(id[2]===undefined||Number(id[2])===ref.generation);
}
function cleanCitizenProfile(p:WorldCitizenProfile):WorldCitizenProfile{
 const {id,generation,name,faction,role,profession,phase,residence,age,skill,xp,rank,wallet,health,hunger,illness,injury,education,motivation,experience,purpose,council,quests,visits,contacts,selfModel,scene}=p;
 return Object.freeze({id,generation,name,faction,role,profession,phase,residence,age,skill,xp,rank,wallet,health,hunger,illness,injury,education,motivation,experience,purpose,council,quests,visits,contacts,selfModel:selfModel?Object.freeze({observedTick:selfModel.observedTick,turns:selfModel.turns,goal:selfModel.goal,reviews:selfModel.reviews,progress:selfModel.progress,outcome:selfModel.outcome,wellbeing:selfModel.wellbeing,stress:selfModel.stress,preferredGoal:selfModel.preferredGoal}):undefined,scene:scene?Object.freeze({zone:scene.zone,kind:scene.kind,motion:scene.motion,cellX:scene.cellX,cellZ:scene.cellZ,destinationZone:scene.destinationZone,destinationSite:scene.destinationSite}):undefined});
}
export const WORLD_EYE_HEIGHT_RATIO=.92;
export const EMBODIED_VISION={fov:78,near:.018,eyeForwardRatio:.135,headClipRatio:.83,minPitch:-1.35,maxPitch:1.05,maxHeadYaw:Math.PI*75/180,dragSensitivity:.004} as const;
export function constrainEmbodiedYaw(yaw:number,bodyYaw:number){
 const relative=Math.atan2(Math.sin(yaw-bodyYaw),Math.cos(yaw-bodyYaw));
 return bodyYaw+Math.max(-EMBODIED_VISION.maxHeadYaw,Math.min(EMBODIED_VISION.maxHeadYaw,relative));
}
export function embodiedLook(yaw:number,pitch:number,dx:number,dy:number){
 const tau=Math.PI*2;
 return {yaw:((yaw-dx*EMBODIED_VISION.dragSensitivity+Math.PI)%tau+tau)%tau-Math.PI,pitch:Math.max(EMBODIED_VISION.minPitch,Math.min(EMBODIED_VISION.maxPitch,pitch-dy*EMBODIED_VISION.dragSensitivity))};
}

// View-space walking stays on the existing bounded grid. No independent avatar
// movement or headset/device permission is introduced by camera orientation.
export function worldViewDirection(yaw:number,key:string):{x:number;z:number}|undefined{
 if(!Number.isFinite(yaw))return;
 const direction:Record<string,number>={w:0,arrowup:0,d:-Math.PI/2,arrowright:-Math.PI/2,s:Math.PI,arrowdown:Math.PI,a:Math.PI/2,arrowleft:Math.PI/2};
 const angle=direction[key];if(angle===undefined)return;
 return {x:Math.round(Math.sin(yaw+angle)),z:Math.round(Math.cos(yaw+angle))};
}

export type WorldObservation = Readonly<{
  tick: number; activeSeconds: number; citizens: number; observed: number;
  moving: number; traveling: number; waiting: number; meetings: number;
  worldPaused: boolean; avatarPaused: boolean;
  avatarPosition?: Readonly<{x:number;y:number;z:number}>;
  avatarActivity?: "paused"|"walking"|"flying"|"mounted"|"observing";
  destinationSite?: string;
  environmentEvidence?:WorldEnvironmentEvidence;
  visionReceipt?:string;
  avatarZone?:number; cameraMode?:"orbit"|"first_person"; nearbySite?:string; citizenLookup?:WorldCitizenLookup;
  ecosystem?:Readonly<{zones:number;food:number;wood:number;ore:number;births:number;construction:number;pressure:number;experiments:number}>;
  citizenConversation?:CitizenConversationWitness;
  civilization?:Readonly<{deaths:number;crimes:number;residentialZones:number;regionalHomes:number;businesses:number;transportRoutes:number;shortages:number}>;
  remoteCitizens?:number; regionalVisits?:number; occupationalTasks?:number; researchJobs?:number; questsCompleted?:number; electedOffices?:number; weather?:"clear"|"cloudy"|"rain"|"storm"|"snow";
}>;
export class WorldObservationChannel {
  private owner: symbol | undefined;
  private latest: WorldObservation | undefined;
  private receivedAt = -Infinity;
  private scan:{id:string;at:number}|undefined;
  private roster:readonly WorldCitizenProfile[]|undefined;
  private selected:Readonly<{id:number;generation:number}>|undefined;
  constructor(private readonly now: () => number = () => performance.now()) {}
  open(): symbol {
    this.owner = Symbol('world observation session');
    this.latest = undefined; this.receivedAt = -Infinity; this.roster=undefined;this.selected=undefined;this.scan=undefined;
    return this.owner;
  }
  close(owner: symbol): void {
    if (owner !== this.owner) return;
    this.owner = undefined; this.latest = undefined; this.receivedAt = -Infinity; this.roster=undefined;this.selected=undefined;this.scan=undefined;
  }
  publish(owner: symbol, value: WorldObservation, roster?:readonly WorldCitizenProfile[]): boolean {
    if (owner !== this.owner) return false;
    const {tick, activeSeconds, citizens, observed, moving, traveling, waiting, meetings, worldPaused, avatarPaused} = value;
    const numbers = [tick,activeSeconds,citizens,observed,moving,traveling,waiting,meetings];
    const {remoteCitizens,regionalVisits,occupationalTasks,researchJobs,weather,questsCompleted,electedOffices}=value;
    const extras=[remoteCitizens,regionalVisits,occupationalTasks,researchJobs,questsCompleted,electedOffices];
    if(extras.some(n=>n!==undefined&&(!Number.isSafeInteger(n)||n<0||n>1e9))||electedOffices!==undefined&&electedOffices>3||remoteCitizens!==undefined&&remoteCitizens>observed||occupationalTasks!==undefined&&regionalVisits!==undefined&&occupationalTasks>regionalVisits||weather!==undefined&&!(["clear","cloudy","rain","storm","snow"] as const).includes(weather))return false;
    const eco=value.ecosystem;
    if(eco!==undefined&&(!eco||eco.zones!==49||![eco.food,eco.wood,eco.ore,eco.births,eco.construction,eco.experiments,eco.pressure].every(n=>Number.isSafeInteger(n)&&n>=0&&n<=1e9)||eco.pressure>7||eco.experiments>128))return false;
    const life=value.civilization;if(life!==undefined&&(!life||![life.deaths,life.crimes,life.residentialZones,life.regionalHomes,life.businesses,life.transportRoutes,life.shortages].every(n=>Number.isSafeInteger(n)&&n>=0&&n<=1e9)||life.residentialZones>49||life.residentialZones>citizens))return false;
    const now = this.now();
    if (!numbers.every(n => Number.isSafeInteger(n) && n >= 0 && n <= 1e9) || !Number.isFinite(now) ||
        observed > citizens || moving > observed || traveling > observed || waiting > observed ||
        typeof worldPaused !== 'boolean' || typeof avatarPaused !== 'boolean') return false;
    const {avatarActivity,destinationSite}=value;
    if(avatarActivity!==undefined&&!( ["paused","walking","flying","mounted","observing"] as const).includes(avatarActivity))return false;
    if(destinationSite!==undefined&&(typeof destinationSite!=="string"||! /^(home|west|east|market|clinic|forest|lake|mountain|farm|research|timberworks|fishery|depot|industry|civic|observatory|cryptology|volcano|zone-hotzone|zone-desert|zone-winter|zone-wilderness|zone-highlands|zone-agriculture|zone-maritime|zone-space_industry|zone-volcanic_frontier|zone-ancient_civilizations|zone-savanna|zone-arctic_glaciers|zone-frozen_frontier|zone-geothermal_industries|zone-alpine_wilderness|zone-rainforest_preserve|zone-mining_refineries|zone-freshwater_lakes|zone-advanced_research|zone-rural_frontier|zone-coastal_communities|zone-deep_ocean|zone-island_archipelago|zone-aerospace_range|regional-airport|maritime-port)$/.test(destinationSite)))return false;
    const position=value.avatarPosition;
    if(value.avatarZone!==undefined&&(!boundedInt(value.avatarZone,49)||value.avatarZone<1)||value.cameraMode!==undefined&&!['orbit','first_person'].includes(value.cameraMode)||value.nearbySite!==undefined&&(typeof value.nearbySite!=='string'||! /^[a-z0-9_-]{1,40}$/.test(value.nearbySite)))return false;
    if(roster!==undefined&&(!Array.isArray(roster)||roster.length!==citizens||!roster.every(p=>validWorldCitizenProfile(p)&&(!p.selfModel||p.selfModel.observedTick<=tick))||new Set(roster.map(p=>p.id)).size!==roster.length))return false;
    if(position&&![position.x,position.y,position.z].every(n=>Number.isFinite(n)&&Math.abs(n)<=100000))return false;
    // Avatar's published grid coordinate must match the actual scene position if both are supplied.
    if(position&&value.avatarZone!==undefined){const cell=worldToGrid(position.x,position.z);if(!regionValid(cell)||worldZoneId(cell.x,cell.z)!==value.avatarZone)return false;}
    this.roster=roster?.map(cleanCitizenProfile);
    this.latest = Object.freeze({citizenConversation:cleanCitizenConversation(value.citizenConversation,tick,citizens),environmentEvidence:cleanEnvironment(value.environmentEvidence),tick,activeSeconds,citizens,observed,moving,traveling,waiting,meetings,worldPaused,avatarPaused,remoteCitizens,regionalVisits,occupationalTasks,researchJobs,weather,questsCompleted,electedOffices,ecosystem:eco?Object.freeze({zones:eco.zones,food:eco.food,wood:eco.wood,ore:eco.ore,births:eco.births,construction:eco.construction,pressure:eco.pressure,experiments:eco.experiments}):undefined,civilization:life?Object.freeze({deaths:life.deaths,crimes:life.crimes,residentialZones:life.residentialZones,regionalHomes:life.regionalHomes,businesses:life.businesses,transportRoutes:life.transportRoutes,shortages:life.shortages}):undefined,avatarActivity,destinationSite,avatarZone:value.avatarZone,cameraMode:value.cameraMode,nearbySite:value.nearbySite,avatarPosition:position?Object.freeze({x:position.x,y:position.y,z:position.z}):undefined});
    this.receivedAt = now;
    return true;
  }
  offerVisionReceipt(receipt:string,capture:WorldVisionCapture):void{
    const current=this.read();if(current&&current.cameraMode==='first_person'&&/^rcpt_[a-f0-9]{32}$/.test(receipt)&&capture.tick<=current.tick+10&&Date.now()-capture.capturedAtMs<=30000&&Date.now()>=capture.capturedAtMs)this.scan={id:receipt,at:this.now()};
  }
  clearVisionReceipt(){this.scan=undefined;}
  select(owner:symbol, identity:Readonly<{id:number;generation:number}>|undefined):void{
    if(owner!==this.owner)return;
    this.selected=identity&&isCitizenId(identity.id)&&boundedInt(identity.generation)?{id:identity.id,generation:identity.generation}:undefined;
  }
  readCitizen(id:number,generation:number):WorldCitizenProfile|undefined{
    return this.read()?this.roster?.find(p=>p.id===id&&p.generation===generation):undefined;
  }
  selectedCitizen():WorldCitizenProfile|undefined{
    return this.selected?this.readCitizen(this.selected.id,this.selected.generation):undefined;
  }
  readForChat(question=""): (WorldObservation & {capturedAtMs:number}) | undefined {
    const value=this.read();if(!value)return;
    const q=parseWorldEnvironmentRequest(question)?undefined:parseWorldCitizenRequest(question);
    let citizenLookup:WorldCitizenLookup|undefined;
    if(q){
      if(!this.roster||q.selector==='selected'&&!this.selected)citizenLookup={status:'unavailable'};
      else{
        const matched=this.roster.filter(p=>q.selector==='selected'?p.id===this.selected?.id&&p.generation===this.selected.generation:matchesWorldCitizenSelector(p,q.selector));
        citizenLookup=matched.length===1?{status:'found',profile:matched[0]}:matched.length?{status:'ambiguous',matches:matched.length,candidates:matched.slice(0,4).map(({id,generation,name})=>({id,generation,name}))}:{status:'not_found'};
      }
    }
    return {...value,citizenConversation:parseCitizenConversationRequest(question)?value.citizenConversation:undefined,environmentEvidence:parseWorldEnvironmentRequest(question)&&!parseCitizenConversationRequest(question)?value.environmentEvidence:undefined,visionReceipt:parseWorldEnvironmentRequest(question)&&question.trim().toLowerCase().replace(/[?!.]+$/,"")==="what did the sobje scan find"&&this.scan&&this.now()-this.scan.at<=30000?this.scan.id:undefined,citizenLookup,capturedAtMs:Date.now()-(this.now()-this.receivedAt)};
  }
  activityWitness() {
    const observation=this.read();
    return observation&&this.owner?{epoch:this.owner,receivedAt:this.receivedAt,observation}:undefined;
  }
  read(): WorldObservation | undefined {
    const age = this.now() - this.receivedAt;
    return this.owner && Number.isFinite(age) && age >= 0 && age <= 5000 ? this.latest : undefined;
  }
}
export const worldObservationChannel = new WorldObservationChannel();

/** Synthetic viewport pixels remain separate from generation-bound model metadata. */
/** Session-scoped survey index; no persistent storage or new execution authority. */
export class WorldSurveyTracker {
  private readonly observed = new Set<string>();
  private nextAt = 0;
  private pending: string | null = null;
  private candidate: string | null = null;
  private candidateAt = 0;
  static readonly maxViews = 4096;
  static readonly intervalMs = 20000;
  static readonly dwellMs = 2000;
  reset() { this.observed.clear(); this.nextAt = 0; this.pending = null; this.candidate = null; this.candidateAt = 0; }
  get size() { return this.observed.size; }
  has(key: string) { return this.observed.has(key); }
  static viewKey(zone: number, eye: {x:number;y:number;z:number}, yaw: number, pitch: number): string | null {
    if (!Number.isInteger(zone) || zone < 1 || zone > 49 ||
        ![eye.x, eye.y, eye.z, yaw, pitch].every(Number.isFinite)) return null;
    const turn = Math.PI * 2;
    const heading = Math.floor((((yaw % turn) + turn) % turn) / (turn / 8));
    const tilt = Math.round(pitch / (Math.PI / 6));
    return [zone, Math.floor(eye.x/6), Math.floor(eye.y/6), Math.floor(eye.z/6), heading, tilt].join(":");
  }
  consider(zone: number, eye: {x:number;y:number;z:number}, yaw: number, pitch: number, now: number): string | null {
    const key = WorldSurveyTracker.viewKey(zone,eye,yaw,pitch);
    if (!key || !Number.isFinite(now)) return null;
    if (this.candidate !== key) { this.candidate = key; this.candidateAt = now; return null; }
    if (this.pending || now < this.nextAt || now - this.candidateAt < WorldSurveyTracker.dwellMs || this.observed.has(key)) return null;
    this.pending = key;
    this.nextAt = now + WorldSurveyTracker.intervalMs;
    return key;
  }
  finish(key: string, verified: boolean, actualView?: string | null) {
    if (this.pending !== key) return;
    this.pending = null;
    if (verified && actualView) this.record(actualView);
  }
  record(key: string) {
    if (typeof key!=='string'||key.length>100||!key||this.observed.has(key)) return;
    if (this.observed.size >= WorldSurveyTracker.maxViews) {
      const oldest = this.observed.values().next().value;
      if (oldest !== undefined) this.observed.delete(oldest);
    }
    this.observed.add(key);
  }
}
export type WorldSceneHint={u:number;v:number;label:string;source:"scene_geometry_candidate"};
export function sceneHintsForRegion(box:readonly number[],hints:readonly WorldSceneHint[]){
 if(box.length!==4)return [];
 const counts=new Map<string,number>();
 for(const h of hints.slice(0,37))if(h.u>=box[0]&&h.u<=box[2]&&h.v>=box[1]&&h.v<=box[3])counts.set(h.label,(counts.get(h.label)??0)+1);
 return [...counts].sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])).slice(0,3).map(([label])=>label);
}
export type WorldVisionCapture={surface?:"home";request:number;dataUrl:string;width:number;height:number;capturedAtMs:number;tick:number;sceneHints?:WorldSceneHint[];viewpoint?:{zone:number;eye:{x:number;y:number;z:number};yaw:number;pitch:number}};
export type WorldVisionTarget={id:number;label:string;bbox:[number,number,number,number];color:string;confidence:number|null};
export type WorldVisionScan={audit_id:string;captured_at_ms:number;method:"pixel_regions"|"model";width:number;height:number;targets:WorldVisionTarget[]};
export function worldVisionHeading(yaw:number):string{
 const degrees=((180-yaw*180/Math.PI)%360+360)%360;
 return `${["N","NE","E","SE","S","SW","W","NW"][Math.round(degrees/45)%8]} ${Math.round(degrees)%360}°`;
}
export function readWorldVisionScan(value:unknown,capture:WorldVisionCapture):WorldVisionScan|null{
 if(!value||typeof value!=="object")return null;
 const v=value as Record<string,unknown>;
 if(v.ok!==true||v.schema!=="SMWORLD_SOBJE_V1"||v.source!=="SarahMemorySOBJE.virtual_world_frame"
 ||v.simulation_only!==true||["physical_action_authority","execution_authority","learning_allowed","identity_verified"].some(k=>v[k]!==false)
 ||v.captured_at_ms!==capture.capturedAtMs||typeof v.audit_id!=="string"||!/^rcpt_[a-f0-9]{32}$/.test(v.audit_id)
 ||(v.method!=="pixel_regions"&&v.method!=="model")||typeof v.width!=="number"||typeof v.height!=="number"
 ||!Number.isInteger(v.width)||!Number.isInteger(v.height)||v.width<1||v.height<1||v.width>capture.width||v.height>capture.height
 ||!Array.isArray(v.targets)||v.targets.length>8)return null;
 const targets:WorldVisionTarget[]=[];
 for(const [i,t] of v.targets.entries()){
  if(!t||typeof t!=="object"||t.id!==i+1||typeof t.label!=="string"||!/^[A-Za-z0-9 /-]{1,64}$/.test(t.label)
  ||typeof t.color!=="string"||!/^[a-z]{1,20}$/.test(t.color)||!Array.isArray(t.bbox)||t.bbox.length!==4
  ||!t.bbox.every((n:unknown)=>typeof n==="number"&&Number.isFinite(n)&&n>=0&&n<=1)
  ||t.bbox[0]>=t.bbox[2]||t.bbox[1]>=t.bbox[3]
  ||(v.method==="pixel_regions"?(t.confidence!==null||t.label!=="Unclassified color region"):(typeof t.confidence!=="number"||!Number.isFinite(t.confidence)||t.confidence<0||t.confidence>1)))return null;
  targets.push({id:t.id,label:t.label,bbox:[...t.bbox] as WorldVisionTarget["bbox"],color:t.color,confidence:t.confidence});
 }
 return {audit_id:v.audit_id,captured_at_ms:capture.capturedAtMs,method:v.method,width:v.width,height:v.height,targets};
}
