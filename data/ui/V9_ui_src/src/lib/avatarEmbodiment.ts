import {sampleRegionalWeather,sampleZoneWeather} from './worldClimate';
import {isCitizenId,chooseTrafficApproach,SOCIETY_POLICY,validCivicCheckpoint,type CivicCheckpoint} from './worldSociety';
export {WorldResearchComputer} from './worldVirtualCPU';
/** R22–R28 session-local visual tools. No network, storage or execution authority. */
export type GridCell = { x: number; z: number };
export const WORLD_WIDTH=24, WORLD_DEPTH=20, WORLD_CELL=1.2;
// A single visual unit system: adults 0.68, doors 0.82, houses 1.70.
export const WORLD_HUMAN_HEIGHT=.68, WORLD_RIVER_X=11;
export const WORLD_BRIDGES=[4,10,16] as const;
export const WORLD_SPAWN:GridCell={x:1,z:1};
export const WORLD_GUEST:GridCell={x:2,z:1};
export const cellKey=(p:GridCell)=>p.z*WORLD_WIDTH+p.x;
export function validCell(p:GridCell){return Number.isInteger(p.x)&&Number.isInteger(p.z)&&p.x>=0&&p.x<WORLD_WIDTH&&p.z>=0&&p.z<WORLD_DEPTH;}
export type CivilizationSnapshot={tick:number;stage:number;homes:number[];citizens:{id:number;faction:number;x:number;y:number;work:number;generation?:number;homeZone?:number;career?:number;cognitiveGoal?:number;cognitivePeer?:number;skill?:number;wallet?:number;vehicle?:number;arenaFitness?:number;xp?:number;courseRounds?:number[];navigationPractice?:NavigationPractice}[]};
export function isRiver(cell:GridCell){return cell.x===WORLD_RIVER_X&&!WORLD_BRIDGES.some(z=>z===cell.z);}
export function isStreet(cell:GridCell){return [1,6,10,12,17,22].includes(cell.x)||[1,4,7,10,13,16,19].includes(cell.z);}
export const WORLD_WORK_LABELS=['Farming','Forestry','Construction','Research','Clinic','Craft workshop','Forge','Hunting','Gathering','Fishery','Civil defense','Market'] as const;
// Existing population and persisted faction homes are retained. New districts reserve roads and workspaces.
export const WORLD_WORK_SITES:GridCell[][]=[
  [{x:3,z:4},{x:4,z:16},{x:6,z:7},{x:6,z:13},{x:2,z:7},{x:3,z:10},{x:4,z:13},{x:2,z:16},{x:5,z:16},{x:10,z:4},{x:1,z:13},{x:5,z:10}],
  [{x:19,z:4},{x:20,z:16},{x:17,z:7},{x:17,z:13},{x:18,z:7},{x:19,z:10},{x:20,z:13},{x:21,z:16},{x:18,z:16},{x:12,z:4},{x:22,z:13},{x:21,z:10}],
  [{x:8,z:16},{x:9,z:4},{x:10,z:7},{x:12,z:13},{x:7,z:7},{x:8,z:10},{x:13,z:13},{x:14,z:16},{x:9,z:16},{x:10,z:16},{x:14,z:7},{x:13,z:10}],
];
export function settlementLayout(world:CivilizationSnapshot, guest=false){
  const houses:{cell:GridCell;faction:number}[]=[];
  const blocked=new Set<number>();
  for(let z=0;z<WORLD_DEPTH;z++)if(isRiver({x:WORLD_RIVER_X,z}))blocked.add(cellKey({x:WORLD_RIVER_X,z}));
  const lots=[ [2,3,4,5], [18,19,20,21], [7,8,13,14] ].map(xs=>[2,5,8,11].flatMap(z=>xs.map(x=>({x,z}))));
  for(let f=0;f<3;f++){const n=Number.isFinite(world.homes[f])?Math.max(0,Math.min(16,Math.floor(world.homes[f]))):0;for(const cell of lots[f].slice(0,n)){blocked.add(cellKey(cell));houses.push({cell,faction:f});}}
  if(guest)blocked.add(cellKey(WORLD_GUEST));
  return {houses,blocked};
}
export function citizenDestination(a:CivilizationSnapshot['citizens'][number]):GridCell{
  const sites=WORLD_WORK_SITES[a.faction]||WORLD_WORK_SITES[0];return sites[a.work]||sites[0];
}
export function worldToGrid(x:number,z:number):GridCell{return {x:Math.round(x/WORLD_CELL+(WORLD_WIDTH-1)/2),z:Math.round(z/WORLD_CELL+(WORLD_DEPTH-1)/2)};}
export function planSettlementRoute(start:GridCell,goal:GridCell,blocked:ReadonlySet<number>):GridCell[]|null{
  if(!validCell(start)||!validCell(goal)||blocked.has(cellKey(goal)))return null;
  const key=cellKey(start),end=cellKey(goal),queue=[key],parent=new Map<number,number>([[key,-1]]);
  for(let i=0;i<queue.length;i++){
    const k=queue[i];if(k===end)break;
    const x=k%WORLD_WIDTH,z=Math.floor(k/WORLD_WIDTH);
    for(const next of [{x:x-1,z},{x:x+1,z},{x,z:z-1},{x,z:z+1}]){
      const nk=cellKey(next);if(!validCell(next)||blocked.has(nk)||parent.has(nk))continue;parent.set(nk,k);queue.push(nk);
    }
  }
  if(!parent.has(end))return null;const route:GridCell[]=[];
  for(let k=end;k!==key;k=parent.get(k)!){route.push({x:k%WORLD_WIDTH,z:Math.floor(k/WORLD_WIDTH)});}
  return route.reverse();
}
export function gridToWorld(cell:GridCell):[number,number,number]{return [(cell.x-(WORLD_WIDTH-1)/2)*WORLD_CELL,0,(cell.z-(WORLD_DEPTH-1)/2)*WORLD_CELL];}

/** Strict self-contained GLB v2 import subset. No external URI or decoder extensions. */
export function inspectLocalAvatarGlb(buffer:ArrayBuffer){
  if(buffer.byteLength<28||buffer.byteLength>64*1024*1024)throw Error('GLB must be 28 bytes to 64 MiB.');
  const v=new DataView(buffer);
  if(v.getUint32(0,true)!==0x46546c67||v.getUint32(4,true)!==2||v.getUint32(8,true)!==buffer.byteLength)throw Error('Invalid GLB v2 header.');
  const n=v.getUint32(12,true),binAt=20+n;
  if(n<2||n>8*1024*1024||n%4||v.getUint32(16,true)!==0x4e4f534a||binAt+8>buffer.byteLength||v.getUint32(binAt+4,true)!==0x004e4942)throw Error('Expected JSON and embedded BIN chunks only.');
  const binLength=v.getUint32(binAt,true),dataAt=binAt+8;
  if(binLength%4||dataAt+binLength!==buffer.byteLength)throw Error('Invalid BIN chunk.');
  const g=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array(buffer,20,n)).trim());
  if(g?.asset?.version!=='2.0'||!Array.isArray(g.buffers)||g.buffers.length!==1||g.buffers[0].uri!==undefined||!Number.isSafeInteger(g.buffers[0].byteLength)||g.buffers[0].byteLength>binLength||g.buffers[0].byteLength<1||binLength-g.buffers[0].byteLength>3)throw Error('External or malformed buffer.');
  if((g.extensionsUsed?.length||0)||(g.extensionsRequired?.length||0))throw Error('Only standard self-contained GLB assets are supported.');
  // Reject every URI / extension, including ones nested in unexpected JSON fields.
  const stack=[g];let visited=0;while(stack.length){const item=stack.pop();if(!item||typeof item!=='object')continue;if(++visited>400000)throw Error('GLB metadata too complex.');for(const [k,val] of Object.entries(item)){if(k==='uri'||k==='extensions')throw Error('External or extension resources are not supported.');if(val&&typeof val==='object')stack.push(val);}}
  const arrays=['nodes','meshes','accessors','bufferViews','images','textures','materials','animations','skins','scenes'];
  for(const key of arrays)if(g[key]!==undefined&&(!Array.isArray(g[key])||g[key].length>({nodes:512,meshes:64,accessors:16384,bufferViews:16384,images:8,textures:16,materials:64,animations:64,skins:4,scenes:8}[key]!)))throw Error('GLB exceeds preview limits: '+key);
  const views=g.bufferViews||[],accessors=g.accessors||[];
  for(const b of views){const offset=b.byteOffset??0;if(b.buffer!==0||!Number.isSafeInteger(offset)||offset<0||!Number.isSafeInteger(b.byteLength)||b.byteLength<1||offset+b.byteLength>g.buffers[0].byteLength)throw Error('Buffer view outside GLB.');}
  const componentBytes:Record<number,number>={5120:1,5121:1,5122:2,5123:2,5125:4,5126:4},sizes:Record<string,number>={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT2:4,MAT3:9,MAT4:16};
  for(const a of accessors){const b=views[a.bufferView],bytes=componentBytes[a.componentType]*sizes[a.type],offset=a.byteOffset??0,stride=b?.byteStride??bytes;if(a.sparse||!b||!Number.isSafeInteger(a.count)||a.count<1||a.count>1500000||!Number.isSafeInteger(bytes)||bytes<1||!Number.isSafeInteger(offset)||offset<0||!Number.isSafeInteger(stride)||stride<bytes||offset+(a.count-1)*stride+bytes>b.byteLength)throw Error('Invalid or unsupported accessor.');}
  let vertices=0;for(const mesh of g.meshes||[]){if(!Array.isArray(mesh.primitives)||mesh.primitives.length>16)throw Error('Invalid mesh.');for(const prim of mesh.primitives){const pos=accessors[prim.attributes?.POSITION];if(!pos||pos.type!=='VEC3'||pos.componentType!==5126)throw Error('Missing vertex positions.');vertices+=pos.count;}}
  if(vertices<1||vertices>500000)throw Error('Preview vertex budget exceeded.');
  let texturePixels=0;for(const im of g.images||[]){const b=views[im.bufferView];if(!b||im.mimeType!=='image/png'||b.byteLength<24)throw Error('Use embedded PNG texture maps for local GLB previews.');const at=dataAt+(b.byteOffset??0);if(v.getUint32(at)!==0x89504e47||v.getUint32(at+4)!==0x0d0a1a0a||v.getUint32(at+12)!==0x49484452)throw Error('Invalid PNG texture.');const w=v.getUint32(at+16),h=v.getUint32(at+20);if(!w||!h||w>4096||h>4096)throw Error('Texture exceeds 4096px limit.');texturePixels+=w*h;}
  if(texturePixels>32*1024*1024)throw Error('Total texture budget exceeded.');
  const nodes=g.nodes||[];for(const node of nodes)if(node.children&&(!Array.isArray(node.children)||node.children.some((c:unknown)=>!Number.isInteger(c)||Number(c)<0||Number(c)>=nodes.length)))throw Error('Invalid node graph.');
  const marks=new Uint8Array(nodes.length);function visit(i:number,depth=0){if(depth>128||marks[i]===1)throw Error('Cyclic or excessive node graph.');if(marks[i]===2)return;marks[i]=1;for(const j of nodes[i].children||[])visit(j,depth+1);marks[i]=2;}for(let i=0;i<nodes.length;i++)visit(i);
  return {vertices,clips:(g.animations||[]).length,skins:(g.skins||[]).length,texturePixels};
}

// Same fixed integer arithmetic as the independent CORE evaluator. Training
// seeds are deliberately distinct from the CORE holdout. No camera data.
export function motorTrackingLoss(gain:number,seed:number){
  if(!Number.isInteger(gain)||gain<1||gain>20)throw Error('Invalid gain');let state=seed>>>0,total=0;
  for(let trial=0;trial<12;trial++){let estimate=0,target=0;for(let tick=0;tick<80;tick++){
    state=(Math.imul(1664525,state)+1013904223)>>>0;if(tick%10===0)target=state%161-80;
    const observed=target+(state>>>16)%41-20,delta=observed-estimate;estimate+=Math.floor(Math.abs(delta)*gain/20)*(delta>=0?1:-1);total+=(estimate-target)**2;
  }}return total;
}
export function trainMotorTracking(){let gain=1,best=Infinity;for(let g=1;g<=20;g++){const loss=[12,44,91].reduce((a,s)=>a+motorTrackingLoss(g,s),0);if(loss<best){best=loss;gain=g;}}return {summary:{game:'MOTOR TRACKING LAB',rounds:20,clears:0,best:Math.round(best),level:1},weights:{gain},consent:true as const};}

/** R32: presentation-only embodiment policy. No filesystem, network, or agent authority. */
export type StyleContext = 'work'|'social'|'rest'|'exploration';
export type TextileDesign = { id:string; context:StyleContext; rgb:[number,number,number]; accent:[number,number,number]; weave:number; contrast:number };
export type SelfInspection = { status:string; dimensions?:BodyDimensions; reportedHair?:string; reportedGarment?:string; body?:{vertices:number; joints:number; clips:string[]; morphs:string[]; height:number; parts:string[]}; image?:string; atlasUrl?:string; design?:string; reason?:string; learnedPreference?:number; candidates?:{id:string;score:number;visibleChange:number}[]; recipe?:TextileDesign };
export type AvatarAppearance = {hair?:string; skin?:string; figureWidth?:number; figureDepth?:number};
export type AvatarSelfStudio = { personal?:PersonalPresentation; onPersonalInspection?:(value:PersonalInspection)=>void; onPersonalActivity?:(status:PersonalObserved)=>void; onPersonalRoom?:(room:HomeRoom|null)=>void; appearance?:AvatarAppearance; enabled:boolean; context:StyleContext; request:number; preference:number; onInspection:(value:SelfInspection)=>void; motion?:string; motionRequest:number; gestureRequest?:number; onGestureComplete?:(request:number)=>void; wardrobeProfile?:WardrobeProfile; automaticProfile?:boolean; savedRecipe?:TextileDesign };
// Personal scene and garment preferences are deliberately bounded local presentation data.
export const PERSONAL_OUTFITS=['default','dress','business','beach','bikini','swimsuit','undergarments'] as const;
export const PERSONAL_SCENES=['portrait','home','office','beach','cinema','kitchen','bedroom','bathroom'] as const;
export type PersonalOutfit=typeof PERSONAL_OUTFITS[number];
export type PersonalScene=typeof PERSONAL_SCENES[number];
export const PERSONAL_ACTIVITIES=['idle','walk','sit','cook','read','work','watch','fridge','stove','nap','window','close_window','plants','eat','pasta','light_on','light_off','close_fridge','tv_off'] as const;
export type PersonalActivity=typeof PERSONAL_ACTIVITIES[number];
export type PersonalObserved='idle'|'walking'|'sitting'|'cooking'|'reading'|'working'|'watching'|'paused'|'refrigerator'|'checking_stove'|'resting'|'opening_window'|'arranging_plants'|'eating'|'gathering_ingredients'|'sleeping'|'closing_window'|'closing_refrigerator'|'adjusting_lighting';
// Authorized 20261229 wardrobe reference catalogue. IDs are stable; no arbitrary asset paths.
export const APPROVED_LOOKS = [
  {"id": "look-01", "label": "Purple off-shoulder gown", "category": "Evening", "cut": "gown", "primary": "#673b83", "secondary": "#8362aa", "pattern": "satin", "hem": 0.15, "flare": 0.13},
  {"id": "look-02", "label": "Black sequin mini dress", "category": "Evening", "cut": "dress", "primary": "#24212b", "secondary": "#68616e", "pattern": "sparkle", "hem": 0.77, "flare": 0.045},
  {"id": "look-03", "label": "Cyber cargo jumpsuit", "category": "Utility", "cut": "jumpsuit", "primary": "#202b3b", "secondary": "#32c7d6", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-05", "label": "Emerald evening gown", "category": "Evening", "cut": "gown", "primary": "#17604c", "secondary": "#2b9080", "pattern": "satin", "hem": 0.14, "flare": 0.12},
  {"id": "look-06", "label": "Western blouse and shorts", "category": "Casual", "cut": "shorts", "primary": "#eee8dc", "secondary": "#3b332e", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-08", "label": "Rose-gold pleated midi", "category": "Evening", "cut": "dress", "primary": "#a46d58", "secondary": "#e5b49b", "pattern": "pleat", "hem": 0.49, "flare": 0.13},
  {"id": "look-09", "label": "Red one-shoulder ruffle dress", "category": "Evening", "cut": "dress", "primary": "#a31f3c", "secondary": "#d7485b", "pattern": "pleat", "hem": 0.67, "flare": 0.11},
  {"id": "look-10", "label": "Teal jacket and black shorts", "category": "Casual", "cut": "shorts", "primary": "#398c8a", "secondary": "#242733", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-11", "label": "Coral romper", "category": "Casual", "cut": "shorts", "primary": "#d27767", "secondary": "#b6534e", "pattern": "plain", "hem": 0, "flare": 0},
  {"id": "look-12", "label": "Navy skirt suit", "category": "Work", "cut": "skirt", "primary": "#252f4d", "secondary": "#444d68", "pattern": "panel", "hem": 0.64, "flare": 0.04},
  {"id": "look-13", "label": "Ice-blue gown", "category": "Evening", "cut": "gown", "primary": "#a6c6db", "secondary": "#e0eef4", "pattern": "satin", "hem": 0.13, "flare": 0.16},
  {"id": "look-14", "label": "Teal medical scrubs", "category": "Work", "cut": "trousers", "primary": "#397e83", "secondary": "#296269", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-15", "label": "Cobalt draped gown", "category": "Evening", "cut": "gown", "primary": "#244b9c", "secondary": "#607cce", "pattern": "satin", "hem": 0.13, "flare": 0.11},
  {"id": "look-16", "label": "Khaki field uniform", "category": "Utility", "cut": "trousers", "primary": "#a08d66", "secondary": "#716448", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-17", "label": "Royal-blue strapless gown", "category": "Evening", "cut": "gown", "primary": "#2449ae", "secondary": "#476bdf", "pattern": "satin", "hem": 0.14, "flare": 0.17},
  {"id": "look-18", "label": "White blouse and brown shorts", "category": "Casual", "cut": "shorts", "primary": "#f0e7d7", "secondary": "#8d6847", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-19", "label": "Ivory trouser suit", "category": "Work", "cut": "trousers", "primary": "#e4dacb", "secondary": "#b9aa95", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-20", "label": "Black and burgundy mini", "category": "Evening", "cut": "dress", "primary": "#24212b", "secondary": "#74283f", "pattern": "plain", "hem": 0.75, "flare": 0.045},
  {"id": "look-21", "label": "Striped tee and denim shorts", "category": "Casual", "cut": "shorts", "primary": "#e2e6e5", "secondary": "#5076a3", "pattern": "stripe", "hem": 0, "flare": 0},
  {"id": "look-22", "label": "Striped tee and wide-leg trousers", "category": "Casual", "cut": "trousers", "primary": "#ece3d4", "secondary": "#293a51", "pattern": "stripe", "hem": 0, "flare": 0},
  {"id": "look-23", "label": "Burgundy vest suit", "category": "Work", "cut": "trousers", "primary": "#75364b", "secondary": "#3f2536", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-24", "label": "Turquoise floral short set", "category": "Casual", "cut": "shorts", "primary": "#2d8e91", "secondary": "#e0b2a0", "pattern": "floral", "hem": 0, "flare": 0},
  {"id": "look-25", "label": "Navy flowing gown", "category": "Evening", "cut": "gown", "primary": "#253b68", "secondary": "#536b9d", "pattern": "satin", "hem": 0.16, "flare": 0.16},
  {"id": "look-26", "label": "Blue draped gown", "category": "Evening", "cut": "gown", "primary": "#4775a9", "secondary": "#8aaed1", "pattern": "pleat", "hem": 0.15, "flare": 0.13},
  {"id": "look-27", "label": "Olive cardigan and tan trousers", "category": "Casual", "cut": "trousers", "primary": "#72795a", "secondary": "#ab976e", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-28", "label": "Lavender hoodie and joggers", "category": "Rest", "cut": "trousers", "primary": "#a193c2", "secondary": "#393944", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-29", "label": "Coral tee and denim shorts", "category": "Casual", "cut": "shorts", "primary": "#d27669", "secondary": "#5684aa", "pattern": "plain", "hem": 0, "flare": 0},
  {"id": "look-30", "label": "White floral sundress", "category": "Casual", "cut": "dress", "primary": "#edddd2", "secondary": "#ce8292", "pattern": "floral", "hem": 0.62, "flare": 0.14},
  {"id": "look-31", "label": "Champagne blouse and floral midi", "category": "Work", "cut": "skirt", "primary": "#d6c4aa", "secondary": "#344b6d", "pattern": "floral", "hem": 0.43, "flare": 0.13},
  {"id": "look-32", "label": "White lab coat", "category": "Work", "cut": "coat", "primary": "#e9e8e2", "secondary": "#668198", "pattern": "panel", "hem": 0.56, "flare": 0.07},
  {"id": "look-33", "label": "Ivory top and sage pleated mini", "category": "Casual", "cut": "skirt", "primary": "#efdfca", "secondary": "#829b79", "pattern": "pleat", "hem": 0.76, "flare": 0.12},
  {"id": "look-34", "label": "Rose blouse and floral shorts", "category": "Casual", "cut": "shorts", "primary": "#c48494", "secondary": "#754b78", "pattern": "floral", "hem": 0, "flare": 0},
  {"id": "look-35", "label": "Blue lace maxi", "category": "Evening", "cut": "gown", "primary": "#486d9f", "secondary": "#83a0c7", "pattern": "floral", "hem": 0.15, "flare": 0.14},
  {"id": "look-36", "label": "Ivory blouse and teal pleated midi", "category": "Work", "cut": "skirt", "primary": "#e4dcd0", "secondary": "#397c80", "pattern": "pleat", "hem": 0.45, "flare": 0.13},
  {"id": "look-37", "label": "Charcoal trouser suit", "category": "Work", "cut": "trousers", "primary": "#3b3c42", "secondary": "#777781", "pattern": "panel", "hem": 0, "flare": 0},
  {"id": "look-38", "label": "Coral off-shoulder mini dress", "category": "Evening", "cut": "dress", "primary": "#cd796f", "secondary": "#e9a69c", "pattern": "plain", "hem": 0.76, "flare": 0.085},
  {"id": "look-39", "label": "White tee and blue jeans", "category": "Casual", "cut": "trousers", "primary": "#e8e6e0", "secondary": "#486891", "pattern": "plain", "hem": 0, "flare": 0},
  {"id": "look-40", "label": "Cream satin blouse and black skirt", "category": "Work", "cut": "skirt", "primary": "#e8d5b6", "secondary": "#282830", "pattern": "satin", "hem": 0.64, "flare": 0.065},
] as const;
export type LookId=typeof APPROVED_LOOKS[number]['id'];
export type CatalogueLook=typeof APPROVED_LOOKS[number];
export const APPROVED_HAIR = [
  {"id": "hair-01", "label": "Sleek high ponytail"},
  {"id": "hair-02", "label": "Twin space buns"},
  {"id": "hair-03", "label": "Braided crown / low bun"},
  {"id": "hair-04", "label": "Polished low chignon"},
  {"id": "hair-05", "label": "Loose side braid"},
  {"id": "hair-06", "label": "Elegant French twist"},
  {"id": "hair-07", "label": "Shoulder-length waves"},
  {"id": "hair-08", "label": "Twin long braids"},
  {"id": "hair-09", "label": "Chin-length bob"},
  {"id": "hair-10", "label": "Soft shoulder-length curls"},
  {"id": "hair-11", "label": "Tousled layered pixie"},
  {"id": "hair-12", "label": "Long half-up waves"},
] as const;
export type HairId=typeof APPROVED_HAIR[number]['id'];
export const APPROVED_ACCESSORIES = [
  {"id": "accessory-01", "label": "Silver hoop earrings", "slot": "earrings"},
  {"id": "accessory-02", "label": "Crystal drop earrings", "slot": "earrings"},
  {"id": "accessory-03", "label": "Turquoise drop earrings", "slot": "earrings"},
  {"id": "accessory-04", "label": "Pearl necklace", "slot": "necklace"},
  {"id": "accessory-05", "label": "Silver cuff bracelet", "slot": "wrist"},
  {"id": "accessory-06", "label": "Cyan and magenta bracelets", "slot": "wrist"},
  {"id": "accessory-07", "label": "Festival bead bracelets", "slot": "wrist"},
  {"id": "accessory-08", "label": "Gold leaf hair comb", "slot": "hair"},
  {"id": "accessory-09", "label": "Silver crystal hairpins", "slot": "hair"},
  {"id": "accessory-10", "label": "Black chain shoulder bag", "slot": "bag"},
  {"id": "accessory-11", "label": "Silver evening clutch", "slot": "bag"},
  {"id": "accessory-12", "label": "Teal crossbody bag", "slot": "bag"},
  {"id": "accessory-13", "label": "Round black sunglasses", "slot": "eyewear"},
  {"id": "accessory-14", "label": "Tan western hat", "slot": "hat"},
  {"id": "accessory-15", "label": "Brown leather belt", "slot": "belt"},
  {"id": "accessory-16", "label": "Black fingerless gloves", "slot": "gloves"},
] as const;
export type AccessoryId=typeof APPROVED_ACCESSORIES[number]['id'];
export const getLook=(id:unknown)=>APPROVED_LOOKS.find(x=>x.id===id);
export const getHair=(id:unknown)=>APPROVED_HAIR.find(x=>x.id===id);
export const getAccessory=(id:unknown)=>APPROVED_ACCESSORIES.find(x=>x.id===id);
export function normalizeAccessories(v:unknown):AccessoryId[]{
 if(!Array.isArray(v))return [];const slots=new Set<string>(),out:AccessoryId[]=[];
 for(const id of v.slice(0,16)){const a=getAccessory(id);if(a&&!slots.has(a.slot)){slots.add(a.slot);out.push(a.id);}}
 return out;
}
export function chooseCatalogueLook(current:PersonalPreferences):LookId|undefined{
 const available=APPROVED_LOOKS.filter(x=>current.approvedLooks.includes(x.id));
 const category=current.scene==='office'?'Work':current.scene==='bedroom'?'Rest':current.scene==='cinema'?'Evening':current.scene==='kitchen'?'Casual':current.scene==='beach'?'Utility':'Casual';
 const local=available.filter(x=>x.category===category),pool=local.length>1?local:available;
 const index=pool.findIndex(x=>x.id===current.catalogue);return pool[(index+1)%pool.length]?.id;
}
export function catalogueProfile(q:string):LookId|HairId|AccessoryId|'hair_default'|'accessories_clear'|undefined{
 const command=q.replace(/^(?:(?:can you|could you|would you|please) )?/,'');
 if(command==='restore original hair')return 'hair_default';
 if(command==='remove all accessories')return 'accessories_clear';
 const name=command.replace(/^(?:wear|use) (?:the )?/,'');
 if(name===command)return undefined;
 const normalized=name.replace(/^outfit /,'look ').replace(/^hairstyle[- ]/,'hair ').replace(/^(look|hair|accessory) (\d{1,2})$/,(_,kind,n)=>kind+'-'+n.padStart(2,'0'));
 return [...APPROVED_LOOKS,...APPROVED_HAIR,...APPROVED_ACCESSORIES].find(x=>x.id===normalized||x.label.toLowerCase()===normalized)?.id;
}

export type PersonalPresentation={outfit:PersonalOutfit;scene:PersonalScene;glasses:boolean;shoes?:'default'|'contrast';activity?:PersonalActivity;ambient?:boolean;motionRequest?:number;catalogue?:LookId;hairstyle?:HairId;accessories?:AccessoryId[]};

export type PersonalPreferences=PersonalPresentation&{auto:boolean;wardrobeAuto?:boolean;allowed:PersonalOutfit[];approvedLooks:LookId[];wakeHour?:number};
export type BodyDimensions={height:number;width:number;depth:number;vertices:number};
export type PersonalInspection={outfit:PersonalOutfit;glasses:boolean;shoes?:"default"|"contrast";status:string;dimensions?:BodyDimensions;ready:boolean;catalogue?:LookId;hairstyle?:HairId;accessories?:AccessoryId[]};
export const PERSONAL_KEY='sarah.avatar.personal.v1';
export const DEFAULT_PERSONAL:PersonalPreferences={outfit:'default',scene:'home',glasses:false,auto:false,shoes:"default",activity:"idle",ambient:true,allowed:[...PERSONAL_OUTFITS],approvedLooks:APPROVED_LOOKS.map(x=>x.id)};
export function restorePersonal(raw:string|null):PersonalPreferences {
 try{if(!raw||raw.length>4096)return {...DEFAULT_PERSONAL,allowed:[...PERSONAL_OUTFITS]};const v=JSON.parse(raw);
  if(!v||typeof v!=='object')throw Error('invalid');
  const approvedLooks=Array.isArray(v.approvedLooks)?APPROVED_LOOKS.filter(x=>v.approvedLooks.includes(x.id)).map(x=>x.id):APPROVED_LOOKS.map(x=>x.id);
  const allowed=Array.isArray(v.allowed)?PERSONAL_OUTFITS.filter(o=>o==='default'||v.allowed.includes(o)):[...PERSONAL_OUTFITS];
  return {approvedLooks,catalogue:approvedLooks.includes(v.catalogue)?v.catalogue:undefined,hairstyle:getHair(v.hairstyle)?.id,accessories:normalizeAccessories(v.accessories),outfit:allowed.includes(v.outfit)?v.outfit:'default',scene:PERSONAL_SCENES.includes(v.scene)?v.scene:'portrait',glasses:v.glasses===true,auto:v.auto===true,wardrobeAuto:v.wardrobeAuto===true,shoes:v.shoes==="contrast"?"contrast":"default",activity:PERSONAL_ACTIVITIES.includes(v.activity)?v.activity:"idle",ambient:v.ambient!==false,wakeHour:Number.isInteger(v.wakeHour)&&v.wakeHour>=5&&v.wakeHour<=9?v.wakeHour:6,motionRequest:Number.isSafeInteger(v.motionRequest)?v.motionRequest:0,allowed};
 }catch{return {...DEFAULT_PERSONAL,allowed:[...PERSONAL_OUTFITS]};}
}
export function choosePersonalPresentation(profile:string,current:PersonalPreferences):PersonalPreferences|null{
 if(profile==='hair_default')return {...current,hairstyle:undefined};
 if(profile==='accessories_clear')return {...current,accessories:[]};
 const hair=getHair(profile);if(hair)return {...current,hairstyle:hair.id};
 const accessory=getAccessory(profile);if(accessory)return {...current,accessories:[...(current.accessories??[]).filter(x=>getAccessory(x)?.slot!==accessory.slot),accessory.id]};
 const selected=getLook(profile);if(selected)return current.approvedLooks.includes(selected.id)?{...current,catalogue:selected.id,outfit:'default'}:null;
 if(profile==='auto_outfit'){const catalogue=chooseCatalogueLook(current);if(catalogue){const category=getLook(catalogue)?.category;
   const hairstyle:HairId=category==='Evening'?'hair-06':category==='Work'?'hair-04':category==='Utility'?'hair-01':category==='Rest'?'hair-12':'hair-07';
   const accessories:AccessoryId[]=category==='Evening'?['accessory-02','accessory-04','accessory-11']:category==='Work'?['accessory-01','accessory-05']:category==='Utility'?['accessory-15','accessory-16']:category==='Rest'?[]:['accessory-03','accessory-12'];
   return {...current,catalogue,outfit:'default',hairstyle,accessories};}}
 const plans:Record<string,Partial<PersonalPresentation>>={
   dress:{outfit:'dress',glasses:false},business:{outfit:'business',scene:'office',glasses:false},jacket:{outfit:'business'},bikini:{outfit:'bikini'},swimsuit:{outfit:'swimsuit'},undergarments:{outfit:'undergarments'},bedroom:{scene:'bedroom'},bathroom:{scene:'bathroom'},
   beach:{outfit:'beach',scene:'home',glasses:false},default:{outfit:'default',glasses:false},
   home:{scene:'home',activity:'idle'},reading:{glasses:true},office:{scene:'office',activity:'idle'},cinema:{scene:'cinema',activity:'watch'},kitchen:{scene:'kitchen',activity:'idle'},
   shoes:{shoes:current.shoes==='contrast'?'default':'contrast'},shoes_default:{shoes:'default'},glasses_off:{glasses:false},
   walk:{scene:current.scene==='portrait'?'home':current.scene,activity:'walk'},sit:{scene:current.scene==='cinema'?'cinema':'home',activity:'sit'},
   stand:{activity:'idle',ambient:false},stir:{scene:'kitchen',activity:'cook'},read:{scene:'home',activity:'read',glasses:true},desk:{scene:'office',activity:'work'},fridge:{scene:'kitchen',activity:'fridge'},stove:{scene:'kitchen',activity:'stove'},nap:{scene:'bedroom',activity:'nap'},tv:{scene:'cinema',activity:'watch'},window:{scene:'home',activity:'window'},close_window:{scene:'home',activity:'close_window'},close_fridge:{scene:'kitchen',activity:'close_fridge'},pasta:{scene:'kitchen',activity:'pasta'},light_on:{scene:current.scene==='portrait'?'home':current.scene,activity:'light_on'},light_off:{scene:current.scene==='portrait'?'home':current.scene,activity:'light_off'},tv_off:{scene:'cinema',activity:'tv_off'},auto_outfit:{outfit:current.allowed.find(o=>o!=='default'&&o!==current.outfit&&['dress','business','beach'].includes(o))??'default'},plants:{scene:'home',activity:'plants'},eat:{scene:'home',activity:'eat'}
 };
 if(!Object.prototype.hasOwnProperty.call(plans,profile))return null;
 const plan=plans[profile];if(plan.outfit&&!current.allowed.includes(plan.outfit))return null;
 return {...current,...(plan.scene&&plan.scene!==current.scene?{activity:"idle" as const}:{}),...plan,...(plan.outfit?{catalogue:undefined}:{}),...(profile==='default'?{hairstyle:undefined,accessories:[],shoes:'default' as const}:{}),motionRequest:plan.scene!==undefined||plan.activity!==undefined?(current.motionRequest??0)+1:current.motionRequest};
}
// Stable home graph. A hall connects actual door apertures. Interior navigation is bounded;
// the regional simulation remains the only exterior population/economy owner.
export type HomeRoom='home'|'kitchen'|'office'|'bedroom'|'bathroom'|'cinema';
export const HOME_ROOMS:readonly HomeRoom[]=['home','kitchen','office','bedroom','bathroom','cinema'];
export const HOME_CENTERS:Record<HomeRoom,readonly [number,number]>={home:[-12,-5],kitchen:[0,-5],office:[12,-5],bedroom:[-12,5],bathroom:[0,5],cinema:[12,5]};
export const HOME_FRONT:readonly [number,number]=[18.5,0];
export const HOME_WORLD_CELL={x:6,z:10}; // pre-existing Central regional site, not a new plot or economy entity
export const COAST_PORTAL_CELL={x:6,z:114}; // dry road immediately north of mapped ocean
export function homeRoom(scene:PersonalScene):HomeRoom{return HOME_ROOMS.includes(scene as HomeRoom)?scene as HomeRoom:'home';}
export function homeDoor(room:HomeRoom):[number,number]{const [x,z]=HOME_CENTERS[room];return [x,z+(z<0?3.35:-3.35)];}
export function homeRoomAt(x:number,z:number):HomeRoom|null{
 return HOME_ROOMS.find(r=>{const [rx,rz]=HOME_CENTERS[r];return Math.abs(x-rx)<5.9&&Math.abs(z-rz)<3.35;})??null;
}
export function homeRoute(from:readonly [number,number],to:HomeRoom|'outside',final?:readonly [number,number]):[number,number][]{
 const src=homeRoomAt(...from),result:[number,number][]=[];
 if(src&&src!==to){const [x,z]=homeDoor(src);result.push([x,z],[x,0]);}else if(!src&&Math.abs(from[1])>.04)result.push([from[0],0]);
 if(to==='outside'){result.push([HOME_FRONT[0],0]);return result;}
 const center=HOME_CENTERS[to],door=homeDoor(to);
 if(src!==to)result.push([center[0],0],door,[center[0],center[1]]);
 result.push(final?[...final]:[...center]);return result;
}
// Single destination, not circular patrol. Idle activities only change with
// consent and a meaningful, infrequent time-of-day goal.
export const HOME_RECIPE="vegetable soup";
export type HomeWitness={capturedAtMs:number;room:HomeRoom|null;window:boolean;fridge:boolean;heat:boolean;meal:boolean;recipe:"vegetable soup"|"pasta";lights:boolean;tv:boolean;objects:string[];media?:{capturedAtMs:number;title:string;status:"playing"|"paused"|"ended";position:number|null}};
export const HOME_FIXTURE_LABELS:Record<HomeRoom,readonly string[]>={home:["sofa","dining table","window","cup","plant"],kitchen:["refrigerator","cooktop","sink","cabinet"],office:["desk","desk chair","keyboard","monitor"],bedroom:["bed","wardrobe"],bathroom:["sink","shower","mirror"],cinema:["sofa","television frame","window"]};

export function homeRoutine(hour:number,wakeHour=6):{room:HomeRoom;activity:PersonalActivity}{
 if(hour>=wakeHour&&hour<9||hour>=12&&hour<13||hour>=18&&hour<19)return {room:'kitchen',activity:'cook'};
 if(hour>=9&&hour<17)return {room:'office',activity:'work'};
 if(hour>=21||hour<wakeHour)return {room:'bedroom',activity:'nap'};
 if(hour>=19&&hour<21)return {room:'cinema',activity:'watch'};
 return {room:'home',activity:'read'};
}
// Study only metadata already explicitly loaded through the audited Media Player.
type MediaStudyEntry={name:string;group:string;kind:"audio"|"video"|"hls"};
let homeMediaCatalog:MediaStudyEntry[]=[],mediaCursor=0,lastMediaStudy=0,latestMediaStudy:MediaStudyEntry|null=null;
export function publishHomeMediaCatalog(rows:readonly MediaStudyEntry[]){
 // Store metadata only, never stream URLs, frames, credentials or a network task.
 homeMediaCatalog=[];mediaCursor=0;lastMediaStudy=0;latestMediaStudy=null;
 const stride=Math.max(1,Math.ceil(rows.length/256)),seen=new Set<string>();
 for(let i=0;i<rows.length&&homeMediaCatalog.length<256;i+=stride){
  const row=rows[i],name=row.name.replace(/[\x00-\x1f\x7f]/g," ").trim().slice(0,100),group=row.group.replace(/[\x00-\x1f\x7f]/g," ").trim().slice(0,60);
  const key=name.toLowerCase()+"|"+group.toLowerCase();
  if(name&&group&&!seen.has(key)&&["audio","video","hls"].includes(row.kind)){seen.add(key);homeMediaCatalog.push({name,group,kind:row.kind});}
 }
}
export function readHomeMediaStudy(){return latestMediaStudy?{...latestMediaStudy,reviewed:mediaCursor,total:homeMediaCatalog.length}:null;}
// One bounded in-memory plan, not a claim that a nonexistent renderer moved.
type RoutineWitness={capturedAtMs:number;room:HomeRoom;activity:PersonalActivity};
let routineWitness:RoutineWitness|null=null;
export function updateHomeRoutineWitness(permitted:boolean,now=Date.now()){
 if(!permitted){routineWitness=null;return;}
 try{
  const prefs=restorePersonal(localStorage.getItem(PERSONAL_KEY));
  if(!prefs.ambient||prefs.scene==="beach"){routineWitness=null;return;}
  const goal=homeRoutine(new Date(now).getHours(),prefs.wakeHour??6);
  if(["read","watch","work"].includes(goal.activity)&&mediaCursor<homeMediaCatalog.length&&now-lastMediaStudy>=900000){latestMediaStudy=homeMediaCatalog[mediaCursor++];lastMediaStudy=now;}
  routineWitness={capturedAtMs:now,...goal};
 }catch{routineWitness=null;}
}
export function readHomeRoutineWitness(now=Date.now()):RoutineWitness|null{
 return routineWitness&&now-routineWitness.capturedAtMs>=0&&now-routineWitness.capturedAtMs<=15000?{...routineWitness}:null;
}
export function homeWalkable(x:number,z:number,from:readonly [number,number]):boolean{
 if(!Number.isFinite(x)||!Number.isFinite(z)||Math.abs(x)>18.50||Math.abs(z)>8.12)return false;
 const before=homeRoomAt(...from),after=homeRoomAt(x,z);
 if(before!==after){const r=before??after;if(r&&Math.abs(x-HOME_CENTERS[r][0])>1.02)return false;}
 if(before&&after&&before!==after)return false;
 if(after){const [cx,cz]=HOME_CENTERS[after],sign=cz<0?1:-1,lx=(x-cx)*sign,lz=(z-cz)*sign;
  if(Math.abs(lx)>5.58||lz< -2.95)return false;
  const inside=(a:number,b:number,w:number,d:number)=>{
   if(Math.abs(lx-a)>=w/2+.16||Math.abs(lz-b)>=d/2+.16)return false;
   const fx=(from[0]-cx)*sign,fz=(from[1]-cz)*sign;
   const wasInside=Math.abs(fx-a)<w/2+.16&&Math.abs(fz-b)<d/2+.16;
   // Permit a seated/docked actor to leave furniture; never enter it manually.
   return !(wasInside&&Math.hypot(lx-a,lz-b)>Math.hypot(fx-a,fz-b)+1e-6);
  };
  if(after==='home'||after==='cinema')return !inside(-1.78,-1.61,3.1,1.03)&&!inside(-3.45,.36,1.34,.76)&&!(after==='home'&&(inside(2.75,.22,2.12,1.24)||inside(2.75,1.53,.83,.82)));
  if(after==='kitchen'||after==='office')return !inside(1.55,-2.15,4.53,1.43)&&!(after==='kitchen'&&inside(-3.86,-2.53,1.21,1.10))&&!(after==='office'&&inside(1.55,-.55,.88,.87));
  if(after==='bedroom')return !inside(-1.885,-1.45,2.68,3.19)&&!inside(2.61,-2.32,1.71,.96);
  if(after==='bathroom')return !inside(-2.25,-2.32,2,.99)&&!inside(2.39,-2.03,1.91,1.89)&&!inside(1.60,1.04,.95,1.09);
 }
 return true;
}
/** Bounded local floor-plan routing. The final short docking step is reserved
 * for seated/bed poses; the transit path avoids furniture and wall apertures. */
export function homeNavigationRoute(from:readonly [number,number],to:HomeRoom|'outside',final?:readonly [number,number]):[number,number][]|null{
 const base=homeRoute(from,to,final),out:[number,number][]=[];let start:[number,number]=[...from];
 const clear=(a:readonly [number,number],b:readonly [number,number])=>{
  const d=Math.hypot(b[0]-a[0],b[1]-a[1]);let prev=a;
  for(let i=1;i<=Math.max(1,Math.ceil(d/.15));i++){const t=i/Math.max(1,Math.ceil(d/.15)),p:[number,number]=[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t];if(!homeWalkable(...p,prev))return false;prev=p;}return true;
 };
 const valid=(p:readonly [number,number])=>homeWalkable(p[0],p[1],p);
 // Pick a clear stand point by a bounded search around a furniture contact.
 const approach=(p:readonly [number,number],other:readonly [number,number]):[number,number]|null=>{
  if(valid(p))return [...p];const choices:[number,number][]=[];
  for(const d of [.3,.45,.6,.75,1,1.3])for(let i=0;i<16;i++){const a=i*Math.PI/8,q:[number,number]=[p[0]+Math.sin(a)*d,p[1]+Math.cos(a)*d];if(valid(q)&&homeRoomAt(...p)===homeRoomAt(...q))choices.push(q);}
  return choices.sort((a,b)=>Math.hypot(a[0]-p[0],a[1]-p[1])+.12*Math.hypot(a[0]-other[0],a[1]-other[1])-Math.hypot(b[0]-p[0],b[1]-p[1])-.12*Math.hypot(b[0]-other[0],b[1]-other[1]))[0]??null;
 };
 for(let j=0;j<base.length;j++){
  const goal=base[j],a=approach(start,goal),b=approach(goal,start);if(!a||!b)return null;
  if(Math.hypot(a[0]-start[0],a[1]-start[1])>.01)out.push(a);
  if(clear(a,b))out.push(b);
  else{
   const q:[number,number][]=[a],parents:number[]=[-1],seen=new Set<string>(),key=(p:readonly [number,number])=>Math.round(p[0]*2)+":"+Math.round(p[1]*2);seen.add(key(a));let found=-1;
   for(let i=0;i<q.length&&q.length<3000;i++){const p=q[i];if(Math.hypot(p[0]-b[0],p[1]-b[1])<1.1&&clear(p,b)){found=i;break;}
    for(const [x,z] of [[.5,0],[-.5,0],[0,.5],[0,-.5]]){const n:[number,number]=[p[0]+x,p[1]+z],k=key(n);if(seen.has(k)||!clear(p,n))continue;seen.add(k);parents.push(i);q.push(n);}
   }
   if(found<0)return null;const path:[number,number][]=[];for(let i=found;i>0;i=parents[i])path.push(q[i]);out.push(...path.reverse(),b);
  }
  if(Math.hypot(b[0]-goal[0],b[1]-goal[1])>.01){if(j!==base.length-1)return null;out.push(goal);}start=goal;
 }
 return out.filter((p,i)=>!i||Math.hypot(p[0]-out[i-1][0],p[1]-out[i-1][1])>.025);
}
// Mask channels are the existing R32 authored garment coverage, normalized Y and anatomical X.
// Opaque coverage is intentionally conservative (full torso bands and shorts); no mesh removal.
export type NanoStyle='bikini'|'swimsuit'|'undergarments';
export function isNanoStyle(o:PersonalOutfit):o is NanoStyle{return o==='bikini'||o==='swimsuit'||o==='undergarments';}
export function nanoSuitPixels(base:Uint8ClampedArray,mask:Uint8ClampedArray,style:NanoStyle,appearance:AvatarAppearance,color=style==='undergarments'?'#51405e':style==='bikini'?'#276d75':'#28566b'){
 if(base.length!==2048*2048*4||mask.length!==base.length||!isNanoStyle(style))throw Error('Incompatible nano-suit atlas');
 const hex=(s:string)=>/^#[0-9a-f]{6}$/i.test(s)?[1,3,5].map(i=>parseInt(s.slice(i,i+2),16)):[217,170,144];
 const skin=hex(appearance.skin??'#d9aa96'),cloth=hex(color),result=new Uint8ClampedArray(base);let changed=0,covered=0;
 for(let i=0;i<base.length;i+=4){
  const r=base[i],g=base[i+1],b=base[i+2],m=mask[i]/255,y=mask[i+1]/255,x=mask[i+2]/255;
  if(m===0||g<r-6||b<r-6||g+b<r*2-5||base[i+3]<250)continue;
  // Coverage includes full chest/back and upper thighs, independent of pose. Preserve skin/hair from original atlas.
  const tank=y>=(style==='undergarments'?.66:.65)&&y<=.87&&x<.53,shorts=y>=.41&&y<=(style==='undergarments'?.625:.64)&&x<.53;
  const opaque=style==='swimsuit'?y>=.41&&y<=.87&&x<.53:tank||shorts;
  const target=opaque?cloth:skin,shade=.86+.25*((r+g+b)/765);
  for(let k=0;k<3;k++)result[i+k]=Math.round(base[i+k]*(1-m)+target[k]*shade*m);
  changed++;if(opaque)covered++;
 }
 if(changed<1000||covered<1000)throw Error('Nano-material coverage not established');return result;
}
// Fit cross-sections to the actual authored mesh in bind coordinates.
// Width includes arms; values are not anthropometric tailoring measurements.
export function measurePersonalBody(p:{count:number;getX:(i:number)=>number;getY:(i:number)=>number;getZ:(i:number)=>number}):BodyDimensions{
 if(p.count!==148419)throw Error('Incompatible body vertex count');
 const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(let i=0;i<p.count;i++){const v=[p.getX(i),p.getY(i),p.getZ(i)];for(let k=0;k<3;k++){if(!Number.isFinite(v[k]))throw Error('Invalid body vertex');lo[k]=Math.min(lo[k],v[k]);hi[k]=Math.max(hi[k],v[k]);}}
 const [width,height,depth]=hi.map((v,i)=>v-lo[i]);
 if(height<1.69||height>1.71||width<1.3||width>1.5||depth<.3||depth>.45)throw Error('Incompatible authored bounds');
 return {height,width,depth,vertices:p.count};
}
export function personalSkirtRings(p:{count:number;getX:(i:number)=>number;getY:(i:number)=>number;getZ:(i:number)=>number},outfit:PersonalOutfit,look?:CatalogueLook){
 if(!look&&outfit!=='dress'&&outfit!=='beach')return [];
 const top=1.12,end=look?.hem??(outfit==='dress'?.57:.76),n=12,rings=[];
 for(let j=0;j<=n;j++){const t=j/n,y=top+(end-top)*t;let rx=0,zlo=Infinity,zhi=-Infinity;
  for(let i=0;i<p.count;i++)if(Math.abs(p.getY(i)-y)<.026&&Math.abs(p.getX(i))<.25){rx=Math.max(rx,Math.abs(p.getX(i)));zlo=Math.min(zlo,p.getZ(i));zhi=Math.max(zhi,p.getZ(i));}
  if(!rx||!Number.isFinite(zlo)||!Number.isFinite(zhi))throw Error('Body cross-section unavailable');
  const flare=(look?.flare??(outfit==='dress'?.17:.105))*t;
  rings.push({y,rx:rx*1.16+.018+flare,rz:(zhi-zlo)*.68+.018+flare*.78,zc:(zhi+zlo)/2});
 }
 return rings;
}
export function inferStyleContext(action:string, background:string):StyleContext {
  const a=action.toLowerCase().replace(/[_-]+/g," ");
  if(/\b(rest|resting|sleep|sleeping|relax|relaxing|idle)\b/.test(a))return 'rest';
  if(/\b(research|researching|study|studying|work|working|build|building|code|coding|repair|repairing|train|training|focus|focused|practice|practicing)\b/.test(a))return 'work';
  if(/\b(walk|walking|run|running|explore|exploring|navigate|navigating|travel|traveling)\b/.test(a))return 'exploration';
  if(/\b(talk|talking|speak|speaking|greet|greeting|listen|listening|conversation|wave|waving)\b/.test(a))return 'social';
  return /tron|wargames|hacktheplanet|matrix|skynet/.test(background)?'exploration':'social';
}
const palettes:Record<StyleContext,{rgb:[number,number,number];accent:[number,number,number];weave:number}>={
  work:{rgb:[36,57,80],accent:[115,203,227],weave:.035},
  social:{rgb:[85,42,75],accent:[226,179,214],weave:.022},
  rest:{rgb:[66,83,82],accent:[167,194,181],weave:.055},
  exploration:{rgb:[32,66,55],accent:[183,220,150],weave:.045}
};
/** R34: named wardrobe recipes; no new authority or source asset writes. */
export const WARDROBE_PROFILES = {
  professional:{label:'Professional / teacher',context:'work',rgb:[35,39,53],accent:[213,221,229],weave:.025},
  scientist:{label:'Scientist / laboratory',context:'work',rgb:[169,182,193],accent:[47,118,180],weave:.025},
  engineer:{label:'Construction engineer',context:'work',rgb:[46,62,79],accent:[220,188,55],weave:.045},
  household:{label:'Household / cooking',context:'rest',rgb:[125,92,101],accent:[232,212,188],weave:.065},
  casual:{label:'Casual / relaxation',context:'rest',rgb:[124,111,132],accent:[213,196,213],weave:.07},
  evening:{label:'Evening / social',context:'social',rgb:[57,35,66],accent:[196,153,221],weave:.022},
  frontier:{label:'Frontier / dragon rider',context:'exploration',rgb:[65,65,47],accent:[190,156,96],weave:.05},
  spacesuit:{label:'Space exploration',context:'exploration',rgb:[158,170,184],accent:[54,128,203],weave:.035},
  cyber:{label:'Cybernetic / TRON',context:'exploration',rgb:[19,34,48],accent:[25,185,245],weave:.018},
  pearl:{label:'Pearl synthetic',context:'social',rgb:[177,184,192],accent:[50,165,238],weave:.018},
} as const;
export type WardrobeProfile=keyof typeof WARDROBE_PROFILES;
export function contextualWardrobe(action:string,context:StyleContext):WardrobeProfile{
 const a=action.toLowerCase();
 if(/lab|research|scientist|study/.test(a))return 'scientist';
 if(/build|construct|repair|engineer/.test(a))return 'engineer';
 if(/cook|clean|household/.test(a))return 'household';
 if(/space|astronaut/.test(a))return 'spacesuit';
 if(/dragon|frontier|forest/.test(a))return 'frontier';
 return {work:'professional',rest:'casual',social:'evening',exploration:'cyber'}[context] as WardrobeProfile;
}
export function validWardrobeRecipe(v:unknown):v is TextileDesign {
 if(!v||typeof v!=='object')return false;const r=v as TextileDesign;
 return typeof r.id==='string'&&/^[a-z]+-[1-3]$/.test(r.id)&&r.id.length<32&&typeof r.context==='string'&&Object.prototype.hasOwnProperty.call(palettes,r.context)&&[r.rgb,r.accent].every(a=>Array.isArray(a)&&a.length===3&&a.every(n=>Number.isInteger(n)&&n>=0&&n<=255))&&Number.isFinite(r.weave)&&r.weave>=0&&r.weave<=.1&&Number.isFinite(r.contrast)&&r.contrast>=.75&&r.contrast<=1.25;
}
export function customWardrobeColor(hex:string,accentHex:string,context:StyleContext):TextileDesign {
 const rgb=(v:string):[number,number,number]=>{if(!/^#[0-9a-f]{6}$/i.test(v))throw Error('Invalid garment color');return [1,3,5].map(i=>parseInt(v.slice(i,i+2),16)) as [number,number,number];};
 const recipe:TextileDesign={id:'custom-2',context,rgb:rgb(hex),accent:rgb(accentHex),weave:.02,contrast:1};if(!validWardrobeRecipe(recipe))throw Error('Invalid garment recipe');return recipe;
}
export function restoreCloset(raw:string|null):TextileDesign[]{try{if(!raw||raw.length>24000)return [];const value=JSON.parse(raw);if(value?.version!==1||!Array.isArray(value.recipes))return [];const seen=new Set<string>();return value.recipes.filter((r:unknown):r is TextileDesign=>validWardrobeRecipe(r)&&!seen.has(r.id)&&!!seen.add(r.id)).slice(0,30);}catch{return [];}}
export function retainCloset(closet:TextileDesign[],recipe:TextileDesign):TextileDesign[]{if(!validWardrobeRecipe(recipe))return closet;return [JSON.parse(JSON.stringify(recipe)) as TextileDesign,...closet.filter(r=>r.id!==recipe.id)].slice(0,30);}
export function designTextiles(context:StyleContext,preference:number,profile?:WardrobeProfile):TextileDesign[]{
  const p=profile&&WARDROBE_PROFILES[profile]?WARDROBE_PROFILES[profile]:palettes[context]||palettes.social;
  const bias=Number.isFinite(preference)?Math.max(-1,Math.min(1,preference)):0;
  const clamp=(v:number)=>Math.max(0,Math.min(255,Math.round(v)));
  return [-1,0,1].map((variant,i)=>({id:`${profile||context}-${i+1}`,context:profile&&WARDROBE_PROFILES[profile]?WARDROBE_PROFILES[profile].context:context,rgb:p.rgb.map(c=>clamp(c+variant*16+bias*10)) as [number,number,number],accent:p.accent.map(c=>clamp(c+variant*7)) as [number,number,number],weave:p.weave*(1+variant*.22),contrast:1+variant*.12}));
}
/** Authored cyan circuit intensity. Only used inside the validated garment mask. */
function wardrobeLineIntensity(r:number,g:number,b:number){return Math.min(1,Math.max(0,(Math.min(g,b)-Math.max(90,r+12))/95));}
/** Generate a full-size atlas from the original texels. Zero-mask pixels remain identical, including alpha. */
export function makeTextilePixels(base:Uint8ClampedArray,mask:Uint8ClampedArray,width:number,height:number,design:TextileDesign){
  if(width!==2048||height!==2048||base.length!==width*height*4||mask.length!==base.length)throw Error('R32 atlas contract mismatch');
  const result=new Uint8ClampedArray(base);let changed=0;
  for(let i=0;i<base.length;i+=4){const m=mask[i]/255;if(m===0)continue;
    const r=base[i],g=base[i+1],b=base[i+2],lum=(r*.2126+g*.7152+b*.0722)/255;
    // Secondary color guard protects warm skin and magenta hair even if a mask texel is malformed.
    if(g<r-6||b<r-6||g+b<r*2-5)continue;
    const px=(i/4)%width,py=Math.floor(i/4/width);
    const weave=((px%4===0?1:-.25)+(py%5===0?1:-.2))*design.weave;
    // Anatomical coordinates, not arbitrary UV islands: symmetrical garment motifs.
    const bodyY=mask[i+1]/255, bodyX=mask[i+2]/255;
    const motif=design.context==='work' ? (bodyY>.56&&bodyY<.68&&bodyX>.10? .22:0)
      : design.context==='exploration' ? (Math.abs(bodyY-(.37+.20*bodyX))<.014||Math.abs(bodyY-(.65-.16*bodyX))<.012?.35:0)
      : design.context==='social' ? (Math.abs(bodyY-(.70-.32*bodyX))<.018?.28:0)
      : (Math.sin(bodyY*42)> .72?.14:0);
    const trim=design.id==='custom-2'?wardrobeLineIntensity(r,g,b):Math.max(motif,Math.max(0,Math.min(1,(lum-.29)/.48)));
    for(let c=0;c<3;c++){const source=base[i+c];const target=(design.rgb[c]*(.48+lum*1.7)*design.contrast*(1+weave))*(1-trim)+design.accent[c]*(.60+.40*lum)*trim;result[i+c]=source+(target-source)*m*.88;}
    if(result[i]!==r||result[i+1]!==g||result[i+2]!==b)changed++;
  }
  if(changed<1000&&design.id!=='custom-2')throw Error('Insufficient mapped garment pixels');return result;
}
/** Conservative color-derived masks for the exact marked R32 atlas; not semantic segmentation. */
export function restoreAvatarAppearance(raw:string|null):AvatarAppearance {
 try{if(!raw||raw.length>256)return {};const v=JSON.parse(raw);if(!v||typeof v!=="object")return {};const out:AvatarAppearance={};for(const k of ['hair','skin'] as const)if(typeof v[k]==='string'&&/^#[0-9a-f]{6}$/i.test(v[k]))out[k]=v[k];for(const k of ['figureWidth','figureDepth'] as const)if(typeof v[k]==='number'&&Number.isFinite(v[k])&&v[k]>=.88&&v[k]<=1.12&&v[k]!==1)out[k]=v[k];return out;}catch{return {};}
}
// C03: one bounded local presentation preference; preserve the C02 storage key.
export const AVATAR_APPEARANCE_KEY='sarah.avatar.appearance.v1';
let appearanceSession:AvatarAppearance={};
let appearanceSessionOnly=false;
export function readAvatarAppearancePreference(storage?:Pick<Storage,'getItem'>):AvatarAppearance {
 if(appearanceSessionOnly)return {...appearanceSession};
 try{const value=restoreAvatarAppearance((storage??window.localStorage).getItem(AVATAR_APPEARANCE_KEY));appearanceSession=value;return {...value};}catch{return {...appearanceSession};}
}
export function writeAvatarAppearancePreference(value:AvatarAppearance,storage?:Pick<Storage,'getItem'|'setItem'>):{value:AvatarAppearance;persisted:boolean} {
 const clean=restoreAvatarAppearance(JSON.stringify(value));appearanceSession=clean;
 let persisted=false;try{const target=storage??window.localStorage;const encoded=JSON.stringify(clean);target.setItem(AVATAR_APPEARANCE_KEY,encoded);persisted=target.getItem(AVATAR_APPEARANCE_KEY)===encoded;}catch{/* session fallback, explicitly reported */}
 appearanceSessionOnly=!persisted;return {value:{...clean},persisted};
}
export function avatarAppearanceNeedsHigh(appearance:AvatarAppearance,quality:'auto'|'low'|'high'){
 return quality!=='low'&&!!(appearance.hair||appearance.skin||appearance.figureWidth||appearance.figureDepth);
}
export function makeAvatarAppearancePixels(base:Uint8ClampedArray,garment:Uint8ClampedArray,styled:Uint8ClampedArray,appearance:AvatarAppearance){
 if(base.length!==2048*2048*4||garment.length!==base.length||styled.length!==base.length)throw Error('Appearance atlas contract mismatch');
 const colors=restoreAvatarAppearance(JSON.stringify(appearance));
 const rgb=(v:string|undefined)=>v?[1,3,5].map(i=>parseInt(v.slice(i,i+2),16)):undefined;
 const hair=rgb(colors.hair),skin=rgb(colors.skin);const out=new Uint8ClampedArray(styled);let hairPixels=0,skinPixels=0;
 for(let i=0;i<base.length;i+=4){if(garment[i]!==0||base[i+3]<250)continue;const r=base[i],g=base[i+1],b=base[i+2];
  // Distinguish the authored burgundy hair from warm skin, dark iris and cyan clothing.
  const isHair=r>=38&&r-g>=23&&b-g>=6&&r-b>=8&&r<190&&g<100;
  const isSkin=r>=130&&g>=82&&b>=45&&r-g>=12&&r-g<=75&&g-b>=7&&g-b<=52&&r>b+26;
  const target=isHair?hair:isSkin?skin:undefined;if(!target)continue;
  const lum=.2126*r+.7152*g+.0722*b,reference=isHair?75:165,shade=Math.max(.20,Math.min(1.55,lum/reference));
  for(let k=0;k<3;k++)out[i+k]=Math.round(base[i+k]*.07+target[k]*shade*.93);
  if(isHair)hairPixels++;else skinPixels++;
 }
 if((hair&&hairPixels<1000)||(skin&&skinPixels<1000))throw Error('Appearance region not detected');
 return {pixels:out,hairPixels,skinPixels};
}
/** Emissive line-only atlas for the marked installed body. Black outside garment/circuit mask. */
export function makeWardrobeGlowPixels(base:Uint8ClampedArray,mask:Uint8ClampedArray,width:number,height:number,design:TextileDesign){
 if(width!==2048||height!==2048||base.length!==width*height*4||mask.length!==base.length||!validWardrobeRecipe(design))throw Error('R32 glow atlas contract mismatch');
 const result=new Uint8ClampedArray(base.length);let count=0;
 for(let i=0;i<base.length;i+=4){result[i+3]=255;const r=base[i],g=base[i+1],b=base[i+2];
  if(mask[i]===0||g<r-6||b<r-6||g+b<r*2-5)continue;
  const intensity=wardrobeLineIntensity(r,g,b)*mask[i]/255;
  if(intensity<=0)continue;count++;for(let j=0;j<3;j++)result[i+j]=Math.round(design.accent[j]*intensity);
 }
 if(count<64)throw Error('No mapped authored circuit lines');return result;
}
/** Compare the same isolated body/camera pose before and after a textile change. */
export function compareSelfFrames(base:Uint8Array,candidate:Uint8Array){
  if(base.length!==candidate.length||base.length<16||base.length%4)throw Error('Invalid self-frame');
  let changed=0,fg=0,silhouette=0,delta=0;const bg=[base[0],base[1],base[2]];
  for(let i=0;i<base.length;i+=4){const a=Math.abs(base[i]-bg[0])+Math.abs(base[i+1]-bg[1])+Math.abs(base[i+2]-bg[2])>20;const b=Math.abs(candidate[i]-bg[0])+Math.abs(candidate[i+1]-bg[1])+Math.abs(candidate[i+2]-bg[2])>20;
    if(a!==b)silhouette++;if(!a)continue;fg++;const d=Math.abs(base[i]-candidate[i])+Math.abs(base[i+1]-candidate[i+1])+Math.abs(base[i+2]-candidate[i+2]);if(d>12)changed++;delta+=d;
  }
  const visibleChange=changed/Math.max(1,fg),mean=delta/Math.max(1,fg*3),silhouetteChange=silhouette/(base.length/4);
  // The fitted suit covers up to ~83% of the front silhouette in the supplied HIRES asset.
  // Permit full-suit changes while retaining a 10% unchanged foreground reserve.
  // Atlas-level garment masking is the independent identity-preservation boundary.
  const accepted=fg>base.length/4*.025&&visibleChange>=.025&&visibleChange<=.90&&mean>=1&&mean<=65&&silhouetteChange<=.035;
  return {accepted,visibleChange,mean,silhouetteChange,score:accepted?100-Math.abs(visibleChange-.42)*45-Math.abs(mean-18)*.8-silhouetteChange*500:-1};
}
/** Explicit blink pulse: 95ms close, 45ms hold, 125ms reopen; time-based, not frame-rate-based. */
export function visualBlink(t:number){if(!Number.isFinite(t)||t<0)return 0;const cycle=Math.floor(t/4.6),phase=t%4.6,at=2.1+(cycle%3)*.45;const age=phase-at;const ease=(x:number)=>{const v=Math.max(0,Math.min(1,x));return v*v*(3-2*v);};if(age<0||age>.265)return 0;if(age<.095)return ease(age/.095);if(age<.14)return 1;return 1-ease((age-.14)/.125);}
export const BODY_MOTION_CLIPS=['Walking','Running','Agree_Gesture','Big_Wave_Hello','Checkout_Gesture','Cheer_with_Both_Hands','Discuss_While_Moving','Formal_Bow','Hand_on_Hip_Gesture','Listening_Gesture','Shrug','Talk_with_Left_Hand_Raised','Wave_One_Hand','open_door'] as const;

/** R33: bounded regional extension. Original town coordinates and checkpoint remain unchanged. */
export const LEGACY_REGION={minX:-30,maxX:53,minZ:-30,maxZ:49} as const;
// Equal 84x80 tiles; old cells remain in their original coordinate system.
export const REGION={minX:-282,maxX:305,minZ:-190,maxZ:369} as const;
export const WORLD_ZONES=[{"id": 1, "key": "hotzone", "name": "Hotzone", "biome": "volcanic", "cell": {"x": -78, "z": -70}, "color": "#78564a", "resources": ["obsidian", "basalt", "sulfur", "geothermal heat"], "discoveries": ["buried settlements", "volcanic artifacts"], "roles": [2, 3, 6]}, {"id": 2, "key": "desert", "name": "Desert Plains", "biome": "arid", "cell": {"x": 6, "z": -70}, "color": "#c6ae70", "resources": ["silica", "sandstone", "gypsum", "solar energy"], "discoveries": ["fossils", "ancient tablets", "trade routes"], "roles": [2, 3, 8]}, {"id": 3, "key": "winter", "name": "Winter City", "biome": "alpine", "cell": {"x": 90, "z": -70}, "color": "#d9e5ec", "resources": ["ice", "freshwater", "cold air"], "discoveries": ["glacial artifacts", "ice cores"], "roles": [3, 5, 6]}, {"id": 4, "key": "wilderness", "name": "Wilderness", "biome": "forest", "cell": {"x": -78, "z": 10}, "color": "#416b3b", "resources": ["timber", "rubber", "botanical compounds"], "discoveries": ["hidden ruins", "simulated organisms"], "roles": [1, 3, 7, 8]}, {"id": 5, "key": "metro", "name": "Megacybertropolis", "biome": "temperate", "cell": {"x": 6, "z": 10}, "color": "#759343", "resources": ["manufactured goods", "knowledge"], "discoveries": ["archives", "museums"], "roles": [3, 4, 10, 11]}, {"id": 6, "key": "highlands", "name": "Highlands", "biome": "mountain", "cell": {"x": 90, "z": 10}, "color": "#878478", "resources": ["iron ore", "copper", "rare-earth-bearing ore", "quartz"], "discoveries": ["ancient mines", "geological samples"], "roles": [2, 3, 6]}, {"id": 7, "key": "agriculture", "name": "Agriculture", "biome": "farmland", "cell": {"x": -78, "z": 90}, "color": "#93a453", "resources": ["fertile soil", "crops", "livestock"], "discoveries": ["irrigation ruins", "ancient farming tools"], "roles": [0, 8, 11]}, {"id": 8, "key": "maritime", "name": "Maritime", "biome": "coast", "cell": {"x": 6, "z": 90}, "color": "#a8a77d", "resources": ["salt", "marine resources", "imported cargo"], "discoveries": ["shipwrecks", "navigation artifacts"], "roles": [5, 9, 11]}, {"id": 9, "key": "space_industry", "name": "Space & Industry", "biome": "industrial", "cell": {"x": 90, "z": 90}, "color": "#819099", "resources": ["refined metals", "silicon", "composites"], "discoveries": ["historical machinery", "aviation artifacts"], "roles": [2, 3, 5, 6, 11]}, {"id": 10, "key": "volcanic_frontier", "name": "Volcanic Wasteland", "biome": "volcanic", "cell": {"x": -162, "z": -150}, "color": "#70534b", "resources": ["basalt", "geothermal heat"], "discoveries": ["lava fields", "mineral samples"], "roles": [2, 3, 6]}, {"id": 11, "key": "ancient_civilizations", "name": "Ancient Civilizations", "biome": "arid", "cell": {"x": -78, "z": -150}, "color": "#ba9966", "resources": ["sandstone", "clay"], "discoveries": ["buried settlements", "artifacts"], "roles": [2, 3, 8]}, {"id": 12, "key": "savanna", "name": "Savanna & Wildlife", "biome": "farmland", "cell": {"x": 6, "z": -150}, "color": "#a3a65c", "resources": ["grassland", "wildlife"], "discoveries": ["habitat surveys"], "roles": [0, 3, 7]}, {"id": 13, "key": "arctic_glaciers", "name": "Arctic Glaciers", "biome": "alpine", "cell": {"x": 90, "z": -150}, "color": "#c6dce7", "resources": ["ice", "freshwater"], "discoveries": ["ice cores"], "roles": [3, 5]}, {"id": 14, "key": "frozen_frontier", "name": "Frozen Frontier", "biome": "alpine", "cell": {"x": 174, "z": -150}, "color": "#dce8ed", "resources": ["freshwater", "minerals"], "discoveries": ["historic expeditions"], "roles": [2, 3, 6]}, {"id": 15, "key": "geothermal_industries", "name": "Geothermal Industries", "biome": "industrial", "cell": {"x": -162, "z": -70}, "color": "#887164", "resources": ["geothermal heat", "minerals"], "discoveries": ["thermal engineering trials"], "roles": [2, 3, 5, 6]}, {"id": 16, "key": "alpine_wilderness", "name": "Alpine Wilderness", "biome": "mountain", "cell": {"x": 174, "z": -70}, "color": "#a2a8a2", "resources": ["stone", "alpine timber"], "discoveries": ["geological samples"], "roles": [1, 3, 8]}, {"id": 17, "key": "rainforest_preserve", "name": "Rainforest Preserve", "biome": "forest", "cell": {"x": -162, "z": 10}, "color": "#315f43", "resources": ["timber", "botanical compounds"], "discoveries": ["ecosystem discoveries"], "roles": [1, 3, 7, 8]}, {"id": 18, "key": "mining_refineries", "name": "Mining & Refineries", "biome": "industrial", "cell": {"x": 174, "z": 10}, "color": "#80838d", "resources": ["ore", "refined metals"], "discoveries": ["mineral surveys"], "roles": [2, 3, 5, 6, 8]}, {"id": 19, "key": "freshwater_lakes", "name": "Freshwater Lakes", "biome": "coast", "cell": {"x": -162, "z": 90}, "color": "#73978c", "resources": ["freshwater", "fish"], "discoveries": ["freshwater ecology"], "roles": [3, 8, 9]}, {"id": 20, "key": "advanced_research", "name": "Advanced Research", "biome": "industrial", "cell": {"x": 174, "z": 90}, "color": "#758b99", "resources": ["laboratory materials"], "discoveries": ["experimental prototypes"], "roles": [3, 5, 6]}, {"id": 21, "key": "rural_frontier", "name": "Rural Frontier", "biome": "farmland", "cell": {"x": -162, "z": 170}, "color": "#9ca762", "resources": ["fertile soil", "crops"], "discoveries": ["early settlement remains"], "roles": [0, 2, 8]}, {"id": 22, "key": "coastal_communities", "name": "Coastal Communities", "biome": "coast", "cell": {"x": -78, "z": 170}, "color": "#8ca497", "resources": ["fish", "salt"], "discoveries": ["coastal history"], "roles": [2, 5, 9, 11]}, {"id": 23, "key": "deep_ocean", "name": "Deep Ocean", "biome": "coast", "cell": {"x": 6, "z": 170}, "color": "#316b84", "resources": ["marine resources"], "discoveries": ["deep-water surveys"], "roles": [3, 9]}, {"id": 24, "key": "island_archipelago", "name": "Island Archipelago", "biome": "coast", "cell": {"x": 90, "z": 170}, "color": "#7a9e8d", "resources": ["fish", "botanical samples"], "discoveries": ["maritime archaeology"], "roles": [3, 8, 9]}, {"id": 25, "key": "aerospace_range", "name": "Aerospace Test Range", "biome": "industrial", "cell": {"x": 174, "z": 170}, "color": "#8c959f", "resources": ["silica", "metals"], "discoveries": ["flight test results"], "roles": [2, 3, 5, 6]}, {"id": 26, "key": "coral_reefs", "name": "Coral Reefs", "biome": "coast", "cell": {"x": -162, "z": 250}, "color": "#478c8d", "resources": ["reef fish"], "discoveries": ["coral ecology"], "roles": [3, 9]}, {"id": 27, "key": "tropical_islands", "name": "Tropical Islands", "biome": "coast", "cell": {"x": -78, "z": 250}, "color": "#9eb888", "resources": ["fruit and fish"], "discoveries": ["island ecology"], "roles": [2, 5, 9, 11]}, {"id": 28, "key": "open_ocean", "name": "Open Ocean", "biome": "coast", "cell": {"x": 6, "z": 250}, "color": "#326e8b", "resources": ["marine resources"], "discoveries": ["ocean currents"], "roles": [3, 9]}, {"id": 29, "key": "marine_sanctuary", "name": "Marine Sanctuary", "biome": "coast", "cell": {"x": 90, "z": 250}, "color": "#3c8887", "resources": ["protected habitat"], "discoveries": ["marine biodiversity"], "roles": [3, 9]}, {"id": 30, "key": "offshore_energy", "name": "Offshore Energy", "biome": "coast", "cell": {"x": 174, "z": 250}, "color": "#5a8491", "resources": ["wind energy"], "discoveries": ["offshore engineering"], "roles": [2, 5, 9, 11]}, {"id": 31, "key": "fishing_grounds", "name": "Fishing Grounds", "biome": "coast", "cell": {"x": -162, "z": 330}, "color": "#4487a0", "resources": ["fish"], "discoveries": ["fishery surveys"], "roles": [3, 9]}, {"id": 32, "key": "oceanic_trade_routes", "name": "Oceanic Trade Routes", "biome": "coast", "cell": {"x": -78, "z": 330}, "color": "#386981", "resources": ["cargo"], "discoveries": ["navigation survey"], "roles": [2, 5, 9, 11]}, {"id": 33, "key": "abyssal_trench", "name": "Abyssal Trench", "biome": "coast", "cell": {"x": 6, "z": 330}, "color": "#264b70", "resources": ["deep-water samples"], "discoveries": ["depth survey"], "roles": [3, 9]}, {"id": 34, "key": "underwater_research", "name": "Underwater Research", "biome": "coast", "cell": {"x": 90, "z": 330}, "color": "#386e87", "resources": ["scientific samples"], "discoveries": ["marine research"], "roles": [3, 9]}, {"id": 35, "key": "oceanic_frontier", "name": "Oceanic Frontier", "biome": "coast", "cell": {"x": 174, "z": 330}, "color": "#32758b", "resources": ["marine resources"], "discoveries": ["frontier surveys"], "roles": [3, 9]}, {"id": 36, "key": "lightcycle_stadium", "name": "Lightcycle Stadium", "biome": "industrial", "cell": {"x": -246, "z": -150}, "color": "#566578", "resources": ["spectator services", "competition data"], "discoveries": ["strategy and navigation trials"], "roles": [2, 3, 5, 10, 11]}, {"id": 37, "key": "robotics_park", "name": "Robotics Engineering Park", "biome": "industrial", "cell": {"x": -246, "z": -70}, "color": "#788b93", "resources": ["robot components", "engineering knowledge"], "discoveries": ["grip and load trials"], "roles": [2, 3, 5, 6]}, {"id": 38, "key": "science_district", "name": "Experimental Science District", "biome": "industrial", "cell": {"x": -246, "z": 10}, "color": "#82969b", "resources": ["laboratory supplies", "knowledge"], "discoveries": ["controlled experiments"], "roles": [3, 4, 5, 6]}, {"id": 39, "key": "theme_parks", "name": "Theme Parks", "biome": "farmland", "cell": {"x": -246, "z": 90}, "color": "#92a867", "resources": ["hospitality", "recreation"], "discoveries": ["visitor activity"], "roles": [2, 5, 8, 10, 11]}, {"id": 40, "key": "swamp", "name": "Swampland", "biome": "forest", "cell": {"x": -246, "z": 170}, "color": "#526c47", "resources": ["wetland plants", "freshwater"], "discoveries": ["wetland ecology"], "roles": [0, 1, 3, 7, 9]}, {"id": 41, "key": "western_ocean", "name": "Western Ocean", "biome": "coast", "cell": {"x": -246, "z": 250}, "color": "#286b82", "resources": ["marine resources"], "discoveries": ["navigation surveys"], "roles": [3, 9, 11]}, {"id": 42, "key": "ocean_frontier_west", "name": "Ocean Frontier West", "biome": "coast", "cell": {"x": -246, "z": 330}, "color": "#24566e", "resources": ["marine resources"], "discoveries": ["ocean ecology"], "roles": [3, 9]}, {"id": 43, "key": "northern_airport", "name": "Northern Airport", "biome": "industrial", "cell": {"x": 258, "z": -150}, "color": "#82949d", "resources": ["air transport", "cargo"], "discoveries": ["flight navigation"], "roles": [2, 5, 6, 11]}, {"id": 44, "key": "emergency_city", "name": "Emergency Response Training City", "biome": "industrial", "cell": {"x": 258, "z": -70}, "color": "#8b827c", "resources": ["medical supplies", "response equipment"], "discoveries": ["response and logistics trials"], "roles": [2, 3, 4, 6, 10]}, {"id": 45, "key": "international_airport", "name": "International Airport", "biome": "industrial", "cell": {"x": 258, "z": 10}, "color": "#82949d", "resources": ["air transport", "cargo"], "discoveries": ["aviation logistics"], "roles": [2, 3, 5, 6, 11]}, {"id": 46, "key": "rural_frontier_east", "name": "Rural Frontier East", "biome": "farmland", "cell": {"x": 258, "z": 90}, "color": "#9bab73", "resources": ["fertile soil", "timber"], "discoveries": ["settlement planning"], "roles": [0, 1, 2, 8, 11]}, {"id": 47, "key": "coastal_airport", "name": "Coastal Airport", "biome": "industrial", "cell": {"x": 258, "z": 170}, "color": "#879b9a", "resources": ["air and sea cargo"], "discoveries": ["intermodal transport"], "roles": [2, 5, 6, 9, 11]}, {"id": 48, "key": "eastern_ocean", "name": "Eastern Ocean", "biome": "coast", "cell": {"x": 258, "z": 250}, "color": "#286b82", "resources": ["marine resources"], "discoveries": ["navigation surveys"], "roles": [3, 9, 11]}, {"id": 49, "key": "ocean_frontier_east", "name": "Ocean Frontier East", "biome": "coast", "cell": {"x": 258, "z": 330}, "color": "#24566e", "resources": ["marine resources"], "discoveries": ["ocean ecology"], "roles": [3, 9]}] as const;
export const WORLD_ZONE_GRID=[[36,10,11,12,13,14,43],[37,15,1,2,3,16,44],[38,17,4,5,6,18,45],[39,19,7,8,9,20,46],[40,21,22,23,24,25,47],[41,26,27,28,29,30,48],[42,31,32,33,34,35,49]] as const;
export function worldZoneId(x:number,z:number){return WORLD_ZONE_GRID[Math.max(0,Math.min(WORLD_ZONE_GRID.length-1,Math.floor((z-REGION.minZ)/80)))][Math.max(0,Math.min(6,Math.floor((x-REGION.minX)/84)))];}
export function worldZone(cell:GridCell){return WORLD_ZONES[worldZoneId(cell.x,cell.z)-1]!;}
export function inLegacyRegion(x:number,z:number){return x>=LEGACY_REGION.minX-.5&&x<=LEGACY_REGION.maxX+.5&&z>=LEGACY_REGION.minZ-.5&&z<=LEGACY_REGION.maxZ+.5;}
export const isWaterZone=(zone:number)=>(zone>=26&&zone<=35)||[41,42,48,49].includes(zone);
export const R11_AIRPORT_ZONES=[43,45,47] as const;
export function r11VenueFootprint(c:GridCell){const zone=worldZoneId(c.x,c.z),p=WORLD_ZONES[zone-1].cell,dx=c.x-p.x,dz=c.z-p.z;return zone===36?Math.abs(dx)<=15&&dz>=5&&dz<=25&&!(Math.abs(dx)<=1&&dz<=6):R11_AIRPORT_ZONES.some(v=>v===zone)?dx>=6&&dx<=28&&Math.abs(dz-14)<=6:zone===39?Math.abs(dx-12)<=7&&Math.abs(dz-13)<=7:false;}
export function regionalOcean(c:GridCell){if(c.z>=116&&c.z<=129&&c.x>=-30&&c.x<=137)return true;
 const zone=worldZoneId(c.x,c.z);if(zone===40){const dx=c.x+246,dz=c.z-170;return Math.abs(dx)>5&&Math.abs(dz)>5&&Math.sin(dx*.19)+Math.cos(dz*.16)>.45;}if(isWaterZone(zone)){const p=WORLD_ZONES[zone-1].cell,dx=Math.abs(c.x-p.x),dz=Math.abs(c.z-p.z);/* navigable causeways and bounded dock/island footprints */return dx>2&&dz>2&&!(zone===27?dx<18&&dz<16:zone===26||zone===30?dx<9&&dz<8:dx<4&&dz<4);}return zone===23&&Math.abs(c.z-170)>3&&Math.abs(c.x-6)>3||zone===24&&Math.abs(c.z-170)>8&&Math.abs(c.x-90)>8;}
// Main interregional axes connect the original road at (6,10). Roads terminate on the coast.
export function expansionRoad(c:GridCell){return !regionalOcean(c)&&([-246,-162,-78,6,90,174,258].includes(c.x)||[-150,-70,10,90,170,250,330].includes(c.z));}
export function worldZoneTerrainColor(c:GridCell){if(regionalOcean(c))return '#286b82';if(regionRoad(c))return '#62676a';return worldZone(c).color;}

export type RegionSite={id:string;name:string;kind:'town'|'market'|'clinic'|'forest'|'lake'|'mountain'|'farm'|'research';cell:GridCell};
export const WORLD_VOLCANO_CENTER:GridCell={x:-18,z:-24};
export const WORLD_VOLCANO_RADIUS=6;
/** Bounded opt-in virtual scenario; no inference of misconduct, real agents or host actions. */
export function chooseWorldTronDrill<T extends {id:number;generation:number;distance:number}>(eligible:readonly T[],roll:number,agentXRoll:number,dragonIdle:boolean):{citizen:T;method:'avatar'|'dragon'}|null{
 if(!eligible.length||!Number.isFinite(roll)||roll<0||roll>=1||!Number.isFinite(agentXRoll)||agentXRoll<0||agentXRoll>=1)return null;
 const citizen=eligible[Math.floor(roll*eligible.length)];
 if(citizen.distance<=8&&agentXRoll<.65)return {citizen,method:'avatar'};
 return dragonIdle?{citizen,method:'dragon'}:null;
}
/** Deterministic for supplied rolls; 30% of practice drops miss to a perimeter plant. */
export function worldVolcanoDrop(missRoll:number,angleRoll:number):{miss:boolean;cell:GridCell}{
 const miss=Number.isFinite(missRoll)&&missRoll>=0&&missRoll<.30;
 const index=Number.isFinite(angleRoll)&&angleRoll>=0&&angleRoll<1?Math.floor(angleRoll*36):0;
 const angle=index*Math.PI*2/36;
 return {miss,cell:miss?{x:WORLD_VOLCANO_CENTER.x+Math.cos(angle)*WORLD_VOLCANO_RADIUS,z:WORLD_VOLCANO_CENTER.z+Math.sin(angle)*WORLD_VOLCANO_RADIUS}:{...WORLD_VOLCANO_CENTER}};
}

export const inVolcanoZone=(x:number,z:number)=>Math.hypot(x-WORLD_VOLCANO_CENTER.x,z-WORLD_VOLCANO_CENTER.z)<=WORLD_VOLCANO_RADIUS+.4;
export const REGION_SITES:readonly RegionSite[]=[
 {id:'home',name:'SarahMemory Central',kind:'town',cell:{x:6,z:10}},
 {id:'west',name:'Cedarbrook',kind:'town',cell:{x:-21,z:2}},
 {id:'east',name:'Riverhaven',kind:'town',cell:{x:36,z:30}},
 {id:'market',name:'Central market',kind:'market',cell:{x:5,z:10}},
 {id:'clinic',name:'Central clinic',kind:'clinic',cell:{x:2,z:7}},
 {id:'forest',name:'Cedar forest',kind:'forest',cell:{x:-17,z:-14}},
 {id:'lake',name:'Willow lake shore',kind:'lake',cell:{x:-17,z:17}},
 {id:'mountain',name:'Highland lookout',kind:'mountain',cell:{x:35,z:-11}},
 {id:'farm',name:'South fields',kind:'farm',cell:{x:3,z:34}},
 {id:'research',name:'Research station',kind:'research',cell:{x:24,z:-10}},
 {id:'timberworks',name:'Cedar Timberworks',kind:'forest',cell:{x:-21,z:-15}},
 {id:'fishery',name:'Willow Fishery',kind:'lake',cell:{x:-21,z:30}},
 {id:'depot',name:'South Agricultural Depot',kind:'farm',cell:{x:6,z:30}},
 {id:'industry',name:'Riverhaven Industrial Yard',kind:'market',cell:{x:24,z:30}},
 {id:'civic',name:'East Civic and Medical Center',kind:'clinic',cell:{x:36,z:10}},
 {id:'observatory',name:'North Observatory',kind:'research',cell:{x:12,z:-15}},
 {id:'cryptology',name:'Hack the Planet Research Lab',kind:'research',cell:{x:24,z:-15}},
 {id:'volcano',name:'Volcano Portal Lookout',kind:'mountain',cell:{x:-18,z:-17}},
 ...WORLD_ZONES.filter(z=>z.id!==5&&z.id<=9).map(z=>({id:`zone-${z.key}`,name:z.name,kind:([37,38,44].includes(z.id)?'research':({volcanic:'research',arid:'research',alpine:'research',forest:'forest',mountain:'mountain',farmland:'farm',coast:'lake',industrial:'market'} as const)[z.biome as Exclude<typeof z.biome,'temperate'>]),cell:{...z.cell}})),
 {id:'regional-airport',name:'Regional airport & spaceport',kind:'research',cell:{x:90,z:98}},
 {id:'maritime-port',name:'Maritime cargo terminal',kind:'market',cell:{x:6,z:112}},
 ...WORLD_ZONES.filter(z=>z.id>9).map(z=>({id:`zone-${z.key}`,name:z.name,kind:([37,38,44].includes(z.id)?'research':({volcanic:'research',arid:'research',alpine:'research',forest:'forest',mountain:'mountain',farmland:'farm',coast:'lake',industrial:'market'} as const)[z.biome as Exclude<typeof z.biome,'temperate'>]),cell:{...z.cell}})),
];
/** Existing terrain keys and the original forest mask are preserved for S21 checkpoints. */
const LEGACY_REGIONAL_FACILITIES = [
 {id:'timberworks',roles:[1,7,8],activity:'Timber and habitat survey',plots:[[-22,-16],[-20,-14]],kind:'workshop'},
 {id:'fishery',roles:[9],activity:'Fishery inventory survey',plots:[[-22,29],[-20,31]],kind:'fishery'},
 {id:'depot',roles:[0,8],activity:'Agricultural inventory survey',plots:[[7,28],[8,29]],kind:'warehouse'},
 {id:'industry',roles:[2,5,6,11],activity:'Workshop and logistics inspection',plots:[[23,29],[25,31],[26,29]],kind:'workshop'},
 {id:'civic',roles:[4,10],activity:'Civic service inspection',plots:[[35,9],[37,11]],kind:'clinic'},
 {id:'observatory',roles:[3],activity:'Regional research observation',plots:[[10,-16],[13,-14]],kind:'observatory'},
 {id:'cryptology',roles:[3],activity:'Closed cryptology lesson research',plots:[[25,-14],[26,-16]],kind:'observatory'},
] as const;
const EXPANSION_FACILITIES=WORLD_ZONES.filter(z=>z.id!==5).map(z=>({id:`zone-${z.key}`,roles:z.roles,activity:({1:'Geothermal and mineral survey',2:'Archaeology and solar survey',3:'Cooling and glacial survey',4:'Biological and habitat survey',6:'Geological and rare-earth survey',7:'Agriculture and food production survey',8:'Maritime cargo and marine survey',9:'Industrial and aerospace survey'} as Record<number,string>)[z.id]??`${z.name} occupational survey`,plots:[[z.cell.x+2,z.cell.z+2],[z.cell.x-2,z.cell.z+2],[z.cell.x+2,z.cell.z-2]],kind:z.id===7||z.id===8?'warehouse':z.id===9||z.id===3?'workshop':'observatory'}));
export const REGIONAL_FACILITIES=[...LEGACY_REGIONAL_FACILITIES,...EXPANSION_FACILITIES];
/** Existing World inspection tokens. The source variant is display metadata, never an executable name. */
export type WorldInspection = {kind:"citizen";id:number;generation:number} |
  {kind:"site";id:string} | {kind:"building";key:string} | {kind:"terrain";x:number;z:number} | {kind:"source";id:WorldInspectionSourceId};

export const WORLD_INSPECTION_SOURCES = [
  {id:"development", path:"core/SarahMemoryWorld.py", symbol:"world_development_profile", title:"World development profile", summary:"Read-only display contract describing planned population and available World policies. A target does not mean citizens were instantiated."},
  {id:"society", path:"core/SarahMemoryWorld.py", symbol:"world_society_profile", title:"World society profile", summary:"Declares the current bounded simulated society, its retained history, and the absence of economic or execution authority."},
  {id:"state", path:"core/SarahMemoryWorld.py", symbol:"WorldStateStore.snapshot", title:"CORE World snapshot definition", summary:"Defines the snapshot method on the separate CORE World store. This browser catalog does not call it or claim it observes CORE state."},
] as const;
type WorldInspectionSourceId = (typeof WORLD_INSPECTION_SOURCES)[number]["id"];

export function worldInspectionKey(value: WorldInspection): string {
  switch (value.kind) {
    case "citizen": return `citizen:${value.id}:g${value.generation}`;
    case "site": return `site:${value.id}`;
    case "building": return `building:${value.key}`;
    case "terrain": return `terrain:${value.x},${value.z}`;
    case "source": return `source:${value.id}`;
  }
}
type InspectionProfile = {id:number; generation:number; name:string; occupation:number};
type InspectionBuilding = {key:string;kind:string;faction:number};
export function worldInspectionCatalog(profiles: readonly InspectionProfile[] = [], buildings: readonly InspectionBuilding[] = []) {
  const rows: {id:string; title:string; description:string; value:WorldInspection}[] = [];
  const seen = new Set<string>();
  const add = (value:WorldInspection,title:string,description:string) => {
    const id = worldInspectionKey(value);
    if (seen.has(id)) return;
    seen.add(id);
    rows.push({id,title,description,value});
  };
  for (const site of REGION_SITES) add({kind:"site",id:site.id},site.name,`Regional site · ${site.kind} · grid ${site.cell.x}, ${site.cell.z}`);
  for (const profile of profiles) add({kind:"citizen",id:profile.id,generation:profile.generation},profile.name,`Simulated citizen · ${WORLD_WORK_LABELS[profile.occupation] ?? "Unknown occupation"}`);
  for (const building of buildings) add({kind:"building",key:building.key},`${building.kind} at ${building.key}`,"Simulated building");
  for (const source of WORLD_INSPECTION_SOURCES) add({kind:"source",id:source.id},source.title,`Source definition · ${source.symbol}`);
  return rows;
}
export function filterWorldInspection(rows: ReturnType<typeof worldInspectionCatalog>, query: string) {
  const terms=query.slice(0,100).trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!terms.length) return rows;
  return rows.filter(row=> {
    const text=`${row.id} ${row.title} ${row.description}`.toLowerCase();
    return terms.every(term=>text.includes(term));
  });
}
/** Inspecting an object never falls through to the normal scene action, even if no object or handler exists. */
export function routeWorldSceneSelection(inspectionOnly: boolean, target: WorldInspection | undefined, inspect: ((value:WorldInspection)=>void) | undefined, ordinary:()=>void) {
  if (inspectionOnly) {
    if (target) inspect?.(target);
    return;
  }
  ordinary();
}
export const WORLD_SITE_RECEIPT_LIMIT=48;
export type WorldSiteReceipt={site:string;citizen:number;generation:number;tick:number;activity:string;kind:'visit'|'occupational';simulated:true};
/** Records only observed completed dwell at a real site. No resource mutations or execution rights. */
export class WorldSiteLedger {
 private counts=new Map<string,{visits:number;work:number}>();private recent:WorldSiteReceipt[]=[];private last=new Map<number,{generation:number;tick:number;site:string}>();
 record(agent:CivilizationSnapshot['citizens'][number],cell:GridCell,job:CitizenActivity,tick:number,blocked:ReadonlySet<number>):boolean {
  if(!isCitizenId(agent.id)||!Number.isInteger(agent.generation??0)||(agent.generation??0)<0||!Number.isInteger(tick)||tick<0||tick>1e9||!regionValid(cell)||blocked.has(regionKey(cell)))return false;
  const site=REGION_SITES.find(s=>s.cell.x===job.cell.x&&s.cell.z===job.cell.z);if(!site||Math.hypot(cell.x-site.cell.x,cell.z-site.cell.z)>3||!['work','travel','market','research'].includes(job.kind))return false;
  const facility=REGIONAL_FACILITIES.find(f=>f.id===site.id),occupational=job.kind==='work'&&!!facility&&(facility.roles as readonly number[]).includes(agent.work);
  if(job.kind==='work'&&!occupational)return false;
  const generation=agent.generation??0,prior=this.last.get(agent.id);if(prior&&(generation<prior.generation||generation===prior.generation&&(tick<prior.tick||tick===prior.tick&&site.id===prior.site)))return false;
  this.last.set(agent.id,{generation,tick,site:site.id});const counter=this.counts.get(site.id)??{visits:0,work:0};counter.visits=Math.min(1e9,counter.visits+1);if(occupational)counter.work=Math.min(1e9,counter.work+1);this.counts.set(site.id,counter);
  this.recent.push({site:site.id,citizen:agent.id,generation,tick,activity:occupational?facility!.activity:site.name,kind:occupational?'occupational':'visit',simulated:true});if(this.recent.length>WORLD_SITE_RECEIPT_LIMIT)this.recent.shift();return true;
 }
 snapshot(){return {sites:REGION_SITES.map(s=>({id:s.id,name:s.name,...(this.counts.get(s.id)??{visits:0,work:0})})),recent:this.recent.map(r=>({...r}))};}
}

const rw=REGION.maxX-REGION.minX+1;
export const regionValid=(c:GridCell)=>Number.isInteger(c.x)&&Number.isInteger(c.z)&&c.x>=REGION.minX&&c.x<=REGION.maxX&&c.z>=REGION.minZ&&c.z<=REGION.maxZ;
export const regionKey=(c:GridCell)=>(c.z-REGION.minZ)*rw+c.x-REGION.minX;
export const regionCell=(k:number):GridCell=>({x:k%rw+REGION.minX,z:Math.floor(k/rw)+REGION.minZ});
export const regionTown=(c:GridCell)=>validCell(c);
export const regionRiver=(c:GridCell)=>c.x===WORLD_RIVER_X&&c.z<116;
export const regionBridge=(c:GridCell)=>regionRiver(c)&&[...WORLD_BRIDGES,-15,30,-70,90].includes(c.z);
export const regionLake=(c:GridCell)=>((c.x+17)/5.5)**2+((c.z-24)/6)**2<1;
export const regionRoad=(c:GridCell)=>!inVolcanoZone(c.x,c.z)&&(inLegacyRegion(c.x,c.z)?(regionTown(c)?isStreet(c):c.z===10||c.z===30||c.z===-15||[-21,6,12,24,36].includes(c.x)):expansionRoad(c));
export function regionHeight(x:number,z:number){
 const edge=Math.max(0,-x,x-23,-z,z-19),blend=Math.min(1,edge/6);
 const riverFade=Math.min(1,Math.abs(x-WORLD_RIVER_X)/4);
 const lakeFade=Math.min(1,Math.max(0,(Math.hypot(x+17,z-24)-6)/4));
 const hill=1.05+.58*Math.sin(x*.17+z*.1)+.42*Math.cos(z*.2-x*.11);
 const mountain=11*Math.exp(-((x-42)**2+(z+22)**2)/95);
 const radius=Math.hypot(x-WORLD_VOLCANO_CENTER.x,z-WORLD_VOLCANO_CENTER.z);
 const crater=radius<1.8?1.2+radius/1.8*5.5:6.7*Math.max(0,(WORLD_VOLCANO_RADIUS-radius)/(WORLD_VOLCANO_RADIUS-1.8));
 const old=blend*riverFade*lakeFade*Math.max(0,hill+mountain+crater);
 if(inLegacyRegion(x,z))return old;
 const zone=worldZoneId(x,z),edgeDistance=Math.max(0,LEGACY_REGION.minX-.5-x,x-LEGACY_REGION.maxX-.5,LEGACY_REGION.minZ-.5-z,z-LEGACY_REGION.maxZ-.5),mix=Math.min(1,edgeDistance/12);
 const ridge=18*Math.exp(-((x-111)**2+(z+3)**2)/390)+11*Math.exp(-((x-119)**2+(z+49)**2)/490);
 const volcano=12*Math.exp(-((x+93)**2+(z+86)**2)/220);
 if(r11VenueFootprint({x:Math.round(x),z:Math.round(z)}))return 0;
 const roadDistance=Math.min(...[-246,-162,-78,6,90,174,258].map(v=>Math.abs(x-v)),...[-150,-70,10,90,170].map(v=>Math.abs(z-v)));
 const roadFade=Math.min(1,roadDistance/9);
 const waves=.6+.25*Math.sin(x*.13+z*.09)+.15*Math.cos(z*.16-x*.08);
 const elevation=zone===1?waves+volcano:zone===2?waves*1.7:zone===3?waves+ridge*.6:zone===6?waves+ridge:zone===4?waves*1.8:zone===7?waves*.4:zone===8||zone===9?waves*.25:waves;
 const coastal=x>=-30&&x<=137&&z<=129?Math.max(0,Math.min(1,(116-z)/5)):regionalOcean({x:Math.round(x),z:Math.round(z)})?0:1;
 return (old*(1-mix)+elevation*roadFade*mix)*coastal*riverFade;

}
/** Swept planar clearance for visual actors, in existing world units.
 * Existing overlaps may move apart, but never deeper together. No execution authority.
 */
export type ActorGroundPoint={x:number;z:number};
export const WORLD_ACTOR_CLEARANCE=.36;
export function actorGroundStepClear(from:ActorGroundPoint,toX:number,toZ:number,actors:Iterable<ActorGroundPoint>,clearance=WORLD_ACTOR_CLEARANCE):boolean{
 if(!Number.isFinite(from.x)||!Number.isFinite(from.z)||!Number.isFinite(toX)||!Number.isFinite(toZ)||!Number.isFinite(clearance)||clearance<=0)return false;
 const dx=toX-from.x,dz=toZ-from.z,len2=dx*dx+dz*dz,r2=clearance*clearance;
 if(len2===0)return true;
 const minX=Math.min(from.x,toX)-clearance,maxX=Math.max(from.x,toX)+clearance,minZ=Math.min(from.z,toZ)-clearance,maxZ=Math.max(from.z,toZ)+clearance;
 for(const a of actors){
  if(a===from||a.x<minX||a.x>maxX||a.z<minZ||a.z>maxZ)continue;
  const ox=from.x-a.x,oz=from.z-a.z,initial=ox*ox+oz*oz,dot=ox*dx+oz*dz;
  if(initial<r2&&dot>=0)continue;
  const t=Math.max(0,Math.min(1,-dot/len2)),x=ox+t*dx,z=oz+t*dz;
  if(x*x+z*z<r2-1e-12)return false;
 }
 return true;
}
/** S12 crowd locomotion. Existing terrain and swept-actor guard remain authoritative.
 * Plans are local, temporary, bounded and have no host or CORE authority.
 */
export type NavigationPractice = {rounds:number;policy:number;score:number;visits:number};
export type CrowdStep = {x:number;z:number;kind:'direct'|'avoid'|'wait'};
const avoidanceAngles = [Math.PI/4,Math.PI/2,Math.PI*3/4];
export function crowdTerrainStepClear(from:ActorGroundPoint,x:number,z:number,blocked:ReadonlySet<number>):boolean {
 if(![from.x,from.z,x,z].every(Number.isFinite))return false;
 const length=Math.hypot(x-from.x,z-from.z);
 if(length>WORLD_CELL+.00001)return false;
 const origin=worldToGrid(from.x,from.z);
 if(!regionValid(origin)||blocked.has(regionKey(origin)))return false;
 // Sample center plus side clearance; no diagonal cutting through a blocked lot.
 // Geometry is cell-bounded, so the walkable corridor is more conservative than meshes.
 const samples=Math.max(1,Math.ceil(length/(WORLD_CELL*.2)));
 for(let i=1;i<=samples;i++){
  const q=i/samples,px=from.x+(x-from.x)*q,pz=from.z+(z-from.z)*q;
  const c=worldToGrid(px,pz);
  if(!regionValid(c)||blocked.has(regionKey(c))||Math.abs(regionHeight(c.x,c.z)-regionHeight(origin.x,origin.z))>.9)return false;
  const free=(xx:number,zz:number)=>{const side=worldToGrid(xx,zz);return regionValid(side)&&!blocked.has(regionKey(side));};
  if(!free(px+.16,pz)||!free(px-.16,pz)||!free(px,pz+.16)||!free(px,pz-.16))return false;
 }
 return true;
}
/** A direct step or a bounded sidestep. Side is relative to movement; using the same
 * convention for opposing walkers naturally separates them. Never force an overlap. */
export function crowdSteer(from:ActorGroundPoint,goal:ActorGroundPoint,maxStep:number,actors:ReadonlyMap<string,ActorGroundPoint>,blocked:ReadonlySet<number>,side:1|-1=1,wideFirst=false):CrowdStep {
 if(!Number.isFinite(maxStep)||maxStep<=0)return {x:from.x,z:from.z,kind:'wait'};
 const dx=goal.x-from.x,dz=goal.z-from.z,d=Math.hypot(dx,dz);
 if(!Number.isFinite(d)||d<1e-8)return {x:from.x,z:from.z,kind:'wait'};
 const step=Math.min(d,maxStep,WORLD_CELL*.25),ux=dx/d,uz=dz/d;
 const x=from.x+ux*step,z=from.z+uz*step;
 if(crowdTerrainStepClear(from,x,z,blocked)&&actorGroundStepClear(from,x,z,actors.values()))return {x,z,kind:'direct'};
 // Reuse live actor references; obtain a fresh iterator for each candidate.
 const angles=wideFirst?[avoidanceAngles[1],avoidanceAngles[0],avoidanceAngles[2]]:avoidanceAngles;
 for(const sign of [side,-side])for(const a of angles){
  const cos=Math.cos(a),sin=Math.sin(a)*sign;
  const nx=from.x+(ux*cos-uz*sin)*step,nz=from.z+(uz*cos+ux*sin)*step;
  if(crowdTerrainStepClear(from,nx,nz,blocked)&&actorGroundStepClear(from,nx,nz,actors.values()))return {x:nx,z:nz,kind:'avoid'};
 }
 return {x:from.x,z:from.z,kind:'wait'};
}
export type CrowdPlan={goal:GridCell;route:GridCell[]};
/** Avoid occupied cells and reserved activity seats. Replan only at activity
 * boundaries or after a timed stall; do not run BFS every frame. */
// A single bounded search over the local grid, rather than one BFS per candidate.
// Cached integer-cell heights are immutable and small (6,720 Float64 entries).
let crowdHeightCache:Float64Array|undefined;
function crowdCellHeights(){if(!crowdHeightCache){const size=rw*(REGION.maxZ-REGION.minZ+1);crowdHeightCache=new Float64Array(size);for(let k=0;k<size;k++){const c=regionCell(k);crowdHeightCache[k]=regionHeight(c.x,c.z);}}return crowdHeightCache;}
export function planCrowdRoute(from:ActorGroundPoint,desired:GridCell,blocked:ReadonlySet<number>,actors:ReadonlyMap<string,ActorGroundPoint>,reserved:ReadonlySet<number>,radius=3):CrowdPlan|null{
 const start=worldToGrid(from.x,from.z);
 if(!regionValid(start)||blocked.has(regionKey(start))||!regionValid(desired))return null;
 const occupied=new Set<number>();for(const a of actors.values()){if(a===from||!Number.isFinite(a.x)||!Number.isFinite(a.z))continue;const cell=worldToGrid(a.x,a.z);if(regionValid(cell))occupied.add(regionKey(cell));}
 const dynamic=new Set(blocked);for(const k of occupied)if(k!==regionKey(start))dynamic.add(k);
 const limit=Math.max(0,Math.min(4,Math.floor(radius)||0)),targets=new Set<number>();
 for(let r=0;r<=limit;r++)for(let dz=-r;dz<=r;dz++)for(let dx=-r;dx<=r;dx++){
  if(Math.abs(dx)+Math.abs(dz)!==r)continue;const c={x:desired.x+dx,z:desired.z+dz};if(!regionValid(c))continue;const k=regionKey(c);if(!dynamic.has(k)&&!reserved.has(k)&&!occupied.has(k))targets.add(k);
 }
 if(!targets.size)return null;
 // Prefer an actual target or the closest reachable substitute; never declare
 // success merely because the current cell lies within the search radius.
 const startKey=regionKey(start),desiredKey=regionKey(desired);if(startKey!==desiredKey&&targets.size>1)targets.delete(startKey);
 const targetDistance=(k:number)=>{const c=regionCell(k);return Math.abs(c.x-desired.x)+Math.abs(c.z-desired.z);};
 const minimumDistance=Math.min(...[...targets].map(targetDistance));
 const heights=crowdCellHeights(),n=heights.length,parents=new Int32Array(n),queue=new Int32Array(n);parents.fill(-2);
 // A sidestep may leave an actor away from its old cell centre. Seed the
 // search from reachable nearby centres rather than forcing it back through an obstacle.
 const seeds=[start,{x:start.x+1,z:start.z},{x:start.x-1,z:start.z},{x:start.x,z:start.z+1},{x:start.x,z:start.z-1}];
 let count=0;
 for(const cell of seeds){if(!regionValid(cell))continue;const k=regionKey(cell),[x,,z]=regionPosition(cell);if(dynamic.has(k)||occupied.has(k)||Math.hypot(x-from.x,z-from.z)>WORLD_CELL+.00001)continue;
  if(!crowdTerrainStepClear(from,x,z,blocked)||!actorGroundStepClear(from,x,z,actors.values()))continue;
  if(parents[k]!==-2)continue;parents[k]=-1;queue[count++]=k;
 }
 if(!count)return null;let found=-1,bestDistance=Infinity;
 for(let i=0;i<count;i++){
  const k=queue[i];if(targets.has(k)){const distance=targetDistance(k);if(distance<bestDistance){found=k;bestDistance=distance;}if(distance===minimumDistance)break;}const c=regionCell(k);
  for(const v of [k-1,k+1,k-rw,k+rw]){if(v<0||v>=n||parents[v]!==-2||dynamic.has(v))continue;const p=regionCell(v);if(Math.abs(c.x-p.x)+Math.abs(c.z-p.z)!==1||Math.abs(heights[k]-heights[v])>.9)continue;parents[v]=k;queue[count++]=v;}
 }
 if(found<0)return null;const route:GridCell[]=[];let k=found;while(k>=0){route.push(regionCell(k));k=parents[k];}route.reverse();
 const [sx,,sz]=regionPosition(route[0]);if(Math.hypot(sx-from.x,sz-from.z)<1e-7)route.shift();
 return {goal:regionCell(found),route};
}
/** Reservations are scoped to the current mounted world, never persisted as authority. */
export class CrowdReservations {
 private readonly goals=new Map<string,number>();
 occupied(except:string){const result=new Set<number>();for(const [id,k] of this.goals)if(id!==except)result.add(k);return result;}
 reserve(id:string,cell:GridCell){if(!regionValid(cell)||this.occupied(id).has(regionKey(cell)))return false;this.goals.set(id,regionKey(cell));return true;}
 release(id:string){this.goals.delete(id);}
 get size(){return this.goals.size;}
}
/** Local learned steering preference: count actual world outcomes, not XP or
 * game observations. Theme maze results only seed the initial strategy trial. */
export class CrowdNavigationLearning {
 private successes=[0,0];private trials=[0,0];
 private selected:0|1=0;private seeded=false;private pending=false;
 private avoidanceSteps=0;private waitSteps=0;private reroutes=0;private abandoned=0;
 choose(practice?:NavigationPractice):boolean {
  if(!this.seeded&&practice&&practice.visits>=3){this.seeded=true;if(this.trials[0]+this.trials[1]===0&&practice.score>50)this.selected=1;}
  return this.selected===1;
 }
 observeStep(kind:CrowdStep['kind']){if(kind==='avoid'){this.avoidanceSteps++;this.pending=true;}else if(kind==='wait'){this.waitSteps++;this.pending=true;}}
 reroute(){this.reroutes++;this.pending=true;}
 finish(success:boolean){if(!this.pending)return;this.pending=false;this.trials[this.selected]++;if(success)this.successes[this.selected]++;else this.abandoned++;
  // Small bounded empirical comparison. Always explore occasionally; never infer general competence.
  const other=(1-this.selected) as 0|1,total=this.trials[0]+this.trials[1];
  if(total%4===0||((this.successes[other]+1)/(this.trials[other]+2)>(this.successes[this.selected]+1)/(this.trials[this.selected]+2)))this.selected=other;
  if(total>2048){this.trials=this.trials.map(v=>Math.floor(v/2));this.successes=this.successes.map(v=>Math.floor(v/2));}
 }
 snapshot(){return {avoidanceSteps:this.avoidanceSteps,waitSteps:this.waitSteps,reroutes:this.reroutes,abandoned:this.abandoned,trials:this.trials[0]+this.trials[1],successes:this.successes[0]+this.successes[1]};}
}

export function regionPosition(c:GridCell):[number,number,number]{const [x,,z]=gridToWorld(c);return [x,regionHeight(c.x,c.z),z];}
/** R11 scheduled visual aircraft: local simulated runway positions, not physical aviation authority. */
export const R11_AIRPORTS=R11_AIRPORT_ZONES.map(zone=>({zone,cell:{x:WORLD_ZONES[zone-1].cell.x+17,z:WORLD_ZONES[zone-1].cell.z+14}}));
export function sampleR11Aircraft(seconds:number,index:number){
 const i=((index%3)+3)%3,cycle=96,t=Math.max(0,seconds+i*32),u=(t%cycle)/cycle,leg=Math.floor(t/cycle)%2,sign=leg?-1:1;
 const origin=R11_AIRPORTS[(i+leg)%3],dest=R11_AIRPORTS[(i+1-leg+3)%3],a=regionPosition(origin.cell),b=regionPosition(dest.cell);
 const smooth=(v:number)=>v*v*(3-2*v),clamp=(v:number)=>Math.max(0,Math.min(1,v));
 const progress=clamp((u-.12)/.76),height=.42+(24+i*9)*Math.sin(Math.PI*smooth(progress));
 const z=a[2]+(b[2]-a[2])*progress;
 const taxiX=sign*(u<.12?-10+20*u/.12:u>.88?-10+20*(u-.88)/.12:10*Math.cos(Math.PI*progress));
 const x=a[0]+(b[0]-a[0])*progress+taxiX+Math.sin(Math.PI*progress)*(i-1)*7;
 const yaw=u<.12||u>.88?sign*Math.PI/2:Math.atan2(b[0]-a[0]-10*sign*Math.PI*Math.sin(Math.PI*progress)+(i-1)*7*Math.PI*Math.cos(Math.PI*progress),b[2]-a[2]);
 return {x,y:Math.max(a[1],b[1])+height,z,yaw,phase:u<.12?'takeoff':u>.88?'landing':progress<.2?'climb':progress>.8?'approach':'cruise',origin:origin.zone,destination:dest.zone};
}
export function regionSurfaceHeight(x:number,z:number){return regionHeight(x/WORLD_CELL+(WORLD_WIDTH-1)/2,z/WORLD_CELL+(WORLD_DEPTH-1)/2);}
export function regionHash(c:GridCell){return (Math.imul(c.x+103,73856093)^Math.imul(c.z+107,19349663))>>>0;}
export function regionTree(c:GridCell){if(!inLegacyRegion(c.x,c.z)){const zone=worldZoneId(c.x,c.z);return !r11VenueFootprint(c)&&!regionRoad(c)&&!regionRiver(c)&&!regionalOcean(c)&&regionHeight(c.x,c.z)<4&&REGION_SITES.every(s=>Math.hypot(c.x-s.cell.x,c.z-s.cell.z)>7)&&regionHash(c)%(zone===40?8:zone===4||zone===17?14:zone===3||zone===6||zone===16?100:zone===7||zone===21?140:10000)===0;}return !inVolcanoZone(c.x,c.z)&&!regionTown(c)&&!regionRoad(c)&&!regionRiver(c)&&!regionLake(c)&&regionHeight(c.x,c.z)<4&&REGION_SITES.slice(0,10).every(s=>Math.hypot(c.x-s.cell.x,c.z-s.cell.z)>5)&&(regionHash(c)%((c.x<0&&c.z<4)?6:23)===0);}
// Dedicated roadside lots: odd offsets avoid the legacy even-offset housing allocator.
const districtPlotCache=new Map<number,GridCell[]>();
export const WORLD_LEISURE_KINDS=['school','university','cinema','arena','sports_field','zoo','fairground','mall','food_court','club','tavern','games_hall','hotel','resort','beach_park'] as const;
export type WorldLeisureKind=typeof WORLD_LEISURE_KINDS[number];
export const worldLeisureName=(kind:string)=>kind.replace(/_/g,' ');
export const isWorldLeisure=(kind:string):kind is WorldLeisureKind=>(WORLD_LEISURE_KINDS as readonly string[]).includes(kind);
/** R9 contact model. SI gravity; scene units per metre are explicit. No physical hardware authority. */
/** Bed docking profile: supported cover top and conservative supplied GLB back depth. */
export function homeRestTransform(blend:number,floor:number){
 if(!Number.isFinite(blend)||!Number.isFinite(floor))throw new RangeError('Invalid rest pose');
 const t=Math.max(0,Math.min(1,blend)),cover=(.68+.09)*1.45;
 // Furniture and actor use the same authored floor reference; measure actual rig at docking.
 return {rotation:-Math.PI/2*t,y:(floor+cover+.08)*Math.sin(t*Math.PI/2),z:-.48*t};
}
/** Synthetic local visitors only. No imported model, code, data, credentials or network access.
 * A one-world-day visitor cohort is removed at the 300-tick expiry; no permanent roster entry. */
export function worldVisitorWindow(tick:number){if(!Number.isSafeInteger(tick)||tick<0)throw new RangeError('Invalid visitor clock');const arrival=Math.floor(tick/900)*900;return {active:tick-arrival<300,arrival,expires:arrival+300};}
export function virtualSupportStep(y:number,velocity:number,support:number,seconds:number,unitsPerMetre=1){
 if(![y,velocity,support,seconds,unitsPerMetre].every(Number.isFinite)||seconds<0||unitsPerMetre<=0)throw new RangeError('Invalid simulated contact');
 const dt=Math.min(.08,seconds),v=velocity-9.80665*unitsPerMetre*dt,next=y+v*dt;
 return next<=support?{y:support,velocity:0,contact:true}:{y:next,velocity:v,contact:false};
}
/** Two opposed friction contacts, bounded by a synthetic object's crush limit. */
export function virtualGrip(mass:number,friction:number,crushLimit:number){
 if(![mass,friction,crushLimit].every(Number.isFinite)||mass<=0||friction<=0||crushLimit<=0)throw new RangeError('Invalid simulated grip');
 const required=mass*9.80665/(2*friction)*1.2;
 return {force:Math.min(required,crushLimit),stable:required<=crushLimit,required};
}
export function districtPlots(zone:number):readonly GridCell[]{
 if(zone===23||[28,29,31,32,33,34,35,41,42,48,49].includes(zone)||!WORLD_ZONES[zone-1])return [];
 const existing=districtPlotCache.get(zone);if(existing)return existing;
 const {cell:center}=WORLD_ZONES[zone-1],plots:GridCell[]=[];
 const reserved=new Set(regionBuildings(3,[]).map(b=>regionKey(b.cell)));
 for(let distance=7;distance<=35;distance+=2)for(const side of [-1,1])for(const axis of [0,1])for(const sign of [-1,1]){
  const c={x:center.x+(axis?sign*distance:side),z:center.z+(axis?side:sign*distance)};
  if(!regionValid(c)||worldZoneId(c.x,c.z)!==zone||regionTown(c)||regionRoad(c)||regionRiver(c)||regionalOcean(c)||r11VenueFootprint(c)||regionTree(c)||regionHeight(c.x,c.z)>3||reserved.has(regionKey(c))||REGION_SITES.some(s=>s.cell.x===c.x&&s.cell.z===c.z))continue;
  const road={x:center.x+(axis?sign*distance:0),z:center.z+(axis?0:sign*distance)};
  if(!regionRoad(road)||regionalOcean(road)||regionHeight(road.x,road.z)>5.5)continue;
  if(!plots.some(p=>p.x===c.x&&p.z===c.z))plots.push(c);
 }
 districtPlotCache.set(zone,plots);return plots;
}
export function regionBuildings(stage:number,homes:readonly number[]=[],districts:readonly {cell:GridCell;faction:number;kind:string}[]=[]){const out:{cell:GridCell;faction:number;kind:string}[]=[];for(const [i,site] of REGION_SITES.filter(s=>s.id==='west'||s.id==='east').entries())for(let j=0;j<4+Math.max(0,Math.min(3,Math.floor(stage)))*2;j++){const dx=[-3,-1,1,3][j%4],dz=j<4?-2:j<8?2:4;out.push({cell:{x:site.cell.x+dx,z:site.cell.z+dz},faction:i,kind:j===0?'market':j===1?'clinic':'house'});}for(const [i,facility] of REGIONAL_FACILITIES.entries())for(const [x,z] of facility.plots)out.push({cell:{x,z},faction:i%3,kind:facility.kind});
 const occupied=new Set(out.map(b=>regionKey(b.cell)));
 for(let f=0;f<3;f++){let remaining=Math.max(0,Math.floor(homes[f]??0)-16);const areas=f===0?[7,17,19,21]:f===1?[6,16,18,20,25]:[2,12,3,22,24];for(const area of areas){if(!remaining)break;const zone=WORLD_ZONES[area-1];for(let r=4;r<=30&&remaining;r+=2)for(let dz=-r;dz<=r&&remaining;dz+=2)for(let dx=-r;dx<=r&&remaining;dx+=2){if(Math.max(Math.abs(dx),Math.abs(dz))!==r)continue;const cell={x:zone.cell.x+dx,z:zone.cell.z+dz};if(worldZoneId(cell.x,cell.z)!==area||!regionValid(cell)||regionRoad(cell)||regionRiver(cell)||regionTree(cell)||regionalOcean(cell)||regionHeight(cell.x,cell.z)>3||occupied.has(regionKey(cell)))continue;occupied.add(regionKey(cell));out.push({cell,faction:f,kind:'house'});remaining--;}}}
 for(const b of districts){const key=regionKey(b.cell);if(!occupied.has(key)){occupied.add(key);out.push({cell:b.cell,faction:b.faction,kind:b.kind});}}
 return out;}
export function regionObstacles(town:ReadonlySet<number>,stage:number,homes:readonly number[]=[],districts:readonly {cell:GridCell;faction:number;kind:string}[]=[]){const blocked=new Set<number>();for(let k=0;k<rw*(REGION.maxZ-REGION.minZ+1);k++){const c=regionCell(k);if(inVolcanoZone(c.x,c.z)||(regionTown(c)&&town.has(cellKey(c)))||(regionRiver(c)&&!regionBridge(c))||regionLake(c)||regionalOcean(c)||r11VenueFootprint(c)||regionTree(c)||regionHeight(c.x,c.z)>5.5)blocked.add(k);}for(const b of regionBuildings(stage,homes,districts))blocked.add(regionKey(b.cell));return blocked;}
export function planRegionRoute(start:GridCell,goal:GridCell,blocked:ReadonlySet<number>):GridCell[]|null{
 if(!regionValid(start)||!regionValid(goal)||blocked.has(regionKey(goal)))return null;
 const heights=crowdCellHeights(),a=regionKey(start),b=regionKey(goal);
 if(a===b)return [];
 // Manhattan distance is consistent for the existing four-neighbor unit-cost terrain.
 // Sparse maps avoid clearing 168,000 grid cells for each short journey.
 type Node={key:number;g:number;h:number};const heap:Node[]=[],parents=new Map<number,number>(),cost=new Map<number,number>([[a,0]]);
 const less=(x:Node,y:Node)=>x.g+x.h<y.g+y.h||x.g+x.h===y.g+y.h&&(x.h<y.h||x.h===y.h&&x.key<y.key);
 const push=(v:Node)=>{let i=heap.length;heap.push(v);while(i){const k=(i-1)>>>1;if(!less(v,heap[k]))break;heap[i]=heap[k];i=k;}heap[i]=v;};
 const pop=()=>{const root=heap[0],v=heap.pop()!;if(heap.length){let i=0;while(2*i+1<heap.length){let k=2*i+1;if(k+1<heap.length&&less(heap[k+1],heap[k]))k++;if(!less(heap[k],v))break;heap[i]=heap[k];i=k;}heap[i]=v;}return root;};
 const h=(c:GridCell)=>Math.abs(c.x-goal.x)+Math.abs(c.z-goal.z);push({key:a,g:0,h:h(start)});
 while(heap.length){const {key:k,g}=pop();if(cost.get(k)!==g)continue;if(k===b){const out:GridCell[]=[];for(let x=b;x!==a;x=parents.get(x)!)out.push(regionCell(x));return out.reverse();}
  const c=regionCell(k);for(const p of [{x:c.x+1,z:c.z},{x:c.x-1,z:c.z},{x:c.x,z:c.z+1},{x:c.x,z:c.z-1}]){
   if(!regionValid(p))continue;const v=regionKey(p);if(blocked.has(v)||Math.abs(heights[k]-heights[v])>.9||g+1>=(cost.get(v)??Infinity))continue;
   cost.set(v,g+1);parents.set(v,k);push({key:v,g:g+1,h:h(p)});
  }
 }
 return null;
}
export const regionSiteNear=(c:GridCell)=>REGION_SITES.reduce((a,b)=>Math.hypot(c.x-b.cell.x,c.z-b.cell.z)<Math.hypot(c.x-a.cell.x,c.z-a.cell.z)?b:a);
export type RegionalPresence={cell:GridCell;mode:'manual'|'auto';visits:Record<string,number>;encounters:number;last:string};
let regionalPresence:RegionalPresence={cell:{...WORLD_SPAWN},mode:'manual',visits:{},encounters:0,last:'Ready'};
export function getRegionalPresence():RegionalPresence{return {...regionalPresence,cell:{...regionalPresence.cell},visits:{...regionalPresence.visits}};}
export function publishRegionalPresence(p:RegionalPresence){if(regionValid(p.cell))regionalPresence={...p,cell:{...p.cell},visits:{...p.visits}};}
export function chooseRegionalActivity(p:RegionalPresence,day:number,health:number,blocked:ReadonlySet<number>){
 const score=(s:RegionSite)=> (s.kind==='clinic'&&health<75?8:0)+(s.kind==='market'&&day%3===0?3:0)+(s.kind==='research'&&day%3===1?3:0)+4/(1+(p.visits[s.id]||0))-.025*Math.hypot(s.cell.x-p.cell.x,s.cell.z-p.cell.z);
 return [...REGION_SITES].filter(s=>!blocked.has(regionKey(s.cell))&&(s.cell.x!==p.cell.x||s.cell.z!==p.cell.z)).sort((a,b)=>score(b)-score(a)||a.id.localeCompare(b.id))[0];
}

/** Visual schedules do not advance the civilization clock or confer execution authority. */
export type CitizenActivity={kind:WorldGoalKind;cell:GridCell;label:string;dwell:number;citizen?:number;generation?:number;reason?:string};
export function citizenActivity(a:CivilizationSnapshot['citizens'][number],cycle:number,blocked:ReadonlySet<number>):CitizenActivity{
 const pair=Math.floor(a.id/2),phase=((cycle%4)+4)%4;
 // Partners share a plaza; staggered seats leave space for both bodies.
 const plaza=REGION_SITES[([0,3,4,0] as const)[pair%4]];
 const social={x:plaza.cell.x+(a.id%2?1:0),z:plaza.cell.z};
 const market=REGION_SITES[3];
 const trip=REGION_SITES[1+(pair+Math.floor(cycle/4))%2];
 const choices:CitizenActivity[]=[
  {kind:'work',cell:citizenDestination(a),label:WORLD_WORK_LABELS[a.work]||'Work',dwell:5},
  {kind:'social',cell:social,label:'Meet at '+plaza.name,dwell:28},
  {kind:'market',cell:market.cell,label:'Visit '+market.name,dwell:5},
  {kind:'travel',cell:trip.cell,label:'Visit '+trip.name,dwell:7},
 ];
 const chosen=choices[phase];
 const candidates=[chosen.cell,{x:chosen.cell.x,z:chosen.cell.z+1},{x:chosen.cell.x,z:chosen.cell.z-1},{x:chosen.cell.x+1,z:chosen.cell.z},{x:chosen.cell.x-1,z:chosen.cell.z}];
 const cell=candidates.find(c=>regionValid(c)&&!blocked.has(regionKey(c)))||WORLD_SPAWN;
 return {...chosen,cell};
}
export function canCitizenMeet(a:GridCell,b:GridCell){return Math.hypot(a.x-b.x,a.z-b.z)<=1.5;}

/** R34 regional architecture: derived from the existing civilization's observed stocks. */
export const CITY_ERAS=['Settlement','Township','Industrial','Modern','Cybernetic','Futuristic'] as const;
export function civilizationEra(s:{stage:number;homes:number[];economy?:{knowledge:number;tools:number;goods:number;health:number}[]}):number{
 const stage=Math.max(0,Math.min(3,Math.floor(s.stage)||0)),f=s.economy||[];
 const sum=(k:'knowledge'|'tools'|'goods')=>f.reduce((a,v)=>a+(Number.isFinite(v[k])?Math.max(0,v[k]):0),0);
 if(stage<3)return stage;
 if(f.length!==3||s.homes.reduce((a,n)=>a+n,0)<36||f.some(v=>!Number.isFinite(v.health)||v.health<75))return 3;
 if(sum('knowledge')>=18000&&sum('tools')>=2000&&sum('goods')>=1200)return 5;
 if(sum('knowledge')>=6000&&sum('tools')>=500&&sum('goods')>=300)return 4;
 return 3;
}
export const DRAGON_FORMS=['Living','Armored','Cybernetic','Mechanical'] as const;
export const dragonForm=(era:number)=>era>=5?3:era>=4?2:era>=2?1:0;
export type DragonFlight={from:GridCell;to:GridCell;duration:number;altitude:number};
export function planDragonFlight(from:GridCell,to:GridCell,blocked:ReadonlySet<number>,form:number):DragonFlight|null{
 if(!regionValid(from)||!regionValid(to)||blocked.has(regionKey(from))||blocked.has(regionKey(to)))return null;
 const distance=Math.hypot(to.x-from.x,to.z-from.z)*WORLD_CELL;
 if(distance<.01)return null;
 return {from:{...from},to:{...to},duration:Math.max(5,4+distance/(4+Math.max(0,Math.min(3,form))*1.5)),altitude:24};
}
/** Ascend vertically, cruise above all R34 buildings and mountains, descend vertically. */
export function sampleDragonFlight(f:DragonFlight,elapsed:number):[number,number,number]{
 const a=regionPosition(f.from),b=regionPosition(f.to),t=Math.max(0,Math.min(f.duration,elapsed));
 if(t<2)return [a[0],a[1]+(f.altitude-a[1])*t/2,a[2]];
 if(t>f.duration-2)return [b[0],b[1]+(f.altitude-b[1])*(f.duration-t)/2,b[2]];
 const u=(t-2)/(f.duration-4);return [a[0]+(b[0]-a[0])*u,f.altitude,a[2]+(b[2]-a[2])*u];
}
export function dragonLandingNear(c:GridCell,blocked:ReadonlySet<number>):GridCell|undefined{
 return [c,{x:c.x+1,z:c.z},{x:c.x-1,z:c.z},{x:c.x,z:c.z+1},{x:c.x,z:c.z-1}].find(v=>regionValid(v)&&!blocked.has(regionKey(v)));
}
/** R35A: pads are dedicated regional landing destinations, not new economy owners. */
export const DRAGON_PADS = [
 {id:'city-pad',name:'Central dragon landing pad',cell:{x:6,z:22}},
 {id:'mountain-pad',name:'Highland dragon landing pad',cell:{x:35,z:-13}},
] as const;
export function chooseDragonPad(from:GridCell,blocked:ReadonlySet<number>){
 return [...DRAGON_PADS].filter(p=>[-1,0,1].every(dx=>[-1,0,1].every(dz=>{const c={x:p.cell.x+dx,z:p.cell.z+dz};return regionValid(c)&&!blocked.has(regionKey(c));}))).sort((a,b)=>Math.hypot(a.cell.x-from.x,a.cell.z-from.z)-Math.hypot(b.cell.x-from.x,b.cell.z-from.z)||a.id.localeCompare(b.id))[0];
}
export type AvatarActivityPlan={site:RegionSite;flight:boolean;dwell:number;citizen?:number;generation?:number;reason?:string};
/** Bounded weighted choice, with caller-injected entropy for reproducible tests. */
export function planAvatarActivity(p:RegionalPresence,day:number,health:number,blocked:ReadonlySet<number>,recent:readonly string[],canRide:boolean,random:()=>number=Math.random):AvatarActivityPlan|undefined{
 const choices=REGION_SITES.filter(s=>regionValid(s.cell)&&!blocked.has(regionKey(s.cell))&&Math.hypot(s.cell.x-p.cell.x,s.cell.z-p.cell.z)>1);
 const fresh=choices.filter(s=>!recent.slice(-3).includes(s.id));const pool=fresh.length?fresh:choices;if(!pool.length)return;
 const unit=()=>{const r=random();return Number.isFinite(r)?Math.max(0,Math.min(.999999,r)):0;};
 const weights=pool.map(s=>{const visits=p.visits[s.id]||0;return (1+3/(1+visits))*(s.kind==='clinic'&&health<75?3:s.kind==='research'&&day%3===1?1.6:1);});
 let draw=unit()*weights.reduce((a,b)=>a+b,0);let index=0;while(index<pool.length-1&&draw>=weights[index])draw-=weights[index++];
 const site=pool[index],distance=Math.hypot(site.cell.x-p.cell.x,site.cell.z-p.cell.z);
 return {site,flight:canRide&&distance>=12&&unit()<(distance>=30?.75:.42),dwell:5+Math.floor(unit()*13)};
}
let dragonGround:GridCell={...DRAGON_PADS[0].cell};
export function getDragonGround(){return {...dragonGround};}
export function setDragonGround(c:GridCell){if(regionValid(c))dragonGround={...c};}


/** S19: bounded CORE visual policy, no authority or new simulation owner. */
export type WorldEnvironmentProfile={schema:'SMWORLD_ENVIRONMENT_V1';day_ticks:300;season_ticks:600;seasons:readonly string[];forest_seed:number;broadleaf_percent:number;maximum_tree_parts:4;maximum_forest_batches:3;maximum_tree_footprint:1.08;rain_reference:16;source:'existing_theme_civilization_tick_and_normalized_utility_rain';geography:'synthetic_local_region';physical_model_validated:false;execution_authority:false;physical_action_authority:false};
export const localWorldEnvironment:WorldEnvironmentProfile={schema:'SMWORLD_ENVIRONMENT_V1',day_ticks:300,season_ticks:600,seasons:['spring','summer','autumn','winter'],forest_seed:314159,broadleaf_percent:42,maximum_tree_parts:4,maximum_forest_batches:3,maximum_tree_footprint:1.08,rain_reference:16,source:'existing_theme_civilization_tick_and_normalized_utility_rain',geography:'synthetic_local_region',physical_model_validated:false,execution_authority:false,physical_action_authority:false};
export function readWorldEnvironment(value:unknown):WorldEnvironmentProfile|null{
 if(!value||typeof value!=='object')return null;
 const v=value as Partial<WorldEnvironmentProfile>,b=localWorldEnvironment;
 for(const k of ['schema','day_ticks','season_ticks','maximum_tree_parts','maximum_forest_batches','maximum_tree_footprint','rain_reference','source','geography','physical_model_validated','execution_authority','physical_action_authority'] as const)if(v[k]!==b[k])return null;
 if(!Array.isArray(v.seasons)||v.seasons.length!==4||b.seasons.some((x,i)=>x!==v.seasons![i])||!Number.isInteger(v.forest_seed)||v.forest_seed!<0||v.forest_seed!>0xffffffff||!Number.isInteger(v.broadleaf_percent)||v.broadleaf_percent!<0||v.broadleaf_percent!>100)return null;
 return {...b,seasons:[...b.seasons],forest_seed:v.forest_seed!,broadleaf_percent:v.broadleaf_percent!};
}
/** 300 one-second civilization ticks per synthetic day; pauses do not advance time. */
export function worldClock(tick:number){const t=Math.max(0,Math.floor(tick)),minute=Math.floor(t%300*1440/300);return {day:Math.floor(t/300)+1,hour:Math.floor(minute/60),minute:minute%60,text:String(Math.floor(minute/60)).padStart(2,'0')+':'+String(minute%60).padStart(2,'0')};}
export function sampleWorldEnvironment(tick:number,rain:number|null,policy=localWorldEnvironment,zone?:number){
 if(!Number.isInteger(tick)||tick<0||tick>1e9||rain!==null&&(!Number.isInteger(rain)||rain<0||rain>100000))throw new RangeError('Invalid visual environment sample');
 const day=(tick%policy.day_ticks)*48/policy.day_ticks,season=Math.floor(tick/policy.season_ticks)%4;
 return {weather:zone===undefined?sampleRegionalWeather(tick):sampleZoneWeather(tick,zone),day,clock:worldClock(tick),season,daylight:day>=12&&day<=36?Math.max(0,Math.sin(Math.PI*(day-12)/24)):0,rain,cloud:rain===null?null:Math.min(1,rain/policy.rain_reference)};
}
export function designWorldTree(cell:GridCell,policy=localWorldEnvironment){
 if(!Number.isInteger(cell.x)||!Number.isInteger(cell.z)||Math.abs(cell.x)>4096||Math.abs(cell.z)>4096)throw new RangeError('Invalid local tree cell');
 const h=(Math.imul(cell.x+4096,73856093)^Math.imul(cell.z+4096,19349663)^policy.forest_seed)>>>0;
 return {kind:h%100<policy.broadleaf_percent?'broadleaf' as const:'conifer' as const,height:1.35+((h>>>8)%9)*.12,radius:.34+((h>>>16)%5)*.04,variant:(h>>>24)%5,parts:4};
}

/** Read-only World plan from the existing avatar spec. Never an authority source. */
export type WorldDevelopmentProfile = {
  schema: 'SARAHMEMORY_WORLD_DEVELOPMENT_PROFILE_V1';
  population_target: number;
  geography?:unknown;
  autonomy?:WorldAutonomyProfile|null;
  construction?:WorldConstructionProfile|null;
  environment?:WorldEnvironmentProfile|null;
  quests?:WorldQuestPolicy;
  civic?:WorldCivicPolicy;
  society?:typeof SOCIETY_POLICY;
  embodiments: {id:string; classification:string; count:number}[];
  population_status: 'target_not_instantiated';
  agentx_population_assignment: 'pending_owner_decision';
  portal_policy: 'earth_only_planned_not_implemented';
  execution_authority: false;
  physical_action_authority: false;
};
export function readWorldDevelopment(value: unknown): WorldDevelopmentProfile | null {
  if (!value || typeof value !== 'object') return null;
  const v = value as Partial<WorldDevelopmentProfile>;
  if(v.schema!=='SARAHMEMORY_WORLD_DEVELOPMENT_PROFILE_V1'||v.population_status!=='target_not_instantiated'||v.agentx_population_assignment!=='pending_owner_decision'||v.portal_policy!=='earth_only_planned_not_implemented'||v.execution_authority!==false||v.physical_action_authority!==false||!Number.isSafeInteger(v.population_target)||v.population_target!<1||v.population_target!>10000||!Array.isArray(v.embodiments)||v.embodiments.length!==5)return null;
  if(v.geography!==undefined){const g=v.geography as {schema?:unknown;bounds?:unknown;central_bounds?:unknown;zone_cells?:unknown;zones?:unknown;population_objective?:unknown;population_objective_is_cap?:unknown;simulation_only?:unknown;execution_authority?:unknown;physical_action_authority?:unknown};if(!g||g.schema!=='SMWORLD_NINE_ZONE_V1'||JSON.stringify(g.bounds)!==JSON.stringify([REGION.minX,REGION.maxX,REGION.minZ,REGION.maxZ])||JSON.stringify(g.central_bounds)!==JSON.stringify([-30,53,-30,49])||JSON.stringify(g.zone_cells)!==JSON.stringify([84,80])||g.population_objective!==100||g.population_objective_is_cap!==false||g.simulation_only!==true||g.execution_authority!==false||g.physical_action_authority!==false||!Array.isArray(g.zones)||g.zones.length!==WORLD_ZONES.length)return null;for(let i=0;i<WORLD_ZONES.length;i++){const a=g.zones[i],b=WORLD_ZONES[i];if(!a||a.id!==b.id||a.key!==b.key||a.name!==b.name||a.biome!==b.biome||a.color!==b.color||a.cell?.x!==b.cell.x||a.cell?.z!==b.cell.z||JSON.stringify(a.roles)!==JSON.stringify(b.roles)||JSON.stringify(a.resources)!==JSON.stringify(b.resources)||JSON.stringify(a.discoveries)!==JSON.stringify(b.discoveries))return null;}}
  const regional=(v as Partial<WorldDevelopmentProfile>&{regional_facilities?:unknown}).regional_facilities;
  if(regional!==undefined){const f=regional as {schema?:unknown;sites?:unknown;receipt_limit?:unknown;scope?:unknown;economic_mutation?:unknown;execution_authority?:unknown;physical_action_authority?:unknown};if(!f||f.schema!=='SMWORLD_REGIONAL_FACILITIES_V1'||f.receipt_limit!==WORLD_SITE_RECEIPT_LIMIT||f.scope!=='local_simulated_activity_observation'||f.economic_mutation!==false||f.execution_authority!==false||f.physical_action_authority!==false||!Array.isArray(f.sites)||(![LEGACY_REGIONAL_FACILITIES.length-1,LEGACY_REGIONAL_FACILITIES.length,REGIONAL_FACILITIES.length].includes(f.sites.length)))return null;for(let i=0;i<f.sites.length;i++){const expected=REGIONAL_FACILITIES[i],site=REGION_SITES.find(s=>s.id===expected.id)!,row=f.sites[i];if(!row||row.id!==expected.id||!Array.isArray(row.cell)||row.cell.length!==2||row.cell[0]!==site.cell.x||row.cell[1]!==site.cell.z||!Array.isArray(row.roles)||row.roles.length!==expected.roles.length||!expected.roles.every((role,j)=>row.roles[j]===role))return null;}}
  if(v.quests!==undefined){const q=v.quests;if(!q||Object.keys(WORLD_QUEST_POLICY).some(k=>q[k as keyof WorldQuestPolicy]!==WORLD_QUEST_POLICY[k as keyof WorldQuestPolicy]))return null;}
  if(v.civic!==undefined){const c=v.civic;if(!c||Object.keys(WORLD_CIVIC_POLICY).some(k=>c[k as keyof WorldCivicPolicy]!==WORLD_CIVIC_POLICY[k as keyof WorldCivicPolicy]))return null;}
  if(v.society!==undefined&&(!v.society||Object.keys(SOCIETY_POLICY).some(k=>v.society![k as keyof typeof SOCIETY_POLICY]!==SOCIETY_POLICY[k as keyof typeof SOCIETY_POLICY])))return null;
  const expected=['Virtual Humans','Mechanical Humanoids','Synthetic Humans','Specialized Robots','Disembodied AI'];
  const rows:WorldDevelopmentProfile['embodiments']=[];
  for(let i=0;i<5;i++){const row=v.embodiments[i];if(!row||row.id!==String.fromCharCode(65+i)||row.classification!==expected[i]||!Number.isSafeInteger(row.count)||row.count<0)return null;rows.push({id:row.id,classification:row.classification,count:row.count});}
  if(rows.reduce((n,row)=>n+row.count,0)!==v.population_target)return null;
  return {schema:v.schema,population_target:v.population_target!,geography:v.geography,autonomy:readWorldAutonomy(v.autonomy),construction:readWorldConstruction(v.construction),environment:readWorldEnvironment(v.environment),quests:WORLD_QUEST_POLICY,civic:WORLD_CIVIC_POLICY,society:SOCIETY_POLICY,embodiments:rows,population_status:v.population_status,agentx_population_assignment:v.agentx_population_assignment,portal_policy:v.portal_policy,execution_authority:false,physical_action_authority:false};
}

/** Choose a unique nearby unblocked visual spawn; never create or move an actual agent. */
export function allocateWorldSpawns(preferred: readonly GridCell[], blocked: ReadonlySet<number>, reserved: readonly GridCell[]): (GridCell|null)[] {
  const used=new Set(reserved.filter(regionValid).map(regionKey));
  return preferred.map(origin=>{
    if(!regionValid(origin))return null;
    for(let radius=0;radius<=12;radius++){
      for(let dz=-radius;dz<=radius;dz++)for(let dx=-radius;dx<=radius;dx++){
        if(Math.abs(dx)+Math.abs(dz)!==radius)continue;
        const c={x:origin.x+dx,z:origin.z+dz};
        if(!regionValid(c))continue;
        const key=regionKey(c);
        if(blocked.has(key)||used.has(key)||Math.abs(regionHeight(c.x,c.z)-regionHeight(origin.x,origin.z))>.9)continue;
        used.add(key);return c;
      }
    }
    return null;
  });
}

/** Bounded local visual wildlife; no citizen identity, persistence or real taxa claims. */
export type WildlifeMotion={id:number;x:number;z:number;homeX:number;homeZ:number;yaw:number;phase:number;age:number;speed:number;grazing:boolean};
export function createWildlifeCohort(blocked:ReadonlySet<number>,reserved:readonly GridCell[]=[]):WildlifeMotion[]{
 const preferred=Array.from({length:12},(_,i)=>({x:-27+(i%4)*3,z:-5+Math.floor(i/4)*4}));
 return allocateWorldSpawns(preferred,blocked,reserved).flatMap((c,i)=>{if(!c)return [];const [x,,z]=regionPosition(c);return [{id:i,x,z,homeX:x,homeZ:z,yaw:i*.61,phase:i*.5,age:i*1.7,speed:0,grazing:false}];});
}
export function advanceWildlife(a:WildlifeMotion,dt:number,blocked:ReadonlySet<number>,actors:ReadonlyMap<string,ActorGroundPoint>):void{
 if(!Number.isFinite(dt)||dt<=0)return;dt=Math.min(.1,dt);a.age+=dt;
 const cycle=(a.age+a.id*1.31)%17;a.grazing=cycle>=11;a.speed=0;
 if(a.grazing)return;
 const interval=Math.floor((a.age+a.id*1.31)/17),angle=a.id*2.399+interval*1.17+Math.sin(a.age*.13)*.48;
 const goal={x:a.homeX+Math.cos(angle)*2.8,z:a.homeZ+Math.sin(angle)*2.8};
 const next=crowdSteer(a,goal,(.58+(a.id%3)*.10)*dt,actors,blocked,a.id%2?1:-1);
 const distance=Math.hypot(next.x-a.x,next.z-a.z);
 if(distance<1e-8||!actorGroundStepClear(a,next.x,next.z,actors.values(),.60))return;
 const yaw=Math.atan2(next.x-a.x,next.z-a.z),diff=Math.atan2(Math.sin(yaw-a.yaw),Math.cos(yaw-a.yaw));
 a.yaw+=diff*Math.min(1,dt*9);a.x=next.x;a.z=next.z;a.speed=distance/dt;
 a.phase=(a.phase+distance*2*Math.PI/.52)%(2*Math.PI);
}
export function wildlifeGait(a:WildlifeMotion,leg:number){
 if(a.speed<=0)return {hip:0,knee:0,lift:0};
 const p=a.phase+((leg===0||leg===3)?0:Math.PI),strength=Math.min(1,a.speed/.58),swing=Math.sin(p)*strength;
 return {hip:swing*.55,knee:Math.max(0,Math.cos(p))*strength*.72,lift:Math.max(0,Math.cos(p))*strength*.055};
}

/** S12 simulation-only intent policy. Identity remains with the existing academy.
 * The controller chooses goals, not a prescribed sequence of waypoints. */
export const WORLD_GOAL_KINDS=['work','social','market','travel','rest','research'] as const;
export type WorldGoalKind=typeof WORLD_GOAL_KINDS[number];
export type WorldNeed='livelihood'|'social'|'supplies'|'curiosity'|'fatigue';
export type WorldAutonomyProfile={schema:'SMWORLD_AUTONOMY_POLICY_V1';active_population_ceiling:number|null;exploration_probability:number;outcome_learning_rate:number;max_goal_history:number;max_site_memory:number;minimum_think_seconds:number;maximum_replan_attempts:number;evidence_minimum_trials:number;default_autonomous:true;goal_catalog:{id:WorldGoalKind;description:string;need:WorldNeed;weight:number}[];theme_transfer:{theme:string;domain:string;status:string;limitation:string}[];execution_authority:false;physical_action_authority:false};
const localGoals:WorldAutonomyProfile['goal_catalog']=[
 {id:'work',description:'Livelihood and practice',need:'livelihood',weight:1.1},
 {id:'social',description:'Social contact',need:'social',weight:1},
 {id:'market',description:'Supplies and trade',need:'supplies',weight:.9},
 {id:'travel',description:'Explore unfamiliar terrain',need:'curiosity',weight:.9},
 {id:'rest',description:'Recover from fatigue',need:'fatigue',weight:1.15},
 {id:'research',description:'Investigate a research site',need:'curiosity',weight:.85},
];
export const localWorldPolicy:WorldAutonomyProfile={schema:'SMWORLD_AUTONOMY_POLICY_V1',active_population_ceiling:null,exploration_probability:.18,outcome_learning_rate:.22,max_goal_history:12,max_site_memory:64,minimum_think_seconds:.75,maximum_replan_attempts:5,evidence_minimum_trials:3,default_autonomous:true,goal_catalog:localGoals,theme_transfer:[],execution_authority:false,physical_action_authority:false};
export function readWorldAutonomy(value:unknown):WorldAutonomyProfile|null {
 if(!value||typeof value!=='object')return null;
 const p=value as Partial<WorldAutonomyProfile>,range=(n:unknown,min:number,max:number,integer=false)=>typeof n==='number'&&Number.isFinite(n)&&n>=min&&n<=max&&(!integer||Number.isInteger(n));
 if(p.schema!=='SMWORLD_AUTONOMY_POLICY_V1'||p.execution_authority!==false||p.physical_action_authority!==false||p.default_autonomous!==true||!(p.active_population_ceiling===null||range(p.active_population_ceiling,1,1e9,true))||!range(p.exploration_probability,.001,.5)||!range(p.outcome_learning_rate,.001,.5)||!range(p.max_goal_history,1,12,true)||!range(p.max_site_memory,6,64,true)||!range(p.minimum_think_seconds,.25,10)||!range(p.maximum_replan_attempts,1,5,true)||!range(p.evidence_minimum_trials,3,64,true)||!Array.isArray(p.goal_catalog)||p.goal_catalog.length!==6)return null;
 const goals:WorldAutonomyProfile['goal_catalog']=[];
 for(const expected of localGoals){const g=p.goal_catalog.find(v=>v?.id===expected.id);if(!g||g.need!==expected.need||!range(g.weight,.1,3)||typeof g.description!=='string'||g.description.length>160)return null;goals.push({id:g.id,description:g.description,need:g.need,weight:g.weight});}
 const themes=Array.isArray(p.theme_transfer)?p.theme_transfer.slice(0,9).filter(v=>v&&[v.theme,v.domain,v.status,v.limitation].every(t=>typeof t==='string'&&t.length<=300)).map(v=>({...v})):[];
 return {schema:'SMWORLD_AUTONOMY_POLICY_V1',active_population_ceiling:p.active_population_ceiling??null,exploration_probability:p.exploration_probability!,outcome_learning_rate:p.outcome_learning_rate!,max_goal_history:p.max_goal_history!,max_site_memory:p.max_site_memory!,minimum_think_seconds:p.minimum_think_seconds!,maximum_replan_attempts:p.maximum_replan_attempts!,evidence_minimum_trials:p.evidence_minimum_trials!,default_autonomous:true,goal_catalog:goals,theme_transfer:themes,execution_authority:false,physical_action_authority:false};
}
export type WorldIntentCandidate={key:string;kind:WorldGoalKind;cell:GridCell;label:string;dwell:number;context:number;citizen?:number;generation?:number};
export type WorldIntentDecision=WorldIntentCandidate&{reason:string;utility:number};
const clamp01=(v:number)=>Math.max(0,Math.min(1,Number.isFinite(v)?v:0));
/** Per-agent bounded local learning; no LLM, storage, identity mutation or host I/O.
 * Outcome means actual local feedback, never a claim of real-world skill. */
export class WorldIntentMind {
 private seed:number; private policy:WorldAutonomyProfile;
 private readonly needs:Record<WorldNeed,number>;
 private readonly values=new Map<WorldGoalKind,{mean:number;count:number}>();
 private readonly sites=new Map<string,{mean:number;count:number}>();
 private recent:string[]=[]; private pending:WorldIntentDecision|null=null;
 private decisions=0;private completed=0;private failed=0;private explored=0;
 private lastReason='Considering surroundings';
 private outcomeSink?:()=>void;
 setOutcomeSink(sink?:()=>void){this.outcomeSink=sink;}
 /** Fixed-size quantized learning summary: bounded preference evidence, no pending route. */
 checkpoint(){const byte=(n:number)=>Math.round(clamp01(n)*255);return {seed:this.seed,needs:(['livelihood','social','supplies','curiosity','fatigue'] as const).map(k=>byte(this.needs[k])),means:WORLD_GOAL_KINDS.map(k=>byte(this.values.get(k)?.mean??.5)),visits:WORLD_GOAL_KINDS.map(k=>this.values.get(k)?.count??0),counts:[this.decisions,this.completed,this.failed,this.explored]};}
 restore(record:unknown):boolean{if(!record||typeof record!=='object')return false;const r=record as ReturnType<WorldIntentMind['checkpoint']>,valid=(a:unknown,n:number,max:number):a is number[]=>Array.isArray(a)&&a.length===n&&a.every(x=>Number.isInteger(x)&&x>=0&&x<=max);
  if(!Number.isInteger(r.seed)||r.seed<0||r.seed>0xffffffff||!valid(r.needs,5,255)||!valid(r.means,6,255)||!valid(r.visits,6,64)||!valid(r.counts,4,1e9)||r.counts[1]+r.counts[2]>r.counts[0]||r.counts[3]>r.counts[0])return false;
  this.seed=r.seed;(['livelihood','social','supplies','curiosity','fatigue'] as const).forEach((k,i)=>this.needs[k]=r.needs[i]/255);this.values.clear();WORLD_GOAL_KINDS.forEach((k,i)=>{if(r.visits[i])this.values.set(k,{mean:r.means[i]/255,count:r.visits[i]});});this.sites.clear();this.recent=[];this.pending=null;[this.decisions,this.completed,this.failed,this.explored]=r.counts;this.lastReason='Restored bounded local outcome history';return true;}

 constructor(id:number,generation=0,policy=localWorldPolicy){this.seed=(Math.imul(id+1,0x9e3779b9)^Math.imul(generation+1,0x85ebca6b))>>>0;this.policy=policy;this.needs={livelihood:.3+this.random()*.4,social:.25+this.random()*.5,supplies:.2+this.random()*.4,curiosity:.4+this.random()*.4,fatigue:.08+this.random()*.22};}
 configure(policy:WorldAutonomyProfile){this.policy=policy;this.recent=this.recent.slice(-policy.max_goal_history);while(this.sites.size>policy.max_site_memory)this.sites.delete(this.sites.keys().next().value!);}
 random(){this.seed=(this.seed+0x6d2b79f5)>>>0;let t=this.seed;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;}
 advance(seconds:number){const t=Math.max(0,Math.min(120,Number.isFinite(seconds)?seconds:0));this.needs.livelihood=clamp01(this.needs.livelihood+t*.005);this.needs.social=clamp01(this.needs.social+t*.009);this.needs.supplies=clamp01(this.needs.supplies+t*.006);this.needs.curiosity=clamp01(this.needs.curiosity+t*.008);this.needs.fatigue=clamp01(this.needs.fatigue+t*.006);}
 choose(candidates:readonly WorldIntentCandidate[],at:GridCell):WorldIntentDecision|undefined{
  // One pending choice is evaluated once. Incomplete attempts are explicitly failed.
  if(this.pending)this.finish(false);
  const ranked=candidates.slice(0,32).filter(c=>regionValid(c.cell)&&this.policy.goal_catalog.some(g=>g.id===c.kind)&&Number.isFinite(c.context)).map(c=>{
   const g=this.policy.goal_catalog.find(v=>v.id===c.kind)!,v=this.values.get(c.kind),site=this.sites.get(c.key);
   const need=this.needs[g.need],distance=Math.hypot(c.cell.x-at.x,c.cell.z-at.z);
   const memory=(v?.mean??.5)*.55+(site?.mean??.5)*.35,novelty=1/(1+(site?.count??0));
   const repeat=this.recent.slice(-2).includes(c.key)?.55:0;
   const fatiguePenalty=c.kind!=='rest'?this.needs.fatigue*.45:0;
   const utility=g.weight*(.3+need*1.6)+Math.max(-1,Math.min(1,c.context))+memory+novelty*.3-repeat-fatiguePenalty-(c.kind==='travel'||c.kind==='research'?Math.min(.35,distance*.008):Math.min(.65,distance*.018));
   return {...c,utility,reason:`${g.description} · ${g.need} ${Math.round(need*100)}% · ${site?.count??0} prior attempts`};
  }).sort((a,b)=>b.utility-a.utility||a.key.localeCompare(b.key));
  if(!ranked.length){this.lastReason='No accessible goal; reconsidering';return;}
  const explore=this.random()<this.policy.exploration_probability&&this.needs.fatigue<.85;
  const picked=explore?ranked[Math.floor(this.random()*Math.min(5,ranked.length))]:ranked[0];
  if(explore)this.explored=Math.min(1e9,this.explored+1);
  this.pending={...picked,reason:(explore?'Exploring an alternative · ':'')+picked.reason};this.lastReason=this.pending.reason;this.decisions=Math.min(1e9,this.decisions+1);return {...this.pending};
 }
 finish(success:boolean){const p=this.pending;if(!p)return;this.pending=null;
  const update=(old?:{mean:number;count:number})=>({mean:clamp01((old?.mean??.5)+this.policy.outcome_learning_rate*(Number(success)-(old?.mean??.5))),count:Math.min(64,(old?.count??0)+1)});
  this.values.set(p.kind,update(this.values.get(p.kind)));const previous=this.sites.get(p.key);this.sites.delete(p.key);this.sites.set(p.key,update(previous));while(this.sites.size>this.policy.max_site_memory)this.sites.delete(this.sites.keys().next().value!);
  this.recent=[...this.recent,p.key].slice(-this.policy.max_goal_history);
  if(success){this.completed=Math.min(1e9,this.completed+1);const g=this.policy.goal_catalog.find(v=>v.id===p.kind)!;this.needs[g.need]=clamp01(this.needs[g.need]-(p.kind==='rest'?.8:.6));}
  else this.failed=Math.min(1e9,this.failed+1);
  this.outcomeSink?.();
 }
 snapshot(){return {decisions:this.decisions,completed:this.completed,failed:this.failed,explored:this.explored,active:this.pending?.kind??null,reason:this.lastReason,needs:{...this.needs},memoryEntries:this.sites.size};}
}
export type WorldLocalEconomy={food:number;goods:number;wealth:number;knowledge:number;health:number;tools?:number;wood?:number;security?:number};
function exploreCells(mind:WorldIntentMind,at:GridCell,blocked:ReadonlySet<number>,radius:number):WorldIntentCandidate[]{const out:WorldIntentCandidate[]=[];for(let i=0;i<6;i++){const c={x:at.x+Math.floor(mind.random()*(radius*2+1))-radius,z:at.z+Math.floor(mind.random()*(radius*2+1))-radius};if(!regionValid(c)||blocked.has(regionKey(c))||Math.hypot(c.x-at.x,c.z-at.z)<2)continue;out.push({key:`explore:${inLegacyRegion(c.x,c.z)?(c.z+30)*84+c.x+30:6720+regionKey(c)}`,kind:'travel',cell:c,label:'Explore '+regionSiteNear(c).name+' surroundings',dwell:3+mind.random()*5,context:.1});}return out;}
export function decideCitizenActivity(a:CivilizationSnapshot['citizens'][number],mind:WorldIntentMind,at:GridCell,home:GridCell,blocked:ReadonlySet<number>,neighbors:ReadonlyMap<number,GridCell>,economy?:WorldLocalEconomy,peerContext?:(id:number)=>{generation:number;affinity:number}|undefined,personalQuest?:{phase:number;lastSite:number},leisure:readonly {cell:GridCell;kind:string;zone:number}[]=[]):WorldIntentDecision|undefined{
 const local=a.homeZone&&a.homeZone!==5?WORLD_ZONES[a.homeZone-1]:undefined;const work=local?.cell??citizenDestination(a),market=REGION_SITES.find(s=>s.id==='market')!,research=REGION_SITES.find(s=>s.id==='research')!;
 const choices:WorldIntentCandidate[]=[
  {key:`work:${a.work}`,kind:'work',cell:work,label:WORLD_WORK_LABELS[a.work]||'Work',dwell:4+mind.random()*6,context:(a.skill??0)/180+(economy&&economy.food<32&&[0,7,8,9].includes(a.work)?.65:0)},
  {key:'market',kind:'market',cell:local?.cell??market.cell,label:'Inspect local market',dwell:3+mind.random()*4,context:(a.wallet??0)>0?.25:-.1},
  {key:'rest',kind:'rest',cell:home,label:'Rest near home',dwell:5+mind.random()*7,context:0},
  {key:'research',kind:'research',cell:research.cell,label:'Investigate research station',dwell:4+mind.random()*5,context:a.work===3?.98:(a.courseRounds?.reduce((n,r)=>n+r,0)??0)>0?.45:.22},
 ];
 const people=[...neighbors.entries()].filter(([id,c])=>id!==a.id&&Math.hypot(c.x-at.x,c.z-at.z)<=12).sort((x,y)=>Math.hypot(x[1].x-at.x,x[1].z-at.z)-Math.hypot(y[1].x-at.x,y[1].z-at.z)).slice(0,3);
 for(const [id,c] of people){const peer=peerContext?.(id);choices.push({key:`social:${id}:${peer?.generation??0}`,kind:'social',cell:c,label:`Approach citizen ${id+1}`,dwell:5+mind.random()*7,context:.35+Math.min(.3,Math.max(0,peer?.affinity??0)*.3),citizen:id,generation:peer?.generation});}
 // Regional excursions have real destinations and still require the existing collision-safe planner.
 const outside=REGION_SITES.filter(s=>!regionTown(s.cell)&&!blocked.has(regionKey(s.cell))&&Math.hypot(s.cell.x-at.x,s.cell.z-at.z)>=5);
 const matching:Record<number,string>={0:'farm',1:'forest',7:'forest',8:'forest',9:'lake',11:'east'};
 for(const s of outside){const regional= WORLD_ZONES.find(z=>`zone-${z.key}`===s.id),preferred=matching[a.work]===s.id||!!regional&&(regional.roles as readonly number[]).includes(a.work),facility=REGIONAL_FACILITIES.find(f=>f.id===s.id),qualified=!!facility&&(facility.roles as readonly number[]).includes(a.work);choices.push({key:`regional:${s.id}`,kind:qualified?'work':'travel',cell:s.cell,label:qualified?facility!.activity+' · '+s.name:`${preferred?'Explore occupational resources at':'Visit'} ${s.name}`,dwell:qualified?6+mind.random()*6:5+mind.random()*7,context:qualified?1.12:preferred?.94:.48});}
 // Nearby qualified work is also possible; no minimum travel distance for a returning worker.
 for(const facility of REGIONAL_FACILITIES){const site=REGION_SITES.find(s=>s.id===facility.id)!;if((facility.roles as readonly number[]).includes(a.work)&&Math.hypot(site.cell.x-at.x,site.cell.z-at.z)<5)choices.push({key:`regional:${site.id}`,kind:'work',cell:site.cell,label:facility.activity+' · '+site.name,dwell:6+mind.random()*6,context:.65});}
 for(const venue of leisure.filter(v=>v.zone===(a.homeZone??5)&&isWorldLeisure(v.kind)).slice(0,15)){
  const cell=[{x:venue.cell.x+1,z:venue.cell.z},{x:venue.cell.x-1,z:venue.cell.z},{x:venue.cell.x,z:venue.cell.z+1},{x:venue.cell.x,z:venue.cell.z-1}].find(c=>regionValid(c)&&!blocked.has(regionKey(c))&&regionRoad(c));
  if(cell)choices.push({key:'leisure:'+regionKey(venue.cell),kind:'travel',cell,label:'Visit '+worldLeisureName(venue.kind),dwell:10+mind.random()*18,context:.65});
 }
 choices.push(...exploreCells(mind,at,blocked,16));
 // A personal quest is a bounded preference, not a forced itinerary; needs,
 // available destinations, evidence and collision-safe route still govern.
 if(personalQuest)for(const choice of choices){const siteIndex=REGION_SITES.findIndex(s=>s.cell.x===choice.cell.x&&s.cell.z===choice.cell.z);const eligible=personalQuest.phase===0?siteIndex>=0&&siteIndex!==personalQuest.lastSite&&['travel','market','research'].includes(choice.kind):personalQuest.phase===1?choice.kind==='research'||choice.kind==='work'&&REGIONAL_FACILITIES.some(f=>f.id===REGION_SITES[siteIndex]?.id&&(f.roles as readonly number[]).includes(a.work)):choice.kind==='social';if(eligible)choice.context=Math.min(1.75,(choice.context??0)+.55);}
 // Census cognition creates a preference, never a forced path or teleport.
 for(const choice of choices){const goal=a.cognitiveGoal;const matches=goal===1?choice.kind==='market':goal===2?choice.kind==='rest'||choice.key==='regional:clinic':goal===3?choice.kind==='research':goal===4?choice.kind==='social':goal===5?choice.key.startsWith('leisure:'):goal===6?choice.kind==='research'||choice.kind==='work':goal===7||goal===8?choice.kind==='research':false;if(matches){choice.context=Math.min(1.75,(choice.context??0)+(goal===4&&choice.citizen===a.cognitivePeer?1.1:.75));choice.dwell=Math.min(45,choice.dwell+8);}}
 return mind.choose(choices.filter(c=>regionValid(c.cell)&&!blocked.has(regionKey(c.cell))),at);
}
export function decideAvatarActivity(p:RegionalPresence,mind:WorldIntentMind,health:number,blocked:ReadonlySet<number>,canRide:boolean,neighbors:readonly {id:number;generation:number;cell:GridCell;affinity?:number}[],questTargets:readonly string[]=[]):AvatarActivityPlan|undefined{
 const choices:WorldIntentCandidate[]=REGION_SITES.filter(s=>!blocked.has(regionKey(s.cell))).map(s=>({key:`site:${s.id}`,kind:s.kind==='market'?'market':s.kind==='research'?'research':s.kind==='clinic'||s.kind==='town'&&s.id==='home'?'rest':'travel',cell:s.cell,label:s.name,dwell:4+mind.random()*8,context:questTargets.includes(s.id)?1:s.kind==='clinic'&&health<75?.9:s.kind==='research'?.25:0}));
 for(const a of neighbors.slice(0,4))choices.push({key:`social:${a.id}:${a.generation}`,kind:'social',cell:a.cell,label:`Meet citizen ${a.id+1}`,dwell:4+mind.random()*4,context:.45+Math.min(.3,Math.max(0,a.affinity??0)*.3),citizen:a.id,generation:a.generation});
 choices.push(...exploreCells(mind,p.cell,blocked,10));const chosen=mind.choose(choices.filter(c=>Math.hypot(c.cell.x-p.cell.x,c.cell.z-p.cell.z)>1||c.kind==='rest'),p.cell);if(!chosen)return;
 const original=REGION_SITES.find(s=>s.id===chosen.key.replace(/^site:/,'')),site=original??{id:chosen.key,name:chosen.label,kind:'town' as const,cell:chosen.cell};
 const distance=Math.hypot(chosen.cell.x-p.cell.x,chosen.cell.z-p.cell.z);
 return {site,flight:chosen.kind!=='social'&&canRide&&distance>=12&&mind.random()<(distance>=30?.75:.42),dwell:chosen.dwell,citizen:chosen.citizen,generation:chosen.generation,reason:chosen.reason};
}

/** Bounded procedural architectural design. No new plot, structural certification or resource creation. */
export type WorldBuildingStyle={id:string;minimum_era:number;minimum_floors:number;maximum_floors:number;roof:string};
export type WorldConstructionProfile={schema:'SMWORLD_CONSTRUCTION_V1';plot_width:number;maximum_footprint:number;maximum_floors:number;maximum_parts_per_plot:number;styles:WorldBuildingStyle[];execution_authority:false;physical_action_authority:false};
export const localWorldConstruction:WorldConstructionProfile={schema:'SMWORLD_CONSTRUCTION_V1',plot_width:1.2,maximum_footprint:1.08,maximum_floors:7,maximum_parts_per_plot:64,styles:[
 {id:'courtyard',minimum_era:2,minimum_floors:2,maximum_floors:4,roof:'flat'},
 {id:'terrace',minimum_era:3,minimum_floors:2,maximum_floors:6,roof:'stepped'},
 {id:'arcade',minimum_era:2,minimum_floors:1,maximum_floors:3,roof:'canopy'},
 {id:'vertical',minimum_era:4,minimum_floors:3,maximum_floors:7,roof:'spine'},
 {id:'solar',minimum_era:4,minimum_floors:2,maximum_floors:5,roof:'solar'},
 {id:'civic',minimum_era:2,minimum_floors:1,maximum_floors:3,roof:'civic'},
],execution_authority:false,physical_action_authority:false};
export function readWorldConstruction(value:unknown):WorldConstructionProfile|null {
 if(!value||typeof value!=='object')return null;
 const p=value as Partial<WorldConstructionProfile>,bound=(v:unknown,lo:number,hi:number,integer=false)=>typeof v==='number'&&Number.isFinite(v)&&v>=lo&&v<=hi&&(!integer||Number.isInteger(v));
 if(p.schema!=='SMWORLD_CONSTRUCTION_V1'||p.execution_authority!==false||p.physical_action_authority!==false||p.plot_width!==WORLD_CELL||!bound(p.maximum_footprint,.9,1.08)||!bound(p.maximum_floors,3,7,true)||!bound(p.maximum_parts_per_plot,48,64,true)||!Array.isArray(p.styles)||p.styles.length!==6)return null;
 const styles:WorldBuildingStyle[]=[];
 for(const expected of localWorldConstruction.styles){const st=p.styles.find(x=>x?.id===expected.id);if(!st||st.roof!==expected.roof||!bound(st.minimum_era,2,5,true)||!bound(st.minimum_floors,1,p.maximum_floors!,true)||!bound(st.maximum_floors,st.minimum_floors,7,true))return null;styles.push({...st,maximum_floors:Math.min(st.maximum_floors,p.maximum_floors!)});}
 return {schema:p.schema,plot_width:p.plot_width,maximum_footprint:p.maximum_footprint!,maximum_floors:p.maximum_floors!,maximum_parts_per_plot:p.maximum_parts_per_plot!,styles,execution_authority:false,physical_action_authority:false};
}
export type WorldBuildingDesign={style:string;roof:string;kind:string;floors:number;width:number;depth:number;floorHeight:number;wall:string;window:string;trim:string;variant:number};
/** Seeded candidate selection based on plot, use and existing development era.
 * Stable across frame/tick changes; the city grows when the civilization creates plots. */
export function designWorldBuilding(cell:GridCell,faction:number,era:number,kind='house',policy=localWorldConstruction):WorldBuildingDesign {
 if(!regionValid(cell)||!Number.isInteger(faction)||faction<0||faction>2||!Number.isInteger(era)||era<2||era>5)throw new RangeError('Invalid building plot');
 const h=(Math.imul(cell.x+4096,73856093)^Math.imul(cell.z+4096,19349663)^Math.imul(faction+1,83492791))>>>0;
 const variant=h%6,publicUse=kind==='market'||kind==='clinic'||kind==='observatory'||isWorldLeisure(kind),industrial=['workshop','warehouse','fishery'].includes(kind),rural=!regionTown(cell);
 const eligible=policy.styles.filter(x=>x.minimum_era<=era&&(publicUse?x.id==='arcade'||x.id==='civic':x.id!=='civic'));
 const styles=eligible.length?eligible:localWorldConstruction.styles.filter(x=>x.minimum_era===2&&x.id==='courtyard');
 const style=styles[(h>>>3)%styles.length];
 const max=Math.min(policy.maximum_floors,style.maximum_floors,publicUse?3:era===2?3:era===3?4:7);
 const min=Math.min(max,style.minimum_floors);
 const floors=industrial?1:rural?Math.min(kind==='observatory'?3:2,min+(h>>>8)%(max-min+1)):min+(h>>>8)%(max-min+1);
 const wall=['#667985','#a39784','#596e66','#847567','#8897a0','#566775'][variant];
 const window=['#37657c','#58849a','#306879','#51798b','#547d92','#35546c'][variant];
 return {style:industrial?'arcade':style.id,roof:industrial?'solar':kind==='observatory'?'spine':style.roof,kind,floors,width:Math.min(policy.maximum_footprint-.12,.82+(h%3)*.035),depth:Math.min(policy.maximum_footprint-.12,.82+((h>>>6)%3)*.035),floorHeight:industrial?.92:era>=4?.65:.59,wall:industrial?'#9d8d72':rural&&kind==='house'?'#a68c70':wall,window,trim:publicUse?'#c3bda9':'#a4b4b9',variant};
}

/** S23 local quest progression. An observation journal, never an execution or economic authority. */
export const WORLD_QUEST_POLICY = Object.freeze({schema:'SMWORLD_QUESTS_V1',active_limit:5,history_limit:64,actor_limit:null,renew_seconds:5,scope:'session_local_simulation',economic_mutation:false,execution_authority:false,physical_action_authority:false} as const);
export type WorldQuestPolicy=typeof WORLD_QUEST_POLICY;
export type QuestLane='expedition'|'survey'|'occupation'|'research'|'community';
export type QuestWeather='clear'|'cloudy'|'rain'|'storm';
export type QuestEvidence={kind:'arrival'|'visit'|'work'|'research'|'meeting';actor:number;generation:number;site?:string;peer?:number;peerGeneration?:number;tick:number;second:number;metric?:'food'|'water'|'power'};
export type QuestContext={tick:number;second:number;weather:QuestWeather;pressure:'food'|'water'|'power'|'none';roster:readonly {id:number;generation?:number;work:number}[]};
export type WorldQuest={id:string;lane:QuestLane;chapter:number;title:string;description:string;sites:string[];progress:number;target:number;done:boolean;xp:number;started:number;finished:number|null;contributors:number;nextSite:string|null};
type QuestInternal=WorldQuest&{seen:Set<string>;actors:Set<string>;lastSite:string|null};
export type WorldChronicle={sequence:number;tick:number;second:number;kind:'quest'|'weather'|'resource';text:string};
const QUEST_LANES:readonly QuestLane[]=['expedition','survey','occupation','research','community'];
const questInteger=(n:number,max=1e9)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
const questSite=(id:string|undefined)=>REGION_SITES.find(s=>s.id===id);
const questActorKey=(id:number,generation:number)=>`${id}:${generation}`;
export class WorldQuestJournal {
 private active=new Map<QuestLane,QuestInternal>();private history:WorldChronicle[]=[];private seq=0;private total=0;private xp=0;private chapters=0;
 private roster=new Map<number,{generation:number;work:number}>();private lastEvidence=new Map<string,number>();private contribution=new Map<number,{generation:number;points:number}>();private lastWeather:QuestWeather|undefined;private lastPressure:QuestContext['pressure']|undefined;private context:QuestContext|undefined;
 private siteVisits=new Map<string,number>();private siteWork=new Map<string,number>();private latestSecond=-1;
 private log(kind:WorldChronicle['kind'],text:string,tick:number,second:number){this.history.push({sequence:++this.seq,tick,second,kind,text});if(this.history.length>WORLD_QUEST_POLICY.history_limit)this.history.shift();}
 private make(lane:QuestLane,prior:QuestInternal|undefined,c:QuestContext):QuestInternal {
  const chapter=(prior?.chapter??0)+1;let sites:string[]=[],title='',description='',target=3;
  const remote=REGION_SITES.filter(s=>!regionTown(s.cell));
  const least=(a:RegionSite,b:RegionSite)=>((this.siteVisits.get(a.id)??0)-(this.siteVisits.get(b.id)??0))||a.id.localeCompare(b.id);
  if(lane==='expedition'){sites=[...remote].sort(least).sort((a,b)=>Number(prior?.sites.includes(a.id)??false)-Number(prior?.sites.includes(b.id)??false)).slice(0,3).map(s=>s.id);title='AgentX expedition';description='Reach three distinct regional destinations. Travel or autonomous exploration counts.';target=sites.length;}
  if(lane==='survey'){sites=remote.map(s=>s.id);title='Regional citizen survey';description='Citizens must complete visits at four distinct regional locations.';target=4;}
  if(lane==='occupation'){
   const preferred=c.pressure==='food'?['depot','fishery']:c.pressure==='water'?['civic','observatory']:c.pressure==='power'?['industry','observatory']:[];
   const facilities=REGIONAL_FACILITIES.filter(f=>[...this.roster.values()].some(r=>(f.roles as readonly number[]).includes(r.work))).sort((a,b)=>Number(a.id===prior?.lastSite)-Number(b.id===prior?.lastSite)||Number(preferred.includes(b.id))-Number(preferred.includes(a.id))||(this.siteWork.get(a.id)??0)-(this.siteWork.get(b.id)??0)||a.id.localeCompare(b.id));
   // No eligible worker: keep the objective dormant until a roster can support it.
   sites=facilities.slice(0,1).map(s=>s.id);title=sites.length?`${questSite(sites[0])!.name} service contract`:'Regional service contract';description=sites.length?`Complete three role-qualified occupational tasks at this facility. ${c.pressure==='none'?'Routine service.':`Observed ${c.pressure} pressure motivates this survey, not a guaranteed remedy.`}`:'Waiting for an eligible occupation in the current roster.';target=3;
  }
  if(lane==='research'){sites=['research'];title='Computational research';description='Complete three verified guest-computer calculations from actual resource observations.';target=3;}
  if(lane==='community'){title='Community connections';description='Record four distinct citizen-to-citizen meetings, not invented dialogue.';target=4;}
  const xp=target*10;return {id:`${lane}-${chapter}`,lane,chapter,title,description,sites,progress:0,target,done:false,xp,started:c.second,finished:null,contributors:0,nextSite:lane==='expedition'?sites[0]??null:null,seen:new Set(),actors:new Set(),lastSite:sites[0]??null};
 }
 observe(c:QuestContext):boolean{
  if(!questInteger(c.tick)||!questInteger(c.second)||c.second<this.latestSecond||this.context!==undefined&&c.tick<this.context.tick||!['clear','cloudy','rain','storm'].includes(c.weather)||!['none','food','water','power'].includes(c.pressure)||!Array.isArray(c.roster))return false;
  const next=new Map<number,{generation:number;work:number}>();for(const a of c.roster){if(!isCitizenId(a.id)||!questInteger(a.generation??0)||!questInteger(a.work,11)||next.has(a.id))return false;const old=this.roster.get(a.id);if(old&&(a.generation??0)<old.generation)return false;next.set(a.id,{generation:a.generation??0,work:a.work});}
  for(const [id,prior] of this.roster)if(next.get(id)?.generation!==prior.generation){this.contribution.delete(id);for(const k of this.lastEvidence.keys())if(k.startsWith(`${id}:`))this.lastEvidence.delete(k);}
  this.roster=next;this.latestSecond=c.second;this.context={...c,roster:[]};
  if(this.lastWeather!==c.weather){this.lastWeather=c.weather;this.log('weather',`Observed synthetic weather: ${c.weather}`,c.tick,c.second);}
  if(this.lastPressure!==c.pressure){this.lastPressure=c.pressure;this.log('resource',c.pressure==='none'?'No modeled service shortage selected':`Modeled ${c.pressure} pressure observed`,c.tick,c.second);}
  for(const lane of QUEST_LANES){const q=this.active.get(lane);const dormant=lane==='occupation'&&q&&!q.sites.length;const invalid=lane==='occupation'&&q&&!q.done&&q.sites.length>0&&!REGIONAL_FACILITIES.some(f=>q.sites.includes(f.id)&&[...next.values()].some(a=>(f.roles as readonly number[]).includes(a.work)));
   if(!q||q.done&&c.second-(q.finished??c.second)>=WORLD_QUEST_POLICY.renew_seconds||dormant||invalid){const replacement=this.make(lane,q,c);if(dormant&&!replacement.sites.length)continue;if(invalid)this.log('quest',`${q.title}: reassigned because the eligible roster changed`,c.tick,c.second);this.active.set(lane,replacement);}}
  return true;
 }
 record(e:QuestEvidence):boolean {
  const c=this.context;if(!c||!questInteger(e.tick)||!questInteger(e.second)||e.second<c.second||e.second>c.second+2||e.tick<c.tick||!questInteger(e.generation)||!(e.actor===48||isCitizenId(e.actor))||!['arrival','visit','work','research','meeting'].includes(e.kind))return false;
  const primary=e.actor===48;const actor=this.roster.get(e.actor);if(primary?(e.kind!=='arrival'||e.generation!==0):(!actor||actor.generation!==e.generation||e.kind==='arrival'))return false;
  const site=questSite(e.site);if(e.kind!=='meeting'&&!site)return false;
  if(e.kind==='research'&&(e.site!=='research'||!['food','water','power'].includes(e.metric??'')))return false;
  if(e.kind==='work'&&!REGIONAL_FACILITIES.some(f=>f.id===e.site&&(f.roles as readonly number[]).includes(actor!.work)))return false;
  if(e.kind==='meeting'&&(!isCitizenId(e.peer)||e.peer===e.actor||this.roster.get(e.peer!)?.generation!==e.peerGeneration||!this.roster.has(e.peer!)))return false;
  const lane:QuestLane=e.kind==='arrival'?'expedition':e.kind==='work'?'occupation':e.kind==='research'?'research':e.kind==='meeting'?'community':'survey';
  const pair=e.kind==='meeting'?[questActorKey(e.actor,e.generation),questActorKey(e.peer!,e.peerGeneration!)].sort().join('|'):'';
  const key=`${e.actor}:${e.generation}:${e.kind}:${e.site??pair}`;const old=this.lastEvidence.get(key);if(old!==undefined&&e.second-old<5)return false;
  this.lastEvidence.delete(key);this.lastEvidence.set(key,e.second);while(this.lastEvidence.size>512)this.lastEvidence.delete(this.lastEvidence.keys().next().value!);
  if(site&&(e.kind==='arrival'||e.kind==='visit'||e.kind==='work'))this.siteVisits.set(site.id,Math.min(1e9,(this.siteVisits.get(site.id)??0)+1));
  if(site&&e.kind==='work')this.siteWork.set(site.id,Math.min(1e9,(this.siteWork.get(site.id)??0)+1));
  const apply=(l:QuestLane)=>{const q=this.active.get(l);if(!q||q.done||e.second<q.started)return false;
   if(['expedition','survey','occupation'].includes(l)&&(!site||!q.sites.includes(site.id)))return false;
   const unique=l==='expedition'||l==='survey'?site!.id:l==='community'?pair:`${e.actor}:${e.generation}:${e.second}`;
   if(q.seen.has(unique))return false;q.seen.add(unique);q.actors.add(questActorKey(e.actor,e.generation));if(l==='community')q.actors.add(questActorKey(e.peer!,e.peerGeneration!));q.progress++;q.contributors=q.actors.size;
   if(l==='expedition')q.nextSite=q.sites.find(id=>!q.seen.has(id))??null;
   if(q.progress>=q.target){q.done=true;q.finished=e.second;this.total=Math.min(1e9,this.total+1);this.xp=Math.min(1e9,this.xp+q.xp);this.chapters=Math.max(this.chapters,q.chapter);for(const a of q.actors){const [id,generation]=a.split(':').map(Number);if(id!==48&&this.roster.get(id)?.generation!==generation)continue;const prev=this.contribution.get(id);this.contribution.set(id,{generation,points:Math.min(1e9,(prev?.generation===generation?prev.points:0)+1)});}this.log('quest',`${q.title} · chapter ${q.chapter} complete · ${q.xp} journal XP`,e.tick,e.second);}return true;};
  let accepted=apply(lane);if(e.kind==='work')accepted=apply('survey')||accepted;return accepted;
 }
 expeditionTargets():string[]{const q=this.active.get('expedition');return q&&!q.done?q.sites.filter(id=>!q.seen.has(id)):[];}
 snapshot(){return {quests:QUEST_LANES.flatMap(l=>{const q=this.active.get(l);if(!q)return [];const {seen,actors,lastSite,...row}=q;return [{...row,sites:[...row.sites]}];}),completed:this.total,xp:this.xp,chapter:this.chapters,history:this.history.map(h=>({...h})),contributions:[...this.contribution].map(([id,v])=>({id,...v})).sort((a,b)=>b.points-a.points||a.id-b.id),scope:'session_local_simulation' as const};}
}

/** S23 fictional local council. Elections are computed from current simulated identities;
 * elected offices may publish advisory priorities only, not change funds, law, host or CORE authority. */
export const WORLD_CIVIC_POLICY=Object.freeze({schema:'SMWORLD_CIVIC_V1',term_seconds:60,term_limit:2,history_limit:48,office_count:3,scope:'session_local_advisory',economic_mutation:false,execution_authority:false,physical_action_authority:false} as const);
export type WorldCivicPolicy=typeof WORLD_CIVIC_POLICY;
export type CivicCitizen={id:number;generation?:number;faction:number;work:number;skill?:number};
type CivicPriority='food'|'water'|'power'|'community';
type CivicOffice={faction:number;holder:number|null;generation:number|null;term:number;until:number;eligible:number;votes:number;candidateCount:number;priority:CivicPriority};
type CivicReceipt={second:number;faction:number;term:number;holder:number|null;votes:number;eligible:number;reason:string};
export class WorldCivicCouncil{
 private offices=new Map<number,CivicOffice>();private service=new Map<string,number>();private generations=new Map<number,number>();private history:CivicReceipt[]=[];private last=-1;
 checkpoint():CivicCheckpoint{return {second:Math.max(0,this.last),terms:[...this.service].map(([key,count])=>{const [id,generation]=key.split(':').map(Number);return {id,generation,count};}),offices:[...this.offices.values()].map(o=>({...o})),history:this.history.slice(-12).map(h=>({...h}))};}
 restore(c:CivicCheckpoint):boolean{if(!validCivicCheckpoint(c))return false;this.last=c.second;this.service=new Map(c.terms.map(t=>[questActorKey(t.id,t.generation),t.count]));this.generations=new Map(c.terms.map(t=>[t.id,t.generation]));this.offices=new Map(c.offices.map(o=>[o.faction,{...o}]));this.history=c.history.map(h=>({...h}));return true;}
 observe(second:number,roster:readonly CivicCitizen[],pressure:QuestContext['pressure']):boolean{
  if(!questInteger(second,1e9-60)||second<this.last||!Array.isArray(roster)||!['none','food','water','power'].includes(pressure))return false;
  const ids=new Set<number>();for(const a of roster){if(!isCitizenId(a.id)||ids.has(a.id)||!questInteger(a.generation??0)||!questInteger(a.faction,2)||!questInteger(a.work,11)||!Number.isFinite(a.skill??0)||(a.generation??0)<(this.generations.get(a.id)??0))return false;ids.add(a.id);}
  for(const a of roster){const generation=a.generation??0,prior=this.generations.get(a.id);if(prior!==undefined&&generation>prior)this.service.delete(questActorKey(a.id,prior));this.generations.set(a.id,generation);}
  for(const [id,generation] of this.generations){if(!ids.has(id)){this.service.delete(questActorKey(id,generation));this.generations.delete(id);}}
  this.last=second;const priority:CivicPriority=pressure==='none'?'community':pressure;
  for(let f=0;f<3;f++){const people=roster.filter(a=>a.faction===f).sort((a,b)=>a.id-b.id),old=this.offices.get(f);
   if(old&&second<old.until&&(old.holder===null?!people.some(a=>(this.service.get(questActorKey(a.id,a.generation??0))??0)<WORLD_CIVIC_POLICY.term_limit):people.some(a=>a.id===old.holder&&(a.generation??0)===old.generation))){old.priority=priority;continue;}
   const term=(old?.term??0)+1;const candidates=people.filter(a=>(this.service.get(questActorKey(a.id,a.generation??0))??0)<WORLD_CIVIC_POLICY.term_limit);
   const tally=new Map<number,number>();const relevant=priority==='food'?[0,7,8,9]:priority==='water'?[2,4,10]:priority==='power'?[2,3,6]:[4,10,11];
   // Every current member casts one deterministic simulated ballot for an eligible candidate.
   // Utility combines policy relevance, competency and a stable voter-specific affinity.
   for(const voter of people){let best:CivicCitizen|undefined,score=-Infinity;for(const c of candidates){const value=(relevant.includes(c.work)?20:0)+Math.max(0,Math.min(100,c.skill??0))*.3+(c.work===voter.work?14:0)+(Math.imul(voter.id+3,c.id+17)>>>0)%19;if(value>score){score=value;best=c;}}if(best)tally.set(best.id,(tally.get(best.id)??0)+1);}
   const winner=[...candidates].sort((a,b)=>(tally.get(b.id)??0)-(tally.get(a.id)??0)||a.id-b.id)[0];
   if(winner){const key=questActorKey(winner.id,winner.generation??0);this.service.set(key,(this.service.get(key)??0)+1);}
   const row:CivicOffice={faction:f,holder:winner?.id??null,generation:winner?(winner.generation??0):null,term,until:second+WORLD_CIVIC_POLICY.term_seconds,eligible:people.length,votes:winner?tally.get(winner.id)??0:0,candidateCount:candidates.length,priority};this.offices.set(f,row);
   this.history.push({second,faction:f,term,holder:row.holder,votes:row.votes,eligible:people.length,reason:winner?'Simulated plurality election':people.length?'No term-eligible candidate':'Vacant: no citizens'});if(this.history.length>WORLD_CIVIC_POLICY.history_limit)this.history.shift();
  }return true;
 }
 snapshot(){return {offices:[...this.offices.values()].map(r=>({...r})),history:this.history.map(r=>({...r})),terms:[...this.service].map(([identity,terms])=>({identity,terms})),scope:WORLD_CIVIC_POLICY.scope};}
}
/** Furnished cutaway is an inspectable architectural visualization, not a walkable navmesh. */
export type WorldRoomPart={p:[number,number,number];size:[number,number,number];color:string};
export function designWorldRooms(d:WorldBuildingDesign):WorldRoomPart[]{
 const w=d.width,h=d.depth,parts:WorldRoomPart[]=[];const put=(x:number,y:number,z:number,a:number,b:number,c:number,color:string)=>parts.push({p:[x,y,z],size:[a,b,c],color});
 put(0,.04,0,w,.08,h,'#aa947c');put(0,.36,-h*.46,w,.56,.035,d.wall);put(-w*.47,.36,0,.035,.56,h,d.wall);put(w*.47,.36,0,.035,.56,h,d.wall);
 const residential=d.kind==='house';const industrial=['workshop','warehouse','fishery'].includes(d.kind);
 if(residential){put(0,.21,-h*.15,.025,.30,h*.61,'#ddd0b3');put(-w*.24,.14,-h*.19,w*.34,.12,h*.46,'#755841');put(-w*.24,.22,-h*.19,w*.31,.08,h*.43,'#e0d9be');put(-w*.24,.28,-h*.34,w*.26,.04,h*.12,'#f4efe6');put(w*.24,.21,-h*.30,w*.31,.27,h*.19,'#806d52');put(w*.24,.35,-h*.30,w*.34,.035,h*.22,'#d4c7a6');put(w*.23,.20,h*.16,w*.25,.045,h*.25,'#72513b');for(const x of [.13,.33])put(w*x,.12,h*.16,.035,.16,.035,'#72513b');put(-w*.24,.17,h*.23,w*.28,.20,h*.22,'#49747a');put(-w*.37,.27,h*.23,w*.07,.20,h*.22,'#31515b');put(w*.24,.39,-h*.30,w*.23,.025,h*.12,'#899c9d');put(w*.25,.15,h*.38,w*.14,.17,h*.09,'#8b6848');put(0,.086,h*.17,w*.34,.012,h*.28,'#a86e5b');}
 else {for(const x of [-.25,.25]){put(w*x,.19,-h*.23,w*.35,.22,h*.22,industrial?'#7c848a':'#947b61');put(w*x,.31,-h*.23,w*.36,.035,h*.24,'#c1c8c5');put(w*x,.40,-h*.29,w*.20,.15,.035,d.kind==='clinic'?'#e4f0df':'#294451');}put(0,.13,h*.22,w*.42,.10,h*.25,'#786a58');if(industrial)for(const x of [-.27,.27])put(w*x,.14,h*.22,w*.21,.18,h*.22,'#a58152');}
 return parts;
}

/** Synthetic visual cohorts: stable seeded flight and surface-swimming paths, not ecology or surveyed taxa. */
export const WORLD_SKY_BIRDS=6, WORLD_SURFACE_FISH=8;
export function sampleWorldFauna(kind:'bird'|'fish',id:number,seconds:number){
 if(!['bird','fish'].includes(kind)||!Number.isInteger(id)||id<0||id>=(kind==='bird'?WORLD_SKY_BIRDS:WORLD_SURFACE_FISH)||!Number.isFinite(seconds)||seconds<0)throw new RangeError('Invalid fauna sample');
 const t=seconds%(Math.PI*2*1000),p=id*2.3999632297;const a=t*(kind==='bird'?.18:.40)+p;
 if(kind==='fish'){const radius=1.4+(id%3)*.56,x=-17+Math.cos(a)*radius,z=24+Math.sin(a)*radius*.82;const [wx,,wz]=regionPosition({x,z});return {x:wx,y:.047+.025*Math.sin(t*3+p),z:wz,yaw:Math.atan2(-Math.sin(a),.82*Math.cos(a)),stroke:.44*Math.sin(t*6+p)};}
 const x=-8+Math.cos(a)*(11+id%3*3),z=2+Math.sin(a)*(10+id%2*4);const [wx,,wz]=regionPosition({x,z});return {x:wx,y:5.5+id*.38+regionHeight(x,z)+.46*Math.sin(a*2),z:wz,yaw:Math.atan2(-Math.sin(a)*(11+id%3*3),Math.cos(a)*(10+id%2*4)),stroke:Math.sin(t*5+p)*.63*(.25+.75*Math.max(0,Math.sin(t*.8+p)))};
}
export function worldAvatarSpeed(manual:boolean,sprint:boolean){return manual&&sprint?3.7:2.2;}

/** Portrait camera for a grounded avatar. Inputs are post-normalization dimensions. */
export function avatarPortraitFrame(height:number,width:number,depth:number,bottom:number,aspect:number,fov:number){
 const h=Number.isFinite(height)&&height>.05?height:1.68;
 const w=Number.isFinite(width)&&width>0?width:h*.42;
 const d=Number.isFinite(depth)&&depth>0?depth:0;
 const a=Math.max(.2,Number.isFinite(aspect)?aspect:1);
 const vertical=Math.max(.08,Math.tan(Math.max(10,Math.min(80,fov))*Math.PI/360));
 const target=(Number.isFinite(bottom)?bottom:0)+h*.78;
 const half=Math.max(h*.29,Math.min(w*.5,h*.39)/a);
 return {target,distance:half/vertical+Math.min(d*.5,h*.25)};
}

/** World road experiment. Dedicated synthetic driver identities are not existing
 * pedestrian citizens, and have no CORE/physical execution authority. One cell
 * per vehicle plus its reserved destination; pedestrian observations stop motion. */
export type WorldVehicleKind="compact"|"utility"|"van";
export type WorldTrafficDriver={kind?:WorldVehicleKind;id:number;route:GridCell[];index:number;progress:number;moving:boolean;wait:number;reason:string;retry:number;operator?:boolean;parked?:boolean;heading?:number};
export type WorldTrafficSignal={cell:GridCell;green:number;clock:number};
/** All approaches stop entering during the clearance interval; vehicles in an intersection continue. */
export function worldTrafficAspect(signal:WorldTrafficSignal,approach:number): "red"|"yellow"|"green" {return signal.green!==approach?"red":signal.clock>=2?"yellow":"green";}
const roadSteps=[{x:0,z:-1},{x:1,z:0},{x:0,z:1},{x:-1,z:0}];
const roadSafe=(c:GridCell,blocked:ReadonlySet<number>)=>regionValid(c)&&regionRoad(c)&&!regionalOcean(c)&&!regionLake(c)&&!blocked.has(regionKey(c))&&(!regionRiver(c)||regionBridge(c));
const roadEdge=(a:GridCell,b:GridCell,blocked:ReadonlySet<number>)=>roadSafe(b,blocked)&&Math.abs(regionHeight(a.x,a.z)-regionHeight(b.x,b.z))<=.9;
export function worldTrafficRoutes(blocked:ReadonlySet<number>):GridCell[][]{
 const out:GridCell[][]=[];
 const rectangle=(x0:number,x1:number,z0:number,z1:number)=>{
  const ring:GridCell[]=[];for(let x=x0;x<x1;x++)ring.push({x,z:z0});for(let z=z0;z<z1;z++)ring.push({x:x1,z});for(let x=x1;x>x0;x--)ring.push({x,z:z1});for(let z=z1;z>z0;z--)ring.push({x:x0,z});
  if(ring.every((c,i)=>roadEdge(ring[(i+ring.length-1)%ring.length],c,blocked)))out.push(ring);
 };
 for(const [x0,x1,z0,z1] of [[1,6,1,4],[6,10,4,7],[12,17,7,10],[17,22,10,13]])rectangle(x0,x1,z0,z1);
 const xs=[-246,-162,-78,6,90,174,258],zs=[-150,-70,10,90,170];
 // A real closed road loop or no route. Ocean and missing bridges are never fictional connectors.
 for(const [i,j] of [[0,0],[3,3],[3,0],[0,3],[1,0],[0,1],[2,0],[3,1],[0,2],[3,2],[1,1],[2,1],[1,2],[2,2],[1,3],[2,3]])rectangle(xs[i],xs[i+1],zs[j],zs[j+1]);
 // The south coast is an actual dry corridor; use a reversible service
 // instead of inventing a bridge across the maritime exclusion band.
 const coast=Array.from({length:253},(_,i)=>({x:-78+i,z:170}));
 if(coast.every((c,i)=>i===0?roadSafe(c,blocked):roadEdge(coast[i-1],c,blocked)))out.push([...coast,...coast.slice(1,-1).reverse()]);
 return out;
}
export class WorldTraffic {
 readonly drivers:WorldTrafficDriver[]=[];readonly signals=new Map<number,WorldTrafficSignal>();
 private operator:WorldTrafficDriver|null=null;
 private occupied=new Set<number>();private passed=0;private stopped=0;private steps=0;private seconds=0;private reroutes=0;private observedZones=new Set<number>();private blocked:ReadonlySet<number>;
 constructor(blocked:ReadonlySet<number>,limit=20){
  this.blocked=blocked;const routes=worldTrafficRoutes(blocked),used=new Set<number>();
  for(const route of routes){this.observeSignals(route);
   const index=2;if(this.drivers.length>=Math.min(32,Math.max(0,limit)))break;
   const k=regionKey(route[index]);if(used.has(k))continue;used.add(k);
   this.drivers.push({id:this.drivers.length+1,route:route.slice(),index,progress:0,moving:false,wait:0,reason:'ready',retry:0});}
 }
 updateObstacles(blocked:ReadonlySet<number>){if(blocked===this.blocked)return;this.blocked=blocked;for(const [key,s] of this.signals){if(!roadSafe(s.cell,blocked)||roadSteps.filter(d=>roadEdge(s.cell,{x:s.cell.x+d.x,z:s.cell.z+d.z},blocked)).length<3)this.signals.delete(key);}for(const d of this.drivers)this.observeSignals(d.route);}
 /** Operator obtains a stationary shared-world car at a reachable available road cell. */
 boardOperator(from:ActorGroundPoint,pedestrians:readonly ActorGroundPoint[],kind?:WorldVehicleKind){
  if(this.operator)return this.operator;
  const origin=worldToGrid(from.x,from.z),choices=[origin,...roadSteps.map(d=>({x:origin.x+d.x,z:origin.z+d.z}))];
  const used=this.drivers.filter(d=>!d.parked||!d.operator).map(d=>this.position(d));
  for(const cell of choices){
   const xyz=regionPosition(cell);
   if(!roadSafe(cell,this.blocked)||Math.hypot(xyz[0]-from.x,xyz[2]-from.z)>WORLD_CELL*1.15||used.some(q=>Math.hypot(q.x-xyz[0],q.z-xyz[2])<WORLD_CELL*.9)||pedestrians.some(q=>q!==from&&Math.hypot(q.x-xyz[0],q.z-xyz[2])<.55))continue;
   const next=roadSteps.map(d=>({x:cell.x+d.x,z:cell.z+d.z})).find(c=>roadEdge(cell,c,this.blocked));
   if(!next)continue;
   let car=this.drivers.find(d=>d.operator&&d.parked);
   // A parked vehicle persists in the same location. No teleport or extra fleet creation.
   if(car){if(regionKey(car.route[car.index])!==regionKey(cell)||kind&&car.kind!==kind)continue;}
   else {car={id:Math.max(0,...this.drivers.map(d=>d.id))+1,route:[cell,next],index:0,progress:0,moving:false,wait:0,reason:'parked',retry:0,operator:true,parked:true,kind:kind??'compact'};this.drivers.push(car);}
   this.operator=car;return car;
  }return null;
 }
 operatorDirection(direction:GridCell|null){
  const d=this.operator;if(!d||d.progress!==0)return;
  if(!direction){d.parked=true;d.moving=false;d.reason='parked';return;}
  const a=d.route[d.index];const b={x:a.x+direction.x,z:a.z+direction.z};
  if(Math.abs(direction.x)+Math.abs(direction.z)!==1||!roadEdge(a,b,this.blocked)){d.parked=true;d.moving=false;d.reason='road boundary';return;}
  d.route=[a,b];d.index=0;d.heading=Math.atan2(direction.x,direction.z);d.parked=false;this.observeSignals(d.route);
 }
 operatorExit(pedestrians:readonly ActorGroundPoint[]):GridCell|null{
  const d=this.operator;if(!d||d.progress!==0||!d.parked)return null;
  const a=d.route[d.index],p=this.position(d);
  const c=roadSteps.map(q=>({x:a.x+q.x,z:a.z+q.z})).find(c=>{const [x,y,z]=regionPosition(c);return regionValid(c)&&!this.blocked.has(regionKey(c))&&!regionRoad(c)&&Math.abs(y-p.y)<=.9&&!pedestrians.some(q=>Math.hypot(x-q.x,z-q.z)<.55);});
  if(!c)return null;this.operator=null;return c;
 }
 releaseOperator(){if(this.operator){const car=this.operator;car.parked=true;car.moving=false;this.operator=null;}}
 canCitizenRoadStep(from:ActorGroundPoint,a:GridCell,b:GridCell,alreadyMoving:boolean){
  const same=regionKey(a)===regionKey(b);
  if(!roadSafe(a,this.blocked)||(!same&&!roadEdge(a,b,this.blocked)))return false;
  const signal=this.signals.get(regionKey(b));
  if(!same&&!alreadyMoving&&signal&&worldTrafficAspect(signal,this.approach(a,b))!=='green')return false;
  const dst=regionPosition(b);
  return !this.drivers.some(d=>{const p=this.position(d);return Math.hypot(p.x-dst[0],p.z-dst[2])<.75||Math.hypot(p.x-from.x,p.z-from.z)<.6;});
 }
 private observeSignals(route:GridCell[]){for(const c of route){const n=roadSteps.filter(d=>roadEdge(c,{x:c.x+d.x,z:c.z+d.z},this.blocked)).length,key=regionKey(c);if(roadSafe(c,this.blocked)&&n>=3&&!this.signals.has(key))this.signals.set(key,{cell:c,green:0,clock:2});}}
 private approach(a:GridCell,b:GridCell){return roadSteps.findIndex(d=>d.x===a.x-b.x&&d.z===a.z-b.z);}
 position(d:WorldTrafficDriver){const a=regionPosition(d.route[d.index]),b=regionPosition(d.route[(d.index+1)%d.route.length]);return {x:a[0]+(b[0]-a[0])*d.progress,y:a[1]+(b[1]-a[1])*d.progress,z:a[2]+(b[2]-a[2])*d.progress,yaw:d.operator&&d.heading!==undefined?d.heading:Math.atan2(b[0]-a[0],b[2]-a[2])};}
 private pedestrian(a:{x:number;z:number},b:GridCell,pedestrians:readonly ActorGroundPoint[]){const t=regionPosition(b),vx=t[0]-a.x,vz=t[2]-a.z,len=vx*vx+vz*vz;return pedestrians.some(q=>{const u=len?Math.max(0,Math.min(1,((q.x-a.x)*vx+(q.z-a.z)*vz)/len)):0;return Math.hypot(q.x-a.x-u*vx,q.z-a.z-u*vz)<.53;});}
 private detour(d:WorldTrafficDriver,pedestrians:readonly ActorGroundPoint[]){
  if(d.progress!==0||d.route.length>1600)return false;
  const start=d.route[d.index],a=regionKey(start),route=d.route.slice(d.index).concat(d.route.slice(0,d.index)),goal=route[Math.min(12,route.length-2)],b=regionKey(goal);
  const parents=new Map<number,number>([[a,-1]]),q=[a];let found=false;
  for(let i=0;i<q.length&&q.length<4000;i++){const k=q[i];if(k===b){found=true;break;}const c=regionCell(k),p=regionPosition(c);for(const dv of roadSteps){const next={x:c.x+dv.x,z:c.z+dv.z},v=regionKey(next);if(!roadEdge(c,next,this.blocked)||parents.has(v)||this.occupied.has(v)||this.pedestrian({x:p[0],z:p[2]},next,pedestrians))continue;parents.set(v,k);q.push(v);}}
  if(!found)return false;const path:GridCell[]=[];for(let k=b;k!==a;k=parents.get(k)!)path.push(regionCell(k));path.reverse();
  const newRoute=[start,...path,...route.slice(Math.min(12,route.length-2)+1)];
  if(newRoute.length>1600||newRoute.length<4)return false;
  // Reject any route which returns to the same immediate blockage.
  if(regionKey(newRoute[1])===regionKey(route[1]))return false;
  d.route=newRoute;d.index=0;this.observeSignals(d.route);this.reroutes++;return true;
 }
 step(delta:number,pedestrians:readonly ActorGroundPoint[],policy=1){
  if(!Number.isFinite(delta)||delta<=0)return;const dt=Math.min(.1,delta);this.seconds+=dt;this.steps++;
  this.occupied.clear();const queues=new Map<number,number[]>();
  for(const d of this.drivers){const a=d.route[d.index],b=d.route[(d.index+1)%d.route.length];this.occupied.add(regionKey(a));if(d.progress>0)this.occupied.add(regionKey(b));d.retry=Math.max(0,d.retry-dt);}
  for(const d of this.drivers){if(d.parked)continue;const a=d.route[d.index],b=d.route[(d.index+1)%d.route.length],key=regionKey(b),approach=this.approach(a,b);if(!d.progress&&approach>=0&&this.signals.has(key)&&!this.occupied.has(key)&&roadEdge(a,b,this.blocked)&&!this.pedestrian(this.position(d),b,pedestrians)){const q=queues.get(key)??[0,0,0,0];q[approach]+=1+Math.min(20,d.wait);queues.set(key,q);}}
  for(const [key,signal] of this.signals){signal.clock+=dt;if(signal.clock>=2.5){signal.green=chooseTrafficApproach(queues.get(key)??[0,0,0,0],signal.green,policy);signal.clock=0;}}
  for(const d of [...this.drivers].sort((a,b)=>b.wait-a.wait||a.id-b.id)){
   if(d.parked){d.moving=false;continue;}
   const a=d.route[d.index],next=(d.index+1)%d.route.length,b=d.route[next],key=regionKey(b),signal=this.signals.get(key);
   const reason=!roadEdge(a,b,this.blocked)?'road closure':this.pedestrian(this.position(d),b,pedestrians)?'pedestrian':d.progress===0&&this.occupied.has(key)?'vehicle':d.progress===0&&signal&&worldTrafficAspect(signal,this.approach(a,b))!=='green'?'red signal':'';
   if(reason){if(d.reason!==reason&&reason==='pedestrian')this.stopped++;d.reason=reason;d.moving=false;d.wait=Math.min(600,d.wait+dt);if(!d.operator&&reason!=='red signal'&&d.wait>=5&&d.retry===0){d.retry=8;this.detour(d,pedestrians);}continue;}
   d.reason='driving';d.moving=true;d.wait=0;this.occupied.add(key);d.progress+=dt*1.35;
   if(d.progress>=1){d.progress=0;d.index=next;this.occupied.delete(regionKey(a));this.passed++;this.observedZones.add(worldZoneId(b.x,b.z));if(d.operator){d.route=[b,a];d.index=0;d.parked=true;d.moving=false;d.reason='parked';}}
  }
 }
 snapshot(){return {drivers:this.drivers.length,moving:this.drivers.filter(d=>d.moving).length,waiting:this.drivers.filter(d=>!d.moving).length,pedestrianStops:this.stopped,cellTransitions:this.passed,signals:this.signals.size,seconds:Math.floor(this.seconds),steps:this.steps,longWait:this.drivers.filter(d=>d.wait>=5).length,reroutes:this.reroutes,observedZones:[...this.observedZones].sort((a,b)=>a-b),routeZones:[...new Set(this.drivers.flatMap(d=>d.route.map(c=>worldZoneId(c.x,c.z))))].sort((a,b)=>a-b),scope:'local simulation only' as const};}
}
export const worldMaintenancePatrolTargets=()=>[36,10,11,12,13,14,43,44,16,3,2,1,15,37,38,17,4,5,6,18,45,46,20,9,8,7,19,39,40,21,22,23,24,25,47,48,30,29,28,27,26,41,42,31,32,33,34,35,49];
export function planWorldMaintenanceLeg(from:GridCell,zone:number,blocked:ReadonlySet<number>){
 const target=WORLD_ZONES[zone-1];if(!target)return null;
 const safe=allocateWorldSpawns([{...target.cell}],blocked,[])[0];
 if(!safe||worldZoneId(safe.x,safe.z)!==zone||regionalOcean(safe))return null;
 const route=planRegionRoute(from,safe,blocked);return route===null?null:{goal:safe,route};
}

/** Pathfinder training model. World units, not certified aerodynamics or real flight control. */
export type PathfinderFlightSnapshot={x:number;y:number;z:number;yaw:number;pitch:number;roll:number;speed:number;airspeed:number;lift:number;drag:number;thrust:number;gravity:number;wind:number;mission:string;destination:string;phase:string;completed:number;distance:number;seconds:number;clearance:number;reroutes:number;policy:number;trials:number[];meanCost:number[];goalX:number;goalZ:number};
export function volcanoPlantYaw(i:number){return regionHash({x:i+71,z:91})/4294967296*Math.PI*2;}
export function createPathfinderFlight(seed:number, initial:GridCell=REGION_SITES[0].cell,adaptive=true){
 let rng=seed>>>0||1;const random=()=>{rng=(Math.imul(rng,1664525)+1013904223)>>>0;return rng/4294967296;};
 const [x,y,z]=regionPosition(initial);const s:PathfinderFlightSnapshot={x,y:y+12,z,yaw:0,pitch:0,roll:0,speed:0,airspeed:0,lift:0,drag:0,thrust:0,gravity:9.81,wind:0,mission:'Survey',destination:'Planning',phase:'planning',completed:0,distance:0,seconds:0,clearance:0,reroutes:0,policy:0,trials:[0,0],meanCost:[0,0],goalX:x,goalZ:z};
 let route:{x:number;z:number}[]=[],leg=0,ceiling=0,missionSeconds=0,missionDistance=0,hold=0,previousGoal=-1,verticalSpeed=0;let pending:{cell:GridCell;mission:string;destination:string}|undefined;
 const clamp=(v:number,a:number,b:number)=>Math.max(a,Math.min(b,v));
 const clearanceAt=(x:number,z:number,blocked:ReadonlySet<number>)=>{const cell=worldToGrid(x,z);let top=regionSurfaceHeight(x,z);for(let dz=-1;dz<=1;dz++)for(let dx=-1;dx<=1;dx++){const q={x:cell.x+dx,z:cell.z+dz};if(regionValid(q)&&blocked.has(regionKey(q)))top=Math.max(top,regionHeight(q.x,q.z)+8);}return top+2.5;};
 const clearanceAlong=(x:number,z:number,g:{x:number;z:number},blocked:ReadonlySet<number>)=>{const n=Math.max(1,Math.ceil(Math.hypot(g.x-x,g.z-z)/.45));let h=0;for(let i=0;i<=n;i++){const t=i/n;h=Math.max(h,clearanceAt(x+(g.x-x)*t,z+(g.z-z)*t,blocked));}return h;};
 const begin=(blocked:ReadonlySet<number>)=>{const choices=REGION_SITES.map((v,i)=>({v,i})).filter(({v,i})=>i!==previousGoal&&Math.hypot(regionPosition(v.cell)[0]-s.x,regionPosition(v.cell)[2]-s.z)>6);if(!choices.length)return;const {v,i}=choices[Math.floor(random()*choices.length)];previousGoal=i;const assignment=pending;pending=undefined;const [gx,,gz]=regionPosition(assignment?.cell??v.cell);s.goalX=gx;s.goalZ=gz;s.destination=assignment?.destination??v.name;s.mission=assignment?.mission??['Survey','Courier relay','Weather reconnaissance','Patrol','Infrastructure inspection','Medical supply relay','Storm mapping','Search and survey'][Math.floor(random()*8)];
  // Alternate direct and dogleg policies on the same bounded World geometry. No live network routing.
  const p=!adaptive?0:s.trials[0]===0?0:s.trials[1]===0?1:random()<.2?Math.floor(random()*2):s.meanCost[0]<=s.meanCost[1]?0:1;s.policy=p;
  const mx=(s.x+gx)/2,mz=(s.z+gz)/2,dx=gx-s.x,dz=gz-s.z,d=Math.hypot(dx,dz)||1,offset=Math.min(8,d*.18);
  const mids=[-1,1].map(sign=>({x:mx-sign*dz/d*offset,z:mz+sign*dx/d*offset})).filter(q=>regionValid(worldToGrid(q.x,q.z)));
  mids.sort((a,b)=>Math.max(clearanceAlong(s.x,s.z,a,blocked),clearanceAlong(a.x,a.z,{x:gx,z:gz},blocked))-Math.max(clearanceAlong(s.x,s.z,b,blocked),clearanceAlong(b.x,b.z,{x:gx,z:gz},blocked)));
  route=p===1&&mids.length?[mids[0],{x:gx,z:gz}]:[{x:gx,z:gz}];leg=0;ceiling=clearanceAlong(s.x,s.z,route[0],blocked);missionSeconds=missionDistance=0;s.phase='climb';};
 let accumulator=0,lastBlocked:ReadonlySet<number>|undefined;
 function step(dt:number,blocked:ReadonlySet<number>,precipitation=0){if(!Number.isFinite(dt)||dt<=0)return;accumulator=Math.min(.25,accumulator+Math.min(.25,dt));while(accumulator>=.02-1e-9){accumulator-=.02;const h=.02;const rain=clamp(Number.isFinite(precipitation)?precipitation:0,0,1);s.seconds+=h;s.wind=rain*1.8+Math.sin(s.seconds*.31)*.5;
  if(hold>0){hold-=h;s.speed=s.airspeed=s.thrust=s.drag=0;s.lift=s.gravity;continue;}
  if(!route.length)begin(blocked);if(!route.length)continue;
  if(lastBlocked!==blocked){lastBlocked=blocked;const next=clearanceAlong(s.x,s.z,route[leg],blocked);if(next>ceiling+.01){ceiling=next;s.reroutes++;}}
  const goal=route[leg],dx=goal.x-s.x,dz=goal.z-s.z,d=Math.hypot(dx,dz),heading=Math.atan2(dx,dz),turn=Math.atan2(Math.sin(heading-s.yaw),Math.cos(heading-s.yaw));
  s.yaw+=clamp(turn,-h*1.6,h*1.6);s.roll+=(clamp(-turn*.45,-.4,.4)-s.roll)*h*3;
  const vertical=clamp((ceiling-s.y)*1.4,-2,3),climbing=s.y<ceiling-.04;
  s.y+=vertical*h;s.pitch+=(clamp(vertical*.13,-.32,.32)-s.pitch)*h*4;s.lift=s.gravity+clamp((vertical-verticalSpeed)/h,-5,5);verticalSpeed=vertical;
  s.airspeed=Math.max(0,s.speed+s.wind);s.drag=.045*s.airspeed*s.airspeed*(1+rain*.6);const missionSpeed=s.mission==='Storm mapping'||s.mission==='Weather reconnaissance'?5.8:s.mission==='Medical supply relay'?8:7.5;
  s.thrust=clamp((Math.min(missionSpeed-rain*2,d*2)-s.speed)*2+s.drag,0,16);
  const ready=!climbing&&Math.abs(turn)<.32;s.speed=ready?clamp(s.speed+(s.thrust-s.drag)*h,0,8):Math.max(0,s.speed-8*h);s.phase=climbing?'climb':ready?'cruise':'turn';
  const move=ready?Math.min(d,s.speed*h):0;if(move>0&&d>0){const nx=s.x+dx/d*move,nz=s.z+dz/d*move;if(s.y>=clearanceAt(nx,nz,blocked)-.04){s.x=nx;s.z=nz;s.distance+=move;missionDistance+=move;}else {ceiling=Math.max(ceiling,clearanceAt(nx,nz,blocked));s.reroutes++;s.speed=0;}}
  s.clearance=s.y-clearanceAt(s.x,s.z,blocked);missionSeconds+=h;
  if(d<.12&&!climbing){if(++leg<route.length){ceiling=clearanceAlong(s.x,s.z,route[leg],blocked);s.phase='climb';}else{s.completed=Math.min(1e9,s.completed+1);const p=s.policy,cost=missionSeconds+missionDistance*.12;s.trials[p]=Math.min(10000,s.trials[p]+1);s.meanCost[p]+=(cost-s.meanCost[p])/s.trials[p];route=[];hold=2;s.phase='arrival';s.speed=0;}}
 }}
 return {step,requestMission(cell:GridCell,mission:string,destination:string){if(route.length||pending||!regionValid(cell))return false;pending={cell:{...cell},mission:mission.slice(0,48),destination:destination.slice(0,80)};hold=0;return true;},snapshot:():PathfinderFlightSnapshot=>({...s,trials:s.trials.slice(),meanCost:s.meanCost.slice()})};
}


/** World-only shuttle handoff rules. Simulation identity and occupancy are mandatory. */
export function canPathfinderBoard(pickup:GridCell, current:GridCell, destination:GridCell|undefined, generationMatches:boolean, traveling:boolean, transferring:boolean){
 return generationMatches===true&&traveling===true&&transferring===false&&regionValid(pickup)&&regionValid(current)&&!!destination&&regionValid(destination)&&Math.hypot(current.x-pickup.x,current.z-pickup.z)<=2;
}
export function pathfinderSafeDropoff(destination:GridCell,blocked:ReadonlySet<number>,occupied:readonly GridCell[]){
 const candidate=allocateWorldSpawns([destination],blocked,occupied)[0];
 return candidate&&regionValid(candidate)&&!blocked.has(regionKey(candidate))&&!occupied.some(c=>regionKey(c)===regionKey(candidate))?candidate:null;
}

/** Reversible textile layer: mapped opaque cloth only, never remove anatomical mesh. */
export function catalogueWardrobePixels(base:Uint8ClampedArray,mask:Uint8ClampedArray,look:CatalogueLook,appearance:AvatarAppearance={}){
 if(base.length!==2048*2048*4||mask.length!==base.length||!getLook(look.id))throw Error('Incompatible catalogue atlas');
 const rgb=(v:string)=>[1,3,5].map(i=>parseInt(v.slice(i,i+2),16));
 const primary=rgb(look.primary),secondary=rgb(look.secondary),skin=rgb(appearance.skin&&/^#[0-9a-f]{6}$/i.test(appearance.skin)?appearance.skin:'#d9aa96'),out=new Uint8ClampedArray(base);let changed=0;
 for(let i=0;i<base.length;i+=4){
  const r=base[i],g=base[i+1],b=base[i+2],m=mask[i]/255,y=mask[i+1]/255,x=mask[i+2]/255;
  if(m===0||g<r-6||b<r-6||g+b<r*2-5||base[i+3]<250)continue;
  const lower=y<.64;
  // Short hems and short sleeves reveal only a skin-colored mapped region; old baked boots and anatomy remain.
  const shortLeg=look.cut==='shorts'&&y>.16&&y<.43;
  const shortArm=(look.cut==='shorts'||look.cut==='dress'||look.cut==='gown'||look.id==='look-39'||look.id==='look-14')&&y>.73&&x>.39;
  const target=shortLeg||shortArm?skin:lower&&look.cut!=='gown'?secondary:primary;
  const wave=Math.sin(y*260+x*16),fold=Math.sin(x*105);
  const shade=.83+.24*((r+g+b)/765)+(look.pattern==='pleat'?fold*.09:look.pattern==='satin'?wave*.04:0);
  let blend=0;
  if(look.pattern==='stripe'&&!lower)blend=wave>.48?.65:0;
  else if(look.pattern==='floral')blend=Math.sin(x*130)*Math.cos(y*175)>.68?.55:0;
  else if(look.pattern==='sparkle')blend=((i>>>2)%17===0)?.45:0;
  else if(look.pattern==='panel')blend=(x>.49&&y>.60||Math.abs(y-.64)<.009)?.65:0;
  if(shortLeg||shortArm)blend=0;
  for(let k=0;k<3;k++)out[i+k]=Math.round(base[i+k]*(1-m)+((target[k]*(1-blend)+(look.pattern==='stripe'?55:secondary[k])*blend)*shade)*m);
  changed++;
 }
 if(changed<1000)throw Error('Catalogue textile coverage not established');return out;
}
