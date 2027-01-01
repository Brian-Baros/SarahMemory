import {R11_AIRPORTS,sampleR11Aircraft,HOME_WORLD_CELL,COAST_PORTAL_CELL,worldMaintenancePatrolTargets,planWorldMaintenanceLeg} from "@/lib/avatarEmbodiment";
import type {WorldEnvironmentEvidence,WorldFieldReport,WorldPatrolReport,WorldTrafficTrial} from "@/lib/worldFixedStep";
import {isWorldLeisure,worldLeisureName,worldVisitorWindow,WORLD_ZONES,worldZoneId,inLegacyRegion,worldZoneTerrainColor,regionalOcean} from "@/lib/avatarEmbodiment";
import {countWorldPopulationWitness, type WorldPopulationWitness} from "@/lib/worldResolution";
import { routeWorldSceneSelection, worldInspectionKey, type WorldInspection } from "@/lib/avatarEmbodiment";
import React,{useEffect,useMemo,useRef,useState} from 'react';
import {useFrame,useThree} from '@react-three/fiber';
import {Html,useGLTF,RoundedBox,MeshReflectorMaterial} from '@react-three/drei';
import riderPose from '@/assets/sarah-r35-riding.json';
import * as THREE from 'three';
import {apiFetch,getApiBase} from '@/lib/config';
import {isLocalWorldHardwareOrigin} from '@/lib/worldResolution';
import {generateCreativeImageJob} from '@/lib/api';
import {societyIdentityName} from "@/lib/worldSociety";
import {WorldFixedStep,worldObservationChannel,WORLD_EYE_HEIGHT_RATIO,EMBODIED_VISION,embodiedLook,constrainEmbodiedYaw,type WorldCitizenProfile,validWorldCitizenProfile,type WorldVisionCapture,type WorldSceneHint} from '@/lib/worldFixedStep';
import {getWorldArenaSnapshot,getCitizenCognitionSnapshot,getCivilizationVisualSnapshot,getHtpSnapshot,HTP_COLORS,assignHtpResearcher,canDispatchWorldTron,queueWorldTronTransfer,type WorldPortalMethod,publishRegionProjection,markRegionProjectionInactive,getThemeLearningSummary,getThemeCognitiveActivity,assessMaintenanceWitness,publishPathfinderFlight,markPathfinderInactive,readWorldDecisionMemory,retainWorldDecisionMemory,recordWorldContact,worldPeerAffinity,getWorldMemorySummary,getWorldSocietySnapshot,readWorldSocietyQuest,recordWorldSocietyEvidence,readWorldCivicCheckpoint,retainWorldCivicCheckpoint,WORLD_PRIMARY_SLOT} from '@/lib/themeScenes';
import {canPathfinderBoard,pathfinderSafeDropoff,createPathfinderFlight,volcanoPlantYaw,planRegionRoute,cellKey,settlementLayout,citizenDestination,WORLD_WORK_SITES,WORLD_WIDTH,WORLD_DEPTH,WORLD_CELL,WORLD_SPAWN,WORLD_GUEST,WORLD_RIVER_X,WORLD_HUMAN_HEIGHT,WORLD_WORK_LABELS,WORLD_VOLCANO_CENTER,WORLD_VOLCANO_RADIUS,inVolcanoZone,chooseWorldTronDrill,worldVolcanoDrop,type GridCell,type CivilizationSnapshot,REGION,REGION_SITES,regionKey,regionCell,regionValid,regionPosition,regionSurfaceHeight,regionHeight,regionRiver,regionBridge,regionLake,regionRoad,regionTown,regionTree,regionBuildings,regionObstacles,regionSiteNear,getRegionalPresence,publishRegionalPresence,DRAGON_PADS,chooseDragonPad,type AvatarActivityPlan,type RegionalPresence,canCitizenMeet,type CitizenActivity,civilizationEra,CITY_ERAS,dragonForm,DRAGON_FORMS,planDragonFlight,sampleDragonFlight,dragonLandingNear,getDragonGround,setDragonGround,type DragonFlight,type ActorGroundPoint,allocateWorldSpawns,crowdSteer,planCrowdRoute,CrowdReservations,CrowdNavigationLearning,worldToGrid,WorldIntentMind,decideCitizenActivity,decideAvatarActivity,localWorldPolicy,type WorldAutonomyProfile,type WorldLocalEconomy,designWorldBuilding,localWorldConstruction,type WorldConstructionProfile,localWorldEnvironment,type WorldEnvironmentProfile,sampleWorldEnvironment,designWorldTree,createWildlifeCohort,advanceWildlife,wildlifeGait,WorldResearchComputer,WorldTraffic,worldTrafficAspect,WorldSiteLedger,REGIONAL_FACILITIES,WorldQuestJournal,WorldCivicCouncil,designWorldRooms,type QuestContext,WORLD_SKY_BIRDS,WORLD_SURFACE_FISH,sampleWorldFauna,worldAvatarSpeed} from '@/lib/avatarEmbodiment';

const WORLD_MATERIAL_KEYS=['grass','asphalt','stone','sand','snow','masonry','roof','bark','foliage','fabric','fur','metal'] as const;
type WorldMaterialKey=typeof WORLD_MATERIAL_KEYS[number];
type WorldMaterialURLs=Partial<Record<WorldMaterialKey,string>>;
type WorldMaterialTextures=Partial<Record<WorldMaterialKey,THREE.Texture>>;
type WorldMaterialRow={key:WorldMaterialKey;status:string;next_attempt?:number;preview?:string;sha256?:string;job_id?:string;reason?:string;revision_state?:string;attempts?:number;capacity?:number;score?:number;accepted_attempt?:number;retry_after_s?:number;knowledge?:{source?:string;status?:string;recognized_concepts?:string[];scene_observation?:{method?:string;knowledge_gap?:string}}};
const EMPTY_WORLD_MATERIALS:WorldMaterialURLs={};
const WorldMaterialContext=React.createContext<WorldMaterialTextures>({});
export function validatedWorldMaterialRows(data:unknown):WorldMaterialRow[]{
 const d=data as {ok?:boolean;version?:number;items?:WorldMaterialRow[]};
 if(d?.ok!==true||d.version!==1||!Array.isArray(d.items)||d.items.length!==WORLD_MATERIAL_KEYS.length)throw Error("Invalid World material catalog");
 const rows:WorldMaterialRow[]=[];
 for(const key of WORLD_MATERIAL_KEYS){
  const matches=d.items.filter(x=>x?.key===key);if(matches.length!==1)throw Error("Invalid World material catalog");
  const row=matches[0];
  if(row.status==='ready'&&(!row.job_id||!new RegExp('^worldmat_v1_'+key+'_[1-8]$').test(row.job_id)||!row.sha256||!(/^[a-f0-9]{64}$/).test(row.sha256)||row.preview!=="/api/media/job/download?job_id="+row.job_id+"&filename=material.png&inline=1"))throw Error("Invalid World material artifact");
  if(row.next_attempt!=null&&(!Number.isInteger(row.next_attempt)||row.next_attempt<1||row.next_attempt>8))throw Error("Invalid World material attempt");
  if(row.status==='pending'&&row.next_attempt==null)throw Error("Missing World material attempt");
  if(row.revision_state!=null&&!['pending','running','cooldown','reviewed','invalid_review'].includes(row.revision_state))throw Error("Invalid World review state");
  if(!['ready','pending','running','retained_fallback','invalid'].includes(row.status))throw Error("Invalid World material state");
  rows.push(row);
 }
 return rows;
}
export function useWorldRealism(active:boolean,paused:boolean,enabled:boolean){
 const [rows,setRows]=useState<WorldMaterialRow[]>([]),[status,setStatus]=useState("Waiting for World");
 const [refresh,setRefresh]=useState(0);
 useEffect(()=>{
  if(!active){setRows([]);return;}
  if(!isLocalWorldHardwareOrigin(getApiBase(),window.location.href)){setStatus("Local same-origin Bridge required");return;}
  let disposed=false,timer:number|undefined;
  const later=(delay:number)=>{if(!disposed)timer=window.setTimeout(()=>void step(),delay);};
  const step=async()=>{
   if(disposed)return;
   if(document.hidden){later(30000);return;}
   try{
    const data=await apiFetch<unknown>("/api/media/job/images?world_materials=1",{method:"GET",redirect:"error",allowStatuses:[401,403,503]});
    if(disposed)return;
    const next=validatedWorldMaterialRows(data);setRows(next);
    if(!enabled||paused){setStatus("Automatic review paused; saved materials retained");later(60000);return;}
    const running=next.find(x=>x.status==='running'||x.revision_state==='running');
    if(running){setStatus("Waiting for "+running.key+" material job");later(60000);return;}
    const job=next.filter(x=>x.next_attempt!=null).sort((a,b)=>Number(a.status==='ready')-Number(b.status==='ready')||a.next_attempt!-b.next_attempt!)[0];
    if(!job){
     const cooling=next.some(x=>x.revision_state==='cooldown');
     setStatus(cooling?"Review cooldown; accepted surfaces retained":next.some(x=>x.revision_state==='invalid_review')?"Review needs attention; valid surfaces retained":next.every(x=>x.status==='ready')?"Current material review complete":"Review complete; missing surfaces retain original materials");
     later(cooling?30000:300000);return;
    }
    setStatus("Studying and generating "+job.key+" · revision "+job.next_attempt);
    const result=await generateCreativeImageJob({world_material:job.key,attempt:job.next_attempt});
    if(disposed)return;
    if(result?.ok===true||result?.success===true||result?.error==='world_texture_quality_rejected'||result?.error==='world_material_not_pending'||result?.error==='image_job_id_exists'){setStatus('Material review recorded; checking next candidate');later(20000);return;}
    const error=String(result?.error||"unavailable").slice(0,140);
    setStatus("Review waiting: "+error);
    later(['local_image_model_busy','world_material_workload_busy'].includes(error)?60000:300000);
   }catch(e){if(!disposed){setStatus("Graphics generation unavailable: "+String(e instanceof Error?e.message:e).slice(0,140));later(300000);}}
  };
  later(10000);
  return ()=>{disposed=true;if(timer!==undefined)window.clearTimeout(timer);};
 },[active,paused,enabled,refresh]);
 const urls=useMemo(()=>{const out:WorldMaterialURLs={};if(typeof window==="undefined"||!isLocalWorldHardwareOrigin(getApiBase(),window.location.href))return out;for(const row of rows)if(row.status==='ready'&&row.preview&&row.sha256)out[row.key]=getApiBase()+row.preview+"&v="+row.sha256;return out;},[rows]);
 return {urls,rows,status,refresh:()=>setRefresh(v=>v+1)};
}
function useWorldMaterialTextures(urls:WorldMaterialURLs){
 const cache=useRef<Partial<Record<WorldMaterialKey,{url:string;texture:THREE.Texture}>>>({});
 const [textures,setTextures]=useState<WorldMaterialTextures>({});
 const signature=WORLD_MATERIAL_KEYS.map(k=>urls[k]||"").join("|");
 useEffect(()=>{
  let active=true;
  const publish=()=>{if(active){const next:WorldMaterialTextures={};for(const key of WORLD_MATERIAL_KEYS){const found=cache.current[key];if(found&&urls[key])next[key]=found.texture;}setTextures(next);}};
  for(const key of WORLD_MATERIAL_KEYS){
   const url=urls[key],old=cache.current[key];
   if(!url){if(old){old.texture.dispose();delete cache.current[key];}continue;}
   if(old?.url===url)continue;
   try{
    const parsed=new URL(url,window.location.href);
    if(parsed.origin!==window.location.origin||parsed.pathname!=="/api/media/job/download")continue;
    new THREE.TextureLoader().load(parsed.href,tex=>{
     if(!active||![512,1024].includes(tex.image?.width)||tex.image?.height!==tex.image?.width){tex.dispose();return;}
     tex.wrapS=tex.wrapT=THREE.RepeatWrapping;tex.colorSpace=THREE.SRGBColorSpace;tex.magFilter=THREE.LinearFilter;tex.minFilter=THREE.LinearMipmapLinearFilter;tex.anisotropy=4;tex.needsUpdate=true;
     const prior=cache.current[key];cache.current[key]={url,texture:tex};publish();prior?.texture.dispose();
    },undefined,()=>{});
   }catch{/* retain last accepted material */}
  }
  publish();
  return ()=>{active=false;};
 },[signature]);
 useEffect(()=>()=>{for(const v of Object.values(cache.current))v.texture.dispose();cache.current={};},[]);
 return textures;
}
function makePersistentMind(id:number,generation:number,context:number,policy:WorldAutonomyProfile,primary=false){
 const mind=new WorldIntentMind(primary?100000:id,generation,policy),prior=readWorldDecisionMemory(context,id,generation);if(prior)mind.restore(prior);
 if(context)mind.setOutcomeSink(()=>{retainWorldDecisionMemory(context,{id,generation,...mind.checkpoint()});});return mind;
}
const colors=['#b79662','#7899c5','#b57b76'];
const roleColors=['#719b49','#785b3f','#dd9b41','#599fba','#d24b58','#8964a6','#4a5868','#84613f','#96a63d','#3989a2','#536d60','#c28c34'];
const yardCells=Array.from({length:8},(_,i)=>({x:18+i%4,z:17+Math.floor(i/4)}));
const cells=Array.from({length:(REGION.maxX-REGION.minX+1)*(REGION.maxZ-REGION.minZ+1)},(_,id)=>regionCell(id));
const forest=cells.filter(regionTree);
const terrainTiles:GridCell[][]=WORLD_ZONES.map(()=>[]);for(const cell of cells)terrainTiles[worldZoneId(cell.x,cell.z)-1].push(cell);
/** Procedural low-poly models interpreted from the supplied concept boards.
 * Geometry is shared by the stationary showroom and moving simulation; not a CAD replica. */
function TransportBody({kind,color="#536777"}:{kind:"mobility"|"pathfinder";color?:string}){const maps=React.useContext(WorldMaterialContext);
 if(kind==='mobility')return <group>
  <mesh position={[0,.40,0]}><boxGeometry args={[1.82,.66,3.32]}/><meshStandardMaterial color={color} map={maps.metal??null} metalness={.55} roughness={.32}/></mesh>
  <mesh position={[0,.88,.05]}><boxGeometry args={[1.68,.56,2.44]}/><meshStandardMaterial color="#17394b" metalness={.55} roughness={.18}/></mesh>
  <mesh position={[0,1.19,.05]}><boxGeometry args={[1.72,.12,2.5]}/><meshStandardMaterial color="#354652" metalness={.5}/></mesh>
  <mesh position={[0,1.28,.64]}><cylinderGeometry args={[.30,.34,.14,12]}/><meshStandardMaterial color="#152330"/></mesh>
  {[-1,1].map(x=><group key={x}><mesh position={[x*.88,.71,.1]}><boxGeometry args={[.045,.045,2.85]}/><meshBasicMaterial color="#63d8ff"/></mesh><mesh position={[x*.68,.47,1.68]}><boxGeometry args={[.34,.12,.06]}/><meshBasicMaterial color="#d2f5ff"/></mesh><mesh position={[x*.68,.48,-1.68]}><boxGeometry args={[.34,.10,.06]}/><meshBasicMaterial color="#d74e52"/></mesh>{[-1,1].map(z=><group key={z} position={[x*.9,.22,z*1.1]} rotation={[0,0,Math.PI/2]}><mesh><cylinderGeometry args={[.36,.36,.25,16]}/><meshStandardMaterial color="#151c24"/></mesh><mesh position={[0,x*.135,0]}><cylinderGeometry args={[.23,.23,.025,12]}/><meshStandardMaterial color="#3f738b" metalness={.8} roughness={.23}/></mesh></group>)}</group>)}
 </group>;
 return <group>
  <mesh rotation={[Math.PI/2,0,0]}><cylinderGeometry args={[.64,.73,3.8,16]}/><meshStandardMaterial color="#8c9aa5" map={maps.metal??null} metalness={.65} roughness={.32}/></mesh>
  <mesh position={[0,0,2.26]} rotation={[Math.PI/2,0,0]}><coneGeometry args={[.65,1.2,16]}/><meshStandardMaterial color="#335d78" metalness={.65} roughness={.16}/></mesh>
  {[-1.3,-.45,.45,1.3].map(z=><mesh key={z} position={[0,0,z]}><torusGeometry args={[.68,.085,6,16]}/><meshStandardMaterial color="#52616f" metalness={.8}/></mesh>)}
  {[-1,1].map(side=><group key={side} position={[side*.89,0,-.95]}><mesh rotation={[Math.PI/2,0,0]}><cylinderGeometry args={[.35,.48,2.1,12]}/><meshStandardMaterial color="#45596a" metalness={.7}/></mesh><mesh position={[0,0,-1.08]}><circleGeometry args={[.31,12]}/><meshBasicMaterial color="#65d8ff" side={THREE.DoubleSide}/></mesh><mesh position={[side*.6,-.08,.45]}><boxGeometry args={[1.18,.10,.83]}/><meshStandardMaterial color="#667e8d"/></mesh><mesh position={[side*.52,-.13,.86]}><boxGeometry args={[.10,.06,.16]}/><meshBasicMaterial color="#47caff"/></mesh></group>)}
  <mesh position={[0,.60,.78]}><boxGeometry args={[.65,.20,1.32]}/><meshStandardMaterial color="#153b5b" metalness={.6} roughness={.16}/></mesh>
 </group>;
}
function TransportExhibit({kind}:{kind:"mobility"|"pathfinder"}){return <group position={[0,kind==='mobility'?.27:.92,0]} scale={kind==='mobility'?.22:.15}><TransportBody kind={kind}/></group>;}
/** Live 3D traffic, governed by local simulation only. All motion stops with World pause. */
function TrafficSignalHeads({traffic}:{traffic:WorldTraffic}){
 const posts=useRef<THREE.InstancedMesh>(null),heads=useRef<THREE.InstancedMesh>(null),lenses=useRef<THREE.InstancedMesh>(null);
 const rows=Array.from(traffic.signals.values()),count=rows.length;
 const palette=useMemo(()=>({red:new THREE.Color('#f23122'),yellow:new THREE.Color('#ffc526'),green:new THREE.Color('#37ea69'),off:[new THREE.Color('#42120d'),new THREE.Color('#40330a'),new THREE.Color('#103c1c')]}),[]);
 const last=useRef<string[]>([]);
 useEffect(()=>{
  if(!posts.current||!heads.current||!lenses.current)return;
  const m=new THREE.Matrix4(),q=new THREE.Quaternion(),v=new THREE.Vector3(),scale=new THREE.Vector3(),axis=new THREE.Vector3(0,1,0);
  rows.forEach((row,i)=>{const [x,y,z]=regionPosition(row.cell);m.compose(v.set(x+.48,y+.47,z+.48),q.identity(),scale.set(.055,.94,.055));posts.current!.setMatrixAt(i,m);
   [[0,-1],[1,0],[0,1],[-1,0]].forEach(([dx,dz],a)=>{
    q.setFromAxisAngle(axis,Math.atan2(dx,dz));
    m.compose(v.set(x+.48+dx*.095,y+.79,z+.48+dz*.095),q,scale.set(.136,.34,.11));heads.current!.setMatrixAt(i*4+a,m);
    for(let j=0;j<3;j++){m.compose(v.set(x+.48+dx*.158,y+.90-j*.11,z+.48+dz*.158),q,scale.set(.087,.087,.022));lenses.current!.setMatrixAt((i*4+a)*3+j,m);lenses.current!.setColorAt((i*4+a)*3+j,palette.off[j]);}
   });
  });
  for(const mesh of [posts.current,heads.current,lenses.current]){mesh.instanceMatrix.needsUpdate=true;mesh.computeBoundingSphere();}
  if(lenses.current.instanceColor)lenses.current.instanceColor.needsUpdate=true;last.current=[];
 },[traffic,count,palette]);
 useFrame(()=>{const mesh=lenses.current;if(!mesh)return;let changed=false;rows.forEach((row,i)=>{for(let a=0;a<4;a++){const aspect=worldTrafficAspect(row,a),k=i*4+a;if(last.current[k]===aspect)continue;last.current[k]=aspect;for(let j=0;j<3;j++){const label=(['red','yellow','green'] as const)[j];mesh.setColorAt(k*3+j,aspect===label?palette[label]:palette.off[j]);}changed=true;}});if(changed&&mesh.instanceColor)mesh.instanceColor.needsUpdate=true;});
 if(!count)return null;
 return <group><instancedMesh key={'p'+count} ref={posts} args={[undefined,undefined,count]}><boxGeometry/><meshStandardMaterial color="#535b60" metalness={.5} roughness={.65}/></instancedMesh><instancedMesh key={'h'+count} ref={heads} args={[undefined,undefined,count*4]}><boxGeometry/><meshStandardMaterial color="#171c20" roughness={.68}/></instancedMesh><instancedMesh key={'l'+count} ref={lenses} args={[undefined,undefined,count*12]}><sphereGeometry args={[.5,12,8]}/><meshBasicMaterial color="#ffffff"/></instancedMesh></group>;
}
function TransportNetwork({traffic,paused,actors,policy,blocked,rain,labels,passenger,activities,transfer,context,citizens,operatorId,firstPerson}:{operatorId?:number;firstPerson:boolean;traffic:WorldTraffic;paused:boolean;actors:Map<string,ActorGroundPoint>;policy:number;blocked:ReadonlySet<number>;rain:number;labels:boolean;passenger:React.MutableRefObject<PathfinderPassenger|null>;activities:Map<number,CitizenPresence>;transfer:React.MutableRefObject<VirtualTransferWitness|null>;context:number;citizens:CivilizationSnapshot["citizens"]}){
 const cars=useRef<(THREE.Group|null)[]>([]),ship=useRef<THREE.Group>(null),thrusters=useRef<THREE.Group>(null),elapsed=useRef(0);
 const flight=useMemo(()=>createPathfinderFlight((Math.random()*4294967296)>>>0),[]),lastPublish=useRef(-1),lastArrival=useRef(0),nextPickup=useRef(2);const [report,setReport]=useState(flight.snapshot);
 useEffect(()=>()=>markPathfinderInactive(),[]);
 useFrame((_,delta)=>{
  if(!paused&&!document.hidden){const dt=Math.min(.1,delta);traffic.step(dt,[...actors].filter(([key])=>!(operatorId&&key==="primary")).map(([,v])=>v),policy);elapsed.current+=dt;
    let rider=passenger.current;if(rider&&(rider.context!==context||!citizens.some(a=>a.id===rider!.id&&(a.generation??0)===rider!.generation))){passenger.current=null;rider=null;}
    if(rider&&(rider.state==='pickup'||rider.state==='boarding')&&elapsed.current-rider.startedAt>90){passenger.current=null;rider=null;}
    // Boarding and disembark are acknowledged by the citizen's existing movement owner.
    if(!rider||rider.state==='pickup'||rider.state==='delivery')flight.step(dt,blocked,rain);
    const v=flight.snapshot();
    if(rider?.state==='aboard'&&flight.requestMission(rider.destination,'Citizen shuttle',`Citizen ${rider.id+1} destination`))rider.state='delivery';
    if(v.completed!==lastArrival.current){lastArrival.current=v.completed;
      if(rider?.state==='pickup'){const p=activities.get(rider.id),t=transfer.current;if(!p||!p.destination||!canPathfinderBoard(rider.pickup,p.cell,p.destination,p.generation===rider.generation,p.traveling,!!(t?.id===rider.id&&t.generation===rider.generation))){passenger.current=null;}
        else {rider.destination={...p.destination};rider.state='boarding';}}
      else if(rider?.state==='delivery')rider.state='disembark';
      else if(!rider&&v.completed>=nextPickup.current){nextPickup.current=v.completed+2;const eligible=[...activities].filter(([id,p])=>p.traveling&&p.destination&&regionValid(p.destination)&&Math.hypot(p.cell.x-p.destination.x,p.cell.z-p.destination.z)>=4&&!(transfer.current?.id===id&&transfer.current?.generation===p.generation));const choice=eligible[Math.floor(Math.random()*eligible.length)];if(choice){const [id,p]=choice;if(flight.requestMission(p.cell,'Citizen pickup',`Citizen ${id+1} pickup`))passenger.current={id,generation:p.generation,context,pickup:{...p.cell},destination:{...p.destination!},state:'pickup',startedAt:elapsed.current};}}
    }
  }
  traffic.drivers.forEach((d,i)=>{const g=cars.current[i],p=traffic.position(d);if(g){g.position.set(p.x,p.y+.015,p.z);g.rotation.y=p.yaw;}});

  if(ship.current){const v=flight.snapshot();ship.current.position.set(v.x,v.y,v.z);ship.current.rotation.set(-v.pitch,v.yaw,v.roll,"YXZ");if(thrusters.current){const power=Math.max(.18,Math.min(1.8,v.thrust*.12+v.airspeed*.07));thrusters.current.scale.set(1,1,power*(.9+.1*Math.sin(elapsed.current*13)));}if(elapsed.current-lastPublish.current>=.5){lastPublish.current=elapsed.current;publishPathfinderFlight(v);if(labels)setReport(v);}}
 });
 return <group>{traffic.drivers.map((d,i)=><group key={d.id} ref={g=>{cars.current[i]=g;}} scale={d.operator?.35:.24} visible={!(firstPerson&&operatorId===d.id)}><group scale={d.kind==="van"?[1,1.36,1.14]:d.kind==="utility"?[1.12,1.15,1.05]:[1,1,1]}><TransportBody kind="mobility" color={d.kind==="van"?"#aab6b7":d.kind==="utility"?"#a07849":['#536777','#667a89','#405c70','#878b95'][i%4]}/>{d.kind==="utility"&&<mesh position={[0,.83,-.88]}><boxGeometry args={[1.39,.4,.98]}/><meshStandardMaterial color="#374b51"/></mesh>}{d.kind==="van"&&<mesh position={[0,1.12,-.64]}><boxGeometry args={[1.47,.62,1.38]}/><meshStandardMaterial color="#aab6b7"/></mesh>}</group><mesh position={[0,1.35,.64]}><sphereGeometry args={[.075,8,6]}/><meshBasicMaterial color="#7ee9ff"/></mesh></group>)}
 <TrafficSignalHeads traffic={traffic}/>
 <group ref={ship} position={[23,8.5,-12]} scale={.64}><TransportBody kind="pathfinder"/><group position={[0,0,-2.04]} ref={thrusters}>{[-.89,.89].map(x=><group key={x} position={[x,0,0]}><mesh position={[0,0,-.38]} scale={[.24,.24,.68]}><sphereGeometry args={[1,12,8]}/><meshBasicMaterial color="#64deff" transparent opacity={.32} depthWrite={false} blending={THREE.AdditiveBlending}/></mesh><mesh position={[0,0,-.22]} scale={[.105,.105,.38]}><sphereGeometry args={[1,10,6]}/><meshBasicMaterial color="#d9fbff" transparent opacity={.9} depthWrite={false}/></mesh></group>)}</group>{labels&&<Html position={[0,1.7,0]} center distanceFactor={12} style={{pointerEvents:"none",whiteSpace:"nowrap",fontSize:"10px",background:"#142c40",color:"#ccf7ff",padding:3}}>PATHFINDER · {report.mission} · {report.destination} · {report.phase} · {report.completed} arrivals{passenger.current?` · C${passenger.current.id+1} ${passenger.current.state}`:""}</Html>}</group></group>;
}
function DriveCockpit({traffic,driver}:{traffic:WorldTraffic;driver:WorldTraffic["drivers"][number]}){
 const g=useRef<THREE.Group>(null);
 useFrame(()=>{const p=traffic.position(driver);if(g.current){g.current.position.set(p.x,p.y,p.z);g.current.rotation.y=p.yaw;}});
 return <group ref={g}><mesh position={[0,.23,.53]}><boxGeometry args={[.65,.15,.4]}/><meshStandardMaterial color="#566574" metalness={.45} roughness={.4}/></mesh>
 <mesh position={[0,.36,.29]} rotation={[.15,0,0]}><boxGeometry args={[.62,.09,.15]}/><meshStandardMaterial color="#1a242d"/></mesh>
 <mesh position={[-.11,.43,.17]} rotation={[.25,0,0]}><torusGeometry args={[.09,.013,8,24]}/><meshStandardMaterial color="#20262c"/></mesh>
 <mesh position={[-.11,.43,.18]}><boxGeometry args={[.15,.019,.018]}/><meshStandardMaterial color="#262c32"/></mesh>
 {[-1,1].map(side=><mesh key={side} position={[side*.33,.40,.45]} rotation={[.17,0,0]}><boxGeometry args={[.035,.35,.035]}/><meshStandardMaterial color="#384752"/></mesh>)}
 <Html position={[.13,.39,.30]} center distanceFactor={1.4} style={{pointerEvents:'none',whiteSpace:'nowrap',fontSize:9,color:'#97e7ff',background:'#132338'}}>VIRTUAL DRIVE</Html>
 </group>;
}
/** Local tourist stand-ins are visual-only and never enter the citizen roster.
 * Arrival and departure are derived from the existing persistent civilization tick. */
function LocalTourists({tick,labels}:{tick:number;labels:boolean}){
 const visa=worldVisitorWindow(tick);
 if(!visa.active)return null;
 const base=WORLD_ZONES[26].cell;
 return <group>{[0,1,2,3].map(i=>{const c={x:base.x+3+i,z:base.z+5},[x,y,z]=regionPosition(c);return <group key={i} position={[x,y,z]}>
 <mesh position={[0,.50,0]}><capsuleGeometry args={[.13,.41,4,8]}/><meshStandardMaterial color={['#76b9b0','#c5986f','#af8bc6','#81a4d1'][i]}/></mesh>
 <mesh position={[0,.83,0]}><sphereGeometry args={[.11,12,8]}/><meshStandardMaterial color={['#ad805e','#e2b99b','#976b50','#d0a07e'][i]}/></mesh>
 {[-1,1].map(k=><mesh key={k} position={[k*.065,.18,0]}><capsuleGeometry args={[.049,.21,4,6]}/><meshStandardMaterial color="#40505b"/></mesh>)}
 {labels&&<Html position={[0,1.15,0]} center distanceFactor={12} style={{pointerEvents:'none',whiteSpace:'nowrap',color:'#fff',background:'#285f76'}}>Local tourist · {visa.expires-tick} ticks</Html>}
 </group>;})}</group>;
}
function SeaLife({paused}:{paused:boolean}){
 const boats=useRef<THREE.Group[]>([]),fish=useRef<THREE.Group[]>([]),time=useRef(0);
 const sites=useMemo(()=>WORLD_ZONES.filter(z=>[26,28,29,31,32,34,35].includes(z.id)).map(z=>regionPosition({x:z.cell.x+12,z:z.cell.z+12})),[]);
 useFrame((_,dt)=>{if(paused)return;time.current+=Math.min(.08,dt);sites.forEach(([x,,z],i)=>{const t=time.current*.075+i,boat=boats.current[i],f=fish.current[i];if(boat){boat.position.set(x+Math.cos(t)*2.8,.13+Math.sin(t*5)*.025,z+Math.sin(t)*2.8);boat.rotation.y=-t;}if(f){f.position.set(x+Math.cos(t*1.8)*4,.06,z+Math.sin(t*1.8)*4);f.rotation.y=-t*1.8;}});});
 return <group>{sites.map(([x,,z],i)=><group key={i}>
 {i!==2&&<group ref={g=>{if(g)boats.current[i]=g;}} position={[x,.13,z]}><mesh><boxGeometry args={[.42,.20,.84]}/><meshStandardMaterial color="#ddd3b8"/></mesh><mesh position={[0,.17,-.06]}><boxGeometry args={[.28,.20,.29]}/><meshStandardMaterial color="#426d85"/></mesh><mesh position={[0,.4,-.03]}><boxGeometry args={[.027,.45,.027]}/><meshStandardMaterial color="#b48c49"/></mesh></group>}
 <group ref={g=>{if(g)fish.current[i]=g;}} position={[x,.06,z]}>{[0,1,2].map(n=><mesh key={n} position={[n*.2,0,n*.13]} scale={[.12,.04,.20]}><sphereGeometry args={[1,10,6]}/><meshStandardMaterial color="#96c5ce"/></mesh>)}</group>
 </group>)}</group>;
}
function Waterways({paused}:{paused:boolean}){const lake=regionPosition({x:-17,z:24});
 const normal=useMemo(()=>{const n=64,buf=new Uint8Array(n*n*4);for(let y=0;y<n;y++)for(let x=0;x<n;x++){const i=(y*n+x)*4;buf[i]=128+Math.round(24*Math.cos((x+y*2)*Math.PI/16));buf[i+1]=128+Math.round(20*Math.sin((y-x)*Math.PI/16));buf[i+2]=250;buf[i+3]=255;}const tex=new THREE.DataTexture(buf,n,n,THREE.RGBAFormat);tex.wrapS=tex.wrapT=THREE.RepeatWrapping;tex.repeat.set(8,8);tex.magFilter=THREE.LinearFilter;tex.minFilter=THREE.LinearFilter;tex.needsUpdate=true;return tex;},[]);
 useEffect(()=>()=>normal.dispose(),[normal]);useFrame((_,dt)=>{if(!paused&&!document.hidden){normal.offset.x=(normal.offset.x+Math.min(.1,dt)*.035)%1;normal.offset.y=(normal.offset.y+Math.min(.1,dt)*.021)%1;}});
 const [oceanX,,oceanZ]=regionPosition({x:53.5,z:122.5});
 return <group>
  <mesh position={[oceanX,.032,oceanZ]} rotation={[-Math.PI/2,0,0]}><planeGeometry args={[168*WORLD_CELL,14*WORLD_CELL]}/><meshStandardMaterial color="#387c9c" roughness={.3} metalness={.16} normalMap={normal}/></mesh>
  <mesh position={[lake[0],.025,lake[2]]} rotation={[-Math.PI/2,0,0]} scale={[5.5*WORLD_CELL,6*WORLD_CELL,1]}><circleGeometry args={[1,64]}/><meshStandardMaterial color="#438eaa" roughness={.24} metalness={.16} normalMap={normal} normalScale={new THREE.Vector2(.7,.7)}/></mesh>
  {[-70,-15,4,10,16,30,90].map(z=>{const [x,,wz]=regionPosition({x:WORLD_RIVER_X,z});return <group key={z} position={[x,.035,wz]}><mesh><boxGeometry args={[WORLD_CELL*1.1,.07,WORLD_CELL*.95]}/><meshStandardMaterial color="#af936f"/></mesh>{[-1,1].map(side=><mesh key={side} position={[0,.22,side*WORLD_CELL*.43]}><boxGeometry args={[WORLD_CELL*1.1,.045,.045]}/><meshStandardMaterial color="#785e41"/></mesh>)}</group>;})}
</group>}
/** One cube, one material, 72 instances instead of 72 independent meshes. */
function Fields(){
 const ref=useRef<THREE.InstancedMesh>(null);
 useEffect(()=>{const mesh=ref.current;if(!mesh)return;const m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),scale=new THREE.Vector3(),color=new THREE.Color();let k=0;for(let i=0;i<36;i++){const [x,y,z]=regionPosition(i<18?{x:1+i%6,z:32+Math.floor(i/6)*2}:{x:-70+(i-18)%6,z:94+Math.floor((i-18)/6)*2});m.compose(v.set(x,y+.025,z),q,scale.set(1.1,.05,1.05));mesh.setMatrixAt(k,m);mesh.setColorAt(k++,color.set('#8c734c'));for(const offset of [-.32,0,.32]){m.compose(v.set(x+offset,y+.11,z),q,scale.set(.14,.18,.82));mesh.setMatrixAt(k,m);mesh.setColorAt(k++,color.set(i%2?'#8ba94e':'#c0b260'));}}mesh.instanceMatrix.needsUpdate=true;if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;mesh.computeBoundingSphere();},[]);
 return <instancedMesh ref={ref} args={[undefined,undefined,144]}><boxGeometry args={[1,1,1]}/><meshStandardMaterial color="#ffffff" roughness={.9}/></instancedMesh>;
}

// One deterministic, reusable 256x256 texture; no downloaded assets or per-frame generation.
function terrainDetailTexture(){
 const side=256,pixels=new Uint8Array(side*side*4);
 for(let y=0;y<side;y++)for(let x=0;x<side;x++){
   const h=(Math.imul(x+31,73856093)^Math.imul(y+57,19349663))>>>0;
   const noise=(h%47)-23;
   const coarse=4*Math.sin(x*.071+y*.037)+3*Math.cos(y*.049-x*.027);
   const shade=Math.max(150,Math.min(255,Math.round(212+noise+coarse)));
   const i=(y*side+x)*4;pixels[i]=pixels[i+1]=pixels[i+2]=shade;pixels[i+3]=255;
 }
 const texture=new THREE.DataTexture(pixels,side,side,THREE.RGBAFormat);
 texture.wrapS=texture.wrapT=THREE.RepeatWrapping;texture.magFilter=THREE.LinearFilter;texture.minFilter=THREE.LinearMipmapLinearFilter;texture.generateMipmaps=true;texture.needsUpdate=true;return texture;
}
function TerrainTile({choose,tile}:{choose:(cell:GridCell)=>void;tile:readonly GridCell[]}){
 const detail=useMemo(terrainDetailTexture,[]);const maps=React.useContext(WorldMaterialContext);
 const geometry=useMemo(()=>{
  // Four vertices per tile, normalized RGB bytes and 16-bit indices; same surface and triangle count.
  const n=tile.length,positions=new Float32Array(n*4*3),colors=new Uint8Array(n*4*3),uvs=new Float32Array(n*4*2),indices=new Uint16Array(n*6),color=new THREE.Color();const indexBatches:number[][]=Array.from({length:6},()=>[]);
  if(n*4>65536)throw new RangeError('Terrain index capacity: split region before expansion');
  for(let i=0;i<n;i++){const cell=tile[i],[x,,z]=regionPosition(cell),d=WORLD_CELL/2;const corners=[[x-d,z-d],[x-d,z+d],[x+d,z+d],[x+d,z-d]];
   color.set(!inLegacyRegion(cell.x,cell.z)&&!regionRiver(cell)?worldZoneTerrainColor(cell):inVolcanoZone(cell.x,cell.z)?'#4b293b':regionLake(cell)||regionRiver(cell)&&!regionBridge(cell)?'#286b82':regionBridge(cell)?'#aa9069':regionRoad(cell)?'#62676a':regionHeight(cell.x,cell.z)>5?'#8e8a7e':regionHeight(cell.x,cell.z)>2.4?'#68754d':'#759343');
   for(let j=0;j<4;j++){const [px,pz]=corners[j],v=i*4+j;positions.set([px,regionSurfaceHeight(px,pz),pz],v*3);const shade=.95+.035*Math.sin(px*.77+pz*.31)+.025*Math.cos(pz*.61-px*.42);colors.set([color.r,color.g,color.b].map(c=>Math.round(Math.max(0,Math.min(1,c*shade))*255)),v*3);uvs.set([px/7,pz/7],v*2);}
   const base=i*4,biome=WORLD_ZONES[worldZoneId(cell.x,cell.z)-1].biome;
   const group=regionLake(cell)||regionRiver(cell)&&!regionBridge(cell)||regionalOcean(cell)||regionBridge(cell)?0:regionRoad(cell)?2:biome==='alpine'?5:biome==='arid'||biome==='coast'?4:inVolcanoZone(cell.x,cell.z)||biome==='volcanic'||biome==='mountain'||regionHeight(cell.x,cell.z)>5?3:1;
   indexBatches[group].push(base,base+1,base+2,base,base+2,base+3);
  }
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(positions,3));g.setAttribute('color',new THREE.BufferAttribute(colors,3,true));g.setAttribute('uv',new THREE.BufferAttribute(uvs,2));let cursor=0;indexBatches.forEach((batch,i)=>{if(!batch.length)return;indices.set(batch,cursor);g.addGroup(cursor,batch.length,i);cursor+=batch.length;});g.setIndex(new THREE.BufferAttribute(indices,1));g.computeVertexNormals();g.computeBoundingSphere();return g;
 },[tile]);
 useEffect(()=>()=>{geometry.dispose();detail.dispose();},[geometry,detail]);
 return <mesh geometry={geometry} receiveShadow onClick={e=>{if(e.delta>5)return;e.stopPropagation();const cell={x:Math.round(e.point.x/WORLD_CELL+(WORLD_WIDTH-1)/2),z:Math.round(e.point.z/WORLD_CELL+(WORLD_DEPTH-1)/2)};if(regionValid(cell))choose(cell);}}>{([null,'grass','asphalt','stone','sand','snow'] as const).map((key,i)=><meshStandardMaterial key={i} attach={`material-${i}`} vertexColors map={key?maps[key]??detail:detail} bumpMap={key?maps[key]??detail:detail} bumpScale={key==="asphalt"?.012:key==="stone"?.035:key==="snow"?.015:.025} roughness={key==="snow"?.82:key==="asphalt"?.88:.96}/>)}</mesh>;
}
function Terrain({choose}:{choose:(cell:GridCell)=>void}){return <group>{terrainTiles.map((tile,i)=><TerrainTile key={i} tile={tile} choose={choose}/>)}</group>;}
/** Flat-town lane markings: one mesh, original road cells only, no colliders. */
/** Existing bridge cells and regional highway lanes: one bounded static mesh.
 * No new road topology, no change to road navigation or collision. */
function BridgeInfrastructure(){
 const plots=useMemo(()=>cells.filter(c=>regionBridge(c)&&regionRoad(c)),[]);
 return <group>{plots.map(c=><group key={regionKey(c)} position={regionPosition(c)}>
  {[-1,1].map(side=><group key={side} position={[0,0,side*.53]}><mesh position={[0,.21,0]}><boxGeometry args={[WORLD_CELL,.06,.055]}/><meshStandardMaterial color="#7b8992" metalness={.4}/></mesh>
   {[-.42,.42].map(x=><mesh key={x} position={[x,.12,0]}><boxGeometry args={[.05,.25,.05]}/><meshStandardMaterial color="#5d696e"/></mesh>)}
  </group>)}
 </group>)}</group>;
}
function RoadMarkings(){
 const geometry=useMemo(()=>{
  const positions:number[]=[];const reserved=new Set(WORLD_WORK_SITES.flat().map(regionKey));
  for(const cell of cells){if(!regionRoad(cell)||regionRiver(cell)||regionLake(cell)||reserved.has(regionKey(cell)))continue;
   const ns=regionRoad({x:cell.x,z:cell.z-1})&&regionRoad({x:cell.x,z:cell.z+1}),ew=regionRoad({x:cell.x-1,z:cell.z})&&regionRoad({x:cell.x+1,z:cell.z});if(ns===ew)continue;
   const [x,,z]=regionPosition(cell),dx=ns?.022:.33,dz=ns?.33:.022;const mark=(px:number,pz:number)=>[px,regionSurfaceHeight(px,pz)+.015,pz];const a=mark(x-dx,z-dz),b=mark(x-dx,z+dz),c=mark(x+dx,z+dz),d=mark(x+dx,z-dz);positions.push(...a,...b,...c,...a,...c,...d);
  }
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(positions),3));g.computeBoundingSphere();return g;
 },[]);
 useEffect(()=>()=>geometry.dispose(),[geometry]);
 return <mesh geometry={geometry}><meshBasicMaterial color="#c5bd96"/></mesh>;
}
/** Bounded lake-surface accents, not fluid physics or a real reflection solver. */
function LakeHighlights({paused}:{paused:boolean}){
 const ref=useRef<THREE.InstancedMesh>(null),time=useRef(0);
 useEffect(()=>{const mesh=ref.current;if(!mesh)return;const [x,,z]=regionPosition({x:-17,z:24}),m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),size=new THREE.Vector3();
  for(let i=0;i<24;i++){const dx=((i%6)-2.5)*1.15,dz=(Math.floor(i/6)-1.5)*1.7;m.compose(v.set(x+dx,.04,z+dz),q,size.set(.42+(i%5)*.09,.008,.026));mesh.setMatrixAt(i,m);}mesh.instanceMatrix.needsUpdate=true;mesh.computeBoundingSphere();},[]);
 useFrame((_,dt)=>{if(!paused&&!document.hidden&&ref.current){time.current=(time.current+Math.min(.1,dt))%(2*Math.PI/1.8);const m=ref.current.material as THREE.MeshBasicMaterial;m.opacity=.36+.10*Math.sin(time.current*1.8);}});
 return <instancedMesh ref={ref} args={[undefined,undefined,24]}><boxGeometry args={[1,1,1]}/><meshBasicMaterial color="#9bd4df" transparent opacity={.46} depthWrite={false}/></instancedMesh>;
}
// Existing collision cells only. Shared trunk + two canopy batches, independent of citizen updates.
function Forest({policy,season,inspect}:{policy:WorldEnvironmentProfile;season:number;inspect?:(cell:GridCell)=>void}){
 const maps=React.useContext(WorldMaterialContext);const trunk=useRef<THREE.InstancedMesh>(null),conifers=useRef<THREE.InstancedMesh>(null),broadleaves=useRef<THREE.InstancedMesh>(null);
 const plans=useMemo(()=>forest.map(cell=>({cell,...designWorldTree(cell,policy)})),[policy]);
 const broadCount=plans.filter(p=>p.kind==='broadleaf').length;
 useEffect(()=>{const a=trunk.current,b=conifers.current,c=broadleaves.current;if(!a||!b||!c)return;
  const m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),size=new THREE.Vector3(),color=new THREE.Color();
  const greens=['#264d32','#396340','#2f5949','#537548','#244437'];
  const seasonal=[['#789b45','#508b40','#82ad51','#6a963b','#39713e'],['#396a32','#467b38','#517e39','#285e35','#698b42'],['#bc7334','#d59c40','#a8502b','#b68b35','#995b38'],['#7d8070','#989485','#706f5c','#a09b8b','#808579']][season];
  let ci=0,bi=0;
  plans.forEach((plan,i)=>{const [x,y,z]=regionPosition(plan.cell),h=plan.height,r=plan.radius;
   m.compose(v.set(x,y+h*.41,z),q,size.set(.12,h*.82,.12));a.setMatrixAt(i,m);
   for(let tier=0;tier<3;tier++){
    if(plan.kind==='conifer'){const scale=1-tier*.24;m.compose(v.set(x,y+h*(.54+tier*.20),z),q,size.set(r*scale,h*.43,r*scale));b.setMatrixAt(ci,m);b.setColorAt(ci++,color.set(greens[(plan.variant+tier)%5]));}
    else {const dx=tier===0?0:(tier===1?-.23:.23)*r,dz=tier===0?0:(tier===1?.18:-.18)*r;
     m.compose(v.set(x+dx,y+h*(tier===0?.79:.61),z+dz),q,size.set(r*(tier===0?.91:.71),h*(season===3?.15:.25),r*(tier===0?.91:.71)));
     c.setMatrixAt(bi,m);c.setColorAt(bi++,color.set(seasonal[(plan.variant+tier)%5]));}
   }
  });
  for(const mesh of [a,b,c]){mesh.instanceMatrix.needsUpdate=true;if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;mesh.computeBoundingSphere();}
 },[plans,season]);
 return <group onClick={inspect?e=>{if(e.delta>5||e.instanceId===undefined)return;const plan=e.object===trunk.current?plans[e.instanceId]:e.object===conifers.current?plans.filter(p=>p.kind==="conifer")[Math.floor(e.instanceId/3)]:e.object===broadleaves.current?plans.filter(p=>p.kind==="broadleaf")[Math.floor(e.instanceId/3)]:undefined;if(plan){e.stopPropagation();inspect(plan.cell);}}:undefined}><instancedMesh castShadow receiveShadow ref={trunk} args={[undefined,undefined,plans.length]}><cylinderGeometry args={[.65,1,1,8]}/><meshStandardMaterial color="#64503d" map={maps.bark??null} bumpMap={maps.bark??null} bumpScale={.035} roughness={.98}/></instancedMesh><instancedMesh castShadow receiveShadow ref={conifers} args={[undefined,undefined,(plans.length-broadCount)*3]}><coneGeometry args={[1,1,16]}/><meshStandardMaterial color="#ffffff" map={maps.foliage??null} bumpMap={maps.foliage??null} bumpScale={.014} roughness={.86}/></instancedMesh><instancedMesh castShadow receiveShadow ref={broadleaves} args={[undefined,undefined,broadCount*3]}><sphereGeometry args={[1,16,10]}/><meshStandardMaterial color="#ffffff" map={maps.foliage??null} bumpMap={maps.foliage??null} bumpScale={.014} roughness={.86}/></instancedMesh></group>;
}
/** A visual projection of the existing utility clock, not a second weather engine. */
function WorldSunLight({sun,day,cover,shadowSize}:{sun:[number,number,number];day:number;cover:number;shadowSize:number}){
 const light=useRef<THREE.DirectionalLight>(null);
 const {scene,camera}=useThree();
 const target=useMemo(()=>new THREE.Object3D(),[]);
 const direction=useMemo(()=>new THREE.Vector3(),[]);
 const point=useMemo(()=>new THREE.Vector3(),[]);
 useEffect(()=>{scene.add(target);return()=>{scene.remove(target);};},[scene,target]);
 useEffect(()=>{const l=light.current;if(l){l.shadow.map?.dispose();l.shadow.map=null;l.shadow.needsUpdate=true;}},[shadowSize]);
 useFrame(()=>{
  const l=light.current;if(!l)return;
  camera.getWorldDirection(direction);
  const distance=direction.y<-.08?THREE.MathUtils.clamp((camera.position.y-.1)/-direction.y,0,28):8;
  point.copy(camera.position).addScaledVector(direction,distance);
  target.position.set(Math.round(point.x*2)/2,0,Math.round(point.z*2)/2);
  target.updateMatrixWorld();
  l.position.set(target.position.x+sun[0],sun[1],target.position.z+sun[2]);
 });
 return <directionalLight ref={light} target={target} castShadow={shadowSize>0&&day>.10} position={sun}
   intensity={.18+day*(1.65-cover*.55)} color={day<.42?'#ffd6a2':'#fff5e5'}
   shadow-mapSize-width={Math.max(512,shadowSize)} shadow-mapSize-height={Math.max(512,shadowSize)}
   shadow-camera-near={.5} shadow-camera-far={150} shadow-camera-left={-18} shadow-camera-right={18}
   shadow-camera-top={18} shadow-camera-bottom={-18} shadow-bias={-.00015} shadow-normalBias={.025} shadow-radius={2}/>;
}
function SkyWorld({paused,environment,shadowSize}:{paused:boolean;environment:ReturnType<typeof sampleWorldEnvironment>;shadowSize:number}){
 const cloud=useRef<THREE.InstancedMesh>(null),day=environment.daylight,cover=environment.weather.cover;
 const sky=day<.12?'#263951':day<.42?'#9b95a0':cover>.65?'#899eae':'#9bc9e5';
 const fog=day<.12?'#34485e':cover>.65?'#a1afb5':'#bacfdc';
 const sunAngle=Math.PI*(environment.day-12)/24;
 const sun:[number,number,number]=[Math.cos(sunAngle)*55,Math.max(6,day*58),24];
 useEffect(()=>{const mesh=cloud.current;if(!mesh)return;const m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),scale=new THREE.Vector3(3.5,1.15,1.9);for(let i=0;i<12;i++)for(let j=0;j<3;j++){m.compose(v.set(-65+(i%6)*24+j*2.4,15+(i%3)*2+j%2*.6,-43+Math.floor(i/6)*60),q,scale);mesh.setMatrixAt(i*3+j,m);}mesh.instanceMatrix.needsUpdate=true;mesh.computeBoundingSphere();},[]);
 useFrame((_,dt)=>{if(!paused&&cloud.current&&!document.hidden)cloud.current.position.x=((cloud.current.position.x+Math.min(dt,.1)*(.12+environment.weather.wind*.07)+14)%28)-14;});
 return <><color attach="background" args={[sky]}/><fog attach="fog" args={[fog,environment.weather.fog?7:55-cover*18,environment.weather.fog?56:250-cover*65]}/><hemisphereLight args={[day<.12?'#94acd0':'#e4edf5','#354532',.55+day*.65]}/><ambientLight intensity={.22+day*.12} color="#dce8ff"/><WorldSunLight sun={sun} day={day} cover={cover} shadowSize={shadowSize}/><directionalLight position={[-sun[0],16,-24]} intensity={.09+(1-day)*.18} color="#b2c8eb"/><mesh position={sun} visible={day>.14&&cover<.8}><sphereGeometry args={[2.1,16,12]}/><meshBasicMaterial color={day<.42?'#ffd2a0':'#fff4cc'} fog={false}/></mesh><mesh position={[0,-.6,0]} rotation={[-Math.PI/2,0,0]}><planeGeometry args={[650,650]}/><meshStandardMaterial color="#789360"/></mesh><instancedMesh ref={cloud} args={[undefined,undefined,36]}><sphereGeometry args={[1,10,7]}/><meshBasicMaterial color={day<.12?'#66768d':cover>.65?'#b6c0ca':'#eef4f8'}/></instancedMesh></>;
}
function Wildlife({paused,blocked,actors}:{paused:boolean;blocked:ReadonlySet<number>;actors:Map<string,ActorGroundPoint>}){
 const maps=React.useContext(WorldMaterialContext);const herd=useMemo(()=>createWildlifeCohort(blocked),[]),clock=useRef(new WorldFixedStep());
 const roots=useRef<(THREE.Group|null)[]>([]),bodies=useRef<(THREE.Group|null)[]>([]),heads=useRef<(THREE.Group|null)[]>([]),tails=useRef<(THREE.Group|null)[]>([]),hips=useRef<(THREE.Group|null)[]>([]),knees=useRef<(THREE.Group|null)[]>([]);
 const assets=useMemo(()=>({round:new THREE.SphereGeometry(1,12,8),box:new THREE.BoxGeometry(1,1,1),fur:[new THREE.MeshStandardMaterial({color:'#98754f',roughness:.89}),new THREE.MeshStandardMaterial({color:'#cbb691',roughness:.92}),new THREE.MeshStandardMaterial({color:'#695545',roughness:.91})],dark:new THREE.MeshStandardMaterial({color:'#44362c',roughness:.9}),eye:new THREE.MeshStandardMaterial({color:'#15181a',roughness:.45})}),[]);
 useEffect(()=>{for(const a of herd)actors.set(`wildlife-${a.id}`,a);return()=>{for(const a of herd)if(actors.get(`wildlife-${a.id}`)===a)actors.delete(`wildlife-${a.id}`);assets.round.dispose();assets.box.dispose();assets.fur.forEach(m=>m.dispose());assets.dark.dispose();assets.eye.dispose();};},[herd,actors,assets]);
 useEffect(()=>{for(const m of assets.fur){m.map=maps.fur??null;m.bumpMap=maps.fur??null;m.bumpScale=.015;m.needsUpdate=true;}},[assets,maps.fur]);
 useFrame((_,dt)=>{clock.current.advance(dt,!paused&&!document.hidden,step=>{for(const a of herd)advanceWildlife(a,step,blocked,actors);});if(paused||document.hidden)return;for(const a of herd){const i=a.id,g=roots.current[i];if(!g)continue;g.position.set(a.x,regionSurfaceHeight(a.x,a.z),a.z);g.rotation.y=a.yaw;const body=bodies.current[i],head=heads.current[i],tail=tails.current[i];if(body)body.position.y=.025*Math.abs(Math.sin(a.phase))*Math.min(1,a.speed/.58);if(head)head.rotation.x=a.grazing?.65+.12*Math.sin(a.age*3):.06*Math.sin(a.age*2);if(tail)tail.rotation.y=.22*Math.sin(a.age*2.4);for(let leg=0;leg<4;leg++){const gait=wildlifeGait(a,leg),hip=hips.current[i*4+leg],knee=knees.current[i*4+leg];if(hip){hip.rotation.x=gait.hip;hip.position.y=.43+gait.lift;}if(knee)knee.rotation.x=-gait.knee;}}});
 return <group>{herd.map(a=>{const i=a.id,fur=assets.fur[i%3];return <group key={i} ref={g=>{roots.current[i]=g;}} position={[a.x,regionSurfaceHeight(a.x,a.z),a.z]} scale={[.91+(i%5)*.045,.93+(i%4)*.045,.96+(i%3)*.045]}>
  <group ref={g=>{bodies.current[i]=g;}}><mesh geometry={assets.round} material={fur} position={[0,.48,0]} scale={[.23,.21,.43]}/><mesh geometry={assets.round} material={fur} position={[0,.46,-.29]} scale={[.22,.20,.18]}/><mesh geometry={assets.round} material={fur} position={[0,.51,.29]} scale={[.20,.21,.19]}/>
   <group ref={g=>{heads.current[i]=g;}} position={[0,.56,.29]}><mesh geometry={assets.round} material={fur} position={[0,.10,.09]} rotation={[.5,0,0]} scale={[.115,.24,.12]}/><mesh geometry={assets.round} material={fur} position={[0,.25,.22]} scale={[.13,.125,.19]}/><mesh geometry={assets.round} material={assets.dark} position={[0,.21,.36]} scale={[.10,.075,.10]}/>{[-1,1].map(side=><group key={side}><mesh geometry={assets.round} material={fur} position={[side*.12,.36,.15]} rotation={[0,0,-side*.68]} scale={[.055,.13,.055]}/><mesh geometry={assets.round} material={assets.eye} position={[side*.116,.27,.25]} scale={[.027,.028,.027]}/></group>)}</group>
   <group ref={g=>{tails.current[i]=g;}} position={[0,.58,-.38]}><mesh geometry={assets.round} material={fur} position={[0,-.06,-.09]} rotation={[.6,0,0]} scale={[.065,.08,.15]}/></group>
  </group>{[-1,1].flatMap((side,j)=>[-1,1].map((end,k)=>{const leg=j*2+k;return <group key={leg} ref={g=>{hips.current[i*4+leg]=g;}} position={[side*.145,.43,end*.27]}><mesh geometry={assets.round} material={fur} position={[0,-.105,0]} scale={[.067,.145,.071]}/><group ref={g=>{knees.current[i*4+leg]=g;}} position={[0,-.205,0]}><mesh geometry={assets.round} material={fur} position={[0,-.085,0]} scale={[.045,.115,.048]}/><mesh geometry={assets.box} material={assets.dark} position={[0,-.188,.025]} scale={[.085,.07,.12]}/></group></group>;}))}</group>;})}</group>;
}
/** A single bounded line batch for local visual precipitation; no fluid or physical weather solver. */
function SkyAndLakeFauna({paused}:{paused:boolean}){
 const birds=useRef<(THREE.Group|null)[]>([]),fish=useRef<(THREE.Group|null)[]>([]),wings=useRef<(THREE.Group|null)[]>([]),tails=useRef<(THREE.Group|null)[]>([]),elapsed=useRef(0),acc=useRef(0);
 const assets=useMemo(()=>({body:new THREE.SphereGeometry(1,9,6),box:new THREE.BoxGeometry(1,1,1),bird:new THREE.MeshStandardMaterial({color:'#aeb5bb'}),wing:new THREE.MeshStandardMaterial({color:'#485967'}),fish:new THREE.MeshStandardMaterial({color:'#b9d9cb',metalness:.25,roughness:.45})}),[]);
 useEffect(()=>()=>{assets.body.dispose();assets.box.dispose();assets.bird.dispose();assets.wing.dispose();assets.fish.dispose();},[assets]);
 useFrame((_,dt)=>{if(paused||document.hidden)return;const d=Math.min(.1,Math.max(0,dt));elapsed.current+=d;acc.current+=d;if(acc.current<.05)return;acc.current=0;
  for(let i=0;i<WORLD_SKY_BIRDS;i++){const a=sampleWorldFauna('bird',i,elapsed.current),g=birds.current[i];if(g){g.position.set(a.x,a.y,a.z);g.rotation.y=a.yaw;}for(const side of [-1,1]){const w=wings.current[i*2+(side===1?1:0)];if(w)w.rotation.z=side*a.stroke;}}
  for(let i=0;i<WORLD_SURFACE_FISH;i++){const a=sampleWorldFauna('fish',i,elapsed.current),g=fish.current[i];if(g){g.position.set(a.x,a.y,a.z);g.rotation.y=a.yaw;}if(tails.current[i])tails.current[i]!.rotation.y=a.stroke;}});
 const initial=(kind:'bird'|'fish',id:number):[number,number,number]=>{const a=sampleWorldFauna(kind,id,0);return [a.x,a.y,a.z];};
 return <group>{Array.from({length:WORLD_SKY_BIRDS},(_,i)=><group key={`bird-${i}`} ref={g=>{birds.current[i]=g;}} position={initial('bird',i)}><mesh geometry={assets.body} material={assets.bird} scale={[.13,.13,.32]}/><mesh geometry={assets.body} material={assets.bird} position={[0,.07,.24]} scale={[.09,.08,.11]}/>{[-1,1].map(side=><group key={side} ref={g=>{wings.current[i*2+(side===1?1:0)]=g;}} position={[side*.10,0,0]}><mesh geometry={assets.body} material={assets.wing} position={[side*.22,0,-.03]} scale={[.29,.035,.12]}/></group>)}<mesh geometry={assets.body} material={assets.wing} position={[0,0,-.30]} scale={[.11,.03,.13]}/></group>)}{Array.from({length:WORLD_SURFACE_FISH},(_,i)=><group key={`fish-${i}`} ref={g=>{fish.current[i]=g;}} position={initial('fish',i)}><mesh geometry={assets.body} material={assets.fish} scale={[.065,.06,.18]}/><group ref={g=>{tails.current[i]=g;}} position={[0,0,-.14]}><mesh geometry={assets.body} material={assets.fish} position={[0,0,-.05]} scale={[.095,.045,.08]}/></group></group>)}</group>;
}
function WorldRain({paused,amount,snow=false,wind=0}:{paused:boolean;amount:number;snow?:boolean;wind?:number}){
 const camera=useThree(s=>s.camera),clock=useRef(0),count=192;
 const data=useMemo(()=>{const array=new Float32Array(count*6),attribute=new THREE.BufferAttribute(array,3),geometry=new THREE.BufferGeometry();geometry.setAttribute('position',attribute);return {array,attribute,geometry};},[]);
 useEffect(()=>()=>data.geometry.dispose(),[data]);
 useFrame((_,dt)=>{if(paused||document.hidden||amount<=0)return;clock.current+=Math.min(.1,Math.max(0,dt));const cx=camera.position.x,cz=camera.position.z,cy=camera.position.y;for(let i=0;i<count;i++){const x=cx+((i*73%193)/193-.5)*24,z=cz+((i*97%197)/197-.5)*24,y=cy-6+((i*.619-clock.current*(snow?1.25:6+amount*3))%14+14)%14;const floor=regionSurfaceHeight(x,z),top=Math.max(floor+.18,y),fall=y>=floor+.18?1:0;data.array.set([x,top,z,x+(snow?.09:.11+wind*.016)*fall,top+(snow?.08:.58)*fall,z+.04*fall],i*6);}data.attribute.needsUpdate=true;});
 return amount>0?<lineSegments geometry={data.geometry} frustumCulled={false}><lineBasicMaterial color={snow?"#ffffff":"#bfd9e7"} transparent opacity={.14+Math.min(1,amount)*.24} depthWrite={false}/></lineSegments>:null;
}
/** Original regional plaza surfaces and equipment markers, no collision or host authority. */
/** Decorative ground cover sampled from existing walkable land. No new obstacle geometry. */
function GroundCover({blocked,season}:{blocked:ReadonlySet<number>;season:number}){
 const ref=useRef<THREE.InstancedMesh>(null);
 const plans=useMemo(()=>cells.filter(c=>!regionTown(c)&&!regionRoad(c)&&!blocked.has(regionKey(c))&&!regionLake(c)&&!regionRiver(c)&&((Math.imul(c.x+113,73856093)^Math.imul(c.z+121,19349663))>>>0)%11===0).slice(0,420),[blocked]);
 useEffect(()=>{const mesh=ref.current;if(!mesh)return;const m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),size=new THREE.Vector3(),color=new THREE.Color(),palette=season===2?['#ba9b55','#a77c41','#6e8548']:season===3?['#b2b59a','#77856d','#8e9277']:['#92ac51','#669c49','#b7bb66'];plans.forEach((c,i)=>{const [x,y,z]=regionPosition(c);const h=.10+(i%5)*.018;m.compose(v.set(x+.17,y+h*.42,z-.14),q,size.set(.19+(i%3)*.045,h,.24));mesh.setMatrixAt(i,m);mesh.setColorAt(i,color.set(palette[i%3]));});mesh.instanceMatrix.needsUpdate=true;if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;mesh.computeBoundingSphere();},[plans,season]);
 return <instancedMesh ref={ref} args={[undefined,undefined,plans.length]}><sphereGeometry args={[1,6,4]}/><meshStandardMaterial color="#ffffff" roughness={.95}/></instancedMesh>;
}
/** River ripple highlights follow existing water cells. Animation is visual, not fluid simulation. */
function RiverRipples({paused}:{paused:boolean}){
 const ref=useRef<THREE.InstancedMesh>(null),elapsed=useRef(0),sample=useRef(0);
 const river=useMemo(()=>cells.filter(c=>regionRiver(c)&&!regionBridge(c)),[]),scratch=useMemo(()=>({m:new THREE.Matrix4(),v:new THREE.Vector3(),q:new THREE.Quaternion(),s:new THREE.Vector3()}),[]);
 const update=(time:number)=>{const mesh=ref.current;if(!mesh)return;const {m,v,q,s}=scratch;river.forEach((c,i)=>{const [x,y,z]=regionPosition(c),offset=.19*Math.sin(time*.9+i*.8);m.compose(v.set(x+offset,y+.026,z),q,s.set(.26+(i%3)*.06,.005,.024));mesh.setMatrixAt(i,m);});mesh.instanceMatrix.needsUpdate=true;};
 useEffect(()=>{update(0);ref.current?.computeBoundingSphere();},[river]);
 useFrame((_,dt)=>{if(paused||document.hidden)return;const bounded=Math.min(.1,Math.max(0,dt));elapsed.current+=bounded;sample.current+=bounded;if(sample.current>=.1){sample.current=0;update(elapsed.current);}});
 return <instancedMesh ref={ref} args={[undefined,undefined,river.length]} frustumCulled={false}><boxGeometry args={[1,1,1]}/><meshBasicMaterial color="#7eb8ce" transparent opacity={.45} depthWrite={false}/></instancedMesh>;
}
function RegionalPlazas(){
 const paving=useRef<THREE.InstancedMesh>(null),signs=useRef<THREE.InstancedMesh>(null);
 const plans=useMemo(()=>REGIONAL_FACILITIES.map(f=>({f,site:REGION_SITES.find(s=>s.id===f.id)!})),[]);
 useEffect(()=>{const a=paving.current,b=signs.current;if(!a||!b)return;const m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),size=new THREE.Vector3(),color=new THREE.Color();
  plans.forEach(({site},i)=>{const [x,y,z]=regionPosition(site.cell);m.compose(v.set(x,y+.026,z),q,size.set(.88,.035,.88));a.setMatrixAt(i,m);a.setColorAt(i,color.set(['#81735d','#628d9a','#a49a68','#7e858a','#b5b3a1','#737c99'][i%6]));for(let j=0;j<2;j++){m.compose(v.set(x+(j? .31:-.31),y+.09,z-.32),q,size.set(.13,.12,.13));b.setMatrixAt(i*2+j,m);b.setColorAt(i*2+j,color.set('#b9d0d4'));}});for(const obj of [a,b]){obj.instanceMatrix.needsUpdate=true;if(obj.instanceColor)obj.instanceColor.needsUpdate=true;obj.computeBoundingSphere();}},[plans]);
 return <group><instancedMesh ref={paving} args={[undefined,undefined,plans.length]}><boxGeometry args={[1,1,1]}/><meshStandardMaterial color="#ffffff" roughness={.85}/></instancedMesh><instancedMesh ref={signs} args={[undefined,undefined,plans.length*2]}><boxGeometry args={[1,1,1]}/><meshStandardMaterial color="#ffffff" metalness={.15}/></instancedMesh></group>;
}
/** Seed infrastructure. No host execution, cargo delivery or physical energy claim. */
/** Single scene projection of the existing academy; opening the stadium does not create a new match. */
function WorldLightcycleStadium({paused,labels,onInspect}:{paused:boolean;labels:boolean;onInspect?:(id:string)=>void}){
 const origin=useMemo(()=>regionPosition({x:-246,z:-135}),[]),trails=useRef<THREE.InstancedMesh>(null),riderRefs=useRef<(THREE.Group|null)[]>([]),last=useRef(""),elapsed=useRef(0),dummy=useMemo(()=>new THREE.Object3D(),[]),color=useMemo(()=>new THREE.Color(),[]);
 const [info,setInfo]=useState("Waiting for local academy");
 const [near,setNear]=useState(false);
 useFrame(({camera},dt)=>{
  elapsed.current+=dt;if(elapsed.current<.07)return;elapsed.current=0;
  const close=Math.hypot(camera.position.x-origin[0],camera.position.y-origin[1],camera.position.z-origin[2])<120;
  setNear(old=>old===close?old:close);if(!close||paused||!trails.current)return;
  const a=getWorldArenaSnapshot();if(!a)return;const key=a.round+":"+a.tick;if(key===last.current)return;last.current=key;
  const mesh=trails.current;let n=0;for(let j=0;j<a.cells.length;j++){const value=a.cells[j];if(!value)continue;dummy.position.set((j%a.cols-(a.cols-1)/2)*.58,.21,(Math.floor(j/a.cols)-(a.rows-1)/2)*.58);dummy.updateMatrix();mesh.setMatrixAt(n,dummy.matrix);mesh.setColorAt(n,color.set(a.riders[value-1]?.color??"#7596ad"));n++;}
  mesh.count=n;mesh.instanceMatrix.needsUpdate=true;if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;
  a.riders.forEach((r,i)=>{const g=riderRefs.current[i];if(!g)return;g.visible=r.alive;g.position.set((r.x-(a.cols-1)/2)*.58,.51,(r.y-(a.rows-1)/2)*.58);g.rotation.y=-r.dir*Math.PI/2;g.traverse(o=>{if(o instanceof THREE.Mesh&&o.name==='stadium-rider'){(o.material as THREE.MeshStandardMaterial).color.set(r.color);(o.material as THREE.MeshStandardMaterial).emissive.set(r.color);}});});
  if(a.tick%8===0||a.winner>=0)setInfo("Round "+a.round+" · tick "+a.tick+" · "+a.riders.filter(r=>r.alive).length+" active");
 });
 return <group position={origin} onClick={onInspect?e=>{if(e.delta<=5){e.stopPropagation();onInspect("zone-lightcycle_stadium");}}:undefined}>
  <mesh position={[0,.05,0]} receiveShadow><boxGeometry args={[35,.12,24]}/><meshStandardMaterial color="#183342" metalness={.25}/></mesh>
  <mesh position={[0,.13,0]}><boxGeometry args={[29.2,.05,18.7]}/><meshStandardMaterial color="#15212c"/></mesh>
  <gridHelper args={[29,50,"#4d6d85","#29455a"]} position={[0,.17,0]} scale={[1,1,18.56/29]}/>
  {[-1,1].map(side=><group key={side}>
   <mesh position={[side*17,1.25,0]}><boxGeometry args={[.65,2.5,24]}/><meshStandardMaterial color="#526a7a"/></mesh>
   {(side===-1?[-9.4,9.4]:[0]).map(x=><mesh key={x} position={[x,1.25,side*11.7]}><boxGeometry args={[side===-1?15.2:34,2.5,.65]}/><meshStandardMaterial color="#526a7a"/></mesh>)}
   <mesh position={[side*16.4,.45,0]}><boxGeometry args={[2.3,.9,20.8]}/><meshStandardMaterial color="#334d60"/></mesh>
   <mesh position={[side*16.7,2.55,0]}><boxGeometry args={[.2,.13,23.5]}/><meshBasicMaterial color="#49ceda"/></mesh>
   <mesh position={[0,2.55,side*11.7]}><boxGeometry args={[34,.13,.2]}/><meshBasicMaterial color="#49ceda"/></mesh>
   {[0,1,2].map(row=><mesh key={row} position={[0,.28+row*.36,side*(9.65+row*.64)]}><boxGeometry args={[29,.34,.57]}/><meshStandardMaterial color={row%2?"#445969":"#718798"}/></mesh>)}
  </group>)}
  <instancedMesh ref={trails} args={[undefined,undefined,1600]} count={0} frustumCulled={false}><boxGeometry args={[.55,.16,.55]}/><meshStandardMaterial color="white" emissive="#274753" emissiveIntensity={.4}/></instancedMesh>
  {Array.from({length:6},(_,i)=><group key={i} visible={false} ref={g=>{riderRefs.current[i]=g;}}>
   <mesh name="stadium-rider"><boxGeometry args={[.74,.29,.41]}/><meshStandardMaterial color="#e5f1fa" emissive="#3aaaba" emissiveIntensity={.6}/></mesh>
   <mesh position={[.13,.19,0]}><boxGeometry args={[.26,.14,.28]}/><meshStandardMaterial color="#eefaff"/></mesh>
   {[-.23,.23].map(x=><mesh key={x} rotation={[Math.PI/2,0,0]} position={[x,-.14,0]}><cylinderGeometry args={[.17,.17,.43,10]}/><meshStandardMaterial color="#152331"/></mesh>)}
  </group>)}
  {(labels||near)&&<Html position={[0,3.9,-11.7]} center distanceFactor={25} style={{pointerEvents:"none",whiteSpace:"nowrap",background:"#142b3deb",color:"#baf2ff",padding:5}}>ZONE 36 · LIGHTCYCLE STADIUM · {info}</Html>}
 </group>;
}
function R11RegionalVenues({paused,labels}:{paused:boolean;labels:boolean}){
 const aircraft=useRef<(THREE.Group|null)[]>([]),wheel=useRef<THREE.Group>(null),clock=useRef(0);
 useFrame((_,dt)=>{if(!paused)clock.current+=Math.min(dt,.1);if(wheel.current)wheel.current.rotation.z=clock.current*.16;
  for(let i=0;i<3;i++){const p=sampleR11Aircraft(clock.current,i),g=aircraft.current[i];if(g){g.position.set(p.x,p.y,p.z);g.rotation.y=p.yaw;}}
 });
 const box=(p:[number,number,number],size:[number,number,number],color:string,key:string)=> <mesh key={key} position={p}><boxGeometry args={size}/><meshStandardMaterial color={color}/></mesh>;
 return <group>
 {R11_AIRPORTS.map(a=><group key={a.zone} position={regionPosition(a.cell)}>
  {box([0,.05,0],[27,.10,6.6],"#3e4850","runway")}
  {Array.from({length:12},(_,i)=>box([-12+i*2.1,.12,0],[1.1,.02,.13],"#f5e9bd","line"+i))}
  {[-1,1].flatMap(side=>Array.from({length:12},(_,i)=><mesh key={side+":"+i} position={[-12+i*2.1,.14,side*3.05]}><boxGeometry args={[.12,.14,.12]}/><meshBasicMaterial color="#c4e7ff"/></mesh>))}
  {box([3,.95,-4.8],[9,1.9,2.5],"#b9c9cd","terminal")}{box([3,1.35,-3.48],[8,.55,.09],"#32728b","glass")}
  {box([-7,1.7,-4.9],[1.2,3.4,1.2],"#798995","tower")}{box([-7,3.6,-4.9],[1.9,.8,1.9],"#3c809e","cab")}
  {labels&&<Html position={[0,4.2,0]} center distanceFactor={24} style={{pointerEvents:"none",color:"white",background:"#173746",whiteSpace:"nowrap"}}>{WORLD_ZONES[a.zone-1].name} · RUNWAY</Html>}
 </group>)}
 {Array.from({length:3},(_,i)=><group key={i} ref={g=>{aircraft.current[i]=g;}}>
  <mesh rotation={[Math.PI/2,0,0]}><capsuleGeometry args={[.31,2.5,6,12]}/><meshStandardMaterial color={["#e7ecf0","#b4c8dd","#e7dfb8"][i]}/></mesh>
  {box([0,.02,-.15],[3.3,.12,.7],"#d5dadd","wings")}{box([0,.02,-1.08],[1.3,.12,.4],"#c0c9ce","tail")}{box([0,.42,-1.15],[.12,.82,.55],"#638aa5","fin")}{box([0,.12,1.1],[.45,.31,.36],"#294958","cockpit")}
  {[-.7,.7].map(x=><mesh key={x} position={[x,-.15,-.25]} rotation={[Math.PI/2,0,0]}><cylinderGeometry args={[.18,.18,.59,12]}/><meshStandardMaterial color="#566d7c"/></mesh>)}
 </group>)}
 <group position={regionPosition({x:-234,z:103})}>
  {box([0,.04,0],[16,.08,16],"#c6b48f","plaza")}
  {box([-4,2.3,0],[.35,4.6,.35],"#6c7684","support")}{box([4,2.3,0],[.35,4.6,.35],"#6c7684","support2")}
  <group ref={wheel} position={[0,5,0]}><mesh><torusGeometry args={[4,.15,8,40]}/><meshStandardMaterial color="#d88f54"/></mesh>
   {Array.from({length:10},(_,i)=>{const a=i*Math.PI/5;return <group key={i} rotation={[0,0,a]}>{box([0,2,0],[.08,4,.08],"#8b9eaa","spoke")}{box([0,4,0],[.9,.65,.9],["#d88f54","#62b3c2","#bf7591"][i%3],"gondola")}</group>;})}
  </group>
  {[-1,1].map(side=><group key={side} position={[side*5,0,5]}>{box([0,.7,0],[2.4,1.4,1.8],"#ead9bc","stall")}<mesh position={[0,1.6,0]} rotation={[0,Math.PI/4,0]}><coneGeometry args={[1.65,.7,4]}/><meshStandardMaterial color={side===1?"#d48a65":"#548ea0"}/></mesh></group>)}
  {labels&&<Html position={[0,10,0]} center distanceFactor={24} style={{pointerEvents:"none",color:"white",background:"#173746"}}>ZONE 39 · THEME PARK</Html>}
 </group>
 <group position={regionPosition({x:-246,z:170})}>{box([0,.45,4],[3.2,.9,2.4],"#786b4d","wetland research station")}{box([0,.95,4],[3.5,.17,2.7],"#425c48","roof")}</group>
 </group>;
}
function NineZoneLandmarks({labels,onInspect}:{labels:boolean;onInspect?:(id:string)=>void}){
 const place=(x:number,z:number)=>regionPosition({x,z});
 return <group>
  <group position={place(90,98)} onClick={onInspect?e=>{if(e.delta<=5){e.stopPropagation();onInspect("regional-airport");}}:undefined}>
   <mesh position={[3.6,.045,0]}><boxGeometry args={[3.1,.07,16]}/><meshStandardMaterial color="#343b43"/></mesh>
   {Array.from({length:8},(_,i)=><mesh key={i} position={[3.6,.09,-7+i*2]}><boxGeometry args={[.13,.012,1]}/><meshBasicMaterial color="#f3e4b2"/></mesh>)}
   {labels&&<Html position={[3.6,1.7,0]} center distanceFactor={15} style={{pointerEvents:'none',color:'white',background:'#173746',whiteSpace:'nowrap',fontSize:'10px'}}>REGIONAL AIRPORT · RUNWAY</Html>}
  </group>
  <group position={place(90,108)} onClick={onInspect?e=>{if(e.delta<=5){e.stopPropagation();onInspect("regional-airport");}}:undefined}>
   <mesh position={[0,.06,0]}><cylinderGeometry args={[1.5,1.5,.12,24]}/><meshStandardMaterial color="#545b66"/></mesh>
   {labels&&<Html position={[0,.8,0]} center distanceFactor={15} style={{pointerEvents:'none',color:'white',background:'#173746',whiteSpace:'nowrap',fontSize:'10px'}}>SPACEPORT · LAUNCH PAD</Html>}
  </group>
  <group position={place(6,114)} onClick={onInspect?e=>{if(e.delta<=5){e.stopPropagation();onInspect("maritime-port");}}:undefined}>
   <mesh position={[0,.09,4]}><boxGeometry args={[4,.15,7]}/><meshStandardMaterial color="#9f9781"/></mesh>
   {[-1,1].map(side=><group key={side} position={[side*3,.22,5]}><mesh><boxGeometry args={[1.8,.5,5]}/><meshStandardMaterial color="#324a57"/></mesh><mesh position={[0,.42,-1.4]}><boxGeometry args={[1.1,.55,1.1]}/><meshStandardMaterial color="#d9dfde"/></mesh>{[0,1,2].map(i=><mesh key={i} position={[0,.42,.1+i*.7]}><boxGeometry args={[1.3,.4,.6]}/><meshStandardMaterial color={['#ad6146','#527e94','#d3a452'][i]}/></mesh>)}</group>)}
   {labels&&<Html position={[0,1.4,0]} center distanceFactor={15} style={{pointerEvents:'none',color:'white',background:'#173746',whiteSpace:'nowrap',fontSize:'10px'}}>MARITIME CARGO PORT</Html>}
  </group>
  {WORLD_ZONES.filter(z=>z.id!==5).map(zone=><group key={zone.id} position={place(zone.cell.x,zone.cell.z)}>{labels&&<Html position={[0,2.3,0]} center distanceFactor={22} style={{pointerEvents:'none',whiteSpace:'nowrap',color:'#fff',background:'#173746ee',fontSize:'12px',padding:4}}>{zone.id} · {zone.name}</Html>}</group>)}
 </group>;
}
function RoadLights({daylight}:{daylight:number}){
 const posts=useRef<THREE.InstancedMesh>(null),lamps=useRef<THREE.InstancedMesh>(null);
 const sites=useMemo(()=>cells.filter(c=>regionTown(c)&&regionRoad(c)&&!regionRiver(c)&&regionHashForLamp(c)).slice(0,48),[]);
 useEffect(()=>{if(!posts.current||!lamps.current)return;const m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),s=new THREE.Vector3();sites.forEach((c,i)=>{const [x,y,z]=regionPosition(c);m.compose(v.set(x+.42,y+.48,z+.42),q,s.set(.055,.96,.055));posts.current!.setMatrixAt(i,m);m.compose(v.set(x+.42,y+.99,z+.42),q,s.set(.19,.09,.19));lamps.current!.setMatrixAt(i,m);});for(const mesh of [posts.current,lamps.current]){mesh.instanceMatrix.needsUpdate=true;mesh.computeBoundingSphere();}},[sites]);
 return <group><instancedMesh ref={posts} args={[undefined,undefined,sites.length]}><boxGeometry args={[1,1,1]}/><meshStandardMaterial color="#4c5360"/></instancedMesh><instancedMesh ref={lamps} args={[undefined,undefined,sites.length]}><boxGeometry args={[1,1,1]}/><meshStandardMaterial color="#f4d6a0" emissive="#ffd288" emissiveIntensity={Math.max(0,1-daylight)*1.7}/></instancedMesh></group>;
}
function regionHashForLamp(c:GridCell){return (c.x*7+c.z*11)%5===0;}
function CityBuildings({buildings,era,construction,daylight=1,cutaway,onInspect}:{onInspect?:(key:string)=>void;cutaway?:string;daylight?:number;buildings:{cell:GridCell;faction:number;kind?:string}[];era:number;construction:WorldConstructionProfile}){
 const maps=React.useContext(WorldMaterialContext);
 type Part={p:[number,number,number];size:[number,number,number];color:string;key:string};
 const batches=useMemo(()=>{const shell:Part[]=[],glass:Part[]=[],trim:Part[]=[],windows:Part[]=[],roofParts:Part[]=[];for(const {cell,faction,kind} of buildings){
  const [x,y,z]=regionPosition(cell),d=designWorldBuilding(cell,faction,era,kind,construction),height=d.floors*d.floorHeight,halfX=d.width/2,halfZ=d.depth/2,publicUse=d.kind==='market'||d.kind==='clinic'||isWorldLeisure(d.kind);let parts=0;
  if(cutaway===`${cell.x},${cell.z}`)continue;
  const add=(a:Part[],dx:number,dy:number,dz:number,sx:number,sy:number,sz:number,color:string)=>{if(parts>=construction.maximum_parts_per_plot||Math.abs(dx)+sx/2>construction.maximum_footprint/2+1e-6||Math.abs(dz)+sz/2>construction.maximum_footprint/2+1e-6)return;parts++;a.push({p:[x+dx,y+dy,z+dz],size:[sx,sy,sz],color,key:`${cell.x},${cell.z}`});};
  if(d.kind==='arena'){
   // A funded arena occupies its existing governed plot, not a second building registry.
   const w=Math.min(.88,construction.maximum_footprint-.08),h=.37;
   add(shell,0,.045,0,w,.09,w,'#26333e');add(shell,0,.13,0,w*.90,.14,w*.90,'#142333');
   for(const side of [-1,1]){add(shell,side*(w/2-.055),h/2+.08,0,.11,h,w,'#263b4e');add(shell,0,h/2+.08,side*(w/2-.055),w,h,.11,'#263b4e');add(windows,side*(w/2-.055),h+.10,0,.07,.04,w,'#35d8e8');add(windows,0,h+.10,side*(w/2-.055),w,.04,.07,'#35d8e8');}
   add(glass,0,.23,w/2+.005,.24,.28,.02,'#74cbdf');add(trim,0,.50,0,.12,.21,.12,'#e5a85a');continue;
  }
  // A common plinth and visible entrance, with use-specific roof and facade treatments.
  add(shell,0,.045,0,d.width+.08,.09,d.depth+.08,'#777e7e');
  add(shell,0,height/2+.08,0,d.width,height,d.depth,d.wall);
  add(glass,0,.29,halfZ+.011,.25,.50,.02,'#163142');
  // Door, threshold, inset service trim and contrasting ground-floor details.
  // The same instanced batches and plot envelope apply to every added part.
  add(trim,0,.03,halfZ+.028,.34,.06,.052,'#a99c83');
  add(trim,.09,.30,halfZ+.026,.025,.045,.025,'#d4bb8d');
  if(d.kind==='house'){for(const side of [-1,1])add(shell,side*.31,.11,halfZ-.08,.13,.18,.17,side<0?'#526841':'#6c7852');}
  else {add(trim,0,.72,halfZ+.026,.46,.10,.04,d.kind==='clinic'?'#e6c5c1':d.kind==='observatory'?'#80afbd':'#b5a77d');}
  const levels=d.floors;
  // Entrance frame, sill and decorative foundation; no enlargement of blocked plot.
  for(const side of [-1,1])add(trim,side*.17,.32,halfZ+.023,.045,.48,.035,d.trim);
  add(trim,0,.58,halfZ+.025,.39,.055,.04,d.trim);
  if(levels<=3){for(const side of [-1,1]){add(trim,side*(halfX-.035),height/2+.08,halfZ+.018,.055,height,.032,d.trim);add(trim,side*.24,.12,halfZ+.02,.29,.045,.035,'#8a8073');}}

  if(['workshop','warehouse','fishery'].includes(d.kind)){add(trim,0,.53,halfZ+.023,.57,.64,.033,'#535e62');for(let i=0;i<5;i++)add(glass,0,.27+i*.10,halfZ+.043,.54,.022,.013,'#9eafac');} else if(!regionTown(cell)&&d.kind==='house'){add(trim,0,.62,halfZ+.035,.42,.075,.12,'#7f4d39');}
  for(let i=0;i<levels;i++){const level=.34+i*d.floorHeight,wide=d.style==='vertical'||d.style==='arcade';
    for(const side of [-1,1]){for(const offset of [-.23,.23])add(windows,d.width*offset,level,side*(halfZ+.011),d.width*(wide?.39:.32),d.floorHeight*.58,.02,d.window);add(windows,side*(halfX+.011),level,0,.02,d.floorHeight*.54,d.depth*.66,d.window);}
    if(d.style!=='vertical'||i%2===0)add(trim,0,level+d.floorHeight*.40,0,d.width+.045,.042,d.depth+.045,d.trim);
    if(levels<=3&&i>0&&d.kind==='house'){add(trim,0,level-.19,halfZ+.039,.49,.055,.14,d.trim);add(trim,0,level-.10,halfZ+.085,.49,.08,.025,'#596c70');}

  }
  // A small entrance canopy, service stripe or shaded arcade; fits within the collision plot.
  if(publicUse||d.style==='arcade'){add(trim,0,.64,halfZ+.035,.66,.075,.12,d.kind==='clinic'?'#d7dad6':'#b3a283');add(shell,0,.76,halfZ+.015,.48,.12,.035,d.kind==='clinic'?'#bb5b59':'#d3ad66');}
  if(d.style==='vertical'){for(const side of [-1,1])add(trim,side*(halfX-.04),height/2+.08,halfZ+.013,.045,height,.025,d.trim);}
  add(roofParts,0,height+.12,0,d.width+.07,.08,d.depth+.07,'#374b55');
  if(d.roof==='stepped'){add(roofParts,0,height+.29,0,d.width*.64,.26,d.depth*.65,d.wall);add(trim,0,height+.44,0,d.width*.69,.06,d.depth*.70,d.trim);}
  else if(d.roof==='spine'){add(trim,0,height+.32,0,.12,.36,.12,'#94aab6');add(roofParts,0,height+.17,0,.39,.11,.40,'#2e414b');}
  else if(d.roof==='solar'){for(const side of [-1,1])add(glass,side*.20,height+.19,0,.30,.065,.58,'#1d3f69');add(trim,0,height+.23,0,.04,.10,.58,'#a7bac2');}
  else if(d.roof==='civic'){add(roofParts,0,height+.28,0,.58,.24,.52,d.trim);add(glass,0,height+.43,0,.42,.07,.38,d.window);}
  else {add(roofParts,0,height+.22,0,.36,.15,.38,'#53636a');if(d.variant%2===0)add(trim,-.26,height+.21,-.26,.13,.14,.13,'#617d58');}
 for(let i=0;i<levels;i++){const y=.34+i*d.floorHeight;for(const side of [-1,1]){add(trim,0,y,side*(halfZ+.022),.028,d.floorHeight*.61,.018,d.trim);add(trim,side*(halfX+.022),y,0,.018,d.floorHeight*.61,.028,d.trim);}}
 }return [shell,glass,trim,windows,roofParts];},[buildings,era,construction,cutaway]);
 const refs=useRef<(THREE.InstancedMesh|null)[]>([]);
 useEffect(()=>{const m=new THREE.Matrix4(),v=new THREE.Vector3(),q=new THREE.Quaternion(),size=new THREE.Vector3(),color=new THREE.Color();batches.forEach((batch,k)=>{const obj=refs.current[k];if(!obj)return;batch.forEach((part,i)=>{m.compose(v.set(...part.p),q,size.set(...part.size));obj.setMatrixAt(i,m);obj.setColorAt(i,color.set(part.color));});obj.instanceMatrix.needsUpdate=true;if(obj.instanceColor)obj.instanceColor.needsUpdate=true;obj.computeBoundingSphere();});},[batches]);
 return <group>{batches.map((batch,i)=><instancedMesh key={`${i}:${batch.length}`} castShadow={i===0||i===2||i===4} receiveShadow ref={g=>{refs.current[i]=g;}} args={[undefined,undefined,batch.length]} onClick={e=>{if(!onInspect||e.delta>5||e.instanceId===undefined)return;const part=batch[e.instanceId];if(part){e.stopPropagation();onInspect(part.key);}}}><boxGeometry args={[1,1,1]}/><meshStandardMaterial color="#ffffff" map={i===0?maps.masonry??null:i===2?maps.metal??null:i===4?maps.roof??null:null} bumpMap={i===0?maps.masonry??null:i===4?maps.roof??null:i===2?maps.metal??null:null} bumpScale={i===2?.008:.025} metalness={era>=4?(i===1?.55:.3):.08} roughness={i===1||i===3?.23:.68} emissive={i===3?"#ffc681":"#000000"} emissiveIntensity={i===3?Math.max(0,.52-daylight)*1.5:0}/></instancedMesh>)}</group>;
}
/** Render the actual selected avatar below its own eye line. Never modify a shared GLTF material. */
function sampleSceneHints(camera:THREE.Camera,buildings:{cell:GridCell;faction:number;kind?:string}[],traffic:WorldTraffic,era:number,construction:WorldConstructionProfile):WorldSceneHint[]{
 const here=worldToGrid(camera.position.x,camera.position.z),ray=new THREE.Raycaster(),point=new THREE.Vector3(),hit=new THREE.Vector3(),bounds:{box:THREE.Box3;label:string}[]=[];
 const add=(x:number,y:number,z:number,w:number,h:number,d:number,label:string)=>bounds.push({box:new THREE.Box3(new THREE.Vector3(x-w/2,y,z-d/2),new THREE.Vector3(x+w/2,y+h,z+d/2)),label});
 const near=(c:GridCell)=>Math.abs(c.x-here.x)<=24&&Math.abs(c.z-here.z)<=24;
 for(const b of buildings){if(!near(b.cell))continue;const [x,y,z]=regionPosition(b.cell),d=designWorldBuilding(b.cell,b.faction,Math.max(2,era),b.kind,construction);add(x,y,z,d.width,era<2?1.24:d.floors*d.floorHeight+.3,d.depth,"Building");}
 for(let dz=-24;dz<=24;dz++)for(let dx=-24;dx<=24;dx++){const c={x:here.x+dx,z:here.z+dz};if(regionValid(c)&&regionTree(c)){const [x,y,z]=regionPosition(c);add(x,y,z,.65,1.65,.65,"Tree");}}
 for(const row of traffic.signals.values()){if(!near(row.cell))continue;const [x,y,z]=regionPosition(row.cell);add(x+.48,y,z+.48,.30,.98,.30,"Traffic signal");}
 for(const d of traffic.drivers){const q=traffic.position(d);if(Math.hypot(q.x-camera.position.x,q.z-camera.position.z)<30)add(q.x,q.y,q.z,.65,.52,.80,"Vehicle");}
 const hints:WorldSceneHint[]=[];
 const samples:{u:number;v:number}[]=[];for(const v of [.12,.30,.48,.66,.84])for(const u of [.12,.30,.48,.66,.84])samples.push({u,v});
 // Thin fixtures rarely cover a coarse sample; project up to 12 visible
 // candidate centers, then subject them to the same approximate occlusion test.
 const center=new THREE.Vector3();
 const fixtures=bounds.filter(b=>b.label==="Traffic signal"||b.label==="Vehicle").map(b=>({b,d:b.box.getCenter(center).distanceToSquared(camera.position)})).sort((a,b)=>a.d-b.d).slice(0,12);
 for(const {b} of fixtures){b.box.getCenter(center).project(camera);if(center.z>=-1&&center.z<=1&&Math.abs(center.x)<=1&&Math.abs(center.y)<=1)samples.push({u:(center.x+1)/2,v:(1-center.y)/2});}
 for(const {u,v} of samples){
  ray.setFromCamera(new THREE.Vector2(u*2-1,1-v*2),camera);
  let closest=30,label="";
  for(const b of bounds){if(ray.ray.intersectBox(b.box,hit)){const distance=hit.distanceTo(ray.ray.origin);if(distance<closest){closest=distance;label=b.label;}}}
  for(let d=.15;d<closest;d+=.35){ray.ray.at(d,point);const c=worldToGrid(point.x,point.z);if(!regionValid(c))break;if(point.y<=regionSurfaceHeight(point.x,point.z)+.06){label=regionBridge(c)?"Bridge":regionRoad(c)?"Road":regionLake(c)||regionRiver(c)||regionalOcean(c)?"Water":regionHeight(c.x,c.z)>5?"Rock terrain":"Ground vegetation";break;}}
  if(!label&&ray.ray.direction.y>.15)label="Sky";
  if(label)hints.push({u,v,label,source:"scene_geometry_candidate"});
 }
 return hints;
}
// The High GLB authors headfront as a facial reference; no eye joints are
// present. Use the live skin rig marker and a small forward clearance. Low
// rigs with two actual eye bones use their midpoint instead.
export function resolveAvatarEye(root:THREE.Object3D,yaw:number,height:number,out:THREE.Vector3):boolean{
 const left=root.getObjectByName("eye.L")??root.getObjectByName("eye_l"),right=root.getObjectByName("eye.R")??root.getObjectByName("eye_r"),marker=root.getObjectByName("headfront");
 if(left&&right){left.getWorldPosition(out);out.add(right.getWorldPosition(new THREE.Vector3())).multiplyScalar(.5);}
 else if(marker){marker.getWorldPosition(out);out.y+=height*.012;}
 else return false;
 out.x+=Math.sin(yaw)*height*.045;out.z+=Math.cos(yaw)*height*.045;return true;
}
export function EmbodiedAvatar({active,children,clipHeight}:{active:boolean;children:React.ReactNode;clipHeight?:()=>number}){
 const root=useRef<THREE.Group>(null),gl=useThree(v=>v.gl),plane=useMemo(()=>new THREE.Plane(new THREE.Vector3(0,-1,0),0),[]);
 const owned=useRef(new Map<THREE.Material,{planes:THREE.Plane[]|null;shadows:boolean}>());
 const restore=()=>{for(const [mat,row] of owned.current){mat.clippingPlanes=row.planes;mat.clipShadows=row.shadows;mat.needsUpdate=true;}owned.current.clear();};
 useEffect(()=>{if(!active)return;const previous=gl.localClippingEnabled;gl.localClippingEnabled=true;return()=>{restore();gl.localClippingEnabled=previous;};},[active,gl]);
 const position=useMemo(()=>new THREE.Vector3(),[]),lastScan=useRef(-Infinity);
 useFrame(({clock})=>{if(!active||!root.current)return;root.current.getWorldPosition(position);const head=root.current.getObjectByName("headfront");plane.constant=clipHeight?position.y+clipHeight():head?head.getWorldPosition(new THREE.Vector3()).y-WORLD_HUMAN_HEIGHT*.10:position.y+WORLD_HUMAN_HEIGHT*EMBODIED_VISION.headClipRatio;if(clock.elapsedTime-lastScan.current<.25)return;lastScan.current=clock.elapsedTime;
   root.current.traverse(o=>{const mesh=o as THREE.Mesh;if(!mesh.isMesh||!mesh.material)return;
     for(const mat of Array.isArray(mesh.material)?mesh.material:[mesh.material]){if(owned.current.has(mat))continue;owned.current.set(mat,{planes:mat.clippingPlanes,shadows:mat.clipShadows});mat.clippingPlanes=[...(mat.clippingPlanes??[]),plane];mat.clipShadows=false;mat.needsUpdate=true;}
   });});
 return <group ref={root}>{children}</group>;
}
export function SharedInteriorFixtures({kind,variant=0,mirror=false}:{kind:string;variant?:number;mirror?:boolean}){
 const hue=['#546f69','#736451','#58647e','#805f66'][Math.abs(variant)%4];
 const box=(p:[number,number,number],d:[number,number,number],c:string,k:string)=> <RoundedBox key={k} position={p} args={d} radius={Math.min(.045,...d.map(x=>x*.22))} smoothness={2} castShadow receiveShadow><meshStandardMaterial color={c} roughness={.75}/></RoundedBox>;
 const chrome='#b4bdc0';
 if(kind==='bathroom')return <group>
  {box([-1.55,.46,-1.6],[1.35,.85,.65],'#6a817c','vanity')}
  {box([-1.55,.93,-1.6],[1.43,.1,.75],'#eee8dc','top')}
  {box([-1.55,.99,-1.59],[.71,.05,.46],'#95a8ab','basin')}
  {box([-1.55,1.13,-1.86],[.045,.32,.04],chrome,'tap')}
  {box([-1.55,1.25,-1.76],[.045,.04,.23],chrome,'spout')}
  {box([-1.55,1.6,-2.05],[1.24,.93,.055],'#504a42','frame')}
  {mirror&&<mesh name="home-private-screen" position={[-1.55,1.6,-2.012]}><planeGeometry args={[1.13,.82]}/><MeshReflectorMaterial resolution={256} mirror={1} mixStrength={.95} depthScale={0} roughness={.05} metalness={.2} color="#e6edf0"/></mesh>}
  {!mirror&&box([-1.55,1.6,-2.012],[1.13,.82,.018],'#7e959c','mirror-off')}
  {box([1.65,.10,-1.4],[1.32,.18,1.3],'#d8d9d2','shower tray')}
  {box([2.28,1.07,-1.4],[.06,1.8,1.3],'#739ba2','shower side')}
  {box([1.65,1.07,-2.03],[1.32,1.8,.06],'#8eb5bb','shower back')}
  {box([1.65,1.85,-1.92],[.24,.07,.27],chrome,'shower head')}
  {box([1.10,.31,.72],[.62,.57,.71],'#eeeeea','toilet pedestal')}{box([1.10,.64,.72],[.65,.11,.75],'#f5f4ec','closed seat')}{box([1.10,.64,.32],[.65,.72,.2],'#eeeeea','cistern')}
 </group>;
 if(kind==='bedroom')return <group>{box([-1.3,.22,-1.0],[1.85,.39,2.2],'#63492e','bed base')}{box([-1.3,.5,-1.0],[1.83,.23,2.17],'#e5dfd0','mattress')}{box([-1.3,.68,-.65],[1.8,.18,1.45],hue,'cover')}{[-1.7,-.9].map((x,i)=>box([x,.73,-1.85],[.65,.17,.43],'#f3efe2','pillow'+i))}{box([1.8,1.08,-1.6],[1.18,2.1,.66],hue,'wardrobe')}{box([1.8,1.1,-1.25],[.034,2,.02],'#c5a57c','wardrobe seam')}</group>;
 if(/market|shop|store|warehouse/i.test(kind))return <group>{[-2,2].flatMap((x,i)=>[.3,.75,1.2,1.65].map((y,j)=><group key={i+'-'+j}>{box([x,y,-.9],[.83,.08,2.1],hue,'shelf')}{[-1.65,-1.17,-.69,-.21].map((z,k)=>box([x,y+.19,z],[.32,.30,.32],['#c59d64','#6b9684','#b56f63','#7c91ae'][(i+j+k+variant)%4],'stock'+k))}</group>))}{box([1.6,.43,1.3],[1.2,.84,.65],hue,'counter')}</group>;
 if(/office|work|research|clinic|industrial/i.test(kind))return <group>{[-1.8,1.8].map((x,i)=><group key={i}>{box([x,.38,-1.5],[1.25,.72,.72],hue,'desk')}{box([x,.98,-1.7],[.75,.48,.08],'#263d43','screen')}{box([x,.78,-1.28],[.52,.035,.23],'#4d5859','keyboard')}</group>)}</group>;
 return <group>{box([-1.9,.28,-1.05],[1.48,.53,.78],hue,'couch')}{box([-1.9,.7,-1.35],[1.48,.55,.19],hue,'back')}{box([-1.9,.54,-.98],[1.28,.18,.65],'#c5b8a5','cushion')}{box([1.9,.41,-1.05],[1.15,.78,.7],'#82664f','desk')}{box([1.9,.93,-1.25],[.75,.48,.08],'#29414b','screen')}{box([1.9,.26,1.05],[.9,.48,.6],hue,'table')}</group>;
}
type InteriorSession={garageOpen?:boolean;vehicleTaken?:boolean;key:string;kind:string;floor:number;floors:number;entry:GridCell;origin:THREE.Vector3};
const INTERIOR_Y=-32;
const interiorFurniture=[{x:-2.1,z:-1.1,w:1.1,d:.75},{x:2.1,z:-1.1,w:1.1,d:.75},{x:-2.1,z:1.0,w:1.1,d:.75},{x:2.1,z:1.0,w:1.1,d:.75}];
function InteriorRoom({session}:{session:InteriorSession}){
 const garage=session.floor<0;
 const maps=React.useContext(WorldMaterialContext);
 const slab=(x:number,y:number,z:number,w:number,h:number,d:number,color:string)=><mesh position={[x,y,z]}><boxGeometry args={[w,h,d]}/><meshStandardMaterial color={color} roughness={.82} map={maps.masonry??null}/></mesh>;
 return <group position={[session.origin.x,INTERIOR_Y,session.origin.z]}>
  <ambientLight intensity={1.1}/><pointLight position={[0,2,0]} intensity={5} distance={8}/>
  {slab(0,-.07,0,6,.14,5,garage?'#4b5054':'#b39f88')}{slab(0,2.35,0,6,.12,5,'#727f86')}
  {slab(-3,1.1,0,.12,2.2,5,'#b8b5ae')}{slab(3,1.1,0,.12,2.2,5,'#b8b5ae')}{slab(0,1.1,-2.5,6,2.2,.12,'#b8b5ae')}
  {slab(-1.85,1.1,2.5,2.3,2.2,.12,'#b8b5ae')}{slab(1.85,1.1,2.5,2.3,2.2,.12,'#b8b5ae')}
  {!garage&&<>{slab(0,1.95,2.5,1.4,.5,.12,'#b8b5ae')}{slab(0,.8,2.48,1.24,1.6,.06,'#53646d')}</>}
  {garage&&<group position={[0,session.garageOpen?2.13:.86,2.42]}>{slab(0,0,0,1.4,session.garageOpen?.18:1.72,.10,'#667580')}{!session.garageOpen&&[.5,.15,-.2,-.55].map((y,i)=><group key={i}>{slab(0,y,-.06,1.4,.023,.035,'#354750')}</group>)}</group>}
  <Html position={[0,1.78,2.38]} center distanceFactor={3} style={{pointerEvents:'none',whiteSpace:'nowrap',color:'#e6ffff',background:'#163746',fontSize:'12px',padding:4}}>EXIT TO STREET</Html>
  <Html position={[0,1.9,-2.38]} center distanceFactor={3} style={{pointerEvents:'none',whiteSpace:'nowrap',background:'#163746',color:'white',padding:4}}> {garage?'BASEMENT / PARKING':session.kind.toUpperCase()+' · FLOOR '+(session.floor+1)} </Html>
  {garage?(session.vehicleTaken?[]:[-1,1]).map(side=><group key={side} position={[side*2,0,-.7]}><mesh position={[0,.008,0]} rotation={[-Math.PI/2,0,0]}><planeGeometry args={[1.5,2.8]}/><meshStandardMaterial color="#667078"/></mesh><group scale={.37}><TransportBody kind="mobility" color={side<0?'#607c90':'#94583a'}/></group></group>):<SharedInteriorFixtures kind={session.kind==='house'?(session.floor%2===1?'bedroom':'home'):session.kind} variant={Math.abs(session.entry.x*31+session.entry.z*17+session.floor)%4}/>}
  {[-1,1].map(side=><group key={side} position={[side*.58,0,-1.8]}>{Array.from({length:5},(_,i)=><mesh key={i} position={[0,.05+i*.09,-.12*i]}><boxGeometry args={[.54,.10+i*.18,.22]}/><meshStandardMaterial color="#787e80"/></mesh>)}</group>)}
  <Html position={[0,.95,-1.76]} center distanceFactor={3} style={{pointerEvents:'none',whiteSpace:'nowrap',color:'#b9edff',background:'#132836',padding:4}}>STAIR ACCESS · UP / DOWN</Html>
 </group>;
}
function FurnishedCutaway({building,era,construction}:{building:{cell:GridCell;faction:number;kind?:string};era:number;construction:WorldConstructionProfile}){const maps=React.useContext(WorldMaterialContext);
 const d=designWorldBuilding(building.cell,building.faction,Math.max(2,era),building.kind,construction),parts=designWorldRooms(d);
 return <group position={regionPosition(building.cell)}>{parts.map((part,i)=><mesh key={i} position={part.p}><boxGeometry args={part.size}/><meshStandardMaterial color={part.color} map={maps.masonry??null} roughness={.8}/></mesh>)}</group>;
}
function House({cell,faction,onInspect}:{cell:GridCell;faction:number;onInspect?:(key:string)=>void}){const maps=React.useContext(WorldMaterialContext); return <group position={regionPosition(cell)} onClick={e=>{if(onInspect&&e.delta<=5){e.stopPropagation();onInspect(`${cell.x},${cell.z}`);}}}>
  <mesh position={[0,.62,0]}><boxGeometry args={[1.02,1.24,1.02]}/><meshStandardMaterial color={colors[faction]} map={maps.masonry??null} bumpMap={maps.masonry??null} bumpScale={.025}/></mesh>
  {[-1,1].map(side=><mesh key={side} position={[side*.28,1.39,0]} rotation={[0,0,-side*.43]}><boxGeometry args={[.67,.12,1.16]}/><meshStandardMaterial color="#72554a" map={maps.roof??null}/></mesh>)}<mesh position={[.32,1.58,-.28]}><boxGeometry args={[.15,.36,.15]}/><meshStandardMaterial color="#735f52"/></mesh>
  <mesh position={[0,.41,.516]}><boxGeometry args={[.32,.82,.025]}/><meshStandardMaterial color="#49352a"/></mesh>
  {[-.32,.32].map(x=><mesh key={x} position={[x,.86,.519]}><boxGeometry args={[.22,.24,.025]}/><meshStandardMaterial color="#e6d9a1"/></mesh>)}
</group>;}
/** Bounded procedural mount. Original Sarah GLB is never changed by this visual entity. */
function LegacyDragon({root,form,airborne,paused,initial}:{root:React.RefObject<THREE.Group>;form:number;airborne:React.MutableRefObject<boolean>;paused:boolean;initial:[number,number,number]}){
 const wings=useRef<(THREE.Group|null)[]>([]),phase=useRef(0);
 const wing=useMemo(()=>{const shape=new THREE.Shape();shape.moveTo(0,0);shape.lineTo(1.65,.62);shape.lineTo(1.36,-.05);shape.lineTo(.98,-.34);shape.lineTo(.7,-.1);shape.lineTo(.34,-.45);shape.closePath();return shape;},[]);
 useFrame((_,dt)=>{if(paused||document.hidden)return;phase.current+=Math.min(.1,Math.max(0,dt))*(airborne.current?3.6:.7);wings.current.forEach((g,i)=>{if(g)g.rotation.z=(i? -1:1)*(airborne.current?.34+.43*Math.sin(phase.current):.12+.07*Math.sin(phase.current));});});
 const metal=form>=2,skin=form===0?'#53644d':form===1?'#555658':'#293b4c',accent=metal?'#1cd8ff':'#c0a46c';
 const material=<meshStandardMaterial color={skin} metalness={metal?.75:.05} roughness={metal?.26:.82}/>;
 return <group ref={root} position={initial}>
  <mesh position={[0,.65,0]} scale={[.48,.44,.87]}><sphereGeometry args={[1,20,14]}/>{material}</mesh>
  <mesh position={[0,.94,.64]} rotation={[.55,0,0]}><capsuleGeometry args={[.23,.63,6,12]}/>{material}</mesh>
  <mesh position={[0,1.22,1.06]} scale={[.31,.28,.43]}><sphereGeometry args={[1,16,12]}/>{material}</mesh>
  <mesh position={[0,1.1,1.39]} scale={[.25,.15,.28]}><sphereGeometry args={[1,16,10]}/>{material}</mesh>
  {[-1,1].map(side=><group key={side}><mesh position={[side*.22,1.35,1.03]} rotation={[.2,0,-side*.28]}><coneGeometry args={[.08,.42,10]}/><meshStandardMaterial color={accent} metalness={metal?.8:0}/></mesh><mesh position={[side*.275,1.26,1.18]}><sphereGeometry args={[.055,10,8]}/><meshStandardMaterial color={accent} emissive={accent} emissiveIntensity={metal?2:.25}/></mesh>
   <group ref={g=>{wings.current[side===1?0:1]=g;}} position={[side*.34,.9,.12]}><group scale={[side,1,1]} rotation={[-Math.PI*.5,0,0]}><mesh><shapeGeometry args={[wing]}/><meshStandardMaterial color={metal?'#314b61':'#8f7857'} side={THREE.DoubleSide} metalness={metal?.6:0} roughness={.63}/></mesh><mesh position={[.72,.25,.025]} rotation={[0,0,-1.2]}><cylinderGeometry args={[.035,.065,1.53,8]}/><meshStandardMaterial color={accent} emissive={metal?accent:'#000000'} emissiveIntensity={metal?.5:0}/></mesh></group></group>
   {[-.48,.52].map(z=><group key={z} position={[side*.33,.42,z]}><mesh rotation={[0,0,side*.25]}><capsuleGeometry args={[.12,.42,5,10]}/>{material}</mesh><mesh position={[0,-.28,.1]} scale={[.15,.08,.2]}><sphereGeometry args={[1,12,8]}/>{material}</mesh>{metal&&<mesh position={[side*.13,0,0]}><sphereGeometry args={[.11,10,8]}/><meshStandardMaterial color={accent} emissive={accent} emissiveIntensity={.5}/></mesh>}</group>)}
  </group>)}
  {Array.from({length:5},(_,i)=><mesh key={i} position={[Math.sin(i*.55)*.16,.55-i*.065,-.85-i*.29]} scale={[.22-i*.031,.20-i*.028,.31]}><sphereGeometry args={[1,12,9]}/>{material}</mesh>)}
  {Array.from({length:6},(_,i)=><mesh key={i} position={[0,1.02-i*.08,.52-i*.37]}><coneGeometry args={[.11,.25,5]}/><meshStandardMaterial color={accent} emissive={metal?accent:'#000000'} emissiveIntensity={metal?.4:0}/></mesh>)}
  <mesh position={[0,1.29,-.16]}><boxGeometry args={[.38,.14,.45]}/><meshStandardMaterial color={form>=3?'#121d2e':'#594134'} roughness={.65}/></mesh>
  <Html position={[0,2.0,0]} center distanceFactor={12} style={{pointerEvents:'none',whiteSpace:'nowrap',background:'#143142dd',color:'#e4f7ff',fontSize:'11px',padding:3}}>Procedural dragon fallback</Html>
 </group>;
}
const DRAGON_ASSET=new URL('../../assets/SarahMemory_Dragon_R35.glb',import.meta.url).href;
const DRAGON_PALETTES=[
 {Hide:'#57683e',Scale:'#77814b',Belly:'#97815a',Membrane:'#80563b',Horn:'#bda779',Armor:'#6d5740',Circuit:'#856c41'},
 {Hide:'#576346',Scale:'#798460',Belly:'#91784f',Membrane:'#785d47',Horn:'#b8a178',Armor:'#626c76',Circuit:'#b29253'},
 {Hide:'#344957',Scale:'#496272',Belly:'#344454',Membrane:'#314455',Horn:'#8096a5',Armor:'#8898aa',Circuit:'#28cfff'},
 {Hide:'#202e3e',Scale:'#374c61',Belly:'#304153',Membrane:'#233c54',Horn:'#8195ac',Armor:'#687c91',Circuit:'#10dcff'},
] as const;
class DragonAssetBoundary extends React.Component<{fallback:React.ReactNode;children:React.ReactNode},{failed:boolean}>{
 state={failed:false};static getDerivedStateFromError(){return {failed:true};}
 render(){return this.state.failed?this.props.fallback:this.props.children;}
}
function ArticulatedDragon({form,airborne,paused}:{form:number;airborne:React.MutableRefObject<boolean>;paused:boolean}){
 const gltf=useGLTF(DRAGON_ASSET);
 const rig=useMemo(()=>{const scene=gltf.scene.clone(true),materials=new Map<THREE.Material,THREE.Material>();scene.traverse(obj=>{const mesh=obj as THREE.Mesh;if(!mesh.isMesh)return;const clone=(m:THREE.Material)=>{let copy=materials.get(m);if(!copy){copy=m.clone();materials.set(m,copy);}return copy;};mesh.material=Array.isArray(mesh.material)?mesh.material.map(clone):clone(mesh.material);});return {scene,materials,mixer:new THREE.AnimationMixer(scene)};},[gltf.scene]);
 const action=useRef<THREE.AnimationAction|null>(null),flying=useRef<boolean|null>(null);
 useEffect(()=>{const palette=DRAGON_PALETTES[Math.max(0,Math.min(3,Math.floor(form)))];for(const m of rig.materials.values()){const mat=m as THREE.MeshStandardMaterial;const name=mat.name as keyof typeof palette;const color=palette[name];if(color)mat.color.set(color);if(['Hide','Scale','Belly','Membrane','Horn','Armor','Circuit'].includes(name)){mat.metalness=form>=3?.78:form===2?.5:form===1&&name==='Armor'?.75:.07;mat.roughness=form>=3?.29:form===2?.43:.75;}if(name==='Circuit'){mat.emissive.set(form>=2?'#0c9ecb':'#000000');mat.emissiveIntensity=form>=2?1.25:0;}mat.needsUpdate=true;}},[form,rig]);
 useEffect(()=>()=>{rig.mixer.stopAllAction();rig.mixer.uncacheRoot(rig.scene);for(const m of rig.materials.values())m.dispose();action.current=null;flying.current=null;},[rig]);
 useFrame((_,dt)=>{if(paused||document.hidden)return;const next=airborne.current;if(flying.current!==next||!action.current){const clip=gltf.animations.find(c=>c.name===(next?'Dragon_Flight':'Dragon_Grounded'));if(clip){const previous=action.current;const a=rig.mixer.clipAction(clip);a.reset().setEffectiveWeight(1).setLoop(THREE.LoopRepeat,Infinity).play();if(previous&&previous!==a){previous.fadeOut(.22);a.fadeIn(.22);}action.current=a;flying.current=next;}}rig.mixer.update(Math.min(.1,Math.max(0,dt)));});
 return <primitive object={rig.scene}/>;
}
function Dragon({root,form,airborne,paused,initial}:{root:React.RefObject<THREE.Group>;form:number;airborne:React.MutableRefObject<boolean>;paused:boolean;initial:[number,number,number]}){
 const fallbackRoot=useRef<THREE.Group>(null);
 const fallback=<LegacyDragon root={fallbackRoot} form={form} airborne={airborne} paused={paused} initial={[0,0,0]}/>;
 return <group ref={root} position={initial}><DragonAssetBoundary fallback={fallback}><React.Suspense fallback={fallback}><ArticulatedDragon form={form} airborne={airborne} paused={paused}/></React.Suspense></DragonAssetBoundary><Html position={[0,1.85,0]} center distanceFactor={12} style={{pointerEvents:'none',whiteSpace:'nowrap',background:'#143142dd',color:'#e4f7ff',fontSize:'11px',padding:3}}>{DRAGON_FORMS[form]} dragon</Html></group>;
}
/** World-owned immutable citizen mesh palette. Body scale preserves S10 silhouette. */
export function worldCitizenAppearance(context:number,id:number,generation:number){
 let seed=(Math.imul(context|0,0x45d9f3b)^Math.imul(id|0,0x27d4eb2d)^Math.imul(generation|0,0x165667b1))>>>0;
 const pick=(n:number)=>{seed=(Math.imul(seed^seed>>>16,0x45d9f3b)+1013904223)>>>0;return seed%n;};
 return {presentation:((id>48?id-1:id)%2===0?"female":"male") as "female"|"male",skin:['#e5bea1','#d3a17c','#b98460','#986e50','#79513d','#573b31','#ecd0b1','#b58d72'][pick(8)],hair:['#372c25','#201c1b','#835e39','#ad8052','#563329','#797570','#bd9c62','#52291f'][pick(8)],eye:['#3a3029','#436070','#526042','#65452e'][pick(4)],width:.91+pick(17)/100,head:.92+pick(13)/100,hairStyle:pick(4),nose:.85+pick(31)/100};
}
function makeCitizenAssets(){
 const box=new THREE.BoxGeometry(1,1,1),head=new THREE.SphereGeometry(.075,16,12),hair=new THREE.SphereGeometry(.078,14,10,0,Math.PI*2,0,Math.PI/2),rounded=new THREE.SphereGeometry(1,10,8),contact=new THREE.CircleGeometry(1,16),contactMaterial=new THREE.MeshBasicMaterial({color:"#1c2920",transparent:true,opacity:.24,depthWrite:false});
 const palette=new Map<string,THREE.MeshStandardMaterial>();
 let cloth:THREE.Texture|null=null;
 const material=(color:string,kind="plain")=>{const key=kind+":"+color;let m=palette.get(key);if(!m){m=new THREE.MeshStandardMaterial({color,map:kind==="fabric"?cloth:null,roughness:kind==="fabric"?.9:.72});palette.set(key,m);}return m;};
 const setFabric=(texture?:THREE.Texture)=>{cloth=texture??null;for(const [key,m] of palette)if(key.startsWith("fabric:")){m.map=cloth;m.bumpMap=cloth;m.bumpScale=.008;m.needsUpdate=true;}};
 return {box,head,hair,rounded,contact,contactMaterial,material,setFabric,dispose:()=>{box.dispose();head.dispose();hair.dispose();rounded.dispose();contact.dispose();contactMaterial.dispose();for(const m of palette.values())m.dispose();}};
}
type CitizenAssets=ReturnType<typeof makeCitizenAssets>;
/** Live presentation state only. The civilization retains economy and identity ownership. */
type VirtualTransferWitness={context:number;id:number;generation:number;method:WorldPortalMethod;elapsed:number;committed:boolean};
type PathfinderPassenger={id:number;generation:number;context:number;pickup:GridCell;destination:GridCell;state:"pickup"|"boarding"|"aboard"|"delivery"|"disembark";startedAt:number};
type CitizenPresence={cell:GridCell;destination?:GridCell;generation:number;kind:CitizenActivity['kind'];label:string;walking:boolean;traveling:boolean;blocked:boolean};
export type WorldVisionPlot={key:string;cell:GridCell;zone:number;kind:string;faction?:number;style?:string;roof?:string;floors?:number;width?:number;depth?:number;wallHeight?:number;wall?:string;window?:string;trim?:string;elevation?:number;artifact?:string;source:string};
export type WorldVisionTelemetry={yaw:number;pitch:number;eye:{x:number;y:number;z:number};plot?:WorldVisionPlot};
export type WorldLiveStats={embodiment?:{mode:"walk"|"vehicle"|"interior";floor?:number;floors?:number;reason?:string;cars:number};environmentEvidence?:WorldEnvironmentEvidence;vision?:WorldVisionTelemetry;civicLife:ReturnType<typeof getCivilizationVisualSnapshot>["civicLife"];ecosystem:ReturnType<typeof getCivilizationVisualSnapshot>["ecosystem"];htp:ReturnType<typeof getHtpSnapshot>;portal:ReturnType<typeof getCivilizationVisualSnapshot>["portal"];traffic:ReturnType<WorldTraffic["snapshot"]>;society:ReturnType<typeof getWorldSocietySnapshot>;journal:ReturnType<WorldQuestJournal["snapshot"]>;council:ReturnType<WorldCivicCouncil["snapshot"]>;buildings:{key:string;kind:string;faction:number}[];tick:number;era:string;environment:ReturnType<typeof sampleWorldEnvironment>;population:number;remoteCitizens:number;researchComputer:ReturnType<WorldResearchComputer["snapshot"]>;siteActivity:ReturnType<WorldSiteLedger["snapshot"]>;homes:number;traveling:number;moving:number;blocked:number;meetings:number;xp:number;courseRounds:number;mazeEvidence:number;avoidanceSteps:number;waitSteps:number;reroutes:number;abandoned:number;trials:number;successes:number;trade:number;disputes:number;births:number;retirements:number;retirementLedger:ReturnType<typeof getCivilizationVisualSnapshot>["retirementLedger"];food:number;goods:number;wealth:number;knowledge:number;learning:ReturnType<typeof getThemeLearningSummary>;decisionCount:number;completedGoals:number;failedGoals:number;explorationChoices:number;primaryReason:string;primaryGoal:string|null;primaryNeeds:ReturnType<WorldIntentMind["snapshot"]>["needs"];goalCounts:Record<string,number>;citizenCount:number;policySource:string;memory:ReturnType<typeof getWorldMemorySummary>;infrastructure:ReturnType<typeof getCivilizationVisualSnapshot>["infrastructure"];coreActivity?:ReturnType<typeof getThemeCognitiveActivity>};
function Citizen({agent,blocked,paused,proxy=false,home,onSelect,positions,activity,onSocial,onResearch,onSiteActivity,actors,assets,reservations,navigators,minds,policy,economy,transferWitness,passenger,memoryContext=0,traffic,leisure}:{leisure?:readonly {cell:GridCell;kind:string;zone:number}[];traffic?:WorldTraffic;passenger?:React.MutableRefObject<PathfinderPassenger|null>;transferWitness?:React.MutableRefObject<VirtualTransferWitness|null>;memoryContext?:number;policy:WorldAutonomyProfile;economy?:WorldLocalEconomy;minds:Map<string,WorldIntentMind>;reservations:CrowdReservations;navigators:Map<string,CrowdNavigationLearning>;assets:CitizenAssets;agent:CivilizationSnapshot['citizens'][number];blocked:ReadonlySet<number>;paused:boolean;proxy?:boolean;home:GridCell;onSelect?:(a:CivilizationSnapshot['citizens'][number],c:GridCell,meet:boolean)=>void;positions?:Map<number,GridCell>;activity?:Map<number,CitizenPresence>;onSocial?:(a:number,b:number)=>void;onResearch?:(agent:CivilizationSnapshot["citizens"][number],cell:GridCell)=>void;onSiteActivity?:(agent:CivilizationSnapshot["citizens"][number],cell:GridCell,job:CitizenActivity)=>void;actors:Map<string,ActorGroundPoint>}){
  const group=useRef<THREE.Group>(null),left=useRef<THREE.Group>(null),right=useRef<THREE.Group>(null),arm=useRef<THREE.Group>(null),otherArm=useRef<THREE.Group>(null),bodyVisual=useRef<THREE.Group>(null),roadVisual=useRef<THREE.Group>(null),roadTravel=useRef(false);
  const knees=useRef<(THREE.Group|null)[]>([]),elbows=useRef<(THREE.Group|null)[]>([]);
  const current=useRef(home),route=useRef<GridCell[]>([]),phase=useRef(0),job=useRef<CitizenActivity|null>(null),dwell=useRef((agent.id%8)*.22),greet=useRef(false),transportReplan=useRef(false);
  const initialPosition=useMemo(()=>regionPosition(home),[]),restHome=useRef(home);
  const mind=useMemo(()=>makePersistentMind(agent.id,agent.generation??0,proxy?0:memoryContext,policy),[memoryContext,agent.id,agent.generation,proxy]),thinkingTime=useRef(0);
  useEffect(()=>mind.configure(policy),[mind,policy]);
  const nav=useMemo(()=>new CrowdNavigationLearning(),[]),stall=useRef(0),retry=useRef(0),bestDistance=useRef(Infinity),failures=useRef(0);
  useEffect(()=>{return()=>{positions?.delete(agent.id);activity?.delete(agent.id);};},[agent.id,positions,activity]);
  const actorKey=`${proxy?"proxy":"citizen"}:${agent.id}:${agent.generation??0}`;
  useEffect(()=>{const g=group.current;if(g)actors.set(actorKey,g.position);if(!proxy){navigators.set(actorKey,nav);minds.set(actorKey,mind);}return()=>{actors.delete(actorKey);navigators.delete(actorKey);minds.delete(actorKey);reservations.release(actorKey);};},[actors,actorKey,navigators,reservations,nav,proxy,minds,mind]);
  const simulationClock=useMemo(()=>new WorldFixedStep(),[]);
  useEffect(()=>{const reset=()=>simulationClock.reset();reset();document.addEventListener("visibilitychange",reset);return()=>document.removeEventListener("visibilitychange",reset);},[paused]);
  useFrame((_,dt)=>{const mesh=group.current,t=transferWitness?.current;
    const held=!!(!proxy&&t&&t.context===memoryContext&&t.id===agent.id&&t.generation===(agent.generation??0));
    const ride=!proxy&&passenger?.current?.id===agent.id&&passenger.current.generation===(agent.generation??0)&&passenger.current.context===memoryContext?passenger.current:null;
    if(mesh&&ride?.state==='boarding'&&!paused&&!document.hidden){if(!job.current||!canPathfinderBoard(ride.pickup,current.current,job.current.cell,true,route.current.length>0,held)){passenger!.current=null;}else{ride.destination={...job.current.cell};ride.state='aboard';reservations.release(actorKey);actors.delete(actorKey);positions?.delete(agent.id);activity?.delete(agent.id);route.current=[];transportReplan.current=true;}}
    if(mesh&&ride&&(ride.state==='aboard'||ride.state==='delivery'||ride.state==='disembark')){
      if(ride.state==='disembark'&&!paused&&!document.hidden){const occupied=[...actors.values()].map(a=>worldToGrid(a.x,a.z));for(const k of reservations.occupied(actorKey))occupied.push(regionCell(k));const safe=pathfinderSafeDropoff(ride.destination,blocked,occupied);if(safe){mesh.position.set(...regionPosition(safe));current.current=safe;actors.set(actorKey,mesh.position);positions?.set(agent.id,safe);passenger!.current=null;mesh.visible=true;simulationClock.reset();return;}}
      mesh.visible=false;simulationClock.reset();return;
    }
    if(mesh)mesh.visible=!held||t?.method==='dragon'&&t.elapsed<3;
    if(held){simulationClock.reset();reservations.release(actorKey);return;}
    simulationClock.advance(dt,!!mesh&&!paused&&!document.hidden,frame=>{const g=group.current;if(!g)return;let walking=false;let driving=false;
    if(!proxy){
      thinkingTime.current+=frame;
      // Use the actual position, not the last requested cell, when recovering.
      const here=worldToGrid(g.position.x,g.position.z);
      if(blocked.has(regionKey(here))){const safe=allocateWorldSpawns([here],blocked,[...actors.values()].filter(a=>a!==g.position).map(a=>worldToGrid(a.x,a.z)))[0];if(safe){g.position.set(...regionPosition(safe));current.current=safe;route.current=[];job.current=null;reservations.release(actorKey);nav.finish(false);mind.finish(false);dwell.current=policy.minimum_think_seconds;}}
      if(regionValid(here)&&!blocked.has(regionKey(here))&&(here.x!==current.current.x||here.z!==current.current.z))current.current=here;
      retry.current=Math.max(0,retry.current-frame);
      const abandon=()=>{nav.finish(false);mind.finish(false);reservations.release(actorKey);route.current=[];job.current=null;stall.current=0;bestDistance.current=Infinity;failures.current=0;dwell.current=policy.minimum_think_seconds+mind.random()*1.4;};
      const replan=(goal:GridCell,radius:number)=>{
        const plan=planCrowdRoute(g.position,goal,blocked,actors,reservations.occupied(actorKey),radius);
        if(!plan||!reservations.reserve(actorKey,plan.goal))return false;
        route.current=plan.route;stall.current=0;bestDistance.current=Infinity;retry.current=.7+(agent.id%11)*.09;
        if(!plan.route.length)nav.finish(true);
        return true;
      };
      if(transportReplan.current){transportReplan.current=false;if(job.current&&!replan(job.current.cell,job.current.kind==='social'?2:3))abandon();}
      if(!route.current.length){dwell.current-=frame;
        if(dwell.current<=0){
          // Complete only observed local activity. Social reward requires actual contact.
          if(job.current){if(job.current.kind==='research'&&Math.hypot(current.current.x-job.current.cell.x,current.current.z-job.current.cell.z)<=3)onResearch?.(agent,current.current);onSiteActivity?.(agent,current.current,job.current);mind.finish(job.current.kind!=='social'||greet.current);job.current=null;greet.current=false;reservations.release(actorKey);dwell.current=policy.minimum_think_seconds+mind.random()*1.5;}
          else {mind.advance(thinkingTime.current);thinkingTime.current=0;
            const next=decideCitizenActivity(agent,mind,current.current,restHome.current,blocked,positions??new Map(),economy,id=>{const peer=activity?.get(id);return peer?{generation:peer.generation,affinity:worldPeerAffinity(memoryContext,agent.id,agent.generation??0,id,peer.generation)}:undefined;},readWorldSocietyQuest(memoryContext,agent.id,agent.generation??0),leisure);greet.current=false;failures.current=0;nav.choose(agent.navigationPractice);
            if(next){job.current=next;if(replan(next.cell,next.kind==='social'?2:3))dwell.current=next.dwell;else abandon();}
            else dwell.current=policy.minimum_think_seconds+mind.random();
          }
        }
      }
      const next=route.current[0];let stalled=false;
      if(next){
        const [x,y,z]=regionPosition(next),dx=x-g.position.x,dz=z-g.position.z,d=Math.hypot(dx,dz);
        const car=!!agent.vehicle&&!!traffic&&route.current.length>1&&regionRoad(current.current)&&regionRoad(next)&&regionRoad(route.current[1]);
        driving=car;
        const permitted=!car||traffic!.canCitizenRoadStep(g.position,current.current,next,roadTravel.current);
        const steer=permitted?crowdSteer(g.position,{x,z},frame*(car?2.8:1.65),actors,blocked,1,nav.choose(agent.navigationPractice)):{kind:'wait' as const,x:g.position.x,z:g.position.z};
        roadTravel.current=car&&(roadTravel.current||steer.kind!=='wait');
        nav.observeStep(steer.kind);
        if(steer.kind!=='wait'){const mx=steer.x-g.position.x,mz=steer.z-g.position.z;g.position.x=steer.x;g.position.z=steer.z;g.position.y=regionSurfaceHeight(steer.x,steer.z);g.rotation.y=Math.atan2(mx,mz);walking=!car;}
        const remaining=Math.hypot(x-g.position.x,z-g.position.z);
        // Only the validated swept step may reach a target; never snap through another actor.
        if(remaining<=1e-7){g.position.set(x,y,z);current.current=next;route.current.shift();roadTravel.current=false;bestDistance.current=Infinity;stall.current=0;failures.current=0;if(!route.current.length)nav.finish(true);}
        else {
          if(remaining<bestDistance.current-.04){bestDistance.current=remaining;stall.current=0;}else stall.current+=frame;
          stalled=steer.kind==='wait'||stall.current>1.25;
          if((blocked.has(regionKey(next))||stall.current>1.25+(agent.id%5)*.16)&&retry.current===0){
            const desired=job.current?.cell??next;nav.reroute();failures.current++;retry.current=.85+(agent.id%9)*.11;
            if(!replan(desired,3)){stall.current=.9;if(failures.current>=policy.maximum_replan_attempts)abandon();}
            else if(failures.current>=policy.maximum_replan_attempts)abandon();
          }
        }
      }
      if(positions&&positions.get(agent.id)!==current.current)positions.set(agent.id,current.current);
      if(activity){const previous=activity.get(agent.id),generation=agent.generation??0,kind=job.current?.kind??'rest',label=job.current?.label??'Considering surroundings',traveling=route.current.length>0;if(!previous||previous.cell!==current.current||previous.generation!==generation||previous.kind!==kind||previous.label!==label||previous.destination!==job.current?.cell||previous.walking!==walking||previous.traveling!==traveling||previous.blocked!==stalled)activity.set(agent.id,{cell:current.current,destination:job.current?.cell,generation,kind,label,walking,traveling,blocked:stalled});}
      if(!route.current.length&&job.current?.kind==='social'){
        const intended=job.current.citizen,partner=intended===undefined?undefined:activity?.get(intended);
        // A citizen is not a waypoint. Contact must still be available when we arrive.
        if(partner&&(job.current.generation===undefined||job.current.generation===partner.generation)&&!partner.walking&&!partner.traveling&&canCitizenMeet(current.current,partner.cell)){
          const [x,,z]=regionPosition(partner.cell);if(Math.hypot(x-g.position.x,z-g.position.z)>.05)g.rotation.y=Math.atan2(x-g.position.x,z-g.position.z);
          if(!greet.current){greet.current=true;onSocial?.(agent.id,intended!);}
        }
      }
    }
    if(bodyVisual.current)bodyVisual.current.visible=!driving;if(roadVisual.current)roadVisual.current.visible=driving;
    phase.current+=frame*(walking?9:3);const wave=Math.sin(phase.current+agent.id*.71);
    const blend=1-Math.exp(-frame*14);
    for(let i=0;i<2;i++){const knee=knees.current[i],elbow=elbows.current[i],stride=i===0?wave:-wave;if(knee)knee.rotation.x=THREE.MathUtils.lerp(knee.rotation.x,walking?Math.max(0,-stride)*.78:0,blend);if(elbow)elbow.rotation.x=THREE.MathUtils.lerp(elbow.rotation.x,walking?-.25-Math.max(0,stride)*.48:-.12,blend);}
    if(left.current)left.current.rotation.x=THREE.MathUtils.lerp(left.current.rotation.x,walking?wave*.65:0,blend);
    if(right.current)right.current.rotation.x=THREE.MathUtils.lerp(right.current.rotation.x,walking?-wave*.65:0,blend);
    if(bodyVisual.current){bodyVisual.current.position.y=THREE.MathUtils.lerp(bodyVisual.current.position.y,walking?.012*Math.abs(wave):.003*Math.sin(phase.current),blend);bodyVisual.current.rotation.z=THREE.MathUtils.lerp(bodyVisual.current.rotation.z,walking?.035*wave:0,blend);}
    const task=job.current?.kind,working=!route.current.length&&(task==='work'||task==='research'||task==='market');
    if(arm.current)arm.current.rotation.x=THREE.MathUtils.lerp(arm.current.rotation.x,walking?-wave*.48:greet.current&&task==='social'?-1.15+wave*.4:working?-.65+wave*.28:0,blend);
    if(otherArm.current)otherArm.current.rotation.x=THREE.MathUtils.lerp(otherArm.current.rotation.x,walking?wave*.48:working?-.55-wave*.22:0,blend);
  });});
  const appearance=worldCitizenAppearance(memoryContext,agent.id,agent.generation??0);
  const skin=appearance.skin,shirt=proxy?'#a96a35':roleColors[agent.career??agent.work]||colors[agent.faction];
  return <group dispose={null} ref={group} position={initialPosition} scale={WORLD_HUMAN_HEIGHT/.68} onClick={e=>{if(!proxy&&e.delta<=5){e.stopPropagation();onSelect?.(agent,current.current,e.shiftKey);}}}>
    <mesh position={[0,.009,0]} rotation={[-Math.PI/2,0,0]} geometry={assets.contact} material={assets.contactMaterial} scale={[.13,.09,1]}/>{!proxy&&agent.vehicle===1&&<group ref={roadVisual} visible={false} scale={.25}><TransportBody kind="mobility" color={colors[agent.faction]}/></group>}<group ref={bodyVisual}>
    <mesh position={[0,.43,0]} geometry={assets.rounded} scale={[.104*appearance.width*(appearance.presentation==="female"?.94:1),.135,.068]} material={assets.material(shirt,'fabric')}/><mesh position={[0,.335,0]} geometry={assets.rounded} scale={[.084,.05,.055]} material={assets.material('#344555','fabric')}/>
    <mesh position={[0,.605,0]} geometry={assets.head} scale={[appearance.head,1,appearance.head]} material={assets.material(skin)}/>
    <mesh position={[0,.65,0]} geometry={assets.hair} scale={[appearance.head,1+appearance.hairStyle*.07,appearance.head]} material={assets.material(proxy?"#d9a548":appearance.hair)}/>{appearance.presentation==="female"&&<mesh position={[0,.576,-.05]} geometry={assets.rounded} scale={[.079,.116,.052]} material={assets.material(appearance.hair)}/>}{[-1,1].map(side=><mesh key={side} position={[side*.028,.614,.069]} geometry={assets.rounded} scale={[.009,.006,.004]} material={assets.material(appearance.eye)}/>)}<mesh position={[0,.598,.073]} geometry={assets.rounded} scale={[.010*appearance.nose,.015,.012]} material={assets.material(skin)}/><mesh position={[0,.577,.066]} geometry={assets.rounded} scale={[.016,.003,.003]} material={assets.material('#805e54')}/>
    {[-1,1].map((side,i)=><group key={side} ref={i===0?left:right} position={[side*.052,.31,0]}><mesh position={[0,-.073,0]} geometry={assets.rounded} scale={[.043,.085,.045]} material={assets.material('#344555','fabric')}/><group ref={g=>{knees.current[i]=g;}} position={[0,-.145,0]}><mesh position={[0,-.062,0]} geometry={assets.rounded} scale={[.038,.076,.038]} material={assets.material('#344555','fabric')}/><mesh position={[0,-.125,.028]} geometry={assets.rounded} scale={[.045,.033,.065]} material={assets.material('#202b35')}/></group></group>)}
    {[1,-1].map((side,i)=><group key={side} ref={i===0?arm:otherArm} position={[side*.125,.52,0]}><mesh position={[0,-.045,0]} geometry={assets.rounded} scale={[.038,.065,.038]} material={assets.material(shirt,'fabric')}/><group ref={g=>{elbows.current[i]=g;}} position={[0,-.105,0]}><mesh position={[0,-.049,0]} geometry={assets.rounded} scale={[.03,.065,.031]} material={assets.material(skin)}/><mesh position={[0,-.11,.008]} geometry={assets.rounded} scale={[.032,.035,.027]} material={assets.material(skin)}/>{i===0&&(proxy||[2,5,6,7,8,9].includes(agent.work))&&<mesh position={[0,-.125,.03]} geometry={assets.box} scale={[.13,.07,.07]} material={assets.material('#8e7150')}/>}</group></group>)}
  </group></group>;
}
/** Reusable local mesh equipment, bounded to the construction work marker.
 * Motion is illustrative, not a vehicle-control or real excavation command. */
function ConstructionPlant({variant,paused}:{variant:number;paused:boolean}){
 const boom=useRef<THREE.Group>(null);
 useFrame((state)=>{if(!paused&&boom.current)boom.current.rotation.z=.12*Math.sin(state.clock.elapsedTime*.6);});
 const part=(p:[number,number,number],size:[number,number,number],color:string)=><mesh position={p}><boxGeometry args={size}/><meshStandardMaterial color={color}/></mesh>;
 return <group scale={.75}>{part([0,.13,0],[.66,.18,.88],'#333b3e')}{part([0,.31,0],[.53,.24,.67],'#d7a02d')}{part([0,.52,-.13],[.37,.32,.32],'#244a5d')}
 {variant===0?<group>{part([0,.95,0],[.13,1.15,.13],'#d7a02d')}<group ref={boom} position={[0,1.52,0]}>{part([.35,0,0],[.91,.09,.12],'#d7a02d')}{part([.71,-.24,0],[.025,.50,.025],'#333b3e')}{part([.71,-.51,0],[.13,.09,.13],'#333b3e')}</group></group>:variant===1?<group ref={boom} position={[0,.31,.33]}>{part([0,.09,.27],[.17,.13,.47],'#d7a02d')}{part([0,.02,.48],[.54,.22,.24],'#8c9293')}</group>:<mesh position={[0,.50,.22]} rotation={[Math.PI/2,.3,0]}><cylinderGeometry args={[.22,.29,.43,10]}/><meshStandardMaterial color="#e5dfcc"/></mesh>}
 </group>;
}
/** Maintenance mascot. No file, ticket, database, citizen or building mutation authority. */
function MaintenanceLeviathan({paused,blocked,labels,position,transfer,patrol}:{paused:boolean;blocked:ReadonlySet<number>;labels:boolean;position:React.MutableRefObject<THREE.Vector3|null>;transfer:React.MutableRefObject<VirtualTransferWitness|null>;patrol:React.MutableRefObject<WorldPatrolReport>}){
 const root=useRef<THREE.Group>(null),tail=useRef<THREE.Group>(null),jaw=useRef<THREE.Group>(null),legs=useRef<(THREE.Group|null)[]>([]),clock=useRef(0),wait=useRef(0),lastRead=useRef(-2),way=useRef<GridCell[]>([]),siteIndex=useRef(0);
 const spawn=useMemo(()=>allocateWorldSpawns([{x:-21,z:-15}],blocked,[])[0]??WORLD_SPAWN,[]),cell=useRef(spawn),initial=useMemo(()=>regionPosition(spawn),[spawn]);
 const [status,setStatus]=useState('PATROL / no diagnostic witness');
 const training=useRef<THREE.Group>(null),trainingParts=useRef<(THREE.Mesh|null)[]>([]),recycled=useRef(0),trainingActive=useRef(false);const [recycleCount,setRecycleCount]=useState(0);
 const targets=worldMaintenancePatrolTargets(),destination=useRef(0),patrolGoal=useRef<GridCell|null>(null),visited=useRef(new Set<number>()),failed=useRef(0),rounds=useRef(0);
 useEffect(()=>()=>{position.current=null;},[position]);
 useFrame((_,dt)=>{const g=root.current;if(!g)return;position.current=g.position;if(paused||document.hidden)return;const step=Math.min(.1,Math.max(0,dt));clock.current+=step;
  if(transfer.current?.method==='leviathan'){patrol.current={...patrol.current,phase:'transfer'};if(jaw.current)jaw.current.rotation.x=.28+.18*Math.sin(clock.current*5);return;}
  if(clock.current-lastRead.current>=2){lastRead.current=clock.current;const observation=assessMaintenanceWitness(getThemeCognitiveActivity());setStatus(observation.status+' · '+visited.current.size+'/'+WORLD_ZONES.length+' zones · target '+destination.current);patrol.current={zone:worldZoneId(cell.current.x,cell.current.z),target:destination.current,visited:[...visited.current],failed:failed.current,rounds:rounds.current,phase:way.current.length?'walking':'waiting'};}
  const reached=()=>{if(!patrolGoal.current||regionKey(cell.current)!==regionKey(patrolGoal.current)){wait.current=2;return;}patrolGoal.current=null;if(destination.current===worldZoneId(cell.current.x,cell.current.z)){visited.current.add(destination.current);if(visited.current.size===WORLD_ZONES.length){rounds.current++;visited.current.clear();visited.current.add(destination.current);}}destination.current=0;wait.current=4;trainingActive.current=true;};
  if(wait.current>0){wait.current-=step;}else if(!way.current.length){
    if(!destination.current)destination.current=targets[siteIndex.current++%targets.length];
    const leg=planWorldMaintenanceLeg(cell.current,destination.current,blocked);
    if(leg){patrolGoal.current=leg.goal;way.current=leg.route;if(!way.current.length)reached();}else{failed.current++;destination.current=0;patrolGoal.current=null;wait.current=4;}
  }
  const next=way.current[0];if(next){if(blocked.has(regionKey(next))){patrolGoal.current=null;way.current=blocked.has(regionKey(cell.current))?[]:[cell.current];wait.current=0;return;}const [x,,z]=regionPosition(next),dx=x-g.position.x,dz=z-g.position.z,d=Math.hypot(dx,dz),move=Math.min(d,step*4.2);if(d>1e-6){g.rotation.y=Math.atan2(dx,dz);g.position.x+=dx/d*move;g.position.z+=dz/d*move;g.position.y=regionSurfaceHeight(g.position.x,g.position.z);}if(d<=move+.0001){cell.current=next;way.current.shift();if(!way.current.length)reached();}}
  if(training.current){const active=trainingActive.current&&wait.current>0&&!next;training.current.visible=active;if(active){const k=Math.max(0,Math.min(1,(4-wait.current)/3));training.current.position.set(.95,0,.75);trainingParts.current.forEach((part,i)=>{if(part){part.position.set((i%2-.5)*.32+(i%2?1:-1)*k*.35,Math.max(.08,.18+Math.floor(i/2)*.31-k*.55),k*(i%3-.9)*.2);part.rotation.z=k*(i%2?1:-1)*1.1;part.scale.setScalar(Math.max(.05,1-Math.max(0,k-.65)*2.6));}});}else if(trainingActive.current&&!next&&wait.current<=0){trainingActive.current=false;recycled.current=Math.min(1e6,recycled.current+1);setRecycleCount(recycled.current);}else if(next&&trainingActive.current){trainingActive.current=false;recycled.current=Math.min(1e6,recycled.current+1);setRecycleCount(recycled.current);}}
  if(tail.current)tail.current.rotation.y=Math.sin(clock.current*2)*.21;if(jaw.current)jaw.current.rotation.x=wait.current>0?.18+.12*Math.sin(clock.current*3):.04;legs.current.forEach((leg,i)=>{if(leg)leg.rotation.x=next?Math.sin(clock.current*6+i*Math.PI)*.35:0;});
 });
 return <group ref={root} position={initial} scale={1.15}>
   <mesh position={[0,1.45,0]} rotation={[.25,0,0]}><sphereGeometry args={[1,12,8]}/><meshStandardMaterial color="#547342" roughness={.85}/></mesh>
   <mesh position={[0,2,.66]} rotation={[-.65,0,0]} scale={[.53,.85,.58]}><sphereGeometry args={[1,12,8]}/><meshStandardMaterial color="#66814c"/></mesh>
   <group position={[0,2.6,1.05]}><mesh scale={[.51,.40,.77]} position={[0,.14,.32]}><sphereGeometry args={[1,12,8]}/><meshStandardMaterial color="#66814c"/></mesh><group ref={jaw} position={[0,-.1,.18]}><mesh position={[0,-.10,.29]} scale={[.46,.15,.61]}><sphereGeometry args={[1,10,6]}/><meshStandardMaterial color="#435e38"/></mesh>{[-1,1].flatMap(side=>[0,1,2,3].map(i=><mesh key={`${side}-${i}`} position={[side*.30,.02,.02+i*.17]}><coneGeometry args={[.055,.15,5]}/><meshStandardMaterial color="#e3d8a9"/></mesh>))}</group>{[-1,1].map(side=><mesh key={side} position={[side*.41,.24,.25]}><sphereGeometry args={[.085,8,6]}/><meshBasicMaterial color="#f4b446"/></mesh>)}</group>
   <group ref={tail} position={[0,1.36,-.65]}><mesh rotation={[-Math.PI/2,0,0]} position={[0,-.12,-1.04]}><coneGeometry args={[.44,2.3,9]}/><meshStandardMaterial color="#425d37"/></mesh></group>
   {[-1,1].map((side,i)=><group key={side}><group ref={g=>{legs.current[i]=g;}} position={[side*.52,1.10,-.12]}><mesh position={[0,-.25,0]} scale={[.32,.61,.35]}><sphereGeometry args={[1,10,7]}/><meshStandardMaterial color="#465e38"/></mesh><mesh position={[0,-.94,.15]} scale={[.31,.15,.45]}><sphereGeometry args={[1,8,6]}/><meshStandardMaterial color="#394c2e"/></mesh></group><mesh position={[side*.38,1.65,.88]} rotation={[.65,0,side*.3]} scale={[.12,.35,.12]}><sphereGeometry args={[1,8,6]}/><meshStandardMaterial color="#526e3e"/></mesh></group>)}
   {[0,1,2,3,4].map(i=><mesh key={i} position={[0,2.35-i*.16,.10-i*.39]}><coneGeometry args={[.17,.34,5]}/><meshStandardMaterial color="#344e34"/></mesh>)}
   <group ref={training} visible={false}>{Array.from({length:6},(_,i)=><mesh key={i} ref={m=>{trainingParts.current[i]=m;}}><boxGeometry args={[.30,.30,.55]}/><meshStandardMaterial color={i>3?'#8d7352':'#9fa6a2'} roughness={.92}/></mesh>)}</group>
   {labels&&<Html position={[0,3.6,0]} center distanceFactor={14} style={{pointerEvents:'none',whiteSpace:'nowrap',background:'#263c28',color:'#d6f6b1',fontSize:'10px',padding:3}}>MAINTENANCE LEVIATHAN · {status} · {recycleCount} training structures recycled</Html>}
 </group>;
}
/** The volcano is a separate regional exclusion zone. Virtual portals have no real execution authority. */
function VolcanoPortal({paused,labels,plantTarget}:{paused:boolean;labels:boolean;plantTarget:React.MutableRefObject<THREE.Vector3|null>}){
 const ring=useRef<THREE.Group>(null),jaws=useRef<(THREE.Group|null)[]>([]),smoke=useRef<THREE.Group>(null),clock=useRef(0),[x,y,z]=regionPosition(WORLD_VOLCANO_CENTER);
 const plants=useMemo(()=>Array.from({length:36},(_,i)=>{const angle=i*Math.PI*2/36,cell={x:WORLD_VOLCANO_CENTER.x+Math.cos(angle)*WORLD_VOLCANO_RADIUS,z:WORLD_VOLCANO_CENTER.z+Math.sin(angle)*WORLD_VOLCANO_RADIUS};return {angle:volcanoPlantYaw(i),position:regionPosition(cell)};}),[]);
 const vines=useMemo(()=>plants.map((p,i)=>{const a=new THREE.Vector3(...p.position),b=new THREE.Vector3(...plants[(i+1)%plants.length].position);a.y+=.40;b.y+=.40;const delta=b.clone().sub(a);return {center:a.clone().add(b).multiplyScalar(.5),length:delta.length(),rotation:new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),delta.normalize())};}),[plants]);
 useFrame((_,dt)=>{if(paused||document.hidden)return;clock.current+=Math.min(dt,.1);if(ring.current)ring.current.rotation.z+=Math.min(dt,.1)*.55;
  for(let i=0;i<plants.length;i++){const jaw=jaws.current[i];if(!jaw)continue;const p=plants[i].position,target=plantTarget.current;const close=target&&Math.hypot(p[0]-target.x,p[2]-target.z)<.85;const pulse=close ? .12+.18*Math.abs(Math.sin(clock.current*9)) : .9+.08*Math.sin(clock.current*2+i);jaw.scale.y=pulse;}
  if(smoke.current)smoke.current.children.forEach((p,i)=>{const h=(clock.current*.45+i*.7)%4;p.position.y=.6+h;p.position.x=Math.sin(clock.current*.5+i)*h*.16;p.scale.setScalar(.4+h*.2);});});
 return <group>
  <mesh position={[x,y+.14,z]} rotation={[-Math.PI/2,0,0]}><circleGeometry args={[WORLD_CELL*1.25,48]}/><meshBasicMaterial color="#fe5a27"/></mesh>
  <group ref={ring} position={[x,y+.17,z]} rotation={[-Math.PI/2,0,0]}><mesh><ringGeometry args={[WORLD_CELL*.77,WORLD_CELL*1.15,48]}/><meshBasicMaterial color="#bd44ff" side={THREE.DoubleSide}/></mesh><mesh rotation={[0,0,.3]}><ringGeometry args={[WORLD_CELL*.35,WORLD_CELL*.55,24,1,0,Math.PI*1.55]}/><meshBasicMaterial color="#00e5ff" side={THREE.DoubleSide}/></mesh></group>
  <group ref={smoke} position={[x,y+.3,z]}>{Array.from({length:5},(_,i)=><mesh key={i} position={[0,i*.7,0]}><sphereGeometry args={[.5,8,6]}/><meshBasicMaterial color="#4c4054" transparent opacity={.19} depthWrite={false}/></mesh>)}</group>
  {vines.map((v,i)=><mesh key={`vine-${i}`} position={v.center} quaternion={v.rotation}><cylinderGeometry args={[.065,.065,v.length,5]}/><meshStandardMaterial color="#315522"/></mesh>)}
  {plants.map(({angle,position},i)=><group key={i} position={position} rotation={[0,-angle,0]}><mesh position={[0,.45,0]}><cylinderGeometry args={[.065,.105,.9,6]}/><meshStandardMaterial color="#4a8b39"/></mesh><group ref={g=>{jaws.current[i]=g;}} position={[0,.95,0]}><mesh rotation={[.72,0,0]} position={[0,.14,.12]}><sphereGeometry args={[.37,8,5,0,Math.PI*2,0,Math.PI/2]}/><meshStandardMaterial color="#76bf3f" side={THREE.DoubleSide}/></mesh><mesh rotation={[-.55,0,Math.PI]} position={[0,-.06,.12]}><sphereGeometry args={[.37,8,5,0,Math.PI*2,0,Math.PI/2]}/><meshStandardMaterial color="#a52e67" side={THREE.DoubleSide}/></mesh><mesh position={[0,.06,.26]}><sphereGeometry args={[.18,8,6]}/><meshBasicMaterial color="#e86b91"/></mesh></group></group>)}
  {labels&&<Html position={[x,y+8,z]} center distanceFactor={17} style={{pointerEvents:'none',whiteSpace:'nowrap',background:'#42172a',color:'#fff',fontSize:'11px',padding:4}}>VOLCANO · TRON PORTAL · FLYTRAP FENCE</Html>}
 </group>;
}
function CryptologyResearchFacility({data,labels,paused}:{data:ReturnType<typeof getHtpSnapshot>;labels:boolean;paused:boolean}){
 const hub=useRef<THREE.Group>(null);useFrame((_,dt)=>{if(!paused&&!document.hidden&&hub.current)hub.current.rotation.y+=Math.min(dt,.1)*.2;});
 const site=REGION_SITES.find(s=>s.id==='cryptology')!;
 return <group position={regionPosition(site.cell)}>
  <mesh position={[0,.08,0]}><cylinderGeometry args={[2.45,2.45,.16,12]}/><meshStandardMaterial color="#201041" metalness={.4}/></mesh>
  {data.slots.map((q,i)=>{const color=data.summary.enabled?HTP_COLORS[q.phase]:'#4b4763';return <group key={i} position={[(i%3-1)*1.15,0,(Math.floor(i/3)-1)*1.15]}><mesh position={[0,.58,0]}><boxGeometry args={[.85,1.0,.85]}/><meshStandardMaterial color="#241346" transparent opacity={.64} metalness={.35}/></mesh><mesh position={[0,1.14,0]}><octahedronGeometry args={[.24,0]}/><meshBasicMaterial color={color}/></mesh><mesh position={[0,.14,0]} rotation={[-Math.PI/2,0,0]}><ringGeometry args={[.35,.42,12]}/><meshBasicMaterial color={color} side={THREE.DoubleSide}/></mesh>{labels&&<Html position={[0,1.42,0]} center distanceFactor={8} style={{pointerEvents:'none',fontSize:'9px',whiteSpace:'nowrap',color,background:'#08041e',padding:2}}>{q.name} · {q.solved} verified{q.staff?' · C'+(q.staff.id+1):''}</Html>}</group>;})}
  <group ref={hub} position={[0,1.9,0]}><mesh><icosahedronGeometry args={[.45,0]}/><meshBasicMaterial color="#c65aff" wireframe/></mesh></group>
  {labels&&<Html position={[0,2.65,0]} center distanceFactor={14} style={{pointerEvents:'none',whiteSpace:'nowrap',background:'#100b29',color:'#ec9cff',fontSize:'11px',padding:4}}>HACK THE PLANET · {data.summary.solved} VERIFIED LESSONS</Html>}
 </group>;
}

/** One presentation world, existing civilization remains the sole economic/lifecycle owner. */
export function AvatarWorld({firstPerson=false,visionYaw,visionSelection,visionInspectTerrain=true,visionScanRequest=0,onVisionCapture,onSurveyView,inspectedCitizen,onInspect,followCitizen,onFollowCitizen,inspectionOnly=false,randomTronDrills=false,children,guest,paused,proxyCount=0,onMoving,onStatus,onEncounter,autonomous,follow,manual,travel,locate,onActivity,avatarPaused,onMount,riderSupported=true,showLabels=false,onStats,onPopulation,policy=localWorldPolicy,construction=localWorldConstruction,environment=localWorldEnvironment,policySource="local fallback",cutaway,sprint,trafficPolicy=1,materialURLs=EMPTY_WORLD_MATERIALS,shadowSize=0,onHomeEnter,contactScreen,renderBudget}:{renderBudget?:number;onHomeEnter?:()=>void;contactScreen?:React.ReactNode;materialURLs?:WorldMaterialURLs;shadowSize?:number;firstPerson?:boolean;visionYaw:React.MutableRefObject<number>;visionSelection?:WorldInspection|null;visionInspectTerrain?:boolean;visionScanRequest?:number;onVisionCapture?:(request:number,frame:WorldVisionCapture|null)=>void;onSurveyView?:(view:NonNullable<WorldVisionCapture["viewpoint"]>)=>void;inspectedCitizen?:{id:number;generation:number};followCitizen?:{id:number;generation:number}|null;onFollowCitizen?:(v:{id:number;generation:number}|null)=>void;trafficPolicy?:number;inspectionOnly?:boolean;randomTronDrills?:boolean;onInspect?:(value:WorldInspection)=>void;sprint?:React.MutableRefObject<boolean>;cutaway?:string;environment?:WorldEnvironmentProfile;construction?:WorldConstructionProfile;policy?:WorldAutonomyProfile;policySource?:string;onStats?:(v:WorldLiveStats)=>void;onPopulation?:(value:WorldPopulationWitness)=>void;showLabels?:boolean;children:React.ReactNode;guest?:React.ReactNode;paused:boolean;proxyCount?:number;onMoving:(v:boolean)=>void;onStatus:(s:string)=>void;onEncounter:()=>void;autonomous:boolean;follow:boolean;manual:React.MutableRefObject<GridCell|null>;travel:{id:string;seq:number}|null;locate:number;onActivity:(s:string)=>void;avatarPaused:boolean;onMount?:(v:boolean)=>void;riderSupported?:boolean}){
  const textures=useWorldMaterialTextures(materialURLs);
  const assets=useMemo(makeCitizenAssets,[]);
  useEffect(()=>assets.setFabric(textures.fabric),[assets,textures.fabric]);
  useEffect(()=>()=>assets.dispose(),[assets]);
  const [snapshot,setSnapshot]=useState(getCivilizationVisualSnapshot);
  useEffect(()=>{const timer=window.setInterval(()=>setSnapshot(getCivilizationVisualSnapshot()),2000);return()=>window.clearInterval(timer);},[]);
  const era=civilizationEra(snapshot),form=dragonForm(era);
  const observedCell=getRegionalPresence().cell;
  const visualEnvironment=sampleWorldEnvironment(snapshot.tick,snapshot.infrastructure?.regions[0]?.utility.rain??null,environment,worldZoneId(observedCell.x,observedCell.z));
  const districtBuildings=snapshot.civicLife?.buildings??[],districtKey=districtBuildings.map(b=>regionKey(b.cell)+':'+b.kind).join(','),homeKey=snapshot.homes.join(','),count=Math.max(0,Math.min(8,Math.floor(proxyCount)||0));
  const layout=useMemo(()=>{const l=settlementLayout(snapshot,!!guest);if(count)yardCells.forEach(c=>l.blocked.add(cellKey(c)));return l;},[homeKey,!!guest,count>0]);
  const regionalBuildings=useMemo(()=>regionBuildings(snapshot.stage,snapshot.homes,districtBuildings),[snapshot.stage,homeKey,districtKey]);
  const cityBuildings=useMemo(()=>[...layout.houses,...regionalBuildings],[layout,regionalBuildings]);
  const studyProjects=snapshot.curriculum.projects,studyPlotKey=studyProjects.map(p=>regionKey(p.cell)).join(";");
  const studyPlots=useMemo(()=>new Set(studyProjects.map(p=>regionKey(p.cell))),[studyPlotKey]);
  const ordinaryBuildings=useMemo(()=>cityBuildings.filter(b=>!studyPlots.has(regionKey(b.cell))),[cityBuildings,studyPlots]);
  const baseBlocked=useMemo(()=>regionObstacles(layout.blocked,snapshot.stage,snapshot.homes,districtBuildings),[layout,snapshot.stage,homeKey,districtKey]);
  // Reserve a free adjacent parcel, never replace an existing citizen property.
  const homePlot=useMemo(()=>[{x:5,z:9},{x:7,z:9},{x:5,z:11},{x:7,z:11}].find(c=>!baseBlocked.has(regionKey(c))&&!regionRoad(c)&&!studyPlots.has(regionKey(c))&&!ordinaryBuildings.some(b=>regionKey(b.cell)===regionKey(c))),[baseBlocked,ordinaryBuildings,studyPlots]);
  const blocked=useMemo(()=>{const copy=new Set(baseBlocked);if(homePlot)copy.add(regionKey(homePlot));return copy;},[baseBlocked,homePlot]);
  const traffic=useMemo(()=>new WorldTraffic(blocked),[]);
  const driverRef=useRef<WorldTraffic["drivers"][number]|null>(null),[driver,setDriver]=useState<WorldTraffic["drivers"][number]|null>(null);
  const interiorRef=useRef<InteriorSession|null>(null),[interior,setInterior]=useState<InteriorSession|null>(null);
  const [sceneRevision,setSceneRevision]=useState(0);void sceneRevision;
  useEffect(()=>()=>traffic.releaseOperator(),[traffic]);
  useEffect(()=>traffic.updateObstacles(blocked),[traffic,blocked]);
  const presence=useRef<RegionalPresence>(getRegionalPresence());
  const researchComputer=useMemo(()=>new WorldResearchComputer(),[snapshot.memory.context]);
  const siteLedger=useMemo(()=>new WorldSiteLedger(),[snapshot.memory.context]);
  const journal=useMemo(()=>new WorldQuestJournal(),[snapshot.memory.context]);
  const selectedBuilding=ordinaryBuildings.find(b=>`${b.cell.x},${b.cell.z}`===cutaway);
  const visionPlot=useMemo(():WorldVisionPlot|undefined=>{
    const target=visionSelection;if(!firstPerson||!target)return;
    if(target.kind==="building"){
      const b=cityBuildings.find(b=>`${b.cell.x},${b.cell.z}`===target.key);
      const study=studyProjects.find(p=>`${p.cell.x},${p.cell.z}`===target.key);
      if(study)return {key:worldInspectionKey(target),cell:study.cell,zone:worldZoneId(study.cell.x,study.cell.z),kind:"Study workshop",width:study.width,depth:study.depth,wallHeight:study.height,artifact:study.artifact,source:"Curriculum project geometry"};
      if(!b)return;
      const kind="kind" in b?String(b.kind):"house",base={key:worldInspectionKey(target),cell:b.cell,zone:worldZoneId(b.cell.x,b.cell.z),kind,faction:b.faction,source:"Live settlement plot"};
      if(era<2)return {...base,style:"Legacy house mesh",roof:"pitched",floors:1,width:1.02,depth:1.02,wallHeight:1.24,wall:colors[b.faction]};
      const d=designWorldBuilding(b.cell,b.faction,era,kind,construction);
      return {...base,style:d.style,roof:d.roof,floors:d.floors,width:d.width,depth:d.depth,wallHeight:d.floors*d.floorHeight,wall:d.wall,window:d.window,trim:d.trim};
    }
    const site=target.kind==="site"?REGION_SITES.find(s=>s.id===target.id):undefined;
    const cell=site?.cell??(target.kind==="terrain"?{x:target.x,z:target.z}:undefined);
    if(!cell||!regionValid(cell))return;
    const kind=site?.kind??(inVolcanoZone(cell.x,cell.z)?"Volcanic terrain":regionRoad(cell)?"Road":regionalOcean(cell)?"Ocean":regionLake(cell)?"Lake":regionRiver(cell)?"River":regionTree(cell)?"Tree plot":"Land");
    return {key:worldInspectionKey(target),cell,zone:worldZoneId(cell.x,cell.z),kind,elevation:regionHeight(cell.x,cell.z),source:site?"Registered regional site":"Terrain grid"};
  },[firstPerson,visionSelection,cityBuildings,studyProjects,era,construction]);
  const buildingsSummary=useMemo(()=>cityBuildings.map(b=>({key:`${b.cell.x},${b.cell.z}`,kind:('kind' in b?b.kind:undefined) as string|undefined??'house',faction:b.faction})).slice(0,256),[cityBuildings]);
  const body=useRef<THREE.Group>(null),current=useRef<GridCell>(presence.current.cell),route=useRef<GridCell[]>([]),moving=useRef(false),intent=useRef<{site?:string;citizen?:number;generation?:number;label:string}|null>(null),positions=useRef(new Map<number,GridCell>()),activities=useRef(new Map<number,CitizenPresence>()),socialCount=useRef(0),lastSocial=useRef(""),activityClock=useRef(0),activeWorldSeconds=useRef(0),lastLocate=useRef(-1),cooldown=useRef(0),lastTravel=useRef(0);
  const civicSession=useMemo(()=>{const council=new WorldCivicCouncil(),saved=readWorldCivicCheckpoint(snapshot.memory.context);if(saved)council.restore(saved);return {council,offset:(saved?.second??0)-Math.floor(activeWorldSeconds.current)};},[snapshot.memory.context]),council=civicSession.council;
  const actors=useRef(new Map<string,ActorGroundPoint>()),reservations=useMemo(()=>new CrowdReservations(),[]),navigators=useRef(new Map<string,CrowdNavigationLearning>()),minds=useRef(new Map<string,WorldIntentMind>());
  const primaryMind=useMemo(()=>makePersistentMind(WORLD_PRIMARY_SLOT,0,snapshot.memory.context,policy,true),[snapshot.memory.context]),primaryThinkingTime=useRef(0),meetingPairs=useRef(new Map<string,number>());
  useEffect(()=>primaryMind.configure(policy),[primaryMind,policy]);
  const primaryNav=useMemo(()=>new CrowdNavigationLearning(),[]),primaryStall=useRef(0),primaryBest=useRef(Infinity),primaryRetry=useRef(0),primaryFailures=useRef(0),primaryNoMotion=useRef(0);
  // Reserve initial avatar, guest and proxy cells; one deterministic cell per citizen.
  const visualBudget=Number.isFinite(renderBudget)?Math.max(64,Math.min(256,Math.floor(renderBudget!))):128;
  const sceneCitizens=useMemo(()=>{const all=snapshot.citizens;if(all.length<=visualBudget)return all;const offset=(Math.floor(snapshot.tick/48)*visualBudget)%all.length;const selected=all.slice(offset,offset+visualBudget).concat(all.slice(0,Math.max(0,offset+visualBudget-all.length)));const pinned=followCitizen&&all.find(a=>a.id===followCitizen.id&&a.generation===followCitizen.generation);if(pinned&&!selected.some(a=>a.id===pinned.id))selected[selected.length-1]=pinned;return selected;},[snapshot.citizens,snapshot.tick,visualBudget,followCitizen]);
  const homesByCitizen=useMemo(()=>{const map=new Map<number,GridCell>();const used=new Map<number,number>();for(const a of snapshot.citizens){const zone=a.homeZone??5;if(zone===5)continue;const houses=districtBuildings.filter(b=>b.zone===zone&&b.kind==='house');if(!houses.length)continue;const index=used.get(zone)??0;used.set(zone,index+1);map.set(a.id,houses[Math.floor(index/3)%houses.length].cell);}return map;},[snapshot.citizens,districtKey]);
  const citizenSpawns=useMemo(()=>allocateWorldSpawns(sceneCitizens.map(a=>homesByCitizen.get(a.id)??citizenDestination({...a,work:a.id%4})),blocked,[presence.current.cell,WORLD_SPAWN,...(guest?[WORLD_GUEST]:[]),...yardCells.slice(0,count)]),[sceneCitizens,homesByCitizen,blocked,!!guest,count]);
  useEffect(()=>{const g=body.current;if(g)actors.current.set("primary",g.position);return()=>{actors.current.delete("primary");};},[]);
  const dragon=useRef<THREE.Group>(null),dragonCell=useRef(getDragonGround()),dragonFlight=useRef<{plan:DragonFlight;elapsed:number;rider:boolean;purpose:"ride"|"summon"|"return"}|null>(null),airborne=useRef(false),mountedRef=useRef(false);
  const [mounted,setMounted]=useState(false);
  type Transfer={context:number;id:number;generation:number;method:WorldPortalMethod;elapsed:number;source:THREE.Vector3;origin:THREE.Vector3;portal:THREE.Vector3;landing:THREE.Vector3;miss:boolean;automatic:boolean;committed:boolean};
  const patrol=useRef<WorldPatrolReport>({zone:5,target:0,visited:[],rounds:0,failed:0,phase:"waiting"}),field=useRef<WorldFieldReport|undefined>(undefined),trial=useRef<WorldTrafficTrial|undefined>(undefined);
  const leviathanPosition=useRef<THREE.Vector3|null>(null),passenger=useRef<PathfinderPassenger|null>(null),transfer=useRef<Transfer|null>(null),transferProxy=useRef<THREE.Group>(null),plantTarget=useRef<THREE.Vector3|null>(null),drillClock=useRef(30);
  const [transferLabel,setTransferLabel]=useState<string|null>(null);
  const autoGoal=useRef<AvatarActivityPlan|null>(null),recent=useRef<string[]>([]),recall=useRef(false),autoRide=useRef(false),manualHold=useRef(0),returnPending=useRef(false),homeReturnAt=useRef(300);
  const questSecond=()=>Math.floor(activeWorldSeconds.current);
  const refreshStory=()=>{const rs=snapshot.infrastructure?.regions??[];
    const pressure:QuestContext['pressure']=rs.some(r=>r.utility.waterServed<r.utility.waterDemand)?'water':rs.some(r=>r.utility.served<r.utility.demand)?'power':rs.some(r=>r.stocks.food<Math.max(1,r.population))?'food':'none';
    const roster=snapshot.citizens;const second=questSecond();journal.observe({tick:snapshot.tick,second,weather:(["clear","cloudy","rain","storm"] as const)[visualEnvironment.weather.kind],pressure,roster});if(council.observe(second+civicSession.offset,roster,pressure))retainWorldCivicCheckpoint(snapshot.memory.context,council.checkpoint());};
  useEffect(()=>{if(!paused)refreshStory();},[journal,council,snapshot.tick,paused]);
  const clearAuto=()=>{primaryMind.finish(false);autoGoal.current=null;autoRide.current=false;recall.current=false;manualHold.current=20;};
  const initialDragonPosition=useMemo(()=>regionPosition(blocked.has(regionKey(dragonCell.current))?WORLD_SPAWN:dragonCell.current),[]);
  const parkDragon=(cell:GridCell)=>{dragonCell.current={...cell};setDragonGround(cell);dragon.current?.position.set(...regionPosition(cell));};
  const cancelFlight=()=>{const flight=dragonFlight.current;dragonFlight.current=null;airborne.current=false;if(flight?.rider){body.current?.position.set(...regionPosition(current.current));parkDragon(current.current);}else if(flight)parkDragon(blocked.has(regionKey(dragonCell.current))?WORLD_SPAWN:dragonCell.current);};
  const launchDragon=(cell:GridCell,rider:boolean,purpose:"ride"|"summon"|"return"=rider?"ride":"summon")=>{if(transfer.current||dragonFlight.current||paused||avatarPaused)return false;const from=rider?current.current:dragonCell.current;const plan=planDragonFlight(from,cell,blocked,form);if(!plan)return false;dragonFlight.current={plan,elapsed:0,rider,purpose};airborne.current=true;return true;};
  const returnDragon=()=>{if(mountedRef.current)return false;const pad=chooseDragonPad(dragonCell.current,blocked);if(!pad){onStatus('No clear dragon landing pad.');returnPending.current=false;return false;}if(regionKey(pad.cell)===regionKey(dragonCell.current)){returnPending.current=false;onStatus('Dragon parked at '+pad.name);return true;}if(launchDragon(pad.cell,false,'return')){returnPending.current=false;onStatus('Dragon returning to '+pad.name);return true;}returnPending.current=true;return false;};
  const summonDragon=()=>{returnPending.current=false;if(mountedRef.current)return false;if(dragonFlight.current){if(dragonFlight.current.purpose==='return'){recall.current=true;onStatus('Dragon recall queued; landing before return to Sarah.');return true;}return dragonFlight.current.purpose==='summon';}const goal=dragonLandingNear(current.current,blocked);if(!goal)return false;if(regionKey(goal)===regionKey(dragonCell.current)){onStatus('Dragon is beside Sarah.');return true;}if(launchDragon(goal,false,'summon')){onStatus('Dragon summoned to Sarah.');return true;}return false;};
  const initialPosition=useMemo(()=>regionPosition(blocked.has(regionKey(current.current))?WORLD_SPAWN:current.current),[]);
  const camera=useThree(s=>s.camera),controls=useThree(s=>s.controls) as unknown as {target:THREE.Vector3;update:()=>void}|null;
  const target=useMemo(()=>new THREE.Vector3(),[]),delta=useMemo(()=>new THREE.Vector3(),[]),trackedKey=useRef("");
  // First-person virtual vision uses the same avatar body pose, not a webcam
  // or a second simulated agent. Pointer drag changes look only.
  const gl=useThree(s=>s.gl),scene=useThree(s=>s.scene),lastSurveyAt=useRef(0),surveyDirection=useMemo(()=>new THREE.Vector3(),[]),lastVisionScan=useRef(visionScanRequest),visionActive=useRef(false),visionPitch=useRef(0),visionBodyYaw=useRef(0);
  const surveyCamera=useMemo(()=>new THREE.PerspectiveCamera(EMBODIED_VISION.fov,480/270,EMBODIED_VISION.near,1500),[]);
  const surveyTarget=useMemo(()=>new THREE.WebGLRenderTarget(480,270,{depthBuffer:true}),[]);
  const surveyPixels=useMemo(()=>new Uint8Array(480*270*4),[]);
  useEffect(()=>()=>surveyTarget.dispose(),[surveyTarget]);
  const eyeTarget=useMemo(()=>new THREE.Vector3(),[]);
  useEffect(()=>{
    if(!firstPerson)return;
    const canvas=gl.domElement,oldTouch=canvas.style.touchAction;canvas.style.touchAction='none';
    let pointer:number|undefined,lastX=0,lastY=0;
    const down=(e:PointerEvent)=>{if(pointer!==undefined||e.button!==0&&e.button!==2)return;pointer=e.pointerId;lastX=e.clientX;lastY=e.clientY;};
    const move=(e:PointerEvent)=>{if(e.pointerId!==pointer)return;const dx=e.clientX-lastX,dy=e.clientY-lastY;lastX=e.clientX;lastY=e.clientY;if(!Number.isFinite(dx)||!Number.isFinite(dy))return;const next=embodiedLook(visionYaw.current,visionPitch.current,dx,dy);visionYaw.current=constrainEmbodiedYaw(next.yaw,body.current?.rotation.y??visionBodyYaw.current);visionPitch.current=next.pitch;};
    const up=(e:PointerEvent)=>{if(e.pointerId===pointer)pointer=undefined;};const blur=()=>{pointer=undefined;};
    canvas.addEventListener('pointerdown',down);canvas.addEventListener('pointermove',move);canvas.addEventListener('pointerleave',up);window.addEventListener('pointerup',up);window.addEventListener('pointercancel',up);window.addEventListener('blur',blur);
    return()=>{canvas.style.touchAction=oldTouch;canvas.removeEventListener('pointerdown',down);canvas.removeEventListener('pointermove',move);canvas.removeEventListener('pointerleave',up);window.removeEventListener('pointerup',up);window.removeEventListener('pointercancel',up);window.removeEventListener('blur',blur);};
  },[firstPerson,gl,visionYaw]);

  useEffect(()=>()=>{if(visionActive.current&&camera instanceof THREE.PerspectiveCamera){camera.near=.1;if(camera.fov===70)camera.fov=45;camera.updateProjectionMatrix();}},[camera]);
  useEffect(()=>()=>markRegionProjectionInactive(),[]);
  const project=()=>publishRegionProjection({x:presence.current.cell.x,z:presence.current.cell.z,mode:presence.current.mode,encounters:presence.current.encounters,visits:Object.values(presence.current.visits).reduce((n,v)=>n+v,0),citizens:[...activities.current].map(([id,a])=>({id,x:a.cell.x,z:a.cell.z,walking:a.walking})),sites:REGION_SITES.map(s=>({id:s.id,name:s.name,kind:s.kind,...s.cell}))});
  const publish=(last:string)=>{presence.current={...presence.current,cell:{...current.current},mode:autonomous?'auto':'manual',last};publishRegionalPresence(presence.current);project();onStatus(last);};
  const cancelTransfer=()=>{const t=transfer.current;transfer.current=null;plantTarget.current=null;setTransferLabel(null);if(t?.method==='dragon'){airborne.current=false;parkDragon(blocked.has(regionKey(dragonCell.current))?WORLD_SPAWN:dragonCell.current);}};
  const beginTransfer=(command:string,automatic=false)=>{const m=/^tron-transfer:(avatar|dragon|plants|leviathan):(\d{1,10}):(\d{1,10})$/.exec(command);if(!m)return false;const method=m[1] as WorldPortalMethod,id=Number(m[2]),generation=Number(m[3]),context=snapshot.memory.context;
    if(inspectionOnly||paused||avatarPaused||transfer.current||passenger.current?.id===id&&passenger.current.generation===generation||!canDispatchWorldTron(context,id,generation)||!snapshot.citizens.some(a=>a.id===id&&a.generation===generation)){onStatus('Transfer rejected: not a current virtual citizen or already queued.');return true;}
    const cell=positions.current.get(id);if(!cell||activities.current.get(id)?.generation!==generation||(method==='dragon'&&(mountedRef.current||dragonFlight.current||!dragon.current))){onStatus('Transfer unavailable: citizen position or idle dragon not available.');return true;}
    const source=new THREE.Vector3(...regionPosition(cell)),portal=new THREE.Vector3(...regionPosition(WORLD_VOLCANO_CENTER));portal.y+=.2;
    if(method==='leviathan'&&(!leviathanPosition.current||Math.hypot(source.x-leviathanPosition.current.x,source.z-leviathanPosition.current.z)>4)){onStatus('Leviathan transfer requires a simulated citizen within 4 world units of its patrol.');return true;}
    const drop=worldVolcanoDrop(Math.random(),Math.random()),miss=method==='dragon'&&drop.miss;
    const rim=method==='plants'?{x:WORLD_VOLCANO_CENTER.x,z:WORLD_VOLCANO_CENTER.z+WORLD_VOLCANO_RADIUS}:drop.cell;
    const landing=miss||method==='plants'?new THREE.Vector3(...regionPosition(rim)):portal.clone();
    transfer.current={context,id,generation,method,elapsed:0,source,origin:method==='leviathan'?leviathanPosition.current!.clone():dragon.current?.position.clone()??source.clone(),portal,landing,miss,automatic,committed:false};
    setTransferLabel(`C${id+1} G${generation} · ${method.toUpperCase()} virtual portal`);if(method==='dragon')airborne.current=true;onStatus('Simulated '+method+' transfer underway. No real agent actions.');return true;};
  const finish=(message:string)=>{if(field.current?.status==='traveling')field.current={...field.current,status:'cancelled',tick:snapshot.tick};route.current=[];intent.current=null;primaryStall.current=0;primaryBest.current=Infinity;primaryFailures.current=0;primaryNoMotion.current=0;reservations.release("primary");if(moving.current){moving.current=false;onMoving(false);}cooldown.current=3;publish(message);};
  const mountDragon=()=>{if(dragonFlight.current||mountedRef.current||!riderSupported||!body.current||Math.hypot(dragonCell.current.x-current.current.x,dragonCell.current.z-current.current.z)>1.5)return false;finish('Mounted dragon. Select a destination to fly.');body.current.position.set(...regionPosition(current.current));parkDragon(current.current);mountedRef.current=true;setMounted(true);onMount?.(true);return true;};
  const dismountDragon=()=>{if(!mountedRef.current||dragonFlight.current)return false;mountedRef.current=false;setMounted(false);onMount?.(false);parkDragon(current.current);finish('Dismounted.');returnPending.current=true;returnDragon();return true;};
  const begin=(cell:GridCell,label:string,extra?:{site?:string;citizen?:number;generation?:number})=>{if(interiorRef.current||driverRef.current){onStatus("Exit the vehicle or interior before navigation.");return;}if(paused||avatarPaused||!body.current){onStatus(avatarPaused?"Avatar motion paused by CORE.":"World paused.");return false;}if(mountedRef.current){if(dragonFlight.current){onStatus('Flight in progress; land before selecting another destination.');return false;}if(!launchDragon(cell,true)){onStatus('No safe dragon landing: '+label);return false;}intent.current={label,...extra};publish('Flying to '+label);return true;}const plan=planCrowdRoute(body.current.position,cell,blocked,actors.current,reservations.occupied('primary'),label==='manual step'?0:label==='Sarah’s home entrance'?1:2);if(!plan||!reservations.reserve('primary',plan.goal)){publish('No clear walkable route: '+label);return false;}route.current=plan.route;primaryStall.current=0;primaryBest.current=Infinity;primaryFailures.current=0;intent.current={label,...extra};if(!plan.route.length){arrive();return true;}if(!moving.current){moving.current=true;onMoving(true);}publish('Pursuing '+label);return true;};
  const arrive=()=>{primaryNav.finish(true);const goal=intent.current;
   if(goal?.label==='Sarah’s home entrance'&&autonomous&&!inspectionOnly&&!manual.current&&!interiorRef.current&&!driverRef.current&&!mountedRef.current&&!dragonFlight.current&&!transfer.current&&Math.hypot(current.current.x-HOME_WORLD_CELL.x,current.current.z-HOME_WORLD_CELL.z)<=1.7&&onHomeEnter){finish("Entered Sarah’s home after an autonomous outing.");onHomeEnter();return;}
   let contact=false;let message=goal?'Reached '+goal.label:'Reached '+regionSiteNear(current.current).name;if(goal?.site){const site=REGION_SITES.find(s=>s.id===goal.site);if(site){if(!paused&&Math.hypot(current.current.x-site.cell.x,current.current.z-site.cell.z)<=3)journal.record({kind:"arrival",actor:WORLD_PRIMARY_SLOT,generation:0,site:site.id,tick:snapshot.tick,second:questSecond()});presence.current.visits[goal.site]=Math.min(100000,(presence.current.visits[goal.site]||0)+1);message+=' · '+({market:'observing local commerce',clinic:'observing healthcare',forest:'exploring woodland',lake:'observing the lakeshore',mountain:'surveying terrain',farm:'observing farming',research:'observing research',town:'exploring settlement'}[site.kind]);}}if(goal?.citizen!==undefined){const a=snapshot.citizens.find(a=>a.id===goal.citizen&&a.generation===goal.generation),p=positions.current.get(goal.citizen);const available=goal.citizen===undefined?undefined:activities.current.get(goal.citizen);if(a&&p&&available&&available.generation===(a.generation??0)&&!available.walking&&!available.traveling&&Math.hypot(p.x-current.current.x,p.z-current.current.z)<=2){contact=true;recordWorldContact(snapshot.memory.context,WORLD_PRIMARY_SLOT,0,a.id,a.generation??0);presence.current.encounters=Math.min(100000,presence.current.encounters+1);onEncounter();message=`Met citizen ${a.id+1} G${a.generation??0} · ${WORLD_WORK_LABELS[a.work]} · skill ${a.skill??0} · ${a.xp??0} XP · ${a.wallet} credits`;}else message='Citizen moved away; select again.';}if(field.current?.status==='traveling'){
    const f=field.current,zone=worldZoneId(current.current.x,current.current.z),district=snapshot.civicLife?.districts.find(d=>d.id===zone);
    if(f.kind==='interview'&&contact&&goal?.citizen===f.id&&goal?.generation===f.generation){
      const life=snapshot.civicLife?.people.find(a=>a.id===f.id&&a.generation===f.generation);
      if(life){field.current={...f,status:'completed',tick:snapshot.tick,zone,health:life.health,hunger:life.hunger,motivation:life.motivation,profession:life.profession,purpose:life.aspiration};message+=' · Interview recorded: '+life.profession+' · purpose '+life.aspiration+' · hunger '+life.hunger+'%';}
      else field.current={...f,status:'failed',tick:snapshot.tick};
    }else if(f.kind==='investigation'&&zone===f.zone&&district){field.current={...f,status:'completed',tick:snapshot.tick,food:district.food,shortages:district.shortages};message+=' · District investigated: food '+district.food+' · unmet rations '+district.shortages;}
    else field.current={...f,status:'failed',tick:snapshot.tick};
   }const completed=autoGoal.current;if(completed&&goal?.site===completed.site.id){primaryMind.finish(completed.citizen===undefined||contact);recent.current=[...recent.current,completed.site.id].slice(-3);autoGoal.current=null;if(autoRide.current){autoRide.current=false;dismountDragon();}finish(message);cooldown.current=completed.dwell;}else finish(message);};
  useEffect(()=>{if(intent.current||autoGoal.current){cancelFlight();autoGoal.current=null;autoRide.current=false;finish("Learning context changed; reconsidering local objectives.");}field.current=undefined;trial.current=undefined;worldObservationChannel.clearVisionReceipt();},[snapshot.memory.context]);
  const choose=(cell:GridCell)=>{
    const site=REGION_SITES.find(s=>s.cell.x===cell.x&&s.cell.z===cell.z);
    const target: WorldInspection|undefined=site?{kind:"site",id:site.id}:undefined;
    routeWorldSceneSelection(inspectionOnly,target,onInspect,()=>{
      if(dragonFlight.current?.rider){onStatus("Flight in progress; land before selecting another destination.");return;}
      clearAuto();
      if(field.current?.status==='traveling')field.current={...field.current,status:'cancelled',tick:snapshot.tick};
      if(target)onInspect?.(target);
      begin(cell,site?.name??`terrain ${cell.x}, ${cell.z}`,site?{site:site.id}:undefined);
    });
  };
  // Observation lease is scoped to this actual World mount, independent of the menu.
  const observationOwner=useRef<symbol|undefined>(undefined);
  useEffect(()=>{const owner=worldObservationChannel.open();observationOwner.current=owner;return()=>{worldObservationChannel.close(owner);observationOwner.current=undefined;};},[]);
  useEffect(()=>{if(observationOwner.current)worldObservationChannel.select(observationOwner.current,inspectedCitizen);},[inspectedCitizen?.id,inspectedCitizen?.generation]);
  const meet=(a:CivilizationSnapshot['citizens'][number],c:GridCell,requestMeeting=false)=>{
    if(!requestMeeting){if(!firstPerson)onFollowCitizen?.({id:a.id,generation:a.generation??0});onInspect?.({kind:"citizen",id:a.id,generation:a.generation??0});return;}
    const target:WorldInspection={kind:"citizen",id:a.id,generation:a.generation??0};
    routeWorldSceneSelection(inspectionOnly,target,onInspect,()=>{
      if(dragonFlight.current?.rider)return;
      onInspect?.(target);
      clearAuto();
      const near=[{x:c.x+1,z:c.z},{x:c.x-1,z:c.z},{x:c.x,z:c.z+1},{x:c.x,z:c.z-1}].filter(p=>regionValid(p)&&!blocked.has(regionKey(p))).sort((x,y)=>Math.hypot(x.x-current.current.x,x.z-current.current.z)-Math.hypot(y.x-current.current.x,y.z-current.current.z));
      if(near[0])begin(near[0],societyIdentityName(a.id,a.generation??0),{citizen:a.id,generation:a.generation});
    });
  };
  useEffect(()=>{if(blocked.has(regionKey(dragonCell.current))&&!dragonFlight.current)parkDragon(WORLD_SPAWN);if(!interiorRef.current&&!driverRef.current&&blocked.has(regionKey(current.current))){cancelFlight();current.current={...WORLD_SPAWN};body.current?.position.set(...regionPosition(current.current));if(mountedRef.current)parkDragon(current.current);clearAuto();finish('Position relocated to safe spawn.');}},[blocked]);
  useEffect(()=>{if(!riderSupported&&mountedRef.current){cancelFlight();mountedRef.current=false;setMounted(false);onMount?.(false);parkDragon(current.current);clearAuto();finish('Rider rig no longer compatible; returned to safe ground.');returnPending.current=true;}},[riderSupported]);
  useEffect(()=>{if(paused||avatarPaused){if(dragonFlight.current?.purpose==='return')returnPending.current=true;clearAuto();cancelFlight();finish(avatarPaused?'Avatar motion paused by CORE.':'Navigation paused.');}},[paused,avatarPaused]);
  useEffect(()=>{if(!autonomous){clearAuto();if(intent.current){cancelFlight();finish('Manual control.');}else publish('Manual control.');}else{manualHold.current=0;publish('Autonomous exploration enabled.');}},[autonomous]);
  useEffect(()=>()=>{onMoving(false);onMount?.(false);},[onMoving,onMount]);
  const research=(agent:CivilizationSnapshot['citizens'][number],cell:GridCell)=>{
    const site=REGION_SITES.find(s=>s.id==='research'),data=snapshot.infrastructure;
    if(paused||!site||!data||blocked.has(regionKey(cell))||Math.hypot(cell.x-site.cell.x,cell.z-site.cell.z)>3||!snapshot.citizens.some(a=>a.id===agent.id&&(a.generation??0)===(agent.generation??0)))return;
    const metric=data.regions.some(r=>r.utility.waterServed<r.utility.waterDemand)?'water':data.regions.some(r=>r.utility.served<r.utility.demand)?'power':'food';
    const values=data.regions.map(r=>metric==='water'?r.utility.waterServed:metric==='power'?r.utility.served:r.stocks.food);
    if(researchComputer.execute(questSecond(),snapshot.tick,agent.id,agent.generation??0,metric,values)){journal.record({kind:"research",actor:agent.id,generation:agent.generation??0,site:site.id,tick:snapshot.tick,second:questSecond(),metric});const result=researchComputer.snapshot().last;if(result)recordWorldSocietyEvidence(snapshot.memory.context,{kind:"research",id:agent.id,generation:agent.generation??0,tick:snapshot.tick,site:REGION_SITES.indexOf(site),metric:["food","water","power"].indexOf(metric),result:Number(result.result)},true);}
  };
  const siteActivity=(agent:CivilizationSnapshot["citizens"][number],cell:GridCell,job:CitizenActivity)=>{if(!paused&&snapshot.citizens.some(a=>a.id===agent.id&&(a.generation??0)===(agent.generation??0))){if(siteLedger.record(agent,cell,job,snapshot.tick,blocked)){const site=REGION_SITES.find(s=>s.cell.x===job.cell.x&&s.cell.z===job.cell.z);if(site?.id==='cryptology'&&job.kind==='work')assignHtpResearcher(snapshot.memory.context,agent.id,agent.generation??0);if(site){journal.record({kind:job.kind==="work"?"work":"visit",actor:agent.id,generation:agent.generation??0,site:site.id,tick:snapshot.tick,second:questSecond()});recordWorldSocietyEvidence(snapshot.memory.context,{kind:job.kind==="work"?"work":"visit",id:agent.id,generation:agent.generation??0,site:REGION_SITES.indexOf(site),tick:snapshot.tick},true);}}}};
  const social=(a:number,b:number)=>{if(paused)return;const aa=activities.current.get(a),bb=activities.current.get(b);if(!aa||!bb||aa.walking||bb.walking||aa.traveling||bb.traveling||!canCitizenMeet(aa.cell,bb.cell))return;const key=[a,b].sort((x,y)=>x-y).join(':'),now=performance.now();if(now-(meetingPairs.current.get(key)??-100000)<12000)return;meetingPairs.current.delete(key);meetingPairs.current.set(key,now);while(meetingPairs.current.size>128)meetingPairs.current.delete(meetingPairs.current.keys().next().value!);recordWorldContact(snapshot.memory.context,a,aa.generation,b,bb.generation);journal.record({kind:"meeting",actor:a,generation:aa.generation,peer:b,peerGeneration:bb.generation,tick:snapshot.tick,second:questSecond()});recordWorldSocietyEvidence(snapshot.memory.context,{kind:"meeting",id:a,generation:aa.generation,peer:b,peerGeneration:bb.generation,tick:snapshot.tick},true);recordWorldSocietyEvidence(snapshot.memory.context,{kind:"meeting",id:b,generation:bb.generation,peer:a,peerGeneration:aa.generation,tick:snapshot.tick},true);socialCount.current=Math.min(100000,socialCount.current+1);lastSocial.current=`Citizens ${a+1} and ${b+1} met`;};
  useFrame((_,dt)=>{if(!body.current||document.hidden)return;const p=body.current.position,frame=Math.min(Math.max(dt,0),.1);
    if(!firstPerson&&controls&&lastLocate.current!==locate){lastLocate.current=locate;target.set(p.x,p.y+(mountedRef.current?1.25:.4),p.z);camera.position.copy(target).add(new THREE.Vector3(0,mountedRef.current?2.8:1.7,mountedRef.current?6.5:3.1));controls.target.copy(target);controls.update();}
    if(!paused)activeWorldSeconds.current+=frame;
    activityClock.current+=frame;if(activityClock.current>=1){activityClock.current=0;if(!paused)refreshStory();project();const entries=snapshot.citizens.flatMap(a=>{const row=activities.current.get(a.id);return row&&row.generation===a.generation?[row]:[];});
      if(onPopulation)onPopulation(countWorldPopulationWitness(snapshot.citizens,activities.current));
      const walking=entries.filter(a=>a.walking).length,traveling=entries.filter(a=>a.traveling).length,waiting=entries.filter(a=>a.blocked).length;
      const remoteCitizens=entries.filter(a=>!regionTown(a.cell)).length,siteActivitySnapshot=siteLedger.snapshot(),regionalVisits=siteActivitySnapshot.sites.reduce((n,s)=>n+s.visits,0),occupationalTasks=siteActivitySnapshot.sites.reduce((n,s)=>n+s.work,0),researchSnapshot=researchComputer.snapshot(),journalSnapshot=journal.snapshot(),councilSnapshot=council.snapshot();
      const society=snapshot.society,societyBy=new Map(society.profiles.map(a=>[a.id,a])),lifeBy=new Map(snapshot.civicLife?.people.map(a=>[a.id,a])??[]);
      // The directory uses every living model identity, not just the rotating
      // mesh cohort. Report actual live goals only when generation matches.
      const directory:WorldCitizenProfile[]=snapshot.citizens.flatMap((a):WorldCitizenProfile[]=>{
        const life=lifeBy.get(a.id),social=societyBy.get(a.id);if(!life||life.generation!==a.generation||!social||social.generation!==a.generation)return [];
        const scene=activities.current.get(a.id),observed=scene?.generation===a.generation?scene:undefined;
        return [{id:a.id,generation:a.generation,name:societyIdentityName(a.id,a.generation),faction:a.faction,role:a.work,profession:life.profession,phase:life.phase,residence:life.zone,age:life.ageYears,skill:a.skill,xp:a.xp,rank:a.level,wallet:a.wallet,health:life.health,hunger:life.hunger,illness:life.illness,injury:life.injury,education:life.education,motivation:life.motivation,experience:life.experience,purpose:life.aspiration,
         council:councilSnapshot.offices.some(o=>o.holder===a.id&&o.generation===a.generation),quests:social.completed,visits:social.visits,contacts:social.contacts,selfModel:a.selfModel,
         scene:observed?{zone:worldZoneId(observed.cell.x,observed.cell.z),kind:observed.kind,motion:paused?'paused':observed.blocked?'waiting':observed.traveling?'traveling':observed.walking?'moving':'stationary',cellX:observed.cell.x,cellZ:observed.cell.z,destinationZone:observed.destination?worldZoneId(observed.destination.x,observed.destination.z):undefined,destinationSite:observed.destination?REGION_SITES.find(site=>site.cell.x===observed.destination?.x&&site.cell.z===observed.destination?.z)?.id:undefined}:undefined}];
      });
      const avatarCell=interiorRef.current?interiorRef.current.entry:worldToGrid(p.x,p.z);
      const selected=visionSelection?.kind==='citizen'?directory.find(a=>a.id===visionSelection.id&&a.generation===visionSelection.generation):undefined;
      const zone=visionPlot?.zone??selected?.scene?.zone??worldZoneId(avatarCell.x,avatarCell.z),district=snapshot.civicLife?.districts.find(d=>d.id===zone),trafficEvidence=traffic.snapshot();
      if(trial.current?.status==='running'&&trial.current.policy!==trafficPolicy)trial.current={...trial.current,status:'cancelled'};
      if(trial.current?.status==='running'&&trafficEvidence.seconds-trial.current.startSecond>=20){const t=trial.current;trial.current={...t,status:'completed',endSecond:trafficEvidence.seconds,endTransitions:trafficEvidence.cellTransitions,endWaiting:trafficEvidence.waiting};}
      const environmentEvidence:WorldEnvironmentEvidence|undefined=district?{zone,scope:visionPlot||selected?.scene?'selected':'avatar',food:district.food,goods:district.goods,residents:district.residents,shortages:district.shortages,crimes:district.crimes,cases:district.cases,service:district.service,tax:district.taxRate,traffic:trafficEvidence,patrol:{...patrol.current,visited:[...patrol.current.visited]},field:field.current,trial:trial.current}:undefined;
      const cognition=getCitizenCognitionSnapshot();
      const citizenConversation=cognition?.tick===snapshot.tick?{tick:cognition.tick,population:cognition.population,participants:cognition.participants,selfModels:cognition.selfModels,reflections:cognition.reflections,sequence:cognition.sequence,studies:cognition.studies,marriages:cognition.marriages,weddings:cognition.weddings,leisure:cognition.leisure,projects:cognition.projects,anchor:cognition.anchor,births:cognition.births,deaths:cognition.deaths,residual:cognition.residual,packets:cognition.packets.slice(0,8)}:undefined;
      if(observationOwner.current!==undefined)worldObservationChannel.publish(observationOwner.current,{
        citizenConversation,
        environmentEvidence,tick:snapshot.tick,activeSeconds:Math.floor(activeWorldSeconds.current),citizens:snapshot.citizens.length,observed:entries.length,
        civilization:snapshot.civicLife?{deaths:snapshot.civicLife.deathCount,crimes:snapshot.civicLife.crimeCount,residentialZones:snapshot.civicLife.districts.filter(d=>d.residents>0).length,regionalHomes:snapshot.civicLife.buildings.filter(b=>b.kind==="house").length,businesses:snapshot.civicLife.businesses.filter(b=>!b.closed).length,transportRoutes:snapshot.civicLife.routes.length,shortages:Math.min(1e9,snapshot.civicLife.districts.reduce((n,d)=>n+d.shortages,0))}:undefined,
        ecosystem:snapshot.ecosystem?{zones:snapshot.ecosystem.zones.length,food:snapshot.ecosystem.zones.reduce((n,z)=>n+z.food,0),wood:snapshot.ecosystem.zones.reduce((n,z)=>n+z.wood,0),ore:snapshot.ecosystem.zones.reduce((n,z)=>n+z.ore,0),births:snapshot.ecosystem.births,construction:snapshot.ecosystem.building,pressure:snapshot.ecosystem.pressure,experiments:snapshot.ecosystem.experiments.length}:undefined,
        moving:walking,traveling,waiting,meetings:socialCount.current,worldPaused:paused,avatarPaused,
        avatarPosition:{x:p.x,y:p.y,z:p.z},avatarZone:regionValid(avatarCell)?worldZoneId(avatarCell.x,avatarCell.z):undefined,cameraMode:firstPerson?"first_person":"orbit",nearbySite:regionValid(avatarCell)?regionSiteNear(avatarCell).id:undefined,
        avatarActivity:paused||avatarPaused?"paused":dragonFlight.current?.rider?"flying":mountedRef.current?"mounted":moving.current?"walking":"observing",
        destinationSite:intent.current?.site&&REGION_SITES.some(s=>s.id===intent.current?.site)?intent.current.site:undefined,
        remoteCitizens,regionalVisits,occupationalTasks,researchJobs:researchSnapshot.completed,weather:("snow" in visualEnvironment.weather&&visualEnvironment.weather.snow)?"snow":(["clear","cloudy","rain","storm"] as const)[visualEnvironment.weather.kind],questsCompleted:journalSnapshot.completed,electedOffices:councilSnapshot.offices.filter(o=>o.holder!==null).length,
      },directory.length===snapshot.citizens.length&&directory.every(validWorldCitizenProfile)?directory:undefined);
      onActivity(`Active scene ${Math.floor(activeWorldSeconds.current)}s · ${CITY_ERAS[era]} · ${DRAGON_FORMS[form]} dragon ${airborne.current?(dragonFlight.current?.purpose??'airborne'):mountedRef.current?"mounted":"grounded"} · ${walking} moving / ${traveling} traveling · ${waiting} avoiding congestion · ${socialCount.current} meetings${lastSocial.current?' · '+lastSocial.current:''}`);
      if(onStats){const decisions=[primaryMind,...minds.current.values()].map(m=>m.snapshot()),primary=decisions[0],sumDecision=(k:"decisions"|"completed"|"failed"|"explored")=>decisions.reduce((n,v)=>n+v[k],0),goalCounts:Record<string,number>={};for(const d of decisions)if(d.active)goalCounts[d.active]=(goalCounts[d.active]??0)+1;const navigation=[primaryNav,...navigators.current.values()].map(n=>n.snapshot());const sumNav=(k:keyof ReturnType<CrowdNavigationLearning['snapshot']>)=>navigation.reduce((n,v)=>n+v[k],0);const total=(k:'food'|'goods'|'wealth'|'knowledge')=>snapshot.economy.reduce((n,f)=>n+f[k],0);
        onStats?.({embodiment:{mode:driverRef.current?"vehicle":interiorRef.current?"interior":"walk",floor:interiorRef.current?.floor,floors:interiorRef.current?.floors,reason:driverRef.current?.reason,cars:snapshot.citizens.filter(a=>a.vehicle===1).length},environmentEvidence,vision:firstPerson?{yaw:visionYaw.current,pitch:visionPitch.current,eye:{x:camera.position.x,y:camera.position.y,z:camera.position.z},plot:visionPlot}:undefined,civicLife:snapshot.civicLife,htp:snapshot.htp,portal:snapshot.portal,traffic:traffic.snapshot(),society,journal:journalSnapshot,council:councilSnapshot,buildings:buildingsSummary,tick:snapshot.tick,era:CITY_ERAS[era],environment:visualEnvironment,population:entries.length,remoteCitizens,researchComputer:researchSnapshot,siteActivity:siteActivitySnapshot,homes:layout.houses.length,traveling,moving:walking,blocked:waiting,meetings:socialCount.current,xp:snapshot.citizens.reduce((n,a)=>n+a.xp,0),courseRounds:snapshot.citizens.reduce((n,a)=>n+a.courseRounds.reduce((m,r)=>m+r,0),0),mazeEvidence:snapshot.citizens.filter(a=>a.navigationPractice.visits>=3).length,avoidanceSteps:sumNav('avoidanceSteps'),waitSteps:sumNav('waitSteps'),reroutes:sumNav('reroutes'),abandoned:sumNav('abandoned'),trials:sumNav('trials'),successes:sumNav('successes'),trade:snapshot.trade,disputes:snapshot.disputes,births:snapshot.births,retirements:snapshot.retirements,retirementLedger:snapshot.retirementLedger,food:total('food'),goods:total('goods'),wealth:total('wealth'),knowledge:total('knowledge'),learning:getThemeLearningSummary(),decisionCount:sumDecision("decisions"),completedGoals:sumDecision("completed"),failedGoals:sumDecision("failed"),explorationChoices:sumDecision("explored"),primaryReason:primary.reason,primaryGoal:primary.active,primaryNeeds:primary.needs,goalCounts,citizenCount:snapshot.citizens.length,policySource,memory:getWorldMemorySummary(),infrastructure:snapshot.infrastructure,ecosystem:snapshot.ecosystem,coreActivity:getThemeCognitiveActivity()});}
    }
    if(!firstPerson&&followCitizen&&controls){const key=`citizen:${followCitizen.id}:${followCitizen.generation}`,actor=actors.current.get(key) as THREE.Vector3|undefined;
      if(!actor||transfer.current?.id===followCitizen.id&&transfer.current?.generation===followCitizen.generation){trackedKey.current="";onFollowCitizen?.(null);}else{target.set(actor.x,actor.y+.4,actor.z);if(trackedKey.current!==key){trackedKey.current=key;camera.position.copy(target).add(new THREE.Vector3(0,1.7,3.1));controls.target.copy(target);}else{delta.copy(target).sub(controls.target).multiplyScalar(1-Math.exp(-frame*9));camera.position.add(delta);controls.target.add(delta);}controls.update();}}
    else {trackedKey.current="";if(!firstPerson&&follow&&controls){target.set(p.x,p.y+(mountedRef.current?1.25:.4),p.z);delta.copy(target).sub(controls.target);camera.position.add(delta);controls.target.copy(target);controls.update();}}if(transfer.current&&!transfer.current.committed&&(inspectionOnly||transfer.current.automatic&&!randomTronDrills)){cancelTransfer();return;}
    if(paused||avatarPaused)return;
    // Existing regional primary body owns the crossing. Refuse remote entry or entry while riding/driving.
    if(travel&&travel.seq!==lastTravel.current&&travel.id==="home-door"){
      lastTravel.current=travel.seq;
      if(!inspectionOnly&&!interiorRef.current&&!driverRef.current&&!mountedRef.current&&!dragonFlight.current&&!transfer.current&&Math.hypot(current.current.x-HOME_WORLD_CELL.x,current.current.z-HOME_WORLD_CELL.z)<=1.7){clearAuto();finish("Entered Sarah’s home");onHomeEnter?.();}
      else onStatus("Travel to SarahMemory Central and approach the home entrance first.");
      return;
    }
    if(travel&&travel.seq!==lastTravel.current&&travel.id==="coast-beach"){
      lastTravel.current=travel.seq;if(inspectionOnly||interiorRef.current||driverRef.current||transfer.current){onStatus("Leave the current interaction first.");return;}clearAuto();begin(COAST_PORTAL_CELL,"Coastal beach");return;
    }
    // These interactions exclusively own the primary body's existing movement path.
    const command=travel&&travel.seq!==lastTravel.current?travel.id:null;
    if(command&&["drive-board","drive-exit","interior-enter","interior-exit","interior-up","interior-down","garage-open","garage-close","garage-take-compact","garage-take-utility","garage-take-van"].includes(command)){
      lastTravel.current=travel!.seq;
      if(!firstPerson||inspectionOnly||mountedRef.current||dragonFlight.current||transfer.current){onStatus("Use the grounded, interactive first-person avatar.");return;}
      if(command==="drive-board"){
       if(interiorRef.current||driverRef.current){onStatus("Exit the current vehicle or room first.");return;}
       const d=traffic.boardOperator(p,[...actors.current.values()]);if(!d){onStatus("No available roadside vehicle here. Move to a clear road or its parked car.");return;}
       clearAuto();finish("Driving: use WASD / arrows to choose legal road directions.");driverRef.current=d;setDriver(d);setSceneRevision(x=>x+1);return;
      }
      if(command==="drive-exit"){
       if(!driverRef.current){onStatus("No vehicle occupied.");return;}
       const cell=traffic.operatorExit([...actors.current].filter(([k])=>k!=="primary").map(([,v])=>v));if(!cell){onStatus("Stop and wait for a clear roadside exit.");return;}
       driverRef.current=null;setDriver(null);current.current=cell;p.set(...regionPosition(cell));finish("Parked; on foot.");return;
      }
      if(command==="interior-enter"){
       if(driverRef.current||interiorRef.current){onStatus("Exit the current vehicle or room first.");return;}
       const b=visionSelection?.kind==="building"?ordinaryBuildings.find(b=>`${b.cell.x},${b.cell.z}`===visionSelection.key):undefined;
       if(!b||Math.hypot(p.x-regionPosition(b.cell)[0],p.z-regionPosition(b.cell)[2])>WORLD_CELL*1.6){onStatus("Select a nearby building and approach its entrance.");return;}
       const d=designWorldBuilding(b.cell,b.faction,Math.max(2,era),"kind" in b?String(b.kind):"house",construction);
       clearAuto();finish("Inside "+d.kind+". Walk to stairs or exit.");const room={key:`${b.cell.x},${b.cell.z}`,kind:d.kind,floor:0,floors:era>=2?d.floors:1,entry:{...current.current},origin:p.clone()};
       interiorRef.current=room;setInterior(room);p.set(room.origin.x,INTERIOR_Y,room.origin.z+1.8);actors.current.delete("primary");body.current.rotation.y=Math.PI;visionYaw.current=Math.PI;return;
      }
      const room=interiorRef.current;if(!room){onStatus("Enter a building first.");return;}
      const lx=p.x-room.origin.x,lz=p.z-room.origin.z;
      if(command.startsWith("garage-")){
       if(room.floor!==-1){onStatus("Go to the basement parking level first.");return;}
       if(Math.abs(lx)>1.0||lz<.8){onStatus("Approach the garage gate first.");return;}
       if(command==="garage-open"||command==="garage-close"){
         const next={...room,garageOpen:command==="garage-open"};interiorRef.current=next;setInterior(next);onStatus(next.garageOpen?"Garage gate open":"Garage gate closed");return;
       }
       if(!room.garageOpen){onStatus("Open the garage gate first.");return;}
       const kind=command==="garage-take-van"?"van":command==="garage-take-utility"?"utility":"compact";
       const d=traffic.boardOperator(room.origin,[...actors.current.values()],kind);
       if(!d){onStatus("No clear roadside exit or selected vehicle is unavailable. Gate remains open.");return;}
       interiorRef.current=null;setInterior(null);current.current=room.entry;p.copy(room.origin);actors.current.set("primary",p);
       clearAuto();driverRef.current=d;setDriver(d);setSceneRevision(x=>x+1);finish("Garage departure: "+kind+". WASD / arrows drive.");return;
      }
      if(command==="interior-exit"){
       if(room.floor<0&&!room.garageOpen){onStatus("Open the garage gate before leaving.");return;}
       if(Math.abs(lx)>.85||lz<1.15){onStatus("Walk to the street exit at the front of the room.");return;}
       interiorRef.current=null;setInterior(null);p.copy(room.origin);current.current=room.entry;actors.current.set("primary",p);finish("Exited building.");return;
      }
      if(Math.abs(lx)>.95||lz>-.95){onStatus("Approach the stairs at the rear of the room.");return;}
      const floor=room.floor+(command==="interior-up"?1:-1);
      if(floor< -1||floor>=room.floors){onStatus("No floor in that direction.");return;}
      const next={...room,floor,garageOpen:false};interiorRef.current=next;setInterior(next);p.z=room.origin.z-1.2;onStatus(floor<0?"Basement / parking level":"Floor "+(floor+1));return;
    }
    if(command&&(driverRef.current||interiorRef.current)){lastTravel.current=travel!.seq;if(command==="stop"){manual.current=null;traffic.operatorDirection(null);onStatus("Motion stop requested.");}else onStatus("Exit the vehicle or interior before other travel.");return;}
    if(driverRef.current){
      const d=driverRef.current;const input=firstPerson?manual.current:null;traffic.operatorDirection(input&&input.x&&input.z?{x:input.x,z:0}:input);const v=traffic.position(d);
      p.set(v.x,v.y-.12,v.z);current.current=worldToGrid(v.x,v.z);
      body.current.rotation.y=v.yaw;
      if(moving.current!==d.moving){moving.current=d.moving;onMoving(d.moving);}
      presence.current.cell={...current.current};publishRegionalPresence(presence.current);return;
    }
    if(interiorRef.current){
      const room=interiorRef.current,d=manual.current;
      if(d){const nx=THREE.MathUtils.clamp(p.x-room.origin.x+d.x*frame*1.6,-2.7,2.7),nz=THREE.MathUtils.clamp(p.z-room.origin.z+d.z*frame*1.6,-2.19,2.19);
       const obstacles=room.floor<0?[{x:-2,z:-.7,w:1,d:1.7},{x:2,z:-.7,w:1,d:1.7}]:/market|shop|store|warehouse/i.test(room.kind)?[{x:-2,z:-.9,w:.83,d:2.1},{x:2,z:-.9,w:.83,d:2.1},{x:1.6,z:1.3,w:1.2,d:.65}]:room.kind==='house'&&room.floor%2===1?[{x:-1.3,z:-1,w:1.85,d:2.2},{x:1.8,z:-1.6,w:1.18,d:.66}]:interiorFurniture;
       if(!obstacles.some(f=>Math.abs(nx-f.x)<f.w/2+.16&&Math.abs(nz-f.z)<f.d/2+.16)){p.x=room.origin.x+nx;p.z=room.origin.z+nz;body.current.rotation.y=Math.atan2(d.x,d.z);if(!moving.current){moving.current=true;onMoving(true);}}
      }else if(moving.current){moving.current=false;onMoving(false);}
      return;
    }
    if(autonomous)primaryThinkingTime.current+=frame;
    cooldown.current=Math.max(0,cooldown.current-frame);manualHold.current=Math.max(0,manualHold.current-frame);
    if(transfer.current){const t=transfer.current;
      if(t.automatic&&!randomTronDrills&&!t.committed){cancelTransfer();onStatus('Random virtual drill disabled; transfer cancelled.');return;}
      if(inspectionOnly){cancelTransfer();return;}
      if(travel&&travel.seq!==lastTravel.current){lastTravel.current=travel.seq;if(travel.id==='stop'){cancelTransfer();onStatus('Transfer stopped; uncommitted transfer discarded.');return;}onStatus('Virtual transfer in progress; use Stop to cancel.');}
      if(!t.committed&&!canDispatchWorldTron(t.context,t.id,t.generation)){cancelTransfer();onStatus('Transfer cancelled: citizen generation or queue changed.');return;}
      t.elapsed+=frame;const e=t.elapsed,proxy=transferProxy.current,interp=(a:THREE.Vector3,b:THREE.Vector3,k:number)=>a.clone().lerp(b,Math.max(0,Math.min(1,k))),commit=()=>{if(t.committed)return;const ok=queueWorldTronTransfer(t.context,t.id,t.generation,t.miss?'plants':t.method);t.committed=ok;onStatus(ok?`C${t.id+1} G${t.generation} queued for the existing TRON arena.`:'Portal transfer rejected.');};
      if(t.method==='dragon'){
        const high=Math.max(t.source.y,t.portal.y,t.origin.y,14)+5, pickup=t.source.clone().add(new THREE.Vector3(0,2,0)),above=t.landing.clone();above.y=high;
        let d:THREE.Vector3,cp:THREE.Vector3;
        if(e<3){d=interp(t.origin,pickup,e/3);d.y+=Math.sin(Math.PI*e/3)*Math.max(3,high-Math.max(t.origin.y,pickup.y));cp=t.source.clone();}
        else if(e<7){d=interp(pickup,above,(e-3)/4);d.y=Math.max(d.y,high*Math.sin(Math.PI*Math.min(1,(e-3)/4)/2));cp=d.clone().add(new THREE.Vector3(0,-1.4,0));}
        else if(e<9){d=above.clone();cp=interp(above.clone().add(new THREE.Vector3(0,-1.4,0)),t.landing,((e-7)/2)**2);}
        else {const wait=t.miss?2:0;if(t.miss&&e<11){plantTarget.current=t.landing;d=above.clone();cp=t.landing.clone();cp.y+=Math.max(0,.7-(e-9)*.35);}else{plantTarget.current=null;if(!t.committed)commit();d=interp(above,t.origin,(e-9-wait)/4);d.y+=Math.sin(Math.PI*Math.min(1,(e-9-wait)/4))*3;cp=t.landing.clone();}}
        if(dragon.current){dragon.current.position.copy(d);dragon.current.rotation.y=Math.atan2((e<3?pickup.x:e<9?above.x:t.origin.x)-d.x,(e<3?pickup.z:e<9?above.z:t.origin.z)-d.z);}airborne.current=true;
        if(proxy){proxy.position.copy(cp);proxy.visible=e>=3&&e<(t.miss?11:9);proxy.scale.setScalar(t.miss&&e>=9?Math.max(.05,1-(e-9)/2):1);}
        if(e>=(t.miss?15:13)){cancelTransfer();return;}
      }else if(t.method==='leviathan'){
        if(proxy){proxy.position.copy(interp(t.source,t.origin.clone().add(new THREE.Vector3(0,2.8,0)),e/2));proxy.scale.setScalar(Math.max(.05,1-e/2));}
        if(e>=2){commit();cancelTransfer();return;}
      }else if(t.method==='plants'){
        const dest=t.landing;plantTarget.current=dest;if(proxy){proxy.position.copy(dest);proxy.position.y+=Math.max(0,.8-e*.27);proxy.scale.setScalar(Math.max(.05,1-e/3));}
        if(e>=3){commit();cancelTransfer();return;}
      }else{if(proxy){proxy.position.copy(t.source);proxy.position.y+=e*.6;proxy.scale.setScalar(Math.max(.05,1-e/2));}if(e>=2){commit();cancelTransfer();return;}}
      return;
    }
    if(randomTronDrills&&field.current?.status!=='traveling'&&!inspectionOnly&&autonomous&&!manual.current&&(!travel||travel.seq===lastTravel.current)&&!mountedRef.current&&!dragonFlight.current){
      drillClock.current-=frame;
      if(drillClock.current<=0){drillClock.current=25+Math.random()*35;
        const eligible=snapshot.citizens.flatMap(a=>{const cell=positions.current.get(a.id),presence=activities.current.get(a.id);const generation=a.generation??0;return cell&&presence?.generation===generation&&canDispatchWorldTron(snapshot.memory.context,a.id,generation)&&!snapshot.portal.some(r=>r.id===a.id&&r.generation===generation&&r.state!=='stale')?[{id:a.id,generation,distance:Math.hypot(cell.x-current.current.x,cell.z-current.current.z)}]:[];});
        const plan=chooseWorldTronDrill(eligible,Math.random(),Math.random(),!!dragon.current&&!mountedRef.current&&!dragonFlight.current);
        if(plan){beginTransfer(`tron-transfer:${plan.method}:${plan.citizen.id}:${plan.citizen.generation}`,true);if(transfer.current){clearAuto();finish('Random virtual TRON drill underway.');return;}}
      }
    }
    if(travel&&travel.seq!==lastTravel.current){homeReturnAt.current=activeWorldSeconds.current+300;lastTravel.current=travel.seq;if(beginTransfer(travel.id)){if(transfer.current){clearAuto();finish("Virtual portal transfer underway.");}return;}const site=REGION_SITES.find(s=>s.id===travel.id);const pad=DRAGON_PADS.find(s=>s.id===travel.id);clearAuto();
      if(travel.id==='traffic-trial'){
        const t=traffic.snapshot();trial.current={status:'running',policy:trafficPolicy,startSecond:t.seconds,startTransitions:t.cellTransitions,startWaiting:t.waiting,baselineRate:t.seconds>0?t.cellTransitions/t.seconds:0};
        onStatus('Traffic policy trial started; observing 20 active seconds.');return;
      }
      const inquiry=/^(investigate):(\d{1,2})$|^(interview):(\d{1,10}):(\d{1,10})$/.exec(travel.id);
      if(inquiry){if(inspectionOnly||dragonFlight.current){onStatus('Field travel unavailable under current inspection or flight state.');return;}finish('Starting field inquiry.');if(inquiry[1]){
        const zone=Number(inquiry[2]),z=WORLD_ZONES[zone-1],site=z&&REGION_SITES.find(s=>s.id===(zone===5?'home':'zone-'+z.key));
        const d=snapshot.civicLife?.districts.find(d=>d.id===zone);if(!site||!d){onStatus('District is unavailable.');return;}
        field.current={kind:'investigation',status:'traveling',zone,tick:snapshot.tick,foodBefore:d.food,shortagesBefore:d.shortages};
        if(!begin(site.cell,'Inspect '+site.name,{site:site.id}))field.current={...field.current,status:'failed'};
      }else{
        const id=Number(inquiry[4]),generation=Number(inquiry[5]),a=snapshot.citizens.find(a=>a.id===id&&a.generation===generation),scene=activities.current.get(id),cell=positions.current.get(id);
        if(!a||!cell||scene?.generation!==generation||scene.traveling||scene.walking||snapshot.portal.some(r=>r.id===id&&r.generation===generation&&r.state!=='stale')){onStatus('Choose a stationary generation-matched civilian available for a meeting.');return;}
        field.current={kind:'interview',status:'traveling',zone:worldZoneId(cell.x,cell.z),tick:snapshot.tick,id,generation};
        const near=[{x:cell.x+1,z:cell.z},{x:cell.x-1,z:cell.z},{x:cell.x,z:cell.z+1},{x:cell.x,z:cell.z-1}].filter(c=>regionValid(c)&&!blocked.has(regionKey(c))).sort((a,b)=>Math.hypot(a.x-current.current.x,a.z-current.current.z)-Math.hypot(b.x-current.current.x,b.z-current.current.z));
        if(!near[0]||!begin(near[0],'Interview '+societyIdentityName(id,generation),{citizen:id,generation}))field.current={...field.current,status:'failed'};
      }return;}
      if(field.current?.status==='traveling')field.current={...field.current,status:'cancelled',tick:snapshot.tick};
      if(travel.id==='stop'){returnPending.current=false;cancelFlight();finish('Navigation stopped.');return;}
      if(travel.id==='dragon-call'){if(mountedRef.current)onStatus('Sarah is already riding the dragon.');else{finish('Calling dragon.');p.set(...regionPosition(current.current));if(!summonDragon())onStatus('No safe dragon route.');}}
      else if(travel.id==='dragon-home'){if(mountedRef.current)onStatus('Dismount before sending dragon home.');else if(dragonFlight.current)onStatus('Dragon flight in progress.');else returnDragon();}
      else if(travel.id==='dragon-mount'){if(dragonFlight.current)onStatus('Land before mounting or dismounting.');else if(mountedRef.current)dismountDragon();else if(!riderSupported)onStatus('Mount unavailable: loaded avatar does not match the validated HIRES riding rig.');else if(!mountDragon())onStatus('Call the dragon and wait for its arrival.');}
      else if(site)begin(site.cell,site.name,{site:site.id});else if(pad)begin(pad.cell,pad.name);}
    const flight=dragonFlight.current;if(flight){if(flight.rider&&manual.current&&autoRide.current){clearAuto();cancelFlight();finish('Manual control resumed; dragon landed at last safe position.');return;}if(blocked.has(regionKey(flight.plan.to))||blocked.has(regionKey(flight.plan.from))){clearAuto();cancelFlight();finish('Landing became blocked; returned to last safe ground.');return;}flight.elapsed=Math.min(flight.plan.duration,flight.elapsed+frame);const xyz=sampleDragonFlight(flight.plan,flight.elapsed);dragon.current?.position.set(...xyz);if(flight.rider)p.set(...xyz);const yaw=Math.atan2(flight.plan.to.x-flight.plan.from.x,flight.plan.to.z-flight.plan.from.z);if(dragon.current)dragon.current.rotation.y=yaw;if(flight.rider)body.current.rotation.y=yaw;if(flight.elapsed>=flight.plan.duration){dragonFlight.current=null;airborne.current=false;parkDragon(flight.plan.to);if(flight.rider){current.current={...flight.plan.to};p.set(...regionPosition(current.current));arrive();}else if(flight.purpose==='return'){onStatus('Dragon parked at '+(DRAGON_PADS.find(pad=>regionKey(pad.cell)===regionKey(flight.plan.to))?.name??'safe ground'));if(recall.current){recall.current=false;summonDragon();}}else onStatus('Dragon arrived. Mount when ready.');}if(flight.rider)return;}
    if(mountedRef.current&&dragon.current){dragon.current.position.copy(p);dragon.current.rotation.y=body.current.rotation.y;}

    if(manual.current){homeReturnAt.current=activeWorldSeconds.current+300;}
    if(manual.current&&autoGoal.current){clearAuto();}if(mountedRef.current&&manual.current){if(cooldown.current===0){onStatus("Mounted: choose a terrain cell or destination for flight.");cooldown.current=.5;}return;}
    if(manual.current&&route.current.length&&intent.current?.label!=='manual step'){finish('Manual control resumed.');}
    // Only a clear, grounded and idle avatar may initiate the house crossing.
    // Route this through normal collision-aware navigation, never teleport.
    if(onHomeEnter&&autonomous&&!inspectionOnly&&!manual.current&&!route.current.length&&!autoGoal.current&&!mountedRef.current&&!dragonFlight.current&&manualHold.current===0&&activeWorldSeconds.current>=homeReturnAt.current){
      homeReturnAt.current=activeWorldSeconds.current+60;
      if(Math.hypot(current.current.x-HOME_WORLD_CELL.x,current.current.z-HOME_WORLD_CELL.z)<=1.7){finish("Entered Sarah’s home after an autonomous outing.");onHomeEnter();return;}
      if(begin(HOME_WORLD_CELL,"Sarah’s home entrance"))return;
    }
    if(returnPending.current&&!dragonFlight.current&&!mountedRef.current&&!autoGoal.current)returnDragon();
    if(autoGoal.current&&!dragonFlight.current&&!route.current.length&&autonomous&&!manual.current&&manualHold.current===0){const task=autoGoal.current;if(task.flight){if(mountedRef.current||mountDragon()){autoRide.current=true;if(!begin(task.site.cell,task.site.name,{site:task.site.id,citizen:task.citizen,generation:task.generation})){primaryMind.finish(false);autoGoal.current=null;autoRide.current=false;dismountDragon();cooldown.current=5;}return;}if(!summonDragon()){primaryMind.finish(false);autoGoal.current=null;cooldown.current=5;}return;}}
    if(autoGoal.current&&dragonFlight.current&&!dragonFlight.current.rider&&!manual.current)return;
    if(!route.current.length){const d=manual.current;if(d){const next={x:current.current.x+d.x,z:current.current.z+d.z};if(regionValid(next)&&!blocked.has(regionKey(next))&&Math.abs(regionHeight(next.x,next.z)-regionHeight(current.current.x,current.current.z))<=.9){begin(next,'manual step');}else if(cooldown.current===0){publish('Obstacle or world boundary.');cooldown.current=.5;}}else if(autonomous&&manualHold.current===0&&cooldown.current===0&&!dragonFlight.current&&!autoGoal.current){
      const health=snapshot.economy.length?snapshot.economy.reduce((n,f)=>n+f.health,0)/snapshot.economy.length:100;
      const nearby=snapshot.citizens.flatMap(a=>{const c=positions.current.get(a.id);return c&&Math.hypot(c.x-current.current.x,c.z-current.current.z)<10?[{id:a.id,generation:a.generation,cell:c}]:[];}).sort((a,b)=>Math.hypot(a.cell.x-current.current.x,a.cell.z-current.current.z)-Math.hypot(b.cell.x-current.current.x,b.cell.z-current.current.z));
      primaryMind.advance(primaryThinkingTime.current);primaryThinkingTime.current=0;
      const task=decideAvatarActivity(presence.current,primaryMind,health,blocked,riderSupported,nearby.map(a=>({...a,affinity:worldPeerAffinity(snapshot.memory.context,WORLD_PRIMARY_SLOT,0,a.id,a.generation)})),journal.expeditionTargets());
      if(task){autoGoal.current=task;onStatus(task.reason??'Considering surroundings');if(task.flight&&!mountedRef.current){if(!summonDragon()){primaryMind.finish(false);autoGoal.current=null;cooldown.current=5;}}else if(!begin(task.site.cell,task.site.name,{site:task.site.id,citizen:task.citizen,generation:task.generation})){primaryMind.finish(false);autoGoal.current=null;cooldown.current=5;}}
      if(!route.current.length)cooldown.current=Math.max(policy.minimum_think_seconds,cooldown.current);
    }}

    const next=route.current[0];if(!next)return;
    const [x,y,z]=regionPosition(next);primaryRetry.current=Math.max(0,primaryRetry.current-frame);
    const steer=crowdSteer(p,{x,z},worldAvatarSpeed(!!manual.current&&intent.current?.label==="manual step",!!sprint?.current)*frame,actors.current,blocked,1,primaryNav.choose());primaryNav.observeStep(steer.kind);
    if(steer.kind!=='wait'){primaryNoMotion.current=0;if(!moving.current){moving.current=true;onMoving(true);}const dx=steer.x-p.x,dz=steer.z-p.z;p.x=steer.x;p.z=steer.z;p.y=regionSurfaceHeight(p.x,p.z);const yaw=Math.atan2(dx,dz),diff=Math.atan2(Math.sin(yaw-body.current.rotation.y),Math.cos(yaw-body.current.rotation.y));body.current.rotation.y+=diff*Math.min(1,frame*10);}else{primaryNoMotion.current+=frame;if(primaryNoMotion.current>.2&&moving.current){moving.current=false;onMoving(false);}}
    const remaining=Math.hypot(x-p.x,z-p.z),here=worldToGrid(p.x,p.z);if(regionValid(here)&&!blocked.has(regionKey(here)))current.current=here;
    if(remaining<=1e-7){p.set(x,y,z);current.current=next;presence.current.cell=next;publishRegionalPresence(presence.current);project();route.current.shift();primaryBest.current=Infinity;primaryStall.current=0;primaryFailures.current=0;if(!route.current.length)arrive();}
    else{if(remaining<primaryBest.current-.04){primaryBest.current=remaining;primaryStall.current=0;}else primaryStall.current+=frame;
      if((blocked.has(regionKey(next))||primaryStall.current>1.5)&&primaryRetry.current===0){primaryRetry.current=1;primaryNav.reroute();primaryFailures.current++;const goal=route.current[route.current.length-1];const plan=planCrowdRoute(p,goal,blocked,actors.current,reservations.occupied('primary'),intent.current?.label==='manual step'?0:2);if(primaryFailures.current<policy.maximum_replan_attempts&&plan&&reservations.reserve('primary',plan.goal)){route.current=plan.route;primaryBest.current=Infinity;primaryStall.current=0;if(!route.current.length)arrive();}else if(primaryFailures.current>=policy.maximum_replan_attempts){primaryNav.finish(false);primaryMind.finish(false);autoGoal.current=null;autoRide.current=false;finish('Path congested; selecting another route.');} }
    }});
  useFrame(()=>{
    const root=body.current;if(!root||document.hidden)return;
    const p=root.position,yaw=root.rotation.y;
    if(firstPerson){
      if(!visionActive.current){visionActive.current=true;visionYaw.current=yaw;visionPitch.current=0;visionBodyYaw.current=yaw;trackedKey.current="";if(camera instanceof THREE.PerspectiveCamera){camera.near=EMBODIED_VISION.near;camera.fov=EMBODIED_VISION.fov;camera.updateProjectionMatrix();}}
      if(driverRef.current||autonomous&&!manual.current)visionYaw.current+=Math.atan2(Math.sin(yaw-visionBodyYaw.current),Math.cos(yaw-visionBodyYaw.current));
      visionBodyYaw.current=yaw;
      visionYaw.current=constrainEmbodiedYaw(visionYaw.current,yaw);
      const mountZ=mountedRef.current?riderPose.riderOffsetZ:0,mountY=mountedRef.current?riderPose.riderOffsetY:0;
      const eyeForward=mountZ+WORLD_HUMAN_HEIGHT*EMBODIED_VISION.eyeForwardRatio;
      camera.position.set(p.x+Math.sin(yaw)*eyeForward,p.y+mountY+WORLD_HUMAN_HEIGHT*WORLD_EYE_HEIGHT_RATIO,p.z+Math.cos(yaw)*eyeForward);
      resolveAvatarEye(root,yaw,WORLD_HUMAN_HEIGHT,camera.position);
      const look=visionYaw.current,pitch=visionPitch.current,c=Math.cos(pitch);
      eyeTarget.set(camera.position.x+Math.sin(look)*c,camera.position.y+Math.sin(pitch),camera.position.z+Math.cos(look)*c);
      camera.lookAt(eyeTarget);
    }else if(visionActive.current){
      visionActive.current=false;
      if(camera instanceof THREE.PerspectiveCamera){camera.near=.1;camera.fov=45;camera.updateProjectionMatrix();}
      target.set(p.x,p.y+(mountedRef.current?1.25:.4),p.z);camera.position.set(target.x-Math.sin(yaw)*3.1,target.y+1.7,target.z-Math.cos(yaw)*3.1);camera.lookAt(target);if(controls){controls.target.copy(target);controls.update();}
    }
    // An orbiting spectator never replaces Sarah's independent eye viewpoint.
    if(firstPerson){surveyCamera.position.copy(camera.position);surveyCamera.quaternion.copy(camera.quaternion);}
    else{
      surveyCamera.position.set(p.x+Math.sin(yaw)*WORLD_HUMAN_HEIGHT*EMBODIED_VISION.eyeForwardRatio,p.y+(mountedRef.current?riderPose.riderOffsetY:0)+WORLD_HUMAN_HEIGHT*WORLD_EYE_HEIGHT_RATIO,p.z+Math.cos(yaw)*WORLD_HUMAN_HEIGHT*EMBODIED_VISION.eyeForwardRatio);
      resolveAvatarEye(root,yaw,WORLD_HUMAN_HEIGHT,surveyCamera.position);
      eyeTarget.copy(surveyCamera.position).add(new THREE.Vector3(Math.sin(yaw),0,Math.cos(yaw)));surveyCamera.lookAt(eyeTarget);
    }
    surveyCamera.getWorldDirection(surveyDirection);
    const surveyYaw=Math.atan2(surveyDirection.x,surveyDirection.z),surveyPitch=Math.asin(THREE.MathUtils.clamp(surveyDirection.y,-1,1));
    const surveyZone=regionValid(current.current)?worldZoneId(current.current.x,current.current.z):null;
    const now=performance.now();
    if(!firstPerson&&!paused&&onSurveyView&&surveyZone&&now-lastSurveyAt.current>=1000){
      lastSurveyAt.current=now;onSurveyView({zone:surveyZone,eye:{x:surveyCamera.position.x,y:surveyCamera.position.y,z:surveyCamera.position.z},yaw:surveyYaw,pitch:surveyPitch});
    }
      if(visionScanRequest!==lastVisionScan.current){
        lastVisionScan.current=visionScanRequest;
        if(onVisionCapture&&visionScanRequest>0){
          let capture:WorldVisionCapture|null=null;
          const oldTarget=gl.getRenderTarget(),oldViewport=gl.getViewport(new THREE.Vector4()),oldScissor=gl.getScissor(new THREE.Vector4()),oldScissorTest=gl.getScissorTest(),hidden:THREE.Object3D[]=[];
          try{
            if(paused||gl.getContext().isContextLost()||oldTarget!==null)throw new Error("Viewport unavailable");
            // Render from the eyes; exclude private contact screen and avatar visual,
            // matching the privacy and self-occlusion rules of home scans.
            scene.traverse(o=>{if((o.name==="world-private-contact"||o.name==="sarah-primary-avatar")&&o.visible){o.visible=false;hidden.push(o);}});
            if(root.visible){root.visible=false;hidden.push(root);}
            surveyTarget.viewport.set(0,0,480,270);surveyTarget.scissorTest=false;
            gl.setRenderTarget(surveyTarget);gl.clear();gl.render(scene,surveyCamera);gl.readRenderTargetPixels(surveyTarget,0,0,480,270,surveyPixels);
            const canvas=document.createElement("canvas");canvas.width=480;canvas.height=270;
            const ctx=canvas.getContext("2d");if(!ctx)throw new Error("Capture unavailable");
            const img=ctx.createImageData(480,270);for(let row=0;row<270;row++)img.data.set(surveyPixels.subarray((269-row)*1920,(270-row)*1920),row*1920);ctx.putImageData(img,0,0);
            const dataUrl=canvas.toDataURL("image/jpeg",.65);
            if(!dataUrl.startsWith("data:image/jpeg;base64,")||dataUrl.length>200000)throw new Error("Invalid frame");
            capture={request:visionScanRequest,dataUrl,width:canvas.width,height:canvas.height,capturedAtMs:Date.now(),tick:snapshot.tick,sceneHints:interiorRef.current?[]:sampleSceneHints(surveyCamera,ordinaryBuildings,traffic,era,construction),
              viewpoint:regionValid(current.current)?{zone:worldZoneId(current.current.x,current.current.z),eye:{x:surveyCamera.position.x,y:surveyCamera.position.y,z:surveyCamera.position.z},yaw:surveyYaw,pitch:surveyPitch}:undefined};
          }catch{/* No fallback to a physical sensor. */}finally{gl.setRenderTarget(oldTarget);gl.setViewport(oldViewport);gl.setScissor(oldScissor);gl.setScissorTest(oldScissorTest);hidden.forEach(o=>o.visible=true);}
          onVisionCapture(visionScanRequest,capture);
        }
      }

  });
  return <WorldMaterialContext.Provider value={textures}><group><SkyWorld paused={paused} environment={visualEnvironment} shadowSize={shadowSize}/><Terrain choose={firstPerson&&visionInspectTerrain?cell=>onInspect?.({kind:"terrain",x:cell.x,z:cell.z}):choose}/><WorldLightcycleStadium paused={paused} labels={showLabels} onInspect={firstPerson&&visionInspectTerrain?id=>onInspect?.({kind:"site",id}):undefined}/><R11RegionalVenues paused={paused} labels={showLabels}/><NineZoneLandmarks labels={showLabels} onInspect={firstPerson&&visionInspectTerrain?id=>onInspect?.({kind:"site",id}):undefined}/><group onClick={firstPerson&&visionInspectTerrain?e=>{if(e.delta<=5){e.stopPropagation();onInspect?.({kind:"site",id:"volcano"});}}:undefined}><VolcanoPortal paused={paused||avatarPaused} labels={showLabels} plantTarget={plantTarget}/></group><group onClick={firstPerson&&visionInspectTerrain?e=>{if(e.delta<=5){e.stopPropagation();onInspect?.({kind:"site",id:"cryptology"});}}:undefined}><CryptologyResearchFacility data={snapshot.htp} paused={paused} labels={showLabels}/></group><RoadMarkings/><BridgeInfrastructure/>
 {homePlot&&<group position={regionPosition(homePlot)} rotation={[0,homePlot.z<HOME_WORLD_CELL.z?0:Math.PI,0]}>
 <mesh position={[0,.62,0]} castShadow receiveShadow><boxGeometry args={[1.48,1.24,1.34]}/><meshStandardMaterial color="#dac7ad" roughness={.85}/></mesh>
 <mesh position={[0,1.42,0]} rotation={[0,Math.PI/4,0]} castShadow><coneGeometry args={[1.10,.58,4]}/><meshStandardMaterial color="#52616b" roughness={.82}/></mesh>
 <mesh position={[-.39,.38,.685]}><boxGeometry args={[.36,.75,.045]}/><meshStandardMaterial color="#79543c"/></mesh>
 <mesh position={[.31,.83,.685]}><boxGeometry args={[.54,.34,.04]}/><meshStandardMaterial color="#8eb9ca" metalness={.2}/></mesh>
 <mesh position={[.32,.31,.685]}><boxGeometry args={[.61,.56,.04]}/><meshStandardMaterial color="#788a91"/></mesh>
 <Html position={[0,1.88,0]} center distanceFactor={12} style={{pointerEvents:'none',color:'white',background:'#203f48',whiteSpace:'nowrap'}}>SARAH · HOME</Html></group>}
 <group position={regionPosition(HOME_WORLD_CELL)}><mesh position={[0,.02,0]} rotation={[-Math.PI/2,0,0]}><planeGeometry args={[.9,.9]}/><meshStandardMaterial color="#c6b399"/></mesh><Html position={[0,.45,0]} center distanceFactor={12} style={{pointerEvents:'none',color:'white',background:'#203f48',whiteSpace:'nowrap'}}>HOME ENTRANCE</Html></group>
 <group position={regionPosition(COAST_PORTAL_CELL)}><mesh position={[0,.018,.55]} rotation={[-Math.PI/2,0,0]}><planeGeometry args={[5,2.1]}/><meshStandardMaterial color="#e4c98b"/></mesh>{[-1.3,1.3].map((x,i)=><group key={i} position={[x,0,.6]}><mesh position={[0,.53,0]}><cylinderGeometry args={[.025,.025,1.06,8]}/><meshStandardMaterial color="#8c704a"/></mesh><mesh position={[0,1.1,0]}><coneGeometry args={[.63,.28,24]}/><meshStandardMaterial color={i?'#d99467':'#e7e0c2'}/></mesh></group>)}<Html position={[0,1.4,.6]} center distanceFactor={12} style={{pointerEvents:'none',color:'white',background:'#234e62',whiteSpace:'nowrap'}}>COASTAL BEACH</Html></group><TransportNetwork traffic={traffic} actors={actors.current} paused={paused} policy={trafficPolicy} blocked={blocked} rain={visualEnvironment.weather.precipitation} labels={showLabels} passenger={passenger} activities={activities.current} transfer={transfer} context={snapshot.memory.context} citizens={snapshot.citizens} operatorId={driver?.id} firstPerson={firstPerson}/>{firstPerson&&driver&&<DriveCockpit traffic={traffic} driver={driver}/>} {interior&&<InteriorRoom session={interior}/>}<RegionalPlazas/><RoadLights daylight={visualEnvironment.daylight}/><Waterways paused={paused}/><SeaLife paused={paused}/><LocalTourists tick={snapshot.tick} labels={showLabels}/><RiverRipples paused={paused}/><LakeHighlights paused={paused}/><Fields/><GroundCover blocked={blocked} season={visualEnvironment.season}/><Forest policy={environment} season={visualEnvironment.season} inspect={firstPerson&&visionInspectTerrain?cell=>onInspect?.({kind:"terrain",x:cell.x,z:cell.z}):undefined}/><Wildlife paused={paused} blocked={blocked} actors={actors.current}/><MaintenanceLeviathan paused={paused||avatarPaused} blocked={blocked} labels={showLabels} position={leviathanPosition} transfer={transfer} patrol={patrol}/><SkyAndLakeFauna paused={paused}/><WorldRain paused={paused} amount={visualEnvironment.weather.precipitation} snow={"snow" in visualEnvironment.weather&&visualEnvironment.weather.snow===true} wind={visualEnvironment.weather.wind}/>
    {era>=2?<CityBuildings onInspect={key=>onInspect?.({kind:"building",key})} buildings={ordinaryBuildings} era={era} construction={construction} daylight={visualEnvironment.daylight} cutaway={selectedBuilding?cutaway:undefined}/>:layout.houses.filter(({cell})=>`${cell.x},${cell.z}`!==cutaway).map(({cell,faction})=><House onInspect={key=>onInspect?.({kind:"building",key})} key={cellKey(cell)} cell={cell} faction={faction}/>)}
    {selectedBuilding&&<FurnishedCutaway building={selectedBuilding} era={era} construction={construction}/>}
    {showLabels&&snapshot.civicLife?.buildings.filter(b=>isWorldLeisure(b.kind)).map(b=><Html key={"venue-"+regionKey(b.cell)} position={[regionPosition(b.cell)[0],regionPosition(b.cell)[1]+2,regionPosition(b.cell)[2]]} center distanceFactor={15} style={{pointerEvents:"none",color:"#fff",background:"#1b675b",whiteSpace:"nowrap"}}>{worldLeisureName(b.kind)}</Html>)}
    {studyProjects.map(p=>{const [x,y,z]=regionPosition(p.cell);return <mesh key={p.artifact} position={[x,y+p.height/2,z]} onClick={e=>{if(e.delta<=5){e.stopPropagation();onInspect?.({kind:'building',key:`${p.cell.x},${p.cell.z}`});}}}><boxGeometry args={[p.width,p.height,p.depth]}/><meshStandardMaterial color="#3d9cab" roughness={.75}/></mesh>;})}
    {regionalBuildings.map(({cell,faction,kind})=><group key={regionKey(cell)}>{era<2&&!studyPlots.has(regionKey(cell))&&`${cell.x},${cell.z}`!==cutaway&&<House onInspect={key=>onInspect?.({kind:"building",key})} cell={cell} faction={faction}/>}{showLabels&&kind!=='house'&&<Html position={[regionPosition(cell)[0],regionPosition(cell)[1]+1.85,regionPosition(cell)[2]]} center distanceFactor={10} style={{pointerEvents:'none',fontSize:'10px',color:'white',background:'#183b45',whiteSpace:'nowrap'}}>{({market:'Shop',clinic:'Clinic',workshop:'Workshop',warehouse:'Warehouse',fishery:'Fishery',observatory:'Observatory'} as Record<string,string>)[kind]??kind}</Html>}</group>)}
    {REGION_SITES.map(site=><group key={site.id} position={regionPosition(site.cell)}><mesh position={[0,.13,0]} onClick={e=>{if(e.delta<=5){e.stopPropagation();if(firstPerson&&visionInspectTerrain)onInspect?.({kind:"site",id:site.id});else choose(site.cell);}}}><cylinderGeometry args={[.27,.34,.25,10]}/><meshStandardMaterial color="#d6a751"/></mesh>{site.id==="industry"&&<TransportExhibit kind="mobility"/>}{site.id==="observatory"&&<TransportExhibit kind="pathfinder"/>}{showLabels&&<Html position={[0,site.id==="industry"||site.id==="observatory"?1.18:.75,0]} center distanceFactor={13} style={{pointerEvents:'none',whiteSpace:'nowrap',fontSize:'11px',color:'white',background:'#173746dd',padding:'3px'}}>{site.name}{site.id==="industry"||site.id==="observatory"?" · stationary exhibit":""}</Html>}</group>)}
    {WORLD_WORK_SITES.map((sites,f)=><group key={"plant-"+f} position={regionPosition(sites[2])}><ConstructionPlant variant={f} paused={paused}/></group>)}
    {WORLD_WORK_SITES.flatMap((sites,f)=>sites.map((cell,role)=><group key={`${f}-${role}`} position={regionPosition(cell)}><mesh position={[0,.025,0]}><boxGeometry args={[.9,.07,.9]}/><meshStandardMaterial color={roleColors[role]}/></mesh>{role===0?[0,1,2].map(i=><mesh key={i} position={[-.28+i*.28,.10,0]}><boxGeometry args={[.1,.14,.65]}/><meshStandardMaterial color="#b5cc65"/></mesh>):role===1?<mesh position={[0,.27,-.36]}><coneGeometry args={[.24,.5,6]}/><meshStandardMaterial color="#427346"/></mesh>:<group position={[0,0,-.32]}><mesh position={[0,.23,0]}><boxGeometry args={[.65,.46,.28]}/><meshStandardMaterial color={roleColors[role]}/></mesh><mesh position={[0,.49,0]}><boxGeometry args={[.76,.10,.36]}/><meshStandardMaterial color="#514b45"/></mesh>{showLabels&&f===0&&<Html position={[0,.67,0]} center distanceFactor={9} style={{pointerEvents:'none',whiteSpace:'nowrap',fontSize:'9px',background:'#172332dd',color:'#fff',padding:'2px'}}>{WORLD_WORK_LABELS[role]}</Html>}</group>}</group>))}
    {sceneCitizens.map((a,i)=>citizenSpawns[i]&&<Citizen assets={assets} key={`${snapshot.memory.context}:${a.id}:${a.generation??0}:${a.homeZone??5}`} memoryContext={snapshot.memory.context} transferWitness={transfer} passenger={passenger} agent={a} traffic={traffic} blocked={blocked} paused={paused} home={citizenSpawns[i]!} positions={positions.current} activity={activities.current} onSocial={social} onResearch={research} onSiteActivity={siteActivity} onSelect={meet} actors={actors.current} reservations={reservations} navigators={navigators.current} minds={minds.current} policy={policy} economy={snapshot.economy[a.faction]} leisure={snapshot.civicLife?.buildings}/>)}
    {count>0&&<group><Html position={[regionPosition({x:19,z:17})[0],.95,regionPosition({x:19,z:17})[2]]} center style={{pointerEvents:'none',whiteSpace:'nowrap',color:'#fff',background:'#713f12',fontSize:'10px',padding:'3px'}}>Isolated worker proxies · {count}</Html>{yardCells.slice(0,count).map((home,i)=><Citizen assets={assets} key={`proxy-${i}`} agent={{id:i,faction:0,x:0,y:0,work:2}} home={home} blocked={blocked} paused={paused} actors={actors.current} reservations={reservations} navigators={navigators.current} minds={minds.current} policy={policy} proxy/>)}</group>}
    {DRAGON_PADS.map(pad=><group key={pad.id} position={regionPosition(pad.cell)}><mesh position={[0,.04,0]}><cylinderGeometry args={[1.05,1.1,.08,32]}/><meshStandardMaterial color="#283748" metalness={.55} roughness={.6}/></mesh><mesh position={[0,.085,0]} rotation={[-Math.PI/2,0,0]}><ringGeometry args={[.83,.97,32]}/><meshBasicMaterial color="#5de9ff" side={THREE.DoubleSide}/></mesh>{showLabels&&<Html position={[0,.18,0]} center distanceFactor={12} style={{pointerEvents:'none',color:'#d8fcff',background:'#163648',whiteSpace:'nowrap',fontSize:'10px'}}>{pad.name}</Html>}</group>)}
    <Dragon root={dragon} initial={initialDragonPosition} form={form} airborne={airborne} paused={paused}/>{transferLabel&&<group ref={transferProxy} scale={1} position={transfer.current?.source.toArray()??[0,0,0]}><mesh position={[0,.52,0]}><capsuleGeometry args={[.18,.66,4,8]}/><meshStandardMaterial color="#a94cff" emissive="#7035c0" emissiveIntensity={.8}/></mesh><mesh position={[0,1.1,0]}><sphereGeometry args={[.18,8,8]}/><meshBasicMaterial color="#ffb7ff"/></mesh><mesh rotation={[-Math.PI/2,0,0]}><ringGeometry args={[.28,.38,24]}/><meshBasicMaterial color="#ff6cef" side={THREE.DoubleSide}/></mesh><Html position={[0,1.4,0]} center distanceFactor={12} style={{pointerEvents:'none',whiteSpace:'nowrap',color:'#f6c6ff',background:'#2a0e40',fontSize:'10px'}}>TRANSFER PROXY · {transferLabel}</Html></group>}<group ref={body} position={initialPosition}><group position={[0,mounted?riderPose.riderOffsetY:0,mounted?riderPose.riderOffsetZ:0]}><EmbodiedAvatar active={firstPerson}>{children}</EmbodiedAvatar>{contactScreen}</group><mesh visible={!firstPerson} position={[0,.025,0]} rotation={[-Math.PI/2,0,0]}><ringGeometry args={[.22,.29,32]}/><meshBasicMaterial color="#00dfff" side={THREE.DoubleSide}/></mesh>{showLabels&&!firstPerson&&<Html position={[0,mounted?2.05:1.05,0]} center style={{pointerEvents:'none',whiteSpace:'nowrap',background:'#073b4c',color:'#fff',border:'1px solid #5de9ff',borderRadius:4,padding:'3px 6px',fontSize:'11px',fontWeight:700}}>SARAH ▼</Html>}</group>
    {guest&&<group position={regionPosition(WORLD_GUEST)}>{guest}</group>}
  </group></WorldMaterialContext.Provider>;
}
