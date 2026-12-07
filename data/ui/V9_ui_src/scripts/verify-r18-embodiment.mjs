import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const read=p=>readFileSync(new URL(p,import.meta.url),'utf8');
function extract(file,name){const ast=ts.createSourceFile(file,read(file),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);const fn=ast.statements.find(n=>ts.isFunctionDeclaration(n)&&n.name?.text===name);assert(fn,name);return ts.transpileModule(fn.getText(ast).replace(/^export /,''),{compilerOptions:{target:ts.ScriptTarget.ES2020,jsx:ts.JsxEmit.React}}).outputText;}
const select=new Function(extract('../src/components/avatar/Avatar3D.tsx','selectAvatarClip')+'\nreturn selectAvatarClip;')();
const high=['Running','Walking','Agree_Gesture','Big_Wave_Hello','Checkout_Gesture','Cheer_with_Both_Hands','Discuss_While_Moving','Formal_Bow','Hand_on_Hip_Gesture','Listening_Gesture','Shrug','Talk_with_Left_Hand_Raised','Wave_One_Hand','open_door'];
for(const [state,expected] of [[{},'Listening_Gesture'],[{speaking:true},'Talk_with_Left_Hand_Raised'],[{listening:true},'Listening_Gesture'],[{thinking:true},'Checkout_Gesture'],[{pose:'walk'},'Walking'],[{gesture:'wave'},'Wave_One_Hand'],[{expression:'uncertain'},'Shrug'],[{currentAction:'success'},'Agree_Gesture']]){assert.equal(select(high,state),expected);assert.equal(select(['Idle_12'],state),'Idle_12');}
assert.equal(select([],{}),undefined);console.log('PASS 17 clip-selection checks (actual supplied clip inventories)');
const src=read('../src/components/avatar/Avatar3D.tsx');assert(src.includes('prepared.mixer?.update(Math.min'));assert(src.includes('if (authoredMotion) return;') || (src.includes('if (authoredMotion) {') && src.includes('additive.clear()')));assert(src.includes('groupRef.current.position.y = avatarOffsetY;'));assert(src.includes('speechCues.length'));assert(src.includes('map: source.map'));console.log('PASS mixer, joint ownership, grounding, speech cue and texture source contracts');
// Component lifecycle with controlled browser media and React hook doubles.
let hooks=[],idx=0,effect,docListeners=new Map(),winListeners=new Map(),tree,requestCount=0,options,resolveShare;
const video={srcObject:null,play:async()=>{}};const tracks=[{stopped:0,events:{},stop(){this.stopped++},addEventListener(n,f){this.events[n]=f}}];const stream={getTracks:()=>tracks,getVideoTracks:()=>tracks};
const win={location:{hostname:'127.0.0.1'},isSecureContext:true,addEventListener:(n,f)=>winListeners.set(n,f),removeEventListener:n=>winListeners.delete(n)};
const doc={hidden:false,addEventListener:(n,f)=>docListeners.set(n,f),removeEventListener:n=>docListeners.delete(n)};
const nav={mediaDevices:{getDisplayMedia:o=>{requestCount++;options=o;return new Promise(r=>resolveShare=r)}}};
const useRef=initial=>{const i=idx++;return hooks[i]??(hooks[i]={current:initial})};const useState=initial=>{const i=idx++;if(!(i in hooks))hooks[i]=initial;return[hooks[i],v=>{hooks[i]=typeof v==='function'?v(hooks[i]):v}]};
const useEffect=(fn,deps)=>{const i=idx++;if(!hooks[i]||deps.some((v,j)=>v!==hooks[i].deps[j])){hooks[i]?.cleanup?.();hooks[i]={deps,cleanup:fn()}}};
const React={createElement:(type,props,...children)=>{if(type==='video'&&props.ref)props.ref.current=video;return{type,props:props||{},children}}};const Button='Button';const cn=(...a)=>a.filter(Boolean).join(' ');
const Mirror=new Function('React','useRef','useState','useEffect','window','document','navigator','Button','cn',extract('../src/components/avatar/AvatarPanel.tsx','DesktopMirrorView')+'\nreturn DesktopMirrorView;')(React,useRef,useState,useEffect,win,doc,nav,Button,cn);
function render(enabled){idx=0;tree=Mirror({enabled});return tree}function find(n,label){if(!n||typeof n!=='object')return undefined;if(n.type===Button&&n.children.join('')===label)return n;for(const c of n.children||[]){const match=find(c,label);if(match)return match;}}
render(true);assert.equal(requestCount,0);const first=find(tree,'Share screen').props.onClick();assert.equal(requestCount,1);assert.equal(options.audio,false);resolveShare(stream);await first;await new Promise(r=>setImmediate(r));render(true);assert.equal(video.srcObject,stream);assert(find(tree,'Stop sharing'));find(tree,'Stop sharing').props.onClick();assert.equal(tracks[0].stopped,1);assert.equal(video.srcObject,null);
render(true);find(tree,'Share screen').props.onClick();render(false);resolveShare(stream);await new Promise(r=>setImmediate(r));assert.equal(tracks[0].stopped,2);assert.equal(video.srcObject,null);
render(true);find(tree,'Share screen').props.onClick();resolveShare(stream);await new Promise(r=>setImmediate(r));render(true);doc.hidden=true;docListeners.get('visibilitychange')();assert.equal(tracks[0].stopped,3);assert.equal(video.srcObject,null);
win.location.hostname='example.invalid';render(true);assert(find(tree,'Share screen').props.disabled);assert.equal(requestCount,3);
console.log('PASS controlled local mirror lifecycle: explicit user click, no audio, stop, canceled late stream, hidden tab, remote disabled');
