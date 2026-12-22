import {importTranspiled} from './verify-module-loader.mjs';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),ts=require('typescript');
const read=p=>readFileSync(new URL(p,import.meta.url),'utf8');
const source=read('../src/components/avatar/Avatar3D.tsx');
const ast=ts.createSourceFile('avatar.tsx',source,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
const code=ast.statements.filter(n=>ts.isFunctionDeclaration(n)&&['isSarahStageObject','classifySarahMaterial','convertSarahMaterial','enhanceSarahMaterial'].includes(n.name?.text)).map(n=>n.getText(ast)).join('\n');
const js=ts.transpileModule(code,{compilerOptions:{target:ts.ScriptTarget.ES2020}}).outputText;
const enhance=new Function(js+'\nreturn enhanceSarahMaterial;')();
const atlas={},metalMap={},normalMap={},color={set(){throw Error('authored color overwritten');}};
const mk=(metalnessMap=null)=>({name:'suit',isMeshStandardMaterial:true,map:atlas,metalnessMap,roughnessMap:metalnessMap,normalMap,color,metalness:1,roughness:1,clone(){return {...this};}});
for(const high of [false,true]){const original=mk(high?metalMap:null),mesh={name:'suit',material:original,geometry:{attributes:{normal:{}}}};enhance(mesh,'high_end');assert.notEqual(mesh.material,original);assert.equal(mesh.material.map,atlas);assert.equal(mesh.material.color,color);assert.equal(mesh.material.normalMap,normalMap);assert.equal(mesh.material.metalness,high?1:.12);assert.equal(original.metalness,1);}
console.log('PASS material logic preserves authored texture/color and cached material (material doubles)');
const out=ts.transpileModule(read('../src/lib/themeScenes.ts'),{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext}}).outputText;
const m=await importTranspiled(out);
const {Canvas}=require('skia-canvas'),bank=m.createThemeLearningSession();m.publishThemeLearning(bank);const before=JSON.stringify(m.getThemeLearningSummary());
for(const id of ['light','dark','matrix','tron','skynet','hal2000','vibrant','wargames']){const canvas=new Canvas(640,360),ctx=canvas.getContext('2d');const draw=id==='light'?m.createAvatarWorldScene(ctx,640,360,123):m.createScene(ctx,id,640,360,123,'low',undefined,undefined,true);for(let i=0;i<12;i++)draw(i*.1,.1);assert((await canvas.toBuffer('png')).length>1000);}
assert.equal(JSON.stringify(m.getThemeLearningSummary()),before);console.log('PASS all eight Canvas backdrop renderers; shared learning summary unchanged');
