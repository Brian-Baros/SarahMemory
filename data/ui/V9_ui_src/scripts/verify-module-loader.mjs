// Test-only loader. Preserve existing fixtures and assertions, while making local
// TypeScript dependency imports resolvable from an isolated temporary directory.
import {mkdtempSync,readFileSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';
const ts=createRequire(import.meta.url)('typescript');
const dir=mkdtempSync(join(tmpdir(),'sm-ui-test-'));
process.on('exit',()=>rmSync(dir,{recursive:true,force:true}));
const modules=new Map();
const allowed=new Set(['worldClimate','worldSociety','avatarEmbodiment','themeScenes','worldVirtualCPU','worldFixedStep']);
function prepare(name){
  if(!allowed.has(name))throw Error('Unexpected test dependency: '+name);
  if(modules.has(name))return modules.get(name);
  const path=join(dir,name+'.mjs'); modules.set(name,path);
  const src=readFileSync(new URL('../src/lib/'+name+'.ts',import.meta.url),'utf8');
  const out=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2020,module:ts.ModuleKind.ESNext},reportDiagnostics:true});
  if(out.diagnostics.some(x=>x.category===ts.DiagnosticCategory.Error))throw Error('TypeScript transpile error in '+name);
  writeFileSync(path,rewrite(out.outputText)); return path;
}
function rewrite(code){
  return code.replace(/(\bfrom\s*|\bimport\s*)(['"])\.\/([A-Za-z0-9_]+)\2/g,(_m,lead,quote,name)=>lead+quote+pathToFileURL(prepare(name)).href+quote);
}
let counter=0;
export async function importTranspiled(code){
  const path=join(dir,'fixture-'+(++counter)+'.mjs');
  writeFileSync(path,rewrite(code));
  return import(pathToFileURL(path).href);
}
