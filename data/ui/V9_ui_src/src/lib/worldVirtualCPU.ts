/** Matrix virtual computer V1. A custom, unsigned word ISA, not a console ROM emulator.
 * No timers, host calls, filesystem, network, eval or execution outside this interpreter.
 * Program ROM and guest RAM are separate, fixed-size buffers; only one session per UI panel.
 */
export const VM_BITS = [8,16,32,64] as const;
export type VMBits = typeof VM_BITS[number];
export const VM_RAM: Readonly<Record<VMBits,number>> = Object.freeze({8:256,16:1024,32:4096,64:8192});
export const VM_ROM_LIMIT=1024, VM_SLICE_LIMIT=512, VM_TOTAL_LIMIT=16384;
export const VM_OP = Object.freeze({HALT:0,LDI:1,MOV:2,ADD:3,SUB:4,MUL:5,AND:6,OR:7,XOR:8,SHL:9,SHR:10,LOAD:11,STORE:12,JMP:13,JNZ:14,DIV:15});
export type VMStatus='ready'|'halted'|'fault'|'budget';
export type VMState={bits:VMBits;ramBytes:number;romBytes:number;registerBytes:number;pc:number;steps:number;status:VMStatus;fault:string;registers:string[];memoryHex:string};
export function parseVMHex(input:string):Uint8Array {
  if(typeof input!=='string'||input.length>VM_ROM_LIMIT*4)throw new RangeError('Program text limit');
  const s=input.trim();if(!s||!/^[0-9a-fA-F\s]+$/.test(s))throw new Error('Enter hexadecimal bytes only');
  const hex=s.replace(/\s+/g,'');if(hex.length%2||hex.length/2>VM_ROM_LIMIT)throw new RangeError('Invalid ROM size');
  const bytes=new Uint8Array(hex.length/2);for(let i=0;i<bytes.length;i++)bytes[i]=parseInt(hex.slice(i*2,i*2+2),16);return bytes;
}
export function vmHex(bytes:Uint8Array):string{if(!(bytes instanceof Uint8Array)||bytes.byteLength>VM_RAM[64])throw new RangeError('Guest byte range');return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join(' ');}
export function demoVM(bits:VMBits, terms=10):Uint8Array {
  if(!VM_BITS.includes(bits))throw new RangeError('Unsupported word size');
  if(!Number.isSafeInteger(terms)||terms<1||terms>4096||BigInt(terms)*(BigInt(terms)+1n)/2n>((1n<<BigInt(bits))-1n))throw new RangeError("Demo range exceeds guest word or workload budget");
  const out:number[]=[];const imm=(r:number,v:bigint)=>{out.push(VM_OP.LDI,r);for(let i=0;i<bits/8;i++)out.push(Number((v>>BigInt(i*8))&255n));};
  // Sum 1..10, store 55 at byte 0, then halt. Independent of word size.
  imm(0,0n);imm(1,BigInt(terms));imm(2,1n);const loop=out.length;
  out.push(VM_OP.ADD,0,1,VM_OP.SUB,1,2,VM_OP.JNZ,1,loop&255,loop>>8,VM_OP.STORE,0,0,0,VM_OP.HALT);return Uint8Array.from(out);
}
/** A small workload that actually requires 64 bits: 65536 × 65536. */
export function wideDemoVM(bits:VMBits):Uint8Array {
 if(bits!==64)throw new RangeError('Wide multiplication requires a 64-bit guest');
 const out:number[]=[];for(const r of [0,1]){out.push(VM_OP.LDI,r);for(let i=0;i<8;i++)out.push(Number((65536n>>BigInt(8*i))&255n));}
 out.push(VM_OP.MUL,0,1,VM_OP.STORE,0,0,0,VM_OP.HALT);return Uint8Array.from(out);
}
export class WorldVirtualCPU {
  readonly bits:VMBits;private readonly ram:Uint8Array;private readonly rom:Uint8Array;
  private readonly registers:Uint8Array|Uint16Array|Uint32Array|BigUint64Array;
  private pc=0;private steps=0;private status:VMStatus='ready';private fault='';
  constructor(bits:VMBits,program:Uint8Array){
    if(!VM_BITS.includes(bits))throw new RangeError('Unsupported word size');
    if(!(program instanceof Uint8Array)||program.length<1||program.length>VM_ROM_LIMIT)throw new RangeError('ROM size');
    this.bits=bits;this.rom=Uint8Array.from(program);this.ram=new Uint8Array(VM_RAM[bits]);
    this.registers=bits===8?new Uint8Array(8):bits===16?new Uint16Array(8):bits===32?new Uint32Array(8):new BigUint64Array(8);
  }
  private byte():number{if(this.pc>=this.rom.length)throw new Error('ROM bounds');return this.rom[this.pc++];}
  private reg():number{const r=this.byte();if(r>=8)throw new Error('Register bounds');return r;}
  private address():number{const lo=this.byte();return lo|this.byte()<<8;}
  private read(r:number):bigint{return BigInt(this.registers[r]);}
  private write(r:number,value:bigint){const v=BigInt.asUintN(this.bits,value);if(this.registers instanceof BigUint64Array)this.registers[r]=v;else this.registers[r]=Number(v);}
  private immediate():bigint{let value=0n;for(let i=0;i<this.bits/8;i++)value|=BigInt(this.byte())<<BigInt(i*8);return value;}
  private checkRam(a:number){if(a+this.bits/8>this.ram.length)throw new Error('RAM bounds');}
  private jump(a:number){if(a>=this.rom.length)throw new Error('Jump bounds');this.pc=a;}
  step():VMStatus {
    if(this.status!=='ready')return this.status;
    if(this.steps>=VM_TOTAL_LIMIT){this.status='budget';return this.status;}
    const start=this.pc;this.steps++;
    try{
      const op=this.byte();
      if(op===VM_OP.HALT){this.status='halted';return this.status;}
      if(op===VM_OP.LDI){const r=this.reg(),v=this.immediate();this.write(r,v);}
      else if(op===VM_OP.LOAD||op===VM_OP.STORE){const r=this.reg(),a=this.address();this.checkRam(a);if(op===VM_OP.LOAD){let v=0n;for(let i=0;i<this.bits/8;i++)v|=BigInt(this.ram[a+i])<<BigInt(i*8);this.write(r,v);}else{const v=this.read(r);for(let i=0;i<this.bits/8;i++)this.ram[a+i]=Number((v>>BigInt(i*8))&255n);}}
      else if(op===VM_OP.JMP){this.jump(this.address());}
      else if(op===VM_OP.JNZ){const r=this.reg(),a=this.address();if(a>=this.rom.length)throw new Error('Jump bounds');if(this.read(r)!==0n)this.jump(a);}
      else if((op>=2&&op<=10)||op===15){
        const d=this.reg(),s=this.reg();
        // Native numeric fast path for small words. Typed arrays truncate on assignment;
        // imul preserves the low 32 bits without floating-point multiplication loss.
        const regs=this.registers;
        if(!(regs instanceof BigUint64Array)){
          const a=regs[d],b=regs[s];let v:number;
          switch(op){case 2:v=b;break;case 3:v=a+b;break;case 4:v=a-b;break;case 5:v=Math.imul(a,b);break;case 6:v=a&b;break;case 7:v=a|b;break;case 8:v=a^b;break;case 9:v=b>=this.bits?0:a<<b;break;case 10:v=b>=this.bits?0:a>>>b;break;case 15:if(b===0)throw new Error('Division by zero');v=Math.floor(a/b);break;default:throw new Error('Opcode');}regs[d]=v;
        }else{
        const a=regs[d],b=regs[s];let v:bigint;
        switch(op){case 2:v=b;break;case 3:v=a+b;break;case 4:v=a-b;break;case 5:v=a*b;break;case 6:v=a&b;break;case 7:v=a|b;break;case 8:v=a^b;break;case 9:v=b>=BigInt(this.bits)?0n:a<<b;break;case 10:v=b>=BigInt(this.bits)?0n:a>>b;break;case 15:if(b===0n)throw new Error('Division by zero');v=a/b;break;default:throw new Error('Opcode');}regs[d]=BigInt.asUintN(64,v);}
      }else throw new Error('Unknown opcode');
      if(this.steps>=VM_TOTAL_LIMIT)this.status='budget';
    }catch(e){this.pc=start;this.status='fault';this.fault=e instanceof Error?e.message:'Interpreter fault';}
    return this.status;
  }
  run(limit=VM_SLICE_LIMIT):VMStatus{if(!Number.isSafeInteger(limit)||limit<1||limit>VM_SLICE_LIMIT)throw new RangeError('Slice budget');for(let n=0;n<limit&&this.status==='ready';n++)this.step();return this.status;}
  /** Guest ROM is detached; no host addresses or host data in exported evidence. */
  checkpointPayload():VMCheckpointPayload{return {schema:'SMWORLD_GUEST_REPLAY_V1',bits:this.bits,rom:vmHex(this.rom),steps:this.steps};}
  executionStatus():VMStatus{return this.status;}
  instructionCount():number{return this.steps;}
  inspectMemory(offset:number,length=32):string{
    if(!Number.isSafeInteger(offset)||!Number.isSafeInteger(length)||offset<0||length<1||length>128||offset+length>this.ram.length)throw new RangeError('Memory inspection bounds');
    return vmHex(this.ram.subarray(offset,offset+length));
  }
  snapshot():VMState{return {bits:this.bits,ramBytes:this.ram.byteLength,romBytes:this.rom.byteLength,registerBytes:this.registers.byteLength,pc:this.pc,steps:this.steps,status:this.status,fault:this.fault,registers:Array.from({length:8},(_,i)=>this.read(i).toString(16).padStart(this.bits/4,'0')),memoryHex:vmHex(this.ram.subarray(0,32))};}
}

export type VMCheckpointPayload={schema:'SMWORLD_GUEST_REPLAY_V1';bits:VMBits;rom:string;steps:number};
export const VM_CHECKPOINT_TEXT_LIMIT=8192;
async function checkpointDigest(payload:VMCheckpointPayload):Promise<string>{
 if(!globalThis.crypto?.subtle)throw Error('SHA-256 unavailable in this browser context');
 const bytes=new TextEncoder().encode(JSON.stringify(payload));return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),n=>n.toString(16).padStart(2,'0')).join('');
}
/** Replay instead of accepting arbitrary injected registers/RAM. SHA detects corruption, not authentication. */
export async function exportVMCheckpoint(cpu:WorldVirtualCPU):Promise<string>{const payload=cpu.checkpointPayload();return JSON.stringify({payload,sha256:await checkpointDigest(payload)});}
export async function restoreVMCheckpoint(text:string):Promise<WorldVirtualCPU>{
 if(typeof text!=='string'||text.length>VM_CHECKPOINT_TEXT_LIMIT)throw RangeError('Guest checkpoint size');
 const data=JSON.parse(text);const v=data?.payload;
 if(!data||typeof data!=='object'||Array.isArray(data)||Object.keys(data).length!==2||!v||typeof v!=='object'||Array.isArray(v)||Object.keys(v).length!==4||v.schema!=='SMWORLD_GUEST_REPLAY_V1'||!VM_BITS.includes(v.bits)||!Number.isSafeInteger(v.steps)||v.steps<0||v.steps>VM_TOTAL_LIMIT||typeof v.rom!=='string'||typeof data.sha256!=='string'||!(/^[a-f0-9]{64}$/).test(data.sha256))throw Error('Invalid guest checkpoint');
 const program=parseVMHex(v.rom),canonical:VMCheckpointPayload={schema:'SMWORLD_GUEST_REPLAY_V1',bits:v.bits,rom:vmHex(program),steps:v.steps};
 if(v.rom!==canonical.rom||await checkpointDigest(canonical)!==data.sha256)throw Error('Guest checkpoint SHA-256 mismatch');
 const cpu=new WorldVirtualCPU(canonical.bits,program);while(cpu.instructionCount()<canonical.steps&&cpu.executionStatus()==='ready')cpu.run(Math.min(VM_SLICE_LIMIT,canonical.steps-cpu.instructionCount()));
 if(cpu.instructionCount()!==canonical.steps)throw Error('Unreachable guest checkpoint instruction count');return cpu;
}

/** Choose word width only for a known bounded workload, never reinterpret an existing ROM. */
export function chooseVMWidth(maxValue:bigint,ramRequired=1):VMBits {
 if(typeof maxValue!=='bigint'||maxValue<0n||!Number.isSafeInteger(ramRequired)||ramRequired<1)throw new RangeError('Invalid guest requirements');
 const bits=VM_BITS.find(b=>maxValue<=(1n<<BigInt(b))-1n&&VM_RAM[b]>=ramRequired);
 if(!bits)throw new RangeError('Guest requirements exceed supported widths');return bits;
}
/** Adaptive cooperative slices; wall time is sampled between tiny instruction groups. */
export class VMExecutionBudget {
 private batch=64; private last=0;
 constructor(private targetMs=1.5){this.setTarget(targetMs);}
 setTarget(ms:number):void{if(!Number.isFinite(ms)||ms<.25||ms>4)throw new RangeError('Invalid execution budget');this.targetMs=ms;}
 run(cpu:WorldVirtualCPU,now:()=>number,frameMs=16.67):{status:VMStatus;executed:number;elapsedMs:number;nextBatch:number} {
  const start=now();if(!Number.isFinite(start))throw new RangeError('Invalid clock');
  const target=Number.isFinite(frameMs)&&frameMs>20?this.targetMs*.5:this.targetMs;
  const limit=Math.min(this.batch,VM_SLICE_LIMIT);let executed=0,status:VMStatus='ready',elapsed=0;
  // Observe terminal status without allocating a register/RAM snapshot.
  status=cpu.executionStatus();
  while(executed<limit&&status==='ready'){
   const before=cpu.instructionCount();status=cpu.run(Math.min(8,limit-executed));executed+=cpu.instructionCount()-before;
   const t=now();if(!Number.isFinite(t)||t<start)throw new RangeError('Invalid clock');elapsed=t-start;if(elapsed>=target)break;
  }
  this.last=elapsed;
  if(elapsed>target||frameMs>20)this.batch=Math.max(8,Math.floor(this.batch/2));
  else if(elapsed<target*.5&&executed===limit&&status==='ready')this.batch=Math.min(VM_SLICE_LIMIT,this.batch+16);
  return {status,executed,elapsedMs:this.last,nextBatch:this.batch};
 }
}

/** Two-pass guest assembler. Input is data, never evaluated as JavaScript or host code. */
export function assembleVM(bits:VMBits,source:string):Uint8Array {
 if(!VM_BITS.includes(bits)||typeof source!=='string'||source.length>8192)throw new RangeError('Assembly source limit or unsupported width');
 const labels=new Map<string,number>(),rows:{op:keyof typeof VM_OP;args:string[];line:number;pc:number}[]=[];
 let pc=0;const wordBytes=bits/8;
 const fail=(line:number,msg:string):never=>{throw new Error(`Line ${line}: ${msg}`)};
 for(const [index,raw] of source.split(/\r?\n/).entries()){
  const line=index+1;let s=raw.split(';',1)[0].trim().toUpperCase();if(!s)continue;
  const label=/^([A-Z_][A-Z0-9_]{0,31}):/.exec(s);
  if(label){if(labels.has(label[1]))fail(line,'Duplicate label');labels.set(label[1],pc);s=s.slice(label[0].length).trim();if(!s)continue;}
  const parts=s.split(/[\s,]+/),op=parts.shift() as keyof typeof VM_OP;
  if(!Object.prototype.hasOwnProperty.call(VM_OP,op))fail(line,'Unknown instruction');
  const count=op==='HALT'?0:op==='JMP'?1:2;if(parts.length!==count)fail(line,'Wrong operand count');
  rows.push({op,args:parts,line,pc});pc+=op==='HALT'?1:op==='JMP'?3:op==='LDI'?2+wordBytes:['LOAD','STORE','JNZ'].includes(op)?4:3;
  if(pc>VM_ROM_LIMIT)fail(line,'ROM limit');
 }
 if(!pc)throw new Error('Empty program');
 const out:number[]=[],boundaries=new Set(rows.map(row=>row.pc));
 const reg=(s:string,line:number)=>{if(!/^R[0-7]$/.test(s))fail(line,'Expected R0–R7');return Number(s[1]);};
 const num=(s:string,line:number)=>{if(!/^(?:[0-9]+|0X[0-9A-F]+)$/.test(s)||s.length>22)fail(line,'Invalid unsigned number');return BigInt(s);};
 const addr=(s:string,line:number,jump:boolean)=>{const value=jump&&labels.has(s)?BigInt(labels.get(s)!):num(s,line);const n=Number(value);if(jump?!boundaries.has(n):value+BigInt(wordBytes)>BigInt(VM_RAM[bits]))fail(line,jump?'Jump must target an instruction':'RAM bounds');out.push(n&255,n>>8);};
 for(const {op,args,line} of rows){out.push(VM_OP[op]);if(op==='HALT')continue;if(op==='JMP'){addr(args[0],line,true);continue;}out.push(reg(args[0],line));if(op==='LDI'){const v=num(args[1],line);if(v>=(1n<<BigInt(bits)))fail(line,'Immediate exceeds word width');for(let i=0;i<wordBytes;i++)out.push(Number(v>>BigInt(i*8)&255n));}else if(op==='JNZ'||op==='LOAD'||op==='STORE')addr(args[1],line,op==='JNZ');else out.push(reg(args[1],line));}
 return Uint8Array.from(out);
}
export const VM_WORKLOADS = {
 fibonacci:{label:'Fibonacci sequence (F12 = 144)',source:'LDI R0, 0\nLDI R1, 1\nLDI R2, 12\nLDI R3, 1\nLOOP: MOV R4, R0\nADD R4, R1\nMOV R0, R1\nMOV R1, R4\nSUB R2, R3\nJNZ R2, LOOP\nSTORE R0, 0\nHALT',expected:'144 in R0; unsigned guest words'},
 inventory:{label:'Inventory budget (72 units)',source:'LDI R0, 12\nLDI R1, 8\nMUL R0, R1\nLDI R2, 24\nSUB R0, R2\nSTORE R0, 0\nHALT',expected:'72 in R0; illustrative virtual inventory'},
 checksum:{label:'XOR byte checksum (85)',source:'LDI R0, 170\nLDI R1, 255\nXOR R0, R1\nSTORE R0, 0\nHALT',expected:'85 in R0; not a cryptographic digest'}
} as const;

/** User-selected read-only snapshot arithmetic. One dimension per report; no guest writes to World. */
export function createWorldSumProgram(values:readonly number[]){
 if(!Array.isArray(values)||values.length!==3||values.some(v=>!Number.isSafeInteger(v)||v<0||v>1e9))throw new RangeError('Invalid regional observations');
 const sum=values.reduce((a,b)=>a+BigInt(b),0n),bits=chooseVMWidth(sum);
 const source=`LDI R0, ${values[0]}\nLDI R1, ${values[1]}\nADD R0, R1\nLDI R1, ${values[2]}\nADD R0, R1\nSTORE R0, 0\nHALT`;
 return {bits,source,program:assembleVM(bits,source),sum:sum.toString()};
}

/** One shared, local research-station guest executor. No queue, host I/O, training or privilege. */
export class WorldResearchComputer {
 private second=-1;private completed=0;private deferred=0;
 private last:{citizen:number;generation:number;tick:number;metric:'food'|'water'|'power';bits:VMBits;result:string;instructions:number}|null=null;
 execute(activeSecond:number,tick:number,citizen:number,generation:number,metric:'food'|'water'|'power',values:readonly number[]):boolean{
  if(!Number.isSafeInteger(activeSecond)||activeSecond<0||activeSecond>1e9||!Number.isSafeInteger(tick)||tick<0||tick>1e9||!Number.isSafeInteger(citizen)||citizen<0||citizen>=1e9||citizen===48||!Number.isSafeInteger(generation)||generation<0||generation>1e9||!['food','water','power'].includes(metric))return false;
  if(activeSecond<=this.second){this.deferred=Math.min(1e9,this.deferred+1);return false;}
  try{const sample=createWorldSumProgram(values),cpu=new WorldVirtualCPU(sample.bits,sample.program);this.second=activeSecond;
   if(cpu.run(16)!=='halted')return false;const state=cpu.snapshot(),result=BigInt('0x'+state.registers[0]).toString();
   const bytes=parseVMHex(cpu.inspectMemory(0,sample.bits/8));let stored=0n;for(let i=0;i<bytes.length;i++)stored|=BigInt(bytes[i])<<BigInt(i*8);
   // Accept the research receipt only if both the register and guest RAM agree with the deterministic reference.
   if(result!==sample.sum||stored.toString()!==sample.sum)return false;
   this.completed=Math.min(1e9,this.completed+1);this.last={citizen,generation,tick,metric,bits:sample.bits,result,instructions:state.steps};return true;
  }catch{return false;}
 }
 snapshot(){return {completed:this.completed,deferred:this.deferred,last:this.last?{...this.last}:null};}
}

/** Guest computes four musical phrase offsets; word size controls arithmetic wrap, not DAC resolution. */
export function worldMusicGuest(bits:VMBits,seed:number):number[]{
 const rom:number[]=[],imm=(r:number,v:bigint)=>{rom.push(VM_OP.LDI,r);for(let i=0;i<bits/8;i++)rom.push(Number((v>>BigInt(i*8))&255n));};
 imm(0,BigInt(seed>>>0));imm(1,1664525n);imm(2,1013904223n);imm(3,127n);imm(5,BigInt(bits-7));
 for(let i=0;i<4;i++){rom.push(VM_OP.MUL,0,1,VM_OP.ADD,0,2,VM_OP.MOV,4,0,VM_OP.SHR,4,5,VM_OP.AND,4,3,VM_OP.STORE,4,i*bits/8,0);}
 rom.push(VM_OP.HALT);const cpu=new WorldVirtualCPU(bits,Uint8Array.from(rom));if(cpu.run(128)!=='halted')throw Error('Music guest fault');
 const bytes=parseVMHex(cpu.inspectMemory(0,4*bits/8));return Array.from({length:4},(_,i)=>bytes[i*bits/8]);
}
