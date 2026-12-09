import test from 'node:test';
import assert from 'node:assert/strict';
import cp from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {IpcNativeLane} from '../desktop-native/ui/ipc-lane.mjs';
import {FULL_MODEL_SCHEMA,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';

// One point's checkpoint of a batch that cannot be read is that checkpoint lost, never the batch (src/solver-client.ts
// `batch`): the window's lane (ipc-lane.mjs) and the served page's (serve.mjs) pass the next one on, and every point
// ends as it would have. Before 2026-12-09 either lane failed its worker on it, and a scan ended with all its points.
const point={modelSchema:FULL_MODEL_SCHEMA,model:{dimension:32,motion:{beams:[]}}};
const readable={modelSchema:FULL_MODEL_SCHEMA,protocol:NATIVE_PROTOCOL};
/** What the worker says after the batch is asked: an unreadable checkpoint, one of a point it was not asked, a
 * readable one, both points' ends (each refused, so no result needs reading) and the batch's end. */
const answers=id=>[{id,progress:'checkpoint',point:0,result:{}},{id,progress:'checkpoint',point:5,result:readable},
  {id,progress:'checkpoint',point:1,result:readable},{id,progress:'point',point:0,error:'a'},{id,progress:'point',point:1,error:'b'},{id,result:{points:2}}];
const capabilities={id:0,protocol:NATIVE_PROTOCOL,capabilities:[FULL_MODEL_SCHEMA]},warm={id:-1,protocol:NATIVE_PROTOCOL,ready:true};

test('the window\'s lane drops a batch checkpoint it cannot read; the batch runs on to its end',async()=>{
  const commands=[],finished=[],checkpoints=[],ends=[];
  const owner={binarySha256:'binary',build:{sha256:'build'},startupTimeoutMs:1000,sendNative:c=>commands.push(c),finish:(job,error,value)=>{job.settled=true;finished.push({error,value});}};
  const lane=new IpcNativeLane(owner,'trajectory');
  lane.enqueue({nativeId:7,payload:{points:[point,point]},settled:false,begin:()=>{},onStage:()=>{},onProgress:(result,k)=>checkpoints.push(k),onPoint:(k,outcome)=>ends.push([k,outcome.error])});
  await new Promise(resolve=>setTimeout(resolve,0));
  lane.receive({kind:'opened',generation:1,binarySha256:'binary',pid:1});
  for(const message of [capabilities,warm])lane.receive({kind:'message',generation:1,message});
  await new Promise(resolve=>setTimeout(resolve,0));
  assert.equal(commands.at(-1).message.op,'batch');
  for(const message of answers(7))lane.receive({kind:'message',generation:1,message});
  assert.deepEqual(checkpoints,[1]);assert.deepEqual(ends,[[0,'a'],[1,'b']]);
  assert.deepEqual(finished,[{error:null,value:{points:2}}]);
  assert.ok(!commands.some(c=>c.op==='close'),'the worker was closed');
  await lane.close();
});

test('the served page\'s lane drops a batch checkpoint it cannot read; the batch runs on to its end',async()=>{
  // The lane's worker: this script, answering as a worker does (no solve).
  const worker=`const lines=${JSON.stringify([capabilities,warm])},readable=${JSON.stringify(readable)};let buffer='';process.stdin.setEncoding('utf8');
    process.stdin.on('data',d=>{buffer+=d;for(let e;(e=buffer.indexOf('\\n'))>=0;){const m=JSON.parse(buffer.slice(0,e));buffer=buffer.slice(e+1);
      const out=m.op==='batch'?(${answers.toString()})(m.id):[lines[m.id===0?0:1]];for(const o of out)process.stdout.write(JSON.stringify(o)+'\\n');}});`;
  const spawn=cp.spawn;cp.spawn=(_exe,_args,options)=>spawn(process.execPath,['-e',worker],options);syncBuiltinESMExports();
  const {NativeService}=await import('../scripts/serve.mjs');
  const service=new NativeService({executable:process.execPath,build:{sha256:'build'},solveTimeoutMs:10000,startupTimeoutMs:10000,workerIdleMs:600000,restartDebounceMs:0});
  const checkpoints=[],ends=[];
  try{
    const task=service.submit({points:[point,point],options:{}},{clientId:'scan',sequence:1},(result,k)=>checkpoints.push(k),()=>{},(k,outcome)=>ends.push([k,outcome.error]));
    assert.deepEqual(await task.promise,{points:2});
    assert.deepEqual(checkpoints,[1]);assert.deepEqual(ends,[[0,'a'],[1,'b']]);
  }finally{await service.close();cp.spawn=spawn;syncBuiltinESMExports();}
});
