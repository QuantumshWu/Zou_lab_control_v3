import test from 'node:test';
import assert from 'node:assert/strict';
import cp from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {FULL_MODEL_SCHEMA,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';

// The service's deadline (scripts/native-service-core.mjs) is a stretch of silence, for every request alike: a levels
// mean -- no motion, no batch -- sends its stages while its average runs, and each restarts it. Before 2026-12-12 only
// a motion solve or a batch restarted it, and the 3D PGC scene's mean was ended at 120 s while it still reported.
const capabilities={id:0,protocol:NATIVE_PROTOCOL,capabilities:[FULL_MODEL_SCHEMA]},warm={id:-1,protocol:NATIVE_PROTOCOL,ready:true};

test('a levels mean\'s stages restart the service\'s deadline: it ends as the worker ends it, not by the deadline',async()=>{
  // The lane's worker: this script, answering a solve with a stage every 40 ms for 240 ms, then an error (no result
  // needs reading); the deadline is 100 ms.
  const worker=`const lines=${JSON.stringify([capabilities,warm])};let buffer='';process.stdin.setEncoding('utf8');
    process.stdin.on('data',d=>{buffer+=d;for(let e;(e=buffer.indexOf('\\n'))>=0;){const m=JSON.parse(buffer.slice(0,e));buffer=buffer.slice(e+1);
      if(m.op===undefined&&m.model){let k=0;const beat=setInterval(()=>{if(++k<=6)process.stdout.write(JSON.stringify({id:m.id,protocol:${JSON.stringify(NATIVE_PROTOCOL)},progress:'stage',stage:{step:'model'}})+'\\n');
        else{clearInterval(beat);process.stdout.write(JSON.stringify({id:m.id,protocol:${JSON.stringify(NATIVE_PROTOCOL)},error:'ended by the worker'})+'\\n');}},40);}
      else process.stdout.write(JSON.stringify(lines[m.id===0?0:1])+'\\n');}});`;
  const spawn=cp.spawn;cp.spawn=(_exe,_args,options)=>spawn(process.execPath,['-e',worker],options);syncBuiltinESMExports();
  const {NativeService}=await import('../scripts/serve.mjs');
  const service=new NativeService({executable:process.execPath,build:{sha256:'build'},solveTimeoutMs:100,startupTimeoutMs:10000,workerIdleMs:600000,restartDebounceMs:0});
  const stages=[];
  try{
    const task=service.submit({modelSchema:FULL_MODEL_SCHEMA,model:{dimension:32},options:{meanOnly:true,includeMean:true}},{clientId:'levels',sequence:1},()=>{},stage=>stages.push(stage));
    await assert.rejects(task.promise,error=>error.code==='numerical-failure'&&/ended by the worker/.test(error.message));
    assert.equal(stages.length,6);
  }finally{await service.close();cp.spawn=spawn;syncBuiltinESMExports();}
});
