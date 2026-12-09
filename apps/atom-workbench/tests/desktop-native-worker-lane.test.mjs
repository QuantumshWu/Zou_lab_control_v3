import test from 'node:test';
import assert from 'node:assert/strict';
import {createModelWorker} from '../desktop-native/ui/model-worker.mjs';
import {IpcNativeLane} from '../desktop-native/ui/ipc-lane.mjs';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {POPULATION_TOLERANCE,defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {FULL_MODEL_SCHEMA,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';
import {normalizeDynamicsResult} from '../dist/js/atom-workbench/src/solver-client.js';
import {nativeResult} from './native-result.mjs';
const tick=()=>new Promise(resolve=>setTimeout(resolve,0));
const capabilities={id:0,protocol:NATIVE_PROTOCOL,capabilities:[FULL_MODEL_SCHEMA]};
const warm={id:-1,protocol:NATIVE_PROTOCOL,ready:true};

test('IPC lane preserves handshake, cancellation and stale-generation isolation',async()=>{
  const commands=[],finished=[];const owner={binarySha256:'binary',build:{sha256:'build'},startupTimeoutMs:1000,sendNative:c=>commands.push(c),finish:(job,error,value)=>{job.settled=true;finished.push({job,error,value});}};
  const lane=new IpcNativeLane(owner,'trajectory');
  const first={nativeId:3,payload:{},settled:false,begin:()=>{}};lane.enqueue(first);await tick();
  assert.deepEqual(commands[0],{op:'open',lane:'trajectory',generation:1});
  lane.receive({kind:'opened',generation:1,binarySha256:'binary',pid:123});assert.equal(commands.at(-1).message.op,'capabilities');
  lane.receive({kind:'message',generation:1,message:capabilities});assert.equal(commands.at(-1).message.id,-1);
  lane.receive({kind:'message',generation:1,message:warm});await tick();assert.equal(commands.at(-1).message.id,3);
  const cancellation=Error('cancel');lane.cancel(first,cancellation);assert.equal(commands.at(-1).op,'close');assert.equal(finished[0].error,cancellation);
  lane.receive({kind:'closed',generation:1});
  const second={nativeId:4,payload:{},settled:false,begin:()=>{}};lane.enqueue(second);await tick();assert.equal(commands.at(-1).generation,2);
  lane.receive({kind:'message',generation:1,message:{id:3,result:{}}});assert.equal(finished.length,1);
  lane.receive({kind:'opened',generation:2,binarySha256:'binary',pid:124});lane.receive({kind:'message',generation:2,message:capabilities});lane.receive({kind:'message',generation:2,message:warm});await tick();
  lane.receive({kind:'message',generation:2,message:{id:999,result:{}}});assert.equal(finished[1].error.code,'invalid-native-response');assert.equal(commands.at(-1).op,'close');
  lane.receive({kind:'closed',generation:2});await lane.close();
});

/** A turn of the event loop that does not depend on setTimeout (a test may mock it). */
const turn=()=>new Promise(resolve=>setImmediate(resolve));

test('An idle worker stays for the next job, an hour apart: its prepared model is kept',async t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const commands=[],owner={binarySha256:'binary',build:{sha256:'build'},startupTimeoutMs:1000,sendNative:c=>commands.push(c),finish:job=>{job.settled=true;}};
  const lane=new IpcNativeLane(owner,'trajectory'),HOUR=3600000;
  const answer=id=>lane.receive({kind:'message',generation:1,message:{id,error:'answered'}});
  lane.enqueue({nativeId:20,payload:{},settled:false,begin:()=>{}});await turn();
  lane.receive({kind:'opened',generation:1,binarySha256:'binary',pid:123});lane.receive({kind:'message',generation:1,message:capabilities});lane.receive({kind:'message',generation:1,message:warm});await turn();
  assert.equal(commands.at(-1).message.id,20);answer(20);await turn();
  for(const nativeId of [21,22]){
    t.mock.timers.tick(HOUR);
    lane.enqueue({nativeId,payload:{options:{}},settled:false,begin:()=>{}});await turn();assert.equal(commands.at(-1).message.id,nativeId);answer(nativeId);await turn();
  }
  t.mock.timers.tick(HOUR);
  assert.deepEqual(commands.map(c=>c.op),['open','write','write','write','write','write'],'one worker: its capabilities, its warmup, the three jobs');
  const closing=lane.close();assert.deepEqual(commands.at(-1),{op:'close',lane:'trajectory',generation:1});lane.receive({kind:'closed',generation:1});await closing;
});

test('IPC lane fails the worker on any progress but a checkpoint or a stage: the deleted 2D engine\'s running report is no message',async()=>{
  const commands=[],finished=[],stages=[];const owner={binarySha256:'binary',build:{sha256:'build'},startupTimeoutMs:1000,sendNative:c=>commands.push(c),finish:(job,error,value)=>{job.settled=true;finished.push({job,error,value});}};
  const lane=new IpcNativeLane(owner,'trajectory');
  const job={nativeId:5,payload:{},settled:false,begin:()=>{},onProgress:()=>{},onStage:stage=>stages.push(stage)};lane.enqueue(job);await tick();
  lane.receive({kind:'opened',generation:1,binarySha256:'binary',pid:123});lane.receive({kind:'message',generation:1,message:capabilities});lane.receive({kind:'message',generation:1,message:warm});await tick();
  // A motion solve's stage passes on as it came (adapter.rs `stage`); the worker serves on.
  lane.receive({kind:'message',generation:1,message:{id:5,protocol:NATIVE_PROTOCOL,progress:'stage',stage:{step:'scout',stepUs:1.5}}});
  assert.deepEqual(stages,[{step:'scout',stepUs:1.5}]);assert.equal(finished.length,0);
  lane.receive({kind:'message',generation:1,message:{id:5,protocol:NATIVE_PROTOCOL,progress:'running',running:{simulatedUs:250,durationUs:1000,trajectories:16,estimatedRemainingMs:4200}}});
  assert.equal(finished[0].error.code,'invalid-native-response');assert.equal(commands.at(-1).op,'close');
  lane.receive({kind:'closed',generation:1});await lane.close();
});

const fakeResult=({model,options})=>nativeResult({states:model.states,initialIndex:Array.from({length:32},(_,i)=>model.initialReal[i*33]).findIndex(p=>p===1),mean:options.includeMean,
  timesUs:options.meanOnly?[0]:Array.from({length:options.samples},(_,i)=>options.durationUs*i/(options.samples-1))});

test('Worker sends the identical complete model, finite jobs to the trajectory lane and means to the mean lane',async()=>{
  const events=[],requests=[];let worker;
  const host=command=>{
    const event=message=>queueMicrotask(()=>void worker.receive({kind:'native',event:{lane:command.lane,generation:command.generation,...message}}));
    if(command.op==='open')event({kind:'opened',pid:100+requests.length,binarySha256:'binary'});
    if(command.op==='close')event({kind:'closed'});
    if(command.op==='write'){
      const request=command.message;
      if(request.id===0)event({kind:'message',message:capabilities});
      else if(request.id===-1)event({kind:'message',message:warm});
      else{requests.push({...request,lane:command.lane});event({kind:'message',message:{id:request.id,result:fakeResult(request)}});}
    }
  };
  worker=createModelWorker(message=>{events.push(message);if(message.kind==='native')host(message.command);});
  await worker.receive({kind:'solve',channel:'invalid',request:{}});
  await worker.receive({kind:'native',event:{kind:'configuration',binarySha256:'binary',buildSha256:'build'}});
  await tick();assert.equal(events.find(e=>e.channel==='invalid').status,400);
  const scene=defaultScene();scene.lasers.push({...scene.lasers[0],id:'second',frequency:{base:{kind:'transition',line:'D2',Fg:2,Fe:2},offsetMHz:100}});
  const options={durationUs:0.1,samples:3,populationTolerance:.003731,meanOnly:false,includeMean:true};const request={scene,modelSchema:FULL_MODEL_SCHEMA,stream:true,request:{clientId:'worker-test',sequence:1},options};
  await worker.receive({kind:'solve',channel:'valid',request});
  for(let i=0;i<50&&!events.some(e=>e.channel==='valid'&&e.event?.type==='result');i++)await tick();
  const messages=events.filter(e=>e.channel==='valid');assert.deepEqual(messages.map(e=>e.event?.type??e.kind),['dispatched','result']);
  // One native job: the finite trajectory carries its own inline mean.
  assert.equal(requests.length,1);assert.deepEqual(requests.map(r=>r.lane),['trajectory']);
  assert.equal(requests[0].options.includeMean,true);assert.equal(requests[0].progress,true);
  const model=buildFullMasterModel(scene,{...scene.dynamics,...options});
  for(const sent of requests){
    // A tolerance in the options is not read and none is sent: the solver has its own target.
    assert.ok(!('populationTolerance' in sent.options));
    assert.equal(sent.modelSchema,FULL_MODEL_SCHEMA);
    // Exactly the fields the worker reads (rust-solver/motion-atom request.rs `from_native`).
    assert.deepEqual(Object.keys(sent).filter(key=>key!=='lane').sort(),['id','model','modelSchema','options','progress']);
    assert.deepEqual(Object.keys(sent.model).sort(),['dimension','frequencyCoordinates','initialImag','initialReal','motion','states']);assert.deepEqual(Object.keys(sent.model.frequencyCoordinates),['frequenciesMHz']);
    for(const key of ['dimension','initialReal','initialImag','frequencyCoordinates','motion'])assert.deepEqual(sent.model[key],model[key],key);
    assert.deepEqual(sent.model.states,model.states.map(s=>s.id));
  }
  assert.equal(messages.at(-1).event.data.service.lane,'trajectory');
  assert.equal(messages.at(-1).event.data.service.meanCacheHit,false);
  // The Worker's response is exactly what the UI reader accepts.
  const finite=normalizeDynamicsResult(messages.at(-1).event.data,scene);
  assert.equal(finite.timesUs.length,3);assert.equal(finite.mean.converged,true);
  // A scene that still carries a tolerance of its own: the mean's request carries none either.
  const old=structuredClone(scene);old.dynamics.populationTolerance=.021;
  await worker.receive({kind:'solve',channel:'mean',request:{scene:old,modelSchema:FULL_MODEL_SCHEMA,
    request:{clientId:'worker-test',sequence:2},options:{durationUs:.1,samples:3,meanOnly:true,includeMean:true}}});
  for(let i=0;i<50&&!events.some(e=>e.channel==='mean'&&e.kind==='response');i++)await tick();
  assert.ok(!('populationTolerance' in requests.at(-1).options));assert.equal(requests.at(-1).lane,'mean');
  const mean=normalizeDynamicsResult(events.find(e=>e.channel==='mean'&&e.kind==='response').data,old);
  assert.equal(mean.timesUs.length,1);assert.equal(mean.mean.converged,true);
  // A request no newer than one already served is refused before any lane takes it: answered as superseded, never
  // dispatched (no deadline starts) -- not a reading of the refusal's missing `dispatched` (2026-12-09).
  await worker.receive({kind:'solve',channel:'stale',request:{...request,request:{clientId:'worker-test',sequence:1}}});
  for(let i=0;i<50&&!events.some(e=>e.channel==='stale'&&e.kind==='response');i++)await tick();
  const stale=events.filter(e=>e.channel==='stale');
  assert.deepEqual(stale.map(e=>[e.kind,e.status,e.data?.code]),[['response',409,'superseded']]);
  await worker.receive({kind:'shutdown'});assert.equal(events.at(-1).kind,'shutdown-complete');
});

test('Worker reports native startup failure and cancels requests queued before configuration',async()=>{
  const events=[],worker=createModelWorker(message=>events.push(message));
  await worker.receive({kind:'solve',channel:'canceled',request:{}});await worker.receive({kind:'cancel',channel:'canceled'});
  await worker.receive({kind:'solve',channel:'pending',request:{}});
  await worker.receive({kind:'native',event:{kind:'fatal',error:'Missing native solver'}});
  assert.equal(events.length,1);assert.equal(events[0].channel,'pending');assert.equal(events[0].status,503);assert.match(events[0].data.error,/Missing native/);
  await worker.receive({kind:'solve',channel:'retry',request:{}});assert.equal(events.at(-1).status,503);
  await worker.receive({kind:'shutdown'});
});
