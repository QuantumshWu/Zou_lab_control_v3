// The tweezer's live trap frequencies (ui-design.md §6.21): the client's request and reading, the view's order (an
// answer for inputs since changed is never shown) and the worker's own lane. Controlled replies only; the numbers are
// the Rust worker's own (rust-solver/src/main.rs `the_trap_operation_answers_the_tweezer_s_frequencies`).
import assert from 'node:assert/strict';
import test from 'node:test';
import {DynamicsClient} from '../dist/js/atom-workbench/src/solver-client.js';
import {defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {FULL_MODEL_SCHEMA,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';
import {createModelWorker} from '../desktop-native/ui/model-worker.mjs';
import {motionRequest} from '../dist/js/atom-workbench/src/motion.js';

const tick=()=>new Promise(resolve=>setTimeout(resolve,0));

test('the trap is asked under its own identity, as the scene\'s trajectory alone, and read strictly',async()=>{
  const calls=[];
  const client=new DynamicsClient({clientId:'page',fetch:async(url,init)=>{const body=JSON.parse(init.body);calls.push({url,body});
    return new Response(JSON.stringify({request:body.request,trapFrequencyKHz:{x:100.5,y:100.5,z:19.3}}),{status:200});}});
  const scene=defaultScene();
  assert.deepEqual(await client.trap(scene,scene.dynamics),[100.5,100.5,19.3]);
  const {url,body}=calls[0];
  assert.equal(url,'/api/trap');assert.equal(body.modelSchema,FULL_MODEL_SCHEMA);
  assert.deepEqual(body.request,{clientId:'page-trap',sequence:1});
  assert.equal(body.options.includeMean,false);assert.equal(body.options.meanOnly,false);
  assert.equal(!!body.options.motion,scene.dynamics.motion.enabled);
  // The engine's refusal is the reason; an answer that is not three positive numbers is refused.
  const refusing=new DynamicsClient({clientId:'page',fetch:async()=>new Response(JSON.stringify({error:'光镊不约束原子：原子的势能从焦点往下走，找不到局部极小',code:'numerical-failure'}),{status:422})});
  await assert.rejects(refusing.trap(scene,scene.dynamics),/光镊不约束原子/);
  const broken=new DynamicsClient({clientId:'page',fetch:async(url,init)=>new Response(JSON.stringify({request:JSON.parse(init.body).request,trapFrequencyKHz:{x:1,y:0,z:1}}),{status:200})});
  await assert.rejects(broken.trap(scene,scene.dynamics),/阱频结果无效/);
});

test('the view shows the answer of the inputs as they stand, never one asked for before an edit',async()=>{
  globalThis.window??=globalThis;
  const {TrapFrequencies,TRAP_PAUSE_MS,trapKHz}=await import('../dist/js/atom-workbench/src/trap-frequency.js');
  const asked=[],answers=[];let changes=0;
  const view=new TrapFrequencies(scene=>{asked.push(scene.name);return new Promise((resolve,reject)=>answers.push({resolve,reject}));},()=>changes++);
  const scene=defaultScene(),key=s=>s.name,wait=()=>new Promise(resolve=>setTimeout(resolve,TRAP_PAUSE_MS+20));
  const shown=()=>[0,1,2].map(axis=>trapKHz(view.reading,axis));
  scene.name='A';view.update(scene,scene.dynamics,key);await wait();
  assert.deepEqual(asked,['A']);assert.deepEqual([shown(),view.pending,changes],[[null,null,null],true,1]);
  // An edit while A is asked for: B waits for A's answer, which is not shown.
  scene.name='B';view.update(scene,scene.dynamics,key);await wait();
  assert.deepEqual(asked,['A']);assert.ok(view.pending);
  answers[0].resolve([1,2,3]);await tick();await tick();
  assert.deepEqual(shown(),[null,null,null]);assert.deepEqual(asked,['A','B']);
  answers[1].resolve([98.1,98.1,17.3]);await tick();
  assert.deepEqual([shown(),view.pending,changes],[[98.1,98.1,17.3],false,2]);
  // Inputs edited and then undone before the pause ends: the reading stands, and nothing is asked.
  scene.name='B2';view.update(scene,scene.dynamics,key);assert.ok(view.pending);
  scene.name='B';view.update(scene,scene.dynamics,key);await wait();
  assert.deepEqual([asked,shown(),view.pending],[['A','B'],[98.1,98.1,17.3],false]);
  // A refusal says why, with no frequencies; a scene without its tweezer asks for nothing.
  scene.name='C';view.update(scene,scene.dynamics,key);await wait();
  answers[2].reject(Error('光镊不约束原子'));await tick();
  assert.deepEqual([view.reading,shown(),view.pending],[{refusal:'光镊不约束原子'},[null,null,null],false]);
  scene.name='D';scene.tweezer.beam.enabled=false;view.update(scene,scene.dynamics,key);await wait();
  assert.deepEqual(asked,['A','B','C']);assert.match(view.reading.refusal,/^需要光镊/);
});

test('the worker sends the trap to its own lane as the worker\'s trap operation and answers once',async()=>{
  const events=[],writes=[];let worker;
  const host=command=>{
    const event=message=>queueMicrotask(()=>void worker.receive({kind:'native',event:{lane:command.lane,generation:command.generation,...message}}));
    if(command.op==='open')event({kind:'opened',pid:1,binarySha256:'binary'});
    if(command.op==='close')event({kind:'closed'});
    if(command.op!=='write')return;
    const request=command.message;
    if(request.id===0)event({kind:'message',message:{id:0,protocol:NATIVE_PROTOCOL,capabilities:[FULL_MODEL_SCHEMA]}});
    else if(request.id===-1)event({kind:'message',message:{id:-1,protocol:NATIVE_PROTOCOL,ready:true}});
    else{writes.push({...request,lane:command.lane});event({kind:'message',message:{id:request.id,protocol:NATIVE_PROTOCOL,result:{trapFrequencyKHz:{x:1,y:2,z:3}}}});}
  };
  worker=createModelWorker(message=>{events.push(message);if(message.kind==='native')host(message.command);});
  await worker.receive({kind:'native',event:{kind:'configuration',binarySha256:'binary',buildSha256:'build'}});
  const scene=defaultScene(),token={clientId:'page-trap',sequence:1};
  await worker.receive({kind:'trap',channel:'trap',request:{scene,modelSchema:FULL_MODEL_SCHEMA,request:token,options:{durationUs:1000,samples:3,includeMean:false,meanOnly:false,motion:motionRequest(scene.dynamics)}}});
  for(let i=0;i<50&&!events.some(e=>e.channel==='trap'&&e.kind==='response');i++)await tick();
  assert.deepEqual(writes.map(w=>[w.lane,w.op]),[['trap','trap']]);
  assert.deepEqual(events.filter(e=>e.channel==='trap').map(e=>e.kind),['dispatched','response']);
  const response=events.find(e=>e.channel==='trap'&&e.kind==='response');
  assert.deepEqual([response.status,response.data],[200,{request:token,trapFrequencyKHz:{x:1,y:2,z:3}}]);
  await worker.receive({kind:'shutdown'});
});
