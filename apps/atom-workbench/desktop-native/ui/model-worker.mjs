import {prepareNativeBatch,prepareNativeSolve,prepareNativeTrap} from '../../scripts/native-protocol.mjs';
import {createNativeServiceClass} from '../../scripts/native-service-core.mjs';
import {IpcNativeLane} from './ipc-lane.mjs';
const NativeService=createNativeServiceClass(IpcNativeLane);

export function createModelWorker(post){
  let service,closed=false,unavailable;const active=new Map(),pending=[];
  const sendNative=command=>post({kind:'native',command});
  const finish=(channel,status,data)=>post({kind:'response',channel,status,data});
  /** A request runs once the bridge is configured; refused when it never will be. */
  function whenServed(channel,run){
    if(closed){finish(channel,503,{error:'Native bridge is closed.',code:'solver-unavailable'});return;}
    if(unavailable){finish(channel,503,{error:unavailable,code:'solver-unavailable'});return;}
    if(!service){if(pending.length>=8)finish(channel,503,{error:'Native bridge is not ready.',code:'solver-unavailable'});else pending.push({channel,run});return;}
    void run();
  }
  /** A solve, or with `trap` the tweezer's trap of its scene (native-protocol.mjs prepareNativeTrap), answered once. */
  async function solve(channel,input,trap=false){
    let task,streaming=false,token;
    const event=(type,data,status)=>{streaming=true;post({kind:'stream',channel,event:{type,data,...(status===undefined?{}:{status})},done:type==='result'||type==='error'});};
    // The lane gave the request to its worker: the page's own deadline starts now (native-fetch.mjs).
    const taken=given=>void given.dispatched.then(()=>{if(active.get(channel)===given)post({kind:'dispatched',channel});});
    try{
      if(input?.batch===undefined&&(!input?.scene||typeof input.scene!=='object'))throw Error('Scene required');
      token=input.request;
      if(!token||typeof token.clientId!=='string'||!/^[-\w]{1,96}$/.test(token.clientId)||!Number.isSafeInteger(token.sequence)||token.sequence<1)throw Error('Invalid request identity');
      if(input.stream!==undefined&&typeof input.stream!=='boolean')throw Error('Invalid stream option');
      if(trap){
        if(input.batch!==undefined)throw Error('Scene required');
        task=service.submit(prepareNativeTrap(input),token);active.set(channel,task);taken(task);
        const result=await task.promise;
        if(active.get(channel)===task)finish(channel,200,{request:token,trapFrequencyKHz:result.trapFrequencyKHz});
        return;
      }
      // A batch (a scan's points): each point streamed as it ends, in whatever order; then how many there were.
      if(input.batch!==undefined){
        const batch=prepareNativeBatch(input);
        for(const refusal of batch.refused)event('point',{request:token,...refusal});
        task=service.submit(batch.payload,token,(result,point)=>event('checkpoint',batch.progress(point,result,token)),(stage,point)=>event('stage',{request:token,point:batch.place(point),stage}),(point,outcome)=>event('point',batch.ended(point,outcome,token)));active.set(channel,task);taken(task);
        await task.promise;
        if(active.get(channel)===task)event('result',{request:token,points:input.batch.length});
        return;
      }
      const native=prepareNativeSolve(input);
      task=service.submit(native.payload,token,input.stream?result=>event('checkpoint',native.respond(result,token)):undefined,input.stream?stage=>event('stage',{request:token,stage}):undefined);active.set(channel,task);taken(task);
      const result=await task.promise;
      if(active.get(channel)!==task)return;
      const data=native.respond(result,token);if(input.stream)event('result',data);else finish(channel,200,data);
    }catch(error){
      if(task&&active.get(channel)!==task)return;
      const status=error.status??400,data={error:error.message,code:error.code??'invalid-request',request:token};
      if(streaming)event('error',data,status);else finish(channel,status,data);
    }finally{if(active.get(channel)===task)active.delete(channel);}
  }
  async function receive(message){
    if(message.kind==='native'){
      const event=message.event;
      if(event.kind==='fatal'){
        unavailable=event.error??'Native bridge is unavailable.';
        for(const item of pending.splice(0))finish(item.channel,503,{error:unavailable,code:'solver-unavailable'});
        await service?.close();return;
      }
      if(event.kind==='configuration'){
        if(service)return;
        service=new NativeService({binarySha256:event.binarySha256,build:{sha256:event.buildSha256},solveTimeoutMs:120000,startupTimeoutMs:15000,sendNative});
        // Match createAtomServer: initialize both native lanes independently
        // of the first user solve, without blocking UI/static spectroscopy.
        for(const lane of Object.values(service.lanes))void lane.start();
        for(const item of pending.splice(0))void item.run();return;
      }
      service?.lanes[event.lane]?.receive(event);return;
    }
    if(message.kind==='solve'||message.kind==='trap'){whenServed(message.channel,()=>solve(message.channel,message.request,message.kind==='trap'));return;}
    if(message.kind==='cancel'){
      for(let i=pending.length-1;i>=0;i--)if(pending[i].channel===message.channel)pending.splice(i,1);
      const task=active.get(message.channel);active.delete(message.channel);task?.cancel();return;
    }
    if(message.kind==='shutdown'){
      closed=true;pending.length=0;for(const task of active.values())task.cancel();active.clear();await service?.close();
      post({kind:'shutdown-complete'});
    }
  }
  return {receive};
}

if(typeof WorkerGlobalScope!=='undefined'&&globalThis instanceof WorkerGlobalScope){
  const worker=createModelWorker(message=>postMessage(message));
  onmessage=event=>{worker.receive(event.data).catch(error=>setTimeout(()=>{throw error;}));};
}
