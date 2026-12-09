// Shared request-local scheduling for Node and native IPC transports.
const failure=(message,status=503,code="solver-unavailable")=>Object.assign(new Error(message),{status,code});
const cancelled=()=>failure("已取消被更新参数替代的求解。",409,"superseded");
/** A request refused before any lane takes it: its promise rejects, and it is never dispatched (`submit`). */
const refused=error=>({promise:Promise.reject(error),dispatched:new Promise(()=>{}),cancel:()=>{}});

export function createNativeServiceClass(NativeLane){
return class NativeService {
  constructor(options){Object.assign(this,options);this.sequence=0;this.closed=false;this.verified=false;this.current=new Map();this.seen=new Map();this.lanes={mean:new NativeLane(this,'mean'),trajectory:new NativeLane(this,'trajectory'),trap:new NativeLane(this,'trap')};}
  /** A solve: `onProgress` takes each checkpoint's result, `onStage` each stage of a motion solve's pipeline (the
   * worker's `stage` progress, adapter.rs `stage`; read by the app's course, src/solve-progress.ts).
   * A batch (`payload.points`, native-protocol.mjs prepareNativeBatch) is one job of the trajectory lane, the
   * worker's `batch` operation: `onPoint(k, {result}|{error})` takes each point as it ends, `onStage(stage, k)` its
   * stages, `onProgress(result, k)` its checkpoints; it resolves with `{points}` when every point has ended, and runs
   * as long as any of them keeps coming.
   * A job's deadline starts when its lane gives it to the worker (`job.begin`), not when it was asked for: a job
   * waiting behind another -- a lane has one worker -- has no deadline of its own (the job ahead has one), and
   * `dispatched` resolves at that moment, for a transport that keeps a deadline of its own (native-fetch.mjs). */
  submit(payload,token,onProgress,onStage,onPoint){
    if(this.closed)return refused(failure('Service is shutting down.'));
    const previousSequence=this.seen.get(token.clientId);
    if(previousSequence!==undefined&&token.sequence<=previousSequence)return refused(cancelled());
    const previous=this.current.get(token.clientId);if(previous)this.cancel(previous,cancelled());
    if(this.current.size>=8)return refused(failure('求解请求过多，请稍后重试。',429,'queue-full'));
    this.seen.delete(token.clientId);this.seen.set(token.clientId,token.sequence);
    if(this.seen.size>128)for(const id of this.seen.keys())if(!this.current.has(id)){this.seen.delete(id);break;}
    // Requests are serial per lane: meanOnly means run on the mean lane,
    // finite trajectories (with their inline mean) on the trajectory lane, the tweezer's trap (native-protocol.mjs
    // prepareNativeTrap) on its own lane, so it never waits behind a solve.
    const lane=this.lanes[payload.op==='trap'?'trap':!payload.points&&payload.options.meanOnly?'mean':'trajectory'];
    let job,taken;const dispatched=new Promise(resolve=>{taken=resolve;});const promise=new Promise((resolve,reject)=>{
      const expire=()=>lane.cancel(job,failure('求解超时，已终止对应 Rust 进程；可修改参数后重试。',504,'solver-timeout'));
      // A motion solve runs as long as its checkpoints and stages keep coming: each one restarts its deadline.
      const alive=report=>report&&(payload.points||payload.model?.motion)?(...values)=>{clearTimeout(job.timer);job.timer=setTimeout(expire,this.solveTimeoutMs);report(...values);}:report;
      job={token,nativeId:++this.sequence,payload,lane,resolve,reject,onProgress:alive(onProgress),onStage:alive(onStage),onPoint:alive(onPoint),settled:false,timer:null,
        begin:()=>{if(job.settled)return;clearTimeout(job.timer);job.timer=setTimeout(expire,this.solveTimeoutMs);taken();}};this.current.set(token.clientId,job);
      lane.enqueue(job);
    });
    return {promise,dispatched,cancel:()=>{if(!job.settled)lane.cancel(job,cancelled());}};
  }
  cancel(job,error){
    if(job.settled)return;
    job.lane.cancel(job,error);
  }
  finish(job,error,value){if(job.settled)return;job.settled=true;job.finishedAt=performance.now();clearTimeout(job.timer);if(this.current.get(job.token.clientId)===job)this.current.delete(job.token.clientId);if(error)job.reject(error);else job.resolve(value);}
  async close(){this.closed=true;for(const job of [...this.current.values()])this.cancel(job,failure('Local solver service is shutting down.'));await Promise.all(Object.values(this.lanes).map(lane=>lane.close()));}
}
;
}
