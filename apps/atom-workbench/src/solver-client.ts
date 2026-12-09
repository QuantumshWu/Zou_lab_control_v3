import type {DynamicsResult,MeanResult,MeanStatus,MotionResult,PopulationAccuracy,SolveStage} from './solver-types.js';
import {CONVERGED_MEAN_STATUSES,MEAN_STATUSES,readMotionResult,readPopulationAccuracy,readStage} from './solver-types.js';
import type {DynamicsSettings,InitialStateSpec,Scene,Level} from './types.js';
import {MEAN_HORIZONS_US,POPULATION_TOLERANCE,canonicalInitialState,resolveInitialState} from './types.js';
import {initialPopulations} from './full-master-model.js';
import {drivingLasers} from './physics.js';
import {FULL_MODEL_SCHEMA,HTTP_PROTOCOL,NATIVE_PROTOCOL} from './solver-protocol.js';
import {readMeanDensity} from './mean-density.js';
import {motionRequest,type MotionRequest} from './motion.js';

export interface SolverFailureRecord {time:string;request:{clientId:string;sequence:number};scene:Scene;options:object;attempt:number;willRetry:boolean;error:string;status?:number;code?:string;response?:unknown;page?:string;}
class RequestFailure extends Error {constructor(message:string,readonly status:number,readonly code:string,readonly retryable:boolean){super(message);}}
type Job={id:number;attempt:number;scene:Scene;settings:DynamicsSettings;meanOnly:boolean;includeMean:boolean;controller:AbortController;
  resolve:(value:DynamicsResult)=>void;reject:(error:Error)=>void;onProgress?:(value:DynamicsResult)=>void;onStage?:(stage:SolveStage)=>void;started:number;timer?:ReturnType<typeof setTimeout>};
type ClientOptions={baseUrl?:string;fetch?:typeof fetch;clientId?:string;onFailure?:(record:SolverFailureRecord)=>void};

/** The production solver is a native Rust process. QuTiP is an offline oracle only. */
export class DynamicsClient {
  /** The solve or the batch in hand: one at a time. */
  private sequence=0;private trapSequence=0;private current:Pick<Job,'controller'|'reject'|'timer'>|null=null;private disposed=false;
  private readonly base:string;private readonly transport:typeof fetch;private readonly clientId:string;
  lastRoundTripMs=0;
  private readonly onFailure:ClientOptions['onFailure'];
  constructor(options:ClientOptions={}){
    this.onFailure=options.onFailure;
    this.base=options.baseUrl??(globalThis.location?.protocol==='file:'?'http://127.0.0.1:4180':'');
    this.transport=options.fetch??globalThis.fetch.bind(globalThis);
    this.clientId=options.clientId??globalThis.crypto.randomUUID();
  }
  /** A solve: the trajectory with its mean (by default), the mean alone (`meanOnly`), or the
   * trajectory alone (`includeMean` false, its mean already at hand). `onProgress` takes each checkpoint, `onStage`
   * each stage of a motion solve's pipeline. */
  solve(scene:Scene,settings:DynamicsSettings,control:{meanOnly?:boolean;includeMean?:boolean;onProgress?:(value:DynamicsResult)=>void;onStage?:(stage:SolveStage)=>void}={}):Promise<DynamicsResult>{
    if(this.disposed)return Promise.reject(new DOMException('Disposed.','AbortError'));
    if(control.meanOnly&&control.includeMean===false)return Promise.reject(new Error('A mean-only solve asks for its mean.'));
    this.abortCurrent('Superseded.');
    const id=++this.sequence;
    return new Promise((resolve,reject)=>{
      const job:Job={id,attempt:0,scene:structuredClone(scene),settings:structuredClone(settings),meanOnly:control.meanOnly??false,includeMean:control.includeMean??true,
        controller:new AbortController(),resolve,reject,onProgress:control.onProgress,onStage:control.onStage,started:performance.now()};
      this.current=job;void this.run(job);
    });
  }
  /** A scan's points as one batch (the worker's `batch`, main.rs): each the trajectory alone of its scene and
   * settings, with the motion where they have it.
   * `ended` takes each point as it ends -- its result, read as a solve's, or why it has none --, in whatever order
   * the points end; `under` what a point under way sends, as a solve's `onStage` and `onProgress`: each stage of its
   * pipeline and each checkpoint (a checkpoint that cannot be read is that checkpoint lost, never the point). Resolves when every point has ended; rejects when the batch itself fails (the points that have
   * not ended have no outcome) or is cancelled. It takes the place of the solve or batch in hand, as `solve`. */
  solveBatch(points:readonly {scene:Scene;settings:DynamicsSettings}[],
    ended:(point:number,outcome:{result:DynamicsResult}|{problem:string})=>void,
    under:{stage?:(point:number,stage:SolveStage)=>void;checkpoint?:(point:number,result:DynamicsResult)=>void}={}):Promise<void>{
    if(this.disposed)return Promise.reject(new DOMException('Disposed.','AbortError'));
    this.abortCurrent('Superseded.');
    const id=++this.sequence,controller=new AbortController(),jobs=points.map(point=>({scene:structuredClone(point.scene),settings:structuredClone(point.settings),done:false}));
    const run=async():Promise<void>=>{
      const response=await this.transport(this.base+'/api/solve',{method:'POST',signal:controller.signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({modelSchema:FULL_MODEL_SCHEMA,stream:true,request:{clientId:this.clientId,sequence:id},
        batch:jobs.map(job=>({scene:job.scene,options:trajectoryAlone(job.settings)}))})});
      if(!response.ok){const detail=await response.json().catch(()=>({error:''}));throw new Error(detail.error||`Local solver: ${response.status}`);}
      if(!response.body)throw new Error('求解流为空。');
      const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',final=false;
      const consume=(line:string)=>{if(!line.trim())return;const event=JSON.parse(line),data=event.data;
        if(event.type==='error')throw new Error(data?.error??'时间演化失败。');
        if(final)throw new Error('求解流包含多余结果。');
        if(data?.request?.clientId!==this.clientId||data.request.sequence!==id)throw new Error('求解响应与当前请求不匹配。');
        if(event.type==='result'){final=true;return;}
        // A point's stages and checkpoints say the batch is alive (the transports' deadlines) and where the point stands.
        if(event.type==='stage'||event.type==='checkpoint'){
          const job=jobs[data.point];if(!job)throw new Error('求解进度与当前请求不匹配。');
          if(job.done)return;
          if(event.type==='stage'){let stage:SolveStage;try{stage=readStage(data.stage);}catch{throw new Error('求解进度无效。');}under.stage?.(data.point,stage);return;}
          if(!under.checkpoint)return;
          try{under.checkpoint(data.point,normalizeDynamicsResult(data.result,job.scene,resolveInitialState(job.settings),job.settings.meanHorizonUs,motionRequest(job.settings)));}catch{/* that checkpoint alone */}
          return;
        }
        if(event.type!=='point')throw new Error('未知求解进度。');
        const job=jobs[data.point];if(!job||job.done)throw new Error('求解响应与当前请求不匹配。');
        job.done=true;
        if(data.error!==undefined){ended(data.point,{problem:String(data.error)});return;}
        let result:DynamicsResult;
        try{
          const value=data.result;
          if(value?.progress!==undefined||value?.service?.protocol!==HTTP_PROTOCOL||value.service?.nativeProtocol!==NATIVE_PROTOCOL||!value.service?.capabilities?.includes(FULL_MODEL_SCHEMA))throw new Error('本机求解服务版本不兼容：需要 rb87-full/2 模型，旧模型结果未显示。');
          result=normalizeDynamicsResult(value,job.scene,resolveInitialState(job.settings),job.settings.meanHorizonUs,motionRequest(job.settings));
          const trajectory={settings:job.settings,meanOnly:false,includeMean:false};this.checkMean(result,trajectory);this.checkSamples(result,trajectory);
        }catch(error){ended(data.point,{problem:error instanceof Error?error.message:String(error)});return;}
        ended(data.point,{result});
      };
      try{while(true){const {done,value}=await reader.read();buffer+=decoder.decode(value,{stream:!done});let end;while((end=buffer.indexOf('\n'))>=0){consume(buffer.slice(0,end));buffer=buffer.slice(end+1);}if(done)break;}if(buffer.trim())consume(buffer);}
      finally{reader.releaseLock();}
      if(!final)throw new Error('求解响应提前结束。');
    };
    return new Promise<void>((resolve,reject)=>{
      const job={controller,reject};this.current=job;
      run().then(()=>{if(this.current===job){this.current=null;resolve();}},error=>{
        if(this.current!==job)return;this.current=null;
        reject(controller.signal.aborted?new DOMException('Cancelled.','AbortError'):new Error(error instanceof TypeError?'本机 Rust 求解服务未连接。请从 http://127.0.0.1:4180 打开工作台。':error instanceof Error?error.message:String(error)));
      });
    });
  }
  /** The tweezer's trap of a scene, before any solve (the worker's `trap`, rust-solver/src/main.rs): the trap light
   * alone, for the reported trap's reference state; ω/2π per lab axis x, y, z (kHz). The request its solve would be (a
   * trajectory alone), on its own lane under its own identity: it never takes a solve's place nor waits behind one.
   * Rejects with the engine's reason where the well holds no atom. */
  async trap(scene:Scene,settings:DynamicsSettings):Promise<[number,number,number]>{
    if(this.disposed)throw new DOMException('Disposed.','AbortError');
    const request={clientId:`${this.clientId}-trap`,sequence:++this.trapSequence};
    const response=await this.transport(this.base+'/api/trap',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({modelSchema:FULL_MODEL_SCHEMA,request,scene,options:trajectoryAlone(settings)})})
      .catch(error=>{throw new Error(error instanceof TypeError?'本机 Rust 求解服务未连接。':message(error));});
    const data=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(data?.error||`Local solver: ${response.status}`);
    const f=data?.trapFrequencyKHz,axes=[f?.x,f?.y,f?.z];
    if(data?.request?.clientId!==request.clientId||data.request.sequence!==request.sequence||!axes.every(v=>typeof v==='number'&&Number.isFinite(v)&&v>0))throw new Error('阱频结果无效。');
    return axes as [number,number,number];
  }
  private async run(job:Job):Promise<void>{
    if(this.current!==job||job.controller.signal.aborted)return;
    job.attempt++;let evidence:unknown;const motion=motionOf(job);
    try{
      const response=await this.transport(this.base+'/api/solve',{method:'POST',signal:job.controller.signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({modelSchema:FULL_MODEL_SCHEMA,stream:!!job.onProgress,request:{clientId:this.clientId,sequence:job.id},scene:job.scene,options:{
        initialStateId:job.settings.initialStateId,initialState:canonicalInitialState(resolveInitialState(job.settings)),durationUs:job.settings.durationUs,samples:job.settings.samples,
        meanHorizonUs:job.settings.meanHorizonUs,
        includeMean:job.includeMean,meanOnly:job.meanOnly,...(motion?{motion}:{}),
      }})}).catch(error=>{if(error instanceof TypeError)throw new RequestFailure('本机 Rust 求解服务连接暂时失败。',0,'network-error',true);throw error;});
      if(!response.ok){const detail=await response.json().catch(()=>({error:''}));evidence=detail;throw new RequestFailure(detail.error||`Local solver: ${response.status}`,response.status,detail.code??'',(response.status===502||response.status===503)&&!/invalid|incompatible|numerical/.test(detail.code??''));}
      const data=await this.readResponse(response,job);if(!data||typeof data!=='object'||Array.isArray(data))throw new Error('求解结果不完整或无效：响应对象。');
      evidence={protocol:data.protocol,modelSchema:data.modelSchema,service:data.service,diagnostics:data.diagnostics,
        means:Array.isArray(data.meanHorizons)?data.meanHorizons.map((e:any)=>({horizonUs:e?.horizonUs,status:e?.status})):undefined};if(data.error)throw new Error(data.error);
      if(this.current!==job||job.controller.signal.aborted)return;
      if(data.progress!==undefined)throw new Error('最终结果带有进度标记。');
      if(data.service?.protocol!==HTTP_PROTOCOL||data.service?.nativeProtocol!==NATIVE_PROTOCOL||
        !Array.isArray(data.service?.capabilities)||!data.service.capabilities.includes(FULL_MODEL_SCHEMA))throw new Error('本机求解服务版本不兼容：需要 rb87-full/2 模型，旧模型结果未显示。');
      if(!data.request||data.request.clientId!==this.clientId||data.request.sequence!==job.id)throw new Error('求解响应与当前请求不匹配。');
      const result=normalizeDynamicsResult(data,job.scene,resolveInitialState(job.settings),job.settings.meanHorizonUs,motion);
      this.checkMean(result,job);this.checkSamples(result,job);
      if(job.includeMean&&!result.mean?.converged)this.recordFailure(job,new Error(result.mean?.reason??'长期布居未解析'),false,evidence);
      this.current=null;this.lastRoundTripMs=performance.now()-job.started;job.resolve(result);
    }catch(error){
      if(this.current!==job)return;
      if(!job.controller.signal.aborted){
        const retry=error instanceof RequestFailure&&error.retryable&&job.attempt<2;
        this.recordFailure(job,error,retry,evidence);
        if(retry){job.id=++this.sequence;job.timer=setTimeout(()=>{job.timer=undefined;void this.run(job);},200);return;}
      }
      this.current=null;
      job.reject(job.controller.signal.aborted?new DOMException('Cancelled.','AbortError'):new Error(error instanceof TypeError?'本机 Rust 求解服务未连接。请从 http://127.0.0.1:4180 打开工作台。':error instanceof Error?error.message:String(error)));
    }
  }
  private async readResponse(response:Response,job:Job):Promise<any>{
    if(!response.headers?.get('Content-Type')?.includes('application/x-ndjson'))return response.json();
    if(!response.body)throw new Error('求解流为空。');
    const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',final:any;
    const consume=(line:string)=>{if(!line.trim())return;const event=JSON.parse(line);
      if(event.type==='error')throw new RequestFailure(event.data?.error??'时间演化失败。',event.status??422,event.data?.code??'numerical-failure',false);
      if(final!==undefined)throw new Error('求解流包含多余结果。');
      if(event.type==='result'){if(event.data?.progress!==undefined)throw new Error('最终结果带有进度标记。');final=event.data;return;}
      // A motion solve's stage: where its pipeline stands, read strictly, for the course alone (solve-progress.ts).
      if(event.type==='stage'){
        if(this.current!==job||job.controller.signal.aborted)return;
        const data=event.data;if(data?.request?.clientId!==this.clientId||data.request.sequence!==job.id)throw new Error('求解进度与当前请求不匹配。');
        let stage:SolveStage;try{stage=readStage(data.stage);}catch{throw new Error('求解进度无效。');}
        job.onStage?.(stage);return;
      }
      if(event.type!=='checkpoint')throw new Error('未知求解进度。');
      if(this.current!==job||job.controller.signal.aborted)return;
      // A checkpoint: the result evaluated so far -- the trajectory on the requested samples (the
      // single t = 0 row of a mean request) with its per-sample errors, and the mean as far as it
      // has come (a full request's none before its mean's first checkpoint).
      const data=event.data;
      if(data?.progress!==true||data.request?.clientId!==this.clientId||data.request.sequence!==job.id||data.service?.protocol!==HTTP_PROTOCOL||data.service?.nativeProtocol!==NATIVE_PROTOCOL||!data.service?.capabilities?.includes(FULL_MODEL_SCHEMA))throw new Error('中间结果与当前请求不匹配。');
      const checkpoint=normalizeDynamicsResult(data,job.scene,resolveInitialState(job.settings),job.settings.meanHorizonUs,motionOf(job));
      this.checkMean(checkpoint,job,true);this.checkSamples(checkpoint,job);
      job.onProgress?.(checkpoint);
    };
    try{while(true){const {done,value}=await reader.read();buffer+=decoder.decode(value,{stream:!done});if(buffer.length>64*1024*1024)throw new Error('求解流超过大小限制。');let end;while((end=buffer.indexOf('\n'))>=0){consume(buffer.slice(0,end));buffer=buffer.slice(end+1);}if(done)break;}if(buffer.trim())consume(buffer);}
    finally{reader.releaseLock();}
    if(final===undefined)throw new Error('求解响应提前结束；已收到的中间结果仍可查看。');return final;
  }
  private recordFailure(job:Job,error:unknown,willRetry:boolean,response:unknown):void{
    try{this.onFailure?.({time:new Date().toISOString(),request:{clientId:this.clientId,sequence:job.id},scene:structuredClone(job.scene),options:{...job.settings,meanOnly:job.meanOnly,includeMean:job.includeMean},attempt:job.attempt,willRetry,error:error instanceof Error?error.message:String(error),...(error instanceof RequestFailure?{status:error.status,code:error.code}:{}),response,page:globalThis.location?.href});}catch{/* Diagnostics cannot block or replace a physics result. */}
  }
  /** The requested time grid: one sample for a mean, else the requested samples up to the duration. */
  private checkSamples(result:DynamicsResult,job:Pick<Job,'settings'|'meanOnly'>):void{
    const expected=job.meanOnly?1:job.settings.samples;
    if(result.timesUs.length!==expected||(!job.meanOnly&&Math.abs(result.timesUs.at(-1)!-job.settings.durationUs)>1e-10*Math.max(1,job.settings.durationUs)))throw new Error('求解响应的采样与请求不匹配。');
  }
  /** The mean asked for (both standard T); none for a trajectory alone. A full request's
   * checkpoint has none until its mean has made its first checkpoint. */
  private checkMean(result:DynamicsResult,job:Pick<Job,'includeMean'|'meanOnly'>,checkpoint=false):void{
    const carried=result.mean.status!=='not-requested',pending=checkpoint&&!carried&&job.includeMean&&!job.meanOnly;
    if(carried!==job.includeMean&&!pending)throw new Error('求解响应的长期布居与本次请求不符。');
  }
  private abortCurrent(reason:string):void{
    const job=this.current;if(!job)return;this.current=null;clearTimeout(job.timer);job.controller.abort();job.reject(new DOMException(reason,'AbortError'));
  }
  cancel():void{++this.sequence;this.abortCurrent('Cancelled.');}
  dispose():void{this.disposed=true;this.cancel();}
}

/** The options of a trajectory alone of these settings, with the motion where they have it: a scan's point's
 * (`solveBatch`) and the trap's (`trap`). */
function trajectoryAlone(settings:DynamicsSettings){
  const motion=motionRequest(settings);
  return {initialStateId:settings.initialStateId,initialState:canonicalInitialState(resolveInitialState(settings)),durationUs:settings.durationUs,samples:settings.samples,
    meanHorizonUs:settings.meanHorizonUs,includeMean:false,meanOnly:false,...(motion?{motion}:{})};
}
const message=(error:unknown)=>error instanceof Error?error.message:String(error);
/** The motion a solve asks for: with motion on, a trajectory alone carries it; a mean -- the levels'
 * p̄(T) -- is the internal state's, the atom at rest at the focus, and carries none. */
function motionOf(job:Pick<Job,'settings'|'includeMean'>):MotionRequest|undefined{return job.includeMean?undefined:motionRequest(job.settings);}
/** Reads the one native result contract (documented in
 * rust-solver/src/adapter.rs) and
 * rejects anything else. `initial` is the requested initial state (an id is a single state),
 * `horizon` the requested time T of the mean (us: 1e5 or 1e6), `motion` the requested motion. */
export function normalizeDynamicsResult(data:any,scene:Scene,initial:string|InitialStateSpec=resolveInitialState(scene.dynamics),horizon:number=scene.dynamics.meanHorizonUs,motion?:MotionRequest):DynamicsResult{
  const invalid=(detail:string):never=>{throw new Error(`求解结果不完整或无效：${detail}；未绘制替代数据。`);};
  const bounded=(value:unknown,limit=Infinity)=>typeof value==='number'&&Number.isFinite(value)&&value>=0&&value<=limit;
  // A probability vector of 32, summing to `mass` (null: its sum checked later).
  const probabilities=(row:unknown,slack:number,mass:number|null=1):row is number[]=>Array.isArray(row)&&row.length===32&&
    row.every(p=>typeof p==='number'&&p>=-slack&&p<=1+slack)&&(mass===null||Math.abs(row.reduce((a:number,b:number)=>a+b,0)-mass)<=5e-6);
  if(!data||typeof data!=='object'||Array.isArray(data))invalid('响应对象');
  if(data.modelSchema!==FULL_MODEL_SCHEMA||data.protocol!==NATIVE_PROTOCOL)invalid('模型版本不兼容，需要 rb87-full/2');
  const states=data.states as Level[],timesUs=data.timesUs as number[],rows=data.populations,d=data.diagnostics;
  if(!Array.isArray(states)||states.length!==32||new Set(states.map(s=>s?.id)).size!==32||states.some(s=>typeof s?.id!=='string'||!['ground','D1','D2'].includes(s.manifold)||!Number.isFinite(s.energyMHz)||!Number.isInteger(s.F)||!Number.isInteger(s.m)||s.m < -s.F||s.m>s.F||!(s.manifold==='D2'?[0,1,2,3]:[1,2]).includes(s.F)||s.id!==`${s.manifold}-${s.F}-${s.m}`))invalid('32 态元数据');
  if(!Array.isArray(timesUs)||timesUs[0]!==0||timesUs.some((t,i)=>!Number.isFinite(t)||(i>0&&t<=timesUs[i-1]!)))invalid('时间采样');
  // Every row is a projected probability vector: no negative or >1 entries.
  // A motion block nobody asked for is refused first (its rows are P, not summing to one where atoms are lost); a
  // motion result's rows sum to the held probability 1 − L, checked once its loss is read (below).
  if(!motion&&data.motion!==undefined)invalid('运动结果');
  if(!Array.isArray(rows)||rows.length!==timesUs.length||!rows.every(row=>probabilities(row,0,motion?null:1)))invalid('布居矩阵');
  if(!d||typeof d!=='object'||!bounded(d.traceError)||!bounded(d.initialStateError,1e-10)||!bounded(d.elapsedMs))invalid('布居数值验证信息');
  // The first row is the requested initial state's diagonal in the returned basis: a mixture
  // as much as a single state. The model's own populations, when sent, must be the same.
  const spec=typeof initial==='string'?{kind:'state' as const,id:initial}:initial;
  let expected:number[]=[];try{expected=initialPopulations(spec,states);}catch{invalid('请求初态');}
  if(data.initialState!==undefined&&JSON.stringify(canonicalInitialState(data.initialState))!==JSON.stringify(canonicalInitialState(spec)))invalid('请求初态');
  if(data.initialPopulations!==undefined&&(!probabilities(data.initialPopulations,0)||data.initialPopulations.some((p:number,i:number)=>Math.abs(p-expected[i]!)>1e-12)))invalid('请求初态');
  const initialError=Math.max(...rows[0].map((p:number,i:number)=>Math.abs(p-expected[i]!)));
  if(initialError>1e-10||initialError>d.initialStateError+64*Number.EPSILON)invalid('布居初态');
  // A finite trajectory (more than one sample) carries its estimated population
  // error; the single t = 0 row of a mean result is the initial state itself.
  // Neither claims a finite-time density.
  if(Object.hasOwn(data,'densityReal')||Object.hasOwn(data,'densityImag'))invalid('布居结果契约');
  let populationAccuracy:PopulationAccuracy|undefined;
  if(timesUs.length>1&&typeof d.method!=='string')invalid('时间演化方法');
  const tolerance=POPULATION_TOLERANCE;
  // A motion result's ledger that flags or hints something may make it partial with every population sample within
  // (its temperature, velocity or push beyond or unread); the ledger itself is read strictly with the motion below.
  const ledger=d.approximations,ledgerSays=!!motion&&!!ledger&&typeof ledger==='object'&&(typeof ledger.flagged==='string'||Array.isArray(ledger.hints)&&ledger.hints.length>0);
  if(timesUs.length>1||data.populationAccuracy!==undefined)try{populationAccuracy=readPopulationAccuracy(data.populationAccuracy,timesUs.length,tolerance,ledgerSays);}catch{invalid('布居精度元数据');}
  if(data.progress!==undefined&&data.progress!==true)invalid('进度标记');
  // A checkpoint may carry its run's estimate of the wall time left (ms, finite, ≥ 0); a final
  // result never does.
  const remaining=d.estimatedRemainingMs;
  if(remaining!==undefined&&data.progress!==true)invalid('最终结果带有剩余时间估计');
  if(remaining!==undefined&&!bounded(remaining))invalid('剩余时间估计');
  // The mean, when one was asked for: both standard T from the one mean run (`meanHorizons`,
  // one entry per T, in any order), each a computed p̄(T) -- with its estimated error and whether
  // that is within ε -- or 'not-converged', nothing usable computed. The run's method and
  // relaxation are both T's; the density checks belong to the requested T, whose mean is `mean`.
  const slowest=typeof d.slowestRelaxationUs==='number'&&Number.isFinite(d.slowestRelaxationUs)&&d.slowestRelaxationUs>0?d.slowestRelaxationUs as number:null;
  const entries=data.meanHorizons;let horizonMeans:MeanResult[]|undefined;
  if(entries!==undefined){
    if(!Array.isArray(entries)||entries.length!==MEAN_HORIZONS_US.length)invalid('长期布居各时刻 T');
    horizonMeans=MEAN_HORIZONS_US.map(T=>{
      const found=(entries as unknown[]).filter((e:any)=>e&&typeof e==='object'&&!Array.isArray(e)&&e.horizonUs===T);
      if(found.length!==1)invalid('长期布居各时刻 T');
      const e=found[0] as any,requested=T===horizon,bad=(what:string):never=>invalid(`${what}（T = ${T} μs）`);
      const status=e.status as MeanStatus;
      if(!MEAN_STATUSES.includes(status)||status==='not-requested'||(e.reason!==undefined&&typeof e.reason!=='string'))bad('长期布居状态');
      const converged=(CONVERGED_MEAN_STATUSES as readonly MeanStatus[]).includes(status),error=e.estimatedError,within=e.withinTolerance;
      // Within ε is its bound within ε; nothing computed is never within.
      if(converged?!bounded(error)||within!==(error<=POPULATION_TOLERANCE):(error!=null&&!bounded(error))||(within!==undefined&&within!==false))bad('长期布居误差估计');
      let populations:Record<string,number>|null=null,density;
      if(converged){
        if(!probabilities(e.populations,5e-6))bad('长期布居矩阵');
        if(requested&&(!bounded(d.meanTraceError,5e-6)||!bounded(d.meanPositivityError,1e-4)||typeof d.meanMethod!=='string'))invalid('长期密度数值验证信息');
        try{density=readMeanDensity(e,32,e.populations);}catch{bad('长期复密度矩阵');}
        if(!density)bad('长期复密度矩阵');
        populations=Object.fromEntries(states.map((state,i)=>[state.id,e.populations[i]!]));
      }else if(e.populations!=null||e.densityReal!=null||e.densityImag!=null)bad('未收敛结果携带长期布居');
      return {converged,status,populations,density,method:converged&&typeof d.meanMethod==='string'?d.meanMethod:undefined,reason:e.reason,
        estimatedError:converged?error as number:null,withinTolerance:converged&&within===true,slowestRelaxationUs:converged?slowest:null,horizonUs:T};
    });
  }
  // The requested T's mean, or none requested.
  const mean:MeanResult=horizonMeans?horizonMeans.find(s=>s.horizonUs===horizon)??invalid('长期布居时刻 T')
    :{converged:false,status:'not-requested',populations:null,estimatedError:null,withinTolerance:false};
  // A motion solve's result carries its motion, and its diagnostics the approximation ledger; any
  // other result no motion.
  let motionResult:MotionResult|undefined;
  if(motion)try{motionResult=readMotionResult(data.motion,d,timesUs);}catch{invalid('运动结果');}
  // A motion result's rows are P, the probability that the atom is held and in each state: with the loss L (丢失) they
  // add up to one.
  const loss=motionResult?.lossProbability;
  if(loss&&!rows.every((row:number[],k:number)=>probabilities(row,0,1-loss[k]!)))invalid('布居矩阵');
  // A motion result's state is read from its structured fields alone (`beyond`, `unread`); the ledger's `flagged` and
  // `hints` are sentences to show, never matched against it.
  // Shown as the engine gives them, a motion result's P too (the engine's ledger books the same numbers).
  const populations=Object.fromEntries(states.map((state,i)=>[state.id,rows.map((row:number[])=>row[i]!)]));
  const active=drivingLasers(scene);
  return {states,timesUs,populations,totalExcited:timesUs.map((_,i)=>states.filter(s=>s.manifold!=='ground').reduce((sum,s)=>sum+populations[s.id]![i]!,0)),
    activeLaserIds:active.map(l=>l.id),mean,...(horizonMeans?{horizonMeans}:{}),
    metrics:{totalMs:d.elapsedMs,...(remaining!==undefined?{estimatedRemainingMs:remaining as number}:{})},validation:{maxTraceError:d.traceError,minPopulation:Math.min(...rows.flat())},
    ...(populationAccuracy?{populationAccuracy,method:d.method}:{}),...(motionResult?{motion:motionResult}:{})};
}
