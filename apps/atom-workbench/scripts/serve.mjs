import {createServer} from 'node:http';
import {failureRecorder} from './solver-failure-log.mjs';
import {createNativeServiceClass} from './native-service-core.mjs';
import {readFile,stat} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {dirname,resolve,extname,sep} from 'node:path';
import {spawn} from 'node:child_process';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {isStage,nativeCapabilities,prepareNativeBatch,prepareNativeSolve,prepareNativeTrap,validateAtomicResult} from './native-protocol.mjs';
import {availableParallelism} from 'node:os';
import {FULL_MODEL_SCHEMA,HTTP_PROTOCOL,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';

const app=resolve(dirname(fileURLToPath(import.meta.url)),'..'),root=resolve(app,'dist');
const defaultFailureRecorder=failureRecorder(resolve(app,'artifacts/diagnostics/solver-failures.json'));
export {HTTP_PROTOCOL,NATIVE_PROTOCOL};
const hash=data=>createHash('sha256').update(data).digest('hex');
const failure=(message,status=503,code='solver-unavailable')=>Object.assign(new Error(message),{status,code});
const setting=(value,fallback,min,max)=>{const result=Number(value??fallback);if(!Number.isFinite(result)||result<min||result>max)throw new Error('Invalid solver service setting.');return result;};

async function fileIdentity(path){const [data,info]=await Promise.all([readFile(path),stat(path)]);return {path,sha256:hash(data),size:info.size,modifiedAt:info.mtime.toISOString()};}
async function buildIdentity(){
  const files=['physics.js','laser-frequency.js','laser-intensity.js','types.js','solver-protocol.js','mean-density.js','spectroscopy.js','spectroscopy-data.js','full-master-model.js','dynamics-cache-key.js','floquet-background.js'];
  const entries=await Promise.all(files.map(async name=>({name,sha256:hash(await readFile(resolve(root,'js/atom-workbench/src',name)))})));
  entries.push({name:'scripts/serve.mjs',sha256:hash(await readFile(fileURLToPath(import.meta.url)))});
  entries.push({name:'scripts/solver-failure-log.mjs',sha256:hash(await readFile(resolve(app,'scripts/solver-failure-log.mjs')))});
  entries.push({name:'scripts/native-protocol.mjs',sha256:hash(await readFile(resolve(app,'scripts/native-protocol.mjs')))});
  entries.push({name:'scripts/native-service-core.mjs',sha256:hash(await readFile(resolve(app,'scripts/native-service-core.mjs')))});
  return {sha256:hash(JSON.stringify(entries)),files:entries,node:process.version};
}

/** One persistent native process per lane. Only one request is ever written
 * ahead of its reply; cancellation kills that exact process, not a process
 * name or a global PID group. Pending work remains in bounded JavaScript data. */
class NativeLane {
  constructor(owner,name){this.owner=owner;this.name=name;this.worker=null;this.active=null;this.queue=[];this.generation=0;this.error='';this.pumpTimer=null;this.idleTimer=null;this.closed=false;}
  snapshot(){const w=this.worker;return {name:this.name,status:this.closed?'closed':w?.retiring?'restarting':this.active?'busy':w?.ready?'ready':w?'starting':'idle',
    pid:w?.child?.pid??null,generation:this.generation,queued:this.queue.length,active:this.active?.token??null,binary:w?.identity??null,
    nativeProtocol:w?.capabilities?.protocol??null,capabilities:w?.capabilities?.capabilities??[],error:this.error||undefined};}
  enqueue(job){clearTimeout(this.idleTimer);this.idleTimer=null;job.queuedAt=performance.now();this.queue.push(job);this.schedule();}
  schedule(delay=this.owner.restartDebounceMs){
    if(this.closed||this.pumpTimer)return;
    const run=()=>{this.pumpTimer=null;void this.pump();};
    if(delay===0){this.pumpTimer={microtask:true};queueMicrotask(run);}else this.pumpTimer=setTimeout(run,delay);
  }
  async start(){
    if(this.closed||this.worker)return;
    const w={child:null,ready:false,retiring:false,buffer:'',generation:++this.generation,identity:null,capabilities:null,startTimer:null,killTimer:null,exit:null};
    this.worker=w;
    try{
      w.identity=await fileIdentity(this.owner.executable);
      if(this.closed||w.retiring||this.worker!==w){this.worker=null;return;}
      const child=spawn(this.owner.executable,[],{cwd:app,windowsHide:true,stdio:['pipe','pipe','pipe']});
      w.child=child;w.exit=new Promise(accept=>child.once('close',accept));
      child.stdout.setEncoding('utf8');child.stderr.setEncoding('utf8');
      child.stdout.on('data',data=>this.receive(w,data));
      child.stderr.on('data',data=>{this.error=String(data).trim().slice(-2000);});
      child.stdin.on('error',error=>this.failWorker(w,error));
      child.on('error',error=>this.failWorker(w,error));
      child.once('close',()=>{
        clearTimeout(w.startTimer);clearTimeout(w.killTimer);if(this.worker!==w)return;
        this.worker=null;
        if(!w.retiring){const error=failure('Rust 后端退出。'+(this.error||''));if(this.active){const active=this.active;this.active=null;this.owner.finish(active,error);}this.rejectQueue(error);}
        if(this.queue.length&&!this.closed)this.schedule();
      });
      w.startTimer=setTimeout(()=>this.failWorker(w,failure('Rust worker startup timed out.')),this.owner.startupTimeoutMs);
      child.stdin.write(JSON.stringify({op:'capabilities',id:0})+'\n');
    }catch(error){this.error=error.message;if(this.worker===w)this.worker=null;this.rejectQueue(failure('Rust 后端无法启动：'+error.message));}
  }
  receive(w,data){
    if(this.worker!==w||w.retiring)return;
    w.buffer+=data;
    if(w.buffer.length>64*1024*1024){this.failWorker(w,failure('Native response exceeded 64 MiB.',502,'invalid-native-response'));return;}
    for(let end;(end=w.buffer.indexOf('\n'))>=0;){
      const line=w.buffer.slice(0,end);w.buffer=w.buffer.slice(end+1);if(!line.trim())continue;
      let message;try{message=JSON.parse(line);}catch{this.failWorker(w,failure('Invalid native JSON response.',502,'invalid-native-response'));return;}
      if(!w.ready){
        if(!w.capabilities){
          try{w.capabilities=nativeCapabilities(message);}catch(error){this.failWorker(w,failure(error.message,503,'incompatible-native-protocol'));return;}
          // Capability negotiation comes first. The warmup operation then
          // checks the numerical runtime.
          w.child.stdin.write(JSON.stringify({id:-1,op:'warmup'})+'\n');
          continue;
        }
        if(message.id!==-1||message.error||message.protocol!==NATIVE_PROTOCOL||message.ready!==true){
          this.failWorker(w,failure('Native numerical startup check failed: '+(message.error??'invalid warmup response'),503,'invalid-native-startup'));return;
        }
        // Pair the handshake with the executable that was actually opened.
        // If a build replaced the path during startup, do not mislabel its PID.
        void fileIdentity(this.owner.executable).then(identity=>{
          if(this.worker!==w||w.retiring)return;
          if(identity.sha256!==w.identity.sha256){this.failWorker(w,failure('Native executable changed during worker startup.'));return;}
          clearTimeout(w.startTimer);w.ready=true;this.error='';this.owner.verified=true;this.schedule(0);
        }).catch(error=>this.failWorker(w,error));continue;
      }
      const job=this.active;
      if(!job||message.id!==job.nativeId){this.failWorker(w,failure('Native response identity mismatch.',502,'invalid-native-response'));return;}
      if(message.progress!==undefined){
        try{
          // A motion solve's stage (adapter.rs `stage`): passed on as it came, read by the client.
          if(message.progress==='stage'&&job.onStage){if(!isStage(message.stage))throw Error('Invalid native stage message.');job.onStage(message.stage,message.point);continue;}
          // A batch's point as it ended (main.rs `batch`): its result, read as a solve's, or why it has none.
          if(message.progress==='point'&&job.onPoint){
            const request=job.payload.points[message.point];if(!request)throw Error('Invalid native batch point.');
            if(message.error!==undefined){job.onPoint(message.point,{error:String(message.error)});continue;}
            validateAtomicResult(message.result,request);
            job.onPoint(message.point,{result:{...message.result,service:{protocol:HTTP_PROTOCOL,nativeProtocol:w.capabilities.protocol,capabilities:w.capabilities.capabilities,lane:this.name,generation:w.generation,binarySha256:w.identity.sha256,buildSha256:this.owner.build.sha256,meanCacheHit:false}}});continue;
          }
          const service={protocol:HTTP_PROTOCOL,nativeProtocol:w.capabilities.protocol,capabilities:w.capabilities.capabilities,lane:this.name,generation:w.generation,binarySha256:w.identity.sha256,buildSha256:this.owner.build.sha256,meanCacheHit:false};
          // One point's checkpoint of a batch (main.rs `batch`: with its `point`): one that cannot be read is that
          // checkpoint lost, never the batch -- the other points run on (src/solver-client.ts `batch`).
          if(message.progress==='checkpoint'&&job.payload.points){
            const asked=job.payload.points[message.point];
            if(asked&&job.onProgress)try{validateAtomicResult(message.result,asked);job.onProgress({...message.result,service},message.point);}catch{/* that checkpoint alone */}
            continue;
          }
          if(message.progress!=='checkpoint'||!job.onProgress)throw Error('Unexpected native progress message.');
          // A solve's checkpoint: read strictly, as its client does (the solve is the one request).
          validateAtomicResult(message.result,job.payload);
          job.onProgress({...message.result,service});
        }catch(error){this.failWorker(w,failure(error.message,502,'invalid-native-response'));return;}
        continue;
      }
      this.active=null;
      if(message.error)this.owner.finish(job,failure(message.error,422,'numerical-failure'));
      else if(!message.result||typeof message.result!=='object')this.owner.finish(job,failure('Missing native result.',502,'invalid-native-response'));
      else if(job.payload.points)this.owner.finish(job,null,{points:message.result.points});
      // The tweezer's trap (main.rs `trap`): passed on as it came, read by the client (solver-client.ts `trap`).
      else if(job.payload.op==='trap')this.owner.finish(job,null,message.result);
      else {
        try{
          const result=message.result;
          validateAtomicResult(result,job.payload);
          this.owner.finish(job,null,{...result,service:{protocol:HTTP_PROTOCOL,nativeProtocol:w.capabilities.protocol,capabilities:w.capabilities.capabilities,lane:this.name,generation:w.generation,binarySha256:w.identity.sha256,buildSha256:this.owner.build.sha256,
            meanCacheHit:false}});
        }catch(error){this.owner.finish(job,failure(error.message,502,'invalid-native-response'));this.retire();}
      }
      this.schedule(0);
    }
  }
  async pump(){
    if(this.closed||this.active||this.worker?.retiring)return;
    this.queue=this.queue.filter(job=>!job.settled);
    if(!this.queue.length){
      if(this.name!=='mean'&&this.worker?.ready&&!this.idleTimer){this.idleTimer=setTimeout(()=>{this.idleTimer=null;if(!this.active&&!this.queue.length)this.retire();},this.owner.workerIdleMs);}
      return;
    }
    if(!this.worker){await this.start();return;}
    if(!this.worker.ready)return;
    const job=this.queue.shift();if(job.settled){this.schedule(0);return;}
    this.active=job;
    job.startedAt=performance.now();job.begin();
    // Each calculation is fresh. An explicitly independent trajectory may
    // have a separate fresh mean child owned by the same HTTP request.
    const options=job.payload.options;
    this.worker.child.stdin.write(JSON.stringify(job.payload.points?{id:job.nativeId,op:'batch',...job.payload,progress:!!job.onStage}:{id:job.nativeId,...job.payload,options,progress:!!job.onProgress})+'\n');
  }
  cancel(job,error){
    this.queue=this.queue.filter(item=>item!==job);
    if(this.active===job){this.active=null;this.retire();}
    this.owner.finish(job,error);this.schedule();
  }
  rejectQueue(error){const jobs=this.queue.splice(0);for(const job of jobs)this.owner.finish(job,error);}
  failWorker(w,error){
    if(this.worker!==w||w.retiring)return;if(!error.status)error=failure('Rust 后端连接失败：'+error.message);this.error=error.message;
    if(this.active){const job=this.active;this.active=null;this.owner.finish(job,error);}
    this.rejectQueue(error);this.retire();
  }
  retire(){
    clearTimeout(this.idleTimer);this.idleTimer=null;
    const w=this.worker;if(!w||w.retiring)return;w.retiring=true;w.ready=false;clearTimeout(w.startTimer);
    if(w.child){w.child.kill();w.killTimer=setTimeout(()=>w.child.kill('SIGKILL'),2000);}
  }
  async close(){
    this.closed=true;clearTimeout(this.pumpTimer);clearTimeout(this.idleTimer);
    const error=failure('Local solver service is shutting down.');
    if(this.active){const job=this.active;this.active=null;this.owner.finish(job,error);}this.rejectQueue(error);
    this.retire();const child=this.worker?.exit;if(child)await child;
  }
}

export const NativeService=createNativeServiceClass(NativeLane);

/** The data plots of a served page: the program's windowless plot service (desktop-native/src/plots.rs, `--plot-service`)
 * on a child's stdin and stdout, and the three routes the page's transport uses (apps/desktop/ui/src/transport.ts, a
 * served page): `events` streams the service's answers, `frame/<panel>` gives a picture it drew, `command` takes one
 * command. `executable` is the program (the built launcher, or a packaged atom_workbench.exe). */
class PlotService {
  constructor(executable){this.executable=executable;this.child=null;this.buffer='';this.listeners=new Set();this.frames=new Map();this.error='';}
  start(){
    if(this.child)return;
    const child=this.child=spawn(this.executable,['--plot-service'],{cwd:app,windowsHide:true,stdio:['pipe','pipe','pipe']});
    child.stdout.setEncoding('utf8');child.stderr.setEncoding('utf8');
    child.stdout.on('data',data=>{this.buffer+=data;for(let end;(end=this.buffer.indexOf('\n'))>=0;){const line=this.buffer.slice(0,end);this.buffer=this.buffer.slice(end+1);if(line.trim())this.receive(JSON.parse(line));}});
    child.stderr.on('data',data=>{this.error=String(data).trim().slice(-2000);});
    const gone=error=>{if(this.child!==child)return;this.child=null;this.tell({type:'error',error:`绘图服务已退出。${error?.message??this.error}`});};
    child.on('error',gone);child.once('close',()=>gone());child.stdin.on('error',gone);
  }
  receive(message){
    if(message.type==='frame'){const {png,...notice}=message;this.frames.set(message.panel,{sequence:message.sequence,png:Buffer.from(png,'base64')});this.tell(notice);}
    else this.tell(message);
  }
  tell(message){for(const listener of this.listeners)listener(message);}
  command(text){this.start();this.child.stdin.write(text.replace(/[\r\n]+/g,' ')+'\n');}
  close(){const child=this.child;this.child=null;child?.stdin.end();child?.kill();}
}
const mime={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json; charset=utf-8','.svg':'image/svg+xml','.woff2':'font/woff2','.woff':'font/woff'};
export async function createAtomServer(options={}){
  const recordFailure=options.failureLogPath===false?async()=>{}:options.failureLogPath?failureRecorder(options.failureLogPath):defaultFailureRecorder;
  const executable=resolve(options.executable??process.env.ZLC_ATOM_SOLVER??resolve(app,'rust-solver/target/x86_64-pc-windows-msvc/release/atom-lindblad.exe'));
  const [build,configuredBinary]=await Promise.all([buildIdentity(),fileIdentity(executable)]);
  buildFullMasterModel(defaultScene()); // Initialize atomic tables before accepting UI requests.
  const service=new NativeService({executable,build,
    solveTimeoutMs:setting(options.solveTimeoutMs??process.env.ZLC_ATOM_SOLVE_TIMEOUT_MS,120000,10,600000),
    startupTimeoutMs:setting(options.startupTimeoutMs??process.env.ZLC_ATOM_STARTUP_TIMEOUT_MS,10000,100,120000),
    workerIdleMs:setting(options.workerIdleMs??process.env.ZLC_ATOM_WORKER_IDLE_MS,60000,20,600000),
    restartDebounceMs:setting(options.restartDebounceMs??process.env.ZLC_ATOM_RESTART_DEBOUNCE_MS,0,0,1000)});
  // The plots need the program built with them; without it the page says so where the plots stand.
  const plotExecutable=options.plotService??process.env.ZLC_ATOM_PLOT_SERVICE,plots=plotExecutable?new PlotService(resolve(plotExecutable)):null;
  let legacySequence=0;
  const server=createServer(async(request,response)=>{
    const origin=request.headers.origin;
    if(origin&&origin!=='null'&&!/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/.test(origin)){response.writeHead(403);response.end('Local application only');return;}
    if(origin){response.setHeader('Access-Control-Allow-Origin',origin);response.setHeader('Vary','Origin');}
    response.setHeader('Cache-Control','no-store');response.setHeader('X-Content-Type-Options','nosniff');
    if(request.method==='OPTIONS'){response.writeHead(204,{'Access-Control-Allow-Methods':'GET,POST,OPTIONS','Access-Control-Allow-Headers':'Content-Type'});response.end();return;}
    let streaming=false;
    const streamEvent=event=>{if(response.destroyed||response.writableEnded)return;if(!response.headersSent)response.writeHead(200,{'Content-Type':'application/x-ndjson; charset=utf-8'});response.write(JSON.stringify(event)+'\n');};
    const send=(code,value)=>{if(response.destroyed||response.writableEnded)return;if(streaming){streamEvent({type:code===200?'result':'error',status:code,data:value});response.end();return;}response.writeHead(code,{'Content-Type':'application/json; charset=utf-8'});response.end(JSON.stringify(value));};
    let pathname;try{pathname=decodeURIComponent(new URL(request.url,'http://localhost').pathname);}catch{send(400,{error:'Invalid URL'});return;}
    if(pathname==='/api/health'){
      const workers=Object.values(service.lanes).map(lane=>lane.snapshot()),ready=!service.closed&&workers.some(lane=>lane.status==='ready'||lane.status==='busy');
      const negotiated=workers.find(worker=>worker.status==='ready'||worker.status==='busy');
      send(ready?200:503,{ready,accepting:!service.closed,engine:'Rust master equation',protocol:HTTP_PROTOCOL,
        nativeProtocol:negotiated?.nativeProtocol??null,capabilities:negotiated?.capabilities??[],requiredNativeProtocol:NATIVE_PROTOCOL,
        modelSchema:FULL_MODEL_SCHEMA,configuredBinary,build,workers,pending:service.current.size,meanCache:{enabled:false,size:0}});return;
    }
    // The tweezer's trap of a scene, before any solve (src/solver-client.ts `trap`), on the trap lane: answered once,
    // nothing recorded.
    if(pathname==='/api/trap'&&request.method==='POST'){
      try{
        if(!request.headers['content-type']?.startsWith('application/json'))throw failure('JSON required',415,'invalid-request');
        const chunks=[];let bytes=0;for await(const part of request){bytes+=part.length;if(bytes>1024*1024)throw failure('Scene exceeds 1 MiB',413,'invalid-scene');chunks.push(part);}
        const payload=JSON.parse(Buffer.concat(chunks).toString('utf8')),token=payload?.request;
        if(!payload?.scene||typeof payload.scene!=='object')throw failure('Scene required',400,'invalid-scene');
        if(!token||typeof token.clientId!=='string'||!/^[-\w]{1,96}$/.test(token.clientId)||!Number.isSafeInteger(token.sequence)||token.sequence<1)throw failure('Invalid request identity',400,'invalid-request');
        const result=await service.submit(prepareNativeTrap(payload),{clientId:token.clientId,sequence:token.sequence}).promise;
        send(200,{request:{clientId:token.clientId,sequence:token.sequence},trapFrequencyKHz:result.trapFrequencyKHz});
      }catch(error){send(error.status??400,{error:error.message,code:error.code??'invalid-request'});}
      return;
    }
    if(pathname==='/api/solve'&&request.method==='POST'){
      if(!request.headers['content-type']?.startsWith('application/json')){send(415,{error:'JSON required'});return;}
      let task,submitted;const disconnected=()=>{if(!response.writableEnded)task?.cancel();};response.once('close',disconnected);
      try{
        // A scene is at most 1 MiB; a batch has at most one point per logical processor of this machine (solver-client.ts solveBatch).
        const chunks=[];let bytes=0;for await(const part of request){bytes+=part.length;if(bytes>1024*1024*availableParallelism())throw failure('Scene exceeds 1 MiB',413,'invalid-scene');chunks.push(part);}
        if(response.destroyed)return;
        const payload=JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if(bytes>1024*1024*(Array.isArray(payload.batch)?payload.batch.length:1))throw failure('Scene exceeds 1 MiB',413,'invalid-scene');
        if(payload.batch===undefined&&!payload.scene)throw failure('Scene required',400,'invalid-scene');
        submitted=payload;
        if(payload.stream!==undefined&&typeof payload.stream!=='boolean')throw failure('Invalid stream option',400,'invalid-options');
        streaming=payload.stream===true;
        let token=payload.request;
        if(token!==undefined&&(!token||typeof token.clientId!=='string'||!/^[-\w]{1,96}$/.test(token.clientId)||!Number.isSafeInteger(token.sequence)||token.sequence<1))throw failure('Invalid request identity',400,'invalid-request');
        token=token?{clientId:token.clientId,sequence:token.sequence}:{clientId:`legacy-${++legacySequence}`,sequence:1};
        // A batch (a scan's points): each point streamed as it ends, in whatever order; then how many there were.
        if(payload.batch!==undefined){
          const batch=prepareNativeBatch(payload);streaming=true;
          for(const refusal of batch.refused)streamEvent({type:'point',data:{request:token,...refusal}});
          task=service.submit(batch.payload,token,(result,point)=>streamEvent({type:'checkpoint',data:batch.progress(point,result,token)}),(stage,point)=>streamEvent({type:'stage',data:{request:token,point:batch.place(point),stage}}),
            (point,outcome)=>streamEvent({type:'point',data:batch.ended(point,outcome,token)}));
          await task.promise;send(200,{request:token,points:payload.batch.length});return;
        }
        const native=prepareNativeSolve(payload),options=native.payload.options;
        task=service.submit(native.payload,token,streaming?result=>streamEvent({type:'checkpoint',data:native.respond(result,token)}):undefined,
          streaming?stage=>streamEvent({type:'stage',data:{request:token,stage}}):undefined);
        const result=await task.promise;
        const mean=result.meanHorizons?.find(entry=>entry.horizonUs===(options.meanHorizonUs??1e6));
        if(options.includeMean&&!mean?.populations)await recordFailure({time:new Date().toISOString(),request:token,scene:payload.scene,options,buildSha256:build.sha256,binarySha256:result.service?.binarySha256??configuredBinary.sha256,status:mean?.status,diagnostics:result.diagnostics}).catch(()=>{});
        send(200,native.respond(result,token));
      }catch(error){const evidence={time:new Date().toISOString(),request:submitted?.request,scene:submitted?.scene,options:submitted?.options,buildSha256:build.sha256,binarySha256:configuredBinary.sha256,error:error.message,code:error.code??'invalid-request',httpStatus:error.status??400};if(submitted?.scene&&error.code!=='superseded')await recordFailure(evidence).catch(()=>{});send(error.status??400,{error:error.message,code:error.code??'invalid-request',service:{buildSha256:build.sha256,binarySha256:configuredBinary.sha256}});}
      finally{response.removeListener('close',disconnected);}return;
    }
    if(plots&&pathname==='/command'&&request.method==='POST'){
      const chunks=[];for await(const part of request)chunks.push(part);
      try{plots.command(Buffer.concat(chunks).toString('utf8'));response.writeHead(204);response.end();}catch(error){send(503,{error:error.message});}
      return;
    }
    if(request.method!=='GET'&&request.method!=='HEAD'){send(405,{error:'Method not allowed'});return;}
    if(plots&&pathname==='/events'){
      response.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8','Connection':'keep-alive'});
      const listener=message=>response.write(`data: ${JSON.stringify(message)}

`);
      plots.listeners.add(listener);response.once('close',()=>plots.listeners.delete(listener));
      listener({type:'hello',token:'served'});return;
    }
    if(plots&&pathname.startsWith('/frame/')){
      const frame=plots.frames.get(pathname.slice('/frame/'.length)),sequence=Number(new URL(request.url,'http://localhost').searchParams.get('sequence'));
      // 410: a newer picture replaced it (its notice is already on its way).
      if(!frame||frame.sequence!==sequence){response.writeHead(frame?410:404);response.end();return;}
      response.writeHead(200,{'Content-Type':'image/png'});response.end(frame.png);return;
    }
    const path=resolve(root,'.'+(pathname==='/'?'/index.html':pathname));
    if(!path.startsWith(root+sep)){send(403,{error:'Forbidden'});return;}
    try{if(!(await stat(path)).isFile())throw new Error('Not a file');let data=await readFile(path);
      // A page served with the plot service says so to its transport (transport.ts `served`).
      if(plots&&path===resolve(root,'index.html'))data=Buffer.from(data.toString('utf8').replace('<html ','<html data-served="1" '));
      response.writeHead(200,{'Content-Type':mime[extname(path)]||'application/octet-stream'});response.end(request.method==='HEAD'?undefined:data);}
    catch{send(404,{error:'Not found'});}
  });
  server.requestTimeout=15000;
  let closing;
  const close=()=>closing??=Promise.all([plots?.close(),service.close(),new Promise(accept=>{server.close(accept);server.closeAllConnections();})]).then(()=>{});
  await Promise.all([service.lanes.mean.start(),service.lanes.trajectory.start()]);
  return {server,service,plots,close};
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const args=process.argv.slice(2),portAt=args.indexOf('--port'),port=Number(portAt>=0?args[portAt+1]:process.env.PORT||4180);
  if(!Number.isInteger(port)||port<1||port>65535)throw new Error('Invalid port.');
  const running=await createAtomServer();
  running.server.on('error',async error=>{console.error(error.message);await running.close();process.exitCode=1;});
  running.server.listen(port,'127.0.0.1',()=>console.log(`Local: http://127.0.0.1:${port}`));
  for(const signal of ['SIGINT','SIGTERM'])process.once(signal,async()=>{await running.close();process.exit(0);});
  process.once('exit',()=>{for(const lane of Object.values(running.service.lanes))lane.worker?.child?.kill();running.plots?.close();});
}
