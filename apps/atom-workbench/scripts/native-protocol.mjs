import {FULL_MODEL_SCHEMA,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {DEFAULT_DYNAMICS_SAMPLES} from '../dist/js/atom-workbench/src/types.js';
import {readMotionRequest} from '../dist/js/atom-workbench/src/motion.js';

const requestError=(message,code)=>Object.assign(new Error(message),{status:400,code});

export function nativeCapabilities(message){
  if(message?.id!==0||message.error||message.protocol!==NATIVE_PROTOCOL||!Array.isArray(message.capabilities)||
    message.capabilities.some(value=>typeof value!=='string')||!message.capabilities.includes(FULL_MODEL_SCHEMA)){
    throw new Error(`Rust 求解器不支持 ${FULL_MODEL_SCHEMA} 模型；需要 ${NATIVE_PROTOCOL}。`);
  }
  return {protocol:message.protocol,capabilities:[...new Set(message.capabilities)]};
}

/** The one mapping from an HTTP/IPC solve request (scene + options) to the
 * native payload, and from the native result back to the client response. A
 * request with `options.motion` (3D motion in the scene's tweezer) is a trajectory alone, its
 * model carries the motion block (full-master-model.ts MotionModel); it runs on the CPU, the one
 * device there is. */
export function prepareNativeSolve(input){
  if(input.modelSchema!==undefined&&input.modelSchema!==FULL_MODEL_SCHEMA)throw requestError('Unsupported atomic model schema.','incompatible-model-schema');
  const settings={...input.scene.dynamics,...input.options};
  let motion;
  if(input.options?.motion!==undefined)try{motion=readMotionRequest(input.options.motion);}catch(error){throw requestError(error.message,'invalid-options');}
  const started=performance.now(),model=buildFullMasterModel(input.scene,settings,motion),modelBuildMs=performance.now()-started;
  const options={durationUs:settings.durationUs??5,samples:settings.samples??DEFAULT_DYNAMICS_SAMPLES,
    includeMean:input.options?.includeMean??true,meanOnly:input.options?.meanOnly??false,
    // The time T of the mean the app reads (us: 1e5 or 1e6; the solver's default 1e6 when absent).
    ...(input.options&&Object.hasOwn(input.options,'meanHorizonUs')?{meanHorizonUs:input.options.meanHorizonUs}:{})};
  if(typeof options.meanOnly!=='boolean'||typeof options.includeMean!=='boolean')throw requestError('Invalid solver options','invalid-options');
  if(motion&&(options.meanOnly||options.includeMean))throw requestError('A motion solve is a trajectory alone: meanOnly and includeMean are false','invalid-options');
  const payload={modelSchema:model.modelSchema,options,model:{dimension:model.dimension,states:model.states.map(state=>state.id),
    initialReal:model.initialReal,initialImag:model.initialImag,frequencyCoordinates:model.frequencyCoordinates,motion:model.motion}};
  // The response carries the full level metadata in place of the native state
  // ids, and the requested initial state with its populations (the first row).
  const respond=(result,request)=>({...result,request,states:model.states,initialState:model.initialState,initialPopulations:model.initialPopulations,service:{...result.service,modelBuildMs}});
  return {payload,respond};
}

/** The tweezer's trap of a scene, before any solve (src/solver-client.ts `trap`): the native payload of its solve
 * (prepareNativeSolve) asked for the worker's `trap` operation (main.rs), which the trap lane serves
 * (native-service-core.mjs `submit`). */
export function prepareNativeTrap(input){return {...prepareNativeSolve(input).payload,op:'trap'};}

/** A batch (a scan's points, each a solve's `{scene, options}`) mapped to the worker's `batch` operation: `payload`
 * its points' native payloads (prepareNativeSolve, each point's own); `refused` the points that map to none, with
 * why -- they end at once, the others run; `ended(k, outcome, request)` the stream's `point` event of the payload's
 * k-th point when the worker has ended it (`{result}` or `{error}`), and `place(k)` its place in the batch. */
export function prepareNativeBatch(input){
  if(!Array.isArray(input.batch))throw requestError('A batch lists its points','invalid-request');
  const points=[],refused=[];
  input.batch.forEach((point,place)=>{
    try{
      if(!point?.scene||typeof point.scene!=='object')throw requestError('Scene required','invalid-scene');
      points.push({place,...prepareNativeSolve({modelSchema:input.modelSchema,scene:point.scene,options:point.options})});
    }catch(error){refused.push({point:place,error:error.message,code:error.code??'invalid-request'});}
  });
  return {payload:{modelSchema:FULL_MODEL_SCHEMA,points:points.map(point=>point.payload)},refused,place:k=>points[k].place,
    progress:(k,result,request)=>({request,point:points[k].place,result:points[k].respond(result,request)}),
    ended:(k,outcome,request)=>({request,point:points[k].place,...(outcome.error!==undefined?{error:outcome.error}:{result:points[k].respond(outcome.result,request)})})};
}

export function validateAtomicResult(result,request){
  if(request.modelSchema!==FULL_MODEL_SCHEMA||request.model?.dimension!==32||!Array.isArray(request.model?.motion?.beams))throw new Error('Atomic request is missing required physical model metadata.');
  if(result?.modelSchema!==request.modelSchema||result.protocol!==NATIVE_PROTOCOL)throw new Error('Native atomic response has missing or incompatible model identity.');
}
/** A worker's `stage` progress carries one object (rust-solver/src/adapter.rs `stage`), passed on as it came; the
 * client reads it strictly (src/solver-types.ts `readStage`). */
export function isStage(value){return !!value&&typeof value==='object'&&!Array.isArray(value);}
