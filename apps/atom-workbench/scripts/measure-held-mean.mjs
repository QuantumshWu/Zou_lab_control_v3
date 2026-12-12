// Generate requests for the atom held at the focus from the built app. Run from apps/atom-workbench:
//   node scripts/measure-held-mean.mjs --out <scratch-directory> [case ...]
//   node scripts/measure-held-mean.mjs --exe <candidate> [--released <release>] --seconds 120 pgc3d pgc3d_p1k
// Each executable receives one JSONL request per process.
// --worker supports both native and packaged builds. Measurements (JSONL on stdout) include
// process startup through exit. A release comparison only measures agreement.
import {spawn} from 'node:child_process';
import {mkdir,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {exampleScene} from '../dist/js/atom-workbench/src/examples.js';
import {sceneAtPoint} from '../dist/js/atom-workbench/src/scan.js';
import {solveOptions} from '../dist/js/atom-workbench/src/solve-plan.js';
import {canonicalInitialState,MEAN_HORIZONS_US,MEAN_TOLERANCE,resolveInitialState} from '../dist/js/atom-workbench/src/types.js';
import {prepareNativeSolve} from './native-protocol.mjs';

const {values:{out,exe,released,seconds},positionals}=parseArgs({allowPositionals:true,options:{
  out:{type:'string'},exe:{type:'string'},released:{type:'string'},seconds:{type:'string',default:'120'},
}});
if((!out&&!exe)||(released&&!exe))throw Error('Supply --out <directory> to generate requests or --exe <path> to measure them. --released needs --exe.');
if(exe&&!positionals.length)throw Error('Name the cases to measure, e.g. pgc3d pgc3d_m21');
const timeout=Number(seconds)*1000;
if(!(timeout>=1&&timeout<=2147483647))throw Error('Invalid --seconds');

// Vary the source of both cooling beams in MHz, so the phase coordinates, reflections and shifts all follow.
const pgc=exampleScene('pgc3d'),[axis]=pgc.scan.axes;
if(axis.port!=='laser:cool-x:frequency-value'||axis.unit!=='MHz'||axis.mode!=='range')throw Error('3D PGC scan changed');
const cooling=pgc.lasers.find(l=>l.id==='cool-x').frequency.offsetMHz;
const {start,stop,count}=axis.range,step=(stop-start)/(count-1);
const nearest=start+Math.min(count-1,Math.max(0,Math.round((cooling-start)/step)))*step;
const cases=new Map(['pgc1d','mot','probe','pgc3d'].map(key=>[key,()=>exampleScene(key)]));
const at=mhz=>()=>sceneAtPoint(pgc,[axis],[mhz]);
cases.set('pgc3d_m21',at(-21));
for(const kHz of [1,10,100]){
  cases.set(`pgc3d_p${kHz}k`,at(cooling+kHz/1000));
  cases.set(`pgc3d_m${kHz}k`,at(cooling-kHz/1000));
}
cases.set('pgc3d_scan',at(nearest));
cases.set('pgc3dtraj',()=>pgc);
const selected=positionals.length?[...new Set(positionals)]:[...cases.keys()];
for(const key of selected)if(!cases.has(key))throw Error(`Unknown case ${key}. Available: ${[...cases.keys()].join(', ')}`);

function request(key){
  const scene=cases.get(key)(),settings=scene.dynamics;
  const options={initialStateId:settings.initialStateId,initialState:canonicalInitialState(resolveInitialState(settings)),
    durationUs:settings.durationUs,samples:settings.samples,meanHorizonUs:settings.meanHorizonUs,...solveOptions(key==='pgc3dtraj'?'full':'mean')};
  const {payload}=prepareNativeSolve({scene,options});
  return {id:1,...payload,progress:false};
}

// One request, no progress. Wait for close even on timeout so the next measurement runs alone.
let active,interrupted=false;
for(const signal of ['SIGINT','SIGTERM'])process.once(signal,()=>{
  interrupted=true;
  active?.kill();
  process.exitCode=signal==='SIGINT'?130:143;
});
function run(file,line){
  return new Promise(resolveRun=>{
    const path=resolve(file),started=performance.now();
    const child=spawn(path,['--worker'],{windowsHide:true,stdio:['pipe','pipe','inherit']});
    active=child;
    let data='',failure;
    const timer=setTimeout(()=>{failure='timeout';child.kill();},timeout);
    const failed=error=>{failure??=error.message;};
    child.on('error',failed);
    child.stdin.on('error',failed);
    child.stdout.setEncoding('utf8').on('data',part=>{data+=part;}).on('error',failed);
    child.on('close',(code,signal)=>{
      const wallSeconds=(performance.now()-started)/1000;
      clearTimeout(timer);
      active=undefined;
      if(code!==0)failure??=`worker exit ${signal??code}`;
      resolveRun({wallSeconds,failure,data});
    });
    child.stdin.end(line);
  });
}

function readMeans(reply,input,build,reference){
  if(reply.error)throw Error(reply.error);
  const {result}=reply,{states}=input.model,{meanOnly,samples,durationUs}=input.options;
  if(reply.id!==input.id||!Array.isArray(result?.meanHorizons)||result.meanHorizons.length!==MEAN_HORIZONS_US.length)
    throw Error('Invalid held-mean response');
  if(!Array.isArray(result.states)||result.states.length!==states.length||states.some((id,i)=>id!==result.states[i]))
    throw Error('Response states differ from the requested order');
  const times=result.timesUs;
  if(!Array.isArray(times)||times.length!==(meanOnly?1:samples)||times[0]!==0||times.at(-1)!==(meanOnly?0:durationUs)
    ||!Array.isArray(result.populations)||result.populations.length!==times.length)
    throw Error('Response samples differ from the requested time grid');
  return MEAN_HORIZONS_US.map(horizonUs=>{
    const m=result.meanHorizons.find(x=>x.horizonUs===horizonUs);
    if(!Array.isArray(m?.populations)||m.populations.length!==states.length||!m.populations.every(Number.isFinite)
      ||!Number.isFinite(m.estimatedError)||m.estimatedError<0)throw Error(`Invalid mean at ${horizonUs} us`);
    const {populations,estimatedError,withinTolerance}=m;
    // A previous release may use a different target.
    if(typeof withinTolerance!=='boolean'||(build==='candidate'&&withinTolerance!==(estimatedError<=MEAN_TOLERANCE)))
      throw Error(`Inconsistent withinTolerance at ${horizonUs} us`);
    const mean={horizonUs,estimatedError,populations};
    if(reference){
      const old=reference.find(v=>v.horizonUs===horizonUs);
      const differences=populations.map((value,i)=>Math.abs(value-old.populations[i]));
      mean.maxAbsDifference=Math.max(...differences);
      if(mean.maxAbsDifference>0)mean.state=states[differences.indexOf(mean.maxAbsDifference)];
    }
    return mean;
  });
}

async function measure(key,build,file,line,input,reference){
  const {wallSeconds,failure,data}=await run(file,line);
  if(interrupted)return;
  const timing={case:key,build,wallSeconds};
  try{
    if(failure)throw Error(failure);
    const reply=JSON.parse(data),means=readMeans(reply,input,build,reference);
    console.log(JSON.stringify({...timing,method:reply.result.diagnostics?.meanMethod,means}));
    return means;
  }catch(error){
    console.log(JSON.stringify({...timing,error:error.message}));
    process.exitCode=1;
  }
}

if(out)await mkdir(out,{recursive:true});
for(const key of selected){
  if(interrupted)break;
  const input=request(key),line=JSON.stringify(input)+'\n';
  if(out){
    const file=join(out,key+'.jsonl');
    await writeFile(file,line);
    if(!exe)console.log(file);
  }
  if(!exe||interrupted)continue;
  const reference=released?await measure(key,'released',released,line,input):undefined;
  if(!interrupted)await measure(key,'candidate',exe,line,input,reference);
}
