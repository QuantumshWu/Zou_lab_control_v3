// Generate requests for the atom held at the focus from the built app. Run from apps/atom-workbench:
//   node scripts/measure-held-mean.mjs --out <scratch-directory> [case ...]
//   node scripts/measure-held-mean.mjs --exe <candidate> [--released <release>] --seconds 120 pgc3d pgc3d_p1k
//   node scripts/measure-held-mean.mjs --exe <candidate> --seconds 600 pgc3d_m21 pgc3d_m21_trajectory pgc3d_m21_full
//   node scripts/measure-held-mean.mjs --exe <candidate> --seconds 120 pgc3d_phase pgc3d_m21_phase
// Request the separate and joint outputs in any order to compare them within each build.
// Each executable receives one JSONL request per process.
// --worker supports both native and packaged builds. Measurements (JSONL on stdout) include
// process startup through exit. A release comparison only measures agreement.
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdir,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {exampleScene} from '../dist/js/atom-workbench/src/examples.js';
import {sceneAtPoint} from '../dist/js/atom-workbench/src/scan.js';
import {solveOptions} from '../dist/js/atom-workbench/src/solve-plan.js';
import {readPopulationAccuracy} from '../dist/js/atom-workbench/src/solver-types.js';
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
const scenes=new Map(['pgc1d','mot','probe','pgc3d'].map(key=>[key,()=>exampleScene(key)]));
const at=mhz=>()=>sceneAtPoint(pgc,[axis],[mhz]);
scenes.set('pgc3d_m21',at(-21));
for(const kHz of [1,10,100]){
  scenes.set(`pgc3d_p${kHz}k`,at(cooling+kHz/1000));
  scenes.set(`pgc3d_m${kHz}k`,at(cooling-kHz/1000));
}
scenes.set('pgc3d_scan',at(nearest));
const cases=new Map([...scenes.keys()].map(scene=>[scene,{scene,kind:'mean'}]));
cases.set('pgc3dtraj',{scene:'pgc3d',kind:'full'});
cases.set('pgc3d_trajectory',{scene:'pgc3d',kind:'trajectory'});
cases.set('pgc3d_m21_trajectory',{scene:'pgc3d_m21',kind:'trajectory'});
for(const scene of ['pgc3d_m21','mot','pgc1d','probe','pgc3d_p1k','pgc3d_p10k','pgc3d_p100k'])
  cases.set(scene+'_full',{scene,kind:'full'});
// Resolve fractional beat phases as well. Keep these grids separate when comparing requests.
for(const [key,durationUs] of [['pgc3d',200],['pgc3d_m21',200],['pgc3d_p1k',120],['pgc3d_p10k',120]]){
  const scene=key+'_phase';
  scenes.set(scene,()=>{
    const source=scenes.get(key)();
    return {...source,dynamics:{...source.dynamics,durationUs,samples:8*durationUs+1}};
  });
  cases.set(scene,{scene,kind:'full'});
}
const selected=positionals.length?[...new Set(positionals)]:[...cases.keys()];
for(const key of selected)if(!cases.has(key))throw Error(`Unknown case ${key}. Available: ${[...cases.keys()].join(', ')}`);

function request(key){
  const spec=cases.get(key),scene=scenes.get(spec.scene)(),settings=scene.dynamics;
  const options={initialStateId:settings.initialStateId,initialState:canonicalInitialState(resolveInitialState(settings)),
    durationUs:settings.durationUs,samples:settings.samples,meanHorizonUs:settings.meanHorizonUs,...solveOptions(spec.kind)};
  const {payload}=prepareNativeSolve({scene,options});
  return {id:1,...payload,progress:false};
}

// Direct integration of the same 32-state model, independent of the harmonic solve. The
// 2026-12-12 check-direct driver used the d03baa921 node, exponential RK4 with the diagonal
// exact, drives and jumps evaluated at each stage. The fine runs omitted coefficients below
// 1e-16 in magnitude. Columns are time in µs and the three populations below, rounded to
// eight decimal places. Step-halving differences measure convergence, not error bounds.
const directStates=['ground-2-2','ground-2-1','ground-1-0'];
const directRows=new Map([
  // Default. h = 1/8192 µs through 10 µs, 1/4096 µs thereafter.
  // Checked against twice each step, max Δ 1.03e-6. Include late times on both sides
  // of the point at which the observed slow mode first passed the defect check.
  ['e9cb3bdd134fc39806e3c704c0a71ef044964039f5a4f04c4a5d86aaec5f2fc8',[
    [1, 0.03037517, 0.13580460, 0.00365570],
    [2, 0.02137299, 0.06589453, 0.00612027],
    [3, 0.27186955, 0.23211395, 0.00944202],
    [4, 0.24646025, 0.22546485, 0.01276197],
    [5, 0.08572021, 0.11711049, 0.01549842],
    [10, 0.17264168, 0.17021637, 0.02896761],
    [80, 0.12776961, 0.14709378, 0.10370616],
    [100, 0.12574732, 0.14565626, 0.10767864],
    [128, 0.11046264, 0.15983741, 0.11028806],
    [129, 0.11735794, 0.15108870, 0.11028458],
    [160, 0.12099691, 0.14658060, 0.11126284],
    [200, 0.11780029, 0.14976931, 0.11168393],
  ]],
  // m21_full-compact.json, −21 MHz. h = 1/8192 µs through 20 µs, 1/4096 µs thereafter.
  // Each segment was checked against twice its step (max Δ across both 1.95e-6).
  ['f8814c0ef36c12b44d2429b172c57e21de123280fd333882f4a8776a5716097a',[
    [1, 0.55819128, 0.28142816, 0.00213096],
    [2, 0.21267572, 0.38495735, 0.00615756],
    [3, 0.18090415, 0.29955178, 0.01081506],
    [4, 0.23138575, 0.21355719, 0.01507212],
    [5, 0.19700822, 0.21927131, 0.01909379],
    [10, 0.09244761, 0.16761028, 0.03770562],
    [15, 0.08351363, 0.18742217, 0.05383878],
    [20, 0.07846635, 0.17927813, 0.06826077],
    [40, 0.07061469, 0.16648369, 0.10743738],
    [60, 0.06823708, 0.16030950, 0.12692354],
    [80, 0.06922394, 0.15681317, 0.13619628],
    [100, 0.07243558, 0.15423764, 0.14054074],
    [128, 0.09937519, 0.14343720, 0.14311891],
    [129, 0.09971263, 0.14418832, 0.14313456],
    [160, 0.08821038, 0.14763430, 0.14397107],
    [200, 0.09788205, 0.14436196, 0.14429865],
  ]],
  // +1 kHz. h = 1/4096 µs through 120 µs. Maximum change on halving h: 2.204e-6.
  ['cc9fde5ba54e6aeff33155dd4c54bb21460c69ff63e310bb34923dd5a2c35bfc',[
    [1, 0.03058509, 0.13673669, 0.00365903],
    [2, 0.02151133, 0.06662185, 0.00613403],
    [5, 0.08746617, 0.12208856, 0.01555182],
    [10, 0.15323525, 0.15942578, 0.02894971],
    [20, 0.14843660, 0.16526124, 0.05165179],
    [40, 0.14321300, 0.15009800, 0.08104044],
    [60, 0.14067524, 0.14151550, 0.09689446],
    [80, 0.13779912, 0.13687399, 0.10545762],
    [100, 0.13378759, 0.13646568, 0.11025218],
    [120, 0.12728723, 0.13855324, 0.11315276],
  ]],
  // +10 kHz. h = 1/4096 µs through 120 µs. Maximum change on halving h: 2.665e-6.
  ['ee8f550f5278aa485100628e12f70d7a730fec744d956dcb2d2f4a4edcf179b8',[
    [1, 0.03257265, 0.14569919, 0.00368976],
    [2, 0.02404223, 0.07531936, 0.00627473],
    [5, 0.12722923, 0.18382850, 0.01600964],
    [10, 0.17715835, 0.17372454, 0.02877502],
    [20, 0.13737914, 0.16939644, 0.05193137],
    [40, 0.09765999, 0.19113311, 0.08190519],
    [60, 0.11892114, 0.15737633, 0.09520498],
    [80, 0.12124726, 0.14960274, 0.10497728],
    [100, 0.12005947, 0.14805503, 0.10772169],
    [120, 0.11173864, 0.15667727, 0.10943487],
  ]],
]);
function compareDirect(input,timesUs,populations){
  // Hash exactly the model serialized for the worker, including the initial state. The
  // trajectory-only and combined requests deliberately differ in their includeMean flag.
  const modelSha256=createHash('sha256').update(JSON.stringify(input.model)).digest('hex');
  const rows=directRows.get(modelSha256);
  if(input.modelSchema!=='rb87-full/2'||!rows)return {unavailable:'No direct reference for this model',modelSha256};
  const indices=new Map(timesUs.map((t,i)=>[t,i]));
  if(rows.some(([t])=>!indices.has(t)))return {unavailable:'No direct reference for this time grid'};
  const columns=directStates.map(id=>input.model.states.indexOf(id));
  const times=rows.map(([t])=>t),expected=rows.map(row=>row.slice(1));
  const actual=times.map(t=>columns.map(i=>populations[indices.get(t)][i]));
  return {samples:times.length,...difference(actual,expected,times,directStates)};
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

function readResult(reply,input,build){
  if(reply.error)throw Error(reply.error);
  const {result}=reply,{states}=input.model,{meanOnly,includeMean,samples,durationUs}=input.options;
  if(reply.id!==input.id||!result)throw Error('Invalid held-atom response');
  if(!Array.isArray(result.states)||result.states.length!==states.length||states.some((id,i)=>id!==result.states[i]))
    throw Error('Response states differ from the requested order');
  const {timesUs,populations}=result;
  if(!Array.isArray(timesUs)||timesUs.length!==(meanOnly?1:samples)||timesUs.some((t,i)=>t!==durationUs*i/(samples-1))
    ||!Array.isArray(populations)||populations.length!==timesUs.length)
    throw Error('Response samples differ from the requested time grid');
  const validRow=(row,slack)=>Array.isArray(row)&&row.length===states.length&&row.every(p=>Number.isFinite(p)&&p>=-slack&&p<=1+slack)
    &&Math.abs(row.reduce((a,b)=>a+b,0)-1)<=5e-6;
  if(!populations.every(row=>validRow(row,0)))throw Error('Invalid trajectory population row');
  let trajectory;
  if(!meanOnly){
    const a=readPopulationAccuracy(result.populationAccuracy,samples);
    trajectory={samples,status:a.status,requestedTolerance:a.requestedTolerance,estimatedMaximumError:a.estimatedMaximumError,
      beyond:a.beyond??[],unread:a.unread,directReference:compareDirect(input,timesUs,populations)};
  }
  if(includeMean?(!Array.isArray(result.meanHorizons)||result.meanHorizons.length!==MEAN_HORIZONS_US.length):result.meanHorizons!==undefined)
    throw Error('Response means differ from the request');
  const means=includeMean?MEAN_HORIZONS_US.map(horizonUs=>{
    const m=result.meanHorizons.find(x=>x.horizonUs===horizonUs);
    if(!validRow(m?.populations,5e-6)||!Number.isFinite(m.estimatedError)||m.estimatedError<0)throw Error(`Invalid mean at ${horizonUs} us`);
    const {populations,estimatedError,withinTolerance}=m;
    // A previous release may use a different target.
    if(typeof withinTolerance!=='boolean'||(build==='candidate'&&withinTolerance!==(estimatedError<=MEAN_TOLERANCE)))
      throw Error(`Inconsistent withinTolerance at ${horizonUs} us`);
    return {horizonUs,estimatedError,populations};
  }):undefined;
  return {trajectory,means,timesUs,populations};
}

// Keep rows in memory only. Both inputs use the same time grid and state order, checked above.
function difference(rows,other,times,states){
  let maxAbsDifference=0,timeUs,state;
  for(let i=0;i<rows.length;i++)for(let j=0;j<states.length;j++){
    const delta=Math.abs(rows[i][j]-other[i][j]);
    if(delta>maxAbsDifference){maxAbsDifference=delta;timeUs=times?.[i];state=states[j];}
  }
  return {maxAbsDifference,timeUs,state};
}
function compare(a,b,states){
  const trajectory=a.trajectory&&b.trajectory?difference(a.populations,b.populations,a.timesUs,states):undefined;
  const means=a.means&&b.means?a.means.map((m,i)=>({horizonUs:m.horizonUs,
    ...difference([m.populations],[b.means[i].populations],undefined,states)})):undefined;
  return {trajectory,means};
}

// Join on scene and executable, not the order in which the cases were named.
const previous=new Map();
function compareRequests(key,build,current,states){
  const {scene,kind}=cases.get(key),group=`${build}/${scene}`;
  if(!previous.has(group))previous.set(group,[]);
  const runs=previous.get(group),pairs=[];
  for(const other of runs)if(kind==='full'||other.kind==='full')
    pairs.push({case:other.key,...compare(current,other.result,states)});
  runs.push({key,kind,result:current});
  return pairs.length?pairs:undefined;
}

async function measure(key,build,file,line,input,reference){
  const {wallSeconds,failure,data}=await run(file,line);
  if(interrupted)return;
  const timing={case:key,build,wallSeconds};
  try{
    if(failure)throw Error(failure);
    const reply=JSON.parse(data),current=readResult(reply,input,build),{states}=input.model;
    const {means,trajectory}=current,diagnostics=reply.result.diagnostics;
    if(reference){
      const delta=compare(current,reference,states);
      if(trajectory)Object.assign(trajectory,delta.trajectory);
      means?.forEach((m,i)=>Object.assign(m,delta.means[i]));
    }
    const comparisons=compareRequests(key,build,current,states);
    console.log(JSON.stringify({...timing,method:diagnostics?.meanMethod??diagnostics?.method,means,trajectory,comparisons}));
    return current;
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
