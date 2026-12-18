// The one scene schema (types.ts Scene, version SCENE_VERSION). A file is validated strictly
// against it: every required field present and in range, no other field. A version 3 file -- its
// tweezer one of its lasers, named by `tweezerId` -- is read as the scene it was (fromVersion3), and so is a
// version 4, 5 or 6 file, which is the current schema without a scan plan (4), without what the 扫描 page shows (4, 5)
// and without the plot kinds chosen; a file of any other version is refused with the reason.
import type {AxisName,Direction,DynamicsSettings,FrequencyDisplayUnit,FrequencyExpr,InitialStateSpec,Laser,LaserFrequencyAnchor,LaserIntensityAnchor,
  LaserReflection,MagneticField,MotionSettings,ReferenceAxis,ReferenceFrequency,ReferenceLevel,ScanAxisDocument,ScanData,ScanDocument,ScanLinkDocument,Scene,Tweezer} from './types.js';
import {DEFAULT_MONITORED_GROUP_IDS,DEFAULT_PLATE_ANGLE_DEG,MAXIMUM_DURATION_US,MAXIMUM_LASERS,MAXIMUM_SAMPLES,MEAN_HORIZONS_US,SCAN_DATA,SCENE_VERSION,defaultTweezer,lights} from './types.js';
import {STARTUP_EXAMPLE,exampleScene} from './examples.js';
import {DERIVED_CURVE_IDS} from './population-selection.js';
import {DURATION_UNITS} from './duration.js';
import {analyze,resolveSceneFrequencies} from './physics.js';
import {DETUNING_UNITS,expressionBase,setFrequencyBase} from './laser-frequency.js';
import {INTENSITY_MODES,INTENSITY_UNITS,POWER_UNITS,WAIST_UNITS,checkNumericalAperture,normalizeLaserIntensity,setLaserIntensityMode} from './laser-intensity.js';
import {TEMPERATURE_UNITS} from './temperature.js';
import {AXIS_NAMES,referenceAxis} from './direction.js';
import {initialPopulations} from './full-master-model.js';
import {scanParameters} from './scan-parameters.js';

type Obj=Record<string,unknown>;
const FREQUENCY_UNITS:readonly string[]=[...DETUNING_UNITS,'nm','μm'];
/** A readout's units: a frequency's, and an energy difference read as a temperature. */
const READOUT_UNITS:readonly string[]=[...FREQUENCY_UNITS,'mK'];

/** Reads one object of the file at `path` ("lasers[1].frequency"): its fields, checked as read. */
class Reader{
  constructor(readonly o:Obj,readonly path:string){}
  static of(value:unknown,path:string,required:readonly string[],optional:readonly string[]=[]):Reader{
    if(!value||typeof value!=='object'||Array.isArray(value))fail(path,'应为对象');
    const o=value as Obj;
    for(const key of required)if(!Object.hasOwn(o,key))fail(path,`缺少 ${key}`);
    for(const key of Object.keys(o))if(!required.includes(key)&&!optional.includes(key))fail(path,`含有未知字段 ${key}`);
    return new Reader(o,path);
  }
  at(key:string):string{return `${this.path}.${key}`;}
  has(key:string):boolean{return Object.hasOwn(this.o,key);}
  number(key:string,min=-Number.MAX_VALUE,max=Number.MAX_VALUE):number{const v=this.o[key];if(typeof v!=='number'||!Number.isFinite(v)||v<min||v>max)fail(this.at(key),`应为 ${min}…${max} 内的数值`);return v as number;}
  integer(key:string,min:number,max:number):number{const v=this.number(key,min,max);if(!Number.isInteger(v))fail(this.at(key),'应为整数');return v;}
  text(key:string,max=64):string{const v=this.o[key];if(typeof v!=='string'||!v.trim()||v.length>max)fail(this.at(key),`应为 1 至 ${max} 个字符的文本`);return v as string;}
  boolean(key:string):boolean{const v=this.o[key];if(typeof v!=='boolean')fail(this.at(key),'应为布尔值');return v as boolean;}
  choice<T>(key:string,choices:readonly T[]):T{const v=this.o[key] as T;if(!choices.includes(v))fail(this.at(key),`应为 ${choices.map(c=>JSON.stringify(c)).join('、')} 之一`);return v;}
  list(key:string,max:number):unknown[]{const v=this.o[key];if(!Array.isArray(v)||v.length>max)fail(this.at(key),`应为至多 ${max} 项的数组`);return v as unknown[];}
}
function fail(path:string,what:string):never{throw new Error(`${path} ${what}`);}

function direction(value:unknown,path:string):Direction{
  const d=Reader.of(value,path,['reference','thetaDeg','phiDeg']),r=Reader.of(d.o.reference,d.at('reference'),['kind'],['axis','id','thetaDeg','phiDeg','thetaResidualDeg','phiResidualDeg']);
  let reference:ReferenceAxis;
  const kind=r.choice('kind',['axis','field','angles'] as const);
  if(kind==='axis'){Reader.of(r.o,r.path,['kind','axis']);reference={kind,axis:r.choice('axis',AXIS_NAMES) as AxisName};}
  else if(kind==='field'){Reader.of(r.o,r.path,['kind','id']);reference={kind,id:r.text('id')};}
  else{
    Reader.of(r.o,r.path,['kind','thetaDeg','phiDeg'],['thetaResidualDeg','phiResidualDeg']);
    reference={kind,thetaDeg:r.number('thetaDeg',0,180),phiDeg:r.number('phiDeg',-180,180),
      ...(r.has('thetaResidualDeg')?{thetaResidualDeg:r.number('thetaResidualDeg')}:{}),...(r.has('phiResidualDeg')?{phiResidualDeg:r.number('phiResidualDeg')}:{})};
  }
  return {reference,thetaDeg:d.number('thetaDeg',0,180),phiDeg:d.number('phiDeg',-180,180)};
}
/** A frequency expression (ui-design.md §1.2) and its unit; that its base exists and no cycle forms is checked once every object is known. */
function frequency(owner:Reader):{frequency:FrequencyExpr;frequencyUnit:FrequencyDisplayUnit}{
  const path=owner.at('frequency'),raw=owner.o.frequency as Obj|undefined;
  if(raw&&typeof raw==='object'&&Object.hasOwn(raw,'wavelengthNm')){
    const f=Reader.of(raw,path,['wavelengthNm']);
    return {frequency:{wavelengthNm:f.number('wavelengthNm',Number.MIN_VALUE)},frequencyUnit:owner.choice('frequencyUnit',['nm','μm'] as const)};
  }
  const f=Reader.of(raw,path,['base','offsetMHz']),b=Reader.of(f.o.base,f.at('base'),['kind'],['id','line','Fg','Fe','fromManifold']),offsetMHz=f.number('offsetMHz',-5e9,5e9);
  const unit=owner.choice('frequencyUnit',DETUNING_UNITS);
  const kind=b.choice('kind',['absolute','transition','laser','reference'] as const);
  if(kind==='absolute'){Reader.of(b.o,b.path,['kind']);return {frequency:{base:{kind},offsetMHz},frequencyUnit:unit};}
  if(kind==='laser'||kind==='reference'){Reader.of(b.o,b.path,['kind','id']);return {frequency:{base:{kind,id:b.text('id')},offsetMHz},frequencyUnit:unit};}
  Reader.of(b.o,b.path,['kind','line','Fg','Fe'],['fromManifold']);
  const fromManifold=b.has('fromManifold')?b.choice('fromManifold',['D1'] as const):undefined;
  return {frequency:{base:{kind,line:b.choice('line',['D1','D2'] as const),Fg:b.choice('Fg',[1,2] as const),Fe:b.integer('Fe',0,3),...(fromManifold?{fromManifold}:{})},offsetMHz},frequencyUnit:unit};
}
function frequencyAnchor(value:unknown,path:string):LaserFrequencyAnchor{
  const a=Reader.of(value,path,['line','offsetMHz','viewKey']);
  return {line:a.choice('line',['D1','D2'] as const),offsetMHz:a.number('offsetMHz'),viewKey:a.text('viewKey',2048)};
}
function intensityAnchor(value:unknown,path:string):LaserIntensityAnchor{
  const a=Reader.of(value,path,['intensityMWcm2','viewKey']);return {intensityMWcm2:a.number('intensityMWcm2',0),viewKey:a.text('viewKey',2048)};
}
const LASER_REQUIRED=['id','name','enabled','line','frequency','frequencyUnit','showLightShift','intensityMode','intensityMWcm2','powerUnit','waistUnit','intensityUnit',
  'direction','polarizationAngleDeg','ellipticityDeg','phaseDeg'];
const LASER_OPTIONAL=['referenceStateId','referenceProcess','frequencyAnchor','intensityAnchor','powerMW','waistUm','numericalAperture','reflection'];
/** A reflection's mirror (reflection.ts); that it reflects a laser of the scene is checked once every laser is known. */
function mirror(value:unknown,path:string):LaserReflection{
  const m=Reader.of(value,path,['of','reflectivity','phaseDeg','quarterWave'],['plateAngleDeg']);
  return {of:m.text('of'),reflectivity:m.number('reflectivity',0,1),phaseDeg:m.number('phaseDeg',-180,180),quarterWave:m.boolean('quarterWave'),
    // A file written before the plate had an angle names none: the default's.
    plateAngleDeg:m.has('plateAngleDeg')?m.number('plateAngleDeg',-90,90):DEFAULT_PLATE_ANGLE_DEG};
}
function laser(value:unknown,path:string,id:(r:Reader)=>string):Laser{
  const l=Reader.of(value,path,LASER_REQUIRED,LASER_OPTIONAL),mode=l.choice('intensityMode',INTENSITY_MODES);
  const result:Laser={id:id(l),name:l.text('name'),enabled:l.boolean('enabled'),line:l.choice('line',['D1','D2'] as const),...frequency(l),
    showLightShift:l.boolean('showLightShift'),intensityMode:mode,intensityMWcm2:l.number('intensityMWcm2',0),
    powerUnit:l.choice('powerUnit',POWER_UNITS),waistUnit:l.choice('waistUnit',WAIST_UNITS),intensityUnit:l.choice('intensityUnit',INTENSITY_UNITS),
    direction:direction(l.o.direction,l.at('direction')),polarizationAngleDeg:l.number('polarizationAngleDeg',-90,90),ellipticityDeg:l.number('ellipticityDeg',-45,45),phaseDeg:l.number('phaseDeg',-180,180)};
  if(l.has('referenceStateId'))result.referenceStateId=l.text('referenceStateId');
  if(l.has('referenceProcess'))result.referenceProcess=l.choice('referenceProcess',['absorption','emission'] as const);
  if(l.has('frequencyAnchor'))result.frequencyAnchor=frequencyAnchor(l.o.frequencyAnchor,l.at('frequencyAnchor'));
  if(l.has('intensityAnchor'))result.intensityAnchor=intensityAnchor(l.o.intensityAnchor,l.at('intensityAnchor'));
  if(l.has('powerMW'))result.powerMW=l.number('powerMW',0);
  if(l.has('waistUm'))result.waistUm=l.number('waistUm',Number.MIN_VALUE);
  if(l.has('numericalAperture')){const na=l.number('numericalAperture');try{result.numericalAperture=checkNumericalAperture(na);}catch(error){fail(l.at('numericalAperture'),(error as Error).message);}}
  if(l.has('reflection'))result.reflection=mirror(l.o.reflection,l.at('reflection'));
  // The mode's own inputs are there.
  if(mode==='power'&&(result.powerMW===undefined||result.waistUm===undefined))fail(path,'功率与束腰方式缺少 powerMW 或 waistUm');
  if(mode==='na'&&(result.powerMW===undefined||result.numericalAperture===undefined))fail(path,'功率与 NA 方式缺少 powerMW 或 numericalAperture');
  return result;
}
function referenceFrequency(value:unknown,path:string,id:(r:Reader)=>string):ReferenceFrequency{
  const r=Reader.of(value,path,['id','name','frequency','frequencyUnit'],['frequencyAnchor']);
  return {id:id(r),name:r.text('name',32),...frequency(r),...(r.has('frequencyAnchor')?{frequencyAnchor:frequencyAnchor(r.o.frequencyAnchor,r.at('frequencyAnchor'))}:{})};
}
function referenceLevel(value:unknown,path:string,id:(r:Reader)=>string):ReferenceLevel{
  const r=Reader.of(value,path,['id','name','anchorId','anchorMode','offsetMHz','offsetUnit'],['photon']);
  const level:ReferenceLevel={id:id(r),name:r.text('name',32),anchorId:r.text('anchorId'),anchorMode:r.choice('anchorMode',['follow','zero-field'] as const),
    offsetMHz:r.number('offsetMHz',-1e12,1e12),offsetUnit:r.choice('offsetUnit',DETUNING_UNITS)};
  if(r.has('photon')){
    const p=Reader.of(r.o.photon,r.at('photon'),['source','direction']),s=Reader.of(p.o.source,p.at('source'),['kind','id']);
    level.photon={source:{kind:s.choice('kind',['laser','reference'] as const),id:s.text('id')},direction:p.choice('direction',['absorb','emit'] as const)};
  }
  return level;
}
/** A mixed initial state (a single state is dynamics.initialStateId alone); ids must be physical model states. */
function initialState(value:unknown,path:string,physical:Set<string>):InitialStateSpec{
  const kind=Reader.of(value,path,['kind'],['manifold','temperatureK','weights']).choice('kind',['unpolarized','thermal','weights'] as const);
  if(kind==='unpolarized')return {kind,manifold:Reader.of(value,path,['kind','manifold']).choice('manifold',['ground','F1','F2'] as const)};
  if(kind==='thermal')return {kind,temperatureK:Reader.of(value,path,['kind','temperatureK']).number('temperatureK',Number.MIN_VALUE)};
  const w=Reader.of(Reader.of(value,path,['kind','weights']).o.weights,`${path}.weights`,[],[...physical]),weights:Record<string,number>={};
  for(const id of Object.keys(w.o))weights[id]=w.number(id,0);
  if(!Object.keys(weights).length||!(Object.values(weights).reduce((a,b)=>a+b,0)>0))fail(w.path,'至少一个态的权重应为正');
  return {kind,weights};
}
/** Motion, on or off: its initial temperature with the unit it is written in. A file from before
 * 2026-12-04 also names the device ("gpu" or "cpu"): read and dropped -- the solve runs on the CPU. */
function motion(value:unknown):MotionSettings{
  const m=Reader.of(value,'dynamics.motion',['enabled','temperatureUK','temperatureUnit'],['device']);
  if(m.o.device!==undefined)m.choice('device',['gpu','cpu'] as const);
  return {enabled:m.boolean('enabled'),temperatureUK:m.number('temperatureUK',Number.MIN_VALUE),temperatureUnit:m.choice('temperatureUnit',TEMPERATURE_UNITS)};
}
/** The tweezer's section: its beam, a laser's fields. */
function tweezer(value:unknown,id:(r:Reader)=>string):Tweezer{
  const t=Reader.of(value,'tweezer',['beam'],[]),beam=laser(t.o.beam,'tweezer.beam',id);
  if(beam.reflection)fail('tweezer.beam','不能是反射光');
  return {beam};
}
/** A version 3 file as the current one. There the tweezer was the laser `tweezerId` named: it leaves the list for the
 * tweezer's section; named a reflection, its source is the beam. The tweezer has no reflection: the beam's is
 * dropped. A file that named none gets the default tweezer, off. */
function fromVersion3(input:Obj):Obj{
  const {tweezerId,...rest}=input,list=input.lasers;
  if(!Array.isArray(list))return {...rest,version:SCENE_VERSION};
  const lasers=list as (Obj|null)[],byId=(id:unknown)=>lasers.find(l=>l&&typeof l==='object'&&l.id===id)??undefined;
  const named=tweezerId===undefined?undefined:byId(tweezerId);
  if(tweezerId!==undefined&&!named)fail('tweezerId','应为场景中一束激光的 ID');
  const of=(named?.reflection as Obj|undefined)?.of,beam=named&&of!==undefined?byId(of):named;
  if(named&&!beam)fail('tweezerId','所指反射光的源不存在');
  if(!beam){
    // Its id is free among the file's objects.
    const used=new Set([input.fields,list,input.referenceFrequencies,input.references].flatMap(objects=>Array.isArray(objects)?objects.map(o=>(o as Obj|null)?.id):[]));
    let id='tweezer';for(let n=2;used.has(id);n++)id=`tweezer-${n}`;
    return {...rest,version:SCENE_VERSION,tweezer:{beam:{...defaultTweezer(),id,enabled:false}}};
  }
  const reflection=lasers.find(l=>l&&typeof l==='object'&&(l.reflection as Obj|undefined)?.of===beam.id);
  return {...rest,version:SCENE_VERSION,lasers:lasers.filter(l=>l!==beam&&l!==reflection),tweezer:{beam}};
}
/** The most axes a scan plan has, the most ports linked to one, and the most values one bank lists. */
const MAXIMUM_SCAN_AXES=8,MAXIMUM_SCAN_VALUES=65536;
/** The scan plan (types.ts ScanDocument): its form, and that every port it steps is one of the scene's knobs, each
 * in a unit of that knob. What its numbers play is the lab's scan authoring's to read (scan.ts). */
function scanPlan(value:unknown,scene:Scene):ScanDocument{
  const knobs=scanParameters(scene),seen=new Set<string>();
  const port=(r:Reader):{port:string;unit:string}=>{
    const name=r.text('port',128),unit=r.o.unit,knob=knobs.find(knob=>knob.port===name);
    if(!knob)fail(r.at('port'),'应为场景的可扫描参数');
    if(seen.has(name))fail(r.at('port'),'重复');seen.add(name);
    if(typeof unit!=='string'||!knob.units.some(([symbol])=>symbol===unit))fail(r.at('unit'),`应为 ${knob.units.map(([symbol])=>JSON.stringify(symbol)).join('、')} 之一`);
    return {port:name,unit:unit as string};
  };
  const words=(r:Reader,key:string):string=>{const v=r.o[key];if(typeof v!=='string'||v.length>MAXIMUM_SCAN_VALUES)fail(r.at(key),'应为文本');return v as string;};
  const numbers=(r:Reader,key:string,most:number):number[]=>r.list(key,most).map((v,i)=>{if(typeof v!=='number'||!Number.isFinite(v))fail(`${r.at(key)}[${i}]`,'应为有限数值');return v as number;});
  const axes=Reader.of(value,'scan',['axes']).list('axes',MAXIMUM_SCAN_AXES).map((entry,i):ScanAxisDocument=>{
    const a=Reader.of(entry,`scan.axes[${i}]`,['port','unit','mode','values','value_text'],['range','coordinate_of','link_enabled','links']);
    const axis:ScanAxisDocument={...port(a),mode:a.choice('mode',['range','values'] as const),values:numbers(a,'values',MAXIMUM_SCAN_VALUES),value_text:words(a,'value_text')};
    if(a.has('range')){const r=Reader.of(a.o.range,a.at('range'),['start','stop','count']);axis.range={start:r.number('start'),stop:r.number('stop'),count:r.integer('count',1,MAXIMUM_SCAN_VALUES)};}
    if(a.has('coordinate_of')&&a.o.coordinate_of!==null)fail(a.at('coordinate_of'),'应为 null');
    if(a.has('link_enabled'))axis.link_enabled=a.boolean('link_enabled');
    if(a.has('links'))axis.links=a.list('links',MAXIMUM_SCAN_AXES).map((link,k):ScanLinkDocument=>{
      const l=Reader.of(link,`${a.at('links')}[${k}]`,['port','unit','mode','formula','values','value_text']);
      return {...port(l),mode:l.choice('mode',['formula'] as const),formula:words(l,'formula'),values:numbers(l,'values',0),value_text:words(l,'value_text')};
    });
    return axis;
  });
  if(!axes.length)fail('scan.axes','至少一个扫描轴（没有扫描的场景不写 scan）');
  return {axes};
}
/** The plot kinds chosen, by panel. Which kinds there are is the plot engine's to say, so a kind is text here. */
function plotKinds(value:unknown):Record<string,string>{
  const path='display.plots';
  if(!value||typeof value!=='object'||Array.isArray(value)||!Object.keys(value).length||Object.keys(value).length>16)fail(path,'应为 1 至 16 项的对象（没有选过画法的场景不写 plots）');
  const kinds=new Reader(value as Obj,path);return Object.fromEntries(Object.keys(kinds.o).map(panel=>[panel,kinds.text(panel)]));
}
const DYNAMICS_REQUIRED=['initialStateId','monitoredStateIds','monitoredGroupIds','durationUs','durationUnit','samples','meanHorizonUs','motion'];

/** A scene file, validated strictly against the current schema; throws why it is not one. */
export function validateScene(input:unknown):Scene {
  try{return readScene(input);}catch(error){throw new Error(`场景文件不符合当前格式（version ${SCENE_VERSION}）：${error instanceof Error?error.message:String(error)}`);}
}
function readScene(input:unknown):Scene {
  // A version 3 to 6 file is read as the scene it was; a file of another version is said to be one, before anything it lacks or has more.
  const version=input&&typeof input==='object'&&!Array.isArray(input)?(input as Obj).version:SCENE_VERSION,migrated=version===3;
  if(version===3||version===4||version===5||version===6){
    // 3 and 4 had no scan plan, 3 to 5 not what the 扫描 page shows, none of them a plot kind; a version 4 to 6 file is otherwise the current schema.
    if(version<5&&Object.hasOwn(input as Obj,'scan'))fail('scan',`version ${version} 的文件没有扫描计划`);
    const display=(input as Obj).display;
    if(version<6&&display&&typeof display==='object'&&Object.hasOwn(display,'scan'))fail('display.scan',`version ${version} 的文件没有扫描页显示的量`);
    if(display&&typeof display==='object'&&Object.hasOwn(display,'plots'))fail('display.plots',`version ${version} 的文件没有图的画法`);
    input=migrated?fromVersion3(input as Obj):{...(input as Obj),version:SCENE_VERSION};
  }
  else if(version!==SCENE_VERSION)fail('version',`为 ${JSON.stringify(version)}，应为 ${SCENE_VERSION}`);
  const s=Reader.of(input,'场景',['version','name','fields','lasers','tweezer','referenceFrequencies','references','marks','dynamics'],['display','scan']);
  const ids=new Set<string>(),id=(r:Reader):string=>{const v=r.text('id');if(!/^[A-Za-z0-9_-]+$/.test(v)||['__proto__','constructor','prototype'].includes(v)||ids.has(v))fail(r.at('id'),'非法或重复');ids.add(v);return v;};
  const fields:MagneticField[]=s.list('fields',8).map((v,i)=>{const f=Reader.of(v,`fields[${i}]`,['id','name','enabled','magnitudeG','direction']);
    return {id:id(f),name:f.text('name'),enabled:f.boolean('enabled'),magnitudeG:f.number('magnitudeG',0,20),direction:direction(f.o.direction,f.at('direction'))};});
  const lasers=s.list('lasers',MAXIMUM_LASERS).map((v,i)=>laser(v,`lasers[${i}]`,id)),trap=tweezer(s.o.tweezer,id),beams=lights({lasers,tweezer:trap});
  const referenceFrequencies=s.list('referenceFrequencies',8).map((v,i)=>referenceFrequency(v,`referenceFrequencies[${i}]`,id));
  const references=s.list('references',12).map((v,i)=>referenceLevel(v,`references[${i}]`,id));
  // A reflection reflects another laser of the list, one that is no reflection and has no other.
  // Its beam, as the file writes it, is derived: it is taken from the source again below.
  for(const [i,l] of lasers.entries()){
    const of=l.reflection?.of;if(of===undefined)continue;
    const source=lasers.find(s=>s.id===of),path=`lasers[${i}].reflection.of`;
    if(!source||source===l)fail(path,'应为场景中另一束激光');
    if(source.reflection)fail(path,'不能是反射光：反射光不再被反射');
    if(lasers.findIndex(s=>s.reflection?.of===of)!==i)fail(path,`「${source.name}」已有反射光`);
  }
  // A reflection has no frequency of its own: what would follow it follows its source.
  const reflections=new Set(beams.filter(l=>l.reflection).map(l=>l.id)),followsReflection=(f:FrequencyExpr)=>'base' in f&&f.base.kind==='laser'&&reflections.has(f.base.id);
  lasers.forEach((l,i)=>{if(followsReflection(l.frequency))fail(`lasers[${i}].frequency.base`,'不能跟随反射光：请跟随它的源');});
  if(followsReflection(trap.beam.frequency))fail('tweezer.beam.frequency.base','不能跟随反射光：请跟随它的源');
  referenceFrequencies.forEach((r,i)=>{if(followsReflection(r.frequency))fail(`referenceFrequencies[${i}].frequency.base`,'不能跟随反射光：请跟随它的源');});
  // Every linked field exists and no link forms a cycle.
  for(const object of [...fields,...beams])try{referenceAxis(fields,object.direction.reference);}catch(error){throw new Error(`「${object.name}」的参考轴无效：${(error as Error).message}`);}
  // monitorMode: a file from before 2026-12-04 names how its curves were chosen (see below).
  const d=Reader.of(s.o.dynamics,'dynamics',DYNAMICS_REQUIRED,['initialState','temperatureUnit','monitorMode']),marks=s.o.marks;
  if(!marks||typeof marks!=='object'||Array.isArray(marks))fail('marks','应为对象');
  const scene:Scene={version:SCENE_VERSION,name:s.text('name',100),fields,lasers,tweezer:trap,referenceFrequencies,references,marks:{},
    dynamics:{initialStateId:d.text('initialStateId'),monitoredStateIds:[],monitoredGroupIds:[],
      durationUs:d.number('durationUs',Number.MIN_VALUE,MAXIMUM_DURATION_US),durationUnit:d.choice('durationUnit',DURATION_UNITS),samples:d.integer('samples',2,MAXIMUM_SAMPLES),
      meanHorizonUs:d.choice('meanHorizonUs',MEAN_HORIZONS_US),motion:motion(d.o.motion)}};
  if(s.has('display')){
    const display=Reader.of(s.o.display,'display',['readouts'],['scan','plots']),readouts=display.o.readouts;
    if(!readouts||typeof readouts!=='object'||Array.isArray(readouts)||Object.keys(readouts).length>16)fail('display.readouts','应为至多 16 项的对象');
    scene.display={readouts:Object.fromEntries(Object.entries(readouts as Obj).map(([key,v])=>{
      if(key.length>64)fail('display.readouts','键过长');const pref=Reader.of(v,`display.readouts.${key}`,[],['unit','base']);
      return [key,{...(pref.has('unit')?{unit:pref.choice('unit',READOUT_UNITS)}:{}),...(pref.has('base')?{base:pref.text('base',128)}:{})}];})),
      // The total temperature is what the page shows when the file says nothing: never written.
      ...(display.has('scan')?{scan:display.choice('scan',SCAN_DATA.filter((data):data is Exclude<ScanData,'temperature'>=>data!=='temperature'))}:{}),
      ...(display.has('plots')?{plots:plotKinds(display.o.plots)}:{})};
  }
  // Every base exists, no frequency follows itself, every frequency is positive; then each intensity.
  resolveSceneFrequencies(scene);
  for(const l of beams)try{normalizeLaserIntensity(l);}catch(error){fail(`「${l.name}」`,(error as Error).message);}
  // The tweezer's beam is a focused beam at a wavelength (or an absolute frequency) of its own. A version 3 file's
  // tweezer was any laser: the same frequency and the same local intensity, written so.
  if(migrated){
    if(expressionBase(trap.beam.frequency).kind!=='absolute')setFrequencyBase(scene,trap.beam,{kind:'absolute'});
    if(trap.beam.intensityMode==='intensity'){setLaserIntensityMode(trap.beam,'power');resolveSceneFrequencies(scene);}
  }
  if(expressionBase(trap.beam.frequency).kind!=='absolute')fail('tweezer.beam.frequency','应为波长或绝对光频');
  if(trap.beam.intensityMode==='intensity')fail('tweezer.beam.intensityMode','应为 "power" 或 "na"');
  const analysis=analyze(scene),levels=[...analysis.ground,...analysis.D1,...analysis.D2],physical=new Set(levels.map(level=>level.id));
  for(const [key,v] of Object.entries(marks as Obj)){if(!physical.has(key)||typeof v!=='string'||v.length>32)fail(`marks.${key}`,'应为真实态的至多 32 个字符的标记');scene.marks[key]=v;}
  for(const [i,r] of references.entries()){
    if(!physical.has(r.anchorId))fail(`references[${i}].anchorId`,'应为真实态');
    if(physical.has(r.id))fail(`references[${i}].id`,'不能使用真实态 ID');
    if(r.photon&&!(r.photon.source.kind==='laser'?beams:referenceFrequencies).some(o=>o.id===r.photon!.source.id))fail(`references[${i}].photon`,'链接的频率不存在');
  }
  for(const l of beams)if(l.referenceStateId!==undefined&&!physical.has(l.referenceStateId)&&!references.some(r=>r.id===l.referenceStateId))fail(`「${l.name}」的 referenceStateId`,'参考态不存在');
  const dynamics=scene.dynamics as DynamicsSettings;
  if(!physical.has(dynamics.initialStateId))fail('dynamics.initialStateId','应为真实态');
  const monitored=d.list('monitoredStateIds',32);
  if(new Set(monitored).size!==monitored.length||monitored.some(v=>typeof v!=='string'||!physical.has(v)))fail('dynamics.monitoredStateIds','应为不重复的真实态');
  dynamics.monitoredStateIds=[...monitored] as string[];
  const groups=d.list('monitoredGroupIds',DERIVED_CURVE_IDS.length);
  if(new Set(groups).size!==groups.length||groups.some(v=>!DERIVED_CURVE_IDS.includes(v as string)))fail('dynamics.monitoredGroupIds','应为不重复的 F 布居分组或“丢失”');
  dynamics.monitoredGroupIds=[...groups] as string[];
  // A file from before 2026-12-04 whose curves the app chose ("auto": its lists are the app's last choice, not
  // the operator's) opens with the curves the app starts with now; "manual" keeps the operator's lists.
  if(d.has('monitorMode')&&d.choice('monitorMode',['auto','manual'] as const)==='auto'){dynamics.monitoredStateIds=[];dynamics.monitoredGroupIds=[...DEFAULT_MONITORED_GROUP_IDS];}
  if(d.has('initialState')){
    const spec=initialState(d.o.initialState,'dynamics.initialState',physical);
    try{initialPopulations(spec,levels);}catch(error){fail('dynamics.initialState',(error as Error).message);}
    dynamics.initialState=spec;
  }
  // A thermal initial state has its temperature's unit, and only it has one.
  if((dynamics.initialState?.kind==='thermal')!==d.has('temperatureUnit'))fail('dynamics.temperatureUnit',dynamics.initialState?.kind==='thermal'?'热分布初态缺少温度单位':'只用于热分布初态');
  if(d.has('temperatureUnit'))dynamics.temperatureUnit=d.choice('temperatureUnit',TEMPERATURE_UNITS);
  if(s.has('scan'))scene.scan=scanPlan(s.o.scan,scene);
  return scene;
}

/** The scene the app starts with: always the default, the example STARTUP_EXAMPLE (examples.ts). Scenes are
 * loaded only by the operator (导入、示例); scene data an earlier version kept in this browser storage is removed. */
export function startupScene(storage:Pick<Storage,'removeItem'>|undefined,prefix:string):Scene{
  for(const suffix of ['','-unreadable','-baseline','-state-labels'])try{storage?.removeItem(prefix+suffix);}catch{/* storage unavailable */}
  return exampleScene(STARTUP_EXAMPLE);
}
