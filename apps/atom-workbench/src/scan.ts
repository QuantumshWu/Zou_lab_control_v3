// A parameter scan (ui-design.md §6.25): the scene's knobs (scan-parameters.ts) stepped through a plan, each
// point one solve of the scene at that point for the END of the evolution alone, its numbers committed as the
// point's events of the scan's Datasets as it finishes. The plan is the lab's: its document is what the lab's scan
// plan editor writes, read by the lab's scan authoring inside the program (desktop-native/src/scan.rs) -- which
// also lists every point -- and the Datasets' axes are the core's scan geometry (plot-data.ts `scan`). Nothing
// here reads a range, a list or a link formula.
import type {DynamicsSettings,ScanAxisDocument,ScanData,ScanDocument,Scene} from './types.js';
import type {DynamicsResult,SolveStage} from './solver-types.js';
import {OCCUPATION_NAME} from './plot-data.js';
import type {MarkRecord,PlotEvent,PlotSignal,ScanPlotAxis} from './plot-data.js';
import {MOTION_AXES} from './motion.js';
import {solveRefusal} from './tweezer.js';
import {resolveSceneFrequencies} from './physics.js';
import {normalizeLaserIntensity} from './laser-intensity.js';
import {lights} from './types.js';
import {LOSS_CURVE,POPULATION_GROUPS} from './population-selection.js';
import {scanParameters,type ScanParameter} from './scan-parameters.js';
import {solverText} from './solver-words.js';
import {shortfalls} from './accuracy.js';

/** The program's reading of a plan (zlc-workbench scan authoring `scan.compile`, and the core plan's rows): the
 * rows and facts the editor shows, the axes as they play -- a linked one names the axis it follows --, the scan's
 * shape, why the plan cannot be read (or empty) and, for one that reads, every point's values in `axes` order. */
export interface ScanPreview {rows:unknown[];axis_facts:unknown[];axes:{port:string;values:number[];unit:string;coordinate_of?:string}[];shape:number[];point_count:number;problem:string;points?:number[][]}

/** Every port the plan steps: its axes' and their links'. */
export function scannedPorts(plan:ScanDocument|undefined):string[]{return (plan?.axes??[]).flatMap(axis=>[axis.port,...(axis.links??[]).map(link=>link.port)]);}
/** The plan without what steps a port the scene no longer offers (its object removed, its mode changed): an axis
 * goes with its links, a link alone. Undefined: nothing is left. */
export function offeredPlan(plan:ScanDocument|undefined,offered:readonly string[]):ScanDocument|undefined{
  const axes=(plan?.axes??[]).filter(axis=>offered.includes(axis.port)).map(axis=>axis.links?{...axis,links:axis.links.filter(link=>offered.includes(link.port))}:axis);
  return axes.length?{axes}:undefined;
}
/** The plan with `port` put on a new innermost axis (`sweep`: its first range, as the lab's editor starts one), or
 * taken off: its axis with its links, or its link alone. */
export function toggledPlan(plan:ScanDocument|undefined,port:string,sweep:()=>Pick<ScanAxisDocument,'unit'|'values'|'range'>):ScanDocument|undefined{
  const axes=plan?.axes??[];
  if(!scannedPorts(plan).includes(port))return {axes:[...axes,{port,...sweep(),mode:'range',value_text:''}]};
  return offeredPlan(plan,scannedPorts(plan).filter(other=>other!==port));
}

/** The curves a scan keeps of the end populations: every F group, 丢失 with motion, and the chosen single states. */
export function scanCurves(settings:DynamicsSettings):string[]{
  return [...POPULATION_GROUPS.map(group=>group.id),...(settings.motion.enabled?[LOSS_CURVE.id]:[]),...settings.monitoredStateIds];
}
/** The signals of a scan: what each point gives. With motion the total temperature with its error, the temperature
 * and n̄ on each lab axis and the photons emitted per atom; always the end populations of `curves` under `labels`. */
export const SCAN_SIGNALS:Readonly<Record<ScanData,string>>={temperature:'scan/temperature',axes:'scan/temperature-axes',occupation:'scan/occupation',photons:'scan/photons',populations:'scan/populations'};
const PHOTON_LINES=['780 nm (D2)','795 nm (D1)','Total'];
export function scanSignals(axes:readonly ScanPlotAxis[],motion:boolean,curves:readonly string[],labels:Readonly<Record<string,string>>):PlotSignal[]{
  // Every signal has its curves as a Cell axis, as a single solve's have (plot-data.ts `single`): one panel placing draws any of them.
  const scan={axes:[...axes]},signal=(name:string,value:{name:string;unit?:string},curveAxis:string,curveLabels:string[]):PlotSignal=>({signal:name,storage:'finite',repeat:[],point:[],
    cell:[{id:'curve',name:curveAxis,role:'site',labels:curveLabels}],value:{...value,validity:['curve']},scan});
  return [...(motion?[signal(SCAN_SIGNALS.temperature,{name:'T',unit:'uK'},'axis',['Total']),signal(SCAN_SIGNALS.axes,{name:'T',unit:'uK'},'axis',[...MOTION_AXES]),
    signal(SCAN_SIGNALS.occupation,{name:OCCUPATION_NAME},'axis',[...MOTION_AXES]),signal(SCAN_SIGNALS.photons,{name:'Photons'},'line',PHOTON_LINES)]:[]),
    signal(SCAN_SIGNALS.populations,{name:'Population'},'state',curves.map(id=>labels[id]??id))];
}
/** The events of the point at row `row` of the plan, the `ended`-th of the scan to end (from 0): the result's last
 * sample; a point with no result (refused, failed) is absent in every signal. The total temperature and every
 * population curve carry their error (`sigma`) as the result gives it (`populationAccuracy.endErrors`): a state's,
 * the loss's, an F group's own -- its sum's account, not its states' added --; none where the result has none. The row is the events' place in the
 * scan (`origin`), the order of ending their ordinal -- the data core takes a signal's events in rising ordinal
 * (zlc-core `OutOfOrder`), and the points of a batch end in whatever order. A point whose result falls short
 * (`pointShortfall`) marks its row in each of its events' records: every plot of the scan shades it. */
export function scanEvents(ended:number,row:number,motion:boolean,curves:readonly string[],result:DynamicsResult|undefined):PlotEvent[]{
  const last=result?result.timesUs.length-1:0,m=result?.motion,at=<T>(series:readonly T[]|undefined):T|null=>series?.[last]??null;
  const short=result&&pointShortfall(result),mark=(on:boolean,kind:'beyond'|'unread')=>on?{[kind]:[[row,row]] as [number,number][]}:{};
  const record:MarkRecord|undefined=short?{sample_marks:{...mark(short.beyond,'beyond'),...mark(short.unread,'unread')}}:undefined;
  const event=(signal:string,values:(number|null)[],sigma?:(number|null)[]):PlotEvent=>({signal,ordinal:ended,origin:[0,row],values,...(sigma?{sigma}:{}),...(record?{record}:{})});
  const photons=m?.photonsPerAtom,d2=at(photons?.D2),d1=at(photons?.D1);
  const population=(id:string):number|null=>{
    if(!result)return null;
    if(id===LOSS_CURVE.id)return at(m?.lossProbability);
    const members=POPULATION_GROUPS.find(group=>group.id===id)?.members??[id];
    return members.reduce((sum,state)=>sum+(result.populations[state]?.[last]??0),0);
  };
  const ends=result?.populationAccuracy?.endErrors,place=new Map(result?.states.map((state,i)=>[state.id,i]));
  const error=(id:string):number|null=>{
    if(!ends)return null;
    if(id===LOSS_CURVE.id)return ends.loss;
    return (POPULATION_GROUPS.some(group=>group.id===id)?ends.groups[id]:ends.states[place.get(id)??-1])??null;
  };
  return [...(motion?[event(SCAN_SIGNALS.temperature,[at(m?.temperatureTotalUK)],[at(m?.temperatureTotalErrorUK)]),
    event(SCAN_SIGNALS.axes,MOTION_AXES.map((_,k)=>at(m?.temperatureUK[k]))),event(SCAN_SIGNALS.occupation,MOTION_AXES.map((_,k)=>at(m?.meanOccupation[k]))),
    event(SCAN_SIGNALS.photons,[d2,d1,d2===null||d1===null?null:d2+d1])]:[]),
    event(SCAN_SIGNALS.populations,curves.map(population),curves.map(error))];
}

/** The scene at one point of a scan: a copy with each axis's value written to its knob (`values` in the plan's
 * `axes` order), its frequencies and intensities resolved. Throws why the point cannot be solved: a value its knob
 * refuses, a scene no frequency resolves in, no tweezer to hold the atom. */
export function sceneAtPoint(scene:Scene,axes:readonly {port:string;unit:string}[],values:readonly number[]):Scene{
  const copy=structuredClone(scene);delete copy.scan;
  axes.forEach((axis,k)=>{
    // The knobs are read again after each write: one may change what another is (a frequency written as a wavelength).
    const knob=scanParameters(copy).find(parameter=>parameter.port===axis.port);
    if(!knob)throw new Error(`${axis.port} 不是场景的可扫描参数`);
    knob.write(values[k]!,axis.unit);
  });
  resolveSceneFrequencies(copy);for(const light of lights(copy))normalizeLaserIntensity(light);
  const refusal=solveRefusal(copy);if(refusal)throw new Error(refusal);
  return copy;
}
/** The settings a point is solved with: the scene's at that point, for the end of the evolution alone -- the two
 * samples the solver's least request has, t = 0 and the end. */
export function endOnly(settings:DynamicsSettings):DynamicsSettings{return {...settings,samples:2};}

/** A scan's plot axes: the plan's as they play, each under its knob's symbols. */
export function scanPlotAxes(preview:ScanPreview,knobs:readonly ScanParameter[]):ScanPlotAxis[]{
  return preview.axes.map(axis=>({port:axis.port,identity:axis.port,label:knobs.find(knob=>knob.port===axis.port)?.name??axis.port,unit:axis.unit,values:axis.values,
    ...(axis.coordinate_of?{coordinate_of:axis.coordinate_of}:{})}));
}

/** One point as it ended: solved, or why not. */
export interface ScanPointOutcome {row:number;values:readonly number[];result?:DynamicsResult;problem?:string}
/** How a point's result falls short at its end (its first sample is the initial state itself), each state apart
 * (accuracy.ts `shortfalls`): a controlled quantity's error beyond its target, and one unread; with why, in the
 * result's own words (the reason every partial result carries, solver-types.ts readPopulationAccuracy). Undefined for
 * a result with neither -- a temperature with nothing to estimate (no atom held at the end) is no shortfall. The scan's
 * page counts such points (scan-section.ts) and its plots shade them (`scanEvents`, their events' record); the data
 * itself is the result's as it is. */
export function pointShortfall(result:DynamicsResult):{beyond:boolean;unread:boolean;why:string}|undefined{
  const {beyond,unread}=shortfalls(result),reason=result.populationAccuracy?.reason;
  return beyond||unread?{beyond,unread,why:reason?solverText(reason):''}:undefined;
}
/** A point as a batch gives it to the solver: its scene and the settings it is solved with. */
export interface ScanBatchPoint {scene:Scene;settings:DynamicsSettings}
/** What a batch's points under way send (solver-client.ts solveBatch `under`), by their place in the batch. */
export interface ScanBatchWatch {stage(point:number,stage:SolveStage):void;checkpoint(point:number,result:DynamicsResult):void}
/** A scan's points under way, by their row of the plan: a point given to the solver (`begun`), then its stages and
 * its checkpoints as a single solve's, until it ends. For the scan's progress alone: nothing of them is drawn. */
export interface ScanWatch {begun?(row:number,values:readonly number[]):void;stage?(row:number,stage:SolveStage):void;checkpoint?(row:number,result:DynamicsResult):void}
/** Runs a scan's points as batches (solver-client.ts solveBatch): at most `most` points a batch, in the plan's
 * order -- the solver has at most one point under way per logical processor, so `most` is their number and a
 * batch holds no point that could only wait --, the batches one after another. `solve` solves a batch's points for
 * their ends and tells each as it ends, in whatever order they end; `done` takes each point as it ends -- a point
 * that is refused or fails is one with its problem, and the scan goes on; where a batch itself fails, each of its
 * points that had not ended is one with that problem. Ends early, between batches or in one, when `stopped` says
 * so (the batch in hand is then the caller's to cancel). */
export async function runScan(scene:Scene,preview:ScanPreview,most:number,solve:(points:ScanBatchPoint[],ended:(point:number,outcome:{result:DynamicsResult}|{problem:string})=>void,under:ScanBatchWatch)=>Promise<void>,
  done:(point:ScanPointOutcome)=>void,stopped:()=>boolean,watch:ScanWatch={}):Promise<void>{
  const points=preview.points??[],why=(error:unknown)=>error instanceof Error?error.message:String(error);
  if(!(Number.isInteger(most)&&most>0))throw new Error('一批的点数应为正整数');
  for(let first=0;first<points.length;first+=most){
    if(stopped())return;
    const rows:number[]=[],batch:ScanBatchPoint[]=[];
    for(let row=first;row<Math.min(first+most,points.length);row++){
      try{const at=sceneAtPoint(scene,preview.axes,points[row]!);rows.push(row);batch.push({scene:at,settings:endOnly(at.dynamics)});}
      catch(error){done({row,values:points[row]!,problem:why(error)});}
    }
    const open=new Set(rows),live=(point:number):number|undefined=>{const row=rows[point];return row!==undefined&&!stopped()&&open.has(row)?row:undefined;};
    for(const row of rows)watch.begun?.(row,points[row]!);
    try{await solve(batch,(point,outcome)=>{const row=rows[point]!;if(stopped()||!open.delete(row))return;done({row,values:points[row]!,...outcome});},
      {stage:(point,stage)=>{const row=live(point);if(row!==undefined)watch.stage?.(row,stage);},checkpoint:(point,result)=>{const row=live(point);if(row!==undefined)watch.checkpoint?.(row,result);}});}
    catch(error){if(stopped())return;for(const row of open)done({row,values:points[row]!,problem:why(error)});}
  }
}
