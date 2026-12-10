// A solve's result as the Datasets its plots are drawn from (ui-design.md §6.16, §6.20): each a signal of the
// lab's data model (crates/zlc-core: Repeat, Point and Cell domains of named axes, float64 values) with its one
// event, as the plot service takes them (crates/zlc-plot host/service.rs `run`). What a plot draws -- axis and
// value names, curve names, units -- is English and symbols, as in the lab's own panels; the page around it is not.
// A name may be mathtext ($\bar{n}$, $v_x$): this program's plots typeset their labels as matplotlib reads text, a
// unit's powers raised (desktop-native plots.rs; zlc-plot labels.rs `read_labels_as_mathtext`).
// The page reads the solver's result once, strictly (solver-types.ts); these are that reading, reshaped, never a
// second one. A time series has the result's actual samples as its Point axis and its curves as a Cell axis; a value
// the result does not have (null) is absent in the Dataset, never a number.
//
// A parameter scan (scan.ts) declares its signals with the plan's axes (`scan`) and `finite` storage, and commits
// one event per finished point at its `origin` (service.rs): nothing here assumes a single solve but `single`,
// which commits a whole result as one event.
import type {DurationUnit} from './types.js';
import type {Distributions,MotionResult} from './solver-types.js';
import {MOTION_AXES} from './motion.js';
import {durationText,timeDisplayUnit} from './duration.js';
import {outsideRuns} from './accuracy.js';

/** An axis: its numeric coordinates, or one word per coordinate. */
export interface PlotAxis {id:string;name:string;role:string;unit?:string;values?:number[];labels?:string[]}
/** An axis of a scan's plan: the knob's port, the name a plot shows for it, its unit, the values it plays and, for
 * one that follows another, that one's port. */
export interface ScanPlotAxis {port:string;identity:string;label:string;unit:string;values:number[];coordinate_of?:string}
/** A signal's declaration: its domains, its value and how the Runtime keeps it. `validity`: the Cell axes a value
 * can be absent along. `scan`: the signal is a scan's -- what is declared is one point's Dataset, and the scan's
 * axes are its plan's (service.rs `scan_plan`). */
export interface PlotSignal {signal:string;storage:'latest'|'finite'|'snapshot';repeat:PlotAxis[];point:PlotAxis[];cell:PlotAxis[];
  value:{name:string;unit?:string;validity?:string[]};scan?:{axes:ScanPlotAxis[]}}
/** One event of a signal: its values in Point-then-Cell order and, where they have one, each value's standard
 * error. A scan's event is one point's, at `origin` ([repeat, point row]). `record`: how the event differs, only
 * when it does (crates/zlc-core record_fields.json). */
export interface PlotEvent {signal:string;ordinal:number;origin?:[number,number];values:(number|null)[];sigma?:(number|null)[];record?:MarkRecord}
/** An event's marked rows of its Point axis (`sample_marks`), as [first, last] runs: those whose estimated error is
 * beyond its target, and those whose error is unread. The plot shades them (zlc-plot `SampleMarks`). */
export interface MarkRecord {sample_marks:{beyond?:[number,number][];unread?:[number,number][]}}
/** A signal with the one event a single solve gives it. */
export interface PlotDataset {declaration:PlotSignal;event:PlotEvent}
/** A curve against the Point axis: its name and a value per coordinate. */
export interface PlotCurve {label:string;values:readonly (number|null)[]}

/** The record of the rows marked beyond their target and unread (a flag per row); none when no row is: a record
 * holds deviations only. */
export function markRecord(beyond:readonly boolean[],unread:readonly boolean[]):MarkRecord|undefined{
  const [over,none]=[outsideRuns(beyond),outsideRuns(unread)];
  return over.length||none.length?{sample_marks:{...(over.length?{beyond:over}:{}),...(none.length?{unread:none}:{})}}:undefined;
}

/** The engine's unit words for the time units shown here (it writes micro with the micro sign). */
const ENGINE_TIME:Readonly<Record<DurationUnit,string>>={ns:'ns','μs':'µs',ms:'ms',s:'s'};
/** The unit a time axis is shown in: the operator's, else the one that fits the span. */
export function timeAxisUnit(timesUs:readonly number[],preferred?:DurationUnit):string{return ENGINE_TIME[timeDisplayUnit(timesUs.at(-1)??0,preferred).name];}

/** Curves against one numeric axis as a Dataset, committed whole as one event: `x` the Point axis, the curves a Cell
 * axis of their names. */
export function single(signal:string,x:PlotAxis,curveAxis:string,value:{name:string;unit?:string},curves:readonly PlotCurve[],record?:MarkRecord):PlotDataset{
  const count=x.values!.length;
  if(curves.some(curve=>curve.values.length!==count))throw new Error(`${signal}: a curve does not match its axis`);
  const values:(number|null)[]=[];
  for(let i=0;i<count;i++)for(const curve of curves)values.push(curve.values[i]??null);
  return {declaration:{signal,storage:'latest',repeat:[],point:[x],cell:[{id:'curve',name:curveAxis,role:'site',labels:curves.map(curve=>curve.label)}],value:{...value,validity:['curve']}},
    event:{signal,ordinal:0,values,...(record?{record}:{})}};
}
/** The time axis of a result's samples (μs). */
export const timeAxis=(timesUs:readonly number[]):PlotAxis=>({id:'time',name:'t',role:'sample-time',unit:'us',values:[...timesUs]});

/** The populations against time: a curve per chosen state or group, under the name given for it; `marks`, the
 * samples whose population error is beyond its target or unread. */
export function populationData(timesUs:readonly number[],populations:Readonly<Record<string,readonly number[]>>,ids:readonly string[],labels:Readonly<Record<string,string>>,marks?:MarkRecord):PlotDataset{
  return single('atom/populations',timeAxis(timesUs),'state',{name:'Population'},ids.map(id=>({label:labels[id]??id,values:populations[id]!})),marks);
}
/** The temperature on each lab axis and the total temperature. The total's standard error is not a channel of the
 * Dataset: no plot reads it (as error bars its 1001 samples hide the curves); its shortfalls are `marks`. */
export function temperatureData(timesUs:readonly number[],motion:MotionResult,marks?:MarkRecord):PlotDataset{
  return single('atom/temperature',timeAxis(timesUs),'axis',{name:'T',unit:'uK'},[...MOTION_AXES.map((axis,k)=>({label:axis,values:motion.temperatureUK[k]!})),
    {label:'Total',values:motion.temperatureTotalUK}],marks);
}
/** The name a plot shows for n̄ (mathtext). */
export const OCCUPATION_NAME='$\\bar{n}$';
/** n̄ on each lab axis. */
export function occupationData(timesUs:readonly number[],motion:MotionResult):PlotDataset{
  return single('atom/occupation',timeAxis(timesUs),'axis',{name:OCCUPATION_NAME},MOTION_AXES.map((axis,k)=>({label:axis,values:motion.meanOccupation[k]!})));
}
/** How the photons read: those emitted between each sample and the one before it, or all emitted since t = 0. */
export type PhotonMode='interval'|'cumulative';
/** The photons per atom on each line and their sum (`photonsPerAtom`, cumulative from t = 0), cumulative or per
 * interval -- a sample's count less the sample before's, none at the first sample (it has none before it) or where
 * either has none. Undefined for a result without photons. */
export function photonData(timesUs:readonly number[],motion:MotionResult,mode:PhotonMode):PlotDataset|undefined{
  const photons=motion.photonsPerAtom;if(!photons)return undefined;
  const sum=photons.D2.map((x,i)=>x===null||photons.D1[i]===null?null:x+photons.D1[i]!);
  const per=(values:readonly (number|null)[])=>mode==='cumulative'?[...values]:values.map((x,i)=>i===0||x===null||values[i-1]===null?null:x-values[i-1]!);
  return single('atom/photons',timeAxis(timesUs),'line',{name:mode==='cumulative'?'Photons (cumulative)':'Photons per interval'},
    [{label:'780 nm (D2)',values:per(photons.D2)},{label:'795 nm (D1)',values:per(photons.D1)},{label:'Total',values:per(sum)}]);
}
/** The distribution kinds: the velocity along an axis (grid in m/s) and the position from the focus (grid in μm). */
export type DistributionKind='momentum'|'position';
/** A result's distributions of a kind along its axis number `axis` (an index into MOTION_AXES). */
export function distributions(motion:MotionResult,kind:DistributionKind,axis:number):Distributions{return (kind==='momentum'?motion.momentum:motion.position)[axis]!;}
/** A grid point's share of the axis: half the way to each neighbour (the whole way at an end). */
function cellWidths(v:readonly number[]):number[]{return v.map((_,i)=>((v[Math.min(i+1,v.length-1)]!-v[Math.max(i-1,0)]!)/(i===0||i===v.length-1?1:2)));}
/** A listed distribution as a density on its grid (per grid unit). */
export function density(d:Distributions,listed:number):number[]{const widths=cellWidths(d.grid);return d.probabilities[listed]!.map((p,i)=>p/widths[i]!);}
/** √⟨x²⟩ of a listed distribution (its grid's unit): for positions, the root-mean-square distance from the focus. */
export function rootMeanSquare(d:Distributions,listed:number):number{return Math.sqrt(d.probabilities[listed]!.reduce((sum,p,i)=>sum+p*d.grid[i]!**2,0));}
/** The signal of a kind's distributions along an axis. */
export const distributionSignal=(kind:DistributionKind,axis:number):string=>`atom/${kind==='momentum'?'velocity':'position'}-${MOTION_AXES[axis]}`;
/** The distributions along one axis at the listed times (indices into the result's listed samples), as densities on
 * the axis's grid, a curve per time named by it. */
export function distributionData(timesUs:readonly number[],motion:MotionResult,kind:DistributionKind,axis:number,listed:readonly number[],timeUnit?:DurationUnit):PlotDataset{
  const d=distributions(motion,kind,axis),name=MOTION_AXES[axis]!,velocity=kind==='momentum';
  const x:PlotAxis={id:velocity?'velocity':'position',name:velocity?`$v_${name}$`:name,role:'coordinate',unit:velocity?'m/s':'um',values:[...d.grid]};
  // A density per unit of the grid: per µm, µm⁻¹, or per m/s, written s·m⁻¹ (the reciprocal of m/s spelled m/s^-1
  // would read m/s⁻¹).
  return single(distributionSignal(kind,axis),x,'time',{name:'Probability density',unit:velocity?'s*m^-1':'um^-1'},
    listed.map(i=>({label:`t = ${durationText(timesUs[d.samples[i]!]!,timeUnit)}`,values:density(d,i)})));
}
