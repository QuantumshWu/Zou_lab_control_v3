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
 * error. A scan's event is one point's, at `origin` ([repeat, point row]). Nothing in it marks a sample short of its
 * target: no accuracy mark is drawn in a plot (the user, 2026-12-10); the words under the plots say it (app.ts). */
export interface PlotEvent {signal:string;ordinal:number;origin?:[number,number];values:(number|null)[];sigma?:(number|null)[]}
/** A signal with the one event a single solve gives it. */
export interface PlotDataset {declaration:PlotSignal;event:PlotEvent}
/** A curve against the Point axis: its name and a value per coordinate. */
export interface PlotCurve {label:string;values:readonly (number|null)[]}

/** What a plot says of each axis to the engine (zlc-plot semantics.rs): the plot kind, and the role an axis has in it. */
export type PlotSemantic=Readonly<Record<string,string>>;
/** The Cell axis every signal's curves are on. A `series` is told apart by its name alone: it is no `site`, whose
 * coordinates are places of a calibrated array (and which the engine would offer to draw as a map of them). */
export const curveAxis=(name:string,labels:string[]):PlotAxis=>({id:'curve',name,role:'series',labels});
const CURVES='fate:cell_data:curve';
/** How a signal is drawn as `kind`, or with none asked for as what its own shape makes it, from its declaration alone.
 *
 * Its axes are the Point axes with more than one value (a scan's: the plan's independent ones, the first outermost) and
 * then its curves, where it has several. Along one Point axis it is a curve, the curves its groups; over two or more an
 * image of the first two -- for several curves a grid of them, an image each. An axis is given its role here and not
 * left to the engine, which would take the last axis for x and average the others.
 *
 * Which kinds there are, and which of them a signal can be drawn as, is the engine's to say (the kind row's choices): a
 * kind that is none of these is asked for by its name and arranged by the engine. An image chosen of data that has two
 * axes no longer (对比时刻 off, a scan of one axis) waits for data that has: meanwhile its shape says. */
export function drawnAs(declaration:PlotSignal,kind?:string):PlotSemantic{
  const points=declaration.scan?declaration.scan.axes.filter(axis=>axis.coordinate_of===undefined).map(axis=>({id:`scan.${axis.identity}`,size:axis.values.length}))
    :declaration.point.map(axis=>({id:axis.id,size:(axis.values??axis.labels)!.length}));
  const along=points.filter(axis=>axis.size>1),drawn=(along.length?along:points.slice(0,1)).map(axis=>`fate:point:${axis.id}`);
  const several=declaration.cell.some(axis=>axis.id==='curve'&&axis.labels!.length>1),axes=several?[...drawn,CURVES]:drawn;
  const [x,y]=axes,facet=axes.at(-1)!,own=drawn.length<2?'curve':several?'facet_grid':'image',asked=kind===undefined||kind==='image'&&!y?own:kind;
  if(asked==='curve')return {kind:asked,[x!]:'x',[several?CURVES:y??CURVES]:'group'};
  if(asked==='image')return {kind:asked,[x!]:'x',[y!]:'y'};
  if(asked==='facet_grid'&&y)return axes.length>2?{kind:asked,cell_kind:'image',[x!]:'x',[y]:'y',[facet]:'facet'}:{kind:asked,cell_kind:'curve',[x!]:'x',[facet]:'facet'};
  return {kind:asked};
}

/** The engine's unit words for the time units shown here (it writes micro with the micro sign). */
const ENGINE_TIME:Readonly<Record<DurationUnit,string>>={ns:'ns','μs':'µs',ms:'ms',s:'s'};
/** The unit a time axis is shown in: the operator's, else the one that fits the span. */
export function timeAxisUnit(timesUs:readonly number[],preferred?:DurationUnit):string{return ENGINE_TIME[timeDisplayUnit(timesUs.at(-1)??0,preferred).name];}

/** Curves against one numeric axis as a Dataset, committed whole as one event: `x` the Point axis, the curves a Cell
 * axis of their names (`curvesAre`: what they are). */
export function single(signal:string,x:PlotAxis,curvesAre:string,value:{name:string;unit?:string},curves:readonly PlotCurve[]):PlotDataset{
  const count=x.values!.length;
  if(curves.some(curve=>curve.values.length!==count))throw new Error(`${signal}: a curve does not match its axis`);
  const values:(number|null)[]=[];
  for(let i=0;i<count;i++)for(const curve of curves)values.push(curve.values[i]??null);
  return {declaration:{signal,storage:'latest',repeat:[],point:[x],cell:[curveAxis(curvesAre,curves.map(curve=>curve.label))],value:{...value,validity:['curve']}},
    event:{signal,ordinal:0,values}};
}
/** The time axis of a result's samples (μs). */
export const timeAxis=(timesUs:readonly number[]):PlotAxis=>({id:'time',name:'t',role:'sample-time',unit:'us',values:[...timesUs]});

/** The populations against time: a curve per chosen state or group, under the name given for it. */
export function populationData(timesUs:readonly number[],populations:Readonly<Record<string,readonly number[]>>,ids:readonly string[],labels:Readonly<Record<string,string>>):PlotDataset{
  return single('atom/populations',timeAxis(timesUs),'state',{name:'Population'},ids.map(id=>({label:labels[id]??id,values:populations[id]!})));
}
/** The temperature on each lab axis and the total temperature. The total's standard error is not a channel of the
 * Dataset: no plot reads it (as error bars its 1001 samples hide the curves); it is said in the accuracy words. */
export function temperatureData(timesUs:readonly number[],motion:MotionResult):PlotDataset{
  return single('atom/temperature',timeAxis(timesUs),'axis',{name:'T',unit:'uK'},[...MOTION_AXES.map((axis,k)=>({label:axis,values:motion.temperatureUK[k]!})),
    {label:'Total',values:motion.temperatureTotalUK}]);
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
