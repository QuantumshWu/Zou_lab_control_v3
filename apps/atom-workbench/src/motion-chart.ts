// Motion's charts (ui-design.md §6.20): panels against time sharing one time axis -- the
// temperature, a line per lab axis and the total temperature beside them, then, where the result
// carries them, the emitted photons (780 nm, 795 nm and their sum, per interval or cumulative), then
// n̄ -- and a
// distribution along one axis -- of the velocity or of the position, as a density -- at the last
// time and, when asked, at another listed time. Each reads actual samples only. The samples outside
// the method's validated regime (or its approximation ledger) lie on a light grey band: a reference
// only. An error (see `lineReading`) is read in the cursor's readout, never drawn.
import type {DurationUnit,MotionAxis} from './types.js';
import type {Distributions,MotionResult} from './solver-types.js';
import {MOTION_AXES} from './motion.js';
import {durationText,timeDisplayUnit} from './duration.js';
import {formatNumber} from './format.js';
import {referenceBands,sampleMark} from './population-chart.js';

const SVG='http://www.w3.org/2000/svg';
const esc=(value:unknown)=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
const clamp=(n:number,a:number,b:number)=>Math.min(b,Math.max(a,n));
/** The v3 series palette's first two (population-chart.ts): a distribution's last time, then the
 * compared time. */
export const MOTION_INKS=['#517FA6','#B17D4B'] as const;
/** The palette's first three, one per lab axis x, y, z. */
export const AXIS_INKS:Readonly<Record<MotionAxis,string>>={x:'#517FA6',y:'#B17D4B',z:'#568C79'};
/** The total temperature's line: the text's dark ink and wider than an axis's, so it reads apart
 * from the three. */
export const TOTAL_INK='#323130',TOTAL_WIDTH=3;
/** The photons' lines: 780 nm (D2) and 795 nm (D1) in the palette's fourth and fifth (apart from the axes' three);
 * their sum in the total's ink, wider and beneath them: where it equals one of its two (no light on the other line)
 * that one runs along its middle and both are seen. */
export const PHOTON_INKS={D2:'#99719B',D1:'#B36F72'} as const,PHOTON_TOTAL_WIDTH=5;
/** How the photon panel reads: the photons emitted between each sample and the one before it (the default), or all
 * emitted since t = 0. */
export type PhotonMode='interval'|'cumulative';
const GRID='#e1dfdd',INK='#6a6866',LEFT=64,RIGHT=778;

/** A display unit: its name and the factor from the base unit. */
interface Unit {name:string;factor:number}
/** Velocity units (in m/s) and length units (in μm), largest first. */
const VELOCITY_UNITS:readonly (readonly [string,number])[]=[['m/s',1],['cm/s',1e-2],['mm/s',1e-3],['μm/s',1e-6]];
const LENGTH_UNITS:readonly (readonly [string,number])[]=[['μm',1],['nm',1e-3]];
/** The largest of `units` in which `magnitude` (base units) reads at least 1. */
function unitFor(units:readonly (readonly [string,number])[],magnitude:number):Unit{
  const [name,size]=units.find(([,size])=>magnitude>=size)??units.at(-1)!;return {name,factor:1/size};
}
/** The step of 1, 2 or 5 × 10ⁿ that cuts `span` into at most `intervals` parts. */
function niceStep(span:number,intervals:number):number{
  const raw=span/intervals,decade=10**Math.floor(Math.log10(raw));return [1,2,5,10].map(f=>f*decade).find(s=>s>=raw)!;
}
/** Ticks 0, s, 2s … up to the first that reaches `top` (> 0), about `intervals` of them. */
function ticks(top:number,intervals=4):number[]{const step=niceStep(top,intervals);return Array.from({length:Math.ceil(top/step-1e-9)+1},(_,i)=>i*step);}
/** The multiples of a step of 1, 2 or 5 × 10ⁿ within [low, high], about `intervals` of them. */
function ticksWithin(low:number,high:number,intervals:number):number[]{
  const step=niceStep(high-low,intervals),out:number[]=[];for(let k=Math.ceil(low/step-1e-9);k*step<=high*(1+1e-9);k++)out.push(k*step);return out;
}
const digits=(n:number)=>formatNumber(n,{digits:4});

/** A line of a panel: its name, its values (base units), its ink and width; with its error
 * per sample (`error`, base units; null where it has none), read in the cursor's readout as value ± error. `under`:
 * drawn beneath the panel's other lines (a sum that may equal one of its parts, seen around it). */
export interface Line {name:string;values:readonly (number|null)[];ink:string;width?:number;error?:readonly (number|null)[];under?:boolean}
/** A line's runs of samples it has a value at, as [first, last] sample indices: drawn apart, a sample it has none at
 * (a reading the engine could not make) a gap between them. */
function runs(values:readonly (number|null)[]):[number,number][]{
  const out:[number,number][]=[];values.forEach((v,i)=>{if(v===null)return;const last=out.at(-1);if(last&&last[1]===i-1)last[1]=i;else out.push([i,i]);});return out;
}
/** One panel: its name, its axis title, its lines and display unit; its axis runs from 0 to the top
 * of its ticks, or, where a line goes below zero, from the tick below its least value to the tick
 * above its largest, zero among them. */
export interface Series {id:string;name:string;title:string;lines:Line[];unit:Unit}
const along=(axis:MotionAxis)=>`（${axis} 轴）`;
/** What a T is an average over (rust-solver/motion estimate.rs `half_window`, SPEC §1.7): the window about the output's
 * time t, one trap period of the axis, cut at t = 0 and kept centred there -- from 0 to 2t while t is under half a
 * period; t = 0 itself is that instant. */
export const TEMPERATURE_WINDOW='各轴一个阱周期内的平均；t 不到半个周期时取 0 到 2t';
/** Who the photon counts average over (rust-solver/motion-solve tally.rs `photons`): every atom counted at the
 * sample, an atom lost before it with the photons it had emitted until it was lost. */
export const PHOTON_AVERAGE='每个原子平均，含已丢失的';
/** The photon panel of a result with photons (`photonsPerAtom`, cumulative from t = 0): per line 780 nm, 795 nm and
 * their sum, cumulative or per interval -- a sample's count less the sample before's, none at the first sample (it has
 * none before it) or where either has none. `timesUs` and `timeUnit` name the interval. */
export function photonSeries(motion:MotionResult,mode:PhotonMode,timesUs:readonly number[],timeUnit?:DurationUnit):Series|undefined{
  const photons=motion.photonsPerAtom;if(!photons)return undefined;
  const sum=photons.D2.map((x,i)=>x===null||photons.D1[i]===null?null:x+photons.D1[i]!);
  const per=(values:readonly (number|null)[])=>mode==='cumulative'?[...values]:values.map((x,i)=>i===0||x===null||values[i-1]===null?null:x-values[i-1]!);
  const lines:Line[]=[{name:'780 nm 光子（D2）',values:per(photons.D2),ink:PHOTON_INKS.D2},{name:'795 nm 光子（D1）',values:per(photons.D1),ink:PHOTON_INKS.D1},
    {name:'总光子数',values:per(sum),ink:TOTAL_INK,width:PHOTON_TOTAL_WIDTH,under:true}];
  const step=timesUs.length>1?durationText(timesUs[1]!-timesUs[0]!,timeUnit):'';
  const title=mode==='cumulative'?`自 t = 0 起累计发射的光子数（${PHOTON_AVERAGE}）`:`每个时间段发射的光子数（Δt = ${step}；${PHOTON_AVERAGE}）`;
  return {id:'photons',name:'光子数',title,lines,unit:{name:'',factor:1}};
}
/** The panels of a motion result's time chart: T on each axis with the total temperature; the photons where the
 * result carries them (`photonSeries`); n̄ on each axis (relative to the trap frequency the engine used along that
 * axis) at the bottom. */
export function motionSeries(motion:MotionResult,photons?:Series):Series[]{
  // A lab axis's T is shown alone, with no error: it is under no target; the total T is, its total error read beside it.
  const temperature:Line[]=[...MOTION_AXES.map((axis,k)=>({name:`T${along(axis)}`,values:motion.temperatureUK[k]!,ink:AXIS_INKS[axis]})),
    {name:'总温度',values:motion.temperatureTotalUK,ink:TOTAL_INK,width:TOTAL_WIDTH,error:motion.temperatureTotalErrorUK}];
  return [{id:'temperature',name:'温度 T',title:`温度 T / μK（${TEMPERATURE_WINDOW}）`,lines:temperature,unit:{name:'μK',factor:1}},
    ...(photons?[photons]:[]),{id:'occupation',name:'n̄',title:`平均振动量子数 n̄ = m⟨v²⟩/ħω − ½（各轴阱底处的阱频 ω/2π：${MOTION_AXES.map((axis,k)=>`${axis} ${digits(motion.trapFrequencyKHz[k]!)}`).join('、')} kHz）`,
      lines:MOTION_AXES.map((axis,k)=>({name:`n̄${along(axis)}`,values:motion.meanOccupation[k]!,ink:AXIS_INKS[axis]})),unit:{name:'',factor:1}}];
}
/** A panel: its series, its vertical span and ticks (display units), and where a value goes. */
interface Panel {series:Series;top:number;bottom:number;ticks:number[];y:(value:number)=>number}
function panel(series:Series,top:number,bottom:number):Panel{
  const factor=series.unit.factor,values=series.lines.flatMap(l=>l.values).filter((v):v is number=>v!==null).map(v=>v*factor),least=Math.min(0,...values);
  if(!(least<0)){const highest=ticks(Math.max(0,...values)||1).at(-1)!;return {series,top,bottom,ticks:ticks(highest),y:v=>bottom-v*factor/highest*(bottom-top)};}
  const most=Math.max(0,...values),step=niceStep(most-least,4),low=Math.floor(least/step-1e-9)*step,high=Math.ceil(most/step-1e-9)*step||step;
  const marks=Array.from({length:Math.round((high-low)/step)+1},(_,k)=>low+k*step);
  return {series,top,bottom,ticks:marks,y:v=>bottom-(v*factor-low)/(high-low)*(bottom-top)};
}
interface SeriesLayout {panels:Panel[];unit:{name:DurationUnit;factor:number};x:(t:number)=>number;height:number}
/** The first panel 144 high from 32, each next 88 high, 36 below the one before (room for its title); the time axis's
 * labels below the last, the chart as tall as they need (355 with two panels, the other charts' height). */
function seriesLayout(timesUs:readonly number[],series:readonly Series[],timeUnit?:DurationUnit):SeriesLayout{
  const span=timesUs.at(-1)!-timesUs[0]!,panels:Panel[]=[];
  series.forEach((s,k)=>{const top=k===0?32:panels[k-1]!.bottom+36;panels.push(panel(s,top,top+(k===0?144:88)));});
  return {panels,unit:timeDisplayUnit(timesUs.at(-1)!,timeUnit),x:t=>LEFT+(t-timesUs[0]!)/span*(RIGHT-LEFT),height:panels.at(-1)!.bottom+55};
}
const line=(x1:number,y1:number,x2:number,y2:number,attrs='')=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${attrs}/>`;
const text=(x:number,y:number,label:string,attrs='')=>`<text x="${x}" y="${y}" font-size="12" fill="${INK}" ${attrs}>${esc(label)}</text>`;
const polyline=(xs:readonly number[],ys:readonly number[],ink:string,attrs='',width=2)=>`<polyline points="${xs.map((x,i)=>`${x.toFixed(4)},${ys[i]!.toFixed(4)}`).join(' ')}" fill="none" stroke="${ink}" stroke-width="${width}" ${attrs}/>`;
const svg=(cls:string,label:string,body:string,height=355)=>`<svg class="chart-svg ${cls}" viewBox="0 0 800 ${height}" xmlns="${SVG}" role="img" tabindex="0" aria-label="${esc(label)}" font-family="Segoe UI, Microsoft YaHei UI, sans-serif" style="fill:#323130;outline:none">${body}</svg>`;

/** What a series chart marks on its samples: those outside the validated regime (a reference only). */
export interface SeriesMarks {reference?:readonly boolean[]}
/** The panels on the result's samples, a line per series line, the samples outside the validated
 * regime on their band behind each panel. */
export function seriesChart(timesUs:readonly number[],series:readonly Series[],timeUnit?:DurationUnit,marks:SeriesMarks={}):string{
  const g=seriesLayout(timesUs,series,timeUnit),xs=timesUs.map(g.x),last=g.panels.at(-1)!;
  let body=referenceBands(xs,marks.reference,g.panels.map(p=>[p.top,p.bottom] as const));
  for(const p of g.panels)for(const v of p.ticks){const y=p.y(v/p.series.unit.factor);body+=line(LEFT,y,RIGHT,y,`stroke="${GRID}"`)+text(LEFT-12,y+4,digits(v),'text-anchor="end"');}
  for(let i=0;i<=4;i++){const t=timesUs[0]!+(timesUs.at(-1)!-timesUs[0]!)*i/4;body+=text(g.x(t),last.bottom+24,digits(t*g.unit.factor),'text-anchor="middle"');}
  body+=g.panels.map((p,k)=>text(LEFT,k===0?19:p.top-8,p.series.title,`data-panel-title="${esc(p.series.id)}"`)).join('')+text(RIGHT,last.bottom+47,`t / ${g.unit.name}`,'text-anchor="end"');
  // A line beneath the others (`under`) first; each keeps its index in its panel in its id.
  g.panels.forEach(p=>[...p.series.lines.entries()].sort(([,a],[,b])=>Number(!!b.under)-Number(!!a.under)).forEach(([k,l])=>{for(const [a,b] of runs(l.values))body+=polyline(xs.slice(a,b+1),l.values.slice(a,b+1).map(v=>p.y(v!)),l.ink,`data-series-id="${p.series.id}-${k}"`,l.width);}));
  return svg('motion-series-svg',`${series.map(s=>s.name).join('、')}随时间的变化。移动指针读取采样值，方向键逐点查看。`,body+'<g class="motion-cursor" pointer-events="none" style="display:none"></g>',g.height);
}

/** A control of one panel of the series chart in `host` (how it reads, e.g. the photons per interval or cumulative) on
 * that panel's title row: placed in the host, its right edge at the plot's right, centred on the title and never below
 * the panel's top. Placed anew on every draw of the chart (a resize draws it anew); taken out with no such panel. */
export function placeOnTitleRow(host:HTMLElement,id:string,control:HTMLElement):void{
  const svg=host.querySelector<SVGSVGElement>('svg.motion-series-svg'),title=svg?.querySelector(`[data-panel-title="${CSS.escape(id)}"]`);
  if(!svg||!title){control.remove();return;}
  if(control.parentElement!==host)host.append(control);
  const outer=host.getBoundingClientRect(),bounds=svg.getBoundingClientRect(),words=title.getBoundingClientRect(),scale=bounds.width/800;
  const dy=host.scrollTop-outer.top,dx=host.scrollLeft-outer.left,height=control.offsetHeight,panelTop=words.bottom+8*scale+dy;
  control.style.position='absolute';control.style.zIndex='1';
  control.style.top=`${Math.min((words.top+words.bottom)/2+dy-height/2,panelTop-height-1)}px`;
  control.style.left=`${bounds.left+dx+RIGHT*scale-control.offsetWidth}px`;
}

/** The distribution kinds: the velocity (grid in m/s) and the position from the focus (grid in μm). */
export type DistributionKind='momentum'|'position';
const DISTRIBUTIONS:Readonly<Record<DistributionKind,{units:readonly (readonly [string,number])[];words:string}>>={
  momentum:{units:VELOCITY_UNITS,words:'速度'},position:{units:LENGTH_UNITS,words:'位置'},
};
/** A result's distributions of a kind along its axis number `axis` (an index into MOTION_AXES). */
export function distributions(motion:MotionResult,kind:DistributionKind,axis:number):Distributions{return (kind==='momentum'?motion.momentum:motion.position)[axis]!;}
/** A grid point's share of the axis: half the way to each neighbour (the whole way at an end). */
function cellWidths(v:readonly number[]):number[]{return v.map((_,i)=>((v[Math.min(i+1,v.length-1)]!-v[Math.max(i-1,0)]!)/(i===0||i===v.length-1?1:2)));}
/** A listed distribution as a density on its grid (per base unit). */
export function density(d:Distributions,listed:number):number[]{const widths=cellWidths(d.grid);return d.probabilities[listed]!.map((p,i)=>p/widths[i]!);}
/** The distribution chart's axes: the grid's whole span; densities from 0 to the top of their ticks. */
function distributionLayout(motion:MotionResult,kind:DistributionKind,listed:readonly number[],axis:number){
  const d=distributions(motion,kind,axis),grid=d.grid,unit=unitFor(DISTRIBUTIONS[kind].units,Math.max(Math.abs(grid[0]!),Math.abs(grid.at(-1)!)));
  const curves=listed.map(i=>density(d,i)),top=ticks(Math.max(...curves.flat())/unit.factor).at(-1)!;
  return {grid,unit,curves,top,x:(w:number)=>LEFT+(w-grid[0]!)/(grid.at(-1)!-grid[0]!)*(RIGHT-LEFT),y:(value:number)=>300-value/unit.factor/top*(300-32)};
}
/** The variable a distribution chart reads: the velocity along the axis, v（x 轴）, or the position, x. */
function axisSymbol(kind:DistributionKind,axis:number):string{const a=MOTION_AXES[axis]!;return kind==='momentum'?`v${along(a)}`:a;}
/** The distributions drawn: the last listed time's and, when asked, another listed one's. */
export function distributionChart(motion:MotionResult,kind:DistributionKind,listed:readonly number[],axis:number):string{
  const {grid,unit,curves,top,x,y}=distributionLayout(motion,kind,listed,axis),{words}=DISTRIBUTIONS[kind];
  let body='';
  for(const d of ticks(top))body+=line(LEFT,y(d*unit.factor),RIGHT,y(d*unit.factor),`stroke="${GRID}"`)+text(LEFT-12,y(d*unit.factor)+4,digits(d),'text-anchor="end"');
  for(const w of ticksWithin(grid[0]!*unit.factor,grid.at(-1)!*unit.factor,8))body+=text(x(w/unit.factor),324,digits(w),'text-anchor="middle"');
  body+=text(LEFT,19,`概率密度 / (${unit.name})⁻¹`)+text(RIGHT,347,`${axisSymbol(kind,axis)} / ${unit.name}`,'text-anchor="end"');
  // The compared time behind, dashed; the last time on top.
  curves.slice().reverse().forEach((values,k)=>{const index=curves.length-1-k;body+=polyline(grid.map(x),values.map(y),MOTION_INKS[index]!,`data-series-id="${kind}-${index}"${index?' stroke-dasharray="6 4"':''}`);});
  return svg('distribution-svg',`沿 ${MOTION_AXES[axis]} 轴的${words}分布。移动指针读取各${words}的概率密度。`,body+'<g class="motion-cursor" pointer-events="none" style="display:none"></g>');
}
/** √⟨x²⟩ of a listed distribution (its grid's unit): for positions, the root-mean-square distance from the focus. */
export function rootMeanSquare(d:Distributions,listed:number):number{return Math.sqrt(d.probabilities[listed]!.reduce((sum,p,i)=>sum+p*d.grid[i]!**2,0));}
/** A length (μm) in the unit that fits it. */
export function lengthText(um:number):string{const unit=unitFor(LENGTH_UNITS,Math.abs(um));return `${formatNumber(um*unit.factor,{digits:4})} ${unit.name}`;}

/** A readout card beside a cursor, on its wider side (as the population chart's). */
function readoutCard(host:HTMLElement,label:string):HTMLDivElement{
  const card=document.createElement('div');card.className='population-readout card bordered motion-readout';card.setAttribute('role','region');card.setAttribute('aria-label',label);card.hidden=true;host.append(card);return card;
}
function placeCard(host:HTMLElement,svg:SVGSVGElement,card:HTMLElement,xx:number):void{
  card.hidden=false;
  const bounds=svg.getBoundingClientRect(),parent=host.getBoundingClientRect(),px=(xx/800)*bounds.width+bounds.left-parent.left,right=px<host.clientWidth/2;
  card.style.maxWidth=`${Math.max(0,right?host.clientWidth-px-26:px-26)}px`;
  const width=card.offsetWidth;card.style.left=`${clamp(right?px+18:px-width-18,8,Math.max(8,host.clientWidth-width-8))}px`;card.style.top='27px';
}
/** A cursor that follows the pointer (and the arrow keys) over `count` points at plot x `at(i)`, within the plot's
 * height `span` (its top and bottom). */
function bindCursor(host:HTMLElement,svg:SVGSVGElement,count:number,at:(i:number)=>number,show:(i:number,cursor:SVGGElement)=>void,hide:()=>void,span:readonly [number,number]=[32,300]):()=>void{
  const cursor=svg.querySelector<SVGGElement>('.motion-cursor')!,abort=new AbortController();let index=count-1;
  const go=(next:number)=>{index=clamp(next,0,count-1);cursor.replaceChildren();cursor.style.display='';show(index,cursor);};
  const off=()=>{cursor.style.display='none';hide();};
  svg.addEventListener('pointermove',event=>{
    const transform=svg.getScreenCTM();if(!transform)return;const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(transform.inverse());
    if(p.x<LEFT||p.x>RIGHT||p.y<span[0]||p.y>span[1]){off();return;}
    let best=0;for(let i=1;i<count;i++)if(Math.abs(at(i)-p.x)<Math.abs(at(best)-p.x))best=i;go(best);
  },{signal:abort.signal});
  svg.addEventListener('pointerleave',off,{signal:abort.signal});svg.addEventListener('blur',off,{signal:abort.signal});
  svg.addEventListener('keydown',event=>{const next={ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:count-1}[event.key];if(event.key==='Escape'){off();return;}if(next===undefined)return;event.preventDefault();go(next);},{signal:abort.signal});
  return ()=>abort.abort();
}
const mark=(name:string,attrs:Record<string,string>)=>{const node=document.createElementNS(SVG,name);for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);return node;};

/** A readout row's value: the line's value at the sample, with its error when it has one (T ± 误差: the
 * total T's, the mean velocity's and the push's total error; a lab axis's T has none, its value alone), in the
 * panel's unit; a line of errors with none at the sample says so (no look at t = 0, too few atoms held, or
 * unread -- never zero). */
export function lineReading(l:Line,i:number,unit:Unit):string{
  const v=l.values[i];if(v==null)return '无读数';
  const value=formatNumber(v*unit.factor,{digits:4}),error=l.error?.[i],name=unit.name?` ${unit.name}`:'';
  return error==null?`${value}${name}${l.error?'（误差未知）':''}`:`${value} ± ${formatNumber(error*unit.factor,{digits:2})}${name}`;
}
/** The time cursor of a series chart: every line of every panel at the sample, one outside the
 * validated regime marked. */
export function bindSeries(host:HTMLElement,timesUs:readonly number[],series:readonly Series[],timeUnit?:DurationUnit,marks:SeriesMarks={}):()=>void{
  const svg=host.querySelector<SVGSVGElement>('svg.motion-series-svg');if(!svg)return ()=>{};
  const g=seriesLayout(timesUs,series,timeUnit),last=g.panels.at(-1)!,card=readoutCard(host,`所选时刻的${series.map(s=>s.name).join('、')}`);
  const unbind=bindCursor(host,svg,timesUs.length,i=>g.x(timesUs[i]!),(i,cursor)=>{
    const xx=g.x(timesUs[i]!);
    cursor.append(mark('line',{x1:String(xx),x2:String(xx),y1:String(g.panels[0]!.top),y2:String(last.bottom),stroke:'#a19f9d','stroke-width':'1'}),
      ...g.panels.flatMap(p=>p.series.lines.filter(l=>l.values[i]!=null).map(l=>mark('circle',{cx:String(xx),cy:String(p.y(l.values[i]!)),r:'3',fill:l.ink,stroke:'white','stroke-width':'1.5'}))));
    card.innerHTML=`<div class="readout-time">t = ${esc(digits(timesUs[i]!*g.unit.factor))} ${esc(g.unit.name)}${sampleMark(!!marks.reference?.[i])}</div>`+g.panels.flatMap(p=>p.series.lines.map(l=>
      `<div class="readout-row two"><span class="readout-name" style="color:${l.ink}">${esc(l.name)}</span><span>${esc(lineReading(l,i,p.series.unit))}</span></div>`)).join('');
    placeCard(host,svg,card,xx);
  },()=>{card.hidden=true;},[g.panels[0]!.top,last.bottom]);
  return ()=>{unbind();card.remove();};
}
/** The grid cursor of a distribution chart: each drawn distribution's density there. */
export function bindDistribution(host:HTMLElement,motion:MotionResult,kind:DistributionKind,listed:readonly number[],names:readonly string[],axis:number):()=>void{
  const svg=host.querySelector<SVGSVGElement>('svg.distribution-svg');if(!svg)return ()=>{};
  const {grid,unit,curves,x,y}=distributionLayout(motion,kind,listed,axis),{words}=DISTRIBUTIONS[kind],symbol=axisSymbol(kind,axis),card=readoutCard(host,`所选${words}的概率密度`);
  const unbind=bindCursor(host,svg,grid.length,i=>x(grid[i]!),(i,cursor)=>{
    const xx=x(grid[i]!);cursor.append(mark('line',{x1:String(xx),x2:String(xx),y1:'32',y2:'300',stroke:'#a19f9d','stroke-width':'1'}));
    curves.forEach((values,k)=>cursor.append(mark('circle',{cx:String(xx),cy:String(y(values[i]!)),r:'3',fill:MOTION_INKS[k]!,stroke:'white','stroke-width':'1.5'})));
    card.innerHTML=`<div class="readout-time">${esc(symbol)} = ${esc(digits(grid[i]!*unit.factor))} ${esc(unit.name)}</div>`+curves.map((values,k)=>
      `<div class="readout-row two"><span class="readout-name" style="color:${MOTION_INKS[k]}">${esc(names[k]??'')}</span><span>${esc(formatNumber(values[i]!/unit.factor,{digits:4}))} (${esc(unit.name)})⁻¹</span></div>`).join('');
    placeCard(host,svg,card,xx);
  },()=>{card.hidden=true;});
  return ()=>{unbind();card.remove();};
}
