// Where a computed result misses the population tolerance ε (ui-design.md §6.16). Every computed
// result is shown; the samples whose error is above it are marked, never withheld, and a sample whose
// error is unread (the semiclassical motion's, where its account has no number) is said to be unread,
// never shown as within.
import {POPULATION_TOLERANCE,type DurationUnit} from './types.js';
import {formatNumber,withUnit} from './format.js';
import type {ApproximationLedger,LedgerTotal} from './solver-types.js';
import {timeDisplayUnit} from './duration.js';

/** A population error (an absolute probability) as a percentage: "0.61%". */
export function errorPercent(error:number):string{return `${formatNumber(error*100,{digits:2})}%`;}
/** The tolerance a result's trajectory was solved to and is marked against (ui-design.md §6.16, §6.20): the one it
 * echoes, ε for the population core and the semiclassical 3D motion's own target (5%) for a motion result; ε where it
 * states none (a mean alone). Every sentence about a trajectory's samples names this one: the test and the words take
 * the same number. */
export function resultTolerance(result:{populationAccuracy?:{requestedTolerance?:number}}):number{return result.populationAccuracy?.requestedTolerance??POPULATION_TOLERANCE;}
/** A value marked beyond its tolerance, as the note beside it: its estimated error (unknown where it has none) and the
 * tolerance it was tested against ("（估计误差 6.2%，超过 5%）"). */
export function exceedsNote(error:number|null|undefined,tolerance:number):string{return `（估计误差 ${error==null?'未知':errorPercent(error)}，超过 ${errorPercent(tolerance)}）`;}

/** The most decimals `Number.prototype.toFixed` writes (the language's bound). */
const MOST_PLACES=100;
/** A ledger's items as its table lists them (ui-design.md §6.20), in the engine's order (the model, the time step,
 * the statistics). The column has one precision, its largest entry's: the decimal place (of a percentage) of the
 * largest item's second significant digit, the digits `errorPercent` writes. `listed` are the items that read above
 * zero at that place; `rest`, those that read zero there, are not listed one by one: the table says how many they are. */
export function ledgerRows<T extends {estimate:number}>(items:readonly T[]):{places:number;listed:T[];rest:T[]}{
  const exponent=Number((Math.max(0,...items.map(item=>item.estimate))*100).toExponential(1).split('e')[1]);
  const places=Math.min(MOST_PLACES,Math.max(0,1-exponent)),shown=(item:T):boolean=>Number((item.estimate*100).toFixed(places))>0;
  return {places,listed:items.filter(shown),rest:items.filter(item=>!shown(item))};
}

/** A trajectory's per-sample error bounds (null: unread), when its solver sent them. */
export function sampleErrors(result:{timesUs:readonly number[];populationAccuracy?:{sampleErrors?:(number|null)[]}}):(number|null)[]|undefined{
  const errors=result.populationAccuracy?.sampleErrors;return errors&&errors.length===result.timesUs.length?errors:undefined;
}
/** Per sample, whether its error is above the tolerance (`beyond`; none: every one within or unread). */
export function sampleBeyond(result:{timesUs:readonly number[];populationAccuracy?:{beyond?:number[]}}):boolean[]{
  const marked=result.timesUs.map(()=>false);for(const k of result.populationAccuracy?.beyond??[])if(k<marked.length)marked[k]=true;return marked;
}
/** Per sample, whether its error is unread (`unread`; none: every one read). */
export function sampleUnread(result:{timesUs:readonly number[];populationAccuracy?:{unread?:number[]}}):boolean[]{
  const marked=result.timesUs.map(()=>false);for(const k of result.populationAccuracy?.unread??[])if(k<marked.length)marked[k]=true;return marked;
}
/** The words for an error that is unread: no number, never taken as zero. */
export const UNREAD='读不出';

/** The runs of consecutive marked samples (the solver judged them beyond the tolerance), as [first, last] sample indices. */
export function outsideRuns(marked:readonly boolean[]):[number,number][]{
  const runs:[number,number][]=[];
  marked.forEach((beyond,i)=>{if(!beyond)return;const last=runs.at(-1);if(last&&last[1]===i-1)last[1]=i;else runs.push([i,i]);});
  return runs;
}
/** Where the marked samples are ("t ≤ 0.021 μs", "t ≥ 3 ms", "2 段时刻（最早 t = 0.01 μs）"), their runs and their largest
 * error (-∞ where none is a number); undefined when none is marked. */
function partialSummary(timesUs:readonly number[],errors:readonly (number|null)[],marked:readonly boolean[],unit?:DurationUnit):{where:string;runs:number;worst:number}|undefined{
  const runs=outsideRuns(marked);if(!runs.length)return undefined;
  const scale=timeDisplayUnit(timesUs.at(-1)!,unit),at=(i:number)=>`${formatNumber(timesUs[i]!*scale.factor,{digits:3})} ${scale.name}`;
  const worst=Math.max(...runs.flatMap(([a,b])=>errors.slice(a,b+1).filter((e):e is number=>e!==null))),last=timesUs.length-1,[a,b]=runs[0]!;
  // t = 0 is the initial state itself: a run from the first or second sample starts at the start.
  return {worst,runs:runs.length,where:runs.length>1?`${runs.length} 段时刻（最早 t = ${at(a)}）`:a<=1?`t ≤ ${at(b)}`:b===last?`t ≥ ${at(a)}`:a===b?`t = ${at(a)}`:`t = ${at(a)}–${at(b)}`};
}
/** One sentence for a trajectory some of whose samples miss ε: where, its largest error, and that
 * the rest are within ε ("t ≤ 0.021 μs 估计误差最大 1.2%（超过 1%），其余时刻 ≤ 1%"; "其余读出的时刻" where some are
 * unread, `unread`: their own sentence, `unreadSentence`, says where); empty when none does. */
export function partialSentence(timesUs:readonly number[],errors:readonly (number|null)[],marked:readonly boolean[],unit?:DurationUnit,tolerance=POPULATION_TOLERANCE,unread:readonly boolean[]=[]):string{
  const s=partialSummary(timesUs,errors,marked,unit);
  return s?`${s.where} 估计误差最大 ${errorPercent(s.worst)}（超过 ${errorPercent(tolerance)}），其余${unread.some(Boolean)?'读出的':''}时刻 ≤ ${errorPercent(tolerance)}`:'';
}
/** One sentence for a trajectory some of whose samples' errors are unread: where ("t ≥ 3 ms 布居误差读不出（不当作零）");
 * empty when none is. */
export function unreadSentence(timesUs:readonly number[],unread:readonly boolean[],unit?:DurationUnit):string{
  const s=partialSummary(timesUs,timesUs.map(()=>null),unread,unit);return s?`${s.where} 布居误差${UNREAD}（不当作零）`:'';
}
/** The same, short, for a line that says more (p̄(T)'s error, a stopped solve): "t ≤ 0.021 μs 误差最大
 * 1.2%"; several runs only by their number ("2 段时刻误差最大 1.8%"), the chart's band shows where. */
export function partialShort(timesUs:readonly number[],errors:readonly (number|null)[],marked:readonly boolean[],unit?:DurationUnit):string{
  const s=partialSummary(timesUs,errors,marked,unit);return s?`${s.runs>1?`${s.runs} 段时刻`:`${s.where} `}误差最大 ${errorPercent(s.worst)}`:'';
}

/** A motion ledger's totals (ui-design.md §6.20) as the details' 近似误差 line writes them: the populations' and
 * T's (fractions, as percentages), the mean velocity's (m/s) and the push's (m/s²), each against its target -- "无账"
 * where the engine has none (null: no output of that kind has a number) --, and whether an output's total estimated
 * error exceeds a target (`flagged`, its reason on a line below) or, where none does, whether the result carries hints
 * (`hints`, each on a line below). */
export function approximationTotal(ledger:ApproximationLedger):string{
  // No account (null: none looked at, or too few atoms held everywhere): said, not written as a zero.
  const total=(name:string,t:LedgerTotal|null)=>t===null?`${name}无账`:`${name} ${errorPercent(t.error)}（目标 ${errorPercent(t.target)}）`;
  const absolute=(name:string,t:LedgerTotal|null,unit:string)=>t===null?`${name}无账`:`${name} ${withUnit(t.error,unit,{digits:2})}（目标 ${withUnit(t.target,unit,{digits:2})}）`;
  return `${total('布居',ledger.totals.population)}，${total('温度',ledger.totals.temperature)}，${absolute('平均速度',ledger.totals.velocity,'m/s')}，${absolute('推力',ledger.totals.push,'m/s²')}；${ledger.flagged?'超出目标（见下）':ledger.hints?'未超出（另有提示，见下）':'未超出'}`;
}
