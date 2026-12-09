// Where a computed result misses the population tolerance ε (ui-design.md §6.16). Every computed
// result is shown; the samples whose error is above it are marked, never withheld, and a sample whose
// error is unread (the semiclassical motion's, where its account has no number) is said to be unread,
// never shown as within. The words here are one line each: they stand in a tooltip or in 详情.
import {POPULATION_TOLERANCE,type DurationUnit} from './types.js';
import {formatNumber} from './format.js';
import {timeDisplayUnit} from './duration.js';

/** A population error (an absolute probability) as a percentage: "0.61%". */
export function errorPercent(error:number):string{return `${formatNumber(error*100,{digits:2})}%`;}
/** The tolerance a result's trajectory was solved to and is marked against (ui-design.md §6.16, §6.20): the one it
 * echoes, ε for the population core and the semiclassical 3D motion's own target (5%) for a motion result; ε where it
 * states none (a mean alone). Every sentence about a trajectory's samples names this one: the test and the words take
 * the same number. */
export function resultTolerance(result:{populationAccuracy?:{requestedTolerance?:number}}):number{return result.populationAccuracy?.requestedTolerance??POPULATION_TOLERANCE;}
/** A value marked beyond its tolerance, as the note beside it: its estimated error (unread where it has none) and the
 * tolerance it was tested against ("（误差 6.2%，目标 5%）"). */
export function exceedsNote(error:number|null|undefined,tolerance:number):string{return `（误差 ${error==null?UNREAD:errorPercent(error)}，目标 ${errorPercent(tolerance)}）`;}

/** The most decimals `Number.prototype.toFixed` writes (the language's bound). */
const MOST_PLACES=100;
/** A ledger's items as its table lists them (ui-design.md §6.20), in the engine's order (the model, the time step,
 * the statistics). The column has one precision, its largest entry's: the decimal place (of a percentage) of the
 * largest item's second significant digit, the digits `errorPercent` writes. `listed` are the items that read above
 * zero at that place; `rest`, those that read zero there, are not listed one by one: the table says how many they are.
 * An item with no number (null: its part unread) is listed, as unread -- never a zero among the rest. */
export function ledgerRows<T extends {estimate:number|null}>(items:readonly T[]):{places:number;listed:T[];rest:T[]}{
  const exponent=Number((Math.max(0,...items.map(item=>item.estimate??0))*100).toExponential(1).split('e')[1]);
  const places=Math.min(MOST_PLACES,Math.max(0,1-exponent)),shown=(item:T):boolean=>item.estimate===null||Number((item.estimate*100).toFixed(places))>0;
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
export const UNREAD='未读出';
/** A trajectory's largest estimated population error over its outputs -- none where an output's error is unread: the
 * result's `estimatedMaximumError` is the largest of the numbers there are, which before the first formal reading is
 * the exact initial sample's 0 alone, and no error of the run (it stood as "0% / 5%" through the pilot, and in 详情
 * after a stop there). What has no number is none, never zero: the course draws no bar, 详情 has no row. */
export function largestError(accuracy:{estimatedMaximumError:number;sampleErrors:readonly (number|null)[]}):number|undefined{
  return accuracy.sampleErrors.every(error=>error!==null)?accuracy.estimatedMaximumError:undefined;
}

/** The runs of consecutive marked samples (the solver judged them beyond the tolerance), as [first, last] sample indices. */
export function outsideRuns(marked:readonly boolean[]):[number,number][]{
  const runs:[number,number][]=[];
  marked.forEach((beyond,i)=>{if(!beyond)return;const last=runs.at(-1);if(last&&last[1]===i-1)last[1]=i;else runs.push([i,i]);});
  return runs;
}
/** Where the marked samples are ("t ≤ 0.021 μs", "t ≥ 3 ms", "2 段时刻（最早 t = 0.01 μs）") and their largest
 * error (-∞ where none is a number); undefined when none is marked. */
function partialSummary(timesUs:readonly number[],errors:readonly (number|null)[],marked:readonly boolean[],unit?:DurationUnit):{where:string;worst:number}|undefined{
  const runs=outsideRuns(marked);if(!runs.length)return undefined;
  const scale=timeDisplayUnit(timesUs.at(-1)!,unit),at=(i:number)=>`${formatNumber(timesUs[i]!*scale.factor,{digits:3})} ${scale.name}`;
  const worst=Math.max(...runs.flatMap(([a,b])=>errors.slice(a,b+1).filter((e):e is number=>e!==null))),last=timesUs.length-1,[a,b]=runs[0]!;
  // t = 0 is the initial state itself: a run from the first or second sample starts at the start.
  return {worst,where:runs.length>1?`${runs.length} 段时刻（最早 t = ${at(a)}）`:a<=1?`t ≤ ${at(b)}`:b===last?`t ≥ ${at(a)}`:a===b?`t = ${at(a)}`:`t = ${at(a)}–${at(b)}`};
}
/** One line for a trajectory some of whose samples miss their tolerance: where, their largest error and the tolerance
 * ("t ≤ 0.021 μs 误差最大 6.2%，目标 5%"; several runs by their number and the earliest); empty when none does. */
export function partialSentence(timesUs:readonly number[],errors:readonly (number|null)[],marked:readonly boolean[],unit?:DurationUnit,tolerance=POPULATION_TOLERANCE):string{
  const s=partialSummary(timesUs,errors,marked,unit);
  return s?`${s.where} 误差最大 ${errorPercent(s.worst)}，目标 ${errorPercent(tolerance)}`:'';
}
/** One line for a trajectory some of whose samples' errors are unread: where ("t ≥ 3 ms 误差未读出"); empty when none is. */
export function unreadSentence(timesUs:readonly number[],unread:readonly boolean[],unit?:DurationUnit):string{
  const s=partialSummary(timesUs,timesUs.map(()=>null),unread,unit);return s?`${s.where} 误差${UNREAD}`:'';
}
