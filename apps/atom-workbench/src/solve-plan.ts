import type {DynamicsResult} from './solver-types.js';

/** What a request computes: the mean alone ('mean': one mean run, both standard times T), the
 * trajectory with its mean ('full'), or the trajectory alone ('trajectory', includeMean
 * false: its mean is already at hand). */
export type SolveKind='mean'|'full'|'trajectory';
/** The inputs a request was made for: its trajectory's key and its mean's key. */
export interface SolveInputs{trajectoryKey:string;meanKey:string}

/** The request a page needs now, none when what it shows is here: the mean at T on every page,
 * the trajectory on all but the levels' page (the atom at rest, p̄ alone). A page showing a motion trajectory
 * (`motion`) needs it alone: the motion has no long-time mean, and the internal p̄(T) -- the atom
 * at rest at the focus -- is no part of a motion result. */
export function plannedSolve(showsTrajectory:boolean,have:{trajectory:boolean;mean:boolean},motion=false):SolveKind|undefined{
  if(motion&&showsTrajectory)return have.trajectory?undefined:'trajectory';
  return !showsTrajectory||have.trajectory?(have.mean?undefined:'mean'):have.mean?'trajectory':'full';
}
/** The client options of a request. */
export function solveOptions(kind:SolveKind):{meanOnly:boolean;includeMean:boolean}{
  return {meanOnly:kind==='mean',includeMean:kind!=='trajectory'};
}
/** What a request made for `ran` still brings the current inputs: its trajectory while the
 * trajectory inputs stand, its means (both T) while the mean inputs do. */
export function delivers(kind:SolveKind,ran:SolveInputs,current:SolveInputs):{trajectory:boolean;mean:boolean}{
  return {trajectory:kind!=='mean'&&ran.trajectoryKey===current.trajectoryKey,mean:kind!=='trajectory'&&ran.meanKey===current.meanKey};
}
/** A running request goes on when it brings everything the planned one would. */
export function covers(kind:SolveKind,ran:SolveInputs,need:SolveKind,current:SolveInputs):boolean{
  const brings=delivers(kind,ran,current);
  return (need==='trajectory'||brings.mean)&&(need==='mean'||brings.trajectory);
}
/** A result's mean at each standard T, each as a record of its own (the result with that mean). */
export function horizonRecords<R extends {result:DynamicsResult;horizon:number}>(record:R):R[]{
  return (record.result.horizonMeans??[]).map(mean=>({...record,result:{...record.result,mean},horizon:mean.horizonUs!}));
}
/** What the last checkpoint of a stopped (or failed) request stands as: the trajectory when it is
 * one, and its mean at each T where no final mean is here. */
export function keptCheckpoint(checkpoint:DynamicsResult,kind:SolveKind,finalMean:(horizon:number)=>boolean):{trajectory:boolean;horizons:number[]}{
  return {trajectory:kind!=='mean'&&checkpoint.timesUs.length>1,
    horizons:kind==='trajectory'?[]:(checkpoint.horizonMeans??[]).map(mean=>mean.horizonUs!).filter(horizon=>!finalMean(horizon))};
}
