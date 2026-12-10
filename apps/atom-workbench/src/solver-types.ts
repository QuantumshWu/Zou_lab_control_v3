import type {Level} from './types.js';
import {POPULATION_TOLERANCE} from './types.js';
import {POPULATION_GROUPS} from './population-selection.js';
import {MOTION_AXES} from './motion.js';
/** The semiclassical 3D motion's validated regime: k_B T ≥ SEMICLASSICAL_REGIME ħω on every axis
 * (rust-solver/motion units.rs `CLASSICAL`); its result marks each sample (`classical`). */
export const SEMICLASSICAL_REGIME=4;
/** A trajectory's estimated population error (ui-design.md §6.16). Every computed trajectory is
 * shown: 'estimated-partial' where some samples' errors are above the requested tolerance
 * (`beyond`, the samples marked) or unread (`unread`: the semiclassical motion's, where its account
 * has no number -- never taken as zero), 'estimated-converged' otherwise. The status is the whole
 * result's: a motion result is partial too where its total temperature, mean velocity or push is
 * beyond its target or unread at some output (its ledger's `flagged` and `hints` say where; `reason`
 * names those outputs), its population samples all within. One number per sample: the error shown is
 * the one the solver stopped on and judged by. */
export interface PopulationAccuracy {
  status:'estimated-converged'|'estimated-partial';requestedTolerance:number;estimatedMaximumError:number;
  /** One absolute population-error bound per sample, null where it is unread; the largest number is estimatedMaximumError. */
  sampleErrors:(number|null)[];
  /** The samples whose error is above the tolerance, increasing (none: absent). */
  beyond?:number[];
  /** The samples whose error is unread, increasing (none: absent). */
  unread?:number[];
  /** Why the solver stopped short of the tolerance (partial only). */
  reason?:string;
  scope:{states:32;samples:number;groups:string[]};
  /** The last sample's error of each state (the result's `states` order) and of the loss: that quantity's whole
   * account, null where it is unread or has none. Absent from a single-sample result. Reader: scan.ts scanEvents. */
  endErrors?:{states:(number|null)[];loss:number|null;groups:Record<string,number|null>};
}
/** Explicit population-output qualification; never a density/PSD claim. `tolerance` is the
 * target the solve was run to (POPULATION_TOLERANCE), against which it reports its total estimated error per sample.
 * `ledgerSays`: a motion result whose ledger flags or hints something -- the only way it may be
 * partial with no population sample beyond or unread (adapter.rs `motion_short`). */
export function readPopulationAccuracy(value:unknown,samples:number,tolerance=POPULATION_TOLERANCE,ledgerSays=false):PopulationAccuracy {
  const invalid=():never=>{throw new Error('Invalid complete populationAccuracy contract');};
  if(!value||typeof value!=='object'||Array.isArray(value))invalid();
  const a=value as Record<string,unknown>,partial=a.status==='estimated-partial';
  // The echo is the tolerance asked for.
  if((a.status!=='estimated-converged'&&!partial)||a.requestedTolerance!==tolerance)invalid();
  const error=a.estimatedMaximumError,finite=(v:unknown):v is number=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
  if(!finite(error))invalid();
  // The per-sample bounds: one for each sample, a number or unread (null); the largest number is the trajectory's (0
  // where none is read). A partial result says why the solver stopped short of the tolerance.
  const errors=a.sampleErrors;
  if(!Array.isArray(errors)||errors.length!==samples||!errors.every(e=>e===null||finite(e))||Math.max(0,...errors.filter(finite))!==error)invalid();
  // `beyond` lists exactly the samples whose number is above the tolerance and `unread` exactly those without one, each
  // increasing and absent when empty; partial wherever either has any, and else only where a motion result's ledger
  // says what is beyond or unread (adapter.rs `result`).
  const listed=(key:'beyond'|'unread',where:(e:number|null)=>boolean):number[]=>{
    const want=(errors as (number|null)[]).flatMap((e,k)=>where(e)?[k]:[]),got=a[key];
    if(want.length?!Array.isArray(got)||JSON.stringify(got)!==JSON.stringify(want):got!==undefined)invalid();return want;};
  const beyond=listed('beyond',e=>e!==null&&e>tolerance),unread=listed('unread',e=>e===null);
  if(beyond.length+unread.length>0?!partial:partial&&!ledgerSays)invalid();
  if(partial?typeof a.reason!=='string':a.reason!==undefined)invalid();
  if(!a.scope||typeof a.scope!=='object'||Array.isArray(a.scope))invalid();
  const scope=a.scope as Record<string,unknown>,groups=scope.groups;
  if(scope.states!==32||scope.samples!==samples||!Number.isSafeInteger(samples)||samples<1||!Array.isArray(groups)||groups.length!==POPULATION_GROUPS.length||new Set(groups).size!==groups.length||groups.some(id=>typeof id!=='string'||!POPULATION_GROUPS.some(group=>group.id===id)))invalid();
  const ends=a.endErrors as {states?:unknown;loss?:unknown;groups?:unknown}|undefined,bound=(e:unknown):e is number|null=>e===null||finite(e);
  if(ends!==undefined&&(!ends||typeof ends!=='object'||!Array.isArray(ends.states)||ends.states.length!==32||!ends.states.every(bound)||!bound(ends.loss)
    ||!ends.groups||typeof ends.groups!=='object'||Array.isArray(ends.groups)||!POPULATION_GROUPS.every(group=>bound((ends.groups as Record<string,unknown>)[group.id]))))invalid();
  return {status:partial?'estimated-partial':'estimated-converged',requestedTolerance:tolerance,estimatedMaximumError:error as number,
    ...(ends?{endErrors:{states:[...(ends.states as (number|null)[])],loss:ends.loss as number|null,
      groups:Object.fromEntries(POPULATION_GROUPS.map(group=>[group.id,(ends.groups as Record<string,number|null>)[group.id]!]))}}:{}),
    sampleErrors:[...(errors as (number|null)[])],...(beyond.length?{beyond}:{}),...(unread.length?{unread}:{}),...(partial?{reason:a.reason as string}:{}),
    scope:{states:32,samples,groups:[...(groups as string[])]}};
}
/** The native mean `status` values (`meanHorizons`): a computed mean p̄(T), the phase
 * average at T ('time-average'), or none. */
export const CONVERGED_MEAN_STATUSES=['time-average'] as const;
export type MeanStatus=typeof CONVERGED_MEAN_STATUSES[number]|'not-converged'|'not-requested';
export const MEAN_STATUSES:readonly MeanStatus[]=[...CONVERGED_MEAN_STATUSES,'not-converged','not-requested'];
/** The long-time mean p̄(T) at one time T. */
export interface MeanResult {
  /** A mean was computed (its status one of CONVERGED_MEAN_STATUSES). */
  converged:boolean;status:MeanStatus;populations:Record<string,number>|null;
  /** The computed result's estimated population error (null: nothing computed). */
  estimatedError:number|null;
  /** Within the requested tolerance: its bound is within ε. A computed result not within is still
   * shown, with its error above ε. */
  withinTolerance:boolean;
  /** Native full complex long-time mean, row-major in DynamicsResult.states. */
  density?:{real:number[];imag:number[]};
  method?:string;reason?:string;
  /** Slowest relaxation time (us) of the mean run's decaying modes (null: none resolved or
   * reported): p̄(T) is still relaxing at a T shorter than it. */
  slowestRelaxationUs?:number|null;
  /** The time T of p̄(T) (us); undefined when no mean was requested. */
  horizonUs?:number;
}
/** A motion result's distributions along one axis: on one grid (strictly increasing), at some of
 * the sample times -- `samples`, increasing indices into timesUs; a sample with no atom held has no
 * distribution and is not among them -- each the probability at every grid point, summing to one. */
export interface Distributions {grid:number[];samples:number[];probabilities:number[][]}
/** A target's a-priori total in a motion solve's ledger, at the output where it takes most of the target, and the target
 * there; null where no output of its kind has a number (none looked at, or no estimate anywhere: never a stand-in). */
export interface LedgerTotal {error:number;target:number}
/** A motion solve's approximation ledger (`diagnostics.approximations`, adapter.rs `approximations`): the
 * totals of the populations, of T, of the mean velocity and of the push, and each part of the account in the engine's
 * order (the model, the time step, the statistics) -- what it is, its estimated error (its largest over the outputs;
 * null where that part is unread at an output that has an estimate: no number, never zero) and what the engine did
 * about it; `flagged`, when present, says where an output's total error is above a target;
 * `hints`, when present, what the result cannot judge or holds otherwise (an unread error, the 8-state model not
 * holding, a step short of its target, ...): no error above a target, shown apart from `flagged`. */
export interface ApproximationLedger {totals:{population:LedgerTotal|null;temperature:LedgerTotal|null};items:{label:string;estimate:number|null;action:string}[];flagged?:string;hints?:string[];note?:string}
/** The motion of a motion result (ui-design.md §6.20): a single atom in the tweezer moving in 3D,
 * solved semiclassically, its series per lab axis x, y, z (motion.ts MOTION_AXES). At every sample
 * per axis the temperature T = m·Var(v)/k_B (μK) -- under no target, shown with no error -- and n̄ relative to that
 * axis's trap frequency at the trap's bottom (`trapFrequencyKHz`, ω/2π, the one the engine used), m⟨v²⟩/ħω − ½ (⟨v²⟩
 * with the mean velocity in it), both over one trap period of the axis about the sample (motion-text.ts
 * `TEMPERATURE_WINDOW`); the total temperature (T_x + T_y + T_z)/3 with its total error (model, time step and
 * statistics together: the one number the engine stops on), both the engine's; an error null where the engine has
 * none (no look at t = 0, too few atoms held, or unread -- never zero); T and the total T null with their errors
 * where fewer than two atoms are held, n̄ where
 * none is (no estimate: never zero, never the sample before; the ledger's hints name those samples); the
 * probability that the atom has left the trap by then -- its energy above the value far away, unbound, wherever it
 * is (model-notes.ts); whether the sample lies in the method's validated regime
 * (`classical`: k_B T ≥ SEMICLASSICAL_REGIME ħω on every axis; outside it the result is a reference
 * only); per axis the momentum distributions (grid: velocities, m/s) and the position distributions
 * (grid: positions from the focus, μm). Everything but the loss and the photons describes the atom still held. The
 * photons (`photonsPerAtom`, absent in a result made before 2026-12-06): per sample the photons emitted per atom since
 * t = 0 on the D2 line (780 nm) and the D1 line (795 nm), over every atom counted there -- a lost atom with what it
 * emitted until it was lost --, null where no atom is counted; under no target, no error (plot-data.ts
 * `photonData`). Its trajectories and time step, and its approximation ledger. It ran on the CPU, the one device
 * there is. */
export interface MotionResult {
  temperatureUK:(number|null)[][];temperatureTotalUK:(number|null)[];temperatureTotalErrorUK:(number|null)[];
  meanOccupation:(number|null)[][];trapFrequencyKHz:number[];lossProbability:number[];classical:boolean[];
  momentum:Distributions[];position:Distributions[];trajectories:number;timeStepUs:number;
  photonsPerAtom?:{D2:(number|null)[];D1:(number|null)[]};
  approximations:ApproximationLedger;
}
/** The motion block of a result on the grid `timesUs` and the motion entries of its diagnostics,
 * read strictly (rust-solver/src/adapter.rs). */
export function readMotionResult(value:unknown,diagnostics:Record<string,unknown>,timesUs:readonly number[]):MotionResult {
  const invalid=():never=>{throw new Error('Invalid motion result');};
  const samples=timesUs.length;
  const object=(v:unknown,keys:readonly string[],optional:readonly string[]=[]):Record<string,unknown>=>{
    if(!v||typeof v!=='object'||Array.isArray(v)||!keys.every(key=>Object.hasOwn(v,key))||!Object.keys(v).every(key=>keys.includes(key)||optional.includes(key)))invalid();return v as Record<string,unknown>;};
  const series=(v:unknown,length:number,admits:(x:number)=>boolean):number[]=>{if(!Array.isArray(v)||v.length!==length||!v.every(x=>typeof x==='number'&&Number.isFinite(x)&&admits(x)))invalid();return [...(v as number[])];};
  // An error bar: null where the engine has none (t = 0, too few atoms held, or unread: adapter.rs).
  const errors=(v:unknown):(number|null)[]=>{if(!Array.isArray(v)||v.length!==samples||!v.every(x=>x===null||(typeof x==='number'&&Number.isFinite(x)&&x>=0)))invalid();return [...(v as (number|null)[])];};
  // A reading the engine may not have (null): a held atoms' value where too few atoms are held.
  const readings=(v:unknown,admits:(x:number)=>boolean):(number|null)[]=>{if(!Array.isArray(v)||v.length!==samples||!v.every(x=>x===null||(typeof x==='number'&&Number.isFinite(x)&&admits(x))))invalid();return [...(v as (number|null)[])];};
  const text=(v:unknown,empty=false):string=>typeof v==='string'&&(empty||v.trim()!=='')?v:invalid();
  const size=(v:unknown):number=>typeof v==='number'&&Number.isFinite(v)&&v>=0?v:invalid();
  // Distributions: on a strictly increasing grid, at increasing samples (those with an atom held), each a
  // probability vector, its sum one as the population rows' are.
  const distributions=(v:unknown,gridKey:string):Distributions=>{
    const p=object(v,[gridKey,'samples','probabilities']),values=p[gridKey];
    const grid=Array.isArray(values)?series(values,values.length,()=>true):invalid();
    const at=Array.isArray(p.samples)?series(p.samples,p.samples.length,i=>Number.isInteger(i)&&i>=0&&i<samples):invalid();
    if(grid.length<2||grid.some((x,i)=>i>0&&x<=grid[i-1]!)||!at.length||at.some((i,k)=>k>0&&i<=at[k-1]!))invalid();
    const rows=Array.isArray(p.probabilities)&&p.probabilities.length===at.length?p.probabilities.map(row=>series(row,grid.length,x=>x>=0&&x<=1)):invalid();
    if(rows.some(row=>Math.abs(row.reduce((a,b)=>a+b,0)-1)>5e-6))invalid();
    return {grid,samples:at,probabilities:rows};
  };
  const m=object(value,['axis','temperatureUK','temperatureTotalUK','temperatureTotalErrorUK','meanOccupation','trapFrequencyKHz','lossProbability','classical','momentum','position','trajectories','timeStepUs'],['photonsPerAtom']);
  // The photons per atom on each line, cumulative from 0: never negative; absent in an older result (no panel then).
  const photons=m.photonsPerAtom===undefined?undefined:(p=>({D2:readings(p.D2,x=>x>=0),D1:readings(p.D1,x=>x>=0)}))(object(m.photonsPerAtom,['D2','D1']));
  if(photons&&[photons.D2,photons.D1].some(line=>line[0]!==null&&line[0]!==0))invalid();
  function perAxis<T>(v:unknown,read:(x:unknown)=>T):T[]{const o=object(v,MOTION_AXES);return MOTION_AXES.map(a=>read(o[a]));}
  if(m.axis!=='3d'||!Array.isArray(m.classical)||m.classical.length!==samples||!m.classical.every(x=>typeof x==='boolean'))invalid();
  if(!Number.isSafeInteger(m.trajectories)||!((m.trajectories as number)>0)||typeof m.timeStepUs!=='number'||!(m.timeStepUs>0))invalid();
  // The loss: from 0 to 1, never decreasing.
  const loss=series(m.lossProbability,samples,x=>x>=0&&x<=1);if(loss.some((p,i)=>i>0&&p<loss[i-1]!))invalid();
  // The approximation ledger.
  const ledger=object(diagnostics.approximations,['totals','items'],['flagged','hints','note']);
  const totals=object(ledger.totals,['population','temperature']);
  const total=(v:unknown):LedgerTotal|null=>{if(v===null)return null;const t=object(v,['error','target']);return {error:size(t.error),target:size(t.target)};};
  const items=Array.isArray(ledger.items)?ledger.items.map(item=>{const i=object(item,['label','estimate','action']);return {label:text(i.label),estimate:i.estimate===null?null:size(i.estimate),action:text(i.action,true)};}):invalid();
  // Hints: a list of sentences, absent when there is none.
  const hints=ledger.hints===undefined?undefined:Array.isArray(ledger.hints)&&ledger.hints.length?ledger.hints.map(h=>text(h)):invalid();
  return {temperatureUK:perAxis(m.temperatureUK,v=>readings(v,x=>x>=0)),
    temperatureTotalUK:readings(m.temperatureTotalUK,x=>x>=0),temperatureTotalErrorUK:errors(m.temperatureTotalErrorUK),
    meanOccupation:perAxis(m.meanOccupation,v=>readings(v,()=>true)),trapFrequencyKHz:perAxis(m.trapFrequencyKHz,v=>typeof v==='number'&&Number.isFinite(v)&&v>0?v:invalid()),
    lossProbability:loss,classical:[...(m.classical as boolean[])],
    momentum:perAxis(m.momentum,v=>distributions(v,'velocitiesMps')),position:perAxis(m.position,v=>distributions(v,'positionsUm')),
    trajectories:m.trajectories as number,timeStepUs:m.timeStepUs as number,...(photons?{photonsPerAtom:photons}:{}),
    approximations:{totals:{population:total(totals.population),temperature:total(totals.temperature)},items,...(ledger.flagged===undefined?{}:{flagged:text(ledger.flagged)}),...(hints?{hints}:{}),...(ledger.note===undefined?{}:{note:text(ledger.note)})}};
}
/** The steps of a motion solve's pipeline (rust-solver/motion-solve, `motion_solve::Stage`), in their order: the
 * model (the 8 ground states, every excited state folded in), the scout, the pilot and the product, each once. The
 * course draws them as they came and those to come in this order (solve-progress.ts); `readStage` takes a step in any
 * order. */
export const SOLVE_STEPS=['model','scout','pilot','product'] as const;
export type SolveStep=typeof SOLVE_STEPS[number];
/** Where a running motion solve's pipeline stands (rust-solver/src/adapter.rs `stage`), sent as a step begins
 * and as its numbers change: its step; the rung τ (μs) the scout, the pilot or the product runs at (`stepUs`); and,
 * where the engine sends one, a product batch's number from 1, the trajectories in hand, the number it brings the run
 * to and its looks' largest total over its target (`worst`: 1 or below at every look stops the run; absent where it is
 * no number) -- the 8-state engine sends the product's step alone, its batches' numbers coming with its checkpoints.
 * Read for the course of a running solve alone (solve-progress.ts); no part of a result. */
export interface SolveStage {step:SolveStep;stepUs?:number;batch?:{number:number;trajectories:number;want:number;worst?:number};
  /** A stage sent again while its trajectories run (adapter.rs `stage`): its trajectories so far -- the scout's and
   * the pilot's run in the step so far, the product's those its result rests on, from the pilot's level on --, only
   * growing within a step; and in the product the stop's own number (`overTarget`: its chased looks' largest total
   * over target, 1 or below at every one stops the run; absent where one is no number). */
  ran?:{trajectories:number;overTarget?:number}}
/** A stage read strictly: the fields its step has, and no other; a product's batch whole or not at all. */
export function readStage(value:unknown):SolveStage {
  const invalid=():never=>{throw new Error('Invalid solve stage');};
  if(!value||typeof value!=='object'||Array.isArray(value))invalid();
  const s=value as Record<string,unknown>,step=s.step as SolveStep;
  if(!SOLVE_STEPS.includes(step))invalid();
  const ruled=step!=='model',batched=step==='product'&&Object.hasOwn(s,'batch'),counted=ruled&&Object.hasOwn(s,'ran');
  const keys=['step',...(ruled?['stepUs']:[]),...(batched?['batch','trajectories','want']:[]),...(counted?['ran']:[])];
  if(!keys.every(key=>Object.hasOwn(s,key))||!Object.keys(s).every(key=>keys.includes(key)||(batched&&key==='worst')||(counted&&step==='product'&&key==='overTarget')))invalid();
  if(!ruled)return {step};
  const tau=s.stepUs;if(typeof tau!=='number'||!Number.isFinite(tau)||!(tau>0))invalid();
  const count=(v:unknown,least:number):number=>Number.isSafeInteger(v)&&(v as number)>=least?v as number:invalid();
  const ratio=(v:unknown):number|undefined=>v===undefined?undefined:typeof v==='number'&&Number.isFinite(v)&&v>=0?v:invalid();
  const overTarget=ratio(s.overTarget);
  const ran=counted?{ran:{trajectories:count(s.ran,0),...(overTarget===undefined?{}:{overTarget})}}:{};
  if(!batched)return {step,stepUs:tau as number,...ran};
  const number=count(s.batch,1),trajectories=count(s.trajectories,1),want=count(s.want,trajectories+1),worst=ratio(s.worst);
  return {step,stepUs:tau as number,batch:{number,trajectories,want,...(worst===undefined?{}:{worst})},...ran};
}
export interface DynamicsResult {
  states:Level[];timesUs:number[];populations:Record<string,number[]>;totalExcited:number[];
  activeLaserIds:string[];mean:MeanResult;
  /** A motion solve's motion; a motion result has no long-time mean. Its populations are P, the
   * probabilities that the atom is held and in each state, as the engine gives them and books their
   * error: with the loss L (`motion.lossProbability`, 丢失) they add up to one. */
  motion?:MotionResult;
  /** The mean at every standard time T (MEAN_HORIZONS_US order), all from the one mean run;
   * the requested T's is `mean` itself. Absent when no mean was requested. */
  horizonMeans?:MeanResult[];
  /** The solve's wall time so far (ms), and on a checkpoint its run's estimate of the wall time
   * left until the final result (ms; absent before the run's history supports one). */
  metrics:{totalMs:number;estimatedRemainingMs?:number};
  validation:{maxTraceError:number;minPopulation:number};
  /** Estimated error of returned populations and all declared groups only. */
  populationAccuracy?:PopulationAccuracy;
  /** The finite trajectory's method; a mean-only result has none. */
  method?:string;
}
