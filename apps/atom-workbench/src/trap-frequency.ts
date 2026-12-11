// The tweezer's trap frequencies and depth in its inspector, greyed under its beam's rows (ui-design.md §6.21), computed
// by the page from the scene as it stands: the tweezer alone at its focus. Its depth U0 is the static light shift the
// levels chart draws for it (spectroscopy.ts: D1/D2 rotating and counter-rotating, the states outside the model and the
// Rb+ core, all orders) of the chief initial ground state -- the one of largest initial population, the first of equal
// ones in the model's order, as the motion engine takes the reference state of its trap (rust-solver motion-solve
// setup.rs `chief_of`) --, at the scene's field. Its frequencies are the paraxial Gaussian beam's curvature at the focus
// (the engine's beam, motion-atom field.rs): k = 4U0/w0^2 across the beam, 2U0/z_R^2 along it, z_R = k_l w0^2/2,
// turned onto the lab axes, w_a = sqrt(K_aa/m). The trap the motion solve reports adds the other light's shift.
import type {DynamicsSettings,Scene,TemperatureUnit} from './types.js';
import {resolveInitialState} from './types.js';
import {RB87,laserFrequencyMHz} from './physics.js';
import {laserWaistUm} from './laser-intensity.js';
import {directionVector} from './direction.js';
import {MOTION_FRAME} from './motion.js';
import {spectroscopyAnalysis,staticModelBackground} from './spectroscopy.js';
import {initialPopulations} from './full-master-model.js';
import {tweezerRefusal} from './tweezer.js';
import {MHZ_PER_MK} from './frequency-value.js';
import {TEMPERATURE_UK} from './temperature.js';

/** The tweezer's trap: w/2pi on the lab axes x, y, z (kHz) and its depth U0/k_B (uK). */
export type Trap={kHz:readonly number[];depthUK:number};
/** The trap, or why there is none. */
export type TrapReading=Trap|{refusal:string};
/** What the rows are: their tip. */
export const TRAP_TIP='光镊单独（不含其它光）在焦点处的各轴阱频 ω/2π，参考态为初态中布居最大的基态。';
/** What the depth's row is: its tip. */
export const TRAP_DEPTH_TIP='光镊单独（不含其它光）在焦点处的阱深 U₀/k_B，参考态为初态中布居最大的基态。';
/** The depth's units; the first is the one shown first. */
export const TRAP_DEPTH_UNITS:readonly TemperatureUnit[]=['mK','μK'];
const H=6.62607015e-34,C=299792458;

/** One axis's frequency (kHz, `axis` 0, 1, 2 for x, y, z), or null where there is no trap. */
export function trapKHz(reading:TrapReading,axis:number):number|null{return 'kHz' in reading?reading.kHz[axis]!:null;}
/** The depth in `unit`, or null where there is no trap. */
export function trapDepth(reading:TrapReading,unit:TemperatureUnit):number|null{return 'depthUK' in reading?reading.depthUK/TEMPERATURE_UK[unit]:null;}
/** Why there is no trap, or `tip` where there is one. */
export function trapReason(reading:TrapReading,tip:string):string{return 'refusal' in reading?reading.refusal:tip;}

/** The reference state of the trap: the ground state of largest initial population, the first of equal ones in the
 * model's basis order (motion-solve setup.rs `chief_of`), its id. */
export function chiefState(scene:Scene,settings:DynamicsSettings):string{
  const levels=staticModelBackground(scene).levels,populations=initialPopulations(resolveInitialState(settings),levels);
  let chief=-1;levels.forEach((level,i)=>{if(level.manifold==='ground'&&populations[i]!>0&&(chief<0||populations[i]!>populations[chief]!))chief=i;});
  if(chief<0)throw new Error('初态不在基态上，光镊的阱没有参考态。');
  return levels[chief]!.id;
}
/** The last trap computed and what it was computed from: the inspector's four rows read one computation. */
let last:{key:string;reading:TrapReading}|undefined;
/** The tweezer's trap of a scene (see the head of this file), or why there is none: the tweezer off or dark
 * (tweezer.ts `tweezerRefusal`), too near a resonance for a static shift (the levels chart's rule, spectroscopy.ts
 * `STATIC_MIXING_LIMIT`, `OUTSIDE_GAP_MHZ`), or repulsive. Kept for the inputs it depends on: the field, the light (the
 * other lasers set the model basis the chief state is read in) with what their frequencies follow, and the initial
 * state. */
export function tweezerTrap(scene:Scene,settings:DynamicsSettings):TrapReading{
  const key=JSON.stringify([scene.fields,scene.tweezer,scene.lasers,scene.referenceFrequencies,scene.references,settings.initialStateId,settings.initialState]);
  if(last?.key!==key)last={key,reading:computedTrap(scene,settings)};
  return last.reading;
}
function computedTrap(scene:Scene,settings:DynamicsSettings):TrapReading{
  try{
    const refusal=tweezerRefusal(scene);if(refusal)return {refusal};
    const beam=scene.tweezer.beam,chief=chiefState(scene,settings);
    // The tweezer alone: its static shift is the only one the analysis draws.
    const alone:Scene={...scene,lasers:scene.lasers.map(l=>({...l,showLightShift:false})),tweezer:{...scene.tweezer,beam:{...beam,showLightShift:true}}};
    const analysis=spectroscopyAnalysis(alone,undefined,false),spectroscopy=analysis.spectroscopy!;
    if(spectroscopy.status==='unresolved')return {refusal:`光镊的静态光移不成立：${spectroscopy.warnings?.[0]??''}`};
    const depthMHz=-(analysis.ground.find(level=>level.id===chief)!.starkShiftMHz!);
    if(!(depthMHz>0))return {refusal:'光镊不约束原子：参考态在焦点处的光移是排斥的。'};
    const waist=laserWaistUm(beam)*1e-6,rayleigh=Math.PI*laserFrequencyMHz(beam)*1e6*waist*waist/C,depthJ=depthMHz*1e6*H;
    const across=4*depthJ/(waist*waist),along=2*depthJ/(rayleigh*rayleigh),k=directionVector(scene.fields,beam.direction);
    const n=MOTION_FRAME.map(axis=>axis[0]*k[0]+axis[1]*k[1]+axis[2]*k[2]);
    return {kHz:n.map(c=>Math.sqrt((across*(1-c*c)+along*c*c)/RB87.massKg)/(2*Math.PI)/1e3),depthUK:depthMHz/MHZ_PER_MK*1e3};
  }catch(error){return {refusal:error instanceof Error?error.message:String(error)};}
}
