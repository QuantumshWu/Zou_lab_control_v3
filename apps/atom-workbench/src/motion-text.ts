// The words a motion result's plots are read with (ui-design.md §6.20): what a T averages over, who the photon
// counts average over, what n̄ is relative to, and a length in the unit that fits it. The plots themselves are
// the plot engine's (plot-panels.ts), their Datasets plot-data.ts's.
import type {MotionResult} from './solver-types.js';
import {MOTION_AXES} from './motion.js';
import {formatNumber} from './format.js';

/** Length units (in μm), largest first. */
const LENGTH_UNITS:readonly (readonly [string,number])[]=[['μm',1],['nm',1e-3]];
/** What a T is an average over (rust-solver/motion estimate.rs `half_window`, SPEC §1.7): the window about the output's
 * time t, one trap period of the axis, cut at t = 0 and kept centred there -- from 0 to 2t while t is under half a
 * period; t = 0 itself is that instant. */
export const TEMPERATURE_WINDOW='各轴一个阱周期内的平均；t 不到半个周期时取 0 到 2t';
/** Who the photon counts average over (rust-solver/motion-solve tally.rs `photons`): every atom counted at the
 * sample, an atom lost before it with the photons it had emitted until it was lost. */
export const PHOTON_AVERAGE='每个原子平均，含已丢失的';
/** What n̄ is and the trap frequency the engine used along each axis (n̄ is relative to it). */
export function occupationWords(motion:MotionResult):string{
  return `平均振动量子数 n̄ = m⟨v²⟩/ħω − ½（各轴阱底处的阱频 ω/2π：${MOTION_AXES.map((axis,k)=>`${axis} ${formatNumber(motion.trapFrequencyKHz[k]!,{digits:4})}`).join('、')} kHz）`;
}
/** A length (μm) in the unit that fits it. */
export function lengthText(um:number):string{
  const magnitude=Math.abs(um),[name,size]=LENGTH_UNITS.find(([,size])=>magnitude>=size)??LENGTH_UNITS.at(-1)!;
  return `${formatNumber(um/size,{digits:4})} ${name}`;
}
