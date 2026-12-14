// The words a population reads in (ui-design.md §6.16): a population as a percentage, what a result's time
// samples are, and what a sample outside a motion result's validated regime is. The populations' plot itself is
// the plot engine's (plot-panels.ts).
import {timeDisplayUnit} from './duration.js';
import {SEMICLASSICAL_REGIME} from './solver-types.js';

/** What a motion result's samples outside its validated regime are (ui-design.md §6.20). */
export const REFERENCE_WORDS=`半经典方法的验证范围之外（各轴 k_BT ≥ ${SEMICLASSICAL_REGIME}ħω 才验证过）：仅供参考`;
export function populationValue(p:number):string {
  if(!Number.isFinite(p))return '—';
  const rounded=Math.round(p*10000)/100;
  return `${Object.is(rounded,-0)?'0.00':rounded.toFixed(2)}%`;
}
/** The widest a population reads (it lies between 0 and 1, or is not known): a population's readout keeps their room. */
export const POPULATION_WIDEST=[populationValue(1),populationValue(NaN)];
function digits(n:number):string{return String(Number(n.toPrecision(6)));}
export function populationSamplingInfo(result:{timesUs:readonly number[]}):string {
  if(result.timesUs.length<2)return '没有时间演化采样。';
  const intervals=result.timesUs.slice(1).map((t,i)=>t-result.timesUs[i]!),min=Math.min(...intervals),max=Math.max(...intervals);
  if(!Number.isFinite(min)||min<=0)return '时间采样无效。';
  const unit=timeDisplayUnit(max);
  const uniform=max-min<=Math.max(1e-14,max*1e-8),spacing=uniform?`Δt = ${digits(max*unit.factor)} ${unit.name}`:`Δt = ${digits(min*unit.factor)}–${digits(max*unit.factor)} ${unit.name}（非均匀）`;
  return `${result.timesUs.length} 个实际求解采样；${spacing}。连线仅连接样点，不推断未采样的运动。`;
}
