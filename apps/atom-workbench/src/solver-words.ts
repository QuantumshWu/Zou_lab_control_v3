// The solver's words in the workbench's vocabulary.  The native result keeps
// its own (English) status names and method sentences; only what is shown is
// translated here, so the result contract and its validation are untouched.
import {formatNumber} from './format.js';

/** Sentences the native solver is known to write (rust-solver/src/lattice_core_adapter.rs and
 * motion_adapter.rs; rust-solver/motion), and the client's own: each as one short line, for 详情 and the status line.
 * A result's method sentence is not shown and has no words here. */
const SENTENCES:Record<string,string>={
  'Phase average at the horizon (horizonUs) of the full driven Lindblad equation from the specified initial density: the state at T with only its fast oscillations (beats, optical micromotion) averaged out, not a time-independent density.':
    'T 时刻的相位平均（只平均掉快振荡）。',
  'State at the horizon (horizonUs) of the undriven Lindblad equation from the specified initial density, its optical coherences averaged out in the laboratory frame.':
    '无驱动时 T 时刻的态。',
  'Cancelled.':'已取消。',
  'The trajectory duration must be a positive finite time':'时长应为正的有限值。',
  'meanHorizonUs must be 1e5 or 1e6 us (100 ms or 1 s)':'T 只能是 100 ms 或 1 s。',
  'A motion request is a trajectory alone: meanOnly and includeMean are false':'运动只算时间演化，不算长期布居。',
  'Returned population probabilities failed fixed trace/initial checks':'布居检查未通过：各态之和（运动结果里加上丢失）不是 1，或初始时刻与初态不符。',
};
/** What a mean's reason adds when its bound is above the tolerance (lattice_core_adapter.rs `OUTSIDE`). */
const OUTSIDE=' Not converged: its error estimate (estimatedError) is above the tolerance, so the populations are an estimate.';
const OUTSIDE_WORDS='未收敛：误差高于目标。';
/** A number the solver wrote (Rust {:e} or plain), as the workbench writes numbers. */
const num=(text:string):string=>{const value=Number(text);return Number.isFinite(value)?formatNumber(value,{digits:3}):text;};
/** Why a run stopped (rust-solver population-core lattice/pipeline.rs). */
const WHY:readonly [RegExp,(...groups:string[])=>string][]=[
  [/^the space stopped growing after (\d+) solves$/,n=>`空间在 ${n} 次求解后不再增长`],
  [/^the basis memory was spent after (\d+) solves$/,n=>`内存在 ${n} 次求解后用尽`],
  [/^the solve budget \((\d+)\) was spent$/,n=>`求解次数用满（${n} 次）`],
];
const why=(text:string):string=>{for(const [pattern,words] of WHY){const match=pattern.exec(text);if(match)return words(...match.slice(1));}return text;};
/** Reasons the native solver formats (pipeline.rs, lattice_core_adapter.rs). */
const PATTERNS:readonly [RegExp,(...groups:string[])=>string][]=[
  [/^Stopped because (.+?): the best checkpoint \((\d+) solves\) has an error estimate of (\S+) against the tolerance (\S+?)(?:; (\d+) of (\d+) samples above it, t = (\S+) to (\S+) us)?(?:; (\d+) mean output\(s\) above it)?$/,
    (reason,_n,bound,tolerance,over,samples,from,to,means)=>[`${why(reason)}：误差 ${num(bound)}，目标 ${num(tolerance)}`,
      ...(over?[`${over}/${samples} 个采样点超标（t = ${from===to?num(from):`${num(from)}–${num(to)}`} µs）`]:[]),...(means?[`${means} 个长期布居超标`]:[])].join('；')+'。'],
  [/^Checkpoint at (\d+) solves: the error estimate is (\S+) against the tolerance (\S+); the run continues$/,
    (n,bound,tolerance)=>`第 ${n} 次求解：误差 ${num(bound)}，目标 ${num(tolerance)}。`],
  [/^The mean's error estimate is (\S+), at least 1: it carries no information, so no populations are shown$/,
    bound=>`长期布居的误差 ${num(bound)} 不小于 1，不显示。`],
  [/^Far shell at (\S+) rad\/us is not separated from L0's spectrum \(\|L0\| <= (\S+) rad\/us\): not solved$/,
    (at,bound)=>`未求解：远失谐光的组合（${num(at)} rad/µs）落入近共振谱（≤ ${num(bound)} rad/µs）。`],
  [/^The far shell of this request would need about (\S+) GB, above its (\S+) GB share of the memory budget: not solved$/,
    (need,budget)=>`未求解：远失谐部分约需 ${need} GB 内存，上限 ${budget} GB。`],
  [/^The lattice of this request has (\d+) modes and would need about (\S+) GB, above the (\S+) GB memory budget: not solved$/,
    (modes,need,budget)=>`未求解：${modes} 个模式约需 ${need} GB 内存，上限 ${budget} GB。`],
  [/^The trajectory duration is limited to 10 s \(requested (\S+) s\)$/,seconds=>`时长最长 10 s（请求 ${num(seconds)} s）。`],
  [/^A trajectory has 2 to (\d+) samples \(requested (\d+)\)$/,(most,samples)=>`采样点数应为 2 至 ${most}（请求 ${samples}）。`],
  [/^An output time is at most (\S+) us \(10 s; requested (\S+) us\)$/,(_most,requested)=>`输出时刻最长 10 s（请求 ${num(requested)} µs）。`],
  // The motion adapter's hint of lost checkpoints (motion_adapter.rs `lost_checkpoints`): its first reason in these words.
  [/^(\d+) 个中间结果没有生成（首个原因：(.+)），(计算中途的显示因此少了这些更新；最终结果不受影响)$/,(n,reason,rest)=>`${n} 个中间结果没有生成（首个原因：${solverText(reason).replace(/。$/,'')}），${rest}`],
];
/** A solver sentence in Chinese; one this table does not know is shown as written. */
export function solverText(text:string):string{
  const trimmed=text.trim(),known=SENTENCES[trimmed];if(known)return known;
  if(trimmed.endsWith(OUTSIDE)){const base=solverText(trimmed.slice(0,-OUTSIDE.length));if(base!==trimmed.slice(0,-OUTSIDE.length))return base+OUTSIDE_WORDS;}
  for(const [pattern,words] of PATTERNS){const match=pattern.exec(trimmed);if(match)return words(...match.slice(1));}
  return text;
}
