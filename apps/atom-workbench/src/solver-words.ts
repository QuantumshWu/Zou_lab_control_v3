// The solver's words in the workbench's vocabulary.  The native result keeps
// its own (English) status names and method sentences; only what is shown is
// translated here, so the result contract and its validation are untouched.
import {formatNumber} from './format.js';

/** Sentences the native solver is known to write (rust-solver/src/adapter.rs, motion-atom/src/request.rs), and the
 * client's own: each as one short line, for 详情 and the status line. A result's method sentence is not shown and has
 * no words here. */
const SENTENCES:Record<string,string>={
  'Cancelled.':'已取消。',
  'The trajectory duration must be a positive finite time':'时长应为正的有限值。',
  'A motion request is a trajectory alone: meanOnly and includeMean are false':'运动只算时间演化，不算长期布居。',
};
/** A number the solver wrote (Rust {:e} or plain), as the workbench writes numbers. */
const num=(text:string):string=>{const value=Number(text);return Number.isFinite(value)?formatNumber(value,{digits:3}):text;};
/** Reasons the native solver formats (motion-atom/src/request.rs, adapter.rs). */
const PATTERNS:readonly [RegExp,(...groups:string[])=>string][]=[
  [/^The trajectory duration is limited to 10 s \(requested (\S+) s\)$/,seconds=>`时长最长 10 s（请求 ${num(seconds)} s）。`],
  [/^A trajectory has 2 to (\d+) samples \(requested (\d+)\)$/,(most,samples)=>`采样点数应为 2 至 ${most}（请求 ${samples}）。`],
  // The motion adapter's hint of lost checkpoints (adapter.rs `lost_checkpoints`): its first reason in these words.
  [/^(\d+) 个中间结果没有生成（首个原因：(.+)）$/,(n,reason)=>`${n} 个中间结果没有生成（首个原因：${solverText(reason).replace(/。$/,'')}）`],
];
/** A solver sentence in Chinese; one this table does not know is shown as written. */
export function solverText(text:string):string{
  const trimmed=text.trim(),known=SENTENCES[trimmed];if(known)return known;
  for(const [pattern,words] of PATTERNS){const match=pattern.exec(trimmed);if(match)return words(...match.slice(1));}
  return text;
}
