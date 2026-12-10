// The tweezer's trap frequencies in its inspector, greyed under its beam's rows (ui-design.md §6.21), live as the scene is
// edited: the engine's own trap search (rust-solver motion-solve setup.rs `tweezer_trap`) on the trap light alone, for
// the reported trap's reference state -- the tweezer's trap, before any solve; the trap a solve reports adds the other
// light's shift. Asked after a pause in the edits, one request at a time; an answer for inputs that have changed since is
// never shown.
import {solveRefusal} from './tweezer.js';
import type {DynamicsSettings,Scene} from './types.js';

/** The pause after the last edit before the trap is asked for (ms). */
export const TRAP_PAUSE_MS=150;
/** The tweezer's trap: ω/2π on the lab axes x, y, z (kHz), or why there is none. */
export type TrapReading={kHz:readonly number[]}|{refusal:string};
/** What the rows are: their tip. */
export const TRAP_TIP='光镊单独的阱（不含其它光的光移）：参考态（初态中布居最大的基态）在阱底处的各轴阱频 ω/2π。求解后报告的阱含其它光。';

/** One axis's frequency (kHz, `axis` 0, 1, 2 for x, y, z), or null where there is no trap or none yet. */
export function trapKHz(reading:TrapReading|undefined,axis:number):number|null{
  return reading&&'kHz' in reading?reading.kHz[axis]!:null;
}

export class TrapFrequencies {
  /** What is shown: the last answer (none before the first) -- the frequencies, or why there is no trap. */
  reading:TrapReading|undefined;
  /** The inputs have changed since `reading`'s: shown dimmed until their own answer. */
  pending=false;
  /** The inputs as they stand: their key and what is asked with them. */
  private wanted:{key:string;scene:Scene;settings:DynamicsSettings}|undefined;
  /** The key of the request in flight, and of what is shown. */
  private asking:string|undefined;private shown:string|undefined;
  private timer=0;
  /** `ask` the engine's trap of a scene (solver-client.ts `trap`): the frequencies, or a rejection with its reason.
   * `changed`: `reading` or `pending` has changed (the rows re-read them). */
  constructor(private readonly ask:(scene:Scene,settings:DynamicsSettings)=>Promise<readonly number[]>,private readonly changed:()=>void=()=>{}){}
  /** The scene as it now stands, `key` what its trap depends on (dynamics-cache-key.ts `trapInputsKey`). A scene
   * without a tweezer to hold the atom (tweezer.ts `solveRefusal`), or whose inputs cannot be read, asks for nothing
   * and says why at once. */
  update(scene:Scene,settings:DynamicsSettings,key:(scene:Scene,settings:DynamicsSettings)=>string):void{
    let inputs:string,refusal='';
    try{inputs=key(scene,settings);refusal=solveRefusal(scene);}catch(error){refusal=error instanceof Error?error.message:String(error);inputs=`refused:${refusal}`;}
    if(inputs===this.wanted?.key)return;
    clearTimeout(this.timer);this.timer=0;
    this.wanted={key:inputs,scene:structuredClone(scene),settings:structuredClone(settings)};
    if(refusal){this.show({refusal},inputs);return;}
    // Back to the inputs shown (an edit undone before its pause ended): their reading stands.
    const pending=inputs!==this.shown;
    if(pending!==this.pending){this.pending=pending;this.changed();}
    if(!pending)return;
    this.timer=window.setTimeout(()=>{this.timer=0;void this.next();},TRAP_PAUSE_MS);
  }
  /** Asks for the inputs as they stand, unless asked already or a request is in flight (its end asks again). */
  private async next():Promise<void>{
    const wanted=this.wanted;
    if(!wanted||this.asking!==undefined||this.timer||wanted.key===this.shown)return;
    this.asking=wanted.key;
    let reading:TrapReading;
    try{reading={kHz:await this.ask(wanted.scene,wanted.settings)};}catch(error){reading={refusal:error instanceof Error?error.message:String(error)};}
    this.asking=undefined;
    if(this.wanted?.key===wanted.key)this.show(reading,wanted.key);else void this.next();
  }
  private show(reading:TrapReading,key:string):void{
    this.shown=key;this.pending=false;this.reading=reading;this.changed();
  }
}
