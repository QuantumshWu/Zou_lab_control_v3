// 扫描, a page of its own (ui-design.md §6.25): the lab's scan plan editor (apps/desktop/ui scan_plan.ts) over the
// scene's knobs, Start and Stop, and how far the scan is. The plan is the scene's (`scene.scan`); what it plays is
// read by the program (plot-panels.ts `ask`); a scan's points are solved in batches on a solver client of its own,
// each committed to the scan's Datasets as it finishes, in whatever order they finish (scan.ts).
import {command} from '../../desktop/ui/src/fluent/button.js';
import {element} from '../../desktop/ui/src/fluent/dom.js';
import {ScanPlanEditor,firstSweep,type Facts,type Port} from '../../desktop/ui/src/views/node_editors/scan_plan.js';
import type {LogicRow} from '../../desktop/ui/src/workbench.js';
import type {ScanDocument,Scene} from './types.js';
import type {ScanPlotAxis} from './plot-data.js';
import type {Plots} from './plot-panels.js';
import {DynamicsClient} from './solver-client.js';
import {scanParameters,type ScanParameter} from './scan-parameters.js';
import {CourseStrip,scanCourseView,type Course,type CourseView} from './solve-progress.js';
import {remainingWords} from './format.js';
import {UNREAD} from './accuracy.js';
import {offeredPlan,pointShortfall,runScan,scanCurves,scanEvents,scanPlotAxes,scanSignals,scannedPorts,toggledPlan,type ScanPreview} from './scan.js';

/** What the page gives the section: the scene, the plots, the names a plot shows for the population curves, and
 * what it does when the plan changed (the fields' badges follow) and when a scan's state did (its page follows). */
export interface ScanHost {scene():Scene;plots:Plots;curveLabels():Record<string,string>;planChanged():void;scanChanged():void;
  /** A scan is about to run: what of the page's must not run beside it stops. */
  starting():void}
/** A scan as it stands: its axes as the plots have them, whether it had motion, its points and how many ended
 * (those without a result with why -- `problems` --, and those whose result falls short with how and why -- `short`,
 * scan.ts pointShortfall: an error beyond its target, one unread, or both), and whether it still runs. */
export interface ScanState {axes:ScanPlotAxis[];motion:boolean;total:number;done:number;problems:string[];short:{words:string;beyond:boolean;unread:boolean}[];running:boolean;
  /** The points under way, by their row: each with its values in words, its course as a single solve keeps one, and
   * its latest checkpoint's estimate of the time left (ms) with when it came. */
  under:Map<number,{label:string;course:Course;left?:{ms:number;at:number}}>}

const EMPTY='{"axes":[]}';
const NO_PLAN:ScanPreview={rows:[],axis_facts:[],axes:[],shape:[],point_count:0,problem:''};

export class ScanSection {
  readonly root=element('section','scan-section');
  private readonly editor=new ScanPlanEditor(values=>this.write(String(values.plan)),false,false);
  private readonly start=command('开始扫描',()=>this.run(),{role:'primary'});
  private readonly stop=command('停止',()=>this.halt());
  private readonly progress=element('span','scan-progress');
  /** The scan's course, beside its commands: the single solve's strip (solve-progress.ts), a node a point. */
  private readonly course=new CourseStrip();
  private readonly hint=element('p','scan-hint','在参数框的扫描槽上点一下，把它交给扫描');
  /** The plan text last read by the program, with its reading; the text being read now. */
  private read:{text:string;preview:ScanPreview}={text:EMPTY,preview:NO_PLAN};
  private asked='';
  private revision=0;
  private epoch=0;
  private stopped:(()=>void)|undefined;
  /** The scan's own solver client: the page's long-time mean (its own worker) may be solved beside a scan; an
   * evolution never is (the host's `starting`, and its 开始计算 off while a scan runs). */
  private readonly solver=new DynamicsClient();
  state:ScanState|undefined;

  constructor(private readonly host:ScanHost){
    const commands=element('div','scan-commands');commands.append(this.start.root,this.stop.root,this.progress,this.course.root);
    this.course.root.classList.add('scan-course');
    this.root.append(this.hint,this.editor.root,commands);
  }
  private text():string{const plan=this.host.scene().scan;return plan?JSON.stringify(plan):EMPTY;}
  /** The knobs given to the scan besides the plan's own: the fields whose scan slot was clicked (the page's, not the
   * scene file's: a scene read from a file offers what its plan steps). */
  private readonly given=new Set<string>();
  /** Whether `port` is offered to the plan: its field's scan slot is on. As a pulse field's Scan switch offers it to
   * the lab's plan editor, the plan chooses among the offered knobs alone. */
  scanned(port:string):boolean{return this.given.has(port)||scannedPorts(this.host.scene().scan).includes(port);}
  /** The scan slot of a field: its knob is offered to the plan, or taken back -- off the plan too where it steps it. */
  toggle(port:string):void{
    const scene=this.host.scene();if(!scanParameters(scene).some(item=>item.port===port)||this.state?.running)return;
    if(!this.scanned(port)){this.given.add(port);this.host.planChanged();this.refresh();return;}
    if(scannedPorts(scene.scan).includes(port))this.assign(toggledPlan(scene.scan,port,()=>{throw new Error('unreachable: the port is on the plan');}));
    this.given.delete(port);this.host.planChanged();this.refresh();
  }
  private write(text:string):number{this.assign((JSON.parse(text) as ScanDocument).axes.length?JSON.parse(text) as ScanDocument:undefined);return this.revision;}
  private assign(plan:ScanDocument|undefined):void{
    // A knob the plan steps stays offered when its axis goes (as a pulse field's Scan switch stays on): its slot takes it back.
    const scene=this.host.scene();for(const port of scannedPorts(scene.scan))this.given.add(port);
    if(plan)scene.scan=plan;else delete scene.scan;
    this.revision++;this.host.planChanged();this.refresh();
  }
  /** A new scene: the last scan is over and its editor's memory gone. */
  reset():void{this.halt();this.given.clear();this.state=undefined;this.epoch++;this.revision=0;this.read={text:EMPTY,preview:NO_PLAN};this.asked='';this.refresh();}

  private port(knob:ScanParameter):Port{
    let current:number|null=null;try{const value=knob.read();if(Number.isFinite(value))current=value;}catch{/* a knob whose scene does not resolve stands nowhere */}
    return {port:knob.port,label:knob.leaf,unit:knob.unit,lo:knob.lo,hi:knob.hi,group:knob.owner||'Run',leaf:knob.leaf,current,grid:null,display_unit:knob.unit,
      units:knob.units.map(([symbol,decade])=>[symbol,decade]),limits:{},currents:{},families:Object.fromEntries(knob.units.map(([symbol])=>[symbol,knob.family||symbol]))};
  }
  /** The section as the scene now is: a plan stepping a knob the scene no longer has loses it; a plan not yet
   * read is read; the editor shows the plan with the last reading that is of it. */
  refresh():void{
    const scene=this.host.scene(),knobs=scanParameters(scene),plots=this.host.plots;
    const kept=offeredPlan(scene.scan,knobs.map(knob=>knob.port));
    if(JSON.stringify(kept)!==JSON.stringify(scene.scan)){this.assign(kept);return;}
    const text=this.text();
    if(text===EMPTY)this.read={text,preview:NO_PLAN};
    else if(text!==this.read.text&&text!==this.asked&&plots.connected){
      this.asked=text;
      plots.ask({action:'scan_plan',document:JSON.parse(text)}).then(answer=>({text,preview:answer as ScanPreview}),error=>({text,preview:{...NO_PLAN,problem:error instanceof Error?error.message:String(error)}}))
        .then(read=>{if(this.asked!==read.text)return;this.asked='';this.read=read;this.refresh();this.host.scanChanged();});
    }
    const current=this.read.text===text,preview=this.read.preview,running=!!this.state?.running;
    const facts:Facts={editor:'scan_plan',manages:['plan'],families:{pulse:'pulse:param:',api:'api:',device:'device:',manual:'manual:'},host_advanced:[],ports:knobs.filter(knob=>this.scanned(knob.port)).map(knob=>this.port(knob)),
      withheld:{},unoffered:{},summary:current&&preview.point_count?`${preview.shape.length>1?`${preview.shape.join(' × ')} = `:''}${preview.point_count} points`:'',
      rows:preview.rows as Facts['rows'],axis_facts:preview.axis_facts as Facts['axis_facts'],plan_source:this.read.text,problem:current?preview.problem:'',api:null};
    const row={node_id:`atom-scan-${this.epoch}`,name:'Scan',type_id:'atom-scan',node_kind:'task',draft_revision:this.revision,values:{plan:text},controls:[],source_signal:null,source_label:null,
      source_choices:[],device_keys:{},artifact_inputs:{}} as unknown as LogicRow;
    this.editor.update(row,facts,running?'A scan is running':'');
    const ready=current&&!preview.problem&&!!preview.points?.length&&plots.connected;
    this.start.hidden=running||text===EMPTY;this.start.disabled=!ready;this.stop.hidden=!running;
    // While it runs the course says how many points ended; the count stands here once it is over. Beside it the points
    // with no result, those with an error beyond its target and those with one unread, each kind by its number (a point
    // with both is in both); which and why in the tooltip.
    const state=this.state,count=(n:number,words:string)=>n?[`${words} ${n}`]:[];
    const marks=state?[...count(state.problems.length,'无效'),...count(state.short.filter(s=>s.beyond).length,'超出目标'),...count(state.short.filter(s=>s.unread).length,UNREAD)]:[];
    const words=!state?'':[...(running?[]:[`${state.done}/${state.total}`]),...marks].join(' · ');
    if(this.progress.textContent!==words)this.progress.textContent=words;
    const why=state?[...state.problems,...state.short.map(s=>s.words)].join('\n'):'';if(this.progress.title!==why)this.progress.title=why;
    this.course.show(this.courseView());
    this.root.querySelector<HTMLElement>('.scan-commands')!.hidden=text===EMPTY&&!state;
    // Nothing offered and nothing planned: the editor has nothing to choose from, and the page says how to offer.
    const none=text===EMPTY&&!facts.ports.length;this.editor.root.hidden=none;this.hint.hidden=!none;
  }

  /** The running scan's course (none when no scan runs). */
  private courseView():CourseView|undefined{
    const state=this.state;if(!state?.running)return undefined;
    return scanCourseView([...state.under].sort(([a],[b])=>a-b).map(([row,point])=>({key:String(row),label:point.label,course:point.course})),state.done,state.total,performance.now());
  }
  /** The status line's words while a scan runs: how many points ended, and the time left where every point that has
   * not ended is under way and has said its own (the points of a batch run side by side: the longest of them). */
  status():{words:string;changesInMs?:number}|undefined{
    const state=this.state;if(!state?.running)return undefined;
    const now=performance.now(),lefts=[...state.under.values()].map(point=>point.left&&point.left.ms-(now-point.left.at));
    const all=state.under.size>0&&state.done+state.under.size===state.total&&lefts.every((ms):ms is number=>ms!==undefined);
    const left=all?remainingWords(Math.max(1,...lefts as number[]),0):undefined;
    return {words:['扫描中',`${state.done}/${state.total} 点`,...(left?.words?[left.words]:[])].join(' · '),changesInMs:left?.changesInMs??1000};
  }
  /** Start: the scene and the plan as they are now, every point of the plan, each solved as a single solve is --
   * whatever the page shows. */
  private run():void{
    const text=this.text(),preview=this.read.preview;
    if(this.state?.running||this.read.text!==text||preview.problem||!preview.points?.length)return;
    this.host.starting();
    const scene=structuredClone(this.host.scene()),motion=scene.dynamics.motion.enabled,curves=scanCurves(scene.dynamics),knobs=scanParameters(scene),plots=this.host.plots;
    const axes=scanPlotAxes(preview,knobs),state:ScanState={axes,motion,total:preview.points.length,done:0,problems:[],short:[],running:true,under:new Map()};
    let stopped=false;
    this.state=state;this.stopped=()=>{stopped=true;};
    plots.scan({begin:scanSignals(axes,motion,curves,this.host.curveLabels())});
    const where=(values:readonly number[])=>axes.map((axis,k)=>`${axis.label} = ${values[k]}${axis.unit?` ${axis.unit}`:''}`).join(', ');
    // A batch has at most one point per logical processor of this machine (scan.ts runScan).
    const told=()=>{this.refresh();this.host.scanChanged();};
    void runScan(scene,preview,navigator.hardwareConcurrency,(points,ended,under)=>this.solver.solveBatch(points,ended,under),point=>{
      plots.scan({commit:scanEvents(state.done,point.row,motion,curves,point.result)});
      const short=point.result&&pointShortfall(point.result);
      state.under.delete(point.row);state.done++;
      if(point.problem!==undefined)state.problems.push(`${where(point.values)}: ${point.problem}`);
      else if(short!==undefined)state.short.push({words:`${where(point.values)}: ${short.why||[...(short.beyond?['超出目标']:[]),...(short.unread?[`误差${UNREAD}`]:[])].join('，')}`,beyond:short.beyond,unread:short.unread});
      this.refresh();this.host.scanChanged();
    },()=>stopped,{
      begun:(row,values)=>{state.under.set(row,{label:values.map((value,k)=>`${value}${axes[k]!.unit?` ${axes[k]!.unit}`:''}`).join(', '),course:{startedAt:performance.now(),stages:[],marks:[]}});told();},
      stage:(row,stage)=>{const point=state.under.get(row);if(!point)return;point.course.stages.push({atMs:performance.now()-point.course.startedAt,stage});told();},
      checkpoint:(row,result)=>{const point=state.under.get(row),ms=result.metrics.estimatedRemainingMs;if(!point)return;if(ms!==undefined)point.left={ms,at:performance.now()};told();},
    }).finally(()=>{
      plots.scan({seal:true});state.running=false;state.under.clear();if(this.state===state)this.stopped=undefined;
      this.refresh();this.host.scanChanged();
    });
    this.refresh();this.host.scanChanged();
  }
  /** Stop: the point in hand is dropped; the points that ended stay. */
  halt():void{this.stopped?.();this.solver.cancel();}
}
