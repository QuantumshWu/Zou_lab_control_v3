// Atom Workbench: one v3 window -- the shared title bar, one header card, one
// status strip, the scene list (fields, lasers, the tweezer, references, the initial state), a tab
// widget of the three analysis pages, and the inspector of the selected object. What stands in the
// window is labels, values and units; what a control needs said is in its hover tip (ui-design.md §7).
import {Field,alignNumberColumns,alignUnitPickers,form,row as fieldRow,sectionTitle,shareLabelColumn,type FieldSpec} from '../../desktop/ui/src/fluent/form.js';
import {Dialog,confirm} from '../../desktop/ui/src/fluent/dialog.js';
import {command,type Command} from '../../desktop/ui/src/fluent/button.js';
import {element,keepPlace,reconcileChildren,type Value} from '../../desktop/ui/src/fluent/dom.js';
import {ComboBox} from '../../desktop/ui/src/fluent/combo.js';
import {TreeCombo,type TreeGroup} from '../../desktop/ui/src/fluent/tree_combo.js';
import {StatusStrip,type StatusWord} from '../../desktop/ui/src/fluent/status.js';
import {TabWidget} from '../../desktop/ui/src/fluent/tabs.js';
import {Menu} from '../../desktop/ui/src/fluent/menu.js';
import {setMiddle} from '../../desktop/ui/src/fluent/elide.js';
import {reserveReadout} from '../../desktop/ui/src/fluent/readout.js';
import {formulaMarkup,readTextAsMath} from '../../desktop/ui/src/fluent/math.js';
import {renderToString} from 'katex';
import {drawBadges} from '../../desktop/ui/src/fluent/badge.js';
import {Segmented,setChecked,switchButton,checkBox} from '../../desktop/ui/src/fluent/toggles.js';
import {TableView} from '../../desktop/ui/src/fluent/table.js';
import {clickState,keepLabels,labelled,swapLabels,withLabel,type LabelSlot,type StateLabels} from './transition-choice.js';
import {offsetReading,photonFrequencyMHz,setReferenceOffset} from './reference-energy.js';
import {typedDigits,type Reading} from './unit-input.js';
import {frequencyBaseTree,stateTree} from './choice-trees.js';
import {alignLevelReadouts} from './readout-alignment.js';
import {expressionBase,followers,frequencyValue,frequencyValueSymbol,frequencyValueTip,naturalDetuningUnit,objectAnchor,objectKey,objectOf,releaseFollowers,setFrequencyBase,setFrequencyValue,type DefinedFrequency} from './laser-frequency.js';
import {FREQUENCY_UNITS,WAVELENGTH_UNITS,anchorValue,hertzText,baseKey,baseName,difference,gap,inUnit,isDetuningUnit,laserValue,parseBase,photon,readingHeading,readoutText,stateValue,zeroFieldStateValue,type FrequencyUnit,type FrequencyValue} from './frequency-value.js';
import {FrequencyReading,ReadoutPreferences,type ReadoutPreference} from './frequency-controls.js';
import {analyze,dipoleBetweenStates,resolveSceneFrequencies,setPolarizationPreset,POLARIZATION_PRESETS,type PolarizationPreset} from './physics.js';
import {AXIS_NAMES,axisWords,directionAxis,linkableFields,linkedTo,referenceAxis,releaseLinks,sameDirection,shortcutDirection,shortcutField,type DirectionShortcut} from './direction.js';
import {DEFAULT_NUMERICAL_APERTURE,INTENSITY_UNITS,POWER_UNITS,WAIST_UNITS,intensityReading,normalizeLaserIntensity,powerReading,setLaserIntensityMode,setLaserNumericalAperture,waistReading,writeLaserIntensity,writeLaserPower,writeLaserWaist} from './laser-intensity.js';
import {meanInputsKey,trajectoryInputsKey} from './dynamics-cache-key.js';
import {TRAP_DEPTH_TIP,TRAP_DEPTH_UNITS,TRAP_TIP,trapDepth,trapKHz,trapReason,tweezerTrap} from './trap-frequency.js';
import {CurrentResults} from './current-results.js';
import {covers,delivers,horizonRecords,keptCheckpoint,plannedSolve,solveOptions,type SolveInputs,type SolveKind} from './solve-plan.js';
import {COURSE_WORDS,addMark,clockChangesInMs,courseMark,courseView,currentStep,type Course} from './solve-progress.js';
import {CourseStrip} from '../../desktop/ui/src/fluent/course.js';
import {EA0,STATIC_MIXING_LIMIT,displayMixing,modelScope,spectroscopyAnalysis,spectroscopyCoupling,projectSpectroscopyPopulations} from './spectroscopy.js';
import type {ScopeNote} from './spectroscopy.js';
import {lightGroup,lights,newLaser,newScene,MAXIMUM_LASERS,MAXIMUM_SAMPLES,MEAN_TOLERANCE,type LightGroup} from './types.js';
import {addReflection,detachReflection,reflectionOf,sourceOf} from './reflection.js';
import type {Analysis,AxisName,Direction,DynamicsSettings,ScanData,DetuningUnit,FrequencyDisplayUnit,InitialStateSpec,IntensityMode,IntensityUnit,MagneticField,PowerUnit,ReferenceAxis,ReferenceFrequency,ReferenceLevel,Laser,Level,Scene,SpectralLine,TemperatureUnit,Transition,WaistUnit} from './types.js';
import type {ApproximationLedger,Distributions,DynamicsResult,SolveStage} from './solver-types.js';
import {SEMICLASSICAL_REGIME} from './solver-types.js';
import {solveRefusal} from './tweezer.js';
import {MOTION_AXES,motionRequest,motionTemperatureReading,setMotionTemperature} from './motion.js';
import {PHOTON_AVERAGE,TEMPERATURE_WINDOW,lengthText,occupationWords} from './motion-text.js';
import {distributionData,distributionSignal,distributions,occupationData,photonData,populationData,rootMeanSquare,temperatureData,timeAxisUnit,type DistributionKind,type PhotonMode,type PlotDataset} from './plot-data.js';
import {Plots,type PlotPanel} from './plot-panels.js';
import {DynamicsClient,type SolverFailureRecord} from './solver-client.js';
import {startupScene,validateScene} from './scene-file.js';
import {ScanSection} from './scan-section.js';
import {SCAN_SIGNALS} from './scan.js';
import {incidentTransitions,laserEmits,laserReferenceStateId,referenceBeam,setLaserReferenceState,transitionEndpoints} from './transition-view.js';
import {escapeHtml as esc,levelsChart,number} from './charts.js';
import {POPULATION_WIDEST,REFERENCE_WORDS,populationSamplingInfo,populationValue} from './population-text.js';
import {renderSpace3D,type SpaceSelection,type SpaceViewName} from './space3d.js';
import {laserColour} from './identity.js';
import {LOSS_CURVE,PLOT_LABELS,POPULATION_GROUPS,populationDisplayIds,withPopulationGroups} from './population-selection.js';
import {durationReading,setDuration,durationText,timeDisplayUnit,DURATION_UNITS} from './duration.js';
import type {DurationUnit} from './types.js';
import {patchLevelPopulations} from './level-population-dom.js';
import {installWindowChrome} from './window-chrome.js';
import {FREQUENCY_SYMBOLS,formatElapsed,formatNumber,hyperfineLabel,idLabel,labelStateIds,remainingWords,signedInteger,stateLabel,subscript,withUnit} from './format.js';
import {solverText} from './solver-words.js';
import {UNREAD,UNREAD_NOTE,errorPercent,exceedsNote,largestError,ledgerRows,outsideRuns,partialSentence,resultTolerance,sampleBeyond,sampleErrors,sampleUnread,temperatureUnread,unreadSentence} from './accuracy.js';
import {InlineName,type InlineNameWords} from '../../desktop/ui/src/fluent/inline_name.js';
import {EXAMPLES,exampleScene} from './examples.js';
import {DEFAULT_TEMPERATURE_K,INITIAL_KINDS,UNPOLARIZED,initialSpec,initialSummary,setInitialSpec,setTemperature,startingSpec,type InitialKind,type UnpolarizedManifold} from './initial-state.js';
import {TEMPERATURE_UNITS,temperatureReading} from './temperature.js';

// The controls' words read `$…$` as math (the shared library's math.ts), read by this program's KaTeX and shown in
// the interface's own font: a label is written as the plots write theirs (ui-design.md §7).
readTextAsMath({renderToString});
installWindowChrome();

type View='levels'|'dynamics'|'space'|'scan';
type Selection={kind:'field'|'laser'|'tweezer'|'reference'|'level'|'none';id:string};
type ObjectKind=Exclude<Selection['kind'],'none'>;
const APP_TITLE='Rb87 实验工作台';
const STORAGE='rb87-workbench-demo-v4',root=document.querySelector<HTMLDivElement>('#app')!;
let scene=startupScene((()=>{try{return localStorage;}catch{return undefined;}})(),STORAGE),view:View='levels',spectral:SpectralLine='D2',selection:Selection=firstObject(scene);
/** 布居演化 with motion: what its chart shows, and the listed time (an index into the shown
 * distribution's samples) a distribution is compared at, if any. */
type MotionView='populations'|'temperature'|'momentum'|'position';
let motionView:MotionView='populations',motionCompare:number|undefined,photonMode:PhotonMode='interval';
let spaceRenderer:ReturnType<typeof renderSpace3D>|undefined;const spaceMount=document.createElement('div');spaceMount.className='retained-space-view';
let stateLabels:StateLabels={},dirty=false,renderCount=0;
let latestAnalysis:Analysis,analysisError='',solverError='',solverBusy=false,solverQueued=false,solverRevision=0,requestedKey='',solverTimer=0,solverWallMs=0,controlsKey='',renderedPopulationKey='';
/** The last request's kind (its key is requestedKey), the one running and its inputs, and the request 停止 ended. */
let requestedKind:SolveKind|undefined,running:(SolveInputs&{kind:SolveKind})|undefined,stoppedKey='';
/** A scan runs (scan-section.ts): no evolution starts beside it. */
let scanBusy=false;
let notice:{text:string;word:StatusWord;until:number}|undefined;
let failureRecords:SolverFailureRecord[]=[];
try{const saved=JSON.parse(localStorage.getItem(`${STORAGE}-solver-failures`)??'[]');if(Array.isArray(saved))failureRecords=saved.slice(-5);}catch{}
function rememberSolverFailure(record:SolverFailureRecord):void{failureRecords=[...failureRecords.slice(-4),record];try{localStorage.setItem(`${STORAGE}-solver-failures`,JSON.stringify(failureRecords));}catch{}}
const solver=new DynamicsClient({onFailure:rememberSolverFailure}),analysisCache=new Map<string,Analysis>();
const treeOwners=new WeakMap<HTMLSelectElement,TreeCombo>();
let initialTree:TreeCombo|undefined;
let initialBody='';
const directionCommands:{command:Command;mode:DirectionShortcut}[]=[];
const projectedPopulationCache=new WeakMap<Analysis,WeakMap<object,Record<string,number>|null>>();
let spectrumBuildCount=0,populationPaintCount=0;
/** A solve's result and the time T of its mean; `checkpoint` when it is the last checkpoint of a
 * solve that was stopped or failed, standing as the result. */
type SolvedRecord={result:DynamicsResult;wallMs:number;horizon:number;checkpoint?:'stopped'|'failed'};
/** The trajectory of the current trajectory inputs, and the means of the current mean inputs, one
 * per time T: a horizon switch with its mean here is drawn at once, with no request. */
const trajectories=new CurrentResults<'trajectory',SolvedRecord>(),means=new CurrentResults<number,SolvedRecord>();
/** A request: what it computes, the inputs it was made for and the stores' epochs then. */
type Submitted={kind:SolveKind;inputs:SolveInputs;epochs:{trajectory:number;mean:number}};
/** The running solve's latest checkpoint and when it arrived (the status line counts its estimate of
 * the time left down from then): never drawn; on 停止 (or a failure) it becomes the result. */
let lastCheckpoint:(Submitted&{record:SolvedRecord;arrived:number})|undefined;
/** The running motion solve's course: its stages and its checkpoints' numbers, shown under the status strip while it
 * runs (solve-progress.ts); none for any other solve. */
let course:Course|undefined;
/** The status line's next re-render while it counts a running solve's remaining time down, or the course its clock. */
let countdownTimer=0;
const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const message=(error:unknown)=>error instanceof Error?error.message:String(error);

// ---------------------------------------------------------------- the window
root.innerHTML=`<div class="workbench notes-in-tips">
<div class="workspace">
<aside class="card scene-panel" aria-label="实验场景">
 <div class="title-row panel-heading"><span class="heading">实验场景</span><span class="spacer"></span><span id="toggle-scene-slot"></span></div>
 <div class="title-row object-heading"><span class="heading">磁场</span><span class="object-count" id="field-count"></span><span class="spacer"></span><span id="add-field-slot"></span></div>
 <div id="field-list" class="scene-list item-list"></div>
 <div class="title-row object-heading"><span class="heading">激光</span><span class="object-count" id="laser-count"></span><span class="spacer"></span><span id="laser-eye-slot"></span><span id="add-laser-slot"></span></div>
 <div id="laser-list" class="scene-list item-list"></div>
 <div class="title-row object-heading"><span class="heading">光镊</span><span class="spacer"></span><span id="tweezer-eye-slot"></span><span class="add-object-gap"></span></div>
 <div id="tweezer-list" class="scene-list item-list"></div>
 <div class="title-row object-heading"><span class="heading">参考</span><span class="object-count" id="reference-count"></span><span class="spacer"></span><span id="reference-eye-slot"></span><span id="add-reference-slot"></span></div>
 <div id="reference-list" class="scene-list item-list"></div>
 <span id="initial-shortcut-slot"></span>
 <div class="state-selector"><div class="title-row object-heading"><span class="heading">初态</span></div><div id="initial-state-controls" class="initial-controls"></div></div>
</aside>
<aside class="card inspector-panel" aria-label="参数">
 <div class="title-row inspector-heading"><span class="heading" id="inspector-title"></span><span id="inspector-name-slot"></span><span class="spacer"></span><span id="inspector-commands"></span></div>
 <div id="inspector-controls"></div>
</aside>
</div></div><input type="file" id="file-input" accept="application/json,.json" hidden>`;

const workbench=root.querySelector<HTMLElement>('.workbench')!,workspace=root.querySelector<HTMLElement>('.workspace')!;
// The header card: the scene's identity (its name edited where it stands), its muted summary and
// the file commands (v3 TaskConsole header).
const header=element('header','card header');
/** A name's tip and spoken words where it is edited in place. */
const RENAME_WORDS:InlineNameWords={tip:name=>`${name}（点击重命名）`,spoken:(what,name)=>`${what}：${name}，点击重命名`};
const sceneName=new InlineName(name=>renameScene(name),'场景名称','heading document-name',RENAME_WORDS);sceneName.root.id='scene-name';
const identity=element('div','identity');identity.append(sceneName.root);
const summaryLine=element('span','summary');summaryLine.id='summary';
const newCommand=command('新建',()=>void startNewScene());newCommand.root.id='new-button';
const examplesCommand=command('示例…',()=>showExamples());examplesCommand.root.id='examples-button';
const importCommand=command('导入…',()=>$<HTMLInputElement>('file-input').click());importCommand.root.id='import-button';
const exportCommand=command('导出…',()=>void exportScene());exportCommand.root.id='export-button';
const inspectorToggle=command('参数',()=>toggleInspector(),{role:'quiet'});inspectorToggle.root.classList.add('inspector-toggle');inspectorToggle.root.setAttribute('aria-controls','inspector-controls');
header.append(identity,summaryLine,inspectorToggle.root,newCommand.root,examplesCommand.root,importCommand.root,exportCommand.root);

// The status strip: the solver's state, Stop while a solve runs (v3 FluentStatusStrip).
const strip=new StatusStrip({action:['停止',()=>scanBusy?scanSection.halt():stopSolve()]});strip.root.id='status';strip.text.id='status-text';
// Three short marks on the status line, each with its place always kept, its reasons in its tooltip and in 详情, where
// a click on it goes: outside the model's scope or its validated regime (ui-design.md §6.19), an error beyond its
// target, and an error unread (§6.16) -- each state its own mark; nothing while every error is a number within its
// target (a quantity with nothing to estimate, as T with no atom held, is no shortfall).
const scopeMark=command('⚠ 模型范围外',()=>openDetails(),{role:'quiet'});scopeMark.root.id='model-scope';
const accuracyMark=command('⚠ 误差超标',()=>openDetails(),{role:'quiet'});accuracyMark.root.id='accuracy-mark';
const unreadMark=command(`⚠ 误差${UNREAD}`,()=>openDetails(),{role:'quiet'});unreadMark.root.id='unread-mark';
for(const mark of [unreadMark,accuracyMark,scopeMark]){mark.root.classList.add('scope-mark','warning-ink');keepPlace(mark.root,false);strip.trailing.prepend(mark.root);}
/** The lasers whose effect the model does not hold, each named with the reason (spectroscopy.ts
 * modelScope): a warning, not a refusal -- every result is computed and shown all the same. */
let scopeNotes:ScopeNote[]=[];
/** The shown result's words on where it lies below the motion's validated regime (`referenceSentence`), kept for the
 * scope mark beside `scopeNotes`; empty: none, or no result judged. */
let scopeRegime='';
// While a motion solve runs: its course, step by step (solve-progress.ts).
const courseStrip=new CourseStrip(COURSE_WORDS);courseStrip.root.id='solve-progress';
// A running motion solve's course stands on the status line itself, one line high, after its words (cut where the
// line is short, whole in its tooltip): a solve starting or ending never moves the workspace under it.
strip.text.after(courseStrip.root);
workbench.prepend(header,strip.root);

// The analysis pages and the scan's (v3 FluentTabWidget); each page's own controls on its title row.
const tabs=new TabWidget();tabs.root.classList.add('main-tabs');
const page=(key:View,markup:string)=>{const node=element('div',`atom-page ${key}-page`);node.innerHTML=markup;return node;};
const levelsPage=page('levels',`<div class="title-row page-title"><span class="chip tag" id="shift-tag"></span><span class="note warning-ink shift-warning" id="shift-warning"></span><span class="spacer"></span><span id="levels-commands"></span></div>
<div class="population-toolbar" id="population-toolbar"></div><div class="chart-surface" id="levels-chart"></div>
<div id="selection-readout" class="state-selection-panel"></div><section class="details-card" id="levels-details"></section>`);
const dynamicsPage=page('dynamics',`<div class="title-row page-title"><span class="spacer"></span><span id="dynamics-commands"></span></div>
<div id="dynamics-controls" class="dynamics-controls"></div><div class="population-toolbar" id="motion-toolbar" style="visibility: hidden" inert></div><div class="chart-surface" id="population-chart"></div><div class="chart-caption" id="population-caption"></div>`);
const spacePage=page('space',`<div class="title-row page-title space-title"><span id="space-commands"></span></div><div class="chart-surface space-surface" id="space-chart"><div class="empty-state error space-error">参数无效</div></div><div class="space-legend" id="space-legend"></div>`);
// 扫描 (ui-design.md §6.25): the run a point is solved for, said in a line (its settings are the 布居演化 page's); the plan and
// its commands; what the panel shows; the scan's panel.
const scanPage=page('scan',`<div class="title-row page-title"><span class="scan-run" id="scan-run"></span><span class="spacer"></span></div>
<div id="scan-controls" class="dynamics-controls"></div><div class="population-toolbar" id="scan-toolbar" style="visibility: hidden" inert></div><div class="chart-surface" id="scan-chart"></div>`);
tabs.addPermanent('levels','能级与跃迁',levelsPage);tabs.addPermanent('dynamics','布居演化',dynamicsPage);tabs.addPermanent('space','方向与偏振',spacePage);tabs.addPermanent('scan','扫描',scanPage);
// TabWidget sizes a label by a canvas measure of its words; for CJK the canvas falls back to a
// narrower face than the page does, so the labels keep their own width and nothing is cut.
(['levels','dynamics','space','scan'] as const).forEach((key,i)=>{const tab=tabs.strip.children[i] as HTMLElement|undefined;if(!tab)return;tab.dataset.view=key;tab.querySelector<HTMLElement>('.tab-label')?.style.removeProperty('width');});
tabs.setCurrent(view);
tabs.onChange=key=>{showSpace(key==='space');if(view!==key)showView(key as View);};
function showView(next:View):void{view=next;update();}
workspace.querySelector('.scene-panel')!.after(tabs.root);

// Per-page commands.
const manifoldFocus=new Segmented(value=>{spectral=value as SpectralLine;manifoldFocus.setCurrent(spectral);renderResults(false);});
manifoldFocus.setChoices([['D2','D2 · 5P₃/₂'],['D1','D1 · 5P₁/₂']]);manifoldFocus.setCurrent(spectral);manifoldFocus.root.id='line-tabs';manifoldFocus.root.setAttribute('aria-label','D 线');
$('levels-commands').replaceWith(manifoldFocus.root);
// With motion the chart shows the populations (with 丢失), the temperature and n̄, or the momentum or
// position distribution.
const motionViewControl=new Segmented(value=>{motionView=value as MotionView;update();});
motionViewControl.root.id='motion-view';motionViewControl.root.setAttribute('aria-label','运动结果');
$('dynamics-commands').replaceWith(motionViewControl.root);
// 方向与偏振: where the camera looks, the field animation, the reference plane and the zoom.
let spaceView:SpaceViewName='free';
const spaceViews=new Segmented(value=>{spaceView=value as SpaceViewName;spaceViews.setCurrent(spaceView);spaceRenderer?.setView(spaceView);});
spaceViews.setChoices([['free','3D'],['x','沿 x'],['y','沿 y'],['z','沿 z'],['B','沿 B'],['k','沿 k']]);spaceViews.setCurrent(spaceView);spaceViews.root.setAttribute('aria-label','观察方向');
const spaceAnimation=switchButton(on=>{setChecked(spaceAnimation,on);spaceRenderer?.setAnimation(on);},'电场动画');spaceAnimation.classList.add('row-switch');
const spacePlane=checkBox('xy 参考面',on=>spaceRenderer?.setPlane(on));setChecked(spacePlane,true);
const zoomOut=command('−',()=>spaceRenderer?.zoomBy(1.14),{role:'quiet',glyph:true,title:'缩小'}),zoomIn=command('＋',()=>spaceRenderer?.zoomBy(.88),{role:'quiet',glyph:true,title:'放大'}),resetView=command('⟲',()=>spaceRenderer?.reset(),{role:'quiet',glyph:true,title:'复位视角'});
zoomOut.root.setAttribute('aria-label','缩小');zoomIn.root.setAttribute('aria-label','放大');resetView.root.setAttribute('aria-label','复位视角');
$('space-commands').replaceWith(spaceViews.root,spaceAnimation,spacePlane,element('span','spacer'),zoomOut.root,zoomIn.root,resetView.root);
// The 3D view stays mounted in its page: leaving the page hides it with the page, nothing is taken down.
$('space-chart').prepend(spaceMount);

// Scene panel commands.
const toggleScene=command('',()=>toggleScenePanel(),{role:'quiet',square:true});toggleScene.root.id='toggle-scene';toggleScene.root.classList.add('disclosure','sideways');
$('toggle-scene-slot').replaceWith(toggleScene.root);
const addField=command('＋',()=>addObject('field'),{role:'quiet',glyph:true,title:'添加磁场'});addField.root.id='add-field';addField.root.setAttribute('aria-label','添加磁场');$('add-field-slot').replaceWith(addField.root);
const addLaser=command('＋',()=>addObject('laser'),{role:'quiet',glyph:true,title:'添加激光'});addLaser.root.id='add-laser';addLaser.root.setAttribute('aria-label','添加激光');$('add-laser-slot').replaceWith(addLaser.root);
const addReference=command('＋',()=>new Menu([{label:'参考激光',action:()=>addObject('reference')},{label:'参考能级',action:()=>addObject('level')}]).openBelow(addReference.root),{role:'quiet',glyph:true,title:'添加参考'});addReference.root.id='add-reference';addReference.root.setAttribute('aria-label','添加参考');$('add-reference-slot').replaceWith(addReference.root);
// Each group's eye (激光, 光镊, 参考): its marks shown or hidden in the levels chart and the 3D view -- display only, in no
// request, no cache key and no file; a scene opened or new shows every group. The button is always there, one width.
const hiddenGroups=new Set<LightGroup>();
const groupEyes=(['laser','tweezer','reference'] as const).map(group=>{
  const eye=command('',()=>{if(!hiddenGroups.delete(group))hiddenGroups.add(group);showGroupEyes();renderResults(false);},{role:'quiet',square:true,title:group==='reference'?'在能级图中显示或隐藏这一组':'在能级图和 3D 图中显示或隐藏这一组'});
  eye.root.id=`${group}-eye`;eye.root.classList.add('group-eye','eye-toggle');eye.root.dataset.group=group;
  $(`${group}-eye-slot`).replaceWith(eye.root);return {group,eye};
});
function showGroupEyes():void{
  for(const {group,eye} of groupEyes){const hidden=hiddenGroups.has(group);eye.root.setAttribute('aria-pressed',String(hidden));eye.root.setAttribute('aria-label',`${hidden?'显示':'隐藏'}${{laser:'激光',tweezer:'光镊',reference:'参考'}[group]}`);}
}
/** A beam is drawn (levels chart, 3D view, its legend) unless its group is hidden. */
function beamShown(light:Laser):boolean{return !hiddenGroups.has(lightGroup(scene,light));}
showGroupEyes();
const initialShortcut=command('ψ₀',()=>toggleScenePanel(true),{role:'quiet',square:true});initialShortcut.root.classList.add('scene-initial-shortcut');initialShortcut.root.setAttribute('aria-label','选择初态');$('initial-shortcut-slot').replaceWith(initialShortcut.root);
// The inspector's heading: the selected object's name, edited where it stands, and Close.
const inspectorName=new InlineName(name=>renameSelected(name),'对象名称','heading',RENAME_WORDS);$('inspector-name-slot').replaceWith(inspectorName.root);
const closeInspector=command('×',()=>{root.classList.remove('inspector-open');syncLayout();inspectorToggle.root.focus();},{role:'quiet',glyph:true,title:'关闭参数'});closeInspector.root.classList.add('inspector-dismiss');closeInspector.root.setAttribute('aria-label','关闭参数');
$('inspector-commands').replaceWith(closeInspector.root);


// ---------------------------------------------------------------- helpers
function setText(id:string,value:string):void{const node=$(id);if(node.textContent!==value)node.textContent=value;}
function populationPercent(p:number|undefined):string{return p===undefined?'—':populationValue(p);}
function initialId():string{return scene.dynamics.initialStateId;}
/** The initial state's card or curve, when it is one state. */
function singleInitialId():string{const spec=initialSpec(scene);return spec.kind==='state'?spec.id:'';}
function allLevels(a=latestAnalysis):Level[]{return [...a.ground,...a.D1,...a.D2];}
function getLevel(id:string,a=latestAnalysis):Level|undefined{return allLevels(a).find(l=>l.id===id);}
function stateText(l:Level):string{return stateLabel(l);}
function measuredNumber(value:number,places=4):string{if(value!==0&&Number.isFinite(value)&&Math.abs(value)<10**(-places))return formatNumber(value,{digits:3});return number(value,places);}
function frequencyText(valueMHz:number):string{if(!Number.isFinite(valueMHz))return '—';const unit=naturalDetuningUnit(valueMHz);return `${readoutText(inUnit(valueMHz,unit),false)} ${unit}`;}
function stateCell(id:string):string{return `<span class="state-label">${esc(idText(id))}</span>`;}
function idText(id:string):string{const l=getLevel(id);return l?stateText(l):scene.references.find(r=>r.id===id)?.name??id;}
function activeLaser(_line?:SpectralLine):Laser|undefined{
  if(selection.kind==='reference'){const r=scene.referenceFrequencies.find(r=>r.id===selection.id);return r?referenceBeam(r):undefined;}
  return selectedLight();
}
/** The selected beam: a laser of the list, or the tweezer's. */
function selectedLight():Laser|undefined{return selection.kind==='tweezer'?scene.tweezer.beam:selection.kind==='laser'?scene.lasers.find(l=>l.id===selection.id):undefined;}
/** A beam picked where it is drawn (a chart's arrow, the 3D view, a legend): its laser, the tweezer for either of its
 * beams, or a reference laser (drawn in the levels chart as a laser is). */
function pickLight(id:string):void{
  if(scene.tweezer.beam.id===id)pick({kind:'tweezer',id:scene.tweezer.beam.id});
  else if(scene.lasers.some(l=>l.id===id))pick({kind:'laser',id});
  else if(scene.referenceFrequencies.some(r=>r.id===id))pick({kind:'reference',id});
}
/** The selected beam itself, not a reference frequency read as one. */
function selectedBeam(l:Laser|undefined):boolean{return !!l&&lights(scene).includes(l);}
function referenceStateId(laser=activeLaser()):string{return laserReferenceStateId(scene,laser);}
function dynamics():DynamicsSettings{return scene.dynamics;}
/** 运动 is on (the default). */
function motionOn():boolean{return scene.dynamics.motion.enabled;}
/** The page shows a motion trajectory: motion is on and the page shows a trajectory. */
function moving():boolean{return motionOn()&&showsTrajectory();}
/** Resolves the scene's frequencies and intensities (a scene built in code: the default and examples). */
function normalizeScene(next:Scene):void{try{resolveSceneFrequencies(next);}catch{/* The status reports an invalid frequency. */}for(const laser of lights(next)){try{normalizeLaserIntensity(laser);}catch{/* The inspector reports an invalid laser. */}}}

// Edits since the scene was loaded or exported: derived anchors are not edits.
let baseline='';
function editKey(value:Scene=scene):string{
  // Readout preferences and derived anchors are not edits; a unit
  // picked for the duration or the temperature is one through the quantity it changes.
  const d=value.dynamics,settings=d?{initialStateId:d.initialStateId,initialState:d.initialState,durationUs:d.durationUs,samples:d.samples,
    curves:[d.monitoredStateIds,d.monitoredGroupIds??[]],motion:d.motion}:null;
  return JSON.stringify({...value,display:undefined,dynamics:settings},(key,item)=>key.endsWith('Anchor')?undefined:item);
}
function markBaseline():void{baseline=editKey();}
function sceneEdited():boolean{return baseline!==editKey();}

function update():void{try{resolveSceneFrequencies(scene);}catch{/* analyze() reports it */}invalidateObsoletePopulation();if(dirty)return;dirty=true;requestAnimationFrame(()=>{dirty=false;renderResults();});}
function note(text:string,word:StatusWord='task'):void{notice={text,word,until:performance.now()+6000};refreshStatus();window.setTimeout(refreshStatus,6100);}

// ---------------------------------------------------------------- status
/** The solver's line: a few words, their status and, for a finished solve, its wall time (written last, so a time of
 * another length moves nothing before it). A refusal or a failure says its reason; an error beyond its target is the
 * accuracy mark's, not this line's. Computing is automatic; 停止 ends a running solve. */
function solverStatus():[string,StatusWord,string?]{
  const record=currentRecord(),result=record?.result,error=currentSolverError();
  // A scene without a tweezer to hold the atom is not solved.
  const refusal=solveRefusal(scene);if(refusal)return [refusal,'error'];
  // A scan runs (no evolution beside it): how far it is, on every page.
  const scanning=scanBusy?scanSection.status():undefined;if(scanning)return [scanning.words,'task'];
  if(error)return [`计算失败：${labelStateIds(solverText(error))}`,'error'];
  // While a solve runs nothing new is drawn; the line says how far its checkpoints have come and the time its latest
  // estimate leaves, counted down. A motion solve's error is on its course, after the line (solve-progress.ts).
  if(currentSolverBusy()){
    const last=shownCourse()?undefined:lastCheckpoint?.record.result,accuracy=last?.populationAccuracy,reached=accuracy?largestError(accuracy):last?.mean.converged?last.mean.estimatedError:null;
    return [['计算中',...(reached!=null?[`误差 ${errorPercent(reached)}`]:[]),...(remainingTime()?.words?[remainingTime()!.words]:[])].join(' · '),'task'];
  }
  if(!showsResult())return ['就绪','idle'];
  if(!result)return stoppedHere()?['已停止','warning']:['待计算','idle'];
  const elapsed=formatElapsed(record?.wallMs??solverWallMs);
  // 停止 (or a failure) keeps the last checkpoint as the result.
  if(record?.checkpoint)return [`${record.checkpoint==='stopped'?'已停止':'未完成'} · 中间结果`,'warning',elapsed];
  if(!showsTrajectory()&&!result.mean?.converged)return ['长期布居未解析','warning'];
  return ['完成',beyondReasons(result).length||unreadReasons(result).length?'warning':'idle',elapsed];
}
/** Why the shown result wears the mark 误差超标, one line each: where its trajectory's error is a number above its
 * tolerance, what its ledger flags (any quantity above its target), and p̄(T)'s error above its own target.
 * Empty: no error is a number above its target. */
function beyondReasons(result:DynamicsResult):string[]{
  const trajectory=showsTrajectory()?[trajectorySentence(result),result.motion?.approximations.flagged??'']:[];
  return [...trajectory,...(result.motion?[]:[meanSentence(result)])].filter(Boolean);
}
/** Why it wears the mark 误差未读出, one line each: where its populations' error is unread, where its total
 * temperature's is (where there is a temperature: none with fewer than two atoms held is nothing to estimate, no
 * shortfall), and p̄(T)'s. Empty: every error there is to read is read. */
function unreadReasons(result:DynamicsResult):string[]{
  const trajectory=showsTrajectory()?[unreadWords(result),result.timesUs.length>1?unreadSentence(result.timesUs,temperatureUnread(result.motion),dynamics().durationUnit,'温度'):'']:[];
  const mean=result.mean,meanUnread=!result.motion&&mean.converged&&!mean.withinTolerance&&mean.estimatedError===null?`${meanSymbol(result)} 误差${UNREAD}`:'';
  return [...trajectory,meanUnread].filter(Boolean);
}
/** Where the trajectory misses its tolerance, in one line (empty: nowhere, or no trajectory). */
function trajectorySentence(result:DynamicsResult):string{
  const errors=sampleErrors(result);return result.timesUs.length>1&&errors?partialSentence(result.timesUs,errors,sampleBeyond(result),dynamics().durationUnit,resultTolerance(result)):'';
}
/** Where the trajectory's error is unread, in one line (empty: nowhere, or no trajectory). */
function unreadWords(result:DynamicsResult):string{
  return result.timesUs.length>1?unreadSentence(result.timesUs,sampleUnread(result),dynamics().durationUnit,result.motion?'布居':''):'';
}
/** Where a motion result lies outside the semiclassical method's validated regime (k_B T ≥
 * SEMICLASSICAL_REGIME ħω on every axis): a reference only there (empty: nowhere). */
function referenceSentence(result:DynamicsResult):string{
  const reference=result.motion?.classical?.map(inside=>!inside);if(!reference?.some(Boolean))return '';
  const first=reference.indexOf(true),below=`低于验证范围（k_BT < ${SEMICLASSICAL_REGIME}ħω）`;
  return reference.every(Boolean)?`全程${below}`:`t ≥ ${durationText(result.timesUs[first]!,dynamics().durationUnit)} 起${below}`;
}
/** A computed p̄(T) whose error is a number above the tolerance: that error and ε (empty when within, or unread). */
function meanSentence(result:DynamicsResult):string{const s=result.mean;return s.converged&&!s.withinTolerance&&s.estimatedError!==null?`${meanSymbol(result)} 误差 ${errorPercent(s.estimatedError)}，目标 ${errorPercent(MEAN_TOLERANCE)}`:'';}
/** The running solve's remaining time: its latest checkpoint's estimate, counted down since it
 * arrived; none before the first estimate. */
function remainingTime():ReturnType<typeof remainingWords>|undefined{
  const last=lastCheckpoint,metrics=last?.record.result.metrics,estimate=metrics?.estimatedRemainingMs;
  return last&&estimate!==undefined?remainingWords(estimate,performance.now()-last.arrived):undefined;
}
/** The course shown: the running motion solve's, while it brings what the page shows. */
function shownCourse():Course|undefined{return currentSolverBusy()?course:undefined;}
function refreshStatus():void{
  if(notice&&performance.now()>notice.until)notice=undefined;
  let [text,word,elapsed]=solverStatus();
  if(analysisError)[text,word,elapsed]=[`参数无效：${analysisError}`,'error',undefined];
  if(notice)[text,word,elapsed]=[notice.text,notice.word,undefined];
  const busy=currentSolverBusy(),result=currentResult();refreshEvolveStart();
  strip.show(elapsed?`${text} · ${elapsed}`:text,word);strip.setActionVisible(busy||scanBusy);
  // The accuracy marks, only on a finished result: an error beyond its target, an error unread -- each its own, its
  // reasons in its tooltip; and the scope mark, the model's scope with the motion's validated regime.
  const judged=!!result&&!busy&&!analysisError&&showsResult();
  for(const [mark,reasons] of [[accuracyMark,judged?beyondReasons(result!):[]],[unreadMark,judged?unreadReasons(result!):[]]] as const){keepPlace(mark.root,reasons.length>0);mark.title=reasons.join('\n');}
  showScopeMark(judged&&showsTrajectory()?referenceSentence(result!):'');
  const shown=shownCourse(),now=performance.now();courseStrip.show(shown&&courseView(shown,now));
  // The countdown says its next value when it changes, at least once a second; the course's clock at its next second.
  clearTimeout(countdownTimer);const changes=[busy?remainingTime()?.changesInMs:undefined,scanBusy?scanSection.status()?.changesInMs:undefined,shown&&clockChangesInMs(now-shown.startedAt,currentStep(shown).sinceMs)].filter((ms):ms is number=>ms!==undefined);
  if(changes.length)countdownTimer=window.setTimeout(refreshStatus,Math.min(1000,...changes));
}
// ---------------------------------------------------------------- selection
function select(next:Selection):void{
  if(selection.kind===next.kind&&selection.id===next.id)return;
  const focusedObject=document.activeElement?.closest<HTMLElement>('[data-object-id]'),focusId=focusedObject?.dataset.objectId;
  selection=next;
  if(layoutMode()==='narrow'&&selection.kind!=='none')root.classList.add('inspector-open');
  if(selection.kind==='none')root.classList.remove('inspector-open');
  root.classList.remove('scene-open');syncLayout();renderObjects();renderInspector();renderResults(false);
  if(focusId)root.querySelector<HTMLButtonElement>(`[data-object-id="${CSS.escape(focusId)}"]`)?.focus({preventScroll:true});
}
/** A click on an object -- in the scene list, on its arrow or name in a chart -- selects it; a
 * click on empty space clears the selection (the levels chart then shows the total shift). */
function pick(next:Selection):void{select(next);}
function clearSelection():void{select({kind:'none',id:''});}
function applyLabels(next:StateLabels):void{stateLabels=next;renderResults(false);}
function selectState(id:string):void{applyLabels(clickState(stateLabels,id));}

// ---------------------------------------------------------------- scene list
/** A scene list row. A laser's reflection (reflection.ts) stands indented under its source, ↩ in the
 * source's colour for its symbol; it has no switch of its own -- it is on while its source is. The
 * tweezer's one row (tweezer.ts) is never removed: its switch says whether the scene has a tweezer. */
function item(kind:ObjectKind,id:string,index:number,name:string,sub:string,enabled:boolean,onToggle?:(v:boolean)=>void):HTMLElement{
  const reflected=kind==='laser'&&!!scene.lasers.find(l=>l.id===id)?.reflection;
  const div=element('div',`item-row scene-object${reflected?' indented':''}${selection.kind===kind&&selection.id===id?' selected':''}${enabled?'':' disabled'}`);
  const button=element('button','item-pick object-select');button.type='button';button.dataset.objectId=id;button.dataset.objectKind=kind;
  button.setAttribute('aria-label',`编辑${name}`);button.setAttribute('aria-pressed',String(selection.kind===kind&&selection.id===id));
  // Its symbol in its identity's ink: a light's colour, the field's green, a level's muted ink; B and f italic, as in the plots.
  const symbol=element('span','item-symbol');symbol.append(...reflected?['↩']:kind==='tweezer'?['⊙']:[kind==='field'||kind==='reference'?element('i','',kind==='field'?'B':'f'):kind==='laser'?'λ':'E',subscript(index)]);
  symbol.style.setProperty('--item-ink',kind==='field'?'var(--field-ink)':kind==='level'?'var(--muted-ink)':laserColour(scene,id));
  const copy=element('span','item-words'),title=element('span','item-name'),subtitle=element('span','item-detail');
  setMiddle(title,name,'cut');setMiddle(subtitle,sub,'cut');
  copy.append(title,subtitle);button.append(symbol,copy);
  // In the collapsed rail only the symbol shows: the button says what it stands for.
  button.addEventListener('pointerenter',()=>{button.title=copy.offsetParent===null?`${name} · ${sub}`:'';});
  button.onclick=()=>pick({kind,id});
  const toggle=onToggle?switchButton(next=>{onToggle(next);setChecked(toggle!,next);div.classList.toggle('disabled',!next);update();}):undefined;
  if(toggle){setChecked(toggle,enabled);toggle.classList.add('object-toggle');toggle.setAttribute('aria-label',`启用${name}`);}
  div.append(button,...(toggle?[toggle]:[element('span','item-gap switch-gap')]));
  if(kind==='tweezer'){div.append(element('span','item-gap'));return div;}
  const remove=command('×',()=>void removeObject(kind,id),{role:'destructive',glyph:true,square:true,title:`删除${name}`}).root;
  remove.classList.add('remove-object');remove.setAttribute('aria-label',`删除${name}`);
  div.append(remove);return div;
}
async function removeObject(kind:Exclude<ObjectKind,'tweezer'>,id:string):Promise<void>{
  if(kind==='reference'||kind==='level'){await removeReference(kind,id);return;}
  const object=(kind==='field'?scene.fields:scene.lasers).find(o=>o.id===id);if(!object)return;
  // A laser's reflection goes with it (reflection.ts); it follows the laser's frequency, so it is no follower to release.
  const mirror=kind==='laser'?reflectionOf(scene,object as Laser):undefined;
  const noun=kind==='field'?'磁场':(object as Laser).reflection?'反射光':'激光',following=kind==='laser'?[...lights(scene),...scene.referenceFrequencies].filter(o=>o!==mirror&&o.frequency&&'base' in o.frequency&&o.frequency.base.kind==='laser'&&o.frequency.base.id===id).map(o=>o.name):[];
  const linked=kind==='field'?linkedTo<{name:string;direction:Direction}>([...scene.fields,...lights(scene)],id).map(o=>o.name):[];
  const released=following.length?`${following.join('、')}不再跟随它，频率不变。`:linked.length?`${linked.join('、')}不再链接它，方向不变。`:'';
  if(!await confirm(`删除${noun}`,`删除「${object.name}」${mirror?`和「${mirror.name}」`:''}？${released}无法撤销。`,{confirmText:'删除',cancelText:'取消',kind:'warning'}))return;
  if(kind==='laser')try{if(mirror){unlinkPhotons('laser',mirror.id);scene.lasers=scene.lasers.filter(o=>o!==mirror);}releaseFollowers(scene,object as Laser);unlinkPhotons('laser',id);}catch(error){note(message(error),'error');return;}
  if(kind==='field')try{releaseLinks(scene.fields,[...scene.fields,...lights(scene)],id);}catch(error){note(message(error),'error');return;}
  const original=kind==='field'?scene.fields:scene.lasers,index=original.findIndex(o=>o.id===id),selected=selection.kind===kind&&(selection.id===id||selection.id===mirror?.id);
  if(kind==='field')scene.fields=scene.fields.filter(o=>o.id!==id);else scene.lasers=scene.lasers.filter(o=>o.id!==id);
  if(selected){const remaining=kind==='field'?scene.fields:scene.lasers,next=remaining[Math.min(index,remaining.length-1)];selection=next?{kind,id:next.id}:scene.lasers[0]?{kind:'laser',id:scene.lasers[0].id}:scene.fields[0]?{kind:'field',id:scene.fields[0].id}:{kind:'none',id:''};}
  controlsKey='';renderObjects();renderInspector();update();
  if(selected)requestAnimationFrame(()=>root.querySelector<HTMLButtonElement>(`[data-object-id="${CSS.escape(selection.id)}"]`)?.focus({preventScroll:true}));
}
/** How a frequency is defined, in a list line: 852 nm · 384.23 THz, or its f − f_ref signed -- −12 MHz against a
 * zero-field transition (which one is the inspector's: the line has no room), 探测光 +6.568 GHz against an object. */
function frequencyDetail(object:DefinedFrequency):string{
  const f=object.frequency;if(!f)return '';
  const {value,unit}=frequencyValue(object);if('wavelengthNm' in f||f.base.kind==='absolute')return withUnit(value,unit,{digits:6});
  const offset=withUnit(value,unit,{digits:4,signed:true});
  return f.base.kind==='transition'?offset:`${objectOf(scene,`${f.base.kind}:${f.base.id}`)?.name??f.base.id} ${offset}`;
}
function laserDetail(l:Laser):string{return frequencyDetail(l);}
/** A reflection in a list line (its ↩ says what it is): its mirror, as a laser's line is its frequency
 * -- R 90% · λ/4 45° (the plate's fast axis); the phase, like a laser's, only in the inspector. */
function reflectionDetail(l:Laser):string{
  const m=l.reflection!;
  return [`R ${formatNumber(m.reflectivity*100,{digits:4})}%`,...m.quarterWave?[`λ/4 ${formatNumber(m.plateAngleDeg,{digits:4})}°`]:[]].join(' · ');
}
/** A reference level in a list line: 5S₁/₂ · F=2 · m=0 + 探测光 −12 MHz. */
function levelDetail(r:ReferenceLevel):string{
  const anchor=getLevel(r.anchorId),source=r.photon?objectOf(scene,`${r.photon.source.kind}:${r.photon.source.id}`)?.name:undefined;
  return `${anchor?stateText(anchor):r.anchorId}${source?` ${r.photon!.direction==='emit'?'−':'+'} ${source}`:''}${r.offsetMHz?` ${frequencyText(r.offsetMHz).replace(/^(?=[\d≈])/,'+')}`:''}`;
}
/** A photon link that goes keeps the level where it was: its frequency joins the offset. */
function unlinkPhotons(kind:'laser'|'reference',id:string):void{
  for(const r of scene.references)if(r.photon?.source.kind===kind&&r.photon.source.id===id){const nu=photonFrequencyMHz(r,scene)??0;r.offsetMHz+=r.photon.direction==='emit'?-nu:nu;delete r.photon;}
}
async function removeReference(kind:'reference'|'level',id:string):Promise<void>{
  const object=kind==='reference'?scene.referenceFrequencies.find(r=>r.id===id):scene.references.find(r=>r.id===id);if(!object)return;
  const noun=kind==='reference'?'参考激光':'参考能级',following=kind==='reference'?[...lights(scene),...scene.referenceFrequencies].filter(o=>o.frequency&&'base' in o.frequency&&o.frequency.base.kind==='reference'&&o.frequency.base.id===id).map(o=>o.name):[];
  const linked=kind==='reference'?scene.references.filter(r=>r.photon?.source.kind==='reference'&&r.photon.source.id===id).map(r=>r.name):[];
  const consequences=[following.length?`${following.join('、')}不再跟随它，频率不变`:'',linked.length?`${linked.join('、')}不再链接它，能量不变`:''].filter(Boolean).join('；');
  if(!await confirm(`删除${noun}`,`删除「${object.name}」？${consequences?consequences+'。':''}无法撤销。`,{confirmText:'删除',cancelText:'取消',kind:'warning'}))return;
  if(kind==='reference'){
    try{releaseFollowers(scene,object as ReferenceFrequency);unlinkPhotons('reference',id);}catch(error){note(message(error),'error');return;}
    scene.referenceFrequencies=scene.referenceFrequencies!.filter(r=>r.id!==id);
  }else{
    for(const beam of lights(scene))if(beam.referenceStateId===id)setLaserReferenceState(scene,beam,undefined);
    scene.references=scene.references!.filter(r=>r.id!==id);stateLabels=keepLabels(stateLabels,state=>state!==id);
  }
  if(selection.kind===kind&&selection.id===id)selection={kind:'none',id:''};
  controlsKey='';renderObjects();renderInspector();update();
}
function renderObjects():void{
  if(!sceneName.editing)sceneName.value=scene.name;
  const title=`${scene.name} — ${APP_TITLE}`;if(document.title!==title)document.title=title;
  $('field-list').replaceChildren(...scene.fields.map((f,i)=>item('field',f.id,i+1,f.name,`${withUnit(f.magnitudeG,'G',{digits:4})} · ${directionDetail(f.direction)}`,f.enabled,v=>f.enabled=v)));
  // Each laser, then its reflection under it; a laser's switch also greys its reflection's row.
  $('laser-list').replaceChildren(...scene.lasers.filter(l=>!l.reflection).flatMap((l,i)=>{
    const mirror=reflectionOf(scene,l),mirrorRow=mirror&&item('laser',mirror.id,i+1,mirror.name,reflectionDetail(mirror),l.enabled);
    return [item('laser',l.id,i+1,l.name,laserDetail(l),l.enabled,v=>{l.enabled=v;mirrorRow?.classList.toggle('disabled',!v);}),...mirrorRow?[mirrorRow]:[]];
  }));
  // The tweezer's one row: its switch is whether the scene has a tweezer (its reflection goes with it).
  const trap=scene.tweezer.beam;
  $('tweezer-list').replaceChildren(item('tweezer',trap.id,0,trap.name,tweezerDetail(trap),trap.enabled,v=>{trap.enabled=v;}));
  const references=[...scene.referenceFrequencies.map((r,i)=>item('reference',r.id,i+1,r.name,frequencyDetail(r),true)),...scene.references.map((r,i)=>item('level',r.id,i+1,r.name,levelDetail(r),true))];
  $('reference-list').replaceChildren(...references);
  setText('field-count',String(scene.fields.length));setText('laser-count',String(scene.lasers.length));setText('reference-count',String(references.length));
  addField.disabled=scene.fields.length>=8;addLaser.disabled=scene.lasers.length>=MAXIMUM_LASERS;
}
/** The tweezer in a list line, as a laser's: its frequency (852 nm). */
function tweezerDetail(l:Laser):string{
  return frequencyDetail(l);
}
/** A direction in a list line: its reference axis, and its offset when there is one: +z · 链接 偏置磁场 · θ′ 10°. */
function directionDetail(d:Direction):string{
  const r=d.reference,reference=r.kind==='axis'?axisWords(r.axis):r.kind==='field'?`链接 ${scene.fields.find(f=>f.id===r.id)?.name??r.id}`:`θ ${formatNumber(r.thetaDeg,{digits:4})}° φ ${formatNumber(r.phiDeg,{digits:4})}°`;
  return d.thetaDeg?`${reference} · θ′ ${formatNumber(d.thetaDeg,{digits:4})}°`:reference;
}
function nextObjectName(prefix:string,objects:{name:string}[]):string{const used=new Set(objects.map(o=>o.name));let n=1;while(used.has(`${prefix} ${n}`))n++;return `${prefix} ${n}`;}
function addObject(kind:ObjectKind):void{
  if(kind==='reference'){if(scene.referenceFrequencies.length>=8){note('最多 8 个参考激光','warning');return;}const id=`frequency-${Date.now()}`;scene.referenceFrequencies.push({id,name:nextObjectName('参考激光',scene.referenceFrequencies),frequency:{base:{kind:'transition',line:'D2',Fg:2,Fe:3},offsetMHz:0},frequencyUnit:'MHz'});resolveSceneFrequencies(scene);select({kind:'reference',id});update();return;}
  if(kind==='level'){
    // From the selected beam's origin, one of its photons up (or down): the old 取激光终点, now a link.
    if(scene.references.length>=12){note('最多 12 个参考能级','warning');return;}const id=`reference-${Date.now()}`,beam=selectedBeam(activeLaser())?activeLaser():undefined,origin=beam?referenceStateId(beam):initialId();
    scene.references.push({id,name:nextObjectName('参考能级',scene.references),anchorId:getLevel(origin)?origin:initialId(),anchorMode:'follow',offsetMHz:0,offsetUnit:'MHz',...(beam?{photon:{source:{kind:'laser' as const,id:beam.id},direction:laserEmits(scene,beam,allLevels())?'emit' as const:'absorb' as const}}:{})});
    select({kind:'level',id});update();return;
  }
  if(kind==='field'){if(scene.fields.length>=8)return;const id=`field-${Date.now()}`;scene.fields.push({id,name:nextObjectName('磁场',scene.fields),enabled:true,magnitudeG:1,direction:{reference:{kind:'axis',axis:'+x'},thetaDeg:0,phiDeg:0}});select({kind:'field',id});update();}
  else{if(scene.lasers.length>=MAXIMUM_LASERS)return;const id=`laser-${Date.now()}`;scene.lasers.push(newLaser(id,nextObjectName('激光',scene.lasers),spectral));controlsKey='';select({kind:'laser',id});update();}

  update();
}

// ---------------------------------------------------------------- inspector
type BoundField={field:Field;refresh():void};
const inspectorFields=new Map<string,BoundField>(),dynamicsFields=new Map<string,BoundField>(),fieldProblems=new Map<string,string>();
let fieldRequest=0;
type BindOptions={unit?:(unit:string)=>void;after?:()=>void;
  /** Whose row it is (an object's key): its problem and kept draft are its own. */
  scope?:string;
  /** Escape drops the row's kept draft with its problem. */
  cancel?:()=>void;
  /** The row shows a kept draft its constraints refuse: marked invalid until the next edit. */
  invalid?:()=>boolean;
  /** A computed value where an input stands in another mode: the row unavailable, its unit picker live. */
  computed?:true;
  /** The knob a scan steps this number by (scan-parameters.ts): its box carries the scan slot's badge. */
  port?:string};
/** A v3 Field on the scene: `apply` writes the operator's value (or throws its
 * problem, shown under the row); the row is then re-projected from the scene. */
function bindField(registry:Map<string,BoundField>,parent:HTMLElement,prefix:string,spec:()=>FieldSpec,apply:(value:Value)=>void,options:BindOptions={}):Field{
  const key=`${prefix}:${options.scope??''}:${spec().name}`,port=options.port,current=():FieldSpec=>({...spec(),problem:fieldProblems.get(key),...(port?{scan:scanSection.scanned(port)}:{})});
  const after=options.after??(()=>{renderObjects();update();});
  const show=(response?:number,failed=false):void=>{
    field.update(current(),response,failed);
    if(options.computed)field.cell.querySelector<HTMLSelectElement>('select.unit-picker')?.removeAttribute('disabled');
    if(options.invalid?.()&&field.input instanceof HTMLInputElement)field.input.classList.add('invalid');
  };
  const field:Field=new Field(prefix,current(),{
    commit:value=>{
      const id=++fieldRequest;
      try{apply(value);fieldProblems.delete(key);}
      catch(error){fieldProblems.set(key,message(error));queueMicrotask(()=>show(id,true));return id;}
      queueMicrotask(()=>show(id));after();return id;
    },
    unit:options.unit?unit=>{
      const id=++fieldRequest;let failed=false;
      try{options.unit!(unit);fieldProblems.delete(key);}catch(error){failed=true;fieldProblems.set(key,message(error));}
      queueMicrotask(()=>show(id,failed));after();return id;
    }:undefined,
    cancel:()=>{options.cancel?.();fieldProblems.delete(key);show();refreshEvolveStart();},
    // Typing a value the scene does not have yet is a change 开始计算 can start (it sends what is typed first).
    edited:()=>refreshEvolveStart(),
    ...(port?{scan:()=>scanSection.toggle(port)}:{}),
  },false);
  parent.append(field.root);registry.set(key,{field,refresh:()=>show()});show();return field;
}
function refreshFields(registry:Map<string,BoundField>):void{for(const {refresh} of registry.values())refresh();}
const numberSpec=(name:string,label:string,value:number,unit:string,extra:Partial<FieldSpec>={}):FieldSpec=>({name,label,kind:'number',value,unit,...extra});
const unitChoices=(units:readonly string[],group:string):NonNullable<FieldSpec['units']>=>units.map(u=>({value:u,label:u,group}));
/** A number the operator writes in a unit they pick (ui-design.md §0.4): read in its unit, written
 * with one. Its digits are the operator's: another unit writes the same digits in it -- a real
 * change, solved like any edit. A unit whose quantity the constraints refuse is kept as a draft,
 * as Device Control keeps one: those digits in that unit, shown invalid with the reason while the
 * scene stays as it was, until the next edit; Escape drops it. */
type Quantity={read():Reading;write(value:number,unit:string):void;units():NonNullable<FieldSpec['units']>};
const unitDrafts=new Map<string,Reading>();
function bindQuantity(registry:Map<string,BoundField>,parent:HTMLElement,prefix:string,scope:string,spec:()=>Omit<FieldSpec,'kind'|'value'|'unit'|'units'>,quantity:Quantity,after?:()=>void,port?:string):Field{
  const key=`${prefix}:${scope}:${spec().name}`,shown=():Reading=>unitDrafts.get(key)??quantity.read();
  const field=bindField(registry,parent,prefix,()=>({...spec(),kind:'number',...shown(),units:quantity.units()}),
    v=>{quantity.write(Number(v),shown().unit);unitDrafts.delete(key);},
    {scope,after,port,cancel:()=>unitDrafts.delete(key),invalid:()=>unitDrafts.has(key),unit:unit=>{
      // The digits in the box -- the operator's, a refused entry's included -- without float dust.
      const digits=typedDigits(Number(field.value));
      try{quantity.write(digits,unit);unitDrafts.delete(key);}catch(error){unitDrafts.set(key,{value:digits,unit});throw error;}
    }});
  return field;
}
/** A computed quantity in an input's place (强度 I from P and w₀, the output waist from NA, a laser's f): its
 * box disabled (the tooltip says what it follows from), its unit picker live. A display converts:
 * another unit reads the same quantity. A reading may spell itself (`text`: a frequency's digit groups);
 * words that change with the state (`spec` a function) are read again with it. */
type DerivedWords={name:string;label:string;description:string;from:string};
function bindDerived(registry:Map<string,BoundField>,parent:HTMLElement,prefix:string,scope:string,spec:DerivedWords|(()=>DerivedWords),reading:()=>Reading&{text?:string},units:NonNullable<FieldSpec['units']>|(()=>NonNullable<FieldSpec['units']>),pick:(unit:string)=>void):Field{
  const words=()=>typeof spec==='function'?spec():spec;
  return bindField(registry,parent,prefix,()=>{const {from,...shown}=words(),r=reading(),value=Number.isFinite(r.value)?r.value:null;
    return {...shown,kind:'number',spin:true,inexact:true,allow_none:true,placeholder:'—',value,...(value!==null&&r.text!==undefined?{text:r.text}:{}),unit:r.unit,units:typeof units==='function'?units():units,unavailable_reason:from};},
    ()=>{throw new Error(words().from);},{scope,computed:true,unit:pick,after:()=>{/* a display unit: the row re-reads itself */}});
}
/** A reading's units as a Field offers them, under their families. */
const readingUnits=(groups:readonly TreeGroup[]):NonNullable<FieldSpec['units']>=>groups.flatMap(g=>g.leaves.map(leaf=>({value:leaf.key,label:leaf.label,group:g.heading})));
/** f: the absolute frequency a definition gives (ui-design.md §1.3), greyed as 强度 I is -- always there, also when the
 * definition is absolute (then it is the input again), so changing the base never adds or removes a row. Its tip
 * says what it follows from, then the whole number. */
function absoluteFrequencyRow(registry:Map<string,BoundField>,parent:HTMLElement,scope:string,object:DefinedFrequency,reading:FrequencyReading,from:()=>string):Field{
  const shown=()=>{let value:FrequencyValue|undefined;try{value=anchorValue(objectAnchor(scene,object));}catch{value=undefined;}return reading.read(value,scene);};
  return bindDerived(registry,parent,'inspector',scope,()=>{const now=shown(),why=now.tip?`${from()}；${now.tip}`:from();return {name:'frequency',label:FREQUENCY_SYMBOLS.absolute.tex,description:why,from:why};},
    ()=>{const now=shown();return {value:now.value,unit:now.unit,text:now.text};},()=>readingUnits(shown().units),u=>reading.setUnit(u as FrequencyUnit));
}
/** A reading that may not be computable now (a frequency not yet resolved): NaN in its unit. */
const attempt=(reading:()=>Reading,unit:()=>string):Reading=>{try{return reading();}catch{return {value:NaN,unit:unit()};}};

function group(title:string,parent=$('inspector-controls')):HTMLElement{const section=element('section','control-section');const g=form('narrow');g.append(sectionTitle(title));section.append(g);parent.append(section);return g;}
function selectControl(parent:HTMLElement,label:string,value:string,options:[string,string][],changed:(value:string)=>void):HTMLSelectElement{
  if(label==='参考态'){
    const tree=new TreeCombo(changed);tree.setTree(stateTree(allLevels(),scene.references),value,'跟随动力学初态');tree.root.setAttribute('aria-label',label);treeOwners.set(tree.root,tree);const r=fieldRow(label,tree.root);r.classList.add('choice-field');parent.append(r);return tree.root;
  }
  const box=new ComboBox(picked=>changed(String(picked)));box.setChoices(options.map(([v,t])=>[v,t] as [Value,string]));box.value=value;
  const el=box.root;el.setAttribute('aria-label',label);const r=fieldRow(label,el);r.classList.add('choice-field');parent.append(r);return el;
}
function disposeTrees(host:HTMLElement):void{host.querySelectorAll<HTMLSelectElement>('select.tree-combo').forEach(node=>treeOwners.get(node)?.dispose());}
/** Presets are commands, not modes. Rendering never selects or re-applies one. A preset is the
 * light's own polarization about its own k: it never moves the light (physics.ts setPolarizationPreset). */
function polarizationButtons(laser:Laser,choices:readonly (readonly [PolarizationPreset,string,string])[],label:string):HTMLElement{
  const actions=element('div','even-commands preset-actions');actions.role='group';actions.setAttribute('aria-label',label);
  for(const [preset,text,convention] of choices){
    const action=command(text,()=>{setPolarizationPreset(laser,preset);refreshFields(inspectorFields);renderObjects();renderInspector();update();});
    action.root.dataset.polarizationAction=preset;action.root.title=convention;actions.append(action.root);
  }
  return actions;
}
/** 方向 (direction.ts): the reference axis -- a coordinate axis, a field's reference axis or
 * angles -- and the offset (θ′, φ′) from it, then the actual direction it gives. A light's 沿 B
 * shortcuts link it to a field's reference axis. */
function directionSection(g:HTMLElement,object:MagneticField|Laser,kind:'field'|'laser'):void{
  const fields=inspectorFields,after=()=>{renderObjects();renderInspector();update();};
  const set=(direction:Direction)=>{object.direction=direction;};
  const keyOf=(r:ReferenceAxis)=>r.kind==='axis'?`axis:${r.axis}`:r.kind==='field'?`field:${r.id}`:'angles';
  const targets=()=>linkableFields(scene.fields,kind==='field'?object.id:undefined);
  const tree=():TreeGroup[]=>[{heading:'坐标轴',leaves:AXIS_NAMES.map(a=>({key:`axis:${a}`,label:axisWords(a),text:axisWords(a)}))},
    ...(targets().length?[{heading:'磁场的参考轴',leaves:targets().map(f=>({key:`field:${f.id}`,label:f.name,text:`链接 ${f.name}`}))}]:[]),
    {heading:'角度',leaves:[{key:'angles',label:'θ, φ',text:'角度 θ, φ'}]}];
  bindField(fields,g,'inspector',()=>({name:'reference',label:'参考轴',kind:'choice',tree:tree(),value:keyOf(object.direction.reference),}),v=>{
    const key=String(v);let reference:ReferenceAxis;
    // To angles: the axis it is now, so nothing moves until an angle is edited.
    if(key==='angles')reference={kind:'angles',...referenceAxis(scene.fields,object.direction.reference)};
    else if(key.startsWith('axis:')&&AXIS_NAMES.includes(key.slice(5) as AxisName))reference={kind:'axis',axis:key.slice(5) as AxisName};
    else if(key.startsWith('field:')&&targets().some(f=>f.id===key.slice(6)))reference={kind:'field',id:key.slice(6)};
    else throw new Error('不能用作这个方向的参考轴');
    set({...object.direction,reference});},{after});
  if(object.direction.reference.kind==='angles'){
    const angles=()=>object.direction.reference as Extract<ReferenceAxis,{kind:'angles'}>;
    bindField(fields,g,'inspector',()=>numberSpec('reference-theta','参考 $\\theta$',angles().thetaDeg,'°',{minimum:0,maximum:180,step:1}),v=>set({...object.direction,reference:{kind:'angles',thetaDeg:Number(v),phiDeg:angles().phiDeg}}));
    bindField(fields,g,'inspector',()=>numberSpec('reference-phi','参考 $\\varphi$',angles().phiDeg,'°',{minimum:-180,maximum:180,step:1}),v=>set({...object.direction,reference:{kind:'angles',thetaDeg:angles().thetaDeg,phiDeg:Number(v)}}));
  }
  bindField(fields,g,'inspector',()=>numberSpec('offset-theta','偏离 $\\theta\'$',object.direction.thetaDeg,'°',{minimum:0,maximum:180,step:1,description:'相对参考轴的极角'}),v=>set({...object.direction,thetaDeg:Number(v)}),{port:`${kind}:${object.id}:offset-theta`});
  bindField(fields,g,'inspector',()=>numberSpec('offset-phi','偏离 $\\varphi\'$',object.direction.phiDeg,'°',{minimum:-180,maximum:180,step:1,description:'相对参考轴的方位角'}),v=>set({...object.direction,phiDeg:Number(v)}),{port:`${kind}:${object.id}:offset-phi`});
  if(kind==='laser'){
    const actions=element('div','even-commands preset-actions full-form-row');actions.role='group';actions.setAttribute('aria-label','相对磁场方向');
    for(const [mode,text] of [['parallel','沿 +B'],['anti','沿 −B'],['perpendicular','垂直 B']] as const){
      const action=command(text,()=>{set(shortcutDirection(shortcutField(scene.fields,object.direction),mode));after();});
      action.root.dataset.direction=mode;actions.append(action.root);directionCommands.push({command:action,mode});
    }
    g.append(actions);
  }
  g.append(fieldRow('实际方向',actualDirection));refreshDirection(object);
}
/** The direction a field or laser points in: θ and φ in fixed slots. */
const actualDirection=element('span','direction-reading');
function refreshDirection(object:MagneticField|Laser):void{
  let markup='—';
  try{const axis=directionAxis(scene.fields,object.direction),angle=(name:string,deg:number)=>`<span class="direction-angle"><span class="slot-label">${name}</span><span class="slot angle">${formatNumber(deg,{places:2})}°</span></span>`;markup=angle(formulaMarkup('\\theta'),axis.thetaDeg)+angle(formulaMarkup('\\varphi'),axis.phiDeg);}catch{/* The reference row says why. */}
  if(actualDirection.innerHTML!==markup)actualDirection.innerHTML=markup;
}
function renderInspector():void{
  const host=$('inspector-controls');const panel=host.closest<HTMLElement>('.inspector-panel')!,scroll=panel.scrollTop;
  disposeTrees(host);host.replaceChildren();inspectorFields.clear();directionCommands.length=0;
  const object=selectedObject();
  setText('inspector-title',object?'':'未选中');$('inspector-title').hidden=!!object;inspectorName.root.hidden=!object;if(object&&!inspectorName.editing)inspectorName.value=object.name;
  if(selection.kind==='none')return;
  const fields=inspectorFields,reflected=selection.kind==='laser'?scene.lasers.find(l=>l.id===selection.id&&l.reflection):undefined;
  if(reflected)reflectionInspector(reflected);
  else if(selection.kind==='tweezer')tweezerInspector();
  else if(selection.kind==='reference'){
    const r=scene.referenceFrequencies.find(r=>r.id===selection.id);if(!r)return;
    frequencySection(group('频率'),r,referenceReading);
  }else if(selection.kind==='level'){
    const r=scene.references.find(r=>r.id===selection.id);if(!r)return;levelSection(group('定义'),r);
  }else if(selection.kind==='field'){
    const field=scene.fields.find(f=>f.id===selection.id);if(!field)return;
    const g=group('大小与方向');
    bindField(fields,g,'inspector',()=>numberSpec('magnitude','大小',field.magnitudeG,'G',{minimum:0,maximum:20,spin:true}),v=>{field.magnitudeG=Number(v);},{port:`field:${field.id}:magnitude`});
    directionSection(g,field,'field');
  }else{
    const l=scene.lasers.find(l=>l.id===selection.id);if(!l)return;normalizeLaserIntensity(l);
    const f=group('频率');
    frequencySection(f,l,laserReading);
    const originPicker=selectControl(f,'参考态',l.referenceStateId??'',[['','跟随动力学初态'],...allLevels().map(state=>[state.id,stateText(state)] as [string,string]),...scene.references.map(ref=>[ref.id,ref.name+' · 参考能级'] as [string,string])],id=>{setLaserReferenceState(scene,l,id||undefined);renderInspector();renderResults(false);});originPicker.id='laser-reference-state';originPicker.setAttribute('aria-label','参考出发态');originPicker.title='能级图上这束光的箭头起点';
    if(scene.references.some(r=>r.id===l.referenceStateId))selectControl(f,'光子方向',l.referenceProcess??'absorption',[['absorption','吸收 ↑'],['emission','受激辐射 ↓']],v=>{l.referenceProcess=v as 'absorption'|'emission';update();});
    strengthRows(group('强度'),l,[['intensity','强度'],['power','功率 + 束腰'],['na','功率 + NA']]);
    const direction=group('方向');directionSection(direction,l,'laser');reflectionAction(direction,l);
    polarizationSection(l);
    lightShiftField(group('能级图'),l);
  }
  // One label column; one number column per section (相位 too): one unit width, and every number box one width, its left
  // and right edges in line, with a unit or without; a section with no unit ends its boxes where the widest unit's do.
  requestAnimationFrame(()=>{shareLabelColumn(host);alignNumberColumns(host,'.control-section, .advanced-controls');panel.scrollTop=scroll;});
}
/** 强度 (laser-intensity.ts): how the beam's local intensity is given -- one of `modes`: itself, or power with a
 * waist or with the NA the beam fills --, that mode's inputs in units the operator picks, and what follows from
 * them (the NA mode's waist, the intensity) disabled in an input's place. */
function strengthRows(strength:HTMLElement,l:Laser,modes:[IntensityMode,string][]):void{
  const fields=inspectorFields,scope=`laser:${l.id}`,mode=l.intensityMode;
  bindField(fields,strength,'inspector',()=>({name:'intensity-mode',label:'给定',kind:'choice',choices:modes,value:l.intensityMode}),v=>{setLaserIntensityMode(l,v as IntensityMode);},{scope,after:()=>{renderInspector();renderObjects();update();}});
  if(mode!=='intensity')bindQuantity(fields,strength,'inspector',scope,()=>({name:'power',label:'功率 $P$',minimum:0,spin:true,inexact:true}),
    {read:()=>powerReading(l),write:(v,u)=>writeLaserPower(l,v,u as PowerUnit),units:()=>unitChoices(POWER_UNITS,'功率')},undefined,`${scope}:power`);
  if(mode==='power')bindQuantity(fields,strength,'inspector',scope,()=>({name:'waist',label:'束腰 $w_0$',minimum:0,spin:true,inexact:true}),
    {read:()=>waistReading(l),write:(v,u)=>writeLaserWaist(l,v,u as WaistUnit),units:()=>unitChoices(WAIST_UNITS,'长度')},undefined,`${scope}:waist`);
  if(mode==='na'){
    bindField(fields,strength,'inspector',()=>numberSpec('numerical-aperture','数值孔径 NA',l.numericalAperture??DEFAULT_NUMERICAL_APERTURE,'',{spin:true}),
      v=>setLaserNumericalAperture(l,Number(v)),{scope,port:`${scope}:numerical-aperture`});
    bindDerived(fields,strength,'inspector',scope,{name:'output-waist',label:'束腰 $w_0$',description:'w₀ = λ/(π·NA)',from:'w₀ = λ/(π·NA)'},
      ()=>attempt(()=>waistReading(l),()=>l.waistUnit),unitChoices(WAIST_UNITS,'长度'),u=>{l.waistUnit=u as WaistUnit;});
  }
  if(mode==='intensity')bindQuantity(fields,strength,'inspector',scope,()=>({name:'intensity',label:'强度 $I$',minimum:0,spin:true,inexact:true}),
    {read:()=>intensityReading(l),write:(v,u)=>writeLaserIntensity(l,v,u as IntensityUnit),units:()=>unitChoices(INTENSITY_UNITS,'强度')},undefined,`${scope}:intensity`);
  else bindDerived(fields,strength,'inspector',scope,{name:'intensity',label:'强度 $I$',description:'I = 2P/(πw₀²)',from:'I = 2P/(πw₀²)'},
    ()=>attempt(()=>intensityReading(l),()=>l.intensityUnit),unitChoices(INTENSITY_UNITS,'强度'),u=>{l.intensityUnit=u as IntensityUnit;});
}
/** 偏振: the ellipse's axis ψ and ellipticity χ about the beam's own k, the presets, the σ⁻/π/σ⁺ shares on the
 * quantization axis, and under 相位 the optical phase at the atom. */
function polarizationSection(l:Laser):void{
  const fields=inspectorFields,host=$('inspector-controls'),p=group('偏振');
  bindField(fields,p,'inspector',()=>numberSpec('polarization','主轴 $\\psi$',l.polarizationAngleDeg,'°',{minimum:-90,maximum:90,step:1}),v=>{l.polarizationAngleDeg=Number(v);},{port:`laser:${l.id}:polarization`});
  bindField(fields,p,'inspector',()=>numberSpec('ellipticity','椭圆率 $\\chi$',l.ellipticityDeg,'°',{minimum:-45,maximum:45,step:1,description:'0 线偏振；±45° 圆偏振，+ 为左旋'}),v=>{l.ellipticityDeg=Number(v);},{port:`laser:${l.id}:ellipticity`});
  const shape=polarizationButtons(l,POLARIZATION_PRESETS,'偏振预设');shape.classList.add('full-form-row');p.append(shape);
  const pol=element('div','polarization-bars full-form-row');pol.id='polarization-bars';p.append(pol);
  const more=element('details','advanced-controls');more.innerHTML='<summary>相位</summary>';host.append(more);const phase=form('narrow');more.append(phase);
  bindField(fields,phase,'inspector',()=>numberSpec('laser-phase','初相位 $\\varphi_0$',l.phaseDeg??0,'°',{minimum:-180,maximum:180,step:1}),v=>{l.phaseDeg=Number(v);},{port:`laser:${l.id}:laser-phase`});
}
/** 显示光移 (ui-design.md §4): every beam drives the dynamics; this only chooses the levels chart's background. Beside
 * it, the one warning of a light too close to resonance for a static shift. */
function lightShiftField(chart:HTMLElement,l:Laser):void{
  bindField(inspectorFields,chart,'inspector',()=>({name:'show-light-shift',label:'显示光移',kind:'boolean',value:l.showLightShift===true,description:'能级图计入这束光的光移；不影响计算'}),v=>{l.showLightShift=v===true;});
  chart.append(mixingWarning);refreshMixing(l);
}
/** The tweezer's parameters (tweezer.ts): its beam -- wavelength, power, waist or NA --, its direction and
 * polarization. It has no reflection. */
function tweezerInspector():void{
  const fields=inspectorFields,trap=scene.tweezer,l=trap.beam,scope=`laser:${l.id}`,after=()=>{renderInspector();renderObjects();update();};normalizeLaserIntensity(l);
  const beam=group('光束');
  bindQuantity(fields,beam,'inspector',scope,()=>({name:'frequency-value',label:frequencyValueSymbol(l).tex,description:frequencyValueTip(l),spin:true,inexact:true}),
    {read:()=>frequencyValue(l),write:(v,u)=>setFrequencyValue(scene,l,v,u as FrequencyDisplayUnit),units:()=>[...unitChoices(WAVELENGTH_UNITS,'波长'),...unitChoices(FREQUENCY_UNITS,'频率')]},after,`${scope}:frequency-value`);
  strengthRows(beam,l,[['power','束腰'],['na','数值孔径']]);
  trapRows(beam);
  directionSection(group('方向'),l,'laser');
  polarizationSection(l);
  lightShiftField(group('能级图'),l);
}
const TRAP_AXES=['x','y','z'] as const;
/** The depth row's unit: a display's, picked for this run, not saved. */
let trapDepthUnit:TemperatureUnit=TRAP_DEPTH_UNITS[0]!;
/** 阱频 and 阱深 (trap-frequency.ts): the tweezer's own trap, ω/2π along x, y and z and its depth as a temperature,
 * greyed under its beam's rows as 强度 I is and computed as the rows are drawn -- a dash with the reason in its tip
 * where there is no trap; the depth's unit picker converts it. */
function trapRows(beam:HTMLElement):void{
  TRAP_AXES.forEach((axis,k)=>bindField(inspectorFields,beam,'inspector',()=>{const reading=tweezerTrap(scene,dynamics());
    return {name:`trap-${axis}`,label:`阱频 $${axis}$`,kind:'number',spin:true,inexact:true,allow_none:true,placeholder:'—',value:trapKHz(reading,k),
      unit:'kHz',units:unitChoices(['kHz'],'频率'),description:TRAP_TIP,unavailable_reason:trapReason(reading,TRAP_TIP)};},
  ()=>{throw new Error(TRAP_TIP);},{scope:'trap'}));
  bindField(inspectorFields,beam,'inspector',()=>{const reading=tweezerTrap(scene,dynamics());
    return {name:'trap-depth',label:'阱深',kind:'number',spin:true,inexact:true,allow_none:true,placeholder:'—',value:trapDepth(reading,trapDepthUnit),
      unit:trapDepthUnit,units:unitChoices(TRAP_DEPTH_UNITS,'温度'),description:TRAP_DEPTH_TIP,unavailable_reason:trapReason(reading,TRAP_DEPTH_TIP)};},
  ()=>{throw new Error(TRAP_DEPTH_TIP);},{scope:'trap',computed:true,unit:unit=>{trapDepthUnit=unit as TemperatureUnit;},after:()=>{/* a display unit: the row re-reads itself */}});
}
/** 方向's 反射光 (reflection.ts): a mirror far away that sends this light straight back. A light with one selects it
 * instead; at the laser limit the command waits, its tip saying why. */
function reflectionAction(g:HTMLElement,l:Laser):void{
  const mirror=reflectionOf(scene,l),full=!mirror&&scene.lasers.length>=MAXIMUM_LASERS;
  const action=command(mirror?'选中':'添加',()=>{
    if(mirror){pick({kind:'laser',id:mirror.id});return;}
    try{const added=addReflection(scene,l);controlsKey='';select({kind:'laser',id:added.id});update();}catch(error){note(message(error),'warning');}
  },{title:full?`最多 ${MAXIMUM_LASERS} 束激光`:''});
  action.disabled=full;action.root.id='reflection-action';g.append(fieldRow('反射光',action.root));
}
/** A mirror's inputs (reflection.ts), a reflection's only ones: R, φ and the λ/4 double pass with its fast axis. */
function mirrorFields(m:HTMLElement,l:Laser):void{
  const fields=inspectorFields,mirror=l.reflection!,scope=`laser:${l.id}`;
  bindField(fields,m,'inspector',()=>numberSpec('reflectivity','反射率 $R$',Number((mirror.reflectivity*100).toPrecision(12)),'%',{minimum:0,maximum:100,step:1}),
    v=>{const r=Number(v);if(!(r>=0&&r<=100))throw new Error('反射率应为 0 至 100%');mirror.reflectivity=r/100;},{scope,port:`${scope}:reflectivity`});
  bindField(fields,m,'inspector',()=>numberSpec('mirror-phase','相位 $\\varphi$',mirror.phaseDeg,'°',{minimum:-180,maximum:180,step:1,description:'反射光在原子处相对源的相位'}),
    v=>{const p=Number(v);if(!(Math.abs(p)<=180))throw new Error('相位应为 −180° 至 180°');mirror.phaseDeg=p;},{scope,port:`${scope}:mirror-phase`});
  bindField(fields,m,'inspector',()=>({name:'quarter-wave',label:'$\\lambda/4$ 波片',kind:'boolean',value:mirror.quarterWave,description:'两次通过：圆偏振的旋向保持，线偏振以快轴为镜像'}),
    v=>{mirror.quarterWave=v===true;},{scope,after:()=>{renderInspector();renderObjects();update();}});
  bindField(fields,m,'inspector',()=>({...numberSpec('plate-angle','快轴角 $\\theta$',mirror.plateAngleDeg,'°',{minimum:-90,maximum:90,step:1}),
    ...(mirror.quarterWave?{}:{unavailable_reason:'未开 λ/4 波片'})}),
    v=>{const t=Number(v);if(!(Math.abs(t)<=90))throw new Error('快轴角应为 −90° 至 90°');mirror.plateAngleDeg=t;},{scope});
}
/** A reflection's inspector (reflection.ts): its source, a link that selects it; its mirror; then the beam its
 * source gives it, read-only; 解除关联 last. */
function reflectionInspector(l:Laser):void{
  const host=$('inspector-controls'),fields=inspectorFields,source=sourceOf(scene,l),scope=`laser:${l.id}`;if(!source)return;
  const link=command(`「${source.name}」`,()=>pick({kind:'laser',id:source.id}),{role:'quiet'});link.root.id='reflection-source';link.root.classList.add('link');link.root.style.color=laserColour(scene,source.id);
  const header=element('div','reflection-source');header.append(element('span','','↩ 反射自'),link.root);host.append(header);
  mirrorFields(group('反射镜'),l);
  // What the source gives it: greyed, each row's tip saying so.
  const d=group('随源'),from='随源';d.parentElement!.classList.add('derived-section');
  const derived=(name:string,label:string,value:()=>number,unit:string)=>bindField(fields,d,'inspector',()=>({...numberSpec(name,label,value(),unit),unavailable_reason:from}),()=>{throw new Error(from);});
  absoluteFrequencyRow(fields,d,scope,l,laserReading,()=>from);
  d.append(fieldRow('方向',actualDirection));refreshDirection(l);
  const share='源 × R';
  if(l.intensityMode!=='intensity'){
    bindDerived(fields,d,'inspector',scope,{name:'power',label:'功率 $P$',description:share,from:share},()=>attempt(()=>powerReading(l),()=>l.powerUnit),unitChoices(POWER_UNITS,'功率'),u=>{l.powerUnit=u as PowerUnit;});
    bindDerived(fields,d,'inspector',scope,{name:'waist',label:'束腰 $w_0$',description:from,from},()=>attempt(()=>waistReading(l),()=>l.waistUnit),unitChoices(WAIST_UNITS,'长度'),u=>{l.waistUnit=u as WaistUnit;});
  }
  bindDerived(fields,d,'inspector',scope,{name:'intensity',label:'强度 $I$',description:share,from:share},()=>attempt(()=>intensityReading(l),()=>l.intensityUnit),unitChoices(INTENSITY_UNITS,'强度'),u=>{l.intensityUnit=u as IntensityUnit;});
  derived('polarization','主轴 $\\psi$',()=>l.polarizationAngleDeg,'°');
  derived('ellipticity','椭圆率 $\\chi$',()=>l.ellipticityDeg,'°');
  const pol=element('div','polarization-bars full-form-row');pol.id='polarization-bars';d.append(pol);
  derived('laser-phase','初相位 $\\varphi_0$',()=>l.phaseDeg,'°');
  const detach=command('解除关联',()=>{
    try{detachReflection(scene,l);}catch(error){note(message(error),'error');return;}
    controlsKey='';renderObjects();renderInspector();update();
  },{title:'变为独立的激光'});
  detach.root.id='detach-reflection';const actions=element('div','even-commands preset-actions full-form-row');actions.append(detach.root);d.append(actions);
}
/** 频率 (ui-design.md §1.3–1.4): the definition -- "相对" a base and the value against it -- then
 * the absolute frequency it defines. */
const readoutPrefs=new ReadoutPreferences(()=>((scene.display??={}).readouts??={}) as Record<string,ReadoutPreference>);
// Ten significant digits (0.1 MHz at an optical frequency): twelve do not fit the inspector's box; the tip has every digit.
const laserReading=new FrequencyReading('laser-frequency',readoutPrefs,{digits:10});
const mixingWarning=element('p','note wrap warning-ink mixing-warning','⚠ 离共振太近');
/** A laser's |Ω/2Δ| and whether it is too close to resonance for a static light shift to
 * represent its effect: the levels chart draws one only while |Ω/2Δ| ≤ 1% and every virtual
 * transition keeps its minimum detuning (spectroscopy.ts displayMixing). Recomputed only
 * when a field or a laser changed: the inspector and the levels tag both ask. */
let mixingKey='',mixings=new Map<string,{ratio:number;tooClose:boolean}|undefined>();
function mixingOf(l:Laser):{ratio:number;tooClose:boolean}|undefined{
  const key=JSON.stringify([scene.fields,lights(scene)]);if(key!==mixingKey){mixingKey=key;mixings=new Map();}
  if(mixings.has(l.id))return mixings.get(l.id);
  let found:{ratio:number;tooClose:boolean}|undefined;
  try{const m=displayMixing(scene,l.id);found={ratio:m.ratio,tooClose:!(m.ratio<=STATIC_MIXING_LIMIT)||!m.withinGap};}catch{found=undefined;}
  mixings.set(l.id,found);return found;
}
/** The one warning beside 显示光移: shown while the switch is on and the light is too close. */
function refreshMixing(l:Laser):void{
  const m=mixingOf(l);
  mixingWarning.hidden=!(l.showLightShift===true&&m?.tooClose);
  mixingWarning.title=m&&Number.isFinite(m.ratio)?`能级图不画它的光移：|Ω/2Δ| ${populationValue(m.ratio)}，上限 1%`:'';
}
const referenceReading=new FrequencyReading('reference-frequency',readoutPrefs,{digits:10});
/** 参考能级 (§1.6): E = E(锚点) ± hf(光子) + hδ -- a linked photon follows its laser or reference frequency. */
function levelSection(f:HTMLElement,r:ReferenceLevel):void{
  const fields=inspectorFields,after=()=>{renderObjects();renderInspector();update();};
  bindField(fields,f,'inspector',()=>({name:'level-anchor',label:'锚点',kind:'choice',tree:stateTree(allLevels()),value:r.anchorId}),v=>{if(!getLevel(String(v)))throw new Error('锚点必须是真实原子态');r.anchorId=String(v);},{after});
  bindField(fields,f,'inspector',()=>({name:'level-mode',label:'锚点能量',kind:'choice',segmented:true,choices:[['follow','随锚点'],['zero-field','固定零场']],value:r.anchorMode??'follow'}),v=>{r.anchorMode=v as 'follow'|'zero-field';},{after});
  const sources=[{heading:'激光',leaves:lights(scene).map(l=>({key:`laser:${l.id}`,label:l.name,text:l.name}))},...(scene.referenceFrequencies.length?[{heading:'参考激光',leaves:scene.referenceFrequencies.map(o=>({key:`reference:${o.id}`,label:o.name,text:o.name}))}]:[])];
  bindField(fields,f,'inspector',()=>({name:'level-photon',label:'光子',kind:'choice',tree:sources,allow_none:true,placeholder:'无',value:r.photon?`${r.photon.source.kind}:${r.photon.source.id}`:null,description:'能级随它的频率移动'}),
    v=>{if(v===null||v===''){if(r.photon){const nu=photonFrequencyMHz(r,scene)??0;r.offsetMHz+=r.photon.direction==='emit'?-nu:nu;delete r.photon;}return;}
      const [kind,...rest]=String(v).split(':'),id=rest.join(':');if((kind!=='laser'&&kind!=='reference')||!objectOf(scene,String(v)))throw new Error('未知的光子来源');r.photon={source:{kind,id},direction:r.photon?.direction??'absorb'};},{after});
  if(r.photon)bindField(fields,f,'inspector',()=>({name:'level-direction',label:'方向',kind:'choice',segmented:true,choices:[['absorb','吸收 +hf'],['emit','受激辐射 −hf']],value:r.photon?.direction??'absorb'}),v=>{if(r.photon)r.photon.direction=v as 'absorb'|'emit';},{after});
  bindQuantity(fields,f,'inspector',`level:${r.id}`,()=>({name:'level-offset',label:'偏移 $\\delta$',spin:true,inexact:true}),
    {read:()=>offsetReading(r),write:(v,u)=>setReferenceOffset(r,v,u as DetuningUnit),units:()=>unitChoices(FREQUENCY_UNITS,'频率')},after);
}
function frequencySection(f:HTMLElement,object:DefinedFrequency,reading:FrequencyReading):void{
  const fields=inspectorFields,key=objectKey(scene,object),following=new Set([key,...followers(scene,key)]);
  // No base that is itself or follows it: no cycle can be chosen. No reflection: it has no frequency of its own (follow its source).
  const offered=<T extends {id:string}>(kind:'laser'|'reference',list:readonly T[])=>list.filter(o=>!following.has(`${kind}:${o.id}`));
  const base=bindField(fields,f,'inspector',()=>{const now=expressionBase(object.frequency!);return {name:'frequency-base',label:'$f_\\mathrm{ref}$',kind:'choice',
    tree:frequencyBaseTree({absolute:'光频或真空波长',absoluteText:'绝对',compact:true,lasers:offered('laser',lights(scene).filter(l=>!l.reflection)),references:offered('reference',scene.referenceFrequencies)}),
    // The closed box is short ("零场 F=2 → F′=3"): its tip names the base whole, and says a laser or a reference frequency is followed.
    value:baseKey(now),description:`f_ref：${now.kind==='absolute'?'绝对（f_ref = 0）':now.kind==='transition'?baseName(now,scene):`跟随 ${baseName(now,scene)}`}；换基准不改变光频`};},
    v=>{const base=parseBase(String(v));if(!base)throw new Error('未知的频率基准');setFrequencyBase(scene,object,base);},{after:()=>{renderInspector();renderObjects();update();}});
  const value=bindQuantity(fields,f,'inspector',key,()=>({name:'frequency-value',label:frequencyValueSymbol(object).tex,description:frequencyValueTip(object),spin:true,inexact:true}),
    {read:()=>frequencyValue(object),write:(v,u)=>setFrequencyValue(scene,object,v,u as FrequencyDisplayUnit),
      units:()=>[...unitChoices(FREQUENCY_UNITS,'频率'),...(expressionBase(object.frequency!).kind==='absolute'?unitChoices(WAVELENGTH_UNITS,'波长'):[])]},undefined,
    // A laser's frequency is a scan's knob; a reference frequency's is not (nothing is solved from it alone).
    key.startsWith('laser:')?`${key}:frequency-value`:undefined);
  absoluteFrequencyRow(fields,f,key,object,reading,()=>{const f=object.frequency!;return 'wavelengthNm' in f?'由 λ：f = c/λ':expressionBase(f).kind==='absolute'?'即上面的 f':'f = f_ref + (f − f_ref)';});
}
/** 初态 (ui-design.md §3): one description, edited here only -- a kind, then what that kind needs. */
// Four kinds do not fit the scene panel side by side: a combo box.
const initialKindBox=new ComboBox(picked=>{const kind=picked as InitialKind,levels=allLevels();applyInitial(startingSpec(kind,initialSpec(scene),levels));if(kind==='weights')void editInitialWeights();});
initialKindBox.root.classList.add('initial-kind','narrow');initialKindBox.setChoices(INITIAL_KINDS.map(([kind,words])=>[kind,words] as [Value,string]));
const initialKind={root:initialKindBox.root,setCurrent(kind:string){initialKindBox.value=kind;}};initialKind.root.setAttribute('aria-label','初态类型');
const unpolarizedChoice=new Segmented(manifold=>applyInitial({kind:'unpolarized',manifold:manifold as UnpolarizedManifold}));
unpolarizedChoice.setChoices(UNPOLARIZED);unpolarizedChoice.root.setAttribute('aria-label','未极化的流形');
const initialFields=new Map<string,BoundField>();
const weightsSummary=element('span','initial-summary'),editWeights=command('编辑权重…',()=>void editInitialWeights(),{role:'quiet'});
function renderInitial():void{
  const levels=allLevels(),spec=initialSpec(scene),host=$('initial-state-controls');
  initialKind.setCurrent(spec.kind);
  if(initialBody!==spec.kind||!host.contains(initialKind.root)){
    initialBody=spec.kind;disposeTrees(host);initialFields.clear();host.replaceChildren(initialKind.root);
    if(spec.kind==='state'){
      initialTree??=new TreeCombo(id=>setInitialState(id));initialTree.root.id='initial-state-picker';initialTree.root.classList.add('narrow');initialTree.root.setAttribute('aria-label','初态');host.append(initialTree.root);
    }else if(spec.kind==='unpolarized')host.append(unpolarizedChoice.root);
    else if(spec.kind==='thermal'){
      const rows=form('initial-form narrow');host.append(rows);
      bindQuantity(initialFields,rows,'initial','initial',()=>({name:'temperature',label:'温度 $T$',spin:true,inexact:true,description:'8 个基态上的 Boltzmann 分布'}),
        {read:()=>{const now=initialSpec(scene);return temperatureReading(now.kind==='thermal'?now.temperatureK:DEFAULT_TEMPERATURE_K,dynamics().temperatureUnit!);},
          write:(v,u)=>setTemperature(scene,v,u as TemperatureUnit,allLevels()),units:()=>unitChoices(TEMPERATURE_UNITS,'温度')},()=>{renderInitial();update();});
    }else host.append(weightsSummary,editWeights.root);
  }
  if(spec.kind==='state')initialTree!.setTree(stateTree(levels),spec.id);
  else if(spec.kind==='unpolarized')unpolarizedChoice.setCurrent(spec.manifold);
  else if(spec.kind==='thermal')refreshFields(initialFields);
  else weightsSummary.textContent=initialSummary(spec);
  initialShortcut.title=`初态：${initialSummary(spec,dynamics().temperatureUnit)}`;
}
function applyInitial(spec:InitialStateSpec):void{
  try{setInitialSpec(scene,spec,allLevels());}catch(error){note(message(error),'error');return;}
  renderInitial();update();
}
function setInitialState(id:string):void{const state=getLevel(id);if(!state)return;if(state.manifold!=='ground')spectral=state.manifold;applyInitial({kind:'state',id});}
/** 自定义: a weight for any of the 32 states, in an F × m grid; shown normalized. */
async function editInitialWeights():Promise<void>{
  const levels=allLevels(),start=initialSpec(scene),weights=start.kind==='weights'?start.weights:(startingSpec('weights',start,levels) as {weights:Record<string,number>}).weights;
  const dialog=new Dialog('自定义初态'),grid=element('div','field-grid weights-grid'),inputs=new Map<string,HTMLInputElement>(),fractions=new Map<string,HTMLElement>();
  const ms=[-3,-2,-1,0,1,2,3];grid.style.setProperty('--field-grid-columns',String(ms.length));
  grid.append(element('span','field-grid-head','m'),...ms.map(m=>element('span','field-grid-head',signedInteger(m))));
  for(const [manifold,F] of [['ground',1],['ground',2],['D1',1],['D1',2],['D2',0],['D2',1],['D2',2],['D2',3]] as const){
    grid.append(element('span','field-grid-label',hyperfineLabel(manifold,F)));
    for(const m of ms){
      const cell=element('span','field-grid-cell');grid.append(cell);if(Math.abs(m)>F)continue;
      const id=`${manifold}-${F}-${m}`,input=element('input');input.type='text';input.inputMode='decimal';input.spellcheck=false;input.setAttribute('aria-label',`${idLabel(id)} 的权重`);
      input.value=weights[id]?String(Number(weights[id]!.toPrecision(12))):'';
      const share=element('span','field-grid-reading');cell.append(input,share);inputs.set(id,input);fractions.set(id,share);
    }
  }
  const total=element('p','note wrap');
  dialog.content.append(grid,total);
  dialog.addAction('取消','cancel');const ok=dialog.addAction('确定','ok','primary');
  const read=():Record<string,number>|undefined=>{let bad=false;const out:Record<string,number>={};
    for(const [id,input] of inputs){const text=input.value.trim(),value=text===''?0:Number(text),valid=Number.isFinite(value)&&value>=0;input.toggleAttribute('aria-invalid',!valid);input.classList.toggle('invalid',!valid);if(!valid){bad=true;continue;}if(value>0)out[id]=value;}
    return bad?undefined:out;};
  const refresh=():void=>{const w=read(),sum=w?Object.values(w).reduce((s,v)=>s+v,0):0;
    for(const [id,share] of fractions)share.textContent=w&&sum>0&&w[id]?`${formatNumber(w[id]!/sum*100,{digits:3})}%`:'';
    ok.disabled=!w||!(sum>0);total.textContent=!w?'权重应为非负数':sum>0?`${Object.keys(w).length} 个态 · 按总和归一`:'至少一个权重为正';};
  grid.addEventListener('input',refresh);refresh();
  const answer=dialog.open();inputs.values().next().value?.focus();
  if(await answer!=='ok')return;
  const chosen=read();if(chosen&&Object.keys(chosen).length)applyInitial({kind:'weights',weights:chosen});
}

/** σ⁻, π, σ⁺ of the actual polarization on the quantization axis: the total field, at zero
 * field the first field's reference axis (physics.ts composeMagneticField). */
/** The axis σ and π are read on, short; why it is that axis when no field sets it is the tip (ui-design.md §7). */
function quantizationWords(a:Analysis):{label:string;tip:string}{return a.fieldMagnitudeG>0?{label:'B',tip:'量子化轴：总磁场'}:scene.fields[0]?{label:scene.fields[0].name,tip:'B = 0：量子化轴取这个磁场的参考轴'}:{label:'+z',tip:'无磁场：量子化轴取 +z'};}
function polarizationBars(a:Analysis,l:Laser|undefined):string{const p=l?a.polarizations[l.id]:undefined;if(!p)return '';const axis=quantizationWords(a);return `<span class="note polarization-axis-label" title="${esc(axis.tip)}">相对 ${esc(axis.label)}</span>`+[[formulaMarkup('\\sigma^-'),p.minus],[formulaMarkup('\\pi'),p.pi],[formulaMarkup('\\sigma^+'),p.plus]].map(([label,v])=>`<div class="meter-row"><span>${label}</span><span class="meter"><span class="meter-fill" style="width:${Math.max(0,Math.min(100,Number(v)*100))}%"></span></span><span class="slot readout percent">${esc(populationPercent(Number(v)))}</span></div>`).join('');}


function paintStateBadges():void{
  if(view==='levels')alignLevelReadouts($('levels-chart'));
  document.querySelectorAll<HTMLElement>('.selection-index[data-badge-number]').forEach(host=>drawBadges(host,[[host.dataset.badgeNumber!,host.dataset.clearLabel?'scan':'']]));
  $('levels-chart').querySelectorAll<SVGGElement>('.state-selection-number').forEach(group=>{const holder=document.createElement('span');drawBadges(holder,[[group.dataset.badgeNumber!,'scan']]);const svg=holder.firstElementChild!;svg.setAttribute('x',group.dataset.badgeX!);svg.setAttribute('y',group.dataset.badgeY!);group.replaceChildren(svg);});
}
/** A transition's photon frequency f₁₂ = |E₂ − E₁|/h (the pickers say absorption or emission);
 * `zeroField`: the same two states with no field and no light, the pair's default reference (ui-design.md §1.8). */
function photonValue(fromId:string,toId:string,zeroField=false):FrequencyValue|undefined{
  const read=zeroField?zeroFieldStateValue:stateValue,a=read(fromId,allLevels(),scene),b=read(toId,allLevels(),scene);return a&&b?photon(gap(a,b)):undefined;
}
/** The two-state panel (ui-design.md §1.8): a pair row (❶ ⇄ ❷, 清除), two forms side by side whose rows share their
 * columns (label | value | unit) -- f₁₂, f_ref, f₁₂ − f_ref on the left; |d₁₂|, Ω/2π, p̄₂ on the right --, and a row of
 * actions. Built once and updated in place: every row is always there, a value that cannot be given is "—" with its
 * reason in its tip, so nothing moves on a pick, a swap, a light selected, a base or a unit changed. */
let pairValue:FrequencyValue|undefined,pairZeroField:FrequencyValue|undefined;
const PAIR_AUTOMATIC='零场（同一对态）';
const pairBases=()=>frequencyBaseTree({absolute:'光频',absoluteText:'绝对',lasers:lights(scene),references:scene.referenceFrequencies});
const pairFrequencyReading=new FrequencyReading('pair-frequency',readoutPrefs,{temperature:true});
const pairReading=new FrequencyReading('pair',readoutPrefs,{bases:pairBases,automatic:()=>({name:PAIR_AUTOMATIC,value:pairZeroField})});
/** What the panel reads now: the pair, why a coupling cannot be given (else the coupling), the light Ω is read on. */
type PairCoupling={amplitudeCM:number;rabiMHz?:number};
let pairState:{pair:boolean;defined:boolean;coupling?:PairCoupling;why?:string;light?:Laser;reference:boolean}={pair:false,defined:false,reference:false};
/** p̄ of the state labelled 2, when known. */
let pairPopulation:number|undefined;
// The units |d| and Ω/2π are read in: a display of this session, never saved.
let dipoleUnit='e·a₀',rabiUnit='MHz';
const NO_PAIR='未选两个态';
const pairFields=new Map<string,BoundField>();
type SelectionPanel={badges:Record<LabelSlot,HTMLElement>;pickers:Record<LabelSlot,TreeCombo>;swap:ReturnType<typeof command>;clear:HTMLButtonElement;initial:HTMLButtonElement;monitor:HTMLButtonElement;markText:HTMLInputElement;markSave:HTMLButtonElement};
let selectionPanel:SelectionPanel|undefined;
/** The state the actions act on: the one labelled 2, else the one labelled 1. */
function labelTarget():string|undefined{return stateLabels.second??stateLabels.first;}
function buildSelectionPanel():SelectionPanel{
  const host=$('selection-readout');
  host.innerHTML=`<div class="selection-top"><div class="selection-pair"><div class="selection-endpoint"><span class="badge-mark selection-index" data-badge-number="1"></span><div id="label-first"></div></div><div id="label-swap"></div><div class="selection-endpoint"><span class="badge-mark selection-index" data-badge-number="2"></span><div id="label-second"></div></div></div><button class="quiet" id="clear-selection">清除</button></div><div class="pair-grid"></div><div class="selection-actions"><button class="quiet" id="use-as-initial">设为初态</button><button class="quiet" id="monitor-selected">观察布居</button><div class="mark-editor"><input class="short" id="mark-text" maxlength="32" aria-label="能级标记" placeholder="标记名"><button id="save-mark">标记</button></div></div>`;
  const picker=(slot:LabelSlot,hostId:string,words:string)=>{const tree=new TreeCombo(id=>applyLabels(withLabel(stateLabels,slot,id||undefined)));tree.root.classList.add('narrow');tree.root.setAttribute('aria-label',words);$(hostId).append(tree.root);return tree;};
  const swap=command('⇄',()=>applyLabels(swapLabels(stateLabels)),{role:'quiet',glyph:true,square:true,title:'交换 1 和 2'});$('label-swap').append(swap.root);
  const [first,second]=[...host.querySelectorAll<HTMLElement>('.selection-index')] as [HTMLElement,HTMLElement];
  const panel:SelectionPanel={badges:{first,second},pickers:{first:picker('first','label-first','标记 1 的态'),second:picker('second','label-second','标记 2 的态')},swap,
    clear:$<HTMLButtonElement>('clear-selection'),initial:$<HTMLButtonElement>('use-as-initial'),monitor:$<HTMLButtonElement>('monitor-selected'),markText:$<HTMLInputElement>('mark-text'),markSave:$<HTMLButtonElement>('save-mark')};
  panel.clear.onclick=()=>applyLabels({});
  panel.initial.onclick=()=>{const l=getLevel(labelTarget()??'');if(l)setInitialState(l.id);};
  panel.markSave.onclick=()=>{const id=labelTarget();if(id&&getLevel(id)){const v=panel.markText.value.trim();if(v)scene.marks[id]=v;else delete scene.marks[id];update();}};
  panel.monitor.onclick=()=>{const ids=labelled(stateLabels).map(l=>l.id).filter(id=>getLevel(id));dynamics().monitoredStateIds=[...new Set([...dynamics().monitoredStateIds,...ids])];controlsKey='';showView('dynamics');};
  const grid=host.querySelector<HTMLElement>('.pair-grid')!,left=form('pair-form narrow'),right=form('pair-form narrow');grid.append(left,right);
  // f₁₂ and f₁₂ − f_ref: the frequency reading's unit, base and whole number (frequency-controls.ts); the difference to 1 Hz.
  const frequency=()=>pairFrequencyReading.read(pairValue,scene),shift=()=>pairReading.read(pairValue,scene,hertzText);
  const frequencyWhy=()=>!pairState.pair?NO_PAIR:pairValue?undefined:'态未解析：频率未定义';
  bindDerived(pairFields,left,'pair','',()=>{const why=frequencyWhy()??`|E₂ − E₁|/h；${frequency().tip}`;return {name:'pair-frequency',label:'$f_{12}$',description:why,from:why};},
    ()=>{const r=frequency();return {value:r.value,unit:r.unit,text:r.text};},()=>readingUnits(frequency().units),u=>pairFrequencyReading.setUnit(u as FrequencyUnit));
  const base=bindField(pairFields,left,'pair',()=>({name:'pair-base',label:'$f_\\mathrm{ref}$',kind:'choice',tree:pairBases(),allow_none:true,placeholder:PAIR_AUTOMATIC,value:pairReading.chosenBase()??null,
    description:`f₁₂ − f_ref 与跃迁矩元表的频率列都减去它；缺省"${PAIR_AUTOMATIC}"为这两个态在零场下的 f₁₂`}),
    v=>pairReading.setBase(v===null||v===''?undefined:String(v)),{after:()=>renderResults(false)});
  const difference=bindDerived(pairFields,left,'pair','',()=>{const why=frequencyWhy()??`f₁₂ 减 f_ref；${shift().tip}`;return {name:'pair-shift',label:'$f_{12} - f_\\mathrm{ref}$',description:why,from:why};},
    ()=>{const r=shift();return {value:r.value,unit:r.unit,text:r.text};},()=>readingUnits(shift().units),u=>{pairReading.setUnit(u as FrequencyUnit);renderResults(false);});
  // |d₁₂| and Ω/2π: the coupling, or why there is none; Ω on the light selected, named in its tip.
  const couplingWhy=()=>!pairState.pair?NO_PAIR:pairState.why;
  bindDerived(pairFields,right,'pair','',()=>{const why=couplingWhy()??'电偶极矩元';return {name:'pair-dipole',label:'$|d_{12}|$',description:why,from:why};},
    ()=>{const c=couplingWhy()?undefined:pairState.coupling,amplitude=c?Math.abs(c.amplitudeCM):NaN;
      return dipoleUnit==='C·m'?{value:amplitude,unit:'C·m',text:`${measuredNumber(amplitude/1e-29,4)} × 10⁻²⁹`}:{value:amplitude/EA0,unit:'e·a₀',text:measuredNumber(amplitude/EA0,4)};},
    [{value:'e·a₀',label:'e·a₀',group:'电偶极矩'},{value:'C·m',label:'C·m',group:'电偶极矩'}],u=>{dipoleUnit=u;});
  const rabiWhy=()=>couplingWhy()??(pairState.light?undefined:'未选中激光：Ω/2π 读选中的那束光');
  bindDerived(pairFields,right,'pair','',()=>{const l=pairState.light,why=rabiWhy()??`「${l!.name}」${l!.enabled?'':'（未启用）'}在这条跃迁上的 Ω/2π`;return {name:'pair-rabi',label:'$\\Omega/2\\pi$',description:why,from:why};},
    ()=>{const rabi=rabiWhy()?NaN:pairState.coupling?.rabiMHz??NaN,value=rabiUnit==='kHz'?rabi*1e3:rabi;return {value,unit:rabiUnit,text:measuredNumber(value,4)};},
    unitChoices(['kHz','MHz'],'频率'),u=>{rabiUnit=u;});
  const populationWhy=()=>!pairState.pair?NO_PAIR:pairState.reference?'态 2 是参考能级，没有布居':pairPopulation===undefined?'布居待计算':undefined;
  bindDerived(pairFields,right,'pair','',()=>{const why=populationWhy()??'态 2 的长期平均布居 p̄';return {name:'pair-population',label:'$\\bar{p}_2$',description:why,from:why};},
    ()=>{const p=populationWhy()?NaN:pairPopulation!;return {value:p*100,unit:'%',text:populationValue(p).replace(/%$/,'')};},[{value:'%',label:'%'}],()=>{});
  requestAnimationFrame(()=>alignUnitPickers(grid,{numberColumn:true}));
  return panel;
}
/** The pair panel's population row from `snapshot` (or unknown while the shown result is obsolete). */
function refreshPairPopulation(populations:Record<string,number>|undefined):void{
  pairPopulation=stateLabels.second?populations?.[stateLabels.second]:undefined;pairFields.get('pair::pair-population')?.refresh();
}
/** The panel for the labelled pair, its rows read again in place. */
function renderSelection(a:Analysis,l:Laser|undefined):void{
  const panel=selectionPanel??=buildSelectionPanel(),from=stateLabels.first,to=stateLabels.second,target=labelTarget(),physical=!!target&&!!getLevel(target);
  const groups=stateTree(allLevels(),scene.references);
  for(const slot of ['first','second'] as const){
    const set=!!stateLabels[slot],badge=panel.badges[slot],n=slot==='first'?1:2;
    panel.pickers[slot].setTree(groups,stateLabels[slot]??'','未标记');
    if(set){badge.dataset.clearLabel=slot;badge.setAttribute('role','button');badge.tabIndex=0;badge.title=`取消标记 ${n}`;}
    else{delete badge.dataset.clearLabel;badge.removeAttribute('role');badge.removeAttribute('tabindex');badge.removeAttribute('title');}
    drawBadges(badge,[[String(n),set?'scan':'']]);
  }
  panel.swap.disabled=!from||!to;panel.clear.disabled=!from&&!to;
  panel.initial.disabled=!physical;panel.monitor.disabled=![from,to].some(id=>id&&getLevel(id));panel.markText.disabled=panel.markSave.disabled=!physical;
  // The mark's words are the target's when the target or the marks change, never under the operator's typing.
  const host=$('selection-readout'),key=JSON.stringify([stateLabels,scene.marks]);
  if(host.dataset.selectionKey!==key){host.dataset.selectionKey=key;panel.markText.value=target&&physical?scene.marks[target]??'':'';}
  // What the rows read.
  const defined=a.spectroscopy?.status!=='unresolved',first=from&&getLevel(from),second=to&&getLevel(to);
  pairValue=from&&to&&defined?photonValue(from,to):undefined;pairZeroField=from&&to?photonValue(from,to,true):undefined;
  let coupling:PairCoupling|undefined,why:string|undefined;
  if(!first||!second)why='一端是参考能级：没有矩元';
  else if(!defined)why='态未解析：矩元未定义';
  else if(!scene.lasers.length){const bare=dipoleBetweenStates(first.id,second.id,a.fieldMagnitudeG);if(bare.allowed)coupling={amplitudeCM:bare.amplitudeCM};else why='E1 禁戒：这两个态之间没有电偶极矩元';}
  else{const light=selectedBeam(l)?l!:scene.lasers[0]!,transition=spectroscopyCoupling(a,light,first.id,second.id);
    if(!transition)why='矩元未定义';else if(!transition.allowed)why='E1 禁戒：这两个态之间没有电偶极矩元';else coupling={amplitudeCM:transition.amplitudeCM,...(selectedBeam(l)?{rabiMHz:transition.rabiMHz}:{})};}
  pairState={pair:!!from&&!!to,defined,...(coupling?{coupling}:{}),...(why?{why}:{}),...(selectedBeam(l)?{light:l!}:{}),reference:!!to&&!second};
  pairPopulation=to&&second?populationSnapshot().populations?.[to]:undefined;
  refreshFields(pairFields);
}
function renderDetails(hostId:string,markup:string):void{
  const host=$(hostId),next=element('div');next.innerHTML=markup;const nodes:HTMLElement[]=[];
  for(const incoming of [...next.children] as HTMLElement[]){
    const existing=[...host.children].find(el=>el.className===incoming.className) as HTMLElement|undefined;
    if(existing){if(existing.dataset.markup!==incoming.innerHTML){existing.innerHTML=incoming.innerHTML;existing.dataset.markup=incoming.innerHTML;}nodes.push(existing);}
    else{incoming.dataset.markup=incoming.innerHTML;nodes.push(incoming);}
  }
  reconcileChildren(host,nodes);
}
/** The table reads the two-state readout's base and unit (ui-design.md §1.8): the chosen base for
 * every row, or under the zero-field default each row against its own two states at zero field. Only components with Ω ≠ 0 are listed. */
type TransitionRow={id:string;from:string;to:string;emission:boolean;component:string;componentTip:string;frequency:string;frequencyTip:string;rabi:string;strength:number};
function transitionTable(transitions:Transition[]):{heading:string;rows:TransitionRow[]}{
  const listed=transitions.filter(t=>t.rabiMHz>0),ends=(t:Transition)=>transitionEndpoints(t,referenceStateId(lights(scene).find(l=>l.id===t.laserId)))!;
  const fixed=pairReading.fixedBase(scene),relative=fixed?.base.kind!=='absolute';
  const pref=pairReading.chosenUnit(),unit:DetuningUnit=pref&&isDetuningUnit(pref)?pref:relative?'MHz':'THz';
  return {heading:readingHeading(!relative,unit),rows:listed.map(t=>{
  const endpoints=ends(t),mixed=t.mixedPolarization===true,ν=photonValue(endpoints.fromId,endpoints.toId),origin=fixed?.value??photonValue(endpoints.fromId,endpoints.toId,true);
  // A difference to 1 Hz (as f₁₂ − f_ref), an absolute frequency to twelve digits; every digit in the tip.
  const reading=ν&&origin?inUnit(difference(ν,origin),unit):NaN;
  return {id:t.id,from:endpoints.fromId,to:endpoints.toId,emission:endpoints.emission,
    component:mixed?'混合':t.q===-1?'$\\sigma^-$':t.q===0?'$\\pi$':'$\\sigma^+$',
    componentTip:mixed?'多个球分量相干耦合':t.mLabelApproximate?`q=${t.q}；mF 为主成分标签`:`q=${t.q}；Δm=${endpoints.deltaM}`,
    frequency:Number.isFinite(reading)?relative?hertzText(reading,unit):readoutText(reading,false):'—',frequencyTip:Number.isFinite(reading)?`${reading} ${unit}`:'',rabi:measuredNumber(t.rabiMHz,4),strength:t.strength*t.weight};
})};}
/** 跃迁矩元 as a fluent TableView: its rows found by their transition and its two states (a click picks the pair,
 * as the arrows do), every column as wide as it declares. */
const transitionTable$=new TableView<TransitionRow>([
  {key:'route',title:'参考态 → 末态',left:true,grow:1,fit:'5P₃/₂ · F′=3 · m=−3 → 5P₃/₂ · F′=3 · m=−3',tip:row=>row.emission?'受激辐射':'吸收',
   markup:row=>`${stateCell(row.from)} → ${stateCell(row.to)}`},
  {key:'component',title:'分量',fit:'混合',tip:row=>row.componentTip,text:row=>row.component},
  // As wide as 1 Hz needs: a difference of some THz in MHz, or twelve digits of a frequency in THz.
  {key:'frequency',title:readingHeading(false,'MHz'),text:row=>row.frequency,tip:row=>row.frequencyTip,fit:'−0000000.000 000'},
  {key:'rabi',title:'$\\Omega/2\\pi$ / MHz',text:row=>row.rabi,fit:'0000.000'},
  {key:'strength',title:'耦合强度',width:'calc(3 * var(--control))',tip:()=>'相对 D2 循环跃迁，含偏振权重',
   markup:row=>`<span class="meter"><span class="meter-fill" style="width:${Math.min(100,row.strength*100)}%"></span></span>${measuredNumber(row.strength,4)}`},
],row=>row.id);
transitionTable$.root.classList.add('transition-table','row-links');
transitionTable$.data=row=>({transition:row.id,fromState:row.from,toState:row.to});
// The arrows pick a row's pair as a click does (the click is the page's delegated one, by data-transition).
transitionTable$.chosen=id=>{const row=transitionRows.find(row=>row.id===id);if(row)applyLabels({first:row.from,second:row.to});};
let transitionRows:TransitionRow[]=[];

// ---------------------------------------------------------------- solver
/** The page whose results are shown. */
function resultPage():View{return view;}
/** Whether the page shown is one of the scene's own solve (the levels' or the dynamics'): the others ask for none. */
function showsResult():boolean{return view==='levels'||view==='dynamics';}
/** The page shows a trajectory: every page but the levels', which shows the atom at rest (p̄ alone). */
function showsTrajectory():boolean{return resultPage()!=='levels';}
/** What a mean depends on: the physics and the initial state (not the duration, the samples or T). */
function meanKey():string{return meanInputsKey(scene,dynamics());}
/** What a trajectory depends on: the mean's inputs, the duration and the samples (not T). */
function trajectoryKey():string{return trajectoryInputsKey(scene,dynamics());}
function currentInputs():SolveInputs{return {trajectoryKey:trajectoryKey(),meanKey:meanKey()};}
/** The mean at the chosen T, from any result of these mean inputs that carried it (a mean run
 * returns every T). */
function cachedMean():SolvedRecord|undefined{return means.get(meanKey(),dynamics().meanHorizonUs);}
function shownTrajectory():SolvedRecord|undefined{return trajectories.get(trajectoryKey(),'trajectory');}
/** The request the page needs now: none when its trajectory and its mean at T are here. */
function neededSolve():SolveKind|undefined{
  // A scene without a tweezer to hold the atom is not asked for (tweezer.ts solveRefusal).
  if(solveRefusal(scene))return undefined;
  // A stopped or failed solve's last checkpoint is shown as the result, and is not the trajectory: 开始计算 solves it.
  const trajectory=shownTrajectory();
  return plannedSolve(showsTrajectory(),{trajectory:!!trajectory&&!trajectory.checkpoint,mean:!!cachedMean()},motionOn());
}
/** The one solve that starts by itself: the long-time mean of the levels' page (the user, 12-08: "自动跑的只有能级界面的
 * 那个稳态求解"). A time evolution starts on 开始计算 alone. */
function automaticSolve():SolveKind|undefined{return showsTrajectory()?undefined:neededSolve();}
/** A request's identity: what it computes, for which inputs. */
function requestKey(kind:SolveKind|undefined):string{
  const horizon=JSON.stringify(dynamics().meanHorizonUs);
  return kind==='mean'?`mean|${meanKey()}|${horizon}`:kind==='full'?`full|${trajectoryKey()}|${horizon}`:kind==='trajectory'?`trajectory|${trajectoryKey()}`:'';
}
/** What the page shows, to know when what is drawn has gone stale. */
function shownKey():string{return `${showsTrajectory()?trajectoryKey():meanKey()}|${JSON.stringify(dynamics().meanHorizonUs)}`;}
/** 停止 holds for the request it stopped, until other inputs are asked for. */
function stoppedHere():boolean{return stoppedKey!==''&&stoppedKey===requestKey(neededSolve());}
function cachedAnalysis():Analysis{
  const spectrum=resultPage()==='levels',key=JSON.stringify({kind:spectrum?'spectrum':'bare',fields:scene.fields,lasers:lights(scene),initial:initialId(),excluded:spectrum?activeLaser()?.id:undefined});
  const cached=analysisCache.get(key);if(cached)return cached;
  const start=performance.now(),analysis=spectrum?spectroscopyAnalysis(scene,activeLaser()?.id):analyze(scene);

  analysisCache.set(key,analysis);while(analysisCache.size>4)analysisCache.delete(analysisCache.keys().next().value!);
  root.dataset.spectrumBuildCount=String(++spectrumBuildCount);root.dataset.spectrumComputeMs=String(performance.now()-start);return analysis;
}
function invalidateObsoletePopulation():void{
  // Retain the current inputs' results only: other physics or another initial state drops the
  // means, another duration or other samples the trajectory; revisiting earlier inputs solves again.
  trajectories.activate(trajectoryKey());means.activate(meanKey());
  // A stop holds for the inputs it stopped; other inputs, even the stopped ones again later, solve.
  if(stoppedKey&&!stoppedHere())stoppedKey='';
  // A request that brings nothing for these inputs is obsolete; another T or another view is not.
  if(running){const brings=delivers(running.kind,running,currentInputs());if(!brings.trajectory&&!brings.mean)cancelObsoleteSolve();}
  const key=shownKey();
  if(renderedPopulationKey&&renderedPopulationKey!==key){
    if(view==='levels')patchLevelPopulations($('levels-chart'),{label:'布居待计算',meanLabel:meanSymbol(undefined),initialId:singleInitialId()});
    refreshPairPopulation(undefined);
    root.dataset.populationFresh='false';if(latestAnalysis&&view==='levels')populationToolbar();
  }
}
/** The levels chart's populations -- p̄(T), the atom at rest -- and their hover words; a value outside the tolerance
 * says its error and that tolerance. */
function paintLevelPopulations(snapshot:ReturnType<typeof populationSnapshot>):void{
  const result=currentResult();
  patchLevelPopulations($('levels-chart'),{populations:snapshot.populations,mean:meanPopulationsInView(),label:snapshot.label,meanLabel:meanSymbol(),initialId:singleInitialId(),
    note:snapshot.outside&&snapshot.tolerance!==undefined&&snapshot.error!=null?exceedsNote(snapshot.error,snapshot.tolerance):snapshot.unread?UNREAD_NOTE:'',
    meanNote:result?.mean.converged&&!result.mean.withinTolerance?(result.mean.estimatedError===null?UNREAD_NOTE:exceedsNote(result.mean.estimatedError,MEAN_TOLERANCE)):''});
}
function refreshPopulationOnly():void{
  if(analysisError){refreshStatus();return;}
  if(view==='levels'){
    const snapshot=populationSnapshot();populationToolbar();paintLevelPopulations(snapshot);
    alignLevelReadouts($('levels-chart'));
    refreshPairPopulation(snapshot.populations);
  }else if(view==='dynamics')renderDynamics(latestAnalysis);
  renderResultDetails();
  renderedPopulationKey=shownKey();root.dataset.populationFresh=String(!!currentResult());root.dataset.populationPaintCount=String(++populationPaintCount);refreshStatus();
}
/** A solve of what the page shows and is not here. By itself (every change): the levels' long-time mean alone, never
 * twice, never after 停止 for those inputs, and never in the way of a running evolution (it is asked for when that
 * ends). `pressed` (开始计算): the time evolution, with its mean unless that is cached or the atom moves; not while a
 * scan runs (the user, 12-08: a scan and an evolution never run together; the scan is stopped first). */
function requestSolve(pressed=false):void{
  const kind=pressed?neededSolve():automaticSolve(),key=requestKey(kind);
  // A refused scene asks for nothing and its inputs' result is gone: once the refusal is lifted, the inputs of the last
  // request are asked for again.
  if(!kind&&!running&&solveRefusal(scene)){requestedKey='';requestedKind=undefined;}
  if(!kind||(pressed?scanBusy:!!running||key===stoppedKey||key===requestedKey))return;
  if(pressed)stoppedKey='';
  // A running request that brings what is missing goes on: another view or another T must not
  // cancel or repeat it (a mean run returns every T).
  const inputs=currentInputs();
  if(running&&covers(running.kind,running,kind,inputs))return;
  const submitted:Submitted={kind,inputs,epochs:{trajectory:trajectories.activate(inputs.trajectoryKey),mean:means.activate(inputs.meanKey)}},horizon=dynamics().meanHorizonUs;
  solver.cancel();requestedKey=key;requestedKind=kind;running={kind,...inputs};
  const revision=++solverRevision;clearTimeout(solverTimer);solverBusy=true;solverQueued=true;solverError='';
  const submittedScene=structuredClone(scene),submittedSettings=structuredClone(dynamics()),submittedAt=performance.now();
  const stillCurrent=()=>revision===solverRevision;
  // What waited for this solve to end: the levels' mean.
  const ended=()=>{if(showsResult())requestSolve();};
  // A checkpoint is kept, not drawn: the page shows the final result, rendered once.
  lastCheckpoint=undefined;
  // A motion solve -- the client sends the motion with a trajectory alone (solver-client.ts motionOf) -- keeps its course.
  const options=solveOptions(kind),started:Course|undefined=!options.includeMean&&motionRequest(submittedSettings)?{startedAt:submittedAt,stages:[],marks:[]}:undefined;course=started;
  const submittedOptions={...options,onProgress:(result:DynamicsResult)=>{
    if(!stillCurrent())return;
    lastCheckpoint={...submitted,record:{result,wallMs:performance.now()-submittedAt,horizon},arrived:performance.now()};
    const mark=started&&courseMark(result,performance.now()-started.startedAt);if(mark)addMark(started!,mark);
    refreshStatus();
  },onStage:(stage:SolveStage)=>{
    if(!stillCurrent()||!started)return;
    started.stages.push({atMs:performance.now()-started.startedAt,stage});refreshStatus();
  }};
  solverTimer=window.setTimeout(async()=>{
    if(!stillCurrent())return;solverQueued=false;refreshPopulationOnly();
    try{
      const begin=performance.now(),result=await solver.solve(submittedScene,submittedSettings,submittedOptions);if(!stillCurrent())return;
      solverWallMs=performance.now()-begin;lastCheckpoint=undefined;course=undefined;
      storeResult({result,wallMs:solverWallMs,horizon},submitted);
      solverBusy=false;running=undefined;refreshPopulationOnly();ended();
    }catch(e){if(!stillCurrent())return;keepLastCheckpoint('failed');course=undefined;solverBusy=false;running=undefined;solverError=message(e);refreshPopulationOnly();ended();}
  },16);
  refreshPopulationOnly();
}
/** A final result: its trajectory, and its mean at every T (a kept checkpoint's replaced). */
function storeResult(record:SolvedRecord,{kind,inputs,epochs}:Submitted):void{
  if(kind!=='mean')trajectories.set(inputs.trajectoryKey,epochs.trajectory,'trajectory',record);
  if(kind!=='trajectory')for(const mean of horizonRecords(record))means.set(inputs.meanKey,epochs.mean,mean.horizon,mean);
}
function cancelObsoleteSolve():void{solver.cancel();solverRevision++;clearTimeout(solverTimer);lastCheckpoint=undefined;course=undefined;requestedKey='';requestedKind=undefined;running=undefined;solverBusy=false;solverQueued=false;solverError='';}
/** The running solve's last checkpoint becomes the result, rendered once and marked: its
 * trajectory, and its mean at every T where no final mean is here. */
function keepLastCheckpoint(cause:'stopped'|'failed'):void{
  const last=lastCheckpoint;lastCheckpoint=undefined;if(!last)return;
  const record:SolvedRecord={...last.record,checkpoint:cause},{trajectoryKey:tKey,meanKey:mKey}=last.inputs;
  const kept=keptCheckpoint(record.result,last.kind,horizon=>{const mean=means.get(mKey,horizon);return !!mean&&!mean.checkpoint;});
  if(kept.trajectory)trajectories.set(tKey,last.epochs.trajectory,'trajectory',record);
  for(const mean of horizonRecords(record))if(kept.horizons.includes(mean.horizon))means.set(mKey,last.epochs.mean,mean.horizon,mean);
}
/** 停止: the running solve ends here and its last checkpoint stands as the result. What that leaves
 * missing (a full request's mean before its first checkpoint) is not asked for while these inputs
 * stand; other inputs solve again. `whatever`: the solve running stops whatever the page shown needs (a scan's
 * start); without it, only the solve of what the page shows. */
function stopSolve(whatever=false):void{
  const kind=currentSolverBusy()?neededSolve():whatever&&solverBusy&&running?running.kind:undefined;
  if(!kind)return;
  keepLastCheckpoint('stopped');cancelObsoleteSolve();const key=requestKey(kind);stoppedKey=key;requestedKey=key;
  if(view==='dynamics')renderDynamics(latestAnalysis);else refreshPopulationOnly();
  refreshStatus();if(showsResult())requestSolve();
}
/** 开始计算, on the 布居演化 page, in the 时长 row right of its unit: the time evolution of the scene as it is. Always there, one
 * size in one place; on (the primary blue) while it would start something: a value typed in a box and not yet sent
 * (it is sent first, as leaving the box sends it), or inputs whose result is not here and not being computed. Off (the
 * light face), with why in its tip, while a scan runs, for a scene that is not solved, while these very inputs are
 * being computed, and when the result shown is already theirs. */
const evolveStart=command('开始计算',()=>startEvolve(),{role:'primary'});evolveStart.root.id='evolve-start';
/** Every solve input with a value typed and not yet sent: the dynamics settings, the inspector's rows and 初态's. */
function typedFields():{key:string;field:Field}[]{
  const typed:{key:string;field:Field}[]=[];
  for(const registry of [dynamicsFields,inspectorFields,initialFields])for(const [key,{field}] of registry)if(field.typed&&field.root.isConnected)typed.push({key,field});
  return typed;
}
function startEvolve():void{
  // What is typed goes first, the way leaving its box sends it; a value refused shows why there and nothing starts.
  const typed=typedFields();
  for(const {field} of typed)field.commitTyped();
  if(typed.some(({key,field})=>field.typed||fieldProblems.has(key))){refreshEvolveStart();return;}
  requestSolve(true);
}
function refreshEvolveStart():void{
  const refusal=solveRefusal(scene),kind=neededSolve(),typed=typedFields().length>0,computing=currentSolverBusy();
  evolveStart.disabled=scanBusy||!typed&&(!kind||computing);
  const why=scanBusy?'扫描运行中：停止后再计算':typed?'':refusal?refusal:computing?'正在计算当前参数':kind?'':'已是当前参数的结果';if(evolveStart.root.title!==why)evolveStart.root.title=why;
}
/** What the page shows: the mean at T alone on the levels' page, else the trajectory
 * with the mean at T (or none yet). */
function currentRecord():SolvedRecord|undefined{
  const mean=cachedMean();if(!showsTrajectory())return mean;
  // A motion trajectory carries no long-time mean (solve-plan.ts plannedSolve).
  const trajectory=shownTrajectory();return trajectory&&(trajectory.result.motion?trajectory:withMean(trajectory,mean));
}
const mergedRecords=new WeakMap<SolvedRecord,{mean:SolvedRecord|undefined;record:SolvedRecord}>();
function withMean(trajectory:SolvedRecord,mean:SolvedRecord|undefined):SolvedRecord{
  const horizon=dynamics().meanHorizonUs,saved=mergedRecords.get(trajectory);if(saved&&saved.mean===mean&&saved.record.horizon===horizon)return saved.record;
  const meanResult=mean?.result.mean??{converged:false,status:'not-requested' as const,populations:null,estimatedError:null,withinTolerance:false};
  const checkpoint=trajectory.checkpoint??mean?.checkpoint,record={...trajectory,result:{...trajectory.result,mean:meanResult},horizon,...(checkpoint?{checkpoint}:{})};
  mergedRecords.set(trajectory,{mean,record});return record;
}
function currentResult():DynamicsResult|undefined{return currentRecord()?.result;}
/** The last request's failure, while its inputs stand. */
function currentSolverError():string{return requestedKind&&requestedKey===requestKey(requestedKind)?solverError:'';}
/** The running request brings something the page shows and does not have yet. */
function currentSolverBusy():boolean{const kind=neededSolve();return solverBusy&&!!running&&!!kind&&covers(running.kind,running,kind,currentInputs());}
function meanPopulationsInView(a=latestAnalysis):Record<string,number>|undefined{
  const result=currentResult(),mean=result?.mean;if(!result||!mean?.converged||!mean.populations)return undefined;
  if(resultPage()!=='levels')return mean.populations;
  let entries=projectedPopulationCache.get(a);if(!entries){entries=new WeakMap();projectedPopulationCache.set(a,entries);}if(entries.has(mean))return entries.get(mean)??undefined;
  const projected=projectSpectroscopyPopulations(a,{states:result.states.map(state=>state.id),populations:result.states.map(state=>mean.populations![state.id]??0),density:mean.density,basis:result.states});entries.set(mean,projected);return projected??undefined;
}
/** The populations the levels chart is coloured by -- p̄(T) of the atom at rest at the focus --, what they are, and
 * their estimated error with the tolerance it is tested against (ε). */
function populationSnapshot():{populations?:Record<string,number>;label:string;error?:number|null;outside?:boolean;unread?:boolean;tolerance?:number}{
  const result=currentResult();
  if(!result)return {label:currentSolverBusy()?'计算中':'待计算'};
  // p̄(T) not within: beyond where its error is a number, unread where it has none.
  const populations=meanPopulationsInView(),s=result.mean;return s?.converged&&s.populations?{populations,label:populations?meanSymbol(result):'布居未定义',error:s.estimatedError,outside:!s.withinTolerance&&s.estimatedError!==null,unread:!s.withinTolerance&&s.estimatedError===null,tolerance:MEAN_TOLERANCE}:{label:'长期布居未解析'};
}
/** 详情 (ui-design.md §7): the shown result's numbers -- a label and a value each --, its notes, one line each (a
 * failure's reason, what lies outside the model's scope, each error beyond its target, the engine's hints), and a
 * motion result's approximation ledger. Collapsed under the result until asked for. */
function resultDetailsMarkup():string{
  const result=currentResult(),error=currentSolverError(),axis=latestAnalysis?.fieldAxis;
  const row=(label:string,value:string)=>`<span class="field-label">${esc(label)}</span><span class="readout-edit">${esc(value)}</span>`;
  const against=(error:number,target:number)=>`${errorPercent(error)} / ${errorPercent(target)}`,angle=(deg:number)=>`${formatNumber(deg,{places:2})}°`;
  const accuracy=result?.populationAccuracy,largest=accuracy&&largestError(accuracy),motion=result?.motion,mean=result?.mean,temperature=motion?.approximations.totals.temperature;
  const rows=[
    ...(axis?[row('量子化轴',`θ ${angle(axis.thetaDeg)} · φ ${angle(axis.phiDeg)}`)]:[]),
    ...(result?[row('耗时',formatElapsed(currentRecord()?.wallMs??solverWallMs))]:[]),
    ...(motion?[row('轨迹',`${motion.trajectories} 条`),row('时间步长',withUnit(motion.timeStepUs,'μs',{digits:3}))]:[]),
    // The largest over the outputs: no row where an output's is unread (accuracy.ts largestError) -- the next says how many are.
    ...(accuracy&&largest!==undefined?[row('布居误差 / 目标',against(largest,accuracy.requestedTolerance))]:[]),
    ...(accuracy?.unread?.length?[row(`误差${UNREAD}`,`${accuracy.unread.length} 个时刻`)]:[]),
    // The engine's worst among the outputs with a number; no number where an output with a temperature has its error
    // unread (accuracy.ts temperatureUnread) -- outputs without a temperature (fewer than two atoms held) do not count.
    ...(motion&&temperatureUnread(motion).some(Boolean)?[row('温度误差 / 目标',UNREAD)]:temperature?[row('温度误差 / 目标',against(temperature.error,temperature.target))]:[]),
    ...(mean?.converged&&mean.estimatedError!==null?[row(`${meanSymbol(result)} 误差 / 目标`,against(mean.estimatedError,MEAN_TOLERANCE))]:[]),
    // p̄(T) at a T shorter than this is still relaxing.
    ...(mean?.slowestRelaxationUs!=null?[row('最慢弛豫',(()=>{const unit=timeDisplayUnit(mean.slowestRelaxationUs!);return withUnit(mean.slowestRelaxationUs!*unit.factor,unit.name,{digits:3});})())]:[]),
  ];
  const notes=[error?solverText(error):'',...scopeNotes.map(note=>note.text),...(view==='levels'?latestAnalysis?.spectroscopy?.warnings??[]:[]),...(result?[...beyondReasons(result),...unreadReasons(result),showsTrajectory()?referenceSentence(result):'']:[]),
    accuracy?.status==='estimated-partial'&&accuracy.reason?solverText(accuracy.reason):'',mean&&!(mean.converged&&mean.withinTolerance)&&mean.reason?solverText(mean.reason):'',
    ...(motion?.approximations.hints??[]).map(solverText)].filter(Boolean);
  return `<div class="form solver-readouts">${rows.join('')}</div>${notes.length?`<ul class="result-notes">${notes.map(text=>`<li>${esc(labelStateIds(text))}</li>`).join('')}</ul>`:''}`+
    `${motion?approximationLedger(motion.approximations):''}${failureRecords.length?'<button data-export-solver-failures>导出失败记录</button>':''}`;
}
/** The largest of a ledger's items (the first of equals; none in an empty ledger). */
function largestItem<T extends {estimate:number|null}>(items:readonly T[]):T|undefined{return items.reduce<T|undefined>((a,b)=>!a||(b.estimate??0)>(a.estimate??0)?b:a,undefined);}
/** A motion result's approximation ledger (solver-types.ts ApproximationLedger): each approximation, its estimated
 * error -- the engine gives it as a share of the target (its flag reads the same numbers as multiples of it) -- and what the engine did about it, in the engine's order, at the column's one precision (accuracy.ts
 * `ledgerRows`). An item the engine has no number for (its part unread) says 未读出. The items that read zero there
 * close the table in one line: their number, the half unit of the last place they all lie under, and the largest of
 * them. The totals are the engine's; nothing is summed here. */
function approximationLedger(ledger:ApproximationLedger):string{
  const {places,listed,rest}=ledgerRows(ledger.items),largest=largestItem(rest);
  ledgerShown=listed.map((item,at)=>({key:String(at),label:item.label,error:item.estimate===null?UNREAD:`${formatNumber(item.estimate*100,{places})}%`,action:item.action}));
  const closing=largest?`<p class="note wrap ledger-rest">另 ${rest.length} 项 &lt; ${formatNumber(.5*10**-places,{digits:1})}%，最大 ${errorPercent(largest.estimate??0)}</p>`:'';
  return ledger.items.length?`<div class="ledger-slot"></div>${closing}`:'';
}
/** The ledger as a fluent TableView (read only), mounted in its slot once 详情's markup is in. */
type LedgerRow={key:string;label:string;error:string;action:string};
let ledgerShown:LedgerRow[]=[];
const ledgerTable$=new TableView<LedgerRow>([
  {key:'label',title:'近似',left:true,grow:2,text:row=>row.label,tip:row=>row.label},
  {key:'error',title:'误差 / 目标',text:row=>row.error,fit:'000.000%'},
  {key:'action',title:'处理',left:true,grow:3,text:row=>row.action,tip:row=>row.action},
],row=>row.key);
ledgerTable$.root.classList.add('ledger-table');
/** 详情's disclosure: one, at the foot of the result page shown (the levels' or the dynamics'), closed until opened --
 * by its summary, or by a mark on the status line. */
const resultDetails=element('details','result-details'),resultDetailsBody=element('div','solver-details'),resultDetailsCard=element('section','details-card');
resultDetails.id='result-details';resultDetails.append(element('summary','','详情'),resultDetailsBody);resultDetailsCard.append(resultDetails);
resultDetails.addEventListener('toggle',()=>{if(resultDetails.open)renderResultDetails();});
function renderResultDetails():void{
  const page=view==='levels'?levelsPage:view==='dynamics'?dynamicsPage:undefined;
  if(!page){resultDetailsCard.remove();return;}
  if(page.lastElementChild!==resultDetailsCard)page.append(resultDetailsCard);
  if(!resultDetails.open)return;
  const markup=resultDetailsMarkup();if(resultDetailsBody.dataset.markup!==markup){resultDetailsBody.dataset.markup=markup;resultDetailsBody.innerHTML=markup;}
  const ledgerSlot=resultDetailsBody.querySelector('.ledger-slot');
  if(ledgerSlot){if(ledgerTable$.root.parentElement!==ledgerSlot)ledgerSlot.replaceChildren(ledgerTable$.root);ledgerTable$.setRows(ledgerShown,null);}
}
/** A mark on the status line opens 详情 on a result page. */
function openDetails():void{
  if(!showsResult()){view='dynamics';update();}
  resultDetails.open=true;renderResultDetails();requestAnimationFrame(()=>resultDetails.scrollIntoView({block:'nearest'}));
}
// The levels page's population row: what the cards are coloured by -- the atom at rest at the focus, the motion's
// trajectory being the 布居演化 page's --, its time T, the scale and the F totals; laid out once, nothing comes or goes.
const populationKind=element('span','population-label','静止原子 p̄');populationKind.id='population-kind';populationKind.title='原子静止于光镊焦点时内态的布居，不含运动';
/** p̄(T)'s time T: 1 s · 100 ms (in the toolbar beside its label; there is no t → ∞). p̄(T) is the
 * population at t = T with only the fast oscillations around T averaged out, not an average over
 * 0–T. A mean run returns both, so changing T shows the other from the cache. */
const HORIZONS:[string,number][]=[['1e6',1e6],['1e5',1e5]];
const meanHorizon=new Segmented(value=>{dynamics().meanHorizonUs=HORIZONS.find(([key])=>key===value)![1];meanHorizon.setCurrent(value);update();});
meanHorizon.setChoices(HORIZONS.map(([key,us])=>[key,horizonText(us)]));meanHorizon.root.setAttribute('aria-label','长期布居的时刻 T');meanHorizon.root.title='T 时刻的布居，快振荡已平均';meanHorizon.root.classList.add('mean-horizon');
function horizonText(us:number):string{return us===1e6?'1 s':us===1e5?'100 ms':durationText(us);}
/** The name of the long-time population a result holds: p̄ at the horizon it was solved at (the
 * solver's echo). While no converged mean is here (pending, refused or unresolved), the horizon
 * being asked for. */
function meanSymbol(result=currentResult()):string{const mean=result?.mean;return `p̄(${horizonText(mean?.converged&&mean.horizonUs!==undefined?mean.horizonUs:dynamics().meanHorizonUs)})`;}
const populationLegend=element('span','population-scale');populationLegend.setAttribute('aria-label','布居色标');
populationLegend.append(element('span','scale-end','0'),element('span','scale-bar'),element('span','scale-end','100%'));
const populationTotals=element('span','population-data');populationTotals.id='population-data';
/** The coloured populations' estimated error when it exceeds the tolerance (or is unread): they are shown, marked. Its
 * place is always kept, allowing for two significant digits down to 0.1% (e.g. 0.11%), or 100%.
 * It is empty while there is nothing to mark. While the next answer is pending its last words stay,
 * dimmed, until the answer comes. Nothing beside it ever moves. */
const populationAccuracy=element('span','population-accuracy warning-ink widest-words'),populationAccuracyWords=element('span','population-accuracy-words');populationAccuracy.id='population-accuracy';
populationAccuracy.append(...[`⚠ 误差 00.0%`,`⚠ 误差 100%`,`⚠ 误差${UNREAD}`].map(words=>{const sizer=element('span','widest-sizer',words);sizer.setAttribute('aria-hidden','true');return sizer;}),populationAccuracyWords);
$('population-toolbar').append(populationKind,meanHorizon.root,populationAccuracy,populationLegend,populationTotals);
function populationToolbar():void{
  const snap=populationSnapshot(),p=snap.populations;
  meanHorizon.setCurrent(HORIZONS.find(([,us])=>us===dynamics().meanHorizonUs)![0]);
  const sum=(filter:(id:string)=>boolean)=>p?Object.entries(p).reduce((total,[id,value])=>total+(filter(id)?value:0),0):undefined;
  const f1=sum(id=>/^ground-1-/.test(id)),f2=sum(id=>/^ground-2-/.test(id)),pe=sum(id=>!id.startsWith('ground-'));
  // Each total in a slot as wide as 100.00%, so a total of another length moves nothing.
  const markup=`<span class="population-total">F=1 <b class="slot percent">${populationPercent(f1)}</b></span><span class="population-total">F=2 <b class="slot percent">${populationPercent(f2)}</b></span><span class="population-total">激发态 <b class="slot percent">${populationPercent(pe)}</b></span>`;
  if(populationTotals.innerHTML!==markup)populationTotals.innerHTML=markup;
  // Marked where p̄(T)'s error is above its tolerance, or unread (no number, never taken as within).
  const tolerance=p&&(snap.outside===true||snap.unread===true)?snap.tolerance:undefined,marked=tolerance!==undefined&&snap.outside===true,shown=tolerance!==undefined;
  const words=!shown?'':marked&&snap.error!=null?`⚠ 误差 ${errorPercent(snap.error)}`:`⚠ 误差${UNREAD}`;
  // The mean of these inputs not here yet (no result, or a mean placeholder) and due (not refused, not failed): the last
  // words stay, dimmed. An answer that is here -- populations or none -- says its own words (none: the place empty).
  const mean=currentResult()?.mean,pending=(!mean||mean.status==='not-requested')&&!solveRefusal(scene)&&!currentSolverError();
  populationAccuracy.classList.toggle('outdated',pending);
  if(pending)return;
  if(populationAccuracyWords.textContent!==words)populationAccuracyWords.textContent=words;
  populationAccuracy.title=!shown?'':`${snap.label} 的误差目标 ${errorPercent(tolerance)}`;
}

// ---------------------------------------------------------------- 布居演化
function renderDynamicsControls(a:Analysis):void{
  const d=dynamics();
  const states=allLevels(a);d.monitoredGroupIds??=[];
  if(!states.some(l=>l.id===d.initialStateId))d.initialStateId=initialId();d.monitoredStateIds=d.monitoredStateIds.filter(id=>states.some(l=>l.id===id));
  const key=JSON.stringify({states:states.map(l=>l.id),motion:motionOn()}),parent=$('dynamics-controls');
  if(key===controlsKey){
    refreshFields(dynamicsFields);fitDynamicsForms(parent);
    parent.querySelectorAll<HTMLButtonElement>('[data-monitor-group]').forEach(input=>setChecked(input,d.monitoredGroupIds!.includes(input.dataset.monitorGroup!)));
    parent.querySelectorAll<HTMLButtonElement>('[data-monitor]').forEach(input=>setChecked(input,d.monitoredStateIds.includes(input.dataset.monitor!)));
    const count=parent.querySelector('.monitor-count');if(count)count.textContent=`${populationDisplayIds(d,motionOn()).length} 条`;
    monitorAll.disabled=d.monitoredStateIds.length===states.length;monitorNone.disabled=populationDisplayIds(d,motionOn()).length===0;
    return;
  }
  controlsKey=key;const monitorsWereOpen=parent.querySelector<HTMLDetailsElement>('.monitor-controls')?.open??false;disposeTrees(parent);parent.replaceChildren();dynamicsFields.clear();
  // 时长 and 采样点数 with 开始计算 in the 时长 row, then the motion's settings: each form as wide as its labels, a number and
  // its unit column (narrow: each box the number's width), so the button stands right after the duration's unit.
  const time=form('dynamics-config narrow'),motion=form('dynamics-config narrow'),timeRow=element('div','dynamics-time');
  timeRow.append(time,evolveStart.root);parent.append(timeRow,motion);
  const after=()=>update();
  bindQuantity(dynamicsFields,time,'dynamics','dynamics',()=>({name:'duration',label:'时长',spin:true,inexact:true}),
    {read:()=>durationReading(d),write:(v,u)=>setDuration(d,v,u as DurationUnit),units:()=>unitChoices(DURATION_UNITS,'时间')},after,'dynamics:duration');
  bindField(dynamicsFields,time,'dynamics',()=>({name:'samples',label:'采样点数',kind:'integer',value:d.samples,minimum:2,maximum:MAXIMUM_SAMPLES,step:1}),v=>{const n=Number(v);if(!Number.isInteger(n))throw new Error('采样点数必须为整数');if(n<2||n>MAXIMUM_SAMPLES)throw new Error(`采样点数应为 2 至 ${MAXIMUM_SAMPLES}`);d.samples=n;},{after});
  // 运动 (on by default): the atom in the tweezer moving in 3D and its initial temperature, kept while off.
  bindField(dynamicsFields,motion,'motion',()=>({name:'motion',label:'运动',kind:'boolean',value:motionOn(),description:'关：原子静止于光镊焦点'}),
    v=>{dynamics().motion.enabled=v===true;},{after});
  if(motionOn()){
    const settings=()=>dynamics().motion;
    bindQuantity(dynamicsFields,motion,'motion','motion',()=>({name:'temperature',label:'初始温度',spin:true,inexact:true}),
      {read:()=>motionTemperatureReading(settings()),write:(v,u)=>setMotionTemperature(settings(),v,u as TemperatureUnit),units:()=>unitChoices(TEMPERATURE_UNITS,'温度')},after,'motion:temperature');
  }
  const monitors=element('details','monitor-controls');monitors.open=monitorsWereOpen;
  const summary=element('summary');summary.append(element('span','monitor-title','观察曲线'),element('span','monitor-count',`${populationDisplayIds(d,motionOn()).length} 条`),element('span','spacer'),monitorAll.root,monitorNone.root);
  monitors.append(summary);const list=element('div','monitor-tree');monitors.append(list);parent.append(monitors);
  monitorAll.disabled=d.monitoredStateIds.length===states.length;monitorNone.disabled=populationDisplayIds(d,motionOn()).length===0;
  // A derived curve: an F group's sum, or with motion 丢失.
  const curveBox=(id:string,label:string)=>{const box=checkBox(label,on=>{d.monitoredGroupIds=on?[...d.monitoredGroupIds!,id]:d.monitoredGroupIds!.filter(g=>g!==id);update();});box.dataset.monitorGroup=id;setChecked(box,d.monitoredGroupIds!.includes(id));return box;};
  const groupBox=(group:typeof POPULATION_GROUPS[number],label=group.label)=>curveBox(group.id,label);
  list.append(groupBox(POPULATION_GROUPS.find(g=>g.id==='F:excited')!),...motionOn()?[curveBox(LOSS_CURVE.id,LOSS_CURVE.label)]:[]);
  for(const branch of stateTree(states)){
    const section=element('details','monitor-manifold');section.open=branch.heading==='5S₁/₂';section.append(element('summary','',branch.heading));
    for(const F of branch.children??[]){const rowNode=element('div','monitor-f-row');const ids=F.leaves.map(l=>l.key),group=POPULATION_GROUPS.find(g=>g.members.length===ids.length&&g.members.every(id=>ids.includes(id)))!;rowNode.append(groupBox(group,`${F.heading} 合计`));const choices=element('div','checks monitor-list');
      for(const leaf of F.leaves){const box=checkBox(leaf.label,on=>{d.monitoredStateIds=on?[...d.monitoredStateIds,leaf.key]:d.monitoredStateIds.filter(id=>id!==leaf.key);update();});box.dataset.monitor=leaf.key;box.setAttribute('aria-label','观察 '+leaf.text);setChecked(box,d.monitoredStateIds.includes(leaf.key));choices.append(box);}
      rowNode.append(choices);section.append(rowNode);
    }list.append(section);
  }
  fitDynamicsForms(parent);
}
/** The settings forms' label columns and number columns (each form one unit width, every number box in it one width,
 * with a unit or without), measured at the window's scale now: a window that grows across a scale step widens its
 * labels' words. Each form its own: the motion's rows coming or going never move the duration's. */
function fitDynamicsForms(parent:HTMLElement):void{
  requestAnimationFrame(()=>{for(const settings of parent.querySelectorAll<HTMLElement>('.dynamics-config')){shareLabelColumn(settings);alignUnitPickers(settings,{numberColumn:true});}});
}
const monitorAll=command('全选',()=>{const d=dynamics();d.monitoredStateIds=allLevels().map(state=>state.id);update();},{role:'quiet'});monitorAll.root.id='monitor-all';
const monitorNone=command('清空',()=>{const d=dynamics();d.monitoredStateIds=[];d.monitoredGroupIds=[];update();},{role:'quiet'});monitorNone.root.id='monitor-none';
/** 动量分布 and 位置分布: the last time is always drawn; 对比时刻 adds one of the listed times before it. */
const distributionCompare=checkBox('对比时刻',on=>{motionCompare=on?0:undefined;update();});distributionCompare.id='distribution-compare';
const distributionTime=element('input');distributionTime.type='range';distributionTime.id='distribution-time';distributionTime.setAttribute('aria-label','对比的时刻');
distributionTime.oninput=()=>{motionCompare=Number(distributionTime.value);update();};
const distributionTimeValue=element('span','slot readout time');distributionTimeValue.id='distribution-time-value';
/** A result's distributions are along one of its axes at a time (an index into MOTION_AXES). */
let distributionAxis=0;
const distributionAxisControl=new Segmented(value=>{distributionAxis=Number(value);update();});
distributionAxisControl.setChoices(MOTION_AXES.map((axis,k)=>[String(k),axis]));
distributionAxisControl.root.id='distribution-axis';distributionAxisControl.root.setAttribute('aria-label','坐标轴');
/** 温度与 n̄ with a result's photons: their panel per time interval (the default) or cumulative, switched in the
 * toolbar above the plots; a display only (another reading of the same result is committed), no new solve. */
const photonModeControl=new Segmented(value=>{photonMode=value as PhotonMode;update();});
photonModeControl.setChoices([['interval','每段'],['cumulative','累计']]);
photonModeControl.root.id='photon-mode';photonModeControl.root.setAttribute('aria-label','光子数');
$('motion-toolbar').append(distributionAxisControl.root,distributionCompare,distributionTime,distributionTimeValue,photonModeControl.root);
/** The data plots: the plot engine's panels (plot-panels.ts), standing in the chart's place while a result with a time evolution is shown. */
const plots=new Plots();
/** A panel's plot kind is the scene's (`display.plots`), as what the 扫描 page shows is; one its data's shape gives is not written. */
plots.kindChosen=(panel,kind)=>{
  const {[panel]:_,...others}=scene.display?.plots??{},kept=kind===undefined?others:{...others,[panel]:kind},display=scene.display??={readouts:{}};
  if(Object.keys(kept).length)display.plots=kept;else delete display.plots;
};
/** The 扫描 page: the run its points are solved for, the plan with its commands, and the scan's panel -- one of its
 * Datasets over the plan's axes; the rest is the panel's own Setting. */
function renderScan():void{
  const d=dynamics(),time=durationReading(d),scan=scanSection.state,host=$('scan-chart');
  setText('scan-run',`${time.value} ${time.unit} · 运动 ${motionOn()?'开':'关'}`);$('scan-run').title='扫描每个点的演化；在「布居演化」页设定';
  scanSection.refresh();
  keepPlace($('scan-toolbar'),Boolean(scan?scan.motion:motionOn()));
  const scanData=scene.display?.scan??'temperature';scanDataControl.setCurrent(scanData);
  if(!scan){plotPlace('',host);return;}
  if(!plots.connected){plotPlace('<div class="empty-state error" role="alert">绘图引擎未连接</div>',host);return;}
  const data:ScanData=scan.motion?scanData:'populations';
  plotPlace(undefined,host);plots.show(undefined,[{id:SCAN_PANELS[data],signal:SCAN_SIGNALS[data],size:PLOT_SIZE,title:SCAN_TITLES[data]}],scene.display?.plots);
}
/** The names a plot shows for the population curves: the states', the F groups', 丢失's. */
function curveLabels(a?:Analysis):Record<string,string>{
  return {...Object.fromEntries([...allLevels(a).map(l=>[l.id,stateText(l)]),...POPULATION_GROUPS.map(g=>[g.id,g.label]),[LOSS_CURVE.id,LOSS_CURVE.label]]),...PLOT_LABELS};
}
/** 扫描 (scan-section.ts): the scan plan and the scan it runs, on the 扫描 page. A plan change redraws the fields' scan
 * badges where they stand (the page shown stays, as a field's Scan switch leaves the lab's page); the 扫描 page follows
 * its scan while it is the one shown. */
const scanSection=new ScanSection({scene:()=>scene,plots,curveLabels:()=>curveLabels(),
  planChanged:()=>{refreshFields(inspectorFields);refreshFields(dynamicsFields);},
  scanChanged:()=>{scanBusy=!!scanSection.state?.running;refreshStatus();if(view==='scan')renderScan();},
  // A scan and an evolution never run together: the evolution under way is stopped as 停止 stops it.
  starting:()=>{if(solverBusy&&running&&running.kind!=='mean')stopSolve(true);},
  report:words=>note(words,'warning')});
$('scan-controls').append(scanSection.root);
/** What a scan's panel shows (scan.ts SCAN_SIGNALS), each under its card's name: with motion the total temperature
 * (the start), the temperature or n̄ on each axis, the photons, or the end populations; without, the populations.
 * Names a file can hold: Save figure offers a panel's name as the file's, as the lab desktop does (v2 _panel_name). */
const SCAN_PANELS:Readonly<Record<ScanData,string>>={temperature:'Scan temperature',axes:'Scan temperature per axis',occupation:'Scan occupation',photons:'Scan photons',populations:'Scan populations'};
/** Each plot's title, in the picture above its axes: what it computes, in the plots' words (English, mathtext; the
 * user's, 2026-12-10: "要有图的title显示计算的东西是什么"). A scan's values are each point's at the end of its run. */
const SCAN_TITLES:Readonly<Record<ScanData,string>>={temperature:'Total temperature T at the end of the run',axes:'Temperature T per axis at the end of the run',
  occupation:'Mean vibrational quantum number $\\bar{n}$ per axis at the end of the run',photons:'Scattered photons per atom over the run',populations:'Populations at the end of the run'};
const PANEL_TITLES={populations:'Populations over time',temperature:'Temperature T per axis and total',photons:'Scattered photons per atom',
  occupation:'Mean vibrational quantum number $\\bar{n}$ per axis',momentum:'Velocity distribution',position:'Position distribution about the focus'} as const;
/** The choice is the scene's (`display.scan`, written only when it is not the total temperature); it may change
 * before a scan or after one: a scan solves each point whole, as a single solve, whatever is shown. */
const scanDataControl=new Segmented(value=>{
  const display=scene.display??={};if(value==='temperature')delete display.scan;else display.scan=value as Exclude<ScanData,'temperature'>;
  renderScan();
});
scanDataControl.setChoices([['temperature','总温度'],['axes','各轴温度'],['occupation','n̄'],['photons','光子数'],['populations','布居']]);
scanDataControl.root.id='scan-data';scanDataControl.root.setAttribute('aria-label','扫描结果');
$('scan-toolbar').append(scanDataControl.root);
/** The toolbar of the distributions drawn, listed at `listed`'s samples: the axis they are along,
 * and 对比时刻 when a time before the last is listed. */
function distributionToolbar(listed:Pick<Distributions,'samples'>|undefined,timesUs:readonly number[],photons=false):void{
  const earlier=listed?listed.samples.length-1:0;keepPlace($('motion-toolbar'),Boolean(listed||photons));
  distributionAxisControl.root.hidden=!listed;distributionAxisControl.setCurrent(String(distributionAxis));
  photonModeControl.root.hidden=!photons;photonModeControl.setCurrent(photonMode);
  distributionCompare.hidden=earlier<1;if(earlier<1){distributionTime.hidden=true;distributionTimeValue.hidden=true;return;}
  if(motionCompare!==undefined)motionCompare=Math.min(motionCompare,earlier-1);
  setChecked(distributionCompare,motionCompare!==undefined);
  distributionTime.hidden=motionCompare===undefined||earlier<2;distributionTimeValue.hidden=motionCompare===undefined;
  if(distributionTime.max!==String(earlier-1))distributionTime.max=String(earlier-1);if(distributionTime.value!==String(motionCompare??0))distributionTime.value=String(motionCompare??0);
  distributionTimeValue.textContent=motionCompare===undefined?'':durationText(timesUs[listed!.samples[motionCompare]!]!,dynamics().durationUnit);
}
/** The engine's size preset every plot is placed with (crates/zlc-plot layout.rs PANEL_PRESETS: rows x columns of its
 * grid): two rows high (the user, 2026-12-09), four columns wide -- the widest preset the result area holds (the
 * next, eight columns, is 1498 px in a result area of 1294 at a 1920 window). A panel's Setting changes its own. */
const PLOT_SIZE='2x4';
/** The words under a result place's plots (the dynamics page's caption), if it has any. */
const captionOf=(host:Element):HTMLElement|undefined=>host.nextElementSibling?.classList.contains('chart-caption')?host.nextElementSibling as HTMLElement:undefined;
/** Each result place's room while its plots were last seen there ready: its own height, and that of the words under
 * them (shown: their line, even an empty one, stands under the plots). */
const resultRoom=new WeakMap<Element,{chart:number;caption?:number}>();
function measureRoom(host:Element):void{
  if(plots.root.parentElement!==host||!plots.ready)return;
  const chart=host.getBoundingClientRect().height,caption=captionOf(host);
  if(chart>0)resultRoom.set(host,{chart,caption:caption?.getClientRects().length?caption.getBoundingClientRect().height:undefined});
}
const resultRoomWatch=new ResizeObserver(entries=>{
  for(const host of new Set(entries.map(entry=>entry.target.classList.contains('chart-caption')?entry.target.previousElementSibling!:entry.target)))measureRoom(host);
});
/** A place's room, one rule: until a result stands there ready -- words in its stead (not computed, computing,
 * refused, failed), or plots waiting for their size -- the place keeps the height it showed: the last result's room
 * there (its plots and the line of words under them), else the height it stood at when it began to wait (the
 * first result's words, or nothing). A result that stands ready takes its own height, whatever it is: the answer.
 * Nothing to stand there (no scan: `markup` empty) keeps none. `before`: the height shown before this change;
 * `placing`: the page is still placing the panels it shows (they are not ready whatever the last ones were). */
function keepRoom(host:HTMLElement,markup:string|undefined,before:number,placing=false):void{
  const caption=captionOf(host),room=resultRoom.get(host),plotted=markup===undefined&&plots.root.parentElement===host;
  const waiting=host.classList.contains('held'),ready=plotted&&plots.ready&&!placing;
  let chart:number|undefined,line:number|undefined,defer=false,veil:number|undefined;
  if(ready||markup===''){}
  // Plots waiting where a result stood: the words under them wait too, unseen in the room the last ones had.
  else if(room){chart=room.chart;line=room.caption;if(plotted)veil=room.caption;}
  else if(plotted){
    // No result shown here yet: the height it stood at, and its words come with the plots, not before.
    chart=waiting?parseFloat(host.style.minHeight)||0:before;
    defer=!!caption&&(caption.classList.contains('deferred')||!caption.getClientRects().length);
  }
  const keep=(node:HTMLElement,height:number|undefined)=>{const min=height===undefined?'':`${height}px`;
    node.classList.toggle('held',height!==undefined);if(node.style.minHeight!==min)node.style.minHeight=min;};
  keep(host,chart);
  if(caption){keep(caption,line);caption.classList.toggle('deferred',defer||plotted&&!ready&&!!room&&veil===undefined);
    caption.classList.toggle('pending',veil!==undefined);const height=veil===undefined?'':`${veil}px`;if(caption.style.height!==height)caption.style.height=height;}
  // Ready now: its room is what it shows (read at once; later changes of its size by the watch).
  if(ready)measureRoom(host);
}
/** The data plots' place on a page (`host`: the dynamics page's, or the scan page's): the plots (the one board of plot
 * panels, on the page shown) when `markup` is undefined, else words standing there. */
function plotPlace(markup?:string,host:HTMLElement=$('population-chart')):void{
  const caption=captionOf(host);resultRoomWatch.observe(host);if(caption)resultRoomWatch.observe(caption);
  const before=host.getBoundingClientRect().height;
  if(markup===undefined){if(plots.root.parentElement!==host)host.replaceChildren(plots.root);}
  else{if(plots.root.parentElement===host)plots.root.remove();if(host.innerHTML!==markup)host.innerHTML=markup;}
  // Kept now; the page's render goes on to place the panels it shows (plots.show) and fill the words under them,
  // all before the next paint: the room is decided again once it has (a microtask, before that paint).
  keepRoom(host,markup,before,markup===undefined);
  if(markup===undefined)queueMicrotask(()=>{if(plots.root.parentElement===host)keepRoom(host,undefined,before);});
}
// The plots ready or waiting again (new panels placed: another view, another page's): their place keeps its room
// until they stand ready, then takes their height.
plots.readyChanged=()=>{const host=plots.root.parentElement as HTMLElement|null;if(host)keepRoom(host,undefined,host.getBoundingClientRect().height);};
function renderDynamics(a:Analysis):void{
  const d=dynamics(),raw=currentResult();
  // The curves the operator chose in 观察曲线 (by default 丢失, F=1 and F=2: types.ts DEFAULT_MONITORED_GROUP_IDS).
  renderDynamicsControls(a);const ids=populationDisplayIds(d,motionOn()),result=raw?withPopulationGroups(raw,d.monitoredGroupIds??[]):undefined;
  const labels=Object.fromEntries([...allLevels(a).map(l=>[l.id,stateText(l)]),...POPULATION_GROUPS.map(g=>[g.id,g.label]),[LOSS_CURVE.id,LOSS_CURVE.label]]);
  const shown=motionOn()?motionView:'populations',refusal=solveRefusal(scene),evolved=!!result&&result.timesUs.length>1,motion=evolved?raw!.motion:undefined;
  const stopped=stoppedHere(),waiting=`<div class="empty-state">${currentSolverError()?'计算失败':stopped?'已停止':currentSolverBusy()?'计算中…':'未计算 · 按「开始计算」'}</div>`;
  motionViewControl.setChoices([['populations','布居'],...(motionOn()?[['temperature','温度与 n̄'],['momentum','动量分布'],['position','位置分布']] as const:[])]);
  motionViewControl.root.hidden=!motionOn();motionViewControl.setCurrent(shown);
  const distribution:DistributionKind|undefined=shown==='momentum'||shown==='position'?shown:undefined;
  const times=raw?.timesUs??[],photons=!refusal&&motion?photonData(times,motion,photonMode):undefined;
  distributionToolbar(!refusal&&motion&&distribution?distributions(motion,distribution,distributionAxis):undefined,times,shown==='temperature'&&!!photons);
  const caption=(markup:string)=>{if($('population-caption').innerHTML!==markup)$('population-caption').innerHTML=markup;};
  // Why is the status line's to say (ui-design.md §7): here only that there is no result.
  if(refusal){plotPlace('<div class="empty-state error">未计算</div>');caption('');return;}
  // Without a time evolution: the long-time populations where the result has them (the populations' view), else what is awaited.
  if(!evolved||(shown!=='populations'&&!motion)){
    plotPlace(shown==='populations'&&result?.mean.converged?`<div class="empty-state"><div><p>${esc(meanSymbol(raw))}</p><div class="form solver-readouts">${ids.map(id=>`<span class="field-label">${esc(labels[id]??id)}</span><span class="readout-edit">${populationValue(result.mean.populations?.[id]??0)}</span>`).join('')}</div></div></div>`:waiting);
    reservePopulations($('population-chart'));caption('');return;
  }
  if(!plots.connected){plotPlace('<div class="empty-state error" role="alert">绘图引擎未连接</div>');caption('');return;}
  // The result's Datasets, every one of them whatever the view; a distribution's are its last listed time and,
  // when asked, one listed before it (this axis's own listing: an axis lists the samples it has atoms held at).
  const listedOf=(kind:DistributionKind,axis:number):number[]=>{const last=distributions(motion!,kind,axis).samples.length-1;return [last,...(motionCompare===undefined||last<1?[]:[Math.min(motionCompare,last-1)])];};
  const datasets:PlotDataset[]=[populationData(times,result!.populations,ids,{...labels,...PLOT_LABELS}),...(motion?[temperatureData(times,motion),...(photons?[photons]:[]),occupationData(times,motion),
    ...(['momentum','position'] as const).flatMap(kind=>MOTION_AXES.map((_,axis)=>distributionData(times,motion,kind,axis,listedOf(kind,axis),d.durationUnit)))]:[])];
  const xUnit=timeAxisUnit(times,d.durationUnit),series=(id:string,signal:string,title:string):PlotPanel=>({id,signal,size:PLOT_SIZE,title,xUnit});
  const panels:PlotPanel[]=shown==='temperature'?[series('Temperature','atom/temperature',PANEL_TITLES.temperature),...(photons?[series('Photons','atom/photons',PANEL_TITLES.photons)]:[]),series('Occupation','atom/occupation',PANEL_TITLES.occupation)]
    :distribution?[{id:distribution==='momentum'?'Velocity':'Position',signal:distributionSignal(distribution,distributionAxis),size:PLOT_SIZE,title:PANEL_TITLES[distribution]}]:[series('Populations','atom/populations',PANEL_TITLES.populations)];
  plotPlace();plots.show(datasets,panels,scene.display?.plots);
  // Under the plots, in words: what each panel reads and, in #plot-accuracy, where the result is outside its validated
  // regime or short of its targets. The plots themselves carry no accuracy mark (the user, 2026-12-10: say it in words
  // elsewhere, never in the plot).
  const reference=motion?.classical.map(inside=>!inside),outside=reference?.some(Boolean)?`<span title="k_BT &lt; ${SEMICLASSICAL_REGIME}ħω：${esc(REFERENCE_WORDS)}">验证范围外</span>`:'';
  const note=(words:string,why=''):string=>words?`<span class="population-legend"${why?` title="${esc(why)}"`:''}>${words}</span>`:'';
  const accuracy=(...words:string[])=>`<span class="population-legend plot-accuracy" id="plot-accuracy">${words.filter(Boolean).join('；')}</span>`;
  if(shown==='temperature'){
    // What each plot's quantity is, in its name's tooltip (ui-design.md §7: no standing sentence).
    caption(note('T',`T = m·Var(v)/k_B（${TEMPERATURE_WINDOW}）`)+(photons?note('光子数',PHOTON_AVERAGE):'')+note('n̄',occupationWords(motion!))+accuracy(outside,temperatureUnread(motion).some(Boolean)?`T 误差${UNREAD}`:''));return;
  }
  if(distribution){
    const listing=distributions(motion!,distribution,distributionAxis),listed=listedOf(distribution,distributionAxis);
    // A listed time outside the validated regime is a reference only; T has no estimate with fewer than two atoms held: said, never a number.
    caption(listed.map(i=>{const sample=listing.samples[i]!,time=`t = ${durationText(times[sample]!,d.durationUnit)}${reference?.[sample]?'（验证范围外）':''}`,t=motion!.temperatureUK[distributionAxis]![sample]??null;
      return note(esc(distribution==='momentum'?`${time} · ${t===null?`T ${UNREAD}`:`T = ${formatNumber(t,{digits:4})} μK`}`:`${time} · rms ${lengthText(rootMeanSquare(listing,i))}`));}).join('')+accuracy());return;
  }
  // p̄(T) beside the populations' plot: the long-time populations of the curves drawn (the phase average at T, not an instant's).
  const mean=result!.mean.converged&&result!.mean.populations?result!.mean:undefined,symbol=meanSymbol(raw);
  const long=mean?`<div class="form solver-readouts" id="population-mean" aria-label="${esc(symbol)}" title="时刻 T 的相位平均布居，不是瞬时布居">${ids.map(id=>`<span class="field-label">${esc(labels[id]??id)}${id===singleInitialId()?'<span class="initial-tag">初态</span>':''}</span><span class="readout-edit">${populationValue(mean.populations![id]??NaN)}</span>`).join('')}</div>`+
    (mean.withinTolerance?'':note(mean.estimatedError===null?`${esc(symbol)} 误差${UNREAD}`:`${esc(symbol)} 误差超标，目标 ${esc(errorPercent(MEAN_TOLERANCE))}`)):'';
  const tolerance=resultTolerance(raw!),beyond=outsideRuns(sampleBeyond(raw!)).length>0&&!!sampleErrors(raw!),unread=sampleUnread(raw!).some(Boolean);
  caption(long+accuracy(outside,beyond?`误差 &gt; ${errorPercent(tolerance)}`:'',unread?`误差${UNREAD}`:''));reservePopulations($('population-caption'));
}
/** The long-time populations' readouts in `host` keep the room of the widest a population reads: their row is as wide
 * as they are, and a readout's width is never its text's (fluent.css .readout-edit). */
function reservePopulations(host:HTMLElement):void{for(const node of host.querySelectorAll<HTMLElement>('.solver-readouts .readout-edit'))reserveReadout(node,POPULATION_WIDEST);}
/** The 沿 B shortcut the selected light's direction is now wears the active face. */
function refreshDirectionStates():void{
  const current=selectedLight()??(selection.kind==='field'?scene.fields.find(f=>f.id===selection.id):undefined);if(!current)return;
  if(actualDirection.isConnected)refreshDirection(current);
  const target=shortcutField(scene.fields,current.direction);
  for(const {command:action,mode} of directionCommands){
    action.disabled=!target;action.title=target?`链接「${target.name}」`:'没有磁场';
    action.setActive(!!target&&sameDirection(current.direction,shortcutDirection(target,mode)));
  }
}

/** The levels chart's tag: what the shown shift includes -- B and the lasers shown -- and, when a
 * shown laser is too close to resonance for a static shift, that warning alone. */
function shiftTag(a:Analysis):{tag:string;warning:string}{
  const background=a.spectroscopy?.backgroundLaserIds??[],names=background.map(id=>lights(scene).find(l=>l.id===id)?.name??id);
  const tag=[...(a.fieldMagnitudeG>0?['B']:[]),...names].join(' + ')||'零场';
  if(a.spectroscopy?.status!=='unresolved')return {tag,warning:''};
  const close=background.map(id=>lights(scene).find(l=>l.id===id)).filter((l):l is Laser=>!!l&&mixingOf(l)?.tooClose===true).map(l=>l.name);
  return {tag,warning:`⚠ 光移未定义${close.length?`：${close.join('、')}`:''}`};
}
function renderScope(a:Analysis):void{
  try{scopeNotes=modelScope(scene,a);}catch(error){scopeNotes=[{laserIds:[],kind:'outside-resonance',text:message(error)}];}
  showScopeMark(scopeRegime);
}
/** The scope mark: the lasers outside the model's scope and where the result lies below the motion's validated
 * regime -- the model's range, not an error beyond its target. */
function showScopeMark(regime:string):void{
  scopeRegime=regime;const reasons=[...scopeNotes.map(note=>note.text),...(regime?[regime]:[])];
  keepPlace(scopeMark.root,reasons.length>0);scopeMark.title=reasons.join('\n');
}
/** 方向与偏振's legend: |B| and each field, every beam in its colour, the selected one marked; no
 * beam's parameters (its σ⁻/π/σ⁺ are the inspector's). Each number in a slot as wide as its longest value. */
function renderSpaceLegend(a:Analysis):void{
  const fields=scene.fields.filter(f=>f.enabled&&f.magnitudeG>0),zero=a.fieldMagnitudeG===0;
  // A reflection's swatch is dashed, as its beam is drawn.
  const swatch=(colour:string,thick=false,dashed=false)=>`<span class="legend-swatch${thick?' thick':''}${dashed?' dashed':''}" style="--swatch-ink:${colour}"></span>`;
  const isSelected=(kind:'field'|'laser',id:string)=>kind==='laser'&&selection.kind==='tweezer'?scene.tweezer.beam.id===id:selection.kind===kind&&selection.id===id;
  const items=[`<span class="legend-item total">${swatch('var(--field-ink)',true)}<span>${fields.length>1?'合成 B':'B'} <b class="slot field">${zero?'0 G':withUnit(a.fieldMagnitudeG,'G',{digits:4})}</b></span></span>`];
  if(fields.length>1)for(const f of fields)items.push(`<button class="quiet legend-item${isSelected('field',f.id)?' active':''}" data-field-id="${esc(f.id)}">${swatch('var(--field-ink)')}<span>${esc(f.name)} <b class="slot field">${withUnit(f.magnitudeG,'G',{digits:4})}</b></span></button>`);
  for(const l of lights(scene).filter(l=>l.enabled&&beamShown(l)))
    items.push(`<button class="quiet legend-item${isSelected('laser',l.id)?' active':''}" data-laser-id="${esc(l.id)}">${swatch(laserColour(scene,l.id),false,!!l.reflection)}<span>${esc(l.name)}</span></button>`);
  const markup=items.join('');if($('space-legend').innerHTML!==markup)$('space-legend').innerHTML=markup;
}
/** The 3D view (space3d.ts), made once -- at idle after startup, while its page is hidden, so that its WebGL context
 * and shaders are ready before the first visit -- and kept mounted in its page. */
function spaceRendererFor(a:Analysis):ReturnType<typeof renderSpace3D>{
  return spaceRenderer??=renderSpace3D(spaceMount,scene,a,spaceSelection(),{onViewChange:name=>{spaceView=name;spaceViews.setCurrent(name);},beamShown});
}
/** The window's selection as the 3D view shows it: the tweezer is its beam. */
function spaceSelection():SpaceSelection{
  return selection.kind==='field'||selection.kind==='laser'?{kind:selection.kind,id:selection.id}:selection.kind==='tweezer'?{kind:'laser',id:scene.tweezer.beam.id}:{kind:'none',id:''};
}
/** 方向与偏振's view and legend brought to the scene; the view draws them when it shows. */
function renderSpace(a:Analysis):void{
  const laser=activeLaser();
  spaceViews.setWithheld('k',!laser||!a.polarizations[laser.id]);
  spaceFailed(false);spaceRendererFor(a).update(scene,a,spaceSelection());
  renderSpaceLegend(a);
}
/** 方向与偏振 shown or left. TabWidget tells its owner before it shows the page, so the view is shown in a microtask:
 * still in the task of the switch, once the page is laid out and before the browser paints -- the first frame painted
 * is the finished picture. Left, the view draws nothing (its field animation stops). */
function showSpace(on:boolean):void{
  if(!on){spaceRenderer?.setShown(false);return;}
  if(analysisError)spaceFailed(true);else renderSpace(latestAnalysis);
  queueMicrotask(()=>{if(tabs.currentKey==='space')spaceRenderer?.setShown(true);});
}
/** Parameters that cannot be analysed: said in the 3D view's place, which keeps its size (the view stays mounted under
 * the words, unseen). */
function spaceFailed(on:boolean):void{$('space-chart').classList.toggle('failed',on);}
function showAnalysisError():void{
  const markup='<div class="empty-state error">参数无效</div>';
  if(view==='levels'){$('levels-chart').innerHTML=markup;$('selection-readout').hidden=true;$('population-toolbar').hidden=true;$('levels-details').replaceChildren();}
  else if(view==='dynamics'){plotPlace(markup);$('population-caption').replaceChildren();keepPlace($('motion-toolbar'),false);}
  else if(view==='space')spaceFailed(true);
  else plotPlace(markup,$('scan-chart'));
}

function renderResults(allowSolve=true):void{
  const focused=document.activeElement?.closest<HTMLElement>('[data-state],[data-laser-id],[data-transition]'),levelsChart$=$('levels-chart'),levelsDetails=$('levels-details');
  const focusHost=focused&&(levelsChart$.contains(focused)?levelsChart$:levelsDetails.contains(focused)?levelsDetails:undefined),focusAttribute=focused&&['data-state','data-laser-id','data-transition'].find(attr=>focused.hasAttribute(attr)),focusValue=focusAttribute?focused?.getAttribute(focusAttribute):undefined;
  if(tabs.currentKey!==view)tabs.setCurrent(view);
  invalidateObsoletePopulation();
  let a:Analysis;
  try{a=cachedAnalysis();latestAnalysis=a;analysisError='';stateLabels=keepLabels(stateLabels,id=>allLevels(a).some(state=>state.id===id)||!!scene.references.some(ref=>ref.id===id));}
  catch(error){analysisError=message(error);console.error(error);showAnalysisError();setText('summary','—');refreshStatus();return;}
  refreshDirectionStates();refreshFields(inspectorFields);renderScope(a);
  const laser=activeLaser(view==='levels'?spectral:undefined);
  manifoldFocus.setCurrent(spectral);root.dataset.view=view;
  if($('polarization-bars'))$('polarization-bars').innerHTML=polarizationBars(a,selectedLight()??laser);
  {const l=selectedLight();if(l&&mixingWarning.isConnected)refreshMixing(l);}
  const field=withUnit(a.fieldMagnitudeG,'G',{digits:4});
  // The header's summary: the field's magnitude last, so a value of another length moves nothing.
  const summary=(...parts:string[])=>setText('summary',parts.join(' · ')),fieldPart=`B ${field}`;
  if(view==='levels'){
    $('selection-readout').hidden=false;$('population-toolbar').hidden=false;
    populationToolbar();
    const initial=referenceStateId(laser),transitions=(a.spectroscopy?.status==='unresolved'?[]:[...incidentTransitions(a,initial,laser?.id,'D1'),...incidentTransitions(a,initial,laser?.id,'D2')]).sort((x,y)=>y.strength*y.weight-x.strength*x.weight),snapshot=populationSnapshot();
    const clockGap=a.spectroscopy?.status==='unresolved'?NaN:(a.ground.find(state=>state.id==='ground-2-0')!.energyMHz-a.ground.find(state=>state.id==='ground-1-0')!.energyMHz);
    summary(`钟跃迁 ${Number.isFinite(clockGap)?withUnit(clockGap/1000,'GHz',{places:6}):'未定义'}`,fieldPart);
    const {tag,warning}=shiftTag(a);setText('shift-tag',tag);$('shift-tag').title='能级图计入的外场';setText('shift-warning',warning);$('shift-warning').hidden=!warning;$('shift-warning').title=warning?'离共振太近，没有静态光移':'';
    renderSelection(a,laser);
    levelsChart$.innerHTML=levelsChart(scene,a,laser,{line:spectral,labelled:labelled(stateLabels),initialId:singleInitialId(),populations:snapshot.populations,meanPopulations:meanPopulationsInView(a),populationLabel:snapshot.label,viewportWidth:levelsChart$.clientWidth,hidden:hiddenGroups});
    // The cards' hover words say their populations (and an estimated error outside the tolerance) from the start.
    paintLevelPopulations(snapshot);
    const table=transitionTable(transitions);
    renderDetails('levels-details',`<details class="transition-disclosure"><summary>跃迁矩元 <span>${laser?esc(laser.name):spectral}</span></summary><div class="transition-slot"></div></details>`);
    const slot=$('levels-details').querySelector('.transition-slot');if(slot&&transitionTable$.root.parentElement!==slot)slot.replaceChildren(transitionTable$.root);
    transitionRows=table.rows;transitionTable$.titles({frequency:table.heading});transitionTable$.setRows(transitionRows,null);
  }else if(view==='dynamics'){summary(fieldPart);renderDynamics(a);}
  else if(view==='scan'){summary(fieldPart);renderScan();}
  else{summary(fieldPart);renderSpace(a);}
  renderResultDetails();
  paintStateBadges();renderCount++;renderedPopulationKey=shownKey();root.dataset.populationFresh=String(!!currentResult());refreshStatus();root.dataset.renderCount=String(renderCount);root.dataset.energyRenderedAt=String(performance.now());
  if(focusHost&&focusAttribute&&focusValue)focusHost.querySelector<HTMLElement>(`[${focusAttribute}="${CSS.escape(focusValue)}"]`)?.focus({preventScroll:true});
  if(allowSolve&&showsResult())requestSolve();
}

// ---------------------------------------------------------------- the scene as a document
function replaceScene(next:Scene,text:string):void{
  unitDrafts.clear();fieldProblems.clear();solver.cancel();solverRevision++;clearTimeout(solverTimer);lastCheckpoint=undefined;course=undefined;requestedKey='';requestedKind=undefined;running=undefined;stoppedKey='';solverError='';solverBusy=false;solverQueued=false;controlsKey='';trajectories.clear();means.clear();
  disposeTrees($('levels-details'));$('levels-details').replaceChildren();$('selection-readout').dataset.selectionKey='';
  normalizeScene(next);scene=next;scanSection.reset();hiddenGroups.clear();showGroupEyes();stateLabels=keepLabels(stateLabels,id=>!id.startsWith('reference-')||!!scene.references.some(r=>r.id===id));
  selection=firstObject(scene);
  renderInitial();renderObjects();renderInspector();markBaseline();update();note(text);
}
/** What a scene opens with selected: its first laser, else its first field. */
function firstObject(s:Scene):Selection{return s.lasers[0]?{kind:'laser',id:s.lasers[0].id}:s.fields[0]?{kind:'field',id:s.fields[0].id}:{kind:'none',id:''};}
/** Replacing a scene that holds edits asks first; nothing else keeps them. */
async function confirmReplace(action:string):Promise<boolean>{
  if(!sceneEdited())return true;
  return confirm('替换当前场景',`「${scene.name}」有未导出的修改，${action}后无法恢复。`,{confirmText:'替换',cancelText:'取消',kind:'warning'});
}
function showExamples():void{
  new Menu(EXAMPLES.map(example=>({label:example.label,action:()=>void loadExample(example.key)}))).openBelow(examplesCommand.root);
}
/** 新建: an empty scene (types.ts newScene), after the same confirmation as an example or an import. */
async function startNewScene():Promise<void>{
  if(!await confirmReplace('新建'))return;
  spectral='D2';replaceScene(newScene(),'已新建空白场景');
}
async function loadExample(key:string):Promise<void>{
  if(!await confirmReplace('加载示例'))return;
  // Every example is on D2 and opens on the dynamics page.
  const example=exampleScene(key);view='dynamics';spectral='D2';replaceScene(example,`已加载「${example.name}」`);
}
/** A JSON document the page exports (the scene, the solver's failure records), written by the program where the
 * operator chooses in its Save dialog, `title` its caption: it offers `name` in the program's folder and asks before it
 * replaces a file (desktop-native/src/files.rs `save_json`). The file written is said, a cancelled dialog says nothing,
 * what failed is said; true once written. Without the program's window nothing can be saved, and that is said. */
async function saveJson(title:string,name:string,text:string):Promise<boolean>{
  if(!plots.connected){note(`未连接程序窗口，无法${title}`,'error');return false;}
  try{
    const written=(await plots.ask({action:'save_json',title,name,text}) as {path?:string}|null)?.path;
    if(!written)return false;
    note(`已导出 ${written.split(/[\\/]/).pop()}`);return true;
  }catch(error){note(message(error),'error');return false;}
}
/** 导出…: the scene, saved as the operator chooses (`saveJson`); once written it is what later edits are compared with. */
async function exportScene():Promise<void>{
  const name=`${scene.name.replace(/[\\/:*?"<>|]/g,'_').slice(0,100)||'rb87-scene'}.json`,exported=editKey();
  if(await saveJson('导出场景',name,JSON.stringify(scene,null,2)))baseline=exported;
}
$<HTMLInputElement>('file-input').onchange=async event=>{
  const input=event.target as HTMLInputElement,file=input.files?.[0];if(!file)return;
  try{if(file.size>100_000)throw new Error('场景文件应小于 100 KB');const next=validateScene(JSON.parse(await file.text()));if(await confirmReplace('导入'))replaceScene(next,`已导入「${next.name}」`);}
  catch(error){note(`无法导入：${error instanceof Error?error.message:'场景无效'}`,'error');}
  finally{input.value='';}
};
/** A name edited in place (fluent inline_name.ts): the scene's, 1 to 100 characters. */
function renameScene(name:string):string|void{
  if(!name||name.length>100){const problem='名称应为 1 至 100 个字符';note(problem,'warning');return problem;}
  scene.name=name;renderObjects();refreshStatus();
}
function selectedObject():{name:string}|undefined{const lists={field:scene.fields,laser:scene.lasers,tweezer:[scene.tweezer.beam],reference:scene.referenceFrequencies,level:scene.references};return selection.kind==='none'?undefined:(lists[selection.kind] as {id:string;name:string}[]).find(o=>o.id===selection.id);}
/** The selected object's name, 1 to 64 characters. */
function renameSelected(name:string):string|void{
  const object=selectedObject();if(!object)return;
  if(!name||name.length>64){const problem='名称应为 1 至 64 个字符';note(problem,'warning');return problem;}
  object.name=name;renderObjects();update();
}

// ---------------------------------------------------------------- layout: CSS decides, the page asks it
function layoutMode():'wide'|'rail'|'narrow'{const mode=getComputedStyle(document.documentElement).getPropertyValue('--atom-layout').trim();return mode==='rail'||mode==='narrow'?mode:'wide';}
function syncLayout():void{
  const mode=layoutMode();
  if(mode!=='narrow')root.classList.remove('inspector-open');
  if(mode==='wide')root.classList.remove('scene-open');
  const compact=mode==='wide'?root.classList.contains('scene-collapsed'):!root.classList.contains('scene-open');
  root.classList.toggle('scene-compact',compact);toggleScene.root.classList.toggle('open',!compact);
  for(const list of workspace.querySelectorAll('.scene-list'))list.classList.toggle('compact',compact);
  toggleScene.root.setAttribute('aria-expanded',String(!compact));toggleScene.title=compact?'展开场景':'收起场景';toggleScene.root.setAttribute('aria-label',compact?'展开场景':'收起场景');
  inspectorToggle.setActive(root.classList.contains('inspector-open'));inspectorToggle.root.setAttribute('aria-expanded',String(root.classList.contains('inspector-open')));
}
function toggleScenePanel(open?:boolean):void{
  if(layoutMode()==='wide')root.classList.toggle('scene-collapsed',open===undefined?!root.classList.contains('scene-collapsed'):!open);
  else root.classList.toggle('scene-open',open??!root.classList.contains('scene-open'));
  syncLayout();
}
function toggleInspector():void{root.classList.toggle('inspector-open');syncLayout();}

// ---------------------------------------------------------------- events
root.addEventListener('atom-select-laser',event=>{const id=(event as CustomEvent<{id:string}>).detail?.id;if(id)pickLight(id);});root.addEventListener('atom-select-field',event=>{const id=(event as CustomEvent<{id:string}>).detail?.id;if(scene.fields.some(f=>f.id===id))pick({kind:'field',id});});
root.addEventListener('atom-select-none',()=>clearSelection());
/** Empty space: the levels chart's background, and the scene list where no object or control is. */
function emptySpace(target:Element):boolean{
  if(target.closest('#levels-chart'))return !target.closest('[data-state],[data-laser-id],[data-transition]');
  return !!target.closest('.scene-panel')&&!target.closest('.scene-object,button,select,input,label,a,.state-selector,[role=button]');
}
root.addEventListener('click',event=>{
  const target=event.target as Element;
  if(target.closest('[data-export-solver-failures]')){void saveJson('导出失败记录','rb87-solver-failures.json',JSON.stringify(failureRecords,null,2));return;}
  if(root.classList.contains('scene-open')&&!target.closest('.scene-panel')){root.classList.remove('scene-open');syncLayout();}
  const badge=target.closest<HTMLElement>('[data-clear-label]');if(badge){applyLabels(withLabel(stateLabels,badge.dataset.clearLabel as LabelSlot,undefined));return;}
  const beam=target.closest<HTMLElement>('[data-laser-id]');if(beam){pickLight(beam.dataset.laserId!);return;}
  const fieldItem=target.closest<HTMLElement>('[data-field-id]');if(fieldItem){pick({kind:'field',id:fieldItem.dataset.fieldId!});return;}
  const state=target.closest<HTMLElement>('[data-state]');if(state){selectState(state.dataset.state!);return;}
  const tr=target.closest<HTMLElement>('[data-transition]');if(tr){const t=latestAnalysis.transitions.find(t=>t.id===tr.dataset.transition);if(t){const endpoints=transitionEndpoints(t,referenceStateId(lights(scene).find(l=>l.id===t.laserId)));if(endpoints)applyLabels({first:endpoints.fromId,second:endpoints.toId});}return;}
  if(emptySpace(target))clearSelection();
});
root.addEventListener('keydown',event=>{
  // Escape closes only the topmost overlay; an edit's own Escape (v3 Field) never reaches here.
  if(event.key==='Escape'&&!event.defaultPrevented&&!document.querySelector('dialog[open]')){
    if(root.classList.contains('inspector-open')){root.classList.remove('inspector-open');syncLayout();inspectorToggle.root.focus();event.preventDefault();return;}
    if(root.classList.contains('scene-open')){root.classList.remove('scene-open');syncLayout();toggleScene.root.focus();event.preventDefault();return;}
  }
  if(event.key!=='Enter'&&event.key!==' ')return;
  const el=(event.target as Element).closest<HTMLElement>('g[data-state],g[data-laser-id],[data-clear-label]');if(el){event.preventDefault();el.dispatchEvent(new MouseEvent('click',{bubbles:true}));}

});
window.addEventListener('pagehide',()=>cancelObsoleteSolve());
window.addEventListener('pageshow',event=>{if(event.persisted)renderResults();});
window.addEventListener('resize',syncLayout);
let chartWidth=0,resizeFrame=0;new ResizeObserver(entries=>{const width=Math.round(entries[0]?.contentRect.width??0);if(width!==chartWidth){chartWidth=width;cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{if(latestAnalysis&&(view==='levels'||view==='dynamics'))renderResults(false);});}}).observe(tabs.stack);

// ---------------------------------------------------------------- start
normalizeScene(scene);markBaseline();
syncLayout();latestAnalysis=analyze(scene);renderInitial();renderObjects();renderInspector();renderResults();
// The 3D view prepared at idle while its page is hidden: even the first visit draws at once.
requestIdleCallback(()=>spaceRendererFor(latestAnalysis));
