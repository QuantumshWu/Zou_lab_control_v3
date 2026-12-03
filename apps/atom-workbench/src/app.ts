// Atom Workbench: one v3 window -- the shared title bar, one header card, one
// status strip, the scene list, a tab widget of the three analysis pages and
// 详情, and the inspector of the selected field or laser.
import {Field,alignUnitPickers,form,row as fieldRow,sectionTitle,shareLabelColumn,type FieldSpec} from '../../desktop/ui/src/fluent/form.js';
import {Dialog,confirm} from '../../desktop/ui/src/fluent/dialog.js';
import {command,type Command} from '../../desktop/ui/src/fluent/button.js';
import {element,keepPlace,reconcileChildren,setElided,setTitle,type Value} from '../../desktop/ui/src/fluent/dom.js';
import {ComboBox} from '../../desktop/ui/src/fluent/combo.js';
import {TreeCombo,type TreeGroup} from '../../desktop/ui/src/fluent/tree_combo.js';
import {StatusStrip,type StatusWord} from '../../desktop/ui/src/fluent/status.js';
import {TabWidget} from '../../desktop/ui/src/fluent/tabs.js';
import {Menu} from '../../desktop/ui/src/fluent/menu.js';
import {setMiddle} from '../../desktop/ui/src/fluent/elide.js';
import {drawBadges} from '../../desktop/ui/src/pulse/widgets.js';
import {Segmented,setChecked,switchButton,checkBox} from '../../desktop/ui/src/fluent/toggles.js';
import {TableView} from '../../desktop/ui/src/fluent/table.js';
import {clickState,keepLabels,labelled,swapLabels,withLabel,type LabelSlot,type StateLabels} from './transition-choice.js';
import {offsetReading,photonFrequencyMHz,setReferenceOffset} from './reference-energy.js';
import {typedDigits,type Reading} from './unit-input.js';
import {frequencyBaseTree,stateTree} from './choice-trees.js';
import {alignLevelReadouts} from './readout-alignment.js';
import {expressionBase,followers,frequencyValue,frequencyValueLabel,naturalDetuningUnit,objectAnchor,objectKey,objectOf,releaseFollowers,setFrequencyBase,setFrequencyValue,type DefinedFrequency} from './laser-frequency.js';
import {FREQUENCY_UNITS,WAVELENGTH_UNITS,anchorValue,baseKey,difference,gap,inUnit,isDetuningUnit,laserValue,parseBase,photon,readingHeading,readoutText,stateValue,zeroFieldStateValue,type FrequencyValue} from './frequency-value.js';
import {FrequencyReadout,ReadoutPreferences,type ReadoutPreference} from './frequency-controls.js';
import {analyze,dipoleBetweenStates,drivingLasers,resolveSceneFrequencies,setPolarizationPreset,type PolarizationPreset} from './physics.js';
import {AXIS_NAMES,axisWords,directionAxis,linkableFields,linkedTo,referenceAxis,releaseLinks,sameDirection,shortcutDirection,shortcutField,type DirectionShortcut} from './direction.js';
import {DEFAULT_NUMERICAL_APERTURE,INTENSITY_UNITS,POWER_UNITS,WAIST_UNITS,intensityReading,normalizeLaserIntensity,powerReading,setLaserIntensityMode,setLaserNumericalAperture,waistReading,writeLaserIntensity,writeLaserPower,writeLaserWaist} from './laser-intensity.js';
import {meanInputsKey,trajectoryInputsKey} from './dynamics-cache-key.js';
import {CurrentResults} from './current-results.js';
import {covers,delivers,horizonRecords,keptCheckpoint,plannedSolve,solveOptions,type SolveInputs,type SolveKind} from './solve-plan.js';
import {CourseStrip,addMark,clockChangesInMs,courseMark,courseView,currentStep,type Course} from './solve-progress.js';
import {STATIC_MIXING_LIMIT,displayMixing,modelScope,spectroscopyAnalysis,spectroscopyCoupling,projectSpectroscopyPopulations} from './spectroscopy.js';
import type {ScopeNote} from './spectroscopy.js';
import {newLaser,MAXIMUM_LASERS,MAXIMUM_SAMPLES,POPULATION_TOLERANCE} from './types.js';
import {addReflection,detachReflection,reflectionOf,sourceOf} from './reflection.js';
import type {Analysis,AxisName,Direction,DynamicsSettings,DetuningUnit,FrequencyDisplayUnit,InitialStateSpec,IntensityMode,IntensityUnit,MagneticField,MotionDevice,PowerUnit,ReferenceAxis,ReferenceFrequency,ReferenceLevel,Laser,Level,Scene,SpectralLine,TemperatureUnit,Transition,WaistUnit} from './types.js';
import type {ApproximationLedger,Distributions,DynamicsResult,SolveStage} from './solver-types.js';
import {SEMICLASSICAL_REGIME} from './solver-types.js';
import {MOTION_AXES,motionRefusal,motionRequest,motionTemperatureReading,setMotionTemperature} from './motion.js';
import {AXIS_INKS,MOTION_INKS,TOTAL_INK,TOTAL_WIDTH,bindDistribution,bindSeries,distributionChart,distributions,lengthText,motionSeries,rootMeanSquare,seriesChart,velocitySeries} from './motion-chart.js';
import {keepTweezer,setTweezer,tweezerOf,tweezerRefusal} from './tweezer.js';
import {DynamicsClient,type SolverFailureRecord} from './solver-client.js';
import {startupScene,validateScene} from './scene-file.js';
import {incidentTransitions,laserEmits,laserReferenceStateId,setLaserReferenceState,transitionEndpoints} from './transition-view.js';
import {escapeHtml as esc,levelsChart,number,populationChart,bindPopulationChart,populationColor,populationValue,populationSamplingInfo} from './charts.js';
import {REFERENCE_WORDS} from './population-chart.js';
import {math} from './math.js';
import {renderSpace3D,type SpaceSelection,type SpaceViewName} from './space3d.js';
import {laserColour} from './identity.js';
import {LOSS_CURVE,POPULATION_GROUPS,recommendedCurves,populationDisplayIds,withPopulationGroups} from './population-selection.js';
import {durationReading,setDuration,durationText,timeDisplayUnit,DURATION_UNITS} from './duration.js';
import type {DurationUnit} from './types.js';
import {patchLevelPopulations} from './level-population-dom.js';
import {idMappingError} from './population-basis.js';
import {installWindowChrome} from './window-chrome.js';
import {formatElapsed,formatNumber,hyperfineLabel,idLabel,labelStateIds,remainingWords,signedInteger,stateLabel,subscript,withUnit} from './format.js';
import {solverText} from './solver-words.js';
import {WITHIN_BY_EVIDENCE,approximationTotal,errorPercent,exceedsNote,ledgerRows,outsideRuns,partialSentence,partialShort,resultTolerance,sampleBeyond,sampleErrors,withinSentence} from './accuracy.js';
import {definitionNotes,modelNotes} from './model-notes.js';
import {InlineName} from './inline-name.js';
import {EXAMPLES,exampleScene} from './examples.js';
import {DEFAULT_TEMPERATURE_K,INITIAL_KINDS,UNPOLARIZED,initialSpec,initialSummary,setInitialSpec,setTemperature,startingSpec,type InitialKind,type UnpolarizedManifold} from './initial-state.js';
import {TEMPERATURE_UNITS,temperatureReading} from './temperature.js';

installWindowChrome();

type View='levels'|'dynamics'|'space'|'details';
/** The page whose populations the solver serves: 详情 reads the last of the two shown. */
type ResultView='levels'|'dynamics';
type Selection={kind:'field'|'laser'|'reference'|'level'|'none';id:string};
type ObjectKind=Exclude<Selection['kind'],'none'>;
const APP_TITLE='Rb87 实验工作台';
const STORAGE='rb87-workbench-demo-v4',root=document.querySelector<HTMLDivElement>('#app')!;
let scene=startupScene((()=>{try{return localStorage;}catch{return undefined;}})(),STORAGE),view:View='levels',resultView:ResultView='levels',spectral:SpectralLine='D2',selection:Selection=firstObject(scene);
let populationMode:'mean'|'time'='mean',populationTimeIndex=-1,populationScale:'linear'|'log'='linear';let unbindPopulation:(()=>void)|undefined;
/** 布居演化 with motion: what its chart shows, and the listed time (an index into the shown
 * distribution's samples) a distribution is compared at, if any. */
type MotionView='populations'|'temperature'|'velocity'|'momentum'|'position';
let motionView:MotionView='populations',motionCompare:number|undefined;
let spaceRenderer:ReturnType<typeof renderSpace3D>|undefined;const spaceMount=document.createElement('div');spaceMount.className='retained-space-view';
let stateLabels:StateLabels={},dirty=false,renderCount=0;
let latestAnalysis:Analysis,analysisError='',solverError='',solverBusy=false,solverQueued=false,solverRevision=0,requestedKey='',solverTimer=0,solverWallMs=0,controlsKey='',renderedPopulationKey='';
/** The last request's kind (its key is requestedKey), the one running and its inputs, and the request 停止 ended. */
let requestedKind:SolveKind|undefined,running:(SolveInputs&{kind:SolveKind})|undefined,stoppedKey='';
let notice:{text:string;word:StatusWord;until:number}|undefined;
let failureRecords:SolverFailureRecord[]=[];
try{const saved=JSON.parse(localStorage.getItem(`${STORAGE}-solver-failures`)??'[]');if(Array.isArray(saved))failureRecords=saved.slice(-5);}catch{}
function rememberSolverFailure(record:SolverFailureRecord):void{failureRecords=[...failureRecords.slice(-4),record];try{localStorage.setItem(`${STORAGE}-solver-failures`,JSON.stringify(failureRecords));}catch{}}
const solver=new DynamicsClient({debounceMs:0,onFailure:rememberSolverFailure}),analysisCache=new Map<string,Analysis>();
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
root.innerHTML=`<div class="workbench">
<div class="workspace">
<aside class="card scene-panel" aria-label="实验场景">
 <div class="title-row panel-heading"><span class="heading">实验场景</span><span class="spacer"></span><span id="toggle-scene-slot"></span></div>
 <div class="title-row object-heading"><span class="heading">磁场</span><span class="object-count" id="field-count"></span><span class="spacer"></span><span id="add-field-slot"></span></div>
 <div id="field-list" class="scene-list"></div>
 <div class="title-row object-heading"><span class="heading">激光</span><span class="object-count" id="laser-count"></span><span class="spacer"></span><span id="add-laser-slot"></span></div>
 <div id="laser-list" class="scene-list"></div>
 <div class="title-row object-heading"><span class="heading">参考</span><span class="object-count" id="reference-count"></span><span class="spacer"></span><span id="add-reference-slot"></span></div>
 <div id="reference-list" class="scene-list"></div>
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
const sceneName=new InlineName(name=>renameScene(name),'场景名称','heading document-name');sceneName.root.id='scene-name';
const identity=element('div','identity');identity.append(sceneName.root);
const summaryLine=element('span','summary');summaryLine.id='summary';
const examplesCommand=command('示例…',()=>showExamples());examplesCommand.root.id='examples-button';
const importCommand=command('导入…',()=>$<HTMLInputElement>('file-input').click());importCommand.root.id='import-button';
const exportCommand=command('导出…',()=>exportScene());exportCommand.root.id='export-button';
const inspectorToggle=command('参数',()=>toggleInspector(),{role:'quiet'});inspectorToggle.root.classList.add('inspector-toggle');inspectorToggle.root.setAttribute('aria-controls','inspector-controls');
header.append(identity,summaryLine,inspectorToggle.root,examplesCommand.root,importCommand.root,exportCommand.root);

// The status strip: the solver's state, Stop while a solve runs (v3 FluentStatusStrip).
const strip=new StatusStrip({action:['停止',()=>stopSolve()]});strip.root.id='status';strip.text.id='status-text';
const detailsCommand=command('详情',()=>showView('details'),{role:'quiet'});detailsCommand.hidden=true;
strip.trailing.prepend(detailsCommand.root);
// 超出模型范围: under the status line on every page, while a laser's effect is outside the model.
const scopeLine=element('div','model-scope');scopeLine.id='model-scope';scopeLine.setAttribute('role','note');scopeLine.hidden=true;
// Under the status line while a motion solve runs: its course, step by step (solve-progress.ts).
const courseStrip=new CourseStrip();courseStrip.root.id='solve-progress';
// One band under the status line, always there and one height (ui-design.md §6.19, §6.21): a running motion solve's
// course, else the model-scope notes, else nothing -- a solve starting or ending, or notes coming and going, never
// moves the workspace under it.
const statusBand=element('div','status-band');statusBand.append(courseStrip.root,scopeLine);
workbench.prepend(header,strip.root,statusBand);

// The three analysis pages and 详情 (v3 FluentTabWidget); each page's own controls on its title
// row. The analysis pages hold data only; what it means is on 详情.
const tabs=new TabWidget();tabs.root.classList.add('main-tabs');
const page=(key:View,markup:string)=>{const node=element('div',`atom-page ${key}-page`);node.innerHTML=markup;return node;};
const levelsPage=page('levels',`<div class="title-row page-title"><span class="shift-tag" id="shift-tag"></span><span class="shift-warning" id="shift-warning"></span><span class="spacer"></span><span id="levels-commands"></span></div>
<div class="population-toolbar" id="population-toolbar"></div><div class="chart-surface" id="levels-chart"></div>
<div id="selection-readout" class="state-selection-panel"></div><section class="details-card" id="levels-details"></section>`);
const dynamicsPage=page('dynamics',`<div class="title-row page-title"><span class="summary" id="dynamics-beams"></span><span id="dynamics-commands"></span></div>
<div id="dynamics-controls" class="dynamics-controls"></div><div class="population-toolbar" id="motion-toolbar" hidden></div><div class="chart-surface" id="population-chart"></div><div class="chart-caption" id="population-caption"></div>`);
const spacePage=page('space',`<div class="title-row page-title space-title"><span id="space-commands"></span></div><div class="chart-surface space-surface" id="space-chart"></div><div class="space-legend" id="space-legend"></div>`);
const detailsPage=page('details',`<div class="details-notes model-notes"><div id="details-current"></div><div id="details-static"></div></div>`);
tabs.addPermanent('levels','能级与跃迁',levelsPage);tabs.addPermanent('dynamics','布居演化',dynamicsPage);tabs.addPermanent('space','方向与偏振',spacePage);tabs.addPermanent('details','详情',detailsPage);
// TabWidget sizes a label by a canvas measure of its words; for CJK the canvas falls back to a
// narrower face than the page does, so the labels keep their own width and nothing is cut.
(['levels','dynamics','space','details'] as const).forEach((key,i)=>{const tab=tabs.strip.children[i] as HTMLElement|undefined;if(!tab)return;tab.dataset.view=key;tab.querySelector<HTMLElement>('.tab-label')?.style.removeProperty('width');});
tabs.setCurrent(view);
tabs.onChange=key=>{if(view!==key)showView(key as View);};
function showView(next:View):void{view=next;if(next==='levels'||next==='dynamics')resultView=next;update();}
workspace.querySelector('.scene-panel')!.after(tabs.root);

// Per-page commands.
const manifoldFocus=new Segmented(value=>{spectral=value as SpectralLine;manifoldFocus.setCurrent(spectral);renderResults(false);});
manifoldFocus.setChoices([['D2','D2 · 5P₃/₂'],['D1','D1 · 5P₁/₂']]);manifoldFocus.setCurrent(spectral);manifoldFocus.root.id='line-tabs';manifoldFocus.root.setAttribute('aria-label','能级关注流形');
$('levels-commands').replaceWith(manifoldFocus.root);
const populationScaleControl=new Segmented(value=>{populationScale=value as 'linear'|'log';populationScaleControl.setCurrent(populationScale);update();});
populationScaleControl.setChoices([['linear','线性'],['log','对数']]);populationScaleControl.setCurrent(populationScale);populationScaleControl.root.setAttribute('aria-label','布居坐标');
// With motion the chart shows the populations (with 丢失), the temperature and n̄, or the momentum or
// position distribution.
const motionViewControl=new Segmented(value=>{motionView=value as MotionView;update();});
motionViewControl.setChoices([['populations','布居'],['temperature','温度与 n̄'],['velocity','速度与推力'],['momentum','动量分布'],['position','位置分布']]);motionViewControl.root.id='motion-view';motionViewControl.root.setAttribute('aria-label','运动结果');
$('dynamics-commands').replaceWith(motionViewControl.root,populationScaleControl.root);
// 方向与偏振: where the camera looks, the field animation, the reference plane and the zoom.
let spaceView:SpaceViewName='free';
const spaceViews=new Segmented(value=>{spaceView=value as SpaceViewName;spaceViews.setCurrent(spaceView);spaceRenderer?.setView(spaceView);});
spaceViews.setChoices([['free','3D'],['x','沿 x'],['y','沿 y'],['z','沿 z'],['B','沿 B'],['k','沿 k']]);spaceViews.setCurrent(spaceView);spaceViews.root.setAttribute('aria-label','观察方向');
const spaceAnimation=switchButton(on=>{setChecked(spaceAnimation,on);spaceRenderer?.setAnimation(on);},'电场动画');spaceAnimation.classList.add('row-switch');
const spacePlane=checkBox('xy 参考面',on=>spaceRenderer?.setPlane(on));setChecked(spacePlane,true);
const zoomOut=command('−',()=>spaceRenderer?.zoomBy(1.14),{role:'quiet',glyph:true,title:'缩小'}),zoomIn=command('＋',()=>spaceRenderer?.zoomBy(.88),{role:'quiet',glyph:true,title:'放大'}),resetView=command('⟲',()=>spaceRenderer?.reset(),{role:'quiet',glyph:true,title:'复位视角'});
zoomOut.root.setAttribute('aria-label','缩小');zoomIn.root.setAttribute('aria-label','放大');resetView.root.setAttribute('aria-label','复位视角');
$('space-commands').replaceWith(spaceViews.root,spaceAnimation,spacePlane,element('span','spacer'),zoomOut.root,zoomIn.root,resetView.root);

// Scene panel commands.
const toggleScene=command('',()=>toggleScenePanel(),{role:'quiet',square:true});toggleScene.root.id='toggle-scene';toggleScene.root.classList.add('scene-collapse');
toggleScene.root.append(element('span','scene-chevron'));$('toggle-scene-slot').replaceWith(toggleScene.root);
const addField=command('＋',()=>addObject('field'),{role:'quiet',glyph:true,title:'添加磁场'});addField.root.id='add-field';addField.root.setAttribute('aria-label','添加磁场');$('add-field-slot').replaceWith(addField.root);
const addLaser=command('＋',()=>addObject('laser'),{role:'quiet',glyph:true,title:'添加激光'});addLaser.root.id='add-laser';addLaser.root.setAttribute('aria-label','添加激光');$('add-laser-slot').replaceWith(addLaser.root);
const addReference=command('＋',()=>new Menu([{label:'参考频率',action:()=>addObject('reference')},{label:'参考能级',action:()=>addObject('level')}]).openBelow(addReference.root),{role:'quiet',glyph:true,title:'添加参考频率或参考能级'});addReference.root.id='add-reference';addReference.root.setAttribute('aria-label','添加参考');$('add-reference-slot').replaceWith(addReference.root);
const initialShortcut=command('ψ₀',()=>toggleScenePanel(true),{role:'quiet',square:true});initialShortcut.root.classList.add('scene-initial-shortcut');initialShortcut.root.setAttribute('aria-label','选择初态');$('initial-shortcut-slot').replaceWith(initialShortcut.root);
// The inspector's heading: the selected object's name, edited where it stands, and Close.
const inspectorName=new InlineName(name=>renameSelected(name),'对象名称','heading');$('inspector-name-slot').replaceWith(inspectorName.root);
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
  return selection.kind==='laser'?scene.lasers.find(l=>l.id===selection.id):undefined;
}
/** A reference frequency as the levels chart reads a beam: its frequency, no intensity, no geometry. */
function referenceBeam(r:ReferenceFrequency):Laser{
  return {id:r.id,name:r.name,enabled:true,line:r.frequencyAnchor?.line??'D2',frequency:r.frequency,frequencyUnit:r.frequencyUnit,frequencyAnchor:r.frequencyAnchor,showLightShift:false,
    intensityMode:'intensity',intensityMWcm2:0,powerUnit:'mW',waistUnit:'μm',intensityUnit:'mW/cm²',direction:{reference:{kind:'axis',axis:'+z'},thetaDeg:0,phiDeg:0},polarizationAngleDeg:0,ellipticityDeg:0,phaseDeg:0};
}
/** The selected beam itself, not a reference frequency read as one. */
function selectedBeam(l:Laser|undefined):boolean{return !!l&&scene.lasers.includes(l);}
function referenceStateId(laser=activeLaser()):string{return laserReferenceStateId(scene,laser);}
function dynamics():DynamicsSettings{return scene.dynamics;}
/** 运动 is on (the default). */
function motionOn():boolean{return scene.dynamics.motion.enabled;}
/** What the levels chart's p̄(T) is: the internal state's long-time population -- with motion on,
 * that of the atom at rest at the focus (运动 enters the trajectory only). */
function meanName():string{return motionOn()?'静止原子的长期布居':'长期布居';}
/** The page shows a motion trajectory: motion is on and the page shows a trajectory. */
function moving():boolean{return motionOn()&&showsTrajectory();}
/** Resolves the scene's frequencies and intensities (a scene built in code: the default and examples). */
function normalizeScene(next:Scene):void{try{resolveSceneFrequencies(next);}catch{/* The status reports an invalid frequency. */}for(const laser of next.lasers){try{normalizeLaserIntensity(laser);}catch{/* The inspector reports an invalid laser. */}}}

// Edits since the scene was loaded or exported: derived anchors and automatic curve choices are not edits.
let baseline='';
function editKey(value:Scene=scene):string{
  // Readout preferences, derived anchors and the automatic curve choice are not edits; a unit
  // picked for the duration or the temperature is one through the quantity it changes.
  const d=value.dynamics,settings=d?{initialStateId:d.initialStateId,initialState:d.initialState,durationUs:d.durationUs,samples:d.samples,
    curves:d.monitorMode==='manual'?[d.monitoredStateIds,d.monitoredGroupIds??[]]:'auto',motion:d.motion}:null;
  return JSON.stringify({...value,display:undefined,dynamics:settings},(key,item)=>key.endsWith('Anchor')?undefined:item);
}
function markBaseline():void{baseline=editKey();}
function sceneEdited():boolean{return baseline!==editKey();}

function update():void{try{resolveSceneFrequencies(scene);}catch{/* analyze() reports it */}invalidateObsoletePopulation();if(dirty)return;dirty=true;requestAnimationFrame(()=>{dirty=false;renderResults();});}
function note(text:string,word:StatusWord='task'):void{notice={text,word,until:performance.now()+6000};refreshStatus();window.setTimeout(refreshStatus,6100);}

// ---------------------------------------------------------------- status
/** The solver's line: words, their status, the solve's wall time, written last so a time of
 * another length moves nothing before it, and the full words for the tooltip when the line says
 * them short. Computing is automatic; 停止 ends a running solve. */
function solverStatus():[string,StatusWord,string?,string?]{
  const record=currentRecord(),result=record?.result,error=currentSolverError(),cached=cachedMean()?.result,motion=moving();
  // Motion without a tweezer to hold the atom is not solved: the reason, naming the laser.
  const refusal=motion?motionRefusal(scene):'';if(refusal)return [refusal,'error',undefined,refusal];
  // A cached mean is ready while the trajectory beside it is not (a motion trajectory has none).
  const meanReady=!motion&&(result??cached)?.mean.converged===true,subject=motion?'运动':'布居';
  if(error){const why=labelStateIds(solverText(error));return [record?.checkpoint==='failed'?`计算失败 · 显示最后的中间结果：${why}`:meanReady?`时间演化失败（长期布居已就绪）：${why}`:`${subject}计算失败：${why}`,'error'];}
  // While a solve runs nothing new is drawn; the status says how far its checkpoints have come and,
  // last, the time its latest estimate leaves, counted down.
  if(currentSolverBusy()){
    // A motion solve's errors are on its course, under the line (solve-progress.ts).
    const last=shownCourse()?undefined:lastCheckpoint?.record.result,reached=last?.populationAccuracy?.estimatedMaximumError??(last?.mean.converged?last.mean.estimatedError:null);
    const words=reached!=null?`${subject}计算中… · 当前估计误差最大 ${errorPercent(reached)}`:meanReady?'长期布居已就绪 · 时间演化计算中…':solverQueued?`${subject}待计算`:`${subject}计算中…`,left=remainingTime()?.words;
    return [left?`${words} · ${left}`:words,'task'];
  }
  const stopped=stoppedHere();
  if(view==='space')return ['方向与偏振实时显示','idle'];
  if(!result){
    if(cached&&meanReady){const words=meanSentence(cached);return stopped?[`计算已停止 · 长期布居 ${meanSymbol(cached)} 已就绪，时间演化未计算`,'warning']:[`${meanWords(cached)} · 时间演化待计算`,words?'warning':'idle'];}
    return stopped?['计算已停止 · 修改参数后重新计算','warning']:[`${subject}待计算`,'idle'];
  }
  const elapsed=formatElapsed(record?.wallMs??solverWallMs),partial=trajectorySentence(result),mean=meanSentence(result),both=partial&&mean?bothSentence(result):'';
  const trajectory=showsTrajectory();
  // 停止 keeps the last checkpoint, marked as any partial result is: where the trajectory misses its
  // tolerance -- ε, or a 3D motion's own target: the one its samples were tested against --, short
  // (with p̄(T)'s error when that misses it too), or p̄(T)'s error; the full words in the tooltip.
  if(record?.checkpoint){
    const head=`${record.checkpoint==='stopped'?'计算已停止':'计算未完成'} · 显示最后的中间结果`,tolerance=errorPercent(resultTolerance(result));
    const miss=trajectoryMiss(result),words=trajectory?both||(miss?`${miss}（超过 ${tolerance}）`:mean):mean,full=trajectory?[partial,mean].filter(Boolean).join(' · '):mean;
    return [`${head}${words?`：${words}`:trajectory?`（各时刻 ≤ ${tolerance}）`:''}`,'warning',undefined,words!==full?`${head}：${full}`:undefined];
  }
  // A motion result says where it misses its target, where it lies outside its validated regime or
  // its approximation ledger, and the device it fell back to.
  if(motion){
    const m=result.motion,marks=[partial,referenceSentence(result),m?.approximations.flagged??''].filter(Boolean),words=['运动已计算',...marks,partial?'':evidenceSentence(result),m?.deviceNote??''].filter(Boolean).join(' · ');
    return [words,marks.length?'warning':'idle',elapsed,words];
  }
  if(resultPage()==='dynamics'){
    const full=['轨迹已计算',partial,result.mean?.converged?mean:'长期布居未解析'].filter(Boolean).join(' · ');
    return both?[`轨迹已计算 · ${both}`,'warning',elapsed,full]:[full,result.mean?.converged&&!partial&&!mean?'idle':'warning',elapsed];
  }
  if(!result.mean?.converged)return ['长期布居未解析','warning'];
  // The levels chart: p̄(T), or p(t) of the trajectory at the chosen time.
  const words=[meanWords(result),...(populationMode==='time'&&partial?[partial]:[])].join(' · ');
  if(populationMode==='time'&&both)return [`长期布居 · ${both}`,'warning',elapsed,words];
  return [words,mean||(populationMode==='time'&&partial)?'warning':'idle',elapsed];
}
/** Where the trajectory misses its tolerance (ε, or a 3D motion's own target), in one sentence
 * (empty: nowhere, or no trajectory). */
function trajectorySentence(result:DynamicsResult):string{
  const errors=sampleErrors(result);return result.timesUs.length>1&&errors?partialSentence(result.timesUs,errors,sampleBeyond(result),dynamics().durationUnit,resultTolerance(result)):'';
}
/** A trajectory judged within its tolerance whose estimate reads above it somewhere: its largest such estimate and why it
 * stands (empty: none, or a partial one -- its sentence says it). */
function evidenceSentence(result:DynamicsResult):string{
  const errors=sampleErrors(result);return result.timesUs.length>1&&errors?withinSentence(errors,sampleBeyond(result),resultTolerance(result)):'';
}
/** Where a motion result lies outside the semiclassical method's validated regime (k_B T ≥
 * SEMICLASSICAL_REGIME ħω on every axis): a reference only there (empty: nowhere). */
function referenceSentence(result:DynamicsResult):string{
  const reference=result.motion?.classical?.map(inside=>!inside);if(!reference?.some(Boolean))return '';
  const first=reference.indexOf(true),unit=dynamics().durationUnit,all=reference.every(Boolean),below=`低于验证范围（k_BT < ${SEMICLASSICAL_REGIME}ħω），仅供参考`;
  return all?`全程${below}`:`t ≥ ${durationText(result.timesUs[first]!,unit)} 起有时刻${below}`;
}
/** A computed p̄(T) not within the tolerance: its estimated error, above ε (empty when within). */
function meanSentence(result:DynamicsResult):string{const s=result.mean;return s.converged&&!s.withinTolerance?`${meanSymbol(result)} 估计误差 ${errorPercent(s.estimatedError!)}（超过 ${errorPercent(POPULATION_TOLERANCE)}）`:'';}
/** The computed p̄(T) in the status line: converged, or its error above ε. */
function meanWords(result:DynamicsResult):string{const words=meanSentence(result);return words?`${meanName()} · ${words}`:`${meanName()} ${meanSymbol(result)} 已收敛`;}
/** Where the trajectory misses ε, short (empty: nowhere, or no trajectory). */
function trajectoryMiss(result:DynamicsResult):string{
  const errors=sampleErrors(result);return result.timesUs.length>1&&errors?partialShort(result.timesUs,errors,sampleBeyond(result),dynamics().durationUnit):'';
}
/** Both not within the tolerance, said short enough for one line at the narrowest window:
 * "t ≤ 0.42 μs 误差最大 1.2% · p̄(1 s) 误差 1.4%（均超 1%）". */
function bothSentence(result:DynamicsResult):string{
  const s=result.mean;
  return `${trajectoryMiss(result)} · ${meanSymbol(result)} 误差 ${errorPercent(s.estimatedError!)}（均超 ${errorPercent(POPULATION_TOLERANCE)}）`;
}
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
  let [text,word,elapsed,full]=solverStatus();
  if(analysisError)[text,word,elapsed,full]=[`能级参数无效：${analysisError}`,'error',undefined,undefined];
  if(notice)[text,word,elapsed,full]=[notice.text,notice.word,undefined,undefined];
  const tail=elapsed?` · ${elapsed}`:'';
  // A line said short keeps the full words in its tooltip.
  const busy=currentSolverBusy();
  strip.show(text+tail,word);if(full)setTitle(strip.root,full+tail);strip.setActionVisible(busy);
  detailsCommand.hidden=!currentSolverError();
  const shown=shownCourse(),now=performance.now();courseStrip.show(shown&&courseView(shown,now));showScope();
  // The countdown says its next value when it changes, at least once a second; the course's clock at its next second.
  clearTimeout(countdownTimer);const changes=[busy?remainingTime()?.changesInMs:undefined,shown&&clockChangesInMs(now-shown.startedAt,currentStep(shown).sinceMs)].filter((ms):ms is number=>ms!==undefined);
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
 * tweezer (tweezer.ts) wears its badge after its name. */
function item(kind:ObjectKind,id:string,index:number,name:string,sub:string,enabled:boolean,onToggle?:(v:boolean)=>void):HTMLElement{
  const reflected=kind==='laser'&&!!scene.lasers.find(l=>l.id===id)?.reflection;
  const div=element('div',`scene-object${reflected?' reflected':''}${selection.kind===kind&&selection.id===id?' selected':''}${enabled?'':' disabled'}`);
  const button=element('button','object-select');button.type='button';button.dataset.objectId=id;button.dataset.objectKind=kind;
  button.setAttribute('aria-label',`编辑${name}`);button.setAttribute('aria-pressed',String(selection.kind===kind&&selection.id===id));
  const symbol=element('span',`object-symbol ${kind}`);symbol.append(...reflected?['↩']:[kind==='field'?'B':kind==='laser'?'λ':kind==='reference'?'ν':'E',element('span','object-index',subscript(index))]);if(kind==='laser'||kind==='reference')symbol.style.color=laserColour(scene,id);
  const copy=element('span','object-copy'),title=element('span','object-name'),subtitle=element('span','object-detail');
  setMiddle(title,name,'cut');setMiddle(subtitle,sub,'cut');
  const heading=element('span','object-heading-row');heading.append(title,...kind==='laser'&&id===scene.tweezerId?[tweezerBadge()]:[]);
  copy.append(heading,subtitle);button.append(symbol,copy);
  // In the collapsed rail only the symbol shows: the button says what it stands for.
  button.addEventListener('pointerenter',()=>{button.title=copy.offsetParent===null?`${name} · ${sub}`:'';});
  button.onclick=()=>pick({kind,id});
  const toggle=onToggle?switchButton(next=>{onToggle(next);setChecked(toggle!,next);div.classList.toggle('disabled',!next);update();}):undefined;
  if(toggle){setChecked(toggle,enabled);toggle.classList.add('object-toggle');toggle.setAttribute('aria-label',`启用${name}`);}
  const remove=command('×',()=>void removeObject(kind,id),{role:'destructive',glyph:true,square:true,title:`删除${name}`}).root;
  remove.classList.add('remove-object');remove.setAttribute('aria-label',`删除${name}`);
  div.append(button,...(toggle?[toggle]:[element('span','object-toggle-gap')]),remove);return div;
}
/** The tweezer's badge (tweezer.ts), in the scene list and the 3D legend. */
function tweezerBadge():HTMLElement{const badge=element('span','tweezer-badge','光镊');badge.title='设为光镊：运动中原子所在的势阱';return badge;}
async function removeObject(kind:ObjectKind,id:string):Promise<void>{
  if(kind==='reference'||kind==='level'){await removeReference(kind,id);return;}
  const object=(kind==='field'?scene.fields:scene.lasers).find(o=>o.id===id);if(!object)return;
  // A laser's reflection goes with it (reflection.ts); it follows the laser's frequency, so it is no follower to release.
  const mirror=kind==='laser'?reflectionOf(scene,object as Laser):undefined;
  const noun=kind==='field'?'磁场':(object as Laser).reflection?'反射光':'激光',following=kind==='laser'?[...scene.lasers,...scene.referenceFrequencies].filter(o=>o!==mirror&&o.frequency&&'base' in o.frequency&&o.frequency.base.kind==='laser'&&o.frequency.base.id===id).map(o=>o.name):[];
  const linked=kind==='field'?linkedTo<{name:string;direction:Direction}>([...scene.fields,...scene.lasers],id).map(o=>o.name):[];
  const released=following.length?`跟随它的${following.join('、')}将改为等效的零场或绝对定义，频率不变。`:linked.length?`链接它参考轴的${linked.join('、')}将改为等效的角度参考轴，方向不变。`:'';
  // The tweezer going (it, or a reflection designated as one) leaves motion without one: said first.
  const tweezer=kind==='laser'&&scene.tweezerId!==undefined&&[id,mirror?.id].includes(scene.tweezerId)?'删除后运动没有光镊，需要另设一束。':'';
  if(!await confirm(`删除${noun}`,`删除${noun}「${object.name}」${mirror?`和它的反射光「${mirror.name}」`:''}？${released}${tweezer}${mirror?'它们':'它'}的全部参数将一并删除，无法撤销。`,{confirmText:'删除',cancelText:'取消',kind:'warning'}))return;
  if(kind==='laser')try{if(mirror){unlinkPhotons('laser',mirror.id);scene.lasers=scene.lasers.filter(o=>o!==mirror);}releaseFollowers(scene,object as Laser);unlinkPhotons('laser',id);}catch(error){note(message(error),'error');return;}
  if(kind==='field')try{releaseLinks(scene.fields,[...scene.fields,...scene.lasers],id);}catch(error){note(message(error),'error');return;}
  const original=kind==='field'?scene.fields:scene.lasers,index=original.findIndex(o=>o.id===id),selected=selection.kind===kind&&(selection.id===id||selection.id===mirror?.id);
  if(kind==='field')scene.fields=scene.fields.filter(o=>o.id!==id);else{scene.lasers=scene.lasers.filter(o=>o.id!==id);keepTweezer(scene);}
  if(selected){const remaining=kind==='field'?scene.fields:scene.lasers,next=remaining[Math.min(index,remaining.length-1)];selection=next?{kind,id:next.id}:scene.lasers[0]?{kind:'laser',id:scene.lasers[0].id}:scene.fields[0]?{kind:'field',id:scene.fields[0].id}:{kind:'none',id:''};}
  controlsKey='';renderObjects();renderInspector();update();
  if(selected)requestAnimationFrame(()=>root.querySelector<HTMLButtonElement>(`[data-object-id="${CSS.escape(selection.id)}"]`)?.focus({preventScroll:true}));
}
/** How a frequency is defined, in a list line: 852 nm · 384.23 THz · Δ −12 MHz · 跟随 探测光 +6.568 GHz. */
function frequencyDetail(object:DefinedFrequency):string{
  const f=object.frequency;if(!f)return '';
  const {value,unit}=frequencyValue(object);if('wavelengthNm' in f||f.base.kind==='absolute')return withUnit(value,unit,{digits:6});
  const offset=withUnit(value,unit,{digits:4,signed:true});if(f.base.kind==='transition')return `Δ ${offset}`;
  return `跟随 ${objectOf(scene,`${f.base.kind}:${f.base.id}`)?.name??f.base.id} ${offset}`;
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
  const noun=kind==='reference'?'参考频率':'参考能级',following=kind==='reference'?[...scene.lasers,...scene.referenceFrequencies].filter(o=>o.frequency&&'base' in o.frequency&&o.frequency.base.kind==='reference'&&o.frequency.base.id===id).map(o=>o.name):[];
  const linked=kind==='reference'?scene.references.filter(r=>r.photon?.source.kind==='reference'&&r.photon.source.id===id).map(r=>r.name):[];
  const consequences=[following.length?`跟随它的${following.join('、')}将改为等效的零场或绝对定义，频率不变`:'',linked.length?`链接它的${linked.join('、')}将改为固定偏移，能量不变`:''].filter(Boolean).join('；');
  if(!await confirm(`删除${noun}`,`删除${noun}「${object.name}」？${consequences?consequences+'。':''}无法撤销。`,{confirmText:'删除',cancelText:'取消',kind:'warning'}))return;
  if(kind==='reference'){
    try{releaseFollowers(scene,object as ReferenceFrequency);unlinkPhotons('reference',id);}catch(error){note(message(error),'error');return;}
    scene.referenceFrequencies=scene.referenceFrequencies!.filter(r=>r.id!==id);
  }else{
    for(const beam of scene.lasers)if(beam.referenceStateId===id)setLaserReferenceState(scene,beam,undefined);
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
  const references=[...scene.referenceFrequencies.map((r,i)=>item('reference',r.id,i+1,r.name,frequencyDetail(r),true)),...scene.references.map((r,i)=>item('level',r.id,i+1,r.name,levelDetail(r),true))];
  $('reference-list').replaceChildren(...references);
  setText('field-count',String(scene.fields.length));setText('laser-count',String(scene.lasers.length));setText('reference-count',String(references.length));
  addField.disabled=scene.fields.length>=8;addLaser.disabled=scene.lasers.length>=MAXIMUM_LASERS;
}
/** A direction in a list line: its reference axis, and its offset when there is one: +z · 链接 偏置磁场 · θ′ 10°. */
function directionDetail(d:Direction):string{
  const r=d.reference,reference=r.kind==='axis'?axisWords(r.axis):r.kind==='field'?`链接 ${scene.fields.find(f=>f.id===r.id)?.name??r.id}`:`θ ${formatNumber(r.thetaDeg,{digits:4})}° φ ${formatNumber(r.phiDeg,{digits:4})}°`;
  return d.thetaDeg?`${reference} · θ′ ${formatNumber(d.thetaDeg,{digits:4})}°`:reference;
}
function nextObjectName(prefix:string,objects:{name:string}[]):string{const used=new Set(objects.map(o=>o.name));let n=1;while(used.has(`${prefix} ${n}`))n++;return `${prefix} ${n}`;}
function addObject(kind:ObjectKind):void{
  if(kind==='reference'){if(scene.referenceFrequencies.length>=8){note('最多 8 个参考频率','warning');return;}const id=`frequency-${Date.now()}`;scene.referenceFrequencies.push({id,name:nextObjectName('参考频率',scene.referenceFrequencies),frequency:{base:{kind:'transition',line:'D2',Fg:2,Fe:3},offsetMHz:0},frequencyUnit:'MHz'});resolveSceneFrequencies(scene);select({kind:'reference',id});update();return;}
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
  computed?:true};
/** A v3 Field on the scene: `apply` writes the operator's value (or throws its
 * problem, shown under the row); the row is then re-projected from the scene. */
function bindField(registry:Map<string,BoundField>,parent:HTMLElement,prefix:string,spec:()=>FieldSpec,apply:(value:Value)=>void,options:BindOptions={}):Field{
  const key=`${prefix}:${options.scope??''}:${spec().name}`,current=():FieldSpec=>({...spec(),problem:fieldProblems.get(key)});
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
    cancel:()=>{options.cancel?.();fieldProblems.delete(key);show();},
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
function bindQuantity(registry:Map<string,BoundField>,parent:HTMLElement,prefix:string,scope:string,spec:()=>Omit<FieldSpec,'kind'|'value'|'unit'|'units'>,quantity:Quantity,after?:()=>void):Field{
  const key=`${prefix}:${scope}:${spec().name}`,shown=():Reading=>unitDrafts.get(key)??quantity.read();
  const field=bindField(registry,parent,prefix,()=>({...spec(),kind:'number',...shown(),units:quantity.units()}),
    v=>{quantity.write(Number(v),shown().unit);unitDrafts.delete(key);},
    {scope,after,cancel:()=>unitDrafts.delete(key),invalid:()=>unitDrafts.has(key),unit:unit=>{
      // The digits in the box -- the operator's, a refused entry's included -- without float dust.
      const digits=typedDigits(Number(field.value));
      try{quantity.write(digits,unit);unitDrafts.delete(key);}catch(error){unitDrafts.set(key,{value:digits,unit});throw error;}
    }});
  return field;
}
/** A computed quantity in an input's place (强度 I from P and w₀, the output waist from NA): its
 * box disabled (the tooltip says what it follows from), its unit picker live. A display converts:
 * another unit reads the same quantity. */
function bindDerived(registry:Map<string,BoundField>,parent:HTMLElement,prefix:string,scope:string,spec:{name:string;label:string;description:string;from:string},reading:()=>Reading,units:NonNullable<FieldSpec['units']>,pick:(unit:string)=>void):Field{
  const {from,...words}=spec;
  return bindField(registry,parent,prefix,()=>{const r=reading();return {...words,kind:'number',spin:true,inexact:true,allow_none:true,placeholder:'—',value:Number.isFinite(r.value)?r.value:null,unit:r.unit,units,unavailable_reason:from};},
    ()=>{throw new Error(from);},{scope,computed:true,unit:pick,after:()=>{/* a display unit: the row re-reads itself */}});
}
/** A reading that may not be computable now (a frequency not yet resolved): NaN in its unit. */
const attempt=(reading:()=>Reading,unit:()=>string):Reading=>{try{return reading();}catch{return {value:NaN,unit:unit()};}};

function group(title:string,parent=$('inspector-controls')):HTMLElement{const section=element('section','control-section');const g=form();g.append(sectionTitle(title));section.append(g);parent.append(section);return g;}
function selectControl(parent:HTMLElement,label:string,value:string,options:[string,string][],changed:(value:string)=>void):HTMLSelectElement{
  if(label==='参考态'){
    const tree=new TreeCombo(changed);tree.setTree(stateTree(allLevels(),scene.references),value,'跟随动力学初态');tree.root.setAttribute('aria-label',label);treeOwners.set(tree.root,tree);const r=fieldRow(label,tree.root);r.classList.add('choice-field');parent.append(r);return tree.root;
  }
  const box=new ComboBox(picked=>changed(String(picked)));box.setChoices(options.map(([v,t])=>[v,t] as [Value,string]));box.value=value;
  const el=box.root;el.setAttribute('aria-label',label);const r=fieldRow(label,el);r.classList.add('choice-field');parent.append(r);return el;
}
function disposeTrees(host:HTMLElement):void{host.querySelectorAll<HTMLSelectElement>('select.tree-combo').forEach(node=>treeOwners.get(node)?.dispose());}
/** Presets are commands, not modes. Rendering never selects or re-applies one. */
function polarizationButtons(laser:Laser,choices:readonly (readonly [PolarizationPreset,string])[],label:string):HTMLElement{
  const actions=element('div','preset-actions');actions.role='group';actions.setAttribute('aria-label',label);
  for(const [preset,text] of choices){
    const action=command(text,()=>{setPolarizationPreset(laser,scene.fields,preset);refreshFields(inspectorFields);renderObjects();renderInspector();update();});
    action.root.dataset.polarizationAction=preset;actions.append(action.root);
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
  bindField(fields,g,'inspector',()=>({name:'reference',label:'参考轴',kind:'choice',tree:tree(),value:keyOf(object.direction.reference),description:'链接只连接参考轴：磁场自身的偏移不移动链接它的对象'}),v=>{
    const key=String(v);let reference:ReferenceAxis;
    // To angles: the axis it is now, so nothing moves until an angle is edited.
    if(key==='angles')reference={kind:'angles',...referenceAxis(scene.fields,object.direction.reference)};
    else if(key.startsWith('axis:')&&AXIS_NAMES.includes(key.slice(5) as AxisName))reference={kind:'axis',axis:key.slice(5) as AxisName};
    else if(key.startsWith('field:')&&targets().some(f=>f.id===key.slice(6)))reference={kind:'field',id:key.slice(6)};
    else throw new Error('不能用作这个方向的参考轴');
    set({...object.direction,reference});},{after});
  if(object.direction.reference.kind==='angles'){
    const angles=()=>object.direction.reference as Extract<ReferenceAxis,{kind:'angles'}>;
    bindField(fields,g,'inspector',()=>numberSpec('reference-theta','参考 θ',angles().thetaDeg,'°',{minimum:0,maximum:180,step:1}),v=>set({...object.direction,reference:{kind:'angles',thetaDeg:Number(v),phiDeg:angles().phiDeg}}));
    bindField(fields,g,'inspector',()=>numberSpec('reference-phi','参考 φ',angles().phiDeg,'°',{minimum:-180,maximum:180,step:1}),v=>set({...object.direction,reference:{kind:'angles',thetaDeg:angles().thetaDeg,phiDeg:Number(v)}}));
  }
  bindField(fields,g,'inspector',()=>numberSpec('offset-theta','偏离 θ′',object.direction.thetaDeg,'°',{minimum:0,maximum:180,step:1,description:'相对参考轴的极角'}),v=>set({...object.direction,thetaDeg:Number(v)}));
  bindField(fields,g,'inspector',()=>numberSpec('offset-phi','偏离 φ′',object.direction.phiDeg,'°',{minimum:-180,maximum:180,step:1,description:'相对参考轴的方位角；0 为最小转动带到参考轴的 x 方向'}),v=>set({...object.direction,phiDeg:Number(v)}));
  if(kind==='laser'){
    const actions=element('div','preset-actions full-form-row');actions.role='group';actions.setAttribute('aria-label','相对磁场方向');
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
  try{const axis=directionAxis(scene.fields,object.direction),angle=(name:string,deg:number)=>`<span class="direction-angle"><span class="slot-label">${name}</span><span class="slot angle">${formatNumber(deg,{places:2})}°</span></span>`;markup=angle('θ',axis.thetaDeg)+angle('φ',axis.phiDeg);}catch{/* The reference row says why. */}
  if(actualDirection.innerHTML!==markup)actualDirection.innerHTML=markup;
}
function renderInspector():void{
  const host=$('inspector-controls');const panel=host.closest<HTMLElement>('.inspector-panel')!,scroll=panel.scrollTop;
  disposeTrees(host);host.replaceChildren();inspectorFields.clear();directionCommands.length=0;
  const object=selectedObject();
  setText('inspector-title',object?'':'未选中');$('inspector-title').hidden=!!object;inspectorName.root.hidden=!object;if(object&&!inspectorName.editing)inspectorName.value=object.name;
  if(selection.kind==='none'){host.append(element('p','note wrap inspector-empty','点选磁场、激光或参考以编辑。'));return;}
  const fields=inspectorFields,reflected=selection.kind==='laser'?scene.lasers.find(l=>l.id===selection.id&&l.reflection):undefined;
  if(reflected)reflectionInspector(reflected);
  else if(selection.kind==='reference'){
    const r=scene.referenceFrequencies.find(r=>r.id===selection.id);if(!r)return;
    frequencySection(group('频率'),r,referenceReadout);
  }else if(selection.kind==='level'){
    const r=scene.references.find(r=>r.id===selection.id);if(!r)return;levelSection(group('定义'),r);
  }else if(selection.kind==='field'){
    const field=scene.fields.find(f=>f.id===selection.id);if(!field)return;
    const g=group('大小与方向');
    bindField(fields,g,'inspector',()=>numberSpec('magnitude','大小',field.magnitudeG,'G',{minimum:0,maximum:20,spin:true}),v=>{field.magnitudeG=Number(v);});
    directionSection(g,field,'field');
  }else{
    const l=scene.lasers.find(l=>l.id===selection.id);if(!l)return;normalizeLaserIntensity(l);tweezerSection(l);
    // ui-design.md §4: every laser drives the dynamics; this only chooses the levels chart's background.
    const chart=group('能级图');bindField(fields,chart,'inspector',()=>({name:'show-light-shift',label:'显示光移',kind:'boolean',value:l.showLightShift===true,description:'开：未选中对象时，能级图的背景包含这束光的静态光移（全阶，仅显示，不影响动力学）'}),v=>{l.showLightShift=v===true;});
    chart.append(mixingWarning);refreshMixing(l);
    const f=group('频率');
    frequencySection(f,l,laserReadout);
    const originPicker=selectControl(f,'参考态',l.referenceStateId??'',[['','跟随动力学初态'],...allLevels().map(state=>[state.id,stateText(state)] as [string,string]),...scene.references.map(ref=>[ref.id,ref.name+' · 参考能级'] as [string,string])],id=>{setLaserReferenceState(scene,l,id||undefined);renderInspector();renderResults(false);});originPicker.id='laser-reference-state';originPicker.setAttribute('aria-label','参考出发态');originPicker.title='只改变这束光的箭头起点和矩元参考；不改变动力学初态或任何驱动。';
    if(scene.references.some(r=>r.id===l.referenceStateId))selectControl(f,'光子方向',l.referenceProcess??'absorption',[['absorption','吸收 ↑'],['emission','受激辐射 ↓']],v=>{l.referenceProcess=v as 'absorption'|'emission';update();});
    // 强度 (laser-intensity.ts): the local intensity itself, or power with a waist or with the NA the
    // beam fills. The mode's inputs are written in units the operator picks; what follows from
    // them -- the intensity, the NA mode's waist -- stands disabled in the intensity's place.
    const strength=group('强度'),scope=`laser:${l.id}`,mode=l.intensityMode??'intensity';
    bindField(fields,strength,'inspector',()=>({name:'intensity-mode',label:'指定方式',kind:'choice',choices:[['intensity','局域强度'],['power','功率与束腰'],['na','功率与数值孔径']],value:l.intensityMode??'intensity'}),v=>{setLaserIntensityMode(l,v as IntensityMode);},{scope,after:()=>{renderInspector();update();}});
    if(mode!=='intensity')bindQuantity(fields,strength,'inspector',scope,()=>({name:'power',label:'功率 P',minimum:0,spin:true,inexact:true}),
      {read:()=>powerReading(l),write:(v,u)=>writeLaserPower(l,v,u as PowerUnit),units:()=>unitChoices(POWER_UNITS,'功率')});
    if(mode==='power')bindQuantity(fields,strength,'inspector',scope,()=>({name:'waist',label:'束腰 w₀',minimum:0,spin:true,inexact:true}),
      {read:()=>waistReading(l),write:(v,u)=>writeLaserWaist(l,v,u as WaistUnit),units:()=>unitChoices(WAIST_UNITS,'长度')});
    if(mode==='na'){
      bindField(fields,strength,'inspector',()=>numberSpec('numerical-aperture','数值孔径 NA',l.numericalAperture??DEFAULT_NUMERICAL_APERTURE,'',{spin:true,description:'光束充满的物镜数值孔径；原子在真空中，0 < NA ≤ 1'}),
        v=>setLaserNumericalAperture(l,Number(v)),{scope});
      bindDerived(fields,strength,'inspector',scope,{name:'output-waist',label:'输出束腰 w₀',description:'w₀ = λ/(π·NA)，λ = c/ν 为这束光的真空波长（傍轴高斯光束）',from:'由数值孔径和这束光的波长算出：w₀ = λ/(π·NA)'},
        ()=>attempt(()=>waistReading(l),()=>l.waistUnit),unitChoices(WAIST_UNITS,'长度'),u=>{l.waistUnit=u as WaistUnit;});
    }
    if(mode==='intensity')bindQuantity(fields,strength,'inspector',scope,()=>({name:'intensity',label:'强度 I',minimum:0,spin:true,inexact:true}),
      {read:()=>intensityReading(l),write:(v,u)=>writeLaserIntensity(l,v,u as IntensityUnit),units:()=>unitChoices(INTENSITY_UNITS,'强度')});
    else bindDerived(fields,strength,'inspector',scope,{name:'intensity',label:'强度 I',description:'原子处的局域强度：高斯光束轴上的 I = 2P/(πw₀²)',from:'由功率和束腰算出：I = 2P/(πw₀²)'},
      ()=>attempt(()=>intensityReading(l),()=>l.intensityUnit),unitChoices(INTENSITY_UNITS,'强度'),u=>{l.intensityUnit=u as IntensityUnit;});
    const direction=group('传播方向');directionSection(direction,l,'laser');reflectionAction(direction,l);
    const p=group('光束偏振');
    bindField(fields,p,'inspector',()=>numberSpec('polarization','主轴 ψ',l.polarizationAngleDeg,'°',{minimum:-90,maximum:90,step:1}),v=>{l.polarizationAngleDeg=Number(v);});
    bindField(fields,p,'inspector',()=>numberSpec('ellipticity','椭圆率 χ',l.ellipticityDeg,'°',{minimum:-45,maximum:45,step:1}),v=>{l.ellipticityDeg=Number(v);});
    const shape=polarizationButtons(l,[['circular-minus','圆−'],['linear','线偏振'],['circular-plus','圆+']],'一次性设置光束偏振形状');shape.classList.add('full-form-row');p.append(shape);
    const atomic=polarizationButtons(l,[['sigma-minus','σ−'],['pi','π'],['sigma-plus','σ+']],'链接到磁场参考轴并设置纯偏振');atomic.title='链接到磁场的参考轴：σ 令 k 沿 B，π 令 k 垂直 B、E 沿 B';p.append(fieldRow('纯偏振',atomic));
    const pol=element('div','polarization-bars full-form-row');pol.id='polarization-bars';p.append(pol);
    const more=element('details','advanced-controls');more.innerHTML='<summary>相位</summary>';host.append(more);const phase=form();more.append(phase);
    bindField(fields,phase,'inspector',()=>numberSpec('laser-phase','初相位 φ₀',l.phaseDeg??0,'°',{minimum:-180,maximum:180,step:1}),v=>{l.phaseDeg=Number(v);});
  }
  // One label column; within a section one unit width, so its number boxes share a right edge.
  requestAnimationFrame(()=>{shareLabelColumn(host);host.querySelectorAll<HTMLElement>('.control-section').forEach(alignUnitPickers);panel.scrollTop=scroll;});
}
/** 运动's 设为光镊 (tweezer.ts): this laser is the trap motion holds the atom in. A scene has one at
 * most, so designating this one moves the designation here. Under the switch: on, why this laser
 * cannot hold the atom when it cannot (off, dark or a plane wave); off, which laser is the tweezer now. */
function tweezerSection(l:Laser):void{
  const g=group('运动'),current=tweezerOf(scene);
  bindField(inspectorFields,g,'inspector',()=>({name:'tweezer',label:'设为光镊',kind:'boolean',value:tweezerOf(scene)===l,
    description:'运动以这束光为光镊：原子在它的焦点处。一个场景至多一束光镊，打开即取消另一束的光镊身份。光镊须按功率与束腰或功率与数值孔径给出强度。'}),
    v=>{if(v===true)setTweezer(scene,l);else if(tweezerOf(scene)===l)setTweezer(scene,undefined);},{after:()=>{renderObjects();renderInspector();update();}});
  const why=current===l?tweezerRefusal(scene).replace(/^运动需要光镊：/,''):'',now=current&&current!==l?`现在的光镊是「${current.name}」。`:'';
  if(why||now)g.append(element('p',`note wrap form-note${why?' tweezer-warning':''}`,why||now));
}
/** 传播方向's 添加反射光 (reflection.ts): a mirror far away that sends this light straight back. A
 * light with one selects it instead and says so; at the laser limit the command waits, saying why. */
function reflectionAction(g:HTMLElement,l:Laser):void{
  const mirror=reflectionOf(scene,l),full=!mirror&&scene.lasers.length>=MAXIMUM_LASERS;
  const action=command(mirror?'选中反射光':'添加反射光',()=>{
    if(mirror){pick({kind:'laser',id:mirror.id});return;}
    try{const added=addReflection(scene,l);controlsKey='';select({kind:'laser',id:added.id});update();}catch(error){note(message(error),'warning');}
  },{title:mirror?`选中「${mirror.name}」`:full?`最多 ${MAXIMUM_LASERS} 束激光，反射光也计入`:'在远处放一面垂直于光束的反射镜，把这束光沿原路反射回来：反射光的频率、强度与偏振随这束光'});
  action.disabled=full;action.root.id='reflection-action';g.append(fieldRow('反射光',action.root));
  if(mirror)g.append(element('p','note wrap form-note',`这束光有反射光「${mirror.name}」：它反向传播，频率、强度与偏振随这束光。`));
}
/** A reflection's inspector (reflection.ts): its source, a link that selects it; its mirror -- R, φ and
 * the λ/4 double pass, its only inputs; then the beam its source gives it, read-only; 解除关联 last. */
function reflectionInspector(l:Laser):void{
  const host=$('inspector-controls'),fields=inspectorFields,mirror=l.reflection!,source=sourceOf(scene,l),scope=`laser:${l.id}`;if(!source)return;
  const link=command(`「${source.name}」`,()=>pick({kind:'laser',id:source.id}),{role:'quiet',title:`选中「${source.name}」`});link.root.id='reflection-source';link.root.style.color=laserColour(scene,source.id);
  const header=element('div','reflection-source');header.append(element('span','','↩ 反射自'),link.root);host.append(header);
  tweezerSection(l);
  const m=group('反射镜');
  bindField(fields,m,'inspector',()=>numberSpec('reflectivity','反射率 R',Number((mirror.reflectivity*100).toPrecision(12)),'%',{minimum:0,maximum:100,step:1,description:'反射光的功率与原子处强度是源的 R 倍'}),
    v=>{const r=Number(v);if(!(r>=0&&r<=100))throw new Error('反射率应为 0 至 100%');mirror.reflectivity=r/100;});
  bindField(fields,m,'inspector',()=>numberSpec('mirror-phase','相位 φ',mirror.phaseDeg,'°',{minimum:-180,maximum:180,step:1,description:'反射光在原子处相对源的光学相位，由反射镜的距离决定；0° 时两束光在原子处同相'}),
    v=>{const p=Number(v);if(!(Math.abs(p)<=180))throw new Error('相位应为 −180° 至 180°');mirror.phaseDeg=p;});
  const plate=switchButton(on=>{mirror.quarterWave=on;setChecked(plate,on);renderObjects();update();},'双次通过 λ/4 波片（MOT 常用圆偏振）');
  setChecked(plate,mirror.quarterWave);plate.classList.add('full-form-row');plate.id='quarter-wave';
  plate.title='关：普通反射镜，实验室中偏振椭圆不变，相对自身 k 的旋向反转（σ⁺ 回来是 σ⁻）。开：光两次通过快轴在 θ 的 λ/4 波片，等于一块以快轴为轴的半波片：相对自身 k 的旋向保持（σ⁺ 回来仍是 σ⁺），线偏振以快轴为镜像返回（与快轴成 45° 时转 90°，lin⊥lin）。';m.append(plate);
  bindField(fields,m,'inspector',()=>({...numberSpec('plate-angle','快轴角 θ',mirror.plateAngleDeg,'°',{minimum:-90,maximum:90,step:1,
      description:'λ/4 波片快轴的方向，与源的偏振主轴 ψ 用同一参考轴。线偏振以快轴为镜像返回：θ = ψ 时不变，θ = ψ ± 45° 时转 90°（lin⊥lin）；圆偏振的旋向与 θ 无关'}),
    ...(mirror.quarterWave?{}:{unavailable_reason:'没有 λ/4 波片：先打开“双次通过 λ/4 波片”'})}),
    v=>{const t=Number(v);if(!(Math.abs(t)<=90))throw new Error('快轴角应为 −90° 至 90°');mirror.plateAngleDeg=t;});
  // What the source gives it: greyed, the tooltip saying where it comes from.
  const d=group(`由「${source.name}」决定`),from=`由源「${source.name}」决定`;d.parentElement!.classList.add('derived-section');
  const derived=(name:string,label:string,value:()=>number,unit:string,why:()=>string)=>bindField(fields,d,'inspector',()=>({...numberSpec(name,label,value(),unit),unavailable_reason:why()}),()=>{throw new Error(why());});
  d.append(fieldRow('频率',element('span','derived-reading',`与源相同 · ${frequencyDetail(source)}`)),fieldRow('频率 ν',laserReadout.readout.root));
  try{laserReadout.show(laserValue(l),scene);}catch{laserReadout.show(undefined,scene);}
  d.append(fieldRow('传播方向',element('span','derived-reading','与源相反')),fieldRow('实际方向',actualDirection));refreshDirection(l);
  const share='源的 R 倍（R 为反射率）';
  if(l.intensityMode!=='intensity'){
    bindDerived(fields,d,'inspector',scope,{name:'power',label:'功率 P',description:'反射光的功率',from:share},()=>attempt(()=>powerReading(l),()=>l.powerUnit),unitChoices(POWER_UNITS,'功率'),u=>{l.powerUnit=u as PowerUnit;});
    bindDerived(fields,d,'inspector',scope,{name:'waist',label:'束腰 w₀',description:'反射光重新聚焦在原子处，束腰与源相同',from:'与源相同：反射光重新聚焦在原子处'},()=>attempt(()=>waistReading(l),()=>l.waistUnit),unitChoices(WAIST_UNITS,'长度'),u=>{l.waistUnit=u as WaistUnit;});
  }
  bindDerived(fields,d,'inspector',scope,{name:'intensity',label:'强度 I',description:'原子处的局域强度',from:share},()=>attempt(()=>intensityReading(l),()=>l.intensityUnit),unitChoices(INTENSITY_UNITS,'强度'),u=>{l.intensityUnit=u as IntensityUnit;});
  const turned=()=>mirror.quarterWave?`双次通过快轴 ${formatNumber(mirror.plateAngleDeg,{digits:4})}° 的 λ/4 波片：线偏振以快轴为镜像，相对自身 k 的旋向保持`:'普通反射镜：实验室中偏振不变，相对自身 k 的旋向反转';
  derived('polarization','主轴 ψ',()=>l.polarizationAngleDeg,'°',()=>`${from}（${turned()}；ψ 在反射光自己的坐标系中读出）`);
  derived('ellipticity','椭圆率 χ',()=>l.ellipticityDeg,'°',()=>`${from}（${turned()}）`);
  const pol=element('div','polarization-bars full-form-row');pol.id='polarization-bars';d.append(pol);
  derived('laser-phase','初相位 φ₀',()=>l.phaseDeg,'°',()=>'源的初相位加反射镜的相位 φ');
  const detach=command('解除关联',()=>{
    try{detachReflection(scene,l);}catch(error){note(message(error),'error');return;}
    controlsKey='';renderObjects();renderInspector();update();note(`「${l.name}」已成为独立的激光`);
  },{title:'变为独立的激光：保留现在的频率、方向、强度与偏振，之后不再随源改变'});
  detach.root.id='detach-reflection';const actions=element('div','preset-actions full-form-row');actions.append(detach.root);d.append(actions);
}
/** 频率 (ui-design.md §1.3–1.4): the definition -- "相对" a base and the value against it -- then
 * the absolute frequency it defines. */
const readoutPrefs=new ReadoutPreferences(()=>((scene.display??={}).readouts??={}) as Record<string,ReadoutPreference>);
const laserReadout=new FrequencyReadout('laser-frequency',readoutPrefs,{unitPicker:false,changed:()=>{}});
const mixingWarning=element('p','note wrap mixing-warning','离共振太近：能级图不画它的光移');
/** A laser's |Ω/2Δ| and whether it is too close to resonance for a static light shift to
 * represent its effect: the levels chart draws one only while |Ω/2Δ| ≤ 1% and every virtual
 * transition keeps its minimum detuning (spectroscopy.ts displayMixing). Recomputed only
 * when a field or a laser changed: the inspector and the levels tag both ask. */
let mixingKey='',mixings=new Map<string,{ratio:number;tooClose:boolean}|undefined>();
function mixingOf(l:Laser):{ratio:number;tooClose:boolean}|undefined{
  const key=JSON.stringify([scene.fields,scene.lasers]);if(key!==mixingKey){mixingKey=key;mixings=new Map();}
  if(mixings.has(l.id))return mixings.get(l.id);
  let found:{ratio:number;tooClose:boolean}|undefined;
  try{const m=displayMixing(scene,l.id);found={ratio:m.ratio,tooClose:!(m.ratio<=STATIC_MIXING_LIMIT)||!m.withinGap};}catch{found=undefined;}
  mixings.set(l.id,found);return found;
}
/** The one warning beside 显示光移: shown while the switch is on and the light is too close. */
function refreshMixing(l:Laser):void{
  const m=mixingOf(l);
  mixingWarning.hidden=!(l.showLightShift===true&&m?.tooClose);
  mixingWarning.title=m&&Number.isFinite(m.ratio)?`|Ω/2Δ| 最大 ${populationValue(m.ratio)}，静态光移要求不超过 1%`:'';
}
const referenceReadout=new FrequencyReadout('reference-frequency',readoutPrefs,{unitPicker:false,changed:()=>{}});
/** 参考能级 (§1.6): E = E(锚点) ± hν(光子) + hδ -- a linked photon follows its laser or reference frequency. */
function levelSection(f:HTMLElement,r:ReferenceLevel):void{
  const fields=inspectorFields,after=()=>{renderObjects();renderInspector();update();};
  bindField(fields,f,'inspector',()=>({name:'level-anchor',label:'锚点',kind:'choice',tree:stateTree(allLevels()),value:r.anchorId}),v=>{if(!getLevel(String(v)))throw new Error('锚点必须是真实原子态');r.anchorId=String(v);},{after});
  bindField(fields,f,'inspector',()=>({name:'level-mode',label:'锚点能量',kind:'choice',segmented:true,choices:[['follow','随锚点'],['zero-field','固定零场']],value:r.anchorMode??'follow',description:'随锚点：跟随当前磁场和背景；固定零场：取锚点的零场能量'}),v=>{r.anchorMode=v as 'follow'|'zero-field';},{after});
  const sources=[...(scene.lasers.length?[{heading:'激光',leaves:scene.lasers.map(l=>({key:`laser:${l.id}`,label:l.name,text:l.name}))}]:[]),...(scene.referenceFrequencies.length?[{heading:'参考频率',leaves:scene.referenceFrequencies.map(o=>({key:`reference:${o.id}`,label:o.name,text:o.name}))}]:[])];
  bindField(fields,f,'inspector',()=>({name:'level-photon',label:'光子',kind:'choice',tree:sources,allow_none:true,placeholder:'无',value:r.photon?`${r.photon.source.kind}:${r.photon.source.id}`:null,description:'链接后，参考能级随这束光或参考频率移动'}),
    v=>{if(v===null||v===''){if(r.photon){const nu=photonFrequencyMHz(r,scene)??0;r.offsetMHz+=r.photon.direction==='emit'?-nu:nu;delete r.photon;}return;}
      const [kind,...rest]=String(v).split(':'),id=rest.join(':');if((kind!=='laser'&&kind!=='reference')||!objectOf(scene,String(v)))throw new Error('未知的光子来源');r.photon={source:{kind,id},direction:r.photon?.direction??'absorb'};},{after});
  if(r.photon)bindField(fields,f,'inspector',()=>({name:'level-direction',label:'方向',kind:'choice',segmented:true,choices:[['absorb','吸收 +hν'],['emit','受激辐射 −hν']],value:r.photon?.direction??'absorb'}),v=>{if(r.photon)r.photon.direction=v as 'absorb'|'emit';},{after});
  bindQuantity(fields,f,'inspector',`level:${r.id}`,()=>({name:'level-offset',label:'偏移 δ',spin:true,inexact:true}),
    {read:()=>offsetReading(r),write:(v,u)=>setReferenceOffset(r,v,u as DetuningUnit),units:()=>unitChoices(FREQUENCY_UNITS,'频率')},after);
  const source=r.photon?objectOf(scene,`${r.photon.source.kind}:${r.photon.source.id}`)?.name:undefined;
  f.append(element('p','note wrap form-note',`E = E(锚点)${source?` ${r.photon!.direction==='emit'?'−':'+'} hν(${source})`:''} + hδ${r.anchorMode==='zero-field'?'，锚点取零场能量':''}`));
}
function frequencySection(f:HTMLElement,object:DefinedFrequency,readout:FrequencyReadout):void{
  const fields=inspectorFields,key=objectKey(scene,object),following=new Set([key,...followers(scene,key)]);
  // No base that is itself or follows it: no cycle can be chosen. No reflection: it has no frequency of its own (follow its source).
  const offered=<T extends {id:string}>(kind:'laser'|'reference',list:readonly T[])=>list.filter(o=>!following.has(`${kind}:${o.id}`));
  bindField(fields,f,'inspector',()=>({name:'frequency-base',label:'相对',kind:'choice',
    tree:frequencyBaseTree({absolute:'光频或真空波长',absoluteText:'绝对',follow:true,lasers:offered('laser',scene.lasers.filter(l=>!l.reflection)),references:offered('reference',scene.referenceFrequencies)}),
    value:baseKey(expressionBase(object.frequency!)),description:'换基准不改变光频；跟随另一对象时随它移动'}),
    v=>{const base=parseBase(String(v));if(!base)throw new Error('未知的频率基准');setFrequencyBase(scene,object,base);},{after:()=>{renderInspector();renderObjects();update();}});
  bindQuantity(fields,f,'inspector',key,()=>({name:'frequency-value',label:frequencyValueLabel(object),spin:true,inexact:true}),
    {read:()=>frequencyValue(object),write:(v,u)=>setFrequencyValue(scene,object,v,u as FrequencyDisplayUnit),
      units:()=>[...unitChoices(FREQUENCY_UNITS,'频率'),...(expressionBase(object.frequency!).kind==='absolute'?unitChoices(WAVELENGTH_UNITS,'波长'):[])]});
  // The absolute frequency the definition gives, in its natural unit; an absolute definition is it already.
  if(expressionBase(object.frequency!).kind!=='absolute')f.append(fieldRow('频率 ν',readout.readout.root));
  readout.show(anchorValue(objectAnchor(scene,object)),scene);
  const names=followers(scene,key).map(k=>objectOf(scene,k)?.name).filter((name):name is string=>!!name);
  if(names.length)f.append(element('p','note wrap form-note',`被 ${names.join('、')} 跟随`));
}
/** 初态 (ui-design.md §3): one description, edited here only -- a kind, then what that kind needs. */
// Four kinds do not fit the scene panel side by side: a combo box.
const initialKindBox=new ComboBox(picked=>{const kind=picked as InitialKind,levels=allLevels();applyInitial(startingSpec(kind,initialSpec(scene),levels));if(kind==='weights')void editInitialWeights();});
initialKindBox.root.classList.add('initial-kind');initialKindBox.setChoices(INITIAL_KINDS.map(([kind,words])=>[kind,words] as [Value,string]));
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
      initialTree??=new TreeCombo(id=>setInitialState(id));initialTree.root.id='initial-state-picker';initialTree.root.setAttribute('aria-label','初态');host.append(initialTree.root);
    }else if(spec.kind==='unpolarized')host.append(unpolarizedChoice.root);
    else if(spec.kind==='thermal'){
      const rows=form('initial-form');host.append(rows);
      bindQuantity(initialFields,rows,'initial','initial',()=>({name:'temperature',label:'温度 T',spin:true,inexact:true,description:'静态哈密顿量 H0 的 8 个基态本征态上的 Boltzmann 分布'}),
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
  const dialog=new Dialog('自定义初态'),grid=element('div','weights-grid'),inputs=new Map<string,HTMLInputElement>(),fractions=new Map<string,HTMLElement>();
  grid.append(element('span','weights-corner','m'),...[-3,-2,-1,0,1,2,3].map(m=>element('span','weights-head',signedInteger(m))));
  for(const [manifold,F] of [['ground',1],['ground',2],['D1',1],['D1',2],['D2',0],['D2',1],['D2',2],['D2',3]] as const){
    grid.append(element('span','weights-row',hyperfineLabel(manifold,F)));
    for(let m=-3;m<=3;m++){
      const cell=element('span','weights-cell');grid.append(cell);if(Math.abs(m)>F)continue;
      const id=`${manifold}-${F}-${m}`,input=element('input');input.type='text';input.inputMode='decimal';input.spellcheck=false;input.setAttribute('aria-label',`${idLabel(id)} 的权重`);
      input.value=weights[id]?String(Number(weights[id]!.toPrecision(12))):'';
      const share=element('span','weights-fraction');cell.append(input,share);inputs.set(id,input);fractions.set(id,share);
    }
  }
  const total=element('p','note wrap weights-total');
  dialog.content.append(element('p','note wrap','填写非负权重，按总和归一化；空白为 0。'),grid,total);
  dialog.addAction('取消','cancel');const ok=dialog.addAction('确定','ok','primary');
  const read=():Record<string,number>|undefined=>{let bad=false;const out:Record<string,number>={};
    for(const [id,input] of inputs){const text=input.value.trim(),value=text===''?0:Number(text),valid=Number.isFinite(value)&&value>=0;input.toggleAttribute('aria-invalid',!valid);if(!valid){bad=true;continue;}if(value>0)out[id]=value;}
    return bad?undefined:out;};
  const refresh=():void=>{const w=read(),sum=w?Object.values(w).reduce((s,v)=>s+v,0):0;
    for(const [id,share] of fractions)share.textContent=w&&sum>0&&w[id]?`${formatNumber(w[id]!/sum*100,{digits:3})}%`:'';
    ok.disabled=!w||!(sum>0);total.textContent=!w?'权重必须是非负数。':sum>0?`${Object.keys(w).length} 个态`:'至少一个态的权重为正。';};
  grid.addEventListener('input',refresh);refresh();
  const answer=dialog.open();inputs.values().next().value?.focus();
  if(await answer!=='ok')return;
  const chosen=read();if(chosen&&Object.keys(chosen).length)applyInitial({kind:'weights',weights:chosen});
}

/** σ⁻, π, σ⁺ of the actual polarization on the quantization axis: the total field, at zero
 * field the first field's reference axis (physics.ts composeMagneticField). */
function quantizationWords(a:Analysis):string{return a.fieldMagnitudeG>0?'总磁场 B':scene.fields[0]?`${scene.fields[0].name}的参考轴（B = 0）`:'+z（无磁场）';}
function polarizationBars(a:Analysis,l:Laser|undefined):string{const p=l?a.polarizations[l.id]:undefined;if(!p)return '';return `<span class="polarization-axis-label">相对${esc(quantizationWords(a))}</span>`+[[math('\\sigma^-'),p.minus],[math('\\pi'),p.pi],[math('\\sigma^+'),p.plus]].map(([label,v])=>`<div class="pol-row"><span>${label}</span><div class="bar-track"><span class="bar-fill" style="width:${Math.max(0,Math.min(100,Number(v)*100))}%"></span></div><strong>${esc(populationPercent(Number(v)))}</strong></div>`).join('');}


function paintStateBadges():void{
  if(view==='levels')alignLevelReadouts($('levels-chart'));
  document.querySelectorAll<HTMLElement>('.selection-index[data-badge-number]').forEach(host=>drawBadges(host,[[host.dataset.badgeNumber!,'scan']]));
  $('levels-chart').querySelectorAll<SVGGElement>('.state-selection-number').forEach(group=>{const holder=document.createElement('span');drawBadges(holder,[[group.dataset.badgeNumber!,'scan']]);const svg=holder.firstElementChild!;svg.setAttribute('x',group.dataset.badgeX!);svg.setAttribute('y',group.dataset.badgeY!);group.replaceChildren(svg);});
}
/** A transition's photon frequency ν₁₂ = |E₂ − E₁|/h (the pickers say absorption or emission);
 * `zeroField`: the same two states with no field and no light, the pair's default reference (ui-design.md §1.8). */
function photonValue(fromId:string,toId:string,zeroField=false):FrequencyValue|undefined{
  const read=zeroField?zeroFieldStateValue:stateValue,a=read(fromId,allLevels(),scene),b=read(toId,allLevels(),scene);return a&&b?photon(gap(a,b)):undefined;
}
/** The two-state readout (ui-design.md §1.8): ν₁₂ itself, then Δν = ν₁₂ − ν(参考) against the
 * frequency chosen beside it; by default the same two states at zero field, so Δν is what the
 * field and the lasers shown (显示光移) move this transition by. */
let pairValue:FrequencyValue|undefined,pairZeroField:FrequencyValue|undefined;
const pairFrequency=new FrequencyReadout('pair-frequency',readoutPrefs,{temperature:true,changed:()=>{}});
const pairReadout=new FrequencyReadout('pair',readoutPrefs,{
  bases:()=>frequencyBaseTree({absolute:'光频',absoluteText:'绝对',lasers:scene.lasers,references:scene.referenceFrequencies}),
  automatic:()=>({name:'零场 ν₁₂',value:pairZeroField}),
  changed:()=>renderResults(false),
});
const pairRow=element('div','pair-frequency'),pairPart=(...nodes:HTMLElement[])=>{const part=element('span','pair-part');part.append(...nodes);return part;};
const pairLabel=element('span','pair-label','ν₁₂'),shiftLabel=element('span','pair-label','Δν');
pairLabel.title='跃迁频率 |E₂ − E₁|/h';shiftLabel.title='ν₁₂ − ν(参考)：参考缺省为这两个态在零场（无磁场、无光移）下的 ν₁₂';
pairRow.append(pairPart(pairLabel,pairFrequency.readout.root,pairFrequency.unit.root),pairPart(shiftLabel,pairReadout.readout.root,pairReadout.unit.root,pairReadout.baseLabel,pairReadout.base!.root));
function showPair():void{pairFrequency.show(pairValue,scene);pairReadout.show(pairValue,scene);}
/** The state the actions act on: the one labelled 2, else the one labelled 1. */
function labelTarget():string|undefined{return stateLabels.second??stateLabels.first;}
/** The two-state readout: the states labelled 1 and 2 (each badge clears its label), and with
 * both ν₁₂, Δν, the coupling and the population of 2. */
function selectionReadout(a:Analysis,l:Laser|undefined):string{
  const from=stateLabels.first,to=stateLabels.second,target=labelTarget(),physical=!!target&&!!getLevel(target);
  const badge=(slot:LabelSlot,n:1|2)=>`<span class="selection-index${stateLabels[slot]?' set':''}" data-badge-number="${n}"${stateLabels[slot]?` data-clear-label="${slot}" role="button" tabindex="0" title="取消标记 ${n}"`:''}>${n}</span>`;
  const pickers=`<div class="selection-top"><div class="selection-pair"><div class="selection-endpoint">${badge('first',1)}<div id="label-first"></div></div><div id="label-swap"></div><div class="selection-endpoint">${badge('second',2)}<div id="label-second"></div></div></div><button class="quiet" id="clear-selection"${from||to?'':' disabled'}>清除</button></div>`;
  const actions=`<div class="selection-actions"><button class="quiet" id="use-as-initial"${physical?'':' disabled'}>设为初态</button><button class="quiet" id="monitor-selected"${[from,to].some(id=>id&&getLevel(id))?'':' disabled'}>观察布居</button><div class="mark-editor"><input id="mark-text" maxlength="32" aria-label="能级标记" placeholder="标记" value="${esc(target&&physical?scene.marks[target]??'':'')}"${physical?'':' disabled'}><button id="save-mark"${physical?'':' disabled'}>标记</button></div></div>`;
  pairValue=pairZeroField=undefined;
  // Without two states the readout keeps its rows, each value a dash in its slot: picking the pair fills them in
  // place and moves nothing (the panel never grows when a state is picked).
  const slot=(label:string,value:string,width:string,title='')=>`<span${title?` title="${title}"`:''}>${label} <b class="slot ${width}">${value}</b></span>`;
  if(!from||!to)return `${pickers}<div id="pair-frequency-slot"></div><div class="compact-readout">${slot('|d|','—','dipole')}<span>p₂ <b class="slot percent">—</b></span></div>${actions}`;
  const defined=a.spectroscopy?.status!=='unresolved';
  pairValue=defined?photonValue(from,to):undefined;pairZeroField=photonValue(from,to,true);
  const first=getLevel(from),second=getLevel(to);let coupling='';
  // Each reading in a slot as wide as its longest value, so none moves another.
  if(first&&second){const referenceLaser=selectedBeam(l)?l:scene.lasers[0],transition=defined&&referenceLaser?spectroscopyCoupling(a,referenceLaser,first.id,second.id):undefined;coupling=!defined?'<span>背景矩元未定义</span>':transition?(transition.allowed?slot('|d|',`${measuredNumber(Math.abs(transition.amplitudeCM)/1e-29,4)} × 10⁻²⁹ C·m`,'dipole','与所示背景能级使用同一基底的电偶极矩元')+(l&&selectedBeam(l)?slot(l.enabled?'Ω/2π':'Ω/2π（停用预览）',`${measuredNumber(transition.rabiMHz,4)} MHz`,'rabi'):''):'<span>E1 禁戒</span>'):'';}
  else coupling='<span>参考能级</span>';
  if(first&&second&&defined&&!scene.lasers.length){const bare=dipoleBetweenStates(first.id,second.id,a.fieldMagnitudeG);coupling=bare.allowed?slot('|d|',`${measuredNumber(Math.abs(bare.amplitudeCM)/1e-29,4)} × 10⁻²⁹ C·m`,'dipole','无光背景的磁场本征态偶极矩元'):'<span>E1 禁戒</span>';}
  const pop=populationSnapshot().populations?.[to];
  return `${pickers}<div id="pair-frequency-slot"></div><div class="compact-readout">${coupling}<span data-current-population ${pop===undefined?'hidden':''}>p₂ <b class="slot percent">${pop===undefined?'—':populationValue(pop)}</b></span></div>${actions}`;
}
/** Solver responses update scientific readouts without unmounting an operator's editor. */
function renderSelection(a:Analysis,l:Laser|undefined):void{
  const host=$('selection-readout'),key=JSON.stringify([stateLabels,scene.marks,scene.references.map(r=>[r.id,r.name])]),next=element('div');next.innerHTML=selectionReadout(a,l);
  if(host.dataset.selectionKey!==key){disposeTrees(host);host.innerHTML=next.innerHTML;host.dataset.selectionKey=key;bindSelection();$('pair-frequency-slot')?.replaceWith(pairRow);showPair();return;}
  if(!pairRow.isConnected)$('pair-frequency-slot')?.replaceWith(pairRow);
  showPair();
  const readout=host.querySelector('.compact-readout'),updated=next.querySelector('.compact-readout');if(readout&&updated&&readout.innerHTML!==updated.innerHTML)readout.innerHTML=updated.innerHTML;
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
function bindSelection():void{
  const groups=stateTree(allLevels(),scene.references);
  const picker=(slot:LabelSlot,host:string,words:string)=>{const tree=new TreeCombo(id=>applyLabels(withLabel(stateLabels,slot,id||undefined)));tree.setTree(groups,stateLabels[slot]??'','未标记');tree.root.setAttribute('aria-label',words);treeOwners.set(tree.root,tree);$(host).append(tree.root);};
  picker('first','label-first','标记 1 的态');picker('second','label-second','标记 2 的态');
  const swap=command('⇄',()=>applyLabels(swapLabels(stateLabels)),{role:'quiet',glyph:true,square:true,title:'交换 1 和 2'});swap.disabled=!stateLabels.first||!stateLabels.second;$('label-swap').append(swap.root);
  if($('clear-selection'))$('clear-selection').onclick=()=>applyLabels({});
  if($('use-as-initial'))$('use-as-initial').onclick=()=>{const l=getLevel(labelTarget()??'');if(l)setInitialState(l.id);};
  if($('save-mark'))$('save-mark').onclick=()=>{const id=labelTarget();if(id&&getLevel(id)){const v=$<HTMLInputElement>('mark-text').value.trim();if(v)scene.marks[id]=v;else delete scene.marks[id];update();}};
  if($('monitor-selected'))$('monitor-selected').onclick=()=>{const ids=labelled(stateLabels).map(l=>l.id).filter(id=>getLevel(id));dynamics().monitoredStateIds=[...new Set([...dynamics().monitoredStateIds,...ids])];dynamics().monitorMode='manual';controlsKey='';showView('dynamics');};
}
/** The table reads the two-state readout's base and unit (ui-design.md §1.8): the chosen base for
 * every row, or under the zero-field default each row against its own two states at zero field. Only components with Ω ≠ 0 are listed. */
type TransitionRow={id:string;from:string;to:string;emission:boolean;component:string;componentTip:string;componentWords:string;frequency:string;rabi:string;strength:number};
function transitionTable(transitions:Transition[]):{heading:string;rows:TransitionRow[]}{
  const listed=transitions.filter(t=>t.rabiMHz>0),ends=(t:Transition)=>transitionEndpoints(t,referenceStateId(scene.lasers.find(l=>l.id===t.laserId)))!;
  const fixed=pairReadout.fixedBase(scene),relative=fixed?.base.kind!=='absolute';
  const pref=pairReadout.chosenUnit(),unit:DetuningUnit=pref&&isDetuningUnit(pref)?pref:relative?'MHz':'THz';
  return {heading:fixed?readingHeading(fixed.base,scene,unit):`ν − ν(零场) / ${unit}`,rows:listed.map(t=>{
  const endpoints=ends(t),mixed=t.mixedPolarization===true,ν=photonValue(endpoints.fromId,endpoints.toId),origin=fixed?.value??photonValue(endpoints.fromId,endpoints.toId,true);
  return {id:t.id,from:endpoints.fromId,to:endpoints.toId,emission:endpoints.emission,
    component:mixed?'混合':math(t.q===-1?'\\sigma^-':t.q===0?'\\pi':'\\sigma^+'),
    componentTip:mixed?'混合背景态：多个球分量相干耦合':t.mLabelApproximate?`光场 q=${t.q}；mF 是混合本征态的主成分标签，标签之差不是严格的 ΔmF`:`光场 q=${t.q}；原子 Δm=${endpoints.deltaM}`,
    componentWords:mixed?'混合分量':t.q===-1?'sigma minus':t.q===0?'pi':'sigma plus',
    frequency:ν&&origin?formatNumber(inUnit(difference(ν,origin),unit),{digits:relative?9:12,signed:relative}):'—',rabi:measuredNumber(t.rabiMHz,4),strength:t.strength*t.weight};
})};}
/** 跃迁矩元 as a fluent TableView: its rows found by their transition and its two states (a click picks the pair,
 * as the arrows do), every column as wide as it declares. */
const markupCell=(html:()=>string)=>(cell:HTMLElement)=>{const markup=html();if(cell.dataset.markup!==markup){cell.dataset.markup=markup;cell.innerHTML=markup;}};
const transitionTable$=new TableView<TransitionRow>([
  {key:'route',title:'参考态 → 末态',left:true,grow:1,fit:'5P₃/₂ · F′=3 · m=−3 → 5P₃/₂ · F′=3 · m=−3',tip:row=>row.emission?'受激辐射':'吸收',
   control:(row,cell)=>markupCell(()=>`${stateCell(row.from)} → ${stateCell(row.to)}`)(cell)},
  {key:'component',title:'分量',fit:'混合',tip:row=>row.componentTip,control:(row,cell)=>{markupCell(()=>row.component)(cell);cell.setAttribute('aria-label',row.componentWords);}},
  {key:'frequency',title:'ν − ν(零场) / MHz',text:row=>row.frequency,fit:'−000 000 000.000 000 000'},
  {key:'rabi',title:'Ω/2π / MHz',text:row=>row.rabi,fit:'0000.000'},
  {key:'strength',title:'耦合强度',width:'calc(3 * var(--control))',tip:()=>'相对 D2 stretched cycling 跃迁的偶极强度，并乘当前偏振权重',
   control:(row,cell)=>markupCell(()=>`<div class="strength-cell"><span style="width:${Math.min(100,row.strength*100)}%"></span><small>${measuredNumber(row.strength,4)}</small></div>`)(cell)},
],row=>row.id);
transitionTable$.root.classList.add('transition-table');
transitionTable$.data=row=>({transition:row.id,fromState:row.from,toState:row.to});
// The arrows pick a row's pair as a click does (the click is the page's delegated one, by data-transition).
transitionTable$.chosen=id=>{const row=transitionRows.find(row=>row.id===id);if(row)applyLabels({first:row.from,second:row.to});};
let transitionRows:TransitionRow[]=[];

// ---------------------------------------------------------------- solver
/** The page whose results are shown: 详情 reads the last analysis page. */
function resultPage():View{return view==='details'?resultView:view;}
/** The page shows a trajectory: every page but the levels' long-time mode (p̄ alone). */
function showsTrajectory():boolean{return !(resultPage()==='levels'&&populationMode==='mean');}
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
  // A motion without a tweezer to hold the atom is not asked for (motion.ts motionRefusal).
  if(moving()&&motionRefusal(scene))return undefined;
  return plannedSolve(showsTrajectory(),{trajectory:!!shownTrajectory(),mean:!!cachedMean()},motionOn());
}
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
  const spectrum=resultPage()==='levels',key=JSON.stringify({kind:spectrum?'spectrum':'bare',fields:scene.fields,lasers:scene.lasers,initial:initialId(),excluded:spectrum?activeLaser()?.id:undefined});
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
    const oldReadout=$('selection-readout').querySelector<HTMLElement>('[data-current-population]');if(oldReadout){oldReadout.hidden=true;const value=oldReadout.querySelector('b');if(value)value.textContent='—';}
    root.dataset.populationFresh='false';if(latestAnalysis&&view==='levels')populationToolbar();
  }
}
/** The levels chart's populations and their hover words; a value outside its tolerance says its error and that
 * tolerance: the snapshot's own (a motion trajectory's p(t) is tested against 5%), p̄(T)'s ε. */
function paintLevelPopulations(snapshot:ReturnType<typeof populationSnapshot>):void{
  const result=currentResult();
  patchLevelPopulations($('levels-chart'),{populations:snapshot.populations,mean:meanPopulationsInView(),label:snapshot.label,meanLabel:meanSymbol(),initialId:singleInitialId(),
    note:snapshot.outside&&snapshot.tolerance!==undefined?exceedsNote(snapshot.error,snapshot.tolerance):snapshot.within&&snapshot.error!=null&&snapshot.tolerance!==undefined?`（估计误差 ${errorPercent(snapshot.error)}，高于 ${errorPercent(snapshot.tolerance)}，${WITHIN_BY_EVIDENCE}）`:'',
    meanNote:result?.mean.converged&&!result.mean.withinTolerance?exceedsNote(result.mean.estimatedError,POPULATION_TOLERANCE):''});
}
function refreshPopulationOnly():void{
  if(analysisError){refreshStatus();return;}
  if(view==='levels'){
    const snapshot=populationSnapshot();populationToolbar();paintLevelPopulations(snapshot);
    alignLevelReadouts($('levels-chart'));
    // The readout editor and its focusable state chips remain mounted.
    const p=$('selection-readout').querySelector<HTMLElement>('[data-current-population]'),value=stateLabels.second?snapshot.populations?.[stateLabels.second]:undefined;
    if(p){p.hidden=value===undefined;const b=p.querySelector('b');if(b)b.textContent=value===undefined?'—':populationValue(value);}
  }else if(view==='dynamics')renderDynamics(latestAnalysis);
  else if(view==='details')renderDetailsPage();
  renderedPopulationKey=shownKey();root.dataset.populationFresh=String(!!currentResult());root.dataset.populationPaintCount=String(++populationPaintCount);refreshStatus();
}
/** Every change solves automatically what the page shows and is not here: the mean at T in the
 * levels' long-time mode, else the trajectory, with its mean unless that is cached. A cached
 * mean is shown at once, with no request; a new duration or new samples with the mean cached ask
 * for the trajectory alone. Nothing is solved twice, or after 停止 for those inputs. */
function requestSolve():void{
  const kind=neededSolve(),key=requestKey(kind);
  if(!kind||key===stoppedKey||key===requestedKey)return;
  // A running request that brings what is missing goes on: another view or another T must not
  // cancel or repeat it (a mean run returns every T).
  const inputs=currentInputs();
  if(running&&covers(running.kind,running,kind,inputs))return;
  const submitted:Submitted={kind,inputs,epochs:{trajectory:trajectories.activate(inputs.trajectoryKey),mean:means.activate(inputs.meanKey)}},horizon=dynamics().meanHorizonUs;
  solver.cancel();requestedKey=key;requestedKind=kind;running={kind,...inputs};
  const revision=++solverRevision;clearTimeout(solverTimer);solverBusy=true;solverQueued=true;solverError='';
  const submittedScene=structuredClone(scene),submittedSettings=structuredClone(dynamics()),submittedAt=performance.now();
  const stillCurrent=()=>revision===solverRevision;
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
      solverBusy=false;running=undefined;refreshPopulationOnly();
    }catch(e){if(!stillCurrent())return;keepLastCheckpoint('failed');course=undefined;solverBusy=false;running=undefined;solverError=message(e);refreshPopulationOnly();}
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
 * stand; other inputs solve again. */
function stopSolve():void{
  if(!currentSolverBusy())return;
  keepLastCheckpoint('stopped');cancelObsoleteSolve();const key=requestKey(neededSolve());stoppedKey=key;requestedKey=key;
  if(view==='dynamics')renderDynamics(latestAnalysis);else refreshPopulationOnly();
  refreshStatus();
}
/** What the page shows: the mean at T alone in the levels' long-time mode, else the trajectory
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
/** The populations the levels chart is coloured by, what they are, and their estimated error with the tolerance it
 * is tested against: p̄(T)'s (ε), or the chosen sample's (the trajectory's own, `resultTolerance`). */
function populationSnapshot():{populations?:Record<string,number>;label:string;timeUs?:number;error?:number|null;outside?:boolean;within?:boolean;tolerance?:number;loss?:number}{
  const result=currentResult();
  if(!result)return {label:currentSolverBusy()?'计算中':'待计算'};
  if(populationMode==='mean'){const populations=meanPopulationsInView(),s=result.mean;return s?.converged&&s.populations?{populations,label:populations?meanSymbol(result):'当前背景布居未定义',error:s.estimatedError,outside:!s.withinTolerance,tolerance:POPULATION_TOLERANCE}:{label:`${meanName()}未解析`};}
  const index=populationTimeIndex<0?result.timesUs.length-1:Math.min(populationTimeIndex,result.timesUs.length-1),timeUs=result.timesUs[index]??0;
  const tolerance=resultTolerance(result),error=sampleErrors(result)?.[index],beyond=sampleBeyond(result)[index]===true;
  const accuracy=error===undefined?{}:{error,outside:beyond,within:!beyond&&error>tolerance,tolerance};
  // A motion result's populations are those of the atom still held; 丢失 is the rest.
  const loss=result.motion?{loss:result.motion.lossProbability[index]!}:{};
  // p(t) is in the model basis; on the chart's states it reads by id only while the bases'
  // difference stays within the population accuracy (population-basis.ts).
  const basisError=resultPage()==='levels'?timeBasisError(result):0;
  if(!(basisError<=POPULATION_TOLERANCE))return {label:'p(t) 未着色：模型基与能级图的基相差过大',timeUs};
  return {populations:Object.fromEntries(Object.entries(result.populations).map(([id,values])=>[id,values[index]??0])),label:`p(${formatNumber(timeUs,{digits:4})} μs)${basisError>1e-6?` · 基差 ≤ ${formatNumber(basisError,{digits:2})}`:''}`,timeUs,...accuracy,...loss};
}
/** How much carrying the result's p(t) over to the chart's states by id can change them. */
const basisErrors=new WeakMap<object,{analysis:Analysis;error:number}>();
function timeBasisError(result:DynamicsResult,a=latestAnalysis):number{
  const saved=basisErrors.get(result);if(saved?.analysis===a)return saved.error;
  const error=idMappingError(result.states,allLevels(a));basisErrors.set(result,{analysis:a,error});return error;
}
/** 计算详情 on 详情: the solve's numbers, its methods and assumptions. */
function solverDetails():string{
  const result=currentResult(),error=currentSolverError();
  const readout=(label:string,value:string)=>`<span class="field-label">${label}</span><span class="readout-edit">${esc(value)}</span>`;
  const small=(value:number)=>formatNumber(value,{digits:2});
  const accuracy=result?.populationAccuracy,motion=result?.motion;
  const rows=result?[
    readout('求解耗时',formatElapsed(result.metrics.totalMs)),readout('含通信',formatElapsed(currentRecord()?.wallMs??solverWallMs)),
    // A motion result: the device it ran on (and why, when it fell back), its trajectories and time step.
    ...(motion?[readout('计算设备',motion.device.toUpperCase()),...(motion.deviceNote?[`<p class="horizon-note">${esc(motion.deviceNote)}</p>`]:[]),
      readout('轨迹',`${motion.trajectories} 条 · 时间步长 ${withUnit(motion.timeStepUs,'μs',{digits:3})}`)]:[]),
    ...(accuracy?[readout('布居误差估计',accuracy.status==='estimated-partial'?`最大 ${small(accuracy.estimatedMaximumError)}，部分时刻超过目标 ${small(accuracy.requestedTolerance)}`:accuracy.estimatedMaximumError>accuracy.requestedTolerance?`最大 ${small(accuracy.estimatedMaximumError)}（高于目标 ${small(accuracy.requestedTolerance)}），${WITHIN_BY_EVIDENCE}`:`≤ ${small(accuracy.estimatedMaximumError)}（目标 ${small(accuracy.requestedTolerance)}）`)]:[]),
    ...(accuracy?.status==='estimated-partial'?[`<p class="horizon-note">${esc([trajectorySentence(result),accuracy.reason?solverText(accuracy.reason):''].filter(Boolean).join('。'))}</p>`]:[]),
    ...(result.mean.converged&&result.mean.estimatedError!==null?[readout('长期布居误差估计',result.mean.withinTolerance?`≤ ${small(result.mean.estimatedError)}（目标 ${small(POPULATION_TOLERANCE)}）`:`${small(result.mean.estimatedError)}，超过目标 ${small(POPULATION_TOLERANCE)}`)]:[]),
    readout('概率守恒误差',small(result.validation.maxTraceError)),readout('最小布居',small(result.validation.minPopulation)),
    // p̄(T) at a T shorter than this is still relaxing.
    ...(result.mean?.slowestRelaxationUs!=null?[readout('最慢弛豫时间',(()=>{const unit=timeDisplayUnit(result.mean.slowestRelaxationUs!);return withUnit(result.mean.slowestRelaxationUs!*unit.factor,unit.name,{digits:3});})())]:[]),
    // Its approximation ledger: the approximations' totals against their targets, and whether
    // an output's total error exceeds a target (`flagged`).
    // The largest item on a line of its own: its label is a sentence of the engine's, longer than a readout's row.
    ...(motion?[readout('近似误差',approximationTotal(motion.approximations)),...largestApproximation(motion.approximations),
      ...(motion.approximations.flagged?[`<p class="horizon-note">${esc(motion.approximations.flagged)}</p>`]:[]),
      // What the setup's initial ensemble leaves out: true of the setup, no error of the solve's, so no warning; beside the ledger.
      ...(motion.approximations.note?[`<p class="ledger-note">${esc(motion.approximations.note)}</p>`]:[])]:[]),
  ].join(''):'';
  const notes=result?[...(result.method?[`时间演化：${solverText(result.method)}`]:[]),...(result.mean.method?[`长期布居：${solverText(result.mean.method)}`]:[]),...(result.mean.reason?[solverText(result.mean.reason)]:[]),...result.assumptions.map(labelStateIds)]:[];
  return `<section class="solver-details"><h4>计算详情</h4>${error?`<p class="solver-error">${esc(solverText(error))}</p>`:''}${result?`<div class="form solver-readouts">${rows}</div>${motion?approximationLedger(motion.approximations):''}${notes.map(text=>`<p>${esc(text)}</p>`).join('')}`:'<p>没有当前参数的求解结果。</p>'}${failureRecords.length?'<button data-export-solver-failures>导出失败记录</button>':''}</section>`;
}
/** A ledger's largest item -- its first --, named by its `label`, on a line of its own (none in an empty ledger). */
function largestApproximation(ledger:ApproximationLedger):string[]{
  const [largest]=ledger.items;
  return largest?[`<p class="ledger-note">最大一项：${esc(largest.label)} ${errorPercent(largest.estimate)}</p>`]:[];
}
/** A motion result's approximation ledger (solver-types.ts ApproximationLedger): each approximation, its estimated
 * error and what the engine did about it, from the largest down as the engine lists them, at the column's one
 * precision (accuracy.ts `ledgerRows`).
 * The items that read zero there close the table in one line: their number, the half unit of the last place they
 * all lie under, and the largest of them. The totals above are the engine's; nothing is summed here. */
function approximationLedger(ledger:ApproximationLedger):string{
  const {places,listed,rest}=ledgerRows(ledger.items),[largest]=rest;
  ledgerShown=listed.map((item,at)=>({key:String(at),label:item.label,error:`${formatNumber(item.estimate*100,{places})}%`,action:item.action}));
  const closing=largest?`<p class="note wrap ledger-rest">${rest.length} 项各不到 ${formatNumber(.5*10**-places,{digits:1})}%，不逐项列出；其中最大的一项：${esc(largest.label)}，${errorPercent(largest.estimate)}</p>`:'';
  return ledger.items.length?`<div class="ledger-slot"></div>${closing}`:'';
}
/** The ledger as a fluent TableView (read only), mounted in its slot once 详情's markup is in. */
type LedgerRow={key:string;label:string;error:string;action:string};
let ledgerShown:LedgerRow[]=[];
const ledgerTable$=new TableView<LedgerRow>([
  {key:'label',title:'近似',left:true,grow:2,text:row=>row.label,tip:row=>row.label},
  {key:'error',title:'估计误差',text:row=>row.error,fit:'000.000%'},
  {key:'action',title:'处理',left:true,grow:3,text:row=>row.action,tip:row=>row.action},
],row=>row.key);
ledgerTable$.root.classList.add('ledger-table');
/** 详情's first section: what is computed now -- the quantization axis, the levels chart's scope,
 * the sampling and the solve; then the definitions and the model, written once. */
function renderDetailsPage():void{
  const a=latestAnalysis,result=currentResult(),scope=resultPage()==='levels'?levelScope():[];
  const axis=a?.fieldAxis,angle=(deg:number)=>`${formatNumber(deg,{places:2})}°`;
  const field=!a?'':a.fieldMagnitudeG>0?`量子化轴：总磁场 |B| = ${withUnit(a.fieldMagnitudeG,'G',{digits:6})}，方向 θ ${angle(axis!.thetaDeg)}、φ ${angle(axis!.phiDeg)}。`
    :scene.fields[0]?`总磁场为零：量子化轴取第一个磁场「${scene.fields[0].name}」的参考轴，θ ${angle(axis!.thetaDeg)}、φ ${angle(axis!.phiDeg)}。`:'没有磁场：量子化轴取 +z。';
  const sampling=result&&result.timesUs.length>1?[populationSamplingInfo(result),'布居演化在模型基中：静态 H0 的本征态，标签为重叠最大的磁场本征态。']:[];
  const outside=scopeNotes.map(note=>`超出模型范围（结果照常给出）：${note.text}`);
  const motion=dynamics().motion,temperature=motionTemperatureReading(motion),tweezer=tweezerOf(scene);
  const motionLines=[!motion.enabled?'运动已关闭：时间演化只计算内态，原子静止于焦点。':motionRefusal(scene)||
    `运动：光镊「${tweezer!.name}」中的单个原子在三维中运动（半经典），初始温度 ${withUnit(temperature.value,temperature.unit,{digits:6})}；原子的质心是经典质点，内态按量子跳跃演化。偏振梯度冷却的温度偏低（点粒子模型的限制，见下面“运动”的适用范围）；各轴 k_BT < ${SEMICLASSICAL_REGIME}ħω 的时刻在验证范围之外，仅供参考。能级图的长期布居 p̄(T) 是原子静止于焦点时内态的长期布居。`];
  const markup=`<section class="details-current"><h3>当前计算</h3>${[field,...motionLines,...outside,...scope,...sampling].map(line=>`<p>${esc(line)}</p>`).join('')}${solverDetails()}</section>`;
  const host=$('details-current');if(host.dataset.markup!==markup){host.dataset.markup=markup;host.innerHTML=markup;}
  const ledgerSlot=host.querySelector('.ledger-slot');
  if(ledgerSlot){if(ledgerTable$.root.parentElement!==ledgerSlot)ledgerSlot.replaceChildren(ledgerTable$.root);ledgerTable$.setRows(ledgerShown,null);}
  const notes=$('details-static');if(!notes.childElementCount)notes.innerHTML=definitionNotes()+modelNotes();
}

// The levels page's population row: what the cards are coloured by, the scale and the F totals.
// FluentComboBox: as wide as its widest choice, whichever is picked (a raw select was as wide as the picked one).
const populationModeBox=new ComboBox(value=>{populationMode=value as 'mean'|'time';update();});
const populationMode$=populationModeBox.root;populationMode$.id='population-mode';populationMode$.setAttribute('aria-label','能级布居着色');
/** The mode's choices, the long-time one named for what it is (a resting atom's p̄ while motion is on). */
function showPopulationModes(meanText:string):void{populationModeBox.setChoices([['mean',meanText],['time','指定时刻 p(t)']]);populationModeBox.value=populationMode;}
/** p̄(T)'s time T: 1 s · 100 ms (in the toolbar beside the mode; there is no t → ∞). p̄(T) is the
 * population at t = T with only the fast oscillations around T averaged out, not an average over
 * 0–T. A mean run returns both, so changing T shows the other from the cache. */
const HORIZONS:[string,number][]=[['1e6',1e6],['1e5',1e5]];
const meanHorizon=new Segmented(value=>{dynamics().meanHorizonUs=HORIZONS.find(([key])=>key===value)![1];meanHorizon.setCurrent(value);update();});
meanHorizon.setChoices(HORIZONS.map(([key,us])=>[key,horizonText(us)]));meanHorizon.root.setAttribute('aria-label','长期布居的时刻 T');meanHorizon.root.title='p̄(T)：时刻 T 的布居，只平均掉快振荡，不是 0 到 T 的平均';meanHorizon.root.classList.add('mean-horizon');
function horizonText(us:number):string{return us===1e6?'1 s':us===1e5?'100 ms':durationText(us);}
/** The name of the long-time population a result holds: p̄ at the horizon it was solved at (the
 * solver's echo). While no converged mean is here (pending, refused or unresolved), the horizon
 * being asked for. */
function meanSymbol(result=currentResult()):string{const mean=result?.mean;return `p̄(${horizonText(mean?.converged&&mean.horizonUs!==undefined?mean.horizonUs:dynamics().meanHorizonUs)})`;}
const populationTime=element('input');populationTime.type='range';populationTime.id='population-time';populationTime.setAttribute('aria-label','布居时间');
populationTime.oninput=()=>{populationTimeIndex=Number(populationTime.value);update();};
const populationTimeValue=element('span','population-time-value');populationTimeValue.id='population-time-value';
const populationLegend=element('span','population-scale');populationLegend.setAttribute('aria-label','固定布居色标 0 至 100%');
populationLegend.append(element('span','scale-end','0'),element('span','scale-bar'),element('span','scale-end','100%'));
const populationTotals=element('span','population-data');populationTotals.id='population-data';
/** Shown in place of the totals when p(t) cannot colour the chart. */
const populationNote=element('span','population-note');
/** The coloured populations' estimated error when it exceeds the tolerance: they are shown, marked. */
const populationAccuracy=element('span','population-accuracy');populationAccuracy.hidden=true;
$('population-toolbar').append(populationMode$,meanHorizon.root,populationTime,populationTimeValue,populationAccuracy,populationLegend,populationTotals,populationNote);
function populationToolbar():void{
  const snap=populationSnapshot(),result=currentResult(),p=snap.populations;
  if(populationMode$.value!==populationMode)populationMode$.value=populationMode;
  // With motion on p̄(T) is the internal state's, the atom at rest at the focus: named so.
  const meanText=motionOn()?'静止原子 p̄':'长期布居 p̄';showPopulationModes(meanText);
  populationMode$.title=motionOn()?'静止原子 p̄：原子静止于光镊焦点时内态的长期布居（运动只进入时间演化）':'';
  meanHorizon.setCurrent(HORIZONS.find(([,us])=>us===dynamics().meanHorizonUs)![0]);
  const timed=populationMode==='time'&&!!result;populationTime.hidden=!timed;populationTimeValue.hidden=!timed;
  if(timed){const max=String(result.timesUs.length-1),value=String(populationTimeIndex<0?result.timesUs.length-1:Math.min(populationTimeIndex,result.timesUs.length-1));if(populationTime.max!==max)populationTime.max=max;if(populationTime.value!==value)populationTime.value=value;populationTimeValue.textContent=durationText(snap.timeUs??0,dynamics().durationUnit);}
  const sum=(filter:(id:string)=>boolean)=>p?Object.entries(p).reduce((total,[id,value])=>total+(filter(id)?value:0),0):undefined;
  const f1=sum(id=>/^ground-1-/.test(id)),f2=sum(id=>/^ground-2-/.test(id)),pe=sum(id=>!id.startsWith('ground-'));
  // Each total in a slot as wide as 100.00%, so a total of another length moves nothing.
  const markup=`<span class="population-total">F=1 <b class="slot percent">${populationPercent(f1)}</b></span><span class="population-total">F=2 <b class="slot percent">${populationPercent(f2)}</b></span><span class="population-total">激发态 <b class="slot percent">${populationPercent(pe)}</b></span>`+
    (p&&snap.loss!==undefined?`<span class="population-total">${LOSS_CURVE.label} <b class="slot percent">${populationPercent(snap.loss)}</b></span>`:'');
  if(populationTotals.innerHTML!==markup)populationTotals.innerHTML=markup;
  const uncoloured=!!result&&!p&&populationMode==='time';populationNote.textContent=uncoloured?snap.label:'';populationNote.hidden=!uncoloured;
  // Marked where the solver judged the sample beyond its tolerance; an estimate above it judged within shown as it reads,
  // and why it stands (the semiclassical motion's statistics' evidence over all its samples together).
  const tolerance=p&&(snap.outside===true||snap.within===true)?snap.tolerance:undefined,marked=tolerance!==undefined&&snap.outside===true,shown=tolerance!==undefined;
  const words=!shown?'':`${marked?'⚠ ':''}估计误差 ${snap.error==null?'未知':errorPercent(snap.error)}`;
  if(populationAccuracy.textContent!==words)populationAccuracy.textContent=words;populationAccuracy.hidden=!shown;
  populationAccuracy.title=!shown?'':marked?`${snap.label} 的估计误差超过 ${errorPercent(tolerance)}；能级仍按算出的布居着色`:`${snap.label} 的估计误差高于 ${errorPercent(tolerance)}，${WITHIN_BY_EVIDENCE}`;
}

// ---------------------------------------------------------------- 布居演化
function renderDynamicsControls(a:Analysis):void{
  const d=dynamics(),enabled=drivingLasers(scene);
  const states=allLevels(a);d.monitoredGroupIds??=[];
  if(!states.some(l=>l.id===d.initialStateId))d.initialStateId=initialId();d.monitoredStateIds=d.monitoredStateIds.filter(id=>states.some(l=>l.id===id));
  // One line, eliding when the title row is narrow; the whole list in its tooltip (v3 ElidedLabel).
  setElided($('dynamics-beams'),enabled.length?`驱动：${enabled.map(l=>l.name).join(' + ')}`:'驱动：无光束');
  const key=JSON.stringify({states:states.map(l=>l.id),motion:motionOn()}),parent=$('dynamics-controls');
  if(key===controlsKey){
    refreshFields(dynamicsFields);fitDynamicsForms(parent);
    parent.querySelectorAll<HTMLButtonElement>('[data-monitor-group]').forEach(input=>setChecked(input,d.monitoredGroupIds!.includes(input.dataset.monitorGroup!)));
    parent.querySelectorAll<HTMLButtonElement>('[data-monitor]').forEach(input=>setChecked(input,d.monitoredStateIds.includes(input.dataset.monitor!)));
    const count=parent.querySelector('.monitor-count');if(count)count.textContent=`${populationDisplayIds(d).length} 条`;
    monitorAll.disabled=d.monitoredStateIds.length===states.length;monitorNone.disabled=populationDisplayIds(d).length===0;
    return;
  }
  controlsKey=key;const monitorsWereOpen=parent.querySelector<HTMLDetailsElement>('.monitor-controls')?.open??false;disposeTrees(parent);parent.replaceChildren();dynamicsFields.clear();
  const time=form('dynamics-config'),curves=form('dynamics-config'),motion=form('dynamics-config');parent.append(time,curves,motion);
  const after=()=>update();
  bindQuantity(dynamicsFields,time,'dynamics','dynamics',()=>({name:'duration',label:'时长',spin:true,inexact:true}),
    {read:()=>durationReading(d),write:(v,u)=>setDuration(d,v,u as DurationUnit),units:()=>unitChoices(DURATION_UNITS,'时间')},after);
  bindField(dynamicsFields,time,'dynamics',()=>({name:'samples',label:'采样点数',kind:'integer',value:d.samples,minimum:2,maximum:MAXIMUM_SAMPLES,step:1}),v=>{const n=Number(v);if(!Number.isInteger(n))throw new Error('采样点数必须为整数');if(n<2||n>MAXIMUM_SAMPLES)throw new Error(`采样点数应为 2 至 ${MAXIMUM_SAMPLES}`);d.samples=n;},{after});
  bindField(dynamicsFields,curves,'dynamics',()=>({name:'monitor-mode',label:'显示曲线',kind:'choice',segmented:true,choices:[['auto','初末各 3 态'],['manual','手动选择']],value:d.monitorMode??'auto'}),v=>{d.monitorMode=v as 'auto'|'manual';if(v==='auto')d.monitoredGroupIds=[];else parent.querySelector<HTMLDetailsElement>('.monitor-controls')!.open=true;},{after});
  // 运动 (on by default): the atom in the tweezer moving in 3D, its initial temperature and the device
  // it is solved on, kept while off.
  bindField(dynamicsFields,motion,'motion',()=>({name:'motion',label:'运动',kind:'boolean',value:motionOn(),
    description:'光镊中单个原子的三维运动与内态一起演化（半经典）：给出各态与丢失的概率、温度、n̄ 以及动量与位置分布。关闭时只计算内态，原子静止于焦点。'}),
    v=>{dynamics().motion.enabled=v===true;},{after});
  if(motionOn()){
    const settings=()=>dynamics().motion;
    bindQuantity(dynamicsFields,motion,'motion','motion',()=>({name:'temperature',label:'初始温度',spin:true,inexact:true,description:'初态的运动温度 T（各轴相同）：初态势阱中束缚原子的降低的等温分布 f ∝ e^(−E/k_BT) − 1；阱深比 k_BT 大得多时即动量为 Maxwell 分布、位置为 Boltzmann 分布，浅阱里动能温度低于 T；各轴再按谐振子的热 Wigner 分布放大。内态为场景的初态'}),
      {read:()=>motionTemperatureReading(settings()),write:(v,u)=>setMotionTemperature(settings(),v,u as TemperatureUnit),units:()=>unitChoices(TEMPERATURE_UNITS,'温度')},after);
    bindField(dynamicsFields,motion,'motion',()=>({name:'device',label:'计算设备',kind:'choice',segmented:true,choices:[['gpu','GPU'],['cpu','CPU']],value:settings().device,
      description:'运动在哪里计算。本版本只在处理器（CPU）上计算：选 GPU 时同样在 CPU 上计算，状态栏写明。'}),v=>{settings().device=v as MotionDevice;},{after});
  }
  const monitors=element('details','monitor-controls');monitors.open=monitorsWereOpen;
  const summary=element('summary');summary.append(element('span','monitor-title','观察曲线'),element('span','monitor-count',`${populationDisplayIds(d).length} 条`),element('span','spacer'),monitorAll.root,monitorNone.root);
  monitors.append(summary);const list=element('div','monitor-tree');monitors.append(list);parent.append(monitors);
  monitorAll.disabled=d.monitoredStateIds.length===states.length;monitorNone.disabled=populationDisplayIds(d).length===0;
  // A derived curve: an F group's sum, or with motion 丢失.
  const curveBox=(id:string,label:string)=>{const box=checkBox(label,on=>{d.monitorMode='manual';d.monitoredGroupIds=on?[...d.monitoredGroupIds!,id]:d.monitoredGroupIds!.filter(g=>g!==id);update();});box.dataset.monitorGroup=id;box.classList.add('monitor-option');setChecked(box,d.monitoredGroupIds!.includes(id));return box;};
  const groupBox=(group:typeof POPULATION_GROUPS[number],label=group.label)=>curveBox(group.id,label);
  list.append(groupBox(POPULATION_GROUPS.find(g=>g.id==='F:excited')!),...motionOn()?[curveBox(LOSS_CURVE.id,`${LOSS_CURVE.label}（原子离开光阱）`)]:[]);
  for(const branch of stateTree(states)){
    const section=element('details','monitor-manifold');section.open=branch.heading==='5S₁/₂';section.append(element('summary','',branch.heading));
    for(const F of branch.children??[]){const rowNode=element('div','monitor-f-row');const ids=F.leaves.map(l=>l.key),group=POPULATION_GROUPS.find(g=>g.members.length===ids.length&&g.members.every(id=>ids.includes(id)))!;rowNode.append(groupBox(group,`${F.heading} 总布居`));const choices=element('div','monitor-list');
      for(const leaf of F.leaves){const box=checkBox(leaf.label,on=>{d.monitorMode='manual';d.monitoredStateIds=on?[...d.monitoredStateIds,leaf.key]:d.monitoredStateIds.filter(id=>id!==leaf.key);update();});box.dataset.monitor=leaf.key;box.classList.add('monitor-option');box.setAttribute('aria-label','观察 '+leaf.text);setChecked(box,d.monitoredStateIds.includes(leaf.key));choices.append(box);}
      rowNode.append(choices);section.append(rowNode);
    }list.append(section);
  }
  fitDynamicsForms(parent);
}
/** The settings forms' label columns and unit pickers, measured at the window's scale now: a window
 * that grows across a scale step widens its labels' words. */
function fitDynamicsForms(parent:HTMLElement):void{
  requestAnimationFrame(()=>{for(const settings of parent.querySelectorAll<HTMLElement>('.dynamics-config')){shareLabelColumn(settings);alignUnitPickers(settings);}});
}
const monitorAll=command('全部磁子能级',()=>{const d=dynamics();d.monitorMode='manual';d.monitoredStateIds=allLevels().map(state=>state.id);update();},{role:'quiet'});monitorAll.root.id='monitor-all';
const monitorNone=command('清空',()=>{const d=dynamics();d.monitorMode='manual';d.monitoredStateIds=[];d.monitoredGroupIds=[];update();},{role:'quiet'});monitorNone.root.id='monitor-none';
/** 动量分布 and 位置分布: the last time is always drawn; 对比时刻 adds one of the listed times before it. */
const distributionCompare=checkBox('对比时刻',on=>{motionCompare=on?0:undefined;update();});distributionCompare.id='distribution-compare';
const distributionTime=element('input');distributionTime.type='range';distributionTime.id='distribution-time';distributionTime.setAttribute('aria-label','对比的时刻');
distributionTime.oninput=()=>{motionCompare=Number(distributionTime.value);update();};
const distributionTimeValue=element('span','population-time-value');distributionTimeValue.id='distribution-time-value';
/** A result's distributions are along one of its axes at a time (an index into MOTION_AXES). */
let distributionAxis=0;
const distributionAxisControl=new Segmented(value=>{distributionAxis=Number(value);update();});
distributionAxisControl.setChoices(MOTION_AXES.map((axis,k)=>[String(k),axis]));
distributionAxisControl.root.id='distribution-axis';distributionAxisControl.root.setAttribute('aria-label','分布的坐标轴');
$('motion-toolbar').append(distributionAxisControl.root,distributionCompare,distributionTime,distributionTimeValue);
/** The toolbar of the distributions drawn, listed at `listed`'s samples: the axis they are along,
 * and 对比时刻 when a time before the last is listed. */
function distributionToolbar(listed:Pick<Distributions,'samples'>|undefined,timesUs:readonly number[]):void{
  const earlier=listed?listed.samples.length-1:0;$('motion-toolbar').hidden=!listed;
  distributionAxisControl.setCurrent(String(distributionAxis));
  distributionCompare.hidden=earlier<1;if(earlier<1){distributionTime.hidden=true;distributionTimeValue.hidden=true;return;}
  if(motionCompare!==undefined)motionCompare=Math.min(motionCompare,earlier-1);
  setChecked(distributionCompare,motionCompare!==undefined);
  distributionTime.hidden=motionCompare===undefined||earlier<2;distributionTimeValue.hidden=motionCompare===undefined;
  if(distributionTime.max!==String(earlier-1))distributionTime.max=String(earlier-1);if(distributionTime.value!==String(motionCompare??0))distributionTime.value=String(motionCompare??0);
  distributionTimeValue.textContent=motionCompare===undefined?'':durationText(timesUs[listed!.samples[motionCompare]!]!,dynamics().durationUnit);
}
/** A legend entry: a line in its colour and width (dashed when asked) and its words. */
function legendEntry(colour:string,words:string,dashed=false,width=2):string{
  return `<span class="population-legend"><svg width="18" height="6" aria-hidden="true"><line x1="0" y1="3" x2="18" y2="3" stroke="${colour}" stroke-width="${width}"${dashed?' stroke-dasharray="4 3"':''}/></svg>${esc(words)}</span>`;
}
function renderDynamics(a:Analysis):void{
  const d=dynamics(),raw=currentResult();
  // 初末各 3 态: the curves follow the result -- states, and with motion 丢失 among them.
  if((d.monitorMode??'auto')==='auto'){const recommended=recommendedCurves(raw,d.initialStateId);d.monitoredStateIds=recommended.filter(id=>id!==LOSS_CURVE.id);d.monitoredGroupIds=recommended.filter(id=>id===LOSS_CURVE.id);}
  renderDynamicsControls(a);const ids=populationDisplayIds(d),result=raw?withPopulationGroups(raw,d.monitoredGroupIds??[]):undefined;
  const labels=Object.fromEntries([...allLevels(a).map(l=>[l.id,stateText(l)]),...POPULATION_GROUPS.map(g=>[g.id,g.label]),[LOSS_CURVE.id,LOSS_CURVE.label]]);
  // A redraw of the same result (a resize, another scale or curve) keeps an open readout at its sample.
  const host=$('population-chart'),open=host.querySelector<HTMLElement>('.population-readout:not([hidden])')?.dataset.sampleIndex;
  unbindPopulation?.();unbindPopulation=undefined;
  // With motion: its refusal, or the chart its view asks for; every time view marks the samples
  // outside the validated regime (a reference only), and the caption says where the approximation
  // ledger is not kept.
  const shown=motionOn()?motionView:'populations',refusal=motionOn()?motionRefusal(scene):'',motion=raw&&raw.timesUs.length>1?raw.motion:undefined;
  const plotOptions={showTotalExcited:false,timeUnit:d.durationUnit,scale:populationScale,viewportWidth:host.clientWidth,initialId:singleInitialId(),meanLabel:meanSymbol(raw),
    ...(open===undefined?{}:{cursor:Number(open)})};
  const stopped=stoppedHere(),waiting=`<div class="empty-state">${currentSolverError()?esc(solverText(currentSolverError())):stopped?'计算已停止':'正在求解当前场景…'}</div>`;
  motionViewControl.root.hidden=!motionOn();motionViewControl.setCurrent(shown);keepPlace(populationScaleControl.root,shown==='populations');
  const distribution=shown==='momentum'||shown==='position'?shown:undefined;
  distributionToolbar(!refusal&&motion&&distribution?distributions(motion,distribution,distributionAxis):undefined,raw?.timesUs??[]);
  const reference=motion?.classical.map(inside=>!inside),referenceLegend=reference?.some(Boolean)?`<span class="population-legend accuracy-legend" title="${esc(REFERENCE_WORDS)}"><span class="accuracy-swatch reference-swatch" aria-hidden="true"></span>验证范围之外（k_BT &lt; ${SEMICLASSICAL_REGIME}ħω），仅供参考</span>`:'';
  const flagged=motion?.approximations.flagged,flaggedLegend=flagged?`<span class="population-legend flagged-legend">${esc(flagged)}</span>`:'';
  const marks=reference?{reference}:{};
  const caption=(markup:string)=>{if($('population-caption').innerHTML!==markup)$('population-caption').innerHTML=markup;};
  if(refusal){host.innerHTML=`<div class="empty-state error" role="alert">${esc(refusal)}</div>`;caption('');return;}
  if(shown==='temperature'){
    const series=motion&&motionSeries(motion);
    host.innerHTML=series?seriesChart(raw!.timesUs,series,d.durationUnit,marks):waiting;if(series)unbindPopulation=bindSeries(host,raw!.timesUs,series,d.durationUnit,marks);
    caption(!motion?'':MOTION_AXES.map(axis=>legendEntry(AXIS_INKS[axis],`${axis} 轴`)).join('')+legendEntry(TOTAL_INK,'总温度（三轴的平均）',false,TOTAL_WIDTH)+
      '<span class="population-legend">上：温度 T = m·Var(v)/k_B，悬停读数为 T ± 标准误差；下：n̄</span>'+referenceLegend+flaggedLegend);return;
  }
  if(shown==='velocity'){
    const series=motion&&velocitySeries(motion);
    host.innerHTML=series?seriesChart(raw!.timesUs,series,d.durationUnit,marks):waiting;if(series)unbindPopulation=bindSeries(host,raw!.timesUs,series,d.durationUnit,marks);
    caption(!motion?'':MOTION_AXES.map(axis=>legendEntry(AXIS_INKS[axis],`${axis} 轴`)).join('')+
      '<span class="population-legend">上：仍在光阱中的原子的平均速度 ⟨v⟩；下：推力 a = d⟨v⟩/dt（平均加速度）；悬停读数为值 ± 标准误差</span>'+referenceLegend+flaggedLegend);return;
  }
  if(distribution){
    // A listed time outside the validated regime is a reference only: said in its legend.
    const listing=motion&&distributions(motion,distribution,distributionAxis),last=listing?listing.samples.length-1:0,listed=listing?[last,...(motionCompare===undefined?[]:[motionCompare])]:[];
    const names=listing?listed.map(i=>{const sample=listing.samples[i]!,time=`t = ${durationText(raw!.timesUs[sample]!,d.durationUnit)}${reference?.[sample]?'（仅供参考）':''}`;
      return distribution==='momentum'?`${time} · T = ${formatNumber(motion!.temperatureUK[distributionAxis]![sample]!,{digits:4})} μK`:`${time} · 均方根位置 ${lengthText(rootMeanSquare(listing,i))}`;}):[];
    host.innerHTML=motion?distributionChart(motion,distribution,listed,distributionAxis):waiting;if(motion)unbindPopulation=bindDistribution(host,motion,distribution,listed,names,distributionAxis);
    caption(names.map((words,k)=>legendEntry(MOTION_INKS[k]!,words,k>0)).join('')+flaggedLegend);return;
  }
  const populationOptions={...plotOptions,...(reference?{reference}:{})};
  host.innerHTML=result&&result.timesUs.length>1?populationChart(result,ids,labels,populationOptions):result?.mean.converged?`<div class="empty-state"><div><p>长期布居 ${esc(meanSymbol(raw))}</p><div class="form solver-readouts">${ids.map(id=>`<span class="field-label">${esc(labels[id]??id)}</span><span class="readout-edit">${populationValue(result.mean.populations?.[id]??0)}</span>`).join('')}</div><p class="note">${currentSolverError()?'时间演化未完成':stopped?'时间演化已停止':'时间演化计算中…'}</p></div></div>`:waiting;
  if(result&&result.timesUs.length>1)unbindPopulation=bindPopulationChart(host,result,ids,labels,populationOptions);
  const tolerance=raw?resultTolerance(raw):POPULATION_TOLERANCE,errors=raw&&raw.timesUs.length>1?sampleErrors(raw):undefined,banded=!!errors&&!!raw&&outsideRuns(sampleBeyond(raw)).length>0;
  // The legend names the curves drawn: none until a result is here.
  const legend=!(result&&result.timesUs.length>1)?'':referenceLegend+flaggedLegend+(banded?`<span class="population-legend accuracy-legend"><span class="accuracy-swatch" aria-hidden="true"></span>估计误差 &gt; ${errorPercent(tolerance)}</span>`:'')+ids.map(id=>`<span class="population-legend"><svg width="18" height="5" aria-hidden="true"><line x1="0" y1="2.5" x2="18" y2="2.5" stroke="${populationColor(id)}" stroke-width="2"/></svg>${esc(labels[id]??id)}${id===singleInitialId()?'<span class="initial-tag">初态</span>':''}</span>`).join('');
  caption(legend);
}
/** The 沿 B shortcut the selected light's direction is now wears the active face. */
function refreshDirectionStates():void{
  const current=selection.kind==='laser'?scene.lasers.find(l=>l.id===selection.id):selection.kind==='field'?scene.fields.find(f=>f.id===selection.id):undefined;if(!current)return;
  if(actualDirection.isConnected)refreshDirection(current);
  const target=shortcutField(scene.fields,current.direction);
  for(const {command:action,mode} of directionCommands){
    action.disabled=!target;action.title=target?`链接到「${target.name}」的参考轴`:'没有磁场';
    action.setActive(!!target&&sameDirection(current.direction,shortcutDirection(target,mode)));
  }
}

/** The levels chart's tag: what the shown shift includes -- B and the lasers shown -- and, when a
 * shown laser is too close to resonance for a static shift, that warning alone. */
function shiftTag(a:Analysis):{tag:string;warning:string}{
  const background=a.spectroscopy?.backgroundLaserIds??[],names=background.map(id=>scene.lasers.find(l=>l.id===id)?.name??id);
  const tag=[...(a.fieldMagnitudeG>0?['B']:[]),...names].join(' + ')||'零场';
  if(a.spectroscopy?.status!=='unresolved')return {tag,warning:''};
  const close=background.map(id=>scene.lasers.find(l=>l.id===id)).filter((l):l is Laser=>!!l&&mixingOf(l)?.tooClose===true).map(l=>l.name);
  return {tag,warning:`光移未定义${close.length?`：${close.join('、')}离共振太近`:''}`};
}
/** What the levels chart is showing now: its model scope and warnings (详情). */
function levelScope():string[]{
  const a=latestAnalysis;if(!a)return [];
  return [a.spectroscopy?.modelScope,...(a.spectroscopy?.warnings??[])].filter((line):line is string=>Boolean(line)).flatMap(line=>line.split('\n'));
}
/** The lasers whose effect the model does not hold, each named with the reason (spectroscopy.ts
 * modelScope): a warning, not a refusal -- every result is computed and shown all the same. */
let scopeNotes:ScopeNote[]=[];
function renderScope(a:Analysis):void{
  try{scopeNotes=modelScope(scene,a);}catch(error){scopeNotes=[{laserIds:[],kind:'outside-resonance',text:message(error)}];}
  const markup=scopeNotes.length?`<span class="scope-head">超出模型范围（结果照常给出）：</span>${scopeNotes.map(note=>`<span class="scope-note" data-scope-kind="${note.kind}">${esc(note.text)}</span>`).join('')}`:'';
  if(scopeLine.dataset.markup!==markup){scopeLine.dataset.markup=markup;scopeLine.innerHTML=markup;setTitle(scopeLine,scopeLine.textContent??'');}
  showScope();
}
/** The band shows the scope notes while no course runs in it (they are said again in 详情). */
function showScope():void{scopeLine.hidden=!scopeNotes.length||!courseStrip.root.hidden;}
/** 方向与偏振's legend: |B| and each field, every beam in its colour; the selected beam's ∠(k, B)
 * and σ⁻/π/σ⁺ (as in the inspector), each number in a slot as wide as its longest value. */
function renderSpaceLegend(a:Analysis):void{
  const fields=scene.fields.filter(f=>f.enabled&&f.magnitudeG>0),zero=a.fieldMagnitudeG===0;
  // A reflection's swatch is dashed, as its beam is drawn.
  const swatch=(colour:string,thick=false,dashed=false)=>`<span class="legend-swatch${thick?' thick':''}" style="background:${dashed?`repeating-linear-gradient(90deg, ${colour} 0 3px, transparent 3px 5px)`:colour}"></span>`;
  const isSelected=(kind:'field'|'laser',id:string)=>selection.kind===kind&&selection.id===id;
  const items=[`<span class="legend-item total">${swatch('var(--field-ink)',true)}<span>${fields.length>1?'合成 B':'B'} <b class="slot field">${zero?'0 G':withUnit(a.fieldMagnitudeG,'G',{digits:4})}</b></span></span>`];
  if(fields.length>1)for(const f of fields)items.push(`<button class="quiet legend-item${isSelected('field',f.id)?' selected':''}" data-field-id="${esc(f.id)}">${swatch('var(--field-ink)')}<span>${esc(f.name)} <b class="slot field">${withUnit(f.magnitudeG,'G',{digits:4})}</b></span></button>`);
  for(const l of scene.lasers.filter(l=>l.enabled)){
    const p=a.polarizations[l.id],chosen=isSelected('laser',l.id),detail=chosen&&p?` · ∠(k, B) <b class="slot angle">${formatNumber(p.angleToBDeg,{places:1})}°</b> · σ⁻ <b class="slot percent">${populationPercent(p.minus)}</b> · π <b class="slot percent">${populationPercent(p.pi)}</b> · σ⁺ <b class="slot percent">${populationPercent(p.plus)}</b>`:'';

    const badge=l.id===scene.tweezerId?'<span class="tweezer-badge">光镊</span>':'';
    items.push(`<button class="quiet legend-item${chosen?' selected':''}" data-laser-id="${esc(l.id)}">${swatch(laserColour(scene,l.id),false,!!l.reflection)}<span>${esc(l.name)}${badge}${detail}</span></button>`);
  }
  const markup=items.join('');if($('space-legend').innerHTML!==markup)$('space-legend').innerHTML=markup;
}
function showAnalysisError(text:string):void{
  const markup=`<div class="empty-state error" role="alert">能级参数无效：${esc(text)}</div>`;
  if(view==='levels'){$('levels-chart').innerHTML=markup;$('selection-readout').hidden=true;$('population-toolbar').hidden=true;$('levels-details').replaceChildren();}
  else if(view==='dynamics'){unbindPopulation?.();unbindPopulation=undefined;$('population-chart').innerHTML=markup;$('population-caption').replaceChildren();$('motion-toolbar').hidden=true;}
  else if(view==='space'){spaceMount.remove();$('space-chart').innerHTML=markup;}
}

function renderResults(allowSolve=true):void{
  const focused=document.activeElement?.closest<HTMLElement>('[data-state],[data-laser-id],[data-transition]'),levelsChart$=$('levels-chart'),levelsDetails=$('levels-details');
  const focusHost=focused&&(levelsChart$.contains(focused)?levelsChart$:levelsDetails.contains(focused)?levelsDetails:undefined),focusAttribute=focused&&['data-state','data-laser-id','data-transition'].find(attr=>focused.hasAttribute(attr)),focusValue=focusAttribute?focused?.getAttribute(focusAttribute):undefined;
  if(tabs.currentKey!==view)tabs.setCurrent(view);
  invalidateObsoletePopulation();
  let a:Analysis;
  try{a=cachedAnalysis();latestAnalysis=a;analysisError='';stateLabels=keepLabels(stateLabels,id=>allLevels(a).some(state=>state.id===id)||!!scene.references.some(ref=>ref.id===id));}
  catch(error){analysisError=message(error);console.error(error);showAnalysisError(analysisError);setText('summary','—');refreshStatus();return;}
  refreshDirectionStates();refreshFields(inspectorFields);renderScope(a);
  const laser=activeLaser(view==='levels'?spectral:undefined),pol=laser?a.polarizations[laser.id]:undefined;
  manifoldFocus.setCurrent(spectral);root.dataset.view=view;
  if(view!=='space'&&spaceMount.isConnected)spaceMount.remove();
  if(view!=='dynamics'&&unbindPopulation){unbindPopulation();unbindPopulation=undefined;}
  if($('polarization-bars'))$('polarization-bars').innerHTML=polarizationBars(a,selection.kind==='laser'?scene.lasers.find(l=>l.id===selection.id):laser);
  if(selection.kind==='laser'){const l=scene.lasers.find(l=>l.id===selection.id);if(l&&laserReadout.readout.root.isConnected){try{laserReadout.show(laserValue(l),scene);}catch{laserReadout.show(undefined,scene);}}if(l&&mixingWarning.isConnected)refreshMixing(l);}
  if(selection.kind==='reference'){const r=scene.referenceFrequencies.find(r=>r.id===selection.id);if(r&&referenceReadout.readout.root.isConnected){try{referenceReadout.show(anchorValue(objectAnchor(scene,r)),scene);}catch{referenceReadout.show(undefined,scene);}}}
  const field=withUnit(a.fieldMagnitudeG,'G',{digits:4});
  // The header's summary: the field's magnitude last, so a value of another length moves nothing.
  const summary=(...parts:string[])=>setText('summary',parts.join(' · ')),fieldPart=`B ${field}`;
  if(view==='levels'){
    $('selection-readout').hidden=false;$('population-toolbar').hidden=false;
    populationToolbar();
    const initial=referenceStateId(laser),transitions=(a.spectroscopy?.status==='unresolved'?[]:[...incidentTransitions(a,initial,laser?.id,'D1'),...incidentTransitions(a,initial,laser?.id,'D2')]).sort((x,y)=>y.strength*y.weight-x.strength*x.weight),snapshot=populationSnapshot();
    const clockGap=a.spectroscopy?.status==='unresolved'?NaN:(a.ground.find(state=>state.id==='ground-2-0')!.energyMHz-a.ground.find(state=>state.id==='ground-1-0')!.energyMHz);
    summary(`钟跃迁 ${Number.isFinite(clockGap)?withUnit(clockGap/1000,'GHz',{places:6}):'未定义'}`,fieldPart);
    const {tag,warning}=shiftTag(a);setText('shift-tag',tag);$('shift-tag').title='能级图背景中的外场';setText('shift-warning',warning);$('shift-warning').hidden=!warning;
    renderSelection(a,laser);
    levelsChart$.innerHTML=levelsChart(scene,a,laser,{line:spectral,labelled:labelled(stateLabels),initialId:singleInitialId(),populations:snapshot.populations,meanPopulations:meanPopulationsInView(a),populationLabel:snapshot.label,viewportWidth:levelsChart$.clientWidth});
    // The cards' hover words say their populations (and an estimated error outside the tolerance) from the start.
    paintLevelPopulations(snapshot);
    const table=transitionTable(transitions);
    renderDetails('levels-details',`<details class="transition-disclosure"><summary>跃迁矩元 <span>${laser?esc(laser.name):spectral}</span></summary><div class="transition-slot"></div></details>`);
    const slot=$('levels-details').querySelector('.transition-slot');if(slot&&transitionTable$.root.parentElement!==slot)slot.replaceChildren(transitionTable$.root);
    transitionRows=table.rows;transitionTable$.titles({frequency:table.heading});transitionTable$.setRows(transitionRows,null);
  }else if(view==='dynamics'){summary(fieldPart);renderDynamics(a);}
  else if(view==='details'){summary(fieldPart);renderDetailsPage();}
  else{
    summary(fieldPart);
    spaceViews.setWithheld('k',!laser||!pol);
    const spaceSelection:SpaceSelection=selection.kind==='field'||selection.kind==='laser'?{kind:selection.kind,id:selection.id}:{kind:'none',id:''};
    const host=$('space-chart');if(!spaceMount.isConnected)host.replaceChildren(spaceMount);if(!spaceRenderer)spaceRenderer=renderSpace3D(spaceMount,scene,a,spaceSelection,{onViewChange:name=>{spaceView=name;spaceViews.setCurrent(name);}});else spaceRenderer.update(scene,a,spaceSelection);
    renderSpaceLegend(a);
  }
  paintStateBadges();renderCount++;renderedPopulationKey=shownKey();root.dataset.populationFresh=String(!!currentResult());refreshStatus();root.dataset.renderCount=String(renderCount);root.dataset.energyRenderedAt=String(performance.now());
  if(focusHost&&focusAttribute&&focusValue)focusHost.querySelector<HTMLElement>(`[${focusAttribute}="${CSS.escape(focusValue)}"]`)?.focus({preventScroll:true});
  if(allowSolve&&view!=='space')requestSolve();
}

// ---------------------------------------------------------------- the scene as a document
function replaceScene(next:Scene,text:string):void{
  unitDrafts.clear();fieldProblems.clear();solver.cancel();solverRevision++;clearTimeout(solverTimer);lastCheckpoint=undefined;course=undefined;requestedKey='';requestedKind=undefined;running=undefined;stoppedKey='';solverError='';solverBusy=false;solverQueued=false;controlsKey='';trajectories.clear();means.clear();
  disposeTrees($('levels-details'));$('levels-details').replaceChildren();$('selection-readout').dataset.selectionKey='';
  normalizeScene(next);scene=next;stateLabels=keepLabels(stateLabels,id=>!id.startsWith('reference-')||!!scene.references.some(r=>r.id===id));populationTimeIndex=-1;
  selection=firstObject(scene);
  renderInitial();renderObjects();renderInspector();markBaseline();update();note(text);
}
/** What a scene opens with selected: its first laser, else its first field. */
function firstObject(s:Scene):Selection{return s.lasers[0]?{kind:'laser',id:s.lasers[0].id}:s.fields[0]?{kind:'field',id:s.fields[0].id}:{kind:'none',id:''};}
/** Replacing a scene that holds edits asks first; nothing else keeps them. */
async function confirmReplace(action:string):Promise<boolean>{
  if(!sceneEdited())return true;
  return confirm('替换当前场景',`当前场景「${scene.name}」有修改。${action}会替换整个场景，且无法撤销；需要保留时请先导出。`,{confirmText:'替换',cancelText:'取消',kind:'warning'});
}
function showExamples():void{
  new Menu(EXAMPLES.map(example=>({label:example.label,action:()=>void loadExample(example.key)}))).openBelow(examplesCommand.root);
}
async function loadExample(key:string):Promise<void>{
  if(!await confirmReplace('加载示例'))return;
  // Every example is on D2 and opens on the dynamics page.
  const example=exampleScene(key);view='dynamics';resultView='dynamics';spectral='D2';replaceScene(example,`已加载示例「${example.name}」`);
}
function download(text:string,name:string):void{const url=URL.createObjectURL(new Blob([text],{type:'application/json'})),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function exportScene():void{const name=`${scene.name.replace(/[\\/:*?"<>|]/g,'_').slice(0,100)||'rb87-scene'}.json`;download(JSON.stringify(scene,null,2),name);markBaseline();note(`已导出场景、标记与动力学设置：${name}`);}
$<HTMLInputElement>('file-input').onchange=async event=>{
  const input=event.target as HTMLInputElement,file=input.files?.[0];if(!file)return;
  try{if(file.size>100_000)throw new Error('场景文件应小于 100 KB');const next=validateScene(JSON.parse(await file.text()));if(await confirmReplace('导入场景'))replaceScene(next,`已导入场景「${next.name}」`);}
  catch(error){note(`无法导入：${error instanceof Error?error.message:'场景无效'}`,'error');}
  finally{input.value='';}
};
/** A name edited in place (inline-name.ts): the scene's, 1 to 100 characters. */
function renameScene(name:string):string|void{
  if(!name||name.length>100){const problem='场景名称应包含 1 至 100 个字符';note(problem,'warning');return problem;}
  scene.name=name;renderObjects();refreshStatus();
}
function selectedObject():{name:string}|undefined{const lists={field:scene.fields,laser:scene.lasers,reference:scene.referenceFrequencies,level:scene.references};return selection.kind==='none'?undefined:(lists[selection.kind] as {id:string;name:string}[]).find(o=>o.id===selection.id);}
/** The selected object's name, 1 to 64 characters. */
function renameSelected(name:string):string|void{
  const object=selectedObject();if(!object)return;
  if(!name||name.length>64){const problem='名称应包含 1 至 64 个字符';note(problem,'warning');return problem;}
  object.name=name;renderObjects();update();
}

// ---------------------------------------------------------------- layout: CSS decides, the page asks it
function layoutMode():'wide'|'rail'|'narrow'{const mode=getComputedStyle(document.documentElement).getPropertyValue('--atom-layout').trim();return mode==='rail'||mode==='narrow'?mode:'wide';}
function syncLayout():void{
  const mode=layoutMode();
  if(mode!=='narrow')root.classList.remove('inspector-open');
  if(mode==='wide')root.classList.remove('scene-open');
  const compact=mode==='wide'?root.classList.contains('scene-collapsed'):!root.classList.contains('scene-open');
  root.classList.toggle('scene-compact',compact);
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
root.addEventListener('atom-select-laser',event=>{const id=(event as CustomEvent<{id:string}>).detail?.id;if(scene.lasers.some(l=>l.id===id))pick({kind:'laser',id});});root.addEventListener('atom-select-field',event=>{const id=(event as CustomEvent<{id:string}>).detail?.id;if(scene.fields.some(f=>f.id===id))pick({kind:'field',id});});
root.addEventListener('atom-select-none',()=>clearSelection());
/** Empty space: the levels chart's background, and the scene list where no object or control is. */
function emptySpace(target:Element):boolean{
  if(target.closest('#levels-chart'))return !target.closest('[data-state],[data-laser-id],[data-transition]');
  return !!target.closest('.scene-panel')&&!target.closest('.scene-object,button,select,input,label,a,.state-selector,[role=button]');
}
root.addEventListener('click',event=>{
  const target=event.target as Element;
  if(target.closest('[data-export-solver-failures]')){download(JSON.stringify(failureRecords,null,2),'rb87-solver-failures.json');return;}
  if(root.classList.contains('scene-open')&&!target.closest('.scene-panel')){root.classList.remove('scene-open');syncLayout();}
  const badge=target.closest<HTMLElement>('[data-clear-label]');if(badge){applyLabels(withLabel(stateLabels,badge.dataset.clearLabel as LabelSlot,undefined));return;}
  const beam=target.closest<HTMLElement>('[data-laser-id]');if(beam){pick({kind:'laser',id:beam.dataset.laserId!});return;}
  const fieldItem=target.closest<HTMLElement>('[data-field-id]');if(fieldItem){pick({kind:'field',id:fieldItem.dataset.fieldId!});return;}
  const state=target.closest<HTMLElement>('[data-state]');if(state){selectState(state.dataset.state!);return;}
  const tr=target.closest<HTMLElement>('[data-transition]');if(tr){const t=latestAnalysis.transitions.find(t=>t.id===tr.dataset.transition);if(t){const endpoints=transitionEndpoints(t,referenceStateId(scene.lasers.find(l=>l.id===t.laserId)));if(endpoints)applyLabels({first:endpoints.fromId,second:endpoints.toId});}return;}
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
