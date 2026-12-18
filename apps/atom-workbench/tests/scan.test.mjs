import test from 'node:test';import assert from 'node:assert/strict';
import {exampleScene} from '../dist/js/atom-workbench/src/examples.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {scanParameters} from '../dist/js/atom-workbench/src/scan-parameters.js';
import {SCAN_SIGNALS,endOnly,offeredPlan,pointShortfall,runScan,scanCurves,scanEvents,scanPlotAxes,scanSignals,scannedPorts,sceneAtPoint,toggledPlan} from '../dist/js/atom-workbench/src/scan.js';
import {frequencyValue} from '../dist/js/atom-workbench/src/laser-frequency.js';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {drawnAs,populationData} from '../dist/js/atom-workbench/src/plot-data.js';

const DETUNING='laser:pgc:frequency-value',POWER='laser:pgc:power';
const sweep=()=>({unit:'MHz',values:[],range:{start:-26.2,stop:-21.7,count:10}});
const axis=(port,unit,extra={})=>({port,unit,mode:'range',values:[],value_text:'',range:{start:0,stop:1,count:2},...extra});

test('a knob is named by its object\'s symbol and its own, and written through the inspector\'s setter',()=>{
 const scene=exampleScene('pgc1d'),knobs=scanParameters(scene),knob=knobs.find(k=>k.port===DETUNING);
 // Its name typeset for the plots (mathtext), its words f − f_ref (ui-design.md §1.3).
 assert.deepEqual([knob.name,knob.unit,knob.owner,knob.leaf],['λ₂ · $f - f_\\mathrm{ref}$','MHz','λ₂','f − f_ref']);
 assert.deepEqual(knobs.filter(k=>['field:bias:magnitude','dynamics:duration','motion:temperature'].includes(k.port)).map(k=>k.name),['B₁','t','T₀']);
 assert.ok(knobs.some(k=>k.owner==='⊙'&&k.leaf==='λ'&&k.unit==='nm'));
 assert.ok(Math.abs(knob.read()-frequencyValue(scene.lasers.find(l=>l.id==='pgc')).value)<1e-12);
 // Another unit keeps the digits (ui-design.md §0.4): 3 kHz is 0.003 MHz from the base.
 knob.write(3,'kHz');assert.ok(Math.abs(scene.lasers.find(l=>l.id==='pgc').frequency.offsetMHz-0.003)<1e-15);
 // A value the knob cannot take is refused with the reason, and nothing changes.
 const power=scanParameters(scene).find(k=>k.port===POWER),before=power.read();
 assert.throws(()=>power.write(-1,power.unit),/λ₂ · P/);assert.throws(()=>power.write(1,'MHz'),/MHz/);assert.equal(power.read(),before);
 const field=scanParameters(scene).find(k=>k.port==='field:bias:magnitude');assert.throws(()=>field.write(21,'G'),/0 至 20 G/);
});

test('the badge puts a knob on a new axis or takes it off; a plan loses what the scene no longer offers',()=>{
 const one=toggledPlan(undefined,DETUNING,sweep);
 assert.deepEqual(one,{axes:[{port:DETUNING,unit:'MHz',values:[],range:{start:-26.2,stop:-21.7,count:10},mode:'range',value_text:''}]});
 assert.equal(toggledPlan(one,DETUNING,sweep),undefined);
 const linked={axes:[{...one.axes[0],link_enabled:true,links:[{port:POWER,unit:'μW',mode:'formula',formula:'x',values:[],value_text:''}]},axis('field:bias:magnitude','G')]};
 assert.deepEqual(scannedPorts(linked),[DETUNING,POWER,'field:bias:magnitude']);
 // A link's knob comes off alone; an axis's with its links.
 assert.deepEqual(scannedPorts(toggledPlan(linked,POWER,sweep)),[DETUNING,'field:bias:magnitude']);
 assert.deepEqual(scannedPorts(toggledPlan(linked,DETUNING,sweep)),['field:bias:magnitude']);
 assert.deepEqual(scannedPorts(offeredPlan(linked,[DETUNING,POWER])),[DETUNING,POWER]);
 assert.equal(offeredPlan(linked,[]),undefined);
});

test('the plan is saved in the scene file, strictly; it is no input of the scene\'s own solve',()=>{
 const scene=exampleScene('pgc1d'),key=trajectoryInputsKey(scene,scene.dynamics);
 scene.scan=toggledPlan(undefined,DETUNING,sweep);
 assert.equal(trajectoryInputsKey(scene,scene.dynamics),key);
 const file=JSON.parse(JSON.stringify(scene));assert.deepEqual(validateScene(file).scan,scene.scan);
 assert.equal(validateScene(JSON.parse(JSON.stringify(exampleScene('pgc1d')))).scan,undefined);
 const bad=change=>{const f=JSON.parse(JSON.stringify(scene));change(f.scan);return f;};
 assert.throws(()=>validateScene(bad(s=>{s.axes[0].port='laser:nobody:power';})),/scan\.axes\[0\]\.port/);
 assert.throws(()=>validateScene(bad(s=>{s.axes[0].unit='mW';})),/scan\.axes\[0\]\.unit/);
 assert.throws(()=>validateScene(bad(s=>{s.axes.push(s.axes[0]);})),/重复/);
 assert.throws(()=>validateScene(bad(s=>{s.axes=[];})),/scan\.axes/);
 assert.throws(()=>validateScene(bad(s=>{s.axes[0].extra=1;})),/未知字段 extra/);
 // A version 4 file is the same scene without a plan; it never had one.
 const old={...JSON.parse(JSON.stringify(exampleScene('pgc1d'))),version:4};assert.equal(validateScene(old).version,7);assert.equal(validateScene(old).scan,undefined);
 assert.throws(()=>validateScene({...file,version:4}),/version 4 的文件没有扫描计划/);
});

test('what the scan page shows is kept in the scene file, the total temperature never written; a scan has no quantities to choose for the solver',()=>{
 const scene=exampleScene('pgc1d'),key=trajectoryInputsKey(scene,scene.dynamics);scene.scan=toggledPlan(undefined,DETUNING,sweep);
 scene.display={readouts:{},scan:'populations'};
 assert.equal(trajectoryInputsKey(scene,scene.dynamics),key);
 const file=JSON.parse(JSON.stringify(scene));assert.equal(validateScene(file).display.scan,'populations');
 assert.throws(()=>validateScene({...file,display:{readouts:{},scan:'temperature'}}),/display.scan/);
 assert.throws(()=>validateScene({...file,display:{readouts:{},scan:'loss'}}),/display.scan/);
 // A file an unreleased build wrote with the quantities a scan controls is refused: the field is none of the schema's.
 assert.throws(()=>validateScene({...file,scanControl:['temperature']}),/scanControl/);
 // A version 5 file is the same scene, its plan with it; it never said what the page shows.
 const five={...file,version:5,display:{readouts:{}}},read=validateScene(five);
 assert.equal(read.version,7);assert.deepEqual(read.scan,scene.scan);assert.equal(read.display.scan,undefined);
 assert.throws(()=>validateScene({...file,version:5}),/version 5 的文件没有扫描页显示的量/);
 // The plot kinds chosen (version 7), by panel: no input of the solve; a version 6 file keeps what its page shows and has none.
 scene.display.plots={Populations:'facet_grid'};assert.equal(trajectoryInputsKey(scene,scene.dynamics),key);
 const seven=JSON.parse(JSON.stringify(scene));assert.deepEqual(validateScene(seven).display.plots,{Populations:'facet_grid'});
 for(const plots of [{},[],{Populations:3}])assert.throws(()=>validateScene({...seven,display:{...seven.display,plots}}),/display.plots/);
 assert.equal(validateScene({...file,version:6}).display.scan,'populations');assert.throws(()=>validateScene({...seven,version:6}),/version 6 的文件没有图的画法/);
});

test('a signal is drawn as its shape makes it, and as the kind asked for with every axis in a role',()=>{
 const x='fate:point:scan.a',y='fate:point:scan.b',curves='fate:cell_data:curve';
 const axis=(port,values,coordinate_of)=>({port,identity:port,label:port,unit:'MHz',values,...(coordinate_of?{coordinate_of}:{})}),a=axis('a',[1,2,3]),b=axis('b',[4,5]);
 const drawn=(axes,signal,kind)=>drawnAs(scanSignals(axes,true,['one','two'],{}).find(s=>s.signal===SCAN_SIGNALS[signal]),kind);
 // One axis: a curve along it. An axis that follows another, and one with a single value, is none to draw along.
 for(const axes of [[a],[a,axis('c',[7,8,9],'a')],[axis('c',[7]),a]])assert.deepEqual(drawn(axes,'temperature'),{kind:'curve',[x]:'x',[curves]:'group'});
 // Two: an image, x the first; with several curves an image of each.
 assert.deepEqual(drawn([a,b],'temperature'),{kind:'image',[x]:'x',[y]:'y'});
 assert.deepEqual(drawn([a,b],'populations'),{kind:'facet_grid',cell_kind:'image',[x]:'x',[y]:'y',[curves]:'facet'});
 // The kind asked for.
 assert.deepEqual(drawn([a,b],'temperature','curve'),{kind:'curve',[x]:'x',[y]:'group'});
 assert.deepEqual(drawn([a],'populations','facet_grid'),{kind:'facet_grid',cell_kind:'curve',[x]:'x',[curves]:'facet'});
 assert.deepEqual(drawn([a],'populations','histogram'),{kind:'histogram'});
 // An image of data with one axis to draw: its shape says until there are two again.
 assert.equal(drawn([a],'temperature','image').kind,'curve');
 // A result's own Datasets: curves over their axis.
 assert.deepEqual(drawnAs(populationData([0,1],{one:[1,0]},['one'],{}).declaration),{kind:'curve','fate:point:time':'x',[curves]:'group'});
});

test('a point is the scene with the plan\'s values written, solved for its end alone',()=>{
 const scene=exampleScene('pgc1d');scene.scan=toggledPlan(undefined,DETUNING,sweep);
 const at=sceneAtPoint(scene,[{port:DETUNING,unit:'MHz'},{port:'field:bias:magnitude',unit:'G'}],[-25.5,2]);
 assert.equal(at.scan,undefined);assert.equal(at.lasers.find(l=>l.id==='pgc').frequency.offsetMHz,-25.5);assert.equal(at.fields[0].magnitudeG,2);
 // The scene itself is untouched.
 assert.notEqual(scene.lasers.find(l=>l.id==='pgc').frequency.offsetMHz,-25.5);assert.equal(scene.fields[0].magnitudeG,3);
 assert.deepEqual([endOnly(at.dynamics).samples,endOnly(at.dynamics).durationUs],[2,scene.dynamics.durationUs]);
 assert.throws(()=>sceneAtPoint(scene,[{port:POWER,unit:'μW'}],[-1]),/λ₂ · P/);
 assert.throws(()=>sceneAtPoint(scene,[{port:'laser:tweezer:power',unit:'mW'}],[0]),/光镊/);
 assert.throws(()=>sceneAtPoint(scene,[{port:'laser:gone:power',unit:'mW'}],[1]),/不是场景的可扫描参数/);
});

test('a scan solves its points in batches, each point taken as it ends in whatever order; a refused or failed point is one without a result, and the scan goes on',async()=>{
 const scene=exampleScene('pgc1d'),preview={rows:[],axis_facts:[],axes:[{port:POWER,values:[50,-1,150,200],unit:'μW'}],shape:[4],point_count:4,problem:'',points:[[50],[-1],[150],[200]]};
 const power=point=>[point.scene.lasers.find(l=>l.id==='pgc').powerMW,point.settings.samples];
 // One batch: the point its knob refuses never reaches the solver; the others end in the solver's order, one of them failing.
 const batches=[],ended=[];
 // What a point under way sends reaches the scan by the point's row, until the point ends.
 const seen=[];
 await runScan(scene,preview,8,async(points,tell,under)=>{batches.push(points.map(power));under.stage(1,{step:'pilot'});tell(2,{result:{tag:'c'}});under.stage(2,{step:'product'});under.checkpoint(0,{tag:'so far'});tell(0,{problem:'no convergence'});tell(1,{result:{tag:'b'}});},
  point=>ended.push([point.row,point.result?.tag,point.problem]),()=>false,
  {begun:(row,values)=>seen.push(['begun',row,values[0]]),stage:(row,stage)=>seen.push(['stage',row,stage.step]),checkpoint:(row,result)=>seen.push(['checkpoint',row,result.tag])});
 assert.deepEqual(seen,[['begun',0,50],['begun',2,150],['begun',3,200],['stage',2,'pilot'],['checkpoint',0,'so far']]);
 assert.deepEqual(batches,[[[.05,2],[.15,2],[.2,2]]]);
 assert.equal(ended[0][0],1);assert.match(ended[0][2],/λ₂ · P/);
 assert.deepEqual(ended.slice(1),[[3,'c',undefined],[0,undefined,'no convergence'],[2,'b',undefined]]);
 // At most `most` points a batch; a batch that fails leaves its points that had not ended with its problem, and the next batch runs.
 const sizes=[],later=[];
 await runScan(scene,preview,2,async(points,tell)=>{sizes.push(points.length);if(sizes.length===1){tell(0,{result:{tag:'a'}});throw new Error('worker lost');}points.forEach((_,k)=>tell(k,{result:{tag:'z'}}));},
  point=>later.push([point.row,point.result?.tag,point.problem]),()=>false);
 assert.deepEqual(sizes,[1,2]);assert.deepEqual(later.map(p=>p[0]),[1,0,2,3]);assert.deepEqual(later[1],[0,'a',undefined]);
 // Stopped: nothing that ends afterwards is taken, and no further batch starts.
 let stop=false;const kept=[];
 await runScan(scene,preview,1,async(points,tell)=>{tell(0,{result:{tag:'first'}});stop=true;},point=>kept.push(point.row),()=>stop);
 assert.deepEqual(kept,[0]);
 await assert.rejects(runScan(scene,preview,0,async()=>{},()=>{},()=>false),/一批的点数/);
});

test('a point whose result falls short says how -- beyond a target, unread -- and why, in the result\'s own words; one within its targets, or with nothing to estimate, says nothing',()=>{
 const motion=(t,error,flagged)=>({temperatureTotalUK:[100,t],temperatureTotalErrorUK:[null,error],approximations:flagged?{flagged}:{}});
 const ended=(accuracy,m=motion(40,4))=>({populationAccuracy:{status:accuracy.reason?'estimated-partial':'estimated-converged',...accuracy},motion:m});
 assert.equal(pointShortfall(ended({})),undefined);
 // No atom held at the end: no temperature to estimate, its error none with it -- no shortfall (2026-12-09).
 assert.equal(pointShortfall(ended({},motion(null,null))),undefined);
 // The end's population error beyond its target; the temperature's beyond (the ledger's flag); its error unread: the engine's sentence (adapter.rs `reason`).
 const beyond='t = 10000 µs 布居误差为目标的 1.08 倍',hot='1 个时刻（最早 t = 10000 µs）温度超出目标',unread='1 个时刻（最早 t = 10000 µs）温度误差读不出';
 assert.deepEqual(pointShortfall(ended({beyond:[1],reason:beyond})),{beyond:true,unread:false,why:beyond});
 assert.deepEqual(pointShortfall(ended({reason:hot},motion(40,9,'输出 1：误差最大为目标的 1.80 倍'))),{beyond:true,unread:false,why:hot});
 assert.deepEqual(pointShortfall(ended({reason:unread},motion(40,null))),{beyond:false,unread:true,why:unread});
 assert.equal(pointShortfall(ended({unread:[1],reason:'1 个时刻（最早 t = 10000 µs）布居误差读不出'})).unread,true);
});

test('a point\'s events are the result\'s end: the total temperature with its error, absent where there is no result',()=>{
 const scene=exampleScene('pgc1d'),curves=scanCurves(scene.dynamics),knobs=scanParameters(scene);
 const axes=scanPlotAxes({axes:[{port:DETUNING,values:[-26,-25],unit:'MHz'},{port:POWER,values:[1,2],unit:'μW',coordinate_of:DETUNING}]},knobs);
 assert.deepEqual(axes.map(a=>[a.label,a.identity,a.coordinate_of]),[['λ₂ · $f - f_\\mathrm{ref}$',DETUNING,undefined],['λ₂ · P',POWER,DETUNING]]);
 const signals=scanSignals(axes,true,curves,{'F:ground:2':'F=2',loss:'Lost'});
 assert.deepEqual(signals.map(s=>s.signal),Object.values(SCAN_SIGNALS));
 assert.ok(signals.every(s=>s.storage==='finite'&&s.scan.axes===signals[0].scan.axes||s.scan.axes.length===2));
 assert.deepEqual(scanSignals(axes,false,curves,{}).map(s=>s.signal),[SCAN_SIGNALS.populations]);
 const populations=Object.fromEntries(['ground-2-2','ground-2-1'].map((id,k)=>[id,[1-k,.25+.5*k]]));
 const ends={states:Array.from({length:32},(_,i)=>.001*(i+1)),loss:.002,groups:{'F:ground:1':.011,'F:ground:2':.012}},states=buildFullMasterModel(exampleScene('pgc1d'),exampleScene('pgc1d').dynamics).states;
 const result={timesUs:[0,1000],states,populationAccuracy:{endErrors:ends},populations,motion:{temperatureUK:[[100,60],[100,70],[100,80]],temperatureTotalUK:[100,70],temperatureTotalErrorUK:[null,4],meanOccupation:[[5,3],[5,3.5],[1,.5]],
  lossProbability:[0,.01],photonsPerAtom:{D2:[0,12],D1:[0,3]},approximations:{}}};
 const events=scanEvents(2,7,true,curves,result),by=Object.fromEntries(events.map(e=>[e.signal,e]));
 assert.ok(events.every(e=>e.ordinal===2&&e.origin[0]===0&&e.origin[1]===7));
 // A point short of its targets is not marked in the data or the plots (the user, 2026-12-10: no accuracy mark in a
 // plot): its events are as any point's.
 const short=scanEvents(2,7,true,curves,{...result,populationAccuracy:{endErrors:ends,beyond:[1]},motion:{...result.motion,temperatureTotalErrorUK:[null,null]}});
 assert.ok([...events,...short].every(e=>Object.keys(e).every(key=>['signal','ordinal','origin','values','sigma'].includes(key))),JSON.stringify(short[0]));
 assert.deepEqual([by[SCAN_SIGNALS.temperature].values,by[SCAN_SIGNALS.temperature].sigma],[[70],[4]]);
 assert.deepEqual(by[SCAN_SIGNALS.axes].values,[60,70,80]);assert.deepEqual(by[SCAN_SIGNALS.occupation].values,[3,3.5,.5]);assert.deepEqual(by[SCAN_SIGNALS.photons].values,[12,3,15]);
 const shown=by[SCAN_SIGNALS.populations].values;
 // Each curve's error as the result gives it: a state's, the loss's, a group's own (not its states' added); none where unread.
 const sigma=by[SCAN_SIGNALS.populations].sigma,at=id=>ends.states[states.findIndex(s=>s.id===id)];
 assert.equal(sigma[curves.indexOf('loss')],.002);
 assert.equal(sigma[curves.indexOf('F:ground:2')],.012);assert.ok(.012<[-2,-1,0,1,2].reduce((sum,m)=>sum+at(`ground-2-${m}`),0));
 const unread=scanEvents(0,0,true,curves,{...result,populationAccuracy:{endErrors:{...ends,groups:{...ends.groups,'F:ground:2':null}}}}).at(-1).sigma;
 assert.equal(unread[curves.indexOf('F:ground:2')],null);assert.equal(unread[curves.indexOf('F:ground:1')],.011);
 assert.ok(scanEvents(0,0,true,curves,{...result,populationAccuracy:undefined}).at(-1).sigma.every(e=>e===null));
 assert.equal(shown[curves.indexOf('F:ground:2')],1);assert.equal(shown[curves.indexOf('loss')],.01);assert.equal(shown.length,signals.at(-1).cell[0].labels.length);
 for(const event of scanEvents(0,3,true,curves,undefined))assert.ok(event.values.every(v=>v===null));
});
