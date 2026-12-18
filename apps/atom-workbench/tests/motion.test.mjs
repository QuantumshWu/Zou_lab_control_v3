// Motion (ui-design.md §6.20–§6.21): the scene's tweezer, the scene file, the model's
// motion block, the request (no device: the CPU, the one there is), the strict reader of a motion result (populations of the
// held atom with 丢失 beside them), the temperature chart and the examples.
import test from 'node:test';
import assert from 'node:assert/strict';
import {setTimeout as pause} from 'node:timers/promises';
import {DEFAULT_MOTION_TEMPERATURE_UK,NEW_LASER_POWER_MW,NEW_LASER_WAIST_UM,defaultMotion,defaultScene,lights,newLaser} from '../dist/js/atom-workbench/src/types.js';
import {RB87,analyze,composeMagneticField,laserFrequencyMHz,laserIntensityMWcm2,polarization,resolveSceneFrequencies} from '../dist/js/atom-workbench/src/physics.js';
import {laserWaistUm,normalizeLaserIntensity,setLaserIntensityMode,writeLaserPower} from '../dist/js/atom-workbench/src/laser-intensity.js';
import {directionVector,invert,rotate} from '../dist/js/atom-workbench/src/direction.js';
import {MOTION_FRAME,motionRequest,motionTemperatureReading,readMotionRequest,setMotionTemperature} from '../dist/js/atom-workbench/src/motion.js';
import {solveRefusal,tweezerOf,tweezerRefusal} from '../dist/js/atom-workbench/src/tweezer.js';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {EXAMPLES,EXAMPLE_DURATION_US,EXAMPLE_SAMPLES,EXAMPLE_TEMPERATURE_UK,F2_LARMOR_MHZ_PER_G,LAB,MOT,PGC1D,PROBE,PUSHOUT_DURATION_US,STARTUP_EXAMPLE,exampleScene} from '../dist/js/atom-workbench/src/examples.js';
import {meanInputsKey,trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {plannedSolve} from '../dist/js/atom-workbench/src/solve-plan.js';
import {DynamicsClient,normalizeDynamicsResult} from '../dist/js/atom-workbench/src/solver-client.js';
import {solverText} from '../dist/js/atom-workbench/src/solver-words.js';
import {UNREAD_NOTE,exceedsNote,largestError,ledgerRows,outsideRuns,partialSentence,resultTolerance,sampleBeyond,sampleErrors,sampleUnread,shortfalls,temperatureUnread,unreadSentence} from '../dist/js/atom-workbench/src/accuracy.js';
import {POPULATION_TOLERANCE} from '../dist/js/atom-workbench/src/types.js';
import {typedDigits} from '../dist/js/atom-workbench/src/unit-input.js';
import {FULL_MODEL_SCHEMA,HTTP_PROTOCOL,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';
import {prepareNativeSolve} from '../scripts/native-protocol.mjs';
import {LOSS_CURVE,PLOT_LABELS,withPopulationGroups} from '../dist/js/atom-workbench/src/population-selection.js';
import {TEMPERATURE_WINDOW,occupationWords} from '../dist/js/atom-workbench/src/motion-text.js';
import {distributionData,occupationData,photonData,populationData,temperatureData} from '../dist/js/atom-workbench/src/plot-data.js';
import {MOTION_DIAGNOSTICS,motionBlock,motionResult,v4Result} from './native-result.mjs';
import {placeForPure,spherical} from './directions.mjs';
import {existsSync,readFileSync} from 'node:fs';
import {chinese,english,filled,rustLiterals,rustModules} from './rust-sentences.mjs';

const N=32,C=299792458;
const axis=name=>({reference:{kind:'axis',axis:name},thetaDeg:0,phiDeg:0});
/** The MOT example (called the 3D PGC until 2026-12-10): the 852 nm tweezer along z, σ+σ− cooling pairs along x, y and z (a
 * beam and its λ/4 reflection each), a repump, B = 0, motion on at EXAMPLE_TEMPERATURE_UK. */
const pgc=()=>exampleScene('mot');
const roundtrip=scene=>validateScene(JSON.parse(JSON.stringify(scene)));
/** The motion request of a scene's settings. */
const request=scene=>motionRequest(scene.dynamics);

test('motion is on by default: the default scene\'s 852 nm tweezer is on, new lasers are given by power and waist',()=>{
  const scene=defaultScene();
  assert.deepEqual(scene.dynamics.motion,{enabled:true,temperatureUK:DEFAULT_MOTION_TEMPERATURE_UK,temperatureUnit:'μK'});
  assert.equal(tweezerOf(scene)?.id,'tweezer');assert.equal(tweezerOf(scene).enabled,true);assert.equal(solveRefusal(scene),'');
  // A new laser: a cooling or probe beam, 50 μW in a 1 mm waist -- about 3.2 mW/cm² at the atom.
  const laser=normalizeLaserIntensity(newLaser('new','激光 1','D2'));
  assert.deepEqual([laser.intensityMode,laser.powerMW,laser.waistUm,laser.powerUnit,laser.waistUnit,laser.intensityUnit],['power',NEW_LASER_POWER_MW,NEW_LASER_WAIST_UM,'μW','mm','mW/cm²']);
  assert.ok(Math.abs(laserIntensityMWcm2(laser)-2*.05/(Math.PI*.1**2))<1e-12,`${laserIntensityMWcm2(laser)}`);
  assert.deepEqual(laser.frequency,{base:{kind:'transition',line:'D2',Fg:2,Fe:3},offsetMHz:0});
  assert.deepEqual(newLaser('d1','激光 2','D1').frequency,{base:{kind:'transition',line:'D1',Fg:2,Fe:2},offsetMHz:0});
});

test('the tweezer is a section of the scene, not a laser: motion needs it on and bright, and its one beam',()=>{
  const scene=defaultScene(),tweezer=scene.tweezer.beam;
  assert.ok(!scene.lasers.includes(tweezer));assert.equal(lights(scene)[0],tweezer,'the first of the light of the scene');
  assert.equal(tweezerOf(scene),tweezer);assert.equal(solveRefusal(scene),'');
  // Each refusal is one sentence; the model refuses the scene with the same words, with motion and without.
  tweezer.enabled=false;assert.equal(tweezerOf(scene),undefined);assert.equal(solveRefusal(scene),'需要光镊：请在左栏打开光镊。');
  assert.throws(()=>buildFullMasterModel(scene,scene.dynamics,{axis:'3d',temperatureUK:30}),/^Error: 需要光镊：请在左栏打开光镊。$/);
  assert.throws(()=>buildFullMasterModel(scene,scene.dynamics),/^Error: 需要光镊：请在左栏打开光镊。$/);
  tweezer.enabled=true;
  writeLaserPower(tweezer,0,'mW');assert.equal(tweezerRefusal(scene),'需要光镊：光镊功率为零。');writeLaserPower(tweezer,4,'mW');
  setLaserIntensityMode(tweezer,'na');assert.equal(tweezerRefusal(scene),'','NA mode is a Gaussian beam focused at the atom');
  // With motion off the atom is held at the tweezer's focus: the same refusal.
  tweezer.enabled=false;scene.dynamics.motion.enabled=false;assert.equal(solveRefusal(scene),'需要光镊：请在左栏打开光镊。');
});
test('the scene file keeps the tweezer and the motion, no device; a file from before that names one opens; another file is refused with the field named',()=>{
  const scene=defaultScene(),loaded=roundtrip(scene);
  assert.deepEqual(roundtrip(loaded).tweezer,loaded.tweezer);assert.deepEqual([loaded.tweezer.beam.id,loaded.tweezer.beam.powerMW,loaded.tweezer.beam.waistUm,loaded.tweezer.beam.enabled],[scene.tweezer.beam.id,scene.tweezer.beam.powerMW,scene.tweezer.beam.waistUm,true]);assert.deepEqual(loaded.dynamics.motion,scene.dynamics.motion);
  scene.dynamics.motion={enabled:false,temperatureUK:1500,temperatureUnit:'mK'};assert.deepEqual(roundtrip(scene).dynamics.motion,scene.dynamics.motion);
  // A file saved before 2026-12-04 names the device ("gpu" or "cpu"): it opens, the device dropped.
  for(const device of ['gpu','cpu']){const old=JSON.parse(JSON.stringify(defaultScene()));old.dynamics.motion.device=device;assert.deepEqual(validateScene(old).dynamics.motion,defaultScene().dynamics.motion,device);}
  const off=defaultScene();off.tweezer.beam.enabled=false;assert.equal(roundtrip(off).tweezer.beam.enabled,false,'a tweezer that is off stays in the file');
  const file=()=>JSON.parse(JSON.stringify(defaultScene()));
  for(const [label,change,reason] of [
    ['no tweezer section',f=>{delete f.tweezer;},/场景 缺少 tweezer/],['a tweezer that is no beam',f=>{f.tweezer={beam:7};},/tweezer\.beam 应为对象/],
    ['no motion',f=>{delete f.dynamics.motion;},/dynamics 缺少 motion/],['a motion axis',f=>{f.dynamics.motion.axis='x';},/dynamics\.motion 含有未知字段 axis/],
    ['another device',f=>{f.dynamics.motion.device='tpu';},/dynamics\.motion\.device/],
    ['no temperature',f=>{f.dynamics.motion.temperatureUK=0;},/dynamics\.motion\.temperatureUK/],['a temperature unit',f=>{f.dynamics.motion.temperatureUnit='nK';},/dynamics\.motion\.temperatureUnit/],
    ['a version-2 file',f=>{f.version=2;},/^Error: 场景文件不符合当前格式（version 7）：version 为 2，应为 7$/],
  ]){const f=file();change(f);assert.throws(()=>validateScene(f),reason,label);}
  // 丢失 is a curve a scene may show.
  const curves=defaultScene();curves.dynamics.monitoredGroupIds=[LOSS_CURVE.id,'F:ground:1'];
  assert.deepEqual(roundtrip(curves).dynamics.monitoredGroupIds,['loss','F:ground:1']);
});

test('the initial temperature keeps its digits when its unit changes (§0.4); it is finite and positive',()=>{
  const motion=defaultMotion();assert.deepEqual(motionTemperatureReading(motion),{value:30,unit:'μK'});
  setMotionTemperature(motion,typedDigits(motionTemperatureReading(motion).value),'mK');
  assert.deepEqual([motion.temperatureUK,motion.temperatureUnit],[30000,'mK']);assert.deepEqual(motionTemperatureReading(motion),{value:30,unit:'mK'});
  for(const value of [0,-1,NaN,Infinity])assert.throws(()=>setMotionTemperature(motion,value,'μK'),/温度必须是有限正数/);
  assert.deepEqual([motion.temperatureUK,motion.temperatureUnit],[30000,'mK'],'a refused temperature leaves it as it was');
});

/** The beam the frame rotates with: the one whose index is zero on every axis. */
const referenceId=model=>model.motion.beams.find(b=>b.frequencyIndex.every(n=>n===0))?.id;

test('the motion block: 3D in the lab frame, the trap beam named, a waist exactly on the Gaussian beams; without motion the same block less its axis and temperature',()=>{
  // A cooling beam given by power and waist is a Gaussian beam too: it carries its waist, and is no trap.
  const scene=pgc(),cooling=scene.lasers.find(l=>l.id==='cool-x');setLaserIntensityMode(cooling,'power');resolveSceneFrequencies(scene);
  const model=buildFullMasterModel(scene,scene.dynamics,request(scene)),m=model.motion,f=model.frequencyCoordinates.frequenciesMHz;
  assert.deepEqual([m.axis,m.trapBeamId],['3d','tweezer']);assert.equal(m.beams.length,8);
  const reference=lights(scene).find(l=>l.id===referenceId(model));assert.equal(f.at(-1),laserFrequencyMHz(reference));
  for(const b of m.beams){
    const laser=lights(scene).find(l=>l.id===b.id),detuning=b.frequencyIndex.reduce((s,n,k)=>s+n*f[k],0);
    assert.ok(Math.abs(detuning-(laserFrequencyMHz(laser)-laserFrequencyMHz(reference)))<1e-6,b.id);
    assert.deepEqual([b.name,b.waveNumberPerUm,b.intensityMWcm2],[laser.name,2*Math.PI*laserFrequencyMHz(laser)/C,laserIntensityMWcm2(laser)]);
    // The direction on the lab axes (a zero's sign aside: a reflection's opposite direction has −0 components); a waist
    // for a beam given by power and waist or NA, none for a plane wave.
    assert.deepEqual(b.direction.map(x=>x+0),directionVector(scene.fields,laser.direction).map(x=>x+0),b.id);assert.equal(b.waistUm,laser.intensityMode==='intensity'?undefined:laserWaistUm(laser),b.id);
    assert.ok(b.coupling.real.every((x,k)=>x===0&&b.coupling.imag[k]===0||(Math.floor(k/N)>=8&&k%N<8)),b.id);
  }
  assert.deepEqual(m.beams.filter(b=>b.waistUm!==undefined).map(b=>[b.id,b.waistUm]),[['tweezer',1],['cool-x',laserWaistUm(cooling)],['cool-x-reflection',laserWaistUm(cooling)]]);
  assert.deepEqual(m.beams.find(b=>b.id==='tweezer').direction,[0,0,1]);assert.deepEqual(m.beams.find(b=>b.id==='cool-x-reflection').direction,[-1,0,0]);
  // H0 without beams is diagonal; the excited states' frame is the reference carrier.
  assert.ok(m.hamiltonian.real.every((x,k)=>x===0||k%(N+1)===0)&&m.hamiltonian.imag.every(x=>x===0));
  assert.ok(m.frameFrequenciesMHz.every((x,i)=>x===(model.states[i].manifold==='ground'?0:f.at(-1))));assert.equal(m.massKg,RB87.massKg);assert.equal(m.temperatureUK,EXAMPLE_TEMPERATURE_UK);
  // Without motion: the atom held at the tweezer's focus, the same block with neither axis nor temperature.
  const plain=buildFullMasterModel(scene,scene.dynamics).motion,{axis:_,temperatureUK:__,...same}=m;
  assert.ok(!('axis' in plain)&&!('temperatureUK' in plain));assert.deepEqual(plain,same);
});

test('the optical reference is of the light other than the tweezer: beside that light the tweezer has a frequency axis of its own; alone it is the reference',()=>{
  // The default scene's probe made weak and far (1e-6 mW/cm², 2 GHz off F=2 → F′=2): the 852 nm tweezer mixes most.
  const scene=defaultScene(),probe=scene.lasers.find(l=>l.id==='probe');Object.assign(probe,{intensityMWcm2:1e-6});probe.frequency.offsetMHz=2000;resolveSceneFrequencies(scene);
  assert.equal(referenceId(buildFullMasterModel(scene,scene.dynamics)),'probe','without motion the tweezer is the trap all the same');
  const model=buildFullMasterModel(scene,scene.dynamics,request(scene)),f=model.frequencyCoordinates.frequenciesMHz,beams=model.motion.beams;
  assert.equal(referenceId(model),'probe');assert.equal(f.at(-1),laserFrequencyMHz(probe));
  // The engine's test (scene.rs `tweezer_axis`): an axis before the carrier on which the tweezer's index is nonzero and every other beam's zero.
  const tweezer=beams.find(b=>b.id==='tweezer'),own=f.slice(0,-1).findIndex((_,i)=>tweezer.frequencyIndex[i]!==0&&beams.every(b=>b===tweezer||b.frequencyIndex[i]===0));
  assert.ok(own>=0,JSON.stringify(beams.map(b=>[b.id,b.frequencyIndex])));
  // No light but the tweezer: it is the reference, its index zero, the carrier its own frequency.
  probe.enabled=false;
  const alone=buildFullMasterModel(scene,scene.dynamics,request(scene));
  assert.equal(referenceId(alone),'tweezer');assert.deepEqual(alone.motion.beams.map(b=>[b.id,b.frequencyIndex]),[['tweezer',[0]]]);
  assert.deepEqual(alone.frequencyCoordinates.frequenciesMHz,[laserFrequencyMHz(tweezerOf(scene))]);
});

test('the Cartesian emission operators are on the lab axes: along the field z is π and x ± iy are σ; a tilted field turns them with its frame, in the beams\' polarization convention',()=>{
  // The tweezer alone, placed for a pure π on the field: its static shifts mix no m, and the model basis is the field's |F, m⟩.
  const held=direction=>{const s=defaultScene();s.lasers=[];Object.assign(s.fields[0],{magnitudeG:2.5,direction});placeForPure(s.tweezer.beam,s.fields,'pi');resolveSceneFrequencies(s);
    return buildFullMasterModel(s,s.dynamics,request(s));};
  const model=held(axis('+z')),states=model.states,[cx,cy,cz]=model.motion.emission,scale=Math.max(...cz.real.map(Math.abs));
  // Along the field (z, at B along z): z changes no m, exactly; x + iy and x − iy change it by one, each its own way.
  const by={plus:new Set(),minus:new Set()};
  for(let g=0;g<8;g++)for(let e=8;e<N;e++){const k=g*N+e,dm=states[e].m-states[g].m;
    if(dm!==0){assert.equal(cz.real[k],0);assert.equal(cz.imag[k],0);}
    if(Math.hypot(cx.real[k]-cy.imag[k],cx.imag[k]+cy.real[k])>1e-12*scale)by.plus.add(dm);
    if(Math.hypot(cx.real[k]+cy.imag[k],cx.imag[k]-cy.real[k])>1e-12*scale)by.minus.add(dm);
  }
  assert.ok(cz.real.some(x=>x!==0));assert.equal(by.plus.size,1);assert.equal(by.minus.size,1);assert.deepEqual([...by.plus,...by.minus].sort(),[-1,1]);
  // A tilted field: the quantization frame is not the lab's, and each lab axis is its components on that frame.
  const direction={reference:{kind:'angles',thetaDeg:37,phiDeg:-21},thetaDeg:0,phiDeg:0},turned=held(direction).motion.emission;
  const scene=pgc();Object.assign(scene.fields[0],{magnitudeG:2.5,direction});
  const frame=composeMagneticField(scene.fields).frame;
  MOTION_FRAME.forEach((n,a)=>{const v=rotate(invert(frame),n);
    for(const re of ['real','imag'])turned[a][re].forEach((x,k)=>assert.ok(Math.abs(x-model.motion.emission.reduce((sum,c,b)=>sum+v[b]*c[re][k],0))<=1e-12*scale,`axis ${a} ${re}[${k}]`));});
  // The convention: a laser's amplitudes are e_q*·ε on the quantization axis (q = −1, 0, +1), the
  // basis the emission operators are combined in.
  for(const [theta,phi,psi,chi] of [[0,0,0,45],[90,30,10,-20],[133,-71,-40,7],[180,0,25,45]]){
    const laser={...structuredClone(scene.lasers[1]),direction:spherical(theta,phi),polarizationAngleDeg:psi,ellipticityDeg:chi},p=polarization(laser,scene.fields);
    const c=Math.cos(chi*Math.PI/180),s=Math.sin(chi*Math.PI/180),re=p.u.map(x=>c*x),im=p.v.map(x=>s*x);
    const [xr,yr,zr]=rotate(invert(frame),re),[xi,yi,zi]=rotate(invert(frame),im),h=Math.SQRT1_2;
    const expected=[{re:h*(xr-yi),im:h*(xi+yr)},{re:zr,im:zi},{re:-h*(xr+yi),im:-h*(xi-yr)}];
    expected.forEach((e,q)=>assert.ok(Math.hypot(e.re-p.amplitudes[q].re,e.im-p.amplitudes[q].im)<1e-12,`${theta},${phi},${psi},${chi}: q=${q-1}`));
  }
  assert.deepEqual(MOTION_FRAME,[[1,0,0],[0,1,0],[0,0,1]]);
});

test('a motion trajectory is its own request: its key holds the motion and the waists; the mean\'s key does not',()=>{
  const scene=pgc(),off=structuredClone(scene);off.dynamics.motion.enabled=false;
  const key=s=>trajectoryInputsKey(s,s.dynamics),changed=change=>{const s=structuredClone(scene);change(s);return key(s);};
  assert.notEqual(key(scene),key(off));
  for(const [label,change] of [['the temperature',s=>{s.dynamics.motion.temperatureUK=40;}],
    ['the tweezer off',s=>{s.tweezer.beam.enabled=false;}],['a waist',s=>{s.tweezer.beam.waistUm=1.5;s.tweezer.beam.intensityAnchor=undefined;}]])assert.notEqual(changed(change),key(scene),label);
  // A plane wave given the same intensity at the atom as a focused beam: the internal model is the same, the motion's is not.
  const plane=structuredClone(scene),offPlane=structuredClone(off);assert.equal(scene.lasers[0].intensityMode,'intensity');for(const s of [plane,offPlane])setLaserIntensityMode(s.lasers[0],'power');
  assert.equal(laserIntensityMWcm2(plane.lasers[0]),laserIntensityMWcm2(scene.lasers[0]));
  assert.notEqual(key(plane),key(scene));assert.equal(key(offPlane),key(off));
  // The mean is the internal state's either way.
  assert.equal(changed(s=>{s.dynamics.motion.enabled=false;}),key(off));
  assert.equal(meanInputsKey(scene,scene.dynamics),meanInputsKey(off,off.dynamics));
  assert.deepEqual(request(scene),{axis:'3d',temperatureUK:EXAMPLE_TEMPERATURE_UK});assert.equal(request(off),undefined);
  assert.equal(plannedSolve(true,{trajectory:false,mean:false},true),'trajectory');
  assert.equal(plannedSolve(true,{trajectory:true,mean:false},true),undefined);
  assert.equal(plannedSolve(false,{trajectory:false,mean:false},true),'mean','the levels\' p̄: the atom at rest, the internal state');
});

test('the native payload carries the motion block with its trap beam, no device; a malformed motion is refused',()=>{
  const scene=pgc(),{motion:_,...dynamics}=scene.dynamics,options={...dynamics,samples:3,includeMean:false,meanOnly:false,motion:request(scene)};
  const {payload}=prepareNativeSolve({scene,options});
  assert.deepEqual(Object.keys(payload.model.motion).sort(),['axis','beams','emission','fieldVectorG','frameFrequenciesMHz','hamiltonian','massKg','outsideForms','temperatureUK','trapBeamId']);
  assert.deepEqual([payload.model.motion.axis,payload.model.motion.trapBeamId,Object.hasOwn(payload.options,'device')],['3d','tweezer',false]);
  // The solver controls every quantity: an option that would name some is not one, and is not sent.
  assert.equal(Object.hasOwn(prepareNativeSolve({scene,options:{...options,control:['temperature']}}).payload.options,'control'),false);
  assert.deepEqual(Object.keys(payload.model.motion.beams.find(b=>b.id==='tweezer')).sort(),
    ['counterCoupling','coupling','direction','electricField','frequencyIndex','id','intensityMWcm2','name','outsideShift','waistUm','waveNumberPerUm']);
  // Each beam's static shift through the states outside the model: Hermitian; the tweezer's on |2,+2⟩ about −0.11 MHz at its focus.
  const shift=payload.model.motion.beams.find(b=>b.id==='tweezer').outsideShift,two=payload.model.states.indexOf('ground-2-2');
  const size=Math.max(...shift.real.map(Math.abs)),transposed=k=>(k%N)*N+Math.floor(k/N);
  assert.ok(shift.real.every((x,k)=>Math.abs(x-shift.real[transposed(k)])<=1e-12*size)&&shift.imag.every((x,k)=>Math.abs(x+shift.imag[transposed(k)])<=1e-12*size));
  assert.ok(Math.abs(shift.real[two*N+two]/(2*Math.PI)+.113)<.01,`${shift.real[two*N+two]/(2*Math.PI)} MHz`);
  // No motion: the block with neither axis nor temperature (the atom held at the tweezer's focus).
  const plain=prepareNativeSolve({scene,options:{...options,motion:undefined}}).payload;
  assert.deepEqual(Object.keys(plain.model.motion).sort(),['beams','emission','fieldVectorG','frameFrequenciesMHz','hamiltonian','massKg','outsideForms','trapBeamId']);
  assert.equal(plain.model.motion.trapBeamId,'tweezer');
  // What the worker reads of the model, and no more (rust-solver/motion-atom request.rs `from_native`).
  assert.deepEqual(Object.keys(payload.model).sort(),['dimension','frequencyCoordinates','initialImag','initialReal','motion','states']);
  assert.deepEqual(Object.keys(payload.options).sort(),['durationUs','includeMean','meanHorizonUs','meanOnly','samples']);
  for(const [label,change] of [['an axis',o=>{o.motion={axis:'x',temperatureUK:30};}],['a plane',o=>{o.motion={axis:'xy',temperatureUK:30};}],['no temperature',o=>{o.motion={axis:'3d',temperatureUK:-1};}],
    ['an unknown motion key',o=>{o.motion={axis:'3d',temperatureUK:30,trajectories:64};}],['no motion object',o=>{o.motion=null;}],
    ['a mean',o=>{o.includeMean=true;}]]){
    const o=structuredClone(options);change(o);assert.throws(()=>prepareNativeSolve({scene,options:o}),error=>error.code==='invalid-options',label);
  }
  assert.deepEqual(readMotionRequest({axis:'3d',temperatureUK:12.5}),{axis:'3d',temperatureUK:12.5});
  // Without a tweezer the model is refused, saying why.
  const loose=pgc();loose.tweezer.beam.enabled=false;assert.throws(()=>prepareNativeSolve({scene:loose,options}),/需要光镊/);
});

test('the client sends the motion with a trajectory alone, no device; no motion with a mean (the atom at rest) or without motion',async t=>{
  const calls=[],client=new DynamicsClient({fetch:async(url,init)=>new Promise(resolve=>calls.push({resolve,body:JSON.parse(init.body)})),clientId:'motion'});t.after(()=>client.dispose());
  // The request of the real v4 sample (native-result.mjs `V4_SAMPLES.tilt0`): 11 samples over 1 ms.
  const scene=pgc();Object.assign(scene.dynamics,{samples:11,durationUs:1000});
  const pending=client.solve(scene,scene.dynamics,{includeMean:false});
  for(let i=0;i<100&&!calls.length;i++)await pause(2);
  const call=calls[0];assert.deepEqual([call.body.options.motion,Object.hasOwn(call.body.options,'device'),call.body.options.includeMean],[{axis:'3d',temperatureUK:EXAMPLE_TEMPERATURE_UK},false,false]);
  const data=v4Result('tilt0',buildFullMasterModel(scene,scene.dynamics).states);
  call.resolve(new Response(JSON.stringify({...data,request:call.body.request,service:{protocol:HTTP_PROTOCOL,nativeProtocol:NATIVE_PROTOCOL,capabilities:[FULL_MODEL_SCHEMA]}}),{status:200,headers:{'Content-Type':'application/json'}}));
  const result=await pending;assert.deepEqual([result.motion.temperatureTotalUK,Object.hasOwn(result.motion,'device')],[data.motion.temperatureTotalUK,false]);
  // The levels' p̄(T) with motion on: the internal state's mean, no motion asked for.
  const mean=client.solve(scene,scene.dynamics,{meanOnly:true}).catch(e=>e);for(let i=0;i<100&&calls.length<2;i++)await pause(2);
  assert.deepEqual([calls[1].body.options.meanOnly,calls[1].body.options.motion],[true,undefined]);client.cancel();await mean;
  scene.dynamics.motion.enabled=false;const plain=client.solve(scene,scene.dynamics).catch(e=>e);for(let i=0;i<100&&calls.length<3;i++)await pause(2);
  assert.equal(calls[2].body.options.motion,undefined);client.cancel();await plain;
});

/** The 3D example's motion result on three samples (0, 5 and 10 ms), changed by `change`, read as the client reads it: a
 * made-up block of round numbers (native-result.mjs `motionBlock`) for the charts' drawing; the reader's own tests take
 * v4's output (`readSample`). */
function readMotion(change=()=>{}){
  const scene=pgc();scene.dynamics.samples=3;const states=buildFullMasterModel(scene,scene.dynamics).states;
  const data=motionResult({states,initialIndex:states.findIndex(s=>s.id===scene.dynamics.initialStateId),timesUs:[0,5000,10000]});change(data);
  return normalizeDynamicsResult(data,scene,undefined,undefined,request(scene));
}
test('the ledger\'s table lists its items in the engine\'s order, at the largest one\'s precision, and those that read zero there together',()=>{
  const item=estimate=>({label:`${estimate}`,estimate}),rows=estimates=>{const {places,listed,rest}=ledgerRows(estimates.map(item));return [places,listed.map(i=>i.estimate),rest.map(i=>i.estimate)];};
  // 0.59 % is written to its second digit, the second decimal: 0.005 % and above reads above zero there.
  assert.deepEqual(rows([5.9e-3,2e-4,5.1e-5,4.9e-5,1.3e-17,0]),[2,[5.9e-3,2e-4,5.1e-5],[4.9e-5,1.3e-17,0]]);
  // The place follows the largest item: 2.1 % to the first decimal, 12 % to the unit, 0.0031 % to the fourth decimal.
  assert.deepEqual(rows([.021,6e-4,4e-4]),[1,[.021,6e-4],[4e-4]]);
  assert.deepEqual(rows([.12,.006,.004]),[0,[.12,.006],[.004]]);
  assert.deepEqual(rows([3.1e-5,1e-9]),[4,[3.1e-5],[1e-9]]);
  // The largest rounded to two digits may gain a place (0.0996 % reads 0.10 %): its place is the rounded reading's.
  assert.deepEqual(rows([9.96e-4,6e-6]),[2,[9.96e-4],[6e-6]]);
  // Nothing above zero: nothing listed; no item: nothing at all; an item below every decimal the language writes is not listed.
  assert.deepEqual(rows([0,0]),[1,[],[0,0]]);assert.deepEqual(rows([]),[1,[],[]]);assert.deepEqual(rows([1e-200]),[100,[],[1e-200]]);
  // In the engine's order (the model, the time step, the statistics): the largest anywhere sets the place, the order stays.
  assert.deepEqual(rows([2e-4,0,5.9e-3]),[2,[2e-4,5.9e-3],[0]]);
  // An item with no number (its part unread, null) is listed in its place, never a zero among the rest; the numbers set the precision.
  assert.deepEqual(rows([null,2e-4,0]),[3,[null,2e-4],[0]]);assert.deepEqual(rows([null,null]),[1,[null,null],[]]);
  // The reader takes such an item as it came: null, not a refusal and not zero.
  assert.equal(readSample('tilt0',d=>{d.diagnostics.approximations.items[1].estimate=null;}).motion.approximations.items[1].estimate,null);
  // The fixture's ledger: both items read above zero at 0.12 %'s place.
  assert.equal(ledgerRows(MOTION_DIAGNOSTICS.approximations.items).rest.length,0);
});
/** A real v4 result (native-result.mjs `V4_SAMPLES`) for the 3D example's states, changed by `change`, read as the client reads it. */
function readSample(name='tilt0',change=()=>{}){
  const scene=pgc(),states=buildFullMasterModel(scene,scene.dynamics).states,data=v4Result(name,states);change(data);
  return normalizeDynamicsResult(data,scene,undefined,undefined,request(scene));
}
test('a motion result is read strictly: v4\'s own output -- the 3D block with its error bars, the ledger with its flag and hints; no device',()=>{
  const scene=pgc(),states=buildFullMasterModel(scene,scene.dynamics).states,raw=v4Result('tilt0',states),b=raw.motion,axes=v=>[v.x,v.y,v.z];
  const result=readSample(),m=result.motion;
  assert.deepEqual([m.temperatureUK,m.temperatureTotalUK,m.temperatureTotalErrorUK],[axes(b.temperatureUK),b.temperatureTotalUK,b.temperatureTotalErrorUK]);
  // The total T carries its total error, none at t = 0 (no look there) -- never a zero.
  assert.ok(m.temperatureTotalErrorUK[0]===null&&m.temperatureTotalErrorUK.slice(1).every(e=>e>0),`${m.temperatureTotalErrorUK}`);
  // No mean velocity, no push (the user, 2026-12-04: neither is a controlled output).
  assert.deepEqual(Object.keys(m).filter(k=>/velocity|push/i.test(k)),[]);
  assert.deepEqual([m.meanOccupation,m.trapFrequencyKHz,m.lossProbability,m.classical,m.trajectories,m.timeStepUs],[axes(b.meanOccupation),axes(b.trapFrequencyKHz),b.lossProbability,b.classical,b.trajectories,b.timeStepUs]);
  // The ledger in the engine's order -- the model, the time step, the statistics --, within its targets: no flag, no hints.
  assert.deepEqual(m.approximations.items,raw.diagnostics.approximations.items);assert.deepEqual(m.approximations.totals,raw.diagnostics.approximations.totals);
  assert.deepEqual(m.approximations.items.map(i=>i.label),['模型误差（布居实测，含严格界）','时间步长误差','统计误差']);
  assert.equal(m.approximations.note,raw.diagnostics.approximations.note);
  assert.equal(Object.hasOwn(m.approximations,'flagged')||Object.hasOwn(m.approximations,'hints'),false);
  assert.deepEqual(Object.keys(m.approximations.totals),['population','temperature']);
  // A kind with no total (null: no output of it has a number) is said to have none, never written as a zero.
  const unbooked=readSample('tilt0',d=>{Object.assign(d.diagnostics.approximations.totals,{temperature:null});}).motion;
  assert.equal(unbooked.approximations.totals.temperature,null);
  assert.equal(Object.hasOwn(m,'device')||Object.hasOwn(m,'deviceNote'),false);
  assert.deepEqual([result.populationAccuracy.status,result.populationAccuracy.requestedTolerance,result.mean.status],['estimated-converged',.05,'not-requested']);
  // S3: the 8-state model does not hold. Every sample after t = 0 beyond its target (the loss), the ledger's flag on
  // it; no atom held at any of them, so the rows P are 0 there, read (T has no estimate);
  // the hints apart from the flag (the model not holding among them).
  const s3=readSample('s3'),a=s3.motion.approximations;
  assert.deepEqual([s3.populationAccuracy.status,s3.populationAccuracy.beyond,s3.populationAccuracy.unread],['estimated-partial',Array.from({length:20},(_,k)=>k+1),undefined]);
  assert.ok(s3.states.every(s=>s3.populations[s.id].slice(1).every(p=>p===0)),'no atom held: every P 0');
  assert.match(a.flagged,/^输出 1–20：误差超出目标/);assert.equal(a.hints.length,4);assert.ok(a.hints.some(h=>/^8 态模型在这里不成立/.test(h)),`${a.hints}`);
  // An error bar the engine has none for is null, as read.
  const few=readSample('tilt0',d=>{d.motion.temperatureTotalErrorUK[1]=null;}).motion;
  assert.deepEqual([few.temperatureTotalErrorUK[1]],[null]);
  // A held atoms' value with no estimate (fewer than two atoms held) is null, as read -- never zero, never the one before
  // --; a sample with no atom held has no distribution.
  const one=readSample('tilt0',d=>{for(const a of ['x','y','z']){d.motion.temperatureUK[a][2]=null;d.motion.meanOccupation[a][2]=null;}d.motion.temperatureTotalUK[2]=null;
    for(const k of ['momentum','position'])for(const a of ['x','y','z']){const x=d.motion[k][a];x.samples.pop();x.probabilities.pop();}}).motion;
  assert.deepEqual([one.temperatureUK.map(v=>v[2]),one.meanOccupation.map(v=>v[2]),one.temperatureTotalUK[2]],[[null,null,null],[null,null,null],null]);
  assert.ok(one.momentum[0].samples.at(-1)<10,`${one.momentum[0].samples}`);
  for(const [label,change] of [
    ['no block',d=>{delete d.motion;}],['an axis',d=>{d.motion.axis='x';}],['no total temperature',d=>{delete d.motion.temperatureTotalUK;}],
    ['a total short of a sample',d=>{d.motion.temperatureTotalUK.pop();}],['a negative total error',d=>{d.motion.temperatureTotalErrorUK[1]=-.1;}],
    ['one axis missing',d=>{delete d.motion.temperatureUK.z;}],['no regime',d=>{delete d.motion.classical;}],['no trajectories',d=>{d.motion.trajectories=0;}],
    ['a loss that decreases',d=>{d.motion.lossProbability[2]=0;}],['an unknown key',d=>{d.motion.axes=['x','y','z'];}],
    ['a mean velocity, no longer given',d=>{d.motion.meanVelocityMps=d.motion.meanOccupation;}],['a push, no longer given',d=>{d.motion.pushMps2=d.motion.meanOccupation;}],
    ['a negative temperature',d=>{d.motion.temperatureUK.x[1]=-1;}],['a total that is a number',d=>{d.diagnostics.approximations.totals.temperature=0;}],
    ['no temperature total',d=>{delete d.diagnostics.approximations.totals.temperature;}],['a velocity total, no longer given',d=>{d.diagnostics.approximations.totals.velocity=null;}],
    ['no ledger',d=>{delete d.diagnostics.approximations;}],['a ledger key',d=>{d.diagnostics.approximations.total=1;}],['no totals',d=>{delete d.diagnostics.approximations.totals;}],['a negative total',d=>{d.diagnostics.approximations.totals.temperature.error=-1;}],['a negative estimate',d=>{d.diagnostics.approximations.items[0].estimate=-1;}],
    ['an item without its action',d=>{delete d.diagnostics.approximations.items[1].action;}],['an empty flag',d=>{d.diagnostics.approximations.flagged='';}],['an empty ledger note',d=>{d.diagnostics.approximations.note='';}],
    ['no hints, listed',d=>{d.diagnostics.approximations.hints=[];}],['an empty hint',d=>{d.diagnostics.approximations.hints=[''];}],['hints as one sentence',d=>{d.diagnostics.approximations.hints='提示';}],
  ])assert.throws(()=>readSample('tilt0',change),/运动结果/,label);
  assert.throws(()=>readSample('tilt0',d=>{d.populationAccuracy.requestedTolerance=.01;}),/布居精度/);
  // A block nobody asked for is refused (its accuracy made one at ε, so the block is what is refused).
  const unasked=v4Result('tilt0',states);Object.assign(unasked.populationAccuracy,{requestedTolerance:.01,sampleErrors:unasked.timesUs.map(()=>0),estimatedMaximumError:0});
  assert.throws(()=>normalizeDynamicsResult(unasked,scene),/运动结果/);
});

test('a motion trajectory is tested against its own target, 5 %: above it marked, unread said so, both from the structured fields alone',()=>{
  // A result's sample errors with the lists the adapter writes for them (adapter.rs `result`): `beyond` every one
  // above 5 %, `unread` every one null, the state partial exactly where either has any.
  const errors=values=>d=>{const a=d.populationAccuracy,beyond=values.flatMap((e,i)=>e!==null&&e>.05?[i]:[]),unread=values.flatMap((e,i)=>e===null?[i]:[]),partial=beyond.length+unread.length>0;
    Object.assign(a,{sampleErrors:values,estimatedMaximumError:Math.max(0,...values.filter(e=>e!==null)),status:partial?'estimated-partial':'estimated-converged'});
    for(const [key,list] of [['beyond',beyond],['unread',unread]])if(list.length)a[key]=list;else delete a[key];
    if(partial)a.reason='test reason';else delete a.reason;};
  const base=[0,.03,.03,.03,.03,.03,.03,.03,.03,.03,.01],at=(...pairs)=>{const v=base.slice();for(let i=0;i<pairs.length;i+=2)v[pairs[i]]=pairs[i+1];return v;};
  const said=r=>[partialSentence(r.timesUs,sampleErrors(r),sampleBeyond(r),'μs',resultTolerance(r)),unreadSentence(r.timesUs,sampleUnread(r),'μs')];
  // The real result: at most 4.96 %, within 5 % -- nothing marked, nothing said.
  const within=readSample(),tolerance=resultTolerance(within);
  assert.equal(tolerance,POPULATION_TOLERANCE);
  assert.ok(within.populationAccuracy.estimatedMaximumError>.049&&within.populationAccuracy.estimatedMaximumError<=.05);
  assert.deepEqual([outsideRuns(sampleBeyond(within)),said(within)],[[],['','']]);
  // 6.2 % at 300 μs: marked, and the words name the 5 % it was tested against, never ε.
  const over=readSample('tilt0',errors(at(3,.062))),limit=resultTolerance(over);
  assert.deepEqual(said(over),['t = 300 μs 误差最大 6.2%，目标 5%','']);
    // Unread at 300 μs: partial, no number, said to be unread -- never within, never zero.
  const unread=readSample('tilt0',errors(at(3,null)));
  assert.deepEqual([unread.populationAccuracy.status,unread.populationAccuracy.unread,unread.populationAccuracy.beyond,unread.populationAccuracy.sampleErrors[3]],['estimated-partial',[3],undefined,null]);
  assert.deepEqual(said(unread),['','t = 300 μs 误差未读出']);
  // A result with an output unread has no largest error: the largest of the numbers read (3 %, within the target) is
  // not the result's; with every output after t = 0 unread (a checkpoint before the first formal reading) the field
  // is the exact initial sample's 0 alone -- no number either, never zero. Every output read: the result's own.
  assert.deepEqual([unread.populationAccuracy.estimatedMaximumError,largestError(unread.populationAccuracy)],[.03,undefined]);
  const early=readSample('tilt0',errors(base.map((_,k)=>k?null:0)));
  assert.deepEqual([early.populationAccuracy.estimatedMaximumError,early.populationAccuracy.unread.length,largestError(early.populationAccuracy)],[0,10,undefined]);
  assert.equal(largestError(over.populationAccuracy),.062);assert.equal(largestError(within.populationAccuracy),within.populationAccuracy.estimatedMaximumError);
  // Both: the rest are the samples read.
  assert.deepEqual(said(readSample('tilt0',errors(at(3,null,5,.062,6,.07)))),['t = 500 μs–600 μs 误差最大 7%，目标 5%','t = 300 μs 误差未读出']);
  // A state the numbers do not carry is refused: a number above 5 % not listed, one listed within, a null not listed,
  // one listed with a number, partial with neither, converged with either, a largest number not the largest.
  for(const [label,change] of [
    ['above, not listed',d=>{errors(at(3,.062))(d);delete d.populationAccuracy.beyond;}],['listed, within',d=>{errors(at(3,.062))(d);d.populationAccuracy.sampleErrors[3]=.04;d.populationAccuracy.estimatedMaximumError=.04;}],
    ['null, not listed',d=>{errors(at(3,null))(d);delete d.populationAccuracy.unread;}],['listed unread, a number',d=>{errors(at(3,null))(d);d.populationAccuracy.sampleErrors[3]=.01;}],
    ['partial with neither',d=>{d.populationAccuracy.status='estimated-partial';d.populationAccuracy.reason='test reason';}],
    ['converged, unread',d=>{errors(at(3,null))(d);d.populationAccuracy.status='estimated-converged';delete d.populationAccuracy.reason;}],
    ['an empty list',d=>{d.populationAccuracy.beyond=[];}],['a largest number not the largest',d=>{errors(at(3,null))(d);d.populationAccuracy.estimatedMaximumError=.05;}],
  ])assert.throws(()=>readSample('tilt0',change),/布居精度/,label);
  // No marker text: the ledger's flag is a sentence to show, read apart from the state -- the state follows the numbers.
  assert.equal(readSample('tilt0',d=>{errors(at(3,.062))(d);delete d.diagnostics.approximations.flagged;}).populationAccuracy.status,'estimated-partial');
  assert.equal(readSample('tilt0',d=>{d.diagnostics.approximations.flagged='输出 3：误差超出目标（温度）';}).populationAccuracy.status,'estimated-converged');
  // The state is the whole run's (FINAL §2.5, §2.8): every population sample within, a temperature unread at some
  // outputs -- partial, no sample listed, the reason naming them, the ledger's hint saying which and why. Partial with
  // neither a listed sample nor a word of the ledger stays refused (above).
  const motionShort=readSample('tilt0',d=>{Object.assign(d.populationAccuracy,{status:'estimated-partial',reason:'1 个时刻（最早 t = 300 µs）温度误差读不出'});
    d.diagnostics.approximations.hints=['输出 3：总温度的误差读不出（步长）'];d.motion.temperatureTotalErrorUK[3]=null;});
  assert.deepEqual([motionShort.populationAccuracy.status,motionShort.populationAccuracy.beyond,motionShort.populationAccuracy.unread],['estimated-partial',undefined,undefined]);
  // Each shortfall its own state (2026-12-09): the temperature unread there -- a temperature with its error none -- is
  // unread, not beyond; an output with no temperature at all (fewer than two atoms held) is nothing to estimate, neither.
  assert.deepEqual(temperatureUnread(motionShort.motion).map((u,k)=>u?k:-1).filter(k=>k>=0),[3]);
  assert.deepEqual(shortfalls(motionShort),{beyond:false,unread:true});
  const none={...motionShort.motion,temperatureTotalUK:motionShort.motion.temperatureTotalUK.map((t,k)=>k===3?null:t)};
  assert.deepEqual([temperatureUnread(none).some(Boolean),shortfalls({...motionShort,populationAccuracy:{},motion:none})],[false,{beyond:false,unread:false}]);
  assert.deepEqual(shortfalls({populationAccuracy:{},motion:{...none,approximations:{flagged:'输出 3：误差最大为目标的 1.20 倍'}}}),{beyond:true,unread:false});
  // A value beyond its target says its error and the target; one with no number says unread, never "beyond".
  assert.equal(exceedsNote(.062,limit),'（误差 6.2%，目标 5%）');assert.equal(UNREAD_NOTE,'（误差未读出）');
  // A trajectory of the population core is tested against ε.
  assert.equal(resultTolerance({populationAccuracy:{requestedTolerance:POPULATION_TOLERANCE}}),POPULATION_TOLERANCE);
  // The app's own sentences (app.ts: the status line, a checkpoint's words, the levels chart's notes) take a trajectory's
  // tolerance from the result. The fixed target shown for p̄(T) applies only to the mean.
  const app=readFileSync(new URL('../src/app.ts',import.meta.url),'utf8');
  assert.doesNotMatch(app,/(errorPercent|small)\(POPULATION_TOLERANCE\)/);
  const naming=app.split('\n').filter(line=>/(errorPercent|small)\(MEAN_TOLERANCE\)/.test(line));
  assert.ok(naming.length>0&&naming.every(line=>/mean/.test(line)),naming.join('\n'));
  // No sentence of the app says an estimate above its target is within it.
  assert.doesNotMatch(app,/统计证据|WITHIN_BY_EVIDENCE/);
});

test('the chart titles say what the engine computes: the loss, the trap light, T\'s window, n̄, the initial ensemble, the statistics, the target on T',()=>{
  const solver=new URL('../rust-solver/',import.meta.url),source=path=>readFileSync(new URL(path,solver),'utf8');
  // The loss (motion-atom scene.rs `loss`, motion-step trajectory.rs): the loss energy first above the escape value
  // E_cap = 0, the far value, wherever the atom is -- the trap's region is no part of it.
  assert.match(source('motion-atom/src/scene.rs'),/Loss \{ energy: kinetic \+ potential, escape: 0\.0 \}/);
  assert.match(source('motion-step/src/trajectory.rs'),/if loss\.energy > loss\.escape \{/);
  // The trap light is the tweezer alone: a beam of its frequency beside it is refused (request.rs `validate`).
  assert.match(source('motion-atom/src/request.rs'),/l != self\.trap_beam && b\.frequency_index == tweezer\.frequency_index/);
  // T and n̄ over one trap period about t, cut at t = 0 and kept centred (observe.rs `Schedule::new`): the half width
  // the smaller of half a period π/ω and t -- from 0 to 2t at first.
  assert.match(source('motion-solve/src/observe.rs'),/omega\.map\(\|w\| \(PI \/ w\)\.min\(t\)\)/);
  assert.ok(TEMPERATURE_WINDOW.includes('一个阱周期')&&TEMPERATURE_WINDOW.includes('0 到 2t'),TEMPERATURE_WINDOW);
  // n̄ of the held atoms' mean κ², the mean velocity in it (motion-stats estimate.rs): k_BT/ħω − ½ only for atoms at
  // rest as a whole. Over the held atoms' number, `all.held`.
  assert.match(source('motion-stats/src/estimate.rs'),/hm \* all\.axes\[a\]\.mean_square \/ all\.held \/ w - 0\.5/);
  assert.match(occupationWords(readMotion().motion),/n̄ = m⟨v²⟩\/ħω − ½/);
  // The initial ensemble: the lowered isothermal of the bound atoms (motion-stats ensemble.rs), not a Boltzmann factor
  // cut at the escape.
  assert.match(source('motion-stats/src/ensemble.rs'),/f\(r, κ\) ∝ \(e\^\{−E\/k_BT\} − 1\)₊/);
  // The statistics: Student's t at the normal's tail beyond z (motion-stats estimate.rs `Estimate::interval`), wider
  // than two standard errors over few groups.
  assert.match(source('motion-stats/src/estimate.rs'),/student_t_quantile\(\(self\.groups - 1\) as f64, 0\.5 \* sidak\(tail, looks\)\) \* se/);
  // The held atoms' targets (motion-solve looks.rs `target`): T's √((0.1T)² + T_sc²), the velocity's and the push's
  // 10 % with their floors, each over the held share 1 − L.
  assert.match(source('motion-solve/src/looks.rs'),/let held = \|x: f64\| held_target\(x, 1\.0 - o\.loss\.value\);/);
  assert.match(source('motion-solve/src/looks.rs'),/fn temperature_target\(t: f64, t_sc: f64\) -> f64 \{\s*\(TEMPERATURE_TARGET \* t\)\.hypot\(t_sc\)/);
  // A motion trajectory's sample errors are its total estimates against its own target.
  // The mirror's λ/4 plate: the field mirrored about the fast axis (reflection.ts).
});

test('the populations of a motion result are P, held and in each state, shown as the engine gives them: with 丢失 they add up to one; rows that do not are refused',()=>{
  let raw;const result=readMotion(d=>{raw=d.populations;}),loss=result.motion.lossProbability,initial=pgc().dynamics.initialStateId;
  // As given: no rescaling in the app (one number for what is shown and what the engine books).
  result.states.forEach((s,i)=>assert.deepEqual(result.populations[s.id],raw.map(row=>row[i]),s.id));
  assert.deepEqual(loss,[0,.1,.2]);
  result.timesUs.forEach((_,k)=>{
    const states=result.states.reduce((sum,s)=>sum+result.populations[s.id][k],0);
    assert.ok(Math.abs(states+loss[k]-1)<1e-12,`sample ${k}: ${states} + ${loss[k]}`);
  });
  assert.deepEqual(result.populations[initial],[1,.9,.8]);assert.deepEqual(result.totalExcited,[0,0,0]);
  // 丢失 is a curve: shown when asked for, drawn in the neutral ink.
  const shown=withPopulationGroups(result,[LOSS_CURVE.id]);assert.deepEqual(shown.populations.loss,loss);assert.equal(result.populations.loss,undefined,'the solver\'s data stay');
  const plotted=populationData(shown.timesUs,shown.populations,[initial,'loss'],{[initial]:'Initial',...PLOT_LABELS});
  assert.deepEqual(plotted.declaration.cell[0].labels,['Initial','Lost']);assert.deepEqual(plotted.event.values,[1,loss[0],.9,loss[1],.8,loss[2]]);
  // Without motion there is no loss to show.
  const plain={...result};delete plain.motion;assert.equal(withPopulationGroups(plain,[LOSS_CURVE.id]).populations.loss,undefined);
  // Rows summing to one where atoms are lost (the held atom's p), or short of 1 − L, are refused.
  const index=d=>d.states.findIndex(s=>(s.id??s)===initial);
  assert.throws(()=>readMotion(d=>{d.populations=d.populations.map(row=>row.map((_,i)=>+(i===index(d))));}),/布居矩阵/);
  assert.throws(()=>readMotion(d=>{d.populations[2][index(d)]=.7;}),/布居矩阵/);
});

test('温度与 n̄: a curve per axis and the total temperature; a plot\'s words are English, and no error channel is committed',()=>{
  const result=readMotion(),temperature=temperatureData(result.timesUs,result.motion),occupation=occupationData(result.timesUs,result.motion);
  assert.deepEqual(temperature.declaration.cell[0].labels,['x','y','z','Total']);assert.deepEqual(occupation.declaration.cell[0].labels,['x','y','z']);
  assert.deepEqual([temperature.declaration.value,temperature.declaration.point[0].role,temperature.declaration.point[0].unit],[{name:'T',unit:'uK',validity:['curve']},'sample-time','us']);
  assert.match(occupationWords(result.motion),/x 100\.5、y 100\.5、z 19\.3 kHz/);
  // Sample 1, in Point-then-Cell order: the three axes, then the total. The total's error is not a channel of the
  // Dataset (no plot reads it): it is said in the accuracy words.
  assert.deepEqual([temperature.event.values[4],temperature.event.values[7]],[30,31]);assert.deepEqual(Object.keys(temperature.event).sort(),['ordinal','signal','values']);
  assert.equal(occupation.event.values[5],4.5);
  // The names a plot typesets (mathtext: desktop-native plots.rs): n̄ and v_x; a density's unit per µm, or per m/s
  // written s·m⁻¹ (m/s^-1 would read m/s⁻¹).
  const [velocity,position]=[['momentum',0],['position',2]].map(([kind,axis])=>distributionData(result.timesUs,result.motion,kind,axis,[0]).declaration);
  assert.deepEqual([occupation.declaration.value.name,velocity.point[0].name,velocity.point[0].unit,velocity.value.unit,position.point[0].name,position.point[0].unit,position.value.unit],
    ['$\\bar{n}$','$v_x$','m/s','s*m^-1','z','um','um^-1']);
  // n̄ under half a quantum is a value like any other.
  const below=readMotion(d=>{for(const a of ['x','y','z'])d.motion.meanOccupation[a]=[-.2,.5,1.5];});assert.deepEqual(occupationData(below.timesUs,below.motion).event.values.slice(0,3),[-.2,-.2,-.2]);
});

test('the photons: a panel between T and n̄ where the result carries them, 780 nm, 795 nm and their sum per atom, per time interval or cumulative; an older result has none',()=>{
  const photons={D2:[0,12,30],D1:[0,1,1.5]},result=readMotion(d=>{d.motion.photonsPerAtom=structuredClone(photons);});
  assert.deepEqual(result.motion.photonsPerAtom,photons);
  // Per interval (the default): a sample's count less the one before; none at the first sample, which has none before it.
  const curves=data=>data.declaration.cell[0].labels.map((label,k)=>[label,data.event.values.filter((_,i)=>i%3===k)]);
  const interval=photonData(result.timesUs,result.motion,'interval');
  assert.deepEqual(curves(interval),[['780 nm (D2)',[null,12,18]],['795 nm (D1)',[null,1,.5]],['Total',[null,13,18.5]]]);assert.equal(interval.declaration.value.name,'Photons per interval');
  const cumulative=photonData(result.timesUs,result.motion,'cumulative');
  assert.deepEqual(curves(cumulative).map(curve=>curve[1]),[[0,12,30],[0,1,1.5],[0,13,31.5]]);assert.equal(cumulative.declaration.value.name,'Photons (cumulative)');
  // An older result (no photonsPerAtom): no Dataset; a count below zero or not 0 at t = 0 is refused.
  const older=readMotion();assert.equal(older.motion.photonsPerAtom,undefined);assert.equal(photonData(older.timesUs,older.motion,'interval'),undefined);
  assert.throws(()=>readMotion(d=>{d.motion.photonsPerAtom={D2:[0,-1,2],D1:[0,0,0]};}),/运动结果/);
  assert.throws(()=>readMotion(d=>{d.motion.photonsPerAtom={D2:[1,2,3],D1:[0,0,0]};}),/运动结果/);
  assert.throws(()=>readMotion(d=>{d.motion.photonsPerAtom={D2:[0,1,2]};}),/运动结果/);
});

test('the examples: five scenes in the tweezer on D2, four moving from |2,+2⟩ at 100 μK, the fifth held from F=1; a retro-reflection is the app\'s mirror',()=>{
  assert.deepEqual(EXAMPLES.map(e=>[e.key,e.label]),[['mot','MOT'],['pgc1d','1D PGC'],['pgc3d','3D PGC'],['probe','Probe with reflection'],['pushout','Pushout depump']]);
  assert.equal(STARTUP_EXAMPLE,'pgc3d');
  assert.throws(()=>exampleScene('three'),/没有示例/);
  const scenes=Object.fromEntries(EXAMPLES.map(e=>[e.key,roundtrip(exampleScene(e.key))]));
  for(const {key,label} of EXAMPLES){
    const s=scenes[key],held=key==='pushout';assert.equal(s.name,label);assert.equal(s.tweezer.beam.id,'tweezer',key);assert.ok(!s.lasers.some(l=>l.id==='tweezer'),key);assert.equal(solveRefusal(s),'',key);
    assert.deepEqual(s.dynamics.motion,{...defaultMotion(),enabled:!held,temperatureUK:EXAMPLE_TEMPERATURE_UK},key);
    assert.deepEqual([s.dynamics.initialStateId,s.dynamics.initialState,s.dynamics.durationUs,s.dynamics.durationUnit,s.dynamics.samples],
      ['ground-2-2',held?{kind:'unpolarized',manifold:'F1'}:undefined,held?PUSHOUT_DURATION_US:EXAMPLE_DURATION_US,'ms',EXAMPLE_SAMPLES],key);
    assert.ok(s.lasers.every(l=>l.line==='D2'),key);assert.equal(buildFullMasterModel(s,s.dynamics,request(s)).motion.trapBeamId,'tweezer',key);
  }
  const laser=(s,id)=>lights(s).find(l=>l.id===id),round=x=>Math.round(x*1e9)/1e9+0;
  const weights=(s,id)=>{const p=polarization(laser(s,id),s.fields);return [p.minus,p.pi,p.plus].map(round);},vector=(s,id)=>directionVector(s.fields,laser(s,id).direction).map(round);
  const mirrors=s=>lights(s).map(l=>[l.id,l.reflection?.of??null,l.reflection?.quarterWave??null]),D2=(Fg,Fe,offsetMHz)=>({base:{kind:'transition',line:'D2',Fg,Fe},offsetMHz});
  // The MOT (the startup scene; called the 3D PGC until 2026-12-10): B = 0 (its axis along x); the tweezer along z, π;
  // σ+σ− cooling pairs along x, y and z, each a beam and its reflection through the λ/4 plate (the handedness about its
  // own k kept: σ+ and σ− about the pair's axis), the z pair of the other helicity; a repump. The tweezer and seven lasers.
  const mot=scenes.mot,gamma=RB87.D2.gammaHz/(2*Math.PI*1e6),trap=mot.tweezer.beam;assert.equal(mot.lasers.length,7);assert.equal(mot.fields[0].magnitudeG,0);
  assert.deepEqual([trap.id,trap.frequency,trap.intensityMode,trap.powerMW,trap.waistUm,vector(mot,'tweezer'),weights(mot,'tweezer')],['tweezer',{wavelengthNm:852},'power',MOT.tweezerMW,MOT.tweezerWaistUm,[0,0,1],[0,1,0]]);
  assert.deepEqual(mirrors(mot),[['tweezer',null,null],['cool-x',null,null],['cool-x-reflection','cool-x',true],['cool-y',null,null],['cool-y-reflection','cool-y',true],['cool-z',null,null],['cool-z-reflection','cool-z',true],['repump',null,null]]);
  const cooling=mot.lasers.filter(l=>l.id.startsWith('cool-')),free=D2(2,3,MOT.coolingDetuningGamma*gamma);
  for(const l of cooling)assert.deepEqual([l.reflection?laser(mot,l.reflection.of).frequency:l.frequency,laserFrequencyMHz(l),laserIntensityMWcm2(l)],[free,laserFrequencyMHz(laser(mot,'cool-x')),MOT.coolingMWcm2],l.id);
  assert.deepEqual(cooling.map(l=>vector(mot,l.id)),[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]);
  assert.deepEqual(cooling.map(l=>l.ellipticityDeg),[45,45,45,45,-45,-45]);assert.deepEqual([weights(mot,'cool-x'),weights(mot,'cool-x-reflection')],[[0,0,1],[1,0,0]]);
  assert.deepEqual([laser(mot,'repump').frequency,laser(mot,'repump').intensityMWcm2],[D2(1,2,0),MOT.repumpMWcm2]);
  // Probe with reflection, at zero field: the probe along the field's axis +z tilted 4° toward the tweezer's +x, circular
  // about its own k (σ+ on z but for the tilt's share), 100 μW (typed in μW) in a 1 mm waist, 40 MHz red; its reflection
  // through the λ/4 plate keeps the handedness about its own k (σ− on z); the tweezer at 1.5 mK.
  const probe=scenes.probe,p=laser(probe,'probe');assert.equal(probe.fields[0].magnitudeG,0);
  assert.deepEqual([LAB.probeMW,LAB.probeWaistUm,PROBE.offsetMHz,PROBE.tiltDeg],[.1,1000,-40,4]);
  assert.deepEqual(mirrors(probe),[['tweezer',null,null],['probe',null,null],['probe-reflection','probe',true],['repump',null,null]]);
  assert.deepEqual([p.frequency,p.intensityMode,p.powerMW,p.powerUnit,p.waistUm],[D2(2,3,PROBE.offsetMHz),'power',LAB.probeMW,'μW',LAB.probeWaistUm]);
  const lean=PROBE.tiltDeg*Math.PI/180,turning=[(1-Math.cos(lean))**2/4,Math.sin(lean)**2/2,(1+Math.cos(lean))**2/4].map(round);
  assert.deepEqual([vector(probe,'probe'),vector(probe,'probe-reflection')],[[Math.sin(lean),0,Math.cos(lean)],[-Math.sin(lean),0,-Math.cos(lean)]].map(v=>v.map(round)));
  assert.deepEqual([weights(probe,'probe'),weights(probe,'probe-reflection'),weights(probe,'tweezer'),laser(probe,'tweezer').powerMW],[turning,[...turning].reverse(),[0,1,0],LAB.tweezerMW]);
  assert.deepEqual(laser(probe,'repump').frequency,D2(1,2,0));
  // Its repump across the tweezer (x) and the field's axis (z): along +y, π -- the lab's, as in the 1D PGC scene.
  assert.deepEqual([vector(probe,'repump'),weights(probe,'repump')],[[0,1,0],[0,1,0]]);
  // Pushout depump: that probe alone -- no reflection, no repump -- on the atom in F=1, held at the focus.
  const pushout=scenes.pushout;assert.deepEqual(mirrors(pushout),[['tweezer',null,null],['probe',null,null]]);
  assert.deepEqual([pushout.fields,laser(pushout,'probe'),laser(pushout,'tweezer')],[probe.fields,p,laser(probe,'tweezer')]);
  // 1D PGC in the field, the lab's: B along +z; the probe at 100 μW (typed in μW), along +z tilted 5° toward the tweezer's
  // axis +x -- shown and edited as θ′ = 5°, φ′ = 0 from +z --, circular about its own k (σ+ on B but for the tilt's
  // share), and the PGC beam against it, circular of the probe's handedness about its own k (σ− on B but for the tilt's),
  // of the probe's power and waist, red of it by the |2,m⟩ → |2,m+2⟩ splitting -- the Raman resonance of the pair for
  // the atom at rest. A circular beam at θ from B: σ± (1 ± cos θ)²/4, π sin²θ/2.
  const field=scenes.pgc1d,[f,g]=['probe','pgc'].map(id=>laser(field,id)),tilt=PGC1D.tiltDeg*Math.PI/180;
  assert.deepEqual([PGC1D.probeOffsetMHz,PGC1D.tiltDeg],[-20,5]);
  assert.deepEqual([field.fields[0].magnitudeG,directionVector(field.fields,field.fields[0].direction)],[PGC1D.fieldG,[0,0,1]]);
  assert.deepEqual(mirrors(field).map(([id,of])=>[id,of]),[['tweezer',null],['probe',null],['pgc',null],['repump',null]]);
  assert.deepEqual([f.direction,f.powerMW,f.powerUnit,f.waistUm],[{reference:{kind:'axis',axis:'+z'},thetaDeg:5,phiDeg:0},LAB.probeMW,'μW',LAB.probeWaistUm]);
  assert.ok(Math.abs(laserIntensityMWcm2(f)-2*LAB.probeMW/(Math.PI*(LAB.probeWaistUm*1e-4)**2))<1e-9&&Math.abs(laserIntensityMWcm2(f)-6.366)<1e-3,`${laserIntensityMWcm2(f)} mW/cm²`);
  assert.deepEqual([vector(field,'probe'),vector(field,'pgc')],[[Math.sin(tilt),0,Math.cos(tilt)],[-Math.sin(tilt),0,-Math.cos(tilt)]].map(v=>v.map(round)));
  const circular=[(1-Math.cos(tilt))**2/4,Math.sin(tilt)**2/2,(1+Math.cos(tilt))**2/4];
  for(const [id,expected] of [['probe',circular],['pgc',circular.slice().reverse()]])weights(field,id).forEach((w,q)=>assert.ok(Math.abs(w-expected[q])<1e-8,`${id}: ${weights(field,id)} against ${expected}`));
  assert.deepEqual(weights(field,'tweezer'),[0,1,0]);
  assert.deepEqual([f.frequency,g.frequency,g.powerMW,g.waistUm,laserIntensityMWcm2(g)],[D2(2,3,PGC1D.probeOffsetMHz),D2(2,3,PGC1D.probeOffsetMHz-2*F2_LARMOR_MHZ_PER_G*PGC1D.fieldG),f.powerMW,f.waistUm,laserIntensityMWcm2(f)]);
  // The repump across the tweezer (x) and the cooling pair (z): along +y, π.
  assert.deepEqual([vector(field,'tweezer'),vector(field,'repump'),weights(field,'repump'),laser(field,'repump').frequency],[[1,0,0],[0,1,0],[0,1,0],D2(1,2,0)]);
  const E=Object.fromEntries(analyze(field).ground.map(l=>[l.id,l.energyMHz])),raman=laserFrequencyMHz(f)-laserFrequencyMHz(g);
  for(const m of [-2,-1,0])assert.ok(Math.abs(raman-(E[`ground-2-${m+2}`]-E[`ground-2-${m}`]))<5e-3,`${raman} MHz against |2,${m}⟩ → |2,${m+2}⟩`);
  assert.ok(Math.abs(F2_LARMOR_MHZ_PER_G-.6996)<1e-4,`${F2_LARMOR_MHZ_PER_G} MHz/G`);
  // 3D PGC in the field: the 1D PGC scene as it is but for the probe's and the PGC beam's tilt -- exactly along ±z, B's
  // axis: pure σ+ and σ− on B (the user's, 2026-12-10) --, and a σ+σ− pair along +x and one along +y -- each a beam of the
  // probe's power and waist, circular of positive handedness about its own k, and its reflection through the λ/4 plate --,
  // of one frequency: the +y beam's is the +x beam's, which starts at the mean of the probe's and the PGC beam's. Across B
  // each is π for half its power, σ+ and σ− for a quarter each.
  const cube=scenes.pgc3d,[cx,cy]=['cool-x','cool-y'].map(id=>laser(cube,id)),side=['cool-x','cool-x-reflection','cool-y','cool-y-reflection'];
  assert.deepEqual(mirrors(cube),[['tweezer',null,null],['probe',null,null],['pgc',null,null],['repump',null,null],...side.map(id=>[id,id.endsWith('-reflection')?id.slice(0,6):null,id.endsWith('-reflection')?true:null])]);
  assert.deepEqual(cube.fields,field.fields);for(const id of ['tweezer','repump'])assert.deepEqual(laser(cube,id),laser(field,id),id);
  for(const id of ['probe','pgc'])assert.deepEqual({...laser(cube,id),direction:null},{...laser(field,id),direction:null},id);
  assert.deepEqual([laser(cube,'probe').direction,laser(cube,'pgc').direction],[{reference:{kind:'axis',axis:'+z'},thetaDeg:0,phiDeg:0},{reference:{kind:'axis',axis:'+z'},thetaDeg:180,phiDeg:180}]);
  assert.deepEqual([vector(cube,'probe'),vector(cube,'pgc'),weights(cube,'probe'),weights(cube,'pgc')],[[0,0,1],[0,0,-1],[0,0,1],[1,0,0]]);
  assert.deepEqual([cx.frequency,cy.frequency],[D2(2,3,PGC1D.probeOffsetMHz-F2_LARMOR_MHZ_PER_G*PGC1D.fieldG),{base:{kind:'laser',id:'cool-x'},offsetMHz:0}]);
  const mean=(laserFrequencyMHz(f)+laserFrequencyMHz(g))/2;for(const l of [cx,cy])assert.ok(Math.abs(laserFrequencyMHz(l)-mean)<1e-6,`${l.id}: ${laserFrequencyMHz(l)} MHz against ${mean}`);
  assert.deepEqual(side.map(id=>vector(cube,id)),[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]]);
  for(const l of [cx,cy])assert.deepEqual([l.ellipticityDeg,l.powerMW,l.powerUnit,l.waistUm],[45,LAB.probeMW,'μW',LAB.probeWaistUm],l.id);
  for(const id of side)assert.deepEqual(weights(cube,id),[.25,.5,.25],id);
});

test('the motion engine\'s sentences are shown in Chinese',()=>{
  const solver=new URL('../rust-solver/',import.meta.url),source=path=>readFileSync(new URL(path,solver),'utf8');
  // Shown: written in Chinese, or an English sentence solver-words.ts translates -- with 10 in each placeholder, the
  // longest duration in seconds as its translation has it.
  const shown=text=>chinese(text)||solverText(filled(text,'10'))!==filled(text,'10');
  // The engine (the v4 crates rust-solver/motion-*/src) and its adapter: every sentence of the shipped code -- a
  // refusal, the method, the ledger's items, a flag, a hint, a note -- is shown. What an assertion says goes with a
  // fault in the program, to no user. No user meets these, so none is read:
  // - the tests' own code: each crate's files are those its root (lib.rs) reaches by the modules its shipped code
  //   declares (rust-sentences.mjs `rustModules`) -- a module declared under #[cfg(test)], and every file declared from
  //   one (tests.rs, motion-solve's measure.rs, testing.rs, ...), is compiled in the tests alone, as the items under
  //   #[cfg(test)] within a file are (`rustLiterals`);
  // - the profiling feature's (off in every released build): its items under #[cfg(feature = "prof")];
  // - what goes to standard error alone, the lane's log (`eprintln!`: the adapter's run record), and the stage log
  //   (motion-core trace.rs, `trace::line`: off unless the measurement entry turns it on).
  //   The stage log's own text is built in `line`'s closure or in a function only it calls: those functions, by name;
  // - the step's timed parts (motion-core parts.rs): their names and table go to the measurement entry alone
  //   (`measure::measure` prints them; nothing reaches a result, a record or a log), the whole file.
  const ASSERTED=['assert!','assert_eq!','assert_ne!','debug_assert!','debug_assert_eq!','debug_assert_ne!','expect','unreachable!','panic!','compile_error!','eprintln!'];
  const PROFILED=['line','trace_reading'];
  const STAGE_LOG={'motion-solve/src/pilot.rs':['worst_looks'],'motion-solve/src/product.rs':['trace_family'],'motion-solve/src/looks.rs':['parts'],'motion-model/src/tables/read.rs':['describe']};
  // A file's text without the named functions (each from `fn name` through its body's closing brace).
  const without=(file,text)=>(STAGE_LOG[file]??[]).reduce((rest,name)=>{
    const at=rest.search(new RegExp(`fn ${name}\\b`));assert.ok(at>=0,`${file}: fn ${name}`);
    let i=rest.indexOf('{',at),depth=0;for(;i<rest.length;i++){if(rest[i]==='{')depth++;else if(rest[i]==='}'&&--depth===0)break;}
    return rest.slice(0,at)+rest.slice(i+1);
  },text);
  const reached=[],open=['motion-core','motion-atom','motion-stats','motion-model','motion-step','motion-solve'].map(crate=>`${crate}/src/lib.rs`);
  while(open.length){
    const file=open.pop();reached.push(file);
    // A module's file: its #[path] beside the declaring file; else name.rs or name/mod.rs in the declaring file's own
    // folder where it is lib.rs or mod.rs, in the folder of its name otherwise.
    const dir=file.slice(0,file.lastIndexOf('/')+1),own=/\/(lib|mod)\.rs$/.test(file)?dir:file.slice(0,-3)+'/';
    for(const {name,path} of rustModules(source(file))){
      const found=path!==undefined?[dir+path]:[own+name+'.rs',own+name+'/mod.rs'];
      const hit=found.find(f=>existsSync(new URL(f,solver)));
      assert.ok(hit,`${file}: mod ${name} at ${found}`);
      open.push(hit);
    }
  }
  const files=['src/adapter.rs',...reached.filter(path=>path!=='motion-atom/src/request.rs'&&path!=='motion-core/src/parts.rs')];
  assert.ok(!files.some(path=>/\/tests(\.rs|\/)|measure\.rs$/.test(path)),`a test module shipped: ${files}`);
  assert.ok(files.length>20&&files.includes('motion-model/src/fold/point.rs')&&files.includes('motion-solve/src/product.rs'),`${files.length} files`);
  let sentences=0;
  for(const file of files)for(const {text,within} of rustLiterals(without(file,source(file)))){
    if(within.some(name=>PROFILED.includes(name)))continue;
    if(!chinese(text)&&!(english(text)&&!within.some(name=>ASSERTED.includes(name))))continue;
    sentences++;assert.ok(shown(text),`${file}: ${text}`);
  }
  assert.ok(sentences>60,`${sentences} sentences`);
  // The request (motion-atom/src/request.rs). What a scene or a setting can meet is shown: motion along an axis or in a
  // plane, a tweezer that is a plane wave and an initial state on an excited state in Chinese; the mean, the duration
  // and the samples translated. Its other refusals are of
  // requests off the contract, which the app's own model (full-master-model.ts) does not send: in English, as written.
  const request=source('motion-atom/src/request.rs'),constant=name=>new RegExp(`const ${name}: &str = "([^"]+)";`).exec(request)?.[1]??'';
  for(const name of ['ONLY_3D','NO_WAIST','ON_GROUND'])assert.ok(chinese(constant(name)),name);
  const translated=rustLiterals(request).map(l=>l.text).filter(text=>english(text)&&shown(text));
  assert.deepEqual(translated,[constant('TRAJECTORY_ALONE'),'The trajectory duration must be a positive finite time',
    'The trajectory duration is limited to {} s (requested {} s)','A trajectory has 2 to {MOST_SAMPLES} samples (requested {samples})',
    // The same two refusals on the output times themselves (`Request::check_times`).
    'A trajectory has 2 to {MOST_SAMPLES} samples (requested {})','The trajectory duration is limited to {} s (requested {} s)']);
  assert.equal(solverText(constant('TRAJECTORY_ALONE')),'运动只算时间演化，不算长期布居。');
});
