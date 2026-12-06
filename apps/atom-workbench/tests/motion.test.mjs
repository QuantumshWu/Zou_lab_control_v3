// Motion (ui-design.md §6.20–§6.21): the tweezer the operator designates, the scene file, the model's
// motion block, the request (no device: the CPU, the one there is), the strict reader of a motion result (populations of the
// held atom with 丢失 beside them), the temperature chart and the examples.
import test from 'node:test';
import assert from 'node:assert/strict';
import {setTimeout as pause} from 'node:timers/promises';
import {DEFAULT_MOTION_TEMPERATURE_UK,NEW_LASER_POWER_MW,NEW_LASER_WAIST_UM,defaultMotion,defaultScene,newLaser} from '../dist/js/atom-workbench/src/types.js';
import {RB87,analyze,composeMagneticField,laserFrequencyMHz,laserIntensityMWcm2,polarization,resolveSceneFrequencies} from '../dist/js/atom-workbench/src/physics.js';
import {laserWaistUm,normalizeLaserIntensity,setLaserIntensityMode,writeLaserPower} from '../dist/js/atom-workbench/src/laser-intensity.js';
import {directionVector,invert,rotate} from '../dist/js/atom-workbench/src/direction.js';
import {MOTION_FRAME,motionRefusal,motionRequest,motionTemperatureReading,readMotionRequest,setMotionTemperature} from '../dist/js/atom-workbench/src/motion.js';
import {keepTweezer,setTweezer,tweezerOf,tweezerRefusal} from '../dist/js/atom-workbench/src/tweezer.js';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {EXAMPLES,EXAMPLE_DURATION_US,EXAMPLE_SAMPLES,EXAMPLE_TEMPERATURE_UK,F2_LARMOR_MHZ_PER_G,LAB,PGC1D,PGC3D,STARTUP_EXAMPLE,exampleScene} from '../dist/js/atom-workbench/src/examples.js';
import {meanInputsKey,trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {plannedSolve} from '../dist/js/atom-workbench/src/solve-plan.js';
import {DynamicsClient,normalizeDynamicsResult} from '../dist/js/atom-workbench/src/solver-client.js';
import {solverText} from '../dist/js/atom-workbench/src/solver-words.js';
import {approximationTotal,exceedsNote,ledgerRows,outsideRuns,partialSentence,resultTolerance,sampleBeyond,sampleErrors,sampleUnread,unreadSentence} from '../dist/js/atom-workbench/src/accuracy.js';
import {definitionNotes,modelNotes} from '../dist/js/atom-workbench/src/model-notes.js';
import {POPULATION_TOLERANCE} from '../dist/js/atom-workbench/src/types.js';
import {SEMICLASSICAL_POPULATION_TARGET} from '../dist/js/atom-workbench/src/solver-types.js';
import {typedDigits} from '../dist/js/atom-workbench/src/unit-input.js';
import {FULL_MODEL_SCHEMA,HTTP_PROTOCOL,NATIVE_PROTOCOL} from '../dist/js/atom-workbench/src/solver-protocol.js';
import {prepareNativeSolve} from '../scripts/native-protocol.mjs';
import {populationChart,populationColor} from '../dist/js/atom-workbench/src/population-chart.js';
import {LOSS_CURVE,withPopulationGroups} from '../dist/js/atom-workbench/src/population-selection.js';
import {PHOTON_INKS,PHOTON_TOTAL_WIDTH,TEMPERATURE_WINDOW,TOTAL_INK,TOTAL_WIDTH,lineReading,motionSeries,photonSeries,seriesChart} from '../dist/js/atom-workbench/src/motion-chart.js';
import {MOTION_DIAGNOSTICS,motionBlock,motionResult,v4Result} from './native-result.mjs';
import {spherical} from './directions.mjs';
import {existsSync,readFileSync} from 'node:fs';
import {chinese,english,filled,rustLiterals,rustModules} from './rust-sentences.mjs';

const N=32,C=299792458;
const axis=name=>({reference:{kind:'axis',axis:name},thetaDeg:0,phiDeg:0});
/** The 3D PGC example: the 852 nm tweezer along z, σ+σ− cooling pairs along x, y and z (a beam and its λ/4 reflection each), a
 * repump, B = 0, motion on at EXAMPLE_TEMPERATURE_UK. */
const pgc=()=>exampleScene('pgc3d');
const roundtrip=scene=>validateScene(JSON.parse(JSON.stringify(scene)));
/** The motion request of a scene's settings. */
const request=scene=>motionRequest(scene.dynamics);

test('motion is on by default: the default scene\'s 852 nm tweezer is designated and on, new lasers are given by power and waist',()=>{
  const scene=defaultScene();
  assert.deepEqual(scene.dynamics.motion,{enabled:true,temperatureUK:DEFAULT_MOTION_TEMPERATURE_UK,temperatureUnit:'μK'});
  assert.equal(tweezerOf(scene)?.id,'tweezer');assert.equal(tweezerOf(scene).enabled,true);assert.equal(motionRefusal(scene),'');
  // A new laser: a cooling or probe beam, 50 μW in a 1 mm waist -- about 3.2 mW/cm² at the atom.
  const laser=normalizeLaserIntensity(newLaser('new','激光 1','D2'));
  assert.deepEqual([laser.intensityMode,laser.powerMW,laser.waistUm,laser.powerUnit,laser.waistUnit,laser.intensityUnit],['power',NEW_LASER_POWER_MW,NEW_LASER_WAIST_UM,'μW','mm','mW/cm²']);
  assert.ok(Math.abs(laserIntensityMWcm2(laser)-2*.05/(Math.PI*.1**2))<1e-12,`${laserIntensityMWcm2(laser)}`);
  assert.deepEqual(laser.frequency,{base:{kind:'transition',line:'D2',Fg:2,Fe:3},offsetMHz:0});
  assert.deepEqual(newLaser('d1','激光 2','D1').frequency,{base:{kind:'transition',line:'D1',Fg:2,Fe:2},offsetMHz:0});
});

test('the tweezer is the one laser designated: designating another moves it, removing it drops it, and motion needs it',()=>{
  const scene=defaultScene(),[probe,tweezer]=scene.lasers;
  setTweezer(scene,probe);assert.equal(tweezerOf(scene),probe,'designating another moves it');
  setTweezer(scene,undefined);assert.equal(scene.tweezerId,undefined);assert.equal(tweezerOf(scene),undefined);
  assert.throws(()=>setTweezer(scene,{...tweezer,id:'elsewhere'}),/不是场景中的激光/);
  // Motion needs it, on, bright and focused at the atom; each refusal names the laser.
  assert.equal(motionRefusal(scene),'运动需要光镊：请在一束激光的参数中打开“设为光镊”，或在布居演化页关闭“运动”。');
  setTweezer(scene,tweezer);assert.equal(motionRefusal(scene),'');
  tweezer.enabled=false;assert.equal(tweezerRefusal(scene),'运动需要光镊：光镊「光镊」已关闭。');tweezer.enabled=true;
  writeLaserPower(tweezer,0,'mW');assert.equal(tweezerRefusal(scene),'运动需要光镊：光镊「光镊」的强度为零。');writeLaserPower(tweezer,4,'mW');
  setLaserIntensityMode(tweezer,'intensity');assert.match(tweezerRefusal(scene),/^运动需要光镊：光镊「光镊」按局域强度给出，是平面波；/);
  setLaserIntensityMode(tweezer,'na');assert.equal(tweezerRefusal(scene),'','NA mode is a Gaussian beam focused at the atom');
  // The model refuses motion with the same words; off, nothing is refused.
  delete scene.tweezerId;assert.throws(()=>buildFullMasterModel(scene,scene.dynamics,{axis:'3d',temperatureUK:30}),/^Error: 运动需要光镊：请在一束激光的参数中打开“设为光镊”/);
  scene.dynamics.motion.enabled=false;assert.equal(motionRefusal(scene),'');
  // A laser leaving the scene takes its designation with it; another leaving keeps it.
  const kept=defaultScene();kept.lasers=kept.lasers.filter(l=>l.id!=='probe');keepTweezer(kept);assert.equal(kept.tweezerId,'tweezer');
  kept.lasers=[];keepTweezer(kept);assert.equal(kept.tweezerId,undefined);
});

test('the scene file keeps the tweezer and the motion, no device; a file from before that names one opens; another file is refused with the field named',()=>{
  const scene=defaultScene(),loaded=roundtrip(scene);
  assert.equal(loaded.tweezerId,'tweezer');assert.deepEqual(loaded.dynamics.motion,scene.dynamics.motion);
  scene.dynamics.motion={enabled:false,temperatureUK:1500,temperatureUnit:'mK'};assert.deepEqual(roundtrip(scene).dynamics.motion,scene.dynamics.motion);
  // A file saved before 2026-12-04 names the device ("gpu" or "cpu"): it opens, the device dropped.
  for(const device of ['gpu','cpu']){const old=JSON.parse(JSON.stringify(defaultScene()));old.dynamics.motion.device=device;assert.deepEqual(validateScene(old).dynamics.motion,defaultScene().dynamics.motion,device);}
  const none=defaultScene();delete none.tweezerId;assert.equal(Object.hasOwn(roundtrip(none),'tweezerId'),false,'no tweezer: none');
  const file=()=>JSON.parse(JSON.stringify(defaultScene()));
  for(const [label,change,reason] of [
    ['a tweezer that is no laser',f=>{f.tweezerId='nowhere';},/tweezerId 应为场景中一束激光的 ID/],['a tweezer that is no text',f=>{f.tweezerId=7;},/tweezerId 应为 1 至 64 个字符的文本/],
    ['no motion',f=>{delete f.dynamics.motion;},/dynamics 缺少 motion/],['a motion axis',f=>{f.dynamics.motion.axis='x';},/dynamics\.motion 含有未知字段 axis/],
    ['another device',f=>{f.dynamics.motion.device='tpu';},/dynamics\.motion\.device/],
    ['no temperature',f=>{f.dynamics.motion.temperatureUK=0;},/dynamics\.motion\.temperatureUK/],['a temperature unit',f=>{f.dynamics.motion.temperatureUnit='nK';},/dynamics\.motion\.temperatureUnit/],
    ['a version-2 file',f=>{f.version=2;},/^Error: 场景文件不符合当前格式（version 3）：version 为 2，应为 3$/],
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

/** Σ_j drive.cos + (H0 − H0 without beams) = H(t = 0, r = 0), from the model; and from the beams. */
function hamiltonianAtOrigin(model){
  const re=model.hReal.map((h,k)=>h-model.motion.hamiltonian.real[k]+model.drives.reduce((s,d)=>s+d.cos.real[k],0));
  const im=model.hImag.map((h,k)=>h-model.motion.hamiltonian.imag[k]+model.drives.reduce((s,d)=>s+d.cos.imag[k],0));
  const fromBeams={re:Array(N*N).fill(0),im:Array(N*N).fill(0)};
  for(const b of model.motion.beams)for(const X of [b.coupling,b.counterCoupling])for(let i=0;i<N;i++)for(let j=0;j<N;j++){
    const k=i*N+j,t=j*N+i;fromBeams.re[k]+=X.real[k]+X.real[t];fromBeams.im[k]+=X.imag[k]-X.imag[t];
  }
  return {model:{re,im},beams:fromBeams};
}
const largest=(a,b)=>Math.max(...a.re.map((x,k)=>Math.hypot(x-(b?b.re[k]:0),a.im[k]-(b?b.im[k]:0))));

test('the motion block: 3D in the lab frame, the trap beam named, a waist exactly on the Gaussian beams; at the atom the beams add up to the drives',()=>{
  // A cooling beam given by power and waist is a Gaussian beam too: it carries its waist, and is no trap.
  const scene=pgc(),cooling=scene.lasers.find(l=>l.id==='cool-x');setLaserIntensityMode(cooling,'power');resolveSceneFrequencies(scene);
  const model=buildFullMasterModel(scene,scene.dynamics,request(scene)),m=model.motion,f=model.frequencyCoordinates.frequenciesMHz;
  assert.deepEqual([m.axis,m.trapBeamId],['3d','tweezer']);assert.equal(m.beams.length,8);
  const {model:h,beams}=hamiltonianAtOrigin(model);assert.ok(largest(h,beams)<=1e-12*largest(beams),`${largest(h,beams)}`);
  const reference=scene.lasers.find(l=>l.id===model.referenceLaserId);assert.equal(f.at(-1),laserFrequencyMHz(reference));
  for(const b of m.beams){
    const laser=scene.lasers.find(l=>l.id===b.id),detuning=b.frequencyIndex.reduce((s,n,k)=>s+n*f[k],0);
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
  assert.deepEqual(m.frameFrequenciesMHz,model.frameFrequenciesMHz);assert.equal(m.massKg,RB87.massKg);assert.equal(m.temperatureUK,EXAMPLE_TEMPERATURE_UK);
  // Another laser designated moves the trap; without motion the model is as before.
  setTweezer(scene,cooling);assert.equal(buildFullMasterModel(scene,scene.dynamics,request(scene)).motion.trapBeamId,'cool-x');
  const plain=buildFullMasterModel(scene,scene.dynamics);assert.equal(plain.motion,undefined);
  assert.deepEqual({h:plain.hReal,d:plain.drives,c:plain.collapse},{h:model.hReal,d:model.drives,c:model.collapse});
});

test('the optical reference is of the light other than the tweezer: beside that light the tweezer has a frequency axis of its own; alone it is the reference',()=>{
  // The default scene's probe made weak and far (1e-6 mW/cm², 2 GHz off F=2 → F′=2): the 852 nm tweezer mixes most.
  const scene=defaultScene(),probe=scene.lasers.find(l=>l.id==='probe');Object.assign(probe,{intensityMWcm2:1e-6});probe.frequency.offsetMHz=2000;resolveSceneFrequencies(scene);
  assert.equal(buildFullMasterModel(scene,scene.dynamics).referenceLaserId,'tweezer','without motion no beam is a trap: the largest mixing, the tweezer');
  const model=buildFullMasterModel(scene,scene.dynamics,request(scene)),f=model.frequencyCoordinates.frequenciesMHz,beams=model.motion.beams;
  assert.equal(model.referenceLaserId,'probe');assert.equal(f.at(-1),laserFrequencyMHz(probe));
  // The engine's test (scene.rs `tweezer_axis`): an axis before the carrier on which the tweezer's index is nonzero and every other beam's zero.
  const tweezer=beams.find(b=>b.id==='tweezer'),own=f.slice(0,-1).findIndex((_,i)=>tweezer.frequencyIndex[i]!==0&&beams.every(b=>b===tweezer||b.frequencyIndex[i]===0));
  assert.ok(own>=0,JSON.stringify(beams.map(b=>[b.id,b.frequencyIndex])));
  // No light but the tweezer: it is the reference, its index zero, the carrier its own frequency.
  probe.enabled=false;
  const alone=buildFullMasterModel(scene,scene.dynamics,request(scene));
  assert.equal(alone.referenceLaserId,'tweezer');assert.deepEqual(alone.motion.beams.map(b=>[b.id,b.frequencyIndex]),[['tweezer',[0]]]);
  assert.deepEqual(alone.frequencyCoordinates.frequenciesMHz,[laserFrequencyMHz(tweezerOf(scene))]);
});

/** C ρ C† summed over operators. */
function dissipated(operators,rho){
  const out={re:Array(N*N).fill(0),im:Array(N*N).fill(0)};
  for(const c of operators)for(let i=0;i<N;i++)for(let j=0;j<N;j++)for(let k=0;k<N;k++){
    const a={re:c.real[i*N+k],im:c.imag[i*N+k]};if(!a.re&&!a.im)continue;
    for(let l=0;l<N;l++){const b={re:c.real[j*N+l],im:-c.imag[j*N+l]};if(!b.re&&!b.im)continue;const r={re:rho.re[k*N+l],im:rho.im[k*N+l]};
      const ar={re:a.re*r.re-a.im*r.im,im:a.re*r.im+a.im*r.re};out.re[i*N+j]+=ar.re*b.re-ar.im*b.im;out.im[i*N+j]+=ar.re*b.im+ar.im*b.re;}
  }
  return out;
}
test('the Cartesian emission operators on the lab axes are the model\'s spontaneous emission, in the drives\' polarization convention',()=>{
  // A tilted field: the quantization frame is not the lab's.
  const scene=pgc();Object.assign(scene.fields[0],{magnitudeG:2.5,direction:{reference:{kind:'angles',thetaDeg:37,phiDeg:-21},thetaDeg:0,phiDeg:0}});
  const model=buildFullMasterModel(scene,scene.dynamics,request(scene)),rho={re:Array(N*N).fill(0),im:Array(N*N).fill(0)};
  for(let i=0;i<N;i++)for(let j=0;j<=i;j++){const a=Math.sin(3*i+7*j),b=i===j?0:Math.cos(5*i-2*j);rho.re[i*N+j]=rho.re[j*N+i]=a;rho.im[i*N+j]=b;rho.im[j*N+i]=-b;}
  const cartesian=dissipated(model.motion.emission,rho),spherical$=dissipated(model.collapse,rho);
  assert.ok(largest(cartesian,spherical$)<=1e-13*largest(spherical$));
  // The convention: a laser's amplitudes are e_q*·ε on the quantization axis (q = −1, 0, +1), the
  // basis the emission operators are combined in.
  const frame=composeMagneticField(scene.fields).frame;
  for(const [theta,phi,psi,chi] of [[0,0,0,45],[90,30,10,-20],[133,-71,-40,7],[180,0,25,45]]){
    const laser={...structuredClone(scene.lasers[1]),direction:spherical(theta,phi),polarizationAngleDeg:psi,ellipticityDeg:chi},p=polarization(laser,scene.fields);
    const c=Math.cos(chi*Math.PI/180),s=Math.sin(chi*Math.PI/180),re=p.u.map(x=>c*x),im=p.v.map(x=>s*x);
    const [xr,yr,zr]=rotate(invert(frame),re),[xi,yi,zi]=rotate(invert(frame),im),h=Math.SQRT1_2;
    const expected=[{re:h*(xr-yi),im:h*(xi+yr)},{re:zr,im:zi},{re:-h*(xr+yi),im:-h*(xi-yr)}];
    expected.forEach((e,q)=>assert.ok(Math.hypot(e.re-p.amplitudes[q].re,e.im-p.amplitudes[q].im)<1e-12,`${theta},${phi},${psi},${chi}: q=${q-1}`));
  }
  // Along the field (z, at B along z) the z component is the π operator itself.
  const along=pgc();Object.assign(along.fields[0],{magnitudeG:3,direction:axis('+z')});
  const pi=buildFullMasterModel(along,along.dynamics,request(along)),axial=pi.motion.emission[2];
  assert.ok(axial.real.every((x,k)=>x===pi.collapse[1].real[k])&&axial.imag.every((x,k)=>x===pi.collapse[1].imag[k]));
  assert.deepEqual(MOTION_FRAME,[[1,0,0],[0,1,0],[0,0,1]]);
});

test('a motion trajectory is its own request: its key holds the motion, the tweezer and the waists; the mean\'s key does not',()=>{
  const scene=pgc(),off=structuredClone(scene);off.dynamics.motion.enabled=false;
  const key=s=>trajectoryInputsKey(s,s.dynamics),changed=change=>{const s=structuredClone(scene);change(s);return key(s);};
  assert.notEqual(key(scene),key(off));
  for(const [label,change] of [['the temperature',s=>{s.dynamics.motion.temperatureUK=40;}],
    ['the tweezer',s=>{s.tweezerId='cool-x';}],['a waist',s=>{s.lasers[0].waistUm=1.5;s.lasers[0].intensityAnchor=undefined;}]])assert.notEqual(changed(change),key(scene),label);
  // The same intensity at the atom as a plane wave: the internal model is the same, the motion's is not.
  const plane=structuredClone(scene),offPlane=structuredClone(off);for(const s of [plane,offPlane])setLaserIntensityMode(s.lasers[0],'intensity');
  assert.equal(laserIntensityMWcm2(plane.lasers[0]),laserIntensityMWcm2(scene.lasers[0]));
  assert.notEqual(key(plane),key(scene));assert.equal(key(offPlane),key(off));
  // Off, the tweezer is no part of it; the mean is the internal state's either way.
  assert.equal(changed(s=>{s.dynamics.motion.enabled=false;delete s.tweezerId;}),key(off));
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
  assert.deepEqual(Object.keys(payload.model.motion.beams.find(b=>b.id==='tweezer')).sort(),
    ['counterCoupling','coupling','direction','electricField','frequencyIndex','id','intensityMWcm2','name','outsideShift','waistUm','waveNumberPerUm']);
  // Each beam's static shift through the states outside the model: Hermitian; the tweezer's on |2,+2⟩ about −0.11 MHz at its focus.
  const shift=payload.model.motion.beams.find(b=>b.id==='tweezer').outsideShift,two=payload.model.states.indexOf('ground-2-2');
  const size=Math.max(...shift.real.map(Math.abs)),transposed=k=>(k%N)*N+Math.floor(k/N);
  assert.ok(shift.real.every((x,k)=>Math.abs(x-shift.real[transposed(k)])<=1e-12*size)&&shift.imag.every((x,k)=>Math.abs(x+shift.imag[transposed(k)])<=1e-12*size));
  assert.ok(Math.abs(shift.real[two*N+two]/(2*Math.PI)+.113)<.01,`${shift.real[two*N+two]/(2*Math.PI)} MHz`);
  // No motion: no block.
  const plain=prepareNativeSolve({scene,options:{...options,motion:undefined}}).payload;
  assert.equal(plain.model.motion,undefined);
  for(const [label,change] of [['an axis',o=>{o.motion={axis:'x',temperatureUK:30};}],['a plane',o=>{o.motion={axis:'xy',temperatureUK:30};}],['no temperature',o=>{o.motion={axis:'3d',temperatureUK:-1};}],
    ['an unknown motion key',o=>{o.motion={axis:'3d',temperatureUK:30,trajectories:64};}],['no motion object',o=>{o.motion=null;}],
    ['a mean',o=>{o.includeMean=true;}]]){
    const o=structuredClone(options);change(o);assert.throws(()=>prepareNativeSolve({scene,options:o}),error=>error.code==='invalid-options',label);
  }
  assert.deepEqual(readMotionRequest({axis:'3d',temperatureUK:12.5}),{axis:'3d',temperatureUK:12.5});
  // Without a tweezer the model is refused, saying why.
  const loose=pgc();delete loose.tweezerId;assert.throws(()=>prepareNativeSolve({scene:loose,options}),/运动需要光镊/);
});

test('the client sends the motion with a trajectory alone, no device; no motion with a mean (the atom at rest) or without motion',async t=>{
  const calls=[],client=new DynamicsClient({fetch:async(url,init)=>new Promise(resolve=>calls.push({resolve,body:JSON.parse(init.body)})),debounceMs:0,clientId:'motion'});t.after(()=>client.dispose());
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
  assert.match(approximationTotal(m.approximations),/^布居 3\.9%（目标 5%），温度 4\.5%（目标 17%）；未超出$/);
  // A kind with no total (null: no output of it has a number) is said to have none, never written as a zero.
  const unbooked=readSample('tilt0',d=>{Object.assign(d.diagnostics.approximations.totals,{temperature:null});}).motion;
  assert.equal(unbooked.approximations.totals.temperature,null);
  assert.match(approximationTotal(unbooked.approximations),/^布居 3\.9%（目标 5%），温度无账；未超出$/);
  assert.equal(Object.hasOwn(m,'device')||Object.hasOwn(m,'deviceNote'),false);
  assert.deepEqual([result.populationAccuracy.status,result.populationAccuracy.requestedTolerance,result.mean.status],['estimated-converged',.05,'not-requested']);
  // S3: the 8-state model does not hold. Every sample after t = 0 beyond its target (the loss), the ledger's flag on
  // it; no atom held at any of them, so the rows P are 0 there, read (T has no estimate);
  // the hints apart from the flag (the model not holding among them); the totals' line says both apart.
  const s3=readSample('s3'),a=s3.motion.approximations;
  assert.deepEqual([s3.populationAccuracy.status,s3.populationAccuracy.beyond,s3.populationAccuracy.unread],['estimated-partial',Array.from({length:20},(_,k)=>k+1),undefined]);
  assert.ok(s3.states.every(s=>s3.populations[s.id].slice(1).every(p=>p===0)),'no atom held: every P 0');
  assert.match(a.flagged,/^输出 1–20：误差超出目标/);assert.equal(a.hints.length,4);assert.ok(a.hints.some(h=>/^8 态模型在这里不成立/.test(h)),`${a.hints}`);
  assert.match(approximationTotal(a),/；超出目标（见下）$/);assert.match(approximationTotal({...m.approximations,hints:['提示']}),/；未超出（另有提示，见下）$/);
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
  // A result's sample errors with the lists the adapter writes for them (motion_adapter.rs `result`): `beyond` every one
  // above 5 %, `unread` every one null, the state partial exactly where either has any.
  const errors=values=>d=>{const a=d.populationAccuracy,beyond=values.flatMap((e,i)=>e!==null&&e>.05?[i]:[]),unread=values.flatMap((e,i)=>e===null?[i]:[]),partial=beyond.length+unread.length>0;
    Object.assign(a,{sampleErrors:values,estimatedMaximumError:Math.max(0,...values.filter(e=>e!==null)),status:partial?'estimated-partial':'estimated-converged'});
    for(const [key,list] of [['beyond',beyond],['unread',unread]])if(list.length)a[key]=list;else delete a[key];
    if(partial)a.reason='test reason';else delete a.reason;};
  const base=[0,.03,.03,.03,.03,.03,.03,.03,.03,.03,.01],at=(...pairs)=>{const v=base.slice();for(let i=0;i<pairs.length;i+=2)v[pairs[i]]=pairs[i+1];return v;};
  const initial=pgc().dynamics.initialStateId,chart=r=>populationChart(r,[initial],{[initial]:'初态'},{showTotalExcited:false});
  const said=r=>[partialSentence(r.timesUs,sampleErrors(r),sampleBeyond(r),'μs',resultTolerance(r),sampleUnread(r)),unreadSentence(r.timesUs,sampleUnread(r),'μs')];
  // The real result: at most 4.96 %, within 5 % (the population core's ε is 1 %) -- nothing marked, nothing said.
  const within=readSample(),tolerance=resultTolerance(within);
  assert.equal(tolerance,SEMICLASSICAL_POPULATION_TARGET);assert.notEqual(tolerance,POPULATION_TOLERANCE);
  assert.ok(within.populationAccuracy.estimatedMaximumError>.049&&within.populationAccuracy.estimatedMaximumError<=.05);
  assert.deepEqual([outsideRuns(sampleBeyond(within)),said(within)],[[],['','']]);assert.doesNotMatch(chart(within),/accuracy-band|超过/);
  // 6.2 % at 300 μs: marked, and the words name the 5 % it was tested against, never ε.
  const over=readSample('tilt0',errors(at(3,.062))),limit=resultTolerance(over);
  assert.deepEqual(said(over),['t = 300 μs 估计误差最大 6.2%（超过 5%），其余时刻 ≤ 5%','']);
  assert.match(chart(over),/超过 5%/);assert.doesNotMatch(chart(over),/超过 1%/);
  // Unread at 300 μs: partial, no number, said to be unread -- never within, never zero.
  const unread=readSample('tilt0',errors(at(3,null)));
  assert.deepEqual([unread.populationAccuracy.status,unread.populationAccuracy.unread,unread.populationAccuracy.beyond,unread.populationAccuracy.sampleErrors[3]],['estimated-partial',[3],undefined,null]);
  assert.deepEqual(said(unread),['','t = 300 μs 布居误差读不出（不当作零）']);assert.doesNotMatch(chart(unread),/accuracy-band/);
  // Both: the rest are the samples read.
  assert.deepEqual(said(readSample('tilt0',errors(at(3,null,5,.062,6,.07)))),['t = 500 μs–600 μs 估计误差最大 7%（超过 5%），其余读出的时刻 ≤ 5%','t = 300 μs 布居误差读不出（不当作零）']);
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
  const motionShort=readSample('tilt0',d=>{Object.assign(d.populationAccuracy,{status:'estimated-partial',reason:'1 个时刻（最早 t = 300 µs）的温度超出目标或误差读不出（见计算详情）'});
    d.diagnostics.approximations.hints=['输出 3：温度的误差读不出（时间步长一项读不出，不当作零），这些输出不判是否在目标内'];});
  assert.deepEqual([motionShort.populationAccuracy.status,motionShort.populationAccuracy.beyond,motionShort.populationAccuracy.unread],['estimated-partial',undefined,undefined]);
  assert.equal(exceedsNote(.062,limit),'（估计误差 6.2%，超过 5%）');assert.equal(exceedsNote(null,limit),'（估计误差 未知，超过 5%）');
  // A trajectory of the population core is tested against ε.
  assert.equal(resultTolerance({populationAccuracy:{requestedTolerance:POPULATION_TOLERANCE}}),POPULATION_TOLERANCE);
  // The app's own sentences (app.ts: the status line, a checkpoint's words, the levels chart's notes) take a trajectory's
  // tolerance from the result: ε is written only in what is said of p̄(T), the population core's mean.
  const app=readFileSync(new URL('../src/app.ts',import.meta.url),'utf8');
  const naming=app.split('\n').filter(line=>/(errorPercent|small)\(POPULATION_TOLERANCE\)/.test(line));
  assert.ok(naming.length>0&&naming.every(line=>/mean/.test(line)),naming.join('\n'));
  // No sentence of the app says an estimate above its target is within it.
  assert.doesNotMatch(app,/统计证据|WITHIN_BY_EVIDENCE/);
});

test('the notes and the chart titles say what the engine computes: the loss, the trap light, T\'s window, n̄, the initial ensemble, the statistics, the target on T',()=>{
  const notes=definitionNotes()+modelNotes(),solver=new URL('../rust-solver/',import.meta.url),source=path=>readFileSync(new URL(path,solver),'utf8');
  // The loss (motion-atom scene.rs `loss`, motion-step trajectory.rs): the loss energy first above the escape value
  // E_cap = 0, the far value, wherever the atom is -- the trap's region is no part of it.
  assert.match(source('motion-atom/src/scene.rs'),/Loss \{ energy: kinetic \+ potential, escape: 0\.0 \}/);
  assert.match(source('motion-step/src/trajectory.rs'),/if loss\.energy > loss\.escape \{/);
  assert.match(notes,/能量[^。]*第一次高于远处的值[^。]*就算丢失，不论它此时在哪里/);
  assert.doesNotMatch(notes,/区域之外仍被束缚的原子不算丢失/);
  // The trap light is the tweezer alone: a beam of its frequency beside it is refused (request.rs `validate`).
  assert.match(source('motion-atom/src/request.rs'),/l != self\.trap_beam && b\.frequency_index == tweezer\.frequency_index/);
  assert.match(notes,/“设为光镊”的那一束光，只有这一束/);
  assert.doesNotMatch(notes,/连同与它同频的各束光/);
  // T and n̄ over one trap period about t, cut at t = 0 and kept centred (observe.rs `Schedule::new`): the half width
  // the smaller of half a period π/ω and t -- from 0 to 2t at first.
  assert.match(source('motion-solve/src/observe.rs'),/omega\.map\(\|w\| \(PI \/ w\)\.min\(t\)\)/);
  const [temperature,occupation]=motionSeries(readMotion().motion);
  assert.ok(temperature.title.includes(TEMPERATURE_WINDOW)&&TEMPERATURE_WINDOW.includes('一个阱周期')&&TEMPERATURE_WINDOW.includes('0 到 2t'),temperature.title);
  assert.match(notes,/一个阱周期内的平均（t 不到半个周期时窗口截到 t = 0、仍以 t 为中心，即 0 到 2t/);
  // n̄ of the held atoms' mean κ², the mean velocity in it (motion-stats estimate.rs): k_BT/ħω − ½ only for atoms at
  // rest as a whole. Over the held atoms' number, `all.held`.
  assert.match(source('motion-stats/src/estimate.rs'),/hm \* all\.axes\[a\]\.mean_square \/ all\.held \/ w - 0\.5/);
  assert.match(occupation.title,/n̄ = m⟨v²⟩\/ħω − ½/);assert.match(notes,/⟨v²⟩ 含原子整体的平均速度：没有平均速度时它就是 k<sub>B<\/sub>T\/ħω − ½/);
  // The initial ensemble: the lowered isothermal of the bound atoms (motion-stats ensemble.rs), not a Boltzmann factor
  // cut at the escape.
  assert.match(source('motion-stats/src/ensemble.rs'),/f\(r, κ\) ∝ \(e\^\{−E\/k_BT\} − 1\)₊/);
  assert.ok(notes.includes('降低的等温分布')&&notes.includes('e<sup>−E/k<sub>B</sub>T</sup> − 1'));
  // The statistics: Student's t at the normal's tail beyond z (motion-stats estimate.rs `Estimate::interval`), wider
  // than two standard errors over few groups.
  assert.match(source('motion-stats/src/estimate.rs'),/student_t_quantile\(\(self\.groups - 1\) as f64, 0\.5 \* sidak\(tail, looks\)\) \* se/);
  assert.match(notes,/区间按组数取 Student t，组少时比两倍标准误差宽/);
  // The held atoms' targets (motion-solve looks.rs `target`): T's √((0.1T)² + T_sc²), the velocity's and the push's
  // 10 % with their floors, each over the held share 1 − L.
  assert.match(source('motion-solve/src/looks.rs'),/let held = \|x: f64\| held_target\(x, 1\.0 - o\.loss\.value\);/);
  assert.match(source('motion-solve/src/looks.rs'),/fn temperature_target\(t: f64, t_sc: f64\) -> f64 \{\s*\(TEMPERATURE_TARGET \* t\)\.hypot\(t_sc\)/);
  assert.match(notes,/总温度 √\(\(10%·T\)² \+ T<sub>sc<\/sub>²\)/);
  assert.match(notes,/与目标除以仍在光阱中的份额 1 − L 比较/);
  // A motion trajectory's sample errors are its total estimates against its own target.
  assert.match(notes,/按运动自己的目标 5% 判断与标出/);
  // The mirror's λ/4 plate: the field mirrored about the fast axis (reflection.ts).
  assert.match(notes,/ψ′ = ψ − 2θ、χ′ = χ[^。]*θ = ψ 时不变，θ = ψ ± 45° 时转 90°/);
  // A motion solve's assumptions are the motion's: no word of the master equation's unfolded drives or micromotion.
  const scene=pgc(),moving=buildFullMasterModel(scene,scene.dynamics,request(scene)).assumptions,still=buildFullMasterModel(scene,scene.dynamics).assumptions;
  assert.ok(still.some(t=>t.includes('不作 RWA'))&&still.some(t=>t.includes('光频微运动，幅度')));
  assert.ok(!moving.some(t=>t.includes('不作 RWA')||t.includes('光频微运动，幅度')),moving.join('\n'));
  assert.ok(moving.some(t=>t.includes('反向旋转项按裸能级二阶绝热消去'))&&moving.some(t=>t.includes('不含光频微运动')));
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
  const svg=populationChart(shown,[initial,'loss'],{[initial]:'初态',loss:'丢失'},{showTotalExcited:false});
  assert.match(svg,/<polyline data-series-id="loss"[^>]* stroke="#6a6866"/);assert.equal(populationColor('loss'),'#6a6866');
  // Without motion there is no loss to show.
  const plain={...result};delete plain.motion;assert.equal(withPopulationGroups(plain,[LOSS_CURVE.id]).populations.loss,undefined);
  // Rows summing to one where atoms are lost (the held atom's p), or short of 1 − L, are refused.
  const index=d=>d.states.findIndex(s=>(s.id??s)===initial);
  assert.throws(()=>readMotion(d=>{d.populations=d.populations.map(row=>row.map((_,i)=>+(i===index(d))));}),/布居矩阵/);
  assert.throws(()=>readMotion(d=>{d.populations[2][index(d)]=.7;}),/布居矩阵/);
});

test('温度与 n̄: a line per axis and the total temperature apart from them; no standard-error band, the readout says the total T ± 误差 and a lab axis T alone',()=>{
  const result=readMotion(),[temperature,occupation]=motionSeries(result.motion),chart=seriesChart(result.timesUs,[temperature,occupation],'ms');
  assert.deepEqual(temperature.lines.map(l=>[l.name,l.ink,l.width]),[['T（x 轴）','#517FA6',undefined],['T（y 轴）','#B17D4B',undefined],['T（z 轴）','#568C79',undefined],['总温度',TOTAL_INK,TOTAL_WIDTH]]);
  assert.deepEqual(occupation.lines.map(l=>l.name),['n̄（x 轴）','n̄（y 轴）','n̄（z 轴）']);assert.match(occupation.title,/x 100\.5、y 100\.5、z 19\.3 kHz/);
  assert.match(chart,new RegExp(`<polyline points="[^"]+" fill="none" stroke="${TOTAL_INK}" stroke-width="${TOTAL_WIDTH}" data-series-id="temperature-3"`));
  assert.doesNotMatch(chart,/<polygon/,'no band');assert.doesNotMatch(chart,/⟨v⟩|平均速度/,'no velocity');
  assert.equal(lineReading(temperature.lines[3],1,temperature.unit),'31 ± 0.9 μK');assert.equal(lineReading(temperature.lines[0],1,temperature.unit),'30 μK');
  assert.equal(lineReading(occupation.lines[2],1,occupation.unit),'4.5');
  const few=motionSeries(readMotion(d=>{d.motion.temperatureTotalErrorUK[1]=null;}).motion)[0];
  assert.equal(lineReading(few.lines[3],1,few.unit),'31 μK（误差未知）');assert.equal(lineReading(few.lines[3],2,few.unit),'31 ± 0.9 μK');
  // A sample outside the validated regime lies on the grey band of both panels, from half-way to its neighbour.
  const bands=svg=>[...svg.matchAll(/<rect class="reference-band" x="([\d.]+)" y="(\d+)" width="([\d.]+)" height="(\d+)"/g)].map(m=>m.slice(1).map(Number));
  const reference=result.motion.classical.map(inside=>!inside);
  assert.deepEqual(bands(seriesChart(result.timesUs,[temperature,occupation],'ms',{reference})).map(([x,y,w,h])=>[x,x+w,y,y+h]),[[599.5,778,32,176],[599.5,778,212,300]]);
  assert.deepEqual(bands(chart),[]);
});

test('a panel with a line below zero (n̄ under ½ quantum: the readings admit it) runs its axis through zero, zero a grid line',()=>{
  const result=readMotion(d=>{for(const a of ['x','y','z'])d.motion.meanOccupation[a]=[-.2,.5,1.5];}),chart=seriesChart(result.timesUs,motionSeries(result.motion),'ms');
  // The lower panel (212 to 300): ticks from one below −0.2 to one above 1.5; 0 at 300 − 0.5/2·88.
  const ticks=[...chart.matchAll(/<text x="52" y="([\d.]+)" [^>]*>([^<]+)<\/text>/g)].map(m=>[Number(m[1]),m[2]]).filter(t=>t[0]>200);
  assert.deepEqual(ticks.map(t=>t[1]),['−0.5','0','0.5','1','1.5']);
  const zero=ticks.find(t=>t[1]==='0')[0]-4;assert.ok(Math.abs(zero-(300-.5/2*88))<1e-9,`${zero}`);
});

test('the photons: a panel between T and n̄ where the result carries them, 780 nm, 795 nm and their sum per atom, per time interval or cumulative; an older result has none',()=>{
  const photons={D2:[0,12,30],D1:[0,1,1.5]},result=readMotion(d=>{d.motion.photonsPerAtom=structuredClone(photons);});
  assert.deepEqual(result.motion.photonsPerAtom,photons);
  // Per interval (the default): a sample's count less the one before; none at the first sample, which has none before it.
  const interval=photonSeries(result.motion,'interval',result.timesUs,'ms');
  assert.deepEqual(interval.lines.map(l=>[l.name,l.ink,l.width,l.values]),[['780 nm 光子（D2）',PHOTON_INKS.D2,undefined,[null,12,18]],['795 nm 光子（D1）',PHOTON_INKS.D1,undefined,[null,1,.5]],['总光子数',TOTAL_INK,PHOTON_TOTAL_WIDTH,[null,13,18.5]]]);
  assert.deepEqual(interval.lines.map(l=>!!l.under),[false,false,true]);assert.ok(PHOTON_TOTAL_WIDTH>2);
  assert.match(interval.title,/^每个时间段发射的光子数（Δt = 5 ms；每个原子平均，含已丢失的）$/);
  const cumulative=photonSeries(result.motion,'cumulative',result.timesUs,'ms');
  assert.deepEqual(cumulative.lines.map(l=>l.values),[[0,12,30],[0,1,1.5],[0,13,31.5]]);assert.match(cumulative.title,/^自 t = 0 起累计发射的光子数（每个原子平均，含已丢失的）$/);
  assert.equal(lineReading(interval.lines[2],1,interval.unit),'13');assert.equal(lineReading(interval.lines[0],0,interval.unit),'无读数');
  // The panels: T, the photons, n̄ -- each next 88 high and 36 below the one before, the chart as tall as they need.
  const series=motionSeries(result.motion,interval),chart=seriesChart(result.timesUs,series,'ms');
  assert.deepEqual(series.map(s=>s.id),['temperature','photons','occupation']);assert.match(chart,/viewBox="0 0 800 479"/);
  const titles=[...chart.matchAll(/<text x="64" y="(\d+)" [^>]*>([^<]+)<\/text>/g)].filter(m=>m[2].length>6).map(m=>[Number(m[1]),m[2].slice(0,6)]);
  assert.deepEqual(titles,[[19,'温度 T /'],[204,'每个时间段发'],[328,'平均振动量子']]);
  assert.match(chart,new RegExp(`stroke="${PHOTON_INKS.D2}" stroke-width="2" data-series-id="photons-0"`));
  // The sum wider and beneath its two (drawn first), so a part equal to it is seen along its middle; the panel's title
  // named for the switch on its row.
  const drawn=[...chart.matchAll(/data-series-id="(photons-\d)"/g)].map(m=>m[1]);
  assert.deepEqual([...new Set(drawn)],['photons-2','photons-0','photons-1']);
  assert.match(chart,new RegExp(`stroke="${TOTAL_INK}" stroke-width="${PHOTON_TOTAL_WIDTH}" data-series-id="photons-2"`));
  assert.match(chart,/<text x="64" y="204" [^>]*data-panel-title="photons"/);
  // An older result (no photonsPerAtom): no panel, the two of before; a count below zero or not 0 at t = 0 is refused.
  const older=readMotion();assert.equal(older.motion.photonsPerAtom,undefined);assert.equal(photonSeries(older.motion,'interval',older.timesUs),undefined);
  assert.deepEqual(motionSeries(older.motion,undefined).map(s=>s.id),['temperature','occupation']);assert.match(seriesChart(older.timesUs,motionSeries(older.motion),'ms'),/viewBox="0 0 800 355"/);
  assert.throws(()=>readMotion(d=>{d.motion.photonsPerAtom={D2:[0,-1,2],D1:[0,0,0]};}),/运动结果/);
  assert.throws(()=>readMotion(d=>{d.motion.photonsPerAtom={D2:[1,2,3],D1:[0,0,0]};}),/运动结果/);
  assert.throws(()=>readMotion(d=>{d.motion.photonsPerAtom={D2:[0,1,2]};}),/运动结果/);
});

test('the examples: three scenes of the atom moving in its designated tweezer from |2,+2⟩ at 100 μK on D2; a retro-reflection is the app\'s mirror',()=>{
  assert.deepEqual(EXAMPLES.map(e=>e.key),['pgc3d','probe','pgc1d']);assert.equal(STARTUP_EXAMPLE,'pgc3d');
  assert.throws(()=>exampleScene('three'),/没有示例/);
  const scenes=Object.fromEntries(EXAMPLES.map(e=>[e.key,roundtrip(exampleScene(e.key))]));
  for(const {key,label} of EXAMPLES){
    const s=scenes[key];assert.equal(s.name,label);assert.equal(s.tweezerId,'tweezer',key);assert.equal(motionRefusal(s),'',key);
    assert.deepEqual(s.dynamics.motion,{...defaultMotion(),temperatureUK:EXAMPLE_TEMPERATURE_UK},key);
    assert.deepEqual([s.dynamics.initialStateId,s.dynamics.durationUs,s.dynamics.durationUnit,s.dynamics.samples],['ground-2-2',EXAMPLE_DURATION_US,'ms',EXAMPLE_SAMPLES],key);
    assert.ok(s.lasers.every(l=>l.line==='D2'),key);assert.equal(buildFullMasterModel(s,s.dynamics,request(s)).motion.trapBeamId,'tweezer',key);
  }
  const laser=(s,id)=>s.lasers.find(l=>l.id===id),round=x=>Math.round(x*1e9)/1e9+0;
  const weights=(s,id)=>{const p=polarization(laser(s,id),s.fields);return [p.minus,p.pi,p.plus].map(round);},vector=(s,id)=>directionVector(s.fields,laser(s,id).direction).map(round);
  const mirrors=s=>s.lasers.map(l=>[l.id,l.reflection?.of??null,l.reflection?.quarterWave??null]),D2=(Fg,Fe,offsetMHz)=>({base:{kind:'transition',line:'D2',Fg,Fe},offsetMHz});
  // 3D PGC (the startup scene): B = 0 (its axis along x); the tweezer along z, π; σ+σ− cooling pairs along x, y and z, each a beam and its
  // reflection through the λ/4 plate (the handedness about its own k kept: σ+ and σ− about the pair's axis), the z pair
  // of the other helicity; a repump. Eight lasers.
  const pgc3d=scenes.pgc3d,gamma=RB87.D2.gammaHz/(2*Math.PI*1e6),trap=pgc3d.lasers[0];assert.equal(pgc3d.fields[0].magnitudeG,0);
  assert.deepEqual([trap.id,trap.frequency,trap.intensityMode,trap.powerMW,trap.waistUm,vector(pgc3d,'tweezer'),weights(pgc3d,'tweezer')],['tweezer',{wavelengthNm:852},'power',PGC3D.tweezerMW,PGC3D.tweezerWaistUm,[0,0,1],[0,1,0]]);
  assert.deepEqual(mirrors(pgc3d),[['tweezer',null,null],['cool-x',null,null],['cool-x-reflection','cool-x',true],['cool-y',null,null],['cool-y-reflection','cool-y',true],['cool-z',null,null],['cool-z-reflection','cool-z',true],['repump',null,null]]);
  const cooling=pgc3d.lasers.filter(l=>l.id.startsWith('cool-')),free=D2(2,3,PGC3D.coolingDetuningGamma*gamma);
  for(const l of cooling)assert.deepEqual([l.reflection?laser(pgc3d,l.reflection.of).frequency:l.frequency,laserFrequencyMHz(l),laserIntensityMWcm2(l)],[free,laserFrequencyMHz(laser(pgc3d,'cool-x')),PGC3D.coolingMWcm2],l.id);
  assert.deepEqual(cooling.map(l=>vector(pgc3d,l.id)),[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]);
  assert.deepEqual(cooling.map(l=>l.ellipticityDeg),[45,45,45,45,-45,-45]);assert.deepEqual([weights(pgc3d,'cool-x'),weights(pgc3d,'cool-x-reflection')],[[0,0,1],[1,0,0]]);
  assert.deepEqual([laser(pgc3d,'repump').frequency,laser(pgc3d,'repump').intensityMWcm2],[D2(1,2,0),PGC3D.repumpMWcm2]);
  // 光镊 + 探测光 + 回泵光 at zero field: the probe π, 1 mW in a 1 mm waist, 20 MHz red, across the
  // tweezer; its reflection through the λ/4 plate at 45° comes back linear across the axis (lin⊥lin); the tweezer at 1.5 mK.
  const probe=scenes.probe,p=laser(probe,'probe');assert.equal(probe.fields[0].magnitudeG,0);
  assert.deepEqual(mirrors(probe),[['probe',null,null],['probe-reflection','probe',true],['tweezer',null,null],['repump',null,null]]);
  assert.deepEqual([p.frequency,p.intensityMode,p.powerMW,p.waistUm],[D2(2,3,LAB.probeOffsetMHz),'power',LAB.probeMW,LAB.probeWaistUm]);
  assert.deepEqual([weights(probe,'probe'),weights(probe,'probe-reflection'),weights(probe,'tweezer'),laser(probe,'tweezer').powerMW],[[0,1,0],[.5,0,.5],[0,1,0],LAB.tweezerMW]);
  assert.deepEqual(laser(probe,'repump').frequency,D2(1,2,0));
  // Its repump across the tweezer (x) and the field's axis (z): along +y, π -- the lab's, as in the 1D PGC scene.
  assert.deepEqual([vector(probe,'repump'),weights(probe,'repump')],[[0,1,0],[0,1,0]]);
  // 1D PGC in the field, the lab's: B along +z; the probe at 100 μW (typed in μW), along +z tilted 5° toward the tweezer's
  // axis +x -- shown and edited as θ′ = 5°, φ′ = 0 from +z --, circular about its own k (σ+ on B but for the tilt's
  // share), and the PGC beam against it, circular of the probe's handedness about its own k (σ− on B but for the tilt's),
  // of the probe's power and waist, red of it by the |2,m⟩ → |2,m+2⟩ splitting -- the Raman resonance of the pair for
  // the atom at rest. A circular beam at θ from B: σ± (1 ± cos θ)²/4, π sin²θ/2.
  const field=scenes.pgc1d,[f,g]=['probe','pgc'].map(id=>laser(field,id)),tilt=PGC1D.tiltDeg*Math.PI/180;
  assert.deepEqual([PGC1D.powerMW,PGC1D.tiltDeg],[.1,5]);
  assert.deepEqual([field.fields[0].magnitudeG,directionVector(field.fields,field.fields[0].direction)],[PGC1D.fieldG,[0,0,1]]);
  assert.deepEqual(mirrors(field).map(([id,of])=>[id,of]),[['probe',null],['pgc',null],['tweezer',null],['repump',null]]);
  assert.deepEqual([f.direction,f.powerMW,f.powerUnit,f.waistUm],[{reference:{kind:'axis',axis:'+z'},thetaDeg:5,phiDeg:0},PGC1D.powerMW,'μW',LAB.probeWaistUm]);
  assert.ok(Math.abs(laserIntensityMWcm2(f)-2*PGC1D.powerMW/(Math.PI*(LAB.probeWaistUm*1e-4)**2))<1e-9&&Math.abs(laserIntensityMWcm2(f)-6.366)<1e-3,`${laserIntensityMWcm2(f)} mW/cm²`);
  assert.deepEqual([vector(field,'probe'),vector(field,'pgc')],[[Math.sin(tilt),0,Math.cos(tilt)],[-Math.sin(tilt),0,-Math.cos(tilt)]].map(v=>v.map(round)));
  const circular=[(1-Math.cos(tilt))**2/4,Math.sin(tilt)**2/2,(1+Math.cos(tilt))**2/4];
  for(const [id,expected] of [['probe',circular],['pgc',circular.slice().reverse()]])weights(field,id).forEach((w,q)=>assert.ok(Math.abs(w-expected[q])<1e-8,`${id}: ${weights(field,id)} against ${expected}`));
  assert.deepEqual(weights(field,'tweezer'),[0,1,0]);
  assert.deepEqual([f.frequency,g.frequency,g.powerMW,g.waistUm,laserIntensityMWcm2(g)],[D2(2,3,LAB.probeOffsetMHz),D2(2,3,LAB.probeOffsetMHz-2*F2_LARMOR_MHZ_PER_G*PGC1D.fieldG),f.powerMW,f.waistUm,laserIntensityMWcm2(f)]);
  // The repump across the tweezer (x) and the cooling pair (z): along +y, π.
  assert.deepEqual([vector(field,'tweezer'),vector(field,'repump'),weights(field,'repump'),laser(field,'repump').frequency],[[1,0,0],[0,1,0],[0,1,0],D2(1,2,0)]);
  const E=Object.fromEntries(analyze(field).ground.map(l=>[l.id,l.energyMHz])),raman=laserFrequencyMHz(f)-laserFrequencyMHz(g);
  for(const m of [-2,-1,0])assert.ok(Math.abs(raman-(E[`ground-2-${m+2}`]-E[`ground-2-${m}`]))<5e-3,`${raman} MHz against |2,${m}⟩ → |2,${m+2}⟩`);
  assert.ok(Math.abs(F2_LARMOR_MHZ_PER_G-.6996)<1e-4,`${F2_LARMOR_MHZ_PER_G} MHz/G`);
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
  const files=['src/motion_adapter.rs',...reached.filter(path=>path!=='motion-atom/src/request.rs'&&path!=='motion-core/src/parts.rs')];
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
  // and the samples in the words the population core's adapter refuses them with, translated. Its other refusals are of
  // requests off the contract, which the app's own model (full-master-model.ts) does not send: in English, as written.
  const request=source('motion-atom/src/request.rs'),constant=name=>new RegExp(`const ${name}: &str = "([^"]+)";`).exec(request)?.[1]??'';
  for(const name of ['ONLY_3D','NO_WAIST','ON_GROUND'])assert.ok(chinese(constant(name)),name);
  const translated=rustLiterals(request).map(l=>l.text).filter(text=>english(text)&&shown(text));
  assert.deepEqual(translated,[constant('TRAJECTORY_ALONE'),'The trajectory duration must be a positive finite time',
    'The trajectory duration is limited to {} s (requested {} s)','A trajectory has 2 to {MOST_SAMPLES} samples (requested {samples})',
    // The same two refusals on the output times themselves (`Request::check_times`).
    'A trajectory has 2 to {MOST_SAMPLES} samples (requested {})','The trajectory duration is limited to {} s (requested {} s)']);
  assert.equal(solverText(constant('TRAJECTORY_ALONE')),'运动只计算时间演化，不计算长期布居。');
  // The rows' check the adapter shares with the population core's.
  assert.ok(shown(/fn row_errors[^]*?Err\("([^"]+)"/.exec(source('src/lattice_core_adapter.rs'))?.[1]??''));
});
