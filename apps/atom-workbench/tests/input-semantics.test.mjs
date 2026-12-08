import test from 'node:test';
import assert from 'node:assert/strict';
import {defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {analyze,composeMagneticField,laserIntensityMWcm2,laserFrequencyMHz} from '../dist/js/atom-workbench/src/physics.js';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {meanInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {setLaserIntensityMode,setLaserLocalIntensity,setLaserPowerMW,setLaserWaistUm} from '../dist/js/atom-workbench/src/laser-intensity.js';
import {expressionBase,setFrequencyBase,setFrequencyValue} from '../dist/js/atom-workbench/src/laser-frequency.js';
import {field,placeForPure,spherical} from './directions.mjs';
import {beamOf,connected,operators} from './model-operators.mjs';
const roundtrip=scene=>validateScene(JSON.parse(JSON.stringify(scene)));
const key=scene=>meanInputsKey(scene,scene.dynamics);
/** The tweezer placed for a pure π on the scene's field: its static shifts then mix no m, and the model basis is the field's. */
const trapped=s=>{placeForPure(s.tweezer.beam,s.fields,'pi');return s;};
function cycling(){const s=defaultScene();s.fields=[field('b',3,61,19)];Object.assign(s.lasers[0],{direction:spherical(61,19),ellipticityDeg:45});s.dynamics.initialStateId='ground-2-2';return trapped(s);}

test('power/intensity conversion preserves exact local I, edits replace the canonical value, and JSON roundtrips retain it',()=>{
  let s=defaultScene();s.lasers.push({...structuredClone(s.tweezer.beam),id:'far',name:'远失谐光'});let l=s.lasers[1];setLaserIntensityMode(l,'intensity');setLaserLocalIntensity(l,1);
  for(let i=0;i<100;i++){setLaserIntensityMode(l,'power');assert.equal(laserIntensityMWcm2(l),1);assert.notEqual(l.powerMW,4);s=roundtrip(s);l=s.lasers[1];setLaserIntensityMode(l,'intensity');assert.equal(laserIntensityMWcm2(l),1);}
  setLaserIntensityMode(l,'power');const p=l.powerMW;setLaserWaistUm(l,2.4);assert.equal(l.powerMW,p);assert.equal(laserIntensityMWcm2(l),2*p/(Math.PI*2.4**2)*1e8);
  setLaserPowerMW(l,4);assert.equal(laserIntensityMWcm2(l),2*4/(Math.PI*2.4**2)*1e8);
  const before=laserIntensityMWcm2(l);l.powerMW=2;assert.equal(laserIntensityMWcm2(l),before/2,'legacy direct edit invalidates its anchor');
  setLaserIntensityMode(l,'intensity');const current=laserIntensityMWcm2(l);setLaserWaistUm(l,1.2);assert.equal(laserIntensityMWcm2(l),current,'inactive waist does not change local-I input');
  setLaserLocalIntensity(l,1e14);setLaserIntensityMode(l,'power');assert.equal(laserIntensityMWcm2(roundtrip(s).lasers[1]),1e14,'converted values do not encounter unrelated parser caps');
  setLaserWaistUm(l,.05);setLaserPowerMW(l,10000);const edgeI=laserIntensityMWcm2(l);assert.ok(edgeI>1e12);setLaserIntensityMode(l,'intensity');assert.equal(l.intensityMWcm2,edgeI);s=roundtrip(s);l=s.lasers[1];setLaserIntensityMode(l,'power');assert.equal(laserIntensityMWcm2(l),edgeI);
});

test('pure input-mode changes cannot spoil two-beam destructive interference by one ULP',()=>{
  let s=cycling();setLaserLocalIntensity(s.lasers[0],.12345678912345678);s.lasers.push({...structuredClone(s.lasers[0]),id:'cancel',phaseDeg:180});
  const baseline=buildFullMasterModel(s);for(let step=0;step<100;step++){setLaserIntensityMode(s.lasers[1],step%2?'intensity':'power');s=roundtrip(s);}
  const result=buildFullMasterModel(s);assert.deepEqual(operators(result),operators(baseline));
  // The two beams' couplings are each other's negative, entry by entry: their sum is exactly zero.
  const [first,second]=[beamOf(result,s.lasers[0].id),beamOf(result,'cancel')];
  for(const part of ['coupling','counterCoupling'])for(const re of ['real','imag'])first[part][re].forEach((v,k)=>assert.equal(v+second[part][re][k],0));
  assert.ok(first.coupling.real.some(v=>v!==0));
  assert.equal(laserIntensityMWcm2(s.lasers[0]),laserIntensityMWcm2(s.lasers[1]));
});

test('all positive supported detunings survive absolute/transition bases, export/import and direct wavelength edits',()=>{
  // Scenes load as frequency expressions; re-expressing one keeps its carrier bit for bit.
  // (An absolute frequency is saved within ±5000 THz, so the far detuning stays below that.)
  for(const detuning of [-350,1000,4500]){let s=roundtrip(defaultScene()),l=s.lasers[0];setFrequencyValue(s,l,detuning,'THz');const transition=expressionBase(l.frequency),frequency=laserFrequencyMHz(l),baseKey=key(s);
    for(let i=0;i<10;i++){setFrequencyBase(s,l,{kind:'absolute'});s=roundtrip(s);l=s.lasers[0];assert.equal(laserFrequencyMHz(l),frequency);assert.equal(key(s),baseKey);setFrequencyBase(s,l,transition);s=roundtrip(s);l=s.lasers[0];assert.equal(laserFrequencyMHz(l),frequency);}}
  const s=roundtrip(defaultScene()),l=s.lasers[0];setFrequencyBase(s,l,{kind:'absolute'});setFrequencyValue(s,l,8758.729242094549,'nm');assert.equal(roundtrip(s).lasers[0].frequency.wavelengthNm,8758.729242094549);
  const before=JSON.stringify(l);for(const invalid of [0,-1,Number.MIN_VALUE,Infinity,NaN]){assert.throws(()=>setFrequencyValue(s,l,invalid));assert.equal(JSON.stringify(l),before,'failed input is atomic');}
});

test('single B and split collinear B give bitwise identical full H, radiative metadata and exact cycling support',()=>{
  const s=cycling(),single=buildFullMasterModel(s),singleKey=key(s);assert.deepEqual(connected(single),[7,31]);
  s.fields=[field('a',1.5,61,19),field('b',1.5,61,19)];const split=buildFullMasterModel(trapped(s));assert.deepEqual(analyze(s).fieldAxis,{thetaDeg:61,phiDeg:19});assert.deepEqual(operators(split),operators(single));assert.deepEqual(connected(split),[7,31]);assert.equal(key(s),singleKey);
  s.fields=[field('a',4.5,61,19),field('opposite',1.5,119,-161)];const subtract=buildFullMasterModel(trapped(s));assert.deepEqual(operators(subtract),operators(single));assert.deepEqual(connected(subtract),[7,31]);assert.equal(key(s),singleKey);
});

test('field cancellation is order robust without losing a genuine 1e-20 G remainder or transverse angle',()=>{
  for(const magnitudes of [[1,1e-20,-1],[1,-1,1e-20],[1e-20,1,-1],[-1,1e-20,1]]){
    const fields=magnitudes.map((m,i)=>field(String(i),m,61,19)),actual=composeMagneticField(fields),expected=composeMagneticField([field('tiny',1e-20,61,19)]);assert.deepEqual(actual,expected);
    const s=cycling();s.fields=fields;const t=cycling();t.fields=[field('tiny',1e-20,61,19)];assert.deepEqual(operators(buildFullMasterModel(trapped(s))),operators(buildFullMasterModel(trapped(t))));assert.equal(key(s),key(t));
  }
  const zero=composeMagneticField([field('a',1,61,19),field('b',1,119,-161)]);assert.deepEqual(zero.fieldVector,[0,0,0]);assert.equal(zero.fieldMagnitudeG,0);
  const perturbed=composeMagneticField([field('tiny-angle',1,1e-20,0),field('opposite',1,180,0)]);assert.ok(perturbed.fieldVector[0]>0);assert.equal(perturbed.fieldVector[2],0);assert.equal(perturbed.fieldAxis.thetaDeg,90);
  const s=cycling();s.fields=[field('z',1,0,0),field('tiny-angle',1,1e-20,0)];s.lasers[0].direction=spherical(0,0);const real=buildFullMasterModel(trapped(s));assert.ok(connected(real).length>2,'real tilt still opens forbidden-at-exact-alignment channels');
  const noTilt=structuredClone(s);noTilt.fields[1].direction.reference.thetaDeg=0;assert.notDeepEqual(operators(real),operators(buildFullMasterModel(noTilt)));assert.notEqual(key(s),key(noTilt));
});

test('the cache identity explicitly includes the operator quantization-axis convention',()=>{
  const s=cycling(),parsed=JSON.parse(key(s));assert.deepEqual(parsed.fieldAxis,analyze(s).fieldAxis);assert.deepEqual(parsed.field,buildFullMasterModel(s).motion.fieldVectorG);
});

test('true sub-ULP tilts survive spherical-angle conversion at both poles, equator and azimuth branch boundaries',()=>{
  for(const [theta,phi,perturbTheta,perturbPhi] of [[0,0,90,0],[180,0,90,0],[90,0,0,0],[90,180,90,90],[90,90,90,0],[90,-90,90,0]]){
    const s=cycling();s.fields=[field('base',1,theta,phi)];s.lasers[0].direction=spherical(theta,phi);const pure=buildFullMasterModel(trapped(s));assert.deepEqual(connected(pure),[7,31]);const oldKey=key(s);
    s.fields.push(field('physical-perturbation',1e-20,perturbTheta,perturbPhi));const tilted=buildFullMasterModel(s),a=analyze(s);assert.notDeepEqual(operators(tilted),operators(pure),`lost transverse field at ${theta},${phi}`);assert.ok(connected(tilted).length>2);assert.notEqual(key(s),oldKey);
    const laserPi=a.polarizations[s.lasers[0].id].pi;assert.ok(laserPi>0&&laserPi<1e-38,`tiny physical pi weight lost or exaggerated: ${laserPi}`);
    assert.ok(Math.abs(laserPi/5e-41-1)<1e-14);assert.ok(Math.abs(a.polarizations[s.lasers[0].id].minus/6.25e-82-1)<1e-14,'opposite-helicity delta^4 strength must survive');
    assert.deepEqual(JSON.parse(key(s)).fieldAxis,a.fieldAxis);
  }
});
