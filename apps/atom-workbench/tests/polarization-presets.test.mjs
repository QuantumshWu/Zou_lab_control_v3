import test from 'node:test';
import assert from 'node:assert/strict';
import {defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {composeMagneticField,polarization,setPolarizationPreset,POLARIZATION_PRESETS,direction,analyze} from '../dist/js/atom-workbench/src/physics.js';
import {shortcutDirection} from '../dist/js/atom-workbench/src/direction.js';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {spectroscopyAnalysis} from '../dist/js/atom-workbench/src/spectroscopy.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {along,placeForPure,spherical} from './directions.mjs';
import {beamOf} from './model-operators.mjs';
const near=(a,b)=>assert.ok(Math.abs(a-b)<2e-13,`${a} != ${b}`);
const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
const roundtrip=s=>validateScene(JSON.parse(JSON.stringify(s)));

test('a transverse plane wave along or against its linked field never has pi, for any ellipse',()=>{
 for(const theta of [0,37.123,90,127,180])for(const mode of ['parallel','anti'])for(const chi of [-45,-17,0,21,45]){
  const s=defaultScene();s.fields[0].direction=along(theta,31);const l=s.lasers[0];
  l.direction=shortcutDirection(s.fields[0],mode);l.ellipticityDeg=chi;l.polarizationAngleDeg=19;
  const p=polarization(l,s.fields);near(p.pi,0);near(p.minus+p.pi+p.plus,1);near(dot(p.k,p.u),0);near(dot(p.k,p.v),0);
  if(chi===0){near(p.minus,.5);near(p.plus,.5);}
  if(Math.abs(chi)===45)near(chi*(mode==='parallel'?1:-1)>0?p.plus:p.minus,1);
 }
});

test('a light placed for a pure polarization (沿 +B / 垂直 B, then its own χ and ψ) is exactly pure, kept on import, following the field\'s reference axis',()=>{
 for(const theta of [0,13,37.123456789,89.999999,90,91,127,180])for(const kind of ['pi','sigma-minus','sigma-plus']){
  let s=defaultScene();s.fields[0].direction=along(theta,17.234);placeForPure(s.lasers[0],s.fields,kind);
  assert.deepEqual(s.lasers[0].direction.reference,{kind:'field',id:'bias'});
  s=roundtrip(s);const chosen=kind==='pi'?1:kind==='sigma-minus'?0:2;
  const pure=()=>{const p=polarization(s.lasers[0],s.fields);[p.minus,p.pi,p.plus].forEach((v,i)=>i===chosen?near(v,1):assert.equal(v,0));};
  pure();
  // A new reference axis of the field carries the linked light with it: still pure.
  s.fields[0].direction.reference.thetaDeg=73;pure();
 }
 // Without a field the parts read on +z.
 for(const kind of ['pi','sigma-minus','sigma-plus']){const s=defaultScene();s.fields=[];placeForPure(s.lasers[0],s.fields,kind);const p=polarization(s.lasers[0],s.fields);near(kind==='pi'?p.pi:kind==='sigma-minus'?p.minus:p.plus,1);}
});

test('a polarization preset is the light\'s own about its k: it sets χ alone, never the direction or ψ, whatever the field; perpendicular linear orientations select pi or a sigma mixture',()=>{
 const s=defaultScene(),l=s.lasers[0];l.polarizationAngleDeg=27;s.fields[0].direction=along(37,17);
 for(const start of [spherical(90,0),spherical(11,-63),{reference:{kind:'field',id:'bias'},thetaDeg:90,phiDeg:0}])for(const [shape,chi] of [['linear',0],['circular-plus',45],['circular-minus',-45]]){
  l.direction=structuredClone(start);setPolarizationPreset(l,shape);assert.deepEqual(l.direction,start);assert.equal(l.polarizationAngleDeg,27);assert.equal(l.ellipticityDeg,chi);
 }
 s.fields[0].direction=along(0,0);l.direction=spherical(90,0);setPolarizationPreset(l,'linear');
 for(const [psi,pi] of [[0,1],[45,.5],[90,0]]){l.polarizationAngleDeg=psi;const p=polarization(l,s.fields);near(p.pi,pi);near(p.minus,(1-pi)/2);near(p.plus,(1-pi)/2);}
});

test('左旋 and 右旋 by helicity, the one convention the buttons state: along +B 左旋 is pure σ+ and 右旋 pure σ−, against B the reverse',()=>{
 assert.deepEqual(POLARIZATION_PRESETS.map(([preset,label])=>[preset,label]),[['circular-plus','左旋圆偏振'],['linear','线偏振'],['circular-minus','右旋圆偏振']]);
 const [left,,right]=POLARIZATION_PRESETS;
 assert.equal(left[2],'自旋沿传播方向，χ = +45°');assert.equal(right[2],'自旋逆传播方向，χ = −45°');
 for(const theta of [0,37,127])for(const [mode,leftIs] of [['parallel','plus'],['anti','minus']]){
  const s=defaultScene();s.fields[0].direction=along(theta,23);s.fields[0].magnitudeG=3;const l=s.lasers[0];l.direction=shortcutDirection(s.fields[0],mode);l.polarizationAngleDeg=11;
  for(const [preset,label] of [left,right]){
   setPolarizationPreset(l,preset);const p=polarization(l,s.fields),pure=label==='左旋圆偏振'?leftIs:leftIs==='plus'?'minus':'plus';
   near(p[pure],1);near(p.pi,0);
  }
 }
});

test('a linked light keeps its place when the field moves by its own offset, and its own edits stay independent',()=>{
 const s=defaultScene(),l=s.lasers[0];s.fields[0].direction=along(37,17);
 placeForPure(l,s.fields,'sigma-plus');
 const geometry=()=>structuredClone({direction:l.direction,psi:l.polarizationAngleDeg,chi:l.ellipticityDeg});
 const clicked=geometry(),k=polarization(l,s.fields).k;
 // The field turns away by its own offset: the light, linked to its reference axis, stays.
 Object.assign(s.fields[0].direction,{thetaDeg:24,phiDeg:-23});analyze(s);spectroscopyAnalysis(s,'probe');buildFullMasterModel(s);
 assert.deepEqual(geometry(),clicked);assert.deepEqual(polarization(l,s.fields).k,k);
 let p=polarization(l,s.fields);assert.ok(p.plus<.99);assert.ok(p.pi>0);
 l.direction.thetaDeg=41;l.polarizationAngleDeg=21;l.ellipticityDeg=9;const edited=geometry();
 analyze(s);spectroscopyAnalysis(s,'probe');buildFullMasterModel(s);assert.deepEqual(geometry(),edited);
 p=polarization(l,s.fields);near(dot(p.k,p.u),0);near(dot(p.k,p.v),0);
 const reloaded=roundtrip(s);assert.deepEqual({direction:reloaded.lasers[0].direction,psi:reloaded.lasers[0].polarizationAngleDeg,chi:reloaded.lasers[0].ellipticityDeg},edited);
});

test('presets are commands, not saved state: a file with a preset or follow label is refused',()=>{
 for(const [key,value] of [['polarizationPreset','pi'],['polarizationMode','relative-to-B'],['followMagneticField',true]]){
  const raw=JSON.parse(JSON.stringify(defaultScene()));raw.lasers[0][key]=value;
  assert.throws(()=>validateScene(raw),error=>error.message.endsWith(`lasers[0] 含有未知字段 ${key}`));
 }
});

test('oblique weights match direct lab-vector projection independently of spherical-coordinate formulas',()=>{
 for(const [bt,bp,kt,kp,psi,chi] of [[32,17,67,-23,19,21],[120,-70,91,31,-34,-45],[9,110,150,-9,83,0]]){
  const s=defaultScene();s.fields[0].direction=along(bt,bp);Object.assign(s.lasers[0],{direction:spherical(kt,kp),polarizationAngleDeg:psi,ellipticityDeg:chi});
  const p=polarization(s.lasers[0],s.fields),b=direction(bt,bp),c=Math.cos(chi*Math.PI/180),d=Math.sin(chi*Math.PI/180);
  near(p.pi,(c*dot(p.u,b))**2+(d*dot(p.v,b))**2);near(p.minus+p.pi+p.plus,1);near(dot(p.k,p.u),0);near(dot(p.k,p.v),0);
 }
});

test('true pi has exactly zero nonzero-delta-m drive in default background and in the effective Hamiltonian',()=>{
 const s=defaultScene();placeForPure(s.lasers[0],s.fields,'pi');
 for(const trap of [true,false]){s.tweezer.beam.enabled=trap;const a=spectroscopyAnalysis(s,'probe');for(const t of a.transitions.filter(t=>t.laserId==='probe'&&t.me!==t.mg))assert.equal(t.rabiMHz,0);
 }
 // The model is built with the tweezer on (the atom is in it): the probe's couplings change no m, co- and counter-rotating.
 s.tweezer.beam.enabled=true;const model=buildFullMasterModel(s),probe=beamOf(model,'probe');
 model.states.forEach((g,i)=>model.states.forEach((e,j)=>{if(g.manifold==='ground'&&e.manifold!=='ground'&&g.m!==e.m)for(const part of [probe.coupling,probe.counterCoupling]){assert.equal(part.real[j*32+i],0);assert.equal(part.imag[j*32+i],0);}}));
 assert.ok(probe.coupling.real.some(v=>v!==0));
});

test('mixed-m background labels do not misidentify the actual pi driving component',()=>{
 const s=defaultScene();placeForPure(s.lasers[0],s.fields,'pi');s.tweezer.beam.polarizationAngleDeg=90;
 const a=spectroscopyAnalysis(s,'probe'),mixed=a.transitions.filter(t=>t.laserId==='probe'&&t.me!==t.mg&&t.rabiMHz>1e-8);
 assert.ok(mixed.length>0);for(const t of mixed){assert.equal(t.q,0);assert.equal(t.mixedPolarization,false);assert.equal(t.mLabelApproximate,true);}
});

test('the composed field and its quantization axis are what every analysis reads',()=>{
 const s=defaultScene(),f=composeMagneticField(s.fields),a=analyze(s);
 assert.deepEqual(a.fieldVector,f.fieldVector);assert.deepEqual(a.fieldAxis,f.fieldAxis);
 assert.deepEqual(a.polarizations.probe.amplitudes,polarization(s.lasers[0],s.fields).amplitudes);
});
