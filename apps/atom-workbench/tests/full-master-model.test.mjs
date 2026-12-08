import test from 'node:test';import assert from 'node:assert/strict';
import {defaultScene,lights} from '../dist/js/atom-workbench/src/types.js';
import {buildFullMasterModel} from '../dist/js/atom-workbench/src/full-master-model.js';
import {spectroscopyAnalysis,spectroscopyCoupling,staticModelBackground} from '../dist/js/atom-workbench/src/spectroscopy.js';
import {resolveSceneFrequencies} from '../dist/js/atom-workbench/src/physics.js';
import {levelsChart} from '../dist/js/atom-workbench/src/charts.js';
import {trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {accurateSum,analyze,laserFrequencyDifferenceMHz,laserFrequencyMHz,laserIntensityMWcm2} from '../dist/js/atom-workbench/src/physics.js';
import {VIRTUAL_MANIFOLDS} from '../dist/js/atom-workbench/src/spectroscopy-data.js';
import {along,spherical} from './directions.mjs';
import {beamOf,scaleOf} from './model-operators.mjs';

const N=32;
function threeNearBeams(){
 const scene=defaultScene(),probe=scene.lasers[0];
 const at=(Fg,Fe)=>({base:{kind:'transition',line:'D2',Fg,Fe},offsetMHz:0});
 Object.assign(probe,{frequency:at(2,3),ellipticityDeg:17,direction:spherical(7,0)});
 const repump={...structuredClone(probe),id:'repump',frequency:at(1,2),phaseDeg:19},third={...structuredClone(probe),id:'third',frequency:at(2,2),phaseDeg:-31};
 scene.lasers.push(repump,third);resolveSceneFrequencies(scene);return scene;
}
/** The beam the frame rotates with: the one whose index is zero on every axis. */
const referenceOf=(scene,model)=>lights(scene).find(l=>beamOf(model,l.id).frequencyIndex.every(n=>n===0));
/** ν_beam − ν_reference as the model's coordinates give it (MHz). */
const beat=(model,id)=>accurateSum(beamOf(model,id).frequencyIndex.map((n,k)=>n*model.frequencyCoordinates.frequenciesMHz[k]));
const entries=m=>m.real.map((v,k)=>Math.hypot(v,m.imag[k]));

test('every enabled laser is a beam with its co- and counter-rotating coupling, in exact integer coordinates with the reference carrier as an axis',()=>{
 const scene=threeNearBeams(),model=buildFullMasterModel(scene),f=model.frequencyCoordinates.frequenciesMHz,reference=referenceOf(scene,model);
 assert.deepEqual(model.motion.beams.map(b=>b.id).sort(),['probe','repump','third','tweezer'],'the far tweezer is a beam too');
 assert.deepEqual(Object.keys(model.frequencyCoordinates),['frequenciesMHz']);
 assert.equal(f.length,4);assert.equal(f.at(-1),laserFrequencyMHz(reference));assert.ok(f.at(-1)>3.8e8);
 for(const l of lights(scene)){
  const b=beamOf(model,l.id);
  // The carrier axis counts nothing of a beat.
  assert.ok(b.frequencyIndex.every(Number.isInteger)&&b.frequencyIndex.length===4&&b.frequencyIndex.at(-1)===0);
  assert.ok(Math.abs(beat(model,l.id)-laserFrequencyDifferenceMHz(l,reference))<=1e-6,`${l.id}: ${beat(model,l.id)}`);
  assert.ok(entries(b.coupling).some(v=>v>0)&&entries(b.counterCoupling).some(v=>v>0),l.id);
 }
 assert.ok(model.motion.frameFrequenciesMHz.every((x,i)=>x===(model.states[i].manifold==='ground'?0:f.at(-1))));
 // The most resonant beam defines the frame; the 852 nm tweezer does not.
 assert.notEqual(reference.id,'tweezer');assert.equal(model.motion.trapBeamId,'tweezer');
});

test('each beam of a scene of several has the couplings it has alone',()=>{
 const scene=threeNearBeams(),model=buildFullMasterModel(scene);
 // A beam alone (with the tweezer) is its own reference: its couplings are the same operators.
 const single=scene.lasers.map(l=>buildFullMasterModel({...scene,lasers:[l]}));
 // Single-beam bases differ by the (tiny) static shifts of the other beams: compare on the global coupling scale.
 const scale=Math.max(...single.map((m,l)=>scaleOf(beamOf(m,scene.lasers[l].id).coupling)));
 for(const [l,laser] of scene.lasers.entries())for(const part of ['coupling','counterCoupling'])for(const re of ['real','imag']){
  const many=beamOf(model,laser.id)[part][re],alone=beamOf(single[l],laser.id)[part][re];
  many.forEach((v,k)=>assert.ok(Math.abs(v-alone[k])<1e-7*scale,`${laser.id} ${part}.${re}[${k}]`));
  assert.deepEqual(beamOf(single[l],laser.id).frequencyIndex,[0,0]);
 }
});

test('the counter-rotating amplitude drives the opposite helicity with the conjugate optical phase',()=>{
 const build=phaseDeg=>{const scene=defaultScene();Object.assign(scene.lasers[0],{direction:spherical(0,0),ellipticityDeg:45,phaseDeg});return beamOf(buildFullMasterModel(scene),'probe');};
 const beam=build(37),zero=build(0),states=buildFullMasterModel(defaultScene()).states;
 const coDelta=new Set(),counterDelta=new Set(),phi=37*Math.PI/180;
 for(let e=8;e<N;e++)for(let g=0;g<8;g++){const k=e*N+g,co={re:beam.coupling.real[k],im:beam.coupling.imag[k]},cr={re:beam.counterCoupling.real[k],im:beam.counterCoupling.imag[k]};
  if(Math.hypot(co.re,co.im)>1e-9){coDelta.add(states[e].m-states[g].m);const ref={re:zero.coupling.real[k],im:zero.coupling.imag[k]};
   assert.ok(Math.hypot(co.re-(ref.re*Math.cos(phi)-ref.im*Math.sin(phi)),co.im-(ref.re*Math.sin(phi)+ref.im*Math.cos(phi)))<1e-9*Math.hypot(co.re,co.im));}
  if(Math.hypot(cr.re,cr.im)>1e-9){counterDelta.add(states[e].m-states[g].m);const ref={re:zero.counterCoupling.real[k],im:zero.counterCoupling.imag[k]};
   assert.ok(Math.hypot(cr.re-(ref.re*Math.cos(phi)+ref.im*Math.sin(phi)),cr.im-(ref.im*Math.cos(phi)-ref.re*Math.sin(phi)))<1e-9*Math.hypot(cr.re,cr.im));}
 }
 assert.deepEqual([...coDelta],[1]);assert.deepEqual([...counterDelta],[-1]);
});

test('a true tiny D1 pair beat survives a remote D2 reference without a phase cutoff',()=>{
 const scene=defaultScene(),probe=scene.lasers[0];
 const at=offsetMHz=>({base:{kind:'transition',line:'D1',Fg:1,Fe:2},offsetMHz});
 const first={...structuredClone(probe),id:'D1-a',frequency:at(0)},second={...structuredClone(probe),id:'D1-b',frequency:at(1e-10),phaseDeg:27};
 scene.lasers.push(first,second);resolveSceneFrequencies(scene);
 const physicalBeat=laserFrequencyDifferenceMHz(second,first);assert.ok(physicalBeat>0&&physicalBeat<1e-9);
 const model=buildFullMasterModel(scene),tinyAxis=model.frequencyCoordinates.frequenciesMHz.indexOf(physicalBeat);assert.notEqual(tinyAxis,-1);
 // The pair's indices differ by one on that axis alone.
 const [a,b]=['D1-a','D1-b'].map(id=>beamOf(model,id).frequencyIndex);
 assert.deepEqual(a.map((n,k)=>b[k]-n),a.map((_,k)=>+(k===tinyAxis)));
});

test('exact co-carriers share phase coordinates and cancel exactly in opposite phase',()=>{
 const scene=defaultScene(),first=scene.lasers[0];scene.lasers=[first,{...first,id:'same-frequency',phaseDeg:90}];
 const model=buildFullMasterModel(scene),a=buildFullMasterModel({...scene,lasers:[first]}),b=buildFullMasterModel({...scene,lasers:[scene.lasers[1]]});
 assert.equal(model.frequencyCoordinates.frequenciesMHz.length,2,'the tweezer\'s beat and the carrier');
 assert.deepEqual(beamOf(model,'same-frequency').frequencyIndex,beamOf(model,first.id).frequencyIndex);
 // Each keeps the couplings it has alone: at the atom the two add.
 const scale=scaleOf(beamOf(a,first.id).coupling);
 for(const [alone,id] of [[a,first.id],[b,'same-frequency']])for(const re of ['real','imag'])beamOf(model,id).coupling[re].forEach((v,k)=>assert.ok(Math.abs(v-beamOf(alone,id).coupling[re][k])<1e-9*scale));
 const cancel=buildFullMasterModel({...scene,lasers:[first,{...first,id:'opposite',phaseDeg:180}]});
 for(const part of ['coupling','counterCoupling'])for(const re of ['real','imag'])beamOf(cancel,first.id)[part][re].forEach((v,k)=>assert.equal(v+beamOf(cancel,'opposite')[part][re][k],0,'co- and counter-rotating parts both cancel exactly'));
});

test('authoritative MHz tree coordinates retain exact 100 and 300 MHz carrier relations',()=>{
 const scene=defaultScene(),probe=scene.lasers[0],at=offsetMHz=>({base:{kind:'transition',line:'D2',Fg:2,Fe:2},offsetMHz});
 scene.lasers=[probe,{...probe,id:'plus100',frequency:at(100)},{...probe,id:'plus400',frequency:at(400)}];
 const model=buildFullMasterModel(scene),f=model.frequencyCoordinates.frequenciesMHz,index=id=>beamOf(model,id).frequencyIndex;
 assert.equal(f.at(-1),laserFrequencyMHz(referenceOf(scene,model)));
 const [near,far]=[f.indexOf(100),f.indexOf(300)];assert.ok(near!==-1&&far!==-1,`${f}`);
 const apart=(a,b)=>index(a).map((n,k)=>n-index(b)[k]);
 assert.deepEqual(apart('plus100','probe'),f.map((_,k)=>+(k===near)));
 assert.deepEqual(apart('plus400','plus100'),f.map((_,k)=>+(k===far)));
 assert.equal(beat(model,'plus100')-beat(model,'probe'),100);assert.equal(beat(model,'plus400')-beat(model,'probe'),400);
});

test('a beam retains every allowed dipole in both ground F and both fine manifolds',()=>{
 for(const intensity of [1,2.2104853207207683e8]){
  const s=defaultScene();s.fields[0].direction=along(23,0);s.lasers[0].ellipticityDeg=17;s.lasers[0].intensityMWcm2=intensity;
  // Couplings in the model basis (the static outside-model shifts of the beams mix m slightly).
  const model=buildFullMasterModel(s),bg=staticModelBackground(s),a={...bg.analysis,ground:bg.levels.slice(0,8),D1:bg.levels.slice(8,16),D2:bg.levels.slice(16)},seen=new Set(),probe=beamOf(model,'probe').coupling;
  for(let g=0;g<8;g++)for(let e=8;e<32;e++){
   const expected=spectroscopyCoupling(a,s.lasers[0],model.states[g].id,model.states[e].id).rabiMHz;
   const actual=Math.hypot(probe.real[e*32+g],probe.imag[e*32+g])/Math.PI;
   assert.ok(Math.abs(actual-expected)<1e-9*Math.max(1,expected),`${model.states[g].id} → ${model.states[e].id}`);
   if(actual>1e-8)seen.add(`${model.states[g].F}:${model.states[e].manifold}`);
  }assert.equal(seen.size,4);
 }
});

test('显示光移 is display only: the model, its request identity and its validity ignore it',()=>{
 // A resonant probe with its shift shown is still an ordinary beam; nothing is refused.
 const s=defaultScene();s.lasers[0].showLightShift=true;s.tweezer.beam.showLightShift=false;
 const model=buildFullMasterModel(s);assert.equal(model.motion.beams.length,2);assert.equal(referenceOf(s,model).id,'probe');
 const flipped=structuredClone(s);for(const l of lights(flipped))l.showLightShift=!l.showLightShift;
 const other=buildFullMasterModel(flipped);
 for(const key of ['frequencyCoordinates','initialReal','motion'])assert.deepEqual(other[key],model[key],key);
 assert.deepEqual(other.states,model.states);
 assert.equal(trajectoryInputsKey(flipped,s.dynamics),trajectoryInputsKey(s,s.dynamics));
});

test('emission: on each lab axis both D lines and both ground-F channels, static in the frame',()=>{
 const s=defaultScene(),model=buildFullMasterModel(s),states=model.states,emission=model.motion.emission;assert.equal(emission.length,3);
 for(const c of emission){const rows=new Set(),lines=new Set();
  for(let g=0;g<8;g++)for(let e=8;e<N;e++)if(c.real[g*N+e]!==0||c.imag[g*N+e]!==0){rows.add(states[g].F);lines.add(states[e].manifold);}
  assert.deepEqual([...rows].sort(),[1,2]);assert.deepEqual([...lines].sort(),['D1','D2']);
  for(let i=0;i<N;i++)for(let j=0;j<N;j++)if(!(i<8&&j>=8)){assert.equal(c.real[i*N+j],0);assert.equal(c.imag[i*N+j],0);}
 }
 // Total decay rate of every excited state equals its line width.
 for(let e=8;e<N;e++){const rate=emission.reduce((sum,c)=>sum+Array.from({length:8},(_,g)=>c.real[g*N+e]**2+c.imag[g*N+e]**2).reduce((a,b)=>a+b,0),0);
  const gamma=(states[e].manifold==='D1'?36.129:38.117);assert.ok(Math.abs(rate/gamma-1)<1e-3,`${states[e].id} ${rate}`);}
});

test('far-detuned spin-flip Raman scattering keeps the D1/D2 interference of the emission amplitudes',()=>{
 // 852 nm tweezer, pi-polarized, out of ground-2-0: adiabatic excited amplitude
 // a_e = H_eg / (E_g - E_e) (static co-rotating coupling in its own frame).
 const s=defaultScene();s.lasers=[];Object.assign(s.tweezer.beam,{direction:spherical(90,0),ellipticityDeg:0,polarizationAngleDeg:0});
 const m=buildFullMasterModel(s),g=m.states.findIndex(x=>x.id==='ground-2-0'),E=i=>m.motion.hamiltonian.real[i*N+i],co=beamOf(m,'tweezer').coupling,a=[];
 for(let e=0;e<N;e++)a.push(e<8?{re:0,im:0}:{re:co.real[e*N+g]/(E(g)-E(e)),im:co.imag[e*N+g]/(E(g)-E(e))});
 const rates=ops=>Array.from({length:8},(_,f)=>ops.reduce((sum,c)=>{let re=0,im=0;for(let e=8;e<N;e++){const cr=c.real[f*N+e],ci=c.imag[f*N+e];re+=cr*a[e].re-ci*a[e].im;im+=cr*a[e].im+ci*a[e].re;}return sum+re*re+im*im;},0)*1e6);
 const combined=rates(m.motion.emission),total=combined.reduce((x,y)=>x+y,0),raman=total-combined[g];
 // Separate D1 and D2 operators (a secular approximation across 7 THz) lose the cancellation.
 const split=[];for(const c of m.motion.emission)for(const line of ['D1','D2'])split.push({real:c.real.map((v,k)=>m.states[k%N].manifold===line?v:0),imag:c.imag.map((v,k)=>m.states[k%N].manifold===line?v:0)});
 const separate=rates(split),ramanSeparate=separate.reduce((x,y)=>x+y,0)-separate[g];
 assert.ok(total>15&&total<30,`total scattering ${total}/s`);
 assert.ok(raman>0.2&&raman<0.3,`spin-flip Raman ${raman}/s`);assert.ok(ramanSeparate/raman>30,`separate lines ${ramanSeparate}/s`);
});

test('the static H0 keeps only states outside the model and the Rb+ core; the D-line light shift is dynamical',()=>{
 const s=defaultScene();s.lasers=[];assert.equal(s.tweezer.beam.showLightShift,true);
 const bare=analyze(s),model=staticModelBackground(s),display=spectroscopyAnalysis(s);
 const id='ground-2-0',e0=bare.ground.find(l=>l.id===id).energyMHz,staticShift=model.levels.find(l=>l.id===id).energyMHz-e0,displayShift=display.ground.find(l=>l.id===id).energyMHz-e0;
 // Independent scalar sum: core (9.1 - 0.26 au) plus the listed 6-9P states, co- and counter-rotating.
 const hartree=4.3597447222071e-18,omega=6.62607015e-34*laserFrequencyMHz(s.tweezer.beam)*1e6/hartree;
 const valence=VIRTUAL_MANIFOLDS.ground.reduce((sum,v)=>{const de=v.energyEV*1.602176634e-19/hartree;return sum+v.reducedEA0**2*de/(de*de-omega*omega)/3;},0);
 const E2=2*laserIntensityMWcm2(s.tweezer.beam)*10/(8.8541878128e-12*299792458),expected=-(9.1-0.26+valence)*1.64877727436e-41*E2/(4*6.62607015e-34*1e6);
 assert.ok(displayShift< -10,'the display includes the D-line light shift');
 assert.ok(valence>1&&valence<3);assert.ok(Math.abs(staticShift/expected-1)<1e-3,`static ${staticShift} vs ${expected}`);
 const master=buildFullMasterModel(s),k=master.states.findIndex(l=>l.id===id);assert.equal(master.states[k].energyMHz,model.levels.find(l=>l.id===id).energyMHz);
});

test('initial-state specs build a diagonal unit-trace density in the model basis',()=>{
 const s=defaultScene(),states=buildFullMasterModel(s).states,diag=m=>states.map((_,i)=>m.initialReal[i*N+i]);
 const check=(m)=>{assert.ok(Math.abs(diag(m).reduce((a,b)=>a+b,0)-1)<1e-14);assert.ok(m.initialImag.every(v=>v===0));for(let i=0;i<N;i++)for(let j=0;j<N;j++)if(i!==j)assert.equal(m.initialReal[i*N+j],0);};
 const one=buildFullMasterModel(s);check(one);assert.equal(diag(one)[states.findIndex(x=>x.id===s.dynamics.initialStateId)],1);
 const all=buildFullMasterModel(s,{...s.dynamics,initialState:{kind:'unpolarized',manifold:'ground'}});check(all);
 states.forEach((x,i)=>assert.equal(diag(all)[i],x.manifold==='ground'?1/8:0));
 const f1=buildFullMasterModel(s,{...s.dynamics,initialState:{kind:'unpolarized',manifold:'F1'}});check(f1);
 states.forEach((x,i)=>assert.ok(Math.abs(diag(f1)[i]-(x.manifold==='ground'&&x.F===1?1/3:0))<1e-15));
 const hot=buildFullMasterModel(s,{...s.dynamics,initialState:{kind:'thermal',temperatureK:1e-3}});check(hot);
 const g20=states.findIndex(x=>x.id==='ground-2-0'),g10=states.findIndex(x=>x.id==='ground-1-0');
 const ratio=diag(hot)[g20]/diag(hot)[g10],expected=Math.exp(-(states[g20].energyMHz-states[g10].energyMHz)*6.62607015e-28/1.380649e-23/1e-3);
 assert.ok(Math.abs(ratio/expected-1)<1e-9);assert.ok(diag(hot)[g20]<diag(hot)[g10]);
 const flat=buildFullMasterModel(s,{...s.dynamics,initialState:{kind:'thermal',temperatureK:1e9}});states.forEach((x,i)=>assert.ok(Math.abs(diag(flat)[i]-(x.manifold==='ground'?1/8:0))<1e-6));
 const mixed=buildFullMasterModel(s,{...s.dynamics,initialState:{kind:'weights',weights:{'ground-2-0':3,'D2-3-0':1}}});check(mixed);
 assert.equal(diag(mixed)[g20],0.75);assert.equal(mixed.initialPopulations[states.findIndex(x=>x.id==='D2-3-0')],0.25);
 assert.throws(()=>buildFullMasterModel(s,{...s.dynamics,initialState:{kind:'weights',weights:{'ground-2-0':0}}}));
});

test('many ground references stay in the ground region instead of being packed into excited manifolds',()=>{
 const s=defaultScene();s.references=Array.from({length:12},(_,i)=>({id:`ref-${i}`,name:`reference ${i}`,anchorId:'ground-1-0',offsetMHz:i,anchorMode:'follow'}));
 const svg=levelsChart(s,spectroscopyAnalysis(s),undefined,{line:'D2',labelled:[],initialId:s.dynamics.initialStateId});
 const ys=s.references.map(r=>Number(svg.split(`data-state="${r.id}"`)[1].match(/<line x1="911" y1="([^"]+)"/)[1]));
 assert.ok(ys.every(y=>y>=535));for(let i=1;i<ys.length;i++)assert.ok(Math.abs(ys[i]-ys[i-1])>=51.9);
});
