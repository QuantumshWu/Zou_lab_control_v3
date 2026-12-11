import test from 'node:test';
import assert from 'node:assert/strict';
import {defaultScene,defaultDynamics,defaultTweezer} from '../dist/js/atom-workbench/src/types.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {laserFrequencyMHz} from '../dist/js/atom-workbench/src/physics.js';
import {spectroscopyAnalysis} from '../dist/js/atom-workbench/src/spectroscopy.js';
import {combinedLevelsChart} from '../dist/js/atom-workbench/src/combined-level-chart.js';

test('new/reset scenes use 1000 points and a physically specified 852 nm tweezer',()=>{
  assert.equal(defaultDynamics().samples,1000);
  assert.equal(defaultScene().dynamics.samples,1000);
  assert.deepEqual(defaultTweezer().frequency,{wavelengthNm:852});
  assert.ok(Math.abs(laserFrequencyMHz(defaultTweezer())-299792458000/852)<1e-7);
  assert.match(defaultScene().name,/852 nm/);
});

test('a saved scene keeps its sample count and its 850 nm carrier',()=>{
  const old=defaultScene();old.dynamics.samples=161;old.tweezer.beam.frequency={wavelengthNm:850};
  const loaded=validateScene(JSON.parse(JSON.stringify(old)));
  assert.equal(loaded.dynamics.samples,161);
  const tweezer=loaded.tweezer.beam;
  assert.equal(tweezer.frequency.wavelengthNm,850,'the wavelength as written');
  assert.ok(Math.abs(laserFrequencyMHz(tweezer)-299792458000/850)<1e-7);
});

test('mF bands include the lowest complete shifted state card and lower padding',()=>{
  for(const field of [0,.2,20]){
    const scene=defaultScene();scene.fields[0].magnitudeG=field;
    if(field===20)scene.references=[{id:'reference-low',name:'参考',anchorId:'ground-1--1',offsetMHz:-1e5,offsetUnit:'GHz',anchorMode:'follow'}];
    const analysis=spectroscopyAnalysis(scene,'probe',false);
    const svg=combinedLevelsChart(scene,analysis,undefined,{line:'D2',labelled:[],initialId:'ground-2-0'});
    const attr=(tag,name)=>Number(tag.match(new RegExp(`\\b${name}="([^"]+)"`))?.[1]);
    const cards=[...svg.matchAll(/<rect class="state-population-background"[^>]*>/g)].map(x=>attr(x[0],'y')+attr(x[0],'height'));
    const bands=[...svg.matchAll(/<g class="mf-band"[^>]*><rect[^>]*>/g)].map(x=>attr(x[0],'y')+attr(x[0],'height'));
    assert.equal(bands.length,7);assert.ok(cards.length>=32);
    for(const bottom of bands)assert.ok(bottom>=Math.max(...cards)+11.99,`${field} G clips a state card`);
    const height=Number(svg.match(/viewBox="0 0 [\d.]+ ([\d.]+)"/)[1]);
    assert.ok(height>=Math.max(...bands)+23.99);
  }
});

test('a reference laser is drawn as a laser is, dashed, its name packed with the lights\' names; one not resolved is not drawn',async()=>{
  const {resolveSceneFrequencies}=await import('../dist/js/atom-workbench/src/physics.js');
  const scene=defaultScene();
  scene.referenceFrequencies=[{id:'frequency-1',name:'锁频点',frequency:{base:{kind:'transition',line:'D2',Fg:2,Fe:3},offsetMHz:-12},frequencyUnit:'MHz'}];
  resolveSceneFrequencies(scene);const analysis=spectroscopyAnalysis(scene,undefined,false);
  // A frequency the scene cannot resolve (the analysis refuses such a scene; the chart, given one, leaves it out).
  scene.referenceFrequencies.push({id:'frequency-2',name:'无解',frequency:{base:{kind:'reference',id:'nowhere'},offsetMHz:0},frequencyUnit:'MHz'});
  const svg=combinedLevelsChart(scene,analysis,undefined,{line:'D2',labelled:[],initialId:'ground-2-2'});
  const markers=[...svg.matchAll(/<g class="laser-energy-marker[^"]*"[^>]*data-laser-id="([^"]+)"[\s\S]*?<\/g>/g)];
  const reference=markers.find(m=>m[1]==='frequency-1');
  assert.ok(reference,'the reference laser is drawn');
  assert.match(reference[0],/reference-laser-marker/);
  assert.match(reference[0],/<line [^>]*x2="810"[^>]*stroke-dasharray/,'its arrow is dashed and ends where a laser\'s does');
  assert.match(reference[0],/>锁频点<\/text>/);
  assert.ok(!markers.some(m=>m[1]==='frequency-2'),'one whose frequency is not resolved is not drawn');
  for(const m of markers.filter(m=>m[1]!=='frequency-1'))assert.doesNotMatch(m[0],/stroke-dasharray/,'a laser\'s arrow is solid');
  const labels=markers.map(m=>Number(m[0].match(/<text x="830" y="([\d.]+)"/)[1])).sort((a,b)=>a-b);
  for(let i=1;i<labels.length;i++)assert.ok(labels[i]-labels[i-1]>=12,'the names do not overlap');
});

test('a hidden group\'s marks are not drawn and nothing else in the chart moves',async()=>{
  const {resolveSceneFrequencies}=await import('../dist/js/atom-workbench/src/physics.js');
  const scene=defaultScene();
  scene.referenceFrequencies=[{id:'frequency-1',name:'锁频点',frequency:{base:{kind:'transition',line:'D2',Fg:2,Fe:3},offsetMHz:-12},frequencyUnit:'MHz'}];
  scene.references=[{id:'reference-1',name:'虚拟态',anchorId:'ground-2-0',anchorMode:'follow',offsetMHz:0,offsetUnit:'MHz'}];
  resolveSceneFrequencies(scene);const analysis=spectroscopyAnalysis(scene,undefined,false);
  const chart=hidden=>combinedLevelsChart(scene,analysis,undefined,{line:'D2',labelled:[],initialId:'ground-2-2',hidden:new Set(hidden)});
  const places=svg=>({view:svg.match(/viewBox="([^"]+)"/)[1],
    states:Object.fromEntries([...svg.matchAll(/<g class="level-node[^"]*" data-state="([^"]+)"[\s\S]*?class="state-energy"/g)].map(m=>[m[1],m[0].length])),
    names:Object.fromEntries([...svg.matchAll(/<g class="laser-energy-marker[^"]*"[^>]*data-laser-id="([^"]+)"[\s\S]*?<text x="830" y="([\d.]+)"/g)].map(m=>[m[1],m[2]]))});
  const all=places(chart([]));
  const tweezer=scene.tweezer.beam.id,lasers=scene.lasers.map(l=>l.id);
  for(const [group,gone] of [['laser',lasers],['tweezer',[tweezer]],['reference',['frequency-1']]]){
    const svg=chart([group]),now=places(svg);
    assert.equal(now.view,all.view,`${group}: the chart keeps its size`);
    for(const id of gone)assert.ok(!(id in now.names),`${group}: ${id} not drawn`);
    for(const [id,y] of Object.entries(now.names))assert.equal(y,all.names[id],`${group}: ${id}'s name keeps its place`);
    for(const [id,at] of Object.entries(now.states))assert.equal(at,all.states[id],`${group}: ${id} unchanged`);
    assert.equal(/>参考能级<|data-state="reference-1"/.test(svg),group!=='reference',`${group}: the reference levels' column`);
  }
});
