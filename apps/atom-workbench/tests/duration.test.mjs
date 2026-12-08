import test from 'node:test';import assert from 'node:assert/strict';
import {MAXIMUM_SAMPLES,defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {durationReading,durationText,durationValue,setDuration} from '../dist/js/atom-workbench/src/duration.js';
import {typedDigits} from '../dist/js/atom-workbench/src/unit-input.js';
import {trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {timeAxisUnit} from '../dist/js/atom-workbench/src/plot-data.js';
test('the duration is an input: a unit picked for it keeps its digits, a new duration solved anew',()=>{
 const s=defaultScene(),d=s.dynamics;setDuration(d,10,'μs');const key=trajectoryInputsKey(s,d);
 // 总时长 10 μs read in ms is 10 ms: the digits stay, the quantity and the request change.
 setDuration(d,durationReading(d).value,'ms');assert.equal(d.durationUs,1e4);assert.deepEqual(durationReading(d),{value:10,unit:'ms'});assert.notEqual(trajectoryInputsKey(s,d),key);
 for(const [unit,us] of [['s',1e7],['ns',.01],['μs',10]]){setDuration(d,typedDigits(durationValue(d)),unit);assert.equal(d.durationUs,us);assert.equal(d.durationUnit,unit);}
 assert.equal(trajectoryInputsKey(s,d),key,'back in μs: the same duration and request');
 // Without a unit the value is written in the duration's own unit.
 setDuration(d,5,'s');setDuration(d,7);assert.equal(d.durationUs,7e6);assert.equal(d.durationUnit,'s');
 const restored=validateScene(JSON.parse(JSON.stringify(s)));assert.equal(restored.dynamics.durationUs,7e6);assert.equal(restored.dynamics.durationUnit,'s');
 // A refused value or unit changes nothing.
 for(const value of [0,-1,Infinity,NaN])assert.throws(()=>setDuration(d,value),/正的有限/);
 assert.throws(()=>setDuration(d,1e308,'s'),/正的有限/);assert.throws(()=>setDuration(d,1,'min'),/单位/);assert.equal(d.durationUs,7e6);assert.equal(d.durationUnit,'s');
});
test('a trajectory runs to at most 10 s: a longer one is refused, a unit that makes the digits longer too',()=>{
 const s=defaultScene(),d=s.dynamics;
 setDuration(d,10,'s');assert.equal(d.durationUs,1e7,'10 s is the limit itself');
 for(const [value,unit] of [[15,'s'],[10.5,'s'],[10001,'ms'],[1.1e7,'μs']])assert.throws(()=>setDuration(d,value,unit),/时长不能超过 10 s/,`${value} ${unit}`);
 assert.equal(d.durationUs,1e7);assert.equal(d.durationUnit,'s');
 // The digits stay with a new unit (ui-design.md §0.4): 20 μs read in s is 20 s, refused, and the duration stays 20 μs.
 setDuration(d,20,'μs');assert.throws(()=>setDuration(d,typedDigits(durationValue(d)),'s'),/10 s/);assert.equal(d.durationUs,20);assert.equal(d.durationUnit,'μs');
 // A scene file holds no longer trajectory.
 const file=JSON.parse(JSON.stringify(s));file.dynamics.durationUs=1.5e7;file.dynamics.durationUnit='s';
 assert.throws(()=>validateScene(file),/dynamics\.durationUs/);
});
test('time displays convert: the same time in another unit',()=>{
 assert.equal(durationText(1500,'ms'),'1.5 ms');assert.equal(durationText(1500,'μs'),'1500 μs');assert.equal(durationText(1500,'s'),'0.0015 s');assert.equal(durationText(2.5e6),'2.5 s');
});
test('sample count roundtrips and changes the output request independently of time units',()=>{
 const s=defaultScene(),before=trajectoryInputsKey(s,s.dynamics);for(const count of [2,51,1001,2000]){s.dynamics.samples=count;assert.equal(validateScene(JSON.parse(JSON.stringify(s))).dynamics.samples,count);assert.notEqual(trajectoryInputsKey(s,s.dynamics),before);}
 assert.equal(MAXIMUM_SAMPLES,2000);
 for(const count of [1,2001,2002,3.5]){s.dynamics.samples=count;assert.throws(()=>validateScene(JSON.parse(JSON.stringify(s))),/dynamics\.samples/,String(count));}
});
test('a plot\'s time axis is shown in the selected time unit, else the one that fits its span (the engine\'s unit words)',()=>{
 assert.equal(timeAxisUnit([0,2.5e6,5e6],'s'),'s');assert.equal(timeAxisUnit([0,2.5e6,5e6]),'s');
 assert.equal(timeAxisUnit([0,50,100],'μs'),'\u00b5s');assert.equal(timeAxisUnit([0,50,100],'ms'),'ms');
});
