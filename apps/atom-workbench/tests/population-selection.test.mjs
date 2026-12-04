import test from 'node:test';
import assert from 'node:assert/strict';
import {recommendedCurves,withPopulationGroups,populationDisplayIds} from '../dist/js/atom-workbench/src/population-selection.js';
import {defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {populationChart} from '../dist/js/atom-workbench/src/population-chart.js';

test('automatic curves use occupied initial/final top three, not intermediate peaks or mean ranking',()=>{
 const populations={a:[.6,0,.1],b:[.3,0,.2],c:[.1,0,.3],d:[0,0,.4],peak:[0,1,0],noise:[1e-12,0,1e-12]};
 const result={states:Object.keys(populations).map(id=>({id})),timesUs:[0,1,2],populations,mean:{populations:{peak:1}}};
 assert.deepEqual(recommendedCurves(result,'a'),['a','b','c','d']);
 assert.deepEqual(recommendedCurves(undefined,'a'),['a']);
 result.populations={a:[1,1,1]};assert.deepEqual(recommendedCurves(result,'a'),['a']);
 // A sample with no numbers (a motion result's null: fewer than two atoms held) is skipped: the final three are the
 // last sample's that has numbers, never zeros read off the unread one.
 const unread={states:['a','b','c'].map(id=>({id})),timesUs:[0,1,2],populations:{a:[1,0,null],b:[0,.7,null],c:[0,.3,null]},mean:{populations:null}};
 assert.deepEqual(recommendedCurves(unread,'a'),['a','b','c']);
});

test('an F curve is unread (null) where its states are, never a sum of zeros, and its line breaks there',()=>{
 const result={timesUs:[0,1,2,3],populations:{'ground-1--1':[.2,.1,null,.1],'ground-1-0':[.3,.2,null,.2],'ground-1-1':[.5,.4,null,.4]},totalExcited:[0,.3,null,.3],mean:{populations:null}};
 const grouped=withPopulationGroups(result,['F:ground:1']);
 assert.deepEqual(grouped.populations['F:ground:1'].map(p=>p===null?null:Math.round(p*10)/10),[1,.7,null,.7]);
 const svg=populationChart(grouped,['F:ground:1'],{'F:ground:1':'F=1'},{showTotalExcited:false});
 // One line, samples 0-1; nothing joins 1 to 3 across the unread 2 (3 alone has no segment).
 assert.deepEqual([...svg.matchAll(/data-series-id="F:ground:1" points="([^"]+)"/g)].map(m=>m[1].split(' ').length),[2]);
});

test('F curves sum all constituent states, including hidden ones, without modifying solver data',()=>{
 const result={timesUs:[0,1],populations:{'ground-1--1':[.2,.1],'ground-1-0':[.3,.2],'ground-1-1':[.5,.4]},totalExcited:[0,.3],mean:{populations:{'ground-1--1':.1,'ground-1-0':.2,'ground-1-1':.4}}};
 const before=JSON.stringify(result),grouped=withPopulationGroups(result,['F:ground:1']);
 assert.deepEqual(grouped.populations['F:ground:1'],[1,.7000000000000001]);
 assert.ok(Math.abs(grouped.mean.populations['F:ground:1']-.7)<1e-14);
 assert.equal(JSON.stringify(result),before);
 const svg=populationChart(grouped,['F:ground:1'],{'F:ground:1':'F=1'},{showTotalExcited:false});
 assert.match(svg,/data-series-id="F:ground:1"/);assert.equal((svg.match(/<polyline/g)||[]).length,1);assert.ok(!svg.includes('stroke-dasharray'));
});

test('manual F and individual choices persist and do not trigger a different physical calculation',()=>{
 const scene=defaultScene(),d=scene.dynamics,key=trajectoryInputsKey(scene,d);
 d.monitorMode='manual';d.monitoredStateIds=['ground-2-0'];d.monitoredGroupIds=['F:ground:1','F:D2:3'];
 const loaded=validateScene(JSON.parse(JSON.stringify(scene)));
 assert.equal(loaded.dynamics.monitorMode,'manual');assert.deepEqual(populationDisplayIds(loaded.dynamics),['ground-2-0','F:ground:1','F:D2:3']);
 assert.equal(trajectoryInputsKey(loaded,loaded.dynamics),key);
 for(const groups of [['unknown'],['F:ground:1','F:ground:1']]){d.monitoredGroupIds=groups;assert.throws(()=>validateScene(JSON.parse(JSON.stringify(scene))));}
});
