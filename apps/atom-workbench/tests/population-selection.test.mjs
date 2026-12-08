import test from 'node:test';
import assert from 'node:assert/strict';
import {withPopulationGroups,populationDisplayIds} from '../dist/js/atom-workbench/src/population-selection.js';
import {defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {validateScene} from '../dist/js/atom-workbench/src/scene-file.js';
import {trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {populationData} from '../dist/js/atom-workbench/src/plot-data.js';

test('the chart starts with 丢失, F=1 and F=2 and no single state, with no switch; 丢失 is drawn with motion alone',()=>{
 const d=defaultScene().dynamics;
 assert.equal(Object.hasOwn(d,'monitorMode'),false);
 assert.deepEqual([d.monitoredStateIds,d.monitoredGroupIds],[[],['loss','F:ground:1','F:ground:2']]);
 assert.deepEqual(populationDisplayIds(d),['loss','F:ground:1','F:ground:2']);
 assert.deepEqual(populationDisplayIds(d,false),['F:ground:1','F:ground:2'],'without motion no loss, its choice kept');
 assert.deepEqual(d.monitoredGroupIds,['loss','F:ground:1','F:ground:2']);
});

test('F curves sum all constituent states, including hidden ones, without modifying solver data',()=>{
 const result={timesUs:[0,1],populations:{'ground-1--1':[.2,.1],'ground-1-0':[.3,.2],'ground-1-1':[.5,.4]},totalExcited:[0,.3],mean:{populations:{'ground-1--1':.1,'ground-1-0':.2,'ground-1-1':.4}}};
 const before=JSON.stringify(result),grouped=withPopulationGroups(result,['F:ground:1']);
 assert.deepEqual(grouped.populations['F:ground:1'],[1,.7000000000000001]);
 assert.ok(Math.abs(grouped.mean.populations['F:ground:1']-.7)<1e-14);
 assert.equal(JSON.stringify(result),before);
 // The plot's Dataset: the one chosen curve against the result's samples, named as the page names it.
 const data=populationData(grouped.timesUs,grouped.populations,['F:ground:1'],{'F:ground:1':'F=1'});
 assert.deepEqual(data.declaration.cell[0].labels,['F=1']);assert.deepEqual(data.declaration.point[0].values,[0,1]);assert.deepEqual(data.event.values,[1,.7000000000000001]);
});

test('chosen F and individual curves persist and do not trigger a different physical calculation; a file from before keeps them unless the app chose them',()=>{
 const scene=defaultScene(),d=scene.dynamics,key=trajectoryInputsKey(scene,d);
 d.monitoredStateIds=['ground-2-0'];d.monitoredGroupIds=['F:ground:1','F:D2:3'];
 const loaded=validateScene(JSON.parse(JSON.stringify(scene)));
 assert.equal(Object.hasOwn(loaded.dynamics,'monitorMode'),false);assert.deepEqual(populationDisplayIds(loaded.dynamics),['ground-2-0','F:ground:1','F:D2:3']);
 // A file saved before 2026-12-04 names its curve mode: "manual" keeps the operator's lists, "auto" (the app's last
 // choice) opens with the curves the app starts with now.
 const old=mode=>{const f=JSON.parse(JSON.stringify(scene));f.dynamics.monitorMode=mode;return validateScene(f).dynamics;};
 assert.deepEqual(populationDisplayIds(old('manual')),['ground-2-0','F:ground:1','F:D2:3']);
 assert.deepEqual([old('auto').monitoredStateIds,old('auto').monitoredGroupIds],[[],['loss','F:ground:1','F:ground:2']]);
 assert.throws(()=>old('sometimes'),/dynamics\.monitorMode/);
 assert.equal(trajectoryInputsKey(loaded,loaded.dynamics),key);
 for(const groups of [['unknown'],['F:ground:1','F:ground:1']]){d.monitoredGroupIds=groups;assert.throws(()=>validateScene(JSON.parse(JSON.stringify(scene))));}
});
