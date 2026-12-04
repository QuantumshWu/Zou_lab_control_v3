// A running motion solve's course (solve-progress.ts): the pipeline's steps as the engine's stages came -- done with
// the time they took, in progress with the time so far, a step again after another a node of its own --, those to come
// in their order, what the step in progress is at, the checkpoints, and the gauge of how far the run stands from its
// targets.
import test from 'node:test';
import assert from 'node:assert/strict';
import {addMark,clockChangesInMs,clockWords,courseMark,courseView,currentStep} from '../dist/js/atom-workbench/src/solve-progress.js';
import {SEMICLASSICAL_POPULATION_TARGET,SOLVE_STEPS} from '../dist/js/atom-workbench/src/solver-types.js';

const mark=(atMs,trajectories,error,stepUs=1.6667)=>({atMs,trajectories,stepUs,error});
const course=(stages,marks=[])=>({startedAt:0,stages:stages.map(([atMs,stage])=>({atMs,stage})),marks});
const shown=view=>view.nodes.map(n=>`${n.label}|${n.detail}|${n.state}`);
const batch=(number,trajectories,want,worst)=>({number,trajectories,want,...(worst===undefined?{}:{worst})});
// A run: the model, the scout (down a rung), the pilot, the product's batches.
const RUN=[[300,{step:'model'}],[5000,{step:'scout',stepUs:3.3333}],[9000,{step:'scout',stepUs:1.6667}],[12000,{step:'pilot',stepUs:1.6667}],
  [52000,{step:'product',stepUs:1.6667,batch:batch(1,88,176,1.85)}],[80000,{step:'product',stepUs:1.6667,batch:batch(2,176,352,1.2)}]];

test('a checkpoint\'s mark: when it came, its trajectories, its step and its largest population error; none without motion; the last again is no new one',()=>{
  const result={motion:{trajectories:264,timeStepUs:.7125},populationAccuracy:{estimatedMaximumError:.072}};
  assert.deepEqual(courseMark(result,1234),{atMs:1234,trajectories:264,stepUs:.7125,error:.072});
  assert.equal(courseMark({populationAccuracy:{estimatedMaximumError:.01}},5),undefined,'a result without motion has no course');
  const c=course([]);addMark(c,mark(1,88,.1));addMark(c,mark(61,88,.1));addMark(c,mark(90,176,.08));
  assert.deepEqual(c.marks.map(m=>m.atMs),[1,90],'the engine\'s last result sent again (Messages::again) is the same checkpoint');
});

test('the steps\' order is the pipeline\'s: the model, the scout, the pilot, the product',()=>{
  assert.deepEqual([...SOLVE_STEPS],['model','scout','pilot','product']);
});

test('before any stage the steps are all to come in their order, the model in progress from the request on',()=>{
  const before=courseView(course([]),2500);
  assert.deepEqual(shown(before),['建模型|已用 2 s|current','侦察||pending','先导||pending','正式批次||pending','结果||pending']);
  assert.match(before.nodes[0].title,/^建模型：.*8 个基态.*（开始后 0 s 开始，已用 2 s）$/);
  assert.equal(before.nodes.slice(1).some(n=>n.title.includes('开始后')),false,'a step to come says what it does, no times');
  assert.equal(before.gauge,undefined);assert.equal(before.words,'尚无检查点');
  assert.deepEqual(currentStep(course([])),{step:'model',sinceMs:0});
});

test('a run: the model, the scout, the pilot and the product, each once; the gauge the checkpoint\'s, then the batch\'s',()=>{
  // The model's stage came 0.3 s after the request: the first step counts from the request.
  const scout=courseView(course(RUN.slice(0,3)),10500);
  assert.deepEqual(shown(scout),['建模型|5 s|done','侦察|已用 5 s|current','先导||pending','正式批次||pending','结果||pending']);
  assert.match(scout.nodes[0].title,/^建模型：.*（开始后 0 s 开始，用时 5 s）$/);
  assert.equal(scout.words,'侦察 · 时间步长 3.33 → 1.67 μs · 尚无检查点');
  assert.deepEqual(currentStep(course(RUN.slice(0,3))),{step:'scout',sinceMs:5000});
  assert.equal(clockChangesInMs(10500,currentStep(course(RUN.slice(0,3))).sinceMs),500,'the step in progress\'s clock turns at its own second');
  // The pilot: the gauge is the last checkpoint's populations.
  const pilot=courseView(course(RUN.slice(0,4),[mark(30000,88,.072)]),32000);
  assert.deepEqual(shown(pilot).slice(1),['侦察|7 s|done','先导|已用 20 s|current','正式批次||pending','结果||pending']);
  assert.equal(pilot.gauge.fraction,SEMICLASSICAL_POPULATION_TARGET/.072);assert.equal(pilot.gauge.words,'布居误差 7.2%，目标 5%');
  assert.equal(pilot.words,'先导 · 时间步长 1.67 μs · 检查点 1');
  // The product: the batch's own gauge, its largest total over target.
  const product=courseView(course(RUN,[mark(30000,88,.072),mark(80000,176,.061)]),110500);
  assert.deepEqual(shown(product),['建模型|5 s|done','侦察|7 s|done','先导|40 s|done','正式批次|已用 58 s|current','结果||pending']);
  assert.match(product.nodes[2].title,/^先导：.*8 态模型对 32 态的布居误差，最后按站住那一级的轨迹记账（开始后 12 s 开始，用时 40 s；时间步长 1.67 μs）$/);
  assert.equal(product.nodes.some(n=>/选态/.test(n.title)),false,'no step says the selection\'s words');
  assert.equal(product.gauge.fraction,1/1.2);assert.equal(product.gauge.words,'误差最大的一项是目标的 1.2 倍');
  assert.equal(product.words,'第 2 批：176 → 352 条轨迹 · 时间步长 1.67 μs · 检查点 2');
  assert.match(product.nodes[3].title,/^正式批次：.*（开始后 52 s 开始，已用 58 s；时间步长 1.67 μs）$/);
  assert.deepEqual(currentStep(course(RUN)),{step:'product',sinceMs:52000});
  // A batch with no worst: the gauge is the last checkpoint's populations.
  const unworst=courseView(course([...RUN.slice(0,4),[52000,{step:'product',stepUs:1.6667,batch:batch(1,88,176)}]],[mark(52000,88,.061)]),57000);
  assert.equal(unworst.gauge.words,'布居误差 6.1%，目标 5%');
  assert.equal(unworst.words,'第 1 批：88 → 176 条轨迹 · 时间步长 1.67 μs · 检查点 1');
  // The 8-state engine's product: its step alone, the trajectories in hand the last checkpoint's.
  const stepOnly=courseView(course([...RUN.slice(0,4),[52000,{step:'product',stepUs:1.6667}]],[mark(52000,176,.061)]),57000);
  assert.equal(stepOnly.words,'正式批次 · 时间步长 1.67 μs · 176 条轨迹 · 检查点 1');assert.equal(stepOnly.gauge.words,'布居误差 6.1%，目标 5%');
});

test('the course\'s clock: whole seconds, then minutes and seconds, then hours and minutes; it changes at the next whole second of the step in progress',()=>{
  assert.deepEqual([0,999,59999,60000,3599999,3723000].map(ms=>clockWords(ms)),['0 s','0 s','59 s','1 min 0 s','59 min 59 s','1 h 2 min']);
  assert.deepEqual([0,1500,2999].map(ms=>clockChangesInMs(ms)),[1000,500,1]);
  assert.equal(clockChangesInMs(5300,5000),700,'the step began at 5 s: its clock turns at 6 s');
});
