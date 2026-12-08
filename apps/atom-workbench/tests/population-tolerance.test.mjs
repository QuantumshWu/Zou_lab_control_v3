import test from 'node:test';
import assert from 'node:assert/strict';
import {POPULATION_TOLERANCE,defaultDynamics,defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {trajectoryInputsKey} from '../dist/js/atom-workbench/src/dynamics-cache-key.js';
import {prepareNativeSolve} from '../scripts/native-protocol.mjs';

// The population accuracy is the solver's own target (POPULATION_TOLERANCE, 5%): no setting, no part of a scene, of a
// request or of a request's identity.
test('no native request carries a population accuracy, whatever the scene or the options carry',()=>{
  assert.equal(POPULATION_TOLERANCE,.05);assert.ok(!('populationTolerance' in defaultDynamics()));
  for(const stray of [undefined,.001,.02,.05,'0.01',null]){
    const scene=defaultScene();if(stray!==undefined)scene.dynamics.populationTolerance=stray;
    for(const options of [{},{populationTolerance:stray},{meanOnly:true}]){
      const {payload}=prepareNativeSolve({scene,options});
      assert.ok(!('populationTolerance' in payload.options),`${stray} ${JSON.stringify(options)}`);
    }
  }
});

test('a stray tolerance is no part of the request identity',()=>{
  const scene=defaultScene(),settings=scene.dynamics,before=trajectoryInputsKey(scene,settings);
  for(const stray of [.001,.02,'x'])assert.equal(trajectoryInputsKey(scene,{...settings,populationTolerance:stray}),before);
});
