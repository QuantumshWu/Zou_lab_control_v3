// The app's examples (src/examples.ts) as the native solver receives them: each example's motion solve, its options
// as the app sends them (src/solver-client.ts) through the one request builder (native-protocol.mjs
// prepareNativeSolve), written to rust-solver/motion-solve/refs/requests/APP_<key>.json -- the format of every
// request there (`ZLC_REQUEST`, motion-solve/src/measure.rs). Re-export whenever an example changes:
//   node scripts/build.mjs && node scripts/export-example-requests.mjs
import {writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {prepareNativeSolve} from './native-protocol.mjs';
import {FULL_MODEL_SCHEMA} from '../dist/js/atom-workbench/src/solver-protocol.js';
import {POPULATION_TOLERANCE,canonicalInitialState,resolveInitialState} from '../dist/js/atom-workbench/src/types.js';
import {EXAMPLES,exampleScene} from '../dist/js/atom-workbench/src/examples.js';
import {motionRequest} from '../dist/js/atom-workbench/src/motion.js';

const folder=fileURLToPath(new URL('../rust-solver/motion-solve/refs/requests/',import.meta.url));
for(const {key} of EXAMPLES){
  const scene=exampleScene(key),settings=scene.dynamics,motion=motionRequest(settings);
  if(!motion)throw Error(`示例 ${key} 没有运动`);
  // The options of the app's motion solve (solver-client.ts SolverClient.run).
  const options={initialStateId:settings.initialStateId,initialState:canonicalInitialState(resolveInitialState(settings)),durationUs:settings.durationUs,
    samples:settings.samples,populationTolerance:POPULATION_TOLERANCE,meanHorizonUs:settings.meanHorizonUs,includeMean:false,meanOnly:false,motion,device:settings.motion.device};
  const {payload}=prepareNativeSolve({modelSchema:FULL_MODEL_SCHEMA,scene,options});
  const file=`${folder}APP_${key}.json`;
  await writeFile(file,JSON.stringify({id:`APP_${key}`,...payload})+'\n');
  console.log(file,payload.options.durationUs,'us',payload.options.samples,'samples',payload.options.device);
}
