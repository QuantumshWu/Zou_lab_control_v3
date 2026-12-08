import test from 'node:test';
import assert from 'node:assert/strict';
import {DESKTOP_SOLVER_DEFAULTS} from '../scripts/desktop-solver-settings.mjs';

test('the desktop solver default is the pool size alone',()=>{
  // Algorithm choices are fixed in the Rust solver; only the pool size remains.
  assert.deepEqual({...DESKTOP_SOLVER_DEFAULTS},{ATOM_SOLVER_THREADS:'8'});
});
