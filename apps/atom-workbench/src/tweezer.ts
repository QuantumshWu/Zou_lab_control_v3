// The tweezer (ui-design.md §6.21): the trap motion holds the atom in, a section of the scene of its own
// (types.ts Scene.tweezer) -- one beam, a Gaussian beam focused at the atom, with no reflection. To all that reads
// the scene's light it is a beam like any laser's (types.ts lights); the section says which beam is the trap, the
// motion engine's trap light (rust-solver/motion SPEC §1.3).
import type {Laser,LightScene} from './types.js';
import {laserIntensityMWcm2} from './laser-intensity.js';

/** The trap's beam, while the scene has a tweezer (its section is on). */
export function tweezerOf(scene:LightScene):Laser|undefined{const beam=scene.tweezer?.beam;return beam?.enabled?beam:undefined;}
/** Why the scene has no tweezer to hold the atom, or empty: its section off or its beam dark. */
export function tweezerRefusal(scene:LightScene):string{
  const beam=tweezerOf(scene);
  if(!beam)return '运动需要光镊：请在左栏打开光镊。';
  if(!(laserIntensityMWcm2(beam)>0))return '运动需要光镊：光镊功率为零。';
  return '';
}
