// The tweezer (ui-design.md §6.21): the trap motion holds the atom in, a section of the scene of its own
// (types.ts Scene.tweezer) -- its beam, a Gaussian beam focused at the atom, and that beam's reflection when it has
// one. To all that reads the scene's light they are beams like any laser's (types.ts lights); the section only says
// which beam is the trap -- with the beams of its frequency (its reflection, a laser at the same frequency), one
// coherent field: the motion engine's trap light (rust-solver/motion SPEC §1.3).
import type {Laser,LightScene} from './types.js';
import {laserIntensityMWcm2} from './laser-intensity.js';

/** The trap's beam, while the scene has a tweezer (its section is on). */
export function tweezerOf(scene:LightScene):Laser|undefined{const beam=scene.tweezer?.beam;return beam?.enabled?beam:undefined;}
/** Whether the beam `id` is the tweezer's: its beam or its reflection. */
export function tweezerLight(scene:LightScene,id:string):boolean{const t=scene.tweezer;return !!t&&(t.beam.id===id||t.reflection?.id===id);}
/** Why the scene has no tweezer to hold the atom, or empty: its section off, its beam dark, or a reflection beside
 * it -- the trap's light is its one beam (rust-solver motion-atom request.rs `validate`). */
export function tweezerRefusal(scene:LightScene):string{
  const beam=tweezerOf(scene);
  if(!beam)return '运动需要光镊：请在左栏打开光镊。';
  if(!(laserIntensityMWcm2(beam)>0))return '运动需要光镊：光镊功率为零。';
  if(scene.tweezer?.reflection)return '运动中光镊不能有反射光。';
  return '';
}
