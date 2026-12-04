// Directions for tests, written as the scene file writes them (direction.ts).
import {shortcutDirection,shortcutField} from '../dist/js/atom-workbench/src/direction.js';
/** The usual spherical (θ, φ): the reference axis z and the offset. */
export const spherical=(thetaDeg,phiDeg)=>({reference:{kind:'axis',axis:'+z'},thetaDeg,phiDeg});
/** A reference axis given by angles, no offset: how a field saved as (θ, φ) loads. */
export const along=(thetaDeg,phiDeg)=>({reference:{kind:'angles',thetaDeg,phiDeg},thetaDeg:0,phiDeg:0});
/** A field of `magnitudeG` along (θ, φ). */
export const field=(id,magnitudeG,thetaDeg=0,phiDeg=0)=>({id,name:id,enabled:true,magnitudeG,direction:along(thetaDeg,phiDeg)});
/** One field along a lab vector (its direction as angles). */
export function fieldAlong(vector,id='b'){
  const [x,y,z]=vector,r=Math.hypot(x,y,z);
  return field(id,r,Math.acos(z/r)*180/Math.PI,Math.atan2(y,x)*180/Math.PI);
}
/** A light placed for a pure σ± or π on its field, as the operator does it: the direction set with the 沿 +B or
 * 垂直 B shortcut (direction.ts), then the light's own polarization about its own k -- circular (χ = ±45°) along B,
 * linear on the shortcut's axis (ψ = 0, E along B) across it. The σ⁻/π/σ⁺ parts follow from these (physics.ts
 * polarization); no polarization choice moves a light. */
export function placeForPure(laser,fields,kind){
  laser.direction=shortcutDirection(shortcutField(fields,laser.direction),kind==='pi'?'perpendicular':'parallel');
  laser.ellipticityDeg=kind==='pi'?0:kind==='sigma-plus'?45:-45;
  laser.polarizationAngleDeg=0;
}
