// The tweezer's trap depth and frequencies, computed by the page (ui-design.md §6.21, src/trap-frequency.ts): the depth
// is the levels chart's static shift of the tweezer alone, the frequencies the Gaussian beam's curvature at the focus on
// the lab axes, and every case without a trap says why.
import assert from 'node:assert/strict';
import test from 'node:test';
import {defaultScene} from '../dist/js/atom-workbench/src/types.js';
import {exampleScene} from '../dist/js/atom-workbench/src/examples.js';
import {tweezerTrap,trapKHz,trapDepth,chiefState} from '../dist/js/atom-workbench/src/trap-frequency.js';
import {spectroscopyAnalysis} from '../dist/js/atom-workbench/src/spectroscopy.js';
import {MHZ_PER_MK} from '../dist/js/atom-workbench/src/frequency-value.js';
import {RB87} from '../dist/js/atom-workbench/src/physics.js';

const close=(a,b,relative)=>Math.abs(a-b)<=relative*Math.max(Math.abs(a),Math.abs(b));
const H=6.62607015e-34,C=299792458;
/** The levels chart's shift of the chief state with the tweezer's 显示光移 alone on (MHz, a trap's depth positive). */
function chartDepthMHz(scene){
  for(const laser of scene.lasers)laser.showLightShift=false;scene.tweezer.beam.showLightShift=true;
  return -spectroscopyAnalysis(scene).ground.find(level=>level.id===chiefState(scene,scene.dynamics)).starkShiftMHz;
}
/** ω/2π (kHz) of a curvature K (J/m²). */
const kHz=K=>Math.sqrt(K/RB87.massKg)/(2*Math.PI)/1e3;
/** The default tweezer's curvatures across and along the beam (J/m²) for a depth (MHz). */
function curvatures(scene,depthMHz){
  const beam=scene.tweezer.beam,w=beam.waistUm*1e-6,zR=Math.PI*w*w/(beam.frequency.wavelengthNm*1e-9),U=depthMHz*1e6*H;
  return {across:4*U/(w*w),along:2*U/(zR*zR)};
}

test('the depth is the levels chart\'s shift of the tweezer alone; the frequencies its Gaussian curvature',()=>{
  for(const scene of [defaultScene(),exampleScene('mot'),exampleScene('probe'),exampleScene('pgc1d')]){
    const reading=tweezerTrap(scene,scene.dynamics);
    assert.ok('depthUK' in reading,JSON.stringify(reading));
    // The levels chart with the tweezer's 显示光移 alone on draws this shift for the chief state.
    assert.equal(reading.depthUK,chartDepthMHz(structuredClone(scene))/MHZ_PER_MK*1e3);
    assert.equal(trapDepth(reading,'mK'),reading.depthUK/1e3);assert.equal(trapDepth(reading,'μK'),reading.depthUK);
  }
  // The default tweezer (852 nm, 4 mW, w₀ 1.2 µm along +x, the reference R1_TWEEZER's): its depth and frequencies are
  // the closed forms, and the reference's own (motion-solve/refs/expect/R1_TWEEZER.json: 27.593170175282044 k_B × 30 µK,
  // its second-order model's, 6.5e-7 from the all-order shift) to 1e-6.
  const scene=defaultScene(),reading=tweezerTrap(scene,scene.dynamics),{across,along}=curvatures(scene,reading.depthUK*1e-3*MHZ_PER_MK);
  for(const [axis,expected] of [kHz(along),kHz(across),kHz(across)].entries())assert.ok(close(trapKHz(reading,axis),expected,1e-12),`${axis}: ${trapKHz(reading,axis)} ${expected}`);
  for(const [got,expected] of [[reading.depthUK,27.593170175282044*30],[trapKHz(reading,0),11.929110228767618],[trapKHz(reading,1),74.64738070817195],[trapKHz(reading,2),74.64738070817195]])
    assert.ok(close(got,expected,1e-6),`${got} ${expected}`);
  // About 1.5 mK for the lab's tweezer at 7.25 mW (examples.ts LAB).
  assert.ok(close(tweezerTrap(exampleScene('probe'),exampleScene('probe').dynamics).depthUK,1500,1e-3));
});

test('a tilted tweezer turns its curvature onto the lab axes',()=>{
  // Each orientation against its own depth: turning the beam turns its polarization against the field, which moves the
  // depth by its vector and tensor parts (a few 1e-6 here).
  const scene=defaultScene(),check=(expected,words)=>{
    const reading=tweezerTrap(scene,scene.dynamics),{across,along}=curvatures(scene,reading.depthUK*1e-3*MHZ_PER_MK);
    for(const [axis,K] of expected(across,along).entries())assert.ok(close(trapKHz(reading,axis),kHz(K),1e-12),`${words} ${axis}: ${trapKHz(reading,axis)} ${kHz(K)}`);
  };
  // Along +y: the across curvature on x and z, the along one on y.
  scene.tweezer.beam.direction={reference:{kind:'axis',axis:'+y'},thetaDeg:0,phiDeg:0};
  check((across,along)=>[across,along,across],'+y');
  // 45° from +z toward +x: x and z each take half of each curvature, y the across one alone.
  scene.tweezer.beam.direction={reference:{kind:'axis',axis:'+z'},thetaDeg:45,phiDeg:0};
  check((across,along)=>[(across+along)/2,across,(across+along)/2],'45°');
});

test('without a trap the rows say why',()=>{
  const reason=scene=>{const reading=tweezerTrap(scene,scene.dynamics);assert.ok('refusal' in reading,JSON.stringify(reading));assert.equal(trapKHz(reading,0),null);assert.equal(trapDepth(reading,'mK'),null);return reading.refusal;};
  const off=defaultScene();off.tweezer.beam.enabled=false;assert.match(reason(off),/^需要光镊：请在左栏打开光镊/);
  const dark=defaultScene();dark.tweezer.beam.powerMW=0;dark.tweezer.beam.intensityMWcm2=0;assert.match(reason(dark),/^需要光镊：光镊功率为零/);
  // Blue of the D lines the ground state is pushed out of the focus.
  const blue=defaultScene();blue.tweezer.beam.frequency={wavelengthNm:760};delete blue.tweezer.beam.frequencyAnchor;assert.match(reason(blue),/^光镊不约束原子/);
  // So near D2 that a static shift does not hold (the levels chart's rule).
  const near=defaultScene();near.tweezer.beam.frequency={wavelengthNm:780.3};delete near.tweezer.beam.frequencyAnchor;assert.match(reason(near),/^光镊的静态光移不成立/);
});
