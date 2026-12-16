// 示例…: ready-made scenes. Loading one replaces the whole scene; the caller asks first when the
// current scene holds edits. Five scenes of one Rb87 atom in an 852 nm tweezer on the D2 line. The first
// four start in |F=2, m=2⟩, the atom moving in 3D, its motion thermal at EXAMPLE_TEMPERATURE_UK along
// every axis, solved over EXAMPLE_DURATION_US; the fifth holds the atom at the focus from F=1 (scene 5).
// The app starts with STARTUP_EXAMPLE (scene-file.ts startupScene).
// A retro-reflected beam is the app's reflection of its source (reflection.ts), never a laser of its own.
import {defaultScene,lights,newLaser} from './types.js';
import type {AxisName,Direction,FrequencyExpr,Laser,Scene} from './types.js';
import {RB87,resolveSceneFrequencies} from './physics.js';
import {normalizeLaserIntensity} from './laser-intensity.js';
import {addReflection} from './reflection.js';
import {oppositeDirection} from './direction.js';

/** Scene 1, the MOT: the tweezer's power (mW) and waist (μm); the cooling beams' detuning from F=2 → F′=3 (in units of
 * the D2 Γ, as in free space) and each source beam's intensity (mW/cm², its reflection the same); the repump's
 * intensity (mW/cm²), on resonance with F=1 → F′=2. */
export const MOT={tweezerMW:3.5,tweezerWaistUm:1,coolingDetuningGamma:-6,coolingMWcm2:3,repumpMWcm2:1};
/** Scenes 2 to 5, the lab's: the tweezer's power (mW) for its 1.5 mK depth (the default tweezer -- 852 nm, waist
 * 1.2 μm -- makes 828 μK at 4 mW, the depth linear in the power); the probe's power (mW, the lab's 100 μW, typed in
 * μW) and waist (μm, 1 mm), which the PGC scenes' other cooling beams share. */
export const LAB={tweezerMW:7.25,probeMW:.1,probeWaistUm:1000};
/** Scenes 2 and 3: the field (G) along +z; the probe's offset from the zero-field F=2 → F′=3 line (MHz, red) and, in
 * scene 2, the cooling pair's common axis's tilt from +z toward the tweezer's axis +x (°; scene 3's pair is along ±z
 * exactly). */
export const PGC1D={fieldG:3,probeOffsetMHz:-20,tiltDeg:5};
/** Scenes 4 and 5, at zero field: the probe's offset from the zero-field F=2 → F′=3 line (MHz, red) and its tilt from
 * +z toward the tweezer's axis +x (°). */
export const PROBE={offsetMHz:-40,tiltDeg:4};
/** The ground F=2 Larmor frequency per gauss, MHz/G per Δm = 1: g_F μ_B/h with g_F = (g_J + 3 g_I)/4 ≈ 1/2
 * (F=2, I=3/2, J=1/2), the slope of the app's own ground Zeeman Hamiltonian (physics.ts) at low field. */
export const F2_LARMOR_MHZ_PER_G=RB87.muBOverH*(RB87.groundGJ+3*RB87.gI)/4;

/** The examples, in the menu's order (the user's names, 2026-12-15). */
export const EXAMPLES:readonly {key:string;label:string}[]=[
  {key:'mot',label:'MOT'},
  {key:'pgc1d',label:'1D PGC'},
  {key:'pgc3d',label:'3D PGC'},
  {key:'probe',label:'Probe with reflection'},
  {key:'pushout',label:'Pushout depump'},
];
/** The scene the app starts with (the user's, 2026-12-12): the 3D PGC, with its cooling-frequency scan. */
export const STARTUP_EXAMPLE='pgc3d';
/** Every example's initial motion temperature (μK), duration (μs, written in ms) and samples. */
export const EXAMPLE_TEMPERATURE_UK=100,EXAMPLE_DURATION_US=1e3,EXAMPLE_SAMPLES=1001;
/** Scene 5's duration (μs, written in ms): long enough to watch F=1 empty. */
export const PUSHOUT_DURATION_US=1e5;

const axis=(name:AxisName):Direction=>({reference:{kind:'axis',axis:name},thetaDeg:0,phiDeg:0});
/** A new scene with every example's dynamics: from |2,+2⟩, the atom moving, thermal at EXAMPLE_TEMPERATURE_UK, over
 * EXAMPLE_DURATION_US (written in ms) in EXAMPLE_SAMPLES samples. */
function base():Scene{
  const scene=defaultScene();
  Object.assign(scene.dynamics,{initialStateId:'ground-2-2',durationUs:EXAMPLE_DURATION_US,durationUnit:'ms',samples:EXAMPLE_SAMPLES});
  scene.dynamics.motion.temperatureUK=EXAMPLE_TEMPERATURE_UK;
  return scene;
}
/** An offset from the zero-field D2 transition F → F′. */
const detuned=(offsetMHz:number,Fg:1|2,Fe:number):FrequencyExpr=>({base:{kind:'transition',line:'D2',Fg,Fe},offsetMHz});

/** Scene 1, the MOT's beams (called the 3D PGC until 2026-12-10), without its gradient. Free space would do for the
 * molasses, but motion holds the atom in the scene's tweezer
 * (tweezer.ts tweezerRefusal), so the atom sits in an 852 nm tweezer along z, polarized along x (π to
 * the quantization axis: no field, its reference axis along x). Three σ+σ− D2 cooling pairs below F=2 → F′=3: a
 * circular beam along each of +x, +y and +z, retro-reflected by a mirror through a λ/4 plate passed twice, which
 * keeps the handedness about the beam's own k (the MOT's retro-reflection); the z pair, along the quadrupole axis,
 * of the other helicity than the x and y pairs. A pair's two circular beams make a polarization turning along the
 * pair at constant intensity, so the pairs need no choice of linear axes. One repump beam along +x on F=1 → F′=2.
 * Every beam's phase at the focus is its source's plus its mirror's (zero): the six beams' fixed interference
 * there, a frozen snapshot of an experiment's drifting phases, sets how well each axis cools. */
function mot():Scene{
  const scene=base(),plane=scene.lasers[0]!;
  Object.assign(scene.fields[0]!,{magnitudeG:0,direction:axis('+x')});
  const gamma=RB87.D2.gammaHz/(2*Math.PI*1e6);
  const beam=(id:string,name:string,frequency:FrequencyExpr,intensityMWcm2:number,along:AxisName,ellipticityDeg:number):Laser=>
    ({...structuredClone(plane),id,name,frequency,intensityMWcm2,direction:axis(along),polarizationAngleDeg:0,ellipticityDeg,phaseDeg:0});
  const cooling=(name:'x'|'y'|'z',helicity:1|-1)=>beam(`cool-${name}`,`冷却光 +${name}`,detuned(MOT.coolingDetuningGamma*gamma,2,3),MOT.coolingMWcm2,`+${name}`,45*helicity);
  const sources=[cooling('x',1),cooling('y',1),cooling('z',-1)];
  Object.assign(scene.tweezer.beam,{direction:axis('+z'),powerMW:MOT.tweezerMW,waistUm:MOT.tweezerWaistUm});
  scene.lasers=[...sources,beam('repump','回泵光 +x',detuned(0,1,2),MOT.repumpMWcm2,'+x',0)];
  resolveSceneFrequencies(scene);
  for(const source of sources)addReflection(scene,source).reflection!.quarterWave=true;
  return scene;
}

/** The lab of scenes 2 to 5, as the operator makes it: the probe (a laser added with ＋, types.ts newLaser) at LAB's
 * power and waist, `offsetMHz` from the zero-field F=2 → F′=3 line; the default tweezer (along +x, linear along z) at
 * LAB.tweezerMW; a repump added with ＋ (50 μW in a 1 mm waist) on F=1 → F′=2, turned to come along +y -- across the
 * tweezer (x) and the field (z) --, linear along z (ψ = 90° in its frame; a laser added with ＋ comes along +x); the
 * default bias field (+z) at `fieldG`. The repump is set on the free atom's line: at the focus the tweezer moves
 * F=1 → F′=2 by about +46 MHz (ground −31 MHz, F′=2 +15 MHz; the levels page shows it), so in the trap it returns
 * only about 2.5 × 10⁴ /s against the probe's pumping out of F=2: a rate balance, no dark state; on the trapped line
 * (a repump offset of +45 to +50 MHz) it empties F=1. */
function lab(fieldG:number,offsetMHz:number):{scene:Scene;probe:Laser}{
  const scene=base(),probe=newLaser('probe','探测光','D2'),repump=newLaser('repump','回泵光','D2');
  scene.fields[0]!.magnitudeG=fieldG;
  Object.assign(probe,{frequency:detuned(offsetMHz,2,3),powerMW:LAB.probeMW,waistUm:LAB.probeWaistUm,powerUnit:'μW'});
  repump.frequency=detuned(0,1,2);
  Object.assign(repump,{direction:axis('+y'),polarizationAngleDeg:90});
  scene.tweezer.beam.powerMW=LAB.tweezerMW;
  scene.lasers=[probe,repump];
  return {scene,probe};
}

/** The lab's probe at zero field, PROBE.offsetMHz from F=2 → F′=3, in the lab's geometry (the user's, 2026-12-09: the
 * field and the probe along z, the repump along y): the probe along the field's axis +z -- the quantization axis at
 * zero field --, tilted PROBE.tiltDeg toward the tweezer's axis +x, as scene 2's is. Its polarization: a beam along z
 * has no π light to give (its field is across z), so the choice is among σ+, σ− and their sums; it is circular of
 * positive handedness about its own k (χ = +45°, ψ = 0), σ+ on z but for the tilt's share -- what a probe along the
 * field is in the lab, driving the closed |2,+2⟩ → |3′,+3⟩ line from |2,+2⟩, and scene 2's probe. */
function zeroFieldProbe():{scene:Scene;probe:Laser}{
  const {scene,probe}=lab(0,PROBE.offsetMHz);
  Object.assign(probe,{direction:{reference:{kind:'axis',axis:'+z'},thetaDeg:PROBE.tiltDeg,phiDeg:0},polarizationAngleDeg:0,ellipticityDeg:45});
  return {scene,probe};
}

/** Scene 4, Probe with reflection: the zero-field probe with the repump, retro-reflected through the mirror's λ/4
 * plate, which keeps the handedness about the beam's own k: the reflection is σ− on z, with the probe a σ+σ− pair
 * (linear light whose axis turns along z, no intensity standing wave). */
function probeAtZeroField():Scene{
  const {scene,probe}=zeroFieldProbe();
  resolveSceneFrequencies(scene);
  addReflection(scene,probe).reflection!.quarterWave=true;
  return scene;
}

/** Scene 5, Pushout depump (the user's, 2026-12-15): scene 4's probe alone -- no reflection, no repump -- on the
 * atom in F=1, unpolarized. The probe, red of F=2 → F′=3, is 6.8 GHz from every F=1 line, yet it still excites F=1
 * off resonance, and a decay that lands in F=2 leaves the atom there: F=1 slowly empties into F=2 (held at the focus,
 * about 13 % in 50 ms). The atom held at the focus (motion off) over PUSHOUT_DURATION_US. */
function pushoutDepump():Scene{
  const {scene,probe}=zeroFieldProbe();
  scene.lasers=[probe];
  Object.assign(scene.dynamics,{initialState:{kind:'unpolarized',manifold:'F1'},durationUs:PUSHOUT_DURATION_US});
  scene.dynamics.motion.enabled=false;
  return scene;
}

/** Scene 2, a 1D PGC in a field, as the lab runs it: the probe at LAB's 100 μW in its 1 mm waist along the
 * field B (+z, PGC1D.fieldG) tilted PGC1D.tiltDeg toward the tweezer's axis +x -- (sin 5°, 0, cos 5°) --, circular of
 * positive handedness about its own k (σ+ on B but for the tilt's share), and a PGC beam of the probe's power and
 * waist against it, circular of the probe's handedness about its own k (σ− on B but for the tilt's). The tweezer,
 * linear along z, is π to B. The repump (the lab's, along +y) is across both the tweezer (x) and the cooling pair (z) and π to B.
 * Why this frequency: the σ+σ− pair's sum is linear light whose axis turns about B along z. In a frame turning
 * about B at the F=2 Larmor frequency ω_L = g_F μ_B B/ħ (0.70 MHz/G per Δm = 1, 2.10 MHz at 3 G) the ground Zeeman
 * term vanishes, and the σ± light read there shifts by ∓ω_L. With ω_probe − ω_PGC = 2ω_L both beams land on one
 * frequency: a static σ+σ− molasses at zero field, cooling toward v = 0 (at equal frequencies the field moves that
 * point to kv = ω_L, 1.6 m/s at 3 G). In the lab frame: the two-photon transition |2,m⟩ → |2,m+2⟩ -- a σ+ photon
 * absorbed from the probe, one emitted into the σ− PGC beam -- is resonant for an atom at rest,
 * ω_probe − ω_PGC = (E(m+2) − E(m))/ħ = 2ω_L. So the PGC beam is 2 × 0.70 MHz/G × 3 G ≈ 4.2 MHz red of the probe,
 * −24.2 MHz from the zero-field F=2 → F′=3 line. Left out of the picture: the excited state's g_F′ = 2/3, a residual
 * 0.7 MHz per m′ in the turning frame against the 22 MHz detuning, and F=1 (g_F = −1/2), which the repump empties.
 * The tweezer's light, π, is unchanged by the turning frame. */
function pgc1dInField():Scene{
  const {scene,probe}=lab(PGC1D.fieldG,PGC1D.probeOffsetMHz);
  // From the axis +z (B's) tilted toward +x (θ′ = 5°, φ′ = 0: the frame of +z is the lab's, so φ′ = 0 is +x), shown
  // and edited as these angles; circular of positive handedness about its own k (χ = +45°, ψ = 0).
  Object.assign(probe,{direction:{reference:{kind:'axis',axis:'+z'},thetaDeg:PGC1D.tiltDeg,phiDeg:0},ellipticityDeg:45,polarizationAngleDeg:0});
  const raman=2*F2_LARMOR_MHZ_PER_G*PGC1D.fieldG;
  // The opposite direction's frame keeps the probe's x and reverses its y (direction.ts): χ = +45° there is σ− about B.
  const pgc:Laser={...structuredClone(probe),id:'pgc',name:'PGC 光',direction:oppositeDirection(probe.direction),ellipticityDeg:45,
    frequency:detuned(PGC1D.probeOffsetMHz-raman,2,3)};
  scene.lasers.splice(1,0,pgc);
  return scene;
}

/** Scene 3, a 3D PGC in the field (the user's, 2026-12-10): scene 2 -- its field, tweezer and repump as they are, its
 * probe and PGC beam but exactly along ±z, B's axis, without scene 2's tilt (the user's, 2026-12-10): pure σ+ and σ− on
 * B -- with cooling light along the other two axes too: a beam along +x and one along +y, each retro-reflected
 * by a mirror through a λ/4 plate passed twice (a σ+σ− pair, the MOT's retro-reflection), circular of positive
 * handedness about its own k, of the probe's power and waist. The two are one frequency, as in the lab: the +y beam's
 * is the +x beam's (its base, offset 0), so a scan of the +x beam's frequency moves both.
 * Why their frequency matters: across B a circular beam is π for half its power and σ+ and σ− for a quarter each
 * (σ± (1 ± cos θ)²/4, π sin²θ/2 at θ = 90°). A photon taken from the σ+ probe and given to these beams takes the atom
 * from |2,m⟩ to |2,m+Δm⟩, Δm = 0, 1, 2 for their σ+, π, σ−: resonant at rest when their frequency is the probe's less
 * Δm ω_L. One taken from them and given to the σ− PGC beam, Δm = 2, 1, 0 for their σ+, π, σ−: when it is the PGC
 * beam's plus Δm ω_L. So at the probe's frequency, at the PGC beam's (2ω_L, 4.2 MHz, red of it) and at their mean they
 * make a Raman resonance with the 1D pair, each where the lab sees the atoms cooled. They start at the mean,
 * −22.1 MHz from the zero-field F=2 → F′=3 line. */
function pgc3dInField():Scene{
  const scene=pgc1dInField(),[probe,pgc]=['probe','pgc'].map(id=>scene.lasers.find(laser=>laser.id===id)!) as [Laser,Laser];
  // Along +z and against it (θ′ = 0 and 180°): the opposite direction keeps the probe's frame x (direction.ts), so
  // χ = +45° about the PGC beam's own k is σ− on B, as in scene 2.
  probe.direction=axis('+z');pgc.direction=oppositeDirection(probe.direction);
  const beam=(id:string,name:string,along:AxisName,frequency:FrequencyExpr):Laser=>
    ({...structuredClone(probe),id,name,direction:axis(along),ellipticityDeg:45,polarizationAngleDeg:0,frequency});
  const x=beam('cool-x','冷却光 +x','+x',detuned(PGC1D.probeOffsetMHz-F2_LARMOR_MHZ_PER_G*PGC1D.fieldG,2,3));
  const y=beam('cool-y','冷却光 +y','+y',{base:{kind:'laser',id:x.id},offsetMHz:0});
  scene.lasers.push(x,y);
  resolveSceneFrequencies(scene);
  for(const source of [x,y])addReflection(scene,source).reflection!.quarterWave=true;
  // Its scan (the user's, 2026-12-12): the cooling beams' frequency (the +x beam's; the +y beam follows it) from −27 to
  // −17 MHz against the zero-field F=2 → F′=3 line, 50 points -- across the three Raman resonances above.
  scene.scan={axes:[{port:`laser:${x.id}:frequency-value`,unit:'MHz',mode:'range',values:[],value_text:'',range:{start:-27,stop:-17,count:50}}]};
  return scene;
}

const SCENES:Record<string,()=>Scene>={mot,pgc1d:pgc1dInField,pgc3d:pgc3dInField,probe:probeAtZeroField,pushout:pushoutDepump};
/** The example `key` (EXAMPLES): every one on D2, opened on the dynamics page. */
export function exampleScene(key:string):Scene{
  const build=SCENES[key],label=EXAMPLES.find(example=>example.key===key)?.label;
  if(!build||label===undefined)throw new Error(`没有示例「${key}」。`);
  const scene=build();scene.name=label;
  resolveSceneFrequencies(scene);lights(scene).forEach(normalizeLaserIntensity);
  return scene;
}
