import type {ComplexAmplitude,Scene,DynamicsSettings,Laser,Level,InitialStateSpec,Vec3} from './types.js';
import {resolveInitialState} from './types.js';
import {laserModelCorrection,nextModelForms,outsideFieldForm,staticModelBackground} from './spectroscopy.js';
import {atomicSystem,composeMagneticField,drivingLasers,laserIntensityMWcm2,laserCarrierOffsetMHz,laserFrequencyMHz,captureLaserFrequencyAnchor,RB87,sinCosDegrees,accurateSum} from './physics.js';
import {directionVector,invert,rotate,type Frame} from './direction.js';
import {MOTION_FRAME,type MotionRequest} from './motion.js';
import {tweezerOf,tweezerRefusal} from './tweezer.js';
import {laserWaistUm} from './laser-intensity.js';
import {FULL_MODEL_SCHEMA} from './solver-protocol.js';

/** The rb87-full/2 model sent to the Rust worker: 32 states, complex row-major matrices, H in rad/us, emission
 * amplitudes in 1/sqrt(us). What is sent: the states, the initial density, the frequency axes and the motion block
 * (MotionModel), which holds H0, every beam's couplings and the emission.
 *
 * Physics: every enabled laser of nonzero intensity couples every allowed D1 and D2 dipole, co- and
 * counter-rotating, whatever its detuning. The frame is one optical rotating frame (excited states at the reference
 * carrier, ground states unrotated), in which spontaneous emission is static across both D lines and both ground F.
 * Static in H0: the magnetic field, and every laser's second-order shift through the states outside the 32-state
 * model and its Rb+ core polarizability (spectroscopy.ts staticModelBackground). */
export interface MasterMatrix {real:number[];imag:number[]}
/** The motion block of the model (ui-design.md §6.20), sent with every solve: a single atom in the tweezer, the
 * beam `trapBeamId` (tweezer.ts: the scene's tweezer; its focus is the atom's place), moving in 3D (`axis` "3d" and
 * `temperatureUK` given) or held at the focus (neither given). Its frame is the lab's x, y, z
 * (motion.ts MOTION_FRAME). It keeps the beams apart: two counter-propagating beams of one frequency
 * are two beams here, each with its own amplitude at the atom's position.
 * - `hamiltonian`: H0 in the frame (rad/us) without any beam: the field and the beams' static
 *   shifts at the atom. The beams' couplings are in `beams`.
 * - `frameFrequenciesMHz`: the frequency each state's frame rotates at -- 0 for the ground states,
 *   the reference carrier for the excited ones. A photon emitted e → g has the frequency
 *   (H0_ee − H0_gg)/2π + frame_e − frame_g.
 * - `beams`, every driving laser: `name`; `direction`, its unit wave vector in the motion frame;
 *   `waveNumberPerUm`, |k| = 2πν/c (rad/um); `waistUm`, for a Gaussian beam focused at the atom
 *   (given by power and waist or by NA) the 1/e² intensity radius at its focus, the atom; a laser
 *   given by its local intensity has none, a plane wave. A waist says what the beam is, not that it
 *   traps: the engine keeps every beam's profile where it matters. `intensityMWcm2`, the intensity at
 *   the atom, a focused beam's peak; `frequencyIndex`, ν − ν_frame = Σ_k index_k frequencyCoordinates.frequenciesMHz_k;
 *   `coupling` X and `counterCoupling` R, the co- and counter-rotating excited ← ground couplings
 *   at the atom (rad/us): with a(r) the beam's amplitude at r relative to the atom's, the beam
 *   drives a(r) X e^{−i 2π (ν − ν_frame) t} + a(r)* R e^{+i 2π (ν + ν_frame) t} + h.c.;
 *   `outsideShift`, its static shift through the states outside the model and the Rb⁺ core at the
 *   atom (rad/us, Hermitian, in the model basis): its share of `hamiltonian`, which scales with
 *   |a(r)|²; `electricField`, its field at the atom (V/m) on the spherical components q = −1, 0, +1
 *   of the quantization axis, polarization and initial phase in it: the field X and R are of.
 * - `outsideForms`, per frequency (`frequencyIndex`) the outside shift as a form in the summed field
 *   E of its beams (spectroscopy.ts `outsideFieldForm`, rad/us/(V/m)²): beams of one frequency
 *   interfere there too, which their `outsideShift`s leave out; and its `transitions`, per transition
 *   of a 32-state manifold to a level outside the model (`name`, e.g. 5P3/2→5D5/2) the error of that
 *   second-order term, (coupling/detuning)², as a form in the same field and coordinates
 *   (1/(V/m)²): `mixing`, nine arrays of one number per model state, each state's population in the
 *   level (the diagonal of the form's matrix in the model basis); and `shift`, the term itself
 *   (rad/us/(V/m)², the diagonal of its own part of the outside form), the shift that error is of.
 * - `emission`: the lowering dipole operator's Cartesian components (1/sqrt(us)) on the motion
 *   frame's axes: Σ_a D[C_a] is the model's spontaneous emission, and the photon of C_a has the
 *   angular pattern of a dipole along a, so its recoil follows from that pattern.
 * - `trapBeamId` (the tweezer among `beams`), `massKg` and the lab field `fieldVectorG` (G); of a moving atom
 *   `axis` ("3d") and `temperatureUK` (the initial motion, thermal along each axis). */
export interface MotionModel {
  axis?:'3d';trapBeamId:string;temperatureUK?:number;massKg:number;fieldVectorG:Vec3;
  hamiltonian:MasterMatrix;frameFrequenciesMHz:number[];beams:MotionModelBeam[];outsideForms:MotionOutsideForm[];emission:[MasterMatrix,MasterMatrix,MasterMatrix];
}
export interface MotionModelBeam {
  id:string;name:string;direction:Vec3;waveNumberPerUm:number;waistUm?:number;intensityMWcm2:number;frequencyIndex:number[];coupling:MasterMatrix;counterCoupling:MasterMatrix;
  outsideShift:MasterMatrix;electricField:[ComplexAmplitude,ComplexAmplitude,ComplexAmplitude];
}
export interface MotionOutsideForm {frequencyIndex:number[];matrices:MasterMatrix[];transitions:MotionOutsideTransition[]}
export interface MotionOutsideTransition {name:string;mixing:number[][];shift:number[][]}
const N=32,TAU=2*Math.PI,HBAR=1.0545718176461565e-34,H_PLANCK=6.62607015e-34,EPS=8.8541878128e-12,C=299792458,zeros=()=>Array(N*N).fill(0),matrix=():MasterMatrix=>({real:zeros(),imag:zeros()});
/** h * 1 MHz / k_B, in kelvin. */
const MHZ_KELVIN=6.62607015e-34*1e6/1.380649e-23;

type AtomicSystem=ReturnType<typeof atomicSystem>;
interface BareFieldModel {systems:Record<'D1'|'D2',AtomicSystem>;collapse:MasterMatrix[]}
// Both D lines together (physics.atomicSystem caches one line). Independent of
// optical power, detuning, polarization and initial state.
const bareCache=new Map<number,BareFieldModel>();
/** Field-dressed D-line systems and their free-atom emission operators: one
 * operator per spherical component q of the emitted photon, NOT one jump per
 * transition, line or ground manifold. Each C_q contains both D lines and both
 * ground-F channels with amplitude d_eg sqrt(K omega_eg^3) (the Born-Markov
 * form, no secular approximation), so C_q rho C_q^dagger keeps radiative
 * coherence transfer, and far-detuned Raman scattering keeps the D1/D2
 * interference that suppresses spin flips. */
function bareFieldModel(magnitude:number):BareFieldModel {
 const cached=bareCache.get(magnitude);if(cached)return cached;
 const systems={D1:atomicSystem('D1',magnitude),D2:atomicSystem('D2',magnitude)},collapse=[matrix(),matrix(),matrix()];
 for(const line of ['D1','D2'] as const){
  const system=systems[line],data=RB87[line],start=line==='D1'?8:16;
  for(let e=0;e<system.excited.length;e++)for(let g=0;g<system.ground.length;g++){
   const excited=system.excited[e]!,ground=system.ground[g]!,q=excited.m-ground.m;
   if(q!==-1&&q!==0&&q!==1)continue;
   // At B=0 this is an exact symmetry rule, not a numerical cutoff.
   if(magnitude===0&&Math.abs(excited.F-ground.F)>1)continue;
   // atomicSystem uses the D2 stretched dipole as its common unit. Undo the
   // D1/D2 radial ratio here: Gamma already contains it.
   const amplitude=system.dipoles[e*8+g]!*RB87.D2.dipole/data.dipole;
   const frequencyHz=data.frequencyHz+1e6*(excited.energyMHz-ground.energyMHz);
   if(!(frequencyHz>0))throw new Error('Magnetic field exceeds the positive optical-frequency domain of this D-line model.');
   collapse[q+1]!.real[g*N+start+e]=Math.sqrt(data.gammaHz*1e-6)*amplitude*(frequencyHz/data.frequencyHz)**1.5;
  }
 }
 const result={systems,collapse};
 if(bareCache.size>=16)bareCache.delete(bareCache.keys().next().value!);
 bareCache.set(magnitude,result);
 return result;
}
/** Laser phases, built from their carrier provenance BEFORE multiplying by
 * TAU. A minimum-distance spanning tree rooted at the reference keeps a small
 * true beat between two nearby carriers as its own small axis, even when both
 * lie far from the reference. Equal carriers share a phase coordinate; no
 * tolerance, rational-frequency search, or independently rounded drive omega
 * is used. laserIndices[l] . frequenciesMHz = nu_l - nu_reference. */
function laserPhaseCoordinates(lasers:readonly Laser[]):{frequenciesMHz:number[];laserIndices:number[][]}{
 const frequenciesMHz:number[]=[],laserIndices:number[][]=Array.from({length:lasers.length},()=>[]);
 if(lasers.length===0)return {frequenciesMHz,laserIndices};
 const carriers=lasers.map(captureLaserFrequencyAnchor);
 const connected=new Set([0]);
 while(connected.size<lasers.length){
  let next:{child:number;parent:number;difference:number}|undefined;
  for(let child=0;child<lasers.length;child++)if(!connected.has(child))for(const parent of connected){
   const a=carriers[child]!,b=carriers[parent]!;
   const difference=accurateSum([a.offsetMHz,-b.offsetMHz,a.line===b.line?0:(RB87[a.line].frequencyHz-RB87[b.line].frequencyHz)/1e6]);
   if(!Number.isFinite(difference))throw new Error('激光相位坐标包含非有限拍频');
   if(!next||Math.abs(difference)<Math.abs(next.difference))next={child,parent,difference};
  }
  if(!next)throw new Error('无法构造激光载频的相位坐标');
  if(next.difference!==0){
   if(!Number.isFinite(TAU*Math.abs(next.difference)))throw new Error('非零激光拍频超出可表示的频率范围');
   frequenciesMHz.push(Math.abs(next.difference));for(const index of laserIndices)index.push(0);
   laserIndices[next.child]=laserIndices[next.parent]!.slice();
   laserIndices[next.child]![frequenciesMHz.length-1]=Math.sign(next.difference);
  }else laserIndices[next.child]=laserIndices[next.parent]!.slice();
  connected.add(next.child);
 }
 return {frequenciesMHz,laserIndices};
}
/** U† A U, with columns U being the model eigenstates in the bare-B basis. */
const scaled=(a:MasterMatrix,factor:number):MasterMatrix=>({real:a.real.map(x=>x*factor),imag:a.imag.map(x=>x*factor)});
function transformOperator(a:MasterMatrix,u:MasterMatrix):MasterMatrix {
 const tmp=matrix(),out=matrix();
 for(let i=0;i<N;i++)for(let k=0;k<N;k++){const ar=a.real[i*N+k]!,ai=a.imag[i*N+k]!;if(ar===0&&ai===0)continue;for(let j=0;j<N;j++){const br=u.real[k*N+j]!,bi=u.imag[k*N+j]!;tmp.real[i*N+j]+=ar*br-ai*bi;tmp.imag[i*N+j]+=ar*bi+ai*br;}}
 for(let i=0;i<N;i++)for(let k=0;k<N;k++){const ar=u.real[k*N+i]!,ai=-u.imag[k*N+i]!;if(ar===0&&ai===0)continue;for(let j=0;j<N;j++){const br=tmp.real[k*N+j]!,bi=tmp.imag[k*N+j]!;out.real[i*N+j]+=ar*br-ai*bi;out.imag[i*N+j]+=ar*bi+ai*br;}}return out;
}
/** The diagonal of U† A U times `factor` (a Hermitian A: real): `transformOperator`'s own sums for those entries, in
 * its order, the others not made. */
function diagonalIn(a:MasterMatrix,u:MasterMatrix,factor:number):number[] {
 const real=new Float64Array(N*N),imag=new Float64Array(N*N),out=new Float64Array(N);
 for(let i=0;i<N;i++)for(let k=0;k<N;k++){const ar=a.real[i*N+k]!,ai=a.imag[i*N+k]!;if(ar===0&&ai===0)continue;for(let j=0;j<N;j++){const br=u.real[k*N+j]!,bi=u.imag[k*N+j]!;real[i*N+j]+=ar*br-ai*bi;imag[i*N+j]+=ar*bi+ai*br;}}
 for(let i=0;i<N;i++)for(let k=0;k<N;k++){const ar=u.real[k*N+i]!,ai=-u.imag[k*N+i]!;if(ar===0&&ai===0)continue;out[i]+=ar*real[k*N+i]!-ai*imag[k*N+i]!;}
 return Array.from(out,x=>factor*x);
}
const fieldAmplitude=(l:Laser)=>Math.sqrt(2*laserIntensityMWcm2(l)*10/(EPS*C));
/** Largest Rabi/(|detuning| + linewidth) over a laser's allowed D-line
 * couplings. The optical reference is the laser with the largest value of
 * the light other than a motion solve's tweezer (buildFullMasterModel): the
 * frame is an exact change of coordinates, so this only decides which
 * coupling is static (best conditioned), by magnitude. */
function mixing(l:Laser,bare:BareFieldModel,pol:readonly ComplexAmplitude[]):number {
 const E=fieldAmplitude(l);let best=0;
 for(const line of ['D1','D2'] as const){const sys=bare.systems[line],width=RB87[line].gammaHz/(TAU*1e6),carrier=laserCarrierOffsetMHz(l,line);
  for(let e=0;e<sys.excited.length;e++)for(let g=0;g<8;g++){const q=sys.excited[e]!.m-sys.ground[g]!.m;if(q< -1||q>1)continue;
   const rabi=Math.abs(sys.dipoles[e*8+g]!)*RB87.D2.dipole*E/H_PLANCK/1e6*Math.hypot(pol[q+1]!.re,pol[q+1]!.im);
   best=Math.max(best,rabi/(Math.abs(carrier-(sys.excited[e]!.energyMHz-sys.ground[g]!.energyMHz))+width));
  }}
 return best;
}
/** Diagonal initial populations in the model basis (see InitialStateSpec). */
export function initialPopulations(spec:InitialStateSpec,states:Level[]):number[] {
 let weights:number[];
 if(spec.kind==='state'){const index=states.findIndex(s=>s.id===spec.id);if(index<0)throw new Error('动力学初态必须是真实原子态');weights=states.map((_,i)=>+(i===index));}
 else if(spec.kind==='unpolarized')weights=states.map(s=>+(s.manifold==='ground'&&(spec.manifold==='ground'||s.F===(spec.manifold==='F1'?1:2))));
 else if(spec.kind==='thermal'){
  const T=spec.temperatureK;if(!Number.isFinite(T)||!(T>0))throw new Error('热平衡初态需要有限的正温度');
  const lowest=Math.min(...states.filter(s=>s.manifold==='ground').map(s=>s.energyMHz));
  weights=states.map(s=>s.manifold==='ground'?Math.exp(-MHZ_KELVIN*(s.energyMHz-lowest)/T):0);
 }else{
  const ids=new Set(states.map(s=>s.id));
  if(Object.entries(spec.weights).some(([id,w])=>!ids.has(id)||!Number.isFinite(w)||w<0))throw new Error('初态权重必须是真实原子态上的非负有限数');
  weights=states.map(s=>spec.weights[s.id]??0);
 }
 const total=accurateSum(weights);if(!(total>0)||!Number.isFinite(total))throw new Error('初态权重之和必须为正');
 return weights.map(w=>w/total);
}
/** The lowering dipole's Cartesian component along the lab unit vector n: n·D = Σ_q (n·e_q) C_q,
 * with C_q its spherical components on the quantization axis (bareFieldModel) and e_q the
 * spherical basis there. A laser's amplitudes are ε_q = e_q*·ε in the same basis (physics.ts
 * polarization), so the emission and the drives share one convention. */
function cartesianEmission(n:Vec3,frame:Frame,spherical:readonly MasterMatrix[]):MasterMatrix {
 const [x,y,z]=rotate(invert(frame),n),half=Math.SQRT1_2,weights=[{re:x*half,im:-y*half},{re:z,im:0},{re:-x*half,im:-y*half}],out=matrix();
 spherical.forEach((c,q)=>{const w=weights[q]!;for(let k=0;k<N*N;k++){out.real[k]+=w.re*c.real[k]!-w.im*c.imag[k]!;out.imag[k]+=w.re*c.imag[k]!+w.im*c.real[k]!;}});
 return out;
}

/** The model carries the motion block (MotionModel) with or without motion, the scene's tweezer its trap: the atom
 * moves in it or is held at its focus. Without one -- its section off, or its beam dark -- the scene is refused
 * here, saying why (tweezer.ts tweezerRefusal). */
export function buildFullMasterModel(scene:Scene,settings?:Partial<DynamicsSettings>,motion?:MotionRequest){
 const refusal=tweezerRefusal(scene);if(refusal)throw new Error(refusal);
 nextModelForms();
 // One basis for H0, C, the initial density and the returned populations:
 // eigenstates of the static H0 (B field + second-order shifts from states
 // outside the model and the Rb+ core). No D-line dressing: those couplings
 // are explicit below, so nothing is counted twice.
 const background=staticModelBackground(scene),a=background.analysis,states=background.levels;
 const bare=bareFieldModel(a.fieldMagnitudeG),u=matrix();states.forEach((s,j)=>{for(let i=0;i<N;i++){u.real[i*N+j]=s.backgroundState?.real[i]??(i===j?1:0);u.imag[i*N+j]=s.backgroundState?.imag[i]??0;}});
 const enabled=drivingLasers(scene);
 // The optical reference -- the excited states' frame and the carrier axis -- is the beam of the largest mixing among
 // the light other than the tweezer. The tweezer is the beam the motion block names its trap (`trapBeamId`,
 // the scene's tweezer, tweezer.ts): the motion engine's trap light is that one beam (rust-solver/motion
 // request.rs). As the reference beside other light it would be the beats' root, its index zero on every axis, and the
 // engine could not tell its beats with that light (scene.rs `tweezer_axis`: refused). A tweezer alone is its own
 // reference, the carrier its frequency, with no beat to tell (R1_TWEEZER).
 const trap=tweezerOf(scene)!,others=enabled.filter(l=>l!==trap),candidates=others.length?others:enabled;
 let reference:Laser|undefined,best=-1;for(const l of candidates){const value=mixing(l,bare,a.polarizations[l.id]!.amplitudes);if(value>best){best=value;reference=l;}}
 const lasers=reference?[reference,...enabled.filter(l=>l!==reference)]:[];
 // Frequency axes: the tree of laser beats, then the reference optical
 // carrier itself. In the frame rotating at nu_ref a laser's co-rotating
 // coupling has charge -(nu_l - nu_ref) and its counter-rotating coupling
 // charge +(nu_l + nu_ref) = 2 nu_ref + (nu_l - nu_ref): both are integer
 // combinations of the declared axes, with no rounding of a 768 THz phase.
 const tree=laserPhaseCoordinates(lasers),carrierMHz=reference?laserFrequencyMHz(reference):undefined;
 const frequenciesMHz=carrierMHz===undefined?tree.frequenciesMHz:[...tree.frequenciesMHz,carrierMHz];
 const beatIndex=(l:number)=>carrierMHz===undefined?tree.laserIndices[l]!:[...tree.laserIndices[l]!,0];
 const offsets={ground:0,D1:reference?laserCarrierOffsetMHz(reference,'D1'):(RB87.D2.frequencyHz-RB87.D1.frequencyHz)/1e6,D2:reference?laserCarrierOffsetMHz(reference,'D2'):0};
 const opticalFrameMHz=RB87.D2.frequencyHz/1e6+offsets.D2;
 const h=matrix(),groundReference=states.find(s=>s.id==='ground-2-0')!.energyMHz;
 states.forEach((s,i)=>h.real[i*N+i]=TAU*(s.energyMHz-groundReference-(s.manifold==='ground'?0:offsets[s.manifold])));
 // H0 in the frame without any beam: the beams' couplings at the atom are the motion block's, beam by beam.
 const couplings:{laser:Laser;beat:number[];A:MasterMatrix;R:MasterMatrix;field:MotionModelBeam['electricField']}[]=[];
 for(const [laserIndex,l] of lasers.entries()){
  const pol=a.polarizations[l.id]!.amplitudes,phase=sinCosDegrees(l.phaseDeg??0),E=fieldAmplitude(l);
  // E(t) = (E/2)[eps e^{i phi} e^{-i w t} + c.c.]. The e^{+i w t} part drives
  // Delta m = q through (eps^*)_q = (-1)^q conj(eps_{-q}).
  const co=pol.map(p=>({re:p.re*phase.cos-p.im*phase.sin,im:p.re*phase.sin+p.im*phase.cos})),counter=[0,1,2].map(k=>{const r=co[2-k]!;return k===1?{re:r.re,im:-r.im}:{re:-r.re,im:r.im};});
  const absorption=(field:{re:number;im:number}[])=>{const out=matrix();
   for(const line of ['D1','D2'] as const){const sys=bare.systems[line],start=line==='D1'?8:16;for(let e=0;e<sys.excited.length;e++)for(let g=0;g<8;g++){const q=sys.excited[e]!.m-sys.ground[g]!.m;if(q< -1||q>1)continue;const p=field[q+1]!,v=-.5*sys.dipoles[e*8+g]!*RB87.D2.dipole*E/HBAR*1e-6;out.real[(start+e)*N+g]=v*p.re;out.imag[(start+e)*N+g]=v*p.im;}}
   return transformOperator(out,u);};
  const A=absorption(co),R=absorption(counter),beat=beatIndex(laserIndex);
  couplings.push({laser:l,beat,A,R,field:co.map(p=>({re:E*p.re,im:E*p.im})) as MotionModelBeam['electricField']});
 }
 // Spontaneous emission in the model basis. In this frame every excited
 // state rotates at the same carrier and no ground state rotates, so each
 // operator, cross-F terms included, is static.
 const spherical=bare.collapse.map(c=>transformOperator(c,u));
 const frameFrequenciesMHz=states.map(s=>s.manifold==='ground'?0:opticalFrameMHz);
 // The request's initial state when it names one, else the scene's.
 const initialState=resolveInitialState(settings?.initialState||settings?.initialStateId!==undefined?{initialStateId:settings.initialStateId??scene.dynamics.initialStateId,initialState:settings.initialState}:scene.dynamics),populations=initialPopulations(initialState,states);
 const initialReal=zeros();populations.forEach((p,i)=>initialReal[i*N+i]=p);
 return {modelSchema:FULL_MODEL_SCHEMA,dimension:32,states,
 // Full initial density, diagonal in the model basis.
 initialReal,initialImag:zeros(),initialPopulations:populations,initialState,
 // The frequency axes in MHz: the beat tree, then the reference carrier. A beam's `frequencyIndex` counts on them.
 frequencyCoordinates:{frequenciesMHz},
 motion:{...(motion?{axis:'3d' as const,temperatureUK:motion.temperatureUK}:{}),trapBeamId:trap.id,massKg:RB87.massKg,fieldVectorG:a.fieldVector,hamiltonian:h,frameFrequenciesMHz,
  beams:couplings.map(({laser,beat,A,R,field})=>{const k=directionVector(scene.fields,laser.direction);return {id:laser.id,name:laser.name,
   direction:MOTION_FRAME.map(n=>n[0]*k[0]+n[1]*k[1]+n[2]*k[2]) as Vec3,waveNumberPerUm:TAU*laserFrequencyMHz(laser)/C,
   ...(laser.intensityMode==='intensity'?{}:{waistUm:laserWaistUm(laser)}),intensityMWcm2:laserIntensityMWcm2(laser),frequencyIndex:beat,coupling:A,counterCoupling:R,
   outsideShift:scaled(transformOperator(laserModelCorrection(scene,laser),u),TAU),electricField:field};}),
  outsideForms:couplings.filter((c,i)=>couplings.findIndex(x=>x.beat.join()===c.beat.join())===i).map(({laser,beat})=>{const form=outsideFieldForm(a,laser);return {frequencyIndex:beat,matrices:form.matrices.map(m=>scaled(transformOperator(m,u),TAU)),
   transitions:form.transitions.map(t=>({name:t.name,mixing:t.matrices.map(m=>diagonalIn(m,u,1)),shift:t.shift.map(m=>diagonalIn(m,u,TAU))}))};}),
  emission:MOTION_FRAME.map(n=>cartesianEmission(n,composeMagneticField(scene.fields).frame,spherical)) as MotionModel['emission']} satisfies MotionModel};
}
