import type {ComplexAmplitude,Scene,DynamicsSettings,Laser,Level,InitialStateSpec,Vec3} from './types.js';
import {resolveInitialState} from './types.js';
import {laserModelCorrection,outsideFieldForm,staticModelBackground} from './spectroscopy.js';
import {atomicSystem,composeMagneticField,drivingLasers,laserIntensityMWcm2,laserCarrierOffsetMHz,laserFrequencyMHz,captureLaserFrequencyAnchor,RB87,sinCosDegrees,accurateSum} from './physics.js';
import {directionVector,invert,rotate,type Frame} from './direction.js';
import {MOTION_FRAME,type MotionRequest} from './motion.js';
import {tweezerOf,tweezerRefusal} from './tweezer.js';
import {laserWaistUm} from './laser-intensity.js';
import {withUnit} from './format.js';
import {FULL_MODEL_SCHEMA} from './solver-protocol.js';
import {SEMICLASSICAL_REGIME} from './solver-types.js';

/** The rb87-full/2 model sent to the Rust worker: 32 states, complex row-major
 * matrices, H in rad/us, collapse amplitudes in 1/sqrt(us), and
 * H(t) = H0 + sum [cos(omega t) Hcos + sin(omega t) Hsin] with omega in rad/us.
 *
 * Physics: every enabled laser of nonzero intensity drives every allowed D1
 * and D2 dipole, co- AND counter-rotating, whatever its detuning. The frame
 * is one optical rotating frame (excited states at the reference carrier,
 * ground states unrotated), in which spontaneous emission is static: one
 * collapse operator per photon polarization across both D lines and both
 * ground F. Static in H0: the magnetic field, and every laser's second-order
 * shift through the states outside the 32-state model and its Rb+ core
 * polarizability (spectroscopy.ts staticModelBackground). */
export interface MasterMatrix {real:number[];imag:number[]}
interface MasterDrive {omega:number;cos:MasterMatrix;sin:MasterMatrix;laserIds:string[]}
/** The motion block of the model (ui-design.md §6.20), sent with a solve that has motion: a single
 * atom in the tweezer moving in 3D (`axis` "3d"), the tweezer the beam `trapBeamId` (tweezer.ts:
 * the laser the operator designates; its focus is the atom's place). Its frame is the lab's x, y, z
 * (motion.ts MOTION_FRAME). It keeps the beams apart: two counter-propagating beams of one frequency,
 * one drive in `drives`, are two beams here, each with its own amplitude at the atom's position.
 * - `hamiltonian`: H0 in the frame (rad/us) without any beam: the field and the beams' static
 *   shifts at the atom. The model's hReal/hImag holds besides the static couplings of the beams at
 *   the frame's carrier, taken at the atom; a moving atom has them from `beams`.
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
 * - `axis` ("3d"), `trapBeamId` (the tweezer among `beams`), `temperatureUK` (the initial motion,
 *   thermal along each axis), `massKg` and the lab field `fieldVectorG` (G). */
export interface MotionModel {
  axis?:'3d';trapBeamId?:string;temperatureUK?:number;massKg:number;fieldVectorG:Vec3;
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
/** The diagonal of U† A U times `factor` (a Hermitian A: real). */
const diagonalIn=(a:MasterMatrix,u:MasterMatrix,factor:number):number[]=>{const x=transformOperator(a,u);return Array.from({length:N},(_,k)=>factor*x.real[k*N+k]!);};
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
function motionText(motion:MotionRequest,tweezer:Laser):string[] {
 const temperature=withUnit(motion.temperatureUK,'μK',{digits:6});
 return [`3D 运动（半经典）：光镊「${tweezer.name}」中的单个原子在三维中运动，初态为上述内态，运动为温度 ${temperature} 下初态势阱中束缚原子的降低的等温分布（阱深比 k_B T 大得多时即热分布）；各轴温度 T = m·Var(v)/k_B，取该轴一个阱周期内的平均。`,
  '光束分开保留（同频的对射光不合并）：每束光是完整的三维光束——按功率与束腰或按数值孔径给出强度的光是焦点在原子处的高斯光束，按局域强度给出的光是平面波；光镊是操作者指定的那一束，与它同频的各束光（反射光、同一激光的交叉光束）一起构成光阱。',
  '光学驱动：每束光的 D1、D2 全部允许电偶极耦合都在模型里；同向旋转项按各自的失谐取三级之一（按裸能级绝热消去、按原子所在处的能级绝热消去、显式跟踪），反向旋转项按裸能级二阶绝热消去（给出光移与散射），二者的交叉项以两倍光频拍动，不在模型里。',
  '返回各态的瞬时布居——原子仍在光阱中且处在该态的概率（绝热消去后的读出，加上被消去的激发态布居；不含光频微运动）——与丢失的概率，二者之和为 1；能级图的长期布居 p̄(T) 是原子静止于焦点时内态的长期布居，不是运动的结果。',
  `半经典方法：原子的质心是经典质点（位置、动量），内态按量子跳跃演化；每个光学驱动按它的失谐或者绝热消去激发态，或者显式跟踪激发态。自发辐射的反冲按偶极辐射的方向图抽样，一次跳跃同时带走所吸收的光的平均动量（至多一个光子的 ħk），其余的散射力与动量扩散在每一步里加上；跳跃之间的力是内态上的平均力。点粒子带不了内态与动量之间的关联：亚多普勒冷却（偏振梯度冷却）算出的温度偏低，这是模型的限制，不计入误差预算。点粒子也没有零点运动：各轴 k_B T 不小于 ${SEMICLASSICAL_REGIME}ħω 是方法的验证范围，更冷时仅供参考。`];
}
function initialText(spec:InitialStateSpec):string {
 if(spec.kind==='state')return `初态：模型基中的单一本征态 ${spec.id}。`;
 if(spec.kind==='unpolarized')return spec.manifold==='ground'?'初态：8 个基态等权混合（非极化）。':`初态：F=${spec.manifold==='F1'?1:2} 的基态等权混合（非极化）。`;
 if(spec.kind==='thermal')return `初态：静态 H0 的 8 个基态本征能量上的 Boltzmann 分布，T = ${spec.temperatureK} K。`;
 return '初态：按给定权重（归一化）在模型基中的对角混合。';
}

/** `motion`: the model of a solve with motion carries its block (MotionModel), the designated tweezer
 * its trap; without one -- or with one off, dark or a plane wave -- it is refused here, saying why
 * (tweezer.ts tweezerRefusal). */
export function buildFullMasterModel(scene:Scene,settings?:Partial<DynamicsSettings>,motion?:MotionRequest){
 const refusal=motion?tweezerRefusal(scene):'';if(refusal)throw new Error(refusal);
 // One basis for H0, C, the initial density and the returned populations:
 // eigenstates of the static H0 (B field + second-order shifts from states
 // outside the model and the Rb+ core). No D-line dressing: those couplings
 // are explicit below, so nothing is counted twice.
 const background=staticModelBackground(scene),a=background.analysis,states=background.levels;
 const bare=bareFieldModel(a.fieldMagnitudeG),u=matrix();states.forEach((s,j)=>{for(let i=0;i<N;i++){u.real[i*N+j]=s.backgroundState?.real[i]??(i===j?1:0);u.imag[i*N+j]=s.backgroundState?.imag[i]??0;}});
 const enabled=drivingLasers(scene);
 // The optical reference -- the excited states' frame and the carrier axis -- is the beam of the largest mixing among
 // the light other than the tweezer. With motion the tweezer is the beam the motion block names its trap (`trapBeamId`,
 // the laser the operator designates, tweezer.ts): the motion engine's trap light is that one beam (rust-solver/motion
 // request.rs). As the reference beside other light it would be the beats' root, its index zero on every axis, and the
 // engine could not tell its beats with that light (scene.rs `tweezer_axis`: refused). A tweezer alone is its own
 // reference, the carrier its frequency, with no beat to tell (R1_TWEEZER). Without motion no beam is a trap: every
 // driving laser is a candidate.
 // Without motion the same block is sent (the atom held at the focus), its trap the designated tweezer where it shines.
 const designated=tweezerOf(scene),trap=designated&&enabled.includes(designated)?designated:undefined,others=enabled.filter(l=>l!==trap),candidates=others.length?others:enabled;
 let reference:Laser|undefined,best=-1;for(const l of candidates){const value=mixing(l,bare,a.polarizations[l.id]!.amplitudes);if(value>best){best=value;reference=l;}}
 const lasers=reference?[reference,...enabled.filter(l=>l!==reference)]:[];
 // Frequency axes: the tree of laser beats, then the reference optical
 // carrier itself. In the frame rotating at nu_ref a laser's co-rotating
 // coupling has charge -(nu_l - nu_ref) and its counter-rotating coupling
 // charge +(nu_l + nu_ref) = 2 nu_ref + (nu_l - nu_ref): both are integer
 // combinations of the declared axes, with no rounding of a 768 THz phase.
 const tree=laserPhaseCoordinates(lasers),carrierMHz=reference?laserFrequencyMHz(reference):undefined;
 const frequenciesMHz=carrierMHz===undefined?tree.frequenciesMHz:[...tree.frequenciesMHz,carrierMHz],frequencies=frequenciesMHz.map(f=>TAU*f),axes=frequenciesMHz.length;
 const beatIndex=(l:number)=>carrierMHz===undefined?tree.laserIndices[l]!:[...tree.laserIndices[l]!,0];
 const offsets={ground:0,D1:reference?laserCarrierOffsetMHz(reference,'D1'):(RB87.D2.frequencyHz-RB87.D1.frequencyHz)/1e6,D2:reference?laserCarrierOffsetMHz(reference,'D2'):0};
 const opticalFrameMHz=RB87.D2.frequencyHz/1e6+offsets.D2;
 const h=matrix(),groundReference=states.find(s=>s.id==='ground-2-0')!.energyMHz;
 states.forEach((s,i)=>h.real[i*N+i]=TAU*(s.energyMHz-groundReference-(s.manifold==='ground'?0:offsets[s.manifold])));
 // H0 before the static couplings of the beams at the reference carrier join it: a moving atom has those per beam.
 const staticHamiltonian={real:h.real.slice(),imag:h.imag.slice()},couplings:{laser:Laser;beat:number[];A:MasterMatrix;R:MasterMatrix;field:MotionModelBeam['electricField']}[]=[];
 const drives:MasterDrive[]=[],driveIndices:number[][]=[],driveByKey=new Map<string,MasterDrive>(),terms=new Map<number[],Map<number,number[]>>();
 const put=(m:number[],i:number,v:number)=>{let entries=terms.get(m);if(!entries){entries=new Map();terms.set(m,entries);}let values=entries.get(i);if(!values){values=[];entries.set(i,values);}values.push(v);};
 /** Adds X e^{+i q.omega t} + h.c. with X_ij = value. */
 const harmonic=(index:number[],i:number,j:number,re:number,im:number,laserId:string)=>{
  if(re===0&&im===0)return;
  let q=index;
  if(q.some(value=>value!==0)){
   const value=accurateSum(q.map((n,k)=>n*frequenciesMHz[k]!));
   if(!Number.isFinite(value)||value===0)throw new Error('非零激光相位组合无法表示为非零频率；未将其合并为静态项');
   if(value<0){q=q.map(n=>n===0?0:-n);[i,j]=[j,i];im=-im;}
  }else{put(h.real,i*N+j,re);put(h.imag,i*N+j,im);put(h.real,j*N+i,re);put(h.imag,j*N+i,-im);return;}
  const key=q.join(',');let drive=driveByKey.get(key);
  if(!drive){drive={omega:accurateSum(q.map((n,k)=>n*frequencies[k]!)),cos:matrix(),sin:matrix(),laserIds:[]};drives.push(drive);driveIndices.push(q);driveByKey.set(key,drive);}
  if(!drive.laserIds.includes(laserId))drive.laserIds.push(laserId);
  // cos: X + X^dagger; sin: i (X - X^dagger).
  put(drive.cos.real,i*N+j,re);put(drive.cos.imag,i*N+j,im);put(drive.cos.real,j*N+i,re);put(drive.cos.imag,j*N+i,-im);
  put(drive.sin.real,i*N+j,-im);put(drive.sin.imag,i*N+j,re);put(drive.sin.real,j*N+i,-im);put(drive.sin.imag,j*N+i,-re);
 };
 for(const [laserIndex,l] of lasers.entries()){
  const pol=a.polarizations[l.id]!.amplitudes,phase=sinCosDegrees(l.phaseDeg??0),E=fieldAmplitude(l);
  // E(t) = (E/2)[eps e^{i phi} e^{-i w t} + c.c.]. The e^{+i w t} part drives
  // Delta m = q through (eps^*)_q = (-1)^q conj(eps_{-q}).
  const co=pol.map(p=>({re:p.re*phase.cos-p.im*phase.sin,im:p.re*phase.sin+p.im*phase.cos})),counter=[0,1,2].map(k=>{const r=co[2-k]!;return k===1?{re:r.re,im:-r.im}:{re:-r.re,im:r.im};});
  const absorption=(field:{re:number;im:number}[])=>{const out=matrix();
   for(const line of ['D1','D2'] as const){const sys=bare.systems[line],start=line==='D1'?8:16;for(let e=0;e<sys.excited.length;e++)for(let g=0;g<8;g++){const q=sys.excited[e]!.m-sys.ground[g]!.m;if(q< -1||q>1)continue;const p=field[q+1]!,v=-.5*sys.dipoles[e*8+g]!*RB87.D2.dipole*E/HBAR*1e-6;out.real[(start+e)*N+g]=v*p.re;out.imag[(start+e)*N+g]=v*p.im;}}
   return transformOperator(out,u);};
  const A=absorption(co),R=absorption(counter),beat=beatIndex(laserIndex),coIndex=beat.map(n=>n===0?0:-n),counterIndex=beat.map((n,k)=>k===axes-1?n+2:n);
  couplings.push({laser:l,beat,A,R,field:co.map(p=>({re:E*p.re,im:E*p.im})) as MotionModelBeam['electricField']});
  for(let e=8;e<N;e++)for(let g=0;g<8;g++){const k=e*N+g;harmonic(coIndex,e,g,A.real[k]!,A.imag[k]!,l.id);harmonic(counterIndex,e,g,R.real[k]!,R.imag[k]!,l.id);}
 }
 for(const [m,entries]of terms)for(const [i,v]of entries)m[i]=accurateSum([m[i]!,...v]);
 // Coherent beams of one carrier can cancel exactly (e.g. opposite phases).
 // Such a harmonic is identically zero and is not sent.
 const live=drives.map(d=>[d.cos,d.sin].some(x=>x.real.some(v=>v!==0)||x.imag.some(v=>v!==0)));
 const sentDrives=drives.filter((_,j)=>live[j]),sentIndices=driveIndices.filter((_,j)=>live[j]);
 // Spontaneous emission in the model basis. In this frame every excited
 // state rotates at the same carrier and no ground state rotates, so each
 // operator, cross-F terms included, is static.
 const spherical=bare.collapse.map(c=>transformOperator(c,u)),collapse=spherical.filter(c=>c.real.some(v=>v!==0)||c.imag.some(v=>v!==0));
 const frameFrequenciesMHz=states.map(s=>s.manifold==='ground'?0:opticalFrameMHz);
 // The request's initial state when it names one, else the scene's.
 const initialState=resolveInitialState(settings?.initialState||settings?.initialStateId!==undefined?{initialStateId:settings.initialStateId??scene.dynamics.initialStateId,initialState:settings.initialState}:scene.dynamics),populations=initialPopulations(initialState,states);
 const initialReal=zeros();populations.forEach((p,i)=>initialReal[i*N+i]=p);
 const initialIndex=populations.indexOf(Math.max(...populations));
 return {modelSchema:FULL_MODEL_SCHEMA,dimension:32,states,hReal:h.real,hImag:h.imag,collapse,
 // Full initial density, diagonal in the model basis; initialIndex is its
 // largest population (the solver's coordinate anchor).
 initialIndex,initialReal,initialImag:zeros(),initialPopulations:populations,initialState,drives:sentDrives,
 // MHz coordinates are authoritative carrier differences and the reference
 // carrier. Angular values are redundant representations; multiplication by
 // TAU must not decide whether an integer relation exists between them.
 frequencyCoordinates:{frequenciesMHz,frequencies,driveIndices:sentIndices,frameIndices:states.map(()=>Array(axes).fill(0)),frameSectors:states.map(s=>s.manifold==='ground'?0:1)},
 fieldVector:a.fieldVector,fieldMagnitudeG:a.fieldMagnitudeG,laserCount:lasers.length,referenceLaserId:reference?.id,carrierMHz,
 frameFrequenciesMHz,staticMixingRatio:background.maximumMixingRatio,
 motion:{...(motion?{axis:'3d' as const,temperatureUK:motion.temperatureUK}:{}),...(trap?{trapBeamId:trap.id}:{}),massKg:RB87.massKg,fieldVectorG:a.fieldVector,hamiltonian:staticHamiltonian,frameFrequenciesMHz,
  beams:couplings.map(({laser,beat,A,R,field})=>{const k=directionVector(scene.fields,laser.direction);return {id:laser.id,name:laser.name,
   direction:MOTION_FRAME.map(n=>n[0]*k[0]+n[1]*k[1]+n[2]*k[2]) as Vec3,waveNumberPerUm:TAU*laserFrequencyMHz(laser)/C,
   ...(laser.intensityMode==='intensity'?{}:{waistUm:laserWaistUm(laser)}),intensityMWcm2:laserIntensityMWcm2(laser),frequencyIndex:beat,coupling:A,counterCoupling:R,
   outsideShift:scaled(transformOperator(laserModelCorrection(scene,laser),u),TAU),electricField:field};}),
  outsideForms:couplings.filter((c,i)=>couplings.findIndex(x=>x.beat.join()===c.beat.join())===i).map(({laser,beat})=>{const form=outsideFieldForm(a,laser);return {frequencyIndex:beat,matrices:form.matrices.map(m=>scaled(transformOperator(m,u),TAU)),
   transitions:form.transitions.map(t=>({name:t.name,mixing:t.matrices.map(m=>diagonalIn(m,u,1)),shift:t.shift.map(m=>diagonalIn(m,u,TAU))}))};}),
  emission:MOTION_FRAME.map(n=>cartesianEmission(n,composeMagneticField(scene.fields).frame,spherical)) as MotionModel['emission']} satisfies MotionModel,
 // A motion solve is not the 32-state master equation: what is said of that equation's drives and returned populations is
 // said of the motion's own in motionText.
 assumptions:[
  ...(motion?[]:[`每束开启且强度非零的激光（${lasers.length} 束）都是 32 态主方程中的显式光学驱动：保留 D1、D2 全部允许电偶极耦合，旋转项与反旋转项都保留（不作 RWA），不按近/远失谐区分。`]),
  `统一光学旋转系：激发态以参考光${reference?`「${reference.name}」`:''}的载频旋转，基态不旋转；激光间拍频和反旋转项（频率 ω_L+ω_ref，参考载频是独立频率轴）都以精确整数相位坐标进入。`,
  '自发辐射：每个光子球分量 q 一个塌缩算符，同时包含 D1、D2 两条线和两个基态 F 通道（Born–Markov 形式，无 secular 近似，按跃迁频率保留 ω³ 因子）；远失谐 Raman 散射因此保留 D1/D2 干涉。',
  '32 态以外的能级（5S 的 6–9P；5P 的 6–10S、4–9D）和 Rb+ 芯极化（Arora & Sahoo 2012：α_c = 9.1 au，5S 另加 α_vc = −0.26 au）只作为二阶静态（van Vleck）光移进入 H0；耦合/失谐比超过 1% 或失谐不足 10 GHz 时它不再代表这些能级，界面写明超出模型范围，结果照常给出。不含这些能级的跨载频项和散射、更高价态尾项与连续谱（5P 的光电离：5P₃/₂ 低于 479.1 nm、5P₁/₂ 低于 473.7 nm 的光，同样写明）。',
  '基矢：H0 静态部分（磁场 + 上述 32 态外静态光移）的本征基，初态与返回布居都在此基中；态标签 F、mF 指与之重叠最大的磁场本征态。D 线光学缀饰不进入基矢，而由动力学显式给出。',
  initialText(initialState),
  ...(motion?motionText(motion,tweezerOf(scene)!):['返回瞬时布居（含反旋转项引起的光频微运动，幅度约 (Ω/ω)²）；长期布居 p̄(T) 是时刻 T 的相位平均，只平均掉这些快振荡，不是 0 到 T 的时间平均。']),
 ]};
}
