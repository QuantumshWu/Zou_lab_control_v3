// What a built model (full-master-model.ts) says of the atom's light, read from its motion block for the tests: every
// beam's couplings at the atom, H0 and the emission.
export const N=32;
/** The beam `id` of the model's motion block. */
export const beamOf=(model,id)=>{const beam=model.motion.beams.find(b=>b.id===id);if(!beam)throw Error(`no beam ${id}`);return beam;};
/** The beams other than the tweezer. */
export const lightOf=model=>model.motion.beams.filter(b=>b.id!==model.motion.trapBeamId);
/** The operators the solver takes from the model: H0, each beam's co- and counter-rotating coupling with its frequency
 * index, and the emission. Two scenes of one physics give the same. */
export const operators=model=>({hamiltonian:model.motion.hamiltonian,emission:model.motion.emission,frequenciesMHz:model.frequencyCoordinates.frequenciesMHz,
  beams:model.motion.beams.map(b=>({id:b.id,frequencyIndex:b.frequencyIndex,coupling:b.coupling,counterCoupling:b.counterCoupling}))});
/** The index of the initial state: the largest initial population. */
export const initialIndex=model=>{const p=Array.from({length:N},(_,i)=>model.initialReal[i*N+i]);return p.indexOf(Math.max(...p));};
/** The states the co-rotating couplings of `beams` (default: the light other than the tweezer) reach from the initial
 * state, exact zeros apart. */
export function connected(model,beams=lightOf(model)){
  const linked=(i,j)=>beams.some(b=>{const a=b.coupling;return a.real[i*N+j]!==0||a.imag[i*N+j]!==0||a.real[j*N+i]!==0||a.imag[j*N+i]!==0;});
  const found=new Set([initialIndex(model)]);
  for(let previous=-1;previous!==found.size;){previous=found.size;for(const i of found)for(let j=0;j<N;j++)if(linked(i,j))found.add(j);}
  return [...found].sort((a,b)=>a-b);
}
/** The largest |entry| of a matrix. */
export const scaleOf=m=>Math.max(...m.real.map((v,k)=>Math.hypot(v,m.imag[k])));
