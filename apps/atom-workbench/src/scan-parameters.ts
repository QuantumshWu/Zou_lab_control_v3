// The numbers of a scene a scan can step (ui-design.md §6.25): each a knob with a port id, the symbol of the
// object that owns it as the scene list shows it (λ₁, B₁, ⊙), its own symbol, the units it is written in and
// where it stands. A knob is written through the setter its inspector row writes through, so a value the
// inspector would refuse is refused here with the same words. Away from its object's inspector a knob is named
// "object · quantity" (the user's, 2026-12-12), by symbols alone, never by the object's name: a plot's `name`
// ("λ₂ · P"; a frequency's typeset, as plots read their labels as mathtext: "λ₂ · $f - f_\mathrm{ref}$"), words by
// `owner` and `leaf` ("λ₂ · f − f_ref"). Its inspector, where the object is plain, says the quantity alone.
import type {Direction,Laser,Scene} from './types.js';
import {MAXIMUM_DURATION_US} from './types.js';
import {subscript} from './format.js';
import {DETUNING_UNITS,DETUNING_UNIT_MHZ,MAX_DETUNING_MHZ,frequencyValue,frequencyValueSymbol,setFrequencyValue} from './laser-frequency.js';
import {INTENSITY_MWCM2,INTENSITY_UNITS,POWER_MW,POWER_UNITS,WAIST_UM,WAIST_UNITS,intensityReading,powerReading,setLaserNumericalAperture,waistReading,
  writeLaserIntensity,writeLaserPower,writeLaserWaist} from './laser-intensity.js';
import {DURATION_UNITS,DURATION_US,durationReading,setDuration} from './duration.js';
import {TEMPERATURE_UK,TEMPERATURE_UNITS} from './temperature.js';
import {motionTemperatureReading,setMotionTemperature} from './motion.js';

/** One knob. `unit`: the unit it stands in now; `units`: every unit it may be written in, each with its decade
 * against `unit`; `lo`…`hi`: its range in `unit`; `read`: where it stands, in `unit`; `write`: a value in one of
 * `units`, refused with the reason when the knob cannot take it. */
export interface ScanParameter {
  port:string;owner:string;leaf:string;name:string;family:string;unit:string;units:(readonly [string,number])[];lo:number;hi:number;
  read():number;write(value:number,unit:string):void;
}
const WAVELENGTH_NM={nm:1,'μm':1e3} as const;
/** The units of one quantity as decades against `unit`. */
function ladder<U extends string>(units:readonly U[],size:Readonly<Record<U,number>>,unit:U):(readonly [string,number])[]{
  return units.map(u=>[u,Math.round(Math.log10(size[u]/size[unit]))] as const);
}

/** Every knob of the scene, in the scene list's order: the fields, the lasers (a reflection after its source), the
 * tweezer, then the run's own (its duration and, with motion, the initial temperature). */
export function scanParameters(scene:Scene):ScanParameter[]{
  const list:ScanParameter[]=[];
  const add=(port:string,owner:string,leaf:string,family:string,unit:string,units:(readonly [string,number])[],lo:number,hi:number,read:()=>number,write:(value:number,unit:string)=>void,
    name=owner?`${owner} · ${leaf}`:leaf):void=>{
    // Words name it as text does (a plot's mathtext name is no words).
    const words=name.includes('$')?`${owner} · ${leaf}`:name;
    list.push({port,owner,leaf,name,family,unit,units,lo,hi,read,write:(value,spelling)=>{
      const decade=units.find(([symbol])=>symbol===spelling)?.[1];
      if(decade===undefined)throw new Error(`${words} 不能写成 ${spelling||'无单位'}`);
      const own=value*10**decade;
      if(!Number.isFinite(own)||own<lo||own>hi)throw new Error(`${words} 应为 ${lo} 至 ${hi}${unit?` ${unit}`:''}`);
      write(value,spelling);
    }});
  };
  const fixed=(port:string,owner:string,leaf:string,family:string,unit:string,lo:number,hi:number,read:()=>number,set:(value:number)=>void,name?:string):void=>
    add(port,owner,leaf,family,unit,[[unit,0]],lo,hi,read,value=>set(value),name);
  const direction=(key:string,owner:string,object:{direction:Direction}):void=>{
    fixed(`${key}:offset-theta`,owner,'θ′','Angle','°',0,180,()=>object.direction.thetaDeg,v=>{object.direction={...object.direction,thetaDeg:v};});
    fixed(`${key}:offset-phi`,owner,'φ′','Angle','°',-180,180,()=>object.direction.phiDeg,v=>{object.direction={...object.direction,phiDeg:v};});
  };
  const beam=(l:Laser,owner:string):void=>{
    const key=`laser:${l.id}`,now=frequencyValue(l).unit;
    // Its name typeset as the inspector's label is (λ, f, f − f_ref), its words plain.
    const symbol=frequencyValueSymbol(l),name=`${owner} · ${symbol.tex}`;
    if(now==='nm'||now==='μm')add(`${key}:frequency-value`,owner,symbol.words,'Wavelength',now,ladder(['nm','μm'] as const,WAVELENGTH_NM,now),0,Number.MAX_VALUE,
      ()=>frequencyValue(l).value,(v,u)=>setFrequencyValue(scene,l,v,u as 'nm'|'μm'),name);
    else add(`${key}:frequency-value`,owner,symbol.words,'Frequency',now,ladder(DETUNING_UNITS,DETUNING_UNIT_MHZ,now),-MAX_DETUNING_MHZ/DETUNING_UNIT_MHZ[now],MAX_DETUNING_MHZ/DETUNING_UNIT_MHZ[now],
      ()=>frequencyValue(l).value,(v,u)=>setFrequencyValue(scene,l,v,u as typeof now),name);
    if(l.intensityMode!=='intensity')add(`${key}:power`,owner,'P','Power',l.powerUnit,ladder(POWER_UNITS,POWER_MW,l.powerUnit),0,Number.MAX_VALUE,
      ()=>powerReading(l).value,(v,u)=>writeLaserPower(l,v,u as typeof l.powerUnit));
    if(l.intensityMode==='power')add(`${key}:waist`,owner,'w₀','Length',l.waistUnit,ladder(WAIST_UNITS,WAIST_UM,l.waistUnit),0,Number.MAX_VALUE,
      ()=>waistReading(l).value,(v,u)=>writeLaserWaist(l,v,u as typeof l.waistUnit));
    if(l.intensityMode==='na')fixed(`${key}:numerical-aperture`,owner,'NA','','',0,1,()=>l.numericalAperture!,v=>setLaserNumericalAperture(l,v));
    if(l.intensityMode==='intensity')add(`${key}:intensity`,owner,'I','Intensity',l.intensityUnit,ladder(INTENSITY_UNITS,INTENSITY_MWCM2,l.intensityUnit),0,Number.MAX_VALUE,
      ()=>intensityReading(l).value,(v,u)=>writeLaserIntensity(l,v,u as typeof l.intensityUnit));
    direction(key,owner,l);
    fixed(`${key}:polarization`,owner,'ψ','Angle','°',-90,90,()=>l.polarizationAngleDeg,v=>{l.polarizationAngleDeg=v;});
    fixed(`${key}:ellipticity`,owner,'χ','Angle','°',-45,45,()=>l.ellipticityDeg,v=>{l.ellipticityDeg=v;});
    fixed(`${key}:laser-phase`,owner,'φ₀','Angle','°',-180,180,()=>l.phaseDeg??0,v=>{l.phaseDeg=v;});
  };
  scene.fields.forEach((f,i)=>{
    const owner=`B${subscript(i+1)}`,key=`field:${f.id}`;
    fixed(`${key}:magnitude`,owner,'|B|','Field','G',0,20,()=>f.magnitudeG,v=>{f.magnitudeG=v;},owner);
    direction(key,owner,f);
  });
  scene.lasers.filter(l=>!l.reflection).forEach((l,i)=>{
    const owner=`λ${subscript(i+1)}`;beam(l,owner);
    const mirrored=scene.lasers.find(other=>other.reflection?.of===l.id),mirror=mirrored?.reflection;
    if(mirrored&&mirror){
      const key=`laser:${mirrored.id}`,reflected=`${owner}↩`;
      fixed(`${key}:reflectivity`,reflected,'R','','%',0,100,()=>Number((mirror.reflectivity*100).toPrecision(12)),v=>{mirror.reflectivity=v/100;});
      fixed(`${key}:mirror-phase`,reflected,'φ','Angle','°',-180,180,()=>mirror.phaseDeg,v=>{mirror.phaseDeg=v;});
    }
  });
  beam(scene.tweezer.beam,'⊙');
  const d=scene.dynamics,time=d.durationUnit;
  add('dynamics:duration','','t','Time',time,ladder(DURATION_UNITS,DURATION_US,time),0,MAXIMUM_DURATION_US/DURATION_US[time],()=>durationReading(d).value,(v,u)=>setDuration(d,v,u as typeof time));
  if(d.motion.enabled){
    const unit=d.motion.temperatureUnit;
    add('motion:temperature','','T₀','Temperature',unit,ladder(TEMPERATURE_UNITS,TEMPERATURE_UK,unit),0,Number.MAX_VALUE,()=>motionTemperatureReading(d.motion).value,(v,u)=>setMotionTemperature(d.motion,v,u as typeof unit));
  }
  return list;
}
