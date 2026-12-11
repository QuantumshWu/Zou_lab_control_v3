// How a computed frequency is read (ui-design.md §1.4): in a unit and against a base ν_ref. A reading is a display:
// another unit or base converts it (the quantity stays); both are this reading position's display preference,
// never physics. `FrequencyReading` is the reading itself, for a greyed box (app.ts bindDerived);
// `FrequencyReadout` shows one as a v3 Readout with its unit picker and base beside it.
import {Readout} from '../../desktop/ui/src/fluent/readout.js';
import {TreeCombo,type TreeGroup} from '../../desktop/ui/src/fluent/tree_combo.js';
import {element} from '../../desktop/ui/src/fluent/dom.js';
import type {LightScene,Scene} from './types.js';
import {FREQUENCY_UNITS,TEMPERATURE_EQUIVALENT_UNITS,WAVELENGTH_UNITS,baseName,baseValue,difference,inUnit,isTemperatureEquivalentUnit,isWavelengthUnit,parseBase,readoutText,
  type FrequencyBase,type FrequencyUnit,type FrequencyValue} from './frequency-value.js';
import {naturalDetuningUnit} from './laser-frequency.js';

export type ReadoutPreference={unit?:FrequencyUnit;base?:string};
/** Where readout preferences are kept: the scene's display preferences (`store`), saved with it. */
export class ReadoutPreferences{
  constructor(private store:()=>Record<string,ReadoutPreference>,private saved:()=>void=()=>{}){}
  get(key:string):ReadoutPreference{return {...this.store()[key]};}
  set(key:string,pref:ReadoutPreference):void{const prefs=this.store();if(pref.unit===undefined&&pref.base===undefined)delete prefs[key];else prefs[key]=pref;this.saved();}
}

/** The units a reading is offered in: frequencies; wavelengths for an absolute positive frequency;
 * the temperature ΔE/k_B for an energy difference whose owner asks for it. */
export function unitTree(absolute:boolean,temperature=false):TreeGroup[]{
  const groups:TreeGroup[]=[{heading:'频率',leaves:FREQUENCY_UNITS.map(u=>({key:u,label:u,text:u}))}];
  if(absolute)groups.push({heading:'波长',leaves:WAVELENGTH_UNITS.map(u=>({key:u,label:u,text:u}))});
  if(temperature)groups.push({heading:'温度',leaves:TEMPERATURE_EQUIVALENT_UNITS.map(u=>({key:u,label:u,text:u}))});
  return groups;
}

const leafKeys=(groups:readonly TreeGroup[]):string[]=>groups.flatMap(g=>[...g.leaves.map(l=>l.key),...leafKeys(g.children??[])]);

export type ReadingOptions={
  /** The bases offered, keyed as frequency-value.ts baseKey; none: the reading is absolute, with no base to choose. */
  bases?:()=>TreeGroup[];
  /** What the reading is relative to until the operator chooses a base (the pair's zero-field ν₁₂): its name and frequency. */
  automatic?:()=>{name:string;value:FrequencyValue|undefined};
  /** The fixed default base of a reading without an `automatic` one. */
  defaultBase?:string;
  /** The reading is an energy difference that may also be read as the temperature ΔE/k_B (mK). */
  temperature?:true;
  /** Significant digits of an absolute reading where twelve do not fit (the inspector's box: ten). */
  digits?:number;
};
type FrequencyScene=LightScene&Pick<Scene,'referenceFrequencies'>;
/** A reading as it is shown: the number in its unit (NaN where there is none), its words, its tip and the units it is offered in. */
export type ShownReading={value:number;unit:FrequencyUnit;text:string;tip:string;units:TreeGroup[]};

/** One reading position: its unit and base preferences, and how a value reads with them. */
export class FrequencyReading{
  constructor(readonly key:string,private prefs:ReadoutPreferences,readonly options:ReadingOptions={}){}
  /** The operator's base and unit, when they chose one; a base this reading no longer offers
   * (a deleted laser, the laser being read) is no choice. */
  chosenBase():string|undefined{const base=this.prefs.get(this.key).base;return base!==undefined&&leafKeys(this.options.bases?.()??[]).includes(base)?base:undefined;}
  chosenUnit():FrequencyUnit|undefined{return this.prefs.get(this.key).unit;}
  setUnit(unit:FrequencyUnit):void{this.prefs.set(this.key,{...this.prefs.get(this.key),unit});}
  /** Another base; undefined: the automatic one again. */
  setBase(base:string|undefined):void{this.prefs.set(this.key,{...this.prefs.get(this.key),base});}
  /** The base the reading is relative to and its frequency: the operator's, else the reading's
   * default (a base whose frequency is gone reads absolutely); undefined while the automatic base stands. */
  fixedBase(scene:FrequencyScene):{base:FrequencyBase;value:FrequencyValue}|undefined{
    const key=this.chosenBase();if(key===undefined&&this.options.automatic)return undefined;
    const base=parseBase(key??this.options.defaultBase??'absolute'),value=base&&baseValue(base,scene);
    return base&&value?{base,value}:{base:{kind:'absolute'},value:baseValue({kind:'absolute'},scene)!};
  }
  /** The unit in effect: the operator's when the reading offers it, else the reading's natural one. */
  private unitFor(reading:number,absolute:boolean):FrequencyUnit{
    const chosen=this.prefs.get(this.key).unit;
    const offered=chosen&&(isWavelengthUnit(chosen)?absolute&&reading>0:isTemperatureEquivalentUnit(chosen)?this.options.temperature===true:true);
    if(chosen&&offered)return chosen;
    return Number.isFinite(reading)?naturalDetuningUnit(reading):'MHz';
  }
  /** `value` read against its base in its unit: an absolute frequency, a wavelength or a temperature to twelve
   * significant digits (readoutText; the reading's own `digits` where it says); a frequency difference as `differenceText` writes it (by default the same).
   * The whole number, as computed, is the tip. */
  read(value:FrequencyValue|undefined,scene:FrequencyScene,differenceText:(reading:number,unit:FrequencyUnit)=>string=reading=>readoutText(reading,true)):ShownReading{
    const fixed=this.fixedBase(scene),automatic=this.options.automatic?.();
    const reference=fixed?fixed.value:automatic?.value,name=fixed?baseName(fixed.base,scene):automatic?.name,absolute=fixed?.base.kind==='absolute';
    const reading=value&&reference?difference(value,reference):NaN,unit=this.unitFor(reading,absolute),shown=inUnit(reading,unit);
    const relative=!absolute&&!isWavelengthUnit(unit)&&!isTemperatureEquivalentUnit(unit);
    const text=!value||!Number.isFinite(shown)?'—':relative?differenceText(shown,unit):readoutText(shown,!absolute,this.options.digits);
    const tip=value&&Number.isFinite(shown)?`${shown} ${unit}${isTemperatureEquivalentUnit(unit)?'（ΔE/k_B）':absolute?'':`（ν_ref：${name}）`}`:'';
    return {value:shown,unit,text,tip,units:unitTree(absolute&&reading>0,this.options.temperature)};
  }
}

/** "ν₁₂ − ν_ref  +2.099  [MHz ▾]  ν_ref [零场（同一对态） ▾]"; without bases "ν₁₂  6.834 682 610 9  [GHz ▾]". */
export class FrequencyReadout{
  readonly readout=new Readout('');
  readonly unit:TreeCombo;
  readonly base:TreeCombo|undefined;
  readonly baseLabel=element('span','frequency-base-label','ν_ref');
  readonly reading:FrequencyReading;
  private last:{value:FrequencyValue|undefined;scene:FrequencyScene}|undefined;
  private automaticWords:string|null=null;
  constructor(key:string,prefs:ReadoutPreferences,private options:ReadingOptions&{changed:()=>void}){
    this.reading=new FrequencyReading(key,prefs,options);
    this.readout.root.classList.add('frequency-reading');
    this.unit=new TreeCombo(unit=>{this.reading.setUnit(unit as FrequencyUnit);this.refresh();this.options.changed();});
    this.unit.root.classList.add('unit-picker');this.unit.root.setAttribute('aria-label','读数单位');
    this.base=options.bases?new TreeCombo(base=>{this.reading.setBase(base||undefined);this.refresh();this.options.changed();}):undefined;
    this.base?.root.classList.add('frequency-base');this.base?.root.setAttribute('aria-label','读数基准');
  }
  chosenUnit():FrequencyUnit|undefined{return this.reading.chosenUnit();}
  fixedBase(scene:FrequencyScene):{base:FrequencyBase;value:FrequencyValue}|undefined{return this.reading.fixedBase(scene);}
  show(value:FrequencyValue|undefined,scene:FrequencyScene):void{this.last={value,scene};this.refresh();}
  private refresh():void{
    if(!this.last)return;
    const {value,scene}=this.last,shown=this.reading.read(value,scene);
    this.readout.text=shown.text;this.readout.root.title=shown.tip;
    this.unit.setTree(shown.units,shown.unit);
    if(!this.base)return;
    const automatic=this.options.automatic?.(),automaticText=automatic?automatic.name:null;
    const bases=this.options.bases!();
    this.base.setTree(bases,this.reading.chosenBase()??(automaticText?'':this.options.defaultBase??'absolute'),automaticText);
    // A WebView2 base-select keeps showing the old words of a picked option that is renamed:
    // the automatic choice is picked again so the closed box says what it now resolves to.
    if(automaticText!==this.automaticWords&&this.base.value===''){const leaf=bases[0]?.leaves[0]?.key;if(leaf){this.base.value=leaf;this.base.value='';}}
    this.automaticWords=automaticText;
  }
}
