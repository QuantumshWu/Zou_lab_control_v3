import type {DynamicsResult} from './solver-types.js';
import type {DynamicsSettings} from './types.js';
import {hyperfineLabel} from './format.js';
export const POPULATION_GROUPS=[
 ...(['ground','D1','D2'] as const).flatMap(manifold=>(manifold==='D2'?[0,1,2,3]:[1,2]).map(F=>({
  id:`F:${manifold}:${F}`,label:hyperfineLabel(manifold,F),
  members:Array.from({length:2*F+1},(_,i)=>`${manifold}-${F}-${i-F}`),
 }))),
 {id:'F:excited',label:'激发态总布居',members:(['D1','D2'] as const).flatMap(manifold=>(manifold==='D1'?[1,2]:[0,1,2,3]).flatMap(F=>Array.from({length:2*F+1},(_,i)=>`${manifold}-${F}-${i-F}`)))},
];
/** 丢失: a motion result's probability that the atom has left the trap, a curve beside the states'
 * (each the probability that the atom is held and in that state): together they add up to one. */
export const LOSS_CURVE={id:'loss',label:'丢失'} as const;
/** What a plot calls the curves whose label here is Chinese: a plot's text is English (ui-design.md §6.24). */
export const PLOT_LABELS:Readonly<Record<string,string>>={'F:excited':'Excited',[LOSS_CURVE.id]:'Lost'};
/** The curves a scene may show besides single states: the F groups, and with motion 丢失. */
export const DERIVED_CURVE_IDS:readonly string[]=[...POPULATION_GROUPS.map(g=>g.id),LOSS_CURVE.id];
/** The curves shown: the chosen states, then the chosen derived curves; 丢失 only with motion (`motion`
 * false: the internal state alone has no loss, its choice kept for when motion is on again). */
export function populationDisplayIds(settings:DynamicsSettings,motion=true):string[]{
 return [...new Set([...settings.monitoredStateIds,...(settings.monitoredGroupIds??[]).filter(id=>motion||id!==LOSS_CURVE.id)])];
}
/** The result with the derived curves asked for: each F group the sum of its states, and 丢失 a
 * motion result's loss. The solver's data stay as they are. */
export function withPopulationGroups(result:DynamicsResult,groups:readonly string[]):DynamicsResult{
 const populations={...result.populations},mean=result.mean.populations?{...result.mean.populations}:null;
 if(groups.includes(LOSS_CURVE.id)&&result.motion)populations[LOSS_CURVE.id]=result.motion.lossProbability;
 for(const id of groups){const group=POPULATION_GROUPS.find(g=>g.id===id);if(!group)continue;
  populations[id]=result.timesUs.map((_,i)=>group.members.reduce((sum,state)=>sum+(result.populations[state]?.[i]??0),0));
  if(mean)mean[id]=group.members.reduce((sum,state)=>sum+(result.mean.populations?.[state]??0),0);
 }
 return {...result,populations,mean:{...result.mean,populations:mean}};
}
