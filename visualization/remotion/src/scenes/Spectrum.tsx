import {interpolate, useCurrentFrame} from 'remotion';
import {Canvas, Panel, Title} from '../components/Canvas';
import {COLORS} from '../design-system/tokens';
import type {RunData} from '../types';

export const Spectrum = ({data}: {data: RunData}) => {
  const frame=useCurrentFrame(); const state=frame<60?'random_init':frame<125?'trained':'collapsed'; const geometry=data.geometry[state]; const max=Math.max(...geometry.singular_values,1);
  return <Canvas fixture={data.manifest.is_fixture}><Title eyebrow="05 · Diagnostic de collapse">Le spectre raconte le volume</Title><Panel style={{marginTop:70,height:570}}><div style={{display:'flex',alignItems:'end',gap:18,height:420,padding:'0 55px'}}>{geometry.singular_values.slice(0,32).map((value,index)=><div key={index} style={{height:interpolate(value,[0,max],[2,360]),width:32,background:state==='collapsed'?COLORS.orange:COLORS.primary,borderRadius:8}}/>)}</div><div style={{display:'flex',justifyContent:'space-between',fontSize:24,color:COLORS.grayDark}}><span>{state.replace('_',' ')}</span><span>rang effectif · <b style={{color:COLORS.white}}>{geometry.effective_rank.toFixed(1)}</b></span></div></Panel></Canvas>;
};
