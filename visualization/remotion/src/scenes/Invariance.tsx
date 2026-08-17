import {interpolate, useCurrentFrame} from 'remotion';
import {Canvas, Panel, Title} from '../components/Canvas';
import {COLORS} from '../design-system/tokens';
import type {RunData} from '../types';

export const InvarianceScene = ({data}: {data: RunData}) => {
  const frame=useCurrentFrame(); const reveal=interpolate(frame,[15,120],[0,1],{extrapolateLeft:'clamp',extrapolateRight:'clamp'}); const rows=data.invariance.summary.filter(row=>row.transformation==='crop'||row.transformation==='blur');
  return <Canvas fixture={data.manifest.is_fixture}><Title eyebrow="04 · Transformations contrôlées">Invariant, mais jusqu’où ?</Title><Panel style={{marginTop:70,height:560}}><svg width="1550" height="480">{[0.25,0.5,1].map((intensity,index)=><g key={intensity}><line x1={160+index*560} y1={50} x2={160+index*560} y2={410} stroke={COLORS.grayDark} opacity={0.2}/><text x={125+index*560} y={455} fill={COLORS.grayDark} fontSize="20">intensité {intensity}</text></g>)}{rows.map((row,index)=>{const kindIndex=row.transformation==='crop'?0:1; const intensityIndex=[0.25,0.5,1].indexOf(row.intensity); const x=160+intensityIndex*560; const y=410-row.h_cosine_similarity*330*reveal; return <circle key={`${row.transformation}-${row.intensity}`} cx={x} cy={y} r={18} fill={kindIndex===0?COLORS.primary:COLORS.orange}/>})}<text x="1180" y="80" fill={COLORS.primary} fontSize="22">● crop</text><text x="1180" y="120" fill={COLORS.orange} fontSize="22">● blur</text></svg></Panel></Canvas>;
};
