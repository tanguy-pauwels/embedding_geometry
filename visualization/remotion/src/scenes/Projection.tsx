import {interpolate, useCurrentFrame} from 'remotion';
import {Canvas, Title} from '../components/Canvas';
import {COLORS} from '../design-system/tokens';
import type {Point, RunData} from '../types';

const bounds = (points: Point[]) => ({minX: Math.min(...points.map(p=>p.x)), maxX: Math.max(...points.map(p=>p.x)), minY: Math.min(...points.map(p=>p.y)), maxY: Math.max(...points.map(p=>p.y))});
export const Projection = ({data}: {data: RunData}) => {
  const frame = useCurrentFrame(); const progress = interpolate(frame, [35, 145], [0, 1], {extrapolateLeft:'clamp', extrapolateRight:'clamp'});
  const pca = data.projections.pca.points; const tsneMap = new Map(data.projections.tsne.points.map(p=>[p.sample_id,p])); const a=bounds(pca); const b=bounds(data.projections.tsne.points);
  const scale=(v:number,min:number,max:number,size:number)=>80+(v-min)/Math.max(1e-6,max-min)*(size-160);
  return <Canvas fixture={data.manifest.is_fixture}><Title eyebrow="03 · Projections précalculées">Les points gardent leur identité</Title><svg width="1680" height="740" style={{marginTop:30}}>{pca.map(point=>{const target=tsneMap.get(point.sample_id) ?? point; const x=interpolate(progress,[0,1],[scale(point.x,a.minX,a.maxX,1680),scale(target.x,b.minX,b.maxX,1680)]); const y=interpolate(progress,[0,1],[scale(point.y,a.minY,a.maxY,740),scale(target.y,b.minY,b.maxY,740)]); return <circle key={point.sample_id} cx={x} cy={y} r={data.story.projection_focus.includes(point.sample_id)?14:8} fill={data.manifest.classes.find(c=>c.id===point.label)?.color ?? COLORS.gray} opacity={0.86}/>})}</svg><div style={{position:'absolute',right:0,top:90,fontSize:25,color:COLORS.grayDark}}>{progress<0.5?'PCA':'t-SNE · p=30 · seed=0'}</div></Canvas>;
};
