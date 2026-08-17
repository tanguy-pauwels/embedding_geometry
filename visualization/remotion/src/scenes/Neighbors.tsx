import {Img, staticFile} from 'remotion';
import {Canvas, Panel, Title} from '../components/Canvas';
import {COLORS} from '../design-system/tokens';
import type {NeighborSet, RunData} from '../types';

const Column = ({title, set, data}: {title: string; set: NeighborSet; data: RunData}) => {
  const query = set.queries[0];
  const sampleMap = new Map(data.samples.map(sample => [sample.sample_id, sample]));
  return <Panel style={{width: 705}}><div style={{fontSize: 25, color: COLORS.primary, marginBottom: 24}}>{title}</div><div style={{display: 'flex', gap: 20}}>{query.neighbors.slice(0, 3).map(neighbor => {
    const sample = sampleMap.get(neighbor.sample_id);
    return <div key={neighbor.sample_id} style={{width: 200}}>{sample?.image_path ? <Img src={staticFile(`${data.manifest.run_id}/${sample.image_path}`)} style={{width: 180, height: 180, borderRadius: 18}}/> : <div style={{width: 180, height: 180, background: COLORS.surface}}/>}<div style={{fontSize: 18, marginTop: 12}}>#{neighbor.rank} · {neighbor.distance.toFixed(2)}</div><div style={{fontSize: 16, color: neighbor.same_label ? COLORS.green : COLORS.orange}}>{neighbor.same_label ? 'même classe' : 'contre-exemple'}</div></div>})}</div></Panel>;
};
export const Neighbors = ({data}: {data: RunData}) => <Canvas fixture={data.manifest.is_fixture}><Title eyebrow="02 · Voisinages réels">Une métrique, un voisinage</Title><div style={{display: 'flex', gap: 30, marginTop: 86}}><Column title="SIMILARITÉ COSINE" set={data.neighbors.cosine} data={data}/><Column title="DISTANCE L2" set={data.neighbors.l2} data={data}/></div></Canvas>;
