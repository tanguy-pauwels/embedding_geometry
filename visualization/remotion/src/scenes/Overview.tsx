import {interpolate, useCurrentFrame} from 'remotion';
import {Canvas, Panel, Title} from '../components/Canvas';
import {COLORS} from '../design-system/tokens';
import type {RunData} from '../types';

export const Overview = ({data}: {data: RunData}) => {
  const frame = useCurrentFrame();
  const reveal = interpolate(frame, [12, 48], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const states = ['random_init', 'trained', 'collapsed'] as const;
  return <Canvas fixture={data.manifest.is_fixture}>
    <Title eyebrow="01 · Snapshot autonome">La géométrie laisse des traces</Title>
    <div style={{display: 'flex', gap: 28, marginTop: 90}}>{states.map((state, index) => <Panel key={state} style={{width: 470, transform: `translateY(${(1-reveal) * (40 + index*12)}px)`, opacity: reveal}}>
      <div style={{color: index === 1 ? COLORS.primary : index === 2 ? COLORS.orange : COLORS.grayDark, fontSize: 20, textTransform: 'uppercase'}}>{state.replace('_', ' ')}</div>
      <div style={{fontSize: 86, fontWeight: 700, marginTop: 28, color: COLORS.white}}>{data.geometry[state].effective_rank.toFixed(1)}</div>
      <div style={{fontSize: 22, color: COLORS.grayDark}}>rang effectif de h</div>
    </Panel>)}</div>
    <div style={{position: 'absolute', bottom: 0, fontSize: 22, color: COLORS.grayDark}}>{data.manifest.dataset.name} · {data.manifest.dataset.sample_count.toLocaleString('fr-FR')} exemples · seed {data.manifest.seed}</div>
  </Canvas>;
};
