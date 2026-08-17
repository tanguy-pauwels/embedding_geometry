import {Series} from 'remotion';
import {useRunData} from './data';
import {InvarianceScene} from './scenes/Invariance';
import {Neighbors} from './scenes/Neighbors';
import {Overview} from './scenes/Overview';
import {Projection} from './scenes/Projection';
import {Spectrum} from './scenes/Spectrum';

export const SCENE_DURATION = 180;
export type GalleryProps = {runId: string};
export const Gallery = ({runId}: GalleryProps) => {
  const data=useRunData(runId); if(!data) return null;
  return <Series><Series.Sequence durationInFrames={SCENE_DURATION}><Overview data={data}/></Series.Sequence><Series.Sequence durationInFrames={SCENE_DURATION}><Neighbors data={data}/></Series.Sequence><Series.Sequence durationInFrames={SCENE_DURATION}><Projection data={data}/></Series.Sequence><Series.Sequence durationInFrames={SCENE_DURATION}><InvarianceScene data={data}/></Series.Sequence><Series.Sequence durationInFrames={SCENE_DURATION}><Spectrum data={data}/></Series.Sequence></Series>;
};
