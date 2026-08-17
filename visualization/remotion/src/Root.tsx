import {Composition} from 'remotion';
import {Gallery, SCENE_DURATION, type GalleryProps} from './Gallery';

const defaultProps: GalleryProps = {runId: 'fixture-v1'};
export const Root = () => <Composition id="EmbeddingGeometryGallery" component={Gallery} durationInFrames={SCENE_DURATION*5} fps={30} width={1920} height={1080} defaultProps={defaultProps}/>;
