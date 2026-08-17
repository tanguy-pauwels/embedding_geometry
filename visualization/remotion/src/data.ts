import {useCallback, useEffect, useState} from 'react';
import Ajv2020 from 'ajv/dist/2020';
import {cancelRender, continueRender, delayRender, staticFile} from 'remotion';
import schema from '../../../schemas/artifact-schema.json';
import type {ArtifactRef, Geometry, Invariance, Manifest, NeighborSet, Projection, RunData, Sample, Story} from './types';

const ajv = new Ajv2020({allErrors: true});
const validate = ajv.compile(schema);
const artifactPath = (ref: ArtifactRef): string => typeof ref === 'string' ? ref : ref.path;

const fetchJson = async <T,>(runId: string, path: string): Promise<T> => {
  const response = await fetch(staticFile(`${runId}/${path}`));
  if (!response.ok) throw new Error(`Impossible de charger ${path} (${response.status})`);
  return response.json() as Promise<T>;
};

export const loadRun = async (runId: string): Promise<RunData> => {
  const manifest = await fetchJson<Manifest>(runId, 'manifest.json');
  if (!validate(manifest)) throw new Error(`Manifest v1 invalide: ${ajv.errorsText(validate.errors)}`);
  const trained = manifest.representations.trained;
  const refs = (state: 'random_init' | 'trained' | 'collapsed') => manifest.representations[state];
  const [samples, story, pca, tsne, cosine, l2, randomGeometry, trainedGeometry, collapsedGeometry, invariance] = await Promise.all([
    fetchJson<Sample[]>(runId, manifest.samples), fetchJson<Story>(runId, manifest.story),
    fetchJson<Projection>(runId, artifactPath(trained.projection_pca_h)),
    fetchJson<Projection>(runId, artifactPath(trained.projection_tsne_h_p30_seed0)),
    fetchJson<NeighborSet>(runId, artifactPath(trained.neighbors_h_cosine)),
    fetchJson<NeighborSet>(runId, artifactPath(trained.neighbors_h_l2)),
    fetchJson<Geometry>(runId, artifactPath(refs('random_init').geometry_h)),
    fetchJson<Geometry>(runId, artifactPath(refs('trained').geometry_h)),
    fetchJson<Geometry>(runId, artifactPath(refs('collapsed').geometry_h)),
    fetchJson<Invariance>(runId, artifactPath(trained.invariance)),
  ]);
  return {manifest, samples, story, projections: {pca, tsne}, neighbors: {cosine, l2}, geometry: {random_init: randomGeometry, trained: trainedGeometry, collapsed: collapsedGeometry}, invariance};
};

export const useRunData = (runId: string) => {
  const [handle] = useState(() => delayRender(`Chargement des artefacts ${runId}`));
  const [data, setData] = useState<RunData | null>(null);
  const load = useCallback(async () => {
    try { setData(await loadRun(runId)); continueRender(handle); }
    catch (error) { cancelRender(error instanceof Error ? error : new Error(String(error))); }
  }, [handle, runId]);
  useEffect(() => { void load(); }, [load]);
  return data;
};
