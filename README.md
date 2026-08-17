# Embedding Geometry

Projet expérimental reproductible accompagnant les vidéos sur la géométrie des embeddings. Le cahier des charges source se trouve dans [`../geometrie_des_embedding.md`](../geometrie_des_embedding.md).

Le contrat central est `artifacts/<run_id>/manifest.json`. L'entraînement produit un modèle, l'évaluation produit les faits et Remotion produit uniquement l'image. Le renderer ne charge jamais PyTorch ou du code Python.

## Organisation

```text
training/               CIFAR-10, SimCLR et checkpoints
evaluation/             extraction et évaluations scientifiques
schemas/                contrat public versionné
artifacts/<run_id>/      snapshots autonomes
visualization/remotion/  renderer indépendant
```

## Installation locale

Python 3.11 ou 3.12 et [uv](https://docs.astral.sh/uv/) sont requis. L'image GPU de référence utilise Python 3.11, comme l'image PyTorch officielle dont elle dérive.

```bash
uv sync --frozen
uv run pytest
```

## Entraînement

```bash
uv run python -m training.train \
  --config training/config/simclr_cifar10.yaml \
  --run-id simclr-cifar10-reference
```

La commande écrit dans `runs/<run_id>/` et refuse d'écraser un run. Pour reprendre :

```bash
uv run python -m training.train \
  --config training/config/simclr_cifar10.yaml \
  --resume runs/simclr-cifar10-reference/final.pt \
  --run-id simclr-cifar10-reference
```

## Évaluation

```bash
uv run python -m evaluation.evaluate \
  --run runs/simclr-cifar10-reference \
  --output artifacts/simclr-cifar10-reference

uv run python -m evaluation.validate_artifacts artifacts/simclr-cifar10-reference
```

Un snapshot existant est immuable. Utiliser un nouveau dossier pour une autre évaluation.

## Docker et RunPod

```bash
docker build --platform linux/amd64 -t pauwelsml/embedding-geometry:dev .
docker run --rm --gpus all \
  -v "$PWD/runs:/workspace/runs" \
  -v "$PWD/data:/workspace/data" \
  pauwelsml/embedding-geometry:dev \
  python -m training.train --config training/config/simclr_cifar10.yaml
```

L'image GPU cible volontairement `linux/amd64`, architecture proposée par RunPod. Sur une machine ARM64, le build nécessite une émulation amd64 configurée dans Docker.

L'image de base est épinglée par digest. Pour une publication, fournir également le digest de l'image finale dans `EMBEDDING_GEOMETRY_IMAGE`.

## Visualisation

Le sous-projet Remotion possède ses propres dépendances et une copie minimale documentée de la direction artistique. Depuis `visualization/remotion` :

```bash
npm ci
npm run studio
npm run typecheck
npm run still
npm run render
```

La fixture `fixture-v1` est sélectionnée par défaut et porte un filigrane. Pour rendre un vrai run :

```bash
npx remotion render src/index.ts EmbeddingGeometryGallery out/run.mp4 \
  --props='{"runId":"simclr-cifar10-reference"}'
```

Les vrais datasets, checkpoints et artefacts restent ignorés par Git. Seule la fixture illustrative est versionnée.
