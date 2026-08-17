from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _points(coords: np.ndarray, sample_ids: list[str], labels: np.ndarray) -> list[dict]:
    return [
        {"sample_id": sample_id, "x": float(x), "y": float(y), "label": int(label)}
        for sample_id, (x, y), label in zip(sample_ids, coords, labels, strict=True)
    ]


def pca_projection(values: np.ndarray, sample_ids: list[str], labels: np.ndarray, seed: int) -> dict:
    if np.allclose(values, values[0]):
        coords = np.zeros((len(values), 2), dtype=np.float32)
        return {"status": "degenerate", "method": "pca", "parameters": {"seed": seed}, "points": _points(coords, sample_ids, labels)}
    estimator = PCA(n_components=2, random_state=seed)
    coords = estimator.fit_transform(values)
    return {
        "status": "ok", "method": "pca",
        "parameters": {"seed": seed},
        "explained_variance_ratio": estimator.explained_variance_ratio_.tolist(),
        "points": _points(coords, sample_ids, labels),
    }


def tsne_projection(values: np.ndarray, sample_ids: list[str], labels: np.ndarray, perplexity: float, seed: int) -> dict:
    parameters = {"perplexity": perplexity, "seed": seed, "init": "pca", "learning_rate": "auto"}
    if np.allclose(values, values[0]):
        return {"status": "not_applicable", "reason": "constant_representation", "method": "tsne", "parameters": parameters, "points": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coords = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca", learning_rate="auto", max_iter=1000).fit_transform(values)
    return {"status": "ok", "method": "tsne", "parameters": parameters, "points": _points(coords, sample_ids, labels)}

