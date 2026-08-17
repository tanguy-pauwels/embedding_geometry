from __future__ import annotations

import numpy as np


def effective_rank(singular_values: np.ndarray) -> float:
    values = np.square(np.asarray(singular_values, dtype=np.float64))
    if values.sum() == 0:
        return 0.0
    probabilities = values / values.sum()
    probabilities = probabilities[probabilities > 0]
    return float(np.exp(-(probabilities * np.log(probabilities)).sum()))


def geometry(values: np.ndarray) -> tuple[dict, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False)
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    squared = singular_values**2
    explained = squared / squared.sum() if squared.sum() else np.zeros_like(squared)
    norms = np.linalg.norm(values, axis=1)
    summary = {
        "effective_rank": effective_rank(singular_values),
        "effective_rank_definition": "exp(shannon_entropy(s_i^2 / sum_j(s_j^2)))",
        "norms": {"min": float(norms.min()), "max": float(norms.max()), "mean": float(norms.mean()), "std": float(norms.std()), "values": norms.tolist()},
        "mean_by_dimension": values.mean(axis=0).tolist(),
        "variance_by_dimension": values.var(axis=0).tolist(),
        "singular_values": singular_values.tolist(),
        "explained_variance": explained.tolist(),
    }
    return summary, np.atleast_2d(covariance).astype(np.float32)

