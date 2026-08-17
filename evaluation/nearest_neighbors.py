from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances


def select_queries(labels: np.ndarray, per_class: int = 5) -> np.ndarray:
    return np.concatenate([np.flatnonzero(labels == label)[:per_class] for label in sorted(np.unique(labels))])


def nearest_neighbors(
    values: np.ndarray,
    sample_ids: list[str],
    labels: np.ndarray,
    query_indices: np.ndarray,
    metric: str,
    top_k: int = 10,
) -> dict:
    distances = pairwise_distances(values[query_indices], values, metric=metric)
    results = []
    for row, query_index in zip(distances, query_indices, strict=True):
        order = np.lexsort((np.arange(len(row)), row))
        order = order[order != query_index][:top_k]
        neighbors = [
            {
                "sample_id": sample_ids[int(index)],
                "rank": rank + 1,
                "distance": float(row[index]),
                "same_label": bool(labels[index] == labels[query_index]),
            }
            for rank, index in enumerate(order)
        ]
        results.append({
            "query_sample_id": sample_ids[int(query_index)],
            "query_label": int(labels[query_index]),
            "neighbors": neighbors,
        })
    return {"metric": metric, "top_k": top_k, "queries": results}

