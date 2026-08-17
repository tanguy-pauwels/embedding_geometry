from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def linear_probe(train_values, train_labels, test_values, test_labels, seed: int) -> dict:
    indices = np.arange(len(train_labels))
    fit_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=seed, stratify=train_labels)
    scaler = StandardScaler().fit(train_values[fit_indices])
    fit = scaler.transform(train_values[fit_indices])
    val = scaler.transform(train_values[val_indices])
    scores = []
    for c in (0.01, 0.1, 1.0, 10.0):
        classifier = LogisticRegression(C=c, max_iter=1000, random_state=seed, solver="lbfgs")
        classifier.fit(fit, train_labels[fit_indices])
        scores.append((accuracy_score(train_labels[val_indices], classifier.predict(val)), c))
    best_c = max(scores, key=lambda item: (item[0], -item[1]))[1]
    final_scaler = StandardScaler().fit(train_values)
    classifier = LogisticRegression(C=best_c, max_iter=1000, random_state=seed, solver="lbfgs")
    classifier.fit(final_scaler.transform(train_values), train_labels)
    train_predictions = classifier.predict(final_scaler.transform(train_values))
    test_predictions = classifier.predict(final_scaler.transform(test_values))
    return {
        "protocol": "stratified_90_10_select_c_then_refit_full_train",
        "seed": seed,
        "candidates": [{"c": c, "validation_accuracy": score} for score, c in scores],
        "best_c": best_c,
        "train_accuracy": float(accuracy_score(train_labels, train_predictions)),
        "test_accuracy": float(accuracy_score(test_labels, test_predictions)),
        "confusion_matrix": confusion_matrix(test_labels, test_predictions).tolist(),
        "classes": classifier.classes_.tolist(),
        "weights": classifier.coef_.tolist(),
        "bias": classifier.intercept_.tolist(),
        "scaler_mean": final_scaler.mean_.tolist(),
        "scaler_scale": final_scaler.scale_.tolist(),
    }


def knn_probe(train_values, train_labels, test_values, test_labels, k: int = 20) -> dict:
    classifier = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="uniform", n_jobs=-1)
    classifier.fit(train_values, train_labels)
    predictions = classifier.predict(test_values)
    return {
        "k": k, "metric": "cosine", "weights": "uniform",
        "test_accuracy": float(accuracy_score(test_labels, predictions)),
        "confusion_matrix": confusion_matrix(test_labels, predictions).tolist(),
    }
