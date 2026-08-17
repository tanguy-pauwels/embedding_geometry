from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import jsonschema
import numpy as np
import torch
from PIL import Image

from evaluation.extract_embeddings import extract
from evaluation.geometry import geometry
from evaluation.invariance import collapsed_invariance, evaluate_invariance
from evaluation.io import relative_metadata, sha256, write_f32, write_json
from evaluation.nearest_neighbors import nearest_neighbors, select_queries
from evaluation.probes import knn_probe, linear_probe
from evaluation.projections import pca_projection, tsne_projection
from training.data import CIFAR10_CLASSES, cifar_dataset
from training.model import build_model
from training.utils import resolve_device

CLASS_COLORS = ["#00A1FD", "#F78D4F", "#D9DDE2", "#78D6B0", "#FFD166", "#A88BEB", "#EF6F91", "#65C7F7", "#B8DE6F", "#96A5C1"]


def load_state(run: Path, checkpoint: str, device: torch.device):
    path = run / (f"{checkpoint}.pt" if not checkpoint.endswith(".pt") else checkpoint)
    state = torch.load(path, map_location=device, weights_only=False)
    model = build_model(state["config"]).to(device)
    model.load_state_dict(state["model"])
    return model, state["config"], path


def selected_per_class(labels: np.ndarray, count: int) -> list[int]:
    return [int(index) for label in sorted(np.unique(labels)) for index in np.flatnonzero(labels == label)[:count]]


def save_originals(raw_dataset, indices: list[int], ids: list[str], output: Path) -> dict[int, str]:
    paths = {}
    for index in indices:
        relative = Path("images") / "originals" / f"{ids[index].replace(':', '-')}.png"
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(raw_dataset.data[index]).save(target)
        paths[index] = str(relative)
    return paths


def evaluate_representation(name: str, train: dict, test: dict, output: Path, seed: int, invariance: dict) -> dict:
    root = output / "representations" / name
    artifact_paths = {}
    for split_name, data in (("train", train), ("test", test)):
        for space in ("h", "z"):
            metadata = write_f32(root / "embeddings" / f"{split_name}_{space}.f32", data[space])
            artifact_paths[f"embeddings_{split_name}_{space}"] = relative_metadata(metadata, output)

    queries = select_queries(test["labels"])
    for key, values, metric in (
        ("h_cosine", test["h"], "cosine"), ("h_l2", test["h"], "euclidean"), ("z_cosine", test["z"], "cosine"),
    ):
        path = root / "neighbors" / f"{key}.json"
        write_json(path, nearest_neighbors(values, test["sample_ids"], test["labels"], queries, metric))
        artifact_paths[f"neighbors_{key}"] = str(path.relative_to(output))

    projections = {
        "pca_h": pca_projection(test["h"], test["sample_ids"], test["labels"], seed),
        "tsne_h_p5_seed0": tsne_projection(test["h"], test["sample_ids"], test["labels"], 5, 0),
        "tsne_h_p30_seed0": tsne_projection(test["h"], test["sample_ids"], test["labels"], 30, 0),
        "tsne_h_p30_seed42": tsne_projection(test["h"], test["sample_ids"], test["labels"], 30, 42),
    }
    for key, value in projections.items():
        path = root / "projections" / f"{key}.json"
        write_json(path, value)
        artifact_paths[f"projection_{key}"] = str(path.relative_to(output))

    for space in ("h", "z"):
        summary, covariance = geometry(test[space])
        covariance_metadata = relative_metadata(write_f32(root / "geometry" / f"covariance_{space}.f32", covariance), output)
        summary["covariance"] = covariance_metadata
        path = root / "geometry" / f"{space}.json"
        write_json(path, summary)
        artifact_paths[f"geometry_{space}"] = str(path.relative_to(output))

        probe_path = root / "probes" / f"linear_{space}.json"
        write_json(probe_path, linear_probe(train[space], train["labels"], test[space], test["labels"], seed))
        artifact_paths[f"probe_linear_{space}"] = str(probe_path.relative_to(output))

    knn_path = root / "probes" / "knn_h.json"
    write_json(knn_path, knn_probe(train["h"], train["labels"], test["h"], test["labels"]))
    artifact_paths["probe_knn_h"] = str(knn_path.relative_to(output))
    invariance_path = root / "invariance" / "results.json"
    write_json(invariance_path, invariance)
    artifact_paths["invariance"] = str(invariance_path.relative_to(output))
    return artifact_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Artifact snapshot is immutable and already exists: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    trained_model, config, trained_checkpoint = load_state(args.run, args.checkpoint, device)
    random_model, random_config, random_checkpoint = load_state(args.run, "random_init", device)
    if config != random_config:
        raise ValueError("random_init and trained checkpoint configurations differ")

    states = {}
    for name, model in (("random_init", random_model), ("trained", trained_model)):
        states[name] = {"train": extract(model, config, "train", device), "test": extract(model, config, "test", device), "model": model}
    states["collapsed"] = {
        split: {**states["trained"][split], "h": np.zeros_like(states["trained"][split]["h"]), "z": np.zeros_like(states["trained"][split]["z"])}
        for split in ("train", "test")
    }

    raw_test = cifar_dataset(config, "test", contrastive=False).dataset
    query_indices = selected_per_class(states["trained"]["test"]["labels"], 5)
    invariance_indices = selected_per_class(states["trained"]["test"]["labels"], 1)
    image_paths = save_originals(raw_test, sorted(set(query_indices + invariance_indices)), states["trained"]["test"]["sample_ids"], args.output)
    samples = [
        {"sample_id": sample_id, "split": "test", "index": index, "label": int(label), "image_path": image_paths.get(index)}
        for index, (sample_id, label) in enumerate(zip(states["trained"]["test"]["sample_ids"], states["trained"]["test"]["labels"], strict=True))
    ]
    write_json(args.output / "samples.json", samples)
    invariances = {}
    for name in ("random_init", "trained"):
        invariances[name] = evaluate_invariance(states[name]["model"], raw_test, invariance_indices, states[name]["test"]["sample_ids"], args.output, device)
    invariances["collapsed"] = collapsed_invariance(invariances["trained"])

    representation_artifacts = {}
    for name in ("random_init", "trained", "collapsed"):
        representation_artifacts[name] = evaluate_representation(name, states[name]["train"], states[name]["test"], args.output, int(config["seed"]), invariances[name])

    metrics = {}
    for name, artifacts in representation_artifacts.items():
        loaded = {
            key: json.loads((args.output / artifacts[key]).read_text(encoding="utf-8"))
            for key in ("geometry_h", "probe_linear_h", "probe_linear_z", "probe_knn_h")
        }
        metrics[name] = {
            "effective_rank_h": loaded["geometry_h"]["effective_rank"],
            "linear_probe_h_test_accuracy": loaded["probe_linear_h"]["test_accuracy"],
            "linear_probe_z_test_accuracy": loaded["probe_linear_z"]["test_accuracy"],
            "knn_h_test_accuracy": loaded["probe_knn_h"]["test_accuracy"],
        }
    write_json(args.output / "metrics.json", metrics)

    story = {
        "neighbor_queries": [states["trained"]["test"]["sample_ids"][index] for index in query_indices[:10]],
        "invariance_examples": [states["trained"]["test"]["sample_ids"][index] for index in invariance_indices],
        "projection_focus": [states["trained"]["test"]["sample_ids"][index] for index in query_indices[:6]],
        "notes": {},
    }
    write_json(args.output / "story.json", story)
    metadata_path = args.run / "metadata.json"
    provenance = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    manifest = {
        "schema_version": 1,
        "run_id": args.run.name,
        "is_fixture": False,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": {"name": "cifar10", "split": "test", "sample_count": len(samples)},
        "seed": int(config["seed"]),
        "checkpoint": {"path": str(trained_checkpoint), "sha256": sha256(trained_checkpoint)},
        "random_checkpoint": {"path": str(random_checkpoint), "sha256": sha256(random_checkpoint)},
        "model": config["model"],
        "training": config["training"],
        "provenance": provenance,
        "classes": [{"id": index, "name": name, "color": CLASS_COLORS[index]} for index, name in enumerate(CIFAR10_CLASSES)],
        "samples": "samples.json",
        "metrics": "metrics.json",
        "story": "story.json",
        "representations": representation_artifacts,
        "files": [],
    }
    for path in sorted(args.output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest["files"].append({"path": str(path.relative_to(args.output)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    schema_path = Path(__file__).parents[1] / "schemas" / "artifact-schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(manifest, schema)
    write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
