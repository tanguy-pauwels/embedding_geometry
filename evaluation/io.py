from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def write_json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    return sha256(path)


def write_f32(path: Path, values: np.ndarray) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values, dtype="<f4", order="C")
    array.tofile(path)
    return {
        "path": str(path),
        "dtype": "float32-le",
        "shape": list(array.shape),
        "order": "C",
        "sha256": sha256(path),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_metadata(metadata: dict, root: Path) -> dict:
    result = dict(metadata)
    result["path"] = str(Path(metadata["path"]).relative_to(root))
    return result

