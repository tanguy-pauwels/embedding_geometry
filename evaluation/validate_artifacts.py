from __future__ import annotations

import argparse
import json
from pathlib import Path

import jsonschema

from evaluation.io import sha256


def validate_artifacts(root: Path) -> dict:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema_path = Path(__file__).parents[1] / "schemas" / "artifact-schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(manifest, schema)
    required = [manifest["samples"], manifest["metrics"], manifest["story"]]
    for artifacts in manifest["representations"].values():
        for reference in artifacts.values():
            required.append(reference if isinstance(reference, str) else reference["path"])
    missing = [path for path in required if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing referenced artifacts: {missing}")
    for entry in manifest["files"]:
        path = root / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {entry['path']}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_root", type=Path)
    args = parser.parse_args()
    manifest = validate_artifacts(args.artifact_root)
    print(f"valid artifact snapshot: {manifest['run_id']} (schema v{manifest['schema_version']})")


if __name__ == "__main__":
    main()
