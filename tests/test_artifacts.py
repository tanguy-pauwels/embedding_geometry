from pathlib import Path

from evaluation.validate_artifacts import validate_artifacts


def test_fixture_respects_public_contract():
    root = Path(__file__).parents[1] / "artifacts" / "fixture-v1"
    manifest = validate_artifacts(root)
    assert manifest["schema_version"] == 1
    assert manifest["is_fixture"] is True
    assert set(manifest["representations"]) == {"random_init", "trained", "collapsed"}
