import numpy as np
import pytest
import torch

from evaluation.geometry import effective_rank, geometry
from evaluation.nearest_neighbors import nearest_neighbors
from evaluation.projections import pca_projection, tsne_projection
from training.data import sample_id
from training.losses import nt_xent
from training.model import SimCLR


def test_stable_sample_id():
    assert sample_id("test", 42) == "cifar10:test:00042"


def test_model_shapes_and_normalization():
    model = SimCLR(h_dim=32, z_dim=8, projection_hidden_dim=16)
    h, z = model.encode(torch.randn(2, 3, 32, 32))
    assert h.shape == (2, 32)
    assert z.shape == (2, 8)
    torch.testing.assert_close(torch.linalg.vector_norm(z, dim=1), torch.ones(2))


def test_nt_xent_is_finite_and_validates_shape():
    z1, z2 = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.isfinite(nt_xent(z1, z2, 0.5))
    with pytest.raises(ValueError):
        nt_xent(z1, z2[:2], 0.5)


def test_nearest_neighbors_on_known_points():
    values = np.array([[1, 0], [0.9, 0.1], [-1, 0]], dtype=np.float32)
    result = nearest_neighbors(values, ["a", "b", "c"], np.array([0, 0, 1]), np.array([0]), "cosine", 2)
    assert [item["sample_id"] for item in result["queries"][0]["neighbors"]] == ["b", "c"]


def test_collapse_geometry_and_projections_are_explicit():
    values = np.zeros((10, 4), dtype=np.float32)
    summary, covariance = geometry(values)
    assert summary["effective_rank"] == 0
    assert effective_rank(np.zeros(4)) == 0
    assert covariance.shape == (4, 4)
    ids, labels = [f"s{i}" for i in range(10)], np.zeros(10, dtype=int)
    assert pca_projection(values, ids, labels, 0)["status"] == "degenerate"
    assert tsne_projection(values, ids, labels, 5, 0)["status"] == "not_applicable"
