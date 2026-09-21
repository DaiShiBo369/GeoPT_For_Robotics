import numpy as np
import torch

from dynamic_cfd.graph_baselines import build_graph_model


def test_sdf_gns_and_history_contract():
    points = np.random.default_rng(9).random((24, 3), dtype=np.float32)
    model = build_graph_model(points, model="sdf_gns", history=3, k=3, hidden=8, processors=1)
    output = model(torch.from_numpy(points)[None], torch.randn(1, 24, 11),
                   torch.randn(1, 3, 24, 4), torch.randn(1, 24, 8))
    assert output.shape == (1, 24, 4)
    assert torch.isfinite(output).all()


def test_graph_model_has_gradients():
    points = np.random.default_rng(10).random((20, 3), dtype=np.float32)
    model = build_graph_model(points, model="mgn_knn", k=3, hidden=8, processors=1)
    output = model(torch.from_numpy(points)[None], torch.randn(1, 20, 11),
                   torch.randn(1, 20, 4), torch.randn(1, 20, 8))
    output.square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
