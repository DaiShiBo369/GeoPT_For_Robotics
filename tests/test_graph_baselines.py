import numpy as np
import torch

from dynamic_cfd.graph_baselines import build_graph_model, knn_edges


def test_graph_model_output_shape():
    points = np.random.default_rng(3).normal(size=(16, 3)).astype(np.float32)
    model = build_graph_model(points, model="mgn_knn", k=3, hidden=16, processors=1)
    output = model(torch.from_numpy(points)[None], torch.zeros(1, 16, 11),
                   torch.zeros(1, 16, 4), torch.zeros(1, 16, 8))
    assert output.shape == (1, 16, 4)


def test_knn_edges_are_bidirectional():
    edges = knn_edges(np.arange(15, dtype=np.float32).reshape(5, 3), k=2)
    assert edges.shape == (2, 20)
