"""Small synthetic crystals; no downloaded data or native-potential mocks."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bond_geometry import BondContextData, build_bond_mapping
from geometry import GeometryConfig, build_hyperedges
from models.hgpnet import HGPNetConfig


def model_config(**overrides):
    values = dict(euclidean=True, architecture="hgpnet", fc_features=32,
                  output_dim=16, conv_layers=2, triplet_channels=12,
                  four_body_channels=8, triplet_rbf_bins=16,
                  triplet_rbf_max=4.0, hyper_budget_ratio=2.0,
                  hyper_fusion="normalized_sigmoid")
    values.update(overrides)
    return HGPNetConfig(**values)


def mapped_crystal(empty=False):
    """Use the production image-key mapping, not atom-pair heuristics."""
    coords = np.asarray([[0., 0., 0.], [1., 0., 0.],
                         [.3, 1.4, 0.], [.2, .4, 1.8]])
    cell = np.eye(3) * 20
    edge = np.asarray([[0, 1, 0, 2, 0, 3], [1, 0, 2, 0, 3, 0]])
    vectors = coords[edge[1]] - coords[edge[0]]
    geometry = build_hyperedges(edge, vectors, coords, cell, GeometryConfig(
        representation="centered", angle_cutoff=4., four_body_cutoff=4.,
        four_body_selection="polyhedron", four_body_diversity="farthest_point",
        cap_policy="include_boundary_shell", bond_context=True,
    ))
    if empty:
        for name, order, width in (("triplet", 3, 3), ("quadruplet", 4, 6)):
            geometry[name + "_index"] = np.empty((order, 0), dtype=np.int64)
            geometry[name + "_attr"] = np.empty((0, width))
            geometry[name + "_shifts"] = np.empty((0, order, 3), dtype=np.int64)
    geometry.update(build_bond_mapping(edge, vectors, coords, cell, geometry))
    graph = BondContextData(
        x=torch.arange(4 * 92, dtype=torch.float32).reshape(4, 92) / 100.,
        edge_index=torch.from_numpy(edge).long(),
        edge_attr=torch.as_tensor(np.linalg.norm(vectors, axis=1), dtype=torch.float32),
        pos=torch.from_numpy(coords).float(),
        y=torch.tensor(0.), label=torch.tensor(0.),
    )
    for key, value in geometry.items():
        dtype = torch.long if "index" in key or "shifts" in key else torch.float32
        graph[key] = torch.as_tensor(value, dtype=dtype)
    return graph


def layer_inputs(model, graph):
    nodes = model.atom_embedding(graph.x)
    geometry = model.geometry_encoder(graph.triplet_attr, graph.quadruplet_attr)
    edges = model.edge_embedding(graph.edge_attr if model.config.euclidean
                                 else -.75 / graph.edge_attr)
    mappings = model._bond_context_inputs(graph, graph.triplet_index, graph.quadruplet_index)
    return nodes, graph.triplet_index, graph.quadruplet_index, geometry, edges, *mappings
