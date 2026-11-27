"""Core high-order/bond gradients, permutation invariance and batching."""
from itertools import permutations
import unittest

import torch
from torch_geometric.data import Batch

from fixtures import mapped_crystal, model_config, layer_inputs
from models.hgpnet import HGPNet, HGPNetConfig


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_actual_mapping_integration_and_both_branch_gradients(self):
        self.assertEqual(HGPNet(HGPNetConfig()).parameter_report()["total"], 2_616_269)
        model = HGPNet(model_config()).eval()
        graph = mapped_crystal()
        self.assertTrue(torch.isfinite(model(graph)).all())
        inputs = layer_inputs(model, graph)
        _, _, corrected = model.hyper_layers[0](*inputs)
        correction = corrected - inputs[4]
        self.assertGreater(correction.abs().sum().item(), 0.)
        correction.square().sum().backward()
        for branch in (model.geometry_encoder.triplet, model.geometry_encoder.four_body,
                       model.hyper_layers[0].triplet, model.hyper_layers[0].four_body,
                       model.hyper_layers[0].triplet_bond, model.hyper_layers[0].four_body_bond):
            gradients = [p.grad for p in branch.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0.)

    def test_all_outer_permutations_with_bond_column_correspondence(self):
        model = HGPNet(model_config()).eval()
        original = mapped_crystal()
        baseline = model(original)
        pairs = ((0, 1), (0, 2), (1, 2))
        lookup = {pair: i for i, pair in enumerate(pairs)}
        for permutation in permutations(range(3)):
            other = original.clone()
            other.quadruplet_index = original.quadruplet_index[[0] + [p + 1 for p in permutation]]
            columns = [lookup[tuple(sorted((permutation[a], permutation[b])))] for a, b in pairs]
            other.quadruplet_attr = original.quadruplet_attr[:, columns + [p + 3 for p in permutation]]
            other.quadruplet_bond_index = original.quadruplet_bond_index[list(permutation)]
            other.quadruplet_reverse_bond_index = original.quadruplet_reverse_bond_index[list(permutation)]
            torch.testing.assert_close(model(other), baseline, atol=2e-6, rtol=2e-6)
        other = original.clone()
        other.triplet_index = original.triplet_index[[0, 2, 1]]
        other.triplet_attr = original.triplet_attr[:, [0, 2, 1]]
        other.triplet_bond_index = original.triplet_bond_index.flip(0)
        other.triplet_reverse_bond_index = original.triplet_reverse_bond_index.flip(0)
        torch.testing.assert_close(model(other), baseline, atol=2e-6, rtol=2e-6)

    def test_batch_isolation_with_empty_body_graph(self):
        model = HGPNet(model_config()).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.endswith("bias"):
                    parameter.fill_(.37)
        a, empty = mapped_crystal(), mapped_crystal(empty=True)
        alone = model(a)[0]
        empty_alone = model(empty)[0]
        mixed = model(Batch.from_data_list([a, empty, a]))
        torch.testing.assert_close(mixed[0], alone, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(mixed[1], empty_alone, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(mixed[2], alone, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
