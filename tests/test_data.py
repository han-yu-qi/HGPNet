"""Training-only statistics, locked IDs and target-safe processed caches.

Graph construction is mocked only here to isolate data bookkeeping.
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data


def records(count=10):
    # Four non-collinear carbon sites; a large cell keeps the local chain easy
    # to interpret while still requiring image-resolved periodic neighbors.
    atoms = {
        "lattice_mat": (np.eye(3) * 10).tolist(),
        "coords": [[0, 0, 0], [1.2, 0, 0], [1.2, 1.2, 0], [1.2, 1.2, 1.2]],
        "elements": ["C"] * 4, "cartesian": True,
    }
    return [{"jid": f"test-{i}", "atoms": copy.deepcopy(atoms), "target": float(i + 1)}
            for i in range(count)]


def fake_graph(_atoms, _options):
    """Deliberately fake graph for testing bookkeeping/cache behavior only."""
    return Data(
        x=torch.ones((2, 92)), edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_attr=torch.ones(2), edge_vec=torch.tensor([[1., 0., 0.], [-1., 0., 0.]]),
        triplet_index=torch.empty((3, 0), dtype=torch.long),
        triplet_attr=torch.empty((0, 3)), triplet_shifts=torch.empty((0, 3, 3), dtype=torch.long),
        quadruplet_index=torch.empty((4, 0), dtype=torch.long),
        quadruplet_attr=torch.empty((0, 6)), quadruplet_shifts=torch.empty((0, 4, 3), dtype=torch.long),
    )


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.builder = mock.patch.object(data, "_build_graph", side_effect=fake_graph)
        self.build = self.builder.start()
        self.addCleanup(self.builder.stop)

    def loaders(self, **kwargs):
        config = dict(dataset_array=records(), root=self.root, target="target",
                      n_train=6, n_val=2, n_test=2, batch_size=4, workers=0,
                      euclidean=True, keep_data_order=True)
        config.update(kwargs)
        return data.get_train_val_loaders(**config)

    def test_training_only_normalization_and_locked_split(self):
        train, val, test, mean, std = self.loaders(normalize=True)
        self.assertEqual(mean, 3.5)
        self.assertAlmostEqual(std, float(np.std(np.arange(1, 7), ddof=1)))
        self.assertEqual(sum(batch.y.numel() for batch in train), 6)
        self.assertEqual(sum(batch.y.numel() for batch in val), 2)
        self.assertEqual(sum(batch.y.numel() for batch in test), 2)
        self.assertEqual(tuple(next(iter(test)).y.shape), (1,))
        self.assertEqual(train.dataset.ids, [f"test-{i}" for i in range(6)])
        changed = records()
        changed[8]["target"] = 1e8
        _, _, changed_test, second_mean, second_std = self.loaders(dataset_array=changed, normalize=True)
        self.assertEqual((mean, std), (second_mean, second_std))
        self.assertEqual(changed_test.dataset[0].label.item(), 1e8)
        self.loaders(keep_data_order=False)
        path = self.root / "ids_train_val_test.json"
        original = path.read_bytes()
        self.loaders(split_seed=999, keep_data_order=True)
        self.assertEqual(original, path.read_bytes())
        conflicting = json.loads(original)
        conflicting["id_train"][0], conflicting["id_test"][0] = (
            conflicting["id_test"][0], conflicting["id_train"][0])
        external = self.root / "external.json"
        external.write_text(json.dumps(conflicting), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Split mismatch"):
            self.loaders(split_file=external)
        self.assertEqual(original, path.read_bytes())

    def test_cache_reuse_and_target_isolation(self):
        first = self.loaders()[0].dataset
        calls = self.build.call_count
        self.assertEqual(first.cache_key, self.loaders()[0].dataset.cache_key)
        self.assertEqual(calls, self.build.call_count)
        self.assertNotEqual(first.cache_key, self.loaders(cutoff=3.5)[0].dataset.cache_key)
        changed = records()
        for row in changed:
            row["other_target"] = row["target"] + 100.
        other = self.loaders(dataset_array=changed, target="other_target")[0].dataset
        self.assertNotEqual(first.cache_key, other.cache_key)
        self.assertEqual(other[0].label.item(), 101.)


if __name__ == "__main__":
    unittest.main()
