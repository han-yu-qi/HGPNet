"""Small end-to-end training/checkpoint smoke test without dataset downloads."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import StructureDataset
from train_prop import train_pyg
from fixtures import mapped_crystal


def graph(index):
    result = mapped_crystal()
    result.x = torch.full((4, 92), float(index) / 10.)
    result.y = torch.tensor(float(index))
    result.label = torch.tensor(float(index))
    return result


def loader(indices, batch_size):
    graphs = [graph(index) for index in indices]
    dataset = StructureDataset(graphs, [f"smoke-{index}" for index in indices], indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


class TrainingSmokeTest(unittest.TestCase):
    def test_train_checkpoint_and_evaluate(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {
                "output_dir": directory, "epochs": 1, "batch_size": 2,
                "scheduler": "none", "warmup_steps": 0, "progress": False,
                "euclidean": True, "write_predictions": True,
                "model": {
                    "name": "hgpnet", "euclidean": True, "hypergraph": True,
                    "architecture": "hgpnet",
                    "fc_features": 32, "output_dim": 16,
                    "triplet_channels": 4, "four_body_channels": 2,
                    "fourier_frequencies": 4, "triplet_rbf_bins": 8,
                    "triplet_rbf_max": 4., "hyper_budget_ratio": 1.,
                },
            }
            loaders = (
                loader([0, 1, 2, 3], 2), loader([4], 1), loader([5], 1), 0.0, 1.0
            )
            mae = train_pyg(config, train_val_test_loaders=loaders)
            self.assertTrue(torch.isfinite(torch.tensor(mae)))
            output = Path(directory)
            best = output / "checkpoints" / "best.pt"
            self.assertTrue(best.is_file())
            self.assertTrue((output / "hgpnet_formation_energy_peratom_test_predictions.csv").is_file())
            metrics = json.loads((output / "test_metrics.json").read_text(encoding="utf-8"))
            self.assertIn("test_mae", metrics)
            evaluation = train_pyg(
                config, checkpoint=best, testing=True, train_val_test_loaders=loaders
            )
            self.assertAlmostEqual(evaluation, mae, places=6)


if __name__ == "__main__":
    unittest.main()
