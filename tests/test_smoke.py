import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from src.dataset import RiceDataset
from src.model import DualStreamRiceModel


class RiceDatasetTests(unittest.TestCase):
    def test_missing_pair_raises_instead_of_creating_placeholder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "labels.csv"
            s1_dir = root / "s1"
            s2_dir = root / "s2"
            s1_dir.mkdir()
            s2_dir.mkdir()
            pd.DataFrame([{"label": 1, "year": 2019}]).to_csv(csv_path, index=False)
            dataset = RiceDataset(csv_path, s1_dir, s2_dir)
            with self.assertRaisesRegex(FileNotFoundError, "Missing paired image"):
                dataset[0]


class ModelShapeTests(unittest.TestCase):
    def test_batch_sizes_one_and_two(self):
        model = DualStreamRiceModel(pretrained=False).eval()
        with torch.no_grad():
            for batch_size in (1, 2):
                s1 = torch.randn(batch_size, 3, 64, 64)
                s2 = torch.randn(batch_size, 3, 64, 64)
                self.assertEqual(model(s1, s2).shape, (batch_size, 2))


if __name__ == "__main__":
    unittest.main()
