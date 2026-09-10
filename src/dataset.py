"""Paired Sentinel-1/Sentinel-2 dataset loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


DEFAULT_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


class RiceDataset(Dataset):
    """Load paired radar and optical images described by a CSV row."""

    def __init__(self, csv_file, s1_dir, s2_dir, transform=None):
        self.csv_file = Path(csv_file)
        self.s1_dir = Path(s1_dir)
        self.s2_dir = Path(s2_dir)
        self.transform = transform or DEFAULT_TRANSFORM

        if not self.csv_file.is_file():
            raise FileNotFoundError(f"CSV file not found: {self.csv_file}")
        for label, directory in (("Sentinel-1", self.s1_dir), ("Sentinel-2", self.s2_dir)):
            if not directory.is_dir():
                raise FileNotFoundError(f"{label} image directory not found: {directory}")

        self.df = pd.read_csv(self.csv_file)
        if "is_rice" in self.df.columns:
            self.label_column = "is_rice"
        elif "label" in self.df.columns:
            self.label_column = "label"
        else:
            raise ValueError("CSV must contain an 'is_rice' or 'label' column")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = int(row[self.label_column])
        candidates = [f"{label}_{idx}.jpg"]
        if "year" in self.df.columns and pd.notna(row["year"]):
            candidates.insert(0, f"{label}_{int(row['year'])}_{idx}.jpg")

        s1_path = self._find_path(self.s1_dir, candidates)
        s2_path = self._find_path(self.s2_dir, candidates)
        missing = []
        if s1_path is None:
            missing.append(f"Sentinel-1 in {self.s1_dir}")
        if s2_path is None:
            missing.append(f"Sentinel-2 in {self.s2_dir}")
        if missing:
            raise FileNotFoundError(
                f"Missing paired image(s) for row {idx}: {', '.join(missing)}; "
                f"tried {candidates}"
            )

        img_s1 = Image.open(s1_path).convert("RGB")
        img_s2 = Image.open(s2_path).convert("RGB")

        # Apply identical random augmentation parameters to both modalities.
        seed = torch.randint(0, 2**32, (1,)).item()
        torch.manual_seed(seed)
        img_s1 = self.transform(img_s1)
        torch.manual_seed(seed)
        img_s2 = self.transform(img_s2)

        return {
            "s1": img_s1,
            "s2": img_s2,
            "label": torch.tensor(label, dtype=torch.long),
        }

    @staticmethod
    def _find_path(directory: Path, candidates: list[str]) -> Path | None:
        for name in candidates:
            path = directory / name
            if path.is_file():
                return path
        return None
