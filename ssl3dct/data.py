"""PyTorch datasets over the patches written by scripts/prepare_data.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def to_tensor(patch: np.ndarray) -> torch.Tensor:
    """uint8 (D, H, W) -> float tensor (1, D, H, W) in [0, 1]."""
    return torch.from_numpy(patch).float().div_(255.0).unsqueeze(0)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random flips along each axis and a random 90-degree turn in the axial plane.

    These keep the anatomy realistic (a nodule flipped left-right is still a nodule)
    and give the small labelled set more variety. Uses torch's random generator,
    which PyTorch seeds differently in each DataLoader worker.
    """
    for axis in (1, 2, 3):
        if torch.rand(()) < 0.5:
            x = torch.flip(x, dims=(axis,))
    return torch.rot90(x, k=int(torch.randint(4, ())), dims=(1, 2))


def patient_splits(processed_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(processed_dir) / "patients.csv")


class CropDataset(Dataset):
    """Unlabelled random crops for self-supervised pretraining.

    Only crops of patients in `splits` are used. Pretraining on train patients
    only means the model has never seen a test patient, not even without labels.
    """

    def __init__(self, processed_dir: str | Path, splits=("train",), augment_data: bool = True):
        processed_dir = Path(processed_dir)
        patients = patient_splits(processed_dir)
        ids = patients.loc[patients["split"].isin(splits), "patient_id"]
        crops = []
        for pid in ids:
            with np.load(processed_dir / "patients" / f"{pid}.npz", allow_pickle=True) as d:
                if len(d["crops"]):
                    crops.append(d["crops"])
        self.crops = np.concatenate(crops)
        self.augment = augment_data

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        x = to_tensor(self.crops[i])
        return augment(x) if self.augment else x


class NoduleDataset(Dataset):
    """Labelled nodule patches of one split, optionally a stratified fraction of them.

    `label_fraction` keeps e.g. 10% of the training nodules (the same share of
    benign and malignant), to measure how the model does with few labels.
    `seed` only decides which nodules are kept.
    """

    def __init__(self, processed_dir: str | Path, split: str, label_fraction: float = 1.0,
                 augment_data: bool = False, seed: int = 0):
        processed_dir = Path(processed_dir)
        table = pd.read_csv(processed_dir / "nodules.csv")
        table = table[table["split"] == split]
        if label_fraction < 1.0:
            table = stratified_subset(table, label_fraction, seed)

        patches, tables = [], []
        for pid, rows in table.groupby("patient_id"):
            with np.load(processed_dir / "patients" / f"{pid}.npz", allow_pickle=True) as d:
                patches.append(d["nodules"][rows["index"].to_numpy()])
            tables.append(rows)
        self.patches = np.concatenate(patches)
        # Row i of `table` describes patch i (same order), e.g. for picking label subsets.
        self.table = pd.concat(tables).reset_index(drop=True)
        self.labels = self.table["label"].to_numpy().astype(np.float32)
        self.augment = augment_data

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = to_tensor(self.patches[i])
        if self.augment:
            x = augment(x)
        return x, torch.tensor(self.labels[i])


def stratified_subset(table: pd.DataFrame, fraction: float, seed: int = 0) -> pd.DataFrame:
    """Keep `fraction` of each class (at least one nodule per class)."""
    parts = []
    for _, rows in table.groupby("label"):
        n = max(1, int(round(fraction * len(rows))))
        parts.append(rows.sample(n=n, random_state=seed))
    return pd.concat(parts).sort_index()
