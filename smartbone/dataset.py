"""Torch dataset over prepared .npz samples (ap, lat, label)."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from smartbone.drr import augment_xray


def list_samples(root, split):
    return sorted(Path(root, split).glob("*.npz"))


class BiplanarDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.files = list_samples(root, split)
        if not self.files:
            raise FileNotFoundError(f"No samples in {Path(root, split)} - run prepare_data.py first")
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        ap, lat, y = d["ap"].astype(np.float32), d["lat"].astype(np.float32), d["label"]
        if self.augment:
            # drawn from torch's RNG, so `train.py --seed` also fixes the augmentation
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
            ap, lat = augment_xray(ap, rng), augment_xray(lat, rng)
        return (torch.from_numpy(ap.astype(np.float32))[None],
                torch.from_numpy(lat.astype(np.float32))[None],
                torch.from_numpy(y.astype(np.float32))[None])
