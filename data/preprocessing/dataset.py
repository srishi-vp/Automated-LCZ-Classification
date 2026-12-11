
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class So2SatDataset(Dataset):

    def __init__(self, split="training", data_dir=None):

        if split not in ["training", "validation", "testing"]:
            raise ValueError("Invalid dataset split")

        project_root = Path(__file__).resolve().parents[2]

        self.data_dir = (
            Path(data_dir) if data_dir
            else project_root / "data" / "raw" / "v4"
        )

        self.h5_path = self.data_dir / f"{split}.h5"

        stats_dir = project_root / "data" / "processed"

        with open(stats_dir / "sen1_normalization.json") as f:
            self.sen1_stats = json.load(f)

        with open(stats_dir / "sen2_normalization.json") as f:
            self.sen2_stats = json.load(f)

        self.file = None

        with h5py.File(self.h5_path, "r") as h5:
            self.length = h5["label"].shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, index):

        if self.file is None:
            self.file = h5py.File(self.h5_path, "r")

        sen1 = np.asarray(self.file["sen1"][index], dtype=np.float32)
        sen2 = np.asarray(self.file["sen2"][index], dtype=np.float32)
        label = np.asarray(self.file["label"][index])

        if not np.isfinite(sen1).all() or not np.isfinite(sen2).all():
            raise ValueError(f"Invalid sensor values at index {index}")

        if not np.isfinite(label).all():
            raise ValueError(f"Invalid label at index {index}")

        label = label.argmax()

        sen1_mean = np.asarray(self.sen1_stats["mean"], dtype=np.float32)
        sen1_std = np.asarray(self.sen1_stats["std"], dtype=np.float32)
        sen2_mean = np.asarray(self.sen2_stats["mean"], dtype=np.float32)
        sen2_std = np.asarray(self.sen2_stats["std"], dtype=np.float32)

        sen1 = (sen1 - sen1_mean) / sen1_std
        sen2 = (sen2 - sen2_mean) / sen2_std

        # HWC to CHW for PyTorch models
        sen1 = np.transpose(sen1, (2, 0, 1))
        sen2 = np.transpose(sen2, (2, 0, 1))

        return {
            "sen1": torch.from_numpy(sen1.copy()),
            "sen2": torch.from_numpy(sen2.copy()),
            "label": torch.tensor(label, dtype=torch.long)
        }

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def __del__(self):
        self.close()
