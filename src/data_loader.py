"""Data loading interfaces for multi-view images and camera poses."""

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset


class MultiViewDataset(Dataset):
    """Dataset interface for multi-view images and camera poses.

    LLFF and Blender readers are not implemented yet.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        downsample: int = 1,
        hold_every: int = 8,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.downsample = downsample
        self.hold_every = hold_every
        self.images, self.poses, self.intrinsics = self._load_data()

    def _load_data(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load images, camera poses and intrinsics from a supported dataset."""
        raise NotImplementedError(
            "LLFF/Blender dataset loading is not implemented. Add a dataset reader before training."
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        return {
            "image": self.images[idx],
            "pose": self.poses[idx],
            "intrinsics": self.intrinsics,
        }


def create_dataloader(
    data_dir: str,
    batch_size: int = 4,
    num_workers: int = 4,
    **kwargs,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for a supported multi-view dataset."""
    dataset = MultiViewDataset(data_dir, **kwargs)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=kwargs.get("split", "train") == "train",
        num_workers=num_workers,
    )
