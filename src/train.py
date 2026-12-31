"""Training scaffold for NeRF models on multi-view datasets."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim


def parse_args():
    """Parse command-line options for a future training implementation."""
    parser = argparse.ArgumentParser(description="Train a NeRF model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the dataset")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoints",
        help="Directory for model checkpoints",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["static", "dynamic"],
        default="static",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


class Trainer:
    """Training scaffold; the ray-sampling and rendering loop is not implemented."""

    def __init__(self, model, device, lr=1e-3):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def train_epoch(self, dataloader):
        """Run one epoch once the NeRF rendering objective is implemented."""
        raise NotImplementedError(
            "Ray sampling, volume rendering and the NeRF reconstruction loss are not implemented yet."
        )

    def save_checkpoint(self, path, epoch):
        """Save model and optimizer state."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            checkpoint_path,
        )


def main():
    """Fail clearly until the dataset and training pipeline are ready."""
    parse_args()
    raise SystemExit(
        "Training is not implemented yet. Add a dataset reader, ray sampling, "
        "volume rendering and a reconstruction loss before running training."
    )


if __name__ == "__main__":
    main()
