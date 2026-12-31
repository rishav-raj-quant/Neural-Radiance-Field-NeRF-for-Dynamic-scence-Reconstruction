"""Core static NeRF and DynamicNeRF-style model components."""

import math
from typing import Tuple

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Encode coordinates with sine and cosine frequency features."""

    def __init__(self, num_freqs: int = 10, include_input: bool = True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.register_buffer(
            "freq_bands",
            torch.linspace(0, num_freqs - 1, num_freqs) * math.pi,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the input and its positional frequency features."""
        encoded = [x] if self.include_input else []

        for freq in self.freq_bands:
            encoded.append(torch.sin(freq * x))
            encoded.append(torch.cos(freq * x))

        return torch.cat(encoded, dim=-1)


class NeRF(nn.Module):
    """MLP that predicts RGB and density from positions and view directions."""

    def __init__(
        self,
        pos_freqs: int = 10,
        dir_freqs: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 8,
    ):
        super().__init__()
        self.pos_encoding = PositionalEncoding(pos_freqs)
        self.dir_encoding = PositionalEncoding(dir_freqs)

        pos_dim = 3 + 2 * 3 * pos_freqs
        dir_dim = 3 + 2 * 3 * dir_freqs

        layers = []
        in_dim = pos_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU()])
            in_dim = hidden_dim

        self.main_mlp = nn.Sequential(*layers)
        self.sigma_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
        self.color_mlp = nn.Sequential(
            nn.Linear(hidden_dim + dir_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
            nn.Sigmoid(),
        )

    def forward(
        self,
        pos: torch.Tensor,
        direction: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict RGB and density for sampled 3D positions."""
        pos_encoded = self.pos_encoding(pos)
        dir_encoded = self.dir_encoding(direction)
        features = self.main_mlp(pos_encoded)
        sigma = self.sigma_head(features)
        color_input = torch.cat([features, dir_encoded], dim=-1)
        rgb = self.color_mlp(color_input)
        return rgb, sigma


class DynamicNeRF(nn.Module):
    """Static NeRF with a time-conditioned displacement prediction head."""

    def __init__(
        self,
        pos_freqs: int = 10,
        dir_freqs: int = 4,
        time_freqs: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 8,
    ):
        super().__init__()
        self.static_nerf = NeRF(pos_freqs, dir_freqs, hidden_dim, num_layers)
        self.time_encoding = PositionalEncoding(time_freqs)

        time_dim = 1 + 2 * time_freqs
        self.deformation_mlp = nn.Sequential(
            nn.Linear(hidden_dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        pos: torch.Tensor,
        direction: torch.Tensor,
        time: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict RGB, density and a displacement vector for each sample."""
        rgb, sigma = self.static_nerf(pos, direction)
        pos_encoded = self.static_nerf.pos_encoding(pos)
        features = self.static_nerf.main_mlp(pos_encoded)
        time_encoded = self.time_encoding(time)
        deformation_input = torch.cat([features, time_encoded], dim=-1)
        deformation = self.deformation_mlp(deformation_input)
        return rgb, sigma, deformation
