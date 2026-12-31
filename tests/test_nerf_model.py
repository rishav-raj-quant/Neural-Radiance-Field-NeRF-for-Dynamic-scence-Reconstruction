import torch

from src.models.nerf import DynamicNeRF, NeRF, PositionalEncoding


def test_positional_encoding_shape():
    encoder = PositionalEncoding(num_freqs=4)
    values = torch.randn(6, 3)

    encoded = encoder(values)

    assert encoded.shape == (6, 3 + 2 * 3 * 4)


def test_static_nerf_output_shapes_and_ranges():
    model = NeRF(pos_freqs=4, dir_freqs=2, hidden_dim=32, num_layers=2)
    positions = torch.randn(6, 3)
    directions = torch.randn(6, 3)

    rgb, density = model(positions, directions)

    assert rgb.shape == (6, 3)
    assert density.shape == (6, 1)
    assert torch.all((rgb >= 0) & (rgb <= 1))
    assert torch.all(density >= 0)


def test_dynamic_nerf_returns_deformation():
    model = DynamicNeRF(
        pos_freqs=4,
        dir_freqs=2,
        time_freqs=3,
        hidden_dim=32,
        num_layers=2,
    )
    positions = torch.randn(5, 3)
    directions = torch.randn(5, 3)
    times = torch.rand(5, 1)

    rgb, density, deformation = model(positions, directions, times)

    assert rgb.shape == (5, 3)
    assert density.shape == (5, 1)
    assert deformation.shape == (5, 3)
