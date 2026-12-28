import pytest
import torch

from nopde.models.operator import build_model, count_parameters
from nopde.models.spectral_conv import SpectralConv1d, SpectralConv2d
from nopde.utils.config import load_config


def cfg(name="fno", pde="burgers", extra=()):
    return load_config(None, [f"pde={pde}", f"model.name={name}", "model.width=8",
                              "model.modes=6", "model.n_layers=2", "model.depth=2", *extra])


def smooth(batch, n, ndim):
    x = 2 * torch.pi * torch.arange(n, dtype=torch.float32) / n
    if ndim == 1:
        return torch.stack([torch.sin((i + 1) * x) for i in range(batch)])
    return torch.stack([torch.sin((i + 1) * x)[:, None] * torch.cos(x)[None, :]
                        for i in range(batch)])


@pytest.mark.parametrize("name", ["fno", "cnn", "unet"])
@pytest.mark.parametrize("pde, ndim", [("burgers", 1), ("navier_stokes", 2)])
def test_shapes_and_hard_initial_condition(name, pde, ndim):
    torch.manual_seed(0)
    model = build_model(cfg(name, pde))
    u = smooth(2, 16, ndim)
    nu = torch.tensor([0.05, 0.1])
    assert model(u, nu, torch.ones(2)).shape == u.shape
    torch.testing.assert_close(model(u, nu, torch.zeros(2)), u)


@pytest.mark.parametrize("cls, ndim", [(SpectralConv1d, 1), (SpectralConv2d, 2)])
def test_spectral_conv_is_resolution_invariant(cls, ndim):
    torch.manual_seed(0)
    layer = cls(1, 2, 6)
    coarse = layer(smooth(2, 32, ndim)[:, None])
    fine = layer(smooth(2, 64, ndim)[:, None])
    nested = fine[(..., *([slice(None, None, 2)] * ndim))]
    torch.testing.assert_close(nested, coarse, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cls, ndim", [(SpectralConv1d, 1), (SpectralConv2d, 2)])
def test_too_many_modes_is_an_error(cls, ndim):
    with pytest.raises(ValueError):
        cls(1, 1, 9)(torch.zeros(1, 1, *([16] * ndim)))


@pytest.mark.parametrize("name", ["fno", "cnn", "unet"])
def test_translation_equivariance_without_grid(name):
    torch.manual_seed(0)
    model = build_model(cfg(name))
    u, nu, d = torch.randn(2, 32), torch.full((2,), 0.1), torch.ones(2)
    shift = 4  # a multiple of 2**depth for the U-Net
    torch.testing.assert_close(model(u.roll(shift, -1), nu, d), model(u, nu, d).roll(shift, -1),
                               atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", ["cnn", "unet"])
def test_parameter_matching(name):
    target = 100_000
    model = build_model(cfg(name, extra=[f"model.match_params={target}"]))
    assert abs(count_parameters(model) - target) / target < 0.1
