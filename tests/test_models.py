from pathlib import Path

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
@pytest.mark.parametrize("pde, ndim", [("burgers", 1), ("navier_stokes", 2)])
def test_translation_equivariance_without_grid(name, pde, ndim):
    torch.manual_seed(0)
    model = build_model(cfg(name, pde))
    u, nu, d = torch.randn(2, *[32] * ndim), torch.full((2,), 0.1), torch.ones(2)
    axes, shift = (-2, -1)[-ndim:], (4, 8)[:ndim]  # multiples of 2**depth for the U-Net
    torch.testing.assert_close(model(u.roll(shift, axes), nu, d),
                               model(u, nu, d).roll(shift, axes), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", ["cnn", "unet"])
@pytest.mark.parametrize("pde", ["burgers", "navier_stokes"])
def test_parameter_matching(name, pde):
    target = 100_000
    model = build_model(cfg(name, pde, extra=[f"model.match_params={target}"]))
    assert abs(count_parameters(model) - target) / target < 0.1


def test_spectral_conv_2d_uses_its_own_weights_for_negative_kx():
    x = 2 * torch.pi * torch.arange(16) / 16
    wave = torch.sin(x[:, None] - x[None, :])[None, None]  # stored as kx = -1, ky = +1
    torch.manual_seed(0)
    layer = SpectralConv2d(1, 1, 4)
    with torch.no_grad():
        layer.weight_pos.zero_()
        assert layer(wave).abs().max() > 0.01
        layer.weight_neg.zero_()
        assert layer(wave).abs().max() == 0


@pytest.mark.parametrize("name", ["fno", "cnn", "unet"])
def test_output_depends_on_viscosity(name):
    torch.manual_seed(0)
    model = build_model(cfg(name))
    u, d = smooth(1, 32, 1), torch.ones(1)
    assert not torch.allclose(model(u, torch.tensor([0.05]), d), model(u, torch.tensor([0.2]), d))


def test_grid_channels_are_periodic():
    model = build_model(cfg(pde="navier_stokes", extra=["model.use_grid=true"]))
    seen = []
    model.backbone.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    model(smooth(1, 16, 2), torch.tensor([0.01]), torch.ones(1))
    x = 2 * torch.pi * torch.arange(16) / 16
    x, y = torch.meshgrid(x, x, indexing="ij")
    torch.testing.assert_close(seen[0][0, 3:], torch.stack([x.sin(), x.cos(), y.sin(), y.cos()]))


def test_configured_cnn_sees_the_whole_training_grid():
    # Regression for docs/audit.md #3.
    c = load_config(Path(__file__).parents[1] / "configs/burgers_cnn.yaml")
    torch.manual_seed(0)
    model = build_model(c).double()
    u = torch.randn(1, c["train"]["resolution"], dtype=torch.float64, requires_grad=True)
    one = torch.ones(1, dtype=torch.float64)
    model(u, 0.1 * one, one)[0, 0].backward()
    assert (u.grad != 0).all()


@pytest.mark.parametrize("prefix", ["burgers", "ns"])
def test_configured_baselines_match_the_fno_parameter_count(prefix):
    configs = Path(__file__).parents[1] / "configs"
    fno, cnn, unet = (count_parameters(build_model(load_config(configs / f"{prefix}_{m}.yaml")))
                      for m in ("fno", "cnn", "unet"))
    assert abs(cnn / fno - 1) < 0.1 and abs(unet / fno - 1) < 0.1


@pytest.mark.parametrize("name", ["fno", "cnn", "unet"])
def test_model_can_overfit_one_small_batch(name):
    torch.manual_seed(0)
    model = build_model(cfg(name, extra=["model.width=16"]))
    x = 2 * torch.pi * torch.arange(32) / 32
    phase = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    u, target = torch.sin(x + phase), torch.sin(x + phase - 0.8) + 0.3 * torch.sin(2 * (x + phase))
    nu, delta = torch.full((4,), 0.1), torch.ones(4)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(200):
        loss = (model(u, nu, delta) - target).norm() / target.norm()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss < 0.05
