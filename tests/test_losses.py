import numpy as np
import torch

from nopde.losses import (burgers_residual, navier_stokes_residual, physics_loss,
                          relative_l2, spectral_resample)
from nopde.models.operator import build_model
from nopde.solvers.burgers import burgers_rhs
from nopde.solvers.initial_conditions import random_field_1d, random_field_2d
from nopde.solvers.navier_stokes import ns_rhs, standard_forcing
from nopde.utils.config import load_config

L = 2 * np.pi


def test_relative_l2():
    target = torch.ones(2, 4)
    pred = torch.stack([torch.ones(4), 2 * torch.ones(4)])
    torch.testing.assert_close(relative_l2(pred, target), torch.tensor([0.0, 1.0]))


def test_burgers_residual_vanishes_for_solver_rhs():
    u = random_field_1d(np.random.default_rng(0), 3, 64, 8, 2.0, 1.0)
    nu = np.array([0.05, 0.1, 0.2])
    res = burgers_residual(torch.from_numpy(u), torch.from_numpy(burgers_rhs(u, nu, L)),
                           torch.from_numpy(nu), L)
    assert res.abs().max() < 1e-10


def test_navier_stokes_residual_vanishes_for_solver_rhs():
    w = random_field_2d(np.random.default_rng(0), 2, 32, 6, 2.0, 1.0)
    nu = np.array([0.01, 0.02])
    f = standard_forcing(32, L, 0.1)
    res = navier_stokes_residual(
        torch.from_numpy(w), torch.from_numpy(ns_rhs(w, nu, L, f)),
        torch.from_numpy(nu), L, torch.from_numpy(f))
    assert res.abs().max() < 1e-10


def test_resample_round_trip():
    u = torch.from_numpy(random_field_2d(np.random.default_rng(0), 2, 32, 6, 2.0, 1.0))
    torch.testing.assert_close(spectral_resample(spectral_resample(u, 64, 2), 32, 2), u)


def test_forward_mode_time_derivative_and_gradients():
    torch.manual_seed(0)
    cfg = load_config(None, ["model.width=8", "model.modes=6", "model.n_layers=2"])
    model = build_model(cfg).double()
    u = torch.from_numpy(random_field_1d(np.random.default_rng(1), 2, 32, 4, 2.0, 1.0))
    nu = torch.tensor([0.1, 0.1], dtype=torch.float64)
    d = torch.tensor([0.3, 0.7], dtype=torch.float64)
    _, exact = torch.func.jvp(lambda s: model(u, nu, s), (d,), (torch.ones_like(d),))
    eps = 1e-6
    numeric = (model(u, nu, d + eps) - model(u, nu, d - eps)) / (2 * eps)
    torch.testing.assert_close(exact, numeric, atol=1e-6, rtol=1e-5)
    physics_loss(model, u, nu, d, pde="burgers", length=L).backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
