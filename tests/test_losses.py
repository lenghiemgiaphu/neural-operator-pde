from pathlib import Path

import numpy as np
import torch

from nopde.losses import (burgers_residual, navier_stokes_residual, physics_loss,
                          relative_l2, spectral_resample)
from nopde.models.operator import build_model
from nopde.solvers.burgers import burgers_rhs, solve_burgers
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


def test_navier_stokes_residual_matches_analytic_value():
    x = torch.arange(32, dtype=torch.float64) * L / 32
    x, y = torch.meshgrid(x, x, indexing="ij")
    w = torch.cos(x) + torch.cos(2 * y)
    nu = torch.tensor([0.1], dtype=torch.float64)
    expected = -1.5 * torch.sin(x) * torch.sin(2 * y) + 0.1 * (torch.cos(x) + 4 * torch.cos(2 * y))
    res = navier_stokes_residual(w[None], torch.zeros_like(w)[None], nu, L)
    torch.testing.assert_close(res[0], expected)


def test_physics_loss_is_zero_for_an_exact_solution_operator():
    x = torch.arange(32, dtype=torch.float64) * L / 32
    x, y = torch.meshgrid(x, x, indexing="ij")
    w0 = (torch.cos(2 * x) * torch.cos(2 * y)).expand(2, 32, 32)
    nu = torch.tensor([0.05, 0.1], dtype=torch.float64)
    d = torch.tensor([0.3, 0.7], dtype=torch.float64)

    def taylor_green(w, nu, delta):
        return w * torch.exp(-8 * nu * delta)[:, None, None]

    def frozen(w, nu, delta):
        return w + 0 * delta[:, None, None]

    assert physics_loss(taylor_green, w0, nu, d, pde="navier_stokes", length=L) < 1e-20
    assert physics_loss(frozen, w0, nu, d, pde="navier_stokes", length=L) > 0.5


def test_residual_of_reference_solution_is_small_on_the_physics_grid():
    # Regression for docs/audit.md #1, at the lowest training viscosity.
    n = load_config(Path(__file__).parents[1] / "configs/burgers_fno_physics.yaml")[
        "train"]["physics_resolution"]
    u0 = random_field_1d(np.random.default_rng(3), 16, 1024, 8, 2.0, 1.0)
    u = solve_burgers(u0, 0.05, length=L, dt=2e-3, dt_save=0.2, n_snapshots=4)[:, 1:]
    u = u.reshape(-1, 1024)
    u_t = burgers_rhs(u, 0.05, L)
    a, b = (torch.from_numpy(v[:, :: 1024 // n].copy()) for v in (u, u_t))
    res = burgers_residual(a, b, torch.full((len(a),), 0.05, dtype=a.dtype), L)
    assert (res.pow(2).mean(1) / b.pow(2).mean(1)).mean() < 0.02
