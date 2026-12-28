import numpy as np

from nopde.solvers.navier_stokes import ns_rhs, solve_navier_stokes, velocity
from nopde.solvers.spectral import grid

L = 2 * np.pi


def mesh(n):
    x = grid(n, L)
    return np.meshgrid(x, x, indexing="ij")


def test_taylor_green_decay():
    # Advection vanishes identically here: this only checks diffusion and layout.
    x, y = mesh(48)
    nu, k = 0.05, 2
    w0 = -2 * k * np.cos(k * x) * np.cos(k * y)
    sol = solve_navier_stokes(w0, nu, length=L, dt=0.01, dt_save=0.5, n_snapshots=3)[0]
    np.testing.assert_allclose(sol[-1], w0 * np.exp(-2 * nu * k**2 * 1.0), atol=1e-10)
    u, v = velocity(w0, L)
    np.testing.assert_allclose(u, np.cos(k * x) * np.sin(k * y), atol=1e-12)
    np.testing.assert_allclose(v, -np.sin(k * x) * np.cos(k * y), atol=1e-12)


def test_advection_term_matches_analytic_value():
    x, y = mesh(32)
    w = np.cos(x) + np.cos(2 * y)
    np.testing.assert_allclose(ns_rhs(w, 0.0, L), 1.5 * np.sin(x) * np.sin(2 * y), atol=1e-12)


def test_manufactured_solution_converges():
    x, y = mesh(32)
    nu = 0.05
    shape = np.cos(x) + np.cos(2 * y)
    advect = 1.5 * np.sin(x) * np.sin(2 * y)  # -(u . grad w) for amplitude 1
    lap = -np.cos(x) - 4 * np.cos(2 * y)

    def amp(t):
        return 1 + 0.5 * np.sin(3 * t)

    def forcing(t):
        return 1.5 * np.cos(3 * t) * shape - amp(t) ** 2 * advect - nu * amp(t) * lap

    errors = []
    for dt in (0.05, 0.025, 0.0125):
        sol = solve_navier_stokes(shape, nu, length=L, dt=dt, dt_save=1.0,
                                  n_snapshots=2, forcing=forcing)[0, -1]
        errors.append(np.abs(sol - amp(1.0) * shape).max())
    assert errors[-1] < 1e-6, errors
    assert np.all(np.log2(np.array(errors[:-1]) / np.array(errors[1:])) > 3.5), errors


def test_advection_ignores_modes_above_the_dealiasing_cutoff():
    x, y = mesh(16)  # keeps |m| <= 5
    w = np.cos(6 * x) + np.cos(7 * y)
    np.testing.assert_allclose(ns_rhs(w, 0.0, L), 0.0, atol=1e-12)
