import numpy as np
import pytest

from nopde.solvers.burgers import burgers_rhs, solve_burgers
from nopde.solvers.cole_hopf import cole_hopf
from nopde.solvers.spectral import grid

L = 2 * np.pi


def u_initial(n):
    x = grid(n, L)
    return np.sin(x) + 0.5 * np.cos(2 * x)


@pytest.mark.parametrize("nu", [0.1, 0.3])
def test_matches_cole_hopf(nu):
    u0 = u_initial(256)
    num = solve_burgers(u0, nu, length=L, dt=2e-3, dt_save=0.5, n_snapshots=3)[0]
    for i, t in enumerate((0.5, 1.0), start=1):
        np.testing.assert_allclose(num[i], cole_hopf(u0, nu, t, L), atol=1e-8)


def test_temporal_order_is_four():
    u0 = u_initial(128)

    def run(dt):
        return solve_burgers(u0, 0.1, length=L, dt=dt, dt_save=1.0, n_snapshots=2)[0, -1]

    reference = run(1 / 640)
    errors = [np.linalg.norm(run(dt) - reference) for dt in (0.05, 0.025, 0.0125)]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 3.5), (errors, orders)


def test_spatial_error_decays_spectrally():
    def run(n):
        sol = solve_burgers(u_initial(n), 0.1, length=L, dt=1e-3, dt_save=1.0, n_snapshots=2)
        return sol[0, -1, :: n // 32]

    reference = run(512)
    errors = [np.abs(run(n) - reference).max() for n in (32, 64, 128)]
    assert errors[1] < 0.2 * errors[0] and errors[2] < 0.05 * errors[1], errors


def test_mean_conserved_and_energy_decays():
    sol = solve_burgers(u_initial(128) + 0.3, 0.1, length=L, dt=2e-3, dt_save=0.2,
                        n_snapshots=11)[0]
    np.testing.assert_allclose(sol.mean(axis=1), 0.3, atol=1e-12)
    assert np.all(np.diff((sol**2).mean(axis=1)) < 0)


def test_batch_equals_single():
    u0 = np.stack([u_initial(64), -u_initial(64)])
    kw = dict(length=L, dt=5e-3, dt_save=0.1, n_snapshots=3)
    batch = solve_burgers(u0, np.array([0.1, 0.2]), **kw)
    np.testing.assert_allclose(batch[1], solve_burgers(u0[1], 0.2, **kw)[0], atol=1e-13)


def test_rhs_matches_analytic_value():
    x = grid(32, L)
    expected = -np.sin(x) * np.cos(x) - 0.3 * np.sin(x)
    np.testing.assert_allclose(burgers_rhs(np.sin(x), 0.3, L), expected, atol=1e-12)


def test_nonlinear_term_is_dealiased():
    # n = 32 keeps |m| <= 10. Squaring mode 10 or 15 creates only modes outside that
    # band; without the filter they fold back onto modes 12 and 2.
    x = grid(32, L)
    for m in (10, 15):
        np.testing.assert_allclose(burgers_rhs(np.cos(m * x), 0.0, L), 0.0, atol=1e-12)
