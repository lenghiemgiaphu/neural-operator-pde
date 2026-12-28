import numpy as np
import pytest

from nopde.solvers.initial_conditions import random_field_1d, random_field_2d
from nopde.solvers.spectral import derivative_1d, grid, max_dealiased_mode

L = 2 * np.pi


def test_derivative_of_fourier_mode_is_exact():
    x = grid(32, L)
    np.testing.assert_allclose(derivative_1d(np.sin(3 * x), L), 3 * np.cos(3 * x), atol=1e-12)
    np.testing.assert_allclose(derivative_1d(np.sin(3 * x), L, 2), -9 * np.sin(3 * x), atol=1e-12)


@pytest.mark.parametrize("n", [32, 48, 64, 65])
def test_quadratic_aliases_stay_outside_kept_band(n):
    k = max_dealiased_mode(n)
    assert 3 * k < n and 3 * (k + 1) >= n


@pytest.mark.parametrize("fn, step", [(random_field_1d, (slice(None, None, 2),)),
                                      (random_field_2d, (slice(None, None, 2),) * 2)])
def test_random_field_is_the_same_function_on_any_grid(fn, step):
    coarse = fn(np.random.default_rng(0), 3, 32, 6, 2.0, 1.0)
    fine = fn(np.random.default_rng(0), 3, 64, 6, 2.0, 1.0)
    np.testing.assert_allclose(fine[(slice(None), *step)], coarse, atol=1e-12)
    assert np.abs(coarse.mean(axis=tuple(range(1, coarse.ndim)))).max() < 1e-12


def test_random_field_2d_is_isotropic():
    # Breaking the Hermitian symmetry of the ky = 0 column halves the variance of mode (1, 0).
    w = random_field_2d(np.random.default_rng(0), 6000, 8, 1, 2.0, 1.0)
    power = (np.abs(np.fft.fft2(w, norm="forward")) ** 2).mean(axis=0)
    assert power[1, 0] == pytest.approx(power[0, 1], rel=0.1)
