"""Pseudo-spectral solver for u_t + (u^2 / 2)_x = nu u_xx on a periodic domain."""
import numpy as np

from .integrators import integrate
from .spectral import dealias_mask_1d, wavenumbers_1d


def _nonlinear_hat(u_hat, k, mask, n):
    u = np.fft.irfft(mask * u_hat, n=n)
    return -0.5j * k * mask * np.fft.rfft(u * u)


def burgers_rhs(u: np.ndarray, nu, length: float) -> np.ndarray:
    """du/dt in physical space, discretised exactly as in the solver."""
    n = u.shape[-1]
    k, mask = wavenumbers_1d(n, length), dealias_mask_1d(n)
    nu = np.asarray(nu, dtype=float)[..., None]
    u_hat = np.fft.rfft(u)
    return np.fft.irfft(_nonlinear_hat(u_hat, k, mask, n) - nu * k**2 * u_hat, n=n)


def solve_burgers(u0, nu, *, length, dt, dt_save, n_snapshots):
    """Solve a batch. ``u0``: (B, N), ``nu``: scalar or (B,). Returns (B, T, N).

    Modes above the 2/3 cut-off are removed from the initial condition.
    """
    u0 = np.atleast_2d(np.asarray(u0, dtype=float))
    batch, n = u0.shape
    nu = np.broadcast_to(np.asarray(nu, dtype=float), (batch,))[:, None]
    k, mask = wavenumbers_1d(n, length), dealias_mask_1d(n)
    snaps = integrate(
        mask * np.fft.rfft(u0),
        -nu * k**2,
        lambda v, t: _nonlinear_hat(v, k, mask, n),
        dt, dt_save, n_snapshots,
    )
    return np.fft.irfft(snaps, n=n).swapaxes(0, 1)
