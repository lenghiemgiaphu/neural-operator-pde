"""2D incompressible Navier-Stokes in vorticity form on a periodic square.

    w_t + u . grad w = nu lap w + f,   lap psi = -w,   u = psi_y,   v = -psi_x

Arrays are indexed [..., x, y].
"""
import numpy as np

from .integrators import integrate
from .spectral import dealias_mask_2d, grid, wavenumbers_2d


def _inverse_laplacian(kx, ky):
    k2 = kx**2 + ky**2
    return np.divide(1.0, k2, out=np.zeros_like(k2), where=k2 > 0)


def velocity(w: np.ndarray, length: float):
    n = w.shape[-1]
    kx, ky = wavenumbers_2d(n, length)
    psi_hat = _inverse_laplacian(kx, ky) * np.fft.rfft2(w)
    u = np.fft.irfft2(1j * ky * psi_hat, s=(n, n))
    v = np.fft.irfft2(-1j * kx * psi_hat, s=(n, n))
    return u, v


def advection_hat(w_hat, kx, ky, inv_lap, mask, n):
    """Fourier transform of -(u . grad w), dealiased with the 2/3 rule."""
    w_hat = mask * w_hat
    psi_hat = inv_lap * w_hat

    def to_grid(a):
        return np.fft.irfft2(a, s=(n, n))

    u, v = to_grid(1j * ky * psi_hat), to_grid(-1j * kx * psi_hat)
    wx, wy = to_grid(1j * kx * w_hat), to_grid(1j * ky * w_hat)
    return -mask * np.fft.rfft2(u * wx + v * wy)


def standard_forcing(n: int, length: float, amplitude: float) -> np.ndarray:
    """f = A (sin(q(x+y)) + cos(q(x+y))), q = 2 pi / length."""
    x = grid(n, length) * (2 * np.pi / length)
    s = x[:, None] + x[None, :]
    return amplitude * (np.sin(s) + np.cos(s))


def ns_rhs(w, nu, length, forcing=None):
    """dw/dt in physical space, discretised exactly as in the solver."""
    n = w.shape[-1]
    kx, ky = wavenumbers_2d(n, length)
    w_hat = np.fft.rfft2(w)
    nu = np.asarray(nu, dtype=float)[..., None, None]
    rhs = advection_hat(w_hat, kx, ky, _inverse_laplacian(kx, ky), dealias_mask_2d(n), n)
    out = np.fft.irfft2(rhs - nu * (kx**2 + ky**2) * w_hat, s=(n, n))
    return out if forcing is None else out + forcing


def solve_navier_stokes(w0, nu, *, length, dt, dt_save, n_snapshots, forcing=None):
    """Solve a batch. ``w0``: (B, N, N). Returns (B, T, N, N).

    ``forcing`` is None, an (N, N) array, or a callable t -> (N, N).
    """
    w0 = np.asarray(w0, dtype=float)
    if w0.ndim == 2:
        w0 = w0[None]
    batch, n, _ = w0.shape
    nu = np.broadcast_to(np.asarray(nu, dtype=float), (batch,))[:, None, None]
    kx, ky = wavenumbers_2d(n, length)
    inv_lap, mask = _inverse_laplacian(kx, ky), dealias_mask_2d(n)
    static_hat = None
    if forcing is not None and not callable(forcing):
        static_hat = mask * np.fft.rfft2(forcing)

    def nonlinear(w_hat, t):
        out = advection_hat(w_hat, kx, ky, inv_lap, mask, n)
        if static_hat is not None:
            return out + static_hat
        if callable(forcing):
            return out + mask * np.fft.rfft2(forcing(t))
        return out

    snaps = integrate(mask * np.fft.rfft2(w0), -nu * (kx**2 + ky**2), nonlinear,
                      dt, dt_save, n_snapshots)
    return np.fft.irfft2(snaps, s=(n, n)).swapaxes(0, 1)
