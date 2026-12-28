"""Semi-analytic reference for viscous Burgers: u = -2 nu phi_x / phi, phi_t = nu phi_xx.

Periodic phi needs u0 with zero mean. For small nu, phi spans many orders of
magnitude and round-off destroys accuracy, so validate with nu >= about 0.05
(for |u| of order 1 on a 2*pi domain).
"""
import numpy as np

from .spectral import wavenumbers_1d


def cole_hopf(u0: np.ndarray, nu: float, t: float, length: float) -> np.ndarray:
    n = u0.shape[-1]
    if np.any(np.abs(u0.mean(axis=-1)) > 1e-10):
        raise ValueError("Cole-Hopf on a periodic domain needs zero-mean u0")
    k = wavenumbers_1d(n, length)
    ik = 1j * k
    if n % 2 == 0:
        ik[-1] = 0.0
    u_hat = np.fft.rfft(u0)
    anti_hat = np.zeros_like(u_hat)
    nonzero = ik != 0
    anti_hat[..., nonzero] = u_hat[..., nonzero] / ik[nonzero]
    exponent = -np.fft.irfft(anti_hat, n=n) / (2 * nu)
    exponent -= exponent.max(axis=-1, keepdims=True)  # constant factors cancel
    phi_hat = np.fft.rfft(np.exp(exponent)) * np.exp(-nu * k**2 * t)
    return -2 * nu * np.fft.irfft(ik * phi_hat, n=n) / np.fft.irfft(phi_hat, n=n)
