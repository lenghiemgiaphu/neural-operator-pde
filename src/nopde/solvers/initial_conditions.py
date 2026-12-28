"""Band-limited Gaussian random fields.

The random Fourier coefficients do not depend on the grid size, so the same
generator state gives the same continuous function at every resolution. This is
essential for fair multi-resolution experiments.
"""
import numpy as np


def random_field_1d(rng, batch: int, n: int, kmax: int, alpha: float, amplitude: float):
    """(batch, n) zero-mean fields with expected RMS ``amplitude``."""
    if n <= 2 * kmax:
        raise ValueError("grid too coarse for kmax")
    m = np.arange(1, kmax + 1)
    std = m**-alpha
    std *= amplitude / np.sqrt(np.sum(std**2))
    ab = rng.standard_normal((batch, kmax, 2))
    spec = np.zeros((batch, n // 2 + 1), dtype=complex)
    spec[:, 1 : kmax + 1] = 0.5 * std * (ab[..., 0] + 1j * ab[..., 1])
    return np.fft.irfft(spec, n=n, norm="forward")


def random_field_2d(rng, batch: int, n: int, kmax: int, alpha: float, amplitude: float):
    """(batch, n, n) zero-mean fields with modes |m| <= kmax."""
    if n <= 2 * kmax:
        raise ValueError("grid too coarse for kmax")
    # One representative of each +/-(mx, my) pair.
    modes = [(mx, my) for my in range(kmax + 1) for mx in range(-kmax, kmax + 1)
             if (my > 0 or mx > 0) and mx * mx + my * my <= kmax * kmax]
    mx, my = np.array(modes).T
    std = np.hypot(mx, my) ** -alpha
    std *= amplitude / np.sqrt(np.sum(std**2))
    ab = rng.standard_normal((batch, len(modes), 2))
    coef = 0.5 * std * (ab[..., 0] + 1j * ab[..., 1])
    spec = np.zeros((batch, n, n // 2 + 1), dtype=complex)
    spec[:, mx % n, my] = coef
    edge = my == 0  # the ky = 0 column must be Hermitian for a real field
    spec[:, (-mx[edge]) % n, 0] = np.conj(coef[:, edge])
    return np.fft.irfft2(spec, s=(n, n), norm="forward")
