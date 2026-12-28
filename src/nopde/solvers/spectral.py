"""Fourier utilities on periodic grids x_j = j * length / n (endpoint excluded)."""
import numpy as np


def grid(n: int, length: float) -> np.ndarray:
    return np.arange(n) * (length / n)


def wavenumbers_1d(n: int, length: float) -> np.ndarray:
    """Angular wavenumbers matching ``np.fft.rfft``."""
    return 2 * np.pi * np.fft.rfftfreq(n, d=length / n)


def wavenumbers_2d(n: int, length: float) -> tuple[np.ndarray, np.ndarray]:
    """(kx, ky) matching ``np.fft.rfft2``; axis -2 is x, axis -1 is y."""
    kx = 2 * np.pi * np.fft.fftfreq(n, d=length / n)
    return np.meshgrid(kx, wavenumbers_1d(n, length), indexing="ij")


def max_dealiased_mode(n: int) -> int:
    """Largest K with 3K < n, so quadratic aliases cannot land in |m| <= K."""
    return (n - 1) // 3


def dealias_mask_1d(n: int) -> np.ndarray:
    return (np.arange(n // 2 + 1) <= max_dealiased_mode(n)).astype(float)


def dealias_mask_2d(n: int) -> np.ndarray:
    mx = np.abs(np.fft.fftfreq(n, d=1 / n))
    my = np.fft.rfftfreq(n, d=1 / n)
    k = max_dealiased_mode(n)
    return ((mx[:, None] <= k) & (my[None, :] <= k)).astype(float)


def derivative_1d(u: np.ndarray, length: float, order: int = 1) -> np.ndarray:
    n = u.shape[-1]
    mult = (1j * wavenumbers_1d(n, length)) ** order
    if n % 2 == 0 and order % 2 == 1:
        mult[-1] = 0.0  # the Nyquist mode has no well-defined odd derivative
    return np.fft.irfft(mult * np.fft.rfft(u), n=n)
