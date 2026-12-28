"""Data loss, spectral resampling and PDE residuals (physics-informed training)."""
import math

import torch


def relative_l2(pred, target, eps: float = 1e-8):
    """Per-sample ||pred - target|| / ||target||, shape (B,)."""
    diff = (pred - target).flatten(1).norm(dim=1)
    return diff / (target.flatten(1).norm(dim=1) + eps)


def _wavenumbers(n, length, like, full=False):
    freq = torch.fft.fftfreq if full else torch.fft.rfftfreq
    return 2 * math.pi * freq(n, d=length / n, device=like.device, dtype=like.dtype)


def _dealias(n, like, full=False):
    freq = torch.fft.fftfreq if full else torch.fft.rfftfreq
    m = freq(n, d=1 / n, device=like.device, dtype=like.dtype)
    return (m.abs() <= (n - 1) // 3).to(like.dtype)


def spectral_resample(u, n_new: int, ndim: int):
    """Trigonometric interpolation / truncation of a periodic field (Nyquist dropped)."""
    n = u.shape[-1]
    if n == n_new:
        return u
    k = (min(n, n_new) + 1) // 2  # keeps |m| < min(n, n_new) / 2
    if ndim == 1:
        u_hat = torch.fft.rfft(u, norm="forward")
        out = u_hat.new_zeros(*u.shape[:-1], n_new // 2 + 1)
        out[..., :k] = u_hat[..., :k]
        return torch.fft.irfft(out, n=n_new, norm="forward")
    u_hat = torch.fft.rfft2(u, norm="forward")
    out = u_hat.new_zeros(*u.shape[:-2], n_new, n_new // 2 + 1)
    out[..., :k, :k] = u_hat[..., :k, :k]
    out[..., -(k - 1):, :k] = u_hat[..., -(k - 1):, :k]
    return torch.fft.irfft2(out, s=(n_new, n_new), norm="forward")


def burgers_residual(u, u_t, nu, length: float):
    """u_t + (u^2/2)_x - nu u_xx for u, u_t of shape (B, N)."""
    n = u.shape[-1]
    k, mask = _wavenumbers(n, length, u), _dealias(n, u)
    u_hat = torch.fft.rfft(u)
    filtered = torch.fft.irfft(mask * u_hat, n=n)
    flux_x = 0.5j * k * mask * torch.fft.rfft(filtered**2)
    spatial = torch.fft.irfft(flux_x + nu[:, None] * k**2 * u_hat, n=n)
    return u_t + spatial


def navier_stokes_residual(w, w_t, nu, length: float, forcing=None):
    """w_t + u . grad w - nu lap w - f for w, w_t of shape (B, N, N)."""
    n = w.shape[-1]
    kx = _wavenumbers(n, length, w, full=True)[:, None]
    ky = _wavenumbers(n, length, w)[None, :]
    mask = _dealias(n, w, full=True)[:, None] * _dealias(n, w)[None, :]
    k2 = kx**2 + ky**2
    inv_lap = torch.where(k2 > 0, 1.0 / k2.clamp_min(1e-12), torch.zeros_like(k2))
    w_hat = torch.fft.rfft2(w)
    wf = mask * w_hat
    psi = inv_lap * wf

    def to_grid(a):
        return torch.fft.irfft2(a, s=(n, n))

    adv = to_grid(1j * ky * psi) * to_grid(1j * kx * wf) \
        - to_grid(1j * kx * psi) * to_grid(1j * ky * wf)
    spatial = to_grid(mask * torch.fft.rfft2(adv) + nu[:, None, None] * k2 * w_hat)
    out = w_t + spatial
    return out if forcing is None else out - forcing


def physics_loss(model, u, nu, delta, *, pde: str, length: float, forcing=None):
    """Mean squared PDE residual of the model output at horizon ``delta``.

    The time derivative is the exact derivative of the network with respect to its
    ``delta`` input (forward-mode autodiff). No target data are used.
    """
    pred, pred_t = torch.func.jvp(
        lambda d: model(u, nu, d), (delta,), (torch.ones_like(delta),))
    if pde == "burgers":
        res = burgers_residual(pred, pred_t, nu, length)
    else:
        res = navier_stokes_residual(pred, pred_t, nu, length, forcing)
    return res.pow(2).mean()
