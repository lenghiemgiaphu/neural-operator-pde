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
    """P[u_t + (u^2/2)_x - nu u_xx] for u, u_t of shape (B, N).

    P keeps the modes |m| < N/3. Above that band the dealiased nonlinear term is
    missing, so even the exact solution cannot balance there (docs/audit.md, #1).
    """
    n = u.shape[-1]
    k, mask = _wavenumbers(n, length, u), _dealias(n, u)
    u_hat = torch.fft.rfft(u)
    filtered = torch.fft.irfft(mask * u_hat, n=n)
    flux_x = 0.5j * k * mask * torch.fft.rfft(filtered**2)
    spatial_hat = flux_x + mask * nu[:, None] * k**2 * u_hat
    return torch.fft.irfft(mask * torch.fft.rfft(u_t) + spatial_hat, n=n)


def navier_stokes_residual(w, w_t, nu, length: float, forcing=None):
    """P[w_t + u . grad w - nu lap w - f] for w, w_t of shape (B, N, N); P as above."""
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
    known = w_t if forcing is None else w_t - forcing
    return to_grid(mask * (torch.fft.rfft2(known + adv) + nu[:, None, None] * k2 * w_hat))


def physics_loss(model, u, nu, delta, *, pde: str, length: float, forcing=None):
    """Relative squared PDE residual ||R||^2 / ||S||^2 at horizon ``delta``, batch mean.

    S = -du/dt of the *input* state according to the PDE. It is dimensionless, needs no
    labels, does not depend on the network, and stops steep samples dominating the mean.

    The time derivative is the exact derivative of the network with respect to its
    ``delta`` input (forward-mode autodiff). No target data are used.
    """
    pred, pred_t = torch.func.jvp(
        lambda d: model(u, nu, d), (delta,), (torch.ones_like(delta),))

    def residual(state, state_t):
        if pde == "burgers":
            return burgers_residual(state, state_t, nu, length)
        return navier_stokes_residual(state, state_t, nu, length, forcing)

    res = residual(pred, pred_t).flatten(1).pow(2).mean(dim=1)
    scale = residual(u, torch.zeros_like(u)).flatten(1).pow(2).mean(dim=1)
    return (res / (scale + 1e-8)).mean()
