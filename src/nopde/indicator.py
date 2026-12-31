"""Step doubling: a label-free error indicator for time-conditioned operators.

For an autonomous PDE the exact solution operator satisfies S(2s) = S(s) S(s).
A learned operator G need not, and the gap can be measured without a reference:

    D = ||G(u, 2s) - G(G(u, s), s)||

With e1 = ||G(u, 2s) - S(2s)u||, e2 = ||G(G(u, s), s) - S(2s)u|| and r = e2 / e1,
the triangle inequality gives |e1 - e2| <= D <= e1 + e2. Hence max(e1, e2) >= D / 2,
and for r < 1

    D / (1 + r) <= e1 <= D / (1 - r).

A large D proves an error. A small D proves nothing when r is close to 1.
"""
import torch

from .losses import burgers_residual, navier_stokes_residual, spectral_resample


def _norm(a):
    return a.flatten(1).norm(dim=1)


@torch.no_grad()
def step_doubling(model, u, nu, delta):
    """Return (direct, composed, D) for horizon ``delta``; D has shape (B,), unnormalised."""
    direct = model(u, nu, delta)
    composed = model(model(u, nu, delta / 2), nu, delta / 2)
    return direct, composed, _norm(direct - composed)


def relative_defect(direct, composed, eps: float = 1e-8):
    """D / ||composed||, comparable between samples and needing no labels."""
    return _norm(direct - composed) / (_norm(composed) + eps)


def error_ratio(direct, composed, target):
    """r = e2 / e1 per sample. Needs labels, so use it on validation data only."""
    return _norm(composed - target) / _norm(direct - target)


def error_bounds(defect, r):
    """Lower and upper bound on e1; the upper bound is infinite for r >= 1."""
    r = torch.as_tensor(r, dtype=defect.dtype)
    upper = torch.where(r < 1, defect / (1 - r).clamp_min(1e-12), torch.inf)
    return defect / (1 + r), upper


def relative_residual(model, u, nu, delta, *, pde, length, n, forcing=None):
    """PDE residual of the direct step over the PDE tendency of the input, shape (B,).

    The network runs on the grid of ``u``; its output and time derivative are interpolated
    to ``n`` points, where the residual is evaluated (compare ``losses.physics_loss``).
    """
    ndim = u.ndim - 1
    with torch.no_grad():
        pred, pred_t = torch.func.jvp(
            lambda d: model(u, nu, d), (delta,), (torch.ones_like(delta),))

        def residual(state, state_t):
            state = spectral_resample(state, n, ndim)
            state_t = spectral_resample(state_t, n, ndim)
            if pde == "burgers":
                return _norm(burgers_residual(state, state_t, nu, length))
            return _norm(navier_stokes_residual(state, state_t, nu, length, forcing))

        return residual(pred, pred_t) / residual(u, torch.zeros_like(u))


def roughness(u):
    """Energy-weighted mean of |m|^2 of the input, shape (B,)."""
    n, ndim = u.shape[-1], u.ndim - 1
    m = torch.fft.rfftfreq(n, d=1 / n)
    if ndim == 1:
        m2, u_hat = m**2, torch.fft.rfft(u)
    else:
        m2, u_hat = torch.fft.fftfreq(n, d=1 / n)[:, None] ** 2 + m**2, torch.fft.rfft2(u)
    weight = torch.where((m == 0) | (m == n / 2), 1.0, 2.0)  # rfft stores half the modes
    energy = weight * u_hat.abs() ** 2
    return (energy * m2).flatten(1).sum(1) / energy.flatten(1).sum(1)


def shared_error(direct, composed, target):
    """phi = <composed - target, direct - target> / ||direct - target||^2, shape (B,).

    The part of the direct error that the composed prediction repeats. The defect cannot see
    it: projecting direct - composed on the direct error gives D >= |1 - phi| e1. Since
    phi <= r, this is sharper than ``error_bounds``. Needs labels: a diagnosis, not a score.
    """
    e1, e2 = (direct - target).flatten(1), (composed - target).flatten(1)
    return (e1 * e2).sum(dim=1) / e1.square().sum(dim=1)


def _ranks(x):
    """Average ranks from 0, so ties do not favour either side."""
    _, inverse, counts = torch.unique(x, return_inverse=True, return_counts=True)
    first = counts.cumsum(0) - counts
    return (first + (counts - 1) / 2)[inverse].double()


def auroc(score, bad):
    """Probability that a bad sample scores higher than a good one (ties count 1/2)."""
    bad = bad.bool()
    n_bad, n_good = int(bad.sum()), int((~bad).sum())
    if n_bad == 0 or n_good == 0:
        raise ValueError("auroc needs both bad and good samples")
    return ((_ranks(score)[bad].sum() - n_bad * (n_bad - 1) / 2) / (n_bad * n_good)).item()


def spearman(a, b):
    return torch.corrcoef(torch.stack([_ranks(a), _ranks(b)]))[0, 1].item()


def risk_coverage(score, error):
    """Mean error of the k samples with the lowest score, for k = 1..N."""
    kept = error[torch.argsort(score, stable=True)].double()
    return kept.cumsum(0) / torch.arange(1, len(kept) + 1)
