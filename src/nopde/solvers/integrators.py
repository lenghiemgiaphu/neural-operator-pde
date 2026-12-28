"""Integrating-factor RK4 for v' = L v + N(v, t) with diagonal linear part L.

With w = exp(-L t) v the stiff diffusion term is integrated exactly and classical
RK4 is applied to the remaining nonlinear part.
"""
import numpy as np


def ifrk4_step(v, t, h, e_full, e_half, nonlinear):
    """One step. ``e_full = exp(L h)`` and ``e_half = exp(L h / 2)``."""
    k1 = nonlinear(v, t)
    k2 = nonlinear(e_half * (v + 0.5 * h * k1), t + 0.5 * h)
    k3 = nonlinear(e_half * v + 0.5 * h * k2, t + 0.5 * h)
    k4 = nonlinear(e_full * v + h * e_half * k3, t + h)
    return e_full * v + (h / 6) * (e_full * k1 + 2 * e_half * (k2 + k3) + k4)


def integrate(v0, linear, nonlinear, dt, dt_save, n_snapshots):
    """Return snapshots at t = 0, dt_save, ... stacked on a new axis 0."""
    substeps = max(1, round(dt_save / dt))
    if not np.isclose(substeps * dt, dt_save):
        raise ValueError(f"dt_save={dt_save} must be an integer multiple of dt={dt}")
    h = dt_save / substeps
    e_full, e_half = np.exp(linear * h), np.exp(linear * h / 2)
    v, out = v0, [v0]
    for snap in range(n_snapshots - 1):
        for i in range(substeps):
            v = ifrk4_step(v, snap * dt_save + i * h, h, e_full, e_half, nonlinear)
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f"solver blew up before snapshot {snap + 1}; reduce dt")
        out.append(v)
    return np.stack(out)
