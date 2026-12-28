"""Test-time metrics: error per horizon and resolution, rollout, persistence floor."""
import torch

from .data.dataset import subsample
from .losses import relative_l2, spectral_resample


@torch.no_grad()
def predict(model, u, nu, delta, *, train_resolution=None):
    """With ``train_resolution`` set, run the model on that grid and interpolate back.

    Going down uses point values, exactly as the training data were made.
    """
    if train_resolution is None or u.shape[-1] == train_resolution:
        return model(u, nu, delta)
    if u.shape[-1] % train_resolution == 0:
        low = subsample(u, train_resolution, model.ndim).contiguous()
    else:
        low = spectral_resample(u, train_resolution, model.ndim)
    return spectral_resample(model(low, nu, delta), u.shape[-1], model.ndim)


@torch.no_grad()
def evaluate_lag(model, u, nu, *, lag, dt_save, resolution, batch_size, device,
                 train_resolution=None) -> torch.Tensor:
    """Relative L2 averaged over trajectories, one value per start time s.

    Kept separate because the error depends strongly on s, and long lags only fit
    early starts: averaging over s would confound horizon with start time.

    ``model=None`` gives the persistence baseline u(t + delta) = u(t).
    """
    u = subsample(u, resolution, u.ndim - 2)
    n_traj, n_snap = u.shape[:2]
    starts = torch.arange(n_snap - lag)
    traj = torch.arange(n_traj).repeat_interleave(len(starts))
    start = starts.repeat(n_traj)
    errors = []
    for i in range(0, len(traj), batch_size):
        j, s = traj[i : i + batch_size], start[i : i + batch_size]
        x, y = u[j, s].to(device), u[j, s + lag].to(device)
        if model is None:
            pred = x
        else:
            delta = torch.full((len(j),), lag * dt_save, device=device)
            pred = predict(model, x, nu[j].to(device), delta,
                           train_resolution=train_resolution)
        errors.append(relative_l2(pred, y).cpu())
    return torch.cat(errors).view(n_traj, len(starts)).mean(dim=0)


@torch.no_grad()
def rollout(model, u0, nu, step_delta: float, n_steps: int):
    """Autoregressive prediction, shape (B, n_steps + 1, *grid)."""
    delta = torch.full((u0.shape[0],), step_delta, device=u0.device)
    out = [u0]
    for _ in range(n_steps):
        out.append(model(out[-1], nu, delta))
    return torch.stack(out, dim=1)
