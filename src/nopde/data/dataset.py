"""Loading trajectories and sampling (u(s), u(s + lag)) pairs.

Both PDEs here are autonomous (forcing is constant in time), so the map from u(s)
to u(s + lag) does not depend on s.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def subsample(u, resolution: int, ndim: int):
    """Point values on a coarser nested grid. Works for numpy and torch."""
    stride, rest = divmod(u.shape[-1], resolution)
    if rest or stride < 1:
        raise ValueError(f"resolution {resolution} does not divide {u.shape[-1]}")
    return u[(Ellipsis,) + (slice(None, None, stride),) * ndim]


def check_dataset(cfg: dict) -> None:
    """Refuse to use data generated with other settings than the config asks for."""
    path = Path(cfg["data"]["dir"]) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/generate_data.py first")
    if json.loads(path.read_text()) != {"pde": cfg["pde"], "data": cfg["data"]}:
        raise RuntimeError(f"data in {path.parent} does not match this config")


def dataset_hash(data_dir: str) -> str:
    """SHA-256 over all split files, so a run records exactly which data it used."""
    digest = hashlib.sha256()
    for path in sorted(Path(data_dir).glob("*.npz")):
        digest.update(path.name.encode())
        with np.load(path) as f:
            for key in sorted(f.files):
                digest.update(f[key].tobytes())
    return digest.hexdigest()


def load_split(data_dir: str, split: str):
    with np.load(Path(data_dir) / f"{split}.npz") as f:
        return torch.from_numpy(f["u"]), torch.from_numpy(f["nu"])


def pair_batches(u, nu, *, dt_save, max_lag, pairs_per_traj, batch_size, seed, epoch):
    """Yield (u_in, u_out, nu, delta). Fully determined by (seed, epoch)."""
    n_traj, n_snap = u.shape[:2]
    if not 1 <= max_lag < n_snap:
        raise ValueError("max_lag must be in [1, n_snapshots - 1]")
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    traj = rng.permutation(np.repeat(np.arange(n_traj), pairs_per_traj))
    lag = rng.integers(1, max_lag + 1, size=traj.size)
    start = rng.integers(0, n_snap - lag)
    for i in range(0, traj.size, batch_size):
        j = torch.from_numpy(traj[i : i + batch_size])
        s = torch.from_numpy(start[i : i + batch_size])
        step = torch.from_numpy(lag[i : i + batch_size])
        yield u[j, s], u[j, s + step], nu[j], step.float() * dt_save
