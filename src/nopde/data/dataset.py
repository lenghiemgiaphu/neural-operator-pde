"""Loading trajectories and sampling (u(s), u(s + lag)) pairs.

Both PDEs here are autonomous (forcing is constant in time), so the map from u(s)
to u(s + lag) does not depend on s.
"""
import hashlib
import json
import zipfile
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
        for key in ("nu", "u"):  # sorted order
            for block in _read_blocks(path, key):
                digest.update(block.tobytes())
    return digest.hexdigest()


def _read_blocks(path: Path, key: str, rows: int = 64):
    """Yield one array of an .npz file in blocks of ``rows`` along the first axis.

    ``np.load`` would allocate the whole array, several GB for Navier-Stokes.
    """
    fmt = np.lib.format
    with zipfile.ZipFile(path) as archive, archive.open(f"{key}.npy") as f:
        version = fmt.read_magic(f)
        read_header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = read_header(f)
        if fortran:
            raise ValueError(f"{path}: Fortran order is not supported")
        row_bytes = dtype.itemsize * int(np.prod(shape[1:], dtype=np.int64))
        for start in range(0, shape[0], rows):
            n = min(rows, shape[0] - start)
            data = f.read(n * row_bytes)
            yield np.frombuffer(data, dtype=dtype).reshape(n, *shape[1:])


def load_split(data_dir: str, split: str, resolution: int | None = None, ndim: int = 1,
               n_traj: int | None = None):
    """Trajectories u (N, T, *grid) and viscosities nu (N,) of one split.

    ``resolution`` keeps only the point values of a coarser grid (``ndim`` space axes) and
    ``n_traj`` only the first trajectories, without ever holding the full array in memory.
    """
    path = Path(data_dir) / f"{split}.npz"
    nu = np.concatenate(list(_read_blocks(path, "nu")))[:n_traj]
    blocks, count = [], 0
    for block in _read_blocks(path, "u"):
        if resolution is not None:
            block = subsample(block, resolution, ndim)
        block = block[: len(nu) - count].copy()
        blocks.append(block)
        count += len(block)
        if count == len(nu):
            break
    return torch.from_numpy(np.concatenate(blocks)), torch.from_numpy(nu)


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
