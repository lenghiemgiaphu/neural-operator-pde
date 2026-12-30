"""Generate train / validation / test trajectories and store them as .npz files."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..solvers.burgers import solve_burgers
from ..solvers.initial_conditions import random_field_1d, random_field_2d
from ..solvers.navier_stokes import solve_navier_stokes, standard_forcing

# name -> (stream id, size key, viscosity range key). Never reuse a stream id.
# Streams 5 and 6 belong to the shift sets in shift.py.
SPLITS = {
    "train": (0, "n_train", "nu_train"),
    "val": (1, "n_val", "nu_train"),
    "test": (2, "n_test", "nu_train"),
    "test_nu_low": (3, "n_test", "nu_ood_low"),
    "test_nu_high": (4, "n_test", "nu_ood_high"),
}


def _solve_chunk(job) -> np.ndarray:
    """Solve one batch and store it on the coarse grid."""
    cfg, ic, nu = job
    d, pde, n = cfg["data"], cfg["pde"], cfg["data"]["n_fine"]
    stride = n // d["n_store"]
    time = dict(length=d["length"], dt=d["dt"], dt_save=d["dt_save"],
                n_snapshots=d["n_snapshots"])
    if pde == "burgers":
        return solve_burgers(ic, nu, **time)[..., ::stride].astype(np.float32)
    forcing = standard_forcing(n, d["length"], d["forcing_amplitude"])
    sol = solve_navier_stokes(ic, nu, forcing=forcing, **time)
    return sol[..., ::stride, ::stride].astype(np.float32)


def make_split(cfg: dict, split: str, workers: int = 1) -> dict:
    """One split. All random numbers are drawn here, so ``workers`` cannot change them."""
    d, pde = cfg["data"], cfg["pde"]
    stream, size_key, nu_key = SPLITS[split]
    rng = np.random.default_rng(np.random.SeedSequence([d["data_seed"], stream]))
    count, n = d[size_key], d["n_fine"]
    if n % d["n_store"]:
        raise ValueError("n_store must divide n_fine")
    if pde not in ("burgers", "navier_stokes"):
        raise ValueError(f"unknown pde: {pde}")
    low, high = d[nu_key]
    nu = np.exp(rng.uniform(np.log(low), np.log(high), size=count))

    make_ic = random_field_1d if pde == "burgers" else random_field_2d
    ic = make_ic(rng, count, n, d["ic_kmax"], d["ic_alpha"], d["ic_amplitude"])
    size = d["solver_batch"]
    jobs = [(cfg, ic[i : i + size], nu[i : i + size]) for i in range(0, count, size)]
    # Filled in place: joining a list of chunks would need twice the memory.
    u = np.empty((count, d["n_snapshots"], *[d["n_store"]] * (ic.ndim - 1)), dtype=np.float32)

    def fill(chunks) -> None:
        for i, chunk in zip(range(0, count, size), chunks):
            u[i : i + size] = chunk

    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            fill(pool.map(_solve_chunk, jobs))
    else:
        fill(map(_solve_chunk, jobs))
    print(f"  {split}: {count} trajectories", flush=True)
    return {"u": u, "nu": nu.astype(np.float32)}


def generate_all(cfg: dict, overwrite: bool = False, workers: int = 1) -> None:
    out = Path(cfg["data"]["dir"])
    meta_path = out / "meta.json"
    meta = {"pde": cfg["pde"], "data": cfg["data"]}
    if meta_path.exists() and not overwrite:
        if json.loads(meta_path.read_text()) != meta:
            raise RuntimeError(f"{out} was built with another config; use a new data.dir")
        print(f"data already present in {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)  # written last: marks a complete dataset
    for split in SPLITS:
        np.savez(out / f"{split}.npz", **make_split(cfg, split, workers))
    meta_path.write_text(json.dumps(meta, indent=2))
