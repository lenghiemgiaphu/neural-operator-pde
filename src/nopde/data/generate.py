"""Generate train / validation / test trajectories and store them as .npz files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..solvers.burgers import solve_burgers
from ..solvers.initial_conditions import random_field_1d, random_field_2d
from ..solvers.navier_stokes import solve_navier_stokes, standard_forcing

# name -> (stream id, size key, viscosity range key). Never reuse a stream id.
SPLITS = {
    "train": (0, "n_train", "nu_train"),
    "val": (1, "n_val", "nu_train"),
    "test": (2, "n_test", "nu_train"),
    "test_nu_low": (3, "n_test", "nu_ood_low"),
    "test_nu_high": (4, "n_test", "nu_ood_high"),
}


def make_split(cfg: dict, split: str) -> dict:
    d, pde = cfg["data"], cfg["pde"]
    stream, size_key, nu_key = SPLITS[split]
    rng = np.random.default_rng(np.random.SeedSequence([d["data_seed"], stream]))
    count, n = d[size_key], d["n_fine"]
    if n % d["n_store"]:
        raise ValueError("n_store must divide n_fine")
    stride = n // d["n_store"]
    low, high = d[nu_key]
    nu = np.exp(rng.uniform(np.log(low), np.log(high), size=count))

    make_ic = random_field_1d if pde == "burgers" else random_field_2d
    ic = make_ic(rng, count, n, d["ic_kmax"], d["ic_alpha"], d["ic_amplitude"])
    time = dict(length=d["length"], dt=d["dt"], dt_save=d["dt_save"],
                n_snapshots=d["n_snapshots"])

    chunks = []
    for start in range(0, count, d["solver_batch"]):
        part = slice(start, start + d["solver_batch"])
        if pde == "burgers":
            sol = solve_burgers(ic[part], nu[part], **time)[..., ::stride]
        elif pde == "navier_stokes":
            forcing = standard_forcing(n, d["length"], d["forcing_amplitude"])
            sol = solve_navier_stokes(ic[part], nu[part], forcing=forcing, **time)
            sol = sol[..., ::stride, ::stride]
        else:
            raise ValueError(f"unknown pde: {pde}")
        chunks.append(sol.astype(np.float32))
        print(f"  {split}: {min(start + d['solver_batch'], count)}/{count}", flush=True)
    return {"u": np.concatenate(chunks), "nu": nu.astype(np.float32)}


def generate_all(cfg: dict, overwrite: bool = False) -> None:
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
        np.savez(out / f"{split}.npz", **make_split(cfg, split))
    meta_path.write_text(json.dumps(meta, indent=2))
