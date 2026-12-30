"""Distribution-shift sets: trajectories from t = 0 under named (viscosity, initial spectrum) conditions.

``dev_shift`` is for building the analysis, ``test_shift`` is scored once at the end. Their
random streams continue the numbering of ``SPLITS`` in ``generate.py``; never reuse an id.
"""
from __future__ import annotations

import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from ..solvers.initial_conditions import random_field_1d, random_field_2d
from ..utils.config import load_config
from .generate import SPLITS, _solve_chunk

SHIFT_STREAMS = {"dev_shift": 5, "test_shift": 6}
assert not set(SHIFT_STREAMS.values()) & {stream for stream, *_ in SPLITS.values()}
CONDITION_KEYS = {"name", "nu", "ic_kmax", "ic_alpha", "n_fine", "dt"}


def load_shift(path: str | Path) -> dict:
    """{"cfg": training config, "count", "lags", "dir", "conditions"} of a shift file."""
    path = Path(path)
    spec = yaml.safe_load(path.read_text())
    spec["cfg"] = load_config(path.parent / spec.pop("config"), spec.pop("set", []))
    names = [c["name"] for c in spec["conditions"]]
    if len(names) != len(set(names)):
        raise ValueError("condition names must be unique")
    for cond in spec["conditions"]:
        if unknown := set(cond) - CONDITION_KEYS:
            raise KeyError(f"unknown condition keys: {sorted(unknown)}")
    return spec


def condition_jobs(spec: dict, split: str, index: int) -> tuple[list, np.ndarray]:
    """Solver jobs and viscosities of one condition. All random numbers are drawn here."""
    cond, cfg = spec["conditions"][index], copy.deepcopy(spec["cfg"])
    d, count = cfg["data"], spec["count"]
    d.update({k: cond[k] for k in ("ic_kmax", "ic_alpha", "n_fine", "dt") if k in cond})
    d["n_snapshots"] = max(spec["lags"]) + 1
    rng = np.random.default_rng(
        np.random.SeedSequence([d["data_seed"], SHIFT_STREAMS[split], index]))
    low, high = cond["nu"]
    nu = np.exp(rng.uniform(np.log(low), np.log(high), size=count))
    make_ic = random_field_1d if cfg["pde"] == "burgers" else random_field_2d
    ic = make_ic(rng, count, d["n_fine"], d["ic_kmax"], d["ic_alpha"], d["ic_amplitude"])
    size = d["solver_batch"]
    return [(cfg, ic[i : i + size], nu[i : i + size]) for i in range(0, count, size)], nu


def generate_shift(spec: dict, split: str, workers: int = 1) -> Path:
    """Write ``<dir>/<split>.npz``: u (conditions, count, 1 + lags, *grid) and nu."""
    out = Path(spec["dir"]) / f"{split}.npz"
    meta_path = out.with_suffix(".json")
    meta = {k: v for k, v in spec.items() if k != "dir"}
    if meta_path.exists():
        if json.loads(meta_path.read_text()) != meta:
            raise RuntimeError(f"{out} was built with another config; use a new dir")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    per_condition = [condition_jobs(spec, split, i) for i in range(len(spec["conditions"]))]
    jobs = [job for jobs, _ in per_condition for job in jobs]
    keep = [0, *spec["lags"]]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            chunks = [c[:, keep] for c in pool.map(_solve_chunk, jobs)]
    else:
        chunks = [_solve_chunk(job)[:, keep] for job in jobs]
    u = np.concatenate(chunks)
    u = u.reshape(len(per_condition), spec["count"], *u.shape[1:])
    if not np.isfinite(u).all():
        raise FloatingPointError("the solver produced non-finite values")
    np.savez(out, u=u, nu=np.stack([nu for _, nu in per_condition]).astype(np.float32))
    meta_path.write_text(json.dumps(meta, indent=2))  # last: marks a complete set
    return out
