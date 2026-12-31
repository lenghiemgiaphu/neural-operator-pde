"""Error of the reference solutions of the shift sets: solver grid and step against half of both.

    python scripts/shift_accuracy.py --workers 6      # results/convergence/shift_error.md

Uses its own random seed and COUNT trajectories per condition at the lower end of its viscosity range.
The stored single-precision values are compared, so 0.0e+00 means below single precision.
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nopde.data.generate import _solve_chunk
from nopde.data.shift import load_shift
from nopde.solvers.initial_conditions import random_field_1d, random_field_2d

SEED, COUNT = 4244, {"burgers": 40, "navier_stokes": 8}


def condition_error(job) -> tuple[str, str, float]:
    """Largest relative L2 difference over trajectories and saved lags."""
    pde, cfg, cond, lags = job
    ndim, make_ic = (1, random_field_1d) if pde == "burgers" else (2, random_field_2d)
    cfg, count = copy.deepcopy(cfg), COUNT[pde]
    d = cfg["data"]
    d.update({k: v for k, v in cond.items() if k not in ("name", "nu")})
    d["n_snapshots"] = max(lags) + 1
    fine = copy.deepcopy(cfg)
    fine["data"].update(n_fine=2 * d["n_fine"], dt=d["dt"] / 2)
    ic = make_ic(np.random.default_rng(SEED), count, 2 * d["n_fine"], d["ic_kmax"], d["ic_alpha"],
                 d["ic_amplitude"])
    nu = np.full(count, cond["nu"][0])
    coarse_ic = ic[(...,) + (slice(None, None, 2),) * ndim]
    u, ref = _solve_chunk((cfg, coarse_ic, nu))[:, lags], _solve_chunk((fine, ic, nu))[:, lags]
    space = tuple(range(2, u.ndim))
    error = np.sqrt(((u - ref) ** 2).sum(axis=space) / (ref**2).sum(axis=space))
    return pde, cond["name"], float(error.max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    jobs = []
    for name in ("burgers", "ns"):
        spec = load_shift(f"configs/shift_{name}.yaml")
        jobs += [(spec["cfg"]["pde"], spec["cfg"], c, spec["lags"]) for c in spec["conditions"]]
    lines = ["# Error of the reference solutions of the shift sets", "",
             "Largest relative L2 difference to a run with twice the grid and half the step, over "
             f"{COUNT['burgers']} (Burgers) or {COUNT['navier_stokes']} (Navier-Stokes) trajectories.",
             "Single-precision values are compared: 0.0e+00 means below single precision.", "",
             "| pde | condition | error |", "|---|---|---|"]
    with ProcessPoolExecutor(args.workers) as pool:
        for pde, cond, error in pool.map(condition_error, jobs):
            lines.append(f"| {pde} | {cond} | {error:.1e} |")
            print(lines[-1], flush=True)
    Path("results/convergence/shift_error.md").write_text("\n".join(lines) + "\n",
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
