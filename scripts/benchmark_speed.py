"""Speed at matched error, both methods on the same CPU with one thread.

The network's error is measured first. Then the cheapest (grid, time step) of the
NumPy solver reaching that error or better is searched for and timed.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from nopde.data.dataset import load_split, subsample
from nopde.losses import relative_l2, spectral_resample
from nopde.models.operator import build_model
from nopde.solvers.burgers import solve_burgers
from nopde.solvers.navier_stokes import solve_navier_stokes, standard_forcing


def timed(fn, repeats):
    fn()  # warm-up
    samples = []
    for _ in range(repeats):
        tic = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - tic)
    return float(np.median(samples))


parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True, help="run directory with best.pt")
parser.add_argument("--lag", type=int, default=10)
parser.add_argument("--samples", type=int, default=20)
parser.add_argument("--repeats", type=int, default=7)
args = parser.parse_args()
torch.set_num_threads(1)

run = Path(args.run)
cfg = yaml.safe_load((run / "config.yaml").read_text())
data, pde = cfg["data"], cfg["pde"]
ndim = 1 if pde == "burgers" else 2
res, horizon = cfg["train"]["resolution"], args.lag * data["dt_save"]

u, nu = load_split(data["dir"], "test")
u, nu = u[: args.samples], nu[: args.samples]
u0, target = u[:, 0], subsample(u[:, args.lag], res, ndim)

model = build_model(cfg)
model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
model.eval()
x = subsample(u0, res, ndim).contiguous()
delta = torch.full((len(x),), horizon)
with torch.inference_mode():
    model_error = relative_l2(model(x, nu, delta), target).mean().item()
    model_batch = timed(lambda: model(x, nu, delta), args.repeats)
    model_single = timed(lambda: model(x[:1], nu[:1], delta[:1]), args.repeats)


def solve(n, steps, count):
    start = spectral_resample(u0[:count].double(), n, ndim).numpy()
    kwargs = dict(length=data["length"], dt=horizon / steps, dt_save=horizon, n_snapshots=2)
    if pde == "burgers":
        sol = solve_burgers(start, nu[:count].numpy(), **kwargs)
    else:
        forcing = standard_forcing(n, data["length"], data["forcing_amplitude"])
        sol = solve_navier_stokes(start, nu[:count].numpy(), forcing=forcing, **kwargs)
    final = torch.from_numpy(sol[:, 1])
    # Point values where the grids nest, as for the target; truncation would add error.
    out = subsample(final, res, ndim) if n % res == 0 else spectral_resample(final, res, ndim)
    return out.float()


candidates = []
grids = [n for n in (24, 32, 48, 64, 96, 128, 192, 256) if n <= u.shape[-1]]
for n, steps in itertools.product(grids, (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)):
    try:
        with np.errstate(all="ignore"):
            error = relative_l2(solve(n, steps, len(u0)), target).mean().item()
    except FloatingPointError:
        continue
    if error <= model_error:
        candidates.append((timed(lambda: solve(n, steps, len(u0)), 1), n, steps, error))

report = {"lag": args.lag, "horizon": horizon, "eval_resolution": res, "threads": 1,
          "dtype": {"model": "float32", "solver": "float64"},
          "model": {"error": model_error, "seconds_batch": model_batch,
                    "seconds_single": model_single}, "batch_size": len(u0)}
if candidates:
    _, n, steps, error = min(candidates)
    report["solver"] = {"n": n, "steps": steps, "error": error,
                        "seconds_batch": timed(lambda: solve(n, steps, len(u0)), args.repeats),
                        "seconds_single": timed(lambda: solve(n, steps, 1), args.repeats)}
else:
    report["solver"] = None  # nothing in the search grid is as accurate as the model
(run / "speed.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
