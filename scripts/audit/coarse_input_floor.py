"""How well can u(t + delta) be predicted from the point values the network sees?

The reference solver is started from the validation snapshot subsampled to the training grid.
Its error against the stored solution is information lost by the coarse input, not model error.
Uses the validation split only.
"""
import argparse

import torch

from nopde.data.dataset import load_split, subsample
from nopde.losses import relative_l2, spectral_resample
from nopde.solvers.burgers import solve_burgers
from nopde.solvers.navier_stokes import solve_navier_stokes, standard_forcing
from nopde.utils.config import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/ns_fno.yaml")
parser.add_argument("--resolutions", type=int, nargs="+", default=[32, 64])
parser.add_argument("--samples", type=int, default=20)
parser.add_argument("--starts", type=int, nargs="+", default=[0, 5, 10])
args = parser.parse_args()
torch.set_num_threads(1)

cfg = load_config(args.config)
data, ndim = cfg["data"], 1 if cfg["pde"] == "burgers" else 2
u, nu = load_split(data["dir"], "val")
u, nu = u[: args.samples], nu[: args.samples]
n, lags = data["n_store"], [1, 5, 10]
print("grid | start | " + " | ".join(f"lag {lag}" for lag in lags))
for res in args.resolutions:
    for s in args.starts:
        start = spectral_resample(subsample(u[:, s], res, ndim).double(), n, ndim).numpy()
        kwargs = dict(length=data["length"], dt=data["dt"], dt_save=data["dt_save"],
                      n_snapshots=max(lags) + 1)
        if ndim == 1:
            sol = solve_burgers(start, nu.numpy(), **kwargs)
        else:
            forcing = standard_forcing(n, data["length"], data["forcing_amplitude"])
            sol = solve_navier_stokes(start, nu.numpy(), forcing=forcing, **kwargs)
        errors = [relative_l2(subsample(torch.from_numpy(sol[:, lag]), 32, ndim).float(),
                              subsample(u[:, s + lag], 32, ndim)).mean().item() for lag in lags]
        print(f"{res} | {s} | " + " | ".join(f"{e:.4f}" for e in errors), flush=True)
