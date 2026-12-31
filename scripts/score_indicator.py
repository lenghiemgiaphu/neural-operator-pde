"""Score trained runs with the step-doubling indicator and its competitors.

    python scripts/score_indicator.py --shift configs/shift_burgers.yaml --split dev_shift

Writes one file per run name to runs/indicator/<split>/<pde>/<name>.npz. Arrays have axes
(seed, condition, trajectory); condition 0 is the validation split, the others follow the shift
file. Keys end in the evaluation grid and lag, for example ``error_n64_lag10``.
``test_shift`` is refused without --final: it is scored once, after the analysis is fixed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from nopde.data.dataset import load_split, subsample
from nopde.data.shift import SHIFT_STREAMS, load_shift
from nopde.indicator import (error_ratio, relative_defect, relative_residual, roughness,
                             shared_error, step_doubling)
from nopde.losses import relative_l2
from nopde.models.operator import build_model
from nopde.solvers.navier_stokes import standard_forcing


def load_runs(folder: Path) -> tuple[list[dict], list]:
    """Configs and models of all finished seeds in ``runs/<pde>/<name>``."""
    configs, models = [], []
    for run in sorted(folder.glob("seed*")):
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        done = run / "metrics.json"
        if not done.exists() or json.loads(done.read_text())["epochs_done"] < cfg["train"]["epochs"]:
            continue
        model = build_model(cfg)
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        configs.append(cfg)
        models.append(model.eval())
    return configs, models


def score(models, u0, target, nu, horizon, *, cfg, batch_size=50) -> dict:
    """Scores of all seeds for one condition, grid and horizon. u0, target: (N, *grid)."""
    ndim, n = u0.ndim - 1, u0.shape[-1]
    fine = max(n, 256 if ndim == 1 else 128)
    d = cfg["data"]
    forcing = None
    if ndim == 2:
        forcing = torch.from_numpy(
            standard_forcing(fine, d["length"], d["forcing_amplitude"])).float()
    parts = []
    for i in range(0, len(u0), batch_size):
        x, y, v = u0[i : i + batch_size], target[i : i + batch_size], nu[i : i + batch_size]
        delta, out, preds = torch.full((len(x),), horizon), {}, []
        for model in models:
            direct, composed, _ = step_doubling(model, x, v, delta)
            preds.append(direct)
            for key, value in {
                "error": relative_l2(direct, y), "error_composed": relative_l2(composed, y),
                "defect": relative_defect(direct, composed), "r": error_ratio(direct, composed, y),
                "shared": shared_error(direct, composed, y),
                "residual": relative_residual(model, x, v, delta, pde=cfg["pde"], n=fine,
                                              length=d["length"], forcing=forcing),
            }.items():
                out.setdefault(key, []).append(value)
        preds = torch.stack(preds)
        mean = preds.mean(dim=0)
        spread = (preds - mean).flatten(2).norm(dim=2).pow(2).mean(dim=0).sqrt()
        out["spread"] = [spread / mean.flatten(1).norm(dim=1)] * len(models)
        parts.append({k: torch.stack(v) for k, v in out.items()})
    return {k: torch.cat([p[k] for p in parts], dim=1).numpy() for k in parts[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", required=True)
    parser.add_argument("--split", required=True, choices=SHIFT_STREAMS)
    parser.add_argument("--names", nargs="*", help="run names; default: every finished run")
    parser.add_argument("--grids", nargs="*", type=int, help="default: the training grid")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--final", action="store_true", help="allow scoring test_shift")
    args = parser.parse_args()
    if args.split == "test_shift" and not args.final:
        raise SystemExit("test_shift is scored once, at the end: add --final if that is now")
    torch.set_num_threads(args.threads)

    spec = load_shift(args.shift)
    base, lags = spec["cfg"], spec["lags"]
    pde, ndim = base["pde"], 1 if base["pde"] == "burgers" else 2
    with np.load(Path(spec["dir"]) / f"{args.split}.npz") as f:
        shift_u, shift_nu = torch.from_numpy(f["u"]), torch.from_numpy(f["nu"])
    val_u, val_nu = load_split(base["data"]["dir"], "val")
    cases = [(val_u[:, [0, *lags]], val_nu), *zip(shift_u, shift_nu)]
    grids = args.grids or [base["train"]["resolution"]]
    out_dir = Path("runs/indicator") / args.split / pde
    out_dir.mkdir(parents=True, exist_ok=True)

    folders = sorted(p for p in Path("runs", pde).iterdir() if p.is_dir())
    for folder in folders:
        if args.names and folder.name not in args.names:
            continue
        configs, models = load_runs(folder)
        if not models:
            continue
        if configs[0]["data"]["dt_save"] != base["data"]["dt_save"]:
            raise ValueError(f"{folder}: other dt_save than the shift set")
        # The case with the fewest trajectories is padded with NaN to one array shape.
        width = max(len(nu) for _, nu in cases)
        arrays = {}
        for n in grids:
            for j, lag in enumerate(lags, start=1):
                rows = [score(models, subsample(u[:, 0], n, ndim).contiguous(),
                              subsample(u[:, j], n, ndim).contiguous(), nu,
                              lag * base["data"]["dt_save"], cfg=base) for u, nu in cases]
                for key in rows[0]:
                    pad = [np.pad(r[key], ((0, 0), (0, width - r[key].shape[1])),
                                  constant_values=np.nan) for r in rows]
                    arrays[f"{key}_n{n}_lag{lag}"] = np.stack(pad, axis=1)
        low, high = base["data"]["nu_train"]
        outside = [torch.log(nu / high).clamp_min(0) + torch.log(low / nu).clamp_min(0)
                   for _, nu in cases]
        rough = [roughness(subsample(u[:, 0], base["train"]["resolution"], ndim).contiguous())
                 for u, _ in cases]
        for key, rows in {"nu_distance": outside, "roughness": rough}.items():
            arrays[key] = np.stack([np.pad(r.numpy(), (0, width - len(r)), constant_values=np.nan)
                                    for r in rows])
        np.savez(out_dir / f"{folder.name}.npz", **arrays,
                 seeds=[c["seed"] for c in configs], max_lag=configs[0]["train"]["max_lag"],
                 conditions=["val", *(c["name"] for c in spec["conditions"])])
        print(f"{folder}: {len(models)} seeds", flush=True)


if __name__ == "__main__":
    main()
