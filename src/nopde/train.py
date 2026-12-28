"""Training loop with validation-based model selection, resume and final testing."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .data.dataset import check_dataset, load_split, pair_batches, subsample
from .data.generate import SPLITS
from .evaluate import evaluate_lag
from .losses import physics_loss, relative_l2, spectral_resample
from .models.operator import build_model, count_parameters
from .solvers.navier_stokes import standard_forcing
from .utils.seed import set_seed


def _git_commit() -> str:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        return rev + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def validate(model, u, nu, cfg, device) -> float:
    lags = [l for l in cfg["eval"]["lags"] if l <= cfg["train"]["max_lag"]] or [1]
    return float(np.mean([evaluate_lag(
        model, u, nu, lag=l, dt_save=cfg["data"]["dt_save"],
        resolution=cfg["train"]["resolution"], batch_size=cfg["eval"]["batch_size"],
        device=device) for l in lags]))


def test_metrics(model, cfg, device) -> list[dict]:
    """One row per split x resolution x lag x inference mode."""
    t, e, data = cfg["train"], cfg["eval"], cfg["data"]
    rows = []
    for split in [s for s in SPLITS if s.startswith("test")]:
        u, nu = load_split(data["dir"], split)
        for res in e["resolutions"]:
            for lag in [l for l in e["lags"] if l < u.shape[1]]:
                common = dict(lag=lag, dt_save=data["dt_save"], resolution=res,
                              batch_size=e["batch_size"], device=device)
                modes = {"native": (model, None), "persistence": (None, None)}
                if res != t["resolution"]:
                    modes["resample"] = (model, t["resolution"])
                for mode, (m, base) in modes.items():
                    try:
                        err = evaluate_lag(m, u, nu, train_resolution=base, **common)
                    except ValueError as exc:  # e.g. grid incompatible with the model
                        print(f"skip {split} res={res} {mode}: {exc}")
                        continue
                    rows.append({"split": split, "resolution": res, "lag": lag,
                                 "ood_time": lag > t["max_lag"], "mode": mode,
                                 "rel_l2": err})
    return rows


def train(cfg: dict, run_dir: str | Path, device: str = "cpu",
          stop_after_epoch: int | None = None, run_test: bool = True) -> dict:
    """Train one seed. Re-running with the same ``run_dir`` resumes from last.pt."""
    check_dataset(cfg)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists() and yaml.safe_load(cfg_path.read_text()) != cfg:
        raise RuntimeError(f"{run_dir} holds a run with a different config")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    set_seed(cfg["seed"])
    t, data, pde = cfg["train"], cfg["data"], cfg["pde"]
    ndim = 1 if pde == "burgers" else 2

    u_train, nu_train = load_split(data["dir"], "train")
    if t["n_train"] > len(u_train):
        raise ValueError("train.n_train exceeds the generated data")
    u_train = subsample(u_train[: t["n_train"]], t["resolution"], ndim).contiguous()
    nu_train = nu_train[: t["n_train"]]
    u_val, nu_val = load_split(data["dir"], "val")

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps = -(-t["n_train"] * t["pairs_per_traj"] // t["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"] * steps)

    phys_res = t["physics_resolution"] or t["resolution"]
    forcing = None
    if pde == "navier_stokes":
        forcing = torch.as_tensor(standard_forcing(
            phys_res, data["length"], data["forcing_amplitude"]),
            dtype=torch.float32, device=device)

    state = {"epoch": 0, "best_val": float("inf"), "seconds": 0.0, "history": []}
    last = run_dir / "last.pt"
    if last.exists():
        ckpt = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        state = ckpt["state"]

    end = min(t["epochs"], stop_after_epoch or t["epochs"])
    for epoch in range(state["epoch"], end):
        tic = time.perf_counter()
        model.train()
        sums = {"data": 0.0, "physics": 0.0}
        count = 0
        phys_rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], epoch, 1]))
        for u_in, u_out, nu, delta in pair_batches(
                u_train, nu_train, dt_save=data["dt_save"], max_lag=t["max_lag"],
                pairs_per_traj=t["pairs_per_traj"], batch_size=t["batch_size"],
                seed=cfg["seed"], epoch=epoch):
            u_in, u_out = u_in.to(device), u_out.to(device)
            nu, delta = nu.to(device), delta.to(device)
            loss = u_in.new_zeros(())
            if t["data_weight"] > 0:
                data_loss = relative_l2(model(u_in, nu, delta), u_out).mean()
                loss = loss + t["data_weight"] * data_loss
                sums["data"] += data_loss.item() * len(u_in)
            if t["physics_weight"] > 0:
                # Random horizons in (0, max]: the residual needs no labels.
                d_col = torch.as_tensor(
                    phys_rng.uniform(0, t["max_lag"] * data["dt_save"], len(u_in)),
                    dtype=delta.dtype, device=device)
                u_col = spectral_resample(u_in, phys_res, ndim)
                p_loss = physics_loss(model, u_col, nu, d_col, pde=pde,
                                      length=data["length"], forcing=forcing)
                loss = loss + t["physics_weight"] * p_loss
                sums["physics"] += p_loss.item() * len(u_in)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            sched.step()
            count += len(u_in)

        model.eval()
        val = validate(model, u_val, nu_val, cfg, device)
        state["epoch"] = epoch + 1
        state["seconds"] += time.perf_counter() - tic
        row = {"epoch": epoch + 1, "val_rel_l2": val,
               **{f"train_{k}": v / count for k, v in sums.items()}}
        state["history"].append(row)
        print(json.dumps(row), flush=True)
        if val < state["best_val"]:
            state["best_val"] = val
            torch.save(model.state_dict(), run_dir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "state": state}, last)

    result = {
        "name": cfg["name"], "seed": cfg["seed"], "model": cfg["model"]["name"],
        "parameters": count_parameters(model), "best_val": state["best_val"],
        "epochs_done": state["epoch"], "train_seconds": state["seconds"],
        "history": state["history"],
        "environment": {"git": _git_commit(), "torch": torch.__version__,
                        "python": platform.python_version(), "device": str(device)},
    }
    if run_test and state["epoch"] == t["epochs"]:
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device,
                                         weights_only=True))
        model.eval()
        result["test"] = test_metrics(model, cfg, device)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
