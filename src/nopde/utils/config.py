"""YAML configuration with a single source of truth for keys, types and defaults.

A YAML file only lists what differs from ``DEFAULTS`` (or from its ``base`` file).
Unknown keys are an error, so a typo cannot silently fall back to a default.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "name": "experiment",
    "pde": "burgers",  # "burgers" | "navier_stokes"
    "seed": 0,  # model init and batch order; the data has its own seed
    "data": {
        "dir": "data/burgers",
        "data_seed": 1234,
        "length": 6.283185307179586,  # periodic domain size (2*pi)
        "n_fine": 1024,  # solver grid
        "n_store": 256,  # saved grid, must divide n_fine
        "dt": 0.001,
        "dt_save": 0.1,
        "n_snapshots": 21,
        "solver_batch": 100,
        "n_train": 1000,
        "n_val": 100,
        "n_test": 200,
        "nu_train": [0.05, 0.2],
        "nu_ood_low": [0.02, 0.05],
        "nu_ood_high": [0.2, 0.5],
        "ic_kmax": 8,
        "ic_alpha": 2.0,
        "ic_amplitude": 1.0,
        "forcing_amplitude": 0.0,  # Navier-Stokes only
    },
    "model": {
        "name": "fno",  # "fno" | "cnn" | "unet"
        "width": 32,
        "modes": 16,
        "n_layers": 4,
        "depth": 3,  # U-Net only
        "kernel_size": 5,  # CNN only
        "dilations": [1, 2, 4, 8],  # CNN only, cycled over the layers
        "use_grid": False,
        "hard_ic": True,
        "match_params": 0,  # >0: choose width so the parameter count is closest
    },
    "train": {
        "n_train": 1000,  # subset of data.n_train (data-amount ablation)
        "resolution": 64,
        "max_lag": 10,  # longest training horizon, in saved snapshots
        "pairs_per_traj": 8,
        "batch_size": 32,
        "epochs": 100,
        "lr": 1.0e-3,
        "weight_decay": 1.0e-4,
        "grad_clip": 1.0,
        "data_weight": 1.0,
        "physics_weight": 0.0,
        "physics_resolution": 0,  # 0: same as train.resolution
    },
    "eval": {
        "resolutions": [64, 128, 256],
        "lags": [1, 5, 10, 15, 20],
        "starts": [0, 5, 10],  # start times reported separately, in saved snapshots
        "batch_size": 100,
    },
}


def _merge(base: dict, new: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for key, value in new.items():
        where = f"{path}{key}"
        if key not in out:
            raise KeyError(f"unknown config key: {where}")
        if isinstance(out[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"{where} must be a mapping")
            out[key] = _merge(out[key], value, where + ".")
        else:
            out[key] = _coerce(out[key], value, where)
    return out


def _coerce(default, value, where: str):
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{where} must be true or false")
        return value
    if isinstance(default, float):
        return float(value)  # PyYAML reads "1e-3" as a string
    if isinstance(default, int):
        if float(value) != int(float(value)):
            raise TypeError(f"{where} must be an integer")
        return int(float(value))
    if isinstance(default, list):
        if not isinstance(value, list):
            raise TypeError(f"{where} must be a list")
        return [type(default[0])(v) for v in value]
    return type(default)(value)


def _read_raw(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text()) or {}
    base = raw.pop("base", None)
    if base is None:
        return raw
    parent = _read_raw(path.parent / base)

    def deep(a: dict, b: dict) -> dict:
        for k, v in b.items():
            a[k] = deep(a.get(k, {}), v) if isinstance(v, dict) else v
        return a

    return deep(parent, raw)


def parse_overrides(items: list[str]) -> dict:
    """Turn ``["train.lr=3e-4"]`` into ``{"train": {"lr": "3e-4"}}``."""
    out: dict = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value: {item}")
        node = out
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return out


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        cfg = _merge(cfg, _read_raw(Path(path)))
    if overrides:
        cfg = _merge(cfg, parse_overrides(overrides))
    return cfg
