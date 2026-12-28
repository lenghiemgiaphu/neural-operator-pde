"""Train every run of a sweep file for every seed. Safe to restart."""
import argparse
from pathlib import Path

import torch
import yaml

from nopde.data.generate import generate_all
from nopde.train import train
from nopde.utils.config import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--sweep", required=True)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--test", action="store_true",
                    help="also score the test splits (only after model selection)")
args = parser.parse_args()
sweep_path = Path(args.sweep)
sweep = yaml.safe_load(sweep_path.read_text())
names = [r["name"] for r in sweep["runs"]]
if len(names) != len(set(names)):
    raise ValueError("run names in a sweep must be unique")
for run in sweep["runs"]:
    for seed in sweep["seeds"]:
        overrides = [*run.get("set", []), f"name={run['name']}", f"seed={seed}"]
        cfg = load_config(sweep_path.parent / run["config"], overrides)
        generate_all(cfg)
        train(cfg, f"runs/{cfg['pde']}/{cfg['name']}/seed{seed}", device=args.device,
              run_test=args.test)
