import argparse

import torch

from nopde.train import train
from nopde.utils.config import load_config

parser = argparse.ArgumentParser(description="Train one model with one seed")
parser.add_argument("--config", required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--set", nargs="*", default=[], help="overrides key=value")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--test", action="store_true",
                    help="also score the test splits (only after model selection)")
args = parser.parse_args()
cfg = load_config(args.config, [*args.set, f"seed={args.seed}"])
train(cfg, f"runs/{cfg['pde']}/{cfg['name']}/seed{args.seed}", device=args.device,
      run_test=args.test)
