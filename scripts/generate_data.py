import argparse

from nopde.data.generate import generate_all
from nopde.utils.config import load_config

parser = argparse.ArgumentParser(description="Generate datasets")
parser.add_argument("--config", required=True)
parser.add_argument("--set", nargs="*", default=[], help="overrides key=value")
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()
generate_all(load_config(args.config, args.set), overwrite=args.overwrite)
