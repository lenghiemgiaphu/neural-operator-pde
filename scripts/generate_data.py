import argparse
import time

import nopde.data.generate as generate
from run_on_ac import on_ac
from nopde.utils.config import load_config

parser = argparse.ArgumentParser(description="Generate datasets")
parser.add_argument("--config", required=True)
parser.add_argument("--set", nargs="*", default=[], help="overrides key=value")
parser.add_argument("--overwrite", action="store_true")
parser.add_argument("--workers", type=int, default=1, help="solver processes")
parser.add_argument("--ac-only", action="store_true",
                    help="start a solver batch only on AC power (Windows laptop)")
solve_chunk = generate._solve_chunk


def solve_on_ac(job):
    """Wait for AC power, then solve one batch (a few minutes)."""
    while not on_ac():
        time.sleep(30)
    return solve_chunk(job)


if __name__ == "__main__":  # worker processes re-import this file on Windows
    args = parser.parse_args()
    if args.ac_only:
        generate._solve_chunk = solve_on_ac
    generate.generate_all(load_config(args.config, args.set), overwrite=args.overwrite,
                          workers=args.workers)
