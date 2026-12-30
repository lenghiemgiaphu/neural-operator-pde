"""Generate one distribution-shift set, for example:

    python scripts/generate_shift.py --shift configs/shift_burgers.yaml --split dev_shift --workers 4
"""
import argparse

from nopde.data.shift import SHIFT_STREAMS, generate_shift, load_shift

if __name__ == "__main__":  # worker processes re-import this file on Windows
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", required=True)
    parser.add_argument("--split", required=True, choices=SHIFT_STREAMS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(generate_shift(load_shift(args.shift), args.split, args.workers))
