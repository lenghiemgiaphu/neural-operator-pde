"""Median error of the direct step away from the training grid, on dev_shift only.

    python scripts/grid_table.py      # results/indicator/dev_shift_grids.md
"""
from pathlib import Path

import numpy as np

from indicator_tables import LAG, MAIN, load

GRIDS = {"burgers": (64, 128, 256), "navier_stokes": (32, 64, 128)}


def main() -> None:
    lines = ["# Error on other grids, dev_shift", "",
             "Median over trajectories, then median over seeds; first grid = training grid.", ""]
    for pde, names in MAIN.items():
        lines += [f"## {pde}", "", "| model | condition | "
                  + " | ".join(f"grid {n}" for n in GRIDS[pde]) + " |", "|---" * 5 + "|"]
        for name in names:
            path = Path("runs/indicator/dev_shift") / pde / f"{name}.npz"
            errors = [load(path, n, LAG) for n in GRIDS[pde]]
            for j, cond in enumerate(errors[0]["conditions"]):
                cells = (np.median(np.median(d["error"][:, j], axis=1)) for d in errors)
                lines.append(f"| {name} | {cond} | " + " | ".join(f"{c:.4f}" for c in cells) + " |")
        lines.append("")
    Path("results/indicator/dev_shift_grids.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
