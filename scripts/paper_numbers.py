"""Numbers quoted in report/main.tex that no other table holds. Only reads saved arrays.

    python scripts/paper_numbers.py      # results/indicator/paper_numbers.md
"""
from pathlib import Path

import numpy as np
import torch

from indicator_tables import GRID, LAG, MAIN, load, within_condition
from nopde.indicator import spearman
from plot_indicator import viscosity_only

SCORES = Path("runs/indicator")


def span(values, digits: int = 2) -> str:
    return f"{np.min(values):.{digits}f} to {np.max(values):.{digits}f}"


def score_lines(pde: str, name: str, d: dict) -> list[str]:
    keep = np.array([viscosity_only(c) for c in d["conditions"]])
    first = d["error"][0]
    cloud = spearman(torch.from_numpy(d["defect"][0][keep].ravel().copy()),
                     torch.from_numpy(first[keep].ravel().copy()))
    rho = [within_condition(d, key)[:, keep].mean() for key in ("defect", "spread")]
    return [f"| {pde} | {name} | {rho[0]:.3f} | {rho[1]:.3f} | {first.min():.1e} to "
            f"{first.max():.1e} | {cloud:.2f} |"]


def main() -> None:
    lines = ["# Numbers quoted in the paper", "", "## test_shift, main horizon, training grid", "",
             "rho: within-condition rank correlation with the error, mean over seeds and over the "
             "conditions that keep the training spectrum. The last two columns are for seed 0; the "
             "last one pools all trajectories of those conditions.", "",
             "| pde | model | rho D | rho ensemble | range of the error | pooled rank correlation |",
             "|---" * 6 + "|"]
    for pde, names in MAIN.items():
        for name in names:
            lines += score_lines(pde, name, load(SCORES / "test_shift" / pde / f"{name}.npz",
                                                 GRID[pde], LAG))
    d = load(SCORES / "test_shift/navier_stokes/fno.npz", GRID["navier_stokes"], LAG)
    lines += ["", "## Navier-Stokes FNO, test_shift: defect of the samples with an error above 3", "",
              "| seed | samples | defect, smallest to largest | median |", "|---|---|---|---|"]
    for s, (error, defect) in enumerate(zip(d["error"], d["defect"])):
        large = defect[error > 3]
        lines.append(f"| {s} | {len(large)} | {span(large)} | {np.median(large):.2f} |")
    lines += ["", "## Navier-Stokes U-Net, dev_shift: median error per seed on finer grids", "",
              "| grid | condition | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|---|"]
    for n in (64, 128):
        d = load(SCORES / "dev_shift/navier_stokes/unet.npz", n, LAG)
        for j, cond in enumerate(d["conditions"]):
            medians = np.median(d["error"][:, j], axis=1)
            if medians.max() > 3:  # only the conditions where a seed diverges
                lines.append(f"| {n} | {cond} | " + " | ".join(f"{m:.3g}" for m in medians) + " |")
    Path("results/indicator/paper_numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
