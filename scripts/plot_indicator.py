"""Figures of the paper from runs/indicator/<split> and results/indicator/<split>_failure.csv.

    python scripts/plot_indicator.py --split test_shift      # results/figures/<split>_*.pdf, .png
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import NullFormatter

from indicator_tables import GRID, LAG, load
from nopde.indicator import risk_coverage

INK, MUTED, RULE = "#0b0b0b", "#52514e", "#e1e0d9"
MODELS = {"fno": ("FNO", "#257de0", "o"), "unet": ("U-Net", "#f47230", "s"),
          "cnn": ("CNN", "#00b894", "^")}
SCORES = {"error": ("true error (best possible)", MUTED, "--"),
          "defect": ("step doubling", "#257de0", "-"), "spread": ("ensemble", "#f47230", "-"),
          "roughness": ("input roughness", "#00b894", "-")}
TITLES = {"burgers": "Burgers", "navier_stokes": "Navier-Stokes"}

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "axes.titlelocation": "left",
    "axes.titlesize": 9, "pdf.fonttype": 42, "savefig.dpi": 200})


def viscosity_only(name: str) -> bool:
    return name == "in_range" or (name.startswith("nu_") and "slope" not in name)


def save(fig, out: Path, name: str) -> None:
    for kind in ("pdf", "png"):
        date = {"CreationDate": None} if kind == "pdf" else None  # same input, same file
        fig.savefig(out / f"{name}.{kind}", bbox_inches="tight", metadata=date)
    plt.close(fig)


def scatter(folder: Path, out: Path, split: str) -> None:
    """Defect against true error for the first FNO seed: one point per trajectory."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), layout="constrained")
    for ax, pde in zip(axes, TITLES):
        d = load(folder / pde / "fno.npz", GRID[pde], LAG)
        keep = np.array([viscosity_only(c) for c in d["conditions"]])
        groups = {"initial spectrum changed": (~keep, "#00b894", "^"),
                  "training spectrum": (keep, "#257de0", "o")}
        for label, (mask, color, marker) in groups.items():
            ax.scatter(d["defect"][0][mask].ravel(), d["error"][0][mask].ravel(), s=9, c=color,
                       marker=marker, alpha=0.55, linewidths=0, label=label)
        ax.set(xscale="log", yscale="log", title=TITLES[pde],
               xlabel="step-doubling defect (relative)")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(bottom=min(0.09, ax.get_ylim()[0]))  # at least one labelled decade
    axes[0].set_ylabel("error of the direct step (relative)")
    axes[0].legend(loc="upper left", handletextpad=0.2)
    save(fig, out, f"{split}_scatter")


def shared(table: Path, out: Path, split: str) -> None:
    """Within-condition rank correlation of D against the shared error phi."""
    with open(table, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True, sharex=True,
                             layout="constrained")
    for ax, pde in zip(axes, TITLES):
        for model, (label, color, marker) in MODELS.items():
            part = [r for r in rows if r["pde"] == pde and r["model"] == model]
            ax.scatter([float(r["phi"]) for r in part], [float(r["rho_D"]) for r in part], s=30,
                       c=color, marker=marker, edgecolors="white", linewidths=0.6, label=label)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set(title=TITLES[pde], xlabel="shared error, median within a condition")
    axes[0].set_ylabel("rank correlation of D and error\nwithin a condition")
    # One row below the zero line, so that no legend marker looks like a data point.
    axes[0].legend(loc="lower left", ncols=3, handletextpad=0.1, columnspacing=1.0)
    save(fig, out, f"{split}_shared")


def rejection(folder: Path, out: Path, split: str) -> list[str]:
    """Mean error of the kept samples when the worst-scored ones go to a solver (FNO).

    Returns csv lines with the curves at every 10 %, for the numbers quoted in the paper.
    """
    table = ["pde,score," + ",".join(f"reject_{q}" for q in range(0, 81, 10))]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True, layout="constrained")
    for ax, pde in zip(axes, TITLES):
        d = load(folder / pde / "fno.npz", GRID[pde], LAG)
        for key, (label, color, style) in SCORES.items():
            curves = []
            for s, e in zip(d[key], d["error"]):
                s, e = torch.from_numpy(s.ravel().copy()), torch.from_numpy(e.ravel().copy())
                curves.append((risk_coverage(s, e) / e.mean()).numpy())
            curve = np.mean(curves, axis=0)
            rejected = 100 * (1 - np.arange(1, len(curve) + 1) / len(curve))
            kept = [round((1 - q / 100) * len(curve)) - 1 for q in range(0, 81, 10)]
            table.append(f"{pde},{key}," + ",".join(f"{curve[i]:.4f}" for i in kept))
            ax.plot(rejected, curve, color=color, linestyle=style, label=label,
                    linewidth=3.0 if key == "spread" else 1.3,  # wide: D lies on top of it
                    zorder=2 if key == "spread" else 3)
        ax.set(title=TITLES[pde], xlabel="sent to the solver (%)", xlim=(0, 80), ylim=(0, 1.02))
    axes[0].set_ylabel("mean error of the rest\n(1 = nothing rejected)")
    axes[0].legend(loc="upper right", handlelength=1.6)
    save(fig, out, f"{split}_rejection")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev_shift")
    args = parser.parse_args()
    folder, out = Path("runs/indicator") / args.split, Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    scatter(folder, out, args.split)
    shared(Path("results/indicator") / f"{args.split}_failure.csv", out, args.split)
    curves = rejection(folder, out, args.split)
    (Path("results/indicator") / f"{args.split}_rejection.csv").write_text(
        "\n".join(curves) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
