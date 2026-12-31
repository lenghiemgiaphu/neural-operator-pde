"""When does the step-doubling defect D fail? Checks F2 to F4 of docs/decisions.md.

    python scripts/failure_tables.py --split dev_shift

Reads runs/indicator/<split>/ and writes results/indicator/<split>_failure.md (and .csv with
one row per model and condition, which scripts/plot_indicator.py draws).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from indicator_tables import (GRID, LAG, MAIN, REPS, _trim, bad_labels, interval, load,
                              pooled_auroc, resamples, within_condition)
from nopde.indicator import spearman

COLUMNS = ("phi", "r", "error spread", "rho D", "rho ensemble")


def corr(x, y) -> float:
    return spearman(torch.tensor(np.asarray(x)), torch.tensor(np.asarray(y)))


def load_shared(path: Path, pde: str) -> dict:
    d = load(path, GRID[pde], LAG)
    with np.load(path) as f:
        d["shared"] = _trim(f[f"shared_n{GRID[pde]}_lag{LAG}"][:, 1:])
    return d


def condition_rows(d: dict) -> np.ndarray:
    """(condition, column) with ``COLUMNS``: medians over trajectories, then means over seeds."""
    return np.stack([np.median(d["shared"], axis=2).mean(axis=0),
                     np.median(d["r"], axis=2).mean(axis=0),
                     np.log(d["error"]).std(axis=2).mean(axis=0),
                     within_condition(d, "defect").mean(axis=0),
                     within_condition(d, "spread").mean(axis=0)], axis=1)


def hidden_failure(d: dict, pde: str) -> str:
    """F2 and F3: pooled AUROC next to the rank correlation inside the viscosity conditions."""
    keep = [j for j, c in enumerate(d["conditions"])
            if c == "in_range" or (c.startswith("nu_") and "slope" not in c)]
    bad, rng = bad_labels(d, pde), np.random.default_rng(0)
    inside, gaps = [], []
    for k, idx in enumerate(resamples(d, rng)):
        if k == REPS // 5:  # correlations are slow; 200 resamples are enough for a 95 % interval
            break
        sample = {key: d[key][idx][:, keep] for key in ("defect", "error")}
        inside.append(within_condition(sample, "defect").mean())
        gaps.append(pooled_auroc(d["roughness"][idx], bad[idx])
                    - pooled_auroc(d["defect"][idx], bad[idx]))
    auroc_d, auroc_in = (pooled_auroc(d[k], bad) for k in ("defect", "roughness"))
    rho = within_condition(d, "defect")[:, keep].mean()
    return (f"{auroc_d:.3f} | {rho:.2f} {interval(inside)} | {auroc_in:.3f} | "
            f"{auroc_in - auroc_d:+.3f} {interval(gaps)}")


def explained(rows: dict[str, np.ndarray], column: int) -> str:
    """Spearman of a column with rho D over models x conditions, bootstrap over conditions."""
    table = np.stack(list(rows.values()))  # (model, condition, column)
    rng = np.random.default_rng(1)
    count = table.shape[1]
    boot = []
    for _ in range(REPS):
        t = table[:, rng.integers(0, count, count)]
        boot.append(corr(t[..., column].ravel(), t[..., 3].ravel()))
    return f"{corr(table[..., column].ravel(), table[..., 3].ravel()):.2f} {interval(boot)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev_shift")
    args = parser.parse_args()
    folder, out = Path("runs/indicator") / args.split, Path("results/indicator")
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# When the step-doubling defect fails, {args.split}", ""]
    csv = ["pde,model,condition," + ",".join(c.replace(" ", "_") for c in COLUMNS)]
    summary = ["## What goes with the failure", "",
               "Spearman with rho D over models x conditions; 95 % bootstrap over conditions.", "",
               "| pde | phi | r | error spread |", "|---|---|---|---|"]
    for pde, names in MAIN.items():
        data = {n: load_shared(folder / pde / f"{n}.npz", pde) for n in names
                if (folder / pde / f"{n}.npz").exists()}
        rows = {n: condition_rows(d) for n, d in data.items()}
        lines += [f"## {pde}", "", "| model | pooled AUROC D | rho D inside viscosity conditions "
                  "| pooled AUROC roughness | roughness - D |", "|---" * 5 + "|"]
        lines += [f"| {n} | {hidden_failure(d, pde)} |" for n, d in data.items()]
        lines += ["", "| model | condition | " + " | ".join(COLUMNS) + " |",
                  "|---" * (2 + len(COLUMNS)) + "|"]
        for n, table in rows.items():
            for cond, row in zip(data[n]["conditions"], table):
                lines.append(f"| {n} | {cond} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
                csv.append(f"{pde},{n},{cond}," + ",".join(f"{v:.5f}" for v in row))
        lines.append("")
        summary.append(f"| {pde} | " + " | ".join(explained(rows, c) for c in range(3)) + " |")
    (out / f"{args.split}_failure.md").write_text("\n".join(lines + summary) + "\n",
                                                  encoding="utf-8")
    (out / f"{args.split}_failure.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    print("\n".join(lines + summary))


if __name__ == "__main__":
    main()
