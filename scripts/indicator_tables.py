"""Tables and hypothesis checks for the step-doubling indicator (docs/decisions.md).

    python scripts/indicator_tables.py --split dev_shift

Reads runs/indicator/<split>/, writes results/indicator/<split>_*.md. Everything here uses the
training grid; other grids are listed per condition only.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from nopde.indicator import auroc, risk_coverage, spearman

MAIN = {"burgers": ("fno", "unet", "cnn"), "navier_stokes": ("fno", "unet", "cnn")}
GRID = {"burgers": 64, "navier_stokes": 32}
BAD_FACTOR = {"burgers": 10.0, "navier_stokes": 2.0}  # NS relative errors saturate near 1.4
SCORES = ("defect", "spread", "residual", "roughness", "nu_distance")
LAG, REJECT, REPS = 10, 0.2, 1000


def load(path: Path, n: int, lag: int) -> dict:
    """Arrays (seed, condition, trajectory) without the validation case, plus ``val_*``."""
    with np.load(path) as f:
        seeds = len(f["seeds"])
        out = {"conditions": list(f["conditions"][1:]), "max_lag": int(f["max_lag"]), "seeds": seeds}
        for key in ("error", "error_composed", "defect", "r", "residual", "spread"):
            full = f[f"{key}_n{n}_lag{lag}"]
            out[key] = _trim(full[:, 1:])
            out[f"val_{key}"] = _trim(full[:, :1])[:, 0]
        for key in ("roughness", "nu_distance"):
            out[key] = np.broadcast_to(_trim(f[key][1:]), (seeds, *_trim(f[key][1:]).shape))
    return out


def _trim(a):
    """Drop the NaN padding, which is the same for every row. Failed predictions become inf."""
    padding = np.isnan(a).reshape(-1, a.shape[-1]).all(axis=0)
    return np.nan_to_num(a[..., ~padding], nan=np.inf, posinf=np.inf)


def bad_labels(d: dict, pde: str) -> np.ndarray:
    limit = BAD_FACTOR[pde] * np.median(d["val_error"], axis=1)
    return d["error"] > limit[:, None, None]


def pooled_auroc(score, bad) -> float:
    """AUROC over all conditions, one value per seed, then the mean over seeds."""
    return float(np.mean([auroc(torch.from_numpy(s.ravel().copy()), torch.from_numpy(b.ravel()))
                          for s, b in zip(score, bad)]))


def rejection_gain(score, error) -> float:
    """Drop in mean error from rejecting the REJECT worst scores, over the oracle's drop."""
    gains = []
    for s, e in zip(score, error):
        s, e = torch.from_numpy(s.ravel().copy()), torch.from_numpy(e.ravel().copy())
        keep = round((1 - REJECT) * len(e))
        total = e.mean()
        gains.append(((total - risk_coverage(s, e)[keep - 1])
                      / (total - risk_coverage(e, e)[keep - 1])).item())
    return float(np.mean(gains))


def resamples(d: dict, rng):
    """Bootstrap index sets: seeds, and trajectories within each condition (paired)."""
    seeds, conds, count = d["error"].shape
    for _ in range(REPS):
        s = rng.integers(0, seeds, seeds)[:, None, None]
        yield s, np.arange(conds)[None, :, None], rng.integers(0, count, (conds, count))[None]


def interval(values) -> str:
    low, high = np.quantile(values, [0.025, 0.975])
    return f"[{low:.3f}, {high:.3f}]"


def within_condition(d: dict, key: str) -> np.ndarray:
    """Spearman correlation of a score with the error, shape (seed, condition)."""
    return np.array([[spearman(torch.from_numpy(a.copy()), torch.from_numpy(b.copy()))
                      for a, b in zip(sa, sb)] for sa, sb in zip(d[key], d["error"])])


def main_tables(folder: Path, pde: str) -> list[str]:
    rng = np.random.default_rng(0)
    lines = [f"## {pde}: horizon {LAG} snapshots, grid {GRID[pde]}", "",
             f"Bad: error above {BAD_FACTOR[pde]:g}x the validation median of the same run.", "",
             "| model | bad fraction | " + " | ".join(f"AUROC {s}" for s in SCORES)
             + " | defect - spread, 95 % | rejection gain, 95 % |",
             "|---" * (len(SCORES) + 4) + "|"]
    detail = ["", "| model | condition | error | r | rho defect | rho spread | rho residual |",
              "|---" * 7 + "|"]
    for name in MAIN[pde]:
        path = folder / pde / f"{name}.npz"
        if not path.exists():
            continue
        d = load(path, GRID[pde], LAG)
        bad = bad_labels(d, pde)
        aurocs = {s: pooled_auroc(d[s], bad) for s in SCORES}
        diffs, gains = [], []
        for idx in resamples(d, rng):
            if bad[idx].reshape(len(bad), -1).mean(axis=1).min() == 0:
                continue
            diffs.append(pooled_auroc(d["defect"][idx], bad[idx])
                         - pooled_auroc(d["spread"][idx], bad[idx]))
            gains.append(rejection_gain(d["defect"][idx], d["error"][idx]))
        lines.append(f"| {name} | {bad.mean():.2f} | "
                     + " | ".join(f"{aurocs[s]:.3f}" for s in SCORES)
                     + f" | {interval(diffs)} | {rejection_gain(d['defect'], d['error']):.2f}"
                     f" {interval(gains)} |")
        rho = {s: within_condition(d, s).mean(axis=0) for s in ("defect", "spread", "residual")}
        for j, cond in enumerate(d["conditions"]):
            detail.append(f"| {name} | {cond} | {np.median(d['error'][:, j]):.4f} | "
                          f"{np.median(d['r'][:, j]):.2f} | " + " | ".join(
                              f"{rho[s][j]:.2f}" for s in rho) + " |")
    return lines + detail + [""]


def ratio_table(folder: Path) -> list[str]:
    """H2: does the validation r of a run predict how well D ranks errors inside a condition?"""
    rows, seen = [], set()
    for pde in MAIN:
        for path in sorted((folder / pde).glob("*.npz")):
            d = load(path, GRID[pde], LAG)
            if d["max_lag"] < LAG:
                continue  # the direct step is outside this run's training horizons
            rho = within_condition(d, "defect").mean(axis=1)
            for s in range(d["seeds"]):
                key = (pde, float(np.median(d["val_error"][s])), float(np.median(d["val_r"][s])),
                       float(rho[s]))
                if key in seen:
                    continue  # a tuning run that is identical to a main run
                seen.add(key)
                rows.append((pde, path.stem, *key[1:]))
    lines = ["## Validation r against usefulness of D, one row per trained network", "",
             "| pde | run | median validation error | validation r | mean within-condition rho |",
             "|---" * 5 + "|"]
    lines += [f"| {p} | {n} | {e:.4f} | {r:.2f} | {q:.2f} |" for p, n, e, r, q in rows]
    rng = np.random.default_rng(1)
    for label, pdes in (("all", tuple(MAIN)), ("burgers only", ("burgers",)),
                        ("navier_stokes only", ("navier_stokes",))):
        part = [row for row in rows if row[0] in pdes]
        names = sorted({row[:2] for row in part})
        if len(names) < 4:
            continue

        def corr(sample):
            r, q = torch.tensor([[row[3], row[4]] for row in sample], dtype=torch.float64).T
            return spearman(r, q)

        groups = [[row for row in part if row[:2] == key] for key in names]
        boot = [corr(sum((groups[i] for i in rng.integers(0, len(groups), len(groups))), []))
                for _ in range(REPS)]
        spread = np.quantile([row[3] for row in part], [0.1, 0.9])
        lines += ["", f"{label}: {len(part)} networks, Spearman {corr(part):.2f} "
                  f"{interval(boot)} (bootstrap over run names); validation r, 10-90 %: "
                  f"{spread[0]:.2f} to {spread[1]:.2f}."]
    return lines + [""]


def width_table(folder: Path) -> list[str]:
    """H3: the wider Navier-Stokes FNO against each seed of the main FNO. No ensemble spread:
    the wider network has one seed."""
    pde, scores = "navier_stokes", ("defect", "residual", "roughness")
    lines = ["## Wider Navier-Stokes FNO against the main FNO, one row per network", "",
             "| run | seed | median validation error | validation r | mean within-condition rho | "
             + " | ".join(f"AUROC {s}" for s in scores) + " |", "|---" * 8 + "|"]
    detail = ["", "| run | condition | error | r | rho defect |", "|---" * 5 + "|"]
    for path in [folder / pde / "fno.npz", *sorted((folder / pde).glob("trial_fno_w32_*.npz"))]:
        if not path.exists():
            continue
        d = load(path, GRID[pde], LAG)
        bad, rho = bad_labels(d, pde), within_condition(d, "defect")
        for s in range(d["seeds"]):
            aurocs = [pooled_auroc(d[k][s : s + 1], bad[s : s + 1]) for k in scores]
            lines.append(f"| {path.stem} | {s} | {np.median(d['val_error'][s]):.4f} | "
                         f"{np.median(d['val_r'][s]):.3f} | {rho[s].mean():.3f} | "
                         + " | ".join(f"{a:.3f}" for a in aurocs) + " |")
            detail += [f"| {path.stem} seed {s} | {c} | {np.median(d['error'][s, j]):.4f} | "
                       f"{np.median(d['r'][s, j]):.2f} | {rho[s, j]:.2f} |"
                       for j, c in enumerate(d["conditions"])]
    return lines + detail + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev_shift")
    args = parser.parse_args()
    folder, out = Path("runs/indicator") / args.split, Path("results/indicator")
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# Step-doubling indicator on {args.split}", ""]
    for pde in MAIN:
        if (folder / pde).exists():
            lines += main_tables(folder, pde)
    (out / f"{args.split}_main.md").write_text("\n".join(lines), encoding="utf-8")
    (out / f"{args.split}_ratio.md").write_text("\n".join(ratio_table(folder)), encoding="utf-8")
    (out / f"{args.split}_width.md").write_text("\n".join(width_table(folder)), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
