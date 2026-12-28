"""Accuracy of the reference solvers: tables and one figure in results/convergence/.

    temporal      order of IF-RK4 against exact solutions (Cole-Hopf, manufactured NS)
    exact         Burgers against Cole-Hopf, Navier-Stokes against Taylor-Green
    spatial       error against a finer grid, on random initial data as in the datasets
    data_error    error of the configured data settings (grid and time step separately)

"max" is the largest relative L2 error over samples and snapshots, "median" the median
over samples of each sample's largest error. Takes a few minutes on a laptop.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from nopde.solvers.burgers import solve_burgers
from nopde.solvers.cole_hopf import cole_hopf
from nopde.solvers.initial_conditions import random_field_1d, random_field_2d
from nopde.solvers.navier_stokes import solve_navier_stokes, standard_forcing
from nopde.solvers.spectral import grid
from nopde.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
L = 2 * np.pi
IC_SEED = 2024  # not used by any dataset
CONFIGS = {"burgers": "burgers_fno.yaml", "navier_stokes": "ns_fno.yaml"}
# (reference grid, reference dt, tested grids, samples)
SPATIAL = {"burgers": (2048, 5e-4, (64, 128, 256, 512, 1024), 32),
           "navier_stokes": (256, 0.0125, (32, 64, 128), 4)}


def sample_errors(a, b):
    """Largest relative L2 error over snapshots, per sample; arrays are (B, T, *grid)."""
    axes = tuple(range(2, a.ndim))
    return np.sqrt(((a - b) ** 2).sum(axes) / (b**2).sum(axes)).max(axis=1)


def summary(errors):
    return {"max": float(np.max(errors)), "median": float(np.median(errors))}


def burgers_ic(n):
    x = grid(n, L)
    return np.sin(x) + 0.5 * np.cos(2 * x)


def temporal_burgers():
    u0, nu = burgers_ic(256), 0.1
    exact = cole_hopf(u0, nu, 1.0, L)
    return "burgers", [(dt, np.abs(solve_burgers(
        u0, nu, length=L, dt=dt, dt_save=1.0, n_snapshots=2)[0, 1] - exact).max())
        for dt in (0.04, 0.02, 0.01, 0.005)]


def temporal_ns():
    """Manufactured w = a(t) (cos x + cos 2y), a = 1 + sin(3t)/2, with matching forcing."""
    x, y = np.meshgrid(grid(32, L), grid(32, L), indexing="ij")
    shape, nu = np.cos(x) + np.cos(2 * y), 0.05
    minus_advection = 1.5 * np.sin(x) * np.sin(2 * y)
    laplacian = -np.cos(x) - 4 * np.cos(2 * y)

    def a(t):
        return 1 + 0.5 * np.sin(3 * t)

    def forcing(t):
        return (1.5 * np.cos(3 * t) * shape - a(t) ** 2 * minus_advection
                - nu * a(t) * laplacian)

    return "navier_stokes", [(dt, np.abs(solve_navier_stokes(
        shape, nu, length=L, dt=dt, dt_save=1.0, n_snapshots=2, forcing=forcing)[0, 1]
        - a(1.0) * shape).max()) for dt in (0.1, 0.05, 0.025, 0.0125)]


def exact_solutions():
    rows = []
    for nu in (0.05, 0.1, 0.2, 0.5):
        u0 = burgers_ic(256)
        num = solve_burgers(u0, nu, length=L, dt=1e-3, dt_save=1.0, n_snapshots=2)[0, 1]
        rows.append({"case": "Cole-Hopf", "nu": nu,
                     "max_abs_error": np.abs(num - cole_hopf(u0, nu, 1.0, L)).max()})
    x, y = np.meshgrid(grid(64, L), grid(64, L), indexing="ij")
    w0 = -4 * np.cos(2 * x) * np.cos(2 * y)
    for nu in (2e-3, 5e-2):
        num = solve_navier_stokes(w0, nu, length=L, dt=0.01, dt_save=1.0, n_snapshots=2)[0, 1]
        rows.append({"case": "Taylor-Green (no advection)", "nu": nu,
                     "max_abs_error": np.abs(num - w0 * np.exp(-8 * nu)).max()})
    return rows


def solve_random(pde, n, dt, nu, samples):
    """Trajectories with the initial-data statistics, horizon and forcing of the dataset."""
    d = load_config(ROOT / "configs" / CONFIGS[pde])["data"]
    make_ic, solve = ((random_field_1d, solve_burgers) if pde == "burgers"
                      else (random_field_2d, solve_navier_stokes))
    ic = make_ic(np.random.default_rng(IC_SEED), samples, n, d["ic_kmax"], d["ic_alpha"],
                 d["ic_amplitude"])
    extra = {} if pde == "burgers" else {
        "forcing": standard_forcing(n, d["length"], d["forcing_amplitude"])}
    return solve(ic, nu, length=d["length"], dt=dt, dt_save=d["dt_save"],
                 n_snapshots=d["n_snapshots"], **extra)


def coarsen(u, n, ndim):
    stride = u.shape[-1] // n
    return u[(Ellipsis,) + (slice(None, None, stride),) * ndim]


def spatial(job):
    """Grid and time-step errors for one PDE and viscosity."""
    pde, nu = job
    d = load_config(ROOT / "configs" / CONFIGS[pde])["data"]
    ndim = 1 if pde == "burgers" else 2
    n_ref, dt_ref, grids, samples = SPATIAL[pde]
    reference = solve_random(pde, n_ref, dt_ref, nu, samples)
    rows, runs = [], {}
    for n in grids:
        runs[n] = solve_random(pde, n, dt_ref, nu, samples)
        rows.append({"pde": pde, "nu": nu, "n": n, "samples": samples,
                     **summary(sample_errors(runs[n], coarsen(reference, n, ndim)))})
    configured = solve_random(pde, d["n_fine"], d["dt"], nu, samples)
    if d["dt"] / 2 == dt_ref:  # already solved above
        halved = runs[d["n_fine"]]
    else:
        halved = solve_random(pde, d["n_fine"], d["dt"] / 2, nu, samples)
    space = next(r for r in rows if r["n"] == d["n_fine"])
    time = summary(sample_errors(configured, halved))
    return rows, {"pde": pde, "nu": nu, "n_fine": d["n_fine"], "dt": d["dt"],
                  "samples": samples, "grid_max": space["max"], "grid_median": space["median"],
                  "dt_max": time["max"], "dt_median": time["median"]}


def write(rows, stem: Path):
    header = list(rows[0])
    with open(f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, header)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        lines.append("| " + " | ".join(
            f"{v:.2e}" if isinstance(v, float) and k != "nu" else str(v)
            for k, v in r.items()) + " |")
    Path(f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(temporal, spatial_rows, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors, ink, muted = ("#257de0", "#f47230", "#00b894"), "#0b0b0b", "#52514e"
    markers, names = "osD", {"burgers": "Burgers", "navier_stokes": "Navier-Stokes"}
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    ax = axes[0]
    for i, (pde, points) in enumerate(temporal.items()):
        dt, err = np.array(points).T
        ax.loglog(dt, err, color=colors[i], marker=markers[i], lw=2, ms=6, label=names[pde])
    ax.loglog(dt, 0.2 * err[0] * (dt / dt[0]) ** 4, color=muted, lw=1, ls="--", label="slope 4")
    ax.set(title="Time step, exact solutions", xlabel="dt", ylabel="max abs error at t = 1")
    for ax, pde in zip(axes[1:], SPATIAL):
        rows = [r for r in spatial_rows if r["pde"] == pde]
        for i, nu in enumerate(sorted({r["nu"] for r in rows})):
            part = [r for r in rows if r["nu"] == nu]
            ax.loglog([r["n"] for r in part], [r["max"] for r in part], color=colors[i],
                      marker=markers[i], lw=2, ms=6, label=f"$\\nu$ = {nu:g}")
        grids = SPATIAL[pde][2]
        ax.set_xticks(grids, [str(n) for n in grids])
        ax.minorticks_off()
        ax.set(title=f"{names[pde]}, random data", xlabel="grid points per axis",
               ylabel=f"max rel. L2 error vs n = {SPATIAL[pde][0]}")
    for ax in axes:
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="results/convergence")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for pde, name in CONFIGS.items():
        d = load_config(ROOT / "configs" / name)["data"]
        jobs += [(pde, nu) for nu in (d["nu_ood_low"][0], d["nu_train"][0], d["nu_train"][1])]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(spatial, job) for job in reversed(jobs)]  # slow NS jobs first
        exact, orders = pool.submit(exact_solutions), [pool.submit(f) for f in
                                                       (temporal_burgers, temporal_ns)]
        results = [f.result() for f in reversed(futures)]
        temporal = dict(f.result() for f in orders)
        exact = exact.result()

    spatial_rows = [row for rows, _ in results for row in rows]
    time_rows = []
    for pde, points in temporal.items():
        for i, (dt, err) in enumerate(points):
            order = np.log2(points[i - 1][1] / err) if i else float("nan")
            time_rows.append({"pde": pde, "dt": dt, "max_abs_error": err, "order": f"{order:.2f}"})
    write(time_rows, out / "temporal")
    write(exact, out / "exact")
    write(spatial_rows, out / "spatial")
    write([row for _, row in results], out / "data_error")
    plot(temporal, spatial_rows, out / "convergence.png")
    print(f"wrote tables and convergence.png to {out}")


if __name__ == "__main__":
    main()
