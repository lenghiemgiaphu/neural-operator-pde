# neural-operator-pde

Can a neural operator tell you when its own prediction is wrong? This project trains Fourier Neural Operators (FNO), U-Nets and CNNs from scratch on two PDEs and tests **step doubling**: compare one step of length 2s with two steps of length s, and use the gap *D* as an error signal that needs no reference solution.

## Project structure

```text
├── configs/      # YAML configs for models, tuning, sweeps, and shifted test sets
├── docs/         # Audit, decisions, progress log, and a tutorial in Vietnamese
├── report/       # LaTeX source for the technical paper
├── results/      # Solver checks, validation and indicator tables, and figures
├── scripts/      # CLI scripts for data, training, scoring, tables, and figures
├── src/nopde/    # Core solvers, data, models, losses, training, and indicator code
└── tests/        # Unit tests for solvers, models, losses, indicator, and pipeline
```

## What's inside

| Component | File |
|---|---|
| Pseudo-spectral solvers (2/3 dealiasing, integrating-factor RK4) | `src/nopde/solvers/` |
| Spectral convolution in 1D and 2D, written from scratch | `src/nopde/models/spectral_conv.py` |
| FNO backbone | `src/nopde/models/fno.py` |
| Periodic CNN and U-Net baselines | `src/nopde/models/baselines.py` |
| Shared wrapper: `u + Δ·N(u, log ν, Δ)` and parameter matching | `src/nopde/models/operator.py` |
| Relative L2 loss and PDE-residual (physics) loss | `src/nopde/losses.py` |
| Training loop (resumable, validation-based checkpoints) | `src/nopde/train.py` |
| Step doubling, shared error, AUROC, rank correlation | `src/nopde/indicator.py` |

## Experiments

Burgers (1D) trains on a 64-point grid with 1,000 trajectories. Navier–Stokes (2D, vorticity form) trains on a 32×32 grid with 6,400 trajectories. All data come from the solvers in `src/nopde/solvers/`.

| Config | Equation | Model | Parameters |
|---|---|---|---|
| `burgers_fno` | Burgers | FNO | 137,601 |
| `burgers_unet` | Burgers | U-Net | 143,236 |
| `burgers_cnn` | Burgers | dilated CNN | 135,315 |
| `burgers_fno_physics` | Burgers | FNO + physics loss | 137,601 |
| `ns_fno` | Navier–Stokes | FNO | 148,465 |
| `ns_unet` | Navier–Stokes | U-Net | 154,468 |
| `ns_cnn` | Navier–Stokes | dilated CNN | 146,152 |

Each learning rate was chosen on validation data with the same number of trials per architecture. The `sweep_*.yaml` files hold the settings of the final runs, including the 6,400 Navier–Stokes trajectories. `shift_burgers.yaml` and `shift_ns.yaml` define the 27 test conditions, which change the viscosity and the initial spectrum.

## Quick start

```bash
pip install -e ".[dev,plot]"
python -m pytest -q                             # unit tests (CPU, ~50 s)

# smoke test on a tiny Burgers dataset
python scripts/generate_data.py --config configs/smoke.yaml
python scripts/train.py --config configs/smoke.yaml --seed 0

# main training runs (CPU, several days; safe to restart)
python scripts/run_sweep.py --sweep configs/sweep_burgers.yaml --workers 6
python scripts/run_sweep.py --sweep configs/sweep_ns.yaml --workers 6
```

Local runs write to `runs/` (`metrics.json`, `config.yaml` and checkpoints per seed). The commands for scoring, tables and figures are in [`docs/reproduce.md`](docs/reproduce.md). The tables and figures behind the numbers below are saved in [`results/`](results/).

## Results

These results come from one laptop CPU (Intel i5-1334U, no GPU): 111 trained networks, about 290 hours of training time summed over runs, several of them in parallel. Every row uses seeds 0, 1 and 2. Validation error is the mean ± std of the relative L2 error over steps of 1 to 10 snapshots. The other columns come from the final test set, which was scored once after all claims were fixed, for a step of 10 snapshots.

| Equation | Model | Val error ↓ | AUROC of *D* ↑ | AUROC ensemble ↑ | AUROC roughness ↑ | ρ of *D* ↑ |
|---|---|---|---|---|---|---|
| Burgers | FNO | 0.00171 ± 0.00005 | 0.998 | 0.996 | 0.843 | 0.83 |
| Burgers | U-Net | 0.00196 ± 0.00002 | 0.994 | 0.995 | 0.840 | 0.76 |
| Burgers | CNN | **0.00114 ± 0.00005** | **0.999** | 0.997 | 0.819 | 0.78 |
| Navier–Stokes | FNO | 0.124 ± 0.002 | 0.921 | 0.950 | 0.952 | 0.07 |
| Navier–Stokes | U-Net | **0.114 ± 0.002** | 0.924 | 0.924 | 0.963 | −0.04 |
| Navier–Stokes | CNN | 0.116 ± 0.001 | **0.959** | 0.948 | 0.941 | 0.29 |

AUROC: how well a score separates bad predictions over all conditions. Ensemble: spread of the three seeds. Roughness: a score of the input alone, with no network. ρ: rank correlation of *D* and the true error inside one condition, averaged over the conditions that keep the training spectrum.

Main findings:

- **On Burgers, step doubling works as well as an ensemble.** AUROC is at least 0.994 for all three models, with one trained network instead of three. Rejecting the 20% of samples with the largest *D* gives 95–99% of the best possible error reduction.
- **On Navier–Stokes, a high AUROC hides a failure.** AUROC is still 0.92–0.96, but inside the conditions where only the viscosity changes, *D* hardly ranks the errors (ρ from −0.04 to 0.29). Input roughness, which needs no network, reaches 0.94–0.96.
- **The failures go with the shared error.** This is the part of the long step's error that the two short steps repeat, so *D* cannot see it. Its rank correlation with ρ over conditions is −0.94 for Burgers and −0.75 for Navier–Stokes. This is an association, not proof of a cause.
- **The FNO keeps its accuracy on finer grids.** On the development set its error hardly changes on grids 2× and 4× finer. On the training distribution, the U-Net and CNN errors grow about 100× on Burgers and 2× on Navier–Stokes.
- **The physics loss helps, but it is expensive.** With weight 1.0 it lowers the Burgers validation error of the FNO by 22% (0.00171 to 0.00133) at almost 5× the training time. A wider FNO without it reaches 0.00134 in less time.

Two of the seven claims fixed in advance were not met: validation data did not tell which networks have a useful *D*, and a wider FNO did not clearly fix Navier–Stokes.

Limitations: two periodic problems, small networks and three seeds; the Navier–Stokes networks are far less accurate than a spectral solver on the same grid; the final test set has new trajectories but the same kinds of shift as the development set. Details are in [`report/main.tex`](report/main.tex).

## Credits

I chose the topic, the main contribution and the focus of the paper. I wrote the majority of the code, with the assistant of AI to help me debug, suggest a few functions and docstrings, wrote the whole unit tests (`tests/`), and draft the paper.

