# nopde: Fourier Neural Operators for periodic PDEs

**Status: code audited (`docs/audit.md`). No reportable results yet.**

Learns the solution operator `u(t), nu, delta -> u(t + delta)` for viscous Burgers (1D) and
incompressible Navier-Stokes in vorticity form (2D), and studies how accuracy transfers across
resolution, viscosity and prediction horizon.

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest -q
python scripts/convergence_study.py    # solver accuracy, results/convergence/
python scripts/generate_data.py --config configs/burgers_fno.yaml
python scripts/train.py --config configs/burgers_fno.yaml --seed 0
python scripts/make_tables.py            # validation table: choose models here
# only after model selection:
python scripts/train.py --config configs/burgers_fno.yaml --seed 0 --test
python scripts/make_tables.py            # adds the test table
```

For a fast check use `configs/smoke.yaml`.

## Method summary

- Data: pseudo-spectral solver, 2/3 dealiasing, integrating-factor RK4.
- Model: own FNO implementation; periodic CNN and U-Net baselines sharing one wrapper.
- Optional physics loss: PDE residual with the time derivative taken by forward-mode autodiff.
- Metrics: relative L2 per horizon, start time and resolution, with a persistence floor.
