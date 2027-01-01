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

## Step-doubling indicator: tables and figures of the paper

Needs the trained runs in `runs/` and the plot extra (`pip install -e ".[dev,plot]"`). The analysis is fixed in
`docs/decisions.md`. `test_shift` is scored once, after the analysis is fixed; `--final` confirms that.

```bash
# shift sets
python scripts/generate_shift.py --shift configs/shift_burgers.yaml --split dev_shift --workers 6
python scripts/generate_shift.py --shift configs/shift_burgers.yaml --split test_shift --workers 6
python scripts/generate_shift.py --shift configs/shift_ns.yaml --split dev_shift --workers 6
python scripts/generate_shift.py --shift configs/shift_ns.yaml --split test_shift --workers 6
python scripts/shift_accuracy.py --workers 6                 # solver error, results/convergence/shift_error.md
# scores of all finished runs on the training grid, runs/indicator/
python scripts/score_indicator.py --shift configs/shift_burgers.yaml --split dev_shift
python scripts/score_indicator.py --shift configs/shift_ns.yaml --split dev_shift
# the three main models again, with two more grids
python scripts/score_indicator.py --shift configs/shift_burgers.yaml --split dev_shift --names fno unet cnn --grids 64 128 256
python scripts/score_indicator.py --shift configs/shift_ns.yaml --split dev_shift --names fno unet cnn --grids 32 64 128
python scripts/score_indicator.py --shift configs/shift_burgers.yaml --split test_shift --final
python scripts/score_indicator.py --shift configs/shift_ns.yaml --split test_shift --final
# tables, results/indicator/; run both for dev_shift as well
python scripts/indicator_tables.py --split test_shift
python scripts/failure_tables.py --split test_shift
python scripts/verdicts.py --split test_shift
python scripts/grid_table.py                                 # dev_shift only
# figures, results/figures/
python scripts/plot_indicator.py --split test_shift
# numbers that only the text of report/main.tex quotes
python scripts/paper_numbers.py
```

## Paper

`report/main.tex` is a two-column draft (IEEEtran, conference style, about five pages). The `report/` folder compiles by
itself. It holds copies of the figures, so after running `plot_indicator.py` copy them again:

```bash
cp results/figures/test_shift_*.pdf report/figures/
```

## Method summary

- Data: pseudo-spectral solver, 2/3 dealiasing, integrating-factor RK4.
- Model: own FNO implementation; periodic CNN and U-Net baselines sharing one wrapper.
- Optional physics loss: PDE residual with the time derivative taken by forward-mode autodiff.
- Metrics: relative L2 per horizon, start time and resolution, with a persistence floor.
