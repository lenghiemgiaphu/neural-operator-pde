# Decisions and assumptions

Status values: **tentative** (scaffold default, to be reviewed) or **confirmed** (checked, with evidence).

| # | Decision | Reason | Status |
|---|---|---|---|
| 1 | Domain [0, 2π) for both PDEs | integer wavenumbers | tentative |
| 2 | 2/3 dealiasing, keep \|m\| ≤ (n-1)//3 | removes quadratic aliasing | tentative |
| 3 | Integrating-factor RK4 | exact diffusion, 4th order, short code | tentative |
| 4 | Band-limited GRF initial data, coefficients independent of n | same function on every grid | tentative |
| 5 | Operator input (u, ν, Δ), pairs from any start time | one model for several horizons; autonomous PDEs | tentative |
| 6 | Output u + Δ·net (hard initial condition) | exact at Δ = 0, same for all backbones | tentative, ablate |
| 7 | No grid channel by default | keeps translation equivariance | tentative, ablate |
| 8 | Physics residual uses ∂/∂Δ by forward-mode autodiff | exact derivative of the network, no labels | tentative |
| 9 | Coarse data = point subsampling of a fine solution | same target function at all resolutions | tentative |
| 10 | NS forcing 0.1·(sin(x+y)+cos(x+y)) | adapted to a 2π domain | tentative |
| 11 | Burgers n_fine=1024, dt=1e-3 | n=512 gave 6e-3 self-convergence error at ν=0.02 | tentative |

| 12 | Physics residual only on modes \|m\| < n/3, divided by the PDE tendency of the input; grid 256 | the exact solution must have a loss near 0 (audit #1) | confirmed for nu >= 0.05 |
| 13 | Dilated CNN baseline | without it the CNN cannot see far enough for Delta = 1 (audit #3) | confirmed |
| 14 | Report error per start time; compare lags at the same start | lag and start time are confounded otherwise (audit #2) | confirmed |
| 15 | Data-amount runs keep the number of gradient steps fixed | one factor at a time (audit #4) | confirmed |
| 16 | Test scoring is opt-in (`--test`) | choose models on validation only (audit #5) | confirmed |
| 17 | Keep Burgers n_fine 1024, dt 1e-3 and NS n_fine 128, dt 0.01 | data error <= 4.8e-5 and <= 9.3e-4 over all viscosity ranges (`results/convergence/data_error.md`) | confirmed, NS on 4 samples |

Rows 1, 2, 3, 4, 9 and 11 were also checked in the audit and hold; see `audit.md`, "Checked and found correct".

## Hardware

Recorded 2026-12-28: Windows 11, i5-1334U (10 cores, 12 threads), 31.6 GB RAM, no CUDA GPU, 6.6 GB free disk.
Python 3.12.10, PyTorch 2.16.0 (CPU), NumPy 2.5.5, in `.venv`.
