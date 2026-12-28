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

## Hardware

Not yet recorded for the experiment machine. Run `python scripts/check_hardware.py` and paste here.
