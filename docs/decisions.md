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
| 18 | NS experiment: train grid 32, 400 trajectories, 40 epochs, about 148k parameters per model; stored at 128 | no GPU: the 2D CNN at the scaffold size took about 17 s per step; now about 4 h per CNN run, 0.55 h U-Net, 0.27 h FNO (7-8 processes, 1 thread each) | confirmed for this machine |
| 19 | Learning rate chosen per model on validation, seed 0, from 3e-4, 1e-3, 3e-3, 1e-2 | equal number of trials; 3e-4 added for all models after the CNN's best value sat on the edge of the first grid. Burgers: CNN 1e-3, FNO 3e-3, U-Net 3e-3, all inside the grid | confirmed for both PDEs, NS final values in row 22 |
| 20 | Models are matched on parameter count, not on compute | a Burgers CNN run takes about 3.5x as long as an FNO run, so report time next to error | confirmed |
| 21 | Navier-Stokes main experiment: 1600 training trajectories, 8000 steps (replaces 400 in row 18) | validation error fell from 0.162 to 0.140 (FNO) and 0.153 to 0.129 (U-Net); 4x more steps did not help either model; a larger set does not fit on the disk | one seed; being tested against 6400 trajectories (`configs/trial_ns_data_6400.yaml`) now that drive D has room |
| 22 | NS learning rates: FNO 1e-2, CNN 1e-3, U-Net 3e-3 | best of three per model on validation at 1600 trajectories, seed 0; each lies inside its grid | confirmed for 1600 trajectories |
| 23 | Data files are read in blocks (`load_split`, `dataset_hash`) | loading a whole Navier-Stokes file cost 2.8 GB per process and one run ran out of memory; now about 0.8 GB, same values and hashes | confirmed by test |
| 24 | Main Navier-Stokes runs use 6400 trajectories and 32000 steps | rule fixed before the trial: both FNO and U-Net must gain at least 10 % on validation. Best at 1600 against best at 6400: FNO 0.1403 to 0.1233 (-12.1 %), U-Net 0.1290 to 0.1146 (-11.1 %) | one seed; CNN not tried at 6400; learning rates come from 1600 trajectories and 8000 steps |
| 25 | Physics weight 1.0 for Burgers | lowest validation error among 0.01, 0.1, 1, 3 and 10 (`configs/sweep_burgers_physics.yaml`, `configs/trial_burgers_physics_weight.yaml`) | weights 3 and 10 have one seed; 1 and 3 are within seed noise |

Rows 1, 2, 3, 4, 9 and 11 were also checked in the audit and hold; see `audit.md`, "Checked and found correct".

## Hardware

Recorded 2026-12-28: Windows 11, i5-1334U (10 cores, 12 threads), 31.6 GB RAM, no CUDA GPU, 6.6 GB free disk.
Python 3.12.10, PyTorch 2.16.0 (CPU), NumPy 2.5.5, in `.venv`.
