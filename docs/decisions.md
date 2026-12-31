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
| 26 | Main contribution of the paper: step doubling as a label-free error indicator under shift | chosen by the author on 2026-12-31; the pilot showed no usable signal for the truncation-error direction | hypotheses fixed below, not yet tested |
| 27 | Focus of the paper: a controlled study of when the step-doubling defect fails | chosen by the author on 2026-12-31 after H2 and H3 were not supported on dev_shift; no further training | confirmed |

Rows 1, 2, 3, 4, 9 and 11 were also checked in the audit and hold; see `audit.md`, "Checked and found correct".

## Step-doubling error indicator: hypotheses fixed on 2026-12-31, before any shift set was scored

What had been seen before: a pilot with scratch seeds (91, 92, 777100, 777001, 777002, 5) and a rehearsal of the scripts
on scratch data (seed 4242, 20 Burgers and 6 Navier-Stokes trajectories per condition). They suggested these hypotheses,
so their numbers are not evidence and their seeds are not reused. `dev_shift` is for checking the analysis; the claims are
decided on `test_shift`, which is scored once.

Definitions
- D, e1, e2 and r = e2/e1 as in `src/nopde/indicator.py`. Score: D / ||composed||. Error: relative L2 of the direct step.
- Main horizon: one step of 10 snapshots against two of 5. Horizons 2 and 4 are secondary. Main grid: the training grid.
- Shift conditions: `configs/shift_burgers.yaml`, `configs/shift_ns.yaml`. All start at t = 0.
- "Bad" sample: error above a multiple of the median validation error of the same run and horizon: 10x for Burgers, 2x for
  Navier-Stokes, where the validation error is already about 0.3 and 10x cannot be reached by a sensible prediction.
- AUROC is computed per seed over all conditions, then averaged over seeds. "Within-condition rho" is the Spearman
  correlation of score and error inside one condition, averaged over conditions and seeds. It does not depend on the
  definition of "bad" and does not reward telling conditions apart.
- Intervals: 95 % bootstrap over trajectories (within condition) and training seeds together. With 3 seeds the seed part is
  crude. A trajectory is used for all seeds of one model.

Correction, 2026-12-31, before any shift set was scored: the three Navier-Stokes conditions on the 256 grid use dt = 0.005.
With dt = 0.01 the solver blew up on one nu_5e-4 trajectory of `dev_shift` (RK4 stability limit). On the ten trajectories of
that batch dt = 0.005 agrees with 0.0025 to 4e-8 at t = 1. Random draws, viscosities and spectra are unchanged.

Hypotheses
- H1 (Burgers; FNO, U-Net, CNN): AUROC of D >= 0.95 for each model, and the lower end of the interval of
  (AUROC of D - AUROC of the 3-seed ensemble spread) is above -0.02.
- H2: over trained networks, the median r on validation is negatively rank-correlated with the within-condition rho
  (interval below 0; bootstrap over run names). Reported for both PDEs together and for each PDE alone. The joint value
  mostly compares two clusters, so H2 counts as supported only if it also holds inside Burgers; if r barely varies there,
  the result is inconclusive.
- H3 (Navier-Stokes): a wider FNO has a smaller median validation r than the current one and a larger within-condition rho.
  AUROC is secondary because the "bad" threshold moves with the model.
- H4 (Burgers): rejecting the 20 % of samples with the largest D gives at least 80 % of the drop in mean error that
  rejecting by the true error gives.
- Navier-Stokes AUROC is reported next to input roughness, which was as good as D or better in the rehearsal. That is a
  negative result for D and stays in the paper if it holds.

Competitors: ensemble spread (3 seeds), PDE residual, input roughness, distance of log(nu) from the training range.
D needs one trained network and three network calls, the ensemble three trained networks and three calls.

Stop rule: if the wider Navier-Stokes FNO (best validation error in `configs/trial_ns_width.yaml`) still has a median
validation r above 0.8, no more Navier-Stokes models are trained and Navier-Stokes is reported as the failure case.

## Final analysis, fixed on 2026-12-31 before test_shift is scored

F2 to F4 were formulated after looking at dev_shift (`results/indicator/dev_shift_failure.md`) and at scratch data (seed
4243). Their dev numbers are therefore not evidence; test_shift, with new random streams and the same conditions, decides.
Definitions, main horizon and training grid are as above. The scratch data (seed 4243) were made outside this repository
and are not kept in it.

- F1 (Burgers): H1 and H4, unchanged.
- F2 (Navier-Stokes; FNO, U-Net, CNN): a pooled AUROC hides the failure. For each model the pooled AUROC of D is at least
  0.85, while the within-condition rho, averaged over the conditions that change only the viscosity (in_range and nu_*,
  without slope), has a 95 % interval with upper end below 0.5.
- F3 (Navier-Stokes): for each model the pooled AUROC of input roughness, which uses no model at all, is at least that of D
  minus 0.05.
- F4 (both PDEs separately, main models x conditions): the shared error phi = <e2, e1> / ||e1||^2 (error vectors of the
  composed and the direct prediction) is negatively rank-correlated with the within-condition rho of D: Spearman below -0.5
  and upper end of the interval (bootstrap over conditions) below 0.
- phi needs labels, so it explains a failure and does not predict one. Part of the relation follows from
  D >= |1 - phi| e1. No claim is made that phi explains the failure better than r: on dev they are equally good for
  Navier-Stokes.
- H2 and H3 are reported as they stand, supported or not.
- All claims are reported whatever the result; nothing is changed or rescored after test_shift has been read. A technical
  failure (crash, missing file) may be repaired and is then recorded here.
- Grids other than the training grid are described on dev_shift only.

## Hardware

Recorded 2026-12-28: Windows 11, i5-1334U (10 cores, 12 threads), 31.6 GB RAM, no CUDA GPU, 6.6 GB free disk.
Python 3.12.10, PyTorch 2.16.0 (CPU), NumPy 2.5.5, in `.venv`.
