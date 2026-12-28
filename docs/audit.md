# Phase 0 audit

Audited: the scaffold exactly as received (first commit of this repository).
Machine: i5-1334U, 31.6 GB RAM, no CUDA, Windows 11, Python 3.12.10, PyTorch 2.16.0 (CPU), NumPy 2.5.5.
Existing suite on that commit: 43 passed. Evidence scripts are in `scripts/audit/`; run them from the
repository root. Timings were taken while other jobs ran on a laptop and are only rough.

**Main conclusion.** The solvers are correct. The weak parts are the physics loss, the experimental
protocol, and the tests of everything downstream of the solvers.

Severity: **high** = would change a scientific conclusion; **medium** = misleading or fragile;
**low** = hygiene. "Open" means not yet fixed in the commit that adds this file; see "Fix log" at the end.

## Findings

| # | Severity | Finding | Hypothesis |
|---|---|---|---|
| 1 | high | Physics loss penalises the exact solution | new |
| 2 | high | Error by lag is confounded with start time | (a) confirmed |
| 3 | high | CNN cannot see far enough | (b) confirmed |
| 4 | high | Data-size ablation also changes the number of gradient steps | (d) confirmed |
| 5 | high | Every sweep variant is scored on test; validation is not tabulated | (e) confirmed |
| 6 | medium | Speed benchmark overstates the solver's error | (c), second half, confirmed |
| 7 | medium | 18 of 29 injected bugs survive the test suite | (f), (g), (h) partly confirmed |
| 8 | medium | `make_tables.py` ignores the PDE | (i) confirmed |
| 9 | medium | `last.pt` is not written atomically | (j) confirmed |
| 10 | low | `resample` mode truncates while training subsamples | (c), first half: real but small |
| 11 | low | Speed comparison is float64 against float32 | (k) true, no measured effect |
| 12 | low | Hygiene items | new |

### 1. Physics loss penalises the exact solution
`residual_floor.py` evaluates the residual of the *reference solution* (32 trajectories, t = 0.2..1.0),
relative to the mean square of u_t. A useful loss needs this to be far below 1.

| nu | n | as coded, mean | as coded, median | projected on the 2/3 band, mean |
|---|---|---|---|---|
| 0.05 | 64 | 1.49 | 4.0e-3 | 0.44 |
| 0.05 | 128 (configured) | **0.68** | 1.1e-6 | 9.5e-2 |
| 0.05 | 256 | 3.5e-2 | 1e-14 | 2.5e-3 |
| 0.1 | 128 | 1.8e-2 | 1e-11 | 1.1e-3 |
| 0.2 | 128 | 3.9e-6 | 2e-16 | 7.8e-8 |

nu = 0.05 is the lower end of the *training* range. The mean is dominated by the few samples with steep
layers, which the loss (a plain, unnormalised mean) weights most. Cause: the nonlinear term is dealiased
but u_t and the viscous term are not, so modes above n/3 can never balance.
The formula itself is right: on the 1024 grid the pointwise residual is 4e-11 (nu = 0.05).
At nu = 0.02 even 1024 points leave 3.6e-3.
Not measured: the same floor for Navier-Stokes.

### 2. Error by lag is confounded with start time
`start_time_and_resample.py`: small FNO (200 trajectories, 30 epochs, 1 seed, untuned; not a result).

| lag | mean over all starts | start 0 only | last start |
|---|---|---|---|
| 1 | 0.0046 | 0.0145 | 0.0013 |
| 10 | 0.0143 | 0.0294 | 0.0075 |
| 20 | 0.3428 | 0.3428 | (same) |

Lag 1 averages 20 starts, lag 20 has one. Error growth from lag 1 to 20 reads as 75x, but is 24x at a fixed start.

### 3. CNN cannot see far enough
`model_checks.py`: the gradient of one output reaches 16 points each way (1.57 rad); FNO and U-Net reach the
whole grid. `misc_checks.py`: the largest characteristic displacement over Delta = 1 is 1.26 rad (median) and
2.02 rad (95th percentile) over 300 samples, and exceeds 1.57 rad in 30 % of them. No tuning can fix that.

### 4. Data-size ablation
Epochs are fixed, so n_train = 250 / 500 / 1000 gets 6 300 / 12 500 / 25 000 gradient steps.

### 5. Model selection on test
By reading: `run_sweep.py` calls `train` with `run_test=True` for all variants, and `make_tables.py` writes only
test rows. This breaks the rule that test data never selects a model as soon as anyone picks a variant from the table.

### 6. Speed benchmark
The target is subsampled, but the solver output is spectrally truncated to the evaluation grid. For an accurate
n = 256 solve at nu = 0.05 the measured error is 6.2e-3 instead of 5.0e-5 (`misc_checks.py`). That can reject
cheap adequate solver settings and so favours the network.

### 7. Tests
`mutations.py` applies each bug to a temporary copy, never to the working tree. 11 of 29 were caught.

Survived:
- Data: OOD split uses the training viscosity range; **validation reuses the training stream**; wrong stride;
  viscosity not matched to its trajectory; Hermitian edge of the 2D initial condition dropped.
- Models: 2D negative-kx weights ignored; 2D CNN with zero padding; 2D parameter matching ignored;
  viscosity input ignored; non-periodic grid channel.
- Loss: time-derivative tangent set to zero; diffusion doubled in both residual and `burgers_rhs`.
- Protocol: evaluation target off by one lag; last batch dropped; **worst** epoch selected; validation
  computed on training data; rollout not autoregressive.
- Solver: Burgers dealiasing mask removed.

On the hypotheses: (f) holds for Burgers, but removing the mask in Navier-Stokes or everywhere is caught. (g) holds.
(h) holds for Burgers, where `burgers_rhs` is never compared with the solver. For Navier-Stokes the right-hand
side has its own analytic test, so the residual is checked indirectly.

### 8. `make_tables.py`
Two finished runs named `fno`, one per PDE, abort with "duplicate seed". With different seeds they would be averaged together.

### 9. Checkpoints
A truncated `last.pt` raises on load, so an interruption during saving loses the run. `metrics.json` has the same weakness.

### 10. `resample` mode
Truncated and subsampled inputs are identical at s = 0 (band-limited data) and differ by up to 1.6 % at s = 10
(7.4 % for low viscosity). Effect on the error at s = 10: 0.0083 against 0.0076; low viscosity 0.071 against 0.067.

### 11. Precision
NumPy float32 FFTs are not faster than float64 here (0.119 s against 0.117 s at 64x64; 3.3 s against 2.7 s at 256x256).
So precision does not explain a speed difference on this machine. The report should still state it.

### 12. Hygiene
- `.gitignore` misses `.env` and `venv/`; no `.gitattributes`, so line endings change on Windows.
- Runs do not record a hash of the data they used.
- In `SpectralConv2d` the ky = 0 column is redundant for real fields: about 55k of 1.33M parameters (4 %) of `ns_fno`.
  Harmless, but it slightly overstates the FNO's size.
- Spectral weights start about 200x smaller in effect than the 1x1 branch (std 0.003 against 0.58) and are all positive. Works; not tuned.

## Checked and found correct

| Item | Evidence |
|---|---|
| IF-RK4 | Bernoulli ODE: order 3.79, 3.90, 3.95; time-dependent forcing: 4.00 |
| Cole-Hopf | 5e-13 from direct heat-kernel quadrature (no FFT) |
| Burgers solver | 3e-10 from the same quadrature at nu = 0.1; inviscid energy constant to 1e-15 |
| Signs of psi, u, v, advection, axis order | 7e-13 against the analytic right-hand side of a random non-symmetric field |
| NS conservation, nu = 0 | enstrophy 2e-10, energy 8e-12, mean 3e-17 over t = 2 |
| 2/3 rule `(n-1)//3` | re-derived: aliases of modes <= K land at n - 2K > K iff 3K < n |
| Initial fields | RMS 0.99 (1D) and 1.01 (2D) for amplitude 1 |
| Translation equivariance | FNO and CNN to round-off in 1D and 2D; U-Net only for shifts divisible by 2^depth, as expected |
| Parameter matching | FNO 137 601, CNN 135 315, U-Net 143 236; also works in 2D |
| Pair sampling, seeds | by reading: indices in range, streams distinct |

Data error of the configured solvers (`data_error.py`, largest over the sample):

| Case | Refined grid | Halved dt |
|---|---|---|
| Burgers nu = 0.02 / 0.05 / 0.2 (32 samples) | 6e-5 / 5e-8 / 2e-10 (grid and dt together) | 8e-7 / 5e-8 / 2e-10 |
| NS nu = 0.002 / 0.005 / 0.02 (3 samples) | 1.6e-3 / 1.3e-5 / 1e-12 | 3e-7 / 8e-8 / 3e-8 |

This agrees in size with the numbers in `HANDOFF.md`. Only 3 NS samples were used, so the tail is not known.

## Not checked
GPU, mixed precision, Python 3.10/3.11, older PyTorch, bitwise reproducibility across machines, full-size training,
physics loss for Navier-Stokes, strength of the U-Net after tuning, rollout accuracy, the references in `report/`.

## Practical limits found
- 6.6 GB of disk was free. The configured NS dataset alone is 1700 x 21 x 128 x 128 x 4 B = 2.3 GB.
- One thread, one step: FNO 1D about 38 ms (132 ms with physics loss at 128), `ns_fno` about 460 ms. The configured
  `ns_fno` run (25 000 steps) would take about 3.2 h per seed.

## Fix log
The findings above describe the scaffold as received; the evidence scripts now run on the fixed code,
so findings 1 and 7 can only be reproduced as listed from the first commit.

| # | Status | Change | Guarded by |
|---|---|---|---|
| 1 | fixed | Residual projected on the 2/3 band, normalised by the PDE tendency of the input, `physics_resolution` 256. Floor at nu = 0.05: 0.68 -> 2.5e-3 | `test_losses.py` |
| 2 | fixed | `evaluate_lag` returns one error per start; tables have a `start` column | `test_evaluate.py` |
| 3 | fixed | CNN dilations 1, 2, 4, 8 (reach 60 points each way), same parameter count | `test_models.py` |
| 4 | fixed | `pairs_per_traj` 32 / 16 / 8 for 250 / 500 / 1000 trajectories: 25 000 steps each | `test_pipeline.py` |
| 5 | fixed | Test scoring needs `--test`; new `validation` table | `test_pipeline.py` |
| 6 | fixed | Solver output subsampled when grids nest | no automated test; script run on the smoke config |
| 7 | fixed | 43 -> 71 tests; all 29 injected bugs are now caught | `scripts/audit/mutations.py` |
| 8 | fixed | `pde` is part of the table key | `test_pipeline.py` |
| 9 | fixed | Write to a temporary file, then rename | `test_pipeline.py` |
| 10 | fixed | `resample` feeds subsampled values when grids nest | `test_evaluate.py` |
| 11 | documented | dtypes written to `speed.json` | |
| 12 | partly | ignore rules, line endings, `data_sha256` in `metrics.json`. The redundant weights and the initial scale are left as they are | |

Limits of the fix for #1: at nu = 0.02 (below the training range) the floor is still 0.42 at 256 points and
2.6e-2 at 512, so a physics loss must not be used there without a finer grid. For Navier-Stokes the floor at
64 points is 1.8e-3 at nu = 0.005 and 1.2e-2 at nu = 0.002 (`residual_floor_ns.py`, 4 trajectories).
Whether the physics loss helps is still an open question for Phase 3.
