# Progress log (newest first)

## 2027-01-01, 15:20: paper shortened to five pages
- The author chose the `article` class in two columns and filled in name, school and date; that ran to six pages. The text was
  shortened to five pages, compiled elsewhere with placeholder figures of the same size, not on this machine.
- Results are unchanged. Only the two trajectory counts of the longer solver check left the text (32 and 4 per viscosity,
  `results/convergence/data_error.md`).
- Open: the repository link still reads `your-repo-name`, the statement on AI tools, and the references in
  `report/references_to_verify.md`.

## 2027-01-01, 15:00: paper in two columns
- `report/main.tex` now uses IEEEtran (conference, two columns) and has a short conclusion and keywords; numbers and claims
  are unchanged. About five pages, measured elsewhere with placeholder figures of the same size; not compiled on this machine.
- `report/figures/` holds copies of the three figures, so `report/` compiles by itself (for example on an online service).
  `tests/test_report.py` fails if a copy differs from `results/figures/`.
- Open: authors, the statement on AI tools, and the references in `report/references_to_verify.md`.

## 2027-01-01, 01:30: paper draft in report/, numbers checked
- `report/main.tex` holds a full draft, `report/refs.bib` 15 entries. Every number in the draft was compared with
  `results/`, `configs/` and the code; wrong or too strong statements were corrected. Numbers that no table held are now in
  `results/indicator/paper_numbers.md` (`scripts/paper_numbers.py`).
- Largest corrections: Burgers errors span four orders of magnitude, not three; the claim that D underrates the worst
  Navier-Stokes FNO predictions holds for seed 0 only.
- `scripts/shift_accuracy.py` now uses 40 Burgers and 8 Navier-Stokes trajectories: at most 1.2e-5 and 1.5e-4. This
  replaces the table from three trajectories described in the entry below.
- `results/tables/validation.md` now also lists the four wider FNOs; old rows are unchanged.
- Not done: the draft was not compiled (no LaTeX on this machine); authors missing; open references in
  `report/references_to_verify.md`. No scoring, no training. Full test suite: 94 pass.

## 2027-01-01: figures and supporting tables for the paper
- `scripts/plot_indicator.py` (three figures, `results/figures/`, and `test_shift_rejection.csv`), `scripts/grid_table.py`
  (`dev_shift_grids.md`) and `scripts/shift_accuracy.py` (`results/convergence/shift_error.md`). No scoring, no training.
  The README lists the commands in order.
- Solver error of the shift sets: read the Burgers rows with care. The comparison uses the stored single-precision
  values, so 0.0e+00 means "below single precision", and three trajectories miss the rare steep ones. With 40 trajectories in
  double precision (same seed, not a script) the largest difference at nu = 0.02 was 1.2e-5, against 5.8e-9 in the table;
  `results/convergence/data_error.md` has 4.8e-5 from 32 samples. All are far below the model errors.
- Next: write the paper in `report/`. Nothing is running.

## 2027-01-01, 00:15: test_shift scored once, final verdicts
- Scored once, after the final analysis was committed (`8288ed0`): 111 networks in 69 run names (Burgers 17 min,
  Navier-Stokes 38 min), training grid only, no failed run. The scoring is not repeated.
- Verdicts (`results/indicator/test_shift_verdicts.md`, made by the new `scripts/verdicts.py`, which only reads the tables):

  | claim | verdict |
  |---|---|
  | H1, Burgers: D ranks bad samples as well as a 3-seed ensemble | met |
  | H2, validation r predicts how useful D is, also inside Burgers | not met |
  | H3, a wider Navier-Stokes FNO makes D useful | not met |
  | H4, Burgers: rejection by D reaches 80 % of the oracle's gain | met |
  | F2, Navier-Stokes: high pooled AUROC, low rho inside the viscosity conditions | met |
  | F3, Navier-Stokes: input roughness is as good as D (margin 0.05) | met |
  | F4, a larger shared error phi goes with a lower rho of D, in both PDEs | met |

- H3 in detail: the wide FNO (r 0.854, rho 0.217) beats fno seed 0 (0.881, 0.064) in both, but its rho is inside the range
  of the fno seeds (0.064 to 0.365). The seed-range rule dates from dev_shift, not from the original wording of H3.
- phi is not the whole story: the Navier-Stokes FNO has phi near 0.5 at k10_slope0.5 and k14_slope0.5, yet rho of D is only
  0.05 and 0.02, where the ensemble reaches 0.57 and 0.56.
- Limits: same networks and same conditions as dev_shift, only new trajectories; 3 seeds; F4 is an association and partly
  built in, because D >= |1 - phi| e1.
- Check: validation scores agree with the dev_shift scoring exactly for 68 of 69 files, and to 1.5e-4 (relative) for
  `fno_width64`. Full test suite: 92 pass. The older test splits remain unscored. Nothing is running.

## 2026-12-31, 22:20: when the defect fails, dev_shift (DEVELOPMENT data, exploratory)
- New diagnosis `shared_error` (phi, needs the true solution). The three main models were rescored with two extra grids:
  Burgers 23 min, Navier-Stokes 149 min wall time. All arrays that existed before are bit-identical, and
  `dev_shift_main.md`, `_ratio.md` and `_width.md` did not change. Full table: `results/indicator/dev_shift_failure.md`.
- Navier-Stokes: pooled AUROC of D is 0.922 / 0.928 / 0.963 (FNO / U-Net / CNN), but the mean rho of D inside the viscosity
  conditions is 0.08 [-0.031, 0.189] / -0.07 [-0.238, 0.070] / 0.22 [0.063, 0.359]. Input roughness alone has a higher pooled
  AUROC than D for FNO and U-Net (+0.030, +0.031, intervals above 0); for the CNN the difference is not resolved.
- Burgers: the same rho is 0.81 / 0.76 / 0.77 and roughness is worse than D by 0.17 to 0.20. D weakens there too, at
  nu = 0.02 (0.62 / 0.50 / 0.44) and at k24 for the FNO (0.41).
- Spearman of phi with rho D over models x conditions: Burgers -0.91 [-0.945, -0.759], Navier-Stokes -0.78 [-0.866, -0.625].
  r does about as well on Navier-Stokes (-0.80). The spread of the errors goes with rho on Burgers (0.80), not on
  Navier-Stokes (-0.05).
- Limits: association over 14 and 13 conditions, not a cause; part of it is built in, because D >= |1 - phi| e1.
- `scripts/failure_tables.py` refers to checks F2 to F4 of `docs/decisions.md` and to `scripts/plot_indicator.py`;
  neither exists yet. These checks were therefore not registered before the dev numbers were seen.
- `test_shift` and all test splits remain unscored. Full test suite: 91 pass. Nothing is running.

## 2026-12-31, 15:35: wider Navier-Stokes FNO: the stop rule fires (DEVELOPMENT data, one seed)
- `configs/trial_ns_width.yaml` finished at 14:46, 4 of 4 runs at 80 epochs. Validation relative L2 (mean of lags 1, 5, 10);
  train is the training loss of the last epoch. All values are seed 0.

  | run | parameters | best validation | last validation | last train | minutes |
  |---|---|---|---|---|---|
  | fno (width 12, 8 modes) | 148465 | 0.1233 | 0.1237 | 0.1318 | 97 |
  | w32_m8_lr1e-2 | 1055105 | 0.1211 | 0.1213 | 0.0794 | 363 |
  | w32_m8_lr3e-3 | 1055105 | 0.1188 | 0.1218 | 0.0802 | 359 |
  | w32_m12_lr1e-2 | 2365825 | 0.1149 | 0.1153 | 0.0709 | 453 |
  | w32_m12_lr3e-3 | 2365825 | **0.1097** | 0.1105 | 0.0722 | 449 |

- The best wide FNO is 11 % better than fno seed 0 with 16x the parameters. The wide models fit the training set much better
  than validation (0.072 against 0.110), the current FNO does not (0.132 against 0.124): capacity was the limit before, the
  amount of data is likely to be the limit now. Validation still fell slowly until the end, it did not turn upwards.
- Scored on `dev_shift`, lag 10, grid 32 (`results/indicator/dev_shift_width.md`):

  | run | validation r | mean within-condition rho of D | AUROC D | AUROC residual | AUROC roughness |
  |---|---|---|---|---|---|
  | fno seed 0 | 0.881 | 0.082 | 0.879 | 0.713 | 0.937 |
  | fno seeds 0-2, range | 0.881-0.903 | 0.082-0.402 | 0.879-0.975 | 0.713-0.874 | 0.937-0.976 |
  | w32_m12_lr3e-3 | 0.854 | 0.215 | 0.893 | 0.803 | 0.934 |

- Stop rule: FIRES. The best run by validation error has a median validation r of 0.854, above 0.8. No more Navier-Stokes
  models are trained and Navier-Stokes is reported as the failure case.
- H3: not supported on dev. r is below all three fno seeds, but only slightly. rho is above fno seed 0 (0.082), yet inside the
  range of the fno seeds and below their mean (0.224), so with one wide seed the change in rho cannot be told from seed noise.
- `indicator_tables.py` now drops a network as a duplicate only if validation error, r and rho are all equal. The 4 networks
  that never learned are 4 rows again; their rho is noise. With them and the 4 wide runs, Spearman of r and rho is:
  all -0.80 [-0.857, -0.680] (103 networks), Burgers -0.31 [-0.605, 0.029] (62), Navier-Stokes -0.21 [-0.531, 0.129] (41).
  H2 stays without support inside either PDE. The Burgers data are unchanged; its interval moved only because the
  bootstrap draws changed.
- `test_shift` and all test splits remain unscored. Nothing is running.

## 2026-12-31, 07:35: step-doubling indicator scored on dev_shift (DEVELOPMENT data, decides no hypothesis)
- Hypotheses were committed first (`8235719`). `test_shift` is generated and was checked only for shape and finite values;
  no error of it, or of any existing test split, has been computed.
- 107 networks scored on their training grid, none skipped. Full tables: `results/indicator/dev_shift_main.md`,
  `results/indicator/dev_shift_ratio.md` (`scripts/score_indicator.py`, `scripts/indicator_tables.py`).

  | pde | model | bad fraction | AUROC D | AUROC spread | AUROC roughness | D - spread, 95 % | rejection gain, 95 % |
  |---|---|---|---|---|---|---|---|
  | Burgers | FNO | 0.57 | 0.997 | 0.996 | 0.819 | [0.000, 0.003] | 0.95 [0.918, 0.978] |
  | Burgers | U-Net | 0.54 | 0.994 | 0.995 | 0.826 | [-0.003, 0.002] | 0.94 [0.924, 0.961] |
  | Burgers | CNN | 0.56 | 0.999 | 0.998 | 0.795 | [0.000, 0.002] | 0.98 [0.977, 0.989] |
  | NS | FNO | 0.42 | 0.922 | 0.955 | 0.953 | [-0.065, 0.002] | 0.88 [0.729, 0.991] |
  | NS | U-Net | 0.31 | 0.928 | 0.933 | 0.959 | [-0.028, 0.017] | 0.99 [0.970, 1.000] |
  | NS | CNN | 0.32 | 0.963 | 0.956 | 0.927 | [-0.000, 0.015] | 0.99 [0.977, 0.997] |

- H1 and H4 (Burgers): the criteria are met on dev_shift. More than half of the samples are "bad" and the pooled AUROC mostly
  separates conditions. Inside a condition D is weaker where r is high: rho 0.62, 0.50, 0.44 at nu = 0.02 (FNO, U-Net, CNN)
  and 0.41, 0.48 at k24 (FNO, U-Net).
- H2: Spearman of validation r and within-condition rho is -0.77 [-0.838, -0.618] over both PDEs, but -0.31 [-0.576, 0.062]
  inside Burgers and 0.01 [-0.395, 0.361] inside Navier-Stokes. By the rule fixed beforehand this is not support: the joint
  value compares two clusters, and inside Burgers r barely varies (0.40 to 0.51, 10-90 %).
- Navier-Stokes: r is near 1 and D hardly ranks errors inside a condition (validation r 0.88-0.90 and mean rho 0.08, 0.40,
  0.19 for the three FNO seeds). Input roughness has a higher AUROC than D for the FNO and the U-Net, not for the CNN.
- The ratio table drops networks whose validation error equals an earlier one. That removes 5 repeated runs, but also merges
  4 Navier-Stokes networks that never learned (error 0.6858) into one row. `fno_maxlag5` is left out by design.
- Bug found while generating: the solver blew up for one nu = 5e-4 trajectory (RK4 stability on the 256 grid). The three
  256-grid conditions now use dt = 0.005, committed before any scoring (`9b87be1`).
- Running: `configs/trial_ns_width.yaml`, 4 runs, started 07:10 with `scripts/run_on_ac.py --workers 4 --poll 30
  --min-free-gb 8`, outside the desktop app's process tree; log `runs/log_trial_ns_width.txt`. After 3 epochs: about 7 min
  per epoch with 12 modes, 3 to 4.5 min with 8 modes. Estimated end: 8 modes 11:30-13:00, 12 modes 15:00-17:00.
- Next: pick the wider FNO on validation, then apply H3 and the stop rule in `decisions.md`.

## 2026-12-31, 05:50: main Navier-Stokes sweep finished (9 of 9)
- `configs/sweep_ns.yaml`: 6400 trajectories, 32000 steps, training grid 32. Best validation relative L2, mean of lags
  1, 5, 10; mean and sample standard deviation over seeds 0, 1, 2; persistence 0.372. Test splits unscored.

  | model | seed 0 | seed 1 | seed 2 | mean | std | minutes per run |
  |---|---|---|---|---|---|---|
  | U-Net | 0.1146 | 0.1156 | 0.1118 | 0.1140 | 0.0020 | 152, 151, 234 |
  | CNN | 0.1173 | 0.1155 | 0.1145 | 0.1158 | 0.0014 | 1341, 1343, 1337 |
  | FNO | 0.1233 | 0.1256 | 0.1222 | 0.1237 | 0.0017 | 97, 136, 129 |

- The FNO has the largest error in every seed: its mean is 8.5 % above the U-Net's and 6.8 % above the CNN's. The U-Net and
  CNN seed ranges overlap, so those two cannot be ranked.
- Limits: learning rates were tuned with 1600 trajectories and 8000 steps. Seeds change initialisation and batch order, not
  the data. This is validation at the training grid, not a result on other grids or viscosities. Times were measured with
  up to five runs sharing 7 threads, so they show rough cost only.
- Interruptions: the desktop app that hosted the runs updated itself and restarted at 14:04 on 2026-12-30, which ended the runner and
  the five unfinished runs. They resumed from `last.pt` at 14:10. Short losses of AC power paused runs at 12:52 (2026-12-30)
  and 02:34 (2026-12-31); they also resumed. No run failed.
- Logs: `runs/log_sweep_ns.txt`, `runs/log_sweep_ns_resume.txt`. All checkpoints and configs are kept. Nothing is queued.
- Next: test scoring waits until the metrics and thresholds of the paper's plan are fixed.

## 2026-12-30, 09:25: physics weights 3 and 10 do not beat 1.0
- Burgers, seed 0, best validation error: weight 0: 1.650e-3; 1.0: 1.365e-3; 3: 1.387e-3; 10: 1.741e-3.
  Weight 1.0 stays the choice, and the best weight is no longer at the edge of the grid. No further seeds are run.
- Weights 3 and 10 have one seed, so 1.0 and 3 cannot be separated (0.02e-3 apart; the seed standard deviation is 0.03e-3).
- Cost: 155 min per run here, 221-291 min for weight 1.0 under heavier load, 55 min for the plain FNO. fno_width64 reaches
  1.324e-3 on seed 0 (mean 1.337e-3) in about 105 min without physics loss.
- Main Navier-Stokes sweep: CNN at epoch 10 of 80 after 2.45 h, U-Net seeds 0 and 1 at epoch 79 of 80.

## 2026-12-30, 06:55: 6400-trajectory trial finished, main Navier-Stokes sweep prepared
- Best validation error, seed 0 (the validation files of both datasets are byte-identical; persistence 0.372):

  | trajectories | steps | FNO | U-Net |
  |---|---|---|---|
  | 1600 | 8000 | 0.1403 | 0.1290 |
  | 1600 | 32000 | 0.1446 | 0.1331 |
  | 6400 | 8000 | 0.1340 | 0.1239 |
  | 6400 | 32000 | **0.1233** | **0.1146** |

- Best against best: FNO -12.1 %, U-Net -11.1 %. Both pass the 10 % rule, so the main sweep uses 6400 and 32000 steps
  (`configs/sweep_ns.yaml`, 3 models x 3 seeds, validation only).
- Measured with 7 busy threads, 32000 steps take about 1.1 h (FNO), 2.8 h (U-Net) and 19-23 h (CNN).
- Also running: Burgers physics weights 3 and 10, seed 0 (`runs/log_physics_weight.txt`).

## 2026-12-30, 01:15: Burgers physics-loss runs finished (12 of 12)
- Best validation relative L2, 3 seeds, mean and standard deviation. Test splits unscored.

  | run | physics weight | mean | std | minutes per run |
  |---|---|---|---|---|
  | fno | 0 | 1.706e-3 | 4.9e-5 | 55 |
  | fno_phys001 | 0.01 | 1.727e-3 | 2.9e-5 | 280 |
  | fno_phys01 | 0.1 | 1.693e-3 | 4.6e-5 | 282 |
  | fno_phys1 | 1.0 | 1.327e-3 | 3.3e-5 | 262 |
  | fno_data100 | 0 | 3.049e-3 | 6.9e-5 | 38 |
  | fno_data100_phys01 | 0.1 | 2.890e-3 | 8.7e-5 | 241 |

- Weight 1.0 lowers the error by 22 %, in all three seeds. Weights 0.01 and 0.1 change nothing visible. With 100
  trajectories, weight 0.1 lowers the mean by 5 %, but the seed ranges overlap.
- Limits: 1.0 is the largest weight tried, so the best weight may be larger. Physics runs take about 5x as long, and
  fno_width64 reaches 1.337e-3 without physics loss. Times were measured under varying load.
- Next: `data/navier_stokes_6400` and `configs/trial_ns_data_6400.yaml` run automatically.
- Queued after that trial: weights 3 and 10, seed 0 (`configs/trial_burgers_physics_weight.yaml`). If one beats weight 1.0, run two
  more seeds of the best. If 10 is best, report the edge of the grid and stop extending it.

## 2026-12-29, 22:00: five physics-loss runs ran out of memory and resume from checkpoints
- 5 of 12 runs finished. Five others stopped with "not enough memory" (one at 21:01, four at 21:22). Windows logged two
  Python processes, not started by our runner, holding 7.6-7.9 GB each at those times; the machine has no pagefile.
- Checkpoints are intact: fno_phys1 seed 0 at epoch 92 and seed 2 at 31, fno_data100_phys01 seed 1 at 78 and seed 2 at 4,
  fno_phys001 seed 2 at 37. They resume through one queue (`runs/log_physics_retry.txt`).
- `scripts/run_on_ac.py --min-free-gb N` starts a run only while N GB can still be reserved. It does not protect runs that
  are already going, so another large program can still stop them.
- Next: finish the 12 runs, then the 6400-trajectory trial (queued behind them).

## 2026-12-29, 19:35: Navier-Stokes learning rates chosen
- Best validation error at 1600 trajectories, 8000 steps, seed 0 (persistence 0.372), minutes per run in brackets:

  | lr | CNN | U-Net | FNO |
  |---|---|---|---|
  | 3e-4 | 0.1425 (495) | | |
  | 1e-3 | **0.1321** (485) | 0.1331 (71) | |
  | 3e-3 | 0.1397 (485) | **0.1290** (84) | |
  | 1e-2 | | 0.3718, did not learn | **0.1403** (40) |
  | 3e-2 | | | 0.1532 |
  | 1e-1 | | | 0.3718, did not learn |

- Burgers physics loss: 4 of 12 runs finished, the rest running (`configs/sweep_burgers_physics.yaml`, queued per seed).
- Next: generate `data/navier_stokes_6400` and run `configs/trial_ns_data_6400.yaml` on validation. The main Navier-Stokes
  experiment has not started. Rule fixed before the trial: use 6400 trajectories only if the best validation error of
  both FNO and U-Net falls by at least 10 %.
- Solver cost measured under load: 114 s for 10 trajectories on one thread.

## 2026-12-29, 11:35: Burgers main sweep finished (42 of 42)
- Validation relative L2, mean of lags 1, 5, 10 over all starts, 3 seeds (seeds change initialisation and batch order only;
  the data are fixed). Test splits unscored. Full table: `results/tables/validation.md` (`scripts/make_tables.py`).

  | run | mean | std | | run | mean | std |
  |---|---|---|---|---|---|---|
  | cnn | 1.14e-3 | 4.6e-5 | | fno_grid | 1.72e-3 | 2.7e-5 |
  | fno | 1.71e-3 | 4.9e-5 | | fno_soft_ic | 1.97e-3 | 1.0e-4 |
  | unet | 1.96e-3 | 2.2e-5 | | fno_data500 | 1.85e-3 | 1.4e-5 |
  | fno_width64 | 1.34e-3 | 1.7e-5 | | fno_data250 | 2.09e-3 | 2.0e-5 |
  | fno_width16 | 3.01e-3 | 4.9e-5 | | fno_data100 | 3.05e-3 | 6.9e-5 |
  | fno_modes24 | 1.63e-3 | 4.3e-5 | | fno_modes8 | 2.14e-3 | 3.6e-5 |

- `fno_maxlag5` and `fno_maxlag20` average other lags, so they are not in this table; compare them per lag.
- `tune1600_unet_lr1e-2` failed at start: out of memory while several runs loaded the 2 GB training file together (no page
  file, 31.6 GB RAM). Restarted alone; `run_on_ac.py` now starts one run per poll.

## 2026-12-29, 10:46: project now runs from drive D
- Copy checked against the folder on C: tracked files, `runs/` and `results/` identical byte by byte; the three dataset hashes
  match the ones below; 142 of 142 checkpoint files load. The copy on C is kept and must not be used for training.
- `.venv` paths rewritten for D (editable install, activate scripts, launchers); `import nopde` resolves to D from any folder.
- Full test suite: 77 pass.
- New `scripts/run_on_ac.py` replaces a queue script that lived outside the repository. Tested with a fake power signal:
  pause, resume without lost or repeated epochs, and no restart after a run is killed.
- Resume command (Burgers first, then Navier-Stokes):
  `python scripts/run_on_ac.py --sweep configs/sweep_burgers.yaml configs/tune_ns_1600.yaml --workers 7`

## 2026-12-29, 10:28: paused to move the project to drive D
- All training stopped at saved checkpoints; nothing restarts by itself. All 142 checkpoint files load. Test splits unscored.
- `configs/sweep_burgers.yaml`: 34 of 42 finished. Partial: fno_data100 seed 1 (epoch 99/100), seed 2 (43/100).
  Queued: fno_data250 and fno_data500, seeds 0-2.
- `configs/tune_ns_1600.yaml`: 0 of 7 finished. Partial: CNN 3e-4, 1e-3, 3e-3 (epoch 1/40 each, about 10 min per epoch),
  U-Net 1e-3 (3/40). Queued: U-Net 1e-2, FNO 3e-2, FNO 1e-1.
- `configs/tune_ns.yaml` (15) and `configs/trial_ns_data.yaml` (4): finished.
- Resume: run the same sweep again from the new project root. Finished runs are skipped, partial ones continue from `last.pt`.
- After the move: rebuild `.venv` (it stores the old absolute path), run the tests, compare the dataset hashes
  (`nopde.data.dataset.dataset_hash`):
  - `data/burgers`: defcfc83fc2162cdaf8cf51c4cbeb5f0f6842188cfd9333d5f485d632cc70caf
  - `data/navier_stokes`: 9049de6d025f6934fd360ca7f9a69e36541f99992fa3e39d83b40c930489af08
  - `data/navier_stokes_1600`: aadaeb6c7827cc2071d0df73f9c4dbcb224291a5d99122445cf8d993f70544ce

## 2026-12-29: Navier-Stokes needs more data, not more steps
- Learning rate 3e-2 (400 trajectories, validation, seed 0): FNO **0.1596**, CNN 0.361, U-Net 0.372. The last two failed
  to train. The FNO's best value is on the edge of the grid again, but only 1.5% better than 1e-2 (one seed).
- Data trial (`configs/trial_ns_data.yaml`, validation, seed 0; the validation file is identical in both datasets):

  | model | 400 traj, 8000 steps | 1600 traj, 8000 steps | 1600 traj, 32000 steps |
  |---|---|---|---|
  | FNO, lr 1e-2 | 0.162 | 0.140 | 0.145 |
  | U-Net, lr 3e-3 | 0.153 | 0.129 | 0.133 |

- The first 400 training trajectories of the two datasets are not the same: all viscosities are drawn before the initial
  conditions, so `n_train` changes the initial conditions. Same distribution, independent sample.
- At 32000 steps training loss falls (FNO 0.093, U-Net 0.071) but validation does not improve: still limited by data.
  A larger set at this storage grid does not fit on the disk (6.1 GB free).
- Running: `configs/tune_ns_1600.yaml` (three learning rates per model at 1600 trajectories).

## 2026-12-29: why are the Navier-Stokes errors large?
- NS tuning, first round finished. Best validation error, seed 0 (persistence 0.372): FNO 0.162 (lr 1e-2), CNN 0.156 (1e-3),
  U-Net 0.153 (3e-3). CNN over the grid: 0.158, 0.156, 0.159, 0.166. lr 3e-2 is running for all three.
- Not the coarse grid: the reference solver started from the 32-point input has an error of at most 1.6e-3 on 20
  validation trajectories (`scripts/audit/coarse_input_floor.py`).
- Train against validation error at lag 10, start 0, 40 trajectories each: FNO 0.194 / 0.359, U-Net 0.148 / 0.348.
  Points to too little data, plus some underfitting.
- Next: `configs/trial_ns_data.yaml` (1600 trajectories, with the same and with 4x the steps), validation only.
- Resuming on this laptop: runs were stopped once from outside and continue from checkpoints on AC power only.

## 2026-12-28, 23:30: runs interrupted
- The Python processes of both sweeps were ended from outside at about 23:30 (exit code 1, no traceback). Checkpoints load;
  running the same command again resumes: `run_sweep.py --sweep configs/tune_ns.yaml` and `--sweep configs/sweep_burgers.yaml`.
- NS tuning: 8 of 12 runs finished; the four CNN runs stopped near the end of their 40 epochs. Best validation error, seed 0
  (persistence, mean of lags 1, 5, 10: 0.372):

  | lr | FNO | U-Net | CNN |
  |---|---|---|---|
  | 3e-4 | 0.196 | 0.181 | unfinished |
  | 1e-3 | 0.169 | 0.157 | unfinished |
  | 3e-3 | 0.170 | **0.153** | unfinished |
  | 1e-2 | **0.162** | 0.372 (did not learn) | unfinished |

- NS errors are large and the train/validation gap is wide (U-Net 3e-3: 0.071 against 0.153). The FNO's best value is on the
  edge of the grid. Both need attention before the NS sweep.
- Burgers sweep: 3 of 42 runs finished.

## 2026-12-28: Phase 2, Burgers part done
- Full test suite: 77 pass. NS data generated (590 trajectories, 0.8 GB); all splits finite, zero mean, viscosities in range.
- Validation relative L2 on Burgers (seed 0 only, mean of lags 1, 5, 10; persistence 0.3057):

  | lr | FNO | CNN | U-Net |
  |---|---|---|---|
  | 3e-4 | 4.09e-3 | 2.07e-3 | 7.48e-3 |
  | 1e-3 | 2.15e-3 | **1.09e-3** | 2.34e-3 |
  | 3e-3 | **1.65e-3** | 1.12e-3 | **1.98e-3** |
  | 1e-2 | 1.86e-3 | 1.92e-3 | 3.37e-3 |

  | minutes per run | 22-24 | 82 | 42-44 |
  |---|---|---|---|
- With its chosen learning rate every model beats persistence by 150x or more. The dilated CNN beats the FNO at the training resolution, with about
  3.5x the training time. One seed: not a final ranking.
- NS persistence on validation: 0.109, 0.412, 0.595 for lags 1, 5, 10 (all start times, stored grid).
- Burgers learning rates locked in the configs. Running: `configs/sweep_burgers.yaml` (14 runs x 3 seeds) and NS tuning
  (`configs/tune_ns.yaml`).
- Next: `configs/sweep_burgers_physics.yaml`, lock the NS learning rates, NS sweep, then `--test`.

## 2026-12-28: Phase 1 done
- `python scripts/convergence_study.py` (about 4 min) writes tables and a figure to `results/convergence/`.
- Time order: 3.76, 3.84, 3.95 (Burgers against Cole-Hopf) and 3.97, 4.00, 4.00 (manufactured Navier-Stokes).
- Largest data error of the configured solvers: Burgers 4.8e-5 (nu = 0.02), NS 9.3e-4 (nu = 0.002), below 1e-5 on the
  training ranges. Phase 3 must confirm that model errors are at least 10x larger.
- Two runs of the study gave identical tables. NS uses only 4 samples per viscosity.
- Next: Phase 2.

## 2026-12-28: Phase 0 done
- Audit in `docs/audit.md`; confirmed findings fixed; 71 tests pass; 29 of 29 injected bugs caught.
- Open: no GPU here; `ns_fno` as configured is too slow and too large for this machine (audit, "Practical limits").
- Next: Phase 1, `scripts/convergence_study.py`.

## Scaffold
- Core package, configs, scripts and 43 tests written; tests pass on CPU.
- Next: Phase 0 audit (HANDOFF.md section 3).
