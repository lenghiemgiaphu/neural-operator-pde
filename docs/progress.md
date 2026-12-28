# Progress log (newest first)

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
