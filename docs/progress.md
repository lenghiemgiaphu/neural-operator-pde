# Progress log (newest first)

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
