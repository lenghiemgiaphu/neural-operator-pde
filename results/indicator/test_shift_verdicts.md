# Verdicts on test_shift

Criteria: `docs/decisions.md`, fixed in commits 8235719 (H1 to H4) and 8288ed0 (F2 to F4). F1 of the final analysis is H1 and H4. Intervals are 95 % bootstrap.

| claim | fixed criterion | numbers | verdict |
|---|---|---|---|
| H1 (Burgers) | AUROC of D >= 0.95 for each model, and lower end of the interval of (AUROC D - AUROC ensemble spread) > -0.02 | fno: 0.998, difference [-0.000, 0.002]; unet: 0.994, difference [-0.003, 0.002]; cnn: 0.999, difference [0.001, 0.003] | met |
| H2 | Spearman of validation r and within-condition rho has an interval below 0, also inside Burgers alone | all: -0.79 [-0.850, -0.669]; burgers only: -0.28 [-0.584, 0.054]; navier_stokes only: -0.15 [-0.478, 0.179] | not met |
| H3 (Navier-Stokes) | best wide FNO has a smaller validation r and a larger within-condition rho than fno seed 0, and both lie outside the range of the fno seeds (the rule applied on dev_shift) | r: wide 0.854, seed 0 0.881, seeds 0.881 to 0.903; rho: wide 0.217, seed 0 0.064, seeds 0.064 to 0.365 | not met |
| H4 (Burgers) | rejecting the 20 % largest D gives at least 80 % of the drop of the oracle, for each model | fno: 0.97 [0.953, 0.983]; unet: 0.95 [0.932, 0.972]; cnn: 0.99 [0.982, 0.991] | met |
| F2 (Navier-Stokes) | pooled AUROC of D >= 0.85, and upper end of the interval of rho inside the viscosity conditions < 0.5, for each model | fno: AUROC 0.921, rho 0.07 [-0.061, 0.197]; unet: AUROC 0.924, rho -0.04 [-0.199, 0.150]; cnn: AUROC 0.959, rho 0.29 [0.131, 0.427] | met |
| F3 (Navier-Stokes) | pooled AUROC of roughness >= that of D - 0.05, for each model | fno: 0.952 against 0.921, difference +0.032 [0.006, 0.058]; unet: 0.963 against 0.924, difference +0.039 [0.016, 0.066]; cnn: 0.941 against 0.959, difference -0.018 [-0.065, 0.025] | met |
| F4 (both PDEs) | Spearman of phi and rho D < -0.5 and upper end of its interval < 0, in each PDE | burgers: -0.94 [-0.961, -0.816]; navier_stokes: -0.75 [-0.869, -0.553] | met |

Notes

- H3 as worded in the hypotheses names no margin; the seed range was added when dev_shift was judged. Against fno seed 0 alone, compare the numbers in the row.
- F3 is decided by the difference itself, not by its interval.
- The networks and the shift conditions are the same as on dev_shift; only the trajectories are new.
