# Numbers quoted in the paper

## test_shift, main horizon, training grid

rho: within-condition rank correlation with the error, mean over seeds and over the conditions that keep the training spectrum. The last two columns are for seed 0; the last one pools all trajectories of those conditions.

| pde | model | rho D | rho ensemble | range of the error | pooled rank correlation |
|---|---|---|---|---|---|
| burgers | fno | 0.829 | 0.744 | 2.7e-04 to 3.8e+00 | 0.97 |
| burgers | unet | 0.758 | 0.737 | 5.0e-04 to 2.2e+00 | 0.94 |
| burgers | cnn | 0.777 | 0.676 | 2.3e-04 to 2.5e+00 | 0.95 |
| navier_stokes | fno | 0.074 | 0.167 | 1.6e-01 to 9.6e+00 | 0.33 |
| navier_stokes | unet | -0.041 | 0.188 | 7.9e-02 to 2.4e+00 | 0.20 |
| navier_stokes | cnn | 0.290 | 0.311 | 9.2e-02 to 1.2e+00 | 0.45 |

## Navier-Stokes FNO, test_shift: defect of the samples with an error above 3

| seed | samples | defect, smallest to largest | median |
|---|---|---|---|
| 0 | 25 | 0.37 to 0.68 | 0.49 |
| 1 | 40 | 1.39 to 3.45 | 2.49 |
| 2 | 27 | 0.59 to 1.68 | 0.91 |

## Navier-Stokes U-Net, dev_shift: median error per seed on finer grids

| grid | condition | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| 64 | k10_slope0.5 | 1.1 | 566 | 1.09 |
| 64 | k14_slope0.5 | 1.35 | 2.02e+04 | 1.17 |
| 128 | in_range | 0.73 | 37.1 | 0.707 |
| 128 | nu_5e-2 | 0.723 | 2.85e+03 | 0.702 |
| 128 | k3 | 0.668 | 72.9 | 0.651 |
| 128 | k10 | 0.704 | 24.4 | 0.688 |
| 128 | k14 | 0.726 | 52.7 | 0.715 |
