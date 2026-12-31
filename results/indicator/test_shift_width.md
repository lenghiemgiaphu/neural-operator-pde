## Wider Navier-Stokes FNO against the main FNO, one row per network

| run | seed | median validation error | validation r | mean within-condition rho | AUROC defect | AUROC residual | AUROC roughness |
|---|---|---|---|---|---|---|---|
| fno | 0 | 0.3019 | 0.881 | 0.064 | 0.888 | 0.717 | 0.941 |
| fno | 1 | 0.3076 | 0.887 | 0.365 | 0.965 | 0.870 | 0.980 |
| fno | 2 | 0.3055 | 0.903 | 0.149 | 0.910 | 0.827 | 0.937 |
| trial_fno_w32_m12_lr1e-2 | 0 | 0.3543 | 0.963 | 0.173 | 0.923 | 0.919 | 0.887 |
| trial_fno_w32_m12_lr3e-3 | 0 | 0.2929 | 0.854 | 0.217 | 0.875 | 0.781 | 0.939 |
| trial_fno_w32_m8_lr1e-2 | 0 | 0.2736 | 0.931 | 0.396 | 0.886 | 0.794 | 0.941 |
| trial_fno_w32_m8_lr3e-3 | 0 | 0.3197 | 0.855 | 0.363 | 0.899 | 0.769 | 0.945 |

| run | condition | error | r | rho defect |
|---|---|---|---|---|
| fno seed 0 | in_range | 0.3441 | 1.01 | -0.09 |
| fno seed 0 | nu_2e-3 | 0.3898 | 0.91 | 0.01 |
| fno seed 0 | nu_1e-3 | 0.3775 | 0.91 | 0.17 |
| fno seed 0 | nu_5e-4 | 0.4448 | 1.02 | 0.16 |
| fno seed 0 | nu_5e-2 | 0.3604 | 1.03 | 0.32 |
| fno seed 0 | k3 | 0.3120 | 0.98 | -0.22 |
| fno seed 0 | k10 | 0.5038 | 0.87 | 0.39 |
| fno seed 0 | k14 | 0.4138 | 0.85 | 0.38 |
| fno seed 0 | slope1 | 0.5422 | 0.82 | 0.57 |
| fno seed 0 | slope0.5 | 0.8321 | 0.93 | 0.18 |
| fno seed 0 | k10_slope0.5 | 2.3909 | 1.15 | -0.72 |
| fno seed 0 | k14_slope0.5 | 2.0922 | 0.91 | -0.62 |
| fno seed 0 | nu_1e-3_slope1 | 0.6364 | 0.94 | 0.30 |
| fno seed 1 | in_range | 0.3272 | 0.97 | -0.36 |
| fno seed 1 | nu_2e-3 | 0.3900 | 0.89 | -0.08 |
| fno seed 1 | nu_1e-3 | 0.3712 | 0.96 | 0.19 |
| fno seed 1 | nu_5e-4 | 0.4230 | 1.03 | 0.37 |
| fno seed 1 | nu_5e-2 | 0.3905 | 0.87 | 0.28 |
| fno seed 1 | k3 | 0.3532 | 0.98 | -0.13 |
| fno seed 1 | k10 | 0.3969 | 0.79 | 0.53 |
| fno seed 1 | k14 | 0.3668 | 0.80 | 0.40 |
| fno seed 1 | slope1 | 0.7440 | 0.57 | 0.89 |
| fno seed 1 | slope0.5 | 1.2754 | 0.56 | 0.91 |
| fno seed 1 | k10_slope0.5 | 2.9288 | 0.44 | 0.69 |
| fno seed 1 | k14_slope0.5 | 3.0291 | 0.43 | 0.73 |
| fno seed 1 | nu_1e-3_slope1 | 0.6917 | 0.94 | 0.33 |
| fno seed 2 | in_range | 0.3535 | 1.03 | 0.05 |
| fno seed 2 | nu_2e-3 | 0.3688 | 0.94 | 0.01 |
| fno seed 2 | nu_1e-3 | 0.3740 | 0.89 | 0.18 |
| fno seed 2 | nu_5e-4 | 0.4258 | 1.01 | -0.22 |
| fno seed 2 | nu_5e-2 | 0.3920 | 1.09 | 0.11 |
| fno seed 2 | k3 | 0.3223 | 1.01 | -0.43 |
| fno seed 2 | k10 | 0.6034 | 0.79 | 0.58 |
| fno seed 2 | k14 | 0.6250 | 0.82 | 0.50 |
| fno seed 2 | slope1 | 0.7611 | 0.81 | 0.42 |
| fno seed 2 | slope0.5 | 1.1034 | 0.87 | 0.32 |
| fno seed 2 | k10_slope0.5 | 2.6709 | 0.99 | 0.18 |
| fno seed 2 | k14_slope0.5 | 2.5437 | 0.98 | -0.05 |
| fno seed 2 | nu_1e-3_slope1 | 0.7437 | 0.87 | 0.28 |
| trial_fno_w32_m12_lr1e-2 seed 0 | in_range | 0.3670 | 1.01 | -0.30 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_2e-3 | 0.3581 | 0.97 | -0.15 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_1e-3 | 0.3660 | 1.07 | 0.40 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_5e-4 | 0.4587 | 1.29 | 0.23 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_5e-2 | 0.4301 | 0.92 | 0.03 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k3 | 0.3387 | 0.99 | 0.15 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k10 | 0.6316 | 0.95 | 0.79 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k14 | 0.7994 | 0.89 | 0.74 |
| trial_fno_w32_m12_lr1e-2 seed 0 | slope1 | 0.5614 | 0.87 | 0.16 |
| trial_fno_w32_m12_lr1e-2 seed 0 | slope0.5 | 0.7522 | 0.83 | 0.57 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k10_slope0.5 | 5.4290 | 1.02 | -0.15 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k14_slope0.5 | 3.8430 | 0.65 | -0.45 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_1e-3_slope1 | 0.6969 | 1.13 | 0.23 |
| trial_fno_w32_m12_lr3e-3 seed 0 | in_range | 0.3460 | 1.01 | 0.06 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_2e-3 | 0.3402 | 0.94 | 0.14 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_1e-3 | 0.3953 | 1.08 | 0.42 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_5e-4 | 0.5029 | 1.27 | 0.49 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_5e-2 | 0.3920 | 0.96 | -0.11 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k3 | 0.3059 | 0.97 | -0.14 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k10 | 0.4482 | 0.87 | 0.23 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k14 | 0.4510 | 0.85 | 0.37 |
| trial_fno_w32_m12_lr3e-3 seed 0 | slope1 | 0.5461 | 0.86 | 0.18 |
| trial_fno_w32_m12_lr3e-3 seed 0 | slope0.5 | 0.7096 | 0.90 | 0.19 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k10_slope0.5 | 1.9267 | 0.61 | 0.24 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k14_slope0.5 | 2.7153 | 0.59 | 0.40 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_1e-3_slope1 | 0.6709 | 1.08 | 0.35 |
| trial_fno_w32_m8_lr1e-2 seed 0 | in_range | 0.4082 | 0.90 | -0.32 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_2e-3 | 0.3656 | 0.90 | 0.31 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_1e-3 | 0.3602 | 0.91 | 0.30 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_5e-4 | 0.4768 | 1.08 | 0.26 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_5e-2 | 0.4379 | 0.84 | 0.12 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k3 | 0.3722 | 0.96 | -0.22 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k10 | 0.5035 | 0.81 | 0.70 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k14 | 0.4567 | 0.77 | 0.57 |
| trial_fno_w32_m8_lr1e-2 seed 0 | slope1 | 0.5911 | 0.75 | 0.47 |
| trial_fno_w32_m8_lr1e-2 seed 0 | slope0.5 | 0.7536 | 0.84 | 0.83 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k10_slope0.5 | 1.7815 | 0.57 | 0.88 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k14_slope0.5 | 1.7880 | 0.53 | 0.84 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_1e-3_slope1 | 0.6733 | 0.98 | 0.43 |
| trial_fno_w32_m8_lr3e-3 seed 0 | in_range | 0.3386 | 1.01 | -0.07 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_2e-3 | 0.3594 | 0.93 | 0.10 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_1e-3 | 0.3774 | 1.04 | 0.53 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_5e-4 | 0.4866 | 1.08 | 0.19 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_5e-2 | 0.3721 | 0.91 | 0.20 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k3 | 0.3316 | 1.02 | -0.14 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k10 | 0.4447 | 0.80 | 0.33 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k14 | 0.4569 | 0.82 | 0.56 |
| trial_fno_w32_m8_lr3e-3 seed 0 | slope1 | 0.5463 | 0.88 | 0.21 |
| trial_fno_w32_m8_lr3e-3 seed 0 | slope0.5 | 0.7696 | 0.77 | 0.81 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k10_slope0.5 | 1.8520 | 0.58 | 0.89 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k14_slope0.5 | 1.7214 | 0.60 | 0.80 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_1e-3_slope1 | 0.6420 | 1.03 | 0.28 |
