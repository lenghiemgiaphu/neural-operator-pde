## Wider Navier-Stokes FNO against the main FNO, one row per network

| run | seed | median validation error | validation r | mean within-condition rho | AUROC defect | AUROC residual | AUROC roughness |
|---|---|---|---|---|---|---|---|
| fno | 0 | 0.3019 | 0.881 | 0.082 | 0.879 | 0.713 | 0.937 |
| fno | 1 | 0.3076 | 0.887 | 0.402 | 0.975 | 0.874 | 0.976 |
| fno | 2 | 0.3055 | 0.903 | 0.190 | 0.913 | 0.831 | 0.944 |
| trial_fno_w32_m12_lr1e-2 | 0 | 0.3543 | 0.963 | 0.125 | 0.935 | 0.923 | 0.897 |
| trial_fno_w32_m12_lr3e-3 | 0 | 0.2929 | 0.854 | 0.215 | 0.893 | 0.803 | 0.934 |
| trial_fno_w32_m8_lr1e-2 | 0 | 0.2736 | 0.931 | 0.267 | 0.895 | 0.829 | 0.942 |
| trial_fno_w32_m8_lr3e-3 | 0 | 0.3197 | 0.855 | 0.290 | 0.906 | 0.812 | 0.929 |

| run | condition | error | r | rho defect |
|---|---|---|---|---|
| fno seed 0 | in_range | 0.3487 | 1.04 | -0.12 |
| fno seed 0 | nu_2e-3 | 0.3570 | 0.93 | 0.32 |
| fno seed 0 | nu_1e-3 | 0.3754 | 1.00 | -0.13 |
| fno seed 0 | nu_5e-4 | 0.4083 | 1.01 | 0.34 |
| fno seed 0 | nu_5e-2 | 0.3179 | 0.92 | 0.13 |
| fno seed 0 | k3 | 0.3012 | 0.97 | -0.04 |
| fno seed 0 | k10 | 0.5355 | 0.86 | 0.39 |
| fno seed 0 | k14 | 0.4630 | 0.86 | 0.53 |
| fno seed 0 | slope1 | 0.5718 | 0.84 | 0.42 |
| fno seed 0 | slope0.5 | 0.7779 | 0.81 | 0.32 |
| fno seed 0 | k10_slope0.5 | 2.6079 | 1.07 | -0.68 |
| fno seed 0 | k14_slope0.5 | 2.3857 | 1.07 | -0.62 |
| fno seed 0 | nu_1e-3_slope1 | 0.6420 | 1.01 | 0.22 |
| fno seed 1 | in_range | 0.3313 | 0.98 | -0.18 |
| fno seed 1 | nu_2e-3 | 0.3516 | 0.93 | 0.00 |
| fno seed 1 | nu_1e-3 | 0.3980 | 1.00 | 0.01 |
| fno seed 1 | nu_5e-4 | 0.3943 | 1.03 | 0.27 |
| fno seed 1 | nu_5e-2 | 0.3477 | 0.89 | 0.37 |
| fno seed 1 | k3 | 0.3318 | 1.03 | -0.07 |
| fno seed 1 | k10 | 0.3937 | 0.84 | 0.67 |
| fno seed 1 | k14 | 0.3777 | 0.74 | 0.66 |
| fno seed 1 | slope1 | 0.9293 | 0.60 | 0.84 |
| fno seed 1 | slope0.5 | 1.3121 | 0.58 | 0.81 |
| fno seed 1 | k10_slope0.5 | 3.3387 | 0.43 | 0.80 |
| fno seed 1 | k14_slope0.5 | 2.8789 | 0.39 | 0.81 |
| fno seed 1 | nu_1e-3_slope1 | 0.6574 | 0.97 | 0.22 |
| fno seed 2 | in_range | 0.3080 | 1.03 | -0.15 |
| fno seed 2 | nu_2e-3 | 0.3492 | 0.88 | 0.25 |
| fno seed 2 | nu_1e-3 | 0.4004 | 0.94 | -0.20 |
| fno seed 2 | nu_5e-4 | 0.3858 | 1.01 | 0.09 |
| fno seed 2 | nu_5e-2 | 0.3816 | 0.93 | 0.19 |
| fno seed 2 | k3 | 0.3116 | 1.00 | -0.17 |
| fno seed 2 | k10 | 0.6803 | 0.79 | 0.43 |
| fno seed 2 | k14 | 0.5548 | 0.84 | 0.60 |
| fno seed 2 | slope1 | 0.7888 | 0.75 | 0.50 |
| fno seed 2 | slope0.5 | 0.9824 | 0.89 | 0.14 |
| fno seed 2 | k10_slope0.5 | 2.8298 | 0.97 | 0.21 |
| fno seed 2 | k14_slope0.5 | 2.4545 | 1.00 | 0.11 |
| fno seed 2 | nu_1e-3_slope1 | 0.7073 | 0.92 | 0.44 |
| trial_fno_w32_m12_lr1e-2 seed 0 | in_range | 0.3676 | 0.99 | -0.28 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_2e-3 | 0.3629 | 1.04 | -0.15 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_1e-3 | 0.4178 | 1.07 | 0.03 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_5e-4 | 0.4297 | 1.16 | 0.25 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_5e-2 | 0.3918 | 0.90 | -0.25 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k3 | 0.3454 | 0.97 | -0.26 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k10 | 0.6387 | 0.91 | 0.79 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k14 | 0.6389 | 0.89 | 0.81 |
| trial_fno_w32_m12_lr1e-2 seed 0 | slope1 | 0.5551 | 0.92 | 0.10 |
| trial_fno_w32_m12_lr1e-2 seed 0 | slope0.5 | 0.7181 | 0.85 | 0.35 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k10_slope0.5 | 7.0300 | 1.55 | 0.13 |
| trial_fno_w32_m12_lr1e-2 seed 0 | k14_slope0.5 | 4.3178 | 0.87 | -0.37 |
| trial_fno_w32_m12_lr1e-2 seed 0 | nu_1e-3_slope1 | 0.7147 | 1.12 | 0.47 |
| trial_fno_w32_m12_lr3e-3 seed 0 | in_range | 0.3742 | 0.92 | 0.06 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_2e-3 | 0.3610 | 1.05 | 0.04 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_1e-3 | 0.4295 | 1.14 | -0.01 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_5e-4 | 0.4816 | 1.22 | 0.60 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_5e-2 | 0.3107 | 0.97 | -0.16 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k3 | 0.3029 | 0.99 | -0.04 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k10 | 0.4824 | 0.87 | 0.45 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k14 | 0.4406 | 0.86 | 0.68 |
| trial_fno_w32_m12_lr3e-3 seed 0 | slope1 | 0.5028 | 0.90 | -0.00 |
| trial_fno_w32_m12_lr3e-3 seed 0 | slope0.5 | 0.7160 | 0.84 | 0.33 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k10_slope0.5 | 2.0036 | 0.65 | 0.37 |
| trial_fno_w32_m12_lr3e-3 seed 0 | k14_slope0.5 | 2.5816 | 0.60 | 0.18 |
| trial_fno_w32_m12_lr3e-3 seed 0 | nu_1e-3_slope1 | 0.7153 | 1.12 | 0.29 |
| trial_fno_w32_m8_lr1e-2 seed 0 | in_range | 0.3899 | 0.97 | -0.07 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_2e-3 | 0.3560 | 1.02 | -0.06 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_1e-3 | 0.4534 | 1.01 | -0.33 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_5e-4 | 0.4168 | 1.11 | 0.23 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_5e-2 | 0.4064 | 0.87 | 0.31 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k3 | 0.3116 | 1.04 | -0.49 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k10 | 0.4923 | 0.79 | 0.71 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k14 | 0.4580 | 0.78 | 0.48 |
| trial_fno_w32_m8_lr1e-2 seed 0 | slope1 | 0.5326 | 0.83 | 0.22 |
| trial_fno_w32_m8_lr1e-2 seed 0 | slope0.5 | 0.7190 | 0.73 | 0.66 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k10_slope0.5 | 2.7679 | 0.49 | 0.75 |
| trial_fno_w32_m8_lr1e-2 seed 0 | k14_slope0.5 | 2.0363 | 0.47 | 0.90 |
| trial_fno_w32_m8_lr1e-2 seed 0 | nu_1e-3_slope1 | 0.6712 | 1.02 | 0.17 |
| trial_fno_w32_m8_lr3e-3 seed 0 | in_range | 0.3099 | 0.93 | 0.07 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_2e-3 | 0.3699 | 1.00 | -0.07 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_1e-3 | 0.3990 | 1.09 | -0.11 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_5e-4 | 0.4615 | 1.07 | 0.22 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_5e-2 | 0.3378 | 0.95 | -0.06 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k3 | 0.3021 | 1.00 | -0.25 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k10 | 0.4751 | 0.78 | 0.63 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k14 | 0.4530 | 0.86 | 0.60 |
| trial_fno_w32_m8_lr3e-3 seed 0 | slope1 | 0.5236 | 0.87 | 0.27 |
| trial_fno_w32_m8_lr3e-3 seed 0 | slope0.5 | 0.7248 | 0.74 | 0.55 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k10_slope0.5 | 1.9122 | 0.56 | 0.81 |
| trial_fno_w32_m8_lr3e-3 seed 0 | k14_slope0.5 | 1.8163 | 0.58 | 0.90 |
| trial_fno_w32_m8_lr3e-3 seed 0 | nu_1e-3_slope1 | 0.6825 | 0.95 | 0.20 |
