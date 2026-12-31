## Validation r against usefulness of D, one row per trained network

| pde | run | median validation error | validation r | mean within-condition rho |
|---|---|---|---|---|
| burgers | cnn | 0.0022 | 0.40 | 0.83 |
| burgers | cnn | 0.0023 | 0.40 | 0.88 |
| burgers | cnn | 0.0022 | 0.41 | 0.89 |
| burgers | fno | 0.0036 | 0.46 | 0.77 |
| burgers | fno | 0.0037 | 0.45 | 0.77 |
| burgers | fno | 0.0035 | 0.42 | 0.79 |
| burgers | fno_data100 | 0.0072 | 0.52 | 0.79 |
| burgers | fno_data100 | 0.0062 | 0.48 | 0.78 |
| burgers | fno_data100 | 0.0061 | 0.44 | 0.79 |
| burgers | fno_data100_phys01 | 0.0062 | 0.46 | 0.83 |
| burgers | fno_data100_phys01 | 0.0059 | 0.45 | 0.81 |
| burgers | fno_data100_phys01 | 0.0056 | 0.43 | 0.83 |
| burgers | fno_data250 | 0.0039 | 0.49 | 0.80 |
| burgers | fno_data250 | 0.0047 | 0.39 | 0.80 |
| burgers | fno_data250 | 0.0044 | 0.48 | 0.81 |
| burgers | fno_data500 | 0.0038 | 0.47 | 0.77 |
| burgers | fno_data500 | 0.0040 | 0.40 | 0.78 |
| burgers | fno_data500 | 0.0036 | 0.50 | 0.80 |
| burgers | fno_grid | 0.0035 | 0.46 | 0.80 |
| burgers | fno_grid | 0.0036 | 0.50 | 0.82 |
| burgers | fno_grid | 0.0034 | 0.47 | 0.72 |
| burgers | fno_maxlag20 | 0.0039 | 0.85 | 0.73 |
| burgers | fno_maxlag20 | 0.0040 | 0.78 | 0.73 |
| burgers | fno_maxlag20 | 0.0038 | 0.78 | 0.74 |
| burgers | fno_modes24 | 0.0039 | 0.43 | 0.90 |
| burgers | fno_modes24 | 0.0034 | 0.45 | 0.90 |
| burgers | fno_modes24 | 0.0036 | 0.42 | 0.88 |
| burgers | fno_modes8 | 0.0041 | 0.46 | 0.89 |
| burgers | fno_modes8 | 0.0045 | 0.43 | 0.88 |
| burgers | fno_modes8 | 0.0044 | 0.46 | 0.90 |
| burgers | fno_phys001 | 0.0035 | 0.45 | 0.79 |
| burgers | fno_phys001 | 0.0034 | 0.47 | 0.79 |
| burgers | fno_phys001 | 0.0035 | 0.41 | 0.78 |
| burgers | fno_phys01 | 0.0033 | 0.48 | 0.81 |
| burgers | fno_phys01 | 0.0033 | 0.46 | 0.78 |
| burgers | fno_phys01 | 0.0031 | 0.42 | 0.78 |
| burgers | fno_phys1 | 0.0034 | 0.43 | 0.92 |
| burgers | fno_phys1 | 0.0032 | 0.38 | 0.90 |
| burgers | fno_phys1 | 0.0029 | 0.40 | 0.90 |
| burgers | fno_phys10 | 0.0042 | 0.51 | 0.87 |
| burgers | fno_phys3 | 0.0032 | 0.45 | 0.90 |
| burgers | fno_soft_ic | 0.0039 | 0.49 | 0.89 |
| burgers | fno_soft_ic | 0.0039 | 0.49 | 0.91 |
| burgers | fno_soft_ic | 0.0039 | 0.47 | 0.91 |
| burgers | fno_width16 | 0.0053 | 0.49 | 0.85 |
| burgers | fno_width16 | 0.0062 | 0.42 | 0.82 |
| burgers | fno_width16 | 0.0063 | 0.42 | 0.81 |
| burgers | fno_width64 | 0.0031 | 0.46 | 0.81 |
| burgers | fno_width64 | 0.0029 | 0.45 | 0.74 |
| burgers | fno_width64 | 0.0029 | 0.48 | 0.80 |
| burgers | tune_cnn_lr1e-2 | 0.0046 | 0.41 | 0.58 |
| burgers | tune_cnn_lr3e-3 | 0.0025 | 0.42 | 0.81 |
| burgers | tune_cnn_lr3e-4 | 0.0034 | 0.42 | 0.87 |
| burgers | tune_fno_lr1e-2 | 0.0043 | 0.49 | 0.80 |
| burgers | tune_fno_lr1e-3 | 0.0041 | 0.45 | 0.78 |
| burgers | tune_fno_lr3e-4 | 0.0072 | 0.44 | 0.80 |
| burgers | tune_unet_lr1e-2 | 0.0089 | 0.36 | 0.90 |
| burgers | tune_unet_lr1e-3 | 0.0044 | 0.54 | 0.68 |
| burgers | tune_unet_lr3e-3 | 0.0037 | 0.42 | 0.81 |
| burgers | tune_unet_lr3e-4 | 0.0133 | 0.59 | 0.73 |
| burgers | unet | 0.0035 | 0.42 | 0.78 |
| burgers | unet | 0.0036 | 0.50 | 0.78 |
| navier_stokes | cnn | 0.3021 | 0.93 | 0.37 |
| navier_stokes | cnn | 0.2940 | 0.95 | 0.35 |
| navier_stokes | cnn | 0.2901 | 0.91 | 0.47 |
| navier_stokes | fno | 0.3019 | 0.88 | 0.08 |
| navier_stokes | fno | 0.3076 | 0.89 | 0.40 |
| navier_stokes | fno | 0.3055 | 0.90 | 0.19 |
| navier_stokes | trial_fno_1600 | 0.3294 | 0.88 | 0.08 |
| navier_stokes | trial_fno_1600_long | 0.3207 | 0.89 | 0.29 |
| navier_stokes | trial_fno_6400 | 0.3142 | 0.87 | -0.00 |
| navier_stokes | trial_unet_1600 | 0.3006 | 0.94 | 0.09 |
| navier_stokes | trial_unet_1600_long | 0.3190 | 0.89 | 0.10 |
| navier_stokes | trial_unet_6400 | 0.2955 | 0.94 | 0.05 |
| navier_stokes | trial_unet_6400_long | 0.2988 | 0.90 | 0.24 |
| navier_stokes | tune1600_cnn_lr1e-3 | 0.3042 | 0.93 | 0.22 |
| navier_stokes | tune1600_cnn_lr3e-3 | 0.3158 | 0.89 | 0.15 |
| navier_stokes | tune1600_cnn_lr3e-4 | 0.3137 | 0.89 | 0.10 |
| navier_stokes | tune1600_fno_lr1e-1 | 0.6858 | 1.00 | -0.29 |
| navier_stokes | tune1600_fno_lr3e-2 | 0.3289 | 0.87 | 0.24 |
| navier_stokes | tune1600_unet_lr1e-3 | 0.3136 | 0.95 | 0.03 |
| navier_stokes | tune_cnn_lr1e-2 | 0.3581 | 0.88 | 0.25 |
| navier_stokes | tune_cnn_lr1e-3 | 0.3434 | 0.83 | 0.31 |
| navier_stokes | tune_cnn_lr3e-2 | 0.6420 | 1.00 | 0.09 |
| navier_stokes | tune_cnn_lr3e-3 | 0.3433 | 0.85 | 0.00 |
| navier_stokes | tune_cnn_lr3e-4 | 0.3313 | 0.91 | 0.36 |
| navier_stokes | tune_fno_lr1e-2 | 0.3604 | 0.82 | 0.08 |
| navier_stokes | tune_fno_lr1e-3 | 0.3613 | 0.80 | 0.18 |
| navier_stokes | tune_fno_lr3e-2 | 0.3621 | 0.82 | 0.20 |
| navier_stokes | tune_fno_lr3e-3 | 0.3823 | 0.79 | 0.00 |
| navier_stokes | tune_fno_lr3e-4 | 0.3973 | 0.85 | 0.24 |
| navier_stokes | tune_unet_lr1e-3 | 0.3226 | 0.90 | 0.05 |
| navier_stokes | tune_unet_lr3e-3 | 0.3393 | 0.87 | 0.06 |
| navier_stokes | tune_unet_lr3e-4 | 0.3736 | 0.91 | 0.06 |
| navier_stokes | unet | 0.2891 | 0.94 | 0.23 |
| navier_stokes | unet | 0.2743 | 0.94 | 0.06 |

all: 96 networks, Spearman -0.77 [-0.838, -0.618] (bootstrap over run names); validation r, 10-90 %: 0.42 to 0.92.

burgers only: 62 networks, Spearman -0.31 [-0.576, 0.062] (bootstrap over run names); validation r, 10-90 %: 0.40 to 0.51.

navier_stokes only: 34 networks, Spearman 0.01 [-0.395, 0.361] (bootstrap over run names); validation r, 10-90 %: 0.83 to 0.95.
