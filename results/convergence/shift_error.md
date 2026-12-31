# Error of the reference solutions of the shift sets

Largest relative L2 difference to a run with twice the grid and half the step, over 40 (Burgers) or 8 (Navier-Stokes) trajectories.
Single-precision values are compared: 0.0e+00 means below single precision.

| pde | condition | error |
|---|---|---|
| burgers | in_range | 1.3e-08 |
| burgers | nu_0.035 | 5.7e-08 |
| burgers | nu_0.02 | 1.2e-05 |
| burgers | nu_0.3 | 0.0e+00 |
| burgers | nu_0.5 | 0.0e+00 |
| burgers | k4 | 3.5e-07 |
| burgers | k16 | 2.7e-08 |
| burgers | k24 | 1.6e-08 |
| burgers | slope1 | 1.5e-08 |
| burgers | slope0.5 | 2.8e-08 |
| burgers | k16_slope1 | 2.1e-08 |
| burgers | k16_slope0.5 | 2.6e-08 |
| burgers | k24_slope0.5 | 1.7e-08 |
| burgers | nu_0.02_slope1 | 6.4e-06 |
| navier_stokes | in_range | 1.9e-06 |
| navier_stokes | nu_2e-3 | 1.5e-04 |
| navier_stokes | nu_1e-3 | 1.3e-07 |
| navier_stokes | nu_5e-4 | 2.0e-06 |
| navier_stokes | nu_5e-2 | 1.6e-08 |
| navier_stokes | k3 | 6.0e-05 |
| navier_stokes | k10 | 3.7e-05 |
| navier_stokes | k14 | 2.5e-05 |
| navier_stokes | slope1 | 2.2e-05 |
| navier_stokes | slope0.5 | 5.0e-05 |
| navier_stokes | k10_slope0.5 | 6.7e-05 |
| navier_stokes | k14_slope0.5 | 9.7e-05 |
| navier_stokes | nu_1e-3_slope1 | 4.9e-06 |
