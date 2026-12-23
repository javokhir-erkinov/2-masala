# Compute resources

Computer for every run: 11th Gen Intel Core i5-1155G7 @ 2.50 GHz (4 cores, 8 threads), 16 GB RAM,
Windows 11 Home (build 26300). Software: Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1, flopy 3.12.0,
MODFLOW 6 6.8.2 (the Python, NumPy and SciPy versions are also recorded in the metadata of every result JSON).

## Full runs (results in `results/json`)

Wall time: `metadata/wall_time_s` of the result JSON, i.e. the wall clock of the run that wrote the file.
Several experiments run their cases in parallel processes (`ProcessPoolExecutor`), so the wall time is not
CPU time. Grid and time steps: as recorded in the result JSON; where the JSON does not record them, the
grid is taken from the configuration and the steps are given as "not recorded". Peak memory was not
measured for the full runs.

| Experiment | Result JSON | Grid (cells) | Time steps | Wall time | Peak memory |
|---|---|---|---|---|---|
| T1 Liu et al. | `t1_liu.json` | 1-D benchmark families | not recorded | 13 331 s (3.7 h) | not measured |
| T2 Rowe–Booker | `t2_rowe_booker.json` | 1-D column | not recorded | 4 424 s (1.2 h) | not measured |
| T3 grid convergence | `t3_convergence_3a.json` | dx, M, tau families | 400 (dx, M families), 50 (tau family, first row) | 3 101 s | not measured |
| T4 balance | `t4_balance_3a.json` | 45 × 45 (config `t4_balance_3a.json`) | 760 | 76 s | not measured |
| T5 reduced models | `t5_reduced_models.json` | 93 × 93 (config `base_wide10.json`) | 1 482 per model | 7 512 s (2.1 h) | not measured |
| T6 error map | `t6_error_map.json` | one column per map point | not recorded | 451 s | not measured |
| T6 eps check | `t6_eps_check.json` | one column per point | not recorded | 13 s | not measured |
| T7 evaporation and pumping | `t7_evap_pumping.json` | 93 × 93 | not recorded | 9 128 s (2.5 h) | not measured |
| T8 old salt | `t8_old_salt.json` | 93 × 93 | not recorded | 9 866 s (2.7 h) | not measured |
| T9 window (area fraction) | `t9_window_v10.json` | 93 × 93 | not recorded | 3 506 s | not measured |
| T7/T9 well crossing | `t0_5a_crossing_v10.json` | 93 × 93 | 1 481 per run | 11 294 s (3.1 h) | not measured |
| T10 MF6 comparison | `t10_mf6.json` | 93 × 93 (refinement 45 × 45, 135 × 135) | not recorded | 11 204 s (3.1 h) | not measured |
| T10c MF6, AA error | `t10c_aa_error.json` | 10 × 10 (config `t10c_aa_error.json`) | not recorded | 1 055 s | not measured |
| T10d density, MF6 BUY | `t10d_density_6b.json` | 93 × 93 | not recorded | 3 533 s | not measured |
| T11b Sudicky | `t11b_sudicky.json` | dx and tau families | 2 516 (dx family, first row), 642 (tau family, first row) | 987 s | not measured |
| T12 Picard | `t12_picard.json` | 93 × 93 | 1 836 / 206 / 90 (tau = 1 / 10 / 30 days) | 2 342 s | not measured |
| T15a horizontal flow, MF6 | `t15a_aquitard_horizontal.json` | 93 × 93 (T10 model) | not recorded | 4 101 s (1.1 h) | not measured |
| T15c density effect (6b) | `t15c_density_6b.json` | 93 × 93 | not recorded | 7 446 s (2.1 h) | not measured |
| T16 GCI (area-fraction window) | `t16_gci_v10.json` | 87 × 87, 135 × 135, 225 × 225 | 751, 1 479, 2 933 | 11 113 s (3.1 h) | not measured |
| T16b water order | `t16b_water.json` | up to 561 × 561 | 60 per run | 815 s | not measured |
| T17 well grid | `t17_well_grid.json` | water up to 407 × 407, salt up to 151 × 151 | not recorded | 5 590 s (1.6 h) | not measured |
| T18 rule | `t18_rule.json` | from the T6 map | not recorded | 237 s | not measured |
| T18 rule in 2D | `t18_2d_check.json` | 93 × 93, 7 variants × 3 models + 1 refined | 1 479 per run | precheck 725 s, main 5 402 s (run log of the stages; the JSON was last written from the cache, 1.8 s) | not measured |

## Full runs of the 14c and 14d series

Wall time: `metadata/wall_time_s` of the result JSON. The runs of the 14d series shared the processor with
each other. Peak memory was not measured for the full runs; measured short cases are in the last table.

| Experiment | Result JSON | Size | Processes | Wall time | Peak memory |
|---|---|---|---|---|---|
| T14c steady formulas | `t14c_steady.json` | exact formulas, random points and supremum search | 1 | 8.4 s | not measured |
| T14c earlier criterion tables | `t14c_audit_repro.json` | 17 table rows | 1 | 1 470 s | not measured |
| T14c criterion check | `t14c_audit_check.json` | exact column solution | 1 | 98 s | not measured |
| T14c factorial grid | `t14c_factorial.json` | 163 296 000 nodes, 180 blocks | 6 | 236 s | not measured |
| T14c dense grids | `t14c_bracket.json` | 34 987 440 points | 7 | 698 s | not measured |
| T14c map | `t14c_applicability.json` | 3 034 map cells, 249 480 nodes each | 5 | 966 s | not measured |
| T14c 2D runs, saline recharge | `t14c_salty_runs.json` | 93 × 93 cells, 1 479 steps per run, 20 years | 6 | 3 006 s | not measured |
| T14d factorial grid, random and edge points | `t14d_factorial.json` | 376 992 000 nodes in 204 blocks, 35 000 points | 2 | 1 053 s | not measured |
| T14d dense grids and u_s near 1 | `t14d_bracket.json` | 5 294 400 points; 3 053 635 200 nodes near u_s = 1 | 2 | 1 818 s | not measured |
| T14d search between nodes | `t14d_excess.json` | 12 searches | not recorded | 594 s | not measured |
| T14d map | `t14d_applicability.json` | 1 998 map cells, 408 408 nodes each | 2 | 1 818 s | not measured |
| T14d 2D runs, saline recharge | `t14d_2d_runs.json` | 93 × 93 cells, 1 512 steps per run, 20 years | 6 | 3 283 s | not measured |
| T14d classification of the 2D points | `t14d_2d.json` | 1 729 800 column-time points | 1 | 29 s | not measured |

## Full runs of the series 17 to 21

Wall time: `metadata/wall_time_s` of the result JSON. Peak memory was not measured.

| Experiment | Result JSON | Size | Processes | Wall time | Peak memory |
|---|---|---|---|---|---|
| T17 limit R -> 0 and overshoot | `t17_overshoot_limit.json` | limit formulas and exact two-reservoir solution at the points of the configuration | 1 | 1.6 s | not measured |
| T17 sign of the growing error | `t17_growth_sign.json` | exact two-reservoir solution, one case | 1 | 0.8 s | not measured |
| T17 constant source without leakage | `t17_storage_table.json` | exact two-reservoir solution and supremum search | 1 | 20 s | not measured |
| T17 first violation for u_s > 1 | `t17_first_violation.json` | two points | 1 | 0.2 s | not measured |
| T17 random points, u_s 0.7–1 | `t17_random_domain.json` | 2 × 200 000 points | 1 | 29 s | not measured |
| T18 map with the ratio to the estimate | `t18_applicability.json` | map cells of `t14d_applicability` | 6 | 755 s | not measured |
| T18 salt balance of the aquitard | `t18_aquitard_balance.json` | 93 × 93 cells, 545 sublayers, 1 482 steps, 20 years | 1 | 3 251 s | not measured |
| T18 statistics of ln K1 | `t18_k1_stats.json` | ten fields, no model run | 1 | 0.9 s | not measured |
| T19 error while the source declines | `t19_growth_cases.json` | exact two-reservoir solution | 1 | 0.2 s | not measured |
| T19 limit formulas with background | `t19_limit_background.json` | points of `t14d_excess.json` | 1 | 0.3 s | not measured |
| T19 search for gamma 0.5–0.95 | `t19_gamma_high.json` | 4 searches | 4 | 35 s | not measured |
| T19 lower estimate u_lb | `t19_ulb_check.json` | 250 000 points, 41 times per point | 6 | 50 s | not measured |
| T19 checks of the base scenario | `t19_base_checks.json` | stored files only, no model run | 1 | 0.2 s | not measured |
| T20 worst error with R resolved | `t20_worst_case.json` | 412 R nodes and a golden-section search per map node, direction and Phi | 7 | 1 676 s | not measured |
| T20 inflow at the background, R1 = 0 | `t20_constant_limit.json` | exact two-reservoir solution | 1 | 0.4 s | not measured |
| T20 arrival times on three grids | `t20_arrival_grids.json` | 2 cases × 3 grids (central cells 50, 25, 12.5 m), 20 years | 4 | 17 552 s (4.9 h) | not measured |
| T21 arrival at several thresholds | `t21_arrival_thresholds.json` | stored series only, no model run | 1 | 0.2 s | not measured |

## Measured short cases (365 days)

The first 365 days of eight experiments and of one T18 2D variant were computed again in a clean copy
of this repository (fresh virtual environment, no cache). Every value is bitwise equal to the same
365-day run of the development copy; MODFLOW 6 values differ by 0.
Wall time and peak memory: measured with a Windows job object around the run (peak committed memory of
all processes of the run, worker processes included; "largest process" is the largest single process).
Four cases ran at the same time, so the wall times include sharing of the CPU.

| Case (measured: short case) | Configuration | Grid (cells) | Wall time | Peak memory, all processes | Largest process |
|---|---|---|---|---|---|
| T7/T9 well crossing, 4 runs | `t0_5a_crossing_v10.json`, 365 d | 93 × 93 | 635 s | 4 265 MB | 963 MB |
| T10 MF6, Na10 and Na10_G10 | `t10_mf6.json`, 365 d | 93 × 93 | 1 552 s | 4 191 MB | 950 MB |
| T10c MF6, one case | `t10c_aa_error.json`, 365 d | 10 × 10 | 19 s | 2 392 MB | 576 MB |
| T10c face flux | `t10c_aa_error.json`, 365 d | 10 × 10 | 6 s | 596 MB | 593 MB |
| T10d density, MF6 BUY | `t10d_density_6b.json`, 365 d | 93 × 93 | 697 s | 3 705 MB | 708 MB |
| T15a horizontal flow, MF6 | `t15a_aquitard_horizontal.json`, 365 d | 93 × 93 | 222 s | 2 995 MB | 706 MB |
| T15c density effect (6b), one case | `t15c_density_6b.json`, 365 d | 93 × 93 | 715 s | 2 827 MB | 1 169 MB |
| T9 window, case c | `t9_window_v10.json`, 365 d | 93 × 93 | 224 s | 1 431 MB | 938 MB |
| T18 2D, b' = 0.2 m, fK = 0.01, alpha'_z = 0 (M0, M1, M2) | `t18_2d_check.json`, 365 d | 93 × 93 | 132 s | 2 601 MB | 711 MB |

T18 2D short case: 90 time steps per model.

## Measured short cases of the 14c and 14d series

Measured in a clean copy of this repository with the same method (Windows job object, peak committed memory of
all processes), one case after another with no other computation running. Each case uses one process.

| Case (measured: short case) | Size | Wall time | Peak memory |
|---|---|---|---|
| T14c factorial grid, one block | 907 200 nodes of 163 296 000 | 4.3 s | 257 MB |
| T14c map, one block | one pair (P, R1), all map cells | 6.7 s | 383 MB |
| T14c 2D run `thin_b01`, M2, saline recharge, 365 d | 93 × 93 cells, 90 time steps | 58 s | 289 MB |
| T14d factorial grid, one block | 1 848 000 nodes of 376 992 000 | 5.0 s | 356 MB |
| T14d u_s near 1, one block | one pair (P, R1), every third T and R, every fourth u_s | 2.1 s | 148 MB |
| T14d map, one block | one pair (P, R1), every fourth T and R | 4.5 s | 333 MB |
| T14d search between nodes, one search | 1 of 12 searches | 8.2 s | 69 MB |
| T14d 2D run `thin_b01_b1x2`, M2, saline recharge, 365 d | 93 × 93 cells, 90 time steps | 57 s | 289 MB |
| T14d classification of the 2D points | full case, from the cached runs | 24 s | 911 MB |
