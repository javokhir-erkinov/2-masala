# aquisalt

`aquisalt` computes groundwater flow and salt transport in a two-aquifer system: an unconfined upper
aquifer and a confined lower aquifer separated by an aquitard. Heads of both aquifers are solved together
with cell-centred finite volumes and backward Euler time stepping (Picard iteration for the
head-dependent thickness and evaporation). Salt is transported in both aquifers by implicit upwind
advection and dispersion, and through the aquitard in one vertical column per cell with a monotone
(exponentially fitted) scheme; the column is condensed into the aquifer system so that the aquifer and
aquitard concentrations are solved in one step. Optional terms cover wells, recharge, evaporation and
density-driven leakage. Reduced exchange models (no aquitard storage, diffusive exchange) are compared
with the full model. The relative error of the reduced models is given by exact column solutions
(`aquisalt/column_exact.py`, `column_background.py`, `column_two_reservoir.py`) and closed-form estimates
(`aquisalt/asymptotics.py`); a criterion for the use of the reduced models was tested on factorial grids,
random points and coupled runs. The criterion is a numerical result, not a proved bound.
All results are for synthetic scenarios; the comparison with MODFLOW 6 is a code verification.

## Installation

Tested with Python 3.15.2 on Windows 11 (Intel Core i5-1155G7). Exact package versions are pinned in
`pyproject.toml` (numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pillow 13.0.0, fonttools 4.68.0, pytest 9.2.0).

```powershell
py -3.15 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .[test]            # package and tests
```

Three verification experiments (`t14_formula_map`, `t14a_column_settings`, `t14b_two_reservoir`) compare the
numerical Laplace inversion with mpmath 1.4.1: `python -m pip install -e .[control]`.

The MODFLOW 6 comparison (T10, T10c, T10d, T15a) additionally needs flopy 3.12.0 and the MODFLOW 6
executable 6.8.2. flopy is installed from PyPI; `get-modflow` (part of flopy) downloads the executable
from the MODFLOW release page (https://github.com/MODFLOW-ORG/modflow6/releases). The scripts expect it at
`.venv\Scripts\mf6.exe`:

```powershell
python -m pip install -e .[test,modflow]
get-modflow .venv\Scripts --subset mf6
```

## Tests

```powershell
python -m pytest tests
```

Expected result: `201 passed` (138 s). The test `test_flow.py` rewrites
`results/json/water_analytical_comparison.json` (only its metadata changes: run time and commit).

## Figures and tables

Each experiment reads its parameters from `configs/<name>.json` and writes `results/json/<name>.json`.
Each figure script reads only the result files and writes the PNG (600 dpi), the PDF and
`<figure>_source.json` (SHA-256 of the source files and the key numbers quoted in the caption) to
`results/figures/`. All figures below were redrawn from `results/json` in a clean copy of this repository
and are byte for byte equal to the files in `results/figures/`.

Computation times are the wall times recorded in the metadata of the result JSON (`wall_time_s`) on the
computer listed below; several runs used parallel processes or ran next to other runs. Drawing times were measured.

### Article figures

| Figure | Drawn by | Drawing time | Result files | Computed by | Computation time |
|---|---|---|---|---|---|
| Fig. 1 | `python -m experiments.fig01_schematic` | 2 s | none (sketch; parameters from `configs/`) | – | – |
| Fig. 2 | `python -m experiments.fig02_criterion` | 7 s | `t14_formula_map.json`, `t14a_constants.json`, `t20_worst_case.json`, `.npz` | `python -m experiments.t14_formula_map`, `python -m experiments.t14a_constants`, `python -m experiments.t20_worst_case` | 557 s + 1 758 s + 1 676 s |
| Fig. 3 | `python -m experiments.fig03_growth` | 5 s | `t14c_growth.npz`, `t17_growth_sign.json` | `python -m experiments.t14c_bracket --chunk-dir <folder>` (after `t14c_factorial`), `python -m experiments.t17_growth_sign` | 698 s + 1 s |
| Fig. 4 | `python -m experiments.fig04_applicability` | 5 s | `t18_applicability.json`, `.npz` | `python -m experiments.t18_applicability` | 755 s |
| Fig. 5 | `python -m experiments.fig05_2d_bound` | 35 s | `t14d_2d.json`, `t14d_2d_points.npz`, `t14d_selection.json` | `python -m experiments.t14d_2d --stage runs --cache-dir <folder>`, then `--stage classify` | 3 283 s + 29 s |
| Fig. 6 | `python -m experiments.fig06_base_scenario` | 3 s | `t7_evap_pumping.json`, `_maps.npz` | `python -m experiments.t7_evap_pumping` | 2.5 h |
| Fig. 7 | `python -m experiments.f_t8_old_salt --article` | 3 s | `t8_old_salt.json` | `python -m experiments.t8_old_salt` | 2.7 h |
| Fig. 8 | `python -m experiments.f_t9_window --stem t9_window_v10 --article` | 5 s | `t9_window_v10.json`, `_maps.npz` | `python -m experiments.t9_window --config t9_window_v10.json --json results/json/t9_window_v10.json` | 58 min |

The files are `results/figures/fig01_schematic_en` to `fig08_window_en` (`.png`, `.pdf`, `_source.json`).

### Article tables

| Table | Command | Result file | Computation time |
|---|---|---|---|
| Table 2, exact column solution | `python -m experiments.t14_formula_map` | `t14_formula_map.json` | 557 s |
| Table 2, two-reservoir solution | `python -m experiments.t14b_two_reservoir` | `t14b_two_reservoir.json` | 808 s |
| Table 2, steady two-reservoir error | `python -m experiments.t14c_steady` | `t14c_steady.json` | 8 s |
| Table 2, aquitard column flux | `python -m experiments.m_rule_laplace` | `m_rule_laplace.json` | 197 s |
| Table 2, column with the base-run settings | `python -m experiments.t14a_column_settings` | `t14a_column_settings.json` | 157 s |
| Table 2, Liu et al. (2013) | `python -m experiments.t1_liu` | `t1_liu.json` | 3.7 h |
| Table 2, Rowe and Booker (1985) | `python -m experiments.t2_rowe_booker --figure13` | `t2_rowe_booker_fig13.json` | 4 s |
| Table 2, Sudicky et al. (1985) | `python -m experiments.t11b_sudicky_3a` | `t11b_sudicky_3a.json` | 1 463 s |
| Table 2, leaky well solution | `python -m aquisalt.water_convergence`; `python -m experiments.t16b_water` | `water_1a_convergence.json`; `t16b_water.json` | not recorded; 815 s |
| Table 2, base scenario, MODFLOW 6 | `python -m experiments.t10_mf6` | `t10_mf6.json` | 3.1 h |
| Table 2, thickness-averaged aquifers | `python -m experiments.t10c_aa_error` | `t10c_aa_error.json` | 18 min |
| Table 2, grid convergence | `python -m experiments.t16_gci` | `t16_gci.json` | 2.9 h |
| Table 2, salt balance | `python -m experiments.t4_balance --config t4_balance_3a.json` | `t4_balance_3a.json` | 76 s |
| Table 3, factorial grid, random and edge points | `python -m experiments.t14d_factorial --chunk-dir <folder>` | `t14d_factorial.json` | 1 053 s |
| Table 3, dense grids and $u_s$ near 1 | `python -m experiments.t14d_bracket --chunk-dir <folder>` | `t14d_bracket.json` | 1 818 s |
| Table 3, random points, $u_s$ 0.7–1 (two sets) | `python -m experiments.t17_random_domain` | `t17_random_domain.json` | 29 s |
| Table 3, search between nodes | `python -m experiments.t14d_excess` | `t14d_excess.json` | 594 s |
| Table 4 | `python -m experiments.t14d_2d` (as for Fig. 5) | `t14d_2d.json` | 3 283 s + 29 s |
| Table 5 | `python -m experiments.t14c_base_masses --cache-dir <folder>` (after `t14a_runs --stage base`) | `t14c_base_masses.json` | 1 s after the 4 739 s run |
| Table 6, grids of 50, 25 and 12.5 m | `python -m experiments.t20_arrival_grids --cache-dir <folder>` | `t20_arrival_grids.json` | 17 552 s |
| Table 6, thresholds, 45 m grid and ensemble | `python -m experiments.t21_arrival_thresholds` (reads `t20_arrival_grids.json` and `t0_5a_crossing_v10.json`) | `t21_arrival_thresholds.json` | 0.2 s |

In the code the criterion of the article, Eq. (29), is called `D0.7` (`experiments/t14d_criterion.py`), the
dimensionless time `T` is $\tau=t/t_d$ of the article, and the closed formula `F4` is Eq. (20).

Names of the form tN refer to tests and series of runs. The suffixes _3a, _4a, _5a, _6b and _v10 mark
runs that were added or repeated later; where a run was repeated (`t3_convergence_3a`, `t4_balance_3a`,
`t11b_sudicky_3a`, `t10d_density_6b`, `t15c_density_6b`, `t0_5a_crossing_v10`, `t9_window_v10`,
`t16_gci_v10`), the earlier version is kept beside it. In `t6b_column`, `t10d_density_6b`, `t15b_r6b` and
`t15c_density_6b`, 6b denotes the density term with hydrostatic aquifer columns. Descriptions and key names
in the configuration and result files were edited for clarity after the runs, and the stored file hashes
were updated accordingly; no parameter or computed number was changed.

### Further results

| Figure / table | Computation | Figure | Result file | Computation time |
|---|---|---|---|---|
| `t4_balance_3a_en` | `python -m experiments.t4_balance --config t4_balance_3a.json` | `python -m experiments.f_t4_balance` | `results/json/t4_balance_3a.json` | 76 s |
| `t6_error_map_en` | `python -m experiments.t6_error_map`, `python -m experiments.t6_eps_check` | `python -m experiments.t6_error_map --figure-only` | `results/json/t6_error_map.json`, `t6_eps_check.json` | 451 s + 13 s |
| `t18_rule_en` | `python -m experiments.t18_rule` (after T6) | `python -m experiments.t18_rule --figure-only` | `results/json/t18_rule.json` | 237 s |
| `t7_evap_pumping_en` | `python -m experiments.t7_evap_pumping` | `python -m experiments.f_t7_evap_pumping` | `results/json/t7_evap_pumping.json` | 2.5 h |
| `t8_old_salt_en` | `python -m experiments.t8_old_salt` | `python -m experiments.f_t8_old_salt` | `results/json/t8_old_salt.json` | 2.7 h |
| `t9_window_v10_en` | `python -m experiments.t9_window --config t9_window_v10.json --json results/json/t9_window_v10.json` | `python -m experiments.f_t9_window --stem t9_window_v10` | `results/json/t9_window_v10.json` (+ `_maps.npz`) | 58 min |
| `t0_5a_crossing_v10_en` | `python -m experiments.t0_5a_crossing --config t0_5a_crossing_v10.json --json results/json/t0_5a_crossing_v10.json` | `python -m experiments.f_t0_5a_crossing --stem t0_5a_crossing_v10` | `results/json/t0_5a_crossing_v10.json` | 3.1 h |
| `t10_mf6_en` | `python -m experiments.t10_mf6` | `python -m experiments.f_t10_mf6` | `results/json/t10_mf6.json` | 3.1 h |
| `t10c_aa_error_en` | `python -m experiments.t10c_aa_error` | `python -m experiments.f_t10c_aa_error` | `results/json/t10c_aa_error.json` | 18 min |
| `t15a_aquitard_horizontal_en` | `python -m experiments.t15a_aquitard_horizontal` | `python -m experiments.f_t15a_aquitard_horizontal` | `results/json/t15a_aquitard_horizontal.json` | 68 min |
| `t10d_density_6b_en` | `python -m experiments.t10d_density_mf6 --config t10d_density_6b.json --json results/json/t10d_density_6b.json`; also `t10d_density_mf6` and `t6b_column` | `python -m experiments.f_t10d_density_6b` | `results/json/t10d_density_6b.json` | 59 min |
| `t15c_density_6b_en` | `python -m experiments.t15c_density_effect --config t15c_density_6b.json --json results/json/t15c_density_6b.json`; also `t15c_density_effect` | `python -m experiments.f_t15c_density_6b` | `results/json/t15c_density_6b.json` | 2.1 h |
| `t18_2d_check_en` | `python -m experiments.t18_2d_check --stage precheck`, then `--stage main` (both with `--cache-dir <folder>`) | `python -m experiments.f_t18_2d_check` | `results/json/t18_2d_check.json` (+ `_points.npz`) | 12 min + 1.5 h |
| `fig_background_en` | `python -m experiments.t14a_background` | `python -m experiments.f_t14a_background` | `results/json/t14a_background.json` (+ `.npz`) | 444 s |
| `fig_upper_en` | `python -m experiments.t14b_two_reservoir`; `t14b_indicator_2d` | `python -m experiments.f_t14b_upper` | `results/json/t14b_two_reservoir.json` (+ `.npz`), `t14b_indicator_2d.json` (+ `_points.npz`) | 808 s + 18 s |
| `results/tables/tables.md` | all result JSON named under each table | `python tools/tables.py` | `results/tables/tables.md` | < 1 s |

In `t18_rule.json` the block `self_checks/constant_concentration` (28 values) was computed on the grid of
`configs/base.json`. `configs/t5_reduced_models.json`, which this check reads, now points to `base_wide10.json`,
so a new run gives other values in this block. The block is not used in the article or in the figure. A full run
of `t18_rule` draws the figure without the hatched region where $\varepsilon$ is undefined; the stored figure
`t18_rule_en` is drawn by `python -m experiments.t18_rule --figure-only`, which reproduces it byte for byte.

Checks of the estimates and of the criterion that are quoted in the text of the article (series 17 to 21;
no figure):

| Result | Command | Result file | Computation time |
|---|---|---|---|
| Limit $R\to0$ of the two-reservoir column and the overshoot | `python -m experiments.t17_overshoot_limit` | `t17_overshoot_limit.json` | 2 s |
| Error of M2 for a constant source without leakage; supremum of the storage error | `python -m experiments.t17_storage_table` | `t17_storage_table.json` | 20 s |
| Errors around the first violation for $u_s>1$ | `python -m experiments.t17_first_violation` | `t17_first_violation.json` | 0.2 s |
| Salt balance of the aquitard in the base scenario | `python -m experiments.t18_aquitard_balance` | `t18_aquitard_balance.json`, `results/csv/t18_aquitard_balance.csv` | 3 251 s |
| Mean and standard deviation of $\ln K_1$ of the ten realisations | `python -m experiments.t18_k1_stats` | `t18_k1_stats.json`, `results/csv/t18_k1_stats.csv` | 1 s |
| Sign and limit of the error while the source declines | `python -m experiments.t19_growth_cases` | `t19_growth_cases.json` | 0.2 s |
| Limit formulas with the background term at the search points | `python -m experiments.t19_limit_background` | `t19_limit_background.json` | 0.3 s |
| Targeted search for $\gamma$ = 0.5–0.95 | `python -m experiments.t19_gamma_high` | `t19_gamma_high.json` | 35 s |
| Lower estimate $u_{lb}$, Eq. (27), up to $\tau=5000$ | `python -m experiments.t19_ulb_check` | `t19_ulb_check.json` | 50 s |
| Checks of the base scenario from stored files (grid Péclet number, covariance of the $K_1$ field, nodes above the estimate) | `python -m experiments.t19_base_checks` | `t19_base_checks.json` | 0.2 s |
| Inflow at the background concentration with $R_1=0$ | `python -m experiments.t20_constant_limit` | `t20_constant_limit.json` | 0.4 s |
| Map of the criterion without the ratio to the estimate (grid of Fig. 4; `t18_applicability` checks its arrays against this file) | `python -m experiments.t14d_applicability` | `t14d_applicability.json` (+ `.npz`) | 1 818 s |

`python tools/check_numbers.py results/tables/tables.md` checks that every number in the tables occurs
in the result JSON (expected: 461 numbers checked, 0 not found).

Long experiments accept `--cache-dir <folder>`: every finished run is stored there under a key made from
its inputs, so an interrupted run can be restarted without recomputing the finished parts.

Several experiments of the 14 series read runs that other experiments wrote to a cache folder. The caches,
the blocks of the factorial grids (`--chunk-dir`) and the per-point arrays of four intermediate 2D analyses
are not stored here; they are computed again with these commands:

| Needed by | Command | Time |
|---|---|---|
| `t14_indicator_2d`, `t14a_indicator_2d`, `t14b_indicator_2d` | `python -m experiments.t18_2d_check --stage precheck`, then `--stage main` (`--cache-dir`) | 12 min + 1.5 h |
| `t14a_indicator_2d`, `t14b_indicator_2d` | `python -m experiments.t14a_runs --stage thin --cache-dir <folder>` | 3 013 s |
| `t14a_base_models`, `t14c_base_masses` | `python -m experiments.t14a_runs --stage base --cache-dir <folder>` | 4 739 s |
| `t14b_indicator_2d`, `t14d_2d` | `python -m experiments.t14b_runs --stage salt`, `--stage water` (`--cache-dir`) | 1 249 s; 2 683 s |
| `t14c_bracket` | `python -m experiments.t14c_factorial --chunk-dir <folder>` | 236 s |
| `t14d_bracket` | `python -m experiments.t14d_factorial --chunk-dir <folder>` | 1 053 s |
| `t14c_indicator_2d --stage classify` | `python -m experiments.t14b_indicator_2d` (writes `t14b_indicator_2d_points.npz`) | 18 s |
| `t14d_2d --stage classify` | `python -m experiments.t14c_indicator_2d --stage classify` (writes `t14c_indicator_2d_points.npz`; needs the caches of the rows above) | 22 s |
| `t14c_indicator_2d --stage salty-classify` | `python -m experiments.t14c_indicator_2d --stage salty` | 3 006 s |

Compute resources of every experiment (grid, time steps, wall time, peak memory of measured runs):
`results/tables/compute_resources.md`.

## Compute environment

| Item | Value |
|---|---|
| CPU | 11th Gen Intel Core i5-1155G7 @ 2.50 GHz, 4 cores, 8 threads |
| Memory | 16 GB |
| OS | Windows 11 Home (build 26300) |
| Python | 3.15.2 |
| numpy / scipy / matplotlib | 2.5.5 / 1.18.1 / 3.11.2 |
| flopy / MODFLOW 6 | 3.12.0 / 6.8.2 |

## Formal proofs

The folder `lean/` contains Lean 4 proofs of the discrete properties of the salt scheme (salt balance,
uniform state, M-matrix structure and non-negativity, discrete maximum principle, elimination of the aquitard
column). `lean/THEOREMS.md` lists the 54 theorems and the item of Appendix A of the article that each one
supports. Lean and Mathlib are fixed by `lean-toolchain` and `lake-manifest.json` (v4.36.0). With `elan` installed:

```
cd lean
lake exe cache get
lake build
```

Warnings are treated as errors, so an unfinished proof makes the build fail.

## Cite as

```
<article reference>
<Zenodo DOI>
```

## License

MIT, see `LICENSE`.
