# Tables (built by `tools/tables.py`)

Every number is read from a JSON key; the keys are listed under each table. The results are synthetic; the comparison with MODFLOW 6 is a code verification. Do not edit by hand: rebuild with `python tools/tables.py`.

## Parameters

Conditions: base scenario (`configs/base_wide10.json`, salt `configs/t5_reduced_models.json`, density `configs/t15c_density_6b.json`). Every value is read from a config key.

| Symbol | Layer | Value | Unit | Typical deposit | Source | Key |
|---|---|---|---|---|---|---|
| $K_1$ | upper aquifer | 10 | m/day | sand | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: fields/K1_m_per_day` |
| $S_y$ | upper aquifer | 0.15 | — | sand | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: fields/Sy` |
| $n_1$ | upper aquifer | 0.15 | — | sand | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/fields/n1` |
| $z_s$ | upper aquifer | 22 | m | — | assumed; basis: model geometry (synthetic scenario) | `configs/base_wide10.json: fields/zs_m` |
| $z_1$ | upper aquifer bottom | 0 | m | — | assumed; basis: model geometry (synthetic scenario) | `configs/base_wide10.json: fields/z1_m` |
| $h_0$ | upper aquifer | 20 | m | — | assumed; basis: model geometry (synthetic scenario) | `configs/base_wide10.json: initial/h_m` |
| $K'$ | aquitard | 0.001 | m/day | clay, loam | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: fields/Kprime_m_per_day` |
| $b'$ | aquitard | 5 | m | clay, loam | assumed; basis: model geometry (synthetic scenario) | `configs/base_wide10.json: fields/bprime_m` |
| $n'$ | aquitard | 0.45 | — | clay | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/fields/nprime` |
| $\alpha'_z$ | aquitard | 0.05 | m | clay | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/fields/alphaprime_z_m` |
| $D'^*$ | aquitard | 8.64·10⁻⁵ | m²/day | — | assumed; basis: $10^{-9}$ m²/s = $8.64\cdot10^{-5}$ m²/day (order of molecular diffusion) | `configs/t5_reduced_models.json: transport/fields/Dprime_star_m2_per_day` |
| $T_2$ | lower aquifer | 600 | m²/day | sand, gravel | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: fields/T2_m2_per_day` |
| $S_2$ | lower aquifer | 1·10⁻⁴ | — | confined aquifer | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: fields/S2` |
| $b_2$ | lower aquifer | 20 | m | — | assumed; basis: model geometry (synthetic scenario) | `configs/t5_reduced_models.json: transport/fields/b2_m` |
| $n_2$ | lower aquifer | 0.25 | — | sand | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/fields/n2` |
| $\alpha_{L}$ | both aquifers | 10 | m | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/fields/alpha_L1_m` |
| $\alpha_{T}$ | both aquifers | 1 | m | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/fields/alpha_T1_m` |
| $D^*$ | both aquifers | 8.64·10⁻⁵ | m²/day | — | assumed; basis: $10^{-9}$ m²/s = $8.64\cdot10^{-5}$ m²/day (order of molecular diffusion) | `configs/t5_reduced_models.json: transport/fields/Dstar1_m2_per_day` |
| $W$ (recharge) | surface | 5·10⁻⁴ | m/day | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: forcing/recharge_m_per_day` |
| $E_0$ | surface | 0.003 | m/day | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: forcing/evaporation/E0_m_per_day` |
| $\Delta$ (extinction depth) | surface | 3 | m | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/base_wide10.json: forcing/evaporation/delta_critical_m` |
| $Q_2$ | well, lower aquifer | 1000 | m³/day | — | assumed; basis: model geometry (synthetic scenario) | `configs/base_wide10.json: forcing/wells[0]/rate_m3_per_day` |
| $c_1(0)$ | upper aquifer | 5 | g/l | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/initial/c1_g_per_l` |
| $c_2(0)$, $c'(0)$ | lower aquifer, aquitard | 0.5 | g/l | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/initial/c2_g_per_l` |
| $c_W$ | recharge water | 1 | g/l | — | assumed; basis: order of magnitude chosen for the synthetic scenario (no literature source) | `configs/t5_reduced_models.json: transport/recharge_concentration_g_per_l` |
| $\varepsilon$ | water density | 7.143·10⁻⁴ | m³/kg | NaCl solution | assumed; basis: $\rho=\rho_0(1+\varepsilon c)$, 1 g/l NaCl ≈ 0.7 kg/m³ (`epsilon_note`, T15b) | `configs/t15c_density_6b.json: density_leakage/epsilon` |

Typical deposit column: an assumption on which deposit type the value fits, not a source.

**Assumed values** (no literature source; all of them):

- $K_1$ = 10 m/day
- $S_y$ = 0.15 —
- $n_1$ = 0.15 —
- $z_s$ = 22 m
- $z_1$ = 0 m
- $h_0$ = 20 m
- $K'$ = 0.001 m/day
- $b'$ = 5 m
- $n'$ = 0.45 —
- $\alpha'_z$ = 0.05 m
- $D'^*$ = 8.64·10⁻⁵ m²/day
- $T_2$ = 600 m²/day
- $S_2$ = 1·10⁻⁴ —
- $b_2$ = 20 m
- $n_2$ = 0.25 —
- $\alpha_{L}$ = 10 m
- $\alpha_{T}$ = 1 m
- $D^*$ = 8.64·10⁻⁵ m²/day
- $W$ (recharge) = 5·10⁻⁴ m/day
- $E_0$ = 0.003 m/day
- $\Delta$ (extinction depth) = 3 m
- $Q_2$ = 1000 m³/day
- $c_1(0)$ = 5 g/l
- $c_2(0)$, $c'(0)$ = 0.5 g/l
- $c_W$ = 1 g/l
- $\varepsilon$ = 7.143·10⁻⁴ m³/kg

Values taken from the literature appear only in the benchmark problems (T1 Liu, T2 Rowe–Booker, T11b Sudicky, T18 field points) and in the JSON of those experiments. The base scenario has no values taken from the literature.

### Density settings (`flow.density_leakage`)

Conditions: 6b setting (`configs/t15c_density_6b.json`). Package default: density term off (`enabled` absent or false); when enabled, `aquifer_columns` defaults to true and `lower_head_elevation` to `mid`.

| Symbol | Value | Unit | Meaning | Source | Key |
|---|---|---|---|---|---|
| $\varepsilon$ | 7.143·10⁻⁴ | m³/kg | density coefficient, $\rho=\rho_0(1+\varepsilon c)$ | assumed; basis: $\rho=\rho_0(1+\varepsilon c)$, 1 g/l NaCl ≈ 0.7 kg/m³ (`epsilon_note`, T15b) | `configs/t15c_density_6b.json: density_leakage/epsilon` |
| $\xi$ | 0.001556 | m³/kg | viscosity coefficient, $\delta=1-\xi\bar c'$ | assumed; basis: order of the concentration dependence of NaCl solution viscosity (not used in the computations) | `configs/t15c_density_6b.json: density_leakage/xi` |
| viscosity | no | — | whether $\delta$ is applied | model choice: off in the computations ($\delta=1$); the viscosity variant only in tests (hand calculation) | `configs/t15c_density_6b.json: density_leakage/viscosity` |
| aquifer columns | yes | — | 6b formula ($c_1(h-z_1)+\bar c'b'+c_2(z_b-z_H)$); false — 6a | model choice (6b): flux in the hydrostatic equilibrium test $\le2.1\cdot10^{-19}$ m/day (`t6b_column.json`) | `configs/t15c_density_6b.json: density_leakage/aquifer_columns` |
| $z_H$ | mid | — | elevation of $H$; `mid`: $z_H=z_b-b_2/2$ | model choice (6b): flux in the hydrostatic equilibrium test $\le2.1\cdot10^{-19}$ m/day (`t6b_column.json`) | `configs/t15c_density_6b.json: density_leakage/lower_head_elevation` |

**Experiments with the density term enabled** (`density_leakage.enabled` = true in the config; off in all other experiments, including T12, T16, T16b, T17):

| Experiment | Config | aquisalt formula | $\varepsilon$ | viscosity | Result |
|---|---|---|---|---|---|
| T10d 6a | `configs/t10d_density_mf6.json` | 6a (`aquifer_columns` = false) | 7.143·10⁻⁴ | no | `results/json/t10d_density_mf6.json` |
| T10d 6b | `configs/t10d_density_6b.json` | 6b (`aquifer_columns` = true, $z_H$ = mid) | 7.143·10⁻⁴ | no | `results/json/t10d_density_6b.json` |
| T15c 6a | `configs/t15c_density_effect.json` | 6a | 7.143·10⁻⁴ | no | `results/json/t15c_density_effect.json` |
| T15c 6b | `configs/t15c_density_6b.json` | 6b ($z_H$ = mid) | 7.143·10⁻⁴ | no | `results/json/t15c_density_6b.json` |
| T15c 6b, T9 (c) area-fraction window | `configs/t15c_density_6b_window10.json` | 6b ($z_H$ = mid) | 7.143·10⁻⁴ | no | `results/json/t15c_density_6b_window10.json` |

In the 6b formula $z_H$ = `mid`. The single-column test (`configs/t6b_column.json`, `experiments/t6b_column.py`) evaluates the 6a and 6b formulas by hand and compares them with MF6 BUY, not through the package setting. T15b ($r$) and $r_{6b}$ (`experiments/t15b_r6b.py`, from the T15c 6b cache) are estimates only, without a model run.

## Experiments

### Water tests: Theis and Hantush

Conditions: homogeneous aquifer, well at the centre, $\Delta x$ = 50 and 25 m

| Case | max_err (relative to the largest drawdown) |
|---|---|
| theis_dx50 | 0.587% |
| theis_dx25 | 0.271% |
| hantush_dx50 | 0.552% |
| hantush_dx25 | 0.268% |

Keys: `water_analytical_comparison.json: <case>/max_err`

### T1: Liu et al. (two aquifers + aquitard, Laplace solution)

Conditions: Liu benchmark, finest grid

| Quantity | Value |
|---|---|
| $\Delta x$, m | 0.0125 |
| $M$ | 128 |
| $C_1$ max abs error | 9.892·10⁻⁵ |
| $C_2$ max abs error | 5.45·10⁻⁶ |
| $C_1$ order ($\Delta x$ family, successive) | 1.996 |
| Aquitard $Pe'$ | 0.4992 |

Keys: `t1_liu.json: finest_check/*`; `t1_liu.json: families/dx/exponential[-1]/C1_order_successive`; `t1_liu.json: aquitard_peclet`

### T2: Rowe–Booker (salt through the aquitard)

Conditions: Rowe–Booker benchmark, several $v_a$

| $v_a$, m/year | $Pe'$ | $c_B^{max}/c_0$ | $t_{max}$, years |
|---|---|---|---|
| 0 | 0 | 0.1605 | 274.9 |
| 4·10⁻⁴ | 0.2 | 0.1769 | 269.1 |
| 0.001 | 0.5 | 0.2031 | 260.2 |
| 0.003 | 1.5 | 0.3009 | 230.4 |
| 0.01 | 5 | 0.6745 | 151.1 |

Keys: `t2_rowe_booker.json: peak_table[i]/va_m_per_year, peclet_prime, cB_max_over_c0, t_max_year`; `t2_rowe_booker.json: finest_check/cB_max_rel_err_to_reference_cB_max`

On the finest grid ($M$ = 256) the error of max $c_B$: 0.013%.

### T3: grid convergence

Conditions: base scenario (3a), 1000 days; order from the three finest grids

| Family | $J^-$ order | lower mass order | $c_2$ at the well order |
|---|---|---|---|
| dx: 405, 135, 45, 15 m | 1.97 | 2 | — |
| M: 10, 10, 20, 40, 80 | — | — | — |
| tau: 20, 10, 5, 2.5 day | 1.4 | 1.35 | — |

Keys: `t3_convergence_3a.json: families/<family>/<quantity>_orders[-1]`; `t3_convergence_3a.json: families/<family>/rows[i]/<parameter>`

— : `null` in the JSON, order not determined: in the $M$ family the successive differences are 0 or at round-off level ($\le10^{-13}$; `_differences`), $c_2$ differences $\sim10^{-15}$ g/l.

### T4: water and salt balance

Conditions: base scenario (3a grid, well at a cell centre), 20 years

| Quantity | Value |
|---|---|
| steps | 760 |
| water relative residual, max | 9.911·10⁻¹¹ |
| salt relative residual, max | 1.605·10⁻¹⁰ |
| steps above $10^{-10}$ (water/salt) | 0 / 2 |
| smallest concentration, g/l | 0.5 |

Keys: `t4_balance_3a.json: summary/*`

### T5: reduced exchange models (relative to M0, 20 years)

Conditions: base scenario, 20 years

| Model | lower mass | $J^-$ | $c_2$ at the well |
|---|---|---|---|
| M1 | +1.71% | −92.5% | −11.05% |
| M2 | +13.83% | −830.9% | +1.13% |
| M3_equal | +13.83% | −830.9% | +1.13% |
| M3_double | +25.73% | −1546.9% | +13.61% |

Keys: `t5_reduced_models.json: relative_to_M0/<model>[-1]/<quantity>`

### T6/T18: 5% rule

Conditions: T6 map, all $R$, $\Phi$ (`0.05_all_R_Phi`)

| Model | $Pe'$ up to | $t/t_d$ from |
|---|---|---|
| M1 | 0.0464 | 0.001 |
| M2 | 0.0215 | 6.24 |

Keys: `t18_rule.json: rules/<model>/0.05_all_R_Phi/chosen/*`

### T7: evaporation and pumping

Conditions: base scenario, 20 years; $c_2$ limit 1 g/l

| $Q_2$, m³/day | max $c_2$ at the well, g/l | limit reached, day |
|---|---|---|
| 0 | 0.5 | — |
| 500 | 0.5003 | — |
| 1 000 | 0.50469 | — |
| 2 000 | 0.55023 | — |

Keys: `t7_evap_pumping.json: pumping_table[i]/*`

### T8: old salt in the aquitard

Conditions: base scenario, 50 years

| Case | max $c_2$ at the well, g/l | time of max, day |
|---|---|---|
| cprime0_0.5_well | 0.5037 | 18 262 |
| cprime0_0.5_nowell | 0.5 | 18 262 |
| cprime0_5_well | 1.421 | 18 262 |
| cprime0_5_nowell | 1.019 | 18 262 |
| cprime0_20_well | 4.479 | 18 262 |
| cprime0_20_nowell | 2.749 | 18 262 |

Keys: `t8_old_salt.json: runs/<case>/c2_return/c2_well_g_per_l/*`

### T9: window in the aquitard — old (centre rule) and new (area fraction)

Conditions: base scenario, 20 years; window 200×200 m, $K'\times100$; old: cells whose centre lies inside the square (40 500 m² on the 45 m grid), new: $K'=K'_0(1+99\varphi)$, $\varphi$ — fraction of the cell area inside the square

| Case | window area old / new, m² | salt passed down old, kg | new, kg | window share old | new | $c_2$ at the well old, g/l | new, g/l |
|---|---|---|---|---|---|---|---|
| c_window | 40 500 / 40 000 | 7.1042·10⁶ | 6.9821·10⁶ | 0.6016 | 0.5088 | 1.0342 | 1.0363 |
| d_heterogeneous_K1_and_window | 40 500 / 40 000 | 7.8362·10⁶ | 7.6726·10⁶ | 0.6477 | 0.5515 | 1.1453 | 1.1427 |

Keys: `t9_window.json, t9_window_v10.json: runs/<case>/window_area_m2, salt_down_total_kg, window_share_of_salt_down, outputs[-1]/c2_well_g_per_l`

Salt passed through the boundary cells of the new window (0 < $\varphi$ < 1), relative to the total downward $J^-$: c: 18 cells, 0.24; d: 18 cells, 0.248. A boundary cell has a single aquitard salt column (window and background parts mix) — an approximation.

### T9 (d) window share: Richardson extrapolation and GCI

Conditions: T16 grids L1–L3 (50/25/12.5 m), new window, 20 years; Celik et al. (2008), $F_s=1.25$

| Quantity | L1 | L2 | L3 | $p$ | extrapolated | GCI (L3) | asymptotic ratio |
|---|---|---|---|---|---|---|---|
| window share | 0.4755 | 0.5566 | 0.6006 | 0.881 | 0.6529 | 10.9% | 1.079 |
| lower bound (full cells) | 0.3309 | 0.4744 | 0.5571 | 0.794 | 0.6697 | 25.3% | 1.174 |
| upper bound (full + boundary) | 0.6434 | 0.6447 | 0.6456 | 0.442 | 0.6481 | 0.488% | 1.001 |

Keys: `t16_window_gci.json: results/<quantity>/phi, p, phi_extrapolated, GCI_fine_percent, asymptotic_ratio`; `t16_window_gci.json: results/article_value, results/t9_own_grid`

Article value: 0.653 ± 0.065. On the T9 grid (d) 0.5515 (−0.101 from the extrapolation), (c) 0.5088 (not computed on L1–L3).

### T10: code verification against MODFLOW 6 (20 years, aquisalt − MF6 relative)

Conditions: T10 model, several $N_a$

| Case | $J^-$ domain | $J^-$ centre | aquitard mass | $c_2$ at the well |
|---|---|---|---|---|
| Na5 | −0.42% | −21.8% | +101.3% | −2.80% |
| Na10 | +0.25% | −5.8% | +102.2% | −0.87% |
| Na20 | +0.07% | −2.0% | +106.4% | −0.38% |
| Na10_G10 | −0.0023% | −7.3% | +63.1% | −0.59% |

Keys: `t10_mf6.json: comparisons/<case>/rows[-1]/<quantity>/relative`

### T13, T14: full and condensed system, salt balance

Conditions: salt model tests

| Quantity | Value |
|---|---|
| T13: max relative difference | 3.552·10⁻¹⁶ |
| T14 (salt_t13): salt relative residual | 1.53·10⁻¹² |
| T14 (salt_front): salt relative residual | 1.213·10⁻⁸ |

Keys: `salt_2_checks.json: t13_full_vs_condensed/max_relative_difference`; `salt_2_checks.json: salt_balance/<config>/max_relative_residual`

### T15a: horizontal flow in the aquitard (aquisalt − MF6, 20 years)

Conditions: T10 model

| Case | $J^-$ domain | $J^-$ centre | aquitard mass |
|---|---|---|---|
| ah0_kh1 | +0.25% | −5.8% | +102.2% |
| ah10_kh100 | −1.61% | −52.2% | +102.0% |

Keys: `t15a_aquitard_horizontal.json: rows[i]/relative_aquisalt_vs_mf6/*  (i: time_day = 7300, case)`

### T15c: density effect, salt passed down (with density − without)

Conditions: 6 cases, last time (T8 50 years, the others 20 years)

| Case | 6a formula, kg | 6b formula, kg |
|---|---|---|
| T5_M0_base | 2824 | 37 615 |
| T7_Kprime_x10 | −6675 | 22 606 |
| T7_Q2_2000 | 2960 | 40 671 |
| T8_cprime0_20_well | 3.698·10⁷ | 4.69·10⁸ |
| T8_cprime0_20_nowell | 3.701·10⁷ | 4.695·10⁸ |
| T9_c_window | 17 846 | 142 588 |

Keys: `t15c_density_effect.json, t15c_density_6b.json: cases/<case>/rows[-1]/cum_salt_down_kg/on_minus_off`

T15b (`t15b_density.json`, ratio $r$) is superseded by `t15c_density_6b.json` and $r_{6b}$ (`t15b_r6b.json`).

### T15c 6b: T9 (c) window case — old and new window

Conditions: 6b setting, 20 years; old: centre rule (40 500 m² on the 45 m grid), new: area fraction (40 000 m²)

| Quantity | no density, old | no density, new | density effect old | density effect new |
|---|---|---|---|---|
| salt passed down, kg | 7.10423·10⁶ | 6.98212·10⁶ | 142 588 | 135 877 |
| $c_2$ at the well, g/l | 1.0342 | 1.0363 | 0.0093943 | 0.009573 |
| window share | 0.6016 | 0.5088 | 0.004977 | 0.004988 |

Keys: `t15c_density_6b.json, t15c_density_6b_window10.json: cases/T9_c_window/rows[-1]/cum_salt_down_kg, c2_well_g_per_l, window_share_of_salt_down`

### T10d: density effect, aquisalt 6b and MF6 BUY

Conditions: T10 model, $\Delta c$ = 20 g/l

| Time, day | aquisalt 6b, m³/day | MF6 `buy_columns` | relative difference |
|---|---|---|---|
| 365 | 10 000 | 10 120 | −1.2% |
| 1 825 | 9924.1 | 10 260 | −3.3% |
| 7 300 | 10 328 | 10 932 | −5.5% |

Keys: `t10d_density_6b.json: cases/dc20/rows[i]/comparison/domain/qL_net_m3_per_day/columns|buy_columns/*`

### T12: Picard iteration under hard conditions

Conditions: base scenario water and salt, $z_s=h_0+\Delta_c+0.05$ m (water table 5 cm below the evaporation limit, rising water table), 5 years; $\tau$ = 1, 10, 30 days, $\nu$ = 1 (2 only for $E_0=10$, $\tau=30$)

| Case | $E_0$ | steps | Picard max | Picard mean | normalized residual at stop (package criterion) | $\|r\|/\|b\|$ at stop (legacy) | water residual max, m³ | water residual / well volume | salt relative residual max | cells switching regime, max |
|---|---|---|---|---|---|---|---|---|---|---|
| E5_tau1_nu1 | 5 mm/day | 1 836 | 7 | 4.77 | 2.21·10⁻¹³ | 4·10⁻⁵ | 9.961·10⁻⁸ | 9.961·10⁻¹¹ | 5.3·10⁻¹² | 5 684 |
| E5_tau10_nu1 | 5 mm/day | 206 | 14 | 8.77 | 2.94·10⁻¹³ | 1.9·10⁻⁵ | 9.996·10⁻⁷ | 9.996·10⁻¹¹ | 7.6·10⁻¹³ | 4 580 |
| E5_tau30_nu1 | 5 mm/day | 90 | 26 | 14.2 | 2.11·10⁻¹³ | 3.8·10⁻⁶ | 2.983·10⁻⁶ | 9.945·10⁻¹¹ | 7.6·10⁻¹³ | 4 580 |
| E10_tau1_nu1 | 10 mm/day | 1 836 | 8 | 3.46 | 3.74·10⁻¹³ | 0.026 | 9.992·10⁻⁸ | 9.992·10⁻¹¹ | 5.1·10⁻¹² | 5 684 |
| E10_tau10_nu1 | 10 mm/day | 206 | 19 | 7.89 | 3.59·10⁻¹³ | 0.28 | 9.942·10⁻⁷ | 9.942·10⁻¹¹ | 7.6·10⁻¹³ | 4 580 |
| E10_tau30_nu1 | 10 mm/day | 90 | 64 | 22.7 | 3.19·10⁻¹³ | 0.94 | 2.886·10⁻⁶ | 9.743·10⁻¹¹ | 7.6·10⁻¹³ | 4 580 |
| E10_tau30_nu2 | 10 mm/day | 90 | 22 | 13 | 1.28·10⁻¹³ | 2·10⁻⁷ | 2.898·10⁻⁶ | 9.659·10⁻¹¹ | 7.6·10⁻¹³ | 4 580 |

Keys: `t12_picard.json: cases/<case>/summary/*`

### T16: grid convergence index (GCI)

Conditions: base scenario (T9 setting, homogeneous case a), 20 years; L1/L2/L3: central cell 50/25/12.5 m, $M$ = 10/20/40, $\tau_{max}$ = 10/5/2.5 days, refined together; $r_{21}$, $r_{32}$ — actual cell ratios; Celik et al. (2008), $F_s=1.25$; L3 fully refined (trial estimate 4.06 hours < 8)

| Quantity | L1 | L2 | L3 | $p$ | Richardson value | GCI$_{fine}$, % | asymptotic ratio | oscillatory |
|---|---|---|---|---|---|---|---|---|
| cumulative net $J^-$, kg | −5.361132·10⁷ | −5.3921·10⁷ | −5.409916·10⁷ | 0.798 | −5.434052·10⁷ | 0.558 | 1.0033 | no |
| lower layer salt mass, kg | 3.001577562·10⁹ | 3.001548033·10⁹ | 3.001542371·10⁹ | 2.38 | 3.001541028·10⁹ | 5.59·10⁻⁵ | 0.999998 | no |
| $c_2$ in the well cell, g/l | 0.5072524 | 0.5052134 | 0.5046397 | 1.83 | 0.504415 | 0.0557 | 0.998864 | no |

Keys: `t16_gci.json: gci/<metric>/phi[0..2] (0 — L3), p, phi_extrapolated, GCI_fine_percent, asymptotic_ratio, oscillatory`

An asymptotic ratio $\mathrm{GCI}_{32}/(r_{21}^p\,\mathrm{GCI}_{fine})\approx1$ means the solution is in the asymptotic range. The refinement changes space, time and $M$ together: $p$ is the combined order.

### T16: discontinuous $K_1$ and $K'$ window (T9 d) — two grids

Conditions: T9 d case (heterogeneous $K_1(x,y)$ + $K'$ window), L1 and L2, 20 years; no order computed

| Quantity | L1 | L2 | $(L2-L1)/L2$ | $(L2-L1)/L2$ in the homogeneous case |
|---|---|---|---|---|
| cumulative net $J^-$, kg | −4.88032·10⁷ | −4.842745·10⁷ | −0.776% | +0.574% |
| lower layer salt mass, kg | 3.002197223·10⁹ | 3.002485715·10⁹ | +0.010% | −0.00098% |
| $c_2$ in the well cell, g/l | 0.9482293 | 1.104517 | +14.150% | −0.404% |

Keys: `t16_gci.json: heterogeneous_two_grids/<metric>/*`; `t16_window_check.json: levels/<L>/window_area_m2`

Note: the $K'$ window consists of the cells whose centre lies inside the square, so its area depends on the grid: 22 500 m² on L1 (56.25% of the nominal area), 40 000 m² on L2 (100.00%); 40 500 m² on the T9 grid. The L1–L2 difference includes the difference of the window area and is not grid convergence. Recomputed with the area fraction in the next table.

### T16: T9 d case, area-fraction window — three grids

Conditions: heterogeneous $K_1(x,y)$ + $K'$ window, $K'=K'_0(1+99\varphi)$; window area 40 000 m² on every grid; L1/L2/L3, 20 years

| Quantity | L1 | L2 | L3 | $(L2-L1)/L2$ | $(L3-L2)/L3$ | $\lvert L2-L1\rvert/\lvert L3-L2\rvert$ | homogeneous $(L3-L2)/L3$ |
|---|---|---|---|---|---|---|---|
| cumulative net $J^-$, kg | −4.753348·10⁷ | −4.817202·10⁷ | −4.839661·10⁷ | +1.326% | +0.464% | 2.84 | +0.329% |
| lower layer salt mass, kg | 3.002547699·10⁹ | 3.002494351·10⁹ | 3.00246861·10⁹ | −0.002% | −0.00086% | 2.07 | −0.00019% |
| $c_2$ in the well cell, g/l | 1.153109 | 1.148773 | 1.146875 | −0.378% | −0.165% | 2.29 | −0.114% |

Keys: `t16_gci_v10.json: heterogeneous_two_grids/<metric>/L1, L2, L3, relative_difference_*, difference_ratio_L2L1_over_L3L2`

$\lvert L2-L1\rvert/\lvert L3-L2\rvert>1$: the difference decreases with grid refinement.

### T16 (area-fraction window): window cells and the salt passed through them

Conditions: T9 d, 20 years; shares relative to the total downward $J^-$

| Grid | window area, m² | full cells | boundary cells | window share ($\sum\varphi J^-$) | boundary cells share |
|---|---|---|---|---|---|
| L1 | 40 000 | 9 | 16 | 0.4755 | 0.313 |
| L2 | 40 000 | 49 | 32 | 0.5566 | 0.17 |
| L3 | 40 000 | 225 | 64 | 0.6006 | 0.0885 |

Keys: `t16_gci_v10.json: heterogeneous_two_grids/window_per_level/<L>/*`

A boundary cell has a single aquitard salt column (window and background parts mix) — an approximation.

### T16b: grid order $p$ of the water model

Conditions: Theis and Hantush, $S=10^{-4}$, $\Delta x$ = 50, 25, 12.5 m (central region with uniform spacing), $t$ = 100 days; $p=\log_2(|s_{2\Delta x}-s_{\Delta x}|/|s_{\Delta x}-s_{\Delta x/2}|)$. Part 1: stored water-test results (central region 2×2 km); part 2: Hantush, central region 6×6 km (new run)

| $r$ | Theis (part 1) | Hantush, 2 km (part 1) | Hantush, 6 km (part 2) |
|---|---|---|---|
| 200 m | 2.02 | 2.32 | 2.33 |
| 500 m | 1.36 | 1.99 | 2.06 |
| 1000 m | 1.01 | 1.42 | 2.01 |

Keys: `t16b_water.json: item1_stored_orders/<theis|hantush>/<r>|100/p`; `t16b_water.json: item2_hantush_6km/orders/<r>|100/p`

The Hantush drawdown is steady: $p$ is the same at $t$ = 1 and 10 days (in the JSON). Second order holds only for the central region with uniform spacing.

### T16b, part 4: time-step growth ratio $g$ and time error

Conditions: Theis, $\Delta x$ = 25 m, first step 0.001 day, reference — Richardson from the two smallest $g$ (error $\propto(g-1)$); points $r$ = 200, 500, 1000 m, $t$ = 1, 10, 100 days

| $g$ | relative time error, max | steps |
|---|---|---|
| 1.2 | 1.301% | 60 |
| 1.1 | 0.743% | 105 |
| 1.05 | 0.390% | 188 |
| 1.025 | 0.195% | 338 |

Keys: `t16b_water.json: item4_time_step_growth/max_over_points/<g>`; `t16b_water.json: item4_time_step_growth/runs/<g>/steps`

None of the tested $g$ reached the target $5\cdot10^{-4}$ (`largest_ratio_below_target`: null).

### T17: cell size $\Delta x_w$ around the well — water (Hantush–Jacob)

Conditions: water-test physical setting ($S_2=10^{-4}$, $K'=0.02$ m/day, domain 160 km), uniform cells of size $\Delta x_w$ around the well, growth ≤1.2 outside; $t$ = 100 days; signed relative error at a point

| $\Delta x_w$ | $r$ = 25 m | 50 m | 100 m | 300 m | well cell vs $r_e=0.2\Delta x_w$ |
|---|---|---|---|---|---|
| 50 m | — ($r<\Delta x_w$) | +1.924% | +1.586% | +0.252% | −0.002% |
| 25 m | +1.564% | +1.187% | +0.363% | +0.060% | +0.117% |
| 12.5 m | +0.928% | +0.273% | +0.079% | +0.017% | +0.133% |
| 6.25 m | +0.214% | +0.060% | +0.020% | +0.006% | +0.125% |

Keys: `t17_well_grid.json: water/<dx_w>/records[i]/point_rel_err (r_m, t_day = 100)`; `t17_well_grid.json: water/<dx_w>/records[i]/rel_err_at_r_e`

Self-check: on the finest grid the largest error at $r\ge2\Delta x_w$ is 0.214%, water test 3 gives 0.268% (`self_check`).

### T17: cell size around the well — salt (20 years)

Conditions: base scenario (T7 setting, domain 34.65 km), uniform cells in a 500 m wide region around the well (the 2 km central region of T5 is not kept)

| $\Delta x_w$ | $c_2$ in the well cell, g/l | salt taken by the well, kg | salt balance relative residual, max |
|---|---|---|---|
| 50 m | 0.504777 | 3.654706·10⁶ | 1.43·10⁻¹² |
| 25 m | 0.504567 | 3.654412·10⁶ | 1.13·10⁻¹² |
| 12.5 m | 0.504515 | 3.654297·10⁶ | 1.34·10⁻¹² |
| 6.25 m | 0.504509 | 3.654262·10⁶ | 1.69·10⁻¹² |

Keys: `t17_well_grid.json: salt/<dx_w>/values[-1]/*`; `t17_well_grid.json: salt/<dx_w>/balance_summary/max_salt_relative_residual`
