# Lean 4 proofs of the discrete properties

The files in this folder prove the discrete properties of the salt transport scheme stated in Appendix A
of the article: salt balance (A.1), uniform state (A.2), positivity (A.3), maximum principle (A.4) and
elimination of the aquitard column (A.5). The theorems are about the discrete equations over the real
numbers. They do not cover floating-point arithmetic, the Python code itself, or the closed-form error
estimates and the criterion of Section 3.

## Versions

| Item | Version |
|---|---|
| Lean | `leanprover/lean4:v4.36.0` (`lean-toolchain`) |
| Mathlib | `v4.36.0`, commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` (`lake-manifest.json`) |

## Build

```
cd lean
lake exe cache get      # optional: downloads the compiled Mathlib instead of building it
lake build
```

`lakefile.toml` sets `warningAsError = true`, so any warning, including the one for an unfinished proof
(`sorry`), makes the build fail. `Masala2/Axioms.lean` prints the axioms of every theorem listed below
during the build. All 54 depend only on the standard axioms `propext`, `Classical.choice` and
`Quot.sound`.

## Notation

| Lean | Meaning |
|---|---|
| `F i j` | water flux from cell `i` to cell `j`, `F i j = -F j i` |
| `d i j` | symmetric dispersive coefficient, `d i j = d j i`, non-negative where positivity is needed |
| `W_old`, `W_new` | water volume of a cell at the old and the new time |
| `τ` | time step (Δt in the article) |
| `q i` | water source of cell `i`; `posPart`, `negPart` are its inflow and outflow parts |
| `colTri n s F B` | tridiagonal matrix of an aquitard column with `n + 1` sublayers, `s = n'δ/Δt` |
| `F k`, `B k` (column) | link coefficients of Eq. (A1): flux `F c_upper - B c_lower`, `F - B = qL` |
| `α`, `β` | response of the column to unit concentration in the upper and the lower aquifer |
| `colWeight` | `1 - α - β` |
| `colLam` | 2 × 2 coupling `Λ` between the two aquifers after the elimination of the column |

## Theorems

### Matrix lemmas (`Masala2/Monotonicity.lean`), used in A.3, A.4 and A.5

`A` has non-positive off-diagonal entries. Rows: all row sums are positive. Columns: all column sums are positive.

| No. | Theorem | Content | Appendix |
|---|---|---|---|
| 1 | `m0_nonneg` | rows: `A x ≥ 0` implies `x ≥ 0` | A.3 |
| 2 | `m0_monotone` | rows: `A x ≤ A y` implies `x ≤ y` | A.3 |
| 3 | `m0_isUnit` | rows: `A` is invertible | A.3 |
| 4 | `m0_inv_nonneg` | rows: all entries of the inverse are non-negative | A.3 |
| 5 | `m0_existsUnique` | rows: `A x = r` has exactly one solution | A.3 |
| 6 | `m0_col_isUnit` | columns: `A` is invertible | A.3 |
| 7 | `m0_col_inv_nonneg` | columns: all entries of the inverse are non-negative | A.3 |
| 8 | `m0_col_nonneg` | columns: `A x ≥ 0` implies `x ≥ 0` | A.3 |
| 9 | `m0_col_monotone` | columns: `A x ≤ A y` implies `x ≤ y` | A.3 |
| 10 | `m0_col_existsUnique` | columns: `A x = r` has exactly one solution | A.3 |

### Aquitard link coefficients (`Masala2/AquitardSchemes.lean`), Eq. (A1)

| No. | Theorem | Content | Appendix |
|---|---|---|---|
| 11 | `bernoulli_pos` | the Bernoulli function `x/(exp x - 1)` is positive | Eq. (A1) |
| 12 | `bernoulli_neg_sub` | `B(-x) - B(x) = x` | Eq. (A1) |
| 13 | `linkCoeffs_nonneg` | `F ≥ 0` and `B ≥ 0` for the upwind, Samarskii and exponential schemes | Eq. (A1) |
| 14 | `linkCoeffs_diff` | `F - B = qL` for the three schemes | Eq. (A1) |

### Salt balance and uniform state (`Masala2/SaltBalance.lean`)

| No. | Theorem | Content | Appendix |
|---|---|---|---|
| 15 | `advFlux_antisymm` | the upwind advective flux is antisymmetric between two cells | A.1 |
| 16 | `dispFlux_antisymm` | the dispersive flux is antisymmetric between two cells | A.1 |
| 17 | `sum_advFlux_eq_zero` | the advective fluxes sum to zero over all cells | A.1 |
| 18 | `sum_dispFlux_eq_zero` | the dispersive fluxes sum to zero over all cells | A.1 |
| 19 | `s1_salt_balance` | change of the total salt mass = time step × sum of the sources | A.1 |
| 20 | `s2_constant_residual` | salt residual of a uniform state = concentration × water residual | A.2 |
| 21 | `s2_consistency` | if the water balance holds in every cell, a uniform concentration is a solution | A.2 |
| 22 | `s2_converse` | if a non-zero uniform concentration is a solution, the water balance holds in every cell | A.2 |
| 23 | `s2_inconsistent_if_water_fails` | if the water balance fails in a cell, the salt equation fails there for a non-zero uniform state | A.2 |

### M-matrix structure and positivity (`Masala2/MMatrix.lean`)

| No. | Theorem | Content | Appendix |
|---|---|---|---|
| 24 | `transportMatrix_mulVec` | the matrix reproduces the cell equation (storage, fluxes, outflow) | A.3 |
| 25 | `transportMatrix_diag` | formula of the diagonal entries | A.3 |
| 26 | `transportMatrix_off` | off-diagonal entries are non-positive | A.3 |
| 27 | `transportMatrix_colSum` | column sums equal `W_new + τ · outflow` | A.3 |
| 28 | `s3_mmatrix` | the transport matrix is an M-matrix: invertible, non-negative inverse, one solution | A.3 |
| 29 | `s3_nonneg` | non-negative old concentrations and inflow give non-negative new concentrations | A.3 |
| 30 | `colTri_off` | aquitard column: off-diagonal entries are non-positive | A.3 |
| 31 | `colTri_row` | aquitard column: formula of the row sums | A.3 |
| 32 | `colTri_col` | aquitard column: formula of the column sums | A.3 |
| 33 | `col_s3_mmatrix` | the aquitard column matrix is an M-matrix for `s > 0` | A.3 |
| 34 | `col_s3_nonneg` | aquitard concentrations stay non-negative for non-negative data | A.3 |

### Maximum principle (`Masala2/MaxPrinciple.lean`)

| No. | Theorem | Content | Appendix |
|---|---|---|---|
| 35 | `s4_lower` | aquifer, no evapotranspiration: a lower bound of the data holds for the new concentrations | A.4 |
| 36 | `s4_upper` | the same for an upper bound | A.4 |
| 37 | `s4_maxprinciple` | both bounds together | A.4 |
| 38 | `s4_evaporation_counterexample` | with evapotranspiration the upper bound fails: one cell whose volume halves | A.4 |
| 39 | `col_s4_lower` | aquitard column: lower bound | A.4 |
| 40 | `col_s4_upper` | aquitard column: upper bound | A.4 |
| 41 | `col_s4_maxprinciple` | aquitard column: both bounds together | A.4 |

### Elimination of the aquitard column (`Masala2/Condensation.lean`)

| No. | Theorem | Content | Appendix |
|---|---|---|---|
| 42 | `col_exists_alpha_beta` | `α` and `β` exist and are unique for `s > 0` | A.5 |
| 43 | `col_decomposition` | column solution = `c1 α + c2 β +` remainder, and the remainder solves the column with the old values only | A.5 |
| 44 | `col_weight_identity` | equation satisfied by the weight `1 - α - β` | A.5 |
| 45 | `col_weights_nonneg` | `α`, `β` and `1 - α - β` are non-negative | A.5 |
| 46 | `col_remainder_lower` | lower bound of the remainder by the smallest old value times the weight | A.5 |
| 47 | `col_remainder_upper` | upper bound of the remainder by the largest old value times the weight | A.5 |
| 48 | `s5_condensation_general` | any number of sublayers: `Λ` has non-positive off-diagonal entries and non-negative column sums; formulas of the row sums | A.5 |
| 49 | `s5_condensation_M1` | the same with explicit formulas for one sublayer | A.5 |
| 50 | `s5_condensation_M2` | the same with the explicit matrix for two sublayers | A.5 |
| 51 | `col_flux_condensation` | the two interface fluxes expressed through `Λ` and the remainder | A.5 |
| 52 | `coupled_s3_mmatrix` | the coupled matrix of both aquifers after the elimination is an M-matrix | A.5, A.3 |
| 53 | `coupled_s3_nonneg` | coupled system: concentrations in both aquifers and the aquitard stay non-negative | A.5, A.3 |
| 54 | `coupled_s4_maxprinciple` | coupled system without evapotranspiration: all concentrations stay within the bounds of the data | A.5, A.4 |

## Conditions not covered

- All column theorems need `s > 0`, that is, a finite time step; the steady limit `s = 0` is not proved.
- The leakage is the same at every level of the aquitard (`F k - B k = qL` for all `k`), as in the
  quasi-steady leakage model of the article.
- The central difference scheme for advection is covered only when it has the form of Eq. (A1).
