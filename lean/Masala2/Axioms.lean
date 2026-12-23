import Masala2.Monotonicity
import Masala2.AquitardSchemes
import Masala2.SaltBalance
import Masala2.MMatrix
import Masala2.MaxPrinciple
import Masala2.Condensation

/-! Axiom check for every main theorem in `Masala2`. -/

-- M0 (row-sum and column-sum / transposed)
#print axioms Masala2.m0_nonneg
#print axioms Masala2.m0_monotone
#print axioms Masala2.m0_isUnit
#print axioms Masala2.m0_inv_nonneg
#print axioms Masala2.m0_existsUnique
#print axioms Masala2.m0_col_isUnit
#print axioms Masala2.m0_col_inv_nonneg
#print axioms Masala2.m0_col_nonneg
#print axioms Masala2.m0_col_monotone
#print axioms Masala2.m0_col_existsUnique

-- Aquitard link schemes (upwind, samarskii, exponential)
#print axioms Masala2.bernoulli_pos
#print axioms Masala2.bernoulli_neg_sub
#print axioms Masala2.linkCoeffs_nonneg
#print axioms Masala2.linkCoeffs_diff

-- S1 (Discrete salt balance)
#print axioms Masala2.advFlux_antisymm
#print axioms Masala2.dispFlux_antisymm
#print axioms Masala2.sum_advFlux_eq_zero
#print axioms Masala2.sum_dispFlux_eq_zero
#print axioms Masala2.s1_salt_balance

-- S2 (Consistency: Dawson–Sun–Wheeler 2004)
#print axioms Masala2.s2_constant_residual
#print axioms Masala2.s2_consistency
#print axioms Masala2.s2_converse
#print axioms Masala2.s2_inconsistent_if_water_fails

-- S3 (M-matrix and non-negativity: horizon & aquitard column)
#print axioms Masala2.transportMatrix_mulVec
#print axioms Masala2.transportMatrix_diag
#print axioms Masala2.transportMatrix_off
#print axioms Masala2.transportMatrix_colSum
#print axioms Masala2.s3_mmatrix
#print axioms Masala2.s3_nonneg
#print axioms Masala2.colTri_off
#print axioms Masala2.colTri_row
#print axioms Masala2.colTri_col
#print axioms Masala2.col_s3_mmatrix
#print axioms Masala2.col_s3_nonneg

-- S4 (Maximum principle & evaporation counterexample)
#print axioms Masala2.s4_lower
#print axioms Masala2.s4_upper
#print axioms Masala2.s4_maxprinciple
#print axioms Masala2.s4_evaporation_counterexample
#print axioms Masala2.col_s4_lower
#print axioms Masala2.col_s4_upper
#print axioms Masala2.col_s4_maxprinciple

-- S5 (Condensation: M=1, M=2, general M) & coupled S3/S4
#print axioms Masala2.col_exists_alpha_beta
#print axioms Masala2.col_decomposition
#print axioms Masala2.col_weight_identity
#print axioms Masala2.col_weights_nonneg
#print axioms Masala2.col_remainder_lower
#print axioms Masala2.col_remainder_upper
#print axioms Masala2.s5_condensation_general
#print axioms Masala2.s5_condensation_M1
#print axioms Masala2.s5_condensation_M2
#print axioms Masala2.col_flux_condensation
#print axioms Masala2.coupled_s3_mmatrix
#print axioms Masala2.coupled_s3_nonneg
#print axioms Masala2.coupled_s4_maxprinciple
