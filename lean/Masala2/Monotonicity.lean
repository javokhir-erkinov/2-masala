import Mathlib

/-!
# Monotonicity (M0): row-sum and column-sum (transposed) forms

The column-sum (transposed) theorems are the ones needed for
conservative solute transport matrices.

1. Row-sum M0: if `A` has non-positive off-diagonal entries and strictly
   positive row sums, then `A *ᵥ x ≥ 0 → x ≥ 0`, `IsUnit A`, `A⁻¹ ≥ 0`,
   and `A *ᵥ x = r` has a unique solution monotone in `r`.
2. Column-sum (transposed) M0: if `A` has non-positive off-diagonal entries
   and strictly positive column sums, then `Aᵀ` satisfies row-sum M0, hence
   `IsUnit A`, `A⁻¹ ≥ 0`, `A *ᵥ x ≥ 0 → x ≥ 0`, and `A *ᵥ x = r` has a
   unique solution monotone in `r`.
-/

open Finset Matrix

namespace Masala2

variable {ι : Type*} [Fintype ι]

/-- **M0 (row-sum form)**: `A x ≥ 0` implies `x ≥ 0`. -/
theorem m0_nonneg (A : Matrix ι ι ℝ) (hoff : ∀ i j, i ≠ j → A i j ≤ 0)
    (hrow : ∀ i, 0 < ∑ j, A i j) (x : ι → ℝ) (hx : ∀ i, 0 ≤ (A *ᵥ x) i) :
    ∀ i, 0 ≤ x i := by
  by_contra hcon
  simp only [not_forall, not_le] at hcon
  obtain ⟨k, hk⟩ := hcon
  obtain ⟨i, -, hi⟩ := Finset.exists_min_image Finset.univ x ⟨k, Finset.mem_univ k⟩
  have hxi : x i < 0 := lt_of_le_of_lt (hi k (Finset.mem_univ _)) hk
  have h1 : (A *ᵥ x) i ≤ (∑ j, A i j) * x i := by
    rw [mulVec, dotProduct, Finset.sum_mul]
    refine Finset.sum_le_sum fun j _ => ?_
    by_cases hij : i = j
    · subst hij; exact le_refl _
    · exact mul_le_mul_of_nonpos_left (hi j (Finset.mem_univ _)) (hoff i j hij)
  have h2 : (∑ j, A i j) * x i < 0 := mul_neg_of_pos_of_neg (hrow i) hxi
  linarith [hx i]

/-- Monotone dependence on the right-hand side (row-sum M0). -/
theorem m0_monotone (A : Matrix ι ι ℝ) (hoff : ∀ i j, i ≠ j → A i j ≤ 0)
    (hrow : ∀ i, 0 < ∑ j, A i j) (x y : ι → ℝ) (h : ∀ i, (A *ᵥ x) i ≤ (A *ᵥ y) i) :
    ∀ i, x i ≤ y i := by
  intro i
  have := m0_nonneg A hoff hrow (y - x) (fun k => by
    rw [mulVec_sub, Pi.sub_apply]; linarith [h k]) i
  simp only [Pi.sub_apply] at this
  linarith

/-- `A` is injective as a linear map (row-sum M0). -/
theorem m0_injective (A : Matrix ι ι ℝ) (hoff : ∀ i j, i ≠ j → A i j ≤ 0)
    (hrow : ∀ i, 0 < ∑ j, A i j) : Function.Injective A.mulVec := by
  intro x y hxy
  funext i
  have a := m0_monotone A hoff hrow x y (fun k => by rw [hxy]) i
  have b := m0_monotone A hoff hrow y x (fun k => by rw [hxy]) i
  linarith

/-- `A` is invertible (row-sum M0). -/
theorem m0_isUnit [DecidableEq ι] (A : Matrix ι ι ℝ) (hoff : ∀ i j, i ≠ j → A i j ≤ 0)
    (hrow : ∀ i, 0 < ∑ j, A i j) : IsUnit A :=
  Matrix.mulVec_injective_iff_isUnit.mp (m0_injective A hoff hrow)

/-- All entries of `A⁻¹` are non-negative (row-sum M0). -/
theorem m0_inv_nonneg [DecidableEq ι] (A : Matrix ι ι ℝ) (hoff : ∀ i j, i ≠ j → A i j ≤ 0)
    (hrow : ∀ i, 0 < ∑ j, A i j) : ∀ i j, 0 ≤ A⁻¹ i j := by
  intro i j
  have hd : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp (m0_isUnit A hoff hrow)
  have hcol : A *ᵥ (A⁻¹ *ᵥ Pi.single j 1) = Pi.single j 1 := by
    rw [mulVec_mulVec, Matrix.mul_nonsing_inv A hd, one_mulVec]
  have h := m0_nonneg A hoff hrow _ (fun k => by
    rw [hcol]
    by_cases hk : k = j
    · subst hk; simp
    · simp [hk]) i
  simpa [mulVec, dotProduct, Pi.single_apply] using h

/-- Every system `A x = r` has exactly one solution (row-sum M0). -/
theorem m0_existsUnique [DecidableEq ι] (A : Matrix ι ι ℝ) (hoff : ∀ i j, i ≠ j → A i j ≤ 0)
    (hrow : ∀ i, 0 < ∑ j, A i j) (r : ι → ℝ) : ∃! x, A *ᵥ x = r := by
  have hd : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp (m0_isUnit A hoff hrow)
  refine ⟨A⁻¹ *ᵥ r, ?_, fun y hy => ?_⟩
  · show A *ᵥ (A⁻¹ *ᵥ r) = r
    rw [mulVec_mulVec, Matrix.mul_nonsing_inv A hd, one_mulVec]
  · apply m0_injective A hoff hrow
    rw [hy, mulVec_mulVec, Matrix.mul_nonsing_inv A hd, one_mulVec]

/-- **M0 (column-sum / transposed form)**: `A` is invertible when off-diagonals
are non-positive and column sums are strictly positive. -/
theorem m0_col_isUnit [DecidableEq ι] (A : Matrix ι ι ℝ)
    (hoff : ∀ i j, i ≠ j → A i j ≤ 0) (hcol : ∀ j, 0 < ∑ i, A i j) : IsUnit A := by
  have hoffT : ∀ i j, i ≠ j → Aᵀ i j ≤ 0 := fun i j hij => hoff j i hij.symm
  have hrowT : ∀ i, 0 < ∑ j, Aᵀ i j := fun i => hcol i
  have hT : IsUnit Aᵀ := m0_isUnit Aᵀ hoffT hrowT
  have hdT : IsUnit Aᵀ.det := (Matrix.isUnit_iff_isUnit_det Aᵀ).mp hT
  have hd : IsUnit A.det := by rwa [Matrix.det_transpose] at hdT
  exact (Matrix.isUnit_iff_isUnit_det A).mpr hd

/-- All entries of `A⁻¹` are non-negative under column-sum M0 (`Aᵀ` row-sum M0). -/
theorem m0_col_inv_nonneg [DecidableEq ι] (A : Matrix ι ι ℝ)
    (hoff : ∀ i j, i ≠ j → A i j ≤ 0) (hcol : ∀ j, 0 < ∑ i, A i j) :
    ∀ i j, 0 ≤ A⁻¹ i j := by
  have hoffT : ∀ i j, i ≠ j → Aᵀ i j ≤ 0 := fun i j hij => hoff j i hij.symm
  have hrowT : ∀ i, 0 < ∑ j, Aᵀ i j := fun i => hcol i
  have hinvT : ∀ i j, 0 ≤ (Aᵀ)⁻¹ i j := m0_inv_nonneg Aᵀ hoffT hrowT
  have hd : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp (m0_col_isUnit A hoff hcol)
  have hdT : IsUnit Aᵀ.det := by rw [Matrix.det_transpose]; exact hd
  have heq : (Aᵀ)⁻¹ᵀ = A⁻¹ := by
    have hmul : Aᵀ * (Aᵀ)⁻¹ = 1 := Matrix.mul_nonsing_inv Aᵀ hdT
    have hmulT : (Aᵀ)⁻¹ᵀ * A = 1 := by
      have h1 := congrArg Matrix.transpose hmul
      simpa [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_one] using h1
    calc
      (Aᵀ)⁻¹ᵀ = (Aᵀ)⁻¹ᵀ * 1 := by rw [Matrix.mul_one]
      _ = (Aᵀ)⁻¹ᵀ * (A * A⁻¹) := by rw [Matrix.mul_nonsing_inv A hd]
      _ = ((Aᵀ)⁻¹ᵀ * A) * A⁻¹ := by rw [Matrix.mul_assoc]
      _ = 1 * A⁻¹ := by rw [hmulT]
      _ = A⁻¹ := by rw [Matrix.one_mul]
  intro i j
  rw [← heq, Matrix.transpose_apply]
  exact hinvT j i

/-- **M0 (column-sum / transposed form)**: `A *ᵥ x ≥ 0` implies `x ≥ 0`. -/
theorem m0_col_nonneg [DecidableEq ι] (A : Matrix ι ι ℝ)
    (hoff : ∀ i j, i ≠ j → A i j ≤ 0) (hcol : ∀ j, 0 < ∑ i, A i j)
    (x : ι → ℝ) (hx : ∀ i, 0 ≤ (A *ᵥ x) i) : ∀ i, 0 ≤ x i := by
  have hd : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp (m0_col_isUnit A hoff hcol)
  have hinv : ∀ i j, 0 ≤ A⁻¹ i j := m0_col_inv_nonneg A hoff hcol
  have hrepr : x = A⁻¹ *ᵥ (A *ᵥ x) := by
    rw [mulVec_mulVec, Matrix.nonsing_inv_mul A hd, one_mulVec]
  intro i
  rw [hrepr, mulVec, dotProduct]
  exact Finset.sum_nonneg fun j _ => mul_nonneg (hinv i j) (hx j)

/-- Monotone dependence on the right-hand side under column-sum M0. -/
theorem m0_col_monotone [DecidableEq ι] (A : Matrix ι ι ℝ)
    (hoff : ∀ i j, i ≠ j → A i j ≤ 0) (hcol : ∀ j, 0 < ∑ i, A i j)
    (x y : ι → ℝ) (h : ∀ i, (A *ᵥ x) i ≤ (A *ᵥ y) i) : ∀ i, x i ≤ y i := by
  intro i
  have := m0_col_nonneg A hoff hcol (y - x) (fun k => by
    rw [mulVec_sub, Pi.sub_apply]; linarith [h k]) i
  simp only [Pi.sub_apply] at this
  linarith

/-- Every system `A *ᵥ x = r` has a unique solution under column-sum M0. -/
theorem m0_col_existsUnique [DecidableEq ι] (A : Matrix ι ι ℝ)
    (hoff : ∀ i j, i ≠ j → A i j ≤ 0) (hcol : ∀ j, 0 < ∑ i, A i j)
    (r : ι → ℝ) : ∃! x, A *ᵥ x = r := by
  have hd : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det A).mp (m0_col_isUnit A hoff hcol)
  refine ⟨A⁻¹ *ᵥ r, ?_, fun y hy => ?_⟩
  · show A *ᵥ (A⁻¹ *ᵥ r) = r
    rw [mulVec_mulVec, Matrix.mul_nonsing_inv A hd, one_mulVec]
  · funext i
    have h1 := m0_col_monotone A hoff hcol y (A⁻¹ *ᵥ r) (fun k => by
      rw [hy, mulVec_mulVec, Matrix.mul_nonsing_inv A hd, one_mulVec]) i
    have h2 := m0_col_monotone A hoff hcol (A⁻¹ *ᵥ r) y (fun k => by
      rw [hy, mulVec_mulVec, Matrix.mul_nonsing_inv A hd, one_mulVec]) i
    linarith

end Masala2
