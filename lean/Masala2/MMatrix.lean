import Masala2.Monotonicity
import Masala2.SaltBalance

/-!
# S3: M-matrix Structure and Non-negativity

Formalizes:
1. For the finite-volume transport operator
   `(A c)_i = W^{n+1}_i c_i + τ ∑_j (A_{ij} + D_{ij}) + τ q_i^- c_i`,
   the matrix `A` has:
   - diagonal `W^{n+1}_i + τ (∑_j F_{ij}^+ + ∑_j d_{ij} + q_i^-)` (when `d_{ii} = 0`),
   - off-diagonal `-τ (F_{ji}^+ + d_{ij}) ≤ 0`,
   - strictly positive column sums `∑_i A_{ij} = W^{n+1}_j + τ q_j^- > 0`
     (the symmetric dispersion part cancels in every column sum).
   Applying transposed M0 (`m0_col_isUnit`, `m0_col_inv_nonneg`, `m0_col_nonneg`),
   `c^n ≥ 0` and `s ≥ 0` imply `c^{n+1} ≥ 0`.
2. For the aquitard column in the general link form (`0 ≤ F_k`, `0 ≤ B_k`,
   `F_k - B_k = qL`), the tridiagonal column matrix `colTri n s F B` has
   non-positive off-diagonal entries, strictly positive row sums and strictly
   positive column sums (for `0 < s`), hence is an M-matrix in both senses,
   guaranteeing `0 ≤ c'` whenever `0 ≤ c1`, `0 ≤ c2`, and `0 ≤ c'^n`.
-/

open Finset Matrix

namespace Masala2

section Horizon

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Transport system matrix `A` for the backward-Euler finite-volume step. -/
def transportMatrix (W_new q : ι → ℝ) (F d : ι → ι → ℝ) (τ : ℝ) : Matrix ι ι ℝ :=
  fun i j =>
    (if i = j then
      W_new i + τ * (∑ k, posPart (F i k) + ∑ k, d i k + negPart (q i))
    else 0) - τ * (posPart (F j i) + d i j)

theorem transportMatrix_mulVec (W_new q : ι → ℝ) (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i) (τ : ℝ) (c : ι → ℝ) (i : ι) :
    (transportMatrix W_new q F d τ *ᵥ c) i =
      W_new i * c i + τ * ∑ j, (advFlux F c i j + dispFlux d c i j) +
        τ * negPart (q i) * c i := by
  simp only [mulVec, dotProduct, transportMatrix, sub_mul, ite_mul, zero_mul,
    Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  have hsum : (∑ k, posPart (F i k) + ∑ k, d i k) * c i -
      ∑ j, (posPart (F j i) + d i j) * c j =
      ∑ j, (advFlux F c i j + dispFlux d c i j) := by
    rw [add_mul, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib,
      ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold advFlux dispFlux
    have hFj : posPart (F j i) = negPart (F i j) := by
      rw [hF j i, posPart_neg]
    rw [hFj]
    ring
  have h1 : (W_new i + τ * (∑ k, posPart (F i k) + ∑ k, d i k + negPart (q i))) * c i -
      ∑ j, τ * (posPart (F j i) + d i j) * c j =
      W_new i * c i + τ * ((∑ k, posPart (F i k) + ∑ k, d i k) * c i -
        ∑ j, (posPart (F j i) + d i j) * c j) + τ * negPart (q i) * c i := by
    have hmul : ∑ j, τ * (posPart (F j i) + d i j) * c j =
        τ * ∑ j, (posPart (F j i) + d i j) * c j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hmul]
    ring
  rw [h1, hsum]

/-- Diagonal entry of `transportMatrix` when `d i i = 0` and `F i j = -F j i`. -/
theorem transportMatrix_diag (W_new q : ι → ℝ) (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i) (hd0 : ∀ i, d i i = 0) (τ : ℝ) (i : ι) :
    transportMatrix W_new q F d τ i i =
      W_new i + τ * (∑ k, posPart (F i k) + ∑ k, d i k + negPart (q i)) := by
  have hFii : F i i = 0 := by linarith [hF i i]
  have hposii : posPart (F i i) = 0 := by simp [posPart, hFii]
  simp [transportMatrix, hposii, hd0 i]

/-- Off-diagonal entries of `transportMatrix` equal `-τ (F_{ji}^+ + d_{ij}) ≤ 0`. -/
theorem transportMatrix_off (W_new q : ι → ℝ) (F d : ι → ι → ℝ)
    (hd_nonneg : ∀ i j, 0 ≤ d i j) (τ : ℝ) (hτ : 0 ≤ τ) :
    ∀ i j, i ≠ j → transportMatrix W_new q F d τ i j ≤ 0 := by
  intro i j hij
  simp only [transportMatrix, ite_eq_right hij, zero_sub]
  have h1 : 0 ≤ posPart (F j i) + d i j := add_nonneg (posPart_nonneg _) (hd_nonneg i j)
  linarith [mul_nonneg hτ h1]

/-- Column sums of `transportMatrix` equal `W^{n+1}_j + τ q_j^-`
(dispersion contributions cancel by symmetry). -/
theorem transportMatrix_colSum (W_new q : ι → ℝ) (F d : ι → ι → ℝ)
    (hd_symm : ∀ i j, d i j = d j i) (τ : ℝ) (j : ι) :
    ∑ i, transportMatrix W_new q F d τ i j = W_new j + τ * negPart (q j) := by
  simp only [transportMatrix, Finset.sum_sub_distrib, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true]
  have hmul : ∑ i, τ * (posPart (F j i) + d i j) =
      τ * (∑ i, posPart (F j i) + ∑ i, d j i) := by
    rw [← Finset.mul_sum, Finset.sum_add_distrib]
    congr 1
    congr 1
    refine Finset.sum_congr rfl fun i _ => hd_symm i j
  rw [hmul]
  ring

theorem transportMatrix_colPos (W_new q : ι → ℝ) (F d : ι → ι → ℝ)
    (hd_symm : ∀ i j, d i j = d j i) (τ : ℝ) (hτ : 0 ≤ τ)
    (hW : ∀ j, 0 < W_new j) :
    ∀ j, 0 < ∑ i, transportMatrix W_new q F d τ i j := by
  intro j
  rw [transportMatrix_colSum W_new q F d hd_symm τ j]
  have hq : 0 ≤ τ * negPart (q j) := mul_nonneg hτ (negPart_nonneg (q j))
  linarith [hW j]

/-- **S3 (M-matrix properties and non-negativity)**:
For `W^{n+1} > 0`, `τ ≥ 0`, `d ≥ 0` symmetric, `F` antisymmetric:
1. Off-diagonal entries of `A` are `≤ 0`;
2. Column sums of `A` are `W^{n+1}_j + τ q_j^- > 0`;
3. `A` is invertible, `A⁻¹ ≥ 0`, and every system has a unique solution;
4. If `A *ᵥ c_new = fun i => W_old i * c_old i + τ * s_in i` with `W_old ≥ 0`,
   `c_old ≥ 0`, `s_in ≥ 0`, then `c_new ≥ 0`. -/
theorem s3_mmatrix (W_new q : ι → ℝ) (F d : ι → ι → ℝ)
    (hd_symm : ∀ i j, d i j = d j i) (hd_nonneg : ∀ i j, 0 ≤ d i j)
    (τ : ℝ) (hτ : 0 ≤ τ) (hW : ∀ j, 0 < W_new j) :
    let A := transportMatrix W_new q F d τ
    (∀ i j, i ≠ j → A i j ≤ 0) ∧
    (∀ j, 0 < ∑ i, A i j) ∧
    IsUnit A ∧
    (∀ i j, 0 ≤ A⁻¹ i j) ∧
    (∀ r, ∃! x, A *ᵥ x = r) := by
  intro A
  have hoff := transportMatrix_off W_new q F d hd_nonneg τ hτ
  have hcol := transportMatrix_colPos W_new q F d hd_symm τ hτ hW
  exact ⟨hoff, hcol, m0_col_isUnit A hoff hcol, m0_col_inv_nonneg A hoff hcol,
    m0_col_existsUnique A hoff hcol⟩

theorem s3_nonneg (W_old W_new q c_old c_new s_in : ι → ℝ) (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i)
    (hd_symm : ∀ i j, d i j = d j i) (hd_nonneg : ∀ i j, 0 ≤ d i j)
    (τ : ℝ) (hτ : 0 ≤ τ) (hW_old : ∀ i, 0 ≤ W_old i) (hW_new : ∀ i, 0 < W_new i)
    (hc_old : ∀ i, 0 ≤ c_old i) (hs_in : ∀ i, 0 ≤ s_in i)
    (heq : ∀ i, W_new i * c_new i - W_old i * c_old i +
      τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) +
      τ * negPart (q i) * c_new i = τ * s_in i) :
    ∀ i, 0 ≤ c_new i := by
  let A := transportMatrix W_new q F d τ
  have hoff := transportMatrix_off W_new q F d hd_nonneg τ hτ
  have hcol := transportMatrix_colPos W_new q F d hd_symm τ hτ hW_new
  refine m0_col_nonneg A hoff hcol c_new fun i => ?_
  rw [transportMatrix_mulVec W_new q F d hF τ c_new i]
  have hi : W_new i * c_new i + τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) +
      τ * negPart (q i) * c_new i = W_old i * c_old i + τ * s_in i := by
    linarith [heq i]
  rw [hi]
  exact add_nonneg (mul_nonneg (hW_old i) (hc_old i)) (mul_nonneg hτ (hs_in i))

end Horizon

section AquitardColumn

/-- First and last unit vectors on `Fin (n + 1)`. -/
def e1 (n : ℕ) : Fin (n + 1) → ℝ := Pi.single 0 1
def eM (n : ℕ) : Fin (n + 1) → ℝ := Pi.single (Fin.last n) 1

theorem e1_apply (n : ℕ) (i : Fin (n + 1)) : e1 n i = if (i : ℕ) = 0 then 1 else 0 := by
  simp only [e1, Pi.single_apply, Fin.ext_iff, Fin.val_zero]

theorem eM_apply (n : ℕ) (i : Fin (n + 1)) : eM n i = if (i : ℕ) = n then 1 else 0 := by
  simp only [eM, Pi.single_apply, Fin.ext_iff, Fin.val_last]

/-- General tridiagonal aquitard column matrix for `M = n + 1 ≥ 1` sublayers,
parametrized by interface coefficients `F, B : Fin (n + 2) → ℝ` with
`J_k = F_k c_up - B_k c_down`. -/
def colTri (n : ℕ) (s : ℝ) (F B : Fin (n + 2) → ℝ) :
    Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ :=
  fun i j =>
    if (i : ℕ) = j then s + F i.succ + B i.castSucc
    else if (j : ℕ) + 1 = i then -F i.castSucc
    else if (i : ℕ) + 1 = j then -B i.succ
    else 0

theorem sum_fin_ite_val (n k : ℕ) (a : ℝ) :
    ∑ j : Fin (n + 1), (if (j : ℕ) = k then a else 0) = if k < n + 1 then a else 0 := by
  split_ifs with h
  · rw [Finset.sum_eq_single ⟨k, h⟩]
    · simp
    · intro b _ hb
      rw [ite_eq_right]
      intro hc; exact hb (Fin.ext hc)
    · intro hn; exact absurd (Finset.mem_univ _) hn
  · apply Finset.sum_eq_zero
    intro j _
    rw [ite_eq_right]
    have := j.isLt; omega

theorem sum_fin_ite_succ (n k : ℕ) (a : ℝ) (hk : k ≤ n) :
    ∑ j : Fin (n + 1), (if (j : ℕ) + 1 = k then a else 0) = if 0 < k then a else 0 := by
  have h : ∀ j : Fin (n + 1),
      (if (j : ℕ) + 1 = k then a else 0) = if (0 < k ∧ (j : ℕ) = k - 1) then a else 0 := by
    intro j
    by_cases h : (j : ℕ) + 1 = k
    · rw [ite_eq_left h, ite_eq_left (by omega)]
    · rw [ite_eq_right h, ite_eq_right (by omega)]
  rw [Finset.sum_congr rfl fun j _ => h j]
  by_cases hk0 : 0 < k
  · simp only [hk0, true_and]
    rw [sum_fin_ite_val]
    simp [show k - 1 < n + 1 by omega]
  · simp [hk0]

/-- Off-diagonal entries of `colTri` are `≤ 0` whenever `0 ≤ F` and `0 ≤ B`. -/
theorem colTri_off (n : ℕ) (s : ℝ) (F B : Fin (n + 2) → ℝ)
    (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k) :
    ∀ i j, i ≠ j → colTri n s F B i j ≤ 0 := by
  intro i j hij
  unfold colTri
  rw [ite_eq_right (fun h => hij (Fin.ext h))]
  split_ifs
  · linarith [hF i.castSucc]
  · linarith [hB i.succ]
  · exact le_refl 0

/-- Row sums of `colTri` under the relation `F_k - B_k = qL`:
`∑_j colTri_{ij} = s + (if i = 0 then F_0 else 0) + (if i = n then B_{n+1} else 0)`. -/
theorem colTri_row (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hdiff : ∀ k, F k - B k = qL) (i : Fin (n + 1)) :
    ∑ j, colTri n s F B i j =
      s + (if (i : ℕ) = 0 then F 0 else 0) +
        (if (i : ℕ) = n then B (Fin.last (n + 1)) else 0) := by
  have hi := i.isLt
  have hdec : ∀ j : Fin (n + 1), colTri n s F B i j =
      (if (j : ℕ) = i then s + F i.succ + B i.castSucc else 0) +
        (if (j : ℕ) + 1 = i then -F i.castSucc else 0) +
        (if (j : ℕ) = i + 1 then -B i.succ else 0) := by
    intro j
    unfold colTri
    split_ifs <;> first | (exfalso; omega) | ring1
  rw [Finset.sum_congr rfl fun j _ => hdec j, Finset.sum_add_distrib, Finset.sum_add_distrib,
    sum_fin_ite_val, sum_fin_ite_succ n i _ (by omega), sum_fin_ite_val, ite_eq_left hi]
  have h_succ : F i.succ - B i.succ = qL := hdiff i.succ
  have h_cast : F i.castSucc - B i.castSucc = qL := hdiff i.castSucc
  have h_0 : F 0 - B 0 = qL := hdiff 0
  have h_last : F (Fin.last (n + 1)) - B (Fin.last (n + 1)) = qL := hdiff (Fin.last (n + 1))
  by_cases hi0 : (i : ℕ) = 0 <;> by_cases hin : (i : ℕ) = n
  · have hc : i.castSucc = 0 := Fin.ext (by simp [hi0])
    have hs : i.succ = Fin.last (n + 1) := Fin.ext (by simp [hin])
    have a1 : ¬ (0 < (i : ℕ)) := by omega
    have a2 : ¬ ((i : ℕ) + 1 < n + 1) := by omega
    rw [ite_eq_right a1, ite_eq_right a2, ite_eq_left hi0, ite_eq_left hin, hc, hs]
    linarith
  · have hc : i.castSucc = 0 := Fin.ext (by simp [hi0])
    have a1 : ¬ (0 < (i : ℕ)) := by omega
    have a2 : (i : ℕ) + 1 < n + 1 := by omega
    rw [ite_eq_right a1, ite_eq_left a2, ite_eq_left hi0, ite_eq_right hin, hc]
    linarith
  · have hs : i.succ = Fin.last (n + 1) := Fin.ext (by simp [hin])
    have a1 : 0 < (i : ℕ) := by omega
    have a2 : ¬ ((i : ℕ) + 1 < n + 1) := by omega
    rw [ite_eq_left a1, ite_eq_right a2, ite_eq_right hi0, ite_eq_left hin, hs]
    rw [hs] at h_succ
    linarith
  · have a1 : 0 < (i : ℕ) := by omega
    have a2 : (i : ℕ) + 1 < n + 1 := by omega
    rw [ite_eq_left a1, ite_eq_left a2, ite_eq_right hi0, ite_eq_right hin]
    linarith

theorem colTri_mulVec_one (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hdiff : ∀ k, F k - B k = qL) (i : Fin (n + 1)) :
    (colTri n s F B *ᵥ fun _ => (1 : ℝ)) i =
      s + F 0 * e1 n i + B (Fin.last (n + 1)) * eM n i := by
  simp only [mulVec, dotProduct, mul_one]
  rw [colTri_row n s qL F B hdiff i, e1_apply, eM_apply]
  split_ifs <;> ring

theorem colTri_rowpos (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL) :
    ∀ i, 0 < ∑ j, colTri n s F B i j := by
  intro i
  rw [colTri_row n s qL F B hdiff i]
  split_ifs <;> linarith [hF 0, hB (Fin.last (n + 1))]

/-- Column sums of `colTri`:
`∑_i colTri_{ij} = s + (if j = 0 then B_0 else 0) + (if j = n then F_{n+1} else 0)`. -/
theorem colTri_col (n : ℕ) (s : ℝ) (F B : Fin (n + 2) → ℝ) (j : Fin (n + 1)) :
    ∑ i, colTri n s F B i j =
      s + (if (j : ℕ) = 0 then B 0 else 0) +
        (if (j : ℕ) = n then F (Fin.last (n + 1)) else 0) := by
  have hj := j.isLt
  have hdec : ∀ i : Fin (n + 1), colTri n s F B i j =
      (if (i : ℕ) = j then s + F j.succ + B j.castSucc else 0) +
        (if (i : ℕ) = j + 1 then -F j.succ else 0) +
        (if (i : ℕ) + 1 = j then -B j.castSucc else 0) := by
    intro i
    have hfin0 : (i : ℕ) = j → i = j := fun h => Fin.ext h
    have hfin1 : (j : ℕ) + 1 = i → i.castSucc = j.succ := fun h =>
      Fin.ext (by simp only [Fin.val_castSucc, Fin.val_succ]; omega)
    have hfin2 : (i : ℕ) + 1 = j → i.succ = j.castSucc := fun h =>
      Fin.ext (by simp only [Fin.val_castSucc, Fin.val_succ]; omega)
    unfold colTri
    split_ifs <;>
      first
        | (exfalso; omega)
        | ring1
        | (rw [hfin0 ‹_›]; ring1)
        | (rw [hfin1 ‹_›]; ring1)
        | (rw [hfin2 ‹_›]; ring1)
  rw [Finset.sum_congr rfl fun i _ => hdec i, Finset.sum_add_distrib, Finset.sum_add_distrib,
    sum_fin_ite_val, sum_fin_ite_val, sum_fin_ite_succ n j _ (by omega), ite_eq_left hj]
  by_cases hj0 : (j : ℕ) = 0 <;> by_cases hjn : (j : ℕ) = n
  · have hc : j.castSucc = 0 := Fin.ext (by simp [hj0])
    have hs : j.succ = Fin.last (n + 1) := Fin.ext (by simp [hjn])
    have a1 : ¬ ((j : ℕ) + 1 < n + 1) := by omega
    have a2 : ¬ (0 < (j : ℕ)) := by omega
    rw [ite_eq_right a1, ite_eq_right a2, ite_eq_left hj0, ite_eq_left hjn, hc, hs]
    ring
  · have hc : j.castSucc = 0 := Fin.ext (by simp [hj0])
    have a1 : (j : ℕ) + 1 < n + 1 := by omega
    have a2 : ¬ (0 < (j : ℕ)) := by omega
    rw [ite_eq_left a1, ite_eq_right a2, ite_eq_left hj0, ite_eq_right hjn, hc]
    ring
  · have hs : j.succ = Fin.last (n + 1) := Fin.ext (by simp [hjn])
    have a1 : ¬ ((j : ℕ) + 1 < n + 1) := by omega
    have a2 : 0 < (j : ℕ) := by omega
    rw [ite_eq_right a1, ite_eq_left a2, ite_eq_right hj0, ite_eq_left hjn, hs]
    ring
  · have a1 : (j : ℕ) + 1 < n + 1 := by omega
    have a2 : 0 < (j : ℕ) := by omega
    rw [ite_eq_left a1, ite_eq_left a2, ite_eq_right hj0, ite_eq_right hjn]
    ring

theorem colTri_colpos (n : ℕ) (s : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k) :
    ∀ j, 0 < ∑ i, colTri n s F B i j := by
  intro j
  rw [colTri_col n s F B j]
  split_ifs <;> linarith [hB 0, hF (Fin.last (n + 1))]

/-- **S3 for the aquitard column (general link form `F, B ≥ 0`, `F - B = qL`)**:
`colTri` is an M-matrix (both row-wise and column-wise), hence invertible with
non-negative inverse, and `0 ≤ c1`, `0 ≤ c2`, `0 ≤ c0` imply `0 ≤ u`. -/
theorem col_s3_mmatrix (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL) :
    let T := colTri n s F B
    (∀ i j, i ≠ j → T i j ≤ 0) ∧
    (∀ i, 0 < ∑ j, T i j) ∧
    (∀ j, 0 < ∑ i, T i j) ∧
    IsUnit T ∧
    (∀ i j, 0 ≤ T⁻¹ i j) ∧
    (∀ r, ∃! x, T *ᵥ x = r) := by
  intro T
  have hoff := colTri_off n s F B hF hB
  have hrow := colTri_rowpos n s qL F B hs hF hB hdiff
  have hcol := colTri_colpos n s F B hs hF hB
  exact ⟨hoff, hrow, hcol, m0_isUnit T hoff hrow, m0_inv_nonneg T hoff hrow,
    m0_existsUnique T hoff hrow⟩

theorem col_s3_nonneg (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 : ℝ)
    (hc1 : 0 ≤ c1) (hc2 : 0 ≤ c2) (hc0 : ∀ k, 0 ≤ c0 k)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n) :
    ∀ k, 0 ≤ u k := by
  have hoff := colTri_off n s F B hF hB
  have hrow := colTri_rowpos n s qL F B hs hF hB hdiff
  refine m0_nonneg (colTri n s F B) hoff hrow u fun i => ?_
  rw [hu]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, e1_apply, eM_apply]
  have h1 : 0 ≤ s * c0 i := mul_nonneg hs.le (hc0 i)
  have h2 : 0 ≤ F 0 * c1 * (if (i : ℕ) = 0 then 1 else 0) := by
    split_ifs <;> [exact mul_nonneg (mul_nonneg (hF 0) hc1) zero_le_one; simp]
  have h3 : 0 ≤ B (Fin.last (n + 1)) * c2 * (if (i : ℕ) = n then 1 else 0) := by
    split_ifs <;>
      [exact mul_nonneg (mul_nonneg (hB (Fin.last (n + 1))) hc2) zero_le_one; simp]
  linarith

end AquitardColumn

end Masala2
