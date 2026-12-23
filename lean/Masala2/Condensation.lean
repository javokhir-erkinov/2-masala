import Masala2.MaxPrinciple

/-!
# S5: Aquitard Condensation and Coupled Two-Aquifer S3/S4 Bounds

Formalizes:
1. General `M = n + 1 ≥ 1` aquitard condensation in the general link form
   (`0 ≤ F_k`, `0 ≤ B_k`, `F_k - B_k = qL`):
   - Existence, uniqueness, non-negativity of `α`, `β`, and weight `1 - α - β ≥ 0`.
   - Decomposition `u = c1 • α + c2 • β + g` and remainder bounds.
   - `2 × 2` condensation matrix `colLam` with non-positive off-diagonal entries,
     non-negative **column sums** (`s * ∑ α_k ≥ 0`, `s * ∑ β_k ≥ 0`), and
     exact row-sum formulas (`qL + B_0 (1 - α_0 - β_0)` and `-qL + F_M (1 - α_n - β_n)`).
2. Explicit specializations for `M = 1` (`n = 0`) and `M = 2` (`n = 1`),
   followed by the general `M = n + 1` theorem.
3. Coupled two-aquifer + condensed aquitard system (`ι ⊕ ι`):
   - **Coupled S3**: M-matrix properties and non-negativity for `(c1, c2, c')`.
   - **Coupled S4**: Maximum principle (without evaporation) for `(c1, c2, c')`.
-/

open Finset Matrix

namespace Masala2

section Condensation

/-- Condensed `2 × 2` aquitard exchange matrix `Λ`. -/
def colLam (n : ℕ) (F B : Fin (n + 2) → ℝ) (α β : Fin (n + 1) → ℝ) :
    Matrix (Fin 2) (Fin 2) ℝ :=
  !![F 0 - B 0 * α 0, -B 0 * β 0;
     -F (Fin.last (n + 1)) * α (Fin.last n),
       B (Fin.last (n + 1)) - F (Fin.last (n + 1)) * β (Fin.last n)]

/-- `α`, `β`, and `g` exist and are unique when `0 < s`, `0 ≤ F`, `0 ≤ B`, `F - B = qL`. -/
theorem col_exists_alpha_beta (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL) :
    (∃! α : Fin (n + 1) → ℝ, colTri n s F B *ᵥ α = F 0 • e1 n) ∧
      (∃! β : Fin (n + 1) → ℝ, colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n) :=
  ⟨m0_existsUnique _ (colTri_off n s F B hF hB) (colTri_rowpos n s qL F B hs hF hB hdiff) _,
    m0_existsUnique _ (colTri_off n s F B hF hB) (colTri_rowpos n s qL F B hs hF hB hdiff) _⟩

/-- Remainder `g = u - c1 • α - c2 • β`. -/
def colRemainder (n : ℕ) (α β u : Fin (n + 1) → ℝ) (c1 c2 : ℝ) : Fin (n + 1) → ℝ :=
  fun k => u k - c1 * α k - c2 * β k

/-- Weight `w = 1 - α - β`. -/
def colWeight (n : ℕ) (α β : Fin (n + 1) → ℝ) : Fin (n + 1) → ℝ :=
  fun k => 1 - α k - β k

theorem col_decomposition (n : ℕ) (s : ℝ) (F B : Fin (n + 2) → ℝ)
    (α β : Fin (n + 1) → ℝ)
    (hα : colTri n s F B *ᵥ α = F 0 • e1 n)
    (hβ : colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 : ℝ)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n) :
    u = c1 • α + c2 • β + colRemainder n α β u c1 c2 ∧
      colTri n s F B *ᵥ colRemainder n α β u c1 c2 = s • c0 := by
  have hgdef : colRemainder n α β u c1 c2 = u - c1 • α - c2 • β := by
    ext k
    simp [colRemainder, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  constructor
  · ext k
    simp [colRemainder, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  · rw [hgdef, mulVec_sub, mulVec_sub, mulVec_smul, mulVec_smul, hu, hα, hβ]
    ext k
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring

theorem col_weight_identity (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hdiff : ∀ k, F k - B k = qL)
    (α β : Fin (n + 1) → ℝ)
    (hα : colTri n s F B *ᵥ α = F 0 • e1 n)
    (hβ : colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n) :
    colTri n s F B *ᵥ colWeight n α β = s • (fun _ => (1 : ℝ)) := by
  have hones : colTri n s F B *ᵥ (fun _ => (1 : ℝ)) =
      s • (fun _ => (1 : ℝ)) + F 0 • e1 n + B (Fin.last (n + 1)) • eM n := by
    ext i
    rw [colTri_mulVec_one n s qL F B hdiff i]
    simp [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  have hwdef : colWeight n α β = (fun _ => (1 : ℝ)) - α - β := by
    ext k; simp [colWeight, Pi.sub_apply]
  rw [hwdef, mulVec_sub, mulVec_sub, hones, hα, hβ]
  ext i
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

theorem col_weights_nonneg (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (α β : Fin (n + 1) → ℝ)
    (hα : colTri n s F B *ᵥ α = F 0 • e1 n)
    (hβ : colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n) :
    (∀ k, 0 ≤ α k) ∧ (∀ k, 0 ≤ β k) ∧ (∀ k, 0 ≤ colWeight n α β k) := by
  have hoff := colTri_off n s F B hF hB
  have hrow := colTri_rowpos n s qL F B hs hF hB hdiff
  have ha : ∀ k, 0 ≤ α k := m0_nonneg _ hoff hrow α fun i => by
    rw [hα, Pi.smul_apply, smul_eq_mul, e1_apply]
    split_ifs <;> [exact mul_nonneg (hF 0) zero_le_one; exact mul_nonneg (hF 0) (le_refl 0)]
  have hb : ∀ k, 0 ≤ β k := m0_nonneg _ hoff hrow β fun i => by
    rw [hβ, Pi.smul_apply, smul_eq_mul, eM_apply]
    split_ifs <;> [exact mul_nonneg (hB (Fin.last (n + 1))) zero_le_one;
      exact mul_nonneg (hB (Fin.last (n + 1))) (le_refl 0)]
  have hw : ∀ k, 0 ≤ colWeight n α β k := m0_nonneg _ hoff hrow (colWeight n α β) fun i => by
    rw [col_weight_identity n s qL F B hdiff α β hα hβ]
    simp only [Pi.smul_apply, smul_eq_mul, mul_one]
    exact hs.le
  exact ⟨ha, hb, hw⟩

theorem col_remainder_lower (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (α β : Fin (n + 1) → ℝ)
    (hα : colTri n s F B *ᵥ α = F 0 • e1 n)
    (hβ : colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 m : ℝ)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n)
    (hm : ∀ k, m ≤ c0 k) :
    ∀ k, m * colWeight n α β k ≤ colRemainder n α β u c1 c2 k := by
  let T := colTri n s F B
  let g := colRemainder n α β u c1 c2
  let w := colWeight n α β
  have hg := (col_decomposition n s F B α β hα hβ u c0 c1 c2 hu).2
  have hw := col_weight_identity n s qL F B hdiff α β hα hβ
  have hsys : T *ᵥ (g - m • w) = fun i => s * (c0 i - m) := by
    rw [mulVec_sub, hg, mulVec_smul, hw]
    ext i
    simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hoff := colTri_off n s F B hF hB
  have hrow := colTri_rowpos n s qL F B hs hF hB hdiff
  have hnonneg := m0_nonneg T hoff hrow (g - m • w) fun i => by
    rw [hsys]
    exact mul_nonneg hs.le (sub_nonneg.mpr (hm i))
  intro k
  have hk : 0 ≤ g k - m * w k := by
    simpa [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, g, w] using hnonneg k
  exact sub_nonneg.mp hk

theorem col_remainder_upper (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (α β : Fin (n + 1) → ℝ)
    (hα : colTri n s F B *ᵥ α = F 0 • e1 n)
    (hβ : colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 M : ℝ)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n)
    (hM : ∀ k, c0 k ≤ M) :
    ∀ k, colRemainder n α β u c1 c2 k ≤ M * colWeight n α β k := by
  let T := colTri n s F B
  let g := colRemainder n α β u c1 c2
  let w := colWeight n α β
  have hg := (col_decomposition n s F B α β hα hβ u c0 c1 c2 hu).2
  have hw := col_weight_identity n s qL F B hdiff α β hα hβ
  have hsys : T *ᵥ (M • w - g) = fun i => s * (M - c0 i) := by
    rw [mulVec_sub, mulVec_smul, hw, hg]
    ext i
    simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hoff := colTri_off n s F B hF hB
  have hrow := colTri_rowpos n s qL F B hs hF hB hdiff
  have hnonneg := m0_nonneg T hoff hrow (M • w - g) fun i => by
    rw [hsys]
    exact mul_nonneg hs.le (sub_nonneg.mpr (hM i))
  intro k
  have hk : 0 ≤ M * w k - g k := by
    simpa [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, g, w] using hnonneg k
  exact sub_nonneg.mp hk

/-- Sum of `T *ᵥ x` over all rows equals `∑ j, (∑ i, T i j) * x j`. -/
theorem sum_mulVec_eq_sum_colSum {κ : Type*} [Fintype κ] (T : Matrix κ κ ℝ) (x : κ → ℝ) :
    ∑ i, (T *ᵥ x) i = ∑ j, (∑ i, T i j) * x j := by
  simp only [mulVec, dotProduct]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_mul]

/-- **S5 (General `M = n + 1 ≥ 1`)**:
Properties of the `2 × 2` condensed aquitard matrix `colLam` in the general link form
(`0 ≤ F_k`, `0 ≤ B_k`, `F_k - B_k = qL`):
1. Off-diagonal entries are non-positive: `colLam i j ≤ 0` for `i ≠ j`.
2. Column sums equal `s * ∑ α_k ≥ 0` and `s * ∑ β_k ≥ 0`.
3. Row sums equal `qL + B_0 (1 - α_0 - β_0)` and `-qL + F_M (1 - α_n - β_n)`. -/
theorem s5_condensation_general (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (α β : Fin (n + 1) → ℝ)
    (hα : colTri n s F B *ᵥ α = F 0 • e1 n)
    (hβ : colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n) :
    (∀ i j, i ≠ j → colLam n F B α β i j ≤ 0) ∧
    (∑ i, colLam n F B α β i 0 = s * ∑ k, α k) ∧
    (∑ i, colLam n F B α β i 1 = s * ∑ k, β k) ∧
    (∀ j, 0 ≤ ∑ i, colLam n F B α β i j) ∧
    (∑ j, colLam n F B α β 0 j = qL + B 0 * colWeight n α β 0) ∧
    (∑ j, colLam n F B α β 1 j =
      -qL + F (Fin.last (n + 1)) * colWeight n α β (Fin.last n)) := by
  rcases col_weights_nonneg n s qL F B hs hF hB hdiff α β hα hβ with ⟨hα0, hβ0, _⟩
  have e01 : colLam n F B α β 0 1 = -B 0 * β 0 := rfl
  have e10 : colLam n F B α β 1 0 = -F (Fin.last (n + 1)) * α (Fin.last n) := rfl
  have hoff : ∀ i j, i ≠ j → colLam n F B α β i j ≤ 0 := by
    simp only [Fin.forall_fin_two]
    have h01 := mul_nonneg (hB 0) (hβ0 0)
    have h10 := mul_nonneg (hF (Fin.last (n + 1))) (hα0 (Fin.last n))
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> intro h
    · exact absurd rfl h
    · rw [e01]; linarith
    · rw [e10]; linarith
    · exact absurd rfl h
  have hcol0_id : ∑ i, (colTri n s F B *ᵥ α) i =
      s * ∑ k, α k + B 0 * α 0 + F (Fin.last (n + 1)) * α (Fin.last n) := by
    rw [sum_mulVec_eq_sum_colSum]
    have hsum : ∑ j : Fin (n + 1), (∑ i, colTri n s F B i j) * α j =
        ∑ j : Fin (n + 1), (s * α j + (if (j : ℕ) = 0 then B 0 * α 0 else 0) +
          (if (j : ℕ) = n then F (Fin.last (n + 1)) * α (Fin.last n) else 0)) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [colTri_col n s F B j]
      by_cases hj0 : (j : ℕ) = 0 <;> by_cases hjn : (j : ℕ) = n
      · have hj0' : j = 0 := Fin.ext hj0
        have hjn' : j = Fin.last n := Fin.ext hjn
        rw [ite_eq_left hj0, ite_eq_left hjn, ite_eq_left hj0, ite_eq_left hjn, ← hj0', ← hjn']
        ring
      · have hj0' : j = 0 := Fin.ext hj0
        rw [ite_eq_left hj0, ite_eq_right hjn, ite_eq_left hj0, ite_eq_right hjn, ← hj0']
        ring
      · have hjn' : j = Fin.last n := Fin.ext hjn
        rw [ite_eq_right hj0, ite_eq_left hjn, ite_eq_right hj0, ite_eq_left hjn, ← hjn']
        ring
      · rw [ite_eq_right hj0, ite_eq_right hjn, ite_eq_right hj0, ite_eq_right hjn]
        ring
    rw [hsum, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      sum_fin_ite_val, sum_fin_ite_val]
    simp
  have hcol0_rhs : ∑ i, (colTri n s F B *ᵥ α) i = F 0 := by
    rw [hα]
    simp only [Pi.smul_apply, smul_eq_mul, e1_apply, mul_ite, mul_one, mul_zero]
    rw [sum_fin_ite_val]
    simp
  have hcol0 : ∑ i, colLam n F B α β i 0 = s * ∑ k, α k := by
    simp only [colLam, Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    linarith [hcol0_id, hcol0_rhs]
  have hcol1_id : ∑ i, (colTri n s F B *ᵥ β) i =
      s * ∑ k, β k + B 0 * β 0 + F (Fin.last (n + 1)) * β (Fin.last n) := by
    rw [sum_mulVec_eq_sum_colSum]
    have hsum : ∑ j : Fin (n + 1), (∑ i, colTri n s F B i j) * β j =
        ∑ j : Fin (n + 1), (s * β j + (if (j : ℕ) = 0 then B 0 * β 0 else 0) +
          (if (j : ℕ) = n then F (Fin.last (n + 1)) * β (Fin.last n) else 0)) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [colTri_col n s F B j]
      by_cases hj0 : (j : ℕ) = 0 <;> by_cases hjn : (j : ℕ) = n
      · have hj0' : j = 0 := Fin.ext hj0
        have hjn' : j = Fin.last n := Fin.ext hjn
        rw [ite_eq_left hj0, ite_eq_left hjn, ite_eq_left hj0, ite_eq_left hjn, ← hj0', ← hjn']
        ring
      · have hj0' : j = 0 := Fin.ext hj0
        rw [ite_eq_left hj0, ite_eq_right hjn, ite_eq_left hj0, ite_eq_right hjn, ← hj0']
        ring
      · have hjn' : j = Fin.last n := Fin.ext hjn
        rw [ite_eq_right hj0, ite_eq_left hjn, ite_eq_right hj0, ite_eq_left hjn, ← hjn']
        ring
      · rw [ite_eq_right hj0, ite_eq_right hjn, ite_eq_right hj0, ite_eq_right hjn]
        ring
    rw [hsum, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      sum_fin_ite_val, sum_fin_ite_val]
    simp
  have hcol1_rhs : ∑ i, (colTri n s F B *ᵥ β) i = B (Fin.last (n + 1)) := by
    rw [hβ]
    simp only [Pi.smul_apply, smul_eq_mul, eM_apply, mul_ite, mul_one, mul_zero]
    rw [sum_fin_ite_val]
    simp
  have hcol1 : ∑ i, colLam n F B α β i 1 = s * ∑ k, β k := by
    simp only [colLam, Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    linarith [hcol1_id, hcol1_rhs]
  have hcol_nonneg : ∀ j, 0 ≤ ∑ i, colLam n F B α β i j := by
    rw [Fin.forall_fin_two]
    refine ⟨?_, ?_⟩
    · rw [hcol0]
      exact mul_nonneg hs.le (Finset.sum_nonneg fun k _ => hα0 k)
    · rw [hcol1]
      exact mul_nonneg hs.le (Finset.sum_nonneg fun k _ => hβ0 k)
  have hrow0 : ∑ j, colLam n F B α β 0 j = qL + B 0 * colWeight n α β 0 := by
    simp only [colLam, colWeight, Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    have := hdiff 0
    linarith
  have hrow1 : ∑ j, colLam n F B α β 1 j =
      -qL + F (Fin.last (n + 1)) * colWeight n α β (Fin.last n) := by
    simp only [colLam, colWeight, Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    have := hdiff (Fin.last (n + 1))
    linarith
  exact ⟨hoff, hcol0, hcol1, hcol_nonneg, hrow0, hrow1⟩

/-- Explicit `M = 1` (`n = 0`) tridiagonal matrix and closed-form condensation block. -/
theorem s5_condensation_M1 (s qL : ℝ) (F B : Fin 2 → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL) :
    let α : Fin 1 → ℝ := fun _ => F 0 / (s + F 1 + B 0)
    let β : Fin 1 → ℝ := fun _ => B 1 / (s + F 1 + B 0)
    colTri 0 s F B = !![s + F 1 + B 0] ∧
    colTri 0 s F B *ᵥ α = F 0 • e1 0 ∧
    colTri 0 s F B *ᵥ β = B (Fin.last 1) • eM 0 ∧
    (∀ i j, i ≠ j → colLam 0 F B α β i j ≤ 0) ∧
    (∑ i, colLam 0 F B α β i 0 = s * α 0) ∧
    (∑ i, colLam 0 F B α β i 1 = s * β 0) ∧
    (∀ j, 0 ≤ ∑ i, colLam 0 F B α β i j) := by
  intro α β
  have hden : 0 < s + F 1 + B 0 := by linarith [hF 1, hB 0]
  have htri : colTri 0 s F B = !![s + F 1 + B 0] := by
    ext i j
    fin_cases i; fin_cases j
    simp [colTri]
  have hne : s + F 1 + B 0 ≠ 0 := hden.ne'
  have hT00 : colTri 0 s F B 0 0 = s + F 1 + B 0 := by simp [colTri]
  have he1 : e1 0 0 = 1 := by rw [e1_apply]; simp
  have heM : eM 0 0 = 1 := by rw [eM_apply]; simp
  have hα : colTri 0 s F B *ᵥ α = F 0 • e1 0 := by
    ext i
    rw [Fin.fin_one_eq_zero i]
    show (∑ j : Fin 1, colTri 0 s F B 0 j * α j) = F 0 * e1 0 0
    rw [Fin.sum_univ_one, hT00, he1]
    show (s + F 1 + B 0) * (F 0 / (s + F 1 + B 0)) = F 0 * 1
    rw [mul_one, mul_div_assoc', mul_comm, mul_div_assoc, div_self hne, mul_one]
  have hβ : colTri 0 s F B *ᵥ β = B (Fin.last 1) • eM 0 := by
    ext i
    rw [Fin.fin_one_eq_zero i]
    show (∑ j : Fin 1, colTri 0 s F B 0 j * β j) = B (Fin.last 1) * eM 0 0
    rw [Fin.sum_univ_one, hT00, heM]
    show (s + F 1 + B 0) * (B 1 / (s + F 1 + B 0)) = B 1 * 1
    rw [mul_one, mul_div_assoc', mul_comm, mul_div_assoc, div_self hne, mul_one]
  have hs5 := s5_condensation_general 0 s qL F B hs hF hB hdiff α β hα hβ
  refine ⟨htri, hα, hβ, hs5.1, ?_, ?_, hs5.2.2.2.1⟩
  · simpa using hs5.2.1
  · simpa using hs5.2.2.1

/-- Explicit `M = 2` (`n = 1`) tridiagonal matrix and condensation properties. -/
theorem s5_condensation_M2 (s qL : ℝ) (F B : Fin 3 → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (α β : Fin 2 → ℝ)
    (hα : colTri 1 s F B *ᵥ α = F 0 • e1 1)
    (hβ : colTri 1 s F B *ᵥ β = B (Fin.last 2) • eM 1) :
    colTri 1 s F B = !![s + F 1 + B 0, -B 1; -F 1, s + F 2 + B 1] ∧
    (∀ i j, i ≠ j → colLam 1 F B α β i j ≤ 0) ∧
    (∑ i, colLam 1 F B α β i 0 = s * (α 0 + α 1)) ∧
    (∑ i, colLam 1 F B α β i 1 = s * (β 0 + β 1)) ∧
    (∀ j, 0 ≤ ∑ i, colLam 1 F B α β i j) := by
  have htri : colTri 1 s F B = !![s + F 1 + B 0, -B 1; -F 1, s + F 2 + B 1] := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [colTri, Fin.succ, Fin.castSucc]
  have hs5 := s5_condensation_general 1 s qL F B hs hF hB hdiff α β hα hβ
  refine ⟨htri, hs5.1, ?_, ?_, hs5.2.2.2.1⟩
  · simpa [Fin.sum_univ_two] using hs5.2.1
  · simpa [Fin.sum_univ_two] using hs5.2.2.1

/-- Flux condensation identities for top (`J_top`) and bottom (`-J_bottom`)
aquitard boundary fluxes. -/
theorem col_flux_condensation (n : ℕ) (s : ℝ) (F B : Fin (n + 2) → ℝ)
    (α β : Fin (n + 1) → ℝ)
    (hα : colTri n s F B *ᵥ α = F 0 • e1 n)
    (hβ : colTri n s F B *ᵥ β = B (Fin.last (n + 1)) • eM n)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 : ℝ)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n) :
    let g := colRemainder n α β u c1 c2
    (F 0 * c1 - B 0 * u 0 =
      colLam n F B α β 0 0 * c1 + colLam n F B α β 0 1 * c2 - B 0 * g 0) ∧
    (-(F (Fin.last (n + 1)) * u (Fin.last n) - B (Fin.last (n + 1)) * c2) =
      colLam n F B α β 1 0 * c1 + colLam n F B α β 1 1 * c2 -
        F (Fin.last (n + 1)) * g (Fin.last n)) := by
  have hdecomp := (col_decomposition n s F B α β hα hβ u c0 c1 c2 hu).1
  have htop := congrFun hdecomp 0
  have hbot := congrFun hdecomp (Fin.last n)
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at htop hbot
  constructor
  · simp only [colLam, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [htop]; ring
  · simp only [colLam, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [hbot]; ring

end Condensation

section CoupledSystem

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Coupled two-aquifer + condensed aquitard system matrix on `ι ⊕ ι`
(`Sum.inl i` = upper aquifer cell `i`, `Sum.inr i` = lower aquifer cell `i`). -/
def coupledMatrix (Mcol : ℕ) (W1_new W2_new q1 q2 : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ) (τ : ℝ)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ) (α β : ι → Fin (Mcol + 1) → ℝ) :
    Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ :=
  fun u v => match u, v with
  | Sum.inl i, Sum.inl j =>
      transportMatrix W1_new q1 F1 d1 τ i j +
        if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 0 else 0
  | Sum.inl i, Sum.inr j =>
      if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 1 else 0
  | Sum.inr i, Sum.inl j =>
      if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 0 else 0
  | Sum.inr i, Sum.inr j =>
      transportMatrix W2_new q2 F2 d2 τ i j +
        if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 1 else 0

theorem coupledMatrix_mulVec_inl (Mcol : ℕ) (W1_new W2_new q1 q2 : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ) (hF1 : ∀ i j, F1 i j = -F1 j i) (τ : ℝ)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ) (α β : ι → Fin (Mcol + 1) → ℝ)
    (c1 c2 : ι → ℝ) (i : ι) :
    (coupledMatrix Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 τ Fc Bc α β *ᵥ
        Sum.elim c1 c2) (Sum.inl i) =
      W1_new i * c1 i + τ * ∑ j, (advFlux F1 c1 i j + dispFlux d1 c1 i j) +
        τ * negPart (q1 i) * c1 i +
        τ * (colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 0 * c1 i +
          colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 1 * c2 i) := by
  simp only [mulVec, dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, coupledMatrix]
  have h1 : ∑ j : ι, (transportMatrix W1_new q1 F1 d1 τ i j +
        (if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 0 else 0)) * c1 j =
      (transportMatrix W1_new q1 F1 d1 τ *ᵥ c1) i +
        τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 0 * c1 i := by
    simp only [add_mul, Finset.sum_add_distrib, mulVec, dotProduct, ite_mul, zero_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  have h2 : ∑ j : ι, (if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 1 else 0) * c2 j =
      τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 1 * c2 i := by
    simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rw [h1, h2, transportMatrix_mulVec W1_new q1 F1 d1 hF1 τ c1 i]
  ring

theorem coupledMatrix_mulVec_inr (Mcol : ℕ) (W1_new W2_new q1 q2 : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ) (hF2 : ∀ i j, F2 i j = -F2 j i) (τ : ℝ)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ) (α β : ι → Fin (Mcol + 1) → ℝ)
    (c1 c2 : ι → ℝ) (i : ι) :
    (coupledMatrix Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 τ Fc Bc α β *ᵥ
        Sum.elim c1 c2) (Sum.inr i) =
      W2_new i * c2 i + τ * ∑ j, (advFlux F2 c2 i j + dispFlux d2 c2 i j) +
        τ * negPart (q2 i) * c2 i +
        τ * (colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 0 * c1 i +
          colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 1 * c2 i) := by
  simp only [mulVec, dotProduct, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, coupledMatrix]
  have h1 : ∑ j : ι, (if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 0 else 0) * c1 j =
      τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 0 * c1 i := by
    simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  have h2 : ∑ j : ι, (transportMatrix W2_new q2 F2 d2 τ i j +
        (if i = j then τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 1 else 0)) * c2 j =
      (transportMatrix W2_new q2 F2 d2 τ *ᵥ c2) i +
        τ * colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 1 * c2 i := by
    simp only [add_mul, Finset.sum_add_distrib, mulVec, dotProduct, ite_mul, zero_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rw [h1, h2, transportMatrix_mulVec W2_new q2 F2 d2 hF2 τ c2 i]
  ring

theorem coupledMatrix_off (Mcol : ℕ) (W1_new W2_new q1 q2 : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ)
    (hd1 : ∀ i j, 0 ≤ d1 i j) (hd2 : ∀ i j, 0 ≤ d2 i j)
    (τ : ℝ) (hτ : 0 ≤ τ)
    (sc qL : ι → ℝ) (hsc : ∀ i, 0 < sc i)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ)
    (hFc : ∀ i k, 0 ≤ Fc i k) (hBc : ∀ i k, 0 ≤ Bc i k)
    (hdiff : ∀ i k, Fc i k - Bc i k = qL i)
    (α β : ι → Fin (Mcol + 1) → ℝ)
    (hα : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ α i = Fc i 0 • e1 Mcol)
    (hβ : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ β i = Bc i (Fin.last (Mcol + 1)) • eM Mcol) :
    ∀ u v, u ≠ v →
      coupledMatrix Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 τ Fc Bc α β u v ≤ 0 := by
  intro u v huv
  rcases u with i | i <;> rcases v with j | j
  · have hij : i ≠ j := fun h => huv (congrArg Sum.inl h)
    simp only [coupledMatrix, ite_eq_right hij, add_zero]
    exact transportMatrix_off W1_new q1 F1 d1 hd1 τ hτ i j hij
  · simp only [coupledMatrix]
    split_ifs with hij
    · have hs5 := s5_condensation_general Mcol (sc i) (qL i) (Fc i) (Bc i)
        (hsc i) (hFc i) (hBc i) (hdiff i) (α i) (β i) (hα i) (hβ i)
      exact mul_nonpos_of_nonneg_of_nonpos hτ (hs5.1 0 1 (by decide))
    · exact le_refl 0
  · simp only [coupledMatrix]
    split_ifs with hij
    · have hs5 := s5_condensation_general Mcol (sc i) (qL i) (Fc i) (Bc i)
        (hsc i) (hFc i) (hBc i) (hdiff i) (α i) (β i) (hα i) (hβ i)
      exact mul_nonpos_of_nonneg_of_nonpos hτ (hs5.1 1 0 (by decide))
    · exact le_refl 0
  · have hij : i ≠ j := fun h => huv (congrArg Sum.inr h)
    simp only [coupledMatrix, ite_eq_right hij, add_zero]
    exact transportMatrix_off W2_new q2 F2 d2 hd2 τ hτ i j hij

theorem coupledMatrix_colPos (Mcol : ℕ) (W1_new W2_new q1 q2 : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ)
    (hd1_symm : ∀ i j, d1 i j = d1 j i) (hd2_symm : ∀ i j, d2 i j = d2 j i)
    (τ : ℝ) (hτ : 0 ≤ τ) (hW1 : ∀ i, 0 < W1_new i) (hW2 : ∀ i, 0 < W2_new i)
    (sc qL : ι → ℝ) (hsc : ∀ i, 0 < sc i)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ)
    (hFc : ∀ i k, 0 ≤ Fc i k) (hBc : ∀ i k, 0 ≤ Bc i k)
    (hdiff : ∀ i k, Fc i k - Bc i k = qL i)
    (α β : ι → Fin (Mcol + 1) → ℝ)
    (hα : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ α i = Fc i 0 • e1 Mcol)
    (hβ : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ β i = Bc i (Fin.last (Mcol + 1)) • eM Mcol) :
    ∀ v, 0 < ∑ u, coupledMatrix Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 τ Fc Bc α β u v := by
  intro v
  rcases v with j | j
  · simp only [Fintype.sum_sum_type, coupledMatrix, Finset.sum_add_distrib]
    have h1 : ∑ x : ι, (if x = j then τ * colLam Mcol (Fc x) (Bc x) (α x) (β x) 0 0 else 0) =
        τ * colLam Mcol (Fc j) (Bc j) (α j) (β j) 0 0 := by
      simp [Finset.sum_ite_eq']
    have h2 : ∑ x : ι, (if x = j then τ * colLam Mcol (Fc x) (Bc x) (α x) (β x) 1 0 else 0) =
        τ * colLam Mcol (Fc j) (Bc j) (α j) (β j) 1 0 := by
      simp [Finset.sum_ite_eq']
    rw [h1, h2, transportMatrix_colSum W1_new q1 F1 d1 hd1_symm τ j]
    have hs5 := s5_condensation_general Mcol (sc j) (qL j) (Fc j) (Bc j)
      (hsc j) (hFc j) (hBc j) (hdiff j) (α j) (β j) (hα j) (hβ j)
    have hlam0 : 0 ≤ ∑ r, colLam Mcol (Fc j) (Bc j) (α j) (β j) r 0 := hs5.2.2.2.1 0
    simp only [Fin.sum_univ_two] at hlam0
    have hτlam : 0 ≤ τ * (colLam Mcol (Fc j) (Bc j) (α j) (β j) 0 0 +
        colLam Mcol (Fc j) (Bc j) (α j) (β j) 1 0) := mul_nonneg hτ hlam0
    have hq : 0 ≤ τ * negPart (q1 j) := mul_nonneg hτ (negPart_nonneg (q1 j))
    linarith [hW1 j]
  · simp only [Fintype.sum_sum_type, coupledMatrix, Finset.sum_add_distrib]
    have h1 : ∑ x : ι, (if x = j then τ * colLam Mcol (Fc x) (Bc x) (α x) (β x) 0 1 else 0) =
        τ * colLam Mcol (Fc j) (Bc j) (α j) (β j) 0 1 := by
      simp [Finset.sum_ite_eq']
    have h2 : ∑ x : ι, (if x = j then τ * colLam Mcol (Fc x) (Bc x) (α x) (β x) 1 1 else 0) =
        τ * colLam Mcol (Fc j) (Bc j) (α j) (β j) 1 1 := by
      simp [Finset.sum_ite_eq']
    rw [h1, h2, transportMatrix_colSum W2_new q2 F2 d2 hd2_symm τ j]
    have hs5 := s5_condensation_general Mcol (sc j) (qL j) (Fc j) (Bc j)
      (hsc j) (hFc j) (hBc j) (hdiff j) (α j) (β j) (hα j) (hβ j)
    have hlam1 : 0 ≤ ∑ r, colLam Mcol (Fc j) (Bc j) (α j) (β j) r 1 := hs5.2.2.2.1 1
    simp only [Fin.sum_univ_two] at hlam1
    have hτlam : 0 ≤ τ * (colLam Mcol (Fc j) (Bc j) (α j) (β j) 0 1 +
        colLam Mcol (Fc j) (Bc j) (α j) (β j) 1 1) := mul_nonneg hτ hlam1
    have hq : 0 ≤ τ * negPart (q2 j) := mul_nonneg hτ (negPart_nonneg (q2 j))
    linarith [hW2 j]

/-- **Coupled S3 (M-matrix & non-negativity for general aquitard schemes)**:
The condensed two-aquifer matrix is an M-matrix (transposed M0), invertible with
non-negative inverse. If `c1^n, c2^n, c'^n, s1_in, s2_in ≥ 0`, then `c1^{n+1}, c2^{n+1}, c'^{n+1} ≥ 0`. -/
theorem coupled_s3_mmatrix (Mcol : ℕ) (W1_new W2_new q1 q2 : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ)
    (hd1_symm : ∀ i j, d1 i j = d1 j i) (hd1_nonneg : ∀ i j, 0 ≤ d1 i j)
    (hd2_symm : ∀ i j, d2 i j = d2 j i) (hd2_nonneg : ∀ i j, 0 ≤ d2 i j)
    (τ : ℝ) (hτ : 0 ≤ τ) (hW1 : ∀ i, 0 < W1_new i) (hW2 : ∀ i, 0 < W2_new i)
    (sc qL : ι → ℝ) (hsc : ∀ i, 0 < sc i)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ)
    (hFc : ∀ i k, 0 ≤ Fc i k) (hBc : ∀ i k, 0 ≤ Bc i k)
    (hdiff : ∀ i k, Fc i k - Bc i k = qL i)
    (α β : ι → Fin (Mcol + 1) → ℝ)
    (hα : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ α i = Fc i 0 • e1 Mcol)
    (hβ : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ β i = Bc i (Fin.last (Mcol + 1)) • eM Mcol) :
    let A := coupledMatrix Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 τ Fc Bc α β
    (∀ u v, u ≠ v → A u v ≤ 0) ∧
    (∀ v, 0 < ∑ u, A u v) ∧
    IsUnit A ∧
    (∀ u v, 0 ≤ A⁻¹ u v) ∧
    (∀ r, ∃! x, A *ᵥ x = r) := by
  intro A
  have hoff := coupledMatrix_off Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hd1_nonneg hd2_nonneg
    τ hτ sc qL hsc Fc Bc hFc hBc hdiff α β hα hβ
  have hcol := coupledMatrix_colPos Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hd1_symm hd2_symm
    τ hτ hW1 hW2 sc qL hsc Fc Bc hFc hBc hdiff α β hα hβ
  exact ⟨hoff, hcol, m0_col_isUnit A hoff hcol, m0_col_inv_nonneg A hoff hcol,
    m0_col_existsUnique A hoff hcol⟩

theorem coupled_s3_nonneg (Mcol : ℕ)
    (W1_old W1_new W2_old W2_new q1 q2 c1_old c1_new c2_old c2_new s1_in s2_in : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ)
    (hF1 : ∀ i j, F1 i j = -F1 j i) (hF2 : ∀ i j, F2 i j = -F2 j i)
    (hd1_symm : ∀ i j, d1 i j = d1 j i) (hd1_nonneg : ∀ i j, 0 ≤ d1 i j)
    (hd2_symm : ∀ i j, d2 i j = d2 j i) (hd2_nonneg : ∀ i j, 0 ≤ d2 i j)
    (τ : ℝ) (hτ : 0 ≤ τ)
    (hW1_old : ∀ i, 0 ≤ W1_old i) (hW1_new : ∀ i, 0 < W1_new i)
    (hW2_old : ∀ i, 0 ≤ W2_old i) (hW2_new : ∀ i, 0 < W2_new i)
    (sc qL : ι → ℝ) (hsc : ∀ i, 0 < sc i)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ)
    (hFc : ∀ i k, 0 ≤ Fc i k) (hBc : ∀ i k, 0 ≤ Bc i k)
    (hdiff : ∀ i k, Fc i k - Bc i k = qL i)
    (α β c0 cprime : ι → Fin (Mcol + 1) → ℝ)
    (hα : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ α i = Fc i 0 • e1 Mcol)
    (hβ : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ β i = Bc i (Fin.last (Mcol + 1)) • eM Mcol)
    (hcol_eq : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ cprime i =
      sc i • c0 i + (Fc i 0 * c1_new i) • e1 Mcol +
        (Bc i (Fin.last (Mcol + 1)) * c2_new i) • eM Mcol)
    (hc1_old : ∀ i, 0 ≤ c1_old i) (hc2_old : ∀ i, 0 ≤ c2_old i)
    (hc0 : ∀ i k, 0 ≤ c0 i k) (hs1 : ∀ i, 0 ≤ s1_in i) (hs2 : ∀ i, 0 ≤ s2_in i)
    (heq1 : ∀ i, W1_new i * c1_new i - W1_old i * c1_old i +
      τ * ∑ j, (advFlux F1 c1_new i j + dispFlux d1 c1_new i j) +
      τ * negPart (q1 i) * c1_new i +
      τ * (Fc i 0 * c1_new i - Bc i 0 * cprime i 0) = τ * s1_in i)
    (heq2 : ∀ i, W2_new i * c2_new i - W2_old i * c2_old i +
      τ * ∑ j, (advFlux F2 c2_new i j + dispFlux d2 c2_new i j) +
      τ * negPart (q2 i) * c2_new i -
      τ * (Fc i (Fin.last (Mcol + 1)) * cprime i (Fin.last Mcol) -
        Bc i (Fin.last (Mcol + 1)) * c2_new i) = τ * s2_in i) :
    (∀ i, 0 ≤ c1_new i) ∧ (∀ i, 0 ≤ c2_new i) ∧ (∀ i k, 0 ≤ cprime i k) := by
  let A := coupledMatrix Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 τ Fc Bc α β
  have hoff := coupledMatrix_off Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hd1_nonneg hd2_nonneg
    τ hτ sc qL hsc Fc Bc hFc hBc hdiff α β hα hβ
  have hcol := coupledMatrix_colPos Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hd1_symm hd2_symm
    τ hτ hW1_new hW2_new sc qL hsc Fc Bc hFc hBc hdiff α β hα hβ
  have hg_nonneg : ∀ i k, 0 ≤ colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) k := by
    intro i k
    have hg := (col_decomposition Mcol (sc i) (Fc i) (Bc i) (α i) (β i) (hα i) (hβ i)
      (cprime i) (c0 i) (c1_new i) (c2_new i) (hcol_eq i)).2
    have hoff_c := colTri_off Mcol (sc i) (Fc i) (Bc i) (hFc i) (hBc i)
    have hrow_c := colTri_rowpos Mcol (sc i) (qL i) (Fc i) (Bc i) (hsc i) (hFc i) (hBc i) (hdiff i)
    refine m0_nonneg _ hoff_c hrow_c _ (fun r => ?_) k
    rw [hg, Pi.smul_apply, smul_eq_mul]
    exact mul_nonneg (hsc i).le (hc0 i r)
  have hsol := m0_col_nonneg A hoff hcol (Sum.elim c1_new c2_new) fun u => by
    rcases u with i | i
    · rw [coupledMatrix_mulVec_inl Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hF1 τ Fc Bc α β
        c1_new c2_new i]
      have hflux := (col_flux_condensation Mcol (sc i) (Fc i) (Bc i) (α i) (β i)
        (hα i) (hβ i) (cprime i) (c0 i) (c1_new i) (c2_new i) (hcol_eq i)).1
      have hrhs : W1_new i * c1_new i + τ * ∑ j, (advFlux F1 c1_new i j + dispFlux d1 c1_new i j) +
          τ * negPart (q1 i) * c1_new i +
          τ * (colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 0 * c1_new i +
            colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 1 * c2_new i) =
          W1_old i * c1_old i + τ * s1_in i +
            τ * (Bc i 0 * colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) 0) := by
        linear_combination heq1 i - τ * hflux
      rw [hrhs]
      exact add_nonneg (add_nonneg (mul_nonneg (hW1_old i) (hc1_old i)) (mul_nonneg hτ (hs1 i)))
        (mul_nonneg hτ (mul_nonneg (hBc i 0) (hg_nonneg i 0)))
    · rw [coupledMatrix_mulVec_inr Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hF2 τ Fc Bc α β
        c1_new c2_new i]
      have hflux := (col_flux_condensation Mcol (sc i) (Fc i) (Bc i) (α i) (β i)
        (hα i) (hβ i) (cprime i) (c0 i) (c1_new i) (c2_new i) (hcol_eq i)).2
      have hrhs : W2_new i * c2_new i + τ * ∑ j, (advFlux F2 c2_new i j + dispFlux d2 c2_new i j) +
          τ * negPart (q2 i) * c2_new i +
          τ * (colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 0 * c1_new i +
            colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 1 * c2_new i) =
          W2_old i * c2_old i + τ * s2_in i +
            τ * (Fc i (Fin.last (Mcol + 1)) *
              colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) (Fin.last Mcol)) := by
        linear_combination heq2 i - τ * hflux
      rw [hrhs]
      exact add_nonneg (add_nonneg (mul_nonneg (hW2_old i) (hc2_old i)) (mul_nonneg hτ (hs2 i)))
        (mul_nonneg hτ (mul_nonneg (hFc i (Fin.last (Mcol + 1))) (hg_nonneg i (Fin.last Mcol))))
  have hc1_nonneg : ∀ i, 0 ≤ c1_new i := fun i => by simpa using hsol (Sum.inl i)
  have hc2_nonneg : ∀ i, 0 ≤ c2_new i := fun i => by simpa using hsol (Sum.inr i)
  have hcprime_nonneg : ∀ i k, 0 ≤ cprime i k := fun i k =>
    col_s3_nonneg Mcol (sc i) (qL i) (Fc i) (Bc i) (hsc i) (hFc i) (hBc i) (hdiff i)
      (cprime i) (c0 i) (c1_new i) (c2_new i) (hc1_nonneg i) (hc2_nonneg i) (hc0 i) (hcol_eq i) k
  exact ⟨hc1_nonneg, hc2_nonneg, hcprime_nonneg⟩

/-- **Coupled S4 (Maximum principle without evaporation for general aquitard schemes)**:
With coupled water balances
`W1^{n+1}_i - W1^n_i + τ ∑_j F1_{ij} + τ qL_i = τ q1_i` and
`W2^{n+1}_i - W2^n_i + τ ∑_j F2_{ij} - τ qL_i = τ q2_i`,
if `c1^n, c2^n, c'^n ∈ [m, M]` and inflow concentrations `cbar1, cbar2 ∈ [m, M]`,
then `c1^{n+1}, c2^{n+1}, c'^{n+1} ∈ [m, M]`. -/
theorem coupled_s4_maxprinciple (Mcol : ℕ)
    (W1_old W1_new W2_old W2_new q1 q2 c1_old c1_new c2_old c2_new cbar1 cbar2 : ι → ℝ)
    (F1 d1 F2 d2 : ι → ι → ℝ)
    (hF1 : ∀ i j, F1 i j = -F1 j i) (hF2 : ∀ i j, F2 i j = -F2 j i)
    (hd1_symm : ∀ i j, d1 i j = d1 j i) (hd1_nonneg : ∀ i j, 0 ≤ d1 i j)
    (hd2_symm : ∀ i j, d2 i j = d2 j i) (hd2_nonneg : ∀ i j, 0 ≤ d2 i j)
    (τ : ℝ) (hτ : 0 ≤ τ)
    (hW1_old : ∀ i, 0 ≤ W1_old i) (hW1_new : ∀ i, 0 < W1_new i)
    (hW2_old : ∀ i, 0 ≤ W2_old i) (hW2_new : ∀ i, 0 < W2_new i)
    (sc qL : ι → ℝ) (hsc : ∀ i, 0 < sc i)
    (Fc Bc : ι → Fin (Mcol + 2) → ℝ)
    (hFc : ∀ i k, 0 ≤ Fc i k) (hBc : ∀ i k, 0 ≤ Bc i k)
    (hdiff : ∀ i k, Fc i k - Bc i k = qL i)
    (α β c0 cprime : ι → Fin (Mcol + 1) → ℝ)
    (hα : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ α i = Fc i 0 • e1 Mcol)
    (hβ : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ β i = Bc i (Fin.last (Mcol + 1)) • eM Mcol)
    (hcol_eq : ∀ i, colTri Mcol (sc i) (Fc i) (Bc i) *ᵥ cprime i =
      sc i • c0 i + (Fc i 0 * c1_new i) • e1 Mcol +
        (Bc i (Fin.last (Mcol + 1)) * c2_new i) • eM Mcol)
    (hw1 : ∀ i, W1_new i - W1_old i + τ * ∑ j, F1 i j + τ * qL i = τ * q1 i)
    (hw2 : ∀ i, W2_new i - W2_old i + τ * ∑ j, F2 i j - τ * qL i = τ * q2 i)
    (heq1 : ∀ i, W1_new i * c1_new i - W1_old i * c1_old i +
      τ * ∑ j, (advFlux F1 c1_new i j + dispFlux d1 c1_new i j) +
      τ * (Fc i 0 * c1_new i - Bc i 0 * cprime i 0) =
      τ * (posPart (q1 i) * cbar1 i - negPart (q1 i) * c1_new i))
    (heq2 : ∀ i, W2_new i * c2_new i - W2_old i * c2_old i +
      τ * ∑ j, (advFlux F2 c2_new i j + dispFlux d2 c2_new i j) -
      τ * (Fc i (Fin.last (Mcol + 1)) * cprime i (Fin.last Mcol) -
        Bc i (Fin.last (Mcol + 1)) * c2_new i) =
      τ * (posPart (q2 i) * cbar2 i - negPart (q2 i) * c2_new i))
    (m M : ℝ)
    (hc1_old : ∀ i, m ≤ c1_old i ∧ c1_old i ≤ M)
    (hc2_old : ∀ i, m ≤ c2_old i ∧ c2_old i ≤ M)
    (hc0 : ∀ i k, m ≤ c0 i k ∧ c0 i k ≤ M)
    (hcbar1 : ∀ i, 0 ≤ q1 i → m ≤ cbar1 i ∧ cbar1 i ≤ M)
    (hcbar2 : ∀ i, 0 ≤ q2 i → m ≤ cbar2 i ∧ cbar2 i ≤ M) :
    (∀ i, m ≤ c1_new i ∧ c1_new i ≤ M) ∧
    (∀ i, m ≤ c2_new i ∧ c2_new i ≤ M) ∧
    (∀ i k, m ≤ cprime i k ∧ cprime i k ≤ M) := by
  let A := coupledMatrix Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 τ Fc Bc α β
  have hoff := coupledMatrix_off Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hd1_nonneg hd2_nonneg
    τ hτ sc qL hsc Fc Bc hFc hBc hdiff α β hα hβ
  have hcol := coupledMatrix_colPos Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hd1_symm hd2_symm
    τ hτ hW1_new hW2_new sc qL hsc Fc Bc hFc hBc hdiff α β hα hβ
  have hA1_inl : ∀ i, (A *ᵥ Sum.elim (fun _ => (1 : ℝ)) (fun _ => (1 : ℝ))) (Sum.inl i) =
      W1_old i + τ * posPart (q1 i) +
        τ * (Bc i 0 * colWeight Mcol (α i) (β i) 0) := by
    intro i
    rw [coupledMatrix_mulVec_inl Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hF1 τ Fc Bc α β _ _ i]
    have hsum : ∑ j, (advFlux F1 (fun _ => (1 : ℝ)) i j +
        dispFlux d1 (fun _ => (1 : ℝ)) i j) = ∑ j, F1 i j := by
      refine Finset.sum_congr rfl fun j _ => ?_
      unfold advFlux dispFlux
      have := posPart_sub_negPart (F1 i j)
      linarith
    have hs5 := s5_condensation_general Mcol (sc i) (qL i) (Fc i) (Bc i)
      (hsc i) (hFc i) (hBc i) (hdiff i) (α i) (β i) (hα i) (hβ i)
    have hrow0 := hs5.2.2.2.2.1
    simp only [Fin.sum_univ_two] at hrow0
    have hq1 := posPart_sub_negPart (q1 i)
    rw [hsum]
    have hlam : colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 0 * 1 +
        colLam Mcol (Fc i) (Bc i) (α i) (β i) 0 1 * 1 =
        qL i + Bc i 0 * colWeight Mcol (α i) (β i) 0 := by linarith [hrow0]
    linear_combination hw1 i - τ * hq1 + τ * hlam
  have hA1_inr : ∀ i, (A *ᵥ Sum.elim (fun _ => (1 : ℝ)) (fun _ => (1 : ℝ))) (Sum.inr i) =
      W2_old i + τ * posPart (q2 i) +
        τ * (Fc i (Fin.last (Mcol + 1)) * colWeight Mcol (α i) (β i) (Fin.last Mcol)) := by
    intro i
    rw [coupledMatrix_mulVec_inr Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hF2 τ Fc Bc α β _ _ i]
    have hsum : ∑ j, (advFlux F2 (fun _ => (1 : ℝ)) i j +
        dispFlux d2 (fun _ => (1 : ℝ)) i j) = ∑ j, F2 i j := by
      refine Finset.sum_congr rfl fun j _ => ?_
      unfold advFlux dispFlux
      have := posPart_sub_negPart (F2 i j)
      linarith
    have hs5 := s5_condensation_general Mcol (sc i) (qL i) (Fc i) (Bc i)
      (hsc i) (hFc i) (hBc i) (hdiff i) (α i) (β i) (hα i) (hβ i)
    have hrow1 := hs5.2.2.2.2.2
    simp only [Fin.sum_univ_two] at hrow1
    have hq2 := posPart_sub_negPart (q2 i)
    rw [hsum]
    have hlam : colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 0 * 1 +
        colLam Mcol (Fc i) (Bc i) (α i) (β i) 1 1 * 1 =
        -qL i + Fc i (Fin.last (Mcol + 1)) * colWeight Mcol (α i) (β i) (Fin.last Mcol) := by
      linarith [hrow1]
    linear_combination hw2 i - τ * hq2 + τ * hlam
  have hAc_inl : ∀ i, (A *ᵥ Sum.elim c1_new c2_new) (Sum.inl i) =
      W1_old i * c1_old i + τ * posPart (q1 i) * cbar1 i +
        τ * (Bc i 0 * colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) 0) := by
    intro i
    rw [coupledMatrix_mulVec_inl Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hF1 τ Fc Bc α β _ _ i]
    have hflux := (col_flux_condensation Mcol (sc i) (Fc i) (Bc i) (α i) (β i)
      (hα i) (hβ i) (cprime i) (c0 i) (c1_new i) (c2_new i) (hcol_eq i)).1
    linear_combination heq1 i - τ * hflux
  have hAc_inr : ∀ i, (A *ᵥ Sum.elim c1_new c2_new) (Sum.inr i) =
      W2_old i * c2_old i + τ * posPart (q2 i) * cbar2 i +
        τ * (Fc i (Fin.last (Mcol + 1)) *
          colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) (Fin.last Mcol)) := by
    intro i
    rw [coupledMatrix_mulVec_inr Mcol W1_new W2_new q1 q2 F1 d1 F2 d2 hF2 τ Fc Bc α β _ _ i]
    have hflux := (col_flux_condensation Mcol (sc i) (Fc i) (Bc i) (α i) (β i)
      (hα i) (hβ i) (cprime i) (c0 i) (c1_new i) (c2_new i) (hcol_eq i)).2
    linear_combination heq2 i - τ * hflux
  have hrem_lo : ∀ i k, m * colWeight Mcol (α i) (β i) k ≤
      colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) k := fun i k =>
    col_remainder_lower Mcol (sc i) (qL i) (Fc i) (Bc i) (hsc i) (hFc i) (hBc i) (hdiff i)
      (α i) (β i) (hα i) (hβ i) (cprime i) (c0 i) (c1_new i) (c2_new i) m
      (hcol_eq i) (fun r => (hc0 i r).1) k
  have hrem_hi : ∀ i k, colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) k ≤
      M * colWeight Mcol (α i) (β i) k := fun i k =>
    col_remainder_upper Mcol (sc i) (qL i) (Fc i) (Bc i) (hsc i) (hFc i) (hBc i) (hdiff i)
      (α i) (β i) (hα i) (hβ i) (cprime i) (c0 i) (c1_new i) (c2_new i) M
      (hcol_eq i) (fun r => (hc0 i r).2) k
  have hlo := m0_col_nonneg A hoff hcol (Sum.elim (fun i => c1_new i - m) (fun i => c2_new i - m))
    fun u => by
      have hsub : Sum.elim (fun i => c1_new i - m) (fun i => c2_new i - m) =
          Sum.elim c1_new c2_new - m • Sum.elim (fun _ => (1 : ℝ)) (fun _ => (1 : ℝ)) := by
        ext v; cases v <;> simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      rw [hsub, mulVec_sub, mulVec_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      rcases u with i | i
      · rw [hAc_inl i, hA1_inl i]
        have p1 : 0 ≤ W1_old i * (c1_old i - m) :=
          mul_nonneg (hW1_old i) (sub_nonneg.mpr (hc1_old i).1)
        have p2 : 0 ≤ τ * posPart (q1 i) * (cbar1 i - m) := by
          by_cases hq : 0 ≤ q1 i
          · exact mul_nonneg (mul_nonneg hτ (posPart_nonneg (q1 i)))
              (sub_nonneg.mpr (hcbar1 i hq).1)
          · have hpos0 : posPart (q1 i) = 0 := max_eq_right (le_of_not_ge hq)
            simp [hpos0]
        have p3 : 0 ≤ τ * (Bc i 0 * (colRemainder Mcol (α i) (β i) (cprime i) (c1_new i)
            (c2_new i) 0 - m * colWeight Mcol (α i) (β i) 0)) :=
          mul_nonneg hτ (mul_nonneg (hBc i 0) (sub_nonneg.mpr (hrem_lo i 0)))
        linarith
      · rw [hAc_inr i, hA1_inr i]
        have p1 : 0 ≤ W2_old i * (c2_old i - m) :=
          mul_nonneg (hW2_old i) (sub_nonneg.mpr (hc2_old i).1)
        have p2 : 0 ≤ τ * posPart (q2 i) * (cbar2 i - m) := by
          by_cases hq : 0 ≤ q2 i
          · exact mul_nonneg (mul_nonneg hτ (posPart_nonneg (q2 i)))
              (sub_nonneg.mpr (hcbar2 i hq).1)
          · have hpos0 : posPart (q2 i) = 0 := max_eq_right (le_of_not_ge hq)
            simp [hpos0]
        have p3 : 0 ≤ τ * (Fc i (Fin.last (Mcol + 1)) * (colRemainder Mcol (α i) (β i) (cprime i)
            (c1_new i) (c2_new i) (Fin.last Mcol) -
            m * colWeight Mcol (α i) (β i) (Fin.last Mcol))) :=
          mul_nonneg hτ (mul_nonneg (hFc i (Fin.last (Mcol + 1)))
            (sub_nonneg.mpr (hrem_lo i (Fin.last Mcol))))
        linarith
  have hhi := m0_col_nonneg A hoff hcol (Sum.elim (fun i => M - c1_new i) (fun i => M - c2_new i))
    fun u => by
      have hsub : Sum.elim (fun i => M - c1_new i) (fun i => M - c2_new i) =
          M • Sum.elim (fun _ => (1 : ℝ)) (fun _ => (1 : ℝ)) - Sum.elim c1_new c2_new := by
        ext v; cases v <;> simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      rw [hsub, mulVec_sub, mulVec_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      rcases u with i | i
      · rw [hAc_inl i, hA1_inl i]
        have p1 : 0 ≤ W1_old i * (M - c1_old i) :=
          mul_nonneg (hW1_old i) (sub_nonneg.mpr (hc1_old i).2)
        have p2 : 0 ≤ τ * posPart (q1 i) * (M - cbar1 i) := by
          by_cases hq : 0 ≤ q1 i
          · exact mul_nonneg (mul_nonneg hτ (posPart_nonneg (q1 i)))
              (sub_nonneg.mpr (hcbar1 i hq).2)
          · have hpos0 : posPart (q1 i) = 0 := max_eq_right (le_of_not_ge hq)
            simp [hpos0]
        have p3 : 0 ≤ τ * (Bc i 0 * (M * colWeight Mcol (α i) (β i) 0 -
            colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) 0)) :=
          mul_nonneg hτ (mul_nonneg (hBc i 0) (sub_nonneg.mpr (hrem_hi i 0)))
        linarith
      · rw [hAc_inr i, hA1_inr i]
        have p1 : 0 ≤ W2_old i * (M - c2_old i) :=
          mul_nonneg (hW2_old i) (sub_nonneg.mpr (hc2_old i).2)
        have p2 : 0 ≤ τ * posPart (q2 i) * (M - cbar2 i) := by
          by_cases hq : 0 ≤ q2 i
          · exact mul_nonneg (mul_nonneg hτ (posPart_nonneg (q2 i)))
              (sub_nonneg.mpr (hcbar2 i hq).2)
          · have hpos0 : posPart (q2 i) = 0 := max_eq_right (le_of_not_ge hq)
            simp [hpos0]
        have p3 : 0 ≤ τ * (Fc i (Fin.last (Mcol + 1)) * (M * colWeight Mcol (α i) (β i)
            (Fin.last Mcol) -
            colRemainder Mcol (α i) (β i) (cprime i) (c1_new i) (c2_new i) (Fin.last Mcol))) :=
          mul_nonneg hτ (mul_nonneg (hFc i (Fin.last (Mcol + 1)))
            (sub_nonneg.mpr (hrem_hi i (Fin.last Mcol))))
        linarith
  have hc1_bounds : ∀ i, m ≤ c1_new i ∧ c1_new i ≤ M := fun i => by
    have h1 := hlo (Sum.inl i)
    have h2 := hhi (Sum.inl i)
    simp only [Sum.elim_inl] at h1 h2
    constructor <;> linarith
  have hc2_bounds : ∀ i, m ≤ c2_new i ∧ c2_new i ≤ M := fun i => by
    have h1 := hlo (Sum.inr i)
    have h2 := hhi (Sum.inr i)
    simp only [Sum.elim_inr] at h1 h2
    constructor <;> linarith
  have hcprime_bounds : ∀ i k, m ≤ cprime i k ∧ cprime i k ≤ M := fun i k =>
    col_s4_maxprinciple Mcol (sc i) (qL i) (Fc i) (Bc i) (hsc i) (hFc i) (hBc i) (hdiff i)
      (cprime i) (c0 i) (c1_new i) (c2_new i) m M (hcol_eq i) (hc0 i)
      (hc1_bounds i) (hc2_bounds i) k
  exact ⟨hc1_bounds, hc2_bounds, hcprime_bounds⟩

end CoupledSystem

end Masala2
